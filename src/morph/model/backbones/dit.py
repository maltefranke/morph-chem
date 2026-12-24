"""The molecular Diffusion Transformer.

This is the repository's sole first-class generative backbone. It combines
adaLN-Zero conditioning, equal-budget SwiGLU feed-forwards, QK normalization,
pair-biased attention, exactly symmetric undirected-edge decoding,
and residual graph-centred coordinate prediction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import hydra
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter

from morph.model.layers import TRITON_AVAILABLE
from morph.model.layers import lora as lora_layers
from morph.model.layers.attention import (
    PackedBias,
    PairBias,
    compute_dense_index,
    packed_self_attention,
    scale_pair_bias,
)
from morph.model.layers.embedding import (
    Embedding,
    ExtrapolatableCountEmbedding,
    RBFEmbedding,
    TimeEmbedding,
)
from morph.model.layers.heads import InsertionEdgePredictorMixin, MultiHeadModule
from morph.model.layers.kernels import (
    fused_swiglu,
    graph_broadcast,
    swiglu_gate,
    training_conditioning,
    training_swiglu,
)
from morph.model.layers.lora import LoRALinear
from morph.model.layers.symmetric_edges import (
    bond_readout_inputs,
    can_factor_projection,
    can_reuse_rows,
    factored_edge_projection,
    normalized_edge_features,
    symmetric_edge_features,
)
from morph.native import cuda_enabled
from morph.performance import (
    active_preset,
    current_scope,
    fast_enabled,
    fast_training,
    option,
    with_performance,
)
from morph.utils.graph_math import batched_triu_edge_layout

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from morph.dataset.core.atomic_data import ChemBatch


def dense_index_enabled():
    return option("DENSE_INDEX", "1") == "1"


def grouped_adaln_enabled():
    return active_preset() == "tfpo"


def _native_graph_transform(x, second, third, batch_idx):
    # Inductor can fuse these operations with the surrounding normalization.
    return (
        cuda_enabled()
        and not torch.compiler.is_compiling()
        and torch.is_inference_mode_enabled()
        and x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.dtype == second.dtype == third.dtype
        and x.device == second.device == third.device == batch_idx.device
        and batch_idx.dtype == torch.long
        and batch_idx.ndim == 1
        and x.ndim == second.ndim == third.ndim == 2
        and x.shape == (batch_idx.numel(), third.shape[1])
        and not torch._C._are_functorch_transforms_active()
    )


def modulate(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    batch_idx: torch.Tensor | None,
    offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply graph-level adaptive modulation to packed node features."""
    if batch_idx is None:
        return x * (1 + scale) + shift
    if (
        _native_graph_transform(x, shift, scale, batch_idx)
        and shift.shape == scale.shape
    ):
        return torch.ops.morph_native.graph_modulate(x, shift, scale, batch_idx)
    return x * (1 + graph_broadcast(scale, batch_idx, offsets)) + graph_broadcast(
        shift, batch_idx, offsets
    )


def _gated_residual(x, value, gate, batch_idx, offsets):
    if batch_idx is None:
        return x + gate * value
    if _native_graph_transform(x, value, gate, batch_idx) and x.shape == value.shape:
        return torch.ops.morph_native.graph_residual(x, value, gate, batch_idx)
    return x + graph_broadcast(gate, batch_idx, offsets) * value


class FinalLayer(nn.Module):
    """Final adaLN-conditioned projection in packed layout."""

    def __init__(self, hidden_dim: int, out_dim: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_dim, out_dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim)
        )

    def forward(
        self, x: torch.Tensor, c: torch.Tensor, batch_idx: torch.Tensor
    ) -> torch.Tensor:
        """Modulate normalized node features with graph-level conditioning."""
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm_final(x), shift, scale, batch_idx))


def _swiglu_width(hidden_dim: int, mlp_ratio: float, multiple_of: int) -> int:
    """Match the parameter budget of a GELU FFN with the given ratio."""
    if mlp_ratio <= 0:
        raise ValueError(f"mlp_ratio must be positive, got {mlp_ratio}")
    if multiple_of <= 0:
        raise ValueError(f"multiple_of must be positive, got {multiple_of}")
    target = 2.0 * hidden_dim * mlp_ratio / 3.0
    return max(multiple_of, round(target / multiple_of) * multiple_of)


class SwiGLU(nn.Module):
    """Fused SwiGLU feed-forward network."""

    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.gate_value = nn.Linear(in_features, 2 * hidden_features)
        self.out_proj = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply a SiLU-gated feed-forward projection."""
        if fast_training() and self.training:
            out = training_swiglu(x, self.gate_value, self.out_proj, bond=False)
            if out is not None:
                return out
        gated = fused_swiglu(x, self.gate_value) if not self.training else None
        if gated is None:
            gated = swiglu_gate(self.gate_value(x))
        return self.out_proj(gated)


class DiTBlock(nn.Module):
    """adaLN-Zero block with QK normalization and equal-budget SwiGLU."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        ffn_hidden_dim: int | None = None,
        ffn_multiple_of: int = 64,
        qk_norm: bool = True,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.proj = nn.Linear(hidden_dim, hidden_dim)

        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        if ffn_hidden_dim is None:
            ffn_hidden_dim = _swiglu_width(hidden_dim, mlp_ratio, ffn_multiple_of)
        if ffn_hidden_dim <= 0:
            raise ValueError(f"ffn_hidden_dim must be positive, got {ffn_hidden_dim}")
        self.mlp = SwiGLU(hidden_dim, ffn_hidden_dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim)
        )

    def _supports_fused_adaln(self, x, modulation, offsets):
        return (
            training_conditioning is not None
            and self.training
            and torch.is_grad_enabled()
            and not torch.are_deterministic_algorithms_enabled()
            and x.is_cuda
            and x.dtype == modulation.dtype == torch.bfloat16
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and x.ndim == modulation.ndim == 2
            and x.shape[1] == 512
            and modulation.shape[1] == 3072
            and modulation.shape[0] > 0
            and offsets is not None
            and offsets.is_contiguous()
            and offsets.device == x.device
            and offsets.ndim == 1
            and offsets.shape[0] == modulation.shape[0] + 1
            and offsets.dtype in (torch.int32, torch.int64)
            and x.is_contiguous()
            and modulation.is_contiguous()
            and type(self.mlp) is SwiGLU
            and all(
                type(norm) is nn.LayerNorm
                and not norm.elementwise_affine
                and norm.normalized_shape == (512,)
                and can_reuse_rows(norm)
                for norm in (self.norm1, self.norm2)
            )
            and all(
                type(layer) is nn.Linear and can_reuse_rows(layer)
                for layer in (
                    self.qkv,
                    self.proj,
                    self.mlp.gate_value,
                    self.mlp.out_proj,
                )
            )
            and can_reuse_rows(self.mlp)
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_forward_pre_hooks
            and not nn.modules.module._global_backward_hooks
            and not nn.modules.module._global_backward_pre_hooks
        )

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        batch_idx: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        pair_bias: torch.Tensor | PackedBias | None = None,
        atom_mask: torch.Tensor | None = None,
        dense_slot: torch.Tensor | None = None,
        *,
        normalized_attention_input: torch.Tensor | None = None,
        pair_bias_scale: torch.Tensor | None = None,
        condition_index: torch.Tensor | None = None,
        canonical_padding: bool = False,
    ) -> torch.Tensor:
        """Apply conditioned packed attention and gated feed-forward updates.

        ``normalized_attention_input`` optionally supplies an already normalized
        and conditioned replacement for ``norm1(x)`` before native AdaLN. It
        changes only the attention branch input; ``x`` remains the raw residual
        skip. Omitting it retains the pretrained block's original computation.
        """
        modulation = self.adaLN_modulation(c)
        condition_batch = batch_idx if condition_index is None else condition_index
        if (
            grouped_adaln_enabled()
            and modulation.is_cuda
            and torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            # Reduce all six conditioning gradients in one graph-broadcast backward.
            modulation = graph_broadcast(modulation, batch_idx, cu_seqlens)
            condition_batch = None
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            modulation.chunk(6, dim=1)
        )

        fused = (
            fast_training()
            and condition_index is None
            and condition_batch is not None
            and normalized_attention_input is None
            and self._supports_fused_adaln(x, modulation, cu_seqlens)
        )
        if fused:
            adaptive, residual = training_conditioning
            x, x_mod = adaptive(
                x, shift_msa, scale_msa, batch_idx, cu_seqlens, self.norm1.eps
            )
        else:
            x_norm = (
                self.norm1(x)
                if normalized_attention_input is None
                else normalized_attention_input
            )
            x_mod = modulate(x_norm, shift_msa, scale_msa, condition_batch, cu_seqlens)
        qkv = self.qkv(x_mod).view(-1, 3, self.num_heads, self.head_dim)
        attn_out = packed_self_attention(
            qkv,
            cu_seqlens,
            max_seqlen,
            batch_idx,
            pair_bias=pair_bias,
            pair_bias_scale=pair_bias_scale,
            atom_mask=atom_mask,
            dense_slot=dense_slot,
            q_norm=self.q_norm,
            k_norm=self.k_norm,
            canonical_padding=canonical_padding,
        )
        attn_out = self.proj(attn_out.reshape(-1, self.hidden_dim))

        if fused:
            x, h = adaptive(
                x,
                shift_mlp,
                scale_mlp,
                batch_idx,
                cu_seqlens,
                self.norm2.eps,
                attn_out,
                gate_msa,
            )
            return residual(x, self.mlp(h), gate_mlp, batch_idx, cu_seqlens)

        x = _gated_residual(x, attn_out, gate_msa, condition_batch, cu_seqlens)
        mlp_out = self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp, condition_batch, cu_seqlens)
        )
        return _gated_residual(x, mlp_out, gate_mlp, condition_batch, cu_seqlens)


class SymmetricEdgeDecoder(nn.Module):
    """Decode undirected edges from a compact DeepSets-style pair feature."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        distance_dim: int,
        output_dim: int,
        pair_dim: int,
    ):
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.LayerNorm(node_dim),
            nn.Linear(node_dim, pair_dim),
            nn.SiLU(),
        )
        input_dim = 2 * pair_dim + edge_dim + distance_dim
        self.output = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
        )

    def forward(
        self,
        h: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
        edge_embed: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        distance_embed: torch.Tensor,
        *,
        readout=None,
        node_layout=None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Decode symmetric edge features from nodes, bonds, and distances."""
        rows, cols = edge_index
        p = self.node_proj(h)
        if isinstance(edge_embed, tuple):
            tokens, table = edge_embed
            if can_factor_projection(self.output):
                first = factored_edge_projection(
                    p,
                    edge_index,
                    tokens,
                    table,
                    distance_embed,
                    self.output[0],
                    self.output[1],
                    layout=node_layout,
                    defer_sum=fast_training() and readout is not None,
                )
                if readout is not None:
                    return bond_readout_inputs(first, self.output[2], readout)
                return self.output[3](self.output[2](first))
            edge_embed = table[tokens]
        normalized = normalized_edge_features(
            p,
            edge_index,
            edge_embed,
            distance_embed,
            self.output[0],
            next_linear=self.output[1],
        )
        if normalized is not None:
            return self.output[3](self.output[2](self.output[1](normalized)))
        return self.output(
            symmetric_edge_features(p, rows, cols, edge_embed, distance_embed)
        )


class ResidualCoordinateReadout(nn.Module):
    """Predict residual clean coordinates and optionally project out graph COM."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_init_std: float = 0.0,
        center_output: bool = True,
    ):
        super().__init__()
        if output_init_std < 0:
            raise ValueError(
                f"output_init_std must be non-negative, got {output_init_std}"
            )
        self.center_output = center_output
        self.norm = nn.RMSNorm(input_dim, eps=1e-6)
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, 3)
        nn.init.xavier_uniform_(self.hidden.weight)
        nn.init.zeros_(self.hidden.bias)
        if output_init_std == 0:
            nn.init.zeros_(self.output.weight)
        else:
            nn.init.normal_(self.output.weight, mean=0.0, std=output_init_std)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        h: torch.Tensor,
        x_t: torch.Tensor,
        batch: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        """Predict clean coordinates with optional graphwise centering."""
        delta = self.output(F.silu(self.hidden(self.norm(h))))
        x_1 = x_t + delta
        if not self.center_output:
            return x_1
        if num_graphs == 1:
            # Inductor 2.9 can miscompile scatter-mean with one output graph.
            return x_1 - x_1.mean(dim=0, keepdim=True)
        center = scatter(x_1, batch, dim=0, dim_size=num_graphs, reduce="mean")
        return x_1 - center[batch]


class ScopedModule(nn.Module):
    """Keep the scope outside the compiled forward and preserve nn.Module hooks."""

    def __init__(self):
        super().__init__()
        self._performance = current_scope()

    @with_performance
    def __call__(self, *args, **kwargs):
        """Use the bound scope around PyTorch's usual call machinery."""
        return super().__call__(*args, **kwargs)


class DiTBackbone(ScopedModule):
    """Scalar DiT trunk with learned geometry scaling in every layer/head."""

    LORA_TARGETS = ("qkv", "proj", "mlp.gate_value", "mlp.out_proj")

    def __init__(
        self,
        d_input: int,
        d_cond: int,
        d_model: int = 512,
        out_node_nf: int = 256,
        out_edge_nf: int | None = None,
        num_layers: int = 8,
        nhead: int = 16,
        mlp_ratio: float = 4.0,
        in_edge_nf: int = 128,
        rbf_embedding_args: DictConfig | None = None,
        pair_bias_hidden_dim: int = 32,
        pair_bias_all_layers: bool | None = None,
        pair_bias_mode: str | None = None,
        ffn_hidden_dim: int | None = None,
        ffn_multiple_of: int = 64,
        qk_norm: bool = True,
        edge_pair_dim: int | None = None,
        coordinate_output_init_std: float = 0.0,
        center_coordinate_output: bool = True,
        num_atom_types: int | None = 10,
        lora: DictConfig | dict[str, Any] | None = None,
    ):
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")

        self.d_model = d_model
        self.out_node_nf = out_node_nf
        self.out_edge_nf = out_node_nf if out_edge_nf is None else out_edge_nf
        # These two arguments only remain for saved checkpoint configurations.
        # New presets omit both and always use scaling in every layer. Older
        # shared-bias configs supplied all_layers but predate the mode field.
        if pair_bias_mode is None:
            pair_bias_mode = "scale" if pair_bias_all_layers is None else "shared"
        self.pair_bias_all_layers = (
            True if pair_bias_all_layers is None else bool(pair_bias_all_layers)
        )
        if pair_bias_mode not in {"shared", "scale"}:
            raise ValueError(
                f"Pair-bias sweep mode {pair_bias_mode!r} has been retired; "
                "use its archived training source to load that checkpoint"
            )
        if pair_bias_mode != "shared" and not self.pair_bias_all_layers:
            raise ValueError(
                "Layer-specific pair bias requires pair_bias_all_layers=True"
            )
        self.pair_bias_mode = pair_bias_mode
        if self.out_edge_nf <= 0:
            raise ValueError(f"out_edge_nf must be positive, got {self.out_edge_nf}")
        self.input_proj = nn.Sequential(
            nn.Linear(d_input, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_embedding = nn.Sequential(
            nn.Linear(3, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(d_cond, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    d_model,
                    nhead,
                    mlp_ratio=mlp_ratio,
                    ffn_hidden_dim=ffn_hidden_dim,
                    ffn_multiple_of=ffn_multiple_of,
                    qk_norm=qk_norm,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_layer = FinalLayer(d_model, d_model)
        self.node_out = (
            nn.Identity()
            if out_node_nf == d_model
            else nn.Sequential(
                nn.Linear(d_model, out_node_nf),
                nn.SiLU(),
                nn.Linear(out_node_nf, out_node_nf),
            )
        )
        self.rbf_embedding = (
            RBFEmbedding()
            if rbf_embedding_args is None
            else hydra.utils.instantiate(rbf_embedding_args)
        )
        self._rbf_has_dropout = any(
            isinstance(module, nn.Dropout) and module.p > 0
            for module in self.rbf_embedding.modules()
        )
        rbf_out_dim = self.rbf_embedding.out_dim
        self.pair_bias = PairBias(
            rbf_embedding=self.rbf_embedding,
            rbf_out_dim=rbf_out_dim,
            edge_nf=in_edge_nf,
            num_heads=nhead,
            hidden_dim=pair_bias_hidden_dim,
            num_atom_types=num_atom_types,
        )
        if edge_pair_dim is None:
            edge_pair_dim = min(out_node_nf, 256)
        if edge_pair_dim <= 0:
            raise ValueError(f"edge_pair_dim must be positive, got {edge_pair_dim}")
        self.edge_output = SymmetricEdgeDecoder(
            node_dim=out_node_nf,
            edge_dim=in_edge_nf,
            distance_dim=rbf_out_dim,
            output_dim=self.out_edge_nf,
            pair_dim=edge_pair_dim,
        )

        self._initialize_weights()
        # FinalLayer produces a shared latent, not the task prediction itself.
        nn.init.xavier_uniform_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)
        # Build this after the generic initialization so its deliberately zero
        # task projection is preserved at initialization.
        self.pos_out = ResidualCoordinateReadout(
            input_dim=out_node_nf,
            hidden_dim=d_model,
            output_init_std=coordinate_output_init_std,
            center_output=center_coordinate_output,
        )
        # Keep parameter names and initialization compatible with the selected
        # scaling checkpoint and preserve the common model's RNG state.
        if pair_bias_mode == "scale":
            for block in self.blocks:
                block.geometry_scale = nn.Parameter(torch.ones(nhead))
        if lora is not None and bool(lora.get("enabled", False)):
            rank = int(lora.get("rank", 8))
            self.enable_lora(
                rank=rank,
                alpha=float(lora.get("alpha", rank)),
                dropout=float(lora.get("dropout", 0.0)),
                targets=lora.get("targets", self.LORA_TARGETS),
                freeze_base=bool(lora.get("freeze_base", True)),
            )

    def pair_bias_for_layer(self, pair_bias, index):
        """Select a layer's bias while retaining shared geometry computation."""
        if not self.pair_bias_all_layers and index > 0:
            return None
        block = self.blocks[index]
        if self.pair_bias_mode == "scale":
            return scale_pair_bias(pair_bias, block.geometry_scale)
        return pair_bias

    def block_bias(self, pair_bias, index):
        """Share a single bias across layers saved for packed attention backward."""
        if (
            fast_training()
            and torch.is_grad_enabled()
            and self.pair_bias_mode == "scale"
            and pair_bias.is_cuda
        ):
            return pair_bias, self.blocks[index].geometry_scale
        return self.pair_bias_for_layer(pair_bias, index), None

    def enable_lora(
        self,
        *,
        rank: int = 8,
        alpha: float | None = None,
        dropout: float = 0.0,
        targets: tuple[str, ...] | list[str] = LORA_TARGETS,
        freeze_base: bool = True,
    ) -> int:
        """Add LoRA to selected block projections.

        Targets are paths relative to every :class:`DiTBlock`. With
        ``freeze_base=True``, only the low-rank matrices remain trainable inside
        this backbone. Returns their total parameter count.
        """
        if any(lora_layers.iter_lora_layers(self)):
            raise RuntimeError("LoRA is already enabled on this DiT backbone")
        if isinstance(targets, str):
            targets = (targets,)
        targets = tuple(targets)
        if not targets:
            raise ValueError("At least one LoRA target is required")
        if len(set(targets)) != len(targets):
            raise ValueError(f"LoRA targets must be unique, got {targets}")
        unknown = sorted(set(targets) - set(self.LORA_TARGETS))
        if unknown:
            raise ValueError(
                f"Unknown LoRA targets {unknown}; choose from {self.LORA_TARGETS}"
            )
        alpha = float(rank if alpha is None else alpha)
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        if alpha <= 0:
            raise ValueError(f"LoRA alpha must be positive, got {alpha}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"LoRA dropout must be in [0, 1), got {dropout}")
        if freeze_base:
            self.requires_grad_(False)

        for block in self.blocks:
            modules = {
                "qkv": (block, "qkv"),
                "proj": (block, "proj"),
                "mlp.gate_value": (block.mlp, "gate_value"),
                "mlp.out_proj": (block.mlp, "out_proj"),
            }
            for target in targets:
                parent, name = modules[target]
                linear = getattr(parent, name)
                setattr(
                    parent,
                    name,
                    LoRALinear.from_linear(
                        linear,
                        rank=rank,
                        alpha=alpha,
                        dropout=dropout,
                        freeze_base=freeze_base,
                    ),
                )
        return lora_layers.set_lora_trainable(self)

    @property
    def has_lora(self) -> bool:
        """Whether this backbone contains low-rank adapters."""
        return any(lora_layers.iter_lora_layers(self))

    def set_lora_trainable(self, trainable: bool = True) -> int:
        """Toggle gradients for every adapter and return its parameter count."""
        return lora_layers.set_lora_trainable(self, trainable)

    def merge_lora_(self) -> DiTBackbone:
        """Fold all adapters into their base projections for inference."""
        lora_layers.merge_lora_(self)
        return self

    def unmerge_lora_(self) -> DiTBackbone:
        """Restore the separate adapter projections used for training."""
        lora_layers.unmerge_lora_(self)
        return self

    def train(self, mode: bool = True) -> DiTBackbone:
        """Set training mode, unmerging adapters before any optimization."""
        # Never optimize a base weight that already contains its adapter delta.
        if mode:
            self.unmerge_lora_()
        return super().train(mode)

    def _initialize_weights(self) -> None:
        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(_basic_init)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)

        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

        # Keep PairBias non-trivial once adaLN-Zero opens the attention residual.
        nn.init.xavier_uniform_(self.pair_bias.down_proj.weight)

    def encode(
        self,
        a_embed: torch.Tensor,
        x: torch.Tensor,
        cond: torch.Tensor,
        batch: torch.Tensor,
        node_counts: torch.Tensor | None = None,
        *,
        projected: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project packed node inputs and graph conditioning."""
        batch_size = cond.shape[0]
        h = (a_embed if projected else self.input_proj(a_embed)) + self.pos_embedding(x)
        c = self.cond_proj(cond)
        if node_counts is None:
            node_counts = torch.bincount(batch, minlength=batch_size)
        cu_seqlens = F.pad(node_counts.cumsum(dim=0), (1, 0)).to(torch.int32)
        return h, cu_seqlens, c

    def _bias_edges(self, e_embed, projected_tokens=False):
        if isinstance(e_embed, tuple):
            # Apply the attention projection to the same small table. A dense
            # selector avoids a heavily contended scatter into four rows.
            tokens, table = e_embed
            projected = self.pair_bias.edge_to_hidden(table)
            selector = F.one_hot(tokens.long(), num_classes=table.shape[0])
            bias_edges = selector.to(projected.dtype) @ projected
            projected_tokens = True
        else:
            bias_edges = e_embed
        return bias_edges, projected_tokens

    def _bias_layout(self, h, edge_layout, max_seqlen, triangle_bias=False):
        """Share packed molecular attention across conditioned and base training."""
        trim_padding = (
            fast_training()
            and torch.is_grad_enabled()
            and type(self.pair_bias) is PairBias
            and "forward" not in self.pair_bias.__dict__
            and "_scatter_bias" not in self.pair_bias.__dict__
            and not self.pair_bias._forward_hooks
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_forward_pre_hooks
        )
        pack_bias = (
            TRITON_AVAILABLE
            and trim_padding
            and self.training
            and self.pair_bias_mode == "scale"
            and not triangle_bias
            and dense_index_enabled()
            and edge_layout is not None
            and 0 < max_seqlen <= 128
            and h.is_cuda
            and torch.cuda.get_device_capability(h.device) == (8, 9)
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and not torch.are_deterministic_algorithms_enabled()
            and can_reuse_rows(self.pair_bias)
            and all(
                type(block) is DiTBlock
                and can_reuse_rows(block)
                and block.num_heads == 16
                and block.head_dim == 32
                and type(block.q_norm) is nn.RMSNorm
                and type(block.k_norm) is nn.RMSNorm
                and can_reuse_rows(block.q_norm)
                and can_reuse_rows(block.k_norm)
                for block in self.blocks
            )
        )
        return trim_padding, pack_bias

    def _node_layout(self, h, pairs, node_counts, batch):
        """Offsets for reducing gradients over all pairs incident to each atom."""
        node_layout = None
        if (
            TRITON_AVAILABLE
            and fast_training()
            and self.training
            and torch.is_grad_enabled()
            and isinstance(pairs, tuple)
            and h.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and type(self.edge_output) is SymmetricEdgeDecoder
            and self.edge_output.output[1].out_features == 256
            and pairs[0].numel() > 0
        ):
            counts = node_counts.long()
            pair_counts = counts * (counts - 1) // 2
            node_layout = torch.stack(
                (
                    counts.cumsum(0) - counts,
                    counts,
                    pair_counts.cumsum(0) - pair_counts,
                ),
                dim=1,
            )[batch].contiguous()
        return node_layout

    def decode(
        self,
        h: torch.Tensor,
        c: torch.Tensor,
        batch_idx: torch.Tensor,
        x: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
        e_embed: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        distance_embed: torch.Tensor,
        *,
        readout=None,
        node_layout=None,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ]:
        """Apply the node, position, and undirected-edge output projections."""
        h = self.node_out(self.final_layer(h, c, batch_idx))
        # Preserve independent dropout draws for custom stochastic RBF configs.
        # Shipped configs use dropout=0 and take the one-pass reuse path.
        if self.training and self._rbf_has_dropout:
            rows, cols = edge_index
            distance_embed = self.rbf_embedding((x[rows] - x[cols]).norm(dim=1))
        options = {}
        if readout is not None:
            options["readout"] = readout
        if node_layout is not None:
            options["node_layout"] = node_layout
        e_out = self.edge_output(h, edge_index, e_embed, distance_embed, **options)
        return h, self.pos_out(h, x, batch_idx, c.shape[0]), e_out

    def forward(
        self,
        a_embed: torch.Tensor,
        x: torch.Tensor,
        cond: torch.Tensor,
        edge_index: tuple[torch.Tensor, torch.Tensor],
        e_embed: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        batch: torch.Tensor,
        max_seqlen: int,
        atom_types: torch.Tensor | None = None,
        node_counts: torch.Tensor | None = None,
        edge_layout: tuple[torch.Tensor, torch.Tensor] | None = None,
        defer_edges: bool = False,
        condition_by_size: bool = False,
        triangle_bias: bool = False,
        lean_generation: bool = False,
        projected_tokens: bool = False,
        readout=None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        torch.Tensor,
    ]:
        """Return nodes, positions, decoded pairs and the directed index map.

        Deferred inference returns the two decoder inputs in the last two
        slots. The integrator supplies endpoints in the same triangle order.
        """
        if node_counts is None:
            node_counts = torch.bincount(batch, minlength=cond.shape[0])
        h, cu_seqlens, c = self.encode(
            a_embed, x, cond, batch, node_counts, projected=projected_tokens
        )
        batch_size = node_counts.shape[0]
        condition_index = node_counts[batch] if condition_by_size else None
        triu_edge_positions, full_to_triu = edge_layout or batched_triu_edge_layout(
            edge_index, batch, node_counts
        )
        dense_slot = (
            compute_dense_index(batch, batch_size, max_seqlen, node_counts)
            if dense_index_enabled()
            else None
        )
        bias_edges, projected_tokens = self._bias_edges(e_embed, projected_tokens)
        trim_padding, pack_bias = self._bias_layout(
            h, edge_layout, max_seqlen, triangle_bias
        )
        pair_bias, atom_mask, distance_embed = self.pair_bias(
            x,
            edge_index,
            bias_edges,
            batch,
            batch_size,
            max_seqlen,
            atom_types=atom_types,
            lengths=node_counts,
            dense_slot=dense_slot,
            triu_edge_positions=triu_edge_positions,
            compact_embedding=edge_layout is not None,
            canonical_triangle=triangle_bias,
            projected_edges=projected_tokens,
            **({"packed_squares": True} if pack_bias else {}),
        )

        for idx, block in enumerate(self.blocks):
            if (triangle_bias or pack_bias) and self.pair_bias_mode == "scale":
                bias, scale = pair_bias, block.geometry_scale
            else:
                bias, scale = self.block_bias(pair_bias, idx)
            h = block(
                h,
                c,
                batch,
                cu_seqlens,
                max_seqlen,
                pair_bias=bias,
                pair_bias_scale=scale,
                atom_mask=atom_mask,
                dense_slot=dense_slot,
                condition_index=condition_index,
                canonical_padding=lean_generation
                or (
                    trim_padding and bias is pair_bias and not block._forward_pre_hooks
                ),
            )

        pairs = e_embed if edge_layout is not None else e_embed[triu_edge_positions]
        if defer_edges:
            h = self.node_out(
                self.final_layer(
                    h, c, batch if condition_index is None else condition_index
                )
            )
            return h, self.pos_out(h, x, batch, batch_size), pairs, distance_embed

        triu_edge_index = (
            edge_index[0][triu_edge_positions],
            edge_index[1][triu_edge_positions],
        )
        node_layout = self._node_layout(h, pairs, node_counts, batch)
        outputs = self.decode(
            h,
            c,
            batch,
            x,
            triu_edge_index,
            pairs,
            distance_embed,
            readout=readout,
            node_layout=node_layout,
        )
        return *outputs, full_to_triu


# ---------------------------------------------------------------------------
#  Embedding and complete model
# ---------------------------------------------------------------------------


class DiTEmbedding(nn.Module):
    """Embedding module for DiT.

    Produces atom embeddings, edge embeddings, and a *graph-level* conditioning
    vector (time + node count).

    Conditioning remains graph-level so ``DiTBackbone`` can feed it through
    adaLN without duplicating it across packed nodes.
    """

    def __init__(
        self,
        atom_type_embedding_args: DictConfig,
        edge_type_embedding_args: DictConfig,
        time_embedding_args: DictConfig,
        node_count_embedding_args: DictConfig,
        incident_bond_embedding: bool = False,
    ):
        super().__init__()
        self.atom_type_embedding = hydra.utils.instantiate(atom_type_embedding_args)
        self.edge_type_embedding = hydra.utils.instantiate(edge_type_embedding_args)
        self.time_embedding = hydra.utils.instantiate(time_embedding_args)
        self.node_count_embedding = hydra.utils.instantiate(node_count_embedding_args)
        self.incident_bond_projection = None
        if incident_bond_embedding:
            if int(edge_type_embedding_args.num_embeddings) < 2:
                raise ValueError("Incident-bond embeddings require bond tokens")
            atom_dim = (
                atom_type_embedding_args.get("out_dim")
                or atom_type_embedding_args.embedding_dim
            )
            edge_dim = (
                edge_type_embedding_args.get("out_dim")
                or edge_type_embedding_args.embedding_dim
            )
            self.incident_bond_projection = nn.Linear(
                int(edge_dim), int(atom_dim), bias=False
            )
            nn.init.zeros_(self.incident_bond_projection.weight)

    def forward(
        self,
        mols: ChemBatch,
        t: torch.Tensor,
        *,
        edge_positions: torch.Tensor | None = None,
        count_limit: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            a_embed: (N, atom_dim) atom embeddings (per-node)
            e_embed: (E, edge_dim) edge embeddings (per-edge)
            cond: (B, cond_dim) graph-level conditioning vector
        """
        a, e = mols.a, mols.e

        a_embed = self.atom_type_embedding(a)
        e_embed = self.edge_type_embedding(
            e if edge_positions is None else e[edge_positions]
        )
        if self.incident_bond_projection is not None:
            # Reuse the same edge embeddings supplied to attention and the
            # pair decoder. NO_BOND contributes nothing to the incident sum.
            incident = e_embed.new_zeros((a.shape[0], e_embed.shape[-1]))
            bonded_embeddings = e_embed * (e != 0).unsqueeze(-1)
            # Edges are directed and symmetric: summing each row counts every
            # neighbour once at its receiving node. Keep sums, not averages.
            incident.index_add_(0, mols.edge_index[0], bonded_embeddings)
            a_embed = a_embed + self.incident_bond_projection(incident)

        return (
            a_embed,
            e_embed,
            self.condition(mols.num_nodes_per_graph, t, count_limit),
        )

    def condition(self, counts, t, count_limit):
        """Embed one row per graph or per distinct possible size."""
        if count_limit is None:
            t_embed = self.time_embedding(t)
        else:
            # The unconditional sampler advances every graph on the same grid.
            # Its entire conditioning vector is a function of the atom count.
            # A changing matrix height at 64 rows causes Inductor to compile
            # another graph in the middle of a trajectory. Use one small table
            # across that boundary and still allow larger molecules.
            rows = count_limit + 1
            if torch.compiler.is_compiling():
                rows = max(128, rows)
            counts = torch.arange(rows, device=counts.device)
            t_embed = self.time_embedding(t[:1]).expand(rows, -1)
        n_embed = self.node_count_embedding(counts)

        cond = torch.cat([t_embed, n_embed], dim=-1)

        return cond


# ---------------------------------------------------------------------------
#  Complete model
# ---------------------------------------------------------------------------


def accepts_training_rows(forward):
    """Mark a forward that honors both class_edges and insertion_rows.

    Opt in on the method so subclasses overriding it keep dense predictions
    unless their new implementation also forwards both selectors.
    """
    forward.accepts_training_rows = True
    return forward


class DiTBackboneWithHeads(InsertionEdgePredictorMixin, ScopedModule):
    """Full DiT Model: Embedding -> DiT Backbone -> Prediction Heads.

    This is the public model assembled by ``model=backbones/dit``.
    """

    def __init__(
        self,
        atom_type_embedding_args: DictConfig,
        edge_type_embedding_args: DictConfig,
        time_embedding_args: DictConfig,
        node_count_embedding_args: DictConfig,
        backbone_model_args: DictConfig,
        heads_args: DictConfig,
        insertion_head_args: DictConfig,
        ins_edge_head_args: DictConfig,
        incident_bond_embedding: bool = False,
    ):
        super().__init__()

        self.embedding_backbone = DiTEmbedding(
            atom_type_embedding_args=atom_type_embedding_args,
            edge_type_embedding_args=edge_type_embedding_args,
            time_embedding_args=time_embedding_args,
            node_count_embedding_args=node_count_embedding_args,
            incident_bond_embedding=incident_bond_embedding,
        )

        self.backbone = hydra.utils.instantiate(backbone_model_args)
        self.heads = hydra.utils.instantiate(heads_args)
        self.insertion_head = hydra.utils.instantiate(insertion_head_args)
        self.ins_edge_head = hydra.utils.instantiate(ins_edge_head_args)

    def freeze_pretrained(self) -> int:
        """Freeze the loaded model while leaving DiT LoRA matrices trainable."""
        before = sum(p.numel() for p in self.parameters() if p.requires_grad)
        self.requires_grad_(False)
        self.backbone.set_lora_trainable()
        after = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return before - after

    def output_head_modules(self) -> tuple[nn.Module, ...]:
        """Return prediction heads, including the backbone's coordinate readout."""
        return (
            self.heads,
            self.insertion_head,
            self.ins_edge_head,
            self.backbone.pos_out,
        )

    def set_output_heads_trainable(self, trainable: bool = True) -> int:
        """Set head trainability, returning the number of parameters changed."""
        before = sum(p.numel() for p in self.parameters() if p.requires_grad)
        for head in self.output_head_modules():
            head.requires_grad_(trainable)
        after = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return abs(after - before)

    def initialize_output_priors(self, distributions) -> None:
        """Initialize categorical outputs from training-set marginal priors."""
        self.heads.initialize_class_priors(
            atom=distributions.atom_type_distribution,
            charge=distributions.charge_type_distribution,
            edge=distributions.edge_type_distribution,
        )
        self.insertion_head.initialize_class_priors(
            atom=distributions.atom_type_distribution,
            charge=distributions.charge_type_distribution,
        )
        self.ins_edge_head.initialize_edge_prior(distributions.edge_type_distribution)

    def embed_inputs(self, mols_t: ChemBatch, t: torch.Tensor):
        """Embed molecular inputs and graph conditions; scalar tasks may extend this."""
        return self.embedding_backbone(mols_t, t)

    @staticmethod
    def _can_factor_edges(backbone):
        """Only bypass the standard embedding projection for a compatible decoder."""
        return (
            fast_training()
            and type(backbone) is DiTBackbone
            and type(backbone.edge_output) is SymmetricEdgeDecoder
            and type(backbone.pair_bias) is PairBias
            and type(backbone.pair_bias.edge_to_hidden) is nn.Linear
            and can_reuse_rows(backbone)
            and can_reuse_rows(backbone.edge_output)
            and can_reuse_rows(backbone.pair_bias)
            and can_reuse_rows(backbone.pair_bias.edge_to_hidden)
            and can_factor_projection(backbone.edge_output.output)
        )

    def _readout_options(
        self, backbone, x, e_embed, edge_layout, class_edges, unique_class_edges
    ):
        options = {}
        if (
            TRITON_AVAILABLE
            and unique_class_edges
            and class_edges is not None
            and self.training
            and torch.is_grad_enabled()
            and isinstance(e_embed, tuple)
            and e_embed[0].numel() > 0
            and type(self.heads) is MultiHeadModule
            and can_reuse_rows(self.heads)
            and x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            readout = self.heads.bond_readout(
                backbone.edge_output.output, edge_layout[1], class_edges
            )
            if readout is not None:
                options["readout"] = readout
        return options

    def _embed_graph(self, mols, t, edge_cond=None, *, count_limit=None, factor=False):
        """Select one token per pair before expanding it to a wide feature row."""
        embedding = self.embedding_backbone
        if (
            fast_enabled()
            and edge_cond is None
            and type(self).embed_inputs is DiTBackboneWithHeads.embed_inputs
            and "embed_inputs" not in self.__dict__
            and type(embedding) is DiTEmbedding
            and can_reuse_rows(embedding)
            and embedding.incident_bond_projection is None
            and type(embedding.edge_type_embedding) is Embedding
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_forward_pre_hooks
            and not nn.modules.module._global_backward_hooks
            and not nn.modules.module._global_backward_pre_hooks
            and all(
                can_reuse_rows(layer)
                for layer in embedding.edge_type_embedding.modules()
            )
        ):
            if self.training and hasattr(mols, "_training_upper"):
                layout = mols._training_upper, mols._training_inverse
            elif hasattr(mols, "_replay_layout"):
                layout = mols._replay_layout
            else:
                layout = batched_triu_edge_layout(
                    mols.edge_index, mols.batch, mols.num_nodes_per_graph
                )
            if factor and embedding.edge_type_embedding.emb.num_embeddings <= 64:
                layer = embedding.edge_type_embedding
                table = layer.projection(layer.emb.weight)
                tokens = mols.e[layout[0]]
                return (
                    embedding.atom_type_embedding(mols.a),
                    (tokens, table),
                    embedding.condition(mols.num_nodes_per_graph, t, count_limit),
                ), layout
            return embedding(
                mols, t, edge_positions=layout[0], count_limit=count_limit
            ), layout
        if count_limit is not None:
            return embedding(mols, t, count_limit=count_limit), None
        return self.embed_inputs(mols, t), None

    def generation_tables(self):
        """Project the small vocabularies once per trajectory, outside Dynamo.

        The base encoder adds coordinates *after* the atom MLP. The edge
        projection precedes the pair-specific atom and distance terms.
        """
        emb = self.embedding_backbone
        if (
            not fast_enabled()
            or type(emb) is not DiTEmbedding
            or type(self.backbone) is not DiTBackbone
            or emb.incident_bond_projection is not None
            or type(emb.atom_type_embedding) is not Embedding
            or type(emb.edge_type_embedding) is not Embedding
            or "embed_inputs" in self.__dict__
            or "forward" in emb.__dict__
            or self.training
            or torch.is_grad_enabled()
        ):
            return None

        def table(layer):
            weight = layer.emb.weight
            return layer(torch.arange(weight.size(0), device=weight.device))

        atoms = self.backbone.input_proj(table(emb.atom_type_embedding))
        edges = table(emb.edge_type_embedding)
        tables = atoms, edges, self.backbone.pair_bias.edge_to_hidden(edges)
        # A candidate batch can start with exactly as many edits as bond
        # types. Keep fixed vocabulary sizes independent of dynamic graph
        # and edit counts when Inductor traces the model and the decoder.
        for values in tables:
            torch._dynamo.mark_static(values)
        return tables

    def decode_edge_subset(
        self, h, edge_features, distances, endpoints, subset, *, defer_types=False
    ):
        """Score candidate edits and return their type logits or shared features."""
        if isinstance(edge_features, tuple):
            tokens, table = edge_features
            selected = tokens[subset]
            bonds = (
                (selected, table)
                if fast_training()
                and type(self.backbone.edge_output) is SymmetricEdgeDecoder
                and can_reuse_rows(self.backbone.edge_output)
                else table[selected]
            )
        else:
            bonds = edge_features[subset]
        features = self.backbone.edge_output(
            h, (endpoints[0], endpoints[1]), bonds, distances[subset]
        )
        if defer_types:
            return self.heads.project_one("do_sub_e_head", features).flatten(), features
        out = self.heads.project_edges(features, h.shape[0])
        return out["do_sub_e_head"].flatten(), out["edge_type_head"]

    @accepts_training_rows
    def forward(
        self,
        mols_t: ChemBatch,
        t: torch.Tensor,
        max_seqlen: int | None = None,
        *,
        defer_edges: bool = False,
        prune_generation: bool = False,
        lean_generation: bool = False,
        token_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        class_edges: torch.Tensor | None = None,
        unique_class_edges: bool = False,
        insertion_rows: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Return all predictions unless an internal caller requests a subset.

        With ``defer_edges``, the sampler gets decoder inputs instead of edge
        logits. Pruned generation also defers insertion content and can share
        conditioning across equal-size graphs when time is a broadcast view.
        With independent adapters, ``class_edges`` returns class logits in
        the requested order and edit logits in canonical pair order.
        Only the supervised upper-triangle selector sets unique_class_edges.
        ``insertion_rows`` selects supervised spawns in target order, including
        repeats for mixture targets.
        """
        if token_tables is not None and not lean_generation:
            raise ValueError("Token tables require lean generation")
        if lean_generation and not prune_generation:
            raise ValueError("Lean generation requires pruned sampling")
        if prune_generation and not defer_edges:
            raise ValueError("Pruned sampling requires deferred edge decoding")
        if defer_edges and (
            class_edges is not None
            or insertion_rows is not None
            or torch.is_grad_enabled()
            or self.training
        ):
            raise ValueError(
                "Deferred decoding requires inference without class labels"
            )
        x, a, _c, _e, edge_index, batch = mols_t.unpack()
        # max_seqlen must be a precomputed Python int on the compiled (training)
        # path: computing it here reads segment_lengths -> .item()
        # (aten._local_scalar_dense), which fails torch.compile's backend and drops
        # the whole DiT to eager. Eager callers (sampling) leave it None.
        if max_seqlen is None:
            max_seqlen = mols_t.max_seqlen

        embedding = self.embedding_backbone
        by_size = (
            prune_generation
            and t.stride(0) == 0
            and type(self).embed_inputs is DiTBackboneWithHeads.embed_inputs
            and "embed_inputs" not in self.__dict__
            and type(embedding) is DiTEmbedding
            and type(embedding.time_embedding) is TimeEmbedding
            and type(embedding.node_count_embedding) is ExtrapolatableCountEmbedding
        )
        limit = max_seqlen if by_size else None
        if token_tables is None:
            factor = not defer_edges and self._can_factor_edges(self.backbone)
            (a_embed, e_embed, cond), edge_layout = self._embed_graph(
                mols_t, t, count_limit=limit, factor=factor
            )
        else:
            atoms, bonds, projected = token_tables
            edge_layout = batched_triu_edge_layout(
                edge_index, batch, mols_t.num_nodes_per_graph
            )
            tokens = _e[edge_layout[0]]
            a_embed, e_embed = atoms[a], projected[tokens]
            cond = embedding.condition(mols_t.num_nodes_per_graph, t, limit)

        edge_index_tuple = (edge_index[0], edge_index[1])
        options = self._readout_options(
            self.backbone, x, e_embed, edge_layout, class_edges, unique_class_edges
        )

        h, x_out, edges, layout_or_distances = self.backbone(
            a_embed,
            x,
            cond,
            edge_index_tuple,
            e_embed,
            batch,
            max_seqlen,
            atom_types=a,
            node_counts=mols_t.num_nodes_per_graph,
            edge_layout=edge_layout,
            defer_edges=defer_edges,
            condition_by_size=by_size,
            triangle_bias=prune_generation,
            projected_tokens=token_tables is not None,
            lean_generation=lean_generation,
            **options,
        )

        outputs = self._assemble_outputs(
            h,
            x_out,
            None if defer_edges else edges,
            None if defer_edges else layout_or_distances,
            x,
            batch,
            edge_index_tuple,
            class_edges=class_edges,
            defer_insertions=prune_generation,
            defer_charge=lean_generation,
            insertion_rows=insertion_rows,
        )
        if defer_edges:
            inputs = edges if token_tables is None else (tokens, bonds)
            outputs["edge_inputs"] = (inputs, layout_or_distances)
        if prune_generation:
            outputs["edge_layout"] = edge_layout
        return outputs
