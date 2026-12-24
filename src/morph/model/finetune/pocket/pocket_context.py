"""Encode fixed protein atoms while leaving replay examples unconditional."""

from __future__ import annotations

import hydra
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import to_dense_batch

from morph.model.backbones.conditional_dit import (
    PackedContext,
    _can_compact,
    can_pack_geometry,
)
from morph.model.finetune.base import (
    ConditioningDiTBackboneWithHeads,
    DistanceAttnBias,
    LightweightContextEncoder,
    build_distance_attn_bias,
)
from morph.model.layers.attention import compute_dense_index
from morph.model.layers.symmetric_edges import can_reuse_rows


class PocketContextEncoder(LightweightContextEncoder):
    """Protein atom encoder supporting empty context rows and entire empty batches."""

    def can_pack(self):
        """Only replace the built-in, dropout-free pre-norm transformer."""
        if not _can_compact(self) or self.biased_blocks is not None:
            return False
        return self.attn is None or (
            type(self.attn) is nn.TransformerEncoder
            and self.attn.norm is not None
            and torch.backends.cuda.flash_sdp_enabled()
            and torch.backends.cuda.is_flash_attention_available()
            and hasattr(torch.ops.aten, "_flash_attention_forward")
            and all(
                type(layer) is nn.TransformerEncoderLayer
                and layer.norm_first
                and type(layer.self_attn) is nn.MultiheadAttention
                and layer.self_attn.batch_first
                and layer.self_attn.in_proj_weight is not None
                and layer.self_attn.bias_k is None
                and not layer.self_attn.add_zero_attn
                and layer.self_attn.dropout == 0
                and layer.self_attn.head_dim % 8 == 0
                and layer.self_attn.head_dim <= 128
                for layer in self.attn.layers
            )
        )

    def encode_packed(self, pocket):
        """Attend within each real pocket, reusing the encoder's existing weights."""
        tokens = self.token_proj(self.base_feats(pocket.a, pocket.c, pocket.x))
        if self.attn is None:
            return tokens
        offsets, length = pocket._key_offsets, pocket.max_seqlen
        for layer in self.attn.layers:
            mha = layer.self_attn
            qkv = F.linear(layer.norm1(tokens), mha.in_proj_weight, mha.in_proj_bias)
            q, k, v = qkv.view(-1, 3, mha.num_heads, mha.head_dim).unbind(1)
            attended = torch.ops.aten._flash_attention_forward(
                q, k, v, offsets, offsets, length, length, 0.0, False, False
            )[0]
            tokens = tokens + mha.out_proj(attended.flatten(1))
            tokens = tokens + layer.linear2(
                layer.activation(layer.linear1(layer.norm2(tokens)))
            )
        return self.attn.norm(tokens)

    @torch.compiler.disable
    def forward(self, pocket):
        """Mask absent context without NaNs or unused parameters in replay batches."""
        tokens = self.token_proj(self.base_feats(pocket.a, pocket.c, pocket.x))
        dense, mask = to_dense_batch(
            tokens,
            pocket.batch,
            batch_size=pocket.num_graphs,
            max_num_nodes=max(1, pocket.max_seqlen),
        )
        # Keep a zero-gradient dependency even when the input has no atoms.
        dense = dense + tokens.sum() * 0.0
        safe_mask = mask.clone()
        safe_mask[~mask.any(dim=1), 0] = True
        active = getattr(pocket, "_active_graphs", None)
        if (
            active is not None
            and self.training
            and torch.is_grad_enabled()
            and self.attn is not None
            and _can_compact(self.attn)
        ):
            encoded = self.apply_self_attn(
                dense.index_select(0, active), safe_mask.index_select(0, active)
            )
            dense = encoded.new_zeros(dense.shape).index_copy(0, active, encoded)
        else:
            dense = self.apply_self_attn(dense, safe_mask)
        return dense.masked_fill(~mask.unsqueeze(-1), 0.0), mask


class PocketConditionalDiTBackboneWithHeads(ConditioningDiTBackboneWithHeads):
    """Cross-attend to a pocket, with exact adapter bypass for empty context rows."""

    def __init__(
        self,
        *args,
        encoder_args,
        use_distance_bias=True,
        dist_bias_init_gamma=1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.encoder = hydra.utils.instantiate(encoder_args)
        self.dist_bias = (
            DistanceAttnBias(dist_bias_init_gamma) if use_distance_bias else None
        )

    def _replay_context(self, mol, pocket):
        """Preserve FP32 rollout distances and recompute all trainable features."""
        keys = pocket.max_seqlen
        if not hasattr(mol, "_replay_geometry"):
            slots = None
            if len(pocket.x) == mol.num_graphs * keys:
                y = pocket.x.reshape(mol.num_graphs, keys, 3)
                key_offsets = (
                    torch.arange(mol.num_graphs + 1, device=y.device, dtype=torch.int32)
                    * keys
                )
            else:
                counts = pocket.num_nodes_per_graph
                # Check once per immutable snapshot. An unconditional row
                # also needs the adapter bypass in the ordinary masked path.
                if (counts == 0).any():
                    mol._replay_geometry = None
                    return None
                y, _ = to_dense_batch(
                    pocket.x,
                    pocket.batch,
                    batch_size=mol.num_graphs,
                    max_num_nodes=keys,
                )
                slots = compute_dense_index(pocket.batch, mol.num_graphs, keys, counts)
                key_offsets = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
            x, _ = to_dense_batch(
                mol.x,
                mol.batch,
                batch_size=mol.num_graphs,
                max_num_nodes=mol.max_seqlen,
            )
            offsets = F.pad(
                mol.num_nodes_per_graph.cumsum(0, dtype=torch.int32), (1, 0)
            )
            local = torch.arange(len(mol.x), device=x.device) - offsets[mol.batch]
            d2 = torch.cdist(y, x).square()[mol.batch, :, local]
            mol._replay_geometry = (d2.contiguous(), offsets, key_offsets, slots)
        if mol._replay_geometry is None:
            return None
        d2, offsets, key_offsets, slots = mol._replay_geometry
        tokens, _ = self.encoder(pocket)
        tokens = tokens.flatten(0, 1)
        if slots is not None:
            tokens = tokens.index_select(0, slots)
        return PackedContext(
            tokens,
            d2,
            None,
            F.softplus(self.dist_bias.raw_gamma),
            offsets,
            key_offsets,
            keys,
            None,
        )

    @torch.compiler.disable
    def _encode_pocket(self, mols_t, *, allow_packing=True):
        pocket = mols_t.contexts["pocket"]
        replay = not self.training and hasattr(mols_t, "_replay_layout")
        if (
            allow_packing
            and (self.training or replay)
            and type(self.encoder) is PocketContextEncoder
            and type(self.dist_bias) is DistanceAttnBias
            and self.dist_bias.raw_gamma.dtype == torch.float32
            and self.dist_bias.raw_gamma.ndim == 0
            and can_reuse_rows(self.dist_bias)
            and can_pack_geometry(
                self.backbone.cross_attn_blocks, mols_t, pocket, replay=replay
            )
            and (_can_compact(self.encoder) if replay else self.encoder.can_pack())
        ):
            if replay:
                replay_ctx = self._replay_context(mols_t, pocket)
                if replay_ctx is not None:
                    return replay_ctx, None, None
            else:
                selected = getattr(pocket, "_active_queries", None)
                x = mols_t.x if selected is None else mols_t.x.index_select(0, selected)
                packed = PackedContext(
                    self.encoder.encode_packed(pocket),
                    x.contiguous(),
                    pocket.x.contiguous(),
                    F.softplus(self.dist_bias.raw_gamma),
                    pocket._query_offsets,
                    pocket._key_offsets,
                    pocket.max_seqlen,
                    selected,
                )
                return packed, None, None
        tokens, mask = self.encoder(pocket)
        bias = None
        if self.dist_bias is not None:
            bias = build_distance_attn_bias(
                self.dist_bias,
                mols_t.x,
                mols_t.batch,
                int(mols_t.max_seqlen),
                pocket.x,
                pocket.batch,
                tokens.shape[1],
                tokens.shape[0],
            )
        return tokens, mask, bias

    def _build_conditioning(self, mols_t, cond, force_uncond):
        if (
            not force_uncond
            and "pocket" in mols_t.contexts
            and cond["cond_tokens"] is None
        ):
            tokens, mask, bias = self._encode_pocket(
                mols_t,
                allow_packing=cond["cond_token_mask"] is None
                and cond["cond_token_attn_bias"] is None,
            )
            cond["cond_tokens"] = tokens
            if isinstance(tokens, PackedContext):
                return cond
            if cond["cond_token_mask"] is None:
                cond["cond_token_mask"] = mask
                # Only the built-in mask is known to match the loader's rows.
                pocket = mols_t.contexts["pocket"]
                if (
                    self.training
                    and torch.is_grad_enabled()
                    and type(self.encoder) is PocketContextEncoder
                    and hasattr(pocket, "_active_graphs")
                    and can_reuse_rows(self.encoder)
                ):
                    cond["context_rows"] = pocket._active_graphs, pocket._active_queries
            if cond["cond_token_attn_bias"] is None:
                cond["cond_token_attn_bias"] = bias
        return cond
