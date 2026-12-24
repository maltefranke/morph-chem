import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from morph.model.layers import TRITON_AVAILABLE
from morph.model.layers.symmetric_edges import _warn_only, can_reuse_rows
from morph.performance import (
    fast_training,
)


class Embedding(nn.Module):
    """
    Advanced embedding layer for node features.

    Structure:
    Input Indices -> Lookup -> Linear -> Norm -> Activation -> Dropout -> Output
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        out_dim: int = 128,
        dropout: float = 0.0,
    ):
        """
        Args:
            num_embeddings: Vocabulary size (e.g., number of unique node types).
            embedding_dim: Size of the initial lookup vector.
            out_dim: Size of the output vector (if None, typically matches
                embedding_dim).
            dropout: Probability of dropout.
        """
        super().__init__()

        # Explicit None keeps the input dimension instead of the GEOM output size.
        if out_dim is None:
            out_dim = embedding_dim

        # 1. The Base Lookup
        self.emb = nn.Embedding(num_embeddings, embedding_dim)

        # 2. The Feature Projection Block (MLP)
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Optional: Initialize weights specifically for embeddings if needed
        self._init_weights()

    def _init_weights(self):
        # Xavier initialization often works better than default for projections
        nn.init.xavier_uniform_(self.emb.weight)
        for module in self.projection.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

    def forward(self, x):
        """Project categorical tokens with independent dropout per occurrence."""
        # Molecular vocabularies are tiny and contain many repeated tokens.
        # Project each category once. Training's dense lookup avoids Inductor's
        # expensive repeated-index embedding backward in deterministic mode.
        # Keep independent dropout draws per occurrence during training, and
        # avoid a large one-hot allocation for non-molecular vocabularies.
        stochastic = self.training and any(
            isinstance(layer, nn.Dropout) and layer.p > 0 for layer in self.projection
        )
        if (
            stochastic
            or self.emb.num_embeddings > 64
            or x.dtype not in (torch.int32, torch.int64)
        ):
            return self.projection(self.emb(x))
        table = self.projection(self.emb.weight)
        if not torch.is_grad_enabled():
            # Match the dense lookup's autocast output (normalization may have
            # promoted the projected table back to FP32).
            if (
                torch.is_autocast_enabled(table.device.type)
                and table.dtype != torch.float64
            ):
                table = table.to(torch.get_autocast_dtype(table.device.type))
            return F.embedding(x, table)
        selector = F.one_hot(x.long(), num_classes=self.emb.num_embeddings)
        return selector.to(table.dtype) @ table


class SinusoidalEncoding(nn.Module):
    """
    The mathematical engine for sinusoidal embeddings.
    Computes: [sin(x*w0), cos(x*w0), sin(x*w1), cos(x*w1)...]
    """

    def __init__(self, embedding_dim: int, max_period: float = 5000.0):
        super().__init__()
        if embedding_dim % 2 != 0:
            raise ValueError(f"Embedding dimension {embedding_dim} must be even.")

        self.embedding_dim = embedding_dim
        half_dim = embedding_dim // 2

        # Calculate frequencies (DDPM style / Vaswani style)
        # We want frequencies ranging from 1 to 1/max_period
        # The formula creates a geometric progression of frequencies
        lambda_max = max_period

        # Derived from: exp(-2 * i / d * ln(10000))
        # This matches the JAX 'half_dim - 1' logic for exact boundary alignment
        exponent = -math.log(lambda_max) * torch.arange(
            start=0, end=half_dim, dtype=torch.float32
        )
        exponent = exponent / (half_dim - 1)

        freqs = torch.exp(exponent)

        # Register as fixed buffer (not a learnable parameter)
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [Batch, 1] (values can be float or int)

        Returns:
            Tensor of shape [Batch, embedding_dim]
        """
        # x: [Batch, 1], freqs: [Half_Dim]
        # args: [Batch, Half_Dim]
        args = x.float() * self.freqs.unsqueeze(0)

        # Concatenate sin and cos -> [Batch, Dim]
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

        return embedding


class ExtrapolatableCountEmbedding(nn.Module):
    """Count embedding designed to extrapolate slightly outside the training range.

    A naive sinusoidal count embedding whose shortest period is ``2π`` (a
    geometric series of frequencies starting at ``freq=1``) produces aliased,
    non-monotonic features for small integer counts (e.g. QM9 with counts in
    ``[3, 29]``): neighbouring counts map to unrelated sin/cos patterns, and
    counts just outside the training support land on patterns the downstream
    linear projection has never seen — so it cannot extrapolate.

    This module fixes both issues:

    * It uses a **low-frequency** Fourier basis whose shortest period is larger
      than the expected training support (``min_period``), so every dimension
      varies smoothly over the training range and its immediate neighbourhood.
    * It concatenates a **raw normalised scalar** ``count / max_count``, giving
      the MLP a strictly linear (monotonic, unbounded) axis to extrapolate
      along — the Fourier basis only contributes local precision within range.

    Defaults follow GEOM-Drugs: ``min_period=128``, ``max_period=1024``, and
    ``max_count=96``. The QM9 recipe explicitly selects its smaller count range.

    Input:  Long / Float Tensor ``[Batch]`` or ``[Batch, 1]``.
    Output: Float Tensor ``[Batch, out_dim]``.
    """

    def __init__(
        self,
        embedding_dim: int,
        out_dim: int = 128,
        min_period: float = 128.0,
        max_period: float = 1024.0,
        max_count: float = 96.0,
    ):
        super().__init__()
        if out_dim is None:
            out_dim = embedding_dim
        if embedding_dim % 2 != 0:
            raise ValueError(
                f"embedding_dim {embedding_dim} must be even (sin/cos pairs)."
            )
        if min_period <= 0 or max_period < min_period:
            raise ValueError(
                f"Expected 0 < min_period <= max_period, got "
                f"min_period={min_period}, max_period={max_period}."
            )
        if max_count <= 0:
            raise ValueError(f"max_count must be > 0, got {max_count}.")

        self.embedding_dim = embedding_dim
        self.out_dim = out_dim
        self.min_period = float(min_period)
        self.max_period = float(max_period)
        self.max_count = float(max_count)

        # Log-spaced periods in [min_period, max_period].  Highest frequency
        # has the *shortest* period (= min_period), ensuring every component
        # stays in a monotonic half-cycle across [0, max_count].
        half_dim = embedding_dim // 2
        if half_dim == 1:
            periods = torch.tensor([min_period], dtype=torch.float32)
        else:
            log_pmin = math.log(min_period)
            log_pmax = math.log(max_period)
            periods = torch.exp(torch.linspace(log_pmin, log_pmax, half_dim))
        self.register_buffer("freqs", 2 * math.pi / periods)

        # MLP takes [fourier_features, raw_scalar] and mixes them.  The raw
        # scalar is the path responsible for linear extrapolation.
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim + 1, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, counts: torch.Tensor) -> torch.Tensor:
        """Embed counts using Fourier features and a scaled scalar count."""
        if counts.ndim == 1:
            counts = counts.unsqueeze(-1)

        x = counts.float()
        args = x * self.freqs.unsqueeze(0)
        fourier = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        scalar = x / self.max_count
        return self.projection(torch.cat([fourier, scalar], dim=-1))


class TimeEmbedding(nn.Module):
    """
    Embeds continuous time/noise levels.
    Input:  Float Tensor [Batch, 1] (e.g., values 0.0 to 1.0)
    Output: Float Tensor [Batch, Dim]
    """

    def __init__(self, embedding_dim: int, out_dim: int = 128):
        super().__init__()
        if out_dim is None:
            out_dim = embedding_dim
        # For time in [0,1], max_period=5000 ensures high precision
        # for even very small time steps.
        self.encoder = SinusoidalEncoding(embedding_dim, max_period=5000.0)

        # Standard MLP block for Diffusion/Flow models
        # Projects the fixed sinusoids into the learnable semantic space
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.SiLU(),  # SiLU is standard for time
            nn.Linear(embedding_dim, out_dim),
        )

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        """Encode graph times after scaling the unit interval by 1000."""
        # Ensure input is [Batch, 1]
        if times.ndim == 1:
            times = times.unsqueeze(-1)

        times = times * 1000.0
        t_enc = self.encoder(times)
        return self.mlp(t_enc)


class RBFEncoding(nn.Module):
    """
    Radial Basis Function (RBF) encoding with GEOM's fixed distance basis.
    Set trainable=True to learn Gaussian centers and widths (sigmas).
    """

    def __init__(
        self, num_rbf: int = 128, rbf_dmax: float = 3.5, trainable: bool = False
    ):
        super().__init__()
        self.num_rbf = num_rbf
        self.rbf_dmax = rbf_dmax

        # 1. Initialize centers evenly spaced (same as before)
        initial_centers = torch.linspace(0, rbf_dmax, num_rbf)

        # 2. Initialize sigmas (widths)
        # The gap between centers is dmax / num_rbf.
        # A good default sigma is often the gap size itself or slightly smaller.
        initial_sigma = (rbf_dmax / num_rbf) * torch.ones(num_rbf)

        if trainable:
            # Wrap in nn.Parameter to enable gradient descent
            self.rbf_centers = nn.Parameter(initial_centers)
            self.rbf_sigma = nn.Parameter(initial_sigma)
        else:
            # Keep them fixed if desired
            self.register_buffer("rbf_centers", initial_centers)
            self.register_buffer("rbf_sigma", initial_sigma)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Returns: [N, num_rbf]"""
        if distances.ndim > 1:
            distances = distances.squeeze(-1)

        # Broadcasting logic:
        # distances:       [N, 1]
        # centers/sigmas:  [num_rbf]

        # We calculate gamma dynamically based on the current learnable sigma
        # Gamma = 1 / sigma^2
        # We use abs() or clamp() on sigma to ensure widths stay positive and non-zero
        sigmas = torch.abs(self.rbf_sigma) + 1e-5  # Stability trick
        gamma = 1.0 / (sigmas**2)

        # Formula: exp( -gamma * (x - mu)^2 )
        return torch.exp(-gamma * (distances.unsqueeze(-1) - self.rbf_centers) ** 2)


class RBFEmbedding(nn.Module):
    """
    Radial Basis Function (RBF) embedding for distances with projection layer.
    Wraps RBFEncoding with a learnable projection MLP.

    Structure:
    Input Distances -> RBFEncoding -> Linear -> Norm -> Activation -> Dropout -> Output

    Input:  Float Tensor [N] (distances)
    Output: Float Tensor [N, out_dim]
    """

    def __init__(
        self,
        num_rbf: int = 128,
        rbf_dmax: float = 3.5,
        out_dim: int = 64,
        dropout: float = 0.0,
        trainable: bool = False,
    ):
        """
        Args:
            num_rbf: Number of RBF basis functions
            rbf_dmax: Maximum distance for RBF
            out_dim: Output dimension (if None, uses num_rbf)
            dropout: Dropout probability
            trainable: Whether RBF centers and widths receive gradients.
        """
        super().__init__()

        # Explicit None uses one output per basis function.
        if out_dim is None:
            out_dim = num_rbf

        # Store out_dim for easy access
        self.out_dim = out_dim

        # RBF encoding layer
        self.rbf_encoding = RBFEncoding(
            num_rbf=num_rbf, rbf_dmax=rbf_dmax, trainable=trainable
        )

        # Simple projection block (matching Embedding class style)
        self.projection = nn.Sequential(
            nn.Linear(num_rbf, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Xavier initialization for projection layers."""
        for module in self.projection.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """
        Compute RBF embeddings for distances.

        Args:
            distances: Tensor of shape [N] or [N, 1] containing distances

        Returns:
            Tensor of shape [N, out_dim] containing RBF embeddings
        """
        if fast_training() and self._can_fuse(distances):
            enc = self.rbf_encoding
            linear, norm = self.projection[0], self.projection[1]
            return _FixedRBF.apply(
                distances,
                enc.rbf_centers,
                enc.rbf_sigma,
                linear.weight.bfloat16(),
                linear.bias.bfloat16(),
                norm.weight,
                norm.bias,
                norm.eps,
            )

        # Get RBF encoding
        rbf_enc = self.rbf_encoding(distances)  # [N, num_rbf]

        # Apply projection
        return self.projection(rbf_enc)  # [N, out_dim]

    def _can_fuse(self, d, *, generation=False):
        enc = self.rbf_encoding
        proj = self.projection
        if not (
            (
                not self.training and not torch.is_grad_enabled()
                if generation
                else self.training and torch.is_grad_enabled()
            )
            and TRITON_AVAILABLE
            and d.is_cuda
            and not d.requires_grad
            and d.dtype == torch.float32
            and d.numel() > 0
            and d.is_contiguous()
            and (d.ndim == 1 or (d.ndim == 2 and d.shape[1] == 1))
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and (
                not torch.are_deterministic_algorithms_enabled()
                or (generation and _warn_only())
            )
            and type(enc) is RBFEncoding
            and type(proj) is nn.Sequential
            and len(proj) == 4
            and type(proj[0]) is nn.Linear
            and type(proj[1]) is nn.LayerNorm
            and type(proj[2]) is nn.GELU
            and proj[2].approximate == "none"
            and type(proj[3]) is nn.Dropout
            and not nn.modules.module._global_forward_pre_hooks
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_backward_pre_hooks
            and not nn.modules.module._global_backward_hooks
            and all(can_reuse_rows(layer) for layer in (enc, proj, *proj))
        ):
            return False
        linear, norm = proj[0], proj[1]
        return (
            not enc.rbf_centers.requires_grad
            and not enc.rbf_sigma.requires_grad
            and norm.normalized_shape == (64,)
            and all(
                t is not None
                and t.shape == shape
                and t.device == d.device
                and t.is_contiguous()
                and t.dtype == torch.float32
                for t, shape in (
                    (enc.rbf_centers, (128,)),
                    (enc.rbf_sigma, (128,)),
                    (linear.weight, (64, 128)),
                    (linear.bias, (64,)),
                    (norm.weight, (64,)),
                    (norm.bias, (64,)),
                )
            )
        )


# Keep the distances and the BF16 projection output for backward. Recreate
# the 128 radial features from the checkpoint buffers instead of storing a
# basis matrix and reading it again for the linear weight derivative.
if TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    @triton.jit
    def _basis(D, C, S, i, j, count):
        r = tl.load(D + i, i < count, 0.0).to(tl.float32)
        x = tl.load(C + j)
        sigma = tl.abs(tl.load(S + j)) + 1e-5
        gamma = 1.0 / (sigma * sigma)
        d = r[:, None] - x[None, :]
        return tl.exp(-gamma[None, :] * (d * d)).to(tl.bfloat16)

    @triton.jit
    def _activate(pre, Gamma, Beta, EPS: tl.constexpr):
        j = tl.arange(0, 64)
        x = pre.to(tl.float32)
        c = x - (tl.sum(x, 1) / 64.0)[:, None]
        inv = tl.rsqrt(tl.sum(c * c, 1) / 64.0 + EPS)
        u = c * inv[:, None]
        z = u * tl.load(Gamma + j)[None, :] + tl.load(Beta + j)[None, :]
        cdf = 0.5 * (1.0 + tl.erf(z * 0.7071067811865476))
        return cdf, z, u, inv

    @triton.jit
    def _project_basis(
        D, C, S, W, B, Gamma, Beta, Pre, Y, count, EPS: tl.constexpr, M: tl.constexpr
    ):
        i = tl.program_id(0).to(tl.int64) * M + tl.arange(0, M)
        j = tl.arange(0, 64)
        k = tl.arange(0, 128)
        basis = _basis(D, C, S, i, k, count)
        b = tl.load(B + j).to(tl.float32)
        w = tl.load(W + 128 * j[:, None] + k[None, :])
        acc = tl.dot(basis, tl.trans(w))
        pre = (acc + b[None, :]).to(tl.bfloat16)
        pos = i[:, None] * 64 + j[None, :]
        tl.store(Pre + pos, pre, (i < count)[:, None])
        cdf, z, _, _ = _activate(pre, Gamma, Beta, EPS)
        tl.store(Y + pos, cdf * z, (i < count)[:, None])

    @triton.jit
    def _pair_geometry(
        D,
        C,
        S,
        W,
        B,
        Gamma,
        Beta,
        Edges,
        DistW,
        DistB,
        HeadW,
        Y,
        Bias,
        count,
        EPS: tl.constexpr,
        M: tl.constexpr,
    ):
        # One extra row represents the shared diagonal. The masked distance
        # load gives it radius zero and its edge contribution is zero.
        i = tl.program_id(0).to(tl.int64) * M + tl.arange(0, M)
        k = tl.arange(0, 128)
        j = tl.arange(0, 64)
        h = tl.arange(0, 32)
        head = tl.arange(0, 16)
        basis = _basis(D, C, S, i, k, count)
        w = tl.load(W + j[:, None] * 128 + k[None, :])
        # Compiled inference rounds the matmul before FP32 bias addition.
        dot = tl.dot(basis, tl.trans(w)).to(tl.bfloat16)
        pre = dot.to(tl.float32) + tl.load(B + j)[None, :]
        cdf, z, _, _ = _activate(pre, Gamma, Beta, EPS)
        y = cdf * z
        tl.store(Y + i[:, None] * 64 + j[None, :], y, (i < count)[:, None])

        # Reuse the decoder's FP32 embedding directly for attention.
        proj = tl.load(DistW + h[:, None] * 64 + j[None, :])
        dist = tl.dot(y.to(tl.bfloat16), tl.trans(proj)).to(tl.bfloat16)
        extra = tl.load(Edges + i[:, None] * 32 + h[None, :], (i < count)[:, None], 0)
        hidden = (
            dist.to(tl.float32) + tl.load(DistB + h)[None, :] + extra.to(tl.float32)
        )
        t = 0.7978845608028654 * (hidden + 0.044715 * hidden * hidden * hidden)
        act = hidden * (0.5 + 0.5 * tl.extra.cuda.libdevice.tanh(t))
        down = tl.load(HeadW + head[:, None] * 32 + h[None, :])
        bias = tl.dot(act.to(tl.bfloat16), tl.trans(down))
        tl.store(Bias + i[:, None] * 16 + head[None, :], bias, (i <= count)[:, None])

    @triton_op("morph::project_geometry", mutates_args={})
    def _project_geometry(
        d: torch.Tensor,
        c: torch.Tensor,
        s: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        edges: torch.Tensor,
        dist_w: torch.Tensor,
        dist_b: torch.Tensor,
        head_w: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if edges.shape != (d.numel(), 32) or edges.device != d.device:
            raise ValueError("Pair geometry requires one 32-channel edge per distance")
        y = d.new_empty((d.numel(), 64))
        bias = w.new_empty((d.numel() + 1, 16))
        block = 64
        wrap_triton(_pair_geometry)[(triton.cdiv(d.numel() + 1, block),)](
            d,
            c,
            s,
            w,
            b,
            gamma,
            beta,
            edges,
            dist_w,
            dist_b,
            head_w,
            y,
            bias,
            d.numel(),
            eps,
            block,
            num_warps=4,
        )
        return y, bias

    @triton.jit
    def _basis_grad(
        D,
        C,
        S,
        Pre,
        Gamma,
        Beta,
        DY,
        DW,
        DN,
        count,
        EPS: tl.constexpr,
        M: tl.constexpr,
        CHUNK: tl.constexpr,
    ):
        p = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, 64)
        k = tl.arange(0, 128)
        dw = tl.full((64, 128), 0.0, tl.float32)
        db = tl.full((64,), 0.0, tl.float32)
        dg = tl.full((64,), 0.0, tl.float32)
        ds = tl.full((64,), 0.0, tl.float32)
        for first in tl.range(0, CHUNK, M, num_stages=1):
            i = p * CHUNK + first + tl.arange(0, M)
            pos = i[:, None] * 64 + j[None, :]
            valid = (i < count)[:, None]
            x = tl.load(Pre + pos, valid, 0.0)
            dy = tl.load(DY + pos, valid, 0.0).to(tl.float32)
            cdf, z, u, inv = _activate(x, Gamma, Beta, EPS)
            dz = dy * (cdf + z * 0.3989422804014327 * tl.exp(-0.5 * z * z))
            dg += tl.sum(dz * u, 0)
            ds += tl.sum(dz, 0)
            du = dz * tl.load(Gamma + j)[None, :]
            dx = (
                du
                - (tl.sum(du, 1) / 64.0)[:, None]
                - u * (tl.sum(du * u, 1) / 64.0)[:, None]
            )
            dx = (dx * inv[:, None]).to(tl.bfloat16)
            db += tl.sum(dx.to(tl.float32), 0)
            basis = _basis(D, C, S, i, k, count)
            dw = tl.dot(tl.trans(dx), basis, dw)
        tl.store(DW + p * 8192 + j[:, None] * 128 + k[None, :], dw)
        ptr = DN + p * 192 + j
        tl.store(ptr, db)
        tl.store(ptr + 64, dg)
        tl.store(ptr + 128, ds)

    @triton.jit
    def _sum_partials(Partial, Out, groups, WIDTH: tl.constexpr):
        # The group count is dynamic, including one for small graphs. Mask
        # the last reduction tile even when compilation saw only full tiles.
        j = tl.program_id(0) * 64 + tl.arange(0, 64)
        total = tl.full((64,), 0.0, tl.float32)
        for first in tl.range(0, groups, 32):
            i = first + tl.arange(0, 32)
            values = tl.load(
                Partial + i[:, None] * WIDTH + j[None, :], (i < groups)[:, None], 0.0
            )
            total += tl.sum(values, 0)
        tl.store(Out + j, total)

    @triton_op("morph::project_distances", mutates_args={})
    def _project_distances(
        d: torch.Tensor,
        c: torch.Tensor,
        s: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pre = w.new_empty((d.numel(), 64))
        y = gamma.new_empty(pre.shape)
        block = 32
        wrap_triton(_project_basis)[(triton.cdiv(d.numel(), block),)](
            d, c, s, w, b, gamma, beta, pre, y, d.numel(), eps, block, num_warps=4
        )
        return y, pre

    @triton_op("morph::project_distances_backward", mutates_args={})
    def _project_grad(
        d: torch.Tensor,
        c: torch.Tensor,
        s: torch.Tensor,
        pre: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        dy: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = 2048
        groups = triton.cdiv(d.numel(), chunk)
        partial = gamma.new_empty((groups, 64, 128))
        norm = gamma.new_empty((groups, 3, 64))
        wrap_triton(_basis_grad)[(groups,)](
            d,
            c,
            s,
            pre,
            gamma,
            beta,
            dy.contiguous(),
            partial,
            norm,
            d.numel(),
            eps,
            64,
            chunk,
            num_warps=4,
        )
        dw = pre.new_empty((64, 128))
        gradients = gamma.new_empty((3, 64))
        wrap_triton(_sum_partials)[(128,)](partial, dw, groups, 8192, num_warps=4)
        wrap_triton(_sum_partials)[(3,)](norm, gradients, groups, 192, num_warps=4)
        return dw, gradients

    class _FixedRBF(torch.autograd.Function):
        @staticmethod
        def forward(ctx, d, c, s, w, b, gamma, beta, eps):
            y, pre = _project_distances(d, c, s, w, b, gamma, beta, eps)
            ctx.save_for_backward(d, c, s, pre, gamma, beta)
            ctx.eps = eps
            return y

        @staticmethod
        def backward(ctx, dy):
            dw, parts = _project_grad(*ctx.saved_tensors, dy, ctx.eps)
            db, dg, ds = parts.unbind(0)
            return None, None, None, dw, db.to(dw.dtype), dg, ds, None
