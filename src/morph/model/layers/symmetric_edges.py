"""Assemble the symmetric pair features consumed by the DiT edge readout."""

import math
from functools import cache

import torch
import torch.nn as nn
import torch.nn.functional as F

from morph.model.layers import TRITON_AVAILABLE
from morph.native import cpu_enabled, cuda_enabled
from morph.performance import (
    active_preset,
    fast_training,
)

_SCALE = math.sqrt(0.5)


@torch.compiler.assume_constant_result
def _warn_only():
    # Dynamo guards the deterministic mode, but tracing the warn-only
    # query itself breaks the graph on PyTorch 2.9.
    return torch.is_deterministic_algorithms_warn_only_enabled()


def can_reuse_rows(layer):
    """Changing the row count must preserve dropout draws and visible calls."""
    return (
        not layer._forward_hooks
        and not layer._forward_pre_hooks
        and not layer._backward_hooks
        and not layer._backward_pre_hooks
        and "forward" not in layer.__dict__
        and not (isinstance(layer, nn.Dropout) and layer.training and layer.p)
    )


def can_factor_projection(decoder):
    """Folding the first two layers must preserve hooks and custom forwards."""
    if type(decoder) is not nn.Sequential or len(decoder) != 4:
        return False
    norm, linear = decoder[0], decoder[1]
    return (
        type(norm) is nn.LayerNorm
        and type(linear) is nn.Linear
        and norm.weight is not None
        and norm.bias is not None
        and linear.bias is not None
        and norm.weight.dtype in (torch.float32, torch.float64)
        and norm.weight.dtype == linear.weight.dtype
        and norm.normalized_shape == (linear.in_features,)
        # Atomic endpoint reductions are confined to backward. A saved
        # Lightning "warn" recipe can safely use the forward-only kernels.
        and (
            not torch.are_deterministic_algorithms_enabled()
            or (not torch.is_grad_enabled() and _warn_only())
        )
        and not nn.modules.module._global_forward_hooks
        and not nn.modules.module._global_forward_pre_hooks
        and not nn.modules.module._global_backward_hooks
        and not nn.modules.module._global_backward_pre_hooks
        and all(can_reuse_rows(layer) for layer in (decoder, norm, linear))
    )


def fold_layer_norm(norm, linear):
    """Return M, c such that Linear(LayerNorm(z)) = M z / std(z) + c.

    Center the columns of W diag(gamma) within each output row. This
    subtracts the joint feature mean without normalizing blocks separately.
    Rebuild on each forward so gradients and optimizer updates use the
    original parameters. Elementwise arithmetic keeps the fold in FP32
    under autocast, including the bias reduction.
    """
    weight = linear.weight * norm.weight
    centered = weight - weight.mean(dim=1, keepdim=True)
    offset = linear.bias + (linear.weight * norm.bias).sum(dim=1)
    return centered, offset


def _moments(x):
    return x.sum(-1, keepdim=True), x.square().sum(-1, keepdim=True)


class _BondLookup(torch.autograd.Function):
    """Gather a tiny projected table and reduce its repeated rows with GEMM."""

    @staticmethod
    def forward(ctx, tokens, table):
        ctx.save_for_backward(tokens)
        ctx.count = table.shape[0]
        return table[tokens]

    @staticmethod
    def backward(ctx, grad):
        (tokens,) = ctx.saved_tensors
        indicator = F.one_hot(tokens, num_classes=ctx.count).to(grad.dtype)
        return None, indicator.T @ grad


def _pair_inputs(p, rows, cols, tokens, table, distance, norm, layout):
    if (
        TRITON_AVAILABLE
        and p.is_cuda
        and p.dtype == torch.bfloat16
        and p.ndim == 2
        and p.shape[1] == 256
        and table.ndim == 2
        and table.shape[1] == 128
        and distance.shape == (rows.numel(), 64)
        and table.dtype in (torch.bfloat16, torch.float32)
        and distance.dtype in (torch.bfloat16, torch.float32)
        and rows.ndim == 1
        and rows.shape == cols.shape == tokens.shape
        and rows.dtype == cols.dtype == tokens.dtype == torch.long
        and rows.numel() > 0
        and all(
            x.device == p.device and x.is_contiguous()
            for x in (p, rows, cols, tokens, table, distance)
        )
    ):
        return _PackDifferences.apply(
            p, rows, cols, tokens, table, distance, norm.eps, layout
        )
    dtype = norm.weight.dtype
    width = norm.normalized_shape[0]
    # ||(a+b)/sqrt(2)||² + ||abs(a-b)/sqrt(2)||² = ||a||² + ||b||².
    # Only the difference and distance enter the large per-pair GEMM.
    a = p.to(dtype)
    node_sum, node_sq = _moments(a)
    bond_sum, bond_sq = _moments(table.to(dtype))
    diff = (a[rows] - a[cols]).abs()
    dist = distance.to(dtype)
    total = (
        (node_sum[rows] + node_sum[cols] + diff.sum(-1, keepdim=True)) * _SCALE
        + bond_sum[tokens]
        + dist.sum(-1, keepdim=True)
    )
    square = (
        node_sq[rows]
        + node_sq[cols]
        + bond_sq[tokens]
        + dist.square().sum(-1, keepdim=True)
    )
    variance = square / width - (total / width).square()
    inv = (variance.clamp_min(0) + norm.eps).rsqrt()
    specific = torch.cat((diff.to(p.dtype), distance.to(p.dtype)), dim=1)
    return specific, inv


def factored_edge_projection(
    p,
    edge_index,
    tokens,
    table,
    distance,
    norm,
    linear,
    layout=None,
    *,
    defer_sum=False,
):
    """Share the sum projection across pairs and the bond projection across types."""
    rows, cols = edge_index
    width = p.shape[1]
    weight, offset = fold_layer_norm(norm, linear)
    sums, diffs, bonds, rbf = weight.split(
        (width, width, table.shape[1], distance.shape[1]), dim=1
    )
    nodes = F.linear(p, sums * _SCALE)
    types = F.linear(table, bonds)
    specific, inv = _pair_inputs(p, rows, cols, tokens, table, distance, norm, layout)
    pair = F.linear(specific, torch.cat((diffs * _SCALE, rbf), dim=1))
    if (
        defer_sum
        and layout is not None
        and pair.dtype == torch.bfloat16
        and pair.is_cuda
        and pair.shape[1] == 256
        and weight.dtype == torch.float32
        and tokens.ndim == 1
        and inv.shape == (pair.shape[0], 1)
        and all(
            v.is_contiguous()
            for v in (pair, nodes, types, rows, cols, tokens, inv, offset, layout)
        )
    ):
        # The fused readout will assemble these rows on demand. Keep only the
        # three compact projections and the unscaled BF16 pair matrix alive.
        return pair, nodes, types, rows, cols, tokens, inv, offset, layout
    projected = nodes.to(weight.dtype)
    shared = (
        _EndpointSum.apply(projected, rows, cols, layout)
        if layout is not None
        else projected[rows] + projected[cols]
    )
    value = (
        pair.to(weight.dtype)
        + shared
        + _BondLookup.apply(tokens.long(), types).to(weight.dtype)
    )
    return (value * inv + offset).to(pair.dtype)


def bond_readout_inputs(x, norm, readout):
    """Apply decoder LayerNorm, exact GELU and the two heads' shared RMS."""
    decision, classification, rows, rms_eps = readout
    parts = ()
    if isinstance(x, tuple):
        x, *parts = x
    return _BondReadout.apply(
        x.contiguous(),
        norm.weight,
        norm.bias,
        decision,
        classification,
        rows,
        norm.eps,
        rms_eps,
        *parts,
    )


def _setup_context(ctx, inputs, output):
    p, rows, cols, edge, _distance = inputs
    if ctx.needs_input_grad[0]:
        ctx.save_for_backward(p, rows, cols)
    ctx.node_width = p.shape[1]
    ctx.edge_width = edge.shape[1]


def _backward(ctx, grad):
    width = ctx.node_width
    grad_sum, grad_diff, grad_edge, grad_distance = grad.split(
        [width, width, ctx.edge_width, grad.shape[1] - 2 * width - ctx.edge_width],
        dim=1,
    )
    if not ctx.needs_input_grad[0]:
        return None, None, None, grad_edge, grad_distance

    p, rows, cols = ctx.saved_tensors
    if not torch.is_grad_enabled() and (
        p.device.type == "cpu"
        or (
            p.is_cuda
            and p.dtype == grad.dtype == torch.float32
            and not torch.are_deterministic_algorithms_enabled()
        )
    ):
        grad_nodes = torch.ops.morph_native.symmetric_edges_grad(grad, p, rows, cols)
    else:
        grad_sum = grad_sum.to(p.dtype) * _SCALE
        grad_diff = (grad_diff.to(p.dtype) * _SCALE) * (p[rows] - p[cols]).sign()
        # Match advanced indexing's two independent endpoint reductions.
        left = torch.zeros_like(p).index_put_(
            (rows,), grad_sum + grad_diff, accumulate=True
        )
        right = torch.zeros_like(p).index_put_(
            (cols,), grad_sum - grad_diff, accumulate=True
        )
        grad_nodes = left + right
    return grad_nodes, None, None, grad_edge, grad_distance


def register_native():

    @torch.library.register_fake("morph_native::symmetric_edges")
    def _fake(p, rows, cols, edge, distance):
        dtype = torch.promote_types(
            p.dtype, torch.promote_types(edge.dtype, distance.dtype)
        )
        return p.new_empty(
            (rows.numel(), 2 * p.shape[1] + edge.shape[1] + distance.shape[1]),
            dtype=dtype,
        )

    @torch.library.register_fake("morph_native::symmetric_edges_grad")
    def _fake_grad(grad, p, rows, cols):
        return torch.empty_like(p)

    torch.library.register_autograd(
        "morph_native::symmetric_edges", _backward, setup_context=_setup_context
    )


def symmetric_edge_features(p, rows, cols, edge, distance):
    """Pack scaled node sums and absolute differences with the edge attributes."""
    if (
        ((cpu_enabled() and p.device.type == "cpu") or (cuda_enabled() and p.is_cuda))
        and all(x.dtype in (torch.float32, torch.bfloat16) for x in (p, edge, distance))
        and rows.device == p.device
        and cols.device == p.device
        and rows.dtype == torch.long
        and cols.dtype == torch.long
        and p.is_contiguous()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
    ):
        return torch.ops.morph_native.symmetric_edges(p, rows, cols, edge, distance)
    a, b = p[rows], p[cols]
    pair_sum = _SCALE * (a + b)
    pair_difference = _SCALE * (a - b).abs()
    del a, b
    return torch.cat([pair_sum, pair_difference, edge, distance], dim=-1)


if TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    @triton.jit
    def _read_pair(X, Nodes, Types, Src, Dst, Tokens, Scale, Offset, row, valid):
        col = tl.arange(0, 256)
        pos = row[:, None] * 256 + col[None, :]
        x = tl.load(X + pos, valid[:, None], 0).to(tl.float32)
        if Nodes is not None:
            # Match the order of the factored FP32 sum and round the input
            # to the second LayerNorm, even when reconstructing it in backward.
            i = tl.load(Src + row, valid, 0)
            j = tl.load(Dst + row, valid, 0)
            t = tl.load(Tokens + row, valid, 0)
            a = tl.load(Nodes + i[:, None] * 256 + col[None, :]).to(tl.float32)
            b = tl.load(Nodes + j[:, None] * 256 + col[None, :]).to(tl.float32)
            e = tl.load(Types + t[:, None] * 256 + col[None, :]).to(tl.float32)
            factor = tl.load(Scale + row, valid, 0)
            offset = tl.load(Offset + col)
            value = x + (a + b) + e
            x = (
                (value * factor[:, None] + offset[None, :])
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            return x, value
        else:
            return x, x

    @triton.jit
    def _bond_normalize(x, W, B, EPS: tl.constexpr, RMS_EPS: tl.constexpr):
        col = tl.arange(0, 256)
        centered = x - (tl.sum(x, 1) / 256)[:, None]
        inv = tl.rsqrt(tl.sum(centered * centered, 1) / 256 + EPS)
        unit = centered * inv[:, None]
        gamma = tl.load(W + col)
        z = unit * gamma[None, :] + tl.load(B + col)[None, :]
        cdf = 0.5 * (1.0 + tl.erf(z * 0.7071067811865476))
        y = z * cdf
        rms = tl.rsqrt(tl.sum(y * y, 1) / 256 + RMS_EPS)
        return y * rms[:, None], rms, z, cdf, gamma, unit, inv

    @triton.jit
    def _bond_forward(
        X,
        Nodes,
        Types,
        Src,
        Dst,
        Tokens,
        Scale,
        Offset,
        W,
        B,
        Decision,
        Class,
        Lookup,
        All,
        Selected,
        count,
        EPS: tl.constexpr,
        RMS_EPS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * 8 + tl.arange(0, 8)
        mask = (row < count)[:, None]
        col = tl.arange(0, 256)
        slot = tl.load(Lookup + row, row < count, -1)
        x, _ = _read_pair(
            X, Nodes, Types, Src, Dst, Tokens, Scale, Offset, row, row < count
        )
        q, _, _, _, _, _, _ = _bond_normalize(x, W, B, EPS, RMS_EPS)
        # Scale *before* the BF16 cast to match the two autocast linear inputs.
        tl.store(
            All + row[:, None] * 256 + col[None, :],
            q * tl.load(Decision + col)[None, :],
            mask,
        )
        tl.store(
            Selected + slot[:, None] * 256 + col[None, :],
            q * tl.load(Class + col)[None, :],
            (slot >= 0)[:, None],
        )

    @triton.jit
    def _bond_backward(
        X,
        Nodes,
        Types,
        Src,
        Dst,
        Tokens,
        Scale,
        Offset,
        W,
        B,
        Decision,
        Class,
        Lookup,
        GA,
        GS,
        DScale,
        Pair,
        DX,
        Partial,
        count,
        EPS: tl.constexpr,
        RMS_EPS: tl.constexpr,
    ):
        # Recompute row statistics instead of saving full-width FP32 activations.
        group = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, 256)
        # Accumulate eight rows independently across the loop. Reduce
        # each channel only once after the last tile, avoiding repeated
        # cross-warp reductions of the five parameter gradients.
        dw = tl.full((8, 256), 0.0, tl.float32)
        db = tl.full((8, 256), 0.0, tl.float32)
        da = tl.full((8, 256), 0.0, tl.float32)
        ds = tl.full((8, 256), 0.0, tl.float32)
        doffset = tl.full((8, 256), 0.0, tl.float32)
        for tile in tl.range(0, 64, 8, num_stages=1):
            row = group * 64 + tile + tl.arange(0, 8)
            mask = (row < count)[:, None]
            pos = row[:, None] * 256 + col[None, :]
            slot = tl.load(Lookup + row, row < count, -1)
            a = tl.load(GA + pos, mask, 0).to(tl.float32)
            s = tl.load(
                GS + slot[:, None] * 256 + col[None, :], (slot >= 0)[:, None], 0
            ).to(tl.float32)
            x, value = _read_pair(
                X, Nodes, Types, Src, Dst, Tokens, Scale, Offset, row, row < count
            )
            q, rms, z, cdf, gamma, unit, inv = _bond_normalize(x, W, B, EPS, RMS_EPS)
            da += a * q
            ds += s * q
            dq = (
                a * tl.load(Decision + col)[None, :] + s * tl.load(Class + col)[None, :]
            )
            dy = rms[:, None] * (dq - q * (tl.sum(dq * q, 1) / 256)[:, None])
            dz = dy * (cdf + z * 0.3989422804014327 * tl.exp(-0.5 * z * z))
            dw += dz * unit
            db += dz
            du = dz * gamma[None, :]
            dx = (
                du
                - (tl.sum(du, 1) / 256)[:, None]
                - unit * (tl.sum(du * unit, 1) / 256)[:, None]
            )
            dx = (dx * inv[:, None]).to(tl.bfloat16)
            tl.store(DX + pos, dx, mask)
            if Nodes is not None:
                grad = dx.to(tl.float32)
                # Emit the scaled pair derivative while dx is in registers.
                # Endpoint reduction still uses the original BF16 derivative
                # and multiplies it by the scale in FP32.
                factor = tl.load(Scale + row, row < count, 0)
                tl.store(Pair + pos, grad * factor[:, None], mask)
                doffset += grad
                tl.store(DScale + row, tl.sum(grad * value, 1), row < count)
        if Nodes is not None:
            base = Partial + group * 1280 + col
            tl.store(base + 1024, tl.sum(doffset, 0))
        else:
            base = Partial + group * 1024 + col
        tl.store(base, tl.sum(dw, 0))
        tl.store(base + 256, tl.sum(db, 0))
        tl.store(base + 512, tl.sum(da, 0))
        tl.store(base + 768, tl.sum(ds, 0))

    @triton_op("morph::bond_readout_inputs", mutates_args={})
    def _bond_inputs(
        x: torch.Tensor,
        parts: list[torch.Tensor],
        w: torch.Tensor,
        b: torch.Tensor,
        decision: torch.Tensor,
        classification: torch.Tensor,
        lookup: torch.Tensor,
        selected: int,
        eps: float,
        rms_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dense = torch.empty_like(x)
        sparse = x.new_empty((selected, 256))
        wrap_triton(_bond_forward)[(triton.cdiv(x.shape[0], 8),)](
            x,
            *(parts if parts else [None] * 7),
            w,
            b,
            decision,
            classification,
            lookup,
            dense,
            sparse,
            x.shape[0],
            eps,
            rms_eps,
            num_warps=4,
        )
        return dense, sparse

    @triton_op("morph::bond_readout_backward", mutates_args={})
    def _bond_grads(
        x: torch.Tensor,
        parts: list[torch.Tensor],
        w: torch.Tensor,
        b: torch.Tensor,
        decision: torch.Tensor,
        classification: torch.Tensor,
        lookup: torch.Tensor,
        dense: torch.Tensor,
        sparse: torch.Tensor,
        eps: float,
        rms_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dx = torch.empty_like(x)
        pair = torch.empty_like(x) if parts else x.new_empty((0,))
        groups = triton.cdiv(x.shape[0], 64)
        partial = w.new_empty((groups, 5 if parts else 4, 256))
        dscale = w.new_empty((x.shape[0] if parts else 0, 1))
        wrap_triton(_bond_backward)[(groups,)](
            x,
            *(parts if parts else [None] * 7),
            w,
            b,
            decision,
            classification,
            lookup,
            dense.contiguous(),
            sparse.contiguous(),
            dscale,
            pair,
            dx,
            partial,
            x.shape[0],
            eps,
            rms_eps,
            num_warps=4,
        )
        return dx, partial.sum(0), dscale, pair

    class _BondReadout(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, b, decision, classification, rows, eps, rms_eps, *parts):
            # Supervised src < dst gives one class row at most per pair. Reading
            # this inverse map in backward replaces a full FP32 scatter buffer.
            lookup = rows.new_full((x.shape[0],), -1)
            lookup[rows] = torch.arange(rows.numel(), device=x.device)
            ctx.save_for_backward(x, w, b, decision, classification, lookup, *parts)
            ctx.eps = eps
            ctx.rms_eps = rms_eps
            return _bond_inputs(
                x,
                list(parts[:-1]),
                w,
                b,
                decision,
                classification,
                lookup,
                rows.numel(),
                eps,
                rms_eps,
            )

        @staticmethod
        def backward(ctx, dense, sparse):
            x, w, b, decision, classification, lookup, *parts = ctx.saved_tensors
            dx, weights, dscale, dpair = _bond_grads(
                x,
                parts[:-1],
                w,
                b,
                decision,
                classification,
                lookup,
                dense,
                sparse,
                ctx.eps,
                ctx.rms_eps,
            )
            if not parts:
                return dx, *weights.unbind(0), None, None, None
            _, types, _, _, tokens, scale, _, layout = parts
            dnodes = _sum_endpoints(layout, dx, scale)
            mask = F.one_hot(tokens.long(), num_classes=types.shape[0]).to(x.dtype)
            dtypes = mask.T @ dpair
            dw, db, da, dc, doffset = weights.unbind(0)
            return (
                dpair,
                dw,
                db,
                da,
                dc,
                None,
                None,
                None,
                dnodes,
                dtypes,
                None,
                None,
                None,
                dscale,
                doffset,
                None,
            )

    @triton.jit
    def _pack_differences(
        P, Src, Dst, Token, Table, R, Packed, Mean, Inv, count, EPS: tl.constexpr
    ):
        # Eight rows per CTA. Only the 320 genuinely pair-specific values
        # leave the registers, along with the two normalization statistics.
        row = tl.program_id(0).to(tl.int64) * 8 + tl.arange(0, 8)
        mask = row[:, None] < count
        col = tl.arange(0, 256)
        bond = tl.arange(0, 128)
        dist = tl.arange(0, 64)
        src = tl.load(Src + row, row < count, 0)
        dst = tl.load(Dst + row, row < count, 0)
        tok = tl.load(Token + row, row < count, 0)
        a = tl.load(P + src[:, None] * 256 + col[None, :], mask, 0).to(tl.float32)
        b = tl.load(P + dst[:, None] * 256 + col[None, :], mask, 0).to(tl.float32)
        e = tl.load(Table + tok[:, None] * 128 + bond[None, :], mask, 0).to(tl.float32)
        r = tl.load(R + row[:, None] * 64 + dist[None, :], mask, 0).to(tl.float32)
        diff = tl.abs(a - b)
        tl.store(Packed + row[:, None] * 320 + col[None, :], diff, mask)
        tl.store(Packed + row[:, None] * 320 + 256 + dist[None, :], r, mask)
        scale = 0.7071067811865476
        s = (a + b) * scale
        d = diff * scale
        mean = (tl.sum(s + d, 1) + tl.sum(e, 1) + tl.sum(r, 1)) / 704
        # Center before squaring to avoid cancellation for near-constant rows.
        s, d = s - mean[:, None], d - mean[:, None]
        e, r = e - mean[:, None], r - mean[:, None]
        var = (tl.sum(s * s + d * d, 1) + tl.sum(e * e, 1) + tl.sum(r * r, 1)) / 704
        tl.store(Mean + row, mean, row < count)
        tl.store(Inv + row, tl.rsqrt(var + EPS), row < count)

    @triton_op("morph::pack_differences", mutates_args={})
    def _pack(
        p: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        tokens: torch.Tensor,
        table: torch.Tensor,
        distance: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = src.numel()
        packed = p.new_empty((n, 320))
        mean = p.new_empty((n, 1), dtype=torch.float32)
        inv = torch.empty_like(mean)
        wrap_triton(_pack_differences)[(triton.cdiv(n, 8),)](
            p,
            src,
            dst,
            tokens,
            table,
            distance,
            packed,
            mean,
            inv,
            n,
            eps,
            num_warps=4,
        )
        return packed, mean, inv

    @triton.jit
    def _reduce_endpoints(Layout, Grad, Out, P, Coef, STRIDE: tl.constexpr):
        # One writer per atom and channel. The packed rows always have the
        # canonical triangle order, even when the input edge list was shuffled.
        node = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * 128 + tl.arange(0, 128)
        start = tl.load(Layout + node * 3)
        n = tl.load(Layout + node * 3 + 1)
        base = tl.load(Layout + node * 3 + 2)
        i = node - start
        acc = tl.full((128,), 0.0, tl.float32)
        if P is not None:
            a = tl.load(P + node * 256 + col).to(tl.float32)
        for tile in tl.range(0, n, 16):
            j = tile + tl.arange(0, 16)
            valid = (i != j) & (j < n)
            lo, hi = tl.minimum(i, j), tl.maximum(i, j)
            row = base + lo * (2 * n - lo - 1) // 2 + hi - lo - 1
            values = tl.load(
                Grad + row[:, None] * STRIDE + col[None, :], valid[:, None], 0
            ).to(tl.float32)
            if P is not None:
                b = tl.load(
                    P + (start + j[:, None]) * 256 + col[None, :], valid[:, None], 0
                ).to(tl.float32)
                k = tl.load(Coef + row * 2, valid, 0)
                shift = tl.load(Coef + row * 2 + 1, valid, 0) * 0.7071067811865476
                diff = values - shift[:, None]
                signed = tl.where(
                    a[None, :] > b, diff, tl.where(a[None, :] < b, -diff, 0.0)
                )
                values = k[:, None] * a[None, :] - shift[:, None] + signed
            elif Coef is not None:
                values *= tl.load(Coef + row, valid, 0)[:, None]
            acc += tl.sum(values, 0)
        tl.store(Out + node * 256 + col, acc)

    @triton_op("morph::sum_endpoints", mutates_args={})
    def _sum_endpoints(
        layout: torch.Tensor, grad: torch.Tensor, scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        result = grad.new_empty((layout.shape[0], 256))
        wrap_triton(_reduce_endpoints)[(layout.shape[0], 2)](
            layout, grad.contiguous(), result, None, scale, 256, num_warps=4
        )
        return result

    class _EndpointSum(torch.autograd.Function):
        @staticmethod
        def forward(ctx, nodes, rows, cols, layout):
            ctx.save_for_backward(layout)
            return nodes[rows] + nodes[cols]

        @staticmethod
        def backward(ctx, grad):
            (layout,) = ctx.saved_tensors
            return _sum_endpoints(layout, grad), None, None, None

    @triton.jit
    def _unpack_differences(P, Src, Dst, R, Mean, Inv, GP, GI, DP, DR, Coef, count):
        row = tl.program_id(0).to(tl.int64) * 8 + tl.arange(0, 8)
        valid = row < count
        mask = valid[:, None]
        col = tl.arange(0, 256)
        dist = tl.arange(0, 64)
        mean = tl.load(Mean + row, valid, 0)
        inv = tl.load(Inv + row, valid, 0)
        g = tl.load(GI + row, valid, 0).to(tl.float32)
        # d inv / d z_i = -inv^3 * (z_i - mean) / width. The sum and
        # difference squared norms cancel their cross terms in dP.
        k = (-g / 704) * inv * inv * inv
        if DP is not None:
            src = tl.load(Src + row, valid, 0)
            dst = tl.load(Dst + row, valid, 0)
            left = src[:, None] * 256 + col[None, :]
            right = dst[:, None] * 256 + col[None, :]
            a = tl.load(P + left, mask, 0).to(tl.float32)
            b = tl.load(P + right, mask, 0).to(tl.float32)
            shift = k * mean * 0.7071067811865476
            gd = tl.load(GP + row[:, None] * 320 + col[None, :], mask, 0).to(tl.float32)
            gd = gd - shift[:, None]
            signed = tl.where(a > b, gd, tl.where(a < b, -gd, 0.0))
            tl.atomic_add(
                DP + left, k[:, None] * a - shift[:, None] + signed, mask, sem="relaxed"
            )
            tl.atomic_add(
                DP + right,
                k[:, None] * b - shift[:, None] - signed,
                mask,
                sem="relaxed",
            )
        ri = row[:, None] * 64 + dist[None, :]
        r = tl.load(R + ri, mask, 0).to(tl.float32)
        gr = tl.load(GP + row[:, None] * 320 + 256 + dist[None, :], mask, 0).to(
            tl.float32
        )
        tl.store(DR + ri, gr + k[:, None] * (r - mean[:, None]), mask)
        # Two coefficients per edge suffice to recover all table gradients.
        tl.store(Coef + row * 2, k, valid)
        tl.store(Coef + row * 2 + 1, k * mean, valid)

    @triton_op("morph::unpack_differences", mutates_args={})
    def _unpack(
        p: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        distance: torch.Tensor,
        mean: torch.Tensor,
        inv: torch.Tensor,
        grad: torch.Tensor,
        grad_inv: torch.Tensor,
        layout: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dp = torch.zeros_like(p, dtype=torch.float32) if layout is None else None
        grad = grad.contiguous()
        dr = torch.empty_like(distance)
        coef = p.new_empty((src.numel(), 2), dtype=torch.float32)
        wrap_triton(_unpack_differences)[(triton.cdiv(src.numel(), 8),)](
            p,
            src,
            dst,
            distance,
            mean,
            inv,
            grad,
            grad_inv.contiguous(),
            dp,
            dr,
            coef,
            src.numel(),
            num_warps=4,
        )
        if layout is not None:
            dp = torch.empty_like(p)
            wrap_triton(_reduce_endpoints)[(layout.shape[0], 2)](
                layout, grad, dp, p, coef, 320, num_warps=4
            )
        return dp.to(p.dtype), dr, coef

    @triton.jit
    def _bond_totals(Token, Coef, Out, count, BLOCK: tl.constexpr):
        # GEOM has four bond tokens. Sum both coefficients by token in
        # registers instead of contending on eight global accumulators.
        group = tl.program_id(0).to(tl.int64)
        row = group * BLOCK + tl.arange(0, BLOCK)
        valid = row < count
        token = tl.load(Token + row, valid, -1)
        a = tl.load(Coef + 2 * row, valid, 0.0)
        b = tl.load(Coef + 2 * row + 1, valid, 0.0)
        for t in tl.static_range(4):
            ptr = Out + group * 8 + 2 * t
            tl.store(ptr, tl.sum(tl.where(token == t, a, 0.0), 0))
            tl.store(ptr + 1, tl.sum(tl.where(token == t, b, 0.0), 0))

    @triton.jit
    def _finish_bond_totals(Partial, Out, groups):
        # Keep the dynamic tail mask explicit even for a single partial.
        col = tl.arange(0, 8)
        acc = tl.full((256, 8), 0.0, tl.float32)
        for start in range(0, groups, 256):
            row = start + tl.arange(0, 256)
            acc += tl.load(
                Partial + 8 * row[:, None] + col[None, :], row[:, None] < groups, 0.0
            )
        tl.store(Out + col, tl.sum(acc, 0))

    @triton_op("morph::bond_totals", mutates_args={})
    def _totals(tokens: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
        groups = triton.cdiv(tokens.numel(), 1024)
        partial = coef.new_empty((groups, 4, 2))
        wrap_triton(_bond_totals)[(groups,)](
            tokens, coef, partial, tokens.numel(), 1024, num_warps=4
        )
        out = coef.new_empty((4, 2))
        wrap_triton(_finish_bond_totals)[(1,)](partial, out, groups, num_warps=4)
        return out

    class _PackDifferences(torch.autograd.Function):
        @staticmethod
        def forward(ctx, p, src, dst, tokens, table, distance, eps, layout):
            packed, mean, inv = _pack(p, src, dst, tokens, table, distance, eps)
            ctx.save_for_backward(
                p, src, dst, tokens, table, distance, mean, inv, layout
            )
            return packed, inv

        @staticmethod
        def backward(ctx, grad, grad_inv):
            p, src, dst, tokens, table, distance, mean, inv, layout = ctx.saved_tensors
            dp, dr, coef = _unpack(
                p, src, dst, distance, mean, inv, grad, grad_inv, layout
            )
            if table.shape[0] == 4:
                totals = _totals(tokens, coef)
            else:
                totals = coef.new_zeros((table.shape[0], 2)).index_add_(0, tokens, coef)
            dt = totals[:, :1] * table - totals[:, 1:]
            return dp, None, None, None, dt, dr, None, None

    @triton.jit
    def _edge_norm_forward_kernel(
        P,
        SRC,
        DST,
        EDGE,
        RBF,
        W,
        B,
        OUT,
        E,
        PS0: tl.constexpr,
        PS1: tl.constexpr,
        SS: tl.constexpr,
        DS: tl.constexpr,
        ES0: tl.constexpr,
        ES1: tl.constexpr,
        RS0: tl.constexpr,
        RS1: tl.constexpr,
        PD: tl.constexpr,
        ED: tl.constexpr,
        RD: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # The edge decoder can exceed 2**31 elements in one inference batch.
        # Widen before multiplying a row by its feature width or input stride.
        row = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
        col = tl.arange(0, BLOCK)
        src = tl.load(SRC + row * SS, row < E, other=0)
        dst = tl.load(DST + row * DS, row < E, other=0)
        pair_col = col % PD
        pair_mask = (row[:, None] < E) & (col[None, :] < 2 * PD)
        a = tl.load(
            P + src[:, None] * PS0 + pair_col[None, :] * PS1, pair_mask, other=0
        )
        b = tl.load(
            P + dst[:, None] * PS0 + pair_col[None, :] * PS1, pair_mask, other=0
        )
        pair = tl.where(
            col[None, :] < PD,
            a.to(tl.float32) + b.to(tl.float32),
            tl.abs(a.to(tl.float32) - b.to(tl.float32)),
        )
        # Match the native pair arithmetic's intermediate BF16 rounding.
        pair = (
            (pair.to(a.dtype).to(tl.float32) * 0.7071067811865476)
            .to(a.dtype)
            .to(tl.float32)
        )
        edge = tl.load(
            EDGE + row[:, None] * ES0 + (col[None, :] - 2 * PD) * ES1,
            (row[:, None] < E)
            & (col[None, :] >= 2 * PD)
            & (col[None, :] < 2 * PD + ED),
            other=0,
        ).to(tl.float32)
        rbf = tl.load(
            RBF + row[:, None] * RS0 + (col[None, :] - 2 * PD - ED) * RS1,
            (row[:, None] < E)
            & (col[None, :] >= 2 * PD + ED)
            & (col[None, :] < 2 * PD + ED + RD),
            other=0,
        ).to(tl.float32)
        width = 2 * PD + ED + RD
        value = tl.where(
            col[None, :] < 2 * PD, pair, tl.where(col[None, :] < 2 * PD + ED, edge, rbf)
        )
        value = tl.where(col[None, :] < width, value, 0.0)
        mean = tl.sum(value, 1) / width
        centered = tl.where(col[None, :] < width, value - mean[:, None], 0.0)
        var = tl.sum(centered * centered, 1) / width
        norm = centered * tl.rsqrt(var + EPS)[:, None]
        weight = tl.load(W + col, col < width, other=0).to(tl.float32)
        bias = tl.load(B + col, col < width, other=0).to(tl.float32)
        tl.store(
            OUT + row[:, None] * width + col[None, :],
            norm * weight + bias,
            (row[:, None] < E) & (col[None, :] < width),
        )

    @triton_op("morph::edge_normalization", mutates_args={})
    def _edge_normalization(
        p: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge: torch.Tensor,
        rbf: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
        eps: float,
        store_bf16: bool = False,
    ) -> torch.Tensor:
        width = 2 * p.shape[1] + edge.shape[1] + rbf.shape[1]
        # Normalize in FP32 and round once to the consuming projection's input dtype.
        dtype = torch.bfloat16 if store_bf16 else torch.float32
        out = torch.empty((src.numel(), width), dtype=dtype, device=p.device)
        wrap_triton(_edge_norm_forward_kernel)[(triton.cdiv(src.numel(), 4),)](
            p,
            src,
            dst,
            edge,
            rbf,
            w,
            b,
            out,
            src.numel(),
            *p.stride(),
            src.stride(0),
            dst.stride(0),
            *edge.stride(),
            *rbf.stride(),
            p.shape[1],
            edge.shape[1],
            rbf.shape[1],
            eps,
            triton.next_power_of_2(width),
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out

    # Inductor finds called Triton functions through the kernel's module globals.
    # A nested helper works in eager mode but is missing from the compiled kernel.
    @triton.jit
    def _affine(Grad, W, DW, DB, row, mask, column, tile, norm):
        g = tl.load(Grad + row[:, None] * 704 + column[None, :], mask, 0).to(tl.float32)
        tl.store(DW + tile * 704 + column, tl.sum(g * norm, 0))
        tl.store(DB + tile * 704 + column, tl.sum(g, 0))
        return g * tl.load(W + column)[None, :]

else:
    _edge_normalization = None


def _supports_edge_norm_backward(p, src, dst, edge, distance, weight):
    """Check all strides and dimensions assumed by the backward kernel."""
    return (
        TRITON_AVAILABLE
        and p.is_cuda
        and p.dtype == torch.bfloat16
        and p.ndim == 2
        and p.shape[1] == 256
        and edge.shape == (src.numel(), 128)
        and distance.shape == (src.numel(), 64)
        and edge.dtype in (torch.bfloat16, torch.float32)
        and distance.dtype in (torch.bfloat16, torch.float32)
        and weight.shape == (704,)
        and weight.dtype == torch.float32
        and src.ndim == 1
        and dst.shape == src.shape
        and src.dtype == dst.dtype == torch.long
        and src.numel() > 0
        and all(
            x.is_contiguous() and x.device == p.device
            for x in (p, src, dst, edge, distance, weight)
        )
    )


@cache
def _load_edge_norm_backward():
    """Recompute the 704-channel edge features for the first-order gradient."""

    @triton.jit
    def _backward_kernel(
        P,
        Src,
        Dst,
        Edge,
        Rbf,
        W,
        Grad,
        DP,
        DE,
        DR,
        DW,
        DB,
        count,
        eps: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # Each row has two 256-channel pair features, 128 bond channels and 64
        # distance channels. Rebuild the pairs instead of saving an E x 704 input.
        tile = tl.program_id(0).to(tl.int64)
        row = tile * BLOCK + tl.arange(0, BLOCK)
        mask = row[:, None] < count
        col = tl.arange(0, 256)
        src = tl.load(Src + row, row < count, 0)
        dst = tl.load(Dst + row, row < count, 0)
        left = src[:, None] * 256 + col[None, :]
        right = dst[:, None] * 256 + col[None, :]
        a = tl.load(P + left, mask, 0).to(tl.float32)
        b = tl.load(P + right, mask, 0).to(tl.float32)
        scale = 0.7071067811865476
        s = (
            ((a + b).to(tl.bfloat16).to(tl.float32) * scale)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        d = (
            (tl.abs(a - b).to(tl.bfloat16).to(tl.float32) * scale)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        bond = tl.arange(0, 128)
        dist = tl.arange(0, 64)
        ei = row[:, None] * 128 + bond[None, :]
        ri = row[:, None] * 64 + dist[None, :]
        e = tl.load(Edge + ei, mask, 0).to(tl.float32)
        r = tl.load(Rbf + ri, mask, 0).to(tl.float32)
        mean = (tl.sum(s + d, 1) + tl.sum(e, 1) + tl.sum(r, 1)) / 704
        s, d = s - mean[:, None], d - mean[:, None]
        e, r = e - mean[:, None], r - mean[:, None]
        var = (tl.sum(s * s + d * d, 1) + tl.sum(e * e, 1) + tl.sum(r * r, 1)) / 704
        inv = tl.rsqrt(var + eps)
        s, d = s * inv[:, None], d * inv[:, None]
        e, r = e * inv[:, None], r * inv[:, None]

        gs = _affine(Grad, W, DW, DB, row, mask, col, tile, s)
        gd = _affine(Grad, W, DW, DB, row, mask, 256 + col, tile, d)
        ge = _affine(Grad, W, DW, DB, row, mask, 512 + bond, tile, e)
        gr = _affine(Grad, W, DW, DB, row, mask, 640 + dist, tile, r)
        avg = (tl.sum(gs + gd, 1) + tl.sum(ge, 1) + tl.sum(gr, 1)) / 704
        dot = (tl.sum(gs * s + gd * d, 1) + tl.sum(ge * e, 1) + tl.sum(gr * r, 1)) / 704
        ds = ((gs - avg[:, None] - s * dot[:, None]) * inv[:, None]).to(tl.bfloat16)
        dd = ((gd - avg[:, None] - d * dot[:, None]) * inv[:, None]).to(tl.bfloat16)
        tl.store(DE + ei, (ge - avg[:, None] - e * dot[:, None]) * inv[:, None], mask)
        tl.store(DR + ri, (gr - avg[:, None] - r * dot[:, None]) * inv[:, None], mask)
        # Repeated endpoints share a node. Accumulate in FP32 and cast once.
        ds = (ds.to(tl.float32) * scale).to(tl.bfloat16).to(tl.float32)
        dd = (dd.to(tl.float32) * scale).to(tl.bfloat16).to(tl.float32)
        signed = tl.where(a > b, dd, tl.where(a < b, -dd, 0.0))
        tl.atomic_add(DP + left, ds + signed, mask, sem="relaxed")
        tl.atomic_add(DP + right, ds - signed, mask, sem="relaxed")

    @triton_op("morph::edge_norm_backward", mutates_args={})
    def edge_norm_backward(
        p: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge: torch.Tensor,
        distance: torch.Tensor,
        weight: torch.Tensor,
        grad: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            not _supports_edge_norm_backward(p, src, dst, edge, distance, weight)
            or grad.shape != (src.numel(), 704)
            or grad.device != p.device
            or grad.dtype != torch.bfloat16
        ):
            raise ValueError("Unsupported training edge gradient layout")
        dp = torch.zeros_like(p, dtype=torch.float32)
        de = torch.empty_like(edge)
        dr = torch.empty_like(distance)
        blocks = triton.cdiv(src.numel(), 8)
        dw = weight.new_empty((blocks, 704))
        db = torch.empty_like(dw)
        wrap_triton(_backward_kernel)[(blocks,)](
            p,
            src,
            dst,
            edge,
            distance,
            weight,
            grad.contiguous(),
            dp,
            de,
            dr,
            dw,
            db,
            src.numel(),
            eps,
            8,
            num_warps=4,
        )
        return dp.to(p.dtype), de, dr, dw.sum(0), db.sum(0)

    return edge_norm_backward


_edge_norm_backward = _load_edge_norm_backward() if TRITON_AVAILABLE else None


class _TrainingEdgeNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, src, dst, edge, distance, weight, bias, eps):
        ctx.save_for_backward(p, src, dst, edge, distance, weight)
        ctx.eps = eps
        return _edge_normalization(p, src, dst, edge, distance, weight, bias, eps, True)

    @staticmethod
    def backward(ctx, grad):
        dp, de, dr, dw, db = _edge_norm_backward(*ctx.saved_tensors, grad, ctx.eps)
        return dp, None, None, de, dr, dw, db, None


def normalized_edge_features(p, edge_index, edge, distance, norm, *, next_linear=None):
    """Normalize edge features, or return ``None`` for the fallback.

    A plain BF16-autocast linear consumes BF16 inputs. Writing that format
    directly avoids a full FP32 edge matrix and its subsequent cast. Hooks
    still observe the ordinary normalization output.
    """
    if (
        _edge_normalization is None
        or active_preset() == "reference"
        or not p.is_cuda
        or (
            torch.is_grad_enabled()
            and (not fast_training() or _edge_norm_backward is None)
        )
        or any(
            x.dtype not in (torch.float32, torch.bfloat16) for x in (p, edge, distance)
        )
        or type(norm) is not nn.LayerNorm
        or not can_reuse_rows(norm)
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_forward_hooks
        or norm.weight is None
        or norm.bias is None
        or norm.weight.dtype != torch.float32
        or norm.bias.dtype != torch.float32
        or not norm.weight.is_contiguous()
        or not norm.bias.is_contiguous()
        or norm.normalized_shape
        != (2 * p.shape[1] + edge.shape[1] + distance.shape[1],)
        or (p.dtype != torch.float32 and not torch.is_autocast_enabled("cuda"))
    ):
        return None
    store_bf16 = (
        type(next_linear) is nn.Linear
        and next_linear.weight.dtype in (torch.float32, torch.bfloat16)
        and not next_linear._forward_pre_hooks
        and not next_linear._forward_hooks
        and not nn.modules.module._global_forward_pre_hooks
        and not nn.modules.module._global_forward_hooks
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )
    if torch.is_grad_enabled():
        src, dst = edge_index
        if not (
            store_bf16
            and _supports_edge_norm_backward(p, src, dst, edge, distance, norm.weight)
            and norm.bias.device == p.device
            and can_reuse_rows(next_linear)
            and not (torch.are_deterministic_algorithms_enabled() and not _warn_only())
        ):
            return None
        return _TrainingEdgeNorm.apply(
            p, src, dst, edge, distance, norm.weight, norm.bias, norm.eps
        )
    return _edge_normalization(
        p, *edge_index, edge, distance, norm.weight, norm.bias, norm.eps, store_bf16
    )
