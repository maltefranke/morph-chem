"""Triton attention for ragged queries, with first-order gradients.

Cross-attention reads dense interleaved keys/values and a shared packed
bias in FP32 or BF16. The BF16 self-attention paths share a forward kernel
for 16 heads of width 32 on Ada GPUs.
The backward path requires a contiguous pair bias and at most 128 tokens.
The dispatcher in attention.py checks eligibility before selecting either path.
"""

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from morph.performance import (
    fast_training,
)


@triton.jit
def _expand_triangle(Pairs, Diagonal, Counts, Starts, Out, n, TILE: tl.constexpr):
    graph = tl.program_id(0)
    size = tl.load(Counts + graph).to(tl.int32)
    start = tl.load(Starts + graph).to(tl.int64)
    pos = tl.program_id(1) * TILE + tl.arange(0, TILE)
    row, col = pos // n, pos % n
    lo, hi = tl.minimum(row, col), tl.maximum(row, col)
    pair = start + lo * (2 * size - lo - 1) // 2 + hi - lo - 1
    head = tl.arange(0, 16)
    flat = tl.load(
        Pairs + pair[:, None] * 16 + head[None, :],
        ((hi < size) & (row != col))[:, None],
        other=-float("inf"),
    )
    diagonal = tl.load(Diagonal + head)
    values = tl.where(((hi < size) & (row == col))[:, None], diagonal[None, :], flat)
    offset = (graph.to(tl.int64) * 16 + head[:, None]) * n * n + pos[None, :]
    tl.store(Out + offset, tl.trans(values), pos[None, :] < n * n)


@triton_op("morph::expand_triangle", mutates_args={})
def expand_triangle(
    pairs: torch.Tensor, diagonal: torch.Tensor, counts: torch.Tensor, n: int
) -> torch.Tensor:
    """Materialize the padded bias once in attention order from canonical pairs."""
    out = pairs.new_empty((counts.numel(), 16, n, n))
    if n and counts.numel():
        sizes = counts.long() * (counts - 1) // 2
        starts = sizes.cumsum(0) - sizes
        wrap_triton(_expand_triangle)[(counts.numel(), triton.cdiv(n * n, 128))](
            pairs.contiguous(),
            diagonal.contiguous(),
            counts.contiguous(),
            starts,
            out,
            n,
            128,
            num_warps=4,
        )
    return out


@triton.jit
def _squares(
    Pairs,
    Diagonal,
    Counts,
    PairStarts,
    Starts,
    Squares,
    BACKWARD: tl.constexpr,
    TILE: tl.constexpr,
):
    graph = tl.program_id(0)
    size = tl.load(Counts + graph)
    n = tl.maximum(size, 1)
    pos = tl.program_id(1) * TILE + tl.arange(0, TILE)
    i, j = pos // n, pos % n
    valid = pos < size * size
    lo, hi = tl.minimum(i, j), tl.maximum(i, j)
    index = tl.load(PairStarts + graph) + lo * (2 * n - lo - 1) // 2 + hi - lo - 1
    head = tl.arange(0, 16)
    base = tl.load(Starts + graph) * 16 + head * size * size
    square = base[:, None] + pos[None, :]
    triangle = index[:, None] * 16 + head[None, :]
    if BACKWARD:
        # Scores are directional. A symmetric bias receives *both* adjoints.
        g = tl.load(Squares + square, (valid & (i <= j))[None, :], 0)
        reverse = base[:, None] + (j * n + i)[None, :]
        other = tl.load(Squares + reverse, (valid & (i < j))[None, :], 0)
        tl.store(Pairs + triangle, tl.trans(g + other), (valid & (i < j))[:, None])
        diagonal = tl.sum(tl.where((i == j)[None, :], g.to(tl.float32), 0.0), 1)
        tile = graph * tl.num_programs(1) + tl.program_id(1)
        tl.store(Diagonal + tile * 16 + head, diagonal)
    else:
        values = tl.load(Pairs + triangle, (valid & (i != j))[:, None], 0)
        diag = tl.load(Diagonal + head)
        tl.store(
            Squares + square,
            tl.where((i == j)[None, :], diag[:, None], tl.trans(values)),
            valid[None, :],
        )


@triton_op("morph::pair_squares", mutates_args={})
def _pack_squares(
    pairs: torch.Tensor,
    diagonal: torch.Tensor,
    counts: torch.Tensor,
    pair_starts: torch.Tensor,
    starts: torch.Tensor,
    n: int,
    nodes: int,
) -> torch.Tensor:
    # sum(n_i**2) = 2 * pairs + nodes. No device read for allocation.
    squares = pairs.new_empty(((pairs.shape[0] * 2 + nodes) * 16,))
    grid = (counts.numel(), triton.cdiv(n * n, 128))
    wrap_triton(_squares)[grid](
        pairs.contiguous(),
        diagonal.contiguous(),
        counts,
        pair_starts,
        starts,
        squares,
        False,
        128,
        num_warps=4,
    )
    return squares


@triton_op("morph::pair_squares_backward", mutates_args={})
def _collapse_squares(
    grad: torch.Tensor,
    counts: torch.Tensor,
    pair_starts: torch.Tensor,
    starts: torch.Tensor,
    n: int,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    grid = (counts.numel(), triton.cdiv(n * n, 128))
    pairs = grad.new_empty((rows, 16))
    diagonal = grad.new_empty((*grid, 16), dtype=torch.float32)
    wrap_triton(_squares)[grid](
        pairs,
        diagonal,
        counts,
        pair_starts,
        starts,
        grad.contiguous(),
        True,
        128,
        num_warps=4,
    )
    return pairs, diagonal.sum(dim=(0, 1)).to(grad.dtype).view(1, 16)


class _PairSquares(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pairs, diag, counts, starts, n, nodes):
        sizes = counts * (counts - 1) // 2
        pair_starts = sizes.cumsum(0) - sizes
        ctx.save_for_backward(counts, pair_starts, starts)
        ctx.n = n
        ctx.rows = pairs.shape[0]
        return _pack_squares(pairs, diag, counts, pair_starts, starts, n, nodes)

    @staticmethod
    def backward(ctx, grad):
        dp, dd = _collapse_squares(grad, *ctx.saved_tensors, ctx.n, ctx.rows)
        return dp, dd, None, None, None, None


def pack_pair_squares(pairs, diagonal, counts, n, nodes):
    """Concatenate [heads, length, length] blocks, without padding."""
    counts = counts.long().contiguous()
    sizes = counts.square()
    starts = sizes.cumsum(0) - sizes
    return _PairSquares.apply(pairs, diagonal, counts, starts, n, nodes), starts


@triton.jit
def _normalized(X, Weight, offset, valid, feature, EPS: tl.constexpr):
    x = tl.load(X + offset, valid[:, None], other=0).to(tl.float32)
    x = x * tl.rsqrt(tl.sum(x * x, axis=1) / 32 + EPS)[:, None]
    return (x * tl.load(Weight + feature)[None, :]).to(tl.bfloat16)


@triton.jit
def _scaled_bias(b, factor):
    # Keep the BF16 rounding boundary of scale_pair_bias and mask before
    # applying zero or negative scales to the padded entries.
    finite = tl.abs(b.to(tl.float32)) < float("inf")
    return tl.where(
        finite, (b.to(tl.float32) * factor).to(b.dtype).to(tl.float32), -float("inf")
    )


@triton.jit
def _scores_and_values(
    Q,
    X,
    KW,
    Mask,
    Bias,
    factor,
    start,
    length,
    row,
    key,
    graph,
    head,
    n,
    bias_strides,
    mask_strides,
    EPS: tl.constexpr,
    BIASED: tl.constexpr,
):
    feature = tl.arange(0, 32)
    # Each atom stores 3 projections, 16 heads and 32 features.
    offset = (start.to(tl.int64) + key[:, None]) * 1536 + head * 32 + feature[None, :]
    k = _normalized(X + 512, KW, offset, key < length, feature, EPS)
    v = tl.load(X + 1024 + offset, key[:, None] < length, other=0)
    scores = tl.dot(Q, tl.trans(k)) * 0.1767766952966369
    if BIASED:
        origin = graph.to(tl.int64) * bias_strides[0] + head * bias_strides[1]
        index = origin + row[:, None] * bias_strides[2] + key[None, :] * bias_strides[3]
        bias = tl.load(
            Bias + index,
            (row < length)[:, None] & (key < n)[None, :],
            other=-float("inf"),
        )
        if factor is not None:
            bias = _scaled_bias(bias, factor)
        scores += bias.to(tl.float32)
    else:
        keep = tl.load(
            Mask + graph.to(tl.int64) * mask_strides[0] + key * mask_strides[1],
            key < n,
            other=0,
        )
        scores = tl.where(keep[None, :], scores, -float("inf"))
    return scores, v


@triton.jit
def _query_block(
    X,
    QW,
    KW,
    Mask,
    Bias,
    factor,
    Out,
    start,
    length,
    graph,
    head,
    n,
    bias_strides,
    mask_strides,
    first_row,
    EPS: tl.constexpr,
    BIASED: tl.constexpr,
    ROWS: tl.constexpr,
    SINGLE: tl.constexpr,
):
    row = first_row + tl.arange(0, ROWS)
    feature = tl.arange(0, 32)
    token = start.to(tl.int64) + row
    offset = token[:, None] * 1536 + head * 32 + feature[None, :]
    q = _normalized(X, QW, offset, row < length, feature, EPS)
    lane = tl.arange(0, 64)
    if SINGLE:
        scores, v = _scores_and_values(
            q,
            X,
            KW,
            Mask,
            Bias,
            factor,
            start,
            length,
            row,
            lane,
            graph,
            head,
            n,
            bias_strides,
            mask_strides,
            EPS,
            BIASED,
        )
        peak = tl.max(scores, 1)
        weights = tl.exp(scores - tl.where(peak == -float("inf"), 0.0, peak)[:, None])
        denominator = tl.sum(weights, 1)
        value = tl.dot(weights.to(tl.bfloat16), v)
    else:
        # Online softmax covers every key, including any explicitly unmasked padded
        # keys. Those keys contribute zero values but affect the denominator.
        peak = tl.full((ROWS,), -float("inf"), tl.float32)
        denominator = tl.full((ROWS,), 0.0, tl.float32)
        value = tl.full((ROWS, 32), 0.0, tl.float32)
        for block in range(tl.cdiv(n, 64)):
            scores, v = _scores_and_values(
                q,
                X,
                KW,
                Mask,
                Bias,
                factor,
                start,
                length,
                row,
                64 * block + lane,
                graph,
                head,
                n,
                bias_strides,
                mask_strides,
                EPS,
                BIASED,
            )
            new_peak = tl.maximum(peak, tl.max(scores, 1))
            safe_peak = tl.where(new_peak == -float("inf"), 0.0, new_peak)
            rescale = tl.exp(peak - safe_peak)
            weights = tl.exp(scores - safe_peak[:, None])
            value = value * rescale[:, None] + tl.dot(weights.to(tl.bfloat16), v)
            denominator = denominator * rescale + tl.sum(weights, 1)
            peak = new_peak
    value /= tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(
        Out + token[:, None] * 512 + head * 32 + feature[None, :],
        value,
        (row < length)[:, None],
    )


@triton.jit
def _forward_kernel(
    X,
    QW,
    KW,
    Offsets,
    Mask,
    Bias,
    Starts,
    Scale,
    Out,
    n,
    bs0,
    bs1,
    bs2,
    bs3,
    ms0,
    ms1,
    EPS: tl.constexpr,
    BIASED: tl.constexpr,
    CANONICAL_PADDING: tl.constexpr,
):
    graph = tl.program_id(0) // 16
    head = tl.program_id(0) % 16
    start = tl.load(Offsets + graph)
    length = tl.load(Offsets + graph + 1) - start
    if Starts is not None:
        n = length
        Bias = Bias + 16 * tl.load(Starts + graph)
        bias_strides = (0, n * n, n, 1)
    else:
        bias_strides = (bs0, bs1, bs2, bs3)
    mask_strides = (ms0, ms1)
    factor = tl.load(Scale + head).to(tl.float32) if Scale is not None else None
    # Only the built-in pair bias guarantees -inf beyond this molecule.
    # External biases may explicitly unmask padding, affecting softmax.
    limit = length if CANONICAL_PADDING else n
    if limit <= 64:
        if length <= 32:
            _query_block(
                X,
                QW,
                KW,
                Mask,
                Bias,
                factor,
                Out,
                start,
                length,
                graph,
                head,
                n,
                bias_strides,
                mask_strides,
                0,
                EPS,
                BIASED,
                32,
                True,
            )
        else:
            _query_block(
                X,
                QW,
                KW,
                Mask,
                Bias,
                factor,
                Out,
                start,
                length,
                graph,
                head,
                n,
                bias_strides,
                mask_strides,
                0,
                EPS,
                BIASED,
                64,
                True,
            )
    else:
        for tile in range(tl.cdiv(length, 32)):
            _query_block(
                X,
                QW,
                KW,
                Mask,
                Bias,
                factor,
                Out,
                start,
                length,
                graph,
                head,
                n,
                bias_strides,
                mask_strides,
                tile * 32,
                EPS,
                BIASED,
                32,
                False,
            )


# Keep the registered operator name stable for existing compiled graphs.
@triton_op("morph::short_packed_attention", mutates_args={})
def packed_attention_forward(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    offsets: torch.Tensor,
    mask: torch.Tensor,
    bias: torch.Tensor | None,
    eps: float,
    scale: torch.Tensor | None = None,
    canonical_padding: bool = False,
    starts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return packed attention for graph-contiguous QKV and the matching offsets."""
    out = qkv.new_empty((qkv.shape[0], 16, 32))
    batch = offsets.numel() - 1
    if batch:
        # Dynamic dimensions and strides must reach the launch at runtime.
        strides = bias.stride() if bias is not None and starts is None else (0, 0, 0, 0)
        wrap_triton(_forward_kernel)[(batch * 16,)](
            qkv.contiguous(),
            q_weight.contiguous(),
            k_weight.contiguous(),
            offsets.contiguous(),
            mask,
            bias if bias is not None else mask,
            starts,
            scale,
            out,
            mask.shape[1],
            *strides,
            *mask.stride(),
            eps,
            bias is not None,
            canonical_padding,
            num_warps=4,
        )
    return out


@triton.jit
def _rms(x, w, eps: tl.constexpr):
    xf = x.to(tl.float32)
    inv = tl.rsqrt(tl.sum(xf * xf, 1) / 32 + eps)
    norm = xf * inv[:, None]
    return (norm * w[None, :]).to(tl.bfloat16), norm, inv


@triton.jit
def _rms_grad(dy, norm, inv, w):
    dx = dy * w[None, :]
    proj = tl.sum(dx * norm, 1) / 32
    return (dx - proj[:, None] * norm) * inv[:, None], tl.sum(dy * norm, 0)


@triton.jit
def _backward_tile(
    inputs,
    outputs,
    pid,
    origin,
    start,
    length,
    n,
    EPS: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    CHUNKED: tl.constexpr = False,
):
    X, QW, KW, Bias, Scale, DY = inputs
    DX, DB, DW, DS = outputs
    j = tl.arange(0, N)
    d = tl.arange(0, 32)
    h = pid % 16
    ik = (start + j[:, None]) * 1536 + h * 32 + d[None, :] + 512
    qw = tl.load(QW + d)
    kw = tl.load(KW + d)
    k, nk, rk = _rms(tl.load(X + ik, (j < length)[:, None], 0), kw, EPS)
    v = tl.load(X + ik + 512, (j < length)[:, None], 0)
    dk = tl.full((N, 32), 0.0, tl.float32)
    dv = tl.full((N, 32), 0.0, tl.float32)
    dwq = tl.full((32,), 0.0, tl.float32)
    dscale = tl.full((), 0.0, tl.float32)
    # One program owns each graph/head. Large packed graphs reuse keys
    # and values over smaller query tiles. Dense inputs retain explicitly
    # unmasked padded keys in the softmax denominator.
    limit = length if CHUNKED else M
    for first in tl.range(0, limit, M, num_stages=1):
        i = first + tl.arange(0, M)
        iq = (start + i[:, None]) * 1536 + h * 32 + d[None, :]
        ib = origin + i[:, None] * n + j[None, :]
        io = (start + i[:, None]) * 512 + h * 32 + d[None, :]
        valid = (i < length)[:, None] & (j < n)[None, :]
        q, nq, rq = _rms(tl.load(X + iq, (i < length)[:, None], 0), qw, EPS)
        dy = tl.load(DY + io, (i < length)[:, None], 0)
        raw = tl.load(Bias + ib, valid, -float("inf"))
        if Scale is not None:
            factor = tl.load(Scale + h).to(tl.float32)
            b = _scaled_bias(raw, factor)
        else:
            b = raw.to(tl.float32)
        logits = tl.dot(q, tl.trans(k)) * 0.1767766952966369 + b
        peak = tl.max(logits, 1)
        p = tl.exp(logits - tl.where(peak == -float("inf"), 0.0, peak)[:, None])
        z = tl.sum(p, 1)
        p = p / tl.where(z > 0, z, 1.0)[:, None]
        dv = tl.dot(tl.trans(p.to(tl.bfloat16)), dy, dv)
        dp = tl.dot(dy, tl.trans(v))
        ds = p * (dp - tl.sum(p * dp, 1)[:, None])
        if Scale is not None:
            finite = tl.abs(raw.to(tl.float32)) < float("inf")
            grad = ds.to(raw.dtype).to(tl.float32)
            term = tl.where(finite, grad * raw.to(tl.float32), 0.0)
            dscale += tl.sum(term.to(raw.dtype).to(tl.float32))
            tl.store(DB + ib, tl.where(finite, grad * factor, 0.0), valid)
        else:
            tl.store(DB + ib, ds, valid)
        ds = (ds * 0.1767766952966369).to(tl.bfloat16)
        dq, wq = _rms_grad(tl.dot(ds, k), nq, rq, qw)
        dwq += wq
        dk = tl.dot(tl.trans(ds), q, dk)
        tl.store(DX + iq, dq, (i < length)[:, None])
    xk, dwk = _rms_grad(dk, nk, rk, kw)
    if Scale is not None:
        tl.store(DS + pid, dscale)
    tl.store(DX + ik, xk, (j < length)[:, None])
    tl.store(DX + ik + 512, dv, (j < length)[:, None])
    tl.store(DW + pid * 64 + d, dwq)
    tl.store(DW + pid * 64 + 32 + d, dwk)


@triton.jit
def _attention_backward_kernel(
    X,
    QW,
    KW,
    Offsets,
    Bias,
    Starts,
    Scale,
    DS,
    DY,
    DX,
    DB,
    DW,
    n,
    EPS: tl.constexpr,
    CANONICAL_PADDING: tl.constexpr,
    WIDTH: tl.constexpr,
):
    pid = tl.program_id(0)
    start = tl.load(Offsets + pid // 16).to(tl.int64)
    length = tl.load(Offsets + pid // 16 + 1) - start
    if Starts is not None:
        n = length
        origin = tl.load(Starts + pid // 16) * 16 + (pid % 16) * n * n
    else:
        origin = pid.to(tl.int64) * n * n
    inputs = (X, QW, KW, Bias, Scale, DY)
    outputs = (DX, DB, DW, DS)
    # A built-in pair bias masks every padded key. Short molecules can
    # skip entire key tiles even when the largest molecule exceeds 64.
    # Only the dense layout needs zeroing. Packed tiles write every real slot.
    limit = length if CANONICAL_PADDING else n
    if WIDTH:
        # Disjoint sizes use separate launches so a rare 128-atom tile
        # cannot determine register allocation for every molecule.
        if length > WIDTH or (WIDTH > 32 and length <= WIDTH // 2):
            return
        _backward_tile(
            inputs,
            outputs,
            pid,
            origin,
            start,
            length,
            n,
            EPS,
            32 if WIDTH == 128 else WIDTH,
            WIDTH,
            WIDTH == 128,
        )
    elif CANONICAL_PADDING and limit <= 32:
        _backward_tile(inputs, outputs, pid, origin, start, length, n, EPS, 32, 32)
    elif limit <= 64:
        _backward_tile(inputs, outputs, pid, origin, start, length, n, EPS, 64, 64)
    elif length <= 64:
        _backward_tile(inputs, outputs, pid, origin, start, length, n, EPS, 64, 128)
    else:
        _backward_tile(inputs, outputs, pid, origin, start, length, n, EPS, 128, 128)


@triton_op("morph::packed_attention_backward", mutates_args={})
def packed_attention_backward(
    x: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    offsets: torch.Tensor,
    bias: torch.Tensor,
    dy: torch.Tensor,
    eps: float,
    canonical_padding: bool = False,
    starts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx, dw, db, _ = _launch_backward(
        x, qw, kw, offsets, bias, dy, eps, None, canonical_padding, starts
    )
    return dx, dw, db


@triton_op("morph::scaled_packed_attention_backward", mutates_args={})
def _scaled_backward(
    x: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    offsets: torch.Tensor,
    bias: torch.Tensor,
    dy: torch.Tensor,
    eps: float,
    scale: torch.Tensor,
    canonical_padding: bool = False,
    starts: torch.Tensor | None = None,
    tiled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_backward(
        x, qw, kw, offsets, bias, dy, eps, scale, canonical_padding, starts, tiled
    )


def _launch_backward(
    x, qw, kw, offsets, bias, dy, eps, scale, canonical_padding, starts, tiled=False
):
    dx = torch.empty_like(x)
    db = torch.zeros_like(bias) if starts is None else torch.empty_like(bias)
    batch = offsets.numel() - 1
    blocks = batch * 16
    dw = qw.new_empty((blocks, 2, 32))
    ds = qw.new_empty((batch, 16)) if scale is not None else None
    if blocks:
        args = (
            x,
            qw,
            kw,
            offsets,
            bias,
            starts,
            scale,
            ds,
            dy.contiguous(),
            dx,
            db,
            dw,
            bias.shape[-1],
            eps,
            canonical_padding,
        )
        sizes = (
            ((32, 1), (64, 4), (128, 4)) if tiled and starts is not None else ((0, 8),)
        )
        for width, warps in sizes:
            wrap_triton(_attention_backward_kernel)[(blocks,)](
                *args, width, num_warps=warps
            )
    return dx, dw.sum(0), db, ds.sum(0).to(scale.dtype) if ds is not None else None


class _PackedAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        qw,
        kw,
        offsets,
        mask,
        bias,
        eps,
        scale,
        canonical_padding,
        starts,
        tiled,
    ):
        ctx.save_for_backward(x, qw, kw, offsets, bias, scale, starts)
        ctx.eps = eps
        ctx.canonical_padding = canonical_padding
        ctx.tiled = tiled
        return packed_attention_forward(
            x, qw, kw, offsets, mask, bias, eps, scale, canonical_padding, starts
        )

    @staticmethod
    def backward(ctx, dy):
        x, qw, kw, offsets, bias, scale, starts = ctx.saved_tensors
        if scale is None:
            dx, dw, db = packed_attention_backward(
                x, qw, kw, offsets, bias, dy, ctx.eps, ctx.canonical_padding, starts
            )
            ds = None
        else:
            dx, dw, db, ds = _scaled_backward(
                x,
                qw,
                kw,
                offsets,
                bias,
                dy,
                ctx.eps,
                scale,
                ctx.canonical_padding,
                starts,
                ctx.tiled,
            )
        dqw, dkw = dw.unbind()
        return dx, dqw, dkw, None, None, db, None, ds, None, None, None


def packed_attention_with_grad(
    x,
    qw,
    kw,
    offsets,
    mask,
    bias,
    eps,
    scale=None,
    canonical_padding=False,
    starts=None,
):
    """Recompute logits during backward, optionally using a per-head geometry scale."""
    return _PackedAttention.apply(
        x,
        qw,
        kw,
        offsets,
        mask,
        bias,
        eps,
        scale,
        canonical_padding,
        starts,
        fast_training() and starts is not None,
    )


# FP32 and BF16 cross-attention for 32-channel heads with a shared geometric bias.
@triton.jit
def _distance_squared(X, Y, i, j, qi, kj, col, K):
    if Y is None:
        return tl.load(
            X + i[:, None] * K + col[None, :], qi[:, None] & kj[None, :], 0.0
        )
    else:
        # Three coordinates per real atom. No padded distance matrix or sqrt.
        x = tl.load(X + i * 3, qi, 0.0)
        y = tl.load(X + i * 3 + 1, qi, 0.0)
        z = tl.load(X + i * 3 + 2, qi, 0.0)
        dx = x[:, None] - tl.load(Y + j * 3, kj, 0.0)[None, :]
        dy = y[:, None] - tl.load(Y + j * 3 + 1, kj, 0.0)[None, :]
        dz = z[:, None] - tl.load(Y + j * 3 + 2, kj, 0.0)[None, :]
        return dx * dx + dy * dy + dz * dz


@triton.jit
def _cross_forward(
    Q,
    KV,
    Bias,
    Offsets,
    Y,
    Lse,
    K,
    KeyOffsets,
    X,
    Ypos,
    Gamma,
    H: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    T: tl.constexpr,
):
    h = tl.program_id(0)
    b = tl.program_id(1)
    start = tl.load(Offsets + b)
    count = tl.load(Offsets + b + 1) - start
    pid = tl.program_id(2)
    if pid * M >= count:
        return
    if KeyOffsets is not None:
        key_start = tl.load(KeyOffsets + b)
        keys = tl.load(KeyOffsets + b + 1) - key_start
        scale = -tl.load(Gamma)
    else:
        key_start = b * K
        keys = K
    rows = pid * M + tl.arange(0, M)
    d = tl.arange(0, D)
    ri = (start + rows) * H + h
    pos = ri[:, None] * D + d[None, :]
    valid = (rows < count)[:, None]
    q = tl.load(Q + pos, valid, 0.0)
    mx = tl.full((M,), -float("inf"), tl.float32)
    den = tl.full((M,), 0.0, tl.float32)
    acc = tl.full((M, D), 0.0, tl.float32)
    # Stream keys once per query tile. An entire prefix can be masked.
    for t in range(0, keys, T):
        j = t + tl.arange(0, T)
        ptr = KV + ((key_start + j)[:, None] * (2 * H) + h) * D + d[None, :]
        k = tl.load(ptr, (j < keys)[:, None], 0.0)
        v = tl.load(ptr + H * D, (j < keys)[:, None], 0.0)
        if KeyOffsets is not None:
            d2 = _distance_squared(
                X, Ypos, start + rows, key_start + j, rows < count, j < keys, j, K
            )
            bias = tl.where(
                (j < keys)[None, :], (scale * d2).to(q.dtype), -float("inf")
            )
        else:
            bias = tl.load(
                Bias + (start + rows)[:, None] * K + j[None, :],
                valid & (j < K)[None, :],
                -float("inf"),
            )
        logits = tl.dot(q, tl.trans(k), input_precision="ieee") * (D**-0.5) + bias
        m = tl.maximum(tl.max(logits, 1), mx)
        safe_m = tl.where(m == -float("inf"), 0.0, m)
        p = tl.exp(logits - safe_m[:, None])
        alpha = tl.exp(mx - safe_m)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None], input_precision="ieee")
        den = den * alpha + tl.sum(p, 1)
        mx = m
    norm = tl.where(den == 0.0, 1.0, den)
    tl.store(Y + pos, acc / norm[:, None], valid)
    tl.store(
        Lse + ri, tl.where(den == 0.0, float("inf"), mx + tl.log(norm)), rows < count
    )


@triton.jit
def _cross_backward(
    Q,
    KV,
    Bias,
    Offsets,
    Y,
    Lse,
    DY,
    DQ,
    DKV,
    DB,
    R,
    K,
    KeyOffsets,
    X,
    Ypos,
    Gamma,
    H: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    T: tl.constexpr,
):
    h = tl.program_id(0)
    b = tl.program_id(1)
    start = tl.load(Offsets + b)
    count = tl.load(Offsets + b + 1) - start
    pid = tl.program_id(2)
    if KeyOffsets is not None:
        key_start = tl.load(KeyOffsets + b)
        keys = tl.load(KeyOffsets + b + 1) - key_start
        if pid * T >= keys:
            return
        scale = -tl.load(Gamma)
        dg = 0.0
    else:
        key_start = b * K
        keys = K
    j = pid * T + tl.arange(0, T)
    d = tl.arange(0, D)
    kp = ((key_start + j)[:, None] * (2 * H) + h) * D + d[None, :]
    k = tl.load(KV + kp, (j < keys)[:, None], 0.0)
    v = tl.load(KV + kp + H * D, (j < keys)[:, None], 0.0)
    dk = tl.full((T, D), 0.0, tl.float32)
    dv = tl.full((T, D), 0.0, tl.float32)
    # Each block owns a key tile and visits only this graph's query rows.
    # Write both projection gradients interleaved to match the KV linear.
    for first in range(0, count, M):
        rows = first + tl.arange(0, M)
        ri = (start + rows) * H + h
        pos = ri[:, None] * D + d[None, :]
        valid = (rows < count)[:, None]
        q = tl.load(Q + pos, valid, 0.0)
        y = tl.load(Y + pos, valid, 0.0)
        dy = tl.load(DY + pos, valid, 0.0)
        lse = tl.load(Lse + ri, rows < count, 0.0)
        if KeyOffsets is not None:
            d2 = _distance_squared(
                X, Ypos, start + rows, key_start + j, rows < count, j < keys, j, K
            )
            bias = tl.where(
                (j < keys)[None, :], (scale * d2).to(q.dtype), -float("inf")
            )
        else:
            bias = tl.load(
                Bias + (start + rows)[:, None] * K + j[None, :],
                valid & (j < K)[None, :],
                -float("inf"),
            )
        logits = tl.dot(q, tl.trans(k), input_precision="ieee") * (D**-0.5) + bias
        p = tl.exp(logits - lse[:, None])
        dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
        ds = p * (dp - tl.sum(dy.to(tl.float32) * y.to(tl.float32), 1)[:, None])
        dv = tl.dot(tl.trans(p.to(dy.dtype)), dy, dv, input_precision="ieee")
        dk = tl.dot(tl.trans(ds.to(q.dtype)), q, dk, input_precision="ieee")
        dq = tl.dot(ds.to(k.dtype), k, input_precision="ieee")
        if KeyOffsets is not None:
            # Only the distance coefficient needs a gradient. Reduce its
            # chain rule here rather than writing H x queries x keys.
            dg -= tl.sum(ds.to(q.dtype).to(tl.float32) * d2)
            tl.atomic_add(DQ + pos, dq, valid, sem="relaxed")
        else:
            tl.store(DQ + pid * R * H * D + pos, dq, valid)
        if KeyOffsets is None and DB is not None:
            tl.store(
                DB + (h * R + start + rows)[:, None] * K + j[None, :],
                ds,
                valid & (j < K)[None, :],
            )
    if KeyOffsets is not None:
        tl.store(DB + (b * H + h) * tl.num_programs(2) + pid, dg)
    tl.store(DKV + kp, dk * (D**-0.5), (j < keys)[:, None])
    tl.store(DKV + kp + H * D, dv, (j < keys)[:, None])


@triton_op("morph::cross_forward", mutates_args={})
def _cross_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_queries: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = q.shape
    batch, keys, _ = kv.shape
    heads = width // 32
    out = torch.empty_like(q)
    lse = q.new_empty((rows, heads), dtype=torch.float32)
    wrap_triton(_cross_forward)[(heads, batch, triton.cdiv(max_queries, 64))](
        q,
        kv,
        bias,
        offsets,
        out,
        lse,
        keys,
        None,
        None,
        None,
        None,
        heads,
        32,
        64,
        64,
        num_warps=4,
        num_stages=1,
    )
    return out, lse


@triton_op("morph::cross_backward", mutates_args={})
def _cross_bwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad: torch.Tensor,
    need_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, width = q.shape
    batch, keys, _ = kv.shape
    heads = width // 32
    tiles = triton.cdiv(keys, 64)
    # Avoid atomics on the shared query rows and per-head bias.
    partial = q.new_empty((tiles, rows, width), dtype=torch.float32)
    dkv = torch.empty_like(kv)
    db = bias.new_empty((heads, rows, keys)) if need_bias else None
    wrap_triton(_cross_backward)[(heads, batch, tiles)](
        q,
        kv,
        bias,
        offsets,
        out,
        lse,
        grad.contiguous(),
        partial,
        dkv,
        db,
        rows,
        keys,
        None,
        None,
        None,
        None,
        heads,
        32,
        32,
        64,
        num_warps=4,
        num_stages=1,
    )
    return (
        (partial.sum(0) * 32**-0.5).to(q.dtype),
        dkv,
        db.sum(0) if db is not None else bias.new_empty((0,)),
    )


class _PackedCrossAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, bias, offsets, max_queries):
        out, lse = _cross_fwd(q, kv, bias, offsets, max_queries)
        ctx.save_for_backward(q, kv, bias, offsets, out, lse)
        return out

    @staticmethod
    def backward(ctx, grad):
        need_bias = ctx.needs_input_grad[2]
        dq, dkv, db = _cross_bwd(*ctx.saved_tensors, grad, need_bias)
        return dq, dkv, db if need_bias else None, None, None


packed_cross_attention = _PackedCrossAttention.apply


@triton_op("morph::geometric_cross_forward", mutates_args={})
def _geometric_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    offsets: torch.Tensor,
    key_offsets: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor | None,
    gamma: torch.Tensor,
    max_queries: int,
    max_keys: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = q.shape[1] // 32
    out = torch.empty_like(q)
    # Inside triton_op, Python len() converts the symbolic row count into
    # a constant. Keep both launch grids and saved activations dynamic.
    lse = q.new_empty((q.shape[0], heads), dtype=torch.float32)
    grid = (heads, offsets.shape[0] - 1, triton.cdiv(max_queries, 64))
    wrap_triton(_cross_forward)[grid](
        q,
        kv,
        None,
        offsets,
        out,
        lse,
        max_keys,
        key_offsets,
        x,
        y,
        gamma,
        heads,
        32,
        64,
        64,
        num_warps=4,
        num_stages=1,
    )
    return out, lse


@triton.jit
def _sum_distance_grad(Partial, Out, size, BLOCK: tl.constexpr):
    # Each attention tile writes a single FP32 partial. Keep the flat
    # index integral even when both batch size and key count are symbolic.
    lane = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for start in range(0, size, BLOCK):
        i = start + lane
        acc += tl.load(Partial + i, i < size, 0.0)
    tl.store(Out, tl.sum(acc, axis=0))


@triton_op("morph::geometric_cross_backward", mutates_args={})
def _geometric_bwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    offsets: torch.Tensor,
    key_offsets: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor | None,
    gamma: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad: torch.Tensor,
    max_keys: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    heads = q.shape[1] // 32
    # The ligand is typically much shorter than the pocket. Each program
    # owns its key gradients and accumulates across short query tiles.
    ada = torch.cuda.get_device_capability(q.device) == (8, 9)
    m = 16 if ada else 32
    n = 128 if ada and q.dtype == torch.bfloat16 else 64
    grid = (heads, offsets.shape[0] - 1, triton.cdiv(max_keys, n))
    dq = torch.zeros_like(q, dtype=torch.float32)
    dkv = torch.empty_like(kv)
    # Inductor 2.9 can generate fractional offsets for a split reduction
    # over the dynamic grid. Reduce the linear tile buffer directly.
    dg = gamma.new_zeros((grid[0] * grid[1] * grid[2],))
    wrap_triton(_cross_backward)[grid](
        q,
        kv,
        None,
        offsets,
        out,
        lse,
        grad.contiguous(),
        dq,
        dkv,
        dg,
        q.shape[0],
        max_keys,
        key_offsets,
        x,
        y,
        gamma,
        heads,
        32,
        m,
        n,
        num_warps=2 if ada and q.dtype == torch.float32 else 4,
        num_stages=1,
    )
    dgamma = torch.empty_like(gamma)
    wrap_triton(_sum_distance_grad)[(1,)](dg, dgamma, dg.numel(), 2048, num_warps=8)
    return (dq * 32**-0.5).to(q.dtype), dkv, dgamma


class _GeometricCrossAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, offsets, key_offsets, x, y, gamma, max_queries, max_keys):
        out, lse = _geometric_fwd(
            q, kv, offsets, key_offsets, x, y, gamma, max_queries, max_keys
        )
        ctx.save_for_backward(q, kv, offsets, key_offsets, x, y, gamma, out, lse)
        ctx.max_keys = max_keys
        return out

    @staticmethod
    def backward(ctx, grad):
        dq, dkv, dg = _geometric_bwd(*ctx.saved_tensors, grad, ctx.max_keys)
        return dq, dkv, None, None, None, None, dg, None, None


geometric_cross_attention = _GeometricCrossAttention.apply
