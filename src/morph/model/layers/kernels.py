# Triton imports are deferred so CPU-only installations can import the model.
# ruff: noqa: PLC0415

"""Fused CUDA operations shared by the model layers.

SwiGLU, QKV packing and graph broadcast keep their PyTorch fallbacks here.
Packed attention and symmetric edge kernels live with their respective layers.
Triton is imported only when the corresponding CUDA implementation is loaded.
"""

from __future__ import annotations

from functools import cache

import torch
import torch.nn as nn

from morph.model.layers import TRITON_AVAILABLE
from morph.model.layers.symmetric_edges import can_reuse_rows
from morph.performance import (
    active_preset,
    fast_generation,
    fast_training,
    option,
)


@cache
def _load_swiglu_projection():
    """Register the BF16 feed-forward projection and gating kernel."""
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    @triton.jit
    def projection_gate(
        X,
        W,
        Bias,
        Y,
        M,
        H: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Fuse the checkpoint-shaped BF16 linear projection and gate."""
        # Reuse input and weight tiles across neighboring output blocks.
        pm = tl.cdiv(M, BM)
        pn = tl.cdiv(H, BN)
        pid = tl.program_id(0)
        first_m = (pid // (8 * pn)) * 8
        group = tl.minimum(pm - first_m, 8)
        m = (first_m + (pid % (8 * pn)) % group) * BM + tl.arange(0, BM)
        m = m.to(tl.int64)
        start_n = ((pid % (8 * pn)) // group) * BN
        lane = tl.arange(0, 2 * BN)
        n = start_n + lane % BN + (lane // BN) * H
        k = tl.arange(0, BK)
        acc = tl.full((BM, 2 * BN), 0, tl.float32)
        for block in range(K // BK):
            k_tile = block * BK + k
            x = tl.load(X + m[:, None] * K + k_tile[None, :], m[:, None] < M, other=0)
            w = tl.load(
                W + n[:, None] * K + k_tile[None, :],
                (start_n + lane % BN < H)[:, None],
                other=0,
            )
            acc = tl.dot(x, tl.trans(w), acc)
        b = tl.load(Bias + n, start_n + lane % BN < H, other=0)
        # The compiled PyTorch GEMM stores BF16 before the FP32 bias and gate.
        linear = acc.to(tl.bfloat16).to(tl.float32) + b[None, :].to(tl.float32)
        gate, value = tl.split(tl.permute(tl.reshape(linear, (BM, 2, BN)), (0, 2, 1)))
        out = gate * tl.sigmoid(gate) * value
        col = start_n + tl.arange(0, BN)
        tl.store(
            Y + m[:, None] * H + col[None, :],
            out,
            (m < M)[:, None] & (col < H)[None, :],
        )

    @triton_op("morph::swiglu_projection", mutates_args={})
    def project(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        if (
            x.ndim != 2
            or weight.ndim != 2
            or x.shape[1] != weight.shape[1]
            or weight.shape[1] not in (256, 512)
            or weight.shape[0] not in (512, 2688)
            or bias.shape != (weight.shape[0],)
            or not x.is_cuda
            or x.device != weight.device
            or x.device != bias.device
            or x.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or bias.dtype not in (torch.float32, torch.bfloat16)
            or not (
                x.is_contiguous() and weight.is_contiguous() and bias.is_contiguous()
            )
        ):
            raise ValueError("Unsupported SwiGLU tensor layout")
        rows = x.shape[0]
        hidden = weight.shape[0] // 2
        output = x.new_empty((rows, hidden))
        if rows == 0:
            return output
        # Larger row tiles reuse the weights across twice as many atoms.
        tile = 128 if fast_generation() else 64
        grid = (triton.cdiv(rows, tile) * triton.cdiv(hidden, 64),)
        wrap_triton(projection_gate)[grid](
            x,
            weight,
            bias,
            output,
            rows,
            hidden,
            x.shape[1],
            tile,
            64,
            32,
            num_warps=4,
            num_stages=4 if fast_generation() else 3,
        )
        return output

    return project


_swiglu_projection = _load_swiglu_projection() if TRITON_AVAILABLE else None


def swiglu_gate(x):
    """Apply the standard SiLU gate to the two projected halves."""
    gate, value = x.chunk(2, dim=-1)
    return nn.functional.silu(gate) * value


# First-order BF16 readouts for the GEOM decoder and feed-forward blocks.
if TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    @triton.jit
    def _training_projection(
        X,
        W,
        B,
        Pre,
        Head,
        Y,
        rows,
        D: tl.constexpr,
        H: tl.constexpr,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        Outputs: tl.constexpr,
    ):
        tl.static_assert(H % N == 0 and D % K == 0)
        # Each block owns matching gate and value columns. Reuse each tile
        # of X and keep the two accumulators separate through the epilogue.
        pid = tl.program_id(0)
        i = (pid // (H // N) * M + tl.arange(0, M)).to(tl.int64)
        j = pid % (H // N) * N + tl.arange(0, N)
        valid = (i < rows)[:, None]
        gate = tl.full((M, N), 0.0, tl.float32)
        value = tl.full((M, N), 0.0, tl.float32)
        for base in range(0, D, K):
            k = base + tl.arange(0, K)
            x = tl.load(X + i[:, None] * D + k[None, :], valid, 0.0)
            w = W + j[:, None] * D + k[None, :]
            gate = tl.dot(x, tl.trans(tl.load(w)), gate)
            value = tl.dot(x, tl.trans(tl.load(w + H * D)), value)

        # Match training addmm's BF16 cast after the bias. Backward needs
        # these values, but the gate can consume them without reloading.
        g = (gate + tl.load(B + j)[None, :].to(tl.float32)).to(tl.bfloat16)
        v = (value + tl.load(B + H + j)[None, :].to(tl.float32)).to(tl.bfloat16)
        off = i[:, None] * (2 * H) + j[None, :]
        tl.store(Pre + off, g, valid)
        tl.store(Pre + off + H, v, valid)
        gf = g.to(tl.float32)
        hidden = (gf * tl.sigmoid(gf) * v.to(tl.float32)).to(tl.bfloat16)
        if D == 256:
            # Reduce the binary or four-class head directly from the gate tile.
            for c in tl.static_range(Outputs):
                weight = tl.load(Head + c * H + j).to(tl.float32)
                part = tl.sum(hidden.to(tl.float32) * weight[None, :], 1)
                tl.store(Y + (pid % (H // N) * Outputs + c) * rows + i, part, i < rows)
        else:
            tl.store(Y + i[:, None] * H + j[None, :], hidden, valid)

    @triton_op("morph::training_gate", mutates_args={})
    def _training_gate(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, head: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, d = x.shape
        h = weight.shape[0] // 2
        m, n = 128, 64
        pre = x.new_empty((rows, 2 * h))
        result = (
            x.new_empty((h // n, head.shape[0] * rows), dtype=torch.float32)
            if d == 256
            else x.new_empty((rows, h))
        )
        wrap_triton(_training_projection)[(triton.cdiv(rows, m) * (h // n),)](
            x,
            weight,
            bias,
            pre,
            head,
            result,
            rows,
            d,
            h,
            m,
            n,
            32,
            head.shape[0] if d == 256 else 1,
            num_warps=4,
            num_stages=4,
        )
        return pre, result

    @triton.jit
    def _edit_logit(X, W, B, Out, rows, BLOCK: tl.constexpr):
        # One scalar per pair. Round the hidden row just as for an autocast
        # linear, but never spill the full [pairs, 256] matrix to memory.
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        j = tl.arange(0, 256)
        off = i[:, None] * 512 + j[None, :]
        valid = (i < rows)[:, None]
        g = tl.load(X + off, valid, 0).to(tl.float32)
        v = tl.load(X + off + 256, valid, 0).to(tl.float32)
        w = tl.load(W + j).to(tl.float32)
        hidden = (g * tl.sigmoid(g) * v).to(tl.bfloat16).to(tl.float32)
        result = tl.sum(hidden * w[None, :], 1) + tl.load(B).to(tl.float32)
        tl.store(Out + i, result, i < rows)

    @triton.jit
    def _gate_derivatives(g, v, dh, sigmoid):
        dg = dh * v * sigmoid * (1.0 + g * (1.0 - sigmoid))
        dv = dh * (g * sigmoid)
        return dg.to(tl.bfloat16), dv.to(tl.bfloat16)

    @triton.jit
    def _edit_backward(
        Pre,
        W,
        OutW,
        DY,
        DX,
        DPre,
        Partial,
        rows,
        M: tl.constexpr,
        K: tl.constexpr,
        Outputs: tl.constexpr,
    ):
        # A block owns all 256 input features of M bonds. Feed each pair of
        # SwiGLU derivatives straight into the input gradient while they are
        # still in registers. Only the weight gradient needs to reread DPre.
        block = tl.program_id(0).to(tl.int64)
        i = block * M + tl.arange(0, M)
        j = tl.arange(0, 256)
        dx = tl.full((M, 256), 0.0, tl.float32)
        for base in range(0, 256, K):
            k = base + tl.arange(0, K)
            off = i[:, None] * 512 + k[None, :]
            mask = (i < rows)[:, None]
            g = tl.load(Pre + off, mask, 0.0).to(tl.float32)
            v = tl.load(Pre + off + 256, mask, 0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            hidden = (g * sig * v).to(tl.bfloat16).to(tl.float32)
            partial = Partial + block * ((2 + Outputs) * 256) + k
            dh = tl.full((M, K), 0.0, tl.float32)
            for c in tl.static_range(Outputs):
                dy = tl.load(DY + i * Outputs + c, i < rows, 0.0).to(tl.float32)
                w = tl.load(OutW + c * 256 + k).to(tl.float32)
                dh += dy[:, None] * w[None, :]
                tl.store(partial + (2 + c) * 256, tl.sum(hidden * dy[:, None], 0))
            dg, dv = _gate_derivatives(g, v, dh.to(tl.bfloat16).to(tl.float32), sig)
            ptr = W + k[:, None] * 256 + j[None, :]
            dx = tl.dot(dg, tl.load(ptr), dx)
            dx = tl.dot(dv, tl.load(ptr + 256 * 256), dx)
            tl.store(DPre + off, dg, mask)
            tl.store(DPre + off + 256, dv, mask)
            tl.store(partial, tl.sum(dg.to(tl.float32), 0))
            tl.store(partial + 256, tl.sum(dv.to(tl.float32), 0))
        tl.store(DX + i[:, None] * 256 + j[None, :], dx, (i < rows)[:, None])

    @triton.jit
    def _mlp_backward(
        X, W, DY, DX, Partial, rows, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr
    ):
        # DY @ W is only used by the two SwiGLU derivatives. Consume each
        # tile in registers, with one partial gate-bias reduction per tile.
        # Advance columns first so adjacent programs reuse the same DY
        # rows before moving to the next group of atoms.
        r = tl.program_id(1).to(tl.int64)
        i = r * M + tl.arange(0, M)
        j = tl.program_id(0) * N + tl.arange(0, N)
        active = (i < rows)[:, None]
        acc = tl.full((M, N), 0.0, tl.float32)
        for base in range(0, 512, K):
            k = base + tl.arange(0, K)
            dy = tl.load(DY + i[:, None] * 512 + k[None, :], active, 0)
            w = tl.load(W + k[:, None] * 1344 + j[None, :], (j < 1344)[None, :], 0)
            acc = tl.dot(dy, w, acc)
        off = i[:, None] * 2688 + j[None, :]
        mask = active & (j < 1344)[None, :]
        g = tl.load(X + off, mask, 0).to(tl.float32)
        v = tl.load(X + off + 1344, mask, 0).to(tl.float32)
        dg, dv = _gate_derivatives(
            g, v, acc.to(tl.bfloat16).to(tl.float32), tl.sigmoid(g)
        )
        tl.store(DX + off, dg, mask)
        tl.store(DX + off + 1344, dv, mask)
        ptr = Partial + r * 2688 + j
        tl.store(ptr, tl.sum(dg.to(tl.float32), 0), j < 1344)
        tl.store(ptr + 1344, tl.sum(dv.to(tl.float32), 0), j < 1344)

    @triton_op("morph::edit_logit", mutates_args={})
    def _score(pre: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = pre.new_empty((pre.shape[0], 1))
        wrap_triton(_edit_logit)[(triton.cdiv(pre.shape[0], 8),)](
            pre, w, b, out, pre.shape[0], 8, num_warps=4
        )
        return out

    @triton_op("morph::edit_logit_backward", mutates_args={})
    def _score_grad(
        pre: torch.Tensor, weight: torch.Tensor, w: torch.Tensor, dy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dx = pre.new_empty((pre.shape[0], 256))
        dpre = torch.empty_like(pre)
        groups = triton.cdiv(pre.shape[0], 32)
        partial = pre.new_empty((groups, (2 + w.shape[0]) * 256), dtype=torch.float32)
        wrap_triton(_edit_backward)[(groups,)](
            pre,
            weight,
            w,
            dy.contiguous(),
            dx,
            dpre,
            partial,
            pre.shape[0],
            32,
            32,
            w.shape[0],
            num_warps=4,
            num_stages=2,
        )
        return dx, dpre, partial.sum(0).to(pre.dtype)

    @triton_op("morph::mlp_gate_backward", mutates_args={})
    def _mlp_grad(
        pre: torch.Tensor, w: torch.Tensor, dy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dx = torch.empty_like(pre)
        m, n, k = 64, 64, 64
        groups = triton.cdiv(pre.shape[0], m)
        partial = pre.new_empty((groups, 2688), dtype=torch.float32)
        wrap_triton(_mlp_backward)[(triton.cdiv(1344, n), groups)](
            pre,
            w,
            dy.contiguous(),
            dx,
            partial,
            pre.shape[0],
            m,
            n,
            k,
            num_warps=4,
            num_stages=3,
        )
        return dx, partial.sum(0).to(pre.dtype)

    class _ProjectedSwiGLU(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, bias, out_weight, out_bias, bond):
            if fast_training():
                pre, gated = _training_gate(x, weight, bias, out_weight)
                hidden = None if bond else gated
            else:
                pre = nn.functional.linear(x, weight, bias)
                hidden = None if bond else swiglu_gate(pre)
            ctx.save_for_backward(x, weight, pre, hidden, out_weight)
            if bond:
                if fast_training():
                    return (
                        (
                            gated.sum(0).view(out_weight.shape[0], -1).T
                            + out_bias.float()
                        )
                        .to(x.dtype)
                        .contiguous()
                    )
                return _score(pre, out_weight, out_bias)
            return nn.functional.linear(hidden, out_weight, out_bias)

        @staticmethod
        def backward(ctx, dy):
            x, weight, pre, hidden, out_weight = ctx.saved_tensors
            if hidden is None:
                dx, dpre, reduced = _score_grad(pre, weight, out_weight, dy)
                db, dw_out = reduced[:512], reduced[512:].view_as(out_weight)
            else:
                dpre, db = _mlp_grad(pre, out_weight, dy)
                dx = dpre @ weight
                dw_out = dy.T @ hidden
            return dx, dpre.T @ x, db, dw_out, dy.sum(0), None

    _training_projections = _ProjectedSwiGLU.apply
else:
    _training_projections = None


def training_swiglu(x, gate, out, *, bond):
    """Keep custom linears, hooks and unsupported training layouts on PyTorch."""
    if (
        _training_projections is None
        or not torch.is_grad_enabled()
        or not x.is_cuda
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
        or torch.are_deterministic_algorithms_enabled()
        or x.dtype not in (torch.float32, torch.bfloat16)
        or x.ndim != 2
        or x.shape[0] == 0
        or x.shape[1] != (256 if bond else 512)
        or not x.is_contiguous()
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_backward_hooks
        or nn.modules.module._global_backward_pre_hooks
    ):
        return None
    for layer in (gate, out):
        if (
            type(layer) is not nn.Linear
            or layer.bias is None
            or not can_reuse_rows(layer)
            or layer.weight.device != x.device
            or layer.weight.dtype != torch.float32
            or layer.bias.dtype != torch.float32
            or layer.bias.shape != (layer.weight.shape[0],)
            or not layer.weight.is_contiguous()
            or not layer.bias.is_contiguous()
        ):
            return None
    width = 256 if bond else 1344
    allowed = (1, 4) if bond and fast_training() else ((1,) if bond else (512,))
    if (
        gate.weight.shape != (2 * width, x.shape[1])
        or out.weight.shape[0] not in allowed
        or out.weight.shape[1] != width
    ):
        return None
    return _training_projections(
        x.bfloat16(),
        gate.weight.bfloat16(),
        gate.bias.bfloat16(),
        out.weight.bfloat16(),
        out.bias.bfloat16(),
        bond,
    )


def fused_swiglu(x, linear, *, node_rows=None):
    """Use the specialized inference projection when the checkpoint layout matches."""
    if (
        active_preset() == "reference"
        or _swiglu_projection is None
        or not torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not x.is_cuda
        or x.ndim != 2
        or not x.is_contiguous()
        or x.dtype not in (torch.float32, torch.bfloat16)
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
        or type(linear) is not nn.Linear
        or linear.weight.shape not in ((2688, 512), (512, 256))
        or x.shape[1] != linear.in_features
        or linear.bias is None
        or linear.weight.dtype not in (torch.float32, torch.bfloat16)
        or linear.bias.dtype != linear.weight.dtype
        or linear.weight.device != x.device
        or linear.bias.device != x.device
        or not linear.weight.is_contiguous()
        or not linear.bias.is_contiguous()
        # Small batches can cross the edge-row cutoff during sampling. Decide
        # from the much smaller node tensor first to avoid a second compiled graph.
        or (node_rows is not None and node_rows < 2048)
        or x.shape[0] < 12288
        or "forward" in linear.__dict__
        or linear._forward_hooks
        or linear._forward_pre_hooks
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
    ):
        return None
    capability = torch.cuda.get_device_capability(x.device)
    if capability != (8, 9):
        return None
    return _swiglu_projection(
        x.to(torch.bfloat16), linear.weight.to(torch.bfloat16), linear.bias
    )


@cache
def _load_fused_qkv_packing():
    """Normalize Q/K and write the padded attention layout in one CUDA launch."""
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    @triton.jit
    def pack_kernel(
        QKV,
        QW,
        KW,
        OFFSETS,
        OUT,
        N,
        HEADS: tl.constexpr,
        D: tl.constexpr,
        EPS: tl.constexpr,
        S0: tl.constexpr,
        S1: tl.constexpr,
        S2: tl.constexpr,
        S3: tl.constexpr,
        BLOCK: tl.constexpr,
        ROWS: tl.constexpr,
        HEAD_TILE: tl.constexpr,
        GRAPH_FIRST: tl.constexpr,
    ):
        if GRAPH_FIRST:
            graph = tl.program_id(0)
            row_tile = tl.program_id(1)
        else:
            graph = tl.program_id(1)
            row_tile = tl.program_id(0)
        row_head = tl.arange(0, ROWS * HEAD_TILE)
        row = row_tile * ROWS + row_head // HEAD_TILE
        head = tl.program_id(2) * HEAD_TILE + row_head % HEAD_TILE
        start = tl.load(OFFSETS + graph).to(tl.int64)
        end = tl.load(OFFSETS + graph + 1)
        d = tl.arange(0, BLOCK)
        store = ((row < N) & (head < HEADS))[:, None] & (d[None, :] < D)
        valid = store & (start + row[:, None] < end)
        offset = ((start + row) * S0 + head * S2)[:, None] + d[None, :] * S3
        q = tl.load(QKV + offset, valid, other=0).to(tl.float32)
        k = tl.load(QKV + offset + S1, valid, other=0).to(tl.float32)
        v = tl.load(QKV + offset + 2 * S1, valid, other=0)
        q = q * tl.rsqrt(tl.sum(q * q, 1) / D + EPS)[:, None]
        k = k * tl.rsqrt(tl.sum(k * k, 1) / D + EPS)[:, None]
        q = q * tl.load(QW + d, d < D, other=0).to(tl.float32)[None, :]
        k = k * tl.load(KW + d, d < D, other=0).to(tl.float32)[None, :]
        token = graph.to(tl.int64) * N + row
        out = ((token * 3 * HEADS + head) * D)[:, None] + d[None, :]
        tl.store(OUT + out, q, store)
        tl.store(OUT + out + HEADS * D, k, store)
        tl.store(OUT + out + 2 * HEADS * D, v, store)

    @triton_op("morph::pack_normalized_qkv", mutates_args={})
    def pack(
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        offsets: torch.Tensor,
        max_seqlen: int,
        eps: float,
    ) -> torch.Tensor:
        batch_size = offsets.numel() - 1
        heads, dim = qkv.shape[2:]
        out = qkv.new_empty((batch_size, max_seqlen, 3, heads, dim))
        if batch_size == 0 or max_seqlen == 0:
            return out
        # Adjacent heads are contiguous in the checkpoint's packed QKV layout.
        rows, head_tile, warps = (2, 4, 4) if heads == 16 and dim == 32 else (8, 1, 4)
        row_tiles = triton.cdiv(max_seqlen, rows)
        # Only the CUDA x grid dimension supports more than 65,535 blocks.
        graph_first = batch_size > 65535
        grid_xy = (batch_size, row_tiles) if graph_first else (row_tiles, batch_size)
        grid = (*grid_xy, triton.cdiv(heads, head_tile))
        wrap_triton(pack_kernel)[grid](
            qkv,
            q_weight,
            k_weight,
            offsets,
            out,
            max_seqlen,
            heads,
            dim,
            eps,
            *qkv.stride(),
            triton.next_power_of_2(dim),
            rows,
            head_tile,
            graph_first,
            num_warps=warps,
            enable_fp_fusion=False,
        )
        return out

    return pack


_pack_normalized_qkv = _load_fused_qkv_packing() if TRITON_AVAILABLE else None


def supports_qkv_packing(qkv, q_norm, k_norm, *, training=False):
    """Check the packed CUDA layout and RMSNorm weights shared by both kernels."""
    return (
        _pack_normalized_qkv is not None
        and active_preset() != "reference"
        and qkv.is_cuda
        and (training or not torch.is_grad_enabled())
        and qkv.dtype in (torch.float32, torch.bfloat16)
        and type(q_norm) is nn.RMSNorm
        and type(k_norm) is nn.RMSNorm
        and can_reuse_rows(q_norm)
        and can_reuse_rows(k_norm)
        and not nn.modules.module._global_forward_hooks
        and not nn.modules.module._global_forward_pre_hooks
        and not nn.modules.module._global_backward_hooks
        and not nn.modules.module._global_backward_pre_hooks
        and q_norm.weight is not None
        and k_norm.weight is not None
        and q_norm.weight.dtype == torch.float32
        and k_norm.weight.dtype == torch.float32
        and q_norm.normalized_shape == k_norm.normalized_shape == (qkv.shape[-1],)
        and q_norm.weight.is_contiguous()
        and k_norm.weight.is_contiguous()
        and q_norm.eps is not None
        and q_norm.eps == k_norm.eps
    )


def pack_normalized_qkv(qkv, offsets, max_seqlen, q_norm, k_norm):
    """Return fused padded QKV, or ``None`` when native packing is required.

    The caller must supply graph-contiguous packed QKV and the corresponding
    cumulative lengths. CPU, autograd, and unsupported normalization layouts
    use the ordinary PyTorch path in attention.py.
    """
    if not supports_qkv_packing(qkv, q_norm, k_norm):
        return None
    return _pack_normalized_qkv(
        qkv, q_norm.weight, k_norm.weight, offsets, max_seqlen, q_norm.eps
    )


@cache
def _load_training_conditioning():
    """Keep graph-level gradients in registers during the per-node backward."""
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    @triton.jit
    def _condition_norm_grad(
        X,
        Scale,
        Offsets,
        DY,
        Skip,
        DX,
        DS,
        DB,
        stride,
        V,
        Gate,
        DV,
        DG,
        gate_stride,
        EPS: tl.constexpr,
        M: tl.constexpr,
    ):
        graph = tl.program_id(0)
        start = tl.load(Offsets + graph).to(tl.int64)
        end = tl.load(Offsets + graph + 1)
        j = tl.arange(0, 512)
        factor = 1.0 + tl.load(Scale + graph * stride + j).to(tl.float32)
        ds = tl.full((512,), 0.0, tl.float32)
        db = tl.full((512,), 0.0, tl.float32)
        if V is not None:
            gate = tl.load(Gate + graph * gate_stride + j).to(tl.float32)
            dg = tl.full((512,), 0.0, tl.float32)
        for base in tl.range(start, end, M, num_stages=1):
            i = base + tl.arange(0, M)
            pos = i[:, None] * 512 + j[None, :]
            valid = (i < end)[:, None]
            x = tl.load(X + pos, valid, 0).to(tl.float32)
            dy = tl.load(DY + pos, valid, 0).to(tl.float32)
            centered = x - (tl.sum(x, 1) / 512)[:, None]
            inv = tl.rsqrt(tl.sum(centered * centered, 1) / 512 + EPS)
            unit = centered * inv[:, None]
            g = dy * factor[None, :]
            dx = (
                g
                - (tl.sum(g, 1) / 512)[:, None]
                - unit * (tl.sum(g * unit, 1) / 512)[:, None]
            )
            # The raw branch also consumes x. Add its gradient here so
            # the compiler never has to rebuild the chain of residual sums.
            skip = tl.load(Skip + pos, valid, 0).to(tl.float32)
            grad = (dx * inv[:, None]).to(tl.bfloat16).to(tl.float32)
            total = (grad + skip).to(tl.bfloat16)
            tl.store(DX + pos, total, valid)
            if V is not None:
                # The preceding residual consumes the same rounded gradient.
                v = tl.load(V + pos, valid, 0).to(tl.float32)
                dv = total.to(tl.float32)
                tl.store(DV + pos, dv * gate[None, :], valid)
                dg += tl.sum((dv * v).to(tl.bfloat16).to(tl.float32), 0)
            ds += tl.sum((dy * unit).to(tl.bfloat16).to(tl.float32), 0)
            db += tl.sum(dy, 0)
        tl.store(DS + graph * 512 + j, ds)
        tl.store(DB + graph * 512 + j, db)
        if V is not None:
            tl.store(DG + graph * 512 + j, dg)

    @triton.jit
    def _condition_gate_grad(V, Gate, Offsets, DY, DV, DG, stride, M: tl.constexpr):
        graph = tl.program_id(0)
        start = tl.load(Offsets + graph).to(tl.int64)
        end = tl.load(Offsets + graph + 1)
        j = tl.program_id(1) * 128 + tl.arange(0, 128)
        gate = tl.load(Gate + graph * stride + j).to(tl.float32)
        dg = tl.full((128,), 0.0, tl.float32)
        for base in tl.range(start, end, M):
            i = base + tl.arange(0, M)
            pos = i[:, None] * 512 + j[None, :]
            valid = (i < end)[:, None]
            v = tl.load(V + pos, valid, 0).to(tl.float32)
            dy = tl.load(DY + pos, valid, 0).to(tl.float32)
            tl.store(DV + pos, dy * gate[None, :], valid)
            dg += tl.sum((dy * v).to(tl.bfloat16).to(tl.float32), 0)
        tl.store(DG + graph * 512 + j, dg)

    @triton_op("morph::condition_norm_grad", mutates_args={})
    def _norm_grad(
        x: torch.Tensor,
        scale: torch.Tensor,
        offsets: torch.Tensor,
        dy: torch.Tensor,
        skip: torch.Tensor,
        eps: float,
        residual: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        dx = torch.empty_like(x)
        ds = scale.new_empty(scale.shape)
        db = torch.empty_like(ds)
        outputs = [dx, db, ds]
        gate_args = (None, None, None, None, 0)
        if residual:
            v, gate = residual
            dv = torch.empty_like(v)
            dg = gate.new_empty(gate.shape)
            outputs.extend((dv, dg))
            gate_args = (v, gate, dv, dg, gate.stride(0))
        wrap_triton(_condition_norm_grad)[(scale.shape[0],)](
            x,
            scale,
            offsets,
            dy.contiguous(),
            skip.contiguous(),
            dx,
            ds,
            db,
            scale.stride(0),
            *gate_args,
            eps,
            8,
            num_warps=4,
        )
        return outputs

    @triton_op("morph::condition_gate_grad", mutates_args={})
    def _gate_grad(
        v: torch.Tensor, gate: torch.Tensor, offsets: torch.Tensor, dy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dv = torch.empty_like(v)
        dg = gate.new_empty(gate.shape)
        wrap_triton(_condition_gate_grad)[(gate.shape[0], 4)](
            v, gate, offsets, dy.contiguous(), dv, dg, gate.stride(0), 16, num_warps=4
        )
        return dv, dg

    class _AdaptiveNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, shift, scale, batch, offsets, eps, *residual):
            if residual:
                value, gate = residual
                x = x + gate[batch] * value
            ctx.save_for_backward(x, scale, offsets, *residual)
            ctx.eps = eps
            unit = nn.functional.layer_norm(x.float(), (512,), eps=eps)
            # Route both uses through this Function to collect both gradients.
            return x, (unit * (1 + scale[batch]) + shift[batch]).to(x.dtype)

        @staticmethod
        def backward(ctx, skip, dy):
            x, scale, offsets, *residual = ctx.saved_tensors
            dx, db, ds, *gate_grads = _norm_grad(
                x, scale, offsets, dy, skip, ctx.eps, residual
            )
            return dx, db, ds, None, None, None, *gate_grads

    class _Residual(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, value, gate, batch, offsets):
            ctx.save_for_backward(value, gate, offsets)
            return x + gate[batch] * value

        @staticmethod
        def backward(ctx, dy):
            return dy, *_gate_grad(*ctx.saved_tensors, dy), None, None

    return _AdaptiveNorm.apply, _Residual.apply


training_conditioning = _load_training_conditioning() if TRITON_AVAILABLE else None


def graph_broadcast(values, batch_idx, offsets=None):
    return values[batch_idx]


@cache
def _load_fused_graph_broadcast():
    """Load the first-order CUDA graph-condition reduction once.

    Keep Triton optional for native indexing and CPU imports. The reduction
    uses FP32 accumulation with a different order from native indexing.
    """
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    @triton.jit
    def _sum_graph_rows(
        grad,
        offsets,
        output,
        width: tl.constexpr,
        row_stride: tl.constexpr,
        col_stride: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        graph = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        start = tl.load(offsets + graph)
        end = tl.load(offsets + graph + 1)
        rows = start + tl.arange(0, BLOCK_N)
        accum = tl.full((BLOCK_N, BLOCK_D), 0, tl.float32)
        # Fixed-size tiles cover arbitrary graph lengths without atom bucketing or
        # specializing the compiled model for each maximum atom count.
        for tile_start in range(start, end, BLOCK_N):
            rows = tile_start + tl.arange(0, BLOCK_N)
            values = tl.load(
                grad + rows[:, None] * row_stride + cols[None, :] * col_stride,
                (rows[:, None] < end) & (cols[None, :] < width),
                other=0,
            )
            accum += values.to(tl.float32)
        total = tl.sum(accum, axis=0)
        tl.store(output + graph * width + cols, total, cols < width)

    @triton_op("morph::sum_graph_rows", mutates_args={})
    def sum_graph_rows(grad: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        out = torch.empty(
            (offsets.numel() - 1, grad.shape[1]), device=grad.device, dtype=grad.dtype
        )
        wrap_triton(_sum_graph_rows)[(out.shape[0], triton.cdiv(grad.shape[1], 64))](
            grad,
            offsets,
            out,
            grad.shape[1],
            grad.stride(0),
            grad.stride(1),
            32,
            64,
        )
        return out

    class TritonBroadcast(torch.autograd.Function):
        @staticmethod
        def forward(ctx, values, batch_idx, offsets):
            ctx.save_for_backward(offsets)
            return values[batch_idx]

        @staticmethod
        def backward(ctx, grad):
            (offsets,) = ctx.saved_tensors
            return sum_graph_rows(grad, offsets), None, None

    def graph_broadcast(values, batch_idx, offsets=None):
        if (
            offsets is None
            or option("FUSED_BROADCAST", "1") != "1"
            or not values.is_cuda
            or not torch.is_grad_enabled()
            or values.dtype not in (torch.float32, torch.bfloat16)
        ):
            return values[batch_idx]
        return TritonBroadcast.apply(values, batch_idx, offsets)

    return graph_broadcast


if TRITON_AVAILABLE:
    graph_broadcast = _load_fused_graph_broadcast()
