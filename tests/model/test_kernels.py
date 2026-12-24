# Optional CUDA/compiler imports stay behind test skip gates.
# ruff: noqa: PLC0415

"""Kernels regression tests."""

import math
import os

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
@pytest.mark.parametrize("input_width,gate_width", [(512, 1344), (256, 256)])
def test_swiglu_projection_rounds_matmul_before_adding_bias(input_width, gate_width):
    """A halfway dot product distinguishes the two possible BF16 cast locations."""
    from morph.model.layers.kernels import _load_swiglu_projection

    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    x = torch.zeros(65, input_width, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros(
        2 * gate_width, input_width, device="cuda", dtype=torch.bfloat16
    )
    x[:, 0] = 1
    x[:, 1] = 1 / 256
    weight[:, :2] = 1
    bias = torch.linspace(-0.25, 0.25, 2 * gate_width, device="cuda")
    actual = _load_swiglu_projection()(x, weight, bias)

    # 1 + 1/256 is exactly halfway between adjacent BF16 values and rounds to 1.
    gate, value = (1 + bias).chunk(2)
    expected = (torch.nn.functional.silu(gate) * value).bfloat16()
    torch.testing.assert_close(actual, expected.expand_as(actual), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_swiglu_dispatch_preserves_small_batches_and_hooks(monkeypatch):
    from morph.model.layers import kernels

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("BF16 tensor cores required")
    linear = torch.nn.Linear(512, 2688, device="cuda")
    x = torch.empty(12288, 512, device="cuda", dtype=torch.bfloat16)
    marker = object()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))
    monkeypatch.setattr(kernels, "_swiglu_projection", lambda *_: marker)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert kernels.fused_swiglu(x, linear) is None
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert kernels.fused_swiglu(x[:12287], linear) is None
        assert kernels.fused_swiglu(x, linear, node_rows=2047) is None
        assert kernels.fused_swiglu(x, linear, node_rows=2048) is marker
        assert kernels.fused_swiglu(x, linear) is marker
        handle = linear.register_forward_hook(lambda *_: None)
        try:
            assert kernels.fused_swiglu(x, linear) is None
        finally:
            handle.remove()


def test_swiglu_eager_preserves_linear_hooks_state_and_gradients():
    from morph.model.backbones.dit import SwiGLU

    module = SwiGLU(16, 32).eval()
    inputs = torch.randn(4, 16, requires_grad=True)
    calls = []
    handle = module.gate_value.register_forward_hook(lambda *args: calls.append(True))
    try:
        module(inputs).sum().backward()
    finally:
        handle.remove()
    assert calls == [True]
    assert inputs.grad is not None
    assert list(module.state_dict()) == [
        "gate_value.weight",
        "gate_value.bias",
        "out_proj.weight",
        "out_proj.bias",
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("heads,dim", [(16, 32), (3, 7)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_packed_qkv_normalizes_real_atoms_and_zeros_padding(heads, dim, dtype):
    from morph.model.layers.kernels import pack_normalized_qkv

    lengths = [13, 0, 1, 7]
    offsets = torch.tensor([0, 13, 13, 14, 21], device="cuda", dtype=torch.int32)
    qkv = torch.randn(sum(lengths), 3, heads, 2 * dim, device="cuda", dtype=dtype)[
        ..., ::2
    ]
    q_norm = torch.nn.RMSNorm(dim, eps=1e-6, device="cuda")
    k_norm = torch.nn.RMSNorm(dim, eps=1e-6, device="cuda")
    q_norm.weight.normal_()
    k_norm.weight.normal_()
    actual = pack_normalized_qkv(qkv, offsets, 15, q_norm, k_norm)
    for graph, raw in enumerate(qkv.split(lengths)):
        length = lengths[graph]
        for channel, norm in enumerate((q_norm, k_norm)):
            values = raw[:, channel].float()
            expected = values * torch.rsqrt(
                values.square().mean(-1, keepdim=True) + norm.eps
            )
            expected = (expected * norm.weight).to(dtype)
            torch.testing.assert_close(actual[graph, :length, channel], expected)
        torch.testing.assert_close(actual[graph, :length, 2], raw[:, 2], rtol=0, atol=0)
        assert torch.count_nonzero(actual[graph, length:]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_packed_qkv_supports_more_than_one_cuda_y_grid():
    from morph.model.layers.kernels import pack_normalized_qkv

    offsets = torch.zeros(65537, device="cuda", dtype=torch.int32)
    offsets[-1] = 1
    qkv = torch.ones(1, 3, 1, 4, device="cuda")
    norm = torch.nn.RMSNorm(4, eps=1e-6, device="cuda")
    out = pack_normalized_qkv(qkv, offsets, 1, norm, norm)
    assert out.shape == (65536, 1, 3, 1, 4)
    assert torch.count_nonzero(out[:-1]) == 0
    torch.testing.assert_close(out[-1, 0, 2], qkv[0, 2])


@pytest.mark.skipif(
    os.environ.get("MORPH_TEST_LARGE_CUDA") != "1",
    reason="allocates an 8 GiB CUDA output",
)
@torch.inference_mode()
def test_edge_normalization_addresses_past_int32():
    from morph.model.layers.symmetric_edges import normalized_edge_features

    width = 704
    rows = 2**31 // width + 2
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 9 * 2**30:
        pytest.skip("requires 9 GiB of free CUDA memory")
    p = torch.randn(2, 256, device="cuda")
    src, dst = torch.arange(2, device="cuda").split(1)
    edge = torch.randn(1, 128, device="cuda")
    rbf = torch.randn(1, 64, device="cuda")
    norm = torch.nn.LayerNorm(width, device="cuda")
    expected = normalized_edge_features(p, (src, dst), edge, rbf, norm)
    result = normalized_edge_features(
        p,
        (src.expand(rows), dst.expand(rows)),
        edge.expand(rows, -1),
        rbf.expand(rows, -1),
        norm,
    )
    torch.testing.assert_close(result[-1:], expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compiled", [False, True])
def test_fused_edge_features_match_native_normalization(dtype, compiled):
    if not torch.cuda.is_available():
        assert not os.environ.get("MORPH_REQUIRE_CUDA_TESTS"), (
            "Allocated GPU is unavailable"
        )
        pytest.skip("CUDA required")
    from morph.model.layers.symmetric_edges import normalized_edge_features

    torch.manual_seed(53)
    norm = torch.nn.LayerNorm(37, device="cuda")
    linear = torch.nn.Linear(37, 13, device="cuda")
    with torch.no_grad():
        norm.weight.normal_()
        norm.bias.normal_()
    normalize = (
        torch.compile(normalized_edge_features, fullgraph=True, dynamic=True)
        if compiled
        else normalized_edge_features
    )
    # Strided inputs and changing edge counts exercise the kernel's addressing.
    for count in (17, 193, 0):
        p = torch.randn(43, 24, device="cuda", dtype=dtype)[:, ::2]
        edge = torch.randn(count, 10, device="cuda", dtype=dtype)[:, ::2]
        distance = torch.randn(count, 16, device="cuda", dtype=dtype)[:, ::2]
        rows, cols = torch.randint(43, (2, count), device="cuda")
        assert normalized_edge_features(p, (rows, cols), edge, distance, norm) is None
        with (
            torch.inference_mode(),
            torch.autocast(
                "cuda", enabled=dtype == torch.bfloat16, dtype=torch.bfloat16
            ),
        ):
            expected = norm(
                torch.cat(
                    (
                        math.sqrt(0.5) * (p[rows] + p[cols]),
                        math.sqrt(0.5) * (p[rows] - p[cols]).abs(),
                        edge,
                        distance,
                    ),
                    dim=-1,
                )
            )
            actual = normalize(p, (rows, cols), edge, distance, norm)
            assert actual is not None
            assert actual.dtype == expected.dtype
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
            linear_input = normalize(
                p, (rows, cols), edge, distance, norm, next_linear=linear
            )
            torch.testing.assert_close(linear_input, actual.to(dtype), rtol=0, atol=0)
            torch.testing.assert_close(
                linear(linear_input), linear(actual), rtol=0, atol=0
            )
            swapped = normalize(p, (cols, rows), edge, distance, norm)
            torch.testing.assert_close(actual, swapped, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("width", "hidden"), [(512, 1344), (256, 256)])
def test_bulk_swiglu_tiles_match_with_partial_row_group(width, hidden, monkeypatch):
    from morph.model.layers import kernels

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("bulk projection tuned on Ada")
    torch.manual_seed(304)
    x = torch.randn(12307, width, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(2 * hidden, width, device="cuda", dtype=x.dtype)
    bias = torch.randn(2 * hidden, device="cuda")
    project = kernels._load_swiglu_projection()
    monkeypatch.setattr(kernels, "fast_generation", lambda: False)
    expected = project(x, weight, bias)
    monkeypatch.setattr(kernels, "fast_generation", lambda: True)
    torch.testing.assert_close(project(x, weight, bias), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compiled", [False, True])
def test_training_edge_norm_gradients(compiled, monkeypatch):
    from morph.model.layers import symmetric_edges

    monkeypatch.setenv("MORPH_PERFORMANCE", "training")
    torch.manual_seed(73)
    norm = torch.nn.LayerNorm(704, device="cuda")
    linear = torch.nn.Linear(704, 256, device="cuda")
    with torch.no_grad():
        norm.weight.normal_()
        norm.bias.normal_()
    normalize = symmetric_edges.normalized_edge_features
    if compiled:
        normalize = torch.compile(normalize, fullgraph=True, dynamic=True)
    for count in (19, 129):
        p = torch.randn(
            21, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        edge = torch.randn(count, 128, device="cuda", dtype=p.dtype, requires_grad=True)
        rbf = torch.randn(count, 64, device="cuda", requires_grad=True)
        src, dst = torch.randint(21, (2, count), device="cuda")
        dst[0] = src[0]
        with torch.autocast("cuda", dtype=p.dtype):
            a, b = p[src], p[dst]
            ref = norm(
                torch.cat(
                    (
                        (a + b) * math.sqrt(0.5),
                        (a - b).abs() * math.sqrt(0.5),
                        edge,
                        rbf,
                    ),
                    dim=1,
                )
            ).to(p.dtype)
            out = normalize(p, (src, dst), edge, rbf, norm, next_linear=linear)
        assert out is not None
        torch.testing.assert_close(out, ref, atol=0.003, rtol=0.009)
        grad = torch.randn(704, count, dtype=p.dtype, device="cuda").T
        inputs = (p, edge, rbf, norm.weight, norm.bias)
        expected = torch.autograd.grad(ref, inputs, grad)
        actual = torch.autograd.grad(out, inputs, grad)
        for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
            error = (x.float() - y.float()).norm() / y.float().norm()
            assert error < (0.012 if i == 0 else 0.002), (i, error)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_training_edge_norm_fallback(monkeypatch):
    from morph.model.layers import symmetric_edges

    monkeypatch.setenv("MORPH_PERFORMANCE", "training")
    norm = torch.nn.LayerNorm(704, device="cuda")
    linear = torch.nn.Linear(704, 256, device="cuda")
    p = torch.randn(7, 256, device="cuda", dtype=torch.bfloat16)
    edge = torch.randn(5, 128, device="cuda")
    distance = torch.randn(5, 64, device="cuda")
    src, dst = torch.randint(7, (2, 5), device="cuda")

    def run(x=p):
        return symmetric_edges.normalized_edge_features(
            x, (src, dst), edge, distance, norm, next_linear=linear
        )

    assert run() is None
    with torch.autocast("cuda", dtype=p.dtype):
        assert run(p.float()) is None
        assert run(p.T.contiguous().T) is None
        with norm.register_forward_hook(lambda *args: None):
            assert run() is None
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        monkeypatch.setattr(
            torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False
        )
        assert run() is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_fused_broadcast_variable_lengths_and_gradients(dtype):
    if not torch.cuda.is_available():
        assert not os.environ.get("MORPH_REQUIRE_CUDA_TESTS"), (
            "Allocated GPU is unavailable"
        )
        pytest.skip("CUDA required")
    from morph.model.layers.kernels import _load_fused_graph_broadcast

    compiled = torch.compile(_load_fused_graph_broadcast(), dynamic=True)
    torch.manual_seed(91)
    for lengths in ([0, 1, 2, 31, 32, 33, 70], [0, 3, 40, 0]):
        lengths = torch.tensor(lengths, device="cuda")
        offsets = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).int()
        batch = torch.arange(len(lengths), device="cuda").repeat_interleave(lengths)
        values = torch.randn(
            len(lengths), 67, device="cuda", dtype=dtype, requires_grad=True
        )
        probe = torch.randn(batch.numel(), 67, device="cuda", dtype=dtype)
        expected = values[batch]
        actual = compiled(values, batch, offsets)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        (reference,) = torch.autograd.grad(
            (expected.float() * probe.float()).sum(), (values,)
        )
        (result,) = torch.autograd.grad(
            (actual.float() * probe.float()).sum(), (values,)
        )
        assert torch.isfinite(result).all()
        error = (
            result.float() - reference.float()
        ).norm() / reference.float().norm().clamp_min(1e-8)
        assert error < (0.03 if dtype == torch.bfloat16 else 1e-6)
        assert torch.count_nonzero(result[lengths == 0]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width,hidden", [(256, 256), (512, 1344)])
def test_training_gate_rounds_after_bias(width, hidden):
    """The saved projection and the gate must see the same rounded values."""
    from morph.model.layers.kernels import _training_gate

    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    x = torch.zeros(129, width, device="cuda", dtype=torch.bfloat16)
    x[:, 0], x[:, 1] = 1, 1 / 256
    weight = x.new_zeros((2 * hidden, width))
    weight[:, :2] = 1
    bias = x.new_full((2 * hidden,), 1 / 512)
    bias[hidden:] = -1 / 512
    head = x.new_ones((1 if width == 256 else 512, hidden))
    pre, result = _training_gate(x, weight, bias, head)

    # The dot is exactly halfway between two BF16 values. A cast before
    # bias addition would incorrectly round both halves down to one.
    expected = (1 + 1 / 256 + bias.float()).bfloat16().expand_as(pre)
    torch.testing.assert_close(pre, expected, rtol=0, atol=0)
    g, v = expected.float().chunk(2, dim=1)
    gated = (torch.nn.functional.silu(g) * v).bfloat16()
    if width == 256:
        result = result.sum(0)
        gated = gated.float().sum(1)
    torch.testing.assert_close(result, gated, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "outputs,fused", [(512, False), (512, True), (1, False), (1, True), (4, True)]
)
def test_projected_swiglu_training(compiled, outputs, fused, monkeypatch):
    from morph.model.layers import kernels

    monkeypatch.setattr(kernels, "fast_training", lambda: fused)

    torch.manual_seed(93)
    width, hidden = (256, 256) if outputs != 512 else (512, 1344)
    gate = torch.nn.Linear(width, 2 * hidden, device="cuda")
    out = torch.nn.Linear(hidden, outputs, device="cuda")
    x = torch.randn(513, width, device="cuda", requires_grad=True)
    with torch.no_grad():
        x[1].zero_()
    dy = torch.randn(outputs, len(x), device="cuda", dtype=torch.bfloat16).T
    args = (x, *gate.parameters(), *out.parameters())

    def run(inp):
        return kernels.training_swiglu(inp, gate, out, bond=outputs != 512)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        with out.register_forward_hook(lambda *_: None):
            assert run(x) is None
        with gate.register_full_backward_hook(lambda *_: None):
            assert run(x) is None
        assert run(x[:0]) is None
        g, v = gate(x).chunk(2, dim=1)
        expected = out(torch.nn.functional.silu(g) * v)
        actual = (
            torch.compile(run, dynamic=True, fullgraph=True) if compiled else run
        )(x)
    assert actual is not None
    assert actual.dtype == expected.dtype == torch.bfloat16
    observed = (actual, *torch.autograd.grad(actual, args, dy))
    reference = (expected, *torch.autograd.grad(expected, args, dy))
    for got, ref in zip(observed, reference, strict=True):
        assert torch.isfinite(got).all()
        error = (got.float() - ref.float()).norm()
        assert error < 0.012 * ref.float().norm() + 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("joint", [False, True])
def test_fused_adaln_training(compiled, joint):
    from morph.model.layers.kernels import training_conditioning

    norm, residual = training_conditioning
    torch.manual_seed(173)
    counts = torch.tensor([0, 1, 7, 32, 41, 77], device="cuda")
    offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).int()
    batch = torch.arange(len(counts), device="cuda").repeat_interleave(counts)

    def rand(n, w):
        return torch.randn(
            n, w, dtype=torch.bfloat16, device="cuda", requires_grad=True
        )

    x = rand(len(batch), 512)
    v = rand(len(batch), 512)
    cond = rand(len(counts), 3072)
    with torch.no_grad():
        x[0].fill_(0.0)

    def run(x, v, cond):
        _, _, gate, shift, scale, _ = cond.chunk(6, 1)
        if joint:
            return norm(x, shift, scale, batch, offsets, 1e-6, v, gate)
        h = residual(x, v, gate, batch, offsets)
        return norm(h, shift, scale, batch, offsets, 1e-6)

    def ref(x, v, cond):
        _, _, gate, shift, scale, _ = cond.chunk(6, 1)
        h = x + gate[batch] * v
        u = torch.nn.functional.layer_norm(h.float(), (512,), eps=1e-6)
        return h, (u * (1 + scale[batch]) + shift[batch]).bfloat16()

    if compiled:
        run = torch.compile(run, fullgraph=True, dynamic=True)
        ref = torch.compile(ref, fullgraph=True, dynamic=True)
    inp = x, v, cond
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = ref(*inp)
        actual = run(*inp)
    direction = tuple(torch.randn_like(t) for t in expected)
    for got, want in zip(
        actual + torch.autograd.grad(actual, inp, direction),
        expected + torch.autograd.grad(expected, inp, direction),
        strict=True,
    ):
        assert torch.isfinite(got).all()
        assert (got.float() - want.float()).norm() < 0.012 * want.float().norm() + 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compiled", [False, True])
def test_fixed_rbf_projection_matches_training(compiled, monkeypatch):
    from morph.model.layers import embedding

    torch.manual_seed(717)
    layer = embedding.RBFEmbedding().cuda()
    d = torch.linspace(0, 5, 1031, device="cuda")
    monkeypatch.setattr(embedding, "fast_training", lambda: True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert layer._can_fuse(d)
        assert not layer._can_fuse(d[:0])
        assert not layer._can_fuse(d.clone().requires_grad_())
        with layer.projection[1].register_forward_hook(lambda *_: None):
            assert not layer._can_fuse(d)
        assert not embedding.RBFEmbedding(trainable=True).cuda()._can_fuse(d)
        assert not embedding.RBFEmbedding(dropout=0.1).cuda()._can_fuse(d)
    kernel = torch.compile(layer, dynamic=True, fullgraph=True) if compiled else layer
    for custom in (False, True):
        if custom:
            with torch.no_grad():
                layer.rbf_encoding.rbf_sigma.uniform_(-0.15, 0.2)
                layer.rbf_encoding.rbf_centers.uniform_(-0.5, 5)
                layer.projection[0].bias.normal_(std=0.1)
                layer.projection[1].weight.uniform_(0.4, 1.6)
                layer.projection[1].bias.normal_(std=0.3)
            d = d[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            monkeypatch.setattr(embedding, "fast_training", lambda: False)
            expected = layer(d)
            monkeypatch.setattr(embedding, "fast_training", lambda: True)
            actual = kernel(d)
        assert actual.dtype == expected.dtype
        g = torch.randn(64, len(d), device="cuda").T

        params = tuple(layer.parameters())
        got_values = (actual, *torch.autograd.grad(actual, params, g))
        expected_values = (expected, *torch.autograd.grad(expected, params, g))
        for got, want in zip(got_values, expected_values, strict=True):
            assert torch.isfinite(got).all()
            assert (
                got.float() - want.float()
            ).norm() < 0.01 * want.float().norm() + 1e-5
