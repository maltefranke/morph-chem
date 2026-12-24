"""Conditioning placement, masking, gradients, and checkpoint compatibility."""

import copy

import hydra
import pytest
import torch
from omegaconf import OmegaConf

from morph.model.backbones import conditional_dit, dit
from morph.model.backbones.conditional_dit import ConditionalDiTBackbone
from morph.performance import packed_cross_enabled
from morph.utils.graph_math import batched_triu_edge_layout

from ._helpers import _complete_edges, _rbf_args


def test_shared_context_preserves_affine_and_input_gradients():
    torch.manual_seed(353)
    blocks = torch.nn.ModuleList(
        conditional_dit.GatedCrossAttention(32, 13, 2).double() for _ in range(2)
    )
    with torch.no_grad():
        for block in blocks:
            block.attn_gate.fill_(0.4)
            block.ffn_gate.fill_(0.3)
            block.norm_kv.weight.normal_()
            block.norm_kv.bias.normal_()
            block.kv_proj.bias.normal_()
    ctx = torch.randn(4, 5, 13, dtype=torch.double, requires_grad=True)
    x = torch.randn(4, 7, 32, dtype=torch.double, requires_grad=True)
    mask = torch.arange(5) < torch.tensor([5, 0, 3, 1])[:, None]
    dy = torch.randn_like(x)
    keys = tuple(blocks.state_dict())

    def run(standardized):
        h = x
        for block in blocks:
            h = block(h, ctx, mask, None, None, standardized=standardized)
        return h, *torch.autograd.grad(h, (ctx, x, *blocks.parameters()), dy)

    shared = torch.nn.functional.layer_norm(ctx, (13,), eps=blocks[0].norm_kv.eps)
    torch.testing.assert_close(run(shared), run(None), atol=1e-11, rtol=1e-10)
    assert tuple(blocks.state_dict()) == keys
    assert conditional_dit._shared_context(blocks, ctx) is None


@pytest.mark.parametrize("preset", ["training", "generation", "tfpo"])
def test_cross_attention_presets(monkeypatch, preset):
    monkeypatch.setenv("MORPH_PERFORMANCE", preset)
    monkeypatch.delenv("MORPH_FORCE_MATH_SDP", raising=False)
    assert packed_cross_enabled()
    monkeypatch.setenv("MORPH_PERFORMANCE", "reference")
    assert not packed_cross_enabled()


def _config(**kwargs):
    return OmegaConf.create(
        dict(
            _target_=("morph.model.backbones.conditional_dit.ConditionalDiTBackbone"),
            _recursive_=False,
            d_input=7,
            d_cond=6,
            ctx_dim=9,
            d_model=32,
            out_node_nf=16,
            out_edge_nf=10,
            num_layers=2,
            nhead=4,
            in_edge_nf=5,
            rbf_embedding_args=_rbf_args(),
            pair_bias_hidden_dim=8,
            ffn_multiple_of=8,
            edge_pair_dim=12,
            num_atom_types=6,
            use_cross_attn=True,
            **kwargs,
        )
    )


def _inputs():
    edges = torch.cat((_complete_edges(3), _complete_edges(2) + 3), dim=1)
    args = (
        torch.randn(5, 7),
        torch.randn(5, 3),
        torch.randn(2, 6),
        (edges[0], edges[1]),
        torch.randn(8, 5),
        torch.tensor([0, 0, 0, 1, 1]),
        3,
    )
    return args, dict(atom_types=torch.tensor([0, 1, 2, 3, 1]))


def _open_native(model):
    # Exercise a trained clean lane, rather than the zero-initialized readout
    # and adaLN gates hiding changes to the adapter's insertion point.
    with torch.no_grad():
        for block in model.dit.blocks:
            block.adaLN_modulation[-1].weight.normal_(std=0.05)
            block.adaLN_modulation[-1].bias.fill_(0.2)
        model.dit.final_layer.linear.weight.normal_(std=0.1)
        model.dit.pos_out.output.weight.normal_(std=0.1)


def _open_adapters(model):
    with torch.no_grad():
        for adapter in model.cross_attn_blocks:
            adapter.attn_gate.fill_(0.3)
            adapter.ffn_gate.fill_(0.2)


@pytest.mark.parametrize("position", ["residual", "post_norm1"])
def test_real_cross_queries_preserve_features_and_gradients(position, monkeypatch):
    torch.manual_seed(92)
    model = hydra.utils.instantiate(_config(cross_attn_position=position)).eval()
    _open_native(model)
    _open_adapters(model)
    args, kwargs = _inputs()
    tokens = torch.randn(2, 3, 9, requires_grad=True)
    bias = torch.randn(2, 3, 3, requires_grad=True)
    mask = torch.tensor([[True, False, True], [False, False, False]])
    rows = []

    def run(flag):
        monkeypatch.setattr(conditional_dit, "packed_cross_enabled", lambda: flag)
        out = model(
            *args,
            **kwargs,
            cond_tokens=tokens,
            cond_token_mask=mask,
            cond_token_attn_bias=bias,
        )
        loss = sum(part.square().sum() for part in out[:3])
        params = [tokens, bias, *model.cross_attn_blocks.parameters()]
        return out, torch.autograd.grad(loss, params)

    with model.cross_attn_blocks[0].ffn.register_forward_pre_hook(
        lambda _, args: rows.append(args[0].numel() // 32)
    ):
        expected = run(False)
        torch.testing.assert_close(run(True), expected, rtol=1e-4, atol=2e-5)
    assert rows == [6, 5]


def test_mixed_context_compilation_and_hook_fallback(monkeypatch):
    torch.manual_seed(18)
    monkeypatch.setattr(conditional_dit, "packed_cross_enabled", lambda: True)
    model = hydra.utils.instantiate(_config()).train()
    _open_native(model)
    _open_adapters(model)
    args, kwargs = _inputs()
    tokens = torch.randn(2, 3, 9, requires_grad=True)
    bias = torch.randn(2, 3, 3, requires_grad=True)
    mask = torch.tensor([[False, False, False], [True, False, True]])
    active = (torch.tensor([1]), torch.tensor([3, 4]))

    def run(net, rows=None):
        out = net(
            *args,
            **kwargs,
            cond_tokens=tokens,
            cond_token_mask=mask,
            cond_token_attn_bias=bias,
            context_rows=rows,
        )
        loss = sum(part.square().sum() for part in out[:3])
        return out, torch.autograd.grad(loss, (tokens, bias))

    expected = run(model)
    compiled = torch.compile(model, backend="eager", dynamic=True)
    torch.testing.assert_close(run(compiled, active), expected, rtol=1e-4, atol=2e-5)
    sizes = []
    with model.cross_attn_blocks[0].kv_proj.register_forward_pre_hook(
        lambda _, args: sizes.append(len(args[0]))
    ):
        torch.testing.assert_close(run(model, active), expected)
    assert sizes == [2]
    # A caller may reuse a training batch at evaluation time.
    model.eval()
    torch.testing.assert_close(run(model, active), run(model), rtol=0, atol=0)


@pytest.mark.parametrize("position", ["residual", "post_norm1"])
@pytest.mark.parametrize("dense_index", [False, True])
def test_zero_gates_preserve_pretrained_predictions(position, dense_index, monkeypatch):
    monkeypatch.setattr(dit, "dense_index_enabled", lambda: dense_index)
    torch.manual_seed(73)
    model = hydra.utils.instantiate(_config(cross_attn_position=position)).eval()
    _open_native(model)
    args, kwargs = _inputs()
    baseline = model.dit(*args, **kwargs)
    # Strictly loading a plain pretrained backbone leaves no new clean-lane keys.
    model.load_dit_state_dict(copy.deepcopy(model.dit.state_dict()), strict=True)
    with_context = model(
        *args,
        **kwargs,
        cond_tokens=torch.randn(2, 3, 9),
        cond_token_mask=torch.tensor([[True, True, False], [False] * 3]),
    )
    torch.testing.assert_close(with_context, baseline, rtol=0, atol=0)


@pytest.mark.parametrize("position", ["residual", "post_norm1"])
@pytest.mark.parametrize("dense_index", [False, True])
@pytest.mark.parametrize("bias_heads", [None, 1, 4])
def test_open_adapters_preserve_empty_rows_and_ignore_padding(
    position, dense_index, bias_heads, monkeypatch
):
    monkeypatch.setattr(dit, "dense_index_enabled", lambda: dense_index)
    torch.manual_seed(74)
    model = hydra.utils.instantiate(_config(cross_attn_position=position)).eval()
    _open_native(model)
    _open_adapters(model)
    args, kwargs = _inputs()
    baseline = model(*args, **kwargs)
    tokens = torch.randn(2, 3, 9)
    mask = torch.tensor([[True, True, False], [False] * 3])
    bias = None
    if bias_heads is not None:
        bias = torch.randn(2, bias_heads, 3, 3)
        if bias_heads == 1:
            bias = bias[:, 0]
    conditioned = model(
        *args,
        **kwargs,
        cond_tokens=tokens,
        cond_token_mask=mask,
        cond_token_attn_bias=bias,
    )
    assert not torch.allclose(conditioned[0][:3], baseline[0][:3])
    torch.testing.assert_close(conditioned[0][3:], baseline[0][3:], rtol=0, atol=0)
    torch.testing.assert_close(conditioned[1][3:], baseline[1][3:], rtol=0, atol=0)
    triu, _ = batched_triu_edge_layout(args[3], args[5], torch.tensor([3, 2]))
    empty_edges = args[5][args[3][0][triu]] == 1
    torch.testing.assert_close(
        conditioned[2][empty_edges], baseline[2][empty_edges], rtol=0, atol=0
    )
    padded = tokens.clone()
    padded[~mask] = 1000 * torch.randn_like(padded[~mask])
    # Keep the placeholder token for an empty row finite; its result is masked.
    torch.testing.assert_close(
        model(
            *args,
            **kwargs,
            cond_tokens=padded,
            cond_token_mask=mask,
            cond_token_attn_bias=bias,
        ),
        conditioned,
        rtol=0,
        atol=0,
    )
    for empty_tokens, empty_mask in (
        (tokens[:, :0], mask[:, :0]),
        (tokens, torch.zeros_like(mask)),
    ):
        torch.testing.assert_close(
            model(
                *args, **kwargs, cond_tokens=empty_tokens, cond_token_mask=empty_mask
            ),
            baseline,
            rtol=0,
            atol=0,
        )


def test_post_norm1_changes_attention_input_and_keeps_raw_skip():
    torch.manual_seed(75)
    model = hydra.utils.instantiate(_config(cross_attn_position="post_norm1")).eval()
    _open_adapters(model)
    args, kwargs = _inputs()
    # Native attention and FFN gates stay zero, so even open adapters must leave
    # the raw residual untouched. Attention inputs must still change.
    qkv_inputs, adapter_inputs, block_skips, norm_calls = [], [], [], []
    handles = []
    for block, adapter in zip(model.dit.blocks, model.cross_attn_blocks, strict=True):
        handles.extend(
            [
                block.qkv.register_forward_pre_hook(
                    lambda _module, inputs: qkv_inputs.append(
                        inputs[0].detach().clone()
                    )
                ),
                block.norm1.register_forward_hook(
                    lambda _module, _inputs, _output: norm_calls.append(True)
                ),
                adapter.register_forward_pre_hook(
                    lambda _module, inputs: adapter_inputs.append(
                        inputs[0].detach().clone()
                    )
                ),
                block.register_forward_hook(
                    lambda _module, inputs, output: block_skips.append(
                        (inputs[0].detach().clone(), output.detach().clone())
                    )
                ),
            ]
        )
    try:
        baseline = model(*args, **kwargs)
        baseline_qkv = qkv_inputs[:]
        qkv_inputs.clear()
        norm_calls.clear()
        conditioned = model(*args, **kwargs, cond_tokens=torch.randn(2, 3, 9))
    finally:
        for handle in handles:
            handle.remove()
    torch.testing.assert_close(conditioned, baseline, rtol=0, atol=0)
    assert len(norm_calls) == model.num_layers
    for raw, updated in block_skips:
        torch.testing.assert_close(updated, raw, rtol=0, atol=0)
    for original, conditioned_input in zip(baseline_qkv, qkv_inputs, strict=True):
        assert not torch.allclose(conditioned_input, original)
    for normalized in adapter_inputs:
        valid = normalized[torch.tensor([[True] * 3, [True, True, False]])]
        torch.testing.assert_close(valid.mean(-1), torch.zeros(5), atol=1e-6, rtol=0)
        torch.testing.assert_close(
            valid.square().mean(-1), torch.ones(5), atol=1e-4, rtol=0
        )


def test_post_norm1_trains_gates_and_context_with_a_frozen_generator():
    torch.manual_seed(76)
    model = hydra.utils.instantiate(_config(cross_attn_position="post_norm1"))
    _open_native(model)
    model.dit.requires_grad_(False)
    args, kwargs = _inputs()
    tokens = torch.randn(2, 3, 9, requires_grad=True)
    mask = torch.tensor([[True, True, False], [False] * 3])
    optimizer = torch.optim.AdamW(model.cross_attn_blocks.parameters(), lr=1e-3)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        tokens.grad = None
        outputs = model(*args, **kwargs, cond_tokens=tokens, cond_token_mask=mask)
        sum(output.square().mean() for output in outputs[:3]).backward()
        for adapter in model.cross_attn_blocks:
            assert torch.isfinite(adapter.attn_gate.grad).all()
            assert adapter.attn_gate.grad.abs().sum() > 0
            if step:
                for projection in (adapter.q_proj, adapter.kv_proj, adapter.out_proj):
                    assert torch.isfinite(projection.weight.grad).all()
                    assert projection.weight.grad.abs().sum() > 0
        assert all(parameter.grad is None for parameter in model.dit.parameters())
        assert torch.isfinite(tokens.grad).all()
        assert tokens.grad[~mask].abs().sum() == 0
        if step:
            assert tokens.grad[mask].abs().sum() > 0
        optimizer.step()


@pytest.mark.parametrize("position", [None, "residual", "post_norm1"])
def test_checkpoint_config_and_strict_loading_preserve_placement(position, tmp_path):
    torch.manual_seed(77)
    config = _config(**({} if position is None else {"cross_attn_position": position}))
    model = hydra.utils.instantiate(config).eval()
    _open_native(model)
    _open_adapters(model)
    args, kwargs = _inputs()
    kwargs["cond_tokens"] = torch.randn(2, 3, 9)
    expected = model(*args, **kwargs)
    checkpoint = tmp_path / "conditional.pt"
    torch.save(
        dict(config=OmegaConf.to_container(config), state_dict=model.state_dict()),
        checkpoint,
    )
    saved = torch.load(checkpoint, weights_only=True)
    restored = hydra.utils.instantiate(OmegaConf.create(saved["config"])).eval()
    restored.load_state_dict(saved["state_dict"], strict=True)
    assert restored.cross_attn_position == (position or "residual")
    torch.testing.assert_close(restored(*args, **kwargs), expected, rtol=0, atol=0)
    # The new placement adds no parameters, buffers, or random initialization.
    torch.manual_seed(78)
    legacy = hydra.utils.instantiate(_config())
    rng = torch.random.get_rng_state()
    torch.manual_seed(78)
    candidate = hydra.utils.instantiate(config)
    assert torch.equal(torch.random.get_rng_state(), rng)
    torch.testing.assert_close(
        candidate.state_dict(), legacy.state_dict(), rtol=0, atol=0
    )


def test_invalid_cross_attention_position_is_rejected():
    with pytest.raises(ValueError, match="cross_attn_position"):
        ConditionalDiTBackbone(7, 6, cross_attn_position="unknown")


def test_post_norm1_compilation_preserves_outputs_gradients_and_checkpoint_keys():
    torch.manual_seed(79)
    model = hydra.utils.instantiate(_config(cross_attn_position="post_norm1"))
    _open_native(model)
    _open_adapters(model)
    model.dit.requires_grad_(False)
    candidate = copy.deepcopy(model)
    keys = set(candidate.state_dict())
    candidate.compile(backend="eager", dynamic=True)
    args, kwargs = _inputs()
    tokens = torch.randn(2, 3, 9, requires_grad=True)
    compiled_tokens = tokens.detach().clone().requires_grad_()
    expected = model(*args, **kwargs, cond_tokens=tokens)
    actual = candidate(*args, **kwargs, cond_tokens=compiled_tokens)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradients = []
    for network, outputs, context in (
        (model, expected, tokens),
        (candidate, actual, compiled_tokens),
    ):
        gradients.append(
            torch.autograd.grad(
                sum(output.square().mean() for output in outputs[:3]),
                (context, network.cross_attn_blocks[0].kv_proj.weight),
            )
        )
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
    assert set(candidate.state_dict()) == keys


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "dtype,cached",
    [(torch.float32, False), (torch.float32, True), (torch.bfloat16, False)],
)
def test_geometric_cross_attention_matches_shared_bias(dtype, cached):
    from morph.model.layers.packed_attention import (  # noqa: PLC0415
        geometric_cross_attention,
        packed_cross_attention,
    )

    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    torch.manual_seed(924)
    queries, keys = [1, 33, 16, 65, 9, 31], [256, 5, 2, 9, 510, 63]

    def offsets(lengths):
        return torch.tensor([0, *lengths], device="cuda").cumsum(0).int()

    q = torch.randn(sum(queries), 512, device="cuda", dtype=dtype, requires_grad=True)
    kv = torch.randn(sum(keys), 1024, device="cuda", dtype=dtype, requires_grad=True)
    x = torch.randn(sum(queries), 3, device="cuda")
    y = torch.randn(sum(keys), 3, device="cuda")
    gamma = torch.tensor(0.21, device="cuda", requires_grad=True)
    padded = torch.nn.utils.rnn.pad_sequence(kv.split(keys), batch_first=True)
    d2 = torch.cat(
        [
            torch.nn.functional.pad(
                (u[:, None] - v[None, :]).square().sum(2),
                (0, max(keys) - len(v)),
                value=-1.0,
            )
            for u, v in zip(x.split(queries), y.split(keys), strict=True)
        ]
    )
    bias = (-gamma * d2).masked_fill(d2 < 0, -torch.inf)
    ref = packed_cross_attention(
        q, padded, bias.to(dtype), offsets(queries), max(queries)
    )
    if cached:
        x, y = d2, None
    actual = geometric_cross_attention(
        q, kv, offsets(queries), offsets(keys), x, y, gamma, max(queries), max(keys)
    )
    dy = torch.randn_like(actual)
    expected = torch.autograd.grad(ref, (q, kv, gamma), dy)
    gradients = torch.autograd.grad(actual, (q, kv, gamma), dy)
    # The dense reference sums its BF16 bias gradients before reducing
    # against distances. The fused kernel reduces each head in FP32.
    tol = 0.015 if dtype == torch.bfloat16 else 2e-5
    for a, b in zip((actual, *gradients), (ref, *expected), strict=True):
        error = (a.float() - b.float()).norm()
        assert error <= tol * b.float().norm().clamp_min(1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_geometric_cross_attention_reuses_compiled_graph_across_lengths():
    from morph.model.layers.packed_attention import (  # noqa: PLC0415
        geometric_cross_attention,
    )

    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    torch.manual_seed(168)

    def apply(q, kv, offsets, key_offsets, x, y, gamma):
        return geometric_cross_attention(
            q, kv, offsets, key_offsets, x, y, gamma, 64, 128
        )

    compiled = torch.compile(apply, dynamic=True, fullgraph=True)
    for n, k in [(37, 105), (43, 121)]:
        q = torch.randn(n, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        kv = torch.randn(
            k, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        x = torch.randn(n, 3, device="cuda")
        y = torch.randn(k, 3, device="cuda")
        gamma = torch.tensor(0.21, device="cuda", requires_grad=True)
        offsets = torch.tensor([0, 12, n], device="cuda", dtype=torch.int32)
        key_offsets = torch.tensor([0, 17, k], device="cuda", dtype=torch.int32)
        for value in (q, kv, x, y):
            torch._dynamo.mark_dynamic(value, 0)
        args = q, kv, offsets, key_offsets, x, y, gamma
        # A guarded row count must fail the test instead of compiling a second graph.
        with torch._dynamo.config.patch(error_on_recompile=True):
            actual = compiled(*args)
        ref = apply(*args)
        dy = torch.randn_like(ref)
        grads = torch.autograd.grad(actual, (q, kv, gamma), dy)
        expected = torch.autograd.grad(ref, (q, kv, gamma), dy)
        torch.testing.assert_close(actual, ref)
        for got, want in zip(grads, expected, strict=True):
            assert (
                got.float() - want.float()
            ).norm() <= 0.001 * want.float().norm().clamp_min(1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("biased", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_packed_cross_attention_matches_sdpa(compiled, biased, bf16, monkeypatch):
    from morph.model.layers.packed_attention import (  # noqa: PLC0415
        packed_cross_attention,
    )

    if bf16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    torch.manual_seed(1337)
    monkeypatch.setattr(conditional_dit, "packed_cross_enabled", lambda: True)
    monkeypatch.setattr(conditional_dit, "_PACKED_CROSS", packed_cross_attention)
    adapter = conditional_dit.GatedCrossAttention(96, 19, 3).cuda()
    with torch.no_grad():
        adapter.attn_gate.fill_(0.8)
        adapter.ffn_gate.fill_(0.3)

    def fast(x, ctx, mask, bias, queries, slots, offsets):
        safe, present = conditional_dit._safe_context_mask(mask)
        packed = conditional_dit._packed_bias(ctx, safe, bias, slots, queries.shape[1])
        assert packed is not None
        return adapter(
            x,
            ctx,
            safe,
            bias,
            queries,
            has_context=present,
            packed_slots=slots,
            packed_bias=packed,
            query_offsets=offsets,
        )

    if compiled:
        fast = torch.compile(fast, fullgraph=True, dynamic=True)
    for lengths, keys in [([0, 1, 32, 65], 129), ([1, 4, 31, 64], 64)]:
        counts = torch.tensor(lengths, device="cuda")
        offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).int()
        queries = torch.arange(max(lengths), device="cuda")[None, :] < counts[:, None]
        slots = torch.nonzero(queries.flatten()).flatten()
        ctx = torch.randn(4, keys, 19, device="cuda", requires_grad=True)
        x = torch.randn(sum(lengths), 96, device="cuda", requires_grad=True)
        mask = torch.rand(4, keys, device="cuda") > 0.2
        mask[1].zero_()
        if keys > 64:
            mask[2, :64] = False
        bias = None
        if biased:
            bias = torch.randn(4, keys, max(lengths), device="cuda")
            # All logits in a query are masked, or the first valid key
            # occurs only after the first tile with a large negative bias.
            bias[2] -= 200.0
            bias[3, :, 0] = -torch.inf
            bias.requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            ref = adapter(x, ctx, mask, bias, queries, packed_slots=slots)
            actual = fast(x, ctx, mask, bias, queries, slots, offsets)
        if bf16:
            assert (actual - ref).norm() < 0.012 * ref.norm()
        else:
            torch.testing.assert_close(actual, ref, rtol=5e-5, atol=8e-6)
        torch.testing.assert_close(
            actual[slots // max(lengths) == 1],
            x[slots // max(lengths) == 1],
            rtol=0,
            atol=0,
        )
        params = [x, ctx, *adapter.parameters()]
        if biased:
            params.append(bias)
        dy = torch.randn(96, sum(lengths), device="cuda").T
        for got, want in zip(
            torch.autograd.grad(actual, params, dy),
            torch.autograd.grad(ref, params, dy),
            strict=True,
        ):
            assert torch.isfinite(got).all()
            error = (got - want).norm()
            assert error < (0.02 if bf16 else 5e-5) * want.norm() + (
                1e-2 if bf16 else 3e-5
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("position", ["residual", "post_norm1"])
def test_packed_cross_dispatch_and_fallback(position, monkeypatch):
    from morph.model.layers.packed_attention import (  # noqa: PLC0415
        packed_cross_attention,
    )

    cfg = _config(cross_attn_position=position)
    cfg.d_model = 128
    model = hydra.utils.instantiate(cfg).cuda().eval()
    _open_native(model)
    _open_adapters(model)
    args, kwargs = _inputs()
    args = tuple(
        tuple(v.cuda() for v in a)
        if isinstance(a, tuple)
        else a.cuda()
        if torch.is_tensor(a)
        else a
        for a in args
    )
    kwargs["atom_types"] = kwargs["atom_types"].cuda()
    tokens = torch.randn(2, 7, 9, device="cuda")
    mask = torch.tensor([[True] * 6 + [False], [False] * 7], device="cuda")
    bias = torch.randn(2, 7, 3, device="cuda")
    seen = []

    def observed(q, kv, shared, offsets, n):
        seen.append(shared)
        return packed_cross_attention(q, kv, shared, offsets, n)

    def run(b=bias):
        return model(
            *args,
            **kwargs,
            cond_tokens=tokens,
            cond_token_mask=mask,
            cond_token_attn_bias=b,
        )

    monkeypatch.setattr(conditional_dit, "packed_cross_enabled", lambda: True)
    monkeypatch.setattr(conditional_dit, "_PACKED_CROSS", None)
    expected = run()
    monkeypatch.setattr(conditional_dit, "_PACKED_CROSS", observed)
    torch.testing.assert_close(run(), expected, atol=2e-5, rtol=3e-5)
    assert len(seen) == 2
    assert seen[0] is seen[1]
    seen.clear()
    run(bias[:, None].expand(-1, 4, -1, -1))
    assert not seen
    with model.cross_attn_blocks[0].register_forward_pre_hook(
        lambda m, args: seen.append(args[0].shape)
    ):
        run()
    assert len(seen) == 2
    assert seen[0] == (2, 3, 128)
