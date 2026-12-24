# Optional CUDA/compiler imports stay behind test skip gates.
# ruff: noqa: PLC0415

import copy
import os

import pytest
import torch
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch

from morph.model.layers import attention
from morph.model.layers.attention import (
    PairBias,
    fix_efficient_attention_bias_metadata,
    packed_self_attention,
    pad_dense,
    unpad_dense,
    unpad_dense_unique,
)
from morph.model.layers.embedding import RBFEmbedding


def _complete_ragged_edges(
    sequence_lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    edge_chunks = []
    start = 0
    for length in sequence_lengths.tolist():
        local = torch.arange(length)
        rows, cols = torch.where(local[:, None] != local[None, :])
        edge_chunks.append(torch.stack((rows + start, cols + start)))
        start += length
    edge_index = torch.cat(edge_chunks, dim=1)
    return edge_index[0], edge_index[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_triangle_expansion_matches_ragged_scatter(dtype):
    from morph.model.layers.packed_attention import expand_triangle

    for n in (1, 32, 52, 67, 128):
        counts = torch.tensor([0, 1, 1, n // 2, n], device="cuda")
        diagonal = torch.randn(1, 16, device="cuda", dtype=dtype)
        dense = diagonal.new_full((len(counts), 16, n, n), -torch.inf)
        blocks = []
        for g, size in enumerate(counts.tolist()):
            i, j = torch.triu_indices(size, size, offset=1, device="cuda")
            block = torch.randn(i.numel(), 16, device="cuda", dtype=dtype)
            blocks.append(block)
            dense[g, :, i, j] = dense[g, :, j, i] = block.T
            idx = torch.arange(size, device="cuda")
            dense[g, :, idx, idx] = diagonal.T
        actual = expand_triangle(torch.cat(blocks), diagonal, counts, n)
        torch.testing.assert_close(actual, dense, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
@pytest.mark.parametrize("compiled", [False, True])
def test_generation_pair_geometry_matches_ragged_bias(monkeypatch, compiled):
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    torch.manual_seed(313)
    layer = PairBias(RBFEmbedding(), 64, 32, 16, 32, num_atom_types=10).cuda().eval()
    layer.rbf_embedding.projection[0].bias.normal_(std=0.1)
    layer.atom_pair_embedding.weight.normal_()
    probe = torch.ones(7, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert layer._can_fuse_geometry(probe)
        assert not layer._can_fuse_geometry(probe[:0])
        for bypassed in (
            layer.act,
            layer.down_proj,
            layer.rbf_embedding,
            layer.rbf_embedding.projection[1],
        ):
            with bypassed.register_forward_hook(lambda *_: None):
                assert not layer._can_fuse_geometry(probe)
        monkeypatch.setattr(attention, "fast_generation", lambda: True)
        run = torch.compile(layer, dynamic=True, fullgraph=True) if compiled else layer
        for sizes in ([8, 9], [8, 9, 2], [1, 7, 12, 32]):
            n = max(sizes)
            counts = torch.tensor(sizes, device="cuda")
            rows, cols = (e.cuda() for e in _complete_ragged_edges(counts))
            upper = torch.where(rows < cols)[0]
            batch = torch.arange(len(sizes), device="cuda").repeat_interleave(counts)
            x = torch.randn(len(batch), 3, device="cuda")
            edges = torch.randn(len(upper), 32, device="cuda", dtype=torch.bfloat16)
            atoms = torch.randint(10, (len(batch),), device="cuda")
            args = (x, (rows, cols), edges, batch, len(sizes), n, atoms, counts)
            kwargs = dict(
                triu_edge_positions=upper, compact_embedding=True, projected_edges=True
            )
            bias, mask, dist = run(*args, canonical_triangle=True, **kwargs)
            expected, expected_mask, expected_dist = layer(
                *args, canonical_triangle=False, **kwargs
            )
            assert torch.equal(mask, expected_mask)
            assert torch.equal(bias.isneginf(), expected.isneginf())
            valid = expected.isfinite()
            for actual, ref in ((bias[valid], expected[valid]), (dist, expected_dist)):
                assert actual.dtype == ref.dtype
                assert (
                    actual.float() - ref.float()
                ).norm() < 0.012 * ref.float().norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_generation_geometry_rounds_matmul_before_bias():
    from morph.model.layers.embedding import _project_geometry

    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")
    # All radial terms at radius zero equal one. Each dot is halfway
    # between adjacent BF16 values, so it rounds to one before the biases.
    d = torch.zeros(64, device="cuda")
    c = d.new_zeros(128)
    w = d.new_zeros((64, 128), dtype=torch.bfloat16)
    w[:, 0], w[:, 1] = 1, 1 / 256
    b = torch.linspace(-0.01, 0.01, 64, device="cuda")
    gamma, beta = d.new_ones(64), d.new_zeros(64)
    edges = d.new_zeros((64, 32))
    features, bias = _project_geometry(
        d,
        c,
        c + 1,
        w,
        b,
        gamma,
        beta,
        edges,
        w.new_zeros((32, 64)),
        b[:32],
        w.new_ones((16, 32)),
        1e-5,
    )
    expected = F.gelu(F.layer_norm(1 + b, (64,)))
    torch.testing.assert_close(
        features, expected.expand_as(features), rtol=1e-4, atol=1e-5
    )
    assert bias.shape == (65, 16)
    torch.testing.assert_close(bias, bias[-1:].expand_as(bias), rtol=0, atol=0)


def _pair_bias() -> PairBias:
    return PairBias(
        rbf_embedding=RBFEmbedding(
            num_rbf=8,
            rbf_dmax=4.0,
            out_dim=8,
            dropout=0.0,
            trainable=False,
        ),
        rbf_out_dim=8,
        edge_nf=5,
        num_heads=4,
        hidden_dim=8,
        num_atom_types=6,
    )


def _dense_pair_bias_reference(
    module: PairBias,
    x: torch.Tensor,
    edge_index: tuple[torch.Tensor, torch.Tensor],
    e_embed: torch.Tensor,
    batch: torch.Tensor,
    batch_size: int,
    max_seqlen: int,
    atom_types: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Previous padded implementation, retained only as a test oracle."""
    x_dense, atom_mask = to_dense_batch(
        x, batch, batch_size=batch_size, max_num_nodes=max_seqlen
    )
    distances = (x_dense.unsqueeze(2) - x_dense.unsqueeze(1)).norm(dim=-1)
    rbf = module.rbf_embedding(distances.reshape(-1)).reshape(*distances.shape, -1)
    hidden = module.dist_to_hidden(rbf)

    rows, cols = edge_index
    lengths = torch.bincount(batch, minlength=batch_size)
    starts = lengths.cumsum(0) - lengths
    edge_graph = batch[rows]
    local_rows = rows - starts[edge_graph]
    local_cols = cols - starts[edge_graph]
    edge_hidden = module._edge_hidden(e_embed, rows, cols, atom_types).to(hidden.dtype)
    hidden[edge_graph, local_rows, local_cols] = (
        hidden[edge_graph, local_rows, local_cols] + edge_hidden
    )

    bias = module.down_proj(module.act(hidden)).permute(0, 3, 1, 2).contiguous()
    padding = ~(atom_mask.unsqueeze(2) & atom_mask.unsqueeze(1))
    bias.masked_fill_(padding.unsqueeze(1), float("-inf"))
    return bias, atom_mask


def _select_real_pairs(
    dense_bias: torch.Tensor, sequence_lengths: torch.Tensor
) -> torch.Tensor:
    return torch.cat(
        [
            dense_bias[index, :, :length, :length]
            .permute(1, 2, 0)
            .reshape(-1, dense_bias.shape[1])
            for index, length in enumerate(sequence_lengths.tolist())
        ]
    )


def test_packed_pair_bias_matches_dense_outputs_and_all_gradients():
    torch.manual_seed(0)
    lengths = torch.tensor([2, 4, 1])
    batch = torch.arange(lengths.numel()).repeat_interleave(lengths)
    edge_index = _complete_ragged_edges(lengths)
    atom_types = torch.tensor([0, 1, 2, 3, 4, 5, 1])

    dense_module = _pair_bias()
    packed_module = copy.deepcopy(dense_module)
    x_dense = torch.randn(lengths.sum(), 3, requires_grad=True)
    e_dense = torch.randn(edge_index[0].numel(), 5, requires_grad=True)
    x_packed = x_dense.detach().clone().requires_grad_()
    e_packed = e_dense.detach().clone().requires_grad_()
    rbf_input_sizes = []
    packed_module.rbf_embedding.register_forward_pre_hook(
        lambda _module, args: rbf_input_sizes.append(args[0].numel())
    )

    dense, dense_mask = _dense_pair_bias_reference(
        dense_module,
        x_dense,
        edge_index,
        e_dense,
        batch,
        batch_size=lengths.numel(),
        max_seqlen=int(lengths.max()),
        atom_types=atom_types,
    )
    packed, packed_mask, edge_distance_embed = packed_module(
        x_packed,
        edge_index,
        e_packed,
        batch,
        batch_size=lengths.numel(),
        max_seqlen=int(lengths.max()),
        atom_types=atom_types,
    )
    torch.testing.assert_close(packed, dense, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(packed_mask, dense_mask)
    assert rbf_input_sizes == [edge_index[0].numel() + 1]
    assert rbf_input_sizes[0] < lengths.numel() * int(lengths.max()) ** 2
    rows, cols = edge_index
    expected_edge_embed = packed_module.rbf_embedding(
        (x_packed[rows] - x_packed[cols]).norm(dim=-1)
    )
    torch.testing.assert_close(edge_distance_embed, expected_edge_embed)

    dense_real = _select_real_pairs(dense, lengths)
    packed_real = _select_real_pairs(packed, lengths)
    output_gradient = torch.randn_like(packed_real)
    (dense_real * output_gradient).sum().backward()
    (packed_real * output_gradient).sum().backward()
    torch.testing.assert_close(x_packed.grad, x_dense.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(e_packed.grad, e_dense.grad, rtol=1e-4, atol=1e-5)
    for (dense_name, dense_parameter), (packed_name, packed_parameter) in zip(
        dense_module.named_parameters(), packed_module.named_parameters(), strict=True
    ):
        assert dense_name == packed_name
        assert dense_parameter.grad is not None, dense_name
        assert packed_parameter.grad is not None, packed_name
        torch.testing.assert_close(
            packed_parameter.grad,
            dense_parameter.grad,
            rtol=1e-4,
            atol=1e-5,
            msg=lambda message, name=dense_name: f"{name}: {message}",
        )


def test_packed_self_attention_sdpa_matches_dense_reference():
    torch.manual_seed(1)
    lengths = torch.tensor([2, 4, 1])
    batch = torch.arange(lengths.numel()).repeat_interleave(lengths)
    cu_seqlens = F.pad(lengths.cumsum(0), (1, 0)).int()
    max_seqlen = int(lengths.max())
    qkv = torch.randn(int(lengths.sum()), 3, 4, 8, requires_grad=True)
    qkv_reference = qkv.detach().clone().requires_grad_()
    qkv_dense, atom_mask = to_dense_batch(
        qkv_reference, batch, max_num_nodes=max_seqlen
    )
    pair_bias = torch.randn(lengths.numel(), 4, max_seqlen, max_seqlen)
    pair_mask = atom_mask.unsqueeze(2) & atom_mask.unsqueeze(1)
    pair_bias = pair_bias.masked_fill(~pair_mask.unsqueeze(1), float("-inf"))

    actual = packed_self_attention(
        qkv,
        cu_seqlens,
        max_seqlen,
        batch,
        pair_bias=pair_bias,
        atom_mask=atom_mask,
    )
    query, key, value = qkv_dense.unbind(dim=2)
    expected_dense = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=pair_bias,
    ).transpose(1, 2)
    expected = expected_dense[atom_mask]
    torch.testing.assert_close(actual, expected)

    gradient = torch.randn_like(actual)
    (actual * gradient).sum().backward()
    (expected * gradient).sum().backward()
    torch.testing.assert_close(qkv.grad, qkv_reference.grad)


def test_flash_attention_dispatches_only_for_unbiased_attention(monkeypatch):
    calls = []

    def fake_flash(qkv, cu_seqlens, max_seqlen, dropout_p, causal):
        calls.append((cu_seqlens, max_seqlen, dropout_p, causal))
        return qkv[:, 2]

    monkeypatch.setattr(attention, "flash_attention_supported", lambda _: True)
    monkeypatch.setattr(attention, "flash_attn_varlen_qkvpacked_func", fake_flash)
    monkeypatch.setattr(attention, "flash_enabled", lambda: True)
    qkv = torch.randn(3, 3, 2, 8)
    lengths = torch.tensor([3])
    batch = torch.zeros(3, dtype=torch.long)
    cu_seqlens = F.pad(lengths.cumsum(0), (1, 0)).int()

    output = packed_self_attention(qkv, cu_seqlens, 3, batch)
    torch.testing.assert_close(output, qkv[:, 2])
    assert len(calls) == 1

    packed_self_attention(
        qkv,
        cu_seqlens,
        3,
        batch,
        pair_bias=torch.zeros(1, 2, 3, 3),
        atom_mask=torch.ones(1, 3, dtype=torch.bool),
    )
    assert len(calls) == 1


def test_flash_attention_is_guarded_on_cpu():
    assert not attention.flash_attention_supported(torch.zeros(1))


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not attention._HAS_FLASH_ATTN
    or torch.cuda.get_device_capability()[0] < 8,
    reason="requires an Ampere+ GPU and the optional flash-attn dependency",
)
def test_flash_attention_matches_sdpa_forward_and_backward(monkeypatch):
    torch.manual_seed(2)
    monkeypatch.setattr(attention, "flash_enabled", lambda: True)
    device = torch.device("cuda")
    lengths = torch.tensor([3, 5, 2], device=device)
    batch = torch.arange(lengths.numel(), device=device).repeat_interleave(lengths)
    cu_seqlens = F.pad(lengths.cumsum(0), (1, 0)).int()
    max_seqlen = int(lengths.max())
    qkv = torch.randn(
        int(lengths.sum()),
        3,
        4,
        32,
        device=device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    qkv_reference = qkv.detach().clone().requires_grad_()

    actual = packed_self_attention(qkv, cu_seqlens, max_seqlen, batch)
    qkv_dense, atom_mask = to_dense_batch(
        qkv_reference, batch, max_num_nodes=max_seqlen
    )
    query, key, value = qkv_dense.unbind(dim=2)
    expected = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=atom_mask[:, None, None, :],
    ).transpose(1, 2)[atom_mask]
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    gradient = torch.randn_like(actual)
    (actual * gradient).sum().backward()
    (expected * gradient).sum().backward()
    torch.testing.assert_close(qkv.grad, qkv_reference.grad, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("compile_model", [False, True])
def test_unique_mapping_outputs_and_gradients(device, compile_model):
    if device == "cuda" and not torch.cuda.is_available():
        assert not os.environ.get("MORPH_REQUIRE_CUDA_TESTS"), (
            "Allocated GPU is unavailable"
        )
        pytest.skip("CUDA required")
    if device == "cpu" and compile_model:
        pytest.skip("Compilation exercised on the training GPU")

    def candidate(x, slots, length):
        padded = pad_dense(x, slots, 3, length)
        # Transpose creates non-contiguous dense features, as attention does.
        return unpad_dense_unique(padded.transpose(2, 3), slots)

    if compile_model:
        candidate = torch.compile(candidate, dynamic=True)
    for length in (3, 5, 4):
        slots = torch.tensor([0, 1, length, 2 * length + 1], device=device)
        x = torch.randn(4, 2, 3, device=device, requires_grad=True)
        expected = unpad_dense(pad_dense(x, slots, 3, length).transpose(2, 3), slots)
        actual = candidate(x, slots, length)
        probe = torch.randn_like(expected)
        (expected_grad,) = torch.autograd.grad((expected * probe).sum(), (x,))
        (actual_grad,) = torch.autograd.grad((actual * probe).sum(), (x,))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)
        # Exercise unpadding's backward independently, including padding zeros.
        dense = torch.randn(3, length, 2, 3, device=device, requires_grad=True)
        output = unpad_dense_unique(dense, slots)
        (grad,) = torch.autograd.grad(output.sum(), (dense,))
        reference = torch.zeros_like(dense).reshape(-1, 2, 3)
        reference[slots] = 1
        torch.testing.assert_close(grad, reference.reshape_as(dense), atol=0, rtol=0)


@pytest.mark.parametrize("lengths", [(31, 32, 33, 48, 16), (32, 34, 48, 33, 64, 65)])
def test_compiled_bias_gradients_across_alignment_boundaries(lengths):
    if not torch.cuda.is_available():
        assert not os.environ.get("MORPH_REQUIRE_CUDA_TESTS"), (
            "Allocated GPU is unavailable"
        )
        pytest.skip("CUDA attention backward required")
    fix_efficient_attention_bias_metadata()

    def attention(q, k, v, bias):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)

    torch._dynamo.reset()
    compiled = torch.compile(attention, dynamic=True)
    torch.manual_seed(23)
    for length in lengths:
        inputs = [
            torch.randn(
                2,
                2,
                length,
                32,
                device="cuda",
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            for _ in range(3)
        ]
        inputs.append(
            torch.randn(
                2,
                2,
                length,
                length,
                device="cuda",
                dtype=torch.bfloat16,
                requires_grad=True,
            )
        )
        expected = attention(*inputs)
        expected_grads = torch.autograd.grad(expected.float().square().sum(), inputs)
        actual = compiled(*inputs)
        actual_grads = torch.autograd.grad(actual.float().square().sum(), inputs)
        torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.005)
        for actual_grad, expected_grad in zip(
            actual_grads, expected_grads, strict=True
        ):
            assert torch.isfinite(actual_grad).all()
            error = (actual_grad.float() - expected_grad.float()).norm()
            assert error / expected_grad.float().norm().clamp_min(1e-8) < 0.03


@pytest.mark.parametrize("graphs", [2, 1])
def test_compiled_dit_bias_shape_from_aligned_first_batch(graphs):
    if not torch.cuda.is_available():
        assert not os.environ.get("MORPH_REQUIRE_CUDA_TESTS"), (
            "Allocated GPU is unavailable"
        )
        pytest.skip("CUDA required")
    from omegaconf import OmegaConf

    from morph.model.backbones.dit import DiTBackbone

    fix_efficient_attention_bias_metadata()
    torch._dynamo.reset()
    torch.manual_seed(123)
    model = DiTBackbone(
        d_input=16,
        d_cond=16,
        d_model=128,
        out_node_nf=16,
        out_edge_nf=16,
        num_layers=2,
        nhead=4,
        in_edge_nf=8,
        pair_bias_hidden_dim=8,
        edge_pair_dim=8,
        # Bias-shape regression without the atom-pair term (no atom_types input).
        num_atom_types=None,
        rbf_embedding_args=OmegaConf.create(
            dict(
                _target_="morph.model.layers.embedding.RBFEmbedding",
                num_rbf=8,
                rbf_dmax=4.0,
                out_dim=8,
                dropout=0.0,
                trainable=False,
            )
        ),
    ).cuda()
    # Exercise learned geometry rather than the zero-gated initialization.
    for block in model.blocks:
        block.adaLN_modulation[-1].bias.data.fill_(0.2)
    compiled = torch.compile(model, dynamic=True)
    gradient_parameters = [model.pair_bias.down_proj.weight]
    gradient_parameters.extend(block.geometry_scale for block in model.blocks)
    for size in (32, 34, 48, 33, 64, 35):
        edges = torch.where(~torch.eye(size, dtype=torch.bool, device="cuda"))
        edges = tuple(
            torch.cat([indices + size * g for g in range(graphs)]) for indices in edges
        )
        args = (
            torch.randn(graphs * size, 16, device="cuda"),
            torch.randn(graphs * size, 3, device="cuda"),
            torch.randn(graphs, 16, device="cuda"),
            edges,
            torch.randn(graphs * size * (size - 1), 8, device="cuda"),
            torch.arange(graphs, device="cuda").repeat_interleave(size),
            size,
        )
        kwargs = {"node_counts": torch.full((graphs,), size, device="cuda")}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = model(*args, **kwargs)
        expected_grads = torch.autograd.grad(
            sum(t.float().square().mean() for t in expected[:3]),
            gradient_parameters,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actual = compiled(*args, **kwargs)
        actual_grads = torch.autograd.grad(
            sum(t.float().square().mean() for t in actual[:3]),
            gradient_parameters,
        )
        # BF16 eager and fused projections differ at individual near-zero
        # outputs. Bound whole-tensor error, as in the real-step profiler.
        for a, b in zip(actual[:3], expected[:3], strict=True):
            assert torch.isfinite(a).all()
            assert (a.float() - b.float()).norm() / b.float().norm().clamp_min(
                1e-8
            ) < 0.02
        # The zero-initialized coordinate head must still remove graph COM.
        torch.testing.assert_close(actual[1], expected[1], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            actual[1].reshape(graphs, size, 3).mean(1),
            torch.zeros(graphs, 3, device="cuda"),
            atol=1e-6,
            rtol=0,
        )
        # In FP32 these gradients agree to ~1e-6; BF16 rounding alone reaches ~5%
        # for the small geometry-scale gradients.
        for actual_grad, expected_grad in zip(
            actual_grads, expected_grads, strict=True
        ):
            assert torch.isfinite(actual_grad).all()
            assert actual_grad.norm() > 0
            assert (actual_grad - expected_grad).norm() / expected_grad.norm() < 0.1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_normalized_packing_matches_native_attention(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from morph.model.layers.attention import compute_dense_index

    counts = torch.tensor([3, 0, 7, 1], device="cuda")
    offsets = F.pad(counts.cumsum(0), (1, 0)).int()
    batch = torch.repeat_interleave(torch.arange(4, device="cuda"), counts)
    slots = compute_dense_index(batch, 4, 7, counts)
    mask = torch.arange(7, device="cuda")[None, :] < counts[:, None]
    qkv = torch.randn(11, 3, 2, 24, device="cuda", dtype=dtype)
    q_norm = torch.nn.RMSNorm(24, eps=1e-6, device="cuda")
    k_norm = torch.nn.RMSNorm(24, eps=1e-6, device="cuda")
    with torch.no_grad():
        q_norm.weight.normal_()
        k_norm.weight.normal_()

    def fused(qkv):
        return packed_self_attention(
            qkv,
            offsets,
            7,
            batch,
            atom_mask=mask,
            dense_slot=slots,
            q_norm=q_norm,
            k_norm=k_norm,
        )

    with torch.inference_mode():
        q, k, v = qkv.unbind(1)
        normalized = torch.stack((q_norm(q).to(dtype), k_norm(k).to(dtype), v), 1)
        expected = packed_self_attention(
            normalized, offsets, 7, batch, atom_mask=mask, dense_slot=slots
        )
        actual = torch.compile(fused, fullgraph=True, dynamic=True)(qkv)
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.01)


@pytest.mark.parametrize("bias_dtype", [None, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_packed_attention_forward_includes_finite_padded_keys(monkeypatch, bias_dtype):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires an Ada GPU")
    from morph.model.layers.packed_attention import packed_attention_forward

    torch.manual_seed(17)
    lengths = torch.tensor([0, 1, 17, 32, 33, 48, 64], device="cuda")
    offsets = F.pad(lengths.cumsum(0), (1, 0)).int()
    batch = torch.arange(len(lengths), device="cuda").repeat_interleave(lengths)
    valid = torch.arange(64, device="cuda")[None, :] < lengths[:, None]
    slots = valid.flatten().nonzero().flatten()
    qkv = torch.randn(batch.numel(), 3, 16, 32, dtype=torch.bfloat16, device="cuda")
    norm = torch.nn.RMSNorm(32, eps=1e-6, device="cuda")
    mask = valid.clone()
    mask[:, 48:] = True
    mask[2, :] = False
    bias = None
    if bias_dtype is not None:
        bias = torch.randn(
            len(lengths), 16, 64, 64, dtype=bias_dtype, device=qkv.device
        )
        bias[:, :, 0, :] = -torch.inf
        bias = bias.transpose(-1, -2).contiguous().transpose(-1, -2)

    def run():
        return packed_self_attention(
            qkv,
            offsets,
            64,
            batch,
            pair_bias=bias,
            atom_mask=mask,
            dense_slot=slots,
            q_norm=norm,
            k_norm=norm,
        )

    monkeypatch.setattr(attention, "_PACKED_FORWARD", None)
    reference = run()
    calls = []

    def record(*args):
        calls.append(True)
        return packed_attention_forward(*args)

    monkeypatch.setenv("MORPH_PERFORMANCE", "generation")
    monkeypatch.setattr(attention, "_PACKED_FORWARD", record)
    output = run()
    assert calls == [True]
    torch.testing.assert_close(output, reference, atol=0.025, rtol=0.015)


@torch.inference_mode()
def test_canonical_padding_uses_short_rows_in_mixed_batches():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires an Ada GPU")
    from morph.model.layers.packed_attention import packed_attention_forward

    lengths = torch.tensor([0, 1, 32, 33, 64, 65, 81], device="cuda")
    offsets = F.pad(lengths.cumsum(0), (1, 0)).int()
    mask = torch.arange(81, device="cuda")[None, :] < lengths[:, None]
    qkv = torch.randn(
        int(lengths.sum()), 3, 16, 32, device="cuda", dtype=torch.bfloat16
    )
    w = torch.ones(32, device="cuda")
    bias = torch.randn(len(lengths), 16, 81, 81, device="cuda", dtype=qkv.dtype)
    bias.masked_fill_(~mask[:, None, None, :], -torch.inf)
    scale = torch.linspace(-1, 1, 16, device="cuda", dtype=qkv.dtype)
    args = (qkv, w, w, offsets, mask, bias, 1e-6, scale)
    regular = packed_attention_forward(*args)
    fast = packed_attention_forward(*args, canonical_padding=True)
    torch.testing.assert_close(fast, regular, atol=0.015, rtol=0.015)


@torch.inference_mode()
def test_packed_attention_forward_compiled_tracks_changing_bias_strides(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires an Ada GPU")
    from morph.model.layers.packed_attention import packed_attention_forward

    norm = torch.nn.RMSNorm(32, eps=1e-6, device="cuda")

    def run(qkv, offsets, batch, bias, valid, slots):
        return packed_self_attention(
            qkv,
            offsets,
            valid.shape[1],
            batch,
            pair_bias=bias,
            atom_mask=valid,
            dense_slot=slots,
            q_norm=norm,
            k_norm=norm,
        )

    torch.manual_seed(51)
    cases = []
    monkeypatch.setattr(attention, "_PACKED_FORWARD", None)
    for n in (59, 32, 48, 65, 33, 97, 129):
        lengths = torch.tensor([n, 19, 3, 25], device="cuda")
        offsets = F.pad(lengths.cumsum(0), (1, 0)).int()
        batch = torch.arange(4, device="cuda").repeat_interleave(lengths)
        valid = torch.arange(n, device="cuda")[None, :] < lengths[:, None]
        slots = valid.flatten().nonzero().flatten()
        qkv = torch.randn(batch.numel(), 3, 16, 32, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(4, 16, n, n, device="cuda", dtype=qkv.dtype)
        bias.masked_fill_(~valid[:, None, None, :], -torch.inf)
        inputs = qkv, offsets, batch, bias, valid, slots
        cases.append((inputs, run(*inputs)))

    monkeypatch.setenv("MORPH_PERFORMANCE", "generation")
    monkeypatch.setattr(attention, "_PACKED_FORWARD", packed_attention_forward)
    compiled = torch.compile(run, dynamic=True)
    for inputs, expected in cases:
        torch.testing.assert_close(compiled(*inputs), expected, atol=0.025, rtol=0.015)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compiled", [False, True])
def test_packed_pair_squares_gradients(compiled):
    from morph.model.layers.packed_attention import (
        pack_pair_squares,
        packed_attention_with_grad,
    )

    def run(x, q, k, lengths, offsets, mask, pairs, diagonal, scale):
        values, starts = pack_pair_squares(
            pairs, diagonal, lengths, mask.shape[1], x.shape[0]
        )
        return packed_attention_with_grad(
            x, q, k, offsets, mask, values, 1e-6, scale, True, starts
        )

    kernel = torch.compile(run, fullgraph=True, dynamic=True) if compiled else run
    torch.manual_seed(828)
    for n in (47, 76):
        sizes = [0, 1, 7, 32, 33, n]
        lengths = torch.tensor(sizes, device="cuda")
        offsets = F.pad(lengths.cumsum(0), (1, 0)).int()
        mask = torch.arange(n, device="cuda")[None, :] < lengths[:, None]
        x = torch.randn(
            sum(sizes),
            3,
            16,
            32,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        q, k = [torch.randn(32, device="cuda", requires_grad=True) for _ in range(2)]
        scale = (torch.arange(-8, 8, device="cuda", dtype=x.dtype) / 8).requires_grad_()
        pairs = torch.randn(
            sum(i * (i - 1) // 2 for i in sizes),
            16,
            device="cuda",
            dtype=x.dtype,
            requires_grad=True,
        )
        diagonal = torch.randn(1, 16, device="cuda", dtype=x.dtype, requires_grad=True)
        bias = pairs.new_full((len(sizes), n, n, 16), -torch.inf)
        first = 0
        for g, count in enumerate(sizes):
            i, j = torch.triu_indices(count, count, 1, device="cuda")
            ids = torch.arange(count, device="cuda")
            bias[g, ids, ids] = diagonal
            bias[g, i, j] = bias[g, j, i] = pairs[first : first + i.numel()]
            first += i.numel()
        dense = bias.permute(0, 3, 1, 2).contiguous()
        compressed = attention.PackedBias(
            *pack_pair_squares(pairs, diagonal, lengths, n, len(x))
        )
        assert compressed.values.numel() == 16 * sum(s * s for s in sizes)
        torch.testing.assert_close(compressed.padded(lengths, n), dense, rtol=0, atol=0)
        reference = packed_attention_with_grad(
            x, q, k, offsets, mask, dense, 1e-6, scale, True
        )
        actual = kernel(x, q, k, lengths, offsets, mask, pairs, diagonal, scale)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        grad = torch.randn_like(actual)
        args = x, q, k, pairs, diagonal, scale
        expected = torch.autograd.grad(reference, args, grad)
        observed = torch.autograd.grad(actual, args, grad)
        for idx, (got, want) in enumerate(zip(observed, expected, strict=True)):
            # Parallel summation order of the shared diagonal differs.
            if idx == 4:
                assert (
                    got.float() - want.float()
                ).norm() < 0.015 * want.float().norm() + 1e-6
            else:
                torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("scaled", [False, True])
def test_packed_training_skips_only_masked_padding(scaled):
    from morph.model.layers.packed_attention import packed_attention_with_grad

    torch.manual_seed(135)
    lengths = torch.tensor([0, 1, 31, 32, 33, 64, 65, 81], device="cuda")
    offsets = F.pad(lengths.cumsum(0), (1, 0)).int()
    mask = torch.arange(81, device="cuda")[None, :] < lengths[:, None]
    x = torch.randn(
        int(lengths.sum()),
        3,
        16,
        32,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    q, k = [torch.randn(32, device="cuda", requires_grad=True) for _ in range(2)]
    bias = torch.randn(len(lengths), 16, 81, 81, device="cuda", dtype=x.dtype)
    bias.masked_fill_(~mask[:, None, None, :], -torch.inf)
    bias.requires_grad_()
    inputs = (x, q, k, bias)
    scale = None
    if scaled:
        scale = (torch.arange(-8, 8, device="cuda", dtype=x.dtype) / 8).requires_grad_()
        inputs += (scale,)
    args = x, q, k, offsets, mask, bias, 1e-6, scale
    regular = packed_attention_with_grad(*args)
    trimmed = packed_attention_with_grad(*args, canonical_padding=True)
    torch.testing.assert_close(trimmed, regular, atol=0.02, rtol=0.02)
    grad = torch.randn_like(regular)
    expected = torch.autograd.grad(regular, inputs, grad)
    actual = torch.autograd.grad(trimmed, inputs, grad)
    for got, ref in zip(actual, expected, strict=True):
        assert (got.float() - ref.float()).norm() <= 0.015 * ref.float().norm() + 1e-6
    assert actual[3].masked_select(~mask[:, None, None, :]).count_nonzero() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n", [47, 76, 128])
def test_packed_training_gradients(n):
    from morph.model.layers.packed_attention import packed_attention_with_grad

    torch.manual_seed(119)
    lengths = [1, 0, 31, n]
    start = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    x = torch.randn(
        sum(lengths), 3, 16, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    qw, kw = [torch.randn(32, device="cuda").requires_grad_() for _ in range(2)]
    mask = (
        torch.arange(n, device="cuda")[None, :]
        < torch.tensor(lengths, device="cuda")[:, None]
    )
    bias = torch.randn(len(lengths), 16, n, n, device="cuda")
    bias.masked_fill_(~mask[:, None, None, :], -torch.inf)
    bias[0, :, :, 1] = 0.0
    bias[-1, :, 2, :] = -torch.inf
    bias.requires_grad_()
    q, k, v = x.float().unbind(1)

    def pad(t):
        return (
            t.new_zeros(len(lengths), n, 16, 32)
            .masked_scatter(mask[:, :, None, None], t.contiguous())
            .transpose(1, 2)
        )

    ref = F.scaled_dot_product_attention(
        pad(F.rms_norm(q, (32,), qw, 1e-6).bfloat16().float()),
        pad(F.rms_norm(k, (32,), kw, 1e-6).bfloat16().float()),
        pad(v),
        attn_mask=bias,
    ).transpose(1, 2)[mask]
    out = packed_attention_with_grad(x, qw, kw, start, mask, bias, 1e-6)
    torch.testing.assert_close(out.float(), ref, atol=0.022, rtol=0.018)
    g = torch.randn_like(out)
    inputs = (x, qw, kw, bias)
    for a, b in zip(
        torch.autograd.grad(out, inputs, g),
        torch.autograd.grad(ref, inputs, g.float()),
        strict=True,
    ):
        assert torch.isfinite(a).all()
        assert (a.float() - b.float()).norm() / b.float().norm() < 0.013


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compiled", [False, True])
def test_scaled_packed_gradients(dtype, compiled):
    from morph.model.layers.packed_attention import packed_attention_with_grad

    torch.manual_seed(722)
    kernel = packed_attention_with_grad
    if compiled:
        kernel = torch.compile(kernel, fullgraph=True, dynamic=True)
    for n in (47, 76):
        lengths = torch.tensor([0, 5, n], device="cuda")
        offsets = F.pad(lengths.cumsum(0), (1, 0)).int()
        mask = torch.arange(n, device="cuda")[None, :] < lengths[:, None]
        x = torch.randn(
            n + 5, 3, 16, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        q, k = [torch.randn(32, device="cuda", requires_grad=True) for _ in range(2)]
        scale = (torch.arange(-8, 8, device="cuda", dtype=dtype) / 8).requires_grad_()
        bias = torch.randn(3, 16, n, n, device="cuda", dtype=dtype)
        bias.masked_fill_(~mask[:, None, None, :], -torch.inf)
        bias[-1, :, 2, :] = -torch.inf
        bias[1, :, :, -1] = 0.25
        bias.requires_grad_()
        # Compare like-for-like. Inductor and eager PyTorch use different
        # reduction trees for the two RMSNorm weight gradients.
        expected = kernel(
            x, q, k, offsets, mask, attention.scale_pair_bias(bias, scale), 1e-6
        )
        actual = kernel(x, q, k, offsets, mask, bias, 1e-6, scale)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        grad = torch.randn_like(actual)
        inputs = x, q, k, bias, scale
        got = torch.autograd.grad(actual, inputs, grad)
        ref = torch.autograd.grad(expected, inputs, grad)
        torch.testing.assert_close(got[:-1], ref[:-1], atol=0, rtol=0)
        torch.testing.assert_close(got[-1], ref[-1], atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compiled", [False, True])
def test_tiled_backward_matches_same_packed_bias(monkeypatch, compiled):
    import morph.model.layers.packed_attention as packed

    torch.manual_seed(232)
    sizes = [0, 1, 7, 31, 32, 33, 47, 63, 64, 65, 76, 128]
    lengths = torch.tensor(sizes, device="cuda")
    offsets = F.pad(lengths.cumsum(0), (1, 0)).int()
    starts = lengths.square().cumsum(0) - lengths.square()
    mask = torch.arange(128, device="cuda")[None, :] < lengths[:, None]

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)

    x = rand(sum(sizes), 3, 16, 32)
    q, k = [rand(32, dtype=torch.float32) for _ in range(2)]
    bias = rand(16 * sum(n * n for n in sizes))
    scale = (torch.arange(-8, 8, device="cuda", dtype=x.dtype) / 8).requires_grad_()
    variables = x, q, k, bias, scale

    def run(x, q, k, bias, scale):
        return packed.packed_attention_with_grad(
            x, q, k, offsets, mask, bias, 1e-6, scale, True, starts
        )

    monkeypatch.setattr(packed, "fast_training", lambda: False)
    reference = run(*variables)
    dy = torch.randn_like(reference)
    expected = torch.autograd.grad(reference, variables, dy)
    monkeypatch.setattr(packed, "fast_training", lambda: True)
    kernel = torch.compile(run, fullgraph=True, dynamic=True) if compiled else run
    actual = kernel(*variables)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for a, b in zip(torch.autograd.grad(actual, variables, dy), expected, strict=True):
        # Head and scale reductions change order across warp and query tiles.
        assert torch.isfinite(a).all()
        assert (a.float() - b.float()).norm() < 5e-4 * b.float().norm() + 1e-6
