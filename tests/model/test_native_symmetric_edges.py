"""Parity and differentiation of the decoder's native pair features."""

import math

import pytest
import torch

from morph.model.layers.symmetric_edges import (
    cpu_enabled,
    cuda_enabled,
    symmetric_edge_features,
)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if not (cuda_enabled() if request.param == "cuda" else cpu_enabled()):
        pytest.skip(f"enable the {request.param} native backend")
    return request.param


def reference(p, rows, cols, edge, distance):
    a, b = p[rows], p[cols]
    return torch.cat(
        [(a + b) * math.sqrt(0.5), (a - b).abs() * math.sqrt(0.5), edge, distance],
        dim=1,
    )


@pytest.mark.parametrize(
    ("dtype", "edge_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("edge_count", [0, 6])
def test_symmetric_edges_values_and_gradients(device, dtype, edge_dtype, edge_count):
    torch.manual_seed(47)
    p = torch.randn(3, 9, device=device, dtype=dtype, requires_grad=True)
    # A permuted, strided edge list with negative, repeated and self endpoints.
    idx = torch.tensor(
        [[2, 1], [1, 1], [-1, 1], [0, -2], [-1, 1], [1, 0]], device=device
    )
    rows, cols = idx[:edge_count].unbind(dim=1)
    distance = torch.randn(
        edge_count, 2, device=device, dtype=dtype, requires_grad=True
    )
    edge = torch.randn(
        4, edge_count, device=device, dtype=edge_dtype, requires_grad=True
    ).T
    args = p, rows, cols, edge, distance
    expected, actual = reference(*args), symmetric_edge_features(*args)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    grad = torch.randn(expected.shape[::-1], device=device).T
    inputs = p, edge, distance
    for upstream in (grad, torch.ones((), device=device).expand_as(grad)):
        expected_grads = torch.autograd.grad(
            expected, inputs, upstream, retain_graph=True
        )
        grads = torch.autograd.grad(actual, inputs, upstream, retain_graph=True)
        torch.testing.assert_close(grads, expected_grads)


def test_symmetric_edges_higher_order_and_transforms(device):
    p = torch.randn(4, 3, device=device, requires_grad=True)
    rows = torch.tensor([1, 0, 1], device=device)
    cols = torch.tensor([1, 3, 2], device=device)
    edge = torch.randn(3, 1, device=device)
    results = []
    for fn in (reference, symmetric_edge_features):

        def objective(nodes, fn=fn):
            return fn(nodes, rows, cols, edge, edge).square().sum()

        (first,) = torch.autograd.grad(objective(p), p, create_graph=True)
        (second,) = torch.autograd.grad(first.sum(), p)
        _, tangent = torch.func.jvp(objective, (p,), (torch.ones_like(p),))
        results.append((first, second, tangent))
    torch.testing.assert_close(*results)


def test_symmetric_edges_compiled_training(device):
    compiled = torch.compile(
        symmetric_edge_features, backend="inductor", dynamic=True, fullgraph=True
    )
    p = torch.randn(6, 17, device=device, requires_grad=True)
    for n in (2, 5):
        rows, cols = torch.triu_indices(n, n, offset=1, device=device)
        edge = torch.randn(rows.numel(), 3, device=device, requires_grad=True)
        args = p, rows, cols, edge, edge
        expected, actual = reference(*args), compiled(*args)
        torch.testing.assert_close(actual, expected)
        grads = [
            torch.autograd.grad(out.sum(), (p, edge)) for out in (actual, expected)
        ]
        torch.testing.assert_close(*grads)


def test_frozen_node_features_only_backpropagate_to_attributes(device):
    nodes = torch.randn(3, 4, device=device)
    rows, cols = torch.triu_indices(3, 3, offset=1, device=device)
    edge = torch.randn(3, 2, device=device, requires_grad=True)
    distance = torch.randn(3, 1, device=device, requires_grad=True)
    packed = symmetric_edge_features(nodes, rows, cols, edge, distance)
    nodes.zero_()
    grad = torch.randn_like(packed)
    torch.testing.assert_close(
        torch.autograd.grad(packed, (edge, distance), grad),
        (grad[:, 8:10], grad[:, 10:]),
    )


@pytest.mark.skipif(not cuda_enabled(), reason="requires the native CUDA extension")
def test_cuda_replay_gradient_with_repeated_endpoints():
    torch.manual_seed(53)
    nodes = torch.randn(103, 256, device="cuda", requires_grad=True)
    endpoints = torch.randint(103, (8193, 2), device="cuda")
    rows, cols = endpoints.unbind(1)
    edge = torch.randn(8193, 128, device="cuda")
    distance = torch.randn(8193, 64, device="cuda")
    args = nodes, rows, cols, edge, distance
    actual = symmetric_edge_features(*args)
    expected = reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn_like(actual)
    (want,) = torch.autograd.grad(expected, nodes, grad)
    (got,) = torch.autograd.grad(actual, nodes, grad)
    torch.testing.assert_close(got, want, atol=4e-5, rtol=1e-5)
    with pytest.raises(RuntimeError, match="gradient"):
        torch.ops.morph_native.symmetric_edges_grad(grad[:, :511], nodes, rows, cols)


@pytest.mark.skipif(not cpu_enabled(), reason="requires native CPU backend")
def test_native_backward_rejects_invalid_dtype():
    p = torch.randn(2, 3)
    rows = torch.tensor([0])
    grad = torch.empty(1, 6, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="gradient"):
        torch.ops.morph_native.symmetric_edges_grad(grad, p, rows, rows)
