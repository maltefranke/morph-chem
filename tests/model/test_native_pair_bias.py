"""Parity with the original learned per-head geometry scaling."""

import pytest
import torch

from morph.model.layers.attention import scale_pair_bias
from morph.native import cpu_enabled, cuda_enabled


def _reference(bias, scale):
    valid = torch.isfinite(bias)
    result = bias.masked_fill(~valid, 0) * scale.to(bias.dtype).view(1, -1, 1, 1)
    return result.masked_fill(~valid, -torch.inf)


@pytest.fixture(params=("cpu", "cuda"))
def native_device(request):
    if request.param == "cuda" and not cuda_enabled():
        pytest.skip("enable MORPH_NATIVE=cuda to exercise the CUDA kernel")
    if request.param == "cpu" and not cpu_enabled():
        pytest.skip("enable MORPH_NATIVE=cpu to exercise the C++ kernel")
    return request.param


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_scale_gradients_and_padding(native_device, dtype):
    torch.manual_seed(12)
    scale = torch.tensor([0.0, -2.5, 1.5], device=native_device, requires_grad=True)
    for batch, length in ((2, 3), (4, 37), (0, 17), (2, 0)):
        bias = torch.randn(batch, 3, length, length, device=native_device, dtype=dtype)
        bias[..., 0::7] = -torch.inf
        bias[..., 1::11] = torch.inf
        bias[..., 2::13] = torch.nan
        bias.requires_grad_()
        # Aligned-row gradients from SDPA need not be contiguous.
        grad = torch.randn(
            batch, 3, length, length + 1, device=native_device, dtype=dtype
        )[..., :length]
        grad.masked_fill_(~torch.isfinite(bias), torch.nan)
        result = scale_pair_bias(bias, scale)
        expected = _reference(bias, scale)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        actual = torch.autograd.grad(result, (bias, scale), grad)
        reference = torch.autograd.grad(expected, (bias, scale), grad)
        torch.testing.assert_close(actual[0], reference[0], rtol=0, atol=0)
        torch.testing.assert_close(
            actual[1],
            reference[1],
            rtol=0.008 if dtype == torch.bfloat16 else 2e-5,
            atol=2e-4,
        )


def test_native_scale_compiled_training(native_device):
    torch.manual_seed(43)
    compiled = torch.compile(
        scale_pair_bias,
        backend="inductor",
        fullgraph=True,
        dynamic=True,
    )
    scale = torch.randn(3, device=native_device, requires_grad=True)
    for length in (8, 17):
        bias = torch.randn(2, 3, length, length, device=native_device)
        bias[:, :, -1] = -torch.inf
        bias.requires_grad_()
        actual = compiled(bias, scale)
        expected = _reference(bias, scale)
        grad = torch.ones((), device=native_device).expand_as(actual)
        torch.testing.assert_close(actual, expected)
        grads = torch.autograd.grad(actual, (bias, scale), grad)
        refs = torch.autograd.grad(expected, (bias, scale), grad)
        for value, ref in zip(grads, refs, strict=True):
            torch.testing.assert_close(value, ref, rtol=1e-5, atol=2e-5)


def test_native_scale_higher_order_gradients(native_device):
    scale = torch.randn(4, device=native_device, requires_grad=True)
    bias = torch.randn(2, 4, 8, 8, device=native_device)
    bias[..., 3:] = -torch.inf
    bias.requires_grad_()
    grads = []
    for fn in (scale_pair_bias, _reference):
        out = fn(bias, scale)
        first = torch.autograd.grad(
            out, (bias, scale), torch.ones_like(out), create_graph=True
        )
        grads.append(torch.autograd.grad(sum(g.sum() for g in first), (bias, scale)))
    for value, ref in zip(*grads, strict=True):
        torch.testing.assert_close(value, ref)


def test_scale_under_function_transforms(native_device):
    bias = torch.randn(2, 3, 5, 5, device=native_device)
    bias[..., -1] = -torch.inf
    scale = torch.linspace(-1, 1, 3, device=native_device)
    direction = torch.ones_like(scale)

    def results(fn):
        def objective(s):
            return fn(bias, s).masked_fill(~torch.isfinite(bias), 0).sum()

        grad = torch.func.grad(objective)(scale)
        _, jvp = torch.func.jvp(lambda s: fn(bias, s), (scale,), (direction,))
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(scale, direction)
            tangent = torch.autograd.forward_ad.unpack_dual(fn(bias, dual)).tangent
        return grad, jvp, tangent

    for actual, expected in zip(
        results(scale_pair_bias), results(_reference), strict=True
    ):
        torch.testing.assert_close(actual, expected)


def test_strided_double_bias_preserves_reference():
    scale = torch.randn(6, dtype=torch.double)[::2].requires_grad_()
    bias = torch.randn(2, 3, 9, 9, dtype=torch.double).transpose(2, 3)
    bias[..., -1] = -torch.inf
    torch.testing.assert_close(scale_pair_bias(bias, scale), _reference(bias, scale))
