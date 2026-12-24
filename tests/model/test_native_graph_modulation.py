"""Round-trip the eager inference CUDA fusions against the unfused DiT expressions."""

import pytest
import torch

from morph.model.backbones.dit import _gated_residual, modulate
from morph.native import cuda_enabled


@pytest.mark.skipif(not cuda_enabled(), reason="requires the Morph CUDA extension")
@torch.inference_mode()
def test_graph_modulation_broadcast_and_mixed_dtype_fallback():
    x = torch.randn(12, 32, device="cuda")
    graphs = torch.arange(12, device="cuda") % 3
    for width, dtype in ((1, torch.float32), (32, torch.bfloat16)):
        shift, scale = torch.randn(2, 3, width, device="cuda", dtype=dtype)
        torch.testing.assert_close(
            modulate(x, shift, scale, graphs),
            x * (1 + scale[graphs]) + shift[graphs],
            rtol=0,
            atol=0,
        )


@pytest.mark.skipif(not cuda_enabled(), reason="requires the Morph CUDA extension")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_native_graph_modulation(dtype):
    torch.manual_seed(431)
    for n, width in ((0, 64), (11, 37), (257, 512)):
        x, value = torch.randn(2, n, width * 2, device="cuda", dtype=dtype)[..., ::2]
        # Real modulation matrices are views of six interleaved graph projections.
        shift, scale, gate, *_ = torch.randn(
            5, 6 * width, device="cuda", dtype=dtype
        ).chunk(6, dim=1)
        graphs = torch.randint(-5, 5, (n, 2), device="cuda")[:, 0]
        expected_affine = x * (1 + scale[graphs]) + shift[graphs]
        expected_residual = x + gate[graphs] * value
        torch.testing.assert_close(
            modulate(x, shift, scale, graphs), expected_affine, atol=0, rtol=0
        )
        torch.testing.assert_close(
            _gated_residual(x, value, gate, graphs, None),
            expected_residual,
            atol=0,
            rtol=0,
        )
