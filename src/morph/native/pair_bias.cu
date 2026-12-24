#include "pair_bias.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <math_constants.h>
#include <torch/library.h>

#include <algorithm>

namespace {

constexpr int threads = 256;
constexpr int tile_size = 4 * threads;

struct GradientStrides {
    int64_t batch, head, row, col;
};

__device__ float warp_sum(float value) {
    for (int step = 16; step > 0; step /= 2) {
        value += __shfl_down_sync(0xffffffff, value, step);
    }
    return value;
}

// Each block owns one tile of a single (batch, head) attention matrix.
// Forward emits the scaled matrix directly. Backward reads each gradient
// once and emits both the input gradient and a small FP32 reduction per tile.
template <typename scalar_t, bool backward>
__global__ void pair_bias_kernel(
        const scalar_t* bias, const scalar_t* scale, const scalar_t* grad,
        scalar_t* out, float* partials, int64_t heads, int64_t cols,
        int64_t pairs, int64_t tiles_per_plane, int64_t total_tiles,
        GradientStrides gs) {
    __shared__ float warp_sums[threads / 32];
    for (int64_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int64_t plane = tile / tiles_per_plane;
        const int64_t start = (tile % tiles_per_plane) * tile_size;
        const int64_t head = plane % heads;
        const float factor = static_cast<float>(scale[head]);
        float total = 0.0f;
        for (int item = 0; item < tile_size; item += threads) {
            const int64_t pair = start + item + threadIdx.x;
            if (pair >= pairs) {
                continue;
            }
            const int64_t idx = plane * pairs + pair;
            const float x = static_cast<float>(bias[idx]);
            if constexpr (backward) {
                if (isfinite(x)) {
                    // SDPA backward can return a matrix with aligned row padding.
                    // Expanded scalar and strided upstream gradients also work.
                    const int64_t pos = gs.row == cols && gs.col == 1
                                            ? pair
                                            : (pair / cols) * gs.row + (pair % cols) * gs.col;
                    const float g = static_cast<float>(grad[
                        (plane / heads) * gs.batch + head * gs.head + pos]);
                    out[idx] = static_cast<scalar_t>(g * factor);
                    total += static_cast<float>(static_cast<scalar_t>(g * x));
                } else {
                    out[idx] = static_cast<scalar_t>(0.0f);
                }
            } else {
                out[idx] = static_cast<scalar_t>(isfinite(x) ? x * factor : -CUDART_INF_F);
            }
        }
        if constexpr (backward) {
            total = warp_sum(total);
            if (threadIdx.x % 32 == 0) {
                warp_sums[threadIdx.x / 32] = total;
            }
            __syncthreads();
            if (threadIdx.x < 32) {
                float value = threadIdx.x < threads / 32 ? warp_sums[threadIdx.x] : 0.0f;
                value = warp_sum(value);
                if (threadIdx.x == 0) {
                    partials[tile] = value;
                }
            }
            __syncthreads();
        }
    }
}

template <bool backward, typename scalar_t>
void launch(const at::Tensor& bias, const at::Tensor& scale, const at::Tensor& grad,
            at::Tensor& out, at::Tensor& partials, int64_t tiles_per_plane) {
    const int64_t total_tiles = bias.size(0) * bias.size(1) * tiles_per_plane;
    const int blocks = static_cast<int>(std::min<int64_t>(total_tiles, 65535));
    const scalar_t* upstream = nullptr;
    float* sums = nullptr;
    GradientStrides strides{};
    if constexpr (backward) {
        upstream = grad.const_data_ptr<scalar_t>();
        sums = partials.data_ptr<float>();
        strides = {grad.stride(0), grad.stride(1), grad.stride(2), grad.stride(3)};
    }
    pair_bias_kernel<scalar_t, backward><<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        bias.const_data_ptr<scalar_t>(), scale.const_data_ptr<scalar_t>(), upstream,
        out.data_ptr<scalar_t>(), sums, bias.size(1), bias.size(3),
        bias.size(2) * bias.size(3), tiles_per_plane, total_tiles, strides);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool backward>
void launch_by_dtype(const at::Tensor& bias, const at::Tensor& scale, const at::Tensor& grad,
                     at::Tensor& out, at::Tensor& partials, int64_t tiles_per_plane) {
    if (bias.scalar_type() == at::kFloat) {
        launch<backward, float>(bias, scale, grad, out, partials, tiles_per_plane);
    } else {
        launch<backward, at::BFloat16>(bias, scale, grad, out, partials, tiles_per_plane);
    }
}

at::Tensor scale_pair_bias_cuda(const at::Tensor& bias, const at::Tensor& scale) {
    morph_native::check_pair_bias(bias, scale);
    const c10::cuda::CUDAGuard device_guard(bias.device());
    auto out = at::empty_like(bias);
    if (bias.numel()) {
        const auto tiles = 1 + (bias.size(2) * bias.size(3) - 1) / tile_size;
        at::Tensor unused;
        launch_by_dtype<false>(bias, scale, unused, out, unused, tiles);
    }
    return out;
}

std::tuple<at::Tensor, at::Tensor> scale_pair_bias_backward_cuda(
        const at::Tensor& grad, const at::Tensor& bias, const at::Tensor& scale) {
    morph_native::check_pair_bias(bias, scale);
    morph_native::check_pair_bias_grad(grad, bias);
    const c10::cuda::CUDAGuard device_guard(bias.device());
    auto grad_bias = at::empty_like(bias);
    if (!bias.numel()) {
        return {grad_bias, at::zeros_like(scale)};
    }
    const auto tiles = 1 + (bias.size(2) * bias.size(3) - 1) / tile_size;
    auto partials = at::empty({bias.size(0), bias.size(1), tiles}, bias.options().dtype(at::kFloat));
    launch_by_dtype<true>(bias, scale, grad, grad_bias, partials, tiles);
    return {grad_bias, partials.sum(at::IntArrayRef{0, 2}).to(scale.scalar_type())};
}

}  // namespace

TORCH_LIBRARY_IMPL(morph_native, CUDA, m) {
    m.impl("scale_pair_bias", scale_pair_bias_cuda);
    m.impl("scale_pair_bias_backward", scale_pair_bias_backward_cuda);
}
