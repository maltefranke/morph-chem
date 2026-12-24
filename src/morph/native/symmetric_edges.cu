#include "symmetric_edges.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <algorithm>

namespace {

template <typename node_t, typename output_t>
__global__ void pair_kernel(const node_t* nodes, const int64_t* src, const int64_t* dst,
                            output_t* out, int64_t n, int64_t edges, int64_t dim,
                            int64_t width, int64_t ss, int64_t ds,
                            const output_t* edge, const output_t* distance,
                            int64_t edge_dim, int64_t distance_dim) {
    for (int64_t i = blockIdx.x; i < edges; i += gridDim.x) {
        auto r = src[i * ss], c = dst[i * ds];
        CUDA_KERNEL_ASSERT(r >= -n && r < n && c >= -n && c < n);
        if (r < 0) r += n;
        if (c < 0) c += n;
        for (int64_t j = threadIdx.x; j < dim; j += blockDim.x) {
            morph_native::write_pair(nodes[r * dim + j], nodes[c * dim + j],
                                     out[i * width + j], out[i * width + dim + j]);
        }
        // Keep writes to the same output row together. Mixed or strided
        // attributes use the general PyTorch copy path after this launch.
        if (edge_dim || distance_dim) {
            auto* tail = out + i * width + 2 * dim;
            for (int64_t j = threadIdx.x; j < edge_dim; j += blockDim.x)
                tail[j] = edge[i * edge_dim + j];
            for (int64_t j = threadIdx.x; j < distance_dim; j += blockDim.x)
                tail[edge_dim + j] = distance[i * distance_dim + j];
        }
    }
}

template <typename node_t, typename output_t>
void launch(const at::Tensor& p, const at::Tensor& rows, const at::Tensor& cols,
            const at::Tensor& edge, const at::Tensor& distance, at::Tensor& out) {
    const bool pack = edge.is_contiguous() && distance.is_contiguous() &&
                      edge.scalar_type() == out.scalar_type() &&
                      distance.scalar_type() == out.scalar_type();
    pair_kernel<<<std::min<int64_t>(rows.numel(), 65535), 128, 0,
                  c10::cuda::getCurrentCUDAStream()>>>(
        p.const_data_ptr<node_t>(), rows.const_data_ptr<int64_t>(), cols.const_data_ptr<int64_t>(),
        out.data_ptr<output_t>(), p.size(0), rows.numel(), p.size(1), out.size(1),
        rows.stride(0), cols.stride(0),
        pack ? edge.const_data_ptr<output_t>() : nullptr,
        pack ? distance.const_data_ptr<output_t>() : nullptr,
        pack ? edge.size(1) : 0, pack ? distance.size(1) : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (!pack) {
        out.narrow(1, 2 * p.size(1), edge.size(1)).copy_(edge);
        out.narrow(1, 2 * p.size(1) + edge.size(1), distance.size(1)).copy_(distance);
    }
}

at::Tensor symmetric_edges_cuda(const at::Tensor& p, const at::Tensor& rows,
                                const at::Tensor& cols, const at::Tensor& edge,
                                const at::Tensor& distance) {
    const c10::cuda::CUDAGuard guard(p.device());
    auto out = morph_native::allocate_edge_features(p, rows, cols, edge, distance);
    if (rows.numel()) {
        if (p.scalar_type() == at::kFloat) {
            launch<float, float>(p, rows, cols, edge, distance, out);
        } else if (out.scalar_type() == at::kFloat) {
            launch<at::BFloat16, float>(p, rows, cols, edge, distance, out);
        } else {
            launch<at::BFloat16, at::BFloat16>(p, rows, cols, edge, distance, out);
        }
    }
    return out;
}

// FP32 policy replay. Gather endpoints directly while reading each upstream
// gradient once. Keep the two endpoint reductions separate, as in index_put_.
__global__ void pair_grad_kernel(
        const float* grad, const float* nodes, const int64_t* src, const int64_t* dst,
        float* left, float* right, int64_t n, int64_t edges, int64_t dim,
        int64_t ss, int64_t ds, int64_t gs0, int64_t gs1) {
    constexpr float scale = 0.7071067811865476f;
    for (int64_t i = blockIdx.x; i < edges; i += gridDim.x) {
        auto r = src[i * ss], c = dst[i * ds];
        CUDA_KERNEL_ASSERT(r >= -n && r < n && c >= -n && c < n);
        if (r < 0) r += n;
        if (c < 0) c += n;
        for (int64_t j = threadIdx.x; j < dim; j += blockDim.x) {
            const int64_t a = r * dim + j, b = c * dim + j;
            const float x = nodes[a], y = nodes[b];
            const float sum = __fmul_rn(grad[i * gs0 + j * gs1], scale);
            const float diff = __fmul_rn(grad[i * gs0 + (dim + j) * gs1], scale);
            const float signed_diff = diff * ((x > y) - (x < y));
            atomicAdd(left + a, sum + signed_diff);
            atomicAdd(right + b, sum - signed_diff);
        }
    }
}

at::Tensor symmetric_edges_grad_cuda(const at::Tensor& grad, const at::Tensor& p,
                                      const at::Tensor& rows, const at::Tensor& cols) {
    const c10::cuda::CUDAGuard guard(p.device());
    morph_native::check_edge_endpoints(p, rows, cols);
    TORCH_CHECK(p.scalar_type() == at::kFloat && grad.scalar_type() == at::kFloat &&
                grad.device() == p.device() && grad.dim() == 2 &&
                grad.size(0) == rows.numel() && grad.size(1) >= 2 * p.size(1),
                "expected a float32 gradient matching the packed edge features");
    auto left = at::zeros_like(p);
    if (!rows.numel() || !p.size(1)) return left;
    at::globalContext().alertNotDeterministic("morph_native::symmetric_edges_grad");
    auto right = at::zeros_like(p);
    pair_grad_kernel<<<std::min<int64_t>(rows.numel(), 65535), 128, 0,
                        c10::cuda::getCurrentCUDAStream()>>>(
        grad.const_data_ptr<float>(), p.const_data_ptr<float>(),
        rows.const_data_ptr<int64_t>(), cols.const_data_ptr<int64_t>(),
        left.data_ptr<float>(), right.data_ptr<float>(), p.size(0), rows.numel(), p.size(1),
        rows.stride(0), cols.stride(0), grad.stride(0), grad.stride(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return left.add_(right);
}

// Reconstruct the interpolator's row-major complete graphs. Each lane
// reads one pair record and writes one directed edge, including the maps
// used by the model to select a representative and expand its prediction.
__global__ void unpack_training_kernel(
    const int32_t* packed, int64_t edges, int64_t* index, int64_t* current,
    int64_t* target, float* rates, int64_t* upper, int64_t* inverse) {
  const auto* graph = packed + 3 * blockIdx.x;
  const int atom = graph[0], n = graph[1], start = graph[2];
  CUDA_KERNEL_ASSERT(n >= 0 && n <= 4096 && atom >= 0 && atom <= INT32_MAX - n &&
                     start >= 0 && !(start & 1) &&
                     int64_t(start) + n * (n - 1) <= edges);
  const auto* values = packed + 3 * gridDim.x + start;
  for (int pos = threadIdx.x; pos < n * (n - 1); pos += blockDim.x) {
    const int i = pos / (n - 1);
    const int c = pos - i * (n - 1);
    const int j = c + (c >= i);
    const int a = min(i, j), b = max(i, j);
    const int pair = a * (2 * n - a - 1) / 2 + (b - a - 1);
    const int k = start + pos;
    const uint32_t labels = values[2 * pair];
    index[k] = atom + i;
    index[k + edges] = atom + j;
    current[k] = labels & 0xffff;
    target[k] = labels >> 16;
    rates[k] = __int_as_float(values[2 * pair + 1]);
    inverse[k] = start / 2 + pair;
    if (i < j) upper[start / 2 + pair] = k;
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
unpack_training_pairs(const at::Tensor& packed, int64_t graphs) {
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kInt &&
              packed.is_contiguous() && packed.dim() == 1 && graphs > 0 &&
              graphs <= INT32_MAX / 4, "Invalid packed training batch");
  const auto edges = packed.numel() - 3 * graphs;
  TORCH_CHECK(edges > 0 && !(edges % 2) && edges <= INT32_MAX / 2,
              "Invalid training edge count");
  const c10::cuda::CUDAGuard guard(packed.device());
  const auto opts = packed.options().dtype(at::kLong);
  auto index = at::empty({2, edges}, opts);
  auto current = at::empty({edges}, opts);
  auto target = at::empty({edges}, opts);
  auto rates = at::empty({edges}, packed.options().dtype(at::kFloat));
  auto upper = at::empty({edges / 2}, opts);
  auto inverse = at::empty({edges}, opts);
  unpack_training_kernel<<<graphs, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      packed.const_data_ptr<int32_t>(), edges, index.data_ptr<int64_t>(),
      current.data_ptr<int64_t>(), target.data_ptr<int64_t>(), rates.data_ptr<float>(),
      upper.data_ptr<int64_t>(), inverse.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {index, current, target, rates, upper, inverse};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(morph_native, m) {
    m.def("unpack_training_pairs(Tensor packed, int graphs) -> "
          "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(morph_native, CUDA, m) {
    m.impl("unpack_training_pairs", unpack_training_pairs);
    m.impl("symmetric_edges_grad", symmetric_edges_grad_cuda);
    m.impl("symmetric_edges", symmetric_edges_cuda);
}
