#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <algorithm>

namespace {

// x, shift and scale are node/graph matrices. In the residual case the
// second operand is a node matrix and the third is the graph-level gate.
template <typename scalar_t, bool residual>
__global__ void graph_kernel(
    const scalar_t* x, const scalar_t* second, const scalar_t* third,
    const int64_t* batch, scalar_t* out, int64_t nodes, int64_t width, int64_t graphs,
    int64_t x0, int64_t x1, int64_t s0, int64_t s1, int64_t t0, int64_t t1,
    int64_t batch_stride) {
    for (int64_t node = blockIdx.x; node < nodes; node += gridDim.x) {
        int64_t graph = batch[node * batch_stride];
        CUDA_KERNEL_ASSERT(graph >= -graphs && graph < graphs);
        if (graph < 0) graph += graphs;
        for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
            const float input = static_cast<float>(x[node * x0 + col * x1]);
            const float a = static_cast<float>(second[(residual ? node : graph) * s0 + col * s1]);
            const float b = static_cast<float>(third[graph * t0 + col * t1]);
            // Preserve eager rounding at each op, including the BF16 intermediates.
            if constexpr (residual) {
                const scalar_t update = scalar_t(__fmul_rn(b, a));
                out[node * width + col] = scalar_t(__fadd_rn(input, float(update)));
            } else {
                const scalar_t scale = scalar_t(__fadd_rn(1.0f, b));
                const scalar_t scaled = scalar_t(__fmul_rn(input, float(scale)));
                out[node * width + col] = scalar_t(__fadd_rn(float(scaled), a));
            }
        }
    }
}

template <bool residual>
at::Tensor graph_transform(const at::Tensor& x, const at::Tensor& second,
                           const at::Tensor& third, const at::Tensor& batch) {
    TORCH_CHECK(x.is_cuda() && x.device() == second.device() && x.device() == third.device()
                && x.device() == batch.device(), "graph inputs must share a CUDA device");
    TORCH_CHECK(x.dim() == 2 && second.dim() == 2 && third.dim() == 2 && batch.dim() == 1,
                "expected three matrices and a graph-index vector");
    TORCH_CHECK(third.size(1) == x.size(1) && second.sizes() == (residual ? x.sizes() : third.sizes())
                && batch.numel() == x.size(0), "incompatible graph modulation shapes");
    TORCH_CHECK((x.scalar_type() == at::kFloat || x.scalar_type() == at::kBFloat16)
                && second.scalar_type() == x.scalar_type() && third.scalar_type() == x.scalar_type()
                && batch.scalar_type() == at::kLong, "invalid graph modulation dtypes");
    const c10::cuda::CUDAGuard guard(x.device());
    auto out = at::empty(x.sizes(), x.options());
    if (!out.numel()) return out;
    auto launch = [&](auto tag) {
        using scalar_t = decltype(tag);
        graph_kernel<scalar_t, residual><<<std::min<int64_t>(x.size(0), 65535), 256, 0,
                                           c10::cuda::getCurrentCUDAStream()>>>(
            x.const_data_ptr<scalar_t>(), second.const_data_ptr<scalar_t>(),
            third.const_data_ptr<scalar_t>(), batch.const_data_ptr<int64_t>(),
            out.data_ptr<scalar_t>(), x.size(0), x.size(1), third.size(0),
            x.stride(0), x.stride(1), second.stride(0), second.stride(1),
            third.stride(0), third.stride(1), batch.stride(0));
    };
    if (x.scalar_type() == at::kFloat) launch(float{});
    else launch(at::BFloat16{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(morph_native, m) {
    m.def("graph_modulate(Tensor x, Tensor shift, Tensor scale, Tensor batch) -> Tensor");
    m.def("graph_residual(Tensor x, Tensor value, Tensor gate, Tensor batch) -> Tensor");
}

TORCH_LIBRARY_IMPL(morph_native, CUDA, m) {
    m.impl("graph_modulate", &graph_transform<false>);
    m.impl("graph_residual", &graph_transform<true>);
}
