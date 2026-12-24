#include "symmetric_edges.h"

#include <ATen/Parallel.h>
#include <torch/library.h>

#include <algorithm>

namespace {

template <typename node_t, typename output_t>
void pack_pair_cpu(const at::Tensor& p, const at::Tensor& rows, const at::Tensor& cols,
                   at::Tensor& out) {
    const auto* nodes = p.const_data_ptr<node_t>();
    const auto* src = rows.const_data_ptr<int64_t>();
    const auto* dst = cols.const_data_ptr<int64_t>();
    auto* features = out.data_ptr<output_t>();
    const auto count = p.size(0), dim = p.size(1), width = out.size(1);
    const auto src_stride = rows.stride(0), dst_stride = cols.stride(0);
    at::parallel_for(0, rows.numel(), std::max<int64_t>(1, 32768 / std::max<int64_t>(1, width)),
                     [&](int64_t start, int64_t end) {
        for (auto i = start; i < end; ++i) {
            auto r = src[i * src_stride], c = dst[i * dst_stride];
            TORCH_CHECK_INDEX(r >= -count && r < count && c >= -count && c < count,
                              "node index out of range");
            if (r < 0) r += count;
            if (c < 0) c += count;
            for (int64_t j = 0; j < dim; ++j) {
                morph_native::write_pair(nodes[r * dim + j], nodes[c * dim + j],
                                         features[i * width + j], features[i * width + dim + j]);
            }
        }
    });
}

at::Tensor symmetric_edges_cpu(const at::Tensor& p, const at::Tensor& rows,
                               const at::Tensor& cols, const at::Tensor& edge,
                               const at::Tensor& distance) {
    auto out = morph_native::allocate_edge_features(p, rows, cols, edge, distance);
    if (p.scalar_type() == at::kFloat) {
        pack_pair_cpu<float, float>(p, rows, cols, out);
    } else if (out.scalar_type() == at::kFloat) {
        pack_pair_cpu<at::BFloat16, float>(p, rows, cols, out);
    } else {
        pack_pair_cpu<at::BFloat16, at::BFloat16>(p, rows, cols, out);
    }
    out.narrow(1, 2 * p.size(1), edge.size(1)).copy_(edge);
    out.narrow(1, 2 * p.size(1) + edge.size(1), distance.size(1)).copy_(distance);
    return out;
}


// Each worker owns a strip of features across every node. It can accumulate
// both endpoints in edge order, without atomics or an edges-by-width buffer.
template <typename node_t, typename grad_t>
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void reduce_pair_cpu(const at::Tensor& grad, const at::Tensor& p, const at::Tensor& rows,
                     const at::Tensor& cols, at::Tensor& left, at::Tensor& right) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // Preserve the same intermediate rounding as PyTorch's multiply then add.
    constexpr float scale = 0.7071067811865476f;
    const auto count = p.size(0), dim = p.size(1);
    auto nodes = p.accessor<node_t, 2>();
    auto src = rows.accessor<int64_t, 1>(), dst = cols.accessor<int64_t, 1>();
    auto upstream = grad.accessor<grad_t, 2>();
    auto grad_l = left.accessor<node_t, 2>(), grad_r = right.accessor<node_t, 2>();
    at::parallel_for(0, dim, 32, [&](int64_t start, int64_t end) {
        for (int64_t i = 0; i < rows.numel(); ++i) {
            auto r = src[i], c = dst[i];
            TORCH_CHECK_INDEX(r >= -count && r < count && c >= -count && c < count,
                              "node index out of range");
            if (r < 0) r += count;
            if (c < 0) c += count;
            for (auto j = start; j < end; ++j) {
                const float a = nodes[r][j], b = nodes[c][j];
                const float gs = static_cast<node_t>(upstream[i][j]);
                const float gd = static_cast<node_t>(upstream[i][j + dim]);
                const node_t sum = static_cast<node_t>(gs * scale);
                const node_t diff = static_cast<node_t>(gd * scale);
                const float signed_diff = static_cast<float>(diff) * ((a > b) - (a < b));
                grad_l[r][j] += static_cast<node_t>(static_cast<float>(sum) + signed_diff);
                grad_r[c][j] += static_cast<node_t>(static_cast<float>(sum) - signed_diff);
            }
        }
    });
}

at::Tensor symmetric_edges_grad_cpu(const at::Tensor& grad, const at::Tensor& p,
                                    const at::Tensor& rows, const at::Tensor& cols) {
    morph_native::check_edge_endpoints(p, rows, cols);
    TORCH_CHECK(grad.device() == p.device() && grad.dim() == 2 && grad.size(0) == rows.numel() &&
                grad.size(1) >= 2 * p.size(1) && (grad.scalar_type() == at::kFloat ||
                (grad.scalar_type() == at::kBFloat16 && p.scalar_type() == at::kBFloat16)),
                "gradient must match the packed edge feature shape, dtype and device");
    auto left = at::zeros_like(p), right = at::zeros_like(p);
    if (p.scalar_type() == at::kFloat) {
        reduce_pair_cpu<float, float>(grad, p, rows, cols, left, right);
    } else if (grad.scalar_type() == at::kFloat) {
        reduce_pair_cpu<at::BFloat16, float>(grad, p, rows, cols, left, right);
    } else {
        reduce_pair_cpu<at::BFloat16, at::BFloat16>(grad, p, rows, cols, left, right);
    }
    return left.add_(right);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(morph_native, m) {
    m.def("symmetric_edges_grad(Tensor grad, Tensor p, Tensor rows, Tensor cols) -> Tensor");
    m.def("symmetric_edges(Tensor p, Tensor rows, Tensor cols, Tensor edge, Tensor distance) -> Tensor");
}
TORCH_LIBRARY_IMPL(morph_native, CPU, m) {
    m.impl("symmetric_edges_grad", symmetric_edges_grad_cpu);
    m.impl("symmetric_edges", symmetric_edges_cpu);
}
