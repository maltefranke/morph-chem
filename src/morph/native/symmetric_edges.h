#pragma once

#include <ATen/ATen.h>

#include <cmath>

namespace morph_native {

inline void check_edge_endpoints(const at::Tensor& p, const at::Tensor& rows,
                                 const at::Tensor& cols) {
    TORCH_CHECK(p.dim() == 2 && p.is_contiguous() &&
                (p.scalar_type() == at::kFloat || p.scalar_type() == at::kBFloat16),
                "node features must be a contiguous float32 or bfloat16 matrix");
    for (const auto& index : {rows, cols}) {
        TORCH_CHECK(index.dim() == 1 && index.scalar_type() == at::kLong &&
                    index.device() == p.device(), "expected int64 edge indices on the node device");
    }
    TORCH_CHECK(rows.numel() == cols.numel(), "edge index lengths must match");
}

inline at::Tensor allocate_edge_features(const at::Tensor& p, const at::Tensor& rows,
                                          const at::Tensor& cols, const at::Tensor& edge,
                                          const at::Tensor& distance) {
    check_edge_endpoints(p, rows, cols);
    for (const auto& features : {edge, distance}) {
        TORCH_CHECK(features.dim() == 2 && features.size(0) == rows.numel() &&
                    features.device() == p.device() &&
                    (features.scalar_type() == at::kFloat || features.scalar_type() == at::kBFloat16),
                    "edge and distance features must be float32 or bfloat16 matrices aligned to edges");
    }
    const auto attributes = c10::promoteTypes(edge.scalar_type(), distance.scalar_type());
    const auto width = 2 * p.size(1) + edge.size(1) + distance.size(1);
    return at::empty({rows.numel(), width}, p.options().dtype(c10::promoteTypes(p.scalar_type(), attributes)));
}

// Round each pair operation in the node dtype, as in the separate PyTorch ops.
template <typename node_t, typename output_t>
C10_HOST_DEVICE inline void write_pair(node_t left, node_t right, output_t& sum, output_t& diff) {
    constexpr float scale = 0.7071067811865476f;
    const float a = left, b = right;
    const float s = static_cast<node_t>(a + b);
    const float d = static_cast<node_t>(a - b);
    sum = static_cast<node_t>(s * scale);
    diff = static_cast<node_t>(::fabsf(d) * scale);
}

}  // namespace morph_native
