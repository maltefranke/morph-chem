#pragma once

#include <ATen/ATen.h>

namespace morph_native {

inline void check_pair_bias(const at::Tensor& bias, const at::Tensor& scale) {
    TORCH_CHECK(bias.layout() == at::kStrided && scale.layout() == at::kStrided &&
                bias.dim() == 4 && scale.dim() == 1 && bias.size(1) == scale.numel(),
                "expected bias [batch, heads, rows, cols] and matching scale [heads]");
    TORCH_CHECK(bias.is_contiguous() && scale.is_contiguous(),
                "bias and scale must be contiguous");
    TORCH_CHECK(bias.device() == scale.device() && bias.scalar_type() == scale.scalar_type(),
                "bias and scale must have the same device and dtype");
    TORCH_CHECK(bias.scalar_type() == at::kFloat || bias.scalar_type() == at::kBFloat16,
                "pair-bias scaling supports float32 and bfloat16");
}

inline void check_pair_bias_grad(const at::Tensor& grad, const at::Tensor& bias) {
    TORCH_CHECK(grad.layout() == at::kStrided && grad.sizes() == bias.sizes() &&
                grad.device() == bias.device() && grad.scalar_type() == bias.scalar_type(),
                "gradient must match the bias shape, dtype, and device");
}

}  // namespace morph_native
