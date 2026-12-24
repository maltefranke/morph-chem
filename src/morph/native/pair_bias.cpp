#include "pair_bias.h"

#include <ATen/Parallel.h>
#include <torch/library.h>

#include <cmath>
#include <limits>
#include <numeric>

namespace {

// A plane contains the row-major attention matrix for one graph and head.
template <typename scalar_t>
void scale_cpu(const at::Tensor& bias, const at::Tensor& scale, at::Tensor& out) {
    const auto* input = bias.const_data_ptr<scalar_t>();
    const auto* factors = scale.const_data_ptr<scalar_t>();
    auto* output = out.data_ptr<scalar_t>();
    const auto heads = bias.size(1);
    const auto pairs = bias.size(2) * bias.size(3);
    at::parallel_for(0, bias.size(0) * heads, 1, [&](int64_t begin, int64_t end) {
        for (auto plane = begin; plane < end; ++plane) {
            const float factor = factors[plane % heads];
            const auto offset = plane * pairs;
            for (int64_t i = 0; i < pairs; ++i) {
                const float x = input[offset + i];
                output[offset + i] = std::isfinite(x) ? x * factor
                                                      : -std::numeric_limits<float>::infinity();
            }
        }
    });
}

at::Tensor scale_pair_bias_cpu(const at::Tensor& bias, const at::Tensor& scale) {
    morph_native::check_pair_bias(bias, scale);
    auto out = at::empty_like(bias);
    if (bias.numel()) {
        if (bias.scalar_type() == at::kFloat) {
            scale_cpu<float>(bias, scale, out);
        } else {
            scale_cpu<at::BFloat16>(bias, scale, out);
        }
    }
    return out;
}

template <typename scalar_t>
float backward_row(const scalar_t* input, const scalar_t* grad, scalar_t* out,
                   int64_t count, int64_t stride, float factor) {
    // Independent accumulators let the compiler vectorize both outputs without
    // enabling fast-math (nonfinite padding must remain detectable).
    constexpr int lanes = 8;
    float sums[lanes] = {};
    auto accumulate = [&](int lane, int64_t col) {
        const float x = input[col];
        const float g = grad[col * stride];
        const bool valid = std::isfinite(x);
        out[col] = valid ? g * factor : 0.0f;
        // Eager PyTorch rounds each BF16 product before summing.
        sums[lane] += valid ? static_cast<float>(static_cast<scalar_t>(x * g)) : 0.0f;
    };
    int64_t col = 0;
    for (; col + lanes <= count; col += lanes) {
        for (int lane = 0; lane < lanes; ++lane) {
            accumulate(lane, col + lane);
        }
    }
    for (; col < count; ++col) {
        accumulate(0, col);
    }
    return std::accumulate(sums, sums + lanes, 0.0f);
}

template <typename scalar_t>
void backward_cpu(const at::Tensor& grad, const at::Tensor& bias, const at::Tensor& scale,
                  at::Tensor& grad_bias, at::Tensor& partials) {
    const auto* input = bias.const_data_ptr<scalar_t>();
    const auto* factors = scale.const_data_ptr<scalar_t>();
    const auto* upstream = grad.const_data_ptr<scalar_t>();
    auto* output = grad_bias.data_ptr<scalar_t>();
    auto* sums = partials.data_ptr<float>();
    const auto heads = bias.size(1), rows = bias.size(2), cols = bias.size(3);
    const auto gs = grad.strides();
    at::parallel_for(0, bias.size(0) * heads, 1, [&](int64_t begin, int64_t end) {
        for (auto plane = begin; plane < end; ++plane) {
            const auto head = plane % heads;
            const float factor = factors[head];
            const auto* grad_plane = upstream + plane / heads * gs[0] + head * gs[1];
            const auto offset = plane * rows * cols;
            float total = 0.0f;
            if (gs[2] == cols && gs[3] == 1) {
                total = backward_row(input + offset, grad_plane, output + offset,
                                     rows * cols, 1, factor);
            } else {
                for (int64_t row = 0; row < rows; ++row) {
                    const auto row_offset = offset + row * cols;
                    total += backward_row(input + row_offset, grad_plane + row * gs[2],
                                          output + row_offset, cols, gs[3], factor);
                }
            }
            sums[plane] = total;
        }
    });
}

using Grads = std::tuple<at::Tensor, at::Tensor>;

Grads scale_pair_bias_backward_cpu(const at::Tensor& grad, const at::Tensor& bias,
                                   const at::Tensor& scale) {
    morph_native::check_pair_bias(bias, scale);
    morph_native::check_pair_bias_grad(grad, bias);
    auto grad_bias = at::empty_like(bias);
    if (!bias.numel()) {
        return {grad_bias, at::zeros_like(scale)};
    }
    auto partials = at::empty({bias.size(0), bias.size(1)}, bias.options().dtype(at::kFloat));
    if (bias.scalar_type() == at::kFloat) {
        backward_cpu<float>(grad, bias, scale, grad_bias, partials);
    } else {
        backward_cpu<at::BFloat16>(grad, bias, scale, grad_bias, partials);
    }
    return {grad_bias, partials.sum(0).to(scale.scalar_type())};
}

at::Tensor scale_pair_bias_meta(const at::Tensor& bias, const at::Tensor&) {
    return at::empty_like(bias);
}

Grads scale_pair_bias_backward_meta(const at::Tensor&, const at::Tensor& bias,
                                    const at::Tensor& scale) {
    return {at::empty_like(bias), at::empty_like(scale)};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(morph_native, m) {
    m.def("scale_pair_bias(Tensor bias, Tensor scale) -> Tensor");
    m.def("scale_pair_bias_backward(Tensor grad, Tensor bias, Tensor scale) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(morph_native, CPU, m) {
    m.impl("scale_pair_bias", scale_pair_bias_cpu);
    m.impl("scale_pair_bias_backward", scale_pair_bias_backward_cpu);
}
TORCH_LIBRARY_IMPL(morph_native, Meta, m) {
    m.impl("scale_pair_bias", scale_pair_bias_meta);
    m.impl("scale_pair_bias_backward", scale_pair_bias_backward_meta);
}
