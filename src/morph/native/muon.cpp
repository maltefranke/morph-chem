#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <torch/library.h>

#if defined(__APPLE__) && defined(__aarch64__)
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <limits>
#endif

#include <utility>

namespace {

// BLAS consumes FP32. Round the contiguous result buffer in place rather than
// allocating a BF16 tensor and widening it into a second FP32 allocation.
void round_bfloat16_(at::Tensor& matrix) {
    float* data = matrix.data_ptr<float>();
    at::parallel_for(0, matrix.numel(), 32768, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            data[i] = static_cast<float>(at::BFloat16(data[i]));
        }
    });
}

void rounded_gram(const at::Tensor& x, at::Tensor& gram) {
#if defined(__APPLE__) && defined(__aarch64__)
    const auto n = x.size(0), k = x.size(1);
    const bool row_major = x.is_contiguous();
    // Accelerate's symmetric rank-k kernel reduces the work on large regular
    // matrices. Keep small or irregular layouts on the original GEMM path.
    if (n >= 256 && n % 64 == 0 && k > 0 && k % 64 == 0 &&
        n <= std::numeric_limits<int>::max() && k <= std::numeric_limits<int>::max() &&
        (row_major || x.t().is_contiguous())) {
        float* data = gram.data_ptr<float>();
        cblas_ssyrk(CblasRowMajor, CblasUpper, row_major ? CblasNoTrans : CblasTrans,
                    n, k, 1.0f, x.const_data_ptr<float>(), row_major ? k : n,
                    0.0f, data, n);
        // Copy each rounded upper tile to its transpose while both fit in cache.
        constexpr int64_t tile = 32;
        for (int64_t i = 0; i < n; i += tile) {
            for (int64_t j = i; j < n; j += tile) {
                for (int64_t row = i; row < i + tile; ++row) {
                    for (int64_t col = std::max(row, j); col < j + tile; ++col) {
                        const float value = static_cast<float>(at::BFloat16(data[row * n + col]));
                        data[row * n + col] = value;
                        data[col * n + row] = value;
                    }
                }
            }
        }
        return;
    }
#endif
    at::mm_out(gram, x, x.t());
    round_bfloat16_(gram);
}

// Each matrix operand has the same BF16 values as the corresponding Muon
// intermediate. FP32 addmm keeps the residual and coefficient inside the GEMM
// before rounding, matching the placement of Torch 2.9's BF16 addmm calls.
at::Tensor muon_iterations(const at::Tensor& normalized, at::ArrayRef<double> abc,
                           int64_t steps) {
    TORCH_CHECK(normalized.device().is_cpu() && normalized.layout() == at::kStrided &&
                    normalized.dim() == 2 && normalized.scalar_type() == at::kBFloat16,
                "Expected a normalized BF16 CPU matrix");
    TORCH_CHECK(abc.size() == 3 && steps < 100,
                "Expected three Newton-Schulz coefficients and fewer than 100 iterations");
    if (steps <= 0) {
        return normalized.clone();
    }
    // An outer autocast context must not change the precision of these GEMMs.
    c10::impl::ExcludeDispatchKeyGuard no_autocast(c10::DispatchKey::AutocastCPU);
    auto x = normalized.to(at::kFloat);
    auto gram = at::empty({x.size(0), x.size(0)}, x.options());
    auto gram_update = at::empty_like(gram);
    auto update = at::empty(x.sizes(), x.options());
    for (int64_t i = 0; i < steps; ++i) {
        rounded_gram(x, gram);
        at::addmm_out(gram_update, gram, gram, gram, abc[1], abc[2]);
        round_bfloat16_(gram_update);
        at::addmm_out(update, x, gram_update, x, abc[0]);
        if (i + 1 < steps) {
            round_bfloat16_(update);
            std::swap(x, update);
            // A tall parameter initially supplies a transposed input. Subsequent
            // addmm destinations must have the original contiguous output layout.
            if (!update.is_contiguous()) {
                update = at::empty_like(x);
            }
        }
    }
    return update.to(at::kBFloat16);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(morph_native, m) {
    m.def("muon_iterations(Tensor normalized, float[] coefficients, int steps) -> Tensor");
}

TORCH_LIBRARY_IMPL(morph_native, CPU, m) {
    m.impl("muon_iterations", muon_iterations);
}
