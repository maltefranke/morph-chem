#include <ATen/ATen.h>
#include <torch/library.h>

#include <tuple>
#include <vector>

namespace {

// Keep the same covariance, SVD and matrix shapes as rigid_alignment.
// In particular, this permits reflections and transforms every padded row.
at::Tensor fit_points(const at::Tensor& x, const at::Tensor& y,
                      const at::Tensor& rows, const at::Tensor& cols) {
  TORCH_CHECK(x.device().is_cpu() && y.device().is_cpu() &&
                  rows.device().is_cpu() && cols.device().is_cpu() &&
                  x.dim() == 2 && y.dim() == 2 && x.size(1) == y.size(1) &&
                  rows.dim() == 1 && rows.numel() == cols.numel() && cols.dim() == 1,
              "Invalid coordinate assignment");
  auto a = x.index_select(0, rows);
  auto b = y.index_select(0, cols);
  auto am = a.mean(0, true), bm = b.mean(0, true);
  auto [u, singular, v] = at::svd((a - am).t().mm(b - bm));
  auto rot = v.mm(u.t());
  auto translation = bm - rot.mm(am.t()).t();
  return x.mm(rot.t()) + translation;
}

// On ordinary molecules auxiliary flags come entirely from the assignment.
// Find the real matches for Kabsch and discard dummy-dummy pairs in one pass.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
aligned_points(const at::Tensor& x, const at::Tensor& y, const at::Tensor& rows,
               const at::Tensor& cols) {
  TORCH_CHECK(x.device().is_cpu() && y.device().is_cpu() &&
                  rows.device().is_cpu() && cols.device().is_cpu() &&
                  x.dim() == 2 && y.dim() == 2 && x.size(1) == y.size(1) &&
                  rows.dim() == 1 && cols.dim() == 1 && cols.numel() == rows.numel(),
              "Invalid padded coordinate assignment");
  const auto n = x.size(0), m = y.size(0), size = rows.numel();
  auto idx = at::empty({4, size}, at::kLong);
  auto flags = at::empty({2, size, 1}, at::kBool);
  const auto r = rows.accessor<int64_t, 1>(), c = cols.accessor<int64_t, 1>();
  auto out = idx.accessor<int64_t, 2>();
  auto aux = flags.accessor<bool, 3>();
  auto xi = at::empty({size}, at::kLong);
  auto* padded = xi.data_ptr<int64_t>();
  int64_t count = 0, matched = 0;
  for (int64_t i = 0; i < size; ++i) {
    TORCH_CHECK_INDEX(r[i] >= 0 && r[i] < n + m && c[i] >= 0 && c[i] < n + m,
                      "Invalid padded atom index");
    padded[i] = std::min(r[i], n);
    if (r[i] >= n && c[i] >= m) continue;
    out[0][count] = i;
    out[1][count] = std::min(c[i], m);
    aux[0][count][0] = r[i] >= n;
    aux[1][count][0] = c[i] >= m;
    ++count;
    if (r[i] < n && c[i] < m) {
      out[2][matched] = i;
      out[3][matched++] = c[i];
    }
  }
  auto selected = idx[0].narrow(0, 0, count);
  auto source = at::cat({x, x.new_zeros({1, x.size(1)})}).index_select(0, xi);
  if (matched) {
    source = fit_points(source, y, idx[2].narrow(0, 0, matched),
                        idx[3].narrow(0, 0, matched));
  }
  auto target = at::cat({y, y.new_zeros({1, y.size(1)})})
                    .index_select(0, idx[1].narrow(0, 0, count));
  return {rows.index_select(0, selected), cols.index_select(0, selected),
          flags[0].narrow(0, 0, count), flags[1].narrow(0, 0, count),
          source.index_select(0, selected), target};
}

// Write the broadcast subtraction in contiguous (source, target, xyz) order.
// NumPy performs the same reduction on this buffer as on its broadcast result.
at::Tensor coordinate_differences(const at::Tensor& source, const at::Tensor& target) {
  TORCH_CHECK(source.device().is_cpu() && target.device().is_cpu() &&
                  source.dim() == 2 && target.dim() == 2 && source.size(1) == 3 &&
                  target.size(1) == 3 && source.is_contiguous() && target.is_contiguous() &&
                  source.scalar_type() == target.scalar_type(),
              "Expected two contiguous CPU coordinate matrices with three columns and matching dtype");
  auto out = at::empty({source.size(0), target.size(0), 3}, source.options());
  AT_DISPATCH_FLOATING_TYPES(source.scalar_type(), "coordinate_differences", [&] {
    const auto* src = source.const_data_ptr<scalar_t>();
    const auto* dst = target.const_data_ptr<scalar_t>();
    auto* diff = out.mutable_data_ptr<scalar_t>();
    for (int64_t i = 0; i < source.size(0); ++i) {
      for (int64_t j = 0; j < target.size(0); ++j) {
        for (int k = 0; k < 3; ++k) {
          *diff++ = src[3 * i + k] - dst[3 * j + k];
        }
      }
    }
  });
  return out;
}

// The assignment contains real nodes followed by dummy slots in arbitrary
// order. Gather both categorical fields and invert the permutation once.
std::tuple<at::Tensor, at::Tensor, at::Tensor> align_tokens(
    const at::Tensor& atoms, const at::Tensor& charges, const at::Tensor& edges,
    const at::Tensor& order, int64_t slots) {
  for (const auto* tensor : {&atoms, &charges, &edges, &order}) {
    TORCH_CHECK(tensor->device().is_cpu() && tensor->scalar_type() == at::kLong,
                "Expected CPU int64 graph indices and tokens");
  }
  const auto n = atoms.numel();
  TORCH_CHECK(atoms.dim() == 1 && charges.sizes() == atoms.sizes() &&
                  edges.dim() == 2 && edges.size(1) == 2 && order.dim() == 1 &&
                  slots >= n, "Invalid graph alignment shapes");
  auto aligned_atoms = at::empty_like(order, at::MemoryFormat::Contiguous);
  auto aligned_charges = at::empty_like(order, at::MemoryFormat::Contiguous);
  auto neighbors = at::empty(edges.sizes(), edges.options());
  const auto a = atoms.accessor<int64_t, 1>();
  const auto c = charges.accessor<int64_t, 1>();
  const auto permutation = order.accessor<int64_t, 1>();
  auto* out_a = aligned_atoms.data_ptr<int64_t>();
  auto* out_c = aligned_charges.data_ptr<int64_t>();
  std::vector<int64_t> inverse(n, -1);
  for (int64_t i = 0; i < order.numel(); ++i) {
    const auto row = permutation[i];
    TORCH_CHECK_INDEX(row >= 0 && row < slots, "Invalid assignment slot");
    if (row < n) {
      inverse[row] = i;
      out_a[i] = a[row];
      out_c[i] = c[row];
    } else {
      out_a[i] = out_c[i] = 0;
    }
  }
  const auto endpoints = edges.accessor<int64_t, 2>();
  auto* out = neighbors.data_ptr<int64_t>();
  for (int64_t i = 0; i < edges.size(0); ++i) {
    for (int j = 0; j < 2; ++j) {
      const auto index = endpoints[i][j];
      TORCH_CHECK_INDEX(index >= 0 && index < n, "Edge endpoint outside graph");
      *out++ = inverse[index];
    }
  }
  return {aligned_atoms, aligned_charges, neighbors};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(morph_native, m) {
  m.def("fit_points(Tensor x, Tensor y, Tensor rows, Tensor cols) -> Tensor");
  m.def("aligned_points(Tensor x, Tensor y, Tensor rows, Tensor cols) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("align_tokens(Tensor atoms, Tensor charges, Tensor edges, Tensor order, int slots) -> (Tensor, Tensor, Tensor)");
  m.def("coordinate_differences(Tensor source, Tensor target) -> Tensor");
}

TORCH_LIBRARY_IMPL(morph_native, CPU, m) {
  m.impl("fit_points", fit_points);
  m.impl("aligned_points", aligned_points);
  m.impl("align_tokens", align_tokens);
  m.impl("coordinate_differences", coordinate_differences);
}
