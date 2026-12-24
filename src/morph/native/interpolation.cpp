#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace {

// Categorical.sample draws a [1, classes] multinomial. Preserve the exact
// order of both categorical and continuous draws, including RNG advancement.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> draw_prior(
    const at::Tensor& atoms, const at::Tensor& charges, const at::Tensor& edges,
    const at::Tensor& triangle, int64_t n) {
  TORCH_CHECK(n >= 2 && n <= INT32_MAX && triangle.device().is_cpu() &&
                  triangle.dim() == 1 && triangle.numel() == n * (n - 1),
              "Invalid prior graph layout");
  auto sample = [](const at::Tensor& probs, int64_t count) {
    TORCH_CHECK(probs.device().is_cpu() && probs.dim() == 1,
                "Expected CPU probability vectors");
    return at::multinomial(probs.unsqueeze(0), count, true).view({-1});
  };
  auto a = sample(atoms, n);
  auto c = sample(charges, n);
  auto x = at::randn({n, 3}, at::kFloat);
  auto upper = sample(edges, triangle.numel() / 2);
  return {x - x.mean(0), a, c, upper.index_select(0, triangle)};
}

// Concatenate insertion indices into the final buffer while shifting
// them into their own (current or inserted) batched index space.
at::Tensor cat_offsets(at::TensorList items, at::IntArrayRef offsets) {
  TORCH_CHECK(items.size() == offsets.size(), "One offset per tensor required");
  int64_t total = 0;
  for (const auto& t : items) {
    TORCH_CHECK(t.device().is_cpu() && t.dim() == 1 && t.scalar_type() == at::kLong &&
                    t.numel() <= INT64_MAX - total, "Expected CPU int64 index vectors");
    total += t.numel();
  }
  auto index = at::empty({total}, at::kLong);
  auto* out = index.data_ptr<int64_t>();
  for (size_t j = 0; j < items.size(); ++j) {
    const auto src = items[j].accessor<int64_t, 1>();
    const auto off = static_cast<uint64_t>(offsets[j]);
    for (int64_t i = 0; i < items[j].numel(); ++i) {
      *out++ = static_cast<int64_t>(off + static_cast<uint64_t>(src[i]));
    }
  }
  return index;
}

// Keep PyTorch's scalar power special cases and clamp order for seeded
// fp32 schedules. Compute both matching pairs of curves in one dispatch.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
smoothstep_rates(const at::Tensor& t, double sub, double del) {
  TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == at::kFloat && t.dim() == 0,
              "Expected scalar CPU float timestep");
  const auto safe = t.clamp_min(1e-7);
  auto eval = [&](double p) {
    auto k = (3 * t.pow(2 * p) - 2 * t.pow(3 * p)).clamp(0., 1.);
    auto dot = (6 * p) * (safe.pow(2 * p - 1) - safe.pow(3 * p - 1));
    return std::make_tuple(k, dot / (1 - k).clamp_min(1e-6));
  };
  return std::tuple_cat(eval(sub), eval(del));
}

// A single pass per vocabulary replaces the separate range, gather and
// missing-category passes. Input labels may be strided or contain no bonds.
at::Tensor map_labels(const at::Tensor& labels, const at::Tensor& table,
                      const char* kind) {
  TORCH_CHECK(labels.device().is_cpu() && table.device().is_cpu() && table.dim() == 1,
              "Expected CPU labels and a one-dimensional token table");
  const auto src = labels.contiguous();
  const auto* ids = src.const_data_ptr<int64_t>();
  const auto mapping = table.accessor<int64_t, 1>();
  auto result = at::empty(labels.sizes(), at::kLong);
  auto* out = result.data_ptr<int64_t>();
  for (int64_t i = 0; i < labels.numel(); ++i) {
    const auto id = ids[i];
    TORCH_CHECK_VALUE(id >= 0 && id < table.numel() && mapping[id] >= 0,
                      "Source ", kind, " labels are absent from the vocabulary");
    out[i] = mapping[id];
  }
  return result;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> decode_tokens(
    const at::Tensor& z, const at::Tensor& edges, const at::Tensor& charges,
    const at::Tensor& atoms, const at::Tensor& bonds, const at::Tensor& charge_map) {
  return {map_labels(z, atoms, "atom"), map_labels(edges, bonds, "bond"),
          map_labels(charges, charge_map, "charge")};
}

// Select the nearest atoms using the same distance and tie order as the
// stable PyTorch sort. Only retained atoms participate in vocabulary checks.
std::tuple<at::Tensor, at::Tensor> pocket_rows(
    const at::Tensor& pos, const std::vector<std::string>& elements,
    const std::vector<std::string>& vocab, int64_t limit) {
  TORCH_CHECK(pos.device().is_cpu() && pos.scalar_type() == at::kFloat &&
                  pos.dim() == 2 && pos.size(1) == 3 && limit >= 0 &&
                  pos.size(0) == static_cast<int64_t>(elements.size()),
              "Expected a CPU float32 position for each pocket element");
  const auto n = pos.size(0);
  const auto k = std::min(n, limit);
  auto rows = at::arange(n, at::kLong);
  auto* order = rows.data_ptr<int64_t>();
  if (k > 0 && k < n) {
    const auto distances = pos.square().sum(1);
    const auto* d = distances.const_data_ptr<float>();
    std::nth_element(order, order + k, order + n, [d](int64_t a, int64_t b) {
      // NaNs sort last in torch.argsort.
      if (std::isnan(d[a]) != std::isnan(d[b])) return std::isnan(d[b]);
      return d[a] < d[b] || (!(d[b] < d[a]) && a < b);
    });
    std::sort(order, order + k);
  }
  auto atoms = at::empty({k}, at::kLong);
  auto* ids = atoms.data_ptr<int64_t>();
  for (int64_t i = 0; i < k; ++i) {
    const auto& symbol = elements[order[i]];
    const auto match = std::find(vocab.rbegin(), vocab.rend(), symbol);
    TORCH_CHECK_VALUE(match != vocab.rend(),
                      "Pocket elements absent from the pocket vocabulary: ", symbol);
    ids[i] = vocab.rend() - match - 1;
  }
  return {rows.narrow(0, 0, k), atoms};
}

// Keep ATen's cdist and argmin (including its tie handling). Invert their
// result in O(insertions + nodes) without sorting or scattering ranks.
std::tuple<at::Tensor, at::Tensor, at::Tensor> insertion_parents(
    const at::Tensor& distances) {
  TORCH_CHECK(distances.device().is_cpu() && distances.dim() == 2 &&
                  distances.size(1) > 0, "Expected nonempty CPU distances");
  auto spawn = distances.argmin(1);
  const auto values = distances.accessor<float, 2>();
  const auto* parents = spawn.const_data_ptr<int64_t>();
  std::vector<int64_t> best(distances.size(1), -1);
  for (int64_t i = 0; i < distances.size(0); ++i) {
    const auto j = parents[i];
    auto& k = best[j];
    // Stable ascending argsort places NaN after finite entries.
    if (k < 0 || values[i][j] < values[k][j] ||
        (std::isnan(values[k][j]) && !std::isnan(values[i][j]))) k = i;
  }
  auto reverse = at::empty({2, distances.size(1)}, at::kLong);
  auto ids = reverse.accessor<int64_t, 2>();
  int64_t count = 0;
  for (int64_t j = 0; j < distances.size(1); ++j) {
    if (best[j] < 0) continue;
    ids[0][count] = j;
    ids[1][count++] = best[j];
  }
  return {spawn, reverse[0].narrow(0, 0, count), reverse[1].narrow(0, 0, count)};
}

// Rates follow the order of retained nodes. Counting parents and comparing
// the token pairs directly avoids atom/edge sized int and boolean temporaries.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
training_rates(const at::Tensor& parents, const at::Tensor& deleted,
               const at::Tensor& present, const at::Tensor& a, const at::Tensor& b,
               const at::Tensor& e, const at::Tensor& f,
               double ins, double del, double sub, double edge) {
  for (const auto* t : {&parents, &deleted, &present, &a, &b, &e, &f}) {
    TORCH_CHECK(t->device().is_cpu() && t->dim() == 1, "Expected CPU vectors");
  }
  const auto n = a.numel();
  TORCH_CHECK(n == b.numel() && n == present.numel() && e.numel() == f.numel(),
              "Inconsistent training labels");
  auto nodes = at::empty({4, n}, at::kFloat);
  auto edges = at::empty({e.numel()}, at::kFloat);
  const auto spawn = parents.accessor<int64_t, 1>();
  const auto keep = present.accessor<int64_t, 1>();
  const auto erase = deleted.accessor<bool, 1>();
  const auto src = a.accessor<int64_t, 1>(), dst = b.accessor<int64_t, 1>();
  const auto left = e.accessor<int64_t, 1>(), right = f.accessor<int64_t, 1>();
  auto rates = nodes.accessor<float, 2>();
  std::vector<int64_t> counts(n);
  for (int64_t i = 0; i < parents.numel(); ++i) {
    TORCH_CHECK_INDEX(spawn[i] >= 0 && spawn[i] < n, "Invalid insertion parent");
    ++counts[spawn[i]];
  }
  for (int64_t i = 0; i < n; ++i) {
    TORCH_CHECK_INDEX(keep[i] >= 0 && keep[i] < deleted.numel(), "Invalid retained node");
    rates[0][i] = static_cast<float>(counts[i]);
    rates[1][i] = rates[0][i] * static_cast<float>(ins);
    rates[2][i] = erase[keep[i]] ? static_cast<float>(del) : 0.f;
    rates[3][i] = (src[i] != dst[i]) * static_cast<float>(sub);
  }
  auto* er = edges.data_ptr<float>();
  for (int64_t i = 0; i < e.numel(); ++i) {
    er[i] = (left[i] != right[i]) * static_cast<float>(edge);
  }
  return {nodes[0], nodes[1], nodes[2], nodes[3], edges};
}

// Write both graph assignments and global endpoints into their final buffers.
// Neighbor lists can be strided views (including transposed edge_index).
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
collate_graph_indices(at::TensorList neighbors, at::IntArrayRef sizes) {
  TORCH_CHECK(neighbors.size() == sizes.size(), "Missing graph sizes");
  const auto limit = std::numeric_limits<int64_t>::max();
  int64_t nodes = 0, edges = 0;
  for (size_t i = 0; i < sizes.size(); ++i) {
    const auto& x = neighbors[i];
    TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == at::kLong &&
                    x.layout() == at::kStrided && x.dim() == 2 && x.size(1) == 2,
                "Expected CPU int64 neighbor lists of shape (E, 2)");
    TORCH_CHECK(sizes[i] >= 0 && sizes[i] <= limit - nodes &&
                    x.size(0) <= limit / 2 - edges, "Invalid graph batch size");
    nodes += sizes[i];
    edges += x.size(0);
  }
  const auto count = static_cast<int64_t>(sizes.size());
  auto index = at::empty({2, edges}, at::kLong);
  auto batch = at::empty({nodes}, at::kLong);
  auto num_nodes = at::empty({count}, at::kLong);
  auto num_edges = at::empty({count}, at::kLong);
  auto* ids = batch.data_ptr<int64_t>();
  auto* dst = index.data_ptr<int64_t>();
  int64_t start = 0, pos = 0;
  for (int64_t i = 0; i < count; ++i) {
    const auto& x = neighbors[i];
    const auto src = x.accessor<int64_t, 2>();
    num_nodes.data_ptr<int64_t>()[i] = sizes[i];
    num_edges.data_ptr<int64_t>()[i] = x.size(0);
    if (sizes[i]) std::fill_n(ids + start, sizes[i], i);
    for (int64_t j = 0; j < x.size(0); ++j, ++pos) {
      const auto a = src[j][0], b = src[j][1];
      TORCH_CHECK(a >= 0 && b >= 0 && a < sizes[i] && b < sizes[i],
                  "Neighbor index outside graph");
      dst[pos] = a + start;
      dst[pos + edges] = b + start;
    }
    start += sizes[i];
  }
  return {index, batch, num_nodes, num_edges};
}

// Only complete row-major graphs with exactly symmetric supervision can
// elide their directed tensors. Preserve custom layouts by declining the
// whole batch on the first mismatch. No edge or rate is quantized.
std::tuple<at::Tensor, at::Tensor> pack_training_pairs(
    const at::Tensor& sizes, const at::Tensor& index, const at::Tensor& current,
    const at::Tensor& target, const at::Tensor& rates) {
  auto skip = []() {
    return std::make_tuple(at::empty({0}, at::kInt), at::empty({0}, at::kLong));
  };
  for (const auto* t : {&sizes, &index, &current, &target, &rates}) {
    if (!t->device().is_cpu() || !t->is_contiguous() || t->dim() != (t == &index ? 2 : 1) ||
        t->scalar_type() != (t == &rates ? at::kFloat : at::kLong)) return skip();
  }
  const auto edges = current.numel(), graphs = sizes.numel();
  if (!edges || edges % 2 || graphs > INT32_MAX / 4 || edges > INT32_MAX / 2 ||
      index.size(0) != 2 || index.size(1) != edges || target.numel() != edges ||
      rates.numel() != edges || rates.requires_grad()) return skip();

  // Three int32 offsets/counts per graph, then two words per pair:
  // two unsigned 16-bit labels and the original FP32 rate bits.
  auto packed = at::empty({graphs * 3 + edges}, at::kInt);
  auto* words = packed.data_ptr<int32_t>();
  const auto* ids = index.const_data_ptr<int64_t>();
  const auto* a = current.const_data_ptr<int64_t>();
  const auto* b = target.const_data_ptr<int64_t>();
  const auto* rate = rates.const_data_ptr<float>();
  std::vector<int64_t> active;
  active.reserve(edges / 4);
  int64_t atom = 0, first = 0;
  for (int64_t g = 0; g < graphs; ++g) {
    const auto n = sizes.const_data_ptr<int64_t>()[g];
    if (n < 0 || n > 4096 || atom + n > INT32_MAX ||
        first + n * (n - 1) > edges) return skip();
    words[g * 3] = atom;
    words[g * 3 + 1] = n;
    words[g * 3 + 2] = first;
    auto* dst = words + 3 * graphs + first;
    for (int64_t i = 0; i < n; ++i) {
      for (int64_t j = i + 1; j < n; ++j) {
        const auto k = first + i * (n - 1) + j - 1;
        const auto rev = first + j * (n - 1) + i;
        if (ids[k] != atom + i || ids[k + edges] != atom + j ||
            ids[rev] != atom + j || ids[rev + edges] != atom + i ||
            a[k] != a[rev] || b[k] != b[rev] ||
            static_cast<uint64_t>(a[k]) > UINT16_MAX ||
            static_cast<uint64_t>(b[k]) > UINT16_MAX ||
            std::memcmp(rate + k, rate + rev, sizeof(float))) return skip();
        const uint32_t labels = a[k] | (static_cast<uint32_t>(b[k]) << 16);
        std::memcpy(dst++, &labels, sizeof(labels));
        std::memcpy(dst++, rate + k, sizeof(float));
        if (rate[k] > 0) active.push_back(k);
      }
    }
    atom += n;
    first += n * (n - 1);
  }
  if (first != edges) return skip();
  return {packed, at::tensor(active, at::kLong)};
}

int64_t pair_count(int64_t n) {
  TORCH_CHECK(n >= 0 && (n == 0 || n <= std::numeric_limits<int64_t>::max() / n),
              "Invalid complete graph size: ", n);
  return n * (n - 1) / 2;
}

// Upper-triangle offsets in the same order as torch.triu_indices(offset=1).
int64_t pair_index(int64_t i, int64_t j, int64_t n) {
  return i * (2 * n - i - 1) / 2 + (j - i - 1);
}

at::Tensor extract_triu_tokens(const at::Tensor& edges, const at::Tensor& tokens,
                               int64_t n) {
  TORCH_CHECK(edges.device().is_cpu() && tokens.device().is_cpu(),
              "Expected CPU inputs");
  TORCH_CHECK(edges.scalar_type() == at::kLong && tokens.scalar_type() == at::kLong,
              "Expected int64 edge indices and tokens");
  TORCH_CHECK(edges.dim() == 2 && edges.size(0) == 2 && tokens.dim() == 1 &&
                  edges.size(1) == tokens.size(0),
              "Expected edge_index [2, E] and tokens [E]");
  auto out = at::zeros({pair_count(n)}, tokens.options());
  const auto index = edges.accessor<int64_t, 2>();
  const auto values = tokens.accessor<int64_t, 1>();
  auto* dest = out.data_ptr<int64_t>();
  for (int64_t edge = 0; edge < tokens.size(0); ++edge) {
    const auto i = index[0][edge];
    const auto j = index[1][edge];
    if (i < j) {
      TORCH_CHECK_INDEX(i >= 0 && j < n, "Upper edge outside graph: ", i, ", ", j);
      dest[pair_index(i, j, n)] = values[edge];
    }
  }
  return out;
}

// Scan the aligned nodes once. Rows stay in the same order as nonzero(), so
// insertion noise is assigned to exactly the same nodes as in PyTorch.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor,
           at::Tensor, at::Tensor, at::Tensor, at::Tensor>
interpolation_rows(const at::Tensor& source_aux, const at::Tensor& target_aux,
                   const at::Tensor& tau_del, const at::Tensor& tau_ins,
                   double t_del, double t_ins) {
  const auto n = source_aux.size(0);
  for (const auto* x : {&source_aux, &target_aux, &tau_del, &tau_ins}) {
    TORCH_CHECK(x->device().is_cpu() && x->layout() == at::kStrided &&
                    x->dim() == 2 && x->size(0) == n && x->size(1) == 1,
                "Expected CPU tensors of shape (N, 1)");
  }
  const auto s = source_aux.accessor<bool, 2>();
  const auto t = target_aux.accessor<bool, 2>();
  const auto td = tau_del.accessor<float, 2>();
  const auto ti = tau_ins.accessor<float, 2>();
  auto masks = at::empty({4, n}, at::kBool);
  auto rows = at::empty({4, n}, at::kLong);
  auto flags = masks.accessor<bool, 2>();
  auto ids = rows.accessor<int64_t, 2>();
  int64_t np = 0, nd = 0, ni = 0, nf = 0;
  for (int64_t i = 0; i < n; ++i) {
    const bool matched = !s[i][0] && !t[i][0];
    const bool del = !s[i][0] && t[i][0] && t_del < td[i][0];
    const bool ins = s[i][0] && !t[i][0];
    const bool added = ins && t_ins > ti[i][0];
    flags[0][i] = matched;
    flags[1][i] = del;
    flags[2][i] = added;
    flags[3][i] = matched || del || added;
    if (flags[3][i]) ids[0][np++] = i;
    if (del) ids[1][nd++] = i;
    if (added) ids[2][ni++] = i;
    if (ins && t_ins <= ti[i][0]) ids[3][nf++] = i;
  }
  return {masks[0], masks[1], masks[2], masks[3],
          rows[0].narrow(0, 0, np), rows[1].narrow(0, 0, nd),
          rows[2].narrow(0, 0, ni), rows[3].narrow(0, 0, nf)};
}

// Freeze deletion-only bonds and enumerate insertion-only bonds in upper-
// triangle order. Bonds joining an insertion and a deletion keep both tokens.
at::Tensor prepare_bond_edits(const at::Tensor& deleted, const at::Tensor& inserted,
                              const at::Tensor& source, at::Tensor target) {
  const auto n = deleted.numel();
  TORCH_CHECK(deleted.device().is_cpu() && inserted.device().is_cpu() &&
                  deleted.scalar_type() == at::kBool && inserted.scalar_type() == at::kBool &&
                  deleted.dim() == 1 && inserted.dim() == 1 && inserted.numel() == n,
              "Expected one boolean insertion and deletion flag per node");
  TORCH_CHECK(source.device().is_cpu() && target.device().is_cpu() &&
                  source.scalar_type() == at::kLong && target.scalar_type() == at::kLong &&
                  source.dim() == 1 && target.dim() == 1 && source.numel() == pair_count(n) &&
                  target.numel() == source.numel(),
              "Expected one source and target token per upper-triangle pair");

  at::assert_no_internal_overlap(target);
  at::assert_no_partial_overlap(target, source);
  const auto del = deleted.accessor<bool, 1>();
  const auto ins = inserted.accessor<bool, 1>();
  const auto src = source.accessor<int64_t, 1>();
  auto dst = target.accessor<int64_t, 1>();
  // Snapshot node roles before mutating target. Both the count and fill use
  // these same flags, including when a caller passes views sharing storage.
  constexpr uint8_t deletion = 1, insertion = 2;
  std::vector<uint8_t> roles(n);
  int64_t eligible = 0, unchanged = 0;
  for (int64_t i = 0; i < n; ++i) {
    roles[i] = (del[i] ? deletion : 0) | (ins[i] ? insertion : 0);
    eligible += !(roles[i] & deletion);
    unchanged += roles[i] == 0;
  }
  auto indices = at::empty({pair_count(eligible) - pair_count(unchanged)}, source.options());
  auto* out = indices.mutable_data_ptr<int64_t>();
  int64_t p = 0;
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t j = i + 1; j < n; ++j, ++p) {
      const auto role = roles[i] | roles[j];
      if (role == deletion) {
        dst[p] = src[p];
      } else if (role == insertion) {
        *out++ = p;
      }
    }
  }
  return indices;
}

using EdgeLayout = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

EdgeLayout interpolation_edges(const at::Tensor& exists, const at::Tensor& current,
                               const at::Tensor& target) {
  TORCH_CHECK(exists.device().is_cpu() && current.device().is_cpu() &&
                  target.device().is_cpu(),
              "Expected CPU inputs");
  TORCH_CHECK(exists.dim() == 1 && exists.scalar_type() == at::kBool,
              "Expected a one-dimensional boolean node mask");
  const auto n = exists.size(0);
  const auto pairs = pair_count(n);
  TORCH_CHECK(current.dim() == 1 && current.scalar_type() == at::kLong &&
                  target.dim() == 1 && target.scalar_type() == at::kLong &&
                  current.size(0) == pairs && target.size(0) == pairs,
              "Expected one int64 token per unordered pair in each state");

  const auto mask = exists.accessor<bool, 1>();
  auto mapping = at::empty({n}, current.options());
  auto* map = mapping.data_ptr<int64_t>();
  std::vector<int64_t> retained;
  retained.reserve(n);
  for (int64_t i = 0; i < n; ++i) {
    map[i] = -1;
    if (mask[i]) {
      map[i] = static_cast<int64_t>(retained.size());
      retained.push_back(i);
    }
  }

  const auto k = static_cast<int64_t>(retained.size());
  const auto num_edges = k * (k - 1);
  auto neighbors = at::empty({num_edges, 2}, current.options());
  auto current_out = at::empty({num_edges}, current.options());
  auto target_out = at::empty({num_edges}, target.options());
  auto* endpoints = neighbors.data_ptr<int64_t>();
  auto* current_tokens = current_out.data_ptr<int64_t>();
  auto* target_tokens = target_out.data_ptr<int64_t>();
  const auto c = current.accessor<int64_t, 1>();
  const auto t = target.accessor<int64_t, 1>();
  for (int64_t src = 0; src < k; ++src) {
    for (int64_t dst = src + 1; dst < k; ++dst) {
      const auto pair = pair_index(retained[src], retained[dst], n);
      // Both directed slots in row-major order with self-loops omitted.
      const auto forward = src * (k - 1) + dst - 1;
      const auto reverse = dst * (k - 1) + src;
      endpoints[2 * forward] = endpoints[2 * reverse + 1] = src;
      endpoints[2 * forward + 1] = endpoints[2 * reverse] = dst;
      current_tokens[forward] = current_tokens[reverse] = c[pair];
      target_tokens[forward] = target_tokens[reverse] = t[pair];
    }
  }
  return {mapping, neighbors, current_out, target_out};
}

// Enumerate only the supervised directed edges, in canonical order. Each
// output row is one property of the corresponding insertion-bond record.
std::tuple<at::Tensor, at::Tensor> insertion_bonds(
    const at::Tensor& future, const at::Tensor& mapping,
    const at::Tensor& spawn, const at::Tensor& target) {
  for (const auto* tensor : {&future, &mapping, &spawn, &target}) {
    TORCH_CHECK(tensor->device().is_cpu() && tensor->scalar_type() == at::kLong &&
                    tensor->dim() == 1,
                "Expected one-dimensional CPU int64 inputs for insertion bonds");
  }
  const auto n = mapping.size(0);
  const auto count = future.size(0);
  TORCH_CHECK(target.size(0) == pair_count(n) && spawn.size(0) == count && count <= n,
              "Inconsistent insertion supervision dimensions");
  const auto future_ids = future.accessor<int64_t, 1>();
  const auto map = mapping.accessor<int64_t, 1>();
  const auto parents = spawn.accessor<int64_t, 1>();
  const auto tokens = target.accessor<int64_t, 1>();
  std::vector<int64_t> retained;
  for (int64_t j = 0; j < n; ++j) {
    if (map[j] >= 0) {
      retained.push_back(j);
    }
  }
  const auto k = static_cast<int64_t>(retained.size());
  for (int64_t i = 0; i < count; ++i) {
    const auto src = future_ids[i];
    TORCH_CHECK_INDEX(src >= 0 && src < n && map[src] < 0 &&
                          (i == 0 || future_ids[i - 1] < src),
                      "Expected ascending future indices disjoint from retained nodes");
  }
  auto to_existing = at::empty({4, count * k}, target.options());
  auto between = at::empty({5, pair_count(count)}, target.options());
  auto a = to_existing.accessor<int64_t, 2>();
  auto b = between.accessor<int64_t, 2>();
  int64_t existing_edge = 0, inserted_edge = 0;
  for (int64_t i = 0; i < count; ++i) {
    const auto src = future_ids[i];
    for (const auto dst : retained) {
      a[0][existing_edge] = parents[i];
      a[1][existing_edge] = map[dst];
      a[2][existing_edge] = i;
      a[3][existing_edge++] = tokens[pair_index(std::min(src, dst), std::max(src, dst), n)];
    }
    for (int64_t j = i + 1; j < count; ++j) {
      b[0][inserted_edge] = parents[i];
      b[1][inserted_edge] = parents[j];
      b[2][inserted_edge] = i;
      b[3][inserted_edge] = j;
      b[4][inserted_edge++] = tokens[pair_index(src, future_ids[j], n)];
    }
  }
  return {to_existing, between};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(morph_native, m) {
  m.def("draw_prior(Tensor atoms, Tensor charges, Tensor edges, Tensor triangle, int n) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def("cat_offsets(Tensor[] items, int[] offsets) -> Tensor");
  m.def("smoothstep_rates(Tensor t, float sub, float deletion) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("decode_tokens(Tensor z, Tensor e, Tensor c, Tensor atoms, "
        "Tensor bonds, Tensor charges) -> (Tensor, Tensor, Tensor)");
  m.def("pocket_rows(Tensor pos, str[] elements, str[] vocab, int limit) "
        "-> (Tensor, Tensor)");
  m.def("insertion_parents(Tensor distances) -> (Tensor, Tensor, Tensor)");
  m.def("training_rates(Tensor parents, Tensor deleted, Tensor present, Tensor a, "
        "Tensor b, Tensor e, Tensor f, float ins, float del_rate, float sub, "
        "float edge) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("pack_training_pairs(Tensor sizes, Tensor index, Tensor current, "
        "Tensor target, Tensor rates) -> (Tensor, Tensor)");
  m.def("interpolation_rows(Tensor source_aux, Tensor target_aux, Tensor tau_del, "
        "Tensor tau_ins, float t_del, float t_ins) -> "
        "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("collate_graph_indices(Tensor[] neighbors, int[] sizes) -> "
        "(Tensor, Tensor, Tensor, Tensor)");
  m.def("extract_triu_tokens(Tensor edge_index, Tensor tokens, int num_nodes) -> Tensor");
  m.def("prepare_bond_edits(Tensor deleted, Tensor inserted, Tensor source, Tensor(a!) target) -> Tensor");
  m.def("interpolation_edges(Tensor exists, Tensor current, Tensor target) -> "
        "(Tensor, Tensor, Tensor, Tensor)");
  m.def("insertion_bonds(Tensor future, Tensor mapping, Tensor spawn, Tensor target) -> "
        "(Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(morph_native, CPU, m) {
  m.impl("draw_prior", draw_prior);
  m.impl("cat_offsets", cat_offsets);
  m.impl("smoothstep_rates", smoothstep_rates);
  m.impl("decode_tokens", decode_tokens);
  m.impl("pocket_rows", pocket_rows);
  m.impl("insertion_parents", insertion_parents);
  m.impl("training_rates", training_rates);
  m.impl("pack_training_pairs", pack_training_pairs);
  m.impl("interpolation_rows", interpolation_rows);
  m.impl("collate_graph_indices", collate_graph_indices);
  m.impl("extract_triu_tokens", extract_triu_tokens);
  m.impl("prepare_bond_edits", prepare_bond_edits);
  m.impl("interpolation_edges", interpolation_edges);
  m.impl("insertion_bonds", insertion_bonds);
}
