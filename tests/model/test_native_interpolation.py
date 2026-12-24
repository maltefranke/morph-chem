"""Parity of the compiled worker kernels with the training interpolation path."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import morph.flow_matching.assignment as assignment
import morph.flow_matching.interpolation as interpolation
import morph.flow_matching.prior as prior
from morph.flow_matching.prior import sample_prior_graph
from morph.flow_matching.schedules import SmoothstepSchedule
from morph.utils.graph_math import complete_graph_layout

from ._helpers import _noise_consistency_setup

pytestmark = pytest.mark.skipif(
    not interpolation.cpu_enabled(), reason="requires MORPH_NATIVE=cpu or cuda"
)


@pytest.mark.parametrize("flags", [[], [True], [False] * 5, [True, False, True, True]])
def test_interpolation_edges_compact_in_directed_order(flags):
    n = len(flags)
    edge_index, _, _, full_to_triu = complete_graph_layout(n)
    mask = torch.tensor(flags, dtype=torch.bool).repeat_interleave(2)[::2]
    current = torch.arange(n * (n - 1))[::2]
    target = current.flip(0)
    mapping, neighbors, selected = interpolation.existing_graph_layout(mask, edge_index)
    expected = (
        mapping,
        neighbors,
        current[full_to_triu][selected],
        target[full_to_triu][selected],
    )
    result = torch.ops.morph_native.interpolation_edges(mask, current, target)
    torch.testing.assert_close(result, expected)
    assert result[1].is_contiguous()


@pytest.mark.parametrize("size", [0, 1, 41, 112])
def test_interpolation_rows_match_masking(monkeypatch, size):
    torch.manual_seed(173)
    src, dst = torch.rand(size, 2).lt(0.5).split(1, dim=1)
    t = torch.tensor(0.5)
    # Non-contiguous draws including ties on either side of the thresholds.
    delete, insert = (torch.randint(0, 3, (size, 2)) / 2).split(1, dim=1)
    inputs = src, dst, delete, insert, t, t
    actual = interpolation._interpolation_rows(*inputs)
    monkeypatch.setattr(interpolation, "cpu_enabled", lambda: False)
    torch.testing.assert_close(actual, interpolation._interpolation_rows(*inputs))


def test_align_tokens_strided_inputs_and_dummy_slots():
    atoms = torch.arange(10, 16)[::2]
    charges = torch.arange(6)[1::2]
    edges = torch.tensor([[0, 2, 1], [2, 1, 0]]).T
    order = torch.tensor([2, 0, 4, 0, 0, 0, 3])[::2]
    actual = torch.ops.morph_native.align_tokens(atoms, charges, edges, order, 5)
    # Slots 4 and 3 are padding. Unmatched node 1 has no new index.
    expected = (
        torch.tensor([14, 0, 10, 0]),
        torch.tensor([5, 0, 1, 0]),
        torch.tensor([[2, 0], [0, -1], [-1, 2]]),
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(IndexError, match="slot"):
        torch.ops.morph_native.align_tokens(atoms, charges, edges, order, 4)
    with pytest.raises(IndexError, match="endpoint"):
        torch.ops.morph_native.align_tokens(atoms, charges, edges - 1, order, 5)


def test_extract_triu_sparse_strided(monkeypatch):
    # Includes lower edges, a diagonal, shuffled upper edges and missing pairs.
    edges = torch.tensor([[2, 0], [1, 3], [1, 1], [0, 3], [0, 2]]).T
    tokens = torch.arange(10)[1::2]
    _, rows, _, _ = complete_graph_layout(4)
    monkeypatch.setattr(interpolation, "cpu_enabled", lambda: False)
    expected = interpolation.Interpolator._extract_triu_feats(edges, tokens, 4, rows)
    torch.testing.assert_close(
        torch.ops.morph_native.extract_triu_tokens(edges, tokens, 4), expected
    )
    with pytest.raises(IndexError, match="outside graph"):
        torch.ops.morph_native.extract_triu_tokens(edges, tokens, 3)


def test_insertion_bond_order_with_absent_nodes():
    edges, _, _, full = complete_graph_layout(9)
    # 0, 3, 8 no longer exist; the others are present or future insertions.
    mapping = torch.tensor([-1, 1, -1, -1, 2, -1, 0, -1, -1])
    future = torch.tensor([2, 5, 7])
    parents = torch.tensor([1, 0, 0])
    tokens = torch.arange(72)[::2]
    target = SimpleNamespace(
        device=edges.device, neighbor_list=edges.T, edge_types=tokens[full]
    )
    expected = interpolation.Interpolator._insertion_bonds(
        target, future, mapping, parents
    )
    existing, between = torch.ops.morph_native.insertion_bonds(
        future, mapping, parents, tokens
    )
    torch.testing.assert_close(existing.unbind(), tuple(asdict(expected[0]).values()))
    torch.testing.assert_close(between.unbind(), tuple(asdict(expected[1]).values()))


def test_seeded_training_interpolation_native_parity(monkeypatch):
    prior, interpolator, _ = _noise_consistency_setup()
    torch.manual_seed(938)
    source = sample_prior_graph(prior, n_atoms=23)
    target = sample_prior_graph(prior, n_atoms=24)

    def run(enabled):
        monkeypatch.setattr(assignment, "cpu_enabled", lambda: enabled)
        monkeypatch.setattr(interpolation, "cpu_enabled", lambda: enabled)
        torch.manual_seed(554)
        current, endpoint, insertions = interpolator.interpolate_single(
            source.clone(), target.clone(), 0.4
        )
        return (
            [
                (g.x, g.a, g.c, g.edge_index, g.e, g.is_auxiliary, g.extra)
                for g in (current, endpoint)
            ],
            asdict(insertions),
            torch.random.get_rng_state(),
        )

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("squared", [False, True])
def test_assignment_cost_exact(monkeypatch, dtype, squared):
    rng = np.random.default_rng(831)
    src = rng.normal(size=(48, 3)).astype(dtype)
    dst = rng.normal(size=(30, 3)).astype(dtype)
    # Identical coordinates exercise exact ties passed to the Hungarian solver.
    src[:2] = dst[0]
    a = assignment._pairwise_cost(src, dst, squared)
    monkeypatch.setattr(assignment, "cpu_enabled", lambda: False)
    np.testing.assert_array_equal(a, assignment._pairwise_cost(src, dst, squared))


@pytest.mark.parametrize(
    "roles", [[], [0], [0, 0, 0], [1, 1, 1], [2, 2, 2], [0, 1, 2, 1, 0, 2], [3, 2, 0]]
)
def test_bond_edit_targets_and_draw_order(roles):
    roles = torch.tensor(roles, dtype=torch.long)
    n = len(roles)
    rows, cols = torch.triu_indices(n, n, offset=1)
    deleted = ((roles & 1) != 0).repeat_interleave(2)[::2]
    inserted = ((roles & 2) != 0).repeat_interleave(2)[::2]
    source = torch.arange(rows.numel() * 2)[::2]
    target_storage = -(torch.arange(rows.numel() * 2) + 1)
    expected_storage = target_storage.clone()
    has_del = deleted[rows] | deleted[cols]
    has_ins = inserted[rows] | inserted[cols]
    changed = has_del & ~has_ins
    expected_storage[::2][changed] = source[changed]
    indices = torch.ops.morph_native.prepare_bond_edits(
        deleted, inserted, source, target_storage[::2]
    )
    torch.testing.assert_close(indices, (has_ins & ~has_del).nonzero(as_tuple=True)[0])
    torch.testing.assert_close(target_storage, expected_storage)
    torch.testing.assert_close(source, torch.arange(0, rows.numel() * 2, 2))


@pytest.mark.parametrize(
    "n_source,n_target,t", [(2, 45, 0.0), (63, 17, 0.25), (64, 64, 0.99999)]
)
def test_worker_draws_alignment_and_targets_are_exact(
    n_source, n_target, t, monkeypatch
):
    empirical, interpolator, _ = _noise_consistency_setup()
    interpolator.sub_schedule = interpolator.sub_e_schedule = SmoothstepSchedule(1.5)
    interpolator.ins_schedule = interpolator.del_schedule = SmoothstepSchedule(0.8)
    interpolator.include_prior_context = True

    def run(enabled):
        for module in (prior, assignment, interpolation):
            monkeypatch.setattr(module, "cpu_enabled", lambda: enabled)
        torch.manual_seed(147)
        a = sample_prior_graph(empirical, n_atoms=n_source)
        b = sample_prior_graph(empirical, n_atoms=n_target)
        current, target, ins = interpolator.interpolate_single(a, b, t)
        return (
            [
                (g.x, g.a, g.c, g.edge_index, g.e, g.is_auxiliary, g.extra)
                for g in (a, b, current, target, current.contexts["prior"])
            ],
            asdict(ins),
            torch.random.get_rng_state(),
        )

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


def test_native_vocabulary_mapping_and_unknown_labels():
    labels = torch.tensor([2, 1, 0, 1])[::2]
    table = torch.tensor([7, -1, 5])
    inputs = [labels, labels[:0], labels, table, table, table]
    expected = torch.tensor([5, 7])
    op = torch.ops.morph_native.decode_tokens
    torch.testing.assert_close(op(*inputs), (expected, labels[:0], expected))
    for field, kind in enumerate(("atom", "bond", "charge")):
        for invalid in (-1, 1, 3):
            args = inputs.copy()
            args[field] = torch.tensor([invalid])
            with pytest.raises(ValueError, match=f"Source {kind} labels"):
                op(*args)


def test_native_insertion_ties_and_offsets():
    dist = torch.tensor(
        [[1.0, 3.0, 1.0], [1.0, 3.0, 4.0], [4.0, 2.0, 1.0], [3.0, 2.0, 0.0]]
    )
    spawn, node, parent = torch.ops.morph_native.insertion_parents(dist)
    torch.testing.assert_close(spawn, torch.tensor([0, 0, 2, 2]))
    torch.testing.assert_close(node, torch.tensor([0, 2]))
    torch.testing.assert_close(parent, torch.tensor([0, 3]))
    parts, offsets = [parent[:0], node, spawn[::2]], [0, 11, 14]
    actual = torch.ops.morph_native.cat_offsets(parts, offsets)
    torch.testing.assert_close(actual, torch.cat([node + 11, spawn[::2] + 14]))


def test_native_alignment_without_matches():
    src = torch.tensor([[1.0, 2.0, 3.0]])
    dst = torch.tensor([[9.0, 10.0, 11.0]])
    order = torch.arange(2)
    i, j, a, b, x, y = torch.ops.morph_native.aligned_points(
        src, dst, order, order.flip(0)
    )
    torch.testing.assert_close((i, j), (order, order.flip(0)))
    torch.testing.assert_close(a, torch.tensor([[False], [True]]))
    torch.testing.assert_close(b, ~a)
    torch.testing.assert_close(x, torch.cat([src, torch.zeros_like(src)]))
    torch.testing.assert_close(y, torch.cat([torch.zeros_like(dst), dst]))
    with pytest.raises(IndexError, match="atom index"):
        torch.ops.morph_native.aligned_points(src, dst, order, order + 1)
