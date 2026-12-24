import numpy as np
import torch

from morph.dataset.core.atomic_data import ChemAtomicData
from morph.flow_matching.assignment import (
    _align_and_filter,
    distance_and_class_based_assignment,
    partial_optimal_transport_single,
)


def _is_real_match(distance: float, target_type: int = 0) -> bool:
    rows, cols = distance_and_class_based_assignment(
        x0=np.array([[0.0, 0.0, 0.0]]),
        x1=np.array([[distance, 0.0, 0.0]]),
        a0=np.array([0]),
        a1=np.array([target_type]),
    )
    return bool(((rows == 0) & (cols == 0)).any())


def test_partial_ot_uses_delete_insert_beyond_3p5_angstrom():
    assert _is_real_match(3.49)
    assert not _is_real_match(3.51)


def test_partial_ot_cutoff_also_applies_to_substitutions():
    assert _is_real_match(3.49, target_type=1)
    assert not _is_real_match(3.51, target_type=1)


def test_partial_ot_preserves_inputs_and_graph_fields():
    source = ChemAtomicData(
        positions=torch.tensor([[0.0, 0, 0], [1.0, 0, 0]]),
        atom_types=torch.tensor([0, 1]),
        charge_types=torch.tensor([1, 1]),
        neighbor_list=torch.tensor([[0, 1], [1, 0]]),
        edge_types=torch.tensor([2, 2]),
    )
    target = ChemAtomicData(
        positions=torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0]]),
        atom_types=torch.tensor([0, 1, 2]),
        charge_types=torch.tensor([1, 1, 1]),
        neighbor_list=torch.tensor([[0, 1], [1, 0], [0, 2], [2, 0]]),
        edge_types=torch.tensor([2, 2, 1, 1]),
    )
    source_before, target_before = source.clone(), target.clone()

    aligned_source, aligned_target = partial_optimal_transport_single(
        source,
        target,
        c_sub=0,
        c_ins=5,
        c_del=5,
        optimal_transport="none",
        pre_align_iters=0,
    )

    assert torch.equal(source.positions, source_before.positions)
    assert torch.equal(target.positions, target_before.positions)
    assert aligned_source.num_nodes == aligned_target.num_nodes == 3
    assert aligned_source.is_auxiliary.squeeze(-1).tolist() == [False, False, True]
    assert not aligned_target.is_auxiliary.any()
    assert torch.equal(aligned_source.neighbor_list, source.neighbor_list)
    assert torch.equal(aligned_source.edge_types, source.edge_types)


def test_filter_alignment_pads_node_fields_and_keeps_edge_order():
    # Forced scaffold pairs can appear in any order. Node 1 on each side is
    # already auxiliary, and the source-only and target-only rows need padding.
    source = ChemAtomicData(
        positions=torch.arange(9.0).reshape(3, 3),
        atom_types=torch.arange(3),
        is_auxiliary=torch.tensor([[False], [True], [False]]),
        neighbor_list=torch.tensor([[0, 2], [2, 0]]),
        edge_types=torch.tensor([7, 8]),
        extra={"f": torch.randn(3, 2, requires_grad=True), "e": torch.tensor([9, 10])},
        node_extra_keys=["f"],
        edge_extra_keys=["e"],
    )
    target = ChemAtomicData(
        positions=source.positions + 10,
        atom_types=torch.arange(3) + 3,
        is_auxiliary=torch.tensor([False, True, False]),
    )
    a, b = _align_and_filter(
        source, target, [2, 1, 4, 0, 3, 5], [2, 1, 0, 5, 3, 4], "none"
    )
    torch.testing.assert_close(a.atom_types, torch.tensor([2, 0, 0]))
    torch.testing.assert_close(b.atom_types, torch.tensor([5, 3, 0]))
    torch.testing.assert_close(a.is_auxiliary, torch.tensor([[False], [True], [False]]))
    torch.testing.assert_close(b.is_auxiliary, torch.tensor([False, False, True]))
    torch.testing.assert_close(a.neighbor_list, torch.tensor([[2, 0], [0, 2]]))
    torch.testing.assert_close(a.edge_types, source.edge_types)
    torch.testing.assert_close(a.extra["e"], source.extra["e"])
    torch.testing.assert_close(
        a.extra["f"],
        torch.stack((source.extra["f"][2], torch.zeros(2), source.extra["f"][0])),
    )
    assert a.extra["e"].data_ptr() != source.extra["e"].data_ptr()
    a.extra["f"].sum().backward()
    torch.testing.assert_close(
        source.extra["f"].grad, torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    )


def test_equivariant_alignment_without_real_matches():
    source = ChemAtomicData(
        positions=torch.randn(2, 3), atom_types=torch.tensor([2, 3])
    )
    target = ChemAtomicData(positions=torch.randn(1, 3), atom_types=torch.tensor([1]))
    # Both source atoms are deleted and the only target atom is inserted.
    a, b = _align_and_filter(source, target, [0, 1, 2], [1, 2, 0], "equivariant")
    torch.testing.assert_close(
        a.positions, torch.cat((source.positions, torch.zeros(1, 3)))
    )
    torch.testing.assert_close(
        b.positions, torch.cat((torch.zeros(2, 3), target.positions))
    )
    torch.testing.assert_close(a.is_auxiliary[:, 0], torch.tensor([False, False, True]))
    torch.testing.assert_close(b.is_auxiliary[:, 0], torch.tensor([True, True, False]))
