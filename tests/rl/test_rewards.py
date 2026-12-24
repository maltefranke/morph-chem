"""QM9 size, validity and rolling canonical-SMILES diversity rewards."""

from types import SimpleNamespace

import pytest
import torch
from rdkit import Chem

from morph.dataset.core.atomic_data import ChemBatch, batch_from_flat
from morph.dataset.core.representation import Representation
from morph.dataset.core.vocab import Vocab
from morph.rl.rewards import build_reward, common
from morph.rl.rewards.diversity import ScaffoldBucketMemory


def _methane():
    edge_index = torch.stack(torch.where(~torch.eye(5, dtype=torch.bool)))
    bonds = ((edge_index[0] == 0) | (edge_index[1] == 0)).long()
    return batch_from_flat(
        torch.zeros(5, 3),
        torch.tensor([0, 1, 1, 1, 1]),
        torch.zeros(5, dtype=torch.long),
        bonds,
        edge_index,
        torch.zeros(5, dtype=torch.long),
        num_graphs=1,
    ).to_data_list()[0]


def test_size_counts_explicit_hydrogens_and_gates_invalid_molecules(monkeypatch):
    methane = _methane()
    invalid = methane.clone()
    invalid.edge_types.zero_()
    batch = ChemBatch.from_data_list([methane, methane.clone(), invalid])
    module = SimpleNamespace(
        vocab=Vocab(["C", "H"], ["<NO_BOND>", "1"], ["0"]), allow_charged=False
    )
    config = {
        "name": "n_atoms",
        "wrappers": {
            "validity_gate": {"enabled": True},
            "scaffold_diversity": {
                "enabled": True,
                "bucket_size": 1,
                "penalty": 0.5,
                "diversity_bucket": "canonical_smiles",
                "window_batches": 1,
            },
        },
    }
    reward = build_reward(config, Representation.MOLECULE)
    calls = []
    original = common.sanitized_mol_is_valid

    def checked(mol, **kwargs):
        calls.append(mol)
        return original(mol, **kwargs)

    monkeypatch.setattr(common, "sanitized_mol_is_valid", checked)
    trajectory = SimpleNamespace(mol_final=batch)
    values, info = reward(module, trajectory)
    assert len(calls) == 3
    assert not hasattr(trajectory, "_reward_mols")
    torch.testing.assert_close(values.sort().values, torch.tensor([0.0, 2.5, 5.0]))
    assert info["p_valid"] == pytest.approx(2 / 3)
    values, _ = reward(module, trajectory)
    assert len(calls) == 6
    torch.testing.assert_close(values, torch.tensor([2.5, 2.5, 0.0]))
    with pytest.raises(ValueError, match="support"):
        build_reward(config, Representation.POINTCLOUD)


@pytest.mark.parametrize("no_bond", [0, 1])
def test_batched_ligands_preserve_charge_bond_order_and_empty_rows(no_bond):
    edges = ["<NO_BOND>", "1", "2"]
    edges[no_bond], edges[0] = edges[0], edges[no_bond]
    vocab = Vocab(["C", "O", "N"], edges, ["0", "1"])
    batch = batch_from_flat(
        torch.arange(12, dtype=torch.float32).view(4, 3),
        torch.tensor([2, 0, 0, 1]),
        torch.tensor([1, 0, 0, 0]),
        torch.tensor([2, 2, edges.index("1"), edges.index("1")]),
        torch.tensor([[2, 3, 1, 2], [3, 2, 2, 1]]),
        torch.tensor([0, 2, 2, 2]),
        num_graphs=4,
    )
    controls = [graph.to_rdkit(vocab) for graph in batch.to_data_list()]
    assert controls[1] is controls[3] is None
    assert controls[0] is not None
    assert controls[2] is not None
    if no_bond == 0:
        # Splitting every protein into per-graph objects is unnecessary for a reward.
        batch.contexts["pocket"] = SimpleNamespace()
    results = list(common._ligands(batch, vocab))
    for allow_charged in (True, False):
        module = SimpleNamespace(vocab=vocab, allow_charged=allow_charged)
        trajectory = SimpleNamespace(mol_final=batch)
        flags = [ok for _, ok in common._iter_valid_mols(module, trajectory)]
        assert flags == [
            common.mol_is_valid(mol, allow_charged=allow_charged) for mol in controls
        ]
    for result, expected in zip(results, controls, strict=True):
        if expected is None:
            assert result is None
        else:
            assert Chem.MolToSmiles(result) == Chem.MolToSmiles(expected)
            torch.testing.assert_close(
                result.GetConformer().GetPositions(),
                expected.GetConformer().GetPositions(),
            )


def test_diversity_memory_expires_committed_batches():
    memory = ScaffoldBucketMemory(window_batches=2)
    memory.commit_batch({"C": 2})
    memory.commit_batch({"N": 1})
    assert memory.total_seen("C") == 2
    memory.commit_batch({})
    assert memory.total_seen("C") == 0
    assert memory.total_seen("N") == 1
