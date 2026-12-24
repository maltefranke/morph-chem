"""Reward parity and failure/transport regressions for pocket scoring."""

import base64
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem, DataStructs

from morph.scoring.client import ScoringClient, encode_molecule
from morph.scoring.rank import gaussian_rank, rank_rewards
from morph.scoring.vina import geometry_counts, properties


def _fixture():
    smiles = ["CCO", "CCC", "c1ccccc1", "CC(=O)O", "CCN", "C1CCCCC1", "CCCl", "CCO"]
    mols = [Chem.MolFromSmiles(value) for value in smiles]
    scores = [-4, -5, -6, -3, -2, -2, None, -2]
    rows = []
    for i, mol in enumerate(mols):
        rows.append(
            {
                "valid": True,
                "geometry_gate": i < 4 or i == 6,
                "status": "ok"
                if i < 4
                else "scoring_failed"
                if i == 6
                else "geometry_failed",
                "vina_score": scores[i],
                "heavy_atoms": mol.GetNumHeavyAtoms(),
                "frac_bonds": [1, 1, 1, 1, 0.8, 0.2, 1, 1][i],
                "frac_angles": 1,
                **properties(mol),
            }
        )
    return rows, mols


def test_reward_matches_frozen_reference_outputs():
    """Values obtained by running the old make_vina_pocket_rank_reward itself."""
    rows, mols = _fixture()
    actual, _ = rank_rewards(rows, mols, 8)
    expected = [
        -0.2615050971508026,
        0.36198320984840393,
        0.3497462272644043,
        -0.4502243101596832,
        -1.0989419221878052,
        -1.128355622291565,
        -1.0600545406341553,
        -1.0600545406341553,
    ]
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)
    assert max(actual[4:]) < min(actual[:4])


def test_groups_do_not_change_each_others_ranks_or_diversity():
    rows, mols = _fixture()
    first, _ = rank_rewards(rows, mols, 8)
    other = [{**row, "vina_score": -100, "qed": 0.9} for row in rows]
    combined, _ = rank_rewards(rows + other, mols + list(reversed(mols)), 8)
    np.testing.assert_array_equal(first, combined[:8])


@pytest.mark.parametrize("groups", [1, 2])
def test_selection_similarity_uses_only_gated_survivors(groups):
    rows, mols = _fixture()
    rows, mols = rows * groups, mols * groups
    _, metrics = rank_rewards(rows, mols, 8)
    fingerprints = [
        Chem.RDKFingerprint(mol)
        for row, mol in zip(rows, mols, strict=True)
        if row["status"] == "ok" and row["valid"] and row["geometry_gate"]
    ]
    similarities = [
        DataStructs.TanimotoSimilarity(a, b)
        for i, a in enumerate(fingerprints)
        for b in fingerprints[i + 1 :]
    ]
    assert metrics["diversity/mean_pairwise_tanimoto"] == pytest.approx(
        np.mean(similarities)
    )
    assert metrics["vina_mean_valid"] == -4.5
    assert metrics["gate/pass_fraction"] == 0.5


def test_all_failures_keep_geometry_direction_and_all_ties_are_inert():
    rows, mols = _fixture()
    failed = [{**row, "status": "geometry_failed"} for row in rows]
    rewards, metrics = rank_rewards(failed, mols, 8)
    assert np.isfinite(rewards).all()
    assert metrics["gate_fraction"] == 0
    assert "diversity/mean_pairwise_tanimoto" not in metrics
    assert rewards[5] < rewards[4] < rewards[0]
    tied, _ = rank_rewards([rows[0]] * 8, [mols[0]] * 8, 8)
    np.testing.assert_array_equal(tied, np.zeros(8))
    np.testing.assert_array_equal(gaussian_rank([3, 3, 3]), np.zeros(3))


def test_single_survivor_stays_above_failures():
    rows, mols = _fixture()
    rows = [rows[0]] + [{**row, "status": "geometry_failed"} for row in rows[1:]]
    rewards, metrics = rank_rewards(rows, mols, 8)
    assert metrics["diversity/mean_pairwise_tanimoto"] == 1
    assert rewards[0] == 0
    assert max(rewards[1:]) < 0
    with pytest.raises(ValueError, match="complete"):
        rank_rewards(rows, mols, 3)
    with pytest.raises(ValueError, match="finite"):
        gaussian_rank([float("nan")])


def test_primitive_report_distinguishes_absent_from_unmeasured_geometry():
    row = pd.Series(
        {
            "number_bonds": 0,
            "number_valid_bonds": 0,
            "number_angles": 0,
            "number_valid_angles": 0,
            "number_clashes": 0,
        }
    )
    assert geometry_counts(row) == {"frac_bonds": 1, "frac_angles": 1, "n_clashes": 0}
    row["number_valid_bonds"] = np.nan
    row["number_clashes"] = np.nan
    assert geometry_counts(row) == {
        "frac_bonds": 0,
        "frac_angles": 1,
        "n_clashes": None,
    }
    with pytest.raises(RuntimeError, match="Missing"):
        geometry_counts({})


def test_transport_preserves_double_precision_coordinates():
    mol = Chem.MolFromSmiles("CO")
    conf = Chem.Conformer(2)
    conf.SetAtomPosition(0, (123.123456789, -32.987654321, 0.00000012345))
    conf.SetAtomPosition(1, (124.123456789, -31.987654321, 0.12345678901))
    mol.AddConformer(conf)
    decoded = Chem.Mol(base64.b64decode(encode_molecule(mol)))
    np.testing.assert_array_equal(
        decoded.GetConformer().GetPositions(), conf.GetPositions()
    )


def test_pinned_worker_reference_and_failure_denominators():
    python = os.environ.get("MORPH_SCORING_PYTHON")
    if not python:
        pytest.skip("Set MORPH_SCORING_PYTHON for the real Vina integration check")
    root = Path("data/crossdocked_benchmark").resolve()
    record = json.loads((root / "manifest.json").read_text())["pockets"][8]
    mol = next(iter(Chem.SDMolSupplier(str(root / record["reference"]))))
    before = mol.GetConformer().GetPositions().copy()
    config = {
        "center": record["lig_center"],
        "receptor_pdbqt": str(root / record["prepared_receptor"]),
        "receptor": str(root / record["receptor"]),
    }
    with ScoringClient(python, config) as client:
        rows = client.score([mol, None, Chem.MolFromSmiles("C.C")], minimize=False)[
            "rows"
        ]
        assert len(rows) == 3
        assert rows[0]["status"] == "ok"
        assert rows[0]["vina_score"] == pytest.approx(-4.401, abs=0.001)
        assert [row["status"] for row in rows[1:]] == ["invalid", "invalid"]
        dock = client.score([mol], minimize=False, posebusters=True)["rows"][0]
        assert dock["pb_valid"]
        assert not dock["internal_energy_evaluated"]
        assert "internal_energy" not in dock["pb_checks"]
        first = client.score([mol], protocol="reward_fixed30", minimize=False)["rows"][
            0
        ]
        again = client.score([mol], protocol="reward_fixed30", minimize=False)["rows"][
            0
        ]
        assert first["vina_score"] == again["vina_score"]
        ranked = client.score(
            [mol, mol, None, None],
            group_size=4,
            protocol="reward_fixed30",
            minimize=False,
            reward_gate=True,
        )
        assert ranked["metrics"]["gate/pass_fraction"] == 0.5
        assert ranked["metrics"]["vina_mean_valid"] == first["vina_score"]
        assert ranked["metrics"]["diversity/mean_pairwise_tanimoto"] == 1
        assert len(ranked["rewards"]) == 4
        selenium = Chem.MolFromSmiles("CC[Se]CC")
        conformer = Chem.Conformer(selenium.GetNumAtoms())
        for i in range(selenium.GetNumAtoms()):
            conformer.SetAtomPosition(
                i, [record["lig_center"][0] + i * 1.5, *record["lig_center"][1:]]
            )
        selenium.AddConformer(conformer)
        failed = client.score([selenium], minimize=False)["rows"][0]
        assert failed["status"] == "scoring_failed"
        assert "Meeko" in failed["error"]
        boron = Chem.MolFromSmiles("CB(O)O")
        conformer = Chem.Conformer(boron.GetNumAtoms())
        for i in range(boron.GetNumAtoms()):
            conformer.SetAtomPosition(
                i, [record["lig_center"][0] + i * 1.5, *record["lig_center"][1:]]
            )
        boron.AddConformer(conformer)
        for protocol in ("molcraft", "reward_fixed30"):
            recovered = client.score([boron, mol], protocol=protocol, minimize=False)[
                "rows"
            ]
            assert len(recovered) == 2
            assert recovered[0]["valid"]
            assert recovered[0]["status"] == "scoring_failed"
            assert "Atom type B" in recovered[0]["error"]
            assert recovered[1]["status"] == "ok"
    assert client.process.poll() is not None
    np.testing.assert_array_equal(before, mol.GetConformer().GetPositions())
