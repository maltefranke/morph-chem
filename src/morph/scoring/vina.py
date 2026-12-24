"""MolCRAFT-protocol pose scoring; intentionally independent of Torch."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Contrib.SA_Score import sascorer

DEPENDENCIES = (
    "vina",
    "meeko",
    "pdb2pqr",
    "autodocktools-py3",
    "rdkit",
    "posebusters",
    "gemmi",
    "numpy",
    "scipy",
)


def versions():
    """Record the actual scientific environment, including the ADT commit."""
    return {name: importlib.metadata.version(name) for name in DEPENDENCIES}


def prepare_receptor(pdb, cache):
    """PDB2PQR AMBER followed by ADT; no fallback to a different protocol."""
    import AutoDockTools  # noqa: PLC0415 (optional worker dependency)

    pdb, cache = Path(pdb), Path(cache)
    identity = {
        "pdb_sha256": hashlib.sha256(pdb.read_bytes()).hexdigest(),
        "method": "pdb2pqr_adt",
        "versions": versions(),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / f"{key}.pdbqt"
    if output.is_file() and output.stat().st_size:
        return output
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        pqr = Path(tmp) / "receptor.pqr"
        prepared = Path(tmp) / "receptor.pdbqt"
        script = Path(AutoDockTools.__path__[0]) / "Utilities24/prepare_receptor4.py"
        commands = (
            [sys.executable, "-m", "pdb2pqr", "--ff=AMBER", str(pdb), str(pqr)],
            [sys.executable, str(script), "-r", str(pqr), "-o", str(prepared)],
        )
        logs = []
        for command in commands:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=1800, check=False
            )
            logs.append(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError(
                    f"Receptor preparation failed: {command[1]}\n{logs[-1][-3000:]}"
                )
        if not prepared.is_file() or not prepared.stat().st_size:
            raise RuntimeError("Receptor preparation produced no PDBQT")
        prepared.replace(output)
        output.with_suffix(".log").write_text("\n".join(logs))
        output.with_suffix(".json").write_text(json.dumps(identity, indent=2) + "\n")
    return output


def valid_molecule(mol):
    """Benchmark validity definition: sanitizable, nonempty and connected."""
    if mol is None or not mol.GetNumAtoms():
        return False
    try:
        copy = Chem.Mol(mol)
        Chem.SanitizeMol(copy)
        return len(Chem.GetMolFrags(copy)) == 1
    except (ValueError, RuntimeError):
        return False


def properties(mol):
    """Keep the benchmark SA normalization AND its three-decimal rounding."""
    copy = Chem.Mol(mol)
    Chem.SanitizeMol(copy)
    sa = sascorer.calculateScore(Chem.MolFromSmiles(Chem.MolToSmiles(copy)))
    logp = Crippen.MolLogP(copy)
    rules = (
        Descriptors.ExactMolWt(copy) < 500,
        Lipinski.NumHDonors(copy) <= 5,
        Lipinski.NumHAcceptors(copy) <= 10,
        -2 <= logp <= 5,
        rdMolDescriptors.CalcNumRotatableBonds(copy) <= 10,
    )
    return {
        "qed": QED.qed(copy),
        "sa": sa,
        "sa_norm": round((10 - sa) / 9, 3),
        "logp": logp,
        "lipinski": int(sum(rules)),
    }


def ligand_pdbqt(mol):
    """Add hydrogens to a copy; never embed, relax or move heavy atoms."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy  # noqa: PLC0415

    copy = Chem.Mol(mol)
    Chem.SanitizeMol(copy)
    copy = Chem.AddHs(copy, addCoords=True)
    setups = MoleculePreparation().prepare(copy)
    text, ok, error = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise ValueError(f"Meeko ligand preparation failed: {error}")
    return text


def pairwise_diversity(mols):
    """RDKFingerprint Tanimoto distance, as the benchmark defines it (not ECFP)."""
    if len(mols) < 2:
        return np.zeros(len(mols))
    fps = [
        Chem.RDKFingerprint(Chem.MolFromSmiles(Chem.MolToSmiles(mol))) for mol in mols
    ]
    return np.asarray(
        [
            1 - (sum(DataStructs.BulkTanimotoSimilarity(fp, fps)) - 1) / (len(fps) - 1)
            for fp in fps
        ]
    )


def geometry_counts(report):
    """Primitive gate; absent/NaN measurements fail, absent primitives pass."""
    required = {
        "number_valid_bonds",
        "number_bonds",
        "number_valid_angles",
        "number_angles",
        "number_clashes",
    }
    if missing := required - set(report.keys()):
        raise RuntimeError(f"Missing PoseBusters primitive counts: {sorted(missing)}")
    result = {}
    for label in ("bonds", "angles"):
        num = float(report[f"number_valid_{label}"])
        den = float(report[f"number_{label}"])
        result[f"frac_{label}"] = (
            (min(1.0, max(0.0, num / den)) if den > 0 else 1.0)
            if np.isfinite([num, den]).all() and den >= 0
            else 0.0
        )
    clash = float(report["number_clashes"])
    result["n_clashes"] = clash if np.isfinite(clash) and clash >= 0 else None
    return result


class PocketScorer:
    """One CPU oracle with cached fixed-box maps for RL and canonical eval boxes."""

    def __init__(self, receptor_pdbqt, center, *, receptor=None, seed=42):
        from posebusters import PoseBusters  # noqa: PLC0415

        self.receptor_pdbqt = str(receptor_pdbqt)
        self.receptor = str(receptor) if receptor else None
        self.center = np.asarray(center, dtype=float)
        if self.center.shape != (3,) or not np.isfinite(self.center).all():
            raise ValueError("A finite receptor-frame center is required")
        self.seed = seed
        self._fixed = None
        self._geometry = PoseBusters(config="mol_fast", max_workers=0)
        self._dock = {}

    def _engine(self):
        from vina import Vina  # noqa: PLC0415 (optional worker dependency)

        engine = Vina(sf_name="vina", cpu=1, verbosity=0, seed=self.seed)
        engine.set_receptor(self.receptor_pdbqt)
        return engine

    def energies(self, mol, *, protocol, minimize=False):
        """Score the original pose, then optionally minimize a Vina-owned copy."""
        text = ligand_pdbqt(mol)
        if protocol == "reward_fixed30":
            if self._fixed is None:
                self._fixed = self._engine()
                # BEFORE any ligand: compute all atom-type maps, including types
                # not present in the first generated molecule.
                self._fixed.compute_vina_maps(
                    center=self.center.tolist(), box_size=[30.0] * 3
                )
            engine = self._fixed
            engine.set_ligand_from_string(text)
        elif protocol == "molcraft":
            pos = mol.GetConformer().GetPositions()
            center = (pos.max(0) + pos.min(0)) / 2
            size = pos.max(0) - pos.min(0) + 5.0
            engine = self._engine()
            engine.set_ligand_from_string(text)
            engine.compute_vina_maps(center=center.tolist(), box_size=size.tolist())
        else:
            raise ValueError(f"Unknown scoring protocol: {protocol}")
        score = float(engine.score()[0])
        minimum = float(engine.optimize()[0]) if minimize else None
        if not np.isfinite(score) or (minimize and not np.isfinite(minimum)):
            raise ValueError("Vina returned a nonfinite energy")
        return {"vina_score": score, "vina_min": minimum}

    def measure(
        self,
        mol,
        *,
        protocol="molcraft",
        minimize=True,
        reward_gate=False,
        posebusters=False,
        internal_energy=False,
    ):
        """Return one record for every attempt, with explicit failure status."""
        if protocol not in {"molcraft", "reward_fixed30"}:
            raise ValueError(f"Unknown scoring protocol: {protocol}")
        row = {
            "valid": valid_molecule(mol),
            "status": "invalid",
            "vina_score": None,
            "vina_min": None,
            "frac_bonds": 0.0,
            "frac_angles": 0.0,
            "n_clashes": None,
            "heavy_atoms": mol.GetNumHeavyAtoms() if mol is not None else 0,
        }
        if not row["valid"]:
            return row
        try:
            row.update(properties(mol))
        except (ValueError, RuntimeError, ZeroDivisionError) as exc:
            row.update(status="properties_failed", error=str(exc))
            return row
        report = self._geometry.bust([mol], None, None, full_report=True)
        if len(report) != 1:
            raise RuntimeError("PoseBusters changed the attempt count")
        row.update(geometry_counts(report.iloc[0]))
        row["geometry_gate"] = (
            row["frac_bonds"] == 1 and row["frac_angles"] == 1 and row["n_clashes"] == 0
        )
        if posebusters:
            import posebusters as pb_package  # noqa: PLC0415
            from posebusters import PoseBusters  # noqa: PLC0415
            from yaml import safe_load  # noqa: PLC0415

            if self.receptor is None:
                raise ValueError("Full-pose checks require the original receptor PDB")
            if internal_energy not in self._dock:
                config = safe_load(
                    (Path(pb_package.__file__).parent / "config/dock.yml").read_text()
                )
                config["modules"] = [
                    item
                    for item in config["modules"]
                    if item.get("chosen_binary_test_output")
                    and (internal_energy or item.get("function") != "energy_ratio")
                ]
                self._dock[internal_energy] = PoseBusters(config=config, max_workers=0)
            prepared = Chem.Mol(mol)
            Chem.SanitizeMol(prepared)
            prepared = Chem.AddHs(prepared, addCoords=True)
            checks = (
                self._dock[internal_energy]
                .bust([prepared], None, self.receptor)
                .iloc[0]
            )
            row["pb_checks"] = {
                key: bool(value) if not np.isnan(value) else False
                for key, value in checks.items()
            }
            row["pb_valid"] = all(
                value
                for key, value in row["pb_checks"].items()
                if key != "internal_energy"
            )
            row["internal_energy_evaluated"] = "internal_energy" in row["pb_checks"]
        if reward_gate and not row["geometry_gate"]:
            row["status"] = "geometry_failed"
            return row
        try:
            row.update(self.energies(mol, protocol=protocol, minimize=minimize))
            row["status"] = "ok"
        except (ValueError, RuntimeError, IndexError, TypeError) as exc:
            # Vina reports unsupported PDBQT atom types (e.g. B) as TypeError.
            # Keep the failed attempt without aborting its batch.
            row["status"] = "scoring_failed"
            row["error"] = str(exc)
        return row
