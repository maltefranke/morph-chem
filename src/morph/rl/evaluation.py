"""Fixed-seed checkpoint evaluation through ordinary production sampling."""

from __future__ import annotations

import json
from copy import deepcopy
from math import isfinite
from pathlib import Path
from statistics import fmean

from rdkit import Chem, rdBase

from morph.inference.generate import final_mol, sample_module_batches
from morph.utils.metrics.chemistry import Diversity


def summarize_attempts(records):
    """Count every attempted graph, including invalid and empty outputs."""
    if not records:
        raise ValueError("Evaluation requires at least one attempt")
    valid = [row for row in records if row["valid"]]
    identities = [row["smiles"] for row in valid if row["smiles"] is not None]
    return {
        "n_attempts": len(records),
        "n_valid": len(valid),
        "validity": len(valid) / len(records),
        "n_atoms_mean": fmean(row["n_atoms"] for row in records),
        "n_atoms_max": max(row["n_atoms"] for row in records),
        "n_atoms_mean_valid": fmean(row["n_atoms"] for row in valid) if valid else None,
        "n_atoms_max_valid": max(row["n_atoms"] for row in valid) if valid else None,
        "validity_gated_size_mean": sum(row["n_atoms"] for row in valid) / len(records),
        "cap_count": sum(row["at_cap"] for row in records),
        "cap_fraction": sum(row["at_cap"] for row in records) / len(records),
        "valid_cap_count": sum(row["at_cap"] for row in valid),
        "n_unique_valid": len(set(identities)),
        "unique_fraction_valid": len(set(identities)) / len(valid) if valid else None,
    }


def evaluate_policy(
    module, model_cfg, *, checkpoint, output_dir, n_mols_per_seed, seeds, batch_size
):
    """Save per-attempt counts and valid SDFs; report raw and valid-only size.

    Uses the production predict path without RL exploration callbacks or reward
    memory. Diversity is ECFP6 distance among valid molecules, averaged over
    seeds, and is explicitly separate from the training diversity penalty.
    """
    seeds = [int(seed) for seed in seeds]
    if n_mols_per_seed < 1 or batch_size < 1 or not seeds:
        raise ValueError("Positive evaluation sizes and at least one seed are required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation seeds must be distinct")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = deepcopy(model_cfg)
    cfg.trainer.trainer.accelerator = "gpu" if module.device.type == "cuda" else "cpu"
    cfg.trainer.trainer.precision = "32-true"
    cfg.trainer.trainer.enable_progress_bar = False
    all_records, per_seed = [], []
    for seed in seeds:
        records = []
        diversity = Diversity(sync_on_compute=False)
        with Chem.SDWriter(str(output_dir / f"seed_{seed}_valid.sdf")) as writer:

            def consume(
                trajectories,
                validity,
                *,
                records=records,
                diversity=diversity,
                seed=seed,
                writer=writer,
            ):
                for trajectory, valid in zip(trajectories, validity, strict=True):
                    frame = trajectory[-1]
                    n_atoms = int(frame.x.shape[0])
                    smiles = None
                    if valid:
                        mol = final_mol(trajectory, module.vocab)
                        if mol is None:
                            raise RuntimeError(
                                "Valid prediction could not be converted"
                            )
                        identity = Chem.RemoveHs(Chem.Mol(mol))
                        Chem.RemoveStereochemistry(identity)
                        smiles = Chem.MolToSmiles(identity, canonical=True)
                        diversity.update([mol])
                        mol.SetIntProp("attempt_index", len(records))
                        mol.SetIntProp("seed", seed)
                        writer.write(mol)
                    records.append(
                        {
                            "seed": seed,
                            "attempt_index": len(records),
                            "n_atoms": n_atoms,
                            "valid": bool(valid),
                            "at_cap": n_atoms >= module.integrator.max_atoms,
                            "smiles": smiles,
                        }
                    )

            with rdBase.BlockLogs():
                sample_module_batches(
                    module,
                    cfg,
                    consume,
                    n_mols=n_mols_per_seed,
                    batch_size=batch_size,
                    seed=seed,
                )
        metrics = summarize_attempts(records)
        distance = float(diversity.compute()) if len(diversity.fps) >= 2 else None
        metrics["diversity_ecfp6_valid"] = (
            distance if distance is not None and isfinite(distance) else None
        )
        metrics["n_diversity_fingerprints"] = len(diversity.fps)
        per_seed.append({"seed": seed, **metrics})
        all_records.extend(records)
        (output_dir / f"seed_{seed}.json").write_text(
            json.dumps(
                {"metrics": metrics, "attempts": records}, indent=2, allow_nan=False
            )
            + "\n"
        )
        print(f"[eval] seed={seed} {json.dumps(metrics)}", flush=True)
    summary = summarize_attempts(all_records)
    distances = [
        row["diversity_ecfp6_valid"]
        for row in per_seed
        if row["diversity_ecfp6_valid"] is not None
    ]
    summary["diversity_ecfp6_valid_seed_mean"] = fmean(distances) if distances else None
    report = {
        "checkpoint": str(Path(checkpoint).resolve()),
        "n_mols_per_seed": n_mols_per_seed,
        "seeds": seeds,
        "batch_size": batch_size,
        "num_integration_steps": module.integrator.num_integration_steps,
        "max_atoms": module.integrator.max_atoms,
        "rl_exploration": False,
        "precision": "32-true",
        "atom_count_population": "all generated graph nodes, including invalid outputs",
        "identity": "canonical SMILES without hydrogens or stereochemistry",
        "diversity_population": "valid molecules within each seed",
        "per_seed": per_seed,
        "summary": summary,
    }
    (output_dir / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report
