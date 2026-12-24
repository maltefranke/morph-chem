"""Rescore saved pocket samples with the reference-validated MolCRAFT protocol."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from rdkit import Chem

from morph.scoring.client import ScoringClient
from morph.scoring.vina import pairwise_diversity


def evaluate(
    samples, root, python, *, workers=4, posebusters=True, internal_energy=False
):
    """Keep every attempt; report molecule and pocket denominators explicitly."""
    root, samples = Path(root).resolve(), Path(samples)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest_sha = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    by_id = {row["pocket_id"]: row for row in manifest["pockets"]}
    files = sorted(samples.glob("pocket_*/samples.json"))
    if not files:
        raise ValueError("No pocket samples found")

    def one(path):
        data = json.loads(path.read_text())
        if data["benchmark_manifest_sha256"] != manifest_sha:
            raise ValueError("Samples refer to a different benchmark manifest")
        if data["coordinate_frame"] != "full_receptor_angstrom":
            raise ValueError("Scoring requires receptor-frame coordinates")
        record = by_id[data["pocket_id"]]
        config = {
            "center": record["lig_center"],
            "receptor_pdbqt": str(root / record["prepared_receptor"]),
            "receptor": str(root / record["receptor"]),
        }
        mols = [
            Chem.Mol(base64.b64decode(row["mol"])) if row["mol"] else None
            for row in data["attempts"]
        ]
        rows = []
        with ScoringClient(python, config) as scorer:
            for start in range(0, len(mols), 16):
                measured = scorer.score(
                    mols[start : start + 16],
                    posebusters=posebusters,
                    internal_energy=internal_energy,
                )["rows"]
                for offset, row in enumerate(measured):
                    row.update(
                        sample_id=data["attempts"][start + offset]["sample_id"],
                        pocket_id=data["pocket_id"],
                    )
                rows.extend(measured)
                print(
                    f"[score] pocket={data['pocket_id']} {len(rows)}/{len(mols)}",
                    flush=True,
                )
            identity = scorer.identity
        valid = [mol for mol, row in zip(mols, rows, strict=True) if row["valid"]]
        report = {
            "pocket_id": data["pocket_id"],
            "n_attempts": len(rows),
            "n_valid": len(valid),
            "n_scored": sum(row["status"] == "ok" for row in rows),
            "complete": len(valid) / len(rows),
            "diversity_rdk": float(pairwise_diversity(valid).mean())
            if len(valid) > 1
            else None,
        }
        if posebusters:
            report["pb_valid"] = sum(row.get("pb_valid", False) for row in rows) / len(
                rows
            )
        for key in ("vina_score", "vina_min", "qed", "sa_norm", "heavy_atoms"):
            values = [
                row[key] for row in rows if row["valid"] and row.get(key) is not None
            ]
            report[key] = float(np.mean(values)) if values else None
            report[f"n_{key}"] = len(values)
        (path.parent / "evaluation.json").write_text(
            json.dumps(
                {
                    "protocol": "molcraft",
                    "scorer": identity,
                    "summary": report,
                    "attempts": rows,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        return report

    reports, errors = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, path): path for path in files}
        for future in as_completed(futures):
            try:
                report = future.result()
                reports.append(report)
                print(json.dumps(report), flush=True)
            except Exception as exc:
                errors.append({"samples": str(futures[future]), "error": str(exc)})
    report = {
        "protocol": "molcraft",
        "n_pockets_expected": len(files),
        "n_pockets_evaluated": len(reports),
        "errors": errors,
        "per_pocket": sorted(reports, key=lambda row: row["pocket_id"]),
    }
    report["macro"] = {
        key: float(np.mean([row[key] for row in reports if row.get(key) is not None]))
        for key in (
            "complete",
            "vina_score",
            "vina_min",
            "qed",
            "sa_norm",
            "heavy_atoms",
            "diversity_rdk",
            "pb_valid",
        )
        if any(row.get(key) is not None for row in reports)
    }
    # The old headline table pools molecules; pocket analyses use macro means.
    # Keep both named explicitly so missing/invalid samples cannot change the
    # weighting unnoticed.
    report["pooled"] = {
        "n_attempts": sum(row["n_attempts"] for row in reports),
        "n_valid": sum(row["n_valid"] for row in reports),
        "n_scored": sum(row["n_scored"] for row in reports),
    }
    for key in ("vina_score", "vina_min", "qed", "sa_norm", "heavy_atoms"):
        denominator = sum(row[f"n_{key}"] for row in reports)
        report["pooled"][key] = (
            sum(row[key] * row[f"n_{key}"] for row in reports if row[key] is not None)
            / denominator
            if denominator
            else None
        )
    (samples / "evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if errors:
        raise RuntimeError(
            f"{len(errors)} pockets failed evaluation; see evaluation.json"
        )
    return report


def main():
    """Evaluate already saved poses without loading the GPU model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--root", default="data/crossdocked_benchmark")
    parser.add_argument("--python", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-posebusters", action="store_true")
    parser.add_argument(
        "--internal-energy",
        action="store_true",
        help="Also run the expensive energy check, which is excluded from PB-valid",
    )
    args = parser.parse_args()
    evaluate(
        args.samples,
        args.root,
        args.python,
        workers=args.workers,
        posebusters=not args.no_posebusters,
        internal_energy=args.internal_energy,
    )


if __name__ == "__main__":
    main()
