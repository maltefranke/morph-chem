"""Score crystal-reference ligands and report the published benchmark comparison."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from rdkit import Chem

from morph.scoring.client import ScoringClient


def validate(root, python, output, *, ids=None, fresh=False, workers=4):
    """Score dataset ligands and retain every pocket in the denominator."""
    root, output = Path(root).resolve(), Path(output)
    manifest = json.loads((root / "manifest.json").read_text())
    selected = [
        row for row in manifest["pockets"] if ids is None or row["pocket_id"] in ids
    ]
    if not selected or (ids is not None and len(selected) != len(set(ids))):
        raise ValueError("Unknown or empty pocket selection")
    output.mkdir(parents=True, exist_ok=True)

    def one(record):
        index = record["pocket_id"]
        config = {
            "center": record["lig_center"],
            "receptor": str(root / record["receptor"]),
            "cache": str(root / "prepared_fresh"),
        }
        if not fresh:
            config["receptor_pdbqt"] = str(root / record["prepared_receptor"])
        mol = next(iter(Chem.SDMolSupplier(str(root / record["reference"]))))
        with ScoringClient(python, config) as scorer:
            row = scorer.score([mol], posebusters=True)["rows"][0]
            row.update(
                pocket_id=index, ligand_fn=record["ligand_fn"], scorer=scorer.identity
            )
            if row["status"] == "ok":
                fixed = scorer.score([mol], protocol="reward_fixed30", minimize=False)[
                    "rows"
                ][0]
                row["fixed30_score"] = fixed["vina_score"]
                row["fixed30_status"] = fixed["status"]
        return row

    rows = []
    with (
        (output / "per_pocket.jsonl").open("w") as stream,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        futures = {pool.submit(one, row): row["pocket_id"] for row in selected}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as exc:
                row = {
                    "pocket_id": futures[future],
                    "status": "error",
                    "error": str(exc),
                }
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(
                f"[{len(rows)}/{len(selected)}] pocket={row['pocket_id']} "
                f"status={row['status']} score={row.get('vina_score')} "
                f"min={row.get('vina_min')}",
                flush=True,
            )
    ok = [row for row in rows if row["status"] == "ok"]
    report = {
        "n_expected": len(selected),
        "n_scored": len(ok),
        "fresh_preparation": fresh,
        "pb_valid": sum(row.get("pb_valid", False) for row in rows) / len(rows),
        "complete": len(ok) == len(selected),
        "complete_100": len(ok) == len(selected) == 100,
    }
    for key in ("vina_score", "vina_min"):
        report[key] = float(np.mean([row[key] for row in ok])) if ok else None
    report["published_row_parity"] = (
        report["complete_100"]
        and abs(report["vina_score"] + 6.36) <= 0.15
        and abs(report["vina_min"] + 6.71) <= 0.15
        and report["pb_valid"] == 0.95
    )
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    """Run cached or freshly prepared crystal checks in bounded CPU workers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/crossdocked_benchmark")
    parser.add_argument(
        "--python", required=True, help="Python with the pinned scoring dependencies"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    report = validate(
        args.root,
        args.python,
        args.output,
        ids=args.ids,
        fresh=args.fresh,
        workers=args.workers,
    )
    raise SystemExit(0 if report["complete"] else 1)


if __name__ == "__main__":
    main()
