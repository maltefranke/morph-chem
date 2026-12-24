"""Stage and verify the 100-pocket CrossDocked benchmark without training data."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import pickle
import shutil
import zipfile
from pathlib import Path

import lmdb
import numpy as np
import torch

from morph.scoring.client import ScoringClient

ARCHIVE_SHA256 = "e89c5890cb9ac49991854fbed900a2ec99ff49a34c9b7d22923f7e63da4f24fb"
SPLIT_SHA256 = "7ba210bc9b8a89034b8e189f26dd055141b0cbcc7aab66898d68e84140ad6e3b"
MIRROR = "https://huggingface.co/LiangYan3612/NucleusDiff/resolve/main/data/"


def sha256(path):
    """Hash a file without loading a dataset into memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_prompt(index, txn, prompts):
    """Return pocket geometry, and the lmdb identity when a cache is supplied."""
    if txn is None:
        with np.load(prompts / f"{index:03d}.npz", allow_pickle=False) as d:
            return d["positions"], d["elements"], d["lig_center"], None
    data = pickle.loads(txn.get(index.to_bytes(8, "big")))
    return (
        np.asarray(data["poc_pos"], dtype=np.float32),
        np.asarray(data["poc_elem"], dtype=str),
        np.asarray(data["lig_center"], dtype=np.float32),
        (data["pocket_fn"], data["ligand_fn"]),
    )


def prepare_fresh(python, receptor, center, cache):
    """Prepare a receptor PDBQT in the scoring environment and return its path."""
    config = {
        "center": center.tolist(),
        "receptor": str(receptor),
        "cache": str(cache),
    }
    with ScoringClient(python, config) as client:
        return client.identity["receptor_pdbqt"]


def stage(root, processed=None, reference_checkout=None, python=None, prompts=None):
    """Verify downloads, export unscaled pocket prompts and stage receptors."""
    root = Path(root)
    processed = Path(processed) if processed else None
    reference_checkout = Path(reference_checkout) if reference_checkout else None
    prompts = Path(prompts) if prompts else None
    if reference_checkout is None and python is None:
        raise ValueError(
            "Staging needs reference_checkout for cached receptors, or python "
            "naming a Python 3.11 scoring interpreter that prepares them fresh"
        )
    if processed is None and prompts is None:
        raise ValueError(
            "Staging needs processed naming the CrossDocked test cache, or "
            "prompts naming a directory of NNN.npz pocket prompts"
        )
    for name, expected in (
        ("test_set.zip", ARCHIVE_SHA256),
        ("split_by_name.pt", SPLIT_SHA256),
    ):
        if sha256(root / "downloads" / name) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(root / "downloads/test_set.zip") as archive:
        for info in archive.infolist():
            dest = (raw / info.filename).resolve()
            if (
                not dest.is_relative_to(raw.resolve())
                or (info.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError(f"Unsafe archive member: {info.filename}")
        archive.extractall(raw)
    split = torch.load(root / "downloads/split_by_name.pt", weights_only=False)
    official = split["test"]
    if len(official) != 100:
        raise ValueError("Expected the official 100-pocket test split")
    (root / "pockets").mkdir(exist_ok=True)
    (root / "receptors").mkdir(exist_ok=True)
    records = []
    with contextlib.ExitStack() as stack:
        txn = None
        if processed is not None:
            env = stack.enter_context(
                lmdb.open(
                    str(processed / "test_data.lmdb"),
                    readonly=True,
                    lock=False,
                    readahead=False,
                )
            )
            txn = stack.enter_context(env.begin())
        for index, pair in enumerate(official):
            pocket_fn, ligand_fn = pair[:2]
            positions, elements, center, identity = read_prompt(index, txn, prompts)
            if identity is not None and identity != (pocket_fn, ligand_fn):
                raise ValueError(f"Test ordering/identity mismatch at {index}")
            matches = list(raw.glob(f"**/{ligand_fn}"))
            if len(matches) != 1:
                raise ValueError(f"Expected one reference ligand: {ligand_fn}")
            ligand = matches[0]
            receptor = ligand.parent / (ligand.name[:10] + ".pdb")
            if not receptor.is_file():
                raise FileNotFoundError(receptor)
            if not np.isfinite(positions).all() or not np.isfinite(center).all():
                raise ValueError(f"Nonfinite coordinates at {index}")
            prompt = root / "pockets" / f"{index:03d}.npz"
            np.savez_compressed(
                prompt,
                positions=positions,
                elements=elements,
                lig_center=center,
                pocket_id=index,
            )
            prepared = root / "receptors" / f"{index:03d}.pdbqt"
            source = (
                reference_checkout
                / "eval_outputs/reference_row/_receptors"
                / (receptor.name + ".pdb2pqr_adt.pdbqt")
                if reference_checkout is not None
                else prepare_fresh(python, receptor, center, root / "prepared_fresh")
            )
            shutil.copy2(source, prepared)
            paths = {
                "prompt": prompt,
                "receptor": receptor,
                "reference": ligand,
                "prepared_receptor": prepared,
            }
            records.append(
                {
                    "pocket_id": index,
                    "pocket_fn": pocket_fn,
                    "ligand_fn": ligand_fn,
                    "lig_center": center.tolist(),
                    **{k: str(v.relative_to(root)) for k, v in paths.items()},
                    "sha256": {k: sha256(v) for k, v in paths.items()},
                }
            )
    # Byte identity against raw reference pairs kept in another checkout.
    matched = None
    if reference_checkout is not None:
        matched = 0
        for directory in (
            "share_clean_top10",
            "share_contrast_pair",
            "share_pockets_074_099",
        ):
            for receptor in (reference_checkout / "eval_outputs" / directory).glob(
                "*/receptor.pdb"
            ):
                index = int(receptor.parent.name.split("_")[1])
                row = records[index]
                for label, original in (
                    ("receptor", receptor),
                    ("reference", receptor.with_name("reference.sdf")),
                ):
                    if sha256(original) != row["sha256"][label]:
                        raise ValueError(
                            f"Downloaded {label} differs from the reference "
                            f"checkout: {index}"
                        )
                matched += 1
    manifest = {
        "schema": 1,
        "source": MIRROR,
        "archive_sha256": ARCHIVE_SHA256,
        "split_sha256": SPLIT_SHA256,
        "processed_source": str(processed.resolve()) if processed else None,
        "processed_sha256": (
            sha256(processed / "test_data.lmdb/data.mdb") if processed else None
        ),
        "prompts_source": str(prompts.resolve()) if prompts else None,
        "receptor_preparation": (
            "pdb2pqr_adt cache from another checkout; verify with fresh "
            "preparation before claiming parity"
            if reference_checkout is not None
            else "fresh pdb2pqr_adt preparation by this repository"
        ),
        "raw_pairs_identical": matched,
        "pockets": records,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Staged {len(records)} pockets; "
        + (
            f"{matched} raw pairs match byte-for-byte."
            if matched is not None
            else "byte-identity provenance check SKIPPED."
        )
    )


def main():
    """Stage the verified downloads into a hash-pinned benchmark directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/crossdocked_benchmark"))
    parser.add_argument("--processed", type=Path)
    parser.add_argument(
        "--prompts", type=Path, help="Directory of NNN.npz pocket prompts"
    )
    parser.add_argument(
        "--reference-checkout",
        type=Path,
        help="Another checkout of this project whose prepared receptors are reused",
    )
    parser.add_argument("--python", type=Path, default=".venv-scoring/bin/python")
    args = parser.parse_args()
    stage(args.root, args.processed, args.reference_checkout, args.python, args.prompts)


if __name__ == "__main__":
    main()
