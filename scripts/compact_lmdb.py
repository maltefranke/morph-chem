"""Copy trusted GEOM, ChEMBL3D or CrossDocked caches with compact tensor records."""

import argparse
import pickle
import shutil
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from morph.dataset.conditional.pocket.build import MANIFEST
from morph.dataset.core.lmdb import (
    RECORD_FIELDS,
    SPLITS,
    _int_key,
    open_read_env,
    read_lmdb_length,
    record_to_bytes,
    write_bytes_to_lmdb,
)


def _records(source: Path, count: int, start: int = 0):
    crossdocked = (source.parent / MANIFEST).is_file()
    with open_read_env(str(source)) as env, env.begin() as txn:
        for index in range(start, start + count):
            fields = pickle.loads(txn.get(_int_key(index)))
            if crossdocked:
                required = {*RECORD_FIELDS, "poc_pos", "poc_elem", "lig_center"}
                valid = required <= fields.keys()
            else:
                valid = fields.keys() == set(RECORD_FIELDS)
            if not valid:
                raise ValueError(f"Unsupported record fields in {source} at {index}")
            yield record_to_bytes(fields)


def _convert_window(source, start, count):
    return list(_records(source, count, start))


def _ordered_records(source, count, workers):
    if workers <= 1:
        yield from _records(source, count)
        return
    # Opening a read-only transaction per block keeps LMDB handles local to
    # each process. Bound completed blocks if the writer is slower than workers.
    size = 512
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        pending = deque()
        for start in range(0, count, size):
            pending.append(
                pool.submit(_convert_window, source, start, min(size, count - start))
            )
            if len(pending) >= 2 * workers:
                yield from pending.popleft().result()
        while pending:
            yield from pending.popleft().result()


def compact_cache(source: Path, destination: Path, *, workers: int = 1):
    """Re-encode available splits in index order and publish only a complete copy."""
    if workers < 1:
        raise ValueError("workers must be positive")
    source, destination = source.resolve(), destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    if destination.is_relative_to(source):
        raise ValueError("Choose a destination outside the source dataset")
    processed = source / "processed"
    splits = [s for s in SPLITS if (processed / f"{s}_data.lmdb").is_dir()]
    if not splits:
        raise FileNotFoundError(f"No molecular LMDB splits in {processed}")
    if (processed / MANIFEST).exists() and len(splits) != len(SPLITS):
        raise ValueError("A CrossDocked cache needs all three splits")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / "dataset" / "processed"
        staging.mkdir(parents=True)
        for split in splits:
            name = f"{split}_data.lmdb"
            path = processed / name
            count = read_lmdb_length(str(path))
            write_bytes_to_lmdb(
                _ordered_records(path, count, workers),
                str(staging / name),
                total=count,
                desc=split,
            )
        for name in [
            "preprocessing_summary.json",
            MANIFEST,
            *(f"{s}_smiles.txt" for s in splits),
            *(f"{s}_ligand_fns.txt" for s in splits),
        ]:
            if (processed / name).is_file():
                shutil.copyfile(processed / name, staging / name)
        staging.parent.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Trusted dataset root with processed/"
    )
    parser.add_argument("destination", type=Path, help="New dataset root")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel readers. One writer preserves the original record order.",
    )
    args = parser.parse_args()
    compact_cache(args.source, args.destination, workers=args.workers)


if __name__ == "__main__":
    main()
