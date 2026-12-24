"""Persistent JSON-lines scoring worker for a pinned Python 3.11 environment."""

from __future__ import annotations

import base64
import contextlib
import json
import sys
import traceback

from rdkit import Chem

from morph.scoring.rank import rank_rewards
from morph.scoring.vina import PocketScorer, prepare_receptor, versions


def main():
    """Keep Vina maps alive; isolate chemistry dependencies from the GPU process."""
    scorer = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if request["command"] == "init":
                    config = request["config"]
                    receptor = config.get("receptor_pdbqt")
                    if receptor is None:
                        receptor = prepare_receptor(config["receptor"], config["cache"])
                    scorer = PocketScorer(
                        receptor, config["center"], receptor=config.get("receptor")
                    )
                    result = {"versions": versions(), "receptor_pdbqt": str(receptor)}
                elif request["command"] == "score":
                    if scorer is None:
                        raise RuntimeError("Initialize a pocket before scoring")
                    mols = [
                        Chem.Mol(base64.b64decode(value)) if value is not None else None
                        for value in request["mols"]
                    ]
                    options = request.get("options", {})
                    rows = [scorer.measure(mol, **options) for mol in mols]
                    result = {"rows": rows}
                    if "group_size" in request:
                        result["rewards"], result["metrics"] = rank_rewards(
                            rows, mols, request["group_size"]
                        )
                else:
                    raise ValueError(f"Unknown worker command: {request['command']}")
            response = {"ok": True, "result": result}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print("MORPH_RESULT " + json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
