"""Save ordinary pocket-conditioned base/RL samples for independent rescoring."""
# This entry point samples a policy without training or replay.

from __future__ import annotations

import argparse
import json
import math
from contextlib import suppress
from pathlib import Path

import torch
from rdkit import Chem

from morph.inference.generate import prepare_conditional_sampler
from morph.performance import active_preset, performance_mode
from morph.rl.config import TFPOConfig
from morph.rl.pocket import PocketPriorLoader, load_pocket_npz, restore_pocket_frame
from morph.rl.pocket_bundle import build_pocket_bundle
from morph.rl.sampling import rollout_trajectory
from morph.scoring.client import encode_molecule
from morph.scoring.data import sha256
from morph.utils.run_config import configure_rl_runtime, runtime_scope


@performance_mode(workload="generation")
@runtime_scope(preserve_rng=True)
def sample_pockets(
    bundle,
    root,
    output,
    ids,
    *,
    checkpoint=None,
    count=100,
    batch_size=32,
    seed=42,
    steps=100,
    device="cuda",
    precision=None,
    resume=False,
):
    """Save every attempt without exploration, grouping or validity resampling."""
    if count < 1 or batch_size < 2 or steps < 1:
        raise ValueError("Positive sample count/steps and batch size >=2 required")
    root, output = Path(root).resolve(), Path(output)
    manifest = json.loads((root / "manifest.json").read_text())
    selected = [row for row in manifest["pockets"] if row["pocket_id"] in ids]
    if len(selected) != len(set(ids)) or not selected:
        raise ValueError("Unknown or empty pocket selection")
    if not resume and any(
        (output / f"pocket_{row['pocket_id']:03d}").exists() for row in selected
    ):
        raise FileExistsError("Sample directories already exist; choose a new output")
    configure_rl_runtime(seed)
    module, model_bundle, _ = build_pocket_bundle(bundle, checkpoint=checkpoint)
    module.load_weights(model_bundle.checkpoint)
    module.to(device)
    precision = prepare_conditional_sampler(module, device, precision)
    module.integrator.num_integration_steps = steps
    module.integrator.max_atoms = 80
    cfg = TFPOConfig(num_integration_steps=steps)
    identity = {
        "preset": active_preset(),
        "precision": precision,
        "compiled": module.is_compiled,
        "seed": seed,
        "steps": steps,
        "max_atoms": 80,
        "batch_size": batch_size,
        "checkpoint": str(model_bundle.checkpoint),
        "checkpoint_sha256": sha256(model_bundle.checkpoint),
        "bundle_assets": module.asset_sha256,
        "benchmark_manifest_sha256": sha256(root / "manifest.json"),
        "coordinate_frame": "full_receptor_angstrom",
    }
    for row in selected:
        directory = output / f"pocket_{row['pocket_id']:03d}"
        saved = directory / "samples.json"
        if resume and saved.is_file():
            previous = json.loads(saved.read_text())
            # Earlier exports predate preset tracking. Allow them only with
            # the original defaults, since fast generation changes prior draws.
            previous.setdefault("preset", "off")
            previous.setdefault("precision", "32-true")
            previous.setdefault("compiled", False)
            if (
                any(previous.get(key) != value for key, value in identity.items())
                or previous["pocket_id"] != row["pocket_id"]
                or [a["sample_id"] for a in previous["attempts"]] != list(range(count))
            ):
                raise ValueError(f"Resume identity/count mismatch: {saved}")
            print(f"[sample] pocket={row['pocket_id']} already complete", flush=True)
            continue
        configure_rl_runtime(seed)
        prompt = root / row["prompt"]
        if sha256(prompt) != row["sha256"]["prompt"]:
            raise ValueError("Pocket prompt changed since staging")
        pocket = load_pocket_npz(prompt, module)
        loader = PocketPriorLoader(
            module,
            pocket,
            batch_size=batch_size,
            n_updates=math.ceil(count / batch_size),
        )
        directory.mkdir(parents=True, exist_ok=resume)
        attempts, graphs = [], []
        with Chem.SDWriter(str(directory / "molecules.sdf")) as writer:
            for batch in loader:
                batch = tuple(mol.to(device) for mol in batch)
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=precision == "bf16-mixed"
                ):
                    trajectory = rollout_trajectory(module, batch, cfg, explore=False)
                restored = restore_pocket_frame(
                    trajectory,
                    float(module.distributions.coordinate_std),
                    receptor=True,
                ).to("cpu")
                trajectory.steps.clear()
                for graph in restored.to_data_list():
                    if len(attempts) == count:
                        break
                    index = len(attempts)
                    vocab = module.vocab
                    mol = graph.to_rdkit_mol(
                        vocab.atom_tokens, vocab.edge_tokens, vocab.charge_tokens
                    )
                    attempt = {
                        "sample_id": index,
                        "heavy_atoms": graph.num_nodes,
                        "mol": None,
                    }
                    if mol is not None:
                        mol.SetProp("_Name", str(index))
                        attempt["mol"] = encode_molecule(mol)
                        with suppress(ValueError, RuntimeError):
                            writer.write(mol)
                    attempts.append(attempt)
                    graphs.append(graph)
                print(
                    f"[sample] pocket={row['pocket_id']} {len(attempts)}/{count}",
                    flush=True,
                )
        torch.save(graphs, directory / "graphs.pt")
        payload = {
            **identity,
            "pocket_id": row["pocket_id"],
            "weights": module.weights,
            "attempts": attempts,
        }
        (directory / "samples.json").write_text(
            json.dumps(payload, allow_nan=False) + "\n"
        )


def main():
    """Sample fixed seeds from the selected checkpoint before running any scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", required=True, help="Path to a trained pocket bundle."
    )
    parser.add_argument("--root", default="data/crossdocked_benchmark")
    parser.add_argument("--output", required=True)
    parser.add_argument("--ids", type=int, nargs="+", default=list(range(100)))
    parser.add_argument("--checkpoint")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("32-true", "bf16-mixed"))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip matching complete pockets and regenerate interrupted pockets",
    )
    args = parser.parse_args()
    sample_pockets(
        args.bundle,
        args.root,
        args.output,
        args.ids,
        checkpoint=args.checkpoint,
        count=args.count,
        batch_size=args.batch_size,
        seed=args.seed,
        steps=args.steps,
        device=args.device,
        precision=args.precision,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
