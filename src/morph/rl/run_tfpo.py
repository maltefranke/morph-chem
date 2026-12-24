"""Hydra entry point for molecular and pocket-conditioned TFPO."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import hydra
import torch
import wandb
from omegaconf import DictConfig, OmegaConf

import morph.config  # noqa: F401 (register shared resolvers)
from morph.dataset.core.representation import Representation, validate_representation
from morph.model.build import build_model_module, prepare_model_data
from morph.native import prepare_native
from morph.performance import performance_mode, report_performance
from morph.rl.bundle import build_bundle_inputs
from morph.rl.config import TFPOConfig
from morph.rl.evaluation import evaluate_policy
from morph.rl.pocket_bundle import PocketPolicy
from morph.rl.rewards import build_reward
from morph.rl.tfpo import prepare_policy, train
from morph.scoring.data import sha256
from morph.utils.checkpoints import state_dict_for_module
from morph.utils.run_config import bootstrap_run_id, configure_rl_runtime, runtime_scope

_REPOSITORY = Path(__file__).resolve().parents[3]
_CONFIG_DIR = _REPOSITORY / "configs"
if not _CONFIG_DIR.is_dir():
    _CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def build_module_and_datamodule(cfg):
    """Use the current model builder and the normal dataloader source prior."""
    if cfg.model.module._target_ != "morph.model.lightning.base.LightningModuleRates":
        raise ValueError("The first port supports the unconditional molecular DiT")
    representation = Representation(cfg.representation)
    if representation != Representation.MOLECULE:
        raise ValueError("The first port supports molecule representation only")
    dataset = hydra.utils.get_class(cfg.data.datamodule.datasets.train._target_)
    validate_representation(dataset.CAPABILITIES, representation)
    preprocessing = hydra.utils.instantiate(cfg.data.preprocessing)
    data = prepare_model_data(cfg, preprocessing.vocab, preprocessing.distributions)
    datamodule = hydra.utils.instantiate(
        cfg.data.datamodule,
        _recursive_=False,
        vocab=data.vocab,
        distributions=data.prior,
        noise_distributions=data.empirical,
    )
    datamodule.setup("test")
    datamodule.configure_model(cfg)
    return build_model_module(cfg, data), datamodule


def load_checkpoint(module, path, *, use_ema=None):
    """Strictly load this repo's checkpoints; initialize from their selected weights."""
    if isinstance(module, PocketPolicy):
        return module.load_weights(path, use_ema=use_ema)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    hyper_parameters = checkpoint.get("hyper_parameters", {})
    if hyper_parameters.get("representation") != module.representation.value:
        raise ValueError(
            "Checkpoint representation must be present and match the RL model"
        )
    module.load_state_dict(
        state_dict_for_module(checkpoint["state_dict"], module), strict=True
    )
    if use_ema is None:
        use_ema = bool(
            hyper_parameters.get("use_ema_for_eval", module.use_ema_for_eval)
        )
    return prepare_policy(module, use_ema=use_ema)


def configure_vina_benchmark(cfg):
    """Bind a reward run to one verified manifest entry and receptor frame."""
    if (
        OmegaConf.is_missing(cfg.rl.reward, "name")
        or cfg.rl.reward.name != "vina_pocket_rank"
    ):
        return
    root = Path(cfg.rl.benchmark_root).expanduser().resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    index = int(cfg.rl.pocket.id)
    matches = [row for row in manifest["pockets"] if row["pocket_id"] == index]
    if len(matches) != 1:
        raise ValueError(f"Expected one benchmark entry for pocket {index}")
    row = matches[0]
    for key in ("prompt", "receptor", "prepared_receptor"):
        if sha256(root / row[key]) != row["sha256"][key]:
            raise ValueError(f"Benchmark checksum mismatch: {key}")
    if (
        cfg.rl.pocket.npz is not None
        and Path(cfg.rl.pocket.npz).resolve() != root / row["prompt"]
    ):
        raise ValueError("Pocket prompt differs from the scoring manifest")
    cfg.rl.pocket.npz = str(root / row["prompt"])
    cfg.rl.reward.receptor_pdbqt = str(root / row["prepared_receptor"])
    cfg.rl.reward.receptor = str(root / row["receptor"])
    cfg.rl.reward.center = row["lig_center"]
    if cfg.rl.save_best is not None and cfg.rl.best.metric != "guarded_affinity":
        raise ValueError(
            "Pocket rank rewards require rl.best.metric=guarded_affinity "
            "or rl.save_best=null"
        )


def run_from_cfg(cfg):
    """Load the policy and its source prompts, then run single-process TFPO."""
    with performance_mode(cfg.get("performance"), workload="tfpo"), runtime_scope():
        return _run(cfg)


def _run(cfg):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("This draft is single-process; do not launch with torchrun")
    configure_rl_runtime(seed=int(cfg.rl.seed))
    if not cfg.rl.get("load_only", False):
        prepare_native()
    configure_vina_benchmark(cfg)
    load_only = bool(cfg.rl.get("load_only", False))
    if load_only and cfg.rl.bundle is None:
        raise ValueError("rl.load_only requires rl.bundle")
    policy_cfg = TFPOConfig(**OmegaConf.to_container(cfg.rl.tfpo, resolve=True))
    batch_size = int(cfg.data.datamodule.batch_size.test)
    if not load_only and (batch_size < 2 or batch_size % policy_cfg.group_size):
        raise ValueError(
            "Test batch size must be >=2 and divisible by rl.tfpo.group_size"
        )
    if not load_only and int(cfg.rl.max_atoms) < 2:
        raise ValueError("rl.max_atoms must be >=2")
    if cfg.rl.bundle is not None:
        checkpoint_override = (
            None if OmegaConf.is_missing(cfg.rl, "ckpt") else cfg.rl.ckpt
        )
        module, dataloader, bundle, model_cfg = build_bundle_inputs(
            cfg.rl.bundle,
            batch_size=batch_size,
            n_updates=1 if load_only else int(cfg.rl.n_updates),
            epoch=cfg.rl.bundle_epoch,
            checkpoint=checkpoint_override,
            load_only=load_only,
            pocket=cfg.rl.get("pocket"),
        )
        checkpoint = bundle.checkpoint
        cfg.rl.ckpt = str(checkpoint)
        print(f"[tfpo] bundle={bundle.directory} checkpoint={checkpoint}", flush=True)
    else:
        # Resolve the required checkpoint before dataset preprocessing does work.
        checkpoint = Path(str(cfg.rl.ckpt)).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        module, datamodule = build_module_and_datamodule(cfg)
        model_cfg = cfg
        original = datamodule.test_dataloader()[0]
        # Keep the historical test-loader source initialization; target molecules
        # are not used by the reward. Drop incomplete groups at the end of an epoch.
        dataloader = torch.utils.data.DataLoader(
            original.dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=True,
            num_workers=original.num_workers,
            collate_fn=original.collate_fn,
            pin_memory=original.pin_memory,
        )
    load_checkpoint(module, checkpoint, use_ema=cfg.rl.get("use_ema"))
    device = str(cfg.rl.device)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    report_performance(device=device, precision="32-true", compiled=False)
    if load_only:
        if isinstance(module, PocketPolicy):
            model_cfg = module.effective_config()
        else:
            model_cfg.model.module.use_ema_for_eval = False
        module.to(device)
        output_dir = Path(cfg.rl.save).expanduser().resolve().parent
        output_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(model_cfg, output_dir / "model_config.yaml", resolve=True)
        info = {
            "load_only": True,
            "checkpoint": str(checkpoint),
            "model": type(module.model).__name__,
            "parameters": sum(p.numel() for p in module.model.parameters()),
            "trainable_parameters": sum(
                p.numel() for p in module.model.parameters() if p.requires_grad
            ),
            "coordinate_std": float(module.distributions.coordinate_std),
            "num_integration_steps": module.integrator.num_integration_steps,
            "max_atoms": module.integrator.max_atoms,
            "insertion_probability_ceiling": (
                module.integrator.insertion_probability_ceiling
            ),
        }
        if isinstance(module, PocketPolicy):
            info["weights"] = module.weights
        (output_dir / "policy_summary.json").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n"
        )
        print(f"[tfpo] loaded policy: {json.dumps(info)}", flush=True)
        return info
    if isinstance(module, PocketPolicy) and cfg.rl.evaluation.enabled:
        raise ValueError(
            "The current evaluation runner is QM9-only; pocket evaluation "
            "requires its own scoring protocol. Set rl.evaluation.enabled=false."
        )
    module.integrator.num_integration_steps = policy_cfg.num_integration_steps
    module.integrator.max_atoms = int(cfg.rl.max_atoms)
    ceiling = float(cfg.rl.insertion_probability_ceiling)
    module.integrator.insertion_probability_ceiling = ceiling
    # Record the effective model config, including the bundle's architecture.
    # The separate RL recipe controls steps, exploration, groups and optimization.
    if isinstance(module, PocketPolicy):
        model_cfg = module.effective_config()
    else:
        model_cfg.integrator.integrator.num_integration_steps = (
            policy_cfg.num_integration_steps
        )
        model_cfg.model.module.use_ema_for_eval = False
        model_cfg.integrator.integrator.max_atoms = int(cfg.rl.max_atoms)
        model_cfg.integrator.integrator.insertion_probability_ceiling = ceiling
    output_dir = Path(cfg.rl.save).expanduser().resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(model_cfg, output_dir / "model_config.yaml", resolve=True)
    if isinstance(module, PocketPolicy):
        prompt = dataloader.pocket
        path = Path(cfg.rl.pocket.npz).expanduser().resolve()
        (output_dir / "pocket_prompt.json").write_text(
            json.dumps(
                {
                    "npz": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "pocket_id": int(prompt.pocket_id.item()),
                    "retained_atoms": prompt.num_nodes,
                    "lig_center": (
                        prompt.lig_center[0].tolist()
                        if prompt.has_lig_center.item()
                        else None
                    ),
                },
                indent=2,
            )
            + "\n"
        )
    reward = build_reward(
        OmegaConf.to_container(cfg.rl.reward, resolve=True), module.representation
    )
    if hasattr(reward, "client"):
        (output_dir / "scorer.json").write_text(
            json.dumps(reward.client.identity, indent=2) + "\n"
        )
    # Freeze after prepare_policy, which enables grad on the whole model, and
    # before train() collects the optimizer's parameters. A name that does not
    # resolve is an error, so a typo cannot silently train the frozen arm.
    frozen = list(cfg.rl.get("freeze_modules") or [])
    for name in frozen:
        target = module.model
        for part in name.split("."):
            target = getattr(target, part, None)
            if target is None:
                raise ValueError(f"rl.freeze_modules has no module {name!r}")
        target.requires_grad_(False)
    if frozen:
        trainable = sum(p.numel() for p in module.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in module.model.parameters())
        print(
            f"[tfpo] froze {frozen}: {trainable}/{total} parameters trainable",
            flush=True,
        )
    logger = None
    if cfg.rl.wandb.enabled:
        logger = wandb.init(
            project=cfg.rl.wandb.project,
            name=cfg.rl.wandb.name,
            group=cfg.rl.wandb.group,
            config={
                **OmegaConf.to_container(cfg, resolve=False),
                "effective_model": OmegaConf.to_container(model_cfg, resolve=True),
            },
        )
    try:
        info = train(
            module,
            dataloader,
            policy_cfg,
            reward_fn=reward,
            n_updates=int(cfg.rl.n_updates),
            lr=float(cfg.rl.lr),
            device=device,
            save_path=cfg.rl.save,
            save_every=cfg.rl.get("save_every"),
            best_save_path=cfg.rl.save_best,
            best_ema_beta=float(cfg.rl.best.ema_beta),
            best_warmup_steps=int(cfg.rl.best.warmup_steps),
            best_metric=str(cfg.rl.best.metric),
            best_pass_floor=float(cfg.rl.best.get("pass_floor", 0.30)),
            best_tanimoto_ceiling=float(cfg.rl.best.get("tanimoto_ceiling", 0.80)),
            log_every=int(cfg.rl.log_every),
            logger=logger,
            max_seconds=cfg.rl.max_seconds,
        )
        (output_dir / "training_summary.json").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n"
        )
        if logger is not None:
            for name in ("completed_updates", "training_seconds", "stopped_for_time"):
                logger.summary[f"training/{name}"] = info[name]
            logger.summary["checkpoint_selection"] = info["checkpoint_selection"]
        if cfg.rl.evaluation.enabled:
            # Evaluate after training so fixed-seed sampling cannot change the
            # training RNG stream. The next round gets its own fresh process.
            selected = (
                [("best", Path(cfg.rl.save_best))]
                if cfg.rl.save_best is not None
                and info["checkpoint_selection"]["selected_update"] is not None
                else [("final", Path(cfg.rl.save))]
            )
            if cfg.rl.evaluation.include_initial:
                selected.append(("initial", checkpoint))
            for label, path in selected:
                load_checkpoint(module, path)
                module.to(device)
                report = evaluate_policy(
                    module,
                    model_cfg,
                    checkpoint=path,
                    output_dir=output_dir / f"eval_{label}",
                    n_mols_per_seed=int(cfg.rl.evaluation.n_mols_per_seed),
                    seeds=cfg.rl.evaluation.seeds,
                    batch_size=int(cfg.rl.evaluation.batch_size),
                )
                if logger is not None:
                    logger.log(
                        {
                            f"eval/{label}/{name}": value
                            for name, value in report["summary"].items()
                        }
                    )
        return info
    finally:
        if hasattr(reward, "close"):
            reward.close()
        if logger is not None:
            logger.finish()


@hydra.main(
    config_path=str(_CONFIG_DIR), config_name="rl/tfpo_qm9_natoms", version_base="1.1"
)
def main(cfg: DictConfig):
    """Run the configured molecular experiment."""
    run_from_cfg(cfg)


if __name__ == "__main__":
    os.environ.setdefault("PROJECT_ROOT", str(_REPOSITORY))
    bootstrap_run_id()
    main()
