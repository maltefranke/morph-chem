"""Build RL policies and molecular source batches from local bundles."""

import json
from pathlib import Path

import hydra
from omegaconf import OmegaConf

from morph.inference.bundles import local_bundle
from morph.inference.generate import _prior_loader
from morph.inference.registry import ModelSpec
from morph.model.build import build_model_module, prepare_model_data
from morph.rl.pocket import PocketPriorLoader, load_pocket_npz
from morph.rl.pocket_bundle import POCKET_TASK, build_pocket_bundle


def build_bundle_inputs(
    directory,
    *,
    batch_size,
    n_updates,
    epoch=None,
    checkpoint=None,
    load_only=False,
    pocket=None,
):
    """Use saved architecture/statistics and the production dataset-free prior.

    Source counts and types have the same distribution as the QM9 test wrapper.
    The random stream differs: priors have their own CPU generator. No target
    molecules, dataset preprocessing, or network access are needed.
    """
    if not load_only and (batch_size < 2 or n_updates < 1):
        raise ValueError("Bundle loading requires batch_size >=2 and n_updates >=1")
    if epoch is not None and checkpoint is not None:
        raise ValueError("Choose rl.bundle_epoch or rl.ckpt, not both")
    metadata = json.loads((Path(directory).expanduser() / "metadata.json").read_text())
    if metadata.get("task") == POCKET_TASK:
        module, bundle, cfg = build_pocket_bundle(
            directory, epoch=epoch, checkpoint=checkpoint
        )
        loader = None
        if not load_only:
            if pocket is None or not pocket.get("npz"):
                raise ValueError("Pocket training requires rl.pocket.npz")
            context = load_pocket_npz(
                Path(pocket["npz"]).expanduser(),
                module,
                pocket_id=pocket.get("id"),
                lig_center=pocket.get("lig_center"),
            )
            loader = PocketPriorLoader(
                module, context, batch_size=batch_size, n_updates=n_updates
            )
        return module, loader, bundle, cfg
    bundle = local_bundle(
        ModelSpec("local-qm9", dataset="qm9"),
        directory,
        epoch=epoch,
        checkpoint=checkpoint,
    )
    cfg = OmegaConf.load(bundle.config_path)
    if cfg.data.dataset_name.casefold() != "qm9" or cfg.representation != "molecule":
        raise ValueError("The first bundle port requires molecular QM9 assets")
    if cfg.model.module._target_ != "morph.model.lightning.base.LightningModuleRates":
        raise ValueError("The first bundle port requires the unconditional DiT")
    cfg.data.preprocessing.root = str(bundle.directory)
    cfg.data.preprocessing.train_dataset = None
    cfg.data.preprocessing.num_workers = 0
    for field in ("atom_tokens", "edge_tokens", "charge_tokens", "distributions"):
        suffix = "pt" if field == "distributions" else "txt"
        cfg.data.preprocessing[f"{field}_path"] = str(
            bundle.directory / f"{field}.{suffix}"
        )
    preprocessing = hydra.utils.instantiate(cfg.data.preprocessing)
    data = prepare_model_data(cfg, preprocessing.vocab, preprocessing.distributions)
    module = build_model_module(cfg, data)
    loader = (
        None
        if load_only
        else _prior_loader(
            data.prior,
            n_mols=batch_size * n_updates,
            batch_size=batch_size,
            n_atoms_strategy=cfg.data.n_atoms_strategy,
            uniform_n_atoms_padding=int(cfg.data.uniform_n_atoms_padding),
        )
    )
    return module, loader, bundle, cfg
