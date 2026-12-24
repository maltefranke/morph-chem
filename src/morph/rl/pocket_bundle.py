"""Dataset-free pocket policies built from portable inference bundles."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

import torch
from omegaconf import OmegaConf

from morph.dataset.core.preprocessing import Preprocessing
from morph.inference.bundles import ModelBundle, read_metadata, select_checkpoint
from morph.inference.module import InferenceModule, load_inference_weights
from morph.inference.registry import ModelSpec
from morph.model.build import prepare_model_data

POCKET_TASK = "pocket_conditioned_denovo"
_MODEL = "morph.model.finetune.pocket.PocketConditionalDiTBackboneWithHeads"
_ASSETS = (
    "config.yaml",
    "pocket_vocab.json",
    "assets/atom_tokens.txt",
    "assets/edge_tokens.txt",
    "assets/charge_tokens.txt",
    "assets/distributions.pt",
)
_SAMPLING_FIELDS = (
    "num_integration_steps",
    "max_atoms",
    "insertion_probability_ceiling",
)


class PocketPolicy(InferenceModule):
    """One trainable pocket network, with portable configuration and asset identity.

    EMA is selected once when initializing from a base checkpoint. TFPO then
    updates this network directly; an optional KL reference is created by the
    existing training loop. No supervised metrics, optimizer, or EMA copy is built.
    """

    def __init__(self, cfg, data, *, bundle, metadata, asset_sha256):
        super().__init__(cfg, data)
        self.bundle = bundle
        self.bundle_metadata = deepcopy(metadata)
        self.asset_sha256 = dict(asset_sha256)
        self.model_config = deepcopy(cfg)
        self.pocket_vocab = deepcopy(cfg.data.pocket_vocab)
        self.use_ema_for_eval = False
        self._restore_sampling(cfg.get("sampling", {}))
        self.eval()

    def _restore_sampling(self, settings):
        unknown = set(settings) - set(_SAMPLING_FIELDS)
        if unknown:
            raise ValueError(f"Unknown saved sampling settings: {sorted(unknown)}")
        for name, value in settings.items():
            if name in {"num_integration_steps", "max_atoms"}:
                minimum = 2 if name == "max_atoms" else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f"sampling.{name} must be an integer >= {minimum}")
            elif name == "insertion_probability_ceiling":
                if not 0 < value <= 1:
                    raise ValueError(f"sampling.{name} must be in (0, 1]")
            elif type(value) is not bool:
                raise ValueError(f"sampling.{name} must be boolean")
            setattr(self.integrator, name, value)

    def effective_config(self):
        """Capture the architecture and effective sampler settings for reloading."""
        cfg = deepcopy(self.model_config)
        cfg.model.module.use_ema_for_eval = False
        cfg.sampling = {
            name: getattr(self.integrator, name) for name in _SAMPLING_FIELDS
        }
        return cfg

    def checkpoint_fields(self):
        """Configuration and provenance stored alongside the live network weights."""
        return {
            "model_config": OmegaConf.to_container(
                self.effective_config(), resolve=True
            ),
            "bundle_assets": {
                "directory": str(self.bundle.directory),
                "sha256": self.asset_sha256,
                "task": POCKET_TASK,
                "base_checkpoint_sha256": self.bundle_metadata.get("checkpoint_sha256"),
            },
        }

    def load_weights(self, path, *, use_ema=None):
        """Strictly select base EMA/current weights or a saved live RL policy."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        hyper = checkpoint.get("hyper_parameters", {})
        if hyper.get("representation") != self.representation.value:
            raise ValueError("Checkpoint representation must match the pocket policy")
        _check_assets(checkpoint, self.asset_sha256)
        vocab = hyper.get("vocab")
        if vocab is not None:
            for field in ("atom_tokens", "edge_tokens", "charge_tokens"):
                tokens = (
                    vocab[field]
                    if isinstance(vocab, Mapping)
                    else getattr(vocab, field)
                )
                if list(tokens) != list(getattr(self.vocab, field)):
                    raise ValueError(
                        f"Checkpoint {field} differ from the bundle assets"
                    )
        distributions = hyper.get("distributions")
        if distributions is not None:
            scale = (
                distributions["coordinate_std"]
                if isinstance(distributions, Mapping)
                else distributions.coordinate_std
            )
            if not math.isclose(
                float(scale), float(self.distributions.coordinate_std), rel_tol=1e-7
            ):
                raise ValueError(
                    "Checkpoint coordinate scale differs from bundle assets"
                )
        if "model_config" in checkpoint:
            saved = OmegaConf.create(checkpoint["model_config"])
            if saved.model.module.model != self.model_config.model.module.model:
                raise ValueError(
                    "Checkpoint model configuration does not match the policy"
                )
            self._restore_sampling(saved.get("sampling", {}))
        if use_ema is None:
            use_ema = bool(hyper.get("use_ema_for_eval", True))
        load_inference_weights(self.model, path, use_ema=use_ema)
        self.weights = "ema" if use_ema else "current"
        self.model.requires_grad_(True)
        self.use_ema_for_eval = False
        self.eval()
        return self


def _check_assets(checkpoint, expected):
    reference = checkpoint.get("bundle_assets")
    if reference is not None and (
        reference.get("task") != POCKET_TASK or reference.get("sha256") != expected
    ):
        raise ValueError("Checkpoint bundle assets do not match this pocket bundle")
    if checkpoint.get("hyper_parameters", {}).get("rl_checkpoint") and (
        reference is None or "model_config" not in checkpoint
    ):
        raise ValueError("Pocket RL checkpoints require bundle assets and model_config")


def build_pocket_bundle(directory, *, epoch=None, checkpoint=None):
    """Construct a pocket policy without datasets, training paths, or frozen source.

    Weights are loaded separately with ``load_checkpoint`` or ``load_weights``.
    An RL checkpoint restores its saved configuration; asset hashes allow the
    original bundle to be relocated while preventing vocabulary/scale mismatches.
    """
    if epoch is not None and checkpoint is not None:
        raise ValueError("Choose rl.bundle_epoch or rl.ckpt, not both")
    directory = Path(directory).expanduser().resolve()
    for name in ("metadata.json", *_ASSETS):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Incomplete pocket bundle: {directory / name}")
    spec = ModelSpec("local-pocket", dataset="crossdocked", variant="implicit_h")
    metadata = read_metadata(directory, spec)
    if metadata.get("task") != POCKET_TASK:
        raise ValueError(f"Expected bundle task {POCKET_TASK!r}")
    if checkpoint is None:
        epoch, filename = select_checkpoint(metadata, epoch, None)
        checkpoint = directory / filename
    else:
        checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    bundle = ModelBundle(spec, epoch, directory, checkpoint, revision=None)
    hashes = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in _ASSETS
    }
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    _check_assets(payload, hashes)
    cfg = (
        OmegaConf.create(payload["model_config"])
        if "model_config" in payload
        else OmegaConf.load(bundle.config_path)
    )
    if (
        cfg.representation != "molecule"
        or cfg.data.hydrogen_mode != "implicit"
        or cfg.model.module.model._target_ != _MODEL
    ):
        raise ValueError("Expected an implicit-H molecular pocket model configuration")
    pocket_vocab = json.loads((directory / "pocket_vocab.json").read_text())
    if not (
        pocket_vocab
        == metadata.get("pocket_vocab")
        == OmegaConf.to_container(cfg.data.pocket_vocab, resolve=True)
    ):
        raise ValueError(
            "Pocket vocabulary differs between config, metadata and assets"
        )
    for field in ("atom_tokens", "edge_tokens", "charge_tokens"):
        tokens = (directory / "assets" / f"{field}.txt").read_text().splitlines()
        if tokens != metadata[field]:
            raise ValueError(f"{field} does not match the pocket bundle metadata")
    pre = Preprocessing(root=str(directory / "assets"), num_workers=0)
    scale = float(pre.distributions.coordinate_std)
    if (
        not math.isfinite(scale)
        or scale <= 0
        or not math.isclose(scale, float(metadata["coordinate_std"]), rel_tol=1e-7)
    ):
        raise ValueError("Coordinate scale does not match the pocket bundle metadata")
    data = prepare_model_data(cfg, pre.vocab, pre.distributions)
    if cfg.model.module.integrator.vocab != OmegaConf.structured(data.vocab):
        raise ValueError("Integrator vocabulary does not match the bundle assets")
    module = PocketPolicy(
        cfg, data, bundle=bundle, metadata=metadata, asset_sha256=hashes
    )
    return module, bundle, cfg


def load_pocket_policy(directory, *, epoch=None, checkpoint=None, use_ema=None):
    """Load a trainable pocket policy; default to base EMA or saved live RL weights."""
    module, bundle, _ = build_pocket_bundle(
        directory, epoch=epoch, checkpoint=checkpoint
    )
    module.load_weights(bundle.checkpoint, use_ema=use_ema)
    return module, module.effective_config()
