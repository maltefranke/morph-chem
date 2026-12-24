"""The published-bundle route uses saved settings without loading a dataset."""

import json
from copy import deepcopy

import pytest
import torch
from omegaconf import OmegaConf

from morph.dataset.core.preprocessing import Preprocessing
from morph.dataset.core.vocab import Distributions
from morph.rl.bundle import build_bundle_inputs
from morph.rl.run_tfpo import load_checkpoint, run_from_cfg


@pytest.fixture
def local_bundle(model_factory, tmp_path, monkeypatch):
    module, _, run_cfg = model_factory()
    directory = tmp_path / "bundle"
    directory.mkdir()
    vocab = OmegaConf.to_container(module.vocab)
    metadata = {"dataset": "qm9", "variant": "implicit_h", **vocab}
    metadata["checkpoints"] = [{"completed_epochs": 2, "filename": "epoch_2.ckpt"}]
    (directory / "metadata.json").write_text(json.dumps(metadata))
    for field, tokens in vocab.items():
        (directory / f"{field}.txt").write_text("\n".join(tokens) + "\n")
    statistics = {
        field: getattr(module.loss_weight_distributions, field)
        for field in Distributions.__dataclass_fields__
    }
    torch.save(statistics, directory / "distributions.pt")
    saved = deepcopy(run_cfg)
    for key in ("rl", "callbacks", "logging"):
        del saved[key]
    saved.data.datamodule = None
    saved.data.preprocessing.train_dataset = None
    saved.data.uniform_n_atoms_padding = 0
    OmegaConf.save(saved, directory / "config.yaml")
    with torch.no_grad():
        next(module.model_ema.parameters()).add_(0.01)
    torch.save(
        {
            "state_dict": module.state_dict(),
            "hyper_parameters": {
                "representation": "molecule",
                "use_ema_for_eval": True,
            },
        },
        directory / "epoch_2.ckpt",
    )

    def no_dataset(*_args, **_kwargs):
        pytest.fail("RL bundle loading must not read a dataset")

    monkeypatch.setattr(Preprocessing, "_ensure_train_dataset", no_dataset)
    return directory, run_cfg, module


def test_bundle_restores_architecture_ema_and_matching_source_prior(local_bundle):
    directory, _, source = local_bundle
    module, loader, bundle, cfg = build_bundle_inputs(
        directory, batch_size=4, n_updates=2
    )
    load_checkpoint(module, bundle.checkpoint)
    torch.testing.assert_close(
        module.model.state_dict(), source.model_ema.state_dict(), rtol=0, atol=0
    )
    assert cfg.model.backbone.d_model == 32
    assert cfg.data.datamodule is None
    assert module.distributions.coordinate_std == 2.0
    torch.testing.assert_close(
        module.distributions.atom_type_distribution, torch.tensor([0.5, 0.5])
    )
    batches = list(loader)
    assert len(batches) == 2
    for prior, target in batches:
        assert prior.num_graphs == 4
        assert prior.num_nodes_per_graph.min() >= 3
        assert prior.num_nodes_per_graph.max() <= 4
        torch.testing.assert_close(prior.x, target.x)
    assert not torch.equal(batches[0][0].x, batches[1][0].x)


def test_bundle_runner_trains_and_saves_effective_model_config(local_bundle, tmp_path):
    directory, cfg, _ = local_bundle
    cfg.rl.bundle = str(directory)
    cfg.rl.n_updates = 1
    cfg.rl.tfpo.num_integration_steps = 2
    cfg.rl.tfpo.group_size = 2
    cfg.rl.tfpo.update_passes = 1
    cfg.rl.max_atoms = 8
    cfg.data.datamodule.batch_size.test = 4
    cfg.rl.wandb.enabled = False
    cfg.rl.device = "cpu"
    cfg.rl.save = str(tmp_path / "run" / "last.pt")
    cfg.rl.save_best = str(tmp_path / "run" / "best.pt")
    # A bundle must use its own architecture rather than today's recipe defaults.
    cfg.model.backbone.d_model = 64
    info = run_from_cfg(cfg)
    assert torch.get_float32_matmul_precision() == "highest"
    assert info["rollout_steps"] == 2
    assert (tmp_path / "run" / "last.pt").is_file()
    effective = OmegaConf.load(tmp_path / "run" / "model_config.yaml")
    assert effective.model.backbone.d_model == 32
    assert effective.integrator.integrator.num_integration_steps == 2
    assert effective.integrator.integrator.max_atoms == 8
    assert not effective.model.module.use_ema_for_eval
