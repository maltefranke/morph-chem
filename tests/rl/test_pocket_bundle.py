"""Portable pocket policies, conditional rollout/replay, and coordinate frames."""

import json
import shutil
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import morph.rl.run_tfpo as runner
from morph.dataset.core.atomic_data import ChemBatch, make_chem_atomic
from morph.dataset.core.preprocessing import Preprocessing
from morph.dataset.core.vocab import Distributions, Vocab
from morph.inference.module import InferenceModule
from morph.model.build import prepare_model_data
from morph.performance import active_preset
from morph.rl.bundle import build_bundle_inputs
from morph.rl.config import TFPOConfig
from morph.rl.log_prob import action_log_probs
from morph.rl.pocket import (
    PocketPriorLoader,
    load_pocket_npz,
    pocket_from_arrays,
    pocket_from_dataset,
    restore_pocket_frame,
)
from morph.rl.pocket_bundle import POCKET_TASK, load_pocket_policy
from morph.rl.run_tfpo import load_checkpoint, run_from_cfg
from morph.rl.sampling import (
    forward_policy,
    replicate_groups,
    rollout_trajectory,
)
from morph.rl.tfpo import reference_kl, save_policy
from morph.scoring.data import sha256


@pytest.fixture
def pocket_bundle(model_factory, tmp_path, monkeypatch):
    base, batch, run_cfg = model_factory()
    cfg = deepcopy(run_cfg)
    cfg.model.module.model._target_ = (
        "morph.model.finetune.pocket.PocketConditionalDiTBackboneWithHeads"
    )
    cfg.model.backbone._target_ = (
        "morph.model.backbones.conditional_dit.ConditionalDiTBackbone"
    )
    cfg.model.backbone.ctx_dim = 16
    cfg.model.backbone.use_cross_attn = True
    cfg.model.backbone.coordinate_output_init_std = 0.01
    cfg.model.module.model.encoder_args = dict(
        _target_="morph.model.finetune.pocket.PocketContextEncoder",
        num_atom_types=4,
        num_charges=1,
        ctx_dim=16,
        num_attn_layers=1,
        nhead=4,
    )
    protein_vocab = {
        "atom_tokens": ["C", "N", "O", "S"],
        "edge_tokens": ["<NO_BOND>"],
        "charge_tokens": ["0"],
    }
    portable = OmegaConf.create(
        {
            "representation": "molecule",
            "data": {
                "hydrogen_mode": "implicit",
                "allow_charged": True,
                "n_atoms_strategy": "uniform",
                "uniform_n_atoms_padding": 0,
                "pocket_vocab": protein_vocab,
                "max_pocket_atoms": 512,
            },
            "model": {
                "module": {
                    "model": OmegaConf.to_container(
                        cfg.model.module.model, resolve=True
                    ),
                    "integrator": OmegaConf.to_container(
                        cfg.model.module.integrator, resolve=True
                    ),
                    "use_ema_for_eval": True,
                }
            },
        }
    )
    vocab = OmegaConf.to_container(base.vocab)
    empirical = Distributions(
        **{
            field: getattr(base.loss_weight_distributions, field)
            for field in Distributions.__dataclass_fields__
        }
    )
    data = prepare_model_data(portable, Vocab(**vocab), empirical)
    source = InferenceModule(portable, data).eval()
    # Make conditioning active so the backward test exercises the encoder too.
    with torch.no_grad():
        for block in source.model.backbone.cross_attn_blocks:
            block.attn_gate.fill_(0.3)
        source.model.backbone.dit.final_layer.linear.weight.normal_(std=0.01)
    current = deepcopy(source.model.state_dict())
    ema = deepcopy(current)
    ema[next(iter(ema))].add_(0.1)
    directory = tmp_path / "pocket_bundle"
    assets = directory / "assets"
    assets.mkdir(parents=True)
    for field, tokens in vocab.items():
        (assets / f"{field}.txt").write_text("\n".join(tokens) + "\n")
    torch.save(asdict(empirical), assets / "distributions.pt")
    metadata = {
        "dataset": "crossdocked",
        "variant": "implicit_h",
        "task": POCKET_TASK,
        "coordinate_std": 2.0,
        "pocket_vocab": protein_vocab,
        "checkpoints": [{"completed_epochs": 100, "filename": "final.ckpt"}],
        **vocab,
    }
    (directory / "metadata.json").write_text(json.dumps(metadata))
    (directory / "pocket_vocab.json").write_text(json.dumps(protein_vocab))
    OmegaConf.save(portable, directory / "config.yaml", resolve=True)
    # Neither historical training paths nor the frozen source should be needed.
    (directory / "training_config.yaml").write_text("missing: ${oc.env:UNSET_PATH}")
    torch.save(
        {
            "state_dict": {
                **{f"model.{key}": value for key, value in current.items()},
                **{f"model_ema.{key}": value for key, value in ema.items()},
            },
            "hyper_parameters": {
                "representation": "molecule",
                "use_ema_for_eval": True,
                "vocab": vocab,
                "distributions": {"coordinate_std": 2.0},
            },
            "optimizer_states": [{"historical_optimizer": True}],
        },
        directory / "final.ckpt",
    )
    graphs = batch[0].to_data_list()
    for graph in graphs:
        graph.contexts["pocket"] = make_chem_atomic(
            x=torch.randn(3, 3),
            a=torch.tensor([0, 1, 2]),
            c=torch.zeros(3, dtype=torch.long),
            e=torch.empty(0, dtype=torch.long),
            edge_index=torch.empty((2, 0), dtype=torch.long),
        )

    def no_dataset(*_args, **_kwargs):
        pytest.fail("Pocket policy loading must not access a training dataset")

    monkeypatch.setattr(Preprocessing, "_ensure_train_dataset", no_dataset)
    return directory, run_cfg, current, ema, ChemBatch.from_data_list(graphs)


@pytest.mark.parametrize("use_ema", [None, False])
def test_pocket_bundle_selects_trainable_weights_and_preserves_assets(
    pocket_bundle, use_ema
):
    directory, _, current, ema, batch = pocket_bundle
    module, cfg = load_pocket_policy(directory, use_ema=use_ema)
    torch.testing.assert_close(
        module.model.state_dict(), current if use_ema is False else ema, rtol=0, atol=0
    )
    assert not hasattr(module, "model_ema")
    assert not module.use_ema_for_eval
    assert all(p.requires_grad for p in module.model.parameters())
    assert cfg.data.pocket_vocab.atom_tokens == ["C", "N", "O", "S"]
    assert module.vocab.atom_tokens == ["C", "N"]
    assert module.distributions.coordinate_std == 2.0
    assert module.integrator.insertion_probability_ceiling == 1.0
    result = module.model(batch, torch.full((batch.num_graphs, 1), 0.5))
    result["pos_head"].square().sum().backward()
    for part in (module.model.encoder, module.model.backbone.cross_attn_blocks):
        grads = [p.grad for p in part.parameters() if p.grad is not None]
        assert grads
        assert all(torch.isfinite(g).all() for g in grads)
        assert any(torch.count_nonzero(g) for g in grads)
    reference = deepcopy(module).requires_grad_(False)
    assert all(not p.requires_grad for p in reference.parameters())
    assert all(p.requires_grad for p in module.parameters())


def test_pocket_checkpoint_roundtrip_restores_live_weights_sampler_and_provenance(
    pocket_bundle, tmp_path
):
    directory, _, _, _, batch = pocket_bundle
    module, _ = load_pocket_policy(directory)
    module.integrator.num_integration_steps = 7
    module.integrator.max_atoms = 80
    module.integrator.insertion_probability_ceiling = 0.99
    with torch.no_grad():
        next(module.model.parameters()).add_(0.2)
        expected = module.model(batch, torch.full((batch.num_graphs, 1), 0.5))
    path = tmp_path / "policy.pt"
    save_policy(module, path, TFPOConfig(), step=4, reward_ema=0.1)
    saved = torch.load(path, weights_only=False)
    assert saved["bundle_assets"]["task"] == POCKET_TASK
    assert saved["model_config"]["sampling"]["max_atoms"] == 80
    assert saved["step"] == 4
    assert all(key.startswith("model.") for key in saved["state_dict"])
    assert "optimizer_states" not in saved
    moved = tmp_path / "relocated_bundle"
    shutil.copytree(directory, moved)
    shutil.rmtree(directory)
    rebuilt, cfg = load_pocket_policy(moved, checkpoint=path)
    assert rebuilt.weights == "current"
    assert cfg.sampling.max_atoms == rebuilt.integrator.max_atoms == 80
    assert rebuilt.integrator.num_integration_steps == 7
    assert rebuilt.integrator.insertion_probability_ceiling == 0.99
    with torch.no_grad():
        actual = rebuilt.model(batch, torch.full((batch.num_graphs, 1), 0.5))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="model_ema"):
        load_checkpoint(rebuilt, path, use_ema=True)


@pytest.mark.parametrize("mismatch", ["ligand_tokens", "pocket_tokens", "scale"])
def test_pocket_bundle_rejects_mismatched_artifacts(pocket_bundle, mismatch):
    directory, *_ = pocket_bundle
    if mismatch == "ligand_tokens":
        (directory / "assets/atom_tokens.txt").write_text("N\nC\n")
        message = "atom_tokens"
    elif mismatch == "pocket_tokens":
        path = directory / "pocket_vocab.json"
        vocab = json.loads(path.read_text())
        vocab["atom_tokens"].reverse()
        path.write_text(json.dumps(vocab))
        message = "Pocket vocabulary"
    else:
        path = directory / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["coordinate_std"] = 9.0
        path.write_text(json.dumps(metadata))
        message = "Coordinate scale"
    with pytest.raises(ValueError, match=message):
        load_pocket_policy(directory)


def test_pocket_rl_checkpoint_rejects_changed_bundle_assets(pocket_bundle, tmp_path):
    directory, *_ = pocket_bundle
    module, _ = load_pocket_policy(directory)
    checkpoint = tmp_path / "policy.pt"
    save_policy(module, checkpoint, TFPOConfig(), step=1, reward_ema=0.0)
    stats_path = directory / "assets/distributions.pt"
    stats = torch.load(stats_path, weights_only=False)
    stats["n_atoms_distribution"] = stats["n_atoms_distribution"].flip(0)
    torch.save(stats, stats_path)
    with pytest.raises(ValueError, match="bundle assets"):
        load_pocket_policy(directory, checkpoint=checkpoint)


@pytest.mark.parametrize("mismatch", ["vocab", "coordinate_std", "representation"])
def test_pocket_checkpoint_identity_is_checked_before_loading(pocket_bundle, mismatch):
    directory, *_ = pocket_bundle
    path = directory / "final.ckpt"
    checkpoint = torch.load(path, weights_only=False)
    hyper = checkpoint["hyper_parameters"]
    if mismatch == "vocab":
        hyper["vocab"]["atom_tokens"].reverse()
        message = "atom_tokens"
    elif mismatch == "coordinate_std":
        hyper["distributions"]["coordinate_std"] = 3.0
        message = "coordinate scale"
    else:
        hyper["representation"] = "pointcloud"
        message = "representation"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match=message):
        load_pocket_policy(directory)


def test_pocket_runner_load_only_preserves_sampler_without_rollouts(
    pocket_bundle, tmp_path, monkeypatch
):
    directory, cfg, *_ = pocket_bundle
    cfg.rl.bundle = str(directory)
    cfg.rl.load_only = True
    cfg.rl.device = "cpu"
    cfg.rl.save = str(tmp_path / "inspection" / "policy.pt")
    # No training settings or private data are required for load-only mode.
    cfg.rl.n_updates = "???"
    cfg.rl.lr = "???"
    cfg.rl.max_atoms = "???"

    def no_rollouts(*_args, **_kwargs):
        pytest.fail("load_only must not construct source batches or train")

    monkeypatch.setattr("morph.rl.bundle._prior_loader", no_rollouts)
    monkeypatch.setattr("morph.rl.run_tfpo.train", no_rollouts)
    monkeypatch.setattr("morph.rl.run_tfpo.wandb.init", no_rollouts)
    info = run_from_cfg(cfg)
    assert info["load_only"]
    assert info["parameters"] == info["trainable_parameters"]
    assert info["insertion_probability_ceiling"] == 1.0
    saved = OmegaConf.load(tmp_path / "inspection/model_config.yaml")
    assert saved.data.pocket_vocab.atom_tokens == ["C", "N", "O", "S"]
    assert (tmp_path / "inspection/policy_summary.json").is_file()
    assert not (tmp_path / "inspection/policy.pt").exists()
    _, loader, _, _ = build_bundle_inputs(
        directory, batch_size=4, n_updates=1, load_only=True
    )
    assert loader is None


def test_pocket_runner_refuses_unconditioned_training(pocket_bundle):
    directory, cfg, *_ = pocket_bundle
    cfg.rl.bundle = str(directory)
    cfg.rl.device = "cpu"
    with pytest.raises(ValueError, match=r"rl\.pocket\.npz"):
        run_from_cfg(cfg)


def test_pocket_prior_uses_bundle_tokens_crop_scale_and_shared_groups(pocket_bundle):
    directory, *_ = pocket_bundle
    module, _ = load_pocket_policy(directory)
    # Crop nearest atoms without changing their order; protein S is absent from
    # the ligand vocabulary. Never recenter the protein on its own centroid.
    module.model_config.data.max_pocket_atoms = 3
    positions = np.array([[20, 0, 0], [0, 2, 0], [0, 0, 4], [1, 0, 0]])
    pocket = pocket_from_arrays(
        positions,
        ["C", "S", "O", "N"],
        module,
        pocket_id=17,
        lig_center=[10, 20, -3],
    )
    torch.testing.assert_close(pocket.x, torch.tensor(positions[1:] / 2).float())
    assert pocket.a.tolist() == [3, 2, 1]
    loader = PocketPriorLoader(module, pocket, batch_size=4, n_updates=2)
    assert len(loader) == 2
    batches = list(loader)
    for source, target in batches:
        assert set(source.contexts) == {"pocket"}
        assert set(source.num_nodes_per_graph.tolist()) <= {3, 4}
        assert source.contexts["pocket"].pocket_id.tolist() == [17] * 4
        grouped, _ = replicate_groups((source, target), 2)
        graphs = grouped.to_data_list()
        for start in (0, 2):
            torch.testing.assert_close(
                graphs[start].unpack(), graphs[start + 1].unpack()
            )
            torch.testing.assert_close(
                graphs[start].contexts["pocket"].x,
                graphs[start + 1].contexts["pocket"].x,
            )
        assert not torch.equal(graphs[0].x, graphs[2].x)
        graphs[0].contexts["pocket"].x.zero_()
        assert torch.count_nonzero(graphs[1].contexts["pocket"].x)
    assert not torch.equal(batches[0][0].x, batches[1][0].x)
    # The source prior has its own RNG stream, unaffected by rollout draws.
    torch.randn(500)
    torch.testing.assert_close(next(iter(loader))[0].unpack(), batches[0][0].unpack())


@pytest.mark.parametrize("explore", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pocket_rollout_records_pre_action_context_and_restores_frames(
    pocket_bundle, explore, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA allocation required")
    directory, *_ = pocket_bundle
    module, _ = load_pocket_policy(directory)
    module.to(device)
    pocket = pocket_from_arrays(
        [[1, 2, 3], [4, 1, 2], [-1, -2, 1]],
        ["S", "C", "N"],
        module,
        pocket_id=9,
        lig_center=[11, -7, 5],
    )
    batch = next(iter(PocketPriorLoader(module, pocket, batch_size=4, n_updates=1)))
    batch = tuple(mol.to(device) for mol in batch)
    batch = replicate_groups(batch, 2)
    # Include a nonzero initial recentering as well as later topology edits.
    batch[0].x += batch[0].x.new_tensor([2.0, -3.0, 1.0])
    original = batch[0].clone()
    cfg = TFPOConfig(
        num_integration_steps=4, group_size=2, sigma_explore=0.01, sigma_ins=0.01
    )
    before = []
    handle = module.model.register_forward_pre_hook(
        lambda _model, args: before.append(args[0].clone())
    )
    torch.manual_seed(91)
    try:
        trajectory = rollout_trajectory(module, batch, cfg, explore=explore)
    finally:
        handle.remove()
    assert len(before) == len(trajectory.steps) == 4
    assert any(step.trace.insertion is not None for step in trajectory.steps)
    assert any(step.trace.node_deletions.any() for step in trajectory.steps)
    for actual, step in zip(before, trajectory.steps, strict=True):
        torch.testing.assert_close(actual.unpack(), step.mol_t.unpack(), rtol=0, atol=0)
        torch.testing.assert_close(
            actual.contexts["pocket"].x,
            step.mol_t.contexts["pocket"].x,
            rtol=0,
            atol=0,
        )
        assert step.mol_t.contexts["pocket"].pocket_id.tolist() == [9] * 4
    torch.testing.assert_close(batch[0].unpack(), original.unpack(), rtol=0, atol=0)
    torch.testing.assert_close(
        batch[0].contexts["pocket"].x, original.contexts["pocket"].x
    )
    centered = restore_pocket_frame(trajectory, 2.0)
    receptor = restore_pocket_frame(trajectory, 2.0, receptor=True)
    torch.testing.assert_close(
        centered.contexts["pocket"].x, original.contexts["pocket"].x * 2
    )
    center = original.contexts["pocket"].lig_center
    torch.testing.assert_close(receptor.x, centered.x + center[centered.batch])
    torch.testing.assert_close(
        receptor.contexts["pocket"].x,
        original.contexts["pocket"].x * 2 + center[original.contexts["pocket"].batch],
    )
    # Placement preserves ligand-protein distances and leaves saved states alone.
    for graph, placed in zip(
        trajectory.mol_final.to_data_list(), receptor.to_data_list(), strict=True
    ):
        torch.testing.assert_close(
            torch.cdist(graph.x, graph.contexts["pocket"].x) * 2,
            torch.cdist(placed.x, placed.contexts["pocket"].x),
            atol=1e-5,
            rtol=1e-5,
        )
    torch.testing.assert_close(
        restore_pocket_frame(trajectory, 2).x, centered.x, rtol=0, atol=0
    )
    if not explore:
        torch.manual_seed(91)
        with torch.no_grad():
            production = module.sample(
                tuple(mol.clone() for mol in batch), 0, num_integration_steps=4
            )
        # Parallel centering reductions may differ by float32 rounding on CUDA.
        tolerance = {"rtol": 0, "atol": 1e-5 if device == "cuda" else 0}
        torch.testing.assert_close(
            production.x, trajectory.mol_final.x * 2, **tolerance
        )
        for name in ("a", "c", "e", "edge_index", "batch"):
            torch.testing.assert_close(
                getattr(production, name),
                getattr(trajectory.mol_final, name),
                rtol=0,
                atol=0,
            )
        torch.testing.assert_close(
            production.contexts["pocket"].x,
            trajectory.mol_final.contexts["pocket"].x * 2,
            **tolerance,
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pocket_replay_equal_logp_zero_kl_and_conditioning_gradients(
    pocket_bundle, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA allocation required")
    directory, _, _, _, initial = pocket_bundle
    module, _ = load_pocket_policy(directory)
    module.to(device)
    initial = initial.to(device)
    reference = deepcopy(module).requires_grad_(False)
    cfg = TFPOConfig(
        num_integration_steps=4, group_size=2, sigma_explore=0.01, sigma_ins=0.01
    )
    enabled = torch.backends.mha.get_fastpath_enabled()
    trajectory = rollout_trajectory(
        module, replicate_groups((initial, initial.clone()), 2), cfg
    )
    assert torch.backends.mha.get_fastpath_enabled() == enabled
    for step in trajectory.steps:
        predictions = forward_policy(module, step.mol_t, step.t)
        channels = action_log_probs(module, predictions, step, cfg)
        torch.testing.assert_close(
            sum(channels.values()), step.logp_old, rtol=0, atol=1e-5
        )
        with torch.no_grad():
            ref = action_log_probs(
                reference, forward_policy(reference, step.mol_t, step.t), step, cfg
            )
        torch.testing.assert_close(
            reference_kl(channels, ref, cfg)[0],
            torch.zeros_like(step.logp_old),
            atol=1e-6,
            rtol=0,
        )
        sum(channels.values()).mean().backward()
    for part in (module.model.encoder, module.model.backbone.cross_attn_blocks):
        grads = [p.grad for p in part.parameters() if p.grad is not None]
        assert grads
        assert all(g.isfinite().all() for g in grads)
        assert any(torch.count_nonzero(g) for g in grads)
    assert all(p.grad is None for p in reference.parameters())
    assert torch.backends.mha.get_fastpath_enabled() == enabled
    finals = trajectory.mol_final.to_data_list()
    assert not torch.equal(finals[0].x, finals[1].x)


def test_pocket_evaluation_resumes_only_matching_presets(pocket_bundle, tmp_path):
    from morph.rl.pocket_evaluation import sample_pockets  # noqa: PLC0415

    bundle, *_ = pocket_bundle
    prompt = tmp_path / "prompt.npz"
    np.savez(
        prompt,
        positions=np.eye(3),
        elements=["C", "N", "O"],
        pocket_id=0,
        lig_center=[2.0, 3.0, 4.0],
    )
    row = {"pocket_id": 0, "prompt": prompt.name, "sha256": {"prompt": sha256(prompt)}}
    (tmp_path / "manifest.json").write_text(json.dumps({"pockets": [row]}))
    output = tmp_path / "samples"
    kwargs = dict(count=2, batch_size=2, steps=2, device="cpu")
    sample_pockets(bundle, tmp_path, output, [0], **kwargs)
    saved = output / "pocket_000/samples.json"
    payload = json.loads(saved.read_text())
    assert payload["weights"] == "ema"
    assert payload["preset"] == active_preset()
    assert len(payload["attempts"]) == 2
    sample_pockets(bundle, tmp_path, output, [0], resume=True, **kwargs)
    payload["preset"] = "generation" if active_preset() != "generation" else "reference"
    saved.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Resume identity"):
        sample_pockets(bundle, tmp_path, output, [0], resume=True, **kwargs)


def test_pocket_inputs_and_missing_receptor_origin(pocket_bundle, tmp_path):
    directory, *_ = pocket_bundle
    module, _ = load_pocket_policy(directory)
    path = tmp_path / "pocket.npz"
    positions, elements = np.ones((3, 3)), np.array(["C", "N", "S"])
    np.savez(path, positions=positions, elements=elements, pocket_id=23)
    pocket = load_pocket_npz(path, module)
    assert pocket.pocket_id.item() == 23
    assert not pocket.has_lig_center.item()
    batch = next(iter(PocketPriorLoader(module, pocket, batch_size=2, n_updates=1)))
    trajectory = rollout_trajectory(module, batch, TFPOConfig(num_integration_steps=2))
    restore_pocket_frame(trajectory, 2.0)
    with pytest.raises(ValueError, match="known lig_center"):
        restore_pocket_frame(trajectory, 2.0, receptor=True)
    with pytest.raises(ValueError, match="Unsupported protein"):
        pocket_from_arrays(positions, ["C", "H", "N"], module)
    with pytest.raises(ValueError, match="finite"):
        pocket_from_arrays(positions * float("nan"), elements, module)
    batch[0].contexts.clear()
    with pytest.raises(ValueError, match="require a pocket"):
        rollout_trajectory(module, batch, TFPOConfig(num_integration_steps=2))

    class Dataset:
        def get_raw_pocket(self, index):
            assert index == 7
            return {"pos": positions, "elem": elements}

        def get_metadata(self, index):
            assert index == 7
            return {"lig_center": torch.tensor([10.0, 20.0, 30.0])}

    from_dataset = pocket_from_dataset(Dataset(), 7, module)
    assert from_dataset.has_lig_center.item()
    assert from_dataset.pocket_id.item() == 7
    torch.testing.assert_close(
        from_dataset.lig_center, torch.tensor([[10.0, 20.0, 30.0]])
    )


@pytest.mark.parametrize("guarded", [False, True])
def test_pocket_runner_completes_conditional_update_and_reload(
    pocket_bundle, tmp_path, monkeypatch, guarded
):
    directory, cfg, *_ = pocket_bundle
    path = tmp_path / "prompt.npz"
    np.savez(
        path,
        positions=np.eye(3),
        elements=np.array(["S", "O", "N"]),
        lig_center=[8.0, 4.0, -2.0],
        pocket_id=14,
    )
    cfg.rl.bundle = str(directory)
    cfg.rl.pocket.npz = str(path)
    cfg.rl.device = "cpu"
    cfg.rl.n_updates = 1
    cfg.rl.lr = 3e-6
    cfg.rl.max_atoms = 8
    cfg.data.datamodule.batch_size.test = 4
    cfg.rl.tfpo.group_size = 2
    cfg.rl.tfpo.num_integration_steps = 3
    cfg.rl.tfpo.replay_chunk_size = 2
    cfg.rl.tfpo.update_passes = 1
    cfg.rl.tfpo.kl_coef = 0.01
    cfg.rl.wandb.enabled = False
    cfg.rl.reward.wrappers.validity_gate.enabled = False
    cfg.rl.reward.wrappers.scaffold_diversity.enabled = False
    cfg.rl.save = str(tmp_path / "trained/policy.pt")
    cfg.rl.save_best = str(tmp_path / "trained/best.pt")
    if guarded:
        cfg.rl.best.metric = "guarded_affinity"
        cfg.rl.best.warmup_steps = 0
        build_reward = runner.build_reward

        def diagnostic_reward(*args):
            reward = build_reward(*args)

            def score(module, trajectory):
                rewards, metrics = reward(module, trajectory)
                return rewards, {
                    **metrics,
                    "vina_mean_valid": -6.0,
                    "gate/pass_fraction": 0.75,
                    "diversity/mean_pairwise_tanimoto": 0.4,
                }

            return score

        monkeypatch.setattr(runner, "build_reward", diagnostic_reward)
    info = run_from_cfg(cfg)
    assert info["completed_updates"] == 1
    assert info["grad_norm"] > 0
    assert info["ratio_mean"] == pytest.approx(1.0, abs=1e-5)
    assert info["loss_kl"] == pytest.approx(0.0, abs=1e-8)
    prompt = json.loads((tmp_path / "trained/pocket_prompt.json").read_text())
    assert prompt["pocket_id"] == 14
    assert prompt["lig_center"] == [8.0, 4.0, -2.0]
    policy, _ = load_pocket_policy(directory, checkpoint=cfg.rl.save)
    assert policy.integrator.num_integration_steps == 3
    assert policy.integrator.max_atoms == 8
    if guarded:
        assert info["checkpoint_selection"]["selected_update"] == 1
        best, _ = load_pocket_policy(directory, checkpoint=cfg.rl.save_best)
        torch.testing.assert_close(best.model.state_dict(), policy.model.state_dict())
        assert best.weights == "current"
