"""Optimization, group baselines, and reloadable live/EMA weights."""

import json
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import morph.rl.tfpo as tfpo
from morph.flow_matching.schedules import LinearSchedule
from morph.rl.config import TFPOConfig
from morph.rl.evaluation import evaluate_policy, summarize_attempts
from morph.rl.log_prob import CHANNELS
from morph.rl.replay import ReplayBatch
from morph.rl.rewards.atom_number import n_atoms_reward
from morph.rl.run_tfpo import configure_vina_benchmark, load_checkpoint
from morph.rl.sampling import _replay_attention, replicate_groups, rollout_trajectory
from morph.rl.selection import CheckpointSelector
from morph.rl.tfpo import (
    frozen_reference,
    group_advantages,
    reference_kl,
    save_policy,
    tfpo_step,
    train,
)


@pytest.mark.parametrize("efficient", [False, True])
def test_replay_attention_restores_backends(monkeypatch, efficient):
    monkeypatch.setenv("MORPH_PERFORMANCE", "tfpo" if efficient else "off")

    def settings():
        return (
            torch.backends.mha.get_fastpath_enabled(),
            torch.backends.cuda.math_sdp_enabled(),
            torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch.backends.cuda.flash_sdp_enabled(),
        )

    before = settings()
    with _replay_attention(False):
        assert settings() == before

    def interrupted():
        with _replay_attention():
            assert settings() == (False, True, efficient, False)
            with torch.no_grad(), _replay_attention():
                assert settings() == (False, True, efficient, False)
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        interrupted()
    assert settings() == before


def test_frozen_reference_owns_only_the_live_qm9_policy(model_factory):
    module, _, _ = model_factory()
    reference = frozen_reference(module)
    assert reference.model_ema is None
    assert module.model_ema is not None
    for current, frozen in zip(
        module.model.parameters(), reference.model.parameters(), strict=True
    ):
        assert current.requires_grad
        assert not frozen.requires_grad
        assert current.data_ptr() != frozen.data_ptr()
        torch.testing.assert_close(current, frozen, rtol=0, atol=0)


@pytest.mark.parametrize("omitted", [("node", "charge"), CHANNELS])
def test_batched_reference_kl_matches_independent_channels(omitted):
    cfg = TFPOConfig(kl_omit_pos=False, kl_omit_channels=omitted, log_ratio_clamp=2)
    policy = {
        name: torch.tensor([0.2, -4.0, 1.5], requires_grad=True) for name in CHANNELS
    }
    reference = {name: torch.tensor([-0.3, 0.1, 1.5]) for name in CHANNELS}
    total, channels = reference_kl(policy, reference, cfg)
    assert set(channels) == set(CHANNELS) - set(omitted)
    expected = torch.zeros(3)
    for name in channels:
        delta = (reference[name] - policy[name]).clamp(-2, 2)
        term = torch.expm1(delta) - delta
        torch.testing.assert_close(channels[name], term)
        expected = expected + term
    torch.testing.assert_close(total, expected)
    if channels:
        inputs = tuple(policy[name] for name in channels)
        torch.testing.assert_close(
            torch.autograd.grad(total.sum(), inputs),
            torch.autograd.grad(expected.sum(), inputs),
        )


def test_recipe_uses_current_qm9_groups_without_experimental_heads(model_factory):
    _, _, cfg = model_factory()
    assert cfg.data.dataset_name == "qm9"
    assert cfg.insertion_head.mode == "unimodal"
    assert cfg.rl.reward.name == "n_atoms"
    assert cfg.rl.reward.wrappers.validity_gate.enabled
    assert cfg.rl.reward.wrappers.scaffold_diversity.enabled
    assert cfg.data.datamodule.batch_size.test == 128
    assert cfg.integrator.integrator.exact_schedule_integration
    assert OmegaConf.is_missing(cfg.rl, "ckpt")
    assert set(cfg.rl.tfpo) == set(asdict(TFPOConfig()))
    assert "dt_head" not in str(cfg.heads)
    assert "prior_size" not in cfg.rl


def test_vina_recipe_enables_guarded_selection_and_allows_final_only(tmp_path):
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[2] / "configs"),
        version_base="1.1",
    ):
        cfg = compose(config_name="rl/tfpo_pocket_vina")
    assert OmegaConf.to_container(cfg.rl)["save_best"].endswith("/tfpo_best.pt")
    assert cfg.rl.best.metric == "guarded_affinity"
    assert cfg.rl.best.ema_beta == 0.9
    assert cfg.rl.best.warmup_steps == 20
    assert cfg.rl.best.pass_floor == 0.30
    assert cfg.rl.best.tanimoto_ceiling == 0.80
    asset = tmp_path / "asset"
    asset.write_bytes(b"manifest fixture")
    keys = ("prompt", "receptor", "prepared_receptor")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "pockets": [
                    {
                        "pocket_id": 0,
                        "lig_center": [0, 1, 2],
                        **dict.fromkeys(keys, "asset"),
                        "sha256": dict.fromkeys(
                            keys, sha256(asset.read_bytes()).hexdigest()
                        ),
                    }
                ]
            }
        )
    )
    cfg.rl.benchmark_root = str(tmp_path)
    cfg.rl.save_best = str(tmp_path / "best.pt")
    configure_vina_benchmark(cfg)
    assert cfg.rl.reward.center == [0, 1, 2]
    cfg.rl.best.metric = "reward_mean"
    with pytest.raises(ValueError, match="guarded_affinity"):
        configure_vina_benchmark(cfg)
    cfg.rl.save_best = None
    configure_vina_benchmark(cfg)


def test_grouping_preserves_shared_source_and_rollout_budget(model_factory):
    _, batch, _ = model_factory()
    initial, target = replicate_groups(batch, 2)
    assert initial.num_graphs == target.num_graphs == 4
    graphs = initial.to_data_list()
    torch.testing.assert_close(graphs[0].x, graphs[1].x)
    torch.testing.assert_close(graphs[2].x, graphs[3].x)
    rewards = torch.tensor([1.0, 3.0, 10.0, 12.0])
    actual = group_advantages(rewards, 2)
    torch.testing.assert_close(actual[:2], actual[2:])
    torch.testing.assert_close(group_advantages(torch.ones(4), 2), torch.zeros(4))
    with pytest.raises(ValueError, match="divisible"):
        replicate_groups(batch, 3)


@pytest.mark.parametrize("chunk_size", [1, 2])
def test_tfpo_update_changes_live_policy_and_keeps_reference_frozen(
    model_factory, chunk_size
):
    module, batch, _ = model_factory()
    cfg = TFPOConfig(
        num_integration_steps=3,
        group_size=2,
        update_passes=2,
        replay_chunk_size=chunk_size,
    )
    reference = deepcopy(module).requires_grad_(False)
    before = {name: value.clone() for name, value in module.model.state_dict().items()}
    reference_before = deepcopy(reference.model.state_dict())
    optimizer = torch.optim.Adam(module.model.parameters(), lr=1e-4)

    def varied_reward(_module, trajectory):
        # Synthetic terminal property with variation even when counts tie.
        mol = trajectory.mol_final
        per_node = mol.x.square().sum(-1)
        return torch.zeros(mol.num_graphs).scatter_add_(0, mol.batch, per_node), {}

    info = tfpo_step(module, batch, cfg, optimizer, varied_reward, ref_module=reference)
    assert info["pass_1/ratio_mean"] == pytest.approx(1, abs=1e-5)
    assert info["pass_1/clip_fraction"] == 0
    for name in ("ratio_mean", "clip_fraction", "loss_kl", "loss_ppo", "grad_norm"):
        assert info[name] == pytest.approx(
            (info[f"pass_1/{name}"] + info[f"pass_2/{name}"]) / 2
        )
    expected_channels = {
        "pos",
        "node",
        "edge",
        "charge",
        "ins_gate",
        "ins_node",
        "ins_e_ext",
        "ins_e_ii",
    }
    kl_keys = {key for key in info if key.startswith("kl/")} - {"kl/total"}
    drift_keys = {key for key in info if key.startswith("logratio/")}
    assert kl_keys == {f"kl/{name}" for name in expected_channels - {"pos"}}
    assert drift_keys == {f"logratio/{name}" for name in expected_channels}
    assert all(info[key] >= 0 for key in kl_keys | drift_keys)
    # loss_kl is the same per-channel k3, scaled by kl_coef and summed.
    assert info["loss_kl"] == pytest.approx(cfg.kl_coef * info["kl/total"], rel=1e-6)
    # Pass one replays the rollout policy exactly; pass two has moved.
    assert max(info[key] for key in drift_keys) > 0
    assert info["grad_norm"] > 0
    assert info["adv_abs_mean"] > 0
    assert all(torch.isfinite(torch.tensor(value)) for value in info.values())
    assert any(
        not torch.equal(value, before[name])
        for name, value in module.model.state_dict().items()
    )
    torch.testing.assert_close(
        reference.model.state_dict(), reference_before, rtol=0, atol=0
    )
    assert all(parameter.grad is None for parameter in reference.parameters())
    assert all(parameter.grad is None for parameter in module.model_ema.parameters())


@pytest.mark.parametrize("head", ["unimodal", "gmm"])
@pytest.mark.parametrize("mode", ["reference", "tfpo"])
def test_uneven_replay_chunks_preserve_gradients(
    model_factory, head, monkeypatch, mode
):
    monkeypatch.setenv("MORPH_PERFORMANCE", "reference")
    module, batch, _ = model_factory(head)
    reference = frozen_reference(module)

    def reward(_module, trajectory):
        mol = trajectory.mol_final
        per_node = mol.x.square().sum(-1)
        return torch.zeros(mol.num_graphs).scatter_add_(0, mol.batch, per_node), {}

    def gradients(chunk_size):
        policy = deepcopy(module)
        cfg = TFPOConfig(
            num_integration_steps=4,
            group_size=2,
            update_passes=1,
            replay_chunk_size=chunk_size,
        )
        optimizer = torch.optim.SGD(policy.model.parameters(), lr=1e-4)
        torch.manual_seed(691)
        info = tfpo_step(policy, batch, cfg, optimizer, reward, ref_module=reference)
        assert info["grad_norm"] > 0
        assert info["ratio_mean"] == pytest.approx(1, abs=1e-5)
        return info["grad_norm"], {
            name: p.grad for name, p in policy.model.named_parameters()
        }

    expected = gradients(1)
    monkeypatch.setenv("MORPH_PERFORMANCE", mode)
    for size in [1, 3, 4]:
        torch.testing.assert_close(gradients(size), expected, atol=1e-5, rtol=1e-4)


def test_replay_cache_is_local_to_the_snapshot_and_policy(model_factory):
    module, batch, _ = model_factory()
    cfg = TFPOConfig(num_integration_steps=3, group_size=2)
    steps = rollout_trajectory(module, batch, cfg).steps
    single = ReplayBatch.pack(steps[:1])
    assert not hasattr(steps[0].mol_t, "_replay_layout")
    assert single.state.mol_t._replay_layout[0] is single.triu
    assert single.state.mol_t.x is steps[0].mol_t.x
    packed = ReplayBatch.pack(steps)
    reference = frozen_reference(module)
    reference.integrator.exact_schedule_integration = False
    with torch.no_grad():
        first = packed._step_masses(reference.integrator, steps)
    policy = packed._step_masses(module.integrator, steps)
    assert policy is not first
    assert packed._step_masses(module.integrator, steps) is policy
    for name in ("substitution", "edge_substitution", "deletion", "insertion"):
        expected = torch.cat(
            [
                getattr(
                    module.integrator.schedule_step_masses(
                        s.t, s.dt, is_final=s.is_final
                    ),
                    name,
                )
                for s in steps
            ]
        )
        torch.testing.assert_close(getattr(policy, name), expected, rtol=0, atol=0)
    # A user-defined schedule can depend on call order.
    custom = deepcopy(module.integrator)

    class StatefulSchedule(LinearSchedule):
        pass

    custom.ins_schedule = StatefulSchedule()
    assert packed._step_masses(custom, steps) is not packed._step_masses(custom, steps)


def test_invalid_chunk_reports_step_before_optimizer(model_factory, monkeypatch):
    module, batch, _ = model_factory()
    monkeypatch.setenv("MORPH_PERFORMANCE", "tfpo")
    original = tfpo.ReplayBatch.score

    def invalid(self, *args):
        rows = original(self, *args)
        rows[1]["node"] = rows[1]["node"] * float("nan")
        return rows

    monkeypatch.setattr(tfpo.ReplayBatch, "score", invalid)
    optimizer = torch.optim.Adam(module.model.parameters(), lr=1e-4)
    cfg = TFPOConfig(
        num_integration_steps=3, replay_chunk_size=3, kl_coef=0, group_size=2
    )
    with pytest.raises(FloatingPointError, match="rollout step 1"):
        tfpo_step(module, batch, cfg, optimizer, n_atoms_reward)
    assert not optimizer.state


def test_replay_requires_positive_chunk_size():
    with pytest.raises(ValueError, match="replay_chunk_size"):
        TFPOConfig(replay_chunk_size=0)


def test_checkpoint_roundtrip_keeps_trained_weights_and_representation(
    model_factory, tmp_path
):
    module, _, _ = model_factory()
    cfg = TFPOConfig(num_integration_steps=2)
    with torch.no_grad():
        next(module.model.parameters()).add_(0.1)
    before = deepcopy(module.model.state_dict())
    path = tmp_path / "tfpo.pt"
    save_policy(module, path, cfg, step=3, reward_ema=5.0)
    rebuilt, _, _ = model_factory()
    load_checkpoint(rebuilt, path)
    torch.testing.assert_close(rebuilt.model.state_dict(), before, rtol=0, atol=0)
    torch.testing.assert_close(rebuilt.model_ema.state_dict(), before, rtol=0, atol=0)
    assert not rebuilt.use_ema_for_eval
    assert not any(p.requires_grad for p in rebuilt.model_ema.parameters())
    checkpoint = torch.load(path, weights_only=False)
    assert checkpoint["optimizer_steps"] == 3 * cfg.update_passes
    checkpoint["hyper_parameters"]["representation"] = "pointcloud"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="representation"):
        load_checkpoint(rebuilt, path)


def test_base_checkpoint_initializes_from_ema(model_factory, tmp_path):
    module, _, _ = model_factory()
    with torch.no_grad():
        next(module.model_ema.parameters()).add_(0.2)
    expected = deepcopy(module.model_ema.state_dict())
    path = tmp_path / "base.ckpt"
    torch.save(
        {
            "state_dict": module.state_dict(),
            "hyper_parameters": {
                "representation": "molecule",
                "use_ema_for_eval": True,
            },
        },
        path,
    )
    load_checkpoint(module, path)
    torch.testing.assert_close(module.model.state_dict(), expected, rtol=0, atol=0)


def test_train_cycles_loader_and_saves_best_and_final(model_factory, tmp_path):
    module, batch, _ = model_factory()
    cfg = TFPOConfig(num_integration_steps=2, group_size=2, update_passes=1, kl_coef=0)
    info = train(
        module,
        [batch],
        cfg,
        reward_fn=n_atoms_reward,
        n_updates=2,
        lr=1e-4,
        save_path=tmp_path / "last.pt",
        best_save_path=tmp_path / "best.pt",
        best_warmup_steps=0,
    )
    assert info["rollout_steps"] == 2
    assert (tmp_path / "last.pt").is_file()
    assert (tmp_path / "best.pt").is_file()


def test_periodic_saves_commit_to_budgets_without_duplicating_final(
    model_factory, tmp_path
):
    module, batch, _ = model_factory()
    cfg = TFPOConfig(num_integration_steps=2, group_size=2, update_passes=1, kl_coef=0)
    info = train(
        module,
        [batch],
        cfg,
        reward_fn=n_atoms_reward,
        n_updates=4,
        lr=1e-4,
        save_path=tmp_path / "last.pt",
        save_every=2,
    )
    # Update 4 is the final checkpoint, so only update 2 is written separately.
    assert info["periodic_checkpoints"] == [str(tmp_path / "last_0002.pt")]
    assert (tmp_path / "last_0002.pt").is_file()
    assert not (tmp_path / "last_0004.pt").exists()
    assert (
        torch.load(tmp_path / "last_0002.pt", map_location="cpu", weights_only=False)[
            "step"
        ]
        == 2
    )


def test_periodic_saves_require_a_final_path(model_factory, tmp_path):
    module, batch, _ = model_factory()
    cfg = TFPOConfig(num_integration_steps=2, group_size=2, update_passes=1, kl_coef=0)
    with pytest.raises(ValueError, match="save_every"):
        train(
            module,
            [batch],
            cfg,
            reward_fn=n_atoms_reward,
            n_updates=2,
            lr=1e-4,
            save_every=1,
        )


def _affinity_info(vina=-6.0, passing=0.30, tanimoto=0.80):
    return {
        "reward_mean": 100.0,
        "vina_mean_valid": vina,
        "gate/pass_fraction": passing,
        "diversity/mean_pairwise_tanimoto": tanimoto,
    }


def test_guarded_selection_matches_legacy_ema_and_warmup():
    selector = CheckpointSelector("guarded_affinity", warmup_steps=20)
    trace = [
        _affinity_info(vina=-4 - i / 10, passing=0.1 if i % 7 == 0 else 0.5)
        for i in range(50)
    ]
    ema, best, selected = None, -float("inf"), None
    for step, metrics in enumerate(trace):
        eligible = metrics["gate/pass_fraction"] >= 0.3
        if eligible:
            score = -metrics["vina_mean_valid"]
            ema = score if ema is None else 0.9 * ema + (1 - 0.9) * score
        save = eligible and step >= 20 and ema > best
        if save:
            best, selected = ema, step + 1
        assert selector.observe(metrics, completed_updates=step + 1) == save
        assert selector.ema == ema
        assert selector.selected_update == selected
    assert selector.summary()["selected_ema"] == best


def test_guarded_selection_first_save_is_update_21_and_ties_do_not_replace():
    selector = CheckpointSelector("guarded_affinity", warmup_steps=20)
    for update in range(1, 21):
        assert not selector.observe(_affinity_info(), completed_updates=update)
    assert selector.ema == 6
    assert selector.observe(_affinity_info(), completed_updates=21)
    assert not selector.observe(_affinity_info(), completed_updates=22)
    assert selector.selected_update == 21


@pytest.mark.parametrize(
    "metric,value",
    [
        ("gate/pass_fraction", 0.2999),
        ("gate/pass_fraction", float("nan")),
        ("diversity/mean_pairwise_tanimoto", 0.8001),
        ("diversity/mean_pairwise_tanimoto", None),
        ("diversity/mean_pairwise_tanimoto", float("nan")),
        ("vina_mean_valid", None),
        ("vina_mean_valid", float("inf")),
    ],
)
def test_guard_rejections_freeze_ema_and_checkpoint(metric, value):
    selector = CheckpointSelector("guarded_affinity", warmup_steps=0)
    assert selector.observe(_affinity_info(), completed_updates=1)
    bad = _affinity_info(vina=-100)
    bad[metric] = value
    assert not selector.observe(bad, completed_updates=2)
    assert selector.ema == 6
    assert selector.selected_update == 1
    assert selector.eligible_batches == 1
    assert not selector.admissible


@pytest.mark.parametrize("warmup,passing", [(1, 0.30), (20, 0.30), (0, 0.1)])
def test_guarded_training_saves_selected_live_weights_without_final_fallback(
    model_factory, tmp_path, monkeypatch, warmup, passing
):
    module, batch, _ = model_factory()
    trace = iter(
        [
            _affinity_info(vina=-4, passing=passing),
            _affinity_info(vina=-8, passing=passing),
            _affinity_info(vina=-100, passing=0.1),
            _affinity_info(vina=-5, passing=passing),
        ]
    )

    def step(module, *_args, **_kwargs):
        with torch.no_grad():
            next(module.model.parameters()).add_(1)
        return next(trace)

    monkeypatch.setattr(tfpo, "tfpo_step", step)
    before = next(module.model.parameters()).detach().clone()
    final_path, best_path = tmp_path / "final.pt", tmp_path / "best.pt"
    info = train(
        module,
        [batch],
        TFPOConfig(kl_coef=0),
        reward_fn=n_atoms_reward,
        n_updates=4,
        lr=1e-4,
        save_path=final_path,
        best_save_path=best_path,
        best_metric="guarded_affinity",
        best_warmup_steps=warmup,
        best_ema_beta=0,
    )
    final = torch.load(final_path, weights_only=False)
    assert final["step"] == 4
    assert final["checkpoint_selection"] == info["checkpoint_selection"]
    load_checkpoint(module, final_path)
    torch.testing.assert_close(next(module.model.parameters()), before + 4)
    if warmup == 1:
        best = torch.load(best_path, weights_only=False)
        assert best["step"] == 2
        assert best["checkpoint_selection"]["selected_update"] == 2
        assert best["checkpoint_selection"]["selected_rollout_policy_update"] == 1
        assert best["checkpoint_selection"]["selected_ema"] == 8
        assert info["checkpoint_selection"]["selected_update"] == 2
        load_checkpoint(module, best_path)
        torch.testing.assert_close(next(module.model.parameters()), before + 2)
    else:
        assert not best_path.exists()
        assert info["checkpoint_selection"]["status"] == "no_eligible_checkpoint"
    json.dumps(info, allow_nan=False)


def test_guarded_training_never_reuses_stale_best(model_factory, tmp_path):
    module, batch, _ = model_factory()
    best = tmp_path / "best.pt"
    best.write_bytes(b"old checkpoint")
    with pytest.raises(FileExistsError, match="stale guarded"):
        train(
            module,
            [batch],
            TFPOConfig(),
            reward_fn=n_atoms_reward,
            n_updates=1,
            lr=1e-4,
            best_save_path=best,
            best_metric="guarded_affinity",
        )
    assert best.read_bytes() == b"old checkpoint"


@pytest.mark.parametrize("warmup,expected_best_step", [(0, 2), (10, 3)])
def test_time_budget_saves_actual_progress_and_best_weights(
    model_factory, tmp_path, monkeypatch, warmup, expected_best_step
):
    module, batch, _ = model_factory()
    cfg = TFPOConfig(kl_coef=0)
    clock = iter([0.0, 1.0, 2.0, 3.0])
    rewards = iter([4.0, 8.0, 2.0])
    monkeypatch.setattr(tfpo, "monotonic", lambda: next(clock))

    def step(module, *_args, **_kwargs):
        with torch.no_grad():
            next(module.model.parameters()).add_(1)
        return {"reward_mean": next(rewards)}

    monkeypatch.setattr(tfpo, "tfpo_step", step)
    before = next(module.model.parameters()).detach().clone()
    info = train(
        module,
        [batch],
        cfg,
        reward_fn=n_atoms_reward,
        n_updates=20,
        lr=1e-4,
        save_path=tmp_path / "last.pt",
        best_save_path=tmp_path / "best.pt",
        best_warmup_steps=warmup,
        best_ema_beta=0,
        max_seconds=2.5,
    )
    assert info["completed_updates"] == 3
    assert info["stopped_for_time"]
    assert info["training_seconds"] == 3
    final = torch.load(tmp_path / "last.pt", weights_only=False)
    best = torch.load(tmp_path / "best.pt", weights_only=False)
    assert final["step"] == 3
    assert best["step"] == expected_best_step
    load_checkpoint(module, tmp_path / "best.pt")
    torch.testing.assert_close(
        next(module.model.parameters()), before + expected_best_step
    )


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf")])
def test_invalid_time_budget_fails_before_training(model_factory, budget):
    module, batch, _ = model_factory()
    with pytest.raises(ValueError, match="max_seconds"):
        train(
            module,
            [batch],
            TFPOConfig(),
            reward_fn=n_atoms_reward,
            n_updates=1,
            lr=1e-4,
            max_seconds=budget,
        )


def test_unsupported_experimental_configuration_fails():
    with pytest.raises(TypeError):
        TFPOConfig(dt_as_action=True)
    with pytest.raises(TypeError):
        TFPOConfig(prior_size_mode="learned")
    with pytest.raises(ValueError, match="positive"):
        TFPOConfig(sigma_explore=0)


def test_size_metrics_do_not_drop_invalid_or_empty_attempts():
    rows = [
        {"n_atoms": 40, "valid": True, "at_cap": False, "smiles": "C"},
        {"n_atoms": 40, "valid": True, "at_cap": False, "smiles": "C"},
        {"n_atoms": 100, "valid": False, "at_cap": True, "smiles": None},
        {"n_atoms": 0, "valid": False, "at_cap": False, "smiles": None},
    ]
    result = summarize_attempts(rows)
    assert result["n_atoms_mean"] == 45
    assert result["n_atoms_mean_valid"] == 40
    assert result["validity_gated_size_mean"] == 20
    assert result["validity"] == 0.5
    assert result["unique_fraction_valid"] == 0.5
    assert result["cap_fraction"] == 0.25
    assert result["valid_cap_count"] == 0
    invalid = summarize_attempts(rows[2:])
    assert invalid["n_atoms_mean_valid"] is None
    assert invalid["unique_fraction_valid"] is None
    json.dumps(invalid, allow_nan=False)


def test_evaluation_runs_production_sampler_and_keeps_all_attempts(
    model_factory, tmp_path, monkeypatch
):
    module, _, cfg = model_factory()
    module.integrator.num_integration_steps = 2
    module.integrator.max_atoms = 8
    cfg.data.uniform_n_atoms_padding = 0
    calls = []
    sample = module.sample

    def record_sample(*args, **kwargs):
        assert kwargs.get("position_update") is None
        assert kwargs.get("insertion_position_update") is None
        calls.append(1)
        return sample(*args, **kwargs)

    monkeypatch.setattr(module, "sample", record_sample)
    report = evaluate_policy(
        module,
        cfg,
        checkpoint=tmp_path / "test.pt",
        output_dir=tmp_path / "eval",
        n_mols_per_seed=5,
        seeds=[42, 1042],
        batch_size=2,
    )
    assert len(calls) == 6
    assert report["summary"]["n_attempts"] == 10
    assert not report["rl_exploration"]
    assert report["num_integration_steps"] == 2
    for seed in (42, 1042):
        saved = json.loads((tmp_path / "eval" / f"seed_{seed}.json").read_text())
        assert len(saved["attempts"]) == 5
        assert [row["attempt_index"] for row in saved["attempts"]] == list(range(5))
    assert (tmp_path / "eval" / "results.json").is_file()
    with pytest.raises(ValueError, match="distinct"):
        evaluate_policy(
            module,
            cfg,
            checkpoint="unused",
            output_dir=tmp_path / "duplicate",
            n_mols_per_seed=1,
            seeds=[42, 42],
            batch_size=1,
        )


ARM_A_CHANNELS = ("node", "ins_gate", "ins_node", "ins_e_ext", "ins_e_ii")


def test_score_omit_channels_keeps_the_ratio_consistent(model_factory):
    module, batch, _ = model_factory()
    cfg = TFPOConfig(
        num_integration_steps=3,
        group_size=2,
        update_passes=2,
        score_omit_channels=ARM_A_CHANNELS,
        kl_omit_channels=ARM_A_CHANNELS,
    )
    reference = deepcopy(module).requires_grad_(False)
    optimizer = torch.optim.Adam(module.model.parameters(), lr=1e-4)

    def varied_reward(_module, trajectory):
        mol = trajectory.mol_final
        per_node = mol.x.square().sum(-1)
        return torch.zeros(mol.num_graphs).scatter_add_(0, mol.batch, per_node), {}

    info = tfpo_step(module, batch, cfg, optimizer, varied_reward, ref_module=reference)
    # The rollout total is filtered the same way, so replaying the unchanged
    # policy still gives a unit ratio. A one-sided filter breaks this.
    assert info["pass_1/ratio_mean"] == pytest.approx(1, abs=1e-5)
    assert info["pass_1/clip_fraction"] == 0
    # Omitted channels leave the anchor but stay observable as drift.
    for name in ARM_A_CHANNELS:
        assert f"kl/{name}" not in info
        assert f"logratio/{name}" in info
    assert "kl/edge" in info
    assert "kl/charge" in info
    # The insertion gate's own head is scored by no retained channel.
    gate = module.model.heads.heads.ins_rate_head
    assert all(p.grad is None or not p.grad.any() for p in gate.parameters())


def test_omission_rejects_unknown_or_total_channel_sets():
    with pytest.raises(ValueError, match="unknown channels"):
        TFPOConfig(score_omit_channels=("ins_gmm",))
    with pytest.raises(ValueError, match="unknown channels"):
        TFPOConfig(kl_omit_channels=("gmm",))
    with pytest.raises(ValueError, match="repeats"):
        TFPOConfig(score_omit_channels=("node", "node"))
    with pytest.raises(ValueError, match="leave a channel"):
        TFPOConfig(score_omit_channels=CHANNELS)
