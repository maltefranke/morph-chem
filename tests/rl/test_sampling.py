"""Integration parity, exact action probabilities and replay through topology edits."""

from copy import deepcopy
from dataclasses import asdict, fields, is_dataclass, replace
from functools import partial

import pytest
import torch

from morph.dataset.core.atomic_data import filter_nodes
from morph.rl.config import TFPOConfig
from morph.rl.log_prob import action_log_probs, insertion_log_prob
from morph.rl.sampling import (
    StepData,
    _explore_insertions,
    _explore_positions,
    forward_policy,
    rollout_trajectory,
)
from morph.rl.tfpo import reference_kl


@pytest.mark.parametrize("head", ["unimodal", "gmm"])
@pytest.mark.parametrize("exact", [True, False])
def test_rollout_matches_production_with_exploration_disabled(
    model_factory, head, exact, monkeypatch
):
    module, batch, _ = model_factory(head)
    module.integrator.exact_schedule_integration = exact
    cfg = TFPOConfig(num_integration_steps=4, group_size=2)
    original = deepcopy(batch[0])
    torch.manual_seed(91)
    # A rollout records every step, including intermediate charge draws.
    # Compare with that same RNG stream even under the generation preset.
    with torch.no_grad(), monkeypatch.context() as reference:
        reference.setenv("MORPH_PERFORMANCE", "reference")
        production = module.sample((batch[0].clone(), batch[1].clone()), 0)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(91)
    rollout = rollout_trajectory(module, batch, cfg, explore=False)
    torch.testing.assert_close(torch.get_rng_state(), expected_rng, atol=0, rtol=0)
    actual = rollout.mol_final
    torch.testing.assert_close(
        actual.x * module.distributions.coordinate_std, production.x
    )
    for name in ("a", "c", "e", "edge_index", "batch"):
        torch.testing.assert_close(
            getattr(actual, name), getattr(production, name), rtol=0, atol=0
        )
    torch.testing.assert_close(batch[0].x, original.x, rtol=0, atol=0)
    assert len(rollout.steps) == 4
    assert rollout.steps[-1].is_final
    assert all(step.logp_old is None for step in rollout.steps)


@pytest.mark.parametrize("head", ["unimodal", "gmm"])
@pytest.mark.parametrize("record_steps", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_production_sampler_options_match_exploring_rollout(
    model_factory, head, record_steps, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA allocation required")
    module, batch, _ = model_factory(head)
    module.to(device)
    batch = tuple(mol.to(device) for mol in batch)
    cfg = TFPOConfig(num_integration_steps=3, group_size=2)
    assert module.integrator.num_integration_steps == 4
    torch.manual_seed(91)
    expected = rollout_trajectory(module, batch, cfg)
    expected_rng = torch.get_rng_state()
    expected_cuda_rng = torch.cuda.get_rng_state() if device == "cuda" else None
    assert any(step.trace.insertion is not None for step in expected.steps)
    observed_steps = []
    # CUDA scatter reductions used for centering and log-probability sums can
    # differ by a few float32 rounding bits even between identical RL runs.
    tolerance = (
        {"rtol": 1e-6, "atol": 1e-5} if device == "cuda" else {"rtol": 0, "atol": 0}
    )

    def record(trace):
        step = expected.steps[len(observed_steps)]
        torch.testing.assert_close(
            trace.mol_t.unpack(), step.mol_t.unpack(), **tolerance
        )
        torch.testing.assert_close(
            asdict(trace.integration), asdict(step.trace), **tolerance
        )
        torch.testing.assert_close(trace.t, step.t, rtol=0, atol=0)
        assert trace.dt == step.dt
        assert trace.is_final == step.is_final
        recorded = StepData(
            trace.mol_t, trace.t, trace.dt, trace.is_final, trace.integration
        )
        logp = sum(action_log_probs(module, trace.preds, recorded, cfg).values())
        torch.testing.assert_close(logp, step.logp_old, **tolerance)
        if trace.is_final:
            torch.testing.assert_close(
                trace.mol_t_next.unpack(), expected.mol_final.unpack(), **tolerance
            )
        observed_steps.append(trace.is_final)

    torch.manual_seed(91)
    with torch.no_grad():
        actual = module.sample(
            tuple(mol.clone() for mol in batch),
            batch_idx=0,
            num_integration_steps=cfg.num_integration_steps,
            position_update=partial(_explore_positions, sigma=cfg.sigma_explore),
            insertion_position_update=(
                partial(_explore_insertions, sigma=cfg.sigma_ins)
                if head == "unimodal"
                else None
            ),
            sampling_step_callback=record if record_steps else None,
        )
    torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
    if device == "cuda":
        torch.testing.assert_close(
            torch.cuda.get_rng_state(), expected_cuda_rng, rtol=0, atol=0
        )
    torch.testing.assert_close(
        actual.x,
        expected.mol_final.x * module.distributions.coordinate_std,
        **tolerance,
    )
    for name in ("a", "c", "e", "edge_index", "batch"):
        torch.testing.assert_close(
            getattr(actual, name), getattr(expected.mol_final, name), rtol=0, atol=0
        )
    assert observed_steps == ([False, False, True] if record_steps else [])
    assert module.integrator.num_integration_steps == 4


@pytest.mark.parametrize("head", ["unimodal", "gmm"])
@pytest.mark.parametrize("renoise", [True, False])
def test_replay_has_equal_logp_zero_kl_and_finite_gradients(
    model_factory, head, renoise
):
    module, batch, _ = model_factory(head)
    module.integrator.renoise_insertions = renoise
    cfg = TFPOConfig(num_integration_steps=4, group_size=2)
    reference = deepcopy(module).requires_grad_(False)
    trajectory = rollout_trajectory(module, batch, cfg)
    assert any(step.trace.insertion is not None for step in trajectory.steps)
    saw_inserted_pair = False
    for step in trajectory.steps:
        predictions = forward_policy(module, step.mol_t, step.t)
        actual = action_log_probs(module, predictions, step, cfg)
        torch.testing.assert_close(
            sum(actual.values()), step.logp_old, rtol=0, atol=1e-5
        )
        with torch.no_grad():
            ref = action_log_probs(
                reference, forward_policy(reference, step.mol_t, step.t), step, cfg
            )
        torch.testing.assert_close(
            reference_kl(actual, ref, cfg)[0],
            torch.zeros_like(step.logp_old),
            atol=1e-6,
            rtol=0,
        )
        assert all(torch.isfinite(value).all() for value in actual.values())
        sum(actual.values()).mean().backward()
        insertion = step.trace.insertion
        saw_inserted_pair |= (
            insertion is not None and insertion.bonds_between_inserted is not None
        )
    assert saw_inserted_pair
    grads = [p.grad for p in module.model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(grad).all() for grad in grads)
    assert any(torch.count_nonzero(grad) for grad in grads)
    assert all(p.grad is None for p in module.model_ema.parameters())


@pytest.mark.parametrize("head", ["unimodal", "gmm"])
def test_rollout_owns_normalized_snapshots_after_sampling(
    model_factory, monkeypatch, head
):
    module, batch, _ = model_factory(head)
    module.distributions.coordinate_std = 2.7
    module.model.train()
    original = tuple(mol.clone() for mol in batch)
    cfg = TFPOConfig(num_integration_steps=4, group_size=2)
    sample = module.sample
    events, outputs, finals, forwards = [], [], [], []

    def observe_sample(*args, **kwargs):
        collect = kwargs["sampling_step_callback"]

        def observe(event):
            assert not torch.is_grad_enabled()
            assert not module.model.training
            collect(event)
            events.append(event)
            if event.is_final:
                finals.append(event.mol_t_next.clone())

        result = sample(*args, **dict(kwargs, sampling_step_callback=observe))
        outputs.append(result)
        return result

    monkeypatch.setattr(module, "sample", observe_sample)
    handle = module.model.register_forward_hook(lambda *_: forwards.append(True))
    try:
        trajectory = rollout_trajectory(module, batch, cfg)
    finally:
        handle.remove()
    assert len(outputs) == len(finals) == 1
    assert len(events) == len(forwards) == cfg.num_integration_steps
    torch.testing.assert_close(
        trajectory.mol_final.unpack(), finals[0].unpack(), rtol=0, atol=0
    )
    torch.testing.assert_close(outputs[0].x, finals[0].x * 2.7, rtol=0, atol=0)

    def tensors(value):
        if torch.is_tensor(value):
            yield value
        elif is_dataclass(value):
            for field in fields(value):
                yield from tensors(getattr(value, field.name))

    snapshots = [
        (step.mol_t.clone(), asdict(step.trace), step.t.clone(), step.logp_old.clone())
        for step in trajectory.steps
    ]
    # Simulate reuse of every borrowed tensor after the callback, including
    # nested insertion/bond actions and the physically rescaled final output.
    for event in events:
        for value in (*event.mol_t.unpack(), event.t, *tensors(event.integration)):
            value.zero_()
    outputs[0].x.fill_(123.0)
    for step, (state, trace, t, logp) in zip(trajectory.steps, snapshots, strict=True):
        torch.testing.assert_close(step.mol_t.unpack(), state.unpack(), rtol=0, atol=0)
        torch.testing.assert_close(asdict(step.trace), trace, rtol=0, atol=0)
        torch.testing.assert_close(step.t, t, rtol=0, atol=0)
        torch.testing.assert_close(step.logp_old, logp, rtol=0, atol=0)
        assert not any(
            value.requires_grad
            for value in (*step.mol_t.unpack(), *tensors(step.trace), step.logp_old)
        )
    torch.testing.assert_close(
        trajectory.mol_final.unpack(), finals[0].unpack(), rtol=0, atol=0
    )
    for actual, expected in zip(batch, original, strict=True):
        torch.testing.assert_close(actual.unpack(), expected.unpack(), rtol=0, atol=0)


def test_insertion_gate_scores_raw_draw_and_final_schedule(model_factory):
    module, batch, _ = model_factory()
    module.integrator.max_atoms = 2  # every insertion is canceled by the cap
    cfg = TFPOConfig(num_integration_steps=2)
    trajectory = rollout_trajectory(module, batch, cfg)
    step = trajectory.steps[-1]
    predictions = forward_policy(module, step.mol_t, step.t)
    predictions = dict(
        predictions, ins_rate_head=torch.full_like(predictions["ins_rate_head"], 0.3)
    )
    count = step.mol_t.num_nodes
    raw = torch.arange(count) % 2 == 0
    step = replace(step, trace=replace(step.trace, sampled_insertions=raw))
    actual = action_log_probs(module, predictions, step, cfg)["ins_gate"]
    expected_node = torch.where(raw, torch.tensor(0.3).log(), torch.tensor(0.7).log())
    expected = torch.zeros(step.mol_t.num_graphs).scatter_add_(
        0, step.mol_t.batch, expected_node
    )
    torch.testing.assert_close(actual, expected)
    assert not step.trace.insertions.any()


def test_node_gate_scores_sampled_deletions_even_when_restored(model_factory):
    module, batch, _ = model_factory()
    # At the two-node floor and cap, all deletion and insertion attempts are
    # canceled. Keep the applied trace consistent when changing sampled draws.
    keep = torch.cat(
        [torch.arange(size) < 2 for size in batch[0].num_nodes_per_graph.tolist()]
    )
    batch = tuple(filter_nodes(mol, keep) for mol in batch)
    module.integrator.max_atoms = 2
    cfg = TFPOConfig(num_integration_steps=2)
    step = rollout_trajectory(module, batch, cfg).steps[-1]
    assert not step.trace.node_deletions.any()
    assert step.trace.insertion is None
    predictions = forward_policy(module, step.mol_t, step.t)
    count = step.mol_t.num_nodes
    predictions = dict(
        predictions,
        do_sub_a_head=torch.full((count, 1), -torch.inf),
        do_del_head=torch.full((count, 1), torch.logit(torch.tensor(0.3))),
    )
    sampled = torch.arange(count) % 2 == 0
    step = replace(
        step,
        trace=replace(
            step.trace,
            node_substitutions=torch.zeros_like(sampled),
            sampled_node_deletions=sampled,
        ),
    )
    actual = action_log_probs(module, predictions, step, cfg)["node"]
    expected_node = torch.where(
        sampled, torch.tensor(0.3).log(), torch.tensor(0.7).log()
    )
    expected = torch.zeros(step.mol_t.num_graphs).scatter_add_(
        0, step.mol_t.batch, expected_node
    )
    torch.testing.assert_close(actual, expected)


def test_unimodal_inserted_charge_is_scored_before_final_step(model_factory):
    module, batch, _ = model_factory()
    cfg = TFPOConfig(num_integration_steps=4)
    trajectory = rollout_trajectory(module, batch, cfg)
    step = next(
        step for step in trajectory.steps[:-1] if step.trace.insertion is not None
    )
    predictions = forward_policy(module, step.mol_t, step.t)
    charge_logits = predictions["insertion_head"]["c_logits"]
    charge_logits.retain_grad()
    channels = action_log_probs(module, predictions, step, cfg)
    channels["ins_node"].sum().backward()
    assert charge_logits.grad is not None
    assert torch.count_nonzero(charge_logits.grad) > 0


def test_unimodal_position_density_matches_torch_distribution(model_factory):
    module, batch, _ = model_factory()
    cfg = TFPOConfig(num_integration_steps=4)
    trajectory = rollout_trajectory(module, batch, cfg)
    step = next(step for step in trajectory.steps if step.trace.insertion is not None)
    insertion = step.trace.insertion
    preds = forward_policy(module, step.mol_t, step.t)["insertion_head"]
    preds = {key: value[insertion.spawn_node_idx] for key, value in preds.items()}
    atoms = insertion.clean_atoms
    expected = (
        torch.distributions.Normal(preds["mu"], cfg.sigma_ins).log_prob(atoms.x).sum(-1)
    )
    expected += torch.distributions.Categorical(logits=preds["a_logits"]).log_prob(
        atoms.a
    )
    expected += torch.distributions.Categorical(logits=preds["c_logits"]).log_prob(
        atoms.c
    )
    torch.testing.assert_close(
        insertion_log_prob(preds, atoms, "unimodal", cfg.sigma_ins), expected
    )
