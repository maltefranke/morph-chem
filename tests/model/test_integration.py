"""Integration regression tests."""

from types import SimpleNamespace

import pytest
import torch

from morph.dataset.core.atomic_data import batch_from_flat
from morph.dataset.core.flow_matching_wrapper import uniform_n_atoms_range
from morph.dataset.core.vocab import Distributions, Vocab
from morph.flow_matching.integration import IntegrationPredictions, RateIntegrator
from morph.flow_matching.sampling_step import (
    ScheduleStepMasses,
    euler_position_mean,
    node_edit_probabilities,
)
from morph.flow_matching.schedules import (
    BetaSchedule,
    CubicSchedule,
    FastPowerSchedule,
    LinearSchedule,
    SmoothstepSchedule,
)

from ._helpers import _noise_consistency_setup


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("defer_types", [False, True])
def test_deferred_edges_use_original_threshold_and_directed_order(
    monkeypatch, empty, defer_types
):
    # Store one pair per graph with alternating orientations. The first
    # representative determines which directed categorical draw to use.
    pairs = torch.tensor([[1, 2, 5, 6], [0, 3, 4, 7]])
    edges = torch.cat((pairs, pairs.flip(0)), dim=1)
    mol = SimpleNamespace(
        edge_index=edges,
        batch=torch.arange(4).repeat_interleave(2),
        num_nodes_per_graph=torch.full((4,), 2),
        e=torch.zeros(8, dtype=torch.long),
    )
    mass = torch.zeros(4) if empty else torch.tensor([0.0, 0.5, 0.5, 1.0])
    step = ScheduleStepMasses(mass, mass, mass, mass)
    u = torch.tensor([0.0, 0.5, 0.25, 0.49])
    monkeypatch.setattr(torch, "rand_like", lambda x: u)
    calls = []
    types = []

    def decode(endpoints, subset, directed):
        calls.append(subset.tolist())
        torch.testing.assert_close(endpoints, edges[:, directed])

        def classify(selected):
            types.extend(directed[selected].tolist())
            return 1 + directed[selected]

        return torch.full_like(
            u[subset], 0.5
        ), classify if defer_types else 1 + directed

    predictions = SimpleNamespace(mol_1_pred=mol, edge_decoder=decode, edge_layout=None)
    out = RateIntegrator._substitute_edges(mol, predictions, step)
    assert calls == ([] if empty else [[2, 3]])
    assert types == ([3] if defer_types and not empty else [])
    # The third proposal ties the final threshold and must be rejected.
    expected = [0, 0, 0, 0 if empty else 4]
    assert out.edge_types.tolist() == expected * 2


def test_euler_position_mean_moves_toward_endpoint_and_preserves_gradients():
    x = torch.tensor([[1.0, -1.0, 0.0]], requires_grad=True)
    endpoint = torch.tensor([[3.0, 4.0, 5.0]], requires_grad=True)

    mean = euler_position_mean(x, endpoint, torch.tensor([0.5]), 0.1)

    torch.testing.assert_close(mean, torch.tensor([[1.4, 0.0, 1.0]]))
    mean.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 0.8))
    torch.testing.assert_close(endpoint.grad, torch.full_like(endpoint, 0.2))
    torch.testing.assert_close(x.detach(), torch.tensor([[1.0, -1.0, 0.0]]))
    torch.testing.assert_close(endpoint.detach(), torch.tensor([[3.0, 4.0, 5.0]]))


@pytest.mark.parametrize("eps", [1e-6, 0.25])
@pytest.mark.parametrize("graph_specific_dt", [False, True])
def test_production_euler_mean_preserves_clamp_and_graph_intervals(
    eps, graph_specific_dt
):
    _prior, _interpolator, integrator = _noise_consistency_setup()
    batch = torch.tensor([0, 0, 1, 1])
    mol = batch_from_flat(
        torch.arange(12, dtype=torch.float32).reshape(4, 3),
        torch.zeros(4, dtype=torch.long),
        torch.ones(4, dtype=torch.long),
        torch.zeros(4, dtype=torch.long),
        torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]]),
        batch,
        num_graphs=2,
    )
    endpoint = mol.clone()
    endpoint.x = endpoint.x + 1
    dt = torch.tensor([0.0625, 0.03125]) if graph_specific_dt else 0.0625
    result = integrator.integrate_step_gnn(
        mol,
        IntegrationPredictions(
            mol_1_pred=endpoint,
            do_sub_a_probs=torch.zeros(4),
            do_sub_e_probs=torch.zeros(4),
            do_del_probs=torch.zeros(4),
            num_ins_pred=torch.zeros(4),
            insertion_preds={},
        ),
        t=torch.tensor([0.0, 0.875]),
        dt=dt,
        eps=eps,
    )
    # The first graph exercises the upper denominator bound at t=0. The
    # second exercises the lower bound when the custom eps exceeds 1-t.
    denominator = torch.tensor([1 - eps, 0.25 if eps == 0.25 else 0.125])
    fraction = (dt / denominator)[batch, None]
    torch.testing.assert_close(result.x, mol.x + fraction)
    torch.testing.assert_close(
        mol.x, torch.arange(12, dtype=torch.float32).reshape(4, 3)
    )


def test_log_integration_schedule_has_configured_number_of_steps():
    integrator = object.__new__(RateIntegrator)
    integrator.time_strategy = "log"
    integrator.num_integration_steps = 100

    step_sizes = integrator.get_time_steps()

    assert len(step_sizes) == 100
    assert sum(step_sizes) == pytest.approx(0.999)


@pytest.mark.parametrize("num_steps", [0, -1, 2.5])
def test_invalid_integration_step_count_fails_instead_of_returning_priors(num_steps):
    integrator = object.__new__(RateIntegrator)
    integrator.time_strategy = "linear"
    integrator.num_integration_steps = num_steps

    with pytest.raises(ValueError, match="positive integer"):
        integrator.get_time_steps()
    integrator.num_integration_steps = 100
    with pytest.raises(ValueError, match="positive integer"):
        integrator.get_time_steps(num_steps)


@pytest.mark.parametrize("shape", [0.0, -1.0, float("nan"), float("inf")])
@pytest.mark.parametrize("parameter", ["time_beta_alpha", "time_beta_beta"])
def test_beta_time_grid_rejects_shapes_that_produce_nan_steps(shape, parameter):
    integrator = object.__new__(RateIntegrator)
    integrator.time_strategy = "beta"
    integrator.num_integration_steps = 10
    integrator.time_beta_alpha = integrator.time_beta_beta = 1.0
    setattr(integrator, parameter, shape)

    with pytest.raises(ValueError, match="finite and positive"):
        integrator.get_time_steps()


def test_schedule_integrated_rate_matches_closed_form():
    schedule = LinearSchedule()
    t = torch.tensor([0.2, 0.6])
    dt = torch.tensor([0.3, 0.1])

    actual = schedule.integrated_rate(t, dt)
    expected = torch.log((1.0 - t) / (1.0 - t - dt))

    torch.testing.assert_close(actual, expected)


def test_integrator_schedule_step_masses_select_exact_or_euler():
    integrator = object.__new__(RateIntegrator)
    schedule = SmoothstepSchedule(shift=0.8)
    integrator.sub_schedule = schedule
    integrator.sub_e_schedule = schedule
    integrator.ins_schedule = schedule
    integrator.del_schedule = schedule
    t = torch.tensor([0.25])
    dt = 0.2

    integrator.exact_schedule_integration = True
    exact = integrator.schedule_step_masses(t, dt)
    integrator.exact_schedule_integration = False
    euler = integrator.schedule_step_masses(t, dt)

    kappa_t = schedule.kappa_t(t)
    kappa_next = schedule.kappa_t(t + dt)
    expected_exact = (kappa_next - kappa_t) / (1.0 - kappa_t)
    expected_euler = schedule.rate(t) * dt

    torch.testing.assert_close(exact.substitution, expected_exact)
    torch.testing.assert_close(euler.substitution, expected_euler)
    assert not torch.allclose(exact.substitution, euler.substitution)


@pytest.mark.parametrize("time_strategy", ["log", "linear", "beta"])
@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="fixed-grid GPU sampling")
def test_fixed_grid_masses_match_per_graph_steps(time_strategy, exact):
    device = "cuda"
    _, _, integrator = _noise_consistency_setup()
    integrator.time_strategy = time_strategy
    integrator.exact_schedule_integration = exact
    integrator.sub_schedule = SmoothstepSchedule(shift=1.5)
    integrator.sub_e_schedule = CubicSchedule()
    integrator.ins_schedule = FastPowerSchedule(beta=1.5).to(device)
    integrator.del_schedule = BetaSchedule(2, 3)
    widths = integrator.get_time_steps(100)
    # Exercise a renoising suffix as well as the final bridge.
    t0 = float(torch.tensor(widths[:7]).cumsum(0)[-1])
    widths = widths[7:]
    t = torch.full((13,), t0, device=device)
    masses = integrator.prepare_step_masses(t0, widths, t)
    for i, (dt, row) in enumerate(zip(widths, masses, strict=True)):
        expected = integrator.schedule_step_masses(t, dt, is_final=i == len(widths) - 1)
        for field in vars(row):
            torch.testing.assert_close(getattr(row, field), getattr(expected, field))
        t = t + dt
    assert integrator.prepare_step_masses(t0, [], t) == []
    torch.testing.assert_close(
        integrator.prepare_step_masses(t0, [0.1], t)[0].deletion, torch.ones_like(t)
    )

    class CustomSchedule(LinearSchedule):
        pass

    integrator.ins_schedule = CustomSchedule()
    assert integrator.prepare_step_masses(t0, widths, t) is None


def test_cpu_sampler_preserves_per_graph_schedule_evaluation():
    _, _, integrator = _noise_consistency_setup()
    assert integrator.prepare_step_masses(0.0, [0.5, 0.5], torch.zeros(13)) is None


@pytest.mark.parametrize("time_strategy", ["log", "linear", "beta"])
@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("num_steps", [1, 100])
def test_final_interval_completes_edits_for_every_time_grid(
    time_strategy, exact, num_steps
):
    _prior, _interpolator, integrator = _noise_consistency_setup()
    integrator.time_strategy = time_strategy
    integrator.exact_schedule_integration = exact
    integrator.num_integration_steps = num_steps
    # Include the production GEOM schedules and distinct node/edge schedules.
    integrator.ins_schedule = integrator.del_schedule = SmoothstepSchedule(0.8)
    integrator.sub_e_schedule = SmoothstepSchedule(1.5)
    t = torch.zeros(1)
    steps = integrator.get_time_steps()

    assert len(steps) == num_steps
    for index, dt in enumerate(steps):
        masses = integrator.schedule_step_masses(
            t, dt, is_final=index == len(steps) - 1
        )
        for name, schedule in (
            ("substitution", integrator.sub_schedule),
            ("edge_substitution", integrator.sub_e_schedule),
            ("insertion", integrator.ins_schedule),
            ("deletion", integrator.del_schedule),
        ):
            if index == len(steps) - 1:
                expected = torch.ones_like(t)
            elif exact:
                expected = -torch.expm1(-schedule.integrated_rate(t, dt))
            else:
                expected = schedule.rate(t) * dt
            torch.testing.assert_close(getattr(masses, name), expected, rtol=0, atol=0)
        t = t + dt


def test_final_interval_completion_accepts_graph_specific_intervals():
    _prior, _interpolator, integrator = _noise_consistency_setup()
    t = torch.tensor([0.5, 0.998, 0.9989], dtype=torch.float64)
    dt = torch.tensor([0.499, 0.001, 0.0001], dtype=torch.float64)

    masses = integrator.schedule_step_masses(t, dt, is_final=True)

    for mass in vars(masses).values():
        torch.testing.assert_close(mass, torch.ones_like(t))


@pytest.mark.parametrize("terminal", [False, True])
def test_terminal_edits_preserve_posteriors_masks_and_coordinate_update(
    monkeypatch, terminal
):
    _prior, _interpolator, integrator = _noise_consistency_setup()
    integrator.renoise_insertions = False
    # A draw above ordinary late-step masses but below the learned posterior
    # distinguishes completion from both regular integration and forced edits.
    monkeypatch.setattr(torch, "rand_like", lambda value: torch.full_like(value, 0.5))
    src, dst = torch.where(~torch.eye(4, dtype=torch.bool))
    mol = batch_from_flat(
        torch.arange(12, dtype=torch.float32).reshape(4, 3),
        torch.zeros(4, dtype=torch.long),
        torch.ones(4, dtype=torch.long),
        torch.zeros(len(src), dtype=torch.long),
        torch.stack([src, dst]),
        torch.zeros(4, dtype=torch.long),
        num_graphs=1,
    )
    context = mol.clone()
    context.x.add_(20)
    context_positions = context.x.clone()
    mol.contexts["landmarks"] = context
    clean = mol.clone()
    clean.a = torch.ones_like(mol.a)
    clean.e = torch.ones_like(mol.e)
    clean.x = torch.zeros_like(mol.x)
    t = torch.tensor([0.9989 if terminal else 0.9988])
    dt = 0.0001
    edge_posterior = ((src == 0) & (dst == 3)) | ((src == 3) & (dst == 0))
    uncertain_edge = ((src == 2) & (dst == 3)) | ((src == 3) & (dst == 2))

    result, trace = integrator.integrate_step_gnn(
        mol_t=mol,
        predictions=IntegrationPredictions(
            mol_1_pred=clean,
            do_sub_a_probs=torch.tensor([0.75, 0.0, 0.0, 0.0]),
            do_sub_e_probs=edge_posterior.float() * 0.75
            + uncertain_edge.float() * 0.25,
            do_del_probs=torch.tensor([0.0, 0.75, 0.0, 0.0]),
            num_ins_pred=torch.tensor([0.0, 0.0, 0.75, 0.0]),
            insertion_preds={
                "mu": torch.zeros(4, 3),
                "a_logits": torch.tensor([-torch.inf, 0.0, -torch.inf]).repeat(4, 1),
                "c_logits": torch.tensor([-torch.inf, 0.0, -torch.inf]).repeat(4, 1),
            },
        ),
        t=t,
        dt=dt,
        is_final=terminal,
        return_step_trace=True,
    )

    assert trace.node_substitutions.tolist() == [terminal, False, False, False]
    assert trace.node_deletions.tolist() == [False, terminal, False, False]
    assert trace.insertions.tolist() == [False, False, terminal, False]
    assert int(trace.edge_substitutions.sum()) == int(terminal)
    assert result.a.tolist() == ([1, 0, 0, 1] if terminal else [0, 0, 0, 0])
    assert result.contexts["landmarks"] is context
    torch.testing.assert_close(context.x, context_positions)
    torch.testing.assert_close(
        trace.positions, mol.x + (clean.x - mol.x) * dt / (1 - t)
    )


@pytest.mark.parametrize("max_atoms", [4, 6, 8])
@pytest.mark.parametrize("edit_probability", [0.0, 1.0])
def test_trace_retains_sampled_edits_without_changing_transition_or_rng(
    max_atoms, edit_probability
):
    _prior, _interpolator, integrator = _noise_consistency_setup()
    integrator.max_atoms = max_atoms
    src, dst = torch.where(~torch.eye(4, dtype=torch.bool))
    mol = batch_from_flat(
        torch.arange(12, dtype=torch.float32).reshape(4, 3),
        torch.zeros(4, dtype=torch.long),
        torch.ones(4, dtype=torch.long),
        torch.zeros(len(src), dtype=torch.long),
        torch.stack([src, dst]),
        torch.zeros(4, dtype=torch.long),
        num_graphs=1,
    )
    predictions = IntegrationPredictions(
        mol_1_pred=mol.clone(),
        do_sub_a_probs=torch.zeros(4),
        do_sub_e_probs=torch.zeros(len(src)),
        do_del_probs=torch.full((4,), edit_probability),
        num_ins_pred=torch.full((4,), edit_probability),
        insertion_preds={
            "mu": torch.zeros(4, 3),
            "a_logits": torch.zeros(4, 3),
            "c_logits": torch.zeros(4, 3),
        },
    )
    torch.manual_seed(33)
    expected = integrator.integrate_step_gnn(
        mol.clone(), predictions, torch.tensor([0.9]), 0.1, is_final=True
    )
    expected_rng = torch.get_rng_state()
    torch.manual_seed(33)
    actual, trace = integrator.integrate_step_gnn(
        mol.clone(),
        predictions,
        torch.tensor([0.9]),
        0.1,
        is_final=True,
        return_step_trace=True,
    )
    for name in ("x", "a", "c", "e", "edge_index", "batch"):
        torch.testing.assert_close(
            getattr(actual, name), getattr(expected, name), rtol=0, atol=0
        )
    torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)

    sampled = torch.full((4,), bool(edit_probability))
    torch.testing.assert_close(trace.sampled_node_deletions, sampled)
    torch.testing.assert_close(trace.sampled_insertions, sampled)
    assert not trace.node_substitutions.any()
    assert int(trace.node_deletions.sum()) == (2 if edit_probability else 0)
    assert int(trace.insertions.sum()) == (max_atoms - 4 if edit_probability else 0)
    assert actual.num_nodes == (2 + max_atoms - 4 if edit_probability else 4)
    if trace.insertion is not None:
        torch.testing.assert_close(
            trace.insertion.spawn_node_idx, torch.where(trace.insertions)[0]
        )


def test_uniform_n_atoms_padding_is_explicit():
    distributions = SimpleNamespace(
        n_atoms_distribution=torch.tensor([0.0, 0.0, 0.0] + [1.0] * 27)
    )

    assert uniform_n_atoms_range(distributions, padding=5) == (3, 34)
    assert uniform_n_atoms_range(distributions, padding=0) == (3, 29)
    with pytest.raises(ValueError, match="non-negative"):
        uniform_n_atoms_range(distributions, padding=-1)


def test_node_edit_parameterization_preserves_conditional_split_when_saturated():
    edit = node_edit_probabilities(
        substitution=torch.tensor([0.8, 0.0]),
        deletion=torch.tensor([0.4, 0.0]),
    )

    torch.testing.assert_close(edit.any_edit, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(edit.deletion_given_edit, torch.tensor([1.0 / 3.0, 0.0]))


def test_exact_schedule_probability_precedes_model_posterior():
    integrated_schedule_hazard = torch.tensor([2.0])
    endpoint_posterior = torch.tensor([0.25])

    schedule_probability = -torch.expm1(-integrated_schedule_hazard)
    actual = endpoint_posterior * schedule_probability
    expected = 0.25 * (1.0 - torch.exp(torch.tensor([-2.0])))

    torch.testing.assert_close(actual, expected)
    assert actual.item() != pytest.approx(
        (1.0 - torch.exp(-endpoint_posterior * integrated_schedule_hazard)).item()
    )


def test_exact_node_edit_probability_adds_endpoint_action_masses():
    edit = node_edit_probabilities(
        substitution=torch.tensor([0.3]),
        deletion=torch.tensor([0.2]),
    )

    torch.testing.assert_close(edit.any_edit, torch.tensor([0.5]))
    torch.testing.assert_close(edit.deletion_given_edit, torch.tensor([0.4]))


def test_integrator_trace_records_the_production_transition():
    def unexpected_insertion_update(_x, _t):
        pytest.fail("Insertion callback must not run without applied insertions")

    vocab = Vocab(
        atom_tokens=["C", "N"],
        edge_tokens=["<NO_BOND>", "1"],
        charge_tokens=["0"],
    )
    distributions = Distributions(
        atom_type_distribution=torch.tensor([0.5, 0.5]),
        edge_type_distribution=torch.tensor([0.5, 0.5]),
        charge_type_distribution=torch.tensor([1.0]),
        n_atoms_distribution=torch.tensor([0.0, 0.0, 1.0]),
        coordinate_std=1.0,
    )
    integrator = RateIntegrator(
        vocab=vocab,
        distributions=distributions,
        insertion_head_mode="unimodal",
        device="cpu",
    )
    edge_index = torch.tensor([[0, 1], [1, 0]])
    batch_idx = torch.zeros(2, dtype=torch.long)
    mol_t = batch_from_flat(
        torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        torch.tensor([0, 1]),
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, dtype=torch.long),
        edge_index,
        batch_idx,
        num_graphs=1,
        system_extras={"condition": torch.tensor([[3.0]])},
    )
    mol_1 = batch_from_flat(
        torch.tensor([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        torch.tensor([1, 0]),
        torch.zeros(2, dtype=torch.long),
        torch.ones(2, dtype=torch.long),
        edge_index,
        batch_idx,
        num_graphs=1,
    )

    mol_next, trace = integrator.integrate_step_gnn(
        mol_t=mol_t,
        predictions=IntegrationPredictions(
            mol_1_pred=mol_1,
            do_sub_a_probs=torch.zeros(2),
            do_sub_e_probs=torch.zeros(2),
            do_del_probs=torch.zeros(2),
            num_ins_pred=torch.zeros(2),
            insertion_preds={
                "mu": torch.zeros(2, 3),
                "a_logits": torch.zeros(2, 2),
                "c_logits": torch.zeros(2, 1),
            },
        ),
        t=torch.tensor([0.2]),
        dt=0.1,
        return_step_trace=True,
        position_update=lambda x, _x1, _t, _dt: x + 0.25,
        insertion_position_update=unexpected_insertion_update,
    )

    torch.testing.assert_close(mol_next.x, mol_t.x + 0.25)
    torch.testing.assert_close(trace.positions, mol_next.x)
    assert not trace.node_substitutions.any()
    assert not trace.node_deletions.any()
    assert not trace.edge_substitutions.any()
    assert not trace.insertions.any()
    assert trace.insertion is None
    torch.testing.assert_close(mol_next.condition, mol_t.condition)


@pytest.mark.parametrize("use_update", [False, True])
@pytest.mark.parametrize("renoise", [False, True])
def test_insertion_bond_prediction_uses_clean_atoms(monkeypatch, use_update, renoise):
    _prior, _interpolator, integrator = _noise_consistency_setup()
    integrator.renoise_insertions = renoise
    edge_index = torch.tensor([[0, 1], [1, 0]])
    batch = torch.zeros(2, dtype=torch.long)
    mol = batch_from_flat(
        positions=torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        atom_types=torch.tensor([0, 1]),
        charge_types=torch.ones(2, dtype=torch.long),
        edge_types=torch.zeros(2, dtype=torch.long),
        edge_index=edge_index,
        batch_idx=batch,
        num_graphs=1,
    )
    observed = {}

    def capture_clean_atoms(_context, new_atoms):
        observed["atoms"] = new_atoms
        return None

    monkeypatch.setattr(
        integrator, "_predict_inserted_to_existing_edges", capture_clean_atoms
    )
    monkeypatch.setattr(
        integrator,
        "_predict_inserted_to_inserted_edges",
        lambda _context, _new_atoms: None,
    )
    clean_position = torch.tensor([[3.0, 0.0, 0.0]])
    insertion_means = torch.cat([clean_position, torch.zeros(1, 3)])

    def shift_clean_positions(x, t):
        observed["callback_positions"] = x.clone()
        observed["callback_time"] = t.clone()
        return x + 0.25

    torch.manual_seed(4)
    result, trace = integrator.integrate_step_gnn(
        mol_t=mol,
        predictions=IntegrationPredictions(
            mol_1_pred=mol,
            do_sub_a_probs=torch.zeros(2),
            do_sub_e_probs=torch.zeros(2),
            do_del_probs=torch.zeros(2),
            num_ins_pred=torch.tensor([1.0, 0.0]),
            insertion_preds={
                "mu": insertion_means,
                "a_logits": torch.zeros(2, 3),
                "c_logits": torch.zeros(2, 3),
            },
            h_latent=torch.zeros(2, 4),
        ),
        t=torch.tensor([0.0]),
        dt=0.0,
        ins_edge_head=object(),
        return_step_trace=True,
        insertion_position_update=shift_clean_positions if use_update else None,
        is_final=True,
    )

    expected = clean_position + 0.25 if use_update else clean_position
    torch.testing.assert_close(observed["atoms"].x, expected)
    torch.testing.assert_close(trace.insertion.clean_atoms.x, expected)
    torch.testing.assert_close(insertion_means[:1], clean_position)
    if use_update:
        torch.testing.assert_close(observed["callback_positions"], clean_position)
        torch.testing.assert_close(observed["callback_time"], torch.zeros(1))
    if renoise:
        assert not torch.equal(result.x[-1:], expected)
    else:
        torch.testing.assert_close(result.x[-1:], expected)
