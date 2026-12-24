"""RL-local exploration and action recording around the production sampler.

The production sampler owns the trajectory loop and integration. RL supplies
continuous exploration callbacks and snapshots the shared step traces for replay.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, fields
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from morph.dataset.core.atomic_data import ChemBatch, batch_from_flat
from morph.dataset.core.representation import Representation
from morph.flow_matching.integration import RateIntegrator
from morph.flow_matching.sampling_step import euler_position_mean
from morph.performance import active_preset
from morph.rl.log_prob import action_log_probs, scored_total

if TYPE_CHECKING:
    from morph.flow_matching.sampling_step import (
        IntegrationStepTrace,
        SamplingStepTrace,
    )
    from morph.rl.config import TFPOConfig


def _explore_positions(x, endpoint, t_node, dt, *, sigma):
    """Add fixed Gaussian exploration to the production movement mean."""
    mean = euler_position_mean(x, endpoint, t_node, dt)
    return mean + sigma * torch.randn_like(mean)


def _explore_insertions(x, _t, *, sigma):
    """Explore unimodal clean positions before the base insertion renoising."""
    return x + sigma * torch.randn_like(x)


def _snapshot_trace(value):
    """Copy the tensor views in a nested trace into independently owned storage."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    return type(value)(
        **{f.name: _snapshot_trace(getattr(value, f.name)) for f in fields(value)}
    )


@dataclass
class StepData:
    """Detached state and actions for evaluating the same policy decision again."""

    mol_t: ChemBatch
    t: torch.Tensor
    dt: float
    is_final: bool
    trace: IntegrationStepTrace
    logp_old: torch.Tensor | None = None
    # Per-channel rollout log-probabilities; ``logp_old`` is their sum.
    logp_old_channels: dict[str, torch.Tensor] | None = None


@dataclass
class Trajectory:
    """Rollout states stay in normalized model coordinates, including mol_final."""

    steps: list[StepData]
    mol_final: ChemBatch
    pocket_initial: ChemBatch | None = None


@contextmanager
def _replay_attention(conditional=True):
    """Use the same encoder kernels with and without gradients, locally to RL.

    PyTorch's fused Transformer and SDPA paths can round differently with and
    without autograd. Narrow Gaussian action densities amplify those differences.
    Pocket RL defaults to math attention. Optionally allow memory-efficient
    SDPA in both cases, keeping math for unsupported device or mask layouts.
    Restore backend settings afterward, including when replay fails.
    """
    if not conditional:
        yield
        return
    backends = [SDPBackend.MATH]
    if active_preset() == "tfpo":
        backends.insert(0, SDPBackend.EFFICIENT_ATTENTION)
    enabled = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with sdpa_kernel(backends):
            yield
    finally:
        torch.backends.mha.set_fastpath_enabled(enabled)


def forward_policy(module, mol_t, t):
    """Disable dropout while keeping autograd available during policy replay."""
    return replay_forward(module._get_model().eval(), mol_t, t)


def replay_forward(model, mol_t, t, **readouts):
    """Replay one state using a model already in evaluation mode."""
    with _replay_attention("pocket" in mol_t.contexts):
        return model(mol_t, t.view(-1, 1), **readouts)


def _stack_replay_inputs(states: list[ChemBatch]) -> ChemBatch:
    """Pack independent DiT inputs without unbatching graphs or changing edge order."""
    edges, batches = [], []
    node_offset = graph_offset = 0
    for state in states:
        edges.append(state.edge_index + node_offset)
        batches.append(state.batch + graph_offset)
        node_offset += state.num_nodes
        graph_offset += state.num_graphs
    packed = batch_from_flat(
        torch.cat([state.x for state in states]),
        torch.cat([state.a for state in states]),
        torch.cat([state.c for state in states]) if states[0].c is not None else None,
        torch.cat([state.e for state in states]) if states[0].e is not None else None,
        torch.cat(edges, dim=1),
        torch.cat(batches),
        num_graphs=graph_offset,
        _already_sorted=True,
        _node_counts=torch.cat([state.num_nodes_per_graph for state in states]),
        _edge_counts=torch.cat([state.num_edges_per_graph for state in states]),
    )
    for name in states[0].contexts:
        packed.contexts[name] = _stack_replay_inputs(
            [state.contexts[name] for state in states]
        )
    return packed


def replay_predictions(model, steps: list[StepData]):
    """Run one model call, then give each action scorer its original local indices."""
    if len(steps) == 1:
        step = steps[0]
        return [replay_forward(model, step.mol_t, step.t)]
    states = [step.mol_t for step in steps]
    predictions = replay_forward(
        model, _stack_replay_inputs(states), torch.cat([step.t for step in steps])
    )
    sizes = {
        "node": [state.num_nodes for state in states],
        "edge": [state.num_edges for state in states],
        "graph": [state.num_graphs for state in states],
    }
    parts = [{"insertion_head": {}} for _ in steps]
    for name, output in predictions.items():
        if name == "insertion_head":
            for key, tensor in output.items():
                for part, value in zip(parts, tensor.split(sizes["node"]), strict=True):
                    part[name][key] = value
        else:
            level = model.heads.head_types.get(name, "node")
            for part, value in zip(parts, output.split(sizes[level]), strict=True):
                part[name] = value
    return parts


def replicate_groups(batch, group_size):
    """Repeat the first B/G initial states G times, keeping the rollout budget B."""
    initial, target = batch
    if initial.num_graphs % group_size:
        raise ValueError("Rollout batch size must be divisible by group_size")
    if initial.num_graphs < max(group_size, 2):
        raise ValueError("TFPO requires at least two rollouts per update")
    count = initial.num_graphs // group_size

    def repeat(mol):
        graphs = mol.to_data_list()[:count]
        return ChemBatch.from_data_list(
            [graph.clone() for graph in graphs for _ in range(group_size)]
        )

    return repeat(initial), repeat(target)


@torch.no_grad()
def rollout_trajectory(module, batch, cfg: TFPOConfig, *, explore=True):
    """Collect a fixed-schedule trajectory through the production sampler.

    ``explore=False`` uses the production position kernels and RNG order; it is
    for parity checks, not log-probability evaluation.
    """
    if module.representation != Representation.MOLECULE:
        raise ValueError("The first TFPO port supports molecule representation only")
    if getattr(module, "use_ema_for_eval", False):
        raise ValueError("Initialize the live RL policy before collecting rollouts")
    mol = batch[0].clone()
    if set(mol.contexts) - {"pocket"} or "keep_mask" in mol:
        raise ValueError("TFPO supports unconditional or pocket de-novo generation")
    pocket = mol.contexts.get("pocket")
    if pocket is None and hasattr(module, "pocket_vocab"):
        raise ValueError("Pocket policies require a pocket in every rollout")
    if pocket is not None and (pocket.num_nodes_per_graph == 0).any():
        raise ValueError("Every conditional rollout must have a nonempty pocket")
    pocket_initial = None if pocket is None else pocket.clone()
    integrator = module.integrator
    if type(integrator) is not RateIntegrator:
        raise TypeError("TFPO requires the molecular RateIntegrator")
    position_update = (
        partial(_explore_positions, sigma=cfg.sigma_explore) if explore else None
    )
    insertion_position_update = (
        partial(_explore_insertions, sigma=cfg.sigma_ins)
        if explore and integrator.insertion_head_mode == "unimodal"
        else None
    )
    steps = []
    mol_final = None

    def record(event: SamplingStepTrace):
        nonlocal mol_final
        # Callback tensors are borrowed. Save independent normalized states and
        # actions, including movement positions before the next-state recentering.
        step = StepData(
            event.mol_t.clone(),
            event.t.detach().clone(),
            event.dt,
            event.is_final,
            _snapshot_trace(event.integration),
        )
        if explore:
            step.logp_old_channels = {
                name: value.detach()
                for name, value in action_log_probs(
                    module, event.preds, step, cfg
                ).items()
            }
            step.logp_old = scored_total(
                step.logp_old_channels, cfg.score_omit_channels
            )
        steps.append(step)
        if event.is_final:
            # sample() subsequently restores physical units in place. RL keeps
            # the centered model-space final state without a scaling round trip.
            mol_final = event.mol_t_next.clone()

    module._get_model().eval()
    # Exploration-off is the production parity path, with no likelihood replay.
    # Preserve its normal attention backend as well as its position kernels.
    with _replay_attention(pocket is not None and explore):
        module.sample(
            (mol, batch[1]),
            batch_idx=0,
            num_integration_steps=cfg.num_integration_steps,
            position_update=position_update,
            insertion_position_update=insertion_position_update,
            sampling_step_callback=record,
        )
    if mol_final is None:
        raise RuntimeError("The production sampler did not emit a final step")
    return Trajectory(steps, mol_final, pocket_initial)
