"""Differentiable probabilities of actions recorded by the RL sampler."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from morph.dataset.core.insertion_data import InsertedAtoms
from morph.flow_matching.sampling_step import (
    euler_position_mean,
    node_edit_probabilities,
)
from morph.utils.graph_math import batched_triu_edge_layout

# Every channel action_log_probs returns, in the order it builds them.
CHANNELS = (
    "pos",
    "node",
    "edge",
    "charge",
    "ins_gate",
    "ins_node",
    "ins_e_ext",
    "ins_e_ii",
)


def scored_total(channels, omit=()):
    """Sum the channels that score the policy, dropping any named in ``omit``."""
    return sum(value for name, value in channels.items() if name not in omit)


def _log(probability):
    # A floor only for evaluating logs; it must not change sampling probabilities
    # (in particular the base integrator's exact zero/one endpoint probabilities).
    return probability.clamp_min(torch.finfo(probability.dtype).tiny).log()


def _categorical(logits, targets):
    return (
        F.log_softmax(logits.float(), dim=-1).gather(-1, targets[:, None]).squeeze(-1)
    )


def _bernoulli(probability, selected):
    return torch.where(selected, _log(probability), _log(1 - probability))


def _sum(values, graph_ids, num_graphs):
    return values.new_zeros(num_graphs).scatter_add(0, graph_ids, values)


def gaussian_log_prob(value, mean, sigma):
    """Isotropic Gaussian density summed over Cartesian coordinates."""
    return -0.5 * ((value - mean) / sigma).square().sum(-1) - (
        value.shape[-1] * math.log(sigma * math.sqrt(2 * math.pi))
    )


def insertion_log_prob(preds, atoms, mode, sigma):
    """Joint clean position/atom/charge density, marginalizing GMM components.

    Inserted charges are scored at every step: the insertion bond head consumes
    them even when subsequent steps overwrite the charges in the final graph.
    """
    if mode == "unimodal":
        return (
            gaussian_log_prob(atoms.x, preds["mu"], sigma)
            + _categorical(preds["a_logits"], atoms.a)
            + _categorical(preds["c_logits"], atoms.c)
        )
    mu, scale = preds["mu"], preds["sigma"]
    normal = -0.5 * ((atoms.x[:, None] - mu) / scale[..., None]).square().sum(-1)
    normal = normal - mu.shape[-1] * (scale.log() + 0.5 * math.log(2 * math.pi))

    def normalized(value):
        value = value.float()
        return value / value.sum(-1, keepdim=True)

    log_density = normal + _log(normalized(preds["pi"]))
    for name, tokens in (("a_probs", atoms.a), ("c_probs", atoms.c)):
        probability = normalized(preds[name])
        selected = tokens[:, None, None].expand(-1, probability.shape[1], 1)
        log_density = log_density + _log(probability).gather(-1, selected).squeeze(-1)
    return torch.logsumexp(log_density, dim=-1)


def _inserted_edge_log_prob(integrator, logits, targets, time_next):
    probability = torch.softmax(logits.float(), dim=-1)
    if integrator.renoise_insertions:
        kappa = integrator.sub_e_schedule.kappa_t(time_next).clamp(0, 1)[:, None]
        prior = integrator.distributions.edge_type_distribution.to(probability)
        prior = prior / prior.sum()
        probability = (1 - kappa) * prior[None] + kappa * probability
    # The production categorical bridge also normalizes in fp32.
    probability = probability / probability.sum(-1, keepdim=True)
    return _log(probability).gather(-1, targets[:, None]).squeeze(-1)


def action_log_probs(module, preds, step, cfg, *, packed=None, masses=None):
    """Score recorded policy actions; never sample or rebuild a different path."""
    mol, trace = step.mol_t, step.trace
    batch, count = mol.batch, mol.num_graphs
    integrator = module.integrator
    if masses is None:
        masses = integrator.schedule_step_masses(
            step.t, step.dt, is_final=step.is_final
        )
    survivors = ~trace.node_deletions
    channels = {}

    dt = step.dt if packed is None else packed.dt[batch, None]
    mean = euler_position_mean(mol.x, preds["pos_head"], step.t[batch], dt)
    pos = gaussian_log_prob(trace.positions, mean, cfg.sigma_explore)
    channels["pos"] = _sum(pos * survivors, batch, count)

    p_sub = torch.sigmoid(preds["do_sub_a_head"].view(-1)) * masses.substitution[batch]
    p_del = torch.sigmoid(preds["do_del_head"].view(-1)) * masses.deletion[batch]
    edits = node_edit_probabilities(p_sub, p_del)
    raw_edit = trace.node_substitutions | trace.sampled_node_deletions
    node = _bernoulli(edits.any_edit, raw_edit)
    # The split is marginalized to the three realized choices. The unused
    # deletion-type draw for a no-op is independent of the resulting state.
    split = _bernoulli(edits.deletion_given_edit, trace.sampled_node_deletions)
    node = node + torch.where(raw_edit, split, 0.0)
    if packed is not None:
        rows = packed.edited_atoms
        atom = _categorical(
            preds["atom_type_head"][rows], trace.atom_type_targets[rows]
        )
        node = node.index_add(0, rows, atom)
    else:
        atom = _categorical(preds["atom_type_head"], trace.atom_type_targets)
        node = node + torch.where(trace.node_substitutions, atom, 0.0)
    channels["node"] = _sum(node, batch, count)

    indices = trace.edge_index
    if packed is None:
        triu, _ = batched_triu_edge_layout(
            mol.edge_index, batch, mol.num_nodes_per_graph
        )
        if not torch.equal(mol.edge_index[:, triu], indices):
            raise RuntimeError("Edge ordering changed between rollout and replay")
    else:
        triu = packed.triu
    edge_batch = batch[indices[0]]
    decisions = preds["do_sub_e_head"].view(-1)
    # Packed traces are verified in canonical pair order by ReplayBatch.pack.
    p_edge = torch.sigmoid(decisions if "class_edges" in preds else decisions[triu])
    p_edge = (p_edge * masses.edge_substitution[edge_batch]).clamp(0, 1)
    edge = _bernoulli(p_edge, trace.edge_substitutions)
    if "class_edges" in preds:
        rows = packed.edited_pairs
        target = _categorical(preds["edge_type_head"], trace.edge_type_targets[rows])
        edge = edge.index_add(0, rows, target)
    else:
        target = _categorical(preds["edge_type_head"][triu], trace.edge_type_targets)
        edge = edge + torch.where(trace.edge_substitutions, target, 0.0)
    keep_edge = survivors[indices[0]] & survivors[indices[1]]
    channels["edge"] = _sum(edge * keep_edge, edge_batch, count)

    # Existing charges are endpoint predictions, not inputs to the base DiT.
    # Intermediate draws can therefore be marginalized out of the objective.
    channels["charge"] = mol.x.new_zeros(count)
    if packed is not None and packed.terminal_atoms is not None:
        rows = packed.terminal_atoms
        charge = _categorical(preds["charge_head"][rows], trace.charge_targets[rows])
        channels["charge"] = _sum(charge, batch[rows], count)
    elif step.is_final:
        charge = _categorical(preds["charge_head"], trace.charge_targets)
        charge_mask = (
            survivors if packed is None else survivors & packed.terminal[batch]
        )
        channels["charge"] = _sum(charge * charge_mask, batch, count)

    p_insert = (preds["ins_rate_head"].view(-1) * masses.insertion[batch]).clamp(
        0.0, integrator.insertion_probability_ceiling
    )
    channels["ins_gate"] = _sum(
        _bernoulli(p_insert, trace.sampled_insertions), batch, count
    )
    for name in ("ins_node", "ins_e_ext", "ins_e_ii"):
        channels[name] = mol.x.new_zeros(count)
    insertion = trace.insertion
    if insertion is None:
        return channels

    spawns, atoms = insertion.spawn_node_idx, insertion.clean_atoms
    insertion_preds = preds["insertion_head"]
    if "insertion_rows" not in preds:
        insertion_preds = {
            name: value[spawns] for name, value in insertion_preds.items()
        }
    lp = insertion_log_prob(
        insertion_preds, atoms, integrator.insertion_head_mode, cfg.sigma_ins
    )
    channels["ins_node"] = _sum(lp, batch[spawns], count)
    head = getattr(module._get_model(), "ins_edge_head", None)
    if head is None:
        return channels

    clean_atoms = InsertedAtoms(atoms.x, atoms.a, atoms.c)
    time_next = step.t + (step.dt if packed is None else packed.dt)
    bonds = insertion.bonds_to_existing
    if bonds is not None:
        post_sub_types = torch.where(
            trace.node_substitutions, trace.atom_type_targets, mol.a
        )
        spawn, existing, logits = head.predict_inserted_to_existing(
            h=preds["h_latent"],
            x=mol.x,
            node_atom_types=post_sub_types,
            batch=batch,
            insertion_indices=spawns,
            node_counts=mol.num_nodes_per_graph,
            ins=clean_atoms,
        )
        valid = survivors[existing]
        if not (
            torch.equal(spawn[valid], bonds.spawn_idx)
            and torch.equal(existing[valid], bonds.existing_idx)
        ):
            raise RuntimeError("Insertion edge ordering changed during replay")
        graph = batch[bonds.spawn_idx]
        lp = _inserted_edge_log_prob(
            integrator, logits[valid], bonds.bond_type, time_next[graph]
        )
        channels["ins_e_ext"] = _sum(lp, graph, count)

    bonds = insertion.bonds_between_inserted
    if bonds is not None:
        logits = head.forward_inserted_to_inserted(
            h=preds["h_latent"],
            x=mol.x,
            spawn_src_idx=bonds.spawn_src_idx,
            spawn_dst_idx=bonds.spawn_dst_idx,
            src=clean_atoms[bonds.src_idx],
            dst=clean_atoms[bonds.dst_idx],
        )
        graph = batch[bonds.spawn_src_idx]
        lp = _inserted_edge_log_prob(
            integrator, logits, bonds.bond_type, time_next[graph]
        )
        channels["ins_e_ii"] = _sum(lp, graph, count)
    return channels
