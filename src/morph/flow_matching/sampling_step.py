"""Shared parameterization and optional trace records for sampling steps.

The integrator remains the source of transition semantics. Callbacks can inspect
the same deletion, insertion, edge, and schedule decisions without duplicating
the transition implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from morph.dataset.core.insertion_data import InsertedAtoms
    from morph.dataset.core.insertion_targets import (
        BondsBetweenInserted,
        BondsToExisting,
    )


@dataclass(frozen=True)
class ScheduleStepMasses:
    """Integrated categorical jump masses for one graph-level time step."""

    substitution: torch.Tensor
    edge_substitution: torch.Tensor
    insertion: torch.Tensor
    deletion: torch.Tensor


@dataclass(frozen=True)
class NodeEditProbabilities:
    """Mutually exclusive numerical-step edit probabilities."""

    any_edit: torch.Tensor
    deletion_given_edit: torch.Tensor


def node_edit_probabilities(
    substitution: torch.Tensor,
    deletion: torch.Tensor,
    eps: float = 1e-8,
) -> NodeEditProbabilities:
    """Combine mutually exclusive substitution and deletion probabilities."""
    raw_any = substitution + deletion
    return NodeEditProbabilities(
        any_edit=raw_any.clamp(0.0, 1.0),
        deletion_given_edit=(deletion / raw_any.clamp_min(eps)).clamp(0.0, 1.0),
    )


def euler_position_mean(
    x: torch.Tensor,
    endpoint: torch.Tensor,
    t_node: torch.Tensor,
    dt: float | torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Return the differentiable Euler mean before noise or recentering.

    Positions use normalized model coordinates. ``t_node`` has one time per
    node; ``dt`` is a scalar or a per-node column tensor broadcastable to ``x``.
    Both denominator bounds preserve the production endpoint clamp.
    """
    rate = (1 - t_node).clamp(min=eps, max=1 - eps).reciprocal()
    return x + (endpoint - x) * rate.unsqueeze(-1) * dt


@dataclass(frozen=True)
class InsertionStepTrace:
    """Realized insertion edits in the pre-edit node index space."""

    spawn_node_idx: torch.Tensor
    clean_atoms: InsertedAtoms
    bonds_to_existing: BondsToExisting | None
    bonds_between_inserted: BondsBetweenInserted | None


@dataclass(frozen=True)
class IntegrationStepTrace:
    """Sampled decisions and realized edits in the pre-edit node index space.

    ``sampled_node_deletions`` and ``sampled_insertions`` retain the original
    draws before size safeguards restore nodes or cancel insertions. The
    existing ``node_deletions`` and ``insertions`` masks describe applied edits.
    ``node_substitutions`` is unchanged by those safeguards, so its sampled and
    applied masks coincide.
    """

    positions: torch.Tensor
    atom_type_targets: torch.Tensor
    charge_targets: torch.Tensor
    node_substitutions: torch.Tensor
    node_deletions: torch.Tensor
    sampled_node_deletions: torch.Tensor
    edge_index: torch.Tensor
    edge_type_targets: torch.Tensor
    edge_substitutions: torch.Tensor
    insertions: torch.Tensor
    sampled_insertions: torch.Tensor
    insertion: InsertionStepTrace | None


@dataclass(frozen=True)
class SamplingStepTrace:
    """Observable model outputs, edits, and states for one sampling step.

    Tensor references are valid during the callback. Consumers retaining a
    trace should detach and clone only the fields they need. ``mol_t`` includes
    context coordinates before next-state recentering, as seen by the model.
    """

    mol_t: object
    mol_t_next: object
    t: torch.Tensor
    dt: float | torch.Tensor
    preds: dict
    integration: IntegrationStepTrace
    is_final: bool


__all__ = [
    "InsertionStepTrace",
    "IntegrationStepTrace",
    "NodeEditProbabilities",
    "SamplingStepTrace",
    "ScheduleStepMasses",
    "euler_position_mean",
    "node_edit_probabilities",
]
