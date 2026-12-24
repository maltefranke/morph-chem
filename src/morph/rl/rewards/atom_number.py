"""Simple non-reference TFPO rewards."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from morph.dataset.core.representation import Representation

from .common import _as_tensor, _iter_valid_mols
from .spec import RewardSpec, WrapperSpec

if TYPE_CHECKING:
    from collections.abc import Callable


def validity_reward(module, trajectory) -> tuple[torch.Tensor, dict[str, float]]:
    """Binary RDKit validity per graph."""
    device = trajectory.mol_final.x.device
    vals = [1.0 if ok else 0.0 for _, ok in _iter_valid_mols(module, trajectory)]
    r = _as_tensor(vals, device)
    return r, {"p_valid": float(r.mean())}


def _atom_counts(mol):
    counts = getattr(mol, "num_nodes_per_graph", None)
    if counts is not None:
        return counts.float()
    num_graphs = int(getattr(mol, "num_graphs", None) or mol.batch_size)
    return torch.bincount(mol.batch, minlength=num_graphs).float()


def n_atoms_reward(module, trajectory) -> tuple[torch.Tensor, dict[str, float]]:
    """Per-graph atom count. Higher = better. Pure geometry, no RDKit.

    Uses ``mol.num_graphs`` (set by the integrator / batching layer) as the
    canonical batch size, not ``mol.batch.max() + 1``. The max+1 form silently
    truncates the reward vector when the trailing graphs lose all their atoms
    to deletion, which then misaligns with TFPO's sampled groups.
    """
    counts = _atom_counts(trajectory.mol_final)
    return counts, {
        "n_atoms_mean": float(counts.mean()),
        "n_atoms_max": float(counts.max()) if counts.numel() else 0.0,
    }


def natoms_match_reward(module, trajectory) -> tuple[torch.Tensor, dict[str, float]]:
    """Reward atom counts near the target distribution's mean and scale."""
    mol = trajectory.mol_final
    counts = _atom_counts(mol)

    distributions = getattr(
        module,
        "loss_weight_distributions",
        module.distributions,
    )
    pmf = distributions.n_atoms_distribution.to(
        device=counts.device,
        dtype=torch.float32,
    )
    pmf = pmf / pmf.sum().clamp_min(1e-8)
    axis = torch.arange(pmf.numel(), device=counts.device, dtype=torch.float32)
    mean = (axis * pmf).sum()
    std = (((axis - mean) ** 2) * pmf).sum().clamp_min(1.0).sqrt()

    reward = torch.exp(-0.5 * ((counts - mean) / std).square())
    within = (counts - mean).abs() <= std
    return reward, {
        "n_atoms_mean": float(counts.mean()) if counts.numel() else 0.0,
        "natoms_target_mean": float(mean),
        "natoms_target_std": float(std),
        "natoms_frac_within_1sigma": float(within.float().mean()),
    }


def validity_gate_wrapper(base_reward_fn: Callable) -> Callable:
    """Multiply base reward by 0/1 RDKit validity per graph.

    Adds ``p_valid``, ``{base}_mean_valid``, ``{base}_max_valid`` diagnostics
    so users can see the gated and ungated reward signal side-by-side.
    """

    def wrapped(module, trajectory) -> tuple[torch.Tensor, dict[str, float]]:
        r, diag = base_reward_fn(module, trajectory)
        diag_out = dict(diag)

        device = r.device
        valid_mask = _as_tensor(
            [1.0 if ok else 0.0 for _, ok in _iter_valid_mols(module, trajectory)],
            device,
        )
        r_gated = r * valid_mask

        n_valid = int(valid_mask.sum().item())
        valid_vals = r_gated[valid_mask.bool()]
        diag_out["p_valid"] = float(valid_mask.mean())
        diag_out["reward_mean_pre_validity"] = float(r.mean())
        diag_out["reward_mean_post_validity"] = float(r_gated.mean())
        if n_valid > 0:
            diag_out["reward_mean_valid"] = float(valid_vals.mean())
            diag_out["reward_max_valid"] = float(valid_vals.max())
        return r_gated, diag_out

    return wrapped


# Binary validity is itself an RDKit measurement, so MOLECULE-only.
VALIDITY_SPEC = RewardSpec(
    fn=validity_reward,
    supported_representations=frozenset({Representation.MOLECULE}),
)
# Atom counting needs only positions+batch — works in every representation.
N_ATOMS_SPEC = RewardSpec(
    fn=n_atoms_reward,
    supported_representations=frozenset(Representation),
)
NATOMS_MATCH_SPEC = RewardSpec(
    fn=natoms_match_reward,
    supported_representations=frozenset(Representation),
)
# Validity gating requires RDKit-parseable molecules, so MOLECULE-only.
VALIDITY_GATE_SPEC = WrapperSpec(
    make=validity_gate_wrapper,
    supported_representations=frozenset({Representation.MOLECULE}),
)
