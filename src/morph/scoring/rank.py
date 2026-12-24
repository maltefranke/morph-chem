"""The old pocket experiment's gated Gaussian-rank reward, without Torch."""

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from morph.scoring.vina import pairwise_diversity

WEIGHTS = {
    "affinity": 0.55,
    "qed": 0.15,
    "sa": 0.15,
    "diversity": 0.10,
    "geometry": 0.05,
}


def gaussian_rank(values):
    """Average tied ranks; a tied or singleton population contributes zero."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Ranks require finite values")
    return ndtri(rankdata(values, method="average") / (len(values) + 1))


def rank_rewards(rows, mols, group_size):
    """Rank survivors within each group, retaining geometry signal for failures."""
    n = len(rows)
    if len(mols) != n or group_size < 2 or not n or n % group_size:
        raise ValueError("Reward inputs must contain complete, aligned groups")
    gate = np.asarray(
        [r["status"] == "ok" and r["valid"] and r["geometry_gate"] for r in rows]
    )
    geometry = np.asarray([min(r["frac_bonds"], r["frac_angles"]) for r in rows])
    rewards = np.zeros(n)
    diversity = np.zeros(n)
    sigma_floor = 0.5 * np.sqrt(sum(w * w for w in WEIGHTS.values()))
    for start in range(0, n, group_size):
        good = np.flatnonzero(gate[start : start + group_size]) + start
        bad = np.flatnonzero(~gate[start : start + group_size]) + start
        mu = sigma = 0.0
        if len(good):
            diversity[good] = pairwise_diversity([mols[i] for i in good])
            terms = {
                "affinity": [
                    -rows[i]["vina_score"] / np.cbrt(max(1, rows[i]["heavy_atoms"]))
                    for i in good
                ],
                "qed": [min(rows[i]["qed"] / 0.5, 1) for i in good],
                "sa": [min(rows[i]["sa_norm"] / 0.7, 1) for i in good],
                "geometry": geometry[good],
                "diversity": diversity[good],
            }
            rewards[good] = sum(
                WEIGHTS[key] * gaussian_rank(value) for key, value in terms.items()
            )
            mu = float(rewards[good].mean())
            sigma = max(float(rewards[good].std()), sigma_floor)
        if len(bad):
            rewards[bad] = (
                mu - 3 * sigma + WEIGHTS["geometry"] * gaussian_rank(geometry[bad])
            )
    info = {
        # Keep the old log meaning: p_valid is the fraction reaching Vina/ranking.
        "p_valid": float(gate.mean()),
        "p_graph_valid": float(np.mean([r["valid"] for r in rows])),
        "gate_fraction": float(gate.mean()),
        "gate/pass_fraction": float(gate.mean()),
        "scoring_failures": sum(r["status"] == "scoring_failed" for r in rows),
    }
    if gate.any():
        # Reuse reward fingerprints in the usual one-pocket, one-group batch.
        # With multiple groups the guard still measures the entire survivor set.
        gated_diversity = (
            diversity[gate]
            if n == group_size
            else pairwise_diversity([mols[i] for i in np.flatnonzero(gate)])
        )
        info["diversity/mean_pairwise_tanimoto"] = float(1 - np.mean(gated_diversity))
    for name in ("vina_score", "qed", "sa_norm", "heavy_atoms"):
        values = [rows[i][name] for i in np.flatnonzero(gate)]
        if values:
            info[f"{name}_mean_gated"] = float(np.mean(values))
    old_names = {
        "vina_score": "vina",
        "qed": "qed",
        "sa_norm": "sa",
        "heavy_atoms": "heavy_atoms",
    }
    for name, old_name in old_names.items():
        if f"{name}_mean_gated" in info:
            info[f"{old_name}_mean_valid"] = info[f"{name}_mean_gated"]
    return rewards.tolist(), info
