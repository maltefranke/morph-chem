"""Training-batch checkpoint selection, separate from the optimization reward."""

from math import isfinite


class CheckpointSelector:
    """Maximize an eligible-batch EMA, retaining the old pocket selection rules.

    Warmup counts completed updates: warmup=20 permits the first save at update
    21. Metrics come from the rollout before that update; saved weights are the
    post-update policy, matching the legacy implementation.
    """

    def __init__(
        self,
        metric="reward_mean",
        *,
        ema_beta=0.9,
        warmup_steps=3,
        pass_floor=0.30,
        tanimoto_ceiling=0.80,
    ):
        if metric not in ("reward_mean", "guarded_affinity"):
            raise ValueError(f"Unknown checkpoint selection metric: {metric}")
        if not 0 <= ema_beta < 1 or warmup_steps < 0:
            raise ValueError("Invalid selection EMA beta or warmup")
        if not 0 <= pass_floor <= 1 or not 0 <= tanimoto_ceiling <= 1:
            raise ValueError("Selection guards must be between zero and one")
        self.metric = metric
        self.ema_beta = ema_beta
        self.warmup_steps = warmup_steps
        self.pass_floor = pass_floor
        self.tanimoto_ceiling = tanimoto_ceiling
        self.ema = None
        self.best_ema = None
        self.eligible_batches = 0
        self.selected_update = None
        self.selected_metrics = None
        self.admissible = False
        self.fallback = False

    def observe(self, info, *, completed_updates):
        """Return whether this post-update policy should replace the checkpoint."""
        names = (
            (
                "vina_mean_valid",
                "gate/pass_fraction",
                "diversity/mean_pairwise_tanimoto",
            )
            if self.metric == "guarded_affinity"
            else ("reward_mean",)
        )
        metrics = {name: info.get(name) for name in names}
        self.admissible = all(
            value is not None and isfinite(value) for value in metrics.values()
        )
        if self.admissible and self.metric == "guarded_affinity":
            self.admissible = (
                self.pass_floor <= metrics["gate/pass_fraction"] <= 1
                and 0
                <= metrics["diversity/mean_pairwise_tanimoto"]
                <= self.tanimoto_ceiling
            )
        if not self.admissible:
            return False
        value = (
            -metrics["vina_mean_valid"]
            if self.metric == "guarded_affinity"
            else metrics["reward_mean"]
        )
        self.eligible_batches += 1
        self.ema = (
            value
            if self.ema is None
            else self.ema_beta * self.ema + (1 - self.ema_beta) * value
        )
        if completed_updates <= self.warmup_steps:
            return False
        if self.best_ema is not None and self.ema <= self.best_ema:
            return False
        self.best_ema = self.ema
        self.selected_update = completed_updates
        self.selected_metrics = metrics
        return True

    def summary(self):
        """JSON-safe provenance for the checkpoint and the training summary."""
        return {
            "metric": self.metric,
            "status": (
                "final_fallback"
                if self.fallback
                else "selected"
                if self.selected_update is not None
                else "no_eligible_checkpoint"
            ),
            "ema_beta": self.ema_beta,
            "warmup_steps": self.warmup_steps,
            "pass_floor": self.pass_floor
            if self.metric == "guarded_affinity"
            else None,
            "tanimoto_ceiling": (
                self.tanimoto_ceiling if self.metric == "guarded_affinity" else None
            ),
            "eligible_batches": self.eligible_batches,
            "selected_update": self.selected_update,
            "selected_rollout_policy_update": (
                self.selected_update - 1 if self.selected_update is not None else None
            ),
            "selected_ema": self.best_ema,
            "selected_metrics": self.selected_metrics,
        }
