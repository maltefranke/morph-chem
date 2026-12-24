"""Configuration for fixed-schedule TFPO."""

import math
from dataclasses import dataclass, field

from morph.rl.log_prob import CHANNELS


@dataclass(frozen=True)
class TFPOConfig:
    """Policy exploration and optimization settings (normalized coordinates)."""

    sigma_explore: float = 0.05
    sigma_ins: float = 0.05
    num_integration_steps: int = 100
    group_size: int = 8
    clip_eps: float = 0.2
    kl_coef: float = 0.02
    kl_omit_pos: bool = True
    # Channels dropped from the clipped surrogate: their decisions are still
    # sampled, but stop contributing to the policy score. The rollout total is
    # filtered identically, so the importance ratio stays consistent.
    score_omit_channels: tuple[str, ...] = field(default_factory=tuple)
    # Channels dropped from the k3 anchor, unioned with kl_omit_pos.
    kl_omit_channels: tuple[str, ...] = field(default_factory=tuple)
    update_passes: int = 2
    max_grad_norm: float = 1.0
    log_ratio_clamp: float = 20.0
    replay_chunk_size: int = 1

    def __post_init__(self):
        """Reject undefined Gaussian densities and invalid optimization settings."""
        for name in ("sigma_explore", "sigma_ins", "max_grad_norm", "log_ratio_clamp"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "num_integration_steps",
            "update_passes",
            "group_size",
            "replay_chunk_size",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < self.clip_eps < 1:
            raise ValueError("clip_eps must be between zero and one")
        if not math.isfinite(self.kl_coef) or self.kl_coef < 0:
            raise ValueError("kl_coef must be finite and nonnegative")
        for name in ("score_omit_channels", "kl_omit_channels"):
            names = tuple(getattr(self, name))
            unknown = sorted(set(names) - set(CHANNELS))
            if unknown:
                raise ValueError(
                    f"{name} names unknown channels {unknown}; "
                    f"choose from {list(CHANNELS)}"
                )
            if len(set(names)) != len(names):
                raise ValueError(f"{name} repeats a channel")
            object.__setattr__(self, name, names)
        if not set(CHANNELS) - set(self.score_omit_channels):
            raise ValueError("score_omit_channels must leave a channel to score")
