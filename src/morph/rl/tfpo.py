"""Fixed-schedule TFPO: grouped rewards, clipped updates and reference KL."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

import torch

from morph.performance import active_preset
from morph.rl.log_prob import action_log_probs, scored_total
from morph.rl.pocket_bundle import PocketPolicy
from morph.rl.replay import ReplayBatch
from morph.rl.sampling import replay_predictions, replicate_groups, rollout_trajectory
from morph.rl.selection import CheckpointSelector

if TYPE_CHECKING:
    from morph.rl.config import TFPOConfig


def group_advantages(rewards, group_size):
    """Normalize within each shared-prompt group (G=1 uses a batch baseline)."""
    if rewards.ndim != 1 or rewards.numel() < 2 or rewards.numel() % group_size:
        raise ValueError("Rewards must be a vector of at least two complete groups")
    grouped = rewards.reshape(-1, group_size) if group_size > 1 else rewards[None]
    return (
        (grouped - grouped.mean(-1, keepdim=True))
        / (grouped.std(-1, keepdim=True) + 1e-6)
    ).reshape(-1)


def reference_kl(policy, reference, cfg):
    """Per-channel sampled k3 penalty, retaining the old QM9 objective.

    Returns the summed penalty and its per-channel terms, so callers can log
    which channel pays the anchor without evaluating k3 twice.
    """
    omit = set(cfg.kl_omit_channels) | ({"pos"} if cfg.kl_omit_pos else set())
    names = [name for name in policy if name not in omit]
    if not names:
        return torch.zeros_like(next(iter(policy.values()))), {}
    difference = (
        torch.stack([reference[name] for name in names])
        - torch.stack([policy[name] for name in names])
    ).clamp(-cfg.log_ratio_clamp, cfg.log_ratio_clamp)
    result = dict(
        zip(names, (torch.expm1(difference) - difference).unbind(), strict=True)
    )
    return sum(result.values()), result


def _nonfinite_channels(channels):
    return [name for name, value in channels.items() if not value.isfinite().all()]


def _replay_steps(module, steps, cfg, cache):
    chunk_size = cfg.replay_chunk_size
    for start in range(0, len(steps), chunk_size):
        chunk = steps[start : start + chunk_size]
        if cache is not None:
            if start not in cache:
                cache[start] = ReplayBatch.pack(chunk)
            rows = cache[start].score(module, chunk, cfg)
        else:
            outputs = replay_predictions(module._get_model(), chunk)
            rows = [
                action_log_probs(module, preds, step, cfg)
                for step, preds in zip(chunk, outputs, strict=True)
            ]
        for i, (step, scores) in enumerate(zip(chunk, rows, strict=True)):
            yield start + i, step, scores, i == len(chunk) - 1


def tfpo_step(module, batch, cfg, optimizer, reward_fn, *, ref_module=None):
    """Collect once, score terminal rewards once, then replay for clipped updates."""
    if cfg.kl_coef > 0 and ref_module is None:
        raise ValueError("A positive kl_coef requires a frozen reference policy")
    trajectory = rollout_trajectory(
        module, replicate_groups(batch, cfg.group_size), cfg
    )
    rewards, reward_info = reward_fn(module, trajectory)
    rewards = rewards.detach()
    if (
        rewards.shape != (trajectory.mol_final.num_graphs,)
        or not torch.isfinite(rewards).all()
    ):
        raise ValueError("The reward must return one finite scalar per rollout")
    advantages = group_advantages(rewards, cfg.group_size)
    module._get_model().eval()
    cache = {} if active_preset() == "tfpo" else None
    reference = []
    if cfg.kl_coef > 0:
        with torch.no_grad():
            ref_module._get_model().eval()
            for _, _, scores, _ in _replay_steps(
                ref_module, trajectory.steps, cfg, cache
            ):
                reference.append(scores)

    totals = {"loss_ppo": 0.0, "loss_kl": 0.0, "ratio_mean": 0.0, "clip_fraction": 0.0}
    channel_means: dict[str, float] = {}
    grad_norm = 0.0
    per_pass = {}
    old_channels = torch.stack(
        [
            value
            for step in trajectory.steps
            for value in step.logp_old_channels.values()
        ]
    )
    parameters = [
        parameter for parameter in module.model.parameters() if parameter.requires_grad
    ]
    for pass_index in range(cfg.update_passes):
        objective_rows, kl_rows, policy_rows, ratios = [], [], [], []
        optimizer.zero_grad(set_to_none=True)
        chunk_losses = []
        diagnostics = []
        for index, step, channels, last in _replay_steps(
            module, trajectory.steps, cfg, cache
        ):
            scored = scored_total(channels, cfg.score_omit_channels)
            log_ratio = (scored - step.logp_old).clamp(
                -cfg.log_ratio_clamp, cfg.log_ratio_clamp
            )
            ratio = log_ratio.exp()
            clipped = ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps)
            ppo = -torch.minimum(ratio * advantages, clipped * advantages).mean()
            kl_channels = {}
            if reference:
                penalty, kl_channels = reference_kl(channels, reference[index], cfg)
                kl = cfg.kl_coef * penalty.mean()
            else:
                kl = ppo.new_zeros(())
            loss = (ppo + kl) / len(trajectory.steps)
            chunk_losses.append(loss)
            diagnostics.append((index, ppo, kl, channels))
            if last:
                finite = torch.isfinite(torch.stack(chunk_losses).detach())
                if not finite.all():
                    bad, p, k, row = diagnostics[int((~finite).nonzero()[0, 0])]
                    raise FloatingPointError(
                        f"Nonfinite TFPO loss at rollout step {bad}; optimizer was "
                        f"not stepped. ppo={float(p.detach()):.6g} "
                        f"kl={float(k.detach()):.6g} "
                        f"policy={_nonfinite_channels(row)} "
                        "reference="
                        f"{_nonfinite_channels(reference[bad]) if reference else []}"
                    )
                diagnostics.clear()
                # Each loss already has the full trajectory denominator. Including
                # the short last chunk here preserves the weight of every step.
                torch.autograd.backward(chunk_losses)
                chunk_losses.clear()
            with torch.no_grad():
                ratios.append(ratio.detach())
                objective_rows.extend(
                    (
                        ppo.detach(),
                        kl.detach(),
                        ratio.mean(),
                        (ratio != clipped).float().mean(),
                    )
                )
                kl_rows.extend(value.detach() for value in kl_channels.values())
                policy_rows.extend(value.detach() for value in channels.values())
        norm = torch.nn.utils.clip_grad_norm_(
            parameters, cfg.max_grad_norm, error_if_nonfinite=True
        )
        # Reduce detached metrics together and transfer them once per pass. Each
        # graph reduction stays in model precision, step accumulation in double.
        n_steps = len(trajectory.steps)
        objective = torch.stack(objective_rows).reshape(n_steps, len(totals))
        drift = (torch.stack(policy_rows) - old_channels).abs().mean(-1)
        columns = [objective]
        names = list(totals)
        if kl_rows:
            columns.append(torch.stack(kl_rows).mean(-1).reshape(n_steps, -1))
            names.extend(f"kl/{name}" for name in kl_channels)
        columns.append(drift.reshape(n_steps, -1))
        names.extend(f"logratio/{name}" for name in channels)
        stats = torch.cat(columns, dim=1)
        if stats.device.type == "mps":
            # Metal lacks double precision for the cross-step metric average.
            stats = stats.cpu()
        means = stats.mean(0, dtype=torch.float64)
        # A near-one mean can hide individual replay errors before the first update.
        max_deviation = (torch.stack(ratios) - 1).abs().amax()
        extra = torch.stack((max_deviation, norm)).to(means.device)
        values = torch.cat((means, extra)).tolist()
        pass_totals = {"max_ratio_deviation": values[-2]}
        for name, value in zip(names, values[:-2], strict=True):
            if name in totals:
                totals[name] += value / cfg.update_passes
                pass_totals[name] = value
            else:
                channel_means[name] = (
                    channel_means.get(name, 0.0) + value / cfg.update_passes
                )
        grad_norm += values[-1] / cfg.update_passes
        pass_totals["grad_norm"] = values[-1]
        per_pass.update(
            {
                f"pass_{pass_index + 1}/{name}": value
                for name, value in pass_totals.items()
            }
        )
        optimizer.step()
    if cfg.kl_coef:
        channel_means["kl/total"] = sum(
            value for key, value in channel_means.items() if key.startswith("kl/")
        )
    return {
        **reward_info,
        **totals,
        **per_pass,
        **channel_means,
        "loss": totals["loss_ppo"] + totals["loss_kl"],
        "grad_norm": grad_norm,
        "reward_mean": float(rewards.mean()),
        "reward_std": float(rewards.std()),
        "reward_min": float(rewards.min()),
        "reward_max": float(rewards.max()),
        "adv_abs_mean": float(advantages.abs().mean()),
        "rollout_steps": len(trajectory.steps),
        "n_atoms_mean": float(trajectory.mol_final.num_nodes_per_graph.float().mean()),
    }


def prepare_policy(module, *, use_ema=True):
    """Initialize live weights once; frozen EMA must never be the RL policy."""
    ema = getattr(module, "model_ema", None)
    if use_ema:
        if ema is None:
            raise ValueError("Select EMA when loading a single-network bundle policy")
        module.model.load_state_dict(ema.state_dict(), strict=True)
    module.use_ema_for_eval = False
    module.model.requires_grad_(True)
    if ema is not None:
        ema.requires_grad_(False)
    module.eval()
    return module


def frozen_reference(module):
    """Copy the active policy for KL replay, omitting its unused EMA replica."""
    ema = getattr(module, "model_ema", None)
    active = module._get_model()
    memo = {id(ema): None} if ema is not None and ema is not active else {}
    return deepcopy(module, memo).requires_grad_(False).eval()


def save_policy(module, path, cfg, *, step, reward_ema, checkpoint_selection=None):
    """Save reloadable model weights, synchronizing EMA with the trained policy.

    This draft checkpoint is for evaluation or restarting from weights. It does
    not claim exact optimizer/RNG/diversity-memory resume.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(module, "model_ema"):
        module.model_ema.load_state_dict(module.model.state_dict(), strict=True)
    hyper_parameters = dict(module.hparams)
    hyper_parameters.update(
        rl_checkpoint=True,
        use_ema_for_eval=False,
        representation=module.representation.value,
    )
    payload = {
        "state_dict": module.state_dict(),
        "hyper_parameters": hyper_parameters,
        "tfpo_config": asdict(cfg),
        "step": step,
        "optimizer_steps": step * cfg.update_passes,
        "reward_ema": reward_ema,
        "checkpoint_selection": checkpoint_selection,
    }
    if isinstance(module, PocketPolicy):
        payload.update(module.checkpoint_fields())
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(
    module,
    dataloader,
    cfg: TFPOConfig,
    *,
    reward_fn,
    n_updates,
    lr,
    device="cpu",
    save_path=None,
    save_every=None,
    best_save_path=None,
    best_ema_beta=0.9,
    best_warmup_steps=3,
    best_metric="reward_mean",
    best_pass_floor=0.30,
    best_tanimoto_ceiling=0.80,
    log_every=1,
    logger=None,
    max_seconds=None,
):
    """Train with a frozen initialization; stop on a budget after a full update."""
    if n_updates < 1 or lr <= 0 or log_every < 1 or not 0 <= best_ema_beta < 1:
        raise ValueError(
            "Invalid training length, learning rate, log cadence or EMA beta"
        )
    if max_seconds is not None and (not isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive, or None")
    if save_every is not None and (save_every < 1 or not save_path):
        raise ValueError("save_every needs a positive interval and a save_path")
    selector = CheckpointSelector(
        best_metric,
        ema_beta=best_ema_beta,
        warmup_steps=best_warmup_steps,
        pass_floor=best_pass_floor,
        tanimoto_ceiling=best_tanimoto_ceiling,
    )
    if best_save_path:
        if save_path and Path(best_save_path).resolve() == Path(save_path).resolve():
            raise ValueError("Final and best checkpoint paths must differ")
        if best_metric == "guarded_affinity" and Path(best_save_path).exists():
            raise FileExistsError(
                f"Refusing to reuse a stale guarded checkpoint: {best_save_path}"
            )
    started = monotonic()
    module.to(device)
    if module.use_ema_for_eval:
        raise ValueError("Call prepare_policy before training")
    reference = frozen_reference(module) if cfg.kl_coef else None
    optimizer = torch.optim.Adam(
        [p for p in module.model.parameters() if p.requires_grad], lr=lr
    )
    iterator = iter(dataloader)
    reward_ema = None
    periodic = []
    for step in range(n_updates):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            try:
                batch = next(iterator)
            except StopIteration as exc:
                raise ValueError(
                    "RL dataloader is empty; reduce the rollout batch size"
                ) from exc
        batch = tuple(mol.to(device) for mol in batch)
        info = tfpo_step(module, batch, cfg, optimizer, reward_fn, ref_module=reference)
        value = info["reward_mean"]
        reward_ema = (
            value
            if reward_ema is None
            else best_ema_beta * reward_ema + (1 - best_ema_beta) * value
        )
        info["reward_ema"] = reward_ema
        completed_updates = step + 1
        if best_save_path:
            if selector.observe(info, completed_updates=completed_updates):
                save_policy(
                    module,
                    best_save_path,
                    cfg,
                    step=completed_updates,
                    reward_ema=reward_ema,
                    checkpoint_selection=selector.summary(),
                )
            info["selection/admissible"] = float(selector.admissible)
            info["selection/best_update"] = selector.selected_update or 0
            if selector.ema is not None:
                info["selection/ema"] = selector.ema
        if (
            save_every
            and completed_updates % save_every == 0
            and (completed_updates < n_updates)
        ):
            # Budget-indexed checkpoint: an honest "final at N updates" that
            # commits to a budget instead of selecting a best step.
            path = Path(save_path)
            step_path = path.with_name(f"{path.stem}_{completed_updates:04d}.pt")
            save_policy(
                module,
                step_path,
                cfg,
                step=completed_updates,
                reward_ema=reward_ema,
            )
            periodic.append(str(step_path))
        if logger:
            logger.log(info, step=step)
        if step % log_every == 0:
            print(
                f"[tfpo] step={step} "
                + " ".join(f"{key}={value:.5g}" for key, value in info.items()),
                flush=True,
            )
        elapsed = monotonic() - started
        stopped_for_time = (
            max_seconds is not None
            and elapsed >= max_seconds
            and completed_updates < n_updates
        )
        if stopped_for_time:
            print(
                f"[tfpo] Time budget reached after {completed_updates} updates "
                f"({elapsed:.1f}s); saving and exiting normally",
                flush=True,
            )
            break
    # Preserve QM9's short-run fallback. Pocket runs must never label an
    # ineligible final policy as guarded best.
    if (
        best_save_path
        and selector.selected_update is None
        and best_metric == "reward_mean"
    ):
        selector.fallback = True
        selector.selected_update = completed_updates
        save_policy(
            module,
            best_save_path,
            cfg,
            step=completed_updates,
            reward_ema=reward_ema,
            checkpoint_selection=selector.summary(),
        )
    selection = (
        selector.summary()
        if best_save_path
        else {"status": "disabled", "metric": best_metric}
    )
    if save_path:
        save_policy(
            module,
            save_path,
            cfg,
            step=completed_updates,
            reward_ema=reward_ema,
            checkpoint_selection=selection,
        )
    info.update(
        periodic_checkpoints=periodic,
        completed_updates=completed_updates,
        optimizer_steps=completed_updates * cfg.update_passes,
        training_seconds=elapsed,
        stopped_for_time=stopped_for_time,
        checkpoint_selection=selection,
    )
    return info
