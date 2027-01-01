#!/usr/bin/env python3
"""Gate 4.1 independent PPO telemetry implementation (no trainer/env imports).

Provides:
- TelemetryPPO: a drop-in subclass of rsl_rl 5.0.1 PPO whose update() reproduces
  the official update math line-for-line for the non-recurrent, no-RND, no-symmetry,
  single-device configuration used by Gate3/Gate4.1, while recording:
  approx KL mean/max, actor/critic pre/post-clip global grad norm, policy std,
  entropy, value loss, surrogate/policy loss, learning rate, explained variance,
  and normalizer count/per-dim mean/std statistics with phase-aware classification.
- normalizer_stats_for_model / actor_obs_names / critic_obs_names: per-dimension
  observation normalization views; unvisited phase one-hot dims with std=0 are
  explicitly classified as inactive phase dims and NOT reported as numeric anomalies.
- TelemetryRecorder: CSV + TensorBoard writer for iteration telemetry, including
  per-dim normalizer columns and long-format normalizer_dims.csv.
- TerminationTelemetry: episode/step termination reason aggregation and safety
  termination rate definitions.

No real training/simulation is invoked here. The math-invariance test compares
TelemetryPPO against stock rsl_rl PPO on the same synthetic rollout/state/RNG.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage  # noqa: F401  (re-export for tests/type clarity)

PHASE_NAMES = (
    "init",
    "A_transfer",
    "A_hold",
    "B_transfer",
    "B_hold",
    "B_return",
    "A_hold2",
    "A_return",
    "center",
)
JOINT_NAMES = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)


def actor_obs_names() -> list[str]:
    names: list[str] = []
    names += [f"base_ang_vel_{a}" for a in ("x", "y", "z")]
    names += [f"projected_gravity_{a}" for a in ("x", "y", "z")]
    names += [f"joint_pos_rel_{j}" for j in JOINT_NAMES]
    names += [f"joint_vel_{j}" for j in JOINT_NAMES]
    names += [f"last_residual_{j}" for j in JOINT_NAMES]
    names += [f"phase_{p}" for p in PHASE_NAMES]
    names += ["sA", "sB"]
    assert len(names) == 59
    return names


def critic_obs_names() -> list[str]:
    names = actor_obs_names()
    names += [f"base_lin_vel_{a}" for a in ("x", "y", "z")]
    names += [f"com_rel_home_{a}" for a in ("x", "y", "z")]
    names += [f"com_vel_fd_{a}" for a in ("x", "y", "z")]
    names += ["foot_contact_count_left", "foot_contact_count_right"]
    names += ["foot_normal_force_bw_left", "foot_normal_force_bw_right"]
    names += ["foot_min_z_left", "foot_min_z_left_upper", "foot_min_z_right", "foot_min_z_right_upper"]
    names += ["other_contact_count", "self_collision_found"]
    assert len(names) == 78
    return names


def _finite_float(x: torch.Tensor) -> bool:
    return bool(torch.isfinite(x).all())


def normalizer_stats_for_model(
    model: Any,
    obs_names: list[str] | tuple[str, ...],
    *,
    phase_names: tuple[str, ...] = PHASE_NAMES,
    visited_phases: set[str] | list[str] | None = None,
    std_zero_tol: float = 1e-12,
) -> dict[str, Any]:
    """Per-dimension normalizer statistics with phase-aware classification.

    Phase one-hot dimensions are identified by name prefix ``phase_``. A phase
    dimension with std=0 and no evidence of visits (explicit visited_phases set
    lacking that phase, or fallback mean~0 & std~0 when visited_phases is None)
    is classified as phase_unvisited / inactive, never as a numeric anomaly.
    """
    normalizer = getattr(model, "obs_normalizer", None)
    if normalizer is None or not hasattr(normalizer, "_mean") or not hasattr(normalizer, "_std"):
        return {
            "present": False,
            "obs_dim": len(obs_names),
            "count": None,
            "mean_l2": None,
            "mean_min": None, "mean_max": None,
            "std_mean": None, "std_min": None, "std_max": None,
            "min_std": None, "min_std_excluding_unvisited_phase": None,
            "min_std_nonphase": None,
            "zero_std_dim_count": None,
            "zero_std_nonphase_dim_count": None,
            "unvisited_phase_dim_count": None,
            "active_phase_zero_std_dim_count": None,
            "numeric_anomaly": False,
            "numeric_anomalies": ["normalizer_missing"],
            "dims": [],
        }
    mean = normalizer._mean.detach().float().reshape(-1).cpu()
    # `_std` is a registered buffer; recompute from var when available.
    if hasattr(normalizer, "_var"):
        std = torch.sqrt(torch.clamp(normalizer._var.detach().float().reshape(-1), min=0.0)).cpu()
        std_attr = normalizer._std.detach().float().reshape(-1).cpu()
        if std.numel() == std_attr.numel() and torch.isfinite(std).all() and torch.isfinite(std_attr).all():
            # Keep consistency with actual forward() buffer `_std`.
            std = std_attr
    else:
        std = normalizer._std.detach().float().reshape(-1).cpu()
    count = normalizer.count.detach().cpu() if hasattr(normalizer, "count") else None
    if mean.numel() != len(obs_names) or std.numel() != len(obs_names):
        raise ValueError(f"normalizer dims mean={mean.numel()} std={std.numel()} names={len(obs_names)}")
    visited = None if visited_phases is None else set(visited_phases)
    dims: list[dict[str, Any]] = []
    numeric_anomalies: list[str] = []
    zero_std_dims: list[str] = []
    zero_std_nonphase: list[str] = []
    zero_std_phase: list[str] = []
    unvisited_phase_dims: list[str] = []
    visited_zero_std_phase_dims: list[str] = []
    for i, name in enumerate(obs_names):
        m = float(mean[i].item())
        s = float(std[i].item())
        finite = math.isfinite(m) and math.isfinite(s)
        if not finite:
            numeric_anomalies.append(name)
        is_phase = name.startswith("phase_")
        phase_name = name[len("phase_"):] if is_phase else None
        if is_phase:
            if visited is not None:
                phase_unvisited = phase_name not in visited
            else:
                phase_unvisited = abs(m) < 1e-8 and s < 1e-8
        else:
            phase_unvisited = False
        zero_std = finite and s <= float(std_zero_tol)
        if zero_std:
            zero_std_dims.append(name)
            if is_phase:
                zero_std_phase.append(name)
                if phase_unvisited:
                    unvisited_phase_dims.append(name)
                else:
                    visited_zero_std_phase_dims.append(name)
            else:
                zero_std_nonphase.append(name)
        dims.append({
            "index": i,
            "name": name,
            "mean": m,
            "std": s,
            "is_phase": is_phase,
            "phase_name": phase_name,
            "phase_unvisited": bool(phase_unvisited),
            "zero_std": bool(zero_std),
            "finite": bool(finite),
        })
    finite_mask = torch.isfinite(mean) & torch.isfinite(std)
    # Stats excluding unvisited phase dims (avoid false alarms from absent phases)
    unvisited_idx = {d["index"] for d in dims if d["phase_unvisited"]}
    active_std = [std[i] for i in range(len(obs_names)) if i not in unvisited_idx and bool(torch.isfinite(std[i]))]
    nonphase_std = [std[i] for i in range(len(obs_names)) if not obs_names[i].startswith("phase_") and bool(torch.isfinite(std[i]))]
    std_finite = std[finite_mask]
    mean_finite = mean[finite_mask]
    return {
        "present": True,
        "obs_dim": len(obs_names),
        "count": int(count.item()) if count is not None else None,
        "mean_l2": float(torch.linalg.vector_norm(mean.double())) if bool(torch.isfinite(mean).all()) else float("nan"),
        "mean_min": float(mean_finite.min()) if mean_finite.numel() else None,
        "mean_max": float(mean_finite.max()) if mean_finite.numel() else None,
        "std_mean": float(std_finite.mean()) if std_finite.numel() else None,
        "std_min": float(std_finite.min()) if std_finite.numel() else None,
        "std_max": float(std_finite.max()) if std_finite.numel() else None,
        "min_std": float(std_finite.min()) if std_finite.numel() else None,
        "min_std_excluding_unvisited_phase": float(torch.min(torch.stack(active_std)).item()) if active_std else None,
        "min_std_nonphase": float(torch.min(torch.stack(nonphase_std)).item()) if nonphase_std else None,
        "zero_std_dim_count": len(zero_std_dims),
        "zero_std_nonphase_dim_count": len(zero_std_nonphase),
        "unvisited_phase_dim_count": len(unvisited_phase_dims),
        "zero_std_phase_dim_count": len(zero_std_phase),
        "visited_phase_zero_std_dim_count": len(visited_zero_std_phase_dims),
        "active_phase_zero_std_dim_count": len(visited_zero_std_phase_dims),
        "unvisited_phase_dims": unvisited_phase_dims,
        "zero_std_nonphase_dims": zero_std_nonphase,
        "zero_std_dims": zero_std_dims,
        "numeric_anomaly": len(numeric_anomalies) > 0,
        "numeric_anomalies": numeric_anomalies,
        "phase_unvisited_is_not_numeric_anomaly": True,
        "dims": dims,
    }


def _grad_global_norm(module: nn.Module) -> float:
    total = 0.0
    with torch.no_grad():
        for p in module.parameters():
            if p.grad is not None:
                total += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(total)


def _explained_variance(returns: torch.Tensor, values: torch.Tensor) -> float:
    r = returns.detach().float().reshape(-1)
    v = values.detach().float().reshape(-1)
    if r.numel() == 0 or not bool(torch.isfinite(r).all() and torch.isfinite(v).all()):
        return float("nan")
    var_r = float(torch.var(r, unbiased=False).item())
    var_err = float(torch.var(r - v, unbiased=False).item())
    if var_r <= 1e-12:
        return 1.0 if var_err <= 1e-12 else 0.0
    return float(1.0 - var_err / var_r)


class TelemetryPPO(PPO):
    """rsl_rl PPO subclass with non-invasive telemetry collection.

    The update math is copied from rsl_rl 5.0.1 PPO.update for the
    non-recurrent, no-RND, no-symmetry, single-device path (Gate3/Gate4.1 config).
    Unsupported configurations raise NotImplementedError rather than silently
    differing. Extra inference/norm computations do not consume RNG or alter grads.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_telemetry: dict[str, Any] = {}
        self.visited_phases: set[str] | None = None
        if self.is_multi_gpu:
            raise NotImplementedError("TelemetryPPO supports single-device PPO only")
        if self.actor.is_recurrent or self.critic.is_recurrent:
            raise NotImplementedError("TelemetryPPO supports non-recurrent MLPModel only")

    def set_visited_phases(self, visited_phases: set[str] | list[str] | None) -> None:
        self.visited_phases = None if visited_phases is None else set(visited_phases)

    def update(self) -> dict[str, float]:
        if self.rnd is not None or self.symmetry is not None:
            raise NotImplementedError("TelemetryPPO math-invariance is implemented/audited for rnd=None, symmetry=None")
        if self.is_multi_gpu:
            raise NotImplementedError("TelemetryPPO supports single-device PPO only")

        st = self.storage
        explained_var = _explained_variance(st.returns, st.values)
        lr_start = float(self.learning_rate)

        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        value_losses_recorded: list[float] = []
        kl_means: list[float] = []
        kl_maxes: list[float] = []
        kl_mins: list[float] = []
        actor_pre: list[float] = []
        critic_pre: list[float] = []
        actor_post: list[float] = []
        critic_post: list[float] = []

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            adaptive_kl = self.desired_kl is not None and self.schedule == "adaptive"
            if adaptive_kl:
                # Same block/operations as stock PPO adaptive KL branch, plus
                # non-mutating telemetry recording of the same KL tensor.
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_flat = kl.detach().float().reshape(-1)
                    kl_means.append(float(kl_flat.mean().item()))
                    kl_maxes.append(float(kl_flat.max().item()))
                    kl_mins.append(float(kl_flat.min().item()))
                    kl_mean = torch.mean(kl)
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate
            else:
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_flat = kl.detach().float().reshape(-1)
                    kl_means.append(float(kl_flat.mean().item()))
                    kl_maxes.append(float(kl_flat.max().item()))
                    kl_mins.append(float(kl_flat.min().item()))

            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
            surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            self.optimizer.zero_grad()
            loss.backward()

            # Telemetry: pre-clip norms before same clip calls/order as stock PPO.
            actor_pre.append(_grad_global_norm(self.actor))
            critic_pre.append(_grad_global_norm(self.critic))

            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)

            # Telemetry: post-clip norms before optimizer step.
            actor_post.append(_grad_global_norm(self.actor))
            critic_post.append(_grad_global_norm(self.critic))

            self.optimizer.step()

            value_losses_recorded.append(float(value_loss.item()))
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates

        self.storage.clear()

        std_vec = ()
        if hasattr(self.actor, "output_std"):
            std_vec = self.actor.output_std.detach().float().reshape(-1).cpu()
        std_mean = float(std_vec.mean()) if std_vec.numel() else float("nan")
        std_min = float(std_vec.min()) if std_vec.numel() else float("nan")
        std_max = float(std_vec.max()) if std_vec.numel() else float("nan")

        actor_norm = normalizer_stats_for_model(
            self.actor, actor_obs_names(), phase_names=PHASE_NAMES, visited_phases=self.visited_phases
        )
        critic_norm = normalizer_stats_for_model(
            self.critic, critic_obs_names(), phase_names=PHASE_NAMES, visited_phases=self.visited_phases
        )
        telemetry: dict[str, Any] = {
            "approx_kl_mean": float(np.mean(kl_means)) if kl_means else float("nan"),
            "approx_kl_max": float(np.max(kl_maxes)) if kl_maxes else float("nan"),
            "approx_kl_min": float(np.min(kl_mins)) if kl_mins else float("nan"),
            "approx_kl_minibatch_count": len(kl_means),
            "actor_grad_norm_preclip": float(np.max(actor_pre)) if actor_pre else float("nan"),
            "actor_grad_norm_preclip_mean": float(np.mean(actor_pre)) if actor_pre else float("nan"),
            "critic_grad_norm_preclip": float(np.max(critic_pre)) if critic_pre else float("nan"),
            "critic_grad_norm_preclip_mean": float(np.mean(critic_pre)) if critic_pre else float("nan"),
            "actor_grad_norm_postclip": float(np.max(actor_post)) if actor_post else float("nan"),
            "actor_grad_norm_postclip_mean": float(np.mean(actor_post)) if actor_post else float("nan"),
            "critic_grad_norm_postclip": float(np.max(critic_post)) if critic_post else float("nan"),
            "critic_grad_norm_postclip_mean": float(np.mean(critic_post)) if critic_post else float("nan"),
            "grad_norm_preclip_max": float(max(max(actor_pre), max(critic_pre))) if actor_pre else float("nan"),
            "grad_norm_postclip_max": float(max(max(actor_post), max(critic_post))) if actor_post else float("nan"),
            "policy_std_mean": std_mean,
            "policy_std_min": std_min,
            "policy_std_max": std_max,
            "entropy_mean": float(mean_entropy),
            "policy_entropy_mean": float(mean_entropy),
            "value_loss_mean": float(mean_value_loss),
            "value_loss_last_minibatch": value_losses_recorded[-1] if value_losses_recorded else float("nan"),
            "surrogate_loss_mean": float(mean_surrogate_loss),
            "policy_loss_mean": float(mean_surrogate_loss),
            "learning_rate": float(self.learning_rate),
            "learning_rate_start": lr_start,
            "explained_variance": float(explained_var),
            "actor_obs_normalizer_count": actor_norm.get("count"),
            "actor_obs_normalizer_mean_l2": actor_norm.get("mean_l2"),
            "actor_obs_normalizer_min_std": actor_norm.get("min_std"),
            "actor_obs_normalizer_min_std_nonphase": actor_norm.get("min_std_nonphase"),
            "actor_obs_normalizer_std_mean": actor_norm.get("std_mean"),
            "actor_obs_normalizer_zero_std_nonphase_dim_count": actor_norm.get("zero_std_nonphase_dim_count"),
            "actor_obs_normalizer_unvisited_phase_dim_count": actor_norm.get("unvisited_phase_dim_count"),
            "critic_obs_normalizer_count": critic_norm.get("count"),
            "critic_obs_normalizer_mean_l2": critic_norm.get("mean_l2"),
            "critic_obs_normalizer_min_std": critic_norm.get("min_std"),
            "critic_obs_normalizer_min_std_nonphase": critic_norm.get("min_std_nonphase"),
            "critic_obs_normalizer_std_mean": critic_norm.get("std_mean"),
            "critic_obs_normalizer_zero_std_nonphase_dim_count": critic_norm.get("zero_std_nonphase_dim_count"),
            "critic_obs_normalizer_unvisited_phase_dim_count": critic_norm.get("unvisited_phase_dim_count"),
            "normalizers": {"actor": actor_norm, "critic": critic_norm},
        }
        self.last_telemetry = telemetry
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        return loss_dict


class TerminationTelemetry:
    """Aggregate episode/step termination reasons and safety termination rates.

    Definitions (documented in GATE41_TELEMETRY_AUDIT.md):
    - safety_termination_rate_per_env_step = sum(safety_termination_count) / env_steps
      where env_steps = num_envs * num_steps_per_env for one rollout/iteration.
    - safety_termination_rate_per_done_episode = safety_terms / (safety_terms +
      timeout_terms); denominator is completed done events in the same rollout.
    - reason shares use counts summed over increments; timeout is a reason bucket.
    """

    def __init__(self):
        self.reason_totals: dict[str, float] = {}

    def observe(
        self,
        *,
        iteration: int,
        num_envs: int,
        num_steps_per_env: int,
        safety_termination_count: int | float,
        timeout_count: int | float,
        termination_reason_counts: dict[str, float] | None = None,
        completed_episodes: int | float | None = None,
    ) -> dict[str, Any]:
        env_steps = int(num_envs) * int(num_steps_per_env)
        if env_steps <= 0:
            raise ValueError("env_steps must be positive")
        safety = float(safety_termination_count)
        timeout = float(timeout_count)
        done = safety + timeout
        reason_counts = {str(k): float(v) for k, v in (termination_reason_counts or {}).items()}
        reason_counts["time_out_780"] = reason_counts.get("time_out_780", 0.0) + timeout
        for k, v in reason_counts.items():
            self.reason_totals[k] = self.reason_totals.get(k, 0.0) + float(v)
        total_reason_count = sum(reason_counts.values())
        reason_rates = {f"term_rate_{k}": (float(v) / env_steps) for k, v in reason_counts.items()}
        reason_fractions = {
            f"term_fraction_{k}": (float(v) / total_reason_count if total_reason_count > 0 else 0.0)
            for k, v in reason_counts.items()
        }
        dominant = max(reason_counts.items(), key=lambda kv: kv[1])[0] if total_reason_count > 0 else "none"
        out: dict[str, Any] = {
            "iteration": int(iteration),
            "num_envs": int(num_envs),
            "num_steps_per_env": int(num_steps_per_env),
            "env_steps_in_rollout": env_steps,
            "safety_termination_count": safety,
            "timeout_count": timeout,
            "done_event_count": done,
            "completed_episodes_reported": None if completed_episodes is None else float(completed_episodes),
            "safety_termination_rate_per_env_step": safety / env_steps,
            "safety_termination_rate_per_done_episode": (safety / done) if done > 0 else 0.0,
            "timeout_rate_per_done_episode": (timeout / done) if done > 0 else 0.0,
            "dominant_termination_reason": dominant,
            "termination_reason_counts": reason_counts,
            "termination_reason_rates": reason_rates,
            "termination_reason_fractions": reason_fractions,
        }
        for k, v in reason_counts.items():
            out[f"term_reason_count_{k}"] = float(v)
        for k, v in reason_rates.items():
            out[k] = float(v)
        for k, v in reason_fractions.items():
            out[k] = float(v)
        return out

    @staticmethod
    def aggregate_step_logs(step_rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate Gate3-style per-step log rows (reads count fields only)."""
        keys = ("safety_termination_count", "timeout_count", "completed_episodes")
        sums: dict[str, float] = {}
        for k in keys:
            vals = [float(r[k]) for r in step_rows if k in r]
            sums[k] = float(sum(vals)) if vals else 0.0
        reasons: dict[str, float] = {}
        for r in step_rows:
            for k, v in r.items():
                if k.startswith("term_") and k.endswith("_count") and k != "term_time_out_780_count":
                    reasons[k[len("term_"):-len("_count")]] = reasons.get(k[len("term_"):-len("_count")], 0.0) + float(v)
        return {
            "safety_termination_count": sums["safety_termination_count"],
            "timeout_count": sums["timeout_count"],
            "completed_episodes": sums["completed_episodes"],
            "termination_reason_counts": reasons,
        }


class TelemetryRecorder:
    """Write iteration telemetry to CSV + TensorBoard, including per-dim normalizer views."""

    def __init__(
        self,
        log_dir: str | Path,
        *,
        tb_writer: Any | None = None,
        tb_prefix: str = "Telemetry",
        value_loss_ema_alpha: float = 0.1,
        value_loss_rolling_window: int = 20,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / "metrics_telemetry_iteration.csv"
        self.normalizer_long_path = self.log_dir / "normalizer_dims.csv"
        self.tb_writer = tb_writer
        self.tb_prefix = tb_prefix
        self.value_loss_ema_alpha = float(value_loss_ema_alpha)
        self.value_loss_rolling_window = int(value_loss_rolling_window)
        self._value_loss_ema: float | None = None
        self._value_loss_history: list[float] = []
        self._fields: list[str] | None = None
        self._norm_long_fields: list[str] | None = None
        self.rows: list[dict[str, Any]] = []

    def _append_csv(self, path: Path, row: dict[str, Any], cache_attr: str):
        fields = getattr(self, cache_attr)
        if fields is None:
            fields = list(row.keys())
            setattr(self, cache_attr, fields)
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerow(row)
        else:
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writerow(row)

    @staticmethod
    def _flat_scalars(telemetry: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in telemetry.items():
            if k == "normalizers" or isinstance(v, (dict, list, tuple, set)):
                continue
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                out[str(k)] = float(v)
            elif v is None:
                continue
        return out

    def record(
        self,
        iteration: int,
        telemetry: dict[str, Any],
        *,
        termination: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {"iteration": int(iteration)}
        scalars = self._flat_scalars(telemetry)
        row.update(scalars)
        # value loss EMA / rolling median / aliases
        if "value_loss_mean" in scalars:
            vl = scalars["value_loss_mean"]
            if self._value_loss_ema is None:
                self._value_loss_ema = vl
            else:
                a = self.value_loss_ema_alpha
                self._value_loss_ema = a * vl + (1.0 - a) * self._value_loss_ema
            self._value_loss_history.append(vl)
            row["value_loss_ema"] = float(self._value_loss_ema)
            recent = self._value_loss_history[-self.value_loss_rolling_window:]
            row[f"value_loss_rolling{self.value_loss_rolling_window}_median"] = float(np.median(recent))
        if "entropy_mean" in scalars:
            row.setdefault("policy_entropy_mean", scalars["entropy_mean"])
        # termination fields
        if termination is not None:
            for k, v in termination.items():
                if str(k) == "iteration":
                    continue
                if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                    row[str(k)] = float(v)
                elif isinstance(v, str):
                    row[str(k)] = v
        if extra:
            for k, v in extra.items():
                if str(k) == "iteration":
                    continue
                if isinstance(v, (int, float, np.integer, np.floating, str)) and not isinstance(v, bool):
                    row[str(k)] = v
        row["iteration"] = int(iteration)
        # normalizer summaries + per-dim columns
        norms = telemetry.get("normalizers") or {}
        for model_name in ("actor", "critic"):
            n = norms.get(model_name)
            if not n:
                continue
            for key, col in (
                ("present", f"{model_name}_obs_normalizer_present"),
                ("count", f"{model_name}_obs_normalizer_count"),
                ("mean_l2", f"{model_name}_obs_normalizer_mean_l2"),
                ("std_mean", f"{model_name}_obs_normalizer_std_mean"),
                ("min_std", f"{model_name}_obs_normalizer_min_std"),
                ("min_std_excluding_unvisited_phase", f"{model_name}_obs_normalizer_min_std_excl_unvisited_phase"),
                ("min_std_nonphase", f"{model_name}_obs_normalizer_min_std_nonphase"),
                ("zero_std_dim_count", f"{model_name}_obs_normalizer_zero_std_dim_count"),
                ("zero_std_nonphase_dim_count", f"{model_name}_obs_normalizer_zero_std_nonphase_dim_count"),
                ("unvisited_phase_dim_count", f"{model_name}_obs_normalizer_unvisited_phase_dim_count"),
                ("numeric_anomaly", f"{model_name}_obs_normalizer_numeric_anomaly"),
            ):
                v = n.get(key)
                if isinstance(v, bool):
                    row[col] = float(v)
                elif v is not None:
                    row[col] = v
            for d in n.get("dims", []):
                safe_name = str(d["name"]).replace("/", "_")
                row[f"{model_name}_norm_mean__{safe_name}"] = d["mean"]
                row[f"{model_name}_norm_std__{safe_name}"] = d["std"]
                long_row = {
                    "iteration": int(iteration),
                    "model": model_name,
                    "index": d["index"],
                    "obs_name": d["name"],
                    "mean": d["mean"],
                    "std": d["std"],
                    "is_phase": int(bool(d["is_phase"])),
                    "phase_name": d.get("phase_name") or "",
                    "phase_unvisited": int(bool(d["phase_unvisited"])),
                    "zero_std": int(bool(d["zero_std"])),
                    "finite": int(bool(d["finite"])),
                }
                self._append_csv(self.normalizer_long_path, long_row, "_norm_long_fields")
        self.rows.append(row)
        self._append_csv(self.csv_path, row, "_fields")
        self._log_tb(row, int(iteration))
        return row

    def _log_tb(self, row: dict[str, Any], iteration: int):
        if self.tb_writer is None:
            return
        for k, v in row.items():
            if k == "iteration":
                continue
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                self.tb_writer.add_scalar(f"{self.tb_prefix}/{k}", float(v), iteration)
        # Also explicit normalizer phase-dim curves for active/visited phase dims
        for model_name in ("actor", "critic"):
            prefix = f"{model_name}_norm_std__phase_"
            for k, v in row.items():
                if k.startswith(prefix) and isinstance(v, (int, float)) and math.isfinite(float(v)):
                    phase = k[len(prefix):]
                    self.tb_writer.add_scalar(f"{self.tb_prefix}/normalizer_std/{model_name}/phase_{phase}", float(v), iteration)
        if hasattr(self.tb_writer, "flush"):
            self.tb_writer.flush()

    def close(self):
        if self.tb_writer is not None and hasattr(self.tb_writer, "close"):
            self.tb_writer.close()


__all__ = [
    "PHASE_NAMES", "JOINT_NAMES", "actor_obs_names", "critic_obs_names",
    "normalizer_stats_for_model", "TelemetryPPO", "TerminationTelemetry", "TelemetryRecorder",
]
