#!/usr/bin/env python3
"""Stage 1.2 per-minibatch PPO diagnostic instrumentation.

DiagnosticTelemetryPPO is an opt-in subclass of the frozen Gate4.1
TelemetryPPO. Its update() copies the rsl_rl 5.0.1 / TelemetryPPO update math
for the audited non-recurrent, no-RND, no-symmetry, single-device path and adds
READ-ONLY diagnostic captures only when enabled. The order of every arithmetic
operation, clip, backward, adaptive LR adjustment and optimizer step is
identical to TelemetryPPO.update(). Disabled diagnostics are a no-op.

Fields recorded per minibatch (CSV row; missing optional inputs are written as
literal "UNAVAILABLE" plus an `unavailable_reasons` JSON explanation):
  iteration, epoch, minibatch_index, minibatch_phase_composition,
  value_prediction_mean/std/min/max, return_target_mean/std/min/max,
  advantage_mean/std/min/max, value_loss,
  critic_pre_clip_grad_norm, critic_post_clip_grad_norm,
  actor_pre_clip_grad_norm, approximate_KL, learning_rate, policy_std
plus raw extra columns (old_value_prediction_*, actor_post_clip_grad_norm,
learning_rate_before_update, adaptive_lr_action, adaptive_lr_bounds_hit,
policy_std_min/max, approx_KL_min/max, surrogate_loss, entropy_mean).

No MuJoCo/Gate4.2 env training code is imported here. No training is launched by
this module.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
GATE41 = HERE.parent / "golden_rooster_stage2_rl_gate4_1"
if str(GATE41) not in sys.path:
    sys.path.insert(0, str(GATE41))
import ppo_telemetry as PT  # noqa: E402
from rsl_rl.storage import RolloutStorage  # noqa: E402

UNAVAILABLE = "UNAVAILABLE"
PHASE_NAMES_STAGE1_2 = (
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

MINIBATCH_REQUIRED_FIELDS = (
    "iteration",
    "epoch",
    "minibatch_index",
    "minibatch_phase_composition",
    "value_prediction_mean",
    "value_prediction_std",
    "value_prediction_min",
    "value_prediction_max",
    "return_target_mean",
    "return_target_std",
    "return_target_min",
    "return_target_max",
    "advantage_mean",
    "advantage_std",
    "advantage_min",
    "advantage_max",
    "value_loss",
    "critic_pre_clip_grad_norm",
    "critic_post_clip_grad_norm",
    "actor_pre_clip_grad_norm",
    "approximate_KL",
    "learning_rate",
    "policy_std",
)
MINIBATCH_EXTRA_FIELDS = (
    "actor_post_clip_grad_norm",
    "old_value_prediction_mean",
    "old_value_prediction_std",
    "old_value_prediction_min",
    "old_value_prediction_max",
    "learning_rate_before_update",
    "adaptive_lr_action",
    "adaptive_lr_bounds_hit",
    "policy_std_min",
    "policy_std_max",
    "approx_KL_min",
    "approx_KL_max",
    "surrogate_loss",
    "entropy_mean",
)
MINIBATCH_ALL_FIELDS = MINIBATCH_REQUIRED_FIELDS + MINIBATCH_EXTRA_FIELDS + ("unavailable_reasons",)


class DiagnosticExportError(RuntimeError):
    """Raised on diagnostic export failures; never swallowed."""


def _finite_float(v: Any) -> float | None:
    try:
        f = float(v)
    except Exception:
        return None
    if not math.isfinite(f):
        return None
    return f


def _tensor_stats(t: Any) -> dict[str, float] | None:
    """Read-only mean/std(population)/min/max copy of a tensor or array."""
    try:
        if t is None:
            return None
        if hasattr(t, "detach"):
            a = t.detach().float().cpu().reshape(-1).numpy().astype(np.float64, copy=True)
        else:
            a = np.asarray(t, dtype=np.float64).reshape(-1).copy()
    except Exception:
        return None
    if a.size == 0:
        return None
    if not np.isfinite(a).all():
        return None
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=0)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def _nested_to_csv_value(v: Any) -> Any:
    if isinstance(v, Mapping):
        return json.dumps({str(k): v[k] for k in sorted(v, key=str)}, sort_keys=True)
    if isinstance(v, (list, tuple)):
        return json.dumps(list(v))
    return v


def normalize_minibatch_row(
    raw: Mapping[str, Any],
    *,
    reasons: Mapping[str, str] | None = None,
    required_fields: Sequence[str] = MINIBATCH_REQUIRED_FIELDS,
    extra_fields: Sequence[str] = MINIBATCH_EXTRA_FIELDS,
) -> dict[str, Any]:
    """Return a row containing every field; missing fields become UNAVAILABLE."""
    reasons = dict(reasons or {})
    row: dict[str, Any] = {}
    unavailable: dict[str, str] = {}
    for field in tuple(required_fields) + tuple(extra_fields):
        if field in raw and raw[field] is not None and raw[field] != UNAVAILABLE:
            row[field] = _nested_to_csv_value(raw[field])
        else:
            row[field] = UNAVAILABLE
            unavailable[field] = str(reasons.get(field, "not_provided_to_recorder"))
    # Preserve any extra raw columns not in the canonical list.
    for k, v in raw.items():
        if k not in row and k != "unavailable_reasons":
            row[k] = _nested_to_csv_value(v)
    row["unavailable_reasons"] = json.dumps(unavailable, sort_keys=True)
    return row


def iter_minibatch_with_indices(
    storage: RolloutStorage,
    num_mini_batches: int,
    num_epochs: int,
    device: str | torch.device,
):
    """Exact copy of rsl_rl 5.0.1 RolloutStorage.mini_batch_generator plus indices.

    Uses exactly one torch.randperm call with the same arguments/order as the
    stock generator; yields (epoch, minibatch_index, batch, batch_idx). The
    batch objects and indexing are identical to the stock generator.
    """
    if storage.training_type != "rl":
        raise ValueError("This function is only available for reinforcement learning training.")
    batch_size = storage.num_envs * storage.num_transitions_per_env
    mini_batch_size = batch_size // num_mini_batches
    indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=device)
    observations = storage.observations.flatten(0, 1)
    actions = storage.actions.flatten(0, 1)
    values = storage.values.flatten(0, 1)
    returns = storage.returns.flatten(0, 1)
    old_actions_log_prob = storage.actions_log_prob.flatten(0, 1)
    advantages = storage.advantages.flatten(0, 1)
    old_distribution_params = tuple(p.flatten(0, 1) for p in storage.distribution_params)
    for epoch in range(num_epochs):
        for i in range(num_mini_batches):
            start = i * mini_batch_size
            stop = (i + 1) * mini_batch_size
            batch_idx = indices[start:stop]
            yield epoch, i, RolloutStorage.Batch(
                observations=observations[batch_idx],
                actions=actions[batch_idx],
                values=values[batch_idx],
                advantages=advantages[batch_idx],
                returns=returns[batch_idx],
                old_actions_log_prob=old_actions_log_prob[batch_idx],
                old_distribution_params=tuple(p[batch_idx] for p in old_distribution_params),
            ), batch_idx


class MinibatchDiagnosticRecorder:
    """In-memory then atomic CSV exporter for raw per-minibatch rows."""

    def __init__(self, output_dir: Path | str, *, enabled: bool = False):
        self.output_dir = Path(output_dir)
        self.enabled = bool(enabled)
        self.rows: list[dict[str, Any]] = []
        self.iteration: int | None = None
        self.last_dump: dict[str, Any] | None = None

    def begin_iteration(self, iteration: int) -> None:
        if not self.enabled:
            return
        self.rows = []
        self.iteration = int(iteration)

    def record(self, raw: Mapping[str, Any], *, reasons: Mapping[str, str] | None = None) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        row = normalize_minibatch_row(raw, reasons=reasons)
        self.rows.append(row)
        return row

    def write_iteration(self, output_dir: Path | str | None = None, *,
                        iteration: int | None = None) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        it = int(iteration if iteration is not None else (self.iteration if self.iteration is not None else -1))
        if it < 0:
            raise DiagnosticExportError("iteration must be set before writing minibatch CSV")
        if not self.rows:
            raise DiagnosticExportError("no minibatch rows to write")
        out_dir = Path(output_dir) if output_dir is not None else self.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f"ppo_minibatch_iter{it:04d}.csv"
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing minibatch CSV: {target}")
        tmp = None
        try:
            fd, tmp = tempfile.mkstemp(prefix=f".tmp_minibatch_{it:04d}_", suffix=".csv", dir=str(out_dir))
            with os.fdopen(fd, "w", newline="") as f:
                fields = list(MINIBATCH_ALL_FIELDS)
                for r in self.rows:
                    for k in r:
                        if k not in fields:
                            fields.append(k)
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(self.rows)
            if target.exists():
                raise FileExistsError(f"refusing to overwrite existing minibatch CSV: {target}")
            os.replace(tmp, target)
            tmp = None
            meta_target = out_dir / f"ppo_minibatch_iter{it:04d}.json"
            meta = {
                "format": "stage1_2_ppo_minibatch_diagnostics_v1",
                "iteration": it,
                "row_count": len(self.rows),
                "fields": list(MINIBATCH_ALL_FIELDS),
                "required_fields": list(MINIBATCH_REQUIRED_FIELDS),
                "created_at": datetime.now().isoformat(),
                "notes": (
                    "Rows are raw per-minibatch/per-epoch records, one row per PPO minibatch. "
                    "std is population std (ddof=0). value_prediction stats use recomputed critic values "
                    "before optimizer.step; old_value_prediction stats use batch.values. advantage uses "
                    "batch.advantages exactly as used by PPO (after any per-minibatch normalization). "
                    "approximate_KL is minibatch mean Gaussian KL used by adaptive LR. learning_rate is "
                    "the value applied to this minibatch optimizer step after adaptive LR adjustment. "
                    "policy_std is actor output std mean at the forward pass before the step. Missing fields "
                    "are literal UNAVAILABLE with reasons in unavailable_reasons."
                ),
            }
            if meta_target.exists():
                raise FileExistsError(f"refusing to overwrite existing minibatch metadata: {meta_target}")
            with open(meta_target, "w") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
            self.last_dump = {
                "csv_path": str(target),
                "json_path": str(meta_target),
                "iteration": it,
                "row_count": len(self.rows),
            }
            return dict(self.last_dump)
        except Exception as exc:
            if tmp and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass
            if isinstance(exc, (FileExistsError, DiagnosticExportError)):
                raise
            raise DiagnosticExportError(f"failed to export minibatch diagnostics: {exc!r}") from exc


class DiagnosticTelemetryPPO(PT.TelemetryPPO):
    """TelemetryPPO with exact math and opt-in per-minibatch read-only diagnostics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ppo_update_calls = 0
        self.optimizer_step_calls = 0
        self.diagnostic_enabled = False
        self.diagnostic_iteration: int | None = None
        self.minibatch_recorder: MinibatchDiagnosticRecorder | None = None
        self.rollout_recorder = None
        self._phase_id_grid: np.ndarray | None = None
        self.last_minibatch_rows: list[dict[str, Any]] = []
        self.adaptive_lr_history: list[dict[str, Any]] = []
        self.adaptive_lr_history_tracking = False
        self.last_adaptive_lr_history: list[dict[str, Any]] = []
        self.diagnostic_unavailable_reasons: dict[str, str] = {}

    def configure_diagnostics(
        self,
        *,
        iteration: int,
        enabled: bool = True,
        rollout_recorder=None,
        minibatch_recorder: MinibatchDiagnosticRecorder | None = None,
        phase_id_grid: Any | None = None,
    ) -> None:
        """Configure/disable diagnostic capture; does not touch model/storage."""
        self.diagnostic_enabled = bool(enabled)
        self.diagnostic_iteration = int(iteration)
        self.rollout_recorder = rollout_recorder
        self.minibatch_recorder = minibatch_recorder
        self.adaptive_lr_history_tracking = bool(enabled)
        self.last_minibatch_rows = []
        self.diagnostic_unavailable_reasons = {}
        grid = None
        if phase_id_grid is not None:
            grid = np.array(phase_id_grid, copy=True)
        elif rollout_recorder is not None and getattr(rollout_recorder, "enabled", False):
            getter = getattr(rollout_recorder, "get_phase_id_grid", None)
            if callable(getter):
                grid = getter()
        if grid is not None:
            grid = np.asarray(grid, dtype=np.int64)
            expected = (int(self.storage.num_transitions_per_env), int(self.storage.num_envs))
            if tuple(grid.shape) != expected:
                self.diagnostic_unavailable_reasons["minibatch_phase_composition"] = (
                    f"phase_grid_shape_mismatch:{tuple(grid.shape)}!=expected:{expected}"
                )
                grid = None
            else:
                self._phase_id_grid = grid
        else:
            self._phase_id_grid = None
            if enabled:
                self.diagnostic_unavailable_reasons["minibatch_phase_composition"] = (
                    "phase_map_not_available_no_rollout_phase_diagnostics"
                )

    def _phase_composition_for_indices(self, batch_idx: torch.Tensor) -> tuple[dict[str, int] | None, str | None]:
        if self._phase_id_grid is None:
            return None, self.diagnostic_unavailable_reasons.get(
                "minibatch_phase_composition", "phase_map_not_available"
            )
        idx = batch_idx.detach().cpu().numpy().astype(np.int64).reshape(-1)
        flat = self._phase_id_grid.reshape(-1)
        if idx.size == 0:
            return None, "empty_batch"
        if idx.min() < 0 or idx.max() >= flat.size:
            return None, "batch_index_out_of_range_for_phase_grid"
        vals = flat[idx]
        if vals.min() < 0 or vals.max() >= len(PHASE_NAMES_STAGE1_2):
            return None, "phase_id_out_of_range"
        counts = np.bincount(vals, minlength=len(PHASE_NAMES_STAGE1_2))
        return {name: int(counts[i]) for i, name in enumerate(PHASE_NAMES_STAGE1_2)}, None

    def update(self) -> dict[str, float]:
        if self.rnd is not None or self.symmetry is not None:
            raise NotImplementedError("DiagnosticTelemetryPPO math-invariance is implemented/audited for rnd=None, symmetry=None")
        if self.is_multi_gpu:
            raise NotImplementedError("DiagnosticTelemetryPPO supports single-device PPO only")

        self.ppo_update_calls += 1
        diag_enabled = bool(self.diagnostic_enabled)
        if diag_enabled:
            self.last_minibatch_rows = []
            reasons: dict[str, str] = dict(self.diagnostic_unavailable_reasons)

        st = self.storage
        explained_var = PT._explained_variance(st.returns, st.values)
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

        # Exact same minibatch ordering/RNG as stock mini_batch_generator, but
        # retain batch_idx so minibatch phase composition can be mapped read-only.
        generator = iter_minibatch_with_indices(
            self.storage, self.num_mini_batches, self.num_learning_epochs, device=self.storage.device
        )

        for epoch, minibatch_index, batch, batch_idx in generator:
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

            # Optional read-only captures after forward (no mutation/no RNG).
            mb_stats: dict[str, Any] = {}
            mb_reasons: dict[str, str] = {}
            if diag_enabled:
                vp = _tensor_stats(values)
                if vp is None:
                    mb_reasons["value_prediction_mean"] = "critic_values_unavailable_or_nonfinite"
                else:
                    for k, v in vp.items():
                        mb_stats[f"value_prediction_{k}"] = v
                old_vp = _tensor_stats(batch.values)
                if old_vp is None:
                    for k in ("mean", "std", "min", "max"):
                        mb_reasons[f"old_value_prediction_{k}"] = "batch_values_unavailable_or_nonfinite"
                else:
                    for k, v in old_vp.items():
                        mb_stats[f"old_value_prediction_{k}"] = v
                rt = _tensor_stats(batch.returns)
                if rt is None:
                    for k in ("mean", "std", "min", "max"):
                        mb_reasons[f"return_target_{k}"] = "batch_returns_unavailable_or_nonfinite"
                else:
                    for k, v in rt.items():
                        mb_stats[f"return_target_{k}"] = v
                adv = _tensor_stats(batch.advantages)
                if adv is None:
                    for k in ("mean", "std", "min", "max"):
                        mb_reasons[f"advantage_{k}"] = "batch_advantages_unavailable_or_nonfinite"
                else:
                    for k, v in adv.items():
                        mb_stats[f"advantage_{k}"] = v
                std_tensor = getattr(self.actor, "output_std", None)
                std_stats = _tensor_stats(std_tensor) if std_tensor is not None else None
                if std_stats is None:
                    mb_reasons["policy_std"] = "actor_output_std_unavailable_or_nonfinite"
                    mb_reasons["policy_std_min"] = "actor_output_std_unavailable_or_nonfinite"
                    mb_reasons["policy_std_max"] = "actor_output_std_unavailable_or_nonfinite"
                else:
                    mb_stats["policy_std"] = std_stats["mean"]
                    mb_stats["policy_std_min"] = std_stats["min"]
                    mb_stats["policy_std_max"] = std_stats["max"]

            lr_before = float(self.learning_rate)
            adaptive_kl = self.desired_kl is not None and self.schedule == "adaptive"
            approx_kl_val = None
            if adaptive_kl:
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_flat = kl.detach().float().reshape(-1)
                    kl_means.append(float(kl_flat.mean().item()))
                    kl_maxes.append(float(kl_flat.max().item()))
                    kl_mins.append(float(kl_flat.min().item()))
                    kl_mean = torch.mean(kl)
                    if diag_enabled:
                        approx_kl_val = float(kl_flat.mean().item())
                        if kl_flat.numel() > 0:
                            mb_stats["approx_KL_min"] = float(kl_flat.min().item())
                            mb_stats["approx_KL_max"] = float(kl_flat.max().item())
                        else:
                            mb_reasons["approx_KL_min"] = "kl_tensor_empty"
                            mb_reasons["approx_KL_max"] = "kl_tensor_empty"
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
                    if diag_enabled:
                        approx_kl_val = float(kl_flat.mean().item()) if kl_flat.numel() > 0 else None
                        if kl_flat.numel() > 0:
                            mb_stats["approx_KL_min"] = float(kl_flat.min().item())
                            mb_stats["approx_KL_max"] = float(kl_flat.max().item())
                        else:
                            mb_reasons["approx_KL_min"] = "kl_tensor_empty"
                            mb_reasons["approx_KL_max"] = "kl_tensor_empty"
            lr_after = float(self.learning_rate)
            if diag_enabled:
                if adaptive_kl:
                    if lr_after < lr_before:
                        action = "decrease"
                    elif lr_after > lr_before:
                        action = "increase"
                    else:
                        action = "unchanged"
                    bounds_hit = bool(
                        (lr_before <= 1e-5 and action == "decrease")
                        or (lr_before >= 1e-2 and action == "increase")
                    )
                else:
                    action = "not_adaptive"
                    bounds_hit = False
                mb_stats["approximate_KL"] = approx_kl_val if approx_kl_val is not None else UNAVAILABLE
                if approx_kl_val is None:
                    mb_reasons["approximate_KL"] = "kl_tensor_unavailable_or_empty"
                mb_stats["learning_rate"] = lr_after
                mb_stats["learning_rate_before_update"] = lr_before
                mb_stats["adaptive_lr_action"] = action
                mb_stats["adaptive_lr_bounds_hit"] = bounds_hit
                if adaptive_kl and approx_kl_val is not None:
                    self.adaptive_lr_history.append({
                        "iteration": int(self.diagnostic_iteration) if self.diagnostic_iteration is not None else -1,
                        "update_index": int(len(self.adaptive_lr_history)),
                        "epoch": int(epoch),
                        "minibatch_index": int(minibatch_index),
                        "kl_mean": float(approx_kl_val),
                        "lr_before": lr_before,
                        "lr_after": lr_after,
                        "action": action,
                        "bounds_hit": bounds_hit,
                    })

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

            actor_pre_val = PT._grad_global_norm(self.actor)
            critic_pre_val = PT._grad_global_norm(self.critic)
            actor_pre.append(actor_pre_val)
            critic_pre.append(critic_pre_val)

            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)

            actor_post_val = PT._grad_global_norm(self.actor)
            critic_post_val = PT._grad_global_norm(self.critic)
            actor_post.append(actor_post_val)
            critic_post.append(critic_post_val)

            self.optimizer.step()

            vloss_val = float(value_loss.item())
            surrogate_val = float(surrogate_loss.item())
            entropy_val = float(entropy.mean().item())
            value_losses_recorded.append(vloss_val)
            mean_value_loss += vloss_val
            mean_surrogate_loss += surrogate_val
            mean_entropy += entropy_val

            if diag_enabled:
                comp, comp_reason = self._phase_composition_for_indices(batch_idx)
                if comp is None:
                    mb_reasons["minibatch_phase_composition"] = comp_reason or "phase_map_not_available"
                mb_stats["minibatch_phase_composition"] = comp if comp is not None else UNAVAILABLE
                row_raw = {
                    "iteration": int(self.diagnostic_iteration) if self.diagnostic_iteration is not None else UNAVAILABLE,
                    "epoch": int(epoch),
                    "minibatch_index": int(minibatch_index),
                    "value_loss": vloss_val,
                    "critic_pre_clip_grad_norm": float(critic_pre_val),
                    "critic_post_clip_grad_norm": float(critic_post_val),
                    "actor_pre_clip_grad_norm": float(actor_pre_val),
                    "actor_post_clip_grad_norm": float(actor_post_val),
                    "surrogate_loss": surrogate_val,
                    "entropy_mean": entropy_val,
                    **mb_stats,
                }
                if self.minibatch_recorder is not None and self.minibatch_recorder.enabled:
                    row = self.minibatch_recorder.record(row_raw, reasons=mb_reasons)
                else:
                    row = normalize_minibatch_row(row_raw, reasons=mb_reasons)
                if row is not None:
                    self.last_minibatch_rows.append(row)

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

        actor_norm = PT.normalizer_stats_for_model(
            self.actor, PT.actor_obs_names(), phase_names=PT.PHASE_NAMES, visited_phases=self.visited_phases
        )
        critic_norm = PT.normalizer_stats_for_model(
            self.critic, PT.critic_obs_names(), phase_names=PT.PHASE_NAMES, visited_phases=self.visited_phases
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
        if diag_enabled:
            self.last_adaptive_lr_history = list(self.adaptive_lr_history)
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        return loss_dict


__all__ = [
    "UNAVAILABLE", "PHASE_NAMES_STAGE1_2", "MINIBATCH_REQUIRED_FIELDS", "MINIBATCH_EXTRA_FIELDS",
    "MINIBATCH_ALL_FIELDS", "DiagnosticExportError", "normalize_minibatch_row",
    "iter_minibatch_with_indices", "MinibatchDiagnosticRecorder", "DiagnosticTelemetryPPO",
]
