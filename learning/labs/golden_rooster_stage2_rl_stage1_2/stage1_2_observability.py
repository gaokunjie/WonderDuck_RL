#!/usr/bin/env python3
"""Stage 1.2 rollout sample diagnostic recorder (independent, opt-in, read-only).

This module records per-environment-step rollout samples WITHOUT changing any
rollout / GAE / PPO numeric path. It only reads tensors/arrays, detaches and
copies them to CPU NumPy buffers, and writes an iteration dump after GAE.

Field timing (explicit):
  PRE-GAE (captured during/after env.step, before compute_returns):
    env_id, rollout_step, global_step, phase_id, phase_name,
    raw_reward_components (reward_<component> columns), reward_total,
    value_prediction (V(s_t) stored in rollout storage/transition before GAE),
    done, timeout, safety_termination, episode_step.
    Also reward_for_gae (storage.rewards after stock PPO.process_env_step
    timeout bootstrapping) is copied in finalize_after_gae, before GAE math.
  POST-GAE (captured after alg.compute_returns, by copying storage.returns and
  storage.advantages; the diagnostic never writes back to storage):
    return_target, advantage (normalized if normalize_advantage_per_mini_batch
    is false, exactly what PPO uses), advantage_unnormalized (= return_target -
    value_prediction, a read-only derived diagnostic for raw GAE advantage).

Required sample fields from the task specification are present in the NPZ
(or marked UNAVAILABLE if a caller explicitly supplies a missing marker).
No MuJoCo/rsl_rl training code is imported or executed here.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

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
PHASE_ID_STAGE1_2 = {name: i for i, name in enumerate(PHASE_NAMES_STAGE1_2)}
REWARD_COMPONENTS_STAGE1_2 = (
    "load",
    "peak_single",
    "peak_roll10",
    "support_com",
    "posture",
    "angvel",
    "soft_margin",
    "slip",
    "torque_sat",
    "residual_smooth",
    "return",
)


def _to_numpy_copy(x: Any) -> np.ndarray:
    """Return a detached NumPy copy without mutating the input tensor/array."""
    if hasattr(x, "detach"):
        t = x.detach()
        if hasattr(t, "cpu"):
            t = t.cpu()
        return np.array(t.numpy(), copy=True)
    return np.array(x, copy=True)


def _as_vector(x: Any, n: int, name: str) -> np.ndarray:
    arr = _to_numpy_copy(x).reshape(-1)
    if arr.shape != (n,):
        raise ValueError(f"{name} shape {arr.shape} != ({n},)")
    return arr


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class DiagnosticExportError(RuntimeError):
    """Raised when diagnostic data cannot be finalized/exported; never swallowed."""


class RolloutDiagnosticRecorder:
    """Opt-in per-rollout-sample recorder with pre-GAE and post-GAE fields.

    Args:
        output_dir: directory for NPZ/JSON dumps (only created if enabled).
        enabled: independent switch. When False every method is a no-op: no
            tensor copies, no file I/O, no RNG use, no exceptions.
        reward_components: ordered reward component names. Missing component
            names in a step are stored as UNAVAILABLE marker in metadata and
            as NaN?  No: missing scalar fields are rejected in record_step
            unless allow_missing=True, in which case they are recorded as
            UNAVAILABLE in metadata and NaN in the NPZ with explicit
            unavailable_fields mapping (raw numeric arrays cannot hold str).
    """

    def __init__(
        self,
        output_dir: Path | str,
        *,
        enabled: bool = False,
        reward_components: Sequence[str] = REWARD_COMPONENTS_STAGE1_2,
        phase_names: Sequence[str] = PHASE_NAMES_STAGE1_2,
        allow_missing: bool = False,
    ) -> None:
        self.enabled = bool(enabled)
        self.output_dir = Path(output_dir)
        self.reward_components = tuple(str(x) for x in reward_components)
        self.phase_names = tuple(str(x) for x in phase_names) if phase_names is not None else None
        self.allow_missing = bool(allow_missing)
        self._reset_state()

    # ------------------------------------------------------------------ state
    def _reset_state(self) -> None:
        self.iteration: int | None = None
        self.num_envs: int | None = None
        self.num_steps: int | None = None
        self._filled_steps: list[int] = []
        self._buffers: dict[str, np.ndarray] = {}
        self._unavailable_fields: dict[str, str] = {}
        self._post_gae_finalized = False
        self._post_gae_fields: list[str] = []
        self.metadata: dict[str, Any] = {}
        self.last_dump: dict[str, Any] | None = None

    def clear(self) -> None:
        if not self.enabled:
            return
        self._reset_state()

    def begin_iteration(self, iteration: int, num_envs: int, num_steps: int) -> None:
        if not self.enabled:
            return
        if int(num_envs) <= 0 or int(num_steps) <= 0:
            raise ValueError("num_envs and num_steps must be positive")
        self._reset_state()
        self.iteration = int(iteration)
        self.num_envs = int(num_envs)
        self.num_steps = int(num_steps)
        shape = (self.num_steps, self.num_envs)
        f64 = np.full(shape, np.nan, dtype=np.float64)
        i64 = np.full(shape, -1, dtype=np.int64)
        self._buffers["env_id"] = i64.copy()
        self._buffers["rollout_step"] = i64.copy()
        self._buffers["global_step"] = i64.copy()
        self._buffers["phase_id"] = i64.copy()
        self._buffers["phase_name"] = np.full(shape, "", dtype="<U16")
        self._buffers["reward_total"] = f64.copy()
        for comp in self.reward_components:
            self._buffers[f"reward_{comp}"] = f64.copy()
        self._buffers["value_prediction"] = f64.copy()
        self._buffers["done"] = i64.copy()
        self._buffers["timeout"] = i64.copy()
        self._buffers["safety_termination"] = i64.copy()
        self._buffers["episode_step"] = i64.copy()
        assert len(self._filled_steps) == 0

    # -------------------------------------------------------------- recording
    def record_step(
        self,
        step_index: int,
        *,
        env_ids: Any,
        phase_ids: Any,
        phase_names: Any | None,
        reward_total: Any,
        reward_components: Mapping[str, Any],
        value_prediction: Any,
        done: Any,
        timeout: Any,
        safety_termination: Any,
        episode_step: Any,
        global_step: Any | None = None,
    ) -> None:
        """Record one pre-GAE rollout step. Inputs are copied, never mutated."""
        if not self.enabled:
            return
        if self.iteration is None or self.num_envs is None or self.num_steps is None:
            raise DiagnosticExportError("begin_iteration() must be called before record_step()")
        step = int(step_index)
        n = self.num_envs
        if step < 0 or step >= self.num_steps:
            raise IndexError(f"step_index {step} outside [0, {self.num_steps})")
        if step in self._filled_steps:
            raise DiagnosticExportError(f"step_index {step} recorded twice")
        env_arr = _as_vector(env_ids, n, "env_id").astype(np.int64)
        if not np.array_equal(env_arr, np.arange(n, dtype=np.int64)):
            if self.allow_missing:
                self._unavailable_fields["env_id"] = "non_canonical_env_ids"
                env_arr = np.arange(n, dtype=np.int64)
            else:
                raise DiagnosticExportError(f"env_id must be 0..{n-1}, got {env_arr}")
        p_ids = _as_vector(phase_ids, n, "phase_id").astype(np.int64)
        if phase_names is None:
            if self.phase_names is None:
                self._unavailable_fields["phase_name"] = "phase_names_not_supplied"
                p_names = np.array(["UNAVAILABLE"] * n, dtype="<U16")
            else:
                if p_ids.min() < 0 or p_ids.max() >= len(self.phase_names):
                    raise DiagnosticExportError("phase_id out of range for phase_names")
                p_names = np.array(
                    [self.phase_names[int(i)] for i in p_ids], dtype="<U16"
                )
        else:
            p_names = np.asarray(
                [str(x) for x in _as_vector(phase_names, n, "phase_name")], dtype="<U16"
            )
        total_arr = _as_vector(reward_total, n, "reward_total").astype(np.float64)
        val_arr = _as_vector(value_prediction, n, "value_prediction").astype(np.float64)
        done_arr = _as_vector(done, n, "done").astype(np.int64)
        timeout_arr = _as_vector(timeout, n, "timeout").astype(np.int64)
        safety_arr = _as_vector(safety_termination, n, "safety_termination").astype(np.int64)
        ep_step_arr = _as_vector(episode_step, n, "episode_step").astype(np.int64)
        gstep_arr = (
            _as_vector(global_step, n, "global_step").astype(np.int64)
            if global_step is not None
            else np.full(n, -1, dtype=np.int64)
        )
        if global_step is None:
            self._unavailable_fields["global_step"] = "not_supplied"

        comp_arrays: dict[str, np.ndarray] = {}
        for comp in self.reward_components:
            if comp not in reward_components or reward_components[comp] is None:
                if not self.allow_missing:
                    raise DiagnosticExportError(
                        f"missing raw reward component '{comp}' at step {step}"
                    )
                self._unavailable_fields[f"reward_{comp}"] = "missing_in_step_diag"
                comp_arrays[comp] = np.full(n, np.nan, dtype=np.float64)
            else:
                comp_arrays[comp] = _as_vector(
                    reward_components[comp], n, f"reward_{comp}"
                ).astype(np.float64)
        # Extra supplied components not in the canonical list are also kept.
        for comp, val in reward_components.items():
            if comp not in self.reward_components and val is not None:
                arr = _as_vector(val, n, f"reward_{comp}").astype(np.float64)
                key = f"reward_{comp}"
                if key not in self._buffers:
                    self._buffers[key] = np.full((self.num_steps, n), np.nan, dtype=np.float64)
                self._buffers[key][step, :] = arr

        self._buffers["env_id"][step, :] = env_arr
        self._buffers["rollout_step"][step, :] = step + 1
        self._buffers["global_step"][step, :] = gstep_arr
        self._buffers["phase_id"][step, :] = p_ids
        self._buffers["phase_name"][step, :] = p_names
        self._buffers["reward_total"][step, :] = total_arr
        for comp in self.reward_components:
            self._buffers[f"reward_{comp}"][step, :] = comp_arrays[comp]
        self._buffers["value_prediction"][step, :] = val_arr
        self._buffers["done"][step, :] = done_arr
        self._buffers["timeout"][step, :] = timeout_arr
        self._buffers["safety_termination"][step, :] = safety_arr
        self._buffers["episode_step"][step, :] = ep_step_arr
        self._filled_steps.append(step)

    def get_phase_id_grid(self) -> np.ndarray | None:
        """Return a COPY of the [num_steps, num_envs] phase_id grid if available."""
        if not self.enabled or self.iteration is None:
            return None
        if "phase_id" not in self._buffers:
            return None
        if len(self._filled_steps) != self.num_steps:
            return None
        return self._buffers["phase_id"].copy()

    def finalize_after_gae(
        self,
        *,
        returns: Any,
        advantages: Any,
        values_storage: Any | None = None,
        storage_rewards: Any | None = None,
    ) -> dict[str, Any] | None:
        """Copy post-GAE fields into diagnostic buffers; never mutates inputs."""
        if not self.enabled:
            return None
        if self.iteration is None or self.num_steps is None or self.num_envs is None:
            raise DiagnosticExportError("begin_iteration() must be called before finalize_after_gae()")
        if len(self._filled_steps) != self.num_steps or set(self._filled_steps) != set(range(self.num_steps)):
            missing = sorted(set(range(self.num_steps)) - set(self._filled_steps))
            raise DiagnosticExportError(f"incomplete rollout before GAE finalize; missing steps={missing}")
        shape = (self.num_steps, self.num_envs)
        ret = _to_numpy_copy(returns).reshape(shape).astype(np.float64, copy=True)
        adv = _to_numpy_copy(advantages).reshape(shape).astype(np.float64, copy=True)
        if values_storage is not None:
            vals = _to_numpy_copy(values_storage).reshape(shape).astype(np.float64, copy=True)
            if not np.array_equal(vals, self._buffers["value_prediction"], equal_nan=True):
                max_diff = float(np.nanmax(np.abs(vals - self._buffers["value_prediction"])))
                raise DiagnosticExportError(
                    f"recorded value_prediction does not match storage.values exactly (max_diff={max_diff})"
                )
        if storage_rewards is not None:
            rew = _to_numpy_copy(storage_rewards).reshape(shape).astype(np.float64, copy=True)
        else:
            rew = None
            self._unavailable_fields["reward_for_gae"] = "storage_rewards_not_supplied"
        self._buffers["advantage"] = adv
        self._buffers["return_target"] = ret
        self._buffers["advantage_unnormalized"] = ret - self._buffers["value_prediction"]
        if rew is not None:
            self._buffers["reward_for_gae"] = rew
        self._post_gae_fields = ["advantage", "return_target", "advantage_unnormalized"]
        if rew is not None:
            self._post_gae_fields.append("reward_for_gae")
        self._post_gae_finalized = True
        return {
            "iteration": self.iteration,
            "post_gae_fields": list(self._post_gae_fields),
            "unavailable_fields": dict(self._unavailable_fields),
        }

    # ------------------------------------------------------------------ export
    def _field_timing(self) -> dict[str, str]:
        timing = {
            "env_id": "pre_gae",
            "rollout_step": "pre_gae",
            "global_step": "pre_gae",
            "phase_id": "pre_gae",
            "phase_name": "pre_gae",
            "reward_total": "pre_gae_raw_env_reward_before_timeout_bootstrap",
            "value_prediction": "pre_gae_V(s_t)",
            "done": "pre_gae",
            "timeout": "pre_gae",
            "safety_termination": "pre_gae",
            "episode_step": "pre_gae",
            "raw_reward_components": "pre_gae_raw_env_reward_components_before_timeout_bootstrap",
        }
        for comp in self.reward_components:
            timing[f"reward_{comp}"] = "pre_gae_raw_env_reward_component"
        for key in self._buffers:
            if key.startswith("reward_") and key not in timing:
                timing[key] = "pre_gae_raw_env_reward_component"
        timing.update({
            "advantage": "post_gae_storage.advantages_exact_used_by_PPO",
            "return_target": "post_gae_storage.returns_exact_used_by_PPO",
            "advantage_unnormalized": "post_gae_derived_return_minus_value_prediction",
            "reward_for_gae": "pre_gae_storage.rewards_after_process_env_step_timeout_bootstrap",
        })
        return timing

    def write_iteration(self, output_dir: Path | str | None = None, *,
                        extra_meta: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        """Atomically write NPZ + JSON metadata for the current iteration.

        Any failure raises DiagnosticExportError (or underlying exception); it
        is never swallowed. Existing target files are never overwritten.
        """
        if not self.enabled:
            return None
        if self.iteration is None:
            raise DiagnosticExportError("no active iteration to export")
        if not self._post_gae_finalized:
            raise DiagnosticExportError("finalize_after_gae() must run before write_iteration()")
        out_dir = Path(output_dir) if output_dir is not None else self.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        if out_dir.exists() and not out_dir.is_dir():
            raise DiagnosticExportError(f"output_dir is not a directory: {out_dir}")
        stem = f"rollout_samples_iter{self.iteration:04d}"
        npz_path = out_dir / f"{stem}.npz"
        meta_path = out_dir / f"{stem}.json"
        if npz_path.exists() or meta_path.exists():
            raise FileExistsError(f"refusing to overwrite existing diagnostic dump: {npz_path} / {meta_path}")
        tmp_npz = None
        tmp_meta = None
        try:
            fd, tmp_npz = tempfile.mkstemp(prefix=f".tmp_{stem}_", suffix=".npz", dir=str(out_dir))
            os.close(fd)
            np.savez(tmp_npz, **self._buffers)
            if npz_path.exists():
                raise FileExistsError(f"refusing to overwrite existing diagnostic dump: {npz_path}")
            os.replace(tmp_npz, npz_path)
            tmp_npz = None
            npz_sha = _sha256_file(npz_path)
            meta = {
                "format": "stage1_2_rollout_diagnostics_v1",
                "iteration": int(self.iteration),
                "num_envs": int(self.num_envs),
                "num_steps": int(self.num_steps),
                "num_samples": int(self.num_envs * self.num_steps),
                "created_at": datetime.now().isoformat(),
                "enabled": True,
                "reward_components": list(self.reward_components),
                "raw_reward_components_mapping": {
                    comp: f"reward_{comp}" for comp in self.reward_components
                },
                "phase_names": list(self.phase_names) if self.phase_names else None,
                "npz_filename": npz_path.name,
                "npz_sha256": npz_sha,
                "arrays": {
                    k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                    for k, v in sorted(self._buffers.items())
                },
                "field_timing": self._field_timing(),
                "pre_gae_fields": [
                    k for k, t in self._field_timing().items() if t in (
                        "pre_gae", "pre_gae_raw_env_reward_before_timeout_bootstrap",
                        "pre_gae_raw_env_reward_component", "pre_gae_raw_env_reward_components_before_timeout_bootstrap",
                        "pre_gae_V(s_t)", "pre_gae_storage.rewards_after_process_env_step_timeout_bootstrap",
                    )
                ],
                "post_gae_fields": list(self._post_gae_fields),
                "unavailable_fields": dict(self._unavailable_fields),
                "notes": (
                    "reward_total/raw reward components are raw environment rewards from env.last_step_diag before "
                    "stock PPO.process_env_step timeout bootstrap; reward_for_gae is storage.rewards after that bootstrap. "
                    "value_prediction is V(s_t) from rollout storage before GAE. advantage/return_target are copied from "
                    "storage after PPO.compute_returns (advantages are globally normalized when "
                    "normalize_advantage_per_mini_batch=false); advantage_unnormalized=return_target-value_prediction. "
                    "Correlation does not imply causation."
                ),
            }
            if extra_meta:
                meta["extra"] = dict(extra_meta)
            fd2, tmp_meta = tempfile.mkstemp(prefix=f".tmp_{stem}_", suffix=".json", dir=str(out_dir))
            with os.fdopen(fd2, "w") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
            if meta_path.exists():
                raise FileExistsError(f"refusing to overwrite existing diagnostic metadata: {meta_path}")
            os.replace(tmp_meta, meta_path)
            tmp_meta = None
            self.last_dump = {
                "npz_path": str(npz_path),
                "npz_sha256": npz_sha,
                "meta_path": str(meta_path),
                "meta_sha256": _sha256_file(meta_path),
                "iteration": int(self.iteration),
            }
            return dict(self.last_dump)
        except Exception as exc:
            for p in (tmp_npz, tmp_meta):
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass
            if isinstance(exc, (FileExistsError, DiagnosticExportError)):
                raise
            raise DiagnosticExportError(f"failed to export rollout diagnostics: {exc!r}") from exc


def extract_env_diag_step_kwargs(diag: Mapping[str, Any], *,
                                 reward_components: Sequence[str] = REWARD_COMPONENTS_STAGE1_2) -> dict[str, Any]:
    """Build record_step keyword args from Gate4.2 env.last_step_diag (read-only).

    Returns NumPy copies; does not modify diag. Raises KeyError if a required
    field is missing rather than fabricating zeros.
    """
    safety = _to_numpy_copy(diag["terminated_safety"]).reshape(-1).astype(np.int64)
    timeout = _to_numpy_copy(diag["truncated_timeout"]).reshape(-1).astype(np.int64)
    done = (safety | timeout).astype(np.int64)
    comps = {}
    for comp in reward_components:
        key = f"reward_{comp}"
        if key not in diag:
            raise KeyError(f"env.last_step_diag missing {key}")
        comps[comp] = diag[key]
    return {
        "env_ids": diag["env_id"],
        "phase_ids": diag["phase_id"],
        "phase_names": diag.get("phase"),
        "reward_total": diag["reward_total"],
        "reward_components": comps,
        "done": done,
        "timeout": timeout,
        "safety_termination": safety,
        "episode_step": diag["step"],
        "global_step": diag.get("global_step"),
    }


def make_recorder_from_config(config: Mapping[str, Any], output_dir: Path | str) -> RolloutDiagnosticRecorder:
    """Construct rollout recorder from explicit config switches (default OFF)."""
    enabled = bool(config.get("diagnostic_rollout_enabled", False))
    return RolloutDiagnosticRecorder(output_dir, enabled=enabled)


__all__ = [
    "UNAVAILABLE", "PHASE_NAMES_STAGE1_2", "PHASE_ID_STAGE1_2", "REWARD_COMPONENTS_STAGE1_2",
    "DiagnosticExportError", "RolloutDiagnosticRecorder", "extract_env_diag_step_kwargs",
    "make_recorder_from_config",
]
