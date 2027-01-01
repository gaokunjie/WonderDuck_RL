#!/usr/bin/env python3
"""Stage 1.2 training-loop integration hook (library only; never launched here).

Exact call ordering for a future authorized trainer (no existing trainer was
modified by Stage 1.2):

  hook = Stage1_2TrainingHook(run_dir, config)
  for iteration:
      hook.begin_iteration(iteration, env.num_envs, num_steps)
      for step_idx in range(num_steps):
          actions = alg.act(obs)
          obs, rewards, dones, extras = env.step(actions)
          alg.process_env_step(obs, rewards, dones, extras)
          # value_prediction is V(s_t) stored before GAE; env.last_step_diag is
          # the pre-auto-reset diagnostic from this env.step call.
          value_prediction = alg.storage.values[step_idx]
          hook.record_rollout_step(
              step_idx, alg=alg, env_diag=env.last_step_diag,
              value_prediction=value_prediction,
          )
      alg.compute_returns(obs)                 # unchanged stock GAE
      hook.after_compute_returns(alg)          # copies post-GAE fields; configures minibatch capture
      loss_dict = alg.update()                 # DiagnosticTelemetryPPO.update, exact math
      hook.after_update(iteration, alg)        # writes enabled diagnostics; raises on export failure
      if hard_stop_reasons:
          hook.save_hardstop_checkpoint(iteration, alg, reasons=hard_stop_reasons, ...)
      elif checkpoint_due:
          hook.save_iteration_checkpoint(iteration, alg, ...)

The hook is independent of simulation/training code and does not import or
launch MuJoCo, Gate4.2 env, Stage1 trainer or any optimizer update. Error
propagation is explicit: export/save failures are never swallowed.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import stage1_2_checkpoint as CKPT  # noqa: E402
import stage1_2_minibatch as MB  # noqa: E402
import stage1_2_observability as OBS  # noqa: E402


class Stage1_2TrainingHook:
    def __init__(
        self,
        run_dir: Path | str,
        config: Mapping[str, Any] | None = None,
        *,
        rollout_enabled: bool | None = None,
        minibatch_enabled: bool | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        cfg = dict(config or {})
        self.config = cfg
        self.rollout_enabled = bool(
            cfg.get("diagnostic_rollout_enabled", False) if rollout_enabled is None else rollout_enabled
        )
        self.minibatch_enabled = bool(
            cfg.get("diagnostic_minibatch_enabled", False) if minibatch_enabled is None else minibatch_enabled
        )
        self.rollout_recorder = OBS.RolloutDiagnosticRecorder(
            self.run_dir / "diagnostics/rollout", enabled=self.rollout_enabled
        )
        self.minibatch_recorder = MB.MinibatchDiagnosticRecorder(
            self.run_dir / "diagnostics/minibatch", enabled=self.minibatch_enabled
        )
        self.iteration: int | None = None
        self._phase_grid: np.ndarray | None = None
        self._num_steps: int | None = None
        self._num_envs: int | None = None
        self._after_compute_returns_called = False
        self._after_update_called = False
        self.last_infos: dict[str, Any] = {}

    def begin_iteration(self, iteration: int, num_envs: int, num_steps: int) -> None:
        self.iteration = int(iteration)
        self._num_steps = int(num_steps)
        self._num_envs = int(num_envs)
        self._after_compute_returns_called = False
        self._after_update_called = False
        if self.rollout_enabled:
            self.rollout_recorder.begin_iteration(iteration, num_envs, num_steps)
        if self.minibatch_enabled:
            self.minibatch_recorder.begin_iteration(iteration)
            self._phase_grid = np.full((self._num_steps, self._num_envs), -1, dtype=np.int64)

    def record_rollout_step(
        self,
        step_index: int,
        *,
        alg: Any | None = None,
        env_diag: Mapping[str, Any],
        value_prediction: Any | None = None,
    ) -> None:
        if self.iteration is None:
            raise RuntimeError("begin_iteration() must be called first")
        if self.rollout_enabled:
            kwargs = OBS.extract_env_diag_step_kwargs(env_diag)
            if value_prediction is None:
                if alg is not None and hasattr(alg, "storage"):
                    vp = alg.storage.values[int(step_index)]
                else:
                    raise ValueError("value_prediction is required when alg is not supplied")
            else:
                vp = value_prediction
            self.rollout_recorder.record_step(int(step_index), value_prediction=vp, **kwargs)
        if self.minibatch_enabled and self._phase_grid is not None:
            pid = np.asarray(env_diag["phase_id"], dtype=np.int64).reshape(-1)
            if pid.shape != (self._num_envs,):
                raise ValueError(f"env_diag phase_id shape {pid.shape} != ({self._num_envs},)")
            self._phase_grid[int(step_index), :] = pid

    def after_compute_returns(self, alg: Any) -> None:
        """Must be called AFTER alg.compute_returns(obs), BEFORE alg.update()."""
        if self.iteration is None:
            raise RuntimeError("begin_iteration() must be called first")
        if self.rollout_enabled:
            st = alg.storage
            self.rollout_recorder.finalize_after_gae(
                returns=st.returns,
                advantages=st.advantages,
                values_storage=st.values,
                storage_rewards=st.rewards,
            )
        if self.minibatch_enabled:
            if not hasattr(alg, "configure_diagnostics"):
                raise TypeError(
                    "minibatch diagnostics require DiagnosticTelemetryPPO (configure_diagnostics method); "
                    "stock TelemetryPPO per-minibatch fields are not available"
                )
            grid = self._phase_grid if self._phase_grid is not None else None
            if grid is not None and (grid < 0).any():
                grid = None
            try:
                alg.configure_diagnostics(
                    iteration=self.iteration,
                    enabled=True,
                    rollout_recorder=self.rollout_recorder,
                    minibatch_recorder=self.minibatch_recorder,
                    phase_id_grid=grid,
                )
            except Exception:
                # configure_diagnostics for a plain TelemetryPPO without method is caught above;
                # any real error must propagate.
                raise
        elif hasattr(alg, "configure_diagnostics"):
            alg.configure_diagnostics(
                iteration=self.iteration,
                enabled=False,
                rollout_recorder=self.rollout_recorder,
                minibatch_recorder=self.minibatch_recorder,
                phase_id_grid=None,
            )
        self._after_compute_returns_called = True

    def after_update(self, iteration: int | None, alg: Any) -> dict[str, Any]:
        """Write enabled iteration diagnostics; raises on any export failure."""
        if self.iteration is None:
            raise RuntimeError("begin_iteration() must be called first")
        it = int(self.iteration if iteration is None else iteration)
        if it != self.iteration:
            raise ValueError(f"iteration mismatch: hook={self.iteration}, arg={it}")
        if not self._after_compute_returns_called:
            raise RuntimeError("after_compute_returns() must run before after_update()")
        infos: dict[str, Any] = {"iteration": it}
        if self.rollout_enabled:
            infos["rollout"] = self.rollout_recorder.write_iteration(self.run_dir / "diagnostics/rollout")
        else:
            infos["rollout"] = None
        if self.minibatch_enabled:
            rows = getattr(alg, "last_minibatch_rows", None)
            if not rows:
                # If the algorithm never ran diagnostic update, do not fabricate rows/files.
                raise MB.DiagnosticExportError("minibatch diagnostics enabled but no per-minibatch rows were recorded")
            infos["minibatch"] = self.minibatch_recorder.write_iteration(
                self.run_dir / "diagnostics/minibatch", iteration=it
            )
        else:
            infos["minibatch"] = None
        self._after_update_called = True
        self.last_infos = infos
        return infos

    # -------------------------------------------------------------- checkpoints
    def save_iteration_checkpoint(self, iteration: int, alg: Any, **kwargs: Any) -> dict[str, Any]:
        if not self._after_update_called:
            raise RuntimeError("after_update() must run before saving an iteration checkpoint")
        return CKPT.save_iteration_checkpoint(
            self.run_dir / "checkpoints", iteration, alg, config=kwargs.pop("config", self.config),
            env_metadata=kwargs.pop("env_metadata", None),
            probe_obs=kwargs.pop("probe_obs", None),
            **kwargs,
        )

    def save_hardstop_checkpoint(
        self,
        iteration: int,
        alg: Any,
        *,
        hardstop_reasons: Sequence[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        if not self._after_update_called:
            raise RuntimeError("after_update() must run before saving a hard-stop checkpoint")
        return CKPT.save_hardstop_checkpoint(
            self.run_dir / "checkpoints", iteration, alg,
            hardstop_reasons=hardstop_reasons,
            config=kwargs.pop("config", self.config),
            env_metadata=kwargs.pop("env_metadata", None),
            probe_obs=kwargs.pop("probe_obs", None),
            **kwargs,
        )


__all__ = ["Stage1_2TrainingHook"]
