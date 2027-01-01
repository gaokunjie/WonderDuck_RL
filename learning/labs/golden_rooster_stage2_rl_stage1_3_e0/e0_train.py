#!/usr/bin/env python3
"""E0 controlled observability reproduction of Stage 1 (13 iterations, 64 env, seed 2001).

Authorized scope: exactly one real training process, at most 13 iterations,
strict Stage 1 configuration with frozen Reward v1 / Gate4.2 environment and
original hard-stop thresholds, plus Stage 1.2 read-only diagnostics and
Stage 1.2 checkpoints. No auto-resume, no budget extension, no E1/E2/Stage1.3,
no real robot.

The numerical rollout/GAE/PPO path is intentionally identical to Stage 1's
Stage1Trainer/CountingTelemetryPPO (rsl_rl 5.0.1 + Gate4.1 TelemetryPPO); the
only PPO-class difference is DiagnosticTelemetryPPO from Stage 1.2, whose
update() copies the same arithmetic order and adds read-only captures.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import resource
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
STAGE1 = LABS / "golden_rooster_stage2_rl_stage1"
STAGE12 = LABS / "golden_rooster_stage2_rl_stage1_2"
GATE2 = LABS / "golden_rooster_stage2_rl_gate2"
GATE3 = LABS / "golden_rooster_stage2_rl_gate3"
GATE41 = LABS / "golden_rooster_stage2_rl_gate4_1"
GATE42 = LABS / "golden_rooster_stage2_rl_gate4_2"
GATE42C = LABS / "golden_rooster_stage2_rl_gate4_2c"
for p in (str(HERE), str(STAGE12), str(STAGE1), str(GATE42C), str(GATE42), str(GATE41), str(GATE3), str(GATE2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import gate42c_train as TR  # noqa: E402
import ppo_telemetry as PT  # noqa: E402
import stage1_2_checkpoint as CKPT  # noqa: E402
import stage1_2_evidence as E0EVID  # noqa: E402
import stage1_2_integration as INTEG  # noqa: E402
import stage1_2_minibatch as MB  # noqa: E402

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover
    SummaryWriter = None

REWARD_COMPONENTS = TR.REWARD_COMPONENTS
REQUIRED_TELEMETRY = TR.REQUIRED_TELEMETRY
sha_file = TR.sha_file
state_dict_sha = TR.state_dict_sha
optimizer_state_sha = TR.optimizer_state_sha
_finite_tensor = TR._finite_tensor

COMPARE_EXCLUDE = {
    "iteration",
    "collect_time_s",
    "update_time_s",
    "hard_stop_reason_this_iter",
    "review_flags_this_iter",
}


def load_e0_config(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    raw = yaml.safe_load(p.read_text())
    cfg = TR.load_config(p)
    for k in (
        "diagnostic_rollout_enabled",
        "diagnostic_minibatch_enabled",
        "source_stage1_config",
        "source_stage1_run_dir",
        "source_stage1_telemetry_csv",
        "historical_comparison_guard_tolerance",
    ):
        if k in raw:
            cfg[k] = raw[k]
    cfg["diagnostic_rollout_enabled"] = bool(cfg.get("diagnostic_rollout_enabled", False))
    cfg["diagnostic_minibatch_enabled"] = bool(cfg.get("diagnostic_minibatch_enabled", False))
    cfg["historical_comparison_guard_tolerance"] = float(
        cfg.get("historical_comparison_guard_tolerance", 1.0e-6)
    )
    return cfg


def _read_rss_mb() -> dict[str, float | None]:
    rss = hwm = None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = float(line.split()[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                hwm = float(line.split()[1]) / 1024.0
    except Exception:
        pass
    if rss is None:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    if hwm is None:
        hwm = rss
    return {"rss_mb": rss, "rss_hwm_mb": hwm}


def _gpu_mem_mib() -> dict[str, float | None]:
    if not torch.cuda.is_available():
        return {
            "gpu_allocated_mib": None,
            "gpu_reserved_mib": None,
            "gpu_max_allocated_mib": None,
            "gpu_max_reserved_mib": None,
        }
    try:
        return {
            "gpu_allocated_mib": float(torch.cuda.memory_allocated() / (1024 ** 2)),
            "gpu_reserved_mib": float(torch.cuda.memory_reserved() / (1024 ** 2)),
            "gpu_max_allocated_mib": float(torch.cuda.max_memory_allocated() / (1024 ** 2)),
            "gpu_max_reserved_mib": float(torch.cuda.max_memory_reserved() / (1024 ** 2)),
        }
    except Exception:
        return {
            "gpu_allocated_mib": None,
            "gpu_reserved_mib": None,
            "gpu_max_allocated_mib": None,
            "gpu_max_reserved_mib": None,
        }


def _resource_snapshot() -> dict[str, Any]:
    snap: dict[str, Any] = {}
    snap.update(_read_rss_mb())
    snap.update(_gpu_mem_mib())
    return snap


class E0Trainer(TR.SmokeTrainer):
    """Stage 1 numerical path + Stage 1.2 diagnostics/checkpoints; fresh run only."""

    def __init__(self, config: dict[str, Any], run_dir: Path, *, config_path: Path):
        # NOTE: intentionally does not call SmokeTrainer.__init__ because it
        # hardcodes CountingTelemetryPPO and gate42c checkpoints. Initialization
        # order/seeding below mirrors SmokeTrainer.__init__ + Stage1Trainer.__init__.
        self.config = copy.deepcopy(config)
        self.config_path = Path(config_path).resolve()
        self.run_dir = Path(run_dir).resolve()
        if self.run_dir.exists():
            if any(
                (self.run_dir / x).exists()
                for x in ("checkpoints", "summary.json", "training_metrics.csv", "diagnostics")
            ):
                raise FileExistsError(f"refusing to reuse existing run dir with artifacts: {self.run_dir}")
            self.run_dir.mkdir(exist_ok=True)
        else:
            self.run_dir.mkdir(parents=True, exist_ok=False)
        (self.run_dir / "checkpoints").mkdir(exist_ok=False)
        (self.run_dir / "logs").mkdir(exist_ok=False)
        (self.run_dir / "sim_cwd").mkdir(exist_ok=False)
        (self.run_dir / "timing").mkdir(exist_ok=False)
        self.seed = int(self.config["training_seed"])

        # Exact Stage 1 / Gate4.2C seeding order: seed process BEFORE env/model construction.
        import random
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.device = str(self.config.get("device", "cuda:0"))
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # Frozen Gate4.2 env (Reward v1 + contact slots + terminal checklist).
        self.env = TR.ENV42.ResidualVectorEnvV42(
            num_envs=int(self.config["num_envs"]),
            seed=self.seed,
            device=self.device,
            cfg=self.config,
            reward_cfg=self.config,
            run_dir=self.run_dir / "sim_cwd",
        )
        self.obs = self.env.get_observations()
        if self.obs["actor"].shape[-1] != 59 or self.obs["critic"].shape[-1] != 78:
            raise RuntimeError(f"obs shape mismatch: {self.obs['actor'].shape}, {self.obs['critic'].shape}")
        if int(self.env.num_actions) != 14:
            raise RuntimeError(f"action dim mismatch: {self.env.num_actions}")
        self.actor, self.critic = TR.GC.build_actor_critic(self.obs, self.config, self.device)
        self.actor.train()
        self.critic.train()
        self.storage = RolloutStorage(
            "rl",
            int(self.env.num_envs),
            int(self.config["num_steps_per_env"]),
            self.obs,
            [int(self.env.num_actions)],
            self.device,
        )
        ac = self.config["algorithm"]
        self.alg = MB.DiagnosticTelemetryPPO(
            self.actor,
            self.critic,
            self.storage,
            num_learning_epochs=int(ac["num_learning_epochs"]),
            num_mini_batches=int(ac["num_mini_batches"]),
            clip_param=float(ac["clip_param"]),
            gamma=float(ac["gamma"]),
            lam=float(ac["lam"]),
            value_loss_coef=float(ac["value_loss_coef"]),
            entropy_coef=float(ac["entropy_coef"]),
            learning_rate=float(ac["learning_rate"]),
            max_grad_norm=float(ac["max_grad_norm"]),
            optimizer=str(ac["optimizer"]),
            use_clipped_value_loss=bool(ac["use_clipped_value_loss"]),
            schedule=str(ac.get("schedule", "adaptive")),
            desired_kl=float(ac["desired_kl"]) if ac.get("desired_kl") is not None else None,
            normalize_advantage_per_mini_batch=bool(ac.get("normalize_advantage_per_mini_batch", False)),
            device=self.device,
            rnd_cfg=None,
            symmetry_cfg=None,
            multi_gpu_cfg=None,
        )
        # E0 diagnostics are enabled for the whole run; mark adaptive-LR history
        # tracking available from iteration 0 onward (empty history is honest).
        self.alg.adaptive_lr_history_tracking = True
        orig_step = self.alg.optimizer.step

        def counted_step(*args, **kwargs):
            self.alg.optimizer_step_calls += 1
            return orig_step(*args, **kwargs)

        self.alg.optimizer.step = counted_step  # type: ignore[method-assign]
        self.writer = SummaryWriter(log_dir=str(self.run_dir / "telemetry/tb")) if SummaryWriter is not None else None
        self.recorder = PT.TelemetryRecorder(self.run_dir / "telemetry", tb_writer=self.writer, tb_prefix="E0")
        self.csv_cache: dict[str, list[str]] = {}
        self.initial_actor_sha = state_dict_sha(self.actor)
        self.initial_critic_sha = state_dict_sha(self.critic)
        self.initial_optimizer_sha = optimizer_state_sha(self.alg.optimizer)
        self.iteration_metrics: list[dict[str, Any]] = []
        self.reward_rows: list[dict[str, Any]] = []
        self.checkpoints: list[dict[str, Any]] = []
        self.hard_stop_reasons: list[str] = []
        self.original_hard_stop_reasons: list[str] = []
        self.diagnostic_guard_reasons: list[str] = []
        self.review_flags_history: list[dict[str, Any]] = []
        self.comparison_history: list[dict[str, Any]] = []
        self.timing_iteration_rows: list[dict[str, Any]] = []
        self.timing_stage_rows: list[dict[str, Any]] = []
        self.prev_kl_mean: float | None = None
        self.prev_value_loss: float | None = None
        self.prev_catastrophic: bool = False

        # Historical Stage 1 telemetry reference for numerical-path deviation guard.
        hist_path_raw = self.config.get("source_stage1_telemetry_csv")
        self.historical_telemetry_path = Path(hist_path_raw) if hist_path_raw else None
        self.historical_telemetry: dict[int, dict[str, str]] = {}
        hist_sha = None
        if self.historical_telemetry_path is not None and self.historical_telemetry_path.exists():
            hist_sha = sha_file(self.historical_telemetry_path)
            with open(self.historical_telemetry_path, newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        self.historical_telemetry[int(r["iteration"])] = r
                    except Exception:
                        pass

        frozen = E0EVID.verify_frozen()
        if not frozen.get("frozen_assets_all_ok", False):
            raise RuntimeError("frozen assets verification failed before E0 initialization")
        self.frozen_before = frozen

        src_cfg = self.config.get("source_stage1_config")
        src_run = self.config.get("source_stage1_run_dir")
        self.run_meta = {
            "gate": self.config.get("gate"),
            "stage": self.config.get("stage"),
            "run_dir": str(self.run_dir),
            "timestamp_start": datetime.now().isoformat(),
            "training_seed": self.seed,
            "eval_seeds": list(self.config.get("eval_seeds", [0, 1, 2])),
            "config": self.config,
            "config_path": str(self.config_path),
            "config_sha256": sha_file(self.config_path),
            "git_commit": E0EVID.git(["rev-parse", "HEAD"]),
            "git_branch": E0EVID.git(["branch", "--show-current"]),
            "deps": {
                "python": sys.version,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "rsl_rl": __import__("importlib.metadata").metadata.version("rsl-rl-lib"),
                "mujoco": __import__("mujoco").__version__,
                "mujoco_warp": __import__("importlib.metadata").metadata.version("mujoco-warp"),
                "warp_lang": __import__("importlib.metadata").metadata.version("warp-lang"),
                "better_actuator_models": __import__("importlib.metadata").metadata.version("better-actuator-models"),
                "numpy": np.__version__,
            },
            "frozen_verification": frozen,
            "env_metadata": self.env.env_metadata,
            "checkpoint_format_version": CKPT.CHECKPOINT_FORMAT_VERSION,
            "telemetry_impl": "Gate4.1 ppo_telemetry.TelemetryRecorder (frozen read-only)",
            "ppo_impl": "Stage1.2 DiagnosticTelemetryPPO (read-only diagnostics, math identical to Gate4.1 TelemetryPPO)",
            "update_budget": {
                "max_iterations": int(self.config["max_iterations"]),
                "num_learning_epochs": int(ac["num_learning_epochs"]),
                "num_mini_batches": int(ac["num_mini_batches"]),
                "expected_optimizer_steps_per_iter": int(ac["num_learning_epochs"]) * int(ac["num_mini_batches"]),
            },
            "diagnostics": {
                "rollout_enabled": bool(self.config.get("diagnostic_rollout_enabled", False)),
                "minibatch_enabled": bool(self.config.get("diagnostic_minibatch_enabled", False)),
                "rollout_dir": str(self.run_dir / "diagnostics/rollout"),
                "minibatch_dir": str(self.run_dir / "diagnostics/minibatch"),
                "historical_reference_telemetry_csv": str(self.historical_telemetry_path) if self.historical_telemetry_path else None,
                "historical_reference_telemetry_sha256": hist_sha,
                "historical_guard_tolerance": float(self.config.get("historical_comparison_guard_tolerance", 1.0e-6)),
                "historical_guard_iterations": "1..12 (iteration 13 is original hard-stop candidate; compare-only)",
            },
            "source_stage1_config": str(src_cfg) if src_cfg else None,
            "source_stage1_config_sha256": sha_file(src_cfg) if src_cfg and Path(src_cfg).exists() else None,
            "source_stage1_run_dir": str(src_run) if src_run else None,
        }
        (self.run_dir / "run_meta.json").write_text(json.dumps(self.run_meta, indent=2, ensure_ascii=False))
        (self.run_dir / "config.json").write_text(json.dumps(self.config, indent=2, ensure_ascii=False))

        self.hook = INTEG.Stage1_2TrainingHook(
            self.run_dir,
            self.config,
            rollout_enabled=bool(self.config.get("diagnostic_rollout_enabled", False)),
            minibatch_enabled=bool(self.config.get("diagnostic_minibatch_enabled", False)),
        )
        (self.run_dir / "diagnostics/rollout").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "diagnostics/minibatch").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "diagnostics/historical_comparison").mkdir(parents=True, exist_ok=True)

        self._init_csv(self.run_dir / "timing/stage_resources.csv", [
            "iteration", "stage", "wall_time_s", "delta_from_previous_s",
            "rss_mb", "rss_hwm_mb", "gpu_allocated_mib", "gpu_reserved_mib",
            "gpu_max_allocated_mib", "gpu_max_reserved_mib",
        ])
        self._init_csv(self.run_dir / "timing/iteration_timing.csv", [
            "iteration", "total_iter_s", "rollout_s", "compute_returns_s",
            "diag_finalize_s", "ppo_update_s", "diag_export_s", "telemetry_s",
            "checkpoint_s", "hardstop_save_s", "rss_mb_end", "rss_hwm_mb_end",
            "gpu_allocated_mib_end", "gpu_reserved_mib_end",
            "gpu_max_allocated_mib_end", "gpu_max_reserved_mib_end",
            "collect_time_s_stage1_compatible", "update_time_s_stage1_compatible",
        ])

        t_init_cp = time.time()
        init_rng, init_probe_in, init_probe_out = self._probe_payload_and_rng()
        info = CKPT.save_checkpoint_v2(
            self.run_dir / "checkpoints/model_0.pt",
            self.alg,
            iteration=0,
            tag="initial_before_update",
            config=self.config,
            env_metadata=self.env.env_metadata,
            rng_state=init_rng,
            probe_obs=init_probe_in,
            probe_actor_output=init_probe_out,
            hardstop=False,
            hardstop_reasons=[],
            extra={"phase": "initial_before_update"},
            compute_probe_output=False,
        )
        self.checkpoints.append(info)
        self._write_checkpoints_index()
        self.init_checkpoint_time_s = time.time() - t_init_cp

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _init_csv(path: Path, fields: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()

    @staticmethod
    def _append_csv_row(path: Path, row: dict[str, Any]) -> None:
        fields = list(row.keys())
        # For timing files the header was pre-written; re-read existing header.
        if path.exists() and path.stat().st_size > 0:
            with open(path, newline="") as f:
                rd = csv.reader(f)
                fields = next(rd)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writerow(row)

    def _probe_payload_and_rng(self) -> tuple[dict[str, Any], dict[str, torch.Tensor], torch.Tensor]:
        """Copy probe obs and compute deterministic probe actor output.

        RNG state is captured before and restored after the probe forward so
        checkpoint instrumentation cannot perturb the training RNG stream.
        """
        pre_rng = CKPT.capture_rng_state()
        probe_obs = self.env.get_observations()
        probe_in = {
            "actor": probe_obs["actor"].detach().cpu().clone(),
            "critic": probe_obs["critic"].detach().cpu().clone(),
        }
        was_training = self.actor.training
        self.actor.eval()
        try:
            with torch.no_grad():
                td = TensorDict(
                    {
                        "actor": probe_in["actor"].to(self.device),
                        "critic": probe_in["critic"].to(self.device),
                    },
                    batch_size=[int(self.env.num_envs)],
                    device=self.device,
                )
                probe_out = self.actor(td, stochastic_output=False).detach().cpu().clone()
        finally:
            self.actor.train(was_training)
            CKPT.restore_rng_state(pre_rng)
        return pre_rng, probe_in, probe_out

    def _write_checkpoints_index(self) -> None:
        p = self.run_dir / "checkpoints/checkpoints_index.json"
        tmp = self.run_dir / "checkpoints/.tmp_checkpoints_index.json"
        tmp.write_text(json.dumps(self.checkpoints, indent=2, ensure_ascii=False))
        tmp.replace(p)

    def _save_iteration_checkpoint(self, iteration: int, *, tag: str | None = None,
                                   use_hook: bool = True, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        pre_rng, probe_in, probe_out = self._probe_payload_and_rng()
        kwargs: dict[str, Any] = {
            "config": self.config,
            "env_metadata": self.env.env_metadata,
            "rng_state": pre_rng,
            "probe_obs": probe_in,
            "probe_actor_output": probe_out,
            "extra": extra or {},
        }
        if tag is not None:
            kwargs["tag"] = tag
        if use_hook:
            info = self.hook.save_iteration_checkpoint(iteration, self.alg, **kwargs)
        else:
            info = CKPT.save_iteration_checkpoint(self.run_dir / "checkpoints", iteration, self.alg, **kwargs)
        self.checkpoints.append(info)
        self._write_checkpoints_index()
        return info

    def _save_hardstop_checkpoint(self, iteration: int, reasons: list[str], *,
                                  use_hook: bool = True, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        pre_rng, probe_in, probe_out = self._probe_payload_and_rng()
        kwargs: dict[str, Any] = {
            "config": self.config,
            "env_metadata": self.env.env_metadata,
            "rng_state": pre_rng,
            "probe_obs": probe_in,
            "probe_actor_output": probe_out,
            "extra": extra or {},
        }
        if use_hook:
            info = self.hook.save_hardstop_checkpoint(
                iteration, self.alg, hardstop_reasons=list(reasons), **kwargs
            )
        else:
            info = CKPT.save_hardstop_checkpoint(
                self.run_dir / "checkpoints", iteration, self.alg,
                hardstop_reasons=list(reasons), **kwargs
            )
        self.checkpoints.append(info)
        self._write_checkpoints_index()
        return info

    def _compare_row_to_historical(self, iteration: int, row: dict[str, Any]) -> dict[str, Any]:
        hist = self.historical_telemetry.get(int(iteration))
        tol = float(self.config.get("historical_comparison_guard_tolerance", 1.0e-6))
        out: dict[str, Any] = {
            "iteration": int(iteration),
            "historical_available": hist is not None,
            "historical_reference_csv": str(self.historical_telemetry_path) if self.historical_telemetry_path else None,
            "tolerance": tol,
            "fields_compared_numeric": 0,
            "fields_compared_string": 0,
            "max_abs_diff": 0.0,
            "max_abs_diff_field": None,
            "max_rel_diff": 0.0,
            "max_rel_diff_field": None,
            "exceeded_fields": [],
            "mismatched_string_fields": [],
            "all_within_tolerance": None,
        }
        if hist is None:
            out["all_within_tolerance"] = False
            out["unavailable_reason"] = "historical_iteration_not_found"
            return out
        common = sorted(set(row.keys()) & set(hist.keys()) - COMPARE_EXCLUDE)
        true_mismatch_ok = True  # bool-like scalar strings may compare raw
        for k in common:
            ev = row.get(k)
            hv = hist.get(k)
            hf = ef = None
            try:
                hf = float(hv)
                ef = float(ev)
            except (TypeError, ValueError):
                hf = ef = None
            if hf is not None and ef is not None:
                out["fields_compared_numeric"] += 1
                if math.isnan(hf) and math.isnan(ef):
                    continue
                if math.isinf(hf) and math.isinf(ef) and (hf > 0) == (ef > 0):
                    continue
                if math.isnan(hf) or math.isnan(ef) or math.isinf(hf) or math.isinf(ef):
                    out["exceeded_fields"].append({
                        "field": k, "historical": hv, "e0": ev, "reason": "nan_or_inf_mismatch",
                    })
                    true_mismatch_ok = False
                    continue
                diff = abs(ef - hf)
                rel = diff / max(1.0, abs(hf))
                if diff > out["max_abs_diff"]:
                    out["max_abs_diff"] = float(diff)
                    out["max_abs_diff_field"] = k
                if rel > out["max_rel_diff"]:
                    out["max_rel_diff"] = float(rel)
                    out["max_rel_diff_field"] = k
                threshold = tol * max(1.0, abs(hf)) + 1e-9
                if diff > threshold:
                    out["exceeded_fields"].append({
                        "field": k, "historical": hf, "e0": ef, "abs_diff": diff,
                        "rel_diff": rel, "threshold": threshold,
                    })
                    true_mismatch_ok = False
            else:
                out["fields_compared_string"] += 1
                if str(ev) != str(hv):
                    out["mismatched_string_fields"].append({"field": k, "historical": hv, "e0": ev})
                    true_mismatch_ok = False
        out["all_within_tolerance"] = bool(
            true_mismatch_ok and not out["exceeded_fields"] and not out["mismatched_string_fields"]
        )
        return out

    def _write_comparison(self, comp: dict[str, Any]) -> None:
        self.comparison_history.append(comp)
        p = self.run_dir / f"diagnostics/historical_comparison/compare_iter{int(comp['iteration']):04d}.json"
        p.write_text(json.dumps(comp, indent=2, ensure_ascii=False))
        (self.run_dir / "diagnostics/historical_comparison/summary.json").write_text(
            json.dumps(self.comparison_history, indent=2, ensure_ascii=False)
        )

    # ------------------------------------------------------------------ training
    def train(self) -> dict[str, Any]:
        n_iter = int(self.config["max_iterations"])
        save_interval = int(self.config.get("checkpoint_interval", 1))
        eval_interval = int(self.config.get("eval_interval", 0))
        if eval_interval != 0:
            raise ValueError("E0 explicitly has eval_interval=0; independent evaluation is not authorized in E0")
        num_steps = int(self.config["num_steps_per_env"])
        t_start = time.time()
        completed_iterations = 0
        budget_reached = False
        original_hard_stop = False
        diagnostic_abort = False
        stop_payload: dict[str, Any] | None = None
        hardstop_info: dict[str, Any] | None = None
        last_attempted_iteration = 0

        for iteration in range(1, n_iter + 1):
            last_attempted_iteration = iteration
            it_t0 = time.time()
            stage_records: list[dict[str, Any]] = []
            last_mark_t = it_t0

            def mark(stage: str) -> None:
                nonlocal last_mark_t
                now = time.time()
                rec = {
                    "iteration": int(iteration),
                    "stage": stage,
                    "wall_time_s": float(now - it_t0),
                    "delta_from_previous_s": float(now - last_mark_t),
                    "timestamp": datetime.now().isoformat(),
                }
                rec.update(_resource_snapshot())
                stage_records.append(rec)
                last_mark_t = now

            mark("iter_start")
            step_rows: list[dict[str, Any]] = []
            episode_rows: list[dict[str, Any]] = []
            bhold_sum = {k: 0.0 for k in list(REWARD_COMPONENTS) + ["total"]}
            bhold_count = 0
            bhold_phases_seen: list[int] = []
            self.hook.begin_iteration(iteration, int(self.env.num_envs), num_steps)

            collect_time = 0.0
            rollout_time = 0.0
            compute_returns_time = 0.0
            diag_finalize_time = 0.0
            update_time = 0.0
            diag_export_time = 0.0
            telemetry_time = 0.0
            checkpoint_time = 0.0
            hardstop_save_time = 0.0
            diag_export_error: str | None = None
            diag_infos: dict[str, Any] | None = None
            loss_dict: dict[str, float] | None = None
            actions = rewards = dones = None
            update_exception: str | None = None

            with torch.inference_mode():
                t_roll = time.time()
                for step in range(num_steps):
                    actions = self.alg.act(self.obs)
                    if not _finite_tensor(actions):
                        self.hard_stop_reasons.append(f"nonfinite action at iter{iteration} step{step+1}")
                        break
                    self.obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    if not (_finite_tensor(rewards) and _finite_tensor(dones.float())):
                        self.hard_stop_reasons.append(f"nonfinite reward/done at iter{iteration} step{step+1}")
                        break
                    self.alg.process_env_step(self.obs, rewards.to(self.device), dones.to(self.device), extras)
                    diag = self.env.last_step_diag
                    # Exact Stage 1 reward component finiteness check.
                    for k in list(REWARD_COMPONENTS) + ["total"]:
                        arr = diag.get(f"reward_{k}")
                        if arr is None or not np.isfinite(arr).all():
                            self.hard_stop_reasons.append(
                                f"nonfinite reward component {k} iter{iteration} step{step+1}"
                            )
                            break
                    if self.hard_stop_reasons:
                        break
                    # E0 Stage1.2 read-only rollout diagnostic capture (pre-GAE fields).
                    self.hook.record_rollout_step(
                        step,
                        alg=self.alg,
                        env_diag=diag,
                        value_prediction=self.alg.storage.values[step],
                    )
                    phases = np.asarray(diag["phase"], dtype=object)
                    bmask = phases == "B_hold"
                    if bool(bmask.any()):
                        bhold_count += int(bmask.sum())
                        bhold_phases_seen.append(int(bmask.sum()))
                        for k in list(REWARD_COMPONENTS) + ["total"]:
                            bhold_sum[k] += float(np.asarray(diag[f"reward_{k}"])[bmask].sum())
                    log = dict(self.env.last_step_log)
                    log["iteration"] = iteration
                    log["global_step"] = int(self.env._global_step)
                    log["b_hold_env_steps"] = int(bmask.sum())
                    step_rows.append(log)
                    TR._append_csv(self.run_dir / "logs/metrics_step.csv", log, self.csv_cache)
                    eps = self.env.pop_completed_episodes()
                    for ep in eps:
                        episode_rows.append(ep)
                        self._record_episode(ep, iteration)
                rollout_time = time.time() - t_roll
                collect_time = time.time() - it_t0
                if self.hard_stop_reasons:
                    mark("rollout_hardstop_before_returns")
                    break
                mark("rollout_done")
                t_cr = time.time()
                self.alg.compute_returns(self.obs)
                compute_returns_time = time.time() - t_cr
                mark("compute_returns_done")
            # end inference_mode

            t_df = time.time()
            self.hook.after_compute_returns(self.alg)
            diag_finalize_time = time.time() - t_df
            mark("diag_finalize_done")

            t_upd = time.time()
            try:
                loss_dict = self.alg.update()
            except Exception as exc:
                update_exception = repr(exc)
                self.hard_stop_reasons.append(f"PPO update exception: {repr(exc)}")
            update_time = time.time() - t_upd
            mark("ppo_update_done")
            if update_exception is not None:
                # No valid telemetry row; stop and report (no silent continuation).
                break
            completed_iterations = iteration
            telemetry = dict(self.alg.last_telemetry)

            t_dx = time.time()
            try:
                diag_infos = self.hook.after_update(iteration, self.alg)
            except Exception as exc:
                diag_export_error = repr(exc)
                diag_infos = None
                self.hard_stop_reasons.append(f"diagnostic_export_failed_iter{iteration}: {diag_export_error}")
            diag_export_time = time.time() - t_dx
            mark("diag_export_done")

            t_tel = time.time()
            fin_bad = self._check_finite_state(actions, self.obs, rewards, dones, loss_dict, telemetry)
            if fin_bad:
                self.hard_stop_reasons.extend(fin_bad)
            agg = PT.TerminationTelemetry.aggregate_step_logs(step_rows)
            term_tel = PT.TerminationTelemetry()
            term_obs = term_tel.observe(
                iteration=iteration,
                num_envs=int(self.env.num_envs),
                num_steps_per_env=num_steps,
                safety_termination_count=agg["safety_termination_count"],
                timeout_count=agg["timeout_count"],
                termination_reason_counts=agg["termination_reason_counts"],
                completed_episodes=len(episode_rows),
            )
            reward_means = {}
            for k in REWARD_COMPONENTS:
                vals = [float(r.get(f"reward_{k}_mean", 0.0)) for r in step_rows]
                reward_means[k] = float(np.mean(vals)) if vals else float("nan")
            reward_total = (
                float(np.mean([float(r.get("reward_total_mean", 0.0)) for r in step_rows]))
                if step_rows
                else float("nan")
            )
            ep_len_mean = (
                float(np.mean([float(r.get("episode_length_mean", 0.0)) for r in step_rows]))
                if step_rows
                else float("nan")
            )
            bhold_mean = {
                k: (bhold_sum[k] / bhold_count if bhold_count > 0 else "")
                for k in list(REWARD_COMPONENTS) + ["total"]
            }
            extra = {
                "actor_loss": float(telemetry["surrogate_loss_mean"]),
                "critic_value_loss": float(telemetry["value_loss_mean"]),
                "reward_total_mean": reward_total,
                "episode_length_mean": ep_len_mean,
                "episodes_completed_this_iter": len(episode_rows),
                "collect_time_s": float(collect_time),
                "update_time_s": float(update_time),
                "ppo_update_calls": int(self.alg.ppo_update_calls),
                "optimizer_step_calls": int(self.alg.optimizer_step_calls),
                "b_hold_env_steps_this_iter": int(bhold_count),
                "b_hold_reward_total_mean": bhold_mean["total"],
                "episode_length_last_in_iter": (
                    float(step_rows[-1].get("episode_length_mean", 0.0)) if step_rows else float("nan")
                ),
            }
            for k, v in reward_means.items():
                extra[f"reward_{k}_mean"] = v
            for k in REWARD_COMPONENTS:
                extra[f"b_hold_reward_{k}_mean"] = bhold_mean[k]
            row = self.recorder.record(iteration, telemetry, termination=term_obs, extra=extra)
            row["iteration"] = int(iteration)
            row["iter_ppo_update_calls"] = int(self.alg.ppo_update_calls)
            row["iter_optimizer_step_calls"] = int(self.alg.optimizer_step_calls)
            row["actor_state_sha256"] = state_dict_sha(self.actor)
            row["critic_state_sha256"] = state_dict_sha(self.critic)
            row["optimizer_state_sha256"] = optimizer_state_sha(self.alg.optimizer)
            row["actor_params_changed_from_initial"] = int(row["actor_state_sha256"] != self.initial_actor_sha)
            row["critic_params_changed_from_initial"] = int(row["critic_state_sha256"] != self.initial_critic_sha)
            row["hard_stop_reason_this_iter"] = ""
            row["review_flags_this_iter"] = ""

            # Exact Stage 1 hard/review rules (thresholds unchanged).
            hard: list[str] = []
            review: list[str] = []
            kl_mean = float(telemetry["approx_kl_mean"])
            kl_max = float(telemetry["approx_kl_max"])
            if kl_mean > 0.10 or kl_max > 0.5 or not math.isfinite(kl_mean):
                hard.append("approx_kl_hard")
            if kl_mean > 0.05 and self.prev_kl_mean is not None and self.prev_kl_mean > 0.05:
                hard.append("approx_kl_mean_gt_0.05_consecutive2")
            if kl_mean > 0.03 or kl_max > 0.10:
                review.append("approx_kl_review")
            gpre = max(float(telemetry["actor_grad_norm_preclip"]), float(telemetry["critic_grad_norm_preclip"]))
            if gpre > 100.0 or not math.isfinite(gpre):
                hard.append("grad_norm_preclip_hard")
            if gpre > 10.0:
                review.append("grad_norm_preclip_review")
            pstd = float(telemetry["policy_std_mean"])
            if pstd < 0.05 or pstd > 1.0:
                hard.append("policy_std_hard")
            if pstd < 0.20 or pstd > 0.50:
                review.append("policy_std_review")
            ent = float(telemetry["entropy_mean"])
            if ent < 1.0 or ent > 6.0:
                hard.append("entropy_hard")
            if ent < 2.5 or ent > 4.0:
                review.append("entropy_review")
            vloss = float(telemetry["value_loss_mean"])
            if vloss > 10000.0 and self.prev_value_loss is not None and self.prev_value_loss > 10000.0:
                hard.append("value_loss_hard_consecutive2")
            if vloss > 2000.0:
                review.append("value_loss_review")
            if abs(float(telemetry["surrogate_loss_mean"])) > 0.5:
                review.append("surrogate_abs_review")
            exp_count = int(iteration) * int(self.env.num_envs) * num_steps
            if (
                float(telemetry["actor_obs_normalizer_count"]) != exp_count
                or float(telemetry["critic_obs_normalizer_count"]) != exp_count
            ):
                review.append("normalizer_count_mismatch")
            for nm in ("actor", "critic"):
                nd = telemetry["normalizers"][nm]
                if nd.get("numeric_anomaly"):
                    hard.append(f"normalizer_numeric_anomaly_{nm}")
                if nd.get("min_std_nonphase") is not None and nd["min_std_nonphase"] < 1e-4:
                    review.append(f"normalizer_min_std_nonphase_{nm}")
            srate = float(term_obs["safety_termination_rate_per_env_step"])
            catastrophic_reasons = (
                "nonfinite_state",
                "non_foot_body_ground_contact",
                "self_collision",
                "physical_joint_limit_violation",
            )
            cat_count = sum(
                float(term_obs["termination_reason_counts"].get(k, 0.0)) for k in catastrophic_reasons
            )
            if srate > 0.10:
                hard.append("safety_termination_rate_gt_10pct")
            if srate > 0.05 or cat_count > 0:
                review.append("safety_termination_review")
            if cat_count > 0 and self.prev_catastrophic:
                hard.append("catastrophic_safety_repeated")
            if not math.isfinite(reward_total):
                hard.append("reward_total_nonfinite")
            expected_opt = (
                iteration
                * int(self.config["algorithm"]["num_learning_epochs"])
                * int(self.config["algorithm"]["num_mini_batches"])
            )
            if self.alg.optimizer_step_calls != expected_opt:
                review.append("optimizer_step_count_unexpected")
            telemetry_time = time.time() - t_tel
            mark("telemetry_done")

            # Historical Stage 1 numerical-path comparison (diagnostic; does not alter math).
            comp = self._compare_row_to_historical(iteration, row)
            self._write_comparison(comp)
            guard: list[str] = []
            if iteration <= 12 and not comp.get("all_within_tolerance", False):
                guard_reason = (
                    f"historical_stage1_numerical_deviation_iter{iteration}:"
                    f"max_abs_diff={comp.get('max_abs_diff')}"
                    f":max_rel_diff={comp.get('max_rel_diff')}"
                )
                guard.append(guard_reason)
                self.diagnostic_guard_reasons.append(guard_reason)

            # Save the iteration checkpoint every iteration (Stage1.2 v2 format).
            cp_error: str | None = None
            cp_info: dict[str, Any] | None = None
            cp_t0 = time.time()
            if save_interval > 0 and (iteration % save_interval == 0 or iteration == n_iter):
                try:
                    cp_info = self._save_iteration_checkpoint(
                        iteration,
                        tag=f"iter_{iteration}",
                        use_hook=(diag_export_error is None),
                        extra={
                            "phase": "iteration_end",
                            "historical_comparison_all_within_tolerance": comp.get("all_within_tolerance"),
                            "diag_export_ok": diag_export_error is None,
                        },
                    )
                except Exception as exc:
                    cp_error = repr(exc)
                    self.hard_stop_reasons.append(f"checkpoint_save_failed_iter{iteration}: {cp_error}")
                    hard.append("checkpoint_save_failed")
            checkpoint_time = time.time() - cp_t0
            mark("iteration_checkpoint_done")

            if hard:
                self.hard_stop_reasons.extend(hard)
            if guard:
                self.hard_stop_reasons.extend(guard)
            if self.hard_stop_reasons:
                row["hard_stop_reason_this_iter"] = ";".join(self.hard_stop_reasons + hard)
            if review:
                row["review_flags_this_iter"] = ";".join(review)
            self.review_flags_history.append({
                "iteration": iteration, "hard": list(hard), "review": list(review),
                "diagnostic_guard": list(guard),
            })
            self.iteration_metrics.append(row)
            self.reward_rows.append({
                "iteration": iteration,
                "reward_total_mean": reward_total,
                **{f"reward_{k}_mean": reward_means[k] for k in REWARD_COMPONENTS},
                "b_hold_env_steps": int(bhold_count),
                "b_hold_reward_total_mean": bhold_mean["total"],
                **{f"b_hold_reward_{k}_mean": bhold_mean[k] for k in REWARD_COMPONENTS},
            })
            self.prev_kl_mean = kl_mean
            self.prev_value_loss = vloss
            self.prev_catastrophic = cat_count > 0
            print(
                f"ITER {iteration} reward={reward_total:.6f} bhold_steps={bhold_count} "
                f"bhold_total={bhold_mean['total']} bhold_load={bhold_mean['load']} "
                f"kl={kl_mean:.8f}/{kl_max:.8f} gpre={gpre:.6f} std={pstd:.6f} "
                f"vloss={vloss:.6f} safe_rate={srate:.6f} lr={float(telemetry['learning_rate']):.9g} "
                f"ppo_updates={self.alg.ppo_update_calls} opt_steps={self.alg.optimizer_step_calls} "
                f"diag_ok={diag_export_error is None} compare_ok={comp.get('all_within_tolerance')} "
                f"review={review} hard={hard} guard={guard}",
                flush=True,
            )

            stop_now = bool(self.hard_stop_reasons)
            hs_info = None
            hs_error = None
            if stop_now:
                # Classify stop reasons: original Stage 1 rules vs E0 diagnostic guard/export errors.
                diag_export_reason = (
                    f"diagnostic_export_failed_iter{iteration}: {diag_export_error}"
                    if diag_export_error is not None else None
                )
                cp_fail_reason = (
                    f"checkpoint_save_failed_iter{iteration}: {cp_error}"
                    if cp_error is not None else None
                )
                original_reasons = []
                for r in self.hard_stop_reasons:
                    if r in guard:
                        continue
                    if diag_export_reason is not None and r == diag_export_reason:
                        continue
                    if cp_fail_reason is not None and (r == cp_fail_reason or r == "checkpoint_save_failed"):
                        continue
                    original_reasons.append(r)
                self.original_hard_stop_reasons = original_reasons
                original_hard_stop = bool(original_reasons)
                diagnostic_abort = bool(guard or diag_export_error or cp_error)
                # Save a uniquely named hard-stop checkpoint, never overwriting.
                hs_t0 = time.time()
                try:
                    hs_info = self._save_hardstop_checkpoint(
                        iteration,
                        list(self.hard_stop_reasons),
                        use_hook=(diag_export_error is None),
                        extra={
                            "phase": "hard_stop",
                            "original_hard_stop_reasons": list(hard),
                            "diagnostic_guard_reasons": list(guard),
                            "diag_export_error": diag_export_error,
                            "iteration_checkpoint_info": cp_info,
                        },
                    )
                    hardstop_info = hs_info
                except Exception as exc:
                    hs_error = repr(exc)
                    self.hard_stop_reasons.append(
                        f"hardstop_checkpoint_save_failed_iter{iteration}: {hs_error}"
                    )
                hardstop_save_time = time.time() - hs_t0
                mark("hardstop_checkpoint_done")
                stop_payload = {
                    "hard_stop": True,
                    "reasons": list(self.hard_stop_reasons),
                    "original_hard_stop_reasons": list(self.original_hard_stop_reasons),
                    "diagnostic_guard_reasons": list(guard),
                    "diag_export_error": diag_export_error,
                    "checkpoint_save_error": cp_error,
                    "hardstop_checkpoint_save_error": hs_error,
                    "completed_iterations": completed_iterations,
                    "ppo_update_calls": int(self.alg.ppo_update_calls),
                    "optimizer_step_calls": int(self.alg.optimizer_step_calls),
                    "iteration_checkpoint": cp_info,
                    "hardstop_checkpoint": hs_info,
                    "stop_category": (
                        "original_hard_stop" if original_hard_stop and not diagnostic_abort
                        else ("diagnostic_abort" if diagnostic_abort else "other_hard_stop")
                    ),
                }
                (self.run_dir / "STOP_REASON.json").write_text(
                    json.dumps(stop_payload, indent=2, ensure_ascii=False)
                )
            mark("iter_end")
            # Persist timing/resource rows for this iteration.
            for r in stage_records:
                self._append_csv_row(self.run_dir / "timing/stage_resources.csv", r)
                self.timing_stage_rows.append(r)
            end_snap = _resource_snapshot()
            timing_row = {
                "iteration": iteration,
                "total_iter_s": float(time.time() - it_t0),
                "rollout_s": float(rollout_time),
                "compute_returns_s": float(compute_returns_time),
                "diag_finalize_s": float(diag_finalize_time),
                "ppo_update_s": float(update_time),
                "diag_export_s": float(diag_export_time),
                "telemetry_s": float(telemetry_time),
                "checkpoint_s": float(checkpoint_time),
                "hardstop_save_s": float(hardstop_save_time),
                "rss_mb_end": end_snap.get("rss_mb"),
                "rss_hwm_mb_end": end_snap.get("rss_hwm_mb"),
                "gpu_allocated_mib_end": end_snap.get("gpu_allocated_mib"),
                "gpu_reserved_mib_end": end_snap.get("gpu_reserved_mib"),
                "gpu_max_allocated_mib_end": end_snap.get("gpu_max_allocated_mib"),
                "gpu_max_reserved_mib_end": end_snap.get("gpu_max_reserved_mib"),
                "collect_time_s_stage1_compatible": float(collect_time),
                "update_time_s_stage1_compatible": float(update_time),
            }
            self._append_csv_row(self.run_dir / "timing/iteration_timing.csv", timing_row)
            self.timing_iteration_rows.append(timing_row)
            if stop_now:
                break

        if completed_iterations == n_iter and not self.hard_stop_reasons:
            budget_reached = True

        total_time = time.time() - t_start
        hard_stop_bool = bool(self.hard_stop_reasons) or bool(original_hard_stop) or bool(diagnostic_abort)
        if budget_reached:
            status = "budget_reached_13_no_hard_stop"
        elif hard_stop_bool:
            status = "hard_stopped"
        else:
            status = "stopped_or_failed_before_budget"
        if budget_reached:
            (self.run_dir / "BUDGET_STOP.json").write_text(
                json.dumps({
                    "budget_reached": True,
                    "max_iterations": n_iter,
                    "completed_iterations": completed_iterations,
                    "hard_stop": False,
                    "stop_category": "budget_reached",
                }, indent=2, ensure_ascii=False)
            )
        elif hard_stop_bool and stop_payload is None:
            # Rare failure before any update row (e.g. rollout hard-stop): still
            # attempt a uniquely-named hard-stop checkpoint and write STOP_REASON.
            pre_hs_error = None
            try:
                hardstop_info = self._save_hardstop_checkpoint(
                    max(0, int(last_attempted_iteration)),
                    list(self.hard_stop_reasons),
                    use_hook=False,
                    extra={"phase": "pre_update_hard_stop"},
                )
            except Exception as exc:
                pre_hs_error = repr(exc)
                self.hard_stop_reasons.append(
                    f"hardstop_checkpoint_save_failed_iter{last_attempted_iteration}: {pre_hs_error}"
                )
            self.original_hard_stop_reasons = list(self.hard_stop_reasons)
            original_hard_stop = True
            stop_payload = {
                "hard_stop": True,
                "reasons": list(self.hard_stop_reasons),
                "original_hard_stop_reasons": list(self.original_hard_stop_reasons),
                "diagnostic_guard_reasons": list(self.diagnostic_guard_reasons),
                "completed_iterations": completed_iterations,
                "ppo_update_calls": int(self.alg.ppo_update_calls),
                "optimizer_step_calls": int(self.alg.optimizer_step_calls),
                "hardstop_checkpoint": hardstop_info,
                "hardstop_checkpoint_save_error": pre_hs_error,
                "stop_category": "pre_update_or_other_failure",
            }
            (self.run_dir / "STOP_REASON.json").write_text(
                json.dumps(stop_payload, indent=2, ensure_ascii=False)
            )

        if self.iteration_metrics:
            keys = list(self.iteration_metrics[0].keys())
            for r in self.iteration_metrics[1:]:
                keys += [k for k in r.keys() if k not in keys]
            with open(self.run_dir / "training_metrics.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(self.iteration_metrics)
        if self.reward_rows:
            keys = list(self.reward_rows[0].keys())
            with open(self.run_dir / "reward_components.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(self.reward_rows)
        (self.run_dir / "adaptive_lr_history.json").write_text(
            json.dumps({
                "learning_rate_final": float(self.alg.learning_rate),
                "optimizer_param_group_lrs": [
                    float(pg.get("lr", float("nan"))) for pg in self.alg.optimizer.param_groups
                ],
                "history_count": len(self.alg.adaptive_lr_history),
                "history": self.alg.adaptive_lr_history,
                "note": "Full per-minibatch adaptive LR history as recorded by DiagnosticTelemetryPPO.update().",
            }, indent=2, ensure_ascii=False)
        )
        final_actor_sha = state_dict_sha(self.actor)
        final_critic_sha = state_dict_sha(self.critic)
        final_opt_sha = optimizer_state_sha(self.alg.optimizer)
        last_iter_ckpt = self.run_dir / "checkpoints" / f"model_{completed_iterations}.pt"
        final_ckpt = None
        if hardstop_info is not None:
            final_ckpt = hardstop_info.get("path")
        elif last_iter_ckpt.exists():
            final_ckpt = str(last_iter_ckpt)
        last_snap = _resource_snapshot()
        stage_totals: dict[str, float] = {}
        for r in self.timing_stage_rows:
            pass
        for r in self.timing_iteration_rows:
            for k in ("total_iter_s", "rollout_s", "compute_returns_s", "diag_finalize_s",
                      "ppo_update_s", "diag_export_s", "telemetry_s", "checkpoint_s", "hardstop_save_s"):
                stage_totals[k] = stage_totals.get(k, 0.0) + float(r.get(k) or 0.0)
        summary = {
            "stage": "E0 controlled observability reproduction of Stage 1",
            "gate": self.config.get("gate"),
            "run_dir": str(self.run_dir),
            "status": status,
            "budget_reached": bool(budget_reached),
            "hard_stop": bool(hard_stop_bool),
            "original_hard_stop": bool(original_hard_stop),
            "diagnostic_abort": bool(diagnostic_abort),
            "hard_stop_reasons": list(self.hard_stop_reasons),
            "diagnostic_guard_reasons": list(self.diagnostic_guard_reasons),
            "completed_iterations": completed_iterations,
            "max_iterations": n_iter,
            "ppo_update_calls": int(self.alg.ppo_update_calls),
            "optimizer_step_calls": int(self.alg.optimizer_step_calls),
            "expected_optimizer_step_calls_at_max": n_iter
            * int(self.config["algorithm"]["num_learning_epochs"])
            * int(self.config["algorithm"]["num_mini_batches"]),
            "actor_params_changed": bool(final_actor_sha != self.initial_actor_sha),
            "critic_params_changed": bool(final_critic_sha != self.initial_critic_sha),
            "optimizer_state_changed": bool(final_opt_sha != self.initial_optimizer_sha),
            "actor_state_sha256_initial": self.initial_actor_sha,
            "actor_state_sha256_final": final_actor_sha,
            "critic_state_sha256_initial": self.initial_critic_sha,
            "critic_state_sha256_final": final_critic_sha,
            "optimizer_state_sha256_initial": self.initial_optimizer_sha,
            "optimizer_state_sha256_final": final_opt_sha,
            "checkpoints": self.checkpoints,
            "final_checkpoint": final_ckpt,
            "final_checkpoint_sha256": sha_file(final_ckpt) if final_ckpt and Path(final_ckpt).exists() else None,
            "hardstop_checkpoint": hardstop_info,
            "stop_payload": stop_payload,
            "eval_history": [],
            "review_flags_history": self.review_flags_history,
            "historical_comparison": self.comparison_history,
            "historical_comparison_all_within_tolerance_iter1_12": all(
                bool(c.get("all_within_tolerance"))
                for c in self.comparison_history
                if int(c.get("iteration", 0)) <= 12
            ),
            "training_metrics_csv": str(self.run_dir / "training_metrics.csv"),
            "reward_components_csv": str(self.run_dir / "reward_components.csv"),
            "telemetry_csv": str(self.run_dir / "telemetry/metrics_telemetry_iteration.csv"),
            "normalizer_dims_csv": str(self.run_dir / "telemetry/normalizer_dims.csv"),
            "diagnostics_rollout_dir": str(self.run_dir / "diagnostics/rollout"),
            "diagnostics_minibatch_dir": str(self.run_dir / "diagnostics/minibatch"),
            "adaptive_lr_history_json": str(self.run_dir / "adaptive_lr_history.json"),
            "timing_iteration_csv": str(self.run_dir / "timing/iteration_timing.csv"),
            "timing_stage_csv": str(self.run_dir / "timing/stage_resources.csv"),
            "init_checkpoint_time_s": float(self.init_checkpoint_time_s),
            "total_time_s": float(total_time),
            "timing_stage_totals_s": stage_totals,
            "cpu_process_peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
            "cpu_rss_mb_end": last_snap.get("rss_mb"),
            "cpu_rss_hwm_mb_end": last_snap.get("rss_hwm_mb"),
            "gpu_peak_allocated_mib": (
                float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else None
            ),
            "gpu_peak_reserved_mib": (
                float(torch.cuda.max_memory_reserved() / (1024 ** 2)) if torch.cuda.is_available() else None
            ),
            "gpu_allocated_mib_end": last_snap.get("gpu_allocated_mib"),
            "gpu_reserved_mib_end": last_snap.get("gpu_reserved_mib"),
            "cpu_count": __import__("os").cpu_count(),
            "training_seed": self.seed,
            "telemetry_required_fields": list(REQUIRED_TELEMETRY),
            "frozen_assets_all_ok_before": bool(self.frozen_before.get("frozen_assets_all_ok", False)),
            "config_sha256": sha_file(self.config_path),
            "official_safety_thresholds_modified": False,
            "reward_v1_modified": False,
            "gae_modified": False,
            "ppo_hyperparameters_modified": False,
            "adaptive_lr_rules_modified": False,
            "hardstop_thresholds_modified": False,
        }
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        try:
            self.recorder.close()
        except Exception:
            pass
        try:
            self.writer.close() if self.writer is not None else None
        except Exception:
            pass
        try:
            self.env.close()
        except Exception:
            pass
        return summary


def validate_e0_config(cfg: dict[str, Any]) -> None:
    if cfg.get("stage") != "e0_approved_13it_observability":
        raise SystemExit("E0 trainer requires stage=e0_approved_13it_observability")
    if int(cfg["max_iterations"]) != 13:
        raise SystemExit("E0 authorization is exactly max_iterations=13")
    if int(cfg["num_envs"]) != 64 or int(cfg["training_seed"]) != 2001:
        raise SystemExit("E0 requires num_envs=64 and training_seed=2001")
    if int(cfg["num_steps_per_env"]) != 24:
        raise SystemExit("E0 requires num_steps_per_env=24")
    if int(cfg.get("checkpoint_interval", -1)) != 1:
        raise SystemExit("E0 requires checkpoint_interval=1")
    if int(cfg.get("eval_interval", -1)) != 0:
        raise SystemExit("E0 requires eval_interval=0 (no independent evaluation)")
    if not cfg.get("diagnostic_rollout_enabled") or not cfg.get("diagnostic_minibatch_enabled"):
        raise SystemExit("E0 requires both rollout and minibatch diagnostics enabled")
    if cfg.get("reward_version") != "gate41_reward_v1":
        raise SystemExit("E0 requires frozen gate41_reward_v1")
    ac = cfg["algorithm"]
    expected = {
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "learning_rate": 3.0e-4,
        "schedule": "adaptive",
        "desired_kl": 0.01,
        "gamma": 0.995,
        "lam": 0.95,
        "clip_param": 0.2,
        "entropy_coef": 0.01,
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "max_grad_norm": 1.0,
        "normalize_advantage_per_mini_batch": False,
        "optimizer": "adam",
    }
    for k, v in expected.items():
        got = ac.get(k)
        if isinstance(v, bool):
            ok = bool(got) == v
        elif isinstance(v, str):
            ok = str(got) == v
        else:
            ok = abs(float(got) - float(v)) <= 1e-15
        if not ok:
            raise SystemExit(f"E0 algorithm.{k} mismatch: got {got!r}, expected {v!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    cfg = load_e0_config(Path(args.config))
    validate_e0_config(cfg)
    trainer = E0Trainer(cfg, Path(args.run_dir), config_path=Path(args.config))
    summary = trainer.train()
    print(
        "E0_TRAIN_SUMMARY",
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "status",
                    "budget_reached",
                    "hard_stop",
                    "original_hard_stop",
                    "diagnostic_abort",
                    "hard_stop_reasons",
                    "diagnostic_guard_reasons",
                    "completed_iterations",
                    "ppo_update_calls",
                    "optimizer_step_calls",
                    "historical_comparison_all_within_tolerance_iter1_12",
                    "final_checkpoint",
                    "final_checkpoint_sha256",
                    "hardstop_checkpoint",
                    "total_time_s",
                    "cpu_process_peak_rss_mb",
                    "gpu_peak_allocated_mib",
                )
            },
            ensure_ascii=False,
        ),
    )
    if summary["status"] == "budget_reached_13_no_hard_stop":
        raise SystemExit(0)
    if summary["status"] == "hard_stopped" and not summary.get("diagnostic_abort", False):
        raise SystemExit(0)
    raise SystemExit(3)


if __name__ == "__main__":
    main()
