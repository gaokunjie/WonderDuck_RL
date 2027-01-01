#!/usr/bin/env python3
"""Stage 1 independent Residual PPO trainer: 64 env x 250 iterations, seed 2001.

Uses the Gate4.2C-validated training entry/config (Gate4.2C SmokeTrainer,
Gate4.1 TelemetryPPO/Recorder, Gate4.2 Reward v1 env) read-only; adds automatic
checkpoint + independent evaluation every 50 iterations, B_hold reward
aggregation, Gate4 hard/review stop rules, and strict 250-iteration stop.
Never auto-resumes, never extends budget, never modifies frozen files.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
GATE2 = LABS / "golden_rooster_stage2_rl_gate2"
GATE3 = LABS / "golden_rooster_stage2_rl_gate3"
GATE41 = LABS / "golden_rooster_stage2_rl_gate4_1"
GATE42 = LABS / "golden_rooster_stage2_rl_gate4_2"
GATE42C = LABS / "golden_rooster_stage2_rl_gate4_2c"
for p in (str(HERE), str(GATE42C), str(GATE42), str(GATE41), str(GATE3), str(GATE2)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gate42c_train as TR  # noqa: E402  (frozen Gate4.2C validated trainer code)
import ppo_telemetry as PT  # noqa: E402
import stage1_evidence as EVID  # noqa: E402

CountingTelemetryPPO = TR.CountingTelemetryPPO
TelemetryRecorder = PT.TelemetryRecorder
optimizer_state_sha = TR.optimizer_state_sha
state_dict_sha = TR.state_dict_sha
load_config = TR.load_config
REWARD_COMPONENTS = TR.REWARD_COMPONENTS
REQUIRED_TELEMETRY = TR.REQUIRED_TELEMETRY
sha_file = TR.sha_file
_finite_tensor = TR._finite_tensor


class Stage1Trainer(TR.SmokeTrainer):
    def __init__(self, config: dict[str, Any], run_dir: Path):
        super().__init__(config, run_dir)
        self.eval_interval = int(config.get("eval_interval", 50))
        self.checkpoint_interval = int(config.get("checkpoint_interval", 50))
        self.eval_history: list[dict[str, Any]] = []
        self.eval_failed = False
        # Record stage1-specific meta extension
        meta_path = self.run_dir / "run_meta.json"
        meta = json.loads(meta_path.read_text())
        meta["stage"] = "stage1"
        meta["eval_interval"] = self.eval_interval
        meta["checkpoint_interval"] = self.checkpoint_interval
        meta["max_iterations"] = int(config["max_iterations"])
        meta["full_episode_length"] = 780
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    def _run_independent_eval(self, iteration: int, checkpoint: Path) -> bool:
        out_dir = self.run_dir / "eval" / f"iter_{iteration:04d}"
        if out_dir.exists():
            self.hard_stop_reasons.append(f"eval_dir_already_exists_iter{iteration}")
            self.eval_failed = True
            return False
        eval_log_dir = self.run_dir / "eval_logs"
        eval_log_dir.mkdir(parents=True, exist_ok=True)
        cmd_file = eval_log_dir / f"iter_{iteration:04d}_command.txt"
        stdout_file = eval_log_dir / f"iter_{iteration:04d}_stdout.log"
        stderr_file = eval_log_dir / f"iter_{iteration:04d}_stderr.log"
        cmd = [
            sys.executable, str(HERE / "eval_stage1.py"),
            "--checkpoint", str(checkpoint), "--out-dir", str(out_dir),
            "--device", self.device, "--train-seed", str(self.seed), "--eval-seeds", "0", "1", "2",
        ]
        cmd_file.write_text(" ".join(cmd) + "\n")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            rc = int(cp.returncode)
            stdout = cp.stdout
            stderr = cp.stderr
        except Exception as exc:
            rc = -999
            stdout = ""
            stderr = repr(exc)
        elapsed = time.time() - t0
        stdout_file.write_text(stdout)
        stderr_file.write_text(stderr)
        summary_path = out_dir / "summary.json"
        ok = False
        reason = ""
        eval_summary = None
        if rc != 0 or not summary_path.exists():
            reason = f"eval_worker_failed rc={rc}"
        else:
            eval_summary = json.loads(summary_path.read_text())
            if not eval_summary.get("all_complete_780", False):
                reason = "eval_incomplete_780"
            elif not eval_summary.get("all_pass_21", False):
                reason = "eval_21_checks_failed"
            elif not eval_summary.get("seeds_separated", False) or not eval_summary.get("evaluator_independent_from_trainer", False):
                reason = "eval_isolation_failed"
            else:
                ok = True
        rec = {
            "iteration": int(iteration),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha_file(checkpoint),
            "eval_dir": str(out_dir),
            "returncode": int(rc),
            "elapsed_s": float(elapsed),
            "ok": bool(ok),
            "reason": reason,
            "all_complete_780": None if eval_summary is None else bool(eval_summary.get("all_complete_780")),
            "all_pass_21": None if eval_summary is None else bool(eval_summary.get("all_pass_21")),
            "seeds_separated": None if eval_summary is None else bool(eval_summary.get("seeds_separated")),
            "per_seed": None if eval_summary is None else [
                {"seed": r["seed"], "steps": r["steps"], "complete_780": r["complete_780"],
                 "pass_21_checks": r.get("pass_21_checks"), "T15_mean": r.get("T15_mean"),
                 "single_step_peak": r.get("single_step_peak"), "rolling_10step_peak": r.get("rolling_10step_peak"),
                 "steps_gt15": r.get("steps_gt15"), "terminated_safety": r.get("terminated_safety"),
                 "termination_reasons": r.get("termination_reasons")}
                for r in eval_summary.get("per_seed", [])
            ],
        }
        self.eval_history.append(rec)
        (self.run_dir / "eval_history.json").write_text(json.dumps(self.eval_history, indent=2, ensure_ascii=False))
        print(f"EVAL_ITER {iteration} ok={ok} rc={rc} elapsed={elapsed:.1f}s reason={reason}", flush=True)
        if not ok:
            self.hard_stop_reasons.append(f"independent_eval_failed_iter{iteration}:{reason}")
            self.eval_failed = True
        return ok

    def train(self) -> dict[str, Any]:
        n_iter = int(self.config["max_iterations"])
        save_interval = int(self.config.get("checkpoint_interval", 50))
        eval_interval = int(self.config.get("eval_interval", 50))
        num_steps = int(self.config["num_steps_per_env"])
        t_start = time.time()
        completed_iterations = 0
        for iteration in range(1, n_iter + 1):
            t0 = time.time()
            step_rows = []
            episode_rows = []
            bhold_sum = {k: 0.0 for k in list(REWARD_COMPONENTS) + ["total"]}
            bhold_count = 0
            bhold_phases_seen = []
            with torch.inference_mode():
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
                    # check reward component finiteness + B_hold rewards
                    for k in list(REWARD_COMPONENTS) + ["total"]:
                        arr = diag.get(f"reward_{k}")
                        if arr is None or not np.isfinite(arr).all():
                            self.hard_stop_reasons.append(f"nonfinite reward component {k} iter{iteration} step{step+1}")
                            break
                    if self.hard_stop_reasons:
                        break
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
                collect_time = time.time() - t0
                if self.hard_stop_reasons:
                    break
                self.alg.compute_returns(self.obs)
            t_upd = time.time()
            try:
                loss_dict = self.alg.update()
            except Exception as exc:
                self.hard_stop_reasons.append(f"PPO update exception: {repr(exc)}")
                break
            update_time = time.time() - t_upd
            completed_iterations = iteration
            telemetry = dict(self.alg.last_telemetry)
            fin_bad = self._check_finite_state(actions, self.obs, rewards, dones, loss_dict, telemetry)
            if fin_bad:
                self.hard_stop_reasons.extend(fin_bad)
            # Termination + reward aggregation
            agg = PT.TerminationTelemetry.aggregate_step_logs(step_rows)
            term_tel = PT.TerminationTelemetry()
            term_obs = term_tel.observe(
                iteration=iteration, num_envs=int(self.env.num_envs), num_steps_per_env=num_steps,
                safety_termination_count=agg["safety_termination_count"],
                timeout_count=agg["timeout_count"],
                termination_reason_counts=agg["termination_reason_counts"],
                completed_episodes=len(episode_rows),
            )
            reward_means = {}
            for k in REWARD_COMPONENTS:
                vals = [float(r.get(f"reward_{k}_mean", 0.0)) for r in step_rows]
                reward_means[k] = float(np.mean(vals)) if vals else float("nan")
            reward_total = float(np.mean([float(r.get("reward_total_mean", 0.0)) for r in step_rows])) if step_rows else float("nan")
            ep_len_mean = float(np.mean([float(r.get("episode_length_mean", 0.0)) for r in step_rows])) if step_rows else float("nan")
            bhold_mean = {k: (bhold_sum[k] / bhold_count if bhold_count > 0 else "") for k in list(REWARD_COMPONENTS) + ["total"]}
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
                "episode_length_last_in_iter": float(step_rows[-1].get("episode_length_mean", 0.0)) if step_rows else float("nan"),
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
            # temporary Gate4 review/hard stop conditions (provisional, not physical safety standards)
            hard = []
            review = []
            kl_mean = float(telemetry["approx_kl_mean"]); kl_max = float(telemetry["approx_kl_max"])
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
            if float(telemetry["actor_obs_normalizer_count"]) != exp_count or float(telemetry["critic_obs_normalizer_count"]) != exp_count:
                review.append("normalizer_count_mismatch")
            for nm in ("actor", "critic"):
                nd = telemetry["normalizers"][nm]
                if nd.get("numeric_anomaly"):
                    hard.append(f"normalizer_numeric_anomaly_{nm}")
                if nd.get("min_std_nonphase") is not None and nd["min_std_nonphase"] < 1e-4:
                    review.append(f"normalizer_min_std_nonphase_{nm}")
            srate = float(term_obs["safety_termination_rate_per_env_step"])
            catastrophic_reasons = ("nonfinite_state", "non_foot_body_ground_contact", "self_collision", "physical_joint_limit_violation")
            cat_count = sum(float(term_obs["termination_reason_counts"].get(k, 0.0)) for k in catastrophic_reasons)
            if srate > 0.10:
                hard.append("safety_termination_rate_gt_10pct")
            if srate > 0.05 or cat_count > 0:
                review.append("safety_termination_review")
            if cat_count > 0 and self.prev_catastrophic:
                hard.append("catastrophic_safety_repeated")
            if not math.isfinite(reward_total):
                hard.append("reward_total_nonfinite")
            expected_opt = iteration * int(self.config["algorithm"]["num_learning_epochs"]) * int(self.config["algorithm"]["num_mini_batches"])
            if self.alg.optimizer_step_calls != expected_opt:
                review.append("optimizer_step_count_unexpected")
            # Checkpoint save every interval / final
            if save_interval > 0 and (iteration % save_interval == 0 or iteration == n_iter):
                try:
                    self._save_checkpoint(self.run_dir / "checkpoints" / f"model_{iteration}.pt", iteration, tag=f"iter_{iteration}")
                except Exception as exc:
                    self.hard_stop_reasons.append(f"checkpoint_save_failed_iter{iteration}: {repr(exc)}")
                    hard.append("checkpoint_save_failed")
            # Record row and reward row
            if hard:
                self.hard_stop_reasons.extend(hard)
            if self.hard_stop_reasons:
                row["hard_stop_reason_this_iter"] = ";".join(self.hard_stop_reasons + hard)
            if review:
                row["review_flags_this_iter"] = ";".join(review)
            self.review_flags_history.append({"iteration": iteration, "hard": hard, "review": review})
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
            print(f"ITER {iteration} reward={reward_total:.4f} bhold_steps={bhold_count} "
                  f"bhold_total={bhold_mean['total']} bhold_load={bhold_mean['load']} "
                  f"kl={kl_mean:.5f}/{kl_max:.5f} gpre={gpre:.3f} std={pstd:.4f} vloss={vloss:.2f} "
                  f"safe_rate={srate:.5f} lr={float(telemetry['learning_rate']):.3g} "
                  f"ppo_updates={self.alg.ppo_update_calls} opt_steps={self.alg.optimizer_step_calls} "
                  f"review={review} hard={hard}", flush=True)
            if self.hard_stop_reasons:
                break
            # Independent evaluation every eval_interval (after checkpoint)
            if eval_interval > 0 and iteration % eval_interval == 0:
                ckpt = self.run_dir / "checkpoints" / f"model_{iteration}.pt"
                if not ckpt.exists():
                    self.hard_stop_reasons.append(f"missing_checkpoint_for_eval_iter{iteration}")
                    break
                ok = self._run_independent_eval(iteration, ckpt)
                if not ok:
                    break
        # Finalize
        total_time = time.time() - t_start
        hard_stop = bool(self.hard_stop_reasons)
        stop_payload = {
            "hard_stop": hard_stop, "reasons": self.hard_stop_reasons,
            "completed_iterations": completed_iterations,
            "ppo_update_calls": int(self.alg.ppo_update_calls),
            "optimizer_step_calls": int(self.alg.optimizer_step_calls),
        }
        if hard_stop:
            (self.run_dir / "STOP_REASON.json").write_text(json.dumps(stop_payload, indent=2, ensure_ascii=False))
        final_ckpt = None
        if not hard_stop:
            p = self.run_dir / "checkpoints" / f"model_{completed_iterations}.pt"
            if not p.exists():
                try:
                    self._save_checkpoint(p, completed_iterations, tag="final")
                except Exception as exc:
                    self.hard_stop_reasons.append(f"final_checkpoint_save_failed: {repr(exc)}")
                    hard_stop = True
                    stop_payload["hard_stop"] = True; stop_payload["reasons"] = self.hard_stop_reasons
                    (self.run_dir / "STOP_REASON.json").write_text(json.dumps(stop_payload, indent=2, ensure_ascii=False))
            final_ckpt = p if p.exists() else None
        # Write full training metrics CSV (all columns)
        if self.iteration_metrics:
            keys = list(self.iteration_metrics[0].keys())
            for r in self.iteration_metrics[1:]:
                keys += [k for k in r.keys() if k not in keys]
            with open(self.run_dir / "training_metrics.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader(); w.writerows(self.iteration_metrics)
        if self.reward_rows:
            keys = list(self.reward_rows[0].keys())
            with open(self.run_dir / "reward_components.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader(); w.writerows(self.reward_rows)
        final_actor_sha = state_dict_sha(self.actor)
        final_critic_sha = state_dict_sha(self.critic)
        final_opt_sha = optimizer_state_sha(self.alg.optimizer)
        summary = {
            "stage": "Stage 1 Residual PPO (250 iterations, 64 env, seed 2001)",
            "gate": "Stage 1 authorized training",
            "run_dir": str(self.run_dir),
            "status": "completed" if (not hard_stop and completed_iterations == n_iter) else "stopped_or_failed",
            "hard_stop": hard_stop,
            "hard_stop_reasons": self.hard_stop_reasons,
            "completed_iterations": completed_iterations,
            "max_iterations": n_iter,
            "ppo_update_calls": int(self.alg.ppo_update_calls),
            "optimizer_step_calls": int(self.alg.optimizer_step_calls),
            "expected_optimizer_step_calls_at_max": n_iter * int(self.config["algorithm"]["num_learning_epochs"]) * int(self.config["algorithm"]["num_mini_batches"]),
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
            "final_checkpoint": str(final_ckpt) if final_ckpt is not None else None,
            "final_checkpoint_sha256": sha_file(final_ckpt) if final_ckpt is not None else None,
            "eval_history": self.eval_history,
            "review_flags_history": self.review_flags_history,
            "training_metrics_csv": str(self.run_dir / "training_metrics.csv"),
            "reward_components_csv": str(self.run_dir / "reward_components.csv"),
            "telemetry_csv": str(self.run_dir / "telemetry/metrics_telemetry_iteration.csv"),
            "normalizer_dims_csv": str(self.run_dir / "telemetry/normalizer_dims.csv"),
            "total_time_s": float(total_time),
            "cpu_process_peak_rss_mb": float(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 1024.0),
            "gpu_peak_allocated_mib": float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else None,
            "gpu_peak_reserved_mib": float(torch.cuda.max_memory_reserved() / (1024 ** 2)) if torch.cuda.is_available() else None,
            "eval_seeds": list(self.config.get("eval_seeds", [0, 1, 2])),
            "training_seed": self.seed,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    cfg = load_config(Path(args.config))
    if not str(cfg.get("stage", "")).startswith("stage1_approved"):
        raise SystemExit("Stage1 trainer requires approved stage1 config")
    if int(cfg["max_iterations"]) != 250 or int(cfg["num_envs"]) != 64 or int(cfg["training_seed"]) != 2001:
        raise SystemExit("Stage1 authorization is exactly 250 iter/64 env/seed2001; refusing other budgets")
    if int(cfg.get("checkpoint_interval", -1)) != 50 or int(cfg.get("eval_interval", -1)) != 50:
        raise SystemExit("Stage1 requires checkpoint_interval=50 and eval_interval=50")
    trainer = Stage1Trainer(cfg, Path(args.run_dir))
    summary = trainer.train()
    print("STAGE1_TRAIN_SUMMARY", json.dumps({k: summary[k] for k in (
        "status", "completed_iterations", "ppo_update_calls", "optimizer_step_calls",
        "actor_params_changed", "critic_params_changed", "final_checkpoint", "final_checkpoint_sha256",
        "hard_stop", "hard_stop_reasons")}, ensure_ascii=False))
    if summary["status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
