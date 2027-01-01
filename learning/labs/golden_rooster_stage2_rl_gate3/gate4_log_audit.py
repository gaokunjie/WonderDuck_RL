#!/usr/bin/env python3
"""Gate 4 offline log/evaluation coverage and stability audit tool.

Reads only existing Gate3 smoke logs/eval JSON/checkpoints. Verifies required
evaluation fields and training-stability logging coverage, and reports observed
values against proposed Gate4 monitoring thresholds. NO training/simulation.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "analysis/gate4_log_audit.json"
SMOKE_ID = (HERE / "runs/smoke_run_id.txt").read_text().strip().split("=", 1)[1]
SMOKE_DIR = HERE / "runs" / SMOKE_ID


def main():
    step_rows = list(csv.DictReader(open(SMOKE_DIR / "logs/metrics_step.csv")))
    iter_rows = list(csv.DictReader(open(SMOKE_DIR / "logs/metrics_iteration.csv")))
    step_cols = set(step_rows[0].keys())
    iter_cols = set(iter_rows[0].keys())
    eval_data = json.loads((HERE / "analysis/eval_smoke_model10.json").read_text())["gate3_evaluation"]
    eval_required = [
        "official_21", "pass_21_checks", "T15_mean", "single_step_peak", "rolling_10step_peak",
        "steps_gt15", "contact_loss", "hover", "reimpact", "com_margin", "slip",
        "soft_margin", "torque_ratio", "return_error",
    ]
    eval_coverage = {}
    for r in eval_data["per_seed"]:
        eval_coverage[str(r["seed"])] = {
            k: (k in r and r[k] is not None) for k in eval_required
        }
    req_step = [
        "right_load_bw_mean", "single_step_peak", "rolling10_peak", "steps_gt15_count",
        "com_margin_mean", "com_margin_min", "slip_left_max", "slip_right_max",
        "soft_margin_min", "torque_ratio_max", "saturation_count", "residual_magnitude_mean",
        "residual_smoothness_mean", "termination_count", "timeout_count", "episode_length_mean",
        "reward_load_mean", "reward_peak_single_mean", "reward_peak_roll10_mean",
        "reward_support_com_mean", "reward_posture_mean", "reward_angvel_mean",
        "reward_soft_margin_mean", "reward_slip_mean", "reward_torque_sat_mean",
        "reward_residual_smooth_mean", "reward_return_mean", "reward_total_mean",
    ]
    req_iter = [
        "action_std_mean", "loss_value", "loss_surrogate", "loss_entropy",
        "learning_rate", "collect_time_s", "update_time_s", "env_steps_per_s",
    ]
    missing_step = [k for k in req_step if k not in step_cols]
    missing_iter = [k for k in req_iter if k not in iter_cols]
    # Gate4 required additional stability instrumentation not present in Gate3 smoke logger
    gate4_new_required = [
        "approx_kl_mean", "approx_kl_max", "actor_grad_norm_preclip", "critic_grad_norm_preclip",
        "actor_obs_normalizer_count", "actor_obs_normalizer_mean_l2", "actor_obs_normalizer_min_std",
        "critic_obs_normalizer_count", "critic_obs_normalizer_mean_l2", "critic_obs_normalizer_min_std",
        "value_loss_ema", "policy_entropy_mean",
    ]
    missing_gate4_logger = [k for k in gate4_new_required if k not in iter_cols]

    def col_stats(rows, key):
        vals = np.asarray([float(r[key]) for r in rows if r.get(key, "") != ""], dtype=float)
        return {
            "count": int(vals.size),
            "mean": float(vals.mean()) if vals.size else None,
            "std": float(vals.std()) if vals.size else None,
            "min": float(vals.min()) if vals.size else None,
            "max": float(vals.max()) if vals.size else None,
            "last": float(vals[-1]) if vals.size else None,
        }

    observed = {k: col_stats(iter_rows, k) for k in ("action_std_mean", "loss_value", "loss_surrogate", "loss_entropy", "learning_rate", "reward_total_mean")}
    # proposed Gate4 alert thresholds (D: proposed monitoring only; not official checks)
    thresholds = {
        "policy_std_hard": [0.05, 1.0],
        "policy_std_review": [0.20, 0.50],
        "approx_kl_review_mean": 0.03,
        "approx_kl_hard_mean": 0.10,
        "entropy_hard": [1.0, 6.0],
        "entropy_review": [2.5, 4.0],
        "value_loss_review": 2000.0,
        "value_loss_hard": 10000.0,
        "surrogate_abs_review": 0.5,
        "grad_norm_preclip_review": 10.0,
        "grad_norm_preclip_hard": 100.0,
        "safety_term_fraction_review": 0.05,
        "normalizer_mean_l2_rel_jump_review": 0.10,
    }
    checks = {
        "step_log_required_metrics_present": len(missing_step) == 0,
        "iter_log_basic_stability_fields_present": len(missing_iter) == 0,
        "eval_required_fields_complete_all_seeds": all(all(v.values()) for v in eval_coverage.values()),
        "gate4_new_stability_logging_implemented": len(missing_gate4_logger) == 0,
        "approx_kl_logged": "approx_kl_mean" in iter_cols,
        "grad_norm_logged": "actor_grad_norm_preclip" in iter_cols or "grad_norm" in iter_cols,
        "normalizer_stats_logged": "actor_obs_normalizer_mean_l2" in iter_cols,
    }
    out = {
        "gate4_log_eval_audit": {
            "smoke_id": SMOKE_ID,
            "step_csv_rows": len(step_rows),
            "iter_csv_rows": len(iter_rows),
            "missing_step_required": missing_step,
            "missing_iter_basic_required": missing_iter,
            "missing_gate4_logger_required": missing_gate4_logger,
            "eval_required_fields": eval_required,
            "eval_coverage_per_seed": eval_coverage,
            "observed_smoke_iteration_stats": observed,
            "proposed_monitoring_thresholds": thresholds,
            "checks": checks,
            "gaps_require_before_T15_training": [
                "Add actual approximate KL (mean/max) per PPO update to logs (rsl_rl PPO computes KL internally for adaptive lr but Gate3 returned only value/surrogate/entropy).",
                "Add pre-clip actor/critic gradient norm per minibatch/update to logs (nn.utils.clip_grad_norm_ return discarded).",
                "Add actor/critic normalizer count/mean_l2/min_std/zero-std-dim count to iteration logs (checkpoints contain buffers, logs do not).",
                "If using global value-loss/entropy/reward-scale thresholds, log rolling/EMA and per-component min/max in iteration CSV.",
                "Ensure evaluator reports explicit T15 gate status and baseline deltas in summary (raw required fields already present).",
            ],
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("GATE4_LOG_AUDIT_WRITTEN", OUT)
    print(json.dumps({"checks": checks, "missing_gate4": missing_gate4_logger, "observed": observed}, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
