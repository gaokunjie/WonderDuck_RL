#!/usr/bin/env python3
"""Stage 1.2 read-only audit of historical logs and existing checkpoints.

NO MuJoCo, NO simulation, NO PPO update, NO optimizer.step. Only torch.load /
CSV/JSON reads and hash checks.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
ROOT = LABS.parents[1]
REPO = ROOT / "wonderduck_rl"
STAGE1 = LABS / "golden_rooster_stage2_rl_stage1"
STAGE1_RUN = STAGE1 / "runs/stage1_64env_250it_seed2001_20261231_115110"
G42C = LABS / "golden_rooster_stage2_rl_gate4_2c"
G42C_MODEL5 = G42C / "runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_5.pt"
STAGE11 = LABS / "golden_rooster_stage2_rl_stage1_1"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import stage1_2_checkpoint as CKPT  # noqa: E402
import stage1_2_evidence as EVID  # noqa: E402


def sha(p: Path) -> str:
    return CKPT.sha_file(p)


def read_csv_rows(p: Path) -> list[dict[str, str]]:
    with open(p) as f:
        return list(csv.DictReader(f))


def git(args):
    try:
        return subprocess.check_output(["git", "-C", str(REPO)] + args, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception as e:
        return f"ERROR:{e}"


def main():
    tel_csv = STAGE1_RUN / "telemetry/metrics_telemetry_iteration.csv"
    tel = read_csv_rows(tel_csv)
    lr_table = []
    for r in tel:
        lr_table.append({
            "iteration": int(r["iteration"]),
            "learning_rate_start": float(r["learning_rate_start"]),
            "learning_rate_end": float(r["learning_rate"]),
            "approx_kl_mean": float(r["approx_kl_mean"]),
            "approx_kl_max": float(r["approx_kl_max"]),
            "value_loss_mean": float(r["value_loss_mean"]),
            "critic_grad_norm_preclip_max": float(r["critic_grad_norm_preclip"]),
            "critic_grad_norm_preclip_mean": float(r["critic_grad_norm_preclip_mean"]),
            "actor_grad_norm_preclip_max": float(r["actor_grad_norm_preclip"]),
            "actor_grad_norm_preclip_mean": float(r["actor_grad_norm_preclip_mean"]),
            "policy_std_mean": float(r["policy_std_mean"]),
            "learning_rate_changed": abs(float(r["learning_rate"]) - float(r["learning_rate_start"])) > 0,
        })
    it13_tel = next((x for x in lr_table if x["iteration"] == 13), None)
    reward_rows = read_csv_rows(STAGE1_RUN / "STAGE1_REWARD_COMPONENTS.csv")
    it13_reward = next((r for r in reward_rows if int(r["iteration"]) == 13), None)
    summary = json.loads((STAGE1_RUN / "summary.json").read_text())
    stop_reason = json.loads((STAGE1_RUN / "STOP_REASON.json").read_text())
    recent_reward = {k: float(v) for k, v in (it13_reward or {}).items() if k != "iteration" and v not in ("", None)}
    checkpoints = {
        "stage1_model_0": CKPT.inspect_checkpoint(STAGE1_RUN / "checkpoints/model_0.pt"),
        "gate42c_model_5": CKPT.inspect_checkpoint(G42C_MODEL5),
    }
    # Read-only legacy restore note: stock PPO.load does not restore alg.learning_rate scalar.
    legacy_gaps = {
        "stage1_model_0": {
            "missing_explicit_adaptive_lr_state": not checkpoints["stage1_model_0"]["components"]["adaptive_lr_state"],
            "missing_ppo_state": not checkpoints["stage1_model_0"]["components"]["ppo_state"],
            "missing_scheduler_state": not checkpoints["stage1_model_0"]["components"]["scheduler_state"],
            "rollout_storage_saved": checkpoints["stage1_model_0"]["components"]["rollout_state_saved"],
            "note": "iter=0 initial checkpoint; no training history; suitable only as fresh-start weights/normalizer baseline, not iter13 resume.",
        },
        "gate42c_model_5": {
            "missing_explicit_adaptive_lr_state": not checkpoints["gate42c_model_5"]["components"]["adaptive_lr_state"],
            "missing_ppo_state": not checkpoints["gate42c_model_5"]["components"]["ppo_state"],
            "missing_scheduler_state": not checkpoints["gate42c_model_5"]["components"]["scheduler_state"],
            "optimizer_param_group_lrs": checkpoints["gate42c_model_5"]["optimizer"]["param_group_lrs"],
            "config_initial_learning_rate": checkpoints["gate42c_model_5"]["config_initial_learning_rate"],
            "stock_ppo_load_scalar_mismatch_demonstrated_in_stage1_1": True,
            "note": "optimizer param_groups carry adaptive lr after updates, but checkpoint lacks explicit alg.learning_rate/adaptive_lr_state; Stage1.2 loader fixes restore explicitly.",
        },
    }
    phase_summary_path = HERE / "analysis/STAGE1_2_HISTORICAL_PHASE_SUMMARY.json"
    phase_corr_path = HERE / "analysis/STAGE1_2_HISTORICAL_PHASE_CORRELATIONS.csv"
    phase_analysis = None
    if phase_summary_path.exists() and phase_corr_path.exists():
        corr_rows = read_csv_rows(phase_corr_path)
        phase_analysis = {
            "summary": json.loads(phase_summary_path.read_text()),
            "correlations_by_phase": {
                r["phase"]: {
                    "availability": r["availability"],
                    "pearson_r_step_env_means": r["pearson_r_step_env_means"],
                    "n_steps": r["n_steps"],
                    "n_env_steps_represented": r["n_env_steps_represented"],
                    "caveat": r["caveat"],
                } for r in corr_rows
            },
        }
    frozen = EVID.verify_frozen()
    out = {
        "timestamp": datetime.now().isoformat(),
        "gate": "Stage 1.2 read-only historical/checkpoint audit",
        "branch": git(["branch", "--show-current"]),
        "head": git(["rev-parse", "HEAD"]),
        "git_status_porcelain": git(["status", "--porcelain"]),
        "stage1_run": str(STAGE1_RUN),
        "stage1_summary_status": summary.get("status"),
        "stage1_stop_reason": stop_reason,
        "stage1_summary_sha256": sha(STAGE1_RUN / "summary.json"),
        "stage1_stop_reason_sha256": sha(STAGE1_RUN / "STOP_REASON.json"),
        "iteration13_telemetry": it13_tel,
        "iteration13_reward_components": recent_reward,
        "adaptive_lr_table_iter1_13": lr_table,
        "adaptive_lr_iter_per_iteration_note": (
            "Per-minibatch adaptive LR transitions were not logged in Stage1; only per-iteration "
            "learning_rate_start/end exist. Per-minibatch history is UNAVAILABLE for legacy runs."
        ),
        "historical_checkpoints": checkpoints,
        "legacy_checkpoint_gaps": legacy_gaps,
        "new_format_fields": {
            "format_version": CKPT.CHECKPOINT_FORMAT_VERSION,
            "adaptive_lr_state_saved": True,
            "ppo_state_saved": True,
            "rollout_state_saved": False,
            "rollout_state_status": "UNAVAILABLE",
            "rng_state_keys_saved": "python_random,numpy_random,torch_cpu,torch_cuda(if cuda available)",
            "normalizer_storage": "inside actor_state_dict/critic_state_dict obs_normalizer._mean/_var/_std/count",
        },
        "phase_analysis": phase_analysis,
        "frozen_verification_summary": {
            "frozen_assets_all_ok": frozen["frozen_assets_all_ok"],
            "manifest_file_entries_checked": frozen["manifest_file_entries_checked"],
            "stage1_1_preserved_ok": frozen["stage1_1_preserved"].get("ok"),
            "original_21_checks_files": frozen["original_21_checks_files"],
        },
        "no_simulation_executed": True,
        "no_training_executed": True,
        "no_optimizer_update_executed": True,
        "optimizer_steps_during_audit": 0,
    }
    out_path = HERE / "analysis/stage1_2_audit.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("STAGE1_2_AUDIT_WRITTEN", out_path, "model0_sha", checkpoints["stage1_model_0"]["sha256"][:12],
          "model5_sha", checkpoints["gate42c_model_5"]["sha256"][:12], "frozen", frozen["frozen_assets_all_ok"])


if __name__ == "__main__":
    main()
