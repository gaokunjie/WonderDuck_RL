#!/usr/bin/env python3
"""Build Stage 1.1 offline diagnosis manifest (all Stage1.1 files + frozen refs)."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    files = {}
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc") and p.name != "stage1_1_manifest.json":
            files[str(p.relative_to(HERE))] = {"sha256": sha(p), "size": p.stat().st_size}
    repo = Path("/home/kelly/WonderDuck_RL/wonderduck_rl")
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(repo), "branch", "--show-current"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
    ev_before = json.loads((HERE / "analysis/stage1_1_evidence_before.json").read_text())
    ev_after = json.loads((HERE / "analysis/stage1_1_evidence_after.json").read_text())
    test_log = HERE / "analysis/stage1_1_tests.log"
    suites = {}
    total = 0
    if test_log.exists():
        cur = None
        for line in test_log.read_text().splitlines():
            if line.startswith("=== ") and line.endswith(" ==="):
                cur = line[4:-4]
            m = re.search(r"(\d+) passed", line)
            if m:
                suites[cur or "unknown"] = int(m.group(1))
                total += int(m.group(1))
    diag = json.loads((HERE / "analysis/stage1_1_diagnosis.json").read_text())
    manifest = {
        "stage": "Stage 1.1 - Iteration 13 Critic gradient anomaly offline diagnosis (read-only; NO PPO update, NO simulation, NO training, NO resume)",
        "date": "2026-12-31",
        "stage_directory": str(HERE),
        "git_branch": branch,
        "head_commit": head,
        "git_status_porcelain": status,
        "stage1_run": diag["evidence"]["stage1_run"],
        "stage1_summary_status": diag["summary_status"],
        "stage1_stop_reason": diag["stop_reason"],
        "iter13_key_facts": {
            "iter12_value_loss_mean": diag["iteration12"]["value_loss_mean"],
            "iter13_value_loss_mean": diag["iteration13"]["value_loss_mean"],
            "iter13_value_loss_last_minibatch": diag["iteration13"]["value_loss_last_minibatch"],
            "iter12_critic_grad_pre_max": diag["iteration12"]["critic_grad_norm_preclip"],
            "iter13_critic_grad_pre_max": diag["iteration13"]["critic_grad_norm_preclip"],
            "iter13_critic_grad_pre_mean": diag["iteration13"]["critic_grad_norm_preclip_mean"],
            "iter13_actor_grad_pre_max": diag["iteration13"]["actor_grad_norm_preclip"],
            "iter13_actor_grad_pre_mean": diag["iteration13"]["actor_grad_norm_preclip_mean"],
            "iter13_approx_kl_mean": diag["iteration13"]["approx_kl_mean"],
            "iter13_approx_kl_max": diag["iteration13"]["approx_kl_max"],
            "iter13_b_hold_env_steps": diag["iteration13"]["b_hold_env_steps"],
            "iter13_b_hold_fraction": diag["iteration13_phase_env_steps"]["B_hold_fraction"],
            "iter13_reward_total_mean": diag["iteration13"]["reward_total_mean"],
            "iter12_reward_total_mean": diag["iteration12"]["reward_total_mean"],
            "iter13_learning_rate_start": diag["iteration13"]["learning_rate_start"],
            "iter13_learning_rate_end": diag["iteration13"]["learning_rate_end"],
            "b_hold_load_support_pearson_r": diag["iteration13_reward_summary"]["b_hold_load_support_step_mean_pearson_r"],
            "boundary_step290_291_total_jump": diag["iteration13_reward_summary"]["boundary_step290_to291"]["total_jump"],
            "contact_gate_all_true": diag["iteration13_reward_summary"]["contact_gate_true_all_iter13_steps"],
            "terminal_bonus_possible": diag["iteration13_reward_summary"]["terminal_bonus_possible"],
            "normalizer_actor_count": diag["iteration13"]["actor_obs_normalizer_count"],
            "normalizer_critic_count": diag["iteration13"]["critic_obs_normalizer_count"],
            "normalizer_numeric_anomaly_actor": diag["iteration13"]["actor_obs_normalizer_numeric_anomaly"],
            "normalizer_numeric_anomaly_critic": diag["iteration13"]["critic_obs_normalizer_numeric_anomaly"],
            "gae_synthetic_max_abs_diff": diag["gae_audit"]["synthetic_code_check"]["returns_max_abs_diff_vs_hand_gae"],
            "timeout_count_iter1_13": diag["gae_audit"]["timeout_count_iterations1_13"],
            "auto_reset_before_hard_stop": diag["gae_audit"]["auto_reset_triggered_before_hard_stop"],
        },
        "adaptive_lr_iter13": diag["iteration13_adaptive_lr"],
        "checkpoint_audit": {
            k: {
                "sha256": v["sha256"], "iter": v["iter"],
                "has_explicit_learning_rate_field": v["has_explicit_learning_rate_field"],
                "has_scheduler_state": v["has_scheduler_state"],
                "has_adaptive_lr_state_field": v["has_adaptive_lr_state_field"],
                "restore_probe_actor_output_max_abs_diff": v.get("restore_probe_actor_output_max_abs_diff"),
                "stock_ppo_load_optimizer_param_group_lr": v.get("stock_ppo_load_optimizer_param_group_lr"),
                "stock_ppo_load_alg_learning_rate_scalar": v.get("stock_ppo_load_alg_learning_rate_scalar"),
                "adaptive_lr_scalar_matches_optimizer_after_load": v.get("adaptive_lr_scalar_matches_optimizer_after_load"),
                "optimizer_update_calls_during_probe": v.get("optimizer_update_calls_during_probe"),
            }
            for k, v in diag["checkpoint_audit"].items()
        },
        "approved_artifacts_untouched": {
            "stage1_model_0_sha256": diag["checkpoint_audit"]["stage1_model_0"]["sha256"],
            "gate42c_model_5_sha256": diag["checkpoint_audit"]["gate42c_model_5"]["sha256"],
            "stage1_stop_reason_sha256": diag["evidence"]["stage1_stop_reason_sha256"],
            "stage1_summary_sha256": diag["evidence"]["stage1_summary_sha256"],
        },
        "frozen_verification_before": {
            "frozen_assets_all_ok": ev_before["frozen_assets_all_ok"],
            "manifest_file_entries_checked": ev_before["manifest_file_entries_checked"],
            "head": ev_before["head"],
            "git_status_porcelain": ev_before["git_status_porcelain"],
        },
        "frozen_verification_after": {
            "frozen_assets_all_ok": ev_after["frozen_assets_all_ok"],
            "manifest_file_entries_checked": ev_after["manifest_file_entries_checked"],
            "head": ev_after["head"],
            "git_status_porcelain": ev_after["git_status_porcelain"],
        },
        "tests_passed_total": total,
        "tests_passed_by_suite": suites,
        "no_ppo_update_executed": True,
        "no_simulation_executed": True,
        "no_training_resume_executed": True,
        "no_parameters_or_thresholds_modified": True,
        "stage2_executed": False,
        "required_deliverables": [
            "STAGE1_1_CRITIC_DIAGNOSIS.md",
            "STAGE1_1_PHASE_DISTRIBUTION.csv",
            "STAGE1_1_RETURN_VALUE_DISTRIBUTION.csv",
            "STAGE1_1_MINIBATCH_GRADIENTS.csv",
            "STAGE1_1_REWARD_DISTRIBUTION.csv",
            "STAGE1_1_ADAPTIVE_LR_AUDIT.md",
            "STAGE1_1_CHECKPOINT_AUDIT.md",
            "STAGE1_1_RISK_REGISTER.md",
        ],
        "required_deliverables_present": all((HERE / f).is_file() for f in (
            "STAGE1_1_CRITIC_DIAGNOSIS.md", "STAGE1_1_PHASE_DISTRIBUTION.csv",
            "STAGE1_1_RETURN_VALUE_DISTRIBUTION.csv", "STAGE1_1_MINIBATCH_GRADIENTS.csv",
            "STAGE1_1_REWARD_DISTRIBUTION.csv", "STAGE1_1_ADAPTIVE_LR_AUDIT.md",
            "STAGE1_1_CHECKPOINT_AUDIT.md", "STAGE1_1_RISK_REGISTER.md",
        )),
        "files_sha256": {k: v["sha256"] for k, v in files.items()},
        "files_size_bytes": {k: v["size"] for k, v in files.items()},
    }
    (HERE / "stage1_1_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("STAGE1_1_MANIFEST_WRITTEN", len(files), "sha", sha(HERE / "stage1_1_manifest.json"), "tests", total, "head", head)


if __name__ == "__main__":
    main()
