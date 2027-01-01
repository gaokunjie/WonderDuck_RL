#!/usr/bin/env python3
"""Build Gate 4.2 manifest from current files/evidence (offline; no sim/training)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path("/home/kelly/WonderDuck_RL/wonderduck_rl")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    files = {}
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc") and p.name != "gate42_manifest.json":
            files[str(p.relative_to(HERE))] = {"sha256": sha(p), "size": p.stat().st_size}
    after = json.loads((HERE / "analysis/gate42_evidence_after.json").read_text())
    eq = json.loads((HERE / "analysis/gate42_baseline_equivalence.json").read_text())
    sim_main = Path(eq["residual0_64env_vs_gate3_reference"]["gate42_run_dir"])
    s_main = json.loads((sim_main / "summary.json").read_text())
    sim_1env = Path(eq["residual0_1env_vs_frozen_gate1"]["run_dir"])
    s_1env = json.loads((sim_1env / "summary.json").read_text())
    nz = eq["nonzero_1env_response_vs_residual0"]
    head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    # list all run dirs (including failed/superseded)
    run_dirs = sorted(str(p.relative_to(HERE)) for p in (HERE / "runs").iterdir() if p.is_dir())
    manifest = {
        "gate": "Gate 4.2 - Reward v1 + PPO Telemetry integration, contact slot/terminal checklist audit, real 64-env residual0 simulation",
        "date": "2026-12-31",
        "project_directory": str(HERE),
        "independent_from_frozen_dirs": True,
        "real_physics_simulation_performed": True,
        "ppo_optimizer_update_count": 0,
        "actor_critic_parameters_modified": False,
        "no_training_or_ppo_smoke_launched": True,
        "training_or_sim_processes_found": after.get("training_or_sim_process_scan", {}).get("matches", []),
        "branch": after.get("branch"),
        "head_commit": head,
        "gate42_docs_commit": head,
        "gate1_docs_git_commit": "1fcdb6a0edd1d2ebb74d514b85bfa6c4429c0c0a",
        "gate2_docs_git_commit": "45da33c7b7395bc866ed80260bf564180936afa6",
        "gate3_docs_git_commit": "a3f2fe8bb589c68ea531aee311787f15e7e5cc18",
        "gate4_docs_git_commit": "a7d133c6c2791f7ca306d600f08423a059c163bd",
        "gate41_docs_git_commit": "dfed7dae1bfc2761600941bb4657eb28568df450",
        "baseline_git_commit": "dbe5707ae5b47ce327db9d3dead10b46402d0695",
        "required_reports": [
            "GATE42_INTEGRATION_REPORT.md", "GATE42_CONTACT_SLOT_AUDIT.md",
            "GATE42_TERMINAL_CHECKLIST_AUDIT.md", "GATE42_REWARD_REPLAY_REPORT.md",
            "GATE42_SIMULATION_REPORT.md", "GATE42_TELEMETRY_REPORT.md", "GATE42_RISK_REGISTER.md",
        ],
        "files_sha256": {k: v["sha256"] for k, v in files.items()},
        "files_size_bytes": {k: v["size"] for k, v in files.items()},
        "evidence_protection": {
            "frozen_assets_all_ok": after["frozen_assets_all_ok"],
            "manifest_file_entries_checked": after["manifest_file_entries_checked"],
            "manifests": after["manifests"],
            "frozen_baseline": after["frozen_baseline"],
            "smoke_artifacts": after["smoke_artifacts"],
            "historical_artifacts_present": after["historical_artifacts_present"],
            "before_snapshot": "analysis/gate42_evidence_before.json",
            "before_snapshot_sha256": sha(HERE / "analysis/gate42_evidence_before.json"),
            "after_snapshot": "analysis/gate42_evidence_after.json",
            "after_snapshot_sha256": sha(HERE / "analysis/gate42_evidence_after.json"),
        },
        "tests": {
            "command": "cd /home/kelly/WonderDuck_RL/wonderduck_rl && uv run --with pytest pytest /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2/tests -q --disable-warnings",
            "total": 28, "passed": 28, "failed": 0,
            "by_file": {
                "tests/test_contact_slots.py": 5, "tests/test_terminal_checklist.py": 9,
                "tests/test_telemetry_integration.py": 3, "tests/test_reward_integration.py": 3,
                "tests/test_frozen_sha_regression.py": 4, "tests/test_simulation_audit.py": 4,
            },
        },
        "simulation_summary": {
            "main_64env_run_dir": str(sim_main),
            "main_64env_run_id": s_main["run_id"],
            "main_64env_all_envs_complete_780": s_main["all_envs_complete_780"],
            "main_64env_completed_episodes": s_main["completed_episodes"],
            "main_64env_all_21_checks_pass_all_envs": s_main["all_21_checks_pass_all_envs"],
            "main_64env_terminal_checklist_all_match_evaluator": s_main["terminal_checklist_all_match_evaluator"],
            "main_64env_terminal_checks_evaluated_count": s_main["terminal_checks_evaluated_count"],
            "main_64env_ppo_update_calls": s_main["ppo_update_calls"],
            "main_64env_optimizer_step_calls": s_main["optimizer_step_calls"],
            "main_64env_actor_params_unchanged": s_main["actor_params_unchanged"],
            "main_64env_critic_params_unchanged": s_main["critic_params_unchanged"],
            "main_64env_optimizer_state_unchanged": s_main["optimizer_state_unchanged"],
            "main_64env_safety_terminations_pre780": s_main["resources"]["safety_terminations_pre780"],
            "main_64env_total_time_s": s_main["resources"]["total_time_s"],
            "main_64env_cpu_peak_rss_mb": s_main["resources"]["cpu_process_peak_rss_mb"],
            "main_64env_gpu_peak_reserved_mib": s_main["resources"]["gpu_peak_reserved_mib"],
            "main_64env_contact_slot_stats": s_main["contact_slot_audit"]["contact_stats"],
            "main_64env_actor_sha_before_after_equal": s_main["actor_state_sha256_before"] == s_main["actor_state_sha256_after"],
            "main_64env_critic_sha_before_after_equal": s_main["critic_state_sha256_before"] == s_main["critic_state_sha256_after"],
            "main_64env_optimizer_sha_before_after_equal": s_main["optimizer_state_sha256_before"] == s_main["optimizer_state_sha256_after"],
            "residual0_1env_vs_frozen_trace": {
                "run_dir": str(sim_1env),
                "control_max_abs_diff": eq["residual0_1env_vs_frozen_gate1"]["control_max_abs_diff"],
                "physical_measure_max_abs_diff": eq["residual0_1env_vs_frozen_gate1"]["physical_measure_max_abs_diff"],
                "all_21_checks_pass": eq["residual0_1env_vs_frozen_gate1"]["all_21_checks_pass"],
                "frozen_baseline_21_matches": eq["residual0_1env_vs_frozen_gate1"]["frozen_baseline_21_matches"],
                "T15_mean_this_run": eq["residual0_1env_vs_frozen_gate1"]["T15_mean_this_run"],
            },
            "residual0_64env_vs_gate3_reference": {
                "gate3_reference_run_dir": eq["residual0_64env_vs_gate3_reference"]["gate3_reference_run_dir"],
                "comparison_gate42_vs_gate3_ref": eq["residual0_64env_vs_gate3_reference"]["comparison_gate42_vs_gate3_ref"],
                "self_nondeterminism_5step_windows": eq["residual0_64env_vs_gate3_reference"]["self_nondeterminism_5step_windows"],
                "strict_equality_claim": eq["residual0_64env_vs_gate3_reference"]["strict_equality_claim"],
                "honest_result": eq["residual0_64env_vs_gate3_reference"]["honest_result"],
            },
            "nonzero_residual_1env_run_dir": nz["run_dir"],
            "nonzero_residual_clipped_max_abs": nz["residual_clipped_max_abs"],
            "nonzero_residual_delta_q_max_abs_rad": nz["residual_delta_q_max_abs_rad"],
            "nonzero_components_changed": nz["components_changed"],
            "nonzero_input_response_checks": nz["input_response_checks"],
            "nonzero_pass21_all": nz["pass_21_all"],
            "nonzero_terminal_checks_match_evaluator": nz["terminal_checks_match_evaluator"],
            "all_run_directories_preserved": run_dirs,
            "failed_or_superseded_runs_documented_in": "GATE42_SIMULATION_REPORT.md §6",
        },
        "telemetry_summary": {
            "mode": "no_ppo_update_integration",
            "telemetry_chunks": 33,
            "available_fields": ["policy_std_mean/min/max", "entropy_mean", "learning_rate", "actor/critic normalizer read-only snapshot", "termination_reason/dominant", "safety_termination_rate_per_env_step/per_done_episode"],
            "unavailable_fields": ["approx_kl_mean/max/min", "actor/critic_grad_norm_preclip/postclip", "value_loss_mean/ema/rolling20", "surrogate_loss_mean", "policy_loss_mean", "explained_variance", "normalizer_update"],
            "unavailable_fill_rule": "literal string 'unavailable'; never zero/fabricated",
            "csv": "metrics_telemetry_iteration.csv + normalizer_dims.csv",
            "tensorboard": "telemetry/tb real SummaryWriter",
            "main_64env_telemetry_dir": str(sim_main / "telemetry"),
            "ppo_update_calls": 0, "optimizer_step_calls": 0,
        },
        "terminal_checklist_summary": {
            "audit_json": "analysis/gate42_terminal_checklist_audit.json",
            "baseline_frozen_rows_all_match": True,
            "model10_rows_all_match": True,
            "real_64env_all_match": True,
            "online_terminal_pass_envs": 64,
            "official21_not_in_checklist": ["hold_right_load_lt_50pct_bw", "hold_left_is_primary_support_gt_50pct", "hold_right_foot_in_contact_light", "all_joint_soft_margin_ge_0p03rad"],
            "checklist_not_in_official21": ["complete_780", "timeout_not_safety_termination", "no_contact_loss_whole", "no_reimpact_whole"],
        },
        "contact_slot_summary": {
            "audit_json": "analysis/gate42_contact_slot_audit.json",
            "method": "order-invariant canonical geom-pair semantic slots (4 bits/foot) from raw Warp contacts + worldid; no sensor slot ordering dependency",
            "real_64env_steps_total": 49920,
            "real_64env_slot_invalid_steps": 0,
            "real_64env_mask_pattern_counts": {"L1_R1": 49920},
            "real_64env_contact_starts_left_right": [64, 64],
            "real_64env_ends_switch_reimpact": 0,
            "gate_never_disabled": True,
            "fail_closed_verified_tests": "tests/test_contact_slots.py",
        },
        "deliverables_present": {name: (HERE / name).exists() for name in [
            "GATE42_INTEGRATION_REPORT.md", "GATE42_CONTACT_SLOT_AUDIT.md", "GATE42_TERMINAL_CHECKLIST_AUDIT.md",
            "GATE42_REWARD_REPLAY_REPORT.md", "GATE42_SIMULATION_REPORT.md", "GATE42_TELEMETRY_REPORT.md",
            "GATE42_RISK_REGISTER.md", "gate42_manifest.json",
        ]},
    }
    (HERE / "gate42_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("manifest files", len(files), "sha", sha(HERE / "gate42_manifest.json"))


if __name__ == "__main__":
    main()
