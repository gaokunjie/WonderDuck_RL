#!/usr/bin/env python3
"""Build Gate 4.1 manifest from current files/evidence (offline, no training)."""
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
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc") and p.name != "gate41_manifest.json":
            files[str(p.relative_to(HERE))] = {"sha256": sha(p), "size": p.stat().st_size}
    after = json.loads((HERE / "analysis/gate41_evidence_after.json").read_text())
    off = json.loads((HERE / "analysis/gate41_offline_validation.json").read_text())
    head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    manifest = {
        "gate": "Gate 4.1 - independent T15 Reward v1, offline validation, PPO telemetry and stopping-rule review",
        "date": "2026-12-30",
        "project_directory": str(HERE),
        "independent_from_frozen_dirs": True,
        "no_training_or_simulation_started": True,
        "training_or_sim_processes_found": after.get("training_or_sim_process_scan", {}).get("matches", []),
        "branch": after.get("branch"),
        "head_commit": head,
        "gate41_docs_commit": head,
        "gate1_docs_git_commit": "1fcdb6a0edd1d2ebb74d514b85bfa6c4429c0c0a",
        "gate2_docs_git_commit": "45da33c7b7395bc866ed80260bf564180936afa6",
        "gate3_docs_git_commit": "a3f2fe8bb589c68ea531aee311787f15e7e5cc18",
        "gate4_docs_git_commit": "a7d133c6c2791f7ca306d600f08423a059c163bd",
        "baseline_git_commit": "dbe5707ae5b47ce327db9d3dead10b46402d0695",
        "required_reports": [
            "GATE41_REWARD_DESIGN.md", "GATE41_OFFLINE_REWARD_VALIDATION.md",
            "GATE41_TELEMETRY_AUDIT.md", "GATE41_STOPPING_RULES.md",
            "GATE41_REGRESSION_REPORT.md", "GATE41_RISK_REGISTER.md",
        ],
        "files_sha256": {k: v["sha256"] for k, v in files.items()},
        "files_size_bytes": {k: v["size"] for k, v in files.items()},
        "evidence_protection": {
            "frozen_assets_all_ok": after["frozen_assets_all_ok"],
            "manifest_file_entries_checked": after["manifest_file_entries_checked"],
            "frozen_baseline_bam": after["frozen_baseline"],
            "gate1_manifest_sha256": after["manifests"]["gate1"]["manifest_sha256"],
            "gate2_manifest_sha256": after["manifests"]["gate2"]["manifest_sha256"],
            "gate3_manifest_sha256": after["manifests"]["gate3"]["manifest_sha256"],
            "gate4_manifest_sha256": after["manifests"]["gate4"]["manifest_sha256"],
            "before_snapshot": "analysis/gate41_evidence_before.json",
            "before_snapshot_sha256": sha(HERE / "analysis/gate41_evidence_before.json"),
            "after_snapshot": "analysis/gate41_evidence_after.json",
            "after_snapshot_sha256": sha(HERE / "analysis/gate41_evidence_after.json"),
            "gate3_42_files_unchanged": after["manifests"]["gate3"]["files_changed"] == [],
            "gate4_11_files_unchanged": after["manifests"]["gate4"]["files_changed"] == [],
        },
        "tests": {
            "command": "cd /home/kelly/WonderDuck_RL/wonderduck_rl && uv run --with pytest pytest /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_1/tests -q --disable-warnings",
            "total": 33, "passed": 33, "failed": 0,
            "by_file": {
                "tests/test_reward_v1.py": 18, "tests/test_ppo_telemetry.py": 7,
                "tests/test_offline_validation.py": 4, "tests/test_frozen_sha_regression.py": 4,
            },
        },
        "reward_v1": {
            "module": "reward_v1.py",
            "load_candidate_selected": "A piecewise linear band [14,16]%, R=4.0, slopes ±0.5/pp, B_hold only; candidate B smooth quadratic also implemented/compared",
            "rolling10": "symmetric band [14,16]%, scale2/weight0.5, complete10 only, B_hold only, no padding",
            "peak_single": "retained soft18/scale5/weight1, phase weights B_hold1/B_transfer.25/B_return.5",
            "contact_gate": "both cnt>0, z<=2mm, no reimpact, slot mask unchanged when supplied; fail-closed if enforce=True and masks missing",
            "slip": "base .10/.15 + cubic barrier from3.75mm weights1.5/2.0; official5mm limit unchanged",
            "support_com": "B_hold only; positive x safe x contact gate; non-B_hold zero",
            "posture": "B_hold weight1/ref/sigma unchanged; non-B_hold weights reduced 0.10-0.20",
            "terminal": "20-check explicit fail-closed checklist; dense/bonus gated by safe/contact; evaluator authoritative",
            "all_12_synthetic_cases_expected_ok": off["all_12_cases_expected_ok"],
            "all_cross_checks_ok": off["all_cross_checks_ok"],
            "offline_validation_json_sha256": sha(HERE / "analysis/gate41_offline_validation.json"),
        },
        "telemetry": {
            "module": "ppo_telemetry.py",
            "fields": [
                "approx_kl_mean", "approx_kl_max", "actor_grad_norm_preclip", "critic_grad_norm_preclip",
                "actor_grad_norm_postclip", "critic_grad_norm_postclip", "policy_std_mean/min/max",
                "entropy_mean", "value_loss_mean", "value_loss_ema", "surrogate_loss_mean", "policy_loss_mean",
                "learning_rate", "explained_variance", "actor_obs_normalizer_count/mean_l2/min_std/per-dim",
                "critic_obs_normalizer_count/mean_l2/min_std/per-dim", "safety_termination_count",
                "safety_termination_rate_per_env_step", "safety_termination_rate_per_done_episode",
                "termination_reason_counts/rates/fractions/dominant",
            ],
            "csv": "metrics_telemetry_iteration.csv + normalizer_dims.csv",
            "tensorboard": "Telemetry/<field> + per-phase normalizer std; real SummaryWriter tested",
            "unvisited_phase_std_zero_not_numeric_anomaly": True,
            "ppo_math_invariance_fixed_adaptive": {
                "actor_state_max_diff": 0.0, "critic_state_max_diff": 0.0,
                "loss_abs_tol": 1e-12, "optimizer_state_equal": True, "learning_rate_equal": True,
            },
            "no_frozen_code_modified": True,
        },
        "stopping_rules_review": {
            "report": "GATE41_STOPPING_RULES.md",
            "gate4_rules_reviewed": True,
            "all_numeric_thresholds_still_provisional_D": True,
            "thresholds_validated_by_existing_data": 0,
            "clarified_fields": [
                "approx_kl_mean/max", "grad_norm_preclip/postclip", "normalizer min_std_nonphase",
                "safety_termination_rate_per_env_step vs per_done_episode", "value_loss_ema/rolling20",
            ],
            "official_21_checks_or_safety_thresholds_changed": False,
        },
        "offline_validation_summary": {
            "baseline_adj6_b_hold_old_total_mean": off["replay_old_vs_new"]["baseline_adj6"]["combined"]["b_hold"]["total"]["old_mean_of_seed_means"],
            "baseline_adj6_b_hold_new_total_mean": off["replay_old_vs_new"]["baseline_adj6"]["combined"]["b_hold"]["total"]["new_mean_of_seed_means"],
            "baseline_adj6_all_old_total_mean": off["replay_old_vs_new"]["baseline_adj6"]["combined"]["all"]["total"]["old_mean_of_seed_means"],
            "baseline_adj6_all_new_total_mean": off["replay_old_vs_new"]["baseline_adj6"]["combined"]["all"]["total"]["new_mean_of_seed_means"],
            "model10_b_hold_old_total_mean_with_soft_proxy": off["replay_old_vs_new"]["model10_smoke"]["combined"]["b_hold"]["total"]["old_mean_of_seed_means"],
            "model10_b_hold_new_total_mean_with_soft_proxy": off["replay_old_vs_new"]["model10_smoke"]["combined"]["b_hold"]["total"]["new_mean_of_seed_means"],
            "baseline_gate_b_hold_true_per_seed": [s["gate"]["b_hold_gate_true_count"] for s in off["replay_old_vs_new"]["baseline_adj6"]["per_seed"]],
            "model10_gate_b_hold_true_per_seed": [s["gate"]["b_hold_gate_true_count"] for s in off["replay_old_vs_new"]["model10_smoke"]["per_seed"]],
            "slot_masks_available_in_existing_logs": False,
            "caveats": "No simulation/training; frozen trace field edits only; model10 angle/residual/soft proxies; old reward synthetic uses safe_mask=true; not acceptance evidence",
        },
        "deliverables_present": {name: (HERE / name).exists() for name in [
            "GATE41_REWARD_DESIGN.md", "GATE41_OFFLINE_REWARD_VALIDATION.md", "GATE41_TELEMETRY_AUDIT.md",
            "GATE41_STOPPING_RULES.md", "GATE41_REGRESSION_REPORT.md", "GATE41_RISK_REGISTER.md", "gate41_manifest.json",
        ]},
    }
    (HERE / "gate41_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("manifest files", len(files), "sha", sha(HERE / "gate41_manifest.json"))


if __name__ == "__main__":
    main()
