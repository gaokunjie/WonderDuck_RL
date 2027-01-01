#!/usr/bin/env python3
"""Build Stage 1.2 manifest (all Stage1.2 files + evidence/test/audit refs)."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def count_passed_log(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for line in path.read_text().splitlines():
        m = re.search(r"(\d+) passed", line)
        if m:
            total += int(m.group(1))
    return total


def main():
    files = {}
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc") and p.name != "stage1_2_manifest.json":
            files[str(p.relative_to(HERE))] = {"sha256": sha(p), "size": p.stat().st_size}
    repo = Path("/home/kelly/WonderDuck_RL/wonderduck_rl")
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(repo), "branch", "--show-current"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
    ev_before = json.loads((HERE / "analysis/stage1_2_evidence_before.json").read_text())
    ev_after = json.loads((HERE / "analysis/stage1_2_evidence_after.json").read_text())
    audit = json.loads((HERE / "analysis/stage1_2_audit.json").read_text())
    tests_new = count_passed_log(HERE / "analysis/stage1_2_tests.log")
    tests_frozen = count_passed_log(HERE / "analysis/stage1_2_frozen_tests.log")
    required = [
        "STAGE1_2_REPORT.md",
        "stage1_2_observability.py",
        "stage1_2_minibatch.py",
        "stage1_2_checkpoint.py",
        "stage1_2_phase_analysis.py",
        "stage1_2_integration.py",
        "stage1_2_evidence.py",
        "stage1_2_audit.py",
        "tests/test_stage1_2_observability.py",
        "analysis/stage1_2_tests.log",
        "analysis/stage1_2_frozen_tests.log",
        "analysis/stage1_2_evidence_before.json",
        "analysis/stage1_2_evidence_after.json",
        "analysis/stage1_2_audit.json",
        "analysis/stage1_2_diagnose_stdout.log",
        "analysis/STAGE1_2_HISTORICAL_PHASE_STATS.csv",
        "analysis/STAGE1_2_HISTORICAL_PHASE_CORRELATIONS.csv",
        "analysis/STAGE1_2_HISTORICAL_PHASE_SUMMARY.json",
    ]
    manifest = {
        "stage": "Stage 1.2 - observability/minibatch diagnostics/phase offline analysis/checkpoint completeness (NO simulation, NO real training, NO production optimizer update, NO resume, NO Stage1.3)",
        "date": "2026-12-31",
        "stage_directory": str(HERE),
        "git_branch": branch,
        "head_commit": head,
        "git_status_porcelain": status,
        "existing_files_modified": False,
        "files_sha256": {k: v["sha256"] for k, v in files.items()},
        "files_size_bytes": {k: v["size"] for k, v in files.items()},
        "required_deliverables": required,
        "required_deliverables_present": all((HERE / f).is_file() for f in required),
        "tests_new_passed": tests_new,
        "tests_frozen_passed": tests_frozen,
        "tests_new_log": "analysis/stage1_2_tests.log",
        "tests_frozen_log": "analysis/stage1_2_frozen_tests.log",
        "frozen_verification_before": {
            "frozen_assets_all_ok": ev_before.get("frozen_assets_all_ok"),
            "manifest_file_entries_checked": ev_before.get("manifest_file_entries_checked"),
            "head": ev_before.get("head"),
            "git_status_porcelain": ev_before.get("git_status_porcelain"),
            "stage1_1_preserved_ok": ev_before.get("stage1_1_preserved", {}).get("ok"),
        },
        "frozen_verification_after": {
            "frozen_assets_all_ok": ev_after.get("frozen_assets_all_ok"),
            "manifest_file_entries_checked": ev_after.get("manifest_file_entries_checked"),
            "head": ev_after.get("head"),
            "git_status_porcelain": ev_after.get("git_status_porcelain"),
            "stage1_1_preserved_ok": ev_after.get("stage1_1_preserved", {}).get("ok"),
        },
        "key_audit": {
            "stage1_summary_status": audit.get("stage1_summary_status"),
            "stage1_stop_reason": audit.get("stage1_stop_reason"),
            "iteration13_telemetry": audit.get("iteration13_telemetry"),
            "stage1_model0_sha256": audit.get("historical_checkpoints", {}).get("stage1_model_0", {}).get("sha256"),
            "gate42c_model5_sha256": audit.get("historical_checkpoints", {}).get("gate42c_model_5", {}).get("sha256"),
            "stage1_model0_has_adaptive_lr_state": audit.get("historical_checkpoints", {}).get("stage1_model_0", {}).get("components", {}).get("adaptive_lr_state"),
            "gate42c_model5_has_adaptive_lr_state": audit.get("historical_checkpoints", {}).get("gate42c_model_5", {}).get("components", {}).get("adaptive_lr_state"),
            "gate42c_model5_optimizer_lrs": audit.get("historical_checkpoints", {}).get("gate42c_model_5", {}).get("optimizer", {}).get("param_group_lrs"),
            "historical_phase_b_hold_load_support_r_step_env_means": audit.get("phase_analysis", {}).get("correlations_by_phase", {}).get("B_hold", {}).get("pearson_r_step_env_means"),
            "historical_phase_b_hold_n_steps": audit.get("phase_analysis", {}).get("correlations_by_phase", {}).get("B_hold", {}).get("n_steps"),
        },
        "frozen_verification_summary": audit.get("frozen_verification_summary"),
        "no_simulation_executed": True,
        "no_real_ppo_training_executed": True,
        "no_production_optimizer_update_executed": True,
        "synthetic_toy_update_equivalence_test_executed_for_task5_only": True,
        "no_training_resume_executed": True,
        "no_existing_file_modified": True,
        "stage1_3_started": False,
        "stage2_executed": False,
    }
    out = HERE / "stage1_2_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("STAGE1_2_MANIFEST_WRITTEN", len(files), "sha", sha(out), "tests_new", tests_new,
          "tests_frozen", tests_frozen, "head", head, "deliverables", manifest["required_deliverables_present"])


if __name__ == "__main__":
    main()
