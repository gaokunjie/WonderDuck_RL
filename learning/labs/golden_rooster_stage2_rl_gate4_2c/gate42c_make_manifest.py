#!/usr/bin/env python3
"""Build Gate 4.2C manifest (called by run_smoke.sh and for final refresh)."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gate-dir", default=str(HERE))
    args = ap.parse_args()
    run_dir = Path(args.run_dir).resolve()
    gate_dir = Path(args.gate_dir).resolve()
    summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    run_meta = json.loads((run_dir / "run_meta.json").read_text()) if (run_dir / "run_meta.json").exists() else {}
    restore = json.loads((run_dir / "restore_check.json").read_text()) if (run_dir / "restore_check.json").exists() else {}
    eval_s = json.loads((run_dir / "eval/summary.json").read_text()) if (run_dir / "eval/summary.json").exists() else {}
    preflight = json.loads((run_dir / "preflight/preflight_report.json").read_text()) if (run_dir / "preflight/preflight_report.json").exists() else {}
    files = {}
    for p in sorted(gate_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc") and p.name != "gate42c_manifest.json":
            files[str(p.relative_to(gate_dir))] = {"sha256": sha(p), "size": p.stat().st_size}
    repo = Path("/home/kelly/WonderDuck_RL/wonderduck_rl")
    try:
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        branch = subprocess.check_output(["git", "-C", str(repo), "branch", "--show-current"], text=True).strip()
    except Exception:
        head = branch = ""
    test_log = gate_dir / "analysis/gate42c_tests.log"
    test_count = None
    test_suites = {}
    if test_log.exists():
        txt = test_log.read_text()
        import re
        cur = None
        for line in txt.splitlines():
            if line.startswith("=== ") and line.endswith(" ==="):
                cur = line[4:-4]
            m = re.search(r"(\d+) passed", line)
            if m:
                test_suites[cur or "unknown"] = int(m.group(1))
                test_count = (test_count or 0) + int(m.group(1))
    manifest = {
        "gate": "Gate 4.2C - first real PPO optimizer update 5-iteration smoke with Reward v1, telemetry, checkpoint restore and independent evaluation",
        "date": "2026-12-31",
        "project_directory": str(gate_dir),
        "run_dir": str(run_dir),
        "run_id": run_dir.name,
        "git_branch": branch,
        "head_commit": head,
        "base_git_commit_at_smoke_start": run_meta.get("git_commit"),
        "training_seed": 2001,
        "eval_seeds": [0, 1, 2],
        "num_envs": 64,
        "max_iterations": 5,
        "real_ppo_optimizer_updates": True,
        "ppo_update_calls": summary.get("ppo_update_calls"),
        "optimizer_step_calls": summary.get("optimizer_step_calls"),
        "actor_params_changed": summary.get("actor_params_changed"),
        "critic_params_changed": summary.get("critic_params_changed"),
        "final_checkpoint": summary.get("final_checkpoint"),
        "final_checkpoint_sha256": summary.get("final_checkpoint_sha256"),
        "checkpoint_restore_ok": restore.get("restore_ok"),
        "evaluation_all_complete_780": eval_s.get("all_complete_780"),
        "evaluation_all_pass_21": eval_s.get("all_pass_21"),
        "evaluation_seeds_separated": eval_s.get("seeds_separated"),
        "preflight_all_passed": preflight.get("all_passed"),
        "tests_passed_count_total": test_count,
        "tests_passed_by_suite": test_suites,
        "gate42c_own_tests_passed": test_suites.get("golden_rooster_stage2_rl_gate4_2c"),
        "tests_log": "analysis/gate42c_tests.log" if test_log.exists() else None,
        "required_deliverables": [
            "GATE42C_SMOKE_REPORT.md", "GATE42C_TRAINING_METRICS.csv", "GATE42C_REWARD_COMPONENTS.csv",
            "GATE42C_EVALUATION_REPORT.md", "GATE42C_RISK_REGISTER.md", "smoke_config.yaml",
            "stage1_config.yaml", "scripts/run_smoke.sh", "scripts/run_stage1.sh",
        ],
        "stage1_executed": False,
        "files_sha256": {k: v["sha256"] for k, v in files.items()},
        "files_size_bytes": {k: v["size"] for k, v in files.items()},
    }
    (gate_dir / "gate42c_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("GATE42C_MANIFEST_WRITTEN", len(files), "sha", sha(gate_dir / "gate42c_manifest.json"))


if __name__ == "__main__":
    main()
