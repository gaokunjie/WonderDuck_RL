#!/usr/bin/env python3
"""Build Stage1 manifest (all Stage1 files + run/checkpoint/eval/frozen references)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--stage-dir", default=str(HERE))
    args = ap.parse_args()
    run_dir = Path(args.run_dir).resolve()
    stage_dir = Path(args.stage_dir).resolve()
    summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    run_meta = json.loads((run_dir / "run_meta.json").read_text()) if (run_dir / "run_meta.json").exists() else {}
    restore = json.loads((run_dir / "restore_check.json").read_text()) if (run_dir / "restore_check.json").exists() else {}
    preflight = json.loads((run_dir / "preflight/preflight_report.json").read_text()) if (run_dir / "preflight/preflight_report.json").exists() else {}
    files = {}
    for p in sorted(stage_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc") and p.name != "stage1_manifest.json":
            files[str(p.relative_to(stage_dir))] = {"sha256": sha(p), "size": p.stat().st_size}
    repo = Path("/home/kelly/WonderDuck_RL/wonderduck_rl")
    try:
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        branch = subprocess.check_output(["git", "-C", str(repo), "branch", "--show-current"], text=True).strip()
    except Exception:
        head = branch = ""
    test_log = stage_dir / "analysis/stage1_tests.log"
    test_suites = {}
    test_total = None
    if test_log.exists():
        cur = None
        for line in test_log.read_text().splitlines():
            if line.startswith("=== ") and line.endswith(" ==="):
                cur = line[4:-4]
            m = re.search(r"(\d+) passed", line)
            if m:
                test_suites[cur or "unknown"] = int(m.group(1))
                test_total = (test_total or 0) + int(m.group(1))
    eval_progress = []
    ep = stage_dir / "STAGE1_T15_PROGRESS.csv"
    if ep.exists():
        import csv
        eval_progress = list(csv.DictReader(open(ep)))
    ckpts = []
    for c in summary.get("checkpoints", []):
        p = Path(c["path"])
        ckpts.append({"iter": c.get("iter"), "path": c.get("path"), "sha256": sha(p) if p.exists() else None,
                      "ppo_update_calls": c.get("ppo_update_calls"), "optimizer_step_calls": c.get("optimizer_step_calls")})
    manifest = {
        "stage": "Stage 1 - authorized 250-iteration Residual PPO training (64 env, seed 2001, eval seeds 0/1/2)",
        "date": "2026-12-31",
        "stage_directory": str(stage_dir),
        "run_dir": str(run_dir),
        "run_id": run_dir.name,
        "git_branch": branch,
        "head_commit": head,
        "base_git_commit_at_stage1_start": run_meta.get("git_commit"),
        "config": run_meta.get("config"),
        "num_envs": 64,
        "training_seed": 2001,
        "eval_seeds": [0, 1, 2],
        "max_iterations": 250,
        "checkpoint_interval": 50,
        "eval_interval": 50,
        "status": summary.get("status"),
        "completed_iterations": summary.get("completed_iterations"),
        "ppo_update_calls": summary.get("ppo_update_calls"),
        "optimizer_step_calls": summary.get("optimizer_step_calls"),
        "expected_optimizer_step_calls": summary.get("expected_optimizer_step_calls_at_max"),
        "actor_params_changed": summary.get("actor_params_changed"),
        "critic_params_changed": summary.get("critic_params_changed"),
        "hard_stop": summary.get("hard_stop"),
        "hard_stop_reasons": summary.get("hard_stop_reasons"),
        "checkpoints": ckpts,
        "final_checkpoint": summary.get("final_checkpoint"),
        "final_checkpoint_sha256": summary.get("final_checkpoint_sha256"),
        "checkpoint_restore_ok": restore.get("restore_ok"),
        "preflight_all_passed": preflight.get("all_passed"),
        "eval_progress_rows": len(eval_progress),
        "eval_iterations": sorted(set(
            int(float(r["eval_iteration"])) for r in eval_progress
            if r.get("eval_iteration") not in (None, "", "None", "NA")
        )),
        "eval_progress_error_rows": [r for r in eval_progress if r.get("seed") in (None, "ALL", "NA")],
        "T15_pass_seed_summary": [
            {"eval_iteration": r.get("eval_iteration"), "seed": r.get("seed"), "T15_mean": r.get("T15_mean"),
             "single_step_peak": r.get("single_step_peak"), "rolling_10step_peak": r.get("rolling_10step_peak"),
             "pass_21_checks": r.get("pass_21_checks"), "complete_780": r.get("complete_780"),
             "T15_pass_seed": r.get("T15_pass_seed")}
            for r in eval_progress if r.get("seed") not in (None, "ALL", "NA")
        ],
        "tests_passed_total": test_total,
        "tests_passed_by_suite": test_suites,
        "stage2_executed": False,
        "required_deliverables": [
            "STAGE1_TRAINING_REPORT.md", "STAGE1_EVALUATION_REPORT.md",
            "STAGE1_TRAINING_METRICS.csv", "STAGE1_REWARD_COMPONENTS.csv",
            "STAGE1_T15_PROGRESS.csv", "STAGE1_RISK_REGISTER.md",
        ],
        "files_sha256": {k: v["sha256"] for k, v in files.items()},
        "files_size_bytes": {k: v["size"] for k, v in files.items()},
    }
    (stage_dir / "stage1_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("STAGE1_MANIFEST_WRITTEN", len(files), "sha", sha(stage_dir / "stage1_manifest.json"))


if __name__ == "__main__":
    main()
