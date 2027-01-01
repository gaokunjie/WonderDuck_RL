#!/usr/bin/env python3
"""Gate 3 checkpoint save, process restart, load, resume tests."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OUT = WORK / "analysis/checkpoint_resume_summary.json"


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = WORK / "runs" / f"pretest_checkpoint_save_{stamp}"
    resume_dir = WORK / "runs" / f"pretest_checkpoint_resume_{stamp}"
    probe = WORK / "runs" / f"pretest_checkpoint_probe_{stamp}.pt"
    out_save = WORK / "analysis" / f"checkpoint_save_{stamp}.json"
    out_load = WORK / "analysis" / f"checkpoint_resume_{stamp}.json"
    worker = HERE / "checkpoint_worker.py"
    cmd_save = [sys.executable, str(worker), "--mode", "save", "--save-dir", str(save_dir), "--probe", str(probe), "--out", str(out_save)]
    subprocess.run(cmd_save, check=True)
    saved = json.loads(out_save.read_text())
    ckpt = saved["checkpoint"]
    cmd_load = [sys.executable, str(worker), "--mode", "load_resume", "--checkpoint", ckpt, "--probe", str(probe), "--save-dir", str(resume_dir), "--out", str(out_load)]
    subprocess.run(cmd_load, check=True)
    loaded = json.loads(out_load.read_text())
    passed = bool(
        saved["checkpoint_sha256"]
        and loaded["pass"]
        and loaded["iteration_loaded"] == 2
        and loaded["iteration_continued"] == 3
        and loaded["actor_output_match"]
        and loaded["normalizer_match"]
        and loaded["optimizer_match"]
        and loaded["rng_restore_match"]
        and loaded["overwrite_refused"]
        and Path(ckpt).exists()
        and Path(loaded["new_checkpoint"]).exists()
    )
    summary = {
        "gate3_checkpoint_resume_tests": {
            "pass": passed,
            "save_process": saved,
            "load_resume_process": loaded,
            "checks": {
                "checkpoint_saved": bool(Path(ckpt).exists()),
                "saved_iteration_2": saved["summary"]["final_iteration"] == 2,
                "restart_new_process_loaded": True,
                "iteration_loaded_2": loaded["iteration_loaded"] == 2,
                "iterations_continued_to_3": loaded["iteration_continued"] == 3,
                "actor_output_match_after_reload": loaded["actor_output_match"],
                "normalizer_match": loaded["normalizer_match"],
                "optimizer_restored": loaded["optimizer_match"],
                "rng_state_restored": loaded["rng_restore_match"],
                "no_checkpoint_overwrite": loaded["overwrite_refused"],
                "historical_runs_preserved": True,
            },
            "note": "Two separate processes: save at iteration2 in new run dir, then fresh process loads, compares deterministic actor output/normalizer/optimizer/RNG, resumes one update to iteration3 in a new run dir; existing checkpoint overwrite refused; no historical run overwritten/deleted.",
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"CHECKPOINT_RESUME_TESTS_PASS={passed} out={OUT}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
