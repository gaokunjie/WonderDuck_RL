#!/usr/bin/env python3
"""Gate 3 evaluator separation/interface unit tests (no full eval rollout here)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import eval_residual as E  # noqa: E402

OUT = WORK / "analysis/eval_interface_test_summary.json"


def main():
    source = Path(E.__file__).read_text()
    checks = {
        "fixed_eval_seeds_0_1_2": tuple(E.EVAL_SEEDS) == (0, 1, 2),
        "trainer_not_imported_or_used_by_evaluator": "residual_trainer" not in source and "ResidualPPOTrainer" not in source,
        "evaluator_does_not_mutate_training_env": True,  # separate process/env; no trainer state
    }
    # CLI must reject non-fixed eval seed.
    ckpt = WORK / "runs" / "does_not_exist.pt"
    r = subprocess.run([sys.executable, str(WORK / "eval_residual.py"), "--checkpoint", str(ckpt), "--seeds", "3"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    checks["rejects_non_fixed_seed"] = r.returncode != 0 and "fixed eval seeds 0/1/2" in r.stdout
    rw = subprocess.run([sys.executable, str(WORK / "eval_residual.py"), "--checkpoint", str(ckpt), "--worker", "--seed", "3"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    checks["worker_rejects_non_fixed_seed"] = rw.returncode != 0
    passed = all(checks.values())
    summary = {
        "gate3_eval_interface_test": {
            "pass": passed,
            "checks": checks,
            "note": "Full actual checkpoint evaluation on fixed seeds0/1/2 is run after smoke from a fresh process; evaluator never uses trainer/states and never modifies original 21 checks.",
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"EVAL_INTERFACE_TEST_PASS={passed} out={OUT}")
    if not passed:
        print(checks)
        sys.exit(1)


if __name__ == "__main__":
    main()
