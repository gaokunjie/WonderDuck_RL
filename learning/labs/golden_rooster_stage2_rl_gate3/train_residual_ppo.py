#!/usr/bin/env python3
"""Gate 3 smoke-only Residual PPO CLI.

Strict guard: only num_envs=64 and 5-20 PPO iterations are allowed via this
entry point. No 256/512/large training, no Phase2, no robot.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate3_common as GC  # noqa: E402
from residual_trainer import ResidualPPOTrainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--save-interval", type=int, default=5)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--smoke", action="store_true", default=True)
    args = ap.parse_args()
    # Explicitly refuse non-smoke scale in this Gate 3 CLI.
    if int(args.num_envs) != 64:
        raise SystemExit("Gate3 CLI only permits smoke num_envs=64 (explicit; no auto env count)")
    if not (5 <= int(args.iterations) <= 20):
        raise SystemExit("Gate3 CLI only permits 5-20 PPO iterations for smoke test")
    if int(args.seed) in (0, 1, 2):
        raise SystemExit("training seed must not be an eval seed (0/1/2)")
    cfg = copy.deepcopy(GC.PPO_DEFAULT_CONFIG)
    cfg["num_envs"] = int(args.num_envs)
    cfg["seed"] = int(args.seed)
    cfg["save_interval"] = int(args.save_interval)
    cfg["max_iterations"] = int(args.iterations)
    run_id = args.run_id or f"smoke_gate3_64env_{args.iterations}it_seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = HERE / "runs" / run_id
    if run_dir.exists():
        raise SystemExit(f"run_id already exists; refusing to overwrite historical run: {run_dir}")
    trainer = None
    try:
        trainer = ResidualPPOTrainer(cfg, device=args.device, run_dir=run_dir, run_id=run_id, create_run_dir=True)
        print("CONFIG", json.dumps(trainer.audit, ensure_ascii=False), flush=True)
        summary = trainer.train(int(args.iterations), save_interval=int(args.save_interval), save_final=True, smoke_mode=True)
        print("SMOKE_OK", json.dumps({"run_id": run_id, "run_dir": str(run_dir), "final_iteration": summary["final_iteration"], "total_time_s": summary["resources"]["total_time_s"]}, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        failure = {
            "status": "failed",
            "run_id": run_id,
            "run_dir": str(run_dir),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "timestamp": datetime.now().isoformat(),
        }
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "failure.json").write_text(json.dumps(failure, indent=2, ensure_ascii=False))
        except Exception:
            pass
        print("SMOKE_FAILED", json.dumps(failure, ensure_ascii=False), flush=True)
        raise


if __name__ == "__main__":
    sys.exit(main())
