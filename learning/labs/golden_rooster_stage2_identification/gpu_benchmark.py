#!/usr/bin/env python3
"""Small-scale throughput benchmark: CPU 1 env vs GPU 1 env vs GPU N envs.

Uses the same isolated WonderDuck stand stack as L-M0/L-M1a
(sf.build_smoke_cfg: 1 fixed-friction ground-contact env per copy; here only
num_envs is varied). Measures raw ManagerBasedRlEnv.step throughput with zero
actions (includes mjlab env manager observation/reward/termination pipeline,
no custom Python measurement), plus init/reset times, peak GPU memory.
"""
from __future__ import annotations
import os, sys, json, time, argparse, gc, math
from pathlib import Path
from datetime import datetime
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SF_DIR = ROOT / "learning/labs/stage6_stance_left_feasibility"
sys.path.insert(0, str(SF_DIR))
import stance_feasibility as sf


def bench_one(num_envs, device, steps=60, warmup=10, seed=0):
    out = {"num_envs": int(num_envs), "device": device, "requested_steps": int(steps)}
    t0 = time.perf_counter()
    try:
        cfg, meta = sf.build_smoke_cfg(int(num_envs), seed, friction=1.0)
        env = sf.ManagerBasedRlEnv(cfg=cfg, device=device)
    except Exception as e:
        out["error"] = repr(e)
        return out
    out["init_s"] = round(time.perf_counter() - t0, 3)
    try:
        if "cuda" in str(device):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        action = torch.zeros((int(num_envs), 14), dtype=torch.float32, device=device)
        t_reset = time.perf_counter()
        env.reset()
        if "cuda" in str(device):
            torch.cuda.synchronize()
        out["reset_s"] = round(time.perf_counter() - t_reset, 4)
        # warmup
        for _ in range(warmup):
            env.step(action)
        if "cuda" in str(device):
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(steps):
            env.step(action)
        if "cuda" in str(device):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t
        out["elapsed_s"] = round(dt, 4)
        out["ms_per_control_step"] = round(dt / steps * 1000.0, 4)
        out["control_steps_per_s"] = round(steps / dt, 2)
        out["env_steps_per_s"] = round(steps * num_envs / dt, 1)
        out["physics_substeps_per_s"] = round(steps * num_envs * 4 / dt, 1)
        if "cuda" in str(device):
            out["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            out["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
        out["device_count"] = torch.cuda.device_count()
    except Exception as e:
        out["step_error"] = repr(e)
    try:
        del env
    except Exception:
        pass
    gc.collect()
    if "cuda" in str(device):
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="")
    args = ap.parse_args()
    run_dir = Path(args.out_dir).resolve() if args.out_dir else HERE / "runs" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_gpu_bench"
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)
    configs = [("cpu", 1), ("cuda:0", 1), ("cuda:0", 64), ("cuda:0", 256), ("cuda:0", 1024)]
    results = {"meta": {"date": datetime.now().isoformat(timespec="seconds"), "script": str(Path(__file__).resolve()),
                        "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                        "gpu_mem_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 2**20, 1) if torch.cuda.is_available() else None},
               "runs": []}
    for dev, n in configs:
        r = bench_one(n, dev)
        results["runs"].append(r)
        print(json.dumps(r, ensure_ascii=False))
    # optional large batch if memory allows; wrap safely
    r4096 = bench_one(4096, "cuda:0", steps=30, warmup=5)
    results["runs"].append(r4096)
    print(json.dumps(r4096, ensure_ascii=False))
    # derived single-env speedups
    by = {(r.get("device"), r.get("num_envs")): r for r in results["runs"]}
    g1 = by.get(("cuda:0", 1), {})
    c1 = by.get(("cpu", 1), {})
    for key, r in by.items():
        if r.get("control_steps_per_s") and g1.get("control_steps_per_s"):
            r["speedup_vs_gpu1"] = round(r["control_steps_per_s"] / g1["control_steps_per_s"], 2)
            r["env_step_speedup_vs_gpu1"] = round(r["env_steps_per_s"] / g1["env_steps_per_s"], 2)
        if c1.get("control_steps_per_s") and r.get("control_steps_per_s"):
            r["speedup_vs_cpu1"] = round(r["control_steps_per_s"] / c1["control_steps_per_s"], 2)
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("wrote", run_dir / "results.json")


if __name__ == "__main__":
    main()
