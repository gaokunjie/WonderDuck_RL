#!/usr/bin/env python3
"""Gate 3 64-env vectorized env contract pre-test (2 steps only; not training/smoke)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import gate3_common as GC  # noqa: E402
from residual_vec_env import ResidualVectorEnv  # noqa: E402

OUT = WORK / "analysis/env_contract_64_summary.json"


def main():
    t0 = time.time()
    env = ResidualVectorEnv(
        num_envs=64, seed=1001, device="cuda:0", run_dir=WORK / "runs/env_contract_64"
    )
    init_s = time.time() - t0
    obs = env.get_observations()
    checks = {
        "num_envs_exactly_64": env.num_envs == 64,
        "actor_shape_64x59": tuple(obs["actor"].shape) == (64, 59),
        "critic_shape_64x78": tuple(obs["critic"].shape) == (64, 78),
        "action_dim_14": env.num_actions == 14,
        "max_episode_steps_780": env.max_episode_length == 780,
        "obs_finite": bool(torch.isfinite(obs["actor"]).all() and torch.isfinite(obs["critic"]).all()),
        "initial_phase_init_all": bool(torch.all(obs["actor"][:, 48:57].argmax(dim=1) == GC.PHASE_ID["init"])),
        "initial_last_residual_zero": bool(torch.all(obs["actor"][:, 34:48] == 0)),
    }
    times = []
    a = torch.zeros((64, 14), device=env.device)
    for i in range(2):
        t = time.time()
        obs, rew, done, ex = env.step(a)
        times.append(time.time() - t)
        checks[f"step{i+1}_shape_finite"] = bool(
            tuple(obs["actor"].shape) == (64, 59)
            and bool(torch.isfinite(obs["actor"]).all())
            and bool(torch.isfinite(rew).all())
            and bool((done == 0).all())
            and bool(torch.isfinite(ex["time_outs"].float()).all())
        )
        checks[f"step{i+1}_no_done_timeout_false"] = bool(not bool(done.any()) and not bool(ex["time_outs"].any()))
    checks["gpu_allocated_mib_ok"] = bool(torch.cuda.max_memory_allocated() / (1024 ** 2) < 15000)
    passed = all(checks.values())
    summary = {
        "gate3_env_contract_64": {
            "pass": bool(passed),
            "checks": checks,
            "init_time_s": init_s,
            "step_times_s": times,
            "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
            "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
            "note": "2-step 64-env shape/finite/contract pre-test only; no PPO, no training.",
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"ENV_CONTRACT_64_PASS={passed} out={OUT} init={init_s:.2f}s steps={times}")
    env.close()
    if not passed:
        print([k for k, v in checks.items() if not v])
        sys.exit(1)


if __name__ == "__main__":
    main()
