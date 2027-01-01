#!/usr/bin/env python3
"""Gate 3 rsl_rl timeout bootstrap protocol unit test (real PPO.process_env_step)."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import gate3_common as GC  # noqa: E402
from residual_trainer import ResidualPPOTrainer  # noqa: E402

OUT = WORK / "analysis/timeout_bootstrap_summary.json"


def main():
    cfg = json.loads(json.dumps(GC.PPO_DEFAULT_CONFIG))
    cfg["num_envs"] = 2
    cfg["num_steps_per_env"] = 4
    cfg["seed"] = 1001
    run_dir = WORK / "runs" / f"pretest_timeout_bootstrap_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    trainer = ResidualPPOTrainer(cfg, device="cuda:0", run_dir=run_dir, run_id="timeout_bootstrap", create_run_dir=True)
    alg = trainer.alg
    obs = trainer.env.get_observations().to(trainer.device)
    with torch.inference_mode():
        alg.act(obs)
    # Synthetic current values: env0 timeout (should bootstrap gamma*V), env1 safety-terminated (no bootstrap).
    alg.transition.values = torch.tensor([[2.0], [3.0]], dtype=torch.float32, device=trainer.device)
    rewards = torch.tensor([0.5, 0.5], dtype=torch.float32, device=trainer.device)
    dones = torch.tensor([1, 1], dtype=torch.long, device=trainer.device)
    extras = {"time_outs": torch.tensor([True, False], dtype=torch.bool, device=trainer.device)}
    alg.process_env_step(obs, rewards, dones, extras)
    stored = alg.storage.rewards[0, :, 0].detach().cpu()
    gamma = float(cfg["algorithm"]["gamma"])
    expected_timeout = 0.5 + gamma * 2.0
    expected_safety = 0.5
    checks = {
        "timeout_row_bootstrapped": bool(abs(float(stored[0]) - expected_timeout) < 1e-6),
        "safety_row_not_bootstrapped": bool(abs(float(stored[1]) - expected_safety) < 1e-6),
        "dones_stored_both_done": bool(torch.all(alg.storage.dones[0].squeeze(-1).cpu() == 1)),
        "timeouts_flag_distinguishes_rows": bool(extras["time_outs"].tolist() == [True, False]),
        "stored_rewards": stored.tolist(),
        "expected": [expected_timeout, expected_safety],
        "gamma": gamma,
    }
    passed = all(v for k, v in checks.items() if isinstance(v, bool))
    summary = {
        "gate3_timeout_bootstrap_test": {
            "pass": bool(passed),
            "checks": checks,
            "note": "Uses real rsl_rl 5.0.1 PPO.process_env_step: extras['time_outs']=True adds gamma*transition.values for timeout only; safety termination (dones=1, time_out=False) receives no timeout bootstrap.",
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"TIMEOUT_BOOTSTRAP_TEST_PASS={passed} out={OUT}")
    trainer.close()
    if not passed:
        print(checks)
        sys.exit(1)


if __name__ == "__main__":
    main()
