#!/usr/bin/env python3
"""Gate 2 composition smoke (1 env, 3 control steps; not PPO/training)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import env_utils as EU  # noqa: E402
import residual_env_interface as IF  # noqa: E402
import residual_controller as RC  # noqa: E402
import terminations as T  # noqa: E402

OUT = WORK / "analysis/env_interface_smoke.json"


def main():
    args = EU.make_args(seed=0)
    ref = RC.build_adj6_reference(args)
    run_dir = WORK / "runs/interface_smoke_env"
    env, robot, geom, meta = EU.build_env(1, 0, args, run_dir)
    ent = EU.sf._entity_joint_order(env, robot)
    hr, hj = EU.make_home_state(ref, ent, 1)
    env.reset(seed=0)
    EU.sf._write_states(env, robot, hr, hj)
    cur = EU.sf._measure(env, robot, geom, prev_com=None)
    iface = IF.ResidualEnvInterface(env, args, ref=ref)
    _lpoly, lh = EU.left_support_hull(ref)
    cur = EU.with_left_com_margin_mm(cur, lh)
    init_left = cur["left_site_pos"][0].detach().cpu().numpy().copy()
    init_right = cur["right_site_pos"][0].detach().cpu().numpy().copy()

    def annotate(m):
        m = EU.with_left_com_margin_mm(m, lh)
        ls = m["left_site_pos"][0].detach().cpu().numpy()
        rs = m["right_site_pos"][0].detach().cpu().numpy()
        m["lslip_mm"] = torch.tensor([float(np.linalg.norm(ls[:2] - init_left[:2]) * 1000.0)], dtype=torch.float32, device=env.device)
        m["rslip_mm"] = torch.tensor([float(np.linalg.norm(rs[:2] - init_right[:2]) * 1000.0)], dtype=torch.float32, device=env.device)
        return m

    cur = annotate(cur)
    checks = {}
    obs0 = iface.actor_observation(cur)
    crit0 = iface.critic_observation(cur)
    checks["actor_shape_59"] = tuple(obs0.shape) == (1, 59)
    checks["critic_shape_78"] = tuple(crit0.shape) == (1, 78)
    checks["actor_finite"] = bool(torch.isfinite(obs0).all())
    checks["critic_finite"] = bool(torch.isfinite(crit0).all())
    checks["phase_init_one_hot"] = float(obs0[0, 48]) == 1.0 and float(obs0[0, 49:57].sum()) == 0.0
    checks["last_residual_initial_zero"] = bool(torch.equal(obs0[0, 34:48], torch.zeros(14, device=obs0.device)))
    # 3 actual control steps, one nonzero small residual
    residual_schedule = [None, torch.full((1, 14), 0.25), None]
    actions_finite = True
    all_safe = True
    prev = cur
    for step_idx, res in enumerate(residual_schedule, start=1):
        obs = iface.actor_observation(prev)
        out = iface.compute_action(prev, res)
        actions_finite &= bool(torch.isfinite(out["raw_action"]).all())
        env.step(out["raw_action"])
        nxt = annotate(EU.sf._measure(env, robot, geom, prev_com=prev["com"]))
        term = T.evaluate_terminations(nxt, phase_ids=out["phase_id"], step=step_idx, prev_measure=prev)
        all_safe &= bool(not term["safety_terminated"][0] and not term["time_out"][0])
        # after nonzero residual at step2, last_residual obs field should be executed clipped u
        if step_idx == 2:
            decoded = iface.actor_observation(
                IF.augment_measurement_for_gate2(env, robot, nxt)
            )
            checks["last_residual_after_nonzero"] = bool(
                torch.allclose(decoded[0, 34:48], torch.full((14,), 0.25, device=decoded.device))
            )
        prev = nxt
    checks["three_steps_actions_finite"] = bool(actions_finite)
    checks["three_steps_no_safety_or_timeout"] = bool(all_safe)
    passed = all(checks.values())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "gate2_env_interface_smoke": {
            "pass": passed,
            "checks": checks,
            "note": "Single env, 3 control steps composition smoke only; no PPO, no training, no 64-env smoke.",
        }
    }, indent=2, ensure_ascii=False))
    print(f"ENV_INTERFACE_SMOKE_PASS={passed} out={OUT}")
    if not passed:
        print([k for k, v in checks.items() if not v])
        sys.exit(1)


if __name__ == "__main__":
    main()
