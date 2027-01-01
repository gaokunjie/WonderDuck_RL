#!/usr/bin/env python3
"""Gate 3 auto-reset / terminated-vs-truncated / 780-timeout / last_residual tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import gate3_common as GC  # noqa: E402
from residual_vec_env import ResidualVectorEnv  # noqa: E402

OUT = WORK / "analysis/auto_reset_test_summary.json"


def main():
    tests = {}
    env = ResidualVectorEnv(
        num_envs=3, seed=1001, device="cuda:0", run_dir=WORK / "runs/auto_reset_env"
    )
    obs0 = env.get_observations()
    tests["initial_contract"] = {
        "pass": bool(
            env.num_envs == 3
            and tuple(obs0["actor"].shape) == (3, 59)
            and tuple(obs0["critic"].shape) == (3, 78)
            and env.num_actions == 14
            and env.max_episode_length == 780
            and torch.all(env.episode_step == 0)
            and torch.all(env.controller.step_idx == 0)
            and torch.all(env.last_residual == 0)
            and torch.allclose(obs0["actor"][:, 34:48], torch.zeros(3, 14, device=env.device))
            and torch.all(obs0["actor"][:, 48:57].argmax(dim=1) == GC.PHASE_ID["init"])
        ),
        "actor_shape": list(obs0["actor"].shape),
        "critic_shape": list(obs0["critic"].shape),
        "phase_init_onehot": True,
    }

    # 20 normal steps with a nonzero small residual (action clip path)
    res = torch.full((3, 14), 0.25, device=env.device)
    for _ in range(20):
        obs, rew, done, extras = env.step(res)
        assert bool((done == 0).all())
    tests["normal_steps_and_last_residual_obs"] = {
        "pass": bool(
            torch.all(env.controller.step_idx == 20)
            and torch.all(env.episode_step == 20)
            and torch.allclose(env.last_residual, torch.full((3, 14), 0.25, device=env.device))
            and torch.allclose(obs["actor"][:, 34:48], torch.full((3, 14), 0.25, device=env.device))
            and torch.all(env.controller.int_err.abs().sum(dim=1) > 0)
        ),
        "step_idx": env.controller.step_idx.tolist(),
        "episode_step": env.episode_step.tolist(),
        "last_residual_nonzero": True,
    }

    # ---- Desynchronize: env0 safety termination (soft limit violation), env1 timeout, env2 unaffected ----
    # First snapshot non-done env2 controller state and episode step.
    snap_step2 = int(env.controller.step_idx[2].item())
    snap_int2 = env.controller.int_err[2].detach().clone()
    snap_ep2 = int(env.episode_step[2].item())
    # Make env0 actual joint soft-violating before stepping.
    entity_names = env.entity_names
    j_lhr = entity_names.index("left_hip_roll")
    q = env.robot.data.joint_pos.clone()
    q[0, j_lhr] = 0.44  # soft_hi=0.3962 rad -> soft margin < 0.03
    env.robot.data.write_joint_position(q[[0]], env_ids=torch.tensor([0], dtype=torch.long, device=env.device))
    env.env.scene.write_data_to_sim()
    env.env.sim.forward()
    env.env.sim.sense()
    # env1 forced to its 780th step.
    env.episode_step[1] = 779
    # Step all with zero residual.
    zero = torch.zeros((3, 14), device=env.device)
    obs, rew, done, extras = env.step(zero)
    ti = extras["time_outs"].detach().cpu().tolist()
    dn = done.detach().cpu().tolist()
    reasons = env.last_termination_reasons
    check = {
        "env0_safety_terminated": bool(dn[0] == 1 and ti[0] is False and len(reasons[0]) > 0
                                       and "time_out_780" not in reasons[0]
                                       and ("soft_margin_lt_0p03rad" in reasons[0] or "physical_joint_limit_violation" in reasons[0])),
        "env1_timeout_not_safety": bool(dn[1] == 1 and ti[1] is True and reasons[1] == ["time_out_780"]),
        "env2_not_done": bool(dn[2] == 0 and ti[2] is False and reasons[2] == []),
        "env0_reset_clean": bool(
            int(env.episode_step[0]) == 0 and int(env.controller.step_idx[0]) == 0
            and torch.all(env.last_residual[0] == 0)
            and torch.all(obs["actor"][0, 34:48] == 0)
            and int(obs["actor"][0, 48:57].argmax().item()) == GC.PHASE_ID["init"]
        ),
        "env1_reset_clean": bool(
            int(env.episode_step[1]) == 0 and int(env.controller.step_idx[1]) == 0
            and torch.all(env.last_residual[1] == 0)
            and torch.all(obs["actor"][1, 34:48] == 0)
        ),
        "env2_untouched_by_resets": bool(
            int(env.episode_step[2]) == snap_ep2 + 1
            and int(env.controller.step_idx[2]) == snap_step2 + 1
            and torch.allclose(env.last_residual[2], torch.zeros(14, device=env.device))
            and not torch.equal(env.controller.int_err[2], snap_int2)
        ),
        "completed_episode_records": bool(
            len(env.completed_episodes) == 2
            and any(e["env_id"] == 0 and e["terminated"] and not e["time_out"] for e in env.completed_episodes)
            and any(e["env_id"] == 1 and e["time_out"] and not e["terminated"] and e["episode_length"] == 780 for e in env.completed_episodes)
        ),
    }
    tests["desynchronized_safety_vs_timeout_reset"] = {
        "pass": all(check.values()),
        "checks": check,
        "done": dn,
        "time_outs": ti,
        "reasons": reasons,
        "completed_episodes": env.completed_episodes,
    }

    # Direct reset subset isolation: snapshot other env physical/controller rows, reset env0 only.
    q_before = env.env.sim.data.qpos.detach().clone()
    qv_before = env.env.sim.data.qvel.detach().clone()
    ctr_before = {
        "step_idx": env.controller.step_idx.clone(),
        "int_err": env.controller.int_err.clone(),
        "applied_prev": env.controller.applied_prev.clone(),
        "anchor_valid": env.controller.anchor_valid.clone(),
        "ar_valid": env.controller.ar_valid.clone(),
    }
    last_before = env.last_residual.clone()
    env._reset_envs(torch.tensor([0], dtype=torch.long, device=env.device), env._measure_current)
    untouched_q = bool(torch.equal(q_before[[1, 2]], env.env.sim.data.qpos[[1, 2]].detach())
                       and torch.equal(qv_before[[1, 2]], env.env.sim.data.qvel[[1, 2]].detach()))
    untouched_ctrl = all(torch.equal(ctr_before[k][[1, 2]], getattr(env.controller, k)[[1, 2]]) for k in ctr_before)
    untouched_last = bool(torch.equal(last_before[[1, 2]], env.last_residual[[1, 2]]))
    untouched = bool(untouched_q and untouched_ctrl and untouched_last)
    tests["reset_subset_does_not_mutate_other_env_measurements"] = {
        "pass": bool(untouched and int(env.controller.step_idx[0]) == 0 and int(env.episode_step[0]) == 0),
        "untouched_env1_env2_rows": bool(untouched),
        "qpos_qvel_unchanged": untouched_q,
        "controller_state_unchanged": untouched_ctrl,
        "last_residual_unchanged": untouched_last,
    }

    # ---- Natural full 780-step timeout on all envs ----
    env.reset()
    n_seen_done = {1: 0, 2: 0, 3: 0}
    last_done = None
    last_extras = None
    last_obs = None
    for step in range(1, 781):
        last_obs, rew, done, last_extras = env.step(zero)
        last_done = done
        if step < 780:
            if bool((done != 0).any()):
                raise RuntimeError(f"unexpected early done at step {step}: {done.tolist()} reasons={env.last_termination_reasons}")
        n_seen_done[3] = int(done.sum().item())
    eps = env.pop_completed_episodes()
    natural = {
        "done_at_780_all": bool(torch.all(last_done == 1)),
        "time_outs_true_all": bool(torch.all(last_extras["time_outs"])),
        "no_safety_termination": bool(all(r == ["time_out_780"] for r in env.last_termination_reasons)),
        "post_timeout_reset_clean": bool(
            torch.all(env.episode_step == 0)
            and torch.all(env.controller.step_idx == 0)
            and torch.all(env.last_residual == 0)
            and torch.allclose(last_obs["actor"][:, 34:48], torch.zeros(3, 14, device=env.device))
            and torch.all(last_obs["actor"][:, 48:57].argmax(dim=1) == GC.PHASE_ID["init"])
        ),
        "completed_3_episodes_len780_timeout": bool(
            len(eps) == 3 and all(e["episode_length"] == 780 and e["time_out"] and not e["terminated"] for e in eps)
        ),
        "completed_episode_count": len(eps),
    }
    natural["pass"] = all(bool(v) for k, v in natural.items() if k not in ("completed_episode_count",))
    tests["natural_780_step_timeout_all_envs"] = natural

    passed = all(v["pass"] for v in tests.values())
    summary = {
        "gate3_env_auto_reset_tests": {
            "pass": bool(passed),
            "envs_tested": 3,
            "timeout_steps": 780,
            "tests": tests,
            "note": "Terminated safety vs truncated timeout handled separately; extras['time_outs'] is True only for truncated; all done envs reset independently and last_residual cleared only for done envs; normal 780 timeout does not count as fall/safety termination.",
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"ENV_AUTO_RESET_TESTS_PASS={passed} out={OUT}")
    env.close()
    if not passed:
        print("FAILED:", [k for k, v in tests.items() if not v["pass"]])
        sys.exit(1)


if __name__ == "__main__":
    main()
