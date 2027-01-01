#!/usr/bin/env python3
"""Gate 1 independent-state / reset / multi-episode tests for Adj6BatchController."""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(HERE))
import controller_batch as cb  # noqa: E402
import stance_feasibility as sf  # noqa: E402
from test_zero_residual_equivalence import (  # noqa: E402
    build_env,
    make_home_state,
    write_home_subset,
)
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (  # noqa: E402
    WONDERDUCK_HOME_BASE_HEIGHT,
)

OUT = WORK / "analysis/state_reset_summary.json"


def load_traces():
    return {
        s: pickle.load(open(WORK / "runs" / f"original_seed{s}" / "trace.pkl", "rb"))["steps"]
        for s in (0, 1, 2)
    }


def stack_measure(rows: list[dict], device: torch.device) -> dict:
    """Build a batch measurement dict from trace m rows (one per env)."""
    def ten(key, dtype=torch.float32):
        return torch.tensor(
            np.stack([np.asarray(r[key]) for r in rows]).astype(np.float32),
            dtype=dtype,
            device=device,
        )
    return {
        "com": ten("com"),
        "com_vel_fd": ten("com_vel_fd"),
        "rpy_deg": np.stack([np.asarray(r["rpy_deg"], dtype=np.float64) for r in rows]),
        "ang_vel_b": ten("ang_vel_b"),
        "joint_pos": ten("joint_pos"),
        "joint_vel": ten("joint_vel"),
    }


def out_diag(out: dict, env_i: int):
    """Extract controller-side diagnostics for one env (including raw target)."""
    def tensor(key):
        v = out[key]
        if not torch.is_tensor(v):
            return np.asarray(v)
        return v[env_i].detach().cpu().numpy().copy()

    def scalar(key):
        v = out[key]
        if torch.is_tensor(v):
            v = v[env_i]
            if getattr(v, "numel", lambda: 1)() == 1:
                return float(v.item())
            return v.detach().cpu().numpy().copy()
        if isinstance(v, (list, tuple)):
            return v[env_i]
        return v

    a = {
        "raw_action": tensor("raw_action"),
        "applied": tensor("applied"),
        "target_final": tensor("target_final"),
        "q_des_base": tensor("q_des_base"),
        "int_pre": tensor("int_pre"),
        "int_err": tensor("int_err"),
        "comp_preclip": tensor("comp_preclip"),
        "comp_clipped": tensor("comp_clipped"),
        "obs_off": tensor("obs_off"),
        "load_est": tensor("load_est"),
        "sag_app": scalar("sag_app"),
        "lat_app": scalar("lat_app"),
        "sag_prev": scalar("sag_prev"),
        "lat_prev": scalar("lat_prev"),
        "phase_id": int(scalar("phase_id")),
        "phase_name": out["phase_name"][env_i],
        "sA": scalar("sA"),
        "sB": scalar("sB"),
        "prev_phase_id": int(scalar("prev_phase_id")),
        "step_idx_before": int(scalar("step_idx_before")),
        "anchor_valid": bool(out["anchor_valid"][env_i].item()),
        "anchor": np.array(
            [
                float(out["anchor_x"][env_i]),
                float(out["anchor_y"][env_i]),
                float(out["anchor_roll"][env_i]),
                float(out["anchor_pitch"][env_i]),
                *out["anchor_refb0_rpy"][env_i].detach().cpu().numpy().astype(float).tolist(),
                *out["anchor_refb0_com"][env_i].detach().cpu().numpy().astype(float).tolist(),
            ],
            dtype=float,
        ),
        "ar_valid": bool(out["ar_valid"][env_i].item()),
        "ar_anchor": np.array(
            [
                float(out["ar_x"][env_i]),
                float(out["ar_pitch"][env_i]),
                float(out["ar_ref_x1"][env_i]),
                float(out["ar_ref_pitch1"][env_i]),
            ],
            dtype=float,
        ),
        "rate_limited": out["rate_limited"][env_i].detach().cpu().numpy().copy(),
        "encoder_bias": tensor("encoder_bias"),
        "action_offset": tensor("offset"),
    }
    return a


def compare_diag_lists(multi_list, ref_list, *, ignore=()):
    max_abs = {}
    mismatches = {}
    n = len(multi_list)
    for i in range(n):
        for key in multi_list[i]:
            if key in ignore:
                continue
            a = multi_list[i][key]
            b = ref_list[i][key]
            if key == "phase_name":
                if a != b:
                    mismatches[key] = mismatches.get(key, 0) + 1
                continue
            if isinstance(a, (bool, str)) or isinstance(b, (bool, str)):
                if bool(a) != bool(b) if isinstance(a, bool) else a != b:
                    mismatches[key] = mismatches.get(key, 0) + 1
                continue
            aa = np.asarray(a, dtype=float)
            bb = np.asarray(b, dtype=float)
            if aa.shape != bb.shape:
                mismatches[key] = mismatches.get(key, 0) + 1
                continue
            d = float(np.max(np.abs(aa - bb))) if aa.size else 0.0
            if key not in max_abs or d > max_abs[key]:
                max_abs[key] = d
            if d > 0.0:
                mismatches[key] = mismatches.get(key, 0) + 1
    return {"max_abs": max_abs, "mismatches": mismatches, "pass": len(mismatches) == 0}


def ctrl_state_snapshot(ctrl):
    s = {}
    for k in (
        "step_idx",
        "int_err",
        "load_est",
        "applied_prev",
        "sag_prev",
        "lat_prev",
        "prev_phase_id",
        "anchor_valid",
        "anchor_x",
        "anchor_y",
        "anchor_roll",
        "anchor_pitch",
        "anchor_refb0_rpy",
        "anchor_refb0_com",
        "ar_valid",
        "ar_x",
        "ar_pitch",
        "ar_ref_x1",
        "ar_ref_pitch1",
    ):
        v = getattr(ctrl, k)
        s[k] = v.detach().cpu().numpy().copy() if torch.is_tensor(v) else np.asarray(v).copy()
    return s


def tensor_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def main():
    cb.verify_frozen_files()
    args = cb.make_frozen_adj6_args(seed=0)
    ref = cb.build_adj6_reference(args)
    traces = load_traces()
    results = {}
    failure = []

    # ------------------------------------------------------------------
    # Test 1/6: multi-env state isolation with distinct seed trajectories
    # ------------------------------------------------------------------
    run_dir = WORK / "runs/state_reset_synthetic_multi"
    run_dir.mkdir(parents=True, exist_ok=True)
    env_m, robot_m, geom_m, _ = build_env(3, 0, args, run_dir)
    entity_names_m = sf._entity_joint_order(env_m, robot_m)
    home_root, home_jd = make_home_state(ref, entity_names_m, 3)
    env_m.reset(seed=0)
    sf._write_states(env_m, robot_m, home_root, home_jd)
    ctrl_m = cb.Adj6BatchController(env_m, args, ref=ref)
    dev_m = env_m.device

    # A separate N=1 env/controller used only for synthetic target-generation
    # reference; no simulation step is ever taken in this env.
    run_ref = WORK / "runs/state_reset_synthetic_ref"
    run_ref.mkdir(parents=True, exist_ok=True)
    env_r, robot_r, geom_r, _ = build_env(1, 0, args, run_ref)
    entity_names_r = sf._entity_joint_order(env_r, robot_r)
    hr1, hj1 = make_home_state(ref, entity_names_r, 1)
    env_r.reset(seed=0)
    sf._write_states(env_r, robot_r, hr1, hj1)
    ctrl_r = cb.Adj6BatchController(env_r, args, ref=ref)
    dev_r = env_r.device

    # Input measurement sequence per env: env i replays seed i trace m rows.
    # (The trace m is post-step; here it is used only as deterministic synthetic
    # input state to exercise the controller math.)
    seeds_by_env = [0, 1, 2]
    feed_rows = [[traces[s][i]["m"] for i in range(780)] for s in seeds_by_env]
    multi_out = [[] for _ in range(3)]

    ref_out = [[], [], []]
    ref_ctrls = [cb.Adj6BatchController(env_r, args, ref=ref) for _ in range(3)]
    for step in range(780):
        measure = stack_measure([feed_rows[e][step] for e in range(3)], dev_m)
        out = ctrl_m.compute_step(measure)
        for e in range(3):
            multi_out[e].append(out_diag(out, e))
        for e in range(3):
            mr = stack_measure([feed_rows[e][step]], dev_r)
            orr = ref_ctrls[e].compute_step(mr)
            ref_out[e].append(out_diag(orr, 0))

    isolation = []
    for e in range(3):
        cmp = compare_diag_lists(multi_out[e], ref_out[e], ignore=("raw_action", "encoder_bias"))
        isolation.append({"env": e, "seed_trace": seeds_by_env[e], **cmp})
    results["multi_env_isolation_synthetic"] = {
        "pass": all(x["pass"] for x in isolation),
        "note": "N=3 simultaneous controller vs three isolated N=1 references, 780 steps each, distinct seed measurement trajectories; compare target/state/anchor/phase (raw/bias excluded because reference env has different startup encoder_bias vector).",
        "per_env": isolation,
        "ignored_fields": ["raw_action", "encoder_bias"],
    }
    if not results["multi_env_isolation_synthetic"]["pass"]:
        failure.append("multi_env_isolation_synthetic")

    # repeatability: same trajectories in a different env ordering on a fresh controller
    order = [2, 0, 1]
    ctrl_m2 = cb.Adj6BatchController(env_m, args, ref=ref)
    rerun_out = [[] for _ in range(3)]
    for step in range(780):
        measure = stack_measure([feed_rows[order[k]][step] for k in range(3)], dev_m)
        out = ctrl_m2.compute_step(measure)
        for k in range(3):
            rerun_out[k].append(out_diag(out, k))
    repeat_cmp = []
    for k, orig_env in enumerate(order):
        cmp = compare_diag_lists(rerun_out[k], multi_out[orig_env], ignore=("raw_action", "encoder_bias"))
        repeat_cmp.append({"reordered_env": k, "original_env": orig_env, **cmp})
    results["different_env_seed_order_repeatable"] = {
        "pass": all(x["pass"] for x in repeat_cmp),
        "note": "Re-running seeds 0/1/2 in order [2,0,1] on a fresh N=3 controller gives bitwise-identical per-env diagnostics.",
        "per_env": repeat_cmp,
    }
    if not results["different_env_seed_order_repeatable"]["pass"]:
        failure.append("different_env_seed_order_repeatable")

    # ------------------------------------------------------------------
    # Test 2/4: single-env reset does not touch other envs; reset state exact
    # ------------------------------------------------------------------
    ctrl_m3 = cb.Adj6BatchController(env_m, args, ref=ref)
    for step in range(140):
        measure = stack_measure([feed_rows[e][step] for e in range(3)], dev_m)
        ctrl_m3.compute_step(measure)
    before = ctrl_state_snapshot(ctrl_m3)
    ctrl_m3.reset([1])
    after = ctrl_state_snapshot(ctrl_m3)

    reset_expected = {
        "step_idx_1_zero": bool(int(after["step_idx"][1]) == 0),
        "int_err_1_zero": bool(np.all(after["int_err"][1] == 0.0)),
        "load_est_1_zero": bool(np.all(after["load_est"][1] == 0.0)),
        "applied_prev_1_home": bool(np.allclose(after["applied_prev"][1], ctrl_m3.home_row.cpu().numpy())),
        "sag_prev_1_zero": float(after["sag_prev"][1]) == 0.0,
        "lat_prev_1_zero": float(after["lat_prev"][1]) == 0.0,
        "prev_phase_1_minus1": int(after["prev_phase_id"][1]) == -1,
        "anchor_valid_1_false": bool(after["anchor_valid"][1] == False),
        "ar_valid_1_false": bool(after["ar_valid"][1] == False),
        "anchor_values_1_zero": bool(
            np.all(after["anchor_x"][1] == 0.0)
            and np.all(after["anchor_y"][1] == 0.0)
            and np.all(after["anchor_roll"][1] == 0.0)
            and np.all(after["anchor_pitch"][1] == 0.0)
            and np.allclose(after["anchor_refb0_rpy"][1], ref.ref_b0_rpy)
            and np.allclose(after["anchor_refb0_com"][1], ref.ref_b0_com)
        ),
        "ar_values_1_zero": bool(
            np.all(after["ar_x"][1] == 0.0)
            and np.all(after["ar_pitch"][1] == 0.0)
            and np.allclose(after["ar_ref_x1"][1], float(ref.ref_a1_com[0]))
            and np.allclose(after["ar_ref_pitch1"][1], float(ref.ref_a1_rpy[1]))
        ),
    }
    untouched = {}
    for key in before:
        untouched[key] = bool(
            tensor_equal(before[key][0], after[key][0]) and tensor_equal(before[key][2], after[key][2])
        )
    reset_test = {
        "pass": bool(all(reset_expected.values()) and all(untouched.values())),
        "reset_expected_env1": reset_expected,
        "env0_env2_state_unchanged_exactly": untouched,
    }

    # Continue after reset: env0/2 continue their schedules; env1 restarts seed1 feed.
    env1_reset_out = []
    env0_cont_out = []
    env2_cont_out = []
    ref_env1 = cb.Adj6BatchController(env_r, args, ref=ref)
    ref_env1_out = []
    for j in range(160):
        # env0/env2 at original indices 140+j; env1 restarts at index j.
        rows = [feed_rows[0][140 + j], feed_rows[1][j], feed_rows[2][140 + j]]
        measure = stack_measure(rows, dev_m)
        out = ctrl_m3.compute_step(measure)
        env0_cont_out.append(out_diag(out, 0))
        env1_reset_out.append(out_diag(out, 1))
        env2_cont_out.append(out_diag(out, 2))
        mr = stack_measure([feed_rows[1][j]], dev_r)
        ref_env1_out.append(out_diag(ref_env1.compute_step(mr), 0))
    cmp_env1 = compare_diag_lists(env1_reset_out, ref_env1_out, ignore=("raw_action", "encoder_bias"))
    # compare env0/2 continuation to the original multi reference slices
    cmp_env0_cont = compare_diag_lists(env0_cont_out, multi_out[0][140:300])
    cmp_env2_cont = compare_diag_lists(env2_cont_out, multi_out[2][140:300])
    phases = {
        "env0_phase_at_reset_plus160": env0_cont_out[-1]["phase_name"],
        "env1_phase_at_reset_plus160": env1_reset_out[-1]["phase_name"],
        "env2_phase_at_reset_plus160": env2_cont_out[-1]["phase_name"],
    }
    reset_test["post_reset_continuation"] = {
        "env1_matches_fresh_single_env": cmp_env1,
        "env0_continuation_matches_original": cmp_env0_cont,
        "env2_continuation_matches_original": cmp_env2_cont,
        "phase_names_at_last_step": phases,
        "phases_differ_as_expected": bool(
            phases["env1_phase_at_reset_plus160"] == "B_transfer"
            and phases["env0_phase_at_reset_plus160"] == "B_hold"
            and phases["env2_phase_at_reset_plus160"] == "B_hold"
        ),
        "pass": bool(cmp_env1["pass"] and cmp_env0_cont["pass"] and cmp_env2_cont["pass"]
                     and phases["env1_phase_at_reset_plus160"] == "B_transfer"
                     and phases["env0_phase_at_reset_plus160"] == "B_hold"
                     and phases["env2_phase_at_reset_plus160"] == "B_hold"),
    }
    reset_test["pass"] = bool(
        reset_test["pass"]
        and reset_test["post_reset_continuation"]["pass"]
    )
    results["single_env_reset_isolation_and_init"] = reset_test
    if not reset_test["pass"]:
        failure.append("single_env_reset_isolation_and_init")

    # ------------------------------------------------------------------
    # Test 3: phase transitions update anchors correctly
    # ------------------------------------------------------------------
    ctrl_a = cb.Adj6BatchController(env_r, args, ref=ref)
    anchor_checks = {}
    first_b = None
    first_ar = None
    anchor_seq = []
    for step in range(780):
        mr = stack_measure([feed_rows[0][step]], dev_r)
        out = ctrl_a.compute_step(mr)
        d = out_diag(out, 0)
        anchor_seq.append(d)
        if first_b is None and d["anchor_valid"]:
            first_b = step + 1
        if first_ar is None and d["ar_valid"]:
            first_ar = step + 1
    # input row 140 is the measurement at the first B_transfer control step (step 141)
    m141 = feed_rows[0][140]
    m581 = feed_rows[0][580]
    bstep = anchor_seq[first_b - 1]
    arstep = anchor_seq[first_ar - 1]
    expected_anchor = np.array(
        [
            float(m141["com"][0]),
            float(m141["com"][1]),
            float(m141["rpy_deg"][0]),
            float(m141["rpy_deg"][1]),
            *np.asarray(ref.ref_b0_rpy, dtype=float).tolist(),
            *np.asarray(ref.ref_b0_com, dtype=float).tolist(),
        ]
    )
    expected_ar = np.array(
        [
            float(m581["com"][0]),
            float(m581["rpy_deg"][1]),
            float(ref.ref_a1_com[0]),
            float(ref.ref_a1_rpy[1]),
        ]
    )
    anchor_checks = {
        "first_B_anchor_step": first_b,
        "first_A_return_anchor_step": first_ar,
        "anchor_invalid_before_B_transfer": bool(
            all(not anchor_seq[i]["anchor_valid"] for i in range(first_b - 1))
        ),
        "ar_invalid_before_A_return": bool(
            all(not anchor_seq[i]["ar_valid"] for i in range(first_ar - 1))
        ),
        "B_anchor_set_exactly_at_step141": bool(first_b == 141),
        "A_return_anchor_set_exactly_at_step581": bool(first_ar == 581),
        "B_anchor_equals_current_measurement_and_refB0": bool(
            np.max(np.abs(bstep["anchor"] - expected_anchor)) <= 1e-12
        ),
        "A_return_anchor_equals_current_measurement_and_refA1": bool(
            np.max(np.abs(arstep["ar_anchor"] - expected_ar)) <= 1e-12
        ),
        "B_anchor_remains_set_through_return_center": bool(
            all(anchor_seq[i]["anchor_valid"] for i in range(140, 780))
        ),
        "A_return_anchor_remains_set_after_first_A_return": bool(
            all(anchor_seq[i]["ar_valid"] for i in range(580, 780))
        ),
    }
    # reset clears anchors; a second trajectory sets a fresh anchor from new input
    ctrl_a.reset([0])
    st_after_reset = ctrl_state_snapshot(ctrl_a)
    fresh_anchor_ok = bool(
        not bool(st_after_reset["anchor_valid"][0]) and not bool(st_after_reset["ar_valid"][0])
    )
    second = []
    for step in range(581):
        mr = stack_measure([feed_rows[2][step]], dev_r)
        second.append(out_diag(ctrl_a.compute_step(mr), 0))
    m141_2 = feed_rows[2][140]
    expected_anchor2 = np.array(
        [
            float(m141_2["com"][0]),
            float(m141_2["com"][1]),
            float(m141_2["rpy_deg"][0]),
            float(m141_2["rpy_deg"][1]),
            *np.asarray(ref.ref_b0_rpy, dtype=float).tolist(),
            *np.asarray(ref.ref_b0_com, dtype=float).tolist(),
        ]
    )
    m581_2 = feed_rows[2][580]
    expected_ar2 = np.array(
        [
            float(m581_2["com"][0]),
            float(m581_2["rpy_deg"][1]),
            float(ref.ref_a1_com[0]),
            float(ref.ref_a1_rpy[1]),
        ]
    )
    anchor_checks.update(
        {
            "reset_clears_anchors": fresh_anchor_ok,
            "second_trajectory_B_anchor_matches_new_input": bool(
                np.max(np.abs(second[140]["anchor"] - expected_anchor2)) <= 1e-12
            ),
            "second_trajectory_ar_anchor_matches_new_input": bool(
                np.max(np.abs(second[580]["ar_anchor"] - expected_ar2)) <= 1e-12
            ),
            "second_trajectory_anchor_differs_from_first": bool(
                np.max(np.abs(second[140]["anchor"] - expected_anchor)) > 1e-9
            ),
        }
    )
    anchor_checks["pass"] = all(bool(v) for k, v in anchor_checks.items() if isinstance(v, bool))
    results["anchor_transition_updates"] = anchor_checks
    if not anchor_checks["pass"]:
        failure.append("anchor_transition_updates")

    # ------------------------------------------------------------------
    # Test 5: multiple consecutive episodes have no state residue
    # ------------------------------------------------------------------
    ctrl_ep = cb.Adj6BatchController(env_m, args, ref=ref)
    ep1 = []
    for step in range(780):
        measure = stack_measure([feed_rows[0][step], feed_rows[1][step], feed_rows[2][step]], dev_m)
        out = ctrl_ep.compute_step(measure)
        ep1.append([out_diag(out, e) for e in range(3)])
    # Confirm episode end state is non-trivial (integrator/anchors set), then reset all.
    pre_reset = ctrl_state_snapshot(ctrl_ep)
    nonzero_ep1_state = bool(
        np.max(np.abs(pre_reset["int_err"])) > 0.0
        and np.any(pre_reset["anchor_valid"])
        and np.any(pre_reset["ar_valid"])
    )
    ctrl_ep.reset()
    post_reset = ctrl_state_snapshot(ctrl_ep)
    clean_reset = bool(
        np.all(post_reset["step_idx"] == 0)
        and np.all(post_reset["int_err"] == 0.0)
        and np.all(post_reset["applied_prev"] == ctrl_ep.home_row.cpu().numpy())
        and not np.any(post_reset["anchor_valid"])
        and not np.any(post_reset["ar_valid"])
    )
    ep2 = []
    for step in range(780):
        measure = stack_measure([feed_rows[0][step], feed_rows[1][step], feed_rows[2][step]], dev_m)
        out = ctrl_ep.compute_step(measure)
        ep2.append([out_diag(out, e) for e in range(3)])
    ep_compare = []
    for e in range(3):
        cmp = compare_diag_lists([ep2[s][e] for s in range(780)], [ep1[s][e] for s in range(780)])
        ep_compare.append({"env": e, **cmp})
    results["multi_episode_no_residue"] = {
        "pass": bool(nonzero_ep1_state and clean_reset and all(x["pass"] for x in ep_compare)),
        "episode1_end_state_nontrivial": nonzero_ep1_state,
        "reset_all_clean": clean_reset,
        "episode2_matches_episode1": ep_compare,
    }
    if not results["multi_episode_no_residue"]["pass"]:
        failure.append("multi_episode_no_residue")

    del env_m, env_r
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Real-env multi-env reset check (N=3 env, reset env 1 at step 150)
    # ------------------------------------------------------------------
    run_real = WORK / "runs/state_reset_real_multi"
    run_real.mkdir(parents=True, exist_ok=True)
    env3, robot3, geom3, _ = build_env(3, 0, args, run_real)
    ent3 = sf._entity_joint_order(env3, robot3)
    hr3, hj3 = make_home_state(ref, ent3, 3)
    env3.reset(seed=0)
    sf._write_states(env3, robot3, hr3, hj3)
    ctrl3 = cb.Adj6BatchController(env3, args, ref=ref)
    cur3 = sf._measure(env3, robot3, geom3, prev_com=None)
    for step in range(150):
        out3 = ctrl3.compute_step(cur3)
        env3.step(out3["raw_action"])
        nxt3 = sf._measure(env3, robot3, geom3, prev_com=cur3["com"])
        cur3 = nxt3
    q_before = env3.sim.data.qpos.detach().clone()
    qvel_before = env3.sim.data.qvel.detach().clone()
    st_before = ctrl_state_snapshot(ctrl3)
    ids = torch.tensor([1], dtype=torch.long, device=env3.device)
    env3.reset(env_ids=ids, seed=0)
    write_home_subset(env3, robot3, ref, ent3, [1])
    env3.sim.forward()
    env3.sim.sense()
    ctrl3.reset([1])
    q_after = env3.sim.data.qpos.detach().clone()
    qvel_after = env3.sim.data.qvel.detach().clone()
    st_after = ctrl_state_snapshot(ctrl3)
    others_q_equal = bool(
        torch.equal(q_before[[0, 2]], q_after[[0, 2]])
        and torch.equal(qvel_before[[0, 2]], qvel_after[[0, 2]])
    )
    others_ctrl_equal = all(
        tensor_equal(st_before[k][[0, 2]], st_after[k][[0, 2]]) for k in st_before
    )
    env1_ctrl_clean = bool(
        int(st_after["step_idx"][1]) == 0
        and np.all(st_after["int_err"][1] == 0.0)
        and not bool(st_after["anchor_valid"][1])
        and not bool(st_after["ar_valid"][1])
    )
    # Recompute measurement with per-env prev_com (reset env1 has zero velocity)
    cur3 = sf._measure(env3, robot3, geom3, prev_com=cur3["com"])
    for step in range(30):
        out3 = ctrl3.compute_step(cur3)
        env3.step(out3["raw_action"])
        nxt3 = sf._measure(env3, robot3, geom3, prev_com=cur3["com"])
        cur3 = nxt3
    phases_after = [
        "init" if int(idx) < 25 else ("A_transfer" if int(idx) < 125 else "A_hold")
        for idx in ctrl3.step_idx.cpu().tolist()
    ]
    # Schedule phases actually reported by controller at the next step
    next_probe = ctrl3.compute_step(cur3)  # note: advances state by one; record only phase names
    next_phase_names = list(next_probe["phase_name"])
    # step_idx at last probe: env1=31, env0/2=181 -> A_transfer for env1, B_transfer for env0/2
    real_reset = {
        "pass": bool(
            others_q_equal
            and others_ctrl_equal
            and env1_ctrl_clean
            and next_phase_names[1] == "A_transfer"
            and next_phase_names[0] == "B_transfer"
            and next_phase_names[2] == "B_transfer"
        ),
        "env0_env2_qpos_qvel_unchanged_exactly_by_env1_reset": others_q_equal,
        "env0_env2_controller_state_unchanged_exactly_by_ctrl_reset": others_ctrl_equal,
        "env1_controller_state_clean_after_reset": env1_ctrl_clean,
        "env0_env2_env1_step_idx_after_continuation": ctrl3.step_idx.cpu().tolist(),
        "next_probe_phase_names": next_phase_names,
        "note": "Real N=3 ManagerBasedRlEnv with official BAM/stand stack: reset only env1 at step150; env0/env2 sim qpos/qvel and controller tensors are bitwise unchanged; env1 is at A_transfer while env0/env2 are at B_transfer after continuation.",
    }
    results["real_env_multi_env_single_reset"] = real_reset
    if not real_reset["pass"]:
        failure.append("real_env_multi_env_single_reset")
    del env3
    torch.cuda.empty_cache()

    summary = {
        "gate1_state_reset_tests": {
            "pass": len(failure) == 0,
            "failed_tests": failure,
            "tests": results,
            "frozen_sha256": cb.EXPECTED_SHA256,
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"GATE1_STATE_RESET_PASS={summary['gate1_state_reset_tests']['pass']} failed={failure}")
    print(f"SUMMARY={OUT}")
    if failure:
        sys.exit(1)


if __name__ == "__main__":
    main()
