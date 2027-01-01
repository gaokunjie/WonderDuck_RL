#!/usr/bin/env python3
"""Gate 1 zero-residual equivalence test: frozen scalar adj6 vs batch adj6.

Runs the batch controller with zero residual for eval seeds 0/1/2 in the same
official stand/BAM setup as the frozen controller, compares every control step
against a traced execution of the *unmodified* frozen controller, writes
``ZERO_RESIDUAL_STEP_ERRORS.csv`` and ``analysis/zero_residual_summary.json``,
checks all 21 original acceptance checks, and checks L-M1b load metrics.

No PPO/training is launched. All outputs stay in the independent Gate 1 workdir.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(HERE))
import controller_batch as cb  # noqa: E402
import stance_feasibility as sf  # noqa: E402
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (  # noqa: E402
    WONDERDUCK_HOME_BASE_HEIGHT,
)

EVAL_SEEDS = (0, 1, 2)
TARGET_TOL = 1e-5
WEIGHT_FALLBACK = 7.6551
ERRORS_CSV = WORK / "ZERO_RESIDUAL_STEP_ERRORS.csv"
SUMMARY_JSON = WORK / "analysis/zero_residual_summary.json"


def _np(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    a = _np(a).astype(np.float64, copy=False).reshape(-1)
    b = _np(b).astype(np.float64, copy=False).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"compare shape mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)))


def _rms(a: np.ndarray, b: np.ndarray) -> float:
    a = _np(a).astype(np.float64, copy=False).reshape(-1)
    b = _np(b).astype(np.float64, copy=False).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"compare shape mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        return 0.0
    return float(np.sqrt(np.mean((a - b) ** 2)))


def make_home_state(ref: cb.Adj6StaticReference, entity_names: list[str], num_envs: int):
    home_root = np.tile(
        np.asarray([[0, 0, float(WONDERDUCK_HOME_BASE_HEIGHT), 1, 0, 0, 0]], dtype=np.float64),
        (num_envs, 1),
    )
    home_jd = [
        {n: float(ref.home_j[ref.jn.index(n)]) for n in entity_names}
        for _ in range(num_envs)
    ]
    return home_root, home_jd


def write_home_subset(env, robot, ref, entity_names, env_ids):
    ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    n = len(env_ids)
    home_root = torch.tensor(
        [[0, 0, float(WONDERDUCK_HOME_BASE_HEIGHT), 1, 0, 0, 0]] * n,
        dtype=torch.float32,
        device=env.device,
    )
    robot.data.write_root_pose(home_root, env_ids=ids)
    robot.data.write_root_velocity(torch.zeros((n, 6), dtype=torch.float32, device=env.device), env_ids=ids)
    q = torch.tensor(
        [[float(ref.home_j[ref.jn.index(nm)]) for nm in entity_names]] * n,
        dtype=torch.float32,
        device=env.device,
    )
    robot.data.write_joint_position(q, env_ids=ids)
    robot.data.write_joint_velocity(torch.zeros_like(q), env_ids=ids)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()


def build_env(num_envs: int, seed: int, args, run_dir: Path | None = None):
    """Build the exact stand/BAM smoke env used by frozen run()."""
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        os.chdir(run_dir.resolve())
    cfg, meta = sf.build_smoke_cfg(num_envs, seed, friction=args.friction)
    env = sf.ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    robot = env.scene["robot"]
    geom = sf.GeomMinZ(
        env,
        [
            "left_foot_collision",
            "right_foot_collision",
            "left_foot_upper_collision",
            "right_foot_upper_collision",
        ],
    )
    return env, robot, geom, meta


def left_support_hull(ref: cb.Adj6StaticReference):
    cm, cd, hq = ref.cpu_model, ref.cpu_data, ref.home_qpos
    cd.qpos[:] = hq
    mujoco.mj_forward(cm, cd)
    gid = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_collision")
    mid = cm.geom_dataid[gid]
    V = cm.mesh_vert[cm.mesh_vertadr[mid] : cm.mesh_vertadr[mid] + cm.mesh_vertnum[mid]]
    V = V @ cd.geom_xmat[gid].reshape(3, 3).T + cd.geom_xpos[gid]
    pts = V[V[:, 2] <= V[:, 2].min() + 1e-3][:, :2]
    h = ConvexHull(pts)
    return pts[h.vertices], h


def batch_row_and_metrics(
    step: int,
    out: dict[str, Any],
    nxt: dict[str, Any],
    *,
    names: list[str],
    entity_idx_t: torch.Tensor,
    soft_lo: torch.Tensor,
    soft_hi: torch.Tensor,
    lh,
    init_left_xy,
    init_right_xy,
    init_com_x_mm,
    init_com_y_mm,
):
    """Construct frozen-style rounded row plus raw L-M1b metrics for checking."""
    device = nxt["com"].device
    com = nxt["com"][0].detach().cpu().numpy().astype(float)
    rpy = np.asarray(nxt["rpy_deg"][0], dtype=float)
    lfn = float(nxt["left_fn"][0].item())
    rfn = float(nxt["right_fn"][0].item())
    lcnt = float(nxt["left_count"][0].item())
    rcnt = float(nxt["right_count"][0].item())
    ls_site = nxt["left_site_pos"][0].detach().cpu().numpy()
    rs_site = nxt["right_site_pos"][0].detach().cpu().numpy()
    ls = float(np.linalg.norm(ls_site[:2] - init_left_xy[:2]) * 1000.0)
    rs = float(np.linalg.norm(rs_site[:2] - init_right_xy[:2]) * 1000.0)
    margin_mm = float(np.min(-(lh.equations[:, :2] @ com[:2] + lh.equations[:, 2])) * 1000.0)
    tilt = float(
        np.degrees(np.arccos(np.clip(math.cos(math.radians(rpy[0])) * math.cos(math.radians(rpy[1])), -1, 1)))
    )
    q_act_action = nxt["joint_pos"][0][entity_idx_t].detach().cpu().numpy()
    lhr_idx = names.index("left_hip_roll")
    lhr_soft = float(min(q_act_action[lhr_idx] - soft_lo[lhr_idx].item(), soft_hi[lhr_idx].item() - q_act_action[lhr_idx]))
    sm_arg = int(nxt["soft_margin_argmin"][0].item()) if nxt.get("soft_margin_per_joint") is not None else -1
    finite = bool(np.isfinite(com).all() and np.isfinite(rpy).all())
    row = dict(
        step=step,
        phase=out["phase_name"][0],
        sA=round(float(out["sA"][0]), 4),
        sB=round(float(out["sB"][0]), 4),
        com_y_mm=round(com[1] * 1000.0, 2),
        com_x_mm=round(com[0] * 1000.0, 2),
        com_z_mm=round(com[2] * 1000.0, 2),
        com_margin_left_mm=round(margin_mm, 3),
        roll=round(float(rpy[0]), 2),
        pitch=round(float(rpy[1]), 2),
        yaw=round(float(rpy[2]), 2),
        tilt=round(tilt, 2),
        left_fn=round(lfn, 3),
        right_fn=round(rfn, 3),
        right_share_pct=round(100 * rfn / max(lfn + rfn, 1e-9), 2),
        left_cnt=lcnt,
        right_cnt=rcnt,
        right_z_mm=round(float(nxt["right_min_z"][0].item()) * 1000.0, 2),
        right_upper_z_mm=round(float(nxt["right_upper_min_z"][0].item()) * 1000.0, 2),
        left_z_mm=round(float(nxt["left_min_z"][0].item()) * 1000.0, 2),
        left_upper_z_mm=round(float(nxt["left_upper_min_z"][0].item()) * 1000.0, 2),
        soft_min=round(float(nxt["soft_min_margin"][0].item()), 4),
        left_hip_roll_soft=round(lhr_soft, 4),
        phys_min=round(float(nxt["joint_min_margin"][0].item()), 4),
        max_ratio=round(float(nxt["actuator_max_ratio"][0].item()), 3),
        sat99=int(nxt["actuator_sat99"][0].item()),
        other_cnt=round(float(nxt["other_count"][0].item()), 2),
        self_found=round(float(nxt["self_collision_found"][0].item()), 2),
        lslip=round(ls, 2),
        rslip=round(rs, 2),
        finite=finite,
    )
    raw_metrics = dict(
        step=step,
        phase=out["phase_name"][0],
        left_fn=lfn,
        right_fn=rfn,
        right_load_bw_pct=100.0 * rfn / WEIGHT_FALLBACK,
        right_share_feet_pct=100.0 * rfn / max(lfn + rfn, 1e-9),
        left_cnt=lcnt,
        right_cnt=rcnt,
        right_z_mm=float(nxt["right_min_z"][0].item()) * 1000.0,
        left_hip_roll_soft=lhr_soft,
        soft_min=float(nxt["soft_min_margin"][0].item()),
        phys_min=float(nxt["joint_min_margin"][0].item()),
        max_ratio=float(nxt["actuator_max_ratio"][0].item()),
        sat99=int(nxt["actuator_sat99"][0].item()),
        other_cnt=float(nxt["other_count"][0].item()),
        self_found=float(nxt["self_collision_found"][0].item()),
        lslip=ls,
        rslip=rs,
        margin_mm=margin_mm,
        com_x_mm=com[0] * 1000.0,
        com_y_mm=com[1] * 1000.0,
        roll=float(rpy[0]),
        pitch=float(rpy[1]),
        finite=finite,
        init_com_x_mm=init_com_x_mm,
        init_com_y_mm=init_com_y_mm,
    )
    return row, raw_metrics


def official_checks_from_rows(rows: list[dict], raw_metrics: list[dict]) -> dict[str, bool]:
    hold_rows = [r for r in rows if r["phase"] in ("B_hold", "hold")]
    center_rows = [r for r in rows if r["phase"] == "center"]
    end = center_rows[-1] if center_rows else rows[-1]
    # weight_n = 7.6551 exactly as frozen compute; min_contact_force = 0.05*weight_n
    weight_n = WEIGHT_FALLBACK
    min_contact_force = max(0.05 * weight_n, 1e-6)
    init_x = raw_metrics[0]["init_com_x_mm"]
    init_y = raw_metrics[0]["init_com_y_mm"]
    hold_stats_right_share = float(np.mean([r["right_share_pct"] for r in hold_rows]))
    right_cnt_min = float(min(r["right_cnt"] for r in hold_rows))
    right_fn_mean = float(np.mean([r["right_fn"] for r in hold_rows]))
    margin_mean = float(np.mean([r["com_margin_left_mm"] for r in hold_rows]))
    margin_min = float(min(r["com_margin_left_mm"] for r in hold_rows))
    lhr_soft_min = float(min(r["left_hip_roll_soft"] for r in hold_rows))
    soft_hold_min = float(min(r["soft_min"] for r in hold_rows))
    soft_all_min = float(min(r["soft_min"] for r in rows))
    checks = {
        "hold_right_load_lt_50pct_bw": hold_stats_right_share < 50.0,
        "hold_left_is_primary_support_gt_50pct": (100.0 - hold_stats_right_share) > 50.0,
        "hold_right_foot_in_contact_light": right_cnt_min > 0 and right_fn_mean > 0.0,
        "hold_com_margin_mean_ge_1p0mm": margin_mean >= 1.0,
        "hold_com_margin_min_ge_0mm": margin_min >= 0.0,
        "left_hip_roll_soft_margin_ge_0p03rad": lhr_soft_min >= 0.03,
        "all_joint_soft_margin_ge_0p03rad": soft_hold_min >= 0.03,
        "all_joint_soft_margin_ge_0p03rad_whole_run": soft_all_min >= 0.03,
        "max_torque_ratio_le_0p30": max(r["max_ratio"] for r in rows) <= 0.30,
        "max_slip_le_5mm": max(max(r["lslip"] for r in rows), max(r["rslip"] for r in rows)) <= 5.0,
        "no_other_body_ground_contact": all(r["other_cnt"] == 0.0 for r in rows),
        "no_self_collision_sensor": all(r["self_found"] == 0.0 for r in rows),
        "no_nan_or_nonfinite": all(r["finite"] for r in rows),
        "max_tilt_le_35deg": max(r["tilt"] for r in rows) <= 35.0,
        "no_actuator_saturation_99": all(r["sat99"] == 0 for r in rows),
        "min_physical_margin_gt_0": min(r["phys_min"] for r in rows) > 0.0,
        "return_center_y_residual_le_2mm": abs(end["com_y_mm"] - init_y) <= 2.0,
        "return_center_x_residual_le_2mm": abs(end["com_x_mm"] - init_x) <= 2.0,
        "return_center_roll_le_3deg": abs(end["roll"]) <= 3.0,
        "return_center_pitch_le_3deg": abs(end["pitch"]) <= 3.0,
        "return_center_both_feet_contact": end["left_fn"] > min_contact_force
        and end["right_fn"] > min_contact_force
        and end["left_cnt"] > 0
        and end["right_cnt"] > 0,
    }
    return {k: bool(v) for k, v in checks.items()}


def lm1b_metrics_from_raw(raw_metrics: list[dict]) -> dict[str, Any]:
    hold = [r for r in raw_metrics if r["phase"] == "B_hold"]
    vals = np.asarray([r["right_load_bw_pct"] for r in hold], dtype=float)
    feet = np.asarray([r["right_share_feet_pct"] for r in hold], dtype=float)
    rolling = np.asarray(
        [float(np.mean(vals[i : i + 10])) for i in range(0, len(vals) - 10 + 1, 1)],
        dtype=float,
    )
    peak_idx = int(np.argmax(vals))
    return {
        "n_steps": len(hold),
        "formal_metric": "right_load_BW_pct = 100*right_fn/(sum(body_mass)*9.81)",
        "right_load_bw_mean": float(np.mean(vals)),
        "min": float(np.min(vals)),
        "median": float(np.median(vals)),
        "p95": float(np.percentile(vals, 95)),
        "max": float(np.max(vals)),
        "peak_step": int(hold[peak_idx]["step"]),
        "rolling10_max": float(np.max(rolling)),
        "steps_gt_10": int(np.sum(vals > 10.0)),
        "steps_gt_12": int(np.sum(vals > 12.0)),
        "steps_gt_15": int(np.sum(vals > 15.0)),
        "steps_gt_20": int(np.sum(vals > 20.0)),
        "right_share_feet_mean": float(np.mean(feet)),
        "right_share_feet_peak": float(np.max(feet)),
        "left_fn_max_n": float(max(r["left_fn"] for r in raw_metrics)),
        "right_fn_max_n": float(max(r["right_fn"] for r in raw_metrics)),
        "right_hold_fn_mean_n": float(np.mean([r["right_fn"] for r in hold])),
        "right_hold_fn_min_n": float(np.min([r["right_fn"] for r in hold])),
        "left_hold_fn_mean_n": float(np.mean([r["left_fn"] for r in hold])),
        "left_hold_fn_max_n": float(np.max([r["left_fn"] for r in hold])),
        "right_contact_absent_steps_whole_run": int(sum(1 for r in raw_metrics if r["right_cnt"] == 0)),
        "left_contact_absent_steps_whole_run": int(sum(1 for r in raw_metrics if r["left_cnt"] == 0)),
        "right_hover_steps_z_gt_2mm": int(sum(1 for r in raw_metrics if r["right_z_mm"] > 2.0)),
        "max_right_z_mm": float(max(r["right_z_mm"] for r in raw_metrics)),
        "min_soft_margin_whole_run": float(min(r["soft_min"] for r in raw_metrics)),
        "min_left_hip_roll_soft_whole_run": float(min(r["left_hip_roll_soft"] for r in raw_metrics)),
        "hold_min_soft": float(min(r["soft_min"] for r in hold)),
        "max_slip_left_whole_run": float(max(r["lslip"] for r in raw_metrics)),
        "max_slip_right_whole_run": float(max(r["rslip"] for r in raw_metrics)),
        "max_torque_ratio_whole_run": float(max(r["max_ratio"] for r in raw_metrics)),
        "max_other_contact": float(max(r["other_cnt"] for r in raw_metrics)),
        "max_self_found": float(max(r["self_found"] for r in raw_metrics)),
    }


def run_batch_seed(seed: int, args, ref, verbose: bool = True):
    run_dir = WORK / "runs" / f"batch_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env, robot, geom, meta = build_env(1, seed, args, run_dir)
    entity_names = sf._entity_joint_order(env, robot)
    home_root, home_jd = make_home_state(ref, entity_names, 1)
    env.reset(seed=seed)
    sf._write_states(env, robot, home_root, home_jd)
    cur = sf._measure(env, robot, geom, prev_com=None)
    ctrl = cb.Adj6BatchController(env, args, ref=ref)
    init = cur
    init_left = init["left_site_pos"][0].detach().cpu().numpy().copy()
    init_right = init["right_site_pos"][0].detach().cpu().numpy().copy()
    init_com_x_mm = float(init["com"][0, 0].item()) * 1000.0
    init_com_y_mm = float(init["com"][0, 1].item()) * 1000.0
    lpoly, lh = left_support_hull(ref)

    steps_batch = []
    rows = []
    raw_metrics = []
    for step in range(1, 781):
        out = ctrl.compute_step(cur)
        env.step(out["raw_action"])
        nxt = sf._measure(env, robot, geom, prev_com=cur["com"])
        row, raw_metric = batch_row_and_metrics(
            step,
            out,
            nxt,
            names=ctrl.action_names,
            entity_idx_t=ctrl.entity_idx_t,
            soft_lo=ctrl.soft_lo,
            soft_hi=ctrl.soft_hi,
            lh=lh,
            init_left_xy=init_left,
            init_right_xy=init_right,
            init_com_x_mm=init_com_x_mm,
            init_com_y_mm=init_com_y_mm,
        )
        rows.append(row)
        raw_metrics.append(raw_metric)
        steps_batch.append(
            {
                "out": {
                    k: (v.detach().cpu().numpy().copy() if torch.is_tensor(v) else v)
                    for k, v in out.items()
                    if k
                    in (
                        "raw_action",
                        "applied",
                        "target_final",
                        "q_des_base",
                        "int_pre",
                        "int_err",
                        "comp_preclip",
                        "comp_clipped",
                        "obs_off",
                        "load_est",
                        "sag_app",
                        "lat_app",
                        "sag_prev",
                        "lat_prev",
                        "phase_id",
                        "sA",
                        "sB",
                        "prev_phase_id",
                        "step_idx_before",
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
                        "encoder_bias",
                        "offset",
                        "scale",
                        "bias_mapping",
                        "rate_limited",
                        "phase_name",
                    )
                },
                "m": {
                    k: nxt[k].detach().cpu().numpy().copy() if torch.is_tensor(nxt[k]) else np.asarray(nxt[k]).copy()
                    for k in (
                        "com",
                        "rpy_deg",
                        "com_vel_fd",
                        "root_pos",
                        "root_quat",
                        "joint_pos",
                        "joint_vel",
                        "soft_min_margin",
                        "soft_margin_per_joint",
                        "joint_min_margin",
                        "actuator_max_ratio",
                        "actuator_sat99",
                        "left_count",
                        "right_count",
                        "left_fn",
                        "right_fn",
                        "left_fz",
                        "right_fz",
                        "other_count",
                        "self_collision_found",
                        "right_min_z",
                        "right_upper_min_z",
                        "left_min_z",
                        "left_upper_min_z",
                        "left_site_pos",
                        "right_site_pos",
                        "ang_vel_b",
                    )
                },
            }
        )
        cur = nxt
    checks = official_checks_from_rows(rows, raw_metrics)
    lm1b = lm1b_metrics_from_raw(raw_metrics)
    summary = {
        "seed": seed,
        "n_steps": 780,
        "checks": checks,
        "pass_21_checks": bool(all(checks.values())),
        "lm1b_metrics": lm1b,
        "batch_controller_source": str(cb.FROZEN_CONTROLLER),
        "frozen_sha256": cb.EXPECTED_SHA256,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    with open(run_dir / "trace_batch.pkl", "wb") as f:
        pickle.dump({"seed": seed, "n_steps": 780, "steps": steps_batch}, f)
    if verbose:
        print(f"BATCH seed={seed} checks21={all(checks.values())} lm1b_mean={lm1b['right_load_bw_mean']:.3f}% peak={lm1b['max']:.3f}%")
    del env
    torch.cuda.empty_cache()
    return summary, steps_batch


def compare_seed(seed: int, original: dict, batch_steps: list[dict], batch_summary: dict):
    orig_steps = original["steps"]
    if len(orig_steps) != 780 or len(batch_steps) != 780:
        raise RuntimeError("Expected 780 steps")
    error_rows = []
    maxes = {}
    max_steps = {}
    rms_accum = {}
    keys_to_track = [
        "raw",
        "target_final",
        "applied",
        "q_des_base",
        "encoder_bias",
        "bias_mapping",
        "int_pre",
        "int_err",
        "comp_preclip",
        "comp_clipped",
        "obs_off",
        "load_est",
        "sag_app",
        "lat_app",
        "sag_prev",
        "lat_prev",
        "anchor",
        "ar_anchor",
        "left_fn",
        "right_fn",
        "com",
        "rpy",
        "joint_pos",
        "joint_vel",
        "root_pos",
        "root_quat",
        "soft_min",
        "phys_min",
        "ratio",
        "left_site",
        "right_site",
    ]

    def record(name, val, step_no):
        val = float(val)
        if not math.isfinite(val):
            val = float("inf")
        if name not in maxes or val > maxes[name]:
            maxes[name] = val
            max_steps[name] = step_no

    for i, (o, b) in enumerate(zip(orig_steps, batch_steps), start=1):
        out = b["out"]
        m = b["m"]
        raw = out["raw_action"][0]
        applied = out["applied"][0]
        target = out["target_final"][0]
        q_des = out["q_des_base"][0]
        bias = out["encoder_bias"][0]
        bmapping = out["bias_mapping"][0]
        int_pre = out["int_pre"][0]
        int_err = out["int_err"][0]
        comp_pre = out["comp_preclip"][0]
        comp_clip = out["comp_clipped"][0]
        obs_off = out["obs_off"][0]
        load_est = out["load_est"][0]
        sag_app = float(out["sag_app"][0])
        lat_app = float(out["lat_app"][0])
        sag_prev = float(out["sag_prev"][0])
        lat_prev = float(out["lat_prev"][0])

        row = {
            "seed": seed,
            "step": i,
            "phase_orig": o["phase"],
            "phase_batch": out["phase_name"][0],
            "phase_match": bool(o["phase"] == out["phase_name"][0]),
            "step_idx_match": bool(int(o["step_idx_before"]) == int(out["step_idx_before"][0])),
            "sA_orig": float(o["sA"]),
            "sA_batch": float(out["sA"][0]),
            "sA_abs_err": abs(float(o["sA"]) - float(out["sA"][0])),
            "sB_orig": float(o["sB"]),
            "sB_batch": float(out["sB"][0]),
            "sB_abs_err": abs(float(o["sB"]) - float(out["sB"][0])),
        }
        pairs = {
            "raw": (raw, o["raw"]),
            "target_final": (target, o["target"]),
            "applied": (applied, o["applied"]),
            "q_des_base": (q_des, o["q_des_base"]),
            "encoder_bias": (bias, o["encoder_bias"]),
            "bias_mapping": (bmapping, o["applied"]),
            "int_pre": (int_pre, o["int_pre"]),
            "int_err": (int_err, o["int_err"]),
            "comp_preclip": (comp_pre, o["comp_preclip"]),
            "comp_clipped": (comp_clip, o["comp"]),
            "obs_off": (obs_off, o["obs_off"]),
            "load_est": (load_est, o["load_est"]),
        }
        for name, (bv, ov) in pairs.items():
            d = _max_abs(bv, ov)
            r = _rms(bv, ov)
            row[f"{name}_max_abs"] = d
            if name in ("raw", "target_final", "applied", "q_des_base", "int_err", "comp_preclip"):
                row[f"{name}_rms"] = r
                rms_accum.setdefault(name, 0.0)
                rms_accum[name] += float(np.sum((_np(bv).astype(float) - _np(ov).astype(float)) ** 2))
            record(name, d, i)
        row["sag_app_abs_err"] = abs(sag_app - float(o["sag_app"]))
        row["lat_app_abs_err"] = abs(lat_app - float(o["lat_app"]))
        row["sag_prev_abs_err"] = abs(sag_prev - float(o["sag_prev"]))
        row["lat_prev_abs_err"] = abs(lat_prev - float(o["lat_prev"]))
        for nm in ("sag_app", "lat_app", "sag_prev", "lat_prev"):
            record(nm, row[f"{nm}_abs_err"], i)

        # anchor comparison
        o_anchor = o["anchor"]
        b_valid = bool(out["anchor_valid"][0])
        if o_anchor is None and not b_valid:
            anchor_err = 0.0
            anchor_valid_match = True
        elif o_anchor is None or not b_valid:
            anchor_err = float("inf")
            anchor_valid_match = False
        else:
            bv = np.concatenate(
                [
                    np.asarray(
                        [
                            out["anchor_x"][0],
                            out["anchor_y"][0],
                            out["anchor_roll"][0],
                            out["anchor_pitch"][0],
                        ],
                        dtype=float,
                    ),
                    _np(out["anchor_refb0_rpy"][0]).astype(float).reshape(-1),
                    _np(out["anchor_refb0_com"][0]).astype(float).reshape(-1),
                ]
            )
            ov = np.concatenate(
                [
                    np.asarray(
                        [o_anchor["x"], o_anchor["y"], o_anchor["roll"], o_anchor["pitch"]], dtype=float
                    ),
                    np.asarray(o_anchor["refB0_rpy"], dtype=float).reshape(-1),
                    np.asarray(o_anchor["refB0_com"], dtype=float).reshape(-1),
                ]
            )
            anchor_err = float(np.max(np.abs(bv - ov)))
            anchor_valid_match = True
        row["anchor_valid_match"] = anchor_valid_match
        row["anchor_max_abs"] = anchor_err
        record("anchor", anchor_err, i)

        o_ar = o["ar_anchor"]
        b_ar_valid = bool(out["ar_valid"][0])
        if o_ar is None and not b_ar_valid:
            ar_err = 0.0
            ar_valid_match = True
        elif o_ar is None or not b_ar_valid:
            ar_err = float("inf")
            ar_valid_match = False
        else:
            bv = np.asarray(
                [
                    out["ar_x"][0],
                    out["ar_pitch"][0],
                    out["ar_ref_x1"][0],
                    out["ar_ref_pitch1"][0],
                ],
                dtype=float,
            )
            ov = np.asarray(
                [o_ar["x"], o_ar["pitch"], o_ar["ref_x1"], o_ar["ref_pitch1"]], dtype=float
            )
            ar_err = float(np.max(np.abs(bv - ov)))
            ar_valid_match = True
        row["ar_valid_match"] = ar_valid_match
        row["ar_anchor_max_abs"] = ar_err
        record("ar_anchor", ar_err, i)

        # rate limiter state: original applied_prev at line685 equals applied;
        # previous applied before this step is initial home or prior step applied.
        if i == 1:
            prev_applied = _np(o["action_offset"]).astype(float).reshape(-1)
        else:
            prev_applied = _np(orig_steps[i - 2]["applied"]).astype(float).reshape(-1)
        o_rate_limited = np.abs(_np(o["target"]).astype(float).reshape(-1) - prev_applied) > float(
            cb.FROZEN_ADJ6_ARGS["max_target_step"]
        )
        b_rate_limited = _np(out["rate_limited"][0]).astype(bool).reshape(-1)
        row["rate_limited_match"] = bool(np.array_equal(o_rate_limited, b_rate_limited))
        row["rate_limited_orig_count"] = int(np.sum(o_rate_limited))

        # contacts
        o_m = o["m"]
        for key, bkey in (("left_count", "left_count"), ("right_count", "right_count")):
            row[f"{key}_diff"] = abs(float(_np(m[bkey][0]).reshape(-1)[0]) - float(_np(o_m[key]).reshape(-1)[0]))
        for key, okey, bkey in (
            ("left_fn", "left_fn", "left_fn"),
            ("right_fn", "right_fn", "right_fn"),
            ("com", "com", "com"),
            ("rpy", "rpy_deg", "rpy_deg"),
            ("joint_pos", "joint_pos", "joint_pos"),
            ("joint_vel", "joint_vel", "joint_vel"),
            ("root_pos", "root_pos", "root_pos"),
            ("root_quat", "root_quat", "root_quat"),
            ("soft_min", "soft_min_margin", "soft_min_margin"),
            ("phys_min", "joint_min_margin", "joint_min_margin"),
            ("ratio", "actuator_max_ratio", "actuator_max_ratio"),
            ("left_site", "left_site_pos", "left_site_pos"),
            ("right_site", "right_site_pos", "right_site_pos"),
        ):
            bv = _np(m[bkey][0])
            ov = _np(o_m[okey])
            d = _max_abs(bv, ov)
            row[f"{key}_max_abs"] = d
            record(key, d, i)
        for key in ("other_count", "self_collision_found"):
            bv = _np(m[key][0])
            ov = _np(o_m[key])
            d = _max_abs(bv, ov)
            row[f"{key}_max_abs"] = d
            record(key, d, i)
        error_rows.append(row)

    rms = {}
    for name, ss in rms_accum.items():
        # divide by (780*14); all tracked tensors are 14 dims
        rms[name] = float(np.sqrt(ss / (780.0 * 14.0)))
    orig_summary = json.loads((WORK / "runs" / f"original_seed{seed}" / "summary.json").read_text())
    orig_checks = orig_summary["checks"]
    batch_checks = batch_summary["checks"]
    target_ok = maxes["raw"] <= TARGET_TOL and maxes["target_final"] <= TARGET_TOL
    return {
        "seed": seed,
        "n_steps": 780,
        "max_abs": maxes,
        "max_abs_step": max_steps,
        "rms": rms,
        "target_tolerance_rad": TARGET_TOL,
        "target_generation_pass": bool(target_ok),
        "all_21_checks_orig_pass": bool(all(orig_checks.values())),
        "all_21_checks_batch_pass": bool(all(batch_checks.values())),
        "checks_exact_match": bool(orig_checks == batch_checks),
        "checks_orig": orig_checks,
        "checks_batch": batch_checks,
        "lm1b_metrics_batch": batch_summary["lm1b_metrics"],
        "phase_match_all": all(r["phase_match"] for r in error_rows),
        "step_idx_match_all": all(r["step_idx_match"] for r in error_rows),
        "max_sA_abs_err": max(r["sA_abs_err"] for r in error_rows),
        "max_sB_abs_err": max(r["sB_abs_err"] for r in error_rows),
        "anchor_valid_match_all": all(r["anchor_valid_match"] for r in error_rows),
        "ar_valid_match_all": all(r["ar_valid_match"] for r in error_rows),
        "rate_limited_match_all": all(r["rate_limited_match"] for r in error_rows),
        "rate_limited_steps_orig": sum(1 for r in error_rows if r["rate_limited_orig_count"] > 0),
    }, error_rows


def _gate_pass(all_results: list[dict]) -> bool:
    return all(
        r["target_generation_pass"]
        and r["all_21_checks_orig_pass"]
        and r["all_21_checks_batch_pass"]
        and r["checks_exact_match"]
        and r["phase_match_all"]
        and r["step_idx_match_all"]
        and r["anchor_valid_match_all"]
        and r["ar_valid_match_all"]
        and r["rate_limited_match_all"]
        for r in all_results
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=list(EVAL_SEEDS))
    ap.add_argument("--run-original-missing", action="store_true")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ns = ap.parse_args()
    cb.verify_frozen_files()

    # MuJoCo Warp/contact gives tiny numerical drift when multiple independent
    # env contexts are created sequentially in one process.  To compare each
    # seed against the original frozen process on equal footing, isolate each
    # seed in its own fresh subprocess (still one active GPU process at a time).
    if not ns.worker:
        all_results = []
        all_error_rows = []
        for seed in ns.seeds:
            cmd = [sys.executable, str(HERE / "test_zero_residual_equivalence.py"), "--worker", "--seeds", str(seed)]
            if ns.run_original_missing:
                cmd.append("--run-original-missing")
            subprocess.run(cmd, check=True)
            wj = WORK / "runs" / f"equiv_worker_seed{seed}.json"
            wd = json.loads(wj.read_text())
            all_results.append(wd["result"])
            with open(wd["errors_csv"], newline="") as f:
                all_error_rows.extend(list(csv.DictReader(f)))
        fieldnames = list(all_error_rows[0].keys())
        with open(ERRORS_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_error_rows)
        gate_pass = _gate_pass(all_results)
        out = {
            "gate1_zero_residual_equivalence": {
                "pass": bool(gate_pass),
                "target_tolerance_rad": TARGET_TOL,
                "frozen_sha256": cb.EXPECTED_SHA256,
                "seeds": list(ns.seeds),
                "per_seed": all_results,
                "errors_csv": str(ERRORS_CSV),
                "isolation_note": "Each seed runs in a fresh subprocess (one active GPU process at a time) to match the original frozen per-seed process and avoid sequential MuJoCo Warp context drift.",
            }
        }
        SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"GATE1_EQUIVALENCE_PASS={gate_pass} csv={ERRORS_CSV} summary={SUMMARY_JSON}")
        if not gate_pass:
            sys.exit(1)
        return

    # Worker: exactly one seed in this process.
    if len(ns.seeds) != 1:
        raise RuntimeError("--worker expects exactly one seed")
    seed = ns.seeds[0]
    args = cb.make_frozen_adj6_args(seed=seed)
    ref = cb.build_adj6_reference(args)
    orig_dir = WORK / "runs" / f"original_seed{seed}"
    trace_path = orig_dir / "trace.pkl"
    if not trace_path.exists() or not (orig_dir / "summary.json").exists():
        if ns.run_original_missing:
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "run_original_with_trace.py"),
                    "--seed",
                    str(seed),
                    "--out-dir",
                    str(orig_dir),
                    "--trace-path",
                    str(trace_path),
                ],
                check=True,
            )
        else:
            raise FileNotFoundError(f"Missing original trace for seed {seed}: {trace_path}")
    original = pickle.load(open(trace_path, "rb"))
    batch_summary, batch_steps = run_batch_seed(seed, args, ref)
    result, error_rows = compare_seed(seed, original, batch_steps, batch_summary)
    worker_csv = WORK / "runs" / f"equiv_worker_seed{seed}_errors.csv"
    with open(worker_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(error_rows[0].keys()))
        w.writeheader()
        w.writerows(error_rows)
    worker_json = WORK / "runs" / f"equiv_worker_seed{seed}.json"
    worker_json.write_text(
        json.dumps({"seed": seed, "result": result, "errors_csv": str(worker_csv)}, indent=2, ensure_ascii=False)
    )
    print(
        f"SEED {seed} target_pass={result['target_generation_pass']} "
        f"raw_max={result['max_abs']['raw']:.3g} target_max={result['max_abs']['target_final']:.3g} "
        f"checks21_orig={result['all_21_checks_orig_pass']} checks21_batch={result['all_21_checks_batch_pass']} "
        f"checks_match={result['checks_exact_match']}"
    )


if __name__ == "__main__":
    main()
