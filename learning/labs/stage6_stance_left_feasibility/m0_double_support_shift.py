#!/usr/bin/env python3
"""Minimal M0 experiment: double-support lateral COM/CoP weight shift.

Authorized scope (2026-12-29): only M0, only under
``learning/labs/stage6_stance_left_feasibility/``.  This script reuses the
isolated 1a/1b-R measurement stack from ``stance_feasibility.py`` and runs one
controlled single-environment M0 validation with staged COM targets 5 mm ->
10 mm -> optional 15 mm.  No PPO, no formal task/config/source changes, no M1+
(no foot lift), no real robot control.

Controller: smooth feedforward joint trajectory derived by CPU kinematic IK
(feet locked flat, head/neck and hip_yaw at HOME, soft margin >= 0.06 rad),
plus conservative low-gain state feedback on actual whole-body COM, root roll
and actual joint path progress; feedback/target clamps and rate limits;
real-time soft-limit / safety monitoring and smooth HOME recovery on abort.
All outputs go to a new run directory; MuJoCo's automatic log is isolated by
chdir before environment construction.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull

import stance_feasibility as sf

HERE = Path(__file__).resolve().parent

# 8 leg joints initially moved: bilateral hip roll, hip pitch, knee, ankle.
# hip_yaw, neck_pitch, head_pitch, head_yaw, head_roll stay at HOME.
MOVE_JOINTS = (
    "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
# Joint path vectors computed by read-only CPU kinematic least-squares IK:
# both foot sites locked flat at their HOME poses, head/neck + hip_yaw at HOME,
# base yaw = 0, joint soft margin >= 0.06 rad.  Values are absolute joint
# deltas from HOME (rad).  Reported kinematic COM shifts (m) are the IK
# endpoint values; nominal command targets are 5/10/15 mm by design.
M0_ENDPOINTS = {
    5: {
        "kinematic_com_y_m": 0.004961,
        "kinematic_com_z_m": 0.140062,
        "base_roll_deg": -5.340,
        "base_pitch_deg": 0.039,
        "dq": {
            "left_hip_roll": 0.09317, "left_hip_pitch": 0.07877,
            "left_knee": 0.14731, "left_ankle": 0.06686,
            "right_hip_roll": 0.09322, "right_hip_pitch": -0.00147,
            "right_knee": 0.0, "right_ankle": 0.00116,
        },
    },
    -5: {
        "kinematic_com_y_m": -0.004961,
        "kinematic_com_z_m": 0.140071,
        "base_roll_deg": 5.313,
        "base_pitch_deg": 0.039,
        "dq": {
            "left_hip_roll": -0.09275, "left_hip_pitch": 0.00147,
            "left_knee": 0.0, "left_ankle": -0.00115,
            "right_hip_roll": -0.09271, "right_hip_pitch": -0.07840,
            "right_knee": -0.14662, "right_ankle": -0.06655,
        },
    },
    10: {
        "kinematic_com_y_m": 0.009905,
        "kinematic_com_z_m": 0.138044,
        "base_roll_deg": -10.694,
        "base_pitch_deg": 0.146,
        "dq": {
            "left_hip_roll": 0.18662, "left_hip_pitch": 0.14812,
            "left_knee": 0.27998, "left_ankle": 0.12731,
            "right_hip_roll": 0.18663, "right_hip_pitch": -0.00052,
            "right_knee": 0.0, "right_ankle": 0.00109,
        },
    },
    -10: {
        "kinematic_com_y_m": -0.009906,
        "kinematic_com_z_m": 0.138056,
        "base_roll_deg": 10.667,
        "base_pitch_deg": 0.146,
        "dq": {
            "left_hip_roll": -0.18617, "left_hip_pitch": 0.00053,
            "left_knee": 0.0, "left_ankle": -0.00109,
            "right_hip_roll": -0.18616, "right_hip_pitch": -0.14780,
            "right_knee": -0.27935, "right_ankle": -0.12702,
        },
    },
    15: {
        "kinematic_com_y_m": 0.014775,
        "kinematic_com_z_m": 0.134254,
        "base_roll_deg": -16.051,
        "base_pitch_deg": 0.326,
        "dq": {
            "left_hip_roll": 0.28014, "left_hip_pitch": 0.24330,
            "left_knee": 0.45828, "left_ankle": 0.20631,
            "right_hip_roll": 0.28011, "right_hip_pitch": -0.03980,
            "right_knee": -0.07666, "right_ankle": -0.03411,
        },
    },
    -15: {
        "kinematic_com_y_m": -0.014776,
        "kinematic_com_z_m": 0.134281,
        "base_roll_deg": 16.024,
        "base_pitch_deg": 0.325,
        "dq": {
            "left_hip_roll": -0.27964, "left_hip_pitch": 0.03945,
            "left_knee": 0.07598, "left_ankle": 0.03381,
            "right_hip_roll": -0.27966, "right_hip_pitch": -0.24271,
            "right_knee": -0.45720, "right_ankle": -0.20584,
        },
    },
}

TRAJ = {
    "initial_hold_s": 0.5,
    "transfer_s": 1.2,
    "hold_s": 0.3,
    "return_s": 1.0,
    "center_pause_s": 0.3,
    "cycles": 2,
    "directions": ("left", "right"),
    "recovery_s": 1.0,
}

FEEDBACK = {
    # Lateral feedback: COM-y / roll error -> coordinated lateral path fraction.
    "kp_com_y": 0.6,                 # dimensionless: m correction / m COM-y error
    "kd_com_y": 0.05,                # s: m correction / (m/s) COM-y velocity error
    "kp_roll_to_y": 0.0188,          # m correction / rad roll error (equivalent ~0.35 rad hip_roll)
    "kp_joint_progress": 0.15,       # m correction / unit normalized joint lag
    "max_feedback_fraction_of_target": 1.0,
    "max_feedback_step_fraction_of_target": 0.02,  # per 20 ms control step
    # Sagittal feedback: pitch / COM-x / rates -> symmetric physical ankle+hip-pitch pattern.
    "kp_pitch": 0.6,                 # rad target / rad pitch error
    "kd_pitch": 0.04,                # rad target / (rad/s) pitch rate
    "kp_com_x": 4.0,                 # rad target / m COM-x error
    "kd_com_x": 0.8,                 # rad target / (m/s) COM-x velocity
    "max_sagittal_feedback_rad": 0.12,
    "max_sagittal_feedback_step_rad": 0.008,  # per 20 ms control step
    "ankle_share": 0.6,
    "hip_pitch_share": 0.4,
    # Target limits.
    "soft_clip_margin_rad": 0.05,
    "max_target_step_rad": 0.02,     # per 20 ms control step
    "max_abs_s_eff": 1.25,
    "min_abs_s_eff": -1.25,
}

THRESHOLDS = {
    "tilt_max_deg": 20.0,
    "soft_margin_preferred_rad": 0.05,
    "foot_slip_max_m": 0.005,
    "double_contact_normal_force_min_fraction_body_weight": 0.05,
    "feedback_persistent_clip_consecutive_steps": 10,
    "com_oscillation_hold_sign_changes": 4,
    "com_oscillation_hold_vel_abs_m_s": 0.002,
    "opposite_direction_tolerance_m": 0.001,
    "return_center_tolerance_m": 0.001,
    "return_failure_stop_tolerance_m": 0.002,
    "target_reached_fraction": 0.80,
    "direction_min_magnitude_m": 0.0005,
    "com_tracking_rms_max_m": 0.002,
    "com_tracking_peak_max_m": 0.004,
    "repeatability_max_diff_m": 0.001,
    "measurement_ref_force_diff_max_n": 1e-4,
    "measurement_com_weighted_error_max_m": 1e-5,
    "measurement_torque_field_diff_max_nm": 1e-5,
}


def _noop():
    pass


def _support_polygons_for_side(cpu_model, cpu_data, home_qpos, side: str):
    """Bottom 1 mm / 2 mm / full XY convex hull for one foot contact mesh."""
    cpu_data.qpos[:] = home_qpos
    mujoco.mj_forward(cpu_model, cpu_data)
    gid = sf._find_id(cpu_model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_collision")
    mid = cpu_model.geom_dataid[gid]
    adr = int(cpu_model.mesh_vertadr[mid])
    num = int(cpu_model.mesh_vertnum[mid])
    verts = cpu_model.mesh_vert[adr:adr + num]
    R = cpu_data.geom_xmat[gid].reshape(3, 3)
    p = cpu_data.geom_xpos[gid]
    world = verts @ R.T + p
    zmin = float(world[:, 2].min())
    polys = {}
    for label, th in (("bottom1mm", 0.001), ("bottom2mm", 0.002), ("full", 1.0)):
        pts = world[world[:, 2] <= zmin + th] if label != "full" else world
        hull = ConvexHull(pts[:, :2])
        poly = pts[hull.vertices, :2]
        cr = poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]
        if cr.sum() < 0:
            poly = poly[::-1]
        # area centroid of polygon
        x, y = poly[:, 0], poly[:, 1]
        x2, y2 = np.roll(x, -1), np.roll(y, -1)
        cr2 = x * y2 - x2 * y
        area = 0.5 * cr2.sum()
        cx = ((x + x2) * cr2).sum() / (6.0 * area) if abs(area) > 1e-12 else float(poly[:, 0].mean())
        cy = ((y + y2) * cr2).sum() / (6.0 * area) if abs(area) > 1e-12 else float(poly[:, 1].mean())
        polys[label] = {
            "poly": poly,
            "area_m2": float(abs(area)),
            "centroid": [float(cx), float(cy)],
            "z_min_m": zmin,
            "bbox_x_m": [float(poly[:, 0].min()), float(poly[:, 0].max())],
            "bbox_y_m": [float(poly[:, 1].min()), float(poly[:, 1].max())],
        }
    return polys


def _combined_polygon(left_poly, right_poly):
    pts = np.vstack([left_poly, right_poly])
    hull = ConvexHull(pts)
    poly = pts[hull.vertices]
    cr = poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]
    if cr.sum() < 0:
        poly = poly[::-1]
    area = 0.5 * abs(cr.sum())
    return {"poly": poly, "area_m2": float(area)}


def _smootherstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return 6.0 * u ** 5 - 15.0 * u ** 4 + 10.0 * u ** 3


def _smootherstep_derivative(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return 30.0 * u ** 2 * (1.0 - u) ** 2


def _build_schedule(level_mm: float, step_dt: float):
    """Per-control-step phase schedule for one level (same env, 2 cycles)."""
    n_init = max(1, round(TRAJ["initial_hold_s"] / step_dt))
    n_tr = max(1, round(TRAJ["transfer_s"] / step_dt))
    n_hold = max(1, round(TRAJ["hold_s"] / step_dt))
    n_ret = max(1, round(TRAJ["return_s"] / step_dt))
    n_pause = max(1, round(TRAJ["center_pause_s"] / step_dt))
    sched = []
    for _ in range(n_init):
        sched.append({"phase": "setup_home", "direction": None, "sign": 0, "cycle": 0, "s": 0.0, "ds_dt": 0.0})
    for cyc in range(1, int(TRAJ["cycles"]) + 1):
        for direction in TRAJ["directions"]:
            sign = 1 if direction == "left" else -1
            for k in range(n_tr):
                u = (k + 1) / n_tr
                sched.append({"phase": "transfer", "direction": direction, "sign": sign, "cycle": cyc,
                              "s": _smootherstep(u), "ds_dt": _smootherstep_derivative(u) / TRAJ["transfer_s"]})
            for _ in range(n_hold):
                sched.append({"phase": "hold", "direction": direction, "sign": sign, "cycle": cyc, "s": 1.0, "ds_dt": 0.0})
            for k in range(n_ret):
                u = (k + 1) / n_ret
                sched.append({"phase": "return", "direction": direction, "sign": sign, "cycle": cyc,
                              "s": 1.0 - _smootherstep(u), "ds_dt": -_smootherstep_derivative(u) / TRAJ["return_s"]})
            for _ in range(n_pause):
                sched.append({"phase": "center", "direction": direction, "sign": sign, "cycle": cyc, "s": 0.0, "ds_dt": 0.0})
    return sched


def _finite_tensor(t) -> bool:
    try:
        return bool(torch.isfinite(t).all().item())
    except Exception:
        return False


def run_m0(args):
    t0 = time.time()
    run_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else HERE / "runs" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_m0"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    # Isolate MuJoCo automatic log in this run dir before any model compile/env.
    os.chdir(run_dir)

    requested_levels = [float(x) for x in str(args.m0_levels_mm).split(",") if x.strip()]
    requested_levels = sorted(set(requested_levels))
    if args.no_15:
        requested_levels = [x for x in requested_levels if x < 15.0]
    for x in requested_levels:
        if x not in (5.0, 10.0, 15.0):
            raise SystemExit("M0 supports only staged COM target levels 5, 10, 15 mm (no 20 mm/grid).")

    cfg, cfg_meta = sf.build_smoke_cfg(1, args.seed, friction=args.friction)
    device = args.device
    env = sf.ManagerBasedRlEnv(cfg=cfg, device=device)
    robot = env.scene["robot"]
    action_term = env.action_manager.get_term("joint_pos")
    action_names = list(action_term.target_names)
    entity_names = sf._entity_joint_order(env, robot)
    if set(action_names) != set(entity_names):
        raise RuntimeError(f"Action names and entity joint names differ: {action_names} vs {entity_names}")
    if any(j not in action_names for j in MOVE_JOINTS):
        raise RuntimeError("MOVE_JOINTS must be present in action_names")
    action_idx = {n: i for i, n in enumerate(action_names)}
    entity_idx = {n: i for i, n in enumerate(entity_names)}
    move_action_indices = torch.tensor([action_idx[n] for n in MOVE_JOINTS], dtype=torch.long, device=device)

    # HOME from action offset (authoritative controller frame), verify vs env default.
    offset = action_term.offset
    if isinstance(offset, (int, float)):
        home_row = torch.full((len(action_names),), float(offset), dtype=torch.float32, device=device)
    else:
        off = offset.float()
        home_row = (off[0] if off.ndim == 2 else off).clone().to(device)
    home_by_name = {n: float(home_row[action_idx[n]].item()) for n in action_names}

    model = env.sim.mj_model
    act_names_model = [
        sf._normalize_name(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i))
        for i in range(model.nu)
    ]
    if len(act_names_model) != len(action_names):
        raise RuntimeError("Actuator count differs from action count")
    # Map actuator torque columns to joint names; action order was sorted to joint order.
    if act_names_model != action_names:
        if set(act_names_model) == set(action_names):
            act_col = {n: act_names_model.index(n) for n in action_names}
        else:
            raise RuntimeError(f"Cannot map actuator names {act_names_model} to action names {action_names}")
    else:
        act_col = {n: i for i, n in enumerate(action_names)}

    soft_lo_entity = robot.data.soft_joint_pos_limits[0, :, 0].float().cpu().numpy()
    soft_hi_entity = robot.data.soft_joint_pos_limits[0, :, 1].float().cpu().numpy()
    soft_by_name = {
        n: (float(soft_lo_entity[entity_idx[n]]), float(soft_hi_entity[entity_idx[n]]))
        for n in action_names
    }
    soft_lo_action = torch.tensor([soft_by_name[n][0] for n in action_names], dtype=torch.float32, device=device)
    soft_hi_action = torch.tensor([soft_by_name[n][1] for n in action_names], dtype=torch.float32, device=device)
    phys_by_name = {}
    for n in action_names:
        jid = sf._find_id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        phys_by_name[n] = (float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1]))
    phys_lo_action = torch.tensor([phys_by_name[n][0] for n in action_names], dtype=torch.float32, device=device)
    phys_hi_action = torch.tensor([phys_by_name[n][1] for n in action_names], dtype=torch.float32, device=device)

    soft_factor = float(getattr(cfg.scene.entities["robot"].articulation, "soft_joint_pos_limit_factor", 0.9))
    cpu_model, cpu_data = sf._load_cpu_model()
    home_qpos = sf._read_home_qpos(cpu_model)
    polys = {
        "left": _support_polygons_for_side(cpu_model, cpu_data, home_qpos, "left"),
        "right": _support_polygons_for_side(cpu_model, cpu_data, home_qpos, "right"),
    }
    double_poly = _combined_polygon(polys["left"]["bottom1mm"]["poly"], polys["right"]["bottom1mm"]["poly"])

    act_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
    calib_path = Path(getattr(act_cfg, "json_path", str(sf.BAM_CALIBRATION_PATH)))
    calib = json.loads(calib_path.read_text())
    kt, Rm = float(calib["kt"]), float(calib["R"])
    vin_range = tuple(getattr(act_cfg, "vin_range", ()))
    expected_force_limit = max(vin_range) * kt / Rm if vin_range else float("nan")
    calib_sha = sf._sha256(calib_path) if calib_path.is_file() else None
    force_range = np.asarray(model.actuator_forcerange, dtype=np.float64)
    model_force_limit = (
        np.max(np.abs(force_range), axis=1).tolist() if force_range.ndim == 2 else None
    )
    physics_dt = float(env.physics_dt)
    step_dt = float(env.step_dt)
    weight_n = float(np.sum(model.body_mass)) * 9.81
    contact_min_fn = THRESHOLDS["double_contact_normal_force_min_fraction_body_weight"] * weight_n

    home_root_pose = np.asarray([[0.0, 0.0, float(sf.WONDERDUCK_HOME_BASE_HEIGHT), 1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    home_joint_dict = [{n: home_by_name[n] for n in entity_names}]
    geom_min_z = sf.GeomMinZ(
        env, ["left_foot_collision", "right_foot_collision", "left_foot_upper_collision", "right_foot_upper_collision"]
    )

    # Endpoint kinematic metadata in action order.
    endpoint_by_key = {}
    for key, ep in M0_ENDPOINTS.items():
        dq = np.zeros(len(action_names), dtype=np.float64)
        for n, v in ep["dq"].items():
            dq[action_idx[n]] = float(v)
        endpoint_by_key[key] = {**ep, "dq_action": dq}

    rows_all = []
    stage_results = {}
    level_order = requested_levels
    levels_run = []
    stopped_early = False
    stop_reason_global = None
    previous_level_pass = {}

    for level_idx, level_mm in enumerate(level_order):
        key_level = int(round(level_mm))
        if key_level == 15:
            # Only allow 15 mm if both 5 and 10 mm preceded and passed with stable margin.
            if not (5 in previous_level_pass and previous_level_pass.get(5) and 10 in previous_level_pass and previous_level_pass.get(10)):
                stage_results[f"{key_level}mm"] = {
                    "level_mm": level_mm,
                    "status": "skipped_prior_levels_not_passed",
                    "prior_level_pass": dict(previous_level_pass),
                }
                continue
            stable10 = stage_results.get("10mm", {}).get("stability_for_15", {})
            if not stable10.get("stable", False):
                stage_results[f"{key_level}mm"] = {
                    "level_mm": level_mm,
                    "status": "skipped_level10_not_stable_for_15",
                    "level10_stability": stable10,
                }
                continue

        level_t0 = time.time()
        # Fresh deterministic reset to HOME for each level; single env only.
        env.reset(seed=args.seed)
        sf._write_states(env, robot, home_root_pose, home_joint_dict)
        cur = sf._measure(env, robot, geom_min_z, prev_com=None)
        init_com = cur["com"][0].detach().cpu().numpy().copy()
        init_rpy = np.asarray(cur["rpy_deg"][0], dtype=np.float64).copy()
        init_left_site = cur["left_site_pos"][0].detach().cpu().numpy().copy()
        init_right_site = cur["right_site_pos"][0].detach().cpu().numpy().copy()
        init_soft = float(cur["soft_min_margin"][0].item())
        init_tilt = float(cur["tilt_quat_deg"][0].item())
        base_roll_rad = math.radians(float(init_rpy[0]))
        base_pitch_rad = math.radians(float(init_rpy[1]))
        init_snapshot = {
            "com_m": [float(x) for x in init_com],
            "rpy_deg": [float(x) for x in init_rpy],
            "tilt_deg": init_tilt,
            "left_site_m": [float(x) for x in init_left_site],
            "right_site_m": [float(x) for x in init_right_site],
            "soft_min_margin_rad": init_soft,
            "left_fn_n": float(cur["left_fn"][0].item()),
            "right_fn_n": float(cur["right_fn"][0].item()),
            "encoder_bias_max_abs_rad": float(cur["bias_max"]),
        }

        schedule = _build_schedule(level_mm, step_dt)
        level_max_fb_m = FEEDBACK["max_feedback_fraction_of_target"] * (level_mm / 1000.0)
        level_max_fb_step_m = FEEDBACK["max_feedback_step_fraction_of_target"] * (level_mm / 1000.0)

        prev_applied = home_row.clone()
        prev_feedback_applied = 0.0
        prev_sagittal_applied = 0.0
        stage_rows = []
        global_stage_step = 0
        sched_idx = 0
        aborted = False
        in_recovery = False
        recovery_step = 0
        n_recovery = max(1, round(TRAJ["recovery_s"] / step_dt))
        recovery_meta = {"direction": None, "sign": 0, "cycle": 0, "start_s": 0.0}
        recovery_last_info = None
        first_hard_step = None
        first_hard_reasons = None
        first_stop_step = None
        first_stop_reasons = None
        all_hard_reasons = []
        all_stop_reasons = []
        hard_counts = {}
        stop_counts = {}
        min_soft = float("inf")
        min_phys = float("inf")
        min_soft_joint = None
        max_tilt = 0.0
        max_slip = {"left": 0.0, "right": 0.0}
        max_ratio = 0.0
        max_found = 0.0
        max_ref_diff = 0.0
        max_com_w_err = 0.0
        max_com_v_diff = 0.0
        max_torque_diff = 0.0
        feedback_clipped_steps = 0
        feedback_rate_limited_steps = 0
        target_soft_clipped_steps = 0
        target_rate_limited_steps = 0
        feedback_consecutive_clipped = 0
        max_feedback_consecutive_clipped = 0
        feedback_sagittal_clipped_steps = 0
        feedback_sagittal_rate_limited_steps = 0
        feedback_sagittal_consecutive_clipped = 0
        max_feedback_sagittal_consecutive_clipped = 0
        hold_vel_sign_changes = {}
        hold_prev_vel_sign = {}
        stop_triggered_here = False
        severe_here = False
        sensor_overflow_steps = 0
        measurement_invalid_steps = 0
        nan_steps = 0
        soft_margin_below_005_steps = 0
        cop_valid_steps = {"left": 0, "right": 0, "combined": 0}
        contact_steps = 0
        records_meta = []

        runtime_nonfinite = False
        while sched_idx < len(schedule) or in_recovery:
            global_stage_step += 1
            # ------------------------------------------------------------------
            # Build feedforward + low-gain actual-state feedback target
            # ------------------------------------------------------------------
            if in_recovery:
                phase = "recovery"
                u = (recovery_step + 1) / n_recovery
                s_ff = float(recovery_meta.get("start_s", 0.0)) * (1.0 - _smootherstep(u))
                ds_dt = 0.0
                direction = recovery_meta.get("direction")
                sign = int(recovery_meta.get("sign", 0))
                cycle = int(recovery_meta.get("cycle", 0))
            else:
                entry = schedule[sched_idx]
                sched_idx += 1
                phase = entry["phase"]
                direction = entry["direction"]
                sign = int(entry["sign"])
                cycle = int(entry["cycle"])
                s_ff = float(entry["s"])
                ds_dt = float(entry["ds_dt"])

            if sign == 0:
                ep = {
                    "dq": {n: 0.0 for n in MOVE_JOINTS},
                    "base_roll_deg": 0.0, "base_pitch_deg": 0.0,
                    "kinematic_com_y_m": 0.0, "kinematic_com_z_m": float(init_com[2]),
                }
                dq_action = torch.zeros_like(home_row)
            else:
                ep = endpoint_by_key[int(sign * level_mm)]
                dq_action = torch.tensor(ep["dq_action"], dtype=torch.float32, device=device)

            y_stage_m = sign * level_mm / 1000.0
            y_ff = float(init_com[1]) + s_ff * y_stage_m
            vy_ff = ds_dt * y_stage_m
            roll_target_rad = base_roll_rad + s_ff * math.radians(ep["base_roll_deg"])
            pitch_target_rad = base_pitch_rad + s_ff * math.radians(ep["base_pitch_deg"])
            target_com_x = float(init_com[0])
            target_com_y = y_ff
            target_com_z = float(init_com[2]) + s_ff * (ep["kinematic_com_z_m"] - float(init_com[2]))

            # Actual state from the previous measured step (not target readback).
            com_y_actual = float(cur["com"][0, 1].item())
            com_x_actual = float(cur["com"][0, 0].item())
            com_vy_actual = float(cur["com_vel_fd"][0, 1].item())
            com_vx_actual = float(cur["com_vel_fd"][0, 0].item())
            roll_actual_rad = math.radians(float(cur["rpy_deg"][0][0]))
            pitch_actual_rad = math.radians(float(cur["rpy_deg"][0][1]))
            angvel_y_actual = float(cur["ang_vel_b"][0, 1].item())

            # Lateral path-fraction feedback: COM-y, COM-y velocity, roll, and
            # actual-joint progress along the kinematic path.
            if sign != 0:
                roll_sign = 1.0 if ep["base_roll_deg"] > 0 else -1.0
                e_along = (y_ff - com_y_actual) * sign
                e_vel_along = (vy_ff - com_vy_actual) * sign
                e_roll_along = (roll_target_rad - roll_actual_rad) * roll_sign
                q_actual_entity = cur["joint_pos"][0].detach().cpu().numpy()
                q_actual_moved = np.array([q_actual_entity[entity_idx[n]] for n in MOVE_JOINTS])
                q_home_moved = np.array([home_by_name[n] for n in MOVE_JOINTS])
                dq_moved = np.array([ep["dq"][n] for n in MOVE_JOINTS])
                denom = float(np.dot(dq_moved, dq_moved))
                joint_progress = float(np.dot(q_actual_moved - q_home_moved, dq_moved) / denom) if denom > 1e-12 else 0.0
                joint_lag = s_ff - joint_progress
                fb_com_pos = FEEDBACK["kp_com_y"] * e_along
                fb_com_vel = FEEDBACK["kd_com_y"] * e_vel_along
                fb_roll = FEEDBACK["kp_roll_to_y"] * e_roll_along
                fb_joint = FEEDBACK["kp_joint_progress"] * joint_lag * (level_mm / 1000.0)
                fb_raw = fb_com_pos + fb_com_vel + fb_roll + fb_joint
                fb_clipped = abs(fb_raw) > level_max_fb_m
                fb_clamped = max(-level_max_fb_m, min(level_max_fb_m, fb_raw))
                delta_fb = fb_clamped - prev_feedback_applied
                delta_fb_limited = max(-level_max_fb_step_m, min(level_max_fb_step_m, delta_fb))
                fb_rate_limited = abs(delta_fb_limited - delta_fb) > 1e-12
                fb_applied = prev_feedback_applied + delta_fb_limited
                fb_joint_progress = joint_progress
                s_eff_raw = s_ff + fb_applied / max(level_mm / 1000.0, 1e-9)
                s_eff = max(FEEDBACK["min_abs_s_eff"], min(FEEDBACK["max_abs_s_eff"], s_eff_raw))
                s_eff_clipped = abs(s_eff - s_eff_raw) > 1e-12
            else:
                fb_com_pos = fb_com_vel = fb_roll = fb_joint = 0.0
                fb_raw = fb_clamped = fb_applied = 0.0
                fb_clipped = fb_rate_limited = False
                fb_joint_progress = float("nan")
                s_eff = 0.0
                s_eff_clipped = False
                prev_feedback_applied = 0.0

            # Sagittal posture feedback: pitch / COM-x / rates -> symmetric
            # physical ankle pair + symmetric physical hip-pitch pair.
            e_pitch_rad = pitch_actual_rad - pitch_target_rad
            e_com_x = com_x_actual - target_com_x
            sag_raw = (
                FEEDBACK["kp_pitch"] * e_pitch_rad
                + FEEDBACK["kd_pitch"] * angvel_y_actual
                + FEEDBACK["kp_com_x"] * e_com_x
                + FEEDBACK["kd_com_x"] * com_vx_actual
            )
            sag_clipped = abs(sag_raw) > FEEDBACK["max_sagittal_feedback_rad"]
            sag_clamped = max(
                -FEEDBACK["max_sagittal_feedback_rad"],
                min(FEEDBACK["max_sagittal_feedback_rad"], sag_raw),
            )
            delta_sag = sag_clamped - prev_sagittal_applied
            delta_sag_limited = max(
                -FEEDBACK["max_sagittal_feedback_step_rad"],
                min(FEEDBACK["max_sagittal_feedback_step_rad"], delta_sag),
            )
            sag_rate_limited = abs(delta_sag_limited - delta_sag) > 1e-12
            sag_applied = prev_sagittal_applied + delta_sag_limited

            target_desired = home_row + s_eff * dq_action
            target_desired = target_desired.clone()
            target_desired[action_idx["left_ankle"]] = target_desired[action_idx["left_ankle"]] + FEEDBACK["ankle_share"] * sag_applied
            target_desired[action_idx["right_ankle"]] = target_desired[action_idx["right_ankle"]] - FEEDBACK["ankle_share"] * sag_applied
            target_desired[action_idx["left_hip_pitch"]] = target_desired[action_idx["left_hip_pitch"]] + FEEDBACK["hip_pitch_share"] * sag_applied
            target_desired[action_idx["right_hip_pitch"]] = target_desired[action_idx["right_hip_pitch"]] - FEEDBACK["hip_pitch_share"] * sag_applied

            # Target clipboard: soft limits with reserve, then physical limits, then rate limit.
            target_soft = torch.minimum(
                torch.maximum(target_desired, soft_lo_action + FEEDBACK["soft_clip_margin_rad"]),
                soft_hi_action - FEEDBACK["soft_clip_margin_rad"],
            )
            target_soft = torch.minimum(torch.maximum(target_soft, phys_lo_action), phys_hi_action)
            soft_clipped_any = bool((target_soft != target_desired).any().item())
            delta_target = target_soft - prev_applied
            delta_limited = torch.clamp(delta_target, -FEEDBACK["max_target_step_rad"], FEEDBACK["max_target_step_rad"])
            target_rate_limited_any = bool((delta_limited != delta_target).any().item())
            applied = prev_applied + delta_limited
            if not _finite_tensor(applied):
                runtime_nonfinite = True
                applied = torch.nan_to_num(applied, nan=0.0, posinf=0.0, neginf=0.0)
            raw_action = sf._action_for_target(env, robot, applied.unsqueeze(0))
            if not _finite_tensor(raw_action):
                runtime_nonfinite = True

            # ------------------------------------------------------------------
            # Step and measure
            # ------------------------------------------------------------------
            env.step(raw_action)
            m = sf._measure(env, robot, geom_min_z, prev_com=cur["com"])

            left_pos = m["left_site_pos"][0].detach().cpu().numpy()
            right_pos = m["right_site_pos"][0].detach().cpu().numpy()
            left_slip = float(np.linalg.norm(left_pos[:2] - init_left_site[:2]))
            right_slip = float(np.linalg.norm(right_pos[:2] - init_right_site[:2]))
            max_slip["left"] = max(max_slip["left"], left_slip)
            max_slip["right"] = max(max_slip["right"], right_slip)
            com_now = m["com"][0].detach().cpu().numpy()
            com_vel_fd_now = m["com_vel_fd"][0].detach().cpu().numpy()
            com_vel_cvel_now = m["com_vel_cvel"][0].detach().cpu().numpy()
            rpy_now = np.asarray(m["rpy_deg"][0], dtype=np.float64)
            tilt_now = float(m["tilt_quat_deg"][0].item())
            tilt_grav_now = float(m["tilt_grav_deg"][0].item())
            angvel_now = m["ang_vel_b"][0].detach().cpu().numpy()
            soft_now = float(m["soft_min_margin"][0].item())
            phys_now = float(m["joint_min_margin"][0].item())
            soft_argmin = int(m["soft_margin_argmin"][0].item()) if m.get("soft_margin_per_joint") is not None else -1
            soft_joint_now = entity_names[soft_argmin] if 0 <= soft_argmin < len(entity_names) else ""
            min_soft = min(min_soft, soft_now)
            if soft_now == min_soft:
                min_soft_joint = soft_joint_now
            min_phys = min(min_phys, phys_now)
            max_tilt = max(max_tilt, tilt_now)
            max_ratio = max(max_ratio, float(m["actuator_max_ratio"][0].item()))
            max_torque_diff = max(max_torque_diff, float(m["torque_field_diff"]))
            max_com_w_err = max(max_com_w_err, float(m["com_weighted_err"]))
            com_v_diff = float(torch.linalg.norm(m["com_vel_fd"][0].cpu() - m["com_vel_cvel"][0].cpu()).item())
            max_com_v_diff = max(max_com_v_diff, com_v_diff)
            lcnt = float(m["left_count"][0].item())
            rcnt = float(m["right_count"][0].item())
            lfn = float(m["left_fn"][0].item())
            rfn = float(m["right_fn"][0].item())
            lfound = float(m["left_found_max"][0].item())
            rfound = float(m["right_found_max"][0].item())
            ofound = float(m["other_found_max"][0].item())
            max_found = max(max_found, lfound, rfound, ofound)
            ref_diff = max(float(m["ref_left_diff"][0].item()), float(m["ref_right_diff"][0].item()))
            max_ref_diff = max(max_ref_diff, ref_diff)
            lcop = m["left_cop"][0].detach().cpu().numpy()
            rcop = m["right_cop"][0].detach().cpu().numpy()
            lcop_valid = bool(m["left_stats"] and m["left_stats"].get("available") and bool(m["left_stats"]["has_cop"][0].item()))
            rcop_valid = bool(m["right_stats"] and m["right_stats"].get("available") and bool(m["right_stats"]["has_cop"][0].item()))
            combined_cop_valid = bool(lcop_valid and rcop_valid and (lfn + rfn) > 1e-8)
            if combined_cop_valid:
                wl = lfn / (lfn + rfn)
                combined_cop = wl * lcop + (1.0 - wl) * rcop
                cop_valid_steps["combined"] += 1
            else:
                combined_cop = np.array([np.nan, np.nan])
            if lcop_valid:
                cop_valid_steps["left"] += 1
            if rcop_valid:
                cop_valid_steps["right"] += 1
            if lcnt > 0 or rcnt > 0:
                contact_steps += 1
            left_cop_margin = sf._polygon_margin(polys["left"]["bottom1mm"]["poly"], lcop) if lcop_valid else float("nan")
            right_cop_margin = sf._polygon_margin(polys["right"]["bottom1mm"]["poly"], rcop) if rcop_valid else float("nan")
            com_margin_double = sf._polygon_margin(double_poly["poly"], com_now[:2])
            comb_cop_margin_double = sf._polygon_margin(double_poly["poly"], combined_cop) if combined_cop_valid else float("nan")
            other_count = float(m["other_count"][0].item())
            other_fn = float(m["other_fn"][0].item())
            self_found = float(m["self_collision_found"][0].item())
            sat99 = int(m["actuator_sat99"][0].item())
            sat95 = int(m["actuator_sat95"][0].item())
            overflow = bool(lfound > 16 or rfound > 16 or ofound > 128)
            if overflow:
                sensor_overflow_steps += 1

            jp = m["joint_pos"][0]
            jv = m["joint_vel"][0]
            af = m["actuator_force"][0].detach().cpu().numpy()
            com_ok = bool(torch.isfinite(m["com"]).all().item() and torch.isfinite(m["joint_pos"]).all().item()
                          and torch.isfinite(m["joint_vel"]).all().item()
                          and torch.isfinite(m["actuator_force"]).all().item()
                          and torch.isfinite(m["left_fn"]).all().item() and torch.isfinite(m["right_fn"]).all().item())
            cop_nan = (lcop_valid and not np.isfinite(lcop).all()) or (rcop_valid and not np.isfinite(rcop).all())
            nan_inf = bool((not com_ok) or cop_nan or runtime_nonfinite)
            if nan_inf:
                nan_steps += 1
            measurement_valid_step = bool(
                (not nan_inf) and (not overflow) and ref_diff <= THRESHOLDS["measurement_ref_force_diff_max_n"]
                and float(m["com_weighted_err"]) <= THRESHOLDS["measurement_com_weighted_error_max_m"]
                and float(m["torque_field_diff"]) <= THRESHOLDS["measurement_torque_field_diff_max_nm"]
            )
            if not measurement_valid_step:
                measurement_invalid_steps += 1
            if soft_now < THRESHOLDS["soft_margin_preferred_rad"]:
                soft_margin_below_005_steps += 1

            hard_reasons = []
            if nan_inf:
                hard_reasons.append("nan_inf")
            if not measurement_valid_step:
                hard_reasons.append("measurement_invalid")
            if lcnt <= 0 or rcnt <= 0 or lfn < contact_min_fn or rfn < contact_min_fn:
                hard_reasons.append("double_support_contact_lost")
            if other_count > 0 or other_fn > 1e-6:
                hard_reasons.append("other_body_ground_contact")
            if self_found > 0:
                hard_reasons.append("self_collision")
            if soft_now < 0.0:
                hard_reasons.append("soft_limit_exceeded")
            if phys_now <= 0.0:
                hard_reasons.append("physical_limit_exceeded")
            if sat99 > 0 or float(m["actuator_max_ratio"][0].item()) >= 0.99:
                hard_reasons.append("actuator_saturation")
            if max(left_slip, right_slip) > THRESHOLDS["foot_slip_max_m"]:
                hard_reasons.append("foot_slip_gt_5mm")
            if tilt_now > THRESHOLDS["tilt_max_deg"]:
                hard_reasons.append("torso_tilt_gt_20deg")
            if overflow:
                hard_reasons.append("sensor_overflow")

            stop_reasons = []
            # opposite direction check during hold or last part of transfer
            if phase in ("transfer", "hold") and direction is not None:
                rel_along = (float(com_now[1]) - float(init_com[1])) * (1 if direction == "left" else -1)
                if phase == "hold" and rel_along < -THRESHOLDS["opposite_direction_tolerance_m"]:
                    stop_reasons.append("com_response_opposite_direction")
                if phase == "transfer" and s_ff >= 0.999 and rel_along < -THRESHOLDS["opposite_direction_tolerance_m"]:
                    stop_reasons.append("com_response_opposite_direction")
            # feedback persistent clamp (lateral or sagittal)
            if not in_recovery and fb_clipped:
                feedback_consecutive_clipped += 1
                max_feedback_consecutive_clipped = max(max_feedback_consecutive_clipped, feedback_consecutive_clipped)
            else:
                feedback_consecutive_clipped = 0
            if not in_recovery and sag_clipped:
                feedback_sagittal_consecutive_clipped += 1
                max_feedback_sagittal_consecutive_clipped = max(
                    max_feedback_sagittal_consecutive_clipped, feedback_sagittal_consecutive_clipped
                )
            else:
                feedback_sagittal_consecutive_clipped = 0
            if not in_recovery and (
                feedback_consecutive_clipped >= THRESHOLDS["feedback_persistent_clip_consecutive_steps"]
                or feedback_sagittal_consecutive_clipped >= THRESHOLDS["feedback_persistent_clip_consecutive_steps"]
            ):
                stop_reasons.append("feedback_persistent_at_clamp")
            # hold COM velocity sign reversals / oscillation
            if phase == "hold" and direction is not None:
                key_hd = (cycle, direction)
                vy = float(com_vel_fd_now[1])
                if abs(vy) > THRESHOLDS["com_oscillation_hold_vel_abs_m_s"]:
                    sg = 1 if vy > 0 else -1
                    if key_hd in hold_prev_vel_sign and hold_prev_vel_sign[key_hd] != sg:
                        hold_vel_sign_changes[key_hd] = hold_vel_sign_changes.get(key_hd, 0) + 1
                    hold_prev_vel_sign[key_hd] = sg
                if hold_vel_sign_changes.get(key_hd, 0) >= THRESHOLDS["com_oscillation_hold_sign_changes"]:
                    stop_reasons.append("com_oscillation_in_hold")
            # cannot return to center (checked at last center pause step, or last return step)
            if phase == "center":
                # detect last center row for this (cycle, direction): next schedule entry changes cycle/dir or stage ends
                is_last_center = (
                    sched_idx >= len(schedule)
                    or schedule[sched_idx]["phase"] != "center"
                    or schedule[sched_idx]["direction"] != direction
                    or schedule[sched_idx]["cycle"] != cycle
                )
                if is_last_center and abs(float(com_now[1]) - float(init_com[1])) > THRESHOLDS["return_failure_stop_tolerance_m"]:
                    stop_reasons.append("cannot_return_to_center")
            if in_recovery:
                # Recovery is diagnostic/safety-return only; do not re-trigger abort gates.
                stop_reasons = []

            if not in_recovery:
                if fb_clipped:
                    feedback_clipped_steps += 1
                if fb_rate_limited:
                    feedback_rate_limited_steps += 1
                if sag_clipped:
                    feedback_sagittal_clipped_steps += 1
                if sag_rate_limited:
                    feedback_sagittal_rate_limited_steps += 1
                if soft_clipped_any:
                    target_soft_clipped_steps += 1
                if target_rate_limited_any:
                    target_rate_limited_steps += 1
            if hard_reasons:
                if first_hard_step is None:
                    first_hard_step = global_stage_step
                    first_hard_reasons = list(hard_reasons)
                for r in hard_reasons:
                    hard_counts[r] = hard_counts.get(r, 0) + 1
                    if r not in all_hard_reasons:
                        all_hard_reasons.append(r)
            if stop_reasons:
                if first_stop_step is None:
                    first_stop_step = global_stage_step
                    first_stop_reasons = list(stop_reasons)
                for r in stop_reasons:
                    stop_counts[r] = stop_counts.get(r, 0) + 1
                    if r not in all_stop_reasons:
                        all_stop_reasons.append(r)

            # Build row.
            exposure = abs(level_mm / 1000.0) if direction in ("left", "right") else float("nan")
            row = {
                "level_mm": level_mm,
                "stage_step": global_stage_step,
                "t_s": round(global_stage_step * step_dt, 6),
                "phase": phase,
                "direction": direction if direction is not None else "",
                "cycle": cycle,
                "com_x": float(com_now[0]), "com_y": float(com_now[1]), "com_z": float(com_now[2]),
                "com_vx_fd": float(com_vel_fd_now[0]), "com_vy_fd": float(com_vel_fd_now[1]), "com_vz_fd": float(com_vel_fd_now[2]),
                "com_vx_cvel": float(com_vel_cvel_now[0]), "com_vy_cvel": float(com_vel_cvel_now[1]), "com_vz_cvel": float(com_vel_cvel_now[2]),
                "com_target_x": float(target_com_x), "com_target_y": float(target_com_y), "com_target_z": float(target_com_z),
                "com_err_x_m": float(com_now[0] - target_com_x), "com_err_y_m": float(com_now[1] - target_com_y),
                "com_shift_y_from_home_m": float(com_now[1] - init_com[1]),
                "com_shift_x_from_home_m": float(com_now[0] - init_com[0]),
                "roll_deg": float(rpy_now[0]), "pitch_deg": float(rpy_now[1]), "yaw_deg": float(rpy_now[2]),
                "tilt_deg": tilt_now, "tilt_grav_deg": tilt_grav_now,
                "target_roll_deg": math.degrees(roll_target_rad), "target_pitch_deg": math.degrees(pitch_target_rad),
                "angvel_x_rad_s": float(angvel_now[0]), "angvel_y_rad_s": float(angvel_now[1]), "angvel_z_rad_s": float(angvel_now[2]),
                "s_ff": float(s_ff), "ds_dt": float(ds_dt), "s_eff": float(s_eff),
                "s_eff_clipped": bool(s_eff_clipped),
                "fb_com_position_m": float(fb_com_pos), "fb_com_velocity_m": float(fb_com_vel),
                "fb_roll_m": float(fb_roll), "fb_joint_progress_m": float(fb_joint),
                "fb_raw_m": float(fb_raw), "fb_clamped_m": float(fb_clamped), "fb_applied_m": float(fb_applied),
                "fb_clipped": bool(fb_clipped), "fb_rate_limited": bool(fb_rate_limited),
                "joint_progress_actual": (float(fb_joint_progress) if np.isfinite(fb_joint_progress) else float("nan")),
                "sag_pitch_error_rad": float(e_pitch_rad), "sag_com_x_error_m": float(e_com_x),
                "sag_angvel_y_rad_s": float(angvel_y_actual), "sag_com_vx_m_s": float(com_vx_actual),
                "sag_fb_raw_rad": float(sag_raw), "sag_fb_clamped_rad": float(sag_clamped),
                "sag_fb_applied_rad": float(sag_applied),
                "sag_fb_clipped": bool(sag_clipped), "sag_fb_rate_limited": bool(sag_rate_limited),
                "fb_ankle_phys_rad": float(FEEDBACK["ankle_share"] * sag_applied),
                "fb_hip_pitch_phys_rad": float(FEEDBACK["hip_pitch_share"] * sag_applied),
                "target_soft_clipped": bool(soft_clipped_any), "target_rate_limited": bool(target_rate_limited_any),
                "left_contact_count": lcnt, "left_normal_force_n": lfn,
                "left_ref_force_z_n": float(m["ref_left_fz"][0].item()), "left_found_max": lfound,
                "left_cop_x": float(lcop[0]), "left_cop_y": float(lcop[1]), "left_cop_valid": lcop_valid,
                "left_cop_margin_left_hull_m": float(left_cop_margin),
                "right_contact_count": rcnt, "right_normal_force_n": rfn,
                "right_ref_force_z_n": float(m["ref_right_fz"][0].item()), "right_found_max": rfound,
                "right_cop_x": float(rcop[0]), "right_cop_y": float(rcop[1]), "right_cop_valid": rcop_valid,
                "right_cop_margin_right_hull_m": float(right_cop_margin),
                "combined_cop_x": float(combined_cop[0]), "combined_cop_y": float(combined_cop[1]),
                "combined_cop_valid": combined_cop_valid,
                "combined_cop_margin_double_hull_m": float(comb_cop_margin_double),
                "left_foot_min_z_m": float(m["left_min_z"][0].item()),
                "right_foot_min_z_m": float(m["right_min_z"][0].item()),
                "left_foot_upper_min_z_m": float(m["left_upper_min_z"][0].item()),
                "right_foot_upper_min_z_m": float(m["right_upper_min_z"][0].item()),
                "left_foot_site_x": float(left_pos[0]), "left_foot_site_y": float(left_pos[1]), "left_foot_site_z": float(left_pos[2]),
                "right_foot_site_x": float(right_pos[0]), "right_foot_site_y": float(right_pos[1]), "right_foot_site_z": float(right_pos[2]),
                "left_foot_slip_m": left_slip, "right_foot_slip_m": right_slip,
                "com_margin_double_bottom1mm_m": float(com_margin_double),
                "other_body_contact_count": other_count, "other_body_force_n": other_fn,
                "other_body_found_max": ofound, "self_collision_found": self_found,
                "soft_min_margin_rad": soft_now, "soft_min_margin_joint": soft_joint_now,
                "joint_min_margin_rad": phys_now,
                "actuator_force_max_nm": float(m["actuator_force"][0].abs().max().item()),
                "qfrc_actuator_max_nm": float(m["qfrc_actuator"][0].abs().max().item()),
                "actuator_max_ratio": float(m["actuator_max_ratio"][0].item()),
                "actuator_sat95_count": sat95, "actuator_sat99_count": sat99,
                "torque_field_diff_nm": float(m["torque_field_diff"]),
                "ref_force_diff_n": ref_diff, "com_weighted_error_m": float(m["com_weighted_err"]),
                "com_vel_fd_vs_cvel_diff_m_s": com_v_diff,
                "sensor_overflow": overflow, "nan_inf": nan_inf, "measurement_valid": measurement_valid_step,
                "hard_safety_reasons": ";".join(hard_reasons),
                "stop_condition_reasons": ";".join(stop_reasons),
                "in_recovery": bool(in_recovery),
                "recovery_step": int(recovery_step if in_recovery else 0),
            }
            # Per-joint state / target / error / soft margin / torque.
            row.update(sf._joint_log_fields(m, 0, action_names, entity_names, applied))
            for nm in action_names:
                qi = entity_idx[nm]
                ai = action_idx[nm]
                actual_q = float(jp[qi].item())
                target_q = float(applied[ai].item())
                row[f"tracking_error_{nm}"] = target_q - actual_q
                row[f"torque_{nm}"] = float(af[act_col[nm]])
            rows_all.append(row)
            stage_rows.append(row)

            # Keep controller memory and state.
            prev_applied = applied.detach().clone()
            prev_feedback_applied = float(fb_applied)
            prev_sagittal_applied = float(sag_applied)
            cur = m

            # Recovery progression / abort handling.
            if in_recovery:
                recovery_step += 1
                recovery_last_info = {
                    "com_m": [float(x) for x in com_now],
                    "com_shift_y_m": float(com_now[1] - init_com[1]),
                    "tilt_deg": tilt_now,
                    "soft_min_margin_rad": soft_now,
                    "left_fn_n": lfn, "right_fn_n": rfn,
                    "hard_safety_reasons": list(hard_reasons),
                    "stop_condition_reasons": list(stop_reasons),
                }
                severe_during_recovery = bool(
                    "nan_inf" in hard_reasons
                    or "measurement_invalid" in hard_reasons
                    or "physical_limit_exceeded" in hard_reasons
                    or "other_body_ground_contact" in hard_reasons
                    or "self_collision" in hard_reasons
                    or tilt_now > 45.0
                )
                if severe_during_recovery or recovery_step >= n_recovery:
                    break
                continue

            if hard_reasons or stop_reasons:
                aborted = True
                stop_triggered_here = True
                if first_hard_step is None and hard_reasons:
                    pass
                # Determine whether recovery to HOME is attempted.
                severe = bool(
                    "nan_inf" in hard_reasons
                    or "measurement_invalid" in hard_reasons
                    or "physical_limit_exceeded" in hard_reasons
                    or "other_body_ground_contact" in hard_reasons
                    or "self_collision" in hard_reasons
                    or tilt_now > 45.0
                    or ("double_support_contact_lost" in hard_reasons and tilt_now > 30.0)
                )
                severe_here = severe
                if severe:
                    break
                # Stop current feedforward action and smoothly retract the
                # kinematic path scalar back to HOME with feedback still active.
                in_recovery = True
                recovery_step = 0
                recovery_meta = {
                    "direction": direction, "sign": sign, "cycle": cycle,
                    "start_s": s_ff,
                }
                recovery_last_info = None
                continue

        level_elapsed = time.time() - level_t0
        levels_run.append(level_mm)

        # Normal rows excluding recovery for stage analysis.
        normal_rows = [r for r in stage_rows if r["phase"] != "recovery"]
        recovery_rows = [r for r in stage_rows if r["phase"] == "recovery"]

        # Summaries per cycle/direction from normal rows.
        per_transfer = {}
        for cyc in range(1, int(TRAJ["cycles"]) + 1):
            for direction in TRAJ["directions"]:
                sign = 1 if direction == "left" else -1
                hold_rows = [r for r in normal_rows if r["cycle"] == cyc and r["direction"] == direction and r["phase"] == "hold"]
                transfer_rows = [r for r in normal_rows if r["cycle"] == cyc and r["direction"] == direction and r["phase"] == "transfer"]
                return_rows = [r for r in normal_rows if r["cycle"] == cyc and r["direction"] == direction and r["phase"] == "return"]
                center_rows = [r for r in normal_rows if r["cycle"] == cyc and r["direction"] == direction and r["phase"] == "center"]
                if not hold_rows:
                    per_transfer[f"cycle{cyc}_{direction}"] = {"status": "incomplete"}
                    continue
                target_shift = sign * level_mm / 1000.0
                hold_shift = np.array([r["com_shift_y_from_home_m"] for r in hold_rows])
                along = sign * hold_shift
                mean_shift = float(np.mean(hold_shift))
                mean_along = float(np.mean(along))
                min_along = float(np.min(along))
                max_along = float(np.max(along))
                direction_correct = bool(mean_along > 0 and abs(mean_shift) >= THRESHOLDS["direction_min_magnitude_m"])
                target_reached = bool(mean_along >= THRESHOLDS["target_reached_fraction"] * (level_mm / 1000.0))
                tr_rows = transfer_rows + hold_rows + return_rows
                err_y = np.array([r["com_err_y_m"] for r in tr_rows]) if tr_rows else np.array([np.nan])
                err_x = np.array([r["com_err_x_m"] for r in tr_rows]) if tr_rows else np.array([np.nan])
                com_tracking_rms = float(np.sqrt(np.nanmean(err_y ** 2))) if len(err_y) else float("nan")
                com_tracking_peak = float(np.nanmax(np.abs(err_y))) if len(err_y) else float("nan")
                if center_rows:
                    last_c = center_rows[-1]
                    return_residual_y = float(last_c["com_shift_y_from_home_m"])
                    return_residual_x = float(last_c["com_shift_x_from_home_m"])
                else:
                    return_residual_y = float("nan")
                    return_residual_x = float("nan")
                return_success = bool(
                    np.isfinite(return_residual_y) and np.isfinite(return_residual_x)
                    and abs(return_residual_y) <= THRESHOLDS["return_center_tolerance_m"]
                    and abs(return_residual_x) <= 0.002
                )
                # Hold stability / force and CoP relations.
                lfn_hold = np.array([r["left_normal_force_n"] for r in hold_rows])
                rfn_hold = np.array([r["right_normal_force_n"] for r in hold_rows])
                total_fn_hold = lfn_hold + rfn_hold
                # For left shift, left normal force should rise vs home and right fall; track asymmetry.
                left_share_hold = float(np.mean(lfn_hold / np.maximum(total_fn_hold, 1e-9)))
                hold_lcop = np.array([[r["left_cop_x"], r["left_cop_y"]] for r in hold_rows if r["left_cop_valid"]])
                hold_rcop = np.array([[r["right_cop_x"], r["right_cop_y"]] for r in hold_rows if r["right_cop_valid"]])
                hold_ccop = np.array([[r["combined_cop_x"], r["combined_cop_y"]] for r in hold_rows if r["combined_cop_valid"]])
                per_transfer[f"cycle{cyc}_{direction}"] = {
                    "status": "complete",
                    "target_shift_y_m": target_shift,
                    "mean_shift_y_m": mean_shift,
                    "mean_along_target_m": mean_along,
                    "min_along_target_m": min_along,
                    "max_along_target_m": max_along,
                    "direction_correct": direction_correct,
                    "target_reached_80pct": target_reached,
                    "peak_shift_y_m": float(np.max(np.abs(hold_shift))),
                    "com_tracking_rms_m": com_tracking_rms,
                    "com_tracking_peak_m": com_tracking_peak,
                    "com_tracking_error_x_peak_m": float(np.nanmax(np.abs(err_x))) if len(err_x) else float("nan"),
                    "return_residual_y_m": return_residual_y,
                    "return_residual_x_m": return_residual_x,
                    "return_success": return_success,
                    "hold_left_normal_force_mean_n": float(np.mean(lfn_hold)),
                    "hold_right_normal_force_mean_n": float(np.mean(rfn_hold)),
                    "hold_left_force_share_mean": left_share_hold,
                    "hold_min_left_normal_force_n": float(np.min(lfn_hold)),
                    "hold_min_right_normal_force_n": float(np.min(rfn_hold)),
                    "hold_mean_left_cop_xy_m": [float(x) for x in np.mean(hold_lcop, axis=0)] if len(hold_lcop) else None,
                    "hold_mean_right_cop_xy_m": [float(x) for x in np.mean(hold_rcop, axis=0)] if len(hold_rcop) else None,
                    "hold_mean_combined_cop_xy_m": [float(x) for x in np.mean(hold_ccop, axis=0)] if len(hold_ccop) else None,
                    "hold_mean_tilt_deg": float(np.mean([r["tilt_deg"] for r in hold_rows])),
                    "hold_max_tilt_deg": float(np.max([r["tilt_deg"] for r in hold_rows])),
                    "hold_min_soft_margin_rad": float(np.min([r["soft_min_margin_rad"] for r in hold_rows])),
                    "hold_max_left_slip_m": float(np.max([r["left_foot_slip_m"] for r in hold_rows])),
                    "hold_max_right_slip_m": float(np.max([r["right_foot_slip_m"] for r in hold_rows])),
                    "hold_max_abs_tracking_error_rad": float(np.max([
                        abs(r[f"tracking_error_{nm}"]) for r in hold_rows for nm in action_names
                    ])) if hold_rows else float("nan"),
                }

        # Repeatability between cycle1 and cycle2 per direction.
        repeat = {}
        for direction in TRAJ["directions"]:
            a = per_transfer.get(f"cycle1_{direction}", {})
            b = per_transfer.get(f"cycle2_{direction}", {})
            if a.get("status") == "complete" and b.get("status") == "complete":
                repeat[direction] = {
                    "mean_shift_diff_m": abs(a["mean_shift_y_m"] - b["mean_shift_y_m"]),
                    "mean_along_target_diff_m": abs(a["mean_along_target_m"] - b["mean_along_target_m"]),
                }
            else:
                repeat[direction] = {"status": "incomplete"}

        hard_safety_pass = bool(
            len(all_hard_reasons) == 0 and measurement_invalid_steps == 0 and nan_steps == 0
            and sensor_overflow_steps == 0
        )
        all_complete = all(
            per_transfer.get(f"cycle{c}_{d}", {}).get("status") == "complete"
            for c in range(1, int(TRAJ["cycles"]) + 1) for d in TRAJ["directions"]
        )
        dir_ok = all_complete and all(v.get("direction_correct", False) for v in per_transfer.values())
        target_ok = all_complete and all(v.get("target_reached_80pct", False) for v in per_transfer.values())
        return_ok = all_complete and all(v.get("return_success", False) for v in per_transfer.values())
        tracking_bounded = bool(
            len(normal_rows) > 0
            and float(np.sqrt(np.nanmean([r["com_err_y_m"] ** 2 for r in normal_rows]))) <= THRESHOLDS["com_tracking_rms_max_m"]
            and float(np.nanmax(np.abs([r["com_err_y_m"] for r in normal_rows]))) <= THRESHOLDS["com_tracking_peak_max_m"]
        )
        repeat_ok = all(
            repeat.get(d, {}).get("mean_along_target_diff_m", float("inf")) <= THRESHOLDS["repeatability_max_diff_m"]
            for d in TRAJ["directions"]
        )
        soft_quality_ok = bool(min_soft >= THRESHOLDS["soft_margin_preferred_rad"])
        no_feedback_persistent = bool(
            "feedback_persistent_at_clamp" not in all_stop_reasons
            and max_feedback_consecutive_clipped < THRESHOLDS["feedback_persistent_clip_consecutive_steps"]
            and max_feedback_sagittal_consecutive_clipped < THRESHOLDS["feedback_persistent_clip_consecutive_steps"]
        )
        no_com_oscillation = bool("com_oscillation_in_hold" not in all_stop_reasons)
        performance_pass = bool(
            all_complete and dir_ok and target_ok and return_ok and tracking_bounded and repeat_ok
            and no_feedback_persistent and no_com_oscillation and soft_quality_ok
        )
        level_pass = bool(hard_safety_pass and performance_pass and not aborted)

        recovery_summary = None
        if recovery_rows:
            last = recovery_rows[-1]
            final_ok = bool(
                np.isfinite(last["com_y"]) and abs(last["com_shift_y_from_home_m"]) <= 0.002
                and last["tilt_deg"] <= THRESHOLDS["tilt_max_deg"]
                and last["left_contact_count"] > 0 and last["right_contact_count"] > 0
                and last["left_normal_force_n"] >= contact_min_fn and last["right_normal_force_n"] >= contact_min_fn
                and last["soft_min_margin_rad"] >= 0.0 and last["joint_min_margin_rad"] > 0.0
                and last["other_body_contact_count"] == 0 and last["self_collision_found"] == 0
            )
            recovery_summary = {
                "attempted": True,
                "recovery_steps": len(recovery_rows),
                "final_com_shift_y_m": last["com_shift_y_from_home_m"],
                "final_tilt_deg": last["tilt_deg"],
                "final_soft_min_margin_rad": last["soft_min_margin_rad"],
                "final_left_fn_n": last["left_normal_force_n"],
                "final_right_fn_n": last["right_normal_force_n"],
                "final_other_body_contact_count": last["other_body_contact_count"],
                "final_self_collision_found": last["self_collision_found"],
                "criteria_back_home_double_support_20deg": final_ok,
            }

        # Initial HOME force distribution for relations.
        stage_result = {
            "level_mm": level_mm,
            "status": "aborted_safety" if aborted else ("completed" if all_complete else "incomplete"),
            "elapsed_s": level_elapsed,
            "initial_home_snapshot": init_snapshot,
            "hard_safety_pass": hard_safety_pass,
            "performance_pass": performance_pass,
            "level_pass": level_pass,
            "aborted": aborted,
            "first_hard_safety_step": first_hard_step,
            "first_hard_safety_reasons": first_hard_reasons,
            "all_hard_safety_reasons": all_hard_reasons,
            "hard_safety_reason_counts": hard_counts,
            "first_stop_condition_step": first_stop_step,
            "first_stop_condition_reasons": first_stop_reasons,
            "all_stop_condition_reasons": all_stop_reasons,
            "stop_condition_counts": stop_counts,
            "per_transfer": per_transfer,
            "repeatability_cycle1_vs_cycle2": repeat,
            "performance_checks": {
                "direction_correct_all": dir_ok,
                "target_reached_80pct_all": target_ok,
                "return_success_all": return_ok,
                "tracking_bounded": tracking_bounded,
                "repeatability_ok": repeat_ok,
                "soft_margin_min_ge_0.05": soft_quality_ok,
                "no_feedback_persistent_clamp": no_feedback_persistent,
                "no_com_oscillation_in_hold": no_com_oscillation,
            },
            "stage_max": {
                "max_tilt_deg": max_tilt,
                "max_left_foot_slip_m": max_slip["left"],
                "max_right_foot_slip_m": max_slip["right"],
                "max_actuator_ratio": max_ratio,
                "max_found_count": max_found,
                "max_ref_force_diff_n": max_ref_diff,
                "max_com_weighted_error_m": max_com_w_err,
                "max_com_vel_fd_vs_cvel_diff_m_s": max_com_v_diff,
                "max_torque_field_diff_nm": max_torque_diff,
            },
            "stage_min": {
                "min_soft_margin_rad": min_soft,
                "min_soft_margin_joint": min_soft_joint,
                "min_physical_margin_rad": min_phys,
            },
            "counts": {
                "hard_violation_steps": int(sum(1 for r in normal_rows if r["hard_safety_reasons"])),
                "stop_violation_steps": int(sum(1 for r in normal_rows if r["stop_condition_reasons"])),
                "sensor_overflow_steps": sensor_overflow_steps,
                "measurement_invalid_steps": measurement_invalid_steps,
                "nan_steps": nan_steps,
                "soft_margin_below_0.05_steps": soft_margin_below_005_steps,
                "feedback_clipped_steps": feedback_clipped_steps,
                "feedback_rate_limited_steps": feedback_rate_limited_steps,
                "feedback_max_consecutive_clipped_steps": max_feedback_consecutive_clipped,
                "feedback_sagittal_clipped_steps": feedback_sagittal_clipped_steps,
                "feedback_sagittal_rate_limited_steps": feedback_sagittal_rate_limited_steps,
                "feedback_sagittal_max_consecutive_clipped_steps": max_feedback_sagittal_consecutive_clipped,
                "target_soft_clipped_steps": target_soft_clipped_steps,
                "target_rate_limited_steps": target_rate_limited_steps,
                "cop_valid_steps_left": cop_valid_steps["left"],
                "cop_valid_steps_right": cop_valid_steps["right"],
                "cop_valid_steps_combined": cop_valid_steps["combined"],
                "contact_steps": contact_steps,
                "total_steps": len(stage_rows),
                "normal_steps": len(normal_rows),
                "recovery_steps": len(recovery_rows),
            },
            "recovery": recovery_summary,
        }
        # Stability gate for trying 15 mm.
        if key_level == 10:
            stable = bool(
                level_pass and max_tilt <= 15.0 and min_soft >= 0.08
                and max(max_slip["left"], max_slip["right"]) <= 0.002
                and feedback_clipped_steps == 0 and no_com_oscillation
            )
            stage_result["stability_for_15"] = {
                "stable": stable,
                "criteria": {
                    "level_pass": level_pass,
                    "max_tilt_le_15deg": max_tilt <= 15.0,
                    "min_soft_margin_ge_0.08rad": min_soft >= 0.08,
                    "max_slip_le_2mm": max(max_slip["left"], max_slip["right"]) <= 0.002,
                    "feedback_clipped_steps_zero": feedback_clipped_steps == 0,
                    "no_com_oscillation": no_com_oscillation,
                },
                "observed": {
                    "max_tilt_deg": max_tilt,
                    "min_soft_margin_rad": min_soft,
                    "max_slip_m": max(max_slip["left"], max_slip["right"]),
                    "feedback_clipped_steps": feedback_clipped_steps,
                },
            }
        stage_results[f"{key_level}mm"] = stage_result
        previous_level_pass[key_level] = level_pass
        if not level_pass or aborted:
            stopped_early = True
            stop_reason_global = (
                "aborted_safety_or_stop_condition" if aborted
                else "level_performance_or_stability_gate_not_passed"
            )
            break

    # 15 mm skipped if not in requested list; record explicit summary fields.
    for lv in [5, 10, 15]:
        k = f"{int(lv)}mm"
        if k not in stage_results:
            if lv not in requested_levels:
                stage_results[k] = {"level_mm": float(lv), "status": "not_requested"}
            else:
                stage_results[k] = {"level_mm": float(lv), "status": "not_run_prior_gate_stopped"}

    csv_path = run_dir / "m0_metrics.csv"
    if rows_all:
        fields = list(rows_all[0].keys())
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in rows_all:
                w.writerow(row)

    # Analysis summary for the user's M0 questions.
    level_analysis = {}
    for lv in [5, 10, 15]:
        sr = stage_results.get(f"{int(lv)}mm", {})
        if sr.get("status") in ("completed", "aborted_safety", "incomplete"):
            pt = sr.get("per_transfer", {})
            dirs = {}
            for d in TRAJ["directions"]:
                vals = [v for k, v in pt.items() if k.endswith("_" + d) and v.get("status") == "complete"]
                if vals:
                    dirs[d] = {
                        "mean_hold_shift_y_m_by_cycle": [v["mean_shift_y_m"] for v in vals],
                        "max_abs_shift_y_m": max(abs(v["mean_shift_y_m"]) for v in vals),
                        "mean_com_tracking_rms_m": float(np.mean([v["com_tracking_rms_m"] for v in vals])),
                        "mean_com_tracking_peak_m": float(np.mean([v["com_tracking_peak_m"] for v in vals])),
                        "return_residual_y_m": [v["return_residual_y_m"] for v in vals],
                        "mean_hold_left_force_n": float(np.mean([v["hold_left_normal_force_mean_n"] for v in vals])),
                        "mean_hold_right_force_n": float(np.mean([v["hold_right_normal_force_mean_n"] for v in vals])),
                        "mean_hold_combined_cop_y_m": [
                            v["hold_mean_combined_cop_xy_m"][1]
                            for v in vals if v.get("hold_mean_combined_cop_xy_m") is not None
                        ],
                    }
            level_analysis[f"{int(lv)}mm"] = {
                "status": sr.get("status"),
                "level_pass": sr.get("level_pass"),
                "directions": dirs,
            }

    summary = {
        "run": {
            "mode": "m0_double_support_lateral_weight_shift",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "output_dir": str(run_dir),
            "seed": int(args.seed),
            "num_envs": 1,
            "requested_levels_mm": requested_levels,
            "levels_run_mm": levels_run,
            "stopped_early": stopped_early,
            "stop_reason_global": stop_reason_global,
            "elapsed_s": time.time() - t0,
            "device": str(env.device),
            "mujoco_log_location": str(run_dir / "MUJOCO_LOG.TXT"),
            "m0_only_no_ppo_no_m1_no_lift": True,
        },
        "config": sf._jsonable(cfg_meta),
        "physics_timing": {
            "physics_dt": physics_dt, "step_dt": step_dt,
            "physics_hz": 1.0 / physics_dt, "control_hz": 1.0 / step_dt,
            "decimation": int(cfg.decimation),
            "contact_profile": "ground (make_stand_config play=True; get_wonderduck_contact_spec)",
            "terrain": "plane", "friction": float(args.friction),
            "random_perturbations": "none",
        },
        "actuator_config": {
            "calibration_path": str(calib_path), "calibration_sha256": calib_sha,
            "expected_sha256": sf.BAM_CALIBRATION_SHA256, "kt": kt, "R": Rm,
            "delay_min_lag": getattr(act_cfg, "delay_min_lag", None),
            "delay_max_lag": getattr(act_cfg, "delay_max_lag", None),
            "delay_update_period": getattr(act_cfg, "delay_update_period", None),
            "delay_hold_prob": getattr(act_cfg, "delay_hold_prob", None),
            "delay_per_env_phase": getattr(act_cfg, "delay_per_env_phase", None),
            "kp_fw": getattr(act_cfg, "kp_fw", None),
            "vin_range": list(vin_range) if vin_range else None,
            "expected_force_limit_nm": expected_force_limit,
            "model_force_limits_nm": model_force_limit,
            "action_names": action_names, "entity_joint_names": entity_names,
            "model_actuator_names": act_names_model,
            "soft_limit_factor": soft_factor,
        },
        "support_polygons": {
            side: {
                label: {
                    "area_m2": v["area_m2"],
                    "centroid_m": v["centroid"],
                    "z_min_m": v["z_min_m"],
                    "bbox_x_m": v["bbox_x_m"],
                    "bbox_y_m": v["bbox_y_m"],
                    "polygon_xy_m": [[float(a), float(b)] for a, b in v["poly"]],
                }
                for label, v in polys[side].items()
            }
            for side in ("left", "right")
        },
        "double_support_polygon_bottom1mm": {
            "area_m2": double_poly["area_m2"],
            "polygon_xy_m": [[float(a), float(b)] for a, b in double_poly["poly"]],
        },
        "controller_definition": {
            "name": "M0 smooth feedforward trajectory + low-gain actual-state feedback + clamps/rate limits",
            "feedforward": {
                "source": "CPU kinematic least-squares IK, both feet locked flat at HOME; head/neck and hip_yaw fixed HOME; base yaw=0; soft margin>=0.06 rad",
                "controlled_joints": list(MOVE_JOINTS),
                "other_joints": "held at HOME",
                "trajectory_shape": "smootherstep (quintic smoothstep) transfer/return; zero velocity/acceleration at segment endpoints",
                "endpoints": sf._jsonable(M0_ENDPOINTS),
                "schedule": TRAJ,
            },
            "feedback": {
                "state_inputs": [
                    "actual whole-body COM xy (subtree_com)",
                    "actual whole-body COM xy velocity (FD of subtree_com)",
                    "actual root roll/pitch and body-frame angular velocity",
                    "actual joint positions projected onto feedforward joint path (joint_progress_actual)",
                ],
                "feedback_terms": {
                    "lateral_path_fraction": "kp_com_y*(y_target-y_actual)*sign + kd_com_y*(vy_target-vy_actual)*sign + kp_roll_to_y*(roll_target-roll_actual)*roll_sign + kp_joint_progress*(s_ff-joint_progress)*target_amplitude",
                    "sagittal_pattern": "kp_pitch*(pitch_actual-pitch_target) + kd_pitch*pitch_rate + kp_com_x*(com_x_actual-com_x_target) + kd_com_x*com_vx; applied as symmetric physical ankle pair (left +, right -; 60%) and hip-pitch pair (left +, right -; 40%)",
                },
                "gains": FEEDBACK,
                "feedback_active_phases": ["setup_home(sagittal)", "transfer", "hold", "return", "center", "recovery"],
                "limit_notes": "lateral feedback clamp = 100% of nominal target COM amplitude; lateral feedback rate limit = 2% of nominal target per control step; sagittal feedback clamp = 0.12 rad and step limit = 0.008 rad; s_eff clipped [-1.25,1.25]; joint targets soft-limit clipped at 0.05 rad reserve and rate-limited 0.02 rad/step",
            },
            "safety": {
                "smooth_recovery_to_home": "on non-severe hard safety/stop violation: stop feedforward, smoothly ramp commanded target back to HOME over 1.0 s; no further stages/levels",
                "severe_stop": "NaN/Inf, invalid measurement, physical limit, other-body ground contact, self-collision, tilt>45 deg (or contact loss with tilt>30 deg): stop immediately without further stepping",
            },
        },
        "thresholds": THRESHOLDS,
        "stage_results": stage_results,
        "analysis": level_analysis,
        "measurement_notes": {
            "com_velocity_primary": "subtree_com finite difference at 50 Hz (m/s)",
            "com_velocity_crosscheck": "cvel[root].linear per step (m/s)",
            "cop_interpretation": "CoP reported only when per-foot contact sensor has valid contact/force/geometry and has_cop; NaN otherwise",
            "contact_force_crosscheck": "reconstructed vertical force vs feet_ground_contact netforce; ref_force_diff_n logged",
            "hard_safety_conditions": [
                "double support contact valid (both feet contact count>0 and normal force >=5% body weight)",
                "no other-body ground contact; no self-collision",
                "no soft-limit excursion; no physical-limit excursion",
                "no actuator saturation (sat99=0 and max ratio<0.99)",
                "no NaN/Inf; no sensor overflow; measurement_valid every step",
                "left/right foot slip <=5 mm",
                "torso tilt <=20 deg",
            ],
            "preferred_safety_quality": "soft-limit margin >=0.05 rad (tracked; not itself counted as hard violation unless negative)",
            "performance_notes": "direction_correct, target_reached_80pct, return_success, training_error bounded, repeatability, no feedback persistent clip/oscillation, min soft margin>=0.05",
        },
        "artifacts": {"metrics_csv": str(csv_path), "summary_json": str(run_dir / "m0_summary.json")},
    }
    (run_dir / "m0_summary.json").write_text(json.dumps(sf._jsonable(summary), indent=2, ensure_ascii=False))
    print(json.dumps(sf._jsonable({
        "run": summary["run"],
        "stage_status": {k: {kk: vv for kk, vv in v.items() if kk in (
            "level_mm", "status", "hard_safety_pass", "performance_pass", "level_pass", "aborted",
            "first_hard_safety_step", "first_hard_safety_reasons", "all_hard_safety_reasons",
            "first_stop_condition_step", "first_stop_condition_reasons", "all_stop_condition_reasons",
            "performance_checks", "recovery", "stability_for_15"
        )} for k, v in stage_results.items()},
        "artifacts": summary["artifacts"],
    }), indent=2, ensure_ascii=False))
    return 0 if all(stage_results.get(f"{int(lv)}mm", {}).get("level_pass", False) for lv in levels_run) else 1


def main():
    ap = argparse.ArgumentParser(description="Minimal M0 double-support lateral COM/CoP weight-shift validation")
    ap.add_argument("--m0", action="store_true", help="Run M0 double-support M0 validation (only this mode is implemented here)")
    ap.add_argument("--m0-levels-mm", default="5,10,15", help="Staged nominal COM targets in mm (only 5,10,15 allowed; default 5,10,15 with conditional gate for 15)")
    ap.add_argument("--no-15", action="store_true", help="Do not attempt 15 mm even if 5 and 10 mm pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--friction", type=float, default=1.0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if not args.m0:
        raise SystemExit("Only --m0 is authorized/implemented in this M0 script; M1+ and grids are not implemented.")
    raise SystemExit(run_m0(args))


if __name__ == "__main__":
    main()
