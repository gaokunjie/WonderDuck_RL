#!/usr/bin/env python3
"""Vectorized GPU batch pose/controller search for L-M1a under BAM dynamics.

New independent experiment (does not modify formal source/config/model or prior
L-M0/L-M1a results). Uses mjlab ManagerBasedRlEnv with num_envs>=256 on cuda:0
(Warp), same isolated WonderDuck stand stack as L-M1a (fixed friction 1.0,
ground contacts, official BAM calibration SHA dc24ebc6..., sampled vin in
(6.5, 8.2), delay 3-6, 50 Hz). Each env holds one candidate pose with vectorized
outer joint-space P/I + per-env left_hip_roll feedforward; initial state is the
candidate kinematic pose with left foot flat on ground (CPU prefilter).

Search dimensions: 14 leg/head target joints + controller ff_lhr, kp, ki,
support-leg ki scale. Objective/feasibility thresholds are the L-M1a pre-set
ones (no relaxation): right share <50% BW; right foot light contact; COM margin
mean >=1.0 mm / min >=0; left_hip_roll soft margin >=0.03 rad; all soft >=0.03;
torque ratio <=0.30; no other contacts/self collision; no NaN; tilt <=35 deg;
tracking error (left_hip_roll) <=0.02 rad screening target (~0.01 desired).
"""
from __future__ import annotations

import os, sys, json, math, time, argparse, csv, gc
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import mujoco
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # /home/kelly/WonderDuck_RL
SF_DIR = ROOT / "learning/labs/stage6_stance_left_feasibility"
sys.path.insert(0, str(SF_DIR))
import stance_feasibility as sf
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (
    WONDERDUCK_HOME_BASE_HEIGHT, get_wonderduck_contact_spec)

JOINT_NAMES = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
               "neck_pitch", "head_pitch", "head_yaw", "head_roll",
               "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
LEFT_LEG_IDX = [0, 1, 2, 3, 4]
HOME_Q = np.array([-0.010737865515, -0.073631077819, -0.386563158547, 0.0, 0.386563158547182,
                   0.411106851153, 0.349747619638, 0.0, 0.0,
                   0.010737865515, 0.073631077819, 0.386563158547, 0.0, -0.386563158547182])

POSE_LO = np.array([-0.10, 0.300, -0.70, -0.40, -0.05, 0.15, -0.15, 0.00, 0.08,
                    -0.10, 0.45, 0.00, -0.30, -0.60])
POSE_HI = np.array([0.05, 0.365, 0.00, 0.65, 0.75, 0.65, 0.35, 0.40, 0.235,
                    0.28, 0.60, 0.70, 0.40, 0.00])
CTRL_LO = np.array([-0.20, 1.5, 0.3, 1.0])   # ff_lhr, kp, ki, support_ki_scale
CTRL_HI = np.array([0.02, 3.0, 1.2, 2.5])
SEED_POSES = np.array([
    # C4
    [-0.107, 0.366, -0.212, 0.446, 0.643, 0.346, 0.115, 0.032, 0.222, -0.030, 0.592, 0.487, -0.015, -0.390],
    # C4F
    [-0.107, 0.331, -0.212, 0.446, 0.643, 0.346, 0.115, 0.35, 0.222, -0.0261, 0.5826, 0.4603, -0.0847, -0.4383],
    # C4E
    [-0.107, 0.332, -0.212, 0.446, 0.643, 0.346, 0.115, 0.35, 0.222, 0.20, 0.54, 0.35, -0.033, -0.4045],
    # C4B
    [-0.103, 0.3321, -0.3789, 0.2837, 0.6169, 0.2937, 0.0156, 0.2281, 0.1989, -0.142, 0.5608, 0.6722, 0.0368, -0.173],
    # C4D
    [-0.0743, 0.3236, -0.3213, 0.5609, 0.7168, 0.4396, 0.1565, 0.332, 0.213, 0.2644, 0.5684, 0.0296, 0.2216, -0.1135],
    # L-M0 endpoint
    [-0.0162, 0.3309, -0.1361, 0.4884, 0.6166, 0.4111, 0.3497, 0.032, 0.222, 0.0058, 0.4681, 0.4435, 0.0895, -0.3547],
])
POSE_SIGMA = np.array([0.015, 0.012, 0.06, 0.08, 0.06, 0.05, 0.05, 0.04, 0.025,
                       0.05, 0.03, 0.06, 0.06, 0.05])


class CPUFilter:
    def __init__(self):
        spec = get_wonderduck_contact_spec()
        self.m = spec.compile(); self.d = mujoco.MjData(self.m)
        self.m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.JN = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, self.m.njnt)]
        assert self.JN == JOINT_NAMES, (self.JN, JOINT_NAMES)
        self.QA = np.array([self.m.jnt_qposadr[j] for j in range(1, self.m.njnt)])
        RNG = np.array([self.m.jnt_range[j] for j in range(1, self.m.njnt)])
        mid = (RNG[:, 0] + RNG[:, 1]) / 2; half = (RNG[:, 1] - RNG[:, 0]) / 2 * 0.9
        self.SOFT = np.stack([mid - half, mid + half], 1)
        self.PHYS = RNG
        self.home_qpos = np.array([0, 0, WONDERDUCK_HOME_BASE_HEIGHT, 1, 0, 0, 0, *HOME_Q])
        self.lf = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "left_foot")
        self.rf = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "right_foot")
        self.rfg = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_collision")
        self.lfg = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_collision")
        self.d.qpos[:] = self.home_qpos; mujoco.mj_forward(self.m, self.d)
        self.lfp = self.d.xpos[self.lf].copy(); self.Rlf = self._q2R(self.d.xquat[self.lf])
        self.home_rf_pos = self.d.xpos[self.rf].copy()
        Vl = self._gwv(self.lfg)
        pts = Vl[Vl[:, 2] <= Vl[:, 2].min() + 1e-3][:, :2]
        self.hull = ConvexHull(pts)
        self.A_h = self.hull.equations[:, :2]; self.b_h = self.hull.equations[:, 2]
        mid = self.m.geom_dataid[self.rfg]
        self.rf_verts = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]].copy()

    @staticmethod
    def _q2R(q): return Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    @staticmethod
    def _R2q(Rm):
        q = Rot.from_matrix(Rm).as_quat(); return np.array([q[3], q[0], q[1], q[2]])

    def _gwv(self, g):
        mid = self.m.geom_dataid[g]; va = self.m.mesh_vertadr[mid]; nv = self.m.mesh_vertnum[mid]
        return self.m.mesh_vert[va:va + nv] @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]

    def solve(self, pose14):
        qL, qH, qR = pose14[:5], pose14[5:9], pose14[9:14]
        self.d.qpos[:] = self.home_qpos; self.d.qpos[0:3] = 0; self.d.qpos[3:7] = [1, 0, 0, 0]
        self.d.qpos[self.QA[0:5]] = qL; self.d.qpos[self.QA[5:9]] = qH; self.d.qpos[self.QA[9:14]] = qR
        mujoco.mj_kinematics(self.m, self.d)
        prel = self.d.xpos[self.lf].copy(); Rrel = self._q2R(self.d.xquat[self.lf])
        Rb = self.Rlf @ Rrel.T; pb = self.lfp - Rb @ prel
        self.d.qpos[0:3] = pb; self.d.qpos[3:7] = self._R2q(Rb)
        mujoco.mj_forward(self.m, self.d)
        com = self.d.subtree_com[1].copy()
        margin = float(np.min(-(self.A_h @ com[:2] + self.b_h)))
        rfz = float((self.rf_verts @ self.d.geom_xmat[self.rfg].reshape(3, 3).T + self.d.geom_xpos[self.rfg])[:, 2].min())
        sm = np.minimum(pose14 - self.SOFT[:, 0], self.SOFT[:, 1] - pose14)
        rf_dxy = float(np.linalg.norm((self.d.xpos[self.rf] - self.home_rf_pos)[:2]))
        return {"root_pose": np.array([pb[0], pb[1], pb[2], self.d.qpos[3], self.d.qpos[4], self.d.qpos[5], self.d.qpos[6]]),
                "margin": margin, "rfz": rfz, "soft_min": float(sm.min()), "soft": sm,
                "com": com.copy(), "rpy": Rot.from_matrix(Rb).as_euler('xyz', degrees=True),
                "rf_dxy": rf_dxy}


def sample_population(rng, n, cf, top=None, gen=0, seed_poses=SEED_POSES):
    """Generate up to n statically valid candidates (pose14 + ctrl4)."""
    out = []; attempts = 0
    max_attempts = max(4000, n * 40)
    while len(out) < n and attempts < max_attempts:
        attempts += 1
        # pose
        if top is not None and rng.random() < 0.55:
            base = top[rng.integers(len(top))]
            scale = max(0.15, 1.0 / (1.0 + 0.6 * gen))
            sig = POSE_SIGMA * scale * rng.uniform(0.3, 1.5, 14)
            pose = np.clip(base["pose"] + rng.normal(0, sig), POSE_LO, POSE_HI)
        elif rng.random() < 0.80:
            base = seed_poses[rng.integers(len(seed_poses))]
            sig = POSE_SIGMA * rng.uniform(0.5, 2.0, 14)
            pose = np.clip(base + rng.normal(0, sig), POSE_LO, POSE_HI)
        else:
            pose = rng.uniform(POSE_LO, POSE_HI)
        res = cf.solve(pose)
        if res["soft_min"] < 0.03 or not (-0.001 <= res["rfz"] <= 0.004) or res["margin"] < 0.0005:
            continue
        if res.get("rf_dxy", 0.0) > 0.010:  # keep target right-foot displacement <= 10 mm to limit actual slip
            continue
        # controller
        if top is not None and rng.random() < 0.55:
            b = top[rng.integers(len(top))]["ctrl"]
            ctrl = np.clip(b + rng.normal(0, 0.05, 4) * np.array([0.4, 0.5, 0.3, 0.4]), CTRL_LO, CTRL_HI)
        else:
            ctrl = rng.uniform(CTRL_LO, CTRL_HI)
        out.append({"pose": pose, "ctrl": ctrl, "static": res})
    return out, attempts


def build_env(n, seed):
    cfg, meta = sf.build_smoke_cfg(n, seed, friction=1.0)
    env = sf.ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    robot = env.scene["robot"]
    at = env.action_manager.get_term("joint_pos")
    action_names = list(at.target_names)
    entity_names = sf._entity_joint_order(env, robot)
    assert action_names == entity_names == JOINT_NAMES, (action_names, entity_names)
    offset = at.offset
    if offset.ndim == 2:
        offset = offset[0]
    scale = at.scale
    if isinstance(scale, torch.Tensor) and scale.numel() > 1:
        scale = scale[0]
    model = env.sim.mj_model
    force_limit = np.asarray(model.actuator_forcerange, dtype=np.float64)
    force_limit = np.max(np.abs(force_limit), axis=1) if force_limit.ndim == 2 else np.full(14, np.nan)
    # support hull from CPU model (same stand contact profile)
    cf = CPUFilter()
    A_t = torch.tensor(cf.A_h, dtype=torch.float32, device=env.device)
    b_t = torch.tensor(cf.b_h, dtype=torch.float32, device=env.device)
    lsid = int(mujoco.mj_name2id(cf.m, mujoco.mjtObj.mjOBJ_BODY, 'left_foot'))
    rsid = int(mujoco.mj_name2id(cf.m, mujoco.mjtObj.mjOBJ_BODY, 'right_foot'))
    return dict(env=env, robot=robot, at=at, offset=offset.to(env.device), scale=float(scale),
                model=model, force_limit=torch.tensor(force_limit, dtype=torch.float32, device=env.device),
                A_t=A_t, b_t=b_t, cf=cf, device=env.device, lsid=lsid, rsid=rsid)


def write_batch_state(env_obj, candidates):
    env = env_obj["env"]; robot = env_obj["robot"]; dev = env_obj["device"]
    n = len(candidates)
    root = torch.tensor(np.stack([c["static"]["root_pose"] for c in candidates]), dtype=torch.float32, device=dev)
    q = torch.tensor(np.stack([c["pose"] for c in candidates]), dtype=torch.float32, device=dev)
    robot.data.write_root_pose(root)
    robot.data.write_root_velocity(torch.zeros((n, 6), dtype=torch.float32, device=dev))
    robot.data.write_joint_position(q)
    robot.data.write_joint_velocity(torch.zeros_like(q))
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()


def eval_batch(env_obj, candidates, hold_steps=80, tail_steps=20, verbose=False):
    env = env_obj["env"]; robot = env_obj["robot"]; dev = env_obj["device"]
    n = len(candidates)
    env.reset()  # reset episode/actuator delay phase
    write_batch_state(env_obj, candidates)
    data0 = env.sim.data
    lsid = env_obj['lsid']; rsid = env_obj['rsid']
    p0L = data0.xpos[:, lsid, :].float().clone(); p0R = data0.xpos[:, rsid, :].float().clone()
    R0L = data0.xmat[:, lsid, :].float().reshape(n, 3, 3).clone()
    R0R = data0.xmat[:, rsid, :].float().reshape(n, 3, 3).clone()
    desired = torch.tensor(np.stack([c["pose"] for c in candidates]), dtype=torch.float32, device=dev)
    ctrl = np.stack([c["ctrl"] for c in candidates])
    ff = torch.zeros((n, 14), dtype=torch.float32, device=dev)
    ff[:, 1] = torch.tensor(ctrl[:, 0], dtype=torch.float32, device=dev)
    kp = torch.tensor(ctrl[:, 1:2], dtype=torch.float32, device=dev)
    ki_base = torch.tensor(ctrl[:, 2:3], dtype=torch.float32, device=dev)
    sup = torch.tensor(ctrl[:, 3:4], dtype=torch.float32, device=dev)
    mask = torch.zeros((1, 14), dtype=torch.float32, device=dev)
    for i in LEFT_LEG_IDX: mask[0, i] = 1.0
    ki = ki_base * (1.0 + (sup - 1.0) * mask)
    # soft / physical limits in entity order (same as action order)
    soft_lim = robot.data.soft_joint_pos_limits.float()
    if soft_lim.ndim == 3:
        soft_lo = soft_lim[:, :, 0]; soft_hi = soft_lim[:, :, 1]
    else:
        soft_lo = soft_lim[:, 0].expand(n, -1); soft_hi = soft_lim[:, 1].expand(n, -1)
    # physical limits from CPU model in JOINT_NAMES order
    cf = env_obj["cf"]
    phys_lo = torch.tensor(cf.PHYS[:, 0], dtype=torch.float32, device=dev).expand(n, -1)
    phys_hi = torch.tensor(cf.PHYS[:, 1], dtype=torch.float32, device=dev).expand(n, -1)
    int_err = torch.zeros((n, 14), dtype=torch.float32, device=dev)
    applied = desired.clone()
    dt = 0.02
    tail = []
    # running safety/worst over all hold steps
    max_ratio_all = torch.zeros(n, device=dev)
    max_other_all = torch.zeros(n, device=dev)
    max_self_all = torch.zeros(n, device=dev)
    max_tilt_all = torch.zeros(n, device=dev)
    min_soft_all = torch.full((n,), 1e9, device=dev)
    min_phys_all = torch.full((n,), 1e9, device=dev)
    finite_all = torch.ones(n, dtype=torch.bool, device=dev)
    max_slip_L = torch.zeros(n, device=dev); max_slip_R = torch.zeros(n, device=dev)
    max_tiltfoot_L = torch.zeros(n, device=dev); max_tiltfoot_R = torch.zeros(n, device=dev)
    for step in range(hold_steps):
        for sensor in env.scene.sensors.values():
            if hasattr(sensor, "_invalidate_cache"):
                sensor._invalidate_cache()
        q_act = robot.data.joint_pos.float()
        q_vel = robot.data.joint_vel.float()
        e = desired - q_act
        int_err = torch.clamp(int_err + e * dt, -0.5, 0.5)
        comp = torch.clamp(kp * e + ki * int_err, -0.25, 0.25)
        cmd = desired + comp + ff
        cmd = torch.minimum(torch.maximum(cmd, soft_lo + 0.02), soft_hi - 0.02)
        cmd = torch.minimum(torch.maximum(cmd, phys_lo), phys_hi)
        step_delta = torch.clamp(cmd - applied, -0.04, 0.04)
        applied = applied + step_delta
        bias = robot.data.encoder_bias[:, env_obj["at"].target_ids].float()
        raw = (applied - env_obj["offset"] + bias) / env_obj["scale"]
        env.step(raw)
        for sensor in env.scene.sensors.values():
            if hasattr(sensor, "_invalidate_cache"):
                sensor._invalidate_cache()
        q_act = robot.data.joint_pos.float(); q_vel = robot.data.joint_vel.float()
        force = robot.data.actuator_force.float()
        ratio = force.abs() / env_obj["force_limit"].unsqueeze(0)
        max_ratio_all = torch.maximum(max_ratio_all, torch.nan_to_num(ratio, nan=0.0).max(dim=1).values)
        sm = torch.minimum(q_act - soft_lo, soft_hi - q_act)
        soft_argmin = sm.argmin(dim=1).values
        soft_min = sm.min(dim=1).values
        pm = torch.minimum(q_act - phys_lo, phys_hi - q_act).min(dim=1).values
        min_soft_all = torch.minimum(min_soft_all, soft_min)
        min_phys_all = torch.minimum(min_phys_all, pm)
        root_id = int(robot.indexing.root_body_id)
        com = env.sim.data.subtree_com[:, root_id, :].float()
        margin = torch.min(-(com[:, :2] @ env_obj["A_t"].T + env_obj["b_t"].unsqueeze(0)), dim=1).values
        root_q = robot.data.root_link_quat_w.float()
        # quaternion wxyz -> tilt = acos(1-2(x^2+y^2))
        tilt = torch.rad2deg(torch.acos(torch.clamp(1.0 - 2.0 * (root_q[:, 1] ** 2 + root_q[:, 2] ** 2), -1.0, 1.0)))
        max_tilt_all = torch.maximum(max_tilt_all, tilt)
        lc = sf._contact_stats(env.scene.sensors["smoke_left_foot_contact"])
        rc = sf._contact_stats(env.scene.sensors["smoke_right_foot_contact"])
        oc = sf._contact_stats(env.scene.sensors["smoke_other_body_ground_contact"])
        self_sensor = env.scene.sensors.get("self_collision")
        if self_sensor is not None and self_sensor.data.found is not None:
            self_found = self_sensor.data.found.float().reshape(n, -1).sum(dim=1)
        else:
            self_found = torch.zeros(n, device=dev)
        left_fn = lc["normal_force_sum"].float()
        right_fn = rc["normal_force_sum"].float()
        left_cnt = lc["contact_count"].float()
        right_cnt = rc["contact_count"].float()
        other_cnt = oc["contact_count"].float()
        max_other_all = torch.maximum(max_other_all, other_cnt)
        max_self_all = torch.maximum(max_self_all, self_found)
        data = env.sim.data
        pL = data.xpos[:, lsid, :].float(); pR = data.xpos[:, rsid, :].float()
        RL = data.xmat[:, lsid, :].float().reshape(n, 3, 3); RR = data.xmat[:, rsid, :].float().reshape(n, 3, 3)
        slipL = torch.linalg.norm(pL[:, :2] - p0L[:, :2], dim=1) * 1000.0
        slipR = torch.linalg.norm(pR[:, :2] - p0R[:, :2], dim=1) * 1000.0
        max_slip_L = torch.maximum(max_slip_L, slipL); max_slip_R = torch.maximum(max_slip_R, slipR)
        # rotation angle between initial and current site orientation
        trL = (torch.einsum('nij,nij->n', R0L, RL).clamp(-1.0, 3.0) - 1.0) * 0.5
        trR = (torch.einsum('nij,nij->n', R0R, RR).clamp(-1.0, 3.0) - 1.0) * 0.5
        foot_tilt_L = torch.rad2deg(torch.acos(torch.clamp(trL, -1.0, 1.0)))
        foot_tilt_R = torch.rad2deg(torch.acos(torch.clamp(trR, -1.0, 1.0)))
        max_tiltfoot_L = torch.maximum(max_tiltfoot_L, foot_tilt_L); max_tiltfoot_R = torch.maximum(max_tiltfoot_R, foot_tilt_R)
        finite = (torch.isfinite(q_act).all(dim=1) & torch.isfinite(com).all(dim=1) & torch.isfinite(root_q).all(dim=1))
        finite_all = finite_all & finite
        lhr_err = torch.abs(e[:, 1])
        lhr_soft = sm[:, 1]
        if step >= hold_steps - tail_steps:
            tail.append({
                "margin": margin, "lhr_soft": lhr_soft, "soft_min": soft_min, "soft_arg": soft_argmin,
                "left_fn": left_fn, "right_fn": right_fn, "left_cnt": left_cnt, "right_cnt": right_cnt,
                "lhr_err": lhr_err, "max_err": torch.abs(e).max(dim=1).values,
                "com_y": com[:, 1], "com_x": com[:, 0], "tilt": tilt, "ratio": ratio.max(dim=1).values,
                "q_lhr": q_act[:, 1],
            })
        if verbose and (step % 20 == 0 or step == hold_steps - 1):
            print(f"  step {step+1}/{hold_steps} mean right_fn {right_fn.mean().item():.2f} margin {margin.mean().item()*1000:.2f}mm lhr_soft {lhr_soft.mean().item():.3f}")
    # aggregate tail
    def stack_stats(key, mode="mean"):
        s = torch.stack([t[key] for t in tail], dim=0)
        if mode == "mean": return s.mean(dim=0)
        if mode == "min": return s.min(dim=0).values
        if mode == "max": return s.max(dim=0).values
    metrics = {
        "margin_mean_mm": stack_stats("margin") * 1000,
        "margin_min_mm": stack_stats("margin", "min") * 1000,
        "lhr_soft_min": torch.minimum(stack_stats("lhr_soft", "min"), min_soft_all * 0 + stack_stats("lhr_soft", "min")),
        "lhr_soft_mean": stack_stats("lhr_soft"),
        "soft_min_all": min_soft_all,
        "soft_min_tail": stack_stats("soft_min", "min"),
        "left_fn_mean": stack_stats("left_fn"), "right_fn_mean": stack_stats("right_fn"),
        "right_share_pct_mean": 100.0 * stack_stats("right_fn") / torch.clamp(stack_stats("left_fn") + stack_stats("right_fn"), min=1e-9),
        "right_cnt_min": stack_stats("right_cnt", "min"), "left_cnt_min": stack_stats("left_cnt", "min"),
        "lhr_err_mean": stack_stats("lhr_err"), "max_err_mean": stack_stats("max_err"),
        "tilt_max": max_tilt_all, "ratio_max": max_ratio_all,
        "other_max": max_other_all, "self_max": max_self_all,
        "phys_min_all": min_phys_all, "finite": finite_all,
        "com_y_mean_mm": stack_stats("com_y") * 1000, "com_x_mean_mm": stack_stats("com_x") * 1000,
        "max_slip_left_mm": max_slip_L, "max_slip_right_mm": max_slip_R,
        "foot_tilt_left_deg": max_tiltfoot_L, "foot_tilt_right_deg": max_tiltfoot_R,
    }
    out = []
    for i in range(n):
        m = {k: (bool(v[i].item()) if v.dtype == torch.bool else float(v[i].item())) for k, v in metrics.items()}
        left = m["left_fn_mean"]; right = m["right_fn_mean"]
        right_share = m["right_share_pct_mean"]
        checks = {
            "right_load_lt_50pct": right_share < 50.0 and right > 0.05,
            "left_primary": (100.0 - right_share) > 50.0 and left > 0.05,
            "right_light_contact": m["right_cnt_min"] > 0 and right > 0.05,
            "com_margin_mean_ge_1mm": m["margin_mean_mm"] >= 1.0,
            "com_margin_min_ge_0mm": m["margin_min_mm"] >= 0.0,
            "lhr_soft_ge_0p03": m["lhr_soft_mean"] >= 0.03 and m["lhr_soft_min"] >= 0.03,
            "all_soft_ge_0p03_hold": m["soft_min_all"] >= 0.03,
            "torque_ratio_le_0p30": m["ratio_max"] <= 0.30,
            "no_other_contact": m["other_max"] == 0.0,
            "no_self_collision": m["self_max"] == 0.0,
            "tilt_le_35": m["tilt_max"] <= 35.0,
            "phys_positive": m["phys_min_all"] > 0.0,
            "finite": m["finite"],
            "lhr_tracking_le_0p02": m["lhr_err_mean"] <= 0.02,
            "left_slip_le_2mm": m["max_slip_left_mm"] <= 2.0,
            "right_slip_le_5mm": m["max_slip_right_mm"] <= 5.0,
            "left_foot_flat_le_1p5deg": m["foot_tilt_left_deg"] <= 1.5,
            "right_foot_tilt_le_15deg": m["foot_tilt_right_deg"] <= 15.0,
        }
        feasible = all(checks.values())
        # score: prioritize feasibility then margins/soft margin and low right load / tracking
        viol = (max(0.0, 1.0 - m["margin_mean_mm"]) * 20 + max(0.0, -m["margin_min_mm"]) * 50 +
                max(0.0, 0.03 - m["lhr_soft_min"]) * 500 + max(0.0, 0.03 - m["soft_min_all"]) * 300 +
                max(0.0, right_share - 50.0) * 5 + max(0.0, m["ratio_max"] - 0.30) * 200 +
                m["other_max"] * 50 + m["self_max"] * 50 + max(0.0, m["tilt_max"] - 35.0) * 10 +
                max(0.0, m["lhr_err_mean"] - 0.02) * 200 +
                max(0.0, m["max_slip_left_mm"] - 2.0) * 30 + max(0.0, m["max_slip_right_mm"] - 5.0) * 30 +
                max(0.0, m["foot_tilt_left_deg"] - 1.5) * 100 + max(0.0, m["foot_tilt_right_deg"] - 15.0) * 10 +
                (0.0 if m["finite"] else 100))
        score = -viol + 0.5 * m["margin_mean_mm"] + 20.0 * min(m["lhr_soft_mean"], 0.06) - 0.1 * right_share - 5.0 * m["lhr_err_mean"]
        if feasible:
            score += 1000.0
        m["checks"] = checks; m["feasible"] = feasible; m["score"] = score
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--generations", type=int, default=5)
    ap.add_argument("--hold-steps", type=int, default=80)
    ap.add_argument("--tail-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--top-k", type=int, default=24)
    args = ap.parse_args()
    run_dir = Path(args.out_dir).resolve() if args.out_dir else HERE / "runs" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_gpu_search"
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)
    rng = np.random.default_rng(args.seed)
    cf = CPUFilter()
    t0 = time.time()
    env_obj = build_env(args.num_envs, args.seed)
    print("env built in", round(time.time() - t0, 2), "s; num_envs", args.num_envs)
    # initial population
    top = None
    history = []
    all_top = []
    for gen in range(args.generations):
        tg = time.time()
        pop, attempts = sample_population(rng, args.num_envs, cf, top=top, gen=gen)
        if len(pop) < args.num_envs:
            print(f"gen {gen}: only {len(pop)} valid candidates after {attempts} attempts; padding by repeats")
            while len(pop) < args.num_envs:
                pop.append(dict(pop[rng.integers(len(pop))]))
        # ensure static dict in repeats ok
        tg2 = time.time()
        metrics = eval_batch(env_obj, pop, hold_steps=args.hold_steps, tail_steps=args.tail_steps, verbose=(gen == 0))
        tg3 = time.time()
        # attach to candidates
        for c, m in zip(pop, metrics):
            c["metrics"] = m
        feas = [c for c in pop if c["metrics"]["feasible"]]
        feas.sort(key=lambda c: -c["metrics"]["score"])
        all_sorted = sorted(pop, key=lambda c: -c["metrics"]["score"])
        best = all_sorted[0]
        line = {"gen": gen, "n_feasible": len(feas), "sampling_s": round(tg2 - tg, 2),
                "gpu_eval_s": round(tg3 - tg2, 2),
                "best_score": round(best["metrics"]["score"], 3),
                "best_feasible": bool(best["metrics"]["feasible"]),
                "best_metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best["metrics"].items() if k != "checks"},
                "best_checks": best["metrics"]["checks"],
                "best_pose": [round(float(x), 5) for x in best["pose"]],
                "best_ctrl": [round(float(x), 5) for x in best["ctrl"]]}
        history.append(line)
        print(f"GEN {gen}: feasible {len(feas)}/{len(pop)} ({100*len(feas)/len(pop):.1f}%) "
              f"margin_mean {best['metrics']['margin_mean_mm']:.2f}mm lhr_soft {best['metrics']['lhr_soft_min']:.3f} "
              f"right {best['metrics']['right_share_pct_mean']:.1f}% lhr_err {best['metrics']['lhr_err_mean']:.4f} "
              f"score {best['metrics']['score']:.2f} sample {line['sampling_s']}s eval {line['gpu_eval_s']}s")
        if feas:
            # print per-check failure counts to understand
            fail_counts = {}
            for c in pop:
                for k, v in c["metrics"]["checks"].items():
                    if not v:
                        fail_counts[k] = fail_counts.get(k, 0) + 1
            print("   fail_counts:", fail_counts)
        top = (feas[:args.top_k] if feas else all_sorted[:args.top_k])
        # keep full top candidates for saving
        all_top = top[:args.top_k]
    result = {"meta": {"date": datetime.now().isoformat(timespec="seconds"), "script": str(Path(__file__).resolve()),
                        "num_envs": args.num_envs, "generations": args.generations, "hold_steps": args.hold_steps,
                        "tail_steps": args.tail_steps, "seed": args.seed,
                        "bounds": {"pose_lo": POSE_LO.tolist(), "pose_hi": POSE_HI.tolist(),
                                   "ctrl_lo": CTRL_LO.tolist(), "ctrl_hi": CTRL_HI.tolist()},
                        "joint_names": JOINT_NAMES,
                        "criteria": "L-M1a pre-set thresholds; tracking lhr<=0.02 rad screening target; no threshold relaxed"},
               "env": {"num_envs": args.num_envs, "device": "cuda:0", "physics_dt_s": 0.005, "control_dt_s": 0.02,
                       "friction": 1.0, "actuator": "official BAM SHA dc24ebc6..., vin sampled 6.5-8.2, delay 3-6 steps"},
               "history": history,
               "top_candidates": []}
    for c in all_top:
        result["top_candidates"].append({
            "pose": [round(float(x), 5) for x in c["pose"]],
            "ctrl": [round(float(x), 5) for x in c["ctrl"]],
            "metrics": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in c["metrics"].items() if k != "checks"},
            "checks": c["metrics"]["checks"],
        })
    (run_dir / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print("wrote", run_dir / "results.json")


if __name__ == "__main__":
    main()
