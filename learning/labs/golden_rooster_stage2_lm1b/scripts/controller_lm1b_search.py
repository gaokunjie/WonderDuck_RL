#!/usr/bin/env python3
"""Stage 2 / L-M1a: left-support loading with controlled right-foot unloading.

Independent experiment directory for L-M1a (does not modify L-M0 or formal code).

Scheme comparison modes
-----------------------
A: continue increasing leftward COM shift via the double-support flat-foot IK
   profile (same controller family as L-M0, larger nominal COM y target).
B: keep the L-M0 left/torso posture and adjust right-leg posture to adduct it
   toward the support side as a counterweight (right foot near ground/light
   contact model target).
C: combine right-leg adduction with torso/leg posture adjustments (optimized
   static pose with improved COM margin and left_hip_roll soft-limit margin).

The controller follows the L-M0 validated framework: dense CPU kinematic IK
(or target) joint profile + outer joint-space P/I (Kp/Ki) + soft/physical
limits + target rate limit, on the official BAM stand stack (1 env, fixed
friction, ground contact profile, delay 3-6 physics steps).
No PPO, no hardware, no changes to formal configs/models.
"""
from __future__ import annotations

import os, sys, math, json, time, argparse, csv, dataclasses, hashlib
from pathlib import Path
import numpy as np, torch, mujoco
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot
from datetime import datetime

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # /home/kelly/WonderDuck_RL (path fix after freeze copy nesting)
SF_DIR = ROOT / "learning/labs/stage6_stance_left_feasibility"
sys.path.insert(0, str(SF_DIR))
import stance_feasibility as sf
from mjlab_microduck.wonderduck.robot.wonderduck_constants import WONDERDUCK_HOME_BASE_HEIGHT

# Scheme B/C target poses (q10 order = LEG10; qH = neck_pitch, head_pitch=..., head_yaw, head_roll)
TARGETS = {
    # Scheme B: L-M0 left posture + right leg adduction, head HOME
    "B": {
        "qL": [-0.016194121832874126, 0.33091196248641996, -0.13613891712908557, 0.48837914892218015, 0.6166155305093646],
        "qH": [0.411106851153, 0.349747619638, 0.0, 0.0],
        "qR": [0.271, 0.6014, 0.0401, 0.8713, 0.0655],
    },
    # Scheme C1/C2/C3 from constrained static optimization (right foot light contact, margin improved)
    "C2": {
        "qL": [-0.0107, 0.3552, -0.6125, -0.6476, -0.0197],
        "qH": [0.62926685, 0.13158162, 0.0431, 0.2],
        "qR": [0.2536, 0.5429, 0.5204, 1.0205, -0.6516],
    },
    "C3": {
        "qL": [-0.0107, 0.3587, -0.5064, -0.413, 0.1091],
        "qH": [0.62926685, 0.13158162, 0.0304, 0.2],
        "qR": [0.1766, 0.5738, 0.5067, 0.8502, -0.3666],
    },
    "C4": {
        "qL": [-0.107, 0.366, -0.212, 0.446, 0.643],
        "qH": [0.346, 0.115, 0.032, 0.222],
        "qR": [-0.030, 0.592, 0.487, -0.015, -0.390],
    },
    "C4B": {
        "qL": [-0.103, 0.3321, -0.3789, 0.2837, 0.6169],
        "qH": [0.2937, 0.0156, 0.2281, 0.1989],
        "qR": [-0.142, 0.5608, 0.6722, 0.0368, -0.173],
    },
    "C4D": {
        "qL": [-0.0743, 0.3236, -0.3213, 0.5609, 0.7168],
        "qH": [0.4396, 0.1565, 0.332, 0.213],
        "qR": [0.2644, 0.5684, 0.0296, 0.2216, -0.1135],
    },
    "C4E": {
        "qL": [-0.107, 0.332, -0.212, 0.446, 0.643],
        "qH": [0.346, 0.115, 0.35, 0.222],
        "qR": [0.20, 0.54, 0.35, -0.033, -0.4045],
    },
    "C4F": {
        "qL": [-0.107, 0.331, -0.212, 0.446, 0.643],
        "qH": [0.346, 0.115, 0.35, 0.222],
        "qR": [-0.0261, 0.5826, 0.4603, -0.0847, -0.4383],
    },
}


def build_ik():
    cpu_model, cpu_data = sf._load_cpu_model(); home_qpos = sf._read_home_qpos(cpu_model)
    JN = [mujoco.mj_id2name(cpu_model, mujoco.mjtObj.mjOBJ_JOINT, j)
          for j in range(cpu_model.njnt) if cpu_model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    QA = np.array([cpu_model.jnt_qposadr[mujoco.mj_name2id(cpu_model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JN])
    RNG = np.array([cpu_model.jnt_range[mujoco.mj_name2id(cpu_model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JN])
    MID = (RNG[:, 0] + RNG[:, 1]) / 2; HALF = (RNG[:, 1] - RNG[:, 0]) / 2 * 0.9
    SOFT = np.stack([MID - HALF, MID + HALF], 1)
    HOMEJ = home_qpos[7:]; LEG10 = np.r_[0:5, 9:14]
    lf = mujoco.mj_name2id(cpu_model, mujoco.mjtObj.mjOBJ_BODY, "left_foot")
    rf = mujoco.mj_name2id(cpu_model, mujoco.mjtObj.mjOBJ_BODY, "right_foot")
    q2R = lambda q: Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    def R2q(Rm):
        q = Rot.from_matrix(Rm).as_quat(); return [q[3], q[0], q[1], q[2]]
    cpu_data.qpos[:] = home_qpos; mujoco.mj_forward(cpu_model, cpu_data)
    lfp = cpu_data.xpos[lf].copy(); Rlf = q2R(cpu_data.xquat[lf])
    rfp = cpu_data.xpos[rf].copy(); Rrf = q2R(cpu_data.xquat[rf])
    H10 = HOMEJ[LEG10].copy(); lb = SOFT[LEG10, 0]; ub = SOFT[LEG10, 1]
    def pose(q10):
        cpu_data.qpos[:] = home_qpos; cpu_data.qpos[0:3] = 0; cpu_data.qpos[3:7] = [1, 0, 0, 0]
        cpu_data.qpos[QA[LEG10]] = q10; mujoco.mj_kinematics(cpu_model, cpu_data)
        prel = cpu_data.xpos[lf].copy(); Rrel = q2R(cpu_data.xquat[lf])
        Rb = Rlf @ Rrel.T; pb = lfp - Rb @ prel
        cpu_data.qpos[0:3] = pb; cpu_data.qpos[3:7] = R2q(Rb); mujoco.mj_forward(cpu_model, cpu_data)
        return pb, Rb
    def ik_res(x, ty, reg=0.05):
        q10 = np.asarray(x); pose(q10)
        perr = cpu_data.xpos[rf] - rfp
        Rerr = Rot.from_matrix(Rrf.T @ q2R(cpu_data.xquat[rf])).as_rotvec()
        com = cpu_data.subtree_com[1]; pb, Rb = pose(q10); rpy = Rot.from_matrix(Rb).as_euler('xyz')
        return np.concatenate([perr * 20, Rerr * 2, [(com[1] - ty) * 100], [rpy[1] * 0.5, rpy[2] * 0.5], (q10 - H10) * reg])
    def profile(y_target, n=21):
        knots = [H10.copy()]; x0 = H10.copy()
        for i in range(1, n):
            s = i / (n - 1); ty = s * y_target
            r = least_squares(lambda x: ik_res(x, ty), x0, bounds=(lb, ub),
                              xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=300)
            x0 = r.x; knots.append(r.x.copy())
        return np.array(knots), pose
    return dict(JN=JN, HOMEJ=HOMEJ, LEG10=LEG10, SOFT=SOFT, home_qpos=home_qpos,
                cpu_model=cpu_model, cpu_data=cpu_data, profile=profile, pose=pose)



def make_stageB_path(ik, q10_start, qH_start, q10_target, qH_target, z_arc=0.002, n=21, path_style='direct', lift_h=0.02, air_h=0.02):
    """Dense IK path from stage-A endpoint to scheme target (left foot flat fixed).

    qL and qH interpolate smoothly; the right foot body pose interpolates from
    its HOME/start pose to the target pose with a small vertical clearance arc;
    right-leg 5-joint IK tracks that pose (position weight 20, orientation 1,
    small regularization to the joint interpolation).
    """
    cm, cd = ik["cpu_model"], ik["cpu_data"]; hq = ik["home_qpos"]
    JN = ik["JN"]; LEG10 = ik["LEG10"]; SOFT = ik["SOFT"]
    QA = np.array([cm.jnt_qposadr[mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_JOINT, x)] for x in JN])
    lf = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_BODY, "left_foot")
    rf = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_BODY, "right_foot")
    rfg = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_collision")
    lfg = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_collision")
    def q2R(q): return Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    def R2q(Rm):
        q = Rot.from_matrix(Rm).as_quat(); return [q[3], q[0], q[1], q[2]]
    def ss(u): return 6 * u ** 5 - 15 * u ** 4 + 10 * u ** 3
    cd.qpos[:] = hq; mujoco.mj_forward(cm, cd)
    lfp = cd.xpos[lf].copy(); Rlf = q2R(cd.xquat[lf])
    rfp0 = cd.xpos[rf].copy(); Rrf0 = q2R(cd.xquat[rf])
    def gwv(g):
        mid = cm.geom_dataid[g]
        v = cm.mesh_vert[cm.mesh_vertadr[mid]:cm.mesh_vertadr[mid] + cm.mesh_vertnum[mid]]
        return v @ cd.geom_xmat[g].reshape(3, 3).T + cd.geom_xpos[g]
    def set_pose_full(qL, qH, qR):
        cd.qpos[:] = hq; cd.qpos[0:3] = 0; cd.qpos[3:7] = [1, 0, 0, 0]
        cd.qpos[QA[0:5]] = qL; cd.qpos[QA[5:9]] = qH; cd.qpos[QA[9:14]] = qR
        mujoco.mj_kinematics(cm, cd)
        prel = cd.xpos[lf].copy(); Rrel = q2R(cd.xquat[lf])
        Rb = Rlf @ Rrel.T; pb = lfp - Rb @ prel
        cd.qpos[0:3] = pb; cd.qpos[3:7] = R2q(Rb); mujoco.mj_forward(cm, cd)
        return pb, Rb
    # start right-foot pose from actual profile endpoint q10_start
    set_pose_full(q10_start[:5], qH_start, q10_start[5:10])
    rfp_s = cd.xpos[rf].copy(); Rrf_s = q2R(cd.xquat[rf])
    # target right foot body pose
    set_pose_full(q10_target[:5], qH_target, q10_target[5:10])
    rfp_t = cd.xpos[rf].copy(); Rrf_t = q2R(cd.xquat[rf])
    Rrel_st = Rrf_s.T @ Rrf_t
    qL0 = q10_start[:5].copy(); qH0 = qH_start.copy(); qLt = q10_target[:5].copy(); qHt = qH_target.copy()
    knots_q10 = []; knots_qH = []; diag = []; qR_prev = None
    for k in range(n):
        s = k / (n - 1)
        if path_style == "direct":
            u = ss(s)
            qL = qL0 * (1 - u) + qLt * u; qH = qH0 * (1 - u) + qHt * u
            p_des = rfp_s * (1 - u) + rfp_t * u
            p_des = p_des.copy(); p_des[2] += z_arc * math.sin(math.pi * s)
            R_des = Rot.from_rotvec(Rot.from_matrix(Rrel_st).as_rotvec() * u).as_matrix() @ Rrf_s
            qR_interp = q10_start[5:10] * (1 - u) + q10_target[5:10] * u
        else:
            # waypoint lift-adduct: 0-.25 vertical lift at start posture; .25-.75 move qL/qH and carry foot to target+air height; .75-1 lower to target
            if s <= 0.25:
                v = ss(s / 0.25); qL = qL0.copy(); qH = qH0.copy()
                p_des = rfp_s.copy(); p_des[2] += lift_h * v
                R_des = Rrf_s.copy()
                qR_interp = q10_start[5:10].copy()
            elif s <= 0.75:
                v = ss((s - 0.25) / 0.50)
                qL = qL0 * (1 - v) + qLt * v; qH = qH0 * (1 - v) + qHt * v
                p_des = rfp_s.copy(); p_des[2] += lift_h
                p2 = rfp_t.copy(); p2[2] += air_h
                p_des = p_des * (1 - v) + p2 * v
                R_des = Rot.from_rotvec(Rot.from_matrix(Rrel_st).as_rotvec() * v).as_matrix() @ Rrf_s
                qR_interp = q10_start[5:10] * (1 - v) + q10_target[5:10] * v
            else:
                v = ss((s - 0.75) / 0.25); qL = qLt.copy(); qH = qHt.copy()
                p2 = rfp_t.copy(); p2[2] += air_h
                p_des = p2 * (1 - v) + rfp_t * v
                R_des = Rrf_t.copy()
                qR_interp = q10_target[5:10].copy()
        x0 = qR_prev if qR_prev is not None else qR_interp
        p_des = np.asarray(p_des, dtype=float).copy()
        R_des = np.asarray(R_des, dtype=float)
        def res(x):
            set_pose_full(qL, qH, x)
            p = cd.xpos[rf] - p_des
            Rerr = Rot.from_matrix(R_des.T @ q2R(cd.xquat[rf])).as_rotvec()
            return np.concatenate([p * 20, Rerr * 1.0, (x - qR_interp) * 0.05])
        sol = least_squares(res, x0, bounds=(SOFT[9:14, 0], SOFT[9:14, 1]),
                            xtol=1e-9, ftol=1e-9, gtol=1e-9, max_nfev=250)
        qR = sol.x; qR_prev = qR
        set_pose_full(qL, qH, qR)
        rfz = float(gwv(rfg)[:, 2].min())
        diag.append({"s": s, "rfz_mm": rfz * 1000, "res_cost": float(sol.cost)})
        knots_q10.append(np.concatenate([qL, qR])); knots_qH.append(qH.copy())
    return np.array(knots_q10), np.array(knots_qH), diag



def static_ref_pose(ik, q10, qH):
    """Return static CPU reference: base rpy deg and COM (m) for full pose."""
    cm, cd = ik["cpu_model"], ik["cpu_data"]; hq = ik["home_qpos"]
    JN = ik["JN"]; SOFT = ik["SOFT"]
    QA = np.array([cm.jnt_qposadr[mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_JOINT, x)] for x in JN])
    lf = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_BODY, "left_foot")
    def q2R(q): return Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    def R2q(Rm):
        q = Rot.from_matrix(Rm).as_quat(); return [q[3], q[0], q[1], q[2]]
    cd.qpos[:] = hq; mujoco.mj_forward(cm, cd)
    lfp = cd.xpos[lf].copy(); Rlf = q2R(cd.xquat[lf])
    qL = q10[:5]; qR = q10[5:10]
    cd.qpos[:] = hq; cd.qpos[0:3] = 0; cd.qpos[3:7] = [1, 0, 0, 0]
    cd.qpos[QA[0:5]] = qL; cd.qpos[QA[5:9]] = qH; cd.qpos[QA[9:14]] = qR
    mujoco.mj_kinematics(cm, cd)
    prel = cd.xpos[lf].copy(); Rrel = q2R(cd.xquat[lf])
    Rb = Rlf @ Rrel.T; pb = lfp - Rb @ prel
    cd.qpos[0:3] = pb; cd.qpos[3:7] = R2q(Rb); mujoco.mj_forward(cm, cd)
    com = cd.subtree_com[1].copy(); rpy = Rot.from_matrix(Rb).as_euler("xyz", degrees=True)
    return rpy, com


def run(args):
    suffix = f"{args.scheme}_{args.seed}"
    run_dir = Path(args.out_dir).resolve() if args.out_dir else HERE / "runs" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_lm1a_{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)
    ik = build_ik(); JN = ik["JN"]; HOMEJ = ik["HOMEJ"]; LEG10 = ik["LEG10"]; SOFT = ik["SOFT"]
    profile, pose = ik["profile"](args.y_target)
    # roll along stage-A profile
    roll_knots = []
    for i in range(len(profile)):
        pb, Rb = pose(profile[i]); roll_knots.append(Rot.from_matrix(Rb).as_euler('xyz', degrees=True)[0])
    def qff(s):
        s = float(np.clip(s, 0, 1)); idx = s * (len(profile) - 1); i = int(math.floor(idx)); f = idx - i
        if i >= len(profile) - 1:
            return profile[-1].copy(), roll_knots[-1]
        return profile[i] * (1 - f) + profile[i + 1] * f, roll_knots[i] * (1 - f) + roll_knots[i + 1] * f
    # static references along A profile (COM x, pitch, roll)
    refA_rpy = []; refA_com = []
    for i in range(len(profile)):
        rp, cm_ = static_ref_pose(ik, profile[i], HOMEJ[5:9])
        refA_rpy.append(rp); refA_com.append(cm_)
    def eval_refA(s):
        idx = float(np.clip(s, 0, 1)) * (len(profile) - 1); i = int(math.floor(idx)); f = idx - i
        if i >= len(profile) - 1: return refA_rpy[-1], refA_com[-1]
        return refA_rpy[i] * (1 - f) + refA_rpy[i + 1] * f, refA_com[i] * (1 - f) + refA_com[i + 1] * f
    # ---- scheme targets ----
    if args.scheme == "B":
        tg = TARGETS["B"]
        q10_B = np.concatenate([np.array(tg["qL"]), np.array(tg["qR"])])
        qH_B = np.array(tg["qH"])
    elif args.scheme.startswith("C"):
        tg = TARGETS[args.scheme]
        q10_B = np.concatenate([np.array(tg["qL"]), np.array(tg["qR"])])
        qH_B = np.array(tg["qH"])
    else:
        q10_B = None; qH_B = None
    if args.target_json:
        tp = json.loads(Path(args.target_json).read_text())
        if isinstance(tp, dict) and "pose" in tp: tp = tp["pose"]
        tp = np.asarray(tp, dtype=float)
        if tp.shape != (14,):
            raise ValueError("target-json must contain 14 joint angles")
        q10_B = np.concatenate([tp[0:5], tp[9:14]])
        qH_B = tp[5:9].copy()
    if q10_B is not None:
        q10_B_end = q10_B.copy(); qH_B_end = qH_B.copy()
        path_q10_B, path_qH_B, path_diag = make_stageB_path(
            ik, profile[-1], HOMEJ[5:9], q10_B_end, qH_B_end,
            z_arc=args.z_arc, n=args.path_knots, path_style=args.path_style, lift_h=args.lift_height, air_h=args.air_height)
        print("stage-B IK path diag rfz_mm", [round(d["rfz_mm"], 2) for d in path_diag])
    else:
        path_q10_B = path_qH_B = path_diag = None
    if path_q10_B is not None:
        refB_rpy = []; refB_com = []
        for i in range(len(path_q10_B)):
            rp, cm_ = static_ref_pose(ik, path_q10_B[i], path_qH_B[i])
            refB_rpy.append(rp); refB_com.append(cm_)
        def eval_refB(sB):
            idx = float(np.clip(sB, 0, 1)) * (len(path_q10_B) - 1); i = int(math.floor(idx)); f = idx - i
            if i >= len(path_q10_B) - 1: return refB_rpy[-1], refB_com[-1]
            return refB_rpy[i] * (1 - f) + refB_rpy[i + 1] * f, refB_com[i] * (1 - f) + refB_com[i + 1] * f
    def eval_B(sB):
        sB = float(np.clip(sB, 0, 1)); idx = sB * (len(path_q10_B) - 1)
        i = int(math.floor(idx)); f = idx - i
        if i >= len(path_q10_B) - 1:
            return path_q10_B[-1].copy(), path_qH_B[-1].copy()
        return path_q10_B[i] * (1 - f) + path_q10_B[i + 1] * f, path_qH_B[i] * (1 - f) + path_qH_B[i + 1] * f
    # env
    cfg, meta = sf.build_smoke_cfg(1, args.seed, friction=args.friction)
    # ---- robustness overrides (in-memory only; calibration files untouched) ----
    act_over = {}
    act0_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
    if args.vin_min is not None or args.vin_max is not None:
        vr = getattr(act0_cfg, "vin_range", (6.5, 8.2))
        v0 = args.vin_min if args.vin_min is not None else vr[0]
        v1 = args.vin_max if args.vin_max is not None else vr[1]
        act_over["vin_range"] = (float(v0), float(v1))
    if args.delay_min is not None:
        act_over["delay_min_lag"] = int(args.delay_min)
    if args.delay_max is not None:
        act_over["delay_max_lag"] = int(args.delay_max)
    if act_over:
        art = cfg.scene.entities["robot"].articulation
        new_act = dataclasses.replace(art.actuators[0], **act_over)
        art.actuators = (new_act,) + tuple(art.actuators[1:])
    if args.bias_min is not None or args.bias_max is not None:
        if "encoder_bias" in cfg.events:
            br = list(cfg.events["encoder_bias"].params.get("bias_range", (-0.015, 0.015)))
            if args.bias_min is not None: br[0] = float(args.bias_min)
            if args.bias_max is not None: br[1] = float(args.bias_max)
            cfg.events["encoder_bias"].params["bias_range"] = (br[0], br[1])
    device = "cuda:0"
    env = sf.ManagerBasedRlEnv(cfg=cfg, device=device)
    robot = env.scene["robot"]; at = env.action_manager.get_term("joint_pos")
    action_names = list(at.target_names)
    entity_names = sf._entity_joint_order(env, robot)
    action_idx = {n: i for i, n in enumerate(action_names)}
    entity_idx = {n: i for i, n in enumerate(entity_names)}
    off = at.offset; home_row = (off[0] if off.ndim == 2 else off).clone().to(device)
    soft_lo_ent = robot.data.soft_joint_pos_limits[0, :, 0].float().cpu().numpy()
    soft_hi_ent = robot.data.soft_joint_pos_limits[0, :, 1].float().cpu().numpy()
    soft_by_name = {n: (float(soft_lo_ent[entity_idx[n]]), float(soft_hi_ent[entity_idx[n]])) for n in action_names}
    soft_lo = torch.tensor([soft_by_name[n][0] for n in action_names], dtype=torch.float32, device=device)
    soft_hi = torch.tensor([soft_by_name[n][1] for n in action_names], dtype=torch.float32, device=device)
    phys_lo = np.array([float(env.sim.mj_model.jnt_range[sf._find_id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_JOINT, n), 0]) for n in action_names])
    phys_hi = np.array([float(env.sim.mj_model.jnt_range[sf._find_id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_JOINT, n), 1]) for n in action_names])
    phys_lo_t = torch.tensor(phys_lo, dtype=torch.float32, device=device)
    phys_hi_t = torch.tensor(phys_hi, dtype=torch.float32, device=device)
    leg10_idx = [action_idx[JN[k]] for k in LEG10]
    head_idx = [action_idx[JN[k]] for k in range(5, 9)]
    idx_la = action_idx["left_ankle"]; idx_ra = action_idx["right_ankle"]
    idx_lh = action_idx["left_hip_pitch"]; idx_rh = action_idx["right_hip_pitch"]
    idx_lhr = action_idx["left_hip_roll"]
    geom_min_z = sf.GeomMinZ(env, ["left_foot_collision", "right_foot_collision",
                                    "left_foot_upper_collision", "right_foot_upper_collision"])
    act_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
    calib_path = Path(getattr(act_cfg, "json_path", str(sf.BAM_CALIBRATION_PATH)))
    calib = json.loads(calib_path.read_text())
    # support polygons
    cm, cd = ik["cpu_model"], ik["cpu_data"]; hq = ik["home_qpos"]
    def poly(side):
        cd.qpos[:] = hq; mujoco.mj_forward(cm, cd)
        gid = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_collision")
        mid = cm.geom_dataid[gid]
        V = cm.mesh_vert[cm.mesh_vertadr[mid]:cm.mesh_vertadr[mid] + cm.mesh_vertnum[mid]]
        V = V @ cd.geom_xmat[gid].reshape(3, 3).T + cd.geom_xpos[gid]
        pts = V[V[:, 2] <= V[:, 2].min() + 1e-3][:, :2]
        h = ConvexHull(pts); return pts[h.vertices], h
    lpoly, lh = poly("left"); rpoly, rh = poly("right")
    config_record = {
        "script": str(Path(__file__).resolve()), "out_dir": str(run_dir),
        "stage": "L-M1a", "scheme": args.scheme, "seed": int(args.seed), "num_envs": 1,
        "friction": float(args.friction), "device": device,
        "physics_dt_s": float(env.physics_dt), "control_dt_s": float(env.step_dt),
        "episode_length_s": float(cfg.episode_length_s),
        "events_kept": meta.get("events_kept"),
        "actuator": {"calibration_path": str(calib_path),
                     "calibration_sha256": sf._sha256(calib_path) if calib_path.is_file() else None,
                     "vin_range": list(getattr(act_cfg, "vin_range", ()) or ()),
                     "vin": getattr(act_cfg, "vin", None), "kp_fw": getattr(act_cfg, "kp_fw", None),
                     "delay_min_lag": getattr(act_cfg, "delay_min_lag", None),
                     "delay_max_lag": getattr(act_cfg, "delay_max_lag", None),
                     "delay_update_period": getattr(act_cfg, "delay_update_period", None),
                     "delay_per_env_phase": getattr(act_cfg, "delay_per_env_phase", None),
                     "kt": calib.get("kt"), "R": calib.get("R")},
        "controller": {"type": "dense IK/dense target profile + outer joint-space P/I + soft/physical clip + target rate limit",
                       "nominal_A_y_target_m": float(args.y_target),
                       "timings_s": {"init": args.init_s, "A_transfer": args.transfer_s, "A_hold": args.hold_a_s,
                                     "B_transfer": args.transfer_b_s, "B_hold": args.hold_b_s,
                                     "B_return": args.return_b_s, "A_return": args.return_s, "center": args.center_s},
                       "outer_kp_joint": args.kp_joint, "outer_ki_joint": args.ki_joint,
                       "outer_kd_joint": args.kd_joint, "max_comp_rad": args.max_comp,
                       "max_target_step_rad": args.max_target_step, "soft_clip_margin_rad": 0.02,
                       "leg_joint_names": [JN[k] for k in LEG10], "head_joint_names": JN[5:9],
                       "profile_endpoint_q10_rad": [float(x) for x in profile[-1]],
                       "scheme_target_q10_rad": [float(x) for x in q10_B] if q10_B is not None else None,
                       "scheme_target_qH_rad": [float(x) for x in qH_B] if qH_B is not None else None,
                       "robustness": {"friction": float(args.friction),
                                       "vin_override": [args.vin_min, args.vin_max],
                                       "delay_override": [args.delay_min, args.delay_max],
                                       "bias_range_override": [args.bias_min, args.bias_max],
                                       "obs_noise_q_rad": float(args.obs_noise_q_rad),
                                       "obs_noise_qv": float(args.obs_noise_qv),
                                       "obs_noise_rpy_deg": float(args.obs_noise_rpy_deg),
                                       "obs_noise_com_mm": float(args.obs_noise_com_mm),
                                       "obs_noise_ang": float(args.obs_noise_ang), "a_lhr_bias": float(args.a_lhr_bias)},
                       "fullpose_fix": {"center_sagittal": int(args.center_sagittal),
                                        "sag_a_gain": float(args.sag_a_gain), "sag_a_gain_center": float(args.sag_a_gain_center),
                                        "load_observer_gain": float(args.load_observer_gain),
                                        "load_observer_tau_s": float(args.load_observer_tau),
                                        "load_observer_max_rad": float(args.load_observer_max),
                                        "load_observer_joints": args.load_observer_joints,
                                        "int_leak": float(args.int_leak), "reset_int_center": int(args.reset_int_center),
                                        "comp_antiwindup": int(args.comp_antiwindup)}},
        "lm1b_search": {"knob": ("dlhr_b" if args.dlhr_b != 0.0 else "frozen_adj6_equivalent"),
                        "dlhr_b_rad": float(args.dlhr_b),
                        "primary_metric": "right_load_BW = 100*right_fn/(sum(body_mass)*9.81)",
                        "secondary_metric": "right_share_feet = 100*right_fn/(left_fn+right_fn)",
                        "baseline_freeze_manifest": str(HERE.parent / "baseline_freeze" / "BASELINE_FREEZE_MANIFEST.json"),
                        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "profile_knots_q10": [[float(x) for x in r] for r in profile],
        "support_polygon_left_bottom1mm": [[float(a), float(b)] for a, b in lpoly],
        "support_polygon_right_bottom1mm": [[float(a), float(b)] for a, b in rpoly],
        "actuator_names": action_names, "entity_joint_names": entity_names,
        "stage_B_path_q10": [[float(x) for x in r] for r in path_q10_B] if path_q10_B is not None else None,
        "stage_B_path_qH": [[float(x) for x in r] for r in path_qH_B] if path_qH_B is not None else None,
        "stage_B_path_diag": path_diag,
    }
    home_root = np.asarray([[0, 0, float(WONDERDUCK_HOME_BASE_HEIGHT), 1, 0, 0, 0]], dtype=np.float64)
    home_jd = [{n: float(HOMEJ[JN.index(n)]) for n in entity_names}]
    env.reset(seed=args.seed); sf._write_states(env, robot, home_root, home_jd)
    cur = sf._measure(env, robot, geom_min_z, prev_com=None)
    y0 = float(cur["com"][0, 1].item()); x0 = float(cur["com"][0, 0].item()); z0 = float(cur["com"][0, 2].item())
    init_rpy = [float(v) for v in cur["rpy_deg"][0]]; init_soft = float(cur["soft_min_margin"][0])
    init_left = cur["left_site_pos"][0].detach().cpu().numpy().copy()
    init_right = cur["right_site_pos"][0].detach().cpu().numpy().copy()
    print(f"START scheme={args.scheme} seed={args.seed} com=({x0*1000:.2f},{y0*1000:.2f},{z0*1000:.2f}) rpy={np.round(init_rpy,2)} softmin={init_soft:.3f}")
    # schedule: (phase, sA, sB) ; scheme A uses only sA
    dt = float(env.step_dt)
    sched = []
    def add_seg(name, dur, sA0, sA1, sB0=0.0, sB1=0.0):
        n = max(1, round(dur / dt))
        for i in range(n):
            u = (i + 1) / n
            u = 6 * u ** 5 - 15 * u ** 4 + 10 * u ** 3 if (sA0 != sA1 or sB0 != sB1) else (1.0 if (sA0 == sA1 == 1 or sB0 == sB1 == 1) else 0.0)
            sched.append((name, sA0 + (sA1 - sA0) * u, sB0 + (sB1 - sB0) * u))
    add_seg("init", args.init_s, 0, 0)
    if args.scheme == "A":
        add_seg("A_transfer", args.transfer_s, 0, 1)
        add_seg("hold", args.hold_a_s, 1, 1)
        add_seg("A_return", args.return_s, 1, 0)
        add_seg("center", args.center_s, 0, 0)
    else:
        add_seg("A_transfer", args.transfer_s, 0, 1)
        add_seg("A_hold", args.hold_a_s, 1, 1)
        add_seg("B_transfer", args.transfer_b_s, 1, 1, 0, 1)
        add_seg("B_hold", args.hold_b_s, 1, 1, 1, 1)
        add_seg("B_return", args.return_b_s, 1, 1, 1, 0)
        add_seg("A_hold2", args.hold_a_s, 1, 1, 0, 0)
        add_seg("A_return", args.return_s, 1, 0, 0, 0)
        add_seg("center", args.center_s, 0, 0, 0, 0)
    print("total steps", len(sched))
    ff_vec = None
    if args.ff_json:
        ff_map = json.loads(Path(args.ff_json).read_text())
        ff_vec = torch.zeros_like(home_row)
        for n, v in ff_map.items():
            ff_vec[action_idx[n]] = float(v)
    ff_a_vec = None; ff_b_vec = None
    if args.ff_a_json:
        fm = json.loads(Path(args.ff_a_json).read_text()); ff_a_vec = torch.zeros_like(home_row)
        for n, v in fm.items(): ff_a_vec[action_idx[n]] = float(v)
    if args.ff_b_json:
        fm = json.loads(Path(args.ff_b_json).read_text()); ff_b_vec = torch.zeros_like(home_row)
        for n, v in fm.items(): ff_b_vec[action_idx[n]] = float(v)
    # outer controller state
    int_err = torch.zeros_like(home_row); applied_prev = home_row.clone()
    load_est = torch.zeros_like(home_row)
    rng_noise = np.random.default_rng(int(args.seed) * 1009 + 17)
    sag_prev = 0.0; lat_prev = 0.0; prev_phase = None; anchor = None; ar_anchor = None
    weight_n_early = float(np.sum(env.sim.mj_model.body_mass)) * 9.81
    _expected_b_hold_steps = int(round(float(args.hold_b_s) / float(env.step_dt)))
    _raw_sensors = env.scene.sensors
    def _slot_mask(sensor_name):
        try:
            raw = sf._contact_data(_raw_sensors[sensor_name])
            fd = raw.get("found")
            if fd is None:
                return -1
            arr = fd.detach().float().cpu().numpy()
            arr = arr[0].reshape(-1) if arr.ndim >= 2 else arr.reshape(-1)
            mask = 0
            for i, v in enumerate(arr[:16]):
                if float(v) > 0.0:
                    mask |= (1 << i)
            return int(mask)
        except Exception:
            return -1
    rows = []; prev_com = cur["com"]
    for step, (phase, sA, sB) in enumerate(sched, 1):
        qA, roll_t_deg = qff(sA)
        if q10_B is not None and sB > 0:
            q10, qH_t = eval_B(sB)
        else:
            q10 = qA
            if args.head_mode == "D":
                H_D = np.array([0.62926685, 0.13158162, 0.0, 0.20])
                qH_t = HOMEJ[5:9] * (1 - sA) + H_D * sA
            else:
                qH_t = HOMEJ[5:9].copy()
        target = home_row.clone()
        for k, ai in enumerate(leg10_idx): target[ai] = float(q10[k])
        for k, ai in enumerate(head_idx): target[ai] = float(qH_t[k])
        if args.a_lhr_bias != 0.0:
            target[idx_lhr] += args.a_lhr_bias * float(sA) * (1.0 - min(max(float(sB), 0.0), 1.0))
        # L-M1b single unloading parameter P1: B-target left_hip_roll offset (ramped by sB)
        if args.dlhr_b != 0.0:
            target[idx_lhr] += float(args.dlhr_b) * float(sB)
        com_now = cur["com"][0].detach().cpu().numpy(); com_vel = cur["com_vel_fd"][0].detach().cpu().numpy()
        rpy_now = np.asarray(cur["rpy_deg"][0], dtype=float); ang = cur["ang_vel_b"][0].detach().cpu().numpy()
        if args.obs_noise_com_mm > 0 or args.obs_noise_rpy_deg > 0 or args.obs_noise_ang > 0:
            com_now = com_now + rng_noise.normal(0, args.obs_noise_com_mm * 1e-3, com_now.shape)
            com_vel = com_vel + rng_noise.normal(0, args.obs_noise_com_mm * 1e-2, com_vel.shape)
            rpy_now = rpy_now + rng_noise.normal(0, args.obs_noise_rpy_deg, rpy_now.shape)
            ang = ang + rng_noise.normal(0, args.obs_noise_ang, ang.shape)
        if (args.sag_a_return or args.center_sagittal) and phase == "A_return" and prev_phase != "A_return":
            rA1, cA1 = eval_refA(1.0)
            ar_anchor = {"x": float(com_now[0]), "pitch": float(rpy_now[1]),
                         "ref_x1": float(cA1[0]), "ref_pitch1": float(rA1[1])}
            sag_prev = 0.0
        in_B_phase = (path_q10_B is not None) and (phase in ("B_transfer", "B_hold", "B_return"))
        in_B = in_B_phase
        use_sag_A = (path_q10_B is None) or (not args.sagittal_in_b_only and not in_B_phase)
        if in_B and prev_phase != "B_transfer" and phase == "B_transfer":
            anchor = {"y": float(com_now[1]), "x": float(com_now[0]),
                      "roll": float(rpy_now[0]), "pitch": float(rpy_now[1])}
            rpyB0, comB0 = eval_refB(0.0)
            anchor["refB0_rpy"] = rpyB0.copy(); anchor["refB0_com"] = comB0.copy()
            if args.reset_int_b:
                int_err.zero_()
            sag_prev = 0.0; lat_prev = 0.0
        if in_B and anchor is not None:
            rpyB, comB = eval_refB(sB)
            # target = anchor actual A_hold + static-path relative delta, plus small requested offsets
            ref_rpy_t = np.array([anchor["roll"] + args.delta_roll_b_deg * sB,
                                  anchor["pitch"] + (rpyB[1] - anchor["refB0_rpy"][1]),
                                  anchor["roll"] * 0 + (rpyB[2] - anchor["refB0_rpy"][2])])
            ref_com_t = np.array([anchor["x"] + (comB[0] - anchor["refB0_com"][0]),
                                  anchor["y"] + args.delta_y_b * sB + (comB[1] - anchor["refB0_com"][1]),
                                  anchor["y"] * 0 + comB[2]])
            e_pitch = math.radians(float(rpy_now[1]) - float(ref_rpy_t[1]))
            e_x = float(com_now[0] - ref_com_t[0])
            sag_raw = args.kp_pitch * e_pitch + args.kd_pitch * float(ang[1]) + args.kp_x * e_x + args.kd_x * float(com_vel[0])
            sag_c = float(np.clip(sag_raw, -args.max_sag, args.max_sag))
            d_sag = float(np.clip(sag_c - sag_prev, -args.max_sag_step, args.max_sag_step))
            sag_app = sag_prev + d_sag; sag_prev = sag_app
            e_y_lat = float(ref_com_t[1] - com_now[1])
            e_roll_lat = math.radians(float(rpy_now[0]) - float(ref_rpy_t[0]))
            lat_raw = args.kp_lat_y * e_y_lat + args.kp_lat_roll * e_roll_lat + args.kd_lat_vy * (-float(com_vel[1]))
            lat_c = float(np.clip(lat_raw, -args.max_lat_roll, args.max_lat_roll))
            d_lat = float(np.clip(lat_c - lat_prev, -args.max_lat_step, args.max_lat_step))
            lat_app = lat_prev + d_lat; lat_prev = lat_app
            target[idx_la] += args.ankle_share * sag_app; target[idx_ra] -= args.ankle_share * sag_app
            target[idx_lh] += args.hip_pitch_share * sag_app; target[idx_rh] -= args.hip_pitch_share * sag_app
            target[action_idx["left_hip_roll"]] += lat_app
            # support-leg-only lateral correction by default (right leg follows its planned target)
        elif ((args.sag_a_return and phase == "A_return") or (args.center_sagittal and phase == "center")) and ar_anchor is not None:
            is_ret = (phase == "A_return")
            rpyA, comA = eval_refA(sA if is_ret else 0.0)
            if args.center_sagittal:
                # Blend the start-of-return anchoring mismatch out with sA so that the
                # A_return target ENDS at the HOME static reference, and center holds it.
                blend = (float(sA) if is_ret else 0.0)
                tx = float(comA[0]) + (ar_anchor["x"] - ar_anchor["ref_x1"]) * blend
                tp = float(rpyA[1]) + (ar_anchor["pitch"] - ar_anchor["ref_pitch1"]) * blend
            else:
                tx = ar_anchor["x"] + (comA[0] - ar_anchor["ref_x1"])
                tp = ar_anchor["pitch"] + (rpyA[1] - ar_anchor["ref_pitch1"])
            e_pitch = math.radians(float(rpy_now[1]) - float(tp))
            e_x = float(com_now[0] - tx)
            gain = args.sag_a_gain if (is_ret or args.sag_a_gain_center < 0) else args.sag_a_gain_center
            sag_raw = gain * (args.kp_pitch * e_pitch + args.kd_pitch * float(ang[1]) + args.kp_x * e_x + args.kd_x * float(com_vel[0]))
            sag_c = float(np.clip(sag_raw, -args.max_sag, args.max_sag))
            d_sag = float(np.clip(sag_c - sag_prev, -args.max_sag_step, args.max_sag_step))
            sag_app = sag_prev + d_sag; sag_prev = sag_app
            target[idx_la] += args.ankle_share * sag_app; target[idx_ra] -= args.ankle_share * sag_app
            target[idx_lh] += args.hip_pitch_share * sag_app; target[idx_rh] -= args.hip_pitch_share * sag_app
            lat_app = 0.0; lat_prev = 0.0
        elif use_sag_A:
            # sagittal feedback during A phases relative to static refA
            rpyA, comA = eval_refA(sA)
            e_pitch = math.radians(float(rpy_now[1]) - float(rpyA[1]))
            e_x = float(com_now[0] - comA[0])
            sag_raw = args.kp_pitch * e_pitch + args.kd_pitch * float(ang[1]) + args.kp_x * e_x + args.kd_x * float(com_vel[0])
            sag_c = float(np.clip(sag_raw, -args.max_sag, args.max_sag))
            d_sag = float(np.clip(sag_c - sag_prev, -args.max_sag_step, args.max_sag_step))
            sag_app = sag_prev + d_sag; sag_prev = sag_app
            target[idx_la] += args.ankle_share * sag_app; target[idx_ra] -= args.ankle_share * sag_app
            target[idx_lh] += args.hip_pitch_share * sag_app; target[idx_rh] -= args.hip_pitch_share * sag_app
            lat_app = 0.0; lat_prev = 0.0
        else:
            sag_app = 0.0; lat_app = 0.0; sag_prev = 0.0; lat_prev = 0.0
        if args.reset_int_center and phase == "center" and prev_phase != "center":
            int_err.zero_()
        prev_phase = phase
        if args.const_lat != 0.0:
            target[action_idx["left_hip_roll"]] += args.const_lat
        q_des_base = target.clone()
        qact = cur["joint_pos"][0]; qvel = cur["joint_vel"][0]
        if args.obs_noise_q_rad > 0 or args.obs_noise_qv > 0:
            qact = qact + torch.tensor(rng_noise.normal(0, args.obs_noise_q_rad, qact.shape), dtype=qact.dtype, device=qact.device)
            qvel = qvel + torch.tensor(rng_noise.normal(0, args.obs_noise_qv, qvel.shape), dtype=qvel.dtype, device=qvel.device)
        # ---- full-pose BAM load observer: delta_est = LPF(q_act - q_cmd_prev) ----
        # For BAM pure-P servos at quasi-static load, q_act = q_cmd + delta_load, so
        # subtracting delta_est from the position target cancels the compliance droop
        # without raising Kp/Ki.  It is computed independently for every leg joint.
        obs_off = torch.zeros_like(target)
        if args.load_observer_gain > 0.0:
            alpha = 1.0 - math.exp(-dt / max(args.load_observer_tau, 1e-3))
            if args.load_observer_joints == "leg10":
                obs_idx = [action_idx[JN[k]] for k in LEG10]
            else:
                obs_idx = list(range(len(action_names)))
            for ai in obs_idx:
                n = action_names[ai]
                ei = entity_idx[n]
                meas = float(qact[ei].item() - applied_prev[ai].item())
                load_est[ai] = float(load_est[ai].item() + alpha * (meas - float(load_est[ai].item())))
                obs_off[ai] = -args.load_observer_gain * float(np.clip(float(load_est[ai].item()),
                                                                      -args.load_observer_max, args.load_observer_max))
        comp = torch.zeros_like(target)
        int_pre = int_err.clone()
        support_names = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle")
        for ai, n in enumerate(action_names):
            ei = entity_idx[n]
            e = float(target[ai].item() - qact[ei].item()); v = float(qvel[ei].item())
            if args.int_leak > 0:
                int_err[ai] = float(int_err[ai].item() * (1.0 - args.int_leak * dt))
            ki = args.ki_joint * (args.support_ki_scale if n in support_names else 1.0)
            comp_unsat = args.kp_joint * e - args.kd_joint * v + ki * float(int_err[ai].item())
            if args.comp_antiwindup:
                # Conditional integration: do not wind further into saturation.
                sat_hi = comp_unsat > args.max_comp and e > 0
                sat_lo = comp_unsat < -args.max_comp and e < 0
                if not (sat_hi or sat_lo):
                    int_err[ai] = float(torch.clamp(int_err[ai] + e * dt, -args.int_clamp, args.int_clamp).item())
            else:
                int_err[ai] = float(torch.clamp(int_err[ai] + e * dt, -args.int_clamp, args.int_clamp).item())
            comp[ai] = args.kp_joint * e - args.kd_joint * v + ki * float(int_err[ai].item())
        comp_preclip = comp.clone()
        comp = torch.clamp(comp, -args.max_comp, args.max_comp)
        target = target + comp + obs_off
        scale_ff = sB if (q10_B is not None) else sA
        if args.ff_lhr != 0.0:
            target[action_idx["left_hip_roll"]] += args.ff_lhr * scale_ff
        if ff_vec is not None:
            target = target + ff_vec * scale_ff
        if ff_a_vec is not None:
            target = target + ff_a_vec * sA
        if ff_b_vec is not None:
            target = target + ff_b_vec * sB
        target = torch.minimum(torch.maximum(target, soft_lo + 0.02), soft_hi - 0.02)
        target = torch.minimum(torch.maximum(target, phys_lo_t), phys_hi_t)
        delta = torch.clamp(target - applied_prev, -args.max_target_step, args.max_target_step)
        applied = applied_prev + delta; applied_prev = applied
        raw = sf._action_for_target(env, robot, applied.unsqueeze(0))
        step_nan = bool(not torch.isfinite(raw).all().item())
        env.step(raw)
        m = sf._measure(env, robot, geom_min_z, prev_com=cur["com"]); cur = m
        com = np.asarray(m["com"][0].detach().cpu().numpy()); rpy = np.asarray(m["rpy_deg"][0], dtype=float)
        ls = float(np.linalg.norm(m["left_site_pos"][0].detach().cpu().numpy()[:2] - init_left[:2]) * 1000)
        rs = float(np.linalg.norm(m["right_site_pos"][0].detach().cpu().numpy()[:2] - init_right[:2]) * 1000)
        lfn = float(m["left_fn"][0]); rfn = float(m["right_fn"][0])
        lcnt = float(m["left_count"][0]); rcnt = float(m["right_count"][0])
        margin_mm = float(np.min(-(lh.equations[:, :2] @ com[:2] + lh.equations[:, 2])) * 1000)
        tilt = float(np.degrees(np.arccos(np.clip(math.cos(math.radians(rpy[0])) * math.cos(math.radians(rpy[1])), -1, 1))))
        q_act_all = m["joint_pos"][0].detach().cpu().numpy()
        q_des_np = q_des_base.detach().cpu().numpy()
        q_act_by_action = np.array([q_act_all[entity_idx[n]] for n in action_names])
        qerr_all = q_act_by_action - q_des_np
        qerr_max = float(np.max(np.abs(qerr_all)))
        r_leg_err = [round(float(qerr_all[action_idx[n]]), 3) for n in ("right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")]
        lhr_q = float(q_act_all[entity_idx["left_hip_roll"]])
        lhr_soft = min(lhr_q - soft_by_name["left_hip_roll"][0], soft_by_name["left_hip_roll"][1] - lhr_q)
        sm_arg = int(m["soft_margin_argmin"][0].item()) if m.get("soft_margin_per_joint") is not None else -1
        soft_argname = entity_names[sm_arg] if 0 <= sm_arg < len(entity_names) else ""
        finite = bool(np.isfinite(com).all() and np.isfinite(rpy).all())
        q_des_np = q_des_base.detach().cpu().numpy(); applied_np = applied.detach().cpu().numpy()
        q_act_action = np.array([q_act_all[entity_idx[n]] for n in action_names])
        leg_names = ["left_hip_yaw","left_hip_roll","left_hip_pitch","left_knee","left_ankle","right_hip_yaw","right_hip_roll","right_hip_pitch","right_knee","right_ankle"]
        extra = {}
        for ln in leg_names:
            ai = action_idx[ln]
            extra[f"des_{ln}"] = round(float(q_des_np[ai]), 4)
            extra[f"act_{ln}"] = round(float(q_act_action[ai]), 4)
            extra[f"err_{ln}"] = round(float(q_act_action[ai] - q_des_np[ai]), 4)
            extra[f"cmd_{ln}"] = round(float(applied_np[ai]), 4)
            extra[f"comp_{ln}"] = round(float(comp_preclip[ai].item()), 4)
            extra[f"comp_clip_{ln}"] = round(float(comp[ai].item()), 4)
            extra[f"int_{ln}"] = round(float(int_pre[ai].item()), 4)
            extra[f"obs_{ln}"] = round(float(obs_off[ai].item()), 4)
            extra[f"load_est_{ln}"] = round(float(load_est[ai].item()), 4)
        for hn in ["neck_pitch","head_pitch","head_yaw","head_roll"]:
            ai = action_idx[hn]; extra[f"act_{hn}"] = round(float(q_act_action[ai]),4); extra[f"err_{hn}"] = round(float(q_act_action[ai]-q_des_np[ai]),4)
        ls_site = m["left_site_pos"][0].detach().cpu().numpy(); rs_site = m["right_site_pos"][0].detach().cpu().numpy()
        left_leg_names = ["left_hip_yaw","left_hip_roll","left_hip_pitch","left_knee","left_ankle"]
        ll_softs = {}
        for ln in left_leg_names:
            qln = float(q_act_all[entity_idx[ln]])
            ll_softs[ln] = min(qln - soft_by_name[ln][0], soft_by_name[ln][1] - qln)
        ll_soft_min = min(ll_softs.values()); ll_soft_arg = min(ll_softs, key=ll_softs.get)
        right_slot_mask = _slot_mask("smoke_right_foot_contact")
        left_slot_mask = _slot_mask("smoke_left_foot_contact")
        weight_now = weight_n_early
        metric_valid = bool(np.isfinite(lfn) and np.isfinite(rfn) and np.isfinite(weight_now) and (lfn + rfn) > 0.0 and weight_now > 0.0)
        r_share_feet = (100.0 * rfn / (lfn + rfn)) if metric_valid else float("nan")
        r_load_bw = (100.0 * rfn / weight_now) if metric_valid else float("nan")
        l_load_bw = (100.0 * lfn / weight_now) if metric_valid else float("nan")
        extra.update({"left_site_x_mm": round(float(ls_site[0]*1000),2), "left_site_y_mm": round(float(ls_site[1]*1000),2),
                      "right_site_x_mm": round(float(rs_site[0]*1000),2), "right_site_y_mm": round(float(rs_site[1]*1000),2),
                      "int_err_lhr": round(float(int_err[action_idx["left_hip_roll"]].item()),4),
                      "right_share_feet_pct": round(float(r_share_feet),4),
                      "right_load_bw_pct": round(float(r_load_bw),4),
                      "left_load_bw_pct": round(float(l_load_bw),4),
                      "left_fz_n": round(float(m["left_fz"][0]),4) if "left_fz" in m else None,
                      "right_fz_n": round(float(m["right_fz"][0]),4) if "right_fz" in m else None,
                      "metric_valid": metric_valid,
                      "right_slot_mask": right_slot_mask, "left_slot_mask": left_slot_mask,
                      "left_leg_soft_min": round(float(ll_soft_min),4), "left_leg_soft_arg": ll_soft_arg,
                      "left_soft_hip_yaw": round(float(ll_softs["left_hip_yaw"]),4),
                      "left_soft_hip_roll": round(float(ll_softs["left_hip_roll"]),4),
                      "left_soft_hip_pitch": round(float(ll_softs["left_hip_pitch"]),4),
                      "left_soft_knee": round(float(ll_softs["left_knee"]),4),
                      "left_soft_ankle": round(float(ll_softs["left_ankle"]),4)})
        row = dict(step=step, phase=phase, sA=round(sA, 4), sB=round(sB, 4), sag=round(sag_app, 4), lat=round(lat_app, 4), qerr_max=round(qerr_max, 3),
                   com_y_mm=round(com[1] * 1000, 2), com_x_mm=round(com[0] * 1000, 2),
                   com_z_mm=round(com[2] * 1000, 2), com_margin_left_mm=round(margin_mm, 3),
                   roll=round(rpy[0], 2), pitch=round(rpy[1], 2), yaw=round(rpy[2], 2), tilt=round(tilt, 2),
                   left_fn=round(lfn, 3), right_fn=round(rfn, 3), right_share_pct=round(100 * rfn / max(lfn + rfn, 1e-9), 2),
                   left_cnt=lcnt, right_cnt=rcnt,
                   right_z_mm=round(float(m["right_min_z"][0]) * 1000, 2),
                   right_upper_z_mm=round(float(m["right_upper_min_z"][0]) * 1000, 2),
                   left_z_mm=round(float(m["left_min_z"][0]) * 1000, 2),
                   left_upper_z_mm=round(float(m["left_upper_min_z"][0]) * 1000, 2),
                   soft_min=round(float(m["soft_min_margin"][0]), 4), soft_arg=soft_argname,
                   left_hip_roll_soft=round(float(lhr_soft), 4), phys_min=round(float(m["joint_min_margin"][0]), 4),
                   max_ratio=round(float(m["actuator_max_ratio"][0]), 3), sat99=int(m["actuator_sat99"][0]),
                   other_cnt=round(float(m["other_count"][0]), 2), self_found=round(float(m["self_collision_found"][0]), 2),
                   lslip=round(ls, 2), rslip=round(rs, 2), finite=finite)
        row.update(extra)
        rows.append(row)
        if step % args.print_every == 0 or step == len(sched) or (step > 1 and rows[-2]["phase"] != phase):
            print(f"{step:4d} {phase:10s} sA={sA:.2f} sB={sB:.2f} y={row['com_y_mm']:6.2f} x={row['com_x_mm']:6.2f} m={row['com_margin_left_mm']:5.2f} roll={row['roll']:6.2f} fn={lfn:.2f}/{rfn:.2f} ({row['right_share_pct']:4.1f}%) c={lcnt:.0f}/{rcnt:.0f} rz={row['right_z_mm']:5.2f} soft={row['soft_min']:.3f} lhr={row['left_hip_roll_soft']:.3f} rat={row['max_ratio']:.2f} oth={row['other_cnt']} sl={row['lslip']:.2f}/{row['rslip']:.2f} qerr={row['qerr_max']:.2f} lat={row['lat']:.3f} rleg_err={r_leg_err}")
    # summary
    weight_n = weight_n_early
    min_contact_force = max(0.05 * weight_n, 1e-6)
    hold_rows = [r for r in rows if r["phase"] in ("B_hold", "hold")]
    center_rows = [r for r in rows if r["phase"] == "center"]
    end = center_rows[-1] if center_rows else rows[-1]
    init_y_mm = y0 * 1000.0; init_x_mm = x0 * 1000.0
    def stats(rr, key):
        vals = [r[key] for r in rr]
        return {"mean": round(float(np.mean(vals)), 3), "min": round(float(min(vals)), 3), "max": round(float(max(vals)), 3)}
    hold_stats = {
        "n_steps": len(hold_rows),
        "com_y_mm": stats(hold_rows, "com_y_mm"), "com_x_mm": stats(hold_rows, "com_x_mm"),
        "com_margin_left_mm": stats(hold_rows, "com_margin_left_mm"),
        "right_share_pct": stats(hold_rows, "right_share_pct"),
        "left_fn": stats(hold_rows, "left_fn"), "right_fn": stats(hold_rows, "right_fn"),
        "right_z_mm": stats(hold_rows, "right_z_mm"),
        "right_cnt_min": float(min(r["right_cnt"] for r in hold_rows)),
        "left_cnt_min": float(min(r["left_cnt"] for r in hold_rows)),
        "roll_deg": stats(hold_rows, "roll"), "pitch_deg": stats(hold_rows, "pitch"),
        "left_hip_roll_soft": stats(hold_rows, "left_hip_roll_soft"),
        "soft_min": stats(hold_rows, "soft_min"),
        "max_ratio": stats(hold_rows, "max_ratio"),
        "max_slip": round(float(max(max(r["lslip"] for r in hold_rows), max(r["rslip"] for r in hold_rows))), 3),
    }
    # L-M1a acceptance checks (thresholds fixed before run)
    right_share_mean = hold_stats["right_share_pct"]["mean"]
    checks = {
        "hold_right_load_lt_50pct_bw": right_share_mean < 50.0,
        "hold_left_is_primary_support_gt_50pct": (100.0 - right_share_mean) > 50.0,
        "hold_right_foot_in_contact_light": hold_stats["right_cnt_min"] > 0 and hold_stats["right_fn"]["mean"] > 0.0,
        "hold_com_margin_mean_ge_1p0mm": hold_stats["com_margin_left_mm"]["mean"] >= 1.0,
        "hold_com_margin_min_ge_0mm": hold_stats["com_margin_left_mm"]["min"] >= 0.0,
        "left_hip_roll_soft_margin_ge_0p03rad": hold_stats["left_hip_roll_soft"]["min"] >= 0.03,
        "all_joint_soft_margin_ge_0p03rad": hold_stats["soft_min"]["min"] >= 0.03,
        "all_joint_soft_margin_ge_0p03rad_whole_run": min(r["soft_min"] for r in rows) >= 0.03,
        "max_torque_ratio_le_0p30": max(r["max_ratio"] for r in rows) <= 0.30,
        "max_slip_le_5mm": max(max(r["lslip"] for r in rows), max(r["rslip"] for r in rows)) <= 5.0,
        "no_other_body_ground_contact": all(r["other_cnt"] == 0.0 for r in rows),
        "no_self_collision_sensor": all(r["self_found"] == 0.0 for r in rows),
        "no_nan_or_nonfinite": all(r["finite"] for r in rows),
        "max_tilt_le_35deg": max(r["tilt"] for r in rows) <= 35.0,
        "no_actuator_saturation_99": all(r["sat99"] == 0 for r in rows),
        "min_physical_margin_gt_0": min(r["phys_min"] for r in rows) > 0.0,
        "return_center_y_residual_le_2mm": abs(end["com_y_mm"] - init_y_mm) <= 2.0,
        "return_center_x_residual_le_2mm": abs(end["com_x_mm"] - init_x_mm) <= 2.0,
        "return_center_roll_le_3deg": abs(end["roll"]) <= 3.0,
        "return_center_pitch_le_3deg": abs(end["pitch"]) <= 3.0,
        "return_center_both_feet_contact": end["left_fn"] > min_contact_force and end["right_fn"] > min_contact_force and end["left_cnt"] > 0 and end["right_cnt"] > 0,
    }
    checks = {k: bool(v) for k, v in checks.items()}
    pass_all = bool(all(checks.values()))

    # ---------- L-M1b audit / T15 metrics ----------
    def _full_stats(vals):
        arr = np.asarray(vals, dtype=float)
        if arr.size == 0 or not np.isfinite(arr).all():
            return {"n": int(arr.size), "valid": False, "mean": None, "min": None, "median": None, "p95": None, "max": None}
        return {"n": int(arr.size), "valid": True, "mean": round(float(arr.mean()), 4),
                "min": round(float(arr.min()), 4), "median": round(float(np.median(arr)), 4),
                "p95": round(float(np.percentile(arr, 95)), 4), "max": round(float(arr.max()), 4)}
    def _rolling_peak(vals, win=10):
        if len(vals) < win or not np.isfinite(np.asarray(vals, dtype=float)).all():
            return None
        arr = np.asarray(vals, dtype=float)
        return round(float(max(arr[i:i+win].mean() for i in range(len(arr)-win+1))), 4)
    bh_metric_valid = bool(len(hold_rows) == _expected_b_hold_steps and all(bool(r.get("metric_valid", False)) for r in hold_rows))
    rl_vals = [float(r["right_load_bw_pct"]) for r in hold_rows]
    sf_vals = [float(r["right_share_feet_pct"]) for r in hold_rows]
    right_bw_stats = _full_stats(rl_vals)
    right_feet_stats = _full_stats(sf_vals)
    def _contact_summary(rows_all):
        out = {}
        for side in ("left", "right"):
            ck, fk, mk = f"{side}_cnt", f"{side}_fn", f"{side}_slot_mask"
            missing = []; liftoff = []; reimpact = []; switch = []; spike = []
            prev = None
            for r in rows_all:
                cnt = float(r[ck]); fn = float(r[fk]); mask = int(r.get(mk, -1))
                if cnt == 0:
                    missing.append({"step": int(r["step"]), "phase": r["phase"], "cnt": cnt, "fn": fn})
                if prev is not None:
                    pc, pf, pm = prev
                    if pc > 0 and cnt == 0:
                        liftoff.append({"step": int(r["step"]), "phase": r["phase"], "prev_cnt": pc, "prev_fn": pf})
                    if (pc == 0 and cnt > 0) or (pf <= 1e-6 and fn > 0.05 * weight_n):
                        reimpact.append({"step": int(r["step"]), "phase": r["phase"], "prev_cnt": pc, "cnt": cnt, "prev_fn": pf, "fn": fn})
                    if pc > 0 and cnt > 0 and (cnt != pc or (pm >= 0 and mask >= 0 and mask != pm)):
                        switch.append({"step": int(r["step"]), "phase": r["phase"], "prev_cnt": pc, "cnt": cnt,
                                       "prev_mask": pm, "mask": mask})
                    if abs(fn - pf) > 0.10 * weight_n:
                        spike.append({"step": int(r["step"]), "phase": r["phase"], "delta_fn": round(fn - pf, 4)})
                prev = (cnt, fn, mask)
            out[side] = {"contact_missing_steps": len(missing), "contact_missing_first20": missing[:20],
                         "unexpected_liftoff_events": len(liftoff), "unexpected_liftoff_first20": liftoff[:20],
                         "reimpact_events": len(reimpact), "reimpact_first20": reimpact[:20],
                         "contact_switch_events": len(switch), "contact_switch_first20": switch[:20],
                         "force_spike_events_gt_0p1bw": len(spike), "force_spike_first20": spike[:20],
                         "min_cnt": float(min(float(r[ck]) for r in rows_all)),
                         "hover_steps_z_gt_2mm": int(sum(1 for r in rows_all if float(r[f"{side}_z_mm"]) > 2.0)),
                         "max_z_mm": round(float(max(float(r[f"{side}_z_mm"]) for r in rows_all)), 3)}
        return out
    contact_summary = _contact_summary(rows)
    right_absent_all = contact_summary["right"]["contact_missing_steps"]
    left_absent_all = contact_summary["left"]["contact_missing_steps"]
    right_hover_all = contact_summary["right"]["hover_steps_z_gt_2mm"]
    left_hover_all = contact_summary["left"]["hover_steps_z_gt_2mm"]
    left_leg_names = ["left_hip_yaw","left_hip_roll","left_hip_pitch","left_knee","left_ankle"]
    right_leg_names = ["right_hip_yaw","right_hip_roll","right_hip_pitch","right_knee","right_ankle"]
    def _err_summary(keys, subset):
        out = {}
        for j in keys:
            vals = [abs(float(r["err_"+j])) for r in subset]
            mx = max(vals) if vals else None
            idx = int(np.argmax(vals)) if vals else 0
            out[j] = {"mean_abs": round(float(np.mean(vals)), 4) if vals else None,
                      "max_abs": round(float(mx), 4) if mx is not None else None,
                      "max_step": int(subset[idx]["step"]) if vals else None,
                      "max_phase": subset[idx]["phase"] if vals else None}
        return out
    left_err_hold = _err_summary(left_leg_names, hold_rows)
    right_err_hold = _err_summary(right_leg_names, hold_rows)
    left_err_all = _err_summary(left_leg_names, rows)
    left_soft_min_all = min(float(r["left_leg_soft_min"]) for r in rows)
    left_soft_min_hold = min(float(r["left_leg_soft_min"]) for r in hold_rows)
    left_soft_row = min(rows, key=lambda r: float(r["left_leg_soft_min"]))
    left_soft_row_hold = min(hold_rows, key=lambda r: float(r["left_leg_soft_min"]))
    left_soft_per_joint_hold = {j: round(min(float(r["left_soft_"+j.replace("left_","")]) for r in hold_rows), 4) for j in left_leg_names}
    left_soft_per_joint_all = {j: round(min(float(r["left_soft_"+j.replace("left_","")]) for r in rows), 4) for j in left_leg_names}
    left_fn_max_all = max(float(r["left_fn"]) for r in rows)
    left_fn_max_row = max(rows, key=lambda r: float(r["left_fn"]))
    left_fn_max_hold = max(float(r["left_fn"]) for r in hold_rows)
    right_fn_max_all = max(float(r["right_fn"]) for r in rows)
    last10 = center_rows[-10:] if len(center_rows) >= 10 else center_rows
    def _res_stats(subset, key, init_val):
        vals = [float(r[key]) - init_val for r in subset]
        return {"mean": round(float(np.mean(vals)), 4), "max_abs": round(float(max(abs(v) for v in vals)), 4),
                "min": round(float(min(vals)), 4), "max": round(float(max(vals)), 4)}
    return_window = {"n": len(last10),
                     "x_residual_mm": _res_stats(last10, "com_x_mm", init_x_mm),
                     "y_residual_mm": _res_stats(last10, "com_y_mm", init_y_mm),
                     "roll_deg": {"mean": round(float(np.mean([float(r["roll"]) for r in last10])), 3),
                                  "max_abs": round(float(max(abs(float(r["roll"])) for r in last10)), 3)},
                     "pitch_deg": {"mean": round(float(np.mean([float(r["pitch"]) for r in last10])), 3),
                                   "max_abs": round(float(max(abs(float(r["pitch"])) for r in last10)), 3)},
                     "left_cnt_min": float(min(float(r["left_cnt"]) for r in last10)),
                     "right_cnt_min": float(min(float(r["right_cnt"]) for r in last10))}
    phase_order = ["init","A_transfer","A_hold","B_transfer","B_hold","B_return","A_hold2","A_return","center"]
    slip_phase = {}
    for ph in phase_order:
        rr = [r for r in rows if r["phase"] == ph]
        if rr:
            slip_phase[ph] = {"n_steps": len(rr),
                              "left_max_mm": round(max(float(r["lslip"]) for r in rr), 3),
                              "right_max_mm": round(max(float(r["rslip"]) for r in rr), 3),
                              "left_end_mm": round(float(rr[-1]["lslip"]), 3),
                              "right_end_mm": round(float(rr[-1]["rslip"]), 3)}
    lm1b_metrics = {
        "metric_definitions": {
            "right_share_feet_pct": "100 * right_fn / (left_fn + right_fn)  [fraction of measured two-foot normal force]",
            "right_load_bw_pct": "100 * right_fn / (sum(body_mass) * 9.81)  [fraction of robot weight; PRIMARY L-M1b target]",
            "right_fn_source": "smoke_right_foot_contact normal_force_sum (sum of contact-frame normal components over valid slots)",
            "robot_mass_kg": round(weight_n / 9.81, 6), "weight_n": round(weight_n, 4),
            "gravity_m_s2": 9.81,
            "primary_target_metric": "right_load_bw_pct",
            "official_50pct_check_metric": "right_share_pct (right_share_feet_pct; historical check name uses _bw but implementation is feet-share)",
            "sampling": "50 Hz control steps; B_hold phase = all control steps labelled B_hold (expected 75 steps = 1.5 s)",
            "peak_rule": "single-step maximum over all B_hold steps",
            "rolling_window_rule": "0.2 s = 10 consecutive control steps, stride 1, complete windows only (no padding/wrap); stride-1 mean max",
            "missing_data_rule": "any non-finite/denominator<=0/invalid contact metric in B_hold -> metric_valid=false, no imputation/drop; candidate fails/stops"
        },
        "hold_b_expected_steps": _expected_b_hold_steps,
        "hold_b_n_steps": len(hold_rows),
        "hold_b_metric_valid": bh_metric_valid,
        "right_load_bw_pct": right_bw_stats,
        "right_share_feet_pct": right_feet_stats,
        "right_load_bw_rolling_10_max_pct": _rolling_peak(rl_vals, 10),
        "right_share_feet_rolling_10_max_pct": _rolling_peak(sf_vals, 10),
        "right_load_bw_peak_step": int(hold_rows[int(np.argmax(rl_vals))]["step"]) if bh_metric_valid else None,
        "right_share_feet_peak_step": int(hold_rows[int(np.argmax(sf_vals))]["step"]) if bh_metric_valid else None,
        "right_load_bw_steps_gt_10pct": int(sum(1 for v in rl_vals if v > 10.0)),
        "right_load_bw_steps_gt_12pct": int(sum(1 for v in rl_vals if v > 12.0)),
        "right_load_bw_steps_gt_15pct": int(sum(1 for v in rl_vals if v > 15.0)),
        "right_load_bw_steps_gt_20pct": int(sum(1 for v in rl_vals if v > 20.0)),
        "left_fn_max_all_n": round(left_fn_max_all, 4),
        "left_fn_max_all_step": int(left_fn_max_row["step"]), "left_fn_max_all_phase": left_fn_max_row["phase"],
        "left_fn_max_hold_n": round(left_fn_max_hold, 4),
        "right_fn_max_all_n": round(right_fn_max_all, 4),
        "contact_events": contact_summary,
        "left_leg_tracking_error_B_hold_rad": left_err_hold,
        "right_leg_tracking_error_B_hold_rad": right_err_hold,
        "left_leg_tracking_error_all_rad": left_err_all,
        "left_leg_soft_min_all_rad": round(left_soft_min_all, 4),
        "left_leg_soft_argmin_all": {"step": int(left_soft_row["step"]), "phase": left_soft_row["phase"], "arg": left_soft_row["left_leg_soft_arg"]},
        "left_leg_soft_min_hold_rad": round(left_soft_min_hold, 4),
        "left_leg_soft_argmin_hold": {"step": int(left_soft_row_hold["step"]), "phase": left_soft_row_hold["phase"], "arg": left_soft_row_hold["left_leg_soft_arg"]},
        "left_leg_soft_per_joint_hold_rad": left_soft_per_joint_hold,
        "left_leg_soft_per_joint_all_rad": left_soft_per_joint_all,
        "phase_slip": slip_phase,
        "return_center_last10_stats": return_window,
    }
    all_steps_metric_valid = all(bool(r.get("metric_valid", False)) for r in rows)
    t15_checks = {
        "hold_window_complete": bool(len(hold_rows) == _expected_b_hold_steps),
        "hold_metric_valid": bh_metric_valid,
        "all_steps_metric_valid": bool(all_steps_metric_valid),
        "right_load_bw_mean_in_14_16pct": bool(bh_metric_valid and right_bw_stats["valid"] and 14.0 <= right_bw_stats["mean"] <= 16.0),
        "right_load_bw_peak_lt_20pct": bool(bh_metric_valid and right_bw_stats["valid"] and right_bw_stats["max"] < 20.0),
        "right_contact_all_trajectory": bool(right_absent_all == 0 and right_hover_all == 0),
        "left_contact_all_trajectory": bool(left_absent_all == 0 and left_hover_all == 0),
        "no_unexpected_liftoff": bool(contact_summary["left"]["unexpected_liftoff_events"] == 0 and contact_summary["right"]["unexpected_liftoff_events"] == 0),
        "no_reimpact": bool(contact_summary["left"]["reimpact_events"] == 0 and contact_summary["right"]["reimpact_events"] == 0),
        "all_21_official_checks": pass_all,
    }
    t15_checks = {k: bool(v) for k, v in t15_checks.items()}
    pass_t15 = bool(all(t15_checks.values()))
    stop_flags = {
        "contact_missing_any": bool(right_absent_all > 0 or left_absent_all > 0),
        "unexpected_liftoff": bool(contact_summary["left"]["unexpected_liftoff_events"] > 0 or contact_summary["right"]["unexpected_liftoff_events"] > 0),
        "reimpact": bool(contact_summary["left"]["reimpact_events"] > 0 or contact_summary["right"]["reimpact_events"] > 0),
        "official_any_check_fail": bool(not pass_all),
        "t15_any_check_fail": bool(not pass_t15),
    }
    summary = {
        "task": "L-M1a left-support loading with right-foot controlled unloading",
        "scheme": args.scheme, "seed": int(args.seed), "pass": pass_all, "checks": checks,
        "pass_lm1b_t15": pass_t15, "lm1b_t15_checks": t15_checks,
        "lm1b_stop_flags": stop_flags, "lm1b_stop_candidate_recommended": bool(any(stop_flags.values())),
        "lm1b_metrics": lm1b_metrics,
        "initial": {"com_x_mm": round(init_x_mm, 3), "com_y_mm": round(init_y_mm, 3), "com_z_mm": round(z0 * 1000, 3),
                    "rpy_deg": init_rpy, "soft_min_margin_rad": round(init_soft, 4)},
        "hold": hold_stats,
        "return_center": {"end_com_y_mm": end["com_y_mm"], "end_com_x_mm": end["com_x_mm"],
                          "y_residual_mm": round(end["com_y_mm"] - init_y_mm, 3),
                          "x_residual_mm": round(end["com_x_mm"] - init_x_mm, 3),
                          "end_roll_deg": end["roll"], "end_pitch_deg": end["pitch"], "end_yaw_deg": end["yaw"],
                          "end_left_fn_n": end["left_fn"], "end_right_fn_n": end["right_fn"],
                          "end_left_cnt": end["left_cnt"], "end_right_cnt": end["right_cnt"]},
        "overall": {"n_steps": len(rows),
                    "max_slip_left_mm": round(float(max(r["lslip"] for r in rows)), 3),
                    "max_slip_right_mm": round(float(max(r["rslip"] for r in rows)), 3),
                    "min_soft_margin_rad": round(float(min(r["soft_min"] for r in rows)), 4),
                    "min_left_hip_roll_soft_margin_rad": round(float(min(r["left_hip_roll_soft"] for r in rows)), 4),
                    "min_physical_margin_rad": round(float(min(r["phys_min"] for r in rows)), 4),
                    "max_torque_ratio": round(float(max(r["max_ratio"] for r in rows)), 3),
                    "max_other_contact_count": float(max(r["other_cnt"] for r in rows)),
                    "max_self_collision_found": float(max(r["self_found"] for r in rows)),
                    "max_tilt_deg": round(float(max(r["tilt"] for r in rows)), 3),
                    "min_left_fn_n": round(float(min(r["left_fn"] for r in rows)), 3),
                    "min_right_fn_n": round(float(min(r["right_fn"] for r in rows)), 3),
                    "weight_n": round(weight_n, 4),
                    "right_contact_absent_steps": int(sum(1 for r in rows if r["right_cnt"] == 0)),
                    "right_hover_steps_z_gt_2mm": int(sum(1 for r in rows if r["right_z_mm"] > 2.0)),
                    "max_right_z_mm": round(float(max(r["right_z_mm"] for r in rows)), 2)},
        "thresholds": {"right_share_lt_pct": 50.0, "com_margin_mean_ge_mm": 1.0, "com_margin_min_ge_mm": 0.0,
                       "soft_margin_ge_rad": 0.03, "max_torque_ratio": 0.30, "max_slip_mm": 5.0,
                       "max_tilt_deg": 35.0, "return_center_residual_mm": 2.0, "return_center_roll_pitch_deg": 3.0},
    }
    print("HOLD stats:", json.dumps(hold_stats, ensure_ascii=False))
    print("RETURN:", json.dumps(summary["return_center"], ensure_ascii=False, default=lambda o: o.item() if hasattr(o,"item") else str(o)))
    print("OVERALL:", json.dumps(summary["overall"], ensure_ascii=False, default=lambda o: o.item() if hasattr(o,"item") else str(o)))
    print("CHECKS:", json.dumps(checks, ensure_ascii=False))
    print("PASS_LM1A", pass_all)
    print("LM1B_T15_CHECKS:", json.dumps(t15_checks, ensure_ascii=False))
    print("PASS_LM1B_T15", pass_t15)
    (run_dir / "config.json").write_text(json.dumps(config_record, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    with open(run_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", choices=["A", "B", "C2", "C3", "C4", "C4B", "C4D", "C4E", "C4F"], default="C2")
    ap.add_argument("--y-target", type=float, default=0.022, help="stage-A nominal COM y target (scheme A: set 0.024)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--friction", type=float, default=1.0)
    ap.add_argument("--vin-min", type=float, default=None); ap.add_argument("--vin-max", type=float, default=None)
    ap.add_argument("--delay-min", type=int, default=None); ap.add_argument("--delay-max", type=int, default=None)
    ap.add_argument("--bias-min", type=float, default=None); ap.add_argument("--bias-max", type=float, default=None)
    ap.add_argument("--obs-noise-q-rad", type=float, default=0.0)
    ap.add_argument("--obs-noise-qv", type=float, default=0.0)
    ap.add_argument("--obs-noise-rpy-deg", type=float, default=0.0)
    ap.add_argument("--obs-noise-com-mm", type=float, default=0.0)
    ap.add_argument("--obs-noise-ang", type=float, default=0.0)
    ap.add_argument("--init-s", type=float, default=0.5)
    ap.add_argument("--transfer-s", type=float, default=2.0); ap.add_argument("--hold-a-s", type=float, default=0.3)
    ap.add_argument("--transfer-b-s", type=float, default=3.0); ap.add_argument("--hold-b-s", type=float, default=1.5)
    ap.add_argument("--return-b-s", type=float, default=3.0); ap.add_argument("--return-s", type=float, default=3.0)
    ap.add_argument("--center-s", type=float, default=1.0)
    ap.add_argument("--kp-joint", type=float, default=2.0); ap.add_argument("--ki-joint", type=float, default=0.5)
    ap.add_argument("--kd-joint", type=float, default=0.0); ap.add_argument("--max-comp", type=float, default=0.25)
    ap.add_argument("--max-target-step", type=float, default=0.04)
    ap.add_argument("--print-every", type=int, default=20); ap.add_argument("--out-csv", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--z-arc", type=float, default=0.002)
    ap.add_argument("--kp-x", type=float, default=8.0); ap.add_argument("--kd-x", type=float, default=0.6)
    ap.add_argument("--kp-pitch", type=float, default=1.2); ap.add_argument("--kd-pitch", type=float, default=0.05)
    ap.add_argument("--max-sag", type=float, default=0.08); ap.add_argument("--max-sag-step", type=float, default=0.006)
    ap.add_argument("--kp-lat-y", type=float, default=12.0); ap.add_argument("--kp-lat-roll", type=float, default=1.2)
    ap.add_argument("--kd-lat-vy", type=float, default=0.2); ap.add_argument("--max-lat-roll", type=float, default=0.08)
    ap.add_argument("--max-lat-step", type=float, default=0.010); ap.add_argument("--reset-int-b", type=int, default=1)
    ap.add_argument("--delta-y-b", type=float, default=0.001)
    ap.add_argument("--delta-roll-b-deg", type=float, default=0.0)
    ap.add_argument("--sagittal-in-b-only", type=int, default=1)
    ap.add_argument("--sag-a-return", type=int, default=0)
    ap.add_argument("--sag-a-gain", type=float, default=0.5)
    ap.add_argument("--a-lhr-bias", type=float, default=0.0, help="left_hip_roll target bias during A phases / early B transfer")
    ap.add_argument("--dlhr-b", type=float, default=0.0, help="L-M1b single knob P1: additive left_hip_roll B target offset (rad, ramped by sB); default 0 = frozen adj6 target")
    ap.add_argument("--center-sagittal", type=int, default=0, help="1 = keep A_return sagittal through blend-to-HOME and active in center")
    ap.add_argument("--sag-a-gain-center", type=float, default=-1.0, help="<-0 uses sag-a-gain")
    ap.add_argument("--load-observer-gain", type=float, default=0.0, help="full-pose BAM droop offset observer gain (0=off)")
    ap.add_argument("--load-observer-tau", type=float, default=0.3, help="observer LPF time constant s")
    ap.add_argument("--load-observer-max", type=float, default=0.25, help="observer offset clamp rad")
    ap.add_argument("--load-observer-joints", choices=["leg10", "all"], default="leg10")
    ap.add_argument("--reset-int-center", type=int, default=0)
    ap.add_argument("--comp-antiwindup", type=int, default=0)
    ap.add_argument("--const-lat", type=float, default=0.0)
    ap.add_argument("--ff-lhr", type=float, default=0.0, help="left_hip_roll command feedforward (rad) scaled by sB (or sA for scheme A)")
    ap.add_argument("--ff-json", type=str, default="", help="JSON dict joint->feedforward rad, scaled by sB/sA")
    ap.add_argument("--ff-a-json", type=str, default="", help="JSON dict joint->feedforward rad scaled by sA (A-phase static load offset)")
    ap.add_argument("--ff-b-json", type=str, default="", help="JSON dict joint->feedforward rad scaled by sB (B-phase extra load offset)")
    ap.add_argument("--target-json", type=str, default="", help="JSON list of 14 target joint angles (JOINT_NAMES order) overriding scheme target")
    ap.add_argument("--support-ki-scale", type=float, default=1.0)
    ap.add_argument("--int-clamp", type=float, default=0.5)
    ap.add_argument("--int-leak", type=float, default=0.0)
    ap.add_argument("--reset-int-hold", type=int, default=0)
    ap.add_argument("--head-mode", choices=["home", "D"], default="home")
    ap.add_argument("--hold-a-default", type=float, default=1.0)
    ap.add_argument("--ankle-share", type=float, default=0.6); ap.add_argument("--hip-pitch-share", type=float, default=0.4)
    ap.add_argument("--path-knots", type=int, default=31)
    ap.add_argument("--path-style", choices=["direct", "waypoint"], default="direct")
    ap.add_argument("--lift-height", type=float, default=0.020)
    ap.add_argument("--air-height", type=float, default=0.020)
    args = ap.parse_args(); run(args)
