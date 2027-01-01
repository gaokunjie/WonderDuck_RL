#!/usr/bin/env python3
"""BAM actuator response identification for left_hip_roll (stage 2, L-M1a follow-up).

Read-only wrt formal source/config/models; all experiments run in-memory on the
same isolated WonderDuck stand stack used by L-M0/L-M1a:
1 env, seed 0, friction 1.0, ground contact profile, official BAM calibration
(wonderduck.json SHA dc24ebc6...), effective vin_range=(6.5,8.2), kp_fw=15,
delay 3-6 physics steps, physics 0.005 s / control 0.02 s (50 Hz), startup
events expand_bam_friction_fields/foot_friction/encoder_bias.

Experiments:
  * direct BAM position-target step responses on left_hip_roll (no outer loop)
    at several offsets, including rise/settling/steady-state error/latency and
    actuator torque readout;
  * steady-state sweep with fresh reset per offset;
  * slow linear ramp tracking (quasi-static lag);
  * delay comparison using in-memory actuator delay (0,0) vs official (3,6);
  * C4-like loaded target pose hold (direct BAM target from the kinematic target
    pose) to measure left_hip_roll intrinsic error/torque in the relevant stance;
  * derived BAM control-law parameters (P-gain, deadband, slew, delay, friction)
    and torque-vs-error prediction.
Outputs: runs/<timestamp>_bam_id/{results.json,timeseries_*.csv,stdout.log (via shell)}.
"""
from __future__ import annotations

import os, sys, json, math, time, csv, dataclasses, argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import mujoco
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # /home/kelly/WonderDuck_RL
SF_DIR = ROOT / "learning/labs/stage6_stance_left_feasibility"
sys.path.insert(0, str(SF_DIR))
import stance_feasibility as sf
from mjlab_microduck.wonderduck.robot.wonderduck_constants import WONDERDUCK_HOME_BASE_HEIGHT

CAL_JSON = ROOT / "wonderduck_rl/src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/actuators/wonderduck.json"
LEFT_HIP_ROLL = "left_hip_roll"


def jsonable(x, nd=6):
    if isinstance(x, dict):
        return {str(k): jsonable(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v, nd) for v in x]
    if isinstance(x, np.ndarray):
        return np.round(x.astype(float), nd).tolist()
    if isinstance(x, (np.floating, float)):
        return round(float(x), nd)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, torch.Tensor):
        return jsonable(x.detach().cpu().numpy(), nd)
    return x


def make_env(seed=0, delay=None, num_envs=1):
    cfg, meta = sf.build_smoke_cfg(num_envs, seed, friction=1.0)
    if delay is not None:
        robot_cfg = cfg.scene.entities["robot"]
        act_cfg, = robot_cfg.articulation.actuators
        act_cfg2 = dataclasses.replace(act_cfg, delay_min_lag=int(delay[0]), delay_max_lag=int(delay[1]))
        robot_cfg2 = dataclasses.replace(robot_cfg, articulation=dataclasses.replace(
            robot_cfg.articulation, actuators=(act_cfg2,)))
        cfg.scene.entities["robot"] = robot_cfg2
    env = sf.ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    return env, cfg, meta


def env_info(env, cfg):
    robot = env.scene["robot"]
    at = env.action_manager.get_term("joint_pos")
    action_names = list(at.target_names)
    entity_names = sf._entity_joint_order(env, robot)
    action_idx = {n: i for i, n in enumerate(action_names)}
    entity_idx = {n: i for i, n in enumerate(entity_names)}
    off = at.offset
    home_row = (off[0] if off.ndim == 2 else off).clone().to(env.device)
    act_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
    calib = json.loads(CAL_JSON.read_text())
    vin = None
    try:
        for a in robot.articulation.actuators:
            if hasattr(a, "vin_tensor"):
                vin = float(a.vin_tensor[0, 0].item())
    except Exception:
        pass
    return dict(robot=robot, at=at, action_names=action_names, entity_names=entity_names,
                action_idx=action_idx, entity_idx=entity_idx, home_row=home_row,
                act_cfg=act_cfg, calib=calib, vin=vin)


def home_state(env, robot):
    home_root = np.asarray([[0, 0, float(WONDERDUCK_HOME_BASE_HEIGHT), 1, 0, 0, 0]], dtype=np.float64)
    entity_names = sf._entity_joint_order(env, robot)
    cpu_model, cpu_data = sf._load_cpu_model()
    hq = sf._read_home_qpos(cpu_model)
    names = [mujoco.mj_id2name(cpu_model, mujoco.mjtObj.mjOBJ_JOINT, j)
             for j in range(cpu_model.njnt) if cpu_model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    home_jd = [{n: float(hq[7 + names.index(n)]) for n in entity_names}]
    return home_root, home_jd


def set_target_row(info, overrides=None):
    row = info["home_row"].clone()
    for name, q in (overrides or {}).items():
        row[info["action_idx"][name]] = float(q)
    return row


def extract(m, info):
    q = m["joint_pos"][0].detach().cpu().numpy()
    qv = m["joint_vel"][0].detach().cpu().numpy()
    af = m["actuator_force"][0].detach().cpu().numpy() if m.get("actuator_force") is not None else None
    jn = info["action_names"]; en = info["entity_names"]; ei = info["entity_idx"]
    ai = info["action_idx"]
    res = {}
    for name in ("left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "right_hip_roll"):
        res[name + "_q"] = float(q[ei[name]])
        res[name + "_dq"] = float(qv[ei[name]])
    # actuator force mapping: normalize names from measure
    act_names = m.get("actuator_names") or []
    aforce = m.get("actuator_force")
    if aforce is not None:
        af0 = aforce[0].detach().cpu().numpy()
        for idx, n in enumerate(act_names):
            if n == "left_hip_roll":
                res["left_hip_roll_motor_torque"] = float(af0[idx])
                break
    com = m["com"][0].detach().cpu().numpy()
    rpy = np.asarray(m["rpy_deg"][0], dtype=float)
    res.update(com_y_mm=float(com[1] * 1000), com_x_mm=float(com[0] * 1000),
               roll_deg=float(rpy[0]), pitch_deg=float(rpy[1]), yaw_deg=float(rpy[2]),
               left_fn=float(m["left_fn"][0]), right_fn=float(m["right_fn"][0]),
               left_cnt=float(m["left_count"][0]), right_cnt=float(m["right_count"][0]),
               other_cnt=float(m["other_count"][0]), self_found=float(m["self_collision_found"][0]),
               soft_min=float(m["soft_min_margin"][0]), phys_min=float(m["joint_min_margin"][0]),
               max_ratio=float(m["actuator_max_ratio"][0]),
               left_hip_roll_soft_margin=float(min(
                   q[ei["left_hip_roll"]] - float(info["robot"].data.soft_joint_pos_limits[0, ei["left_hip_roll"], 0].item()),
                   float(info["robot"].data.soft_joint_pos_limits[0, ei["left_hip_roll"], 1].item()) - q[ei["left_hip_roll"]])),
               )
    return res


def step_series(env, info, target_row, n_steps, geom_min_z, prev_com=None, record_target=True):
    """Run env for n_steps with a fixed absolute joint-target row; return rows."""
    rows = []
    cur = None if prev_com is None else prev_com
    raw = sf._action_for_target(env, info["robot"], target_row.unsqueeze(0))
    for k in range(1, n_steps + 1):
        env.step(raw)
        m = sf._measure(env, info["robot"], geom_min_z, prev_com=cur)
        cur = m["com"]
        r = extract(m, info)
        r["step"] = k
        r["t_s"] = round(k * float(env.step_dt), 4)
        r["target_lhr"] = float(target_row[info["action_idx"][LEFT_HIP_ROLL]].item()) if record_target else None
        r["err_lhr"] = r["target_lhr"] - r["left_hip_roll_q"]
        rows.append(r)
    last_m = m
    return rows, last_m, cur


def reset_to_home(env, info):
    robot = info["robot"]
    home_root, home_jd = home_state(env, robot)
    env.reset(seed=0)
    sf._write_states(env, robot, home_root, home_jd)
    return sf._measure(env, robot, sf.GeomMinZ(env, ["left_foot_collision", "right_foot_collision",
                                                     "left_foot_upper_collision", "right_foot_upper_collision"]), prev_com=None)


def c4_qpos():
    """CPU kinematic full qpos for the C4 target pose (left foot flat fixed)."""
    cpu_model, cpu_data = sf._load_cpu_model(); hq = sf._read_home_qpos(cpu_model)
    JN = [mujoco.mj_id2name(cpu_model, mujoco.mjtObj.mjOBJ_JOINT, j)
          for j in range(cpu_model.njnt) if cpu_model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    QA = np.array([cpu_model.jnt_qposadr[mujoco.mj_name2id(cpu_model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JN])
    lf = mujoco.mj_name2id(cpu_model, mujoco.mjtObj.mjOBJ_BODY, "left_foot")
    def q2R(q): return Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    def R2q(Rm):
        q = Rot.from_matrix(Rm).as_quat(); return [q[3], q[0], q[1], q[2]]
    cpu_data.qpos[:] = hq; mujoco.mj_forward(cpu_model, cpu_data)
    lfp = cpu_data.xpos[lf].copy(); Rlf = q2R(cpu_data.xquat[lf])
    qL = np.array([-0.107, 0.366, -0.212, 0.446, 0.643])
    qH = np.array([0.346, 0.115, 0.032, 0.222])
    qR = np.array([-0.030, 0.592, 0.487, -0.015, -0.390])
    qpos = hq.copy(); qpos[0:3] = 0; qpos[3:7] = [1, 0, 0, 0]
    qpos[QA[0:5]] = qL; qpos[QA[5:9]] = qH; qpos[QA[9:14]] = qR
    mujoco.mj_kinematics(cpu_model, cpu_data)
    prel = cpu_data.xpos[lf].copy(); Rrel = q2R(cpu_data.xquat[lf])
    Rb = Rlf @ Rrel.T; pb = lfp - Rb @ prel
    qpos[0:3] = pb; qpos[3:7] = R2q(Rb)
    root_pose = np.asarray([[pb[0], pb[1], pb[2], qpos[3], qpos[4], qpos[5], qpos[6]]])
    jd = {qLname: float(qL[i]) for i, qLname in enumerate(JN[0:5])}
    jd.update({JN[5 + i]: float(qH[i]) for i in range(4)})
    jd.update({JN[9 + i]: float(qR[i]) for i in range(5)})
    target_overrides = {}
    for i, n in enumerate(JN[0:5]): target_overrides[n] = float(qL[i])
    for i in range(4): target_overrides[JN[5 + i]] = float(qH[i])
    for i in range(5): target_overrides[JN[9 + i]] = float(qR[i])
    return root_pose, jd, target_overrides


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="")
    args = ap.parse_args()
    run_dir = Path(args.out_dir).resolve() if args.out_dir else HERE / "runs" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_bam_id"
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)

    results = {"meta": {"date": datetime.now().isoformat(timespec="seconds"),
                        "script": str(Path(__file__).resolve()), "out_dir": str(run_dir),
                        "seed": args.seed}}
    calib = json.loads(CAL_JSON.read_text())
    # derived parameters (will be refined with actual vin after env build)
    K_pdfw = 0.166 * float(calib["error_gain_ratio"]) * 15.0  # duty per rad
    kt_R = float(calib["kt"]) / float(calib["R"])
    results["bam_parameters"] = {
        "calibration_path": str(CAL_JSON),
        "calibration_sha256": sf._sha256(CAL_JSON),
        "json": calib,
        "derived": {
            "firmware_kp": 15.0, "error_gain": 0.166,
            "error_gain_ratio": calib["error_gain_ratio"],
            "duty_per_rad": K_pdfw,
            "kt_over_R_Nm_per_V": kt_R,
            "torque_per_rad_at_vin_7p7_Nm": K_pdfw * kt_R * 7.7,
            "deadband_rad": math.tau * 2 / 4096,
            "deadband_deg": math.degrees(math.tau * 2 / 4096),
            "max_velocity_slew_rad_per_s": calib["max_velocity"],
            "slew_per_physics_step_rad": calib["max_velocity"] * 0.005,
            "slew_per_control_step_rad": calib["max_velocity"] * 0.02,
            "control_period_s": 0.02, "physics_timestep_s": 0.005,
            "official_delay_physics_steps": [3, 6],
            "official_delay_ms": [15.0, 30.0],
            "friction_base_Nm": calib["friction_base"],
            "friction_viscous_Nm_per_rad_s": calib["friction_viscous"],
            "load_friction_motor": calib["load_friction_motor"],
            "load_friction_external": calib["load_friction_external"],
            "load_friction_motor_stribeck": calib["load_friction_motor_stribeck"],
            "load_friction_external_stribeck": calib["load_friction_external_stribeck"],
            "armature_kg_m2": calib["armature"],
            "firmware_d_gain_note": "SlewServoActuator sets firmware_d_gain=0 (pure P; dq ignored)",
            "deadband_note": "inside |target-q|<=deadband duty=0",
        },
    }

    env, cfg, meta_cfg = make_env(args.seed)
    info = env_info(env, cfg)
    robot = info["robot"]
    geom_min_z = sf.GeomMinZ(env, ["left_foot_collision", "right_foot_collision",
                                    "left_foot_upper_collision", "right_foot_upper_collision"])
    results["env"] = {"num_envs": 1, "seed": args.seed, "friction": 1.0,
                      "device": "cuda:0", "physics_dt_s": float(env.physics_dt),
                      "control_dt_s": float(env.step_dt), "action_names": info["action_names"],
                      "actuator_cfg": {"vin_range": list(getattr(info["act_cfg"], "vin_range", ()) or ()),
                                       "kp_fw": getattr(info["act_cfg"], "kp_fw", None),
                                       "delay_min_lag": getattr(info["act_cfg"], "delay_min_lag", None),
                                       "delay_max_lag": getattr(info["act_cfg"], "delay_max_lag", None),
                                       "delay_update_period": getattr(info["act_cfg"], "delay_update_period", None),
                                       "delay_per_env_phase": getattr(info["act_cfg"], "delay_per_env_phase", None),
                                       "vin_sampled_actual": info["vin"]}}
    if info["vin"] is not None:
        results["bam_parameters"]["derived"]["torque_per_rad_at_actual_vin_Nm"] = K_pdfw * kt_R * info["vin"]
        results["bam_parameters"]["derived"]["actual_vin_V"] = info["vin"]
    lhr_idx = info["action_idx"][LEFT_HIP_ROLL]
    home_q_lhr = float(info["home_row"][lhr_idx].item())
    results["home_left_hip_roll_rad"] = home_q_lhr

    # ---------- 1) steady-state sweep (fresh reset per offset, direct BAM target) ----------
    steady = []
    for offset in (-0.08, -0.05, -0.02, 0.02, 0.05, 0.08):
        env.reset(seed=args.seed); sf._write_states(env, robot, *home_state(env, robot))
        cur = sf._measure(env, robot, geom_min_z, prev_com=None)
        target_home = set_target_row(info)
        rows0, _, cur = step_series(env, info, target_home, 15, geom_min_z, prev_com=cur["com"])
        target = set_target_row(info, {LEFT_HIP_ROLL: home_q_lhr + offset})
        rows, last_m, cur = step_series(env, info, target, 75, geom_min_z, prev_com=cur)
        tail = rows[-25:]
        steady.append({
            "offset_rad": offset, "target_lhr": home_q_lhr + offset,
            "q_mean": float(np.mean([r["left_hip_roll_q"] for r in tail])),
            "err_mean": float(np.mean([r["err_lhr"] for r in tail])),
            "err_std": float(np.std([r["err_lhr"] for r in tail])),
            "dq_mean": float(np.mean([r["left_hip_roll_dq"] for r in tail])),
            "motor_torque_mean": float(np.mean([r.get("left_hip_roll_motor_torque", float("nan")) for r in tail])),
            "roll_deg": float(np.mean([r["roll_deg"] for r in tail])),
            "com_y_mm": float(np.mean([r["com_y_mm"] for r in tail])),
            "left_fn": float(np.mean([r["left_fn"] for r in tail])),
            "right_fn": float(np.mean([r["right_fn"] for r in tail])),
            "left_hip_roll_soft_margin": float(np.mean([r["left_hip_roll_soft_margin"] for r in tail])),
            "max_ratio": float(np.max([r["max_ratio"] for r in rows])),
            "max_abs_tilt_rpy_proxy": float(max(abs(r["roll_deg"]) + abs(r["pitch_deg"]) for r in rows)),
            "other_cnt_max": float(max(r["other_cnt"] for r in rows)),
        })
    results["steady_state_sweep"] = steady

    # ---------- 2) step responses (from HOME) ----------
    steps_data = {}
    for offset in (-0.08, -0.04, 0.04, 0.08):
        env.reset(seed=args.seed); sf._write_states(env, robot, *home_state(env, robot))
        cur = sf._measure(env, robot, geom_min_z, prev_com=None)
        rows0, _, cur = step_series(env, info, set_target_row(info), 15, geom_min_z, prev_com=cur["com"])
        q_before = rows0[-1]["left_hip_roll_q"]
        target = set_target_row(info, {LEFT_HIP_ROLL: home_q_lhr + offset})
        rows, _, cur = step_series(env, info, target, 100, geom_min_z, prev_com=cur)
        q_series = np.array([q_before] + [r["left_hip_roll_q"] for r in rows])
        t = np.arange(len(q_series)) * float(env.step_dt)
        target_val = home_q_lhr + offset
        final_q = float(np.mean(q_series[-10:]))
        delta = final_q - q_before
        # latency: first index where |q - q_before| > max(deadband/2, 2% of |delta|)
        thr = max(0.5 * math.tau * 2 / 4096, 0.02 * abs(delta))
        onset_idx = next((i for i in range(1, len(q_series)) if abs(q_series[i] - q_before) > thr), None)
        # 90% rise time relative to direction
        if abs(delta) > 1e-9:
            frac = (q_series - q_before) / delta
            idx90 = next((i for i in range(len(frac)) if frac[i] >= 0.9), None)
            idx10 = next((i for i in range(len(frac)) if frac[i] >= 0.1), None)
            overshoot = float(max(frac) - 1.0) if delta > 0 else float(1.0 - min(frac))
        else:
            idx90 = idx10 = None; overshoot = float("nan")
        rows_d = {"offset_rad": offset, "q_before": q_before, "q_final_mean": final_q,
                  "final_shift": delta, "target_shift": offset,
                  "steady_err_final": target_val - final_q,
                  "onset_step": onset_idx, "onset_latency_ms": None if onset_idx is None else round(onset_idx * 20.0, 2),
                  "idx10_step": idx10, "idx90_step": idx90,
                  "t10_ms": None if idx10 is None else round(idx10 * 20.0, 2),
                  "t90_ms": None if idx90 is None else round(idx90 * 20.0, 2),
                  "overshoot_frac": overshoot,
                  "max_ratio": float(max(r["max_ratio"] for r in rows)),
                  "max_roll_abs": float(max(abs(r["roll_deg"]) for r in rows)),
                  "tilt_ok": bool(max(abs(r["roll_deg"]) + abs(r["pitch_deg"]) for r in rows) < 45)}
        steps_data[str(offset)] = rows_d
        with open(run_dir / f"timeseries_step_{offset:+.2f}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    results["step_responses"] = steps_data

    # ---------- 3) slow linear ramp ----------
    env.reset(seed=args.seed); sf._write_states(env, robot, *home_state(env, robot))
    cur = sf._measure(env, robot, geom_min_z, prev_com=None)
    rows0, _, cur = step_series(env, info, set_target_row(info), 15, geom_min_z, prev_com=cur["com"])
    ramp_rows = []
    n_ramp = 100; amp = 0.06
    for k in range(1, n_ramp + 1):
        u = k / n_ramp
        tgt = set_target_row(info, {LEFT_HIP_ROLL: home_q_lhr + amp * u})
        raw = sf._action_for_target(env, robot, tgt.unsqueeze(0))
        env.step(raw)
        m = sf._measure(env, robot, geom_min_z, prev_com=cur); cur = m["com"]
        r = extract(m, info); r["step"] = k; r["t_s"] = round(k * float(env.step_dt), 4)
        r["target_lhr"] = home_q_lhr + amp * u; r["err_lhr"] = r["target_lhr"] - r["left_hip_roll_q"]
        ramp_rows.append(r)
    # hold after ramp
    tgt_hold = set_target_row(info, {LEFT_HIP_ROLL: home_q_lhr + amp})
    rows_h, _, cur = step_series(env, info, tgt_hold, 50, geom_min_z, prev_com=cur)
    tail_h = rows_h[-20:]
    results["ramp_response"] = {
        "amplitude_rad": amp, "ramp_duration_s": n_ramp * float(env.step_dt),
        "ramp_rate_rad_per_s": amp / (n_ramp * float(env.step_dt)),
        "error_at_end_of_ramp": ramp_rows[-1]["err_lhr"],
        "error_ramp_mean_abs": float(np.mean([abs(r["err_lhr"]) for r in ramp_rows])),
        "error_ramp_max_abs": float(np.max([abs(r["err_lhr"]) for r in ramp_rows])),
        "error_hold_mean": float(np.mean([r["err_lhr"] for r in tail_h])),
        "error_hold_std": float(np.std([r["err_lhr"] for r in tail_h])),
        "max_ratio": float(max(r["max_ratio"] for r in ramp_rows + rows_h)),
    }
    with open(run_dir / "timeseries_ramp.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ramp_rows[0].keys())); w.writeheader(); w.writerows(ramp_rows)

    # ---------- 4) delay comparison (0,0) vs official (3,6) step +0.06 ----------
    delay_data = {}
    for label, delay in (("official_3_6", None), ("zero_delay_0_0", (0, 0))):
        if delay is None:
            env_d = env; info_d = info; gm_d = geom_min_z; cfg_d = cfg
        else:
            env_d, cfg_d, meta_d = make_env(args.seed, delay=delay)
            info_d = env_info(env_d, cfg_d)
            gm_d = sf.GeomMinZ(env_d, ["left_foot_collision", "right_foot_collision",
                                       "left_foot_upper_collision", "right_foot_upper_collision"])
        robot_d = info_d["robot"]
        env_d.reset(seed=args.seed); sf._write_states(env_d, robot_d, *home_state(env_d, robot_d))
        cur = sf._measure(env_d, robot_d, gm_d, prev_com=None)
        rows0, _, cur = step_series(env_d, info_d, set_target_row(info_d), 15, gm_d, prev_com=cur["com"])
        q_before = rows0[-1]["left_hip_roll_q"]
        tgt = set_target_row(info_d, {LEFT_HIP_ROLL: home_q_lhr + 0.06})
        rows, _, cur = step_series(env_d, info_d, tgt, 75, gm_d, prev_com=cur)
        q_series = np.array([q_before] + [r["left_hip_roll_q"] for r in rows])
        delta = float(np.mean(q_series[-10:]) - q_before)
        thr = max(0.002, 0.02 * abs(delta))
        onset = next((i for i in range(1, len(q_series)) if abs(q_series[i] - q_before) > thr), None)
        frac = (q_series - q_before) / delta if abs(delta) > 1e-9 else np.zeros_like(q_series)
        idx90 = next((i for i in range(len(frac)) if frac[i] >= 0.9), None)
        delay_data[label] = {
            "actual_delay_cfg": [getattr(info_d["act_cfg"], "delay_min_lag", None),
                                  getattr(info_d["act_cfg"], "delay_max_lag", None)],
            "q_before": q_before, "q_final_mean": float(np.mean(q_series[-10:])),
            "onset_step": onset, "onset_latency_ms": None if onset is None else round(onset * 20.0, 2),
            "t90_ms": None if idx90 is None else round(idx90 * 20.0, 2),
            "steady_err_final": float(home_q_lhr + 0.06 - np.mean(q_series[-10:])),
            "used_env_rebuilt": delay is not None,
        }
        if label == "zero_delay_0_0":
            try:
                del env_d
            except Exception:
                pass
    results["delay_comparison"] = delay_data

    # ---------- 5) C4-like loaded hold with direct BAM target from target pose ----------
    try:
        root_pose, jd, overrides = c4_qpos()
        env.reset(seed=args.seed); sf._write_states(env, robot, root_pose, [jd])
        cur = sf._measure(env, robot, geom_min_z, prev_com=None)
        tgt = set_target_row(info, overrides)
        rows, last_m, cur = step_series(env, info, tgt, 60, geom_min_z, prev_com=cur["com"])
        tail = rows[-20:]
        results["c4_like_direct_hold"] = {
            "description": "initial state = kinematic C4 target pose; direct BAM joint-target hold (no outer loop), 1.2 s",
            "target_lhr": overrides["left_hip_roll"],
            "q_lhr_mean_tail": float(np.mean([r["left_hip_roll_q"] for r in tail])),
            "err_lhr_mean_tail": float(np.mean([r["err_lhr"] for r in tail])),
            "err_lhr_minmax_tail": [float(min(r["err_lhr"] for r in tail)), float(max(r["err_lhr"] for r in tail))],
            "motor_torque_lhr_mean_tail": float(np.mean([r.get("left_hip_roll_motor_torque", float("nan")) for r in tail])),
            "roll_deg_mean_tail": float(np.mean([r["roll_deg"] for r in tail])),
            "com_y_mm_mean_tail": float(np.mean([r["com_y_mm"] for r in tail])),
            "left_hip_roll_soft_margin_tail": float(np.mean([r["left_hip_roll_soft_margin"] for r in tail])),
            "max_ratio": float(max(r["max_ratio"] for r in rows)),
            "other_cnt_max": float(max(r["other_cnt"] for r in rows)),
            "max_abs_roll": float(max(abs(r["roll_deg"]) for r in rows)),
            "tail_other_joint_errors_mean": {
                n: float(np.mean([r.get(n + "_q", 0.0) - overrides.get(n, 0.0) for r in tail]))
                for n in ("left_hip_pitch", "left_knee", "left_ankle")
            },
        }
        with open(run_dir / "timeseries_c4_direct_hold.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    except Exception as e:
        results["c4_like_direct_hold"] = {"error": repr(e)}

    # ---------- derived prediction helper ----------
    results["prediction"] = {
        "law": "duty = clip(0.166*error_gain_ratio*15*(smooth_q_target - q), -1,1) if |err|>deadband; tau_motor = kt/R*(vin*duty - kt*dq); tau_motor/error ≈ (kt/R)*vin*(0.166*error_gain_ratio*15)",
        "note": "At static equilibrium actuator_force (motor torque) must balance external gravity/contact load; friction is applied as MuJoCo frictionloss constraint inside budget, not subtracted from returned motor torque; measured steady error should satisfy tau_motor ≈ gain_per_rad*err (+ deadband if |err|<=deadband -> zero duty).",
    }
    (run_dir / "results.json").write_text(json.dumps(jsonable(results), indent=2, ensure_ascii=False))
    print("wrote", run_dir / "results.json")
    print("steady errors:", [(r["offset_rad"], round(r["err_mean"], 4), round(r["motor_torque_mean"], 4)) for r in steady])
    print("step responses:", {k: {kk: v[kk] for kk in ("steady_err_final", "onset_latency_ms", "t90_ms", "overshoot_frac")} for k, v in steps_data.items()})
    print("ramp:", results["ramp_response"])
    print("delay:", results["delay_comparison"])
    print("c4 direct hold:", results.get("c4_like_direct_hold"))


if __name__ == "__main__":
    main()
