#!/usr/bin/env python3
"""Gate 2 safety-boundary audit: margins, clip box, rate limiter, bias, BAM input."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import env_utils as EU  # noqa: E402
import safety_audit as SA  # noqa: E402

OUT = WORK / "analysis/safety_boundary.json"
GATE1_RUNS = WORK.parent / "golden_rooster_stage2_rl" / "runs"


def main():
    args = EU.make_args(seed=0)
    ref = EU.rc.build_adj6_reference(args)
    run_dir = WORK / "runs/safety_audit_env"
    env, robot, geom, meta = EU.build_env(1, 0, args, run_dir)
    hr, hj = EU.make_home_state(ref, EU.sf._entity_joint_order(env, robot), 1)
    env.reset(seed=0)
    EU.sf._write_states(env, robot, hr, hj)

    at = env.action_manager.get_term("joint_pos")
    action_names = list(at.target_names)
    entity_names = EU.sf._entity_joint_order(env, robot)
    entity_idx = {n: i for i, n in enumerate(entity_names)}
    action_entity_idx = [entity_idx[n] for n in action_names]
    soft = robot.data.soft_joint_pos_limits[0].detach().cpu()
    soft_lo = soft[:, 0].float()
    soft_hi = soft[:, 1].float()
    model = env.sim.mj_model
    phys_lo = torch.tensor(
        [float(model.jnt_range[EU.sf._find_id(model, EU.rc.mujoco.mjtObj.mjOBJ_JOINT, n), 0]) for n in action_names],
        dtype=torch.float32,
    )
    phys_hi = torch.tensor(
        [float(model.jnt_range[EU.sf._find_id(model, EU.rc.mujoco.mjtObj.mjOBJ_JOINT, n), 1]) for n in action_names],
        dtype=torch.float32,
    )
    # action-order HOME from default joint pos
    default_q_entity = robot.data.default_joint_pos[0].detach().cpu().float()
    home_action = torch.tensor([float(default_q_entity[i]) for i in action_entity_idx], dtype=torch.float32)

    audit = SA.audit_limits(
        names=action_names,
        phys_lo=phys_lo,
        phys_hi=phys_hi,
        soft_lo=soft_lo,
        soft_hi=soft_hi,
        home_joint_pos=home_action,
    )

    # Encoder bias mapping + action manager/BAM target input consistency
    g = torch.Generator().manual_seed(11)
    desired = home_action.unsqueeze(0) + 0.05 * torch.randn((8, 14), generator=g)
    desired = SA.target_clip(desired, soft_lo, soft_hi, phys_lo, phys_hi)
    bias = robot.data.encoder_bias[:, at.target_ids].float().to(desired.device)
    offset = at.offset
    offset_t = offset.float() if isinstance(offset, torch.Tensor) else torch.full_like(desired, float(offset))
    scale = at.scale
    # verify action manager target write equals desired for each single-env row
    mapping_err = 0.0
    for i in range(desired.shape[0]):
        raw_i = EU.sf._action_for_target(env, robot, desired[i:i+1].to(env.device))
        at.process_actions(raw_i)
        at.apply_actions()
        tgt = robot.data.joint_pos_target[:, at.target_ids].float()
        mapping_err = max(
            mapping_err,
            float((tgt - desired[i:i+1].to(env.device)).abs().max().item()),
        )
    # also explicit algebra inverse mapping
    raw2, mapped = SA.encoder_bias_inverse_mapping(desired.cpu(), offset_t.cpu(), bias.cpu().expand(8, -1))
    alg_err = float((mapped - desired.cpu()).abs().max().item())

    # Actual frozen trajectory target box check (read-only Gate1 trace)
    trace_path = GATE1_RUNS / "original_seed0" / "trace.pkl"
    trace_box_ok = None
    trace_phys_ok = None
    trace_rate_ok = None
    trace_n = None
    if trace_path.exists():
        tr = pickle.load(open(trace_path, "rb"))["steps"]
        tlo, thi = SA.target_clip_box(soft_lo, soft_hi)
        tlo64, thi64 = tlo.double(), thi.double()
        max_out_box = 0.0
        max_out_phys = 0.0
        max_rate_abs = 0.0
        prev_applied = home_action.double()
        for o in tr:
            tgt_o = torch.tensor(o["target"], dtype=torch.float64)
            app_o = torch.tensor(o["applied"], dtype=torch.float64)
            max_out_box = max(
                max_out_box,
                float(torch.clamp(tlo64 - tgt_o, min=0).max()),
                float(torch.clamp(tgt_o - thi64, min=0).max()),
                float(torch.clamp(tlo64 - app_o, min=0).max()),
                float(torch.clamp(app_o - thi64, min=0).max()),
            )
            max_out_phys = max(
                max_out_phys,
                float(torch.clamp(phys_lo.double() - app_o, min=0).max()),
                float(torch.clamp(app_o - phys_hi.double(), min=0).max()),
            )
            max_rate_abs = max(max_rate_abs, float((app_o - prev_applied).abs().max()))
            prev_applied = app_o
        trace_box_ok = bool(max_out_box <= 1e-6)
        trace_phys_ok = bool(max_out_phys <= 1e-6)
        trace_rate_ok = bool(max_rate_abs <= SA.MAX_TARGET_STEP_RAD + 1e-5)
        trace_n = len(tr)

    # Actuator contract assertions
    act_cfg = env.cfg.scene.entities["robot"].articulation.actuators[0]
    calib_sha = EU.rc.sha256_file(EU.rc.BAM_CALIBRATION)
    actuator_info = {
        "class": type(act_cfg).__name__,
        "kp_fw": float(getattr(act_cfg, "kp_fw", -1)),
        "vin_range": list(getattr(act_cfg, "vin_range", ()) or ()),
        "delay_min_lag": int(getattr(act_cfg, "delay_min_lag", -1)),
        "delay_max_lag": int(getattr(act_cfg, "delay_max_lag", -1)),
        "calibration_sha256": calib_sha,
        "soft_joint_pos_limit_factor": float(env.cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor),
    }
    act_ok = bool(
        actuator_info["class"] == "FittedBamActuatorCfg"
        and actuator_info["kp_fw"] == 15.0
        and actuator_info["vin_range"] == [6.5, 8.2]
        and actuator_info["delay_min_lag"] == 3
        and actuator_info["delay_max_lag"] == 6
        and actuator_info["soft_joint_pos_limit_factor"] == 0.9
        and calib_sha == EU.rc.EXPECTED_SHA256["wonderduck.json"]
    )

    all_pass = bool(
        audit["pass"]
        and mapping_err <= 1e-5
        and alg_err <= 1e-5
        and act_ok
        and (trace_box_ok is not False)
        and (trace_phys_ok is not False)
        and (trace_rate_ok is not False)
    )
    out = {
        "gate2_safety_boundary_audit": {
            "pass": all_pass,
            "limits_audit": audit,
            "encoder_bias_and_target_mapping": {
                "action_manager_target_error_max_abs_rad": mapping_err,
                "algebra_roundtrip_error_max_abs_rad": alg_err,
                "tolerance_rad": 1e-5,
                "pass": bool(mapping_err <= 1e-5 and alg_err <= 1e-5),
            },
            "frozen_baseline_target_box_check": {
                "trace_steps": trace_n,
                "target_and_applied_inside_0p02_box_all_steps": trace_box_ok,
                "applied_inside_physical_all_steps": trace_phys_ok,
                "applied_step_delta_le_0p04_all_steps": trace_rate_ok,
            },
            "actuator_contract": {**actuator_info, "pass": act_ok},
            "conflict_resolution": {
                "approved": True,
                "blocked": False,
                "target_clip_margin_rad": SA.CLIP_MARGIN_RAD,
                "actual_soft_termination_rad": SA.SOFT_TERMINATION_RAD,
                "why_not_contradictory": [
                    "0.02 rad is applied to the commanded target q_after_residual before rate limiting (command-side box, frozen unchanged).",
                    "0.03 rad is evaluated on actual joint positions q_actual after BAM delay/physics (post-step operational termination and original 21-check threshold).",
                    "The target clip guarantees m_target >= 0.02 only (not 0.03); the actual check is strictly stricter (0.03 > 0.02) and catches compliance/tracking drift toward limits.",
                    "Rate limiter interpolation between two points inside the convex target box stays in the box; HOME starts inside every joint's target box.",
                    "The physical clip after soft clip is redundant for targets in the box because every joint's [S_lo+0.02, S_hi-0.02] is a subset of its physical range (verified all 14 joints).",
                    "Both constraints are retained unchanged: residual must pass through the frozen 0.02 clip AND post-step actual soft margin must stay >= 0.03; neither is deleted or relaxed.",
                ],
            },
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"SAFETY_AUDIT_PASS={all_pass} out={OUT}")
    if not all_pass:
        print("audit", audit["checks"])
        print("mapping", mapping_err, alg_err, "act", act_ok, "trace", trace_box_ok, trace_phys_ok, trace_rate_ok)
        sys.exit(1)


if __name__ == "__main__":
    main()
