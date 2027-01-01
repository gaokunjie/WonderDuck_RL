#!/usr/bin/env python3
"""Gate 2 residual-action interface audit test (injection order, clipping, safety, logs)."""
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
import residual_controller as RC  # noqa: E402
import safety_audit as SA  # noqa: E402

OUT = WORK / "analysis/residual_interface_summary.json"
GATE1_TRACE = WORK.parent / "golden_rooster_stage2_rl" / "runs" / "original_seed0" / "trace.pkl"


def stack_trace_measure(trace_steps, step_indices, device):
    rows = [trace_steps[i]["m"] for i in step_indices]
    def ten(key):
        return torch.tensor(np.stack([np.asarray(r[key]) for r in rows]).astype(np.float32), dtype=torch.float32, device=device)
    return {
        "com": ten("com"),
        "com_vel_fd": ten("com_vel_fd"),
        "rpy_deg": np.stack([np.asarray(r["rpy_deg"], dtype=np.float64) for r in rows]),
        "ang_vel_b": ten("ang_vel_b"),
        "joint_pos": ten("joint_pos"),
        "joint_vel": ten("joint_vel"),
    }


def main():
    args = EU.make_args(seed=0)
    ref = RC.build_adj6_reference(args)
    run_dir = WORK / "runs/residual_interface_env"
    env, robot, geom, meta = EU.build_env(2, 0, args, run_dir)
    ent = EU.sf._entity_joint_order(env, robot)
    hr, hj = EU.make_home_state(ref, ent, 2)
    env.reset(seed=0)
    EU.sf._write_states(env, robot, hr, hj)
    ctrl0 = RC.ResidualAdj6BatchController(env, args, ref=ref)  # zero residual
    ctrl1 = RC.ResidualAdj6BatchController(env, args, ref=ref)  # nonzero residual pattern
    trace = pickle.load(open(GATE1_TRACE, "rb"))["steps"]
    device = env.device
    n = 2
    keys_forbidden = (
        "phase_id", "phase_name", "prev_phase_id", "sA", "sB",
        "anchor_valid", "anchor_x", "anchor_y", "anchor_roll", "anchor_pitch",
        "anchor_refb0_rpy", "anchor_refb0_com",
        "ar_valid", "ar_x", "ar_pitch", "ar_ref_x1", "ar_ref_pitch1",
        "int_pre", "int_err", "comp_preclip", "comp_clipped", "obs_off", "load_est",
        "sag_app", "lat_app", "sag_prev", "lat_prev", "q_des_base", "q_base_pre",
    )
    zero = torch.zeros((n, 14), dtype=torch.float32, device=device)
    max_forbidden = {k: 0.0 for k in keys_forbidden}
    mismatches = {k: 0 for k in keys_forbidden}
    alg_errors = {
        "residual_clip_max_abs": 0.0,
        "delta_q_max_abs": 0.0,
        "q_after_residual_max_abs": 0.0,
        "q_after_safety_clip_max_abs": 0.0,
        "q_des_final_rate_limit_max_abs": 0.0,
        "rate_limited_flag_mismatch": 0,
        "raw_action_inverse_max_abs": 0.0,
        "target_box_violation_max": 0.0,
        "physical_box_violation_max": 0.0,
        "rate_limit_delta_violation_max": 0.0,
        "rate_limited_steps_any": 0,
        "clipped_entries_count": 0,
        "residual_effect_max_abs": 0.0,
        "residual_zero_none_max_abs": 0.0,
    }
    box_lo = ctrl1.soft_lo_bound
    box_hi = ctrl1.soft_hi_bound
    phys_lo = ctrl1.phys_lo
    phys_hi = ctrl1.phys_hi
    for step in range(780):
        m = stack_trace_measure(trace, [step, (step + 37) % 780], device)
        # deterministic residual schedule: mostly zero; some fractional, some beyond +-1
        u_raw = torch.zeros((n, 14), dtype=torch.float32, device=device)
        if step in (50, 51, 100, 141, 200, 291, 400, 581, 730):
            g = torch.Generator(device="cpu").manual_seed(step)
            r = torch.randn((n, 14), generator=g)
            if step in (100, 291):
                r = r * 2.5  # force clipping >1
            if step == 400:
                # push toward soft boundaries to exercise target clip
                r = r * 10.0
            u_raw = r.to(device)
        out0 = ctrl0.compute_step(m, zero)
        out1 = ctrl1.compute_step(m, u_raw)
        # forbidden base state must be identical between residual=0 and residual!=0
        for k in keys_forbidden:
            a, b = out0[k], out1[k]
            if k == "phase_name":
                if a != b:
                    mismatches[k] += 1
                continue
            if torch.is_tensor(a):
                aa = a.detach().cpu().numpy().astype(np.float64)
                bb = b.detach().cpu().numpy().astype(np.float64)
            elif isinstance(a, bool):
                if bool(a) != bool(b):
                    mismatches[k] += 1
                continue
            elif isinstance(a, np.ndarray):
                aa, bb = a.astype(np.float64), b.astype(np.float64)
            elif isinstance(a, (int, float)):
                if float(a) != float(b):
                    mismatches[k] += 1
                continue
            else:
                continue
            d = float(np.max(np.abs(aa - bb))) if aa.size else 0.0
            max_forbidden[k] = max(max_forbidden[k], d)
            if d > 0.0:
                mismatches[k] += 1
        # algebraic interface checks
        r_raw = out1["residual_raw_action"]
        r_clip = out1["residual_clipped_action"]
        r_dq = out1["residual_delta_q"]
        qbp = out1["q_base_pre"]
        qar = out1["q_after_residual"]
        qsc = out1["q_after_safety_clip"]
        qdf = out1["q_des_final"]
        prev = out1["applied_prev_before"]
        alg_errors["residual_clip_max_abs"] = max(
            alg_errors["residual_clip_max_abs"], float((r_clip - torch.clamp(r_raw, -1, 1)).abs().max())
        )
        alg_errors["delta_q_max_abs"] = max(
            alg_errors["delta_q_max_abs"], float((r_dq - 0.01 * r_clip).abs().max())
        )
        alg_errors["q_after_residual_max_abs"] = max(
            alg_errors["q_after_residual_max_abs"], float((qar - (qbp + r_dq)).abs().max())
        )
        clipped_ref = SA.target_clip(qar, ctrl1.soft_lo, ctrl1.soft_hi, ctrl1.phys_lo, ctrl1.phys_hi)
        alg_errors["q_after_safety_clip_max_abs"] = max(
            alg_errors["q_after_safety_clip_max_abs"], float((qsc - clipped_ref).abs().max())
        )
        applied_ref, trig_ref = SA.rate_limit_target(qsc, prev)
        alg_errors["q_des_final_rate_limit_max_abs"] = max(
            alg_errors["q_des_final_rate_limit_max_abs"], float((qdf - applied_ref).abs().max())
        )
        if not torch.equal(trig_ref, out1["rate_limiter_triggered"]):
            alg_errors["rate_limited_flag_mismatch"] += 1
        # raw action inverse / bias mapping
        bias = out1["encoder_bias"]
        offset = out1["offset"]
        scale = out1["scale"]
        inverse_ref = (qdf - offset + bias) / scale
        alg_errors["raw_action_inverse_max_abs"] = max(
            alg_errors["raw_action_inverse_max_abs"], float((out1["raw_action"] - inverse_ref).abs().max())
        )
        # box/physical/rate invariants
        alg_errors["target_box_violation_max"] = max(
            alg_errors["target_box_violation_max"],
            float(torch.clamp(box_lo - qsc, min=0).max()),
            float(torch.clamp(qsc - box_hi, min=0).max()),
        )
        alg_errors["physical_box_violation_max"] = max(
            alg_errors["physical_box_violation_max"],
            float(torch.clamp(phys_lo - qsc, min=0).max()),
            float(torch.clamp(qsc - phys_hi, min=0).max()),
        )
        alg_errors["rate_limit_delta_violation_max"] = max(
            alg_errors["rate_limit_delta_violation_max"], float((qdf - prev).abs().max())
        )
        if bool(out1["rate_limiter_triggered"].any()):
            alg_errors["rate_limited_steps_any"] += 1
        alg_errors["clipped_entries_count"] += int((r_raw.abs() > 1.0).sum().item())
        alg_errors["residual_effect_max_abs"] = max(
            alg_errors["residual_effect_max_abs"], float((qar - out0["q_base_pre"]).abs().max())
        )
    # zero-vs-None sanity on fresh controllers for 20 steps
    cA = RC.ResidualAdj6BatchController(env, args, ref=ref)
    cB = RC.ResidualAdj6BatchController(env, args, ref=ref)
    for step in range(20):
        m = stack_trace_measure(trace, [step, step], device)
        oa = cA.compute_step(m, None)
        ob = cB.compute_step(m, torch.zeros((n, 14), dtype=torch.float32, device=device))
        for k in ("raw_action", "target_final", "applied", "q_base_pre", "q_after_residual", "q_after_safety_clip", "q_des_final"):
            alg_errors["residual_zero_none_max_abs"] = max(
                alg_errors["residual_zero_none_max_abs"], float((oa[k] - ob[k]).abs().max())
            )

    checks = {
        "forbidden_base_states_identical_under_residual": bool(all(v == 0 for v in mismatches.values())),
        "residual_clip_matches": alg_errors["residual_clip_max_abs"] == 0.0,
        "delta_q_matches_0p01_times_clipped": alg_errors["delta_q_max_abs"] <= 1e-7,
        "q_after_residual_matches": alg_errors["q_after_residual_max_abs"] <= 1e-7,
        "q_after_safety_clip_matches_frozen_clip": alg_errors["q_after_safety_clip_max_abs"] <= 1e-6,
        "q_des_final_matches_rate_limiter": alg_errors["q_des_final_rate_limit_max_abs"] <= 1e-7,
        "rate_limiter_flag_matches": alg_errors["rate_limited_flag_mismatch"] == 0,
        "raw_action_inverse_mapping_matches": alg_errors["raw_action_inverse_max_abs"] <= 1e-6,
        "residual_never_escapes_target_box": alg_errors["target_box_violation_max"] <= 1e-7,
        "residual_never_escapes_physical_box": alg_errors["physical_box_violation_max"] <= 1e-7,
        "rate_limit_step_never_exceeds_0p04": alg_errors["rate_limit_delta_violation_max"] <= 0.04 + 1e-6,
        "clipping_was_exercised": alg_errors["clipped_entries_count"] > 0,
        "rate_limiter_was_exercised_by_residual": alg_errors["rate_limited_steps_any"] > 0,
        "residual_effect_nonzero": alg_errors["residual_effect_max_abs"] > 0.0,
        "zero_vs_none_identical": alg_errors["residual_zero_none_max_abs"] == 0.0,
        "forbidden_state_names": list(keys_forbidden),
    }
    passed = all(v for k, v in checks.items() if isinstance(v, bool))
    out = {
        "gate2_residual_interface_test": {
            "pass": bool(passed),
            "checks": checks,
            "forbidden_state_max_abs": max_forbidden,
            "forbidden_state_mismatches": mismatches,
            "algebraic_errors": alg_errors,
            "logged_interface_fields": [
                "residual_raw_action",
                "residual_clipped_action",
                "residual_delta_q",
                "q_base_pre",
                "q_after_residual",
                "q_after_safety_clip",
                "q_des_final",
                "rate_limiter_triggered",
            ],
            "note": "Synthetic measurement sequence replayed without stepping physics; residual injected after frozen base feedback/comp/FF before frozen 0.02 soft clip and 0.04/step rate limiter.",
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"RESIDUAL_INTERFACE_PASS={passed} out={OUT}")
    if not passed:
        print("FAILED:", [k for k, v in checks.items() if isinstance(v, bool) and not v])
        print("alg", alg_errors)
        print("mism", mismatches)
        sys.exit(1)


if __name__ == "__main__":
    main()
