#!/usr/bin/env python3
"""Gate 2 zero-residual regression: residual=0 must preserve Gate 1 equivalence.

Compares Gate 2 ResidualAdj6BatchController(zeros) with the unmodified Gate 1
original frozen traces for seeds 0/1/2, full 780 steps, raw_action,
target_final/q_after_safety_clip, applied/q_des_final, all internals, physics/
contact, and original 21 checks. Threshold remains <=1e-5 rad (actual expected 0).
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

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import env_utils as EU  # noqa: E402
import evaluator as EV  # noqa: E402
import residual_controller as RC  # noqa: E402

GATE1_WORK = WORK.parent / "golden_rooster_stage2_rl"
TOL = 1e-5
OUT = WORK / "analysis/zero_residual_regression_summary.json"


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _max_abs(a, b):
    a = _np(a).astype(np.float64).reshape(-1)
    b = _np(b).astype(np.float64).reshape(-1)
    if a.shape != b.shape:
        raise RuntimeError(f"shape mismatch {a.shape} vs {b.shape}")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def _rms(a, b):
    a = _np(a).astype(np.float64).reshape(-1)
    b = _np(b).astype(np.float64).reshape(-1)
    return float(np.sqrt(np.mean((a - b) ** 2))) if a.size else 0.0


def left_hull(ref):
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


def build_gate2_row(step, out, nxt, ctrl, lh, init_left, init_right, init_x, init_y):
    com = nxt["com"][0].detach().cpu().numpy().astype(float)
    rpy = np.asarray(nxt["rpy_deg"][0], dtype=float)
    lfn = float(nxt["left_fn"][0].item())
    rfn = float(nxt["right_fn"][0].item())
    lcnt = float(nxt["left_count"][0].item())
    rcnt = float(nxt["right_count"][0].item())
    ls = nxt["left_site_pos"][0].detach().cpu().numpy()
    rs = nxt["right_site_pos"][0].detach().cpu().numpy()
    lslip = float(np.linalg.norm(ls[:2] - init_left[:2]) * 1000.0)
    rslip = float(np.linalg.norm(rs[:2] - init_right[:2]) * 1000.0)
    margin_mm = float(np.min(-(lh.equations[:, :2] @ com[:2] + lh.equations[:, 2])) * 1000.0)
    tilt = float(np.degrees(np.arccos(np.clip(math.cos(math.radians(rpy[0])) * math.cos(math.radians(rpy[1])), -1, 1))))
    qact = nxt["joint_pos"][0][ctrl.entity_idx_t].detach().cpu().numpy()
    lhr_i = ctrl.action_names.index("left_hip_roll")
    lhr_soft = float(min(qact[lhr_i] - ctrl.soft_lo[lhr_i].item(), ctrl.soft_hi[lhr_i].item() - qact[lhr_i]))
    finite = bool(np.isfinite(com).all() and np.isfinite(rpy).all())
    return {
        "step": step,
        "phase": out["phase_name"][0],
        "com_x_mm": com[0] * 1000.0,
        "com_y_mm": com[1] * 1000.0,
        "roll_deg": float(rpy[0]),
        "pitch_deg": float(rpy[1]),
        "tilt_deg": tilt,
        "left_fn_n": lfn,
        "right_fn_n": rfn,
        "left_contact_count": lcnt,
        "right_contact_count": rcnt,
        "com_margin_left_mm": margin_mm,
        "right_min_z_mm": float(nxt["right_min_z"][0].item()) * 1000.0,
        "left_min_z_mm": float(nxt["left_min_z"][0].item()) * 1000.0,
        "soft_min_rad": float(nxt["soft_min_margin"][0].item()),
        "left_hip_roll_soft_rad": lhr_soft,
        "phys_min_rad": float(nxt["joint_min_margin"][0].item()),
        "max_torque_ratio": float(nxt["actuator_max_ratio"][0].item()),
        "sat99_count": float(nxt["actuator_sat99"][0].item()),
        "other_contact_count": float(nxt["other_count"][0].item()),
        "self_collision_found": float(nxt["self_collision_found"][0].item()),
        "lslip_mm": lslip,
        "rslip_mm": rslip,
        "finite": finite,
        "init_com_x_mm": init_x,
        "init_com_y_mm": init_y,
    }


def run_seed(seed: int):
    args = EU.make_args(seed=seed)
    ref = RC.build_adj6_reference(args)
    run_dir = WORK / "runs" / f"gate2_zero_regression_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env, robot, geom, meta = EU.build_env(1, seed, args, run_dir)
    ent = EU.sf._entity_joint_order(env, robot)
    hr, hj = EU.make_home_state(ref, ent, 1)
    env.reset(seed=seed)
    EU.sf._write_states(env, robot, hr, hj)
    cur = EU.sf._measure(env, robot, geom, prev_com=None)
    ctrl = RC.ResidualAdj6BatchController(env, args, ref=ref)
    init_left = cur["left_site_pos"][0].detach().cpu().numpy().copy()
    init_right = cur["right_site_pos"][0].detach().cpu().numpy().copy()
    init_x = float(cur["com"][0, 0].item()) * 1000.0
    init_y = float(cur["com"][0, 1].item()) * 1000.0
    lh = left_hull(ref)[1]
    trace_path = GATE1_WORK / "runs" / f"original_seed{seed}" / "trace.pkl"
    trace = pickle.load(open(trace_path, "rb"))["steps"]
    orig_summary = json.loads((GATE1_WORK / "runs" / f"original_seed{seed}" / "summary.json").read_text())
    z = torch.zeros((1, 14), dtype=torch.float32, device=env.device)
    keys = [
        "raw", "target_final", "applied", "q_des_base", "int_pre", "int_err",
        "comp_preclip", "comp_clipped", "obs_off", "load_est", "sag_app", "lat_app",
        "sag_prev", "lat_prev", "anchor", "ar_anchor", "left_fn", "right_fn",
        "com", "rpy", "joint_pos", "joint_vel", "root_pos", "root_quat",
        "soft_min", "phys_min", "ratio", "left_site", "right_site",
    ]
    max_abs = {k: 0.0 for k in keys}
    max_step = {k: 1 for k in keys}
    sq_sum = {k: 0.0 for k in ("raw", "target_final", "applied", "q_des_base", "int_err", "comp_preclip")}
    rows = []
    for i in range(780):
        out = ctrl.compute_step(cur, z)
        env.step(out["raw_action"])
        nxt = EU.sf._measure(env, robot, geom, prev_com=cur["com"])
        rows.append(build_gate2_row(i + 1, out, nxt, ctrl, lh, init_left, init_right, init_x, init_y))
        o = trace[i]
        pairs = {
            "raw": (out["raw_action"][0], o["raw"]),
            "target_final": (out["q_after_safety_clip"][0], o["target"]),
            "applied": (out["q_des_final"][0], o["applied"]),
            "q_des_base": (out["q_des_base"][0], o["q_des_base"]),
            "int_pre": (out["int_pre"][0], o["int_pre"]),
            "int_err": (out["int_err"][0], o["int_err"]),
            "comp_preclip": (out["comp_preclip"][0], o["comp_preclip"]),
            "comp_clipped": (out["comp_clipped"][0], o["comp"]),
            "obs_off": (out["obs_off"][0], o["obs_off"]),
            "load_est": (out["load_est"][0], o["load_est"]),
            "sag_app": ([float(out["sag_app"][0])], [float(o["sag_app"])]),
            "lat_app": ([float(out["lat_app"][0])], [float(o["lat_app"])]),
            "sag_prev": ([float(out["sag_prev"][0])], [float(o["sag_prev"])]),
            "lat_prev": ([float(out["lat_prev"][0])], [float(o["lat_prev"])]),
        }
        for k, (a, b) in pairs.items():
            d = _max_abs(a, b)
            if d > max_abs[k]:
                max_abs[k] = d
                max_step[k] = i + 1
            if k in sq_sum:
                sq_sum[k] += float(np.sum((_np(a).astype(float) - _np(b).astype(float)) ** 2))
        # anchors
        oa, oar = o["anchor"], o["ar_anchor"]
        if oa is None and not bool(out["anchor_valid"][0]):
            da = 0.0
        elif oa is None or not bool(out["anchor_valid"][0]):
            da = float("inf")
        else:
            bv = np.concatenate([
                np.array([float(out["anchor_x"][0]), float(out["anchor_y"][0]), float(out["anchor_roll"][0]), float(out["anchor_pitch"][0])]),
                out["anchor_refb0_rpy"][0].detach().cpu().numpy().astype(float).reshape(-1),
                out["anchor_refb0_com"][0].detach().cpu().numpy().astype(float).reshape(-1),
            ])
            ov = np.concatenate([
                np.array([oa["x"], oa["y"], oa["roll"], oa["pitch"]], dtype=float),
                np.asarray(oa["refB0_rpy"], dtype=float).reshape(-1),
                np.asarray(oa["refB0_com"], dtype=float).reshape(-1),
            ])
            da = float(np.max(np.abs(bv - ov)))
        if da > max_abs["anchor"]:
            max_abs["anchor"], max_step["anchor"] = da, i + 1
        if oar is None and not bool(out["ar_valid"][0]):
            dar = 0.0
        elif oar is None or not bool(out["ar_valid"][0]):
            dar = float("inf")
        else:
            bv = np.array([float(out["ar_x"][0]), float(out["ar_pitch"][0]), float(out["ar_ref_x1"][0]), float(out["ar_ref_pitch1"][0])])
            ov = np.array([oar["x"], oar["pitch"], oar["ref_x1"], oar["ref_pitch1"]], dtype=float)
            dar = float(np.max(np.abs(bv - ov)))
        if dar > max_abs["ar_anchor"]:
            max_abs["ar_anchor"], max_step["ar_anchor"] = dar, i + 1
        om = o["m"]
        phys_pairs = {
            "left_fn": (nxt["left_fn"][0], om["left_fn"]),
            "right_fn": (nxt["right_fn"][0], om["right_fn"]),
            "com": (nxt["com"][0], om["com"]),
            "rpy": (nxt["rpy_deg"][0] if torch.is_tensor(nxt["rpy_deg"]) else np.asarray(nxt["rpy_deg"])[0], om["rpy_deg"]),
            "joint_pos": (nxt["joint_pos"][0], om["joint_pos"]),
            "joint_vel": (nxt["joint_vel"][0], om["joint_vel"]),
            "root_pos": (nxt["root_pos"][0], om["root_pos"]),
            "root_quat": (nxt["root_quat"][0], om["root_quat"]),
            "soft_min": (nxt["soft_min_margin"][0], om["soft_min_margin"]),
            "phys_min": (nxt["joint_min_margin"][0], om["joint_min_margin"]),
            "ratio": (nxt["actuator_max_ratio"][0], om["actuator_max_ratio"]),
            "left_site": (nxt["left_site_pos"][0], om["left_site_pos"]),
            "right_site": (nxt["right_site_pos"][0], om["right_site_pos"]),
        }
        for k, (a, b) in phys_pairs.items():
            d = _max_abs(a, b)
            if d > max_abs[k]:
                max_abs[k], max_step[k] = d, i + 1
        # phase/step state equality
        if out["phase_name"][0] != o["phase"] or int(out["step_idx_before"][0]) != int(o["step_idx_before"]):
            max_abs["phase_step"] = max(max_abs.get("phase_step", 0.0), 1.0)
            max_step["phase_step"] = i + 1
        cur = nxt
    rms = {k: float(np.sqrt(s / (780.0 * 14.0))) for k, s in sq_sum.items()}
    ev = EV.evaluate_rows(rows, weight_n=7.6551, initial_com_xy_mm=(init_x, init_y))
    checks_match = bool(ev["official_21"] == orig_summary["checks"])
    res = {
        "seed": seed,
        "n_steps": 780,
        "max_abs": max_abs,
        "max_abs_step": max_step,
        "rms": rms,
        "target_tolerance_rad": TOL,
        "target_generation_pass": bool(max_abs["raw"] <= TOL and max_abs["target_final"] <= TOL and max_abs["applied"] <= TOL),
        "all_21_checks_orig_pass": bool(all(orig_summary["checks"].values())),
        "all_21_checks_gate2_pass": bool(ev["pass_21"]),
        "checks_exact_match": checks_match,
        "checks_gate2": ev["official_21"],
        "lm1b_metrics": ev["right_load_bw"],
    }
    del env
    torch.cuda.empty_cache()
    return res


def _gate_pass(results):
    return all(
        r["target_generation_pass"]
        and r["all_21_checks_orig_pass"]
        and r["all_21_checks_gate2_pass"]
        and r["checks_exact_match"]
        and all(v <= TOL for k, v in r["max_abs"].items() if k != "phase_step")
        and r.get("max_abs", {}).get("phase_step", 0.0) == 0.0
        for r in results
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ns = ap.parse_args()
    RC.verify_frozen_files()
    if not ns.worker:
        results = []
        for seed in ns.seeds:
            cmd = [sys.executable, str(HERE / "test_zero_residual_regression.py"), "--worker", "--seeds", str(seed)]
            subprocess.run(cmd, check=True)
            j = json.loads((WORK / "runs" / f"gate2_worker_seed{seed}.json").read_text())
            results.append(j["result"])
        passed = _gate_pass(results)
        out = {
            "gate2_zero_residual_regression": {
                "pass": bool(passed),
                "target_tolerance_rad": TOL,
                "seeds": list(ns.seeds),
                "per_seed": results,
                "note": "Each seed runs in a fresh subprocess (same isolation as Gate1 original traces); residual_raw_action is explicit zeros tensor shape (1,14) each step. Gate1 files read-only.",
            }
        }
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"ZERO_RESIDUAL_REGRESSION_PASS={passed} out={OUT}")
        if not passed:
            sys.exit(1)
        return
    if len(ns.seeds) != 1:
        raise RuntimeError("worker expects one seed")
    seed = ns.seeds[0]
    r = run_seed(seed)
    wj = WORK / "runs" / f"gate2_worker_seed{seed}.json"
    wj.write_text(json.dumps({"seed": seed, "result": r}, indent=2, ensure_ascii=False))
    print(
        f"GATE2_ZERO seed={seed} pass={r['target_generation_pass']} raw_max={r['max_abs']['raw']:.3g} "
        f"target_max={r['max_abs']['target_final']:.3g} checks={r['all_21_checks_gate2_pass']} match={r['checks_exact_match']}"
    )


if __name__ == "__main__":
    main()
