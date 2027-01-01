#!/usr/bin/env python3
"""Gate 4 offline reward/stability audit tool (read-only; NO simulation/training).

Reads existing Gate1 original traces, Gate3 smoke logs/eval rows/checkpoints and
Gate2 reward functions to quantify reward-component scales, consistency and
potential loopholes. Writes analysis/gate4_reward_analysis.json only.
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
GATE2 = HERE.parent / "golden_rooster_stage2_rl_gate2"
GATE1 = HERE.parent / "golden_rooster_stage2_rl"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(GATE2))
import gate3_common as GC  # noqa: E402
import rewards as R  # noqa: E402
from residual_vec_env import both_feet_bottom_hull  # noqa: E402
from env_utils import left_support_hull  # noqa: E402

OUT = HERE / "analysis/gate4_reward_analysis.json"
SMOKE_ID_FILE = HERE / "runs/smoke_run_id.txt"
SMOKE_ID = SMOKE_ID_FILE.read_text().strip().split("=", 1)[1] if SMOKE_ID_FILE.exists() else ""
SMOKE_DIR = HERE / "runs" / SMOKE_ID if SMOKE_ID else None
EVAL_SEEDS = (0, 1, 2)


def _wrap_deg(x):
    return (x + 180.0) % 360.0 - 180.0


def _t(v, dtype=torch.float32):
    return torch.as_tensor(np.asarray(v), dtype=dtype)


def _margin_mm_batch(com_x_mm, com_y_mm, hull):
    eq = hull.equations
    xy = np.stack([np.asarray(com_x_mm, dtype=float) / 1000.0, np.asarray(com_y_mm, dtype=float) / 1000.0], axis=1)
    vals = -(xy @ eq[:, :2].T + eq[:, 2][None, :])
    return torch.tensor(vals.min(axis=1) * 1000.0, dtype=torch.float32)


def _component_stats(x):
    a = np.asarray(x, dtype=float)
    return {
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "max": float(a.max()),
        "sum_per_episode": float(a.sum()),
        "n": int(a.size),
    }


def _compute_components(seq: dict, ref, *, has_angvel=True, has_soft_matrix=True, residual_zero=True):
    """Compute Gate2 reward components from a full 780-step per-step sequence."""
    n = len(seq["phase_id"])
    p = torch.tensor(seq["phase_id"], dtype=torch.long)
    safe = torch.ones(n, dtype=torch.bool)
    left_fn = _t(seq["left_fn"])
    right_fn = _t(seq["right_fn"])
    W = 7.6551
    w = R.RewardWeights()
    comp = {}
    comp["load"] = R.right_load_bw_reward(right_fn, p, safe, weight_n=W, target_load_bw=15.0, upper_load_bw=25.0, weight=w.load_weight)
    comp["peak_single"] = R.single_step_peak_penalty(right_fn, p, weight_n=W, peak_soft_bw=18.0, scale_bw=5.0, weight=w.peak_single_weight)
    L = R.right_load_bw_pct(right_fn, W)
    roll_buf = [0.0] * 10
    roll_count = 0
    roll_pen = torch.zeros(n)
    for i in range(n):
        if int(p[i]) == R.PHASE_ID["B_hold"]:
            roll_buf = roll_buf[1:] + [float(L[i])]
            roll_count += 1
            if roll_count >= 10:
                roll_pen[i] = R.rolling10_peak_penalty(
                    torch.tensor([roll_buf]), torch.tensor([int(p[i])]), rolling_soft_bw=12.0, scale_bw=5.0, weight=w.peak_roll10_weight
                )[0]
    comp["peak_roll10"] = roll_pen
    comp["support_com"] = R.left_support_and_com_margin_reward(
        p, left_fn, right_fn,
        _t(seq["com_margin_left_mm"]), _t(seq["com_margin_double_mm"]), safe,
        weight_support=w.support_weight, weight_margin=w.margin_weight,
    )
    comp["posture"] = R.phase_aware_torso_posture_penalty(
        p, _t(seq["roll_deg"]), _t(seq["pitch_deg"]), safe, weight=w.posture_weight
    )
    if has_angvel:
        comp["angvel"] = R.angular_velocity_penalty(_t(seq["angvel_xy"]), p, safe, weight=w.angvel_weight)
    if has_soft_matrix:
        comp["soft_margin"] = R.joint_soft_margin_penalty(_t(seq["soft_matrix"]), weight=w.soft_margin_weight)
    comp["slip"] = R.foot_slip_penalty(
        _t(seq["lslip_mm"]), _t(seq["rslip_mm"]), weight_left=w.slip_left_weight, weight_right=w.slip_right_weight
    )
    comp["torque_sat"] = R.torque_and_saturation_penalty(
        _t(seq["max_ratio"]), _t(seq["sat99"]), weight_torque=w.torque_weight, weight_sat=w.sat_weight
    )
    if residual_zero:
        comp["residual_smooth"] = torch.zeros(n)
    terminal_ok = (
        (_t(seq["left_cnt"]) > 0) & (_t(seq["right_cnt"]) > 0)
        & (torch.abs(_t(seq["com_x_mm"]) - float(seq["home_x_mm"])) <= 2.0)
        & (torch.abs(_t(seq["com_y_mm"]) - float(seq["home_y_mm"])) <= 2.0)
        & (torch.abs(_t(seq["roll_deg"])) <= 3.0) & (torch.abs(_t(seq["pitch_deg"])) <= 3.0)
        & (_t(seq["soft_min_rad"]) >= 0.03) & (_t(seq["phys_min_rad"]) > 0.0)
        & (_t(seq["other_cnt"]) == 0.0) & (_t(seq["self_cnt"]) == 0.0)
    )
    is_term = torch.zeros(n, dtype=torch.bool)
    if n > 0:
        is_term[-1] = True
    comp["return"] = R.return_home_reward(
        p, _t(seq["com_x_mm"]), _t(seq["com_y_mm"]), float(seq["home_x_mm"]), float(seq["home_y_mm"]),
        _t(seq["roll_deg"]), _t(seq["pitch_deg"]), _t(seq["left_cnt"]), _t(seq["right_cnt"]), safe,
        weight=w.return_weight, is_terminal=is_term, terminal_checks_pass=terminal_ok, terminal_bonus=w.return_terminal_bonus,
    )
    total, _ = R.aggregate_reward_components(comp)
    out = {}
    for k, v in comp.items():
        arr = v.detach().cpu().numpy()
        out[k] = {
            "all": _component_stats(arr),
            "b_hold": _component_stats(arr[p.detach().cpu().numpy() == R.PHASE_ID["B_hold"]]) if bool((p == R.PHASE_ID["B_hold"]).any()) else None,
        }
    out["total"] = {
        "all": _component_stats(total.detach().cpu().numpy()),
        "b_hold": _component_stats(total.detach().cpu().numpy()[p.detach().cpu().numpy() == R.PHASE_ID["B_hold"]]) if bool((p == R.PHASE_ID["B_hold"]).any()) else None,
    }
    return out


def baseline_sequence(seed, ref, lh, dh):
    tr = pickle.load(open(GATE1 / "runs" / f"original_seed{seed}/trace.pkl", "rb"))["steps"]
    # baseline L-M1b CSV supplies rounded official slip values
    lcsv = list(csv.DictReader(open(GATE1.parent / "golden_rooster_stage2_lm1b" / "runs" / f"repro_nominal_seed{seed}/metrics.csv")))
    seq = {k: [] for k in (
        "phase_id", "left_fn", "right_fn", "com_x_mm", "com_y_mm", "roll_deg", "pitch_deg",
        "com_margin_left_mm", "com_margin_double_mm", "angvel_xy", "soft_matrix", "soft_min_rad",
        "lslip_mm", "rslip_mm", "max_ratio", "sat99", "other_cnt", "self_cnt", "left_cnt", "right_cnt",
        "phys_min_rad",
    )}
    for i, (o, row) in enumerate(zip(tr, lcsv)):
        m = o["m"]
        seq["phase_id"].append(R.PHASE_ID[o["phase"]])
        seq["left_fn"].append(float(np.asarray(m["left_fn"]).reshape(-1)[0]))
        seq["right_fn"].append(float(np.asarray(m["right_fn"]).reshape(-1)[0]))
        com = np.asarray(m["com"]).reshape(-1)
        seq["com_x_mm"].append(float(com[0]) * 1000.0)
        seq["com_y_mm"].append(float(com[1]) * 1000.0)
        rpy = np.asarray(m["rpy_deg"]).reshape(-1)
        seq["roll_deg"].append(float(rpy[0]))
        seq["pitch_deg"].append(float(rpy[1]))
        seq["com_margin_left_mm"].append(float(_margin_mm_batch([seq["com_x_mm"][-1]], [seq["com_y_mm"][-1]], lh)[0]))
        seq["com_margin_double_mm"].append(float(_margin_mm_batch([seq["com_x_mm"][-1]], [seq["com_y_mm"][-1]], dh)[0]))
        av = np.asarray(m["ang_vel_b"]).reshape(-1)
        seq["angvel_xy"].append([float(av[0]), float(av[1])])
        sm = np.asarray(m["soft_margin_per_joint"]).reshape(-1).tolist()
        seq["soft_matrix"].append(sm)
        seq["soft_min_rad"].append(float(np.asarray(m["soft_min_margin"]).reshape(-1)[0]))
        seq["lslip_mm"].append(float(row["lslip"]))
        seq["rslip_mm"].append(float(row["rslip"]))
        seq["max_ratio"].append(float(np.asarray(m["actuator_max_ratio"]).reshape(-1)[0]))
        seq["sat99"].append(float(np.asarray(m["actuator_sat99"]).reshape(-1)[0]))
        seq["other_cnt"].append(float(np.asarray(m["other_count"]).reshape(-1)[0]))
        seq["self_cnt"].append(float(np.asarray(m["self_collision_found"]).reshape(-1)[0]))
        seq["left_cnt"].append(float(np.asarray(m["left_count"]).reshape(-1)[0]))
        seq["right_cnt"].append(float(np.asarray(m["right_count"]).reshape(-1)[0]))
        seq["phys_min_rad"].append(float(np.asarray(m["joint_min_margin"]).reshape(-1)[0]))
    init = json.loads((GATE1.parent / "golden_rooster_stage2_lm1b" / "runs" / f"repro_nominal_seed{seed}/summary.json").read_text())["initial"]
    seq["home_x_mm"] = float(init["com_x_mm"])
    seq["home_y_mm"] = float(init["com_y_mm"])
    return seq


def model10_sequence(seed, ref, lh, dh):
    path = HERE / "runs" / "eval" / f"{SMOKE_ID}_seed{seed}" / "rows.csv"
    rows = list(csv.DictReader(open(path)))
    seq = {k: [] for k in (
        "phase_id", "left_fn", "right_fn", "com_x_mm", "com_y_mm", "roll_deg", "pitch_deg",
        "com_margin_left_mm", "com_margin_double_mm", "soft_matrix", "soft_min_rad",
        "lslip_mm", "rslip_mm", "max_ratio", "sat99", "other_cnt", "self_cnt", "left_cnt", "right_cnt",
        "phys_min_rad",
    )}
    for row in rows:
        seq["phase_id"].append(R.PHASE_ID[row["phase"]])
        seq["left_fn"].append(float(row["left_fn_n"]))
        seq["right_fn"].append(float(row["right_fn_n"]))
        seq["com_x_mm"].append(float(row["com_x_mm"]))
        seq["com_y_mm"].append(float(row["com_y_mm"]))
        seq["roll_deg"].append(float(row["roll_deg"]))
        seq["pitch_deg"].append(float(row["pitch_deg"]))
        seq["com_margin_left_mm"].append(float(row["com_margin_left_mm"]))
        seq["com_margin_double_mm"].append(float(_margin_mm_batch([float(row["com_x_mm"])], [float(row["com_y_mm"])], dh)[0]))
        s = float(row["soft_min_rad"])
        seq["soft_matrix"].append([s] * 14)  # proxy: eval CSV only has scalar min
        seq["soft_min_rad"].append(s)
        seq["lslip_mm"].append(float(row["lslip_mm"]))
        seq["rslip_mm"].append(float(row["rslip_mm"]))
        seq["max_ratio"].append(float(row["max_torque_ratio"]))
        seq["sat99"].append(float(row["sat99_count"]))
        seq["other_cnt"].append(float(row["other_contact_count"]))
        seq["self_cnt"].append(float(row["self_collision_found"]))
        seq["left_cnt"].append(float(row["left_contact_count"]))
        seq["right_cnt"].append(float(row["right_contact_count"]))
        seq["phys_min_rad"].append(float(row["phys_min_rad"]))
    seq["home_x_mm"] = float(rows[0]["init_com_x_mm"])
    seq["home_y_mm"] = float(rows[0]["init_com_y_mm"])
    return seq


def smoke_log_stats():
    base = SMOKE_DIR / "logs"
    out = {}
    for fn in ("metrics_iteration.csv", "metrics_step.csv"):
        rows = list(csv.DictReader(open(base / fn)))
        keys = [k for k in rows[0] if k.startswith("reward_") or k in (
            "right_load_bw_mean", "single_step_peak", "rolling10_peak", "steps_gt15_count",
            "com_margin_mean", "slip_left_max", "slip_right_max", "soft_margin_min", "torque_ratio_max",
            "saturation_count", "residual_magnitude_mean", "residual_smoothness_mean",
            "action_saturation_fraction", "learning_rate", "action_std_mean", "loss_value",
            "loss_surrogate", "loss_entropy", "timeout_count", "termination_count",
        )]
        stats = {}
        for k in keys:
            vals = [float(r[k]) for r in rows if r.get(k, "") != ""]
            if vals:
                a = np.asarray(vals)
                stats[k] = {"mean": float(a.mean()), "std": float(a.std()), "min": float(a.min()), "max": float(a.max()), "n": len(a)}
        out[fn] = stats
    return out


def checkpoint_normalizer_stats():
    out = {}
    for name in ("model_5.pt", "model_10.pt"):
        p = SMOKE_DIR / "checkpoints" / name
        ck = torch.load(p, map_location="cpu", weights_only=False)
        info = {"sha256": GC.sha256_file(p), "iter": int(ck.get("iter", -1))}
        for key in ("actor_state_dict", "critic_state_dict"):
            sd = ck[key]
            norm = {k: v for k, v in sd.items() if "obs_normalizer" in k}
            mean = norm.get("obs_normalizer._mean")
            std = norm.get("obs_normalizer._std")
            count = norm.get("obs_normalizer.count")
            info[key] = {
                "normalizer_count": int(count.item()) if count is not None else None,
                "mean_min_max": [float(mean.min()), float(mean.max())] if mean is not None else None,
                "std_min_max": [float(std.min()), float(std.max())] if std is not None else None,
                "normalizer_mean_l2": float(mean.double().norm()) if mean is not None else None,
                "normalizer_std_mean": float(std.mean()) if std is not None else None,
            }
            dist_std = [v for k, v in sd.items() if "distribution.std_param" in k or k.endswith("std_param")]
            if dist_std:
                info[key]["distribution_std_param_mean"] = float(dist_std[0].float().mean())
                info[key]["distribution_std_param_min_max"] = [float(dist_std[0].min()), float(dist_std[0].max())]
        out[name] = info
    return out


def main():
    ref = GC.RC.build_adj6_reference(GC.RC.make_frozen_adj6_args(seed=0))
    lh = left_support_hull(ref)[1]
    dh = both_feet_bottom_hull(ref)[1]
    baseline = [baseline_sequence(s, ref, lh, dh) for s in EVAL_SEEDS]
    model10 = [model10_sequence(s, ref, lh, dh) for s in EVAL_SEEDS]
    base_comp = [ _compute_components(seq, ref) for seq in baseline ]
    m10_comp = [ _compute_components(seq, ref, has_angvel=False, has_soft_matrix=False) for seq in model10 ]

    def combine(list_comp):
        keys = list(list_comp[0].keys())
        out = {}
        for k in keys:
            for phase in ("all", "b_hold"):
                vals = [c[k][phase] for c in list_comp if c[k][phase] is not None]
                if not vals:
                    out[f"{k}.{phase}"] = None
                    continue
                out[f"{k}.{phase}"] = {
                    "mean": float(np.mean([v["mean"] for v in vals])),
                    "min": float(min(v["min"] for v in vals)),
                    "max": float(max(v["max"] for v in vals)),
                    "sum_per_episode": float(np.mean([v["sum_per_episode"] for v in vals])),
                }
        return out

    # Synthetic load consistency grid
    grid = []
    for L in (0, 5, 8, 10, 12, 14, 15, 16, 18, 20, 22, 25, 30):
        rfn_for_L = torch.tensor([float(L) * 7.6551 / 100.0])
        r_load = float(R.right_load_bw_reward(rfn_for_L, torch.tensor([4]), torch.tensor([True]), weight_n=7.6551)[0])
        p_single = float(R.single_step_peak_penalty(rfn_for_L, torch.tensor([4]), weight_n=7.6551)[0])
        p_roll = float(R.rolling10_peak_penalty(torch.full((1, 10), float(L)), torch.tensor([4]))[0])
        grid.append({"L_bw_pct": L, "load_reward_phase_weight1": r_load, "peak_single_penalty": p_single, "rolling10_constant_window_penalty": p_roll, "steps_gt15_direct_penalty": 0.0})
    # A/B/C/D audit findings computed from code/data
    findings = {
        "formal_load_vs_aux": {
            "formal": "right_load_BW_pct = 100*right_fn/weight_n (weight_n=7.6551)",
            "auxiliary": "right_share_feet_pct = 100*right_fn/(left_fn+right_fn)",
            "note": "Reward load uses formal right_load_BW_pct; evaluator keeps original hold_right_load_lt_50pct_bw feet-share check untouched plus formal metrics separately.",
        },
        "load_reward_plateau": {
            "behavior": "load reward = 4.0*phase_weight*clamp((25-L)/10,-1,1) on safe_mask; plateau at L<=15% (full reward 4/phase1)",
            "example_values": {str(g["L_bw_pct"]): round(g["load_reward_phase_weight1"], 4) for g in grid},
            "implication": "T15 acceptance is mean 14-16%; reward is flat for all L<=15, so no incentive to remain >=14; below14 still earns full load reward and only peak/rolling/task/safety terms remain. Training could under-shoot the T15 band and fail formal 14-16% acceptance.",
        },
        "peak_consistency": {
            "single_step": "soft threshold 18% (scale5%, phase-weighted, no safe_mask); at 16/18 ->0, 20 -> -0.16? (actual function phase_weight1: -1*(2/5)^2=-0.16), 22 -> -0.64, 25 -> -1.96",
            "rolling10": "soft threshold 12%, scale5%, weight0.5, only complete10-step windows; env masks to B_hold & count>=10; first9 B_hold steps no rolling penalty; no penalty at exactly12",
            "T15_gate": "T15 formal gate (from frozen L-M1b protocol) is mean14-16%, single-step peak<20%, right contact; rolling10/steps_gt15 reported separately; no hard reward termination at20/15; T15 peak requirement can be violated with only finite penalty, so evaluator gate is essential.",
        },
        "steps_gt15": {
            "has_direct_reward_term": False,
            "logged": True,
            "implication": "steps_gt15 is only logged/zero-init in env log; no direct reward penalty or termination; controls only indirectly via mean load/peak18/rolling12; cannot guarantee steps_gt15=0 (a T10 gate), and for T15 it is diagnostic only per frozen protocol.",
        },
        "potential_loopholes": [
            "Over-unloading: reward plateau at L<=15 and no lower-bound reward; right foot nearly unloaded but cnt>0 still gets max load reward; evaluator T15 lower bound14 ensures fail rather than reward hack; training not penalized for <14.",
            "Slip tradeoff: right slip weight 0.5 quadratic /5mm; near official limit 4.3->4.9mm penalty changes only ~-0.110 reward, while a 1pp B_hold load reduction gives +0.4 load reward at typical 15-25% region; reward strongly favors load over preserving slip margin.",
            "Hover/contact irregularity: reward/termination safe_mask only checks contact cnt>0 through safety term; no explicit hover(z>2mm) penalty/termination in reward; evaluator logs hover/contact loss separately, so a policy could rely on light/irregular contact and still collect load reward.",
            "Posture/phase grounding: posture reference in A_hold/B_transfer is phase-mean-derived; smoke shows reward_posture_mean -0.482 (range -1.736..0) dominates reward_load_mean 0.251; static support_com gives constant +2 outside B_hold; reward balance can be dominated by posture/support constants rather than load.",
            "Static support polygon: support_com and official COM margin use static HOME foot polygons, not dynamic foot positions; moving/sliding feet can alter physical support without changing static polygon reward; evaluator uses same frozen static left-polygon definition; slip/geometry logs needed.",
            "Terminal bonus simplification: return reward terminal_checks_pass uses simplified end-step return/safety checks, not full original21; earlier hold mean COM margin>=1 can fail while terminal bonus still granted; small magnitude (5 vs total), evaluator catches.",
            "Dense instantaneous force reward: load/peak operate on raw per-step right_fn without temporal filter; noisy force redistribution can change step reward; smoothness penalty is small (-0.018 mean) and only on residual u, not force/action effect.",
        ],
        "smoke_scale": {
            "reward_support_com_mean_constant": "2.0 across all 10 smoke iterations / 240 steps (outside B_hold double margin clamped to +1; constant offset)",
        },
    }
    out = {
        "gate4_offline_reward_analysis": {
            "basis": "read-only existing files; no simulation/training launched",
            "smoke_id": SMOKE_ID,
            "smoke_log_stats": smoke_log_stats(),
            "baseline_adj6_components_per_seed": base_comp,
            "baseline_adj6_combined_summary": combine(base_comp),
            "smoke_model10_components_from_eval_rows_per_seed": m10_comp,
            "smoke_model10_combined_summary": combine(m10_comp),
            "component_proxy_notes": {
                "baseline": "full Gate1 original trace measure fields; slips from frozen L-M1b CSV; residual=0 smoothness=0; safe_mask all true (baseline passes all checks).",
                "model10": "from Gate3 smoke eval rows; soft_margin penalty uses scalar soft_min repeated per joint as proxy; angular-velocity and residual-smoothness unavailable from eval rows (use smoke logs for those two); support double margin computed from static HOME both-foot hull.",
            },
            "load_consistency_grid": grid,
            "audit_findings": findings,
            "checkpoint_normalizer_stats": checkpoint_normalizer_stats(),
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("GATE4_ANALYSIS_WRITTEN", OUT)
    print("baseline_combined", json.dumps(out["gate4_offline_reward_analysis"]["baseline_adj6_combined_summary"], ensure_ascii=False)[:1200])
    print("model10_combined", json.dumps(out["gate4_offline_reward_analysis"]["smoke_model10_combined_summary"], ensure_ascii=False)[:1200])
    print("normalizers", json.dumps(out["gate4_offline_reward_analysis"]["checkpoint_normalizer_stats"], ensure_ascii=False)[:1200])


if __name__ == "__main__":
    main()
