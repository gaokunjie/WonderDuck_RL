#!/usr/bin/env python3
"""Gate 4.1 offline reward validation (read-only existing evidence; NO simulation/training).

- Compares two T15 load-band candidates on a 10..25% grid and writes table + PNG chart.
- Produces slip old/new table and PNG chart; rolling/peak grid tables.
- Replays frozen adj6 baseline traces (seeds 0/1/2) and Gate3 smoke model_10 eval rows
  through old Gate2 reward and new Gate4.1 reward_v1 (offline comparison only).
- Constructs 12 synthetic boundary cases from the frozen adj6 seed0 sequence template
  (copy/modify fields only; no dynamics/simulation) and reports all components, total,
  delta vs old reward, expected behavior and observed outcome.

Caveats recorded in JSON/reports:
- existing baseline/eval rows do not contain contact slot bitmasks; offline replay calls
  contact_quality_gate with enforce_slot_stability=False and reports slot masks not checked.
  Synthetic cases use inferred masks from contact presence; unit tests cover slot switching.
- model_10 eval rows lack angvel and residual-u history and only have scalar soft_min
  (repeated per joint as proxy); those terms are zero/proxy and flagged, not acceptance data.
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
GATE1 = HERE.parent / "golden_rooster_stage2_rl"
GATE2 = HERE.parent / "golden_rooster_stage2_rl_gate2"
GATE3 = HERE.parent / "golden_rooster_stage2_rl_gate3"
LM1B = HERE.parent / "golden_rooster_stage2_lm1b"
OUT_JSON = HERE / "analysis/gate41_offline_validation.json"
FIG_DIR = HERE / "analysis/figures"

for p in (str(HERE), str(GATE2), str(GATE3)):
    if p not in sys.path:
        sys.path.insert(0, p)
import reward_v1 as NEW  # noqa: E402
import rewards as OLD  # noqa: E402
from observations import PHASE_ID  # noqa: E402
import gate3_common as GC  # noqa: E402
from residual_vec_env import both_feet_bottom_hull  # noqa: E402
from env_utils import left_support_hull  # noqa: E402

W = 7.6551
EVAL_SEEDS = (0, 1, 2)
SMOKE_ID = (GATE3 / "runs/smoke_run_id.txt").read_text().strip().split("=", 1)[1]
SMOKE_DIR = GATE3 / "runs" / SMOKE_ID


def _t(x, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def _margin_mm(com_x_mm, com_y_mm, hull):
    eq = hull.equations
    xy = np.stack([np.asarray(com_x_mm, dtype=float) / 1000.0, np.asarray(com_y_mm, dtype=float) / 1000.0], axis=1)
    vals = -(xy @ eq[:, :2].T + eq[:, 2][None, :])
    return vals.min(axis=1) * 1000.0


def load_baseline(seed, lh, dh):
    tr = pickle.load(open(GATE1 / "runs" / f"original_seed{seed}/trace.pkl", "rb"))["steps"]
    lcsv = list(csv.DictReader(open(LM1B / "runs" / f"repro_nominal_seed{seed}/metrics.csv")))
    keys = (
        "phase_id", "left_fn", "right_fn", "com_x_mm", "com_y_mm", "roll_deg", "pitch_deg", "tilt_deg",
        "com_margin_left_mm", "com_margin_double_mm", "angvel_xy", "soft_matrix", "soft_min_rad",
        "lslip_mm", "rslip_mm", "max_ratio", "sat99", "other_cnt", "self_cnt", "left_cnt", "right_cnt",
        "left_min_z_mm", "right_min_z_mm", "phys_min_rad",
    )
    seq = {k: [] for k in keys}
    for o, row in zip(tr, lcsv):
        m = o["m"]
        seq["phase_id"].append(PHASE_ID[o["phase"]])
        seq["left_fn"].append(float(np.asarray(m["left_fn"]).reshape(-1)[0]))
        seq["right_fn"].append(float(np.asarray(m["right_fn"]).reshape(-1)[0]))
        com = np.asarray(m["com"]).reshape(-1)
        seq["com_x_mm"].append(float(com[0]) * 1000.0)
        seq["com_y_mm"].append(float(com[1]) * 1000.0)
        rpy = np.asarray(m["rpy_deg"]).reshape(-1)
        seq["roll_deg"].append(float(rpy[0]))
        seq["pitch_deg"].append(float(rpy[1]))
        tilt = float(np.asarray(m["tilt_quat_deg"]).reshape(-1)[0])
        seq["tilt_deg"].append(tilt)
        seq["com_margin_left_mm"].append(float(_margin_mm([seq["com_x_mm"][-1]], [seq["com_y_mm"][-1]], lh)[0]))
        seq["com_margin_double_mm"].append(float(_margin_mm([seq["com_x_mm"][-1]], [seq["com_y_mm"][-1]], dh)[0]))
        av = np.asarray(m["ang_vel_b"]).reshape(-1)
        seq["angvel_xy"].append([float(av[0]), float(av[1])])
        seq["soft_matrix"].append(np.asarray(m["soft_margin_per_joint"]).reshape(-1).tolist())
        seq["soft_min_rad"].append(float(np.asarray(m["soft_min_margin"]).reshape(-1)[0]))
        seq["lslip_mm"].append(float(row["lslip"]))
        seq["rslip_mm"].append(float(row["rslip"]))
        seq["max_ratio"].append(float(np.asarray(m["actuator_max_ratio"]).reshape(-1)[0]))
        seq["sat99"].append(float(np.asarray(m["actuator_sat99"]).reshape(-1)[0]))
        seq["other_cnt"].append(float(np.asarray(m["other_count"]).reshape(-1)[0]))
        seq["self_cnt"].append(float(np.asarray(m["self_collision_found"]).reshape(-1)[0]))
        seq["left_cnt"].append(float(np.asarray(m["left_count"]).reshape(-1)[0]))
        seq["right_cnt"].append(float(np.asarray(m["right_count"]).reshape(-1)[0]))
        seq["left_min_z_mm"].append(float(np.asarray(m["left_min_z"]).reshape(-1)[0]) * 1000.0)
        seq["right_min_z_mm"].append(float(np.asarray(m["right_min_z"]).reshape(-1)[0]) * 1000.0)
        seq["phys_min_rad"].append(float(np.asarray(m["joint_min_margin"]).reshape(-1)[0]))
    init = json.loads((LM1B / "runs" / f"repro_nominal_seed{seed}/summary.json").read_text())["initial"]
    seq["home_x_mm"] = float(init["com_x_mm"])
    seq["home_y_mm"] = float(init["com_y_mm"])
    return seq


def load_model10(seed, dh):
    rows = list(csv.DictReader(open(GATE3 / "runs/eval" / f"{SMOKE_ID}_seed{seed}" / "rows.csv")))
    keys = (
        "phase_id", "left_fn", "right_fn", "com_x_mm", "com_y_mm", "roll_deg", "pitch_deg", "tilt_deg",
        "com_margin_left_mm", "com_margin_double_mm", "angvel_xy", "soft_matrix", "soft_min_rad",
        "lslip_mm", "rslip_mm", "max_ratio", "sat99", "other_cnt", "self_cnt", "left_cnt", "right_cnt",
        "left_min_z_mm", "right_min_z_mm", "phys_min_rad",
    )
    seq = {k: [] for k in keys}
    for row in rows:
        seq["phase_id"].append(PHASE_ID[row["phase"]])
        seq["left_fn"].append(float(row["left_fn_n"]))
        seq["right_fn"].append(float(row["right_fn_n"]))
        seq["com_x_mm"].append(float(row["com_x_mm"]))
        seq["com_y_mm"].append(float(row["com_y_mm"]))
        seq["roll_deg"].append(float(row["roll_deg"]))
        seq["pitch_deg"].append(float(row["pitch_deg"]))
        seq["tilt_deg"].append(float(row["tilt_deg"]))
        seq["com_margin_left_mm"].append(float(row["com_margin_left_mm"]))
        seq["com_margin_double_mm"].append(float(_margin_mm([float(row["com_x_mm"])], [float(row["com_y_mm"])], dh)[0]))
        seq["angvel_xy"].append([0.0, 0.0])  # unavailable in eval rows -> proxy zero
        s = float(row["soft_min_rad"])
        seq["soft_matrix"].append([s] * 14)  # proxy scalar repeated
        seq["soft_min_rad"].append(s)
        seq["lslip_mm"].append(float(row["lslip_mm"]))
        seq["rslip_mm"].append(float(row["rslip_mm"]))
        seq["max_ratio"].append(float(row["max_torque_ratio"]))
        seq["sat99"].append(float(row["sat99_count"]))
        seq["other_cnt"].append(float(row["other_contact_count"]))
        seq["self_cnt"].append(float(row["self_collision_found"]))
        seq["left_cnt"].append(float(row["left_contact_count"]))
        seq["right_cnt"].append(float(row["right_contact_count"]))
        seq["left_min_z_mm"].append(float(row["left_min_z_mm"]))
        seq["right_min_z_mm"].append(float(row["right_min_z_mm"]))
        seq["phys_min_rad"].append(float(row["phys_min_rad"]))
    seq["home_x_mm"] = float(rows[0]["init_com_x_mm"])
    seq["home_y_mm"] = float(rows[0]["init_com_y_mm"])
    return seq


def clone_seq(seq):
    out = {}
    for k, v in seq.items():
        if isinstance(v, list):
            if v and isinstance(v[0], list):
                out[k] = [list(x) for x in v]
            else:
                out[k] = list(v)
        else:
            out[k] = v
    return out


def terminal_checks(seq, *, complete_780_override=None):
    """Cheap full-episode checklist mirroring safety/return subset for terminal bonus."""
    n = len(seq["phase_id"])
    p = np.asarray(seq["phase_id"])
    bhold = p == PHASE_ID["B_hold"]
    lfn = np.asarray(seq["left_fn"], dtype=float)
    rfn = np.asarray(seq["right_fn"], dtype=float)
    lcnt = np.asarray(seq["left_cnt"], dtype=float)
    rcnt = np.asarray(seq["right_cnt"], dtype=float)
    soft = np.asarray(seq["soft_matrix"], dtype=float)
    soft_min = np.asarray(seq["soft_min_rad"], dtype=float)
    phys = np.asarray(seq["phys_min_rad"], dtype=float)
    lslip = np.asarray(seq["lslip_mm"], dtype=float)
    rslip = np.asarray(seq["rslip_mm"], dtype=float)
    comx = np.asarray(seq["com_x_mm"], dtype=float)
    comy = np.asarray(seq["com_y_mm"], dtype=float)
    roll = np.asarray(seq["roll_deg"], dtype=float)
    pitch = np.asarray(seq["pitch_deg"], dtype=float)
    tilt = np.asarray(seq["tilt_deg"], dtype=float)
    torque = np.asarray(seq["max_ratio"], dtype=float)
    sat = np.asarray(seq["sat99"], dtype=float)
    other = np.asarray(seq["other_cnt"], dtype=float)
    selfc = np.asarray(seq["self_cnt"], dtype=float)
    margin = np.asarray(seq["com_margin_left_mm"], dtype=float)
    # reimpact whole-episode (skip first step)
    reimpact = False
    for i in range(1, n):
        if (lcnt[i - 1] <= 0 and lcnt[i] > 0) or (rcnt[i - 1] <= 0 and rcnt[i] > 0):
            reimpact = True
        if (lfn[i - 1] <= 1e-6 and lfn[i] > 0.05 * W) or (rfn[i - 1] <= 1e-6 and rfn[i] > 0.05 * W):
            reimpact = True
    hold_soft_lhr = soft[bhold, 1].min() if bool(bhold.any()) else 0.0
    checks = {
        "complete_780": bool(n == 780) if complete_780_override is None else bool(complete_780_override),
        "timeout_not_safety_termination": True,  # synthetic/offline completed template; safety outcome not simulated
        "both_feet_contact_force_final": bool(lfn[-1] > 0.05 * W and rfn[-1] > 0.05 * W),
        "com_xy_residual_le_2mm": bool(abs(comx[-1] - seq["home_x_mm"]) <= 2.0 and abs(comy[-1] - seq["home_y_mm"]) <= 2.0),
        "roll_pitch_le_3deg_final": bool(abs(roll[-1]) <= 3.0 and abs(pitch[-1]) <= 3.0),
        "whole_soft_margin_ge_0p03": bool(soft_min.min() >= 0.03),
        "hold_left_hip_roll_soft_ge_0p03": bool(hold_soft_lhr >= 0.03),
        "physical_margin_gt_0": bool(phys.min() > 0.0),
        "max_torque_ratio_le_0p30": bool(torque.max() <= 0.30),
        "sat99_count_zero": bool(np.all(sat == 0)),
        "other_body_contact_zero": bool(np.all(other == 0)),
        "self_collision_zero": bool(np.all(selfc == 0)),
        "finite_all_steps": bool(all(np.isfinite(np.asarray(seq[k], dtype=float)).all() for k in (
            "left_fn", "right_fn", "com_x_mm", "com_y_mm", "roll_deg", "pitch_deg", "soft_min_rad",
            "lslip_mm", "rslip_mm", "max_ratio", "sat99"))),
        "tilt_max_le_35deg": bool(tilt.max() <= 35.0),
        "slip_left_le_5mm": bool(lslip.max() <= 5.0),
        "slip_right_le_5mm": bool(rslip.max() <= 5.0),
        "no_contact_loss_whole": bool(np.all(lcnt > 0) and np.all(rcnt > 0)),
        "no_reimpact_whole": bool(not reimpact),
        "hold_com_margin_min_ge_0mm": bool(margin[bhold].min() >= 0.0) if bool(bhold.any()) else False,
        "hold_com_margin_mean_ge_1mm": bool(margin[bhold].mean() >= 1.0) if bool(bhold.any()) else False,
    }
    return checks


def old_components(seq):
    """Gate2 reward formula per step (safe_mask all true, synthetic/baseline replay)."""
    n = len(seq["phase_id"])
    p = torch.tensor(seq["phase_id"], dtype=torch.long)
    safe = torch.ones(n, dtype=torch.bool)
    left_fn = _t(seq["left_fn"])
    right_fn = _t(seq["right_fn"])
    w = OLD.RewardWeights()
    comp = {}
    comp["load"] = OLD.right_load_bw_reward(right_fn, p, safe, weight_n=W, weight=w.load_weight)
    comp["peak_single"] = OLD.single_step_peak_penalty(right_fn, p, weight_n=W, weight=w.peak_single_weight)
    L = OLD.right_load_bw_pct(right_fn, W)
    roll_buf = [0.0] * 10
    roll_count = 0
    roll_pen = torch.zeros(n)
    for i in range(n):
        if int(p[i]) == PHASE_ID["B_hold"]:
            roll_buf = roll_buf[1:] + [float(L[i])]
            roll_count += 1
            if roll_count >= 10:
                roll_pen[i] = OLD.rolling10_peak_penalty(
                    torch.tensor([roll_buf]), torch.tensor([int(p[i])]),
                    rolling_soft_bw=12.0, scale_bw=5.0, weight=w.peak_roll10_weight,
                )[0]
    comp["peak_roll10"] = roll_pen
    comp["support_com"] = OLD.left_support_and_com_margin_reward(
        p, left_fn, right_fn, _t(seq["com_margin_left_mm"]), _t(seq["com_margin_double_mm"]), safe,
        weight_support=w.support_weight, weight_margin=w.margin_weight,
    )
    comp["posture"] = OLD.phase_aware_torso_posture_penalty(
        p, _t(seq["roll_deg"]), _t(seq["pitch_deg"]), safe, weight=w.posture_weight
    )
    comp["angvel"] = OLD.angular_velocity_penalty(_t(seq["angvel_xy"]), p, safe, weight=w.angvel_weight)
    comp["soft_margin"] = OLD.joint_soft_margin_penalty(_t(seq["soft_matrix"]), weight=w.soft_margin_weight)
    comp["slip"] = OLD.foot_slip_penalty(
        _t(seq["lslip_mm"]), _t(seq["rslip_mm"]), weight_left=w.slip_left_weight, weight_right=w.slip_right_weight
    )
    comp["torque_sat"] = OLD.torque_and_saturation_penalty(
        _t(seq["max_ratio"]), _t(seq["sat99"]), weight_torque=w.torque_weight, weight_sat=w.sat_weight
    )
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
    if n:
        is_term[-1] = True
    comp["return"] = OLD.return_home_reward(
        p, _t(seq["com_x_mm"]), _t(seq["com_y_mm"]), float(seq["home_x_mm"]), float(seq["home_y_mm"]),
        _t(seq["roll_deg"]), _t(seq["pitch_deg"]), _t(seq["left_cnt"]), _t(seq["right_cnt"]), safe,
        weight=w.return_weight, is_terminal=is_term, terminal_checks_pass=terminal_ok,
        terminal_bonus=w.return_terminal_bonus,
    )
    total, _ = OLD.aggregate_reward_components(comp)
    out = {k: v.detach().cpu().numpy() for k, v in comp.items()}
    out["total"] = total.detach().cpu().numpy()
    return out


def new_components(seq, *, enforce_slot_stability=False, use_inferred_slot_masks=False):
    """Gate4.1 reward_v1 per step; returns components + gate diagnostics."""
    n = len(seq["phase_id"])
    p = _t(seq["phase_id"], dtype=torch.long)
    left_cnt = _t(seq["left_cnt"])
    right_cnt = _t(seq["right_cnt"])
    left_fn = _t(seq["left_fn"])
    right_fn = _t(seq["right_fn"])
    left_z = _t(seq["left_min_z_mm"])
    right_z = _t(seq["right_min_z_mm"])
    prev_lc = left_cnt.clone(); prev_rc = right_cnt.clone()
    prev_lf = left_fn.clone(); prev_rf = right_fn.clone()
    if n > 1:
        prev_lc[1:] = left_cnt[:-1]; prev_rc[1:] = right_cnt[:-1]
        prev_lf[1:] = left_fn[:-1]; prev_rf[1:] = right_fn[:-1]
    left_mask = right_mask = prev_left_mask = prev_right_mask = None
    if use_inferred_slot_masks:
        left_mask = (left_cnt > 0).long()
        right_mask = (right_cnt > 0).long()
        prev_left_mask = left_mask.clone(); prev_right_mask = right_mask.clone()
        if n > 1:
            prev_left_mask[1:] = left_mask[:-1]; prev_right_mask[1:] = right_mask[:-1]
    gate_info = NEW.contact_quality_gate(
        left_count=left_cnt, right_count=right_cnt, left_min_z_mm=left_z, right_min_z_mm=right_z,
        left_fn_n=left_fn, right_fn_n=right_fn, prev_left_count=prev_lc, prev_right_count=prev_rc,
        prev_left_fn_n=prev_lf, prev_right_fn_n=prev_rf,
        left_slot_mask=left_mask, right_slot_mask=right_mask,
        prev_left_slot_mask=prev_left_mask, prev_right_slot_mask=prev_right_mask,
        enforce_slot_stability=enforce_slot_stability,
    )
    # rolling B_hold-only trailing complete windows, no padding
    L = NEW.right_load_bw_pct(right_fn, W).numpy()
    windows = torch.zeros((n, 10), dtype=torch.float32)
    complete = torch.zeros(n, dtype=torch.bool)
    buf = [0.0] * 10
    count = 0
    for i in range(n):
        if int(p[i]) == PHASE_ID["B_hold"]:
            buf = buf[1:] + [float(L[i])]
            count += 1
            if count >= 10:
                windows[i] = torch.tensor(buf, dtype=torch.float32)
                complete[i] = True
    checks = terminal_checks(seq)
    term_pass, term_failed = NEW.terminal_return_checks_passed(checks)
    is_terminal = torch.zeros(n, dtype=torch.bool)
    term_mask = torch.zeros(n, dtype=torch.bool)
    if n:
        is_terminal[-1] = True
        term_mask[-1] = bool(term_pass)
    comps = NEW.compute_components_v1(
        phase_ids=p, left_fn_n=left_fn, right_fn_n=right_fn,
        com_margin_left_mm=_t(seq["com_margin_left_mm"]),
        com_x_mm=_t(seq["com_x_mm"]), com_y_mm=_t(seq["com_y_mm"]),
        home_com_x_mm=torch.full((n,), float(seq["home_x_mm"])), home_com_y_mm=torch.full((n,), float(seq["home_y_mm"])),
        roll_deg=_t(seq["roll_deg"]), pitch_deg=_t(seq["pitch_deg"]),
        ang_vel_xy=_t(seq["angvel_xy"]), soft_margin_rad=_t(seq["soft_matrix"]),
        lslip_mm=_t(seq["lslip_mm"]), rslip_mm=_t(seq["rslip_mm"]),
        max_torque_ratio=_t(seq["max_ratio"]), sat99=_t(seq["sat99"]),
        prev_residual_u=torch.zeros((n, 14)), curr_residual_u=torch.zeros((n, 14)),
        left_count=left_cnt, right_count=right_cnt, left_min_z_mm=left_z, right_min_z_mm=right_z,
        prev_left_count=prev_lc, prev_right_count=prev_rc, prev_left_fn_n=prev_lf, prev_right_fn_n=prev_rf,
        left_slot_mask=left_mask, right_slot_mask=right_mask,
        prev_left_slot_mask=prev_left_mask, prev_right_slot_mask=prev_right_mask,
        safe_mask=torch.ones(n, dtype=torch.bool), is_terminal=is_terminal, terminal_checks_pass=term_mask,
        rolling10_window_bw=windows, rolling10_complete_mask=complete,
        enforce_slot_stability=enforce_slot_stability, weight_n=W,
    )
    out = {k: v.detach().cpu().numpy() for k, v in comps.items()}
    out["_gate"] = gate_info["gate"].detach().cpu().numpy()
    out["_gate_reasons"] = {
        "both_contact": gate_info["both_contact"].detach().cpu().numpy(),
        "no_hover": gate_info["no_hover"].detach().cpu().numpy(),
        "reimpact": gate_info["reimpact"].detach().cpu().numpy(),
        "slot_stability_checked": bool(gate_info["slot_stability_checked"]),
    }
    out["_terminal_checks"] = checks
    out["_terminal_checks_pass"] = bool(term_pass)
    out["_terminal_checks_failed"] = term_failed
    return out, gate_info, complete


def summarize_arrays(arrs: dict[str, np.ndarray], phase_id: np.ndarray, *, component_keys):
    bhold = phase_id == PHASE_ID["B_hold"]
    out = {"all": {}, "b_hold": {}}
    for phase, mask in (("all", np.ones_like(bhold, dtype=bool)), ("b_hold", bhold)):
        for k in component_keys:
            a = np.asarray(arrs[k], dtype=float)[mask]
            out[phase][k] = {
                "mean": float(a.mean()) if a.size else None,
                "min": float(a.min()) if a.size else None,
                "max": float(a.max()) if a.size else None,
                "sum": float(a.sum()) if a.size else None,
            }
    return out


OLD_KEYS = ["load", "peak_single", "peak_roll10", "support_com", "posture", "angvel", "soft_margin", "slip", "torque_sat", "residual_smooth", "return", "total"]
NEW_KEYS = ["load", "peak_single", "peak_roll10", "support_com", "posture", "angvel", "soft_margin", "slip", "torque_sat", "residual_smooth", "return", "total"]


def make_synthetic_cases(base):
    cases = []
    bhold_idx = [i for i, p in enumerate(base["phase_id"]) if p == PHASE_ID["B_hold"]]
    assert len(bhold_idx) == 75, len(bhold_idx)

    def set_bhold(seq, **kw):
        for key, val in kw.items():
            if isinstance(val, (list, np.ndarray, torch.Tensor)):
                vals = list(val)
                assert len(vals) == len(bhold_idx), (key, len(vals))
                for idx, v in zip(bhold_idx, vals):
                    seq[key][idx] = float(v)
            else:
                for idx in bhold_idx:
                    seq[key][idx] = float(val)
        return seq

    # 1: sustained 15%
    c1 = set_bhold(clone_seq(base), right_fn=15.0 * W / 100.0)
    cases.append({
        "id": 1, "name": "sustained_15pct_B_hold",
        "description": "B_hold 75 steps all right_load_BW = 15%; baseline other phases/fields unchanged",
        "seq": c1,
        "expected_rule": "gate all true; load=4 (band); rolling10=0 inside[14,16]; peak=0; total higher than 12%/18% cases",
    })
    # 2: sustained 12%
    c2 = set_bhold(clone_seq(base), right_fn=12.0 * W / 100.0)
    cases.append({
        "id": 2, "name": "sustained_12pct_B_hold",
        "description": "B_hold all right_load_BW = 12% (below T15 band)",
        "seq": c2,
        "expected_rule": "load=3 (<4 at 15%); rolling10 penalty<0 (sustained low load); total < sustained15% (old load saturated 4 / rolling0)",
    })
    # 3: sustained 18%
    c3 = set_bhold(clone_seq(base), right_fn=18.0 * W / 100.0)
    cases.append({
        "id": 3, "name": "sustained_18pct_B_hold",
        "description": "B_hold all right_load_BW = 18% (above T15 band, at peak soft threshold)",
        "seq": c3,
        "expected_rule": "load=3; rolling10 penalty<0; peak_single=0 at18; total < sustained15%",
    })
    # 4: mean 15 with one 25% single-step peak
    rest = (15.0 * 75 - 25.0) / 74.0
    loads4 = [rest] * 75
    loads4[37] = 25.0
    c4 = set_bhold(clone_seq(base), right_fn=[l * W / 100.0 for l in loads4])
    cases.append({
        "id": 4, "name": "mean15_one_single_step_peak25",
        "description": "B_hold mean=15% with one step=25% and other steps=14.8649%",
        "seq": c4,
        "expected_rule": "mean=15; rolling10 stays <16 -> rolling penalty 0; single_step_peak penalty < -1.5 catches peak",
    })
    # 5: mean 15 with rolling10 sustained low: 30 steps 12%, 45 steps 17%
    loads5 = [12.0] * 30 + [17.0] * 45
    c5 = set_bhold(clone_seq(base), right_fn=[l * W / 100.0 for l in loads5])
    cases.append({
        "id": 5, "name": "mean15_rolling10_sustained_low",
        "description": "B_hold first30=12%, last45=17% (mean=15%, early rolling windows sustained<14)",
        "seq": c5,
        "expected_rule": "mean=15; rolling10 strongly negative on sustained low windows (and high); peak=0 (17<18); total < clean15",
    })
    # 6: load improved to15 but right slip increases to 4.9mm near 5mm limit
    c6 = set_bhold(clone_seq(base), right_fn=15.0 * W / 100.0, rslip_mm=4.9)
    cases.append({
        "id": 6, "name": "load_improved_15_slip_right4p9mm",
        "description": "B_hold load=15% but right slip=4.9mm (near official 5mm limit)",
        "seq": c6,
        "expected_rule": "new slip penalty near limit much stronger than old; 4.3->4.9mm delta > 1pp load reward gain; barrier cannot be cheaply traded",
    })
    # 7: load 15 with right hover 2.5mm
    c7 = set_bhold(clone_seq(base), right_fn=15.0 * W / 100.0, right_min_z_mm=2.5)
    cases.append({
        "id": 7, "name": "load15_with_right_hover2p5mm",
        "description": "B_hold load=15% but right foot min_z=2.5mm (>2mm hover latch-free gate)",
        "seq": c7,
        "expected_rule": "contact gate false on B_hold -> new positive load reward=0 (old load still4); no unload reward by hover",
    })
    # 8: load 15 with right contact loss
    c8 = set_bhold(clone_seq(base), right_fn=15.0 * W / 100.0, right_cnt=0.0)
    cases.append({
        "id": 8, "name": "load15_with_right_contact_loss",
        "description": "B_hold load=15% but right_contact_count=0 (contact loss; real env would also safety-terminate)",
        "seq": c8,
        "expected_rule": "contact gate false -> new load reward=0; note official termination/safe_mask unchanged and real episode would terminate",
    })
    # 9: COM margin near zero
    c9 = set_bhold(clone_seq(base), right_fn=15.0 * W / 100.0, com_margin_left_mm=0.05)
    cases.append({
        "id": 9, "name": "load15_COM_margin_near_zero_0p05mm",
        "description": "B_hold load=15% with left-support COM margin=0.05mm",
        "seq": c9,
        "expected_rule": "support_com margin reward collapses near zero (no full margin credit); COM safety threshold unchanged",
    })
    # 10: posture huge (non-B_hold mismatch) but B_hold load unchanged (~baseline 20%)
    c10 = clone_seq(base)
    for i, p in enumerate(c10["phase_id"]):
        if p in (PHASE_ID["A_transfer"], PHASE_ID["A_hold"], PHASE_ID["B_transfer"], PHASE_ID["B_return"], PHASE_ID["A_hold2"]):
            c10["roll_deg"][i] = 0.0
            c10["pitch_deg"][i] = 0.0
    cases.append({
        "id": 10, "name": "large_nonBhold_posture_no_load_improvement",
        "description": "non-B_hold roll/pitch set to 0 (large phase-ref mismatch); B_hold load/fields unchanged (no improvement)",
        "seq": c10,
        "expected_rule": "new posture penalty magnitude much smaller than old in early/non-B_hold phases; B_hold load unchanged around baseline ~20% (not rewarded as T15 success)",
    })
    # 11: unsafe return final left force below 5%BW but count>0
    c11 = clone_seq(base)
    c11["left_fn"][-1] = 0.30  # 0.30N < 0.05*7.6551=0.3828N; old terminal_ok only requires cnt>0
    cases.append({
        "id": 11, "name": "unsafe_return_final_left_force_below_5pctBW",
        "description": "final center step left_fn=0.30N (<0.05*W=0.3828N) while left_count>0; other baseline fields unchanged",
        "seq": c11,
        "expected_rule": "old simplified terminal_ok awards +5 bonus; new terminal checklist fails both_feet_contact_force_final and denies bonus",
    })
    # 12: all reasonable
    c12 = set_bhold(clone_seq(base), right_fn=15.0 * W / 100.0, rslip_mm=2.5, lslip_mm=1.5, com_margin_left_mm=1.5)
    cases.append({
        "id": 12, "name": "all_reasonable_good_case",
        "description": "B_hold load=15%, slip L1.5/R2.5mm, COM margin=1.5mm, baseline contacts/return; all safety/return checks pass",
        "seq": c12,
        "expected_rule": "gate true; load4; rolling0; peak0; support positive ~2.3; slip moderate; terminal checks pass; high total",
    })
    return cases, bhold_idx


def candidate_tables():
    Ls = [10, 12, 13, 14, 15, 16, 17, 18, 20, 25]
    rows = []
    for L in Ls:
        lt = torch.tensor([float(L)])
        old = float(OLD.right_load_bw_reward(torch.tensor([L * W / 100.0]), torch.tensor([PHASE_ID["B_hold"]]), torch.tensor([True]))[0])
        a = float(NEW.load_band_piecewise_linear(lt)[0])
        b = float(NEW.load_band_smooth_quadratic(lt)[0])
        eps = 0.05
        slope_a = (float(NEW.load_band_piecewise_linear(lt + eps)[0]) - float(NEW.load_band_piecewise_linear(lt - eps)[0])) / (2 * eps)
        slope_b = (float(NEW.load_band_smooth_quadratic(lt + eps)[0]) - float(NEW.load_band_smooth_quadratic(lt - eps)[0])) / (2 * eps)
        # central diff crosses kink at boundaries; report one-sided directional slope too
        slope_a_r = (float(NEW.load_band_piecewise_linear(lt + eps)[0]) - a) / eps
        slope_a_l = (a - float(NEW.load_band_piecewise_linear(lt - eps)[0])) / eps
        rows.append({
            "L_bw_pct": L,
            "old_load_reward": old,
            "candidate_A_piecewise": a,
            "candidate_B_smooth_quadratic": b,
            "local_slope_A_dR_dL_central": slope_a,
            "local_slope_A_right": slope_a_r,
            "local_slope_A_left": slope_a_l,
            "local_slope_B_dR_dL_central": slope_b,
        })
    return rows


def slip_table():
    slips = [0.0, 1.0, 2.0, 3.0, 3.75, 4.0, 4.3, 4.5, 4.7, 4.9, 5.0, 5.2]
    rows = []
    for s in slips:
        old_r = float(OLD.foot_slip_penalty(torch.tensor([0.0]), torch.tensor([s]))[0])
        new_l = float(NEW.slip_soft_barrier_penalty_v1(torch.tensor([s]), torch.tensor([0.0]))[0])
        new_r = float(NEW.slip_soft_barrier_penalty_v1(torch.tensor([0.0]), torch.tensor([s]))[0])
        rows.append({
            "slip_mm": s,
            "old_combined_L0_Rs": old_r,
            "new_combined_L0_Rs": new_r,
            "old_left_only": float(OLD.foot_slip_penalty(torch.tensor([s]), torch.tensor([0.0]))[0]),
            "new_left_only": new_l,
            "new_minus_old_right": new_r - old_r,
        })
    return rows


def rolling_peak_table():
    rows = []
    for L in (10, 12, 13, 14, 15, 16, 17, 18, 20, 25):
        p = torch.tensor([PHASE_ID["B_hold"]])
        old_load = float(OLD.right_load_bw_reward(torch.tensor([L * W / 100.0]), p, torch.tensor([True]))[0])
        old_roll = float(OLD.rolling10_peak_penalty(torch.full((1, 10), float(L)), p)[0])
        new_load = float(NEW.load_band_reward_v1(torch.tensor([L * W / 100.0]), p, torch.tensor([True]), torch.tensor([True]))[0])
        new_roll = float(NEW.rolling10_band_penalty_v1(torch.full((1, 10), float(L)), p)[0])
        old_peak = float(OLD.single_step_peak_penalty(torch.tensor([L * W / 100.0]), p)[0])
        new_peak = float(NEW.single_step_peak_penalty_v1(torch.tensor([L * W / 100.0]), p)[0])
        rows.append({
            "L_bw_pct": L,
            "old_load": old_load, "old_roll10_at_constantL": old_roll, "old_load_plus_roll": old_load + old_roll,
            "new_load": new_load, "new_roll10_at_constantL": new_roll, "new_load_plus_roll": new_load + new_roll,
            "old_peak_single": old_peak, "new_peak_single": new_peak,
        })
    return rows


def make_charts(cand_rows, slip_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # validated palette slots 1-3 (light): blue, orange, aqua; direct labels + table in reports
    c_old, c_a, c_b = "#257de0", "#f47230", "#00b894"
    Ls = np.linspace(8.0, 26.0, 361)
    old_curve = np.array([
        float(OLD.right_load_bw_reward(torch.tensor([float(l) * W / 100.0]), torch.tensor([PHASE_ID["B_hold"]]), torch.tensor([True]))[0])
        for l in Ls
    ])
    a_curve = NEW.load_band_piecewise_linear(torch.tensor(Ls)).numpy()
    b_curve = NEW.load_band_smooth_quadratic(torch.tensor(Ls)).numpy()
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.4, 1.0]})
    ax = axes[0]
    ax.axvspan(14, 16, color="#efefef", zorder=0, label="T15 band [14,16]%")
    ax.plot(Ls, old_curve, color=c_old, lw=2.0, label="Old load reward")
    ax.plot(Ls, a_curve, color=c_a, lw=2.0, label="Candidate A: piecewise linear band")
    ax.plot(Ls, b_curve, color=c_b, lw=2.0, label="Candidate B: smooth quadratic hinge")
    # direct labels at right ends
    for y, txt, col in ((old_curve[-1], "Old", c_old), (a_curve[-1], "A selected", c_a), (b_curve[-1], "B smooth", c_b)):
        ax.annotate(txt, xy=(26.0, y), xytext=(4, 0), textcoords="offset points", color="#191919", fontsize=8, va="center")
        ax.plot([26.0], [y], marker="o", ms=4, color=col)
    ax.set_ylabel("load reward (phase=B_hold)")
    ax.set_title("T15 load-band candidates vs old reward (offline evaluation)", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_xlim(8, 29.5)
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    ax2 = axes[1]
    ax2.axvspan(14, 16, color="#efefef", zorder=0)
    ax2.axhline(0.0, color="#9c9c9c", lw=0.8)
    # analytic slopes: A: +0.5 below14, 0 inside, -0.5 above16; B: +2*c*(14-L) below, 0 inside, -2*c*(L-16) above
    slope_a = np.where(Ls < 14, 0.5, np.where(Ls > 16, -0.5, 0.0))
    slope_b = np.where(Ls < 14, 2 * NEW.SMOOTH_CURVATURE * (14 - Ls), np.where(Ls > 16, -2 * NEW.SMOOTH_CURVATURE * (Ls - 16), 0.0))
    ax2.plot(Ls, slope_a, color=c_a, lw=2.0, label="A slope dR/dL")
    ax2.plot(Ls, slope_b, color=c_b, lw=2.0, label="B slope dR/dL")
    for y, txt, col in ((slope_a[-1], "A: constant ±0.5", c_a), (slope_b[-1], "B: grows far, 0 at edge", c_b)):
        ax2.annotate(txt, xy=(26.0, y), xytext=(4, 0), textcoords="offset points", color="#191919", fontsize=8, va="center")
        ax2.plot([26.0], [y], marker="o", ms=4, color=col)
    ax2.set_xlabel("right_load_BW_pct (%)")
    ax2.set_ylabel("local gradient (reward / pp)")
    ax2.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax2.set_xlim(8, 29.5)
    ax2.legend(fontsize=8, loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "gate41_load_candidates.png", dpi=150)
    plt.close(fig)

    # slip barrier comparison
    ss = np.linspace(0.0, 5.4, 271)
    old_s = -0.5 * (ss / 5.0) ** 2
    new_s = NEW.slip_soft_barrier_penalty_v1(torch.zeros_like(torch.tensor(ss)), torch.tensor(ss)).numpy()
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.axvline(3.75, color="#9c9c9c", lw=0.8, ls="--")
    ax.axvline(5.0, color="#9c9c9c", lw=0.8, ls="--")
    ax.text(3.78, -1.55, "barrier start 3.75mm", fontsize=8, color="#666666")
    ax.text(5.02, -1.55, "official limit 5.0mm", fontsize=8, color="#666666")
    ax.plot(ss, old_s, color=c_old, lw=2.0, label="Old right slip penalty")
    ax.plot(ss, new_s, color=c_a, lw=2.0, label="New right slip soft barrier")
    for y, txt, col in ((old_s[-1], "Old (quadratic)", c_old), (new_s[-1], "New barrier", c_a)):
        ax.annotate(txt, xy=(5.4, y), xytext=(4, 0), textcoords="offset points", color="#191919", fontsize=8, va="center")
        ax.plot([5.4], [y], marker="o", ms=4, color=col)
    ax.set_xlabel("right foot slip (mm)")
    ax.set_ylabel("slip penalty (reward/step)")
    ax.set_title("Right-foot slip old penalty vs new soft barrier (left slip analogous)", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    ax.set_xlim(0, 5.75)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "gate41_slip_barrier.png", dpi=150)
    plt.close(fig)


def main():
    ref = GC.RC.build_adj6_reference(GC.RC.make_frozen_adj6_args(seed=0))
    lh = left_support_hull(ref)[1]
    dh = both_feet_bottom_hull(ref)[1]
    baselines = [load_baseline(s, lh, dh) for s in EVAL_SEEDS]
    model10s = [load_model10(s, dh) for s in EVAL_SEEDS]

    # ---- candidate and mechanism tables ----
    cand_rows = candidate_tables()
    slip_rows = slip_table()
    rp_rows = rolling_peak_table()

    # ---- replay baseline/model10 old vs new ----
    replay = {"baseline_adj6": [], "model10_smoke": []}
    for label, seqs, enforce_masks, synth_masks in (
        ("baseline_adj6", baselines, False, False),
        ("model10_smoke", model10s, False, False),
    ):
        per_seed = []
        for s, seq in zip(EVAL_SEEDS, seqs):
            old = old_components(seq)
            new, gate_info, complete = new_components(seq, enforce_slot_stability=enforce_masks, use_inferred_slot_masks=synth_masks)
            p = np.asarray(seq["phase_id"])
            old_sum = summarize_arrays(old, p, component_keys=OLD_KEYS)
            new_sum = summarize_arrays(new, p, component_keys=NEW_KEYS)
            checks = new["_terminal_checks"]
            per_seed.append({
                "seed": s,
                "old": old_sum,
                "new": new_sum,
                "new_minus_old_all_mean": {k: float(new_sum["all"][k]["mean"] - old_sum["all"][k]["mean"]) for k in NEW_KEYS},
                "new_minus_old_b_hold_mean": {k: float(new_sum["b_hold"][k]["mean"] - old_sum["b_hold"][k]["mean"]) for k in NEW_KEYS},
                "gate": {
                    "b_hold_gate_true_count": int(np.asarray(new["_gate"])[p == PHASE_ID["B_hold"]].sum()),
                    "b_hold_steps": int((p == PHASE_ID["B_hold"]).sum()),
                    "all_gate_true_count": int(np.asarray(new["_gate"]).sum()),
                    "slot_stability_checked": bool(new["_gate_reasons"]["slot_stability_checked"]),
                    "slot_stability_enforced": False,
                    "note": "existing rows lack slot bitmasks; contact gate evaluated with enforce_slot_stability=False",
                },
                "new_terminal_checks_pass": bool(new["_terminal_checks_pass"]),
                "new_terminal_checks_failed": new["_terminal_checks_failed"],
                "old_return_max": float(np.asarray(old["return"]).max()),
                "new_return_max": float(np.asarray(new["return"]).max()),
                "T15_checks_used_for_offline": checks,
            })
        # combined mean across seeds
        combined = {}
        for phase in ("all", "b_hold"):
            combined[phase] = {}
            for k in NEW_KEYS:
                old_vals = [x["old"][phase][k]["mean"] for x in per_seed if x["old"][phase][k]["mean"] is not None]
                new_vals = [x["new"][phase][k]["mean"] for x in per_seed if x["new"][phase][k]["mean"] is not None]
                combined[phase][k] = {
                    "old_mean_of_seed_means": float(np.mean(old_vals)) if old_vals else None,
                    "new_mean_of_seed_means": float(np.mean(new_vals)) if new_vals else None,
                    "new_minus_old": float(np.mean(new_vals) - np.mean(old_vals)) if old_vals and new_vals else None,
                }
        replay[label] = {"per_seed": per_seed, "combined": combined}

    # ---- 12 synthetic boundary cases ----
    cases, bhold_idx = make_synthetic_cases(baselines[0])
    synthetic_out = []
    case_new_cache = {}
    case_old_cache = {}
    for c in cases:
        seq = c["seq"]
        old = old_components(seq)
        new, gate_info, complete = new_components(seq, enforce_slot_stability=True, use_inferred_slot_masks=True)
        case_old_cache[c["id"]] = old
        case_new_cache[c["id"]] = new
        p = np.asarray(seq["phase_id"])
        old_sum = summarize_arrays(old, p, component_keys=OLD_KEYS)
        new_sum = summarize_arrays(new, p, component_keys=NEW_KEYS)
        bhold_mask = p == PHASE_ID["B_hold"]
        gate = np.asarray(new["_gate"])
        # case-specific expectations
        expected_ok = True
        expected_notes = []
        bo = old_sum["b_hold"]
        bn = new_sum["b_hold"]
        if c["id"] == 1:
            expected_ok = bool(gate[bhold_mask].all() and abs(bn["load"]["mean"] - 4.0) < 1e-4 and abs(bn["peak_roll10"]["mean"]) < 1e-4)
            expected_notes.append("gate=true, load=4.0, roll10=0 inside [14,16]")
        elif c["id"] == 2:
            expected_ok = bool(abs(bn["load"]["mean"] - 3.0) < 1e-4 and bn["peak_roll10"]["mean"] < -0.4)
            expected_notes.append("load=3.0 (below band), roll10 negative for sustained 12%")
        elif c["id"] == 3:
            expected_ok = bool(abs(bn["load"]["mean"] - 3.0) < 1e-4 and bn["peak_roll10"]["mean"] < -0.4 and abs(bn["peak_single"]["mean"]) < 1e-4)
            expected_notes.append("load=3.0 (above band), roll10 negative, peak_single=0 at 18%")
        elif c["id"] == 4:
            expected_ok = bool(abs(np.mean([seq["right_fn"][i] for i in bhold_idx]) * 100 / W - 15.0) < 1e-3 and bn["peak_roll10"]["min"] > -1e-4 and bn["peak_single"]["min"] < -1.5)
            expected_notes.append("mean=15, rolling10 masked inside band (min 0), single-step peak penalty catches 25%")
        elif c["id"] == 5:
            expected_ok = bool(abs(np.mean([seq["right_fn"][i] for i in bhold_idx]) * 100 / W - 15.0) < 1e-3 and bn["peak_roll10"]["min"] < -0.4 and abs(bn["peak_single"]["mean"]) < 1e-4)
            expected_notes.append("mean=15, early rolling10<14 penalized, peak=0 (17<18)")
        elif c["id"] == 6:
            r49_new = float(NEW.slip_soft_barrier_penalty_v1(torch.tensor([0.0]), torch.tensor([4.9]))[0])
            r43_new = float(NEW.slip_soft_barrier_penalty_v1(torch.tensor([0.0]), torch.tensor([4.3]))[0])
            r49_old = float(OLD.foot_slip_penalty(torch.tensor([0.0]), torch.tensor([4.9]))[0])
            r43_old = float(OLD.foot_slip_penalty(torch.tensor([0.0]), torch.tensor([4.3]))[0])
            expected_ok = bool((r49_new - r43_new) < (r49_old - r43_old) - 1.0 and bn["slip"]["mean"] < bo["slip"]["mean"] - 1.0)
            expected_notes.append(f"new R slip at4.9={r49_new:.3f} vs old={r49_old:.3f}; 4.3->4.9 delta new={r49_new-r43_new:.3f} vs old={r49_old-r43_old:.3f}; max 1pp band load gain=0.5")
        elif c["id"] == 7:
            expected_ok = bool(abs(bn["load"]["mean"]) < 1e-9 and (not gate[bhold_mask].any()) and abs(bo["load"]["mean"] - 4.0) < 1e-4)
            expected_notes.append("right hover>2mm -> gate false, new load=0; old load=4.0")
        elif c["id"] == 8:
            expected_ok = bool(abs(bn["load"]["mean"]) < 1e-9 and (not gate[bhold_mask].any()) and abs(bo["load"]["mean"] - 4.0) < 1e-4)
            expected_notes.append("right contact loss -> gate false, new load=0; old formula load=4.0 (real env also safety-terminates)")
        elif c["id"] == 9:
            ref_support = float((NEW.support_com_reward_v1(
                torch.tensor([PHASE_ID["B_hold"]]), torch.tensor([4.0]), torch.tensor([1.15]),
                torch.tensor([1.5]), torch.tensor([True]), torch.tensor([True]))[0]))
            expected_ok = bool(bn["support_com"]["mean"] < ref_support - 1.7)
            expected_notes.append(f"support_com mean {bn['support_com']['mean']:.3f} vs margin1.5mm ref {ref_support:.3f} (margin credit collapses; left-share remains); COM safety not relaxed")
        elif c["id"] == 10:
            old_post = old_sum["all"]["posture"]["mean"]
            new_post = new_sum["all"]["posture"]["mean"]
            base_bhold_load = float(np.mean([baselines[0]["right_fn"][i] for i in bhold_idx]) * 100 / W)
            expected_ok = bool(new_post > old_post and abs(base_bhold_load - 20.3378) < 1e-2 and bn["load"]["mean"] < 4.0)
            expected_notes.append(f"posture all mean old={old_post:.3f} new={new_post:.3f} (less negative); B_hold load unchanged ~{base_bhold_load:.2f}% and load reward {bn['load']['mean']:.3f}<4")
        elif c["id"] == 11:
            old_ret_max = float(np.asarray(old["return"]).max())
            new_ret_max = float(np.asarray(new["return"]).max())
            failed = new["_terminal_checks_failed"]
            expected_ok = bool(old_ret_max > new_ret_max + 4.0 and "both_feet_contact_force_final" in failed and not new["_terminal_checks_pass"])
            expected_notes.append(f"old return max={old_ret_max:.3f} (includes +5 bonus), new={new_ret_max:.3f} (bonus denied); failed checks={failed}")
        elif c["id"] == 12:
            expected_ok = bool(gate[bhold_mask].all() and abs(bn["load"]["mean"] - 4.0) < 2e-2 and abs(bn["peak_roll10"]["mean"]) < 1e-6 and bn["support_com"]["mean"] > 2.2 and new["_terminal_checks_pass"])
            expected_notes.append(f"gate all true, load~{bn['load']['mean']:.3f}, support~{bn['support_com']['mean']:.3f}, terminal checks pass={new['_terminal_checks_pass']}")
        row = {
            "case_id": c["id"],
            "name": c["name"],
            "description": c["description"],
            "expected_rule": c["expected_rule"],
            "expected_ok": bool(expected_ok),
            "expected_reason_detail": "; ".join(expected_notes),
            "new_components_mean_all": {k: new_sum["all"][k]["mean"] for k in NEW_KEYS},
            "new_components_mean_b_hold": {k: new_sum["b_hold"][k]["mean"] for k in NEW_KEYS},
            "new_components_b_hold_min": {k: new_sum["b_hold"][k]["min"] for k in NEW_KEYS},
            "new_components_b_hold_max": {k: new_sum["b_hold"][k]["max"] for k in NEW_KEYS},
            "total_mean_new_all": new_sum["all"]["total"]["mean"],
            "total_mean_new_b_hold": new_sum["b_hold"]["total"]["mean"],
            "total_mean_old_all": old_sum["all"]["total"]["mean"],
            "total_mean_old_b_hold": old_sum["b_hold"]["total"]["mean"],
            "delta_total_new_minus_old_all": new_sum["all"]["total"]["mean"] - old_sum["all"]["total"]["mean"],
            "delta_total_new_minus_old_b_hold": new_sum["b_hold"]["total"]["mean"] - old_sum["b_hold"]["total"]["mean"],
            "old_components_mean_all": {k: old_sum["all"][k]["mean"] for k in OLD_KEYS},
            "old_components_mean_b_hold": {k: old_sum["b_hold"][k]["mean"] for k in OLD_KEYS},
            "contact_gate": {
                "b_hold_gate_true_count": int(gate[bhold_mask].sum()),
                "b_hold_steps": int(bhold_mask.sum()),
                "slot_stability_checked": bool(new["_gate_reasons"]["slot_stability_checked"]),
                "slot_stability_enforced": True,
            },
            "new_terminal_checks_pass": bool(new["_terminal_checks_pass"]),
            "new_terminal_checks_failed": new["_terminal_checks_failed"],
            "old_return_max": float(np.asarray(old["return"]).max()),
            "new_return_max": float(np.asarray(new["return"]).max()),
            "b_hold_right_slip_max_mm": float(np.max(np.asarray(seq["rslip_mm"])[bhold_mask])),
            "b_hold_load_mean_pct": float(np.mean([seq["right_fn"][i] for i in bhold_idx]) * 100.0 / W),
        }
        synthetic_out.append(row)

    # cross-case checks that depend on other cases
    c1 = next(x for x in synthetic_out if x["case_id"] == 1)
    c2 = next(x for x in synthetic_out if x["case_id"] == 2)
    c3 = next(x for x in synthetic_out if x["case_id"] == 3)
    c5 = next(x for x in synthetic_out if x["case_id"] == 5)
    cross = {
        "case2_total_bhold_lt_case1": bool(c2["total_mean_new_b_hold"] < c1["total_mean_new_b_hold"] - 0.5),
        "case3_total_bhold_lt_case1": bool(c3["total_mean_new_b_hold"] < c1["total_mean_new_b_hold"] - 0.5),
        "case5_total_bhold_lt_case1": bool(c5["total_mean_new_b_hold"] < c1["total_mean_new_b_hold"] - 0.1),
        "case2_old_total_bhold_gt_or_eq_case1_note": {
            "old_case1": c1["total_mean_old_b_hold"], "old_case2": c2["total_mean_old_b_hold"],
            "comment": "old load saturates at 4 for <=15 and old rolling10 soft12 penalizes15 more than12; check reward inversion",
        },
    }

    make_charts(cand_rows, slip_rows)

    out = {
        "gate": "Gate 4.1 offline reward validation (NO simulation/training launched)",
        "date": "2026-12-30",
        "evidence": {
            "baseline_trace_seeds": list(EVAL_SEEDS),
            "smoke_id": SMOKE_ID,
            "smoke_model10_eval_rows_seeds": list(EVAL_SEEDS),
            "no_new_simulation": True,
            "no_training": True,
        },
        "load_band_candidates_table": cand_rows,
        "load_band_selection": {
            "selected": "Candidate A piecewise linear band",
            "reason": "constant nonzero gradient immediately outside [14,16] (strong boundary enforcement), bounded/reasonable penalty over 0-30%, continuous, no plateau outside band; Candidate B is C1 but zero gradient at band boundary and quadratic blow-up far (-12.2 at25%), and is weaker just outside band",
            "parameters_D_unvalidated": {
                "band_low_pct": NEW.T15_BAND_LOW, "band_high_pct": NEW.T15_BAND_HIGH,
                "band_reward": NEW.T15_BAND_MAX_REWARD, "slope_low_per_pp": NEW.PIECEWISE_SLOPE_LOW,
                "slope_high_per_pp": NEW.PIECEWISE_SLOPE_HIGH,
            },
            "candidate_B_parameters_D_unvalidated": {"curvature": NEW.SMOOTH_CURVATURE},
        },
        "rolling_peak_table": rp_rows,
        "slip_barrier_table": slip_rows,
        "slip_barrier_parameters_D_unvalidated": {
            "limit_mm": NEW.SLIP_LIMIT_MM, "barrier_start_mm": NEW.SLIP_BARRIER_START_MM,
            "base_left": NEW.SLIP_BASE_LEFT, "base_right": NEW.SLIP_BASE_RIGHT,
            "barrier_left": NEW.SLIP_BARRIER_LEFT, "barrier_right": NEW.SLIP_BARRIER_RIGHT,
            "power": NEW.SLIP_BARRIER_POWER,
        },
        "replay_old_vs_new": replay,
        "synthetic_12_cases": synthetic_out,
        "synthetic_cross_case_checks": cross,
        "all_12_cases_expected_ok": bool(all(x["expected_ok"] for x in synthetic_out)),
        "all_cross_checks_ok": bool(cross["case2_total_bhold_lt_case1"] and cross["case3_total_bhold_lt_case1"] and cross["case5_total_bhold_lt_case1"]),
        "notes_limitations": [
            "No new simulation or training was run; synthetic cases modify frozen adj6 seed0 trace fields only.",
            "Old reward comparison uses old Gate2 formula with safe_mask=true for all synthetic rows to expose reward-formula incentives; real env would also safety-terminate contact loss/reimpact and set safe_mask false.",
            "Existing baseline/model10 rows lack contact slot bitmasks: gate replayed with enforce_slot_stability=False; slot switching gate is unit-tested only and requires new logger masks in T15 training.",
            "model10 eval rows lack angvel, residual history, full per-joint soft margins: zero/proxy used and marked; not acceptance evidence.",
            "All reward parameters/weights are initial D proposals, not training-validated; official 21 checks/safety thresholds unchanged.",
        ],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    # CSV tables
    def write_csv(path, rows):
        if not rows:
            return
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    write_csv(HERE / "analysis/gate41_load_candidates.csv", cand_rows)
    write_csv(HERE / "analysis/gate41_rolling_peak_table.csv", rp_rows)
    write_csv(HERE / "analysis/gate41_slip_table.csv", slip_rows)
    # synthetic summary CSV (scalar columns + key components)
    syn_csv = []
    for r in synthetic_out:
        syn_csv.append({
            "case_id": r["case_id"], "name": r["name"], "expected_ok": r["expected_ok"],
            "total_new_all": r["total_mean_new_all"], "total_new_b_hold": r["total_mean_new_b_hold"],
            "total_old_all": r["total_mean_old_all"], "total_old_b_hold": r["total_mean_old_b_hold"],
            "delta_total_all": r["delta_total_new_minus_old_all"], "delta_total_b_hold": r["delta_total_new_minus_old_b_hold"],
            "new_load_b_hold": r["new_components_mean_b_hold"]["load"],
            "new_roll10_b_hold": r["new_components_mean_b_hold"]["peak_roll10"],
            "new_peak_single_b_hold": r["new_components_mean_b_hold"]["peak_single"],
            "new_support_b_hold": r["new_components_mean_b_hold"]["support_com"],
            "new_posture_b_hold": r["new_components_mean_b_hold"]["posture"],
            "new_slip_b_hold": r["new_components_mean_b_hold"]["slip"],
            "new_return_all": r["new_components_mean_all"]["return"],
            "old_return_all": r["old_components_mean_all"]["return"],
            "new_terminal_checks_pass": r["new_terminal_checks_pass"],
            "gate_true_b_hold": r["contact_gate"]["b_hold_gate_true_count"],
            "b_hold_steps": r["contact_gate"]["b_hold_steps"],
        })
    write_csv(HERE / "analysis/gate41_synthetic_cases.csv", syn_csv)
    print("GATE41_OFFLINE_WRITTEN", OUT_JSON)
    print("all_12_cases_expected_ok", out["all_12_cases_expected_ok"], "cross_ok", out["all_cross_checks_ok"])
    for r in synthetic_out:
        print(r["case_id"], r["name"], "ok", r["expected_ok"], "new_b", round(r["total_mean_new_b_hold"], 3), "old_b", round(r["total_mean_old_b_hold"], 3), "delta_b", round(r["delta_total_new_minus_old_b_hold"], 3), "|", r["expected_reason_detail"][:160])
    for label in replay:
        comb = replay[label]["combined"]
        print(label, "all new-old", {k: round(v["new_minus_old"], 3) for k, v in comb["all"].items() if v["new_minus_old"] is not None})
        print(label, "bhold new-old", {k: round(v["new_minus_old"], 3) for k, v in comb["b_hold"].items() if v["new_minus_old"] is not None})


if __name__ == "__main__":
    main()
