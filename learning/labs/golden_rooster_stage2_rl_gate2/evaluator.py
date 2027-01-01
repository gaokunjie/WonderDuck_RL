#!/usr/bin/env python3
"""Gate 2 independent evaluator interface.

Calls the original 21 checks (thresholds unchanged, old hold_right_load check
uses feet-share exactly as the frozen baseline did) and separately reports the
formal L-M1b right_load_BW metrics and safety diagnostics. It never modifies
checks or thresholds and does not launch any simulation/training.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

WEIGHT_N_DEFAULT = 7.6551
OFFICIAL_21_CHECK_NAMES = (
    "hold_right_load_lt_50pct_bw",
    "hold_left_is_primary_support_gt_50pct",
    "hold_right_foot_in_contact_light",
    "hold_com_margin_mean_ge_1p0mm",
    "hold_com_margin_min_ge_0mm",
    "left_hip_roll_soft_margin_ge_0p03rad",
    "all_joint_soft_margin_ge_0p03rad",
    "all_joint_soft_margin_ge_0p03rad_whole_run",
    "max_torque_ratio_le_0p30",
    "max_slip_le_5mm",
    "no_other_body_ground_contact",
    "no_self_collision_sensor",
    "no_nan_or_nonfinite",
    "max_tilt_le_35deg",
    "no_actuator_saturation_99",
    "min_physical_margin_gt_0",
    "return_center_y_residual_le_2mm",
    "return_center_x_residual_le_2mm",
    "return_center_roll_le_3deg",
    "return_center_pitch_le_3deg",
    "return_center_both_feet_contact",
)
REIMPACT_FORCE_FRACTION = 0.05
HOVER_Z_MM = 2.0


def _get(row: dict[str, Any], *names: str, default: float | None = None) -> float | None:
    for n in names:
        if n in row and row[n] not in ("", None):
            v = row[n]
            if isinstance(v, str):
                vl = v.strip().lower()
                if vl in ("true", "false"):
                    return 1.0 if vl == "true" else 0.0
                try:
                    return float(v)
                except ValueError:
                    return None if default is None else default
            try:
                return float(v)
            except Exception:
                return None if default is None else default
    return default


def _normalize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        phase = r.get("phase")
        if phase is None:
            raise KeyError(f"row {i} missing phase")
        out.append(
            {
                "step": int(_get(r, "step", default=i + 1) or (i + 1)),
                "phase": str(phase),
                "com_x_mm": _get(r, "com_x_mm"),
                "com_y_mm": _get(r, "com_y_mm"),
                "roll_deg": _get(r, "roll_deg", "roll"),
                "pitch_deg": _get(r, "pitch_deg", "pitch"),
                "tilt_deg": _get(r, "tilt_deg", "tilt"),
                "left_fn": _get(r, "left_fn_n", "left_fn"),
                "right_fn": _get(r, "right_fn_n", "right_fn"),
                "left_cnt": _get(r, "left_contact_count", "left_cnt"),
                "right_cnt": _get(r, "right_contact_count", "right_cnt"),
                "com_margin_left_mm": _get(r, "com_margin_left_mm", "com_margin_left"),
                "right_share_pct": _get(r, "right_share_pct"),
                "right_z_mm": _get(r, "right_min_z_mm", "right_z_mm"),
                "left_z_mm": _get(r, "left_min_z_mm", "left_z_mm"),
                "soft_min": _get(r, "soft_min_rad", "soft_min"),
                "left_hip_roll_soft": _get(r, "left_hip_roll_soft_rad", "left_hip_roll_soft"),
                "phys_min": _get(r, "phys_min_rad", "phys_min"),
                "max_ratio": _get(r, "max_torque_ratio", "max_ratio", "ratio"),
                "sat99": _get(r, "sat99_count", "sat99"),
                "other_cnt": _get(r, "other_contact_count", "other_cnt"),
                "self_found": _get(r, "self_collision_found", "self_found"),
                "lslip": _get(r, "lslip_mm", "lslip"),
                "rslip": _get(r, "rslip_mm", "rslip"),
                "finite": _get(r, "finite"),
            }
        )
    return out


def _official_21(rows: list[dict[str, Any]], *, weight_n: float, init_x: float, init_y: float) -> dict[str, bool]:
    hold = [r for r in rows if r["phase"] in ("B_hold", "hold")]
    center = [r for r in rows if r["phase"] == "center"]
    if not hold:
        raise ValueError("no B_hold rows")
    end = center[-1] if center else rows[-1]

    def share(r):
        if r["right_share_pct"] is not None:
            return r["right_share_pct"]
        return round(100.0 * r["right_fn"] / max(r["left_fn"] + r["right_fn"], 1e-9), 2)

    right_share_mean = float(np.mean([share(r) for r in hold]))
    right_cnt_min = min(r["right_cnt"] for r in hold)
    right_fn_mean = float(np.mean([r["right_fn"] for r in hold]))
    margin_mean = float(np.mean([r["com_margin_left_mm"] for r in hold]))
    margin_min = float(min(r["com_margin_left_mm"] for r in hold))
    lhr_soft_min = float(min(r["left_hip_roll_soft"] for r in hold))
    soft_hold_min = float(min(r["soft_min"] for r in hold))
    soft_all_min = float(min(r["soft_min"] for r in rows))
    checks = {
        "hold_right_load_lt_50pct_bw": right_share_mean < 50.0,
        "hold_left_is_primary_support_gt_50pct": (100.0 - right_share_mean) > 50.0,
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
        "no_nan_or_nonfinite": all(r["finite"] == 1.0 for r in rows),
        "max_tilt_le_35deg": max(r["tilt_deg"] for r in rows) <= 35.0,
        "no_actuator_saturation_99": all(r["sat99"] == 0.0 for r in rows),
        "min_physical_margin_gt_0": min(r["phys_min"] for r in rows) > 0.0,
        "return_center_y_residual_le_2mm": abs(end["com_y_mm"] - init_y) <= 2.0,
        "return_center_x_residual_le_2mm": abs(end["com_x_mm"] - init_x) <= 2.0,
        "return_center_roll_le_3deg": abs(end["roll_deg"]) <= 3.0,
        "return_center_pitch_le_3deg": abs(end["pitch_deg"]) <= 3.0,
        "return_center_both_feet_contact": (
            end["left_fn"] > max(0.05 * weight_n, 1e-6)
            and end["right_fn"] > max(0.05 * weight_n, 1e-6)
            and end["left_cnt"] > 0
            and end["right_cnt"] > 0
        ),
    }
    return {k: bool(v) for k, v in checks.items()}


def _summary_stats(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=float)
    return {
        "mean": float(np.mean(a)),
        "min": float(np.min(a)),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
    }


def evaluate_rows(
    rows: list[dict[str, Any]],
    *,
    weight_n: float = WEIGHT_N_DEFAULT,
    initial_com_xy_mm: tuple[float, float] | None = None,
    max_steps: int = 780,
) -> dict[str, Any]:
    """Evaluate independent metrics and original 21 checks from per-step rows."""
    if not rows:
        raise ValueError("rows empty")
    nr = _normalize_rows(rows)
    # initial COM: explicit > row-provided init fields > first row fallback
    if initial_com_xy_mm is not None:
        init_x, init_y = float(initial_com_xy_mm[0]), float(initial_com_xy_mm[1])
    else:
        raw0 = rows[0]
        ix = _get(raw0, "init_com_x_mm")
        iy = _get(raw0, "init_com_y_mm")
        if ix is None or iy is None:
            # fallback: use first non-center row's COM (documented; caller should pass initial)
            ix, iy = nr[0]["com_x_mm"], nr[0]["com_y_mm"]
        init_x, init_y = float(ix), float(iy)

    hold = [r for r in nr if r["phase"] in ("B_hold", "hold")]
    center = [r for r in nr if r["phase"] == "center"]
    if not hold:
        raise ValueError("no B_hold rows")
    L = [100.0 * r["right_fn"] / float(weight_n) for r in nr]
    hold_idx = [i for i, r in enumerate(nr) if r["phase"] in ("B_hold", "hold")]
    Lhold = [L[i] for i in hold_idx]
    share_feet = [100.0 * r["right_fn"] / max(r["left_fn"] + r["right_fn"], 1e-9) for r in nr]
    share_hold = [share_feet[i] for i in hold_idx]
    peak_i = int(np.argmax(Lhold))
    windows = [float(np.mean(Lhold[j : j + 10])) for j in range(0, len(Lhold) - 10 + 1, 1)]
    roll_peak = max(windows) if windows else None

    # Contact/reimpact/hover events
    right_missing = [r["right_cnt"] <= 0 for r in nr]
    left_missing = [r["left_cnt"] <= 0 for r in nr]

    def reimpact_events(idx_list):
        ev = []
        for k in range(len(idx_list)):
            i = idx_list[k]
            if k == 0:
                continue
            j = idx_list[k - 1]
            if j != i - 1:
                continue
            if (nr[j]["left_cnt"] <= 0 and nr[i]["left_cnt"] > 0) or (
                nr[j]["right_cnt"] <= 0 and nr[i]["right_cnt"] > 0
            ):
                ev.append(nr[i]["step"])
            elif (nr[j]["left_fn"] <= 1e-6 and nr[i]["left_fn"] > REIMPACT_FORCE_FRACTION * weight_n) or (
                nr[j]["right_fn"] <= 1e-6 and nr[i]["right_fn"] > REIMPACT_FORCE_FRACTION * weight_n
            ):
                ev.append(nr[i]["step"])
        return ev

    reimpact_all = reimpact_events(list(range(len(nr))))
    reimpact_hold = reimpact_events(hold_idx)
    end = center[-1] if center else nr[-1]
    official = _official_21(nr, weight_n=weight_n, init_x=init_x, init_y=init_y)
    hold_mask = {id(r) for r in hold}
    hold_reimpact_n = len(reimpact_hold)
    out = {
        "step_count": len(nr),
        "expected_steps": int(max_steps),
        "step_count_matches_expected": len(nr) == int(max_steps),
        "official_21": official,
        "pass_21": bool(all(official.values())),
        "original_check_note": "hold_right_load_lt_50pct_bw kept original feet-share implementation; formal target uses right_load_BW below.",
        "right_load_bw": {
            "mean": _summary_stats(Lhold)["mean"],
            "min": _summary_stats(Lhold)["min"],
            "median": _summary_stats(Lhold)["median"],
            "p95": _summary_stats(Lhold)["p95"],
            "max": _summary_stats(Lhold)["max"],
            "single_step_peak": float(max(Lhold)),
            "peak_step": int(nr[hold_idx[peak_i]]["step"]),
            "rolling10_peak": roll_peak,
            "rolling10_window_count": len(windows),
            "steps_gt10": int(sum(1 for v in Lhold if v > 10.0)),
            "steps_gt12": int(sum(1 for v in Lhold if v > 12.0)),
            "steps_gt15": int(sum(1 for v in Lhold if v > 15.0)),
            "steps_gt20": int(sum(1 for v in Lhold if v > 20.0)),
            "aux_right_share_feet_mean": float(np.mean(share_hold)),
            "aux_right_share_feet_peak": float(max(share_hold)),
        },
        "contact_loss": {
            "right_missing_steps_whole": int(sum(right_missing)),
            "left_missing_steps_whole": int(sum(left_missing)),
            "right_missing_steps_hold": int(sum(right_missing[i] for i in hold_idx)),
            "left_missing_steps_hold": int(sum(left_missing[i] for i in hold_idx)),
            "any_loss_whole": bool(any(right_missing) or any(left_missing)),
        },
        "hover": {
            "right_hover_steps_z_gt_2mm_whole": int(sum(1 for r in nr if r["right_z_mm"] > HOVER_Z_MM)),
            "left_hover_steps_z_gt_2mm_whole": int(sum(1 for r in nr if r["left_z_mm"] > HOVER_Z_MM)),
            "right_hover_steps_hold": int(sum(1 for i in hold_idx if nr[i]["right_z_mm"] > HOVER_Z_MM)),
            "left_hover_steps_hold": int(sum(1 for i in hold_idx if nr[i]["left_z_mm"] > HOVER_Z_MM)),
            "max_right_z_mm": float(max(r["right_z_mm"] for r in nr)),
            "max_left_z_mm": float(max(r["left_z_mm"] for r in nr)),
        },
        "reimpact": {
            "count_whole": len(reimpact_all),
            "steps_whole": reimpact_all[:100],
            "count_hold": hold_reimpact_n,
            "steps_hold": reimpact_hold[:100],
        },
        "com_margin": {
            "hold_mean_mm": float(np.mean([r["com_margin_left_mm"] for r in hold])),
            "hold_min_mm": float(min(r["com_margin_left_mm"] for r in hold)),
            "hold_max_mm": float(max(r["com_margin_left_mm"] for r in hold)),
            "definition": "B_hold left-foot support polygon margin; other phases not treated as left-only",
        },
        "slip": {
            "left_max_mm": float(max(r["lslip"] for r in nr)),
            "right_max_mm": float(max(r["rslip"] for r in nr)),
            "official_threshold_mm": 5.0,
        },
        "soft_margin": {
            "hold_min_rad": float(min(r["soft_min"] for r in hold)),
            "whole_min_rad": float(min(r["soft_min"] for r in nr)),
            "hold_left_hip_roll_min_rad": float(min(r["left_hip_roll_soft"] for r in hold)),
            "official_threshold_rad": 0.03,
            "definition": "actual joint position vs soft_joint_pos_limits (factor 0.9), not target clip",
        },
        "torque_and_saturation": {
            "max_torque_ratio": float(max(r["max_ratio"] for r in nr)),
            "max_sat99_count": float(max(r["sat99"] for r in nr)),
            "sat99_steps": int(sum(1 for r in nr if r["sat99"] > 0)),
            "threshold_ratio": 0.30,
        },
        "return_error": {
            "end_com_x_mm": float(end["com_x_mm"]),
            "end_com_y_mm": float(end["com_y_mm"]),
            "x_residual_mm": float(end["com_x_mm"] - init_x),
            "y_residual_mm": float(end["com_y_mm"] - init_y),
            "end_roll_deg": float(end["roll_deg"]),
            "end_pitch_deg": float(end["pitch_deg"]),
            "end_left_fn_n": float(end["left_fn"]),
            "end_right_fn_n": float(end["right_fn"]),
            "end_left_cnt": float(end["left_cnt"]),
            "end_right_cnt": float(end["right_cnt"]),
            "initial_com_xy_mm": [init_x, init_y],
        },
    }
    return out


def evaluate_csv(path: Path | str, **kwargs) -> dict[str, Any]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return evaluate_rows(rows, **kwargs)


__all__ = [
    "WEIGHT_N_DEFAULT",
    "OFFICIAL_21_CHECK_NAMES",
    "evaluate_rows",
    "evaluate_csv",
]
