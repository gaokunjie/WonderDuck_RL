#!/usr/bin/env python3
"""Gate 2 independent termination conditions (Phase 1 both-feet contact only).

All thresholds mirror the original frozen/21-check safety thresholds and are
NOT relaxed. ``soft_margin`` is evaluated on actual joint positions; the
frozen 0.02 target clip is a command-side constraint (see safety audit).
Phase 2 intentional right-foot lift-off is explicitly NOT implemented.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from observations import PHASE_ID, NUM_PHASES

MAX_STEPS_DEFAULT = 780
TILT_LIMIT_DEG = 35.0
SOFT_MARGIN_MIN_RAD = 0.03
PHYSICAL_MARGIN_MIN = 0.0
B_HOLD_COM_MARGIN_MIN_MM = 0.0
TORQUE_RATIO_MAX = 0.30
SAT99_MAX = 0
SLIP_MAX_MM = 5.0
REIMPACT_FORCE_FRACTION = 0.05
WEIGHT_N_DEFAULT = 7.6551

NONFINITE_STATE_KEYS = (
    "joint_pos", "joint_vel", "com", "rpy_deg", "ang_vel_b", "root_pos", "root_quat",
    "com_vel_fd", "left_fn", "right_fn", "left_count", "right_count",
    "joint_min_margin", "soft_min_margin", "com_margin_left_mm", "tilt_deg",
    "actuator_max_ratio", "actuator_sat99", "lslip_mm", "rslip_mm",
    "other_count", "self_collision_found",
)

SAFETY_REASON_NAMES = (
    "tilt_gt_35deg",
    "non_foot_body_ground_contact",
    "self_collision",
    "unexpected_contact_loss",
    "reimpact",
    "physical_joint_limit_violation",
    "soft_margin_lt_0p03rad",
    "b_hold_left_com_margin_lt_0mm",
    "nonfinite_state",
    "torque_ratio_gt_0p30",
    "saturation_99",
    "slip_gt_5mm",
)


def _phase_ids(phase_ids: Any, device=None) -> torch.Tensor:
    if isinstance(phase_ids, str):
        return torch.tensor([PHASE_ID[phase_ids]], dtype=torch.long, device=device)
    if isinstance(phase_ids, (list, tuple)) and phase_ids and isinstance(phase_ids[0], str):
        return torch.tensor([PHASE_ID[p] for p in phase_ids], dtype=torch.long, device=device)
    p = torch.as_tensor(phase_ids, dtype=torch.long, device=device)
    return p.reshape(-1)


def _batch_from_measure(measure: dict[str, Any], key: str, n: int, device) -> torch.Tensor:
    if key not in measure:
        raise KeyError(f"measurement missing required termination key: {key}")
    v = measure[key]
    t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
    t = t.to(device=device)
    if not t.is_floating_point():
        t = t.float()
    if t.ndim == 0:
        t = t.reshape(1).expand(n)
    elif t.ndim == 1:
        if t.numel() == 1 and n > 1:
            t = t.expand(n)
        elif t.numel() != n:
            raise ValueError(f"{key} numel {t.numel()} != {n}")
    elif t.ndim == 2:
        # allow per-joint soft margin (N,J): caller should aggregate; keep as is for alpha? handled below
        if t.shape[0] == 1 and n > 1:
            t = t.expand(n, -1)
        if t.shape[0] != n:
            raise ValueError(f"{key} batch {t.shape[0]} != {n}")
    else:
        raise ValueError(f"unsupported shape for {key}: {tuple(t.shape)}")
    return t.float()


def _first_key(measure: dict[str, Any], names: tuple[str, ...]) -> str:
    for k in names:
        if k in measure:
            return k
    raise KeyError(f"none of termination keys {names} present")


def evaluate_terminations(
    measure: dict[str, Any],
    *,
    phase_ids: Any,
    step: int,
    prev_measure: dict[str, Any] | None = None,
    weight_n: float = WEIGHT_N_DEFAULT,
    max_steps: int = MAX_STEPS_DEFAULT,
    phase1_both_feet_contact: bool = True,
) -> dict[str, Any]:
    """Evaluate all Gate 2 safety termination conditions for a batch.

    Returns:
      safety: dict reason -> bool tensor (N,)
      safety_terminated: bool tensor (N,) = any safety reason
      time_out: bool tensor (N,) = (step >= max_steps)
      done: safety_terminated | time_out
      reasons: list[list[str]] per env
    """
    p = _phase_ids(phase_ids)
    n = p.numel()
    device = p.device

    # Tilt: use tilt_deg if supplied else compute from rpy_deg (same formula as Gate1 metrics)
    if "tilt_deg" in measure:
        tilt = _batch_from_measure(measure, "tilt_deg", n, device)
    else:
        rpy = _batch_from_measure(measure, "rpy_deg", n, device)
        roll = torch.deg2rad(rpy[:, 0])
        pitch = torch.deg2rad(rpy[:, 1])
        tilt = torch.rad2deg(torch.acos(torch.clamp(torch.cos(roll) * torch.cos(pitch), -1.0, 1.0)))

    other = _batch_from_measure(measure, _first_key(measure, ("other_count", "other_cnt")), n, device)
    selfc = _batch_from_measure(measure, _first_key(measure, ("self_collision_found", "self_found")), n, device)
    lc = _batch_from_measure(measure, _first_key(measure, ("left_count", "left_cnt")), n, device)
    rc = _batch_from_measure(measure, _first_key(measure, ("right_count", "right_cnt")), n, device)
    lfn = _batch_from_measure(measure, _first_key(measure, ("left_fn", "left_fn_n")), n, device)
    rfn = _batch_from_measure(measure, _first_key(measure, ("right_fn", "right_fn_n")), n, device)
    phys = _batch_from_measure(measure, _first_key(measure, ("joint_min_margin", "phys_min")), n, device)
    soft_raw = _batch_from_measure(measure, _first_key(measure, ("soft_min_margin", "soft_min")), n, device)
    if soft_raw.ndim == 2:
        soft = soft_raw.min(dim=1).values
    else:
        soft = soft_raw
    margin_left = _batch_from_measure(measure, _first_key(measure, ("com_margin_left_mm", "com_margin_left")), n, device)
    ratio = _batch_from_measure(measure, _first_key(measure, ("actuator_max_ratio", "max_ratio")), n, device)
    sat = _batch_from_measure(measure, _first_key(measure, ("actuator_sat99", "sat99")), n, device)
    lslip = _batch_from_measure(measure, _first_key(measure, ("lslip_mm", "lslip")), n, device)
    rslip = _batch_from_measure(measure, _first_key(measure, ("rslip_mm", "rslip")), n, device)

    tilt_fail = tilt > TILT_LIMIT_DEG
    other_fail = other > 0
    self_fail = selfc > 0
    # Phase 1 requires both feet to remain in contact throughout the trajectory.
    if phase1_both_feet_contact:
        contact_loss = (lc <= 0) | (rc <= 0)
    else:
        # Gate 2 deliberately does not implement Phase 2 expected contact windows.
        raise ValueError("Phase 2 contact schedule is not implemented in Gate 2")
    # Reimpact: missing -> contact present, or tiny force -> >0.05*W
    if prev_measure is None or int(step) <= 1:
        # Reset/initial control step is contact acquisition, not a reimpact.
        reimpact = torch.zeros(n, dtype=torch.bool, device=device)
    else:
        plc = _batch_from_measure(prev_measure, _first_key(prev_measure, ("left_count", "left_cnt")), n, device)
        prc = _batch_from_measure(prev_measure, _first_key(prev_measure, ("right_count", "right_cnt")), n, device)
        plfn = _batch_from_measure(prev_measure, _first_key(prev_measure, ("left_fn", "left_fn_n")), n, device)
        prfn = _batch_from_measure(prev_measure, _first_key(prev_measure, ("right_fn", "right_fn_n")), n, device)
        threshold = float(REIMPACT_FORCE_FRACTION) * float(weight_n)
        reimpact = (
            ((plc <= 0) & (lc > 0))
            | ((prc <= 0) & (rc > 0))
            | ((plfn <= 1e-6) & (lfn > threshold))
            | ((prfn <= 1e-6) & (rfn > threshold))
        )
    physical_fail = phys <= PHYSICAL_MARGIN_MIN
    soft_fail = soft < SOFT_MARGIN_MIN_RAD
    b_hold = p == PHASE_ID["B_hold"]
    b_hold_margin_fail = b_hold & (margin_left < B_HOLD_COM_MARGIN_MIN_MM)
    torque_fail = ratio > TORQUE_RATIO_MAX
    sat_fail = sat > SAT99_MAX
    slip_fail = torch.maximum(lslip, rslip) > SLIP_MAX_MM

    # Non-finite: any numeric measure value non-finite, or explicit finite flag false.
    nonfinite = torch.zeros(n, dtype=torch.bool, device=device)
    if "finite" in measure:
        fin = torch.as_tensor(measure["finite"], dtype=torch.bool, device=device)
        if fin.ndim == 0:
            fin = fin.reshape(1).expand(n)
        nonfinite |= ~fin
    for k, v in measure.items():
        if k == "finite" or k not in NONFINITE_STATE_KEYS:
            continue
        if isinstance(v, torch.Tensor):
            if not (v.is_floating_point() or v.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
                continue
            tv = v.to(device)
            if tv.ndim >= 1 and tv.shape[0] == n:
                bad = ~torch.isfinite(tv.float()).all(dim=tuple(range(1, tv.ndim))) if tv.ndim > 1 else ~torch.isfinite(tv.float())
                nonfinite |= bad
            elif tv.numel() == 1:
                if not bool(torch.isfinite(tv.float()).all()):
                    nonfinite |= True
        elif isinstance(v, np.ndarray):
            if not np.isfinite(v).all():
                arr_bad = ~np.isfinite(v)
                if arr_bad.ndim >= 2 and arr_bad.shape[0] == n:
                    nonfinite |= torch.as_tensor(arr_bad.reshape(n, -1).all(axis=1), dtype=torch.bool, device=device)
                else:
                    nonfinite |= True
        elif isinstance(v, (float, int)) and not isinstance(v, bool):
            if not math.isfinite(float(v)):
                nonfinite |= True

    safety = {
        "tilt_gt_35deg": tilt_fail,
        "non_foot_body_ground_contact": other_fail,
        "self_collision": self_fail,
        "unexpected_contact_loss": contact_loss,
        "reimpact": reimpact,
        "physical_joint_limit_violation": physical_fail,
        "soft_margin_lt_0p03rad": soft_fail,
        "b_hold_left_com_margin_lt_0mm": b_hold_margin_fail,
        "nonfinite_state": nonfinite,
        "torque_ratio_gt_0p30": torque_fail,
        "saturation_99": sat_fail,
        "slip_gt_5mm": slip_fail,
    }
    safety = {k: v.bool() for k, v in safety.items()}
    safety_terminated = torch.zeros(n, dtype=torch.bool, device=device)
    for v in safety.values():
        safety_terminated |= v
    time_out = torch.full((n,), bool(step >= max_steps), dtype=torch.bool, device=device)
    done = safety_terminated | time_out
    reasons = []
    for i in range(n):
        rs = [k for k, v in safety.items() if bool(v[i])]
        if bool(time_out[i]):
            rs.append("time_out_780")
        reasons.append(rs)
    return {
        "safety": safety,
        "safety_terminated": safety_terminated,
        "time_out": time_out,
        "done": done,
        "reasons": reasons,
        "thresholds": {
            "tilt_limit_deg": TILT_LIMIT_DEG,
            "soft_margin_min_rad": SOFT_MARGIN_MIN_RAD,
            "physical_margin_min": PHYSICAL_MARGIN_MIN,
            "b_hold_com_margin_min_mm": B_HOLD_COM_MARGIN_MIN_MM,
            "torque_ratio_max": TORQUE_RATIO_MAX,
            "sat99_max": SAT99_MAX,
            "slip_max_mm": SLIP_MAX_MM,
            "reimpact_force_fraction": REIMPACT_FORCE_FRACTION,
            "max_steps": max_steps,
            "phase1_both_feet_contact": bool(phase1_both_feet_contact),
        },
    }


__all__ = [
    "MAX_STEPS_DEFAULT",
    "TILT_LIMIT_DEG",
    "SOFT_MARGIN_MIN_RAD",
    "PHYSICAL_MARGIN_MIN",
    "B_HOLD_COM_MARGIN_MIN_MM",
    "TORQUE_RATIO_MAX",
    "SAT99_MAX",
    "SLIP_MAX_MM",
    "REIMPACT_FORCE_FRACTION",
    "SAFETY_REASON_NAMES",
    "evaluate_terminations",
]
