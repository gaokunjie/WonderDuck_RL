#!/usr/bin/env python3
"""Gate 4.1 independent T15 Reward v1 (isolated from Gate2/Gate3 frozen rewards).

This module is pure-function/offline-testable and does NOT import Gate2/Gate3
rewards. It is an independent candidate reward design for T15 only. All
weights/parameters are initial design values (Gate 4.1 D: not training-validated).
No official 21-check, termination threshold, BAM calibration or frozen controller
is modified here.

Core differences from Gate2/3 reward:
- load: 14-16% band reward; symmetric linear penalties outside; positive part
  requires contact-quality gate AND safe_mask; B_hold only.
- rolling10: symmetric band [14,16] penalty (no penalty inside band; no 12% bias);
  B_hold only; complete 10-step windows only; never a formal acceptance gate.
- peak_single: retains soft<=18% quadratic direction/weights/phase weights.
- contact quality gate: both feet actual contact, no hover(z>2mm), no reentry/
  reimpact, and right/left contact slot stability when slot masks are supplied
  (fail-closed when enforce_slot_stability=True).
- slip: gentle base quadratic + cubic soft barrier starting at 3.75mm toward the
  unchanged 5mm official termination/check threshold; grows continuously beyond.
- support_com: B_hold only; no constant +2 outside B_hold; positive gated.
- posture: same references/sigma/B_hold weight, reduced non-B_hold phase weights
  to stop early posture penalty dominating load shaping (official tilt checks
  and return thresholds untouched).
- return: dense gated return reward + terminal bonus only when an explicit cheap
  safety/return checklist is complete and all true (richer than old simplified
  terminal_ok); evaluator remains authoritative.
"""
from __future__ import annotations

import math
from typing import Any

import torch

WEIGHT_N_DEFAULT = 7.6551
PHASE_NAMES = (
    "init",
    "A_transfer",
    "A_hold",
    "B_transfer",
    "B_hold",
    "B_return",
    "A_hold2",
    "A_return",
    "center",
)
PHASE_ID = {name: i for i, name in enumerate(PHASE_NAMES)}
NUM_PHASES = len(PHASE_NAMES)
B_HOLD_ID = PHASE_ID["B_hold"]

# ---- T15 load band parameters (D initial, unvalidated) ----
T15_BAND_LOW = 14.0
T15_BAND_HIGH = 16.0
T15_BAND_MAX_REWARD = 4.0
PIECEWISE_SLOPE_LOW = 0.5
PIECEWISE_SLOPE_HIGH = 0.5
SMOOTH_CURVATURE = 0.2
LOAD_PHASE_WEIGHTS_V1 = {name: (1.0 if name == "B_hold" else 0.0) for name in PHASE_NAMES}

# ---- peak / rolling ----
PEAK_SOFT_BW = 18.0
PEAK_SCALE_BW = 5.0
PEAK_WEIGHT = 1.0
PEAK_PHASE_WEIGHTS = {
    "init": 0.0,
    "A_transfer": 0.0,
    "A_hold": 0.0,
    "B_transfer": 0.25,
    "B_hold": 1.0,
    "B_return": 0.5,
    "A_hold2": 0.0,
    "A_return": 0.0,
    "center": 0.0,
}
ROLLING_BAND_SCALE_BW = 2.0
ROLLING_BAND_WEIGHT = 0.5
ROLLING_PHASE_WEIGHTS_V1 = {name: (1.0 if name == "B_hold" else 0.0) for name in PHASE_NAMES}

# ---- support / posture ----
SUPPORT_WEIGHT = 0.5
MARGIN_WEIGHT = 2.0
TARGET_MARGIN_LEFT_MM = 1.0
POSTURE_REF_DEG = {
    "init": (0.0, 0.0),
    "A_transfer": (-11.63, 1.62),
    "A_hold": (-24.77, 1.47),
    "B_transfer": (-22.48, 2.59),
    "B_hold": (-25.11, 3.28),
    "B_return": (-22.61, 2.10),
    "A_hold2": (-24.43, 1.41),
    "A_return": (0.0, 0.0),
    "center": (0.0, 0.0),
}
POSTURE_PHASE_WEIGHTS_V1 = {
    "init": 0.0,
    "A_transfer": 0.10,
    "A_hold": 0.15,
    "B_transfer": 0.20,
    "B_hold": 1.0,
    "B_return": 0.10,
    "A_hold2": 0.15,
    "A_return": 0.0,
    "center": 0.0,
}
POSTURE_SIGMA_ROLL_DEG = 5.0
POSTURE_SIGMA_PITCH_DEG = 3.0
POSTURE_WEIGHT = 0.5

# ---- other regularizers (retained values) ----
ANGVEL_SCALE = 1.0
ANGVEL_WEIGHT = 0.15
SOFT_WARN_RAD = 0.06
SOFT_SCALE_RAD = 0.03
SOFT_WEIGHT = 1.0
TORQUE_SOFT = 0.25
TORQUE_SCALE = 0.05
TORQUE_WEIGHT = 0.3
SAT_WEIGHT = 0.1
RESIDUAL_SMOOTH_WEIGHT = 0.10

# ---- slip soft barrier (D initial, unvalidated) ----
SLIP_LIMIT_MM = 5.0
SLIP_BARRIER_START_MM = 3.75
SLIP_BASE_LEFT = 0.10
SLIP_BASE_RIGHT = 0.15
SLIP_BARRIER_LEFT = 1.5
SLIP_BARRIER_RIGHT = 2.0
SLIP_BARRIER_POWER = 3.0

# ---- return / terminal bonus ----
RETURN_SIGMA_XY_MM = 4.0
RETURN_SIGMA_ANG_DEG = 1.5
RETURN_WEIGHT = 2.0
RETURN_TERMINAL_BONUS = 5.0
RETURN_PHASE_WEIGHTS = {"A_return": 0.5, "center": 1.0}

REQUIRED_TERMINAL_RETURN_CHECKS = (
    "complete_780",
    "timeout_not_safety_termination",
    "both_feet_contact_force_final",
    "com_xy_residual_le_2mm",
    "roll_pitch_le_3deg_final",
    "whole_soft_margin_ge_0p03",
    "hold_left_hip_roll_soft_ge_0p03",
    "physical_margin_gt_0",
    "max_torque_ratio_le_0p30",
    "sat99_count_zero",
    "other_body_contact_zero",
    "self_collision_zero",
    "finite_all_steps",
    "tilt_max_le_35deg",
    "slip_left_le_5mm",
    "slip_right_le_5mm",
    "no_contact_loss_whole",
    "no_reimpact_whole",
    "hold_com_margin_min_ge_0mm",
    "hold_com_margin_mean_ge_1mm",
)


def _tensor(x: Any, *, device=None, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype) if (device is not None or dtype != x.dtype) else x
    return torch.as_tensor(x, dtype=dtype, device=device)


def _vec(x: Any, name: str = "value") -> torch.Tensor:
    t = _tensor(x)
    if t.ndim == 0:
        return t.reshape(1)
    if t.ndim == 1:
        return t
    raise ValueError(f"{name} must be scalar or 1D, got {tuple(t.shape)}")


def _finite(x: torch.Tensor, name: str) -> torch.Tensor:
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"non-finite value in {name}")
    return x


def _expand1d(x: Any, n: int, name: str) -> torch.Tensor:
    t = _vec(x, name)
    if t.numel() == 1 and n > 1:
        t = t.expand(n)
    if t.numel() != n:
        raise ValueError(f"{name} length {t.numel()} != {n}")
    return _finite(t, name)


def _phase_ids(phase_ids: Any, n: int) -> torch.Tensor:
    p = torch.as_tensor(phase_ids, dtype=torch.long)
    if p.ndim == 0:
        p = p.reshape(1)
    if p.numel() == 1 and n > 1:
        p = p.expand(n)
    if p.shape != (n,):
        raise ValueError(f"phase_ids shape {tuple(p.shape)} != {(n,)}")
    if bool(((p < 0) | (p >= NUM_PHASES)).any()):
        raise ValueError("phase_ids out of range")
    return p


def _phase_weight(phase_ids: torch.Tensor, table: dict[str, float]) -> torch.Tensor:
    w = torch.zeros(NUM_PHASES, dtype=torch.float32, device=phase_ids.device)
    for name, val in table.items():
        w[PHASE_ID[name]] = float(val)
    return w[phase_ids]


def _mask(mask: Any | None, n: int, name: str = "mask") -> torch.Tensor:
    if mask is None:
        return torch.ones(n, dtype=torch.bool)
    m = torch.as_tensor(mask, dtype=torch.bool)
    if m.ndim == 0:
        m = m.reshape(1).expand(n)
    if m.shape != (n,):
        raise ValueError(f"{name} shape {tuple(m.shape)} != {(n,)}")
    return m


def right_load_bw_pct(right_fn_n: Any, weight_n: float = WEIGHT_N_DEFAULT) -> torch.Tensor:
    if float(weight_n) <= 0:
        raise ValueError("weight_n must be positive")
    r = _vec(right_fn_n, "right_fn_n")
    _finite(r, "right_fn_n")
    return 100.0 * r / float(weight_n)


# ---------------------------------------------------------------------------
# Load band candidates
# ---------------------------------------------------------------------------
def load_band_piecewise_linear(
    load_bw_pct: Any,
    *,
    band_low: float = T15_BAND_LOW,
    band_high: float = T15_BAND_HIGH,
    band_reward: float = T15_BAND_MAX_REWARD,
    slope_low: float = PIECEWISE_SLOPE_LOW,
    slope_high: float = PIECEWISE_SLOPE_HIGH,
) -> torch.Tensor:
    """Candidate A: flat high reward inside [low,high], linear penalty outside.

    R(L)=band_reward - slope_low*relu(band_low-L) - slope_high*relu(L-band_high).
    Continuous; no plateau outside band; no lower/upper truncation; gradient
    direction is +slope_low for L<low (less load => lower reward), -slope_high
    for L>high (more load => lower reward), 0 inside band.
    """
    if not (0.0 <= band_low < band_high):
        raise ValueError("invalid T15 band")
    if slope_low <= 0 or slope_high <= 0 or band_reward < 0:
        raise ValueError("slopes must be positive and band_reward nonnegative")
    L = _tensor(load_bw_pct)
    _finite(L, "load_bw_pct")
    return float(band_reward) - float(slope_low) * torch.relu(float(band_low) - L) - float(slope_high) * torch.relu(L - float(band_high))


def load_band_smooth_quadratic(
    load_bw_pct: Any,
    *,
    band_low: float = T15_BAND_LOW,
    band_high: float = T15_BAND_HIGH,
    band_reward: float = T15_BAND_MAX_REWARD,
    curvature: float = SMOOTH_CURVATURE,
) -> torch.Tensor:
    """Candidate B: smooth C1 quadratic hinge band.

    d = relu(band_low-L)+relu(L-band_high); R=band_reward-curvature*d^2.
    Zero gradient at the band boundary (weaker immediate enforcement) and
    quadratic growth far outside band.
    """
    if not (0.0 <= band_low < band_high):
        raise ValueError("invalid T15 band")
    if curvature <= 0 or band_reward < 0:
        raise ValueError("curvature must be positive and band_reward nonnegative")
    L = _tensor(load_bw_pct)
    _finite(L, "load_bw_pct")
    d = torch.relu(float(band_low) - L) + torch.relu(L - float(band_high))
    return float(band_reward) - float(curvature) * d.pow(2)


def load_band_reward_v1(
    right_fn_n: Any,
    phase_ids: Any,
    contact_gate: Any,
    safe_mask: Any,
    *,
    weight_n: float = WEIGHT_N_DEFAULT,
) -> torch.Tensor:
    """T15 load band reward using selected candidate A.

    - phase weight: B_hold 1.0, all other phases 0 (T15-focused; no phase arbitrage).
    - positive raw reward is multiplied by contact_gate & safe_mask.
    - negative raw reward (outside band high or low) is still applied (penalty),
      so losing contact cannot make an out-of-band load free of penalty.
    """
    L = right_load_bw_pct(right_fn_n, weight_n)
    n = L.numel()
    p = _phase_ids(phase_ids, n)
    gate = torch.as_tensor(_mask(contact_gate, n, "contact_gate"), dtype=torch.bool, device=L.device)
    safe = torch.as_tensor(_mask(safe_mask, n, "safe_mask"), dtype=torch.bool, device=L.device)
    raw = load_band_piecewise_linear(
        L,
        band_low=T15_BAND_LOW,
        band_high=T15_BAND_HIGH,
        band_reward=T15_BAND_MAX_REWARD,
        slope_low=PIECEWISE_SLOPE_LOW,
        slope_high=PIECEWISE_SLOPE_HIGH,
    )
    pw = _phase_weight(p, LOAD_PHASE_WEIGHTS_V1).to(L.device)
    raw_pw = raw * pw
    positive = torch.clamp(raw_pw, min=0.0) * (gate & safe).float()
    negative = torch.clamp(raw_pw, max=0.0)
    return _finite(positive + negative, "load_band_reward_v1")


# ---------------------------------------------------------------------------
# Peak and rolling10
# ---------------------------------------------------------------------------
def single_step_peak_penalty_v1(
    right_fn_n: Any,
    phase_ids: Any,
    *,
    weight_n: float = WEIGHT_N_DEFAULT,
    peak_soft_bw: float = PEAK_SOFT_BW,
    scale_bw: float = PEAK_SCALE_BW,
    weight: float = PEAK_WEIGHT,
) -> torch.Tensor:
    """Retains Gate2/3 peak soft<=18% quadratic direction/weights; negative, ungated."""
    if scale_bw <= 0:
        raise ValueError("scale_bw must be positive")
    r = _vec(right_fn_n, "right_fn_n")
    _finite(r, "right_fn_n")
    n = r.numel()
    L = right_load_bw_pct(r, weight_n)
    p = _phase_ids(phase_ids, n)
    excess = torch.relu(L - float(peak_soft_bw))
    pw = _phase_weight(p, PEAK_PHASE_WEIGHTS).to(r.device)
    return _finite(-float(weight) * pw * (excess / float(scale_bw)).pow(2), "single_step_peak_penalty_v1")


def rolling10_complete_windows(values: Any) -> torch.Tensor:
    """Complete stride-1 10-step windows; no padding/wrap/interpolation."""
    x = _tensor(values)
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if x.ndim != 2:
        raise ValueError("values must be (N,T) or (T,)")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("non-finite values in rolling windows")
    if x.shape[1] < 10:
        return x.new_empty((x.shape[0], 0))
    return x.unfold(dimension=1, size=10, step=1).mean(dim=-1)


def rolling10_band_penalty_v1(
    last_complete_window_bw: Any | None,
    phase_ids: Any,
    *,
    band_low: float = T15_BAND_LOW,
    band_high: float = T15_BAND_HIGH,
    scale_bw: float = ROLLING_BAND_SCALE_BW,
    weight: float = ROLLING_BAND_WEIGHT,
) -> torch.Tensor:
    """Symmetric T15-compatible rolling10 band penalty.

    Input window must be exactly (N,10) right_load_BW_pct values or None (no
    complete window yet -> zeros; no padding). Inside [14,16] penalty is 0;
    outside, -weight*((distance outside band)/scale_bw)^2, B_hold only.
    Penalizes both sustained over-unloading and sustained over-loading; does not
    conflict with target mean15; does not replace single-step peak or the formal
    evaluator/rolling hard gate (none is changed here).
    """
    if not (0.0 <= band_low < band_high):
        raise ValueError("invalid rolling band")
    if scale_bw <= 0:
        raise ValueError("scale_bw must be positive")
    if last_complete_window_bw is None:
        p_raw = torch.as_tensor(phase_ids)
        n = 1 if p_raw.ndim == 0 else int(p_raw.shape[0])
        p = _phase_ids(phase_ids, n)
        return torch.zeros(n, dtype=torch.float32)
    w = _tensor(last_complete_window_bw)
    if w.ndim == 1:
        if w.numel() != 10:
            raise ValueError("rolling10 window must contain exactly 10 complete steps; no padding/wrap")
        w = w.unsqueeze(0)
    if w.ndim != 2 or w.shape[1] != 10:
        raise ValueError(f"rolling10 window must be (N,10), got {tuple(w.shape)}; no padding/wrap")
    _finite(w, "rolling10 window")
    n = w.shape[0]
    p = _phase_ids(phase_ids, n)
    mean10 = w.mean(dim=1)
    d = torch.relu(float(band_low) - mean10) + torch.relu(mean10 - float(band_high))
    pw = _phase_weight(p, ROLLING_PHASE_WEIGHTS_V1).to(w.device)
    return _finite(-float(weight) * pw * (d / float(scale_bw)).pow(2), "rolling10_band_penalty_v1")


# ---------------------------------------------------------------------------
# Contact quality gate
# ---------------------------------------------------------------------------
def _slot_equal(curr: Any, prev: Any, n: int, name: str) -> tuple[torch.Tensor, bool]:
    """Compare current/previous slot masks per row (scalar or vector masks)."""
    if curr is None or prev is None:
        return torch.zeros(n, dtype=torch.bool), False
    c = torch.as_tensor(curr)
    p = torch.as_tensor(prev)
    if c.ndim == 0:
        c = c.reshape(1).expand(n)
    if p.ndim == 0:
        p = p.reshape(1).expand(n)
    if c.shape[0] != n or p.shape != c.shape:
        raise ValueError(f"{name} slot mask shape mismatch: {tuple(c.shape)} vs {tuple(p.shape)}")
    if c.ndim == 1:
        eq = c == p
    else:
        eq = (c == p).reshape(n, -1).all(dim=1)
    return eq.bool(), True


def contact_quality_gate(
    *,
    left_count: Any,
    right_count: Any,
    left_min_z_mm: Any,
    right_min_z_mm: Any,
    left_fn_n: Any,
    right_fn_n: Any,
    prev_left_count: Any | None = None,
    prev_right_count: Any | None = None,
    prev_left_fn_n: Any | None = None,
    prev_right_fn_n: Any | None = None,
    left_slot_mask: Any | None = None,
    right_slot_mask: Any | None = None,
    prev_left_slot_mask: Any | None = None,
    prev_right_slot_mask: Any | None = None,
    hover_threshold_mm: float = 2.0,
    weight_n: float = WEIGHT_N_DEFAULT,
    reimpact_enter_frac_bw: float = 0.05,
    reimpact_leave_fn_n: float = 1e-6,
    enforce_slot_stability: bool = True,
) -> dict[str, torch.Tensor | bool]:
    """Compute explicit contact-quality gate for positive T15 load reward.

    Required base conditions:
      both feet contact count >0; no contact loss (same); left/right min_z <=2mm
      (hover flag otherwise); no reimpact transition from previous step if prev
      provided (prev cnt<=0->curr>0 or prev fn<=1e-6->curr fn>0.05*W).
    Slot stability:
      if slot masks (left/right current+prev) are supplied, require unchanged
      per-row masks (contact switching blocked). If enforce_slot_stability=True
      and masks missing, slot stability fails closed (gate False) so contact
      switching cannot earn positive load reward; offline data without masks
      must explicitly set enforce_slot_stability=False and report the limitation.
    """
    lc = _vec(left_count, "left_count")
    rc = _vec(right_count, "right_count")
    n = max(lc.numel(), rc.numel())
    lc = _expand1d(lc, n, "left_count")
    rc = _expand1d(rc, n, "right_count")
    lz = _expand1d(left_min_z_mm, n, "left_min_z_mm")
    rz = _expand1d(right_min_z_mm, n, "right_min_z_mm")
    lf = _expand1d(left_fn_n, n, "left_fn_n")
    rf = _expand1d(right_fn_n, n, "right_fn_n")
    both = (lc > 0) & (rc > 0)
    no_hover = (lz <= float(hover_threshold_mm)) & (rz <= float(hover_threshold_mm))
    reimpact = torch.zeros(n, dtype=torch.bool)
    if prev_left_count is not None or prev_right_count is not None or prev_left_fn_n is not None or prev_right_fn_n is not None:
        if prev_left_count is None or prev_right_count is None or prev_left_fn_n is None or prev_right_fn_n is None:
            raise ValueError("prev_left/right_count and prev_left/right_fn_n must be provided together")
        plc = _expand1d(prev_left_count, n, "prev_left_count")
        prc = _expand1d(prev_right_count, n, "prev_right_count")
        plf = _expand1d(prev_left_fn_n, n, "prev_left_fn_n")
        prf = _expand1d(prev_right_fn_n, n, "prev_right_fn_n")
        threshold = float(reimpact_enter_frac_bw) * float(weight_n)
        reimpact = (
            ((plc <= 0) & (lc > 0))
            | ((prc <= 0) & (rc > 0))
            | ((plf <= float(reimpact_leave_fn_n)) & (lf > threshold))
            | ((prf <= float(reimpact_leave_fn_n)) & (rf > threshold))
        )
    left_eq, l_checked = _slot_equal(left_slot_mask, prev_left_slot_mask, n, "left")
    right_eq, r_checked = _slot_equal(right_slot_mask, prev_right_slot_mask, n, "right")
    masks_complete = bool(l_checked and r_checked)
    if enforce_slot_stability:
        slot_stable = masks_complete & left_eq & right_eq
    else:
        slot_stable = torch.ones(n, dtype=torch.bool) if not masks_complete else (left_eq & right_eq)
    gate = both & no_hover & (~reimpact) & slot_stable
    return {
        "gate": gate,
        "both_contact": both,
        "no_hover": no_hover,
        "no_contact_loss": both,
        "no_reimpact": ~reimpact,
        "reimpact": reimpact,
        "left_slot_stable": left_eq if l_checked else torch.zeros(n, dtype=torch.bool),
        "right_slot_stable": right_eq if r_checked else torch.zeros(n, dtype=torch.bool),
        "contact_switch": (~left_eq) | (~right_eq) if masks_complete else torch.zeros(n, dtype=torch.bool),
        "slot_stability_checked": masks_complete,
        "slot_stability_enforced": bool(enforce_slot_stability),
        "left_hover": lz > float(hover_threshold_mm),
        "right_hover": rz > float(hover_threshold_mm),
    }


# ---------------------------------------------------------------------------
# Support, posture and regularizers
# ---------------------------------------------------------------------------
def support_com_reward_v1(
    phase_ids: Any,
    left_fn_n: Any,
    right_fn_n: Any,
    com_margin_left_mm: Any,
    safe_mask: Any,
    contact_gate: Any,
    *,
    target_margin_left_mm: float = TARGET_MARGIN_LEFT_MM,
    weight_support: float = SUPPORT_WEIGHT,
    weight_margin: float = MARGIN_WEIGHT,
) -> torch.Tensor:
    """B_hold-only support/COM shaping; zero outside B_hold; positive gated."""
    if target_margin_left_mm <= 0:
        raise ValueError("target_margin_left_mm must be positive")
    lf = _vec(left_fn_n, "left_fn_n")
    n = lf.numel()
    lf = _expand1d(lf, n, "left_fn_n")
    rf = _expand1d(right_fn_n, n, "right_fn_n")
    margin = _expand1d(com_margin_left_mm, n, "com_margin_left_mm")
    p = _phase_ids(phase_ids, n)
    safe = _mask(safe_mask, n, "safe_mask")
    gate = _mask(contact_gate, n, "contact_gate")
    bhold = p == B_HOLD_ID
    left_share = torch.clamp((lf / torch.clamp(lf + rf, min=1e-9) - 0.5) / 0.5, 0.0, 1.0)
    margin_term = torch.clamp(margin / float(target_margin_left_mm), -1.0, 1.0)
    raw = float(weight_support) * left_share + float(weight_margin) * margin_term
    out = torch.where(bhold & safe & gate, raw, torch.zeros_like(raw))
    return _finite(out, "support_com_reward_v1")


def posture_penalty_v1(
    phase_ids: Any,
    roll_deg: Any,
    pitch_deg: Any,
    safe_mask: Any,
    *,
    weight: float = POSTURE_WEIGHT,
) -> torch.Tensor:
    """Negative quadratic posture penalty; B_hold weight/ref unchanged, non-B_hold reduced."""
    roll = _vec(roll_deg, "roll_deg")
    n = roll.numel()
    roll = _expand1d(roll, n, "roll_deg")
    pitch = _expand1d(pitch_deg, n, "pitch_deg")
    p = _phase_ids(phase_ids, n)
    safe = _mask(safe_mask, n, "safe_mask")
    ref_r = torch.zeros(NUM_PHASES, dtype=torch.float32)
    ref_p = torch.zeros(NUM_PHASES, dtype=torch.float32)
    for name in PHASE_NAMES:
        rv, pv = POSTURE_REF_DEG.get(name, (0.0, 0.0))
        ref_r[PHASE_ID[name]] = float(rv)
        ref_p[PHASE_ID[name]] = float(pv)
    pw = _phase_weight(p, POSTURE_PHASE_WEIGHTS_V1).to(roll.device)
    d2 = ((roll - ref_r[p]) / POSTURE_SIGMA_ROLL_DEG) ** 2 + ((pitch - ref_p[p]) / POSTURE_SIGMA_PITCH_DEG) ** 2
    return _finite(-float(weight) * d2 * pw * safe.float(), "posture_penalty_v1")


def angular_velocity_penalty_v1(
    ang_vel_xy: Any,
    phase_ids: Any,
    safe_mask: Any,
    *,
    scale_rad_s: float = ANGVEL_SCALE,
    weight: float = ANGVEL_WEIGHT,
) -> torch.Tensor:
    a = _tensor(ang_vel_xy)
    if a.ndim == 1:
        if a.numel() == 2:
            a = a.unsqueeze(0)
        elif a.numel() % 2 == 0:
            a = a.reshape(-1, 2)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"ang_vel_xy must be (N,2), got {tuple(a.shape)}")
    _finite(a, "ang_vel_xy")
    n = a.shape[0]
    safe = _mask(safe_mask, n, "safe_mask")
    _phase_ids(phase_ids, n)
    return _finite(-float(weight) * (a.pow(2).sum(dim=1) / (float(scale_rad_s) ** 2)) * safe.float(), "angular_velocity_penalty_v1")


def joint_soft_margin_penalty_v1(
    soft_margin_rad: Any,
    *,
    warn_rad: float = SOFT_WARN_RAD,
    scale_rad: float = SOFT_SCALE_RAD,
    weight: float = SOFT_WEIGHT,
) -> torch.Tensor:
    s = _tensor(soft_margin_rad)
    if s.ndim == 1:
        s = s.unsqueeze(1)
    if s.ndim != 2:
        raise ValueError("soft_margin_rad must be (N,J) or (N,)")
    _finite(s, "soft_margin_rad")
    excess = torch.relu(float(warn_rad) - s)
    return _finite(-float(weight) * (excess / float(scale_rad)).pow(2).mean(dim=1), "joint_soft_margin_penalty_v1")


def slip_soft_barrier_penalty_v1(
    lslip_mm: Any,
    rslip_mm: Any,
    *,
    limit_mm: float = SLIP_LIMIT_MM,
    barrier_start_mm: float = SLIP_BARRIER_START_MM,
    base_left: float = SLIP_BASE_LEFT,
    base_right: float = SLIP_BASE_RIGHT,
    barrier_left: float = SLIP_BARRIER_LEFT,
    barrier_right: float = SLIP_BARRIER_RIGHT,
    power: float = SLIP_BARRIER_POWER,
) -> torch.Tensor:
    """Continuous soft slip penalty: gentle base quadratic + steep cubic barrier.

    base: -base_w*(slip/limit)^2 (small slip mild)
    barrier: -barrier_w*relu((slip-start)/(limit-start))^power (0 below start,
    steep near 5mm, continuous/increasing beyond limit). Does NOT alter 5mm
    termination/check threshold.
    """
    if limit_mm <= 0 or not (0.0 <= barrier_start_mm < limit_mm):
        raise ValueError("require 0 <= barrier_start < limit_mm")
    if power <= 1:
        raise ValueError("power must be >1 for smooth barrier start")
    l = _vec(lslip_mm, "lslip_mm")
    r = _vec(rslip_mm, "rslip_mm")
    n = max(l.numel(), r.numel())
    l = _expand1d(l, n, "lslip_mm")
    r = _expand1d(r, n, "rslip_mm")
    sl = l / float(limit_mm)
    sr = r / float(limit_mm)
    xl = torch.relu((l - float(barrier_start_mm)) / (float(limit_mm) - float(barrier_start_mm)))
    xr = torch.relu((r - float(barrier_start_mm)) / (float(limit_mm) - float(barrier_start_mm)))
    return _finite(
        -float(base_left) * sl.pow(2)
        - float(base_right) * sr.pow(2)
        - float(barrier_left) * xl.pow(float(power))
        - float(barrier_right) * xr.pow(float(power)),
        "slip_soft_barrier_penalty_v1",
    )


def torque_and_saturation_penalty_v1(
    max_ratio: Any,
    sat99: Any,
    *,
    torque_soft: float = TORQUE_SOFT,
    torque_scale: float = TORQUE_SCALE,
    weight_torque: float = TORQUE_WEIGHT,
    weight_sat: float = SAT_WEIGHT,
) -> torch.Tensor:
    mr = _vec(max_ratio, "max_ratio")
    n = mr.numel()
    mr = _expand1d(mr, n, "max_ratio")
    s = _expand1d(sat99, n, "sat99")
    return _finite(
        -float(weight_torque) * (torch.relu(mr - float(torque_soft)) / float(torque_scale)).pow(2)
        - float(weight_sat) * s,
        "torque_and_saturation_penalty_v1",
    )


def residual_smoothness_penalty_v1(prev_u: Any, curr_u: Any, *, weight: float = RESIDUAL_SMOOTH_WEIGHT) -> torch.Tensor:
    a = _tensor(prev_u)
    b = _tensor(curr_u).to(a.device, dtype=a.dtype)
    if a.ndim == 1:
        a = a.unsqueeze(0)
    if b.ndim == 1:
        b = b.unsqueeze(0)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 14:
        raise ValueError("prev/curr residual must share shape (N,14)")
    _finite(a, "prev_u")
    _finite(b, "curr_u")
    return _finite(-float(weight) * (b - a).pow(2).mean(dim=1), "residual_smoothness_penalty_v1")


# ---------------------------------------------------------------------------
# Return and terminal bonus
# ---------------------------------------------------------------------------
def terminal_return_checks_passed(checks: dict[str, Any]) -> tuple[bool, list[str]]:
    """Return (passed, missing_or_false_keys) for explicit cheap safety/return checklist.

    Missing keys count as failure (fail-closed). Every required check must be
    bool True (numeric 1 accepted as True only if ==1? Use bool strictly: require
    value is True / numpy bool True).
    """
    if not isinstance(checks, dict):
        return False, list(REQUIRED_TERMINAL_RETURN_CHECKS)
    failed = []
    for k in REQUIRED_TERMINAL_RETURN_CHECKS:
        if k not in checks or not bool(checks[k] is True or checks[k] == True):  # noqa: E712
            failed.append(k)
    return len(failed) == 0, failed


def return_home_reward_v1(
    phase_ids: Any,
    com_x_mm: Any,
    com_y_mm: Any,
    home_com_x_mm: Any,
    home_com_y_mm: Any,
    roll_deg: Any,
    pitch_deg: Any,
    left_count: Any,
    right_count: Any,
    safe_mask: Any,
    contact_gate: Any,
    *,
    sigma_xy_mm: float = RETURN_SIGMA_XY_MM,
    sigma_ang_deg: float = RETURN_SIGMA_ANG_DEG,
    weight: float = RETURN_WEIGHT,
    is_terminal: Any = False,
    terminal_checks_pass: Any = False,
    terminal_bonus: float = RETURN_TERMINAL_BONUS,
) -> torch.Tensor:
    """Dense return reward only A_return/center with both contacts/safe/gate plus bonus.

    Terminal bonus requires caller's terminal_checks_pass computed with
    terminal_return_checks_passed() and timeout-not-safety terminal flag.
    """
    x = _vec(com_x_mm, "com_x_mm")
    n = x.numel()
    y = _expand1d(com_y_mm, n, "com_y_mm")
    hx = _expand1d(home_com_x_mm, n, "home_com_x_mm")
    hy = _expand1d(home_com_y_mm, n, "home_com_y_mm")
    roll = _expand1d(roll_deg, n, "roll_deg")
    pitch = _expand1d(pitch_deg, n, "pitch_deg")
    lc = _expand1d(left_count, n, "left_cnt")
    rc = _expand1d(right_count, n, "right_cnt")
    p = _phase_ids(phase_ids, n)
    safe = _mask(safe_mask, n, "safe_mask")
    gate = _mask(contact_gate, n, "contact_gate")
    is_ret = (p == PHASE_ID["A_return"]) | (p == PHASE_ID["center"])
    both = (lc > 0) & (rc > 0)
    d2 = ((x - hx) ** 2 + (y - hy) ** 2) / (2.0 * float(sigma_xy_mm) ** 2)
    a2 = (roll ** 2 + pitch ** 2) / (2.0 * float(sigma_ang_deg) ** 2)
    base = torch.exp(-d2 - a2)
    pw = _phase_weight(p, RETURN_PHASE_WEIGHTS).to(x.device)
    out = float(weight) * base * pw * (is_ret & both & safe & gate).float()
    if isinstance(is_terminal, bool):
        term_mask = torch.full((n,), is_terminal, dtype=torch.bool)
    else:
        term_mask = torch.as_tensor(is_terminal, dtype=torch.bool).reshape(-1)
        if term_mask.numel() == 1:
            term_mask = term_mask.expand(n)
    if isinstance(terminal_checks_pass, bool):
        pass_mask = torch.full((n,), terminal_checks_pass, dtype=torch.bool)
    else:
        pass_mask = torch.as_tensor(terminal_checks_pass, dtype=torch.bool).reshape(-1)
        if pass_mask.numel() == 1:
            pass_mask = pass_mask.expand(n)
    if term_mask.shape != (n,) or pass_mask.shape != (n,):
        raise ValueError("terminal mask shape mismatch")
    out = out + float(terminal_bonus) * (term_mask & pass_mask & is_ret & both & safe & gate).float()
    return _finite(out, "return_home_reward_v1")


# ---------------------------------------------------------------------------
# Aggregation convenience
# ---------------------------------------------------------------------------
def aggregate_reward_components_v1(components: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if not components:
        raise ValueError("components empty")
    keys = list(components.keys())
    total = _tensor(components[keys[0]]).clone()
    _finite(total, keys[0])
    for k in keys[1:]:
        v = _tensor(components[k])
        if v.shape != total.shape:
            raise ValueError(f"reward component {k} shape {tuple(v.shape)} != {tuple(total.shape)}")
        _finite(v, k)
        total = total + v
    _finite(total, "total_reward_v1")
    return total, dict(components)


def compute_components_v1(
    *,
    phase_ids: Any,
    left_fn_n: Any,
    right_fn_n: Any,
    com_margin_left_mm: Any,
    com_x_mm: Any,
    com_y_mm: Any,
    home_com_x_mm: Any,
    home_com_y_mm: Any,
    roll_deg: Any,
    pitch_deg: Any,
    ang_vel_xy: Any,
    soft_margin_rad: Any,
    lslip_mm: Any,
    rslip_mm: Any,
    max_torque_ratio: Any,
    sat99: Any,
    prev_residual_u: Any,
    curr_residual_u: Any,
    left_count: Any,
    right_count: Any,
    left_min_z_mm: Any,
    right_min_z_mm: Any,
    prev_left_count: Any | None,
    prev_right_count: Any | None,
    prev_left_fn_n: Any | None,
    prev_right_fn_n: Any | None,
    left_slot_mask: Any | None,
    right_slot_mask: Any | None,
    prev_left_slot_mask: Any | None,
    prev_right_slot_mask: Any | None,
    safe_mask: Any,
    is_terminal: Any,
    terminal_checks_pass: Any,
    rolling10_window_bw: Any | None,
    rolling10_complete_mask: Any | None = None,
    enforce_slot_stability: bool = True,
    weight_n: float = WEIGHT_N_DEFAULT,
) -> dict[str, torch.Tensor]:
    """Compute all Gate4.1 reward components for a batch of env steps.

    Inputs are per-step arrays of length N. rolling10_window_bw is either None
    or (N,10) containing the latest complete B_hold window per env. If
    rolling10_complete_mask is provided, rows where the complete-window mask is
    False have rolling penalty forced to zero (no padding/partial windows); if
    omitted, the caller certifies every supplied row is a complete window.
    """
    rfn = _vec(right_fn_n, "right_fn_n")
    n = rfn.numel()
    rfn = _expand1d(rfn, n, "right_fn_n")
    lfn = _expand1d(left_fn_n, n, "left_fn_n")
    p = _phase_ids(phase_ids, n)
    safe = _mask(safe_mask, n, "safe_mask")
    gate_info = contact_quality_gate(
        left_count=left_count,
        right_count=right_count,
        left_min_z_mm=left_min_z_mm,
        right_min_z_mm=right_min_z_mm,
        left_fn_n=lfn,
        right_fn_n=rfn,
        prev_left_count=prev_left_count,
        prev_right_count=prev_right_count,
        prev_left_fn_n=prev_left_fn_n,
        prev_right_fn_n=prev_right_fn_n,
        left_slot_mask=left_slot_mask,
        right_slot_mask=right_slot_mask,
        prev_left_slot_mask=prev_left_slot_mask,
        prev_right_slot_mask=prev_right_slot_mask,
        weight_n=weight_n,
        enforce_slot_stability=enforce_slot_stability,
    )
    cgate = gate_info["gate"]
    comps: dict[str, torch.Tensor] = {}
    comps["load"] = load_band_reward_v1(rfn, p, cgate, safe, weight_n=weight_n)
    comps["peak_single"] = single_step_peak_penalty_v1(rfn, p, weight_n=weight_n)
    # rolling: if caller passes an invariant all-zeros window when no complete
    # window exists, phase B_hold with zero mean would look like under-load; use
    # explicit complete-window mask? Our API expects caller to pass None or a
    # complete-window value; to support per-env incomplete, require optional
    # rolling10_complete_mask; if rolling window provided and mean==0 convention
    # ambiguous, document: caller must pass a valid complete window or zeros
    # only with phase non-B_hold; offline harness handles per-step with mask.
    roll = rolling10_band_penalty_v1(rolling10_window_bw, p)
    if rolling10_complete_mask is not None:
        rmask = _mask(rolling10_complete_mask, n, "rolling10_complete_mask").to(roll.device)
        roll = roll * rmask.float()
    comps["peak_roll10"] = roll
    comps["support_com"] = support_com_reward_v1(p, lfn, rfn, com_margin_left_mm, safe, cgate)
    comps["posture"] = posture_penalty_v1(p, roll_deg, pitch_deg, safe)
    comps["angvel"] = angular_velocity_penalty_v1(ang_vel_xy, p, safe)
    comps["soft_margin"] = joint_soft_margin_penalty_v1(soft_margin_rad)
    comps["slip"] = slip_soft_barrier_penalty_v1(lslip_mm, rslip_mm)
    comps["torque_sat"] = torque_and_saturation_penalty_v1(max_torque_ratio, sat99)
    comps["residual_smooth"] = residual_smoothness_penalty_v1(prev_residual_u, curr_residual_u)
    comps["return"] = return_home_reward_v1(
        p, com_x_mm, com_y_mm, home_com_x_mm, home_com_y_mm, roll_deg, pitch_deg,
        left_count, right_count, safe, cgate,
        is_terminal=is_terminal, terminal_checks_pass=terminal_checks_pass,
    )
    total, comps = aggregate_reward_components_v1(comps)
    out = dict(comps)
    out["total"] = total
    return out


__all__ = [
    "WEIGHT_N_DEFAULT", "PHASE_NAMES", "PHASE_ID", "NUM_PHASES", "B_HOLD_ID",
    "T15_BAND_LOW", "T15_BAND_HIGH", "T15_BAND_MAX_REWARD",
    "PIECEWISE_SLOPE_LOW", "PIECEWISE_SLOPE_HIGH", "SMOOTH_CURVATURE",
    "LOAD_PHASE_WEIGHTS_V1", "PEAK_SOFT_BW", "PEAK_SCALE_BW", "PEAK_WEIGHT",
    "PEAK_PHASE_WEIGHTS", "ROLLING_BAND_SCALE_BW", "ROLLING_BAND_WEIGHT",
    "ROLLING_PHASE_WEIGHTS_V1", "POSTURE_REF_DEG", "POSTURE_PHASE_WEIGHTS_V1",
    "SLIP_LIMIT_MM", "SLIP_BARRIER_START_MM", "SLIP_BASE_LEFT", "SLIP_BASE_RIGHT",
    "SLIP_BARRIER_LEFT", "SLIP_BARRIER_RIGHT", "SLIP_BARRIER_POWER",
    "REQUIRED_TERMINAL_RETURN_CHECKS",
    "right_load_bw_pct", "load_band_piecewise_linear", "load_band_smooth_quadratic",
    "load_band_reward_v1", "single_step_peak_penalty_v1", "rolling10_complete_windows",
    "rolling10_band_penalty_v1", "contact_quality_gate", "support_com_reward_v1",
    "posture_penalty_v1", "angular_velocity_penalty_v1", "joint_soft_margin_penalty_v1",
    "slip_soft_barrier_penalty_v1", "torque_and_saturation_penalty_v1",
    "residual_smoothness_penalty_v1", "terminal_return_checks_passed",
    "return_home_reward_v1", "aggregate_reward_components_v1", "compute_components_v1",
]
