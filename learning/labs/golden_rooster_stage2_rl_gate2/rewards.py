#!/usr/bin/env python3
"""Gate 2 independent, auditable reward components (initial design weights).

Every component is a separate pure function; the aggregator only sums logged
terms. No component is claimed to be training-validated. Positive terms are
gated by ``safe_mask`` so contact loss / reimpact / fall cannot earn unloading
or return reward. Formal load metric is right_load_BW_pct = 100*right_fn/(m*g);
feet-share is retained only as an auxiliary quantity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from observations import PHASE_ID, PHASE_NAMES, NUM_PHASES

WEIGHT_N_DEFAULT = 7.6551
B_PHASES = ("B_transfer", "B_hold", "B_return")
LOAD_PHASE_WEIGHTS = {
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
# Phase-specific nominal torso references (degrees). These are INITIAL DRAFT
# values derived from L-M1a adj6 nominal phase means; they are not acceptance
# thresholds. A_return/center are deliberately excluded from this B/A posture
# penalty: return uses its own upright return_home_reward component.
PHASE_POSTURE_REF_DEG = {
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
POSTURE_PHASE_WEIGHTS = {
    "init": 0.0,
    "A_transfer": 0.5,
    "A_hold": 0.5,
    "B_transfer": 1.0,
    "B_hold": 1.0,
    "B_return": 0.5,
    "A_hold2": 0.5,
    "A_return": 0.0,  # return is handled by return_home_reward, not B_hold posture
    "center": 0.0,
}


def _tensor(x: Any, *, device=None, dtype=torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype) if (device is not None or dtype != x.dtype) else x
    return torch.as_tensor(x, dtype=dtype, device=device)


def _vec(x: Any, *, device=None) -> torch.Tensor:
    t = _tensor(x, device=device)
    if t.ndim == 0:
        return t.reshape(1)
    if t.ndim == 1:
        return t
    raise ValueError(f"expected scalar or 1D tensor, got {tuple(t.shape)}")


def _phase_ids(phase_ids: Any, n: int, device=None) -> torch.Tensor:
    p = torch.as_tensor(phase_ids, dtype=torch.long, device=device)
    if p.ndim == 0:
        p = p.reshape(1)
    if p.numel() == 1 and n > 1:
        p = p.expand(n)
    if p.shape != (n,):
        raise ValueError(f"phase_ids shape {tuple(p.shape)} != {(n,)}")
    return p


def _phase_weight(phase_ids: torch.Tensor, table: dict[str, float], device=None) -> torch.Tensor:
    w = torch.zeros(NUM_PHASES, dtype=torch.float32, device=device or phase_ids.device)
    for name, val in table.items():
        w[PHASE_ID[name]] = float(val)
    return w[phase_ids]


def _mask(mask: Any | None, n: int, device) -> torch.Tensor:
    if mask is None:
        return torch.ones(n, dtype=torch.bool, device=device)
    m = torch.as_tensor(mask, dtype=torch.bool, device=device)
    if m.ndim == 0:
        m = m.reshape(1).expand(n)
    if m.shape != (n,):
        raise ValueError(f"mask shape {tuple(m.shape)} != {(n,)}")
    return m


# ---------------------------------------------------------------------------
# Basic formal/auxiliary load definitions
# ---------------------------------------------------------------------------
def right_load_bw_pct(right_fn_n: Any, weight_n: float = WEIGHT_N_DEFAULT) -> torch.Tensor:
    """Formal L-M1b load: 100 * right_fn / (sum(body_mass)*9.81)."""
    if float(weight_n) <= 0:
        raise ValueError("weight_n must be positive")
    r = _vec(right_fn_n)
    return 100.0 * r / float(weight_n)


def right_share_feet_pct(left_fn_n: Any, right_fn_n: Any) -> torch.Tensor:
    """Auxiliary diagnostic only; never substitute for right_load_bw_pct."""
    l = _vec(left_fn_n)
    r = _vec(right_fn_n)
    n = max(l.numel(), r.numel())
    l = l.expand(n) if l.numel() == 1 else l
    r = r.expand(n) if r.numel() == 1 else r
    return 100.0 * r / torch.clamp(l + r, min=1e-9)


# ---------------------------------------------------------------------------
# Independent reward components (negative values are penalties)
# ---------------------------------------------------------------------------
def right_load_bw_reward(
    right_fn_n: Any,
    phase_ids: Any,
    safe_mask: Any,
    *,
    weight_n: float = WEIGHT_N_DEFAULT,
    target_load_bw: float = 15.0,
    upper_load_bw: float = 25.0,
    weight: float = 4.0,
) -> torch.Tensor:
    """Dense bounded unloading reward: higher when L is lower toward target.

    score = clamp((upper - L)/(upper - target), -1, 1); capped at target so
    over-unloading (and losing contact) is not rewarded; gated by safe_mask.
    """
    if upper_load_bw <= target_load_bw:
        raise ValueError("upper_load_bw must exceed target_load_bw")
    r = _vec(right_fn_n)
    n = r.numel()
    device = r.device
    L = right_load_bw_pct(r, weight_n)
    p = _phase_ids(phase_ids, n, device)
    m = _mask(safe_mask, n, device)
    score = torch.clamp((float(upper_load_bw) - L) / (float(upper_load_bw) - float(target_load_bw)), -1.0, 1.0)
    pw = _phase_weight(p, LOAD_PHASE_WEIGHTS, device)
    return float(weight) * score * pw * m.float()


def single_step_peak_penalty(
    right_fn_n: Any,
    phase_ids: Any,
    *,
    weight_n: float = WEIGHT_N_DEFAULT,
    peak_soft_bw: float = 18.0,
    scale_bw: float = 5.0,
    weight: float = 1.0,
) -> torch.Tensor:
    """Penalize single-step load above soft cap (more negative when worse)."""
    if scale_bw <= 0:
        raise ValueError("scale_bw must be positive")
    r = _vec(right_fn_n)
    n = r.numel()
    L = right_load_bw_pct(r, weight_n)
    p = _phase_ids(phase_ids, n, r.device)
    excess = torch.relu(L - float(peak_soft_bw))
    pw = _phase_weight(p, LOAD_PHASE_WEIGHTS, r.device)
    return -float(weight) * pw * (excess / float(scale_bw)) ** 2


def rolling10_complete_windows(values: Any) -> torch.Tensor:
    """Return means of complete non-overlapping? No: stride-1 complete windows.

    Input shape (N,T) or (T,). Output shape (N, T-9) for T>=10; for T<10
    returns shape (N,0). No padding, wrapping, interpolation, or partial windows.
    """
    x = _tensor(values)
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if x.ndim != 2:
        raise ValueError("values must be (N,T) or (T,)")
    if x.shape[1] < 10:
        return x.new_empty((x.shape[0], 0))
    windows = x.unfold(dimension=1, size=10, step=1)  # (N, T-9, 10)
    return windows.mean(dim=-1)


def rolling10_peak_penalty(
    last_complete_window_bw: Any | None,
    phase_ids: Any,
    *,
    rolling_soft_bw: float = 12.0,
    scale_bw: float = 5.0,
    weight: float = 0.5,
    weight_n: float = WEIGHT_N_DEFAULT,
) -> torch.Tensor:
    """Penalize latest complete 10-step window mean.

    ``last_complete_window_bw`` must be either None (no complete window yet ->
    zero penalty, no padding) or shape (N,10) containing right_load_BW_pct
    values (or pass ``right_fn`` values with ``already_pct=False``? This API
    takes pct explicitly to avoid ambiguity). Shape (N,!=10) raises.
    """
    if last_complete_window_bw is None:
        # Determine n/device from phase_ids
        p_raw = torch.as_tensor(phase_ids)
        n = 1 if p_raw.ndim == 0 else int(p_raw.shape[0])
        p = _phase_ids(phase_ids, n)
        return torch.zeros(n, dtype=torch.float32, device=p.device)
    w = _tensor(last_complete_window_bw)
    if w.ndim == 1:
        if w.numel() != 10:
            raise ValueError("rolling10 window must contain exactly 10 complete steps; no padding/wrap")
        w = w.unsqueeze(0)
    if w.ndim != 2 or w.shape[1] != 10:
        raise ValueError(f"rolling10 window must be (N,10), got {tuple(w.shape)}; no padding/wrap")
    n = w.shape[0]
    if not bool(torch.isfinite(w).all()):
        raise ValueError("rolling10 window contains non-finite values")
    p = _phase_ids(phase_ids, n, w.device)
    mean10 = w.mean(dim=1)
    excess = torch.relu(mean10 - float(rolling_soft_bw))
    pw = _phase_weight(p, LOAD_PHASE_WEIGHTS, w.device)
    return -float(weight) * pw * (excess / float(scale_bw)) ** 2


def select_com_support_margin(
    phase_ids: Any,
    com_margin_left_mm: Any,
    com_margin_double_mm: Any | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (selected COM margin mm, is_left_foot_support bool tensor).

    B_hold uses the left-foot support polygon margin. All other phases use
    double-support polygon margin when provided; if absent they are marked
    not-left-foot and margin is NaN (no accidental reuse of left-only margin).
    """
    left = _vec(com_margin_left_mm)
    n = left.numel()
    device = left.device
    p = _phase_ids(phase_ids, n, device)
    is_b_hold = p == PHASE_ID["B_hold"]
    if com_margin_double_mm is None:
        double = torch.full((n,), float("nan"), dtype=torch.float32, device=device)
    else:
        double = _vec(com_margin_double_mm).to(device=device, dtype=torch.float32)
        if double.numel() == 1 and n > 1:
            double = double.expand(n)
        if double.numel() != n:
            raise ValueError("com_margin_double_mm length mismatch")
    selected = torch.where(is_b_hold, left, double)
    return selected, is_b_hold


def left_support_and_com_margin_reward(
    phase_ids: Any,
    left_fn_n: Any,
    right_fn_n: Any,
    com_margin_left_mm: Any,
    com_margin_double_mm: Any | None,
    safe_mask: Any,
    *,
    target_margin_left_mm: float = 1.0,
    target_margin_double_mm: float = 1.0,
    weight_support: float = 0.5,
    weight_margin: float = 2.0,
) -> torch.Tensor:
    """Phase-aware support/COM reward.

    B_hold: left-foot support share + left-foot COM margin (target default1mm).
    Non-B_hold: double-support margin (never left-only margin). Positive terms
    are gated by safe_mask; missing double margin yields zero (not fake).
    """
    l = _vec(left_fn_n)
    r = _vec(right_fn_n)
    n = l.numel()
    if r.numel() == 1 and n > 1:
        r = r.expand(n)
    if l.numel() == 1 and n > 1:
        l = l.expand(n)
    device = l.device
    p = _phase_ids(phase_ids, n, device)
    m = _mask(safe_mask, n, device)
    left = _vec(com_margin_left_mm).to(device)
    left = left.expand(n) if left.numel() == 1 else left
    double = None if com_margin_double_mm is None else _vec(com_margin_double_mm).to(device)
    if double is not None and double.numel() == 1 and n > 1:
        double = double.expand(n)
    is_b_hold = p == PHASE_ID["B_hold"]
    left_share = torch.clamp((l / torch.clamp(l + r, min=1e-9) - 0.5) / 0.5, 0.0, 1.0)
    support_term = torch.where(is_b_hold, left_share, torch.zeros_like(left_share))
    margin_left_term = torch.clamp(left / float(target_margin_left_mm), -1.0, 1.0)
    if double is None:
        margin_double_term = torch.zeros(n, dtype=torch.float32, device=device)
    else:
        margin_double_term = torch.clamp(double / float(target_margin_double_mm), -1.0, 1.0)
    margin_term = torch.where(is_b_hold, margin_left_term, margin_double_term)
    return m.float() * (float(weight_support) * support_term + float(weight_margin) * margin_term)


def phase_aware_torso_posture_penalty(
    phase_ids: Any,
    roll_deg: Any,
    pitch_deg: Any,
    safe_mask: Any,
    *,
    references: dict[str, tuple[float, float]] | None = None,
    sigma_roll_deg: float = 5.0,
    sigma_pitch_deg: float = 3.0,
    weight: float = 0.5,
) -> torch.Tensor:
    """Negative quadratic posture deviation from phase-specific references.

    A_return/center have phase weight 0 so they never inherit B_hold posture
    reward; return upright reward is handled separately.
    """
    refs = PHASE_POSTURE_REF_DEG if references is None else references
    roll = _vec(roll_deg)
    pitch = _vec(pitch_deg)
    n = roll.numel()
    if pitch.numel() == 1 and n > 1:
        pitch = pitch.expand(n)
    if pitch.numel() != n:
        raise ValueError("roll/pitch length mismatch")
    device = roll.device
    p = _phase_ids(phase_ids, n, device)
    m = _mask(safe_mask, n, device)
    ref_r = torch.zeros(NUM_PHASES, dtype=torch.float32, device=device)
    ref_p = torch.zeros(NUM_PHASES, dtype=torch.float32, device=device)
    for i, name in enumerate(PHASE_NAMES):
        rv, pv = refs.get(name, (0.0, 0.0))
        ref_r[i] = float(rv)
        ref_p[i] = float(pv)
    pw = _phase_weight(p, POSTURE_PHASE_WEIGHTS, device)
    d2 = ((roll - ref_r[p]) / float(sigma_roll_deg)) ** 2 + ((pitch - ref_p[p]) / float(sigma_pitch_deg)) ** 2
    return -float(weight) * d2 * pw * m.float()


def angular_velocity_penalty(
    ang_vel_xy: Any,
    phase_ids: Any,
    safe_mask: Any,
    *,
    scale_rad_s: float = 1.0,
    weight: float = 0.15,
) -> torch.Tensor:
    """Negative squared body xy angular rate, gated by safe_mask."""
    a = _tensor(ang_vel_xy)
    if a.ndim == 1:
        if a.numel() == 2:
            a = a.unsqueeze(0)
        elif a.numel() % 2 == 0:
            a = a.reshape(-1, 2)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"ang_vel_xy must be (N,2), got {tuple(a.shape)}")
    n = a.shape[0]
    m = _mask(safe_mask, n, a.device)
    p = _phase_ids(phase_ids, n, a.device)
    # phase-independent base weight1; keep phase arg for future mask/log consistency
    _ = p
    return -float(weight) * (a.pow(2).sum(dim=1) / (float(scale_rad_s) ** 2)) * m.float()


def joint_soft_margin_penalty(
    soft_margin_rad: Any,
    *,
    warn_rad: float = 0.06,
    scale_rad: float = 0.03,
    weight: float = 1.0,
) -> torch.Tensor:
    """Negative barrier on actual joint soft margin (lower margin -> worse)."""
    s = _tensor(soft_margin_rad)
    if s.ndim == 1:
        s = s.unsqueeze(1)
    if s.ndim != 2:
        raise ValueError("soft_margin_rad must be (N,J) or (N,)")
    excess = torch.relu(float(warn_rad) - s)
    per_joint = (excess / float(scale_rad)) ** 2
    return -float(weight) * per_joint.mean(dim=1)


def foot_slip_penalty(
    lslip_mm: Any,
    rslip_mm: Any,
    *,
    weight_left: float = 0.3,
    weight_right: float = 0.5,
    scale_mm: float = 5.0,
) -> torch.Tensor:
    """Negative quadratic foot slip normalized by 5mm official limit."""
    l = _vec(lslip_mm)
    r = _vec(rslip_mm)
    n = max(l.numel(), r.numel())
    l = l.expand(n) if l.numel() == 1 else l
    r = r.expand(n) if r.numel() == 1 else r
    if l.numel() != r.numel():
        raise ValueError("slip length mismatch")
    return -float(weight_left) * (l / float(scale_mm)) ** 2 - float(weight_right) * (r / float(scale_mm)) ** 2


def torque_and_saturation_penalty(
    max_ratio: Any,
    sat99: Any,
    *,
    torque_soft: float = 0.25,
    torque_scale: float = 0.05,
    weight_torque: float = 0.3,
    weight_sat: float = 0.1,
) -> torch.Tensor:
    """Negative torque-ratio excess and 99%-saturation count penalty."""
    mr = _vec(max_ratio)
    s = _vec(sat99).to(mr.device, dtype=mr.dtype)
    if s.numel() == 1 and mr.numel() > 1:
        s = s.expand(mr.numel())
    if s.numel() != mr.numel():
        raise ValueError("torque/sat length mismatch")
    return -float(weight_torque) * (torch.relu(mr - float(torque_soft)) / float(torque_scale)) ** 2 - float(weight_sat) * s


def residual_smoothness_penalty(
    prev_residual_u: Any,
    curr_residual_u: Any,
    *,
    weight: float = 0.10,
) -> torch.Tensor:
    """Negative mean squared change of normalized residual u (14D)."""
    a = _tensor(prev_residual_u)
    b = _tensor(curr_residual_u).to(a.device, dtype=a.dtype)
    if a.ndim == 1:
        a = a.unsqueeze(0)
    if b.ndim == 1:
        b = b.unsqueeze(0)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 14:
        raise ValueError("prev/curr residual must share shape (N,14)")
    return -float(weight) * (b - a).pow(2).mean(dim=1)


def return_home_reward(
    phase_ids: Any,
    com_x_mm: Any,
    com_y_mm: Any,
    home_com_x_mm: Any,
    home_com_y_mm: Any,
    roll_deg: Any,
    pitch_deg: Any,
    left_cnt: Any,
    right_cnt: Any,
    safe_mask: Any,
    *,
    sigma_xy_mm: float = 4.0,
    sigma_ang_deg: float = 1.5,
    weight: float = 2.0,
    phase_weights: dict[str, float] | None = None,
    is_terminal: Any = False,
    terminal_checks_pass: Any = False,
    terminal_bonus: float = 5.0,
) -> torch.Tensor:
    """Return-to-HOME reward only in A_return/center with both contacts safe.

    Uses its own upright/position tolerances; does not use B_hold posture
    reference or B_hold load phase masks.
    """
    x = _vec(com_x_mm)
    n = x.numel()
    device = x.device
    y = _vec(com_y_mm).to(device)
    hx = _vec(home_com_x_mm).to(device)
    hy = _vec(home_com_y_mm).to(device)
    roll = _vec(roll_deg).to(device)
    pitch = _vec(pitch_deg).to(device)
    lc = _vec(left_cnt).to(device)
    rc = _vec(right_cnt).to(device)
    for name, v in (("y", y), ("hx", hx), ("hy", hy), ("roll", roll), ("pitch", pitch), ("lc", lc), ("rc", rc)):
        if v.numel() == 1 and n > 1:
            v = v.expand(n)
        if v.numel() != n:
            raise ValueError(f"{name} length mismatch")
    # assign expanded locals back via dict-like stack
    p = _phase_ids(phase_ids, n, device)
    m = _mask(safe_mask, n, device)
    is_ret = (p == PHASE_ID["A_return"]) | (p == PHASE_ID["center"])
    both = (lc > 0) & (rc > 0)
    d2 = ((x - hx) ** 2 + (y - hy) ** 2) / (2.0 * float(sigma_xy_mm) ** 2)
    a2 = (roll ** 2 + pitch ** 2) / (2.0 * float(sigma_ang_deg) ** 2)
    base = torch.exp(-d2 - a2)
    pw_table = {"A_return": 0.5, "center": 1.0} if phase_weights is None else phase_weights
    pw = _phase_weight(p, pw_table, device)
    out = float(weight) * base * pw * (is_ret & both & m).float()
    if isinstance(is_terminal, (bool, int)) and bool(is_terminal):
        term_mask = torch.ones(n, dtype=torch.bool, device=device)
    else:
        term_mask = torch.as_tensor(is_terminal, dtype=torch.bool, device=device)
        if term_mask.ndim == 0:
            term_mask = term_mask.reshape(1).expand(n)
    pass_mask = torch.as_tensor(terminal_checks_pass, dtype=torch.bool, device=device)
    if pass_mask.ndim == 0:
        pass_mask = pass_mask.reshape(1).expand(n)
    out = out + float(terminal_bonus) * (term_mask & pass_mask & is_ret & both & m).float()
    return out


@dataclass
class RewardWeights:
    """Initial design weights only; not claimed training-validated."""
    load_weight: float = 4.0
    peak_single_weight: float = 1.0
    peak_roll10_weight: float = 0.5
    support_weight: float = 0.5
    margin_weight: float = 2.0
    posture_weight: float = 0.5
    angvel_weight: float = 0.15
    soft_margin_weight: float = 1.0
    slip_left_weight: float = 0.3
    slip_right_weight: float = 0.5
    torque_weight: float = 0.3
    sat_weight: float = 0.1
    residual_smoothness_weight: float = 0.10
    return_weight: float = 2.0
    return_terminal_bonus: float = 5.0


def aggregate_reward_components(components: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Sum separately logged components; does not hide individual terms."""
    if not components:
        raise ValueError("components empty")
    keys = list(components.keys())
    total = components[keys[0]].clone()
    for k in keys[1:]:
        v = components[k]
        if v.shape != total.shape:
            raise ValueError(f"reward component {k} shape {tuple(v.shape)} != {tuple(total.shape)}")
        total = total + v
    return total, dict(components)


__all__ = [
    "WEIGHT_N_DEFAULT",
    "PHASE_POSTURE_REF_DEG",
    "POSTURE_PHASE_WEIGHTS",
    "LOAD_PHASE_WEIGHTS",
    "RewardWeights",
    "right_load_bw_pct",
    "right_share_feet_pct",
    "right_load_bw_reward",
    "single_step_peak_penalty",
    "rolling10_complete_windows",
    "rolling10_peak_penalty",
    "select_com_support_margin",
    "left_support_and_com_margin_reward",
    "phase_aware_torso_posture_penalty",
    "angular_velocity_penalty",
    "joint_soft_margin_penalty",
    "foot_slip_penalty",
    "torque_and_saturation_penalty",
    "residual_smoothness_penalty",
    "return_home_reward",
    "aggregate_reward_components",
]
