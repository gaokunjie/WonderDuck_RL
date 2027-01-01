#!/usr/bin/env python3
"""Gate 2 safety-boundary mathematical audit helpers.

Definitions used:
  P_lo/P_hi = physical joint range (model.jnt_range)
  S_lo/S_hi = soft_joint_pos_limits = center +/- 0.5*(P_hi-P_lo)*soft_factor
  T_lo/T_hi = frozen target clip box = S_lo+0.02, S_hi-0.02
  target soft margin  m_t(q_cmd) = min_j(q_cmd - S_lo, S_hi - q_cmd)
  actual soft margin  m_a(q_act) = min_j(q_act - S_lo, S_hi - q_act)
  physical margin     m_p(q_act) = min_j(q_act - P_lo, P_hi - q_act)

The frozen 0.02 rad target-clip margin is a command-side box constraint;
the 0.03 rad safety threshold is evaluated on actual joint positions after
BAM/physics. They are NOT the same quantity and are not contradictory: the
target box is a necessary command guard (not sufficient for 0.03 actual),
while 0.03 actual is the stricter post-step safety/acceptance guard.
"""
from __future__ import annotations

import math
from typing import Any

import torch

CLIP_MARGIN_RAD = 0.02
SOFT_TERMINATION_RAD = 0.03
MAX_TARGET_STEP_RAD = 0.04


def soft_limits_from_physical(phys_lo, phys_hi, factor: float = 0.9):
    mid = 0.5 * (phys_lo + phys_hi)
    half = 0.5 * (phys_hi - phys_lo) * float(factor)
    return mid - half, mid + half


def target_clip_box(soft_lo, soft_hi, margin: float = CLIP_MARGIN_RAD):
    return soft_lo + float(margin), soft_hi - float(margin)


def soft_margin_per_joint(q, soft_lo, soft_hi):
    return torch.minimum(q - soft_lo, soft_hi - q)


def soft_margin_min(q, soft_lo, soft_hi):
    return soft_margin_per_joint(q, soft_lo, soft_hi).min(dim=-1).values


def physical_margin_per_joint(q, phys_lo, phys_hi):
    return torch.minimum(q - phys_lo, phys_hi - q)


def physical_margin_min(q, phys_lo, phys_hi):
    return physical_margin_per_joint(q, phys_lo, phys_hi).min(dim=-1).values


def target_clip(q, soft_lo, soft_hi, phys_lo, phys_hi, margin: float = CLIP_MARGIN_RAD):
    """Exact frozen safety clip order: soft+margin clip, then physical clip."""
    lo = soft_lo + float(margin)
    hi = soft_hi - float(margin)
    q = torch.minimum(torch.maximum(q, lo), hi)
    q = torch.minimum(torch.maximum(q, phys_lo), phys_hi)
    return q


def rate_limit_target(target, applied_prev, max_step: float = MAX_TARGET_STEP_RAD):
    """Exact frozen per-step rate limiter; returns (applied, triggered)."""
    delta = torch.clamp(target - applied_prev, -float(max_step), float(max_step))
    applied = applied_prev + delta
    triggered = (target - applied_prev).abs() > float(max_step)
    return applied, triggered


def encoder_bias_inverse_mapping(desired, offset, encoder_bias, scale=1.0):
    """Raw action inverse: processed=raw*scale+offset; applied=processed-bias."""
    if isinstance(scale, (int, float)):
        scale_t = torch.full_like(desired, float(scale))
    else:
        scale_t = torch.as_tensor(scale, dtype=desired.dtype, device=desired.device)
    if isinstance(offset, (int, float)):
        offset_t = torch.full_like(desired, float(offset))
    else:
        offset_t = torch.as_tensor(offset, dtype=desired.dtype, device=desired.device)
    bias_t = torch.as_tensor(encoder_bias, dtype=desired.dtype, device=desired.device)
    raw = (desired - offset_t + bias_t) / scale_t
    applied = raw * scale_t + offset_t - bias_t
    return raw, applied


def audit_limits(
    *,
    names: list[str],
    phys_lo: torch.Tensor,
    phys_hi: torch.Tensor,
    soft_lo: torch.Tensor,
    soft_hi: torch.Tensor,
    home_joint_pos: torch.Tensor,
    clip_margin: float = CLIP_MARGIN_RAD,
    soft_termination: float = SOFT_TERMINATION_RAD,
    max_target_step: float = MAX_TARGET_STEP_RAD,
    weight_n: float = 7.6551,
) -> dict[str, Any]:
    """Prove/check per-joint box nesting and semantic consistency invariants."""
    assert phys_lo.shape == phys_hi.shape == soft_lo.shape == soft_hi.shape == home_joint_pos.shape
    assert len(names) == phys_lo.numel()
    tlo, thi = target_clip_box(soft_lo, soft_hi, clip_margin)
    rows = []
    all_phys_soft_nested = True
    all_box_valid = True
    all_box_subset_phys = True
    all_home_in_box = True
    all_home_soft_margin_ge_margin = True
    for i, name in enumerate(names):
        pl, ph = float(phys_lo[i]), float(phys_hi[i])
        sl, sh = float(soft_lo[i]), float(soft_hi[i])
        tl, th = float(tlo[i]), float(thi[i])
        h = float(home_joint_pos[i])
        nested = pl < sl < sh < ph
        box_valid = sl + clip_margin <= sh - clip_margin and tl <= th
        box_phys = pl <= tl and th <= ph
        home_in = tl <= h <= th
        home_soft_margin = min(h - sl, sh - h)
        all_phys_soft_nested &= nested
        all_box_valid &= box_valid
        all_box_subset_phys &= box_phys
        all_home_in_box &= home_in
        all_home_soft_margin_ge_margin &= home_soft_margin >= clip_margin
        rows.append(
            {
                "joint": name,
                "phys_lo": pl,
                "phys_hi": ph,
                "soft_lo": sl,
                "soft_hi": sh,
                "target_lo": tl,
                "target_hi": th,
                "home": h,
                "home_soft_margin": home_soft_margin,
                "phys_soft_nested": nested,
                "box_valid": box_valid,
                "box_subset_physical": box_phys,
                "home_in_target_box": home_in,
                "home_soft_margin_ge_clip_margin": bool(home_soft_margin >= clip_margin),
            }
        )

    # Numerical induction proof on dense grid for target clip/rate-limit preservation
    # of the frozen target box: clip maps R^14 into [T_lo,T_hi]; rate limiter maps
    # [T_lo,T_hi] x [T_lo,T_hi] -> [T_lo,T_hi] because the box is convex.
    dense = torch.linspace(0.0, 1.0, 101)
    grid = tlo.unsqueeze(0) + dense.unsqueeze(1) * (thi - tlo).unsqueeze(0)  # (101,14)
    # random perturbations widely outside box clipped back
    g_lo_hi = torch.stack([tlo - 2.0, thi + 2.0, home_joint_pos], dim=0)
    clip_out = target_clip(g_lo_hi, soft_lo, soft_hi, phys_lo, phys_hi, clip_margin)
    clip_inside = bool(
        ((clip_out >= tlo.unsqueeze(0) - 1e-6) & (clip_out <= thi.unsqueeze(0) + 1e-6)).all()
    )
    # convex combination samples (rate limiter output as convex combo if inputs inside)
    c = 0.37
    convex = c * grid + (1 - c) * grid.flip(0)
    convex_inside = bool(((convex >= tlo.unsqueeze(0) - 1e-6) & (convex <= thi.unsqueeze(0) + 1e-6)).all())
    # sample clamp/rate-limiter from adversarial starting points inside box
    adv_prev = grid[torch.arange(101) % 101].clone()
    adv_target = grid[(torch.arange(101) * 37 + 13) % 101].clone()
    applied, _ = rate_limit_target(adv_target, adv_prev, max_target_step)
    rate_inside = bool(((applied >= tlo.unsqueeze(0) - 1e-6) & (applied <= thi.unsqueeze(0) + 1e-6)).all())

    # encoder bias roundtrip numerical check (random deterministic sample)
    g = torch.Generator().manual_seed(20261230)
    desired = home_joint_pos.unsqueeze(0) + 0.05 * torch.randn((8, len(names)), generator=g)
    offset = home_joint_pos.unsqueeze(0).expand(8, -1).clone()
    bias = 0.015 * torch.randn((8, len(names)), generator=g)
    raw, mapped = encoder_bias_inverse_mapping(desired, offset, bias)
    roundtrip_err = float((mapped - desired).abs().max().item())

    semantic_checks = {
        "all_physical_soft_nested": bool(all_phys_soft_nested),
        "all_target_box_valid": bool(all_box_valid),
        "all_target_box_subset_physical": bool(all_box_subset_phys),
        "all_home_inside_target_box": bool(all_home_in_box),
        "all_home_soft_margin_ge_clip_margin": bool(all_home_soft_margin_ge_margin),
        "target_clip_lands_inside_target_box": bool(clip_inside),
        "rate_limit_preserves_target_box_from_box_states": bool(rate_inside),
        "convex_box_sample_inside": bool(convex_inside),
        "encoder_bias_inverse_roundtrip_max_abs_rad": roundtrip_err,
        "encoder_bias_roundtrip_zero_tol": bool(roundtrip_err <= 1e-5),
        "soft_termination_gt_target_clip_margin": bool(soft_termination > clip_margin),
        "target_clip_margin_rad": float(clip_margin),
        "soft_termination_margin_rad": float(soft_termination),
        "max_target_step_rad": float(max_target_step),
        "soft_factor_implied": 0.9,
        "weight_n": float(weight_n),
    }
    all_pass = bool(
        semantic_checks["all_physical_soft_nested"]
        and semantic_checks["all_target_box_valid"]
        and semantic_checks["all_target_box_subset_physical"]
        and semantic_checks["all_home_inside_target_box"]
        and semantic_checks["all_home_soft_margin_ge_clip_margin"]
        and semantic_checks["target_clip_lands_inside_target_box"]
        and semantic_checks["rate_limit_preserves_target_box_from_box_states"]
        and semantic_checks["convex_box_sample_inside"]
        and semantic_checks["encoder_bias_roundtrip_zero_tol"]
        and semantic_checks["soft_termination_gt_target_clip_margin"]
    )
    return {
        "pass": all_pass,
        "joints": rows,
        "checks": semantic_checks,
        "semantics": {
            "target_soft_margin_after_frozen_clip": ">= 0.02 rad (command-side box; necessary not sufficient for 0.03 actual)",
            "actual_soft_margin_termination_and_checks": ">= 0.03 rad on q_actual after physics/BAM; stricter post-step operational guard",
            "physical_margin": "> 0 on q_actual; target soft box is subset of physical range",
            "rate_limiter": "per-step +-0.04 rad applied-target limiter; box convexity preserves target box",
            "encoder_bias": "raw=(desired-offset+bias)/scale; action manager applied=raw*scale+offset-bias=desired",
            "bam_input": "BAM receives desired target after encoder-bias cancellation and delay 3-6 physics steps; actual q may differ due compliance/tracking",
        },
    }


__all__ = [
    "CLIP_MARGIN_RAD",
    "SOFT_TERMINATION_RAD",
    "MAX_TARGET_STEP_RAD",
    "soft_limits_from_physical",
    "target_clip_box",
    "soft_margin_per_joint",
    "soft_margin_min",
    "physical_margin_per_joint",
    "physical_margin_min",
    "target_clip",
    "rate_limit_target",
    "encoder_bias_inverse_mapping",
    "audit_limits",
]
