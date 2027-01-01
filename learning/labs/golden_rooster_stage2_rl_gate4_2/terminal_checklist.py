#!/usr/bin/env python3
"""Gate 4.2 online terminal checklist accumulator (20 items, fail-closed).

Mirrors Gate4.1 REQUIRED_TERMINAL_RETURN_CHECKS exactly and maps each item to
the frozen Gate2 original-21 evaluator. Does not modify evaluator, checks or
thresholds. Incomplete/missing/nonfinite data yields False (fail-closed).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GATE41 = HERE.parent / "golden_rooster_stage2_rl_gate4_1"
GATE2 = HERE.parent / "golden_rooster_stage2_rl_gate2"
for p in (str(GATE41), str(GATE2)):
    if p not in sys.path:
        sys.path.insert(0, p)
import reward_v1 as REW_V1  # noqa: E402

CHECKLIST_KEYS = tuple(REW_V1.REQUIRED_TERMINAL_RETURN_CHECKS)
assert len(CHECKLIST_KEYS) == 20

CHECKLIST_TO_OFFICIAL21: dict[str, list[str]] = {
    "complete_780": [],
    "timeout_not_safety_termination": [],
    "both_feet_contact_force_final": ["return_center_both_feet_contact"],
    "com_xy_residual_le_2mm": ["return_center_x_residual_le_2mm", "return_center_y_residual_le_2mm"],
    "roll_pitch_le_3deg_final": ["return_center_roll_le_3deg", "return_center_pitch_le_3deg"],
    "whole_soft_margin_ge_0p03": ["all_joint_soft_margin_ge_0p03rad_whole_run"],
    "hold_left_hip_roll_soft_ge_0p03": ["left_hip_roll_soft_margin_ge_0p03rad"],
    "physical_margin_gt_0": ["min_physical_margin_gt_0"],
    "max_torque_ratio_le_0p30": ["max_torque_ratio_le_0p30"],
    "sat99_count_zero": ["no_actuator_saturation_99"],
    "other_body_contact_zero": ["no_other_body_ground_contact"],
    "self_collision_zero": ["no_self_collision_sensor"],
    "finite_all_steps": ["no_nan_or_nonfinite"],
    "tilt_max_le_35deg": ["max_tilt_le_35deg"],
    "slip_left_le_5mm": ["max_slip_le_5mm"],
    "slip_right_le_5mm": ["max_slip_le_5mm"],
    "no_contact_loss_whole": [],
    "no_reimpact_whole": [],
    "hold_com_margin_min_ge_0mm": ["hold_com_margin_min_ge_0mm"],
    "hold_com_margin_mean_ge_1mm": ["hold_com_margin_mean_ge_1p0mm"],
}

OFFICIAL21_NOT_IN_CHECKLIST = (
    "hold_right_load_lt_50pct_bw",
    "hold_left_is_primary_support_gt_50pct",
    "hold_right_foot_in_contact_light",
    "all_joint_soft_margin_ge_0p03rad",
)
CHECKLIST_NOT_IN_OFFICIAL21 = (
    "complete_780",
    "timeout_not_safety_termination",
    "no_contact_loss_whole",
    "no_reimpact_whole",
)
MAPPING_NOTES = {
    "complete_780": "episode integrity prerequisite; evaluator exposes step_count_matches_expected, original-21 are false if incomplete",
    "timeout_not_safety_termination": "evaluator complete_780/terminated_safety fields, not one of original 21 check names",
    "no_contact_loss_whole": "safety termination criterion unexpected_contact_loss and T15 contact-loss diagnostics; no original-21 check",
    "no_reimpact_whole": "safety termination criterion reimpact; no original-21 check",
    "slip_left_le_5mm": "official max_slip_le_5mm is max(left,right)<=5; checklist splits left/right",
    "slip_right_le_5mm": "official max_slip_le_5mm is max(left,right)<=5; checklist splits left/right",
    "com_xy_residual_le_2mm": "combines official x_residual and y_residual <=2mm",
    "roll_pitch_le_3deg_final": "combines official roll and pitch <=3deg",
    "whole_soft_margin_ge_0p03": "official whole-run min soft; implies hold soft check all_joint_soft_margin_ge_0p03rad",
    "all_joint_soft_margin_ge_0p03rad": "hold soft check; implied by whole_soft_margin_ge_0p03 (not a separate checklist item)",
    "hold_right_load_lt_50pct_bw": "performance check (feet-share load) deliberately not in return-safety terminal bonus checklist; T15 evaluated separately",
    "hold_left_is_primary_support_gt_50pct": "performance check (feet-share primary support) deliberately not in terminal bonus checklist",
    "hold_right_foot_in_contact_light": "performance/contact check not in checklist; no_contact_loss_whole and both_feet_contact_force_final are different safety items",
}


def _device_tensor(x: Any, n: int, device, dtype=torch.float32, name="x") -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.to(device=device, dtype=dtype)
    else:
        t = torch.as_tensor(x, dtype=dtype, device=device)
    if t.ndim == 0:
        t = t.reshape(1).expand(n)
    elif t.ndim == 1 and t.numel() == 1 and n > 1:
        t = t.expand(n)
    elif t.ndim == 1 and t.numel() != n:
        raise ValueError(f"{name} length {t.numel()} != {n}")
    if t.shape[0] != n:
        raise ValueError(f"{name} batch {t.shape[0]} != {n}")
    return t


def _bool_tensor(x: Any, n: int, device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.to(device=device)
    else:
        t = torch.as_tensor(x, device=device)
    if t.ndim == 0:
        t = t.reshape(1).expand(n)
    elif t.ndim == 1 and t.numel() == 1 and n > 1:
        t = t.expand(n)
    elif t.ndim == 1 and t.numel() != n:
        raise ValueError(f"bool length {t.numel()} != {n}")
    if t.dtype != torch.bool:
        t = t.bool()
    if t.shape[0] != n:
        raise ValueError(f"bool batch {t.shape[0]} != {n}")
    return t


class TerminalChecklistAccumulator:
    """Per-env online accumulator for all 20 terminal checklist items."""

    def __init__(self, num_envs: int, device, *, weight_n: float = 7.6551, max_steps: int = 780):
        self.n = int(num_envs)
        self.device = torch.device(device)
        self.weight_n = float(weight_n)
        self.max_steps = int(max_steps)
        self._init_buffers()
        self.initial_com_x = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        self.initial_com_y = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        self.reset_envs(torch.arange(self.n, dtype=torch.long, device=self.device))

    def reset_envs(self, env_ids: torch.Tensor | None = None, *, init_com_x: Any | None = None, init_com_y: Any | None = None):
        ids = torch.arange(self.n, dtype=torch.long, device=self.device) if env_ids is None else env_ids.to(self.device).long().reshape(-1)
        n = ids.numel()
        if init_com_x is not None:
            icx = _device_tensor(init_com_x, n, self.device, name="init_com_x")
            icy = _device_tensor(init_com_y, n, self.device, name="init_com_y")
            self.initial_com_x[ids] = icx
            self.initial_com_y[ids] = icy
        else:
            self.initial_com_x[ids] = 0.0
            self.initial_com_y[ids] = 0.0
        self.step_count[ids] = 0
        self.finite_all[ids] = True
        self.soft_min_whole[ids] = float("inf")
        self.soft_min_hold[ids] = float("inf")
        self.lhr_soft_min_hold[ids] = float("inf")
        self.phys_min[ids] = float("inf")
        self.torque_max[ids] = 0.0
        self.sat99_any[ids] = False
        self.other_any[ids] = False
        self.self_any[ids] = False
        self.tilt_max[ids] = 0.0
        self.lslip_max[ids] = 0.0
        self.rslip_max[ids] = 0.0
        self.contact_loss_any[ids] = False
        self.reimpact_any[ids] = False
        self.hold_steps[ids] = 0
        self.hold_com_sum[ids] = 0.0
        self.hold_com_min[ids] = float("inf")
        self.final_com_x[ids] = 0.0
        self.final_com_y[ids] = 0.0
        self.final_roll[ids] = 0.0
        self.final_pitch[ids] = 0.0
        self.final_left_fn[ids] = 0.0
        self.final_right_fn[ids] = 0.0
        self.final_left_cnt[ids] = 0.0
        self.final_right_cnt[ids] = 0.0
        self.prev_lc[ids] = 0.0
        self.prev_rc[ids] = 0.0
        self.prev_lf[ids] = 0.0
        self.prev_rf[ids] = 0.0

    def _init_buffers(self):
        n, d = self.n, self.device
        self.step_count = torch.zeros(n, dtype=torch.long, device=d)
        self.finite_all = torch.ones(n, dtype=torch.bool, device=d)
        self.soft_min_whole = torch.full((n,), float("inf"), device=d)
        self.soft_min_hold = torch.full((n,), float("inf"), device=d)
        self.lhr_soft_min_hold = torch.full((n,), float("inf"), device=d)
        self.phys_min = torch.full((n,), float("inf"), device=d)
        self.torque_max = torch.zeros(n, device=d)
        self.sat99_any = torch.zeros(n, dtype=torch.bool, device=d)
        self.other_any = torch.zeros(n, dtype=torch.bool, device=d)
        self.self_any = torch.zeros(n, dtype=torch.bool, device=d)
        self.tilt_max = torch.zeros(n, device=d)
        self.lslip_max = torch.zeros(n, device=d)
        self.rslip_max = torch.zeros(n, device=d)
        self.contact_loss_any = torch.zeros(n, dtype=torch.bool, device=d)
        self.reimpact_any = torch.zeros(n, dtype=torch.bool, device=d)
        self.hold_steps = torch.zeros(n, dtype=torch.long, device=d)
        self.hold_com_sum = torch.zeros(n, device=d)
        self.hold_com_min = torch.full((n,), float("inf"), device=d)
        self.final_com_x = torch.zeros(n, device=d)
        self.final_com_y = torch.zeros(n, device=d)
        self.final_roll = torch.zeros(n, device=d)
        self.final_pitch = torch.zeros(n, device=d)
        self.final_left_fn = torch.zeros(n, device=d)
        self.final_right_fn = torch.zeros(n, device=d)
        self.final_left_cnt = torch.zeros(n, device=d)
        self.final_right_cnt = torch.zeros(n, device=d)
        self.prev_lc = torch.zeros(n, device=d)
        self.prev_rc = torch.zeros(n, device=d)
        self.prev_lf = torch.zeros(n, device=d)
        self.prev_rf = torch.zeros(n, device=d)

    def update(
        self,
        *,
        phase_ids: Any,
        com_x_mm: Any,
        com_y_mm: Any,
        roll_deg: Any,
        pitch_deg: Any,
        tilt_deg: Any,
        left_fn: Any,
        right_fn: Any,
        left_cnt: Any,
        right_cnt: Any,
        com_margin_left_mm: Any,
        soft_min_rad: Any,
        lhr_soft_rad: Any,
        phys_min_rad: Any,
        max_torque_ratio: Any,
        sat99_count: Any,
        other_count: Any,
        self_collision: Any,
        lslip_mm: Any,
        rslip_mm: Any,
        finite_step: Any,
        b_hold_id: int = 4,
    ) -> dict[str, Any]:
        n, d = self.n, self.device
        p = torch.as_tensor(phase_ids, dtype=torch.long, device=d).reshape(-1)
        if p.numel() == 1 and n > 1:
            p = p.expand(n)
        cx = _device_tensor(com_x_mm, n, d, name="com_x_mm")
        cy = _device_tensor(com_y_mm, n, d, name="com_y_mm")
        roll = _device_tensor(roll_deg, n, d, name="roll_deg")
        pitch = _device_tensor(pitch_deg, n, d, name="pitch_deg")
        tilt = _device_tensor(tilt_deg, n, d, name="tilt_deg")
        lfn = _device_tensor(left_fn, n, d, name="left_fn")
        rfn = _device_tensor(right_fn, n, d, name="right_fn")
        lc = _device_tensor(left_cnt, n, d, name="left_cnt")
        rc = _device_tensor(right_cnt, n, d, name="right_cnt")
        margin = _device_tensor(com_margin_left_mm, n, d, name="com_margin_left_mm")
        soft = _device_tensor(soft_min_rad, n, d, name="soft_min_rad")
        lhr = _device_tensor(lhr_soft_rad, n, d, name="lhr_soft_rad")
        phys = _device_tensor(phys_min_rad, n, d, name="phys_min_rad")
        tq = _device_tensor(max_torque_ratio, n, d, name="max_torque_ratio")
        sat = _device_tensor(sat99_count, n, d, name="sat99_count")
        other = _device_tensor(other_count, n, d, name="other_count")
        selfc = _device_tensor(self_collision, n, d, name="self_collision")
        lsl = _device_tensor(lslip_mm, n, d, name="lslip_mm")
        rsl = _device_tensor(rslip_mm, n, d, name="rslip_mm")
        fin = _bool_tensor(finite_step, n, d)
        first_step = self.step_count == 0
        hold = p == int(b_hold_id)
        # reimpact: skip first episode step, otherwise same formula as Gate2/Gate4.1
        re_l = (~first_step) & (((self.prev_lc <= 0) & (lc > 0)) | ((self.prev_lf <= 1e-6) & (lfn > 0.05 * self.weight_n)))
        re_r = (~first_step) & (((self.prev_rc <= 0) & (rc > 0)) | ((self.prev_rf <= 1e-6) & (rfn > 0.05 * self.weight_n)))
        self.reimpact_any |= re_l | re_r
        self.contact_loss_any |= (lc <= 0) | (rc <= 0)
        self.finite_all &= fin
        self.soft_min_whole = torch.minimum(self.soft_min_whole, soft)
        self.soft_min_hold = torch.where(hold, torch.minimum(self.soft_min_hold, soft), self.soft_min_hold)
        self.lhr_soft_min_hold = torch.where(hold, torch.minimum(self.lhr_soft_min_hold, lhr), self.lhr_soft_min_hold)
        self.phys_min = torch.minimum(self.phys_min, phys)
        self.torque_max = torch.maximum(self.torque_max, tq)
        self.sat99_any |= sat > 0
        self.other_any |= other > 0
        self.self_any |= selfc > 0
        self.tilt_max = torch.maximum(self.tilt_max, tilt)
        self.lslip_max = torch.maximum(self.lslip_max, lsl)
        self.rslip_max = torch.maximum(self.rslip_max, rsl)
        self.hold_steps += hold.long()
        self.hold_com_sum += torch.where(hold, margin, torch.zeros_like(margin))
        self.hold_com_min = torch.where(hold, torch.minimum(self.hold_com_min, margin), self.hold_com_min)
        self.final_com_x = cx
        self.final_com_y = cy
        self.final_roll = roll
        self.final_pitch = pitch
        self.final_left_fn = lfn
        self.final_right_fn = rfn
        self.final_left_cnt = lc
        self.final_right_cnt = rc
        self.prev_lc = lc
        self.prev_rc = rc
        self.prev_lf = lfn
        self.prev_rf = rfn
        self.step_count += 1
        return self.get_values()

    def get_checks(self, *, terminated: Any, truncated: Any) -> dict[str, torch.Tensor]:
        n, d = self.n, self.device
        term = _bool_tensor(terminated, n, d)
        trunc = _bool_tensor(truncated, n, d)
        complete = self.step_count >= self.max_steps
        timeout_not_safety = trunc & (~term)
        force_min = max(0.05 * self.weight_n, 1e-6)
        both_force = (
            (self.final_left_fn > force_min)
            & (self.final_right_fn > force_min)
            & (self.final_left_cnt > 0)
            & (self.final_right_cnt > 0)
        )
        com_xy = (
            (torch.abs(self.final_com_x - self.initial_com_x) <= 2.0)
            & (torch.abs(self.final_com_y - self.initial_com_y) <= 2.0)
        )
        roll_pitch = (torch.abs(self.final_roll) <= 3.0) & (torch.abs(self.final_pitch) <= 3.0)
        has_hold = self.hold_steps > 0
        hold_safe_steps = torch.clamp(self.hold_steps, min=1)
        hold_mean = self.hold_com_sum / hold_safe_steps.float()
        checks = {
            "complete_780": complete,
            "timeout_not_safety_termination": timeout_not_safety,
            "both_feet_contact_force_final": both_force,
            "com_xy_residual_le_2mm": com_xy,
            "roll_pitch_le_3deg_final": roll_pitch,
            "whole_soft_margin_ge_0p03": self.soft_min_whole >= 0.03,
            "hold_left_hip_roll_soft_ge_0p03": self.lhr_soft_min_hold >= 0.03,
            "physical_margin_gt_0": self.phys_min > 0.0,
            "max_torque_ratio_le_0p30": self.torque_max <= 0.30,
            "sat99_count_zero": ~self.sat99_any,
            "other_body_contact_zero": ~self.other_any,
            "self_collision_zero": ~self.self_any,
            "finite_all_steps": self.finite_all,
            "tilt_max_le_35deg": self.tilt_max <= 35.0,
            "slip_left_le_5mm": self.lslip_max <= 5.0,
            "slip_right_le_5mm": self.rslip_max <= 5.0,
            "no_contact_loss_whole": ~self.contact_loss_any,
            "no_reimpact_whole": ~self.reimpact_any,
            "hold_com_margin_min_ge_0mm": has_hold & (self.hold_com_min >= 0.0),
            "hold_com_margin_mean_ge_1mm": has_hold & (hold_mean >= 1.0),
        }
        # Ensure exact key set/order fail-closed (never silently omit an item)
        assert tuple(checks.keys()) == CHECKLIST_KEYS
        return checks

    def get_values(self) -> dict[str, torch.Tensor]:
        return {
            "step_count": self.step_count,
            "finite_all": self.finite_all,
            "soft_min_whole": self.soft_min_whole,
            "soft_min_hold": self.soft_min_hold,
            "lhr_soft_min_hold": self.lhr_soft_min_hold,
            "phys_min": self.phys_min,
            "torque_max": self.torque_max,
            "sat99_any": self.sat99_any,
            "other_any": self.other_any,
            "self_any": self.self_any,
            "tilt_max": self.tilt_max,
            "lslip_max": self.lslip_max,
            "rslip_max": self.rslip_max,
            "contact_loss_any": self.contact_loss_any,
            "reimpact_any": self.reimpact_any,
            "hold_steps": self.hold_steps,
            "hold_com_sum": self.hold_com_sum,
            "hold_com_min": self.hold_com_min,
            "final_com_x": self.final_com_x,
            "final_com_y": self.final_com_y,
            "final_roll": self.final_roll,
            "final_pitch": self.final_pitch,
            "final_left_fn": self.final_left_fn,
            "final_right_fn": self.final_right_fn,
            "final_left_cnt": self.final_left_cnt,
            "final_right_cnt": self.final_right_cnt,
        }


def checks_all_true(checks: dict[str, torch.Tensor]) -> torch.Tensor:
    keys = list(CHECKLIST_KEYS)
    if set(checks.keys()) != set(keys):
        raise KeyError("terminal checklist key set mismatch/missing")
    out = checks[keys[0]].clone()
    for k in keys[1:]:
        out &= checks[k]
    return out


def evaluate_terminal_checks_from_rows(
    rows: list[dict[str, Any]],
    *,
    weight_n: float = 7.6551,
    initial_com_xy_mm: tuple[float, float] | None = None,
    max_steps: int = 780,
    timeout_not_safety_termination: bool = True,
) -> dict[str, bool]:
    """Offline row-based equivalent of the 20-item checklist (for evaluator对比)."""
    if not rows:
        return {k: False for k in CHECKLIST_KEYS}

    def f(r, *names, default=float("nan")):
        for nm in names:
            if nm in r and r[nm] not in ("", None):
                v = r[nm]
                if isinstance(v, str):
                    vl = v.strip().lower()
                    if vl in ("true", "false"):
                        return float(vl == "true")
                    return float(vl)
                return float(v)
        return default

    def phase(r):
        return r["phase"] if "phase" in r else r["phase_name"]

    hold = [r for r in rows if phase(r) in ("B_hold", "hold")]
    center = [r for r in rows if phase(r) == "center"]
    end = center[-1] if center else rows[-1]
    if initial_com_xy_mm is not None:
        ix, iy = float(initial_com_xy_mm[0]), float(initial_com_xy_mm[1])
    else:
        ix, iy = f(rows[0], "init_com_x_mm"), f(rows[0], "init_com_y_mm")
        if not np.isfinite(ix) or not np.isfinite(iy):
            ix, iy = f(rows[0], "com_x_mm"), f(rows[0], "com_y_mm")
    finite_vals = [f(r, "finite") for r in rows]
    lcnt = [f(r, "left_contact_count", "left_cnt") for r in rows]
    rcnt = [f(r, "right_contact_count", "right_cnt") for r in rows]
    lfn = [f(r, "left_fn_n", "left_fn") for r in rows]
    rfn = [f(r, "right_fn_n", "right_fn") for r in rows]
    reimpact = False
    for i in range(1, len(rows)):
        if (lcnt[i - 1] <= 0 and lcnt[i] > 0) or (rcnt[i - 1] <= 0 and rcnt[i] > 0):
            reimpact = True
        elif (lfn[i - 1] <= 1e-6 and lfn[i] > 0.05 * weight_n) or (rfn[i - 1] <= 1e-6 and rfn[i] > 0.05 * weight_n):
            reimpact = True
    force_min = max(0.05 * weight_n, 1e-6)
    margin_hold = [f(r, "com_margin_left_mm", "com_margin_left") for r in hold]
    checks = {
        "complete_780": len(rows) == int(max_steps),
        "timeout_not_safety_termination": bool(timeout_not_safety_termination and len(rows) == int(max_steps)),
        "both_feet_contact_force_final": bool(
            f(end, "left_fn_n", "left_fn") > force_min
            and f(end, "right_fn_n", "right_fn") > force_min
            and f(end, "left_contact_count", "left_cnt") > 0
            and f(end, "right_contact_count", "right_cnt") > 0
        ),
        "com_xy_residual_le_2mm": bool(abs(f(end, "com_x_mm") - ix) <= 2.0 and abs(f(end, "com_y_mm") - iy) <= 2.0),
        "roll_pitch_le_3deg_final": bool(abs(f(end, "roll_deg", "roll")) <= 3.0 and abs(f(end, "pitch_deg", "pitch")) <= 3.0),
        "whole_soft_margin_ge_0p03": bool(min(f(r, "soft_min_rad", "soft_min") for r in rows) >= 0.03),
        "hold_left_hip_roll_soft_ge_0p03": bool(min(f(r, "left_hip_roll_soft_rad", "left_hip_roll_soft") for r in hold) >= 0.03) if hold else False,
        "physical_margin_gt_0": bool(min(f(r, "phys_min_rad", "phys_min") for r in rows) > 0.0),
        "max_torque_ratio_le_0p30": bool(max(f(r, "max_torque_ratio", "max_ratio", "ratio") for r in rows) <= 0.30),
        "sat99_count_zero": bool(all(f(r, "sat99_count", "sat99") == 0.0 for r in rows)),
        "other_body_contact_zero": bool(all(f(r, "other_contact_count", "other_cnt") == 0.0 for r in rows)),
        "self_collision_zero": bool(all(f(r, "self_collision_found", "self_found") == 0.0 for r in rows)),
        "finite_all_steps": bool(all(v == 1.0 for v in finite_vals)),
        "tilt_max_le_35deg": bool(max(f(r, "tilt_deg", "tilt") for r in rows) <= 35.0),
        "slip_left_le_5mm": bool(max(f(r, "lslip_mm", "lslip") for r in rows) <= 5.0),
        "slip_right_le_5mm": bool(max(f(r, "rslip_mm", "rslip") for r in rows) <= 5.0),
        "no_contact_loss_whole": bool(all(c > 0 for c in lcnt) and all(c > 0 for c in rcnt)),
        "no_reimpact_whole": bool(not reimpact),
        "hold_com_margin_min_ge_0mm": bool(hold and min(margin_hold) >= 0.0),
        "hold_com_margin_mean_ge_1mm": bool(hold and (sum(margin_hold) / len(margin_hold)) >= 1.0),
    }
    assert tuple(checks.keys()) == CHECKLIST_KEYS
    return checks


def compare_checklist_to_evaluator(
    checks: dict[str, bool], official21: dict[str, bool]
) -> dict[str, Any]:
    """Compare mapped checklist items against evaluator official_21 booleans."""
    per_item = {}
    mismatches = []
    for k in CHECKLIST_KEYS:
        mapped = CHECKLIST_TO_OFFICIAL21[k]
        if not mapped:
            per_item[k] = {"mapped_official21": [], "checklist": bool(checks[k]), "comparable": False}
            continue
        if k in ("slip_left_le_5mm", "slip_right_le_5mm", "com_xy_residual_le_2mm", "roll_pitch_le_3deg_final"):
            per_item[k] = {"mapped_official21": mapped, "checklist": bool(checks[k]), "comparable": True, "note": "mapping is combined/split; checked in paired comparison"}
            continue
        # multiple mapped checks for single item are handled separately by combined groups below
        vals = [bool(official21[m]) for m in mapped if m in official21]
        expect = all(vals) if vals else False
        ok = bool(checks[k]) == expect
        per_item[k] = {"mapped_official21": mapped, "checklist": bool(checks[k]), "official": expect, "match": ok}
        if not ok:
            mismatches.append({"checklist": k, "official21": mapped, "checklist_value": bool(checks[k]), "official_value": expect})
    # combined checks
    groups = [
        ("com_xy_residual_le_2mm", ["return_center_x_residual_le_2mm", "return_center_y_residual_le_2mm"]),
        ("roll_pitch_le_3deg_final", ["return_center_roll_le_3deg", "return_center_pitch_le_3deg"]),
        ("slip_pair", ["max_slip_le_5mm"]),
    ]
    for group_name, official_names in groups:
        if group_name == "slip_pair":
            val = bool(checks["slip_left_le_5mm"] and checks["slip_right_le_5mm"])
        else:
            val = bool(checks[group_name])
        off = all(bool(official21[n]) for n in official_names if n in official21)
        if not off and group_name == "slip_pair":
            # max_slip<=5 is false iff left or right >5; both checklist slip booleans correspond to each <=5
            off = bool(official21["max_slip_le_5mm"]) if "max_slip_le_5mm" in official21 else False
        ok = val == off
        if not ok:
            mismatches.append({"checklist": group_name, "official21": official_names, "checklist_value": val, "official_value": off})
    return {"per_item": per_item, "mismatches": mismatches, "all_mapped_match": len(mismatches) == 0}


__all__ = [
    "CHECKLIST_KEYS", "CHECKLIST_TO_OFFICIAL21", "OFFICIAL21_NOT_IN_CHECKLIST",
    "CHECKLIST_NOT_IN_OFFICIAL21", "MAPPING_NOTES", "TerminalChecklistAccumulator",
    "checks_all_true", "evaluate_terminal_checks_from_rows", "compare_checklist_to_evaluator",
]
