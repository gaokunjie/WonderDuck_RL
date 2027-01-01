#!/usr/bin/env python3
"""Gate 2 reward component unit tests (directionality and safety gates)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import rewards as R  # noqa: E402
from observations import PHASE_ID  # noqa: E402

OUT = WORK / "analysis/reward_test_summary.json"
W = 7.6551


def main():
    tests = {}

    def rec(name, cond, detail=None):
        tests[name] = {"pass": bool(cond)}
        if detail is not None:
            tests[name]["detail"] = detail

    # Formal vs auxiliary load metrics
    rfn = torch.tensor([2.0, 0.5])
    lfn = torch.tensor([5.0, 7.0])
    bw = R.right_load_bw_pct(rfn, W)
    feet = R.right_share_feet_pct(lfn, rfn)
    rec("formal_right_load_BW_definition", torch.allclose(bw, 100.0 * rfn / W))
    rec("feet_share_is_auxiliary_and_distinct", bool((feet - bw).abs().max() > 1.0),
        {"bw": bw.tolist(), "feet": feet.tolist()})

    # Unloading reward direction, cap, phase gating, safe gate
    def unload(rfn_v, phase, safe=True):
        return float(R.right_load_bw_reward(
            torch.tensor([rfn_v]), torch.tensor([PHASE_ID[phase]]), torch.tensor([safe]),
            weight_n=W, target_load_bw=15.0, upper_load_bw=25.0, weight=4.0
        )[0])

    r_baseline = unload(1.55, "B_hold")  # ~20.2% BW
    r_lower = unload(1.15, "B_hold")     # ~15.0%
    r_target = unload(0.80, "B_hold")    # ~10.4%
    r_overunload = unload(0.30, "B_hold")  # ~3.9%, capped at target plateau
    r_high = unload(2.50, "B_hold")      # ~32.7% > upper
    rec("unload_reward_lower_load_is_better", r_lower > r_baseline > r_high,
        {"baseline20": r_baseline, "lower15": r_lower, "high33": r_high})
    rec("unload_reward_caps_at_target_no_overunload_reward", abs(unload(0.9, "B_hold") - unload(0.2, "B_hold")) < 1e-9)
    rec("unload_reward_safe_mask_blocks_positive", unload(0.80, "B_hold", safe=False) == 0.0)
    rec("unload_reward_phase_gating", unload(0.80, "B_hold") > unload(0.80, "B_transfer") > 0.0
        and unload(0.80, "A_hold") == 0.0 and unload(0.80, "center") == 0.0)

    # Single-step peak penalty
    def peak(rfn_v, phase="B_hold"):
        return float(R.single_step_peak_penalty(
            torch.tensor([rfn_v]), torch.tensor([PHASE_ID[phase]]), weight_n=W,
            peak_soft_bw=18.0, scale_bw=5.0, weight=1.0
        )[0])

    rec("single_peak_below_soft_zero", peak(1.0) == 0.0)
    rec("single_peak_worse_is_more_negative", peak(2.5) < peak(2.0) < 0.0,
        {"18?": peak(1.0), "p2.0": peak(2.0), "p2.5": peak(2.5)})
    rec("single_peak_phase_gating", peak(2.5, "B_hold") < peak(2.5, "B_transfer") < 0.0 and peak(2.5, "A_hold") == 0.0)

    # Rolling 10-step complete windows (no padding/wrapping)
    vals = torch.arange(12, dtype=torch.float32).reshape(1, -1)
    wins = R.rolling10_complete_windows(vals)
    rec("rolling10_complete_windows_count", wins.shape == (1, 3) and wins[0, 0].item() == 4.5
        and wins[0, -1].item() == 6.5, {"shape": list(wins.shape)})
    short = R.rolling10_complete_windows(torch.arange(9, dtype=torch.float32))
    rec("rolling10_no_padding_when_short", short.shape == (1, 0))
    rec("rolling10_none_window_zero_penalty", float(R.rolling10_peak_penalty(None, torch.tensor([4]))[0]) == 0.0)
    try:
        R.rolling10_peak_penalty(torch.ones((1, 9)) * 20.0, torch.tensor([4]))
        bad_shape_raised = False
    except ValueError:
        bad_shape_raised = True
    rec("rolling10_rejects_incomplete_window", bad_shape_raised)
    w_low = torch.full((1, 10), 12.0)
    w_high = torch.full((1, 10), 20.0)
    p_low = float(R.rolling10_peak_penalty(w_low, torch.tensor([4]), rolling_soft_bw=12.0, scale_bw=5.0, weight=0.5)[0])
    p_high = float(R.rolling10_peak_penalty(w_high, torch.tensor([4]), rolling_soft_bw=12.0, scale_bw=5.0, weight=0.5)[0])
    p_a = float(R.rolling10_peak_penalty(w_high, torch.tensor([2]), rolling_soft_bw=12.0, scale_bw=5.0, weight=0.5)[0])
    rec("rolling10_worse_peak_more_negative", p_high < p_low == 0.0 and p_a == 0.0,
        {"p_low": p_low, "p_high": p_high, "p_A_hold": p_a})

    # Phase-aware COM support definition and left support/margin
    sel_left, is_left = R.select_com_support_margin(torch.tensor([4, 2]), torch.tensor([1.5, -5.0]), torch.tensor([0.8, 0.8]))
    rec("com_support_phase_selector", bool(is_left[0]) and not bool(is_left[1])
        and abs(sel_left[0].item() - 1.5) < 1e-6 and abs(sel_left[1].item() - 0.8) < 1e-6)
    support_b = float(R.left_support_and_com_margin_reward(
        torch.tensor([4]), torch.tensor([6.0]), torch.tensor([1.5]), torch.tensor([0.5]), torch.tensor([1.5]), torch.tensor([True])
    )[0])
    support_b_better_margin = float(R.left_support_and_com_margin_reward(
        torch.tensor([4]), torch.tensor([6.0]), torch.tensor([1.5]), torch.tensor([1.5]), torch.tensor([1.5]), torch.tensor([True])
    )[0])
    support_b_bad_margin = float(R.left_support_and_com_margin_reward(
        torch.tensor([4]), torch.tensor([6.0]), torch.tensor([1.5]), torch.tensor([-0.5]), torch.tensor([1.5]), torch.tensor([True])
    )[0])
    rec("b_hold_left_margin_direction", support_b_better_margin > support_b > support_b_bad_margin,
        {"bad": support_b_bad_margin, "base": support_b, "better": support_b_better_margin})
    # In A_hold, changing left-only margin must not affect reward (uses double margin).
    support_a1 = float(R.left_support_and_com_margin_reward(
        torch.tensor([2]), torch.tensor([5.0]), torch.tensor([5.0]), torch.tensor([-24.0]), torch.tensor([0.5]), torch.tensor([True])
    )[0])
    support_a2 = float(R.left_support_and_com_margin_reward(
        torch.tensor([2]), torch.tensor([5.0]), torch.tensor([5.0]), torch.tensor([0.0]), torch.tensor([0.5]), torch.tensor([True])
    )[0])
    support_a_double_better = float(R.left_support_and_com_margin_reward(
        torch.tensor([2]), torch.tensor([5.0]), torch.tensor([5.0]), torch.tensor([-24.0]), torch.tensor([1.5]), torch.tensor([True])
    )[0])
    rec("non_b_hold_uses_double_support_not_left_margin", abs(support_a1 - support_a2) < 1e-6
        and support_a_double_better > support_a1, {"a1": support_a1, "a2": support_a2, "better_double": support_a_double_better})
    rec("support_reward_gated_by_safe_mask", float(R.left_support_and_com_margin_reward(
        torch.tensor([4]), torch.tensor([6.0]), torch.tensor([1.5]), torch.tensor([2.0]), torch.tensor([2.0]), torch.tensor([False])
    )[0]) == 0.0)

    # Phase-aware posture and return non-inheritance
    post_b_ok = float(R.phase_aware_torso_posture_penalty(
        torch.tensor([4]), torch.tensor([-25.11]), torch.tensor([3.28]), torch.tensor([True]), weight=0.5)[0])
    post_b_bad = float(R.phase_aware_torso_posture_penalty(
        torch.tensor([4]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([True]), weight=0.5)[0])
    rec("phase_aware_b_hold_posture", post_b_ok == 0.0 and post_b_bad < 0.0, {"ok": post_b_ok, "bad": post_b_bad})
    post_ret1 = float(R.phase_aware_torso_posture_penalty(
        torch.tensor([7]), torch.tensor([-25.11]), torch.tensor([3.28]), torch.tensor([True]), weight=0.5)[0])
    post_ret2 = float(R.phase_aware_torso_posture_penalty(
        torch.tensor([7]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([True]), weight=0.5)[0])
    post_center = float(R.phase_aware_torso_posture_penalty(
        torch.tensor([8]), torch.tensor([-25.11]), torch.tensor([3.28]), torch.tensor([True]), weight=0.5)[0])
    rec("return_phase_does_not_inherit_b_hold_posture", post_ret1 == 0.0 and post_ret2 == 0.0 and post_center == 0.0,
        {"A_return_bhold_pose": post_ret1, "A_return_zero": post_ret2, "center_bhold_pose": post_center})

    # Angular velocity
    av0 = float(R.angular_velocity_penalty(torch.tensor([[0.0, 0.0]]), torch.tensor([4]), torch.tensor([True]), weight=0.15)[0])
    av1 = float(R.angular_velocity_penalty(torch.tensor([[0.5, 0.0]]), torch.tensor([4]), torch.tensor([True]), weight=0.15)[0])
    av2 = float(R.angular_velocity_penalty(torch.tensor([[1.0, 0.5]]), torch.tensor([4]), torch.tensor([True]), weight=0.15)[0])
    av_unsafe = float(R.angular_velocity_penalty(torch.tensor([[1.0, 0.5]]), torch.tensor([4]), torch.tensor([False]), weight=0.15)[0])
    rec("angular_velocity_worse_is_more_negative_and_gated", av0 == 0.0 and av2 < av1 < 0.0 and av_unsafe == 0.0,
        {"0": av0, "0.5": av1, "1.1": av2, "unsafe": av_unsafe})

    # Soft margin barrier
    sm_safe = float(R.joint_soft_margin_penalty(torch.full((1, 14), 0.10), warn_rad=0.06, scale_rad=0.03, weight=1.0)[0])
    sm_warn = float(R.joint_soft_margin_penalty(torch.full((1, 14), 0.06), warn_rad=0.06, scale_rad=0.03, weight=1.0)[0])
    sm_low = float(R.joint_soft_margin_penalty(torch.full((1, 14), 0.03), warn_rad=0.06, scale_rad=0.03, weight=1.0)[0])
    one_bad = torch.full((1, 14), 0.10)
    one_bad[0, 3] = 0.02
    sm_one_bad = float(R.joint_soft_margin_penalty(one_bad, warn_rad=0.06, scale_rad=0.03, weight=1.0)[0])
    rec("soft_margin_worse_is_more_negative", sm_safe == 0.0 and sm_warn == 0.0 and sm_low < 0.0 and sm_one_bad < 0.0,
        {"safe": sm_safe, "low": sm_low, "one_bad": sm_one_bad})

    # Foot slip
    sl0 = float(R.foot_slip_penalty(torch.tensor([0.0]), torch.tensor([0.0]))[0])
    sl1 = float(R.foot_slip_penalty(torch.tensor([2.0]), torch.tensor([2.0]))[0])
    sl2 = float(R.foot_slip_penalty(torch.tensor([4.0]), torch.tensor([4.5]))[0])
    rec("foot_slip_worse_is_more_negative", sl0 == 0.0 and sl2 < sl1 < 0.0, {"0": sl0, "2": sl1, "4": sl2})

    # Torque & saturation
    t0 = float(R.torque_and_saturation_penalty(torch.tensor([0.20]), torch.tensor([0.0]))[0])
    t1 = float(R.torque_and_saturation_penalty(torch.tensor([0.28]), torch.tensor([0.0]))[0])
    t2 = float(R.torque_and_saturation_penalty(torch.tensor([0.35]), torch.tensor([2.0]))[0])
    rec("torque_and_saturation_worse_more_negative", t0 == 0.0 and t2 < t1 < 0.0, {"t0": t0, "t1": t1, "t2": t2})

    # Residual smoothness
    u0 = torch.zeros((1, 14))
    u1 = torch.zeros((1, 14)); u1[0, 0] = 0.5
    u2 = torch.zeros((1, 14)); u2[0, 0] = 1.0
    rs0 = float(R.residual_smoothness_penalty(u0, u0, weight=0.10)[0])
    rs1 = float(R.residual_smoothness_penalty(u0, u1, weight=0.10)[0])
    rs2 = float(R.residual_smoothness_penalty(u0, u2, weight=0.10)[0])
    rec("residual_smoothness_direction", rs0 == 0.0 and rs2 < rs1 < 0.0, {"0": rs0, "0.5": rs1, "1.0": rs2})

    # Return HOME reward
    def ret(phase, x, y, roll=0.0, pitch=0.0, lc=1.0, rc=1.0, safe=True, terminal=False, pass_checks=False):
        return float(R.return_home_reward(
            torch.tensor([PHASE_ID[phase]]), torch.tensor([x]), torch.tensor([y]),
            torch.tensor([-9.395]), torch.tensor([-0.012]), torch.tensor([roll]), torch.tensor([pitch]),
            torch.tensor([lc]), torch.tensor([rc]), torch.tensor([safe]),
            sigma_xy_mm=4.0, sigma_ang_deg=1.5, weight=2.0,
            is_terminal=terminal, terminal_checks_pass=pass_checks, terminal_bonus=5.0
        )[0])

    r_bhold = ret("B_hold", -9.395, -0.012)
    r_ar_close = ret("A_return", -9.395, -0.012)
    r_center_close = ret("center", -9.395, -0.012)
    r_center_far = ret("center", -15.0, 3.0)
    r_center_rot = ret("center", -9.395, -0.012, roll=3.0, pitch=3.0)
    r_center_lost = ret("center", -9.395, -0.012, lc=0.0)
    r_center_unsafe = ret("center", -9.395, -0.012, safe=False)
    r_terminal_fail = ret("center", -9.395, -0.012, terminal=True, pass_checks=False)
    r_terminal_pass = ret("center", -9.395, -0.012, terminal=True, pass_checks=True)
    rec("return_reward_only_a_return_center", r_bhold == 0.0 and r_ar_close > 0.0 and r_center_close > 0.0)
    rec("return_reward_closer_and_upright_better", r_center_close > r_center_far and r_center_close > r_center_rot)
    rec("return_reward_requires_both_contact_and_safe", r_center_lost == 0.0 and r_center_unsafe == 0.0)
    rec("return_terminal_bonus_only_when_checks_pass", abs((r_terminal_pass - r_center_close) - 5.0) < 1e-6
        and abs(r_terminal_fail - r_center_close) < 1e-6,
        {"base": r_center_close, "terminal_fail": r_terminal_fail, "terminal_pass": r_terminal_pass})

    # Aggregator preserves components
    a = torch.tensor([1.0, 2.0]); b = torch.tensor([-0.5, -1.0])
    total, comps = R.aggregate_reward_components({"a": a, "b": b})
    rec("aggregator_preserves_components_and_sums", torch.allclose(total, a + b) and set(comps) == {"a", "b"})

    passed = all(v["pass"] for v in tests.values())
    summary = {
        "gate2_reward_unit_tests": {
            "pass": bool(passed),
            "test_count": len(tests),
            "tests": tests,
            "initial_weight_design": {
                "load_weight": R.RewardWeights().load_weight,
                "peak_single_weight": R.RewardWeights().peak_single_weight,
                "peak_roll10_weight": R.RewardWeights().peak_roll10_weight,
                "support_weight": R.RewardWeights().support_weight,
                "margin_weight": R.RewardWeights().margin_weight,
                "posture_weight": R.RewardWeights().posture_weight,
                "angvel_weight": R.RewardWeights().angvel_weight,
                "soft_margin_weight": R.RewardWeights().soft_margin_weight,
                "slip_left_weight": R.RewardWeights().slip_left_weight,
                "slip_right_weight": R.RewardWeights().slip_right_weight,
                "torque_weight": R.RewardWeights().torque_weight,
                "sat_weight": R.RewardWeights().sat_weight,
                "residual_smoothness_weight": R.RewardWeights().residual_smoothness_weight,
                "return_weight": R.RewardWeights().return_weight,
                "return_terminal_bonus": R.RewardWeights().return_terminal_bonus,
                "note": "initial design parameters only; not training-validated",
            },
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"REWARD_TESTS_PASS={passed} count={len(tests)} out={OUT}")
    if not passed:
        print("FAILED:", [k for k, v in tests.items() if not v["pass"]])
        sys.exit(1)


if __name__ == "__main__":
    main()
