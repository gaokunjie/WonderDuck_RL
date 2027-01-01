#!/usr/bin/env python3
"""Gate 2 termination unit tests (all required safety conditions + time_out)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import terminations as T  # noqa: E402
from observations import PHASE_ID  # noqa: E402

OUT = WORK / "analysis/termination_test_summary.json"


def base_measure():
    return {
        "step": 1,
        "rpy_deg": torch.tensor([[0.0, 0.0, 0.0]]),
        "tilt_deg": torch.tensor([0.0]),
        "joint_pos": torch.zeros((1, 14)),
        "joint_vel": torch.zeros((1, 14)),
        "com": torch.zeros((1, 3)),
        "com_vel_fd": torch.zeros((1, 3)),
        "ang_vel_b": torch.zeros((1, 3)),
        "left_count": torch.tensor([4.0]),
        "right_count": torch.tensor([4.0]),
        "left_fn": torch.tensor([5.0]),
        "right_fn": torch.tensor([1.0]),
        "joint_min_margin": torch.tensor([0.1]),
        "soft_min_margin": torch.tensor([0.1]),
        "com_margin_left_mm": torch.tensor([2.0]),
        "actuator_max_ratio": torch.tensor([0.1]),
        "actuator_sat99": torch.tensor([0.0]),
        "lslip_mm": torch.tensor([0.1]),
        "rslip_mm": torch.tensor([0.2]),
        "other_count": torch.tensor([0.0]),
        "self_collision_found": torch.tensor([0.0]),
        "finite": torch.tensor([True]),
    }


def main():
    tests = {}

    def run(m, phase="init", step=100, prev=None):
        ph = PHASE_ID[phase] if isinstance(phase, str) else phase
        return T.evaluate_terminations(m, phase_ids=torch.tensor([ph]), step=step, prev_measure=prev)

    def assert_only(name, reason, m, phase="init", step=100, prev=None):
        r = run(m, phase, step, prev)
        true_reasons = [k for k, v in r["safety"].items() if bool(v[0])]
        ok = (true_reasons == [reason]) if reason else (true_reasons == [])
        tests[name] = {"pass": bool(ok), "reasons": true_reasons, "expected": reason}

    # baseline safe
    assert_only("baseline_safe_no_termination", None, base_measure())
    # tilt
    m = base_measure(); m["tilt_deg"] = torch.tensor([35.001])
    assert_only("tilt_gt_35", "tilt_gt_35deg", m)
    m = base_measure(); m["tilt_deg"] = torch.tensor([35.0])
    assert_only("tilt_eq_35_safe", None, m)
    m = base_measure(); del m["tilt_deg"]; m["rpy_deg"] = torch.tensor([[30.0, 20.0, 0.0]])  # combined tilt >35
    assert_only("tilt_computed_from_rpy", "tilt_gt_35deg", m)
    # other body contact
    m = base_measure(); m["other_count"] = torch.tensor([1.0])
    assert_only("non_foot_body_ground_contact", "non_foot_body_ground_contact", m)
    # self collision
    m = base_measure(); m["self_collision_found"] = torch.tensor([1.0])
    assert_only("self_collision", "self_collision", m)
    # contact loss both feet required phase1
    m = base_measure(); m["left_count"] = torch.tensor([0.0])
    assert_only("left_contact_loss", "unexpected_contact_loss", m)
    m = base_measure(); m["right_count"] = torch.tensor([0.0])
    assert_only("right_contact_loss", "unexpected_contact_loss", m)
    # reimpact: contact missing -> present / force tiny -> >0.05W
    prev = base_measure(); prev["right_count"] = torch.tensor([0.0])
    m = base_measure(); m["right_count"] = torch.tensor([4.0])
    assert_only("reimpact_count_0_to_positive", "reimpact", m, prev=prev)
    prev = base_measure(); prev["right_fn"] = torch.tensor([0.0])
    m = base_measure(); m["right_fn"] = torch.tensor([0.05 * 7.6551 + 0.01])
    assert_only("reimpact_force_tiny_to_gt_5pctBW", "reimpact", m, prev=prev)
    prev = base_measure(); m = base_measure()
    assert_only("no_reimpact_when_contact_persistent", None, m, prev=prev)
    # physical joint limit
    m = base_measure(); m["joint_min_margin"] = torch.tensor([0.0])
    assert_only("physical_joint_limit_eq0_violation", "physical_joint_limit_violation", m)
    m = base_measure(); m["joint_min_margin"] = torch.tensor([-0.001])
    assert_only("physical_joint_limit_negative", "physical_joint_limit_violation", m)
    # soft margin termination actual <0.03
    m = base_measure(); m["soft_min_margin"] = torch.tensor([0.0299])
    assert_only("soft_margin_lt_0p03", "soft_margin_lt_0p03rad", m)
    m = base_measure(); m["soft_min_margin"] = torch.tensor([0.03])
    assert_only("soft_margin_eq_0p03_safe", None, m)
    m = base_measure(); m["soft_min_margin"] = torch.tensor([[0.1] * 13 + [0.02]])
    assert_only("soft_margin_per_joint_min", "soft_margin_lt_0p03rad", m)
    # B_hold COM margin only
    m = base_measure(); m["com_margin_left_mm"] = torch.tensor([-0.01])
    assert_only("b_hold_left_com_margin_negative", "b_hold_left_com_margin_lt_0mm", m, phase="B_hold")
    m = base_measure(); m["com_margin_left_mm"] = torch.tensor([-0.01])
    assert_only("a_hold_left_only_margin_negative_allowed", None, m, phase="A_hold")
    m = base_measure(); m["com_margin_left_mm"] = torch.tensor([0.0])
    assert_only("b_hold_left_com_margin_zero_safe", None, m, phase="B_hold")
    # non-finite
    m = base_measure(); m["joint_pos"] = torch.full((1, 14), float("nan"))
    assert_only("nonfinite_nan_joint", "nonfinite_state", m)
    m = base_measure(); m["com"] = torch.full((1, 3), float("inf"))
    assert_only("nonfinite_inf_com", "nonfinite_state", m)
    m = base_measure(); m["finite"] = torch.tensor([False])
    assert_only("nonfinite_flag_false", "nonfinite_state", m)
    # torque
    m = base_measure(); m["actuator_max_ratio"] = torch.tensor([0.3001])
    assert_only("torque_ratio_gt_0p30", "torque_ratio_gt_0p30", m)
    m = base_measure(); m["actuator_max_ratio"] = torch.tensor([0.30])
    assert_only("torque_ratio_eq_0p30_safe", None, m)
    # saturation 99
    m = base_measure(); m["actuator_sat99"] = torch.tensor([1.0])
    assert_only("saturation_99", "saturation_99", m)
    # slip
    m = base_measure(); m["lslip_mm"] = torch.tensor([5.001])
    assert_only("slip_left_gt_5mm", "slip_gt_5mm", m)
    m = base_measure(); m["rslip_mm"] = torch.tensor([5.001])
    assert_only("slip_right_gt_5mm", "slip_gt_5mm", m)
    m = base_measure(); m["lslip_mm"] = torch.tensor([5.0]); m["rslip_mm"] = torch.tensor([5.0])
    assert_only("slip_eq_5mm_safe", None, m)
    # normal timeout at step 780
    r779 = run(base_measure(), step=779)
    r780 = run(base_measure(), step=780)
    tests["normal_timeout_at_780"] = {
        "pass": bool(
            not bool(r779["safety_terminated"][0]) and not bool(r779["time_out"][0]) and not bool(r779["done"][0])
            and not bool(r780["safety_terminated"][0]) and bool(r780["time_out"][0]) and bool(r780["done"][0])
            and r780["reasons"][0] == ["time_out_780"]
        ),
        "step779_reasons": r779["reasons"][0],
        "step780_reasons": r780["reasons"][0],
    }
    # combined multi-reason
    m = base_measure(); m["tilt_deg"] = torch.tensor([40.0]); m["actuator_sat99"] = torch.tensor([1.0])
    r = run(m)
    tests["multiple_reasons_combined"] = {
        "pass": bool(r["safety_terminated"][0] and "tilt_gt_35deg" in r["reasons"][0] and "saturation_99" in r["reasons"][0]),
        "reasons": r["reasons"][0],
    }
    # Thresholds recorded and Phase 2 explicitly rejected
    r = run(base_measure())
    tests["thresholds_recorded"] = {
        "pass": bool(
            r["thresholds"]["tilt_limit_deg"] == 35.0
            and r["thresholds"]["soft_margin_min_rad"] == 0.03
            and r["thresholds"]["torque_ratio_max"] == 0.30
            and r["thresholds"]["slip_max_mm"] == 5.0
            and r["thresholds"]["max_steps"] == 780
            and r["thresholds"]["phase1_both_feet_contact"] is True
        ),
        "thresholds": r["thresholds"],
    }
    try:
        T.evaluate_terminations(base_measure(), phase_ids=torch.tensor([0]), step=1, phase1_both_feet_contact=False)
        phase2_rejected = False
    except ValueError:
        phase2_rejected = True
    tests["phase2_contact_schedule_not_implemented"] = {"pass": phase2_rejected}

    passed = all(v["pass"] for v in tests.values())
    summary = {
        "gate2_termination_unit_tests": {
            "pass": bool(passed),
            "test_count": len(tests),
            "tests": tests,
            "threshold_constants": {
                "TILT_LIMIT_DEG": T.TILT_LIMIT_DEG,
                "SOFT_MARGIN_MIN_RAD": T.SOFT_MARGIN_MIN_RAD,
                "PHYSICAL_MARGIN_MIN": T.PHYSICAL_MARGIN_MIN,
                "B_HOLD_COM_MARGIN_MIN_MM": T.B_HOLD_COM_MARGIN_MIN_MM,
                "TORQUE_RATIO_MAX": T.TORQUE_RATIO_MAX,
                "SAT99_MAX": T.SAT99_MAX,
                "SLIP_MAX_MM": T.SLIP_MAX_MM,
                "REIMPACT_FORCE_FRACTION": T.REIMPACT_FORCE_FRACTION,
                "MAX_STEPS_DEFAULT": T.MAX_STEPS_DEFAULT,
            },
            "note": "Phase 1 both-feet contact only; Phase 2 intentional lift-off not implemented; no threshold modified.",
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"TERMINATION_TESTS_PASS={passed} count={len(tests)} out={OUT}")
    if not passed:
        print("FAILED:", [k for k, v in tests.items() if not v["pass"]])
        sys.exit(1)


if __name__ == "__main__":
    main()
