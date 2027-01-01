#!/usr/bin/env python3
"""Gate 2 independent evaluator interface tests using frozen baseline CSV (read-only)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import evaluator as EV  # noqa: E402

OUT = WORK / "analysis/evaluator_test_summary.json"
LM1B_RUN = WORK.parent / "golden_rooster_stage2_lm1b" / "runs" / "repro_nominal_seed0"


def main():
    tests = {}
    summary = json.loads((LM1B_RUN / "summary.json").read_text())
    init = (summary["initial"]["com_x_mm"], summary["initial"]["com_y_mm"])
    res = EV.evaluate_csv(LM1B_RUN / "metrics.csv", initial_com_xy_mm=init, weight_n=7.6551)
    checks = res["official_21"]
    tests["baseline_21_checks_all_pass"] = {
        "pass": bool(res["pass_21"] and set(checks) == set(EV.OFFICIAL_21_CHECK_NAMES) and all(checks.values())),
        "checks": checks,
    }
    tests["baseline_21_checks_match_frozen_summary"] = {
        "pass": bool(checks == summary["checks"]),
        "orig_checks": summary["checks"],
        "eval_checks": checks,
    }
    metrics = res["right_load_bw"]
    tests["baseline_formal_metric_and_separate_outputs"] = {
        "pass": bool(
            19.0 < metrics["mean"] < 21.5
            and 25.0 < metrics["single_step_peak"] < 35.0
            and metrics["rolling10_peak"] is not None
            and metrics["rolling10_window_count"] == 66
            and metrics["steps_gt15"] > 0
            and res["contact_loss"]["right_missing_steps_whole"] == 0
            and res["hover"]["right_hover_steps_z_gt_2mm_whole"] == 0
            and res["soft_margin"]["hold_min_rad"] >= 0.03
            and res["torque_and_saturation"]["max_torque_ratio"] <= 0.30
            and abs(res["return_error"]["y_residual_mm"] + 0.668) < 0.1
            and abs(res["return_error"]["x_residual_mm"] - 0.235) < 0.1
        ),
        "right_load_bw": metrics,
        "contact_loss": res["contact_loss"],
        "hover": res["hover"],
        "reimpact": res["reimpact"],
        "com_margin": res["com_margin"],
        "slip": res["slip"],
        "soft_margin": res["soft_margin"],
        "torque": res["torque_and_saturation"],
        "return_error": res["return_error"],
    }
    # Formal vs auxiliary feet-share distinction
    rfn = [3.0] * 12
    lfn = [4.0] * 12
    synth = []
    for i in range(12):
        synth.append({
            "step": i + 1,
            "phase": "B_hold" if i < 10 else "center",
            "com_x_mm": -9.0, "com_y_mm": 0.0,
            "roll_deg": 0.0, "pitch_deg": 0.0, "tilt_deg": 0.0,
            "left_fn_n": lfn[i], "right_fn_n": rfn[i],
            "left_contact_count": 4, "right_contact_count": 4,
            "com_margin_left_mm": 2.0,
            "right_min_z_mm": 0.0, "left_min_z_mm": 0.0,
            "soft_min_rad": 0.1, "left_hip_roll_soft_rad": 0.1,
            "phys_min_rad": 0.1, "max_torque_ratio": 0.1, "sat99_count": 0,
            "other_contact_count": 0, "self_collision_found": 0,
            "lslip_mm": 0.0, "rslip_mm": 0.0, "finite": True,
        })
    out_s = EV.evaluate_rows(synth, weight_n=7.6551, initial_com_xy_mm=(-9.0, 0.0))
    expected_bw = 100.0 * 3.0 / 7.6551
    expected_feet = 100.0 * 3.0 / 7.0
    tests["formal_right_load_BW_vs_aux_feet_share"] = {
        "pass": bool(
            abs(out_s["right_load_bw"]["mean"] - expected_bw) < 1e-6
            and abs(out_s["right_load_bw"]["aux_right_share_feet_mean"] - expected_feet) < 1e-6
            and abs(expected_bw - expected_feet) > 1.0
        ),
        "formal_bw_mean": out_s["right_load_bw"]["mean"],
        "aux_feet_share_mean": out_s["right_load_bw"]["aux_right_share_feet_mean"],
    }
    # Event detection synthetic: hover, contact loss, reimpact
    ev = copy.deepcopy(synth)
    ev[2]["right_min_z_mm"] = 2.5  # hover 1
    ev[5]["left_contact_count"] = 0  # contact loss
    ev[6]["left_contact_count"] = 4  # 0 -> >0 reimpact
    ev[7]["left_fn_n"] = 0.0
    ev[8]["left_fn_n"] = 1.0  # >0.05*W force threshold jump
    ev[9]["right_contact_count"] = 0  # right loss
    ev[10]["right_contact_count"] = 4  # right reimpact
    out_e = EV.evaluate_rows(ev, weight_n=7.6551, initial_com_xy_mm=(-9.0, 0.0))
    tests["event_detection_hover_loss_reimpact"] = {
        "pass": bool(
            out_e["hover"]["right_hover_steps_z_gt_2mm_whole"] == 1
            and out_e["contact_loss"]["left_missing_steps_whole"] == 1
            and out_e["contact_loss"]["right_missing_steps_whole"] == 1
            and out_e["reimpact"]["count_whole"] >= 3
        ),
        "hover": out_e["hover"],
        "contact_loss": out_e["contact_loss"],
        "reimpact": out_e["reimpact"],
    }
    # Threshold not modified: single bad row should fail exact original checks
    bad = copy.deepcopy(synth)
    bad[0]["max_torque_ratio"] = 0.31
    bad[1]["soft_min_rad"] = 0.029
    out_b = EV.evaluate_rows(bad, weight_n=7.6551, initial_com_xy_mm=(-9.0, 0.0))
    tests["thresholds_unchanged_fail_closed"] = {
        "pass": bool(
            not out_b["official_21"]["max_torque_ratio_le_0p30"]
            and not out_b["official_21"]["all_joint_soft_margin_ge_0p03rad"]
            and not out_b["official_21"]["all_joint_soft_margin_ge_0p03rad_whole_run"]
            and not out_b["pass_21"]
        ),
        "checks": {k: v for k, v in out_b["official_21"].items() if not v},
    }
    passed = all(v["pass"] for v in tests.values())
    out = {
        "gate2_evaluator_tests": {
            "pass": bool(passed),
            "tests": tests,
            "official_21_names": list(EV.OFFICIAL_21_CHECK_NAMES),
            "note": "evaluator does not modify original checks or thresholds; formal right_load_BW printed separately from auxiliary feet-share; baseline fixture is read-only.",
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"EVALUATOR_TESTS_PASS={passed} out={OUT}")
    if not passed:
        print("FAILED:", [k for k, v in tests.items() if not v["pass"]])
        sys.exit(1)


if __name__ == "__main__":
    main()
