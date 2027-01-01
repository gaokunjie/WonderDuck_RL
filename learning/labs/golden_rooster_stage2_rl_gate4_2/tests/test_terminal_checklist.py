#!/usr/bin/env python3
"""Gate 4.2 online terminal checklist tests + frozen evaluator 对比 (offline)."""
from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent.parent
GATE2 = HERE.parent / "golden_rooster_stage2_rl_gate2"
GATE3 = HERE.parent / "golden_rooster_stage2_rl_gate3"
LM1B = HERE.parent / "golden_rooster_stage2_lm1b"
for p in (str(HERE), str(GATE2), str(GATE41 := HERE.parent / "golden_rooster_stage2_rl_gate4_1")):
    if p not in sys.path:
        sys.path.insert(0, p)
import terminal_checklist as TC  # noqa: E402
import evaluator as EV  # noqa: E402
import reward_v1 as R  # noqa: E402

WEIGHT_N = 7.6551354
SMOKE_ID = "smoke_gate3_64env_10it_seed1001_20261230_223734"


def _baseline_rows(seed):
    rows = list(csv.DictReader(open(LM1B / f"runs/repro_nominal_seed{seed}/metrics.csv")))
    init = json.loads((LM1B / f"runs/repro_nominal_seed{seed}/summary.json").read_text())["initial"]
    return rows, (init["com_x_mm"], init["com_y_mm"])


def _model10_rows(seed):
    return list(csv.DictReader(open(GATE3 / f"runs/eval/{SMOKE_ID}_seed{seed}/rows.csv")))


def _row_to_acc_args(row, terminated=False, truncated=False):
    def f(k, default=0.0):
        v = row.get(k, default)
        if isinstance(v, str) and v.lower() in ("true", "false"):
            return 1.0 if v.lower() == "true" else 0.0
        return float(v)
    phase = row.get("phase", "center")
    return dict(
        phase_ids=[{"init": 0, "A_transfer": 1, "A_hold": 2, "B_transfer": 3, "B_hold": 4,
                    "B_return": 5, "A_hold2": 6, "A_return": 7, "center": 8}[phase]],
        com_x_mm=[f("com_x_mm")], com_y_mm=[f("com_y_mm")],
        roll_deg=[f("roll_deg", f("roll"))], pitch_deg=[f("pitch_deg", f("pitch"))],
        tilt_deg=[f("tilt_deg", f("tilt"))],
        left_fn=[f("left_fn_n", f("left_fn"))], right_fn=[f("right_fn_n", f("right_fn"))],
        left_cnt=[f("left_contact_count", f("left_cnt"))],
        right_cnt=[f("right_contact_count", f("right_cnt"))],
        com_margin_left_mm=[f("com_margin_left_mm")],
        soft_min_rad=[f("soft_min_rad", f("soft_min"))],
        lhr_soft_rad=[f("left_hip_roll_soft_rad", f("left_hip_roll_soft"))],
        phys_min_rad=[f("phys_min_rad", f("phys_min"))],
        max_torque_ratio=[f("max_torque_ratio", f("max_ratio"))],
        sat99_count=[f("sat99_count", f("sat99"))],
        other_count=[f("other_contact_count", f("other_cnt"))],
        self_collision=[f("self_collision_found", f("self_found"))],
        lslip_mm=[f("lslip_mm", f("lslip"))], rslip_mm=[f("rslip_mm", f("rslip"))],
        finite_step=[bool(f("finite", 1.0))],
    )


def _online_run(rows, init_xy):
    acc = TC.TerminalChecklistAccumulator(1, "cpu", weight_n=WEIGHT_N, max_steps=780)
    acc.reset_envs(init_com_x=torch.tensor([init_xy[0]]), init_com_y=torch.tensor([init_xy[1]]))
    for i, row in enumerate(rows):
        last = i == len(rows) - 1
        finished = len(rows) == 780 and last
        acc.update(**_row_to_acc_args(row), b_hold_id=4)
    checks = acc.get_checks(
        terminated=torch.tensor([False]),
        truncated=torch.tensor([len(rows) == 780 and not (rows[-1].get("terminated") == "True")]),
    )
    return {k: bool(v[0].item()) for k, v in checks.items()}, acc


def test_checklist_keys_exact_match_reward_v1():
    assert tuple(TC.CHECKLIST_KEYS) == tuple(R.REQUIRED_TERMINAL_RETURN_CHECKS)
    assert len(TC.CHECKLIST_KEYS) == 20
    assert set(TC.CHECKLIST_TO_OFFICIAL21.keys()) == set(TC.CHECKLIST_KEYS)
    assert set(TC.OFFICIAL21_NOT_IN_CHECKLIST).issubset(set(EV.OFFICIAL_21_CHECK_NAMES))
    assert set(TC.CHECKLIST_NOT_IN_OFFICIAL21).issubset(set(TC.CHECKLIST_KEYS))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_baseline_frozen_rows_online_and_evaluator_match(seed):
    rows, init = _baseline_rows(seed)
    online, acc = _online_run(rows, init)
    row_chk = TC.evaluate_terminal_checks_from_rows(
        rows, weight_n=WEIGHT_N, initial_com_xy_mm=init
    )
    assert online == row_chk
    assert all(online.values()) and len(online) == 20
    ev = EV.evaluate_rows(rows, weight_n=WEIGHT_N, initial_com_xy_mm=init)
    cmp = TC.compare_checklist_to_evaluator(online, ev["official_21"])
    assert cmp["all_mapped_match"] and cmp["mismatches"] == []
    assert ev["pass_21"] is True
    # online checks feed Gate4.1 terminal_return_checks_passed exactly
    ok, failed = R.terminal_return_checks_passed(online)
    assert ok and failed == []


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_model10_rows_online_and_evaluator_match(seed):
    rows = _model10_rows(seed)
    init = (float(rows[0]["init_com_x_mm"]), float(rows[0]["init_com_y_mm"]))
    online, _ = _online_run(rows, init)
    row_chk = TC.evaluate_terminal_checks_from_rows(
        rows, weight_n=WEIGHT_N, initial_com_xy_mm=init
    )
    assert online == row_chk
    assert all(online.values())
    ev = EV.evaluate_rows(rows, weight_n=WEIGHT_N)
    cmp = TC.compare_checklist_to_evaluator(online, ev["official_21"])
    assert cmp["all_mapped_match"] and cmp["mismatches"] == []


def test_synthetic_true_failures_each_check_and_fail_closed_bonus():
    rows, init = _baseline_rows(0)
    # baseline rows use column names metrics.csv: soft_min, phys_min, max_ratio, sat99, other_cnt, self_found... etc
    base_online, _ = _online_run(rows, init)
    assert all(base_online.values())

    def mutate(fn):
        rr = copy.deepcopy(rows)
        fn(rr)
        return rr

    def set_last(key, val, idx=-1):
        return lambda rr: rr[idx].__setitem__(key, str(val))

    mutations = []
    # complete_780: 779 rows
    mutations.append(("complete_780", lambda rr: rr.pop(), lambda c: not c["complete_780"]))
    # final force below 5%BW
    mutations.append(("both_feet_contact_force_final", set_last("left_fn", 0.2), lambda c: not c["both_feet_contact_force_final"]))
    mutations.append(("com_xy_residual_le_2mm", set_last("com_x_mm", float(rows[-1]["com_x_mm"]) + 3.0), lambda c: not c["com_xy_residual_le_2mm"]))
    mutations.append(("roll_pitch_le_3deg_final", set_last("roll_deg", 4.0), lambda c: not c["roll_pitch_le_3deg_final"]))
    mutations.append(("whole_soft_margin_ge_0p03", set_last("soft_min", 0.02, 5), lambda c: not c["whole_soft_margin_ge_0p03"]))
    # hold lhr soft: find a B_hold row
    hold_i = next(i for i, r in enumerate(rows) if r["phase"] == "B_hold")
    mutations.append(("hold_left_hip_roll_soft_ge_0p03", set_last("left_hip_roll_soft", 0.02, hold_i), lambda c: not c["hold_left_hip_roll_soft_ge_0p03"]))
    mutations.append(("physical_margin_gt_0", set_last("phys_min", 0.0, 5), lambda c: not c["physical_margin_gt_0"]))
    mutations.append(("max_torque_ratio_le_0p30", set_last("max_ratio", 0.31, 5), lambda c: not c["max_torque_ratio_le_0p30"]))
    mutations.append(("sat99_count_zero", set_last("sat99", 1.0, 5), lambda c: not c["sat99_count_zero"]))
    mutations.append(("other_body_contact_zero", set_last("other_cnt", 1.0, 5), lambda c: not c["other_body_contact_zero"]))
    mutations.append(("self_collision_zero", set_last("self_found", 1.0, 5), lambda c: not c["self_collision_zero"]))
    mutations.append(("finite_all_steps", set_last("finite", "False", 5), lambda c: not c["finite_all_steps"]))
    mutations.append(("tilt_max_le_35deg", set_last("tilt", 36.0, 5), lambda c: not c["tilt_max_le_35deg"]))
    mutations.append(("slip_left_le_5mm", set_last("lslip", 5.1, 5), lambda c: not c["slip_left_le_5mm"]))
    mutations.append(("slip_right_le_5mm", set_last("rslip", 5.1, 5), lambda c: not c["slip_right_le_5mm"]))
    mutations.append(("no_contact_loss_whole", set_last("left_cnt", 0.0, 5), lambda c: not c["no_contact_loss_whole"]))
    # reimpact: prev right_fn=0, current right_fn=2.0 (prev row exists)
    def mk_reimpact(rr):
        rr[5]["right_fn"] = "0.0"
        rr[6]["right_fn"] = "2.0"
    mutations.append(("no_reimpact_whole", mk_reimpact, lambda c: not c["no_reimpact_whole"]))
    mutations.append(("hold_com_margin_min_ge_0mm", set_last("com_margin_left_mm", -0.1, hold_i), lambda c: not c["hold_com_margin_min_ge_0mm"]))
    def set_hold_margin_mean(rr):
        for i, r in enumerate(rr):
            if r["phase"] == "B_hold":
                r["com_margin_left_mm"] = "0.5"
    mutations.append(("hold_com_margin_mean_ge_1mm", set_hold_margin_mean, lambda c: not c["hold_com_margin_mean_ge_1mm"]))

    for key, fn, expect in mutations:
        rr = mutate(fn)
        # use row-based function for mutations including reimpact/contact loss; online for full-length ones
        if key in ("complete_780",):
            c = TC.evaluate_terminal_checks_from_rows(rr, weight_n=WEIGHT_N, initial_com_xy_mm=init)
            assert c[key] is False
        else:
            c = TC.evaluate_terminal_checks_from_rows(rr, weight_n=WEIGHT_N, initial_com_xy_mm=init)
            assert expect(c), (key, {k: v for k, v in c.items() if not v})
        # fail-closed terminal bonus via reward_v1
        ok, failed = R.terminal_return_checks_passed(c)
        assert not ok and key in failed
    # directly test online accumulator false for a full-length mutation and incomplete ep
    rr = mutate(set_last("soft_min", 0.02, 5))
    online_bad, _ = _online_run(rr, init)
    assert online_bad["whole_soft_margin_ge_0p03"] is False
    rr2 = rows[:-1]
    online_short, _ = _online_run(rr2, init)
    assert online_short["complete_780"] is False
    assert online_short["timeout_not_safety_termination"] is False
    # missing item in checks_all_true must raise rather than silently grant bonus
    with pytest.raises(KeyError):
        TC.checks_all_true({k: torch.tensor([True]) for k in TC.CHECKLIST_KEYS[:-1]})
    with pytest.raises(KeyError):
        TC.checks_all_true({**{k: torch.tensor([True]) for k in TC.CHECKLIST_KEYS}, "extra": torch.tensor([True])})
    # missing/False item in terminal_return_checks_passed fail-closed
    c2 = dict(base_online); c2.pop("no_reimpact_whole")
    ok2, failed2 = R.terminal_return_checks_passed(c2)
    assert not ok2 and "no_reimpact_whole" in failed2


def test_accumulator_reset_and_missing_hold_fails():
    acc = TC.TerminalChecklistAccumulator(2, "cpu", weight_n=WEIGHT_N, max_steps=780)
    rows, init = _baseline_rows(0)
    # feed only init phase rows (no hold/center) for env0; center final for env1 via env ids not supported on
    # single-row update because accumulator updates all envs; test reset clears state
    acc.reset_envs(init_com_x=torch.tensor([init[0], init[0]]), init_com_y=torch.tensor([init[1], init[1]]))
    args = _row_to_acc_args(rows[0])
    # duplicate to 2 envs
    args2 = {k: (v * 2 if isinstance(v, list) else v) for k, v in args.items()}
    acc.update(**args2)
    assert acc.step_count.tolist() == [1, 1]
    acc.reset_envs(torch.tensor([1]), init_com_x=torch.tensor([5.0]), init_com_y=torch.tensor([6.0]))
    assert acc.step_count.tolist() == [1, 0]
    # episode with no B_hold can never satisfy hold checks
    acc2 = TC.TerminalChecklistAccumulator(1, "cpu", weight_n=WEIGHT_N, max_steps=780)
    acc2.reset_envs(init_com_x=torch.tensor([0.0]), init_com_y=torch.tensor([0.0]))
    for i in range(1):
        acc2.update(**_row_to_acc_args(rows[i]))
    checks = acc2.get_checks(terminated=torch.tensor([False]), truncated=torch.tensor([False]))
    assert not bool(checks["hold_com_margin_min_ge_0mm"][0])
    assert not bool(checks["hold_com_margin_mean_ge_1mm"][0])
