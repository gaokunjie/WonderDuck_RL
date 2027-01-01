#!/usr/bin/env python3
"""Gate 4.1 unit tests for independent T15 reward_v1 (offline, pure CPU, no env)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import reward_v1 as R  # noqa: E402
from reward_v1 import PHASE_ID  # noqa: E402

torch.set_num_threads(1)
W = 7.6551


def rfn_for(l_pct: float, n: int = 1) -> torch.Tensor:
    return torch.full((n,), float(l_pct) * W / 100.0, dtype=torch.float32)


def pvec(name: str, n: int = 1) -> torch.Tensor:
    return torch.full((n,), PHASE_ID[name], dtype=torch.long)


# --- load band candidates -------------------------------------------------
def test_load_band_piecewise_values_and_boundaries():
    L = torch.tensor([0.0, 5.0, 10.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 20.0, 25.0])
    r = R.load_band_piecewise_linear(L)
    assert torch.allclose(r[5:8], torch.tensor([4.0, 4.0, 4.0]), atol=0)  # 14,15,16 flat high
    expected = torch.tensor([-3.0, -0.5, 2.0, 3.0, 3.5, 4.0, 4.0, 4.0, 3.5, 3.0, 2.0, -0.5])
    assert torch.allclose(r, expected, atol=1e-6)
    # continuity around boundaries
    for b in (14.0, 16.0):
        left = R.load_band_piecewise_linear(torch.tensor([b - 1e-4]))
        right = R.load_band_piecewise_linear(torch.tensor([b + 1e-4]))
        assert abs(float(left) - 4.0) < 1e-4 and abs(float(right) - 4.0) < 1e-4


def test_load_band_piecewise_direction_and_no_plateau():
    low = torch.arange(0.0, 14.0, 0.5)
    high = torch.arange(16.0, 30.5, 0.5)
    r_low = R.load_band_piecewise_linear(low)
    r_high = R.load_band_piecewise_linear(high)
    # L<14: increasing L must strictly increase reward (lower load is penalized)
    assert bool((r_low[1:] > r_low[:-1]).all())
    # L>16: increasing L must strictly decrease reward
    assert bool((r_high[1:] < r_high[:-1]).all())
    # no accidental plateau outside band: adjacent differences equal nonzero slope
    assert torch.allclose((r_low[1:] - r_low[:-1]), torch.full_like(r_low[:-1], 0.25), atol=1e-5)
    assert torch.allclose((r_high[1:] - r_high[:-1]), torch.full_like(r_high[:-1], -0.25), atol=1e-5)


def test_load_band_smooth_candidate_properties():
    L = torch.tensor([10.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 20.0, 25.0])
    r = R.load_band_smooth_quadratic(L)
    expected = torch.tensor([0.8, 3.2, 3.8, 4.0, 4.0, 4.0, 3.8, 3.2, 0.8, -12.2])
    assert torch.allclose(r, expected, atol=1e-5)
    # zero derivative right at boundary (smooth C1), nonzero outside via finite diff
    eps = 1e-3
    d_left = (float(R.load_band_smooth_quadratic(torch.tensor([14.0]))) - float(R.load_band_smooth_quadratic(torch.tensor([14.0 - eps])))) / eps
    d_right = (float(R.load_band_smooth_quadratic(torch.tensor([16.0 + eps]))) - float(R.load_band_smooth_quadratic(torch.tensor([16.0])))) / eps
    assert abs(d_left) < 0.01 and abs(d_right) < 0.01
    # smooth candidate is weaker immediately outside band than piecewise
    L_near = torch.tensor([13.5, 16.5])
    assert bool((R.load_band_smooth_quadratic(L_near) > R.load_band_piecewise_linear(L_near)).all())


def test_selected_load_reward_phase_and_gate():
    p = torch.tensor([PHASE_ID["B_hold"], PHASE_ID["B_hold"], PHASE_ID["B_transfer"], PHASE_ID["A_hold"], PHASE_ID["B_return"]])
    r = rfn_for(15.0, 5)
    gate = torch.ones(5, dtype=torch.bool)
    safe = torch.ones(5, dtype=torch.bool)
    out = R.load_band_reward_v1(r, p, gate, safe)
    assert abs(float(out[0]) - 4.0) < 1e-6 and abs(float(out[1]) - 4.0) < 1e-6
    assert torch.allclose(out[2:], torch.zeros(3), atol=0)  # only B_hold rewarded
    # contact gate removes positive reward
    gate2 = torch.tensor([False, True, True, True, True])
    out2 = R.load_band_reward_v1(r, p, gate2, safe)
    assert float(out2[0]) == 0.0 and abs(float(out2[1]) - 4.0) < 1e-6
    # safe mask removes positive reward
    safe2 = torch.tensor([False, True, True, True, True])
    out3 = R.load_band_reward_v1(r, p, gate, safe2)
    assert float(out3[0]) == 0.0
    # negative outside-band penalty persists even if contact gate false (no free out-of-band)
    r_high = rfn_for(25.0, 1)
    out_neg = R.load_band_reward_v1(r_high, pvec("B_hold"), torch.zeros(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool))
    assert abs(float(out_neg) - (-0.5)) < 1e-6
    r_low = rfn_for(12.0, 1)
    out_low = R.load_band_reward_v1(r_low, pvec("B_hold"), torch.zeros(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool))
    assert float(out_low) == 0.0  # positive below-band reward is gated off; no reward without contact


# --- rolling10 -----------------------------------------------------------
def test_rolling10_complete_windows_no_padding():
    x = torch.arange(12.0).reshape(1, 12)
    w = R.rolling10_complete_windows(x)
    assert w.shape == (1, 3)
    assert torch.allclose(w[0], torch.tensor([4.5, 5.5, 6.5]))
    short = torch.zeros(1, 9)
    assert R.rolling10_complete_windows(short).shape == (1, 0)
    with pytest.raises(ValueError):
        R.rolling10_band_penalty_v1(torch.full((1, 9), 15.0), pvec("B_hold"))
    with pytest.raises(ValueError):
        R.rolling10_band_penalty_v1(torch.full((1, 11), 15.0), pvec("B_hold"))


def test_rolling10_band_penalty_values_and_phase():
    vals = torch.tensor([12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 20.0])
    wins = vals[:, None].repeat(1, 10)
    p = pvec("B_hold", len(vals))
    out = R.rolling10_band_penalty_v1(wins, p)
    # inside band zero; outside symmetric quadratic
    assert torch.allclose(out[2:5], torch.zeros(3), atol=0)
    assert abs(float(out[0]) - (-0.5)) < 1e-6  # d=2, 0.5*(2/2)^2
    assert abs(float(out[1]) - (-0.125)) < 1e-6
    assert abs(float(out[5]) - (-0.125)) < 1e-6
    assert abs(float(out[6]) - (-0.5)) < 1e-6
    assert abs(float(out[7]) - (-2.0)) < 1e-6
    # no penalty outside B_hold
    p_other = torch.full_like(p, PHASE_ID["B_transfer"])
    assert torch.allclose(R.rolling10_band_penalty_v1(wins, p_other), torch.zeros(len(vals)))
    # None -> zero
    assert torch.allclose(R.rolling10_band_penalty_v1(None, torch.tensor([PHASE_ID["B_hold"]])), torch.zeros(1))


def test_rolling10_does_not_conflict_with_target15_and_catches_sustained_low():
    def combo(L):
        r = rfn_for(L, 1)
        p = pvec("B_hold")
        g = torch.ones(1, dtype=torch.bool)
        load = float(R.load_band_reward_v1(r, p, g, torch.ones(1, dtype=torch.bool))[0])
        roll = float(R.rolling10_band_penalty_v1(torch.full((1, 10), L), p)[0])
        return load, roll, load + roll
    l15 = combo(15.0)
    l12 = combo(12.0)
    l14 = combo(14.0)
    l16 = combo(16.0)
    l18 = combo(18.0)
    assert l15 == (4.0, 0.0, 4.0)
    assert l14 == (4.0, 0.0, 4.0)
    assert l16 == (4.0, 0.0, 4.0)
    assert l12[2] < l15[2] and l18[2] < l15[2]
    assert l12[1] < 0 and l18[1] < 0


def test_instant_peak_not_masked_by_rolling_or_mean():
    # 75 B_hold steps: one 25% peak, rest tuned so mean = 15%; rolling stays in band
    peak = 25.0
    rest = (15.0 * 75 - peak) / 74.0
    loads = torch.full((75,), rest)
    loads[37] = peak
    assert abs(float(loads.mean()) - 15.0) < 1e-4
    wins = R.rolling10_complete_windows(loads)
    peak_pen = R.single_step_peak_penalty_v1(rfn_for(peak), pvec("B_hold"))
    assert float(peak_pen) < -1.5  # nonzero peak penalty even when rolling stays inside band
    assert float(wins.max()) < 16.0  # spike hidden inside rolling band
    raw_windows = loads.unfold(0, 10, 1)  # (66,10)
    roll_pen = R.rolling10_band_penalty_v1(raw_windows, pvec("B_hold", raw_windows.shape[0]))
    assert torch.allclose(roll_pen, torch.zeros_like(roll_pen), atol=1e-6)


# --- single step peak ----------------------------------------------------
def test_single_step_peak_values_phase_and_direction():
    vals = torch.tensor([0.0, 18.0, 19.0, 20.0, 22.0, 25.0])
    out = R.single_step_peak_penalty_v1(rfn_for(0.0, 1).expand(len(vals)) * 0 + torch.tensor(vals) * W / 100.0, pvec("B_hold", len(vals)))
    assert torch.allclose(out[:2], torch.zeros(2), atol=0)
    assert float(out[3]) == pytest.approx(-0.16, abs=1e-6)
    assert float(out[4]) == pytest.approx(-0.64, abs=1e-6)
    assert float(out[5]) == pytest.approx(-1.96, abs=1e-6)
    assert bool((out[2:] < out[1:-1]).all())
    # phase weights retained: B_transfer 0.25, B_return 0.5, others 0
    out_p = R.single_step_peak_penalty_v1(
        rfn_for(20.0, 3),
        torch.tensor([PHASE_ID["B_hold"], PHASE_ID["B_transfer"], PHASE_ID["B_return"]]),
    )
    assert torch.allclose(out_p, torch.tensor([-0.16, -0.04, -0.08]), atol=1e-6)
    assert float(R.single_step_peak_penalty_v1(rfn_for(25.0), pvec("A_hold"))) == 0.0


# --- contact quality gate ------------------------------------------------
def _valid_gate_inputs(n=1):
    return dict(
        left_count=torch.tensor([3.0] * n),
        right_count=torch.tensor([3.0] * n),
        left_min_z_mm=torch.tensor([-0.5] * n),
        right_min_z_mm=torch.tensor([-0.4] * n),
        left_fn_n=torch.tensor([4.0] * n),
        right_fn_n=torch.tensor([1.0] * n),
        prev_left_count=torch.tensor([3.0] * n),
        prev_right_count=torch.tensor([3.0] * n),
        prev_left_fn_n=torch.tensor([4.0] * n),
        prev_right_fn_n=torch.tensor([1.0] * n),
        left_slot_mask=torch.tensor([7] * n),
        right_slot_mask=torch.tensor([7] * n),
        prev_left_slot_mask=torch.tensor([7] * n),
        prev_right_slot_mask=torch.tensor([7] * n),
    )


def test_contact_gate_valid_and_failures():
    kw = _valid_gate_inputs()
    g = R.contact_quality_gate(**kw)
    assert bool(g["gate"].all()) and bool(g["slot_stability_checked"]) and not bool(g["reimpact"].any())
    # hover right >2mm
    kw2 = _valid_gate_inputs(); kw2["right_min_z_mm"] = torch.tensor([2.5])
    g2 = R.contact_quality_gate(**kw2)
    assert not bool(g2["gate"][0]) and bool(g2["right_hover"][0])
    # left contact loss
    kw3 = _valid_gate_inputs(); kw3["left_count"] = torch.tensor([0.0])
    assert not bool(R.contact_quality_gate(**kw3)["gate"][0])
    # reimpact from zero contact to positive
    kw4 = _valid_gate_inputs(); kw4["prev_right_count"] = torch.tensor([0.0])
    g4 = R.contact_quality_gate(**kw4)
    assert bool(g4["reimpact"][0]) and not bool(g4["gate"][0])
    # reimpact from ~zero force to >0.05W
    kw5 = _valid_gate_inputs(); kw5["prev_right_fn_n"] = torch.tensor([1e-8]); kw5["right_fn_n"] = torch.tensor([0.5])
    assert bool(R.contact_quality_gate(**kw5)["reimpact"][0])
    # contact slot switching blocked
    kw6 = _valid_gate_inputs(); kw6["right_slot_mask"] = torch.tensor([3])
    g6 = R.contact_quality_gate(**kw6)
    assert bool(g6["contact_switch"][0]) and not bool(g6["gate"][0])


def test_contact_gate_missing_masks_fail_closed_and_offline_mode():
    kw = _valid_gate_inputs()
    for k in ("left_slot_mask", "right_slot_mask", "prev_left_slot_mask", "prev_right_slot_mask"):
        kw.pop(k)
    g = R.contact_quality_gate(**kw)
    assert not bool(g["gate"][0]) and not bool(g["slot_stability_checked"])
    g_off = R.contact_quality_gate(**kw, enforce_slot_stability=False)
    assert bool(g_off["gate"][0]) and not bool(g_off["slot_stability_checked"])
    # positive load reward with fail-closed missing masks is zero
    r = R.load_band_reward_v1(rfn_for(15.0), pvec("B_hold"), g["gate"], torch.ones(1, dtype=torch.bool))
    assert float(r) == 0.0


# --- support / posture ---------------------------------------------------
def test_support_com_b_hold_only_and_gated():
    p = torch.tensor([PHASE_ID["B_hold"], PHASE_ID["B_transfer"], PHASE_ID["A_transfer"], PHASE_ID["center"]])
    lf = torch.tensor([6.0, 6.0, 6.0, 6.0])
    rf = torch.tensor([1.0, 1.0, 1.0, 1.0])
    margin = torch.tensor([1.5, 1.5, 1.5, 1.5])
    safe = torch.ones(4, dtype=torch.bool)
    gate = torch.ones(4, dtype=torch.bool)
    out = R.support_com_reward_v1(p, lf, rf, margin, safe, gate)
    assert abs(float(out[0]) - (0.5 * (6 / 7 - 0.5) / 0.5 + 2.0 * 1.0)) < 1e-6
    assert torch.allclose(out[1:], torch.zeros(3), atol=0)  # no constant +2 outside B_hold
    gate2 = torch.tensor([False, True, True, True])
    assert float(R.support_com_reward_v1(p, lf, rf, margin, safe, gate2)[0]) == 0.0
    # near-zero COM margin produces small/negative margin contribution, not full saturation
    margin_zero = torch.tensor([0.05, 1.5, 1.5, 1.5])
    out_z = R.support_com_reward_v1(p, lf, rf, margin_zero, safe, gate)
    assert float(out_z[0]) < float(out[0]) and abs(float(out_z[0])) < 1.0


def test_posture_phase_weights_and_no_safety_threshold_change():
    assert R.POSTURE_PHASE_WEIGHTS_V1["B_hold"] == 1.0
    assert R.POSTURE_PHASE_WEIGHTS_V1["A_transfer"] < 0.5
    assert R.POSTURE_PHASE_WEIGHTS_V1["B_transfer"] < 1.0
    assert R.POSTURE_PHASE_WEIGHTS_V1["A_return"] == 0.0 and R.POSTURE_PHASE_WEIGHTS_V1["center"] == 0.0
    p = torch.tensor([PHASE_ID["B_hold"], PHASE_ID["A_transfer"], PHASE_ID["B_transfer"], PHASE_ID["A_return"], PHASE_ID["center"]])
    ref_b = R.POSTURE_REF_DEG["B_hold"]
    roll = torch.tensor([ref_b[0]] * 5, dtype=torch.float32)
    pitch = torch.tensor([ref_b[1]] * 5, dtype=torch.float32)
    safe = torch.ones(5, dtype=torch.bool)
    out = R.posture_penalty_v1(p, roll, pitch, safe)
    assert abs(float(out[0])) < 1e-6  # B_hold exact ref -> 0
    assert -1.0 < float(out[1]) < 0.0  # mismatch in A_transfer bounded by reduced weight
    assert float(out[3]) == 0.0 and float(out[4]) == 0.0
    # known B_hold mismatch (0,0): old weight1.0*0.5*((25.11/5)^2+(3.28/3)^2)
    d2 = (25.11 / 5) ** 2 + (3.28 / 3) ** 2
    out_mis = R.posture_penalty_v1(torch.tensor([PHASE_ID["B_hold"]]), torch.tensor([0.0]), torch.tensor([0.0]), torch.ones(1, dtype=torch.bool))
    assert float(out_mis) == pytest.approx(-0.5 * d2, abs=1e-4)
    # A_transfer same mismatch reduced 5x vs old phase weight 0.5
    out_a = R.posture_penalty_v1(torch.tensor([PHASE_ID["A_transfer"]]), torch.tensor([0.0]), torch.tensor([0.0]), torch.ones(1, dtype=torch.bool))
    d2_a = ((11.63 / 5) ** 2 + (1.62 / 3) ** 2)
    assert float(out_a) == pytest.approx(-0.5 * 0.10 * d2_a, abs=1e-4)
    assert float(out_a) > -0.5 * 0.5 * d2_a  # strictly milder than old weight 0.5*0.5


# --- slip barrier --------------------------------------------------------
def test_slip_soft_barrier_monotone_and_small_slip_mild():
    slips = torch.tensor([0.0, 0.5, 1.0, 2.0, 3.0, 3.75, 4.0, 4.3, 4.5, 4.7, 4.9, 5.0, 5.2, 6.0])
    out = R.slip_soft_barrier_penalty_v1(slips, torch.zeros_like(slips))
    assert float(out[0]) == 0.0
    assert float(out[1]) > -0.01  # 0.5mm very mild
    assert bool((out[1:] < out[:-1]).all())  # strictly more negative as slip grows
    assert torch.isfinite(out).all()
    assert R.SLIP_LIMIT_MM == 5.0  # official limit untouched
    # near-limit slope steepens vs base
    right = R.slip_soft_barrier_penalty_v1(torch.zeros_like(slips), slips)
    d43_49 = float(right[10] - right[7])  # 4.3 -> 4.9
    old = lambda r: -0.5 * (r / 5.0) ** 2
    old_d = old(4.9) - old(4.3)
    assert d43_49 < old_d - 1.0  # much larger penalty increase than old (~-0.11)
    assert abs(float(right[11]) + 2.15) < 1e-4  # base 0.15 + barrier 2.0 at 5mm
    # beyond limit grows continuously (no cap plateau)
    assert float(right[12]) < float(right[11]) and float(right[13]) < float(right[12])


# --- terminal checks / return -------------------------------------------
def _all_terminal_checks_true():
    return {k: True for k in R.REQUIRED_TERMINAL_RETURN_CHECKS}


def test_terminal_checks_fail_closed_and_missing_detected():
    ok, failed = R.terminal_return_checks_passed(_all_terminal_checks_true())
    assert ok and failed == []
    checks = _all_terminal_checks_true(); checks.pop("hold_com_margin_mean_ge_1mm")
    ok2, failed2 = R.terminal_return_checks_passed(checks)
    assert not ok2 and "hold_com_margin_mean_ge_1mm" in failed2
    checks2 = _all_terminal_checks_true(); checks2["both_feet_contact_force_final"] = False
    ok3, failed3 = R.terminal_return_checks_passed(checks2)
    assert not ok3 and failed3 == ["both_feet_contact_force_final"]


def test_return_reward_terminal_bonus_requires_full_checks_and_gate():
    p = torch.tensor([PHASE_ID["A_return"], PHASE_ID["center"], PHASE_ID["center"], PHASE_ID["B_hold"]])
    args = dict(
        phase_ids=p,
        com_x_mm=torch.zeros(4), com_y_mm=torch.zeros(4),
        home_com_x_mm=torch.zeros(4), home_com_y_mm=torch.zeros(4),
        roll_deg=torch.zeros(4), pitch_deg=torch.zeros(4),
        left_count=torch.tensor([3.0, 3.0, 0.2, 3.0]), right_count=torch.tensor([3.0, 3.0, 3.0, 3.0]),
        safe_mask=torch.ones(4, dtype=torch.bool),
        contact_gate=torch.tensor([True, True, False, True]),
        is_terminal=torch.tensor([True, True, True, True]),
        terminal_checks_pass=torch.tensor([True, True, True, True]),
    )
    out = R.return_home_reward_v1(**args)
    # A_return dense 1 + bonus 5; center dense 2 + bonus 5; gated center 0; B_hold 0
    assert torch.allclose(out, torch.tensor([6.0, 7.0, 0.0, 0.0]), atol=1e-6)
    # terminal checks fail -> dense only, no bonus
    args2 = dict(args); args2["terminal_checks_pass"] = torch.tensor([False, False, False, False])
    out2 = R.return_home_reward_v1(**args2)
    assert torch.allclose(out2, torch.tensor([1.0, 2.0, 0.0, 0.0]), atol=1e-6)
    # not terminal -> dense only
    args3 = dict(args); args3["is_terminal"] = False
    out3 = R.return_home_reward_v1(**args3)
    assert torch.allclose(out3, torch.tensor([1.0, 2.0, 0.0, 0.0]), atol=1e-6)
    # single terminal center row gets dense 2 + bonus 5
    args4 = {k: (v[1:2] if torch.is_tensor(v) else v) for k, v in args.items()}
    out4 = R.return_home_reward_v1(**args4)
    assert torch.allclose(out4, torch.tensor([7.0]), atol=1e-6)


# --- aggregate / finite / phase gating ----------------------------------
def test_aggregate_components_finite_and_raises():
    comps = {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([-0.5, -1.0])}
    total, logged = R.aggregate_reward_components_v1(comps)
    assert torch.allclose(total, torch.tensor([0.5, 1.0]))
    assert set(logged.keys()) == {"a", "b"}
    with pytest.raises(ValueError):
        R.aggregate_reward_components_v1({"a": torch.tensor([float("nan")])})
    with pytest.raises(ValueError):
        R.aggregate_reward_components_v1({"a": torch.tensor([1.0]), "b": torch.tensor([1.0, 2.0])})
    with pytest.raises(ValueError):
        R.load_band_piecewise_linear(torch.tensor([float("inf")]))
    with pytest.raises(ValueError):
        R.contact_quality_gate(
            left_count=torch.tensor([float("nan")]), right_count=torch.tensor([1.0]),
            left_min_z_mm=torch.tensor([0.0]), right_min_z_mm=torch.tensor([0.0]),
            left_fn_n=torch.tensor([1.0]), right_fn_n=torch.tensor([1.0]),
        )


def test_compute_components_all_finite_and_phase_gated():
    n = 2
    kw = dict(
        phase_ids=torch.tensor([PHASE_ID["B_hold"], PHASE_ID["A_hold"]]),
        left_fn_n=torch.tensor([5.0, 5.0]), right_fn_n=torch.tensor([1.15, 1.15]),
        com_margin_left_mm=torch.tensor([1.5, 1.5]),
        com_x_mm=torch.tensor([0.0, 0.0]), com_y_mm=torch.tensor([0.0, 0.0]),
        home_com_x_mm=torch.tensor([0.0, 0.0]), home_com_y_mm=torch.tensor([0.0, 0.0]),
        roll_deg=torch.tensor([-25.0, 0.0]), pitch_deg=torch.tensor([3.0, 0.0]),
        ang_vel_xy=torch.zeros((n, 2)),
        soft_margin_rad=torch.full((n, 14), 0.2),
        lslip_mm=torch.tensor([1.0, 1.0]), rslip_mm=torch.tensor([2.0, 2.0]),
        max_torque_ratio=torch.tensor([0.1, 0.1]), sat99=torch.zeros(n),
        prev_residual_u=torch.zeros((n, 14)), curr_residual_u=torch.zeros((n, 14)),
        left_count=torch.tensor([3.0, 3.0]), right_count=torch.tensor([3.0, 3.0]),
        left_min_z_mm=torch.tensor([-0.5, -0.5]), right_min_z_mm=torch.tensor([-0.5, -0.5]),
        prev_left_count=torch.tensor([3.0, 3.0]), prev_right_count=torch.tensor([3.0, 3.0]),
        prev_left_fn_n=torch.tensor([5.0, 5.0]), prev_right_fn_n=torch.tensor([1.15, 1.15]),
        left_slot_mask=torch.tensor([1, 1]), right_slot_mask=torch.tensor([1, 1]),
        prev_left_slot_mask=torch.tensor([1, 1]), prev_right_slot_mask=torch.tensor([1, 1]),
        safe_mask=torch.ones(n, dtype=torch.bool),
        is_terminal=torch.zeros(n, dtype=torch.bool),
        terminal_checks_pass=torch.zeros(n, dtype=torch.bool),
        rolling10_window_bw=torch.full((n, 10), 15.0),
        rolling10_complete_mask=torch.tensor([True, False]),
    )
    out = R.compute_components_v1(**kw)
    assert "total" in out and len(out) == 12
    for k, v in out.items():
        assert torch.isfinite(v).all(), k
    # B_hold load full; A_hold load zero; rolling masked zero on A_hold row
    assert abs(float(out["load"][0]) - 4.0) < 1e-5
    assert float(out["load"][1]) == 0.0
    assert float(out["peak_roll10"][0]) == 0.0 and float(out["peak_roll10"][1]) == 0.0
    # positive support only B_hold
    assert float(out["support_com"][1]) == 0.0
