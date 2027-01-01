#!/usr/bin/env python3
"""Gate 4.1 test: offline validation artifacts and 12 synthetic boundary cases."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
JSON_PATH = HERE / "analysis/gate41_offline_validation.json"


def _load():
    assert JSON_PATH.exists(), "run gate41_offline_validation.py first"
    return json.loads(JSON_PATH.read_text())


def test_12_synthetic_cases_all_expected_and_complete_fields():
    j = _load()
    cases = j["synthetic_12_cases"]
    assert len(cases) == 12
    assert [c["case_id"] for c in cases] == list(range(1, 13))
    assert j["all_12_cases_expected_ok"] is True
    assert j["all_cross_checks_ok"] is True
    keys = {"load", "peak_single", "peak_roll10", "support_com", "posture", "angvel", "soft_margin", "slip", "torque_sat", "residual_smooth", "return", "total"}
    for c in cases:
        assert c["expected_ok"] is True, (c["case_id"], c["expected_reason_detail"])
        assert keys.issubset(c["new_components_mean_b_hold"].keys())
        assert keys.issubset(c["new_components_mean_all"].keys())
        assert keys.issubset(c["old_components_mean_all"].keys())
        for k in ("total_mean_new_all", "total_mean_new_b_hold", "total_mean_old_all", "total_mean_old_b_hold",
                  "delta_total_new_minus_old_all", "delta_total_new_minus_old_b_hold"):
            assert isinstance(c[k], (int, float))
        assert c["expected_reason_detail"]
        assert c["contact_gate"]["b_hold_steps"] == 75


def test_specific_case_quantitative_checks():
    j = _load()
    by_id = {c["case_id"]: c for c in j["synthetic_12_cases"]}
    # sustained 15/12/18
    assert abs(by_id[1]["new_components_mean_b_hold"]["load"] - 4.0) < 1e-4
    assert abs(by_id[2]["new_components_mean_b_hold"]["load"] - 3.0) < 1e-4
    assert by_id[2]["new_components_mean_b_hold"]["peak_roll10"] < -0.4
    assert abs(by_id[3]["new_components_mean_b_hold"]["load"] - 3.0) < 1e-4
    assert by_id[3]["new_components_mean_b_hold"]["peak_roll10"] < -0.4
    assert by_id[2]["total_mean_new_b_hold"] < by_id[1]["total_mean_new_b_hold"]
    assert by_id[3]["total_mean_new_b_hold"] < by_id[1]["total_mean_new_b_hold"]
    # single peak masked by rolling but caught by peak term
    assert by_id[4]["new_components_mean_b_hold"]["peak_roll10"] > -1e-4
    assert by_id[4]["new_components_b_hold_min"]["peak_single"] < -1.5
    # mean15 rolling low detected
    assert by_id[5]["new_components_mean_b_hold"]["peak_roll10"] < -0.15
    assert by_id[5]["new_components_b_hold_min"]["peak_roll10"] < -0.4
    assert by_id[5]["new_components_mean_b_hold"]["peak_single"] > -1e-4
    # slip near limit
    assert by_id[6]["new_components_mean_b_hold"]["slip"] < -1.0
    assert by_id[6]["total_mean_new_b_hold"] < by_id[6]["total_mean_old_b_hold"]
    # hover/contact loss gate blocks load reward
    assert abs(by_id[7]["new_components_mean_b_hold"]["load"]) < 1e-9
    assert by_id[7]["contact_gate"]["b_hold_gate_true_count"] == 0
    assert abs(by_id[8]["new_components_mean_b_hold"]["load"]) < 1e-9
    assert by_id[8]["contact_gate"]["b_hold_gate_true_count"] == 0
    # unsafe return bonus denied vs old
    assert by_id[11]["new_terminal_checks_pass"] is False
    assert "both_feet_contact_force_final" in by_id[11]["new_terminal_checks_failed"]
    assert by_id[11]["old_return_max"] > by_id[11]["new_return_max"] + 4.0
    # good case
    assert by_id[12]["new_terminal_checks_pass"] is True
    assert by_id[12]["contact_gate"]["b_hold_gate_true_count"] == 75
    assert by_id[12]["new_components_mean_b_hold"]["load"] > 3.99


def test_candidate_and_slip_tables_and_charts_exist():
    j = _load()
    rows = {r["L_bw_pct"]: r for r in j["load_band_candidates_table"]}
    assert rows[14]["candidate_A_piecewise"] == 4.0 and rows[16]["candidate_A_piecewise"] == 4.0
    assert rows[12]["candidate_A_piecewise"] == 3.0 and rows[18]["candidate_A_piecewise"] == 3.0
    assert rows[10]["candidate_A_piecewise"] == 2.0 and rows[25]["candidate_A_piecewise"] == -0.5
    assert rows[12]["old_load_reward"] == 4.0  # old plateau
    assert abs(rows[25]["candidate_B_smooth_quadratic"] - (-12.2)) < 1e-4
    slips = {r["slip_mm"]: r for r in j["slip_barrier_table"]}
    assert abs(slips[4.9]["new_combined_L0_Rs"] - (-1.7014)) < 1e-3
    assert abs(slips[4.9]["old_combined_L0_Rs"] - (-0.4802)) < 1e-3
    assert slips[4.9]["new_combined_L0_Rs"] < slips[4.3]["new_combined_L0_Rs"] - 1.3
    for name in ("gate41_load_candidates.png", "gate41_slip_barrier.png"):
        p = HERE / "analysis/figures" / name
        assert p.exists() and p.stat().st_size > 10000
    assert j["evidence"]["no_new_simulation"] is True and j["evidence"]["no_training"] is True


def test_replay_baseline_and_model10_gate_and_old_new_deltas():
    j = _load()
    r = j["replay_old_vs_new"]
    for label in ("baseline_adj6", "model10_smoke"):
        assert len(r[label]["per_seed"]) == 3
        for seed in r[label]["per_seed"]:
            assert seed["gate"]["b_hold_steps"] == 75
            assert seed["gate"]["b_hold_gate_true_count"] == 75
            assert seed["gate"]["slot_stability_checked"] is False  # offline rows lack masks
        comb = r[label]["combined"]["b_hold"]
        assert abs(comb["support_com"]["old_mean_of_seed_means"] - comb["support_com"]["new_mean_of_seed_means"]) < 1e-5  # B_hold formula unchanged
        assert abs(comb["total"]["new_minus_old"]) < 2.0
    # baseline outside B_hold support+posture scale fixed: all-phase new total lower by ~2 (no constant +2 outside B_hold)
    base_comb = r["baseline_adj6"]["combined"]["all"]
    assert base_comb["support_com"]["new_minus_old"] < -1.5
    assert base_comb["posture"]["new_minus_old"] > 0.0
