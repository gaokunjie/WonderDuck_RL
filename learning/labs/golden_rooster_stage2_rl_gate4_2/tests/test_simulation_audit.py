#!/usr/bin/env python3
"""Gate 4.2 post-simulation audit tests (read existing artifacts; no sim)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
A = HERE / "analysis"


def _load(name):
    p = A / name
    assert p.exists(), p
    return json.loads(p.read_text())


def test_1env_residual0_matches_frozen_trace_and_baseline_checks():
    j = _load("gate42_baseline_equivalence.json")
    e = j["residual0_1env_vs_frozen_gate1"]
    assert e["control_all_zero"] is True
    assert e["physical_all_le_1e-5"] is True
    assert e["all_21_checks_pass"] is True
    assert e["frozen_baseline_21_matches"] is True
    assert e["T15_mean_abs_diff"] < 1e-3
    for k, v in e["control_max_abs_diff"].items():
        assert v["max_abs_diff"] == 0.0, k
    for k, v in e["physical_measure_max_abs_diff"].items():
        assert v["max_abs_diff"] <= 1e-5, (k, v)


def test_64env_residual0_summary_and_honest_reference_comparison():
    j = _load("gate42_baseline_equivalence.json")
    eq = j["residual0_64env_vs_gate3_reference"]
    d = Path(eq["gate42_run_dir"])
    s = json.loads((d / "summary.json").read_text())
    assert s["num_envs"] == 64 and s["steps_executed"] == 780
    assert s["all_envs_complete_780"] is True and s["completed_episodes"] == 64
    assert s["all_21_checks_pass_all_envs"] is True
    assert s["terminal_checklist_all_match_evaluator"] is True
    assert s["terminal_checks_evaluated_count"] == 64
    assert s["terminal_checklist_mismatches"] == []
    assert s["ppo_update_calls"] == 0 and s["optimizer_step_calls"] == 0
    assert s["actor_params_unchanged"] and s["critic_params_unchanged"] and s["optimizer_state_unchanged"]
    assert s["aborted"] is False
    res = s["resources"]
    assert res["safety_terminations_pre780"] == 0
    assert res["total_time_s"] < 300 and res["step_time_max_s"] < 5.0
    assert res["auto_reset_after_loop_state"]["episode_step_after_last_step"] == [0] * 64
    assert res["auto_reset_after_loop_state"]["last_residual_max_abs_after_last_step"] == 0.0
    # per-env checks CSV: 64 rows all pass
    rows = list(csv.DictReader(open(d / "per_env_21_checks.csv")))
    assert len(rows) == 64
    assert all(int(r["pass_21"]) == 1 for r in rows)
    assert all(int(r["complete_780"]) == 1 for r in rows)
    # honest trajectory comparison: 1env exact; 64env has ambient nondeterminism documented
    assert eq["strict_equality_claim"] is False
    assert eq["comparison_gate42_vs_gate3_ref"]["residual_clipped_action"]["max_abs_diff"] == 0.0
    assert eq["comparison_gate42_vs_gate3_ref"]["raw_action"]["step0_max_abs_diff"] == 0.0
    assert eq["self_nondeterminism_5step_windows"]["gate3_ref_780_vs_ref_5_first5_qpos"] > 0.0
    # contact stats in real run
    cs = s["contact_slot_audit"]["contact_stats"]
    assert cs["steps_total"] == 49920
    assert cs["slot_invalid_steps"] == 0 and cs["all_slot_valid"] is True
    assert cs["mask_pattern_counts"] == {"L1_R1": 49920}
    assert cs["normal_contact_mask_stable"] is True
    assert cs["left_contact_start"] == 64 and cs["right_contact_start"] == 64
    assert cs["left_contact_end"] == cs["right_contact_end"] == 0
    assert cs["left_contact_switch"] == cs["right_contact_switch"] == 0
    assert cs["left_reimpact"] == cs["right_reimpact"] == 0
    assert cs["b_hold_steps"] == 4800 and cs["contact_gate_true_b_hold_steps"] == 4800
    # telemetry CSV: 33 chunks, available fields real, unavailable literal strings
    t = list(csv.DictReader(open(d / "telemetry/metrics_telemetry_iteration.csv")))
    assert len(t) == 33
    for row in t:
        for k in ("approx_kl_mean", "actor_grad_norm_preclip", "value_loss_mean", "explained_variance", "surrogate_loss_mean"):
            assert row[k] == "unavailable"
        assert float(row["policy_std_mean"]) > 0
        assert float(row["entropy_mean"]) > 0
        assert float(row["actor_obs_normalizer_count"]) == 0.0
        assert float(row["safety_termination_rate_per_env_step"]) == 0.0
    assert t[-1]["dominant_termination_reason"] == "time_out_780"
    assert float(t[-1]["timeout_count"]) == 64.0
    av = json.loads((d / "telemetry/telemetry_availability.json").read_text())
    assert av["ppo_update_calls"] == 0 and av["optimizer_step_calls"] == 0
    assert av["actor_params_unchanged"] and av["critic_params_unchanged"] and av["optimizer_state_unchanged"]


def test_nonzero_residual_real_sim_response():
    j = _load("gate42_baseline_equivalence.json")
    nz = j["nonzero_1env_response_vs_residual0"]
    assert nz["real_simulation_not_synthetic"] is True
    assert nz["residual_clipped_max_abs"] > 0.0
    assert nz["residual_nonzero_every_step"] is True
    assert nz["residual_delta_q_max_abs_rad"] > 0.0
    assert all(nz["input_response_checks"].values())
    assert nz["component_count_changed"] >= 3
    assert nz["pass_21_all"] is True
    assert nz["terminal_checks_match_evaluator"] is True
    assert nz["slot_invalid_steps"] == 0
    assert nz["physical_and_control_diffs_vs_residual0"]["qpos"]["max_abs_diff"] > 1e-5
    assert abs(nz["reward_component_response_vs_residual0"]["load"]["delta"]) > 1e-6


def test_terminal_contact_reward_audits():
    ta = _load("gate42_terminal_checklist_audit.json")
    assert len(ta["checklist_keys"]) == 20
    assert all(x["all_20_true"] and not x["mismatches"] for x in ta["baseline_frozen_rows_comparison"])
    assert all(x["all_20_true"] and not x["mismatches"] for x in ta["model10_rows_comparison"])
    assert ta["real_64env_comparison"]["all_match"] is True
    assert ta["real_64env_comparison"]["evaluated_envs"] == 64
    assert ta["real_64env_comparison"]["online_terminal_pass"] == 64
    assert len(ta["official21_not_in_checklist"]) == 4
    ca = _load("gate42_contact_slot_audit.json")
    assert ca["real_64env_slot_stats"]["all_slot_valid"] is True
    assert ca["gate_never_disabled"] is True
    ra = _load("gate42_reward_replay_audit.json")
    assert ra["offline_replay_all_gate41_match"] is True
    assert all(ra["offline_input_response_checks"].values())
    assert all(ra["offline_phase_gating_checks"].values())
    assert ra["real_64env_reward_all_finite"] is True
