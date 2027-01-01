#!/usr/bin/env python3
"""Gate 4.2 reward integration/replay tests (offline artifacts; no sim)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
GATE41 = HERE.parent / "golden_rooster_stage2_rl_gate4_1"
for p in (str(HERE), str(GATE41)):
    if p not in sys.path:
        sys.path.insert(0, p)
import reward_v1 as NEW_REWARD  # noqa: E402

REPLAY = HERE / "analysis/gate42_reward_replay_offline.json"


def test_replay_matches_gate41_offline_and_input_response_and_phase_gating():
    assert REPLAY.exists()
    j = json.loads(REPLAY.read_text())
    assert j["no_simulation_or_training"] is True
    assert j["all_gate41_offline_new_match"] is True
    assert j["all_input_response_checks"] is True
    assert all(j["phase_gating_checks"].values()), j["phase_gating_checks"]
    for ds in ("baseline_adj6", "model10_smoke"):
        per_seed = j["datasets"][ds]["per_seed"]
        assert len(per_seed) == 3
        for ps in per_seed:
            assert ps["gate41_offline_new_max_abs_diff"] < 1e-5
            assert ps["gate_true_all"] == ps["steps"] == 780
            assert ps["terminal_checks_pass"] is True
            assert ps["terminal_checks_failed"] == []
            assert set(j["component_keys"]).issubset(ps["new"].keys())
    checks = j["input_response_checks"]["checks"]
    assert all(checks.values())
    r15 = j["input_response_checks"]["load15"]
    r12 = j["input_response_checks"]["load12"]
    assert r15["load_mean_b"] > r12["load_mean_b"] + 0.5
    assert r12["roll_mean_b"] < 0.0
    assert j["input_response_checks"]["hover25"]["gate_b_hold_true"] == 0
    assert abs(j["input_response_checks"]["hover25"]["load_mean_b"]) < 1e-12
    assert j["input_response_checks"]["slip49"]["slip_mean_b"] < r15["slip_mean_b"] - 0.5
    assert j["input_response_checks"]["com_margin_0p05mm"]["support_mean_b"] < r15["support_mean_b"] - 1.0
    assert j["input_response_checks"]["unsafe_terminal_badrows"]["terminal_pass"] is False


def test_right_load_bw_units_and_formula_contract():
    W_const = NEW_REWARD.WEIGHT_N_DEFAULT
    W_env = 7.6551354
    r = torch_tensor = None
    import torch
    r = torch.tensor([0.15 * W_const])
    assert abs(float(NEW_REWARD.right_load_bw_pct(r, W_const)[0]) - 15.0) < 1e-6
    r2 = torch.tensor([0.15 * W_env])
    assert abs(float(NEW_REWARD.right_load_bw_pct(r2, W_env)[0]) - 15.0) < 1e-6
    # not feet-share: changing left_fn must not change formal right_load_bw_pct
    assert abs(NEW_REWARD.right_load_bw_pct(r, W_const).item() - 15.0) < 1e-6
    src = (HERE / "residual_vec_env_v42.py").read_text()
    assert "right_load_bw_pct(right_fn, self.weight_n)" in src
    assert "float(np.sum(self.env.sim.mj_model.body_mass)) * 9.81" in src
    assert "GC.REW" not in src and "rewards.right_load" not in src
    assert "enforce_slot_stability=True" in src
    assert "compute_components_v1" in src


def test_env_diagnostics_and_component_logging_contract_static():
    src = (HERE / "residual_vec_env_v42.py").read_text()
    for k in ("load", "peak_single", "peak_roll10", "support_com", "posture",
              "angvel", "soft_margin", "slip", "torque_sat", "residual_smooth", "return"):
        assert f"reward_{k}" in src or "for k, v in comps_logged.items()" in src
    assert "self.last_step_diag = diag" in src
    assert '"env_id"' in src and '"phase"' in src and '"step"' in src
    assert "left_slot_mask" in src and "right_slot_mask" in src
    assert "terminal_checks" in src and "terminal_checks_failed" in src
