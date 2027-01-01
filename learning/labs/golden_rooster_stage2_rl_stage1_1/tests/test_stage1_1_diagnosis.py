#!/usr/bin/env python3
"""Stage 1.1 offline diagnosis tests: read-only, NO PPO update, NO simulation."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
LABS = HERE.parent
STAGE1 = LABS / "golden_rooster_stage2_rl_stage1"
RUN = STAGE1 / "runs/stage1_64env_250it_seed2001_20261231_115110"
G42C = LABS / "golden_rooster_stage2_rl_gate4_2c"
G42C_MODEL5 = G42C / "runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_5.pt"
for p in (str(HERE), str(LABS / "golden_rooster_stage2_rl_gate3"), str(LABS / "golden_rooster_stage2_rl_gate4_1"),
          str(LABS / "golden_rooster_stage2_rl_gate4_2"), str(LABS / "golden_rooster_stage2_rl_gate4_2c")):
    if p not in sys.path:
        sys.path.insert(0, p)

DIAG = HERE / "analysis/stage1_1_diagnosis.json"


def load_diag():
    return json.loads(DIAG.read_text())


def read_csv(p):
    return list(csv.DictReader(open(p)))


def test_frozen_assets_and_stage1_artifacts_unchanged():
    import stage1_1_evidence as EVID
    res = EVID.verify_frozen()
    assert res["frozen_assets_all_ok"] is True
    assert res["manifest_file_entries_checked"] == 542
    assert all(not v["files_changed"] for v in res["manifests"].values())
    assert all(v["ok"] for v in res["frozen_baseline"].values())
    assert all(v["ok"] for v in res["smoke_artifacts"].values())
    for p, want in (
        (RUN / "STOP_REASON.json", "83fad74f339bba0d296be8768581767ce63dded8181dd5a3d00108af4d23ae60"),
        (RUN / "checkpoints/model_0.pt", "d6f0202295c3b4864a079ff072a37b5e62832cde333cf8ffa0b4ef7ef2b8b304"),
        (G42C_MODEL5, "1391583d69be7c3d4297184e76ccb72d5d7c9920b8e8fcab1187ac5cee7e6211"),
    ):
        assert EVID.sha(p) == want


def test_iteration12_13_actual_values_and_stop_reason():
    d = load_diag()
    assert abs(d["iteration12"]["value_loss_mean"] - 3.500264) < 1e-6
    assert d["iteration12"]["b_hold_env_steps"] == 0
    it13 = d["iteration13"]
    assert abs(it13["value_loss_mean"] - 1292.511932) < 1e-4
    assert abs(it13["value_loss_last_minibatch"] - 1282.435791) < 1e-4
    assert abs(it13["critic_grad_norm_preclip"] - 447.770403) < 1e-4
    assert abs(it13["critic_grad_norm_preclip_mean"] - 65.041421) < 1e-4
    assert abs(it13["actor_grad_norm_preclip"] - 2.242024) < 1e-4
    assert abs(it13["actor_grad_norm_preclip_mean"] - 1.934069) < 1e-4
    assert abs(it13["approx_kl_mean"] - 0.01201098) < 1e-7
    assert abs(it13["approx_kl_max"] - 0.0728477) < 1e-6
    assert abs(it13["learning_rate_start"] - 5.0625e-5) < 1e-12
    assert abs(it13["learning_rate_end"] - 2.562890625e-4) < 1e-12
    assert it13["b_hold_env_steps"] == 1408
    assert it13["actor_obs_normalizer_count"] == 19968
    assert it13["critic_obs_normalizer_count"] == 19968
    assert it13["actor_obs_normalizer_numeric_anomaly"] == 0.0
    assert it13["critic_obs_normalizer_numeric_anomaly"] == 0.0
    assert d["summary_status"] == "stopped_or_failed"
    assert d["stop_reason"]["hard_stop"] is True
    assert d["stop_reason"]["reasons"] == ["grad_norm_preclip_hard"]
    assert d["stop_reason"]["completed_iterations"] == 13
    assert d["stop_reason"]["ppo_update_calls"] == 13
    assert d["stop_reason"]["optimizer_step_calls"] == 260


def test_phase_distribution_csv_matches_diagnosis_and_unavailable_labeled():
    d = load_diag()
    rows = read_csv(HERE / "STAGE1_1_PHASE_DISTRIBUTION.csv")
    by = {r["phase"]: r for r in rows}
    assert set(by) == {"init", "A_transfer", "A_hold", "B_transfer", "B_hold", "B_return", "A_hold2", "A_return", "center"}
    assert int(float(by["B_transfer"]["sample_env_steps"])) == 128
    assert int(float(by["B_hold"]["sample_env_steps"])) == 1408
    assert abs(float(by["B_hold"]["rollout_fraction"]) - 1408 / 1536) < 1e-12
    assert d["iteration13_phase_env_steps"]["B_hold_fraction"] == 1408 / 1536
    assert d["phase_map_exact_without_reset"] is True
    # raw obs/return/value/advantage/per-minibatch data were not saved: must be explicitly unavailable
    for r in rows:
        for key in r:
            if ("return_target" in key or "value_prediction" in key or "advantage" in key
                    or key.startswith("obs_raw") or "per_phase" in key):
                val = r[key].upper()
                assert "UNAVAILABLE" in val, (r["phase"], key, r[key])


def test_return_value_csv_and_minibatch_csv_no_fabrication():
    rows = read_csv(HERE / "STAGE1_1_RETURN_VALUE_DISTRIBUTION.csv")
    assert rows
    for r in rows:
        for k, v in r.items():
            if any(s in k for s in ("return_target", "value_prediction", "advantage", "gae")):
                assert "UNAVAILABLE" in v.upper(), (k, v)
    mb = read_csv(HERE / "STAGE1_1_MINIBATCH_GRADIENTS.csv")
    agg = [r for r in mb if r["scope"] == "iteration_aggregate_actual"]
    per = [r for r in mb if r["scope"] == "minibatch_unavailable"]
    assert len(agg) == 13
    assert len(per) == 20
    assert all("UNAVAILABLE" in str(r).upper() for r in per)
    it13agg = [r for r in agg if str(r["iteration"]) == "13"][0]
    assert abs(float(it13agg["critic_grad_pre_max"]) - 447.770403) < 1e-4
    assert abs(float(it13agg["critic_grad_pre_mean"]) - 65.041421) < 1e-4
    assert abs(float(it13agg["value_loss_mean"]) - 1292.511932) < 1e-4
    assert abs(float(it13agg["value_loss_last_minibatch"]) - 1282.435791) < 1e-4


def test_reward_distribution_contact_gate_terminal_bonus_and_correlation():
    d = load_diag()
    r = d["reward_v1_audit"]
    assert r["illegal_or_extreme_reward_found"] is False
    assert r["all_reward_components_finite"] is True
    assert r["contact_gate_blocked_steps"] == 0
    assert r["terminal_bonus_triggered"] is False
    assert abs(r["load_support_correlation_B_hold_step_means"] - 0.997709854873473) < 1e-9
    b = r["boundary_discontinuity"]
    assert abs(b["total_jump"] - 5.163432776927948) < 1e-6
    assert abs(b["step290_total"] - (-0.27037113904953003)) < 1e-6
    assert abs(b["step291_total"] - 4.893061637878418) < 1e-6
    rows = read_csv(HERE / "STAGE1_1_REWARD_DISTRIBUTION.csv")
    assert rows
    assert any(r["phase_or_scope"] == "B_hold" for r in rows)
    assert abs(d["iteration13_reward_summary"]["b_hold_load_support_step_mean_pearson_r"] - 0.997709854873473) < 1e-9
    assert d["iteration13_reward_summary"]["contact_gate_true_all_iter13_steps"] is True
    assert d["iteration13_reward_summary"]["slot_valid_all_iter13_steps"] is True
    assert d["iteration13_reward_summary"]["slot_invalid_all_iter13_steps"] is True
    assert d["iteration13_reward_summary"]["terminal_bonus_possible"] is False


def test_adaptive_lr_table_matches_stock_rule_and_iter13():
    d = load_diag()
    table = d["adaptive_lr_table"]
    assert len(table) == 13
    assert [int(r["iteration"]) for r in table] == list(range(1, 14))
    it13 = table[-1]
    assert abs(it13["learning_rate_start"] - 5.0625e-5) < 1e-12
    assert abs(it13["learning_rate_end"] - 2.562890625e-4) < 1e-12
    assert abs(it13["ratio_end_over_start"] - 5.0625) < 1e-9
    assert abs(it13["net_1.5_power"] - 4.0) < 1e-9
    assert it13["per_minibatch_lr_sequence_logged"] is False
    assert it13["per_minibatch_trigger_count"] == "UNAVAILABLE_NOT_LOGGED"
    # monotonic bounds from stock adaptive schedule throughout iter1-13
    for row in table:
        assert 1e-5 - 1e-15 <= row["learning_rate_end"] <= 1e-2 + 1e-15
        assert row["learning_rate_start"] >= 1e-5 - 1e-15
    assert abs(table[0]["learning_rate_end"] - 1e-5) < 1e-12
    assert abs(table[5]["learning_rate_end"] - 1e-5) < 1e-12
    assert abs(table[9]["learning_rate_end"] - 1e-5) < 1e-12


def test_gae_config_and_stock_compute_returns_synthetic():
    d = load_diag()
    g = d["gae_audit"]
    assert g["config_gamma"] == 0.995 and g["config_lam"] == 0.95
    assert g["timeout_count_iterations1_13"] == 0
    assert g["safety_termination_count_iterations1_13"] == 0
    assert g["completed_episodes_iterations1_13"] == 0
    assert g["episode_step_at_iter13_end"] == 312
    assert g["auto_reset_triggered_before_hard_stop"] is False
    assert g["actual_returns_values_advantages_logged"] is False
    # Re-run stock PPO.compute_returns on synthetic storage (no optimizer update/backward)
    from rsl_rl.algorithms import PPO

    class DummyStorage:
        pass

    T = 4
    gamma, lam = 0.995, 0.95
    rewards = torch.tensor([[[1.0]], [[2.0]], [[3.0]], [[4.0]]])
    values = torch.tensor([[[0.5]], [[0.7]], [[0.2]], [[0.4]]])
    dones = torch.tensor([[[0]], [[0]], [[1]], [[0]]], dtype=torch.long)
    last_value = torch.tensor([[1.5]])
    st = DummyStorage()
    st.num_transitions_per_env = T
    st.rewards = rewards.clone(); st.values = values.clone(); st.dones = dones.clone()
    st.returns = torch.zeros_like(values); st.advantages = torch.zeros_like(values)

    class DummyCritic:
        def __call__(self, obs):
            return last_value

    dummy = type("Dummy", (), {})()
    dummy.storage = st; dummy.critic = DummyCritic(); dummy.gamma = gamma; dummy.lam = lam
    dummy.normalize_advantage_per_mini_batch = True
    PPO.compute_returns(dummy, None)
    ret = torch.zeros_like(values)
    running = 0.0
    next_v = last_value
    for t in reversed(range(T)):
        nonterm = 1.0 - float(dones[t, 0, 0].item())
        delta = float(rewards[t, 0, 0]) + nonterm * gamma * float(next_v[0, 0]) - float(values[t, 0, 0])
        running = delta + nonterm * gamma * lam * running
        ret[t, 0, 0] = running + float(values[t, 0, 0])
        next_v = values[t]
    adv = ret - values
    assert float((st.returns - ret).abs().max()) < 1e-6
    assert float((st.advantages - adv).abs().max()) < 1e-6
    assert g["synthetic_code_check"]["matches_hand_gae"] is True
    assert g["synthetic_code_check"]["optimizer_updates_executed"] == 0


def test_checkpoint_audit_readonly_no_adaptive_scalar_restore_on_model5():
    d = load_diag()
    ca = d["checkpoint_audit"]
    for name, p in (("stage1_model_0", RUN / "checkpoints/model_0.pt"), ("gate42c_model_5", G42C_MODEL5)):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        assert ca[name]["sha256"] == __import__("hashlib").sha256(p.read_bytes()).hexdigest()
        assert ck["iter"] == ca[name]["iter"]
        for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict", "rng_state", "probe_obs", "probe_actor_output"):
            assert key in ck
        assert ca[name]["has_explicit_learning_rate_field"] is False
        assert ca[name]["has_scheduler_state"] is False
        assert ca[name]["has_adaptive_lr_state_field"] is False
        assert ca[name]["optimizer_update_calls_during_probe"] == 0
        assert ca[name]["restore_probe_actor_output_max_abs_diff"] <= 1e-7
    assert ca["stage1_model_0"]["iter"] == 0
    assert ca["stage1_model_0"]["update_counts"] == {"ppo_update_calls": 0, "optimizer_step_calls": 0}
    assert ca["stage1_model_0"]["actor_normalizer_count"] == 0
    assert ca["stage1_model_0"]["adaptive_lr_scalar_matches_optimizer_after_load"] is True
    assert ca["gate42c_model_5"]["iter"] == 5
    assert ca["gate42c_model_5"]["actor_normalizer_count"] == 7680
    assert abs(ca["gate42c_model_5"]["stock_ppo_load_optimizer_param_group_lr"][0] - 1.70859375e-4) < 1e-12
    assert abs(ca["gate42c_model_5"]["stock_ppo_load_alg_learning_rate_scalar"] - 3e-4) < 1e-12
    assert ca["gate42c_model_5"]["adaptive_lr_scalar_matches_optimizer_after_load"] is False
    # Direct read-only restore probe of model5 into fresh stock PPO: no update/backward.
    import gate3_common as GC
    from rsl_rl.algorithms import PPO
    from rsl_rl.storage import RolloutStorage
    ck = torch.load(G42C_MODEL5, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    actor, critic = GC.build_actor_critic(GC.make_obs_sample(1, "cpu"), cfg, "cpu")
    actor.load_state_dict(ck["actor_state_dict"], strict=True)
    critic.load_state_dict(ck["critic_state_dict"], strict=True)
    actor.eval(); critic.eval()
    storage = RolloutStorage("rl", 1, int(cfg["num_steps_per_env"]), GC.make_obs_sample(1, "cpu"), [14], "cpu")
    ac = cfg["algorithm"]
    alg = PPO(actor, critic, storage, num_learning_epochs=int(ac["num_learning_epochs"]),
              num_mini_batches=int(ac["num_mini_batches"]), clip_param=float(ac["clip_param"]),
              gamma=float(ac["gamma"]), lam=float(ac["lam"]), value_loss_coef=float(ac["value_loss_coef"]),
              entropy_coef=float(ac["entropy_coef"]), learning_rate=float(ac["learning_rate"]),
              max_grad_norm=float(ac["max_grad_norm"]), optimizer=str(ac["optimizer"]),
              use_clipped_value_loss=bool(ac["use_clipped_value_loss"]), schedule=str(ac["schedule"]),
              desired_kl=float(ac["desired_kl"]), normalize_advantage_per_mini_batch=bool(ac.get("normalize_advantage_per_mini_batch", False)),
              device="cpu", rnd_cfg=None, symmetry_cfg=None, multi_gpu_cfg=None)
    alg.load(ck, {"actor": True, "critic": True, "optimizer": True, "iteration": False, "rnd": False}, strict=True)
    assert abs(float(alg.optimizer.param_groups[0]["lr"]) - 1.70859375e-4) < 1e-12
    assert abs(float(alg.learning_rate) - 3e-4) < 1e-12
    assert abs(float(alg.learning_rate) - float(alg.optimizer.param_groups[0]["lr"])) > 1e-4


def test_diagnosis_scripts_contain_no_training_simulation_or_optimizer_step():
    diag_src = (HERE / "diagnose_stage1_1.py").read_text()
    ev_src = (HERE / "stage1_1_evidence.py").read_text()
    # Strip string literals/comments minimally by checking active code patterns
    for src in (diag_src, ev_src):
        assert "optimizer.step(" not in src
        assert "alg.update(" not in src
        assert "trainer.update(" not in src
        assert "residual_vec_env" not in src
        assert "import stage1_train" not in src and "from stage1_train" not in src
        assert "import gate42c_train" not in src and "from gate42c_train" not in src
    assert "torch.no_grad()" in diag_src
    assert "torch.load(" in diag_src


def test_final_report_contains_required_eight_answers_and_category_labels():
    txt = (HERE / "STAGE1_1_CRITIC_DIAGNOSIS.md").read_text()
    for s in ("A. 已由数据证明", "B. 有证据支持", "C. 当前数据无法判断", "D. 建议"):
        assert s in txt
    for s in ("Iteration 13 为什么触发 hard-stop", "真实 Critic 学习不稳定", "Reward v1 尺度问题",
              "GAE/timeout/bootstrap", "Adaptive LR 实现问题", "model_0.pt", "下一次训练最小需要改变什么",
              "哪些设置必须保持不变"):
        assert s in txt
    assert "UNAVAILABLE" in txt
    assert "1292.511932" in txt and "447.770403" in txt
