#!/usr/bin/env python3
"""Gate 4.2 telemetry integration tests (no real sim, no PPO update)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import residual_trainer_v42 as RT  # noqa: E402


class _FakeEnv:
    def __init__(self, n=2, device="cpu"):
        self.num_envs = n
        self.num_actions = 14
        self.device = device

    def get_observations(self):
        return TensorDict(
            {"actor": torch.zeros(self.num_envs, 59), "critic": torch.zeros(self.num_envs, 78)},
            batch_size=[self.num_envs],
            device=self.device,
        )


def _step_rows(n=3, safety=1, timeout=0):
    rows = []
    for i in range(n):
        rows.append({
            "safety_termination_count": float(safety if i == 1 else 0),
            "timeout_count": float(timeout if i == n - 1 else 0),
            "completed_episodes": float(1 if i == n - 1 else 0),
            "term_tilt_gt_35deg_count": float(1 if (safety and i == 1) else 0),
            "term_time_out_780_count": float(timeout if i == n - 1 else 0),
        })
    return rows


def test_no_update_trainer_available_and_unavailable_fields(tmp_path):
    env = _FakeEnv(2)
    rng_before_init = torch.get_rng_state().clone()
    trainer = RT.ResidualTelemetryTrainerV42(env, log_dir=tmp_path / "tel", enable_tensorboard=False)
    assert torch.equal(torch.get_rng_state(), rng_before_init)  # init must not perturb global RNG
    rng_before_record = torch.get_rng_state().clone()
    assert trainer.ppo_update_calls == 0 and trainer.optimizer_step_calls == 0
    a_before = RT.state_dict_sha(trainer.actor)
    c_before = RT.state_dict_sha(trainer.critic)
    o_before = RT.optimizer_state_sha(trainer.alg.optimizer)
    row = trainer.record_no_update_chunk(1, step_log_rows=_step_rows(3, safety=1, timeout=1))
    assert torch.equal(torch.get_rng_state(), rng_before_record)  # forward-only telemetry no sampling/RNG
    # available fields
    assert 0.29 <= row["policy_std_mean"] <= 0.31
    assert row["policy_std_min"] <= row["policy_std_mean"] <= row["policy_std_max"]
    assert row["entropy_mean"] > 0
    assert row["learning_rate"] == trainer.config["algorithm"]["learning_rate"]
    assert row["actor_obs_normalizer_count"] == 0
    assert row["critic_obs_normalizer_count"] == 0
    assert "actor_norm_mean__base_ang_vel_x" in row
    assert "critic_norm_std__base_lin_vel_x" in row
    assert row["safety_termination_count"] == 1.0
    assert abs(row["safety_termination_rate_per_env_step"] - 1.0 / (2 * 3)) < 1e-12
    assert abs(row["safety_termination_rate_per_done_episode"] - 0.5) < 1e-12
    assert row["dominant_termination_reason"] in ("tilt_gt_35deg", "time_out_780")
    assert row["term_reason_count_time_out_780"] == 1.0
    # unavailable fields explicitly marked, NOT filled with numbers
    for k in RT.UNAVAILABLE_FIELDS:
        assert k in row, k
        assert row[k] == "unavailable", (k, row[k])
    assert row["ppo_update_calls"] == 0 and row["optimizer_step_calls"] == 0
    assert row["actor_params_unchanged"] == 1 and row["critic_params_unchanged"] == 1
    assert row["normalizer_state_updated"] == 0
    assert row["availability_reason"] == RT.AVAILABILITY_REASON
    # actor/critic/optimizer unchanged
    assert RT.state_dict_sha(trainer.actor) == a_before
    assert RT.state_dict_sha(trainer.critic) == c_before
    assert RT.optimizer_state_sha(trainer.alg.optimizer) == o_before
    # CSV and long normalizer CSV
    main_csv = trainer.log_dir / "metrics_telemetry_iteration.csv"
    long_csv = trainer.log_dir / "normalizer_dims.csv"
    assert main_csv.exists() and long_csv.exists()
    rows = list(csv.DictReader(open(main_csv)))
    assert len(rows) == 1
    for k in RT.UNAVAILABLE_FIELDS:
        assert rows[0][k] == "unavailable"
    assert rows[0]["approx_kl_mean"] == "unavailable"
    long_rows = list(csv.DictReader(open(long_csv)))
    assert len(long_rows) == 59 + 78
    assert all(r["phase_unvisited"] == "1" for r in long_rows if r["is_phase"] == "1")
    # final availability JSON and no param update assertion
    avail = trainer.finalize()
    assert avail["ppo_update_calls"] == 0 and avail["optimizer_step_calls"] == 0
    assert avail["actor_params_unchanged"] and avail["critic_params_unchanged"] and avail["optimizer_state_unchanged"]
    assert (trainer.log_dir / "telemetry_availability.json").exists()
    assert (trainer.log_dir / "telemetry_chunks_availability.json").exists()
    saved = json.loads((trainer.log_dir / "telemetry_availability.json").read_text())
    assert set(saved["unavailable_fields"].keys()) == set(RT.UNAVAILABLE_FIELDS)


def test_optimizer_step_guard_and_multiple_chunks(tmp_path):
    env = _FakeEnv(2)
    trainer = RT.ResidualTelemetryTrainerV42(env, log_dir=tmp_path / "tel2", enable_tensorboard=False)
    r1 = trainer.record_no_update_chunk(1, step_log_rows=_step_rows(4, safety=0, timeout=0))
    r2 = trainer.record_no_update_chunk(2, step_log_rows=_step_rows(4, safety=0, timeout=0))
    assert r1["iteration"] == 1 and r2["iteration"] == 2
    assert trainer.iterations_recorded == 2
    assert trainer.ppo_update_calls == 0
    # guard increments and raises if accidentally called
    try:
        trainer.alg.optimizer.step()
        raised = False
    except RuntimeError:
        raised = True
    assert raised and trainer.optimizer_step_calls == 1
    # restore/clear counter not needed; test assert_no_param_update catches via counter
    try:
        trainer.assert_no_param_update()
        caught = False
    except RuntimeError:
        caught = True
    assert caught
    # state itself still unchanged even after forbidden call (which raised before stepping)
    assert RT.state_dict_sha(trainer.actor) == trainer.initial_actor_sha
    assert RT.state_dict_sha(trainer.critic) == trainer.initial_critic_sha
    # note: optimizer_state_sha unchanged; guard raises before original step
    assert RT.optimizer_state_sha(trainer.alg.optimizer) == trainer.initial_optimizer_sha


def test_trainer_records_termination_rate_zero_and_no_fabrication(tmp_path):
    env = _FakeEnv(1)
    trainer = RT.ResidualTelemetryTrainerV42(env, log_dir=tmp_path / "tel3", enable_tensorboard=False)
    row = trainer.record_no_update_chunk(1, step_log_rows=_step_rows(2, safety=0, timeout=0))
    assert row["safety_termination_count"] == 0.0
    assert row["safety_termination_rate_per_env_step"] == 0.0
    assert row["safety_termination_rate_per_done_episode"] == 0.0
    assert row["dominant_termination_reason"] == "none"
    for k in ("approx_kl_mean", "actor_grad_norm_preclip", "value_loss_mean", "explained_variance", "surrogate_loss_mean"):
        assert row[k] == "unavailable"
    # no fake zero appears in numeric fields from telemetry defaults
    assert row["policy_std_mean"] > 0 and row["entropy_mean"] > 0
