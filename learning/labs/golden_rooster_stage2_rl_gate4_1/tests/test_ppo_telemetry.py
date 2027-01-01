#!/usr/bin/env python3
"""Gate 4.1 telemetry unit tests (synthetic PPO updates, no env/training)."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ppo_telemetry as PT  # noqa: E402
from rsl_rl.algorithms import PPO  # noqa: E402
from rsl_rl.models import MLPModel  # noqa: E402
from rsl_rl.storage import RolloutStorage  # noqa: E402

torch.set_num_threads(1)
N_ENVS = 4
N_STEPS = 6
OBS_A = 59
OBS_C = 78
ACT = 2


def _build_alg(cls, schedule="fixed", desired_kl=None, seed=42):
    obs0 = TensorDict(
        {"actor": torch.zeros(N_ENVS, OBS_A), "critic": torch.zeros(N_ENVS, OBS_C)},
        batch_size=[N_ENVS],
    )
    torch.manual_seed(seed)
    actor = MLPModel(
        obs0, {"actor": ["actor"]}, "actor", output_dim=ACT, hidden_dims=(8,),
        activation="elu", obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3, "std_type": "scalar"},
    )
    critic = MLPModel(
        obs0, {"critic": ["critic"]}, "critic", output_dim=1, hidden_dims=(8,),
        activation="elu", obs_normalization=True,
    )
    storage = RolloutStorage("rl", N_ENVS, N_STEPS, obs0, [ACT], device="cpu")
    alg = cls(
        actor, critic, storage,
        num_learning_epochs=2, num_mini_batches=2, clip_param=0.2, gamma=0.99, lam=0.95,
        value_loss_coef=1.0, entropy_coef=0.01, learning_rate=1e-4, max_grad_norm=1.0,
        optimizer="adam", use_clipped_value_loss=True, schedule=schedule,
        desired_kl=desired_kl, device="cpu",
    )
    torch.manual_seed(123)
    obs = TensorDict(
        {"actor": torch.randn(N_ENVS, OBS_A) * 0.5, "critic": torch.randn(N_ENVS, OBS_C) * 0.5},
        batch_size=[N_ENVS],
    )
    for _ in range(N_STEPS):
        actions = alg.act(obs)
        nxt = TensorDict(
            {"actor": torch.randn(N_ENVS, OBS_A) * 0.5, "critic": torch.randn(N_ENVS, OBS_C) * 0.5},
            batch_size=[N_ENVS],
        )
        rewards = -(actions.pow(2).mean(dim=1, keepdim=True)) + 0.1
        dones = torch.zeros(N_ENVS)
        alg.process_env_step(nxt, rewards, dones, {})
        obs = nxt
    alg.compute_returns(obs)
    return alg


def _max_state_diff(a, b):
    return max(float((a[k] - b[k]).abs().max().item()) for k in a)


@pytest.mark.parametrize("schedule,desired_kl", [("fixed", None), ("adaptive", 0.01)])
def test_telemetry_ppo_math_identical_to_stock_ppo(schedule, desired_kl):
    base = _build_alg(PPO, schedule=schedule, desired_kl=desired_kl)
    tele = _build_alg(PT.TelemetryPPO, schedule=schedule, desired_kl=desired_kl)
    torch.manual_seed(999)
    loss_base = base.update()
    torch.manual_seed(999)
    loss_tele = tele.update()
    assert set(loss_base.keys()) == set(loss_tele.keys())
    for k in loss_base:
        assert loss_tele[k] == pytest.approx(loss_base[k], abs=1e-12)
    assert _max_state_diff(base.actor.state_dict(), tele.actor.state_dict()) == 0.0
    assert _max_state_diff(base.critic.state_dict(), tele.critic.state_dict()) == 0.0
    assert base.learning_rate == tele.learning_rate
    for p1, p2 in zip(base.optimizer.state_dict()["state"].values(), tele.optimizer.state_dict()["state"].values()):
        for k in p1:
            if torch.is_tensor(p1[k]):
                assert torch.equal(p1[k], p2[k])
            else:
                assert p1[k] == p2[k]
    tel = tele.last_telemetry
    required = [
        "approx_kl_mean", "approx_kl_max", "actor_grad_norm_preclip", "critic_grad_norm_preclip",
        "actor_grad_norm_postclip", "critic_grad_norm_postclip", "policy_std_mean",
        "entropy_mean", "value_loss_mean", "surrogate_loss_mean", "policy_loss_mean",
        "learning_rate", "explained_variance", "actor_obs_normalizer_count",
        "actor_obs_normalizer_mean_l2", "actor_obs_normalizer_min_std",
        "critic_obs_normalizer_count", "critic_obs_normalizer_min_std",
    ]
    for k in required:
        assert k in tel, k
        assert tel[k] is not None and math.isfinite(float(tel[k])), k
    assert tel["approx_kl_mean"] >= 0.0
    assert tel["approx_kl_max"] >= tel["approx_kl_mean"]
    assert tel["actor_grad_norm_postclip"] <= 1.0 + 1e-5  # clip max_grad_norm=1.0
    assert tel["critic_grad_norm_postclip"] <= 1.0 + 1e-5
    assert tel["policy_std_mean"] == pytest.approx(0.3, abs=0.05)
    assert tel["policy_entropy_mean"] == tel["entropy_mean"]
    assert tel["policy_loss_mean"] == tel["surrogate_loss_mean"]
    assert tel["actor_obs_normalizer_count"] == N_ENVS * N_STEPS
    assert tel["critic_obs_normalizer_count"] == N_ENVS * N_STEPS
    assert len(tel["normalizers"]["actor"]["dims"]) == 59
    assert len(tel["normalizers"]["critic"]["dims"]) == 78


def test_obs_dimension_names_and_normalizer_phase_classification():
    a_names = PT.actor_obs_names()
    c_names = PT.critic_obs_names()
    assert len(a_names) == 59 and len(c_names) == 78
    assert a_names[48:57] == [f"phase_{p}" for p in PT.PHASE_NAMES]
    assert a_names[57:59] == ["sA", "sB"]
    assert c_names[:59] == a_names

    # Build actor model with 59D obs normalized on phase-init-only data.
    obs0 = TensorDict({"actor": torch.zeros(2, 59), "critic": torch.zeros(2, 78)}, batch_size=[2])
    model = MLPModel(
        obs0, {"actor": ["actor"]}, "actor", output_dim=2, hidden_dims=(8,),
        activation="elu", obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3, "std_type": "scalar"},
    )
    torch.manual_seed(7)
    n = 16
    a = torch.randn(n, 59)
    # set phase one-hot all init; set known constant nonphase dim 0 for zero-std check
    a[:, 48:57] = 0.0
    a[:, 48] = 1.0
    a[:, 0] = 0.5
    for _ in range(n):
        model.update_normalization(TensorDict({"actor": a[:1], "critic": torch.zeros(1, 78)}, batch_size=[1]))
    stats = PT.normalizer_stats_for_model(model, a_names, visited_phases={"init"})
    assert stats["present"] and stats["count"] == n
    assert stats["numeric_anomaly"] is False
    assert stats["unvisited_phase_dim_count"] == 8  # 8 unvisited phases; init visited
    assert "phase_B_hold" in stats["unvisited_phase_dims"]
    assert "phase_init" not in stats["zero_std_nonphase_dims"]
    # nonphase constant dimension flagged as zero_std_nonphase but not numeric anomaly
    assert "base_ang_vel_x" in stats["zero_std_nonphase_dims"]
    assert stats["min_std_nonphase"] is not None
    # Explicitly check std=0 for unvisited phase dims is not in numeric anomalies
    assert all("phase_" not in x for x in stats["numeric_anomalies"])
    d_bhold = [d for d in stats["dims"] if d["name"] == "phase_B_hold"][0]
    assert d_bhold["std"] == 0.0 and d_bhold["phase_unvisited"] is True and d_bhold["finite"] is True
    # If visited_phases is None, infer unvisited from mean=0,std=0
    stats_infer = PT.normalizer_stats_for_model(model, a_names)
    assert stats_infer["numeric_anomaly"] is False
    assert stats_infer["unvisited_phase_dim_count"] == 8

    # Corrupt normalizer mean to NaN -> numeric anomaly true
    model.obs_normalizer._mean[0, 0] = float("nan")
    stats_bad = PT.normalizer_stats_for_model(model, a_names, visited_phases={"init"})
    assert stats_bad["numeric_anomaly"] is True
    assert "base_ang_vel_x" in stats_bad["numeric_anomalies"]


def test_termination_telemetry_definitions():
    t = PT.TerminationTelemetry()
    out = t.observe(
        iteration=3, num_envs=64, num_steps_per_env=24,
        safety_termination_count=2, timeout_count=1,
        termination_reason_counts={"tilt_gt_35deg": 1, "slip_gt_5mm": 1},
        completed_episodes=1,
    )
    env_steps = 64 * 24
    assert out["env_steps_in_rollout"] == env_steps
    assert out["safety_termination_rate_per_env_step"] == pytest.approx(2 / env_steps)
    assert out["safety_termination_rate_per_done_episode"] == pytest.approx(2 / 3)
    assert out["timeout_rate_per_done_episode"] == pytest.approx(1 / 3)
    assert out["dominant_termination_reason"] == "tilt_gt_35deg" or out["dominant_termination_reason"] == "slip_gt_5mm"
    assert out["term_reason_count_time_out_780"] == 1.0
    assert out["term_fraction_time_out_780"] == pytest.approx(1 / 3)
    assert out["term_rate_tilt_gt_35deg"] == pytest.approx(1 / env_steps)
    # zero done -> 0 not division error
    out0 = t.observe(iteration=4, num_envs=64, num_steps_per_env=24, safety_termination_count=0, timeout_count=0)
    assert out0["safety_termination_rate_per_done_episode"] == 0.0
    # aggregate Gate3 step logs
    rows = [
        {"safety_termination_count": 1.0, "timeout_count": 0.0, "completed_episodes": 0.0, "term_slip_gt_5mm_count": 1.0},
        {"safety_termination_count": 0.0, "timeout_count": 2.0, "completed_episodes": 2.0, "term_time_out_780_count": 2.0},
    ]
    agg = PT.TerminationTelemetry.aggregate_step_logs(rows)
    assert agg["safety_termination_count"] == 1.0 and agg["timeout_count"] == 2.0
    assert agg["termination_reason_counts"] == {"slip_gt_5mm": 1.0}


class _FakeWriter:
    def __init__(self):
        self.scalars = []
        self.flushed = 0

    def add_scalar(self, tag, value, step):
        self.scalars.append((tag, value, step))

    def flush(self):
        self.flushed += 1

    def close(self):
        self.closed = True


def test_recorder_csv_tensorboard_and_per_dim_normalizer(tmp_path):
    ppo = _build_alg(PT.TelemetryPPO, schedule="fixed", desired_kl=None)
    torch.manual_seed(999)
    loss = ppo.update()
    assert "value" in loss
    term = PT.TerminationTelemetry().observe(
        iteration=1, num_envs=64, num_steps_per_env=24,
        safety_termination_count=1, timeout_count=2,
        termination_reason_counts={"tilt_gt_35deg": 1},
    )
    writer = _FakeWriter()
    rec = PT.TelemetryRecorder(tmp_path / "logs", tb_writer=writer, value_loss_ema_alpha=0.5)
    row1 = rec.record(1, ppo.last_telemetry, termination=term, extra={"reward_total_mean": 1.2})
    row2 = rec.record(2, ppo.last_telemetry, termination=term)
    assert row1["iteration"] == 1 and row2["iteration"] == 2
    # value loss EMA computed
    vl = ppo.last_telemetry["value_loss_mean"]
    assert row1["value_loss_ema"] == pytest.approx(vl)
    assert row2["value_loss_ema"] == pytest.approx(vl)  # same loss -> steady
    # termination fields present
    assert row1["safety_termination_rate_per_env_step"] == pytest.approx(1 / (64 * 24))
    assert row1["dominant_termination_reason"] == "time_out_780"  # timeout_count=2 > tilt=1
    # per-dim normalizer columns present
    assert "actor_norm_mean__base_ang_vel_x" in row1
    assert "actor_norm_std__phase_B_hold" in row1
    assert "critic_norm_std__base_lin_vel_x" in row1
    assert row1["actor_obs_normalizer_count"] == N_ENVS * N_STEPS
    # CSV main file
    rows = list(csv.DictReader(open(rec.csv_path)))
    assert len(rows) == 2
    for k in ("approx_kl_mean", "value_loss_ema", "actor_grad_norm_preclip",
              "critic_grad_norm_postclip", "policy_std_mean", "explained_variance",
              "actor_obs_normalizer_count", "safety_termination_rate_per_env_step"):
        assert k in rows[0]
    # long normalizer CSV: 59+78 rows per iteration
    long_rows = list(csv.DictReader(open(rec.normalizer_long_path)))
    assert len(long_rows) == 2 * (59 + 78)
    assert any(r["obs_name"] == "phase_B_hold" and r["is_phase"] == "1" for r in long_rows)
    # TensorBoard fake writer got scalar calls and flush
    tags = {s[0] for s in writer.scalars}
    assert "Telemetry/approx_kl_mean" in tags
    assert "Telemetry/actor_obs_normalizer_count" in tags
    assert writer.flushed >= 2
    rec.close()
    assert getattr(writer, "closed", False)


def test_recorder_actual_tensorboard_writer(tmp_path):
    from torch.utils.tensorboard import SummaryWriter
    ppo = _build_alg(PT.TelemetryPPO, schedule="fixed", desired_kl=None)
    torch.manual_seed(999)
    ppo.update()
    tb_dir = tmp_path / "tb"
    sw = SummaryWriter(log_dir=str(tb_dir))
    rec = PT.TelemetryRecorder(tmp_path / "logs_tb", tb_writer=sw)
    row = rec.record(1, ppo.last_telemetry)
    assert row["iteration"] == 1
    rec.close()
    events = list(tb_dir.glob("events.out.tfevents.*"))
    assert events and events[0].stat().st_size > 0


def test_unsupported_configs_fail_explicitly():
    ppo = _build_alg(PT.TelemetryPPO)
    # symmetry config path not implemented by telemetry subclass -> explicit error
    ppo.symmetry = {"use_data_augmentation": False, "use_mirror_loss": False, "data_augmentation_func": lambda **kw: None}
    # reset storage so update reaches guard before generator
    with pytest.raises(NotImplementedError):
        ppo.update()
