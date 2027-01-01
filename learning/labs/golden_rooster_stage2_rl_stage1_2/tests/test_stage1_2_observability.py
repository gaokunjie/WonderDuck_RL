#!/usr/bin/env python3
"""Stage 1.2 tests: synthetic CPU-only; NO MuJoCo/simulation, NO real PPO training.

The only parameter changes in this test file occur inside an in-memory toy
linear actor/critic with a test-only deterministic SyntheticToyOptimizer
(not torch.optim and not rsl_rl/Gate/Stage production code), solely to verify
that enabling diagnostics leaves the PPO update arithmetic bitwise identical.
No production optimizer.step(), no environment, no checkpoint of any project
run is written; historical checkpoints are read-only.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parent.parent
LABS = HERE.parent
for p in (str(HERE),):
    if p not in sys.path:
        sys.path.insert(0, p)

import stage1_2_checkpoint as CKPT
import stage1_2_minibatch as MB
import stage1_2_observability as OBS
import stage1_2_phase_analysis as PA
import stage1_2_evidence as EVID
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

STAGE1 = LABS / "golden_rooster_stage2_rl_stage1"
STAGE1_RUN = STAGE1 / "runs/stage1_64env_250it_seed2001_20261231_115110"
STAGE1_STEP_CSV = STAGE1_RUN / "logs/metrics_step.csv"
STAGE1_MODEL0 = STAGE1_RUN / "checkpoints/model_0.pt"
G42C = LABS / "golden_rooster_stage2_rl_gate4_2c"
G42C_MODEL5 = G42C / "runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_5.pt"

ACTOR_DIM = 59
CRITIC_DIM = 78
ACTION_DIM = 2


class SyntheticToyOptimizer:
    """Test-only deterministic gradient step on toy parameters (NO torch.optim)."""

    def __init__(self, params, lr: float):
        self._params = list(params)
        self.param_groups = [{"lr": float(lr), "params": self._params}]
        self.step_calls = 0

    def zero_grad(self):
        for p in self._params:
            if p.grad is not None:
                p.grad = None

    def step(self):
        self.step_calls += 1
        with torch.no_grad():
            for pg in self.param_groups:
                lr = float(pg["lr"])
                for p in pg["params"]:
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-lr)


class ToyActor(nn.Module):
    def __init__(self, seed: int = 0):
        super().__init__()
        self.is_recurrent = False
        self.obs_normalizer = EmpiricalNormalization(ACTOR_DIM)
        torch.manual_seed(seed)
        self.mean_layer = nn.Linear(ACTOR_DIM, ACTION_DIM)
        self.log_std = nn.Parameter(torch.tensor(-0.8))
        self.output_distribution_params = None
        self.output_entropy = None
        self.output_std = torch.ones(1)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        x = obs["actor"]
        x = self.obs_normalizer(x)
        mean = self.mean_layer(x)
        std = torch.exp(self.log_std).expand_as(mean)
        self.output_distribution_params = (mean, std)
        self.output_std = std.detach().clone()
        # Sum of diagonal Gaussian entropies per sample -> [B]
        self.output_entropy = (
            0.5 * (1.0 + math.log(2.0 * math.pi)) + torch.log(std)
        ).sum(dim=-1)
        if stochastic_output:
            return mean + std * torch.randn_like(mean)
        return mean

    def get_output_log_prob(self, actions):
        mean, std = self.output_distribution_params
        logp = -0.5 * (((actions - mean) / std) ** 2 + 2.0 * torch.log(std) + math.log(2.0 * math.pi))
        return logp.sum(dim=-1)

    def get_kl_divergence(self, old_params, new_params):
        old_mean, old_std = old_params
        new_mean, new_std = new_params
        kl = (
            torch.log(new_std / old_std)
            + (old_std.pow(2) + (old_mean - new_mean).pow(2)) / (2.0 * new_std.pow(2))
            - 0.5
        )
        return kl.sum(dim=-1)

    def reset(self, dones=None):
        return None


class ToyCritic(nn.Module):
    def __init__(self, seed: int = 0):
        super().__init__()
        self.is_recurrent = False
        self.obs_normalizer = EmpiricalNormalization(CRITIC_DIM)
        torch.manual_seed(seed)
        self.value_layer = nn.Linear(CRITIC_DIM, 1)

    def forward(self, obs, masks=None, hidden_state=None):
        x = obs["critic"]
        x = self.obs_normalizer(x)
        return self.value_layer(x)

    def reset(self, dones=None):
        return None


def make_obs_batch(num_envs: int, seed: int, device: str = "cpu") -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    return TensorDict(
        {
            "actor": torch.randn(num_envs, ACTOR_DIM, generator=g),
            "critic": torch.randn(num_envs, CRITIC_DIM, generator=g),
        },
        batch_size=[num_envs],
        device=device,
    )


def make_toy_storage(T: int = 4, E: int = 4, seed: int = 22) -> tuple[TensorDict, RolloutStorage]:
    obs = make_obs_batch(E, seed + 1000)
    storage = RolloutStorage("rl", E, T, obs, [ACTION_DIM], "cpu")
    g = torch.Generator().manual_seed(seed)
    for t in range(T):
        tr = RolloutStorage.Transition()
        tr.observations = make_obs_batch(E, seed + 1000 + t + 1)
        tr.actions = torch.randn(E, ACTION_DIM, generator=g)
        tr.rewards = torch.randn(E, 1, generator=g)
        tr.dones = torch.zeros(E)
        tr.values = torch.randn(E, 1, generator=g)
        tr.actions_log_prob = torch.randn(E, generator=g)
        tr.distribution_params = (
            torch.randn(E, ACTION_DIM, generator=g),
            torch.full((E, ACTION_DIM), 0.3),
        )
        tr.hidden_states = (None, None)
        storage.add_transition(tr)
    storage.returns.copy_(torch.randn(T, E, 1, generator=g))
    storage.advantages.copy_(torch.randn(T, E, 1, generator=g))
    next_obs = make_obs_batch(E, seed + 9999)
    return next_obs, storage


def make_alg(use_diag: bool, *, enabled: bool | None = None, phase_grid=None, minibatch_recorder=None,
             T: int = 4, E: int = 4, lr: float = 3e-4, weight_seed: int = 11):
    obs, storage = make_toy_storage(T=T, E=E)
    actor = ToyActor(seed=weight_seed)
    critic = ToyCritic(seed=weight_seed)
    alg_cls = MB.DiagnosticTelemetryPPO if use_diag else MB.PT.TelemetryPPO
    alg = alg_cls(
        actor, critic, storage,
        num_learning_epochs=2, num_mini_batches=2, clip_param=0.2, gamma=0.995, lam=0.95,
        value_loss_coef=1.0, entropy_coef=0.01, learning_rate=lr, max_grad_norm=1.0,
        optimizer="adam", use_clipped_value_loss=True, schedule="adaptive", desired_kl=0.01,
        normalize_advantage_per_mini_batch=False, device="cpu",
        rnd_cfg=None, symmetry_cfg=None, multi_gpu_cfg=None,
    )
    opt = SyntheticToyOptimizer(list(actor.parameters()) + list(critic.parameters()), lr=lr)
    alg.optimizer = opt
    if use_diag:
        if enabled is None:
            enabled = True
        alg.configure_diagnostics(
            iteration=1, enabled=enabled, phase_id_grid=phase_grid, minibatch_recorder=minibatch_recorder
        )
    return alg, actor, critic, opt, storage, obs


def tensor_param_snapshot(actor, critic):
    return {
        "actor": {k: v.detach().clone() for k, v in actor.state_dict().items()},
        "critic": {k: v.detach().clone() for k, v in critic.state_dict().items()},
    }


def param_snapshot_equal(a, b) -> bool:
    for mod in ("actor", "critic"):
        if set(a[mod].keys()) != set(b[mod].keys()):
            return False
        for k in a[mod]:
            if not torch.equal(a[mod][k], b[mod][k]):
                return False
    return True


# ---------------------------------------------------------------------------
# Task 1: rollout diagnostic dump does not change training tensors; timing
# ---------------------------------------------------------------------------
def test_rollout_recorder_readonly_and_timing(tmp_path):
    T, E = 3, 2
    g = torch.Generator().manual_seed(5)
    phase_ids = torch.tensor([[0, 3], [3, 4], [4, 4]])
    phase_names = np.array([["init", "B_transfer"], ["B_transfer", "B_hold"], ["B_hold", "B_hold"]])
    reward_total = torch.randn(T, E, generator=g)
    comps = {c: torch.randn(T, E, generator=g) for c in OBS.REWARD_COMPONENTS_STAGE1_2}
    values = torch.randn(T, E, generator=g)
    done = torch.zeros(T, E, dtype=torch.long)
    done[1, 1] = 1
    timeout = torch.zeros(T, E, dtype=torch.long)
    safety = done.clone()
    episode_step = torch.arange(1, T + 1).reshape(T, 1).expand(T, E).clone()
    returns = torch.randn(T, E, generator=g)
    advantages = torch.randn(T, E, generator=g)
    storage_rewards = reward_total.clone()
    orig = {
        "phase_ids": phase_ids.clone(), "reward_total": reward_total.clone(),
        "values": values.clone(), "returns": returns.clone(), "advantages": advantages.clone(),
        "storage_rewards": storage_rewards.clone(),
        "comps": {k: v.clone() for k, v in comps.items()},
    }
    rec = OBS.RolloutDiagnosticRecorder(tmp_path / "roll", enabled=True)
    rec.begin_iteration(7, E, T)
    for t in range(T):
        rec.record_step(
            t,
            env_ids=torch.arange(E),
            phase_ids=phase_ids[t],
            phase_names=phase_names[t],
            reward_total=reward_total[t],
            reward_components={k: comps[k][t] for k in comps},
            value_prediction=values[t],
            done=done[t], timeout=timeout[t], safety_termination=safety[t],
            episode_step=episode_step[t],
            global_step=torch.full((E,), 286 + t),
        )
    # Recorded tensors must be untouched immediately.
    assert torch.equal(phase_ids, orig["phase_ids"])
    assert torch.equal(reward_total, orig["reward_total"])
    assert torch.equal(values, orig["values"])
    for k in comps:
        assert torch.equal(comps[k], orig["comps"][k])
    fin = rec.finalize_after_gae(
        returns=returns, advantages=advantages, values_storage=values, storage_rewards=storage_rewards
    )
    assert torch.equal(returns, orig["returns"])
    assert torch.equal(advantages, orig["advantages"])
    assert torch.equal(values, orig["values"])
    assert torch.equal(storage_rewards, orig["storage_rewards"])
    assert fin["iteration"] == 7
    info = rec.write_iteration(tmp_path / "roll")
    assert Path(info["npz_path"]).exists() and Path(info["meta_path"]).exists()
    with np.load(info["npz_path"], allow_pickle=False) as z:
        assert z["env_id"].shape == (T, E)
        assert np.array_equal(z["phase_name"].astype(str), phase_names)
        assert np.allclose(z["reward_total"], reward_total.numpy())
        assert np.allclose(z["value_prediction"], values.numpy())
        assert np.allclose(z["return_target"], returns.numpy())
        assert np.allclose(z["advantage"], advantages.numpy())
        assert np.allclose(z["advantage_unnormalized"], (returns - values).numpy())
        assert np.allclose(z["reward_for_gae"], storage_rewards.numpy())
        assert np.array_equal(z["done"], done.numpy())
        assert np.array_equal(z["timeout"], timeout.numpy())
        assert np.array_equal(z["safety_termination"], safety.numpy())
        assert np.array_equal(z["episode_step"], episode_step.numpy())
    meta = json.loads(Path(info["meta_path"]).read_text())
    assert meta["format"] == "stage1_2_rollout_diagnostics_v1"
    assert meta["field_timing"]["value_prediction"].startswith("pre_gae")
    assert meta["field_timing"]["return_target"].startswith("post_gae")
    assert meta["field_timing"]["advantage"].startswith("post_gae")
    # Re-export must refuse overwrite.
    with pytest.raises(FileExistsError):
        rec.write_iteration(tmp_path / "roll")


def test_rollout_recorder_disabled_is_noop(tmp_path):
    rec = OBS.RolloutDiagnosticRecorder(tmp_path / "never", enabled=False)
    rec.begin_iteration(1, 2, 2)
    rec.record_step(0, env_ids=[0, 1], phase_ids=[0, 1], phase_names=["init", "B_hold"],
                    reward_total=[0.0, 0.0], reward_components={c: [0.0, 0.0] for c in OBS.REWARD_COMPONENTS_STAGE1_2},
                    value_prediction=[0.0, 0.0], done=[0, 0], timeout=[0, 0], safety_termination=[0, 0],
                    episode_step=[1, 1])
    assert rec.finalize_after_gae(returns=[[0, 0], [0, 0]], advantages=[[0, 0], [0, 0]]) is None
    assert rec.write_iteration(tmp_path / "never") is None
    assert not (tmp_path / "never").exists()


def test_extract_env_diag_step_kwargs_readonly():
    diag = {
        "env_id": np.arange(2),
        "phase_id": np.array([3, 4]),
        "phase": np.array(["B_transfer", "B_hold"]),
        "reward_total": np.array([1.0, 2.0]),
        "terminated_safety": np.array([0, 1]),
        "truncated_timeout": np.array([1, 0]),
        "step": np.array([290, 1]),
        "global_step": np.array([290, 291]),
    }
    for c in OBS.REWARD_COMPONENTS_STAGE1_2:
        diag[f"reward_{c}"] = np.array([0.1, 0.2])
    snap = {k: np.array(v, copy=True) for k, v in diag.items()}
    kw = OBS.extract_env_diag_step_kwargs(diag)
    assert np.array_equal(kw["done"], np.array([1, 1]))
    assert np.array_equal(kw["timeout"], np.array([1, 0]))
    assert np.array_equal(kw["safety_termination"], np.array([0, 1]))
    for k, v in snap.items():
        if isinstance(v, np.ndarray):
            assert np.array_equal(diag[k], v)


# ---------------------------------------------------------------------------
# GAE: diagnostics must not change stock compute_returns output/storage
# ---------------------------------------------------------------------------
def test_gae_matches_baseline_and_recorder_does_not_mutate_storage(tmp_path):
    alg_base, actor_b, critic_b, opt_b, st_base, obs_next = make_alg(False, T=4, E=4, weight_seed=77)
    obs, st_diag = make_toy_storage(T=4, E=4, seed=22)
    actor = ToyActor(seed=77)
    critic = ToyCritic(seed=77)
    alg_diag = MB.PT.TelemetryPPO(
        actor, critic, st_diag,
        num_learning_epochs=2, num_mini_batches=2, clip_param=0.2, gamma=0.995, lam=0.95,
        value_loss_coef=1.0, entropy_coef=0.01, learning_rate=3e-4, max_grad_norm=1.0,
        optimizer="adam", use_clipped_value_loss=True, schedule="adaptive", desired_kl=0.01,
        normalize_advantage_per_mini_batch=False, device="cpu",
    )
    # Make storage inputs identical between baseline and diag run.
    st_base.returns.copy_(st_diag.returns)
    st_base.advantages.copy_(st_diag.advantages)
    st_base.rewards.copy_(st_diag.rewards)
    st_base.values.copy_(st_diag.values)
    st_base.dones.copy_(st_diag.dones)
    st_base.actions_log_prob.copy_(st_diag.actions_log_prob)
    st_base.observations["actor"].copy_(st_diag.observations["actor"])
    st_base.observations["critic"].copy_(st_diag.observations["critic"])
    # Different critic weights would change last_values; ensure identical critic state.
    critic.load_state_dict(critic_b.state_dict())
    # Baseline compute_returns (no diagnostics) on baseline storage.
    alg_base.compute_returns(obs_next)
    # Record pre-GAE sample fields then compute returns with identical stock method.
    rec = OBS.RolloutDiagnosticRecorder(tmp_path / "gae", enabled=True)
    rec.begin_iteration(2, 4, 4)
    for t in range(4):
        rec.record_step(
            t,
            env_ids=torch.arange(4),
            phase_ids=torch.tensor([3, 3, 4, 4]),
            phase_names=np.array(["B_transfer", "B_transfer", "B_hold", "B_hold"]),
            reward_total=st_diag.rewards[t].reshape(-1),
            reward_components={c: st_diag.rewards[t].reshape(-1) for c in OBS.REWARD_COMPONENTS_STAGE1_2},
            value_prediction=st_diag.values[t].reshape(-1),
            done=st_diag.dones[t].reshape(-1),
            timeout=torch.zeros(4, dtype=torch.long),
            safety_termination=st_diag.dones[t].reshape(-1),
            episode_step=torch.full((4,), t + 1),
            global_step=torch.full((4,), t + 1),
        )
    before_returns = st_diag.returns.clone()
    before_advantages = st_diag.advantages.clone()
    before_values = st_diag.values.clone()
    before_rewards = st_diag.rewards.clone()
    alg_diag.compute_returns(obs_next)
    assert torch.equal(st_base.returns, st_diag.returns)
    assert torch.equal(st_base.advantages, st_diag.advantages)
    # Snapshot after compute_returns; finalize must not mutate storage.
    post_returns = st_diag.returns.clone()
    post_advantages = st_diag.advantages.clone()
    rec.finalize_after_gae(
        returns=st_diag.returns, advantages=st_diag.advantages,
        values_storage=st_diag.values, storage_rewards=st_diag.rewards,
    )
    assert torch.equal(st_diag.returns, post_returns)
    assert torch.equal(st_diag.advantages, post_advantages)
    assert torch.equal(st_diag.values, before_values)
    assert torch.equal(st_diag.rewards, before_rewards)
    # Recorder captured exact post-GAE values.
    assert np.allclose(rec._buffers["return_target"], post_returns.numpy().reshape(4, 4))
    assert np.allclose(rec._buffers["advantage"], post_advantages.numpy().reshape(4, 4))
    assert np.allclose(
        rec._buffers["advantage_unnormalized"],
        (post_returns - st_diag.values).numpy().reshape(4, 4),
    )
    # Sanity: target values are finite and shape valid.
    assert np.isfinite(rec._buffers["return_target"]).all()


# ---------------------------------------------------------------------------
# Task 2 + Task 5: minibatch recording & deterministic PPO update equivalence
# ---------------------------------------------------------------------------
def test_iter_minibatch_generator_matches_stock_order_and_indices():
    _, storage = make_toy_storage(T=4, E=4, seed=31)
    torch.manual_seed(999)
    stock = list(storage.mini_batch_generator(2, 2))
    torch.manual_seed(999)
    custom = list(MB.iter_minibatch_with_indices(storage, 2, 2, device="cpu"))
    assert len(stock) == len(custom) == 4
    for sb, (epoch, mi, cb, bidx) in zip(stock, custom):
        assert epoch in (0, 1) and mi in (0, 1)
        assert torch.equal(sb.observations["actor"], cb.observations["actor"])
        assert torch.equal(sb.observations["critic"], cb.observations["critic"])
        assert torch.equal(sb.actions, cb.actions)
        assert torch.equal(sb.values, cb.values)
        assert torch.equal(sb.returns, cb.returns)
        assert torch.equal(sb.advantages, cb.advantages)
        assert torch.equal(sb.old_actions_log_prob, cb.old_actions_log_prob)
        for a, b in zip(sb.old_distribution_params, cb.old_distribution_params):
            assert torch.equal(a, b)
        assert bidx.numel() == 8


def test_ppo_update_equivalence_diag_disabled_and_enabled(tmp_path):
    T, E = 4, 4
    phase_grid = np.array([[0, 1, 2, 3], [4, 4, 3, 3], [3, 3, 4, 4], [4, 4, 4, 4]], dtype=np.int64)
    n_mini = 2
    batch_size = T * E
    mini_size = batch_size // n_mini
    # expected indices for first randperm under torch.manual_seed(333)
    torch.manual_seed(333)
    state0 = torch.get_rng_state()
    expected_indices = torch.randperm(n_mini * mini_size)
    torch.set_rng_state(state0)

    # (A) stock TelemetryPPO
    alg_stock, a0, c0, opt0, st0, obs0 = make_alg(False, T=T, E=E, weight_seed=11)
    torch.manual_seed(333)
    loss0 = alg_stock.update()
    snap_stock = tensor_param_snapshot(a0, c0)
    lr_stock = float(alg_stock.learning_rate)
    opt_lr_stock = [float(g["lr"]) for g in opt0.param_groups]

    # (B) DiagnosticTelemetryPPO disabled
    alg_off, a1, c1, opt1, st1, obs1 = make_alg(True, enabled=False, T=T, E=E, weight_seed=11)
    torch.manual_seed(333)
    loss1 = alg_off.update()
    snap_off = tensor_param_snapshot(a1, c1)
    assert alg_off.last_minibatch_rows == []

    # (C) DiagnosticTelemetryPPO enabled with recorder + phase grid
    rec = MB.MinibatchDiagnosticRecorder(tmp_path / "mb", enabled=True)
    rec.begin_iteration(1)
    alg_on, a2, c2, opt2, st2, obs2 = make_alg(
        True, enabled=True, phase_grid=phase_grid, minibatch_recorder=rec, T=T, E=E, weight_seed=11
    )
    torch.manual_seed(333)
    loss2 = alg_on.update()
    snap_on = tensor_param_snapshot(a2, c2)
    lr_on = float(alg_on.learning_rate)
    opt_lr_on = [float(g["lr"]) for g in opt2.param_groups]

    assert param_snapshot_equal(snap_stock, snap_off)
    assert param_snapshot_equal(snap_stock, snap_on)
    assert abs(loss0["value"] - loss1["value"]) <= 1e-12
    assert abs(loss0["value"] - loss2["value"]) <= 1e-12
    assert abs(loss0["surrogate"] - loss2["surrogate"]) <= 1e-12
    assert abs(loss0["entropy"] - loss2["entropy"]) <= 1e-12
    assert lr_stock == lr_on
    assert opt_lr_stock == opt_lr_on
    assert opt0.step_calls == opt2.step_calls == 2 * 2
    assert len(alg_on.last_minibatch_rows) == 4
    assert len(rec.rows) == 4
    # All required fields must be available (not UNAVAILABLE) for this synthetic complete config.
    for row in rec.rows:
        assert row["unavailable_reasons"] == "{}", row["unavailable_reasons"]
        for f in MB.MINIBATCH_REQUIRED_FIELDS:
            assert row[f] != MB.UNAVAILABLE, (f, row[f])
        comp = json.loads(row["minibatch_phase_composition"])
        assert sum(comp.values()) == mini_size
        assert set(comp.keys()) == set(MB.PHASE_NAMES_STAGE1_2)
        assert int(row["epoch"]) in (0, 1)
        assert int(row["minibatch_index"]) in (0, 1)
        for pref in ("value_prediction", "return_target", "advantage"):
            assert row[f"{pref}_min"] <= row[f"{pref}_mean"] <= row[f"{pref}_max"]
            assert row[f"{pref}_std"] >= 0.0
        assert row["value_loss"] >= 0.0
        assert row["critic_pre_clip_grad_norm"] >= row["critic_post_clip_grad_norm"] - 1e-12
        assert row["actor_pre_clip_grad_norm"] >= row["actor_post_clip_grad_norm"] - 1e-12
        assert row["policy_std"] > 0.0
        assert row["approximate_KL"] >= 0.0
        assert row["learning_rate"] > 0.0
    # Confirm per-minibatch raw values (not only iteration aggregate) and exact phase composition
    # for the first epoch first minibatch computed from the known randperm.
    first_idx = expected_indices[:mini_size].numpy()
    phases_flat = phase_grid.reshape(-1)
    expected_comp = {name: 0 for name in MB.PHASE_NAMES_STAGE1_2}
    for pid in phases_flat[first_idx]:
        expected_comp[MB.PHASE_NAMES_STAGE1_2[int(pid)]] += 1
    assert json.loads(rec.rows[0]["minibatch_phase_composition"]) == expected_comp
    # Epoch/minibatch order is epoch-major, index-minor: rows 0..1 epoch0, 2..3 epoch1.
    assert [int(r["epoch"]) for r in rec.rows] == [0, 0, 1, 1]
    assert [int(r["minibatch_index"]) for r in rec.rows] == [0, 1, 0, 1]
    info = rec.write_iteration(tmp_path / "mb", iteration=1)
    csv_rows = list(csv.DictReader(open(info["csv_path"])))
    assert len(csv_rows) == 4
    for row in csv_rows:
        for f in MB.MINIBATCH_ALL_FIELDS:
            assert f in row
    # Verify telemetry scalars equality between stock and diagnostic enabled.
    for k in ("value_loss_mean", "value_loss_last_minibatch", "approx_kl_mean", "approx_kl_max",
              "actor_grad_norm_preclip", "critic_grad_norm_preclip",
              "actor_grad_norm_postclip", "critic_grad_norm_postclip",
              "policy_std_mean", "entropy_mean", "learning_rate", "learning_rate_start",
              "explained_variance"):
        v0 = float(alg_stock.last_telemetry[k])
        v2 = float(alg_on.last_telemetry[k])
        assert abs(v0 - v2) <= 1e-12, (k, v0, v2)
    # Adaptive LR history recorded only when enabled; matches applied row LR.
    assert alg_on.adaptive_lr_history_tracking is True
    assert len(alg_on.adaptive_lr_history) == 4
    for hist, row in zip(alg_on.adaptive_lr_history, alg_on.last_minibatch_rows):
        assert set(("iteration", "epoch", "minibatch_index", "kl_mean", "lr_before",
                    "lr_after", "action", "bounds_hit")).issubset(hist.keys())
        assert abs(hist["lr_after"] - float(row["learning_rate"])) < 1e-18
        assert abs(hist["lr_before"] - float(row["learning_rate_before_update"])) < 1e-18
    assert getattr(alg_stock, "adaptive_lr_history_tracking", False) is False


def test_minibatch_phase_composition_unavailable_without_phase_map():
    alg, actor, critic, opt, storage, obs = make_alg(
        True, enabled=True, phase_grid=None, minibatch_recorder=None, T=4, E=4, weight_seed=11
    )
    torch.manual_seed(333)
    alg.update()
    assert len(alg.last_minibatch_rows) == 4
    for row in alg.last_minibatch_rows:
        assert row["minibatch_phase_composition"] == MB.UNAVAILABLE
        reasons = json.loads(row["unavailable_reasons"])
        assert "minibatch_phase_composition" in reasons
        assert "phase_map" in reasons["minibatch_phase_composition"]
        # Other minibatch fields remain available in this complete synthetic setup.
        for f in ("value_prediction_mean", "return_target_mean", "advantage_mean", "value_loss",
                  "critic_pre_clip_grad_norm", "critic_post_clip_grad_norm",
                  "actor_pre_clip_grad_norm", "approximate_KL", "learning_rate", "policy_std"):
            assert row[f] != MB.UNAVAILABLE, (f, row[f])


# ---------------------------------------------------------------------------
# Task 3: phase group stats + correlation caveat
# ---------------------------------------------------------------------------
def test_phase_group_stats_and_correlation_math():
    rng = np.random.default_rng(123)
    n_bt, n_bh = 7, 11
    phase_name = np.array(["B_transfer"] * n_bt + ["B_hold"] * n_bh + ["A_transfer"], dtype=object)
    n = phase_name.size
    arrs = {
        "phase_name": phase_name,
        "reward_total": rng.normal(1.0, 0.5, n),
        "value_prediction": rng.normal(0.2, 0.3, n),
        "return_target": rng.normal(0.4, 0.8, n),
        "advantage": rng.normal(0.0, 1.0, n),
    }
    for i, c in enumerate(PA.REWARD_COMPONENTS):
        arrs[f"reward_{c}"] = rng.normal(i * 0.1, 0.2, n)
    # Set known load/support relation in B_hold for correlation check.
    idx_bh = np.arange(n_bt, n_bt + n_bh)
    arrs["reward_load"][idx_bh] = np.linspace(1.0, 3.0, n_bh)
    arrs["reward_support_com"][idx_bh] = 2.0 * arrs["reward_load"][idx_bh] + 0.1
    stats_rows, corr_rows, summary = PA.analyze_arrays(arrs)
    by = {(r["phase"], r["metric"]): r for r in stats_rows}
    assert by[("B_transfer", "reward_total")]["sample_count"] == n_bt
    assert by[("B_hold", "reward_total")]["sample_count"] == n_bh
    assert by[("B_transfer", "reward_total")]["sample_count_kind"] == "rollout_env_step_samples"
    for phase in ("B_transfer", "B_hold", "ALL"):
        for metric in ["reward_total"] + [f"reward_{c}" for c in PA.REWARD_COMPONENTS] + [
            "value_prediction", "return_target", "advantage"
        ]:
            row = by[(phase, metric)]
            assert row["availability"] == "AVAILABLE"
            vals = arrs[metric] if phase == "ALL" else arrs[metric][phase_name == phase]
            vals = np.asarray(vals, dtype=np.float64)
            assert abs(row["mean"] - float(vals.mean())) < 1e-12
            assert abs(row["std"] - float(vals.std(ddof=0))) < 1e-12
            assert row["min"] == float(vals.min())
            assert row["max"] == float(vals.max())
            p50, p90, p95, p99 = np.percentile(vals, [50, 90, 95, 99])
            assert abs(row["p50"] - float(p50)) < 1e-12
            assert abs(row["p90"] - float(p90)) < 1e-12
            assert abs(row["p95"] - float(p95)) < 1e-12
            assert abs(row["p99"] - float(p99)) < 1e-12
    cmap = {r["phase"]: r for r in corr_rows}
    expected_r = float(np.corrcoef(arrs["reward_load"][idx_bh], arrs["reward_support_com"][idx_bh])[0, 1])
    assert cmap["B_hold"]["availability"] == "AVAILABLE"
    assert abs(cmap["B_hold"]["pearson_r"] - expected_r) < 1e-12
    assert "NOT imply causation" in cmap["B_hold"]["caveat"]
    assert "descriptive association only" in summary["correlation_caveat"]


def test_phase_stats_missing_fields_marked_unavailable():
    arrs = {
        "phase_name": np.array(["B_transfer", "B_transfer", "B_hold", "B_hold"]),
        "reward_total": np.array([-0.3, -0.2, 3.0, 4.0]),
        "reward_load": np.array([0.0, 0.0, 2.5, 2.9]),
        "reward_support_com": np.array([0.0, 0.0, 2.3, 2.7]),
    }
    stats_rows, corr_rows, summary = PA.analyze_arrays(arrs)
    by = {(r["phase"], r["metric"]): r for r in stats_rows}
    for metric in ("value_prediction", "return_target", "advantage", "reward_posture"):
        row = by[("B_hold", metric)]
        assert row["availability"].startswith("UNAVAILABLE:")
        assert row["unavailable_reason"] == "field_missing_in_dump"
        for k in PA.STAT_FIELDS:
            assert row[k] == PA.UNAVAILABLE
    assert "value_prediction" in summary["metrics_unavailable"]
    # B_hold correlation still available; A_transfer no samples UNAVAILABLE
    cmap = {r["phase"]: r for r in corr_rows}
    assert cmap["B_hold"]["availability"] == "AVAILABLE"
    assert cmap["A_transfer"]["availability"].startswith("UNAVAILABLE:no_samples")
    # Zero phase stats rows include UNAVAILABLE for empty phases
    for f in PA.STAT_FIELDS:
        assert by[("A_transfer", "reward_total")][f] == PA.UNAVAILABLE


def test_historical_stage1_analysis_reproduces_known_stats_and_unavailable():
    rows, corr, summary = PA.analyze_historical_step_csv(STAGE1_STEP_CSV, iteration=13, num_envs=64)
    by = {(r["phase"], r["metric"]): r for r in rows}
    assert summary["steps_in_iteration"] == 24
    assert summary["phase_step_counts"]["B_transfer"] == 2
    assert summary["phase_step_counts"]["B_hold"] == 22
    assert summary["phase_map_exact_without_reset"] is True
    bt = by[("B_transfer", "reward_total")]
    bh = by[("B_hold", "reward_total")]
    assert bt["sample_count"] == 2 and bh["sample_count"] == 22
    assert abs(bt["mean"] - (-0.26803481578826904)) < 1e-9
    assert abs(bh["mean"] - 3.9941494573246348) < 1e-9
    assert abs(bh["min"] - 3.173468828201294) < 1e-9
    assert abs(bh["max"] - 4.893061637878418) < 1e-9
    # Historical rollout return/value/advantage were not saved -> explicit UNAVAILABLE.
    for phase in ("B_transfer", "B_hold"):
        for metric in ("value_prediction", "return_target", "advantage"):
            r = by[(phase, metric)]
            assert r["availability"].startswith("UNAVAILABLE:")
            for k in PA.STAT_FIELDS:
                assert r[k] == PA.UNAVAILABLE
    cmap = {r["phase"]: r for r in corr}
    assert cmap["B_hold"]["availability"] == "AVAILABLE"
    assert abs(cmap["B_hold"]["pearson_r_step_env_means"] - 0.997709854873473) < 1e-9
    assert cmap["B_hold"]["n_steps"] == 22
    assert "NOT imply causation" in cmap["B_hold"]["caveat"]


# ---------------------------------------------------------------------------
# Task 4: checkpoint save/restore completeness, adaptive LR, RNG, no overwrite
# ---------------------------------------------------------------------------
def make_checkpoint_toy_alg(seed: int = 5):
    obs, storage = make_toy_storage(T=2, E=2, seed=44)
    actor = ToyActor(seed=seed)
    critic = ToyCritic(seed=seed)
    alg = MB.PT.TelemetryPPO(
        actor, critic, storage,
        num_learning_epochs=2, num_mini_batches=2, clip_param=0.2, gamma=0.995, lam=0.95,
        value_loss_coef=1.0, entropy_coef=0.01, learning_rate=3e-4, max_grad_norm=1.0,
        optimizer="adam", use_clipped_value_loss=True, schedule="adaptive", desired_kl=0.01,
        normalize_advantage_per_mini_batch=False, device="cpu",
    )
    # Populate synthetic normalizer buffers (no training) and synthetic optimizer state
    # (no optimizer.step call) to exercise exact save/restore of non-empty states.
    with torch.no_grad():
        for mod in (actor, critic):
            n = mod.obs_normalizer
            n._mean.copy_(torch.linspace(-0.2, 0.3, n._mean.shape[-1]).unsqueeze(0))
            n._var.copy_(torch.linspace(0.5, 2.0, n._var.shape[-1]).unsqueeze(0))
            n._std.copy_(torch.sqrt(n._var))
            n.count.fill_(17)
    for p in alg.optimizer.param_groups[0]["params"]:
        alg.optimizer.state[p] = {
            "step": torch.tensor(2.0),
            "exp_avg": torch.full_like(p, 0.01),
            "exp_avg_sq": torch.full_like(p, 0.02),
        }
    alg.learning_rate = 5.0625e-5
    for pg in alg.optimizer.param_groups:
        pg["lr"] = 5.0625e-5
    alg.ppo_update_calls = 7
    alg.optimizer_step_calls = 140
    return alg, actor, critic


def test_checkpoint_save_restore_model_optimizer_normalizer_adaptive_lr_rng(tmp_path):
    alg, actor, critic = make_checkpoint_toy_alg()
    # Attach attributes required for explicit adaptive LR history tracking.
    alg.adaptive_lr_history = [
        {"iteration": 1, "update_index": 0, "epoch": 0, "minibatch_index": 0,
         "kl_mean": 0.004, "lr_before": 3e-4, "lr_after": 4.5e-4, "action": "increase", "bounds_hit": False},
        {"iteration": 1, "update_index": 1, "epoch": 0, "minibatch_index": 1,
         "kl_mean": 0.025, "lr_before": 4.5e-4, "lr_after": 3e-4, "action": "decrease", "bounds_hit": False},
    ]
    alg.adaptive_lr_history_tracking = True
    probe_obs = {"actor": torch.randn(2, ACTOR_DIM), "critic": torch.randn(2, CRITIC_DIM)}
    torch.manual_seed(101)
    ckpt_path = tmp_path / "checkpoints" / "model_7.pt"
    info = CKPT.save_checkpoint_v2(
        ckpt_path, alg, iteration=7, tag="iter_7", config={"algorithm": {"learning_rate": 3e-4}},
        env_metadata={"test": True}, probe_obs=probe_obs, compute_probe_output=True,
    )
    assert ckpt_path.exists() and info["sha256"] == CKPT.sha_file(ckpt_path)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert saved["checkpoint_format_version"] == "stage1_2_v1"
    assert "adaptive_lr_state" in saved and "ppo_state" in saved and "rollout_state" in saved
    assert saved["adaptive_lr_state"]["learning_rate"] == 5.0625e-5
    assert saved["adaptive_lr_state"]["optimizer_param_groups_match_scalar"] is True
    assert saved["adaptive_lr_state"]["update_state"]["history_available"] is True
    assert len(saved["adaptive_lr_state"]["update_state"]["history"]) == 2
    assert saved["rollout_state"]["saved"] is False and saved["rollout_state"]["status"] == "UNAVAILABLE"
    # Draw expected after saving by restoring saved RNG state only for expectation calculation.
    saved_rng = saved["rng_state"]
    random.setstate(saved_rng["python_random"])
    np.random.set_state(saved_rng["numpy_random"])
    torch.set_rng_state(saved_rng["torch_cpu"])
    exp_py = random.random()
    exp_np = float(np.random.rand())
    exp_torch = torch.rand(3)

    # Fresh alg, initial LR 3e-4, different RNG state; restore from file.
    fresh, fa, fc = make_checkpoint_toy_alg(seed=99)
    fresh.learning_rate = 3e-4
    for pg in fresh.optimizer.param_groups:
        pg["lr"] = 3e-4
    torch.manual_seed(202)
    random.seed(202)
    np.random.seed(202)
    report = CKPT.load_checkpoint_file_v2(ckpt_path, fresh, restore_rng=True, require_adaptive_lr_state=True)
    assert report["actor_state_exact"] is True
    assert report["critic_state_exact"] is True
    assert report["optimizer_state_exact"] is True
    assert report["normalizer_exact"] is True
    assert report["normalizer"]["actor"]["count"] == 17
    assert report["normalizer"]["critic"]["count"] == 17
    assert report["adaptive_lr_state_present"] is True
    assert report["adaptive_lr_restored"] is True
    assert report["adaptive_lr_consistent"] is True
    assert abs(fresh.learning_rate - 5.0625e-5) < 1e-15
    assert all(abs(pg["lr"] - 5.0625e-5) < 1e-15 for pg in fresh.optimizer.param_groups)
    assert report["rng_restored"] is True
    assert report["rng_state_exact_after_restore"] is True
    assert report["probe_actor_output_match"] is True
    assert report["restore_ok"] is True
    assert report["rollout_state_saved"] is False
    assert report["optimizer_steps_during_restore"] == 0
    # New RNG draws must reproduce the saved continuation exactly.
    assert random.random() == exp_py
    assert float(np.random.rand()) == exp_np
    assert torch.equal(torch.rand(3), exp_torch)
    # Parameter tensors / normalizer buffers exact.
    assert all(torch.equal(saved["actor_state_dict"][k], fresh.actor.state_dict()[k]) for k in saved["actor_state_dict"])
    assert all(torch.equal(saved["critic_state_dict"][k], fresh.critic.state_dict()[k]) for k in saved["critic_state_dict"])


def test_legacy_checkpoint_without_adaptive_state_reported_honestly(tmp_path):
    alg, _, _ = make_checkpoint_toy_alg(seed=12)
    alg.adaptive_lr_history_tracking = False
    info = CKPT.save_checkpoint_v2(
        tmp_path / "v2.pt", alg, iteration=2, config={"algorithm": {"learning_rate": 3e-4}},
        probe_obs={"actor": torch.randn(2, ACTOR_DIM), "critic": torch.randn(2, CRITIC_DIM)},
        compute_probe_output=True,
    )
    loaded = torch.load(info["path"], map_location="cpu", weights_only=False)
    # Simulate a legacy checkpoint lacking explicit adaptive LR/PPO state.
    for k in ("adaptive_lr_state", "ppo_state", "rollout_state"):
        loaded.pop(k, None)
    legacy_path = tmp_path / "legacy_like.pt"
    torch.save(loaded, legacy_path)
    fresh, _, _ = make_checkpoint_toy_alg(seed=13)
    fresh.learning_rate = 3e-4
    for pg in fresh.optimizer.param_groups:
        pg["lr"] = 3e-4
    report = CKPT.load_checkpoint_file_v2(legacy_path, fresh, restore_rng=False, require_adaptive_lr_state=True)
    assert report["actor_state_exact"] and report["critic_state_exact"] and report["optimizer_state_exact"]
    assert report["adaptive_lr_state_present"] is False
    assert report["adaptive_lr_restored"] is False
    assert report["adaptive_lr_state_missing_in_checkpoint"] is True
    assert report["adaptive_lr_consistent"] is False
    assert report["adaptive_lr_note"] == "adaptive_lr_state_missing_in_legacy_checkpoint"
    assert "adaptive_lr_state" in report["unavailable_fields"]
    assert report["restore_ok"] is False


def test_checkpoint_refuses_overwrite_and_hardstop_never_overwrites(tmp_path):
    alg, _, _ = make_checkpoint_toy_alg(seed=6)
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    # Existing iteration checkpoint sentinel must not be overwritten.
    sentinel = ckpt_dir / "model_3.pt"
    sentinel.write_bytes(b"historical-sentinel")
    with pytest.raises(FileExistsError):
        CKPT.save_iteration_checkpoint(ckpt_dir, 3, alg)
    assert sentinel.read_bytes() == b"historical-sentinel"
    # Existing hard-stop name also must not be overwritten; unique suffix allocated.
    p0 = ckpt_dir / "model_hardstop_iter3.pt"
    p0.write_bytes(b"previous-hardstop")
    info1 = CKPT.save_hardstop_checkpoint(ckpt_dir, 3, alg, hardstop_reasons=["grad_norm_preclip_hard"])
    assert Path(info1["path"]).name == "model_hardstop_iter3_1.pt"
    assert p0.read_bytes() == b"previous-hardstop"
    sha1 = CKPT.sha_file(info1["path"])
    info2 = CKPT.save_hardstop_checkpoint(ckpt_dir, 3, alg, hardstop_reasons=["grad_norm_preclip_hard"])
    assert Path(info2["path"]).name == "model_hardstop_iter3_2.pt"
    assert CKPT.sha_file(info1["path"]) == sha1
    assert p0.read_bytes() == b"previous-hardstop"
    saved = torch.load(info1["path"], map_location="cpu", weights_only=False)
    assert saved["hardstop"] is True and saved["hardstop_reasons"] == ["grad_norm_preclip_hard"]
    assert saved["checkpoint_format_version"] == "stage1_2_v1"
    # Direct save_checkpoint_v2 refuses existing target.
    with pytest.raises(FileExistsError):
        CKPT.save_checkpoint_v2(sentinel, alg, iteration=3)


def test_historical_checkpoint_audit_readonly():
    a0 = CKPT.inspect_checkpoint(STAGE1_MODEL0)
    assert a0["iter"] == 0
    assert a0["checkpoint_format_version"] == "gate42c_v1"
    assert a0["components"]["actor_state_dict"] and a0["components"]["critic_state_dict"]
    assert a0["components"]["optimizer_state_dict"] is True
    assert a0["components"]["observation_normalizer"] is True
    assert a0["components"]["rng_states"] is True
    assert a0["components"]["adaptive_lr_state"] is False
    assert a0["components"]["explicit_learning_rate_field"] is False
    assert a0["components"]["ppo_state"] is False
    assert a0["components"]["rollout_state_saved"] is False
    assert a0["optimizer_lr_differs_from_config_initial_lr"] is False
    assert a0["adaptive_lr_state_summary"] == "UNAVAILABLE"
    a5 = CKPT.inspect_checkpoint(G42C_MODEL5)
    assert a5["iter"] == 5
    assert a5["checkpoint_format_version"] == "gate42c_v1"
    assert a5["optimizer_lr_differs_from_config_initial_lr"] is True
    assert a5["components"]["adaptive_lr_state"] is False
    assert a5["optimizer"]["state_nonempty_param_count"] > 0
    assert all(abs(x - 3e-4) > 1e-12 for x in a5["optimizer"]["param_group_lrs"])
    # Read-only: checkpoint hashes unchanged / match known SHA.
    assert a0["sha256"] == "d6f0202295c3b4864a079ff072a37b5e62832cde333cf8ffa0b4ef7ef2b8b304"
    assert a5["sha256"] == "1391583d69be7c3d4297184e76ccb72d5d7c9920b8e8fcab1187ac5cee7e6211"


# ---------------------------------------------------------------------------
# Task 5: export failures are never silently swallowed
# ---------------------------------------------------------------------------
def _make_rollout_recorder_for_export(tmp_path):
    rec = OBS.RolloutDiagnosticRecorder(tmp_path / "roll", enabled=True)
    rec.begin_iteration(1, 2, 1)
    rec.record_step(
        0, env_ids=[0, 1], phase_ids=[3, 4], phase_names=["B_transfer", "B_hold"],
        reward_total=[1.0, 2.0],
        reward_components={c: [0.1, 0.2] for c in OBS.REWARD_COMPONENTS_STAGE1_2},
        value_prediction=[0.3, 0.4], done=[0, 0], timeout=[0, 0], safety_termination=[0, 0],
        episode_step=[1, 1], global_step=[1, 1],
    )
    rec.finalize_after_gae(returns=[[1.1, 2.2]], advantages=[[0.5, 0.5]])
    return rec


def test_export_failure_not_swallowed(tmp_path, monkeypatch):
    # Rollout export failure
    rec = _make_rollout_recorder_for_export(tmp_path)
    def bad_savez(*args, **kwargs):
        raise RuntimeError("simulated disk failure")
    monkeypatch.setattr(OBS.np, "savez", bad_savez)
    with pytest.raises(OBS.DiagnosticExportError):
        rec.write_iteration(tmp_path / "roll")
    assert not (tmp_path / "roll" / "rollout_samples_iter0001.npz").exists()
    assert not list((tmp_path / "roll").glob(".tmp_*"))
    monkeypatch.undo()

    # Minibatch export failure
    mb = MB.MinibatchDiagnosticRecorder(tmp_path / "mb", enabled=True)
    mb.begin_iteration(1)
    mb.record({"iteration": 1, "epoch": 0, "minibatch_index": 0})
    def bad_replace(src, dst):
        raise RuntimeError("simulated replace failure")
    monkeypatch.setattr(MB.os, "replace", bad_replace)
    with pytest.raises(MB.DiagnosticExportError):
        mb.write_iteration(tmp_path / "mb", iteration=1)
    assert not (tmp_path / "mb" / "ppo_minibatch_iter0001.csv").exists()
    monkeypatch.undo()

    # Checkpoint export failure
    alg, _, _ = make_checkpoint_toy_alg(seed=8)
    target = tmp_path / "ckpt_fail.pt"
    def bad_save(*args, **kwargs):
        raise RuntimeError("simulated torch.save failure")
    monkeypatch.setattr(CKPT.torch, "save", bad_save)
    with pytest.raises(RuntimeError):
        CKPT.save_checkpoint_v2(target, alg, iteration=1)
    assert not target.exists()
    assert not list(tmp_path.glob(".tmp_ckpt_*"))


def test_dump_roundtrip_to_offline_phase_stats(tmp_path):
    rec = OBS.RolloutDiagnosticRecorder(tmp_path / "roll", enabled=True)
    rec.begin_iteration(3, 2, 2)
    for t in range(2):
        comps = {}
        for i, c in enumerate(OBS.REWARD_COMPONENTS_STAGE1_2):
            comps[c] = torch.tensor([float(i) + 0.1 * t, float(i) + 1.0 + 0.2 * t])
        comps["load"] = torch.tensor([0.0, 2.0 + t])
        comps["support_com"] = torch.tensor([0.0, 1.5 + 0.8 * t])
        rec.record_step(
            t, env_ids=[0, 1], phase_ids=[3, 4], phase_names=["B_transfer", "B_hold"],
            reward_total=torch.tensor([-0.2 - 0.1 * t, 3.0 + t]),
            reward_components=comps,
            value_prediction=torch.tensor([0.1, 0.5 + 0.1 * t]),
            done=[0, 0], timeout=[0, 0], safety_termination=[0, 0],
            episode_step=[t + 1, t + 1], global_step=[t + 1, t + 1],
        )
    ret = torch.tensor([[0.2, 4.0], [0.3, 5.0]])
    adv = torch.tensor([[0.1, 1.0], [0.2, 1.5]])
    rec.finalize_after_gae(returns=ret, advantages=adv, storage_rewards=ret)
    info = rec.write_iteration(tmp_path / "roll")
    arrays = PA.load_npz_dump([info["npz_path"]])
    stats_rows, corr_rows, summary = PA.analyze_arrays(arrays)
    by = {(r["phase"], r["metric"]): r for r in stats_rows}
    assert by[("B_transfer", "reward_total")]["sample_count"] == 2
    assert by[("B_hold", "reward_total")]["sample_count"] == 2
    for metric in ("reward_total", "reward_load", "reward_support_com", "value_prediction",
                   "return_target", "advantage"):
        assert by[("B_hold", metric)]["availability"] == "AVAILABLE", metric
    assert abs(by[("B_hold", "return_target")]["mean"] - 4.5) < 1e-12
    assert abs(by[("B_hold", "advantage")]["mean"] - 1.25) < 1e-12
    cmap = {r["phase"]: r for r in corr_rows}
    assert cmap["B_hold"]["availability"] == "AVAILABLE"
    assert "NOT imply causation" in cmap["B_hold"]["caveat"]


def test_missing_minibatch_fields_marked_unavailable(tmp_path):
    row = MB.normalize_minibatch_row({"iteration": 1, "epoch": 0, "minibatch_index": 0})
    assert row["iteration"] == 1
    assert row["policy_std"] == MB.UNAVAILABLE
    reasons = json.loads(row["unavailable_reasons"])
    assert "policy_std" in reasons and "minibatch_phase_composition" in reasons
    # Recorder records missing optional/required values as literal UNAVAILABLE.
    rec = MB.MinibatchDiagnosticRecorder(tmp_path / "mb", enabled=True)
    rec.begin_iteration(2)
    rec.record({"iteration": 2, "epoch": 0, "minibatch_index": 0, "value_loss": 1.5})
    info = rec.write_iteration(tmp_path / "mb", iteration=2)
    got = list(csv.DictReader(open(info["csv_path"])))[0]
    assert got["policy_std"] == "UNAVAILABLE"
    assert got["minibatch_phase_composition"] == "UNAVAILABLE"
    assert "policy_std" in json.loads(got["unavailable_reasons"])
    # Missing component in rollout recorder raises unless allow_missing, and marks when allowed.
    rec2 = OBS.RolloutDiagnosticRecorder(tmp_path / "roll2", enabled=True, allow_missing=True)
    rec2.begin_iteration(1, 1, 1)
    rec2.record_step(0, env_ids=[0], phase_ids=[4], phase_names=["B_hold"],
                     reward_total=[1.0], reward_components={"load": [2.0]},
                     value_prediction=[0.5], done=[0], timeout=[0], safety_termination=[0],
                     episode_step=[1])
    assert "reward_support_com" in rec2._unavailable_fields


def test_integration_hook_independent_switches_and_error_propagation(tmp_path):
    import stage1_2_integration as INT
    # rollout off, minibatch on: phase grid still tracked for phase composition.
    hook = INT.Stage1_2TrainingHook(tmp_path / "run", rollout_enabled=False, minibatch_enabled=True)
    hook.begin_iteration(1, 2, 2)
    for t in range(2):
        diag = {
            "env_id": np.array([0, 1]), "phase_id": np.array([3, 4]),
            "phase": np.array(["B_transfer", "B_hold"]),
            "reward_total": np.array([0.1, 2.0]),
            "terminated_safety": np.array([0, 0]), "truncated_timeout": np.array([0, 0]),
            "step": np.array([t + 1, t + 1]), "global_step": np.array([t + 1, t + 1]),
        }
        for c in OBS.REWARD_COMPONENTS_STAGE1_2:
            diag[f"reward_{c}"] = np.array([0.0, 0.1])
        hook.record_rollout_step(t, env_diag=diag, value_prediction=torch.tensor([0.0, 0.5]))
    assert hook._phase_grid is not None and hook._phase_grid.tolist() == [[3, 4], [3, 4]]
    # after_update before minibatch rows raises rather than silently skipping.
    class DummyAlg:
        last_minibatch_rows = []
        storage = type("S", (), {"returns": torch.zeros(1, 2, 1), "advantages": torch.zeros(1, 2, 1),
                                 "values": torch.zeros(1, 2, 1), "rewards": torch.zeros(1, 2, 1)})()
    with pytest.raises((TypeError, RuntimeError)):
        hook.after_compute_returns(DummyAlg())
    hook2 = INT.Stage1_2TrainingHook(tmp_path / "run2", rollout_enabled=True, minibatch_enabled=False)
    hook2.begin_iteration(1, 2, 1)
    diag = {
        "env_id": np.array([0, 1]), "phase_id": np.array([3, 4]),
        "phase": np.array(["B_transfer", "B_hold"]),
        "reward_total": np.array([0.1, 2.0]),
        "terminated_safety": np.array([0, 0]), "truncated_timeout": np.array([0, 0]),
        "step": np.array([1, 1]), "global_step": np.array([1, 1]),
    }
    for c in OBS.REWARD_COMPONENTS_STAGE1_2:
        diag[f"reward_{c}"] = np.array([0.0, 0.1])
    hook2.record_rollout_step(0, env_diag=diag, value_prediction=torch.tensor([0.0, 0.5]))
    class AlgWithStorage:
        def __init__(self):
            self.storage = type("S", (), {})()
            self.storage.values = torch.tensor([[[0.0], [0.5]]])
            self.storage.rewards = torch.tensor([[[0.1], [2.0]]])
            self.storage.returns = torch.tensor([[[0.2], [2.5]]])
            self.storage.advantages = torch.tensor([[[0.1], [1.0]]])
    alg = AlgWithStorage()
    hook2.after_compute_returns(alg)
    infos = hook2.after_update(1, alg)
    assert Path(infos["rollout"]["npz_path"]).exists()
    assert infos["minibatch"] is None


def test_frozen_assets_and_stage1_artifacts_unchanged():
    res = EVID.verify_frozen()
    assert res["frozen_assets_all_ok"] is True
    assert res["manifest_file_entries_checked"] == 542
    assert all(not v["files_changed"] for v in res["manifests"].values())
    assert res["stage1_1_preserved"]["ok"] is True
    assert all(v["ok"] for v in res["frozen_baseline"].values())
    assert all(v["ok"] for v in res["smoke_artifacts"].values())
    assert all(v["ok"] for v in res["stage1_historical_run_artifacts"].values() if "ok" in v)
    assert all(v["ok"] for v in res["original_21_checks_files"].values())


def test_no_simulation_or_training_modules_imported():
    # This suite must never import Gate4.2 training env / Stage1 trainer / MuJoCo.
    for forbidden in ("mujoco", "residual_vec_env_v42", "residual_vec_env", "stage1_train", "gate42c_train"):
        assert forbidden not in sys.modules, forbidden
    # Library source must not import forbidden training/simulation modules.
    for fname in ("stage1_2_observability.py", "stage1_2_minibatch.py", "stage1_2_checkpoint.py",
                  "stage1_2_phase_analysis.py", "stage1_2_integration.py"):
        src = (HERE / fname).read_text()
        assert "import mujoco" not in src
        assert "residual_vec_env" not in src
        assert "import stage1_train" not in src and "from stage1_train" not in src
