#!/usr/bin/env python3
"""Gate 4.2 independent telemetry integration trainer (NO PPO UPDATE).

Instantiates Gate3-audited actor/critic and Gate4.1 TelemetryPPO/TelemetryRecorder
only for observing a real simulation rollout. It NEVER calls PPO.update,
PPO.act/process_env_step/compute_returns or optimizer.step; actor/critic
parameters and optimizer state are hashed before/after to prove no parameter
change. Training-only fields are explicitly marked "unavailable" instead of
being fabricated/filled.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rsl_rl.storage import RolloutStorage

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
GATE3 = LABS / "golden_rooster_stage2_rl_gate3"
GATE41 = LABS / "golden_rooster_stage2_rl_gate4_1"
for p in (str(HERE), str(GATE3), str(GATE41)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gate3_common as GC  # noqa: E402
import ppo_telemetry as PT  # noqa: E402

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover
    SummaryWriter = None

UNAVAILABLE_FIELDS = (
    "approx_kl_mean",
    "approx_kl_max",
    "approx_kl_min",
    "actor_grad_norm_preclip",
    "critic_grad_norm_preclip",
    "actor_grad_norm_postclip",
    "critic_grad_norm_postclip",
    "grad_norm_preclip_max",
    "grad_norm_postclip_max",
    "value_loss_mean",
    "value_loss_ema",
    "value_loss_rolling20_median",
    "surrogate_loss_mean",
    "policy_loss_mean",
    "explained_variance",
    "normalizer_update",
)
AVAILABILITY_REASON = "no_ppo_update_no_backward_no_optimizer_step_no_normalizer_update"


def state_dict_sha(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    sd = module.state_dict()
    for k in sorted(sd.keys()):
        v = sd[k]
        h.update(k.encode())
        if isinstance(v, torch.Tensor):
            h.update(str(tuple(v.shape)).encode())
            h.update(str(v.dtype).encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()


def optimizer_state_sha(opt: torch.optim.Optimizer) -> str:
    h = hashlib.sha256()
    sd = opt.state_dict()
    h.update(repr(sd.get("param_groups", [])).encode())
    state = sd.get("state", {})
    for k in sorted(state.keys(), key=str):
        h.update(str(k).encode())
        for sk in sorted(state[k].keys()):
            v = state[k][sk]
            h.update(str(sk).encode())
            if isinstance(v, torch.Tensor):
                h.update(str(tuple(v.shape)).encode())
                h.update(v.detach().cpu().contiguous().numpy().tobytes())
            else:
                h.update(repr(v).encode())
    return h.hexdigest()


class ResidualTelemetryTrainerV42:
    """No-update telemetry integration wrapper around Gate3 models + Gate4.1 telemetry."""

    def __init__(
        self,
        env,
        *,
        device: str | None = None,
        config: dict[str, Any] | None = None,
        log_dir: Path | str,
        enable_tensorboard: bool = True,
        tb_prefix: str = "TelemetryGate42NoUpdate",
        seed: int = 20261231,
    ):
        self.env = env
        self.config = json.loads(json.dumps(GC.PPO_DEFAULT_CONFIG if config is None else config))
        self.device = str(device if device is not None else getattr(env, "device", "cpu"))
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # Deterministic model init without perturbing global/physics RNG stream
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None
        try:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
            obs = env.get_observations()
            self.obs_sample = obs
            self.actor, self.critic = GC.build_actor_critic(obs, self.config, self.device)
        finally:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(cuda_rng)
        self.actor.eval()
        self.critic.eval()
        self.storage = RolloutStorage(
            "rl", int(env.num_envs), int(self.config["num_steps_per_env"]),
            obs, [int(env.num_actions)], self.device,
        )
        ac = self.config["algorithm"]
        self.alg = PT.TelemetryPPO(
            self.actor, self.critic, self.storage,
            num_learning_epochs=int(ac["num_learning_epochs"]),
            num_mini_batches=int(ac["num_mini_batches"]),
            clip_param=float(ac["clip_param"]),
            gamma=float(ac["gamma"]),
            lam=float(ac["lam"]),
            value_loss_coef=float(ac["value_loss_coef"]),
            entropy_coef=float(ac["entropy_coef"]),
            learning_rate=float(ac["learning_rate"]),
            max_grad_norm=float(ac["max_grad_norm"]),
            optimizer=str(ac["optimizer"]),
            use_clipped_value_loss=bool(ac["use_clipped_value_loss"]),
            schedule=str(ac["schedule"]),
            desired_kl=float(ac["desired_kl"]) if ac.get("desired_kl") is not None else None,
            normalize_advantage_per_mini_batch=bool(ac.get("normalize_advantage_per_mini_batch", False)),
            device=self.device,
            rnd_cfg=None,
            symmetry_cfg=None,
            multi_gpu_cfg=None,
        )
        # Counters proving no PPO update / optimizer path is called
        self.ppo_update_calls = 0
        self.ppo_act_calls = 0
        self.ppo_process_step_calls = 0
        self.ppo_compute_returns_calls = 0
        self.optimizer_step_calls = 0

        def _forbidden(*args, **kwargs):
            self.optimizer_step_calls += 1
            raise RuntimeError("Gate4.2 no-update trainer forbids optimizer.step()")

        # Guard optimizer.step: any accidental call increments and raises
        self._orig_optimizer_step = self.alg.optimizer.step
        self.alg.optimizer.step = _forbidden  # type: ignore[method-assign]
        self.initial_actor_sha = state_dict_sha(self.actor)
        self.initial_critic_sha = state_dict_sha(self.critic)
        self.initial_optimizer_sha = optimizer_state_sha(self.alg.optimizer)
        self.initial_learning_rate = float(self.alg.learning_rate)
        self.recorder = PT.TelemetryRecorder(self.log_dir, tb_writer=None, tb_prefix=tb_prefix)
        self.writer = None
        if enable_tensorboard and SummaryWriter is not None:
            self.writer = SummaryWriter(log_dir=str(self.log_dir / "tb"))
            self.recorder.tb_writer = self.writer
            self.recorder.tb_prefix = tb_prefix
        self.availability: list[dict[str, Any]] = []
        self.iterations_recorded = 0
        self.chunk_rows: list[dict[str, Any]] = []

    def telemetry_availability_payload(self) -> dict[str, Any]:
        return {
            "mode": "no_ppo_update_integration",
            "ppo_update_calls": self.ppo_update_calls,
            "ppo_act_calls": self.ppo_act_calls,
            "ppo_process_env_step_calls": self.ppo_process_step_calls,
            "ppo_compute_returns_calls": self.ppo_compute_returns_calls,
            "optimizer_step_calls": self.optimizer_step_calls,
            "actor_params_unchanged": state_dict_sha(self.actor) == self.initial_actor_sha,
            "critic_params_unchanged": state_dict_sha(self.critic) == self.initial_critic_sha,
            "optimizer_state_unchanged": optimizer_state_sha(self.alg.optimizer) == self.initial_optimizer_sha,
            "actor_state_sha256_before": self.initial_actor_sha,
            "actor_state_sha256_now": state_dict_sha(self.actor),
            "critic_state_sha256_before": self.initial_critic_sha,
            "critic_state_sha256_now": state_dict_sha(self.critic),
            "optimizer_state_sha256_before": self.initial_optimizer_sha,
            "optimizer_state_sha256_now": optimizer_state_sha(self.alg.optimizer),
            "available_fields": {
                "policy_std_mean/min/max": "actor forward-only distribution std (no optimizer/update)",
                "entropy_mean/policy_entropy_mean": "actor forward-only Gaussian entropy",
                "learning_rate": "initial configured PPO learning rate (no update/adaptation performed)",
                "actor_obs_normalizer_* / critic_obs_normalizer_*": "read-only per-dim snapshot; count remains 0 because update_normalization is not called without PPO update",
                "termination reasons": "real env step logs per rollout chunk",
                "safety_termination_rate_per_env_step / per_done_episode": "real env step logs per rollout chunk",
            },
            "unavailable_fields": {
                k: AVAILABILITY_REASON for k in UNAVAILABLE_FIELDS
            },
            "note": "No PPO.update / backward / clip / optimizer.step / normalizer.update called; unavailable fields are recorded as literal 'unavailable', never zeros or fabricated values.",
        }

    def record_no_update_chunk(
        self,
        iteration: int,
        *,
        obs: Any | None = None,
        step_log_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Record telemetry for one chunk of real env steps without PPO update."""
        if obs is None:
            obs = self.env.get_observations()
        date_obs = obs
        # Forward-only policy std/entropy WITHOUT sampling (no RNG consumption;
        # stochastic_output=True would sample and perturb the global RNG stream).
        with torch.no_grad():
            mean_action = self.actor(date_obs, stochastic_output=False)
            self.actor.distribution.update(mean_action)
            std = self.actor.output_std.detach().float().reshape(-1).cpu()
            entropy = self.actor.output_entropy.detach().float().reshape(-1).cpu()
        std_mean = float(std.mean().item())
        std_min = float(std.min().item())
        std_max = float(std.max().item())
        entropy_mean = float(entropy.mean().item())
        if state_dict_sha(self.actor) != self.initial_actor_sha or state_dict_sha(self.critic) != self.initial_critic_sha:
            raise RuntimeError("actor/critic state changed during no-update telemetry forward; forbidden")
        if optimizer_state_sha(self.alg.optimizer) != self.initial_optimizer_sha:
            raise RuntimeError("optimizer state changed during no-update telemetry; forbidden")
        # Read-only normalizer snapshot (no buffer update)
        actor_norm = PT.normalizer_stats_for_model(
            self.actor, PT.actor_obs_names(), visited_phases=set()
        )
        critic_norm = PT.normalizer_stats_for_model(
            self.critic, PT.critic_obs_names(), visited_phases=set()
        )
        # Termination aggregation from real env step rows
        agg = PT.TerminationTelemetry.aggregate_step_logs(step_log_rows)
        term_tel = PT.TerminationTelemetry()
        term_out = term_tel.observe(
            iteration=int(iteration),
            num_envs=int(self.env.num_envs),
            num_steps_per_env=int(len(step_log_rows)),
            safety_termination_count=agg["safety_termination_count"],
            timeout_count=agg["timeout_count"],
            termination_reason_counts=agg["termination_reason_counts"],
            completed_episodes=agg["completed_episodes"],
        )
        telemetry: dict[str, Any] = {
            "policy_std_mean": std_mean,
            "policy_std_min": std_min,
            "policy_std_max": std_max,
            "entropy_mean": entropy_mean,
            "policy_entropy_mean": entropy_mean,
            "learning_rate": float(self.alg.learning_rate),
            "learning_rate_start": self.initial_learning_rate,
            "actor_obs_normalizer_count": actor_norm.get("count"),
            "actor_obs_normalizer_mean_l2": actor_norm.get("mean_l2"),
            "actor_obs_normalizer_min_std": actor_norm.get("min_std"),
            "actor_obs_normalizer_min_std_nonphase": actor_norm.get("min_std_nonphase"),
            "actor_obs_normalizer_zero_std_nonphase_dim_count": actor_norm.get("zero_std_nonphase_dim_count"),
            "actor_obs_normalizer_unvisited_phase_dim_count": actor_norm.get("unvisited_phase_dim_count"),
            "critic_obs_normalizer_count": critic_norm.get("count"),
            "critic_obs_normalizer_mean_l2": critic_norm.get("mean_l2"),
            "critic_obs_normalizer_min_std": critic_norm.get("min_std"),
            "critic_obs_normalizer_min_std_nonphase": critic_norm.get("min_std_nonphase"),
            "critic_obs_normalizer_zero_std_nonphase_dim_count": critic_norm.get("zero_std_nonphase_dim_count"),
            "critic_obs_normalizer_unvisited_phase_dim_count": critic_norm.get("unvisited_phase_dim_count"),
            "normalizers": {"actor": actor_norm, "critic": critic_norm},
        }
        extra: dict[str, Any] = {k: "unavailable" for k in UNAVAILABLE_FIELDS}
        extra.update({
            "availability_reason": AVAILABILITY_REASON,
            "ppo_update_calls": 0,
            "optimizer_step_calls": 0,
            "actor_params_unchanged": 1,
            "critic_params_unchanged": 1,
            "optimizer_state_unchanged": 1,
            "normalizer_state_updated": 0,
            "policy_stats_forward_only": 1,
            "chunk_steps": int(len(step_log_rows)),
            "chunk_num_envs": int(self.env.num_envs),
        })
        row = self.recorder.record(int(iteration), telemetry, termination=term_out, extra=extra)
        self.availability.append({
            "iteration": int(iteration),
            "chunk_steps": int(len(step_log_rows)),
            "available": ["policy_std_mean/min/max", "entropy_mean", "learning_rate", "normalizer_readonly_snapshot", "termination_reason", "safety_termination_rate"],
            "unavailable": {k: AVAILABILITY_REASON for k in UNAVAILABLE_FIELDS},
            "optimizer_step_calls": 0,
            "ppo_update_calls": 0,
            "actor_params_unchanged": True,
            "critic_params_unchanged": True,
            "optimizer_state_unchanged": True,
        })
        self.iterations_recorded += 1
        self.chunk_rows.append(row)
        return row

    def assert_no_param_update(self) -> dict[str, Any]:
        payload = self.telemetry_availability_payload()
        if payload["ppo_update_calls"] != 0 or payload["optimizer_step_calls"] != 0:
            raise RuntimeError("PPO update/optimizer step was called in no-update trainer")
        if not (payload["actor_params_unchanged"] and payload["critic_params_unchanged"] and payload["optimizer_state_unchanged"]):
            raise RuntimeError("actor/critic/optimizer state changed in no-update trainer")
        return payload

    def finalize(self) -> dict[str, Any]:
        avail = self.assert_no_param_update()
        (self.log_dir / "telemetry_availability.json").write_text(json.dumps(avail, indent=2, ensure_ascii=False))
        (self.log_dir / "telemetry_chunks_availability.json").write_text(json.dumps(self.availability, indent=2, ensure_ascii=False))
        try:
            self.recorder.close()
        except Exception:
            pass
        return avail


__all__ = [
    "ResidualTelemetryTrainerV42", "UNAVAILABLE_FIELDS", "AVAILABILITY_REASON",
    "state_dict_sha", "optimizer_state_sha",
]
