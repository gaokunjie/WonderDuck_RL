#!/usr/bin/env python3
"""Gate 4.2C independent real PPO smoke trainer (5 iterations, 64 env, seed 2001).

Integrates frozen Gate4.2 ResidualVectorEnvV42 (Reward v1 + contact slot +
terminal checklist), frozen Gate4.1 TelemetryPPO/TelemetryRecorder, and locked
rsl_rl 5.0.1 PPO. Performs REAL optimizer updates only for the authorized smoke
configuration. No automatic continuation beyond max_iterations.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import resource
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
GATE2 = LABS / "golden_rooster_stage2_rl_gate2"
GATE3 = LABS / "golden_rooster_stage2_rl_gate3"
GATE41 = LABS / "golden_rooster_stage2_rl_gate4_1"
GATE42 = LABS / "golden_rooster_stage2_rl_gate4_2"
for p in (str(HERE), str(GATE42), str(GATE41), str(GATE3), str(GATE2)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gate3_common as GC  # noqa: E402
import ppo_telemetry as PT  # noqa: E402
import residual_vec_env_v42 as ENV42  # noqa: E402
import gate42c_evidence as EVID  # noqa: E402

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None

REQUIRED_TELEMETRY = (
    "approx_kl_mean", "approx_kl_max", "actor_grad_norm_preclip", "critic_grad_norm_preclip",
    "actor_grad_norm_postclip", "critic_grad_norm_postclip", "policy_std_mean",
    "entropy_mean", "value_loss_mean", "surrogate_loss_mean", "learning_rate",
    "explained_variance", "actor_obs_normalizer_count", "critic_obs_normalizer_count",
)
REWARD_COMPONENTS = ("load", "peak_single", "peak_roll10", "support_com", "posture",
                     "angvel", "soft_margin", "slip", "torque_sat", "residual_smooth", "return")


def sha_file(p: Path | str) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def state_dict_sha(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    sd = module.state_dict()
    for k in sorted(sd.keys()):
        v = sd[k]
        h.update(k.encode())
        if isinstance(v, torch.Tensor):
            h.update(str(tuple(v.shape)).encode()); h.update(str(v.dtype).encode())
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


def _finite_tensor(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all())


class CountingTelemetryPPO(PT.TelemetryPPO):
    """Gate4.1 TelemetryPPO with exact counters; update math unchanged."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ppo_update_calls = 0
        self.optimizer_step_calls = 0

    def update(self) -> dict[str, float]:
        self.ppo_update_calls += 1
        return super().update()


def load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text())
    cfg = copy.deepcopy(GC.PPO_DEFAULT_CONFIG)
    for k in ("num_envs", "num_steps_per_env", "seed", "training_seed", "max_iterations",
              "max_episode_steps", "residual_scale_rad", "action_clip", "save_interval",
              "checkpoint_interval", "eval_interval", "eval_seeds", "device", "gate", "stage",
              "reward_version", "telemetry_enabled", "ppo_implementation", "actor_output_init_gain"):
        if k in raw:
            cfg[k] = raw[k]
    for sec in ("actor", "critic", "algorithm"):
        if sec in raw:
            cfg[sec] = {**cfg.get(sec, {}), **raw[sec]}
    cfg["num_envs"] = int(cfg["num_envs"])
    cfg["num_steps_per_env"] = int(cfg["num_steps_per_env"])
    cfg["seed"] = int(cfg.get("training_seed", cfg.get("seed", 2001)))
    cfg["training_seed"] = int(cfg["seed"])
    cfg["max_iterations"] = int(cfg.get("max_iterations", 5))
    cfg["device"] = str(raw.get("device", "cuda:0"))
    return cfg


def _append_csv(path: Path, row: dict[str, Any], cache: dict[str, list[str]]):
    fields = cache.get(str(path))
    if fields is None:
        fields = list(row.keys())
        cache[str(path)] = fields
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerow(row)
    else:
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writerow(row)


class SmokeTrainer:
    def __init__(self, config: dict[str, Any], run_dir: Path):
        self.config = copy.deepcopy(config)
        self.run_dir = Path(run_dir).resolve()
        if self.run_dir.exists():
            if any((self.run_dir / x).exists() for x in ("checkpoints", "summary.json", "training_metrics.csv")):
                raise FileExistsError(f"refusing to reuse existing run dir with artifacts: {self.run_dir}")
            self.run_dir.mkdir(exist_ok=True)
        else:
            self.run_dir.mkdir(parents=True, exist_ok=False)
        (self.run_dir / "checkpoints").mkdir(exist_ok=False)
        (self.run_dir / "logs").mkdir(exist_ok=False)
        (self.run_dir / "sim_cwd").mkdir(exist_ok=False)
        self.seed = int(self.config["training_seed"])
        # Standard Gate3 trainer seeding order: seed process BEFORE env/model construction.
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.device = str(self.config.get("device", "cuda:0"))
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        # Frozen Gate4.2 env (includes Reward v1/contact slots/terminal checklist)
        self.env = ENV42.ResidualVectorEnvV42(
            num_envs=int(self.config["num_envs"]), seed=self.seed, device=self.device,
            cfg=self.config, reward_cfg=self.config, run_dir=self.run_dir / "sim_cwd",
        )
        self.obs = self.env.get_observations()
        if self.obs["actor"].shape[-1] != 59 or self.obs["critic"].shape[-1] != 78:
            raise RuntimeError(f"obs shape mismatch: {self.obs['actor'].shape}, {self.obs['critic'].shape}")
        if int(self.env.num_actions) != 14:
            raise RuntimeError(f"action dim mismatch: {self.env.num_actions}")
        self.actor, self.critic = GC.build_actor_critic(self.obs, self.config, self.device)
        self.actor.train(); self.critic.train()
        self.storage = RolloutStorage(
            "rl", int(self.env.num_envs), int(self.config["num_steps_per_env"]),
            self.obs, [int(self.env.num_actions)], self.device,
        )
        ac = self.config["algorithm"]
        self.alg = CountingTelemetryPPO(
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
            device=self.device, rnd_cfg=None, symmetry_cfg=None, multi_gpu_cfg=None,
        )
        orig_step = self.alg.optimizer.step

        def counted_step(*args, **kwargs):
            self.alg.optimizer_step_calls += 1
            return orig_step(*args, **kwargs)

        self.alg.optimizer.step = counted_step  # type: ignore[method-assign]
        self.writer = SummaryWriter(log_dir=str(self.run_dir / "telemetry/tb")) if SummaryWriter is not None else None
        self.recorder = PT.TelemetryRecorder(self.run_dir / "telemetry", tb_writer=self.writer, tb_prefix="Gate42C")
        self.csv_cache: dict[str, list[str]] = {}
        self.initial_actor_sha = state_dict_sha(self.actor)
        self.initial_critic_sha = state_dict_sha(self.critic)
        self.initial_optimizer_sha = optimizer_state_sha(self.alg.optimizer)
        self.iteration_metrics: list[dict[str, Any]] = []
        self.reward_rows: list[dict[str, Any]] = []
        self.checkpoints: list[dict[str, Any]] = []
        self.hard_stop_reasons: list[str] = []
        self.review_flags_history: list[dict[str, Any]] = []
        self.prev_kl_mean: float | None = None
        self.prev_value_loss: float | None = None
        self.prev_catastrophic: bool = False
        # Save run meta/config
        frozen = EVID.verify_frozen()
        self.run_meta = {
            "gate": self.config.get("gate"),
            "run_dir": str(self.run_dir),
            "timestamp_start": datetime.now().isoformat(),
            "training_seed": self.seed,
            "eval_seeds": list(self.config.get("eval_seeds", [0, 1, 2])),
            "config": self.config,
            "git_commit": EVID.git(["rev-parse", "HEAD"]),
            "git_branch": EVID.git(["branch", "--show-current"]),
            "deps": {
                "python": sys.version,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "rsl_rl": __import__("importlib.metadata").metadata.version("rsl-rl-lib"),
                "mujoco": __import__("mujoco").__version__,
                "mujoco_warp": __import__("importlib.metadata").metadata.version("mujoco-warp"),
                "warp_lang": __import__("importlib.metadata").metadata.version("warp-lang"),
                "better_actuator_models": __import__("importlib.metadata").metadata.version("better-actuator-models"),
                "numpy": np.__version__,
            },
            "frozen_verification": frozen,
            "env_metadata": self.env.env_metadata,
            "checkpoint_format_version": "gate42c_v1",
            "telemetry_impl": "Gate4.1 ppo_telemetry.TelemetryPPO/Recorder (frozen read-only)",
            "update_budget": {
                "max_iterations": int(self.config["max_iterations"]),
                "num_learning_epochs": int(ac["num_learning_epochs"]),
                "num_mini_batches": int(ac["num_mini_batches"]),
                "expected_optimizer_steps_per_iter": int(ac["num_learning_epochs"]) * int(ac["num_mini_batches"]),
            },
        }
        (self.run_dir / "run_meta.json").write_text(json.dumps(self.run_meta, indent=2, ensure_ascii=False))
        (self.run_dir / "config.json").write_text(json.dumps(self.config, indent=2, ensure_ascii=False))
        self._save_checkpoint(self.run_dir / "checkpoints/model_0.pt", 0, tag="initial_before_update")

    def _rng_state(self):
        st = {
            "python_random": random.getstate(),
            "numpy_random": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().clone(),
        }
        if torch.cuda.is_available():
            st["torch_cuda"] = [s.clone() for s in torch.cuda.get_rng_state_all()]
        return st

    def _save_checkpoint(self, path: Path, iteration: int, *, tag: str = "") -> dict[str, Any]:
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite checkpoint: {path}")
        for name, mod in (("actor", self.actor), ("critic", self.critic)):
            for pname, p in mod.named_parameters():
                if not _finite_tensor(p.detach()):
                    raise RuntimeError(f"non-finite actor/critic parameter {name}.{pname} before checkpoint")
        saved = self.alg.save()
        probe_obs = self.env.get_observations()
        probe_in = {
            "actor": probe_obs["actor"].detach().cpu().clone(),
            "critic": probe_obs["critic"].detach().cpu().clone(),
        }
        self.actor.eval()
        with torch.no_grad():
            td = TensorDict(
                {"actor": probe_in["actor"].to(self.device), "critic": probe_in["critic"].to(self.device)},
                batch_size=[int(self.env.num_envs)], device=self.device,
            )
            probe_out = self.actor(td, stochastic_output=False).detach().cpu().clone()
        self.actor.train()
        saved.update({
            "iter": int(iteration),
            "tag": tag,
            "timestamp": datetime.now().isoformat(),
            "config": copy.deepcopy(self.config),
            "env_metadata": copy.deepcopy(self.env.env_metadata),
            "update_counts": {
                "ppo_update_calls": int(self.alg.ppo_update_calls),
                "optimizer_step_calls": int(self.alg.optimizer_step_calls),
            },
            "rng_state": self._rng_state(),
            "probe_obs": probe_in,
            "probe_actor_output": probe_out,
            "checkpoint_format_version": "gate42c_v1",
        })
        torch.save(saved, path)
        info = {
            "path": str(path), "sha256": sha_file(path), "iter": int(iteration), "tag": tag,
            "ppo_update_calls": int(self.alg.ppo_update_calls),
            "optimizer_step_calls": int(self.alg.optimizer_step_calls),
        }
        self.checkpoints.append(info)
        return info

    def _record_episode(self, ep: dict[str, Any], iteration: int):
        row = {k: v for k, v in ep.items() if not isinstance(v, (dict, list))}
        row["iteration"] = iteration
        for k, v in ep.get("terminal_checks", {}).items():
            row[f"check_{k}"] = int(bool(v))
        _append_csv(self.run_dir / "logs/metrics_episode.csv", row, self.csv_cache)

    def _check_finite_state(self, actions, obs, rewards, dones, loss_dict, telemetry):
        bad = []
        if not _finite_tensor(actions): bad.append("actions")
        for k, v in obs.items():
            if not _finite_tensor(v): bad.append(f"obs.{k}")
        if not _finite_tensor(rewards): bad.append("rewards")
        if not _finite_tensor(dones.float()): bad.append("dones")
        for k, v in loss_dict.items():
            if not math.isfinite(float(v)): bad.append(f"loss.{k}")
        for k in REQUIRED_TELEMETRY:
            v = telemetry.get(k)
            if v is None or not math.isfinite(float(v)): bad.append(f"telemetry.{k}")
        for name, mod in (("actor", self.actor), ("critic", self.critic)):
            for pname, p in mod.named_parameters():
                if not _finite_tensor(p.detach()): bad.append(f"param.{name}.{pname}")
            norm = getattr(mod, "obs_normalizer", None)
            if norm is not None and hasattr(norm, "_mean"):
                if not _finite_tensor(norm._mean.detach()) or not _finite_tensor(norm._std.detach()):
                    bad.append(f"normalizer.{name}")
        return bad

    def train(self) -> dict[str, Any]:
        n_iter = int(self.config["max_iterations"])
        save_interval = int(self.config.get("checkpoint_interval", self.config.get("save_interval", 1)))
        num_steps = int(self.config["num_steps_per_env"])
        t_start = time.time()
        completed_iterations = 0
        for iteration in range(1, n_iter + 1):
            t0 = time.time()
            step_rows = []
            episode_rows = []
            with torch.inference_mode():
                for step in range(num_steps):
                    actions = self.alg.act(self.obs)
                    if not _finite_tensor(actions):
                        self.hard_stop_reasons.append(f"nonfinite action at iter{iteration} step{step+1}")
                        break
                    self.obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    if not (_finite_tensor(rewards) and _finite_tensor(dones.float())):
                        self.hard_stop_reasons.append(f"nonfinite reward/done at iter{iteration} step{step+1}")
                        break
                    self.alg.process_env_step(self.obs, rewards.to(self.device), dones.to(self.device), extras)
                    log = dict(self.env.last_step_log)
                    log["iteration"] = iteration
                    log["global_step"] = int(self.env._global_step)
                    step_rows.append(log)
                    _append_csv(self.run_dir / "logs/metrics_step.csv", log, self.csv_cache)
                    eps = self.env.pop_completed_episodes()
                    for ep in eps:
                        episode_rows.append(ep)
                        self._record_episode(ep, iteration)
                collect_time = time.time() - t0
                if self.hard_stop_reasons:
                    break
                self.alg.compute_returns(self.obs)
            t_upd = time.time()
            try:
                loss_dict = self.alg.update()
            except Exception as exc:
                self.hard_stop_reasons.append(f"PPO update exception: {repr(exc)}")
                break
            update_time = time.time() - t_upd
            completed_iterations = iteration
            telemetry = dict(self.alg.last_telemetry)
            # Finite checks
            fin_bad = self._check_finite_state(actions, self.obs, rewards, dones, loss_dict, telemetry)
            if fin_bad:
                self.hard_stop_reasons.extend(fin_bad)
            # Termination + reward aggregation over this rollout
            agg = PT.TerminationTelemetry.aggregate_step_logs(step_rows)
            term_tel = PT.TerminationTelemetry()
            term_obs = term_tel.observe(
                iteration=iteration, num_envs=int(self.env.num_envs), num_steps_per_env=num_steps,
                safety_termination_count=agg["safety_termination_count"],
                timeout_count=agg["timeout_count"],
                termination_reason_counts=agg["termination_reason_counts"],
                completed_episodes=len(episode_rows),
            )
            reward_means = {}
            for k in REWARD_COMPONENTS:
                vals = [float(r.get(f"reward_{k}_mean", 0.0)) for r in step_rows]
                reward_means[k] = float(np.mean(vals)) if vals else float("nan")
            reward_total = float(np.mean([float(r.get("reward_total_mean", 0.0)) for r in step_rows])) if step_rows else float("nan")
            ep_len_mean = float(np.mean([float(r.get("episode_length_mean", 0.0)) for r in step_rows])) if step_rows else float("nan")
            extra = {
                "actor_loss": float(telemetry["surrogate_loss_mean"]),
                "critic_value_loss": float(telemetry["value_loss_mean"]),
                "reward_total_mean": reward_total,
                "episode_length_mean": ep_len_mean,
                "episodes_completed_this_iter": len(episode_rows),
                "collect_time_s": float(collect_time),
                "update_time_s": float(update_time),
                "ppo_update_calls": int(self.alg.ppo_update_calls),
                "optimizer_step_calls": int(self.alg.optimizer_step_calls),
            }
            for k, v in reward_means.items():
                extra[f"reward_{k}_mean"] = v
            row = self.recorder.record(iteration, telemetry, termination=term_obs, extra=extra)
            row["iteration"] = int(iteration)
            row["iter_ppo_update_calls"] = int(self.alg.ppo_update_calls)
            row["iter_optimizer_step_calls"] = int(self.alg.optimizer_step_calls)
            row["actor_state_sha256"] = state_dict_sha(self.actor)
            row["critic_state_sha256"] = state_dict_sha(self.critic)
            row["optimizer_state_sha256"] = optimizer_state_sha(self.alg.optimizer)
            row["actor_params_changed_from_initial"] = int(row["actor_state_sha256"] != self.initial_actor_sha)
            row["critic_params_changed_from_initial"] = int(row["critic_state_sha256"] != self.initial_critic_sha)
            row["hard_stop_reason_this_iter"] = ""
            row["review_flags_this_iter"] = ""
            # Gate4 temporary review/hard checks (provisional engineering thresholds)
            hard = []
            review = []
            kl_mean = float(telemetry["approx_kl_mean"]); kl_max = float(telemetry["approx_kl_max"])
            if kl_mean > 0.10 or kl_max > 0.5 or not math.isfinite(kl_mean):
                hard.append("approx_kl_hard")
            if kl_mean > 0.05 and self.prev_kl_mean is not None and self.prev_kl_mean > 0.05:
                hard.append("approx_kl_mean_gt_0.05_consecutive2")
            if kl_mean > 0.03 or kl_max > 0.10:
                review.append("approx_kl_review")
            gpre = max(float(telemetry["actor_grad_norm_preclip"]), float(telemetry["critic_grad_norm_preclip"]))
            if gpre > 100.0 or not math.isfinite(gpre):
                hard.append("grad_norm_preclip_hard")
            if gpre > 10.0:
                review.append("grad_norm_preclip_review")
            pstd = float(telemetry["policy_std_mean"])
            if pstd < 0.05 or pstd > 1.0:
                hard.append("policy_std_hard")
            if pstd < 0.20 or pstd > 0.50:
                review.append("policy_std_review")
            ent = float(telemetry["entropy_mean"])
            if ent < 1.0 or ent > 6.0:
                hard.append("entropy_hard")
            if ent < 2.5 or ent > 4.0:
                review.append("entropy_review")
            vloss = float(telemetry["value_loss_mean"])
            if vloss > 10000.0 or (vloss > 10000.0 and self.prev_value_loss is not None):
                hard.append("value_loss_hard")
            if vloss > 2000.0:
                review.append("value_loss_review")
            if abs(float(telemetry["surrogate_loss_mean"])) > 0.5:
                review.append("surrogate_abs_review")
            if float(telemetry["actor_obs_normalizer_count"]) != int(iteration) * int(self.env.num_envs) * num_steps or \
               float(telemetry["critic_obs_normalizer_count"]) != int(iteration) * int(self.env.num_envs) * num_steps:
                review.append("normalizer_count_mismatch")
            for nm in ("actor", "critic"):
                nd = telemetry["normalizers"][nm]
                if nd.get("numeric_anomaly"):
                    hard.append(f"normalizer_numeric_anomaly_{nm}")
                if nd.get("min_std_nonphase") is not None and nd["min_std_nonphase"] < 1e-4:
                    review.append(f"normalizer_min_std_nonphase_{nm}")
            srate = float(term_obs["safety_termination_rate_per_env_step"])
            catastrophic_reasons = ("nonfinite_state", "non_foot_body_ground_contact", "self_collision", "physical_joint_limit_violation")
            cat_count = sum(float(term_obs["termination_reason_counts"].get(k, 0.0)) for k in catastrophic_reasons)
            if srate > 0.10:
                hard.append("safety_termination_rate_gt_10pct")
            if srate > 0.05 or cat_count > 0:
                review.append("safety_termination_review")
            if cat_count > 0 and self.prev_catastrophic:
                hard.append("catastrophic_safety_repeated")
            if reward_total is not None and (not math.isfinite(reward_total)):
                hard.append("reward_total_nonfinite")
            if self.alg.optimizer_step_calls != iteration * int(self.config["algorithm"]["num_learning_epochs"]) * int(self.config["algorithm"]["num_mini_batches"]):
                review.append("optimizer_step_count_unexpected")
            # checkpoint saved after update if interval
            if self.hard_stop_reasons:
                row["hard_stop_reason_this_iter"] = ";".join(self.hard_stop_reasons + hard)
                self.review_flags_history.append({"iteration": iteration, "hard": hard, "review": review})
                self.iteration_metrics.append(row)
                self.reward_rows.append({"iteration": iteration, "reward_total_mean": reward_total, **{f"reward_{k}_mean": reward_means[k] for k in REWARD_COMPONENTS}})
                break
            if hard:
                self.hard_stop_reasons.extend(hard)
                row["hard_stop_reason_this_iter"] = ";".join(hard)
            if review:
                row["review_flags_this_iter"] = ";".join(review)
            self.review_flags_history.append({"iteration": iteration, "hard": hard, "review": review})
            self.iteration_metrics.append(row)
            self.reward_rows.append({"iteration": iteration, "reward_total_mean": reward_total, **{f"reward_{k}_mean": reward_means[k] for k in REWARD_COMPONENTS}})
            self.prev_kl_mean = kl_mean
            self.prev_value_loss = vloss
            self.prev_catastrophic = cat_count > 0
            # Save checkpoint each interval/final
            if save_interval > 0 and (iteration % save_interval == 0 or iteration == n_iter):
                try:
                    self._save_checkpoint(self.run_dir / "checkpoints" / f"model_{iteration}.pt", iteration, tag=f"iter_{iteration}")
                except Exception as exc:
                    self.hard_stop_reasons.append(f"checkpoint_save_failed: {repr(exc)}")
                    break
            print(f"ITER {iteration} reward={reward_total:.4f} load={reward_means['load']:.4f} kl={kl_mean:.5f}/{kl_max:.5f} "
                  f"gpre={gpre:.3f} std={pstd:.4f} vloss={vloss:.2f} safe_rate={srate:.5f} "
                  f"ppo_updates={self.alg.ppo_update_calls} opt_steps={self.alg.optimizer_step_calls} "
                  f"review={review} hard={hard}", flush=True)
            if hard or self.hard_stop_reasons:
                break
        # Finalize
        total_time = time.time() - t_start
        hard_stop = bool(self.hard_stop_reasons)
        stop_payload = {
            "hard_stop": hard_stop,
            "reasons": self.hard_stop_reasons,
            "completed_iterations": completed_iterations,
            "ppo_update_calls": int(self.alg.ppo_update_calls),
            "optimizer_step_calls": int(self.alg.optimizer_step_calls),
        }
        if hard_stop:
            (self.run_dir / "STOP_REASON.json").write_text(json.dumps(stop_payload, indent=2, ensure_ascii=False))
        # Always save final checkpoint if not already saved (unless failure during save)? Do not save if hard stop? save best/stop separately
        final_ckpt = None
        if not hard_stop:
            p = self.run_dir / "checkpoints" / f"model_{completed_iterations}.pt"
            if not p.exists():
                try:
                    self._save_checkpoint(p, completed_iterations, tag="final")
                except Exception as exc:
                    self.hard_stop_reasons.append(f"final_checkpoint_save_failed: {repr(exc)}")
                    hard_stop = True
                    stop_payload["hard_stop"] = True
                    stop_payload["reasons"] = self.hard_stop_reasons
                    (self.run_dir / "STOP_REASON.json").write_text(json.dumps(stop_payload, indent=2, ensure_ascii=False))
            final_ckpt = p if p.exists() else None
        # write CSV deliverables in run dir
        if self.iteration_metrics:
            keys = list(self.iteration_metrics[0].keys())
            for r in self.iteration_metrics[1:]:
                keys += [k for k in r.keys() if k not in keys]
            with open(self.run_dir / "training_metrics.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader(); w.writerows(self.iteration_metrics)
        if self.reward_rows:
            keys = list(self.reward_rows[0].keys())
            with open(self.run_dir / "reward_components.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader(); w.writerows(self.reward_rows)
        final_actor_sha = state_dict_sha(self.actor)
        final_critic_sha = state_dict_sha(self.critic)
        final_opt_sha = optimizer_state_sha(self.alg.optimizer)
        summary = {
            "gate": "Gate 4.2C real PPO smoke",
            "run_dir": str(self.run_dir),
            "status": "completed" if (not hard_stop and completed_iterations == n_iter) else "stopped_or_failed",
            "hard_stop": hard_stop,
            "hard_stop_reasons": self.hard_stop_reasons,
            "completed_iterations": completed_iterations,
            "max_iterations": n_iter,
            "ppo_update_calls": int(self.alg.ppo_update_calls),
            "optimizer_step_calls": int(self.alg.optimizer_step_calls),
            "expected_optimizer_step_calls_at_max": n_iter * int(self.config["algorithm"]["num_learning_epochs"]) * int(self.config["algorithm"]["num_mini_batches"]),
            "actor_params_changed": bool(final_actor_sha != self.initial_actor_sha),
            "critic_params_changed": bool(final_critic_sha != self.initial_critic_sha),
            "optimizer_state_changed": bool(final_opt_sha != self.initial_optimizer_sha),
            "actor_state_sha256_initial": self.initial_actor_sha,
            "actor_state_sha256_final": final_actor_sha,
            "critic_state_sha256_initial": self.initial_critic_sha,
            "critic_state_sha256_final": final_critic_sha,
            "optimizer_state_sha256_initial": self.initial_optimizer_sha,
            "optimizer_state_sha256_final": final_opt_sha,
            "checkpoints": self.checkpoints,
            "final_checkpoint": str(final_ckpt) if final_ckpt is not None else None,
            "final_checkpoint_sha256": sha_file(final_ckpt) if final_ckpt is not None else None,
            "review_flags_history": self.review_flags_history,
            "training_metrics_csv": str(self.run_dir / "training_metrics.csv"),
            "reward_components_csv": str(self.run_dir / "reward_components.csv"),
            "telemetry_csv": str(self.run_dir / "telemetry/metrics_telemetry_iteration.csv"),
            "normalizer_dims_csv": str(self.run_dir / "telemetry/normalizer_dims.csv"),
            "total_time_s": float(total_time),
            "cpu_process_peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
            "gpu_peak_allocated_mib": float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else None,
            "gpu_peak_reserved_mib": float(torch.cuda.max_memory_reserved() / (1024 ** 2)) if torch.cuda.is_available() else None,
            "eval_seeds": list(self.config.get("eval_seeds", [0, 1, 2])),
            "training_seed": self.seed,
            "telemetry_required_fields": list(REQUIRED_TELEMETRY),
        }
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        try:
            self.recorder.close()
        except Exception:
            pass
        try:
            self.writer.close() if self.writer is not None else None
        except Exception:
            pass
        try:
            self.env.close()
        except Exception:
            pass
        return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    cfg = load_config(Path(args.config))
    if cfg.get("stage") == "stage1_DO_NOT_EXECUTE_WITHOUT_APPROVAL":
        raise SystemExit("Stage1 config must NOT be executed in Gate4.2C")
    if int(cfg["max_iterations"]) != 5:
        raise SystemExit("Gate4.2C trainer is restricted to max_iterations=5 smoke; refusing other budgets")
    if int(cfg["num_envs"]) != 64 or int(cfg["training_seed"]) != 2001:
        raise SystemExit("Gate4.2C smoke requires num_envs=64 and training_seed=2001")
    trainer = SmokeTrainer(cfg, Path(args.run_dir))
    summary = trainer.train()
    print("GATE42C_TRAIN_SUMMARY", json.dumps({k: summary[k] for k in ("status", "completed_iterations", "ppo_update_calls", "optimizer_step_calls", "actor_params_changed", "critic_params_changed", "final_checkpoint")}, ensure_ascii=False))
    if summary["status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
