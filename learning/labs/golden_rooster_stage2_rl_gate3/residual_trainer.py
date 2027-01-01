#!/usr/bin/env python3
"""Gate 3 independent Residual PPO minimal trainer built on audited rsl_rl 5.0.1.

Uses rsl_rl.models.MLPModel, rsl_rl.storage.RolloutStorage and
rsl_rl.algorithms.PPO directly (does not modify or subclass official WonderDuck
runner). Saves optimizer / policy / normalizer (inside model state dicts) /
iteration / RNG state / config and supports exact resume. No official runner or
frozen file changes.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import os
import random
import resource
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

import gate3_common as GC
from residual_vec_env import ResidualVectorEnv

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover
    SummaryWriter = None


class _ResourceSampler:
    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self.samples: list[tuple[float, float]] = []  # (gpu util %, gpu mem used MiB)
        self._stop = threading.Event()
        self._thread = None

    def _sample_loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                ).decode().strip().splitlines()[0]
                util, mem = [float(x.strip()) for x in out.split(",")[:2]]
                self.samples.append((util, mem))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _jsonable(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _check_finite(obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor):
    for key, t in obs.items():
        if not bool(torch.isfinite(t).all()):
            raise ValueError(f"non-finite observation group {key} detected; stopping smoke/training")
    if not bool(torch.isfinite(rewards).all()):
        raise ValueError("non-finite rewards detected; stopping")
    if not bool(torch.isfinite(dones.float()).all()):
        raise ValueError("non-finite dones detected; stopping")


class ResidualPPOTrainer:
    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        device: str = "cuda:0",
        run_dir: Path | str | None = None,
        run_id: str | None = None,
        create_run_dir: bool = True,
        env: ResidualVectorEnv | None = None,
        ref=None,
        args=None,
        enable_tensorboard: bool = True,
        resource_monitor: bool = True,
    ):
        self.config = copy.deepcopy(GC.PPO_DEFAULT_CONFIG if config is None else config)
        self.device = device
        self.seed = int(self.config["seed"])
        # explicit seeding before env/model construction
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        if run_id is None:
            run_id = f"gate3_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self.seed}"
        self.run_id = str(run_id)
        if run_dir is None:
            run_dir = GC.HERE / "runs" / self.run_id
        self.run_dir = Path(run_dir)
        if create_run_dir:
            self.run_dir.mkdir(parents=True, exist_ok=False)
        else:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir = self.run_dir
        self.log_dir = self.run_dir / "logs"
        self.log_dir.mkdir(exist_ok=True)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(exist_ok=True)

        config_path = self.run_dir / "config.json"
        if not config_path.exists():
            config_path.write_text(json.dumps(_jsonable(self.config), indent=2, ensure_ascii=False))

        # Environment: explicit num_envs, never auto-derived.
        if env is None:
            self.env = ResidualVectorEnv(
                num_envs=int(self.config["num_envs"]),
                seed=self.seed,
                device=device,
                cfg=self.config,
                ref=ref,
                args=args,
                run_dir=None,
            )
        else:
            self.env = env
        if int(self.config["num_envs"]) != int(self.env.num_envs):
            raise ValueError("config num_envs must equal env.num_envs (explicit num_envs required)")

        obs = self.env.get_observations()
        self.actor, self.critic = GC.build_actor_critic(obs, self.config, device)
        self.obs_groups = {"actor": ["actor"], "critic": ["critic"]}
        self.storage = RolloutStorage(
            "rl", self.env.num_envs, int(self.config["num_steps_per_env"]), obs, [self.env.num_actions], device
        )
        ac = self.config["algorithm"]
        self.alg = PPO(
            self.actor,
            self.critic,
            self.storage,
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
            device=device,
            rnd_cfg=None,
            symmetry_cfg=None,
            multi_gpu_cfg=None,
        )
        # Ensure audited architecture/dims.
        self.audit = {
            "rsl_rl_version": "5.0.1",
            "actor_obs_dim": int(obs["actor"].shape[-1]),
            "critic_obs_dim": int(obs["critic"].shape[-1]),
            "action_dim": int(self.env.num_actions),
            "num_envs": int(self.env.num_envs),
            "seed": self.seed,
            "actor_hidden_dims": list(self.actor.mlp[0].weight.shape[0:1]) and list(self.config["actor"]["hidden_dims"]),
            "critic_hidden_dims": list(self.config["critic"]["hidden_dims"]),
            "actor_obs_normalization": bool(self.actor.obs_normalization),
            "critic_obs_normalization": bool(self.critic.obs_normalization),
            "initial_std": float(self.actor.distribution.std_param.mean().item()) if hasattr(self.actor, "distribution") and hasattr(self.actor.distribution, "std_param") else None,
            "action_clip": float(self.env.action_clip),
            "residual_scale_rad": float(self.config.get("residual_scale_rad", 0.01)),
            "device": str(device),
        }
        if self.audit["actor_obs_dim"] != 59 or self.audit["critic_obs_dim"] != 78 or self.audit["action_dim"] != 14:
            raise RuntimeError(f"Gate3 contract mismatch: {self.audit}")
        self.current_iteration = 0  # number of completed PPO updates
        self.global_env_steps = 0
        self.total_collect_time = 0.0
        self.total_update_time = 0.0
        self.iteration_history: list[dict[str, Any]] = []
        self._resource_monitor_enabled = bool(resource_monitor)
        self._sampler = _ResourceSampler() if resource_monitor else None
        self._run_start = None
        self._peak_gpu_alloc = 0
        self._peak_gpu_reserved = 0
        self._step_csv_path = self.log_dir / "metrics_step.csv"
        self._episode_csv_path = self.log_dir / "metrics_episode.csv"
        self._iteration_csv_path = self.log_dir / "metrics_iteration.csv"
        self._step_fields = None
        self._episode_fields = None
        self._iteration_fields = None
        self.writer = None
        if enable_tensorboard and SummaryWriter is not None:
            self.writer = SummaryWriter(log_dir=str(self.log_dir / "tb"))
        self._write_run_meta()

    def _write_run_meta(self):
        meta = {
            "run_id": self.run_id,
            "timestamp_start": datetime.now().isoformat(),
            "gate3_config": _jsonable(self.config),
            "env_metadata": _jsonable(getattr(self.env, "env_metadata", {})),
            "trainer_audit": _jsonable(self.audit),
            "gate1_gate2_verification": GC.verify_gate1_gate2(),
            "sha256": {
                "residual_vec_env.py": GC.sha256_file(GC.HERE / "residual_vec_env.py"),
                "residual_trainer.py": GC.sha256_file(GC.HERE / "residual_trainer.py"),
                "gate3_common.py": GC.sha256_file(GC.HERE / "gate3_common.py"),
                "wonderduck.json": GC.sha256_file(GC.BAM_CALIBRATION),
            },
            "stop_conditions": {
                "smoke_only": True,
                "max_envs": 64,
                "official_pilot_256_started": False,
                "512_started": False,
                "large_training_started": False,
                "phase2_started": False,
                "real_robot_started": False,
            },
        }
        (self.run_dir / "run_meta.json").write_text(json.dumps(_jsonable(meta), indent=2, ensure_ascii=False))

    def _append_csv(self, path: Path, row: dict[str, Any], fields_cache_name: str):
        fields = getattr(self, fields_cache_name)
        if fields is None:
            fields = list(row.keys())
            setattr(self, fields_cache_name, fields)
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerow(row)
                f.flush()
        else:
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writerow(row)
                f.flush()

    def _write_step(self, row: dict[str, Any]):
        self._append_csv(self._step_csv_path, _jsonable(row), "_step_fields")

    def _write_episode(self, row: dict[str, Any]):
        self._append_csv(self._episode_csv_path, _jsonable(row), "_episode_fields")

    def _write_iteration(self, row: dict[str, Any]):
        self._append_csv(self._iteration_csv_path, _jsonable(row), "_iteration_fields")

    # ---------------- checkpoint save/load ----------------
    def _rng_state(self):
        st = {
            "python_random": random.getstate(),
            "numpy_random": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            st["torch_cuda"] = torch.cuda.get_rng_state_all()
        return st

    def _restore_rng_state(self, st: dict[str, Any]):
        if "python_random" in st:
            random.setstate(st["python_random"])
        if "numpy_random" in st:
            np.random.set_state(st["numpy_random"])
        if "torch_cpu" in st:
            cpu_state = st["torch_cpu"]
            if isinstance(cpu_state, torch.Tensor):
                cpu_state = cpu_state.detach().to("cpu", dtype=torch.uint8).contiguous()
            torch.set_rng_state(cpu_state)
        if "torch_cuda" in st and torch.cuda.is_available():
            cuda_states = []
            for x in st["torch_cuda"]:
                if isinstance(x, torch.Tensor):
                    x = x.detach().to("cpu", dtype=torch.uint8).contiguous()
                cuda_states.append(x)
            torch.cuda.set_rng_state_all(cuda_states)

    def save_checkpoint(self, path: Path | str, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing checkpoint: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        saved = self.alg.save()
        saved["iter"] = int(self.current_iteration)
        saved["rng_state"] = self._rng_state()
        saved["config"] = _jsonable(self.config)
        saved["trainer_audit"] = _jsonable(self.audit)
        saved["env_metadata"] = _jsonable(getattr(self.env, "env_metadata", {}))
        saved["infos"] = {
            "gate3": True,
            "run_id": self.run_id,
            "timestamp": datetime.now().isoformat(),
            "extra": _jsonable(extra or {}),
        }
        torch.save(saved, path)
        return {
            "path": str(path),
            "sha256": GC.sha256_file(path),
            "iter": int(self.current_iteration),
            "has_optimizer": "optimizer_state_dict" in saved,
            "has_actor_normalizer": any("obs_normalizer" in k for k in saved["actor_state_dict"].keys()),
            "has_critic_normalizer": any("obs_normalizer" in k for k in saved["critic_state_dict"].keys()),
            "rng_state_keys": sorted(saved["rng_state"].keys()),
        }

    def load_checkpoint(self, path: Path | str | dict[str, Any], *, strict: bool = True) -> dict[str, Any]:
        if isinstance(path, dict):
            loaded = path
            path_str = "<dict>"
        else:
            path = Path(path)
            loaded = torch.load(path, weights_only=False, map_location=self.device)
            path_str = str(path)
        load_cfg = {"actor": True, "critic": True, "optimizer": True, "iteration": True, "rnd": False}
        self.alg.load(loaded, load_cfg, strict=strict)
        self.current_iteration = int(loaded["iter"])
        if "rng_state" in loaded:
            self._restore_rng_state(loaded["rng_state"])
        return {
            "path": path_str,
            "iter": int(int(loaded["iter"])),
            "rng_restored": "rng_state" in loaded,
        }

    # ---------------- training loop ----------------
    def train(
        self,
        num_iterations: int,
        *,
        save_interval: int | None = None,
        save_final: bool = True,
        smoke_mode: bool = False,
    ):
        if smoke_mode:
            if int(self.config["num_envs"]) != 64:
                raise ValueError("smoke mode requires exactly num_envs=64 (no auto env count)")
            if not (5 <= int(num_iterations) <= 20):
                raise ValueError("smoke mode requires 5-20 PPO iterations")
        if save_interval is None:
            save_interval = int(self.config.get("save_interval", 5))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if self._sampler is not None:
            self._sampler.start()
        self._run_start = time.time()
        start_iter = self.current_iteration
        target_iter = start_iter + int(num_iterations)
        self.alg.train_mode()
        obs = self.env.get_observations().to(self.device)
        for completed_before in range(start_iter, target_iter):
            t0 = time.time()
            step_rows = []
            episode_rows = []
            termination_counts: dict[str, float] = {}
            timeout_count = 0
            with torch.inference_mode():
                for _ in range(int(self.config["num_steps_per_env"])):
                    actions = self.alg.act(obs)
                    if not bool(torch.isfinite(actions).all()):
                        raise ValueError("non-finite action from policy; stopping immediately")
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    _check_finite(obs, rewards, dones)
                    obs, rewards, dones = obs.to(self.device), rewards.to(self.device), dones.to(self.device)
                    self.alg.process_env_step(obs, rewards, dones, extras)
                    self.global_env_steps += int(self.env.num_envs)
                    log = dict(self.env.last_step_log)
                    log["iteration"] = completed_before + 1
                    log["global_env_step"] = self.global_env_steps
                    log["reward_total_mean"] = log.get("reward_total_mean", float(rewards.mean().item()))
                    self._write_step(log)
                    step_rows.append(log)
                    if "time_outs" in extras:
                        timeout_count += int(extras["time_outs"].sum().item())
                    for ep in self.env.pop_completed_episodes():
                        ep["iteration"] = completed_before + 1
                        ep["global_env_step"] = self.global_env_steps
                        self._write_episode(ep)
                        episode_rows.append(ep)
                collect_time = time.time() - t0
                self.alg.compute_returns(obs)
            t_update = time.time()
            loss_dict = self.alg.update()
            update_time = time.time() - t_update
            self.current_iteration = completed_before + 1
            self.total_collect_time += collect_time
            self.total_update_time += update_time
            # aggregate iteration metrics
            keys = [k for k in step_rows[0].keys() if k not in ("iteration", "global_env_step", "global_step")]
            agg = {}
            for k in keys:
                vals = [float(r[k]) for r in step_rows if k in r]
                if vals:
                    agg[k] = float(np.mean(vals))
                    agg[f"{k}_max"] = float(np.max(vals))
            steps_collected = int(self.config["num_steps_per_env"]) * int(self.env.num_envs)
            iter_row = {
                "iteration": self.current_iteration,
                "iteration_index": completed_before + 1,
                "collect_time_s": collect_time,
                "update_time_s": update_time,
                "env_steps_this_iter": steps_collected,
                "env_steps_per_s": steps_collected / max(collect_time + update_time, 1e-9),
                "total_env_steps": self.global_env_steps,
                "learning_rate": float(self.alg.learning_rate),
                "action_std_mean": float(self.alg.get_policy().output_std.mean().item()),
                "timeout_count": timeout_count,
                "completed_episodes": len(episode_rows),
                "loss_value": float(loss_dict.get("value", 0.0)),
                "loss_surrogate": float(loss_dict.get("surrogate", 0.0)),
                "loss_entropy": float(loss_dict.get("entropy", 0.0)),
            }
            iter_row.update(agg)
            self._write_iteration(iter_row)
            self.iteration_history.append(iter_row)
            if self.writer is not None:
                for k, v in iter_row.items():
                    if isinstance(v, (int, float)):
                        self.writer.add_scalar(f"Iter/{k}", float(v), self.current_iteration)
                for k, v in loss_dict.items():
                    self.writer.add_scalar(f"Loss/{k}", float(v), self.current_iteration)
                    iter_row[f"loss_{k}"] = float(v)
                self.writer.flush()
            print(
                f"ITER {self.current_iteration} env_steps={steps_collected} "
                f"collect={collect_time:.3f}s update={update_time:.3f}s "
                f"steps/s={steps_collected/(collect_time+update_time):.0f} "
                f"reward={agg.get('reward_total_mean',0.0):.4f} "
                f"load={agg.get('right_load_bw_mean',0.0):.2f}% "
                f"peak={agg.get('single_step_peak',0.0):.2f}% "
                f"timeouts={timeout_count} eps={len(episode_rows)}",
                flush=True,
            )
            # save checkpoint periodically (unique paths; no overwrite)
            if save_interval > 0 and self.current_iteration % save_interval == 0:
                ckpt = self.ckpt_dir / f"model_{self.current_iteration}.pt"
                info = self.save_checkpoint(ckpt, extra={"iteration": self.current_iteration})
                print(f"CHECKPOINT {ckpt} sha={info['sha256']}", flush=True)
        if save_final:
            ckpt = self.ckpt_dir / f"model_{self.current_iteration}.pt"
            if not ckpt.exists():
                info = self.save_checkpoint(ckpt, extra={"iteration": self.current_iteration, "final": True})
                print(f"CHECKPOINT_FINAL {ckpt} sha={info['sha256']}", flush=True)
        total_time = time.time() - self._run_start
        if self._sampler is not None:
            self._sampler.stop()
        if torch.cuda.is_available():
            self._peak_gpu_alloc = int(torch.cuda.max_memory_allocated())
            self._peak_gpu_reserved = int(torch.cuda.max_memory_reserved())
        cpu_peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        util = [x[0] for x in self._sampler.samples] if self._sampler else []
        mem = [x[1] for x in self._sampler.samples] if self._sampler else []
        resources = {
            "total_time_s": total_time,
            "total_collect_time_s": self.total_collect_time,
            "total_update_time_s": self.total_update_time,
            "gpu_peak_allocated_mib": self._peak_gpu_alloc / (1024 ** 2),
            "gpu_peak_reserved_mib": self._peak_gpu_reserved / (1024 ** 2),
            "gpu_util_mean_pct": float(np.mean(util)) if util else None,
            "gpu_util_max_pct": float(np.max(util)) if util else None,
            "gpu_mem_samples_peak_mib": float(np.max(mem)) if mem else None,
            "gpu_sample_count": len(util),
            "cpu_process_peak_rss_mb": cpu_peak_mb,
            "total_env_steps": self.global_env_steps,
            "env_steps_per_s_overall": self.global_env_steps / max(total_time, 1e-9),
            "iterations_completed": self.current_iteration,
            "start_iteration": start_iter,
        }
        (self.run_dir / "resources.json").write_text(json.dumps(_jsonable(resources), indent=2, ensure_ascii=False))
        summary = {
            "run_id": self.run_id,
            "status": "completed",
            "start_iteration": start_iter,
            "final_iteration": self.current_iteration,
            "iterations_run": int(num_iterations),
            "audit": self.audit,
            "resources": resources,
            "last_iteration_metrics": self.iteration_history[-1] if self.iteration_history else None,
            "checkpoints": sorted(str(p.relative_to(self.run_dir)) for p in self.ckpt_dir.glob("*.pt")),
        }
        (self.run_dir / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
        if self.writer is not None:
            self.writer.close()
        return summary

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass


__all__ = ["ResidualPPOTrainer", "_ResourceSampler"]
