#!/usr/bin/env python3
"""Stage 1.2 checkpoint completeness / hard-stop save / restore verification.

New format version: "stage1_2_v1" (a strict superset of Gate4.2C gate42c_v1).
Existing historical checkpoints (Stage1 model_0.pt, Gate4.2C model_5.pt,
Stage1.1 manifest assets) are NEVER overwritten: every save refuses an existing
path, and hard-stop saves allocate a fresh unique filename.

What is saved:
  - actor_state_dict / critic_state_dict (includes obs_normalizer._mean/_var/
    _std/count buffers inside the state dicts, exactly as rsl_rl 5.0.1 stores them)
  - optimizer_state_dict (param_groups including lr + Adam state)
  - explicit adaptive_lr_state (current learning_rate scalar, optimizer
    param-group lrs, schedule/desired_kl, rules, and per-minibatch history when
    diagnostics tracking was enabled; history is marked UNAVAILABLE if it was
    not tracked -> never fabricated)
  - ppo_state (PPO scalars, learning_rate, last telemetry scalars, visited
    phases, counters)
  - training iteration (iter, tag, update_counts), RNG states (python, numpy,
    torch_cpu, torch_cuda if available)
  - rollout_state metadata explicitly reports UNAVAILABLE for serialized
    rollout storage tensors and exact environment state (stock PPO.update()
    clears storage; exact mid-episode environment resume is NOT supported)
  - probe_obs / probe_actor_output when supplied (or computed from probe_obs)

What cannot be restored (reported honestly):
  - rollout storage contents / in-flight rollout buffers (not serialized)
  - exact MuJoCo/physics/environment state and episode internal controller state
  - historical checkpoints have no explicit adaptive_lr_state or ppo_state
    (stock PPO.load only restores optimizer param_groups, not alg.learning_rate)
  - adaptive LR history for legacy checkpoints is UNAVAILABLE.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

UNAVAILABLE = "UNAVAILABLE"
CHECKPOINT_FORMAT_VERSION = "stage1_2_v1"


def sha_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def capture_rng_state() -> dict[str, Any]:
    """Capture Python/NumPy/Torch CPU/CUDA RNG states (clones, no mutation)."""
    st: dict[str, Any] = {
        "python_random": random.getstate(),
        "numpy_random": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        st["torch_cuda"] = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return st


def restore_rng_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """Restore RNG states; raises if required keys are missing/corrupt."""
    if not isinstance(state, Mapping):
        raise TypeError("rng_state must be a mapping")
    out: dict[str, Any] = {}
    if "python_random" not in state or "numpy_random" not in state or "torch_cpu" not in state:
        raise KeyError("rng_state missing python_random/numpy_random/torch_cpu")
    random.setstate(state["python_random"])
    out["python_random"] = True
    np_state = state["numpy_random"]
    np.random.set_state(np_state)
    out["numpy_random"] = True
    torch.set_rng_state(state["torch_cpu"].cpu())
    out["torch_cpu"] = True
    if "torch_cuda" in state:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains torch_cuda RNG state but CUDA is unavailable")
        cuda_states = state["torch_cuda"]
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError(
                f"torch_cuda RNG device count mismatch: saved {len(cuda_states)} vs current {torch.cuda.device_count()}"
            )
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])
        out["torch_cuda"] = True
    return out


def _tensor_equal(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        return bool(torch.equal(a.detach().cpu(), b.detach().cpu()))
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(a, b))
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_tensor_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_tensor_equal(a[k], b[k]) for k in a)
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return False
    return a == b


def rng_states_equal(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    if not isinstance(a, Mapping) or not isinstance(b, Mapping):
        return False
    if set(a.keys()) != set(b.keys()):
        return False
    return all(_tensor_equal(a[k], b[k]) for k in a)


def state_dicts_equal(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    if set(a.keys()) != set(b.keys()):
        return False
    return all(_tensor_equal(a[k], b[k]) for k in a)


def optimizer_state_dicts_equal(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Compare torch optimizer state_dicts including param_groups and tensors.

    Torch optimizers key `state` by integer parameter ids; we compare keys by
    string form so numpy/python int keys compare consistently.
    """
    if set(a.keys()) != set(b.keys()):
        return False
    if not _tensor_equal(a.get("param_groups"), b.get("param_groups")):
        return False
    sa = {str(k): v for k, v in a.get("state", {}).items()}
    sb = {str(k): v for k, v in b.get("state", {}).items()}
    if set(sa.keys()) != set(sb.keys()):
        return False
    for k in sa:
        va, vb = sa[k], sb[k]
        if set(va.keys()) != set(vb.keys()):
            return False
        for sk in va:
            if not _tensor_equal(va[sk], vb[sk]):
                return False
    return True


def normalizer_keys_in_state_dict(state_dict: Mapping[str, Any]) -> list[str]:
    return sorted(k for k in state_dict.keys() if "obs_normalizer" in k)


def _normalizer_report(loaded: Mapping[str, Any], alg: Any) -> dict[str, Any]:
    rep: dict[str, Any] = {}
    ok_all = True
    for name in ("actor", "critic"):
        key = f"{name}_state_dict"
        sd_saved = loaded.get(key, {})
        module = getattr(alg, name, None)
        sd_cur = module.state_dict() if module is not None else {}
        keys_saved = normalizer_keys_in_state_dict(sd_saved)
        keys_cur = normalizer_keys_in_state_dict(sd_cur)
        present = bool(keys_saved) and all(k in sd_cur for k in keys_saved)
        exact = present and all(_tensor_equal(sd_saved[k], sd_cur[k]) for k in keys_saved)
        count = None
        ck = f"{name}_state_dict"
        ckey = "obs_normalizer.count"
        if ckey in sd_saved:
            v = sd_saved[ckey]
            try:
                count = int(v.item())
            except Exception:
                count = None
        rep[name] = {
            "normalizer_keys_saved": keys_saved,
            "normalizer_keys_current": keys_cur,
            "present": bool(present),
            "exact": bool(exact),
            "count": count,
            "keys_equal_set": bool(keys_saved == keys_cur),
        }
        ok_all &= bool(exact)
    rep["all_exact"] = bool(ok_all)
    return rep


def _last_telemetry_scalars(alg: Any) -> dict[str, Any]:
    tel = getattr(alg, "last_telemetry", None)
    if not isinstance(tel, Mapping):
        return {"status": "UNAVAILABLE", "reason": "last_telemetry_not_present"}
    out: dict[str, Any] = {}
    for k, v in tel.items():
        if isinstance(v, bool):
            out[str(k)] = bool(v)
        elif isinstance(v, (int, float, np.integer, np.floating)):
            f = float(v)
            out[str(k)] = f if math.isfinite(f) else "nan"
        elif isinstance(v, str):
            out[str(k)] = v
    return out


def build_adaptive_lr_state(
    alg: Any,
    *,
    history: Sequence[Mapping[str, Any]] | None = None,
    last_kl_mean: float | None = None,
    last_action: str | None = None,
) -> dict[str, Any]:
    """Build explicit adaptive LR state; never fabricates missing history."""
    lr = float(getattr(alg, "learning_rate"))
    opt = getattr(alg, "optimizer", None)
    group_lrs: list[float] = []
    if opt is not None and hasattr(opt, "param_groups"):
        group_lrs = [float(pg.get("lr", float("nan"))) for pg in opt.param_groups]
    matches = bool(group_lrs) and all(abs(x - lr) <= 1e-15 for x in group_lrs)
    tracking = getattr(alg, "adaptive_lr_history_tracking", None)
    hist_src = history
    history_available = True
    history_reason = None
    if hist_src is None:
        hist_attr = getattr(alg, "adaptive_lr_history", None)
        if hist_attr is None or tracking is False or tracking is None:
            history_available = False
            history_reason = "adaptive_lr_history_not_tracked_or_not_recorded"
            hist_out: Any = UNAVAILABLE
        else:
            hist_src = hist_attr
            hist_out = [copy.deepcopy(dict(x)) for x in hist_src]
    else:
        hist_out = [copy.deepcopy(dict(x)) for x in hist_src]
    if history_available:
        if last_kl_mean is None and len(hist_out) > 0:
            last_kl_mean = hist_out[-1].get("kl_mean")
        if last_action is None and len(hist_out) > 0:
            last_action = hist_out[-1].get("action")
    desired_kl = getattr(alg, "desired_kl", None)
    schedule = getattr(alg, "schedule", None)
    rules = {
        "min_lr": 1e-5,
        "max_lr": 1e-2,
        "factor": 1.5,
        "kl_decrease_threshold": (float(desired_kl) * 2.0) if desired_kl is not None else None,
        "kl_increase_threshold": (float(desired_kl) * 0.5) if desired_kl is not None else None,
        "rule_implementation": "rsl_rl 5.0.1 PPO.update adaptive branch (no MultiStepLR/scheduler object)",
    }
    return {
        "available": True,
        "source": "rsl_rl_5.0.1_PPO_update_schedule_adaptive",
        "schedule": schedule,
        "desired_kl": None if desired_kl is None else float(desired_kl),
        "learning_rate": lr,
        "learning_rate_before_last_update": (
            None if not (history_available and len(hist_out) > 0) else hist_out[-1].get("lr_before")
        ),
        "optimizer_param_group_lrs": group_lrs,
        "optimizer_param_groups_match_scalar": matches,
        "update_state": {
            "history_available": bool(history_available),
            "history_unavailable_reason": history_reason,
            "update_count_total": len(hist_out) if history_available else UNAVAILABLE,
            "history": hist_out,
            "last_kl_mean": last_kl_mean if last_kl_mean is not None else UNAVAILABLE,
            "last_action": last_action if last_action is not None else UNAVAILABLE,
        },
        "rules": rules,
        "note": (
            "Adaptive LR is part of PPO.update() (no torch lr_scheduler). This state saves the current "
            "scalar, optimizer param-group lrs, and per-minibatch update history when diagnostics were enabled."
        ),
    }


def build_ppo_state(alg: Any, adaptive_lr_state: Mapping[str, Any]) -> dict[str, Any]:
    attrs = (
        "clip_param", "num_learning_epochs", "num_mini_batches", "value_loss_coef", "entropy_coef",
        "gamma", "lam", "max_grad_norm", "use_clipped_value_loss", "desired_kl", "schedule",
        "normalize_advantage_per_mini_batch",
    )
    scalars: dict[str, Any] = {}
    for a in attrs:
        if hasattr(alg, a):
            v = getattr(alg, a)
            scalars[a] = v if not isinstance(v, np.generic) else v.item()
    visited = getattr(alg, "visited_phases", None)
    return {
        "class": type(alg).__name__,
        "learning_rate": float(getattr(alg, "learning_rate")),
        "ppo_scalars": scalars,
        "visited_phases": sorted(visited) if isinstance(visited, (set, list, tuple)) else None,
        "counters": {
            "ppo_update_calls": int(getattr(alg, "ppo_update_calls", 0))
            if hasattr(alg, "ppo_update_calls") else UNAVAILABLE,
            "optimizer_step_calls": int(getattr(alg, "optimizer_step_calls", 0))
            if hasattr(alg, "optimizer_step_calls") else UNAVAILABLE,
        },
        "last_telemetry_scalars": _last_telemetry_scalars(alg),
        "adaptive_lr_state": copy.deepcopy(dict(adaptive_lr_state)),
        "stock_rsl_rl_load_note": (
            "stock PPO.load restores actor/critic/optimizer but does not assign alg.learning_rate from "
            "optimizer param_groups; Stage1.2 loader explicitly restores adaptive_lr_state.learning_rate."
        ),
    }


def build_rollout_state_metadata(alg: Any) -> dict[str, Any]:
    st = getattr(alg, "storage", None)
    return {
        "saved": False,
        "status": UNAVAILABLE,
        "reason": (
            "rollout storage contents are not serialized; stock PPO.update() clears storage at each "
            "iteration boundary and exact MuJoCo/environment/episode-controller state is not saved. "
            "Resume can restore params/optimizer/normalizer/adaptive LR/RNG and restart env resets, "
            "but cannot reproduce exact mid-episode physics state or in-flight rollout tensors."
        ),
        "storage_step": int(getattr(st, "step", -1)) if st is not None else None,
        "num_envs": int(getattr(st, "num_envs", -1)) if st is not None else None,
        "num_transitions_per_env": int(getattr(st, "num_transitions_per_env", -1)) if st is not None else None,
        "rollout_tensors_available": False,
    }


def _compare_probe(actor: Any, probe_obs: Mapping[str, Any], saved_out: Any, device: Any) -> float | None:
    if saved_out is None or actor is None or probe_obs is None:
        return None
    try:
        from tensordict import TensorDict
        td = TensorDict(
            {
                "actor": torch.as_tensor(probe_obs["actor"]).to(device),
                "critic": torch.as_tensor(probe_obs["critic"]).to(device),
            },
            batch_size=[int(torch.as_tensor(probe_obs["actor"]).shape[0])],
            device=device,
        )
        was_training = actor.training
        actor.eval()
        with torch.no_grad():
            out = actor(td, stochastic_output=False).detach().cpu()
        actor.train(was_training)
        target = saved_out.detach().cpu() if hasattr(saved_out, "detach") else torch.as_tensor(saved_out).cpu()
        if out.shape != target.shape:
            return None
        return float((out - target).abs().max().item())
    except Exception:
        return None


def collect_checkpoint_state(
    alg: Any,
    *,
    iteration: int,
    tag: str = "",
    config: Mapping[str, Any] | None = None,
    env_metadata: Mapping[str, Any] | None = None,
    rng_state: Mapping[str, Any] | None = None,
    probe_obs: Mapping[str, Any] | None = None,
    probe_actor_output: Any | None = None,
    hardstop: bool = False,
    hardstop_reasons: Sequence[str] | None = None,
    extra: Mapping[str, Any] | None = None,
    compute_probe_output: bool = False,
) -> dict[str, Any]:
    saved = alg.save()
    if not isinstance(saved, dict):
        raise TypeError("alg.save() must return a dict")
    for required in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
        if required not in saved:
            raise KeyError(f"alg.save() missing {required}")
    adaptive = build_adaptive_lr_state(alg)
    probe_in = None
    probe_out = probe_actor_output
    if probe_obs is not None:
        probe_in = {
            "actor": torch.as_tensor(probe_obs["actor"]).detach().cpu().clone(),
            "critic": torch.as_tensor(probe_obs["critic"]).detach().cpu().clone(),
        }
        if probe_out is None and compute_probe_output:
            actor = getattr(alg, "actor", None)
            device = getattr(alg, "device", "cpu")
            try:
                from tensordict import TensorDict
                td = TensorDict(
                    {"actor": probe_in["actor"].to(device), "critic": probe_in["critic"].to(device)},
                    batch_size=[int(probe_in["actor"].shape[0])],
                    device=device,
                )
                was_training = actor.training
                actor.eval()
                with torch.no_grad():
                    probe_out = actor(td, stochastic_output=False).detach().cpu().clone()
                actor.train(was_training)
            except Exception:
                probe_out = UNAVAILABLE
    elif probe_out is not None:
        probe_out = probe_out.detach().cpu().clone() if hasattr(probe_out, "detach") else probe_out
    saved.update({
        "iter": int(iteration),
        "tag": str(tag),
        "timestamp": datetime.now().isoformat(),
        "config": copy.deepcopy(dict(config)) if config is not None else None,
        "env_metadata": copy.deepcopy(dict(env_metadata)) if env_metadata is not None else None,
        "update_counts": {
            "ppo_update_calls": int(getattr(alg, "ppo_update_calls", 0))
            if hasattr(alg, "ppo_update_calls") else UNAVAILABLE,
            "optimizer_step_calls": int(getattr(alg, "optimizer_step_calls", 0))
            if hasattr(alg, "optimizer_step_calls") else UNAVAILABLE,
        },
        "rng_state": copy.deepcopy(dict(rng_state)) if rng_state is not None else capture_rng_state(),
        "probe_obs": probe_in,
        "probe_actor_output": probe_out,
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "adaptive_lr_state": adaptive,
        "ppo_state": build_ppo_state(alg, adaptive),
        "rollout_state": build_rollout_state_metadata(alg),
        "hardstop": bool(hardstop),
        "hardstop_reasons": list(hardstop_reasons or []),
        "training_iteration": int(iteration),
    })
    if extra:
        saved["extra"] = copy.deepcopy(dict(extra))
    return saved


def save_checkpoint_v2(
    path: Path | str,
    alg: Any,
    *,
    iteration: int,
    tag: str = "",
    config: Mapping[str, Any] | None = None,
    env_metadata: Mapping[str, Any] | None = None,
    rng_state: Mapping[str, Any] | None = None,
    probe_obs: Mapping[str, Any] | None = None,
    probe_actor_output: Any | None = None,
    hardstop: bool = False,
    hardstop_reasons: Sequence[str] | None = None,
    extra: Mapping[str, Any] | None = None,
    compute_probe_output: bool = False,
    validate_parameters_finite: bool = True,
) -> dict[str, Any]:
    """Atomically save a Stage1.2 checkpoint; refuses to overwrite any path."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing checkpoint: {path}")
    if validate_parameters_finite:
        for name in ("actor", "critic"):
            mod = getattr(alg, name, None)
            if mod is None:
                continue
            for pname, p in mod.named_parameters():
                if not bool(torch.isfinite(p.detach()).all()):
                    raise RuntimeError(f"non-finite parameter {name}.{pname} before checkpoint save")
    path.parent.mkdir(parents=True, exist_ok=True)
    state = collect_checkpoint_state(
        alg,
        iteration=iteration,
        tag=tag,
        config=config,
        env_metadata=env_metadata,
        rng_state=rng_state,
        probe_obs=probe_obs,
        probe_actor_output=probe_actor_output,
        hardstop=hardstop,
        hardstop_reasons=hardstop_reasons,
        extra=extra,
        compute_probe_output=compute_probe_output,
    )
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(prefix=f".tmp_ckpt_{path.stem}_", suffix=".pt", dir=str(path.parent))
        os.close(fd)
        torch.save(state, tmp)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing checkpoint: {path}")
        os.replace(tmp, path)
        tmp = None
        info = {
            "path": str(path),
            "sha256": sha_file(path),
            "iter": int(iteration),
            "tag": str(tag),
            "hardstop": bool(hardstop),
            "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
            "ppo_update_calls": state["update_counts"]["ppo_update_calls"],
            "optimizer_step_calls": state["update_counts"]["optimizer_step_calls"],
            "adaptive_lr_state_present": True,
            "learning_rate": float(state["adaptive_lr_state"]["learning_rate"]),
        }
        return info
    except Exception:
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass
        raise


def make_unique_hardstop_path(checkpoints_dir: Path | str, iteration: int) -> Path:
    """Return a fresh hard-stop checkpoint path that never collides/overwrites."""
    d = Path(checkpoints_dir)
    base = f"model_hardstop_iter{int(iteration)}"
    cand = d / f"{base}.pt"
    if not cand.exists():
        return cand
    i = 1
    while True:
        cand = d / f"{base}_{i}.pt"
        if not cand.exists():
            return cand
        i += 1


def save_iteration_checkpoint(
    checkpoints_dir: Path | str,
    iteration: int,
    alg: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    d = Path(checkpoints_dir)
    path = d / f"model_{int(iteration)}.pt"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing iteration checkpoint: {path}")
    kwargs.setdefault("tag", f"iter_{int(iteration)}")
    return save_checkpoint_v2(path, alg, iteration=iteration, **kwargs)


def save_hardstop_checkpoint(
    checkpoints_dir: Path | str,
    iteration: int,
    alg: Any,
    *,
    hardstop_reasons: Sequence[str],
    **kwargs: Any,
) -> dict[str, Any]:
    d = Path(checkpoints_dir)
    path = make_unique_hardstop_path(d, iteration)
    kwargs.setdefault("tag", f"hardstop_iter{int(iteration)}")
    kwargs["hardstop"] = True
    kwargs["hardstop_reasons"] = list(hardstop_reasons)
    return save_checkpoint_v2(path, alg, iteration=iteration, **kwargs)


def load_checkpoint_v2(
    alg: Any,
    loaded: Mapping[str, Any],
    *,
    strict: bool = True,
    restore_rng: bool = True,
    require_adaptive_lr_state: bool = False,
    restore_counters: bool = True,
) -> dict[str, Any]:
    """Restore actor/critic/optimizer/normalizer + adaptive LR + RNG into alg.

    Never calls optimizer.step or performs training. Returns an explicit report;
    legacy checkpoints without adaptive_lr_state are reported honestly.
    """
    if not isinstance(loaded, Mapping):
        raise TypeError("loaded checkpoint must be a mapping")
    report: dict[str, Any] = {
        "format_version": loaded.get("checkpoint_format_version", UNAVAILABLE),
        "checkpoint_iter": loaded.get("iter", UNAVAILABLE),
        "checkpoint_tag": loaded.get("tag", UNAVAILABLE),
        "optimizer_steps_during_restore": 0,
        "ppo_updates_during_restore": 0,
    }
    load_cfg = {"actor": True, "critic": True, "optimizer": True, "iteration": False, "rnd": False}
    try:
        alg.load(dict(loaded), load_cfg, strict=strict)
    except Exception as exc:
        report["load_exception"] = repr(exc)
        raise
    # state exactness
    actor_exact = "actor_state_dict" in loaded and state_dicts_equal(
        loaded["actor_state_dict"], alg.actor.state_dict()
    )
    critic_exact = "critic_state_dict" in loaded and state_dicts_equal(
        loaded["critic_state_dict"], alg.critic.state_dict()
    )
    opt_exact = "optimizer_state_dict" in loaded and optimizer_state_dicts_equal(
        loaded["optimizer_state_dict"], alg.optimizer.state_dict()
    )
    norm = _normalizer_report(loaded, alg)
    adaptive = loaded.get("adaptive_lr_state")
    adaptive_present = isinstance(adaptive, Mapping)
    adaptive_restored = False
    adaptive_consistent = False
    adaptive_note = None
    if adaptive_present:
        saved_lr_raw = adaptive.get("learning_rate")
        if saved_lr_raw is None:
            raise ValueError("adaptive_lr_state present but has no learning_rate")
        saved_lr = float(saved_lr_raw)
        saved_group_lrs = adaptive.get("optimizer_param_group_lrs")
        if saved_group_lrs is not None:
            saved_group_lrs = [float(x) for x in saved_group_lrs]
            if any(abs(x - saved_lr) > 1e-15 for x in saved_group_lrs):
                raise ValueError(
                    "adaptive_lr_state inconsistent: learning_rate does not match optimizer_param_group_lrs"
                )
        alg.learning_rate = saved_lr
        if hasattr(alg, "optimizer") and hasattr(alg.optimizer, "param_groups"):
            if saved_group_lrs is not None and len(saved_group_lrs) != len(alg.optimizer.param_groups):
                raise ValueError("optimizer param group count differs from adaptive_lr_state")
            for i, pg in enumerate(alg.optimizer.param_groups):
                pg["lr"] = saved_lr if saved_group_lrs is None else saved_group_lrs[i]
        adaptive_restored = True
        adaptive_consistent = all(
            abs(float(pg.get("lr", float("nan"))) - float(alg.learning_rate)) <= 1e-15
            for pg in alg.optimizer.param_groups
        )
    else:
        adaptive_note = "adaptive_lr_state_missing_in_legacy_checkpoint"
        adaptive_consistent = all(
            abs(float(pg.get("lr", float("nan"))) - float(getattr(alg, "learning_rate", float("nan")))) <= 1e-15
            for pg in alg.optimizer.param_groups
        )
    # optional PPO state restore
    ppo_state = loaded.get("ppo_state")
    visited_restored = False
    if isinstance(ppo_state, Mapping) and "visited_phases" in ppo_state and hasattr(alg, "visited_phases"):
        vp = ppo_state.get("visited_phases")
        alg.visited_phases = None if vp is None else set(vp)
        visited_restored = True
    if restore_counters and "update_counts" in loaded and isinstance(loaded["update_counts"], Mapping):
        uc = loaded["update_counts"]
        if hasattr(alg, "ppo_update_calls") and isinstance(uc.get("ppo_update_calls"), (int, float)):
            alg.ppo_update_calls = int(uc["ppo_update_calls"])
        if hasattr(alg, "optimizer_step_calls") and isinstance(uc.get("optimizer_step_calls"), (int, float)):
            alg.optimizer_step_calls = int(uc["optimizer_step_calls"])
    rng_present = "rng_state" in loaded and isinstance(loaded["rng_state"], Mapping)
    rng_restored = False
    rng_exact_after_restore = False
    if restore_rng and rng_present:
        restore_rng_state(loaded["rng_state"])
        rng_restored = True
        rng_exact_after_restore = rng_states_equal(loaded["rng_state"], capture_rng_state())
    probe_diff = _compare_probe(
        getattr(alg, "actor", None), loaded.get("probe_obs"), loaded.get("probe_actor_output"),
        getattr(alg, "device", "cpu"),
    )
    report.update({
        "actor_state_exact": bool(actor_exact),
        "critic_state_exact": bool(critic_exact),
        "optimizer_state_exact": bool(opt_exact),
        "normalizer": norm,
        "normalizer_exact": bool(norm.get("all_exact")),
        "adaptive_lr_state_present": bool(adaptive_present),
        "adaptive_lr_state_missing_in_checkpoint": bool(not adaptive_present),
        "adaptive_lr_restored": bool(adaptive_restored),
        "adaptive_lr_consistent": bool(adaptive_consistent),
        "adaptive_lr_note": adaptive_note,
        "alg_learning_rate": float(getattr(alg, "learning_rate", float("nan"))),
        "optimizer_param_group_lrs": [
            float(pg.get("lr", float("nan"))) for pg in alg.optimizer.param_groups
        ] if hasattr(alg, "optimizer") else [],
        "visited_phases_restored": bool(visited_restored),
        "rng_state_present": bool(rng_present),
        "rng_restored": bool(rng_restored),
        "rng_state_exact_after_restore": bool(rng_exact_after_restore),
        "probe_actor_output_max_abs_diff": probe_diff,
        "probe_actor_output_match": None if probe_diff is None else bool(probe_diff <= 1e-7),
        "rollout_state_saved": bool(
            isinstance(loaded.get("rollout_state"), Mapping)
            and loaded["rollout_state"].get("saved", False)
        ),
        "rollout_state": loaded.get("rollout_state", {"saved": False, "status": UNAVAILABLE,
                                                        "reason": "rollout_state_missing_in_legacy_checkpoint"}),
        "unavailable_fields": {
            "rollout_storage_contents": "not_serialized_at_iteration_boundary",
            "exact_environment_physics_state": "not_saved",
        },
    })
    if not adaptive_present and adaptive_note:
        report["unavailable_fields"]["adaptive_lr_state"] = adaptive_note
    restore_ok = bool(
        actor_exact and critic_exact and opt_exact and norm.get("all_exact")
        and (adaptive_restored if adaptive_present else (not require_adaptive_lr_state))
        and (rng_restored and rng_exact_after_restore if restore_rng else True)
        and (probe_diff is None or probe_diff <= 1e-7)
    )
    report["restore_ok"] = restore_ok
    return report


def load_checkpoint_file_v2(path: Path | str, alg: Any, **kwargs: Any) -> dict[str, Any]:
    loaded = torch.load(Path(path), map_location="cpu", weights_only=False)
    report = load_checkpoint_v2(alg, loaded, **kwargs)
    report["checkpoint_path"] = str(Path(path))
    report["checkpoint_sha256"] = sha_file(path)
    return report


def inspect_checkpoint(path: Path | str) -> dict[str, Any]:
    """Read-only checkpoint content audit; never modifies the file or trains."""
    p = Path(path)
    loaded = torch.load(p, map_location="cpu", weights_only=False)
    keys = list(loaded.keys())
    adaptive = loaded.get("adaptive_lr_state")
    ppo_state = loaded.get("ppo_state")
    opt_sd = loaded.get("optimizer_state_dict", {})
    opt_groups = opt_sd.get("param_groups", []) if isinstance(opt_sd, Mapping) else []
    group_lrs = [float(g.get("lr")) for g in opt_groups if isinstance(g, Mapping) and "lr" in g]
    config = loaded.get("config")
    cfg_lr = None
    if isinstance(config, Mapping):
        alg_cfg = config.get("algorithm", config)
        if isinstance(alg_cfg, Mapping) and "learning_rate" in alg_cfg:
            cfg_lr = float(alg_cfg["learning_rate"])
    actor_sd = loaded.get("actor_state_dict", {})
    critic_sd = loaded.get("critic_state_dict", {})
    norm_actor = normalizer_keys_in_state_dict(actor_sd)
    norm_critic = normalizer_keys_in_state_dict(critic_sd)
    norm_counts = {}
    for name, sd in (("actor", actor_sd), ("critic", critic_sd)):
        if "obs_normalizer.count" in sd:
            try:
                norm_counts[name] = int(sd["obs_normalizer.count"].item())
            except Exception:
                norm_counts[name] = None
        else:
            norm_counts[name] = None
    rng = loaded.get("rng_state", {})
    opt_state = opt_sd.get("state", {}) if isinstance(opt_sd, Mapping) else {}
    out = {
        "path": str(p),
        "sha256": sha_file(p),
        "size_bytes": p.stat().st_size,
        "keys": keys,
        "checkpoint_format_version": loaded.get("checkpoint_format_version", UNAVAILABLE),
        "iter": loaded.get("iter", UNAVAILABLE),
        "tag": loaded.get("tag", UNAVAILABLE),
        "timestamp": loaded.get("timestamp", UNAVAILABLE),
        "hardstop": loaded.get("hardstop", False),
        "hardstop_reasons": loaded.get("hardstop_reasons", []),
        "components": {
            "actor_state_dict": "actor_state_dict" in loaded,
            "critic_state_dict": "critic_state_dict" in loaded,
            "optimizer_state_dict": "optimizer_state_dict" in loaded,
            "scheduler_or_adaptive_lr": bool("adaptive_lr_state" in loaded) or bool(
                any("scheduler" in str(k).lower() for k in keys)
            ),
            "adaptive_lr_state": "adaptive_lr_state" in loaded,
            "explicit_learning_rate_field": bool(
                "learning_rate" in loaded
                or (isinstance(adaptive, Mapping) and "learning_rate" in adaptive)
                or (isinstance(ppo_state, Mapping) and "learning_rate" in ppo_state)
            ),
            "scheduler_state": bool(any("scheduler" in str(k).lower() for k in keys)),
            "observation_normalizer": bool(norm_actor and norm_critic),
            "observation_normalizer_keys_actor": norm_actor,
            "observation_normalizer_keys_critic": norm_critic,
            "observation_normalizer_count_actor": norm_counts["actor"],
            "observation_normalizer_count_critic": norm_counts["critic"],
            "rollout_training_iteration": "iter" in loaded or "training_iteration" in loaded,
            "rng_states": bool(rng),
            "rng_state_keys": sorted(rng.keys()) if isinstance(rng, Mapping) else [],
            "ppo_state": bool("ppo_state" in loaded),
            "probe_obs_and_output": bool("probe_obs" in loaded and "probe_actor_output" in loaded),
            "rollout_state_saved": bool(
                isinstance(loaded.get("rollout_state"), Mapping)
                and loaded["rollout_state"].get("saved", False)
            ),
            "rollout_state_metadata": loaded.get("rollout_state", UNAVAILABLE),
            "update_counts": loaded.get("update_counts", UNAVAILABLE),
        },
        "optimizer": {
            "param_group_count": len(opt_groups),
            "param_group_lrs": group_lrs,
            "state_nonempty_param_count": len(opt_state) if isinstance(opt_state, Mapping) else None,
            "state_dict_present": "optimizer_state_dict" in loaded,
        },
        "config_initial_learning_rate": cfg_lr,
        "optimizer_lr_differs_from_config_initial_lr": (
            None if cfg_lr is None or not group_lrs else any(abs(x - cfg_lr) > 1e-15 for x in group_lrs)
        ),
        "adaptive_lr_state_summary": (
            {
                "learning_rate": adaptive.get("learning_rate"),
                "optimizer_param_group_lrs": adaptive.get("optimizer_param_group_lrs"),
                "optimizer_param_groups_match_scalar": adaptive.get("optimizer_param_groups_match_scalar"),
                "history_available": adaptive.get("update_state", {}).get("history_available"),
                "update_count_total": adaptive.get("update_state", {}).get("update_count_total"),
            }
            if isinstance(adaptive, Mapping) else UNAVAILABLE
        ),
        "ppo_state_summary": (
            {
                "class": ppo_state.get("class"),
                "learning_rate": ppo_state.get("learning_rate"),
                "counters": ppo_state.get("counters"),
            }
            if isinstance(ppo_state, Mapping) else UNAVAILABLE
        ),
        "missing_for_full_resume": [
            "rollout_storage_contents (not serialized; stock PPO.update clears storage)",
            "exact_environment_physics_state (not saved)",
        ] + ([] if isinstance(adaptive, Mapping) else ["explicit adaptive_lr_state (legacy checkpoint lacks it)"]),
    }
    return out


__all__ = [
    "UNAVAILABLE", "CHECKPOINT_FORMAT_VERSION", "sha_file", "capture_rng_state", "restore_rng_state",
    "rng_states_equal", "state_dicts_equal", "optimizer_state_dicts_equal",
    "build_adaptive_lr_state", "build_ppo_state", "build_rollout_state_metadata",
    "collect_checkpoint_state", "save_checkpoint_v2", "make_unique_hardstop_path",
    "save_iteration_checkpoint", "save_hardstop_checkpoint", "load_checkpoint_v2",
    "load_checkpoint_file_v2", "inspect_checkpoint",
]
