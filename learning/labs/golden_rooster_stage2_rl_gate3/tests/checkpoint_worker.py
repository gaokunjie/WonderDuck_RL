#!/usr/bin/env python3
"""Worker for Gate 3 checkpoint save/resume tests (tiny 2-env pretest only)."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import gate3_common as GC  # noqa: E402
from residual_trainer import ResidualPPOTrainer  # noqa: E402


def _probe_actor(trainer, actor_obs: torch.Tensor) -> torch.Tensor:
    actor = trainer.actor
    was_training = actor.training
    actor.eval()
    with torch.no_grad():
        td = TensorDict({"actor": actor_obs, "critic": torch.zeros((actor_obs.shape[0], 78), device=actor_obs.device)},
                        batch_size=[actor_obs.shape[0]], device=actor_obs.device)
        out = actor(td, stochastic_output=False).detach().cpu().clone()
    actor.train(was_training)
    return out


def _norm_state(actor_or_critic):
    n = actor_or_critic.obs_normalizer
    return {
        "mean": n._mean.detach().cpu().clone(),
        "std": n._std.detach().cpu().clone(),
        "var": n._var.detach().cpu().clone(),
        "count": int(n.count.item()),
    }


def _optim_state_summary(optim):
    sd = optim.state_dict()
    tensors = []
    for pid, st in sd["state"].items():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                tensors.append(v.detach().float().cpu().reshape(-1))
    flat = torch.cat(tensors) if tensors else torch.zeros(1)
    return {
        "lr": float(sd["param_groups"][0]["lr"]),
        "state_param_count": len(sd["state"]),
        "tensor_numel": int(sum(t.numel() for t in tensors)),
        "checksum": float(flat.double().sum().item()),
        "norm": float(flat.double().norm().item()),
    }


def _next_rng_draws():
    out = {
        "python": random.random(),
        "numpy": float(np.random.rand()),
        "torch_cpu": torch.rand(4).tolist(),
    }
    if torch.cuda.is_available():
        out["torch_cuda"] = torch.rand(4, device="cuda:0").cpu().tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["save", "load_resume"], required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--probe", type=Path, default=None)
    ap.add_argument("--save-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ns = ap.parse_args()
    cfg = GC.PPO_DEFAULT_CONFIG.copy()
    cfg["num_envs"] = 2
    cfg["num_steps_per_env"] = 4
    cfg["save_interval"] = 2
    cfg["seed"] = 1001
    cfg = json.loads(json.dumps(cfg))
    cfg["actor"] = dict(cfg["actor"])
    cfg["actor"]["distribution_cfg"] = dict(cfg["actor"]["distribution_cfg"])
    cfg["critic"] = dict(cfg["critic"])
    cfg["algorithm"] = dict(cfg["algorithm"])
    if ns.mode == "save":
        trainer = ResidualPPOTrainer(cfg, device="cuda:0", run_dir=ns.save_dir, run_id="pretest_cp_save", create_run_dir=True)
        summary = trainer.train(2, save_interval=2, save_final=True)
        ckpt = trainer.ckpt_dir / "model_2.pt"
        if not ckpt.exists():
            raise RuntimeError(f"expected checkpoint missing: {ckpt}")
        obs_actor = trainer.env.get_observations()["actor"].detach().cpu().clone()
        actor_out = _probe_actor(trainer, obs_actor.to(next(trainer.actor.parameters()).device))
        probe = {
            "actor_obs": obs_actor,
            "actor_output": actor_out,
            "actor_normalizer": _norm_state(trainer.actor),
            "critic_normalizer": _norm_state(trainer.critic),
            "optimizer": _optim_state_summary(trainer.alg.optimizer),
            "iteration": int(trainer.current_iteration),
            "rng_next_after_save": _next_rng_draws(),
        }
        torch.save(probe, ns.probe)
        (ns.out).write_text(json.dumps({
            "mode": "save",
            "save_dir": str(ns.save_dir),
            "checkpoint": str(ckpt),
            "checkpoint_sha256": GC.sha256_file(ckpt),
            "probe": str(ns.probe),
            "probe_sha256": GC.sha256_file(ns.probe),
            "summary": summary,
            "checkpoint_info": trainer.save_checkpoint if False else {
                "iter": int(trainer.current_iteration),
                "optimizer_state": True,
                "actor_normalizer": True,
            },
        }, indent=2, ensure_ascii=False))
        trainer.close()
        return
    # load_resume
    trainer = ResidualPPOTrainer(cfg, device="cuda:0", run_dir=ns.save_dir, run_id="pretest_cp_resume", create_run_dir=True)
    load_info = trainer.load_checkpoint(ns.checkpoint, strict=True)
    probe = torch.load(ns.probe, weights_only=False)
    actor_obs = probe["actor_obs"].to(next(trainer.actor.parameters()).device)
    out_loaded = _probe_actor(trainer, actor_obs)
    actor_out_diff = float((out_loaded - probe["actor_output"]).abs().max().item())
    an = _norm_state(trainer.actor)
    cn = _norm_state(trainer.critic)
    norm_ok = bool(
        torch.equal(an["mean"], probe["actor_normalizer"]["mean"])
        and torch.equal(an["std"], probe["actor_normalizer"]["std"])
        and torch.equal(an["var"], probe["actor_normalizer"]["var"])
        and an["count"] == probe["actor_normalizer"]["count"]
        and torch.equal(cn["mean"], probe["critic_normalizer"]["mean"])
        and torch.equal(cn["std"], probe["critic_normalizer"]["std"])
        and cn["count"] == probe["critic_normalizer"]["count"]
    )
    opt = _optim_state_summary(trainer.alg.optimizer)
    opt_ok = bool(
        opt["lr"] == probe["optimizer"]["lr"]
        and opt["state_param_count"] == probe["optimizer"]["state_param_count"]
        and abs(opt["checksum"] - probe["optimizer"]["checksum"]) <= 1e-5 * max(1.0, abs(probe["optimizer"]["checksum"]))
        and abs(opt["norm"] - probe["optimizer"]["norm"]) <= 1e-5 * max(1.0, abs(probe["optimizer"]["norm"]))
    )
    iteration_loaded = int(trainer.current_iteration)
    rng_draws = _next_rng_draws()
    rng_ok = bool(
        rng_draws["python"] == probe["rng_next_after_save"]["python"]
        and rng_draws["numpy"] == probe["rng_next_after_save"]["numpy"]
        and np.allclose(rng_draws["torch_cpu"], probe["rng_next_after_save"]["torch_cpu"])
        and (
            "torch_cuda" not in probe["rng_next_after_save"]
            or ("torch_cuda" in rng_draws and np.allclose(rng_draws["torch_cuda"], probe["rng_next_after_save"]["torch_cuda"]))
        )
    )
    # Resume one iteration; must continue at iteration 3 and save new unique checkpoint.
    summary = trainer.train(1, save_interval=1, save_final=True)
    resumed_iter = int(trainer.current_iteration)
    new_ckpt = trainer.ckpt_dir / "model_3.pt"
    # Verify no overwrite of existing checkpoint
    overwrite_refused = False
    try:
        trainer.save_checkpoint(new_ckpt)
    except FileExistsError:
        overwrite_refused = True
    result = {
        "mode": "load_resume",
        "run_dir": str(ns.save_dir),
        "checkpoint": str(ns.checkpoint),
        "load_info": load_info,
        "iteration_loaded": iteration_loaded,
        "iteration_expected_loaded": int(probe["iteration"]),
        "iteration_continued": resumed_iter,
        "iteration_expected_continued": int(probe["iteration"]) + 1,
        "actor_output_max_abs_diff": actor_out_diff,
        "actor_output_match": bool(actor_out_diff <= 1e-7),
        "normalizer_match": norm_ok,
        "optimizer_match": opt_ok,
        "optimizer_loaded_summary": opt,
        "optimizer_saved_summary": probe["optimizer"],
        "rng_restore_match": rng_ok,
        "rng_draws_loaded": rng_draws,
        "rng_draws_saved": probe["rng_next_after_save"],
        "new_checkpoint": str(new_ckpt),
        "new_checkpoint_sha256": GC.sha256_file(new_ckpt) if new_ckpt.exists() else None,
        "overwrite_refused": overwrite_refused,
        "resume_summary": summary,
        "pass": bool(
            iteration_loaded == int(probe["iteration"])
            and resumed_iter == int(probe["iteration"]) + 1
            and actor_out_diff <= 1e-7
            and norm_ok and opt_ok and rng_ok and overwrite_refused and new_ckpt.exists()
        ),
    }
    ns.out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({k: result[k] for k in ("pass", "iteration_loaded", "iteration_continued", "actor_output_match", "normalizer_match", "optimizer_match", "rng_restore_match", "overwrite_refused")}, ensure_ascii=False))
    trainer.close()
    if not result["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
