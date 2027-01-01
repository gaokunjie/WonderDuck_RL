#!/usr/bin/env python3
"""E0 read-only checkpoint audit and restore verification (no training, no optimizer step, no sim)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from rsl_rl.storage import RolloutStorage

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
STAGE12 = LABS / "golden_rooster_stage2_rl_stage1_2"
GATE2 = LABS / "golden_rooster_stage2_rl_gate2"
GATE3 = LABS / "golden_rooster_stage2_rl_gate3"
GATE41 = LABS / "golden_rooster_stage2_rl_gate4_1"
for p in (str(HERE), str(STAGE12), str(GATE41), str(GATE3), str(GATE2)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gate3_common as GC  # noqa: E402
import stage1_2_checkpoint as CKPT  # noqa: E402
import stage1_2_minibatch as MB  # noqa: E402


def build_fresh_alg(cfg: dict[str, Any], device: str = "cpu") -> tuple[Any, Any, Any]:
    obs_sample = GC.make_obs_sample(1, device=device)
    actor, critic = GC.build_actor_critic(obs_sample, cfg, device)
    storage = RolloutStorage("rl", 1, int(cfg["num_steps_per_env"]), obs_sample, [14], device)
    ac = cfg["algorithm"]
    alg = MB.DiagnosticTelemetryPPO(
        actor, critic, storage,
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
        schedule=str(ac.get("schedule", "adaptive")),
        desired_kl=float(ac["desired_kl"]) if ac.get("desired_kl") is not None else None,
        normalize_advantage_per_mini_batch=bool(ac.get("normalize_advantage_per_mini_batch", False)),
        device=device, rnd_cfg=None, symmetry_cfg=None, multi_gpu_cfg=None,
    )
    return alg, actor, critic


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else Path((HERE / "analysis/e0_run_dir.txt").read_text().strip())
    ckpt_paths = sorted(
        [p for p in (run_dir / "checkpoints").glob("model*.pt")],
        key=lambda p: (0 if p.name == "model_0.pt" else 1, p.name),
    )
    records: list[dict[str, Any]] = []
    for path in ckpt_paths:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        cfg = loaded["config"]
        inspect = CKPT.inspect_checkpoint(path)
        restore_report = None
        restore_error = None
        try:
            alg, actor, critic = build_fresh_alg(cfg, device="cpu")
            restore_report = CKPT.load_checkpoint_file_v2(
                path, alg,
                strict=True,
                restore_rng=True,
                require_adaptive_lr_state=True,
                restore_counters=True,
            )
            restore_report["optimizer_step_calls_after_load"] = int(getattr(alg, "optimizer_step_calls", -1))
            restore_report["ppo_update_calls_after_load"] = int(getattr(alg, "ppo_update_calls", -1))
            restore_report["actor_state_exact_after_load"] = CKPT.state_dicts_equal(
                loaded["actor_state_dict"], actor.state_dict()
            )
            restore_report["critic_state_exact_after_load"] = CKPT.state_dicts_equal(
                loaded["critic_state_dict"], critic.state_dict()
            )
            restore_report["optimizer_state_exact_after_load"] = CKPT.optimizer_state_dicts_equal(
                loaded["optimizer_state_dict"], alg.optimizer.state_dict()
            )
            restore_report["adaptive_lr_state_in_checkpoint"] = {
                "learning_rate": loaded.get("adaptive_lr_state", {}).get("learning_rate"),
                "optimizer_param_group_lrs": loaded.get("adaptive_lr_state", {}).get("optimizer_param_group_lrs"),
                "history_available": loaded.get("adaptive_lr_state", {}).get("update_state", {}).get("history_available"),
                "update_count_total": loaded.get("adaptive_lr_state", {}).get("update_state", {}).get("update_count_total"),
                "last_kl_mean": loaded.get("adaptive_lr_state", {}).get("update_state", {}).get("last_kl_mean"),
                "last_action": loaded.get("adaptive_lr_state", {}).get("update_state", {}).get("last_action"),
            }
            restore_report["ppo_state_present"] = isinstance(loaded.get("ppo_state"), dict)
            restore_report["hardstop_flag"] = bool(loaded.get("hardstop", False))
            restore_report["hardstop_reasons"] = loaded.get("hardstop_reasons", [])
            restore_report["checkpoint_iter"] = int(loaded.get("iter", -1))
            restore_report["checkpoint_tag"] = loaded.get("tag")
            restore_report["checkpoint_format_version"] = loaded.get("checkpoint_format_version")
            restore_report["checkpoint_sha256"] = CKPT.sha_file(path)
        except Exception as exc:
            restore_error = repr(exc)
        records.append({
            "path": str(path),
            "sha256": CKPT.sha_file(path),
            "size_bytes": int(path.stat().st_size),
            "inspect": inspect,
            "restore_report": restore_report,
            "restore_error": restore_error,
        })

    # Compare the iteration checkpoint and hard-stop checkpoint representing the same state.
    pair_comparison: dict[str, Any] = {}
    iter1 = run_dir / "checkpoints/model_1.pt"
    hs1 = run_dir / "checkpoints/model_hardstop_iter1.pt"
    if iter1.exists() and hs1.exists():
        a = torch.load(iter1, map_location="cpu", weights_only=False)
        b = torch.load(hs1, map_location="cpu", weights_only=False)
        pair_comparison = {
            "model_1_path": str(iter1),
            "model_1_sha256": CKPT.sha_file(iter1),
            "hardstop_path": str(hs1),
            "hardstop_sha256": CKPT.sha_file(hs1),
            "same_file_bytes": CKPT.sha_file(iter1) == CKPT.sha_file(hs1),
            "actor_state_equal": CKPT.state_dicts_equal(a["actor_state_dict"], b["actor_state_dict"]),
            "critic_state_equal": CKPT.state_dicts_equal(a["critic_state_dict"], b["critic_state_dict"]),
            "optimizer_state_equal": CKPT.optimizer_state_dicts_equal(
                a["optimizer_state_dict"], b["optimizer_state_dict"]
            ),
            "adaptive_lr_state_equal": json.dumps(a.get("adaptive_lr_state"), sort_keys=True)
            == json.dumps(b.get("adaptive_lr_state"), sort_keys=True),
            "adaptive_lr_history_len_a": len(a.get("adaptive_lr_state", {}).get("update_state", {}).get("history", [])),
            "adaptive_lr_history_len_b": len(b.get("adaptive_lr_state", {}).get("update_state", {}).get("history", [])),
            "rng_state_dict_equal": CKPT.rng_states_equal(a["rng_state"], b["rng_state"]),
            "probe_obs_equal": all(
                torch.equal(a["probe_obs"][k], b["probe_obs"][k]) for k in a["probe_obs"]
            ),
            "probe_actor_output_max_abs_diff": float(
                (a["probe_actor_output"].float() - b["probe_actor_output"].float()).abs().max()
            ),
            "tags": {"model_1": a.get("tag"), "hardstop": b.get("tag")},
            "hardstop_flags": {"model_1": bool(a.get("hardstop")), "hardstop": bool(b.get("hardstop"))},
            "hardstop_reasons": {
                "model_1": a.get("hardstop_reasons", []),
                "hardstop": b.get("hardstop_reasons", []),
            },
        }
    out = {
        "timestamp": datetime.now().isoformat(),
        "run_dir": str(run_dir),
        "checkpoint_count": len(ckpt_paths),
        "checkpoints": records,
        "same_state_pair_comparison": pair_comparison,
        "optimizer_steps_during_restore": 0,
        "ppo_updates_during_restore": 0,
        "simulation_executed": False,
        "training_executed": False,
    }
    out_path = Path(args.out) if args.out else (HERE / "analysis/e0_checkpoint_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    for r in records:
        rr = r.get("restore_report") or {}
        print(
            "CKPT",
            Path(r["path"]).name,
            "sha", r["sha256"][:16],
            "format", r["inspect"].get("format_version"),
            "restore_ok", rr.get("restore_ok"),
            "adaptive_lr", rr.get("adaptive_lr_restored"),
            "rng", rr.get("rng_state_exact_after_restore"),
            "err", r.get("restore_error"),
        )
    print("E0_CKPT_AUDIT_WRITTEN", out_path, "count", len(ckpt_paths), "pair", pair_comparison.get("actor_state_equal"))


if __name__ == "__main__":
    main()
