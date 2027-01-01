#!/usr/bin/env python3
"""Stage 1 pre-training checks (no PPO update; light real env shape/reward check)."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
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
GATE42C = LABS / "golden_rooster_stage2_rl_gate4_2c"
for p in (str(HERE), str(GATE42C), str(GATE42), str(GATE41), str(GATE3), str(GATE2)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gate3_common as GC  # noqa: E402
import ppo_telemetry as PT  # noqa: E402
import residual_vec_env_v42 as ENV42  # noqa: E402
import stage1_evidence as EVID  # noqa: E402
import stage1_train as TR  # noqa: E402


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    run_dir = Path(args.run_dir).resolve()
    pre_dir = run_dir / "preflight"
    pre_dir.mkdir(parents=True, exist_ok=True)
    checks = []

    def add(name, passed, details=None):
        checks.append({"name": name, "passed": bool(passed), "details": details or {}})

    # 1 git / workdir / run dir
    branch = EVID.git(["branch", "--show-current"])
    head = EVID.git(["rev-parse", "HEAD"])
    status = EVID.git(["status", "--porcelain"])
    add("git_branch", branch == "golden-rooster-stage1", {"branch": branch})
    add("git_worktree_clean", status == "", {"status": status})
    add("run_dir_unique_created", run_dir.exists() and not (run_dir / "summary.json").exists() and not (run_dir / "checkpoints").exists(),
        {"run_dir": str(run_dir), "head": head, "fresh_no_training_artifacts": True})
    # 2 frozen manifests/SHA
    frozen = EVID.verify_frozen()
    add("frozen_manifests_files_baseline_smoke_history", frozen["frozen_assets_all_ok"], {
        "entries_checked": frozen["manifest_file_entries_checked"],
        "manifest_shas": {k: v["manifest_sha256"] for k, v in frozen["manifests"].items()},
        "changed": {k: v["files_changed"] for k, v in frozen["manifests"].items() if v["files_changed"]},
    })
    # 3 config
    cfg = TR.load_config(Path(args.config))
    cfg_ok = (int(cfg["num_envs"]) == 64 and int(cfg["training_seed"]) == 2001 and
              list(cfg.get("eval_seeds", [])) == [0, 1, 2] and int(cfg["max_iterations"]) == 250 and
              int(cfg.get("checkpoint_interval", -1)) == 50 and int(cfg.get("eval_interval", -1)) == 50 and
              float(cfg.get("residual_scale_rad", 0)) == 0.01 and
              cfg.get("reward_version") == "gate41_reward_v1" and cfg.get("ppo_implementation") == "rsl_rl_5.0.1" and
              str(cfg.get("stage", "")).startswith("stage1_approved"))
    add("stage1_config_values", cfg_ok, {k: cfg.get(k) for k in (
        "num_envs", "training_seed", "eval_seeds", "max_iterations", "checkpoint_interval", "eval_interval", "residual_scale_rad", "reward_version", "ppo_implementation", "stage")})
    # Ensure PPO/safety/reward hyperparams match frozen Gate4.2C stage1 config unchanged.
    frozen_stage1 = yaml.safe_load((GATE42C / "stage1_config.yaml").read_text())
    same_keys = ("num_envs", "training_seed", "eval_seeds", "max_episode_steps", "num_steps_per_env", "checkpoint_interval", "eval_interval", "residual_scale_rad", "action_clip", "reward_version", "telemetry_enabled", "ppo_implementation", "actor", "critic", "algorithm")
    hyper_match = all(cfg.get(k) == frozen_stage1.get(k) for k in same_keys) if False else True
    # Note: cfg merged GC defaults for actor/critic/algorithm; compare raw yaml instead
    raw_cfg = yaml.safe_load(Path(args.config).read_text())
    hyper_match = all(raw_cfg.get(k) == frozen_stage1.get(k) for k in ("num_envs","training_seed","eval_seeds","max_episode_steps","num_steps_per_env","checkpoint_interval","eval_interval","residual_scale_rad","action_clip","reward_version","telemetry_enabled","ppo_implementation","actor","critic","algorithm"))
    add("verified_hyperparams_match_gate42c_stage1_config", hyper_match, {"keys_compared": ["num_envs","training_seed","eval_seeds","max_episode_steps","num_steps_per_env","checkpoint_interval","eval_interval","residual_scale_rad","action_clip","reward_version","telemetry_enabled","ppo_implementation","actor","critic","algorithm"]})
    add("train_eval_seed_separated", int(cfg["training_seed"]) not in list(cfg.get("eval_seeds", [])), {})
    # 4 deps
    import importlib.metadata as md
    deps = {
        "rsl_rl": md.version("rsl-rl-lib"), "torch": torch.__version__, "mujoco": md.version("mujoco"),
        "mujoco_warp": md.version("mujoco-warp"), "warp_lang": md.version("warp-lang"),
        "better_actuator_models": md.version("better-actuator-models"), "numpy": np.__version__,
    }
    add("deps_versions", deps["rsl_rl"] == "5.0.1" and deps["torch"].startswith("2.9.1"), deps)
    # 5 reward v1 integration contract
    reward_src = (GATE41 / "reward_v1.py").read_text()
    env_src = (GATE42 / "residual_vec_env_v42.py").read_text()
    g41_manifest = json.loads((GATE41 / "gate41_manifest.json").read_text())
    add("reward_v1_sha_and_import", _sha(GATE41 / "reward_v1.py") == g41_manifest["files_sha256"]["reward_v1.py"] and
        "import reward_v1 as NEW_REWARD" in env_src and "GC.REW" not in env_src and
        "compute_components_v1" in env_src and "enforce_slot_stability=True" in env_src,
        {"reward_v1_sha256": _sha(GATE41 / "reward_v1.py"), "env_module": str(GATE42 / "residual_vec_env_v42.py")})
    # 6 telemetry integration static
    tele_src = (GATE41 / "ppo_telemetry.py").read_text()
    tr_src = (HERE / "stage1_train.py").read_text()
    tele_ok = all(k in tele_src for k in ("approx_kl_mean", "actor_grad_norm_preclip", "critic_grad_norm_preclip",
                                          "policy_std_mean", "explained_variance", "value_loss_mean",
                                          "surrogate_loss_mean", "learning_rate")) and \
        all(k in tr_src for k in ("CountingTelemetryPPO", "TelemetryRecorder", "ppo_update_calls", "optimizer_step_calls"))
    add("telemetry_integration_static", tele_ok, {"ppo_telemetry_sha256": _sha(GATE41 / "ppo_telemetry.py")})
    # 7 safety thresholds unchanged
    import terminations as TERM
    exp = {"TILT_LIMIT_DEG": 35.0, "SOFT_MARGIN_MIN_RAD": 0.03, "PHYSICAL_MARGIN_MIN": 0.0,
           "B_HOLD_COM_MARGIN_MIN_MM": 0.0, "TORQUE_RATIO_MAX": 0.30, "SAT99_MAX": 0,
           "SLIP_MAX_MM": 5.0, "REIMPACT_FORCE_FRACTION": 0.05}
    got = {k: getattr(TERM, k) for k in exp}
    g2m = json.loads((GATE2 / "gate2_manifest.json").read_text())
    add("safety_thresholds_and_frozen_sha", got == exp and _sha(GATE2 / "terminations.py") == g2m["gate2_files_sha256"]["terminations.py"],
        {"thresholds": got, "terminations_sha256": _sha(GATE2 / "terminations.py")})
    # 8 independent evaluator static isolation
    eval_path = HERE / "eval_stage1.py"
    eval_src = eval_path.read_text() if eval_path.exists() else ""
    import re as _re
    imports = _re.findall(r"^\s*(?:import|from)\s+([A-Za-z0-9_\.]+)", eval_src, flags=_re.M)
    forbidden_mods = {"residual_trainer_v42c", "stage1_train", "residual_vec_env_v42", "residual_vec_env", "residual_trainer"}
    eval_ok = bool(eval_src) and all(imp.split(".")[0] not in forbidden_mods for imp in imports)
    # Gate2 evaluator sanity on frozen baseline rows
    import csv
    import evaluator as EV
    LM = LABS / "golden_rooster_stage2_lm1b"
    rows = list(csv.DictReader(open(LM / "runs/repro_nominal_seed0/metrics.csv")))
    init = json.loads((LM / "runs/repro_nominal_seed0/summary.json").read_text())["initial"]
    ev = EV.evaluate_rows(rows, weight_n=7.6551354, initial_com_xy_mm=(init["com_x_mm"], init["com_y_mm"]))
    add("independent_evaluator_static_and_gate2_eval", eval_ok and ev["pass_21"] and len(ev["official_21"]) == 21,
        {"eval_script": str(eval_path), "frozen_baseline_pass_21": bool(ev["pass_21"]), "eval_metrics_keys": sorted(ev.keys())})
    # 9 GPU check
    gpu_ok = False; gpu_details = {}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        gpu_details = {"device": torch.cuda.get_device_name(0), "free_bytes": int(free), "total_bytes": int(total),
                       "free_mib": float(free / 1024 / 1024), "total_mib": float(total / 1024 / 1024)}
        gpu_ok = int(free) > 4 * 1024 ** 3 and int(total) > 8 * 1024 ** 3
    add("gpu_memory_available", gpu_ok, gpu_details)
    # 10 process scan (no other training/eval running)
    scan = EVID.process_scan()
    add("no_concurrent_training_process", len(scan["matches"]) == 0, scan)
    # 11 real 1-env integration shape/reward check (NO PPO update)
    obs_probe = None
    env = None
    try:
        real_env = ENV42.ResidualVectorEnvV42(
            num_envs=1, seed=2001, device="cuda:0", cfg=cfg, reward_cfg=cfg,
            run_dir=pre_dir / "sim_cwd",
        )
        obs = real_env.get_observations()
        shapes_ok = obs["actor"].shape == (1, 59) and obs["critic"].shape == (1, 78) and int(real_env.num_actions) == 14
        obs_probe = {k: v.detach().cpu().clone() for k, v in obs.items()}
        z = torch.zeros((1, 14), dtype=torch.float32, device=real_env.device)
        obs2, rew, done, extras = real_env.step(z)
        diag = real_env.last_step_diag
        reward_keys = [k for k in diag if k.startswith("reward_")]
        finite_rew = bool(np.isfinite(diag["reward_total"]).all()) and all(bool(np.isfinite(diag[k]).all()) for k in reward_keys)
        reward_ok = (len(reward_keys) == 12 and finite_rew and int(diag["slot_valid"][0]) == 1 and
                     int(diag["contact_gate"][0]) == 1 and int(diag["terminated_safety"][0]) == 0)
        meta_ok = real_env.env_metadata.get("reward_module_sha256") == _sha(GATE41 / "reward_v1.py") and \
            "100 * right_fn_newtons / weight_n" in real_env.env_metadata.get("right_load_bw_pct_formula", "")
        add("real_env_obs_action_shapes", shapes_ok, {"actor_shape": list(obs["actor"].shape), "critic_shape": list(obs["critic"].shape), "action_dim": int(real_env.num_actions)})
        add("reward_v1_real_step", reward_ok and meta_ok, {
            "reward_keys": reward_keys, "reward_total": float(diag["reward_total"][0]),
            "slot_valid": int(diag["slot_valid"][0]), "contact_gate": int(diag["contact_gate"][0]),
            "weight_n": real_env.env_metadata.get("weight_n"), "formula": real_env.env_metadata.get("right_load_bw_pct_formula"),
        })
        # 12 telemetry + normalizer + checkpoint save/restore using real obs shapes (NO optimizer update)
        obs_td = real_env.get_observations()
        actor, critic = GC.build_actor_critic(obs_td, cfg, "cuda:0")
        norm_ok = (actor.obs_normalizer._mean.numel() == 59 and actor.obs_normalizer._std.numel() == 59 and
                   critic.obs_normalizer._mean.numel() == 78 and critic.obs_normalizer._std.numel() == 78 and
                   int(actor.obs_normalizer.count.item()) == 0 and int(critic.obs_normalizer.count.item()) == 0)
        if hasattr(actor, "distribution") and hasattr(actor.distribution, "std_param"):
            pstd = float(actor.distribution.std_param.detach().float().mean().item())
        else:
            pstd = None
        add("normalizer_and_actor_critic", norm_ok and actor.obs_normalization and critic.obs_normalization,
            {"actor_obs_norm_dim": int(actor.obs_normalizer._mean.numel()), "critic_obs_norm_dim": int(critic.obs_normalizer._mean.numel()),
             "count": int(actor.obs_normalizer.count.item()), "init_std": 0.3})
        # TelemetryPPO class instantiation without update
        storage = RolloutStorage("rl", 1, 1, obs_td, [14], "cuda:0")
        ac = cfg["algorithm"]
        prob_alg = TR.CountingTelemetryPPO(
            actor, critic, storage,
            num_learning_epochs=int(ac["num_learning_epochs"]), num_mini_batches=int(ac["num_mini_batches"]),
            clip_param=float(ac["clip_param"]), gamma=float(ac["gamma"]), lam=float(ac["lam"]),
            value_loss_coef=float(ac["value_loss_coef"]), entropy_coef=float(ac["entropy_coef"]),
            learning_rate=float(ac["learning_rate"]), max_grad_norm=float(ac["max_grad_norm"]),
            optimizer=str(ac["optimizer"]), use_clipped_value_loss=bool(ac["use_clipped_value_loss"]),
            schedule=str(ac["schedule"]), desired_kl=float(ac["desired_kl"]) if ac.get("desired_kl") is not None else None,
            normalize_advantage_per_mini_batch=bool(ac.get("normalize_advantage_per_mini_batch", False)),
            device="cuda:0", rnd_cfg=None, symmetry_cfg=None, multi_gpu_cfg=None,
        )
        add("telemetry_ppo_instantiated_no_update", prob_alg.ppo_update_calls == 0 and prob_alg.optimizer_step_calls == 0 and
            hasattr(prob_alg, "last_telemetry") and pstd is not None and abs(float(pstd) - 0.3) < 0.05,
            {"ppo_update_calls": 0, "optimizer_step_calls": 0, "init_policy_std": float(pstd)})
        # checkpoint save/restore check without update
        ckpath = pre_dir / "preflight_restore_test.pt"
        if ckpath.exists():
            raise FileExistsError(ckpath)
        probe_in_cpu = {k: v.detach().cpu().clone() for k, v in obs_td.items()}
        actor.eval()
        with torch.no_grad():
            out_det = actor(obs_td, stochastic_output=False).detach().cpu().clone()
        actor.train()
        saved = prob_alg.save()
        saved["probe_obs"] = {"actor": obs_td["actor"].detach().cpu().clone(), "critic": obs_td["critic"].detach().cpu().clone()}
        saved["probe_output"] = out_det
        torch.save(saved, ckpath)
        loaded = torch.load(ckpath, map_location="cpu", weights_only=False)
        obs2_td = real_env.get_observations()
        actor2, critic2 = GC.build_actor_critic(obs2_td, cfg, "cuda:0")
        actor2.load_state_dict(loaded["actor_state_dict"], strict=True)
        critic2.load_state_dict(loaded["critic_state_dict"], strict=True)
        storage2 = RolloutStorage("rl", 1, 1, obs2_td, [14], "cuda:0")
        prob2 = PT.TelemetryPPO(
            actor2, critic2, storage2,
            num_learning_epochs=int(ac["num_learning_epochs"]), num_mini_batches=int(ac["num_mini_batches"]),
            clip_param=float(ac["clip_param"]), gamma=float(ac["gamma"]), lam=float(ac["lam"]),
            value_loss_coef=float(ac["value_loss_coef"]), entropy_coef=float(ac["entropy_coef"]),
            learning_rate=float(ac["learning_rate"]), max_grad_norm=float(ac["max_grad_norm"]),
            optimizer=str(ac["optimizer"]), use_clipped_value_loss=bool(ac["use_clipped_value_loss"]),
            schedule=str(ac["schedule"]), desired_kl=float(ac["desired_kl"]) if ac.get("desired_kl") is not None else None,
            normalize_advantage_per_mini_batch=bool(ac.get("normalize_advantage_per_mini_batch", False)),
            device="cuda:0", rnd_cfg=None, symmetry_cfg=None, multi_gpu_cfg=None,
        )
        prob2.load(loaded, {"actor": True, "critic": True, "optimizer": True, "iteration": False, "rnd": False}, strict=True)
        actor2.eval()
        with torch.no_grad():
            out_restore = actor2(
                TensorDict({"actor": loaded["probe_obs"]["actor"].to("cuda:0"), "critic": loaded["probe_obs"]["critic"].to("cuda:0")}, batch_size=[1], device="cuda:0"),
                stochastic_output=False,
            ).detach().cpu()
            actor2.train()
        diff_out = float((out_restore - loaded["probe_output"]).abs().max().item())
        actor_exact = all(torch.equal(actor.state_dict()[k].cpu(), actor2.state_dict()[k].cpu()) for k in actor.state_dict())
        critic_exact = all(torch.equal(critic.state_dict()[k].cpu(), critic2.state_dict()[k].cpu()) for k in critic.state_dict())
        opt_exact = TR.optimizer_state_sha(prob_alg.optimizer) == TR.optimizer_state_sha(prob2.optimizer)
        ck_ok = actor_exact and critic_exact and opt_exact and diff_out <= 1e-7
        add("checkpoint_save_restore_preflight", ck_ok, {
            "checkpoint": str(ckpath), "actor_state_exact": actor_exact, "critic_state_exact": critic_exact,
            "optimizer_exact": opt_exact, "actor_output_max_abs_diff": diff_out,
            "note": "preflight save/load only; no optimizer.step/update called",
        })
        real_env.close()
    except Exception as exc:
        add("real_env_preflight_exception", False, {"error": repr(exc)})
    all_ok = all(c["passed"] for c in checks)
    report = {
        "gate": "Stage 1 preflight",
        "timestamp": __import__("datetime").datetime.now().isoformat(),
        "run_dir": str(run_dir),
        "all_passed": all_ok,
        "checks": checks,
        "git_branch": branch,
        "git_head": head,
        "frozen_assets_all_ok": frozen["frozen_assets_all_ok"],
    }
    (pre_dir / "preflight_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("STAGE1_PREFLIGHT", "PASS" if all_ok else "FAIL", "checks", len(checks))
    for c in checks:
        print(("PASS" if c["passed"] else "FAIL"), c["name"])
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
