#!/usr/bin/env python3
"""Stage 1 static containment/config/frozen tests (no training, no simulation)."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent.parent
LABS = HERE.parent
for p in (str(HERE), str(LABS / "golden_rooster_stage2_rl_gate4_2"), str(LABS / "golden_rooster_stage2_rl_gate4_1"), str(LABS / "golden_rooster_stage2_rl_gate3"), str(LABS / "golden_rooster_stage2_rl_gate2"), str(LABS / "golden_rooster_stage2_rl_gate4_2c")):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_frozen_assets_including_gate42c_unchanged():
    import stage1_evidence as EVID
    res = EVID.verify_frozen()
    assert res["frozen_assets_all_ok"] is True
    assert res["manifest_file_entries_checked"] >= 463
    assert all(not v["files_changed"] for v in res["manifests"].values())
    assert all(v["ok"] for v in res["frozen_baseline"].values())
    assert all(v["ok"] for v in res["smoke_artifacts"].values())
    # explicit Gate4.2C smoke model_5 artifact
    key = str(LABS / "golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_5.pt")
    assert key in res["smoke_artifacts"] and res["smoke_artifacts"][key]["ok"]


def test_stage1_config_exact_authorization_and_unchanged_hyperparams():
    cfg = yaml.safe_load((HERE / "stage1_config.yaml").read_text())
    assert cfg["num_envs"] == 64
    assert cfg["training_seed"] == 2001
    assert cfg["eval_seeds"] == [0, 1, 2]
    assert cfg["max_iterations"] == 250
    assert cfg["checkpoint_interval"] == 50
    assert cfg["eval_interval"] == 50
    assert cfg["residual_scale_rad"] == 0.01
    assert cfg["action_clip"] == 1.0
    assert cfg["reward_version"] == "gate41_reward_v1"
    assert cfg["ppo_implementation"] == "rsl_rl_5.0.1"
    assert str(cfg["stage"]).startswith("stage1_approved")
    frozen = yaml.safe_load((LABS / "golden_rooster_stage2_rl_gate4_2c/stage1_config.yaml").read_text())
    for k in ("num_envs", "training_seed", "eval_seeds", "max_episode_steps", "num_steps_per_env",
              "checkpoint_interval", "eval_interval", "residual_scale_rad", "action_clip",
              "reward_version", "telemetry_enabled", "ppo_implementation", "actor", "critic", "algorithm"):
        assert cfg[k] == frozen[k], k
    assert cfg["algorithm"]["schedule"] == "adaptive"
    assert cfg["algorithm"]["learning_rate"] == 0.0003
    assert cfg["algorithm"]["desired_kl"] == 0.01
    assert cfg["algorithm"]["max_grad_norm"] == 1.0
    assert cfg["algorithm"]["num_learning_epochs"] == 5
    assert cfg["algorithm"]["num_mini_batches"] == 4


def test_trainer_strict_budget_eval_checkpoint_bhold_and_stop_guard():
    src = (HERE / "stage1_train.py").read_text()
    assert "max_iterations\"]) != 250" in src or 'cfg["max_iterations"]' in src and "!= 250" in src
    assert 'cfg["num_envs"]' in src and "!= 64" in src
    assert 'cfg["training_seed"]' in src and "!= 2001" in src
    assert "checkpoint_interval" in src and "eval_interval" in src and "!= 50" in src
    assert "_run_independent_eval" in src and "eval_stage1.py" in src
    assert "eval_worker_failed" in src and "eval_21_checks_failed" in src and "eval_incomplete_780" in src
    assert "b_hold_env_steps" in src and "b_hold_reward_total_mean" in src
    assert "STOP_REASON.json" in src and "approx_kl_hard" in src and "grad_norm_preclip_hard" in src
    assert "actor_params_changed" in src and "optimizer_step_calls" in src
    assert "eval_failed" in src
    # no automatic resume / no stage2 / no budget >250 in trainer
    assert "load_checkpoint" not in src
    assert "Stage 2" not in src and "T12/T10" not in src
    assert "while iteration" not in src


def test_evaluator_independent_no_training_imports_and_fresh_workers():
    src = (HERE / "eval_stage1.py").read_text()
    imports = re.findall(r"^\s*(?:import|from)\s+([A-Za-z0-9_\.]+)", src, flags=re.M)
    forbidden = {"residual_trainer_v42c", "stage1_train", "gate42c_train", "residual_vec_env_v42", "residual_vec_env", "residual_trainer"}
    assert all(imp.split(".")[0] not in forbidden for imp in imports)
    assert "--worker" in src and "--eval-seeds" in src and "subprocess.run" in src
    assert "train seed equals eval seed" in src and "seeds_separated" in src
    assert "gate42c_train" not in "\n".join(l for l in src.splitlines() if l.lstrip().startswith(("import ", "from ")))


def test_script_and_preflight_contracts():
    s = (HERE / "scripts/run_stage1.sh").read_text()
    for n in ("stage1_preflight.py", "stage1_train.py", "stage1_restore_check.py", "stage1_report.py",
              "stage1_evidence.py", "stage1_make_manifest.py", "refusing to overwrite existing Stage1 deliverable",
              "train_exit_code.txt", "unique run dir"):
        assert "never auto-resumes" in s.lower()
        assert n in s, n
    cp = subprocess.run(["bash", "-n", str(HERE / "scripts/run_stage1.sh")], capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr
    pre = (HERE / "stage1_preflight.py").read_text()
    for n in ("stage1_config_values", "verified_hyperparams_match_gate42c_stage1_config",
              "checkpoint_save_restore_preflight", "gpu_memory_available", "reward_v1_sha_and_import",
              "safety_thresholds_and_frozen_sha", "independent_evaluator_static_and_gate2_eval"):
        assert n in pre, n


def test_safety_constants_unchanged():
    import terminations as T
    assert T.TILT_LIMIT_DEG == 35.0 and T.SOFT_MARGIN_MIN_RAD == 0.03
    assert T.TORQUE_RATIO_MAX == 0.30 and T.SLIP_MAX_MM == 5.0 and T.REIMPACT_FORCE_FRACTION == 0.05
