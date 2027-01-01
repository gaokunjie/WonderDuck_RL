#!/usr/bin/env python3
"""Gate 4.2C static/containment/config tests (no PPO update, no simulation)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent.parent
LABS = HERE.parent
for p in (str(HERE), str(LABS / "golden_rooster_stage2_rl_gate4_2"), str(LABS / "golden_rooster_stage2_rl_gate3"), str(LABS / "golden_rooster_stage2_rl_gate2"), str(LABS / "golden_rooster_stage2_rl_gate4_1")):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_frozen_assets_unchanged_including_gate42():
    import gate42c_evidence as EVID
    res = EVID.verify_frozen()
    assert res["frozen_assets_all_ok"] is True
    assert res["manifest_file_entries_checked"] >= 371
    assert all(not v["files_changed"] for v in res["manifests"].values())
    assert all(v["ok"] for v in res["frozen_baseline"].values())
    assert all(v["ok"] for v in res["smoke_artifacts"].values())


def test_smoke_config_matches_authorized_values():
    cfg = yaml.safe_load((HERE / "smoke_config.yaml").read_text())
    assert cfg["num_envs"] == 64
    assert cfg["training_seed"] == 2001
    assert cfg["eval_seeds"] == [0, 1, 2]
    assert cfg["max_iterations"] == 5
    assert cfg["residual_scale_rad"] == 0.01
    assert cfg["action_clip"] == 1.0
    assert cfg["reward_version"] == "gate41_reward_v1"
    assert cfg["ppo_implementation"] == "rsl_rl_5.0.1"
    assert cfg["stage"] == "smoke"
    assert cfg["actor"]["obs_normalization"] is True and cfg["critic"]["obs_normalization"] is True
    assert cfg["actor"]["distribution_cfg"]["init_std"] == 0.3
    assert cfg["algorithm"]["num_learning_epochs"] == 5 and cfg["algorithm"]["num_mini_batches"] == 4
    assert cfg["training_seed"] not in cfg["eval_seeds"]


def test_stage1_config_and_script_not_executed():
    cfg = yaml.safe_load((HERE / "stage1_config.yaml").read_text())
    assert cfg["num_envs"] == 64
    assert cfg["training_seed"] == 2001
    assert cfg["eval_seeds"] == [0, 1, 2]
    assert cfg["max_iterations"] == 250
    assert cfg["checkpoint_interval"] == 50
    assert cfg["eval_interval"] == 50
    assert "DO_NOT_EXECUTE" in cfg["stage"]
    s = (HERE / "scripts/run_stage1.sh").read_text()
    assert "--approved-stage1" in s and "REFUSED" in s and "STAGE1_APPROVED" in s
    # syntax check only, NEVER execute run_stage1.sh
    cp = subprocess.run(["bash", "-n", str(HERE / "scripts/run_stage1.sh")], capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr
    cp2 = subprocess.run(["bash", "-n", str(HERE / "scripts/run_smoke.sh")], capture_output=True, text=True)
    assert cp2.returncode == 0, cp2.stderr


def test_trainer_restricted_to_smoke_and_refuses_stage1():
    src = (HERE / "gate42c_train.py").read_text()
    assert 'cfg["max_iterations"]' in src and "!= 5" in src
    assert 'cfg["num_envs"]' in src and "!= 64" in src
    assert 'cfg["training_seed"]' in src and "!= 2001" in src
    assert "stage1_DO_NOT_EXECUTE_WITHOUT_APPROVAL" in src
    assert "CountingTelemetryPPO" in src and "TelemetryRecorder" in src
    assert "refusing to overwrite checkpoint" in src
    assert "STOP_REASON.json" in src
    # no automatic continuation loop beyond max_iterations; no eval inside trainer
    assert "eval_gate42c" not in src


def test_evaluator_independent_no_trainer_imports():
    src = (HERE / "eval_gate42c.py").read_text()
    imports = re.findall(r"^\s*(?:import|from)\s+([A-Za-z0-9_\.]+)", src, flags=re.M)
    forbidden = {"residual_trainer_v42c", "gate42c_train", "residual_vec_env_v42", "residual_vec_env", "residual_trainer"}
    assert all(imp.split(".")[0] not in forbidden for imp in imports)
    assert "--eval-seeds" in src and "--worker" in src and "subprocess.run" in src
    assert "train seed equals eval seed" in src


def test_run_smoke_script_contract_and_no_overwrite_guards():
    src = (HERE / "scripts/run_smoke.sh").read_text()
    for needle in ("preflight", "gate42c_train.py", "eval_gate42c.py", "gate42c_report.py",
                   "gate42c_evidence.py", "refusing to overwrite existing stage deliverable",
                   "gate42c_restore_check.py", "train_exit_code.txt", "run_id="):
        assert needle in src, needle
    assert "gate42c_make_manifest.py" in src
    assert "run_gate42c" not in src


def test_preflight_eval_static_and_safety_thresholds():
    import terminations as T
    assert T.TILT_LIMIT_DEG == 35.0 and T.SOFT_MARGIN_MIN_RAD == 0.03
    assert T.TORQUE_RATIO_MAX == 0.30 and T.SLIP_MAX_MM == 5.0 and T.REIMPACT_FORCE_FRACTION == 0.05
    # preflight imports and evaluation static check should accept its own evaluator
    src = (HERE / "gate42c_preflight.py").read_text()
    assert "reward_v1" in src and "terminations" in src and "checkpoint_save_restore_preflight" in src
    assert "gpu_memory_available" in src and "independent_evaluator_static_and_gate2_eval" in src
