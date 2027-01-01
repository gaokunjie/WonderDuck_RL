#!/usr/bin/env python3
"""Gate 3 shared paths/config/verification helpers (read-only Gate1/Gate2 deps)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GATE1_DIR = ROOT / "learning/labs/golden_rooster_stage2_rl"
GATE2_DIR = ROOT / "learning/labs/golden_rooster_stage2_rl_gate2"
GATE1_MANIFEST = GATE1_DIR / "analysis/gate1_manifest.json"
GATE2_MANIFEST = GATE2_DIR / "gate2_manifest.json"

if str(GATE2_DIR) not in sys.path:
    sys.path.insert(0, str(GATE2_DIR))
import residual_controller as RC  # noqa: E402
import observations as OBS  # noqa: E402
import rewards as REW  # noqa: E402
import terminations as TERM  # noqa: E402
import evaluator as EVAL  # noqa: E402
import safety_audit as SAFETY  # noqa: E402
import residual_env_interface as REI  # noqa: E402
import env_utils as EU  # noqa: E402

BAM_CALIBRATION = ROOT / "wonderduck_rl/src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/actuators/wonderduck.json"
WEIGHT_N = 7.6551
NUM_JOINTS = 14
NUM_PHASES = 9
PHASE_NAMES = OBS.PHASE_NAMES
PHASE_ID = OBS.PHASE_ID
MAX_EPISODE_STEPS = 780

# Gate 3 audited PPO configuration (see PPO_CONFIG_AUDIT.md)
PPO_DEFAULT_CONFIG: dict[str, Any] = {
    "num_envs": 64,
    "num_steps_per_env": 24,
    "save_interval": 5,
    "max_iterations": 10,
    "seed": 1001,  # training seed; must not be eval seed 0/1/2
    "eval_seeds": [0, 1, 2],
    "actor": {
        "hidden_dims": [512, 256, 128],
        "activation": "elu",
        "obs_normalization": True,
        "distribution_cfg": {
            "class_name": "GaussianDistribution",
            "init_std": 0.3,
            "std_type": "scalar",
        },
    },
    "actor_output_init_gain": 0.01,
    "critic": {
        "hidden_dims": [512, 256, 128],
        "activation": "elu",
        "obs_normalization": True,
    },
    "algorithm": {
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "learning_rate": 3e-4,
        "schedule": "adaptive",
        "desired_kl": 0.01,
        "gamma": 0.995,
        "lam": 0.95,
        "clip_param": 0.2,
        "entropy_coef": 0.01,
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "max_grad_norm": 1.0,
        "normalize_advantage_per_mini_batch": False,
        "optimizer": "adam",
    },
    "action_clip": 1.0,
    "residual_scale_rad": 0.01,
    "reward_target_load_bw": 15.0,
    "reward_upper_load_bw": 25.0,
    "reward_peak_soft_bw": 18.0,
    "reward_rolling_soft_bw": 12.0,
    "max_episode_steps": 780,
}


def sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_gate1_gate2() -> dict[str, Any]:
    """Verify Gate1/Gate2 manifest files and frozen baseline still match."""
    out: dict[str, Any] = {"pass": True, "sets": {}}
    for name, base, mp in (
        ("gate1", GATE1_DIR, GATE1_MANIFEST),
        ("gate2", GATE2_DIR, GATE2_MANIFEST),
    ):
        m = json.loads(mp.read_text())
        fmap = m.get("files_sha256", m.get("gate2_files_sha256", {}))
        checked = {}
        for f, h in fmap.items():
            p = base / f
            h2 = sha256_file(p) if p.exists() else None
            ok = h2 == h
            checked[f] = {"manifest_sha": h, "actual_sha": h2, "ok": ok}
            out["pass"] &= ok
        for f, h in m.get("frozen_baseline_sha256", {}).items():
            if f == "wonderduck.json":
                p = BAM_CALIBRATION
            else:
                p = ROOT / "learning/labs/golden_rooster_stage2_lm1b/baseline_freeze" / f
            h2 = sha256_file(p)
            ok = h2 == h
            checked[f"frozen:{f}"] = {"manifest_sha": h, "actual_sha": h2, "ok": ok}
            out["pass"] &= ok
        out["sets"][name] = {
            "manifest": str(mp),
            "manifest_sha256": sha256_file(mp),
            "files": checked,
        }
    return out


def make_obs_sample(num_envs: int = 1, device: str = "cuda:0") -> TensorDict:
    """Dummy observation batch for model construction / checkpoint probes."""
    return TensorDict(
        {
            "actor": torch.zeros((num_envs, OBS.ACTOR_DIM), dtype=torch.float32, device=device),
            "critic": torch.zeros((num_envs, OBS.CRITIC_DIM), dtype=torch.float32, device=device),
        },
        batch_size=[num_envs],
        device=device,
    )


def build_actor_critic(obs: TensorDict, cfg: dict[str, Any] | None = None, device: str = "cuda:0"):
    """Build rsl_rl 5.0.1 MLPModel actor/critic with Gate3 audited config."""
    c = PPO_DEFAULT_CONFIG if cfg is None else cfg
    obs_groups = {"actor": ["actor"], "critic": ["critic"]}
    actor_cfg = dict(c["actor"])
    actor_cfg["distribution_cfg"] = dict(actor_cfg["distribution_cfg"])
    actor = MLPModel(
        obs,
        obs_groups,
        "actor",
        output_dim=NUM_JOINTS,
        hidden_dims=tuple(actor_cfg["hidden_dims"]),
        activation=actor_cfg["activation"],
        obs_normalization=bool(actor_cfg["obs_normalization"]),
        distribution_cfg=actor_cfg["distribution_cfg"],
    ).to(device)
    critic_cfg = dict(c["critic"])
    critic = MLPModel(
        obs,
        obs_groups,
        "critic",
        output_dim=1,
        hidden_dims=tuple(critic_cfg["hidden_dims"]),
        activation=critic_cfg["activation"],
        obs_normalization=bool(critic_cfg["obs_normalization"]),
        distribution_cfg=None,
    ).to(device)
    # Near-zero deterministic initial residual: small orthogonal gain on the last
    # Linear layer, zero bias; Gaussian exploration std remains init_std=0.3.
    gain = float(c.get("actor_output_init_gain", 0.01))
    last_linear = None
    for m in actor.mlp:
        if isinstance(m, torch.nn.Linear):
            last_linear = m
    if last_linear is not None:
        torch.nn.init.orthogonal_(last_linear.weight, gain=gain)
        torch.nn.init.zeros_(last_linear.bias)
    return actor, critic


__all__ = [
    "HERE", "ROOT", "GATE1_DIR", "GATE2_DIR", "GATE1_MANIFEST", "GATE2_MANIFEST",
    "RC", "OBS", "REW", "TERM", "EVAL", "SAFETY", "REI", "EU",
    "BAM_CALIBRATION", "WEIGHT_N", "NUM_JOINTS", "NUM_PHASES", "PHASE_NAMES", "PHASE_ID",
    "MAX_EPISODE_STEPS", "PPO_DEFAULT_CONFIG", "sha256_file", "verify_gate1_gate2",
    "make_obs_sample", "build_actor_critic",
]
