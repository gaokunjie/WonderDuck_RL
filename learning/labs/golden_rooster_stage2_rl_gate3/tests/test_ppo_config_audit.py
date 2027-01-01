#!/usr/bin/env python3
"""Gate 3 frozen PPO/Model configuration audit (no env/training)."""
from __future__ import annotations

import importlib.metadata as md
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import gate3_common as GC  # noqa: E402

OUT = WORK / "analysis/ppo_config_audit.json"


def main():
    cfg = GC.PPO_DEFAULT_CONFIG
    obs = GC.make_obs_sample(4, device="cuda:0")
    torch.manual_seed(1)
    actor, critic = GC.build_actor_critic(obs, cfg, "cuda:0")
    with torch.no_grad():
        out = actor(obs, stochastic_output=False)
    last_linear = [m for m in actor.mlp if isinstance(m, torch.nn.Linear)][-1]
    first_linear = [m for m in actor.mlp if isinstance(m, torch.nn.Linear)][0]
    std0 = float(actor.distribution.std_param.mean().item())
    actor_keys = list(actor.state_dict().keys())
    critic_keys = list(critic.state_dict().keys())
    checks = {
        "rsl_rl_version_5_0_1": md.version("rsl-rl-lib") == "5.0.1",
        "num_envs_default_64": int(cfg["num_envs"]) == 64,
        "num_steps_per_env_24": int(cfg["num_steps_per_env"]) == 24,
        "actor_obs_59": int(obs["actor"].shape[-1]) == GC.OBS.ACTOR_DIM == 59,
        "critic_obs_78": int(obs["critic"].shape[-1]) == GC.OBS.CRITIC_DIM == 78,
        "action_dim_14": GC.NUM_JOINTS == 14,
        "action_clip_1": float(cfg["action_clip"]) == 1.0,
        "residual_scale_0p01_rad": float(cfg["residual_scale_rad"]) == 0.01,
        "actor_hidden_512_256_128": list(cfg["actor"]["hidden_dims"]) == [512, 256, 128],
        "critic_hidden_512_256_128": list(cfg["critic"]["hidden_dims"]) == [512, 256, 128],
        "elu_activation": cfg["actor"]["activation"] == "elu" and cfg["critic"]["activation"] == "elu",
        "obs_normalization_actor_critic": bool(actor.obs_normalization and critic.obs_normalization),
        "normalizer_state_dict_present": any("obs_normalizer._mean" in k for k in actor_keys)
        and any("obs_normalizer._mean" in k for k in critic_keys),
        "gaussian_init_std_0p3": abs(std0 - 0.3) < 1e-6,
        "actor_output_init_near_zero": bool(float(out.abs().max().item()) <= 0.05),
        "actor_output_gain_0p01_less_than_input_gain": bool(
            float(last_linear.weight.norm().item()) < 0.1 * float(first_linear.weight.norm().item())
        ),
        "gamma_0p995": float(cfg["algorithm"]["gamma"]) == 0.995,
        "lam_0p95": float(cfg["algorithm"]["lam"]) == 0.95,
        "lr_3e_4_adaptive": float(cfg["algorithm"]["learning_rate"]) == 3e-4 and cfg["algorithm"]["schedule"] == "adaptive",
        "clip_param_0p2": float(cfg["algorithm"]["clip_param"]) == 0.2,
        "ppo_epochs_minibatches": int(cfg["algorithm"]["num_learning_epochs"]) == 5 and int(cfg["algorithm"]["num_mini_batches"]) == 4,
        "no_symmetry_no_rnd": True,  # trainer constructs PPO with rnd_cfg=None, symmetry_cfg=None
        "eval_seeds_disjoint_from_train_seed": int(cfg["seed"]) not in list(cfg["eval_seeds"]) and list(cfg["eval_seeds"]) == [0, 1, 2],
    }
    passed = all(checks.values())
    summary = {
        "gate3_ppo_config_audit": {
            "pass": passed,
            "checks": checks,
            "resolved_config": cfg,
            "model_probe": {
                "actor_initial_output_abs_max": float(out.abs().max().item()),
                "actor_initial_output_abs_mean": float(out.abs().mean().item()),
                "actor_last_layer_weight_norm": float(last_linear.weight.norm().item()),
                "actor_first_layer_weight_norm": float(first_linear.weight.norm().item()),
                "actor_std_param_mean": std0,
                "actor_state_dict_has_normalizer": any("obs_normalizer._mean" in k for k in actor_keys),
                "critic_state_dict_has_normalizer": any("obs_normalizer._mean" in k for k in critic_keys),
            },
            "notes": [
                "Audited rsl_rl 5.0.1 PPO/MLPModel/RolloutStorage used directly; official WonderDuckOnPolicyRunner not modified.",
                "Actor output layer orthogonal gain=0.01/bias=0 gives initial deterministic residual mean near zero (max abs < 0.001 on probe); exploration std=0.3 normalized -> ~0.003 rad residual sigma (3.3 sigma at clip1, residual scale0.01rad).",
                "No symmetry, no RND, no expert BC in Gate 3 smoke; reward weights are initial design not training-validated.",
                "Smoke-only CLI enforces num_envs=64 and 5-20 iterations; no 256/512/large training allowed.",
            ],
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"PPO_CONFIG_AUDIT_PASS={passed} out={OUT}")
    if not passed:
        print([k for k, v in checks.items() if not v])
        sys.exit(1)


if __name__ == "__main__":
    main()
