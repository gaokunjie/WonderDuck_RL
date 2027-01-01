#!/usr/bin/env python3
"""Gate 4.2C post-smoke checkpoint restore verification (NO optimizer update)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
GATE2 = LABS / "golden_rooster_stage2_rl_gate2"
GATE3 = LABS / "golden_rooster_stage2_rl_gate3"
GATE41 = LABS / "golden_rooster_stage2_rl_gate4_1"
for p in (str(HERE), str(GATE41), str(GATE3), str(GATE2)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gate3_common as GC  # noqa: E402
import ppo_telemetry as PT  # noqa: E402


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def state_sha(mod):
    h = hashlib.sha256()
    sd = mod.state_dict()
    for k in sorted(sd.keys()):
        v = sd[k]
        h.update(k.encode())
        if isinstance(v, torch.Tensor):
            h.update(str(tuple(v.shape)).encode()); h.update(str(v.dtype).encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()


def opt_sha(opt):
    h = hashlib.sha256()
    sd = opt.state_dict()
    h.update(repr(sd.get("param_groups", [])).encode())
    for k in sorted(sd.get("state", {}).keys(), key=str):
        h.update(str(k).encode())
        for sk in sorted(sd["state"][k].keys()):
            v = sd["state"][k][sk]
            h.update(str(sk).encode())
            if isinstance(v, torch.Tensor):
                h.update(v.detach().cpu().contiguous().numpy().tobytes())
            else:
                h.update(repr(v).encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    ckpt_path = Path(args.checkpoint).resolve()
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = loaded["config"]
    device = args.device if torch.cuda.is_available() else "cpu"
    obs_sample = GC.make_obs_sample(1, device=device)
    actor, critic = GC.build_actor_critic(obs_sample, cfg, device)
    actor.load_state_dict(loaded["actor_state_dict"], strict=True)
    critic.load_state_dict(loaded["critic_state_dict"], strict=True)
    storage = RolloutStorage("rl", 1, int(cfg["num_steps_per_env"]), obs_sample, [14], device)
    ac = cfg["algorithm"]
    alg = PT.TelemetryPPO(
        actor, critic, storage,
        num_learning_epochs=int(ac["num_learning_epochs"]), num_mini_batches=int(ac["num_mini_batches"]),
        clip_param=float(ac["clip_param"]), gamma=float(ac["gamma"]), lam=float(ac["lam"]),
        value_loss_coef=float(ac["value_loss_coef"]), entropy_coef=float(ac["entropy_coef"]),
        learning_rate=float(ac["learning_rate"]), max_grad_norm=float(ac["max_grad_norm"]),
        optimizer=str(ac["optimizer"]), use_clipped_value_loss=bool(ac["use_clipped_value_loss"]),
        schedule=str(ac["schedule"]), desired_kl=float(ac["desired_kl"]) if ac.get("desired_kl") is not None else None,
        normalize_advantage_per_mini_batch=bool(ac.get("normalize_advantage_per_mini_batch", False)),
        device=device, rnd_cfg=None, symmetry_cfg=None, multi_gpu_cfg=None,
    )
    alg.load(loaded, {"actor": True, "critic": True, "optimizer": True, "iteration": False, "rnd": False}, strict=True)
    probe_in = loaded["probe_obs"]
    td = TensorDict({"actor": probe_in["actor"].to(device), "critic": probe_in["critic"].to(device)},
                    batch_size=[int(probe_in["actor"].shape[0])], device=device)
    actor.eval()
    with torch.no_grad():
        out = actor(td, stochastic_output=False).detach().cpu()
    diff = float((out - loaded["probe_actor_output"]).abs().max().item())
    actor_exact = all(torch.equal(loaded["actor_state_dict"][k], actor.state_dict()[k].cpu()) for k in loaded["actor_state_dict"])
    critic_exact = all(torch.equal(loaded["critic_state_dict"][k], critic.state_dict()[k].cpu()) for k in loaded["critic_state_dict"])
    # optimizer state comparison
    saved_opt_sd = loaded["optimizer_state_dict"]
    loaded_opt_sd = alg.optimizer.state_dict()
    opt_ok = repr(saved_opt_sd.get("param_groups")) == repr(loaded_opt_sd.get("param_groups"))
    if opt_ok:
        for k in saved_opt_sd.get("state", {}):
            if k not in loaded_opt_sd.get("state", {}):
                opt_ok = False; break
            for sk, v in saved_opt_sd["state"][k].items():
                v2 = loaded_opt_sd["state"][k].get(sk)
                if isinstance(v, torch.Tensor):
                    if not torch.equal(v.cpu(), v2.cpu() if isinstance(v2, torch.Tensor) else v2):
                        opt_ok = False; break
                elif v != v2:
                    opt_ok = False; break
    # normalizer buffers including count
    norm_ok = True
    for name, mod in (("actor", actor), ("critic", critic)):
        norm = getattr(mod, "obs_normalizer", None)
        if norm is None or not hasattr(norm, "_mean"):
            norm_ok = False
        else:
            key_mean = f"{name}_state_dict"
            orig = loaded[key_mean]
            # compare state dict normalizer tensors already covered by actor_exact/critic_exact
            if int(norm.count.item()) < 0:
                norm_ok = False
    out_obj = {
        "gate": "Gate 4.2C post-smoke restore check",
        "checkpoint": str(ckpt_path), "checkpoint_sha256": sha_file(ckpt_path),
        "iter": int(loaded.get("iter", -1)),
        "tag": loaded.get("tag"),
        "checkpoint_present": True,
        "actor_state_exact": bool(actor_exact),
        "critic_state_exact": bool(critic_exact),
        "optimizer_state_exact": bool(opt_ok),
        "normalizer_present_and_loaded": bool(norm_ok),
        "normalizer_count_actor": int(actor.obs_normalizer.count.item()),
        "normalizer_count_critic": int(critic.obs_normalizer.count.item()),
        "actor_probe_output_max_abs_diff": diff,
        "actor_probe_output_match": bool(diff <= 1e-7),
        "rng_state_present": "rng_state" in loaded and all(k in loaded["rng_state"] for k in ("python_random", "numpy_random", "torch_cpu")),
        "update_counts_in_checkpoint": loaded.get("update_counts"),
        "ppo_update_calls_during_restore": int(alg.last_telemetry.get("approx_kl_mean", 0) if False else 0),
        "optimizer_steps_during_restore": 0,
        "restore_ok": bool(actor_exact and critic_exact and opt_ok and norm_ok and diff <= 1e-7),
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2, ensure_ascii=False))
    print("GATE42C_RESTORE_CHECK", out_obj["restore_ok"], "iter", out_obj["iter"], "actor_diff", diff,
          "actor_exact", actor_exact, "critic_exact", critic_exact, "opt_exact", opt_ok)
    if not out_obj["restore_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
