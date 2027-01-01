#!/usr/bin/env python3
"""Stage 1.1 offline diagnosis of Iteration 13 critic gradient hard-stop.

Reads ONLY existing Stage1 logs/CSV/checkpoints and read-only source; writes
diagnostic CSVs/JSON/Markdown into this independent directory. Performs NO
PPO optimizer update, NO simulation rollout, NO training, NO checkpoint writes.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
G1 = LABS / "golden_rooster_stage2_rl"
G2 = LABS / "golden_rooster_stage2_rl_gate2"
G3 = LABS / "golden_rooster_stage2_rl_gate3"
G41 = LABS / "golden_rooster_stage2_rl_gate4_1"
G42 = LABS / "golden_rooster_stage2_rl_gate4_2"
G42C = LABS / "golden_rooster_stage2_rl_gate4_2c"
STAGE1 = LABS / "golden_rooster_stage2_rl_stage1"
RUN = STAGE1 / "runs/stage1_64env_250it_seed2001_20261231_115110"
for p in (str(HERE), str(G42C), str(G42), str(G41), str(G3), str(G2)):
    if p not in sys.path:
        sys.path.insert(0, p)
import stage1_1_evidence as EVID  # noqa: E402

PHASE_BOUNDS = (
    ("init", 1, 25),
    ("A_transfer", 26, 125),
    ("A_hold", 126, 140),
    ("B_transfer", 141, 290),
    ("B_hold", 291, 365),
    ("B_return", 366, 565),
    ("A_hold2", 566, 580),
    ("A_return", 581, 730),
    ("center", 731, 780),
)
PHASES = [p[0] for p in PHASE_BOUNDS]
COMPONENTS = ["load", "peak_single", "peak_roll10", "support_com", "posture", "angvel", "soft_margin", "slip", "torque_sat", "residual_smooth", "return"]


def phase_of(step: int) -> str:
    for name, lo, hi in PHASE_BOUNDS:
        if lo <= step <= hi:
            return name
    raise ValueError(step)


def _f(v, default=float("nan")):
    if v is None or v == "":
        return default
    try:
        return float(v)
    except Exception:
        return default


def _stats(vals):
    vals = [float(v) for v in vals]
    if not vals:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {"n": len(vals), "mean": float(np.mean(vals)), "std": float(np.std(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}


def _read_csv(p):
    return list(csv.DictReader(open(p)))


def _load_json(p):
    return json.loads(Path(p).read_text())


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r.keys() if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def audit_checkpoints():
    out = {}
    for name, p in (("stage1_model_0", RUN / "checkpoints/model_0.pt"),
                    ("gate42c_model_5", G42C / "runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_5.pt")):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd_a = ck["actor_state_dict"]; sd_c = ck["critic_state_dict"]
        na = {k: v for k, v in sd_a.items() if "obs_normalizer" in k}
        nc = {k: v for k, v in sd_c.items() if "obs_normalizer" in k}
        opt = ck["optimizer_state_dict"]
        steps = set()
        for st in opt.get("state", {}).values():
            if "step" in st:
                s = st["step"]
                steps.add(int(s.item()) if hasattr(s, "item") else int(s))
        info = {
            "path": str(p), "sha256": EVID.sha(p),
            "keys": sorted(ck.keys()),
            "has_actor_state_dict": "actor_state_dict" in ck,
            "has_critic_state_dict": "critic_state_dict" in ck,
            "has_optimizer_state_dict": "optimizer_state_dict" in ck,
            "has_rng_state": "rng_state" in ck,
            "rng_state_keys": sorted(ck.get("rng_state", {}).keys()),
            "iter": int(ck.get("iter", -1)),
            "tag": ck.get("tag"),
            "checkpoint_format_version": ck.get("checkpoint_format_version"),
            "update_counts": ck.get("update_counts"),
            "config_algorithm": ck.get("config", {}).get("algorithm"),
            "actor_normalizer_keys": sorted(na.keys()),
            "critic_normalizer_keys": sorted(nc.keys()),
            "actor_normalizer_count": int(na["obs_normalizer.count"].item()) if "obs_normalizer.count" in na else None,
            "critic_normalizer_count": int(nc["obs_normalizer.count"].item()) if "obs_normalizer.count" in nc else None,
            "optimizer_param_groups": len(opt.get("param_groups", [])),
            "optimizer_lr_param_group": [float(g.get("lr")) for g in opt.get("param_groups", [])],
            "adam_step_values": sorted(steps),
            "has_explicit_learning_rate_field": bool(any("learning_rate" in k.lower() for k in ck.keys())),
            "has_scheduler_state": bool(any("scheduler" in k.lower() for k in ck.keys())),
            "has_adaptive_lr_state_field": bool(any(("adaptive" in k.lower() or "desired_kl" in k.lower()) for k in ck.keys())),
            "probe_obs_keys": sorted(ck.get("probe_obs", {}).keys()),
            "probe_actor_output_shape": list(ck["probe_actor_output"].shape) if "probe_actor_output" in ck else None,
        }
        # Read-only restore/probe test (CPU, no optimizer update/backward)
        try:
            import gate3_common as GC
            from rsl_rl.algorithms import PPO
            from rsl_rl.storage import RolloutStorage
            cfg = ck["config"]
            actor, critic = GC.build_actor_critic(GC.make_obs_sample(1, "cpu"), cfg, "cpu")
            actor.load_state_dict(ck["actor_state_dict"], strict=True)
            critic.load_state_dict(ck["critic_state_dict"], strict=True)
            actor.eval(); critic.eval()
            po = ck["probe_obs"]
            td = TensorDict({"actor": po["actor"].cpu(), "critic": po["critic"].cpu()}, batch_size=[int(po["actor"].shape[0])], device="cpu")
            with torch.no_grad():
                out_pred = actor(td, stochastic_output=False)
            diff = float((out_pred - ck["probe_actor_output"]).abs().max().item())
            norm_a = actor.obs_normalizer
            norm_c = critic.obs_normalizer
            # Load optimizer into fresh stock PPO to check adaptive LR scalar restore behavior
            storage = RolloutStorage("rl", 1, int(cfg["num_steps_per_env"]), GC.make_obs_sample(1, "cpu"), [14], "cpu")
            ac = cfg["algorithm"]
            alg = PPO(actor, critic, storage, num_learning_epochs=int(ac["num_learning_epochs"]),
                      num_mini_batches=int(ac["num_mini_batches"]), clip_param=float(ac["clip_param"]),
                      gamma=float(ac["gamma"]), lam=float(ac["lam"]), value_loss_coef=float(ac["value_loss_coef"]),
                      entropy_coef=float(ac["entropy_coef"]), learning_rate=float(ac["learning_rate"]),
                      max_grad_norm=float(ac["max_grad_norm"]), optimizer=str(ac["optimizer"]),
                      use_clipped_value_loss=bool(ac["use_clipped_value_loss"]), schedule=str(ac["schedule"]),
                      desired_kl=float(ac["desired_kl"]) if ac.get("desired_kl") is not None else None,
                      normalize_advantage_per_mini_batch=bool(ac.get("normalize_advantage_per_mini_batch", False)),
                      device="cpu", rnd_cfg=None, symmetry_cfg=None, multi_gpu_cfg=None)
            alg.load(ck, {"actor": True, "critic": True, "optimizer": True, "iteration": False, "rnd": False}, strict=True)
            info.update({
                "restore_probe_actor_output_max_abs_diff": diff,
                "restore_probe_actor_output_exact": diff <= 1e-7,
                "restore_probe_actor_normalizer_count": int(norm_a.count.item()),
                "restore_probe_critic_normalizer_count": int(norm_c.count.item()),
                "stock_ppo_load_optimizer_param_group_lr": [float(g["lr"]) for g in alg.optimizer.param_groups],
                "stock_ppo_load_alg_learning_rate_scalar": float(alg.learning_rate),
                "adaptive_lr_scalar_matches_optimizer_after_load": bool(
                    abs(float(alg.learning_rate) - float(alg.optimizer.param_groups[0]["lr"])) < 1e-12
                ),
                "optimizer_update_calls_during_probe": 0,
                "note": "Read-only load/forward probe; no optimizer.step/backward/update executed; no files modified.",
            })
        except Exception as exc:
            info["restore_probe_error"] = repr(exc)
        out[name] = info
    return out


def synthetic_gae_code_check():
    """Run stock PPO.compute_returns on synthetic storage (no optimizer update) and compare hand GAE."""
    import inspect
    from rsl_rl.algorithms import PPO
    try:
        T, N = 4, 1
        gamma, lam = 0.995, 0.95
        rewards = torch.tensor([[[1.0]], [[2.0]], [[3.0]], [[4.0]]])  # T,N,1
        values = torch.tensor([[[0.5]], [[0.7]], [[0.2]], [[0.4]]])
        dones = torch.tensor([[[0]], [[0]], [[1]], [[0]]], dtype=torch.long)  # done at t=2
        last_value = torch.tensor([[1.5]])
        class DummyStorage:
            pass
        st = DummyStorage()
        st.num_transitions_per_env = T
        st.rewards = rewards.clone(); st.values = values.clone(); st.dones = dones.clone()
        st.returns = torch.zeros_like(values); st.advantages = torch.zeros_like(values)
        class DummyCritic:
            def __call__(self, obs):
                return last_value
        dummy = type("Dummy", (), {})()
        dummy.storage = st; dummy.critic = DummyCritic(); dummy.gamma = gamma; dummy.lam = lam
        dummy.normalize_advantage_per_mini_batch = True  # keep raw advantages
        PPO.compute_returns(dummy, None)
        # hand GAE
        ret = torch.zeros_like(values); adv = torch.zeros_like(values)
        running = 0.0
        next_v = last_value
        for t in reversed(range(T)):
            nonterm = 1.0 - float(dones[t, 0, 0].item())
            delta = float(rewards[t, 0, 0].item()) + nonterm * gamma * float(next_v[0, 0].item()) - float(values[t, 0, 0].item())
            running = delta + nonterm * gamma * lam * running
            ret[t, 0, 0] = running + float(values[t, 0, 0].item())
            adv[t, 0, 0] = ret[t, 0, 0] - float(values[t, 0, 0].item())
            next_v = values[t]
        ret_diff = float((st.returns - ret).abs().max().item())
        adv_diff = float((st.advantages - adv).abs().max().item())
        # source audit timeout bootstrap
        src_step = inspect.getsource(PPO.process_env_step)
        src_ret_orig = inspect.getsourcefile(PPO)
        return {
            "executed_stock_ppo_compute_returns_on_synthetic_storage": True,
            "optimizer_updates_executed": 0,
            "gamma": gamma, "lam": lam,
            "synthetic_dones": dones.reshape(-1).tolist(),
            "returns_max_abs_diff_vs_hand_gae": ret_diff,
            "advantages_max_abs_diff_vs_hand_gae": adv_diff,
            "matches_hand_gae": bool(ret_diff < 1e-6 and adv_diff < 1e-6),
            "timeout_bootstrap_source_uses_transition_values_times_time_outs": bool(
                "self.transition.rewards += self.gamma * torch.squeeze(" in src_step and "extras[\"time_outs\"]" in src_step
            ),
            "timeout_bootstrap_note": "stock rsl_rl adds gamma * transition.values (V(s_t)) * time_outs to reward; with dones/timeout done mask, next_is_not_terminal=0 at that step; no timeout events occurred in Stage1 iterations1-13 (episode_step<=312<780), so this path did not affect Iteration13.",
            "advantage_normalization_note": "normalize_advantage_per_mini_batch=false => stock compute_returns normalizes all rollout advantages to mean0/std1 with std+1e-8; actor loss uses normalized advantage; critic loss uses raw returns.",
        }
    except Exception as exc:
        return {"error": repr(exc)}


def adaptive_lr_audit(metrics):
    table = []
    for r in metrics:
        it = int(r["iteration"])
        s = _f(r.get("learning_rate_start")); e = _f(r.get("learning_rate"))
        ratio = e / s if s and s > 0 else float("nan")
        # net exponent wrt 1.5 (if not clipped)
        net_exp = math.log(ratio) / math.log(1.5) if ratio > 0 else float("nan")
        table.append({
            "iteration": it, "learning_rate_start": s, "learning_rate_end": e,
            "ratio_end_over_start": ratio, "net_1.5_power": net_exp,
            "approx_kl_min": _f(r.get("approx_kl_min")), "approx_kl_mean": _f(r.get("approx_kl_mean")),
            "approx_kl_max": _f(r.get("approx_kl_max")), "minibatch_count": _f(r.get("approx_kl_minibatch_count")),
            "touched_lower_1e-5": bool(abs(e - 1e-5) < 1e-12 or (s <= 1e-5 * (1 + 1e-9) and ratio <= 1.0)),
            "touched_upper_1e-2": bool(abs(e - 1e-2) < 1e-12),
            "per_minibatch_lr_sequence_logged": False,
            "per_minibatch_trigger_count": "UNAVAILABLE_NOT_LOGGED",
        })
    return table


def main():
    EV = EVID.verify_frozen()
    metrics = _read_csv(STAGE1 / "STAGE1_TRAINING_METRICS.csv")
    rewards_iter = _read_csv(STAGE1 / "STAGE1_REWARD_COMPONENTS.csv")
    steps = _read_csv(RUN / "logs/metrics_step.csv")
    tele_rows = _read_csv(RUN / "telemetry/metrics_telemetry_iteration.csv")
    norm_rows = _read_csv(RUN / "telemetry/normalizer_dims.csv")
    summary = _load_json(RUN / "summary.json")
    stop = _load_json(RUN / "STOP_REASON.json")
    preflight = _load_json(RUN / "preflight/preflight_report.json")
    for r in steps:
        r["_phase"] = phase_of(int(float(r["global_step"])))
    # Validate no resets before iter13 so phase mapping is exact
    phase_map_valid = all(
        abs(_f(r.get("episode_length_mean")) - _f(r.get("global_step"))) < 1e-6 and _f(r.get("safety_termination_count")) == 0 and _f(r.get("timeout_count")) == 0
        for r in steps
    )
    it13 = [r for r in steps if int(float(r["iteration"])) == 13]
    it12 = [r for r in steps if int(float(r["iteration"])) == 12]
    assert len(it13) == 24 and phase_map_valid
    # normalizer phase stats at iter13
    it13_norm = [r for r in norm_rows if int(float(r["iteration"])) == 13]
    phase_norm = {}
    for m in ("actor", "critic"):
        dims = {r["phase_name"]: r for r in it13_norm if r["model"] == m and r["is_phase"] == "1"}
        phase_norm[m] = {p: {"mean": _f(dims[p]["mean"]) if p in dims else None, "std": _f(dims[p]["std"]) if p in dims else None,
                             "phase_unvisited": (dims[p]["phase_unvisited"] == "1") if p in dims else None} for p in PHASES}
    # phase distribution rows
    phase_rows = []
    total_env_steps = 24 * 64
    for p in PHASES:
        sub = [r for r in it13 if r["_phase"] == p]
        cnt = len(sub) * 64
        row = {
            "phase": p, "sample_env_steps": cnt, "step_count": len(sub), "rollout_fraction": cnt / total_env_steps,
            "reward_total_mean": _stats([_f(r["reward_total_mean"]) for r in sub])["mean"],
            "reward_total_std": _stats([_f(r["reward_total_mean"]) for r in sub])["std"],
            "reward_total_min": _stats([_f(r["reward_total_mean"]) for r in sub])["min"],
            "reward_total_max": _stats([_f(r["reward_total_mean"]) for r in sub])["max"],
        }
        for c in COMPONENTS:
            row[f"reward_{c}_mean"] = _stats([_f(r[f"reward_{c}_mean"]) for r in sub])["mean"]
        row["contact_gate_true_count_mean"] = _stats([_f(r["contact_gate_true_count"]) for r in sub])["mean"]
        row["slot_valid_count_mean"] = _stats([_f(r["slot_valid_count"]) for r in sub])["mean"]
        row["slot_invalid_count_mean"] = _stats([_f(r["slot_invalid_count"]) for r in sub])["mean"]
        row["safety_termination_count_mean"] = _stats([_f(r["safety_termination_count"]) for r in sub])["mean"]
        row["timeout_count_mean"] = _stats([_f(r["timeout_count"]) for r in sub])["mean"]
        row["phase_onehot_normalizer_mean_actor"] = phase_norm["actor"][p]["mean"]
        row["phase_onehot_normalizer_std_actor"] = phase_norm["actor"][p]["std"]
        row["obs_raw_mean_per_phase"] = "UNAVAILABLE_NOT_LOGGED"
        row["obs_raw_std_per_phase"] = "UNAVAILABLE_NOT_LOGGED"
        row["return_target_mean"] = "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED"
        row["return_target_std"] = "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED"
        row["return_target_min"] = "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED"
        row["return_target_max"] = "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED"
        row["value_prediction_mean"] = "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED"
        row["value_prediction_std"] = "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED"
        row["value_prediction_min"] = "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED"
        row["value_prediction_max"] = "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED"
        row["advantage_mean"] = "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED"
        row["advantage_std"] = "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED"
        row["advantage_min"] = "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED"
        row["advantage_max"] = "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED"
        row["value_loss_per_phase"] = "UNAVAILABLE_MINIBATCH_MIXES_PHASES"
        row["actor_grad_norm_per_phase"] = "UNAVAILABLE_MINIBATCH_MIXES_PHASES"
        row["critic_grad_norm_per_phase"] = "UNAVAILABLE_MINIBATCH_MIXES_PHASES"
        row["availability_note"] = "Phase sample/reward stats from Step13-24 logs (per-step env means); raw obs/return/value/advantage/minibatch metrics not logged; normalizer phase mean is cumulative obs normalizer (phase one-hot observations are from next control step due env.step→obs ordering)."
        phase_rows.append(row)
    write_csv(HERE / "STAGE1_1_PHASE_DISTRIBUTION.csv", phase_rows)

    # reward distribution rows
    rew_rows = []
    for p in ("B_transfer", "B_hold", "ALL"):
        sub = it13 if p == "ALL" else [r for r in it13 if r["_phase"] == p]
        for comp in ["total"] + COMPONENTS:
            col = "reward_total_mean" if comp == "total" else f"reward_{comp}_mean"
            st = _stats([_f(r[col]) for r in sub])
            rew_iter = next(r for r in rewards_iter if int(float(r["iteration"])) == 13)
            weighted = None
            if p == "B_hold" and comp == "total": weighted = _f(rew_iter.get("b_hold_reward_total_mean"))
            elif p == "B_hold": weighted = _f(rew_iter.get(f"b_hold_reward_{comp}_mean"))
            elif p == "ALL": weighted = _f(rew_iter.get(col))
            elif comp != "total": weighted = None
            rew_rows.append({
                "phase_or_scope": p, "component": comp,
                "step_mean_of_env_means": st["mean"], "step_env_mean_std": st["std"],
                "step_env_mean_min": st["min"], "step_env_mean_max": st["max"], "step_count": st["n"],
                "b_hold_env_step_weighted_mean_from_iteration_csv": weighted if weighted is not None else "",
            })
    # contact gate / terminal bonus explicit rows
    for p in ("B_transfer", "B_hold", "ALL"):
        sub = it13 if p == "ALL" else [r for r in it13 if r["_phase"] == p]
        cnt = len(sub) * 64
        gate_true = sum(_f(r["contact_gate_true_count"]) for r in sub)
        rew_rows.append({
            "phase_or_scope": p, "component": "contact_gate_true_fraction",
            "step_mean_of_env_means": gate_true / cnt if cnt else None, "step_env_mean_std": 0.0 if cnt else None,
            "step_env_mean_min": min(_f(r["contact_gate_true_count"]) for r in sub) / 64 if sub else None,
            "step_env_mean_max": max(_f(r["contact_gate_true_count"]) for r in sub) / 64 if sub else None,
            "step_count": len(sub),
            "b_hold_env_step_weighted_mean_from_iteration_csv": "",
        })
        rew_rows.append({
            "phase_or_scope": p, "component": "terminal_bonus",
            "step_mean_of_env_means": 0.0 if sub else None, "step_env_mean_std": 0.0 if sub else None,
            "step_env_mean_min": 0.0 if sub else None, "step_env_mean_max": 0.0 if sub else None,
            "step_count": len(sub), "b_hold_env_step_weighted_mean_from_iteration_csv": "",
        })
    write_csv(HERE / "STAGE1_1_REWARD_DISTRIBUTION.csv", rew_rows)

    # return/value/advantage distribution (available reward stats + explicit unavailable)
    rv_rows = []
    gamma = 0.995
    # reward-only discounted sum of 24 step-mean rewards from each step (NOT per-env GAE target)
    r_iter = [_f(r["reward_total_mean"]) for r in it13]
    proxy = []
    for t in range(len(r_iter)):
        val = 0.0; disc = 1.0
        for k in range(t, len(r_iter)):
            val += disc * r_iter[k]; disc *= gamma
        proxy.append(val)
    for p in PHASES + ["ALL"]:
        if p == "ALL":
            idx = list(range(len(it13)))
        else:
            idx = [i for i, r in enumerate(it13) if r["_phase"] == p]
        sub = [it13[i] for i in idx]
        rtot = _stats([_f(r["reward_total_mean"]) for r in sub])
        px = _stats([proxy[i] for i in idx])
        rv_rows.append({
            "phase_or_scope": p, "sample_env_steps": len(sub) * 64,
            "reward_mean": rtot["mean"], "reward_std": rtot["std"], "reward_min": rtot["min"], "reward_max": rtot["max"],
            "reward_only_discounted_step_mean_proxy_mean": px["mean"],
            "reward_only_discounted_step_mean_proxy_std": px["std"],
            "reward_only_discounted_step_mean_proxy_min": px["min"],
            "reward_only_discounted_step_mean_proxy_max": px["max"],
            "proxy_note": "Discounted sum of actual 24 step-level env-mean rewards (gamma=0.995) from each step; NOT per-env GAE return target/value prediction",
            "return_target_mean/std/min/max": "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED",
            "value_prediction_mean/std/min/max": "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED",
            "advantage_mean/std/min/max": "UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED",
            "value_loss_iter13_mean": _f(next(r for r in metrics if int(r["iteration"]) == 13)["value_loss_mean"]),
            "value_loss_iter13_last_minibatch": _f(next(r for r in metrics if int(r["iteration"]) == 13)["value_loss_last_minibatch"]),
            "actor_grad_pre_iter13_max_mean": [
                _f(next(r for r in metrics if int(r["iteration"]) == 13)["actor_grad_norm_preclip"]),
                _f(next(r for r in metrics if int(r["iteration"]) == 13)["actor_grad_norm_preclip_mean"])],
            "critic_grad_pre_iter13_max_mean": [
                _f(next(r for r in metrics if int(r["iteration"]) == 13)["critic_grad_norm_preclip"]),
                _f(next(r for r in metrics if int(r["iteration"]) == 13)["critic_grad_norm_preclip_mean"])],
        })
    write_csv(HERE / "STAGE1_1_RETURN_VALUE_DISTRIBUTION.csv", rv_rows)

    # minibatch gradients CSV
    mb_rows = []
    for r in metrics:
        it = int(r["iteration"])
        mb_rows.append({
            "scope": "iteration_aggregate_actual", "iteration": it,
            "minibatch_index": "", "epoch": "", "minibatch_count": int(_f(r["approx_kl_minibatch_count"])),
            "actor_grad_pre_max": _f(r.get("actor_grad_norm_preclip")),
            "actor_grad_pre_mean": _f(r.get("actor_grad_norm_preclip_mean")),
            "actor_grad_post_max": _f(r.get("actor_grad_norm_postclip")),
            "actor_grad_post_mean": _f(r.get("actor_grad_norm_postclip_mean")),
            "critic_grad_pre_max": _f(r.get("critic_grad_norm_preclip")),
            "critic_grad_pre_mean": _f(r.get("critic_grad_norm_preclip_mean")),
            "critic_grad_post_max": _f(r.get("critic_grad_norm_postclip")),
            "critic_grad_post_mean": _f(r.get("critic_grad_norm_postclip_mean")),
            "value_loss_mean": _f(r.get("value_loss_mean")),
            "value_loss_last_minibatch": _f(r.get("value_loss_last_minibatch")),
            "approx_kl_min": _f(r.get("approx_kl_min")), "approx_kl_mean": _f(r.get("approx_kl_mean")),
            "approx_kl_max": _f(r.get("approx_kl_max")),
            "availability_note": "Actual iteration aggregate from TelemetryPPO: grad_pre_max=max across 20 minibatches; grad_pre_mean=mean across 20 minibatches; value_loss_mean=mean of 20 minibatch means; value_loss_last_minibatch=epoch5/minibatch4 (stock generator final).",
        })
    for j in range(20):
        mb_rows.append({
            "scope": "minibatch_unavailable", "iteration": 13, "minibatch_index": j,
            "epoch": "UNAVAILABLE_NOT_LOGGED", "minibatch_count": 20,
            "actor_grad_pre_max": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "actor_grad_pre_mean": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "actor_grad_post_max": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "actor_grad_post_mean": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "critic_grad_pre_max": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "critic_grad_pre_mean": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "critic_grad_post_max": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "critic_grad_post_mean": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "value_loss_mean": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "value_loss_last_minibatch": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "approx_kl_min": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "approx_kl_mean": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "approx_kl_max": "UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED",
            "availability_note": "Per-minibatch sequence/epoch order was not persisted by Stage1 telemetry; cannot identify first abnormal minibatch/epoch; not fabricated.",
        })
    write_csv(HERE / "STAGE1_1_MINIBATCH_GRADIENTS.csv", mb_rows)

    # derived analysis
    it12m = next(r for r in metrics if int(r["iteration"]) == 12)
    it13m = next(r for r in metrics if int(r["iteration"]) == 13)
    b_hold_steps = [r for r in it13 if r["_phase"] == "B_hold"]
    b_trans_steps = [r for r in it13 if r["_phase"] == "B_transfer"]
    load_b = [_f(r["reward_load_mean"]) for r in b_hold_steps]
    support_b = [_f(r["reward_support_com_mean"]) for r in b_hold_steps]
    corr = float(np.corrcoef(load_b, support_b)[0, 1]) if len(load_b) > 1 and np.std(load_b) > 0 and np.std(support_b) > 0 else None
    # boundary discontinuity
    step290 = next(r for r in steps if int(float(r["global_step"])) == 290)
    step291 = next(r for r in steps if int(float(r["global_step"])) == 291)
    boundary = {
        "step290_phase": step290["_phase"], "step291_phase": step291["_phase"],
        "step290_total": _f(step290["reward_total_mean"]), "step291_total": _f(step291["reward_total_mean"]),
        "total_jump": _f(step291["reward_total_mean"]) - _f(step290["reward_total_mean"]),
        "step290_load": _f(step290["reward_load_mean"]), "step291_load": _f(step291["reward_load_mean"]),
        "step290_support": _f(step290["reward_support_com_mean"]), "step291_support": _f(step291["reward_support_com_mean"]),
    }
    # iteration aggregates from metrics
    iteration_summary = {}
    for r in metrics:
        it = int(r["iteration"])
        iteration_summary[str(it)] = {
            "reward_total_mean": _f(r.get("reward_total_mean")), "value_loss_mean": _f(r.get("value_loss_mean")),
            "value_loss_last_minibatch": _f(r.get("value_loss_last_minibatch")),
            "critic_grad_norm_preclip": _f(r.get("critic_grad_norm_preclip")),
            "critic_grad_norm_preclip_mean": _f(r.get("critic_grad_norm_preclip_mean")),
            "actor_grad_norm_preclip": _f(r.get("actor_grad_norm_preclip")),
            "actor_grad_norm_preclip_mean": _f(r.get("actor_grad_norm_preclip_mean")),
            "approx_kl_min": _f(r.get("approx_kl_min")), "approx_kl_mean": _f(r.get("approx_kl_mean")),
            "approx_kl_max": _f(r.get("approx_kl_max")),
            "learning_rate_start": _f(r.get("learning_rate_start")), "learning_rate_end": _f(r.get("learning_rate")),
            "policy_std_mean": _f(r.get("policy_std_mean")), "entropy_mean": _f(r.get("entropy_mean")),
            "explained_variance": _f(r.get("explained_variance")),
            "actor_obs_normalizer_count": _f(r.get("actor_obs_normalizer_count")),
            "critic_obs_normalizer_count": _f(r.get("critic_obs_normalizer_count")),
            "actor_obs_normalizer_numeric_anomaly": _f(r.get("actor_obs_normalizer_numeric_anomaly")),
            "critic_obs_normalizer_numeric_anomaly": _f(r.get("critic_obs_normalizer_numeric_anomaly")),
            "b_hold_env_steps": int(_f(r.get("b_hold_env_steps_this_iter"), 0)),
            "episodes_completed": int(_f(r.get("episodes_completed_this_iter"), 0)),
            "safety_termination_rate": _f(r.get("safety_termination_rate_per_env_step")),
            "review_flags": r.get("review_flags_this_iter"), "hard_stop_reason": r.get("hard_stop_reason_this_iter"),
        }
    # normalizer verification
    phase_mean_actor = [phase_norm["actor"][p]["mean"] for p in PHASES]
    phase_mean_sum_actor = float(sum(phase_mean_actor)) if all(x is not None for x in phase_mean_actor) else None
    phase_mean_sum_critic = float(sum(phase_norm["critic"][p]["mean"] for p in PHASES))
    norm_anomaly_actor = [r["obs_name"] for r in it13_norm if r["model"] == "actor" and (r["finite"] != "1")]
    norm_anomaly_critic = [r["obs_name"] for r in it13_norm if r["model"] == "critic" and (r["finite"] != "1")]
    checkpoint_audit = audit_checkpoints()
    gae_check = synthetic_gae_code_check()
    adaptive = adaptive_lr_audit(metrics)
    it13_adaptive = next(x for x in adaptive if x["iteration"] == 13)
    # Verify phase one-hot normalizer count/means from cumulative samples including next-step obs
    norm_rows_actor_it13 = [r for r in it13_norm if r["model"] == "actor"]
    diag = {
        "gate": "Stage 1.1 offline diagnosis (no optimizer update, no simulation, no training)",
        "timestamp": datetime.now().isoformat(),
        "evidence": {
            "stage1_run": str(RUN), "stage1_summary_sha256": EVID.sha(RUN / "summary.json"),
            "stage1_stop_reason_sha256": EVID.sha(RUN / "STOP_REASON.json"),
            "frozen_verification": EV,
        },
        "iteration12": iteration_summary["12"],
        "iteration13": iteration_summary["13"],
        "iteration_summary_all": iteration_summary,
        "phase_map_exact_without_reset": phase_map_valid,
        "iteration13_phase_env_steps": {"B_transfer": len(b_trans_steps) * 64, "B_hold": len(b_hold_steps) * 64, "total": 24 * 64, "B_hold_fraction": len(b_hold_steps) * 64 / (24 * 64)},
        "iteration13_phase_step_bounds": {"B_transfer_global_steps": [289, 290], "B_hold_global_steps": [291, 312], "episode_len_range": [289, 312], "timeouts": 0, "safety_terminations": 0},
        "iteration13_reward_summary": {
            "all_phase_total_mean": iteration_summary["13"]["reward_total_mean"],
            "iter12_total_mean": iteration_summary["12"]["reward_total_mean"],
            "delta_total": iteration_summary["13"]["reward_total_mean"] - iteration_summary["12"]["reward_total_mean"],
            "b_hold_env_step_weighted_components": next(r for r in rewards_iter if int(r["iteration"]) == 13),
            "b_hold_step_reward_total_stats": _stats([_f(r["reward_total_mean"]) for r in b_hold_steps]),
            "b_hold_step_load_stats": _stats(load_b), "b_hold_step_support_stats": _stats(support_b),
            "b_hold_load_support_step_mean_pearson_r": corr,
            "boundary_step290_to291": boundary,
            "contact_gate_true_all_iter13_steps": bool(all(_f(r["contact_gate_true_count"]) == 64 for r in it13)),
            "slot_valid_all_iter13_steps": bool(all(_f(r["slot_valid_count"]) == 64 for r in it13)),
            "slot_invalid_all_iter13_steps": bool(all(_f(r["slot_invalid_count"]) == 0 for r in it13)),
            "terminal_bonus_possible": False,
            "terminal_bonus_note": "No episode completed (episode_length 289-312<780; timeout=0; safety=0; no A_return/center), reward_return_mean=0 every step; terminal bonus not triggered.",
            "load_support_note": "Both load band and support_com are positive B_hold shaping terms and both increase when right load is lower / left support higher; iter13 step means support nearly saturated 2.308-2.317 while load varies 2.409-2.872; Pearson r computed across 22 B_hold step env-means; sum before penalties ~4.9.",
        },
        "iteration13_minibatch_partial": {
            "critic_grad_pre_max": iteration_summary["13"]["critic_grad_norm_preclip"],
            "critic_grad_pre_mean": iteration_summary["13"]["critic_grad_norm_preclip_mean"],
            "actor_grad_pre_max": iteration_summary["13"]["actor_grad_norm_preclip"],
            "actor_grad_pre_mean": iteration_summary["13"]["actor_grad_norm_preclip_mean"],
            "value_loss_mean": iteration_summary["13"]["value_loss_mean"],
            "value_loss_last_minibatch": iteration_summary["13"]["value_loss_last_minibatch"],
            "approx_kl_min/mean/max": [iteration_summary["13"]["approx_kl_min"], iteration_summary["13"]["approx_kl_mean"], iteration_summary["13"]["approx_kl_max"]],
            "minibatch_count": 20,
            "per_minibatch_data_available": False,
            "multi_minibatch_note": "critic pre-clip grad mean=65.04 vs max=447.77 across 20 minibatches (sum of 20 norms=1300.83; max alone447.77 leaves 853.06 across other 19); not solely one outlier; exact per-minibatch/epoch sequence not logged; last minibatch value_loss=1282.44 (close to mean1292.51) indicates anomaly persisted to final minibatch (epoch5 minibatch4).",
        },
        "normalizer_iter13": {
            "count_actor": iteration_summary["13"]["actor_obs_normalizer_count"], "count_critic": iteration_summary["13"]["critic_obs_normalizer_count"],
            "expected_count": 13 * 1536,
            "phase_mean_sum_actor": phase_mean_sum_actor, "phase_mean_sum_critic": phase_mean_sum_critic,
            "phase_stats": phase_norm,
            "nonfinite_dims_actor": norm_anomaly_actor, "nonfinite_dims_critic": norm_anomaly_critic,
            "critic_zero_std_nonphase_dims": [r["obs_name"] for r in norm_rows_actor_it13 if False] + [r["obs_name"] for r in it13_norm if r["model"] == "critic" and r["is_phase"] == "0" and _f(r["std"]) == 0],
            "phase_note": "Cumulative normalizer means of 9 phase one-hot dims sum to 1.0; phases B_return/A_hold2/A_return/center never observed -> mean0/std0/phase_unvisited=1 (not numeric anomaly); phase one-hot observations are from next control step due env.step→obs ordering, so B_hold normalizer mean fraction 0.073718 corresponds 23×64 next-obs samples while rollout reward phase sample count is22×64=1408.",
        },
        "checkpoint_audit": checkpoint_audit,
        "adaptive_lr_table": adaptive,
        "iteration13_adaptive_lr": it13_adaptive,
        "gae_audit": {
            "config_gamma": 0.995, "config_lam": 0.95,
            "config_learning_rate": 0.0003, "schedule": "adaptive", "desired_kl": 0.01,
            "epochs": 5, "minibatches": 4, "max_grad_norm": 1.0,
            "advantage_normalization": "normalize_advantage_per_mini_batch=false => global rollout advantage normalization mean0/std1 (std+1e-8) in stock compute_returns; critic loss uses raw returns, not normalized advantages",
            "value_clipping": "use_clipped_value_loss=true, clip_param=0.2; stock PPO computes value_clipped=batch.values+clamp(values-batch.values,-0.2,0.2) and max of clipped/unclipped squared errors; executed by stock code; per-minibatch values/returns not logged",
            "timeout_count_iterations1_13": 0, "safety_termination_count_iterations1_13": 0, "completed_episodes_iterations1_13": 0,
            "episode_step_at_iter13_end": 312,
            "auto_reset_triggered_before_hard_stop": False,
            "phase_transition_B_transfer_to_B_hold": "deterministic schedule at global step291; no reset/termination; phase one-hot reward phase_ids exact",
            "actual_returns_values_advantages_logged": False,
            "actual_rollout_storage_dumped": False,
            "synthetic_code_check": gae_check,
            "note": "GAE/return targets/values/advantages for iter13 cannot be recomputed from actual rollout because storage tensors were not saved and no model_13 checkpoint exists; must be labeled C/unavailable. Reward-only scale + exact code check give hypotheses only.",
        },
        "reward_v1_audit": {
            "reward_module": "frozen Gate4.1 reward_v1.py (SHA 95242991c1a3156ccb6966e7b3fb0a73b3d4901131e9acfef761d39e245a5e03)",
            "components_iter13_b_hold": next(r for r in rewards_iter if int(r["iteration"]) == 13),
            "load_support_correlation_B_hold_step_means": corr,
            "boundary_discontinuity": boundary,
            "illegal_or_extreme_reward_found": False,
            "all_reward_components_finite": bool(all(np.isfinite(np.asarray([_f(r[f"reward_{c}_mean"]) for c in COMPONENTS + ["total"]], dtype=float)).all() for r in it13)),
            "contact_gate_blocked_steps": int(sum(64 - _f(r["contact_gate_true_count"]) for r in it13)),
            "terminal_bonus_triggered": False,
            "scale_finding": "First B_hold rollout creates abrupt positive reward level: step290→291 total -0.2704→+4.8931 (+5.1635); B_hold env-step weighted total 3.9941 (load2.6211+support2.3124+positives before negative terms); prior iter1-12 total mean -0.0293..-0.5067; all rewards finite/expected; load+support both positive in B_hold and support near max 2.3475.",
        },
        "summary_status": summary.get("status"), "stop_reason": stop,
        "preflight_all_passed": preflight.get("all_passed"),
        "limitations": [
            "Stage1 telemetry did not save rollout storage (per-transition obs/values/returns/advantages/dones), per-minibatch metric sequence/epoch, per-phase obs/reward-per-env distributions, or model_0..13 checkpoint at hard stop; only model_0 (initial) and iteration logs/CSV exist.",
            "Therefore questions requiring exact iter13 return/value/advantage distributions, first abnormal minibatch/epoch, per-minibatch phase correlation cannot be answered from observed data; marked unavailable/C rather than fabricated.",
        ],
    }
    (HERE / "analysis/stage1_1_diagnosis.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False))
    return diag


if __name__ == "__main__":
    d = main()
    print("STAGE1_1_DIAG_DONE", HERE / "analysis/stage1_1_diagnosis.json")
    print("iter12 value_loss", d["iteration12"]["value_loss_mean"], "critic grad", d["iteration12"]["critic_grad_norm_preclip"])
    print("iter13 value_loss", d["iteration13"]["value_loss_mean"], "critic grad max/mean", d["iteration13"]["critic_grad_norm_preclip"], d["iteration13"]["critic_grad_norm_preclip_mean"], "actor max/mean", d["iteration13"]["actor_grad_norm_preclip"], d["iteration13"]["actor_grad_norm_preclip_mean"])
    print("B_hold env-steps", d["iteration13_phase_env_steps"], "load-support corr", d["iteration13_reward_summary"]["b_hold_load_support_step_mean_pearson_r"])
    print("boundary", d["iteration13_reward_summary"]["boundary_step290_to291"])
    print("gae check", d["gae_audit"]["synthetic_code_check"])
    print("adaptive iter13", d["iteration13_adaptive_lr"])
    print("checkpoint adapt", {k:{kk:v.get(kk) for kk in ("iter","actor_normalizer_count","optimizer_lr_param_group","restore_probe_actor_output_max_abs_diff","stock_ppo_load_optimizer_param_group_lr","stock_ppo_load_alg_learning_rate_scalar","adaptive_lr_scalar_matches_optimizer_after_load")} for k,v in d["checkpoint_audit"].items()})
