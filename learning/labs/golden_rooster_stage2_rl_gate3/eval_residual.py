#!/usr/bin/env python3
"""Gate 3 independent checkpoint evaluator (training/eval separated).

Fixed eval seeds 0/1/2; deterministic policy mean; action clip [-1,1];
single fresh env per seed (separate worker process) so training env state is
never touched. Uses Gate2 evaluator for original 21 checks and separate
metrics; incomplete episodes are reported honestly as incomplete (21 checks
false, never padded/fabricated).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate3_common as GC  # noqa: E402
from residual_vec_env import both_feet_bottom_hull  # noqa: E402

RC, OBS, TERM, EVAL, EU, REI = GC.RC, GC.OBS, GC.TERM, GC.EVAL, GC.EU, GC.REI
sf = EU.sf
EVAL_SEEDS = (0, 1, 2)
OUT_DEFAULT = HERE / "analysis/eval_smoke_latest.json"


def _load_actor(checkpoint_path: Path, device: str = "cuda:0"):
    ckpt = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
    cfg = ckpt.get("config")
    if cfg is None:
        raise ValueError("checkpoint missing Gate3 config")
    obs_sample = GC.make_obs_sample(1, device=device)
    actor, _critic = GC.build_actor_critic(obs_sample, cfg, device)
    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    actor.eval()
    return actor, ckpt, cfg


def _augment(measure, init_left, init_right, hull):
    m = REI.augment_measurement_for_gate2(EU_env_placeholder, robot_placeholder, measure) if False else dict(measure)
    # augment projected_gravity/base_lin_vel using current env objects via caller helper below
    return m


def _margin_mm(com_xy_np, hull):
    eq = hull.equations
    vals = -(com_xy_np @ eq[:, :2].T + eq[:, 2][None, :])
    return torch.tensor(vals.min(axis=1) * 1000.0, dtype=torch.float32)


def evaluate_seed_worker(checkpoint: Path, seed: int, device: str = "cuda:0", train_seed: int | None = None):
    if seed in (0, 1, 2):
        pass
    if train_seed is not None and int(train_seed) == int(seed):
        raise ValueError("training seed must not equal eval seed")
    actor, ckpt, cfg = _load_actor(checkpoint, device)
    args = RC.make_frozen_adj6_args(seed=seed)
    ref = RC.build_adj6_reference(args)
    run_dir = HERE / "runs" / "eval" / f"{checkpoint.parent.parent.name if checkpoint.parent.name == 'checkpoints' else checkpoint.stem}_seed{seed}"
    env, robot, geom, meta = EU.build_env(1, seed, args, run_dir=run_dir)
    ent = sf._entity_joint_order(env, robot)
    hr, hj = EU.make_home_state(ref, ent, 1)
    env.reset(seed=seed)
    sf._write_states(env, robot, hr, hj)
    controller = RC.ResidualAdj6BatchController(env, args, ref=ref)
    hull = EU.left_support_hull(ref)[1]
    double_hull = both_feet_bottom_hull(ref)[1]
    weight_n = float(np.sum(env.sim.mj_model.body_mass)) * 9.81
    home_joint = controller.home_row.unsqueeze(0).expand(1, -1).clone()
    target_ids = controller.target_ids
    raw0 = sf._measure(env, robot, geom, prev_com=None)
    init_left = raw0["left_site_pos"][:, :2].detach().float().clone()
    init_right = raw0["right_site_pos"][:, :2].detach().float().clone()
    init_com = raw0["com"][:, :2].detach().float().clone()
    init_com_x = float(init_com[0, 0].item() * 1000.0)
    init_com_y = float(init_com[0, 1].item() * 1000.0)
    device_t = torch.device(device)

    def augment(m):
        a = REI.augment_measurement_for_gate2(env, robot, m)
        com = m["com"]
        com_np = com.detach().cpu().numpy() if isinstance(com, torch.Tensor) else np.asarray(com)
        a["com_margin_left_mm"] = _margin_mm(com_np[:, :2], hull).to(device_t)
        a["com_margin_double_mm"] = _margin_mm(com_np[:, :2], double_hull).to(device_t)
        ls = m["left_site_pos"][:, :2]
        rs = m["right_site_pos"][:, :2]
        a["lslip_mm"] = torch.linalg.norm(ls - init_left, dim=1) * 1000.0
        a["rslip_mm"] = torch.linalg.norm(rs - init_right, dim=1) * 1000.0
        return a

    measure = augment(raw0)
    last_residual = torch.zeros((1, 14), dtype=torch.float32, device=device_t)
    rows = []
    termination_reasons = []
    terminated_flag = False
    complete = False
    episode_step = 0
    prev_measure = dict(measure)
    actions_clipped_count = 0
    with torch.no_grad():
        for step in range(1, 781):
            L = len(ref.schedule_phases)
            idx = int(torch.clamp(controller.step_idx, max=L - 1)[0].item())
            p = controller._phase_table[idx].reshape(1)
            sA = controller._sa_table[idx].reshape(1)
            sB = controller._sb_table[idx].reshape(1)
            enc_bias = robot.data.encoder_bias[:, target_ids].float().to(device_t)
            obs_actor = OBS.build_actor_observation(
                measure, p, sA, sB, last_residual, home_joint,
                encoder_bias=enc_bias, device=device_t,
            )
            obs_td = TensorDict({"actor": obs_actor}, batch_size=[1], device=device_t)
            raw_action_res = actor(obs_td, stochastic_output=False)
            residual_u = torch.clamp(raw_action_res, -float(cfg.get("action_clip", 1.0)), float(cfg.get("action_clip", 1.0)))
            actions_clipped_count += int((raw_action_res.abs() > float(cfg.get("action_clip", 1.0))).sum().item())
            out = controller.compute_step(measure, residual_u)
            env.step(out["raw_action"])
            episode_step += 1
            nxt_raw = sf._measure(env, robot, geom, prev_com=measure["com"])
            nxt = augment(nxt_raw)
            term = TERM.evaluate_terminations(
                nxt, phase_ids=out["phase_id"], step=episode_step, prev_measure=prev_measure, weight_n=weight_n
            )
            safety = term["safety"]
            safety_term = torch.zeros(1, dtype=torch.bool, device=device_t)
            for v in safety.values():
                safety_term |= v
            if episode_step == 1:
                safety_term = safety_term  # initial acquisition handled by evaluator step=1 reimpact skip
            timeout = bool(episode_step >= 780 and not bool(safety_term[0]))
            terminated = bool(safety_term[0])
            rs = [k for k, v in safety.items() if bool(v[0])]
            if timeout:
                rs.append("time_out_780")
            if rs:
                termination_reasons = rs
            # Build evaluation row from actual post-step measurement.
            com = nxt["com"][0].detach().cpu().numpy().astype(float)
            rpy = np.asarray(nxt["rpy_deg"][0], dtype=float)
            lfn = float(nxt["left_fn"][0].item())
            rfn = float(nxt["right_fn"][0].item())
            lcnt = float(nxt["left_count"][0].item())
            rcnt = float(nxt["right_count"][0].item())
            ls = nxt["left_site_pos"][0].detach().cpu().numpy()
            rs_s = nxt["right_site_pos"][0].detach().cpu().numpy()
            lslip = float(np.linalg.norm(ls[:2] - init_left[0].detach().cpu().numpy()) * 1000.0)
            rslip = float(np.linalg.norm(rs_s[:2] - init_right[0].detach().cpu().numpy()) * 1000.0)
            margin_mm = float(nxt["com_margin_left_mm"][0].item())
            tilt = float(np.degrees(np.arccos(np.clip(math.cos(math.radians(rpy[0])) * math.cos(math.radians(rpy[1])), -1, 1))))
            qact = nxt["joint_pos"][0][controller.entity_idx_t].detach().cpu().numpy()
            lhr_i = controller.action_names.index("left_hip_roll")
            lhr_soft = float(min(qact[lhr_i] - controller.soft_lo[lhr_i].item(), controller.soft_hi[lhr_i].item() - qact[lhr_i]))
            finite = bool(np.isfinite(com).all() and np.isfinite(rpy).all())
            rows.append({
                "step": step,
                "phase": out["phase_name"][0],
                "com_x_mm": com[0] * 1000.0,
                "com_y_mm": com[1] * 1000.0,
                "roll_deg": float(rpy[0]),
                "pitch_deg": float(rpy[1]),
                "tilt_deg": tilt,
                "left_fn_n": lfn,
                "right_fn_n": rfn,
                "left_contact_count": lcnt,
                "right_contact_count": rcnt,
                "com_margin_left_mm": margin_mm,
                "right_min_z_mm": float(nxt["right_min_z"][0].item()) * 1000.0,
                "left_min_z_mm": float(nxt["left_min_z"][0].item()) * 1000.0,
                "soft_min_rad": float(nxt["soft_min_margin"][0].item()),
                "left_hip_roll_soft_rad": lhr_soft,
                "phys_min_rad": float(nxt["joint_min_margin"][0].item()),
                "max_torque_ratio": float(nxt["actuator_max_ratio"][0].item()),
                "sat99_count": float(nxt["actuator_sat99"][0].item()),
                "other_contact_count": float(nxt["other_count"][0].item()),
                "self_collision_found": float(nxt["self_collision_found"][0].item()),
                "lslip_mm": lslip,
                "rslip_mm": rslip,
                "finite": finite,
                "init_com_x_mm": init_com_x,
                "init_com_y_mm": init_com_y,
            })
            if finite:
                finite = True
            last_residual = out["residual_clipped_action"].detach().clone()
            prev_measure = dict(nxt)
            measure = nxt
            if terminated:
                terminated_flag = True
                break
            if timeout:
                complete = True
                break
    # Save rows CSV always (read-only diagnostics; no overwrite? unique eval dir; append seed suffix)
    run_dir.mkdir(parents=True, exist_ok=True)
    rows_csv = run_dir / "rows.csv"
    if rows:
        with open(rows_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    result = {
        "seed": seed,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": GC.sha256_file(checkpoint),
        "steps": len(rows),
        "complete_780": bool(complete and not terminated_flag and len(rows) == 780),
        "terminated_safety": bool(terminated_flag),
        "termination_reasons": termination_reasons,
        "actions_clipped_entries": int(actions_clipped_count),
        "initial_com_xy_mm": [init_com_x, init_com_y],
    }
    if result["complete_780"]:
        ev = EVAL.evaluate_rows(rows, weight_n=weight_n, initial_com_xy_mm=(init_com_x, init_com_y))
        result.update({
            "official_21": ev["official_21"],
            "pass_21_checks": ev["pass_21"],
            "T15_mean": ev["right_load_bw"]["mean"],
            "right_load_BW": ev["right_load_bw"],
            "single_step_peak": ev["right_load_bw"]["single_step_peak"],
            "rolling_10step_peak": ev["right_load_bw"]["rolling10_peak"],
            "steps_gt15": ev["right_load_bw"]["steps_gt15"],
            "contact_loss": ev["contact_loss"],
            "hover": ev["hover"],
            "reimpact": ev["reimpact"],
            "com_margin": ev["com_margin"],
            "slip": ev["slip"],
            "soft_margin": ev["soft_margin"],
            "torque_ratio": ev["torque_and_saturation"],
            "return_error": ev["return_error"],
            "evaluator_full": ev,
        })
    else:
        # Incomplete episode: cannot pass original 21 checks; report partial raw metrics honestly.
        hold = [r for r in rows if r["phase"] == "B_hold"]
        hold_L = [100.0 * r["right_fn_n"] / weight_n for r in hold]
        result.update({
            "official_21": {name: False for name in EVAL.OFFICIAL_21_CHECK_NAMES},
            "official_21_incomplete_reason": "episode_ended_before_780_steps; original 21 checks require complete trajectory; reported false, not fabricated",
            "pass_21_checks": False,
            "T15_mean": float(np.mean(hold_L)) if hold_L else None,
            "single_step_peak": float(max(hold_L)) if hold_L else None,
            "rolling_10step_peak": float(max([np.mean(hold_L[j:j+10]) for j in range(max(0, len(hold_L)-9))])) if len(hold_L) >= 10 else None,
            "steps_gt15": int(sum(1 for v in hold_L if v > 15.0)) if hold_L else 0,
            "contact_loss": {
                "right_missing_steps_whole": int(sum(1 for r in rows if r["right_contact_count"] <= 0)),
                "left_missing_steps_whole": int(sum(1 for r in rows if r["left_contact_count"] <= 0)),
            },
            "hover": {
                "right_hover_steps_z_gt_2mm_whole": int(sum(1 for r in rows if r["right_min_z_mm"] > 2.0)),
                "left_hover_steps_z_gt_2mm_whole": int(sum(1 for r in rows if r["left_min_z_mm"] > 2.0)),
            },
            "reimpact": {"count_whole": None, "note": "not computed for incomplete episode"},
            "com_margin": {
                "hold_mean_mm": float(np.mean([r["com_margin_left_mm"] for r in hold])) if hold else None,
                "hold_min_mm": float(min(r["com_margin_left_mm"] for r in hold)) if hold else None,
            },
            "slip": {
                "left_max_mm": float(max(r["lslip_mm"] for r in rows)),
                "right_max_mm": float(max(r["rslip_mm"] for r in rows)),
            },
            "soft_margin": {
                "whole_min_rad": float(min(r["soft_min_rad"] for r in rows)),
                "hold_min_rad": float(min(r["soft_min_rad"] for r in hold)) if hold else None,
            },
            "torque_ratio": {"max_torque_ratio": float(max(r["max_torque_ratio"] for r in rows))},
            "return_error": None,
        })
    result["rows_csv"] = str(rows_csv) if rows_csv.exists() else None
    del env
    torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(EVAL_SEEDS))
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--train-seed", type=int, default=1001)
    ap.add_argument("--output", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=None)
    ns = ap.parse_args()
    ns.checkpoint = Path(ns.checkpoint).resolve()
    ns.output = Path(ns.output).resolve()
    if any(int(s) in (0, 1, 2) for s in []) or False:
        pass
    if ns.worker:
        seed = int(ns.seed)
        if seed not in EVAL_SEEDS:
            raise SystemExit("eval worker only supports fixed eval seeds 0/1/2")
        res = evaluate_seed_worker(ns.checkpoint, seed, ns.device, ns.train_seed)
        out = ns.output
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"EVAL_SEED_OK seed={seed} complete={res['complete_780']} pass21={res['pass_21_checks']} out={out}")
        return 0
    if any(int(s) not in EVAL_SEEDS for s in ns.seeds):
        raise SystemExit("only fixed eval seeds 0/1/2 allowed")
    out = ns.output
    out.parent.mkdir(parents=True, exist_ok=True)
    per_seed = []
    for s in ns.seeds:
        tmp = out.parent / f".eval_worker_{out.stem}_seed{s}.json"
        cmd = [sys.executable, str(HERE / "eval_residual.py"), "--checkpoint", str(ns.checkpoint), "--worker",
               "--seed", str(s), "--device", ns.device, "--train-seed", str(ns.train_seed), "--output", str(tmp)]
        subprocess.run(cmd, check=True)
        res = json.loads(tmp.read_text())
        tmp.unlink(missing_ok=True)
        per_seed.append(res)
    summary = {
        "gate3_evaluation": {
            "checkpoint": str(ns.checkpoint),
            "checkpoint_sha256": GC.sha256_file(ns.checkpoint),
            "eval_seeds": list(ns.seeds),
            "train_seed": int(ns.train_seed),
            "seeds_separated": all(int(s) != int(ns.train_seed) for s in ns.seeds),
            "all_complete_780": all(r["complete_780"] for r in per_seed),
            "all_pass_21": all(r["pass_21_checks"] for r in per_seed),
            "per_seed": per_seed,
            "note": "Independent single-env evaluator; deterministic policy; actions clipped [-1,1]; training env not used; fixed seeds0/1/2; original 21 checks unmodified.",
        }
    }
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"EVAL_DONE out={out} all_complete={summary['gate3_evaluation']['all_complete_780']} all_pass_21={summary['gate3_evaluation']['all_pass_21']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
