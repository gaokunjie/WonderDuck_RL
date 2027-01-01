#!/usr/bin/env python3
"""Stage 1 independent evaluator (fresh worker process per eval seed 0/1/2).

Does NOT import training trainer or Gate4.2 training env; builds fresh single
env/controller from frozen Gate2/Gate3 interfaces, runs deterministic actor
mean, full 780 steps, and evaluates frozen Gate2 evaluator (original 21 checks).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
GATE2 = LABS / "golden_rooster_stage2_rl_gate2"
GATE3 = LABS / "golden_rooster_stage2_rl_gate3"
for p in (str(HERE), str(GATE3), str(GATE2)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gate3_common as GC  # noqa: E402
import evaluator as EV  # noqa: E402
import stage1_evidence as EVID  # noqa: E402

RC, OBS, TERM, EU, REI = GC.RC, GC.OBS, GC.TERM, GC.EU, GC.REI
sf = EU.sf
EVAL_SEEDS = (0, 1, 2)


def both_feet_bottom_hull(ref):
    """Pure local helper (no import of training env modules)."""
    cm, cd, hq = ref.cpu_model, ref.cpu_data, ref.home_qpos
    cd.qpos[:] = hq
    mujoco.mj_forward(cm, cd)
    all_pts = []
    for name in ("left_foot_collision", "right_foot_collision"):
        gid = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_GEOM, name)
        mid = cm.geom_dataid[gid]
        V = cm.mesh_vert[cm.mesh_vertadr[mid]:cm.mesh_vertadr[mid] + cm.mesh_vertnum[mid]]
        V = V @ cd.geom_xmat[gid].reshape(3, 3).T + cd.geom_xpos[gid]
        pts = V[V[:, 2] <= V[:, 2].min() + 1e-3][:, :2]
        all_pts.append(pts)
    pts = np.asarray(np.concatenate(all_pts, axis=0), dtype=np.float64)
    h = ConvexHull(pts)
    return pts[h.vertices], h


def _margin_mm(com_xy_np, hull):
    eq = hull.equations
    vals = -(com_xy_np @ eq[:, :2].T + eq[:, 2][None, :])
    return torch.tensor(vals.min(axis=1) * 1000.0, dtype=torch.float32)


def _load_actor(checkpoint_path: Path, device: str = "cuda:0"):
    ckpt = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
    cfg = ckpt.get("config")
    if cfg is None:
        raise ValueError("checkpoint missing config")
    obs_sample = GC.make_obs_sample(1, device=device)
    actor, _critic = GC.build_actor_critic(obs_sample, cfg, device)
    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    actor.eval()
    return actor, ckpt, cfg


def evaluate_seed_worker(checkpoint: Path, seed: int, out_dir: Path, device: str = "cuda:0", train_seed: int | None = None):
    if seed not in EVAL_SEEDS:
        raise ValueError(f"eval seed must be in {EVAL_SEEDS}, got {seed}")
    if train_seed is not None and int(train_seed) == int(seed):
        raise ValueError("training seed must not equal eval seed")
    eval_dir = out_dir / f"seed{seed}"
    sim_cwd = eval_dir / "sim_cwd"
    sim_cwd.mkdir(parents=True, exist_ok=False)
    actor, ckpt, cfg = _load_actor(checkpoint, device)
    args = RC.make_frozen_adj6_args(seed=seed)
    ref = RC.build_adj6_reference(args)
    env, robot, geom, meta = EU.build_env(1, seed, args, run_dir=sim_cwd)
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
    device_t = torch.device(device)
    raw0 = sf._measure(env, robot, geom, prev_com=None)
    init_left = raw0["left_site_pos"][:, :2].detach().float().clone()
    init_right = raw0["right_site_pos"][:, :2].detach().float().clone()
    init_com = raw0["com"][:, :2].detach().float().clone()
    init_x = float(init_com[0, 0].item() * 1000.0)
    init_y = float(init_com[0, 1].item() * 1000.0)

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
    prev_measure = dict(measure)
    rows = []
    termination_reasons = []
    terminated_flag = False
    complete = False
    episode_step = 0
    action_clip = float(cfg.get("action_clip", 1.0))
    clipped = 0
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
            residual_u = torch.clamp(raw_action_res, -action_clip, action_clip)
            clipped += int((raw_action_res.abs() > action_clip).sum().item())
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
            timeout = bool(episode_step >= 780 and not bool(safety_term[0]))
            terminated = bool(safety_term[0])
            rs = [k for k, v in safety.items() if bool(v[0])]
            if timeout:
                rs.append("time_out_780")
            if rs:
                termination_reasons = rs
            com = nxt["com"][0].detach().cpu().numpy().astype(float)
            rpy = np.asarray(nxt["rpy_deg"][0], dtype=float)
            lfn = float(nxt["left_fn"][0].item()); rfn = float(nxt["right_fn"][0].item())
            lcnt = float(nxt["left_count"][0].item()); rcnt = float(nxt["right_count"][0].item())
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
                "step": step, "phase": out["phase_name"][0],
                "com_x_mm": com[0] * 1000.0, "com_y_mm": com[1] * 1000.0,
                "roll_deg": float(rpy[0]), "pitch_deg": float(rpy[1]), "tilt_deg": tilt,
                "left_fn_n": lfn, "right_fn_n": rfn,
                "left_contact_count": lcnt, "right_contact_count": rcnt,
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
                "lslip_mm": lslip, "rslip_mm": rslip, "finite": finite,
                "init_com_x_mm": init_x, "init_com_y_mm": init_y,
            })
            last_residual = out["residual_clipped_action"].detach().clone()
            prev_measure = dict(nxt)
            measure = nxt
            if terminated:
                terminated_flag = True
                break
            if timeout:
                complete = True
                break
    rows_csv = eval_dir / "rows.csv"
    with open(rows_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    result = {
        "seed": int(seed), "checkpoint": str(checkpoint),
        "checkpoint_sha256": EVID.sha(checkpoint),
        "steps": len(rows), "complete_780": bool(complete and not terminated_flag and len(rows) == 780),
        "terminated_safety": bool(terminated_flag), "termination_reasons": termination_reasons,
        "actions_clipped_entries": int(clipped), "initial_com_xy_mm": [init_x, init_y],
        "rows_csv": str(rows_csv),
        "evaluator_independent": True,
        "trainer_modules_loaded": [m for m in ("residual_trainer_v42c", "stage1_train", "gate42c_train", "residual_vec_env_v42", "residual_vec_env") if m in sys.modules],
    }
    if result["complete_780"]:
        ev = EV.evaluate_rows(rows, weight_n=weight_n, initial_com_xy_mm=(init_x, init_y))
        result.update({
            "official_21": ev["official_21"], "pass_21_checks": ev["pass_21"],
            "T15_mean": ev["right_load_bw"]["mean"],
            "right_load_BW": ev["right_load_bw"],
            "single_step_peak": ev["right_load_bw"]["single_step_peak"],
            "rolling_10step_peak": ev["right_load_bw"]["rolling10_peak"],
            "steps_gt15": ev["right_load_bw"]["steps_gt15"],
            "contact_loss": ev["contact_loss"], "hover": ev["hover"], "reimpact": ev["reimpact"],
            "com_margin": ev["com_margin"], "slip": ev["slip"], "soft_margin": ev["soft_margin"],
            "torque_ratio": ev["torque_and_saturation"], "return_error": ev["return_error"],
            "evaluator_full": ev,
            "config": {"residual_scale_rad": float(cfg.get("residual_scale_rad", 0.01)), "action_clip": action_clip},
        })
    else:
        result.update({
            "official_21": {name: False for name in EV.OFFICIAL_21_CHECK_NAMES},
            "pass_21_checks": False,
            "official_21_incomplete_reason": "episode ended before 780 steps; reported false honestly",
            "T15_mean": None, "single_step_peak": None, "rolling_10step_peak": None, "steps_gt15": None,
        })
    (eval_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--train-seed", type=int, default=None)
    ap.add_argument("--eval-seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    if args.worker:
        if args.checkpoint is None or args.seed is None or args.out_dir is None:
            raise SystemExit("worker requires --checkpoint --seed --out-dir")
        res = evaluate_seed_worker(Path(args.checkpoint), args.seed, Path(args.out_dir), args.device, args.train_seed)
        print("EVAL_WORKER_DONE", args.seed, res["complete_780"], res.get("pass_21_checks"))
        return
    if args.checkpoint is None or args.out_dir is None:
        raise SystemExit("requires --checkpoint --out-dir")
    ckpt = Path(args.checkpoint).resolve()
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists():
        raise FileExistsError(f"refusing to reuse eval dir: {out_dir}")
    if sorted(args.eval_seeds) != [0, 1, 2]:
        raise ValueError("Gate4.2C evaluation requires eval_seeds exactly [0,1,2]")
    if args.train_seed is None:
        raise ValueError("--train-seed required to enforce separation")
    if int(args.train_seed) in args.eval_seeds:
        raise ValueError("train seed equals eval seed")
    out_dir.mkdir(parents=True)
    results = []
    worker_logs = {}
    for seed in args.eval_seeds:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--checkpoint", str(ckpt),
               "--seed", str(seed), "--out-dir", str(out_dir), "--device", args.device,
               "--train-seed", str(args.train_seed)]
        cp = subprocess.run(cmd, capture_output=True, text=True)
        (out_dir / f"worker_seed{seed}_stdout.log").write_text(cp.stdout)
        (out_dir / f"worker_seed{seed}_stderr.log").write_text(cp.stderr)
        worker_logs[str(seed)] = {"returncode": cp.returncode, "stdout_tail": cp.stdout[-500:], "stderr_tail": cp.stderr[-500:]}
        res_path = out_dir / f"seed{seed}" / "result.json"
        if cp.returncode != 0 or not res_path.exists():
            raise RuntimeError(f"eval worker seed {seed} failed rc={cp.returncode}: {cp.stderr[-500:]}")
        results.append(json.loads(res_path.read_text()))
    summary = {
        "gate": "Stage 1 independent evaluation",
        "checkpoint": str(ckpt), "checkpoint_sha256": EVID.sha(ckpt),
        "eval_seeds": list(args.eval_seeds), "train_seed": int(args.train_seed),
        "seeds_separated": int(args.train_seed) not in args.eval_seeds,
        "all_complete_780": all(r["complete_780"] for r in results),
        "all_pass_21": all(r.get("pass_21_checks", False) for r in results),
        "per_seed": results,
        "worker_logs": worker_logs,
        "evaluator_independent_from_trainer": all(not r.get("trainer_modules_loaded") for r in results),
        "note": "fresh subprocess per seed, single env, deterministic actor mean, frozen Gate2 official21 evaluator; training seed 2001 not used",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("GATE42C_EVAL_SUMMARY", "complete", summary["all_complete_780"], "pass21", summary["all_pass_21"])
    for r in results:
        print(" seed", r["seed"], "steps", r["steps"], "complete", r["complete_780"], "pass21", r.get("pass_21_checks"),
              "T15", r.get("T15_mean"), "peak", r.get("single_step_peak"), "rolling", r.get("rolling_10step_peak"))
    if not (summary["all_complete_780"] and summary["all_pass_21"]):
        sys.exit(2)


if __name__ == "__main__":
    main()
