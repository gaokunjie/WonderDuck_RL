#!/usr/bin/env python3
"""Gate 4.2 authorized real MuJoCo simulation runner (NO PPO UPDATE/TRAINING).

Modes:
  residual0_64env        : 64 env, frozen adj6 residual=0, full 780 steps (main integration test)
  gate3_reference_64env  : frozen Gate3 ResidualVectorEnv 64 env residual=0 780 steps reference
  residual0_1env_seed0   : 1 env seed0 residual=0 780 steps (frozen Gate1 trace equivalence + nonzero baseline)
  nonzero_1env_seed0     : 1 env seed0 deterministic nonzero residual 780 steps interface test
All modes: single simulation process, no optimizer.step, no PPO update, no parameter changes.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import pickle
import random
import resource
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
GATE1 = LABS / "golden_rooster_stage2_rl"
GATE2 = LABS / "golden_rooster_stage2_rl_gate2"
GATE3 = LABS / "golden_rooster_stage2_rl_gate3"
GATE41 = LABS / "golden_rooster_stage2_rl_gate4_1"
for p in (str(HERE), str(GATE3), str(GATE41), str(GATE2)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gate3_common as GC  # noqa: E402
import evaluator as EV  # noqa: E402
import terminal_checklist as TC  # noqa: E402
import residual_vec_env_v42 as ENV42  # noqa: E402
import residual_trainer_v42 as TR42  # noqa: E402

RC, EU = GC.RC, GC.EU
SMOKE_ID = (GATE3 / "runs/smoke_run_id.txt").read_text().strip().split("=", 1)[1]

EVAL_FIELDS = (
    "step", "phase", "com_x_mm", "com_y_mm", "roll_deg", "pitch_deg", "tilt_deg",
    "left_fn_n", "right_fn_n", "left_contact_count", "right_contact_count",
    "com_margin_left_mm", "right_min_z_mm", "left_min_z_mm", "soft_min_rad",
    "left_hip_roll_soft_rad", "phys_min_rad", "max_torque_ratio", "sat99_count",
    "other_contact_count", "self_collision_found", "lslip_mm", "rslip_mm", "finite",
    "init_com_x_mm", "init_com_y_mm",
)


def _np1(v):
    return v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)


def _nonzero_pattern(step: int, n: int, device) -> torch.Tensor:
    """Deterministic nonzero residual u_t (normalized [-1,1]^14) for interface test."""
    t = step - 1
    s1 = 0.12 * math.sin(2.0 * math.pi * t / 120.0)
    s2 = 0.08 * math.cos(2.0 * math.pi * t / 180.0)
    u = torch.zeros((n, 14), dtype=torch.float32, device=device)
    # left_hip_roll(1), head_yaw(7), right_hip_roll(10), right_hip_pitch(11),
    # right_knee(12), right_ankle(13) in Gate2 joint order
    u[:, 1] = s1
    u[:, 7] = s2
    u[:, 10] = 0.5 * s1
    u[:, 11] = 0.5 * s1
    u[:, 12] = 0.25 * s1
    u[:, 13] = 0.25 * s1
    return u


def _write_json(path: Path, obj: Any):
    def conv(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().tolist()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, dict):
            return {str(k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        return x
    path.write_text(json.dumps(conv(obj), indent=2, ensure_ascii=False))


def _run_gate42(args) -> dict[str, Any]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{args.mode}_{stamp}_seed{args.seed}_env{args.num_envs}"
    run_dir = (HERE / "runs" / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    sim_cwd = run_dir / "sim_cwd"
    sim_cwd.mkdir()
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    # Match Gate3 trainer deterministic process seeding BEFORE env construction.
    random.seed(int(args.seed)); np.random.seed(int(args.seed)); torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    t_start = time.perf_counter()
    ref = RC.build_adj6_reference(RC.make_frozen_adj6_args(seed=args.seed))
    env = ENV42.ResidualVectorEnvV42(
        num_envs=args.num_envs, seed=args.seed, device=args.device, run_dir=sim_cwd, ref=ref
    )
    # NOTE: do NOT call env.reset() again here. Gate3/Gate2 frozen construction
    # already performs env.reset(seed)+write_states once; a second reset would
    # resample/reset actuator delay state and break residual=0 baseline alignment.
    trainer = TR42.ResidualTelemetryTrainerV42(
        env, device=args.device, log_dir=run_dir / "telemetry", enable_tensorboard=True,
        seed=args.seed + 5000,
    )
    init_actor_sha = TR42.state_dict_sha(trainer.actor)
    init_critic_sha = TR42.state_dict_sha(trainer.critic)
    init_opt_sha = TR42.optimizer_state_sha(trainer.alg.optimizer)

    diag_path = run_dir / "reward_diagnostics_per_env_step.csv"
    step_metrics_path = run_dir / "metrics_step.csv"
    diag_fields = None
    step_fields = None
    traj: dict[str, list[np.ndarray]] = {}
    eval_store: dict[str, np.ndarray] = {k: np.full((args.max_steps, args.num_envs), np.nan, dtype=np.float64) for k in EVAL_FIELDS if k != "phase"}
    phase_store = np.empty((args.max_steps, args.num_envs), dtype=object)
    completed_episodes: list[dict[str, Any]] = []
    chunk_rows: list[dict[str, Any]] = []
    chunk_idx = 0
    step_times = []
    safety_terminations_pre780 = 0
    early_termination_steps: list[dict[str, Any]] = []
    pre_reset_state: dict[str, Any] | None = None
    aborted = False
    abort_reason = None

    with open(diag_path, "w", newline="") as fdiag, open(step_metrics_path, "w", newline="") as fstep:
        wdiag = None
        wstep = None
        for step in range(1, args.max_steps + 1):
            t0 = time.perf_counter()
            if args.mode == "nonzero_1env_seed0":
                actions = _nonzero_pattern(step, args.num_envs, env.device)
            else:
                actions = torch.zeros((args.num_envs, 14), dtype=torch.float32, device=env.device)
            obs, rewards, dones, extras = env.step(actions)
            step_done_t = time.perf_counter() - t0
            step_times.append(step_done_t)
            if step_done_t > 5.0:
                abort_reason = f"step_time_abnormal {step_done_t:.3f}s >5s at step {step}"
                aborted = True
            diag = env.last_step_diag
            # write per-env/per-phase/per-step diagnostics
            if diag_fields is None:
                diag_fields = list(diag.keys())
                wdiag = csv.DictWriter(fdiag, fieldnames=diag_fields)
                wdiag.writeheader()
            for e in range(args.num_envs):
                row = {}
                for k in diag_fields:
                    v = diag[k][e]
                    if isinstance(v, (np.floating, np.integer)):
                        row[k] = v.item()
                    else:
                        row[k] = str(v) if k == "phase" else v
                wdiag.writerow(row)
            # step aggregate JSON row
            log_row = dict(env.last_step_log)
            log_row["episode_step_index"] = step
            if step_fields is None:
                step_fields = list(log_row.keys())
                wstep = csv.DictWriter(fstep, fieldnames=step_fields)
                wstep.writeheader()
            wstep.writerow(log_row)
            chunk_rows.append(log_row)
            # evaluation arrays
            for k in eval_store:
                eval_store[k][step - 1] = _np1(diag[k])
            phase_store[step - 1] = np.asarray([str(x) for x in diag["phase"]], dtype=object)
            # trajectory record
            rec = env.last_step_record
            for k, v in rec.items():
                if v is not None:
                    traj.setdefault(k, []).append(_np1(v).copy())
            # early safety termination check
            term_now = _np1(diag["terminated_safety"]).astype(bool)
            trunc_now = _np1(diag["truncated_timeout"]).astype(bool)
            if step < args.max_steps and bool(term_now.any()):
                safety_terminations_pre780 += int(term_now.sum())
                for e in np.where(term_now)[0]:
                    early_termination_steps.append({"step": step, "env_id": int(e)})
                if args.mode in ("residual0_64env", "residual0_1env_seed0", "nonzero_1env_seed0"):
                    abort_reason = f"safety termination before 780 steps at step {step}: envs {np.where(term_now)[0].tolist()}"
                    aborted = True
            # pop completed episodes (auto-reset happened inside env.step for done envs)
            new_eps = env.pop_completed_episodes()
            for ep in new_eps:
                ep["completed_at_global_step"] = step
                completed_episodes.append(ep)
            # telemetry chunk every 24 steps or at end
            if step % 24 == 0 or step == args.max_steps:
                chunk_idx += 1
                trainer.record_no_update_chunk(chunk_idx, obs=obs, step_log_rows=chunk_rows)
                chunk_rows = []
            if aborted:
                break
            if time.perf_counter() - t_start > args.max_wall_s:
                abort_reason = f"wall time exceeded {args.max_wall_s}s at step {step}"
                aborted = True
                break
        if chunk_rows:
            chunk_idx += 1
            trainer.record_no_update_chunk(chunk_idx, obs=env.get_observations(), step_log_rows=chunk_rows)
            chunk_rows = []
        # capture post-loop env reset state (for auto-reset check at step780)
        pre_reset_state = {
            "episode_step_after_last_step": env.episode_step.detach().cpu().tolist(),
            "last_residual_max_abs_after_last_step": float(env.last_residual.abs().max().item()),
            "controller_step_idx_after_last_step": env.controller.step_idx.detach().cpu().tolist()[:8],
            "contact_tracker_has_prev_after_last_step": env.contact_tracker.has_prev.detach().cpu().tolist()[:8],
            "terminal_acc_step_count_after_last_step": env.terminal_acc.step_count.detach().cpu().tolist()[:8],
        }
    total_time = time.perf_counter() - t_start
    telemetry_avail = trainer.finalize()
    # trajectory NPZ
    traj_path = run_dir / "trajectory.npz"
    traj_npz = {}
    for k, vals in traj.items():
        try:
            arr = np.stack(vals, axis=0)
            traj_npz[k] = arr
        except Exception:
            pass
    np.savez_compressed(traj_path, **traj_npz)

    # evaluator per env + terminal checklist comparison
    per_env_results = {}
    per_env_csv_rows = []
    terminal_mismatches = []
    terminal_checks_evaluated = 0
    all_21_pass = True
    n_envs_eval = args.num_envs
    for e in range(n_envs_eval):
        n_rows = args.max_steps
        rows = []
        for i in range(n_rows):
            row = {}
            for k in EVAL_FIELDS:
                if k == "phase":
                    row[k] = str(phase_store[i, e])
                elif k == "step":
                    row[k] = int(eval_store["step"][i, e])
                elif k == "finite":
                    row[k] = bool(eval_store["finite"][i, e] == 1.0)
                else:
                    row[k] = float(eval_store[k][i, e])
            rows.append(row)
        init = (float(rows[0]["init_com_x_mm"]), float(rows[0]["init_com_y_mm"]))
        try:
            ev = EV.evaluate_rows(rows, weight_n=env.weight_n, initial_com_xy_mm=init)
        except Exception as exc:
            per_env_results[str(e)] = {"env_id": e, "evaluator_error": repr(exc)}
            all_21_pass = False
            per_env_csv_rows.append({"env_id": e, "pass_21": 0, "complete_780": 0, "evaluator_error": repr(exc)})
            continue
        ep = next((x for x in completed_episodes if int(x["env_id"]) == e), None)
        online_checks = ep["terminal_checks"] if ep is not None else None
        cmp = TC.compare_checklist_to_evaluator(online_checks, ev["official_21"]) if online_checks is not None else None
        if cmp is not None:
            terminal_checks_evaluated += 1
            if not cmp["all_mapped_match"]:
                terminal_mismatches.append({"env_id": e, "mismatches": cmp["mismatches"]})
        env_pass21 = bool(ev["pass_21"])
        all_21_pass &= env_pass21
        res_e = {
            "env_id": e,
            "complete_780": bool(ep is not None and ep["episode_length"] == 780 and not ep["terminated"]),
            "online_terminal_pass": None if ep is None else bool(ep["terminal_checks_pass"]),
            "online_terminal_failed": None if ep is None else ep["terminal_checks_failed"],
            "terminal_checklist_match_evaluator": None if cmp is None else bool(cmp["all_mapped_match"]),
            "official_21": ev["official_21"],
            "pass_21": env_pass21,
            "T15_mean": ev["right_load_bw"]["mean"],
            "single_step_peak": ev["right_load_bw"]["single_step_peak"],
            "rolling_10step_peak": ev["right_load_bw"]["rolling10_peak"],
            "steps_gt15": ev["right_load_bw"]["steps_gt15"],
            "slip_max_mm": max(ev["slip"]["left_max_mm"], ev["slip"]["right_max_mm"]),
            "contact_loss_right_hold": ev["contact_loss"]["right_missing_steps_hold"],
            "hover_right_hold": ev["hover"]["right_hover_steps_hold"],
            "reimpact_whole": ev["reimpact"]["count_whole"],
            "com_margin_hold_mean_mm": ev["com_margin"]["hold_mean_mm"],
            "com_margin_hold_min_mm": ev["com_margin"]["hold_min_mm"],
            "soft_margin_hold_min_rad": ev["soft_margin"]["hold_min_rad"],
            "torque_max": ev["torque_and_saturation"]["max_torque_ratio"],
            "saturation_count": ev["torque_and_saturation"]["max_sat99_count"],
            "return_error": ev["return_error"],
        }
        per_env_results[str(e)] = res_e
        row_csv = {"env_id": e, "pass_21": int(env_pass21)}
        for k, v in ev["official_21"].items():
            row_csv[f"check_{k}"] = int(bool(v))
        row_csv.update({
            "complete_780": int(res_e["complete_780"]),
            "T15_mean": res_e["T15_mean"],
            "single_step_peak": res_e["single_step_peak"],
            "rolling_10step_peak": res_e["rolling_10step_peak"],
            "steps_gt15": res_e["steps_gt15"],
        })
        per_env_csv_rows.append(row_csv)
    with open(run_dir / "per_env_21_checks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_env_csv_rows[0].keys()))
        w.writeheader(); w.writerows(per_env_csv_rows)
    _write_json(run_dir / "episodes.json", completed_episodes)
    # episodes flat CSV
    if completed_episodes:
        ep_flat = []
        for ep in completed_episodes:
            d = {k: v for k, v in ep.items() if not isinstance(v, (dict, list))}
            for k, v in ep["terminal_checks"].items():
                d[f"check_{k}"] = int(bool(v))
            for k in ("contact_start_left", "contact_start_right", "slot_invalid_steps"):
                d[k] = ep.get(k)
            ep_flat.append(d)
        with open(run_dir / "episodes.csv", "w", newline="") as f:
            fields = sorted({k for d in ep_flat for k in d.keys()})
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(ep_flat)

    # contact slot audit from diag arrays (need read diagnostics CSV for full fields or use arrays we did not store)
    # Re-read diagnostics CSV in streaming fashion to aggregate masks/events without huge memory.
    contact_stats = {
        "steps_total": int(args.max_steps) * int(args.num_envs),
        "slot_invalid_steps": 0,
        "mask_pattern_counts": {},
        "left_contact_start": 0, "left_contact_end": 0, "left_contact_switch": 0,
        "right_contact_start": 0, "right_contact_end": 0, "right_contact_switch": 0,
        "left_reimpact": 0, "right_reimpact": 0,
        "contact_gate_true_steps": 0,
        "contact_gate_true_b_hold_steps": 0,
        "b_hold_steps": 0,
    }
    with open(diag_path, newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            if int(float(row["slot_valid"])) != 1:
                contact_stats["slot_invalid_steps"] += 1
            pat = f"L{int(float(row['left_slot_mask']))}_R{int(float(row['right_slot_mask']))}"
            contact_stats["mask_pattern_counts"][pat] = contact_stats["mask_pattern_counts"].get(pat, 0) + 1
            for k in ("left_contact_start", "left_contact_end", "left_contact_switch",
                      "right_contact_start", "right_contact_end", "right_contact_switch",
                      "left_reimpact", "right_reimpact"):
                contact_stats[k] += int(float(row[k]))
            g = int(float(row["contact_gate"]))
            contact_stats["contact_gate_true_steps"] += g
            if row["phase"] == "B_hold":
                contact_stats["b_hold_steps"] += 1
                contact_stats["contact_gate_true_b_hold_steps"] += g
    contact_stats["all_slot_valid"] = contact_stats["slot_invalid_steps"] == 0
    contact_stats["normal_contact_mask_stable"] = bool(
        set(contact_stats["mask_pattern_counts"].keys()).issubset({"L1_R1"})
    )
    contact_audit = {
        "contact_stats": contact_stats,
        "slot_layout": ENV42.SLOT_ID_LAYOUT,
        "geom_ids": env.contact_tracker.geom_ids,
        "source_probe": {
            "one_env_probe_summary": str(HERE / "analysis/probe_contact_1env_summary.json"),
            "probe_raw_order_patterns": 2,
            "note": "raw Warp contact rows are world-interleaved/reorderable; canonical geom-pair semantic slots used",
        },
    }
    _write_json(run_dir / "contact_slot_audit.json", contact_audit)

    # reward component aggregate from diagnostics CSV
    comp_names = ["load", "peak_single", "peak_roll10", "support_com", "posture", "angvel",
                  "soft_margin", "slip", "torque_sat", "residual_smooth", "return", "total"]
    comp_vals = {k: [] for k in comp_names}
    phase_comp_vals = {k: {} for k in comp_names}
    reward_finite_all = True
    nonzero_components_seen = {k: 0.0 for k in comp_names}
    with open(diag_path, newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            ph = row["phase"]
            for k in comp_names:
                col = f"reward_{k}"
                v = float(row[col])
                if not math.isfinite(v):
                    reward_finite_all = False
                comp_vals[k].append(v)
                if abs(v) > 1e-12:
                    nonzero_components_seen[k] += 1
                phase_comp_vals[k].setdefault(ph, []).append(v)
    reward_summary = {}
    for k in comp_names:
        a = np.asarray(comp_vals[k], dtype=float)
        reward_summary[k] = {
            "mean_all": float(a.mean()) if a.size else None,
            "min_all": float(a.min()) if a.size else None,
            "max_all": float(a.max()) if a.size else None,
            "mean_by_phase": {ph: float(np.mean(vs)) for ph, vs in sorted(phase_comp_vals[k].items())},
            "nonzero_sample_count": int(nonzero_components_seen[k]),
        }
    _write_json(run_dir / "reward_components_summary.json", {
        "components": reward_summary,
        "all_finite": reward_finite_all,
        "component_names": comp_names,
        "diagnostics_csv": str(diag_path),
        "diagnostics_rows": sum(len(comp_vals[k]) for k in comp_names[:1]),
    })

    # checkpoint/parameter unchanged proof
    final_actor_sha = TR42.state_dict_sha(trainer.actor)
    final_critic_sha = TR42.state_dict_sha(trainer.critic)
    final_opt_sha = TR42.optimizer_state_sha(trainer.alg.optimizer)
    resources = {
        "run_id": run_id,
        "mode": args.mode,
        "num_envs": int(args.num_envs),
        "seed": int(args.seed),
        "steps_attempted": int(len(step_times)),
        "max_steps": int(args.max_steps),
        "total_time_s": float(total_time),
        "step_time_mean_s": float(np.mean(step_times)) if step_times else None,
        "step_time_max_s": float(np.max(step_times)) if step_times else None,
        "env_steps_per_s": float((len(step_times) * args.num_envs) / max(total_time, 1e-9)),
        "cpu_process_peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
        "gpu_peak_allocated_mib": float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else None,
        "gpu_peak_reserved_mib": float(torch.cuda.max_memory_reserved() / (1024 ** 2)) if torch.cuda.is_available() else None,
        "gpu_mem_get_info_after": [float(x) for x in torch.cuda.mem_get_info()] if torch.cuda.is_available() else None,
        "aborted": bool(aborted),
        "abort_reason": abort_reason,
        "safety_terminations_pre780": int(safety_terminations_pre780),
        "early_termination_steps": early_termination_steps,
        "auto_reset_after_loop_state": pre_reset_state,
    }
    _write_json(run_dir / "resources.json", resources)
    summary = {
        "gate": "Gate 4.2 real simulation integration result",
        "run_id": run_id,
        "mode": args.mode,
        "no_ppo_optimizer_update": True,
        "ppo_update_calls": 0,
        "optimizer_step_calls": trainer.optimizer_step_calls,
        "actor_params_unchanged": bool(final_actor_sha == init_actor_sha),
        "critic_params_unchanged": bool(final_critic_sha == init_critic_sha),
        "optimizer_state_unchanged": bool(final_opt_sha == init_opt_sha),
        "actor_state_sha256_before": init_actor_sha,
        "actor_state_sha256_after": final_actor_sha,
        "critic_state_sha256_before": init_critic_sha,
        "critic_state_sha256_after": final_critic_sha,
        "optimizer_state_sha256_before": init_opt_sha,
        "optimizer_state_sha256_after": final_opt_sha,
        "num_envs": int(args.num_envs),
        "seed": int(args.seed),
        "steps_executed": int(len(step_times)),
        "aborted": bool(aborted),
        "abort_reason": abort_reason,
        "all_envs_complete_780": bool(
            len(completed_episodes) == args.num_envs
            and all(ep["episode_length"] == 780 and not ep["terminated"] and ep["time_out"] for ep in completed_episodes)
        ),
        "completed_episodes": len(completed_episodes),
        "all_21_checks_pass_all_envs": bool(all_21_pass),
        "per_env_21_checks": per_env_results,
        "terminal_checklist_mismatches": terminal_mismatches,
        "terminal_checks_evaluated_count": terminal_checks_evaluated,
        "terminal_checklist_all_match_evaluator": len(terminal_mismatches) == 0 and terminal_checks_evaluated == args.num_envs,
        "contact_slot_audit": contact_audit,
        "reward_summary": {
            "all_finite": reward_finite_all,
            "components": reward_summary,
        },
        "telemetry_availability": telemetry_avail,
        "resources": resources,
        "files": {
            "run_dir": str(run_dir),
            "diagnostics_csv": str(diag_path),
            "trajectory_npz": str(traj_path),
            "episodes_json": str(run_dir / "episodes.json"),
            "episodes_csv": str(run_dir / "episodes.csv"),
            "per_env_21_checks_csv": str(run_dir / "per_env_21_checks.csv"),
            "telemetry_csv": str(run_dir / "telemetry/metrics_telemetry_iteration.csv"),
            "telemetry_normalizer_long_csv": str(run_dir / "telemetry/normalizer_dims.csv"),
            "contact_slot_audit": str(run_dir / "contact_slot_audit.json"),
            "reward_components_summary": str(run_dir / "reward_components_summary.json"),
            "resources": str(run_dir / "resources.json"),
        },
        "env_metadata": env.env_metadata,
    }
    _write_json(run_dir / "summary.json", summary)
    out_json = HERE / "analysis" / f"gate42_sim_{args.mode}_{stamp}.json"
    _write_json(out_json, summary)
    print("GATE42_SIM_DONE", args.mode, "run", run_id, "json", out_json)
    print("steps", len(step_times), "complete780", summary["all_envs_complete_780"], "pass21all", summary["all_21_checks_pass_all_envs"],
          "term_match", summary["terminal_checklist_all_match_evaluator"], "slot_invalid", contact_stats["slot_invalid_steps"],
          "time_s", round(total_time, 2), "aborted", aborted, abort_reason)
    return summary


def _run_gate3_reference(args) -> dict[str, Any]:
    """Frozen Gate3 ResidualVectorEnv residual=0 64-env reference run (read-only import)."""
    import residual_vec_env as G3ENV  # frozen Gate3 module; read-only
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{args.mode}_{stamp}_seed{args.seed}_env{args.num_envs}"
    run_dir = (HERE / "runs" / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    sim_cwd = run_dir / "sim_cwd"; sim_cwd.mkdir()
    # Match Gate4.2 deterministic process seeding BEFORE env construction.
    random.seed(int(args.seed)); np.random.seed(int(args.seed)); torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    t_start = time.perf_counter()
    ref = RC.build_adj6_reference(RC.make_frozen_adj6_args(seed=args.seed))
    env = G3ENV.ResidualVectorEnv(
        num_envs=args.num_envs, seed=args.seed, device=args.device, run_dir=sim_cwd, ref=ref
    )
    # Gate3 env constructor already did env.reset(seed)+write_states; no extra reset.
    holder: dict[str, Any] = {}
    low_orig = env.env.step

    def low_wrapped(action):
        ret = low_orig(action)
        try:
            qp = getattr(env.env.sim.data, "qpos")
            qv = getattr(env.env.sim.data, "qvel")
            holder["qpos"] = (getattr(qp, "_tensor", qp)).detach().clone()
            holder["qvel"] = (getattr(qv, "_tensor", qv)).detach().clone()
        except Exception:
            pass
        return ret

    env.env.step = low_wrapped
    ctl_orig = env.controller.compute_step

    def ctl_wrapped(measure, res):
        o = ctl_orig(measure, res)
        holder["out"] = o
        return o

    env.controller.compute_step = ctl_wrapped
    traj: dict[str, list[np.ndarray]] = {}
    zeros = torch.zeros((args.num_envs, 14), dtype=torch.float32, device=env.device)
    for step in range(1, args.max_steps + 1):
        obs, rewards, dones, extras = env.step(zeros)
        o = holder.get("out")
        vals = {
            "raw_action": o["raw_action"],
            "q_des_base": o["q_des_base"],
            "q_after_safety_clip": o["q_after_safety_clip"],
            "q_des_final": o["q_des_final"],
            "residual_clipped_action": o["residual_clipped_action"],
            "qpos": holder.get("qpos"),
            "qvel": holder.get("qvel"),
        }
        for k, v in vals.items():
            if v is not None:
                traj.setdefault(k, []).append(_np1(v).copy())
    total_time = time.perf_counter() - t_start
    traj_npz = {k: np.stack(v, axis=0) for k, v in traj.items()}
    traj_path = run_dir / "trajectory_reference_gate3.npz"
    np.savez_compressed(traj_path, **traj_npz)
    summary = {
        "gate": "Gate 4.2 frozen Gate3 reference residual=0 64-env run",
        "run_id": run_id,
        "mode": args.mode,
        "read_only_gate3_import": True,
        "no_ppo_optimizer_update": True,
        "num_envs": int(args.num_envs),
        "seed": int(args.seed),
        "steps_executed": len(traj.get("qpos", [])),
        "total_time_s": float(total_time),
        "trajectory_npz": str(traj_path),
        "gate3_env_metadata": env.env_metadata,
    }
    _write_json(run_dir / "summary.json", summary)
    out_json = HERE / "analysis" / f"gate42_ref_{stamp}.json"
    _write_json(out_json, summary)
    print("GATE42_GATE3_REF_DONE", run_id, out_json, "steps", summary["steps_executed"], "time", round(total_time, 2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=[
        "residual0_64env", "gate3_reference_64env", "residual0_1env_seed0", "nonzero_1env_seed0"
    ])
    ap.add_argument("--num_envs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=780)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max_wall_s", type=float, default=300.0)
    args = ap.parse_args()
    if args.num_envs is None:
        args.num_envs = 64 if "64env" in args.mode else 1
    if args.seed is None:
        args.seed = 0 if args.mode in ("residual0_1env_seed0", "nonzero_1env_seed0") else 1001
    if args.num_envs > 64:
        raise ValueError("Gate4.2 max 64 envs")
    if args.mode == "gate3_reference_64env":
        _run_gate3_reference(args)
    else:
        _run_gate42(args)


if __name__ == "__main__":
    main()
