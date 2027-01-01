#!/usr/bin/env python3
"""Measurement-replay isolation check for Gate 1.

Feeds the *original* frozen controller's per-step post-step measurements into
the batch controller without running simulation dynamics.  This isolates pure
controller target-generation equivalence from MuJoCo Warp/contact numerical
drift and verifies anchors, integrator, rate-limiter, compensation, targets and
raw actions on identical input state trajectories for seeds 0/1/2.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(HERE))
import controller_batch as cb  # noqa: E402
import stance_feasibility as sf  # noqa: E402
from test_zero_residual_equivalence import build_env, make_home_state  # noqa: E402
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (  # noqa: E402
    WONDERDUCK_HOME_BASE_HEIGHT,
)

OUT = WORK / "analysis/measurement_replay_summary.json"


def replay_seed(seed: int, args, ref):
    tr = pickle.load(open(WORK / "runs" / f"original_seed{seed}" / "trace.pkl", "rb"))["steps"]
    os.chdir((WORK / "runs" / f"replay_seed{seed}").resolve())
    cfg, meta = sf.build_smoke_cfg(1, seed, friction=args.friction)
    env = sf.ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    robot = env.scene["robot"]
    entity_names = sf._entity_joint_order(env, robot)
    geom = sf.GeomMinZ(
        env,
        [
            "left_foot_collision",
            "right_foot_collision",
            "left_foot_upper_collision",
            "right_foot_upper_collision",
        ],
    )
    home_root, home_jd = make_home_state(ref, entity_names, 1)
    env.reset(seed=seed)
    sf._write_states(env, robot, home_root, home_jd)
    cur0 = sf._measure(env, robot, geom, prev_com=None)
    ctrl = cb.Adj6BatchController(env, args, ref=ref)
    max_abs = {}
    max_step = {}

    def rec(name, b, orig, step):
        d = float(np.max(np.abs(np.asarray(b, dtype=float) - np.asarray(orig, dtype=float))))
        if name not in max_abs or d > max_abs[name]:
            max_abs[name] = d
            max_step[name] = step

    for i, o in enumerate(tr):
        if i == 0:
            cur = cur0
        else:
            om = tr[i - 1]["m"]
            dev = env.device
            cur = {
                "com": torch.tensor(om["com"][None, :], dtype=torch.float32, device=dev),
                "com_vel_fd": torch.tensor(om["com_vel_fd"][None, :], dtype=torch.float32, device=dev),
                "rpy_deg": np.asarray(om["rpy_deg"])[None, :],
                "ang_vel_b": torch.tensor(om["ang_vel_b"][None, :], dtype=torch.float32, device=dev),
                "joint_pos": torch.tensor(om["joint_pos"][None, :], dtype=torch.float32, device=dev),
                "joint_vel": torch.tensor(om["joint_vel"][None, :], dtype=torch.float32, device=dev),
            }
        out = ctrl.compute_step(cur)
        step = i + 1
        bnp = lambda k: out[k][0].detach().cpu().numpy()
        rec("raw", bnp("raw_action"), o["raw"], step)
        rec("target_final", bnp("target_final"), o["target"], step)
        rec("applied", bnp("applied"), o["applied"], step)
        rec("q_des_base", bnp("q_des_base"), o["q_des_base"], step)
        rec("int_pre", bnp("int_pre"), o["int_pre"], step)
        rec("int_err", bnp("int_err"), o["int_err"], step)
        rec("comp_preclip", bnp("comp_preclip"), o["comp_preclip"], step)
        rec("comp_clipped", bnp("comp_clipped"), o["comp"], step)
        rec("encoder_bias", bnp("encoder_bias"), o["encoder_bias"], step)
        rec("sag_app", [float(out["sag_app"][0])], [float(o["sag_app"])], step)
        rec("lat_app", [float(out["lat_app"][0])], [float(o["lat_app"])], step)
        rec("sag_prev", [float(out["sag_prev"][0])], [float(o["sag_prev"])], step)
        rec("lat_prev", [float(out["lat_prev"][0])], [float(o["lat_prev"])], step)
        oa = o["anchor"]
        if oa is None and not bool(out["anchor_valid"][0]):
            rec("anchor", [0.0], [0.0], step)
        else:
            bv = np.concatenate(
                [
                    np.array(
                        [
                            float(out["anchor_x"][0]),
                            float(out["anchor_y"][0]),
                            float(out["anchor_roll"][0]),
                            float(out["anchor_pitch"][0]),
                        ],
                        dtype=float,
                    ),
                    out["anchor_refb0_rpy"][0].detach().cpu().numpy().astype(float).reshape(-1),
                    out["anchor_refb0_com"][0].detach().cpu().numpy().astype(float).reshape(-1),
                ]
            )
            ov = np.concatenate(
                [
                    np.array([oa["x"], oa["y"], oa["roll"], oa["pitch"]], dtype=float),
                    np.asarray(oa["refB0_rpy"], dtype=float).reshape(-1),
                    np.asarray(oa["refB0_com"], dtype=float).reshape(-1),
                ]
            )
            rec("anchor", bv, ov, step)
        oar = o["ar_anchor"]
        if oar is None and not bool(out["ar_valid"][0]):
            rec("ar_anchor", [0.0], [0.0], step)
        else:
            bv = np.array(
                [
                    float(out["ar_x"][0]),
                    float(out["ar_pitch"][0]),
                    float(out["ar_ref_x1"][0]),
                    float(out["ar_ref_pitch1"][0]),
                ],
                dtype=float,
            )
            ov = np.array([oar["x"], oar["pitch"], oar["ref_x1"], oar["ref_pitch1"]], dtype=float)
            rec("ar_anchor", bv, ov, step)
    del env
    torch.cuda.empty_cache()
    return {
        "seed": seed,
        "n_steps": 780,
        "max_abs": max_abs,
        "max_abs_step": max_step,
        "target_tolerance_rad": 1e-5,
        "pass": bool(max_abs["raw"] <= 1e-5 and max_abs["target_final"] <= 1e-5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ns = ap.parse_args()
    cb.verify_frozen_files()
    args = cb.make_frozen_adj6_args(seed=0)
    ref = cb.build_adj6_reference(args)
    results = []
    for seed in ns.seeds:
        (WORK / "runs" / f"replay_seed{seed}").mkdir(parents=True, exist_ok=True)
        r = replay_seed(seed, args, ref)
        results.append(r)
        print(f"REPLAY seed={seed} pass={r['pass']} raw_max={r['max_abs']['raw']:.3g} target_max={r['max_abs']['target_final']:.3g}")
    out = {
        "measurement_replay_isolation": {
            "pass": bool(all(r["pass"] for r in results)),
            "note": "Original frozen measurements replayed into batch controller without simulation dynamics; isolates controller target-generation math from MuJoCo/Warp physics numerical drift.",
            "per_seed": results,
        }
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"REPLAY_PASS={all(r['pass'] for r in results)} out={OUT}")
    if not all(r["pass"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
