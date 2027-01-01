#!/usr/bin/env python3
"""Gate 4.2 probe: 1 env frozen adj6 residual=0 780-step raw contact inspection.

Authorized real MuJoCo simulation (no optimizer, no PPO update, no training).
Logs raw Warp contact geom/worldid/pos, sensor slot order, foot-local contact
coordinates to design an order-invariant contact slot mask.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
LABS = HERE.parent
sys.path.insert(0, str(LABS / "golden_rooster_stage2_rl_gate2"))
sys.path.insert(0, str(LABS / "golden_rooster_stage2_rl_gate3"))
import env_utils as EU  # noqa: E402
import gate3_common as GC  # noqa: E402

RC, sf = GC.RC, EU.sf
OUT = HERE / "analysis"
torch.set_num_threads(1)


def main():
    args = RC.make_frozen_adj6_args(seed=0)
    ref = RC.build_adj6_reference(args)
    run_dir = HERE / "runs/probe_contact_1env_780"
    env, robot, geom, meta = EU.build_env(1, 0, args, run_dir=run_dir)
    model = env.sim.mj_model
    geom_ids = {}
    for nm in ("terrain", "robot/left_foot_collision", "robot/right_foot_collision",
               "robot/left_foot_upper_collision", "robot/right_foot_upper_collision"):
        geom_ids[nm] = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm))
    foot_geoms = {geom_ids["robot/left_foot_collision"]: "left",
                  geom_ids["robot/right_foot_collision"]: "right"}
    terrain = geom_ids["terrain"]
    ent = sf._entity_joint_order(env, robot)
    hr, hj = EU.make_home_state(ref, ent, 1)
    env.reset(seed=0)
    sf._write_states(env, robot, hr, hj)
    controller = RC.ResidualAdj6BatchController(env, args, ref=ref)
    m = sf._measure(env, robot, geom, prev_com=None)
    rows = []
    slot_orders = {}
    raw_contact_positions = []
    for step in range(1, 781):
        out = controller.compute_step(m, torch.zeros((1, 14), dtype=torch.float32, device=env.device))
        env.step(out["raw_action"])
        m = sf._measure(env, robot, geom, prev_com=m["com"])
        # raw contact arrays
        c = env.sim.data.contact
        cgeom = c.geom.detach().cpu().numpy() if hasattr(c.geom, "detach") else np.asarray(c.geom)
        cworld = c.worldid.detach().cpu().numpy() if hasattr(c.worldid, "detach") else np.asarray(c.worldid)
        cpos = c.pos.detach().cpu().numpy() if hasattr(c.pos, "detach") else np.asarray(c.pos)
        cdist = c.dist.detach().cpu().numpy() if hasattr(c.dist, "detach") else np.asarray(c.dist)
        cid = c.efc_address.detach().cpu().numpy() if hasattr(c.efc_address, "detach") else np.asarray(c.efc_address)
        # geom poses
        # find data attrs for geom_xpos / geom_xmat
        if step == 1:
            print("GXPOS_ATTR", hasattr(env.sim.data, "geom_xpos"), hasattr(env.sim.data, "geom_xmat"))
        foot_local = {"left": [], "right": []}
        raw_order = []
        for i in range(cgeom.shape[0]):
            a, b = int(cgeom[i, 0]), int(cgeom[i, 1])
            if cworld[i] != 0:
                continue
            side = foot_geoms.get(a) or foot_geoms.get(b)
            if side is None:
                continue
            other = b if foot_geoms.get(a) else a
            if other != terrain:
                continue
            raw_order.append((side, int(i), [round(float(x), 5) for x in cpos[i]], float(cdist[i]), int(cid[i, 0])))
            # foot-local coordinates using data.geom_xpos/xmat (shape [nworld,ngeom,dim])
            gid = geom_ids[f"robot/{side}_foot_collision"]
            try:
                gx = env.sim.data.geom_xpos
                gm = env.sim.data.geom_xmat
                xp = gx.detach().cpu().numpy()[0, gid]
                xm = gm.detach().cpu().numpy()[0, gid].reshape(3, 3)
                loc = xm.T @ (cpos[i] - xp)
                foot_local[side].append([round(float(v), 6) for v in loc])
            except Exception as e:
                foot_local[side].append(["ERR", str(e)])
        # sensor slots order
        for sn, side in (("smoke_left_foot_contact", "left"), ("smoke_right_foot_contact", "right")):
            sd = env.scene.sensors[sn].data
            found = sd.found.detach().cpu().numpy()[0]
            idx = np.where(found > 0)[0].tolist()
            posS = sd.pos.detach().cpu().numpy()[0]
            slot_orders.setdefault(side, []).append({
                "step": step,
                "slots": idx,
                "pos": [[round(float(x), 5) for x in posS[j]] for j in idx],
            })
        rows.append({
            "step": step,
            "phase": out["phase_name"][0],
            "left_count": float(m["left_count"].item()),
            "right_count": float(m["right_count"].item()),
            "left_fn": float(m["left_fn"].item()),
            "right_fn": float(m["right_fn"].item()),
            "raw_left": [x for x in raw_order if x[0] == "left"],
            "raw_right": [x for x in raw_order if x[0] == "right"],
            "foot_local_left": foot_local["left"],
            "foot_local_right": foot_local["right"],
        })
        raw_contact_positions.append(raw_order)
        if step in (1, 2, 10, 100, 400, 700, 780):
            print("STEP", step, "phase", out["phase_name"][0], "cnt", rows[-1]["left_count"], rows[-1]["right_count"],
                  "raw_left_ids", [x[1] for x in raw_order if x[0] == "left"],
                  "raw_right_ids", [x[1] for x in raw_order if x[0] == "right"],
                  "local_L", foot_local["left"], "local_R", foot_local["right"])
    # summarize raw order patterns and local coordinate ranges
    order_patterns = Counter()
    for step_rows in raw_contact_positions:
        left_idx = tuple(sorted(int(x[1]) for x in step_rows if x[0] == "left"))
        right_idx = tuple(sorted(int(x[1]) for x in step_rows if x[0] == "right"))
        full_seq = tuple((x[0], int(x[1])) for x in step_rows)
        order_patterns[(len(left_idx), len(right_idx), left_idx, right_idx)] += 1
    # local coord stats
    local_stats = {}
    for side in ("left", "right"):
        vals = np.array([x for r in rows for x in (r[f"foot_local_{side}"] or [])], dtype=float)
        if vals.size:
            local_stats[side] = {
                "n_contacts": int(len(vals)),
                "min": vals.min(axis=0).tolist(),
                "max": vals.max(axis=0).tolist(),
                "mean": vals.mean(axis=0).tolist(),
                "std": vals.std(axis=0).tolist(),
            }
    # sensor slot set patterns
    slot_patterns = {}
    for side in ("left", "right"):
        pat = Counter(tuple(x["slots"]) for x in slot_orders[side])
        slot_patterns[side] = {str(k): v for k, v in pat.items()}
    # count changes in geom-pair presence mask and local cluster masks later
    out = {
        "geom_ids": geom_ids,
        "steps": len(rows),
        "order_pattern_count": len(order_patterns),
        "order_patterns_top": [
            {"key": [k[0], k[1], list(k[2]), list(k[3])], "count": v}
            for k, v in order_patterns.most_common(10)
        ],
        "sensor_slot_patterns": slot_patterns,
        "local_coord_stats": local_stats,
        "sample_rows": rows[:3] + rows[399:401] + rows[-2:],
    }
    (OUT / "probe_contact_1env_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    with open(OUT / "probe_contact_1env_780.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "phase", "left_count", "right_count", "left_fn", "right_fn",
                                          "raw_left", "raw_right", "foot_local_left", "foot_local_right"])
        w.writeheader()
        w.writerows(rows)
    print("ORDER_PATTERNS", len(order_patterns), out["order_patterns_top"][:3])
    print("SLOT_PATTERNS", slot_patterns)
    print("LOCAL_STATS", json.dumps(local_stats, indent=1))
    print("WROTE", OUT / "probe_contact_1env_summary.json")


if __name__ == "__main__":
    main()
