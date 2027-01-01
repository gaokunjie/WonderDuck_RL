#!/usr/bin/env python3
"""Shared Gate 2 test helpers for the official stand/BAM smoke environment."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import residual_controller as rc  # noqa: E402
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (  # noqa: E402
    WONDERDUCK_HOME_BASE_HEIGHT,
)

sf = rc.sf


def make_args(seed: int = 0):
    return rc.make_frozen_adj6_args(seed=seed)


def build_env(num_envs: int, seed: int, args, run_dir: Path | None = None):
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        os.chdir(run_dir.resolve())
    cfg, meta = sf.build_smoke_cfg(num_envs, seed, friction=args.friction)
    env = sf.ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    robot = env.scene["robot"]
    geom = sf.GeomMinZ(
        env,
        [
            "left_foot_collision",
            "right_foot_collision",
            "left_foot_upper_collision",
            "right_foot_upper_collision",
        ],
    )
    return env, robot, geom, meta


def make_home_state(ref, entity_names, num_envs: int):
    home_root = np.tile(
        np.asarray([[0, 0, float(WONDERDUCK_HOME_BASE_HEIGHT), 1, 0, 0, 0]], dtype=np.float64),
        (num_envs, 1),
    )
    home_jd = [
        {n: float(ref.home_j[ref.jn.index(n)]) for n in entity_names}
        for _ in range(num_envs)
    ]
    return home_root, home_jd


def write_home_subset(env, robot, ref, entity_names, env_ids):
    ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    n = len(env_ids)
    home_root = torch.tensor(
        [[0, 0, float(WONDERDUCK_HOME_BASE_HEIGHT), 1, 0, 0, 0]] * n,
        dtype=torch.float32,
        device=env.device,
    )
    robot.data.write_root_pose(home_root, env_ids=ids)
    robot.data.write_root_velocity(torch.zeros((n, 6), dtype=torch.float32, device=env.device), env_ids=ids)
    q = torch.tensor(
        [[float(ref.home_j[ref.jn.index(nm)]) for nm in entity_names]] * n,
        dtype=torch.float32,
        device=env.device,
    )
    robot.data.write_joint_position(q, env_ids=ids)
    robot.data.write_joint_velocity(torch.zeros_like(q), env_ids=ids)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()


def left_support_hull(ref):
    """Return (vertices, ConvexHull) of left foot bottom 1mm support polygon at HOME."""
    cm, cd, hq = ref.cpu_model, ref.cpu_data, ref.home_qpos
    cd.qpos[:] = hq
    mujoco.mj_forward(cm, cd)
    gid = mujoco.mj_name2id(cm, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_collision")
    mid = cm.geom_dataid[gid]
    V = cm.mesh_vert[cm.mesh_vertadr[mid]:cm.mesh_vertadr[mid] + cm.mesh_vertnum[mid]]
    V = V @ cd.geom_xmat[gid].reshape(3, 3).T + cd.geom_xpos[gid]
    pts = V[V[:, 2] <= V[:, 2].min() + 1e-3][:, :2]
    h = ConvexHull(pts)
    return pts[h.vertices], h


def with_left_com_margin_mm(measure, lh):
    """Return shallow copy with left-foot support margin in mm (Gate1 metric formula)."""
    m = dict(measure)
    com = measure["com"]
    com_np = com.detach().cpu().numpy() if isinstance(com, torch.Tensor) else np.asarray(com)
    margins = []
    for c in com_np.reshape(-1, 3):
        margins.append(float(np.min(-(lh.equations[:, :2] @ c[:2] + lh.equations[:, 2])) * 1000.0))
    m["com_margin_left_mm"] = torch.tensor(margins, dtype=torch.float32, device=com.device if isinstance(com, torch.Tensor) else None)
    return m


__all__ = ["rc", "sf", "make_args", "build_env", "make_home_state", "write_home_subset", "left_support_hull", "with_left_com_margin_mm"]
