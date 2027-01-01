#!/usr/bin/env python3
"""Stage-1 dynamic feasibility harness for left-support / right-lift stance.

Implemented modes:
  * ``--smoke``: 1a configuration/measurement smoke test;
  * ``--trial``: small-scale 1b trial (candidate safety screening + C0/C1, fixed seed,
    nominal friction, 100--200 control steps; no full A/B/C grid).
The script must not modify any existing project files, models, checkpoints or services.
All experiment outputs are written under this file's ``runs/`` directory.

The environment physics stack is an in-memory deep copy/adaptation of the existing
WonderDuck StandUp recipe (`make_stand_config(play=True)`):
  * ground contact profile (`get_wonderduck_contact_spec`),
  * official BAM calibration + 3--6 physics-step command delay,
  * 200 Hz physics / 50 Hz control (decimation 4).

Only measurement/cleanup overrides are applied in memory.  No existing task
registry, training config or model file is touched.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot

import mjlab_microduck.tasks  # noqa: F401  (registers tasks / MDP patches)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab_microduck.wonderduck.robot.resources import (
    BAM_CALIBRATION_PATH,
    BAM_CALIBRATION_SHA256,
)
from mjlab_microduck.wonderduck.robot.wonderduck_contact import add_ground_contacts
from mjlab_microduck.wonderduck.robot.wonderduck_constants import (
    WONDERDUCK_HOME_BASE_HEIGHT,
)
from mjlab_microduck.wonderduck.tasks.wonderduck_standup_env_cfg import (
    make_stand_config,
)

HERE = Path(__file__).resolve().parent
ROBOT_DIR = (
    Path(__file__).resolve().parents[3]
    / "wonderduck_rl"
    / "src"
    / "mjlab_microduck"
    / "wonderduck"
    / "robot"
    / "wonderduck"
    / "mujoco"
)
ROBOT_XML = ROBOT_DIR / "robot.xml"
SCENE_XML = ROBOT_DIR / "scene.xml"

OTHER_BODY_GROUND_GEOMS = (
    "trunk_base_ground_collision",
    "left_hip_roll_ground_collision",
    "right_hip_roll_ground_collision",
    "left_knee_self_collision_0",
    "right_knee_self_collision_0",
    "head_roll_ground_collision",
    "head_bottom_ground_collision",
    "mouth_ground_collision",
    "left_foot_upper_collision",
    "right_foot_upper_collision",
)
OTHER_BODY_REGEX = (
    r"^(" + "|".join(OTHER_BODY_GROUND_GEOMS) + r")$"
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            value = value.item()
        else:
            return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize_name(name: str | None) -> str:
    return "" if name is None else name.rsplit("/", 1)[-1]


def _find_id(model, objtype, name: str) -> int:
    """Resolve a MuJoCo name despite mjlab scene entity prefixes (e.g. robot/...)."""
    short = _normalize_name(name)
    candidates = [name, short, f"robot/{short}"]
    for cand in candidates:
        if not cand:
            continue
        oid = mujoco.mj_name2id(model, objtype, cand)
        if oid >= 0:
            return int(oid)
    raise KeyError(f"{objtype} not found: {name}")


# ---------------------------------------------------------------------------
# 1. Environment configuration (in-memory only)
# ---------------------------------------------------------------------------


def build_smoke_cfg(num_envs: int, seed: int, friction: float = 1.0):
    """Build a deterministic ground-contact environment config in memory."""
    cfg, agent = make_stand_config(play=True)

    # Isolation / determinism overrides (in-memory cfg only).
    cfg.scene.num_envs = int(num_envs)
    if getattr(cfg.scene, "terrain", None) is not None and hasattr(
        cfg.scene.terrain, "num_envs"
    ):
        cfg.scene.terrain.num_envs = int(num_envs)
    cfg.seed = int(seed)
    cfg.episode_length_s = 1000.0
    cfg.auto_reset = False
    cfg.terminations = {}
    cfg.curriculum = {}
    try:
        cfg.sim.nconmax = max(int(cfg.sim.nconmax or 0), 200)
    except Exception:
        pass
    try:
        cfg.sim.contact_sensor_maxmatch = max(
            int(getattr(cfg.sim, "contact_sensor_maxmatch", 0) or 0), 128
        )
    except Exception:
        pass

    # Keep only deterministic startup events needed by the official BAM stack.
    kept_events = {}
    for name, event in cfg.events.items():
        if getattr(event, "mode", None) != "startup":
            continue
        if name not in ("expand_bam_friction_fields", "foot_friction", "encoder_bias"):
            continue
        kept_events[name] = event
    cfg.events = kept_events
    if "foot_friction" in cfg.events:
        cfg.events["foot_friction"].params["ranges"] = (float(friction), float(friction))

    # Add dedicated per-foot contact sensors with per-contact geometry/normal/force
    # for CoP estimation, plus a non-support-body ground contact sensor.
    sensors = list(cfg.scene.sensors)
    existing = {s.name for s in sensors}
    new_sensors = [
        ContactSensorCfg(
            name="smoke_left_foot_contact",
            primary=ContactMatch(
                mode="geom", pattern=r"^left_foot_collision$", entity="robot"
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force", "pos", "normal", "tangent"),
            reduce="none",
            num_slots=16,
            global_frame=False,
            track_air_time=False,
        ),
        ContactSensorCfg(
            name="smoke_right_foot_contact",
            primary=ContactMatch(
                mode="geom", pattern=r"^right_foot_collision$", entity="robot"
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force", "pos", "normal", "tangent"),
            reduce="none",
            num_slots=16,
            global_frame=False,
            track_air_time=False,
        ),
        ContactSensorCfg(
            name="smoke_other_body_ground_contact",
            primary=ContactMatch(
                mode="geom", pattern=OTHER_BODY_REGEX, entity="robot"
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            track_air_time=False,
        ),
    ]
    for sensor in new_sensors:
        if sensor.name not in existing:
            sensors.append(sensor)
    cfg.scene.sensors = tuple(sensors)

    meta = {
        "base_task_source": "make_stand_config(play=True) in-memory copy",
        "num_envs": int(num_envs),
        "seed": int(seed),
        "friction": float(friction),
        "events_kept": list(cfg.events.keys()),
        "sensors": [
            {
                "name": s.name,
                "fields": list(getattr(s, "fields", ())),
                "reduce": getattr(s, "reduce", None),
                "num_slots": getattr(s, "num_slots", None),
                "global_frame": getattr(s, "global_frame", None),
            }
            for s in cfg.scene.sensors
        ],
        "nconmax": int(cfg.sim.nconmax),
        "contact_sensor_maxmatch": int(
            getattr(cfg.sim, "contact_sensor_maxmatch", 0) or 0
        ),
        "episode_length_s": float(cfg.episode_length_s),
        "terminations": list(cfg.terminations.keys()),
        "curriculum": list(cfg.curriculum.keys()),
        "rewards_count": len(cfg.rewards),
        "commands": list(cfg.commands.keys()),
    }
    return cfg, meta


# ---------------------------------------------------------------------------
# 2. Kinematic pose helper (CPU MuJoCo model, read-only)
# ---------------------------------------------------------------------------


def _load_cpu_model():
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    add_ground_contacts(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data


def _joint_qpos_index(model, joint_name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid < 0:
        raise KeyError(f"joint not found: {joint_name}")
    return int(model.jnt_qposadr[jid])


def _read_home_qpos(model):
    """Read HOME qpos from scene.xml keyframe (same key used by training)."""
    import xml.etree.ElementTree as ET

    root = ET.parse(SCENE_XML).getroot()
    key = root.find('.//key[@name="home"]')
    if key is None:
        raise RuntimeError("scene.xml has no home keyframe")
    qpos = np.array([float(x) for x in key.get("qpos").split()], dtype=np.float64)
    if qpos.size != model.nq:
        raise RuntimeError(f"home qpos size {qpos.size} != model.nq {model.nq}")
    return qpos


def _set_cpu_qpos(model, data, qpos, joint_values: dict[str, float]):
    qpos = qpos.copy()
    # Find free joint qpos address (should be 0 for this model).
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = int(model.jnt_qposadr[j])
            qpos[a : a + 3] = 0.0
            qpos[a + 3 : a + 7] = (1.0, 0.0, 0.0, 0.0)
    for name, value in joint_values.items():
        qpos[_joint_qpos_index(model, name)] = float(value)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    return qpos


def _geom_min_z_cpu(model, data, geom_name: str) -> float:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    if gid < 0:
        raise KeyError(f"geom not found: {geom_name}")
    mid = model.geom_dataid[gid]
    adr = int(model.mesh_vertadr[mid])
    num = int(model.mesh_vertnum[mid])
    verts = model.mesh_vert[adr : adr + num]
    R = data.geom_xmat[gid].reshape(3, 3)
    p = data.geom_xpos[gid]
    world = verts @ R.T + p
    return float(world[:, 2].min())


def _solve_flat_support_pose(
    model,
    data,
    target_joints: dict[str, float],
    support_side: str = "left",
    home_qpos: np.ndarray | None = None,
):
    """Place base so the support foot site matches its HOME pose (foot flat)."""
    if home_qpos is None:
        home_qpos = _read_home_qpos(model)
    # Home foot pose
    data.qpos[:] = home_qpos
    mujoco.mj_forward(model, data)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{support_side}_foot")
    if sid < 0:
        raise KeyError(f"site {support_side}_foot not found")
    p_home = data.site_xpos[sid].copy()
    R_home = data.site_xmat[sid].reshape(3, 3).copy()

    # Relative support foot pose with base at origin/identity.
    _set_cpu_qpos(model, data, home_qpos, target_joints)
    p_rel = data.site_xpos[sid].copy()
    R_rel = data.site_xmat[sid].reshape(3, 3).copy()

    R_base = R_home @ R_rel.T
    quat_xyzw = Rot.from_matrix(R_base).as_quat()
    base_pos = p_home - R_base @ p_rel

    qpos = home_qpos.copy()
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = int(model.jnt_qposadr[j])
            qpos[a : a + 3] = base_pos
            qpos[a + 3 : a + 7] = (
                quat_xyzw[3],
                quat_xyzw[0],
                quat_xyzw[1],
                quat_xyzw[2],
            )
    for name, value in target_joints.items():
        qpos[_joint_qpos_index(model, name)] = float(value)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)

    # Verification: support site must match HOME pose within numerical tolerance.
    site_err = float(np.linalg.norm(data.site_xpos[sid] - p_home))
    rot_err = float(
        np.linalg.norm(data.site_xmat[sid].reshape(3, 3) - R_home)
    )
    root_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
    com = data.subtree_com[root_body].copy()
    right_min = min(
        _geom_min_z_cpu(model, data, "right_foot_collision"),
        _geom_min_z_cpu(model, data, "right_foot_upper_collision"),
    )
    left_min = min(
        _geom_min_z_cpu(model, data, "left_foot_collision"),
        _geom_min_z_cpu(model, data, "left_foot_upper_collision"),
    )
    return {
        "base_pos": base_pos.tolist(),
        "base_quat_wxyz": [
            float(quat_xyzw[3]),
            float(quat_xyzw[0]),
            float(quat_xyzw[1]),
            float(quat_xyzw[2]),
        ],
        "site_error_m": site_err,
        "site_rot_error": rot_err,
        "com": com.tolist(),
        "left_min_z": left_min,
        "right_min_z": right_min,
        "qpos": qpos,
        "base_rpy_deg": Rot.from_matrix(R_base).as_euler("xyz", degrees=True).tolist(),
        "tilt_deg": float(np.degrees(np.arccos(np.clip(R_base[2, 2], -1, 1)))),
    }


def _make_lying_trigger_pose(model, data, home_qpos, home_joints):
    """Create a non-foot body-ground contact pose for sensor trigger validation."""
    qpos = home_qpos.copy()
    # Roll the whole robot ~90 deg about x; keep joint pose at HOME.
    angle = math.radians(90.0)
    q = (
        math.cos(angle / 2.0),
        math.sin(angle / 2.0),
        0.0,
        0.0,
    )
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = int(model.jnt_qposadr[j])
            qpos[a : a + 3] = (0.0, 0.0, 0.0)
            qpos[a + 3 : a + 7] = q
    for name, value in home_joints.items():
        qpos[_joint_qpos_index(model, name)] = float(value)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    min_z = min(_geom_min_z_cpu(model, data, g) for g in OTHER_BODY_GROUND_GEOMS)
    # Shift base so the lowest non-foot ground geom penetrates ~3 mm.
    # (The sensor trigger test needs an actual contact; 1 mm clearance was
    # observed not to register a contact in the 15-step smoke.)
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = int(model.jnt_qposadr[j])
            qpos[a + 2] = 0.001 - min_z - 0.003
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    return {
        "qpos": qpos,
        "base_pos": qpos[0:3].tolist(),
        "base_quat_wxyz": qpos[3:7].tolist(),
        "other_min_z": min(
            _geom_min_z_cpu(model, data, g) for g in OTHER_BODY_GROUND_GEOMS
        ),
    }


# ---------------------------------------------------------------------------
# 3. State writing, action mapping, measurement helpers
# ---------------------------------------------------------------------------


def _entity_joint_order(env, robot):
    """Return entity joint names in robot-data order without scene prefixes."""
    model = env.sim.mj_model
    adr_to_name = {}
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            adr_to_name[int(model.jnt_qposadr[j])] = _normalize_name(
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            )
    return [adr_to_name[int(a)] for a in robot.indexing.joint_q_adr.detach().cpu().tolist()]


def _write_states(env, robot, root_poses: np.ndarray, joint_dicts: list[dict[str, float]]):
    """Write root pose + joint positions/velocities for all envs."""
    to = env.device
    dtype = torch.float32
    n = env.num_envs
    entity_names = _entity_joint_order(env, robot)
    q = torch.zeros((n, len(entity_names)), dtype=dtype, device=to)
    for i in range(n):
        for j, name in enumerate(entity_names):
            if name not in joint_dicts[i]:
                raise KeyError(f"missing joint {name} in env {i}")
            q[i, j] = float(joint_dicts[i][name])
    root_pose = torch.tensor(root_poses, dtype=dtype, device=to)
    if root_pose.shape != (n, 7):
        raise ValueError(f"root_pose shape {root_pose.shape} != ({n},7)")
    robot.data.write_root_pose(root_pose)
    robot.data.write_root_velocity(torch.zeros((n, 6), dtype=dtype, device=to))
    robot.data.write_joint_position(q)
    robot.data.write_joint_velocity(torch.zeros_like(q))
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()


def _contact_data(sensor):
    d = sensor.data
    out = {}
    for field in ("found", "force", "pos", "normal", "tangent", "torque", "dist"):
        if hasattr(d, field):
            val = getattr(d, field)
            if val is not None:
                out[field] = val.detach().clone()
    return out


def _contact_stats(sensor):
    """Return per-env contact summary and CoP computed from contact points.

    MuJoCo Warp's per-contact ``force`` field (global_frame=False) is in the
    contact frame with components [normal, tangent1, tangent2].  The reference
    ``feet_ground_contact`` netforce sensor is used separately for validation.
    For sensors with only found/force (reduce=netforce, no pos/normal), CoP is
    reported unavailable instead of fabricated.
    """
    out = _contact_data(sensor)
    if "force" not in out:
        return None
    force = out["force"].float()
    pos = out.get("pos")
    normal = out.get("normal")
    tangent = out.get("tangent")
    found = out.get("found")
    if found is not None:
        found = found.float()
        if found.ndim == 1:
            found = found.unsqueeze(1)
    # Shape-safe handling for netforce sensors: [N, n_primary, 3] without slots.
    if pos is None or normal is None or tangent is None:
        if force.ndim == 2:
            force = force.unsqueeze(1)
        nprim = force.shape[1]
        if found is not None and found.shape[1] == 1 and nprim > 1:
            found = found.expand(-1, nprim)
        if found is None:
            found_any = torch.linalg.norm(force, dim=-1) > 1e-7
            fire = found_any.float()
            found_max = fire.sum(dim=1)
        else:
            fire = (found > 0).float()
            found_max = found.max(dim=1).values if found.numel() else torch.zeros(
                force.shape[0], device=force.device
            )
        fz = force[..., 2].abs() * fire
        fnorm = torch.linalg.norm(force, dim=-1) * fire
        return {
            "available": True,
            "mode": "netforce_no_geometry",
            "shapes": {
                "force": list(force.shape),
                "found": None if found is None else list(found.shape),
            },
            "found_max": found_max,
            "contact_count": fire.sum(dim=1),
            "normal_force_sum": fz.sum(dim=1),
            "force_norm_sum": fnorm.sum(dim=1),
            "force_z_abs_sum": fz.sum(dim=1),
            "cop_xy": torch.full(
                (force.shape[0], 2), float("nan"), device=force.device
            ),
            "has_cop": torch.zeros(force.shape[0], dtype=torch.bool, device=force.device),
            "pos_min_z": torch.full(
                (force.shape[0],), float("nan"), device=force.device
            ),
        }

    force = force.float()
    pos = pos.float()
    normal = normal.float()
    tangent = tangent.float()
    if force.ndim == 2:
        force = force.unsqueeze(1)
        pos = pos.unsqueeze(1)
        normal = normal.unsqueeze(1)
        tangent = tangent.unsqueeze(1)
    if pos.ndim == 2:
        pos = pos.unsqueeze(1)
    if normal.ndim == 2:
        normal = normal.unsqueeze(1)
    if tangent.ndim == 2:
        tangent = tangent.unsqueeze(1)
    n_slots = force.shape[1]
    if found is None:
        valid_found = torch.ones(
            (force.shape[0], n_slots), dtype=torch.bool, device=force.device
        )
        found_max = torch.zeros(force.shape[0], device=force.device)
    else:
        if found.shape[1] == 1 and n_slots > 1:
            found = found.expand(-1, n_slots)
        if found.shape[1] != n_slots:
            if found.shape[1] > n_slots:
                found = found[:, :n_slots]
            else:
                found = torch.cat(
                    [
                        found,
                        torch.zeros(
                            (found.shape[0], n_slots - found.shape[1]),
                            device=found.device,
                        ),
                    ],
                    dim=1,
                )
        valid_found = found > 0
        found_max = found.max(dim=1).values

    # Contact-frame force [normal, t1, t2]; reconstruct global force:
    # F_global = fn * normal + ft1 * tangent + ft2 * cross(normal, tangent).
    fn = force[..., 0].abs()
    normal_norm = torch.linalg.norm(normal, dim=-1)
    tangent_norm = torch.linalg.norm(tangent, dim=-1)
    t2 = torch.cross(normal, tangent, dim=-1)
    global_force = (
        force[..., 0:1] * normal
        + force[..., 1:2] * tangent
        + force[..., 2:3] * t2
    )
    valid = (
        valid_found
        & (normal_norm > 1e-6)
        & (tangent_norm > 1e-6)
        & (fn > 1e-7)
        & torch.isfinite(pos).all(dim=-1)
        & torch.isfinite(global_force).all(dim=-1)
    )
    fz = global_force[..., 2].abs() * valid.float()
    fn_valid = fn * valid.float()
    denom = fz.sum(dim=1)
    cop = torch.full((force.shape[0], 2), float("nan"), device=force.device)
    has_cop = denom > 1e-8
    if has_cop.any():
        weighted = (pos[..., :2] * fz.unsqueeze(-1)).sum(dim=1)
        cop[has_cop] = weighted[has_cop] / denom[has_cop, None]
    return {
        "available": True,
        "mode": "per_contact_raw_frame",
        "shapes": {
            "force": list(force.shape),
            "pos": list(pos.shape),
            "normal": list(normal.shape),
            "tangent": list(tangent.shape),
            "found": None if found is None else list(found.shape),
        },
        "found_max": found_max,
        "contact_count": valid.sum(dim=1),
        "normal_force_sum": fn_valid.sum(dim=1),
        "force_norm_sum": (
            torch.linalg.norm(global_force, dim=-1) * valid.float()
        ).sum(dim=1),
        "force_z_abs_sum": fz.sum(dim=1),
        "cop_xy": cop,
        "has_cop": has_cop,
        "pos_min_z": torch.where(
            valid.any(dim=1),
            torch.where(valid, pos[..., 2], torch.full_like(pos[..., 2], 1e9)).min(
                dim=1
            ).values,
            torch.full((force.shape[0],), float("nan"), device=force.device),
        ),
    }


class GeomMinZ:
    """Compute minimum world z of named mesh geoms using env sim state."""

    def __init__(self, env, geom_names):
        self.env = env
        self.model = env.sim.mj_model
        self.names = list(geom_names)
        self.gids = {}
        self.verts = {}
        for name in self.names:
            gid = _find_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            mid = int(self.model.geom_dataid[gid])
            adr = int(self.model.mesh_vertadr[mid])
            num = int(self.model.mesh_vertnum[mid])
            self.gids[name] = gid
            self.verts[name] = torch.as_tensor(
                self.model.mesh_vert[adr : adr + num].copy(),
                dtype=torch.float32,
                device=env.device,
            )

    def min_z(self, geom_name: str) -> torch.Tensor:
        gid = self.gids[geom_name]
        data = self.env.sim.data
        pos = data.geom_xpos[:, gid, :].float()
        mat = data.geom_xmat[:, gid, :].float().reshape(-1, 3, 3)
        v = self.verts[geom_name]
        world = torch.einsum("nij,vj->nvi", mat, v) + pos[:, None, :]
        return world[..., 2].min(dim=-1).values


def _rpy_tilt_from_quat(quat_wxyz: torch.Tensor):
    # numpy/scipy path for small smoke batches
    q = quat_wxyz.detach().cpu().numpy()
    # quat_wxyz -> xyzw
    r = Rot.from_quat(np.stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]], axis=-1))
    rpy = r.as_euler("xyz", degrees=True)
    q_norm = q / np.linalg.norm(q, axis=-1, keepdims=True)
    # z-axis tilt in world: R[2,2]
    tilt = np.degrees(np.arccos(np.clip(1.0 - 2.0 * (q_norm[:, 1] ** 2 + q_norm[:, 2] ** 2), -1.0, 1.0)))
    return rpy, tilt


def _measure(env, robot, geom_min_z: GeomMinZ, prev_com=None):
    to = env.device
    model = env.sim.mj_model
    n = env.num_envs
    data = env.sim.data
    # mjlab Sensors cache ``.data`` until their next update. Reward/termination
    # managers may access a sensor before env.step()'s final forward/sense, which
    # would leave a stale cached contact reading for measurement. Invalidate all
    # sensor caches so this measurement reads the current post-step sensordata.
    for sensor in env.scene.sensors.values():
        if hasattr(sensor, "_invalidate_cache"):
            sensor._invalidate_cache()
    root_id = int(robot.indexing.root_body_id)
    com = data.subtree_com[:, root_id, :].float().detach().clone()
    xipos = data.xipos.float()
    body_mass = env.sim.mj_model.body_mass
    mass_np = np.asarray(body_mass, dtype=np.float64)
    if mass_np.ndim == 2:
        # per-env expanded mass: use env.sim.model.body_mass[0] or average if uniform
        try:
            wm = env.sim.model.body_mass[0].detach().cpu().numpy()
            denom_m = wm.sum()
            com_weighted = (xipos.cpu().numpy() * wm[None, :, None]).sum(1) / denom_m
        except Exception:
            com_weighted = None
    else:
        wm = mass_np
        denom_m = wm.sum()
        com_weighted = (
            xipos.cpu().numpy() * wm[None, :, None]
        ).sum(1) / denom_m
    com_err = (
        float(np.max(np.abs(com.cpu().numpy() - com_weighted)))
        if com_weighted is not None
        else float("nan")
    )
    com_np = com.cpu().numpy()

    root_pos = robot.data.root_link_pos_w.float()
    root_quat = robot.data.root_link_quat_w.float()
    ang_vel_b = robot.data.root_link_ang_vel_b.float()
    ang_vel_w = robot.data.root_link_ang_vel_w.float()
    proj_g = robot.data.projected_gravity_b.float()
    tilt_grav = torch.rad2deg(
        torch.acos((-proj_g[:, 2]).clamp(-1.0, 1.0))
    )
    rpy, tilt_quat = _rpy_tilt_from_quat(root_quat)

    # COM velocity: finite difference + property readout for cross-check.
    if prev_com is not None:
        com_vel_fd = (com - prev_com) / env.step_dt
    else:
        com_vel_fd = torch.zeros_like(com)
    try:
        com_vel_prop = robot.data.root_com_vel_w[:, :3].float()
    except Exception:
        com_vel_prop = torch.full_like(com, float("nan"))
    try:
        link_vel_prop = robot.data.root_link_vel_w[:, 0:3].float()
    except Exception:
        link_vel_prop = torch.full_like(com, float("nan"))
    # MuJoCo's cvel[root] linear part is the whole-subtree (whole-body) COM
    # velocity in world frame; compare it with the subtree_com finite difference.
    try:
        com_vel_cvel = data.cvel[:, root_id, 3:6].float().detach().clone()
    except Exception:
        com_vel_cvel = torch.full_like(com, float("nan"))
    com_vel_err = float(
        torch.nan_to_num(
            torch.linalg.norm(com_vel_fd.cpu() - com_vel_prop.cpu(), dim=-1),
            nan=float("nan"),
        ).max()
    ) if com_vel_prop.isfinite().any() else float("nan")
    com_vel_cvel_err = float(
        torch.nan_to_num(
            torch.linalg.norm(com_vel_fd.cpu() - com_vel_cvel.cpu(), dim=-1),
            nan=float("nan"),
        ).max()
    ) if com_vel_cvel.isfinite().any() else float("nan")

    # Joint state/limits
    joint_pos = robot.data.joint_pos.float().detach().clone()
    joint_vel = robot.data.joint_vel.float().detach().clone()
    joint_names = _entity_joint_order(env, robot)
    j_lo = []
    j_hi = []
    for name in joint_names:
        jid = _find_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo = float(model.jnt_range[jid, 0])
        hi = float(model.jnt_range[jid, 1])
        if model.jnt_limited[jid] == 0:
            lo, hi = -1e9, 1e9
        j_lo.append(lo)
        j_hi.append(hi)
    j_lo_t = torch.tensor(j_lo, device=to, dtype=torch.float32)
    j_hi_t = torch.tensor(j_hi, device=to, dtype=torch.float32)
    physical_margin = torch.minimum(joint_pos - j_lo_t, j_hi_t - joint_pos).min(dim=1).values
    try:
        soft = robot.data.soft_joint_pos_limits.float()
        soft_margin_per_joint = torch.minimum(
            joint_pos - soft[..., 0], soft[..., 1] - joint_pos
        )
        soft_margin = soft_margin_per_joint.min(dim=1).values
        soft_margin_argmin = soft_margin_per_joint.argmin(dim=1)
    except Exception:
        soft_margin_per_joint = None
        soft_margin = torch.full((n,), float("nan"), device=to)
        soft_margin_argmin = None

    # Torque fields & limits
    actuator_force = robot.data.actuator_force.float().detach().clone()
    qfrc_actuator = robot.data.qfrc_actuator.float().detach().clone()
    torque_field_diff = float(
        torch.max(torch.abs(actuator_force - qfrc_actuator)).item()
    )
    force_range = np.asarray(model.actuator_forcerange, dtype=np.float64)
    act_names = [
        _normalize_name(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i))
        for i in range(model.nu)
    ]
    # Assume actuator order equals action/joint order; verify in checks.
    if force_range.ndim == 2:
        limit = np.max(np.abs(force_range), axis=1)
    else:
        limit = np.full((model.nu,), np.nan)
    limit_t = torch.as_tensor(limit, device=to, dtype=torch.float32)
    if limit_t.numel() != actuator_force.shape[1]:
        ratio = torch.full_like(actuator_force, float("nan"))
    else:
        ratio = actuator_force.abs() / limit_t[None, :]
    max_ratio = torch.nan_to_num(ratio, nan=0.0).max(dim=1).values
    sat99 = (ratio >= 0.99).sum(dim=1)
    sat95 = (ratio >= 0.95).sum(dim=1)

    # Foot/body contacts
    left_stats = _contact_stats(env.scene.sensors["smoke_left_foot_contact"])
    right_stats = _contact_stats(env.scene.sensors["smoke_right_foot_contact"])
    other_stats = _contact_stats(env.scene.sensors["smoke_other_body_ground_contact"])
    self_sensor = env.scene.sensors.get("self_collision")
    if self_sensor is not None:
        sd = self_sensor.data
        self_found = sd.found.float() if sd.found is not None else torch.zeros(n, device=to)
        if self_found.ndim > 1:
            self_found = self_found.reshape(n, -1).sum(dim=1)
    else:
        self_found = torch.full((n,), float("nan"), device=to)

    def _sum_or_nan(stats, key):
        if stats is None or not stats.get("available", False):
            return torch.full((n,), float("nan"), device=to)
        return stats[key].float()

    left_count = _sum_or_nan(left_stats, "contact_count")
    right_count = _sum_or_nan(right_stats, "contact_count")
    left_fn = _sum_or_nan(left_stats, "normal_force_sum")
    right_fn = _sum_or_nan(right_stats, "normal_force_sum")
    left_fz = _sum_or_nan(left_stats, "force_z_abs_sum")
    right_fz = _sum_or_nan(right_stats, "force_z_abs_sum")
    left_cop = (
        left_stats["cop_xy"].float()
        if left_stats and left_stats.get("available", False)
        else torch.full((n, 2), float("nan"), device=to)
    )
    right_cop = (
        right_stats["cop_xy"].float()
        if right_stats and right_stats.get("available", False)
        else torch.full((n, 2), float("nan"), device=to)
    )
    other_count = _sum_or_nan(other_stats, "contact_count")
    other_fn = _sum_or_nan(other_stats, "normal_force_sum")
    # Reference netforce sensor (existing task sensor) for contact-force cross-check.
    ref_sensor = env.scene.sensors.get("feet_ground_contact")
    if ref_sensor is not None and ref_sensor.data.force is not None:
        ref_force = ref_sensor.data.force.float()
        ref_left_fz = ref_force[:, 0, 2].abs()
        ref_right_fz = ref_force[:, 1, 2].abs()
        ref_found = (
            ref_sensor.data.found.float().reshape(n, -1)[:, :2]
            if ref_sensor.data.found is not None
            else torch.full((n, 2), float("nan"), device=to)
        )
    else:
        ref_left_fz = torch.full((n,), float("nan"), device=to)
        ref_right_fz = torch.full((n,), float("nan"), device=to)
        ref_found = torch.full((n, 2), float("nan"), device=to)

    # Foot heights
    right_min = geom_min_z.min_z("right_foot_collision")
    right_upper_min = geom_min_z.min_z("right_foot_upper_collision")
    left_min = geom_min_z.min_z("left_foot_collision")
    left_upper_min = geom_min_z.min_z("left_foot_upper_collision")
    site_ids = {}
    for sname in ("left_foot", "right_foot"):
        site_ids[sname] = _find_id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
    right_site_z = torch.as_tensor(
        [float(data.site_xpos[i, site_ids["right_foot"], 2].item()) for i in range(n)],
        device=to,
    )
    left_site_z = torch.as_tensor(
        [float(data.site_xpos[i, site_ids["left_foot"], 2].item()) for i in range(n)],
        device=to,
    )
    left_site_pos = torch.as_tensor(
        [data.site_xpos[i, site_ids["left_foot"], :].float().detach().cpu().numpy()
         for i in range(n)],
        device=to,
    )
    right_site_pos = torch.as_tensor(
        [data.site_xpos[i, site_ids["right_foot"], :].float().detach().cpu().numpy()
         for i in range(n)],
        device=to,
    )
    def _site_yaw_deg(sid):
        mats = data.site_xmat[:, sid, :].float()
        mats = mats.reshape(n, 3, 3)
        return torch.rad2deg(
            torch.atan2(mats[:, 1, 0], mats[:, 0, 0])
        )
    left_site_yaw = _site_yaw_deg(site_ids["left_foot"])
    right_site_yaw = _site_yaw_deg(site_ids["right_foot"])
    left_found_max = (
        left_stats["found_max"].float()
        if left_stats and left_stats.get("available")
        else torch.full((n,), float("nan"), device=to)
    )
    right_found_max = (
        right_stats["found_max"].float()
        if right_stats and right_stats.get("available")
        else torch.full((n,), float("nan"), device=to)
    )
    other_found_max = (
        other_stats["found_max"].float()
        if other_stats and other_stats.get("available")
        else torch.full((n,), float("nan"), device=to)
    )

    # Encoder bias & target check
    action_term = env.action_manager.get_term("joint_pos")
    try:
        bias = robot.data.encoder_bias[:, action_term.target_ids].float()
        bias_max = float(torch.max(torch.abs(bias)).item())
    except Exception:
        bias = None
        bias_max = float("nan")
    try:
        tgt = robot.data.joint_pos_target.float()
        # joint_pos_target columns are entity joint order; action target ids index them.
        tgt_act = tgt[:, action_term.target_ids]
    except Exception:
        tgt_act = None

    return {
        "com": com,
        "com_weighted_err": com_err,
        "com_vel_fd": com_vel_fd,
        "com_vel_prop": com_vel_prop,
        "com_vel_cvel": com_vel_cvel,
        "link_vel_prop": link_vel_prop,
        "com_vel_prop_err": com_vel_err,
        "com_vel_cvel_err": com_vel_cvel_err,
        "root_pos": root_pos.detach().clone(),
        "root_quat": root_quat.detach().clone(),
        "rpy_deg": rpy,
        "tilt_quat_deg": torch.as_tensor(tilt_quat, device=to),
        "tilt_grav_deg": tilt_grav,
        "ang_vel_b": ang_vel_b.detach().clone(),
        "ang_vel_w": ang_vel_w.detach().clone(),
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "joint_entity_names": joint_names,
        "joint_min_margin": physical_margin,
        "soft_min_margin": soft_margin,
        "soft_margin_per_joint": soft_margin_per_joint,
        "soft_margin_argmin": soft_margin_argmin,
        "actuator_force": actuator_force,
        "qfrc_actuator": qfrc_actuator,
        "torque_field_diff": torque_field_diff,
        "actuator_limit": torch.as_tensor(limit, device=to),
        "actuator_names": act_names,
        "actuator_max_ratio": max_ratio,
        "actuator_sat99": sat99,
        "actuator_sat95": sat95,
        "left_stats": left_stats,
        "right_stats": right_stats,
        "other_stats": other_stats,
        "left_count": left_count,
        "right_count": right_count,
        "left_fn": left_fn,
        "right_fn": right_fn,
        "left_fz": left_fz,
        "right_fz": right_fz,
        "ref_left_fz": ref_left_fz,
        "ref_right_fz": ref_right_fz,
        "ref_found": ref_found,
        "left_cop": left_cop,
        "right_cop": right_cop,
        "other_count": other_count,
        "other_fn": other_fn,
        "self_collision_found": self_found,
        "right_min_z": right_min,
        "right_upper_min_z": right_upper_min,
        "left_min_z": left_min,
        "left_upper_min_z": left_upper_min,
        "right_site_z": right_site_z,
        "left_site_z": left_site_z,
        "left_site_pos": left_site_pos,
        "right_site_pos": right_site_pos,
        "left_site_yaw_deg": left_site_yaw,
        "right_site_yaw_deg": right_site_yaw,
        "left_found_max": left_found_max,
        "right_found_max": right_found_max,
        "other_found_max": other_found_max,
        "ref_left_diff": (left_fz - ref_left_fz).abs(),
        "ref_right_diff": (right_fz - ref_right_fz).abs(),
        "bias_max": bias_max,
        "joint_pos_target_action": tgt_act,
        "com_np": com_np,
    }


# ---------------------------------------------------------------------------
# 4. Smoke test
# ---------------------------------------------------------------------------


def _action_for_target(env, robot, desired: torch.Tensor):
    """Convert desired absolute joint targets (action-name order) to raw actions.

    JointPositionAction: processed = raw*scale + offset; apply target =
    processed - encoder_bias.  Therefore raw = (desired - offset + bias)/scale.
    """
    term = env.action_manager.get_term("joint_pos")
    scale = term.scale
    if isinstance(scale, (int, float)):
        scale_t = torch.full_like(desired, float(scale))
    else:
        scale_t = scale.float()
    offset = term.offset
    if isinstance(offset, (int, float)):
        offset_t = torch.full_like(desired, float(offset))
    else:
        offset_t = offset.float()
    bias = robot.data.encoder_bias[:, term.target_ids].float()
    if bias.shape != desired.shape:
        raise ValueError(f"bias shape {bias.shape} != desired {desired.shape}")
    return (desired - offset_t + bias) / scale_t


# ---------------------------------------------------------------------------
# 4b. Candidate screening + small 1b trial (C0/C1)
# ---------------------------------------------------------------------------


def _soft_limits_by_joint(model, joint_names, factor: float):
    out = {}
    for name in joint_names:
        jid = _find_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo = float(model.jnt_range[jid, 0])
        hi = float(model.jnt_range[jid, 1])
        if model.jnt_limited[jid] == 0:
            lo, hi = -1e9, 1e9
        center = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo) * float(factor)
        out[name] = (center - half, center + half)
    return out


def _cpu_self_contacts(model, data):
    mujoco.mj_forward(model, data)
    pairs = []
    for i in range(data.ncon):
        c = data.contact[i]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
        pairs.append([g1, g2, float(c.dist)])
    return pairs


def _candidate_pose_and_screen(
    cpu_model,
    cpu_data,
    home_qpos,
    home_by_name,
    tilt_deg: float,
    soft_limits: dict[str, tuple[float, float]],
    min_soft_margin: float = 0.05,
    min_clearance: float = 0.02,
    support: str = "left",
):
    """Build a candidate single-leg pose and apply initial safety screening.

    Candidate parameterization: natural right-leg swing target (fixed), head HOME,
    support leg joints HOME except support hip_roll shifted so the solved flat-foot
    torso achieves roughly the requested tilt (actual measured tilt is recorded).
    """
    if support != "left":
        raise ValueError("Trial currently implements left support only.")
    target = dict(home_by_name)
    target["right_knee"] = -0.9
    target["right_hip_pitch"] = home_by_name["right_hip_pitch"] + 0.3
    target["right_ankle"] = home_by_name["right_ankle"] - 0.1
    target["left_hip_roll"] = home_by_name["left_hip_roll"] + math.radians(tilt_deg)
    pose = _solve_flat_support_pose(
        cpu_model, cpu_data, target, support_side=support, home_qpos=home_qpos
    )
    # Physical / soft margins at the target joints.
    phys_margins = {}
    soft_margins = {}
    for name, value in target.items():
        jid = _find_id(cpu_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo, hi = (float(cpu_model.jnt_range[jid, 0]), float(cpu_model.jnt_range[jid, 1]))
        phys_margins[name] = min(value - lo, hi - value)
        slo, shi = soft_limits[name]
        soft_margins[name] = min(value - slo, shi - value)
    min_phys_name = min(phys_margins, key=phys_margins.get)
    min_soft_name = min(soft_margins, key=soft_margins.get)
    # Self-collision contacts on the CPU (floor-less) robot model at this pose.
    cpu_data.qpos[:] = pose["qpos"]
    contacts = _cpu_self_contacts(cpu_model, cpu_data)
    reasons = []
    if soft_margins[min_soft_name] < float(min_soft_margin):
        reasons.append("near_or_over_soft_limit")
    if phys_margins[min_phys_name] <= 0.0:
        reasons.append("physical_joint_limit")
    if contacts:
        reasons.append("self_collision")
    if pose["site_error_m"] > 1e-6 or pose["site_rot_error"] > 1e-6:
        reasons.append("support_site_pose_error")
    if not (-0.005 <= pose["left_min_z"] <= 0.005):
        reasons.append("support_foot_not_near_ground")
    if pose["right_min_z"] <= float(min_clearance):
        reasons.append("swing_foot_clearance_insufficient")
    status = "available" if not reasons else "unavailable"
    record = {
        "label": f"{'A' if tilt_deg <= 5.0 else ('B' if tilt_deg <= 20.0 else 'C')}_{tilt_deg:g}deg",
        "tilt_target_deg": float(tilt_deg),
        "status": status,
        "unavailable_reasons": reasons,
        "actual_base_rpy_deg": pose["base_rpy_deg"],
        "actual_tilt_deg": pose["tilt_deg"],
        "actual_roll_deg": pose["base_rpy_deg"][0],
        "actual_pitch_deg": pose["base_rpy_deg"][1],
        "base_pos": pose["base_pos"],
        "base_quat_wxyz": pose["base_quat_wxyz"],
        "target_joints": target,
        "com_m": pose["com"],
        "left_foot_min_z_m": pose["left_min_z"],
        "right_foot_min_z_m": pose["right_min_z"],
        "site_error_m": pose["site_error_m"],
        "site_rot_error": pose["site_rot_error"],
        "min_physical_margin_rad": phys_margins[min_phys_name],
        "min_physical_margin_joint": min_phys_name,
        "min_soft_margin_rad": soft_margins[min_soft_name],
        "min_soft_margin_joint": min_soft_name,
        "soft_margins_by_joint": soft_margins,
        "physical_margins_by_joint": phys_margins,
        "self_contacts": contacts,
    }
    return record, pose, target


def _screen_explicit_target(
    cpu_model,
    cpu_data,
    home_qpos,
    target_joints: dict[str, float],
    soft_limits: dict[str, tuple[float, float]],
    min_soft_margin: float = 0.05,
    min_clearance: float = 0.02,
    support: str = "left",
):
    """Same safety screening as candidate screening for an explicit joint target."""
    target = {k: float(v) for k, v in target_joints.items()}
    pose = _solve_flat_support_pose(
        cpu_model, cpu_data, target, support_side=support, home_qpos=home_qpos
    )
    phys_margins, soft_margins = {}, {}
    for name, value in target.items():
        jid = _find_id(cpu_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo, hi = float(cpu_model.jnt_range[jid, 0]), float(cpu_model.jnt_range[jid, 1])
        phys_margins[name] = min(value - lo, hi - value)
        slo, shi = soft_limits[name]
        soft_margins[name] = min(value - slo, shi - value)
    min_phys_name = min(phys_margins, key=phys_margins.get)
    min_soft_name = min(soft_margins, key=soft_margins.get)
    cpu_data.qpos[:] = pose["qpos"]
    contacts = _cpu_self_contacts(cpu_model, cpu_data)
    reasons = []
    if soft_margins[min_soft_name] < float(min_soft_margin):
        reasons.append("near_or_over_soft_limit")
    if phys_margins[min_phys_name] <= 0.0:
        reasons.append("physical_joint_limit")
    if contacts:
        reasons.append("self_collision")
    if pose["site_error_m"] > 1e-6 or pose["site_rot_error"] > 1e-6:
        reasons.append("support_site_pose_error")
    if not (-0.005 <= pose["left_min_z"] <= 0.005):
        reasons.append("support_foot_not_near_ground")
    if pose["right_min_z"] <= float(min_clearance):
        reasons.append("swing_foot_clearance_insufficient")
    record = {
        "label": "explicit_target",
        "status": "available" if not reasons else "unavailable",
        "unavailable_reasons": reasons,
        "actual_base_rpy_deg": pose["base_rpy_deg"],
        "actual_tilt_deg": pose["tilt_deg"],
        "com_m": pose["com"],
        "left_foot_min_z_m": pose["left_min_z"],
        "right_foot_min_z_m": pose["right_min_z"],
        "min_physical_margin_rad": phys_margins[min_phys_name],
        "min_physical_margin_joint": min_phys_name,
        "min_soft_margin_rad": soft_margins[min_soft_name],
        "min_soft_margin_joint": min_soft_name,
        "soft_margins_by_joint": soft_margins,
        "physical_margins_by_joint": phys_margins,
        "self_contacts": contacts,
        "site_error_m": pose["site_error_m"],
        "site_rot_error": pose["site_rot_error"],
        "target_joints": target,
    }
    return record, pose, target


def _wrap_deg(x: torch.Tensor) -> torch.Tensor:
    return (x + 180.0) % 360.0 - 180.0


def run_probe(args):
    """1b-R single-joint perturbation sensitivity probe (CPU kinematics + small sim)."""
    t0 = time.time()
    run_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else HERE / "runs" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_probe"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)
    delta = float(args.probe_delta)
    joints = ["left_hip_roll", "left_ankle", "left_hip_pitch", "left_knee"]
    labels = ["baseline"]
    perturbs = []
    for j in joints:
        for sign in (+1.0, -1.0):
            labels.append(f"{j}_{'plus' if sign > 0 else 'minus'}")
            perturbs.append((j, sign))
    n_envs = len(labels)
    cfg, cfg_meta = build_smoke_cfg(n_envs, args.seed, friction=args.friction)
    robot_cfg = cfg.scene.entities["robot"]
    soft_factor = float(
        getattr(robot_cfg.articulation, "soft_joint_pos_limit_factor", 0.9)
    )
    cpu_model, cpu_data = _load_cpu_model()
    home_qpos = _read_home_qpos(cpu_model)
    jnames_cpu = [
        _normalize_name(mujoco.mj_id2name(cpu_model, mujoco.mjtObj.mjOBJ_JOINT, j))
        for j in range(cpu_model.njnt)
        if cpu_model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    ]
    soft_limits_cpu = _soft_limits_by_joint(cpu_model, jnames_cpu, soft_factor)
    base_target = {n: float(NEW_COORD_C22_TARGET[n]) for n in jnames_cpu}
    screen, pose, _ = _screen_explicit_target(
        cpu_model,
        cpu_data,
        home_qpos,
        base_target,
        soft_limits_cpu,
        min_soft_margin=0.05,
        min_clearance=0.02,
    )
    if screen["status"] != "available":
        summary = {
            "run": {"mode": "probe_1bR", "status": "not_run_target_unavailable", "output_dir": str(run_dir)},
            "target_screen": _jsonable(screen),
        }
        (run_dir / "probe_summary.json").write_text(json.dumps(_jsonable(summary), indent=2))
        print(json.dumps(_jsonable(summary), indent=2))
        return 3
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    robot = env.scene["robot"]
    action_term = env.action_manager.get_term("joint_pos")
    action_names = list(action_term.target_names)
    entity_names = _entity_joint_order(env, robot)
    model = env.sim.mj_model
    act_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
    calib_path = Path(getattr(act_cfg, "json_path", str(BAM_CALIBRATION_PATH)))
    calib_sha = _sha256(calib_path) if calib_path.is_file() else None
    act_names = [
        _normalize_name(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i))
        for i in range(model.nu)
    ]
    # Verify home/action mapping; build targets in action-name order.
    root_pose = pose["base_pos"] + pose["base_quat_wxyz"]
    root_poses = np.tile(np.asarray(root_pose, dtype=np.float64), (n_envs, 1))
    joint_dicts = [{n: base_target[n] for n in action_names} for _ in range(n_envs)]
    desired_rows = []
    for i in range(n_envs):
        row = [base_target[n] for n in action_names]
        if i > 0:
            j, sign = perturbs[i - 1]
            idx = action_names.index(j)
            row[idx] += sign * delta
        desired_rows.append(row)
    desired = torch.tensor(desired_rows, dtype=torch.float32, device=env.device)
    env.reset()
    _write_states(env, robot, root_poses, joint_dicts)
    raw_action = _action_for_target(env, robot, desired)
    geom_min_z = GeomMinZ(
        env,
        ["left_foot_collision", "right_foot_collision", "left_foot_upper_collision", "right_foot_upper_collision"],
    )
    cur = _measure(env, robot, geom_min_z, prev_com=None)
    rows = []
    series = []
    steps = int(args.steps)
    for step in range(1, steps + 1):
        env.step(raw_action)
        nxt = _measure(env, robot, geom_min_z, prev_com=cur["com"])
        series.append(nxt)
        # per-joint targets in entity/action names for this row
        for e in range(n_envs):
            row = {
                "step": step,
                "t_s": round(step * env.step_dt, 6),
                "env": e,
                "label": labels[e],
                "joint": perturbs[e - 1][0] if e > 0 else "none",
                "sign": perturbs[e - 1][1] if e > 0 else 0.0,
                "delta_command_rad": delta if e > 0 else 0.0,
                "com_x": float(nxt["com"][e, 0].item()),
                "com_y": float(nxt["com"][e, 1].item()),
                "com_z": float(nxt["com"][e, 2].item()),
                "com_vx_fd": float(nxt["com_vel_fd"][e, 0].item()),
                "com_vy_fd": float(nxt["com_vel_fd"][e, 1].item()),
                "roll_deg": float(nxt["rpy_deg"][e][0]),
                "pitch_deg": float(nxt["rpy_deg"][e][1]),
                "yaw_deg": float(nxt["rpy_deg"][e][2]),
                "tilt_deg": float(nxt["tilt_quat_deg"][e].item()),
                "angvel_x_rad_s": float(nxt["ang_vel_b"][e, 0].item()),
                "angvel_y_rad_s": float(nxt["ang_vel_b"][e, 1].item()),
                "angvel_z_rad_s": float(nxt["ang_vel_b"][e, 2].item()),
                "left_contact_count": float(nxt["left_count"][e].item()),
                "left_normal_force_n": float(nxt["left_fn"][e].item()),
                "right_foot_min_z_m": float(nxt["right_min_z"][e].item()),
                "soft_min_margin_rad": float(nxt["soft_min_margin"][e].item()),
                "joint_min_margin_rad": float(nxt["joint_min_margin"][e].item()),
            }
            row.update(_joint_log_fields(nxt, e, action_names, entity_names, desired[e]))
            rows.append(row)
        cur = nxt
    # Analyze perturbation vs baseline at final step and response latency.
    baseline = series[-1]
    base_row = rows[[i for i, r in enumerate(rows) if r["step"] == steps and r["env"] == 0][0]]
    sens = {}
    for i, (j, sign) in enumerate(perturbs, start=1):
        e = i
        last = series[-1]
        base_pos_q = {n: float(baseline["joint_pos"][0, k].item()) for k, n in enumerate(entity_names)}
        pert_pos_q = {n: float(last["joint_pos"][e, k].item()) for k, n in enumerate(entity_names)}
        dq = pert_pos_q[j] - base_pos_q[j]
        droll = math.radians(float(last["rpy_deg"][e][0]) - float(baseline["rpy_deg"][0][0]))
        dpitch = math.radians(float(last["rpy_deg"][e][1]) - float(baseline["rpy_deg"][0][1]))
        dcom_x = float(last["com"][e, 0].item() - baseline["com"][0, 0].item())
        dcom_y = float(last["com"][e, 1].item() - baseline["com"][1, 0].item())
        dwx = float(last["ang_vel_b"][e, 0].item() - baseline["ang_vel_b"][0, 0].item())
        dwy = float(last["ang_vel_b"][e, 1].item() - baseline["ang_vel_b"][0, 1].item())
        # response latency: first step where |dq_actual| exceeds 10% of |delta|.
        latency = None
        for s_idx, m in enumerate(series, start=1):
            qbase = float(m["joint_pos"][0, entity_names.index(j)].item())
            qpert = float(m["joint_pos"][e, entity_names.index(j)].item())
            if abs(qpert - qbase) > max(0.1 * abs(delta), 0.001):
                latency = s_idx
                break
        sens[labels[e]] = {
            "joint": j,
            "sign": sign,
            "delta_command_rad": delta,
            "delta_joint_actual_rad": dq,
            "delta_roll_rad": droll,
            "delta_pitch_rad": dpitch,
            "delta_com_x_m": dcom_x,
            "delta_com_y_m": dcom_y,
            "delta_angvel_x_rad_s": dwx,
            "delta_angvel_y_rad_s": dwy,
            "sens_roll_per_joint": droll / dq if abs(dq) > 1e-6 else None,
            "sens_pitch_per_joint": dpitch / dq if abs(dq) > 1e-6 else None,
            "sens_com_x_per_joint_m_per_rad": dcom_x / dq if abs(dq) > 1e-6 else None,
            "sens_com_y_per_joint_m_per_rad": dcom_y / dq if abs(dq) > 1e-6 else None,
            "latency_step_joint_moves_gt_10pct_delta": latency,
            "latency_s": latency * env.step_dt if latency is not None else None,
            "delta_roll_deg": math.degrees(droll),
            "delta_pitch_deg": math.degrees(dpitch),
        }
    csv_path = run_dir / "probe_metrics.csv"
    if rows:
        fields = list(rows[0].keys())
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in rows:
                w.writerow(row)
    summary = {
        "run": {
            "mode": "probe_1bR",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "output_dir": str(run_dir),
            "seed": args.seed,
            "num_envs": n_envs,
            "steps": steps,
            "duration_s": steps * env.step_dt,
            "elapsed_s": time.time() - t0,
            "device": str(env.device),
        },
        "config": _jsonable(cfg_meta),
        "actuator_config": {
            "calibration_path": str(calib_path),
            "calibration_sha256": calib_sha,
            "delay_min_lag": getattr(act_cfg, "delay_min_lag", None),
            "delay_max_lag": getattr(act_cfg, "delay_max_lag", None),
            "kp_fw": getattr(act_cfg, "kp_fw", None),
            "vin_range": list(getattr(act_cfg, "vin_range", ()) or ()),
            "action_names": action_names,
            "entity_joint_names": entity_names,
            "model_actuator_names": act_names,
        },
        "target_pose": _jsonable(
            {
                "base_pose": pose,
                "target_joints": base_target,
                "screen": screen,
                "actual_base_rpy_deg": pose["base_rpy_deg"],
                "actual_tilt_deg": pose["tilt_deg"],
                "com_m": pose["com"],
            }
        ),
        "perturbation_joints": joints,
        "probe_delta_rad": delta,
        "sensitivity_at_final_step": _jsonable(sens),
        "probe_notes": [
            "Single-joint command perturbations applied from step 1 through existing joint_pos action + official BAM/delay.",
            "Baseline and perturbed envs share initial state/seed but have official stochastic delay phase/lag per env; latency includes 3-6 physics-step actuator command delay plus joint dynamics.",
            "Sign convention: positive roll = top tilts toward -y (right side); positive pitch = top tilts toward +x (forward).",
        ],
        "artifacts": {"metrics_csv": str(csv_path), "summary_json": str(run_dir / "probe_summary.json")},
    }
    (run_dir / "probe_summary.json").write_text(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
    print(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
    return 0


C1_DEFAULTS = {
    "kp_roll": 0.8,          # rad target / rad roll error
    "kd_roll": 0.15,         # rad target / (rad/s)
    "kp_pitch": 0.5,
    "kd_pitch": 0.10,
    "kp_com_x": 0.10,        # rad target / m COM x error (support ankle)
    "kd_com_x": 0.02,        # rad target / (m/s COM x vel)
    "kp_com_y": 0.30,        # rad target / m COM y error (support hip roll)
    "kd_com_y": 0.06,        # rad target / (m/s COM y vel)
    "max_correction_rad": 0.20,
    "max_target_step_rad": 0.05,  # per 50 Hz control step (2.5 rad/s)
    "soft_clip_margin_rad": 0.01,
}

# C1 v2: same controlled DOFs (left_hip_roll, left_ankle) and same feedback terms,
# but lower derivative gains, angular-velocity low-pass filtering, smaller
# correction clamp, larger soft-limit reserve, and slower target rate limit.
# v1 stays exactly as C1_DEFAULTS (vel_filter_alpha=1.0 means no filtering).
C1_V1_DEFAULTS = dict(C1_DEFAULTS, vel_filter_alpha=1.0)
C1_V2_DEFAULTS = {
    "kp_roll": 0.6,
    "kd_roll": 0.03,
    "kp_pitch": 0.4,
    "kd_pitch": 0.02,
    "kp_com_x": 0.08,
    "kd_com_x": 0.01,
    "kp_com_y": 0.20,
    "kd_com_y": 0.03,
    "max_correction_rad": 0.05,
    "max_target_step_rad": 0.02,
    "soft_clip_margin_rad": 0.03,
    "vel_filter_alpha": 0.5,
}


def _left_foot_support_polygons(cpu_model, cpu_data, home_qpos):
    cpu_data.qpos[:] = home_qpos
    mujoco.mj_forward(cpu_model, cpu_data)
    gid = _find_id(cpu_model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_collision")
    mid = cpu_model.geom_dataid[gid]
    adr = int(cpu_model.mesh_vertadr[mid])
    num = int(cpu_model.mesh_vertnum[mid])
    verts = cpu_model.mesh_vert[adr : adr + num]
    R = cpu_data.geom_xmat[gid].reshape(3, 3)
    p = cpu_data.geom_xpos[gid]
    world = verts @ R.T + p
    zmin = world[:, 2].min()
    polys = {}
    for label, th in (("bottom1mm", 0.001), ("bottom2mm", 0.002), ("full", 1.0)):
        pts = world[world[:, 2] <= zmin + th]
        if label == "full":
            pts = world
        hull = ConvexHull(pts[:, :2])
        poly = pts[hull.vertices, :2]
        cr = poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]
        if cr.sum() < 0:
            poly = poly[::-1]
        polys[label] = {"poly": poly, "area_m2": float(hull.volume), "centroid": poly.mean(0).tolist()}
    return polys


def _polygon_margin(poly, pt):
    ds = []
    for i in range(len(poly)):
        a = poly[i]
        b = poly[(i + 1) % len(poly)]
        e = b - a
        n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        ds.append(float(np.dot(pt - a, n)))
    return min(ds)


# Coordinated candidate found by CPU kinematic search under natural joint bounds:
# same nominal 22 deg torso tilt, but support hip yaw/pitch/ankle + swing leg + head/neck
# shift the whole-body COM from -4.40 mm (old natural C22, outside conservative
# bottom-1mm support hull) to about +3.5 mm inside it, with min soft margin ~0.087 rad.
NEW_COORD_C22_TARGET = {
    "left_hip_yaw": -0.22,
    "left_hip_roll": 0.3101,
    "left_hip_pitch": -0.3596,
    "left_knee": 0.0,
    "left_ankle": 0.3456,
    "neck_pitch": 0.5245,
    "head_pitch": -0.05,
    "head_yaw": 0.55,
    "head_roll": 0.18,
    "right_hip_yaw": -0.30,
    "right_hip_roll": 0.50,
    "right_hip_pitch": 0.95,
    "right_knee": -0.35,
    "right_ankle": -0.80,
}


def _joint_log_fields(m, e, action_names, entity_names, target_action_row=None):
    """Per-joint position/velocity/target/soft-margin fields in action-name order."""
    ent_pos = {n: i for i, n in enumerate(entity_names)}
    out = {}
    soft_pj = m.get("soft_margin_per_joint")
    for name in action_names:
        i = ent_pos[name]
        out[f"q_{name}"] = float(m["joint_pos"][e, i].item())
        out[f"dq_{name}"] = float(m["joint_vel"][e, i].item())
        out[f"soft_margin_{name}"] = (
            float(soft_pj[e, i].item()) if soft_pj is not None else float("nan")
        )
        out[f"target_{name}"] = (
            float(target_action_row[i].item())
            if target_action_row is not None
            else float("nan")
        )
    return out


def run_trial(args):
    """Small 1b trial: two screened tilt candidates x C0/C1, fixed seed."""
    t0 = time.time()
    run_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else HERE
        / "runs"
        / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_trial"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    # Keep MuJoCo's automatic warning log inside this run directory.
    os.chdir(run_dir)

    requested_tilts = [float(x) for x in args.candidates.split(",") if x.strip()]
    if len(requested_tilts) != 2:
        raise SystemExit("--trial expects exactly two comma-separated candidate tilt targets, e.g. --candidates 0,22")
    screen_tilts = [float(x) for x in args.screen_tilts.split(",") if x.strip()]

    # Probe config to read soft-limit factor (no MuJoCo env construction yet).
    probe_cfg, cfg_meta = build_smoke_cfg(2, args.seed, friction=args.friction)
    robot_cfg = probe_cfg.scene.entities["robot"]
    soft_factor = float(
        getattr(robot_cfg.articulation, "soft_joint_pos_limit_factor", 0.9)
    )
    cpu_model, cpu_data = _load_cpu_model()
    home_qpos = _read_home_qpos(cpu_model)
    # Use the model joint order names for CPU screening (action order is matched later).
    cpu_joint_names = [
        _normalize_name(mujoco.mj_id2name(cpu_model, mujoco.mjtObj.mjOBJ_JOINT, j))
        for j in range(cpu_model.njnt)
        if cpu_model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    ]
    home_by_name_cpu = {
        name: float(home_qpos[_joint_qpos_index(cpu_model, name)])
        for name in cpu_joint_names
    }
    soft_limits_cpu = _soft_limits_by_joint(cpu_model, cpu_joint_names, soft_factor)

    # Screen the requested screen list and pick the two requested candidates.
    screening_records = []
    requested_results = {}
    for tilt in screen_tilts:
        rec, pose, target = _candidate_pose_and_screen(
            cpu_model,
            cpu_data,
            home_qpos,
            home_by_name_cpu,
            tilt,
            soft_limits_cpu,
            min_soft_margin=args.min_soft_margin,
            min_clearance=args.min_swing_clearance,
        )
        rec_json = _jsonable(rec)
        screening_records.append(rec_json)
        requested_results[tilt] = (rec, pose, target)

    selected = []
    for tilt in requested_tilts:
        if tilt not in requested_results:
            rec, pose, target = _candidate_pose_and_screen(
                cpu_model,
                cpu_data,
                home_qpos,
                home_by_name_cpu,
                tilt,
                soft_limits_cpu,
                min_soft_margin=args.min_soft_margin,
                min_clearance=args.min_swing_clearance,
            )
            screening_records.append(_jsonable(rec))
            requested_results[tilt] = (rec, pose, target)
        rec, pose, target = requested_results[tilt]
        if rec["status"] != "available":
            continue
        selected.append((rec, pose, target))
    if len(selected) < 2:
        # Record unavailable candidates explicitly and do not force-run them.
        summary = {
            "run": {
                "mode": "small_trial_1b",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "output_dir": str(run_dir),
                "status": "not_run_no_two_available_candidates",
            },
            "screening": {
                "min_soft_margin_threshold_rad": args.min_soft_margin,
                "min_swing_clearance_m": args.min_swing_clearance,
                "soft_factor": soft_factor,
                "candidates": screening_records,
            },
            "requested_candidates": requested_tilts,
            "selected_candidates": [r[0]["label"] for r in selected],
        }
        (run_dir / "trial_summary.json").write_text(
            json.dumps(_jsonable(summary), indent=2, ensure_ascii=False)
        )
        print(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
        return 3

    controllers = ("c0", "c1")
    env_specs = []
    for rec, pose, target in selected:
        for controller in controllers:
            env_specs.append(
                {
                    "candidate": rec,
                    "pose": pose,
                    "target": target,
                    "controller": controller,
                    "label": f"{rec['label']}_{controller}",
                }
            )
    n_envs = len(env_specs)
    cfg, cfg_meta = build_smoke_cfg(n_envs, args.seed, friction=args.friction)
    device = args.device
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    robot = env.scene["robot"]
    action_term = env.action_manager.get_term("joint_pos")
    action_names = list(action_term.target_names)
    action_ids = action_term.target_ids
    entity_joint_names = _entity_joint_order(env, robot)
    model = env.sim.mj_model
    force_range = np.asarray(model.actuator_forcerange, dtype=np.float64)
    model_force_limit = (
        np.max(np.abs(force_range), axis=1).tolist()
        if force_range.ndim == 2
        else None
    )
    act_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
    calib_path = Path(getattr(act_cfg, "json_path", str(BAM_CALIBRATION_PATH)))
    calib_sha = _sha256(calib_path) if calib_path.is_file() else None
    calib = json.loads(calib_path.read_text())
    kt = float(calib["kt"])
    R = float(calib["R"])
    vin_range = tuple(getattr(act_cfg, "vin_range", ()))
    expected_force_limit = max(vin_range) * kt / R if vin_range else float("nan")
    act_names = [
        _normalize_name(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i))
        for i in range(model.nu)
    ]
    physics_dt = float(env.physics_dt)
    step_dt = float(env.step_dt)
    # Soft limits from env, mapped to action order.
    soft_lo_entity = robot.data.soft_joint_pos_limits[0, :, 0].float()
    soft_hi_entity = robot.data.soft_joint_pos_limits[0, :, 1].float()
    soft_by_name = {
        name: (float(soft_lo_entity[i]), float(soft_hi_entity[i]))
        for i, name in enumerate(entity_joint_names)
    }
    soft_lo_action = torch.tensor(
        [soft_by_name[name][0] for name in action_names],
        dtype=torch.float32,
        device=device,
    )
    soft_hi_action = torch.tensor(
        [soft_by_name[name][1] for name in action_names],
        dtype=torch.float32,
        device=device,
    )
    # Verify CPU screening soft limits equal env soft limits.
    soft_check_max_diff = max(
        max(
            abs(soft_by_name[n][0] - soft_limits_cpu[n][0]),
            abs(soft_by_name[n][1] - soft_limits_cpu[n][1]),
        )
        for n in action_names
    )
    # Validate home ordering matches CPU home.
    offset = action_term.offset
    offset = offset[0] if offset.ndim == 2 else offset
    default_by_name = {n: float(offset[i].item()) for i, n in enumerate(action_names)}
    home_match_err = max(
        abs(default_by_name[n] - home_by_name_cpu[n]) for n in action_names
    )

    # Build states for all envs.
    root_poses = []
    joint_dicts = []
    base_target_list = []
    target_roll_deg = []
    target_pitch_deg = []
    for spec in env_specs:
        pose = spec["pose"]
        target = spec["target"]
        root_poses.append(pose["base_pos"] + pose["base_quat_wxyz"])
        joint_dicts.append({n: float(target[n]) for n in action_names})
        base_target_list.append([float(target[n]) for n in action_names])
        target_roll_deg.append(float(pose["base_rpy_deg"][0]))
        target_pitch_deg.append(float(pose["base_rpy_deg"][1]))
    root_poses = np.asarray(root_poses, dtype=np.float64)
    base_target = torch.tensor(base_target_list, dtype=torch.float32, device=device)
    target_roll_deg_t = torch.tensor(target_roll_deg, dtype=torch.float32, device=device)
    target_pitch_deg_t = torch.tensor(target_pitch_deg, dtype=torch.float32, device=device)

    env.reset()
    _write_states(env, robot, root_poses, joint_dicts)
    desired = base_target.clone()
    raw_c0 = _action_for_target(env, robot, desired)
    # Fresh initial measurement (t=0).
    geom_min_z = GeomMinZ(
        env,
        [
            "left_foot_collision",
            "right_foot_collision",
            "left_foot_upper_collision",
            "right_foot_upper_collision",
        ],
    )
    current_m = _measure(env, robot, geom_min_z, prev_com=None)
    initial_left_site = current_m["left_site_pos"].clone()
    initial_right_site = current_m["right_site_pos"].clone()
    target_com_xy = current_m["com"][:, :2].clone()
    initial_right_min_z = current_m["right_min_z"].clone()
    prev_left_site = current_m["left_site_pos"].clone()
    prev_right_site = current_m["right_site_pos"].clone()

    # Controller state and params.
    c1_params = dict(C1_DEFAULTS)
    prev_applied = base_target.clone()
    idx = {name: i for i, name in enumerate(action_names)}
    hr_idx = idx["left_hip_roll"]
    ank_idx = idx["left_ankle"]
    c1_env_mask = torch.tensor(
        [spec["controller"] == "c1" for spec in env_specs],
        dtype=torch.bool,
        device=device,
    )
    c0_env_mask = ~c1_env_mask

    # Per-env accumulators.
    n = n_envs
    weight_n = float(model.body_mass.sum()) * 9.81
    min_soft_by_env = [float("inf")] * n
    min_phys_by_env = [float("inf")] * n
    max_tilt_by_env = [0.0] * n
    min_right_z_by_env = [float("inf")] * n
    max_slip_by_env = [0.0] * n
    max_sat_ratio_by_env = [0.0] * n
    sat_total_by_env = [0] * n
    soft_excursion_steps = [0] * n
    physical_violation_steps = [0] * n
    self_collision_steps = [0] * n
    other_contact_steps = [0] * n
    support_contact_loss_steps = [0] * n
    swing_contact_steps = [0] * n
    swing_clearance_low_steps = [0] * n
    sensor_overflow_steps = [0] * n
    max_found_by_env = [0.0] * n
    max_ref_force_diff = 0.0
    max_ref_diff_by_env = [0.0] * n
    max_com_weighted_err_by_env = [0.0] * n
    max_com_vel_fd_cvel_diff_by_env = [0.0] * n
    max_torque_diff_by_env = [0.0] * n
    cop_valid_steps = [0] * n
    contact_steps = [0] * n
    first_failure_step = [None] * n
    first_failure_reason = [None] * n
    failure_reason_history = [[] for _ in range(n)]
    controller_clip_corr_hits = [0] * n
    controller_clip_soft_hits = [0] * n
    controller_rate_limit_hits = [0] * n
    controller_nonfinite = 0
    rows = []
    measurement_all_finite = True
    controller_running = True

    for step in range(1, int(args.steps) + 1):
        # Build action for each env from current state (before stepping).
        ctrl_info = {
            "roll_err_deg": np.zeros(n),
            "pitch_err_deg": np.zeros(n),
            "com_err_x_m": np.zeros(n),
            "com_err_y_m": np.zeros(n),
            "com_vel_x_m_s": np.zeros(n),
            "com_vel_y_m_s": np.zeros(n),
            "corr_hip_roll_rad": np.zeros(n),
            "corr_ankle_rad": np.zeros(n),
            "target_hip_roll_rad": base_target[:, hr_idx].detach().cpu().numpy().copy(),
            "target_ankle_rad": base_target[:, ank_idx].detach().cpu().numpy().copy(),
            "corr_clipped": np.zeros(n, dtype=bool),
            "soft_clipped": np.zeros(n, dtype=bool),
            "rate_limited": np.zeros(n, dtype=bool),
        }
        action = raw_c0.clone()
        # C0 envs keep raw_c0; C1 envs compute feedback targets.
        if c1_env_mask.any():
            rpy = torch.as_tensor(
                current_m["rpy_deg"], dtype=torch.float32, device=device
            )
            roll_err_deg = _wrap_deg(rpy[:, 0] - target_roll_deg_t)
            pitch_err_deg = _wrap_deg(rpy[:, 1] - target_pitch_deg_t)
            roll_err = torch.deg2rad(roll_err_deg)
            pitch_err = torch.deg2rad(pitch_err_deg)
            wx = current_m["ang_vel_b"][:, 0]
            wy = current_m["ang_vel_b"][:, 1]
            com_err = target_com_xy - current_m["com"][:, :2]
            com_vel = current_m["com_vel_fd"][:, :2]
            p = c1_params
            corr_hr = (
                p["kp_roll"] * roll_err
                + p["kd_roll"] * wx
                + p["kp_com_y"] * com_err[:, 1]
                - p["kd_com_y"] * com_vel[:, 1]
            )
            corr_an = (
                p["kp_pitch"] * pitch_err
                + p["kd_pitch"] * wy
                - p["kp_com_x"] * com_err[:, 0]
                + p["kd_com_x"] * com_vel[:, 0]
            )
            corr_hr_clip = torch.clamp(
                corr_hr, -p["max_correction_rad"], p["max_correction_rad"]
            )
            corr_an_clip = torch.clamp(
                corr_an, -p["max_correction_rad"], p["max_correction_rad"]
            )
            corr_clipped = (corr_hr_clip != corr_hr) | (corr_an_clip != corr_an)
            desired_new = base_target.clone()
            desired_new[:, hr_idx] = base_target[:, hr_idx] + corr_hr_clip
            desired_new[:, ank_idx] = base_target[:, ank_idx] + corr_an_clip
            desired_soft = torch.minimum(
                torch.maximum(
                    desired_new,
                    (soft_lo_action + p["soft_clip_margin_rad"])[None, :],
                ),
                (soft_hi_action - p["soft_clip_margin_rad"])[None, :],
            )
            soft_clipped = (desired_soft != desired_new).any(dim=1)
            delta = desired_soft - prev_applied
            delta_clamped = torch.clamp(
                delta, -p["max_target_step_rad"], p["max_target_step_rad"]
            )
            rate_limited = (delta_clamped != delta).any(dim=1)
            applied = prev_applied + delta_clamped
            action_c1 = _action_for_target(env, robot, applied)
            if not torch.isfinite(action_c1).all():
                controller_nonfinite += 1
                controller_running = False
            action[c1_env_mask] = action_c1[c1_env_mask]
            prev_applied[c1_env_mask] = applied[c1_env_mask]
            # Record controller info for C1 envs.
            mask_np = c1_env_mask.detach().cpu().numpy()
            ctrl_info["roll_err_deg"][mask_np] = roll_err_deg.detach().cpu().numpy()[mask_np]
            ctrl_info["pitch_err_deg"][mask_np] = pitch_err_deg.detach().cpu().numpy()[mask_np]
            ctrl_info["com_err_x_m"][mask_np] = com_err[:, 0].detach().cpu().numpy()[mask_np]
            ctrl_info["com_err_y_m"][mask_np] = com_err[:, 1].detach().cpu().numpy()[mask_np]
            ctrl_info["com_vel_x_m_s"][mask_np] = com_vel[:, 0].detach().cpu().numpy()[mask_np]
            ctrl_info["com_vel_y_m_s"][mask_np] = com_vel[:, 1].detach().cpu().numpy()[mask_np]
            ctrl_info["corr_hip_roll_rad"][mask_np] = corr_hr_clip.detach().cpu().numpy()[mask_np]
            ctrl_info["corr_ankle_rad"][mask_np] = corr_an_clip.detach().cpu().numpy()[mask_np]
            ctrl_info["target_hip_roll_rad"][mask_np] = applied[:, hr_idx].detach().cpu().numpy()[mask_np]
            ctrl_info["target_ankle_rad"][mask_np] = applied[:, ank_idx].detach().cpu().numpy()[mask_np]
            ctrl_info["corr_clipped"][mask_np] = corr_clipped.detach().cpu().numpy()[mask_np]
            ctrl_info["soft_clipped"][mask_np] = soft_clipped.detach().cpu().numpy()[mask_np]
            ctrl_info["rate_limited"][mask_np] = rate_limited.detach().cpu().numpy()[mask_np]
            for e in range(n):
                if mask_np[e]:
                    controller_clip_corr_hits[e] += int(corr_clipped[e].item())
                    controller_clip_soft_hits[e] += int(soft_clipped[e].item())
                    controller_rate_limit_hits[e] += int(rate_limited[e].item())

        env.step(action)
        m = _measure(env, robot, geom_min_z, prev_com=current_m["com"])
        # Site-based slip and velocity (FD at control rate).
        left_pos = m["left_site_pos"]
        right_pos = m["right_site_pos"]
        left_slip = torch.linalg.norm(left_pos[:, :2] - initial_left_site[:, :2], dim=1)
        left_vel = (left_pos[:, :2] - prev_left_site[:, :2]) / step_dt
        right_vel = (right_pos[:, :2] - prev_right_site[:, :2]) / step_dt
        prev_left_site = left_pos.clone()
        prev_right_site = right_pos.clone()
        # per env failure/flag evaluation on this post-step state
        for e in range(n):
            step_fields = {
                "soft_min": float(m["soft_min_margin"][e].item()),
                "phys_min": float(m["joint_min_margin"][e].item()),
                "tilt": float(m["tilt_quat_deg"][e].item()),
                "right_z": float(m["right_min_z"][e].item()),
                "left_cnt": float(m["left_count"][e].item()),
                "left_fn": float(m["left_fn"][e].item()),
                "right_cnt": float(m["right_count"][e].item()),
                "right_fn": float(m["right_fn"][e].item()),
                "other_cnt": float(m["other_count"][e].item()),
                "self_cnt": float(m["self_collision_found"][e].item()),
                "sat99": int(m["actuator_sat99"][e].item()),
                "sat_ratio": float(m["actuator_max_ratio"][e].item()),
                "nan": bool(
                    torch.isnan(m["com"][e]).any().item()
                    or torch.isnan(m["joint_pos"][e]).any().item()
                    or torch.isnan(m["actuator_force"][e]).any().item()
                ),
                "left_found": float(m["left_found_max"][e].item()),
                "right_found": float(m["right_found_max"][e].item()),
                "other_found": float(m["other_found_max"][e].item()),
                "ref_diff": max(
                    float(m["ref_left_diff"][e].item()),
                    float(m["ref_right_diff"][e].item()),
                ),
            }
            min_soft_by_env[e] = min(min_soft_by_env[e], step_fields["soft_min"])
            min_phys_by_env[e] = min(min_phys_by_env[e], step_fields["phys_min"])
            max_tilt_by_env[e] = max(max_tilt_by_env[e], step_fields["tilt"])
            min_right_z_by_env[e] = min(min_right_z_by_env[e], step_fields["right_z"])
            max_slip_by_env[e] = max(max_slip_by_env[e], float(left_slip[e].item()))
            max_sat_ratio_by_env[e] = max(max_sat_ratio_by_env[e], step_fields["sat_ratio"])
            sat_total_by_env[e] += step_fields["sat99"]
            if step_fields["soft_min"] < 0:
                soft_excursion_steps[e] += 1
            if step_fields["phys_min"] <= 0:
                physical_violation_steps[e] += 1
            if step_fields["self_cnt"] > 0:
                self_collision_steps[e] += 1
            if step_fields["other_cnt"] > 0:
                other_contact_steps[e] += 1
            if step_fields["left_cnt"] <= 0 or step_fields["left_fn"] < 0.05 * weight_n:
                support_contact_loss_steps[e] += 1
            if step_fields["right_cnt"] > 0:
                swing_contact_steps[e] += 1
            if step_fields["right_z"] < 0.02:
                swing_clearance_low_steps[e] += 1
            overflow = (
                step_fields["left_found"] > 16
                or step_fields["right_found"] > 16
                or step_fields["other_found"] > 128
            )
            if overflow:
                sensor_overflow_steps[e] += 1
            max_found_by_env[e] = max(
                max_found_by_env[e],
                step_fields["left_found"],
                step_fields["right_found"],
                step_fields["other_found"],
            )
            max_ref_force_diff = max(max_ref_force_diff, step_fields["ref_diff"])
            max_ref_diff_by_env[e] = max(
                max_ref_diff_by_env[e], step_fields["ref_diff"]
            )
            max_com_weighted_err_by_env[e] = max(
                max_com_weighted_err_by_env[e], float(m["com_weighted_err"])
            )
            max_com_vel_fd_cvel_diff_by_env[e] = max(
                max_com_vel_fd_cvel_diff_by_env[e],
                float(
                    torch.linalg.norm(
                        m["com_vel_fd"][e].cpu() - m["com_vel_cvel"][e].cpu()
                    ).item()
                ),
            )
            max_torque_diff_by_env[e] = max(
                max_torque_diff_by_env[e], float(m["torque_field_diff"])
            )
            if (
                m["left_stats"]
                and m["left_stats"].get("available")
                and bool(m["left_stats"]["has_cop"][e].item())
            ) or (
                m["right_stats"]
                and m["right_stats"].get("available")
                and bool(m["right_stats"]["has_cop"][e].item())
            ):
                cop_valid_steps[e] += 1
            if step_fields["left_cnt"] > 0 or step_fields["right_cnt"] > 0:
                contact_steps[e] += 1
            reasons = []
            if step_fields["nan"]:
                reasons.append("nan_state")
            if step_fields["left_cnt"] <= 0 or step_fields["left_fn"] < 0.05 * weight_n:
                reasons.append("support_contact_lost")
            if step_fields["right_cnt"] > 0:
                reasons.append("swing_foot_contact")
            if step_fields["right_z"] < 0.02:
                reasons.append("swing_clearance_below_0.02m")
            if step_fields["other_cnt"] > 0:
                reasons.append("other_body_contact")
            if step_fields["self_cnt"] > 0:
                reasons.append("self_collision")
            if step_fields["phys_min"] <= 0:
                reasons.append("physical_joint_limit")
            if step_fields["soft_min"] < 0:
                reasons.append("soft_limit_exceeded")
            if step_fields["tilt"] > 70.0:
                reasons.append("tilt_gt_70deg")
            if first_failure_step[e] is None and reasons:
                first_failure_step[e] = step
                first_failure_reason[e] = reasons
            for r in reasons:
                if r not in failure_reason_history[e]:
                    failure_reason_history[e].append(r)
            row = {
                "step": step,
                "t_s": round(step * step_dt, 6),
                "env": e,
                "label": env_specs[e]["label"],
                "candidate": env_specs[e]["candidate"]["label"],
                "controller": env_specs[e]["controller"],
                "tilt_nominal_target_deg": env_specs[e]["candidate"]["tilt_target_deg"],
                "tilt_actual_init_deg": env_specs[e]["candidate"]["actual_tilt_deg"],
                "com_x": float(m["com"][e, 0].item()),
                "com_y": float(m["com"][e, 1].item()),
                "com_z": float(m["com"][e, 2].item()),
                "com_vx_fd": float(m["com_vel_fd"][e, 0].item()),
                "com_vy_fd": float(m["com_vel_fd"][e, 1].item()),
                "com_vz_fd": float(m["com_vel_fd"][e, 2].item()),
                "com_vx_cvel": float(m["com_vel_cvel"][e, 0].item()),
                "com_vy_cvel": float(m["com_vel_cvel"][e, 1].item()),
                "com_vz_cvel": float(m["com_vel_cvel"][e, 2].item()),
                "roll_deg": float(m["rpy_deg"][e][0]),
                "pitch_deg": float(m["rpy_deg"][e][1]),
                "yaw_deg": float(m["rpy_deg"][e][2]),
                "tilt_deg": float(m["tilt_quat_deg"][e].item()),
                "roll_target_deg": float(target_roll_deg[e]),
                "roll_err_deg_ctrl": float(ctrl_info["roll_err_deg"][e]),
                "pitch_err_deg_ctrl": float(ctrl_info["pitch_err_deg"][e]),
                "com_err_x_m_ctrl": float(ctrl_info["com_err_x_m"][e]),
                "com_err_y_m_ctrl": float(ctrl_info["com_err_y_m"][e]),
                "com_vel_x_ctrl": float(ctrl_info["com_vel_x_m_s"][e]),
                "com_vel_y_ctrl": float(ctrl_info["com_vel_y_m_s"][e]),
                "angvel_x_rad_s": float(m["ang_vel_b"][e, 0].item()),
                "angvel_y_rad_s": float(m["ang_vel_b"][e, 1].item()),
                "angvel_z_rad_s": float(m["ang_vel_b"][e, 2].item()),
                "corr_hip_roll_rad": float(ctrl_info["corr_hip_roll_rad"][e]),
                "corr_ankle_rad": float(ctrl_info["corr_ankle_rad"][e]),
                "target_hip_roll_rad": float(ctrl_info["target_hip_roll_rad"][e]),
                "target_ankle_rad": float(ctrl_info["target_ankle_rad"][e]),
                "corr_clipped": bool(ctrl_info["corr_clipped"][e]),
                "soft_clipped": bool(ctrl_info["soft_clipped"][e]),
                "rate_limited": bool(ctrl_info["rate_limited"][e]),
                "left_contact_count": float(m["left_count"][e].item()),
                "left_normal_force_n": float(m["left_fn"][e].item()),
                "left_ref_force_z_n": float(m["ref_left_fz"][e].item()),
                "left_found_max": step_fields["left_found"],
                "left_cop_x": float(m["left_cop"][e, 0].item()),
                "left_cop_y": float(m["left_cop"][e, 1].item()),
                "right_contact_count": float(m["right_count"][e].item()),
                "right_normal_force_n": float(m["right_fn"][e].item()),
                "right_found_max": step_fields["right_found"],
                "right_cop_x": float(m["right_cop"][e, 0].item()),
                "right_cop_y": float(m["right_cop"][e, 1].item()),
                "right_foot_min_z_m": float(m["right_min_z"][e].item()),
                "right_foot_site_x": float(right_pos[e, 0].item()),
                "right_foot_site_y": float(right_pos[e, 1].item()),
                "right_foot_site_z": float(right_pos[e, 2].item()),
                "left_foot_site_x": float(left_pos[e, 0].item()),
                "left_foot_site_y": float(left_pos[e, 1].item()),
                "left_foot_site_z": float(left_pos[e, 2].item()),
                "left_foot_slip_m": float(left_slip[e].item()),
                "left_foot_vel_x_m_s": float(left_vel[e, 0].item()),
                "left_foot_vel_y_m_s": float(left_vel[e, 1].item()),
                "other_body_contact_count": float(m["other_count"][e].item()),
                "other_body_force_n": float(m["other_fn"][e].item()),
                "other_found_max": step_fields["other_found"],
                "self_collision_found": float(m["self_collision_found"][e].item()),
                "joint_min_margin_rad": float(m["joint_min_margin"][e].item()),
                "soft_min_margin_rad": float(m["soft_min_margin"][e].item()),
                "actuator_force_max_nm": float(m["actuator_force"][e].abs().max().item()),
                "qfrc_actuator_max_nm": float(m["qfrc_actuator"][e].abs().max().item()),
                "actuator_max_ratio": float(m["actuator_max_ratio"][e].item()),
                "actuator_sat95_count": int(m["actuator_sat95"][e].item()),
                "actuator_sat99_count": int(m["actuator_sat99"][e].item()),
                "torque_field_diff": float(m["torque_field_diff"]),
                "failure_reasons": ";".join(reasons),
                "nan_state": step_fields["nan"],
            }
            rows.append(row)
        current_m = m
        if not torch.isfinite(current_m["com"]).all():
            measurement_all_finite = False

    elapsed = time.time() - t0
    # Build per-env summaries.
    env_results = {}
    for e, spec in enumerate(env_specs):
        label = spec["label"]
        hold = (
            first_failure_step[e] * step_dt
            if first_failure_step[e] is not None
            else int(args.steps) * step_dt
        )
        env_results[label] = {
            "candidate": spec["candidate"]["label"],
            "controller": spec["controller"],
            "candidate_screen": spec["candidate"],
            "steps_run": int(args.steps),
            "duration_s": int(args.steps) * step_dt,
            "hold_time_s_provisional": hold,
            "first_failure_step": first_failure_step[e],
            "first_failure_time_s": (
                first_failure_step[e] * step_dt if first_failure_step[e] is not None else None
            ),
            "first_failure_reasons": first_failure_reason[e],
            "all_failure_reasons_seen": failure_reason_history[e],
            "soft_limit_excursion_steps": soft_excursion_steps[e],
            "physical_limit_violation_steps": physical_violation_steps[e],
            "self_collision_steps": self_collision_steps[e],
            "other_body_contact_steps": other_contact_steps[e],
            "support_contact_loss_steps": support_contact_loss_steps[e],
            "swing_foot_contact_steps": swing_contact_steps[e],
            "swing_clearance_below_0.02m_steps": swing_clearance_low_steps[e],
            "sensor_overflow_steps": sensor_overflow_steps[e],
            "max_found_count": max_found_by_env[e],
            "sat99_total": sat_total_by_env[e],
            "max_actuator_ratio": max_sat_ratio_by_env[e],
            "min_soft_margin_rad": min_soft_by_env[e],
            "min_physical_margin_rad": min_phys_by_env[e],
            "max_tilt_deg": max_tilt_by_env[e],
            "min_right_foot_z_m": min_right_z_by_env[e],
            "max_left_foot_slip_m": max_slip_by_env[e],
            "max_ref_force_diff_n": max_ref_diff_by_env[e],
            "max_com_weighted_error_m": max_com_weighted_err_by_env[e],
            "max_com_vel_fd_vs_cvel_diff_m_s": max_com_vel_fd_cvel_diff_by_env[e],
            "max_torque_field_diff_nm": max_torque_diff_by_env[e],
            "controller_nonfinite_steps": int(controller_nonfinite),
            "cop_valid_steps": cop_valid_steps[e],
            "contact_steps": contact_steps[e],
            "measurement_valid": bool(
                measurement_all_finite
                and sensor_overflow_steps[e] == 0
                and max_ref_diff_by_env[e] < 1e-4
            ),
            "controller_running": bool(controller_running),
            "balance_success": "not_evaluated_in_1b_small_trial",
            "controller_clip_correction_hits": controller_clip_corr_hits[e],
            "controller_clip_soft_limit_hits": controller_clip_soft_hits[e],
            "controller_rate_limit_hits": controller_rate_limit_hits[e],
        }

    # CSV
    csv_path = run_dir / "trial_metrics.csv"
    if rows:
        fields = list(rows[0].keys())
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in rows:
                w.writerow(row)
    summary = {
        "run": {
            "mode": "small_trial_1b",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "output_dir": str(run_dir),
            "seed": args.seed,
            "num_envs": n_envs,
            "steps": int(args.steps),
            "duration_s": int(args.steps) * step_dt,
            "elapsed_s": elapsed,
            "device": str(env.device),
            "mujoco_log_location": str(run_dir / "MUJOCO_LOG.TXT"),
            "balance_success_policy": "not_evaluated_in_1b_small_trial",
        },
        "config": _jsonable(cfg_meta),
        "physics_timing": {
            "physics_dt": physics_dt,
            "step_dt": step_dt,
            "physics_hz": 1.0 / physics_dt,
            "control_hz": 1.0 / step_dt,
            "contact_profile": "ground (make_stand_config play=True; get_wonderduck_contact_spec)",
            "terrain": "plane",
            "friction": args.friction,
            "random_perturbations": "none",
            "encoder_bias_startup_event_kept": "encoder_bias" in cfg.events,
        },
        "actuator_config": {
            "calibration_path": str(calib_path),
            "calibration_sha256": calib_sha,
            "expected_sha256": BAM_CALIBRATION_SHA256,
            "kt": kt,
            "R": R,
            "delay_min_lag": getattr(act_cfg, "delay_min_lag", None),
            "delay_max_lag": getattr(act_cfg, "delay_max_lag", None),
            "delay_update_period": getattr(act_cfg, "delay_update_period", None),
            "delay_hold_prob": getattr(act_cfg, "delay_hold_prob", None),
            "delay_per_env_phase": getattr(act_cfg, "delay_per_env_phase", None),
            "kp_fw": getattr(act_cfg, "kp_fw", None),
            "vin": getattr(act_cfg, "vin", None),
            "vin_range": list(vin_range) if vin_range else None,
            "expected_force_limit_nm": expected_force_limit,
            "model_force_limits_nm": model_force_limit,
            "model_actuator_names": act_names,
            "action_names": action_names,
            "entity_joint_names": entity_joint_names,
            "soft_limit_factor": soft_factor,
            "soft_limits_env_vs_cpu_max_diff": soft_check_max_diff,
            "home_match_cpu_env_max_diff": home_match_err,
        },
        "screening": {
            "min_soft_margin_threshold_rad": args.min_soft_margin,
            "min_swing_clearance_m": args.min_swing_clearance,
            "soft_factor": soft_factor,
            "screen_tilts_deg": screen_tilts,
            "requested_candidate_tilts_deg": requested_tilts,
            "candidates": screening_records,
        },
        "controller_definitions": {
            "c0": {
                "type": "fixed joint target, no feedback",
                "logic": "constant raw joint_pos action computed from initial target pose via JointPositionAction inverse (offset HOME + encoder_bias compensation); no correction, no extra rate limit.",
            },
            "c1": {
                "type": "scripted full-state feedback (simulation-state feasibility upper-bound only; not a deployable controller; not evidence 61-D Actor can learn)",
                "state_variables": [
                    "base roll/pitch (root quaternion XYZ Euler, deg; errors wrapped to [-180,180])",
                    "base body-frame angular velocity x,y (rad/s)",
                    "whole-body COM xy from subtree_com (m); target = initial COM xy",
                    "whole-body COM xy velocity from subtree_com finite difference (m/s)",
                ],
                "feedback_rules": {
                    "support_hip_roll_correction_rad": "kp_roll*roll_err_rad + kd_roll*ang_vel_x + kp_com_y*com_y_err - kd_com_y*com_vel_y",
                    "support_ankle_correction_rad": "kp_pitch*pitch_err_rad + kd_pitch*ang_vel_y - kp_com_x*com_x_err + kd_com_x*com_vel_x",
                    "sign_mapping": "Kinematic sensitivities: d(base_roll)/d(left_hip_roll) ~= -1; d(base_pitch)/d(left_ankle) ~= -1; d(com_y)/d(left_hip_roll) > 0; d(com_x)/d(left_ankle) < 0 (measured by CPU FK around candidates).",
                },
                "limits": {
                    "correction_clamp_rad": C1_DEFAULTS["max_correction_rad"],
                    "joint_target_soft_limit_clip_margin_rad": C1_DEFAULTS["soft_clip_margin_rad"],
                    "target_rate_limit_rad_per_control_step": C1_DEFAULTS["max_target_step_rad"],
                    "target_rate_limit_rad_per_s": C1_DEFAULTS["max_target_step_rad"] / step_dt,
                },
                "parameters": c1_params,
                "note": "Controller input state is the post-step measurement from the previous step; applied targets are recorded per step; swing leg/head targets are not feedback-adjusted.",
            },
        },
        "env_results": env_results,
        "measurement_notes": {
            "com_velocity_primary": "time difference of subtree_com[root_body_id] at 50 Hz control rate (m/s)",
            "com_velocity_crosscheck": "cvel[root_body_id].linear recorded per step (m/s)",
            "contact_force": "raw per-contact sensor force [normal,t1,t2] reconstructed with normal/tangent; cross-checked against feet_ground_contact netforce",
            "cop": "ground-contact CoP from contact points weighted by reconstructed world-z force, only when valid contact data; invalid otherwise (NaN)",
            "right_foot_clearance": "minimum world-z of right foot collision + upper-foot collision mesh vertices",
            "support_foot_slip": "horizontal displacement of left_foot site from initial site position (m), and FD site velocity",
            "failure_hold_criteria_provisional": "first step with: nan_state, support contact lost (left contact count 0 or left normal force < 5% body weight), swing foot contact, swing clearance < 0.02 m, other-body ground contact, self collision, physical joint limit, soft-limit excursion, or tilt > 70 deg. Provisional for instrument/trial diagnosis; NOT a final skill acceptance standard.",
        },
        "artifacts": {"metrics_csv": str(csv_path), "summary_json": str(run_dir / "trial_summary.json")},
    }
    summary_path = run_dir / "trial_summary.json"
    summary_path.write_text(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
    print(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
    return 0


def run_probe_sequential(args):
    """Sequential single-env probe: identical reset/seed per rollout to cancel drift."""
    t0 = time.time()
    run_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else HERE / "runs" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_probe_seq"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)
    delta = float(args.probe_delta)
    joints = ["left_hip_roll", "left_ankle", "left_hip_pitch", "left_knee"]
    conditions = [("baseline_a", "none", 0.0), ("baseline_b", "none", 0.0)]
    for j in joints:
        conditions.append((f"{j}_plus", j, +1.0))
        conditions.append((f"{j}_minus", j, -1.0))
    cfg, cfg_meta = build_smoke_cfg(1, args.seed, friction=args.friction)
    robot_cfg = cfg.scene.entities["robot"]
    soft_factor = float(getattr(robot_cfg.articulation, "soft_joint_pos_limit_factor", 0.9))
    cpu_model, cpu_data = _load_cpu_model()
    home_qpos = _read_home_qpos(cpu_model)
    jnames_cpu = [
        _normalize_name(mujoco.mj_id2name(cpu_model, mujoco.mjtObj.mjOBJ_JOINT, j))
        for j in range(cpu_model.njnt)
        if cpu_model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    ]
    soft_limits_cpu = _soft_limits_by_joint(cpu_model, jnames_cpu, soft_factor)
    base_target = {n: float(NEW_COORD_C22_TARGET[n]) for n in jnames_cpu}
    screen, pose, _ = _screen_explicit_target(
        cpu_model, cpu_data, home_qpos, base_target, soft_limits_cpu, 0.05, 0.02
    )
    if screen["status"] != "available":
        summary = {
            "run": {"mode": "probe_seq_1bR", "status": "not_run_target_unavailable", "output_dir": str(run_dir)},
            "target_screen": _jsonable(screen),
        }
        (run_dir / "probe_seq_summary.json").write_text(json.dumps(_jsonable(summary), indent=2))
        print(json.dumps(_jsonable(summary), indent=2))
        return 3
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    robot = env.scene["robot"]
    action_term = env.action_manager.get_term("joint_pos")
    action_names = list(action_term.target_names)
    entity_names = _entity_joint_order(env, robot)
    geom_min_z = GeomMinZ(
        env,
        ["left_foot_collision", "right_foot_collision", "left_foot_upper_collision", "right_foot_upper_collision"],
    )
    root_pose = np.asarray([pose["base_pos"] + pose["base_quat_wxyz"]], dtype=np.float64)
    joint_dict = [{n: base_target[n] for n in action_names}]
    steps = int(args.steps)
    all_rows = []
    rollouts = {}
    for cond_label, joint, sign in conditions:
        env.reset(seed=args.seed)
        _write_states(env, robot, root_pose, joint_dict)
        desired_row = [base_target[n] for n in action_names]
        if joint != "none":
            desired_row[action_names.index(joint)] += sign * delta
        desired = torch.tensor([desired_row], dtype=torch.float32, device=env.device)
        raw_action = _action_for_target(env, robot, desired)
        cur = _measure(env, robot, geom_min_z, prev_com=None)
        series = []
        for step in range(1, steps + 1):
            env.step(raw_action)
            nxt = _measure(env, robot, geom_min_z, prev_com=cur["com"])
            series.append(nxt)
            row = {
                "condition": cond_label,
                "joint": joint,
                "sign": sign,
                "step": step,
                "t_s": round(step * env.step_dt, 6),
                "delta_command_rad": delta if joint != "none" else 0.0,
                "com_x": float(nxt["com"][0, 0].item()),
                "com_y": float(nxt["com"][0, 1].item()),
                "com_z": float(nxt["com"][0, 2].item()),
                "com_vx_fd": float(nxt["com_vel_fd"][0, 0].item()),
                "com_vy_fd": float(nxt["com_vel_fd"][0, 1].item()),
                "roll_deg": float(nxt["rpy_deg"][0][0]),
                "pitch_deg": float(nxt["rpy_deg"][0][1]),
                "yaw_deg": float(nxt["rpy_deg"][0][2]),
                "tilt_deg": float(nxt["tilt_quat_deg"][0].item()),
                "angvel_x_rad_s": float(nxt["ang_vel_b"][0, 0].item()),
                "angvel_y_rad_s": float(nxt["ang_vel_b"][0, 1].item()),
                "angvel_z_rad_s": float(nxt["ang_vel_b"][0, 2].item()),
                "left_contact_count": float(nxt["left_count"][0].item()),
                "left_normal_force_n": float(nxt["left_fn"][0].item()),
                "right_foot_min_z_m": float(nxt["right_min_z"][0].item()),
                "soft_min_margin_rad": float(nxt["soft_min_margin"][0].item()),
                "joint_min_margin_rad": float(nxt["joint_min_margin"][0].item()),
            }
            row.update(_joint_log_fields(nxt, 0, action_names, entity_names, desired[0]))
            all_rows.append(row)
            cur = nxt
        rollouts[cond_label] = series
    # Baseline reproducibility
    base_a, base_b = rollouts["baseline_a"], rollouts["baseline_b"]
    base_repeat = {}
    for key in ("com", "joint_pos", "ang_vel_b"):
        diffs = []
        for i in range(len(base_a)):
            da = base_a[i][key].detach().cpu()
            db = base_b[i][key].detach().cpu()
            diffs.append(float(torch.max(torch.abs(da - db)).item()))
        base_repeat[key] = max(diffs)
    base_roll = [float(m["rpy_deg"][0][0]) for m in base_a]
    base_pitch = [float(m["rpy_deg"][0][1]) for m in base_a]
    base_com = [m["com"][0, :2].detach().cpu().numpy() for m in base_a]
    baseline_series = base_a
    def _servo_analysis(joint, sign, series, check_steps):
        res = {}
        for step in check_steps:
            if step > len(series):
                continue
            b = baseline_series[step - 1]
            rr = series[step - 1]
            ei = entity_names.index(joint)
            dq = float(rr["joint_pos"][0, ei].item() - b["joint_pos"][0, ei].item())
            droll = math.radians(float(rr["rpy_deg"][0][0]) - float(b["rpy_deg"][0][0]))
            dpitch = math.radians(float(rr["rpy_deg"][0][1]) - float(b["rpy_deg"][0][1]))
            dcom_x = float(rr["com"][0, 0].item() - b["com"][0, 0].item())
            dcom_y = float(rr["com"][0, 1].item() - b["com"][0, 1].item())
            res[str(step)] = {
                "delta_joint_actual_rad": dq,
                "delta_roll_rad": droll,
                "delta_pitch_rad": dpitch,
                "delta_roll_deg": math.degrees(droll),
                "delta_pitch_deg": math.degrees(dpitch),
                "delta_com_x_m": dcom_x,
                "delta_com_y_m": dcom_y,
                "sens_roll_per_joint": droll / dq if abs(dq) > 1e-6 else None,
                "sens_pitch_per_joint": dpitch / dq if abs(dq) > 1e-6 else None,
                "sens_com_x_per_joint": dcom_x / dq if abs(dq) > 1e-6 else None,
                "sens_com_y_per_joint": dcom_y / dq if abs(dq) > 1e-6 else None,
            }
        latency = None
        for si, m in enumerate(series, start=1):
            b = baseline_series[si - 1]
            ei = entity_names.index(joint)
            dq = abs(float(m["joint_pos"][0, ei].item() - b["joint_pos"][0, ei].item()))
            if dq > max(0.1 * abs(delta), 0.001):
                latency = si
                break
        res["latency_step"] = latency
        res["latency_s"] = latency * env.step_dt if latency is not None else None
        return res
    sens_summary = {}
    for cond_label, joint, sign in conditions[2:]:
        sens_summary[cond_label] = _servo_analysis(joint, sign, rollouts[cond_label], [1, 2, 3, 5, 8, 15])
    csv_path = run_dir / "probe_seq_metrics.csv"
    if all_rows:
        fields = list(all_rows[0].keys())
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in all_rows:
                w.writerow(row)
    act_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
    calib_path = Path(getattr(act_cfg, "json_path", str(BAM_CALIBRATION_PATH)))
    calib_sha = _sha256(calib_path) if calib_path.is_file() else None
    summary = {
        "run": {
            "mode": "probe_sequential_1bR",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "output_dir": str(run_dir),
            "seed": args.seed,
            "steps": steps,
            "duration_s": steps * env.step_dt,
            "elapsed_s": time.time() - t0,
            "device": str(env.device),
        },
        "config": _jsonable(cfg_meta),
        "actuator_config": {
            "calibration_path": str(calib_path),
            "calibration_sha256": calib_sha,
            "delay_min_lag": getattr(act_cfg, "delay_min_lag", None),
            "delay_max_lag": getattr(act_cfg, "delay_max_lag", None),
            "delay_update_period": getattr(act_cfg, "delay_update_period", None),
            "kp_fw": getattr(act_cfg, "kp_fw", None),
            "vin_range": list(getattr(act_cfg, "vin_range", ()) or ()),
        },
        "target_pose": _jsonable({"screen": screen, "pose": pose, "target_joints": base_target}),
        "probe_delta_rad": delta,
        "baseline_repeatability_max_abs_diff": base_repeat,
        "baseline_roll_deg_per_step": base_roll,
        "baseline_pitch_deg_per_step": base_pitch,
        "sensitivity": _jsonable(sens_summary),
        "sign_expectation_from_kinematics": {
            "left_hip_roll_plus": "roll decreases (negative); COM y increases",
            "left_hip_roll_minus": "roll increases / more negative? inverse of above",
            "left_ankle_plus": "pitch decreases (negative); COM x decreases",
            "left_hip_pitch_plus": "pitch decreases (negative); COM x decreases",
            "left_knee_plus": "pitch increases (positive); COM x increases",
        },
        "probe_notes": [
            "Sequential single-env rollouts, each reset(seed=0) then identical initial state; only one joint target is offset by +/- delta from step 1 onward.",
            "This cancels cross-env stochastic delay phase and baseline drift; baseline_a/baseline_b repeatability is reported explicitly.",
            "Latency includes official stochastic 3-6 physics-step command delay plus joint dynamics.",
        ],
        "artifacts": {"metrics_csv": str(csv_path), "summary_json": str(run_dir / "probe_seq_summary.json")},
    }
    (run_dir / "probe_seq_summary.json").write_text(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
    print(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
    return 0


def run_validation(args):
    """1b-R small single-factor validation:
    old C22 C0 vs new coordinated C22 C0 (pose only),
    new C22 C1 v1 vs new C22 C1 v2 (controller only).
    """
    t0 = time.time()
    run_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else HERE / "runs" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_validation"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)
    probe_cfg, cfg_meta = build_smoke_cfg(2, args.seed, friction=args.friction)
    soft_factor = float(
        getattr(probe_cfg.scene.entities["robot"].articulation, "soft_joint_pos_limit_factor", 0.9)
    )
    cpu_model, cpu_data = _load_cpu_model()
    home_qpos = _read_home_qpos(cpu_model)
    jnames_cpu = [
        _normalize_name(mujoco.mj_id2name(cpu_model, mujoco.mjtObj.mjOBJ_JOINT, j))
        for j in range(cpu_model.njnt)
        if cpu_model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    ]
    home_cpu = {n: float(home_qpos[_joint_qpos_index(cpu_model, n)]) for n in jnames_cpu}
    soft_limits_cpu = _soft_limits_by_joint(cpu_model, jnames_cpu, soft_factor)
    polys = _left_foot_support_polygons(cpu_model, cpu_data, home_qpos)
    old_target = dict(home_cpu)
    old_target["right_knee"] = -0.9
    old_target["right_hip_pitch"] = home_cpu["right_hip_pitch"] + 0.3
    old_target["right_ankle"] = home_cpu["right_ankle"] - 0.1
    old_target["left_hip_roll"] = home_cpu["left_hip_roll"] + math.radians(22.0)
    new_target = {n: float(NEW_COORD_C22_TARGET[n]) for n in jnames_cpu}
    old_screen, old_pose, _ = _screen_explicit_target(
        cpu_model, cpu_data, home_qpos, old_target, soft_limits_cpu, 0.06, 0.02
    )
    new_screen, new_pose, _ = _screen_explicit_target(
        cpu_model, cpu_data, home_qpos, new_target, soft_limits_cpu, 0.06, 0.02
    )
    for rec, pose in ((old_screen, old_pose), (new_screen, new_pose)):
        com = np.asarray(pose["com"])[:2]
        rec["support_polygon"] = {
            k: {"area_m2": v["area_m2"], "centroid": v["centroid"]}
            for k, v in polys.items()
        }
        rec["com_margin_bottom1mm_m"] = _polygon_margin(polys["bottom1mm"]["poly"], com)
        rec["com_margin_bottom2mm_m"] = _polygon_margin(polys["bottom2mm"]["poly"], com)
        rec["com_margin_full_m"] = _polygon_margin(polys["full"]["poly"], com)
    if old_screen["status"] != "available" or new_screen["status"] != "available":
        summary = {
            "run": {"mode": "validation_1bR", "status": "not_run_unavailable_candidate", "output_dir": str(run_dir)},
            "old_screen": _jsonable(old_screen),
            "new_screen": _jsonable(new_screen),
        }
        (run_dir / "validation_summary.json").write_text(json.dumps(_jsonable(summary), indent=2))
        print(json.dumps(_jsonable(summary), indent=2))
        return 3
    env_specs = [
        {"label": "old_C22_c0", "pose_name": "old_natural_C22", "controller": "c0", "pose": old_pose, "target": old_target, "screen": old_screen},
        {"label": "new_C22_c0", "pose_name": "new_coordinated_C22", "controller": "c0", "pose": new_pose, "target": new_target, "screen": new_screen},
        {"label": "new_C22_c1_v1", "pose_name": "new_coordinated_C22", "controller": "c1_v1", "pose": new_pose, "target": new_target, "screen": new_screen},
        {"label": "new_C22_c1_v2", "pose_name": "new_coordinated_C22", "controller": "c1_v2", "pose": new_pose, "target": new_target, "screen": new_screen},
    ]
    n = len(env_specs)
    cfg, cfg_meta = build_smoke_cfg(n, args.seed, friction=args.friction)
    device = args.device
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    robot = env.scene["robot"]
    action_term = env.action_manager.get_term("joint_pos")
    action_names = list(action_term.target_names)
    entity_names = _entity_joint_order(env, robot)
    model = env.sim.mj_model
    act_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
    calib_path = Path(getattr(act_cfg, "json_path", str(BAM_CALIBRATION_PATH)))
    calib_sha = _sha256(calib_path) if calib_path.is_file() else None
    calib = json.loads(calib_path.read_text())
    kt, R = float(calib["kt"]), float(calib["R"])
    vin_range = tuple(getattr(act_cfg, "vin_range", ()))
    expected_force_limit = max(vin_range) * kt / R if vin_range else float("nan")
    force_range = np.asarray(model.actuator_forcerange, dtype=np.float64)
    model_force_limit = (
        np.max(np.abs(force_range), axis=1).tolist() if force_range.ndim == 2 else None
    )
    soft_lo_entity = robot.data.soft_joint_pos_limits[0, :, 0].float()
    soft_hi_entity = robot.data.soft_joint_pos_limits[0, :, 1].float()
    soft_by_name = {
        name: (float(soft_lo_entity[i]), float(soft_hi_entity[i]))
        for i, name in enumerate(entity_names)
    }
    soft_lo_action = torch.tensor([soft_by_name[nm][0] for nm in action_names], dtype=torch.float32, device=device)
    soft_hi_action = torch.tensor([soft_by_name[nm][1] for nm in action_names], dtype=torch.float32, device=device)
    phys_by_name = {}
    for nm in action_names:
        jid = _find_id(model, mujoco.mjtObj.mjOBJ_JOINT, nm)
        phys_by_name[nm] = (float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1]))
    root_poses = np.asarray(
        [s["pose"]["base_pos"] + s["pose"]["base_quat_wxyz"] for s in env_specs],
        dtype=np.float64,
    )
    joint_dicts = [{nm: float(s["target"][nm]) for nm in action_names} for s in env_specs]
    base_target = torch.tensor(
        [[float(s["target"][nm]) for nm in action_names] for s in env_specs],
        dtype=torch.float32,
        device=device,
    )
    target_roll_deg = torch.tensor(
        [float(s["pose"]["base_rpy_deg"][0]) for s in env_specs], dtype=torch.float32, device=device
    )
    target_pitch_deg = torch.tensor(
        [float(s["pose"]["base_rpy_deg"][1]) for s in env_specs], dtype=torch.float32, device=device
    )
    env.reset()
    _write_states(env, robot, root_poses, joint_dicts)
    raw_c0 = _action_for_target(env, robot, base_target)
    geom_min_z = GeomMinZ(
        env,
        ["left_foot_collision", "right_foot_collision", "left_foot_upper_collision", "right_foot_upper_collision"],
    )
    cur = _measure(env, robot, geom_min_z, prev_com=None)
    initial_left_site = cur["left_site_pos"].clone()
    initial_right_site = cur["right_site_pos"].clone()
    target_com_xy = cur["com"][:, :2].clone()
    prev_left_site = cur["left_site_pos"].clone()
    prev_right_site = cur["right_site_pos"].clone()
    idx = {nm: i for i, nm in enumerate(action_names)}
    hr_idx, ank_idx = idx["left_hip_roll"], idx["left_ankle"]
    c_masks = {
        "c0": torch.tensor([s["controller"] == "c0" for s in env_specs], dtype=torch.bool, device=device),
        "c1_v1": torch.tensor([s["controller"] == "c1_v1" for s in env_specs], dtype=torch.bool, device=device),
        "c1_v2": torch.tensor([s["controller"] == "c1_v2" for s in env_specs], dtype=torch.bool, device=device),
    }
    c_params = {"c1_v1": dict(C1_V1_DEFAULTS), "c1_v2": dict(C1_V2_DEFAULTS)}
    c_versions = {
        e: (s["controller"] if s["controller"] != "c0" else "c0")
        for e, s in enumerate(env_specs)
    }
    prev_applied = base_target.clone()
    w_filt = torch.zeros((n, 2), dtype=torch.float32, device=device)
    prev_com = cur["com"].clone()
    weight_n = float(model.body_mass.sum()) * 9.81
    min_soft = [float("inf")] * n
    min_phys = [float("inf")] * n
    max_tilt = [0.0] * n
    min_right_z = [float("inf")] * n
    max_slip = [0.0] * n
    max_sat = [0.0] * n
    sat99 = [0] * n
    soft_exc = [0] * n
    phys_viol = [0] * n
    self_col = [0] * n
    other_con = [0] * n
    support_loss = [0] * n
    swing_con = [0] * n
    clr_low = [0] * n
    overflow_steps = [0] * n
    max_found = [0.0] * n
    max_ref_diff = [0.0] * n
    max_com_w_err = [0.0] * n
    max_com_v_diff = [0.0] * n
    max_torque_diff = [0.0] * n
    cop_valid = [0] * n
    contact_steps = [0] * n
    first_fail_step = [None] * n
    first_fail_reason = [None] * n
    all_reasons = [[] for _ in range(n)]
    clip_corr_hits = [0] * n
    clip_soft_hits = [0] * n
    rate_hits = [0] * n
    nonfinite = 0
    rows = []
    measurement_finite = True
    controller_ok = True
    for step in range(1, int(args.steps) + 1):
        ctrl = {
            "roll_err_deg": np.zeros(n),
            "pitch_err_deg": np.zeros(n),
            "com_err_x": np.zeros(n),
            "com_err_y": np.zeros(n),
            "com_vel_x": np.zeros(n),
            "com_vel_y": np.zeros(n),
            "wx_in": np.zeros(n),
            "wy_in": np.zeros(n),
            "wfx_in": np.zeros(n),
            "wfy_in": np.zeros(n),
            "hr_roll_term": np.zeros(n),
            "hr_wx_term": np.zeros(n),
            "hr_comy_term": np.zeros(n),
            "hr_comvy_term": np.zeros(n),
            "an_pitch_term": np.zeros(n),
            "an_wy_term": np.zeros(n),
            "an_comx_term": np.zeros(n),
            "an_comvx_term": np.zeros(n),
            "corr_hr": np.zeros(n),
            "corr_an": np.zeros(n),
            "tgt_hr": base_target[:, hr_idx].detach().cpu().numpy().copy(),
            "tgt_an": base_target[:, ank_idx].detach().cpu().numpy().copy(),
            "clip_corr": np.zeros(n, dtype=bool),
            "clip_soft": np.zeros(n, dtype=bool),
            "rate_lim": np.zeros(n, dtype=bool),
        }
        action = raw_c0.clone()
        rpy = torch.as_tensor(cur["rpy_deg"], dtype=torch.float32, device=device)
        roll_err_deg_all = _wrap_deg(rpy[:, 0] - target_roll_deg)
        pitch_err_deg_all = _wrap_deg(rpy[:, 1] - target_pitch_deg)
        roll_err_all = torch.deg2rad(roll_err_deg_all)
        pitch_err_all = torch.deg2rad(pitch_err_deg_all)
        wx_all = cur["ang_vel_b"][:, 0]
        wy_all = cur["ang_vel_b"][:, 1]
        com_err_all = target_com_xy - cur["com"][:, :2]
        com_vel_all = cur["com_vel_fd"][:, :2]
        for cname, version in (("c1_v1", "c1_v1"), ("c1_v2", "c1_v2")):
            mask = c_masks[cname]
            if not mask.any():
                continue
            p = c_params[version]
            alpha = float(p.get("vel_filter_alpha", 1.0))
            if alpha >= 1.0:
                wf = torch.stack([wx_all, wy_all], dim=-1)
            else:
                wf = alpha * w_filt + (1.0 - alpha) * torch.stack([wx_all, wy_all], dim=-1)
                w_filt[mask] = wf[mask]
            wfx, wfy = wf[:, 0], wf[:, 1]
            wx, wy = wx_all, wy_all
            hr_terms = {
                "roll": p["kp_roll"] * roll_err_all,
                "wx": p["kd_roll"] * wfx,
                "comy": p["kp_com_y"] * com_err_all[:, 1],
                "comvy": -p["kd_com_y"] * com_vel_all[:, 1],
            }
            an_terms = {
                "pitch": p["kp_pitch"] * pitch_err_all,
                "wy": p["kd_pitch"] * wfy,
                "comx": -p["kp_com_x"] * com_err_all[:, 0],
                "comvx": p["kd_com_x"] * com_vel_all[:, 0],
            }
            corr_hr_raw = hr_terms["roll"] + hr_terms["wx"] + hr_terms["comy"] + hr_terms["comvy"]
            corr_an_raw = an_terms["pitch"] + an_terms["wy"] + an_terms["comx"] + an_terms["comvx"]
            corr_hr = torch.clamp(corr_hr_raw, -p["max_correction_rad"], p["max_correction_rad"])
            corr_an = torch.clamp(corr_an_raw, -p["max_correction_rad"], p["max_correction_rad"])
            clip_corr = (corr_hr != corr_hr_raw) | (corr_an != corr_an_raw)
            desired_new = base_target.clone()
            desired_new[:, hr_idx] = base_target[:, hr_idx] + corr_hr
            desired_new[:, ank_idx] = base_target[:, ank_idx] + corr_an
            desired_soft = torch.minimum(
                torch.maximum(desired_new, (soft_lo_action + p["soft_clip_margin_rad"])[None, :]),
                (soft_hi_action - p["soft_clip_margin_rad"])[None, :],
            )
            clip_soft = (desired_soft != desired_new).any(dim=1)
            delta_t = desired_soft - prev_applied
            delta_clamped = torch.clamp(delta_t, -p["max_target_step_rad"], p["max_target_step_rad"])
            rate_lim = (delta_clamped != delta_t).any(dim=1)
            applied = prev_applied + delta_clamped
            act_c = _action_for_target(env, robot, applied)
            if not torch.isfinite(act_c).all():
                nonfinite += 1
                controller_ok = False
            action[mask] = act_c[mask]
            prev_applied[mask] = applied[mask]
            mnp = mask.detach().cpu().numpy()
            for key, arr in (
                ("roll_err_deg", roll_err_deg_all), ("pitch_err_deg", pitch_err_deg_all),
                ("com_err_x", com_err_all[:, 0]), ("com_err_y", com_err_all[:, 1]),
                ("com_vel_x", com_vel_all[:, 0]), ("com_vel_y", com_vel_all[:, 1]),
                ("wx_in", wx), ("wy_in", wy), ("wfx_in", wfx), ("wfy_in", wfy),
                ("hr_roll_term", hr_terms["roll"]), ("hr_wx_term", hr_terms["wx"]),
                ("hr_comy_term", hr_terms["comy"]), ("hr_comvy_term", hr_terms["comvy"]),
                ("an_pitch_term", an_terms["pitch"]), ("an_wy_term", an_terms["wy"]),
                ("an_comx_term", an_terms["comx"]), ("an_comvx_term", an_terms["comvx"]),
                ("corr_hr", corr_hr), ("corr_an", corr_an),
                ("tgt_hr", applied[:, hr_idx]), ("tgt_an", applied[:, ank_idx]),
            ):
                ctrl[key][mnp] = arr.detach().cpu().numpy()[mnp]
            ctrl["clip_corr"][mnp] = clip_corr.detach().cpu().numpy()[mnp]
            ctrl["clip_soft"][mnp] = clip_soft.detach().cpu().numpy()[mnp]
            ctrl["rate_lim"][mnp] = rate_lim.detach().cpu().numpy()[mnp]
            for e in range(n):
                if mnp[e]:
                    clip_corr_hits[e] += int(clip_corr[e].item())
                    clip_soft_hits[e] += int(clip_soft[e].item())
                    rate_hits[e] += int(rate_lim[e].item())
        env.step(action)
        m = _measure(env, robot, geom_min_z, prev_com=cur["com"])
        left_pos, right_pos = m["left_site_pos"], m["right_site_pos"]
        slip = torch.linalg.norm(left_pos[:, :2] - initial_left_site[:, :2], dim=1)
        left_vel = (left_pos[:, :2] - prev_left_site[:, :2]) / env.step_dt
        prev_left_site, prev_right_site = left_pos.clone(), right_pos.clone()
        for e in range(n):
            sf_fields = {
                "soft": float(m["soft_min_margin"][e].item()),
                "phys": float(m["joint_min_margin"][e].item()),
                "tilt": float(m["tilt_quat_deg"][e].item()),
                "rz": float(m["right_min_z"][e].item()),
                "l_cnt": float(m["left_count"][e].item()),
                "l_fn": float(m["left_fn"][e].item()),
                "r_cnt": float(m["right_count"][e].item()),
                "other": float(m["other_count"][e].item()),
                "self": float(m["self_collision_found"][e].item()),
                "sat_ratio": float(m["actuator_max_ratio"][e].item()),
                "sat99": int(m["actuator_sat99"][e].item()),
                "l_found": float(m["left_found_max"][e].item()),
                "r_found": float(m["right_found_max"][e].item()),
                "o_found": float(m["other_found_max"][e].item()),
                "ref_diff": max(float(m["ref_left_diff"][e].item()), float(m["ref_right_diff"][e].item())),
                "nan": bool(torch.isnan(m["com"][e]).any().item() or torch.isnan(m["joint_pos"][e]).any().item() or torch.isnan(m["actuator_force"][e]).any().item()),
            }
            min_soft[e] = min(min_soft[e], sf_fields["soft"])
            min_phys[e] = min(min_phys[e], sf_fields["phys"])
            max_tilt[e] = max(max_tilt[e], sf_fields["tilt"])
            min_right_z[e] = min(min_right_z[e], sf_fields["rz"])
            max_slip[e] = max(max_slip[e], float(slip[e].item()))
            max_sat[e] = max(max_sat[e], sf_fields["sat_ratio"])
            sat99[e] += sf_fields["sat99"]
            if sf_fields["soft"] < 0: soft_exc[e] += 1
            if sf_fields["phys"] <= 0: phys_viol[e] += 1
            if sf_fields["self"] > 0: self_col[e] += 1
            if sf_fields["other"] > 0: other_con[e] += 1
            if sf_fields["l_cnt"] <= 0 or sf_fields["l_fn"] < 0.05 * weight_n: support_loss[e] += 1
            if sf_fields["r_cnt"] > 0: swing_con[e] += 1
            if sf_fields["rz"] < 0.02: clr_low[e] += 1
            if sf_fields["l_found"] > 16 or sf_fields["r_found"] > 16 or sf_fields["o_found"] > 128: overflow_steps[e] += 1
            max_found[e] = max(max_found[e], sf_fields["l_found"], sf_fields["r_found"], sf_fields["o_found"])
            max_ref_diff[e] = max(max_ref_diff[e], sf_fields["ref_diff"])
            max_com_w_err[e] = max(max_com_w_err[e], float(m["com_weighted_err"]))
            max_com_v_diff[e] = max(max_com_v_diff[e], float(torch.linalg.norm(m["com_vel_fd"][e].cpu() - m["com_vel_cvel"][e].cpu()).item()))
            max_torque_diff[e] = max(max_torque_diff[e], float(m["torque_field_diff"]))
            if (m["left_stats"] and m["left_stats"].get("available") and bool(m["left_stats"]["has_cop"][e].item())) or (m["right_stats"] and m["right_stats"].get("available") and bool(m["right_stats"]["has_cop"][e].item())):
                cop_valid[e] += 1
            if sf_fields["l_cnt"] > 0 or sf_fields["r_cnt"] > 0: contact_steps[e] += 1
            reasons = []
            if sf_fields["nan"]: reasons.append("nan_state")
            if sf_fields["l_cnt"] <= 0 or sf_fields["l_fn"] < 0.05 * weight_n: reasons.append("support_contact_lost")
            if sf_fields["r_cnt"] > 0: reasons.append("swing_foot_contact")
            if sf_fields["rz"] < 0.02: reasons.append("swing_clearance_below_0.02m")
            if sf_fields["other"] > 0: reasons.append("other_body_contact")
            if sf_fields["self"] > 0: reasons.append("self_collision")
            if sf_fields["phys"] <= 0: reasons.append("physical_joint_limit")
            if sf_fields["soft"] < 0: reasons.append("soft_limit_exceeded")
            if sf_fields["tilt"] > 70.0: reasons.append("tilt_gt_70deg")
            if first_fail_step[e] is None and reasons:
                first_fail_step[e] = step
                first_fail_reason[e] = reasons
            for r in reasons:
                if r not in all_reasons[e]: all_reasons[e].append(r)
            row = {
                "step": step, "t_s": round(step * env.step_dt, 6), "env": e,
                "label": env_specs[e]["label"], "pose": env_specs[e]["pose_name"],
                "controller": env_specs[e]["controller"],
                "com_x": float(m["com"][e, 0].item()), "com_y": float(m["com"][e, 1].item()), "com_z": float(m["com"][e, 2].item()),
                "com_vx_fd": float(m["com_vel_fd"][e, 0].item()), "com_vy_fd": float(m["com_vel_fd"][e, 1].item()), "com_vz_fd": float(m["com_vel_fd"][e, 2].item()),
                "com_vx_cvel": float(m["com_vel_cvel"][e, 0].item()), "com_vy_cvel": float(m["com_vel_cvel"][e, 1].item()), "com_vz_cvel": float(m["com_vel_cvel"][e, 2].item()),
                "roll_deg": float(m["rpy_deg"][e][0]), "pitch_deg": float(m["rpy_deg"][e][1]), "yaw_deg": float(m["rpy_deg"][e][2]),
                "tilt_deg": float(m["tilt_quat_deg"][e].item()), "tilt_target_deg": float(target_roll_deg[e]),
                "angvel_x_rad_s": float(m["ang_vel_b"][e, 0].item()), "angvel_y_rad_s": float(m["ang_vel_b"][e, 1].item()), "angvel_z_rad_s": float(m["ang_vel_b"][e, 2].item()),
                "roll_err_deg_ctrl": float(ctrl["roll_err_deg"][e]), "pitch_err_deg_ctrl": float(ctrl["pitch_err_deg"][e]),
                "com_err_x_m_ctrl": float(ctrl["com_err_x"][e]), "com_err_y_m_ctrl": float(ctrl["com_err_y"][e]),
                "com_vel_x_ctrl": float(ctrl["com_vel_x"][e]), "com_vel_y_ctrl": float(ctrl["com_vel_y"][e]),
                "wx_in_ctrl": float(ctrl["wx_in"][e]), "wy_in_ctrl": float(ctrl["wy_in"][e]),
                "wfx_in_ctrl": float(ctrl["wfx_in"][e]), "wfy_in_ctrl": float(ctrl["wfy_in"][e]),
                "hr_term_roll": float(ctrl["hr_roll_term"][e]), "hr_term_wx": float(ctrl["hr_wx_term"][e]),
                "hr_term_comy": float(ctrl["hr_comy_term"][e]), "hr_term_comvy": float(ctrl["hr_comvy_term"][e]),
                "an_term_pitch": float(ctrl["an_pitch_term"][e]), "an_term_wy": float(ctrl["an_wy_term"][e]),
                "an_term_comx": float(ctrl["an_comx_term"][e]), "an_term_comvx": float(ctrl["an_comvx_term"][e]),
                "corr_hip_roll_rad": float(ctrl["corr_hr"][e]), "corr_ankle_rad": float(ctrl["corr_an"][e]),
                "target_hip_roll_rad": float(ctrl["tgt_hr"][e]), "target_ankle_rad": float(ctrl["tgt_an"][e]),
                "corr_clipped": bool(ctrl["clip_corr"][e]), "soft_clipped": bool(ctrl["clip_soft"][e]), "rate_limited": bool(ctrl["rate_lim"][e]),
                "left_contact_count": sf_fields["l_cnt"], "left_normal_force_n": sf_fields["l_fn"],
                "left_ref_force_z_n": float(m["ref_left_fz"][e].item()), "left_found_max": sf_fields["l_found"],
                "left_cop_x": float(m["left_cop"][e, 0].item()), "left_cop_y": float(m["left_cop"][e, 1].item()),
                "right_contact_count": sf_fields["r_cnt"], "right_normal_force_n": sf_fields["r_fn"] if False else float(m["right_fn"][e].item()),
                "right_found_max": sf_fields["r_found"],
                "right_cop_x": float(m["right_cop"][e, 0].item()), "right_cop_y": float(m["right_cop"][e, 1].item()),
                "right_foot_min_z_m": sf_fields["rz"],
                "right_foot_site_x": float(right_pos[e, 0].item()), "right_foot_site_y": float(right_pos[e, 1].item()), "right_foot_site_z": float(right_pos[e, 2].item()),
                "left_foot_site_x": float(left_pos[e, 0].item()), "left_foot_site_y": float(left_pos[e, 1].item()), "left_foot_site_z": float(left_pos[e, 2].item()),
                "left_foot_slip_m": float(slip[e].item()), "left_foot_vel_x_m_s": float(left_vel[e, 0].item()), "left_foot_vel_y_m_s": float(left_vel[e, 1].item()),
                "other_body_contact_count": sf_fields["other"], "other_body_force_n": float(m["other_fn"][e].item()),
                "other_found_max": sf_fields["o_found"], "self_collision_found": sf_fields["self"],
                "joint_min_margin_rad": sf_fields["phys"], "soft_min_margin_rad": sf_fields["soft"],
                "actuator_force_max_nm": float(m["actuator_force"][e].abs().max().item()),
                "qfrc_actuator_max_nm": float(m["qfrc_actuator"][e].abs().max().item()),
                "actuator_max_ratio": sf_fields["sat_ratio"], "actuator_sat95_count": int(m["actuator_sat95"][e].item()), "actuator_sat99_count": sf_fields["sat99"],
                "torque_field_diff": float(m["torque_field_diff"]),
                "failure_reasons": ";".join(reasons), "nan_state": sf_fields["nan"],
            }
            row.update(_joint_log_fields(m, e, action_names, entity_names, prev_applied[e]))
            rows.append(row)
        cur = m
        if not torch.isfinite(cur["com"]).all():
            measurement_finite = False
    elapsed = time.time() - t0
    env_results = {}
    for e, spec in enumerate(env_specs):
        hold = first_fail_step[e] * env.step_dt if first_fail_step[e] is not None else int(args.steps) * env.step_dt
        env_results[spec["label"]] = {
            "pose_name": spec["pose_name"], "controller": spec["controller"],
            "screen": _jsonable(spec["screen"]),
            "hold_time_s_provisional": hold,
            "first_failure_step": first_fail_step[e],
            "first_failure_reasons": first_fail_reason[e],
            "all_failure_reasons_seen": all_reasons[e],
            "soft_limit_excursion_steps": soft_exc[e],
            "physical_limit_violation_steps": phys_viol[e],
            "self_collision_steps": self_col[e],
            "other_body_contact_steps": other_con[e],
            "support_contact_loss_steps": support_loss[e],
            "swing_foot_contact_steps": swing_con[e],
            "swing_clearance_below_0.02m_steps": clr_low[e],
            "sensor_overflow_steps": overflow_steps[e],
            "max_found_count": max_found[e],
            "sat99_total": sat99[e],
            "max_actuator_ratio": max_sat[e],
            "min_soft_margin_rad": min_soft[e],
            "min_physical_margin_rad": min_phys[e],
            "max_tilt_deg": max_tilt[e],
            "min_right_foot_z_m": min_right_z[e],
            "max_left_foot_slip_m": max_slip[e],
            "max_ref_force_diff_n": max_ref_diff[e],
            "max_com_weighted_error_m": max_com_w_err[e],
            "max_com_vel_fd_vs_cvel_diff_m_s": max_com_v_diff[e],
            "max_torque_field_diff_nm": max_torque_diff[e],
            "cop_valid_steps": cop_valid[e], "contact_steps": contact_steps[e],
            "measurement_valid": bool(measurement_finite and overflow_steps[e] == 0 and max_ref_diff[e] < 1e-4),
            "controller_running": bool(controller_ok and nonfinite == 0),
            "balance_success": "not_evaluated_in_1bR_small_validation",
            "controller_clip_correction_hits": clip_corr_hits[e],
            "controller_clip_soft_limit_hits": clip_soft_hits[e],
            "controller_rate_limit_hits": rate_hits[e],
        }
    csv_path = run_dir / "validation_metrics.csv"
    if rows:
        fields = list(rows[0].keys())
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in rows:
                w.writerow(row)
    summary = {
        "run": {
            "mode": "validation_1bR",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "output_dir": str(run_dir),
            "seed": args.seed, "num_envs": n, "steps": int(args.steps),
            "duration_s": int(args.steps) * env.step_dt,
            "elapsed_s": elapsed, "device": str(env.device),
            "mujoco_log_location": str(run_dir / "MUJOCO_LOG.TXT"),
            "balance_success_policy": "not_evaluated_in_1bR_small_validation",
        },
        "config": _jsonable(cfg_meta),
        "physics_timing": {
            "physics_dt": float(env.physics_dt), "step_dt": float(env.step_dt),
            "physics_hz": 1.0 / float(env.physics_dt), "control_hz": 1.0 / float(env.step_dt),
            "contact_profile": "ground (make_stand_config play=True; get_wonderduck_contact_spec)",
            "terrain": "plane", "friction": float(args.friction), "random_perturbations": "none",
        },
        "actuator_config": {
            "calibration_path": str(calib_path), "calibration_sha256": calib_sha,
            "expected_sha256": BAM_CALIBRATION_SHA256, "kt": kt, "R": R,
            "delay_min_lag": getattr(act_cfg, "delay_min_lag", None),
            "delay_max_lag": getattr(act_cfg, "delay_max_lag", None),
            "delay_update_period": getattr(act_cfg, "delay_update_period", None),
            "delay_hold_prob": getattr(act_cfg, "delay_hold_prob", None),
            "delay_per_env_phase": getattr(act_cfg, "delay_per_env_phase", None),
            "kp_fw": getattr(act_cfg, "kp_fw", None), "vin_range": list(vin_range) if vin_range else None,
            "expected_force_limit_nm": expected_force_limit, "model_force_limits_nm": model_force_limit,
            "action_names": action_names, "entity_joint_names": entity_names,
            "soft_limit_factor": soft_factor,
        },
        "pose_screening": {"old_natural_C22": _jsonable(old_screen), "new_coordinated_C22": _jsonable(new_screen)},
        "controller_definitions": {
            "c0": {"type": "fixed joint targets, no feedback"},
            "c1_v1": {"version": "v1_original", "parameters": dict(C1_V1_DEFAULTS),
                      "state_variables": ["roll/pitch errors (world XYZ Euler, wrapped deg)",
                                          "body-frame angvel x/y (used directly, alpha=1.0)",
                                          "whole-body COM xy error vs initial COM xy",
                                          "whole-body COM xy velocity from subtree_com FD"],
                      "limits": {"max_correction_rad": C1_V1_DEFAULTS["max_correction_rad"],
                                 "soft_clip_margin_rad": C1_V1_DEFAULTS["soft_clip_margin_rad"],
                                 "max_target_step_rad": C1_V1_DEFAULTS["max_target_step_rad"]},
                      "controlled_joints": ["left_hip_roll", "left_ankle"]},
            "c1_v2": {"version": "v2_revised", "parameters": dict(C1_V2_DEFAULTS),
                      "changes_vs_v1": ["lower derivative gains", "low-pass filter angular velocity alpha=0.5",
                                        "correction clamp 0.20->0.05 rad", "soft clip margin 0.01->0.03 rad",
                                        "target rate limit 0.05->0.02 rad/step"],
                      "state_variables": ["same as v1; angular velocity low-pass filtered (alpha=0.5, initialized 0)"],
                      "limits": {"max_correction_rad": C1_V2_DEFAULTS["max_correction_rad"],
                                 "soft_clip_margin_rad": C1_V2_DEFAULTS["soft_clip_margin_rad"],
                                 "max_target_step_rad": C1_V2_DEFAULTS["max_target_step_rad"]},
                      "controlled_joints": ["left_hip_roll", "left_ankle"]},
        },
        "env_results": env_results,
        "comparisons": {
            "pose_factor_old_vs_new_c0": ["old_C22_c0", "new_C22_c0"],
            "controller_factor_v1_vs_v2_on_new_pose": ["new_C22_c1_v1", "new_C22_c1_v2"],
            "controller_effect_on_new_pose": ["new_C22_c0", "new_C22_c1_v2"],
        },
        "measurement_notes": {
            "com_velocity_primary": "subtree_com FD at 50 Hz (m/s)",
            "com_velocity_crosscheck": "cvel[root].linear per step (m/s)",
            "failure_hold_criteria_provisional": "same provisional criteria as 1b small trial; not final skill acceptance",
            "balance_success": "not evaluated in 1b-R small validation",
        },
        "artifacts": {"metrics_csv": str(csv_path), "summary_json": str(run_dir / "validation_summary.json")},
    }
    (run_dir / "validation_summary.json").write_text(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
    print(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
    return 0


def run_smoke(args):
    t0 = time.time()
    run_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else HERE
        / "runs"
        / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_smoke"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    # Keep MuJoCo's automatic warning log inside this run directory.
    os.chdir(run_dir)

    cfg, cfg_meta = build_smoke_cfg(args.num_envs, args.seed, friction=args.friction)
    device = args.device
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    robot = env.scene["robot"]
    action_term = env.action_manager.get_term("joint_pos")
    action_names = list(action_term.target_names)
    action_ids = action_term.target_ids
    entity_joint_names = _entity_joint_order(env, robot)

    # Actuator config / calibration metadata
    act_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
    calib_path = Path(getattr(act_cfg, "json_path", str(BAM_CALIBRATION_PATH)))
    calib = json.loads(calib_path.read_text())
    kt = float(calib["kt"])
    R = float(calib["R"])
    vin_range = tuple(getattr(act_cfg, "vin_range", ()))
    expected_force_limit = (
        max(vin_range) * kt / R if vin_range else float("nan")
    )
    model = env.sim.mj_model
    force_range = np.asarray(model.actuator_forcerange, dtype=np.float64)
    model_force_limit = (
        np.max(np.abs(force_range), axis=1).tolist()
        if force_range.ndim == 2
        else None
    )
    act_names = [
        _normalize_name(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i))
        for i in range(model.nu)
    ]

    # Validate static config values.
    physics_dt = float(env.physics_dt)
    step_dt = float(env.step_dt)
    checks = {}

    def add_check(name, passed, details):
        checks[name] = {
            "passed": bool(passed),
            "details": _jsonable(details),
        }

    add_check(
        "timing_50hz_200hz",
        abs(physics_dt - 0.005) < 1e-9
        and abs(step_dt - 0.02) < 1e-9
        and int(cfg.decimation) == 4,
        {
            "physics_dt": physics_dt,
            "step_dt": step_dt,
            "decimation": int(cfg.decimation),
            "physics_hz": 1.0 / physics_dt,
            "control_hz": 1.0 / step_dt,
        },
    )
    add_check(
        "official_bam_delay_3_6",
        getattr(act_cfg, "delay_min_lag", None) == 3
        and getattr(act_cfg, "delay_max_lag", None) == 6
        and getattr(act_cfg, "kp_fw", None) == 15.0
        and hasattr(act_cfg, "vin_range"),
        {
            "class": type(act_cfg).__name__,
            "delay_min_lag": getattr(act_cfg, "delay_min_lag", None),
            "delay_max_lag": getattr(act_cfg, "delay_max_lag", None),
            "delay_update_period": getattr(act_cfg, "delay_update_period", None),
            "kp_fw": getattr(act_cfg, "kp_fw", None),
            "vin": getattr(act_cfg, "vin", None),
            "vin_range": list(vin_range) if vin_range else None,
            "delay_per_env_phase": getattr(act_cfg, "delay_per_env_phase", None),
        },
    )
    calib_sha = _sha256(calib_path) if calib_path.is_file() else None
    add_check(
        "official_calibration",
        calib_sha == BAM_CALIBRATION_SHA256,
        {
            "calibration_path": str(calib_path),
            "sha256": calib_sha,
            "expected_sha256": BAM_CALIBRATION_SHA256,
            "kt": kt,
            "R": R,
            "expected_force_limit_nm": expected_force_limit,
            "model_force_range": _jsonable(force_range),
            "model_force_limits_nm": model_force_limit,
            "model_actuator_names": act_names,
            "action_names": action_names,
            "action_scale": action_term.scale
            if isinstance(action_term.scale, (int, float))
            else "tensor",
            "use_default_offset": bool(cfg.actions["joint_pos"].use_default_offset),
        },
    )

    # Build initial states on CPU kinematics model.
    cpu_model, cpu_data = _load_cpu_model()
    home_qpos = _read_home_qpos(cpu_model)
    home_by_name_cpu = {}
    for name in action_names:
        qadr = _joint_qpos_index(cpu_model, name)
        home_by_name_cpu[name] = float(home_qpos[qadr])
    # Use env's default joint positions as authoritative HOME order/values.
    offset_tensor = action_term.offset
    if not isinstance(offset_tensor, torch.Tensor):
        offset_tensor = torch.as_tensor(offset_tensor)
    offset_row = offset_tensor[0] if offset_tensor.ndim == 2 else offset_tensor
    default_by_name = {
        name: float(offset_row[i].item())
        for i, name in enumerate(action_names)
    }

    # env 0: left support, right leg lifted (candidate scheme-B/C-like pose)
    target0 = dict(default_by_name)
    target0["left_hip_roll"] = 0.38  # candidate support-side lean; within soft limit
    target0["right_knee"] = -0.9
    target0["right_hip_pitch"] = default_by_name["right_hip_pitch"] + 0.3
    target0["right_ankle"] = default_by_name["right_ankle"] - 0.1
    pose0 = _solve_flat_support_pose(
        cpu_model, cpu_data, target0, support_side="left", home_qpos=home_qpos
    )
    # env 1: double-support HOME
    home_pose = {
        "base_pos": [0.0, 0.0, WONDERDUCK_HOME_BASE_HEIGHT],
        "base_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
    }
    pose1 = dict(home_pose)
    target1 = dict(default_by_name)
    # env 2: body-ground contact trigger pose (for other-body sensor validation)
    trigger = _make_lying_trigger_pose(
        cpu_model, cpu_data, home_qpos, home_by_name_cpu
    )
    pose2 = {
        "base_pos": trigger["base_pos"],
        "base_quat_wxyz": trigger["base_quat_wxyz"],
    }
    target2 = dict(default_by_name)

    root_poses = np.array(
        [
            pose0["base_pos"] + pose0["base_quat_wxyz"],
            pose1["base_pos"] + pose1["base_quat_wxyz"],
            pose2["base_pos"] + pose2["base_quat_wxyz"],
        ],
        dtype=np.float64,
    )
    joint_dicts = [target0, target1, target2]
    if root_poses.shape[0] != env.num_envs:
        raise RuntimeError(
            f"smoke expects 3 envs, got {env.num_envs}; pass --num-envs 3"
        )

    # Reset once (no reset events in cfg), then write deterministic initial states.
    env.reset()
    _write_states(env, robot, root_poses, joint_dicts)
    desired = torch.tensor(
        [[d[name] for name in action_names] for d in joint_dicts],
        dtype=torch.float32,
        device=device,
    )
    raw_action = _action_for_target(env, robot, desired)

    # Desired targets in entity joint order for target-error checking.
    desired_entity = torch.tensor(
        [[d[name] for name in entity_joint_names] for d in joint_dicts],
        dtype=torch.float32,
        device=device,
    )

    geom_min_z = GeomMinZ(
        env,
        [
            "left_foot_collision",
            "right_foot_collision",
            "left_foot_upper_collision",
            "right_foot_upper_collision",
        ],
    )

    # Read initial state (before first step)
    prev_com = None
    metrics_rows = []
    series = []
    # Record step 0 (after write, before stepping)
    m0 = _measure(env, robot, geom_min_z, prev_com=prev_com)
    prev_com = m0["com"]
    series.append(m0)
    initial_snapshot = {
        "env0_pose": _jsonable(pose0),
        "env1_pose": _jsonable(pose1),
        "env2_trigger_pose": _jsonable(
            {
                "base_pos": pose2["base_pos"],
                "base_quat_wxyz": pose2["base_quat_wxyz"],
                "other_min_z": trigger["other_min_z"],
            }
        ),
        "initial_com": _jsonable(m0["com"]),
        "initial_com_weighted_err": _jsonable(m0["com_weighted_err"]),
        "initial_joint_margin_min": _jsonable(m0["joint_min_margin"]),
        "initial_soft_margin_min": _jsonable(m0["soft_min_margin"]),
        "initial_right_min_z": _jsonable(m0["right_min_z"]),
        "initial_left_min_z": _jsonable(m0["left_min_z"]),
        "initial_bias_max": _jsonable(m0["bias_max"]),
        "encoder_bias": _jsonable(robot.data.encoder_bias[:, action_ids].float()),
        "initial_joint_margins_by_name": _jsonable(
            {
                name: float(m0["soft_margin_per_joint"][0, i].item())
                for i, name in enumerate(m0["joint_entity_names"])
            }
            if m0["soft_margin_per_joint"] is not None
            else None
        ),
    }

    steps = int(args.steps)
    t_start_run = time.time()
    for step in range(1, steps + 1):
        _obs, _rew, _term, _trunc, _extras = env.step(raw_action)
        m = _measure(env, robot, geom_min_z, prev_com=prev_com)
        prev_com = m["com"]
        series.append(m)
        # target check (after action applied)
        target_err = float("nan")
        if m["joint_pos_target_action"] is not None:
            target_err = float(
                torch.max(
                    torch.abs(
                        m["joint_pos_target_action"].cpu()
                        - desired_entity.cpu()
                    )
                ).item()
            )
        # record one row per env for this step
        for e in range(env.num_envs):
            row = {
                "step": step,
                "t_s": round(step * step_dt, 6),
                "env": e,
                "com_x": float(m["com"][e, 0].item()),
                "com_y": float(m["com"][e, 1].item()),
                "com_z": float(m["com"][e, 2].item()),
                "com_vx_fd": float(m["com_vel_fd"][e, 0].item()),
                "com_vy_fd": float(m["com_vel_fd"][e, 1].item()),
                "com_vz_fd": float(m["com_vel_fd"][e, 2].item()),
                "com_vx_prop": float(m["com_vel_prop"][e, 0].item()),
                "com_vy_prop": float(m["com_vel_prop"][e, 1].item()),
                "com_vz_prop": float(m["com_vel_prop"][e, 2].item()),
                "com_vel_prop_err": float(
                    torch.linalg.norm(
                        m["com_vel_fd"][e].cpu() - m["com_vel_prop"][e].cpu()
                    ).item()
                ),
                "com_vel_cvel_err": float(
                    torch.linalg.norm(
                        m["com_vel_fd"][e].cpu() - m["com_vel_cvel"][e].cpu()
                    ).item()
                ),
                "tilt_deg": float(m["tilt_quat_deg"][e].item()),
                "roll_deg": float(m["rpy_deg"][e][0]),
                "pitch_deg": float(m["rpy_deg"][e][1]),
                "angvel_norm_rad_s": float(m["ang_vel_b"][e].norm().item()),
                "joint_min_margin_rad": float(m["joint_min_margin"][e].item()),
                "soft_min_margin_rad": float(m["soft_min_margin"][e].item()),
                "actuator_max_ratio": float(m["actuator_max_ratio"][e].item()),
                "actuator_sat99_count": int(m["actuator_sat99"][e].item()),
                "actuator_sat95_count": int(m["actuator_sat95"][e].item()),
                "left_contact_count": float(m["left_count"][e].item()),
                "left_normal_force_n": float(m["left_fn"][e].item()),
                "left_force_z_abs_n": float(m["left_fz"][e].item()),
                "ref_left_force_z_abs_n": float(m["ref_left_fz"][e].item()),
                "ref_right_force_z_abs_n": float(m["ref_right_fz"][e].item()),
                "left_cop_x": float(m["left_cop"][e, 0].item()),
                "left_cop_y": float(m["left_cop"][e, 1].item()),
                "right_contact_count": float(m["right_count"][e].item()),
                "right_normal_force_n": float(m["right_fn"][e].item()),
                "right_force_z_abs_n": float(m["right_fz"][e].item()),
                "right_cop_x": float(m["right_cop"][e, 0].item()),
                "right_cop_y": float(m["right_cop"][e, 1].item()),
                "right_foot_min_z_m": float(m["right_min_z"][e].item()),
                "right_upper_min_z_m": float(m["right_upper_min_z"][e].item()),
                "right_site_z_m": float(m["right_site_z"][e].item()),
                "left_foot_min_z_m": float(m["left_min_z"][e].item()),
                "left_upper_min_z_m": float(m["left_upper_min_z"][e].item()),
                "other_contact_count": float(m["other_count"][e].item()),
                "other_normal_force_n": float(m["other_fn"][e].item()),
                "self_collision_found": float(m["self_collision_found"][e].item()),
                "torque_field_diff": float(m["torque_field_diff"]),
                "target_error_max": target_err if e == 0 else float("nan"),
                "nan_state": bool(
                    torch.isnan(m["com"][e]).any().item()
                    or torch.isnan(m["joint_pos"][e]).any().item()
                    or torch.isnan(m["actuator_force"][e]).any().item()
                ),
            }
            metrics_rows.append(row)

    elapsed_run = time.time() - t_start_run
    elapsed_total = time.time() - t0

    # Aggregate checks / summaries
    def _series_tensor(key):
        return torch.stack([m[key] for m in series])

    # contact availability on settled samples
    left_counts = _series_tensor("left_count")
    right_counts = _series_tensor("right_count")
    other_counts = _series_tensor("other_count")
    self_counts = _series_tensor("self_collision_found")
    right_min_zs = _series_tensor("right_min_z")
    left_min_zs = _series_tensor("left_min_z")
    left_cops = _series_tensor("left_cop")
    right_cops = _series_tensor("right_cop")
    joint_margins = _series_tensor("joint_min_margin")
    soft_margins = _series_tensor("soft_min_margin")
    max_ratios = _series_tensor("actuator_max_ratio")
    sat99 = _series_tensor("actuator_sat99")
    sat95 = _series_tensor("actuator_sat95")
    com_errs = [m["com_weighted_err"] for m in series]
    com_vel_errs = [m["com_vel_prop_err"] for m in series]
    torque_diffs = [m["torque_field_diff"] for m in series]
    target_errs = []
    for sn, m in enumerate(series):
        if sn == 0:
            continue
        if m["joint_pos_target_action"] is not None:
            target_errs.append(
                float(
                    torch.max(
                        torch.abs(m["joint_pos_target_action"].cpu() - desired_entity.cpu())
                    ).item()
                )
            )

    # Detailed summary for each env
    env_summaries = {}
    env_names = ["env0_left_support_right_lift", "env1_double_support_home", "env2_other_body_trigger"]
    for e in range(env.num_envs):
        env_summaries[env_names[e] if e < len(env_names) else f"env{e}"] = {
            "left_contact_steps": int((left_counts[:, e] > 0).sum().item()),
            "right_contact_steps": int((right_counts[:, e] > 0).sum().item()),
            "left_contact_count_last": float(left_counts[-1, e].item()),
            "right_contact_count_last": float(right_counts[-1, e].item()),
            "left_normal_force_last": float(series[-1]["left_fn"][e].item()),
            "right_normal_force_last": float(series[-1]["right_fn"][e].item()),
            "left_cop_last": _jsonable(series[-1]["left_cop"][e]),
            "right_cop_last": _jsonable(series[-1]["right_cop"][e]),
            "left_cop_valid_steps": sum(
                1
                for m in series
                if m["left_stats"]
                and m["left_stats"].get("available")
                and bool(m["left_stats"]["has_cop"][e].item())
            ),
            "right_cop_valid_steps": sum(
                1
                for m in series
                if m["right_stats"]
                and m["right_stats"].get("available")
                and bool(m["right_stats"]["has_cop"][e].item())
            ),
            "left_force_shape": series[-1]["left_stats"].get("shapes")
            if series[-1]["left_stats"]
            else None,
            "right_force_shape": series[-1]["right_stats"].get("shapes")
            if series[-1]["right_stats"]
            else None,
            "right_foot_min_z_initial": float(right_min_zs[0, e].item()),
            "right_foot_min_z_last": float(right_min_zs[-1, e].item()),
            "right_foot_min_z_min": float(right_min_zs[:, e].min().item()),
            "left_foot_min_z_initial": float(left_min_zs[0, e].item()),
            "left_foot_min_z_last": float(left_min_zs[-1, e].item()),
            "other_contact_steps": int((other_counts[:, e] > 0).sum().item()),
            "other_contact_count_last": float(other_counts[-1, e].item()),
            "self_collision_steps": int((self_counts[:, e] > 0).sum().item()),
            "joint_min_margin_min": float(joint_margins[:, e].min().item()),
            "joint_min_margin_last": float(joint_margins[-1, e].item()),
            "soft_min_margin_min": float(soft_margins[:, e].min().item()),
            "actuator_max_ratio_max": float(max_ratios[:, e].max().item()),
            "actuator_sat99_steps": int((sat99[:, e] > 0).sum().item()),
            "actuator_sat95_steps": int((sat95[:, e] > 0).sum().item()),
            "tilt_deg_last": float(series[-1]["tilt_quat_deg"][e].item()),
            "com_last": _jsonable(series[-1]["com"][e]),
            "com_vel_fd_last": _jsonable(series[-1]["com_vel_fd"][e]),
        }

    # Checks based on smoke data
    e0 = 0
    e1 = 1 if env.num_envs > 1 else 0
    e2 = 2 if env.num_envs > 2 else None
    left_right_ok = (
        ((left_counts[:, e0] > 0) & (right_counts[:, e0] == 0)).any().item()
        and (left_counts[:, e1] > 0).any().item()
        and (right_counts[:, e1] > 0).any().item()
    )
    add_check(
        "contact_sensors_distinguish_left_right",
        left_right_ok,
        {
            "env0_any_step_left_contact_only": bool(
                ((left_counts[:, e0] > 0) & (right_counts[:, e0] == 0)).any().item()
            ),
            "env1_left_contact_steps": int((left_counts[:, e1] > 0).sum().item()),
            "env1_right_contact_steps": int((right_counts[:, e1] > 0).sum().item()),
            "env0_left_contact_steps": int((left_counts[:, e0] > 0).sum().item()),
            "env0_right_contact_steps": int((right_counts[:, e0] > 0).sum().item()),
            "shapes": {
                "left": series[-1]["left_stats"].get("shapes")
                if series[-1]["left_stats"]
                else None,
                "right": series[-1]["right_stats"].get("shapes")
                if series[-1]["right_stats"]
                else None,
            },
        },
    )
    cop_ok = False
    cop_details = {}
    if series[-1]["left_stats"] and series[-1]["left_stats"].get("available"):
        # check any valid CoP in env0 while left contact exists
        valid_steps = [
            i
            for i, m in enumerate(series)
            if bool(m["left_stats"]["has_cop"][e0].item())
            and bool(torch.isfinite(m["left_cop"][e0]).all().item())
        ]
        cop_ok = len(valid_steps) > 0
        # Cross-check reconstructed vertical contact force against existing
        # feet_ground_contact netforce reference on steps with reference contact.
        left_ref_errs = []
        right_ref_errs = []
        for m in series:
            for e in range(env.num_envs):
                if (
                    m["ref_found"][e, 0].item() > 0
                    and torch.isfinite(m["ref_left_fz"][e]).item()
                ):
                    left_ref_errs.append(
                        abs(float(m["left_fz"][e].item()) - float(m["ref_left_fz"][e].item()))
                    )
                if (
                    m["ref_found"][e, 1].item() > 0
                    and torch.isfinite(m["ref_right_fz"][e]).item()
                ):
                    right_ref_errs.append(
                        abs(float(m["right_fz"][e].item()) - float(m["ref_right_fz"][e].item()))
                    )
        max_force_ref_err = max(left_ref_errs + right_ref_errs) if (left_ref_errs or right_ref_errs) else None
        cop_details = {
            "env0_valid_cop_steps": len(valid_steps),
            "env0_last_left_cop": _jsonable(series[-1]["left_cop"][e0]),
            "env0_last_left_normal_force": _jsonable(series[-1]["left_fn"][e0]),
            "env0_last_left_force_z_abs": _jsonable(series[-1]["left_fz"][e0]),
            "env0_last_left_ref_force_z_abs": _jsonable(series[-1]["ref_left_fz"][e0]),
            "env0_last_left_contact_count": _jsonable(series[-1]["left_count"][e0]),
            "env1_last_left_cop": _jsonable(series[-1]["left_cop"][e1]),
            "env1_last_right_cop": _jsonable(series[-1]["right_cop"][e1]),
            "env1_last_left_normal_force": _jsonable(series[-1]["left_fn"][e1]),
            "env1_last_right_normal_force": _jsonable(series[-1]["right_fn"][e1]),
            "env1_last_left_force_z_abs": _jsonable(series[-1]["left_fz"][e1]),
            "env1_last_left_ref_force_z_abs": _jsonable(series[-1]["ref_left_fz"][e1]),
            "env1_last_right_force_z_abs": _jsonable(series[-1]["right_fz"][e1]),
            "env1_last_right_ref_force_z_abs": _jsonable(series[-1]["ref_right_fz"][e1]),
            "per_contact_vs_netforce_max_abs_diff_n": max_force_ref_err,
            "force_frame_note": "Per-contact force raw is contact-frame [normal,t1,t2]; reconstructed to world using normal/tangent; global_frame=True was not used.",
        }
    add_check("cop_computed_from_contact_points", cop_ok, cop_details)

    com_weighted_err_max = float(np.nanmax(np.asarray(com_errs)))
    com_vel_err_max = float(np.nanmax(np.asarray(com_vel_errs)))
    com_vel_cvel_err_max = float(
        np.nanmax(np.asarray([m["com_vel_cvel_err"] for m in series]))
    )
    add_check(
        "com_position_massweighted_consistent",
        math.isfinite(com_weighted_err_max) and com_weighted_err_max < 1e-4,
        {
            "max_abs_error_subtree_vs_massweighted_m": com_weighted_err_max,
            "com_initial": _jsonable(series[0]["com"]),
            "com_last": _jsonable(series[-1]["com"]),
        },
    )
    add_check(
        "com_velocity_readout_crosschecked",
        math.isfinite(com_vel_cvel_err_max),
        {
            "fd_vs_root_com_vel_w_max_error_m_s": com_vel_err_max,
            "fd_vs_cvel_root_max_error_m_s": com_vel_cvel_err_max,
            "root_com_vel_w_last": _jsonable(series[-1]["com_vel_prop"]),
            "cvel_linear_last": _jsonable(series[-1]["com_vel_cvel"]),
            "fd_vel_last": _jsonable(series[-1]["com_vel_fd"]),
            "note": "FD is (subtree_com_t - subtree_com_{t-1})/step_dt (whole-body COM); robot.data.root_com_vel_w is the root-body COM velocity property, not the whole-body COM velocity; cvel[root].linear is the whole-body COM velocity and should match FD.",
        },
    )

    # foot height / body contact checks
    right_lift_ok = bool((right_min_zs[0, e0] > 0.001).item())
    other_trigger_ok = bool(
        (other_counts[:, e2] > 0).any().item() if e2 is not None else False
    )
    add_check(
        "right_foot_height_and_other_body_contact",
        right_lift_ok and other_trigger_ok,
        {
            "env0_right_min_z_initial_m": float(right_min_zs[0, e0].item()),
            "env0_right_min_z_last_m": float(right_min_zs[-1, e0].item()),
            "env0_right_site_z_initial_m": float(series[0]["right_site_z"][e0].item()),
            "env1_right_min_z_initial_m": float(right_min_zs[0, e1].item()),
            "env2_other_body_contact_steps": int((other_counts[:, e2] > 0).sum().item())
            if e2 is not None
            else 0,
            "env2_other_body_force_max": float(series[-1]["other_fn"][e2].item())
            if e2 is not None
            else None,
            "env0_other_contact_steps": int((other_counts[:, e0] > 0).sum().item()),
            "env1_other_contact_steps": int((other_counts[:, e1] > 0).sum().item()),
        },
    )

    # initial soft-limit check for the candidate initial pose (env0)
    initial_soft_by_joint = (
        {
            name: float(series[0]["soft_margin_per_joint"][0, i].item())
            for i, name in enumerate(series[0]["joint_entity_names"])
        }
        if series[0]["soft_margin_per_joint"] is not None
        else None
    )
    initial_soft_ok = bool(
        initial_soft_by_joint is not None
        and min(initial_soft_by_joint.values()) > 0.0
        and float(series[0]["joint_min_margin"][0].item()) > 0.0
    )
    add_check(
        "initial_pose_within_joint_soft_limits",
        initial_soft_ok,
        {
            "env0_initial_soft_margin_min_rad": _jsonable(
                series[0]["soft_min_margin"][0]
            ),
            "env0_initial_physical_margin_min_rad": _jsonable(
                series[0]["joint_min_margin"][0]
            ),
            "env0_initial_soft_margins_by_joint": _jsonable(initial_soft_by_joint),
            "env0_dynamic_soft_margin_min_rad": _jsonable(soft_margins[:, 0].min()),
            "env0_dynamic_soft_margin_min_joint": (
                series[int(soft_margins[:, 0].argmin().item())]["joint_entity_names"][
                    int(
                        series[int(soft_margins[:, 0].argmin().item())][
                            "soft_margin_argmin"
                        ][0]
                    )
                ]
                if soft_margins[:, 0].isfinite().any()
                and series[int(soft_margins[:, 0].argmin().item())][
                    "soft_margin_argmin"
                ]
                is not None
                else None
            ),
        },
    )

    # torque/joint limit checks
    model_force_diff = None
    if model_force_limit:
        model_force_diff = max(
            abs(x - expected_force_limit) for x in model_force_limit
        )
    torque_ok = (
        bool(torch.isfinite(torch.stack([m["actuator_force"] for m in series])).all())
        and bool(torch.isfinite(torch.stack([m["qfrc_actuator"] for m in series])).all())
        and math.isfinite(float(np.nanmax(np.asarray(torque_diffs))))
    )
    add_check(
        "actuator_torque_fields_and_limits",
        torque_ok,
        {
            "actuator_force_shape": list(series[-1]["actuator_force"].shape),
            "qfrc_actuator_shape": list(series[-1]["qfrc_actuator"].shape),
            "max_abs_actuator_force_minus_qfrc": float(np.nanmax(np.asarray(torque_diffs))),
            "model_force_limit_nm": model_force_limit,
            "expected_force_limit_from_calibration_nm": expected_force_limit,
            "model_vs_expected_limit_abs_diff": model_force_diff,
            "actuator_names_model": act_names,
            "actuator_names_action": action_names,
            "actuator_max_ratio_max": float(max_ratios.max().item()),
            "sat99_count_max": int(sat99.max().item()),
            "sat95_count_max": int(sat95.max().item()),
            "joint_min_margin_min_rad": float(joint_margins.min().item()),
            "soft_min_margin_min_rad": float(soft_margins.min().item()),
            "note": "actuator_force is actuation-space output; qfrc_actuator is joint-space generalized actuator force. They are compared, not conflated.",
        },
    )

    encoder_ok = False
    if target_errs:
        encoder_ok = max(target_errs) < 1e-4
    add_check(
        "encoder_bias_compensation_and_action_target",
        encoder_ok,
        {
            "encoder_bias_max_abs_rad": float(series[0]["bias_max"]),
            "target_error_after_step_max_rad": max(target_errs) if target_errs else None,
            "initial_pose_joint_margin_min_rad": float(series[0]["joint_min_margin"][0].item()),
            "initial_pose_soft_margin_min_rad": float(series[0]["soft_min_margin"][0].item()),
            "initial_site_error_m": float(pose0["site_error_m"]),
            "initial_site_rot_error": float(pose0["site_rot_error"]),
            "initial_self_collision_found": float(series[0]["self_collision_found"][0].item()),
        },
    )

    # NaN scan
    nan_rows = sum(1 for r in metrics_rows if r["nan_state"])
    add_check(
        "no_nan_state_in_smoke",
        nan_rows == 0,
        {"nan_rows": nan_rows, "total_rows": len(metrics_rows)},
    )

    # Write CSV
    csv_path = run_dir / "smoke_metrics.csv"
    if metrics_rows:
        fields = list(metrics_rows[0].keys())
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in metrics_rows:
                w.writerow(row)

    summary = {
        "run": {
            "mode": "smoke_1a",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "output_dir": str(run_dir),
            "seed": args.seed,
            "num_envs": env.num_envs,
            "steps": steps,
            "duration_s": steps * step_dt,
            "elapsed_run_s": elapsed_run,
            "elapsed_total_s": elapsed_total,
            "device": str(env.device),
            "host": platform.node(),
        },
        "config": _jsonable(cfg_meta),
        "actuator_config": {
            "calibration_path": str(calib_path),
            "calibration_sha256": calib_sha,
            "expected_sha256": BAM_CALIBRATION_SHA256,
            "kt": kt,
            "R": R,
            "delay_min_lag": getattr(act_cfg, "delay_min_lag", None),
            "delay_max_lag": getattr(act_cfg, "delay_max_lag", None),
            "delay_update_period": getattr(act_cfg, "delay_update_period", None),
            "delay_hold_prob": getattr(act_cfg, "delay_hold_prob", None),
            "delay_per_env_phase": getattr(act_cfg, "delay_per_env_phase", None),
            "kp_fw": getattr(act_cfg, "kp_fw", None),
            "vin": getattr(act_cfg, "vin", None),
            "vin_range": list(vin_range) if vin_range else None,
            "expected_force_limit_nm": expected_force_limit,
            "model_force_limits_nm": model_force_limit,
            "model_actuator_names": act_names,
            "action_names": action_names,
            "entity_joint_names": entity_joint_names,
        },
        "initial_snapshot": initial_snapshot,
        "env_summaries": env_summaries,
        "checks": checks,
        "all_checks_passed": all(v["passed"] for v in checks.values()),
        "artifacts": {"metrics_csv": str(csv_path)},
        "notes": [
            "Smoke only validates configuration, measurement and sensor plumbing.",
            "No PPO training, no 1b/1c grid experiments, no model/checkpoint overwrite.",
            "A/B/C balance success is NOT judged here.",
            "env0 is a single-leg candidate initial pose; env1 is double-support HOME; env2 is a lying trigger pose for other-body contact sensor validation.",
        ],
    }
    summary_path = run_dir / "smoke_summary.json"
    summary_path.write_text(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
    print(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False))
    return 0 if summary["all_checks_passed"] else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="Run 1a smoke test")
    ap.add_argument("--trial", action="store_true", help="Run small 1b trial (two screened candidates x C0/C1)")
    ap.add_argument("--probe", action="store_true", help="Run 1b-R single-joint perturbation sensitivity probe")
    ap.add_argument("--probe-delta", type=float, default=0.02, help="Probe: joint target step size (rad)")
    ap.add_argument("--validation", action="store_true", help="Run 1b-R small single-factor validation (pose + C1 v1/v2)")
    ap.add_argument("--num-envs", type=int, default=3, help="Smoke expects 3 envs (single-leg, double-support, contact-trigger)")
    ap.add_argument("--steps", type=int, default=None, help="Control steps (default: smoke 15, trial 150)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--friction", type=float, default=1.0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--candidates", default="0,22", help="Trial: two comma-separated nominal tilt targets (deg), e.g. 0,22")
    ap.add_argument("--screen-tilts", default="0,4,10,15,20,22,24,26,28,30", help="Trial: tilt targets to report in screening table")
    ap.add_argument("--min-soft-margin", type=float, default=0.05, help="Trial screening: minimum initial soft-limit margin (rad)")
    ap.add_argument("--min-swing-clearance", type=float, default=0.02, help="Trial screening: minimum initial swing-foot clearance (m)")
    args = ap.parse_args()
    if sum(bool(x) for x in (args.smoke, args.trial, args.probe, args.validation)) != 1:
        raise SystemExit("Choose exactly one mode: --smoke, --trial, --probe, or --validation")
    if args.smoke:
        if args.num_envs != 3:
            raise SystemExit("Smoke harness currently requires exactly --num-envs 3 (three role-specialized envs).")
        if args.steps is None:
            args.steps = 15
        raise SystemExit(run_smoke(args))
    if args.trial:
        if args.steps is None:
            args.steps = 150
        raise SystemExit(run_trial(args))
    if args.probe:
        if args.steps is None:
            args.steps = 15
        raise SystemExit(run_probe_sequential(args))
    if args.validation:
        if args.steps is None:
            args.steps = 150
        raise SystemExit(run_validation(args))
    raise SystemExit("Specify --smoke, --trial, --probe, or --validation; full grid/1c are not authorized.")


if __name__ == "__main__":
    main()
