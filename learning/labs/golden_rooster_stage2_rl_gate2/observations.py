#!/usr/bin/env python3
"""Gate 2 independent actor/critic observation contract for residual golden rooster.

Actor (59D, deployable sensors only):
  0:3   base_ang_vel (IMU body rate, rad/s)
  3:6   projected_gravity (unitless body-frame gravity direction, [-1,1])
  6:20  joint_pos_rel (rad, encoder joint view - HOME)
  20:34 joint_vel (rad/s)
  34:48 last_residual u (clipped executed residual action, [-1,1])
  48:57 phase one-hot (9)
  57:58 sA [0,1]
  58:59 sB [0,1]

Critic = actor(59) + strictly separated privileged 19D (total 78D) built by
``build_privileged_observation``/``build_critic_observation``. Actor builder
never reads contact/COM/clearance/privileged keys.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

JOINT_NAMES = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
NUM_JOINTS = 14
PHASE_NAMES = (
    "init",
    "A_transfer",
    "A_hold",
    "B_transfer",
    "B_hold",
    "B_return",
    "A_hold2",
    "A_return",
    "center",
)
PHASE_ID = {name: i for i, name in enumerate(PHASE_NAMES)}
NUM_PHASES = len(PHASE_NAMES)
ACTOR_DIM = 59
PRIVILEGED_DIM = 19
CRITIC_DIM = ACTOR_DIM + PRIVILEGED_DIM

ACTOR_TERM_SPECS = (
    ("base_ang_vel", 3, "rad/s", "unbounded (body-frame angular velocity)", "IMU/robot.data.root_link_ang_vel_b"),
    ("projected_gravity", 3, "unitless", "[-1, 1] (unit vector components)", "IMU/robot.data.projected_gravity_b"),
    ("joint_pos_rel", 14, "rad", "[physical_joint_limit - HOME] per joint", "joint encoders (bias view; minus HOME)"),
    ("joint_vel", 14, "rad/s", "unbounded", "joint velocity sensor/robot.data.joint_vel"),
    ("last_residual", 14, "normalized action", "[-1, 1]", "previous executed clipped residual u"),
    ("phase_one_hot", 9, "one-hot", "{0,1}; sum=1", "frozen phase schedule step_idx"),
    ("sA", 1, "progress", "[0, 1]", "frozen schedule sA"),
    ("sB", 1, "progress", "[0, 1]", "frozen schedule sB"),
)

PRIVILEGED_SPECS = (
    ("base_lin_vel", 3, "m/s", "unbounded", "robot.data.root_link_vel_w / base linear velocity"),
    ("com_rel_home", 3, "m", "relative to HOME COM", "simulator subtree COM minus HOME COM"),
    ("com_vel_fd", 3, "m/s", "unbounded", "simulator COM finite-difference velocity"),
    ("foot_contact_count", 2, "count", ">=0", "per-foot contact sensor contact_count"),
    ("foot_normal_force_bw", 2, "BW", ">=0", "per-foot normal_force_sum / weight_n"),
    ("foot_min_z", 4, "m", "world z", "simulator mesh minimum z: left, left_upper, right, right_upper"),
    ("other_contact_count", 1, "count", ">=0", "non-foot body ground contact count"),
    ("self_collision_found", 1, "count", ">=0", "self-collision sensor found count"),
)

ACTOR_NORMALIZATION = (
    "raw physical units as specified; policy uses running observation normalizer "
    "(obs_normalization=True, mean/std from training, baked into ONNX); no "
    "uninformative constant padding dimensions"
)


def _batch(x: Any, dim: int, device: torch.device, name: str) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=torch.float32, device=device)
    if t.ndim == 1:
        t = t.unsqueeze(0)
    if t.ndim != 2 or t.shape[1] != dim:
        raise ValueError(f"{name} must have shape (N,{dim}), got {tuple(t.shape)}")
    return t


def _scalar_batch(x: Any, device: torch.device, name: str) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=torch.float32, device=device)
    if t.ndim == 0:
        t = t.unsqueeze(0)
    if t.ndim != 1:
        raise ValueError(f"{name} must have shape (N,), got {tuple(t.shape)}")
    return t


def phase_one_hot(phase_ids: Any, *, device: torch.device | None = None) -> torch.Tensor:
    p = torch.as_tensor(phase_ids, dtype=torch.long)
    if p.ndim == 0:
        p = p.unsqueeze(0)
    if p.ndim != 1:
        raise ValueError(f"phase_ids must be 1D, got {tuple(p.shape)}")
    if device is not None:
        p = p.to(device)
    if int(p.min()) < 0 or int(p.max()) >= NUM_PHASES:
        raise ValueError("phase_ids out of [0,8]")
    return torch.nn.functional.one_hot(p, NUM_PHASES).to(torch.float32)


def build_actor_observation(
    measure: dict[str, Any],
    phase_ids: Any,
    sA: Any,
    sB: Any,
    last_residual: Any,
    home_joint_pos: Any,
    *,
    encoder_bias: Any | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build 59D deployable actor obs.

    Only ``measure`` keys used here: ``ang_vel_b``, ``projected_gravity``,
    ``joint_pos``, ``joint_vel``. Privileged keys (com/contact/clearance/etc)
    are never read. ``last_residual`` is the previous executed clipped u in
    [-1,1]; it is validated rather than silently clipped here.
    """
    if device is None:
        cand = measure.get("joint_pos")
        if isinstance(cand, torch.Tensor):
            device = cand.device
        else:
            device = torch.device("cpu")
    device = torch.device(device)
    ang = _batch(measure["ang_vel_b"], 3, device, "measure.ang_vel_b")
    n = ang.shape[0]
    grav = _batch(measure["projected_gravity"], 3, device, "measure.projected_gravity")
    q = _batch(measure["joint_pos"], NUM_JOINTS, device, "measure.joint_pos")
    qd = _batch(measure["joint_vel"], NUM_JOINTS, device, "measure.joint_vel")
    home = _batch(home_joint_pos, NUM_JOINTS, device, "home_joint_pos")
    home = home.expand(n, -1)
    if encoder_bias is not None:
        bias = _batch(encoder_bias, NUM_JOINTS, device, "encoder_bias").expand(n, -1)
        q_obs = (q + bias) - home
    else:
        q_obs = q - home
    u = _batch(last_residual, NUM_JOINTS, device, "last_residual").expand(n, -1)
    if not bool(torch.isfinite(u).all()):
        raise ValueError("last_residual contains non-finite values")
    if bool((u.abs() > 1.0 + 1e-6).any()):
        raise ValueError("last_residual must be the executed clipped u in [-1,1]")
    u = torch.clamp(u, -1.0, 1.0)
    ph = phase_one_hot(phase_ids, device=device).expand(n, -1)
    sa = _scalar_batch(sA, device, "sA").expand(n)
    sb = _scalar_batch(sB, device, "sB").expand(n)
    if not bool(((sa >= 0.0) & (sa <= 1.0)).all()):
        raise ValueError("sA must be in [0,1]")
    if not bool(((sb >= 0.0) & (sb <= 1.0)).all()):
        raise ValueError("sB must be in [0,1]")
    obs = torch.cat([ang, grav, q_obs, qd, u, ph, sa.unsqueeze(1), sb.unsqueeze(1)], dim=1)
    if obs.shape != (n, ACTOR_DIM):
        raise RuntimeError(f"actor obs shape {tuple(obs.shape)} != {(n, ACTOR_DIM)}")
    return obs


def build_privileged_observation(
    measure: dict[str, Any],
    *,
    weight_n: float = 7.6551,
    home_com: Any | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build 19D simulator-only privileged vector for critic use only."""
    if device is None:
        cand = measure.get("joint_pos")
        device = cand.device if isinstance(cand, torch.Tensor) else torch.device("cpu")
    device = torch.device(device)
    ang_ref = _batch(measure["ang_vel_b"], 3, device, "measure.ang_vel_b")
    n = ang_ref.shape[0]
    if "base_lin_vel" in measure:
        lin = _batch(measure["base_lin_vel"], 3, device, "measure.base_lin_vel")
    elif "root_link_vel_w" in measure:
        lin = _batch(measure["root_link_vel_w"], 3, device, "measure.root_link_vel_w")
    else:
        raise KeyError("privileged base_lin_vel/root_link_vel_w is required")
    com = _batch(measure["com"], 3, device, "measure.com")
    if home_com is None:
        home_com_t = torch.zeros((1, 3), dtype=torch.float32, device=device)
    else:
        home_com_t = _batch(home_com, 3, device, "home_com")
    com_rel = com - home_com_t.expand(n, -1)
    com_vel = _batch(measure["com_vel_fd"], 3, device, "measure.com_vel_fd")
    lc = _scalar_batch(measure["left_count"], device, "left_count")
    rc = _scalar_batch(measure["right_count"], device, "right_count")
    lfn = _scalar_batch(measure["left_fn"], device, "left_fn")
    rfn = _scalar_batch(measure["right_fn"], device, "right_fn")
    lz = _scalar_batch(measure["left_min_z"], device, "left_min_z")
    luz = _scalar_batch(measure["left_upper_min_z"], device, "left_upper_min_z")
    rz = _scalar_batch(measure["right_min_z"], device, "right_min_z")
    ruz = _scalar_batch(measure["right_upper_min_z"], device, "right_upper_min_z")
    other = _scalar_batch(measure["other_count"], device, "other_count")
    selfc = _scalar_batch(measure["self_collision_found"], device, "self_collision_found")
    w = float(weight_n) if float(weight_n) > 0 else 1.0
    vec = torch.cat(
        [
            lin,
            com_rel,
            com_vel,
            torch.stack([lc, rc], dim=1),
            torch.stack([lfn / w, rfn / w], dim=1),
            torch.stack([lz, luz, rz, ruz], dim=1),
            other.unsqueeze(1),
            selfc.unsqueeze(1),
        ],
        dim=1,
    )
    if vec.shape != (n, PRIVILEGED_DIM):
        raise RuntimeError(f"privileged obs shape {tuple(vec.shape)} != {(n, PRIVILEGED_DIM)}")
    return vec


def build_critic_observation(actor_obs: torch.Tensor, privileged_obs: torch.Tensor) -> torch.Tensor:
    """Strictly separated critic observation = actor59 + privileged19 = 78D."""
    if actor_obs.ndim != 2 or actor_obs.shape[1] != ACTOR_DIM:
        raise ValueError(f"actor_obs shape {tuple(actor_obs.shape)} != (N,{ACTOR_DIM})")
    if privileged_obs.ndim != 2 or privileged_obs.shape[1] != PRIVILEGED_DIM:
        raise ValueError(f"privileged_obs shape {tuple(privileged_obs.shape)} != (N,{PRIVILEGED_DIM})")
    if actor_obs.shape[0] != privileged_obs.shape[0]:
        raise ValueError("actor/critic batch size mismatch")
    crit = torch.cat([actor_obs, privileged_obs], dim=1)
    if crit.shape[1] != CRITIC_DIM:
        raise RuntimeError("critic dim mismatch")
    return crit


def actor_names() -> list[str]:
    names = [f"base_ang_vel_{a}" for a in ("x", "y", "z")]
    names += [f"projected_gravity_{a}" for a in ("x", "y", "z")]
    names += [f"joint_pos_rel_{j}" for j in JOINT_NAMES]
    names += [f"joint_vel_{j}" for j in JOINT_NAMES]
    names += [f"last_residual_{j}" for j in JOINT_NAMES]
    names += [f"phase_{p}" for p in PHASE_NAMES]
    names += ["sA", "sB"]
    if len(names) != ACTOR_DIM:
        raise RuntimeError("actor name count mismatch")
    return names


def privileged_names() -> list[str]:
    names = [f"base_lin_vel_{a}" for a in ("x", "y", "z")]
    names += [f"com_rel_home_{a}" for a in ("x", "y", "z")]
    names += [f"com_vel_fd_{a}" for a in ("x", "y", "z")]
    names += ["left_contact_count", "right_contact_count"]
    names += ["left_normal_force_bw", "right_normal_force_bw"]
    names += ["left_min_z", "left_upper_min_z", "right_min_z", "right_upper_min_z"]
    names += ["other_contact_count", "self_collision_found"]
    if len(names) != PRIVILEGED_DIM:
        raise RuntimeError("privileged name count mismatch")
    return names


__all__ = [
    "JOINT_NAMES",
    "PHASE_NAMES",
    "PHASE_ID",
    "NUM_PHASES",
    "ACTOR_DIM",
    "PRIVILEGED_DIM",
    "CRITIC_DIM",
    "ACTOR_TERM_SPECS",
    "PRIVILEGED_SPECS",
    "ACTOR_NORMALIZATION",
    "phase_one_hot",
    "build_actor_observation",
    "build_privileged_observation",
    "build_critic_observation",
    "actor_names",
    "privileged_names",
]
