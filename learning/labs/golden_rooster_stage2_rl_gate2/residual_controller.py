#!/usr/bin/env python3
"""Gate 2: residual PPO interface controller (read-only port of Gate 1 adj6 + explicit residual hook).

This module does NOT modify the frozen controller, target, feed-forward or BAM
calibration files.  It provides:

* ``make_frozen_adj6_args(seed)`` -- the exact CLI configuration used by the
  frozen L-M1b reproduction runs (manifest common args + defaults).
* ``build_adj6_reference(args)`` -- precomputed kinematic profiles, schedule,
  per-step static references and feed-forward vectors.  Pure IC/geometry
  helpers are imported read-only from the frozen file after SHA256 verification.
* ``Adj6BatchController`` -- stateful per-env adj6 control law with independent
  phase/step index, integrator (with leak), phase anchors, sagittal/lateral
  filters, applied-target rate limiter and reset support.

Gate 2 adds the audited residual injection at q_base_pre (after frozen base
feedback/comp/feed-forward, before frozen soft/physical clip and rate limiter).
The Gate 1 controller_batch.py is kept unchanged and used as regression oracle.
Residual raw action -> clipped u in [-1,1]^14 -> delta_q = 0.01 rad * u.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import mujoco
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # /home/kelly/WonderDuck_RL
FROZEN_DIR = ROOT / "learning/labs/golden_rooster_stage2_lm1b/baseline_freeze"
FROZEN_CONTROLLER = FROZEN_DIR / "controller_robust.py"
FROZEN_TARGET = FROZEN_DIR / "target_trimmed_small4_adj6.json"
FROZEN_FF_B = FROZEN_DIR / "ff_b_trimmed_small4.json"
SF_DIR = ROOT / "learning/labs/stage6_stance_left_feasibility"

if str(SF_DIR) not in sys.path:
    sys.path.insert(0, str(SF_DIR))
import stance_feasibility as sf  # noqa: E402

EXPECTED_SHA256 = {
    "controller_robust.py": "4cfbfb21bc8fb52e89068eb94a2155876b73aeb5bf41297b922cfb477e09606f",
    "target_trimmed_small4_adj6.json": "0cec7e07d6e830545d6e9b0ad76ee5a0567324c2302c2e70f3e3bb6bbfbe2e29",
    "ff_b_trimmed_small4.json": "2062bea4d4cb1c9689bdc99a9607c21fbd25ede1a1a5445d27c77b5c8e711440",
    "wonderduck.json": "dc24ebc614f8ff7572848aab0976abe4362aab098e5a7c4d75680a21c02ba58d",
}
BAM_CALIBRATION = ROOT / "wonderduck_rl/src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/actuators/wonderduck.json"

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
B_PHASES = ("B_transfer", "B_hold", "B_return")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_frozen_files() -> dict[str, str]:
    """Check all Gate-1 frozen inputs and return their hashes."""
    files = {
        "controller_robust.py": FROZEN_CONTROLLER,
        "target_trimmed_small4_adj6.json": FROZEN_TARGET,
        "ff_b_trimmed_small4.json": FROZEN_FF_B,
        "wonderduck.json": BAM_CALIBRATION,
    }
    actual = {name: sha256_file(path) for name, path in files.items()}
    for name, expected in EXPECTED_SHA256.items():
        if actual[name] != expected:
            raise RuntimeError(f"Frozen file SHA mismatch for {name}: {actual[name]} != {expected}")
    return actual


def load_frozen_module() -> ModuleType:
    """Import the frozen controller read-only (no run/main side effects)."""
    verify_frozen_files()
    name = "_golden_rooster_frozen_controller_robust"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, FROZEN_CONTROLLER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load frozen controller: {FROZEN_CONTROLLER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _frozen_adj6_defaults() -> dict[str, Any]:
    """Return the exact namespace produced by frozen __main__ + adj6 overrides.

    Defaults are copied from the frozen argparse block (lines 803-863).  The
    override values are the frozen L-M1a adj6 command line recorded in
    baseline_freeze/BASELINE_FREEZE_MANIFEST.json and its reproduction configs.
    """
    values: dict[str, Any] = {
        "scheme": "C4",
        "y_target": 0.022,
        "seed": 0,
        "friction": 1.0,
        "vin_min": None,
        "vin_max": None,
        "delay_min": None,
        "delay_max": None,
        "bias_min": None,
        "bias_max": None,
        "obs_noise_q_rad": 0.0,
        "obs_noise_qv": 0.0,
        "obs_noise_rpy_deg": 0.0,
        "obs_noise_com_mm": 0.0,
        "obs_noise_ang": 0.0,
        "init_s": 0.5,
        "transfer_s": 2.0,
        "hold_a_s": 0.3,
        "transfer_b_s": 3.0,
        "hold_b_s": 1.5,
        "return_b_s": 4.0,  # adj6 override (default 3.0)
        "return_s": 3.0,
        "center_s": 1.0,
        "kp_joint": 1.53929,  # adj6
        "ki_joint": 0.70059,  # adj6
        "kd_joint": 0.0,
        "max_comp": 0.25,
        "max_target_step": 0.04,
        "print_every": 20,
        "out_csv": "",
        "out_dir": "",
        "z_arc": 0.008,  # adj6
        "kp_x": 8.0,
        "kd_x": 0.6,
        "kp_pitch": 1.2,
        "kd_pitch": 0.05,
        "max_sag": 0.08,
        "max_sag_step": 0.006,
        "kp_lat_y": 0.0,  # adj6
        "kp_lat_roll": 0.0,  # adj6
        "kd_lat_vy": 0.0,  # adj6
        "max_lat_roll": 0.08,
        "max_lat_step": 0.010,
        "reset_int_b": 1,
        "delta_y_b": 0.001,
        "delta_roll_b_deg": 0.0,
        "sagittal_in_b_only": 1,
        "sag_a_return": 1,  # adj6
        "sag_a_gain": 0.5,
        "a_lhr_bias": -0.02,  # adj6
        "center_sagittal": 1,  # adj6
        "sag_a_gain_center": -1.0,
        "load_observer_gain": 0.0,
        "load_observer_tau": 0.3,
        "load_observer_max": 0.25,
        "load_observer_joints": "leg10",
        "reset_int_center": 0,
        "comp_antiwindup": 0,
        "const_lat": 0.0,
        "ff_lhr": 0.0,
        "ff_json": "",
        "ff_a_json": "",
        "ff_b_json": str(FROZEN_FF_B),
        "target_json": str(FROZEN_TARGET),
        "support_ki_scale": 2.0254,  # adj6
        "int_clamp": 0.5,
        "int_leak": 0.5,  # adj6
        "reset_int_hold": 0,
        "head_mode": "home",
        "hold_a_default": 1.0,
        "ankle_share": 0.6,
        "hip_pitch_share": 0.4,
        "path_knots": 31,
        "path_style": "direct",  # adj6
        "lift_height": 0.020,
        "air_height": 0.020,
    }
    return values


FROZEN_ADJ6_ARGS = _frozen_adj6_defaults()


def make_frozen_adj6_args(seed: int = 0, **overrides: Any) -> argparse.Namespace:
    """Construct the exact frozen adj6 arguments for a given seed."""
    if any(k not in FROZEN_ADJ6_ARGS for k in overrides):
        raise KeyError(f"Unknown adj6 argument override(s): {sorted(set(overrides) - set(FROZEN_ADJ6_ARGS))}")
    values = dict(FROZEN_ADJ6_ARGS)
    values.update(overrides)
    values["seed"] = int(overrides.get("seed", seed))
    return argparse.Namespace(**values)


def validate_frozen_adj6_args(args: argparse.Namespace) -> None:
    """Gate 1 controller only ports the frozen adj6 configuration.

    Other frozen-controller variants (scheme A, load observer, obs noise, etc.)
    are intentionally rejected rather than silently simplified.
    """
    current = vars(args)
    allowed_nonfrozen = {"seed", "out_dir", "out_csv", "print_every"}
    for key, expected in FROZEN_ADJ6_ARGS.items():
        if key in allowed_nonfrozen:
            continue
        actual = current.get(key, expected)
        if isinstance(expected, float):
            if not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(f"Gate 1 only ports frozen adj6; {key}={actual!r} != {expected!r}")
        elif actual != expected:
            raise ValueError(f"Gate 1 only ports frozen adj6; {key}={actual!r} != {expected!r}")


def _as_float64_tensor(value: Any, device: torch.device, *, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(value), device=device, dtype=dtype)


@dataclass
class Adj6StaticReference:
    """State-independent frozen reference data shared by all envs/seeds."""

    args: argparse.Namespace
    frozen_module: ModuleType
    jn: list[str]
    home_j: np.ndarray
    leg10: np.ndarray
    soft_cpu: np.ndarray
    home_qpos: np.ndarray
    cpu_model: Any
    cpu_data: Any
    profile_ep: np.ndarray
    stage_b_path_q10: np.ndarray | None
    stage_b_path_qh: np.ndarray | None
    schedule_phases: list[str]
    schedule_phase_ids: np.ndarray
    schedule_sa: np.ndarray
    schedule_sb: np.ndarray
    q10_sched: np.ndarray
    qh_sched: np.ndarray
    ref_a_rpy_sched: np.ndarray
    ref_a_com_sched: np.ndarray
    ref_b_rpy_sched: np.ndarray
    ref_b_com_sched: np.ndarray
    ref_b0_rpy: np.ndarray
    ref_b0_com: np.ndarray
    ref_a0_rpy: np.ndarray
    ref_a0_com: np.ndarray
    ref_a1_rpy: np.ndarray
    ref_a1_com: np.ndarray
    ff_b_map: dict[str, float]
    path_diag: list[dict[str, Any]]


def _eval_interp(tab: np.ndarray, s: float) -> np.ndarray:
    s = float(np.clip(s, 0.0, 1.0))
    idx = s * (len(tab) - 1)
    i = int(math.floor(idx))
    f = idx - i
    if i >= len(tab) - 1:
        return tab[-1].copy()
    return tab[i] * (1 - f) + tab[i + 1] * f


def build_adj6_reference(args: argparse.Namespace | None = None, *, frozen=None) -> Adj6StaticReference:
    """Compute frozen adj6 kinematic profiles and the 780-step schedule table."""
    if args is None:
        args = make_frozen_adj6_args(seed=0)
    validate_frozen_adj6_args(args)
    if frozen is None:
        frozen = load_frozen_module()

    ik = frozen.build_ik()
    JN = ik["JN"]
    HOMEJ = ik["HOMEJ"]
    LEG10 = ik["LEG10"]
    SOFT = ik["SOFT"]

    profile, pose = ik["profile"](args.y_target)
    roll_knots = []
    for i in range(len(profile)):
        _, Rb = pose(profile[i])
        roll_knots.append(frozen.Rot.from_matrix(Rb).as_euler("xyz", degrees=True)[0])

    def qff(s):
        s = float(np.clip(s, 0, 1))
        idx = s * (len(profile) - 1)
        i = int(math.floor(idx))
        f = idx - i
        if i >= len(profile) - 1:
            return profile[-1].copy(), roll_knots[-1]
        return (
            profile[i] * (1 - f) + profile[i + 1] * f,
            roll_knots[i] * (1 - f) + roll_knots[i + 1] * f,
        )

    refA_rpy = []
    refA_com = []
    for i in range(len(profile)):
        rp, cm_ = frozen.static_ref_pose(ik, profile[i], HOMEJ[5:9])
        refA_rpy.append(rp)
        refA_com.append(cm_)

    def eval_refA(s):
        idx = float(np.clip(s, 0, 1)) * (len(profile) - 1)
        i = int(math.floor(idx))
        f = idx - i
        if i >= len(profile) - 1:
            return refA_rpy[-1], refA_com[-1]
        return (
            refA_rpy[i] * (1 - f) + refA_rpy[i + 1] * f,
            refA_com[i] * (1 - f) + refA_com[i + 1] * f,
        )

    if args.scheme == "B":
        tg = frozen.TARGETS["B"]
        q10_B = np.concatenate([np.array(tg["qL"]), np.array(tg["qR"])])
        qH_B = np.array(tg["qH"])
    elif args.scheme.startswith("C"):
        tg = frozen.TARGETS[args.scheme]
        q10_B = np.concatenate([np.array(tg["qL"]), np.array(tg["qR"])])
        qH_B = np.array(tg["qH"])
    else:
        q10_B = None
        qH_B = None
    if args.target_json:
        tp = json.loads(Path(args.target_json).read_text())
        if isinstance(tp, dict) and "pose" in tp:
            tp = tp["pose"]
        tp = np.asarray(tp, dtype=float)
        if tp.shape != (14,):
            raise ValueError("target-json must contain 14 joint angles")
        q10_B = np.concatenate([tp[0:5], tp[9:14]])
        qH_B = tp[5:9].copy()

    if q10_B is not None:
        path_q10_B, path_qH_B, path_diag = frozen.make_stageB_path(
            ik,
            profile[-1],
            HOMEJ[5:9],
            q10_B.copy(),
            qH_B.copy(),
            z_arc=args.z_arc,
            n=args.path_knots,
            path_style=args.path_style,
            lift_h=args.lift_height,
            air_h=args.air_height,
        )
    else:
        path_q10_B = path_qH_B = path_diag = None

    if path_q10_B is not None:
        refB_rpy = []
        refB_com = []
        for i in range(len(path_q10_B)):
            rp, cm_ = frozen.static_ref_pose(ik, path_q10_B[i], path_qH_B[i])
            refB_rpy.append(rp)
            refB_com.append(cm_)

        def eval_refB(sB):
            idx = float(np.clip(sB, 0, 1)) * (len(path_q10_B) - 1)
            i = int(math.floor(idx))
            f = idx - i
            if i >= len(path_q10_B) - 1:
                return refB_rpy[-1], refB_com[-1]
            return (
                refB_rpy[i] * (1 - f) + refB_rpy[i + 1] * f,
                refB_com[i] * (1 - f) + refB_com[i + 1] * f,
            )

        def eval_B(sB):
            sB = float(np.clip(sB, 0, 1))
            idx = sB * (len(path_q10_B) - 1)
            i = int(math.floor(idx))
            f = idx - i
            if i >= len(path_q10_B) - 1:
                return path_q10_B[-1].copy(), path_qH_B[-1].copy()
            return (
                path_q10_B[i] * (1 - f) + path_q10_B[i + 1] * f,
                path_qH_B[i] * (1 - f) + path_qH_B[i + 1] * f,
            )
    else:
        refB_rpy = refB_com = None

        def eval_refB(sB):
            raise RuntimeError("scheme has no B path")

        def eval_B(sB):
            raise RuntimeError("scheme has no B path")

    # Exact copy of frozen run() schedule construction.
    dt = 0.02
    sched = []

    def add_seg(name, dur, sA0, sA1, sB0=0.0, sB1=0.0):
        n = max(1, round(dur / dt))
        for i in range(n):
            u = (i + 1) / n
            u = (
                6 * u ** 5 - 15 * u ** 4 + 10 * u ** 3
                if (sA0 != sA1 or sB0 != sB1)
                else (1.0 if (sA0 == sA1 == 1 or sB0 == sB1 == 1) else 0.0)
            )
            sched.append((name, sA0 + (sA1 - sA0) * u, sB0 + (sB1 - sB0) * u))

    add_seg("init", args.init_s, 0, 0)
    if args.scheme == "A":
        add_seg("A_transfer", args.transfer_s, 0, 1)
        add_seg("hold", args.hold_a_s, 1, 1)
        add_seg("A_return", args.return_s, 1, 0)
        add_seg("center", args.center_s, 0, 0)
    else:
        add_seg("A_transfer", args.transfer_s, 0, 1)
        add_seg("A_hold", args.hold_a_s, 1, 1)
        add_seg("B_transfer", args.transfer_b_s, 1, 1, 0, 1)
        add_seg("B_hold", args.hold_b_s, 1, 1, 1, 1)
        add_seg("B_return", args.return_b_s, 1, 1, 1, 0)
        add_seg("A_hold2", args.hold_a_s, 1, 1, 0, 0)
        add_seg("A_return", args.return_s, 1, 0, 0, 0)
        add_seg("center", args.center_s, 0, 0, 0, 0)

    phase_names: list[str] = []
    phase_ids: list[int] = []
    sa_list: list[float] = []
    sb_list: list[float] = []
    q10_list: list[np.ndarray] = []
    qh_list: list[np.ndarray] = []
    ra_rpy: list[np.ndarray] = []
    ra_com: list[np.ndarray] = []
    rb_rpy: list[np.ndarray] = []
    rb_com: list[np.ndarray] = []
    for phase, sA, sB in sched:
        phase_names.append(phase)
        phase_ids.append(PHASE_ID.get(phase, -1))
        sa_list.append(float(sA))
        sb_list.append(float(sB))
        qA, _ = qff(sA)
        if q10_B is not None and sB > 0:
            q10, qH_t = eval_B(sB)
        else:
            q10 = qA
            if args.head_mode == "D":
                raise ValueError("Gate 1 controller only ports frozen adj6 (head_mode=home)")
            qH_t = HOMEJ[5:9].copy()
        q10_list.append(np.asarray(q10, dtype=float).copy())
        qh_list.append(np.asarray(qH_t, dtype=float).copy())
        rpa, cma = eval_refA(sA)
        ra_rpy.append(np.asarray(rpa, dtype=float).copy())
        ra_com.append(np.asarray(cma, dtype=float).copy())
        if refB_rpy is not None:
            rpb, cmb = eval_refB(sB)
            rb_rpy.append(np.asarray(rpb, dtype=float).copy())
            rb_com.append(np.asarray(cmb, dtype=float).copy())
        else:
            rb_rpy.append(np.full(3, np.nan))
            rb_com.append(np.full(3, np.nan))

    ff_b_map: dict[str, float] = {}
    if args.ff_b_json:
        ff_b_map = {str(k): float(v) for k, v in json.loads(Path(args.ff_b_json).read_text()).items()}

    if refB_rpy is not None:
        r0, c0 = eval_refB(0.0)
        ref_b0_rpy = np.asarray(r0, dtype=float).copy()
        ref_b0_com = np.asarray(c0, dtype=float).copy()
    else:
        ref_b0_rpy = np.full(3, np.nan)
        ref_b0_com = np.full(3, np.nan)
    a0r, a0c = eval_refA(0.0)
    a1r, a1c = eval_refA(1.0)

    return Adj6StaticReference(
        args=args,
        frozen_module=frozen,
        jn=list(JN),
        home_j=np.asarray(HOMEJ, dtype=float).copy(),
        leg10=np.asarray(LEG10),
        soft_cpu=np.asarray(SOFT, dtype=float).copy(),
        home_qpos=np.asarray(ik["home_qpos"], dtype=float).copy(),
        cpu_model=ik["cpu_model"],
        cpu_data=ik["cpu_data"],
        profile_ep=np.asarray(profile, dtype=float).copy(),
        stage_b_path_q10=None if path_q10_B is None else np.asarray(path_q10_B, dtype=float).copy(),
        stage_b_path_qh=None if path_qH_B is None else np.asarray(path_qH_B, dtype=float).copy(),
        schedule_phases=phase_names,
        schedule_phase_ids=np.asarray(phase_ids, dtype=np.int64),
        schedule_sa=np.asarray(sa_list, dtype=float),
        schedule_sb=np.asarray(sb_list, dtype=float),
        q10_sched=np.asarray(q10_list, dtype=float),
        qh_sched=np.asarray(qh_list, dtype=float),
        ref_a_rpy_sched=np.asarray(ra_rpy, dtype=float),
        ref_a_com_sched=np.asarray(ra_com, dtype=float),
        ref_b_rpy_sched=np.asarray(rb_rpy, dtype=float),
        ref_b_com_sched=np.asarray(rb_com, dtype=float),
        ref_b0_rpy=ref_b0_rpy,
        ref_b0_com=ref_b0_com,
        ref_a0_rpy=np.asarray(a0r, dtype=float).copy(),
        ref_a0_com=np.asarray(a0c, dtype=float).copy(),
        ref_a1_rpy=np.asarray(a1r, dtype=float).copy(),
        ref_a1_com=np.asarray(a1c, dtype=float).copy(),
        ff_b_map=ff_b_map,
        path_diag=path_diag or [],
    )


class ResidualAdj6BatchController:
    """Batch-capable, state-isolated frozen adj6 with Gate 2 residual hook.

    API contract:
    * Construct once from an ``env`` whose cfg was built by
      ``stance_feasibility.build_smoke_cfg(num_envs, seed, friction=1.0)`` and
      whose every env is at HOME (the caller writes HOME states similarly to
      ``sf._write_states``).
    * Call ``compute_step(measure)`` once per control step. It uses the current
      per-env phase entry, updates per-env state, returns ``raw_actions`` shape
      (N,14) and diagnostics. It increments each env's schedule index by one.
    * The caller steps the env with ``raw_actions`` and computes the next
      ``sf._measure(...)``.
    * Before calling again for a reset env, call ``reset(env_ids)``.

    No residual injection is implemented here (Gate 1).  The target-generation
    order exactly follows frozen lines 479-642.
    """

    def __init__(
        self,
        env,
        args: argparse.Namespace,
        ref: Adj6StaticReference | None = None,
        *,
        frozen=None,
    ) -> None:
        self.env = env
        self.args = args
        validate_frozen_adj6_args(args)
        if ref is None:
            ref = build_adj6_reference(args, frozen=frozen)
        self.ref = ref
        self.device = torch.device(env.device)
        robot = env.scene["robot"]
        at = env.action_manager.get_term("joint_pos")
        self.action_names = list(at.target_names)
        self.entity_names = sf._entity_joint_order(env, robot)
        self.action_idx = {n: i for i, n in enumerate(self.action_names)}
        self.entity_idx = {n: i for i, n in enumerate(self.entity_names)}
        self.entity_idx_t = torch.tensor(
            [self.entity_idx[n] for n in self.action_names], dtype=torch.long, device=self.device
        )
        off = at.offset
        self.home_row = (off[0] if off.ndim == 2 else off).detach().clone().to(self.device, dtype=torch.float32)
        self.offset = off
        self.scale = at.scale
        self.target_ids = at.target_ids
        self.robot = robot

        soft_lo_ent = robot.data.soft_joint_pos_limits[0, :, 0].float().cpu().numpy()
        soft_hi_ent = robot.data.soft_joint_pos_limits[0, :, 1].float().cpu().numpy()
        soft_by_name = {
            n: (float(soft_lo_ent[self.entity_idx[n]]), float(soft_hi_ent[self.entity_idx[n]]))
            for n in self.action_names
        }
        self.soft_lo = torch.tensor(
            [soft_by_name[n][0] for n in self.action_names], dtype=torch.float32, device=self.device
        )
        self.soft_hi = torch.tensor(
            [soft_by_name[n][1] for n in self.action_names], dtype=torch.float32, device=self.device
        )
        self.phys_lo = torch.tensor(
            [float(env.sim.mj_model.jnt_range[self._joint_id(n), 0]) for n in self.action_names],
            dtype=torch.float32,
            device=self.device,
        )
        self.phys_hi = torch.tensor(
            [
                float(env.sim.mj_model.jnt_range[self._joint_id(n), 1])
                for n in self.action_names
            ],
            dtype=torch.float32,
            device=self.device,
        )
        self.soft_lo_bound = self.soft_lo + 0.02
        self.soft_hi_bound = self.soft_hi - 0.02

        self.leg10_idx = [self.action_idx[ref.jn[k]] for k in ref.leg10]
        self.head_idx = [self.action_idx[ref.jn[k]] for k in range(5, 9)]
        self.idx_la = self.action_idx["left_ankle"]
        self.idx_ra = self.action_idx["right_ankle"]
        self.idx_lh = self.action_idx["left_hip_pitch"]
        self.idx_rh = self.action_idx["right_hip_pitch"]
        self.idx_lhr = self.action_idx["left_hip_roll"]

        # Static schedule tables -> device tensors; exact rounding via float32 for target assembly.
        self._phase_table = torch.as_tensor(ref.schedule_phase_ids, dtype=torch.long, device=self.device)
        self._sa_table = torch.as_tensor(ref.schedule_sa, dtype=torch.float64, device=self.device)
        self._sb_table = torch.as_tensor(ref.schedule_sb, dtype=torch.float64, device=self.device)
        self._q10_table = torch.as_tensor(ref.q10_sched, dtype=torch.float32, device=self.device)
        self._qh_table = torch.as_tensor(ref.qh_sched, dtype=torch.float32, device=self.device)
        self._ref_a_rpy_table = torch.as_tensor(ref.ref_a_rpy_sched, dtype=torch.float64, device=self.device)
        self._ref_a_com_table = torch.as_tensor(ref.ref_a_com_sched, dtype=torch.float64, device=self.device)
        self._ref_b_rpy_table = torch.as_tensor(ref.ref_b_rpy_sched, dtype=torch.float64, device=self.device)
        self._ref_b_com_table = torch.as_tensor(ref.ref_b_com_sched, dtype=torch.float64, device=self.device)
        self._ref_b0_rpy = torch.as_tensor(ref.ref_b0_rpy, dtype=torch.float64, device=self.device)
        self._ref_b0_com = torch.as_tensor(ref.ref_b0_com, dtype=torch.float64, device=self.device)

        self.ff_b_vec = torch.zeros_like(self.home_row)
        for n, v in ref.ff_b_map.items():
            self.ff_b_vec[self.action_idx[n]] = float(v)
        self.ff_a_vec = None
        self.ff_vec = None
        if args.ff_a_json or args.ff_json:
            raise ValueError("Gate 1 only ports frozen adj6; ff_a_json/ff_json must be empty")
        if args.ff_lhr != 0.0 or args.const_lat != 0.0:
            raise ValueError("Gate 1 only ports frozen adj6; ff_lhr/const_lat must be zero")

        # Per-env state. All state arrays are independent rows and reset by env_ids.
        n = int(env.num_envs)
        self.num_envs = n
        self._home_rows = self.home_row.unsqueeze(0).expand(n, -1).clone()
        self.step_idx = torch.zeros(n, dtype=torch.long, device=self.device)
        self.int_err = torch.zeros((n, 14), dtype=torch.float32, device=self.device)
        self.load_est = torch.zeros((n, 14), dtype=torch.float32, device=self.device)
        self.applied_prev = self._home_rows.clone()
        self.sag_prev = torch.zeros(n, dtype=torch.float64, device=self.device)
        self.lat_prev = torch.zeros(n, dtype=torch.float64, device=self.device)
        self.prev_phase_id = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.anchor_valid = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.anchor_x = torch.zeros(n, dtype=torch.float64, device=self.device)
        self.anchor_y = torch.zeros(n, dtype=torch.float64, device=self.device)
        self.anchor_roll = torch.zeros(n, dtype=torch.float64, device=self.device)
        self.anchor_pitch = torch.zeros(n, dtype=torch.float64, device=self.device)
        self.anchor_refb0_rpy = self._ref_b0_rpy.unsqueeze(0).expand(n, 3).clone()
        self.anchor_refb0_com = self._ref_b0_com.unsqueeze(0).expand(n, 3).clone()
        self.ar_valid = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.ar_x = torch.zeros(n, dtype=torch.float64, device=self.device)
        self.ar_pitch = torch.zeros(n, dtype=torch.float64, device=self.device)
        self.ar_ref_x1 = torch.full((n,), float(ref.ref_a1_com[0]), dtype=torch.float64, device=self.device)
        self.ar_ref_pitch1 = torch.full((n,), float(ref.ref_a1_rpy[1]), dtype=torch.float64, device=self.device)
        self._support_names = {
            "left_hip_yaw",
            "left_hip_roll",
            "left_hip_pitch",
            "left_knee",
            "left_ankle",
        }
        self._ki_vec = torch.tensor(
            [
                args.ki_joint * (args.support_ki_scale if n in self._support_names else 1.0)
                for n in self.action_names
            ],
            dtype=torch.float64,
            device=self.device,
        )

    def _joint_id(self, name: str) -> int:
        return sf._find_id(self.env.sim.mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)

    def reset(self, env_ids=None) -> None:
        """Reset controller state for selected envs only; others untouched."""
        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        elif isinstance(env_ids, torch.Tensor):
            ids = env_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        else:
            ids = torch.as_tensor(list(env_ids), dtype=torch.long, device=self.device).reshape(-1)
        if ids.numel() == 0:
            return
        self.step_idx[ids] = 0
        self.int_err[ids] = 0.0
        self.load_est[ids] = 0.0
        self.applied_prev[ids] = self.home_row.unsqueeze(0)
        self.sag_prev[ids] = 0.0
        self.lat_prev[ids] = 0.0
        self.prev_phase_id[ids] = -1
        self.anchor_valid[ids] = False
        self.anchor_x[ids] = 0.0
        self.anchor_y[ids] = 0.0
        self.anchor_roll[ids] = 0.0
        self.anchor_pitch[ids] = 0.0
        self.anchor_refb0_rpy[ids] = self._ref_b0_rpy.unsqueeze(0)
        self.anchor_refb0_com[ids] = self._ref_b0_com.unsqueeze(0)
        self.ar_valid[ids] = False
        self.ar_x[ids] = 0.0
        self.ar_pitch[ids] = 0.0
        self.ar_ref_x1[ids] = float(self.ref.ref_a1_com[0])
        self.ar_ref_pitch1[ids] = float(self.ref.ref_a1_rpy[1])

    def compute_step(self, measure: dict[str, Any], residual_raw_action: torch.Tensor | None = None) -> dict[str, Any]:
        """Compute one residual-adj6 control step for all envs.

        ``residual_raw_action`` is optional (default zero) with shape (N,14).
        u_clipped = clamp(raw, -1, +1), delta_q = 0.01 * u_clipped rad.
        Sequence: q_base_pre -> q_after_residual=q_base_pre+delta_q ->
        q_after_safety_clip=frozen clip -> q_des_final=frozen rate limit.
        All diagnostics required by Gate 2 are returned; raw_action is the
        final action passed to env.step (after encoder-bias inverse mapping).
        """
        args = self.args
        device = self.device
        n = self.num_envs
        L = len(self.ref.schedule_phases)
        idx = torch.clamp(self.step_idx, max=L - 1)
        phase_id = self._phase_table[idx]
        sA = self._sa_table[idx]
        sB = self._sb_table[idx]
        prev_phase_before = self.prev_phase_id.clone()

        # ---- base kinematic target (frozen lines 480-494) ----
        target = self._home_rows.clone()
        q10_t = self._q10_table[idx]
        qh_t = self._qh_table[idx]
        target[:, self.leg10_idx] = q10_t
        target[:, self.head_idx] = qh_t
        if args.a_lhr_bias != 0.0:
            bias_lhr = float(args.a_lhr_bias) * sA * (1.0 - torch.clamp(sB, 0.0, 1.0))
            target[:, self.idx_lhr] = target[:, self.idx_lhr] + bias_lhr.to(torch.float32)

        # ---- observations used by feedback (frozen lines 495-501) ----
        # Original uses numpy float32 scalar com_now; some Python-float
        # operations follow numpy NEP50 weak-scalar promotion (float32), so
        # keep both the exact float32 tensor and its float64-promoted view.
        com32 = _as_float64_tensor(measure["com"], device).to(torch.float32)
        com64 = com32.to(torch.float64)
        com_vel = _as_float64_tensor(measure["com_vel_fd"], device)
        rpy = _as_float64_tensor(measure["rpy_deg"], device)
        ang = _as_float64_tensor(measure["ang_vel_b"], device)
        if (
            args.obs_noise_q_rad
            or args.obs_noise_qv
            or args.obs_noise_rpy_deg
            or args.obs_noise_com_mm
            or args.obs_noise_ang
        ):
            raise ValueError("Gate 1 only ports frozen adj6 (zero observation-noise overrides)")

        path_exists = self.ref.stage_b_path_q10 is not None
        phase_is_b_transfer = phase_id == PHASE_ID["B_transfer"]
        phase_is_b_hold = phase_id == PHASE_ID["B_hold"]
        phase_is_b_return = phase_id == PHASE_ID["B_return"]
        in_b = (
            torch.zeros(n, dtype=torch.bool, device=device)
            if not path_exists
            else (phase_is_b_transfer | phase_is_b_hold | phase_is_b_return)
        )

        # ---- A_return ar_anchor transition (frozen lines 502-506) ----
        phase_is_areturn = phase_id == PHASE_ID["A_return"]
        if args.sag_a_return or args.center_sagittal:
            m_ar = phase_is_areturn & (prev_phase_before != PHASE_ID["A_return"])
            if m_ar.any():
                self.ar_valid = self.ar_valid.clone()
                self.ar_valid[m_ar] = True
                self.ar_x = self.ar_x.clone()
                self.ar_pitch = self.ar_pitch.clone()
                self.ar_ref_x1 = self.ar_ref_x1.clone()
                self.ar_ref_pitch1 = self.ar_ref_pitch1.clone()
                self.ar_x[m_ar] = com64[m_ar, 0]
                self.ar_pitch[m_ar] = rpy[m_ar, 1]
                self.ar_ref_x1[m_ar] = float(self.ref.ref_a1_com[0])
                self.ar_ref_pitch1[m_ar] = float(self.ref.ref_a1_rpy[1])
                self.sag_prev = self.sag_prev.clone()
                self.sag_prev[m_ar] = 0.0

        # Frozen line 509:
        #   use_sag_A = (path is None) or (not sagittal_in_b_only and not in_B_phase)
        # With adj6 sagittal_in_b_only=1 this is False outside the B branch.
        if not path_exists:
            use_sag_a = torch.ones(n, dtype=torch.bool, device=device)
        elif args.sagittal_in_b_only:
            use_sag_a = torch.zeros(n, dtype=torch.bool, device=device)
        else:
            use_sag_a = ~in_b

        # ---- B anchor transition (frozen lines 510-517) ----
        m_btrans = in_b & phase_is_b_transfer & (prev_phase_before != PHASE_ID["B_transfer"])
        if m_btrans.any():
            self.anchor_valid = self.anchor_valid.clone()
            for name in ("anchor_x", "anchor_y", "anchor_roll", "anchor_pitch"):
                setattr(self, name, getattr(self, name).clone())
            self.anchor_refb0_rpy = self.anchor_refb0_rpy.clone()
            self.anchor_refb0_com = self.anchor_refb0_com.clone()
            self.anchor_valid[m_btrans] = True
            self.anchor_y[m_btrans] = com64[m_btrans, 1]
            self.anchor_x[m_btrans] = com64[m_btrans, 0]
            self.anchor_roll[m_btrans] = rpy[m_btrans, 0]
            self.anchor_pitch[m_btrans] = rpy[m_btrans, 1]
            self.anchor_refb0_rpy[m_btrans] = self._ref_b0_rpy.unsqueeze(0)
            self.anchor_refb0_com[m_btrans] = self._ref_b0_com.unsqueeze(0)
            if args.reset_int_b:
                self.int_err = self.int_err.clone()
                self.int_err[m_btrans] = 0.0
            self.sag_prev = self.sag_prev.clone()
            self.lat_prev = self.lat_prev.clone()
            self.sag_prev[m_btrans] = 0.0
            self.lat_prev[m_btrans] = 0.0
        anchor_valid_before_collect = self.anchor_valid.clone()

        # ---- feedback branches (frozen lines 518-583) ----
        sag_app = torch.zeros(n, dtype=torch.float64, device=device)
        lat_app = torch.zeros(n, dtype=torch.float64, device=device)
        self.sag_prev = self.sag_prev.clone()
        self.lat_prev = self.lat_prev.clone()

        b_mask = in_b & self.anchor_valid
        if b_mask.any():
            refB_rpy = self._ref_b_rpy_table[idx]
            refB_com = self._ref_b_com_table[idx]
            a_roll = self.anchor_roll[b_mask]
            a_pitch = self.anchor_pitch[b_mask]
            a_x = self.anchor_x[b_mask]
            a_y = self.anchor_y[b_mask]
            r0 = self.anchor_refb0_rpy[b_mask]
            c0 = self.anchor_refb0_com[b_mask]
            sB_b = sB[b_mask]
            ref_pitch = a_pitch + (refB_rpy[b_mask, 1] - r0[:, 1])
            ref_x = a_x + (refB_com[b_mask, 0] - c0[:, 0])
            ref_y = a_y + float(args.delta_y_b) * sB_b + (refB_com[b_mask, 1] - c0[:, 1])
            # Frozen uses anchor["roll"] + args.delta_roll_b_deg * sB (default 0.0).
            ref_roll = a_roll + float(args.delta_roll_b_deg) * sB_b
            # Frozen uses math.radians(rpy_now[1] - ref_pitch).
            e_pitch = (rpy[b_mask, 1] - ref_pitch) * (math.pi / 180.0)
            e_x = com64[b_mask, 0] - ref_x
            sag_raw = (
                float(args.kp_pitch) * e_pitch
                + float(args.kd_pitch) * ang[b_mask, 1]
                + float(args.kp_x) * e_x
                + float(args.kd_x) * com_vel[b_mask, 0]
            )
            sag_c = torch.clamp(sag_raw, -float(args.max_sag), float(args.max_sag))
            d_sag = torch.clamp(
                sag_c - self.sag_prev[b_mask], -float(args.max_sag_step), float(args.max_sag_step)
            )
            sag_b = self.sag_prev[b_mask] + d_sag
            self.sag_prev[b_mask] = sag_b
            sag_app[b_mask] = sag_b
            e_y_lat = ref_y - com64[b_mask, 1]
            e_roll_lat = (rpy[b_mask, 0] - ref_roll) * (math.pi / 180.0)
            lat_raw = (
                float(args.kp_lat_y) * e_y_lat
                + float(args.kp_lat_roll) * e_roll_lat
                + float(args.kd_lat_vy) * (-com_vel[b_mask, 1])
            )
            lat_c = torch.clamp(lat_raw, -float(args.max_lat_roll), float(args.max_lat_roll))
            d_lat = torch.clamp(
                lat_c - self.lat_prev[b_mask], -float(args.max_lat_step), float(args.max_lat_step)
            )
            lat_b = self.lat_prev[b_mask] + d_lat
            self.lat_prev[b_mask] = lat_b
            lat_app[b_mask] = lat_b

        # A_return/center branch
        if args.sag_a_return or args.center_sagittal:
            phase_is_center = phase_id == PHASE_ID["center"]
            ar_condition = torch.zeros(n, dtype=torch.bool, device=device)
            if args.sag_a_return:
                ar_condition |= phase_is_areturn
            if args.center_sagittal:
                ar_condition |= phase_is_center
            ar_mask = (~b_mask) & ar_condition & self.ar_valid
        else:
            ar_mask = torch.zeros(n, dtype=torch.bool, device=device)
        if ar_mask.any():
            phase_is_areturn_mask = phase_is_areturn[ar_mask]
            rA_rpy = self._ref_a_rpy_table[idx]
            rA_com = self._ref_a_com_table[idx]
            blend = torch.where(phase_is_areturn_mask, sA[ar_mask], torch.zeros_like(sA[ar_mask]))
            if args.center_sagittal:
                tx = rA_com[ar_mask, 0] + (self.ar_x[ar_mask] - self.ar_ref_x1[ar_mask]) * blend
                tp = rA_rpy[ar_mask, 1] + (self.ar_pitch[ar_mask] - self.ar_ref_pitch1[ar_mask]) * blend
            else:
                tx = self.ar_x[ar_mask] + (rA_com[ar_mask, 0] - self.ar_ref_x1[ar_mask])
                tp = self.ar_pitch[ar_mask] + (rA_rpy[ar_mask, 1] - self.ar_ref_pitch1[ar_mask])
            e_pitch = (rpy[ar_mask, 1] - tp) * (math.pi / 180.0)
            # Frozen line 556: `e_x = float(com_now[0] - tx)` where com_now[0]
            # is numpy.float32 and tx is Python float -> NEP50 float32 result.
            e_x = (com32[ar_mask, 0] - tx.to(torch.float32)).to(torch.float64)
            if args.sag_a_gain_center < 0:
                gain = torch.full_like(sA[ar_mask], float(args.sag_a_gain))
            else:
                gain = torch.where(
                    phase_is_areturn_mask,
                    torch.full_like(sA[ar_mask], float(args.sag_a_gain)),
                    torch.full_like(sA[ar_mask], float(args.sag_a_gain_center)),
                )
            sag_raw = gain * (
                float(args.kp_pitch) * e_pitch
                + float(args.kd_pitch) * ang[ar_mask, 1]
                + float(args.kp_x) * e_x
                + float(args.kd_x) * com_vel[ar_mask, 0]
            )
            sag_c = torch.clamp(sag_raw, -float(args.max_sag), float(args.max_sag))
            d_sag = torch.clamp(
                sag_c - self.sag_prev[ar_mask], -float(args.max_sag_step), float(args.max_sag_step)
            )
            sag_a = self.sag_prev[ar_mask] + d_sag
            self.sag_prev[ar_mask] = sag_a
            sag_app[ar_mask] = sag_a
            self.lat_prev[ar_mask] = 0.0
            lat_app[ar_mask] = 0.0

        use_a_mask = (~b_mask) & (~ar_mask) & use_sag_a
        if use_a_mask.any():
            rA_rpy = self._ref_a_rpy_table[idx]
            rA_com = self._ref_a_com_table[idx]
            e_pitch = (rpy[use_a_mask, 1] - rA_rpy[use_a_mask, 1]) * (math.pi / 180.0)
            e_x = com64[use_a_mask, 0] - rA_com[use_a_mask, 0]
            sag_raw = (
                float(args.kp_pitch) * e_pitch
                + float(args.kd_pitch) * ang[use_a_mask, 1]
                + float(args.kp_x) * e_x
                + float(args.kd_x) * com_vel[use_a_mask, 0]
            )
            sag_c = torch.clamp(sag_raw, -float(args.max_sag), float(args.max_sag))
            d_sag = torch.clamp(
                sag_c - self.sag_prev[use_a_mask], -float(args.max_sag_step), float(args.max_sag_step)
            )
            sag_ua = self.sag_prev[use_a_mask] + d_sag
            self.sag_prev[use_a_mask] = sag_ua
            sag_app[use_a_mask] = sag_ua
            self.lat_prev[use_a_mask] = 0.0
            lat_app[use_a_mask] = 0.0

        else_mask = ~(b_mask | ar_mask | use_a_mask)
        if else_mask.any():
            sag_app[else_mask] = 0.0
            lat_app[else_mask] = 0.0
            self.sag_prev[else_mask] = 0.0
            self.lat_prev[else_mask] = 0.0

        # target feedback injections inside the branches (frozen lines 539-541, 562-564, 574-576)
        add_ankle = (sag_app * float(args.ankle_share)).to(torch.float32)
        add_hip = (sag_app * float(args.hip_pitch_share)).to(torch.float32)
        target[:, self.idx_la] = target[:, self.idx_la] + add_ankle
        target[:, self.idx_ra] = target[:, self.idx_ra] - add_ankle
        target[:, self.idx_lh] = target[:, self.idx_lh] + add_hip
        target[:, self.idx_rh] = target[:, self.idx_rh] - add_hip
        # original adds lat only in B branch; lat_app is zero elsewhere
        target[:, self.idx_lhr] = target[:, self.idx_lhr] + lat_app.to(torch.float32)

        if args.reset_int_center:
            m_ic = (phase_id == PHASE_ID["center"]) & (prev_phase_before != PHASE_ID["center"])
            if m_ic.any():
                self.int_err = self.int_err.clone()
                self.int_err[m_ic] = 0.0
        self.prev_phase_id = phase_id.clone()
        q_des_base = target.clone()

        # ---- outer joint-space P/I + BAM load feed-forward (frozen lines 585-642) ----
        qact = _as_float64_tensor(measure["joint_pos"], device)[:, self.entity_idx_t]
        qvel = _as_float64_tensor(measure["joint_vel"], device)[:, self.entity_idx_t]
        int_pre = self.int_err.clone()
        if args.int_leak > 0:
            self.int_err = (
                self.int_err.to(torch.float64) * (1.0 - float(args.int_leak) * 0.02)
            ).to(torch.float32)
        e = target.to(torch.float64) - qact
        v = qvel
        comp_unsat = (
            float(args.kp_joint) * e
            - float(args.kd_joint) * v
            + self._ki_vec.unsqueeze(0) * self.int_err.to(torch.float64)
        )
        if args.comp_antiwindup:
            # Not used in frozen adj6 (comp_antiwindup=0), but preserve branch for auditability.
            sat_hi = (comp_unsat > float(args.max_comp)) & (e > 0)
            sat_lo = (comp_unsat < -float(args.max_comp)) & (e < 0)
            step_int = self.int_err + (e * 0.02).to(torch.float32)
            step_int = torch.clamp(step_int, -float(args.int_clamp), float(args.int_clamp))
            update = ~(sat_hi | sat_lo)
            self.int_err = torch.where(update, step_int, self.int_err)
        else:
            # Match original exactly: `int_err[ai] + e * dt` is a float32 tensor +
            # Python scalar add (PyTorch casts the scalar to float32 first), then
            # clamp, then `.item()`/float() store back to float32.
            int_step = (e * 0.02).to(torch.float32)
            int_new = self.int_err + int_step
            self.int_err = torch.clamp(int_new, -float(args.int_clamp), float(args.int_clamp))
        comp = (
            float(args.kp_joint) * e
            - float(args.kd_joint) * v
            + self._ki_vec.unsqueeze(0) * self.int_err.to(torch.float64)
        ).to(torch.float32)
        comp_preclip = comp.clone()
        comp = torch.clamp(comp, -float(args.max_comp), float(args.max_comp))

        obs_off = torch.zeros_like(target)
        if args.load_observer_gain > 0:
            raise ValueError("Gate 1 only ports frozen adj6 (load_observer_gain=0)")
        target = target + comp
        target = target + obs_off
        if args.ff_lhr != 0.0:
            raise ValueError("Gate 1 only ports frozen adj6 (ff_lhr=0)")
        # ff_vec unused in adj6; ff_a unused; ff_b scaled by sB.
        target = target + self.ff_b_vec.unsqueeze(0) * sB.to(torch.float32).unsqueeze(1)

        # ---- Gate 2 residual interface: inject strictly between q_base_pre and frozen safety clip/rate limiter ----
        q_base_pre = target.clone()
        if residual_raw_action is None:
            residual_raw = torch.zeros_like(target)
        else:
            residual_raw = torch.as_tensor(residual_raw_action, dtype=torch.float32, device=device)
            if residual_raw.shape != (n, len(self.action_names)):
                raise ValueError(
                    f"residual_raw_action shape {tuple(residual_raw.shape)} != {(n, len(self.action_names))}"
                )
        residual_clipped = torch.clamp(residual_raw, -1.0, 1.0)
        residual_delta_q = 0.01 * residual_clipped
        q_after_residual = q_base_pre + residual_delta_q
        residual_finite = torch.isfinite(residual_raw).all(dim=1)
        target = q_after_residual

        # Frozen safety layers (unchanged from Gate 1 / original adj6)
        target = torch.minimum(torch.maximum(target, self.soft_lo_bound.unsqueeze(0)), self.soft_hi_bound.unsqueeze(0))
        target = torch.minimum(torch.maximum(target, self.phys_lo.unsqueeze(0)), self.phys_hi.unsqueeze(0))
        target_clipped = target.clone()
        q_after_safety_clip = target_clipped
        applied_prev_before = self.applied_prev.clone()
        delta = torch.clamp(target - applied_prev_before, -float(args.max_target_step), float(args.max_target_step))
        applied = applied_prev_before + delta
        self.applied_prev = applied.clone()
        rate_limited = (target - applied_prev_before).abs() > float(args.max_target_step)

        # ---- encoder bias / raw action inverse mapping (frozen sf._action_for_target) ----
        scale = self.scale
        if isinstance(scale, (int, float)):
            scale_t = torch.full_like(applied, float(scale))
        else:
            scale_t = scale.float() if isinstance(scale, torch.Tensor) else torch.as_tensor(scale, dtype=torch.float32, device=device)
        offset = self.offset
        if isinstance(offset, (int, float)):
            offset_t = torch.full_like(applied, float(offset))
        else:
            offset_t = offset if isinstance(offset, torch.Tensor) else torch.as_tensor(offset, dtype=torch.float32, device=device)
            offset_t = offset_t.float().to(device)
            if offset_t.shape[0] == 1 and n > 1:
                offset_t = offset_t.expand(n, -1)
        bias = self.robot.data.encoder_bias[:, self.target_ids].float().to(device)
        raw = (applied - offset_t + bias) / scale_t
        bias_mapping = (raw * scale_t + offset_t) - bias

        # ---- diagnostics snapshot (before advancing schedule index) ----
        out = {
            # Gate 2 residual interface audit fields (1-8)
            "residual_raw_action": residual_raw,
            "residual_clipped_action": residual_clipped,
            "residual_delta_q": residual_delta_q,
            "q_base_pre": q_base_pre,
            "q_after_residual": q_after_residual,
            "q_after_safety_clip": q_after_safety_clip,
            "q_des_final": applied,
            "rate_limiter_triggered": rate_limited,
            "residual_finite": residual_finite,
            # Gate 1 compatible aliases / diagnostics
            "raw_action": raw,
            "applied": applied,
            "target_final": target_clipped,
            "q_des_base": q_des_base,
            "applied_prev_before": applied_prev_before,
            "rate_limited": rate_limited,
            "comp_preclip": comp_preclip,
            "comp_clipped": comp,
            "obs_off": obs_off,
            "load_est": self.load_est.clone(),
            "int_pre": int_pre,
            "int_err": self.int_err.clone(),
            "sag_app": sag_app,
            "lat_app": lat_app,
            "sag_prev": self.sag_prev.clone(),
            "lat_prev": self.lat_prev.clone(),
            "phase_id": phase_id,
            "phase_name": [PHASE_NAMES[int(i)] if int(i) >= 0 else self.ref.schedule_phases[int(ii)] for i, ii in zip(phase_id.detach().cpu(), idx.detach().cpu())],
            "sA": sA,
            "sB": sB,
            "prev_phase_id": prev_phase_before,
            "step_idx_before": self.step_idx.clone(),
            "anchor_valid": anchor_valid_before_collect,
            "anchor_x": self.anchor_x.clone(),
            "anchor_y": self.anchor_y.clone(),
            "anchor_roll": self.anchor_roll.clone(),
            "anchor_pitch": self.anchor_pitch.clone(),
            "anchor_refb0_rpy": self.anchor_refb0_rpy.clone(),
            "anchor_refb0_com": self.anchor_refb0_com.clone(),
            "ar_valid": self.ar_valid.clone(),
            "ar_x": self.ar_x.clone(),
            "ar_pitch": self.ar_pitch.clone(),
            "ar_ref_x1": self.ar_ref_x1.clone(),
            "ar_ref_pitch1": self.ar_ref_pitch1.clone(),
            "encoder_bias": bias.clone(),
            "offset": offset_t.clone(),
            "scale": scale_t.clone(),
            "bias_mapping": bias_mapping,
        }
        self.step_idx = self.step_idx + 1
        return out


__all__ = [
    "EXPECTED_SHA256",
    "FROZEN_ADJ6_ARGS",
    "Adj6StaticReference",
    "ResidualAdj6BatchController",
    "make_frozen_adj6_args",
    "verify_frozen_files",
    "load_frozen_module",
    "build_adj6_reference",
    "validate_frozen_adj6_args",
]
