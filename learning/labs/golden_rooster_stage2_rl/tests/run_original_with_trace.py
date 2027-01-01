#!/usr/bin/env python3
"""Run the unmodified frozen adj6 controller and trace its per-step internals.

The frozen file is loaded read-only and executed via its original ``run(args)``.
A ``sys.settrace`` line hook copies local variables at frozen line 685 (inside the
control loop after target/rate-limit/raw action and post-step measurement).  No
line of the frozen controller is modified.  The captured trace is saved for
step-wise equality comparison against ``Adj6BatchController``.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import controller_batch as cb  # noqa: E402

FROZEN_PATH = cb.FROZEN_CONTROLLER.resolve()
TRACE_LINE = 685  # `row = dict(...)` in frozen controller loop (immutable file)

MEASURE_KEYS = (
    "com",
    "rpy_deg",
    "com_vel_fd",
    "root_pos",
    "root_quat",
    "joint_pos",
    "joint_vel",
    "soft_min_margin",
    "soft_margin_per_joint",
    "soft_margin_argmin",
    "joint_min_margin",
    "actuator_max_ratio",
    "actuator_sat99",
    "left_count",
    "right_count",
    "left_fn",
    "right_fn",
    "left_fz",
    "right_fz",
    "ref_left_fz",
    "ref_right_fz",
    "other_count",
    "self_collision_found",
    "right_min_z",
    "right_upper_min_z",
    "left_min_z",
    "left_upper_min_z",
    "left_site_pos",
    "right_site_pos",
    "ang_vel_b",
    "tilt_quat_deg",
    "tilt_grav_deg",
    "joint_pos_target_action",
)


def _np_copy(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().copy()
    if isinstance(x, np.ndarray):
        return x.copy()
    return np.asarray(x).copy()


def _first(x):
    """Copy a batched tensor/array's env-0 slice."""
    a = _np_copy(x)
    if a is None:
        return None
    if isinstance(a, np.ndarray) and a.ndim >= 1 and a.shape[0] == 1:
        return a[0].copy()
    return a


def _serialize_anchor(a):
    if a is None:
        return None
    out = {}
    for k, v in a.items():
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            try:
                out[k] = float(v)
            except Exception:
                out[k] = _np_copy(v)
    return out


def capture_frame(locals_dict):
    out = {}
    for key in (
        "step",
        "phase",
        "sA",
        "sB",
        "sag_app",
        "lat_app",
        "sag_prev",
        "lat_prev",
        "raw",
        "target",
        "applied",
        "q_des_base",
        "applied_prev",
        "delta",
        "comp_preclip",
        "comp",
        "obs_off",
        "load_est",
        "int_pre",
        "int_err",
        "prev_phase",
        "phase",
        "e_pitch",
        "e_x",
        "ref_rpy_t",
        "ref_com_t",
        "tx",
        "tp",
    ):
        if key in locals_dict:
            val = locals_dict[key]
            if key in ("raw", "target", "applied", "q_des_base", "applied_prev", "delta",
                       "comp_preclip", "comp", "obs_off", "load_est", "int_pre", "int_err"):
                out[key] = _first(val)
            elif key in ("sag_app", "lat_app", "sag_prev", "lat_prev", "sA", "sB", "e_pitch", "e_x", "tx", "tp"):
                try:
                    out[key] = float(val)
                except Exception:
                    out[key] = _np_copy(val)
            elif key == "phase":
                out[key] = str(val)
            elif key == "prev_phase":
                out[key] = None if val is None else str(val)
            else:
                out[key] = _np_copy(val) if hasattr(val, "__len__") and not isinstance(val, str) else val
    out["anchor"] = _serialize_anchor(locals_dict.get("anchor"))
    out["ar_anchor"] = _serialize_anchor(locals_dict.get("ar_anchor"))
    out["step_idx_before"] = int(locals_dict.get("step", 0)) - 1
    m = locals_dict.get("m")
    if isinstance(m, dict):
        out["m"] = {k: _first(m[k]) for k in MEASURE_KEYS if k in m}
    env = locals_dict.get("env")
    robot = locals_dict.get("robot")
    if env is not None and robot is not None:
        try:
            out["encoder_bias"] = _np_copy(robot.data.encoder_bias[0])
        except Exception:
            out["encoder_bias"] = None
        try:
            at = env.action_manager.get_term("joint_pos")
            off = at.offset
            out["action_offset"] = _np_copy(off[0] if getattr(off, "ndim", 0) == 2 else off)
            out["action_scale"] = float(at.scale) if isinstance(at.scale, (int, float)) else _np_copy(at.scale)
            out["action_target_names"] = list(at.target_names)
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--trace-path", type=Path, required=True)
    ap.add_argument("--print-every", type=int, default=10000)
    ns = ap.parse_args()

    ns.out_dir.mkdir(parents=True, exist_ok=True)
    ns.trace_path.parent.mkdir(parents=True, exist_ok=True)
    args = cb.make_frozen_adj6_args(
        seed=ns.seed,
        out_dir=str(ns.out_dir.resolve()),
        out_csv="",
        print_every=ns.print_every,
    )
    cb.verify_frozen_files()
    frozen = cb.load_frozen_module()
    if Path(frozen.__file__).resolve() != FROZEN_PATH:
        raise RuntimeError(f"Unexpected frozen module path: {frozen.__file__}")

    # Confirm trace line still is the row-building line inside the control loop.
    source_lines = FROZEN_PATH.read_text().splitlines()
    line_text = source_lines[TRACE_LINE - 1].strip()
    if not line_text.startswith("row = dict("):
        raise RuntimeError(f"Frozen line {TRACE_LINE} changed unexpectedly: {line_text!r}")

    captured = []
    orig_cwd = Path.cwd()
    frozen_filename = str(FROZEN_PATH)

    last_captured_step = [None]

    def local_trace(frame, event, arg):
        if event == "line" and frame.f_lineno == TRACE_LINE:
            # Python 3.12 may emit multiple line events for this multi-line
            # statement; capture exactly once per control-loop step.
            cur_step = frame.f_locals.get("step")
            if cur_step != last_captured_step[0]:
                captured.append(capture_frame(frame.f_locals))
                last_captured_step[0] = cur_step
        return local_trace

    def global_trace(frame, event, arg):
        # String comparison only: Path.resolve() on every call made SciPy IK
        # tracing orders of magnitude slower.
        if event == "call" and frame.f_code.co_filename == frozen_filename and frame.f_code.co_name == "run":
            return local_trace
        return None

    sys.settrace(global_trace)
    try:
        frozen.run(args)
    finally:
        sys.settrace(None)
        os.chdir(orig_cwd)

    if len(captured) != 780:
        raise RuntimeError(f"Expected 780 captured control steps, got {len(captured)}")
    payload = {
        "seed": int(ns.seed),
        "frozen_controller_sha256": cb.sha256_file(cb.FROZEN_CONTROLLER),
        "trace_line": TRACE_LINE,
        "n_steps": len(captured),
        "steps": captured,
    }
    with open(ns.trace_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"ORIGINAL_TRACE_OK seed={ns.seed} n_steps={len(captured)} trace={ns.trace_path}")


if __name__ == "__main__":
    main()
