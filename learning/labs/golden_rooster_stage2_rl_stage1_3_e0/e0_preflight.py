#!/usr/bin/env python3
"""E0 read-only preflight: config parity with Stage1 + frozen/path checks + process scan."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
STAGE1 = LABS / "golden_rooster_stage2_rl_stage1"
STAGE12 = LABS / "golden_rooster_stage2_rl_stage1_2"
for p in (str(HERE), str(STAGE12)):
    if p not in sys.path:
        sys.path.insert(0, p)
import e0_train as E0  # noqa: E402
import stage1_2_checkpoint as CKPT  # noqa: E402
import stage1_2_evidence as EVID  # noqa: E402

STAGE1_CONFIG = STAGE1 / "stage1_config.yaml"
STAGE1_RUN = STAGE1 / "runs/stage1_64env_250it_seed2001_20261231_115110"
STAGE1_MODEL0 = STAGE1_RUN / "checkpoints/model_0.pt"
STAGE1_TELEMETRY = STAGE1_RUN / "telemetry/metrics_telemetry_iteration.csv"
EXPECTED_STAGE1_MODEL0_SHA = "d6f0202295c3b4864a079ff072a37b5e62832cde333cf8ffa0b4ef7ef2b8b304"
EXPECTED_STAGE1_TELEMETRY_SHA = "4a3a4b38d37c4e0f91112b28e7d9b513b667f84535ca964eabc836e5f3a01216"
EXPECTED_STAGE1_CONFIG_VALUES = {
    "num_envs": 64,
    "training_seed": 2001,
    "seed": 2001,
    "num_steps_per_env": 24,
    "max_episode_steps": 780,
    "device": "cuda:0",
    "residual_scale_rad": 0.01,
    "action_clip": 1.0,
    "reward_version": "gate41_reward_v1",
    "telemetry_enabled": True,
    "ppo_implementation": "rsl_rl_5.0.1",
    "actor_output_init_gain": 0.01,
}
ALLOWED_TOP_DIFFS = {
    "gate", "stage", "max_iterations", "checkpoint_interval", "eval_interval",
    "diagnostic_rollout_enabled", "diagnostic_minibatch_enabled",
    "source_stage1_config", "source_stage1_run_dir", "source_stage1_telemetry_csv",
    "historical_comparison_guard_tolerance",
}


def process_scan_e0() -> list[str]:
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
    except Exception:
        return []
    needles = (
        "e0_train.py", "stage1_train.py", "eval_stage1.py", "stage1_2_",
        "gate42c_train.py", "train_residual_ppo", "run_gate42_simulation",
    )
    matches = []
    for line in out.splitlines():
        if any(n in line for n in needles):
            if "e0_preflight.py" in line or "process_scan_e0" in line:
                continue
            matches.append(line.strip())
    return matches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    e0_cfg = E0.load_e0_config(HERE / "e0_config.yaml")
    E0.validate_e0_config(e0_cfg)
    s1_cfg = E0.load_e0_config(STAGE1_CONFIG)
    diffs: dict[str, Any] = {}
    for k in sorted(set(e0_cfg) | set(s1_cfg)):
        if k in ALLOWED_TOP_DIFFS:
            continue
        if e0_cfg.get(k) != s1_cfg.get(k):
            # sections may differ only inside nested? compare normalized repr
            diffs[k] = {"e0": e0_cfg.get(k), "stage1": s1_cfg.get(k)}
    expected_ok = all(e0_cfg.get(k) == v for k, v in EXPECTED_STAGE1_CONFIG_VALUES.items())
    s1_cfg_values_ok = all(s1_cfg.get(k) == v for k, v in EXPECTED_STAGE1_CONFIG_VALUES.items())
    s1_model0_sha = CKPT.sha_file(STAGE1_MODEL0) if STAGE1_MODEL0.exists() else None
    s1_tel_sha = CKPT.sha_file(STAGE1_TELEMETRY) if STAGE1_TELEMETRY.exists() else None
    frozen = EVID.verify_frozen()
    proc = process_scan_e0()
    ok = bool(
        not diffs and expected_ok and s1_cfg_values_ok
        and s1_model0_sha == EXPECTED_STAGE1_MODEL0_SHA
        and s1_tel_sha == EXPECTED_STAGE1_TELEMETRY_SHA
        and frozen.get("frozen_assets_all_ok", False)
        and not proc
    )
    out = {
        "timestamp": datetime.now().isoformat(),
        "preflight_ok": ok,
        "config_parity": {
            "allowed_top_level_differences": sorted(ALLOWED_TOP_DIFFS),
            "unexpected_differences": diffs,
            "e0_matches_stage1_expected_values": expected_ok,
            "stage1_matches_expected_values": s1_cfg_values_ok,
            "e0_config_sha256": CKPT.sha_file(HERE / "e0_config.yaml"),
            "stage1_config_sha256": CKPT.sha_file(STAGE1_CONFIG),
        },
        "historical_references": {
            "stage1_model0": str(STAGE1_MODEL0),
            "stage1_model0_sha256": s1_model0_sha,
            "stage1_model0_expected_sha256": EXPECTED_STAGE1_MODEL0_SHA,
            "stage1_telemetry": str(STAGE1_TELEMETRY),
            "stage1_telemetry_sha256": s1_tel_sha,
            "stage1_telemetry_expected_sha256": EXPECTED_STAGE1_TELEMETRY_SHA,
        },
        "frozen_verification": frozen,
        "process_scan_matches": proc,
        "note": "Read-only preflight; does not construct env/model or start training.",
    }
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("E0_PREFLIGHT_OK", ok, "unexpected_diffs", list(diffs.keys()), "frozen", frozen.get("frozen_assets_all_ok"), "proc_matches", len(proc))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
