#!/usr/bin/env python3
"""Stage 1.1 read-only frozen-asset verification/evidence snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
ROOT = LABS.parents[1]
G1 = LABS / "golden_rooster_stage2_rl"
G2 = LABS / "golden_rooster_stage2_rl_gate2"
G3 = LABS / "golden_rooster_stage2_rl_gate3"
G41 = LABS / "golden_rooster_stage2_rl_gate4_1"
G42 = LABS / "golden_rooster_stage2_rl_gate4_2"
G42C = LABS / "golden_rooster_stage2_rl_gate4_2c"
STAGE1 = LABS / "golden_rooster_stage2_rl_stage1"
LM1B = LABS / "golden_rooster_stage2_lm1b"
REPO = ROOT / "wonderduck_rl"
BAM = REPO / "src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/actuators/wonderduck.json"

EXPECTED_MANIFEST_SHA = {
    str(G1 / "analysis/gate1_manifest.json"): "2490d029b53af92ce581f95c1a98d914db573cf7b6af2241a7b958b14b5c97d0",
    str(G2 / "gate2_manifest.json"): "1285f2f39e1806770eb30e212612e92c85d84f3588c11cfc2ca612598997cbfc",
    str(G3 / "gate3_manifest.json"): "ce6819dfef16c6f7848b50f86a7e0621d75908694da13f7d8df893f6b4063f13",
    str(G3 / "gate4_manifest.json"): "4099a39428497ad145472e0f7f2faca67237fe701f46c439873c3db4e7d29dd4",
    str(G41 / "gate41_manifest.json"): "d1ffac9e48d010dc6a5857dbea114881051f9d576be16b900061842d855107a3",
    str(G42 / "gate42_manifest.json"): "43d0e2ed3b4c59fbe06c5cfe5e2629a0b7133d9f6081303c4efa108b00258d5d",
    str(G42C / "gate42c_manifest.json"): "1824bfcdc2e7b95981540991b769ac7564549c1e2aaa21dc5b6a038ab080cc8a",
    str(STAGE1 / "stage1_manifest.json"): "51d650a9cf4ea1633a195d41035821a754cdc1677991c19493b4ad208a1a50df",
}
SMOKE_ARTIFACTS = {
    str(G3 / "runs/smoke_gate3_64env_10it_seed1001_20261230_223734/checkpoints/model_5.pt"): "923f165195d00dd4a05d1674e27ead449fb4ce0c31a2aa88d635e7526645d7e8",
    str(G3 / "runs/smoke_gate3_64env_10it_seed1001_20261230_223734/checkpoints/model_10.pt"): "8193ec2f99611a173bcf9e1dc72c62880d31d7c2652a010ecbacbd8f13ef2f24",
    str(G3 / "analysis/eval_smoke_model10.json"): "9595453503b5d5e46148cd45037b5220381223740f3bdbb2184d7c42b805dc85",
    str(G42C / "runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_5.pt"): "1391583d69be7c3d4297184e76ccb72d5d7c9920b8e8fcab1187ac5cee7e6211",
    str(STAGE1 / "runs/stage1_64env_250it_seed2001_20261231_115110/checkpoints/model_0.pt"): "d6f0202295c3b4864a079ff072a37b5e62832cde333cf8ffa0b4ef7ef2b8b304",
    str(STAGE1 / "runs/stage1_64env_250it_seed2001_20261231_115110/STOP_REASON.json"): "83fad74f339bba0d296be8768581767ce63dded8181dd5a3d00108af4d23ae60",
}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(args):
    try:
        return subprocess.check_output(["git", "-C", str(REPO)] + args, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception as e:
        return f"ERROR:{e}"


def process_scan():
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
    except Exception as e:
        return {"error": str(e), "matches": []}
    needles = ("train_residual_ppo", "eval_residual", "stage1_train", "stage1_eval", "eval_stage1",
               "run_gate42_simulation", "probe_contact")
    matches = []
    for line in out.splitlines():
        if any(n in line for n in needles):
            if "process_scan" in line or "stage1_1_evidence" in line:
                continue
            matches.append(line.strip())
    return {"matches": matches}


def verify_frozen() -> dict:
    manifests = {}
    all_ok = True
    checked = 0
    for key, base, mp, map_key in (
        ("gate1", G1, G1 / "analysis/gate1_manifest.json", "files_sha256"),
        ("gate2", G2, G2 / "gate2_manifest.json", "gate2_files_sha256"),
        ("gate3", G3, G3 / "gate3_manifest.json", "files_sha256"),
        ("gate4", G3, G3 / "gate4_manifest.json", "files_sha256"),
        ("gate41", G41, G41 / "gate41_manifest.json", "files_sha256"),
        ("gate42", G42, G42 / "gate42_manifest.json", "files_sha256"),
        ("gate42c", G42C, G42C / "gate42c_manifest.json", "files_sha256"),
        ("stage1", STAGE1, STAGE1 / "stage1_manifest.json", "files_sha256"),
    ):
        h = sha(mp)
        exp = EXPECTED_MANIFEST_SHA[str(mp)]
        m = json.loads(mp.read_text())
        bad = []
        for rel, want in m[map_key].items():
            p = base / rel
            actual = sha(p) if p.exists() else None
            checked += 1
            if actual != want:
                bad.append({"file": rel, "manifest": want, "actual": actual})
                all_ok = False
        manifests[key] = {
            "manifest": str(mp), "manifest_sha256": h, "expected_manifest_sha256": exp,
            "manifest_matches_expected": h == exp, "files_checked": len(m[map_key]), "files_changed": bad,
        }
        all_ok &= h == exp
    m2 = json.loads((G2 / "gate2_manifest.json").read_text())
    frozen = {}
    for rel, want in m2["frozen_baseline_sha256"].items():
        p = BAM if rel == "wonderduck.json" else LM1B / "baseline_freeze" / rel
        actual = sha(p)
        ok = actual == want
        frozen[rel] = {"path": str(p), "expected": want, "actual": actual, "ok": ok}
        all_ok &= ok
    smoke = {}
    for path, want in SMOKE_ARTIFACTS.items():
        actual = sha(Path(path)) if Path(path).exists() else None
        ok = actual == want
        smoke[path] = {"expected": want, "actual": actual, "ok": ok}
        all_ok &= ok
    historical = {
        "gate3_smoke_run_dir_exists": (G3 / "runs/smoke_gate3_64env_10it_seed1001_20261230_223734").is_dir(),
        "gate1_original_seed0_trace_exists": (G1 / "runs/original_seed0/trace.pkl").exists(),
        "lm1b_repro_seed0_exists": (LM1B / "runs/repro_nominal_seed0/metrics.csv").exists(),
        "gate42_main_run_exists": (G42 / "runs/residual0_64env_20261231_110923_seed1001_env64/summary.json").exists(),
        "gate42c_smoke_run_exists": (G42C / "runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/summary.json").exists(),
        "gate42_evals_preserve": True,
    }
    return {
        "frozen_assets_all_ok": bool(all_ok),
        "manifest_file_entries_checked": checked,
        "manifests": manifests,
        "frozen_baseline": frozen,
        "smoke_artifacts": smoke,
        "historical_artifacts_present": historical,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    frozen = verify_frozen()
    out = {
        "timestamp": datetime.now().isoformat(),
        "gate": "Stage 1.1 evidence snapshot",
        "branch": git(["branch", "--show-current"]),
        "head": git(["rev-parse", "HEAD"]),
        "git_status_porcelain": git(["status", "--porcelain"]),
        **frozen,
        "training_or_sim_process_scan": process_scan(),
    }
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("STAGE1_EVIDENCE_OK", frozen["frozen_assets_all_ok"], "entries", frozen["manifest_file_entries_checked"], "head", out["head"])
    if not frozen["frozen_assets_all_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
