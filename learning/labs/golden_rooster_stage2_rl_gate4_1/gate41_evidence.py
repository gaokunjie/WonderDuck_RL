#!/usr/bin/env python3
"""Gate 4.1 read-only evidence protection snapshot (before/after).

Verifies Gate1/2/3/4 manifests+files+frozen baseline/BAM and records all Gate4.1
file hashes plus git/process state. Writes JSON only; does not modify frozen assets.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
ROOT = LABS.parents[1]
GATE1 = LABS / "golden_rooster_stage2_rl"
GATE2 = LABS / "golden_rooster_stage2_rl_gate2"
GATE3 = LABS / "golden_rooster_stage2_rl_gate3"
LM1B = LABS / "golden_rooster_stage2_lm1b"
REPO = ROOT / "wonderduck_rl"
BAM = REPO / "src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/actuators/wonderduck.json"

EXPECTED_MANIFEST_SHA = {
    str(GATE1 / "analysis/gate1_manifest.json"): "2490d029b53af92ce581f95c1a98d914db573cf7b6af2241a7b958b14b5c97d0",
    str(GATE2 / "gate2_manifest.json"): "1285f2f39e1806770eb30e212612e92c85d84f3588c11cfc2ca612598997cbfc",
    str(GATE3 / "gate3_manifest.json"): "ce6819dfef16c6f7848b50f86a7e0621d75908694da13f7d8df893f6b4063f13",
    str(GATE3 / "gate4_manifest.json"): "4099a39428497ad145472e0f7f2faca67237fe701f46c439873c3db4e7d29dd4",
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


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
    needles = ("train_residual_ppo", "eval_residual", "residual_trainer", "residual_vec_env", "mjlab", "mujoco", "gate41_offline")
    matches = []
    for line in out.splitlines():
        if any(n in line for n in needles):
            if "process_scan" in line or "gate41_evidence" in line:
                continue
            matches.append(line.strip())
    return {"matches": matches}


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "analysis/gate41_evidence_snapshot.json"
    manifests = {}
    all_ok = True
    checked = 0
    for key, base, mp, map_key in (
        ("gate1", GATE1, GATE1 / "analysis/gate1_manifest.json", "files_sha256"),
        ("gate2", GATE2, GATE2 / "gate2_manifest.json", "gate2_files_sha256"),
        ("gate3", GATE3, GATE3 / "gate3_manifest.json", "files_sha256"),
        ("gate4", GATE3, GATE3 / "gate4_manifest.json", "files_sha256"),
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
            "manifest": str(mp),
            "manifest_sha256": h,
            "expected_manifest_sha256": exp,
            "manifest_matches_expected": h == exp,
            "files_checked": len(m[map_key]),
            "files_changed": bad,
        }
        all_ok &= h == exp
    m2 = json.loads((GATE2 / "gate2_manifest.json").read_text())
    frozen = {}
    for rel, want in m2["frozen_baseline_sha256"].items():
        p = BAM if rel == "wonderduck.json" else LM1B / "baseline_freeze" / rel
        actual = sha(p)
        ok = actual == want
        frozen[rel] = {"path": str(p), "expected": want, "actual": actual, "ok": ok}
        all_ok &= ok
    files41 = {}
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc") and p.name != out_path.name:
            files41[str(p.relative_to(HERE))] = {"sha256": sha(p), "size": p.stat().st_size}
    out = {
        "timestamp": datetime.now().isoformat(),
        "gate": "Gate 4.1 evidence snapshot",
        "branch": git(["branch", "--show-current"]),
        "head": git(["rev-parse", "HEAD"]),
        "git_status_porcelain": git(["status", "--porcelain"]),
        "frozen_assets_all_ok": bool(all_ok),
        "manifest_file_entries_checked": checked,
        "manifests": manifests,
        "frozen_baseline": frozen,
        "gate41_files_sha256": files41,
        "training_or_sim_process_scan": process_scan(),
        "no_training_or_simulation_started_by_gate41": True,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("GATE41_EVIDENCE", out_path, "all_ok", all_ok, "checked", checked, "files41", len(files41))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
