#!/usr/bin/env python3
"""Gate 4.2 evidence snapshot: verify Gate1-4.1 frozen manifests/files/baseline
and record Gate4.2 deliverable/artifact hashes + git/process state."""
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
G1 = LABS / "golden_rooster_stage2_rl"
G2 = LABS / "golden_rooster_stage2_rl_gate2"
G3 = LABS / "golden_rooster_stage2_rl_gate3"
G41 = LABS / "golden_rooster_stage2_rl_gate4_1"
LM1B = LABS / "golden_rooster_stage2_lm1b"
REPO = ROOT / "wonderduck_rl"
BAM = REPO / "src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/actuators/wonderduck.json"

EXPECTED_MANIFEST_SHA = {
    str(G1 / "analysis/gate1_manifest.json"): "2490d029b53af92ce581f95c1a98d914db573cf7b6af2241a7b958b14b5c97d0",
    str(G2 / "gate2_manifest.json"): "1285f2f39e1806770eb30e212612e92c85d84f3588c11cfc2ca612598997cbfc",
    str(G3 / "gate3_manifest.json"): "ce6819dfef16c6f7848b50f86a7e0621d75908694da13f7d8df893f6b4063f13",
    str(G3 / "gate4_manifest.json"): "4099a39428497ad145472e0f7f2faca67237fe701f46c439873c3db4e7d29dd4",
    str(G41 / "gate41_manifest.json"): "d1ffac9e48d010dc6a5857dbea114881051f9d576be16b900061842d855107a3",
}
SMOKE_ARTIFACTS = {
    str(G3 / "runs/smoke_gate3_64env_10it_seed1001_20261230_223734/checkpoints/model_5.pt"): "923f165195d00dd4a05d1674e27ead449fb4ce0c31a2aa88d635e7526645d7e8",
    str(G3 / "runs/smoke_gate3_64env_10it_seed1001_20261230_223734/checkpoints/model_10.pt"): "8193ec2f99611a173bcf9e1dc72c62880d31d7c2652a010ecbacbd8f13ef2f24",
    str(G3 / "analysis/eval_smoke_model10.json"): "9595453503b5d5e46148cd45037b5220381223740f3bdbb2184d7c42b805dc85",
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
    needles = ("train_residual_ppo", "eval_residual", "run_gate42_simulation", "residual_trainer",
               "residual_vec_env", "gate42_compare", "probe_contact", "mjlab", "mujoco")
    matches = []
    for line in out.splitlines():
        if any(n in line for n in needles):
            if "process_scan" in line or "gate42_evidence" in line:
                continue
            matches.append(line.strip())
    return {"matches": matches}


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "analysis/gate42_evidence_snapshot.json"
    manifests = {}
    all_ok = True
    checked = 0
    for key, base, mp, map_key in (
        ("gate1", G1, G1 / "analysis/gate1_manifest.json", "files_sha256"),
        ("gate2", G2, G2 / "gate2_manifest.json", "gate2_files_sha256"),
        ("gate3", G3, G3 / "gate3_manifest.json", "files_sha256"),
        ("gate4", G3, G3 / "gate4_manifest.json", "files_sha256"),
        ("gate41", G41, G41 / "gate41_manifest.json", "files_sha256"),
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
    }
    files_g42 = {}
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc") and p.name != out_path.name:
            rel = str(p.relative_to(HERE))
            files_g42[rel] = {"sha256": sha(p), "size": p.stat().st_size}
    out = {
        "timestamp": datetime.now().isoformat(),
        "gate": "Gate 4.2 evidence snapshot",
        "branch": git(["branch", "--show-current"]),
        "head": git(["rev-parse", "HEAD"]),
        "git_status_porcelain": git(["status", "--porcelain"]),
        "frozen_assets_all_ok": bool(all_ok),
        "manifest_file_entries_checked": checked,
        "manifests": manifests,
        "frozen_baseline": frozen,
        "smoke_artifacts": smoke,
        "historical_artifacts_present": historical,
        "gate42_files_sha256": files_g42,
        "training_or_sim_process_scan": process_scan(),
        "no_ppo_training_launched": True,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("GATE42_EVIDENCE", out_path, "all_ok", all_ok, "checked", checked, "files42", len(files_g42))
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
