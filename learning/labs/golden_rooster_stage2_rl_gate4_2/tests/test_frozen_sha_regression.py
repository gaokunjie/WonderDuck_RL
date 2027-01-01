#!/usr/bin/env python3
"""Gate 4.2 regression: Gate1/2/3/4/4.1 frozen manifests/files/baseline unchanged."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
LABS = HERE.parent
ROOT = LABS.parents[1]
G1 = LABS / "golden_rooster_stage2_rl"
G2 = LABS / "golden_rooster_stage2_rl_gate2"
G3 = LABS / "golden_rooster_stage2_rl_gate3"
G41 = LABS / "golden_rooster_stage2_rl_gate4_1"
LM1B = LABS / "golden_rooster_stage2_lm1b"
BAM = ROOT / "wonderduck_rl/src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/actuators/wonderduck.json"

EXPECTED_MANIFEST_SHA = {
    G1 / "analysis/gate1_manifest.json": "2490d029b53af92ce581f95c1a98d914db573cf7b6af2241a7b958b14b5c97d0",
    G2 / "gate2_manifest.json": "1285f2f39e1806770eb30e212612e92c85d84f3588c11cfc2ca612598997cbfc",
    G3 / "gate3_manifest.json": "ce6819dfef16c6f7848b50f86a7e0621d75908694da13f7d8df893f6b4063f13",
    G3 / "gate4_manifest.json": "4099a39428497ad145472e0f7f2faca67237fe701f46c439873c3db4e7d29dd4",
    G41 / "gate41_manifest.json": "d1ffac9e48d010dc6a5857dbea114881051f9d576be16b900061842d855107a3",
}
SMOKE_ARTIFACTS = {
    G3 / "runs/smoke_gate3_64env_10it_seed1001_20261230_223734/checkpoints/model_5.pt": "923f165195d00dd4a05d1674e27ead449fb4ce0c31a2aa88d635e7526645d7e8",
    G3 / "runs/smoke_gate3_64env_10it_seed1001_20261230_223734/checkpoints/model_10.pt": "8193ec2f99611a173bcf9e1dc72c62880d31d7c2652a010ecbacbd8f13ef2f24",
    G3 / "analysis/eval_smoke_model10.json": "9595453503b5d5e46148cd45037b5220381223740f3bdbb2184d7c42b805dc85",
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_manifests_sha_unchanged():
    for p, exp in EXPECTED_MANIFEST_SHA.items():
        assert p.exists() and _sha(p) == exp, f"frozen manifest changed: {p}"


def test_manifest_file_entries_unchanged():
    checked = 0
    for base, mp, key in (
        (G1, G1 / "analysis/gate1_manifest.json", "files_sha256"),
        (G2, G2 / "gate2_manifest.json", "gate2_files_sha256"),
        (G3, G3 / "gate3_manifest.json", "files_sha256"),
        (G3, G3 / "gate4_manifest.json", "files_sha256"),
        (G41, G41 / "gate41_manifest.json", "files_sha256"),
    ):
        m = json.loads(mp.read_text())
        for rel, h in m[key].items():
            p = base / rel
            assert p.exists(), p
            assert _sha(p) == h, f"frozen file changed: {p}"
            checked += 1
    assert checked >= 120  # 12+35+42+11+25 = 125


def test_frozen_baseline_bam_and_smoke_artifacts_unchanged():
    m2 = json.loads((G2 / "gate2_manifest.json").read_text())
    for rel, h in m2["frozen_baseline_sha256"].items():
        p = BAM if rel == "wonderduck.json" else LM1B / "baseline_freeze" / rel
        assert p.exists() and _sha(p) == h, p
    for p, h in SMOKE_ARTIFACTS.items():
        assert p.exists() and _sha(p) == h, p
    # historical run directories still present
    assert (G3 / "runs/smoke_gate3_64env_10it_seed1001_20261230_223734").is_dir()
    assert (G1 / "runs/original_seed0/trace.pkl").exists()
    assert (LM1B / "runs/repro_nominal_seed0/metrics.csv").exists()


def test_gate42_isolated_directory_and_read_only_imports():
    assert HERE.name == "golden_rooster_stage2_rl_gate4_2"
    assert HERE != G41 and HERE != G3
    src = (HERE / "residual_vec_env_v42.py").read_text()
    assert "import reward_v1 as NEW_REWARD" in src
    assert "GC.REW" not in src and "residual_trainer" not in src
    tele = (HERE / "residual_trainer_v42.py").read_text()
    assert "residual_trainer" not in tele and "residual_vec_env" not in tele
    # Gate4.2 must not call PPO update/act/process_env_step/compute_returns
    assert "self.alg.update(" not in tele
    assert ".optimizer.step(" not in tele.replace("self.alg.optimizer.step = _forbidden", "")
    assert "self.alg.act(" not in tele and "process_env_step(" not in tele and "compute_returns(" not in tele
