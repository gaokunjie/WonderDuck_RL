#!/usr/bin/env python3
"""Gate 4.1 regression test: Gate1/2/3/4 frozen manifests, files, baseline SHA unchanged.

Read-only; if any frozen file/evidence changes this test fails. Gate4.1 new files
live in the independent gate4_1 directory and are not listed in old manifests.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
LABS = HERE.parent
ROOT = LABS.parents[1]
GATE1 = LABS / "golden_rooster_stage2_rl"
GATE2 = LABS / "golden_rooster_stage2_rl_gate2"
GATE3 = LABS / "golden_rooster_stage2_rl_gate3"
LM1B = LABS / "golden_rooster_stage2_lm1b"
BAM = ROOT / "wonderduck_rl/src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/actuators/wonderduck.json"

EXPECTED_MANIFEST_SHA = {
    GATE1 / "analysis/gate1_manifest.json": "2490d029b53af92ce581f95c1a98d914db573cf7b6af2241a7b958b14b5c97d0",
    GATE2 / "gate2_manifest.json": "1285f2f39e1806770eb30e212612e92c85d84f3588c11cfc2ca612598997cbfc",
    GATE3 / "gate3_manifest.json": "ce6819dfef16c6f7848b50f86a7e0621d75908694da13f7d8df893f6b4063f13",
    GATE3 / "gate4_manifest.json": "4099a39428497ad145472e0f7f2faca67237fe701f46c439873c3db4e7d29dd4",
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_gate1_to_gate4_manifest_sha_unchanged():
    for p, expected in EXPECTED_MANIFEST_SHA.items():
        assert p.exists(), p
        assert _sha(p) == expected, f"frozen manifest changed: {p}"


def test_gate1_to_gate4_file_entries_unchanged():
    checked = 0
    for base, mp, map_key in (
        (GATE1, GATE1 / "analysis/gate1_manifest.json", "files_sha256"),
        (GATE2, GATE2 / "gate2_manifest.json", "gate2_files_sha256"),
        (GATE3, GATE3 / "gate3_manifest.json", "files_sha256"),
        (GATE3, GATE3 / "gate4_manifest.json", "files_sha256"),
    ):
        m = json.loads(mp.read_text())
        fmap = m[map_key]
        assert fmap
        for rel, h in fmap.items():
            p = base / rel
            assert p.exists(), f"missing frozen file {p}"
            assert _sha(p) == h, f"frozen file changed {p}"
            checked += 1
    assert checked > 80


def test_frozen_baseline_and_bam_unchanged():
    m2 = json.loads((GATE2 / "gate2_manifest.json").read_text())
    frozen = m2["frozen_baseline_sha256"]
    for rel, h in frozen.items():
        p = BAM if rel == "wonderduck.json" else LM1B / "baseline_freeze" / rel
        assert p.exists(), p
        assert _sha(p) == h, f"frozen baseline changed: {p}"
    # baseline commit pointer from manifests
    assert json.loads((GATE1 / "analysis/gate1_manifest.json").read_text())["baseline_git_commit"] == "dbe5707ae5b47ce327db9d3dead10b46402d0695"


def test_gate41_isolated_from_frozen_modules():
    src = (HERE / "reward_v1.py").read_text()
    assert "import rewards" not in src and "from rewards" not in src
    assert "residual_vec_env" not in src and "residual_trainer" not in src
    tele = (HERE / "ppo_telemetry.py").read_text()
    assert "residual_trainer" not in tele and "residual_vec_env" not in tele
    # Gate4.1 code lives in a separate directory, not inside Gate1/2/3 dirs
    assert HERE.name == "golden_rooster_stage2_rl_gate4_1"
    assert str(HERE) != str(GATE3)
