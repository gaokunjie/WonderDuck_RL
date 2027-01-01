#!/usr/bin/env python3
"""Gate 4.2 contact slot mask unit tests (pure synthetic raw contacts, no sim)."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import contact_slots as CS  # noqa: E402

TERRAIN = 0
LF = 52
LU = 49
RF = 117
RU = 114
GEOM_MAP = {
    "terrain": TERRAIN,
    "robot/left_foot_collision": LF,
    "robot/left_foot_upper_collision": LU,
    "robot/right_foot_collision": RF,
    "robot/right_foot_upper_collision": RU,
}


def _fake_env(rows):
    """rows list of (world, g0, g1, pos(3), dist, dim, efc0, extra_dims=None)."""
    M = max(len(rows), 8)
    geom = torch.zeros((M, 2), dtype=torch.int32)
    worldid = torch.zeros(M, dtype=torch.int32)
    pos = torch.zeros((M, 3), dtype=torch.float32)
    dist = torch.zeros(M, dtype=torch.float32)
    dim = torch.zeros(M, dtype=torch.int32)
    efc = torch.full((M, 4), -1, dtype=torch.int32)
    for i, r in enumerate(rows):
        w, g0, g1, p, d, dm, e0 = r[:7]
        worldid[i] = w; geom[i, 0] = g0; geom[i, 1] = g1
        pos[i] = torch.tensor(p, dtype=torch.float32)
        dist[i] = d; dim[i] = dm; efc[i, 0] = e0
        if len(r) > 7:
            efc[i, 1:] = int(r[7])
    contact = types.SimpleNamespace(geom=geom, worldid=worldid, pos=pos, dist=dist, dim=dim, efc_address=efc)
    return types.SimpleNamespace(sim=types.SimpleNamespace(data=types.SimpleNamespace(contact=contact)))


def _row(w, g0, g1, pos=(0.0, 0.0, -0.0001), dist=-0.0001, dim=3, efc=4):
    return (w, g0, g1, pos, dist, dim, efc)


@pytest.fixture(autouse=True)
def _patched_geoms(monkeypatch):
    monkeypatch.setattr(CS, "_find_geom_id", lambda model, name: GEOM_MAP[name])


def make_tracker(n):
    model = types.SimpleNamespace(ngeom=200)
    return CS.ContactSlotTracker(model, n, "cpu", weight_n=7.6551)


def test_canonical_mask_and_order_invariance():
    rows = [
        _row(0, TERRAIN, LF, (0.01, 0.02, -0.0001)),
        _row(0, TERRAIN, LF, (-0.01, 0.02, -0.0002)),
        _row(0, TERRAIN, RF, (0.02, -0.02, -0.0001)),
        _row(0, TERRAIN, RF, (-0.02, -0.02, -0.0002)),
    ]
    env = _fake_env(rows)
    tr = make_tracker(1)
    counts = dict(left_count=torch.tensor([2.0]), right_count=torch.tensor([2.0]))
    base = tr.raw_slot_extract(env, **counts)
    assert bool(base["slot_valid"][0])
    assert int(base["left_mask"][0]) == CS.SLOT_BIT_SOLE_GROUND
    assert int(base["right_mask"][0]) == CS.SLOT_BIT_SOLE_GROUND
    # contact list reorder (multiple permutations) must not change slot mask
    for perm in ([3, 1, 0, 2], [1, 3, 2, 0], [2, 0, 3, 1], [0, 2, 1, 3]):
        env_p = _fake_env([rows[i] for i in perm])
        out = tr.raw_slot_extract(env_p, **counts)
        assert bool(out["slot_valid"][0])
        assert int(out["left_mask"][0]) == int(base["left_mask"][0])
        assert int(out["right_mask"][0]) == int(base["right_mask"][0])
        assert torch.equal(out["counts"], base["counts"])


def test_multi_env_interleaving_and_permutation():
    rows = [
        _row(1, TERRAIN, LF), _row(1, TERRAIN, RF),
        _row(0, TERRAIN, LF), _row(0, TERRAIN, RF),
        _row(1, TERRAIN, LF), _row(0, TERRAIN, RF),
    ]
    env = _fake_env(rows)
    tr = make_tracker(2)
    counts = dict(left_count=torch.tensor([1.0, 2.0]), right_count=torch.tensor([2.0, 1.0]))
    base = tr.raw_slot_extract(env, **counts)
    assert bool(base["slot_valid"].all())
    assert base["left_mask"].tolist() == [1, 1]
    assert base["right_mask"].tolist() == [1, 1]
    env_p = _fake_env([rows[i] for i in [5, 1, 3, 0, 4, 2]])
    out = tr.raw_slot_extract(env_p, **counts)
    assert out["slot_valid"].tolist() == [True, True]
    assert out["left_mask"].tolist() == base["left_mask"].tolist()
    assert out["right_mask"].tolist() == base["right_mask"].tolist()


def test_events_start_end_switch_reimpact_and_reset():
    tr = make_tracker(1)
    e1 = _fake_env([_row(0, TERRAIN, LF), _row(0, TERRAIN, RF)])
    o1 = tr.observe(e1, left_count=torch.tensor([1.0]), right_count=torch.tensor([1.0]),
                    left_fn=torch.tensor([4.0]), right_fn=torch.tensor([1.0]))
    assert bool(o1["slot_valid"][0])
    assert bool(o1["left_contact_start"][0]) and bool(o1["right_contact_start"][0])
    assert bool(o1["initial_acquisition"][0])
    assert not bool(o1["reimpact"][0])
    assert int(o1["prev_left_mask_for_gate"][0]) == int(o1["left_mask"][0])
    # steady contact: no events
    o2 = tr.observe(e1, left_count=torch.tensor([1.0]), right_count=torch.tensor([1.0]),
                    left_fn=torch.tensor([4.0]), right_fn=torch.tensor([1.0]),
                    prev_left_count=torch.tensor([1.0]), prev_right_count=torch.tensor([1.0]),
                    prev_left_fn=torch.tensor([4.0]), prev_right_fn=torch.tensor([1.0]))
    for k in ("left_contact_start", "left_contact_end", "left_contact_switch",
              "right_contact_start", "right_contact_end", "right_contact_switch", "reimpact"):
        assert not bool(o2[k][0]), k
    # switch left sole->upper while still active (sole removed, upper added), right steady
    e3 = _fake_env([_row(0, TERRAIN, LU), _row(0, TERRAIN, RF)])
    o3 = tr.observe(e3, left_count=torch.tensor([0.0]), right_count=torch.tensor([1.0]),
                    left_fn=torch.tensor([0.0]), right_fn=torch.tensor([1.0]),
                    prev_left_count=torch.tensor([1.0]), prev_right_count=torch.tensor([1.0]),
                    prev_left_fn=torch.tensor([4.0]), prev_right_fn=torch.tensor([1.0]))
    assert bool(o3["left_contact_switch"][0]) and not bool(o3["left_contact_end"][0])
    assert int(o3["left_mask"][0]) == CS.SLOT_BIT_UPPER_GROUND
    assert not bool(o3["left_contact_switch"][0] and o3["right_contact_switch"][0])
    # end left contact
    e4 = _fake_env([_row(0, TERRAIN, RF)])
    o4 = tr.observe(e4, left_count=torch.tensor([0.0]), right_count=torch.tensor([1.0]),
                    left_fn=torch.tensor([0.0]), right_fn=torch.tensor([1.0]),
                    prev_left_count=torch.tensor([0.0]), prev_right_count=torch.tensor([1.0]),
                    prev_left_fn=torch.tensor([0.0]), prev_right_fn=torch.tensor([1.0]))
    assert bool(o4["left_contact_end"][0]) and not bool(o4["left_contact_start"][0])
    # reimpact: left was absent, then sole contact returns with force >0.05W
    e5 = _fake_env([_row(0, TERRAIN, LF), _row(0, TERRAIN, RF)])
    o5 = tr.observe(e5, left_count=torch.tensor([1.0]), right_count=torch.tensor([1.0]),
                    left_fn=torch.tensor([2.0]), right_fn=torch.tensor([1.0]),
                    prev_left_count=torch.tensor([0.0]), prev_right_count=torch.tensor([1.0]),
                    prev_left_fn=torch.tensor([0.0]), prev_right_fn=torch.tensor([1.0]))
    assert bool(o5["left_reimpact"][0]) and bool(o5["reimpact"][0])
    assert bool(o5["left_contact_start"][0])
    # reset suppresses reimpact and uses current mask as gate prev
    tr.reset()
    o6 = tr.observe(e5, left_count=torch.tensor([1.0]), right_count=torch.tensor([1.0]),
                    left_fn=torch.tensor([2.0]), right_fn=torch.tensor([1.0]),
                    prev_left_count=torch.tensor([0.0]), prev_right_count=torch.tensor([1.0]),
                    prev_left_fn=torch.tensor([0.0]), prev_right_fn=torch.tensor([1.0]))
    assert bool(o6["left_contact_start"][0]) and not bool(o6["left_reimpact"][0])


def test_fail_closed_missing_illegal_nonfinite_inconsistent():
    tr = make_tracker(1)
    counts = dict(left_count=torch.tensor([1.0]), right_count=torch.tensor([1.0]))
    # missing raw contact data
    env_missing = types.SimpleNamespace(sim=types.SimpleNamespace(data=types.SimpleNamespace()))
    out = tr.raw_slot_extract(env_missing, **counts)
    assert not bool(out["slot_valid"][0]) and (int(out["invalid_reason"][0]) & CS.REASON_RAW_UNAVAILABLE)
    # nonfinite position on active foot contact
    bad = _row(0, TERRAIN, LF, pos=(float("nan"), 0.0, 0.0))
    out = tr.raw_slot_extract(_fake_env([bad, _row(0, TERRAIN, RF)]), **counts)
    assert not bool(out["slot_valid"][0]) and (int(out["invalid_reason"][0]) & CS.REASON_NONFINITE)
    # out-of-range geom id
    out = tr.raw_slot_extract(_fake_env([_row(0, TERRAIN, 999), _row(0, TERRAIN, RF)]), **counts)
    assert not bool(out["slot_valid"][0])
    # count says left contact but no left sole raw row -> inconsistent fail-closed
    out = tr.raw_slot_extract(_fake_env([_row(0, TERRAIN, RF)]), left_count=torch.tensor([1.0]), right_count=torch.tensor([1.0]))
    assert not bool(out["slot_valid"][0]) and (int(out["invalid_reason"][0]) & CS.REASON_COUNT_INCONSISTENT)
    # nonfinite measurement count
    out = tr.raw_slot_extract(_fake_env([_row(0, TERRAIN, LF), _row(0, TERRAIN, RF)]),
                              left_count=torch.tensor([float("nan")]), right_count=torch.tensor([1.0]))
    assert not bool(out["slot_valid"][0]) and (int(out["invalid_reason"][0]) & CS.REASON_MEASUREMENT_INVALID)
    # foot geom row that is inactive/illegal (dim=0) -> fail-closed env
    out = tr.raw_slot_extract(
        _fake_env([_row(0, TERRAIN, LF), _row(0, TERRAIN, RF), _row(0, TERRAIN, LF, dim=0, efc=-1)]),
        **counts,
    )
    assert not bool(out["slot_valid"][0]) and (int(out["invalid_reason"][0]) & CS.REASON_ILLEGAL_ROW)


def test_fail_closed_gate_and_normal_contact_gate():
    import reward_v1 as R
    tr = make_tracker(1)
    env = _fake_env([_row(0, TERRAIN, LF), _row(0, TERRAIN, RF)])
    o = tr.observe(env, left_count=torch.tensor([1.0]), right_count=torch.tensor([1.0]),
                   left_fn=torch.tensor([4.0]), right_fn=torch.tensor([1.0]))
    g = R.contact_quality_gate(
        left_count=torch.tensor([1.0]), right_count=torch.tensor([1.0]),
        left_min_z_mm=torch.tensor([-0.1]), right_min_z_mm=torch.tensor([-0.1]),
        left_fn_n=torch.tensor([4.0]), right_fn_n=torch.tensor([1.0]),
        prev_left_count=torch.tensor([1.0]), prev_right_count=torch.tensor([1.0]),
        prev_left_fn_n=torch.tensor([4.0]), prev_right_fn_n=torch.tensor([1.0]),
        left_slot_mask=o["left_mask"], right_slot_mask=o["right_mask"],
        prev_left_slot_mask=o["prev_left_mask_for_gate"],
        prev_right_slot_mask=o["prev_right_mask_for_gate"],
        enforce_slot_stability=True,
    )
    assert bool(g["gate"][0]) and bool(g["slot_stability_checked"])
    # invalid slot_valid fail-closed masks (env uses mismatch) -> gate false
    g_bad = R.contact_quality_gate(
        left_count=torch.tensor([1.0]), right_count=torch.tensor([1.0]),
        left_min_z_mm=torch.tensor([-0.1]), right_min_z_mm=torch.tensor([-0.1]),
        left_fn_n=torch.tensor([4.0]), right_fn_n=torch.tensor([1.0]),
        prev_left_count=torch.tensor([1.0]), prev_right_count=torch.tensor([1.0]),
        prev_left_fn_n=torch.tensor([4.0]), prev_right_fn_n=torch.tensor([1.0]),
        left_slot_mask=torch.tensor([-2]), right_slot_mask=torch.tensor([-2]),
        prev_left_slot_mask=torch.tensor([-1]), prev_right_slot_mask=torch.tensor([-1]),
        enforce_slot_stability=True,
    )
    assert not bool(g_bad["gate"][0])
    # sensor slot permutation has no effect (tracker does not read sensors at all)
    env2 = _fake_env([_row(0, TERRAIN, LF), _row(0, TERRAIN, RF)])
    env2.scene = types.SimpleNamespace(sensors={"smoke_left_foot_contact": types.SimpleNamespace(data=None)})
    out2 = tr.raw_slot_extract(env2, left_count=torch.tensor([1.0]), right_count=torch.tensor([1.0]))
    assert int(out2["left_mask"][0]) == int(o["left_mask"][0])
    assert int(out2["right_mask"][0]) == int(o["right_mask"][0])
