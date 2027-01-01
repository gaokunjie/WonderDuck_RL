#!/usr/bin/env python3
"""Gate 4.2 stable contact-slot identification from MuJoCo Warp raw contacts.

Why not use mjlab ContactSensor slots directly?
- ContactSensorCfg reduce="none" is documented non-deterministic, and raw
  Warp contact rows are interleaved/order-dependent across environments (see
  probe: env-world rows can alternate and contact_sort kernel can reorder).
- We therefore resolve stable MuJoCo geom IDs from the compiled model once and
  define canonical semantic contact slots keyed by (foot part, secondary geom):
    slot 0: sole geom <-> terrain
    slot 1: upper geom <-> terrain
    slot 2: sole geom <-> non-terrain geom
    slot 3: upper geom <-> non-terrain geom
  separately for left and right feet. Slot occupancy is a set membership test
  over all active raw contact rows filtered by worldid==env; it is invariant to
  raw contact list ordering and to sensor-slot permutation.

Events (contact_start/end/switch/reimpact) are computed from canonical masks
and previous-step counts/forces. Missing/illegal/inconsistent raw data is
fail-closed (slot_valid=False -> positive reward gate false; contact gate is
never disabled).
"""
from __future__ import annotations

from typing import Any

import mujoco
import torch

SLOT_BIT_SOLE_GROUND = 1 << 0
SLOT_BIT_UPPER_GROUND = 1 << 1
SLOT_BIT_SOLE_OTHER = 1 << 2
SLOT_BIT_UPPER_OTHER = 1 << 3
SLOT_NAMES = (
    "sole_ground",
    "upper_ground",
    "sole_other",
    "upper_other",
)
SLOT_ID_LAYOUT = {
    "version": "gate42_canonical_geom_slots_v1",
    "bits": {str(i): SLOT_NAMES[i] for i in range(4)},
    "left_geoms": ("left_foot_collision", "left_foot_upper_collision"),
    "right_geoms": ("right_foot_collision", "right_foot_upper_collision"),
    "secondary_terrain": "terrain",
    "ordering_invariant": True,
    "sensor_slot_dependency": False,
}

# fail-closed reason bitmask
REASON_RAW_UNAVAILABLE = 1
REASON_GEOM_ID = 2
REASON_SHAPE = 4
REASON_NONFINITE = 8
REASON_ILLEGAL_ROW = 16
REASON_COUNT_INCONSISTENT = 32
REASON_MEASUREMENT_INVALID = 64


def _as_tensor(x: Any) -> torch.Tensor | None:
    if isinstance(x, torch.Tensor):
        return x
    t = getattr(x, "_tensor", None)
    if isinstance(t, torch.Tensor):
        return t
    return None


def _vec_or_expand(x: Any, n: int, device, dtype=torch.float32, name="x") -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.to(device=device, dtype=dtype)
    else:
        t = torch.as_tensor(x, dtype=dtype, device=device)
    if t.ndim == 0:
        t = t.reshape(1).expand(n)
    elif t.ndim == 1 and t.numel() == 1 and n > 1:
        t = t.expand(n)
    elif t.ndim == 1 and t.numel() != n:
        raise ValueError(f"{name} length {t.numel()} != {n}")
    if t.shape[0] != n:
        raise ValueError(f"{name} batch {t.shape[0]} != {n}")
    return t


def _find_geom_id(model, name: str) -> int:
    for cand in (name, name.replace("robot/", ""), f"robot/{name.replace('robot/', '')}"):
        gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, cand))
        if gid >= 0:
            return gid
    raise KeyError(f"geom not found in model: {name}")


class ContactSlotTracker:
    """Canonical order-invariant contact slot mask tracker + event detector."""

    def __init__(self, model, num_envs: int, device, *, weight_n: float = 7.6551):
        self.model = model
        self.n = int(num_envs)
        self.device = torch.device(device)
        self.weight_n = float(weight_n)
        self.ngeom = int(model.ngeom)
        self.geom_ids = {
            "terrain": _find_geom_id(model, "terrain"),
            "left_foot_collision": _find_geom_id(model, "robot/left_foot_collision"),
            "left_foot_upper_collision": _find_geom_id(model, "robot/left_foot_upper_collision"),
            "right_foot_collision": _find_geom_id(model, "robot/right_foot_collision"),
            "right_foot_upper_collision": _find_geom_id(model, "robot/right_foot_upper_collision"),
        }
        self.prev_left_mask = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.prev_right_mask = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.has_prev = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.last_obs: dict[str, Any] | None = None

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.prev_left_mask.zero_()
            self.prev_right_mask.zero_()
            self.has_prev.zero_()
        else:
            ids = env_ids.to(self.device).long().reshape(-1)
            self.prev_left_mask[ids] = 0
            self.prev_right_mask[ids] = 0
            self.has_prev[ids] = False

    def raw_slot_extract(self, env, *, left_count: Any, right_count: Any) -> dict[str, Any]:
        """Order-invariant extraction of canonical slot masks + validity only."""
        n = self.n
        dev = self.device
        reasons = torch.zeros(n, dtype=torch.long, device=dev)
        invalid_all = False
        left_mask = torch.zeros(n, dtype=torch.long, device=dev)
        right_mask = torch.zeros(n, dtype=torch.long, device=dev)
        count_cols = torch.zeros((n, 8), dtype=torch.float32, device=dev)  # L sole/upper/other... R...
        try:
            data = env.sim.data
            contact = getattr(data, "contact")
            geom = _as_tensor(getattr(contact, "geom"))
            worldid = _as_tensor(getattr(contact, "worldid"))
            pos = _as_tensor(getattr(contact, "pos"))
            dist = _as_tensor(getattr(contact, "dist"))
            dim = _as_tensor(getattr(contact, "dim"))
            efc = _as_tensor(getattr(contact, "efc_address"))
            if any(v is None for v in (geom, worldid, pos, dist, dim, efc)):
                raise AttributeError("contact raw array missing")
            geom = geom.to(dev)
            worldid = worldid.to(dev)
            pos = pos.to(dev)
            dist = dist.to(dev)
            dim = dim.to(dev)
            efc = efc.to(dev)
            if (geom.ndim != 2 or geom.shape[1] != 2 or worldid.ndim != 1 or
                    pos.ndim != 2 or pos.shape[1] != 3 or dist.ndim != 1 or
                    dim.ndim != 1 or efc.ndim != 2 or efc.shape[1] < 1 or
                    not (geom.shape[0] == worldid.numel() == pos.shape[0] == dist.numel() == dim.numel() == efc.shape[0])):
                invalid_all = True
                reasons |= REASON_SHAPE
        except Exception:
            invalid_all = True
            reasons |= REASON_RAW_UNAVAILABLE
            return {
                "left_mask": left_mask, "right_mask": right_mask,
                "slot_valid": torch.zeros(n, dtype=torch.bool, device=dev),
                "invalid_reason": reasons, "counts": count_cols,
                "raw_present": torch.zeros((n, 8), dtype=torch.bool, device=dev),
            }
        # Measurement count validity for consistency check
        try:
            lc = _vec_or_expand(left_count, n, dev, name="left_count")
            rc = _vec_or_expand(right_count, n, dev, name="right_count")
            meas_valid = torch.isfinite(lc) & torch.isfinite(rc)
        except Exception:
            lc = torch.full((n,), float("nan"), device=dev)
            rc = torch.full((n,), float("nan"), device=dev)
            meas_valid = torch.zeros(n, dtype=torch.bool, device=dev)
        reasons = reasons | torch.where(meas_valid, torch.zeros_like(reasons), torch.full_like(reasons, REASON_MEASUREMENT_INVALID))
        if not invalid_all:
            g0 = geom[:, 0].long()
            g1 = geom[:, 1].long()
            active = (dim > 0) & (efc[:, 0] >= 0)
            geom_in_range = (g0 >= 0) & (g1 >= 0) & (g0 < self.ngeom) & (g1 < self.ngeom)
            # active rows with out-of-range geom are illegal
            bad_geom_active = active & ~geom_in_range
            if bool(bad_geom_active.any()):
                reasons = reasons | REASON_ILLEGAL_ROW
                invalid_all = True
            else:
                finite_rows = torch.isfinite(pos).all(dim=1) & torch.isfinite(dist)
                if bool((active & ~finite_rows).any()):
                    reasons = reasons | REASON_NONFINITE
                    invalid_all = True
                # worldid must be in [0,n) for active rows
                wid = worldid.long()
                bad_world = active & ((wid < 0) | (wid >= n))
                if bool(bad_world.any()):
                    reasons = reasons | REASON_ILLEGAL_ROW
                    invalid_all = True
        if invalid_all:
            reasons = reasons | REASON_ILLEGAL_ROW if bool((reasons & REASON_ILLEGAL_ROW).any()) else reasons
            return {
                "left_mask": left_mask, "right_mask": right_mask,
                "slot_valid": torch.zeros(n, dtype=torch.bool, device=dev),
                "invalid_reason": reasons,
                "counts": count_cols,
                "raw_present": torch.zeros((n, 8), dtype=torch.bool, device=dev),
            }
        terrain = self.geom_ids["terrain"]
        lsole = self.geom_ids["left_foot_collision"]
        lupper = self.geom_ids["left_foot_upper_collision"]
        rsole = self.geom_ids["right_foot_collision"]
        rupper = self.geom_ids["right_foot_upper_collision"]
        foot_set = {lsole, lupper, rsole, rupper}
        wid = worldid.long()
        # rows with a foot geom: validate pair and inactive consistency fail-closed
        involves_left = (g0 == lsole) | (g1 == lsole) | (g0 == lupper) | (g1 == lupper)
        involves_right = (g0 == rsole) | (g1 == rsole) | (g0 == rupper) | (g1 == rupper)
        involves_any = involves_left | involves_right
        # any row that mentions a foot geom but is inactive/illegal -> fail-closed for that env (or all if world invalid)
        bad_foot_row = involves_any & ~(active & geom_in_range & torch.isfinite(pos).all(dim=1) & torch.isfinite(dist) & (efc[:, 0] >= 0))
        env_bad = torch.zeros(n, dtype=torch.bool, device=dev)
        if bool(bad_foot_row.any()):
            safe_wid = wid[bad_foot_row].clamp(0, n - 1)
            env_bad.scatter_(0, safe_wid, True)
            reasons = reasons | REASON_ILLEGAL_ROW
        # other geom must not be itself; geom_in_range already true for active
        bad_pair = active & involves_any & ((g0 == g1) | (~geom_in_range))
        if bool(bad_pair.any()):
            safe_wid = wid[bad_pair].clamp(0, n - 1)
            env_bad.scatter_(0, safe_wid, True)
            reasons = reasons | REASON_ILLEGAL_ROW
        # Active contact rows and canonical slot conditions
        def pair_with(a_id, b_id):
            return ((g0 == a_id) & (g1 == b_id)) | ((g0 == b_id) & (g1 == a_id))

        slots = {
            0: active & pair_with(lsole, terrain),          # L sole ground
            1: active & pair_with(lupper, terrain),         # L upper ground
            2: active & (((g0 == lsole) | (g1 == lsole)) & ~((g0 == terrain) | (g1 == terrain)) & ~((g0 == lupper) | (g1 == lupper))),  # L sole other
            3: active & (((g0 == lupper) | (g1 == lupper)) & ~((g0 == terrain) | (g1 == terrain)) & ~((g0 == lsole) | (g1 == lsole))),  # L upper other
            4: active & pair_with(rsole, terrain),
            5: active & pair_with(rupper, terrain),
            6: active & (((g0 == rsole) | (g1 == rsole)) & ~((g0 == terrain) | (g1 == terrain)) & ~((g0 == rupper) | (g1 == rupper))),
            7: active & (((g0 == rupper) | (g1 == rupper)) & ~((g0 == terrain) | (g1 == terrain)) & ~((g0 == rsole) | (g1 == rsole))),
        }
        present = torch.zeros((n, 8), dtype=torch.bool, device=dev)
        for si in range(8):
            rows = slots[si]
            if bool(rows.any()):
                idx = wid[rows]
                c = torch.zeros(n, dtype=torch.float32, device=dev)
                c.scatter_add_(0, idx, torch.ones(idx.numel(), dtype=torch.float32, device=dev))
                count_cols[:, si] = c
                present[:, si] = c > 0
        # Build masks from presence
        left_mask = (
            present[:, 0].long() * SLOT_BIT_SOLE_GROUND
            + present[:, 1].long() * SLOT_BIT_UPPER_GROUND
            + present[:, 2].long() * SLOT_BIT_SOLE_OTHER
            + present[:, 3].long() * SLOT_BIT_UPPER_OTHER
        )
        right_mask = (
            present[:, 4].long() * SLOT_BIT_SOLE_GROUND
            + present[:, 5].long() * SLOT_BIT_UPPER_GROUND
            + present[:, 6].long() * SLOT_BIT_SOLE_OTHER
            + present[:, 7].long() * SLOT_BIT_UPPER_OTHER
        )
        # Consistency with measurement: sole contact count>0 iff sole-ground canonical slot active
        inconsistent = ((lc > 0) != present[:, 0]) | ((rc > 0) != present[:, 4])
        if bool(inconsistent.any()):
            env_bad |= inconsistent
            reasons = reasons | torch.where(inconsistent, torch.full_like(reasons, REASON_COUNT_INCONSISTENT), torch.zeros_like(reasons))
        slot_valid = (~env_bad) & meas_valid
        return {
            "left_mask": left_mask,
            "right_mask": right_mask,
            "slot_valid": slot_valid,
            "invalid_reason": reasons,
            "counts": count_cols,
            "raw_present": present,
        }

    def observe(
        self,
        env,
        *,
        left_count: Any,
        right_count: Any,
        left_fn: Any,
        right_fn: Any,
        prev_left_count: Any | None = None,
        prev_right_count: Any | None = None,
        prev_left_fn: Any | None = None,
        prev_right_fn: Any | None = None,
        first_step_mask: Any | None = None,
        reset_mask: Any | None = None,
    ) -> dict[str, Any]:
        """Extract canonical masks, compute events and return gate-ready masks."""
        dev = self.device
        n = self.n
        raw = self.raw_slot_extract(env, left_count=left_count, right_count=right_count)
        lmask = raw["left_mask"]
        rmask = raw["right_mask"]
        valid = raw["slot_valid"]
        first = (
            torch.zeros(n, dtype=torch.bool, device=dev)
            if first_step_mask is None
            else torch.as_tensor(first_step_mask, dtype=torch.bool, device=dev).reshape(-1)
        )
        rst = (
            torch.zeros(n, dtype=torch.bool, device=dev)
            if reset_mask is None
            else torch.as_tensor(reset_mask, dtype=torch.bool, device=dev).reshape(-1)
        )
        has_prev = self.has_prev & (~first) & (~rst)
        prev_l = self.prev_left_mask
        prev_r = self.prev_right_mask
        l_active = lmask != 0
        r_active = rmask != 0
        prev_l_active = prev_l != 0
        prev_r_active = prev_r != 0
        l_start = l_active & (~(has_prev & prev_l_active))
        l_end = (~l_active) & has_prev & prev_l_active
        l_switch = l_active & has_prev & prev_l_active & (lmask != prev_l)
        r_start = r_active & (~(has_prev & prev_r_active))
        r_end = (~r_active) & has_prev & prev_r_active
        r_switch = r_active & has_prev & prev_r_active & (rmask != prev_r)
        # Reimpact: same definition as Gate2/Gate4.1; skipped on first step/reset.
        lre = torch.zeros(n, dtype=torch.bool, device=dev)
        rre = torch.zeros(n, dtype=torch.bool, device=dev)
        if prev_left_count is not None and prev_right_count is not None and prev_left_fn is not None and prev_right_fn is not None:
            lc = _vec_or_expand(left_count, n, dev, name="left_count")
            rc = _vec_or_expand(right_count, n, dev, name="right_count")
            lf = _vec_or_expand(left_fn, n, dev, name="left_fn")
            rf = _vec_or_expand(right_fn, n, dev, name="right_fn")
            plc = _vec_or_expand(prev_left_count, n, dev, name="prev_left_count")
            prc = _vec_or_expand(prev_right_count, n, dev, name="prev_right_count")
            plf = _vec_or_expand(prev_left_fn, n, dev, name="prev_left_fn")
            prf = _vec_or_expand(prev_right_fn, n, dev, name="prev_right_fn")
            th = 0.05 * self.weight_n
            lre = has_prev & (((plc <= 0) & (lc > 0)) | ((plf <= 1e-6) & (lf > th)))
            rre = has_prev & (((prc <= 0) & (rc > 0)) | ((prf <= 1e-6) & (rf > th)))
        # Gate masks: initial acquisition/first step uses current as prev so
        # Gate4.1 slot equality is not falsely marked unstable; real start event
        # is still logged. For subsequent steps actual previous masks are used.
        gate_prev_l = torch.where(has_prev, prev_l, lmask)
        gate_prev_r = torch.where(has_prev, prev_r, rmask)
        out = {
            **raw,
            "prev_left_mask_for_gate": gate_prev_l,
            "prev_right_mask_for_gate": gate_prev_r,
            "left_contact_start": l_start,
            "left_contact_end": l_end,
            "left_contact_switch": l_switch,
            "right_contact_start": r_start,
            "right_contact_end": r_end,
            "right_contact_switch": r_switch,
            "left_reimpact": lre,
            "right_reimpact": rre,
            "reimpact": lre | rre,
            "contact_start": l_start | r_start,
            "contact_end": l_end | r_end,
            "contact_switch": l_switch | r_switch,
            "initial_acquisition": (l_start | r_start) & (~has_prev),
        }
        # Update tracker state (call reset explicitly after auto-reset)
        self.prev_left_mask = lmask.detach().clone()
        self.prev_right_mask = rmask.detach().clone()
        self.has_prev = torch.ones(n, dtype=torch.bool, device=dev)
        self.last_obs = out
        return out


__all__ = [
    "ContactSlotTracker", "SLOT_ID_LAYOUT", "SLOT_NAMES",
    "SLOT_BIT_SOLE_GROUND", "SLOT_BIT_UPPER_GROUND",
    "SLOT_BIT_SOLE_OTHER", "SLOT_BIT_UPPER_OTHER",
    "REASON_RAW_UNAVAILABLE", "REASON_GEOM_ID", "REASON_SHAPE",
    "REASON_NONFINITE", "REASON_ILLEGAL_ROW", "REASON_COUNT_INCONSISTENT",
    "REASON_MEASUREMENT_INVALID",
]
