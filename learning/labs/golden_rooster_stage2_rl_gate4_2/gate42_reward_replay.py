#!/usr/bin/env python3
"""Gate 4.2 offline reward replay: frozen adj6 baseline + model10 rows through
Gate4.2 integrated reward pipeline (same inputs/phase gating/terminal checklist
mapping as ResidualVectorEnvV42), compared with Gate4.1 offline validation and
old Gate2 reward. NO simulation/training here.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
GATE41 = HERE.parent / "golden_rooster_stage2_rl_gate4_1"
GATE3 = HERE.parent / "golden_rooster_stage2_rl_gate3"
for p in (str(HERE), str(GATE41), str(GATE3)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gate3_common as GC  # noqa: E402
import gate41_offline_validation as G41  # noqa: E402
import reward_v1 as NEW_REWARD  # noqa: E402
import terminal_checklist as TC  # noqa: E402

OUT = HERE / "analysis/gate42_reward_replay_offline.json"
SMOKE_ID = (GATE3 / "runs/smoke_run_id.txt").read_text().strip().split("=", 1)[1]
W = 7.6551  # Gate4.1 offline replay weight; env measured weight 7.6551354 differs 4.6e-5%
KEYS = ["load", "peak_single", "peak_roll10", "support_com", "posture", "angvel", "soft_margin", "slip", "torque_sat", "residual_smooth", "return", "total"]


def replay_sequence(seq, terminal_rows, *, weight_n=W, enforce_masks=True, override=None):
    n = len(seq["phase_id"])
    s = G41.clone_seq(seq)
    if override is not None:
        override(s)
    p = torch.tensor(s["phase_id"], dtype=torch.long)
    left_cnt = torch.tensor(s["left_cnt"], dtype=torch.float32)
    right_cnt = torch.tensor(s["right_cnt"], dtype=torch.float32)
    left_fn = torch.tensor(s["left_fn"], dtype=torch.float32)
    right_fn = torch.tensor(s["right_fn"], dtype=torch.float32)
    # inferred canonical slot masks from presence (baseline/model10 rows have no raw bitmasks)
    lm = (left_cnt > 0).long()
    rm = (right_cnt > 0).long()
    plm = lm.clone(); prm = rm.clone()
    plc = left_cnt.clone(); prc = right_cnt.clone()
    plf = left_fn.clone(); prf = right_fn.clone()
    if n > 1:
        plm[1:] = lm[:-1]; prm[1:] = rm[:-1]
        plc[1:] = left_cnt[:-1]; prc[1:] = right_cnt[:-1]
        plf[1:] = left_fn[:-1]; prf[1:] = right_fn[:-1]
    # rolling B_hold-only complete trailing windows
    L = NEW_REWARD.right_load_bw_pct(right_fn, weight_n).numpy()
    windows = torch.zeros((n, 10), dtype=torch.float32)
    complete = torch.zeros(n, dtype=torch.bool)
    buf = [0.0] * 10
    cnt = 0
    for i in range(n):
        if int(p[i]) == NEW_REWARD.B_HOLD_ID:
            buf = buf[1:] + [float(L[i])]
            cnt += 1
            if cnt >= 10:
                windows[i] = torch.tensor(buf, dtype=torch.float32)
                complete[i] = True
    chk = TC.evaluate_terminal_checks_from_rows(terminal_rows, weight_n=weight_n)
    pass_all = all(chk.values())
    is_terminal = torch.zeros(n, dtype=torch.bool)
    term_pass = torch.zeros(n, dtype=torch.bool)
    if n:
        is_terminal[-1] = True
        term_pass[-1] = bool(pass_all)
    comps = NEW_REWARD.compute_components_v1(
        phase_ids=p, left_fn_n=left_fn, right_fn_n=right_fn,
        com_margin_left_mm=torch.tensor(s["com_margin_left_mm"]),
        com_x_mm=torch.tensor(s["com_x_mm"]), com_y_mm=torch.tensor(s["com_y_mm"]),
        home_com_x_mm=torch.full((n,), float(s["home_x_mm"])),
        home_com_y_mm=torch.full((n,), float(s["home_y_mm"])),
        roll_deg=torch.tensor(s["roll_deg"]), pitch_deg=torch.tensor(s["pitch_deg"]),
        ang_vel_xy=torch.tensor(s["angvel_xy"]), soft_margin_rad=torch.tensor(s["soft_matrix"]),
        lslip_mm=torch.tensor(s["lslip_mm"]), rslip_mm=torch.tensor(s["rslip_mm"]),
        max_torque_ratio=torch.tensor(s["max_ratio"]), sat99=torch.tensor(s["sat99"]),
        prev_residual_u=torch.zeros((n, 14)), curr_residual_u=torch.zeros((n, 14)),
        left_count=left_cnt, right_count=right_cnt,
        left_min_z_mm=torch.tensor(s["left_min_z_mm"], dtype=torch.float32),
        right_min_z_mm=torch.tensor(s["right_min_z_mm"], dtype=torch.float32),
        prev_left_count=plc, prev_right_count=prc, prev_left_fn_n=plf, prev_right_fn_n=prf,
        left_slot_mask=lm, right_slot_mask=rm,
        prev_left_slot_mask=plm, prev_right_slot_mask=prm,
        safe_mask=torch.ones(n, dtype=torch.bool),
        is_terminal=is_terminal, terminal_checks_pass=term_pass,
        rolling10_window_bw=windows, rolling10_complete_mask=complete,
        enforce_slot_stability=enforce_masks, weight_n=weight_n,
    )
    gate = NEW_REWARD.contact_quality_gate(
        left_count=left_cnt, right_count=right_cnt,
        left_min_z_mm=torch.tensor(s["left_min_z_mm"], dtype=torch.float32),
        right_min_z_mm=torch.tensor(s["right_min_z_mm"], dtype=torch.float32),
        left_fn_n=left_fn, right_fn_n=right_fn,
        prev_left_count=plc, prev_right_count=prc, prev_left_fn_n=plf, prev_right_fn_n=prf,
        left_slot_mask=lm, right_slot_mask=rm,
        prev_left_slot_mask=plm, prev_right_slot_mask=prm,
        weight_n=weight_n, enforce_slot_stability=enforce_masks,
    )
    arr = {k: v.detach().cpu().numpy() for k, v in comps.items()}
    arr["_gate"] = gate["gate"].detach().cpu().numpy()
    arr["_checks"] = chk
    # per-phase component means
    phases = sorted(set(s["phase_id"]))
    phase_stats = {}
    for ph in phases:
        name = NEW_REWARD.PHASE_NAMES[ph]
        mask = np.asarray(s["phase_id"]) == ph
        phase_stats[name] = {k: float(np.mean(arr[k][mask])) if mask.any() else None for k in KEYS}
    return arr, phase_stats, chk, gate["gate"].detach().cpu().numpy()


def main():
    ref = GC.RC.build_adj6_reference(GC.RC.make_frozen_adj6_args(seed=0))
    lh = GC.EU.left_support_hull(ref)[1]
    dh = G41.both_feet_bottom_hull(ref)[1]
    g41 = json.loads((GATE41 / "analysis/gate41_offline_validation.json").read_text())
    out = {
        "gate": "Gate 4.2 offline reward replay through integrated pipeline inputs",
        "date": "2026-12-31",
        "no_simulation_or_training": True,
        "weight_n_replay": W,
        "weight_n_env_measured": 7.6551354,
        "weight_n_note": "Replay uses Gate4.1 offline weight 7.6551 for exact comparison; ResidualVectorEnvV42 logs measured sum(body_mass)*9.81=7.6551354 (relative diff 4.6e-5% in load pct; units are N).",
        "component_keys": KEYS,
        "datasets": {},
        "input_response_checks": {},
        "phase_gating_checks": {},
        "limitations": [
            "Existing baseline/model10 rows lack raw contact slot bitmasks; replay infers canonical sole-ground masks from contact presence and uses enforce_slot_stability=True (stable constant mask).",
            "model10 eval rows lack angvel/residual history/per-joint soft matrix: zero/proxy same as Gate4.1 offline; not acceptance evidence.",
            "Terminal checks use frozen baseline metrics.csv / model10 eval rows via terminal_checklist.evaluate_terminal_checks_from_rows; all pass.",
            "Old Gate2 reward comparison uses Gate4.1 offline old values (read-only) with safe_mask=true as in Gate4.1; not an env simulation.",
        ],
    }
    baseline_seqs = [G41.load_baseline(s, lh, dh) for s in (0, 1, 2)]
    model10_seqs = [G41.load_model10(s, dh) for s in (0, 1, 2)]
    baseline_rows = [list(csv.DictReader(open(G41.LM1B / f"runs/repro_nominal_seed{s}/metrics.csv"))) for s in (0, 1, 2)]
    model10_rows = [list(csv.DictReader(open(GATE3 / "runs/eval" / f"{SMOKE_ID}_seed{s}" / "rows.csv"))) for s in (0, 1, 2)]
    for label, seqs, rows_list in (
        ("baseline_adj6", baseline_seqs, baseline_rows),
        ("model10_smoke", model10_seqs, model10_rows),
    ):
        per_seed = []
        for seed, seq, rows in zip((0, 1, 2), seqs, rows_list):
            arr, phase_stats, chk, gate = replay_sequence(seq, rows)
            p = np.asarray(seq["phase_id"])
            bhold = p == NEW_REWARD.B_HOLD_ID
            new_stats = {}
            for k in KEYS:
                a = arr[k]
                new_stats[k] = {
                    "all_mean": float(a.mean()), "all_sum": float(a.sum()),
                    "b_hold_mean": float(a[bhold].mean()) if bhold.any() else None,
                }
            # Compare with Gate4.1 offline new stats for this seed
            g41_seed = g41["replay_old_vs_new"][label]["per_seed"][seed]
            diffs = {}
            maxdiff = 0.0
            for k in KEYS:
                if k not in g41_seed["new"]["all"]:
                    continue
                for ph in ("all", "b_hold"):
                    gv = g41_seed["new"][ph][k]["mean"]
                    if gv is None:
                        continue
                    nv = new_stats[k][f"{ph}_mean"]
                    d = abs(float(nv) - float(gv))
                    diffs[f"{k}.{ph}"] = d
                    maxdiff = max(maxdiff, d)
            per_seed.append({
                "seed": seed,
                "new": new_stats,
                "phase_stats_new": phase_stats,
                "gate_true_all": int(gate.sum()), "steps": int(len(gate)),
                "terminal_checks_pass": bool(all(chk.values())),
                "terminal_checks_failed": [k for k, v in chk.items() if not v],
                "gate41_offline_new_max_abs_diff": maxdiff,
                "gate41_offline_new_diffs": diffs,
                "old_gate41_stats": g41_seed["old"],
                "old_gate41_stats_note": "read from Gate4.1 offline validation JSON; old formula unchanged",
            })
        out["datasets"][label] = {"per_seed": per_seed}
    # phase gating checks using baseline seed0 response
    arr0, phase_stats0, chk0, gate0 = replay_sequence(baseline_seqs[0], baseline_rows[0])
    out["phase_gating_checks"] = {
        "load_non_bhold_all_zero": bool(abs(phase_stats0["init"]["load"]) < 1e-12 and abs(phase_stats0["A_transfer"]["load"]) < 1e-12 and abs(phase_stats0["A_hold"]["load"]) < 1e-12 and abs(phase_stats0["center"]["load"]) < 1e-12),
        "rolling_non_bhold_all_zero": bool(all(abs(phase_stats0[ph]["peak_roll10"]) < 1e-12 for ph in ("init", "A_transfer", "A_hold", "B_transfer", "B_return", "A_return", "center"))),
        "support_non_bhold_all_zero": bool(all(abs(phase_stats0[ph]["support_com"]) < 1e-12 for ph in ("init", "A_transfer", "A_hold", "B_transfer", "B_return", "A_return", "center"))),
        "return_non_return_phases_zero": bool(abs(phase_stats0["B_hold"]["return"]) < 1e-12 and abs(phase_stats0["A_hold"]["return"]) < 1e-12 and phase_stats0["center"]["return"] > 0.0),
        "peak_phase_weights_hold_only_in_phase_stats": bool(phase_stats0["B_hold"]["peak_single"] < 0.0),
    }
    # deterministic input-response checks (same row template; not physics)
    def set_bhold(seq, load_pct=None, right_z=None, right_slip=None):
        idx = [i for i, ph in enumerate(seq["phase_id"]) if ph == NEW_REWARD.B_HOLD_ID]
        if load_pct is not None:
            for i in idx:
                seq["right_fn"][i] = float(load_pct) * W / 100.0
        if right_z is not None:
            for i in idx:
                seq["right_min_z_mm"][i] = float(right_z)
        if right_slip is not None:
            for i in idx:
                seq["rslip_mm"][i] = float(right_slip)

    def run_resp(name, override, terminal_rows=None, **kw):
        arr, _, chk, gate = replay_sequence(baseline_seqs[0], terminal_rows or baseline_rows[0], override=override, **kw)
        p = np.asarray(baseline_seqs[0]["phase_id"])
        b = p == NEW_REWARD.B_HOLD_ID
        return {
            "gate_b_hold_true": int(gate[b].sum()),
            "load_mean_b": float(arr["load"][b].mean()),
            "roll_mean_b": float(arr["peak_roll10"][b].mean()),
            "peak_min_b": float(arr["peak_single"][b].min()),
            "slip_mean_b": float(arr["slip"][b].mean()),
            "support_mean_b": float(arr["support_com"][b].mean()),
            "return_max_all": float(arr["return"].max()),
            "terminal_pass": bool(all(chk.values())),
            "terminal_failed": [k for k, v in chk.items() if not v],
        }
    r15 = run_resp("15", lambda s: set_bhold(s, load_pct=15.0))
    r12 = run_resp("12", lambda s: set_bhold(s, load_pct=12.0))
    rhover = run_resp("hover", lambda s: set_bhold(s, load_pct=15.0, right_z=2.5))
    rslip = run_resp("slip49", lambda s: set_bhold(s, load_pct=15.0, right_slip=4.9))
    r_com = run_resp("com005", lambda s: [s["com_margin_left_mm"].__setitem__(i, 0.05) for i, ph in enumerate(s["phase_id"]) if ph == NEW_REWARD.B_HOLD_ID])
    # terminal fail: mutate final left_fn in terminal rows copy
    bad_rows = [dict(r) for r in baseline_rows[0]]
    bad_rows[-1]["left_fn"] = "0.2"
    # ensure replay seq final values don't change reward return dense? check terminal checks only
    r_badterm = run_resp("badterm", lambda s: None, terminal_rows=bad_rows)
    out["input_response_checks"] = {
        "load15": r15, "load12": r12, "hover25": rhover, "slip49": rslip,
        "com_margin_0p05mm": r_com, "unsafe_terminal_badrows": r_badterm,
        "checks": {
            "load15_gt_load12": bool(r15["load_mean_b"] > r12["load_mean_b"] + 0.5),
            "load12_roll_negative": bool(r12["roll_mean_b"] < r15["roll_mean_b"] - 0.2),
            "hover_gate_false_load_zero": bool(rhover["gate_b_hold_true"] == 0 and abs(rhover["load_mean_b"]) < 1e-12),
            "slip49_stronger_than_baseline": bool(rslip["slip_mean_b"] < r15["slip_mean_b"] - 0.5),
            "com_margin_collapses_support": bool(r_com["support_mean_b"] < r15["support_mean_b"] - 1.0),
            "unsafe_terminal_denies_bonus": bool((not r_badterm["terminal_pass"]) and r_badterm["return_max_all"] < r15["return_max_all"] + 1e-6),
        },
    }
    out["all_gate41_offline_new_match"] = bool(all(
        ps["gate41_offline_new_max_abs_diff"] < 1e-5
        for ds in out["datasets"].values() for ps in ds["per_seed"]
    ))
    out["all_input_response_checks"] = bool(all(out["input_response_checks"]["checks"].values()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("GATE42_REWARD_REPLAY_WRITTEN", OUT)
    print("gate41_match", out["all_gate41_offline_new_match"], "response_checks", out["all_input_response_checks"],
          "phase_checks", out["phase_gating_checks"])
    for k, v in out["input_response_checks"]["checks"].items():
        print(" ", k, v)
    for label, ds in out["datasets"].items():
        print(label, "maxdiff", max(ps["gate41_offline_new_max_abs_diff"] for ps in ds["per_seed"]),
              "gates", [ps["gate_true_all"] for ps in ds["per_seed"]],
              "term_pass", [ps["terminal_checks_pass"] for ps in ds["per_seed"]])


if __name__ == "__main__":
    main()
