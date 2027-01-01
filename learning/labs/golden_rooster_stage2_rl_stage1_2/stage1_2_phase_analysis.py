#!/usr/bin/env python3
"""Stage 1.2 independent offline phase-group analysis.

Reads either:
  * Stage1.2 rollout diagnostic NPZ dumps (per-sample fields; all stats available), or
  * historical Stage1 logs/metrics_step.csv (per-step env-mean aggregates; value/
    return/advantage are NOT available and are labeled UNAVAILABLE).

Outputs mean/std(population)/min/max/P50/P90/P95/P99 for:
  sample_count, reward_total, every reward_<component>, value_prediction,
  return_target, advantage (separately for every phase, including B_transfer and
  B_hold). Also computes Pearson r between reward_load and reward_support_com
  with an explicit descriptive-only / non-causal caveat.

No simulation/training/optimizer code is imported or executed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

UNAVAILABLE = "UNAVAILABLE"
PHASE_NAMES = (
    "init",
    "A_transfer",
    "A_hold",
    "B_transfer",
    "B_hold",
    "B_return",
    "A_hold2",
    "A_return",
    "center",
)
REWARD_COMPONENTS = (
    "load",
    "peak_single",
    "peak_roll10",
    "support_com",
    "posture",
    "angvel",
    "soft_margin",
    "slip",
    "torque_sat",
    "residual_smooth",
    "return",
)
PERCENTILES = (50, 90, 95, 99)
CORRELATION_CAVEAT = (
    "Pearson r is a descriptive association only and does NOT imply causation. "
    "reward_load and reward_support_com are both gated by contact_gate and are both functions of "
    "shared physical state (right foot load and left-support CoM margin); reward design/collinearity "
    "and common cause variables can produce near-perfect correlation without one causing the other."
)
# Frozen stage phase table (1-based control steps; episode length 780), as established in Stage1.1 audit.
PHASE_STEP_BOUNDS_1BASED = (
    (1, 25, "init"),
    (26, 125, "A_transfer"),
    (126, 140, "A_hold"),
    (141, 290, "B_transfer"),
    (291, 365, "B_hold"),
    (366, 565, "B_return"),
    (566, 580, "A_hold2"),
    (581, 730, "A_return"),
    (731, 780, "center"),
)
STAT_FIELDS = ("mean", "std", "min", "max", "p50", "p90", "p95", "p99")


def phase_for_episode_step(step: int) -> str | None:
    s = int(step)
    for lo, hi, name in PHASE_STEP_BOUNDS_1BASED:
        if lo <= s <= hi:
            return name
    return None


def compute_stats(values: Any, *, unavailable_reason: str = "no_samples") -> dict[str, Any]:
    """Compute stats; missing/empty/all-nonfinite values return UNAVAILABLE markers."""
    if values is None:
        return {
            "sample_count": 0, "finite_count": 0, "nonfinite_count": 0,
            "availability": f"UNAVAILABLE:{unavailable_reason}",
            "unavailable_reason": unavailable_reason,
            **{k: UNAVAILABLE for k in STAT_FIELDS},
        }
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n_total = int(arr.size)
    finite_mask = np.isfinite(arr)
    finite = arr[finite_mask]
    nonfinite = int(n_total - finite.size)
    if n_total == 0:
        return {
            "sample_count": 0, "finite_count": 0, "nonfinite_count": 0,
            "availability": f"UNAVAILABLE:{unavailable_reason}",
            "unavailable_reason": unavailable_reason,
            **{k: UNAVAILABLE for k in STAT_FIELDS},
        }
    if finite.size == 0:
        reason = "all_values_nonfinite" if unavailable_reason == "no_samples" else unavailable_reason
        return {
            "sample_count": n_total, "finite_count": 0, "nonfinite_count": nonfinite,
            "availability": f"UNAVAILABLE:{reason}",
            "unavailable_reason": reason,
            **{k: UNAVAILABLE for k in STAT_FIELDS},
        }
    p50, p90, p95, p99 = np.percentile(finite, PERCENTILES, method="linear")
    return {
        "sample_count": n_total,
        "finite_count": int(finite.size),
        "nonfinite_count": nonfinite,
        "availability": "AVAILABLE",
        "unavailable_reason": "",
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=0)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "p50": float(p50),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
    }


def _phase_labels_from_arrays(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    if "phase_name" in arrays:
        pn = np.asarray(arrays["phase_name"]).reshape(-1).astype(str)
        return pn
    if "phase_id" in arrays:
        pid = np.asarray(arrays["phase_id"]).reshape(-1).astype(np.int64)
        names = np.array(PHASE_NAMES, dtype=object)
        if pid.size and (pid.min() < 0 or pid.max() >= len(PHASE_NAMES)):
            raise ValueError("phase_id out of range for phase_names")
        return names[pid]
    raise KeyError("diagnostic dump has neither phase_name nor phase_id")


def analyze_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    phase_order: Sequence[str] = PHASE_NAMES,
    extra_metrics: Sequence[str] = ("reward_for_gae", "advantage_unnormalized"),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Analyze flattened sample arrays; returns (stats_rows, correlation_rows, summary)."""
    arrs = {k: np.asarray(v) for k, v in arrays.items()}
    if not arrs:
        raise ValueError("empty diagnostic arrays")
    shapes = {v.shape for v in arrs.values()}
    if len(shapes) != 1:
        raise ValueError(f"diagnostic arrays have differing shapes: {sorted(shapes)}")
    labels = _phase_labels_from_arrays(arrs)
    n = labels.size
    flat: dict[str, np.ndarray] = {}
    for k, v in arrs.items():
        if k in ("phase_name",):
            continue
        if v.size != n:
            raise ValueError(f"array {k} size {v.size} != samples {n}")
        flat[k] = v.reshape(-1)

    # Required metrics plus available extras; missing required metrics get UNAVAILABLE rows.
    required_metrics = ["reward_total"] + [f"reward_{c}" for c in REWARD_COMPONENTS] + [
        "value_prediction", "return_target", "advantage",
    ]
    metric_names = list(required_metrics)
    for em in extra_metrics:
        if em in flat and em not in metric_names:
            metric_names.append(em)

    stats_rows: list[dict[str, Any]] = []
    phases_present = list(phase_order)
    for p in sorted(set(labels.tolist())):
        if p not in phases_present:
            phases_present.append(p)

    def add_phase_rows(phase_name: str, mask: np.ndarray, phase_id: Any):
        count = int(mask.sum())
        for metric in metric_names:
            if metric not in flat:
                row = {
                    "phase": phase_name,
                    "phase_id": phase_id,
                    "metric": metric,
                    "sample_count": count,
                    "finite_count": 0,
                    "nonfinite_count": 0,
                    "availability": "UNAVAILABLE:field_missing_in_dump",
                    "unavailable_reason": "field_missing_in_dump",
                    **{k: UNAVAILABLE for k in STAT_FIELDS},
                    "sample_count_kind": "rollout_env_step_samples",
                }
            elif count == 0:
                row = {
                    "phase": phase_name,
                    "phase_id": phase_id,
                    "metric": metric,
                    "sample_count": 0,
                    "finite_count": 0,
                    "nonfinite_count": 0,
                    "availability": "UNAVAILABLE:no_samples",
                    "unavailable_reason": "no_samples",
                    **{k: UNAVAILABLE for k in STAT_FIELDS},
                    "sample_count_kind": "rollout_env_step_samples",
                }
            else:
                st = compute_stats(flat[metric][mask], unavailable_reason="field_unavailable")
                row = {
                    "phase": phase_name,
                    "phase_id": phase_id,
                    "metric": metric,
                    **st,
                    "sample_count_kind": "rollout_env_step_samples",
                }
            stats_rows.append(row)

    for idx, phase_name in enumerate(phases_present):
        mask = labels == phase_name
        if phase_name in PHASE_NAMES:
            pid = PHASE_NAMES.index(phase_name)
        elif phase_name == "ALL":
            pid = "ALL"
        else:
            pid = None
        add_phase_rows(phase_name, mask, pid)
    # ALL aggregate row set
    all_mask = np.ones(n, dtype=bool)
    add_phase_rows("ALL", all_mask, "ALL")

    # Correlations separately per phase (including B_transfer/B_hold separately).
    corr_rows: list[dict[str, Any]] = []
    for phase_name in list(phase_order) + ([] if "ALL" in phase_order else ["ALL"]):
        mask = all_mask if phase_name == "ALL" else (labels == phase_name)
        n_phase = int(mask.sum())
        row = {
            "phase": phase_name,
            "n_samples": n_phase,
            "n_finite_pairs": 0,
            "metric_a": "reward_load",
            "metric_b": "reward_support_com",
            "pearson_r": UNAVAILABLE,
            "availability": "",
            "unavailable_reason": "",
            "caveat": CORRELATION_CAVEAT,
        }
        if n_phase == 0:
            row["availability"] = "UNAVAILABLE:no_samples"
            row["unavailable_reason"] = "no_samples"
        elif "reward_load" not in flat or "reward_support_com" not in flat:
            row["availability"] = "UNAVAILABLE:field_missing_in_dump"
            row["unavailable_reason"] = "field_missing_in_dump"
        else:
            a = flat["reward_load"][mask].astype(np.float64)
            b = flat["reward_support_com"][mask].astype(np.float64)
            good = np.isfinite(a) & np.isfinite(b)
            row["n_finite_pairs"] = int(good.sum())
            if good.sum() < 2:
                row["availability"] = "UNAVAILABLE:fewer_than_2_finite_pairs"
                row["unavailable_reason"] = "fewer_than_2_finite_pairs"
            elif np.std(a[good]) <= 1e-15 or np.std(b[good]) <= 1e-15:
                row["availability"] = "UNAVAILABLE:zero_variance"
                row["unavailable_reason"] = "zero_variance"
            else:
                r = float(np.corrcoef(a[good], b[good])[0, 1])
                row["pearson_r"] = r
                row["availability"] = "AVAILABLE"
                row["unavailable_reason"] = ""
        corr_rows.append(row)

    summary = {
        "num_samples": int(n),
        "phases_present": sorted(set(labels.tolist())),
        "metrics_requested": required_metrics,
        "metrics_available": [m for m in metric_names if m in flat],
        "metrics_unavailable": [m for m in required_metrics if m not in flat],
        "correlation_caveat": CORRELATION_CAVEAT,
    }
    return stats_rows, corr_rows, summary


def load_npz_dump(paths: Sequence[Path | str]) -> dict[str, np.ndarray]:
    """Load and concatenate Stage1.2 rollout NPZ files (shapes must match)."""
    if not paths:
        raise ValueError("no NPZ files supplied")
    merged: dict[str, list[np.ndarray]] = {}
    for p in paths:
        with np.load(Path(p), allow_pickle=False) as z:
            for k in z.files:
                merged.setdefault(k, []).append(np.asarray(z[k]))
    out: dict[str, np.ndarray] = {}
    for k, parts in merged.items():
        # flatten sample axes; arrays are [num_steps, num_envs]
        flat_parts = [x.reshape(-1) for x in parts]
        if k == "phase_name":
            out[k] = np.concatenate(flat_parts).astype(str)
        else:
            out[k] = np.concatenate(flat_parts)
    return out


def write_csv(path: Path | str, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("cannot write empty CSV")
    fields = list(fieldnames) if fieldnames else list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def analyze_historical_step_csv(
    csv_path: Path | str,
    *,
    iteration: int = 13,
    num_envs: int = 64,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Analyze historical Stage1 metrics_step.csv (step-level env means only)."""
    rows = list(csv.DictReader(open(csv_path)))
    sel = [r for r in rows if int(r.get("iteration", -1)) == int(iteration)]
    if not sel:
        raise ValueError(f"no rows for iteration {iteration}")
    phases_data: dict[str, list[dict[str, str]]] = {p: [] for p in PHASE_NAMES}
    phase_map_ok = True
    phase_map_notes = []
    for r in sel:
        gstep = int(float(r["global_step"]))
        ep_len = r.get("episode_length_mean")
        ep_step = int(round(float(ep_len))) if ep_len not in (None, "") else gstep
        if ep_step != gstep:
            phase_map_ok = False
            phase_map_notes.append({"global_step": gstep, "episode_length_mean": ep_len})
            # Use episode step when available; historical iter13 has no resets so they match.
        ph = phase_for_episode_step(ep_step)
        if ph is None:
            raise ValueError(f"cannot map episode step {ep_step} to phase")
        phases_data[ph].append(r)
    required_metrics = ["reward_total"] + [f"reward_{c}" for c in REWARD_COMPONENTS] + [
        "value_prediction", "return_target", "advantage",
    ]
    stats_rows: list[dict[str, Any]] = []
    for phase_name in list(PHASE_NAMES) + ["ALL"]:
        rs = sel if phase_name == "ALL" else phases_data[phase_name]
        n_rows = len(rs)
        for metric in required_metrics:
            if metric in ("reward_total",) or metric.startswith("reward_"):
                col = f"{metric}_mean" if metric != "reward_total" else "reward_total_mean"
                # historical CSV columns: reward_total_mean, reward_<comp>_mean
                if metric.startswith("reward_"):
                    comp = metric[len("reward_"):]
                    col = f"reward_{comp}_mean"
                vals = [float(r[col]) for r in rs if col in r and r[col] not in ("", "nan")]
                if n_rows == 0:
                    row = {
                        "phase": phase_name, "phase_id": PHASE_NAMES.index(phase_name) if phase_name in PHASE_NAMES else "ALL",
                        "metric": metric, "sample_count": 0, "finite_count": 0, "nonfinite_count": 0,
                        "availability": "UNAVAILABLE:no_samples", "unavailable_reason": "no_samples",
                        **{k: UNAVAILABLE for k in STAT_FIELDS},
                        "sample_count_kind": "step_level_env_mean_rows_not_env_samples",
                    }
                elif len(vals) != n_rows:
                    row = {
                        "phase": phase_name, "phase_id": PHASE_NAMES.index(phase_name) if phase_name in PHASE_NAMES else "ALL",
                        "metric": metric, "sample_count": n_rows, "finite_count": len(vals), "nonfinite_count": n_rows - len(vals),
                        "availability": "UNAVAILABLE:column_missing_in_historical_csv",
                        "unavailable_reason": "column_missing_in_historical_csv",
                        **{k: UNAVAILABLE for k in STAT_FIELDS},
                        "sample_count_kind": "step_level_env_mean_rows_not_env_samples",
                    }
                else:
                    st = compute_stats(vals, unavailable_reason="no_samples")
                    row = {
                        "phase": phase_name,
                        "phase_id": PHASE_NAMES.index(phase_name) if phase_name in PHASE_NAMES else "ALL",
                        "metric": metric, **st,
                        "sample_count_kind": "step_level_env_mean_rows_not_env_samples",
                    }
                    row["env_steps_represented"] = n_rows * int(num_envs)
                stats_rows.append(row)
            else:
                stats_rows.append({
                    "phase": phase_name,
                    "phase_id": PHASE_NAMES.index(phase_name) if phase_name in PHASE_NAMES else "ALL",
                    "metric": metric,
                    "sample_count": n_rows,
                    "finite_count": 0,
                    "nonfinite_count": 0,
                    "availability": "UNAVAILABLE:rollout_storage_not_saved_in_stage1",
                    "unavailable_reason": "rollout_storage_not_saved_in_stage1",
                    **{k: UNAVAILABLE for k in STAT_FIELDS},
                    "sample_count_kind": "step_level_env_mean_rows_not_env_samples",
                })
    corr_rows: list[dict[str, Any]] = []
    for phase_name in list(PHASE_NAMES) + ["ALL"]:
        rs = sel if phase_name == "ALL" else phases_data[phase_name]
        n_rows = len(rs)
        a = [float(r["reward_load_mean"]) for r in rs if r.get("reward_load_mean") not in (None, "")]
        b = [float(r["reward_support_com_mean"]) for r in rs if r.get("reward_support_com_mean") not in (None, "")]
        row = {
            "phase": phase_name,
            "n_steps": n_rows,
            "n_env_steps_represented": n_rows * int(num_envs),
            "n_finite_pairs": len(a) if len(a) == len(b) else min(len(a), len(b)),
            "metric_a": "reward_load_mean",
            "metric_b": "reward_support_com_mean",
            "pearson_r_step_env_means": UNAVAILABLE,
            "availability": "",
            "unavailable_reason": "",
            "caveat": CORRELATION_CAVEAT,
        }
        if n_rows == 0:
            row["availability"] = "UNAVAILABLE:no_samples"
            row["unavailable_reason"] = "no_samples"
        elif len(a) != n_rows or len(b) != n_rows:
            row["availability"] = "UNAVAILABLE:column_missing"
            row["unavailable_reason"] = "column_missing"
        elif n_rows < 2:
            row["availability"] = "UNAVAILABLE:fewer_than_2_step_rows"
            row["unavailable_reason"] = "fewer_than_2_step_rows"
        elif np.std(a) <= 1e-15 or np.std(b) <= 1e-15:
            row["availability"] = "UNAVAILABLE:zero_variance"
            row["unavailable_reason"] = "zero_variance"
        else:
            row["pearson_r_step_env_means"] = float(np.corrcoef(a, b)[0, 1])
            row["availability"] = "AVAILABLE"
            row["unavailable_reason"] = ""
        corr_rows.append(row)
    summary = {
        "source_csv": str(csv_path),
        "iteration": int(iteration),
        "steps_in_iteration": len(sel),
        "phase_step_counts": {p: len(v) for p, v in phases_data.items()},
        "phase_map_exact_without_reset": bool(phase_map_ok),
        "phase_map_notes": phase_map_notes,
        "sample_count_kind": "step_level_env_mean_rows_not_env_samples",
        "value_return_advantage": "UNAVAILABLE:rollout_storage_not_saved_in_stage1",
        "correlation_caveat": CORRELATION_CAVEAT,
        "phase_step_bounds_1based": [
            {"low": lo, "high": hi, "phase": name} for lo, hi, name in PHASE_STEP_BOUNDS_1BASED
        ],
    }
    return stats_rows, corr_rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout-dir", default=None)
    ap.add_argument("--npz", nargs="*", default=None)
    ap.add_argument("--historical-step-csv", default=None)
    ap.add_argument("--historical-iteration", type=int, default=13)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-prefix", default="STAGE1_2_PHASE_GROUP")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.historical_step_csv:
        stats_rows, corr_rows, summary = analyze_historical_step_csv(
            args.historical_step_csv, iteration=args.historical_iteration, num_envs=args.num_envs
        )
        write_csv(out_dir / f"{args.out_prefix}_STATS.csv", stats_rows)
        write_csv(out_dir / f"{args.out_prefix}_CORRELATIONS.csv", corr_rows)
        (out_dir / f"{args.out_prefix}_SUMMARY.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False)
        )
        print("PHASE_ANALYSIS_HISTORICAL_DONE", len(stats_rows), len(corr_rows), summary["phase_step_counts"])
        return
    paths: list[Path] = []
    if args.npz:
        paths.extend(Path(x) for x in args.npz)
    elif args.rollout_dir:
        paths.extend(sorted(Path(args.rollout_dir).glob("rollout_samples_iter*.npz")))
    else:
        raise SystemExit("provide --rollout-dir/--npz or --historical-step-csv")
    if not paths:
        raise SystemExit("no rollout diagnostic NPZ files found")
    arrays = load_npz_dump(paths)
    stats_rows, corr_rows, summary = analyze_arrays(arrays)
    write_csv(out_dir / f"{args.out_prefix}_STATS.csv", stats_rows)
    write_csv(out_dir / f"{args.out_prefix}_CORRELATIONS.csv", corr_rows)
    summary["source_npz_files"] = [str(p) for p in paths]
    (out_dir / f"{args.out_prefix}_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    print("PHASE_ANALYSIS_DUMP_DONE", len(stats_rows), len(corr_rows), summary["num_samples"])


__all__ = [
    "UNAVAILABLE", "PHASE_NAMES", "REWARD_COMPONENTS", "PERCENTILES", "STAT_FIELDS",
    "CORRELATION_CAVEAT", "PHASE_STEP_BOUNDS_1BASED", "phase_for_episode_step", "compute_stats",
    "analyze_arrays", "load_npz_dump", "write_csv", "analyze_historical_step_csv",
]


if __name__ == "__main__":
    main()
