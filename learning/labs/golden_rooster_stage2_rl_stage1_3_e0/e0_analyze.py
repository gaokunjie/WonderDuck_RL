#!/usr/bin/env python3
"""E0 offline read-only analysis of iteration 1 diagnostics, deviation, and charts.

No simulation, training, or optimizer update is performed here. Reads E0 run
artifacts + historical Stage1 / Gate4.2C logs and writes CSV/JSON/PNG under
E0/analysis/.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
STAGE12 = LABS / "golden_rooster_stage2_rl_stage1_2"
for p in (str(HERE), str(STAGE12)):
    if p not in sys.path:
        sys.path.insert(0, p)
import stage1_2_phase_analysis as PA  # noqa: E402

STAGE1_RUN = LABS / "golden_rooster_stage2_rl_stage1/runs/stage1_64env_250it_seed2001_20261231_115110"
GATE42C_RUN = LABS / "golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811"

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
GRID = "#D9D9D9"
TEXT = "#222222"


def load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fnum(v: Any) -> float | None:
    try:
        x = float(v)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def style_axes(ax, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#777777")
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def make_charts(run_dir: Path, out_dir: Path, e0_rows: list[dict[str, str]], s1_rows: list[dict[str, str]],
                g42c_rows: list[dict[str, str]], mb_rows: list[dict[str, str]], z: np.lib.npyio.NpzFile,
                analysis: dict[str, Any]) -> list[str]:
    chart_dir = out_dir / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    charts: list[str] = []

    def take_first_iter(rows: list[dict[str, str]]) -> list[dict[str, str]]:
        sel = [r for r in rows if int(r.get("iteration", "1")) == 1]
        sel.sort(key=lambda r: int(float(r.get("global_step", 0))))
        return sel[:24]

    e0_steps = take_first_iter(e0_rows)
    s1_steps = take_first_iter(s1_rows)
    g_steps = take_first_iter(g42c_rows)
    steps = np.arange(1, len(e0_steps) + 1)

    # Figure 1: step-level differences vs Stage 1 for two metrics (small multiples, no dual axes).
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True)
    for ax, metric, ylabel in (
        (axes[0], "reward_total_mean", "reward_total_mean difference vs Stage 1"),
        (axes[1], "right_load_bw_mean", "right_load_bw_mean difference vs Stage 1"),
    ):
        s1v = np.array([fnum(r.get(metric)) or np.nan for r in s1_steps])
        gv = np.array([fnum(r.get(metric)) or np.nan for r in g_steps])
        ev = np.array([fnum(r.get(metric)) or np.nan for r in e0_steps])
        ax.axhline(0.0, color="#555555", linewidth=0.9)
        ax.plot(steps, gv - s1v, color=ORANGE, linewidth=2.0, marker="o", markersize=3.5,
                label="Gate4.2C smoke (stock) − Stage1")
        ax.plot(steps, ev - s1v, color=BLUE, linewidth=2.0, marker="s", markersize=3.5,
                label="E0 (diagnostics) − Stage1")
        # Direct end labels
        ax.annotate("Gate4.2C − Stage1", xy=(steps[-1], (gv - s1v)[-1]),
                    xytext=(4, 4), textcoords="offset points", color=ORANGE, fontsize=8)
        ax.annotate("E0 − Stage1", xy=(steps[-1], (ev - s1v)[-1]),
                    xytext=(4, -10), textcoords="offset points", color=BLUE, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=9, color=TEXT)
        style_axes(ax, grid_axis="y")
        if metric == "reward_total_mean":
            ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].set_xlabel("rollout step (iteration 1)", fontsize=9, color=TEXT)
    axes[0].set_title("Environment step-level differences vs historical Stage 1 (iteration 1)\n"
                      "Gate4.2C smoke = stock trainer with identical initial model/RNG/obs",
                      fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    p1 = chart_dir / "fig1_stepwise_deviation_vs_stage1.png"
    fig.savefig(p1, dpi=160, facecolor="white")
    plt.close(fig)
    charts.append(str(p1))

    # Figure 2: key telemetry relative deviation vs Stage 1 (grouped horizontal bars, log x).
    telemetry = analysis["telemetry_iter1"]
    keys = [
        "reward_total_mean", "approx_kl_mean", "approx_kl_max", "actor_grad_norm_preclip",
        "critic_grad_norm_preclip", "value_loss_mean", "policy_std_mean", "entropy_mean",
        "surrogate_loss_mean", "explained_variance", "learning_rate",
    ]
    labels = [k.replace("_", " ") for k in keys]
    g_vals = []
    e_vals = []
    for k in keys:
        s1 = telemetry["stage1"].get(k)
        g = telemetry["gate42c"].get(k)
        e = telemetry["e0"].get(k)
        if s1 is None or g is None or e is None or abs(s1) < 1e-15:
            g_vals.append(np.nan)
            e_vals.append(np.nan)
        else:
            g_vals.append(abs(g - s1) / abs(s1) * 100.0)
            e_vals.append(abs(e - s1) / abs(s1) * 100.0)
    y = np.arange(len(keys))
    h = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.barh(y + h / 2, g_vals, height=h, color=ORANGE, label="Gate4.2C smoke vs Stage1")
    ax.barh(y - h / 2, e_vals, height=h, color=BLUE, label="E0 vs Stage1")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("|relative difference vs Stage 1| (%) — log scale", fontsize=9, color=TEXT)
    ax.set_title("Iteration-1 telemetry deviation vs Stage 1: baseline cross-run vs E0",
                 fontsize=10, color=TEXT, loc="left")
    style_axes(ax, grid_axis="x")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for yi, gv, ev in zip(y, g_vals, e_vals):
        if np.isfinite(gv):
            ax.annotate(f"{gv:.4g}%", xy=(gv, yi + h / 2), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=7, color=TEXT)
        if np.isfinite(ev):
            ax.annotate(f"{ev:.4g}%", xy=(ev, yi - h / 2), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=7, color=TEXT)
    fig.tight_layout()
    p2 = chart_dir / "fig2_telemetry_iter1_deviation.png"
    fig.savefig(p2, dpi=160, facecolor="white")
    plt.close(fig)
    charts.append(str(p2))

    # Figure 3: per-minibatch iteration-1 metrics (3 small multiples, shared categorical x).
    epochs = [int(r["epoch"]) for r in mb_rows]
    mbs = [int(r["minibatch_index"]) for r in mb_rows]
    x = np.arange(len(mb_rows))
    xlabels = [f"e{e}m{m}" for e, m in zip(epochs, mbs)]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.8), sharex=True)
    panels = [
        ("value_loss", "value_loss", BLUE),
        ("critic_pre_clip_grad_norm", "critic pre-clip grad norm", VERMILLION),
        ("approximate_KL", "approximate_KL", GREEN),
    ]
    for ax, (col, ylabel, color) in zip(axes, panels):
        vals = np.array([fnum(r.get(col)) or np.nan for r in mb_rows])
        ax.plot(x, vals, color=color, linewidth=2.0, marker="o", markersize=4)
        imax = int(np.nanargmax(vals))
        ax.annotate(f"max {vals[imax]:.4g}", xy=(imax, vals[imax]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT)
        for b in (3.5, 7.5, 11.5, 15.5):
            ax.axvline(b, color=GRID, linewidth=0.8)
        ax.set_ylabel(ylabel, fontsize=9, color=TEXT)
        style_axes(ax, grid_axis="y")
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(xlabels, fontsize=7.5, rotation=45)
    axes[-1].set_xlabel("epoch / minibatch (e = epoch, m = minibatch index)", fontsize=9, color=TEXT)
    axes[0].set_title("E0 iteration 1: 20 PPO minibatch updates (epoch 0–4 × minibatch 0–3)",
                      fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    p3 = chart_dir / "fig3_iter1_minibatch_metrics.png"
    fig.savefig(p3, dpi=160, facecolor="white")
    plt.close(fig)
    charts.append(str(p3))

    # Figure 4: iteration-1 sample-level distributions (all 1536 samples are phase init).
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2))
    for ax, key, title in (
        (axes[0, 0], "reward_total", "sample reward_total (raw env reward)"),
        (axes[0, 1], "value_prediction", "value_prediction V(s_t)"),
        (axes[1, 0], "return_target", "return_target (post-GAE)"),
        (axes[1, 1], "advantage", "advantage (normalized)"),
    ):
        vals = np.asarray(z[key], dtype=np.float64).reshape(-1)
        vals = vals[np.isfinite(vals)]
        ax.hist(vals, bins=36, color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.4)
        ax.axvline(float(vals.mean()), color=VERMILLION, linewidth=1.6)
        p95, p99 = np.percentile(vals, [95, 99])
        ax.axvline(float(p95), color="#555555", linewidth=1.0, linestyle="--")
        ax.axvline(float(p99), color="#555555", linewidth=1.0, linestyle=":")
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        ax.text(0.02, 0.96, f"mean={vals.mean():.4g}\nP95={p95:.4g}\nP99={p99:.4g}\nmax={vals.max():.4g}",
                transform=ax.transAxes, va="top", ha="left", fontsize=7.5, color=TEXT)
        style_axes(ax, grid_axis="y")
    fig.suptitle("E0 iteration 1 sample-level diagnostics (N=1536, phase=init only)",
                 fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p4 = chart_dir / "fig4_iter1_sample_distributions.png"
    fig.savefig(p4, dpi=160, facecolor="white")
    plt.close(fig)
    charts.append(str(p4))

    # Figure 5: raw reward component means at iteration 1 (zero-centered bars).
    comps = ["reward_total"] + [f"reward_{c}" for c in PA.REWARD_COMPONENTS]
    means = [float(np.nanmean(np.asarray(z[c], dtype=np.float64))) for c in comps]
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    yy = np.arange(len(comps))
    colors = [BLUE if m >= 0 else VERMILLION for m in means]
    ax.barh(yy, means, color=colors, height=0.62)
    ax.axvline(0.0, color="#555555", linewidth=0.9)
    ax.set_yticks(yy)
    ax.set_yticklabels([c.replace("reward_", "r_") for c in comps], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("sample mean at iteration 1 (phase=init, N=1536)", fontsize=9, color=TEXT)
    ax.set_title("E0 iteration 1 raw reward components (reward_total + 11 v1 components)",
                 fontsize=10, color=TEXT, loc="left")
    style_axes(ax, grid_axis="x")
    for yi, m in zip(yy, means):
        xpos = m + (abs(max(means)) * 0.015 if m >= 0 else -abs(max(means)) * 0.015)
        ax.annotate(f"{m:.4g}", xy=(xpos, yi), xytext=(3 if m >= 0 else -3, 0),
                    textcoords="offset points", va="center", ha="left" if m >= 0 else "right",
                    fontsize=7, color=TEXT)
    fig.tight_layout()
    p5 = chart_dir / "fig5_iter1_reward_components.png"
    fig.savefig(p5, dpi=160, facecolor="white")
    plt.close(fig)
    charts.append(str(p5))
    return charts


def main() -> None:
    run_dir = Path((HERE / "analysis/e0_run_dir.txt").read_text().strip())
    out_dir = HERE / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    e0_tel = {int(r["iteration"]): r for r in load_csv(run_dir / "telemetry/metrics_telemetry_iteration.csv")}
    s1_tel = {int(r["iteration"]): r for r in load_csv(STAGE1_RUN / "telemetry/metrics_telemetry_iteration.csv")}
    g_tel = {int(r["iteration"]): r for r in load_csv(GATE42C_RUN / "telemetry/metrics_telemetry_iteration.csv")}

    # Phase-group stats on E0 rollout NPZ for iteration 1.
    npz_path = run_dir / "diagnostics/rollout/rollout_samples_iter0001.npz"
    with np.load(npz_path, allow_pickle=False) as zfile:
        z = {k: zfile[k] for k in zfile.files}
    arrays = PA.load_npz_dump([npz_path])
    stats_rows, corr_rows, phase_summary = PA.analyze_arrays(arrays)
    PA.write_csv(out_dir / "E0_PHASE_STATS_ITER1.csv", stats_rows)
    PA.write_csv(out_dir / "E0_PHASE_CORRELATIONS_ITER1.csv", corr_rows)
    phase_summary["source_npz_files"] = [str(npz_path)]
    phase_summary["note"] = "E0 run stopped at iteration 1; all 1536 samples are phase=init, episode_step 1-24."
    (out_dir / "E0_PHASE_SUMMARY_ITER1.json").write_text(json.dumps(phase_summary, indent=2, ensure_ascii=False))

    # Minibatch raw rows + key subset.
    mb_rows = load_csv(run_dir / "diagnostics/minibatch/ppo_minibatch_iter0001.csv")
    mb_key_cols = [
        "iteration", "epoch", "minibatch_index", "minibatch_phase_composition",
        "value_prediction_mean", "value_prediction_std", "value_prediction_min", "value_prediction_max",
        "return_target_mean", "return_target_std", "return_target_min", "return_target_max",
        "advantage_mean", "advantage_std", "advantage_min", "advantage_max",
        "value_loss", "critic_pre_clip_grad_norm", "critic_post_clip_grad_norm",
        "actor_pre_clip_grad_norm", "actor_post_clip_grad_norm", "approximate_KL",
        "learning_rate", "learning_rate_before_update", "adaptive_lr_action",
        "adaptive_lr_bounds_hit", "policy_std", "policy_std_min", "policy_std_max",
        "surrogate_loss", "entropy_mean", "unavailable_reasons",
    ]
    write_csv(out_dir / "E0_MINIBATCH_ITER1_KEY.csv",
              [{k: r.get(k, "") for k in mb_key_cols} for r in mb_rows])

    # Telemetry comparison table (three runs, iteration 1).
    key_fields = [
        "reward_total_mean", "critic_value_loss", "value_loss_mean", "value_loss_last_minibatch",
        "approx_kl_mean", "approx_kl_max", "actor_grad_norm_preclip", "critic_grad_norm_preclip",
        "actor_grad_norm_preclip_mean", "critic_grad_norm_preclip_mean",
        "policy_std_mean", "entropy_mean", "surrogate_loss_mean", "explained_variance",
        "learning_rate", "learning_rate_start",
        "actor_obs_normalizer_count", "critic_obs_normalizer_count",
        "reward_load_mean", "reward_support_com_mean", "reward_angvel_mean",
        "reward_slip_mean", "reward_residual_smooth_mean", "b_hold_env_steps_this_iter",
        "collect_time_s", "update_time_s",
        "actor_state_sha256", "critic_state_sha256", "optimizer_state_sha256",
    ]
    tel_rows: list[dict[str, Any]] = []
    telemetry_iter1: dict[str, dict[str, Any]] = {"stage1": {}, "gate42c": {}, "e0": {}}
    for f in key_fields:
        row = {"field": f}
        for src, d in (("stage1", s1_tel), ("gate42c", g_tel), ("e0", e0_tel)):
            val = d[1].get(f)
            row[src] = val
            fv = fnum(val)
            telemetry_iter1[src][f] = fv if fv is not None else val
        s1v = fnum(s1_tel[1].get(f))
        for src in ("gate42c", "e0"):
            sv = fnum((g_tel if src == "gate42c" else e0_tel)[1].get(f))
            if s1v is not None and sv is not None:
                row[f"{src}_minus_stage1"] = sv - s1v
                row[f"{src}_rel_diff"] = (sv - s1v) / abs(s1v) if abs(s1v) > 1e-15 else None
        tel_rows.append(row)
    write_csv(out_dir / "E0_DEVIATION_TELEMETRY_ITER1.csv", tel_rows)

    # Step-level first-iteration comparison: Stage1, Gate4.2C smoke, E0.
    e0_step = load_csv(run_dir / "logs/metrics_step.csv")
    s1_step = load_csv(STAGE1_RUN / "logs/metrics_step.csv")
    g_step = load_csv(GATE42C_RUN / "logs/metrics_step.csv")
    s1_it1 = [r for r in s1_step if int(r["iteration"]) == 1]
    g_it1 = [r for r in g_step if int(r["iteration"]) == 1]
    step_fields = [
        "reward_total_mean", "reward_load_mean", "reward_support_com_mean", "reward_angvel_mean",
        "reward_slip_mean", "reward_residual_smooth_mean", "right_load_bw_mean", "right_load_bw_max",
        "com_margin_mean", "com_margin_min", "torque_ratio_max", "slip_right_max",
    ]
    step_rows: list[dict[str, Any]] = []
    max_step1: dict[str, dict[str, float]] = {}
    for i in range(min(24, len(e0_step), len(s1_it1), len(g_it1))):
        row: dict[str, Any] = {"rollout_step": i + 1, "global_step": int(float(e0_step[i]["global_step"]))}
        for f in step_fields:
            e_val = fnum(e0_step[i].get(f))
            s_val = fnum(s1_it1[i].get(f))
            g_val = fnum(g_it1[i].get(f))
            row[f"stage1_{f}"] = s_val
            row[f"gate42c_{f}"] = g_val
            row[f"e0_{f}"] = e_val
            if s_val is not None and e_val is not None:
                row[f"e0_minus_stage1_{f}"] = e_val - s_val
            if s_val is not None and g_val is not None:
                row[f"gate42c_minus_stage1_{f}"] = g_val - s_val
        step_rows.append(row)
    write_csv(out_dir / "E0_DEVIATION_STEPWISE_ITER1.csv", step_rows)

    for f in ("right_load_bw_mean", "reward_total_mean", "reward_angvel_mean", "com_margin_mean"):
        s = np.array([fnum(r.get(f)) for r in s1_it1[:24]])
        g = np.array([fnum(r.get(f)) for r in g_it1[:24]])
        e = np.array([fnum(r.get(f)) for r in e0_step[:24]])
        max_step1[f] = {
            "step1_gate42c_minus_stage1": float(g[0] - s[0]),
            "step1_e0_minus_stage1": float(e[0] - s[0]),
            "step1_gate42c_minus_e0": float(g[0] - e[0]),
            "max_abs_gate42c_minus_stage1": float(np.max(np.abs(g - s))),
            "max_abs_e0_minus_stage1": float(np.max(np.abs(e - s))),
            "mean_abs_gate42c_minus_stage1": float(np.mean(np.abs(g - s))),
            "mean_abs_e0_minus_stage1": float(np.mean(np.abs(e - s))),
        }

    # Initial checkpoint / RNG / probe comparison.
    import torch
    import stage1_2_checkpoint as CKPT
    ckpts = {
        "e0": torch.load(run_dir / "checkpoints/model_0.pt", map_location="cpu", weights_only=False),
        "stage1": torch.load(STAGE1_RUN / "checkpoints/model_0.pt", map_location="cpu", weights_only=False),
        "gate42c": torch.load(GATE42C_RUN / "checkpoints/model_0.pt", map_location="cpu", weights_only=False),
    }

    def cmp_ckpt(a: Any, b: Any) -> dict[str, Any]:
        return {
            "actor_state_equal": CKPT.state_dicts_equal(a["actor_state_dict"], b["actor_state_dict"]),
            "critic_state_equal": CKPT.state_dicts_equal(a["critic_state_dict"], b["critic_state_dict"]),
            "optimizer_state_equal": CKPT.optimizer_state_dicts_equal(
                a["optimizer_state_dict"], b["optimizer_state_dict"]
            ),
            "probe_obs_actor_equal": torch.equal(a["probe_obs"]["actor"], b["probe_obs"]["actor"]),
            "probe_obs_critic_equal": torch.equal(a["probe_obs"]["critic"], b["probe_obs"]["critic"]),
            "probe_actor_output_max_abs_diff": float(
                (a["probe_actor_output"].float() - b["probe_actor_output"].float()).abs().max()
            ),
            "rng_state_equal": CKPT.rng_states_equal(a["rng_state"], b["rng_state"]),
        }

    initial_cmp = {
        "e0_vs_stage1": cmp_ckpt(ckpts["e0"], ckpts["stage1"]),
        "gate42c_vs_stage1": cmp_ckpt(ckpts["gate42c"], ckpts["stage1"]),
        "e0_vs_gate42c": cmp_ckpt(ckpts["e0"], ckpts["gate42c"]),
    }

    comp_iter1 = json.loads((run_dir / "diagnostics/historical_comparison/compare_iter0001.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    ca = json.loads((out_dir / "e0_checkpoint_audit.json").read_text())
    preflight = json.loads((out_dir / "e0_preflight.json").read_text())
    ev_before = json.loads((out_dir / "e0_evidence_before.json").read_text())
    ev_after = json.loads((out_dir / "e0_evidence_after.json").read_text())
    al = json.loads((run_dir / "adaptive_lr_history.json").read_text())

    mb_crit_pre = [fnum(r["critic_pre_clip_grad_norm"]) for r in mb_rows]
    mb_vloss = [fnum(r["value_loss"]) for r in mb_rows]
    mb_actor_pre = [fnum(r["actor_pre_clip_grad_norm"]) for r in mb_rows]
    mb_kl = [fnum(r["approximate_KL"]) for r in mb_rows]
    mb_lr = [fnum(r["learning_rate"]) for r in mb_rows]

    analysis = {
        "run_dir": str(run_dir),
        "summary": {
            "status": summary.get("status"),
            "stop_category": (summary.get("stop_payload") or {}).get("stop_category"),
            "completed_iterations": summary.get("completed_iterations"),
            "max_iterations": summary.get("max_iterations"),
            "hard_stop": summary.get("hard_stop"),
            "original_hard_stop": summary.get("original_hard_stop"),
            "diagnostic_abort": summary.get("diagnostic_abort"),
            "hard_stop_reasons": summary.get("hard_stop_reasons"),
            "ppo_update_calls": summary.get("ppo_update_calls"),
            "optimizer_step_calls": summary.get("optimizer_step_calls"),
            "total_time_s": summary.get("total_time_s"),
            "cpu_process_peak_rss_mb": summary.get("cpu_process_peak_rss_mb"),
            "gpu_peak_allocated_mib": summary.get("gpu_peak_allocated_mib"),
            "gpu_peak_reserved_mib": summary.get("gpu_peak_reserved_mib"),
            "historical_comparison_all_within_tolerance_iter1_12": summary.get(
                "historical_comparison_all_within_tolerance_iter1_12"
            ),
        },
        "preflight": preflight,
        "evidence_before_after": {
            "before_sha256": CKPT.sha_file(out_dir / "e0_evidence_before.json"),
            "after_sha256": CKPT.sha_file(out_dir / "e0_evidence_after.json"),
            "before_frozen_ok": ev_before.get("frozen_assets_all_ok"),
            "after_frozen_ok": ev_after.get("frozen_assets_all_ok"),
            "entries_checked_before": ev_before.get("manifest_file_entries_checked"),
            "entries_checked_after": ev_after.get("manifest_file_entries_checked"),
            "head_before": ev_before.get("head"),
            "head_after": ev_after.get("head"),
            "git_status_before": ev_before.get("git_status_porcelain"),
            "git_status_after": ev_after.get("git_status_porcelain"),
            "process_scan_after": ev_after.get("training_or_sim_process_scan"),
        },
        "initial_state_comparison": initial_cmp,
        "telemetry_iter1": telemetry_iter1,
        "telemetry_iter1_compare": comp_iter1,
        "stepwise_baseline_nondeterminism": max_step1,
        "minibatch_iter1": {
            "row_count": len(mb_rows),
            "value_loss_mean": float(np.mean(mb_vloss)),
            "value_loss_min": float(np.min(mb_vloss)),
            "value_loss_max": float(np.max(mb_vloss)),
            "critic_pre_clip_grad_norm_max": float(np.max(mb_crit_pre)),
            "critic_pre_clip_grad_norm_at_max_value_loss": mb_crit_pre[int(np.argmax(mb_vloss))],
            "actor_pre_clip_grad_norm_max": float(np.max(mb_actor_pre)),
            "approx_kl_mean": float(np.mean(mb_kl)),
            "approx_kl_max": float(np.max(mb_kl)),
            "learning_rate_final": float(mb_lr[-1]),
            "all_minibatches_phase_init_384": all(
                json.loads(r["minibatch_phase_composition"]).get("init") == 384
                and sum(json.loads(r["minibatch_phase_composition"]).values()) == 384
                for r in mb_rows
            ),
            "all_unavailable_reasons_empty": all(
                r["unavailable_reasons"] in ("{}", "") for r in mb_rows
            ),
        },
        "rollout_iter1": {
            "num_samples": int(arrays["env_id"].size),
            "phases": {str(k): int(v) for k, v in zip(*np.unique(arrays["phase_name"].astype(str), return_counts=True))},
            "episode_step_min": int(arrays["episode_step"].min()),
            "episode_step_max": int(arrays["episode_step"].max()),
            "done_count": int(arrays["done"].sum()),
            "timeout_count": int(arrays["timeout"].sum()),
            "safety_termination_count": int(arrays["safety_termination"].sum()),
            "reward_total_mean": float(np.mean(arrays["reward_total"])),
            "value_prediction_mean": float(np.mean(arrays["value_prediction"])),
            "return_target_mean": float(np.mean(arrays["return_target"])),
            "return_target_std": float(np.std(arrays["return_target"], ddof=0)),
            "return_target_p95": float(np.percentile(arrays["return_target"], 95)),
            "return_target_p99": float(np.percentile(arrays["return_target"], 99)),
            "return_target_max": float(np.max(arrays["return_target"])),
            "advantage_mean": float(np.mean(arrays["advantage"])),
            "advantage_std": float(np.std(arrays["advantage"], ddof=0)),
            "unavailable_fields": {},
        },
        "phase_summary_iter1": phase_summary,
        "correlations_iter1": corr_rows,
        "adaptive_lr_history": {
            "history_count": al.get("history_count"),
            "learning_rate_final": al.get("learning_rate_final"),
            "optimizer_param_group_lrs": al.get("optimizer_param_group_lrs"),
            "first": al.get("history", [None])[0],
            "last": al.get("history", [None])[-1],
            "increase_count": sum(1 for x in al.get("history", []) if x.get("action") == "increase"),
            "decrease_count": sum(1 for x in al.get("history", []) if x.get("action") == "decrease"),
            "unchanged_count": sum(1 for x in al.get("history", []) if x.get("action") == "unchanged"),
        },
        "checkpoint_audit": ca,
        "timing_resources": {
            "iteration_timing": load_csv(run_dir / "timing/iteration_timing.csv"),
            "stage_resources": load_csv(run_dir / "timing/stage_resources.csv"),
        },
        "charts": [],
    }

    # Build charts (needs z arrays; pass dict-like).
    class _Z:
        def __init__(self, d): self.d = d
        def __getitem__(self, k): return self.d[k]

    charts = make_charts(
        run_dir, out_dir,
        e0_step, s1_step, g_step, mb_rows, _Z(z), analysis,
    )
    analysis["charts"] = charts
    (out_dir / "E0_ANALYSIS_SUMMARY.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False))
    print("E0_ANALYSIS_DONE", {
        "run_dir": str(run_dir),
        "iterations": summary.get("completed_iterations"),
        "status": summary.get("status"),
        "phase_stats_rows": len(stats_rows),
        "corr_rows": len(corr_rows),
        "charts": [Path(c).name for c in charts],
        "e0_vs_stage1_step1_right_load": max_step1["right_load_bw_mean"]["step1_e0_minus_stage1"],
        "gate42c_vs_stage1_step1_right_load": max_step1["right_load_bw_mean"]["step1_gate42c_minus_stage1"],
    })


if __name__ == "__main__":
    main()
