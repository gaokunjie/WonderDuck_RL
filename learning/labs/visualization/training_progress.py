#!/usr/bin/env python3
"""Terminal live monitor for a WonderDuck rsl_rl training run.

Reads the TensorBoard event file (tfevents) of the newest run directory and
prints iteration progress, key scalar metrics, latest checkpoint and GPU state.
It is read-only: it never modifies the run directory or training state.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_LOGDIR = (
    PROJECT_ROOT / "wonderduck_rl" / "logs" / "rsl_rl" / "wonderduck_velocity"
)

KEY_SCALARS = [
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Policy/mean_std",
    "Loss/value",
    "Loss/learning_rate",
    "Perf/total_fps",
    "Episode_Termination/time_out",
    "Episode_Termination/fell_over",
    "Episode_Termination/nan_state",
    "Curriculum/action_rate_weight",
    "Curriculum/standing_envs",
    "Curriculum/head_pose_range",
]


def find_runs(logdir: Path) -> list[Path]:
    runs = []
    for d in logdir.iterdir() if logdir.exists() else []:
        if d.is_dir() and glob.glob(str(d / "events.out.tfevents.*")):
            runs.append(d)
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


def parse_agent_yaml(run_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    path = run_dir / "params" / "agent.yaml"
    if not path.exists():
        return out
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"^\s*(max_iterations|resume|load_run|load_checkpoint):\s*(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip().strip("'\"")
    return out


def start_iteration(run_dir: Path, cfg: dict[str, str]) -> int:
    """0-based first iteration of the current run (fresh=0, resume=k+1)."""
    if cfg.get("resume", "false").lower() != "true":
        return 0
    ckpt = cfg.get("load_checkpoint", "")
    m = re.search(r"model_(\d+)\.pt", ckpt)
    if m:
        return int(m.group(1)) + 1
    return 0


def latest_checkpoint(run_dir: Path) -> tuple[str, int, float] | None:
    best = None
    for f in run_dir.glob("model_*.pt"):
        try:
            step = int(f.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        mtime = f.stat().st_mtime
        if best is None or step > best[1]:
            best = (f.name, step, mtime)
    return best


def max_iteration_from_cfg(run_dir: Path, cfg: dict[str, str]) -> int | None:
    raw = cfg.get("max_iterations")
    if raw is None:
        return None
    try:
        return int(float(raw))
    except ValueError:
        return None


def gpu_lines() -> str:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        vals = [v.strip() for v in out.stdout.strip().split(",")]
        if len(vals) == 3:
            return f"GPU 显存 {vals[0]} / {vals[1]} MiB，利用率 {vals[2]}%"
    except Exception:
        pass
    return "GPU 状态不可用"


def render(run_dir: Path, logdir: Path) -> str:
    lines: list[str] = []
    cfg = parse_agent_yaml(run_dir)
    start = start_iteration(run_dir, cfg)
    max_it = max_iteration_from_cfg(run_dir, cfg)

    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = set(ea.Tags().get("scalars", []))

    def latest(tag: str):
        if tag not in tags:
            return None
        vals = ea.Scalars(tag)
        return vals[-1] if vals else None

    anchor = latest("Train/mean_reward") or latest("Loss/value")
    now_step = anchor.step if anchor else start

    done = max(0, now_step - start + 1)
    if max_it:
        pct = min(100.0, 100.0 * done / max_it)
        bar_len = 36
        filled = int(bar_len * pct / 100.0)
        bar = "#" * filled + "-" * (bar_len - filled)
        progress = (
            f"轮次 {done}/{max_it}  [{bar}] {pct:5.1f}%  "
            f"(it {start}..{now_step}, 最终 it={start + max_it - 1})"
        )
    else:
        progress = f"已到 it={now_step} (max_iterations 未知)"

    # ETA from first/last wall_time of a per-iteration scalar.
    eta = ""
    rate_tag = "Train/mean_reward" if "Train/mean_reward" in tags else "Loss/value"
    if rate_tag in tags and max_it:
        vals = ea.Scalars(rate_tag)
        if len(vals) >= 2 and vals[-1].wall_time > vals[0].wall_time:
            n = vals[-1].step - vals[0].step + 1
            dt = vals[-1].wall_time - vals[0].wall_time
            it_per_s = n / dt
            left = max_it - done
            if it_per_s > 0:
                eta_s = left / it_per_s
                eta = (
                    f"速度 {it_per_s * 3600:.1f} 轮/小时，"
                    f"已用时 {dt / 60:.1f} 分钟，"
                    f"预计剩余 {eta_s / 3600:.2f} 小时"
                )

    lines.append(" WonderDuck 训练实时进度（只读监控）")
    lines.append("=" * 78)
    lines.append(f"运行目录: {run_dir.name}")
    lines.append(
        "来源配置: "
        f"resume={cfg.get('resume', '?')} "
        f"load_checkpoint={cfg.get('load_checkpoint', '') or '-'} "
        f"max_iterations={cfg.get('max_iterations', '?')}"
    )
    lines.append(progress)
    if eta:
        lines.append(eta)
    lines.append(gpu_lines())
    lines.append("-" * 78)

    def fmt(v) -> str:
        if v is None:
            return "n/a"
        x = v.value
        if abs(x) >= 1e5 or (0 < abs(x) < 1e-3):
            return f"{x:.4e}"
        return f"{x:.4f}"

    # Two compact columns.
    for tag in KEY_SCALARS:
        lines.append(f"  {tag:<38} {fmt(latest(tag)):>14}")

    ckpt = latest_checkpoint(run_dir)
    lines.append("-" * 78)
    if ckpt:
        age = time.time() - ckpt[2]
        lines.append(
            f"最新 checkpoint: {ckpt[0]}  (写入于 {age / 60:.1f} 分钟前)"
        )
    else:
        lines.append("最新 checkpoint: 尚无")
    lines.append(f"日志目录: {logdir}")
    lines.append("按 Ctrl+C 退出监控（不会影响训练进程）")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logdir", type=Path, default=DEFAULT_LOGDIR)
    ap.add_argument("--run", type=str, default=None, help="指定 run 目录名（默认自动跟随最新）")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    def pick() -> Path | None:
        if args.run:
            p = args.logdir / args.run
            return p if p.exists() else None
        runs = find_runs(args.logdir)
        return runs[0] if runs else None

    if args.once:
        run = pick()
        if run is None:
            print(f"未找到包含 event 文件的 run 目录: {args.logdir}")
            return 1
        print(render(run, args.logdir))
        return 0

    while True:
        run = pick()
        if sys.stdout.isatty():
            print("\033[H\033[J", end="")
        if run is None:
            print(f"等待训练事件文件出现...\n日志目录: {args.logdir}")
        else:
            try:
                print(render(run, args.logdir), flush=True)
            except Exception as e:  # keep watcher alive while training writes
                print(f"读取失败（将重试）: {e}")
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
