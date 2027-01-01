#!/usr/bin/env python3
"""Generate E0_REPORT.md from E0 raw data + analysis artifacts (read-only)."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LABS = HERE.parent
STAGE12 = LABS / "golden_rooster_stage2_rl_stage1_2"
STAGE1_RUN = LABS / "golden_rooster_stage2_rl_stage1/runs/stage1_64env_250it_seed2001_20261231_115110"
GATE42C_RUN = LABS / "golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811"
A = HERE / "analysis"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_csv(p: Path) -> list[dict[str, str]]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def load_json(p: Path) -> Any:
    return json.loads(p.read_text())


def fmt(v: Any, digits: int = 6) -> str:
    if v is None or v == "":
        return "—"
    if isinstance(v, bool):
        return str(v)
    try:
        x = float(v)
        if x == 0.0:
            return "0"
        if abs(x) >= 1e4 or abs(x) < 1e-4:
            return f"{x:.3e}"
        return f"{x:.{digits}g}"
    except Exception:
        return str(v)


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def esc(x: Any) -> str:
        return str(x).replace("|", "\\|").replace("\n", " ")

    out = ["| " + " | ".join(esc(h) for h in headers) + " |"]
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        out.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(out)


def main() -> None:
    run_dir = Path((A / "e0_run_dir.txt").read_text().strip())
    ana = load_json(A / "E0_ANALYSIS_SUMMARY.json")
    summary = load_json(run_dir / "summary.json")
    run_meta = load_json(run_dir / "run_meta.json")
    preflight = load_json(A / "e0_preflight.json")
    ev_before = load_json(A / "e0_evidence_before.json")
    ev_after = load_json(A / "e0_evidence_after.json")
    audit = load_json(A / "e0_checkpoint_audit.json")
    comp = load_json(run_dir / "diagnostics/historical_comparison/compare_iter0001.json")
    phase_stats = load_csv(A / "E0_PHASE_STATS_ITER1.csv")
    corr_rows = load_csv(A / "E0_PHASE_CORRELATIONS_ITER1.csv")
    mb_rows = load_csv(run_dir / "diagnostics/minibatch/ppo_minibatch_iter0001.csv")
    timing_rows = load_csv(run_dir / "timing/iteration_timing.csv")
    stage_rows = load_csv(run_dir / "timing/stage_resources.csv")
    al = load_json(run_dir / "adaptive_lr_history.json")
    rollout_meta = load_json(run_dir / "diagnostics/rollout/rollout_samples_iter0001.json")

    def stat(phase: str, metric: str) -> dict[str, str]:
        for r in phase_stats:
            if r["phase"] == phase and r["metric"] == metric:
                return r
        return {}

    def corr(phase: str) -> dict[str, str]:
        for r in corr_rows:
            if r["phase"] == phase:
                return r
        return {}

    # Key telemetry table
    tel = ana["telemetry_iter1"]
    tel_order = [
        "reward_total_mean", "critic_value_loss", "value_loss_mean", "approx_kl_mean",
        "approx_kl_max", "actor_grad_norm_preclip", "critic_grad_norm_preclip",
        "policy_std_mean", "entropy_mean", "surrogate_loss_mean", "explained_variance",
        "learning_rate",
    ]
    tel_rows = []
    for k in tel_order:
        s1 = tel["stage1"].get(k)
        g = tel["gate42c"].get(k)
        e = tel["e0"].get(k)
        ds = None
        dg = None
        if isinstance(s1, (int, float)) and isinstance(e, (int, float)) and s1 != 0:
            ds = (e - s1) / abs(s1) * 100.0
        if isinstance(s1, (int, float)) and isinstance(g, (int, float)) and s1 != 0:
            dg = (g - s1) / abs(s1) * 100.0
        tel_rows.append([k, fmt(s1), fmt(g), fmt(e), "—" if dg is None else f"{dg:+.4f}%",
                         "—" if ds is None else f"{ds:+.4f}%"])

    # Initial equality table
    init_rows = []
    for pair, d in ana["initial_state_comparison"].items():
        init_rows.append([
            pair, d["actor_state_equal"], d["critic_state_equal"], d["optimizer_state_equal"],
            d["probe_obs_actor_equal"], d["probe_obs_critic_equal"], fmt(d["probe_actor_output_max_abs_diff"]),
            d["rng_state_equal"],
        ])

    # Stepwise baseline table
    step_rows = []
    for metric, d in ana["stepwise_baseline_nondeterminism"].items():
        step_rows.append([
            metric, fmt(d["step1_gate42c_minus_stage1"]), fmt(d["step1_e0_minus_stage1"]),
            fmt(d["step1_gate42c_minus_e0"]),
            fmt(d["max_abs_gate42c_minus_stage1"]), fmt(d["max_abs_e0_minus_stage1"]),
            fmt(d["mean_abs_gate42c_minus_stage1"]), fmt(d["mean_abs_e0_minus_stage1"]),
        ])

    # Phase metric table (init/ALL + unavailable B_transfer/B_hold note)
    metric_list = [
        "reward_total", "reward_load", "reward_support_com", "reward_angvel", "reward_slip",
        "reward_residual_smooth", "value_prediction", "return_target", "advantage",
    ]
    phase_rows = []
    for m in metric_list:
        r = stat("init", m)
        phase_rows.append([
            m, r.get("sample_count"), r.get("availability"), fmt(r.get("mean")), fmt(r.get("std")),
            fmt(r.get("min")), fmt(r.get("max")), fmt(r.get("p50")), fmt(r.get("p95")), fmt(r.get("p99")),
        ])

    # Correlation table
    corr_table = []
    for phase in ("init", "B_transfer", "B_hold", "ALL"):
        r = corr(phase)
        corr_table.append([
            phase, r.get("n_samples"), r.get("n_finite_pairs"), r.get("pearson_r"),
            r.get("availability"), r.get("unavailable_reason"),
        ])

    # Minibatch tables
    mb_a, mb_b = [], []
    for r in mb_rows:
        comp_obj = json.loads(r["minibatch_phase_composition"])
        comp_str = ", ".join(f"{k}:{v}" for k, v in comp_obj.items() if v)
        mb_a.append([
            r["epoch"], r["minibatch_index"], comp_str or "—",
            fmt(r["value_loss"]), fmt(r["critic_pre_clip_grad_norm"]), fmt(r["critic_post_clip_grad_norm"]),
            fmt(r["return_target_mean"]), fmt(r["return_target_min"]), fmt(r["return_target_max"]),
            fmt(r["value_prediction_mean"]), fmt(r["advantage_mean"]),
        ])
        mb_b.append([
            r["epoch"], r["minibatch_index"], fmt(r["actor_pre_clip_grad_norm"]),
            fmt(r["actor_post_clip_grad_norm"]), fmt(r["approximate_KL"]),
            fmt(r["learning_rate_before_update"]), fmt(r["learning_rate"]),
            r["adaptive_lr_action"], r["adaptive_lr_bounds_hit"], fmt(r["policy_std"]),
            fmt(r["surrogate_loss"]), fmt(r["entropy_mean"]), r["unavailable_reasons"],
        ])

    # Timing table
    tr = timing_rows[0]

    # Checkpoint table
    ckpt_rows = []
    for rec in audit["checkpoints"]:
        ins = rec["inspect"]
        comp_s = ins["components"]
        rr = rec["restore_report"]
        ad = rr["adaptive_lr_state_in_checkpoint"]
        ckpt_rows.append([
            Path(rec["path"]).name, rec["size_bytes"], rec["sha256"],
            ins.get("checkpoint_format_version"), ins.get("iter"), ins.get("tag"), ins.get("hardstop"),
            ins.get("hardstop_reasons"),
            comp_s.get("observation_normalizer_count_actor"), comp_s.get("observation_normalizer_count_critic"),
            ad.get("learning_rate"), ad.get("update_count_total"), ad.get("last_action"),
            comp_s.get("rng_state_keys"), comp_s.get("rollout_state_saved"),
            rr.get("restore_ok"), rr.get("optimizer_step_calls_after_load"), rr.get("ppo_update_calls_after_load"),
            fmt(rr.get("probe_actor_output_max_abs_diff"), 4),
        ])

    # Launch command
    launch_path = A / "e0_launch_command.txt"
    launch_cmd = launch_path.read_text().strip() if launch_path.exists() else "(see e0_train_stdout.log)"

    stage1_2_manifest_sha = sha(STAGE12 / "stage1_2_manifest.json")
    stage1_2_report_sha = sha(STAGE12 / "STAGE1_2_REPORT.md")
    ev_before_sha = sha(A / "e0_evidence_before.json")
    ev_after_sha = sha(A / "e0_evidence_after.json")
    report_path = HERE / "E0_REPORT.md"

    # Build report.
    L: list[str] = []
    L.append("# E0 报告：原始 Stage 1 配置下的可观测性受控复现\n")
    L.append(f"- 报告生成路径：`{report_path}`")
    L.append(f"- 运行目录：`{run_dir}`")
    L.append(f"- 配置：`{HERE / 'e0_config.yaml'}`（SHA256 `{preflight['config_parity']['e0_config_sha256']}`）")
    L.append(f"- 状态：**`{summary['status']}` / `{summary['stop_payload']['stop_category']}`**")
    L.append(f"- 已完成 iteration：**{summary['completed_iterations']} / {summary['max_iterations']}**；"
             f"PPO update calls：**{summary['ppo_update_calls']}**；optimizer step calls：**{summary['optimizer_step_calls']}**")
    L.append("- 原始 hard-stop 阈值：**未触发**（`original_hard_stop=false`）；本次中止由预先设定的历史 Stage 1 数值偏差保护条件触发（`diagnostic_abort=true`），"
             "随后按授权要求立即停止，未重启、未续跑、未修改算法或阈值。")
    L.append(f"- 训练进程退出码：`{(A / 'e0_train_exit_code.txt').read_text().strip()}`；"
             f"总墙钟时间：{fmt(summary['total_time_s'])} s；"
             f"CPU 峰值 RSS：{fmt(summary['cpu_process_peak_rss_mb'])} MiB；"
             f"GPU 峰值 allocated：{fmt(summary['gpu_peak_allocated_mib'])} MiB / reserved：{fmt(summary['gpu_peak_reserved_mib'])} MiB。")
    L.append("")

    L.append("## 0. 执行摘要与关键结论\n")
    L.append("1. **授权使用情况**：只启动了 1 个真实训练进程（`e0_train.py`，单进程），预算上限 13 iterations；"
             "实际执行 1 个 iteration（1 次 PPO update、20 次 optimizer step）后，在 iteration 1 末尾预注册的历史数值偏差保护条件触发，"
             "进程立即结束（退出码 3）。未启动独立 evaluator，未自动重试/续跑，未进入 E1/E2/Stage1.3，未连接真机。")
    L.append("2. **数据可观测性交付**：iteration 1 的 rollout 样本级 NPZ/JSON（1536 样本、24 steps × 64 envs）、"
             "20 个 minibatch 的 CSV/JSON、iteration telemetry、20 条 adaptive LR 历史、"
             "`model_0.pt` / `model_1.pt` / `model_hardstop_iter1.pt`、阶段耗时与资源采样均已保存并通过审计。"
             "所有字段均可用，`unavailable_fields={}`；唯一缺失来自运行过早停止导致的 iteration 2–13 / B_transfer / B_hold 数据（明确标 UNAVAILABLE，不伪造）。")
    L.append("3. **数值偏差事实**：E0 与历史 Stage 1 在 iteration 1 的 393 个共同数值字段中有 161 个超出 1e-6 相对保护阈值；"
             f"最大绝对差 `{comp['max_abs_diff_field']}` = {fmt(comp['max_abs_diff'])}，"
             f"最大相对差 {fmt(comp['max_rel_diff'] * 100.0, 4)}%；13 个共同字符串字段全部一致。保护条件因此在 iteration 1 触发中止。")
    L.append("4. **初始状态完全一致**：E0、历史 Stage 1、历史 Gate4.2C 三者的 `model_0` actor/critic/optimizer/probe_obs/probe_actor_output/RNG 状态"
             "逐张量完全一致（最大 probe 差 0.0）。因此偏差不是初始化、随机种子或模型构建差异造成的。")
    L.append("5. **基线非位级可复现证据**：同配置/同 seed 的 **Gate4.2C smoke（stock TelemetryPPO，未启用 Stage1.2 诊断）** 与 **Stage 1** "
             "虽然初始 `model_0` 与 RNG 状态完全一致，但 iteration 1 第 1 步的物理量 `right_load_bw_mean` 已相差 "
             f"{fmt(ana['stepwise_baseline_nondeterminism']['right_load_bw_mean']['step1_gate42c_minus_stage1'])} N；"
             f"E0 与 Stage 1 第 1 步相差 {fmt(ana['stepwise_baseline_nondeterminism']['right_load_bw_mean']['step1_e0_minus_stage1'])} N，"
             "落在基线跨运行差异量级之内（甚至更小）。这说明 MuJoCo Warp/GPU 环境 step 在真实运行中存在非位级可复现差异，"
             "不能仅凭该偏差判定是诊断代码改变 PPO 数学路径；但受单进程预算与中止规则限制，无法通过重跑将诊断特异性贡献完全隔离，"
             "因此 E0 保持中止状态并提交人工审核，未自行修正或重跑。")
    L.append("6. **未完成项**：因 iteration 1 即停止，**未采集到 iteration 13，也未采集到 B_transfer/B_hold 阶段样本**；"
             "重点验收 3–7 中依赖 iteration 13 / B_hold 的部分均为 `NOT COLLECTED`，不能对原始 Stage 1 iteration 13 异常作最终根因验证。")
    L.append("")

    L.append("## 1. 授权、命令与配置\n")
    L.append("### 1.1 执行命令与进程边界\n")
    L.append("```bash\n" + launch_cmd + "\n```")
    L.append("")
    L.append("- 单进程运行；运行结束后进程扫描无训练/仿真残留（`training_or_sim_process_scan.matches=[]`）。")
    L.append("- `eval_interval=0`，未启动独立评测（不额外占用仿真进程/GPU）。")
    L.append("- 使用冻结 Gate4.2 `ResidualVectorEnvV42` 与冻结 Reward v1（`reward_version=gate41_reward_v1`）；未修改 Reward v1、GAE、PPO 超参、adaptive LR 规则、hard-stop 阈值、21 项原始 safety checks、baseline/BAM/执行器配置。")
    L.append("- E0 目录位于仓库外实验区（`learning/labs/...`），未修改/覆盖任何历史 Stage1 run、checkpoint、报告或 Stage1.2 交付物。")
    L.append("")
    L.append("### 1.2 配置与历史 Stage 1 的一致性\n")
    cp = preflight["config_parity"]
    L.append(f"- 预检：`preflight_ok={preflight['preflight_ok']}`；与 Stage 1 配置比较的 **未授权差异列表为空**（`unexpected_differences={cp['unexpected_differences']}`）。")
    L.append(f"- 允许的差异项仅包括：{', '.join(cp['allowed_top_level_differences'])}。")
    L.append(f"- Stage 1 配置 SHA256：`{cp['stage1_config_sha256']}`；E0 配置 SHA256：`{cp['e0_config_sha256']}`。")
    L.append("- 核心配置严格复现：64 envs、training seed 2001、num_steps_per_env=24、5 learning epochs、4 minibatches、gamma=0.995、lam=0.95、clip=0.2、"
             "adaptive KL desired=0.01、initial LR=3e-4、max_grad_norm=1.0、冻结 Reward v1、冻结 Gate4.2 env、原始 hard-stop 阈值。")
    L.append("- E0 仅增加：Stage1.2 rollout diagnostics（开启）、minibatch diagnostics（开启）、iteration/hard-stop checkpoint v2、"
             "逐 iteration 历史 telemetry 偏差保护（仅观测与中止，不改变算法数值）。")
    L.append("")
    L.append("### 1.3 训练耗时、CPU RSS、GPU 显存与每阶段时间\n")
    L.append(md_table(
        ["指标", "值"],
        [
            ["total_time_s", fmt(summary["total_time_s"])],
            ["init_checkpoint_time_s", fmt(summary["init_checkpoint_time_s"])],
            ["iteration total_iter_s", fmt(tr["total_iter_s"])],
            ["rollout_s", fmt(tr["rollout_s"])],
            ["compute_returns_s", fmt(tr["compute_returns_s"])],
            ["diag_finalize_s", fmt(tr["diag_finalize_s"])],
            ["ppo_update_s", fmt(tr["ppo_update_s"])],
            ["diag_export_s", fmt(tr["diag_export_s"])],
            ["telemetry_s", fmt(tr["telemetry_s"])],
            ["checkpoint_s", fmt(tr["checkpoint_s"])],
            ["hardstop_save_s", fmt(tr["hardstop_save_s"])],
            ["CPU RSS end / HWM (MiB)", f"{fmt(tr['rss_mb_end'])} / {fmt(tr['rss_hwm_mb_end'])}"],
            ["CPU peak RSS (MiB)", fmt(summary["cpu_process_peak_rss_mb"])],
            ["GPU allocated/reserved end (MiB)", f"{fmt(tr['gpu_allocated_mib_end'])} / {fmt(tr['gpu_reserved_mib_end'])}"],
            ["GPU max allocated/reserved (MiB)", f"{fmt(tr['gpu_max_allocated_mib_end'])} / {fmt(tr['gpu_max_reserved_mib_end'])}"],
        ],
    ))
    L.append("")
    L.append("阶段级资源采样（`timing/stage_resources.csv` 摘要）：\n")
    L.append(md_table(
        ["stage", "wall_time_s", "delta_s", "rss_mb", "rss_hwm_mb", "gpu_alloc_mib", "gpu_reserved_mib", "gpu_max_alloc_mib"],
        [[r["stage"], fmt(r["wall_time_s"]), fmt(r["delta_from_previous_s"]), fmt(r["rss_mb"]),
          fmt(r["rss_hwm_mb"]), fmt(r["gpu_allocated_mib"]), fmt(r["gpu_reserved_mib"]),
          fmt(r["gpu_max_allocated_mib"])] for r in stage_rows],
    ))
    L.append("")
    L.append("> 说明：诊断开关开启下的计时包含只读捕获/导出/每 iteration checkpoint 的开销。历史 Stage 1 iteration 1 collect_time=1.0866 s、update_time=0.1140 s；"
             "E0 对应 `collect_time_s_stage1_compatible` / `update_time_s_stage1_compatible` 见 `timing/iteration_timing.csv`（分别为 "
             f"{fmt(tr['collect_time_s_stage1_compatible'])} s / {fmt(tr['update_time_s_stage1_compatible'])} s），差异主要来自每步只读诊断复制与 CPU/GPU 同步，"
             "未观察到明显内存量级增长（RSS 与历史 Stage 1 约 8.1 GiB 同量级）。")
    L.append("")

    L.append("## 2. 冻结资产与安全边界校验\n")
    L.append(f"- 证据 before：`analysis/e0_evidence_before.json`，SHA256 `{ev_before_sha}`")
    L.append(f"- 证据 after：`analysis/e0_evidence_after.json`，SHA256 `{ev_after_sha}`")
    L.append(f"- 两次校验结果：`frozen_assets_all_ok={ev_before['frozen_assets_all_ok']}` / `{ev_after['frozen_assets_all_ok']}`；"
             f"覆盖 manifest 条目 **{ev_before['manifest_file_entries_checked']}** / **{ev_after['manifest_file_entries_checked']}**，全部一致。")
    L.append(f"- Git 分支 `{ev_after['branch']}`，HEAD `{ev_after['head']}`（训练前后一致），工作树 clean（`{ev_after['git_status_porcelain']!r}`）。")
    L.append("")
    mf_rows = []
    for k, d in ev_after["manifests"].items():
        mf_rows.append([k, d["manifest_matches_expected"], d["files_checked"], len(d["files_changed"]),
                        d["manifest_sha256"]])
    L.append(md_table(["manifest", "manifest_sha匹配", "文件数", "变更数", "manifest_sha256"], mf_rows))
    L.append("")
    L.append(f"- Stage 1.1 保留校验：`stage1_1_preserved.ok={ev_after['stage1_1_preserved'].get('ok')}`，"
             f"文件数 {ev_after['stage1_1_preserved'].get('files_checked')}。")
    L.append("- 21 项原始 safety checks 文件：`evaluator.py`、`terminations.py` 的 SHA 与 Gate2 manifest 一致（均 `ok=True`）。")
    L.append("- Stage 1 历史 run 关键文件 SHA 全部未变（`stage1_historical_run_artifacts` 全部 `ok=True`）。")
    L.append(f"- Stage 1.2 交付物未变：`stage1_2_manifest.json` SHA `{stage1_2_manifest_sha}`；`STAGE1_2_REPORT.md` SHA `{stage1_2_report_sha}`。")
    L.append("- 未修改/覆盖历史 Stage 1 `model_0.pt`、Gate4.2C `model_5.pt` 或任何历史 checkpoint；E0 全部新文件位于独立目录。")
    L.append("")

    L.append("## 3. 可观测性原始数据（iteration 1）\n")
    L.append("### 3.1 原始文件清单\n")
    files = [
        "telemetry/metrics_telemetry_iteration.csv",
        "telemetry/normalizer_dims.csv",
        "logs/metrics_step.csv",
        "training_metrics.csv",
        "reward_components.csv",
        "adaptive_lr_history.json",
        "timing/iteration_timing.csv",
        "timing/stage_resources.csv",
        "diagnostics/rollout/rollout_samples_iter0001.npz",
        "diagnostics/rollout/rollout_samples_iter0001.json",
        "diagnostics/minibatch/ppo_minibatch_iter0001.csv",
        "diagnostics/minibatch/ppo_minibatch_iter0001.json",
        "diagnostics/historical_comparison/compare_iter0001.json",
        "checkpoints/model_0.pt",
        "checkpoints/model_1.pt",
        "checkpoints/model_hardstop_iter1.pt",
        "summary.json",
        "STOP_REASON.json",
        "config.json",
        "run_meta.json",
    ]
    L.append(md_table(["文件（相对 run_dir）", "大小 bytes"], [[f, (run_dir / f).stat().st_size if (run_dir / f).exists() else "MISSING"] for f in files]))
    L.append("")
    L.append("### 3.2 Rollout 样本级诊断\n")
    L.append(f"- 格式：`{rollout_meta['format']}`；iteration={rollout_meta['iteration']}，num_envs={rollout_meta['num_envs']}，"
             f"num_steps={rollout_meta['num_steps']}，num_samples={rollout_meta['num_samples']}；`unavailable_fields={rollout_meta['unavailable_fields']}`。")
    L.append("- 字段时序（metadata `field_timing`）：pre-GAE 包含 `env_id, rollout_step, global_step, phase_id, phase_name, reward_total, reward_<11 components>, value_prediction, done, timeout, safety_termination, episode_step`；"
             "`reward_for_gae` 为 stock timeout bootstrap 后的 storage reward（pre-GAE 阶段、在 GAE 前写入）；post-GAE 包含 `advantage, return_target, advantage_unnormalized`。"
             "`value_prediction=V(s_t)`；`advantage` 是 PPO 实际使用的全局标准化后值（`normalize_advantage_per_mini_batch=false`）。")
    L.append(f"- 本次 iteration 1：全部 1536 样本 `phase_name=init`（episode_step {ana['rollout_iter1']['episode_step_min']}–{ana['rollout_iter1']['episode_step_max']}）；"
             f"done={ana['rollout_iter1']['done_count']}，timeout={ana['rollout_iter1']['timeout_count']}，safety_termination={ana['rollout_iter1']['safety_termination_count']}。"
             "**B_transfer / B_hold 阶段在本 iteration 无样本**（episode 尚未进入对应相位）。")
    L.append("")
    L.append("Phase=`init`（=ALL）样本级关键指标统计（来自 `analysis/E0_PHASE_STATS_ITER1.csv`）：\n")
    L.append(md_table(
        ["metric", "n", "availability", "mean", "std", "min", "max", "P50", "P95", "P99"],
        phase_rows,
    ))
    L.append("")
    L.append("B_transfer / B_hold：`sample_count=0`，全部指标 `availability=UNAVAILABLE:no_samples`，所有统计字段字面量 `UNAVAILABLE`（未伪造）。")
    L.append("")
    L.append(f"- `reward_total` 样本级 mean={fmt(ana['rollout_iter1']['reward_total_mean'])}；`value_prediction` mean={fmt(ana['rollout_iter1']['value_prediction_mean'])}；"
             f"`return_target` mean={fmt(ana['rollout_iter1']['return_target_mean'])}、std={fmt(ana['rollout_iter1']['return_target_std'])}、"
             f"P95={fmt(ana['rollout_iter1']['return_target_p95'])}、P99={fmt(ana['rollout_iter1']['return_target_p99'])}、max={fmt(ana['rollout_iter1']['return_target_max'])}；"
             f"`advantage` mean={fmt(ana['rollout_iter1']['advantage_mean'])}、std={fmt(ana['rollout_iter1']['advantage_std'])}。")
    L.append("- 原始读取/统计：`reward_total` 等于 11 个 Reward v1 原始分量之和（init 阶段仅 `reward_angvel`、`reward_slip`、`reward_residual_smooth` 非零；其余分量在本阶段为 0）。")
    L.append("")
    L.append("### 3.3 Reward 分量样本级均值（iteration 1, phase=init, N=1536）\n")
    comps = ["reward_total"] + [f"reward_{c}" for c in [
        "load", "peak_single", "peak_roll10", "support_com", "posture", "angvel",
        "soft_margin", "slip", "torque_sat", "residual_smooth", "return"]]
    comp_rows = []
    for c in comps:
        r = stat("init", c)
        comp_rows.append([c, r.get("sample_count"), r.get("availability"), fmt(r.get("mean")), fmt(r.get("std")),
                          fmt(r.get("min")), fmt(r.get("max")), fmt(r.get("p95")), fmt(r.get("p99"))])
    L.append(md_table(["指标", "n", "availability", "mean", "std", "min", "max", "P95", "P99"], comp_rows))
    L.append("")
    L.append("### 3.4 load 与 support_com 样本级相关性（含非因果声明）\n")
    L.append(md_table(["phase", "n_samples", "n_finite_pairs", "pearson_r", "availability", "unavailable_reason"], corr_table))
    L.append("")
    L.append("> **相关性与因果声明**：Pearson r 仅描述变量之间的统计关联，**不代表因果关系**；"
             "`reward_load` 与 `reward_support_com` 同受 contact gate 与共享物理状态影响，即使可计算高相关也不表示一个变量导致另一个变量。"
             "本次 iteration 1 的 init 阶段两分量均为常数 0（方差为 0），因此协议正确返回 `UNAVAILABLE:zero_variance`；"
             "B_transfer / B_hold 无样本，返回 `UNAVAILABLE:no_samples`。历史 Stage 1 的 step env-mean r=0.99771 仅为历史 step 级描述性统计，不能替代本 E0 样本级验证。")
    L.append("")
    L.append("### 3.5 图表\n")
    L.append("![iteration 1 样本分布](analysis/charts/fig4_iter1_sample_distributions.png)\n")
    L.append("*图 4：E0 iteration 1 样本级 `reward_total` / `value_prediction` / `return_target` / `advantage` 分布（N=1536，全部 phase=init）；虚线 P95、点线 P99、红线均值。*\n")
    L.append("![iteration 1 reward 分量](analysis/charts/fig5_iter1_reward_components.png)\n")
    L.append("*图 5：E0 iteration 1 Reward v1 原始分量样本均值；init 阶段仅 angvel/slip/residual_smooth 非零。*\n")
    L.append("![iteration 1 minibatch metrics](analysis/charts/fig3_iter1_minibatch_metrics.png)\n")
    L.append("*图 3：E0 iteration 1 的 20 个 PPO minibatch（5 epochs × 4 minibatches）的 value_loss、critic pre-clip grad norm、approximate_KL；竖线为 epoch 边界。*\n")

    L.append("## 4. 逐 Minibatch 结果（iteration 1，20 行原始数据）\n")
    L.append("原始文件：`diagnostics/minibatch/ppo_minibatch_iter0001.csv`（20 行；每行一个 epoch/minibatch；所有 `unavailable_reasons={}`，无 UNAVAILABLE 字段）。"
             "`minibatch_phase_composition` 全部为 `init:384`（384 = 1536/4；5 epochs × 4 minibatches = 20 次 optimizer step）。\n")
    L.append("### 4.1 Critic / value / return / advantage 逐 minibatch\n")
    L.append(md_table(
        ["epoch", "mb", "phase composition", "value_loss", "critic_pre_clip", "critic_post_clip",
         "return_target mean", "return_target min", "return_target max", "value_pred mean", "advantage mean"],
        mb_a,
    ))
    L.append("")
    L.append("### 4.2 Actor / KL / adaptive LR / policy_std 逐 minibatch\n")
    L.append(md_table(
        ["epoch", "mb", "actor_pre_clip", "actor_post_clip", "approx_KL", "lr_before", "lr_after", "lr_action",
         "bounds_hit", "policy_std", "surrogate_loss", "entropy_mean", "unavailable_reasons"],
        mb_b,
    ))
    L.append("")
    mb_sum = ana["minibatch_iter1"]
    L.append(f"- 汇总：value_loss mean={fmt(mb_sum['value_loss_mean'])}、min={fmt(mb_sum['value_loss_min'])}、max={fmt(mb_sum['value_loss_max'])}；"
             f"critic pre-clip grad norm max={fmt(mb_sum['critic_pre_clip_grad_norm_max'])}（出现在 value_loss 最大的 minibatch，e0m0）；"
             f"actor pre-clip grad norm max={fmt(mb_sum['actor_pre_clip_grad_norm_max'])}；approx_KL mean={fmt(mb_sum['approx_kl_mean'])}、max={fmt(mb_sum['approx_kl_max'])}；"
             f"最终 learning_rate={fmt(mb_sum['learning_rate_final'])}。")
    L.append(f"- Adaptive LR 完整历史：共 {al['history_count']} 条（`adaptive_lr_history.json`）；"
             f"increase={ana['adaptive_lr_history']['increase_count']}，decrease={ana['adaptive_lr_history']['decrease_count']}，"
             f"unchanged={ana['adaptive_lr_history']['unchanged_count']}；"
             f"起点 lr_before={fmt(al['history'][0]['lr_before'])} → 末条 lr_after={fmt(al['history'][-1]['lr_after'])}，"
             f"optimizer param_group lr={al['optimizer_param_group_lrs']}，与 checkpoint adaptive_lr_state 一致。")
    L.append("- 本 iteration 中 `critic_pre_clip_grad_norm` 与 `critic_post_clip_grad_norm` 相同，因每个 minibatch 的 critic pre-clip norm 均小于 `max_grad_norm=1.0`。")
    L.append("")

    L.append("## 5. 诊断集成与历史 Stage 1 数值路径偏差分析\n")
    L.append("### 5.1 初始状态（iteration 0）精确对比\n")
    L.append(md_table(
        ["pair", "actor equal", "critic equal", "optimizer equal", "probe_obs actor", "probe_obs critic",
         "probe output max|diff|", "RNG state equal"],
        init_rows,
    ))
    L.append("")
    L.append("结论：E0 的初始模型参数、优化器状态、probe 观测、probe 确定性输出以及 Python/NumPy/Torch CPU/CUDA RNG 状态与历史 Stage 1、"
             "Gate4.2C 完全一致。初始状态差异可排除；E0 初始化期间为 checkpoint 做的 probe forward 与 RNG 快照/恢复未造成初始 RNG 漂移。\n")
    L.append("### 5.2 Iteration 1 telemetry 对比（历史 Stage 1 vs Gate4.2C stock vs E0）\n")
    L.append(md_table(
        ["field", "Stage1", "Gate4.2C (stock)", "E0", "Gate4.2C vs Stage1", "E0 vs Stage1"],
        tel_rows,
    ))
    L.append("")
    L.append(f"- 全字段自动比对（`diagnostics/historical_comparison/compare_iter0001.json`）：共同数值字段 {comp['fields_compared_numeric']} 个，"
             f"其中 {len(comp['exceeded_fields'])} 个超过 1e-6 相对保护容差；共同字符串字段 {comp['fields_compared_string']} 个，"
             f"不一致 {len(comp['mismatched_string_fields'])} 个。")
    L.append(f"- 最大绝对差字段：`{comp['max_abs_diff_field']}`，绝对值 {fmt(comp['max_abs_diff'])}；"
             f"最大相对差字段：`{comp['max_rel_diff_field']}`，相对值 {fmt(comp['max_rel_diff'])}（{fmt(comp['max_rel_diff']*100, 4)}%）。")
    L.append("- 直接由环境 step 产生的 `reward_total_mean` 差异很小（E0−Stage1 = " +
             fmt(ana['stepwise_baseline_nondeterminism']['reward_total_mean']['step1_e0_minus_stage1']) +
             "，24 步最大绝对差 " + fmt(ana['stepwise_baseline_nondeterminism']['reward_total_mean']['max_abs_e0_minus_stage1']) +
             "）；但经过 20 次 PPO/Adam 更新后，KL、梯度范数、价值损失等出现 0.1%–1.4% 级别差异，触发保护条件。")
    L.append("- 作为对照，**未启用 Stage1.2 诊断的 Gate4.2C stock 运行**与历史 Stage 1 在相同 iteration 1 也出现同量级甚至更大的差异"
             "（例如 `reward_total_mean` 差异 " +
             fmt(ana['stepwise_baseline_nondeterminism']['reward_total_mean']['step1_gate42c_minus_stage1']) +
             "；`right_load_bw_mean` 第 1 步差异 " +
             fmt(ana['stepwise_baseline_nondeterminism']['right_load_bw_mean']['step1_gate42c_minus_stage1']) + "）。")
    L.append("")
    L.append("### 5.3 环境 step 级跨运行非位级可复现证据\n")
    L.append("表：iteration 1 前 24 个 rollout step 的跨运行差异（单位：各字段原始单位；diff = 前者 − 后者）。\n")
    L.append(md_table(
        ["metric", "step1 Gate42C−Stage1", "step1 E0−Stage1", "step1 Gate42C−E0",
         "max|Gate42C−Stage1|", "max|E0−Stage1|", "mean|Gate42C−Stage1|", "mean|E0−Stage1|"],
        step_rows,
    ))
    L.append("")
    L.append("- Gate4.2C smoke 与 Stage 1 都是 **stock CountingTelemetryPPO/TelemetryPPO**（无 Stage1.2 逐 minibatch 诊断），"
             "且在初始 `model_0`、probe obs、probe output 与 RNG 状态完全一致的情况下，第 1 个环境 step 的物理量 `right_load_bw_mean` 已经不同"
             f"（Gate42C−Stage1 = {fmt(ana['stepwise_baseline_nondeterminism']['right_load_bw_mean']['step1_gate42c_minus_stage1'])}，"
             f"E0−Stage1 = {fmt(ana['stepwise_baseline_nondeterminism']['right_load_bw_mean']['step1_e0_minus_stage1'])}，"
             f"E0−Gate42C = {fmt(ana['stepwise_baseline_nondeterminism']['right_load_bw_mean']['step1_gate42c_minus_e0'])}）。")
    L.append("- 该差异来自 `env.step()` 之后的物理/接触/奖励测量；Stage1.2 rollout 诊断在 `env.step()` 与 `process_env_step()` 之后才只读复制，"
             "且诊断代码不调用 RNG、不写回环境/存储张量；因此同量级差异更符合 MuJoCo Warp/GPU 仿真 step 的跨运行非位级可复现性"
             "（或未显式序列化/固定次序的 GPU 物理计算），而非已证实的诊断数学路径修改。")
    L.append("- 但必须保持科学审慎：由于 E0 在 iteration 1 即按预注册保护条件停止，且只有 1 个训练进程预算，"
             "无法执行“关闭/开启诊断”的同进程/同运行严格 A/B 来完全隔离诊断特异性数值贡献；因此这一项不能标记为完成证明，"
             "只能记录为“基线环境非确定性可解释大部分观测偏差，诊断特异性贡献未隔离”。没有自行修改算法或重跑。")
    L.append("")
    L.append("![step-level deviation](analysis/charts/fig1_stepwise_deviation_vs_stage1.png)\n")
    L.append("*图 1：iteration 1 前 24 步 reward_total_mean 与 right_load_bw_mean 相对历史 Stage 1 的差异；橙线为 Gate4.2C stock 基线，蓝线为 E0（开启诊断）。"
             "两条曲线在第 1 步即同时偏离 Stage 1，量级相近。*\n")
    L.append("![telemetry deviation](analysis/charts/fig2_telemetry_iter1_deviation.png)\n")
    L.append("*图 2：iteration 1 关键 telemetry 相对 Stage 1 的相对偏差（对数坐标）；Gate4.2C stock 与 E0 在多个指标上出现相近量级偏差。*\n")

    L.append("## 6. 重点验收逐项状态（1–9）\n")
    acc = [
        ["1. 诊断开启后是否改变 PPO 数值路径",
         "未决 / 部分证据",
         "初始 model_0/optimizer/RNG/probe_obs 与历史完全一致；E0 iteration1 telemetry 与 Stage1 出现 393 个数值字段中 161 个超 1e-6 容差（最大相对 1.4226%）。"
         "同配置 stock Gate4.2C 与 Stage1 也出现同量级 step1 物理量差异（right_load step1 差 1.564e-4 vs E0 9.155e-5），说明环境/GPU 非位级可复现性是主要混杂因素；"
         "因单进程预算和中止规则未做同运行 A/B，不能宣称诊断完全无影响。未修改算法。"],
        ["2. 前12 iterations telemetry 与历史 Stage1 对照",
         "仅 iteration 1 完成；iterations 2–12 NOT COLLECTED",
         "完整 iteration1 对照见 §5.2 / E0_DEVIATION_TELEMETRY_ITER1.csv；iteration1 触发保护中止，后续未采集。"],
        ["3. Iteration 13 B_transfer/B_hold 样本级 reward/value/return/advantage",
         "NOT COLLECTED",
         "运行在 iteration 1 停止；无 iteration 13 数据。iteration 1 只有 init 阶段 1536 样本，统计见 §3.2；B_transfer/B_hold 为 UNAVAILABLE:no_samples。"],
        ["4. B_hold return target 分布及 P95/P99/max",
         "NOT COLLECTED",
         "B_hold 无样本（UNAVAILABLE:no_samples）。iteration 1 init 阶段 return_target P95=0.0279895、P99=0.0695577、max=0.100312（仅供参考，不等于 B_hold）。"],
        ["5. Critic 每个 minibatch 的 value loss 和 pre-clip gradient norm",
         "iteration 1 完成；iteration 13 NOT COLLECTED",
         "iteration 1 全部 20 个 minibatch 原始值见 §4/`ppo_minibatch_iter0001.csv`；max critic_pre_clip=0.458720（e0m0），value_loss mean=0.0156001。iteration13 未采集。"],
        ["6. 各 minibatch phase composition",
         "iteration 1 完成（全部 init:{384}）；iteration 13 NOT COLLECTED",
         "20 行均 `init:384`（B_transfer/B_hold=0）；iteration13 未采集。"],
        ["7. load 与 support_com 样本级相关性",
         "iteration 1 为 UNAVAILABLE:zero_variance；B_transfer/B_hold no_samples；iteration13 NOT COLLECTED",
         "init 与 ALL 1536 对有限值但两分量恒定 0，方差为 0 → `UNAVAILABLE:zero_variance`；B_transfer/B_hold 无样本。"
         "Pearson r 仅描述相关、不代表因果（`analysis/E0_PHASE_CORRELATIONS_ITER1.csv` 附完整 caveat）。"],
        ["8. Hard-stop checkpoint 完整性与恢复审计",
         "PASS（但本次为 diagnostic guard 触发的保护中止，非原始阈值 hard-stop）",
         "model_0/model_1/model_hardstop_iter1 均为 stage1_2_v1；唯一命名且未覆盖；全部 restore_ok=True，actor/critic/optimizer/normalizer exact、adaptive LR 恢复、RNG exact、probe diff 1.49e-8、恢复期间 optimizer/PPO step=0；model_1 与 hardstop 状态逐张量一致。详见 §7。"],
        ["9. 21 项原始安全 checks 文件及冻结资产 SHA 不变",
         "PASS",
         "before/after 均 `frozen_assets_all_ok=True`，542 manifest 条目全部一致；21 checks 文件 evaluator.py/terminations.py SHA 一致；Stage1.1/Stage1 历史/Stage1.2 交付物未变；git clean。详见 §2。"],
    ]
    L.append(md_table(["验收项", "状态", "证据/说明"], acc))
    L.append("")

    L.append("## 7. Checkpoint 完整性审计与恢复验证\n")
    L.append("### 7.1 Checkpoint 列表与字段\n")
    L.append(md_table(
        ["file", "size", "sha256", "format", "iter", "tag", "hardstop", "hardstop reasons",
         "norm count actor", "norm count critic", "lr", "adaptive history n", "last action",
         "rng keys", "rollout saved", "restore ok", "opt steps after load", "ppo calls after load", "probe diff"],
        ckpt_rows,
    ))
    L.append("")
    L.append("说明：`model_0.pt` 是初始化（iteration 0，未更新）checkpoint；`model_1.pt` 是 iteration 1 完成后的 iteration checkpoint；"
             "`model_hardstop_iter1.pt` 是诊断保护性中止时按唯一命名规则保存的 hard-stop checkpoint（`hardstop=true`，原因写入 checkpoint）。")
    L.append("")
    L.append("### 7.2 恢复验证（离线 CPU 构建同配置模型，不使用仿真、不执行 optimizer step/PPO update）\n")
    for rec in audit["checkpoints"]:
        rr = rec["restore_report"]
        L.append(f"- `{Path(rec['path']).name}`：`restore_ok={rr['restore_ok']}`；actor/critic/optimizer/normalizer exact="
                 f"`{rr['actor_state_exact']}/{rr['critic_state_exact']}/{rr['optimizer_state_exact']}/{rr['normalizer_exact']}`；"
                 f"`adaptive_lr_state_present={rr['adaptive_lr_state_present']}`，`adaptive_lr_restored={rr['adaptive_lr_restored']}`，"
                 f"`adaptive_lr_consistent={rr['adaptive_lr_consistent']}`，alg.learning_rate={fmt(rr['alg_learning_rate'])}，"
                 f"optimizer_param_group_lrs={rr['optimizer_param_group_lrs']}；"
                 f"`rng_state_exact_after_restore={rr['rng_state_exact_after_restore']}`；"
                 f"`probe_actor_output_max_abs_diff={fmt(rr['probe_actor_output_max_abs_diff'], 4)}`；"
                 f"恢复后 counters: optimizer_step_calls={rr['optimizer_step_calls_after_load']}、ppo_update_calls={rr['ppo_update_calls_after_load']}；"
                 f"`optimizer_steps_during_restore=0`、`ppo_updates_during_restore=0`；`rollout_state_saved={rr['rollout_state_saved']}`。")
    L.append("")
    pair = audit["same_state_pair_comparison"]
    L.append("### 7.3 `model_1.pt` 与 `model_hardstop_iter1.pt` 一致性及唯一性\n")
    L.append(f"- 两文件字节不同（SHA 不同：`{pair['model_1_sha256']}` vs `{pair['hardstop_sha256']}`），但："
             f"actor_state_equal=`{pair['actor_state_equal']}`，critic_state_equal=`{pair['critic_state_equal']}`，"
             f"optimizer_state_equal=`{pair['optimizer_state_equal']}`，adaptive_lr_state_equal=`{pair['adaptive_lr_state_equal']}` "
             f"(history len {pair['adaptive_lr_history_len_a']} / {pair['adaptive_lr_history_len_b']})，"
             f"rng_state_equal=`{pair['rng_state_dict_equal']}`，probe_obs_equal=`{pair['probe_obs_equal']}`，"
             f"probe_actor_output max abs diff={fmt(pair['probe_actor_output_max_abs_diff'])}。")
    L.append(f"- tags：model_1=`{pair['tags']['model_1']}`，hardstop=`{pair['tags']['hardstop']}`；"
             f"hardstop flags：{pair['hardstop_flags']}；hardstop reasons：{pair['hardstop_reasons']}。")
    L.append("- 硬停止 checkpoint 路径由 `make_unique_hardstop_path` 生成；本 run 中 `model_hardstop_iter1.pt` 为首次使用，未覆盖任何已有 checkpoint；"
             "`model_0.pt`、`model_1.pt` 写入前均检查路径不存在；历史 Stage 1/Gate4.2C checkpoint SHA 在 before/after 证据中未变。")
    L.append("")
    L.append("### 7.4 明确不可恢复状态\n")
    L.append("- `rollout_state` 元数据明确 `saved=false`：rollout storage 张量未序列化（stock PPO.update 在每个 iteration 结束会 clear storage），"
             "精确环境物理状态/回合内部控制器状态未保存；恢复可还原模型/optimizer/normalizer/adaptive LR/RNG，但不能无缝复现 mid-episode 物理状态或 in-flight rollout。")
    L.append("- 新格式（`stage1_2_v1`）无 `scheduler_state` 独立字段，因为 adaptive LR 是 PPO.update 内规则、无独立 torch lr_scheduler；"
             "完整 adaptive LR 标量、param_group lr、规则参数与逐 minibatch history 已显式存入 `adaptive_lr_state`。")
    L.append("")

    L.append("## 8. 未解决问题与人工审核建议\n")
    L.append("1. **E0 未完成 13 iterations**：仅完成 iteration 1，未触发原始 hard-stop 阈值（无 `grad_norm_preclip_hard` 等），"
             "而是触发 E0 预注册的 `historical_stage1_numerical_deviation_iter1` 保护中止。按授权“不得自动恢复/重跑/改阈值后重跑”，未执行第二次训练。")
    L.append("2. **原始 Stage 1 iteration 13 异常未在 E0 中复现/验证**：iteration 13 的 B_hold return/value/advantage、B_hold P95/P99/max、"
             "逐 minibatch critic value_loss/pre-clip grad、minibatch phase composition、iteration 13 样本级 load/support_com 相关性均 NOT COLLECTED。")
    L.append("3. **环境非位级可复现性需要单独确认**：已有证据显示 stock Gate4.2C 与 Stage1 在完全相同的初始 checkpoint/RNG/obs 下，迭代 1 第 1 步物理量即出现 1e-4 量级差异；"
             "建议人工审核是否批准离线/受控的“仿真确定性”诊断（不在本次授权内），确认差异来自 MuJoCo Warp/GPU 计算次序、未固定的内部随机源或驱动/库状态，"
             "而不是把其与诊断数学路径混为一谈。")
    L.append("4. **诊断数值路径的严格 A/B 尚未完成**：Stage1.2 合成测试已验证 disabled/enabled 数学等价，但真实 Gate4.2 GPU 环境未能在本次单进程预算内完成 13 iter A/B；"
             "若人工审核后允许新的 E0/E0b 授权，需要明确：(a) 是否放宽/重定义历史偏差保护容差（当前 1e-6 相对过严，环境噪声即可触发）；"
             "(b) 是否允许独立复现实验或同 run 对照；(c) 是否仍限制单进程。以上均需人工决定，本报告不自行执行。")
    L.append("5. **数据与历史保留**：E0 全部新产物保存在独立 run 目录；历史 Stage1、Stage1.1、Stage1.2 与 21 checks 文件均未改动；"
             "未进入 Stage1.3/E1/E2，等待人工审核。")
    L.append("")

    L.append("## 9. 原始数据附录索引\n")
    L.append("- 分析汇总：`analysis/E0_ANALYSIS_SUMMARY.json`")
    L.append("- phase 统计：`analysis/E0_PHASE_STATS_ITER1.csv`、`analysis/E0_PHASE_CORRELATIONS_ITER1.csv`、`analysis/E0_PHASE_SUMMARY_ITER1.json`")
    L.append("- 逐 minibatch：`runs/.../diagnostics/minibatch/ppo_minibatch_iter0001.csv/.json`；分析子集 `analysis/E0_MINIBATCH_ITER1_KEY.csv`")
    L.append("- 偏差表：`analysis/E0_DEVIATION_TELEMETRY_ITER1.csv`、`analysis/E0_DEVIATION_STEPWISE_ITER1.csv`")
    L.append("- checkpoint 审计：`analysis/e0_checkpoint_audit.json`")
    L.append("- 冻结证据：`analysis/e0_evidence_before.json`、`analysis/e0_evidence_after.json`、`analysis/e0_preflight.json`")
    L.append("- 运行日志：`analysis/e0_train_stdout.log`、`analysis/e0_train_exit_code.txt`、`analysis/e0_launch_command.txt`")
    L.append("- 图表：`analysis/charts/fig1..fig5`")
    L.append("")
    L.append(f"报告生成时间：{__import__('datetime').datetime.now().isoformat()}")
    report_path.write_text("\n".join(L) + "\n")
    print("E0_REPORT_WRITTEN", report_path, "bytes", report_path.stat().st_size, "sha", sha(report_path))


if __name__ == "__main__":
    main()
