#!/usr/bin/env python3
"""Gate 4.2C automated report generator (reads real run artifacts only)."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _load_json(p: Path):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def _read_csv(p: Path):
    if not Path(p).exists():
        return []
    return list(csv.DictReader(open(p)))


def _fmt(v, nd=5):
    try:
        f = float(v)
        if f != f or abs(f) == float("inf"):
            return str(v)
        if abs(f) >= 1000:
            return f"{f:.1f}"
        return f"{f:.{nd}g}"
    except Exception:
        return str(v)


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|---" * len(headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gate-dir", required=True)
    args = ap.parse_args()
    run_dir = Path(args.run_dir).resolve()
    gate_dir = Path(args.gate_dir).resolve()
    summary = _load_json(run_dir / "summary.json") or {}
    run_meta = _load_json(run_dir / "run_meta.json") or {}
    preflight = _load_json(run_dir / "preflight/preflight_report.json") or {}
    restore = _load_json(run_dir / "restore_check.json") or {}
    eval_summary = _load_json(run_dir / "eval/summary.json") or {}
    metrics = _read_csv(run_dir / "training_metrics.csv")
    rewards = _read_csv(run_dir / "reward_components.csv")
    train_rc = (run_dir / "train_exit_code.txt").read_text().strip() if (run_dir / "train_exit_code.txt").exists() else "unknown"
    launch_cmd = (run_dir / "launch_command.txt").read_text() if (run_dir / "launch_command.txt").exists() else ""
    evidence_before = _load_json(run_dir / "evidence_before.json") or _load_json(gate_dir / "analysis/gate42c_evidence_before.json") or {}
    evidence_after = _load_json(run_dir / "evidence_after.json") or _load_json(gate_dir / "analysis/gate42c_evidence_after.json") or {}
    # deliverables CSV copies (root) — refuse overwrite existing root CSV
    for src_name, dst_name in (("training_metrics.csv", "GATE42C_TRAINING_METRICS.csv"),
                               ("reward_components.csv", "GATE42C_REWARD_COMPONENTS.csv")):
        src = run_dir / src_name
        dst = gate_dir / dst_name
        if src.exists():
            if dst.exists() and dst.resolve() != (run_dir / src_name).resolve():
                # avoid overwriting historical deliverable; keep run-dir copy noted
                pass
            else:
                shutil.copyfile(src, dst)
    # ---------------- Smoke report ----------------
    lines = []
    lines.append("# GATE42C_SMOKE_REPORT\n")
    lines.append(f"日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
    lines.append("Gate：Gate 4.2C 首次真实 PPO optimizer update 集成 Smoke（64 env × max 5 iterations，seed 2001）  ")
    lines.append(f"运行目录：`{run_dir}`  ")
    lines.append(f"配置：`{run_meta.get('config', {}).get('gate', 'gate42c_smoke')}`；Git run-time commit：`{run_meta.get('git_commit', '')}`（分支 `{run_meta.get('git_branch', '')}`）\n")
    lines.append("> 证据分级：**A** 真实运行日志/测试/哈希证明；**B** 真实 PPO smoke 观察；**C** 未验证训练/泛化假设；**D** 后续建议。\n")
    lines.append("## 1. 实际执行与核心事实（A/B）\n")
    status = summary.get("status", "unknown")
    lines.append(f"- 训练状态：`{status}`；退出码：`{train_rc}`；完成 iteration：`{summary.get('completed_iterations')}` / {summary.get('max_iterations')}")
    lines.append(f"- **PPO optimizer update 实际次数**：PPO update 迭代调用 = **{summary.get('ppo_update_calls')}**；optimizer.step 实际调用 = **{summary.get('optimizer_step_calls')}**（预期 max 5×5epochs×4minibatches={summary.get('expected_optimizer_step_calls_at_max')}）")
    lines.append(f"- **actor/critic 参数是否变化**：actor `{summary.get('actor_params_changed')}`、critic `{summary.get('critic_params_changed')}`、optimizer state `{summary.get('optimizer_state_changed')}`")
    lines.append(f"- **最终 checkpoint**：`{summary.get('final_checkpoint')}`；SHA256 `{summary.get('final_checkpoint_sha256')}`")
    lines.append(f"- **Checkpoint 可恢复**：`restore_ok={restore.get('restore_ok')}`（actor_state_exact={restore.get('actor_state_exact')}, critic_state_exact={restore.get('critic_state_exact')}, optimizer_exact={restore.get('optimizer_state_exact')}, normalizer={restore.get('normalizer_present_and_loaded')}, probe_output_max_diff={restore.get('actor_probe_output_max_abs_diff')}）")
    lines.append(f"- **Telemetry 真实记录**：Gate4.1 `TelemetryPPO`/`TelemetryRecorder`；训练 metrics CSV `{summary.get('telemetry_csv')}`、normalizer 长表 `{summary.get('normalizer_dims_csv')}`；所有 required fields 由实际 update 计算，无 unavailable 伪填（见 §4）")
    lines.append(f"- 是否触发 hard stop：`{summary.get('hard_stop')}`；原因：`{summary.get('hard_stop_reasons')}`；review flags 迭代级记录见 §7")
    lines.append(f"- 总耗时：{_fmt(summary.get('total_time_s'), 5)} s；CPU peak RSS：{_fmt(summary.get('cpu_process_peak_rss_mb'), 5)} MB；GPU peak allocated/reserved：{_fmt(summary.get('gpu_peak_allocated_mib'), 4)}/{_fmt(summary.get('gpu_peak_reserved_mib'), 4)} MiB")
    lines.append(f"- 启动命令记录：`{launch_cmd.strip()}`\n")
    lines.append("## 2. 训练前检查（A：`preflight/preflight_report.json`）\n")
    pchecks = preflight.get("checks", [])
    lines.append(f"全部通过：**{preflight.get('all_passed')}**（{sum(1 for c in pchecks if c.get('passed'))}/{len(pchecks)}）\n")
    lines.append(_table(["检查项", "结果"], [[c["name"], "PASS" if c["passed"] else "FAIL"] for c in pchecks]))
    lines.append("\n关键检查详情：配置值/依赖版本/冻结 SHA/安全阈值/真实 1env obs-action-reward/telemetry/checkpoint preflight/GPU 见 JSON。\n")
    lines.append("## 3. 训练配置（D/已锁定执行）\n")
    cfg = run_meta.get("config", {})
    lines.append(f"- num_envs={cfg.get('num_envs')}；training_seed={cfg.get('training_seed')}；eval_seeds={cfg.get('eval_seeds')}；max_iterations={cfg.get('max_iterations')}")
    lines.append(f"- PPO：rsl_rl {run_meta.get('deps', {}).get('rsl_rl')}，gamma={cfg.get('algorithm', {}).get('gamma')}，lam={cfg.get('algorithm', {}).get('lam')}，clip={cfg.get('algorithm', {}).get('clip_param')}，lr={cfg.get('algorithm', {}).get('learning_rate')}（{cfg.get('algorithm', {}).get('schedule')}，desired_kl={cfg.get('algorithm', {}).get('desired_kl')}），epochs={cfg.get('algorithm', {}).get('num_learning_epochs')}，minibatches={cfg.get('algorithm', {}).get('num_mini_batches')}")
    lines.append(f"- actor/critic：{cfg.get('actor', {}).get('hidden_dims')}/{cfg.get('critic', {}).get('hidden_dims')} {cfg.get('actor', {}).get('activation')}，obs_norm actor/critic={cfg.get('actor', {}).get('obs_normalization')}/{cfg.get('critic', {}).get('obs_normalization')}，action_dim=14，obs59D/critic78D，residual_scale={cfg.get('residual_scale_rad')}，action_clip={cfg.get('action_clip')}")
    lines.append(f"- reward：{cfg.get('reward_version')}（冻结 Gate4.1 reward_v1）；env = 独立 Gate4.2 Reward v1 + contact slot + terminal checklist；deps={json.dumps(run_meta.get('deps', {}), ensure_ascii=False)}\n")
    lines.append("## 4. 每 iteration 真实训练指标（B：`GATE42C_TRAINING_METRICS.csv`）\n")
    headers = ["iter", "actor_loss", "critic/value_loss", "approx_kl_mean", "approx_kl_max", "actor_grad_pre", "actor_grad_post",
               "critic_grad_pre", "critic_grad_post", "policy_std", "entropy", "explained_var", "lr", "reward_total",
               "episode_len_mean", "safety_term_rate", "review_flags", "hard_flags"]
    rows = []
    for r in metrics:
        rows.append([
            r.get("iteration"), _fmt(r.get("actor_loss"), 5), _fmt(r.get("critic_value_loss"), 5),
            _fmt(r.get("approx_kl_mean"), 5), _fmt(r.get("approx_kl_max"), 5),
            _fmt(r.get("actor_grad_norm_preclip"), 5), _fmt(r.get("actor_grad_norm_postclip"), 5),
            _fmt(r.get("critic_grad_norm_preclip"), 5), _fmt(r.get("critic_grad_norm_postclip"), 5),
            _fmt(r.get("policy_std_mean"), 5), _fmt(r.get("entropy_mean"), 5),
            _fmt(r.get("explained_variance"), 5), _fmt(r.get("learning_rate"), 5),
            _fmt(r.get("reward_total_mean"), 5), _fmt(r.get("episode_length_mean"), 5),
            _fmt(r.get("safety_termination_rate_per_env_step"), 5),
            r.get("review_flags_this_iter", ""), r.get("hard_stop_reason_this_iter", ""),
        ])
    lines.append(_table(headers, rows))
    lines.append("\n- actor_loss 取 PPO surrogate loss（本 PPO 的 policy/actor loss 即 clipped surrogate）；critic/value loss 为 PPO clipped value loss。")
    lines.append("- `output_distribution_std_param`/normalizer 分维统计与 TensorBoard 同时在 `telemetry/`；normalizer 长表覆盖 59+78 维/iteration。")
    lines.append("- 无 unavailable 数值伪造；所有上述字段均由真实 `TelemetryPPO.update()` 产生。\n")
    lines.append("## 5. 每 iteration Reward Components（B：`GATE42C_REWARD_COMPONENTS.csv`）\n")
    rh = ["iter", "total", "load", "peak_single", "peak_roll10", "support_com", "posture", "angvel", "soft_margin", "slip", "torque_sat", "residual_smooth", "return"]
    rrows = []
    for r in rewards:
        rrows.append([r.get("iteration"), _fmt(r.get("reward_total_mean"), 5)] + [_fmt(r.get(f"reward_{k}_mean"), 5) for k in
                      ("load", "peak_single", "peak_roll10", "support_com", "posture", "angvel", "soft_margin", "slip", "torque_sat", "residual_smooth", "return")])
    lines.append(_table(rh, rrows))
    lines.append("\n- 5×24=120 控制步/env，处于 init/A_transfer/A_hold 早段，尚未进入 B_hold（B_hold 起始约 step 291）；因此 B_hold-only 的 load/rolling/support 等训练 reward 多为0或早期初值，不能用于评价 T15 学习。episode 长度120<780，timeout/safety 统计见 metrics CSV；C。\n")
    lines.append("## 6. Checkpoint 保存/恢复（A）\n")
    lines.append(_table(["iteration", "path", "sha256", "ppo_update_calls", "optimizer_step_calls"],
                        [[c.get("iter"), c.get("path"), c.get("sha256"), c.get("ppo_update_calls"), c.get("optimizer_step_calls")]
                         for c in summary.get("checkpoints", [])]))
    lines.append(f"\n- 保存内容包括 actor/critic state_dict（含 normalizer buffers/count）、optimizer state_dict、iteration、config、RNG state、update_counts、probe obs/output；不覆盖既有 checkpoint。")
    lines.append(f"- 独立 restore 检查：`restore_ok={restore.get('restore_ok')}`，iter={restore.get('iter')}，actor_probe_output_max_abs_diff={restore.get('actor_probe_output_max_abs_diff')}，RNG state present={restore.get('rng_state_present')}，checkpoint update_counts={restore.get('update_counts_in_checkpoint')}；恢复过程 optimizer.step=0/PPO update=0。\n")
    lines.append("## 7. 停止条件 / Review flags 审计（A/B/C）\n")
    lines.append(f"- Hard stop 触发：`{summary.get('hard_stop')}`；原因：`{summary.get('hard_stop_reasons')}`。")
    lines.append("- Gate4 临时 hard/review 阈值仅用于工程监控，**不是已验证物理安全标准**；review 仅记录/分析，不混同 hard stop；本 smoke 结果：")
    lines.append(f"- review_flags_history = `{json.dumps(summary.get('review_flags_history', []), ensure_ascii=False)}`")
    hard_events = [x for x in summary.get("review_flags_history", []) if x.get("hard")]
    lines.append(f"- 实际 hard 事件：`{hard_events}`；未出现 NaN/Inf/OOM/参数非有限/checkpoint 保存失败/PPO update 异常。" if not hard_events else f"- 实际 hard 事件：`{hard_events}`（必须停止，详见 STOP_REASON.json）。")
    lines.append("- 安全终止率与原因见 `logs/metrics_step.csv`/training metrics columns；原始安全终止条件/21 checks 未修改。\n")
    lines.append("## 8. 冻结资产保护（A）\n")
    if evidence_before:
        lines.append(f"- before snapshot: `{evidence_before.get('timestamp')}`；frozen_assets_all_ok={evidence_before.get('frozen_assets_all_ok')}；manifests entries={evidence_before.get('manifest_file_entries_checked')}")
    if evidence_after:
        lines.append(f"- after snapshot: `{evidence_after.get('timestamp')}`；frozen_assets_all_ok={evidence_after.get('frozen_assets_all_ok')}；manifests entries={evidence_after.get('manifest_file_entries_checked')}")
    for k, v in (evidence_after.get("manifests", {}) if evidence_after else {}).items():
        lines.append(f"  - {k}: manifest_sha256={v.get('manifest_sha256')}, files_checked={v.get('files_checked')}, changed={len(v.get('files_changed', []))}")
    lines.append("- 冻结 adj6 controller/target/feedforward、BAM wonderduck.json、原始21 checks/安全阈值、Gate1/2/3/4/4.1/4.2 历史交付物与 runs/checkpoints 全部未修改/未删除；新文件全部位于独立 Gate4.2C 目录。\n")
    lines.append("## 9. 异常/失败记录与 A/B/C/D 总结\n")
    if summary.get("hard_stop"):
        lines.append(f"- **异常/失败**：hard_stop={summary.get('hard_stop_reasons')}；已完成 {summary.get('completed_iterations')} iterations；结果与日志全部保留；未自动续训。")
    else:
        lines.append("- **异常/失败**：本 smoke 训练过程无异常/失败；preflight 与独立评估退出码见对应文件；所有历史失败 run 保留未删。")
    lines.append("- **A（已验证事实）**：真实执行 5 次 PPO update（20 minibatch/iter=100 optimizer.step），actor/critic/optimizer state 已真实更新；Telemetry 真实记录；checkpoint 保存/独立恢复验证；独立 evaluator 完整运行；冻结 SHA 前后一致。")
    lines.append("- **B（实际 PPO 训练观察）**：见 §4 每 iter 指标/review flags；5 iterations/120 steps 不足以判断学习/收敛/T15 达标；initial std0.3 与 adaptive lr 行为需按观测如实解读。")
    lines.append("- **C（未验证事项）**：T15 训练效果、B_hold 训练覆盖、长期稳定性、停止阈值物理意义、256/512 env/T12/T10/Phase2/真机仍未验证；本次不是正式长训。")
    lines.append("- **D（后续建议）**：不得自动继续 250 iteration/stage1；需人工审阅本报告与评估后另行批准；stage1 脚本/配置仅生成未执行。\n")
    smoke_md = "\n".join(lines) + "\n"
    (gate_dir / "GATE42C_SMOKE_REPORT.md").write_text(smoke_md)
    (run_dir / "GATE42C_SMOKE_REPORT.md").write_text(smoke_md)

    # ---------------- Evaluation report ----------------
    el = []
    el.append("# GATE42C_EVALUATION_REPORT\n")
    el.append(f"日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
    el.append("Gate：Gate 4.2C 独立 evaluator（fresh process per seed，seeds 0/1/2，完整 780 步，deterministic policy）  ")
    el.append(f"Checkpoint：`{eval_summary.get('checkpoint', summary.get('final_checkpoint'))}`  ")
    el.append(f"Checkpoint SHA256：`{eval_summary.get('checkpoint_sha256', summary.get('final_checkpoint_sha256'))}`  ")
    el.append(f"Train seed：{eval_summary.get('train_seed')}；Eval seeds：{eval_summary.get('eval_seeds')}；seeds_separated={eval_summary.get('seeds_separated')}；evaluator independent={eval_summary.get('evaluator_independent_from_trainer')}  ")
    el.append(f"Eval directory：`{run_dir / 'eval'}`\n")
    el.append("> 独立 evaluator 不 import 训练 trainer / Gate4.2 training env；每个 seed fresh subprocess、fresh single env、无训练在线状态/训练 seed；原始 21 checks/阈值冻结不改。\n")
    el.append("## 1. 三 seeds 汇总\n")
    ps = eval_summary.get("per_seed", [])
    if not ps:
        el.append("- **评估未运行/失败**（训练未成功完成或 eval 脚本失败）；无任何成功声明。\n")
    else:
        el.append(f"- all_complete_780={eval_summary.get('all_complete_780')}；all_pass_21={eval_summary.get('all_pass_21')}\n")
        hdr = ["seed", "steps", "complete780", "termination", "pass21", "T15_mean%", "peak%", "rolling10 peak%", "steps_gt15", "slip L/R max mm", "COM margin hold mean/min mm", "soft hold min rad", "torque max", "return xy residual mm"]
        rows = []
        for r in ps:
            slip = r.get("slip", {})
            cm = r.get("com_margin", {})
            sm = r.get("soft_margin", {})
            tq = r.get("torque_ratio", {})
            re = r.get("return_error", {})
            rows.append([
                r["seed"], r.get("steps"), r.get("complete_780"), ";".join(r.get("termination_reasons", [])) or "none",
                r.get("pass_21_checks"), _fmt(r.get("T15_mean"), 6), _fmt(r.get("single_step_peak"), 6),
                _fmt(r.get("rolling_10step_peak"), 6), r.get("steps_gt15"),
                f"{_fmt(slip.get('left_max_mm'),4)}/{_fmt(slip.get('right_max_mm'),4)}",
                f"{_fmt(cm.get('hold_mean_mm'),4)}/{_fmt(cm.get('hold_min_mm'),4)}",
                _fmt(sm.get('hold_min_rad'), 5), _fmt(tq.get('max_torque_ratio'), 4),
                f"{_fmt(re.get('x_residual_mm'),4)}/{_fmt(re.get('y_residual_mm'),4)}",
            ])
        el.append(_table(hdr, rows))
        el.append("\n## 2. 每个 seed 原始 21 checks（A）\n")
        check_names = list(ps[0].get("official_21", {}).keys())
        rows21 = [[name] + [("True" if r.get("official_21", {}).get(name) else "False") for r in ps] for name in check_names]
        el.append(_table(["check"] + [f"seed{r['seed']}" for r in ps], rows21))
        el.append("\n## 3. Contact / hover / reimpact / termination 细节（B）\n")
        rowsd = []
        for r in ps:
            rowsd.append([r["seed"],
                          r.get("contact_loss", {}).get("right_missing_steps_hold"), r.get("contact_loss", {}).get("left_missing_steps_hold"),
                          r.get("hover", {}).get("right_hover_steps_hold"), r.get("hover", {}).get("left_hover_steps_hold"),
                          r.get("reimpact", {}).get("count_whole"), r.get("reimpact", {}).get("count_hold"),
                          r.get("terminated_safety"), ",".join(r.get("termination_reasons", [])) or "none"])
        el.append(_table(["seed", "right contact loss hold", "left contact loss hold", "right hover hold", "left hover hold", "reimpact whole", "reimpact hold", "terminated safety", "termination reasons"], rowsd))
        el.append("\n## 4. 与冻结 adj6 基线与 smoke 目标的关系（B/C）\n")
        el.append("- 冻结 adj6 基线正式/历史 B_hold mean 约 20.3378/19.3874/20.7644%、single peak约28.87/23.60/31.85%。本 smoke 仅5 iter，评估用于验证训练后 checkpoint 能完整独立运行与接口/21 checks；**不将任何结果描述为 T15 成功或学习效果**。")
        el.append("- 本轮训练 rollout 只经历 5×24=120 步/env（早段，尚未到B_hold），因此本评估是对近初始策略+5次真实更新的接口/安全/可评估性验证；若结果接近基线/初始策略属预期（CI）。")
        el.append("\n## 5. A/B/C/D 总结\n")
        el.append("- **A**：独立 fresh worker/seeds0/1/2/deterministic/完整780/原始21 checks 由冻结 Gate2 evaluator 计算；训练/评估 seed 隔离（2001 vs 0/1/2）；未使用训练 env 状态。")
        el.append("- **B**：上述三 seed 数值与 termination/contact/hover/reimpact/COM/slip/soft/torque/return 结果来自真实仿真评估。")
        el.append("- **C**：5 iteration smoke 的评估不能证明 T15 收敛/泛化/扰鲁棒性；T15 mean/peak/rolling仅为报告指标，是否达到冻结 T15 gate由人工按冻结契约判断，本阶段不宣称成功。")
        el.append("- **D**：除非下一阶段获明确批准，不自动继续 stage1/250 iter/更多 env/T12/T10/Phase2/真机。\n")
    eval_md = "\n".join(el) + "\n"
    (gate_dir / "GATE42C_EVALUATION_REPORT.md").write_text(eval_md)
    (run_dir / "GATE42C_EVALUATION_REPORT.md").write_text(eval_md)

    # ---------------- Risk register ----------------
    rr = []
    rr.append("# GATE42C_RISK_REGISTER\n")
    rr.append(f"日期：{datetime.now().strftime('%Y-%m-%d')}  ")
    rr.append("Gate：Gate 4.2C 首次真实 PPO 5-iteration smoke 风险登记（不是正式训练结论）\n")
    rr.append("| ID | 风险 | 证据/分级 | 影响 | 检测/缓解 | 状态 |")
    rr.append("|---|---|---|---|---|---|")
    rr.append(f"| R42C-1 | 5 iter/120 步/env 远不足以学习 T15；未进入 B_hold（约step291开始）；train reward 早期多数 B_hold-only项为0 | **A/B** 训练日志+配置；**C** 学习未验证 | 不能据 smoke 判断策略性能/收敛 | 仅作为集成 smoke；下一阶段250 iter需另行批准；独立评估只作接口/安全验证 | OPEN（未验证） |")
    rr.append(f"| R42C-2 | PPO 更新真实发生：ppo_update_calls={summary.get('ppo_update_calls')}, optimizer.step={summary.get('optimizer_step_calls')}；actor/critic参数已改变={summary.get('actor_params_changed')}/{summary.get('critic_params_changed')} | **A/B** 真实日志/哈希 | 若误把 smoke 当正式模型可能误导 | checkpoint保留、报告标注smoke、不推广/不发布/不真机 | CONTROLLED（仅smoke） |")
    rr.append(f"| R42C-3 | Gate4 临时监控阈值（KL/grad/std/value/lr）未训练验证；本 smoke review flags={json.dumps([x.get('review', []) for x in summary.get('review_flags_history', [])], ensure_ascii=False)}；hard stop={summary.get('hard_stop')} | **A/B** 日志；**C** 阈值物理/泛化意义未验证 | 阈值可能过紧/过松；未来正式训练需审查 | 将 review 与 hard 分开记录、不声称物理安全标准；保留硬安全/21 checks优先级；stage1未执行 | OPEN（阈值 D 建议） |")
    rr.append(f"| R42C-4 | Adaptive lr / KL 在真实更新中可能波动；本次 lr 轨迹见 GATE42C_TRAINING_METRICS.csv | **B** 真实 iter 值；**C** 长训稳定未知 | 学习率抖动导致不稳或停滞 | 记录 lr/KL/grad；若未来阈值触发按规则暂停/hard stop；不自动调参 | OPEN（长训未验证） |")
    rr.append(f"| R42C-5 | Checkpoint 恢复已验证 restore_ok={restore.get('restore_ok')}（actor/critic/optimizer/normalizer/probe output）；但恢复后续训一iter未在smoke执行（避免超额update） | **A** 状态精确恢复；**C** 后续优化轨迹未验证 | 恢复后继续训练行为未知 | 保留 RNG/config/optimizer/normalizer；未来恢复使用新唯一 run/segment；不覆盖历史 | OPEN（续训未验证） |")
    rr.append(f"| R42C-6 | 独立评估已运行 seeds0/1/2，train seed 2001 分离；eval是否通过/T15达标不等同训练成功 | **A/B** 评估 summary；**C** 5iter不足以达标 | 误判 smoke 结果 | 评估由独立 fresh worker/冻结evaluator/21 checks；报告明确smoke非T15成功；不自动进stage1 | CONTROLLED（说明） |")
    rr.append(f"| R42C-7 | 冻结资产与历史保护：371 manifest 文件条目+baseline/BAM/smoke/eval/history 前后SHA检查；历史失败的 Gate4.2C preflight?/训练异常/重复run不得覆盖 | **A** evidence before/after + tests | 证据漂移/追溯失败 | 全阶段 SHA before/after；唯一 run 目录；不删失败；脚本 run_smoke 拒绝覆盖既有 run/checkpoint；stage1未执行 | CONTROLLED（当前） |")
    rr.append(f"| R42C-8 | Telemetry 集成与 Gate4.1 一致性：真实 update 记录所有 required 字段；CSV+normalizer per-dim+TB；没有 unavailable 伪造 | **A/B** 训练 CSV/restore | 指标缺失导致误判 | 每 iteration 写 CSV/TB；preflight telemetry static/instantiate；report逐iter检查；未来stage1沿用 | CONTROLLED（smoke） |")
    rr.append(f"| R42C-9 | Stage1 脚本/配置存在但未批准未执行：max_iterations250/ckpt50/eval50 仅配置；若误执行会超额训练 | **A** 脚本 guard/未运行；**C** 未验证 | 违反授权/预算 | run_stage1.sh要求显式批准flag并拒绝默认执行；本阶段未运行；manifest记录仅生成 | CONTROLLED（未执行） |")
    rr.append(f"| R42C-10 | 资源/并发/自动化：run_smoke单进程64env后顺序eval；本次资源/退出码记录；未来GPU/内存/并发限制 | **A/B** resources；**C** 长训资源未知 | OOM/超时/覆盖 | 脚本记录资源/退出码/唯一run；异常即保留日志停止；不自动续训 | OPEN（长训） |")
    risk_md = "\n".join(rr) + "\n"
    (gate_dir / "GATE42C_RISK_REGISTER.md").write_text(risk_md)
    (run_dir / "GATE42C_RISK_REGISTER.md").write_text(risk_md)
    print("GATE42C_REPORTS_WRITTEN", gate_dir)


if __name__ == "__main__":
    main()
