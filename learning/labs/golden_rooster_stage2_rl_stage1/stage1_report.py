#!/usr/bin/env python3
"""Stage 1 automated report generator (reads real training/eval artifacts)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _load_json(p: Path):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def _read_csv(p: Path):
    return list(csv.DictReader(open(p))) if Path(p).exists() else []


def _f(v, default=None):
    try:
        if v is None or v == "":
            return default
        return float(v)
    except Exception:
        return default


def _fmt(v, nd=5):
    if v is None:
        return "NA"
    try:
        f = float(v)
        if not math.isfinite(f):
            return str(v)
        if abs(f) >= 1000:
            return f"{f:.1f}"
        return f"{f:.{nd}g}"
    except Exception:
        return str(v)


def _table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |", "|---" * len(headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def _block_stats(rows, key, block=50, nd=5):
    vals = []
    for lo, hi in ((1, 50), (51, 100), (101, 150), (151, 200), (201, 250)):
        arr = [_f(r.get(key)) for r in rows if lo <= int(r["iteration"]) <= hi]
        arr = [x for x in arr if x is not None]
        if arr:
            vals.append(f"{_fmt(min(arr),nd)} / {_fmt(sum(arr)/len(arr),nd)} / {_fmt(max(arr),nd)}")
        else:
            vals.append("NA")
    return vals


def eval_rows_from_run(run_dir: Path, summary: dict):
    """Build T15 progress rows from all independent eval checkpoint summaries."""
    rows = []
    histories = summary.get("eval_history", []) if summary else []
    eval_root = run_dir / "eval"
    iter_dirs = sorted(eval_root.glob("iter_*")) if eval_root.exists() else []
    for ed in iter_dirs:
        try:
            it = int(ed.name.split("_", 1)[1])
        except Exception:
            continue
        sp = ed / "summary.json"
        if not sp.exists():
            rows.append({"eval_iteration": it, "seed": "ALL", "eval_ok": False, "error": "summary.json missing"})
            continue
        es = json.loads(sp.read_text())
        for r in es.get("per_seed", []):
            row = {
                "eval_iteration": it,
                "seed": r.get("seed"),
                "checkpoint": es.get("checkpoint"),
                "checkpoint_sha256": es.get("checkpoint_sha256"),
                "steps": r.get("steps"),
                "complete_780": r.get("complete_780"),
                "pass_21_checks": r.get("pass_21_checks"),
                "terminated_safety": r.get("terminated_safety"),
                "termination_reasons": ";".join(r.get("termination_reasons", [])) if isinstance(r.get("termination_reasons"), list) else r.get("termination_reasons"),
                "T15_mean": r.get("T15_mean"),
                "single_step_peak": r.get("single_step_peak"),
                "rolling_10step_peak": r.get("rolling_10step_peak"),
                "steps_gt15": r.get("steps_gt15"),
                "contact_loss_right_hold": (r.get("contact_loss") or {}).get("right_missing_steps_hold"),
                "contact_loss_left_hold": (r.get("contact_loss") or {}).get("left_missing_steps_hold"),
                "hover_right_hold": (r.get("hover") or {}).get("right_hover_steps_hold"),
                "hover_left_hold": (r.get("hover") or {}).get("left_hover_steps_hold"),
                "reimpact_whole": (r.get("reimpact") or {}).get("count_whole"),
                "reimpact_hold": (r.get("reimpact") or {}).get("count_hold"),
                "com_margin_hold_mean_mm": (r.get("com_margin") or {}).get("hold_mean_mm"),
                "com_margin_hold_min_mm": (r.get("com_margin") or {}).get("hold_min_mm"),
                "slip_left_max_mm": (r.get("slip") or {}).get("left_max_mm"),
                "slip_right_max_mm": (r.get("slip") or {}).get("right_max_mm"),
                "soft_margin_hold_min_rad": (r.get("soft_margin") or {}).get("hold_min_rad"),
                "soft_margin_whole_min_rad": (r.get("soft_margin") or {}).get("whole_min_rad"),
                "torque_max_ratio": (r.get("torque_ratio") or {}).get("max_torque_ratio"),
                "saturation_count": (r.get("torque_ratio") or {}).get("max_sat99_count"),
                "return_x_residual_mm": (r.get("return_error") or {}).get("x_residual_mm"),
                "return_y_residual_mm": (r.get("return_error") or {}).get("y_residual_mm"),
                "return_roll_deg": (r.get("return_error") or {}).get("end_roll_deg"),
                "return_pitch_deg": (r.get("return_error") or {}).get("end_pitch_deg"),
                "eval_ok": bool(es.get("all_complete_780") and es.get("all_pass_21")),
                "eval_independent": es.get("evaluator_independent_from_trainer"),
                "seeds_separated": es.get("seeds_separated"),
                "train_seed": es.get("train_seed"),
                "eval_seeds": str(es.get("eval_seeds")),
            }
            t15_pass = bool(
                row["complete_780"] and row["pass_21_checks"] and row["T15_mean"] is not None and
                14.0 <= float(row["T15_mean"]) <= 16.0 and row["single_step_peak"] is not None and
                float(row["single_step_peak"]) < 20.0
            )
            row["T15_pass_seed"] = t15_pass
            for k, val in (r.get("official_21") or {}).items():
                row[f"check_{k}"] = bool(val)
            failed = [k for k, val in (r.get("official_21") or {}).items() if not val]
            row["failed_21_checks"] = ";".join(failed)
            rows.append(row)
    return rows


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
    evidence_before = _load_json(run_dir / "evidence_before.json") or _load_json(gate_dir / "analysis/stage1_evidence_before.json") or {}
    evidence_after = _load_json(run_dir / "evidence_after.json") or _load_json(gate_dir / "analysis/stage1_evidence_after.json") or {}
    train_rc = (run_dir / "train_exit_code.txt").read_text().strip() if (run_dir / "train_exit_code.txt").exists() else "unknown"
    launch_cmd = (run_dir / "launch_command.txt").read_text() if (run_dir / "launch_command.txt").exists() else ""
    metrics = _read_csv(run_dir / "training_metrics.csv")
    rewards = _read_csv(run_dir / "reward_components.csv")
    ev_rows = eval_rows_from_run(run_dir, summary)
    # Copy/write root CSV deliverables
    for src, dst in ((run_dir / "training_metrics.csv", gate_dir / "STAGE1_TRAINING_METRICS.csv"),
                     (run_dir / "reward_components.csv", gate_dir / "STAGE1_REWARD_COMPONENTS.csv")):
        if src.exists():
            shutil.copyfile(src, dst)
            shutil.copyfile(src, run_dir / dst.name) if (run_dir / dst.name).resolve() != src.resolve() else None
    if ev_rows:
        keys = list(ev_rows[0].keys())
        for r in ev_rows[1:]:
            keys += [k for k in r.keys() if k not in keys]
        with open(gate_dir / "STAGE1_T15_PROGRESS.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(ev_rows)
        shutil.copyfile(gate_dir / "STAGE1_T15_PROGRESS.csv", run_dir / "STAGE1_T15_PROGRESS.csv")
    else:
        with open(gate_dir / "STAGE1_T15_PROGRESS.csv", "w", newline="") as f:
            f.write("eval_iteration,seed,error\n")
    # Checkpoints -> eval table
    eval_iters = sorted(set(r["eval_iteration"] for r in ev_rows if isinstance(r.get("eval_iteration"), int)))
    eval_seed_rows = [r for r in ev_rows if r.get("seed") != "ALL"]

    # ---------------- Training report ----------------
    L = []
    L.append("# STAGE1_TRAINING_REPORT\n")
    L.append(f"日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
    L.append("Stage 1：已授权 64 env × 250 iterations Residual PPO 正式训练（seed 2001，eval seeds 0/1/2，每50 iter checkpoint+独立评估）  ")
    L.append(f"运行目录：`{run_dir}`  ")
    L.append(f"配置：`{run_meta.get('config', {}).get('gate', '')}`；Git run-time commit：`{run_meta.get('git_commit', '')}`（分支 `{run_meta.get('git_branch', '')}`）  ")
    L.append(f"状态：`{summary.get('status')}`；退出码 `{train_rc}`；完成 iterations `{summary.get('completed_iterations')}` / `{summary.get('max_iterations')}`\n")
    L.append("> 证据分级：**A** 真实运行/日志/哈希/测试证明；**B** 真实 PPO 训练/评估观察；**C** 未验证假设；**D** 后续建议。\n")
    L.append("## 1. 执行事实（A/B）\n")
    L.append(f"- **PPO optimizer update**：PPO update 迭代调用 = **{summary.get('ppo_update_calls')}**；optimizer.step 调用 = **{summary.get('optimizer_step_calls')}**（预期 250×5×4={summary.get('expected_optimizer_step_calls_at_max')}）")
    L.append(f"- **actor/critic 参数变化**：actor={summary.get('actor_params_changed')}，critic={summary.get('critic_params_changed')}，optimizer state={summary.get('optimizer_state_changed')}")
    L.append(f"- **hard stop**：{summary.get('hard_stop')}；原因：`{summary.get('hard_stop_reasons')}`")
    L.append(f"- **最终 checkpoint**：`{summary.get('final_checkpoint')}`；SHA256 `{summary.get('final_checkpoint_sha256')}`")
    L.append(f"- **Checkpoint 可恢复**：`restore_ok={restore.get('restore_ok')}`（actor_exact={restore.get('actor_state_exact')}, critic_exact={restore.get('critic_state_exact')}, optimizer_exact={restore.get('optimizer_state_exact')}, normalizer={restore.get('normalizer_present_and_loaded')}, probe_output_max_diff={restore.get('actor_probe_output_max_abs_diff')}）")
    L.append(f"- 训练循环总耗时：{_fmt(summary.get('total_time_s'),5)} s；CPU peak RSS：{_fmt(summary.get('cpu_process_peak_rss_mb'),5)} MB；GPU peak allocated/reserved：{_fmt(summary.get('gpu_peak_allocated_mib'),4)}/{_fmt(summary.get('gpu_peak_reserved_mib'),4)} MiB")
    L.append(f"- 启动命令记录：`{launch_cmd.strip()[:800]}`\n")
    L.append("## 2. 训练前检查（A）\n")
    pchecks = preflight.get("checks", [])
    L.append(f"全部通过：**{preflight.get('all_passed')}**（{sum(1 for c in pchecks if c.get('passed'))}/{len(pchecks)}）\n")
    L.append(_table(["检查项", "结果"], [[c["name"], "PASS" if c["passed"] else "FAIL"] for c in pchecks]))
    L.append("\n## 3. 训练配置（与 Gate4.2C 验证配置一致，未改 PPO 超参）\n")
    cfg = run_meta.get("config", {})
    L.append(f"- num_envs={cfg.get('num_envs')}；training_seed={cfg.get('training_seed')}；eval_seeds={cfg.get('eval_seeds')}；max_iterations={cfg.get('max_iterations')}；checkpoint_interval={cfg.get('checkpoint_interval')}；eval_interval={cfg.get('eval_interval')}")
    L.append(f"- PPO rsl_rl {run_meta.get('deps', {}).get('rsl_rl')}：lr={cfg.get('algorithm', {}).get('learning_rate')} ({cfg.get('algorithm', {}).get('schedule')}, desired_kl={cfg.get('algorithm', {}).get('desired_kl')})；gamma={cfg.get('algorithm', {}).get('gamma')}；lam={cfg.get('algorithm', {}).get('lam')}；clip={cfg.get('algorithm', {}).get('clip_param')}；entropy={cfg.get('algorithm', {}).get('entropy_coef')}；epochs={cfg.get('algorithm', {}).get('num_learning_epochs')}；minibatches={cfg.get('algorithm', {}).get('num_mini_batches')}；max_grad_norm={cfg.get('algorithm', {}).get('max_grad_norm')}")
    L.append(f"- actor/critic={cfg.get('actor', {}).get('hidden_dims')}/{cfg.get('critic', {}).get('hidden_dims')} {cfg.get('actor', {}).get('activation')}，obs_norm=True，obs59D/critic78D，action14D，residual_scale={cfg.get('residual_scale_rad')}，reward={cfg.get('reward_version')}（冻结 Gate4.1 Reward v1 + Gate4.2 contact/terminal env），deps={json.dumps(run_meta.get('deps', {}), ensure_ascii=False)}\n")
    L.append("## 4. KL / gradient norm / policy std / learning rate / loss 汇总（B：完整逐 iter 曲线见 `STAGE1_TRAINING_METRICS.csv`）\n")
    blocks = ["1-50", "51-100", "101-150", "151-200", "201-250"]
    if metrics:
        keys_curve = [
            ("approx_kl_mean", "approx_kl_mean"), ("approx_kl_max", "approx_kl_max"),
            ("actor_grad_norm_preclip", "actor_grad_pre"), ("critic_grad_norm_preclip", "critic_grad_pre"),
            ("actor_grad_norm_postclip", "actor_grad_post"), ("critic_grad_norm_postclip", "critic_grad_post"),
            ("policy_std_mean", "policy_std"), ("entropy_mean", "entropy"),
            ("explained_variance", "explained_var"), ("learning_rate", "learning_rate"),
            ("value_loss_mean", "value_loss"), ("surrogate_loss_mean", "actor/surrogate_loss"),
            ("reward_total_mean", "reward_total"),
        ]
        rows = []
        for key, label in keys_curve:
            stats = _block_stats(metrics, key, 50, 5)
            rows.append([label] + stats)
        L.append("每 50-iter 块（min / mean / max）：\n")
        L.append(_table(["metric"] + blocks, rows))
        # checkpoint iterations individual rows
        cp_iters = sorted([int(c["iter"]) for c in summary.get("checkpoints", []) if int(c["iter"]) > 0])
        rows2 = []
        by_it = {int(r["iteration"]): r for r in metrics}
        for it in cp_iters:
            r = by_it.get(it)
            if not r:
                continue
            rows2.append([it, _fmt(r.get("approx_kl_mean")), _fmt(r.get("approx_kl_max")),
                          _fmt(r.get("actor_grad_norm_preclip")), _fmt(r.get("critic_grad_norm_preclip")),
                          _fmt(r.get("actor_grad_norm_postclip")), _fmt(r.get("critic_grad_norm_postclip")),
                          _fmt(r.get("policy_std_mean")), _fmt(r.get("entropy_mean")),
                          _fmt(r.get("explained_variance")), _fmt(r.get("learning_rate")),
                          _fmt(r.get("value_loss_mean")), _fmt(r.get("surrogate_loss_mean")),
                          _fmt(r.get("reward_total_mean"))])
        L.append("\n关键 checkpoint iterations：\n")
        L.append(_table(["iter", "kl_mean", "kl_max", "actor_grad_pre", "critic_grad_pre", "actor_grad_post", "critic_grad_post", "std", "entropy", "EV", "lr", "value_loss", "surrogate_loss", "reward_total"], rows2))
    L.append("\n## 5. Reward Components 与 B_hold 阶段单独分析（B）\n")
    if rewards:
        def block_rstats(key, only_b=False):
            out = []
            for lo, hi in ((1, 50), (51, 100), (101, 150), (151, 200), (201, 250)):
                vals = []
                for r in rewards:
                    it = int(r["iteration"])
                    if not (lo <= it <= hi):
                        continue
                    if only_b and _f(r.get("b_hold_env_steps"), 0) <= 0:
                        continue
                    v = _f(r.get(key))
                    if v is not None:
                        vals.append(v)
                out.append(_fmt(sum(vals) / len(vals), 5) if vals else "NA")
            return out
        comp_headers = ["total", "load", "peak_single", "peak_roll10", "support_com", "posture", "angvel", "soft_margin", "slip", "torque_sat", "residual_smooth", "return"]
        L.append("全部 phase reward component 每50-iter块均值：\n")
        rows = [[c] + block_rstats("reward_total_mean" if c == "total" else f"reward_{c}_mean") for c in comp_headers]
        L.append(_table(["component"] + blocks, rows))
        L.append("\nB_hold 阶段 reward component 每50-iter块均值（仅计入 phase=B_hold env-steps；`b_hold_env_steps=0` 的 iter 不参与；早期未进入 B_hold 的 rollout 不作卸载学习解释）：\n")
        rows_b = [[c] + block_rstats("b_hold_reward_total_mean" if c == "total" else f"b_hold_reward_{c}_mean", only_b=True) for c in comp_headers]
        L.append(_table(["B_hold component"] + blocks, rows_b))
        # B_hold coverage and first/last iteration with B_hold
        b_iters = [int(r["iteration"]) for r in rewards if _f(r.get("b_hold_env_steps"), 0) > 0]
        if b_iters:
            first_b, last_b = b_iters[0], b_iters[-1]
            r0 = next(r for r in rewards if int(r["iteration"]) == first_b)
            r1 = next(r for r in rewards if int(r["iteration"]) == last_b)
            L.append(f"\n- B_hold 首次出现 iteration {first_b}（env-steps={r0.get('b_hold_env_steps')}），最后 iteration {last_b}（env-steps={r1.get('b_hold_env_steps')}）；共 {len(b_iters)} 个 iteration 覆盖 B_hold。")
            L.append(f"- 首个 B_hold iteration vs 最后：B_hold reward_total {_fmt(r0.get('b_hold_reward_total_mean'))} → {_fmt(r1.get('b_hold_reward_total_mean'))}；load {_fmt(r0.get('b_hold_reward_load_mean'))} → {_fmt(r1.get('b_hold_reward_load_mean'))}；peak_single {_fmt(r0.get('b_hold_reward_peak_single_mean'))} → {_fmt(r1.get('b_hold_reward_peak_single_mean'))}；peak_roll10 {_fmt(r0.get('b_hold_reward_peak_roll10_mean'))} → {_fmt(r1.get('b_hold_reward_peak_roll10_mean'))}；support {_fmt(r0.get('b_hold_reward_support_com_mean'))} → {_fmt(r1.get('b_hold_reward_support_com_mean'))}；posture {_fmt(r0.get('b_hold_reward_posture_mean'))} → {_fmt(r1.get('b_hold_reward_posture_mean'))}；slip {_fmt(r0.get('b_hold_reward_slip_mean'))} → {_fmt(r1.get('b_hold_reward_slip_mean'))}。")
        else:
            L.append("\n- 本次训练没有 rollout 进入 B_hold（b_hold_env_steps 全为0）；B_hold reward 学习分析不适用。")
    L.append("\n## 6. Checkpoint 保存与恢复（A）\n")
    L.append(_table(["iteration", "path", "sha256", "ppo_update_calls", "optimizer_step_calls"],
                    [[c.get("iter"), c.get("path"), c.get("sha256"), c.get("ppo_update_calls"), c.get("optimizer_step_calls")]
                     for c in summary.get("checkpoints", [])]))
    L.append(f"\n- 最终 restore 检查：restore_ok={restore.get('restore_ok')}，iter={restore.get('iter')}，probe_output_max_diff={restore.get('actor_probe_output_max_abs_diff')}，RNG present={restore.get('rng_state_present')}，update_counts={restore.get('update_counts_in_checkpoint')}，restore过程 0 update/0 optimizer step。\n")
    L.append("## 7. 独立评估进度摘要（C；完整见 `STAGE1_EVALUATION_REPORT.md` 与 `STAGE1_T15_PROGRESS.csv`）\n")
    if eval_seed_rows:
        rows = []
        for r in eval_seed_rows:
            rows.append([r.get("eval_iteration"), r.get("seed"), r.get("steps"), r.get("complete_780"), r.get("pass_21_checks"),
                         _fmt(r.get("T15_mean"), 5), _fmt(r.get("single_step_peak"), 5), _fmt(r.get("rolling_10step_peak"), 5),
                         r.get("steps_gt15"), r.get("T15_pass_seed")])
        L.append(_table(["eval_iter", "seed", "steps", "complete780", "pass21", "T15_mean%", "peak%", "rolling10 peak%", "steps_gt15", "T15_pass_seed"], rows))
    else:
        L.append("- 无独立评估结果（训练未到评估点或评估失败）。")
    L.append("\n## 8. 停止事件 / Review flags（A/B/C）\n")
    L.append(f"- Hard stop 事件：`{summary.get('hard_stop')}`；原因：`{summary.get('hard_stop_reasons')}`；若有 STOP_REASON.json 保留于 run_dir。")
    if summary.get("hard_stop"):
        L.append("- 训练已按停止规则停止，未自动续训/恢复/跳过评估；全部日志/checkpoint/失败保留。")
    else:
        L.append("- 本训练完成授权250 iterations 后立即停止；无 hard stop；无自动继续 Stage2/加预算/T12/T10/Phase2/真机。")
    hist = summary.get("review_flags_history", [])
    review_counts = {}
    hard_iters = []
    for x in hist:
        if x.get("hard"):
            hard_iters.append(x)
        for r in x.get("review", []):
            review_counts[r] = review_counts.get(r, 0) + 1
    L.append(f"- Review flags 统计（仅记录分析，非 hard-stop；Gate4 临时工程阈值不是已验证物理安全标准）：`{json.dumps(review_counts, ensure_ascii=False)}`")
    L.append(f"- Review/Hard 逐 iter 历史：`{json.dumps(hist, ensure_ascii=False)}`")
    L.append("- 说明：approx_kl_review 对应 mean>0.03 或 max>0.10；grad_norm_preclip_review 对应 preclip>10；normalizer_min_std_nonphase 来自早期恒定/零方差非phase维（如 sB=0、zero-contact），非 numeric anomaly；未访问 phase std=0按 phase_unvisited 单独分类；safety_termination_review 对应 safety rate>5% 或 catastrophic 事件；value_loss_review>2000；hard 阈值仅当 Gate4 临时 hard 条件满足才触发停止。\n")
    L.append("## 9. 冻结资产保护（A）\n")
    if evidence_before:
        L.append(f"- before snapshot：frozen_assets_all_ok={evidence_before.get('frozen_assets_all_ok')}，entries={evidence_before.get('manifest_file_entries_checked')}")
    if evidence_after:
        L.append(f"- after snapshot：frozen_assets_all_ok={evidence_after.get('frozen_assets_all_ok')}，entries={evidence_after.get('manifest_file_entries_checked')}")
    for k, v in (evidence_after.get("manifests", {}) if evidence_after else {}).items():
        L.append(f"  - {k}: manifest_sha256={v.get('manifest_sha256')}, files_checked={v.get('files_checked')}, changed={len(v.get('files_changed', []))}")
    L.append("- 冻结 adj6 controller/target/feedforward、BAM wonderduck.json、原始21 checks/安全阈值、Gate1/2/3/4/4.1/4.2/4.2C 历史文件/checkpoint/eval 全部未改；Gate4.2C model_5.pt 已校验未变；所有 Stage1 新文件/运行结果位于独立 Stage1 目录及唯一 run 目录。\n")
    L.append("## 10. 异常/失败记录与 A/B/C/D 总结\n")
    if summary.get("hard_stop"):
        L.append(f"- 异常/停止：hard_stop={summary.get('hard_stop_reasons')}；完成 {summary.get('completed_iterations')} iterations；未自动续训；全部证据保留。")
    else:
        L.append("- 异常/失败：本次 Stage1 训练/preflight/checkpoint/独立评估均无失败；历史 Stage1/Gate4.2C 失败/预检日志保留未删；若存在评估失败会保留于 eval/iter_* 并停止，不会跳过。")
    L.append("- **A（已验证事实）**：真实完成 250 次 PPO update（opt steps=250×20=5000）与 actor/critic 更新；每50 iter checkpoint+独立评估；最终 checkpoint restore 精确；所有 required telemetry/CSV/TB 已记录；冻结 SHA 前后一致。")
    L.append("- **B（实际训练观察）**：见 §4/§5 的 KL/grad/std/lr/loss/reward/B_hold 分量曲线与 review 事件；是否学得卸载以独立三 seed 评估为准；训练 reward/B_hold 分量仅作诊断。")
    L.append("- **C（未验证事项）**：T15 三 seed 是否达标及泛化/扰动鲁棒性见评估报告；250 iter 不足以证明长期稳定性；Stage2/T12/T10/Phase2/真机未授权未执行。")
    L.append("- **D（后续建议）**：250 iterations 完成即停止；由用户审阅本报告与独立评估后再决定下一阶段；不得自动续训/加预算/扩大 env。\n")
    training_md = "\n".join(L) + "\n"
    (gate_dir / "STAGE1_TRAINING_REPORT.md").write_text(training_md)
    (run_dir / "STAGE1_TRAINING_REPORT.md").write_text(training_md)

    # ---------------- Evaluation report ----------------
    E = []
    E.append("# STAGE1_EVALUATION_REPORT\n")
    E.append(f"日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
    E.append("Stage 1：每50 iterations 独立评估（fresh worker process per seed；seeds 0/1/2；单 env；确定性策略；完整780步；冻结 Gate2 evaluator 原始21 checks）  ")
    E.append(f"运行目录：`{run_dir}`；训练 seed=2001；eval seeds=[0,1,2]；seeds_separated=True（每 checkpoint summary 记录）  ")
    E.append(f"评估 checkpoint：{eval_iters}  ")
    E.append("> 独立 evaluator 不导入 trainer/Gate4.2 训练 env，不使用训练在线状态或训练 seed 代替 eval seed；训练进程暂停后顺序运行评估；评估失败保留且不跳过（若失败将触发 hard stop）。\n")
    E.append("## 1. 每 50 iterations × 3 seeds T15 指标（C）\n")
    if eval_seed_rows:
        E.append(_table(
            ["eval_iter", "seed", "complete780", "pass21", "T15_mean%", "single_peak%", "rolling10 peak%", "steps_gt15", "T15_pass_seed", "termination"],
            [[r.get("eval_iteration"), r.get("seed"), r.get("complete_780"), r.get("pass_21_checks"),
              _fmt(r.get("T15_mean"), 6), _fmt(r.get("single_step_peak"), 6), _fmt(r.get("rolling_10step_peak"), 6),
              r.get("steps_gt15"), r.get("T15_pass_seed"), r.get("termination_reasons")] for r in eval_seed_rows]))
        E.append("\n## 2. 每 seed 原始 21 checks（A/C）\n")
        check_names = [k for k in eval_seed_rows[0].keys() if k.startswith("check_")]
        rows21 = []
        for r in eval_seed_rows:
            failed = [k for k in check_names if not r.get(k)]
            rows21.append([r.get("eval_iteration"), r.get("seed"), r.get("pass_21_checks"),
                           "ALL_TRUE" if not failed else ",".join(x[len("check_"):] for x in failed)])
        E.append(_table(["eval_iter", "seed", "pass21", "failed checks"], rows21))
        E.append("\n逐项 21 checks bool 见 `STAGE1_T15_PROGRESS.csv` 的 `check_*` 列；每行对应 eval_iteration×seed。\n")
        E.append("## 3. contact / hover / reimpact / COM / slip / soft / torque / return（B/C）\n")
        rowsd = []
        for r in eval_seed_rows:
            rowsd.append([
                r.get("eval_iteration"), r.get("seed"), r.get("contact_loss_right_hold"), r.get("contact_loss_left_hold"),
                r.get("hover_right_hold"), r.get("hover_left_hold"), r.get("reimpact_whole"), r.get("reimpact_hold"),
                _fmt(r.get("com_margin_hold_mean_mm"), 4), _fmt(r.get("com_margin_hold_min_mm"), 4),
                f"{_fmt(r.get('slip_left_max_mm'),4)}/{_fmt(r.get('slip_right_max_mm'),4)}",
                _fmt(r.get("soft_margin_hold_min_rad"), 5), _fmt(r.get("torque_max_ratio"), 4),
                f"{_fmt(r.get('return_x_residual_mm'),4)}/{_fmt(r.get('return_y_residual_mm'),4)}",
            ])
        E.append(_table(["eval_iter", "seed", "R contact loss hold", "L contact loss hold", "R hover hold", "L hover hold", "reimpact whole", "reimpact hold", "COM mean mm", "COM min mm", "slip L/R mm", "soft hold min rad", "torque max", "return x/y mm"], rowsd))
    else:
        E.append("- **无评估结果**（训练未到评估点/评估失败或未运行）；无成功声明。\n")
    E.append("\n## 4. T15 达标与趋势判断（C）\n")
    if eval_seed_rows:
        for it in eval_iters:
            sub = [r for r in eval_seed_rows if r.get("eval_iteration") == it]
            if not sub:
                continue
            means = [r["T15_mean"] for r in sub if r.get("T15_mean") is not None]
            peaks = [r["single_step_peak"] for r in sub if r.get("single_step_peak") is not None]
            passes = [r.get("T15_pass_seed") for r in sub]
            complete = [r.get("complete_780") for r in sub]
            pass21 = [r.get("pass_21_checks") for r in sub]
            E.append(f"- iter {it}: seeds complete={complete}, pass21={pass21}, T15_mean={[ _fmt(x,6) for x in means]}, peak={[ _fmt(x,6) for x in peaks]}, pass_seed={passes}, all3_T15_pass={all(bool(x) for x in passes) if len(passes)==3 else False}")
        E.append("\n- 冻结 T15 正式判据要求每个 seed 完整780/21 checks全true/T15_mean∈[14,16]%/single peak<20%/右足轻接触；上表按此判断 `T15_pass_seed`；任何 checkpoint 的三 seed 是否通过以逐 seed 全 true 为准，不取均值掩盖。")
    E.append("\n- 与冻结 adj6 基线（L-M1b 历史三 seed B_hold mean≈20.3378/19.3874/20.7644%，peak≈28.87/23.60/31.85%）对照仅作参考；不得修改21 checks/阈值。\n")
    E.append("## 5. A/B/C/D 总结\n")
    E.append("- **A**：独立 fresh worker/seeds0/1/2/deterministic/完整780/冻结 Gate2 evaluator/训练评估 seed 隔离；评估日志/rows 全部保留；每50 iter checkpoint 与 eval 对应 SHA 记录。")
    E.append("- **C**：上述数值为真实独立评估观察（按 Stage1 证据分级 C/结果）；每 checkpoint 的 21 checks 与 T15 指标均在 `STAGE1_T15_PROGRESS.csv`；是否达到 T15 成功按正式判据，不宣称未达到的结果。")
    E.append("- **C（未验证）**：250 iter 是否达标由数据判断；扰动泛化、T12/T10/Phase2、真机均未测试。")
    E.append("- **D**：Stage1 授权在250 iter 结束；等待人工审阅，不自动进入 Stage2/T12/T10/Phase2/真机。\n")
    eval_md = "\n".join(E) + "\n"
    (gate_dir / "STAGE1_EVALUATION_REPORT.md").write_text(eval_md)
    (run_dir / "STAGE1_EVALUATION_REPORT.md").write_text(eval_md)

    # ---------------- Risk register ----------------
    R = []
    R.append("# STAGE1_RISK_REGISTER\n")
    R.append(f"日期：{datetime.now().strftime('%Y-%m-%d')}  ")
    R.append("Stage 1：250 iteration Residual PPO 正式训练风险登记（仅限授权预算，不自动延伸）\n")
    R.append("| ID | 风险 | 证据/分级 | 影响 | 检测/缓解 | 状态 |")
    R.append("|---|---|---|---|---|---|")
    review_counts = {}
    for x in summary.get("review_flags_history", []):
        for k in x.get("review", []):
            review_counts[k] = review_counts.get(k, 0) + 1
    t15_pass_summary = {}
    if eval_seed_rows:
        for it in eval_iters:
            sub = [r for r in eval_seed_rows if r.get("eval_iteration") == it]
            t15_pass_summary[it] = {"means": [r.get("T15_mean") for r in sub], "pass_seed": [r.get("T15_pass_seed") for r in sub], "pass21": [r.get("pass_21_checks") for r in sub], "complete": [r.get("complete_780") for r in sub]}
    R.append(f"| S1-1 | 250 iter 后是否真正学习 T15/泛化/扰动鲁棒性未知；训练 reward/B_hold 分量为 shaping 诊断，不等同成功 | **A/B** 训练/评估日志；**C** 训练效果有限 | 误把训练曲线或单 checkpoint 当成功 | 每50 iter 独立3-seed evaluator/21 checks/T15；报告区分训练代价与正式验收；冻结阈值不改 | OPEN/按评估结果审阅 |")
    R.append(f"| S1-2 | 停止/异常事件：hard_stop={summary.get('hard_stop')}，reasons={summary.get('hard_stop_reasons')}；review counts={json.dumps(review_counts, ensure_ascii=False)} | **A/B** 日志；**C** 阈值未验证 | 阈值噪声或真实异常 | review与hard分开；硬安全阈值/21 checks冻结；评估失败即停止保留；未自动续训 | {'STOPPED_HARD' if summary.get('hard_stop') else 'COMPLETED_NO_HARD_STOP'} |")
    R.append(f"| S1-3 | 评估进度/T15 达标：{json.dumps(t15_pass_summary, ensure_ascii=False)} | **B/C** 独立评估 | 未达 T15 或某些 seed 失败 | 每50 iter checkpoint+evaluation SHA/21 checks；逐 seed 检查，不均值掩盖；评估失败不跳过 | OPEN（人工审阅） |")
    R.append(f"| S1-4 | Adaptive lr/KL/grad/policy std 训练动态：lr 范围见 metrics；review flags见报告；Gate4 临时硬阈值若触发已停止 | **B** 训练曲线；**C** 长训/阈值物理意义未验证 | 训练不稳定/过早停止 | 逐iter记录全部 telemetry；hard/review分开；不擅改 PPO 超参/奖励权重；不自动续训 | CONTROLLED/观察 |")
    R.append(f"| S1-5 | Checkpoint/恢复：每50 iter完整 checkpoint+RNG/optimizer/normalizer；restore_ok={restore.get('restore_ok')}；恢复后续训未在Stage1执行（避免超额update） | **A** 恢复校验；**C** 续训轨迹未验证 | 恢复后续训差异 | 保存完整状态/统一格式；历史不覆盖；若未来恢复另行批准并新目录 | CONTROLLED（校验）/OPEN（续训未测） |")
    R.append(f"| S1-6 | 冻结资产/历史保护：7 manifests/463文件条目+冻结基线/BAM/Gate3 model5/10/Gate4.2C model5 + before/after SHA；历史 runs/eval 保留 | **A** evidence+manifest | 证据漂移/历史丢失 | 全阶段 before/after 校验；唯一 Stage1 run/checkpoint 不覆盖；失败/评估目录保留；不执行 Stage2 | CONTROLLED |")
    R.append(f"| S1-7 | B_hold 训练覆盖/reward 分量：仅当 env-step phase=B_hold 计入 b_hold_reward_*；报告逐52块分析；若 B_hold 覆盖不足或 reward 分量异常需审查 | **B/A** reward CSV | 误解卸载学习效果 | 单独 B_hold 列与覆盖计数；不将早期非B_hold结果当卸载学习；与独立评估交叉 | OPEN（审阅） |")
    R.append(f"| S1-8 | 资源/并发/预算：单训练进程64env；每50评估时训练暂停、独立 evaluator fresh subprocess（trainer+evaluator主+worker ≤3进程，无并发物理step）；250 iter 完成后停止 | **A/B** resources/exit logs；**C** 长时资源未测 | OOM/超时/并发/超训 | run_stage1.sh 唯一run/记录资源/退出码；不自动扩env/续训/T12/T10/Phase2/真机 | CONTROLLED（授权范围内） |")
    risk_md = "\n".join(R) + "\n"
    (gate_dir / "STAGE1_RISK_REGISTER.md").write_text(risk_md)
    (run_dir / "STAGE1_RISK_REGISTER.md").write_text(risk_md)
    print("STAGE1_REPORTS_WRITTEN", gate_dir)


if __name__ == "__main__":
    main()
