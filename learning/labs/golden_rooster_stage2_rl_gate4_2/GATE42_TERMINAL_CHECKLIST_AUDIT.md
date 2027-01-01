# GATE42_TERMINAL_CHECKLIST_AUDIT

日期：2026-12-31  
Gate：Gate 4.2（20 项 Terminal Checklist 在线累加器与独立 evaluator 对拍）  
实现：`terminal_checklist.py`；测试：`tests/test_terminal_checklist.py`（9 tests）  
证据：`analysis/gate42_terminal_checklist_audit.json`、`runs/residual0_64env_20261231_110923_seed1001_env64/{episodes.json,episodes.csv,per_env_21_checks.csv}`、冻结基线 `golden_rooster_stage2_lm1b/runs/repro_nominal_seed{0,1,2}/{metrics.csv,summary.json}`、Gate3 `eval/...model10` rows

> 证据分级：**A** 代码/测试/离线对拍；**B** 真实仿真观察；**C** 训练长时/扰动未验证；**D** 后续建议。  
> 原始 21 checks 及其阈值、Gate2 evaluator 代码、Gate4.1 reward_v1 均未修改。

## 1. 在线累加器实现（A）

`TerminalChecklistAccumulator(num_envs, weight_n, max_steps=780)` 为每个 env 独立维护：
- `step_count`、`finite_all`、`soft_min_whole`、`soft_min_hold`、`lhr_soft_min_hold`、`phys_min`、`torque_max`、`sat99_any`、`other_any`、`self_any`、`tilt_max`、`lslip_max`、`rslip_max`、`contact_loss_any`、`reimpact_any`；
- B_hold 子集累计：`hold_steps`、`hold_com_sum`、`hold_com_min`；
- 末步入回检查值：final COM x/y、roll/pitch、left/right_fn、left/right count；
- prev counts/forces 用于 reimpact 比较（episode 首步/reset 后首步屏蔽，与 Gate2/Gate4.1 一致）；
- 初始 COM x/y 在 env reset/auto-reset 时从 HOME 状态 measurement 写入（与 Gate2 evaluator `initial` 一致）。

每步 `update()` 更新全部累计量，返回 partial raw values；`get_checks(terminated, truncated)` 返回**固定20键** dict（断言 key 顺序与 `reward_v1.REQUIRED_TERMINAL_RETURN_CHECKS` 完全一致）。`checks_all_true()` 若发现缺键/多键抛 `KeyError`（fail-closed），绝不静默遗漏；reward_v1 的 `terminal_return_checks_passed` 本身也缺项/False 拒绝 +5 bonus。Env 仅在 `is_terminal = truncated & ~safety_terminated` 且 20 项全 True 且 return phase/双足/safe/contact gate 全通过时发 terminal bonus；安全终止、未完成、任一 False 或缺失均不发。每 episode 保存完整 `terminal_checks`（20 bool）、`terminal_checks_failed` 与 raw values；真实 64env 还保存 `episodes.csv/json` 与 per-env 21 checks CSV。

`soft_min_rad` 使用 measurement `soft_min_margin`（实际关节位置相对 soft limits）；`lhr_soft_rad` 用实际 joint_pos/soft limits 的 left_hip_roll 余量（与 Gate2 evaluator 同法）；`tilt_deg` 用 `arccos(cos roll*cos pitch)`（Gate3 eval row 同法）；`finite_step` 在 env 中检查 com/rpy/joint_pos/joint_vel 均有限（比 evaluator row finite 的 com/rpy 更严格，fail-closed；基线/真实运行全 finite 无差异）；`weight_n` 使用 env 实测 `sum(body_mass)*9.81=7.6551354N`（与 evaluator 同口径）。

## 2. 20 项与原始 21 checks 对应关系及差异（A）

| # | Terminal checklist 项 | 对应原始21 checks | 差异/说明 |
|---:|---|---|---|
| 1 | `complete_780` | （无直接21 check；evaluator `step_count_matches_expected`/complete_780） | episode完整性前提；不完成时21项按契约全false |
| 2 | `timeout_not_safety_termination` | （无直接21 check；evaluator `terminated_safety`/timeout） | 安全终止不算正常返回 |
| 3 | `both_feet_contact_force_final` | `return_center_both_feet_contact` | 要求末步左右 fn>max(0.05W,1e-6)N 且 count>0；旧 Gate3 简化奖励漏 force 阈值 |
| 4 | `com_xy_residual_le_2mm` | `return_center_x_residual_le_2mm` + `return_center_y_residual_le_2mm` | checklist 合并 x/y 两项 |
| 5 | `roll_pitch_le_3deg_final` | `return_center_roll_le_3deg` + `return_center_pitch_le_3deg` | checklist 合并 roll/pitch 两项 |
| 6 | `whole_soft_margin_ge_0p03` | `all_joint_soft_margin_ge_0p03rad_whole_run`（并蕴含 hold soft check） | 覆盖 whole；hold soft 由 whole 蕴含 |
| 7 | `hold_left_hip_roll_soft_ge_0p03` | `left_hip_roll_soft_margin_ge_0p03rad` | 1:1 |
| 8 | `physical_margin_gt_0` | `min_physical_margin_gt_0` | 1:1 |
| 9 | `max_torque_ratio_le_0p30` | `max_torque_ratio_le_0p30` | 1:1 |
| 10 | `sat99_count_zero` | `no_actuator_saturation_99` | 1:1 |
| 11 | `other_body_contact_zero` | `no_other_body_ground_contact` | 1:1 |
| 12 | `self_collision_zero` | `no_self_collision_sensor` | 1:1 |
| 13 | `finite_all_steps` | `no_nan_or_nonfinite` | evaluator 用 row finite（com/rpy）；在线检查 core finite 更严格，fail-closed |
| 14 | `tilt_max_le_35deg` | `max_tilt_le_35deg` | 1:1 |
| 15 | `slip_left_le_5mm` | `max_slip_le_5mm`（左分量） | 官方为 max(left,right)≤5；checklist 拆左右两项 |
| 16 | `slip_right_le_5mm` | `max_slip_le_5mm`（右分量） | 同上；left&right 同时 true 等价官方 max≤5 |
| 17 | `no_contact_loss_whole` | （无直接21 check；safety termination `unexpected_contact_loss`；T15 contact diagnostics） | 额外安全/完整性项，非21项 |
| 18 | `no_reimpact_whole` | （无直接21 check；safety termination `reimpact`） | 额外安全/完整性项，首步屏蔽 |
| 19 | `hold_com_margin_min_ge_0mm` | `hold_com_margin_min_ge_0mm` | 1:1 |
| 20 | `hold_com_margin_mean_ge_1mm` | `hold_com_margin_mean_ge_1p0mm` | 1:1；旧 Gate3 简化终末奖励遗漏此项 |

**原始21 checks 不在20项清单中的项**（4项）：
- `hold_right_load_lt_50pct_bw`、`hold_left_is_primary_support_gt_50pct`、`hold_right_foot_in_contact_light`：负载/支撑性能类检查，按设计不进入“return-safety terminal bonus”清单；T15/正式评估仍由完整 evaluator 检查。
- `all_joint_soft_margin_ge_0p03rad`（hold soft）：由 `whole_soft_margin_ge_0p03` 蕴含（whole min≥0.03 则 hold min≥0.03），无单独 checklist 项。

**20项清单不在原始21 checks 中的项**（4项）：`complete_780`、`timeout_not_safety_termination`、`no_contact_loss_whole`、`no_reimpact_whole`（episode完整性/额外安全约束；不是对原21 checks 的修改或替代）。

## 3. 逐项对拍结果（A/B）

1. **冻结 adj6 基线 seeds0/1/2**（`repro_nominal_seed{0,1,2}/metrics.csv` + summary initial，weight_n=7.6551354）：row-based 20项全部 true；与 Gate2 `evaluator.evaluate_rows` official_21 映射对比 **mismatches=[]（3/3 seeds）**。`tests/test_terminal_checklist.py` 同时用在线 accumulator 逐步输入 780 行，在线结果与 row-based 20项完全一致，且 `reward_v1.terminal_return_checks_passed` 通过。
2. **Gate3 smoke model10 eval rows seeds0/1/2**：20项全部 true；映射对比 mismatches=[]（3/3 seeds）；注意这些数据只是 evaluator 接口冒烟记录，不构成 T15 成功。
3. **真实 64env residual=0 主运行**（`runs/residual0_64env_20261231_110923_seed1001_env64`）：
   - 64 个 env 的在线 terminal_checks 全部 20/20 true（`online_terminal_pass=64`，`terminal_checks_failed=[]`）；
   - 对每个 env 从真实诊断行（780 行）独立调用冻结 Gate2 `evaluate_rows`，得到 official_21；`compare_checklist_to_evaluator` 对 64/64 env 全部 **no mismatches**（`terminal_checks_evaluated_count=64`, `terminal_checklist_all_match_evaluator=True`）；
   - 每个 env 原始21 checks 全部 true（64/64），与冻结基线（seeds0/1/2 均21/21 true）结果一致；`per_env_21_checks.csv` 保存64行×21项逐 env bool。
4. **合成逐项失败测试**（`test_terminal_checklist.py`）：对20项逐项注入失败条件（截短780→`complete_780` false、末步左力0.2N→最终力false、COM偏移3mm、roll4°、soft0.02、hold lhr0.02、phys=0、torque0.31、sat1、other1、self1、finite false、tilt36、slip5.1、contact loss、reimpact、COM margin -0.1、hold margin mean0.5等），每一项都能独立置 false；对应映射 evaluator 检查同向；`reward_v1.terminal_return_checks_passed` 对缺项/False 均拒绝 +5；`checks_all_true` 对缺失/多余键抛错，不静默漏项。
5. **真实非零 residual 1env 运行**：完整780步，online 20项全部 true 且与 evaluator 映射无误配（`terminal_checklist_all_match_evaluator=True`）。

## 4. 局限与结论（B/C/D）

- **A**：20项定义与 reward_v1 完全一致；在线累加器逐项独立记录；基线/model10/真实64env/非零1env 四组对拍全部一致；缺项/失败 fail-closed；原21 checks 与阈值未改。
- **B**：真实 64env residual=0 运行中所有 env 通过 20/20 与 21/21；无语义漏项。
- **C**：若未来训练出现非安全但检查失败（如 hold COM mean<1、末步力阈值）、online core finite 与 evaluator row finite 差异场景、或长期漂移，尚未在训练中验证；在线累加器与 evaluator 的定义一致性依赖未来代码变更同步维护。
- **D**：训练集成保持本模块只读/版本锁定；任何新增检查项需同时更新 reward_v1/terminal_checklist/evaluator 对应关系与测试，不得静默修改原21 checks/阈值；terminal bonus 仍不替代独立 evaluator。
