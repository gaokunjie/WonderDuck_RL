# EVALUATOR_INTERFACE_REPORT（Gate 2 附加接口说明）

日期：2026-12-30  
实现：`evaluator.py`；测试：`tests/test_evaluator.py`；结果：`analysis/evaluator_test_summary.json`

## 1. 接口

- `evaluate_rows(rows, weight_n=7.6551, initial_com_xy_mm=None, max_steps=780)` 与 `evaluate_csv(path, ...)`。
- 输入为每控制步 evaluation row dict；兼容 Gate1/L-M1b field 别名（`left_fn_n/left_fn`、`left_contact_count/left_cnt`、`right_min_z_mm/right_z_mm`、`max_torque_ratio/max_ratio` 等）。不启动任何仿真/训练。
- 输出分为两部分：
  1. `official_21`（21 项原始 checks，原阈值/原实现语义；`hold_right_load_lt_50pct_bw` 保留原 **feet-share** 实现，并明确注记不是正式负载指标）；`pass_21`；
  2. 独立指标：
     - `right_load_bw`: formal `right_load_BW_pct` mean/min/median/p95/max、`single_step_peak`、`peak_step`、`rolling10_peak`（仅完整10步窗口；stride1）、`rolling10_window_count`、`steps_gt10/12/15/20`、辅助 `aux_right_share_feet_mean/peak`；
     - `contact_loss`: 左右足 whole/B_hold 缺失步数、any_loss；
     - `hover`: 左右足 z>2mm whole/B_hold steps、max z；
     - `reimpact`: whole/B_hold count 与 steps（使用 `cnt0→>0` 或 `fn≤1e-6→>0.05W` 规则，与 Gate1/Gate2 定义一致）；
     - `com_margin`: B_hold 左足 support margin mean/min/max，明确非 B_hold 不套用左足定义；
     - `slip`: L/R max，5mm official threshold；
     - `soft_margin`: hold/whole min、left_hip_roll hold min、official threshold0.03，定义实际关节位置相对 soft limits；
     - `torque_and_saturation`: max ratio、max sat99、sat99 steps；
     - `return_error`: end COM x/y、相对 initial COM residual x/y、roll/pitch、双足 end force/count、initial_com_xy。
- 不修改原始 checks/阈值；不改 `rows`/fixtures；不将 feet-share 替代 formal metric。

## 2. 测试结果

命令：`python tests/test_evaluator.py`
结果：**EVALUATOR_TESTS_PASS=True**

- 冻结 baseline seed0 `metrics.csv` + `summary.json`（只读 fixture）：`official_21` 全 true，且与冻结 summary checks dict 完全一致（`baseline_21_checks_match_frozen_summary` pass）；
- 单独的 formal `right_load_BW` 与辅助 feet-share 同时输出且可区分；基线 B_hold mean≈20.34%、峰值≈28.87%、rolling10 峰值≈23.27%、66 个完整窗口、steps_gt15=75；contact loss=0、hover=0、soft/torque/return 指标均单独输出；
- 合成事件测试：hover 1、left/right loss 各1、reimpact≥3（cnt恢复与force jump）检测正确；
- fail-closed 测试：单行 torque0.31 → `hold_torque_ratio_le_0p30` false；单行 soft0.029 → hold/whole soft checks false；`pass_21=False`，证明阈值未放宽。

## 3. 局限

- 本阶段仅接口/单元测试，未启动大规模策略评估；未来策略评估须调用此接口，不得只看训练 reward。
- 输入 rows 必须由未来 env/evaluator logger 提供完整字段（含 support margin/slip/finite 等）；缺失会报错而非默认通过。
- Phase2 真正离地需要独立评估规范；本 evaluator 仍使用原21 checks（Phase1标准）。

## 4. 文件 SHA / commit

- `evaluator.py`: `24517cdeb4307fe1d542c0b47ec08e3fb6b2ff17da77ce57b729d20c4133779d`
- `tests/test_evaluator.py`: `0cc79d4e9b0f94103055111ddaa05db8af85b9042b4c79987608d012829cd3f0`
- `analysis/evaluator_test_summary.json`: `63da52d9772d0a1b7035bb31b2ac011651fffd375352bf68799df7317b233437`
- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate1 docs commit `1fcdb6a0edd1d2ebb74d514b85bfa6c4429c0c0a`；Gate2 docs commit `45da33c7b7395bc866ed80260bf564180936afa6`。
- 完整清单：`gate2_manifest.json`。
