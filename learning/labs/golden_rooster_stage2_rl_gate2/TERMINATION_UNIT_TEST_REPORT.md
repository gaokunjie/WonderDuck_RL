# TERMINATION_UNIT_TEST_REPORT

日期：2026-12-30  
Gate：Gate 2（Phase 1 终止条件实现与单元测试；**未修改阈值；未启动 PPO/训练/真机；Phase 2 未实现**）  
实现：`terminations.py`；测试：`tests/test_terminations.py`；机器结果：`analysis/termination_test_summary.json`

## 1. 范围与口径

- 本阶段仅实现 **Phase 1**：左右足均要求保持接触（`phase1_both_feet_contact=True`）；**Phase 2 真正右足离地/接触窗口调度显式未实现**，调用 `phase1_both_feet_contact=False` 会直接抛 `ValueError`（测试确认）。
- 所有阈值保持原始/冻结口径，不放宽：
  - tilt `> 35°`（等于35°通过；官方 `max_tilt_le_35deg`）；
  - soft margin 实际关节位置 `< 0.03 rad` 终止（等于0.03通过；官方 `soft_margin_ge_0p03rad`）；
  - physical margin `<= 0` 终止（官方 `min_physical_margin_gt_0`）；
  - B_hold 左足 COM margin `< 0 mm` 终止（官方 hold min≥0；仅 phase==B_hold 检查，不在 A/init 误用左足 margin）；
  - torque ratio `> 0.30` 终止（等于0.30通过；官方≤0.30）；
  - 99% saturation count `> 0` 终止；
  - 滑移 `max(lslip, rslip) > 5 mm` 终止（等于5mm通过）；
  - 非足身体触地 `other_contact_count > 0`、自碰撞 `self_collision_found > 0`；
  - 非有限状态：核心状态/接触/限位字段 NaN/Inf 或 `finite` flag false；
  - 正常 780 步 `time_out` 与 safety 终止分开返回（`safety_terminated` / `time_out` / `done`），不把正常结束当摔倒。
- 注意：这里的 soft margin 是**实际关节位置** `q_act` 相对 `soft_joint_pos_limits`（factor0.9）的余量，与冻结 target clip 0.02 rad 不同（安全审计见 `RESIDUAL_SAFETY_AUDIT.md`）。

## 2. 终止条件实现汇总

`evaluate_terminations(measure, phase_ids=..., step=..., prev_measure=...)` 返回：

- `safety`: dict reason -> `(N,) bool`，12 个独立原因；
- `safety_terminated`: any safety reason；
- `time_out`: `step >= 780`（默认 max_steps=780）；
- `done = safety_terminated | time_out`；
- `reasons`: per-env reason list（含 `time_out_780`）；
- `thresholds`: 记录全部实际使用阈值与 `phase1_both_feet_contact=True`。

| reason | 条件 | 变量/阶段 | 备注 |
|---|---|---|---|
| `tilt_gt_35deg` | `tilt_deg > 35` | 实际姿态；post-step | 若未提供 `tilt_deg` 用 `rpy_deg` 按 Gate1 公式计算（`acos(cos roll*cos pitch)`） |
| `non_foot_body_ground_contact` | `other_count > 0` | 非足身体接触；post-step | 与官方 `no_other_body_ground_contact` |
| `self_collision` | `self_collision_found > 0` | 自碰撞；post-step | 与官方 `no_self_collision_sensor` |
| `unexpected_contact_loss` | Phase1 `left_count<=0 or right_count<=0` | 接触状态；post-step | Phase1 双足全程接触要求；不判断 hover 为接触丢失（hover单独指标） |
| `reimpact` | `prev_cnt==0→curr_cnt>0` 或 `prev_fn<=1e-6→curr_fn>0.05*W`（左右足任一） | 前一控制步 vs 当前测量 | phase1 step<=1 不触发（reset 首次接触获取非 reimpact）；阈值 `0.05*W`，W=7.6551N |
| `physical_joint_limit_violation` | `joint_min_margin <= 0` | 实际物理限位；post-step | 官方 `min_physical_margin_gt_0` |
| `soft_margin_lt_0p03rad` | 实际 soft margin `<0.03`（per-joint取min） | 实际关节 soft limit；post-step | 官方 soft checks 同阈值；0.03安全 |
| `b_hold_left_com_margin_lt_0mm` | phase==`B_hold` 且 `com_margin_left_mm<0` | 实际 COM 左足支撑 margin；post-step | A_hold/init 等非B_hold不触发（即使左足only margin为负） |
| `nonfinite_state` | 核心字段 NaN/Inf 或 `finite=False` | 实际状态；post-step | 检查核心 `NONFINITE_STATE_KEYS`（不因可选诊断字段如未定义CoP的NaN误触发） |
| `torque_ratio_gt_0p30` | `max_ratio > 0.30` | actuator max ratio；post-step | 等于0.30安全 |
| `saturation_99` | `actuator_sat99 > 0` | 执行器99%饱和计数；post-step | 官方 `no_actuator_saturation_99` |
| `slip_gt_5mm` | `max(lslip,rslip) > 5.0` | 足端滑移；post-step | 等于5.0mm安全 |
| `time_out_780` | `step >= 780` | 控制步计数；正常结束 | 与 safety 分开，正常安全时 `safety=False,time_out=True,reasons=['time_out_780']` |

## 3. 测试命令与结果

命令（在 `golden_rooster_stage2_rl_gate2/`）：`python tests/test_terminations.py`
结果：**TERMINATION_TESTS_PASS=True，32/32 tests pass**（`analysis/termination_test_summary.json`）

覆盖测试：

- baseline safe → 无 reason；
- `tilt_gt_35`（35.001终止，35.000安全，rpy计算>35终止）；
- `non_foot_body_ground_contact`、`self_collision`；
- `left_contact_loss`、`right_contact_loss`（Phase1 双足接触要求）；
- `reimpact_count_0_to_positive`、`reimpact_force_tiny_to_gt_5pctBW`、`no_reimpact_when_contact_persistent`；
- `physical_joint_limit_eq0_violation`、`physical_joint_limit_negative`；
- `soft_margin_lt_0p03`（0.0299终止，0.0300安全，per-joint min 0.02终止）；
- `b_hold_left_com_margin_negative`（-0.01终止）、`b_hold_left_com_margin_zero_safe`（0安全）、`a_hold_left_only_margin_negative_allowed`（A_hold负margin不误触发）；
- `nonfinite_nan_joint`、`nonfinite_inf_com`、`nonfinite_flag_false`；
- `torque_ratio_gt_0p30`（0.3001终止，0.3000安全）；
- `saturation_99`（1终止）；
- `slip_left_gt_5mm`、`slip_right_gt_5mm`（5.001终止，5.0安全）；
- `normal_timeout_at_780`（step779 none，step780 safety false/time_out true/done true/reasons `['time_out_780']`）；
- `multiple_reasons_combined`（tilt+saturation 同时列出）；
- `thresholds_recorded`（全部阈值与 Phase1 接触标志记录正确）；
- `phase2_contact_schedule_not_implemented`（关闭 Phase1 双足接触模式抛错，确认本阶段未实现 Phase2）。

## 4. 与安全审计/评估的衔接

- `evaluate_terminations` 只做**实际位置/实际接触/实际状态**的安全判定，不修改物理、不修改控制器目标、不修改官方 checks。
- 冻结 target clip 0.02 rad / rate limiter 0.04 rad 在 controller 目标侧；termination 的 soft<0.03 在 post-step actual 侧，二者同时保留且不矛盾（详见 `RESIDUAL_SAFETY_AUDIT.md`）。
- `evaluator.py` 独立复算原始21 checks（包括 `soft_min`、torque、slip、return等），不使用 termination 代码替代 evaluation；训练失败/终止 run 应保留，不得修改阈值。
- `step<=1` 初始接触获取不作为 reimpact；实际训练 env 从 reset 后首个 post-step 开始提供 `prev_measure`（或 step1 prev=None），避免 reset 误判。

## 5. 限制与风险

1. Phase2 真正离地未实现；Phase2 需重新定义 expected-contact 窗口/reimpact 规则，且处理与原21 checks轻接触项的冲突；本轮未删除/修改原检查。
2. 终止检查依赖调用方传入正确字段（如 `com_margin_left_mm`、`lslip_mm/rslip_mm` 等）；实际 env wrapper 必须像 Gate1 logger 一样计算 support polygon/slip 后传入，不能留空伪造。
3. `nonfinite_state` 检查核心状态字段 + 显式 finite flag，不扫描所有诊断字段以避免可选 NaN 诊断误报；若 wrapper 有额外关键状态应加入 `NONFINITE_STATE_KEYS`。
4. 本阶段没有启动 PPO；终止逻辑尚未在真实训练分布中验证，只完成单元测试。

## 6. 文件 SHA 与 Git commit

| 文件 | SHA256 |
|---|---|
| `terminations.py` | `d070866ae7c0ef774fd1722e1b0aa5ec6ea8e5eaf2c3bcc37c8ed5719a7090b6` |
| `tests/test_terminations.py` | `14f968439d68bba85ad408ee324320b34b4144594f10560de88edd9b4c658e7e` |
| `analysis/termination_test_summary.json` | `5666e37572fda061576f89480fe5684fbb63dae0145fa4775402b6348066bad2` |

- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate1 docs commit `1fcdb6a0edd1d2ebb74d514b85bfa6c4429c0c0a`；Gate2 docs commit `45da33c7b7395bc866ed80260bf564180936afa6`。
- 完整 SHA 清单：`gate2_manifest.json`。

**Gate 2 termination 单元测试通过；未启动训练；等待下一阶段批准。**
