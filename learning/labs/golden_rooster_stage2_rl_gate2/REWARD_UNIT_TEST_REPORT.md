# REWARD_UNIT_TEST_REPORT

日期：2026-12-30  
Gate：Gate 2（独立 reward components 与单元测试；**未启动 PPO/训练；权重仅为初始设计参数，未宣称训练验证**）  
实现：`rewards.py`；测试：`tests/test_rewards.py`；机器结果：`analysis/reward_test_summary.json`

## 1. 设计原则

- 每个奖励项是**独立纯函数**，可单独调用/记录/测试；`aggregate_reward_components` 只负责求和并保留 component dict，不把全部奖励藏进一个不可检查公式。
- 正式负载口径恒为：

```
right_load_BW_pct = 100 * right_fn_n / weight_n,  weight_n = sum(body_mass)*9.81 ≈ 7.6551 N
```

`right_share_feet_pct = 100 * right_fn / (left_fn + right_fn)` **只作辅助诊断**，不替代正式负载口径。
- 所有正奖励项乘 `safe_mask`；接触丢失、reimpact、摔倒或非法状态时正奖励关闭（不奖励靠离地/摔倒降低右足负载）。
- phase 通过 9 个 canonical phase ids 处理；不同 phase 使用对应 mask/支撑定义/姿态参考。
- 权重仅为初始设计初稿，尚未经过 PPO 训练验证；本报告只证明组件方向、安全门控和数学行为。

## 2. 初始权重（设计初稿，非训练结论）

| 参数 | 初值 |
|---|---:|
| `load_weight` | 4.0 |
| `peak_single_weight` | 1.0 |
| `peak_roll10_weight` | 0.5 |
| `support_weight` | 0.5 |
| `margin_weight` | 2.0 |
| `posture_weight` | 0.5 |
| `angvel_weight` | 0.15 |
| `soft_margin_weight` | 1.0 |
| `slip_left_weight` | 0.3 |
| `slip_right_weight` | 0.5 |
| `torque_weight` | 0.3 |
| `sat_weight` | 0.1 |
| `residual_smoothness_weight` | 0.10 |
| `return_weight` | 2.0 |
| `return_terminal_bonus` | 5.0 |

## 3. 各组件定义与方向

### 3.1 右足卸载 `right_load_bw_reward`
- `L = 100*right_fn/W`；`score = clamp((upper - L)/(upper - target), -1, 1)`（默认 target=15%, upper=25%）；
- phase 权重：`B_hold=1.0, B_transfer=0.25, B_return=0.5`，其他 phase=0；
- `r = weight * score * phase_weight * safe_mask`。
- 方向：`L` 降低→score/reward 提高；达到 target 后 cap 不再奖励过度卸载；`L > upper` 为负；safe_mask=False 时 0。
- 测试数值（W=7.6551）：baseline≈20.2% reward=1.9008；15% reward=3.9909；33% reward=-3.0632；低于 target 的平台一致；B_hold>B_transfer>0，A_hold/center=0。

### 3.2 单步峰值惩罚 `single_step_peak_penalty`
- `excess = relu(L - peak_soft_bw)`；`penalty = -w * phase_weight * (excess/scale_bw)^2`（默认 soft=18%, scale=5%）；不乘 safe_mask（惩罚保持生效）。
- 方向：L 更差→excess 更大→更负；低于 soft=0；A_hold phase 权重0。
- 测试：18%以下0；20%≈-2.6415；25%≈-8.5942；B_hold<B_transfer<0，A_hold=0。

### 3.3 10-step 完整滚动峰值 `rolling10_peak_penalty`
- `rolling10_complete_windows(values)` 只产生 `T-9` 个 stride-1 完整 10 步窗口均值；`T<10` 返回空（不 padding、不 wrap、不插值）。
- `rolling10_peak_penalty(last_complete_window_bw, ...)`：`window=None` 或无完整窗口返回0；窗口 shape 必须为 `(N,10)`，否则报错；`mean10=window.mean`；`penalty=-w*phase_weight*(relu(mean10-rolling_soft)/scale)^2`（默认 soft=12%,scale=5%,w=0.5）。
- 测试：T=12→3窗口均值4.5..6.5；T=9→空；窗口 length9 报错；None→0；20% window penalty≈-1.280，12%→0；A_hold=0。

### 3.4 左足支撑与 COM margin `left_support_and_com_margin_reward` + `select_com_support_margin`
- **支撑定义按 phase 选择**：
  - `B_hold` → 左足单脚支撑多边形 margin `com_margin_left_mm`，并加左足 share 项 `clamp((left_share-0.5)/0.5,0,1)`；
  - 其他 phase → 双足支撑 margin `com_margin_double_mm`；若未提供 double margin，则 margin 项为 numeric NaN/不误用左足 margin（不会用左足值冒充）；不把左足单脚 margin 用于 A/init 等双支撑期。
- `r = safe_mask * (w_support * support_term + w_margin * clamp(selected_margin/target_margin, -1, 1))`，默认 target1mm。
- 测试：B_hold 左足 margin -0.5/0.5/1.5 mm → reward -0.7/1.3/2.3（单调变好）；A_hold 下改变左足 only margin（-24 vs0）reward不变，改双支撑 margin 0.5→1.5 reward 1.0→2.0；safe_mask False→0。

### 3.5 Phase-aware 躯干姿态惩罚 `phase_aware_torso_posture_penalty`
- 每 phase 使用独立参考 `(roll_ref,pitch_ref)` 与 phase 权重：B_hold(-25.11°,3.28°)、B_transfer(-22.48°,2.59°)、B_return(-22.61°,2.10°)、A_hold(-24.77°,1.47°)、A_hold2(-24.43°,1.41°)、A_transfer(-11.63°,1.62°)、init(0,0)；**A_return/center phase权重=0**（返回姿态由独立 return_home_reward 处理，不继承 B_hold 姿态）。
- `penalty = -w * phase_weight * ((roll-ref_roll)/σ_roll)^2 + ((pitch-ref_pitch)/σ_pitch)^2) * safe_mask`（默认σ 5°/3°,w=0.5）。
- 测试：B_hold 匹配参考 penalty≈0，错配(0,0)≈-13.208；A_return/center 即使输入 B_hold 姿态或零姿态 penalty均0（明确不继承）；safe_mask 关→0。

### 3.6 角速度惩罚 `angular_velocity_penalty`
- `penalty = -w * ||ang_vel_xy||^2 / scale^2 * safe_mask`（默认 scale1 rad/s,w=0.15）。
- 测试：0→0；[0.5,0]≈-0.0375；[1.0,0.5]≈-0.1875；unsafe→0。

### 3.7 Joint soft margin `joint_soft_margin_penalty`
- 输入 per-joint soft margin `(N,14)`（或 min `(N,)` 广播）；`penalty = -w * mean_j(relu(warn_rad - m_j)^2)/scale^2`（默认 warn0.06,scale0.03,w=1.0）。
- 方向：实际 margin 更低→更负；≥warn→0；任一个关节变差→mean penalty 变负。
- 测试：0.10/0.06→0；全0.03→-1.0；只有1个关节0.02→-0.12698。

### 3.8 足端滑移 `foot_slip_penalty`
- `penalty = -w_l*(lslip/5)^2 - w_r*(rslip/5)^2`（默认 w_l=0.3,w_r=0.5,scale=5mm）。
- 测试：0→0；2mm≈-0.128；4/4.5mm≈-0.597。

### 3.9 力矩/饱和 `torque_and_saturation_penalty`
- `penalty = -w_tq*(relu(max_ratio - 0.25)/0.05)^2 - w_sat*sat99`（默认 w_tq=0.3,w_sat=0.1）。
- 测试：0.20→0；0.28→-0.108；0.35+2 sat→-1.4。

### 3.10 Residual 平滑 `residual_smoothness_penalty`
- `penalty = -w * mean((u_t - u_{t-1})^2)`（u 为归一化 residual14维；默认 w=0.10）。
- 测试：不变→0；单维改变0.5→-0.0017857；1.0→-0.0071429（与平方成比例）。

### 3.11 返回 HOME `return_home_reward`
- 仅在 `A_return`/`center` 有效：`is_ret = (phase==A_return) | (phase==center)`；必须双足接触且 safe_mask；
- `base = exp(-((x-hx)^2+(y-hy)^2)/(2*4mm^2)) * exp(-(roll^2+pitch^2)/(2*1.5deg^2))`；
- phase 权重默认 A_return=0.5、center=1.0；`r = weight*base*phase_weight*mask`（default weight2.0）；
- 若 `is_terminal & terminal_checks_pass & is_ret & both & safe` 再加 `terminal_bonus=5.0`；
- 使用自身 upright/位置容差，不使用 B_hold 姿态参考/负载 phase mask。
- 测试：B_hold=0；A_return/center 在 HOME附近 >0；远离/姿态偏差降低；lost contact=0；unsafe=0；terminal bonus 仅终步且 terminal_checks_pass=True 时加5.0。

## 4. 单元测试与结果

命令（在 `golden_rooster_stage2_rl_gate2/`）：`python tests/test_rewards.py`
结果：**REWARD_TESTS_PASS=True，30/30 tests pass**（`analysis/reward_test_summary.json`）

测试覆盖：
- `formal_right_load_BW_definition`、`feet_share_is_auxiliary_and_distinct`（正式/辅助口径区分）；
- 卸载方向、target cap、safe_mask 关闭、phase gating；
- 单步峰值方向/phase 门控；10步完整窗口计数、短序列零 padding、错误窗口长度拒绝、None窗口零惩罚、更差窗口更负；
- COM support phase selector、B_hold左足margin方向、非B_hold双支撑隔离左足margin、safe mask；
- phase-aware posture、return 不继承 B_hold posture；
- ang vel、soft margin、slip、torque/sat、residual smoothness 方向；
- return reward 仅 A_return/center、靠近/upright更好、contact/safe门控、terminal bonus；
- aggregator 保分量并求和。

## 5. 风险与未验证项

1. **这些权重仅为初始设计参数，尚未经训练验证**；不得据此宣称 reward 已通过训练或能学会卸载。
2. 目前的 reward 函数假设调用方提供 `phase_ids`、实际力/接触/COM/soft/slip/torque 等测量；训练 env wrapper 必须按 Gate2 定义提供；不把仿真特权用于 actor。
3. 部分惩罚（如峰值、slip、torque）不乘 safe_mask 而正奖励项乘 safe_mask，属有意安全设计；若 safe_mask 关闭时正负混合，训练实现应分别记录各 component。
4. 需要未来训练/评估验证 weights 量级与 reward hacking（尤其 phase weight 与 target load curriculum）；不得用训练总 reward 替代 21 checks/独立 evaluator。

## 6. 文件 SHA 与 Git commit

| 文件 | SHA256 |
|---|---|
| `rewards.py` | `e1859b6cfa98df32dbf15b1aff467d46d93aaa21a900b2f6b0e1b9e6a20d7c14` |
| `tests/test_rewards.py` | `09506abb1a06ce423c665635340b1ad469d10a149f62771fc6be7e9f195185dd` |
| `analysis/reward_test_summary.json` | `142215dee41f8b0b0450b66fe3953b07b6bad803f97ad7eb4c53eb63036ab510` |

- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate1 docs commit `1fcdb6a0edd1d2ebb74d514b85bfa6c4429c0c0a`；Gate2 docs commit `45da33c7b7395bc866ed80260bf564180936afa6`。
- 完整 SHA 清单：`gate2_manifest.json`。

**Gate 2 reward 单元测试通过；未启动训练；等待下一阶段批准。**
