# RESIDUAL_INTERFACE_REPORT

日期：2026-12-30  
Gate：Gate 2（Residual PPO 环境接口；**未启动 PPO / 训练 / 64 env smoke / 256 env pilot / Phase2 / 真机**）  
独立工作目录：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate2/`

## 1. 基线保护与文件边界

- Gate 1 目录 `learning/labs/golden_rooster_stage2_rl/` 全部文件只读使用，**Gate 2 开始前/结束后 SHA 逐项一致**（13 个文件，含 `controller_batch.py`、`tests/*.py`、`ZERO_RESIDUAL_STEP_ERRORS.csv`、`analysis/*.json`、三份 Gate1 报告；见 `analysis/gate1_sha_verification.json`）。
- 冻结基线（`dbe5707ae5b47ce327db9d3dead10b46402d0695`）：
  - `controller_robust.py` `4cfbfb21…`、`target_trimmed_small4_adj6.json` `0cec7e07…`、`ff_b_trimmed_small4.json` `2062bea4…`、`wonderduck.json` `dc24ebc6…` 未修改。
- 官方 WonderDuck 任务、21 项 checks、安全阈值未修改；Gate1 测试/报告未修改。
- Gate 2 新代码/测试/报告/产物全部位于 `golden_rooster_stage2_rl_gate2/`。

## 2. 实现文件

| 文件 | 作用 |
|---|---|
| `residual_controller.py` | `ResidualAdj6BatchController`：只读复制 Gate1 `controller_batch.py` 的 adj6 实现并加入 residual hook 与 8 项审计日志；Gate1 原文件未改 |
| `residual_env_interface.py` | `ResidualEnvInterface`：observation/action/controller 组合接口（纯接口，无 PPO/trainer） |
| `observations.py` | 独立 actor59D / privileged19D / critic78D observation builder |
| `rewards.py` | 独立、可分别记录/测试的 reward components |
| `terminations.py` | Phase1 终止条件（含正常780步 time_out；不实现 Phase2） |
| `evaluator.py` | 独立 evaluator：原始21 checks + 单独 L-M1b/安全指标 |
| `safety_audit.py` | limit/margin/clip/rate-limiter/bias 数学审计 |
| `env_utils.py` | Gate2 测试用官方 stand/BAM env 构造与 HOME/support polygon helper |
| `tests/test_*.py` | 接口、观测、奖励、终止、安全、evaluator、zero-residual、组合 smoke 测试 |

## 3. Residual action 接口

### 3.1 映射定义

14 关节顺序与 Gate1 完全一致：

```
0 left_hip_yaw, 1 left_hip_roll, 2 left_hip_pitch, 3 left_knee, 4 left_ankle,
5 neck_pitch, 6 head_pitch, 7 head_yaw, 8 head_roll,
9 right_hip_yaw, 10 right_hip_roll, 11 right_hip_pitch, 12 right_knee, 13 right_ankle
```

- 策略网络输出 `raw residual`：`a_raw ∈ R^{N×14}`（无界实数）。
- 截断动作：`u = clamp(a_raw, -1.0, +1.0) ∈ [-1,1]^14`。
- 物理修正：`Δq = 0.01 rad × u`（逐关节，rad）。
- 注入位置：`q_base_pre` **之后**、冻结 soft clip（`soft_lo+0.02 / soft_hi-0.02`）、physical clip（`phys_lo/phys_hi`）和冻结 rate limiter（`max_target_step=0.04 rad/step`）**之前**。
- `q_base_pre` 是冻结 adj6 基础控制器完成全部原始目标生成（schedule phase、q10/qH、a_lhr_bias、B/A_return/center 反馈、外环 P/I 与 comp、FF_b）后的目标，**不含**冻结 safety clip/rate limiter，也不含残差。

### 3.2 精确计算链（每个控制步，逐 env 独立）

```
q_base_pre          = frozen base target (after feedback, comp, FF_b)
u                   = clamp(residual_raw, -1, 1)
Δq                  = 0.01 * u
q_after_residual    = q_base_pre + Δq
q_after_safety_clip = clamp(clamp(q_after_residual, S_lo+0.02, S_hi-0.02), P_lo, P_hi)
q_des_final         = q_prev + clamp(q_after_safety_clip - q_prev, -0.04, +0.04)
rate_limiter_triggered = abs(q_after_safety_clip - q_prev) > 0.04
raw_action          = (q_des_final - action_offset + encoder_bias) / action_scale
```

- `q_prev` 为该 env 上一步的 `q_des_final`（`applied_prev`，初值 HOME）。
- `raw_action` 再经官方 `JointPositionAction`：`processed = raw*1.0 + offset`，`target = processed - encoder_bias`，即 BAM 收到的目标等于 `q_des_final`（浮点误差 ≤7.45e-9 rad）。
- `q_after_safety_clip` 对应 Gate1 的 `target_final`；`q_des_final` 对应 Gate1 的 `applied`。
- 残差为 0（或 `None`）时，`q_after_residual == q_base_pre`，后续与 Gate1 完全等价。

### 3.3 必须记录的 8 项字段（全部在 `compute_step` 返回 dict 中，逐 env 14维）

| # | 字段 | 定义 | 形状/dtype |
|---:|---|---|---|
| 1 | `residual_raw_action` | 网络原始 residual `a_raw` | `(N,14) float32` |
| 2 | `residual_clipped_action` | `u = clamp(a_raw,-1,1)` | `(N,14) float32` |
| 3 | `residual_delta_q` | `Δq = 0.01*u` rad | `(N,14) float32` |
| 4 | `q_base_pre` | 冻结基础控制器 target（comp/FF 后、safety clip 前） | `(N,14) float32` |
| 5 | `q_after_residual` | `q_base_pre + Δq` | `(N,14) float32` |
| 6 | `q_after_safety_clip` | 冻结 soft clip + physical clip 后 | `(N,14) float32` |
| 7 | `q_des_final` | 冻结 rate limiter 后最终目标 | `(N,14) float32` |
| 8 | `rate_limiter_triggered` | `abs(q_after_safety_clip - q_prev) > 0.04` | `(N,14) bool` |

附加：`residual_finite`（`(N,) bool`，原始 residual 是否 finite）、Gate1 兼容 alias `raw_action/target_final/applied/rate_limited`、以及原控制器完整内部状态日志保留。

### 3.4 不修改的范围约束与验证

残差注入在**全部原始控制器反馈、积分、anchor、phase 状态更新之后**，不反馈进基础控制器内部。`tests/test_residual_interface.py` 用 780 步合成 measurement 对比同一输入的 `residual=0` 与含残差（含 ±1 截断、±10 大残差、步进残差）：
- phase/phase_id/step_idx、sA/sB、prev_phase_id、anchor/ar_anchor 全部字段、int_pre/int_err、comp_preclip/comp_clipped、obs_off/load_est、sag_app/lat_app/sag_prev/lat_prev、q_des_base、q_base_pre 与残差=0 版最大误差全部 **0.0**（mismatch 全 0）；
- `residual_clipped_action` 与 clamp 误差 0.0；`Δq` 与 `0.01*u` 误差 0.0；`q_after_residual` 误差 0.0；`q_after_safety_clip` 与冻结 clip 误差 0.0；`q_des_final` 与冻结 rate limiter 误差 0.0；`rate_limiter_triggered` 标志 mismatch 0；`raw_action` 逆映射误差 0.0；
- 大残差下目标仍 100% 在 target box/physical box 内（violation_max=0）；单步目标变化最大 `0.040000021` rad（float32，容差内 ≤0.04+1e-6）；
- 残差效果最大 `0.010000005` rad（0.01 rad × clipped limit），clipped entries 114 个，rate limiter 触发步 8 个；残差=0 与显式 zeros tensor 输出 max diff 0.0；
- **结论：残差无法绕过任何冻结安全约束，也不改变原控制器反馈/phase/anchor/积分状态。**

### 3.5 组合接口（不启动 PPO）

`residual_env_interface.py` 定义 `ResidualEnvInterface`：
- `current_phase_info()` 从 per-env `step_idx` 取 phase one-hot 输入、sA/sB；
- `actor_observation(measure)` 构建 59D actor obs（含上一控制步实际执行 clipped residual；joint_pos 使用 encoder bias 传感器视图，与官方 actor 合同一致）；
- `critic_observation(measure)` 构建 actor59+privileged19=78D，特权字段与 actor 严格分离；
- `compute_action(measure, residual_raw)` 调用 `ResidualAdj6BatchController.compute_step`，更新 `last_residual` 与 per-env step_count，返回全部日志字段；
- `reset(env_ids)` 同步重置 controller 与该接口 history。
- `tests/test_env_interface.py`：单 env 3 个控制步组合 smoke（非 PPO、非 64 env）：actor shape (1,59)、critic (1,78)、finite、phase one-hot、last_residual 初始0且非零残差后反映实际 clipped u、3步动作 finite、无 safety/timeout——全部通过。

## 4. 测试命令与结果

| 命令（在 `golden_rooster_stage2_rl_gate2/` 下） | 结果 |
|---|---|
| `python tests/test_residual_interface.py` | **PASS**；`RESIDUAL_INTERFACE_PASS=True`；JSON `analysis/residual_interface_summary.json` |
| `python tests/test_env_interface.py` | **PASS**；`ENV_INTERFACE_SMOKE_PASS=True`；`analysis/env_interface_smoke.json` |
| `python tests/test_safety_audit.py` | **PASS**（详见 `RESIDUAL_SAFETY_AUDIT.md`） |
| `python tests/test_zero_residual_regression.py --seeds 0 1 2` | **PASS**（详见 `ZERO_RESIDUAL_REGRESSION_REPORT.md`） |
| `python tests/test_observations.py` | **PASS**（详见 `OBSERVATION_CONTRACT.md`） |
| `python tests/test_rewards.py` | **PASS** 30/30（详见 `REWARD_UNIT_TEST_REPORT.md`） |
| `python tests/test_terminations.py` | **PASS** 32/32（详见 `TERMINATION_UNIT_TEST_REPORT.md`） |
| `python tests/test_evaluator.py` | **PASS**（详见 evaluator 相关报告/JSON） |

未执行：PPO trainer、64 env smoke、256 env pilot、正式训练、Phase2 离地、真机。

## 5. 已知限制与潜在风险

1. 本阶段只提供接口/组件与单元/回归测试，**没有** PPO 训练、采样、优化器或训练策略；接口中的 reward/termination/obs 尚未经训练验证。
2. `ResidualEnvInterface` 不拥有模拟步进/auto-reset 循环；未来 PPO trainer 必须在 env reset 时同时同步 controller/interface 的 per-env state（参见 Gate1 reset 测试）。
3. 残差最大 0.01 rad 且 clip/rate-limit 可能吸收部分修正；实际 load/物理响应需后续训练/评估确认，不得假设线性。
4. `test_env_interface.py` 仅单env 3步 smoke，不是性能/稳定性评估。
5. Phase2 真正右足离地不在本阶段实现；Phase2 与原21 checks的接触项冲突仍留待后续阶段独立冻结规范。
6. reward 初稿权重仅设计参数，不是训练后结论；不得据此宣称奖励/策略已验证。

## 6. 文件 SHA 与 Git commit

| 文件 | SHA256 |
|---|---|
| `residual_controller.py` | `fb3edfc30b741a010f939dc4c97010644e5911f5526eb3b551e2e1620a0aa4b5` |
| `residual_env_interface.py` | `048102882c5e14490745153508bf9c81537b119ce13fc12d955c2013c48ac189` |
| `tests/test_residual_interface.py` | `6d6cf6a7626c4dbfada0d931ca72fe0c92dde0fcdd21e7aef26799a63d7b056d` |
| `tests/test_env_interface.py` | `b6d0d753cab48901d499445f1c7b5fdb871c64a4c7c92f296ea09dd499919a45` |
| `analysis/residual_interface_summary.json` | `932e43f1d494c91821e1c2300e419891a703d0ecf12b0d5338ac6b87ae0e6d38` |
| `analysis/env_interface_smoke.json` | `a7fbcd8034a5ad8518bc45e22cf9f52777b227f309105e7ea8b3100824f05295` |
| Gate1 `controller_batch.py`（未改） | `ce25aaabd5f9c02d5a64c0af3998235382a604b816a794e6a221e70a018fa7ef` |

- 冻结基线 commit：`dbe5707ae5b47ce327db9d3dead10b46402d0695`
- Gate1 文档 commit：`1fcdb6a0edd1d2ebb74d514b85bfa6c4429c0c0a`
- Gate2 文档 commit：`45da33c7b7395bc866ed80260bf564180936afa6`
- 完整文件清单/SHA：`gate2_manifest.json`

**Gate 2 已完成并停止；等待人工审阅和下一阶段批准。**
