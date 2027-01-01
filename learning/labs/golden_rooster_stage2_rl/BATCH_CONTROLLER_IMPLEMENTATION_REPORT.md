# BATCH_CONTROLLER_IMPLEMENTATION_REPORT

日期：2026-12-30  
Gate：Gate 1（只读等价 batch 控制器移植；**未启动 PPO / 训练 / 真机 / Gate 2**）  
工作目录：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl/`

## 1. 范围与冻结基线

- 基线 Git commit：`dbe5707ae5b47ce327db9d3dead10b46402d0695`（branch `golden-rooster-stage1`）。
- Gate 1 文档提交：`1fcdb6a`（在冻结基线之上追加 Gate 1 既有结果，不修改基线代码/配置）。
- 冻结目录 `learning/labs/golden_rooster_stage2_lm1b/baseline_freeze/` 只读，未修改/覆盖/删除/重新生成；`wonderduck.json` 未修改。
- 本阶段**没有**创建 PPO trainer、没有启动训练、没有启动 64 env smoke、没有启动 Gate 2。

冻结文件 SHA256（运行前后核对一致）：

| 文件 | SHA256 |
|---|---|
| `baseline_freeze/controller_robust.py` | `4cfbfb21bc8fb52e89068eb94a2155876b73aeb5bf41297b922cfb477e09606f` |
| `baseline_freeze/target_trimmed_small4_adj6.json` | `0cec7e07d6e830545d6e9b0ad76ee5a0567324c2302c2e70f3e3bb6bbfbe2e29` |
| `baseline_freeze/ff_b_trimmed_small4.json` | `2062bea4d4cb1c9689bdc99a9607c21fbd25ede1a1a5445d27c77b5c8e711440` |
| `wonderduck.json` | `dc24ebc614f8ff7572848aab0976abe4362aab098e5a7c4d75680a21c02ba58d` |

## 2. 新文件与实现结构

| 文件 | 说明 |
|---|---|
| `controller_batch.py` | `Adj6StaticReference` + `Adj6BatchController`（只读移植） |
| `tests/run_original_with_trace.py` | 只读加载原始冻结控制器，在冻结文件第685行通过 `sys.settrace` 捕获每步内部量（不修改原文件） |
| `tests/test_zero_residual_equivalence.py` | seeds0/1/2 逐步等价 + 21 checks + L-M1b 指标，写 `ZERO_RESIDUAL_STEP_ERRORS.csv` / `analysis/zero_residual_summary.json` |
| `tests/test_measurement_replay.py` | 无动力学 measurement-replay 隔离测试 |
| `tests/test_state_reset.py` | 多环境隔离、单 env reset、anchor、连续 episode、不同 seed 重复性、真实 N=3 env reset |

## 3. 新旧控制器具体差异

### 3.1 保持不变的部分

- 14 关节顺序：`left_hip_yaw, left_hip_roll, left_hip_pitch, left_knee, left_ankle, neck_pitch, head_pitch, head_yaw, head_roll, right_hip_yaw, right_hip_roll, right_hip_pitch, right_knee, right_ankle`。
- 目标生成数学：同一冻结 `build_ik`/`make_stageB_path`/`static_ref_pose` 只读函数、同一 target/ff_b JSON、同一 schedule（780步，15.6s，50Hz控制/200Hz物理），相同 `sA/sB` quintic 插值，相同 `q10/qH`、`a_lhr_bias`、B/A_return/center 反馈公式、相同 `kp_joint=1.53929`、`ki_joint=0.70059`、`support_ki_scale=2.0254`、`int_leak=0.5`、`max_comp=0.25`、`max_target_step=0.04`、`soft_clip_margin=0.02`、`ff_b_trimmed_small4`。
- 官方动作逆映射公式保持：`raw = (applied_target - action_offset + encoder_bias) / scale`，`scale=1.0`、`offset=HOME`；BAM 执行器/延迟/摩擦/标定不变。
- Gate 1 **未实现残差注入**；`residual=0` 等价性即 batch 控制器自身生成的原始 adj6 目标。

### 3.2 为 batch 化发生的结构性变化

| 方面 | 原始冻结标量版 | Batch 版 | 等价性处理 |
|---|---|---|---|
| env 数 | 固定 `num_envs=1` | 任意 `N`，状态张量为 `(N, ...)` | N=1 与原版逐步一致 |
| 静态参考 | 每次 `run()` 重新构建 | `build_adj6_reference()` 共享，只读导入冻结纯函数并校验 SHA | `profile_knots_q10`、`stage_B_path_q10/qH` 与冻结 config 完全一致（max diff 0） |
| schedule/phase | Python loop + `phase,sA,sB` 局部变量 | 预计算 schedule 表；`step_idx (N,)` gather `phase_id,sA,sB` | 逐 step phase/step_idx/sA/sB 全匹配 |
| 反馈分支 | 每步 Python `if/elif` 标量分支 | 以 per-env mask 计算 B / A_return-center / use_sag_A / else 分支 | 同优先级、同互斥关系；`sagittal_in_b_only=1` 时 use_sag_A 仅 `not in_B_phase` 为真（实际上 path 存在时为 False），已按原语义保留 |
| 状态 | 标量/14维 tensor | 所有状态显式 `(N, ...)` + `reset(env_ids)` | 见第4节映射表 |
| reset | 进程每次重新运行 | `Adj6BatchController.reset(env_ids)` 只重置指定行；env 物理状态由调用方 reset（测试提供 HOME 写回 helper） | 单独 reset 不影响其他 env |
| 数值执行 | 混合 numpy float32/float64 + torch float32 标量 | 同样区分 float32 目标/积分/comp 与 float64 sag/lat/anchor；保留 PyTorch 标量加法和 numpy NEP50 weak-scalar 行为 | 达到 raw/target/applied 等逐 step 误差 0.0 |
| 非法变体 | 冻结脚本支持多参数实验 | Gate 1 显式拒绝非冻结 adj6 变体：观测噪声、load observer、ff_a/ff_vec/ff_lhr、head_mode D、const_lat 等 | 避免静默简化；Gate 2 如需扩展须单独审计 |

### 3.3 为严格等价发现的隐含细节

1. **`sagittal_in_b_only=1` 的真实语义**：原代码 `use_sag_A = (path is None) or (not sagittal_in_b_only and not in_B_phase)`；当 path 存在且 `sagittal_in_b_only=1` 时，A/init 阶段也不启用 `use_sag_A`，sag 为 0（并非只在 B 阶段关闭）。Batch 按原语义保留。
2. **积分更新是 float32 标量加法语义**：原 `int_err[ai] + e*dt` 是 float32 tensor + Python scalar，PyTorch 先将 scalar 转 float32 再相加，随后 `clamp` 再 `.item()` 回写 float32。若先做 float64 加法再转 float32，会产生约 `1e-10` 级别差异并在接触动力学中被放大；Batch 改为 `int_err + (e*dt).to(float32)` 后误差归零。
3. **numpy NEP50 weak-scalar**：A_return/center 分支 `e_x = float(com_now[0] - tx)` 中 `com_now` 为 numpy.float32、`tx` 为 Python float，结果先按 float32 计算；Batch 保留 `com32 - tx.float32` 再转 double，否则后续 drift 约 `4e-8` 并被接触分叉放大。
4. **anchor 赋值源**：B anchor 用当前测量的 `com32 x/y` 与 `rpy`（float64）及 `eval_refB(0)`；A_return 的 `ar_anchor` 用 `com32 x`、`rpy pitch` 与 `eval_refA(1.0)`；`ar_anchor` 只在进入 A_return 首步设置，reset 必须清空。
5. **B/A 分支目标注入顺序**：先 sag/lat 注入（`ankle_share=0.6`、`hip_pitch_share=0.4`、B 的 `left_hip_roll` lat），再 `q_des_base` 克隆，再积分/P/I comp，再 clip comp，再 `target+comp+obs_off`，再 `ff_b_vec*sB`，再 soft limit clip（`soft_lo+0.02/soft_hi-0.02`），再物理限位 clip，再 rate limiter（±0.04/step）。
6. **`rate_limited` 步数**：原始 adj6 在 seeds0/1/2 完整轨迹中有 3/3/5 个控制步触发 target rate limiter；Batch 的 `applied` 与 rate-limit 标志逐 step 与原版一致。

## 4. 内部状态映射关系（含 reset 初始化）

| 原始状态/局部量 | Batch 状态/诊断字段 | 形状/dtype | reset 初始化 | 更新规则/说明 |
|---|---|---|---|---|
| `enumerate(sched)` 隐式 step、`phase,sA,sB` | `step_idx`；预计算 schedule gather | `(N,) long` | `0` | compute_step 末尾 `step_idx += 1`；越界 clamp 到末 schedule（Gate1 只运行 780 步） |
| `prev_phase` | `prev_phase_id` | `(N,) long` | `-1` | 每步分支/锚点判断后更新为当前 phase_id；用于 A_return/B_transfer 首次进入判定 |
| `int_err` | `int_err` | `(N,14) float32` | `0` | 先 leak `int_err*(1-int_leak*dt)`（double 计算回写 float32），再 float32 加 `e*dt`，clamp `[-int_clamp,+int_clamp]` |
| `int_pre`（局部） | `int_pre`（诊断） | `(N,14) float32` | — | 每步在 leak 前 clone |
| `applied_prev` | `applied_prev` | `(N,14) float32` | 每行 `home_row` | rate limiter 状态；`applied = applied_prev + clamp(target-applied_prev, ±0.04)`；更新后 `applied_prev=applied` |
| `load_est` | `load_est` | `(N,14) float32` | `0` | adj6 `load_observer_gain=0` 恒0；保留字段与分支 |
| `sag_prev` | `sag_prev` | `(N,) float64` | `0` | 各分支按 mask 更新；else 分支单独置0 |
| `lat_prev` | `lat_prev` | `(N,) float64` | `0` | 同上；adj6 `kp_lat_*=0` 故 lat 恒0，但状态更新顺序保留 |
| `anchor`（dict/None） | `anchor_valid`；`anchor_x/y/roll/pitch`；`anchor_refb0_rpy/com` | `(N,) bool/float64` + `(N,3)` | `valid=False`、x/y/roll/pitch=0、refB0=冻结 `eval_refB(0)` | B_transfer 首次进入步用当前 measurement 设置并置 valid；`reset_int_b=1` 时同步清 `int_err`；`sag_prev/lat_prev=0`；之后保留直到 reset |
| `ar_anchor`（dict/None） | `ar_valid`；`ar_x/ar_pitch/ar_ref_x1/ar_ref_pitch1` | `(N,) bool/float64` | `valid=False`、x/pitch=0、refA1=冻结 `eval_refA(1.0)` | A_return 首次进入步用当前 measurement 设置并置 valid，同时 `sag_prev=0`；之后保留直到 reset |
| `q_des_base`（局部） | `q_des_base`（诊断） | `(N,14) float32` | — | sag/lat 注入后、comp 前 clone |
| `comp_preclip`,`comp`（局部） | `comp_preclip`,`comp_clipped` | `(N,14) float32` | — | comp 公式 double 计算回写 float32；`comp_preclip` 为 clip 前，`comp_clipped` 为 ±max_comp 后 |
| `obs_off`（局部） | `obs_off`（诊断） | `(N,14) float32` | — | adj6 恒0（load observer 关闭） |
| `target`（soft/phys clip 后） | `target_final`（诊断） | `(N,14) float32` | — | 作为 rate limiter 输入，不包含 rate limiter 截断 |
| `applied`（rate limit 后） | `applied`（诊断） | `(N,14) float32` | — | 实际发给 `_action_for_target` 前目标；与原始 `cmd` 对应 |
| `raw`（局部） | `raw_action` | `(N,14) float32` | — | `(applied - offset + encoder_bias)/scale`；直接传给 `env.step` |
| `rng_noise`（obs noise） | 不实现，显式拒绝非零参数 | — | — | 冻结 adj6 全0；避免隐藏差异 |
| `ff_b_vec`,`ff_vec`,`ff_a_vec` | `ff_b_vec` 保留；其他显式拒绝 | `(14,) float32` | — | `ff_b_vec*sB` 按原顺序最后加入 target |
| `sA,sB,phase_name` | 诊断输出 | 每步 `(N)` | — | 由 step_idx gather schedule 表 |

## 5. 原始 adj6 目标生成顺序（Gate 2 接口基准）

严格按冻结代码 `run()` 的 479–645 行顺序，Batch 保留如下顺序（当前无残差注入）：

1. 取当前 env 的 `(phase, sA, sB)`（逐 env 独立 step_idx 查 schedule）；
2. `qA=qff(sA)`；若存在 B path 且 `sB>0`：`q10,qH=eval_B(sB)`，否则 `q10=qA`、`qH=HOMEJ[5:9]`（冻结 `head_mode=home`）；
3. `target = home_row`，按 action 顺序填入 10 个腿关节 `q10`、4 个头颈关节 `qH`；
4. 加 A 相偏置：`target[left_hip_roll] += a_lhr_bias * sA * (1 - clamp(sB,0,1))`（`a_lhr_bias=-0.02`）；
5. 读取当前 measurement（`com/com_vel_fd/rpy_deg/ang_vel_b/joint_pos/joint_vel`），处理相位锚点：
   - 进入 A_return 首步：设置 `ar_anchor`（使用当前 com x / pitch 与 `eval_refA(1.0)`），`sag_prev=0`；
   - 进入 B_transfer 首步：设置 `anchor`（当前 com x/y、roll/pitch 与 `eval_refB(0)`），若 `reset_int_b=1` 清零 `int_err`，`sag_prev=lat_prev=0`；
6. 反馈分支优先级：
   1. `in_B and anchor_valid`：B 反馈（根据 `anchor` + `eval_refB(sB)` 得 `ref_rpy_t/ref_com_t`；计算 `sag_raw→sag_c→d_sag→sag_app` 与 `lat_app`；`sag_prev/lat_prev` 更新）；
   2. 否则 `((sag_a_return and phase==A_return) or (center_sagittal and phase==center)) and ar_valid`：A_return/center 反馈（`eval_refA(sA if is_ret else 0)`；`center_sagittal` 下 `tx/tp` blend；`e_x` 注意 numpy float32 语义；`gain` 取 `sag_a_gain`/`sag_a_gain_center`）；
   3. 否则 `use_sag_A`（按冻结表达式；adj6 `sagittal_in_b_only=1` 且 path 存在时该分支为 False）；
   4. 否则 `sag_app=lat_app=0` 并清 `sag_prev/lat_prev`；
7. 反馈注入 target：`left_ankle += ankle_share*sag_app`、`right_ankle -= ...`、`left_hip_pitch += hip_pitch_share*sag_app`、`right_hip_pitch -= ...`；B 分支 `left_hip_roll += lat_app`；
8. `prev_phase` 更新；`q_des_base = target.clone()`；
9. 逐关节外环 P/I：先对 `int_err` 应用 leak，再用当前 step 的 `e = target-qact`（float64 差值）计算 `comp=kp*e - kd*v + ki*int_err`；按原顺序更新 `int_err`（float32 标量加法+clamp），保存 `comp_preclip`；comp clip 到 `±max_comp`；
10. `target = target + comp + obs_off`（obs_off=0）；
11. 前馈顺序：`ff_lhr`（0）、`ff_vec`（无）、`ff_a_vec`（无）、`ff_b_vec * sB`；
12. soft limit clip：`target = clamp(target, soft_lo + 0.02, soft_hi - 0.02)`（`soft` 为 factor0.9 的 soft limit）；
13. 物理限位 clip：`target = clamp(target, phys_lo, phys_hi)`（`phys_lo/hi` 来自 `jnt_range`）；
14. rate limiter：`delta = clamp(target - applied_prev, -0.04, +0.04)`；`applied = applied_prev + delta`；`applied_prev = applied`；
15. action 逆映射：`raw = (applied - offset + encoder_bias) / scale`；
16. `env.step(raw)` → BAM pure-P / 3–6 physics-step delay / MuJoCo Warp；
17. `_measure(..., prev_com=cur["com"])` 得到下一步输入；进入下一控制步。

**Gate 2 必须注意**：本阶段未决定残差注入位置；若 Gate 2 选择“在步骤9–13之间的某个位置注入残差”，必须重新审计 target rate limit 吸收、soft clip 0.02 与验收 0.03 的兼容性、以及零残差/小残差行为，不得修改本报告所述冻结顺序而不建立新版本对照。

## 6. `soft margin 0.02 rad clip` 与 `0.03 rad termination` 冲突记录（本阶段不解决）

- 原始控制器**实际行为**：`target` 被限幅到 `[soft_lo + 0.02, soft_hi - 0.02]`（`soft_joint_pos_limits` 来自 `joint_pos_limits` 中心/半宽乘 `soft_joint_pos_limit_factor=0.9`）；之后才做物理 `jnt_range` 限幅并送入 BAM。
- 原始 21 checks 验收的是**实际关节位置**相对 `soft_joint_pos_limits` 的余量：hold/full-run `soft_min >= 0.03 rad`、`left_hip_roll_soft >= 0.03 rad`。
- 二者并非同一变量：target 在 soft limit 内 0.02 rad，不代表 BAM 柔顺/跟踪误差后的实际位置仍留 0.03 rad；反之实际位置余量 0.03 也可能需要 target 更靠内。当前 Gate 1 只记录原始行为，不选择、不修改；Gate 2 如做残差/终止/裁剪审计必须显式解决，不得擅自把 0.02 或 0.03 改成另一种口径。

## 7. 已知限制与风险

1. Gate 1 只支持冻结 adj6 配置（`validate_frozen_adj6_args` 拒绝其他实验覆盖）；Gate 2 扩展必须审计参数以保持等价性。
2. `controller_batch.py` 通过只读 import 冻结模块的纯运动学函数（`build_ik/make_stageB_path/static_ref_pose/TARGETS`）构建静态参考；运行前强制校验四个冻结文件 SHA；如冻结文件缺失/变更会立即报错。
3. `compute_step` 假定 caller 在 episode 结束时同时 reset env 物理状态与 controller 状态；只调用 controller.reset 不会自动清零物理世界（测试提供 `write_home_subset` 示例）。
4. 多环境真实仿真中，`env.reset(env_ids=...)` 的 action manager/delay buffer/actuator 内部状态重置由 mjlab 负责；Gate1 测试已验证 N=3 真实 env reset env1 后 env0/2 的 qpos/qvel 与 controller 状态逐字节不变，env1 控制器状态清零。
5. MuJoCo Warp/接触求解在**同一进程顺序创建多个独立 env context**时可出现极小数值漂移（本机实测 seed1/2 在 step39–41 的 joint_pos 约 1e-9–1e-6 差异，即使 raw action 完全一致）；Gate1 等价测试为每个 seed 使用新进程（与原始终止逐 seed 运行一致），并以无动力学 measurement-replay 单独证明控制器目标生成误差为 0。Gate 2 若做并行环境训练，需要把该数值漂移与控制器误差分开记录，不能据此误判控制器不等价。
6. Gate 1 尚未定义残差注入/残差缩放/PPO API；本次只给出精确目标生成顺序和接口边界。

## 8. 文件 SHA256 与 Git commit

| 文件（相对 `learning/labs/golden_rooster_stage2_rl/` 或冻结目录） | SHA256 |
|---|---|
| `controller_batch.py` | `ce25aaabd5f9c02d5a64c0af3998235382a604b816a794e6a221e70a018fa7ef` |
| `tests/run_original_with_trace.py` | `43bcc3618c8a6d92b73e130f5ef037c9b53ddfba8712064011de839427b0070e` |
| `tests/test_zero_residual_equivalence.py` | `fd8e5ebe322362f42fed878bf34d58ee46608228f47504cbc9e84d13284166f8` |
| `tests/test_measurement_replay.py` | `f1e68ccb66b02124943b0c9a94d1178fd3960e9870c08aa49503b2052646e02c` |
| `tests/test_state_reset.py` | `9bb73da153d3af01440df4847bdcd87ebc6e585bcf20bf3484d81b6517cef2f0` |
| `ZERO_RESIDUAL_STEP_ERRORS.csv` | `05c126ce050dc5c5af63f5b74da5b9f7eb8a58b58d1dede2c2fca6a26b3fb066` |
| `analysis/zero_residual_summary.json` | `305e96e529ac18a6761ee27453577bf2d3226eab81695d61cb0828fe9b7a751d` |
| `analysis/measurement_replay_summary.json` | `56f3899d314cbab9857c4c818a43ed50cf8bbaecec43a283a31071c7c89f5ef4` |
| `analysis/state_reset_summary.json` | `98f1d287fc7a85db1b3744e7aa8d5f7a940451e0f67afb2504c072ea8eb44667` |
| 冻结 `controller_robust.py` | `4cfbfb21bc8fb52e89068eb94a2155876b73aeb5bf41297b922cfb477e09606f` |
| 冻结 `target_trimmed_small4_adj6.json` | `0cec7e07d6e830545d6e9b0ad76ee5a0567324c2302c2e70f3e3bb6bbfbe2e29` |
| 冻结 `ff_b_trimmed_small4.json` | `2062bea4d4cb1c9689bdc99a9607c21fbd25ede1a1a5445d27c77b5c8e711440` |
| `wonderduck.json` | `dc24ebc614f8ff7572848aab0976abe4362aab098e5a7c4d75680a21c02ba58d` |

- 冻结基线 commit：`dbe5707ae5b47ce327db9d3dead10b46402d0695`
- Gate 1 文档 commit：`1fcdb6a`
- 完整新文件 SHA 清单：`analysis/gate1_manifest.json`（Gate 1 结束时生成，包含所有报告/测试/数据文件，不省略内部失败/调试输出归档）
