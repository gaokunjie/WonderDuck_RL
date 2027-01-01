# OBSERVATION_CONTRACT

日期：2026-12-30  
Gate：Gate 2（独立 Residual PPO actor/critic observation contract；**未启动 PPO/训练/真机**）  
实现：`observations.py`；测试：`tests/test_observations.py`；机器结果：`analysis/observation_test_summary.json`

## 1. 结论与 61D 审计

- Gate 1 已实测官方 WonderDuck actor **61D**：`base_ang_vel(3)+projected_gravity(3)+joint_pos(14)+joint_vel(14)+actions(14)+twist command(3)+head command(4)+body command(6)=61`。其中后 13 维是官方 walking/standing 任务的 command block（twist/head_pose/body_pose）。
- 本 Residual 金鸡独立任务采用**独立 59D actor observation**：
  - 本体 48D：`base_ang_vel 3 + projected_gravity 3 + joint_pos_rel 14 + joint_vel 14 + last_residual 14`；
  - 任务命令 11D：`9 phase one-hot + sA + sB`；
  - **48 + 11 = 59D**。
- **不保留 61D 的 2 维零填充**：用户要求不要为凑维度添加无意义常数特征；9 phase one-hot 已完整覆盖 9 个冻结 phase，`sA/sB`已覆盖 phase 内进度，没有需要额外 2 个常数的语义。`obs_dim=59`、`command_encoding=golden_rooster_phase_progress_11` 应写入未来 policy metadata；**不得**宣称与官方 61D policy 合同兼容/热插拔。若未来 runtime 强制 61D，必须单独建立显式版本化 adapter 并审计，不在本阶段偷偷加常数。
- actor **禁止**使用原始接触力、全局 COM、仿真足底 clearance 或其他仿真特权信息；本实现 actor builder 只读取 `measure.ang_vel_b`、`measure.projected_gravity`、`measure.joint_pos`、`measure.joint_vel`；测试中改变 `com/left_fn/right_fn/left_min_z/other_count` 等特权字段，actor 输出逐位不变。
- critic 使用单独 builder，actor59 + privileged19 = **78D**，输入来源严格分离（见第4节）。

## 2. Actor 59D 定义（逐维）

- **通用归一化方式**：各维按表中物理单位/原始范围输入（不手工凑常数、不裁剪），由未来 PPO 策略的 running observation normalizer（`obs_normalization=True`，训练统计均值/标准差，随导出 baked 进 ONNX）统一归一化。本模块是确定性 observation builder，不内嵌训练统计 normalizer。
- **推荐训练噪声/延迟（遵循官方 StandUp 观测合同；放到训练 env 配置中，不在此 builder 内）**：`base_ang_vel` ±0.03 + delay 0–1 control step；`projected_gravity` ±0.01 + delay 0–1；`joint_pos_rel` ±0.01 + encoder bias（actor sensor view）；`joint_vel` ±0.25 + delay 1 control step；`last_residual`/phase one-hot/`sA`/`sB` 不加噪声与延迟。训练 env 与部署应保持同一合同；Gate2 未启动训练。
- **encoder bias 口径**：actor 的 `joint_pos_rel` 采用 `q_encoder = q_true + encoder_bias` 再减 HOME，匹配官方 actor 的 biased joint_pos（真实编码器视角）；`observations.py` 默认显式传入 encoder_bias（若为 None 则纯 `q-HOME`，便于单测）。
- **last_residual**：上一控制步**实际执行的 clipped residual u**（`[-1,1]^14`），不是未裁剪 raw、不是 Δq；`ResidualEnvInterface` 在每步 compute 后更新；初始全0。builder 会校验范围，超界/非有限直接报错而非静默修改。

| 索引 | 名称 | 单位 | 原始范围/观测值 | 归一化方式 | 数据来源 |
|---:|---|---|---|---|---|
| 0 | `base_ang_vel_x` | rad/s | 无硬界; baseline观测范围 [-0.500, 0.406] | policy running obs_normalizer (均值/标准差, 随ONNX baked) | robot.data.root_link_ang_vel_b / IMU体坐标角速度 |
| 1 | `base_ang_vel_y` | rad/s | 无硬界; baseline观测范围 [-1.137, 0.665] | policy running obs_normalizer (均值/标准差, 随ONNX baked) | robot.data.root_link_ang_vel_b / IMU体坐标角速度 |
| 2 | `base_ang_vel_z` | rad/s | 无硬界; baseline观测范围 [-0.081, 0.090] | policy running obs_normalizer (均值/标准差, 随ONNX baked) | robot.data.root_link_ang_vel_b / IMU体坐标角速度 |
| 3 | `projected_gravity_x` | unitless | [-1, 1]（单位向量分量；数学界） | policy running obs_normalizer | robot.data.projected_gravity_b / IMU重力方向 |
| 4 | `projected_gravity_y` | unitless | [-1, 1]（单位向量分量；数学界） | policy running obs_normalizer | robot.data.projected_gravity_b / IMU重力方向 |
| 5 | `projected_gravity_z` | unitless | [-1, 1]（单位向量分量；数学界） | policy running obs_normalizer | robot.data.projected_gravity_b / IMU重力方向 |
| 6 | `joint_pos_rel_left_hip_yaw` | rad | physical-HOME [-0.4430, 0.5343]; baseline观测 [-0.1039, 0.0014] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 7 | `joint_pos_rel_left_hip_roll` | rad | physical-HOME [-0.6245, 0.5274]; baseline观测 [-0.0044, 0.4269] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 8 | `joint_pos_rel_left_hip_pitch` | rad | physical-HOME [-1.5333, 1.1371]; baseline观测 [0.0048, 0.2884] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 9 | `joint_pos_rel_left_knee` | rad | physical-HOME [-1.2217, 1.2915]; baseline观测 [0.0046, 0.5387] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 10 | `joint_pos_rel_left_ankle` | rad | physical-HOME [-1.8352, 0.8352]; baseline观测 [-0.0603, 0.2366] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 11 | `joint_pos_rel_neck_pitch` | rad | physical-HOME [-2.6800, 0.5488]; baseline观测 [-0.0597, 0.0392] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 12 | `joint_pos_rel_head_pitch` | rad | physical-HOME [-1.9205, 1.0989]; baseline观测 [-0.2400, 0.0102] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 13 | `joint_pos_rel_head_yaw` | rad | physical-HOME [-2.0944, 2.0944]; baseline观测 [-0.0000, 0.3972] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 14 | `joint_pos_rel_head_roll` | rad | physical-HOME [-0.2967, 0.2967]; baseline观测 [0.0000, 0.2321] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 15 | `joint_pos_rel_right_hip_yaw` | rad | physical-HOME [-0.5343, 0.3383]; baseline观测 [-0.0026, 0.1413] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 16 | `joint_pos_rel_right_hip_roll` | rad | physical-HOME [-0.5274, 0.6245]; baseline观测 [-0.0068, 0.4395] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 17 | `joint_pos_rel_right_hip_pitch` | rad | physical-HOME [-1.1371, 1.5333]; baseline观测 [-0.1452, 0.0670] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 18 | `joint_pos_rel_right_knee` | rad | physical-HOME [-1.2915, 1.2217]; baseline观测 [-0.3007, 0.0874] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 19 | `joint_pos_rel_right_ankle` | rad | physical-HOME [-0.8352, 1.8352]; baseline观测 [-0.1505, 0.0590] | policy running obs_normalizer；actor含encoder bias±0.01rad噪声 | robot.data.joint_pos+encoder_bias-HOME / 关节编码器 |
| 20 | `joint_vel_left_hip_yaw` | rad/s | 无硬界; baseline观测 [-0.136, 0.129] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 21 | `joint_vel_left_hip_roll` | rad/s | 无硬界; baseline观测 [-0.468, 0.530] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 22 | `joint_vel_left_hip_pitch` | rad/s | 无硬界; baseline观测 [-0.820, 2.707] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 23 | `joint_vel_left_knee` | rad/s | 无硬界; baseline观测 [-0.493, 0.589] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 24 | `joint_vel_left_ankle` | rad/s | 无硬界; baseline观测 [-2.061, 0.738] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 25 | `joint_vel_neck_pitch` | rad/s | 无硬界; baseline观测 [-2.117, 1.420] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 26 | `joint_vel_head_pitch` | rad/s | 无硬界; baseline观测 [-1.714, 0.857] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 27 | `joint_vel_head_yaw` | rad/s | 无硬界; baseline观测 [-0.382, 0.497] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 28 | `joint_vel_head_roll` | rad/s | 无硬界; baseline观测 [-0.229, 0.290] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 29 | `joint_vel_right_hip_yaw` | rad/s | 无硬界; baseline观测 [-0.157, 0.200] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 30 | `joint_vel_right_hip_roll` | rad/s | 无硬界; baseline观测 [-0.430, 0.486] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 31 | `joint_vel_right_hip_pitch` | rad/s | 无硬界; baseline观测 [-2.709, 0.795] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 32 | `joint_vel_right_knee` | rad/s | 无硬界; baseline观测 [-0.630, 0.628] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 33 | `joint_vel_right_ankle` | rad/s | 无硬界; baseline观测 [-0.491, 2.033] | policy running obs_normalizer；noise±0.25, delay1控制步 | robot.data.joint_vel / 关节速度 |
| 34 | `last_residual_left_hip_yaw` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 35 | `last_residual_left_hip_roll` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 36 | `last_residual_left_hip_pitch` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 37 | `last_residual_left_knee` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 38 | `last_residual_left_ankle` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 39 | `last_residual_neck_pitch` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 40 | `last_residual_head_pitch` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 41 | `last_residual_head_yaw` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 42 | `last_residual_head_roll` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 43 | `last_residual_right_hip_yaw` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 44 | `last_residual_right_hip_roll` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 45 | `last_residual_right_hip_pitch` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 46 | `last_residual_right_knee` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 47 | `last_residual_right_ankle` | normalized | [-1, 1] | policy running obs_normalizer；不额外clip（已验证范围） | 上一控制步实际执行的clipped residual u |
| 48 | `phase_init` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 49 | `phase_A_transfer` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 50 | `phase_A_hold` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 51 | `phase_B_transfer` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 52 | `phase_B_hold` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 53 | `phase_B_return` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 54 | `phase_A_hold2` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 55 | `phase_A_return` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 56 | `phase_center` | one-hot | {0,1}; 9维sum=1 | policy running obs_normalizer；不加常数填充 | 冻结schedule step_idx one-hot |
| 57 | `sA` | progress | [0, 1] | policy running obs_normalizer | 冻结schedule sA |
| 58 | `sB` | progress | [0, 1] | policy running obs_normalizer | 冻结schedule sB |

## 3. 不得进入 actor 的字段（审计）

以下字段仅可用于 critic 或 reward/termination/evaluator；actor builder 不读取它们：

- 左右足原始接触力 `left_fn/right_fn`、接触计数 `left_count/right_count`、contact slots/mask；
- 全局 COM `com`、COM 速度 `com_vel_fd`、base linear velocity；
- 仿真内部足底高度/clearance `left_min_z/left_upper_min_z/right_min_z/right_upper_min_z`；
- 其他身体触地计数、自碰撞传感器、支撑多边形 margin、滑移等仿真/评估量。

`tests/test_observations.py` 的 `actor_ignores_privileged_mutations` 检查通过：修改特权字段后 actor 59D 输出 `torch.equal` 完全不变。

## 4. Critic 78D（严格分离）

Critic 只在训练时使用，输入为 `concat(actor_obs59, privileged19)`；builder 分离函数 `build_privileged_observation` / `build_critic_observation`，actor builder 不接受 privileged 参数。Privileged 19D 组成（顺序固定）：

| 索引 | 名称 | 单位 | 范围/定义 | 数据来源 |
|---:|---|---|---|---|
| 0:3 | `base_lin_vel` | m/s | 无硬界 | `robot.data.root_link_vel_w[:, :3]` 或 `base_lin_vel` |
| 3:6 | `com_rel_home` | m | 相对 HOME COM | 仿真 subtree COM − HOME COM |
| 6:9 | `com_vel_fd` | m/s | 无硬界 | 仿真 COM 差分速度 |
| 9:11 | `left/right_contact_count` | count | ≥0 | 每个足接触传感器 contact_count |
| 11:13 | `left/right_normal_force_bw` | BW | ≥0（除以 weight_n=7.6551N） | 每足 `normal_force_sum / weight_n` |
| 13:17 | `left_z, left_upper_z, right_z, right_upper_z` | m | world z | 仿真 mesh 最低 z |
| 17 | `other_contact_count` | count | ≥0 | 非足身体地面接触计数 |
| 18 | `self_collision_found` | count | ≥0 | 自碰撞传感器 found |

- critic 本身是仿真特权输入；actor/critic 严格分离测试通过：`critic = cat(actor, privileged)` 检查为 true；`privileged_force_normalized_by_bw` true；actor 输出不受特权字段影响 true。
- 未来导出时 **actor ONNX 不得包含任何 privileged 输入**；critic 不导出到部署运行时。

## 5. 测试结果

命令（在 `golden_rooster_stage2_rl_gate2/`）：`python tests/test_observations.py`
结果：**OBSERVATION_TESTS_PASS=True**

| 检查 | 结果 |
|---|---|
| actor_dim=59 / privileged_dim=19 / critic_dim=78 | true |
| actor terms 维度和=59 | true |
| 59维名称唯一（逐维列出） | true |
| ang_vel/gravity/joint_pos_rel/joint_vel/last_residual/phase_one_hot/sA/sB 切片内容 | 全 true |
| phase one-hot 9维 sum=1 | true |
| encoder bias 仅加入 joint_pos_rel，其他切片不变 | true |
| actor 忽略特权字段突变 | true |
| critic == actor + privileged；forces按BW归一 | true |
| last_residual>1/NaN、sA越界、phase越界、joint维数错误等验证报错 | true |
| 组合 smoke（`tests/test_env_interface.py`，单env3步）actor (1,59)/critic(1,78)、finite、phase one-hot、last_residual=0初始及非零残差后反映clipped u、无 safety/timeout | 全 true |

## 6. 限制/风险

1. 本阶段仅定义/测试确定性 observation builder；未实现 obs noise/delay wrapper、running normalizer、ONNX 导出；这些必须在未来训练/导出阶段按 `OBSERVATION_NORMALIZATION` 合同实现并做 checkpoint/ONNX 一致性校验。
2. `actor` 不含接触/COM 特权量，存在部分可观测性/接触估计依赖；若未来需要历史/估计量，必须基于真机可得信号（如编码器/IMU/电流估计）并单独版本化，不直接把仿真特权量加入 actor。
3. `joint_pos_rel` 是 encoder-bias 传感器视角；真实硬件标定误差需要与仿真 encoder bias DR 范围（±0.015 rad）一致。
4. 59D 与官方 61D 不同，不能复用官方 61D 策略/ONNX metadata；必须独立 schema。

## 7. 文件 SHA 与 Git commit

| 文件 | SHA256 |
|---|---|
| `observations.py` | `acde2bce8b3aa7804158d259b8ca7c4cd485700264c81632a3bac69d67d5324d` |
| `tests/test_observations.py` | `fdc886b3804df8417a6c18faade264aff9c9dd527e00984687c12ca140fcc387` |
| `tests/test_env_interface.py` | `b6d0d753cab48901d499445f1c7b5fdb871c64a4c7c92f296ea09dd499919a45` |
| `analysis/observation_test_summary.json` | `0b8850ce18a435342afbd01667282d2bb8ef538c8471a3ffe607925712ac3fba` |
| `analysis/env_interface_smoke.json` | `a7fbcd8034a5ad8518bc45e22cf9f52777b227f309105e7ea8b3100824f05295` |

- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate1 docs commit `1fcdb6a0edd1d2ebb74d514b85bfa6c4429c0c0a`；Gate2 docs commit `45da33c7b7395bc866ed80260bf564180936afa6`。
- 完整 SHA 清单：`gate2_manifest.json`。
