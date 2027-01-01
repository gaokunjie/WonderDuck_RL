# Golden Rooster RL 可行性设计审计（仅审计与设计，未启动训练）

日期：2026-12-30  
独立目录：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_design/`  
审计状态：**只读审计 + 设计报告；未启动 PPO、未启动任何新仿真 run、未修改冻结基线/安全阈值/BAM 标定/官方任务/历史实验。**

## 0. 结论摘要

- **基础设施可行**：当前仓库已具备 `mjlab 1.3.0 + MuJoCo Warp 3.8.1 + warp 1.12.0 + rsl_rl 5.0.1 + torch 2.9.1`，官方 WonderDuck 任务已在使用同一套 WonderDuck BAM 执行器、200 Hz 物理 / 50 Hz 控制、3–6 physics-step 动作延迟和 61D actor obs / 14D action 跑 PPO。
- **建议首选 Residual PPO**：以冻结的 L-M1a adj6 标量控制器为基座，零残差严格复现 adj6；RL 输出 14D 小幅度关节目标修正；补丁注入在冻结软/物理限位与速率限制之前，因此不能绕过冻结安全层。直接 PPO 留作后续/备用，不作为第一个 pilot。
- **不能直接用官方训练入口跑新任务**：官方 `train` CLI 只加载注册任务；Residual RL 需要独立的 batch 控制器、残差 action 注入、phase-conditioned observation、奖励/终止、独立评估脚本。建议在独立 lab 目录提供 standalone trainer，不修改 `src/mjlab_microduck/wonderduck/tasks/__init__.py` 等官方任务文件。
- **当前尚不具备直接启动第一个 RL pilot 的条件**：基础设施通过，但以下实现/审计尚未完成：向量化冻结 adj6 控制器与零残差等价测试、残差 action 注入与观测项、奖励/终止单元测试、独立 PPO trainer/evaluator/ONNX contract、64 env smoke 与 VRAM 实测。完成并审计后，才建议启动单个短 pilot，且仍须遵守最多 3 个训练/仿真进程、不自动扩大训练。

---

## 1. 当前 RL 基础设施审计

### 1.1 版本与训练入口（实际运行环境）

| 项目 | 实测值 / 路径 |
|---|---|
| Python | 3.12.16（`.venv`） |
| mjlab | `1.3.0` |
| MuJoCo Warp | `mujoco-warp 3.8.1`，`mujoco 3.10.0` |
| Warp | `warp-lang 1.12.0` |
| rsl_rl | 发行包 `rsl-rl-lib 5.0.1`，import 名 `rsl_rl` |
| torch | `2.9.1` |
| BAM | `better-actuator-models 1.0.1`（pyproject 指向 git branch `mjlab_frictionloss`），import 名 `bam` |
| 训练入口 | `uv run train <TASK_ID>` → `mjlab_microduck.train_cli:main` → `mjlab.scripts.train.main` |
| 任务 entry points | `mjlab_microduck = mjlab_microduck.tasks`；`wonderduck = mjlab_microduck.wonderduck.tasks` |
| runner | 官方 WonderDuck 使用 `WonderduckOnPolicyRunner`，继承 `MjlabOnPolicyRunner`；PPO 为 rsl_rl `PPO` / 项目内 `PpoWithSymmetryCfg`、`PpoWithExpertBc` 扩展 |
| 训练日志/checkpoint | `logs/rsl_rl/<experiment_name>/<timestamp>_<run_name>/model_<iter>.pt`，`save_interval` 250，`upload_model=False`，tensorboard |

**WonderDuck 官方任务注册**（`src/mjlab_microduck/wonderduck/tasks/__init__.py`）：

- `Mjlab-StandUp-Flat-Wonderduck`
- `Mjlab-Velocity-Flat-Wonderduck`
- `Mjlab-SitStand-Flat-Wonderduck`
- `Mjlab-VelStand-Rough-Wonderduck`
- `Mjlab-GroundPick-Flat-Wonderduck`
- `Mjlab-BallKick-Left-Flat-Wonderduck`、`Mjlab-BallKick-Right-Flat-Wonderduck`

与金鸡独立最相关的是 `Mjlab-StandUp-Flat-Wonderduck`（经典控制器实验的 `make_stand_config(play=True)` 来源）与 `Mjlab-VelStand-Rough-Wonderduck`。两者均实际实例化为 play config 并检查了 `ManagerBasedRlEnv` 的 action/observation manager。

### 1.2 能否用当前 MuJoCo Warp + mjlab + BAM 训练 PPO

**能。** 官方 WonderDuck 任务的运行时代码路径已确认：

- `ManagerBasedRlEnv` 直接跑 MuJoCo Warp 多环境；
- `FittedBamActuatorCfg` 从 `wonderduck.json` 加载 M6/纯 P BAM 模型；
- `RslRlVecEnvWrapper` 包装后交给 rsl_rl `PPO`；已有官方 WonderDuck 任务（StandUp / VelStand / Velocity）就是用该链路训练的；
- `FittedBamActuator`、`FrictionDRBamActuator`、`configure_calibration` 已在官方任务中使用。

**限制**：官方任务 registry 是静态注册的；要把 Residual 金鸡独立作为独立任务训练，推荐在 lab 里写 standalone 构造 cfg + env + runner，或独立 runner 脚本，而不是改官方任务文件来“抢占”注册表。

### 1.3 物理频率、控制频率、动作延迟、执行器、观测噪声（运行时实测）

对 `Mjlab-StandUp-Flat-Wonderduck` 和 `Mjlab-VelStand-Rough-Wonderduck`：

| 属性 | StandUp | VelStand |
|---|---:|---:|
| physics timestep | `0.005 s`（200 Hz） | `0.005 s`（200 Hz） |
| decimation | `4` | `4` |
| 控制步长 `step_dt` | `0.02 s`（50 Hz） | `0.02 s`（50 Hz） |
| episode 长度 | 6.0 s（300 控制步） | 20.0 s（1000 控制步） |
| 物理维数 | `nq=21, nv=20, nu=14` | `nq=21, nv=20, nu=14` |
| 执行器类 | `FittedBamActuatorCfg` | `FittedBamActuatorCfg` |
| 标定文件 | `wonderduck.json`，SHA `dc24ebc6…2ba58d` | 同左 |
| 执行器模式 | `m6 / servo_p`，纯 P | 同左 |
| `kp_fw` | `15.0` | `15.0` |
| 运行时有效 `vin_range` | `(6.5, 8.2)` | `(6.5, 8.2)` |
| 动作延迟 | `delay_min_lag=3, delay_max_lag=6` physics steps（15–30 ms） | 同左 |
| delay 更新/保持 | `delay_update_period=0`, `delay_hold_prob=0.0`, `delay_per_env_phase=True` | 同左 |
| 关节软限位因子 | `0.9` | `0.9` |
| BAM 额外常量 | `kt=0.3786589, R=2.693920`，force_limit 约 ±1.15 Nm | 同左 |

**重要口径**：`wonderduck_constants.py` 的 `_ACTUATORS` 字面声明过 `vin_range=(6.4,8.4)`，但运行时两个官方任务的有效执行器范围为 `(6.5,8.2)`（`configure_calibration` 使用官方执行器配置替换后生效）。RL design 必须记录并断言运行时有效值，不直接改标定/配置文件；当前冻结基线文档采用6.5–8.2，与此一致。

**actor 观测噪声与延迟（运行时）**：

| 观测项 | StandUp | VelStand | 延迟（控制步） |
|---|---|---|---|
| `base_ang_vel` | ±0.03 | ±0.06 | 0–1（0–20 ms；update_period=64） |
| `projected_gravity` | ±0.01 | ±0.03 | 0–1（update_period=64） |
| `joint_pos` | ±0.01，actor 加 encoder bias | 同左 | 0 |
| `joint_vel` | ±0.25 | ±0.25 | 1 控制步（20 ms） |
| IMU 安装误差 | 6° 随机旋转 | 6° 随机旋转 | — |

官方训练 DR（非 classical 冻结测试）：friction 0.4–1.5、encoder bias ±0.015 rad、joint friction scale 0.9–1.1、armature scale 0.9–1.1、mass/inertia α 约 ±0.0256、COM 重置噪声 ±3mm、push/topple events 等。**RL pilot 应显式配置 DR；classical 冻结基线的 `build_smoke_cfg` 只保留 startup 的 `foot_friction/encoder_bias/expand_bam_friction_fields`，不能误以为 RL 训练环境已自动带官方 DR。**

### 1.4 Actor 61D / Action 14D 的实际定义（不是仅按文档推断）

实际构造 `ManagerBasedRlEnv` 后读取 `env.observation_manager.group_obs_dim` 与 `env.action_manager`：

- **action dim = 14**，唯一 action term 为 `joint_pos`（`JointPositionActionCfg`）：
  - `raw_action` → `processed = raw_action * scale + offset`，`scale=1.0`，`use_default_offset=True`，`offset = default_joint_pos = HOME`（逐关节）；
  - `apply_actions` 再减 `encoder_bias`：`target = processed - encoder_bias`；
  - 即 `raw_action` 单位是 **rad（相对 HOME 的绝对目标偏移）**，不是归一化 [-1,1]，也不是关节速度/力矩；
  - action 顺序（`target_names` 与 `target_ids` 已核对，0..13 一一对应）：

```
0 left_hip_yaw   1 left_hip_roll   2 left_hip_pitch   3 left_knee   4 left_ankle
5 neck_pitch     6 head_pitch      7 head_yaw         8 head_roll
9 right_hip_yaw 10 right_hip_roll 11 right_hip_pitch 12 right_knee 13 right_ankle
```

- **actor obs shape = (61,)**，两个官方任务相同：

| 索引 | term | 维度 | 说明 |
|---|---|---:|---|
| 0:3 | `base_ang_vel` | 3 | IMU/基座角速度（体坐标） |
| 3:6 | `projected_gravity` | 3 | 投影重力/姿态 |
| 6:20 | `joint_pos` | 14 | 相对 default joint pos；actor 带 encoder bias |
| 20:34 | `joint_vel` | 14 | 关节速度 |
| 34:48 | `actions` | 14 | 上一步 raw action（`last_action`） |
| 48:51 | `command`（twist） | 3 | 官方走/站速度命令 |
| 51:55 | `head_command` | 4 | 头部姿态命令 |
| 55:61 | `body_command` | 6 | 身体姿态命令 |
| **合计** | | **61** | |

- **critic shape**：`VelStand = 76D`（61D 结构 + base_lin_vel 3 + foot_height 2 + foot_air_time 2 + foot_contact 2 + foot_contact_forces 6，具体 term 顺序不同）；`StandUp = 74D`（无 foot_height）。RL 可使用非对称 actor/critic，critic 可包含仿真特权信息，但 actor 应保持可部署感知。
- **命令维度**：两个官方任务 actor 都含 3+4+6=13D command block，总形状仍 61D；StandUp 的 twist/head/body ranges 很小（stability 任务），VelStand 有真实 twist/head/body ranges。RL **不要直接复用这些语义**，应在独立任务中显式重定义 command block 并写入 policy metadata。

### 1.5 在不修改官方任务的前提下创建独立实验任务

**可行，推荐路径：**

1. 在 `learning/labs/golden_rooster_stage2_rl/` 中 standalone 构建 `ManagerBasedRlEnvCfg`：从官方 `make_stand_config(play=True)` 或 `build_smoke_cfg` 深拷贝（只读引用），覆盖：
   - `scene.num_envs = N`、episode 时长/终止；
   - sensors（保留/补齐左右足逐接触 sensors、other body contact、self collision，定义与 L-M1b 评估一致）；
   - actor/critic observation terms、action wrapper、reward/termination/curriculum；
   - 训练 DR events（显式配置 friction/vin/delay/bias/COM/mass/armature）；
   - 不触碰 `src/mjlab_microduck` 下任何官方文件。
2. standalone 训练脚本直接创建 `ManagerBasedRlEnv` + `RslRlVecEnvWrapper` + rsl_rl PPO（或独立 `ResidualPpoRunner`），不走 `uv run train` 的官方 task registry。日志写入 lab 下 `runs/train/...`，不写官方 `logs/`。
3. 独立 evaluator 只读 checkpoint/ONNX + 冻结基线，使用与 L-M1b 相同的 per-step 指标采集与 21 项 checks 复制实现，不依赖训练 reward。

**注意**：现有 `WonderduckOnPolicyRunner.save/export_policy_to_onnx` 绑定官方 `joint_contract`/`collision_profile`/`command` 语义；残差策略的 action 语义不同，不应无审计复用其导出 metadata。建议独立 `ResidualPolicyRunner`，导出时记录：残差 action scale/limit、phase 编码、joint 顺序、base 冻结基线 hash、BAM calibration hash、obs normalizer、原始/执行残差及 ONNX 一致性测试结果。

---

## 2. 推荐的 RL 架构：冻结 adj6 + Residual PPO

### 2.1 方案选择

**推荐 Residual PPO（第一阶段唯一主线）**：

```
obs_t (61D actor, 可部署感知 + phase)
        │
        ▼
  Gaussian policy (MLP 512-256-128, ELU, obs_norm)
        │ raw u_t ∈ R^14 (归一化；clip [-1,1])
        ▼
  residual mapping: Δq_t = s_res * u_t  (rad, 14 joints; 初始 s_res = 0.01 rad)
        │
        ▼
  frozen adj6 base controller (batch 重实现，零残差必须逐 step 等价标量冻结版)
        │ q_base_pre_t (在冻结软/物理限幅与速率限制之前)
        ▼
  q_target_t = clip_frozen(q_base_pre_t + Δq_t)      # 冻结 soft-clip margin 0.02
  q_applied_t = rate_limit_frozen(q_target_t, 0.04) # 冻结 max_target_step
        │
        ▼
  raw_action_t = (q_applied_t - offset + encoder_bias) / scale   # 官方动作逆映射
        │
        ▼
  env.step(raw_action_t) → BAM pure-P/delay 3–6 physics steps → MuJoCo Warp
```

- **残差注入点**：在冻结控制器的“运动学目标 + 外环 P/I + 前馈”组装之后、**冻结的 soft/physical clip 和 `max_target_step=0.04` 速率限制之前**。因此：
  - 残差不绕过任何冻结安全参数；
  - 残差也可能被冻结限速/限位截断（这是安全设计，不是 bug；日志同时记录原始残差、限幅后残差、rate-limit 后实际目标）；
  - 零残差 `u=0` 必须逐 step 复现冻结 adj6 的 raw action、metrics 与 21 checks。
- **基座保持冻结**：`baseline_freeze/controller_robust.py`、`target_trimmed_small4_adj6.json`、`ff_b_trimmed_small4.json`、all gains/FF/timings/center fix/int leak/A bias 均不改写；只在独立目录实现**只读等价 batch adapter**，启动时校验 frozen manifest / calibration SHA。
- **RL 代码独立**：策略网络、reward/termination、vec env wrapper、trainer、evaluator、ONNX exporter 全部放独立目录。

### 2.2 为什么不直接 Whole-Body PPO

- 直接 PPO 从随机动作开始，在双足接触、BAM 柔顺、50Hz低控制带宽、contact-rich 的情况下极易先学会摔倒/滑移/靠接触传感器漏洞；发现稳定完整轨迹成本高。
- Residual PPO 的零策略即为已验证的 adj6（nominal+combo worst 全过），PPO 只在“已知稳定解附近”学习协调卸载；样本效率和安全边界都显著更好。
- 直接 PPO 可留到 Phase 3 完整金鸡独立（需要更大姿态/后伸/头部改变）或作为 residual 的性能上限对照；不放入第一个 pilot。详见第 11 节。

### 2.3 Batch 控制器是最大工程风险

冻结 adj6 目前是 Python 单 env 标量循环，包含：

- 分段时间/sA/sB/schedule：780 控制步（15.6 s）；
- `profile_q10/qH`（CPU IK 预计算）、`eval_B`/`eval_refA`/`eval_refB`；
- 外环 P/I（`kp_joint=1.53929, ki_joint=0.70059, support_ki_scale=2.0254`），`int_leak=0.5/s`，`max_comp=0.25`；
- 相位锚点 `anchor`/`ar_anchor`（B_transfer/A_return 进入时从状态快照）、`sag_prev`/`lat_prev`、centering；
- `soft_lo+0.02/soft_hi-0.02` 限幅、`max_target_step=0.04` 限速；
- `encoder_bias` 逆映射。

必须把上述状态全部转为 per-env torch tensor（`N` 维），并在每次 reset 时重置；IK profile/参考路径对时间可预计算成常量表。**验证门槛**：在 seed0/1/2 完整轨迹、`u=0` 下，与冻结标量 run 的每步 `q_base_pre/applied/raw_action` 最大差 ≤1e-5 rad（以 float32 容差），phase/sA/sB/schedule 完全一致，21 checks 全部一致通过。达不到这个门槛不得启动 PPO。

### 2.4 动作缩放、单位、频率、延迟、关节顺序

- 网络输出 `u_t ∈ R^14`（归一化，`clip_actions=1.0`），不是直接 rad；
- 映射 `Δq_t = s_res ⊙ u_t`，初始 `s_res = 0.01 rad/joint`（所有14关节统一；配置支持逐关节后续调整，但初始 pilot 固定统一值）；
- 单位：`u` 无量纲，`Δq` 弧度，`q_base_pre`/`q_target` 弧度；
- 频率：策略和冻结基座都在 **50 Hz** 产生目标，物理 **200 Hz** decimation=4；残差与基座同一控制步进入同一条 BAM 延迟链（3–6 physics steps，15–30 ms），不另设短延迟路径；
- 不添加官方不存在的 action low-pass（项目政策要求 unfiltered；冻结基座的 rate limit 已经是安全约束）；若需要幅度限制，用 `s_res`/clip 和冻结 limiter，并在训练/部署两侧一致记录；
- 关节顺序与官方 `joint_pos` action 完全一致（见 1.4）；`encoder_bias` 补偿在最终 `raw_action` 转换时保留；
- phase-conditioned 策略可使用 phase authority mask（可选：init/A_transfer/A_hold 阶段残差为0，从 B_transfer 开始允许；pilot 第一版建议这一 mask，确保入口稳定；但奖励/终止仍覆盖完整轨迹；待验证后可在独立候选放开全轨迹残差）。

---

## 3. Observation / Action 定义（推荐 contract）

### 3.1 Actor observation（61D，部署可得）

为保持与官方 61D 形状一致且最少改动，建议独立 Residual 任务沿用 **61D actor 形状**，但把 13D command block 重定义为 **golden-rooster phase command**（独立 metadata，不宣称与官方策略 command 兼容）：

| 索引 | term | 维度 | 定义 / 部署可得性 |
|---|---|---:|---|
| 0:3 | `base_ang_vel` | 3 | IMU 角速度；训练噪声/延迟沿用 WonderDuck StandUp 合同（±0.03, delay 0–1 control steps） |
| 3:6 | `projected_gravity` | 3 | IMU/姿态；±0.01，delay 0–1 |
| 6:20 | `joint_pos` | 14 | `q_act - HOME`，actor 带 encoder bias/noise ±0.01 |
| 20:34 | `joint_vel` | 14 | 关节速度 ±0.25，delay 1 控制步 |
| 34:48 | `actions`（重定义） | 14 | **上一步实际执行的归一化残差 `u_{t-1}`**（而不是官方 raw absolute action）；零策略时全0 |
| 48:57 | `phase_one_hot` | 9 | init, A_transfer, A_hold, B_transfer, B_hold, B_return, A_hold2, A_return, center |
| 57:58 | `sA` | 1 | 冻结节段进度 [0,1] |
| 58:59 | `sB` | 1 | 冻结 B 段进度 [0,1] |
| 59:61 | `zero_pad` | 2 | 预留/零填充，保持 61D |

- 所有 actor 输入均为真实机器人可部署信息：IMU、编码器、关节速度、已知冻结节段/阶段时钟、上一控制步残差。**不把接触力、全局 COM、脚底到地面高度等仿真特权信息放入 actor**。
- 若后续 pilot 证明残差需要 base reference error，可另建独立 75D contract（加 `q_base_pre - q_act` 14D，控制器在真机也可计算），但必须版本化并重新验证，不在本 pilot 偷偷改维度。

### 3.2 Critic observation（非对称，训练可用特权）

Critic 可包含 actor 61D +：

- `base_lin_vel` 3D；
- COM 位置/速度（相对 HOME）3+3D；
- 左右足 `found`/法向力/BW（2+2D）、`air_time`/foot height（2+2D）；
- `q_base_pre - q_act` 14D；
- 可选 `right_cnt/left_cnt`、other-contact/self-collision flags（各1–2D）。

推荐 critic 约 92–96D，全部使用真值无噪声（但沿用现有 safe/NaN guard）；不把 actor 的随机 encoder bias 用于奖励、终止或官方 checks。

### 3.3 Action（14D）

| 项 | 定义 |
|---|---|
| 网络输出 | `u_t ∈ R^14`，Gaussian 分布，训练时 `clip_actions=1.0`（rsl_rl wrapper 与 env 记录的执行值一致） |
| 物理修正 | `Δq_t = s_res * u_t`，`s_res = 0.01 rad` 初始 |
| 关节顺序 | 0 left_hip_yaw, 1 left_hip_roll, 2 left_hip_pitch, 3 left_knee, 4 left_ankle, 5 neck_pitch, 6 head_pitch, 7 head_yaw, 8 head_roll, 9 right_hip_yaw, 10 right_hip_roll, 11 right_hip_pitch, 12 right_knee, 13 right_ankle |
| 合并方式 | `q_target = clip_frozen(q_base_pre + Δq)` → `q_applied = rate_limit_frozen(q_target, 0.04)` → 官方 `_action_for_target` 逆映射 |
| 初始限制 | `s_res=0.01 rad`、`u∈[-1,1]`，即单关节单步最大 0.01 rad 修正；同时受冻结软/物理限位与 0.04 rad/step rate limit |
| 初始探索 | Gym std 初始 0.3–0.5（相对 u），使实际探索 σ≈3–5 mrad；最后一层初始均值0（等价 adj6） |

---

## 4. 奖励函数初稿（不依赖训练 reward 作验收）

记号：`W=weight_n=7.6551N`；`L_t = 100*right_fn_t/W`（**正式 `right_load_BW_pct`**，不采用旧官方 check 的 feet-share 口径替代）；`right_fn` 来自与 L-M1b 一致的 per-foot contact sensor 净法向力。`gate_safe` = upright/both feet contact/`other_cnt==0`/`self_collision==0`/finite/物理限位和软限位未越界/未 reimpact。**positive reward 一律乘 `gate_safe`，摔倒、接触丢失、reimpact、越界时只给负项/终止，不给卸载正奖励。**

| 项 | 初稿公式 | 阶段/门控 | 初始权重 | 目的 |
|---|---|---|---:|---|
| 右足卸载 | `r_load = clip((25 - L_t)/(25 - L_target), -1, 1)` | B_hold 全权重，B_transfer/B_return/A_hold2 部分权重；`gate_safe` 且右足轻接触有效 | **+4.0** | 降低实测右足法向力；`L_target` 课程 15→12→8.5% |
| 峰值/滚动门控 | `-relu(L_t - L_peak_cap)^2`（单步）；`-relu(mean10(L)-L_roll_cap)^2`（完整10步窗口） | B_hold/B_transfer/B_return；不插值、不丢步 | **-1.0** / **-0.5** | 防止单步重新承重脉冲被均值掩盖 |
| 左足支撑/COM | `+2.0 * tanh(com_margin_left_mm/2)`（仅 B_hold 左支撑多边形）；`+0.5*clamp((left_share-0.5)/0.5,0,1)` | B_hold / B 阶段；仅双足接触时 | **+2.0 / +0.5** | 左足主支撑与 hold margin；注意 A/init 左足单脚 margin 本身为负（基线数据），不能全局用同一 margin |
| 躯干/角速度 | `-0.5 * relu(tilt_deg - tilt_soft_phase)^2/(5deg)^2 - 0.15*||ang_vel_xy||^2` | 全阶段；`tilt_soft_phase` 由冻结 adj6 nominal 分阶段参考（B_hold≈28°） | **-0.5 / -0.15** | 保持基线姿态（B_hold 基线 roll≈-25°，不可错误地奖励 roll→0） |
| 关节限位余量 | `-1.0 * mean(relu(0.06 - soft_margin_rad)^2)/(0.03^2)` | 全阶段；soft<0.03 另触发终止 | **-1.0** | 推动 margin 离开边界 |
| 接触稳定 | `+0.3*1[both_contact & !hover]`；`-0.2*relu(|F_R(t)-F_R(t-1)|-0.1W)^2/(0.1W)^2` | 全阶段；reimpact/离地另触发终止 | **+0.3 / -0.2** | 轻接触稳定，抑制短时尖峰 |
| 平滑 | `-0.10 * mean((u_t-u_{t-1})^2)` | 全阶段 | **-0.10** | 抑制残差抖动；不替代冻结 rate limit |
| 滑移 | `-0.3*(lslip/5)^2 - 0.5*(rslip/5)^2` | 全阶段；>5mm 按官方阈值终止/验收失败 | **-0.3 / -0.5** | 保护 5mm 滑移余量 |
| 力矩/饱和 | `-0.3*relu(max_ratio-0.25)^2/(0.05^2)`；`sat99>0` 终止 | 全阶段 | **-0.3** | 保护力矩余量与执行器 |
| 返回 HOME | `+2.0*phase_return_weight*exp(-d_com_xy^2/(2*(4mm)^2))*exp(-(roll^2+pitch^2)/(2*(1.5deg)^2))` | A_return/center，双足接触且 gate_safe | **+2.0** | 完整返回；末步若官方返回 checks 全过给一次性 **+5.0**（不加在终止步） |

- **reward 权重是初稿**：pilot 前必须做 reward 逐项 sign/magnitude 审计（所有 penalty `Episode_Reward/<term> ≤0`；正项在有摔倒/离地/无接触时严格为0），并在 64 env smoke 中观察每项量级，不能只总 reward。所有日志项写入 tensorboard。
- **禁止的 reward hacking 通道**：右足离地/无接触、摔倒/膝肘头触地、反复撞击、接触传感器未初始化/NaN、利用未过滤 contact slot、通过快速尖峰降低均值、利用脚 z/hover、把 B_hold 负载均值掩盖到单步峰值。上述均以终止 + gate 双保险，且独立 evaluator 用官方21 checks+T15/T12/T10 指标复核。
- **右足轻接触（Phase1）**：不奖励“右足力=0”；`r_load` 上限在 `L_target=8.5%` 后封顶，且 `right_cnt>0`、`right_fn>0`、`right_hover_z<=2mm` 是正奖励前提；每步记录 `right_cnt/right_slot_mask/right_z/left_right_fn`。

---

## 5. 终止条件（训练与评估严格区分；评估阈值不放宽）

### 5.1 评估（独立 evaluator）

Phase 1/L-M1b 继续使用且不得改动：

- 原始 **21 项官方 checks**（完整轨迹、原始阈值；`hold_right_load_lt_50pct_bw` 保持原 feet-share 实现，不拿它替代正式 `right_load_BW` 验收）；
- L-M1b 新增：T15 14–16% 均值、单步峰值<20%；T12 11–13%、峰值<15%；T10 均值<10%、单步峰值<15%、0.2s完整滚动<12%、`steps_gt_15pct==0`；右/左接触全程、无意外离地/reimpact/contact switch 按既定规则仅记录；缺失/非有限/denom≤0 直接失败，不插值不剔除异常步。

### 5.2 训练期终止（用于 PPO，不是降低/替代评估）

| 类别 | 训练终止条件（初始值） | 备注 |
|---|---|---|
| 摔倒/倾覆 | `tilt_deg > 35°` 或 `fall/body contact`（躯干/头/上肢/膝等非足地面接触、自碰撞） | 与官方 tilt≤35° 一致；可另设 30° 软惩罚 |
| 非预期接触丢失 | Phase1 全轨迹左右足 `cnt==0`；右足 `z>2mm`/hover；左足丢失；接触 slot 失效/非有限 | 与 L-M1b contact_all_trajectory 一致；Phase2 按显式预期接触窗口切换（见风险） |
| 非预期 reimpact | 缺失后 `cnt 0→>0`，或法向力 `≤1e-6→>0.05*W`；力尖峰超门限记录并重罚 | 接触切换本身可能由多 geom 槽引起；不把正常 contact switch 当终止，但记录 |
| 关节越界 | 物理限位 `phys_min<=0` 或 q 超出物理范围；`soft_min < 0.03 rad` 触发训练安全终止（评估同阈值） | 避免学习越过软限位列；left_hip_roll 单独监控 |
| 严重 COM 失稳 | B_hold 左支撑 `com_margin_left_mm < 0`；A/init/return 使用双支撑/阶段参考大偏差 + 高 COM 速度/大倾角；**不能**全阶段套用 `com_margin_left<0`（基线 init/A 阶段该值为负） | B_hold 基线 margin 1.29–1.97mm |
| 非有限状态 | 任意 q/qvel/root/contact/sensor NaN/Inf，或观测含非有限 | 与官方 `no_nan` 一致；不生成 reward |
| 其他安全项 | `max_torque_ratio > 0.30`、`sat99>0`、滑移>5mm、`other_cnt>0`、`self_collision found` | 与官方 checks 对齐；作为负终止并保留失败 run |
| 结束 | 第780控制步正常 `time_out` 进入最终返回 checks 计算（不视为摔倒） | 780步=15.6s；不可只训练 hold-only |

- 终止时最后一步只给安全负项/终止罚（不给正卸载/返回奖励）；episode 记录 `termination_reason` 和 reached phase/step，便于统计。
- 训练 `auto_reset=True` 支持多 env 自动重置；per-env reset 必须重置 base 控制器内部状态（phase step、积分、anchor、applied_prev、sag/lat、history、delay buffer 等），避免跨 episode 泄漏。

---

## 6. 分阶段训练任务与 curriculum

### 6.1 冻结轨迹/phase 时间表（base adj6 的 780 控制步 = 15.6 s）

| phase | 控制步范围 | 时长 | sA / sB |
|---|---:|---:|---|
| init | 1–25 | 0.5 s | 0 / 0 |
| A_transfer | 26–125 | 2.0 s | 0→1 / 0 |
| A_hold | 126–140 | 0.3 s | 1 / 0 |
| B_transfer | 141–290 | 3.0 s | 1 / 0→1 |
| B_hold | 291–365 | 1.5 s（75步） | 1 / 1 |
| B_return | 366–565 | 4.0 s | 1 / 1→0 |
| A_hold2 | 566–580 | 0.3 s | 1 / 0 |
| A_return | 581–730 | 3.0 s | 1→0 / 0 |
| center | 731–780 | 1.0 s | 0 / 0 |

### 6.2 RL 阶段 1（先做，唯一 pilot 方向）

从冻结 adj6 零残差开始，学习降低右足负载，完整进入/保持/返回 HOME，右足保持轻接触（**不表述为真正单脚支撑**）。

| 子阶段 | 训练目标/奖励均值中心 | 训练奖励峰值/滚动 caps | 进入独立评估前置条件 |
|---|---|---|---|
| RL-1a | `L_target=15.0%` | 单步 20%，滚动 14% | 每 250/500 iter 在 eval seeds0/1/2 跑官方21 checks + T15：均值 14–16%、峰值<20%、右足全程轻接触 |
| RL-1b | `L_target=12.0%` | 单步 15%，滚动 13% | T12：11–13%、峰值<15%、全部 checks |
| RL-1c | `L_target=8.5%`（确保 <10%） | 单步 15%，滚动 12%，`steps_gt_15=0` | T10：均值<10%、峰值<15%、滚动<12%、全部21 checks |

- **课程推进只由独立评估通过决定，不因训练 reward 上升自动推进或宣布成功。**
- 并行环境数：pilot 建议 **256 envs** 起步（VRAM 足够且比 1024/2048 稳），确认吞吐/显存后可到 512；不要把 `train_cli` 对 16 GiB 自动算出的 10752 当作合理值（该公式基于 velocity 任务，stand/BAM contact 栈曾 4096 OOM）。GPU 最多同时 **3** 个训练/仿真进程，绝不第4个。
- 训练 seed 与 eval seed 分离：例如 train seed **1001/1002/1003**（若做多训练 seed），eval 固定 **0/1/2**（与 L-M1b 对齐），另可加 held-out **10/11/12**；不得用训练 seed 的结果替代官方 eval。
- 观测/动作/phase：全程完整 780 步 episode，不训练/验收 hold-only；初始 action authority 可只允许 B 段（`B_transfer/B_hold/B_return/A_hold2/A_return/center`）而冻结 init/A_hold 入口；后续若评估证明入口稳定可独立候选放开全轨迹残差。无论 authority mask 如何，完整轨迹和返回 HOME 都计入奖励与评估。
- DR curriculum（独立于任务 load curriculum）：
  1. 前 200–500 iter：nominal（friction=1.0、默认 BAM vin 6.5–8.2、delay 3–6、bias ±0.015、obs noise 与官方一致），先验证零残差/小残差稳定；
  2. 之后逐渐加入 friction 0.8–1.2、vin 6.2–8.2、delay 4–8、bias ±0.03、COM/mass/armature 小扰动；
  3. 不把最后组合最坏（friction=1.2+vin6.2+delay6–10）只放在训练末期才见；它作为独立评估集，训练需覆盖相邻范围但不等于评估泄漏。若训练奖励/行为出现明显贴边，先查原因不调验收阈值。

### 6.3 RL 阶段 2（Phase 1 稳定后另立，不在本次 pilot）

- 研究**真正右足离地**：显式计划接触窗口、右足 clearance/air_time/几何离地确认，不以低负载推断离地；
- **关键冲突**：原始21 checks 的 `hold_right_foot_in_contact_light` 与 `right_contact_all_trajectory` 要求右足接触，Phase2 真实离地必然不满足。冻结保留原21 checks 作为历史 Phase1 标准；Phase2 需在执行前经用户确认并冻结**新评估规范**：保留全部其他安全/返回 checks（20项安全项、COM margin、soft、力矩、滑移、无其他接触/自碰撞、NaN、tilt、saturation、物理限位、return HOME 等），仅把轻接触项替换为“指定离地窗口内 right_cnt==0 且 clearance≥阈值、指定窗口外接触/无意外 reimpact”；不得修改原 L-M1b 阈值或历史 run 口径。
- 终止/奖励改 phase-aware contact mask：离地窗口内右足接触/reimpact 为失败；左足全程主支撑；COM 移入左足支撑多边形；返回前重新轻接触再回 HOME。

### 6.4 RL 阶段 3（Phase2 后另立）

- 右腿后伸、躯干/头向后/右倾的完整金鸡独立；需要显式目标姿态/head/leg trajectory command、更丰富 reward（头颈姿态目标、右腿后伸轨迹、COM/支撑多边形）；可直接从 Phase1/2 残差策略 warm-start 或独立 residual+姿态目标分支；不在当前 pilot 设计/训练范围内。

---

## 7. 训练配置建议（pilot 级别）

| 配置 | 建议初值 | 说明 |
|---|---|---|
| 环境数 | 256（pilot），确认后 512；64 用于 smoke | 显式 `--env.scene.num-envs`，不自动10752 |
| 训练进程 | 1 个 pilot 进程；最多3 个 | 3 个仅限独立 seed/eval；批后检查无残留进程/VRAM |
| rollout `num_steps_per_env` | 24（0.48 s，沿用官方） | 780步 episode 跨约33个 rollout；PPO 用 GAE bootstrap |
| `gamma / lam` | 0.995 / 0.95（建议；0.99 有效视野仅2s，可能弱化4s return） | 需 pilot 对比记录 |
| `max_iterations` | smoke 5–20；pilot 先 500–2000，再评估是否续训 | 不自动长训；先看 eval |
| actor / critic | MLP `(512,256,128)` ELU，`obs_normalization=True` | 沿用官方 WonderDuck schema；对称性 OFF（任务非对称） |
| policy std | init std 0.3–0.5（归一化 u） | zero-mean 初始化；若不稳定降 std，不盲增动作幅值 |
| PPO | lr 3e-4–1e-3 adaptive，clip 0.2，epochs5，minibatches4，entropy 0.005–0.01，KL target0.01 | 沿用 rsl_rl PPO；`clip_actions=1.0` |
| 奖励权重 | 第4节初稿 | smoke 必须核查每项符号/门控/量级 |
| DR | 先 nominal，再按第6.2 curriculum 打开 | 官方 WonderDuck DR 字段显式配置；BAM calibration/limits 不变 |
| 保存 | `save_interval=250`，保留全部 checkpoint 与失败 run；eval 250/500 iter | 独立目录，不覆盖历史 |
| 日志 | tensorboard（upload_model=False）+ 每步 CSV（训练按 episode 抽样，eval 全步） | 记录 reward 项、真实负载、接触、终止原因、phase、残差/饱和、base zero-residual 误差 |
| 评估 | 独立 `eval_residual_policy.py`，确定性策略；eval seeds0/1/2 nominal + 指定扰动矩阵；输出 21 checks + L-M1b 指标 | 不允许仅凭训练 reward；失败也保留 |

**指定扰动矩阵（沿用 L-M1a adj4/adj6 鲁棒性测试条件）**：friction `0.8/0.9/1.1/1.2`（seed0 单因素）、固定 `vin=6.2V/8.2V`、delay `4–8/6–10 physics steps`、encoder bias `±0.03 rad`、观测噪声（q σ0.005 rad / qvel σ0.05 / rpy σ0.5° / COM σ1mm / ang σ0.05）；最终候选再测组合最坏 `friction=1.2, vin=6.2V, delay=6–10` 的 seeds0/1/2。正式通过至少要求 nominal seeds0/1/2 全过，再按阶段要求补齐扰动/组合最坏验证；评估条件、seed、checkpoint hash、失败原因全部写入独立 results/。

**独立目录结构建议**：

```
learning/labs/golden_rooster_stage2_rl/
├── README.md
├── RL_FEASIBILITY_DESIGN_AUDIT.md
├── analysis/
│   ├── infrastructure_audit.json
│   ├── baseline_reference_stats.json
│   └── pilot_gate_audit.json
├── frozen_refs/
│   └── baseline_manifest.json        # 指向 lm1b/baseline_freeze 的只读 hash/参数，不修改原件
├── configs/
│   ├── phase_schedule.json           # 780步/phase/sA/sB
│   ├── residual_policy.yaml           # actor61/critic/action scale/phase
│   ├── reward_v1.yaml
│   ├── terminations_v1.yaml
│   └── curriculum_stage1.yaml
├── envs/
│   ├── residual_golden_rooster_env.py # standalone ManagerBasedRlEnv 扩展/包装
│   ├── frozen_adj6_batch.py           # 只读等价 batch 实现
│   ├── residual_actions.py            # u→Δq→冻结clip/rate limiter→raw action
│   ├── phase_command.py               # phase one-hot + sA/sB
│   └── contact_metrics.py             # 与 L-M1b 一致的 per-step 指标
├── rewards/
│   └── reward_terms.py
├── training/
│   ├── train_residual_ppo.py          # standalone runner，不注册官方 task
│   └── residual_policy_runner.py      # checkpoint/ONNX metadata
├── evaluation/
│   ├── eval_residual_policy.py
│   ├── official_checks.py             # 21项原始 checks 复制，不改阈值
│   └── lm1b_load_metrics.py           # right_load_BW / peak / rolling
├── scripts/
│   ├── audit_zero_residual_equivalence.py
│   └── smoke_env_contract.py
├── runs/
│   ├── train/<experiment>/<seed>/...
│   └── eval/<checkpoint>/<condition>/<seed>/...
└── results/
```

（上表中的 `envs/`、`training/`、`evaluation/`、`configs/` 是**待确认后才创建实现的计划结构**；本轮只创建了本审计报告与 `analysis/infrastructure_audit.json`。）

---

## 8. 预估 GPU 与训练资源

- 机器：RTX A4000 16 GiB；当前空闲显存约 15.0 GiB；内存 30 GiB，当前可用约 20–25 GiB。
- 已有相同 stand/BAM 栈的 GPU benchmark（历史 `GPU_BENCHMARK_REPORT.md`，零动作，完整 mjlab step，仅作数量级参考）：
  - GPU 1 env：13.9 ms/step（约72 steps/s）；
  - GPU 256 env：18.3 ms/step（约13,956 env-steps/s）；
  - GPU 1024 env：28.9 ms/step（约35,459 env-steps/s）；
  - GPU 2048 env：44.6 ms/step（约45,926 env-steps/s）；
  - 4096 env 多次在 stand 栈 OOM/分配失败；**pilot 不使用 4096**。
- 新增成本：batch 冻结控制器（torch 张量）、14D policy/critic 前向+PPO反向、奖励/终止/接触 metrics、rollout storage；会低于纯零动作 benchmark 吞吐，pilot 需实测。
- **粗估**（非承诺，必须用 smoke 实测修正）：
  - 64 env × 5–20 iter smoke：分钟级；
  - 256–512 env、单训练 seed、500–2000 iter pilot：约 **20–60 分钟 GPU 墙钟**（取决于实测吞吐/更新开销）；
  - 三训练 seed 各跑足 Stage1（持续到 T10，可能累计 5k–20k iter）：约 **3–12 GPU 小时**；每次 save_interval250，checkpoint 约数 MB–十几 MB，三 seed 全保留约 1–3 GB 级磁盘；
  - 评估（3 seeds × 780步 + 各扰动）相对训练可忽略（单次秒级–分钟级），但每 checkpoint 评估会增加；先每250/500 iter评估。
- GPU 并发硬限制：**任何时刻最多 3 个训练/仿真进程，绝不4个**；启动前建3个独立名额，结束/失败后立即检查残留进程与 `nvidia-smi` 显存。pilot 开始只启动 **1 个**进程，先测单进程显存/吞吐，再决定是否启用第2/3个。

---

## 9. 特别研究（逐项回答）

### 9.1 直接 PPO vs Residual PPO

| 维度 | Direct PPO | Residual PPO（推荐 pilot） |
|---|---|---|
| 初始策略 | 随机/需 BC，极易摔倒 | 零残差=已验证 adj6，安全起点 |
| 样本效率 | 低，接触/双足/延迟样本昂贵 | 高，在稳定解邻域学习协调 |
| 发现能力 | 上限更高，可做 Phase3 大幅动作 | 受基座偏置/可达解限制，Phase1/2 足够 |
| 安全与可回滚 | 难保证；奖励劫持风险高 | 冻结安全 clip/rate-limit 不可绕过；失败可回退 adj6 |
| 验收/调试 | 需大量基线对照 | 可逐阶段对比 adj6 vs +residual，易定位 |
| 风险 | 跌倒/滑移/接触漏洞/长期训练 | 基座 batch 复现误差、残差被限速吸收、过于依赖基座；仍可能局部最优 |
| 建议 | 留在 Phase3 或独立对照线；若做需 BC from adj6、长训练预算和独立安全评估 | **第一个 pilot 唯一推荐方向** |

### 9.2 是否需要 phase-conditioned policy

**需要。** 任务本质是有限状态机：init/A 转移/接触卸载/hold/返回，COM 目标、支撑多边形和姿态参考随 phase 变化（例如 B_hold 基线 roll≈-25°而非0°）。策略必须知道 phase 与进度 `sA/sB`；推荐把 9维 one-hot phase + sA/sB 放进 actor command block；无需一开始上 RNN/LSTM（phase显式且状态可观测）；若后续接触历史/迟滞导致部分可观测，优先以 critic 历史或 GRU 对照，不在 pilot 引入复杂度。可在 env 加 phase authority mask 保证入口稳定，但 mask 作为配置可审计、不得伪装成学习能力。

### 9.3 是否需要 curriculum learning

**需要，但要分两类**：
1. **任务目标课程**：T15→T12→T10（先降右足负载，接近目标后加峰值/滚动门控），只在独立评估通过后推进；
2. **控制/鲁棒性课程**：残差幅度初始小（0.01 rad）、phase authority 初始聚焦 B 段；nominal 先稳定，再逐步加入 friction/vin/delay/bias/COM/mass 扰动；平滑惩罚/动作幅值惩罚先小后加，避免在技能未形成前把探索税加满（参考仓库既有教训：attempt tax 会奖励“什么都不做”）。
- 但 **完整轨迹进入+保持+返回 HOME 必须从第一个正式 pilot 就存在**，不能用 hold-only 评估/训练替代正式任务；课程只改变目标裕量和扰动难度，不改变完整性要求。

### 9.4 是否需要先模仿 adj6 轨迹 / BC 初始化

- **Residual PPO 不需要 BC**：零初始化残差策略 `u=0` 已精确等于 adj6；若再做 residual BC 到0只会把策略拉向“不动”，无新增信息。只需要初始化 actor 最后一层均值≈0、Gaussian std 小（3–5 mrad 实际残差）；critic 可正常随机初始化，用 PPO 学习。
- **若以后做 Direct PPO**：需要 BC from adj6 示范（或从 residual 成功策略蒸馏/初始化），否则随机探索很难发现完整轨迹；但 BC 只是初始化，仍须独立 PPO 微调和正式验收，不得只报告 BC loss。
- 可选安全正则：早期对 `||u||^2` 小惩罚/小 KL，防止策略一开始远离 adj6；不是替代 BC，也不能永久冻结残差导致学不到。

### 9.5 如何避免策略只记住固定轨迹而没有学会平衡

- 训练中随机化初始关节/基座小扰动、COM/mass/inertia/armature、friction、vin、delay、encoder bias、obs noise；加入少量可控外部推扰（pilot 后期，不能让官方 eval 的固定扰动变成训练过拟合集）；
- 观测含 IMU/关节误差/上一残差，奖励瞄准物理结果（负载、COM margin、支撑接触、力学安全、返回），不是“模仿某条固定动作序列”；
- 评估集保持 held-out seeds（如10/11/12）和额外扰动/短时推扰；对比“开环固定残差时间表”基线；检查策略在相同相位不同初始状态下输出的残差是否随状态变化（敏感性/反事实测试）；
- 要求完整轨迹+返回 HOME 和跨 seed/扰动一致通过；若只在训练 seeds 上过、扰动/held-out 不过，判定过拟合，不放宽阈值。

### 9.6 如何处理接触力短时尖峰

- **奖励层面**：卸载奖励用连续/窗口负载塑形（block/EMA/滚动窗口），同时单独惩罚单步峰值和10步滚动峰值（T15/T12/T10 caps）；接触丢失/离地/reimpact 立即终止+负奖励，禁止“尖峰作弊”；
- **观测/控制层面**：actor 不直接使用可能抖动的原始 contact force 特权量；critic 可用真值但需 NaN-safe；动作平滑惩罚/冻结 rate limit 抑制高频抖动；不要增加与部署不一致的隐藏低通；
- **评估/诊断层面**：复用 L-M1b 规则：B_hold 固定75步、单步峰值、仅完整10步窗口滚动（不填充/不插值/缺失即失败），并记录每步左右法向力、接触 slot mask/cnt、COM、left_hip_roll、soft margin；若出现短时尖峰，切分到具体 phase/step 分析，不能只看均值；
- 若尖峰来自接触槽/几何切换（参考 P1 审计发现），后续可做 per-slot 法向力/geom 分解和接触事件因果实验；训练奖励只使用可观测且与评估一致的量，不把“抑制特定槽”硬编码成奖励。

### 9.7 训练环境与最终部署控制器一致性验证

必须建立独立一致性 gate，未通过不导出/不称可用：

1. **零残差等价**：batch frozen adj6 + `u=0` 在 seed0/1/2 完整轨迹逐 step 对比标量冻结版（目标/raw action≤1e-5 rad；phase/sA/sB、21 checks、指标一致）；
2. **物理契约**：训练/评估/部署均加载同一 `wonderduck.json` SHA、同一 BAM纯P/kp_fw15、同一 effective vin_range/延迟、同一地面接触剖面、同一 soft_limit_factor0.9、同一关节顺序/HOME、同一 200Hz/50Hz decimation；
3. **动作一致**：训练 env、evaluator、ONNX wrapper 使用同一 `s_res`、clip_actions、残差注入点、冻结 soft/physical clip/rate-limit、encoder_bias 逆映射；记录 raw u / clipped u / Δq / q_applied；
4. **观测一致**：actor 61D 索引、phase one-hot/sA/sB、noise/delay、obs normalization（ONNX 中必须 baked）一致；actor 不含仿真特权信息；critic 特权不进入部署；
5. **checkpoint vs ONNX**：同一 deterministic state 批量对比 PyTorch checkpoint 与导出 ONNX 输出最大差（目标≤1e-5）与动作符号；导出的 metadata 含 residual contract/base hash/phase schedule/joint contract/calibration；
6. **仿真部署回放**：先用独立 evaluator 在同 GPU mjlab 环境跑 checkpoint；再用 CPU MuJoCo/BAM 回放路径验证同一状态序列（不接真机）；任何不一致先修 contract，不用真机试错；
7. **状态 reset/历史一致**：episode reset 清空 base 积分/anchor/phase/action history/delay buffer；behaviour policy 无 train/eval 不同的隐藏状态。

---

## 10. 主要风险与验证/缓解办法

| 风险 | 影响 | 验证/缓解 |
|---|---|---|
| 冻结 adj6 batch 重实现不等价 | 训练基线漂移/错误策略 | 先写 batch adapter + 3 seeds zero-residual 逐step equivalence；不达标不启动 PPO |
| 残差被冻结 rate-limit/软限位截断 | 学到的修正无效/梯度弱 | 记录 raw→clipped→applied、截断率；初期小残差+合理相位 authority；评估实际关节/负载响应，不假设线性 |
| 奖励劫持：摔倒/右足离地/接触漏洞 | 虚假低负载 | `gate_safe`+终止+右足接触/高度前提；独立 evaluator 原21 checks+T15指标；失败 run 保留 |
| 短时力尖峰/接触槽切换 | 均值低但瞬时冲击高 | 单步峰值+完整滚动窗口惩罚和评估；reimpact/离地终止；每步力/接触日志；per-slot 后续分解 |
| Phase2 与原始21 checks冲突 | 无法验收真正离地 | 提前冻结新Phase2规范：保留所有安全/返回checks，仅按用户确认替换轻接触项；不改原21阈值/历史结果 |
| 非对称/相位参考错误（如强令roll=0） | 惩罚正确姿态/学不会 | reward 参考冻结 adj6 分阶段基线（B_hold roll≈-25°）；检查 baseline reward 量级与 sign；pos 项门控 |
| 观测/动作 sim2real 不一致 | 仿真好真机差 | actor 仅用部署可得量；obs noise/delay 对齐；ONNX normalizer baked；checkpoint/ONNX/CPU回放一致性 gate |
| 训练 DR 与评估扰动混淆/泄漏 | 过拟合训练 seeds | train seeds1001+ vs eval0/1/2/10/11/12；记录每run条件/seed；held-out扰动检查 |
| GPU OOM / 4进程事故 | 机器内存/显存耗尽 | 单进程 pilot 先测；显式 env count256/512；最多3进程，绝不4；批后检查 ps/nvidia-smi/free |
| 训练过长/无进展 | 浪费GPU时间 | 独立 evaluator 每250/500 iter；reward 项/终止原因/负载分解监控；无独立通过不进入下一档；不自动长训 |
| 检查点/历史覆盖或丢失 | 不可追溯 | 独立 lab 目录、每次 run 独立目录、全部日志/失败/wandb/tensorboard保留、记录脚本/base/calibration hash |

---

## 11. 是否具备启动第一个 RL pilot 的条件

### 结论

- **基础设施条件：已具备**（版本、GPU、mjlab/Warp/BAM/rsl_rl PPO、官方61D/14D契约、独立任务可行性均核实）。
- **当前直接启动 PPO pilot 的条件：尚未完全具备**。原因不是硬件/框架，而是 Residual RL 所需的**独立实现与预启动审计尚未完成**：目前冻结 adj6 仍是 Python 单 env 控制器，还没有 batch 等价实现、残差 action 注入 env、phase obs、奖励/终止实现、独立训练/评估脚本和 zero-residual/ONNX 一致性测试。

### 启动前必须完成的 gate（建议下一步经确认后执行）

1. 建立独立目录（已完成本报告/JSON；其余实现待确认后创建），不修改官方任务/冻结基线/阈值；
2. 实现 `frozen_adj6_batch` 只读等价 batch，并通过 **zero-residual 3 seeds** 逐step等价测试与 21 checks 对比；
3. 实现独立 residual env：61D actor（phase command block）/14D action缩放、注入点、冻结clip/rate-limit、last residual obs、reset状态清理、接触 metrics；
4. 实现 reward/termination v1 与单元/门控测试（摔倒/接触丢失/reimpact/NaN/越界/无其他接触/滑移/力矩等不得得正奖励；每项 penalty 日志≤0；baseline reward 检查）；
5. 实现 standalone trainer（不注册官方任务）与独立 evaluator（原21 checks + L-M1b T15/T12/T10 指标；eval seeds与训练 seeds分离；保留失败 run/checkpoint/日志）；
6. 跑 **64 env 5–20 iter smoke**（仅 smoke，非正式训练）：检查 obs/action shape、phase、reward 项、终止原因、无 NaN、checkpoint保存、eval脚本可用；
7. 审计并固定 pilot 配置（建议单进程 256 env；1 train seed 1001；最大 iterations先500–2000；eval every250/500；tensorboard；显式env count；最多3并发；先只启动1个并测VRAM）；
8. 通过以上审计并向用户再次汇报后，才请求批准启动第一个短 pilot。

**本轮未启动任何 PPO/训练/新仿真，未启动 +0.008/T12/T10/真机；未修改冻结基线、官方任务、BAM 标定、历史 run 或任何验收阈值。** 完成本审计后暂停，等待用户确认是否进入上述 pilot 前置实现与审计。
