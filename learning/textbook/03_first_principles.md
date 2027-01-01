# 第 3 章：第一性原理：双足机器人运动、控制与强化学习

> 本章对应工程阶段 1 的理论基础，并为阶段 2 的代码阅读和阶段 4 的系统深读提供概念骨架。  
> 本章的实证数据来自本机已经跑通的官方短跑试跑（`learning/labs/stage2_reproduction/short_trial_stage2.log`）和项目安装源码。具体奖励公式、执行的物理模型和 PPO 逐行实现留到第 4–5 章展开。

## 3.1 本章学习目标

读完本章，你应该能够：

1. 用自己的话解释：为什么双足机器人即使“看起来简单”，站立和行走仍然是困难的控制问题。
2. 说清**位姿、坐标系、关节、自由度、HOME 姿态、执行器**之间的关系，并能在本项目中指出 14 个 RL 关节及其顺序。
3. 区分**物理步长、控制步长、控制频率、回合、轮次、一次 rollout**，并用本项目的数字算出它们之间的关系。
4. 拆解本项目 61 维策略观测和 14 维动作的含义，说明 actor 与 critic 看到的观测为什么不同。
5. 解释强化学习第一性原理：MDP、策略、奖励、回报、折扣因子、价值函数、优势函数、PPO 的直觉。
6. 画出“一次控制循环”和“一次训练循环”的数据流图，并指出每一步对应本项目哪个文件/配置。
7. 读懂短跑日志里的环境数、观测/动作维度、奖励项、终止项、`Total steps` 和 `Mean reward`，不被早期负奖励误导。
8. 识别本章范围内的常见概念误区，并知道进入第 4 章前还需要核对哪些 `[VERIFY]` 事项。

## 3.2 问题背景：为什么“让机器鸭走起来”不能靠猜

先回顾阶段 2 已经确认的项目事实（`[本机实测]` + `[源码]`）：

- 仿真中同时运行 256 个（正式默认 4096 个）独立的 WonderDuck 环境，每个环境里都有一只由 MuJoCo Warp 计算的机器鸭；
- 每个控制步，策略收到 **61 个数字**的观测，输出 **14 个数字**的动作；
- 控制频率是 **50 Hz**（每 0.02 秒决策一次），物理仿真步长是 **0.005 秒**，每个控制步内部跑 4 个物理子步；
- 训练使用 **PPO（Proximal Policy Optimization，近端策略优化）** 算法；
- 奖励不是单一分数，而是 **19 个奖励/惩罚项**的加权和；
- 一个回合最多 20 秒，但随机初始策略通常几十分之一秒就会摔倒，短跑日志里的平均回合长度只有约 21–33 个控制步（`[本机实测]`）。

为什么不能直接写一个“走路公式”？因为机器鸭是一个**有质量、有摩擦、有接触、有执行器延迟、受关节限位约束的动力学系统**。它只有两条腿和两个脚掌，站立时的支撑面很小；每走一步都要把身体重心转移到支撑脚上，同时控制另一条腿摆动、落地、稳定。重心、地面反力、舵机扭矩、关节角度和速度彼此耦合，任何一个小偏差都可能被重力放大。再加上真实舵机有死区、摩擦、延迟和电压跌落，传感器有噪声和安装偏差——这已经超出“手写几条 if-else”能稳定覆盖的范围。

强化学习（Reinforcement Learning，RL）的思路不是替工程师写规则，而是：

> 让策略在大量仿真里反复试错；做得好就给正奖励，做得差就给负奖励；策略网络根据奖励逐渐调整参数，最终学会让奖励总和更大的动作序列。

但“试错”不是随机的，它依赖一整套精确约定：**环境如何描述状态、策略能看到什么、动作怎样变成舵机目标、奖励怎样定义、数据怎样收集、参数怎样更新**。这就是本章要建立的第一性原理。

## 3.3 第一性原理：从物理运动到学习循环

### 3.3.1 机器人是一个带约束的动力学系统

把机器鸭看成一个物理系统，最基础的事实只有几条（通用力学原理，以下用 `[推断]` 标注推导部分）：

1. **位置和姿态**：机器鸭的躯干在空间中有位置和朝向；每条腿、颈部和头部的连杆通过关节连接。所有关节角取定后，整只鸭子的几何形态就确定了；再加上躯干的位姿，整只机器人的**构型（configuration）**就唯一确定了。
2. **运动由力和力矩产生**：每个关节里的舵机输出力矩（torque），地面接触点产生支持力和摩擦力，重力始终把身体往下拉。牛顿-欧拉力学描述这些力怎样产生加速度，加速度积分得到新的位置和速度。
3. **约束**：关节角不能超过机械限位（`robot.xml` 里每个 `<joint>` 都有 `range`）；地面不能穿透；舵机有最大转矩和响应速度。
4. **接触是“开关式”的**：脚在地面上时受到支持力，摆动时不受；碰撞、摩擦、落地冲击都在接触瞬间变化。接触力是非光滑的，所以很难用简单解析公式预测每一步。
5. **双足是不稳定平衡**：可以把它类比成**倒立摆（inverted pendulum）**——一根支点在下、重心在上的杆，稍微偏离竖直就会倒。行走本质上是“有控制地持续失去平衡，再把脚迈到新的支撑点接住自己”。每一步的重心必须落在合适的支撑区域内，这要求精确的时间配合。

所以，**机器人控制 = 在动力学约束下，持续选择关节运动，让系统状态保持在目标附近**。在仿真里，“状态”是所有位置、速度、接触和传感器量的集合；在真实世界里，还有传感器噪声、通信延迟和舵机非线性。

### 3.3.2 坐标系、姿态与自由度

**坐标系（coordinate frame）**是描述位置和方向的参考基准：

- **世界坐标系（world frame）**：固定在仿真地面上的参考系；重力方向总是沿世界坐标系的竖直轴向下。
- **基座/躯干坐标系（base/body frame）**：固定在机器人躯干上的参考系；观测中的 `base_ang_vel`（基座角速度）和 `projected_gravity`（投影重力）都是在躯干坐标系下表达的量。这样无论机器人走到哪里，观测的含义都一致。
- **关节坐标**：每个旋转关节的角度（通常以弧度 rad 表示），描述相邻连杆的相对转角。

**自由度（Degree of Freedom，DOF）**是描述系统独立运动方式的数量：

- 一个在空间中自由浮动的刚体有 6 个自由度：3 个平移 + 3 个旋转；
- 本项目机器人是一个**浮动基座（floating base）**：躯干可以整体移动和转动，MuJoCo 用 7 个数表示其位姿（3 个位置 + 4 个四元数），但只有 6 个独立运动自由度；
- 机器人还有 14 个**铰链关节（hinge joint）**，每个关节提供 1 个转动自由度；
- 因此整个机器人共有 **6 + 14 = 20 个运动自由度**。MuJoCo 的 `qpos` 向量有 **21 个数**（7 个基座位姿 + 14 个关节角）——21 是存储数字的个数，20 是真正的运动自由度，两者不矛盾。[源码：`src/mjlab_microduck/wonderduck/robot/resources.py:67-79` 校验 qpos 长度为 21；`robot.xml` 含 1 个 floating root 和 14 个 hinge 关节]

#### 14 个 RL 关节与 HOME 姿态

本项目策略控制的 14 个关节（按 `robot.joint_names` / XML 声明顺序，即动作与观测中的顺序）如下。`[源码：src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/robot.xml；wonderduck_constants.py:59-62]`

| 动作/关节索引 | 关节名 | 部位 | HOME 角度（rad）`[本机实测：home_joint_positions()]` |
|---:|---|---|---:|
| 0 | `left_hip_yaw` | 左腿 | -0.010737865515 |
| 1 | `left_hip_roll` | 左腿 | -0.073631077819 |
| 2 | `left_hip_pitch` | 左腿 | -0.386563158547 |
| 3 | `left_knee` | 左腿 | 0.0 |
| 4 | `left_ankle` | 左腿 | 0.386563158547182 |
| 5 | `neck_pitch` | 颈/头 | 0.411106851153 |
| 6 | `head_pitch` | 头 | 0.349747619638 |
| 7 | `head_yaw` | 头 | 0.0 |
| 8 | `head_roll` | 头 | 0.0 |
| 9 | `right_hip_yaw` | 右腿 | 0.010737865515 |
| 10 | `right_hip_roll` | 右腿 | 0.073631077819 |
| 11 | `right_hip_pitch` | 右腿 | 0.386563158547 |
| 12 | `right_knee` | 右腿 | 0.0 |
| 13 | `right_ankle` | 右腿 | -0.386563158547182 |

补充说明：

- 关节顺序可分成三段：**0–4 左腿，5–8 颈/头，9–13 右腿**。`[源码：README.md 约定；robot.xml 关节顺序]`
- **HOME 姿态 / HOME_FRAME** 是训练和部署共用的参考站姿。它的关节角不是手写的常量，而是从 `scene.xml` 的 `<key name="home" qpos="...">` 里读取的：前 7 个数是浮动基座位姿，后 14 个数依次对应上表 14 个关节的 HOME 角度。`[源码：resources.py:67-79；scene.xml]`
- 躯干初始高度由 `robot.xml` 中 `trunk_base` 的 z 坐标给出：`WONDERDUCK_HOME_BASE_HEIGHT = 0.111848115018488 m`（约 11.2 cm）。`[源码：wonderduck_constants.py:54-56；本机 XML 解析]`
- 真机上手册列出的舵机共有 15 个，其中**嘴部舵机不在 RL 的 14 维动作契约内**（第 1 章已记录）；本章及后续优化/部署分析都以 14 个 RL 关节为准。

### 3.3.3 时间：物理步长、控制步长、回合与轮次

训练日志里有三个容易混淆的时间尺度。先看本章涉及的真实数值：

| 名称 | 定义 | 本项目数值 | 证据 |
|---|---|---:|---|
| 物理步长（physics timestep） | 仿真物理引擎前进一步的时间 | 0.005 s（200 Hz） | 短跑日志 `Physics step-size 0.005`；`params/env.yaml:1559` |
| 抽取/降频倍数（decimation） | 每个控制步内部执行多少物理步 | 4 | `params/env.yaml:1` |
| 控制步长（control step） | 策略输出一次动作到下一次输出的间隔 = 物理步长 × decimation | 0.005 × 4 = **0.02 s**（**50 Hz**） | 短跑日志 `Environment step-size 0.02` |
| 回合（episode） | 从复位到终止（超时/摔倒等）的一次完整交互 | 最长 20 s；= 20 / 0.02 = **1000 个控制步** | `params/env.yaml:1600` `episode_length_s: 20.0` |
| 轮次（iteration） | 训练循环中“采样一批数据 + 更新一次网络”的计数单位 | 每个环境采集 24 个控制步（`num_steps_per_env: 24`） | `params/agent.yaml:2` |
| rollout（采样批次） | 一轮迭代里所有并行环境采集到的经验 | 256 环境 × 24 步/环境 = **6144 个转移/轮次** | 短跑日志 `Total steps`：6144、12288、…、30720（逐轮累计） |

计算关系（用短跑配置验证）：

```text
物理步长 0.005 s × decimation 4 = 控制步长 0.02 s
1 / 0.02 s = 50 次/秒 = 50 Hz

回合上限 20 s ÷ 0.02 s/步 = 1000 个控制步
每轮迭代每个环境 24 个控制步 = 24 × 0.02 = 0.48 s 的虚拟时间经验

256 个环境 × 24 步 = 6144 个转移/轮次
5 轮迭代累计 = 5 × 6144 = 30720（与日志最后一行 Total steps 一致）
```

**为什么需要两种时间尺度？** 物理引擎需要很小的时间步长才能稳定、准确地计算接触和碰撞（0.005 s 相当于 200 Hz）；而策略不需要也不应该每秒决策 200 次——真实舵机和通信链路没有那么快的响应，而且更高的决策频率会让动作抖动，也增加计算量。因此仿真用“物理快、控制慢”的多速率结构。`[推断：基于通用仿真与机器人控制原理；本项目数值来自源码/日志]` 训练日志中 `Collection time` 是实际挂钟时间（每轮约 1.0–3.3 秒），与虚拟时间 0.48 s 不是同一个概念。

> **注意**：`Total steps` 是**所有并行环境累计的环境控制步数**，不是“迭代次数”，也不是某一个机器人的步数。

### 3.3.4 观测：策略在每一步看到什么

在强化学习里，**观测（observation）**是策略网络在每个控制步接收到的输入向量。本项目的 actor 观测是 **61 维**，由 8 个观测项拼接而成（与短跑日志 `ObservationManager` 的 `actor` 表一致）：`[源码：params/env.yaml observations.actor；microduck_velocity_env_cfg.py:532-537；短跑日志 L157]`

| 观测项（源码名） | 维度 | 含义（中文解释） | 证据/备注 |
|---|---:|---|---|
| `base_ang_vel` | 3 | 躯干在基座坐标系下的角速度（绕 x/y/z 的转动速度），来自 IMU 角速度 | 仿真训练中带噪声、延迟和 IMU 安装误差模拟 |
| `projected_gravity` | 3 | 重力方向投影到基座坐标系后的 3 维向量；它编码了机器人当前倾斜/朝向 | 与直接给姿态四元数相比更紧凑，常见于足式 RL |
| `joint_pos` | 14 | 14 个关节位置相对 HOME 默认角的偏差（`joint_pos_rel`）；actor 看到的是带编码器偏置的版本 | `mjlab/envs/mdp/observations.py:51-61`；actor `biased=True` |
| `joint_vel` | 14 | 14 个关节的速度（相对默认速度，默认通常为 0） | 带噪声、延迟 |
| `actions` | 14 | 上一个控制步策略自己输出的动作（last action） | 让策略知道自己刚才做了什么 |
| `command` | 3 | 速度指令 `twist`：`[lin_vel_x, lin_vel_y, ang_vel_z]`，即前进/后退、侧移、转向速度指令 | `env.yaml` `commands.twist.ranges`；`velocity_command.py:77-79` |
| `head_command` | 4 | 头部 4 个关节（neck_pitch/head_pitch/head_yaw/head_roll）相对 HOME 的目标角度命令 | `microduck_velocity_env_cfg.py:691-699` |
| `body_command` | 6 | 身体位姿目标命令 `[x, y, z, roll, pitch, yaw]` | 本项目源配置注释；权重为 0 但保留槽位以保持 61 维契约 |

维度核对：`3 + 3 + 14 + 14 + 14 + 3 + 4 + 6 = 61`。

其中前 5 项（3+3+14+14+14 = **48 维**）是机器人自身的**本体感知（proprioception）**及其动作历史；后 3 项（3+4+6 = **13 维**）是外部**指令（command）**。48 + 13 = 61。

**critic 看到的观测不同**：训练时 critic（价值网络）额外拿到 3 维 `base_lin_vel`（基座线速度）和 12 维足部/接触信息（`foot_height` 2、`foot_air_time` 2、`foot_contact` 2、`foot_contact_forces` 6），所以 critic 是 **76 维**。`[本机实测：短跑日志 critic shape (76,)；源码：microduck_velocity_env_cfg.py:532-540]` 这些信息在仿真里很容易读出，但真实机器人没有对应传感器；它们被称为**特权信息（privileged information）**——只在训练时给 critic 用，部署时只运行 actor（61 维输入）。`[源码：注释 "Add base_lin_vel to critic only (privileged information)"]`

> **提示**：观测不是完整状态。完整状态包括所有连杆位置、速度、接触力、摩擦参数等仿真内部量；策略只看到 61 维摘要。这种“策略看不见完整状态，只能根据部分观测决策”的问题常称为部分可观测，但本项目仍用 MDP 的折扣回报目标来训练策略；critic 在训练中利用更多信息降低价值估计方差。

### 3.3.5 动作：策略输出的 14 个数字如何变成舵机目标

本项目的动作是 14 维实数向量，对应 14 个 RL 关节。关键约定是：**动作不是直接的舵机角度，而是相对 HOME 姿态的增量（offset）**。

源码链路：

1. 动作项配置 `JointPositionActionCfg`，`use_default_offset=True`；`microduck_velocity_env_cfg.py:271-273` 把 `scale` 从上游默认的 0.5 改成 **1.0**。`[源码]`
2. `JointPositionAction.__init__` 把默认关节位置（HOME）作为 offset：`_offset = entity.data.default_joint_pos[:, target_ids]`。`[源码：mjlab/envs/mdp/actions/actions.py:212-220]`
3. 通用动作处理公式（`mjlab/envs/mdp/actions/actions.py:154-163`）：

```text
processed_action = raw_action × scale + offset
                 = action × 1.0 + HOME
target_joint_position = processed_action - encoder_bias   # 仿真里若启用编码器偏置 DR
```

因此，**给定动作 `a`（14 维），仿真写入的关节位置目标是 `HOME + a`（再扣除该环境的编码器偏置模拟量）**。动作的 0 表示“保持 HOME 的关节角”，不是“关节角为 0 弧度”；正的关节角增量意味着在该关节 HOME 基础上增加。`[源码 + 推断：公式直接来自源码；符号约定按关节 axis 定义]`

动作在真机上是否被裁剪、是否滤波、是否与训练完全一致，是第 4 章（执行器/标定）和第 10 章（运行时）要核对的内容；本章只确认训练侧契约：

- 动作维度 14；`agent.yaml` 中 `clip_actions: null`（没有额外的部署动作裁剪包装）；
- 动作频率 50 Hz；
- 嘴部舵机不在这 14 维内；
- 动作是“策略输出 → 关节位置目标 → BAM 舵机模型 → 物理引擎”的中间层；舵机有自己的电压控制律、摩擦、延迟和转矩上限，这些会在第 4 章展开。

### 3.3.6 奖励、回报、回合与 MDP：把“会走路”变成数学问题

强化学习把控制问题写成 **马尔可夫决策过程（Markov Decision Process，MDP）**，由五元组 `(S, A, P, R, γ)` 描述：

| 符号 | 名称 | 在本项目的对应 |
|---|---|---|
| `S` | 状态集合（state） | 所有仿真内部状态（基座位姿/速度、14 关节位置/速度、接触等） |
| `A` | 动作集合（action） | 14 维连续动作向量（相对 HOME 的关节目标增量） |
| `P` | 状态转移（transition） | MuJoCo Warp 根据物理、接触和 BAM 舵机模型决定下一状态（含随机初始化/扰动/域随机化） |
| `R` | 奖励函数（reward） | 每个控制步由 19 个加权项求和得到标量 `r_t` |
| `γ` | 折扣因子（discount factor） | 本项目 `gamma = 0.99`：越远的未来奖励权重按 `0.99^k` 衰减 |

**奖励与回报的区别**：

- **奖励（reward）`r_t`**：每个控制步立即得到的标量反馈（例如“速度跟踪得好 + 分”“摔倒 - 扣分”）；
- **回报（return）`G_t`**：从时刻 `t` 开始未来奖励的折扣和：

```text
G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ... = Σ_{k=0}^{∞} γ^k · r_{t+k}
```

折扣因子 `γ = 0.99` 表示：1 秒后（50 个控制步）的奖励大约只值 `0.99^50 ≈ 0.605`，越久远的奖励越不确定、权重越低；同时它让无限长回合的回报和保持有限。`[源码：agent.yaml gamma: 0.99；[推断] 对 0.99^50 的算术]`

**回合（episode）**：从复位到终止的一段完整交互。本项目终止条件有 4 项（短跑日志 `TerminationManager`）：`time_out`（达到 20 s 上限）、`fell_over`（摔倒）、`out_of_terrain_bounds`（越界）、`nan_state`（数值出现 NaN/Inf 的异常保护）。`[本机实测：短跑日志 L211 附近及每轮 Termination 项]`

**本项目的 19 个奖励项**（短跑日志 `RewardManager` 打印的初始有效权重；具体公式和课程调度留到第 5 章）：`[本机实测：short_trial_stage2.log RewardManager 表；源码：wonderduck/tasks/velocity/terms.py:8-32]`

| 类别 | 奖励名 | 权重 | 直观作用 |
|---|---|---:|---|
| 速度/指令跟踪 | `track_linear_velocity` | +2.0 | 跟踪速度指令 |
| 速度/指令跟踪 | `track_angular_velocity` | +2.0 | 跟踪转向角速度指令 |
| 姿态稳定 | `upright` | +2.0 | 保持躯干直立 |
| 姿态稳定 | `pose` | +1.0 | 保持腿部接近 HOME/步态目标姿态 |
| 头部跟踪 | `head_pose_tracking` | +2.0 | 跟踪 4 维头部姿态指令 |
| 前进效率 | `speed_progress` | +2.0 | 鼓励沿指令方向稳定前进 |
| 步态/脚部 | `air_time` | +3.0 | 摆动/腾空相关奖励（避免拖脚） |
| 步态/脚部 | `foot_clearance` | -2.0 | 惩罚脚部高度不足/过高/不安全边沿 |
| 步态/脚部 | `foot_swing_height` | -0.25 | 惩罚摆动高度偏离目标 |
| 步态/脚部 | `foot_slip` | -0.1 | 惩罚脚底打滑 |
| 正则/安全 | `body_ang_vel` | -0.05 | 抑制不必要的躯干角速度（侧向阻尼） |
| 正则/安全 | `angular_momentum` | -0.02 | 抑制过大角动量 |
| 正则/安全 | `dof_pos_limits` | -1.0 | 惩罚关节接近限位 |
| 正则/安全 | `action_rate_l2` | -0.1 | 惩罚动作突变（平滑性） |
| 正则/安全 | `self_collisions` | -1.0 | 惩罚自碰撞/不期望接触 |
| 暂未启用（权重 0，保留槽位/后续课程） | `body_pose_tracking`、`head_pose_bias`、`feet_heading`、`straight_yaw_bias` | 0.0 | 输入神经元保持存活，后续课程逐步打开（第 5/8 章） |

读表要点：

1. 正权重不一定是“好”，负权重也不一定是“坏”的符号混乱：例如 `foot_clearance` 的函数本身计算的是“代价（cost）”，权重为负表示“代价越大扣分越多”；而 `track_linear_velocity` 的函数输出是“跟踪得好不好”的正向分数。**判断正负要看函数定义 + 权重的组合**，第 5 章会逐个函数核对。`[源码：terms.py；[推断] 读表方法]`
2. 权重是相对的：PPO 只看优势（相对好坏），所以一个权重的实际影响还取决于其他正奖励的总量。
3. 课程（curriculum）会在训练中改变部分权重/参数（例如 `feet_heading` 和 `straight_yaw_bias` 在 6000 轮之前权重为 0，之后分段增加；`action_rate_l2` 等 refinement 也有阶段）。`[源码：terms.py:35-53]`
4. 短跑日志里的 `Mean reward` 在 5 轮内是负数（如 -0.65、-0.86）**不代表训练失败**：初始策略近似随机，机器人很快摔倒，负的惩罚项会占主导；这 5 轮的目的只是确认训练链路、维度、NaN 保护正常，而不是训练出会走路的策略。

**为什么需要“回合”和“终止”？** 一个回合太短则没机会学会连续动作；太长则摔倒后的垃圾数据会污染训练、并且每次重置都要重新开始。20 s 的上限、摔倒即终止、NaN 立即终止，是效率与数据质量的折中。`[推断：基于 RL 工程通用实践]`

### 3.3.7 策略、价值函数与 PPO：从试错到参数更新

**策略（policy）**是“给定观测，输出动作（的概率分布）”的函数。本项目策略是神经网络（MLP）：

- 输入：61 维 actor 观测；
- 隐藏层：`[512, 256, 128]`，激活函数 `ELU`（Exponential Linear Unit，指数线性单元）；
- 输出：14 维动作分布的均值；训练时用**高斯分布（GaussianDistribution）**采样动作（初始标准差 `init_std: 1.0`），从而进行探索；部署/导出时取确定性输出；
- actor 和 critic 都带 `obs_normalization: true`：训练时用第一个观测的统计量做归一化（`EmpiricalNormalization`），因为角速度、关节角、指令等量纲差异很大；导出 ONNX 时归一化器会被烘焙进计算图。`[源码：agent.yaml；microduck_velocity_env_cfg.py:912-949；第 2 章已记录导出约定]`

**价值函数（value function）** `V(s)` 表示“从状态 s 开始，未来能拿到的折扣回报的期望”。Critic 网络学习 `V(o_critic)`，用于计算**优势函数（advantage）**：

```text
策略采样一个动作后，比较“实际回报估计”与“critic 预测的平均回报”
优势 A_t > 0：这个动作比通常水平更好 → 提高它的概率
优势 A_t < 0：这个动作比通常水平更差 → 降低它的概率
```

优势估计在 PPO 中通常用 **GAE（Generalized Advantage Estimation，广义优势估计）**，它用 `λ = 0.95` 在偏差和方差之间折中。`[源码：agent.yaml gamma: 0.99, lam: 0.95；rsl_rl PPO]`

**PPO 的核心直觉**：如果一次更新把策略改得太大，刚学到的行为可能立刻被破坏，训练会抖动甚至崩塌。PPO 的做法是：

1. 用**当前策略**（旧策略）采集一批数据（本项目每轮 24 步 × 256 环境 = 6144 个转移），算好旧动作概率 `π_old(a|o)` 和优势 `A_t`；
2. 用这批数据更新策略参数 θ，计算新旧策略概率比：

```text
r_t(θ) = π_θ(a_t|o_t) / π_old(a_t|o_t)
```

3. 目标函数被“裁剪（clip）”，限制单次更新把概率比推离 1 太远（本项目 `clip_param: 0.2`）：

```text
L_clip(θ) = E[ min( r_t(θ)·A_t,  clip(r_t(θ), 1-ε, 1+ε)·A_t ) ]， ε = 0.2
```

4. 同时对 critic 做价值回归损失，加一点熵奖励（`entropy_coef: 0.01`）鼓励探索；每轮数据重复学习 5 个 epoch（`num_learning_epochs: 5`），分成 4 个小批量（`num_mini_batches: 4`），学习率 `0.001` 使用自适应 KL 调度（`schedule: adaptive`，目标 KL `desired_kl: 0.01`）；梯度范数裁剪 `max_grad_norm: 1.0`。`[源码：microduck_velocity_env_cfg.py:928-942; agent.yaml]`
5. 这批数据用完丢弃，下一轮重新用更新后的策略采样——所以 PPO 是 **on-policy（同策略）** 算法：数据必须来自当前（或非常接近当前）的策略。`[推断：算法定义；rsl_rl OnPolicyRunner 实现]`

本项目的速度任务还在 PPO 上叠加了一个**样本学习优先级**包装（`VelocityRunner` 安装 `BalancedLearningPriority`）：在 5000–15000 轮之间，对“停止指令”和“慢速侧移指令”的样本给更高的优势权重（不是修改奖励，而是修改 PPO 更新时的优势加权），目标是不让稀有但部署时重要的指令区域被平均掉。`[源码：velocity_runner.py:1-14；tasks/velocity/priority.py:1-125]`

此外 `agent.yaml` 显示启用了左右对称镜像损失（`symmetry_cfg.use_mirror_loss: true`，系数 0.5），帮助双足对称步态学习；具体实现留在第 5 章。`[源码：agent.yaml symmetry_cfg]`

### 3.3.8 把两件事分开：控制循环 vs 训练循环

很多初学者把“策略运行”和“训练更新”混在一起。它们是两个不同频率、不同用途的循环：

1. **控制循环（部署时也存在的循环）**：
   `观测 o_t → 策略 π → 动作 a_t → 关节目标 HOME+a_t → BAM 舵机/物理仿真 → 新状态 → 观测 o_{t+1}`，以 50 Hz 运行。
2. **训练循环（只在训练时存在）**：
   `并行环境采样 24 步（控制循环）→ 形成 6144 条 rollout → 计算回报/优势 → PPO 更新 actor/critic 参数 → 日志/保存`，以“轮次”为单位运行。

一次训练轮次包含 24 次控制循环（每个环境），但不是每次控制都更新网络；网络更新发生在 24 步 rollout 收集完之后。`[源码：rsl_rl OnPolicyRunner.learn：先 24 步 rollout，再 alg.update()]` 这正是第 2 章调用链里 `OnPolicyRunner.learn()` 的循环结构。

## 3.4 核心概念与术语

以下术语首次系统出现在本章，已同步登记到 `learning/_harness/01_glossary.md`：

| 术语 | 中文解释 | 在本项目中的位置/数值 |
|---|---|---|
| 状态（state） | 环境的完整内部状态，决定未来演化 | 仿真中全部基座/关节/接触量；策略看不到完整状态 |
| 观测（observation） | 策略每步实际收到的输入向量 | actor 61 维；critic 76 维；`params/env.yaml` `observations` |
| 动作（action） | 策略输出的控制量 | 14 维相对 HOME 的关节目标增量；`agent.yaml`/日志 shape 14 |
| 策略（policy） | 从观测映射到动作（分布）的函数/网络 | actor MLP `[512,256,128]` ELU；`agent.yaml` |
| 奖励（reward） | 每控制步的标量反馈 | 19 个加权项之和；短跑日志 `RewardManager` |
| 回报（return） | 从时刻 t 起未来奖励的折扣和 | `G_t = Σ γ^k r_{t+k}`；`gamma=0.99` |
| 折扣因子（discount factor，γ） | 未来奖励的衰减系数 | 0.99；`agent.yaml` |
| 价值函数（value function） | 从状态开始的期望折扣回报估计 | critic 网络输出；critic 输入 76 维 |
| 优势函数（advantage） | 某动作相对“平均水平”好多少 | PPO 用它加权策略梯度；GAE `lam=0.95` |
| MDP（Markov Decision Process，马尔可夫决策过程） | `(S, A, P, R, γ)` 序贯决策框架 | 本项目速度任务的环境优化目标；具体奖励项见 `terms.py` |
| PPO（Proximal Policy Optimization，近端策略优化） | 限制策略更新幅度的 on-policy RL 算法 | rsl_rl 实现；`clip_param=0.2`、5 epoch、4 minibatch |
| on-policy（同策略） | 只用当前策略采集的数据更新 | PPO 每轮 rollout 后更新；`OnPolicyRunner.learn` |
| 回合（episode） | 一次复位到终止的完整交互 | 最长 20 s = 1000 控制步；4 种终止条件 |
| 控制步 / 控制频率 | 策略每步的周期/频率 | 0.02 s；50 Hz；`Environment step-size 0.02` |
| 物理步长（physics timestep） | 物理引擎每步的时间 | 0.005 s；`params/env.yaml` `timestep: 0.005` |
| 抽取/降频（decimation） | 每个控制步执行的物理步数 | 4；`params/env.yaml:1` |
| 轮次（iteration） | 采样一批数据并更新一次网络 | 每轮每环境 24 步；256 环境时 6144 转移/轮 |
| rollout（采样批次） | 一轮迭代收集的经验序列 | 24 控制步 × 并行环境数 |
| 本体感知（proprioception） | 机器人对自身运动状态的传感信息 | 基座角速度、投影重力、14 关节位置/速度和上一步动作共 48 维 |
| 特权信息（privileged information） | 只在训练时提供给 critic、部署时不需要的信息 | 基座线速度、足高/接触信息等；critic 76 维多出的部分 |
| 浮动基座（floating base） | 没有固定在世界上的躯干基座 | 6 个基座自由度；MuJoCo qpos 用 7 个数存位姿 |
| 自由度（DOF，Degree of Freedom） | 独立运动维度数量 | 基座 6 + 关节 14 = 20；qpos 长度 21 |
| 高斯分布（GaussianDistribution） | 连续动作采样分布 | actor 输出均值 + 可学习标准差，`init_std: 1.0` |
| 课程（curriculum） | 按训练进度调整权重/范围/难度 | `terms.py` 的 `reward_weight` 阶段和 `microduck_velocity_env_cfg.py` 的 curriculum 管理器 |

## 3.5 系统结构与数据流

### 3.5.1 一次控制循环的数据流（50 Hz）

```mermaid
sequenceDiagram
  participant SIM as MuJoCo Warp 物理世界
  participant OBS as ObservationManager
  participant POL as actor 策略网络 61输入14输出
  participant ACT as ActionManager (JointPositionAction)
  participant MOT as BAM 舵机模型/关节目标
  SIM->>OBS: 当前仿真状态（基座/关节/接触/传感器）
  OBS->>POL: 61 维观测 o_t（含噪声/延迟/编码器偏置模拟）
  POL->>ACT: 14 维动作 a_t（高斯采样或确定性输出）
  ACT->>MOT: target = HOME + 1.0×a_t - encoder_bias
  MOT->>SIM: 舵机力矩/位置目标，执行 4 个物理子步（4×0.005s）
  SIM-->>OBS: 新状态；RewardManager 计算 r_t，TerminationManager 判断 done
  Note over OBS,POL: 每 0.02 s 重复一次；训练时同时记录到 rollout
```

### 3.5.2 一次训练轮次的数据流（第 2 章调用链的展开）

```mermaid
flowchart TD
  ENV["256/4096 个并行环境"] --> ROLL["24 步 rollout<br/>每环境 24 个控制步"]
  ROLL --> BUF["rollout 数据（256 环境时 6144 转移）<br/>obs, action, reward, done, log_prob, value"]
  BUF --> RET["compute_returns()<br/>GAE 计算回报与优势"]
  RET --> UPD["alg.update()：PPO 更新<br/>5 epochs × 4 minibatches，clip=0.2"]
  UPD --> LOG["logger.log()<br/>TensorBoard 指标/奖励/课程"]
  LOG --> SAVE{"it 能否被 save_interval 整除?"}
  SAVE -->|是/训练结束| CKPT["runner.save(model_N.pt)<br/>+ 自动导出 .onnx"]
  SAVE -->|否| NEXT["下一轮迭代"]
  UPD --> NEXT
  NEXT --> ENV
  CRIT["critic（76 维特权观测）"] -.训练时估计价值.-> RET
  PRIOR["VelocityRunner: BalancedLearningPriority<br/>5000–15000 轮样本加权"] -.修改优势权重.-> UPD
```

关键数据对应关系：

- 环境数量：短跑 256，默认配置 4096；`params/env.yaml` 的 `scene.num_envs`；
- 每次 `env.step(actions)` 前进一个控制步（0.02 s），内部执行 4 个物理子步；
- `num_steps_per_env = 24`：每个环境先连续走 24 个控制步，才进行一次 PPO 更新；
- 每个环境的观测由 `ObservationManager` 拼接 8 项得到 61 维；动作由 `ActionManager` 的 `joint_pos` 项处理成关节目标；
- 训练时 critic 用 76 维观测估计价值，actor 只用 61 维观测——部署时只导出 actor/ONNX；
- 轮次结束时 `logger.log()` 记录奖励、损失、课程状态；保存时同时写出 `.pt` 和自动导出的 `.onnx`（第 2 章已核对）。

## 3.6 本项目实操过程：用短跑日志验证本章概念

以下命令都是只读的，在已存在的 `learning/labs/stage2_reproduction/short_trial_stage2.log` 上核对（不需要重新训练）。**请你在终端执行，并对照前面的公式。**

### 3.6.1 查看环境数与时间步长

**请你执行：**

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
grep -nE 'Number of environments|Physics step-size|Environment step-size|Active Action Terms \(shape|Group: .actor. \(shape|Group: .critic. \(shape' \
  ../learning/labs/stage2_reproduction/short_trial_stage2.log
```

**预期结果（本机实测，行号可能随日志版本略有差异）：**

```text
71:| Number of environments | 256    |
74:| Physics step-size      | 0.005  |
75:| Environment step-size  | 0.02   |
148:| Active Action Terms (shape: 14) |
157:| Active Observation Terms in Group: 'actor' (shape: (61,)) |
...:| Active Observation Terms in Group: 'critic' (shape: (76,)) |
```

验证：`0.005 × 4 = 0.02`，`1 / 0.02 = 50 Hz`。

### 3.6.2 查看轮次、总步数与平均回合长度

**请你执行：**

```bash
grep -nE 'Learning iteration [0-9]/5|Total steps|Mean episode length|Episode_Termination/(time_out|fell_over|nan_state)' \
  ../learning/labs/stage2_reproduction/short_trial_stage2.log | head -40
```

**预期结果：**

- 5 轮：`Learning iteration 0/5` 到 `4/5`；
- `Total steps` 依次为 `6144`、`12288`、`18432`、`24576`、`30720`（逐轮累计 256×24=6144）；
- `Mean episode length` 约 21–33（单位是控制步；说明随机初始策略很快摔倒，属于正常现象）；
- 每轮 `Episode_Termination/nan_state: 0.0000`。

### 3.6.3 查看 14 维动作与 61 维观测的组成

**请你执行：**

```bash
python3 - <<'PY'
actor = {"base_ang_vel":3, "projected_gravity":3, "joint_pos":14,
         "joint_vel":14, "actions":14, "command":3,
         "head_command":4, "body_command":6}
print("actor total:", sum(actor.values()))
print("proprio+action:", sum(actor[k] for k in ("base_ang_vel","projected_gravity","joint_pos","joint_vel","actions")))
print("command:", sum(actor[k] for k in ("command","head_command","body_command")))
PY
```

**预期结果：** `actor total: 61`，`proprio+action: 48`，`command: 13`。

> 说明：这里只是用 Python 算术核对维度；这些维度本身来自日志中 `ObservationManager` 的表格和 `params/env.yaml` 的 `observations` 配置。

### 3.6.4 查看有效配置（实际生效值）

**请你执行：**

```bash
grep -nE '^(seed|num_steps_per_env|max_iterations|save_interval|gamma|lam|clip_param|entropy_coef|num_learning_epochs|num_mini_batches):' \
  logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/params/agent.yaml
grep -nE '^(decimation|episode_length_s):|^  num_envs:|timestep:' \
  logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/params/env.yaml | head -8
```

**预期结果：** 你能看到 `num_steps_per_env: 24`、`max_iterations: 5`、`gamma: 0.99`、`lam: 0.95`、`clip_param: 0.2`、`entropy_coef: 0.01`、`num_learning_epochs: 5`、`num_mini_batches: 4`，以及 `decimation: 4`、`scene.num_envs: 256`、`episode_length_s: 20.0`、`timestep: 0.005`。

## 3.7 关键代码讲解

> 原则：先看整体结构，再看关键函数，最后看数据怎样流动；这里只摘录必要片段，不倾倒整个文件。

### 3.7.1 速度任务的配置工厂：`wonderduck_velocity_env_cfg.py:27-66`

这个文件是 `Mjlab-Velocity-Flat-Wonderduck` 的入口配置（第 2 章已确认注册关系）。核心函数 `make_velocity_config(*, play=False)`：

```python
# 文件：src/mjlab_microduck/wonderduck/tasks/wonderduck_velocity_env_cfg.py
def make_velocity_config(*, play=False):
    cfg = deepcopy(make_microduck_velocity_env_cfg(play=play))   # 先复制上游基础配方
    original = cfg.scene.entities["robot"]
    actuator, = deepcopy(original.articulation.actuators)
    parameters = require_current_calibration()                   # 读取并校验 BAM 标定 JSON
    actuator = replace(actuator, motor_name=None, model=None, json_path=str(parameters))
    robot = deepcopy(WONDERDUCK_WALK_ROBOT_CFG)                  # 换成 WonderDuck 行走模型
    robot.articulation = replace(robot.articulation, actuators=(actuator,))
    cfg.scene.entities = {"robot": robot}
    configure_calibration(cfg, parameters, "official")           # 配置标定相关项
    ...
    configure_rewards(cfg, play=play)                            # 速度任务奖励项
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 1 if play else 4096
    cfg.seed = 42

    agent = deepcopy(MicroduckRlCfg)                            # 复制 PPO/网络默认配置
    ...
    agent.algorithm.entropy_coef = .01
    agent.algorithm.symmetry_cfg = deepcopy(SYMMETRY_CFG)
    agent.experiment_name = "wonderduck_velocity"
    agent.run_name = "velocity"
    return cfg, agent
```

读法：

- **继承而不是从零写**：先 `deepcopy(make_microduck_velocity_env_cfg(play=play))`，只覆盖 WonderDuck 需要的机器人、执行器、奖励、指令和观测噪声；这叫“在模板配方上做差异配置”。`[源码]`
- `require_current_calibration()` 保证使用的 BAM 标定文件是项目认可的公开标定（会校验 SHA-256，见 `resources.py:21-29`），防止误用旧标定。`[源码]`
- `cfg.scene.num_envs = 1 if play else 4096`：训练默认 4096 个并行环境；`play=True` 时只用 1 个环境做可视化/推理（第 2 章和下一阶段会用到）。短跑命令里的 `--env.scene.num-envs 256` 是命令行覆盖这个值。`[源码 + 本机实测：params/env.yaml scene.num_envs: 256]`
- `agent` 返回值是 PPO 训练配置；`--agent.max-iterations 5` 同样是在命令行覆盖 `MicroduckRlCfg` 的默认值（默认 50000）。

### 3.7.2 HOME 姿态和机器人配置：`wonderduck_constants.py:54-62, 83-94` 与 `resources.py:67-79`

```python
# resources.py
def home_joint_positions():
    robot = ET.parse(ROBOT_XML).getroot()
    names = [node.get('name') for node in robot.findall('./worldbody//joint')]
    ...
    scene = ET.parse(SCENE_XML).getroot()
    key = scene.find('./keyframe/key[@name="home"]')
    ...
    values = [float(value) for value in key.get('qpos').split()]
    ...
    return dict(zip(names, values[7:]))   # 前 7 个数是浮动基座，后 14 个是关节
```

```python
# wonderduck_constants.py
WONDERDUCK_HOME_BASE_HEIGHT = float(
    ET.parse(_required_asset(_ROBOT_XML)).find("worldbody/body[@name='trunk_base']").get("pos").split()[2]
)

WONDERDUCK_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos=home_joint_positions(),
    joint_vel={".*": 0.0},
)
```

- `WONDERDUCK_HOME_FRAME` 是仿真复位时写入的初始关节位置：14 个关节取 `home` keyframe 的值，速度全为 0；这保证训练第一帧的姿态就是 HOME。`[源码]`
- `WONDERDUCK_WALK_ROBOT_CFG` 把这个 HOME 作为 `init_state`，同时配置 BAM 执行器、`sort_actuators=True` 和软限位因子 0.9。`[源码：wonderduck_constants.py:83-94]`
- 这也解释了为什么动作和观测都围绕 HOME 定义：**策略学的是“从稳定参考姿态出发的小偏差”，而不是直接输出绝对角度**，这样动作空间更紧凑、训练更容易。（取舍见 3.8）

### 3.7.3 动作如何落到关节：`JointPositionAction` 与动作项配置

- 环境配置侧：`src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py:271-273`

```python
joint_pos_action = cfg.actions["joint_pos"]
assert isinstance(joint_pos_action, JointPositionActionCfg)
joint_pos_action.scale = 1.0   # 上游默认 0.5，这里覆盖为 1.0
```

- 动作项实现侧：`mjlab/envs/mdp/actions/actions.py:154-163` 与 `212-224`

```python
def process_actions(self, actions):
    self._raw_actions[:] = actions
    self._processed_actions = self._raw_actions * self._scale + self._offset
    # 若配置了 clip，这里还会 clamp；本项目 agent.yaml 中 clip_actions 为 null

class JointPositionAction(BaseAction):
    def __init__(self, cfg, env):
        super().__init__(cfg=cfg, env=env)
        if cfg.use_default_offset:
            self._offset = self._entity.data.default_joint_pos[:, self._target_ids].clone()

    def apply_actions(self):
        encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
        target = self._processed_actions - encoder_bias
        self._entity.set_joint_position_target(target, joint_ids=self._target_ids)
```

数据流：`raw_action`（策略输出，14 维）→ 乘 `scale=1.0` 加 `offset=HOME` → 减去该环境编码器偏置 → 写入关节位置目标。**注意**：这是位置目标（position target），不是直接给舵机电压；BAM 执行器内部会根据电压控制律、摩擦、负载和延迟把目标变成实际力矩/运动，下一章展开。

### 3.7.4 观测和 critic 特权信息：`microduck_velocity_env_cfg.py:532-537`

上游基础配置同时定义了 actor 和 critic 的观测项；本项目在 `make_microduck_velocity_env_cfg` 里做了关键删减：

```python
# 只保留在 actor 中需要的项
del cfg.observations["actor"].terms["base_lin_vel"]
del cfg.observations["actor"].terms["height_scan"]
del cfg.observations["critic"].terms["height_scan"]

# Add base_lin_vel to critic only (privileged information)
cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(...)
```

之后在 `env.yaml` 的 `observations` 中可以看到 actor 最终有 8 项（61 维），critic 有 13 项（76 维）。`[源码 + 本机实测：短跑日志 L157 及 critic 表]` 这个差异是**有意设计**：训练时 critic 帮助降低价值估计的方差；部署时 actor 只用 61 维、真实可得的观测，保证策略能在真机上运行。

### 3.7.5 奖励配置：`wonderduck/tasks/velocity/terms.py:8-53`

`configure_rewards(cfg, play=play)` 逐个设置 19 个奖励项的 `RewardTermCfg`：

```python
def configure_rewards(cfg, *, play=False):
    refinement = refinement_steps(play=play, default_start_iteration=6000, duration_iterations=6000)
    start = 6000 if play else refinement['refinement_start_step'] // 24
    cfg.rewards['track_angular_velocity'] = RewardTermCfg(
        func=tracking.MovingAngularTrackingReward, weight=2.0, params={...})
    cfg.rewards['body_ang_vel'] = RewardTermCfg(
        func=clearance.lateral_body_damping, weight=-0.05, params={...})
    cfg.rewards['action_rate_l2'] = RewardTermCfg(
        func=clearance.MotionTargetMarginCost, weight=-0.1, params={...})
    ...
    cfg.rewards['head_pose_tracking'] = RewardTermCfg(
        func=tracking.head_tracking_with_roll_error, weight=2.0, params={...})
    ...
    cfg.curriculum["feet_heading_weight"] = CurriculumTermCfg(
        func=reward_weight, params={... stage ...})
```

读法：

- 每个 `RewardTermCfg` 的 `func` 是计算该项的函数，`weight` 是权重，`params` 是函数参数；
- `reward_weight` 是课程函数，根据 `common_step_counter`（环境累计控制步）阶段性地修改权重；
- 这里只展示结构，具体每个奖励函数的数学表达式、符号约定和课程时间点在第 5 章逐一讲解，第 8 章再讨论修改奖励的对照实验。`[源码]`

### 3.7.6 PPO 配置：`microduck_velocity_env_cfg.py:912-949` + `agent.yaml`

`MicroduckRlCfg` 是 `RslRlOnPolicyRunnerCfg` 的实例，定义网络与 PPO 超参数：

| 参数 | 值 | 含义 |
|---|---:|---|
| `actor/critic hidden_dims` | `(512, 256, 128)` | 两层隐藏层维度 |
| `activation` | `elu` | 激活函数 |
| `obs_normalization` | `true` | 观测归一化器 |
| `num_steps_per_env` | `24` | 每轮每个环境采样控制步数 |
| `save_interval` | `250` | 每 250 轮保存一次 `.pt`（+ 自动 `.onnx`） |
| `learning_rate` | `0.001` | 初始学习率（`schedule: adaptive`） |
| `gamma` / `lam` | `0.99` / `0.95` | 折扣因子 / GAE 的 λ |
| `clip_param` | `0.2` | PPO 概率比裁剪 ε |
| `entropy_coef` | `0.01` | 熵奖励系数（鼓励探索） |
| `num_learning_epochs` / `num_mini_batches` | `5` / `4` | 每批数据的 PPO 训练轮数 / 小批次数 |
| `desired_kl` | `0.01` | 自适应学习率的目标 KL |
| `max_grad_norm` | `1.0` | 梯度范数裁剪 |
| `max_iterations` | 默认 `50_000`；短跑被 CLI 覆盖为 `5` | 训练总轮数 |

`make_velocity_config()` 额外设置 `agent.algorithm.entropy_coef = .01`、`symmetry_cfg = deepcopy(SYMMETRY_CFG)`；最终生效值写入 `logs/rsl_rl/wonderduck_velocity/<run>/params/agent.yaml`，所以看日志里的 YAML 比只看源码默认值更可靠。`[源码 + 本机实测：agent.yaml]`

### 3.7.7 样本优先级与 PPO 的衔接：`velocity_runner.py` + `tasks/velocity/priority.py`

`VelocityRunner` 在调用父类 `learn()` 之前安装 `BalancedLearningPriority`，把 `alg.act` 和 `alg.update` 包一层：

- `CONTRACT` 写明 `begin_iteration=5000`、`end_iteration=15000`、每轮 24 步、`window_s=1.2`；
- 当环境收到“停止（目标指令为零）”或“慢速侧移”时，给相应 transition 的 advantage 乘一个逐渐增大的权重；
- 它**不改变观测、奖励和网络输出**，只改变 PPO 更新时不同样本的相对权重；训练结束/异常时 `restore()` 原方法。`[源码：priority.py:1-125]`

这是“奖励设计”之外的另一种训练工程手段；本章只需知道它存在以及它是在训练算法层而非环境动力学层工作，细节留到第 5 章。

## 3.8 为什么这样设计

这一节把项目中的主要设计取舍放在一起，方便你以后看到配置时知道“为什么不是另一个值”。

| 设计选择 | 本项目做法 | 取舍理由 | 代价/风险 |
|---|---|---|---|
| 多速率仿真 | 物理 200 Hz，控制 50 Hz（decimation=4） | 物理需要小步长保持接触稳定；策略按真实舵机可响应的 50 Hz 决策，减少动作抖动和计算量 | 控制步内不能改变动作，快速扰动需要靠让步态/执行器建模吸收 |
| 动作参数化 | 14 维相对 HOME 的位置目标增量，scale=1.0 | 参考姿态稳定、动作空间紧凑；与真机运行时“HOME + 策略输出”的契约一致；不直接输出力矩可降低训练难度 | 策略依赖 HOME 标定；动作范围仍要靠奖励/限位约束；舵机内部动态仍需精确建模（BAM） |
| 共享 61 维观测 | 所有策略固定 61 维：48 本体 + 13 指令；不用的指令槽补零而不是删除 | 运行时可热切换不同策略（走/站/坐站/踢球等），ONNX 输入契约统一 | 观测里含冗余/权重为 0 的槽位（如 body_pose 命令），策略需要学会忽略暂时无用的维度 |
| 非对称 actor/critic | actor 61 维，critic 76 维（特权信息） | 训练时 critic 用更完整信息估计价值，降低方差；actor 只学可部署的观测 | 需要分别维护 actor/critic 观测配置；部署只导出 actor，避免 76 维输入 |
| 高斯随机策略 | 训练时从高斯分布采样动作（init_std=1.0），部署取确定性输出 | 需要探索；随机策略也让 PPO 的概率比有定义 | 动作噪声可能与真实舵机极限/安全冲突，真机前需裁剪/限幅策略（第 10–11 章） |
| 密集奖励 + 课程 | 19 个加权项；部分权重从 0 开始分阶段打开/衰减；课程调整范围 | 稀疏“走到目标才加分”太难学；密集 shaping 提供梯度；课程避免一开始难度过高 | 奖励设计不当会被策略钻空子（reward hacking），需要第 8 章的对照实验和约束 |
| 大规模并行仿真 | 短跑 256 环境，正式默认 4096 环境 | PPO 是 on-policy，需要大量样本；GPU 并行环境才能把挂钟时间压到可接受 | 显存、编译和能耗开销大；必须先跑小规模 smoke test 检查配置 |
| 执行器/域随机化 | BAM 电压控制模型、摩擦/延迟/质量/质心等随机化（第 4 章细讲） | 缩小仿真与真实舵机/环境的差距（sim2real gap），让策略对真机差异更鲁棒 | 随机化范围和标定必须与真实硬件一致，否则可能引入偏差或隐藏问题 |
| 样本学习优先级 | 5000–15000 轮对停止/慢速侧移样本加权 | 稀有指令区域在均匀采样下训练不足；只改优势权重，不改观测/奖励/网络 | 增加训练逻辑复杂度；需要测试和回退机制（`tests/test_*` 锁定行为） |
| 先仿真后真机 | 训练/验证全部先在 MuJoCo Warp 中；真机在阶段 7 之后分级验证 | 真实机器鸭和舵机有损坏风险；仿真可并行、可回滚、可测异常 | 仿真与真机存在差距；仿真成功不等于真机安全，必须保留安全边界和急停/回退方案 |

> **安全提醒**：本章所有数字和结论都来自仿真配置、日志或源码。它们不能证明任意策略在真机安全。真机操作必须遵守第 1 章和项目 Prompt 的安全规则：先仿真后真机、验证过的策略、小幅度/低速度/有支撑/有看护/可立即断电，且不得绕过限位和急停。

## 3.9 常见错误与排查方法

| 症状/错误说法 | 根本原因 | 诊断方法 | 正确处理 |
|---|---|---|---|
| “日志说 `Environment step-size 0.02`，所以物理引擎一步是 0.02 s” | 把控制步长当成物理步长 | 查看 `params/env.yaml` 的 `timestep`（0.005）和 `decimation`（4），以及日志的 `Physics step-size` 和 `Environment step-size` | 物理 0.005 s；控制 0.02 s = 0.005×4；50 Hz |
| “动作就是关节的绝对角度（或 HOME 角度本身）” | 忽略 `JointPositionAction` 的 offset/scale 约定 | 检查 `use_default_offset=True`、`scale=1.0`（`microduck_velocity_env_cfg.py:271-273`）和 `JointPositionAction` 源码 | 动作是相对 HOME 的增量；目标 = HOME + 动作 ×1.0（仿真中再减编码器偏置） |
| “61 维观测里有基座线速度和脚部接触力” | 把 critic 的 76 维特权和 actor 的 61 维混淆 | 对照日志 `ObservationManager` 的 actor 和 critic 两张表；查看 `microduck_velocity_env_cfg.py:532-537` | actor 只有 61 维：48 本体 + 13 指令；`base_lin_vel`、`foot_*` 属于 critic 特权信息，部署只用 actor |
| “策略部署时也要喂 76 维” | 误解 critic/actor 分工 | `agent.yaml` 的 actor 配置和 ONNX 输入形状（61） | 训练时 critic 辅助估计价值；部署只运行 actor，输入 61 维 |
| “5 轮跑完 `Mean reward` 是负数，训练失败/环境坏了” | 把 5 轮 smoke test 当成学习效果评估 | 看官方四判据（256 环境、14 动作、61 观测、5 轮无 NaN）；看 `Mean episode length` 很短符合随机策略早摔 | 短跑只验证链路；真正学习效果需要正式长训练和评估（第 6/7 章） |
| “`Total steps` 是迭代次数/单个机器人的步数” | 不理解并行环境累计统计 | 用 `256×24=6144` 核对日志中 6144、12288、…、30720 | `Total steps` 是所有并行环境累计的控制步数；每轮增加 `num_envs × num_steps_per_env` |
| “`RewardManager` 里 19 个奖励项同时都影响同样大” | 忽略权重、函数缩放、课程和符号约定 | 看短跑日志的权重列和 `terms.py` 的 `RewardTermCfg`；注意权重 0 项会在课程中打开 | 权重只是整体一部分；第 5 章会核对每个函数的数值尺度，第 8 章做对照实验 |
| “不写 `--env.scene.num-envs` 会自动按显存选合适的数量” | 本机 `.venv/bin/train` 来自 mjlab 包，`train_cli.py` 的显存自适应未生效 | `head .venv/bin/train` 看入口；教程 4.3 也注明默认 4096 | 短跑显式写 `--env.scene.num-envs 256`；正式训练显式写 `--env.scene.num-envs 4096`（或确认显存足够） |
| 训练日志出现 `nan_state` 非零/大量 NaN | 数值爆炸、物理不稳定、观测异常等 | 查日志 `Episode_Termination/nan_state`、是否触发 `nan_state` termination、MDP 补丁是否加载 | 先停训练保留日志，按“环境→配置→数值”分层排查；不要忽略 `nan_state` 指标 |
| “仿真里跑通了，真机直接放策略没问题” | 把 sim2real 当自动等价 | 比较仿真与真机的传感器、执行器、延迟、摩擦、初始位姿和急停条件 | 遵守安全规则：真机分级验证、支撑/看护、低速度小幅度、先确认硬件版本和回退方案 |

## 3.10 动手练习

### 练习 3.1（模仿）：用日志核对时间与步数

**任务**：不重新训练，只用 `learning/labs/stage2_reproduction/short_trial_stage2.log` 和 `params/` 回答：

1. 物理步长、控制步长、控制频率分别是多少？
2. 20 s 回合最多包含多少个控制步？
3. 256 个环境、每轮每环境 24 步，每轮多少转移？5 轮累计多少？
4. 在日志里找到对应的 5 个 `Total steps` 数字验证你的计算。

**提示**：可用 3.6.1 和 3.6.2 的命令。

### 练习 3.2（拆解）：把 61 维观测分成“本体/动作/指令”

**任务**：不看本章表格，从 `params/env.yaml` 的 `observations.actor.terms`（或用日志中的 `ObservationManager` 表）列出 8 个观测项及维度，计算：

- 属于机器人自身状态（不含指令）的维度总和；
- 属于外部指令的维度总和；
- 哪两项是 critic 有、actor 没有的（至少说出两项）？

**提示**：先看日志 L157–173 的 actor 表；critic 表在同一份日志的 `ObservationManager` 区域。参考答案见 3.3.4。

### 练习 3.3（独立判断）：读懂 `agent.yaml` 与奖励表

**任务**：

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
grep -nE '^(seed|num_steps_per_env|max_iterations|save_interval|clip_actions|gamma|lam|clip_param|entropy_coef|num_learning_epochs|num_mini_batches):' \
  logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/params/agent.yaml
```

然后从短跑日志 `RewardManager` 表中任选 4 个奖励项（至少包含一个正权重、一个负权重、一个权重为 0 的项），用一句话说明：它的权重符号表示什么直观含义？为什么短跑 5 轮的 `Mean reward` 为负不能说明训练失败？

**参考方向**：

- `gamma=0.99` → 远未来奖励衰减；`clip_param=0.2` → PPO 限制策略变化幅度；`num_steps_per_env=24` → 每轮每环境采样步数；`clip_actions: null` → 训练配置未启用额外的动作裁剪包装。
- 负权重不一定意味着“目标是坏行为”，要结合奖励函数的定义；权重 0 的项是保留槽位/等待课程打开。
- 5 轮 smoke test 只验证链路和数值稳定性；初始随机策略容易摔倒，负惩罚占主导是正常的。

## 3.11 自测题

1. **为什么双足机器人站立/行走是不稳定的？用“倒立摆”或“可控跌倒”解释。**
2. **本项目 actor 观测和 critic 观测分别多少维？多出来的维度是什么？为什么部署时不用 critic 的维度？**
3. **写出本项目 61 维 actor 观测的 8 个组成部分及各自维度；48 和 13 分别代表什么？**
4. **14 维动作是关节的绝对角度吗？写出从动作到关节目标的公式，并指出源码位置（文件名/函数）。**
5. **物理步长 0.005 s、decimation 4，控制频率是多少？20 s 回合最多多少个控制步？256 环境 × 24 步/环境每轮多少转移？**
6. **MDP 的五元组是什么？分别对应本项目的哪些对象？**
7. **奖励（reward）和回报（return）有什么区别？γ=0.99 的作用是什么？**
8. **PPO 的“裁剪（clip）”解决什么问题？本项目 `clip_param`、`num_learning_epochs`、`num_mini_batches` 分别是多少？**
9. **短跑日志中 5 轮 `Mean reward` 为负，是否表示训练失败？你如何用四个官方判据判断短跑通过？**
10. **为什么“仿真中策略表现好”不等于“真机安全”？至少说出两条 sim2real 差异和两条真机安全规则。**

### 参考答案（要点版）

1. 双足支撑面小、重心高，重力使偏离竖直的趋势被放大；行走需要不断把脚落到合适支撑位置，属于“可控地持续失去平衡再被接住”。
2. actor 61 维；critic 76 维；多出的是 `base_lin_vel`（3）和足部/接触信息（`foot_height` 2、`foot_air_time` 2、`foot_contact` 2、`foot_contact_forces` 6，共 12）；它们是仿真特权信息，真机上 actor 拿不到，部署只运行 actor/ONNX（61 输入）。
3. `base_ang_vel`(3)、`projected_gravity`(3)、`joint_pos`(14)、`joint_vel`(14)、`actions`(14)、`command`(3)、`head_command`(4)、`body_command`(6)；前五项共 48 维为本体感知+动作历史，后三项共 13 维为指令。
4. 不是。动作是相对 HOME 的 14 维增量；`processed = raw_action × scale + offset`，`scale=1.0`、`offset=default_joint_pos(HOME)`，目标再减 encoder_bias（源码：`microduck_velocity_env_cfg.py:271-273`；`mjlab/envs/mdp/actions/actions.py:154-163, 212-224`）。
5. 控制频率 50 Hz（0.02 s）；20 s / 0.02 = 1000 控制步；256×24 = 6144 转移/轮。
6. `(S, A, P, R, γ)`：状态=仿真完整状态；动作=14 维动作；转移=MuJoCo Warp+BAM 物理；奖励=19 项加权和；γ=0.99。
7. 奖励是每控制步的即时标量；回报是未来奖励的折扣和 `Σ γ^k r_{t+k}`。γ 控制远未来奖励的相对权重，使目标更重视近期、并让无限和收敛。
8. 防止一次策略更新改变过大导致训练不稳定；本项目 `clip_param=0.2`、`num_learning_epochs=5`、`num_mini_batches=4`。
9. 不表示失败。四个判据：环境数 256、动作 14、actor 观测 61、5 轮（0/5–4/5）跑完且无 NaN；`Mean reward` 在随机初始策略下为负是正常的，短跑只检查链路。
10. 仿真与真机差异如传感器噪声/延迟、舵机摩擦/电压跌落/负载动态、地面接触/摩擦差异、初始姿态/标定差异；安全规则如先仿真后真机、未验证策略不驱动真机、真机测试需低速度小幅度短时有支撑/看护并可立即断电、不得绕过限位/急停。**仿真成功不是真机安全的证明。**

## 3.12 阶段总结

### 已掌握（通过本章应能做到）

- 解释双足运动为什么是受约束的动力学问题，以及“倒立摆/可控跌倒”的直觉。
- 区分坐标系、基座、关节、自由度、HOME 姿态；说出 14 个 RL 关节顺序与 HOME 来源。
- 区分物理步长、控制步长、控制频率、回合、轮次、rollout、`Total steps`，并用 0.005 s、decimation 4、50 Hz、20 s、24 步、256 环境、6144 转移做计算验证。
- 拆解 61 维 actor 观测（48 本体+动作历史，13 指令）与 14 维动作的相对 HOME 增量公式；解释 critic 76 维特权信息为何只在训练时使用。
- 用 MDP 五元组描述本项目，区分奖励与回报、解释 γ=0.99；说出 PPO 的裁剪目标、on-policy 采样和本项目关键超参。
- 用短跑日志核对环境数、动作/观测维度、奖励项、终止项和 NaN 保护；理解早期负奖励不代表失败。
- 画出 50 Hz 控制循环和训练轮次数据流，并指向对应源码位置。

### 仍不确定 / 待验证

- `[VERIFY]` 每个奖励函数的精确数学公式、参数尺度与课程时间点：本章只确认名称、初始权重与结构，需在第 5 章逐项核对 `wonderduck/tasks/velocity/{terms,tracking,clearance,common}.py`。
- `[VERIFY]` BAM 执行器的完整模型（电压控制律、摩擦、延迟、电压跌落）与 WonderDuck 标定 JSON 的细节：第 4 章核对。
- `[VERIFY]` 机器人 MJCF 的全部关节限位、碰撞几何、传感器配置与 `robot.xml`/`robot_groundcontact.xml` 差异：第 4 章核对。
- `[VERIFY]` 正式 4096 环境 / 10000 轮训练的实际显存、耗时与学习曲线：尚未在本机执行（教程估算 10–12 小时，需单独确认）。
- `[VERIFY]` 真机控制循环的实际频率、延迟、标定流程和与仿真的对应程度：第 10–11 章核对。
- `[VERIFY]` PPO 左右对称镜像损失的完整实现与对步态的影响：第 5 章核对 `symmetry.py` 与 `agent.yaml`。

### 下一章依赖什么

第 4 章「机器人模型与执行器仿真：MJCF、14 关节、碰撞、BAM 与域随机化」将直接建立在 3.3.2 的位姿/关节/HOME 和 3.3.5 的动作契约上，进一步打开 `robot.xml`、`scene_groundcontact.xml`、执行器标定和域随机化代码。第 5 章会在本章的 MDP/奖励/PPO 直观基础上，逐项精读任务配置与训练循环。第 6 章会复用本章的控制/训练数据流来复现正式训练与 ONNX 导出。

在完成第 4 章之前，不需要操作真机，也不要启动正式长训练；请先阅读本章并尝试完成 3.10 的三个只读练习。若你能用自己的话解释“61 维观测→14 维动作→50 Hz 控制→24 步 rollout→PPO 更新”的完整链路，就可以进入下一章。
