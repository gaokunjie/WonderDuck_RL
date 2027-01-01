# 第 5 章：RL 训练工程深读：mjlab/rsl_rl、任务配置、奖励、PPO 与课程

> 本章对应工程阶段 2 的「读懂配置→环境→采样→更新→保存」深读，也是第 8 章安全修改奖励/任务的理论与代码地图。  
> 本章所有数据来自本机训练工程包源码、2026-12-28 官方短跑运行目录 `wonderduck_rl/logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/` 和短跑日志 `learning/labs/stage2_reproduction/short_trial_stage2.log`；未修改任何训练配置，也未启动新的训练。

## 5.1 本章学习目标

读完本章，你应该能够：

1. 把一次 `train` 过程串成完整链路：**任务注册 → 环境配置 → 管理器创建 → rollout 采样 → GAE 回报/优势 → PPO 更新 → 日志 → checkpoint/ONNX**，并说出每一步对应的文件、函数和参数。
2. 读懂 19 个奖励项的作用、函数位置、权重符号、`scale_rewards_by_dt` 缩放方式，并能说明 `Episode_Reward/*` 与 `Mean reward` 为什么不是同一个量。
3. 解释 4 个终止条件（`time_out`、`fell_over`、`out_of_terrain_bounds`、`nan_state`），以及 timeout bootstrap 与 NaN 防护补丁。
4. 解释 9 个课程项各自修改什么、在哪个 `common_step_counter` 阶段生效，为什么课程作用的是 manager 内部 live cfg 而不是 `env.cfg` 快照。
5. 读懂 PPO 实现：rollout、GAE、优势归一化、裁剪 surrogate、裁剪 value loss、熵奖励、对称镜像损失、自适应学习率、梯度裁剪和 Adam。
6. 解释 `VelocityRunner` 的 `BalancedLearningPriority` 如何只修改 PPO 更新时的样本权重，而不改变观测/动作/奖励。
7. 看懂训练输出目录中的 `params/{env,agent}.yaml`、`events.out.tfevents.*`、`git/*.diff`、`model_*.pt` 和 `.onnx`，并知道每类指标在哪里记录。
8. 面对“要改奖励 / 要改课程 / 要改 PPO / 要看某个指标”时，能直接定位到需要修改或查看的文件、函数、配置项。

## 5.2 问题背景：能跑通之后，真正的难点是“改得对”

阶段 2 我们已经用官方命令跑通了 5 轮短跑（256 环境、14 维动作、61 维观测、无 NaN），并且知道了训练入口如何读配置、创建环境、保存文件。但那只是证明了“**默认配置能跑**”。接下来无论是第 8 章修改奖励做对照实验，还是第 9 章开发新动作，都需要回答更具体的问题：

- 想改“速度跟踪”的权重，应该改哪个文件的哪一行？改完以后为什么 `params/env.yaml` 里的数没有变（或者为什么变了又没生效）？
- 为什么启动日志里的 `Episode_Reward/track_linear_velocity` 只有 `0.0092`，而权重是 `2.0`？这到底是好还是坏？
- 为什么第 0 轮就有 `Curriculum/action_rate_weight`，而 `Curriculum/feet_heading_weight` 要到 6000 轮以后才出现非零值？
- `Mean reward` 在 5 轮里都是负数，是训练崩了吗？和 `Episode_Reward` 有什么区别？
- 想换 PPO 的 `clip_param` 或学习率，改 `MicroduckRlCfg` 还是命令行参数？改 `params/agent.yaml` 有用吗？
- `VelocityRunner` 和普通的 `OnPolicyRunner` 差在哪？`BalancedLearningPriority` 到底改变了什么？
- 出现 `nan_state`、`time_out` 或 `Episode_Termination/fell_over` 时，数据流中哪一环产生的？

本章的目标就是把这些问题变成一套**可查、可改、可验证的工程地图**。

## 5.3 第一性原理：训练工程的最小闭环

### 5.3.1 四层对象：配置 → 管理器 → rollout → 更新/日志

把训练想象成一条流水线（对应第 2、3 章调用链在第 5 章的展开）：

```text
[配置文件/工厂]
  env_cfg  (ManagerBasedRlEnvCfg)       ──► Scene/Simulation + 各 Manager
  agent_cfg (RslRlOnPolicyRunnerCfg)    ──► Runner → PPO 算法 + Logger
        │
        ▼
[环境管理器]  EventManager / CommandManager / ActionManager / ObservationManager
        │     RewardManager / TerminationManager / CurriculumManager / MetricsManager
        ▼
[一轮 rollout]  24 个控制步 × 256 个环境 = 6144 条 transition
        │      obs(61 actor / 76 critic), action(14), reward(标量), done, extras
        ▼
[PPO 更新]  compute_returns (GAE) → 5 epochs × 4 mini-batches = 20 次 batch 更新
        │     surrogate loss + value loss - entropy + symmetry loss
        ▼
[记录/保存]  Logger（TensorBoard + 控制台）→ 每 250 轮 .pt + 自动 .onnx
```

三个关键事实先记住：

1. **配置对象会被深拷贝进管理器**：`EventManager`/`RewardManager`/`CommandManager` 在初始化时 `deepcopy(cfg)`，所以训练中课程函数必须修改**管理器内部的 live term_cfg**，改 `env.cfg` 上的原始对象不会生效。源码注释明确写了这一点：`reward_weight` 的 docstring 说 “Mutates the live RewardManager term cfg (not env.cfg, which is a deepcopy at manager init)”；`com_range_curriculum` 也提醒 “must update live EventManager term_cfg, not env.cfg.events”。`[源码：src/mjlab_microduck/tasks/mdp.py:3584-3603, 3606-3643]`
2. **`params/env.yaml` 是训练开始前保存的配置快照，不是训练过程中的实时状态**：`mjlab/scripts/train.py:159-163` 在创建 runner 之前 `dump_yaml`；课程之后改变的是内存中的 term cfg，不会回写这个 YAML。因此看 `env.yaml` 只能看到初始权重/初始范围，训练过程中的变化要看 `Curriculum/*` 日志指标或源码。`[源码 + 本机实测]`
3. **奖励有 `dt` 缩放**：环境配置 `scale_rewards_by_dt: true`，`RewardManager.compute()` 中 `value = func(...) * weight * dt`（`dt = 0.02 s`）。所以权重 `-1.0` 对应的实际每步贡献是 `-1.0 × raw_cost × 0.02`，不是 `-1.0 × raw_cost`。这也是为什么 `Episode_Reward` 数值看起来很小。`[源码：mjlab/managers/reward_manager.py:116-131；env.yaml:2664]`

### 5.3.2 一轮迭代的数据流与张量形状

以短跑配置（256 环境、24 步/轮）为例：

| 量 | 形状/大小 | 来源 |
|---|---|---|
| actor 观测 `obs["actor"]` | `(256, 61)` | `ObservationManager` 拼接 8 项 |
| critic 观测 `obs["critic"]` | `(256, 76)` | 多出 `base_lin_vel` 与足部信息 |
| 动作 `actions` | `(256, 14)` | actor 高斯采样（训练）/确定性（部署） |
| 奖励 `rewards` | `(256,)` | `RewardManager.compute()`（19 项加权和 × dt） |
| 完成标志 `dones` | `(256,)` 布尔/浮点 | `TerminationManager` + 超时 |
| rollout 步数 | 24 | `agent.num_steps_per_env` |
| 一轮 transition 总数 | 256 × 24 = **6144** | 短跑日志 `Total steps` 每轮增加 6144 |
| 一次 PPO 更新内的 mini-batch 数 | 5 epochs × 4 minibatches = **20** | `num_learning_epochs`、`num_mini_batches` |
| 每个 mini-batch 大小 | 6144 ÷ 4 = **1536**（256 环境时） | rollout 数据均匀分成 `num_mini_batches` 份 |
| 正式 4096 环境时一轮 transition | 4096 × 24 = **98,304** | 默认任务配置；`num_mini_batches=4` 时每批 24,576 |

更细的数据流（一次 iteration）：

```text
obs = env.get_observations()
for step in range(24):                          # OnPolicyRunner.learn
    actions = alg.act(obs)                      # actor 采样 + critic 估 V + 保存 old_log_prob
    obs, rewards, dones, extras = env.step(actions)
    alg.process_env_step(obs, rewards, dones, extras)  # 写 storage；处理 timeout bootstrap
    logger.process_env_step(...)                # 累计回合奖励/长度
alg.compute_returns(obs)                        # 反向 GAE → returns / advantages（归一化）
loss = alg.update()                             # 20 次 mini-batch 更新；清空 storage
logger.log(...)                                 # 控制台 + TensorBoard
if it % 250 == 0 or 结束: runner.save(...)      # .pt + 自动 .onnx
```

`[源码：rsl_rl/runners/on_policy_runner.py:56-134；rsl_rl/algorithms/ppo.py:139-209,211-416]`

### 5.3.3 奖励、权重符号与 `Episode_Reward` 的真实含义

在改奖励之前，必须先把三个容易混淆的量区分开：

1. **单步原始项值** `raw_term`：奖励函数（如 `track_linear_velocity`）返回的标量/向量；
2. **单步加权环境奖励** `r_t = Σ_i weight_i × raw_term_i × dt`：其中 `dt=0.02`（因为 `scale_rewards_by_dt=true`）；`RewardManager` 在 `compute(dt)` 中执行。`[源码：reward_manager.py:116-131]`
3. **项级回合指标** `Episode_Reward/<name>`：`_episode_sums[name]` 累加每步 `value`（已含 weight 和 dt），在环境 reset 时取平均后除以 `max_episode_length_s`（20 s）写入 `extras`；`Logger` 再把一轮内所有 episode 的值取平均写到 TensorBoard/控制台。`[源码：reward_manager.py:100-110；rsl_rl/utils/logger.py:157-179；env.yaml:1600]`

因此：

- 如果某个回合很短（例如初始策略 21 个控制步 ≈ 0.42 s 就摔倒），它的 `Episode_Reward` 会被除以 20 s，数值看起来很小（短跑日志里 `track_linear_velocity: 0.0092` 就是这种情况）；这不等于“权重 2.0 没有生效”，而是**归一化分母是最大回合长度 20 s**。`[源码 + 推断：数值与日志吻合]`
- `Mean reward`（控制台）是 `Logger.rewbuffer` 中最近 100 个完整回合的**回合总奖励**（`cur_reward_sum` 累加 `env.step` 返回的已缩放奖励），它不是 `Episode_Reward` 的平均，也不除以 20 s；短回合时它可能接近 0 或为负。`[源码：logger.py:111-130,195-202,232-237]`
- 权重符号要结合函数定义看：**正向奖励函数**（返回 [0,1] 左右的分数）通常配正权重（如 `track_linear_velocity +2.0`、`head_pose_tracking +2.0`）；**代价/惩罚函数**（返回非负 cost）通常配负权重（如 `foot_clearance -2.0`、`body_ang_vel -0.05`）。但存在特例：`head_pose_bias_penalty` 返回**负数**（`-mean(|EMA(err)|)`），权重却是正的课程值（0→3.0）。所以千万不要只看权重正负，必须看函数返回值。`[源码：tasks/mdp.py:5700；terms.py；AGENTS.md 的 sign convention 说明]`

### 5.3.4 回合终止、timeout bootstrap 与 NaN 防护

本项目速度任务的 4 个终止条件（`params/env.yaml:2282-2301` 与源码一致）：

| 终止名 | 函数/条件 | `time_out` 标志 | 含义 |
|---|---|---|---|
| `time_out` | `env.episode_length_buf >= env.max_episode_length`；`episode_length_s=20.0`，即 1000 个控制步 | `true` | 到达时间上限 |
| `fell_over` | `bad_orientation(limit_angle=1.2217304763960306 rad≈70°)`：由 `projected_gravity_b` 计算躯干与竖直方向夹角，超过 70° | `false` | 摔倒/倾倒 |
| `out_of_terrain_bounds` | 若地形是 generator，越出地形边界一定 margin；**平面地形直接返回全 False** | `true` | 跑出 terrain；平地速度任务里实际不触发（日志中恒为 0） |
| `nan_state` | `robot_state_is_nan()`：检查关节位置/速度、根位置/四元数/速度、接触力等是否非有限 | `false` | 物理数值 NaN/Inf 保护，立即 reset |

`[源码：mjlab/envs/mdp/terminations.py:19-32；tasks/velocity/mdp/terminations.py:32-65；tasks/mdp.py:1105-1146；本机实测：env.yaml 与短跑日志]`

**timeout bootstrap**：在 PPO 的 `process_env_step` 中，如果 `extras["time_outs"]` 为真，就会把 `gamma × V(s_t) × time_outs` 加回奖励。直觉是：因为 20 秒时间到而强制结束并不是“任务失败”，不能用 0 未来回报惩罚它，应该用 critic 对截断时刻的价值估计做 bootstrap；而 `fell_over`/`nan_state` 是真正失败，不 bootstrap。`[源码：ppo.py:162-179；TerminationTermCfg.time_out 标志]`

**NaN 防护补丁（`tasks/mdp.py:24-67`）**：
- Patch 1：`RewardManager.compute` 后对奖励和 `_episode_sums` 做 `nan_to_num`，防止 NaN 奖励进入 PPO buffer；
- Patch 2：`PPO.compute_returns` 后对 `advantages/returns` 做 `nan_to_num`，防止极端课程跳变使优势归一化爆炸；
- `nan_state` 终止则把物理已经 NaNs 的环境立即 reset，避免 NaN 传播到下一个观测；
- 启动时打印 `[mdp] Patches 1-2 active: NaN-safe reward/advantage`；短跑日志 5 轮 `Episode_Termination/nan_state: 0.0000` 说明没有触发该终止。

### 5.3.5 课程（curriculum）：按“环境累计控制步”改难度

课程不是新算法，而是根据训练进度修改任务参数。本项目速度任务有 **9 个活跃课程项**（短跑日志 `CurriculumManager` 与 `env.yaml` 一致）：`action_rate_weight`、`standing_envs`、`head_pose_range`、`body_pose_range`、`com_range`、`head_com_range`、`head_pose_bias_weight`、`straight_yaw_bias_weight`、`feet_heading_weight`。`[本机实测：env.yaml:2385-2586；源码：microduck_velocity_env_cfg.py:776-907；wonderduck/tasks/velocity/terms.py:35-53]`

**时钟是什么**：所有 `step` 都是 `env.common_step_counter`，即**所有并行环境累计的控制步数**；每轮迭代每环境走 `num_steps_per_env=24` 步，所以：

```text
第 k 轮迭代对应的步数 ≈ k × 24
500 轮 = 12,000 步     1000 轮 = 24,000 步     1500 轮 = 36,000 步
2000 轮 = 48,000 步    6000 轮 = 144,000 步    12000 轮 = 288,000 步
```

`[源码：terms.py:9-10；microduck_velocity_env_cfg.py:783-788；env.yaml curriculum 阶段]`

| 课程项 | 函数 | 阶段（`step` 为累计控制步） | 作用 |
|---|---|---|---|
| `action_rate_weight` | `reward_weight` | step 0→-0.1；12000→-0.2；18000→-0.4；24000→-0.6；30000→-0.8；36000→-1.0（即 500/750/1000/1250/1500 轮） | 先让步态学出来，再逐步加大动作平滑惩罚 |
| `standing_envs` | `standing_envs_curriculum` | 0→0.02；12000→0.05；18000→0.1；24000→0.15；36000→0.2；48000→0.25 | 逐渐增加“零速度指令站立”环境比例（2%→25%） |
| `head_pose_range` | `pose_command_range_curriculum` | 0→±0.05/±0.05/±0.07/±0.015；12000→±0.17/±0.17/±0.21/±0.047；24000→±0.39/±0.39/±0.49/±0.11；36000→±0.72/±0.72/±0.91/±0.20；48000→±1.10/±1.10/±1.40/±0.31（依次 neck_pitch/head_pitch/head_yaw/head_roll） | 头姿指令范围分 5 阶段从 5% 扩到 100% 机械可达范围 |
| `body_pose_range` | `pose_command_range_curriculum` | 仅 0 阶段：x/y/z ±0.005 m，roll/pitch/yaw ±0.05 rad | 速度任务保持极小 body 指令范围（body_pose_tracking 权重 0，主要维持输入槽） |
| `com_range` | `com_range_curriculum` | 0→0.003；12000→0.005；24000→0.01；36000→0.015 m | 躯干质心随机化范围先小后大，避免一开始超出脚支撑面 |
| `head_com_range` | `com_range_curriculum` | 0→0.003；12000→0.005；24000→0.01 m | 头部组件质心随机化范围 |
| `head_pose_bias_weight` | `reward_weight` | 0→0.0；14400（600 轮）→1.0；24000（1000 轮）→2.0；36000（1500 轮）→3.0 | 步态建立后逐步启用头姿 DC 偏差惩罚 |
| `straight_yaw_bias_weight` | `reward_weight` | 0→0.0；144000（6000 轮）→-0.125；192000→-0.25；240000→-0.375；288000→-0.5 | 很后期才启用偏航/零轴偏差惩罚 |
| `feet_heading_weight` | `reward_weight` | 0→0.0；144000→-0.025；192000→-0.05；240000→-0.075；288000→-0.1 | 很后期才逐步启用脚朝向代价 |

**另外**：代码中移除了基础配置的两个课程项：`terrain_levels`（非 rough 时删除；平地不需要地形升级）和 `command_vel`（删除；速度指令范围固定，不做 widening curriculum）。`[源码：microduck_velocity_env_cfg.py:887-890]`

**课程函数如何修改 live cfg**：
- `reward_weight`：取 `env.reward_manager.get_term_cfg(reward_name)`，按最新已过阶段的权重写入 `term_cfg.weight`；返回当前权重用于日志。`[源码：tasks/mdp.py:3584-3603]`
- `standing_envs_curriculum`：取 `env.command_manager.get_term(command_name).cfg`，设置 `rel_standing_envs`。`[源码:3437-3474]`
- `pose_command_range_curriculum`：取 `env.command_manager.get_term(command_name).cfg`，设置 `ranges`。`[源码:5905-5933]`
- `com_range_curriculum`：取 `env.event_manager.get_term_cfg(event_name)`，设置 `params["ranges"]`。`[源码:3606-3643]`
- `CurriculumManager` 每步调用各 term 并把返回值记录为 `extras["Curriculum/<term_name>"]`（或 `Curriculum/<term>/<key>`），因此日志中的 `Curriculum/action_rate_weight` 等就是**实时生效值**。`[源码：curriculum_manager.py:95-107]`

## 5.4 核心概念与术语

以下术语首次系统出现在本章，已登记到 `learning/_harness/01_glossary.md`；`PPO`、`rsl_rl`、`mjlab`、`课程`、`回合`、`轮次`、`rollout` 等第 3 章已有条目不再重复。

| 术语 | 中文解释 | 在本项目中的位置/数值 |
|---|---|---|
| 策略梯度 / 代理目标（surrogate objective） | 用重要性采样比率加权的策略更新目标 | `ppo.py:296-313`：`ratio = exp(new_log_prob - old_log_prob)`，裁剪后取 min/max |
| 概率比（probability ratio） | 新策略与旧策略对同一动作概率之比 | `r_t(θ)=π_θ(a|o)/π_old(a|o)`；被 `clip_param=0.2` 裁剪 |
| 裁剪价值损失（clipped value loss） | 限制 critic 单次更新幅度 | `use_clipped_value_loss=true`；`value_clipped = old_value + clamp(new-old, ±0.2)` |
| 熵奖励（entropy bonus） | 鼓励策略保持探索的项 | `entropy_coef=0.01`；总 loss 中减去 `entropy_coef × entropy` |
| KL 散度（KL divergence） | 新旧策略分布差异的度量 | `desired_kl=0.01`；用于自适应学习率 |
| 自适应学习率（adaptive learning rate） | 按观测到的 KL 自动调大/调小学习率 | `kl > 2×desired_kl` 则 `/1.5`；`kl < 0.5×desired_kl` 则 `×1.5`，裁剪到 `[1e-5, 1e-2]` |
| 优势归一化（advantage normalization） | 将一批优势减去均值并除以标准差 | `compute_returns` 末尾：`(A - mean)/(std+1e-8)`（`normalize_advantage_per_mini_batch=false` 时整批归一化） |
| mini-batch / epoch | PPO 每轮数据更新时分批与重复训练次数 | `num_learning_epochs=5`、`num_mini_batches=4` → 每轮 20 次更新 |
| timeout bootstrap | 因时间上限截断时的价值自举 | `ppo.py:174-179`，用 `gamma × V(s_t)` 补偿 `time_outs` |
| `scale_rewards_by_dt` | 奖励是否乘以控制步长 dt | env.yaml `true`；`dt=0.02 s` |
| `Episode_Reward/<name>` | 奖励项级回合指标（已加权并按 dt 缩放，除以最大回合长度） | 短跑日志中的 `Episode_Reward/track_linear_velocity` 等 |
| `Curriculum/<name>` | 课程项当前值（实时） | 日志 `Curriculum/action_rate_weight: -0.1000` 等 |
| `Metrics/<name>` | 环境/奖励函数写入的调试指标 | 日志 `Metrics/refinement_fraction: 0.0000` 等 |
| 优先级采样（learning priority） | 对特定样本的优势加权 | `BalancedLearningPriority`：5000–15000 轮，停止/慢侧移样本权重 1→2 |
| 环境步计数（`common_step_counter`） | 所有并行环境累计控制步数 | 课程时钟；checkpoint 的 `env_state` 保存，resume 继承，warm start 可重置 |
| 时间戳 run 目录 | 每次训练的独立输出目录 | `logs/rsl_rl/<experiment_name>/<YYYY-MM-DD_HH-MM-SS>_<run_name>/` |

## 5.5 系统结构与数据流

### 5.5.1 训练轮次的全景图

```mermaid
flowchart TD
  CFG["配置快照<br/>env.yaml / agent.yaml"] --> MGR["ManagerBasedRlEnv<br/>Event/Command/Action/Obs/Reward/Termination/Curriculum/Metrics"]
  MGR --> OBS["观测: actor (N,61) / critic (N,76)"]
  OBS --> ACT["actor 采样动作 (N,14)"]
  ACT --> STEP["env.step(): 4 个物理子步<br/>RewardManager 计算 r_t = Σ w·raw·dt<br/>TerminationManager 判断 done"]
  STEP --> STORE["RolloutStorage: 24 步<br/>N×24 transitions"]
  STORE --> GAE["compute_returns()<br/>反向 GAE, advantage 归一化"]
  GAE --> UPD["PPO.update()<br/>5 epochs × 4 minibatches<br/>surrogate + value - entropy + symmetry"]
  UPD --> LOG["Logger.log()<br/>TensorBoard + 控制台"]
  LOG --> SAVE{"能否被 save_interval 整除?<br/>或训练结束?"}
  SAVE -->|是| CKPT["runner.save()<br/>model_N.pt + 自动 .onnx"]
  SAVE -->|否| NEXT["下一轮 iteration"]
  UPD --> NEXT
  NEXT --> MGR
  CUR["CurriculumManager 每步按 common_step_counter<br/>修改 live term cfg"] --> MGR
  PRIO["VelocityRunner: BalancedLearningPriority<br/>5000–15000 轮对优势加权"] -.-> UPD
```

### 5.5.2 配置分层与修改边界

| 层 | 对象/文件 | 作用 | 会被课程修改吗？ |
|---|---|---|---|
| 任务注册 | `wonderduck/tasks/__init__.py:25-33` | 把 `task_id` 映射到 env_cfg、play_env_cfg、rl_cfg、runner_cls | 否 |
| 任务工厂 | `wonderduck_velocity_env_cfg.py:27-66` | 复制基础 MicroDuck 配方、替换 WonderDuck 机器人/标定/奖励/命令/agent | 否（只构造初始对象） |
| 环境基础配方 | `microduck_velocity_env_cfg.py:193-909` | 机器人、传感器、动作、奖励项、事件、观测、命令、终止、课程定义 | 课程函数运行时修改 manager 内部 cfg，不修改已 dump 的 YAML |
| PPO 配置 | `microduck_velocity_env_cfg.py:912-949`、`symmetry.py:49-61`、`agent.yaml` | actor/critic MLP、PPO 超参、对称配置 | 运行中 adaptive lr 会变；其他超参固定 |
| Runner | `wonderduck/velocity_runner.py`、`runner.py`、`rsl_rl/runners/on_policy_runner.py` | 训练循环、sample priority、保存/加载、自动 ONNX | 否 |
| 日志/存档 | `rsl_rl/utils/logger.py`、`mjlab/scripts/train.py`、`wonderduck/runner.py` | 写 params/git diff/events/模型文件 | 写文件 |

## 5.6 本项目实操过程：只用已有短跑数据核对训练配置

以下只读检查都在 `/home/kelly/WonderDuck_RL/wonderduck_rl` 执行；数据来自 2026-12-28 短跑 run，不需要重新训练。

### 5.6.1 查看实际生效的 PPO 配置

**请你执行：**

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
grep -nE '^(seed|num_steps_per_env|max_iterations|save_interval|logger|experiment_name|run_name|clip_actions):' \
  logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/params/agent.yaml
grep -nE '^(num_learning_epochs|num_mini_batches|learning_rate|schedule|gamma|lam|entropy_coef|desired_kl|max_grad_norm|value_loss_coef|use_clipped_value_loss|clip_param|normalize_advantage_per_mini_batch|optimizer):' \
  logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/params/agent.yaml
```

**本机实测值：**

```text
seed: 42
num_steps_per_env: 24
max_iterations: 5              # CLI 覆盖；MicroduckRlCfg 默认 50000
save_interval: 250
experiment_name: wonderduck_velocity
run_name: velocity
logger: tensorboard
clip_actions: null
num_learning_epochs: 5
num_mini_batches: 4
learning_rate: 0.001
schedule: adaptive
gamma: 0.99
lam: 0.95
entropy_coef: 0.01
desired_kl: 0.01
max_grad_norm: 1.0
value_loss_coef: 1.0
use_clipped_value_loss: true
clip_param: 0.2
normalize_advantage_per_mini_batch: false
optimizer: adam
```

### 5.6.2 查看 19 个奖励项的初始权重和函数

**请你执行：**

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
awk '/^rewards:/{f=1} /^terminations:/{f=0} f' \
  logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/params/env.yaml | \
  grep -E '^  [a-z_]+:|func:|weight:' | head -80
```

**本机实测（初始权重，注意 `head_pose_bias`/`feet_heading`/`straight_yaw_bias` 后续会被课程打开）：**

```text
track_linear_velocity            2.0
track_angular_velocity           2.0
upright                          2.0
pose                             1.0
body_ang_vel                    -0.05
angular_momentum                -0.02
dof_pos_limits                  -1.0
action_rate_l2                  -0.1
air_time                         3.0
foot_clearance                  -2.0
foot_swing_height               -0.25
foot_slip                       -0.1
self_collisions                 -1.0
head_pose_tracking               2.0
body_pose_tracking               0.0
head_pose_bias                   0.0   # 600 轮后 → 1/2/3
speed_progress                   2.0
feet_heading                     0.0   # 6000 轮后 → -0.025/.../-0.1
straight_yaw_bias                0.0   # 6000 轮后 → -0.125/.../-0.5
```

> **提示**：`env.yaml` 是训练开始前的快照，所以 `head_pose_bias`、`feet_heading`、`straight_yaw_bias` 在这里显示 0.0，但训练到一定步数后会在 live cfg 中变成非零；要看实时值请跟踪日志里的 `Curriculum/*` 指标。`[源码 + 本机实测]`

### 5.6.3 查看终止条件和课程阶段

**请你执行：**

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
sed -n '2282,2302p' logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/params/env.yaml
grep -nE '^  (action_rate_weight|standing_envs|head_pose_range|body_pose_range|com_range|head_com_range|head_pose_bias_weight|straight_yaw_bias_weight|feet_heading_weight):' \
  logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/params/env.yaml
```

**本机实测：**

- 终止：`time_out`、`fell_over`（`limit_angle: 1.2217304763960306`）、`out_of_terrain_bounds`、`nan_state`（`sensor_names: [feet_ground_contact]`）；
- 9 个课程名称全部存在；具体阶段值见 5.3.5 表格（与 `env.yaml:2385-2586` 一致）。

### 5.6.4 用短跑日志理解每个输出块

**请你执行：**

```bash
cd /home/kelly/WonderDuck_RL
grep -nE 'Learning iteration 0/5|Total steps:|Steps per second:|Collection time:|Learning time:|Mean value loss:|Mean surrogate loss:|Mean entropy loss:|Mean symmetry loss:|Mean reward:|Mean episode length:|Mean action std:|Episode_Reward/track_linear_velocity|Episode_Reward/upright|Episode_Reward/action_rate_l2|Episode_Termination/nan_state|Curriculum/action_rate_weight|Curriculum/feet_heading_weight|Metrics/refinement_fraction' \
  learning/labs/stage2_reproduction/short_trial_stage2.log | head -30
```

**本机实测（iteration 0/5 的例子）：**

```text
Learning iteration 0/5
Total steps: 6144             # 256 环境 × 24 步
Collection time: 3.285s
Learning time: 0.117s         # 20 次 mini-batch 更新的时间
Mean value loss: 0.1223
Mean surrogate loss: -0.0096
Mean entropy loss: 19.8486
Mean symmetry loss: 0.0253
Mean reward: -0.65
Mean episode length: 21.24
Mean action std: 1.00
Episode_Reward/track_linear_velocity: 0.0092
Episode_Reward/upright: 0.0080
Episode_Reward/action_rate_l2: -0.0257
Episode_Termination/nan_state: 0.0000
Curriculum/action_rate_weight: -0.1000
Curriculum/feet_heading_weight: 0.0000
Metrics/refinement_fraction: 0.0000
```

读法：

- `Learning time 0.117s` 对应 6144 条 transition、5 epoch × 4 mini-batch 的 PPO 更新；收集时间 3.285s 包含第一次 Warp 编译/缓存初始化，后续稳定在 1.1s 左右。
- `Mean entropy loss: 19.8486` 是损失报告里的熵数值（不是越小越好；RL 训练中熵会随探索衰减）。
- `Mean reward: -0.65` 是最近 100 个完成回合的回合总奖励均值；`Mean episode length: 21.24` 是控制步数，说明随机初始策略很快摔倒，符合 smoke test 的预期。
- `Episode_Reward/track_linear_velocity: 0.0092` 是项级回合指标（除以 20 s 最大回合长度），不要拿它和权重 2.0 直接比较。
- `Curriculum/action_rate_weight: -0.1000` 是当前 live 权重（step 0 阶段）；`feet_heading_weight: 0.0000` 是因为还在 6000 轮以前；`Metrics/refinement_fraction: 0.0000` 是 refinement 阶段尚未开始。
- `Episode_Termination/nan_state: 0.0000` 说明没有环境因 NaN 终止。

### 5.6.5 用算术核对迭代/课程时钟

**请你执行（也可以用计算器手算）：**

```bash
python3 - <<'PY'
N = 256
steps_per_env = 24
iters = 5
per_iter = N * steps_per_env
print("transitions/iter:", per_iter)
print("5 iters total:", per_iter * iters)
print("minibatch size (4):", per_iter // 4)
for k in (500, 1000, 1500, 2000, 6000, 12000):
    print(k, "iterations ->", k * steps_per_env, "env steps")
print("4096 envs per iter:", 4096 * steps_per_env, "minibatch:", 4096 * steps_per_env // 4)
PY
```

**预期输出（本机算术）：**

```text
transitions/iter: 6144
5 iters total: 30720
minibatch size (4): 1536
500 iterations -> 12000 env steps
1000 iterations -> 24000 env steps
1500 iterations -> 36000 env steps
2000 iterations -> 48000 env steps
6000 iterations -> 144000 env steps
12000 iterations -> 288000 env steps
4096 envs per iter: 98304 minibatch: 24576
```

与短跑日志 `Total steps` 的 6144、12288、18432、24576、30720 逐项一致。

## 5.7 关键代码讲解

### 5.7.1 从任务注册到环境配置：谁创建了 `Mjlab-Velocity-Flat-Wonderduck`

```python
# src/mjlab_microduck/wonderduck/tasks/__init__.py
_velocity_env, _velocity_agent = make_velocity_config()
_velocity_play_env, _ = make_velocity_config(play=True)
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Wonderduck",
    env_cfg=_velocity_env,
    play_env_cfg=_velocity_play_env,
    rl_cfg=_velocity_agent,
    runner_cls=VelocityRunner,
)
```

调用关系：

1. `wonderduck/tasks/__init__.py:25-33` 调用 `make_velocity_config()`（定义在 `wonderduck/tasks/wonderduck_velocity_env_cfg.py:27-66`）；
2. `make_velocity_config()` 先 `deepcopy(make_microduck_velocity_env_cfg(play=play))`（定义在 `tasks/microduck_velocity_env_cfg.py:193`），再替换机器人/标定/事件/噪声/奖励/命令：
   - `robot = deepcopy(WONDERDUCK_WALK_ROBOT_CFG)` → `cfg.scene.entities = {"robot": robot}`；
   - `configure_calibration(cfg, parameters, "official")` → 延迟等标定设置（第 4 章）；
   - `cfg.events["foot_friction"].params["ranges"] = (.4, 1.5)`；
   - `cfg.events["randomize_joint_friction"].func = randomize_bam_friction`；
   - `cfg.events["ground_contact_alignment"] = ...`；
   - 修改 actor 观测噪声（`base_ang_vel ±0.06`、`projected_gravity ±0.03`、`joint_pos ±0.01`）；
   - `cfg.commands["twist"] = MotionSequenceCommandCfg(...)`，`head_pose.zero_command_prob=.25`；
   - `configure_rewards(cfg, play=play)`（`tasks/velocity/terms.py:8`）；
   - `cfg.scene.num_envs = cfg.scene.terrain.num_envs = 1 if play else 4096`，`cfg.seed=42`；
   - `agent = deepcopy(MicroduckRlCfg)`，设置 `entropy_coef=.01`、`symmetry_cfg=deepcopy(SYMMETRY_CFG)`、`experiment_name="wonderduck_velocity"`、`run_name="velocity"`。
3. `make_microduck_velocity_env_cfg()` 内部（`tasks/microduck_velocity_env_cfg.py:193-909`）依次配置：
   - **场景/传感器**：`feet_ground_contact`、`self_collision`、`foot_height_scan`（第 4 章）；
   - **动作**：`joint_pos` action scale 从 0.5 改为 1.0（271-273）；
   - **奖励**：速度/姿态/安全项（275-360）；
   - **事件与 DR**：`reset_base`、`reset_robot_joints`、`reset_action_history`、足底摩擦、编码器偏置、质心、质量/惯量、关节摩擦、armature、推力、NaN 终止（361-529）；
   - **观测**：删除 actor 的 `base_lin_vel`/`height_scan`，把 `base_lin_vel` 只加入 critic；编码器偏置/IMU 误差/噪声/延迟（531-635）；
   - **命令**：twist 固定范围 + 转弯桶；head/body pose 命令；head/body command 观测项；head/body 奖励项；head_pose_bias（637-745）；
   - **地形**：平地 `plane` 或 rough terrain generator（747-774）；
   - **课程**：9 项课程与移除默认的 `terrain_levels`/`command_vel`（776-907）；
   - **Agent 默认值**：`MicroduckRlCfg`（912-949）。

### 5.7.2 19 个奖励项逐项地图

> 位置速查：配置在 `wonderduck/tasks/velocity/terms.py:8-53` 和 `tasks/microduck_velocity_env_cfg.py:275-360`；实现主要在 `wonderduck/tasks/velocity/{tracking,clearance,common}.py`、`tasks/mdp.py` 和 mjlab 的 `tasks/velocity/mdp/rewards.py` / `envs/mdp/rewards.py`。  
> 下表权重是短跑 `env.yaml` 的**初始快照**；课程会动态修改其中部分权重。

| # | 奖励项 | 初始权重 | 函数/实现位置 | 核心含义（直觉） |
|---:|---|---:|---|---|
| 1 | `track_linear_velocity` | +2.0 | mjlab `tasks/velocity/mdp/rewards.py:27-44` | `exp(-(‖cmd_xy−v_xy‖²+v_z²)/std²)`，`std=√0.1≈0.316`；跟踪前进/侧移速度，并惩罚垂直速度 |
| 2 | `track_angular_velocity` | +2.0 | `tracking.py:209-252`（`MovingAngularTrackingReward`） | 平移命令 >0.05 m/s 时用 0.3s 低通后的角速度/航向速率误差，`std=√0.5≈0.707`；平移不活跃时退回瞬时 `track_angular_velocity` |
| 3 | `upright` | +2.0 | mjlab `rewards.py:67-110` | `exp(-‖projected_gravity_xy‖²/std²)`，`std=√0.05≈0.2236`；惩罚躯干倾斜，保持直立 |
| 4 | `pose` | +1.0 | mjlab `rewards.py:385-466`（`variable_posture`） | 仅腿部关节（排除 neck/head）相对 HOME 的误差，按速度区间选 `std_standing/Walking`，`exp(-mean(err²/std²))`；`walking_threshold=0.01` |
| 5 | `body_ang_vel` | -0.05 | `clearance.py:576-584`（`lateral_body_damping`） | 躯干 x/y 角速度平方代价；侧移指令时用 `lateral_gain=2.0` 增强阻尼；weight 为负的 cost |
| 6 | `angular_momentum` | -0.02 | mjlab `rewards.py:196-206` | `root_angmom` 传感器角动量模平方代价；抑制不自然旋转 |
| 7 | `dof_pos_limits` | -1.0 | mjlab `envs/mdp/rewards.py:81-96` | 关节超出软限位的距离之和（cost，负权重惩罚） |
| 8 | `action_rate_l2` | -0.1 | `clearance.py:467-498`（`MotionTargetMarginCost`） | 基础动作变化平方代价 + 移动目标超阈值（`training_step_rad=0.2618`）的额外代价；`refinement` 144000–288000 步渐入；课程将权重逐步提高到 -1.0 |
| 9 | `air_time` | +3.0 | `tracking.py:484-501`（`lateral_air_time_reward`） | 脚腾空时间在 0.125–0.3s 内得分（`feet_air_time`）；有侧移指令且 0.1–0.3 m/s 时逐步减免（fade 144000–288000 步） |
| 10 | `foot_clearance` | -2.0 | `clearance.py:525-574`（`SafeFootMotionCost`） | 实际脚掌顶点离地不足 0.02m/过高/低速边沿/脚掌倾斜（>20°）的代价；refinement 阶段叠加边沿/倾斜项；负权重惩罚 |
| 11 | `foot_swing_height` | -0.25 | `clearance.py:422-465`（`MotionSwingClearanceCost`） | 每次落地前脚掌峰值高度偏离 `target_height=0.02`、`tolerance=0.01` 的代价；首次摆动/停止重启有额外倍数，refinement 144000–288000 步渐入 |
| 12 | `foot_slip` | -0.1 | mjlab `rewards.py:326-353` | 有运动指令且脚接触地面时，脚 site 水平速度平方和（`feet_ground_contact`）；惩罚打滑 |
| 13 | `self_collisions` | -1.0 | `common.py:187-218`（`standing_self_collision_cost`） | `self_collision` 传感器在控制步内的峰值接触通道数；负权重惩罚自碰撞 |
| 14 | `head_pose_tracking` | +2.0 | `tracking.py:471-482` + `tasks/mdp.py:5514-5578` | 4 个颈/头关节相对 HOME 误差的 per-joint Gaussian 均值 `exp(-(err/0.5)²)`；144000–288000 步后减去 roll 误差 ×1.0 的额外代价 |
| 15 | `body_pose_tracking` | 0.0 | `tasks/mdp.py:5706-5753` | 6 维 body pose 指令的 per-axis Gaussian 均值；速度任务权重为 0（保留输入槽，standing/env 任务会用） |
| 16 | `head_pose_bias` | 0.0（课程开启） | `tasks/mdp.py:5615-5703` | 对头姿误差 1s EMA 取 `-mean(abs(EMA))`（返回负值，正权重）；课程在 600/1000/1500 轮设为 1/2/3 |
| 17 | `speed_progress` | +2.0 | `tracking.py:146-340`（`StableLateralProgress`） | 低通 0.5s 后的速度在指令方向上的进展 quality（含横向误差/偏航误差/直立度、超调抑制、停止释放窗口）；纯侧移稳定时增益最高 2.5；fade 12000–36000 步 |
| 18 | `feet_heading` | 0.0（课程开启） | `tracking.py:503-511` + `common.py:50-78` | 非转弯时脚朝向/外八几何偏差代价；6000 轮后才开启，权重逐步到 -0.1 |
| 19 | `straight_yaw_bias` | 0.0（课程开启） | `tracking.py:393-469`（`RequestedReleaseBiasCost`） | 平移时持续偏航/零轴偏差以及停止释放过渡的偏航代价；6000 轮后逐步开启到 -0.5 |

补充：

- `track_linear_velocity` 的 `std` 在源配置中写作 `math.sqrt(0.1)`（相当于方差 0.1），`upright` 的 `std` 写作 `math.sqrt(0.05)`，`track_angular_velocity` 的 `std` 写作 `math.sqrt(0.5)`；`std` 越小，偏离目标时奖励下降越快。`[源码：microduck_velocity_env_cfg.py:300-301,342-345；terms.py:11-12]`
- `head_pose_bias` 的源码注释解释了它为什么存在：头占总质量约 38%，走路时不可避免地晃动，瞬时严格跟踪的 Gaussian 会变成“不可能逃脱的税”，导致策略放弃行走；但**平均 DC 偏差**（通过抬头补偿重力下垂）是可消除的，所以用 L1 对 1s EMA 单独计价。`[源码：tasks/mdp.py:5625-5653；microduck_velocity_env_cfg.py:729-745]`
- 对 `feet_heading` 和 `straight_yaw_bias`，源码同样强调“开头不要把探索税加满”：权重到 6000 轮后才开启。`[源码：terms.py:8-10,47-53]`

### 5.7.3 终止与重置链路

```python
# 终止项定义（env.yaml 快照对应）
cfg.terminations["nan_state"] = TerminationTermCfg(
    func=microduck_mdp.robot_state_is_nan,
    time_out=False,
    params={"sensor_names": (feet_ground_cfg.name,)},
)
```

- `TerminationManager` 每个控制步计算 4 个终止项；`fell_over` 用 `bad_orientation(limit_angle=1.22173)`，`time_out` 用 `episode_length_buf >= max_episode_length`（1000 步）；`nan_state` 是自定义函数（检查整个物理状态和接触力）。
- `time_out` 和 `out_of_terrain_bounds` 标记 `time_out=True`，会进入 `extras["time_outs"]` 并触发 PPO 的 bootstrap；`fell_over`、`nan_state` 标记 `time_out=False`，不给 bootstrap。`[源码：env.yaml:2282-2301；ppo.py:174-179]`
- 环境 `step()` 中发生终止的环境会自动 reset；`reset_action_history` 会清除动作速率缓存，防止上回合的动作影响新回合的 `action_rate_l2` 计算（第 4 章已述）。
- `common_step_counter` 记录所有环境累计步数；checkpoint 保存它，resume 会恢复；`MICRODUCK_WARM_START=1` 时 Patch 5 把它和 `current_learning_iteration` 重置为 0，从而让课程从头开始（用于从一个任务权重 warm start 到另一个任务，避免直接跳到课程末期）。`[源码：tasks/mdp.py:116-144；wonderduck/runner.py:87-90]`

### 5.7.4 PPO 配置、对称性与更新实现

#### 配置来源

`MicroduckRlCfg`（`tasks/microduck_velocity_env_cfg.py:912-949`）继承 `RslRlOnPolicyRunnerCfg`：

```python
MicroduckRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(hidden_dims=(512,256,128), activation="elu",
                        obs_normalization=True,
                        distribution_cfg={"class_name":"GaussianDistribution",
                                          "init_std":1.0, "std_type":"scalar"}),
    critic=RslRlModelCfg(hidden_dims=(512,256,128), activation="elu",
                         obs_normalization=True),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
        entropy_coef=0.01, num_learning_epochs=5, num_mini_batches=4,
        learning_rate=1.0e-3, schedule="adaptive", gamma=0.99, lam=0.95,
        desired_kl=0.01, max_grad_norm=1.0,
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None),
    experiment_name="velocity", run_name="velocity",
    save_interval=250, num_steps_per_env=24, max_iterations=50_000,
)
```

`make_velocity_config` 又覆盖/注入：`agent.algorithm.entropy_coef=.01`、`agent.algorithm.symmetry_cfg=deepcopy(SYMMETRY_CFG)`、`experiment_name="wonderduck_velocity"`、`run_name="velocity"`、`seed=42`、`logger="tensorboard"`、`upload_model=False`、`resume=False`。`[源码：wonderduck_velocity_env_cfg.py:54-65]`
最终生效值由 `mjlab/scripts/train.py` 在 runner 创建**之前**写入 `params/agent.yaml`；命令行 `--agent.max-iterations 5` 会覆盖默认 50000。`[源码：train.py:159-165；本机实测 agent.yaml]`

**对称配置**（`tasks/symmetry.py:49-61`）：

```python
SYMMETRY_CFG = {
    "use_data_augmentation": False,
    "use_mirror_loss": True,
    "mirror_loss_coeff": 0.5,
    "data_augmentation_func": "mjlab_microduck.tasks.symmetry.microduck_vel_symmetry",
}
```

镜像规则（`symmetry.py:26-39`）：左右腿关节交换（0-4 ↔ 9-13），颈/头 5-8 不动；按轴方向取反（hip_yaw/roll、hip_pitch/knee/ankle、head_yaw/roll 取反，pitch 不取反）；`base_ang_vel` 取反 roll 和 yaw；`projected_gravity` 取反 gy；twist 取反 lin_vel_y 和 ang_vel_z；head command 取反 yaw/roll；body command 取反 y/roll/yaw。因为 `use_data_augmentation=False`、`use_mirror_loss=True`，PPO 在每个 mini-batch 中额外对“镜像后的观测”计算 actor 的均值动作，并让镜像后的动作与“原动作的镜像”之间的 MSE 以系数 0.5 计入 loss。`[源码：ppo.py:315-346；symmetry.py:118-169]`

#### PPO 的核心计算（`rsl_rl/algorithms/ppo.py`）

1. **采样（`act`）**：  
   `actions = actor(obs, stochastic_output=True)`，并保存 `actions_log_prob`、`values`、`distribution_params`、`observations`。`[源码:139-150]`

2. **处理环境步（`process_env_step`）**：  
   更新 actor/critic 观测归一化器；写奖励/done；若 `extras["time_outs"]` 存在则加 `gamma * V(obs) * time_outs`；加入 `RolloutStorage`；重置 actor/critic 的 RNN 状态（本项目 MLP 不涉及 recurrent）。`[源码:152-185]`

3. **GAE 与优势（`compute_returns`）**：  
   对 24 步反向遍历：

   ```text
   delta_t = r_t + γ·(1−done_t)·V_{t+1} − V_t
   A_t = delta_t + γ·λ·(1−done_t)·A_{t+1}
   R_t = A_t + V_t
   advantages = (returns − values − mean) / (std + 1e-8)
   ```

   其中 `gamma=0.99`、`lam=0.95`。`[源码:187-209]`

4. **PPO 更新（`update`）**：  
   采样 `storage.mini_batch_generator(num_mini_batches=4, num_learning_epochs=5)`，共 20 个 batch。每个 batch：

   ```text
   ratio = exp(new_log_prob − old_log_prob)
   surrogate = mean(max(−A·ratio, −A·clip(ratio, 1−ε, 1+ε)))   # 注意负号/最大化等价形式
   value_loss = mean(max((V−R)², (V_clipped−R)²))            # use_clipped_value_loss=True
   loss = surrogate + value_loss_coef·value_loss − entropy_coef·entropy
   ```

   若启用 symmetry：计算镜像观测下 actor 的均值动作与镜像动作的 MSE，`loss += mirror_loss_coeff × symmetry_loss`。随后反向传播、对 actor/critic 参数做 `clip_grad_norm_(max_grad_norm=1.0)`、Adam 更新；所有 batch 完成后清空 storage。`[源码:211-416]`

   补充：`desired_kl` 自适应学习率在每个 batch 比较 `kl_mean` 与 `desired_kl=0.01`：若 `kl_mean > 2×desired_kl` 则学习率 `/1.5`；若 `kl_mean < 0.5×desired_kl` 则 `×1.5`；范围 `[1e-5, 1e-2]`。`[源码:268-294]`

### 5.7.5 样本学习优先级：`VelocityRunner` 与 `BalancedLearningPriority`

`VelocityRunner` 只有十几行，但它在 `learn()` 外包了一层样本加权：

```python
# src/mjlab_microduck/wonderduck/velocity_runner.py
class VelocityRunner(WonderduckOnPolicyRunner):
    def learn(self, *args, **kwargs):
        priority = BalancedLearningPriority(self.alg, self.env.unwrapped)
        priority.install()
        try:
            return super().learn(*args, **kwargs)
        finally:
            priority.restore()
```

`BalancedLearningPriority`（`tasks/velocity/priority.py:95-125` 继承 `LearningPriority:42-89`）：

- `CONTRACT`：`window_s=1.2`，`begin_iteration=5000`，`end_iteration=15000`，`initial_factor=1.0`，`mature_factor=2.0`，`steps_per_iteration=24`；
- 在 `alg.act` 时，检测“刚刚从运动变为停止指令”的环境，打开 1.2s 窗口；在 5000–15000 轮间，对停止样本的 advantage 乘从 1→2 的权重；
- `BalancedLearningPriority` 还对“慢速纯侧移指令”（target `lin_vel_x=0`、`ang_vel_z=0`、`|lin_vel_y| ∈ [0.05, 0.15]`）再乘 1→2 的权重（默认 `low_factor=2.0`）；
- 在 `alg.update` 时把权重按均值归一化后注入 `batch.advantages`（临时存入 `st.observations["stop_learning_priority"]`，生成 batch 时取出并排除，不改 `batch.observations`、`rewards`、`actions` 或网络结构）；
- 结束后 `restore()` 原始 `alg.act`/`alg.update`，并把 `Metrics/ppo_stop_priority_*` 等写入 `env.extras["log"]`。`[源码：priority.py:1-125]`

它的作用是**在 PPO 更新层重新加权稀有但部署重要的指令样本**，不是修改奖励函数；是否真的提升某种指令的跟踪，需要用实验比较学习曲线（第 8 章会学习怎么设计对照），本章只确认其代码契约。`[推断：设计意图；待实验结果确认]`

### 5.7.6 日志、TensorBoard 与保存物

**目录结构（短跑实际生成）**：

```text
wonderduck_rl/logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/
├── events.out.tfevents.1798467233.kelly.21401.0   # TensorBoard 事件文件
├── git/WonderDuck_RL.diff                         # 代码仓库 commit/status/diff 记录
├── params/agent.yaml                              # 训练前保存的 PPO/网络配置快照
├── params/env.yaml                                # 训练前保存的环境配置快照
├── model_0.pt                                     # iteration 0（0 % 250 == 0）
├── model_4.pt                                     # 5 轮训练结束时的最终模型
└── 2026-12-28_22-13-44_velocity.onnx              # 每次 save 自动导出的 ONNX
```

各部分由谁生成：

| 文件/内容 | 生成位置 | 说明 |
|---|---|---|
| `params/env.yaml`、`params/agent.yaml` | `mjlab/scripts/train.py:159-163`（runner 创建前） | 是启动时快照；不是训练中实时值 |
| `events.out.tfevents.*` | `rsl_rl.utils.logger.Logger.init_logging_writer()`（`SummaryWriter(log_dir=...)`） | TensorBoard 曲线；文本日志中内容即控制台输出 |
| `git/<repo>.diff` | `Logger._store_code_state()`（`logger.py:276-308`） | 记录 commit hash、git status、git diff；`train.py:168` 把 `train.py` 路径加入 Git 仓库跟踪 |
| `model_N.pt` | `OnPolicyRunner.learn()` 调 `runner.save()`（`on_policy_runner.py:127-133`）；`WonderduckOnPolicyRunner.save` 加 joint_contract 后调用 `MjlabOnPolicyRunner.save` 做 `torch.save` | 每 `save_interval=250` 轮一次，训练结束再保存最终模型 |
| `<run_dir>.onnx` | `WonderduckOnPolicyRunner.save()` 自动调用 `export_policy_to_onnx()` | 同时附加 `collision_profile`、标定、关节契约元数据（第 4 章） |

**主要 TensorBoard 标签/控制台块**（来自 `logger.py:157-256` 与短跑日志）：

- `Loss/value`、`Loss/surrogate`、`Loss/entropy`、`Loss/symmetry`（若启用）、`Loss/learning_rate`：PPO 损失与学习率；
- `Policy/mean_std`：动作标准差均值；
- `Perf/total_fps`、`Perf/collection_time`、`Perf/learning_time`：性能；
- `Train/mean_reward`、`Train/mean_episode_length`：最近 100 个完成回合的平均总奖励/长度；
- `Episode_Reward/<term>`：每项奖励的回合指标（`RewardManager` 写入 `extras["log"]`）；
- `Episode_Termination/<term>`：终止项统计；
- `Curriculum/<term_name>`：课程实时值；
- `Metrics/<name>`：奖励函数/环境写入的调试指标（如 `Metrics/refinement_fraction`、`Metrics/head_roll_instant_abs_error_deg` 等）。

**为什么短跑 5 轮里 `Mean reward` 是负的**：初始策略近似随机，摔倒很快（平均回合 21–33 控制步），惩罚项在短回合里占主导；`Mean reward` 是已完成回合的总奖励（含 dt 缩放），不代表“算法坏了”。短跑只验证链路与数值稳定性的四个判据；学习效果需要正式训练和评估。`[本机实测 + 推断]`

## 5.8 为什么这样设计

| 设计选择 | 本项目做法 | 理由/取舍 |
|---|---|---|
| 配置集中式工厂 | `make_velocity_config` 从基础配方深拷贝再覆盖；所有配置进入 `env_cfg/agent_cfg` 对象 | 复用、可比对差异、便于注册多个任务；代价是配置层次多，需知道看哪一层（见 5.5.2） |
| 奖励函数与配置分离 | 函数实现分散在 `tracking/clearance/common/mdp.py`；权重、参数、课程在 cfg 中 | 函数可复用/可测试；改 reward 通常是改 cfg 的 `RewardTermCfg` 或 `terms.py`，而非重写物理代码；代价是参数多、需要查表 |
| `scale_rewards_by_dt=true` | 单步奖励乘 `dt=0.02`，项级指标再除 `max_episode_length_s=20` | 使不同控制频率/回合长度的奖励更像“速率”；也让权重与日志数值相差 50 倍，初学者容易误判，因此本章专门拆开解释 |
| 19 项密集奖励 + 课程 | 速度/姿态/步态/安全/平滑多目标；权重分阶段；`feet_heading`/`straight_yaw_bias` 很晚才开 | 稀疏奖励难学；分阶段避免早期惩罚税压死探索；代价是奖励工程复杂、容易被策略钻空子（第 8 章重点） |
| 头姿：瞬时 Gaussian + DC bias 分开 | `head_pose_tracking` 管瞬时误差；`head_pose_bias` 对 1s EMA 的 L1 计费，600 轮后才开 | 避免“必须晃动的大头”让瞬时严格跟踪变成不可逃脱惩罚（源码注释记录了策略停走的历史）；只对可消除的 DC 偏差收费 |
| 课程用累计环境步而非批次/轮数 | 所有 stage 以 `common_step_counter` 为时钟；checkpoint 保存/恢复；warm start 可重置 | 与并行环境数无关地衡量“经验量”；resume 继承进度；跨任务 warm start 时需重置（Patch 5） |
| 课程修改 live manager cfg | `reward_weight`、`standing_envs_curriculum`、`pose_command_range_curriculum`、`com_range_curriculum` 均操作 `env.*_manager` 的 term cfg | 因为 manager 在初始化时深拷贝了 cfg；修改 `env.cfg` 副本是 no-op。这是本项目源码注释专门记录的真实踩坑 |
| PPO 选择 | on-policy、clip=0.2、5 epochs×4 minibatches、GAE γ0.99/λ0.95、自适应 KL 学习率、梯度裁剪 1.0 | 适合大规模并行仿真的稳定默认配方；代价是 on-policy 不能重用旧数据，需要 4096 环境并行来降低挂钟时间 |
| 对称镜像损失 | `use_mirror_loss=True`，系数 0.5；不启用数据增强 | 利用双足左右对称性平滑步态学习，不改变经验分布；代价是仅在左右对称任务适用（非对称动作/任务要关闭） |
| 样本学习优先级 | 5000–15000 轮对停止/慢侧移 advantage 加权，不改观测/动作/奖励 | 针对稀有但部署重要指令的采样偏差做补偿，而不是重定义任务；代价是额外训练期逻辑，效果需实验验证 |
| 保存同时自动导出 ONNX | 每 250 轮 `.pt` + `.onnx`，ONNX 附带关节契约/碰撞档/标定元数据 | 让每个 checkpoint 都可直接用于仿真/真机回放，避免手转 ONNX 漏归一化（第 2、4 章）；代价是磁盘增长快（每次保存约 5 MB `.pt` + 0.8 MB `.onnx`） |
| NaN 防护与安全终止 | Patch 1-2 `nan_to_num`；`nan_state` termination；`fell_over` 70° | 防止一次物理数值爆炸毁掉整次训练；代价是 NaN 可能被掩盖为 0（补丁 1 注释说明会记录 `nan_state`，不要忽略该指标） |

## 5.9 常见错误与排查方法

| 症状/错误做法 | 根因 | 诊断方法 | 正确处理 |
|---|---|---|---|
| 直接修改 `logs/.../params/env.yaml` 或 `agent.yaml` 希望改变训练 | 这两个文件是训练启动前的输出快照，不是输入配置 | 查看 `train.py:159-163`；训练读取的是 `env_cfg/agent_cfg` 对象 | 改源码工厂/配置或使用 CLI 参数；YAML 只用于查看/复现 |
| 修改 `env.cfg.rewards[...]` 或 `env.cfg.events[...]` 后训练没变化 | Manager 初始化时 `deepcopy(cfg)`，运行时改原始 cfg 无效 | 看 `reward_weight`/`com_range_curriculum` 的注释与实现：它们操作 `env.reward_manager.get_term_cfg`/`env.event_manager.get_term_cfg` | 修改或新增课程函数时操作 live manager term cfg；直接改配置请在构造 env_cfg 时改 |
| 看到 `env.yaml` 里 `head_pose_bias`/`feet_heading`/`straight_yaw_bias` 是 0，以为没启用 | YAML 是初始快照；这三个由课程在后期打开 | 查日志 `Curriculum/head_pose_bias_weight` 等；查源码 `terms.py` 与课程阶段 | 用实时 `Curriculum/*` 指标判断当前权重；不要只看 env.yaml |
| 用 `Episode_Reward/track_linear_velocity` 的数值直接除以权重判断好坏 | 项级指标已含 weight×dt，且除以最大回合长度 20s；短回合数值被稀释 | 看 `reward_manager.py:100-131` 与 `logger.py:157-179`；对照 `Episode_Reward` 和 `Mean reward` 定义 | 比较同一指标随训练趋势或用原始项值/`Metrics`；不要拿短回合的 0.009 与权重 2.0 直接比 |
| 改权重时忽略 `dt` 缩放 | `scale_rewards_by_dt=true`：每步奖励 = raw × weight × 0.02 | 查 `env.yaml:2664` 和 `RewardManager.compute` | 调权重时记住 50 倍系数；用对照实验验证实际影响 |
| 把负权重都当成“惩罚”，忽略 `head_pose_bias` | `head_pose_bias_penalty` 返回负数，权重是正的 0→3；其他 cost 多返回非负 + 负权重 | 打开函数源码看 `return`（`tasks/mdp.py:5700`） | 约定：看函数返回值 + 权重组合的符号；新增奖励项后检查 `Episode_Reward/<name>` 是否 ≤0（惩罚）或 ≥0（奖励） |
| 看到 5 轮 `Mean reward` 为负，就把 smoke test 判失败 | 初始随机策略很快摔倒，负惩罚主导；smoke test 只验证链路 | 看官方四判据（环境数 256、动作 14、观测 61、5 轮无 NaN）；看 `Mean episode length` 是否很短 | 不以 5 轮的 Mean reward 判断学习效果；正式评估见第 6/7 章 |
| 把 `Total steps: 6144` 当作迭代次数或单机器人步数 | `Total steps` 是并行环境累计的控制步；短跑每轮增加 `256×24=6144` | 用 5.6.5 算术核对；看 `logger.py:152-155` | 迭代看 `Learning iteration k/5`；transition 总数看 `Total steps` 增量 |
| 认为 `time_out` 和 `fell_over` 的终止处理一样 | 两者 `TerminationTermCfg.time_out` 不同：time_out/out_of_terrain_bounds 为 `true`（bootstrap），fell_over/nan_state 为 `false` | 查 `env.yaml:2282-2301` 与 `ppo.py:174-179` | 理解 timeout bootstrap；不要把 `fell_over` 当普通超时，也不要忽略 `nan_state` |
| 在平地速度任务里看到 `out_of_terrain_bounds: 0.0000` 以为终止代码坏了 | `out_of_terrain_bounds` 对非 generator 的平面地形直接返回全 False | 看 `terminations.py:32-42` | 平地任务该值为 0 是预期；rough 地形才生效 |
| 修改 PPO 参数时改了 `env.yaml` 或错误图层 | PPO 配置来自 `agent_cfg`（`agent.yaml`），不是 `env.yaml`；来源是 `MicroduckRlCfg` + `make_velocity_config` + CLI | 对照 `agent.yaml` 与 `microduck_velocity_env_cfg.py:912-949` | 改 PPO 超参：改源码/配置，或用 `--agent.<field>` CLI（需属于 TrainConfig 的 agent 参数） |
| 修改 reward weight 后仍看到 `Curriculum/...` 覆盖回旧值 | 同名课程项在训练中会按 stage 重写权重 | 查 `CurriculumManager` 与 `terms.py` 的 `weight_stages` | 若要改权重，检查对应课程项是否启用了该 reward；同时改课程阶段或禁用课程 |
| 期望每次迭代都保存模型 | `save_interval=250`；短跑 5 轮只有 `model_0.pt`（0%250==0）和最终 `model_4.pt` | 看 `on_policy_runner.py:127-134`；查 run 目录 | 需要更频繁保存可调 `--agent.save-interval`（需知显存/磁盘成本）或短跑接受仅首末保存 |

## 5.10 动手练习

### 练习 5.1（模仿）：查配置并回答“改哪里”

**任务**：不修改任何文件，使用本机短跑的 `params/agent.yaml` 与 `params/env.yaml`，回答下列修改需求应落在哪个文件/函数（写出路径与函数名，不必实际修改）：

1. 把 `track_linear_velocity` 的权重从 2.0 改成 1.5；
2. 新增一个奖励项 `my_new_reward`；
3. 把 PPO `clip_param` 从 0.2 改成 0.15；
4. 让训练默认只跑 100 轮；
5. 把足底摩擦随机化范围改成 (0.5, 1.4)；
6. 把 `head_pose_bias_weight` 的开启时间从 600 轮改到 1000 轮。

**提示/参考答案**：
1、2：修改 `wonderduck/tasks/velocity/terms.py`（`configure_rewards`）或在 env cfg 里改 `RewardTermCfg`；改权重也可在命令行 `--env.rewards...`（需确认对应字段存在）。  
3：修改 `microduck_velocity_env_cfg.py:912-949` 的 `MicroduckRlCfg.algorithm.clip_param` 或 `make_velocity_config` 覆盖逻辑，或用 CLI `--agent.algorithm.clip-param 0.15`（tyro 参数名按配置字段转换）；不要改 `params/agent.yaml`。  
4：改 `MicroduckRlCfg.max_iterations` 或 `make_velocity_config` 中 agent 设置，或 CLI `--agent.max-iterations 100`。  
5：`microduck_velocity_env_cfg.py` 的 `cfg.events["foot_friction"].params["ranges"]` 或 `wonderduck_velocity_env_cfg.py:40` 的覆盖值。  
6：`microduck_velocity_env_cfg.py:896-907` 的 `cfg.curriculum["head_pose_bias_weight"]` 阶段数组（注意 step = iteration × 24）。

### 练习 5.2（拆解）：奖励符号、缩放与指标

**任务**：从短跑 `env.yaml` 的奖励表中选 5 项（至少包含 `head_pose_bias`、一个 cost 型负权重项、一个正权重项、一个 weight 0 项），完成：

1. 写出它们的函数名和返回值符号（正/负/非负）；
2. 假设某步 `raw` 值分别为 0.5，按 `scale_rewards_by_dt=true`（dt=0.02）手算 `weight × raw × dt` 的贡献（选两个项即可）；
3. 解释为什么 `Episode_Reward/head_pose_tracking` 和 `Mean reward` 不是一回事。

**提示**：`head_pose_bias_penalty` 返回负值；cost 型如 `foot_clearance` 返回非负；`body_pose_tracking` 权重 0；`track_linear_velocity` 正权重。

### 练习 5.3（独立）：顺着课程时钟读日志

**任务**：用 5.6.5 的公式和短跑日志回答：

1. 第 0 轮时 `action_rate_weight`、`standing_envs` 的 live 值分别是多少？在日志中怎么验证？
2. 训练到第 1000 轮时，`head_pose_bias_weight`、`head_pose_range`、`com_range` 各处于哪个阶段？
3. 训练到第 6000 轮时，哪些新课程开始？`feet_heading_weight` 和 `straight_yaw_bias_weight` 的初始阶段值是多少？
4. `foot_clearance` 的 refinement 项（`refinement_fraction`）在多少轮后开始从 0 增长？与 `terms.py` 的 `default_start_iteration=6000, duration_iterations=6000` 如何对应？

**参考答案方向**：第 0 轮 `Curriculum/action_rate_weight` 日志为 -0.1000、`standing_envs` 阶段 0.02、`head_pose_bias_weight` 0.0、`com_range` 0.003；第 1000 轮（24000 步）`head_pose_bias_weight=2.0`、`head_pose_range` 到达第三阶段范围、`com_range=0.01`；第 6000 轮（144000 步）开始 `feet_heading_weight`/`straight_yaw_bias_weight`（初始 -0.025/-0.125）以及 refinement 起步（144000 步），到 12000 轮（288000 步）达到阶段末。

## 5.11 自测题

1. **写出本项目训练循环中“任务注册→配置→采样→更新→保存”的关键文件和函数（每环节至少一个）。**
2. **`params/env.yaml` 和训练时的实时配置是什么关系？为什么课程必须修改 manager 的 live term cfg？**
3. **`scale_rewards_by_dt=true` 时，某步 `raw=1.0`、`weight=-2.0`、`dt=0.02`，该步奖励是多少？权重和日志里 `Episode_Reward` 为什么不能直接比较？**
4. **列出 4 个终止条件；`time_out` 与 `fell_over` 在 PPO 中有什么不同处理？`out_of_terrain_bounds` 在平地速度任务中会触发吗？**
5. **说出 19 个奖励中的至少 4 个正权重项、4 个负权重项，以及 4 个初始权重为 0 的项；哪一项返回负值却使用正权重？**
6. **9 个课程项分别是什么？`common_step_counter` 和迭代轮次如何换算？**
7. **PPO 一轮迭代中 `num_learning_epochs`、`num_mini_batches`、`num_steps_per_env`、`num_envs` 如何共同决定一次 rollout 的数据量和更新次数？**
8. **写出 GAE 的递推式和 PPO 的裁剪 surrogate 目标；`clip_param`、`gamma`、`lam`、`desired_kl` 在本项目分别是多少？**
9. **`BalancedLearningPriority` 在哪些迭代区间起作用？它修改了什么、没有修改什么？**
10. **短跑日志中 `Mean reward` 为负、`Episode_Reward/track_linear_velocity` 只有 0.0092 时，你会如何向别人解释这两个数，而不是把它们误判为训练失败？**

### 参考答案（要点版）

1. 注册：`wonderduck/tasks/__init__.py::register_mjlab_task`；配置：`wonderduck_velocity_env_cfg.py::make_velocity_config`、`microduck_velocity_env_cfg.py::make_microduck_velocity_env_cfg`、`MicroduckRlCfg`；采样/更新：`rsl_rl/runners/on_policy_runner.py::OnPolicyRunner.learn`、`rsl_rl/algorithms/ppo.py::PPO.act/process_env_step/compute_returns/update`；保存：`WonderduckOnPolicyRunner.save`、`MjlabOnPolicyRunner.save`、`export_policy_to_onnx`（加 `train.py` 的 `dump_yaml`、`launch_training`）。
2. `env.yaml` 是 `train.py` 在 runner 创建前 dump 的启动快照；Manager 初始化时深拷贝 cfg，并在运行时读取 manager 内部 term cfg；课程若改 `env.cfg` 副本是 no-op，所以 `reward_weight`、`standing_envs_curriculum`、`pose_command_range_curriculum`、`com_range_curriculum` 都通过 `env.*_manager.get_term_cfg()` 修改 live cfg，同时日志 `Curriculum/*` 记录实时值。
3. 该步奖励 = `1.0 × (-2.0) × 0.02 = -0.04`。`Episode_Reward` 累加的是 `raw×weight×dt` 再除以 `max_episode_length_s=20 s`，短回合还会被 20 s 稀释；权重只是一个乘数，不能和该指标直接比较。
4. `time_out`（20s/1000 步）、`fell_over`（倾角 > 约 70°）、`out_of_terrain_bounds`（generator 地形越界）、`nan_state`（非有限物理状态）。`time_out` 标志为 true 的项进入 `extras["time_outs"]` 并在 PPO `process_env_step` 中加 `gamma×V` bootstrap；`fell_over`/`nan_state` 不 bootstrap。平地速度任务中 `out_of_terrain_bounds` 直接返回全 False，不触发。
5. 正权重：`track_linear_velocity`、`track_angular_velocity`、`upright`、`pose`、`air_time`、`head_pose_tracking`、`speed_progress`；负权重：`body_ang_vel`、`angular_momentum`、`dof_pos_limits`、`action_rate_l2`、`foot_clearance`、`foot_swing_height`、`foot_slip`、`self_collisions`；初始权重 0：`body_pose_tracking`、`head_pose_bias`、`feet_heading`、`straight_yaw_bias`。返回负值却使用正权重的是 `head_pose_bias`（`head_pose_bias_penalty` 返回 `-mean(|EMA(err)|)`，课程权重 0→1→2→3）。
6. `action_rate_weight`、`standing_envs`、`head_pose_range`、`body_pose_range`、`com_range`、`head_com_range`、`head_pose_bias_weight`、`straight_yaw_bias_weight`、`feet_heading_weight`。`common_step_counter ≈ iteration × num_steps_per_env = iteration × 24`（课程 stage 以累计 env 步计）。
7. 每轮 rollout 数据量 = `num_envs × num_steps_per_env`（短跑 256×24=6144；默认 4096×24=98304）；一轮更新次数 = `num_learning_epochs × num_mini_batches` = `5×4=20`；每个 mini-batch 含 rollout 数据的 `1/num_mini_batches`（短跑 1536 条、4096 环境时 24576 条）。
8. GAE：`δ_t = r_t + γ(1−done_t)V_{t+1} − V_t`；`A_t = δ_t + γλ(1−done_t)A_{t+1}`；`R_t=A_t+V_t`。裁剪 surrogate：`ratio=exp(new_logp−old_logp)`，`surrogate=max(−A·ratio, −A·clip(ratio,1−ε,1+ε))`（代码用 `torch.max` 实现最小化等价形式）。本项目 `clip_param=0.2`、`gamma=0.99`、`lam=0.95`、`desired_kl=0.01`。
9. 区间：`begin_iteration=5000` 到 `end_iteration=15000`（按 `CONTRACT`），窗口 1.2 s；它只改变 PPO 更新时对停止/慢侧移样本的 advantage 权重（归一化后注入 `batch.advantages`），不改变观测、动作、奖励、网络结构或环境动力学；结束后恢复原 `alg.act/update`。
10. `Mean reward` 是最近 100 个完成回合的总奖励（含 dt 缩放），初始随机策略很快摔倒、负惩罚主导，所以为负是正常的 smoke 现象；`Episode_Reward/track_linear_velocity` 是项级回合指标，除以最大回合长度 20s 且短回合被稀释，0.0092 不能直接和权重 2.0 比较；短跑 5 轮只验证环境/动作/观测/无 NaN 四判据，学习效果要看正式训练与评估。

## 5.12 阶段总结

### 已掌握（通过本章应能做到）

- 画出并口头讲解完整训练闭环：配置工厂 → 管理器 → 24 步 rollout → GAE → PPO 20 次 mini-batch 更新 → 日志 → 保存 `.pt` + 自动 `.onnx`。
- 指出现有任务的每一个改动入口：注册（`tasks/__init__.py`）、环境配方（`microduck_velocity_env_cfg.py` + `wonderduck_velocity_env_cfg.py`）、奖励（`terms.py`/`tracking.py`/`clearance.py`/`common.py`/`tasks/mdp.py`）、命令（`velocity/commands.py`）、PPO（`MicroduckRlCfg`/`symmetry.py`/`rsl_rl/algorithms/ppo.py`）、样本优先级（`velocity_runner.py`/`priority.py`）、保存/日志（`runner.py`/`logger.py`）。
- 理解 19 个奖励项的名称、权重、符号、主要公式/逻辑和课程关系；能解释 `scale_rewards_by_dt`、`Episode_Reward`、`Mean reward` 的区别。
- 理解 4 个终止条件、timeout bootstrap、NaN 防护补丁、`common_step_counter` 与 checkpoint/warm start 的关系。
- 理解 PPO 更新细节（GAE、优势归一化、裁剪 surrogate、裁剪 value loss、熵、对称镜像损失、自适应 KL、梯度裁剪）及样本优先级包装的作用边界。
- 能读懂 TensorBoard/控制台日志块，定位 `params`、`git diff`、`model_*.pt`、`.onnx` 等产物，并能按已有短跑数据做算术核对。

### 仍不确定 / 待验证

- `[VERIFY]` 各奖励函数在长训练中的实际数值量级、优势及相互挤压关系：本章只静态核对公式/参数和 5 轮短跑日志，尚未做正式训练或消融实验（留到第 6、8 章）。
- `[VERIFY]` `BalancedLearningPriority` 是否显著改善停止/慢侧移表现、以及不同 `low_factor`/区间选择的影响：需对照实验验证，不能仅凭代码推断。
- `[VERIFY]` `reward_weight` 的判断条件使用 `env.common_step_counter > stage["step"]`（严格大于），而 `pose_command_range_curriculum` 使用 `>=`；阶段边界相差 1 个控制步对长训练影响可忽略，但写精确测试时需注意这一差异。
- `[VERIFY]` `body_pose_tracking` 在速度任务中权重为 0，虽然保留 6D 观测槽，但该槽对策略的影响（是否完全被忽略）需训练后的权重/消融分析确认。
- `[VERIFY]` 日志中 `Episode_Termination/*` 的精确统计口径（按 reset 时的计数平均）与 TensorBoard 的汇总方式需结合具体版本核对；本章只按源码位置说明了数据来源。
- `[VERIFY]` 正式 4096 环境 / 10000+ 轮训练的显存、时间、课程实际推进与收敛行为尚未在本机执行（第 6 章再决定是否长训）。
- `[VERIFY]` `scripts/export.py`/`publish` 之外，推理回放时部分奖励/课程函数（如 `play=True` 路径）与训练路径的差异（`play=True` 会跳过部分课程/阶段）需第 7 章核对。

### 下一章依赖什么

第 6 章「复现官方训练、监控与 ONNX 导出」将以本章为基础：
- 复用本章的 `num_envs × num_steps_per_env`、`save_interval`、`agent.yaml`/`env.yaml` 快照与日志结构，跑/监控正式训练并决定是否继续；
- 理解 `MicroduckRlCfg` 与 `make_velocity_config` 的覆盖关系，解释命令行为什么能覆盖 `max_iterations`、`num_envs`、`run_name` 等；
- 用本章的保存链路解释 checkpoint、自动导出 ONNX、`Export`/`play` 依赖的元数据。

请先完成 5.10 的三个只读练习，并回答 5.11 的 10 道自测题（尤其第 2、3、4、6、8、9 题）。如能不看资料复述“`params/env.yaml` 是快照、课程改 live cfg、奖励乘 dt、timeout bootstrap、PPO 20 次更新、BalancedLearningPriority 改 advantage”的完整逻辑，就可以继续第 6 章。
