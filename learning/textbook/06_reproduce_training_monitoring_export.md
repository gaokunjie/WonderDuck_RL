# 第 6 章：复现官方训练、监控与 ONNX 导出

> 本章对应工程阶段 2 的收尾：把官方 Ubuntu 教程 4.2.3 的「短跑试跑 → 正式训练 → 监控/续训 → ONNX 导出」流程完整走通，并留下可复现、可校验的基线。  
> 证据来源：`[官方文档：4.3 WonderDuck 训练与仿真推理(Ubuntu版本).pdf 4.2.3]`、本机训练工程包源码、2026-12-28 短跑运行目录、本机对已有 checkpoint 的一次 ONNX 导出验证。  
> 本轮没有启动 4096 环境正式长训，没有修改训练工程包原文件，也没有进行任何真机操作。

## 6.1 本章学习目标

读完本章，你应该能够：

1. 按官方教程 4.2.3 的顺序，说清并执行「环境检查 → 短跑试跑 → 正式训练 → 监控 → 中断续训 → ONNX 导出」每一步的目的、命令、预期结果和常见失败原因。
2. 解释一次训练运行（run）要留下哪些产物才算“可复现”：命令、`params/env.yaml`、`params/agent.yaml`、`git/*.diff`、`events.out.tfevents.*`、`model_*.pt`、`.onnx`，以及为什么 SHA-256 校验很重要。
3. 读懂 `train`、`play`、`scripts/export.py` 三个入口分别读写什么，以及为什么正式训练不能省略 `--env.scene.num-envs`、续训不能只写 `--agent.resume`。
4. 准确理解 checkpoint 命名与 `--agent.max-iterations` 的语义：`model_N.pt` 是 0 基轮次索引、`common_step_counter` 怎么算、续训时 `max_iterations` 是“再跑多少轮”而不是“跑到第几轮”，以及 `MICRODUCK_WARM_START=1` 热启动和普通续训的区别。
5. 启动 TensorBoard 监控训练，按前缀读懂 `Train/`、`Episode_Reward/`、`Episode_Termination/`、`Curriculum/`、`Loss/`、`Perf/`、`Policy/`、`Metrics/` 主要指标，并能分辨正常短跑现象与真正异常。
6. 用 `play --viewer viser` 加载 checkpoint 做浏览器回放（只作为训练监控/检查，不涉及真机），知道它与 TensorBoard 的分工和显存/端口注意事项。
7. 用 `scripts/export.py` 从 checkpoint 导出规范的 ONNX，检查输入 `[1,61]`、输出 `[1,14]`、opset、动作缩放、关节顺序、标定元数据、碰撞配置和来源信息，并解释为什么必须走 runner 导出而不能手工转换。
8. 区分训练自动导出的 ONNX 与 `scripts/export.py` 手工导出的 ONNX 在命名、覆盖行为和元数据上的实际差异，知道导出后要核对什么。

## 6.2 问题背景：为什么“能跑”不等于“可复现”

第 5 章解释了训练内部如何工作；阶段 2 也已经跑通了 5 轮短跑。但要把一次训练真正复现出来、并在以后对照实验时能说清“哪次实验说了什么”，还差三件事：

- **过程可复现**：同一条命令、同一组配置快照、同一份代码状态，产生可追溯的目录、日志和校验和；而不是“我上次好像这样跑的”。
- **过程可观察**：训练 10–12 小时不可能一直盯着终端；需要 TensorBoard 看趋势，需要 viser 看动作，需要知道哪些异常在早期就能发现。
- **产物可使用**：`.pt` 可以续训和导出，`.onnx` 才能给推理/部署；导出时必须把训练时的观测归一化器、动作缩放、HOME 姿态、关节顺序、执行器标定和碰撞配置一起固化，否则会出现“仿真里正常、导出后完全不对”的问题。

本项目的官方流程和几个容易踩的细节正好都在这里：

- 本机 `.venv/bin/train` 来自 `mjlab` 官方包，`train_cli.py` 的显存自适应不会生效；省略 `--env.scene.num-envs` 会使用任务默认 `4096`，不会自动按显存选。`[本机实测 + 源码：第 2、5 章]`
- 任务代码默认 `max_iterations=50000`，官方教程用命令行显式覆盖为 `10000`。`[源码：microduck_velocity_env_cfg.py:948]` `[官方文档：4.2.3.6]`
- 本任务的 `agent.logger` 在配置里固定为 `tensorboard`，不使用 W&B；官方教程中“默认上传 wandb”的提示更接近通用 mjlab 行为，与本任务当前配置不一致。`[源码：wonderduck_velocity_env_cfg.py:62]` `[本机实测：agent.yaml logger: tensorboard]`
- `.pt` 里的轮次索引从 0 开始，而 `--agent.max-iterations` 在续训时表示从当前起始轮次再跑多少轮。如果不注意，续训的终点会和预期差几百到几千轮。`[源码：rsl_rl/runners/on_policy_runner.py:77-78,128-133；wonderduck/runner.py:75-90]`
- 训练保存时会自动导出同名 `.onnx`，但官方教程又要求用 `scripts/export.py` 导出指定 checkpoint。两条路径都烘焙归一化器，但命名、覆盖行为、来源元数据并不完全相同。`[源码 + 本机实测：见 6.6.7]`

所以本章不是重复“再跑一次”，而是把官方流程变成**有判据、有基线、有校验、可安全复现**的工程操作。

## 6.3 第一性原理：一次可复现训练由什么决定

### 6.3.1 一次训练 run 的最小可复现单元

把训练看成函数：`训练产物 = f(命令参数, 配置, 代码版本, 随机种子, 环境/依赖) -> (checkpoint, ONNX, 日志, 快照)`。要让结果可复现，至少要保留五类信息：`[推断：工程可复现性通用原则 + 本项目产物对应]`

| 信息 | 本项目在哪里留下 | 说明 |
|---|---|---|
| 启动命令与参数 | shell 历史、终端日志、`params/agent.yaml` 的部分字段、`git/*.diff` | 命令行覆盖（如 `max_iterations`、`num_envs`、`run_name`）会进入配置快照 |
| 配置快照 | `params/env.yaml`、`params/agent.yaml` | 在 runner 创建前 dump，是**启动时初始配置**，不是训练中课程变化后的实时值 |
| 代码版本/改动 | `git/*.diff`、ONNX `export_commit`/`export_dirty` | 由 logger 记录执行训练脚本所在仓库的 commit、status、diff |
| 随机性 | `seed: 42`（`env.yaml`/`agent.yaml`）、设备/库版本 | 相同 seed 在同一软件/硬件环境才更可能重复；跨 GPU/版本不保证逐位一致 |
| 训练产物 | `model_*.pt`、`<run_dir>.onnx`、`events.out.tfevents.*` | `.pt` 含训练完整状态；`.onnx` 是推理图；events 是 TensorBoard 曲线 |

**为什么 `params/*.yaml` 不能当输入？** `train.py:159-163` 是先构造 `env` 和 `runner` 之前把 `env_cfg`/`agent_cfg` 转成 dict 写盘的；下次训练不会读取这个 `params/` 目录，而是重新由任务工厂和 CLI 构造配置。它们的作用是“事后查这次到底用了什么”。想复现，就要按快照和命令重新构造，而不是改 YAML 期望生效。`[源码：mjlab/scripts/train.py:150-175]`

### 6.3.2 为什么所有命令都带 `uv run --no-sync`

本项目把依赖锁定在 `uv.lock` 和 `.venv` 中。官方便携说明要求第一次 `uv sync` 后，后续命令都加 `--no-sync`，原因有两个：`[官方文档：PORTABLE_README.md]` `[源码/本机实测：第 2 章]`

- 避免每次运行都做一次环境同步检查，减少启动时间和网络/锁文件校验噪声；
- 明确使用当前已经验证过的 `.venv`，而不是在执行瞬间重新解析依赖导致版本变化。

但前提是 `.venv` 已正确创建。跨机器复制工程时，`.venv` 不能复制，因为里面有本机绝对路径和平台相关二进制；必须在新机器上用 `UV_PYTHON_PREFERENCE=only-managed` + `UV_HTTP_TIMEOUT=600` + `uv sync --frozen` 重建。`[官方文档：PORTABLE_README.md]` `[本机实测：第 2 章]`

### 6.3.3 checkpoint（`.pt`）与 ONNX 的本质区别

| 维度 | `.pt` checkpoint | `.onnx` 策略文件 |
|---|---|---|
| 内容 | actor 策略网络、critic 价值网络、观测归一化器、优化器状态、迭代计数、环境步计数、关节契约等 | 只包含推理图：观测归一化器 + actor 网络，输入 `obs`、输出 `actions` |
| 能不能继续训练 | 能，`train` 的续训/热启动需要它 | 不能；没有 critic、优化器、训练状态和课程计数 |
| 能不能换任务热启动 | 能（`MICRODUCK_WARM_START=1` + resume） | 不能 |
| 能不能直接给机器人 | 不能；官方文档明确 `.pt` 不能直接给机器人用 | 可以作为部署候选，但需满足元数据/标定/契约校验；真机部署仍要遵循安全流程 |
| 谁生成 | `OnPolicyRunner.save` → `WonderduckOnPolicyRunner.save` | 每次 `.pt` 保存后自动导出，或 `scripts/export.py` 按指定 `.pt` 显式导出 |

> **安全警告：** 本章的 ONNX 导出、viser 回放都发生在仿真/本地环境。仿真正常、导出成功≠真机安全；任何真机加载策略都必须等到第 10–11 章的安全架构与分级验证，不能在学完本章后自行把文件放到机器人上测试。

### 6.3.4 观测归一化器为什么必须“烘焙”进 ONNX

训练配置中 actor 的 `obs_normalization: true`。这意味着 actor 的输入不是原始 61 维观测，而是经过 `EmpiricalNormalization` 处理后的观测；归一化器的均值/方差是训练中统计出来的网络子模块，不是固定常量。`[源码：agent.yaml actor.obs_normalization: true；mjlab/rl/runner.py；exporter_utils.py]`

如果导出时只导出 actor 的 MLP 权重、忘记归一化器，那么仿真 `play` 时因为框架内部会自动再套归一化，可能看起来“没问题”；但部署端拿到的 ONNX 输入是原始观测，输出就会完全偏移。本项目的设计是：`runner.export_policy_to_onnx` 直接导出 `actor(normalizer(obs))`，所以正常导出的 ONNX 已经包含归一化计算，不需要也不应该手工再拼。`[源码：mjlab_microduck/export.py:1-10,271-282；WonderduckOnPolicyRunner.export_policy_to_onnx]`

**结论：永远不要把 `.pt` 手工转成 ONNX，也不要用第三方脚本“省掉归一化器”。** 官方路径只有两条：训练保存时自动导出，或 `scripts/export.py`（以及复用它逻辑的 `publish`）。

### 6.3.5 监控：看什么、什么时候看、和训练状态的关系

训练日志有三个层次：`[源码：rsl_rl/utils/logger.py；mjlab/managers/*；本机 TensorBoard 事件文件]`

1. **每步/每轮的过程指标**：loss、学习率、策略标准差、性能、奖励分项、终止计数、课程实时值、调试指标。logger 每一轮（iteration）把 24 个 rollout 步的环境 extras 汇总后写入 TensorBoard，同时打印控制台。
2. **回合级结果指标**：`Train/mean_reward`、`Train/mean_episode_length` 来自最近 100 个已完成回合；短跑 5 轮时它们只反映初始随机策略的极短回合，不能拿来判断最终学习效果。`[源码：logger.py:97-130,201-205]`
3. **可视化检查**：TensorBoard 看曲线（只读 events 文件），viser 加载指定 `.pt` 看机器人动作（单环境回放，单独占用一份显存）。`[官方文档：4.2.3.7]`

**两个关键口径：**

- `Episode_Reward/<name>` 的数值是 `raw × weight × dt` 的回合累计再除以 `max_episode_length_s=20s`，不是“当前权重”。`[源码：reward_manager.py:100-131；第 5 章]`
- `Episode_Termination/<name>` 不是百分比。源码里 `TerminationManager.reset(env_ids)` 在每次有环境重置时返回：该 reset 批次中，这项终止条件为 True 的环境**个数**（`torch.count_nonzero(self._term_dones[key][env_ids])`）；logger 把这个数在 rollout 的 24 个控制步上取平均。因此它表示“平均每个控制步有多少个环境因该项触发重置”，在 4096 环境时可以大于 1，不能读成 0.042% 之类的比例。`[源码：mjlab/managers/termination_manager.py:90-97；rsl_rl/utils/logger.py:104-179]`（这也补充了第 5 章列为 `[VERIFY]` 的统计口径。）

### 6.3.6 续训与热启动：计数器语义是核心

一个 checkpoint 除了网络权重，还保存：`iter`（当前保存的轮次索引）、`infos.env_state.common_step_counter`（全局控制步计数，作为课程时钟；不乘并行环境数，短跑 256 环境跑完 5 轮时它为 120 = 5×24）、`infos.joint_contract`（14 个关节名和 HOME 姿态）、`action_limit_origin_step`、critic 权重、优化器状态等。`[源码：wonderduck/runner.py:42-53；mjlab/rl/runner.py:67-80；本机读取 model_4.pt 的 keys]`

`OnPolicyRunner.learn(num_learning_iterations)` 的实际循环是：`[源码：rsl_rl/runners/on_policy_runner.py:56-134]`

```text
start_it = self.current_learning_iteration
total_it = start_it + num_learning_iterations
for it in range(start_it, total_it):
    rollout 24 steps per env → GAE → PPO update
    log(it)
    if it % save_interval == 0:
        save(model_{it}.pt)
save(model_{current_learning_iteration}.pt)
```

由此得到三个容易混淆的结论：

1. **新训练（fresh）**：`current_learning_iteration = 0`；`--agent.max-iterations 10000` 会跑 `it = 0..9999`，控制台打印 `Learning iteration 0/10000` 到 `9999/10000`，最后保存 `model_9999.pt`；每 `save_interval=250` 还会保存 `model_0.pt`、`model_250.pt`……`model_9750.pt`。`model_0.pt` 是**第 0 轮更新之后**保存的，不是初始随机权重（short run 的 `model_0.pt` 里 `env_state.common_step_counter=24` 可以印证）。`[源码 + 本机实测]`
2. **普通续训（resume）**：`WonderduckOnPolicyRunner.load` 在非热启动时把 `current_learning_iteration` 设为 `saved["iter"] + 1`。因此从 `model_999.pt`（保存时 `iter=999`，已完成索引 0..999 共 1000 轮）续训，起始 `current_learning_iteration=1000`；此时 `--agent.max-iterations 10000` 会跑 `it=1000..10999`，最后保存 `model_10999.pt`，是**再跑 10000 轮**，不是只跑到第 10000 轮。`[源码：wonderduck/runner.py:87-90；on_policy_runner.py:77-78]`
3. **热启动（warm start）**：设置 `MICRODUCK_WARM_START=1` 时，Patch 5 在加载后把 `common_step_counter` 重置为 0、`current_learning_iteration` 重置为 0，但保留权重、归一化器和优化器。于是课程重新从第 0 步开始，`--agent.max-iterations` 又表示“从头再跑多少轮”。`[源码：tasks/mdp.py:116-146；runner.py:88-90]`

> **提示：** 官方便携 README 的续训示例写 `--agent.max-iterations 20000`，教程续训示例写 `--agent.max-iterations 10000`，它们都是传给 `learn()` 的“本次新增轮数”，不是绝对终点。要精确控制终点，请用下面的换算表。

| 目标 | 设置 |
|---|---|
| 新训练总迭代数 `N` | `--agent.max-iterations N`；最终 checkpoint 为 `model_{N-1}.pt` |
| 从 `model_k.pt` 续训，想总共跑到绝对索引 `T`（即最后一次循环 `it=T`） | 需要新增轮数 `K = T - (k + 1) + 1 = T - k`；例如从 `model_999.pt` 想到 `it=9999`，设 `K = 9999 - 999 = 9000`（起始 `1000`，共 9000 个新轮次），最终保存 `model_9999.pt` |
| 从 `model_k.pt` 续训，只想再跑 `K` 轮 | `--agent.max-iterations K`；最终 checkpoint 为 `model_{k + K}.pt` |
| 从其他任务热启动，从头跑 `K` 轮 | `MICRODUCK_WARM_START=1`，`--agent.max-iterations K`；起始 `0`，最终 `model_{K-1}.pt` |

**注意**：以上“最终保存”默认训练完整跑完；如果中途按 Ctrl+C 中断，只会留下最后一次满足 `it % save_interval == 0` 的周期存档（以及中断前如果刚好触发的保存），不会主动补存当前半轮。`[源码：on_policy_runner.py:128-133]`

## 6.4 核心概念与术语

以下术语在本章首次系统出现，已追加到 `learning/_harness/01_glossary.md`。前面已登记的 `轮次`、`run 目录`、`checkpoint`、`ONNX`、`归一化器`、`课程`、`TensorBoard` 相关概念不再重复定义。

| 术语 | 中文解释 | 在本项目中的位置/数值 |
|---|---|---|
| 短跑试跑（smoke test / short trial） | 用少量环境、少量轮次验证链路能否跑通，不用于判断学习效果 | `--env.scene.num-envs 256 --agent.max-iterations 5`；官方四判据见 6.6.2 |
| 正式训练（formal run） | 官方推荐的完整规模训练，用于得到可评估/可导出的策略 | 教程命令 `4096 环境 / 10000 轮`，`--agent.run-name` 显式命名；本机尚未执行 |
| `tee` | 把命令的标准输出同时写到终端和文件 | `... 2>&1 | tee train_walk_v1.log`；便于中断后回查 |
| TensorBoard | PyTorch/rsl_rl 写出的训练曲线可视化工具 | 版本 2.20.0；`uv run --no-sync tensorboard --logdir logs/rsl_rl`；默认 `http://localhost:6006/` |
| event 文件（`events.out.tfevents.*`） | TensorBoard 的二进制事件记录，包含 scalar tag 和 step | 每个 run 目录一个；短跑文件 31,038 字节，含 92 个 scalar tag（本机实测） |
| scalar tag | TensorBoard 中的一条曲线名，如 `Train/mean_reward` | 用前缀筛选：`Train/`、`Episode_Reward/`、`Episode_Termination/`、`Curriculum/`、`Loss/`、`Perf/`、`Policy/`、`Metrics/` |
| viser 播放器 | mjlab 的浏览器端仿真可视化器，`play --viewer viser` 启动 | 默认 `http://localhost:8080/`；单环境回放并占用独立显存 |
| 续训（resume） | 从已有 checkpoint 继续训练，保留迭代计数、`common_step_counter`、权重、critic、优化器和归一化器 | `--agent.load-run <目录名> --agent.load-checkpoint <文件名> --agent.resume True` |
| 热启动（warm start） | 加载权重/归一化器/优化器，但把迭代计数和课程时钟归零，用于换任务或重新走课程 | `MICRODUCK_WARM_START=1` + `--agent.resume True`；Patch 5 |
| 自动导出（auto export） | 每次 `save()` 后由 `WonderduckOnPolicyRunner.save` 导出的 `<run_dir>/<run_dir>.onnx` | 同名文件被后续保存覆盖；对应最后一次保存的 `.pt` |
| 显式导出（explicit export） | 用 `scripts/export.py` 从任意指定 `.pt` 导出到指定 `--onnx-file` | 官方教程 4.2.3.9 命令；追加 `task_id`/`checkpoint`/`checkpoint_sha256` 等来源信息 |
| 烘焙归一化器（baked normalizer） | 把观测归一化计算包含进 ONNX 计算图，而不是留给外部运行时 | 导出图为 `actor(normalizer(obs))`；`scripts/export.py` 自动完成 |
| ONNX opset | ONNX 算子集版本，影响导出图可被哪些运行时加载 | 本机导出 `opset_version=18`、IR version 8、producer `pytorch 2.9.1` |
| 固定输入/输出形状 | ONNX 图的静态张量维度；本项目没有动态 batch 轴 | 输入 `obs: [1, 61]`，输出 `actions: [1, 14]`；`dynamic_axes={}` |
| ONNX 元数据（metadata_props） | 附在 ONNX 模型上的键值对，供推理/部署端校验关节顺序、动作缩放、标定等 | `joint_names`、`command_names`、`observation_names`、`action_scale`、`collision_profile`、`actuator_calibration` 等 |
| `policy_joint_reference` | 策略训练时所围绕的关节参考姿态（HOME），动作和 relative 观测都相对它 | 自动导出与出厂 `model/*.onnx` 中有；本机 `scripts/export.py` 实测未写入该键（只写 `default_joint_pos`，见 6.6.7） |
| `run_path` | ONNX 元数据中记录导出/训练来源的字段 | 自动导出且 logger 为 tensorboard 时为 `local`；显式导出时为传入的 checkpoint 路径字符串 |
| `checkpoint_sha256` | 导出时写入 ONNX 元数据的 checkpoint 文件 SHA-256 | 本机显式导出 `model_1000.pt` 得到 `1e5d5050…`，与 MANIFEST 一致 |
| `export_commit` / `export_dirty` | 导出代码 checkout 的 git commit 简写与工作区是否有已跟踪改动 | 本机显式导出：`export_commit=e87f03056`，`export_dirty=false` |
| 基线清单（baseline manifest） | 记录资产路径、大小、SHA-256 和恢复方式的文件 | `learning/labs/stage2_baseline/MANIFEST.md`；后续训练需要新增 run 级清单 |

## 6.5 系统结构与数据流

### 6.5.1 训练、监控、续训、导出的全景

```mermaid
flowchart TD
  A["终端命令<br/>train Mjlab-Velocity-Flat-Wonderduck ...<br/>或 play / scripts/export.py"] --> B["train.py: launch_training<br/>新建 logs/rsl_rl/<experiment>/<时间戳>_<run_name>/"]
  B --> C["run_train: 构造 env + runner<br/>dump params/env.yaml + agent.yaml<br/>记录 git/*.diff"]
  C --> D{"是否续训?<br/>agent.resume=True"}
  D -->|否| E["current_learning_iteration=0<br/>common_step_counter 从头开始"]
  D -->|是| F["load-run/load-checkpoint<br/>加载 .pt"]
  F --> G{"MICRODUCK_WARM_START=1?"}
  G -->|是| H["Patch 5: 计数器归零<br/>保留权重/归一化器/优化器"]
  G -->|否| I["保留 iter+1 与 common_step_counter"]
  E --> J["learn() 循环<br/>rollout 24 步 → GAE → PPO 更新"]
  H --> J
  I --> J
  J --> K["Logger.log()<br/>控制台 + TensorBoard event 文件"]
  J --> L{"it % save_interval==0<br/>或训练结束?"}
  L -->|是| M["runner.save(model_it.pt)<br/>自动导出 <run_dir>.onnx"]
  L -->|否| J
  J --> N["TensorBoard 读取 events<br/>localhost:6006"]
  M --> O["scripts/export.py<br/>从指定 .pt 导出指定 .onnx"]
  M --> P["play --viewer viser<br/>单环境回放指定 .pt"]
  O --> Q["ONNX: obs[1,61] → actions[1,14]<br/>归一体化 + 标定 + 来源元数据"]
```

### 6.5.2 一次训练 run 的产物树

```text
wonderduck_rl/logs/rsl_rl/wonderduck_velocity/<YYYY-MM-DD_HH-MM-SS>_<run_name>/
├── params/
│   ├── env.yaml                         # 环境初始配置快照（启动前）
│   └── agent.yaml                       # PPO/agent 初始配置快照（启动前）
├── git/
│   └── WonderDuck_RL.diff               # 训练脚本所在仓库的 commit/status/diff
├── events.out.tfevents.<...>.<host>.<pid>.0  # TensorBoard 曲线
├── model_0.pt                           # 周期/最终存档（0 基索引）
├── model_250.pt / model_500.pt / ...    # 每 save_interval=250 轮
├── model_999.pt / model_4.pt ...        # 最后一次循环结束时的最终存档
└── <run_dir>.onnx                       # 自动导出，最后写入的同名推理图
```

注意：`model_*.pt` 和 `<run_dir>.onnx` 是**可执行产物**；`params/*.yaml`、`git/*.diff`、`events...` 是**复现/审计证据**。缺一不可：只有 `.pt` 无法解释当初的奖励/课程配置；只有 YAML 没有 checkpoint 无法回放；没有 event 文件无法回看训练是否发散。`[推断：工程审计需要；对应源码产物]`

### 6.5.3 五种入口的读写边界

| 入口 | 读取 | 写入/影响 | 是否适合本章做什么 |
|---|---|---|---|
| `uv run --no-sync train ...` | 任务工厂/配置、CLI 覆盖；续训时读旧 `.pt` | 新建时间戳 run 目录：params、git diff、events、`.pt`、自动 `.onnx` | 短跑试跑、正式训练、续训/热启动 |
| `uv run --no-sync tensorboard --logdir logs/rsl_rl` | 只读 `logs/rsl_rl` 下 events 文件 | 不写训练目录；启动本地网页服务 6006 | 监控曲线，训练中随时开关 |
| `uv run --no-sync play ... --viewer viser` | 指定 `.pt`、任务 `play_env_cfg` | 开单环境仿真；默认不写训练目录（除非 `--video`） | 回看策略动作（详细推理/评估见第 7 章） |
| `uv run --no-sync scripts/export.py ...` | 指定 `.pt`、任务 `play=True` 配置、标定 JSON | 写到 `--onnx-file` 指定路径（默认 `output.onnx`） | 把指定 checkpoint 导出成规范 ONNX |
| `uv run --no-sync scripts/infer_policy.py ...` | `.onnx` + CPU MuJoCo 场景 | 本地仿真交互 | 第 7 章展开；本章只说明它是 ONNX 下游消费者 |

**边界提醒：** `play` 和 `export.py` 都使用任务的 `play=True` 配置构造环境（`load_env_cfg(task_id, play=True)`），而训练使用 `play=False` 配置。第 5 章已记录两者在奖励/课程上可能有差异；对于导出，关键契约（61 维观测、14 维动作、HOME、`action_scale=1.0`）必须与训练一致，`scripts/export.py` 通过加载 runner 和写入元数据来固定这些契约。`[源码：export.py:90-97,260-289；play.py:60-63]` `[VERIFY: play=True 与 play=False 除奖励/课程外所有观测/动作细节是否完全一致，需在第 7 章进一步核对]`

## 6.6 本项目实操过程

以下命令都默认在工程目录执行：

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
```

### 6.6.1 前置检查（阶段 1 已完成，复习用）

**目的**：确认 GPU、CUDA 版 PyTorch、任务注册在可运行状态；避免训练跑了一半才发现环境问题。`[官方文档：4.2.3.4]`

**请你执行：**

```bash
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
uv run --no-sync list-envs | grep -E "Velocity-Flat"
```

**预期结果**（本机已实测，见第 2 章）：

- 输出类似 `2.9.1+cu128 True NVIDIA RTX A4000`；三项分别是版本带 `+cu128`、`True`、显卡型号；
- `list-envs` 输出中有 `Mjlab-Velocity-Flat-Wonderduck`（全部 52 个任务，WonderDuck 7 个）；
- 首次命令打印 `[mdp] Patches 1-2 active...`、`Patch 4 active...`、`Patch 5 active...` 属于正常提示。

**常见失败与处理**：

- `2.9.1+cpu False`：装成了 CPU 版 torch；不要手工 `uv pip install torch`（下次会被锁文件覆盖），删掉 `.venv` 后按第 2 章重新 `uv sync --frozen`；
- `No module named mjlab_microduck`：不在 `wonderduck_rl` 目录，先 `cd`；
- 任务名大小写错误：任务名区分大小写，必须完整写 `Mjlab-Velocity-Flat-Wonderduck`。

### 6.6.2 短跑试跑：已在阶段 2 完成并留档

**官方命令**（教程 4.2.3.5）：`[官方文档]`

```bash
uv run --no-sync train Mjlab-Velocity-Flat-Wonderduck \
  --env.scene.num-envs 256 \
  --agent.max-iterations 5
```

**本项目实际留档命令**（阶段 2 已执行）：`[本机实测：learning/labs/stage2_reproduction/RESULT.md]`

```bash
uv run --no-sync train Mjlab-Velocity-Flat-Wonderduck \
  --env.scene.num-envs 256 \
  --agent.max-iterations 5 2>&1 | tee ../learning/labs/stage2_reproduction/short_trial_stage2.log
```

**目的**：用 256 环境 × 5 轮验证环境、动作、观测、训练循环和保存链路，不把短跑当作学习效果评估。

**四个官方判据（必须全部通过）**：

| 判据 | 预期 | 阶段 2 实测（日志行号） |
|---|---|---|
| 环境数 | 256 | `Number of environments | 256`（L71） |
| 动作维度 | 14 | `Active Action Terms (shape: 14)`（L148） |
| 观测维度（actor） | 61 | `Active Observation Terms in Group: 'actor' (shape: (61,))`（L157）；critic 76 |
| 5 轮跑完且无 NaN | iterations 0/5–4/5；`nan_state: 0` | `Learning iteration 0/5`–`4/5`（L293/392/491/590/689）；`Episode_Termination/nan_state: 0.0000` 每轮出现；无 Traceback |

其他正常现象：输出 `Physics step-size 0.005`、`Environment step-size 0.02`、seed 42、device `cuda:0`；第一次迭代有 Warp 编译耗时，后续约 1.1 s/轮；终端末尾 `Time elapsed: 00:00:07`。`[本机实测]`

**常见失败原因**：不在 `wonderduck_rl` 目录导致找不到模块/日志目录；环境未按第 2 章同步导致 CUDA 不可用或版本不对；任务名拼写/大小写错误；把短跑 `Mean reward` 为负误判为失败（短跑只看四判据）；把 `nan_state` 非 0 或缺少 run 目录当成无关警告（必须停下排查）。详细排查见 6.9。

**产物与校验和**（新 run 目录 `logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/`）：

| 文件 | 大小（字节） | SHA-256 |
|---|---:|---|
| `model_0.pt` | 4,843,519 | `b1935fa7df484ab4b135dee77a9c0cdac971f62630995eb6a283303d118c6f20` |
| `model_4.pt` | 4,843,519 | `5899a05af41badd286490245bd67ee52c32b3b90d7ded60ee0001a062b7786b8` |
| `2026-12-28_22-13-44_velocity.onnx`（自动导出） | 795,218 | `a14c2007bc765716e8bc4298df9c0e8af38d901ed95be7da6ab92e7991f22156` |
| `params/agent.yaml` | 1,481 | `227d951cfd14e17b8e7cf759e266fabc93f0aee482a166eb979e5ee39b55ec3b` |
| `params/env.yaml` | 68,484 | `c1fb597f32aad1ab9f0e223011473491916e23c761c3fa009a83b85f55d3ff16` |
| `events.out.tfevents.1798467233.kelly.21401.0` | 31,038 | 见实际文件（事件文件不必作为二进制基线纳入 git） |
| `git/WonderDuck_RL.diff` | 368 | 记录 commit `e87f030…`、untracked 文件、空 diff |
| 终端日志 `learning/labs/stage2_reproduction/short_trial_stage2.log` | 40,064 | `2bfcab254ea00e1d04ab95fa043a4f43a2a0ac8c3a40defe9e7b5aa792639c06` |

为什么同时有 `model_0.pt` 和 `model_4.pt`：`save_interval=250`，在 `it=0` 时 `0 % 250 == 0` 触发保存；5 轮循环结束（`it=4`）再保存最终 `model_4.pt`。自动导出的同名 `.onnx` 在每次保存时被写入同一路径，所以最终对应最后一次保存的 `model_4.pt`。`[源码：on_policy_runner.py:128-133；wonderduck/runner.py:42-53]`

> **提示：** 官方教程说短跑目录可以删除；但阶段 2 已经把它作为**基线证据**保留。训练进行中不要删除；以后如果要清理，先确认不再需要复现记录。

### 6.6.3 正式训练：官方命令、预期与启动前确认

**官方正式训练命令**（教程 4.2.3.6）：`[官方文档]`

```bash
uv run --no-sync train Mjlab-Velocity-Flat-Wonderduck \
  --env.scene.num-envs 4096 \
  --agent.max-iterations 10000 \
  --agent.run-name walk_v1 2>&1 | tee train_walk_v1.log
```

**关键参数逐个解释**：

- `Mjlab-Velocity-Flat-Wonderduck`：任务 ID，决定平地速度跟踪任务、WonderDuck 机器人/标定/奖励/课程/PPO 配置，以及日志实验目录 `wonderduck_velocity`；
- `--env.scene.num-envs 4096`：并行环境数量。**必须显式写**，因为本机 `train` 是 mjlab 包入口，不会执行 `train_cli.py` 的显存自适应；省略时任务默认就是 4096，容易在不知情时占满显存。`[官方文档：4.2.3.6 Note 1]` `[源码/本机实测：第 2、5 章]`
- `--agent.max-iterations 10000`：覆盖任务默认的 `max_iterations=50000`，指定本次新训练循环 `0..9999` 共 10000 轮；`save_interval` 仍为 250，最终 checkpoint 为 `model_9999.pt`；
- `--agent.run-name walk_v1`：附加到时间戳目录名后，便于在 `logs/rsl_rl/wonderduck_velocity/` 下识别；教程使用 `walk_v1`，但工程包里已经存在一个官方 2026-11-25 的 `walk_v1` 目录，**建议实际复现时换一个不冲突的新名字**（例如 `walk_repro_20261228`），不要复用旧运行名，避免新旧日志混淆；
- `2>&1 | tee train_walk_v1.log`：把 stdout/stderr 同时保存；如果按本项目留档习惯，建议把 tee 目标放到 `../learning/labs/stage6_formal/` 并先 `mkdir -p`，避免把日志散在工程根目录。

**预期结果**：

- 新建目录 `logs/rsl_rl/wonderduck_velocity/<YYYY-MM-DD_HH-MM-SS>_<run_name>/`；
- 控制台第一轮出现 `Learning iteration 0/10000`，最后一轮 `9999/10000`；每轮 `Total steps` 增加 `4096 × 24 = 98304`，10000 轮累计 `983,040,000` 个控制步（transition）；
- 每 250 轮（`it=0,250,...,9750`）出现 `model_*.pt`，训练结束出现 `model_9999.pt`；每个 run 目录有同名自动 `.onnx`；
- 每轮输出 `Episode_Reward/*`、`Episode_Termination/*`、`Curriculum/*`、`Loss/*` 等指标，可交给 TensorBoard 观察。

**耗时与资源（官方教程数据，非本机实测）**：教程给出 4096 环境约 `3.6–4.2 秒/轮`、`Steps per second` 约 `2.7–2.8 万`，1000 轮约 1 小时、10000 轮约 **10–12 小时**；显存最低约 4–6 GiB、推荐 8–16 GiB，默认 4096 环境需要更高显存。`[官方文档：4.2.1.2, 4.2.3.6 Note 2]` 本机 RTX A4000 16 GiB 是否能稳定以 4096 环境运行、实际每轮耗时和显存峰值尚未测量：`[VERIFY: 本机 RTX A4000 16GB 上 4096 环境的实际显存占用与耗时；若 OOM，按教程建议显式降低 --env.scene.num-envs 并记录这一偏差]`

**常见失败原因**：显存不足（4096 环境 OOM，见 6.9 与上表）；省略 `--env.scene.num-envs` 误用默认值；沿用旧 `run-name` 导致难以区分新旧目录；把 `tee` 路径写成不存在的目录；误用 `model_10000.pt` 预期（fresh 10000 轮最终是 `model_9999.pt`）；训练过程中移动/删除 `logs/` 文件或关闭终端/休眠。

**本轮状态（诚实记录）**：正式训练**尚未启动**。阶段 2 只跑了 256 环境×5 轮短跑；本章只对已有 checkpoint 做了一次 ONNX 导出验证，不消耗 10–12 小时训练时间。若你决定启动正式训练，建议先确认下面清单：

| 启动前检查 | 要求 |
|---|---|
| 显存与时间 | `nvidia-smi` 确认空闲显存；预留 10–12 小时以上，期间不要关闭终端/休眠/挪动日志 |
| 日志命名 | 使用新的 `--agent.run-name`；如 `tee` 到学习目录，先创建 `learning/labs/stage6_formal/` |
| 是否要长训 | 这是长时 GPU 任务；如只是想验证流程，可先用 `--agent.max-iterations 50` 或 `250` 的小型短训（非官方正式规模）确认监控与保存；是否跑 10000 轮由学习者明确决定 |
| 磁盘 | 保留 `logs/` 与 `model_*.pt`；检查可用磁盘（当前约 1.6 TB 可用，远大于需求） |
| 真机边界 | 即使训练完成并导出 ONNX，也不在本章/未完成安全流程前部署真机 |

> **提示：** 如果只是为了验证监控、续训或导出链路，没有必要先跑 10–12 小时正式训练：可以直接使用已有官方 checkpoint `2026-11-25_18-12-48_walk_v1_resume_shot/model_1000.pt`（推荐初始基线）和阶段 2 短跑；正式长训留到明确决定后再做。`[官方文档：PORTABLE_README.md 第 5 节]`

### 6.6.4 中断、普通续训与热启动

#### 普通续训（同一任务、继续课程进度）

**官方教程命令形式**：`[官方文档：4.2.3.8]`

```bash
uv run --no-sync train Mjlab-Velocity-Flat-Wonderduck \
  --agent.run-name walk_v1_resume \
  --agent.load-run <旧运行目录名> \
  --agent.load-checkpoint model_<轮数>.pt \
  --agent.resume True \
  --agent.max-iterations <本次新增轮数>
```

**本项目便携 README 示例**：`[官方文档：PORTABLE_README.md 第 4 节]`

```bash
uv run --no-sync train Mjlab-Velocity-Flat-Wonderduck \
  --env.scene.num-envs 4096 \
  --agent.max-iterations 20000 \
  --agent.run-name walk_v1_resume \
  --agent.load-run 2026-11-25_18-12-48_walk_v1_resume_shot \
  --agent.load-checkpoint model_1000.pt \
  --agent.resume True
```

**参数规则与常见错误**：

- `--agent.load-run`：只填**目录名**（例如 `2026-11-25_18-12-48_walk_v1_resume_shot`），不要写 `logs/rsl_rl/...` 全路径，也不要只写轮数；源码 `get_checkpoint_path` 会在 `logs/rsl_rl/<experiment_name>/` 层级下按正则匹配目录并取匹配结果中按字母排序最后一个，写错或写太宽的匹配可能加载到错误 run。`[源码：mjlab/utils/os.py:23-60；train.py:112-138]`
- `--agent.load-checkpoint`：填完整文件名（如 `model_1000.pt`），不是只填 `1000`；`model_1000` 虽然可能被子串匹配，但不严谨。`[同上]`
- `--agent.resume True`：`resume` 是布尔字段，本命令行使用 `FlagConversionOff` 风格，**必须带值**；裸写 `--agent.resume` 会报 `Missing value for argument`。`[官方文档：PORTABLE_README.md 第 4 节]`
- `--agent.run-name`：新起一个名字，新的时间戳目录会保存本次续训的日志/存档；旧目录不会被改写（数据保留）。不要复用旧 run 名。
- `--agent.max-iterations`：**本次再跑多少轮**，不是绝对终点；见 6.3.6 的换算。比如从 `model_999.pt` 续训，若希望总共到 `it=9999` 结束，设 `9000`；若照教程写 `10000`，会跑到 `it=10999` 才结束。

**本机已有官方续训记录（证据）**：`logs/rsl_rl/wonderduck_velocity/2026-11-25_18-12-48_walk_v1_resume_shot/params/agent.yaml` 显示：

```yaml
max_iterations: 10000
run_name: walk_v1_resume_shot
resume: true
load_run: 2026-11-25_16-28-27_walk_v1
load_checkpoint: model_999.pt
```

对应 checkpoint 读取结果：`model_999.pt` 的 `iter=999`、`env_state.common_step_counter=24000`（已完成 1000 轮×24 步）；`model_1000.pt` 的 `iter=1000`、`common_step_counter=24024`（再完成 1 轮后保存）。事件文件记录到 `it=1000..1010`，说明该续训 run 只跑了约 10 个完整轮次后被人为停止/中断，因此只留下首个周期保存 `model_1000.pt`，没有后续 250 倍数或最终存档。`[本机实测：读取 .pt 与 TensorBoard events]`

#### 热启动（换任务/重启课程，同时保留权重）

当你想用已有权重作为起点但希望**课程从第 0 轮重新升温**（例如把学到的步态结构迁移到新任务，或重新走一遍课程），使用：`[官方文档：4.2.3.8 Note 3]` `[源码：tasks/mdp.py:116-146]`

```bash
MICRODUCK_WARM_START=1 uv run --no-sync train Mjlab-Velocity-Flat-Wonderduck \
  --agent.run-name warm_v1 \
  --agent.load-run 2026-11-24_18-42-35_wd_v1 \
  --agent.load-checkpoint model_249.pt \
  --agent.max-iterations 10000
```

**如何判断热启动生效**：启动日志应出现：

```text
[mdp] Patch 5: WARM START from ... — common_step_counter <旧值> → 0, iteration → 0 (curricula restart; weights/normalizer/optimizer kept)
```

如果没出现这行，说明环境变量没传进进程或值不是 `"1"`（Patch 5 判断 `os.environ.get("MICRODUCK_WARM_START", "") not in ("", "0")`）；此时课程会从上次 checkpoint 的最终阶段开始，容易让新任务一开始就处于“高阶难度”。`[源码：tasks/mdp.py:124,133-140]`

**注意**：即便在普通续训命令中加上 `MICRODUCK_WARM_START=1`，也仍然需要 `--agent.resume True`（`resume` 负责触发加载 `load-run`/`load-checkpoint`，环境变量负责加载后把计数器归零）。热启动不会重置网络权重、归一化器或优化器状态，只重置迭代计数与 `common_step_counter`。`[源码：runner.py:75-90；tasks/mdp.py:131-141；第 5 章]`

### 6.6.5 监控：TensorBoard 看曲线

**启动命令**（需要新开一个终端，保持训练终端运行）：`[官方文档：4.2.3.7]`

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --no-sync tensorboard --logdir logs/rsl_rl
```

**本机已核对**：`.venv` 里已安装 `tensorboard 2.20.0`；执行 `uv run --no-sync tensorboard --version` 会打印 `TensorFlow installation not found - running with reduced feature set.` 然后打印 `2.20.0`。这个 Warning 只表示没有 TensorFlow 相关扩展，不影响 PyTorch/rsl_rl 的 scalar 日志。`[本机实测]`

**常见失败原因**：`--logdir` 层级不对（应指向 `logs/rsl_rl`）、端口 6006 被占、URL 把筛选参数写在 `?` 后、训练尚未完成第一轮、或在错误目录启动导致事件写到别处；见 6.9。

**预期结果**：终端出现 `TensorBoard 2.20.0 at http://localhost:6006/`；浏览器打开 `http://localhost:6006/`。如果页面筛选条件要直接放地址栏，必须放在 `#` 之后（如 `http://localhost:6006/#scalars&tagFilter=Train%2F`）；写成 `?tagFilter=` 服务端可能返回 Not found（官方教程特别提醒）。`[官方文档：4.2.3.7]`

**本机事件文件实际内容**（用 TensorBoard `EventAccumulator` 只读读取）：

- 短跑 run `2026-12-28_22-13-44_velocity`：92 个 scalar tag，step `0..4`（每轮一条）；官方 1000 轮 run 也是 92 个 tag（教程提到约 98 条，随版本/配置可能差异，以实际搜索为准）；
- 主要前缀与含义：

| 前缀 | 典型 tag（本机真实） | 看什么 / 注意 |
|---|---|---|
| `Train/` | `Train/mean_reward`、`Train/mean_episode_length` | 最近 100 个完成回合的总奖励（含 dt 缩放）和回合长度；短跑初始为负/很短是随机策略正常现象，不能用作最终效果判据 |
| `Episode_Reward/` | `Episode_Reward/track_linear_velocity`、`air_time`、`upright`、`action_rate_l2`、`foot_clearance` 等 | 每项奖励已含权重×dt，再按 20s 最大回合长度归一化；看趋势和正负号，不要直接与权重数值比较；惩罚项长期为正说明符号/配置异常（见第 5、8 章） |
| `Episode_Termination/` | `Episode_Termination/time_out`、`fell_over`、`out_of_terrain_bounds`、`nan_state` | 平均每控制步有多少环境因该项重置的**计数**，不是百分比；平地任务 `out_of_terrain_bounds` 恒 0 正常；`nan_state` 必须为 0 |
| `Curriculum/` | `Curriculum/action_rate_weight`、`standing_envs`、`head_pose_range`、`com_range`、`head_pose_bias_weight` 等 | 课程实时生效值；检查是否按第 5 章阶段推进，不要只看 `params/env.yaml` 初始快照 |
| `Loss/` | `Loss/value`、`Loss/surrogate`、`Loss/entropy`、`Loss/symmetry`、`Loss/learning_rate` | 看是否发散、突变；`learning_rate` 会随自适应 KL 变化，短跑 5 轮可降到 `2.25e-05` 是自适应机制的正常反应，长训需看是否稳定 |
| `Policy/` | `Policy/mean_std` | 策略动作分布标准差；正常应缓慢下降；过早接近 0 可能探索枯竭 |
| `Perf/` | `Perf/total_fps`、`Perf/collection_time`、`Perf/learning_time` | 采样/更新耗时与吞吐，核对线程/GPU 是否正常；与教程的每轮秒数对照 |
| `Metrics/` | `Metrics/twist/error_vel_xy`、`Metrics/refinement_fraction`、`Metrics/reward_speed_progress` 等 | 奖励/环境写入的细粒度调试指标；排查某项奖励或课程时很有用，不必一开始全看 |

**短跑实际数值（step=4 的末尾值，仅用于确认读法）**：`Train/mean_reward=-0.867262`、`Train/mean_episode_length=31.12`、`Policy/mean_std=0.992469`、`Loss/learning_rate=2.25e-05`、`Episode_Reward/track_linear_velocity=0.0260932`、`Episode_Reward/air_time=0.00754072`、`Episode_Reward/action_rate_l2=-0.0819799`、`Episode_Termination/fell_over=8.41667`（256 环境下平均每控制步因摔倒重置的环境计数，不是 8.4%）、`Episode_Termination/nan_state=0`。`[本机实测：EventAccumulator]`

**官方已有 1000 轮 run 的末尾值（step=1010）**：`Train/mean_reward=34.9398`、`Train/mean_episode_length=252.22`、`Policy/mean_std=0.237886`、`Loss/learning_rate=0.000444444`、`Episode_Reward/track_linear_velocity=0.382612`、`Episode_Reward/air_time=0.244902`、`Curriculum/action_rate_weight=-0.6`、`Curriculum/standing_envs=0.15`、`Episode_Termination/time_out=4.33333`、`Episode_Termination/fell_over=0.416667`。这些数值与第 5 章课程阶段表在约 1000 轮时的预期一致。`[本机实测：读取 2026-11-25_18-12-48_walk_v1_resume_shot 的 events]`

**官方教程监控表的正常/异常判据**（可作为第一轮筛查）：`[官方文档：4.2.3.8]`

| 指标 | 正常表现 | 异常与处理 |
|---|---|---|
| 线速度跟踪奖励 | 持续上升 | 不涨：检查课程是否推进过快或奖励被其他项压制；可降低环境数对比 |
| 腾空时间奖励 | 从接近 0 涨起来 | 一直为 0：策略没迈步，检查动作/奖励/终止 |
| 平均奖励 | 总体上升 | 只靠正则项涨：回头查奖励符号与分项 |
| 平均回合长度 | 逐步变长 | 一直很短：频繁摔倒，查初始姿态、随机化和终止条件 |
| 所有惩罚项 | 全部 ≤ 0 | 出现正值：符号或奖励函数有问题，停下核对配置（不要只看总奖励） |
| 策略噪声 `Policy/mean_std` | 缓慢下降 | 过早接近 0：探索枯竭，可能卡在局部最优 |

### 6.6.6 viser：用浏览器看指定 checkpoint 的动作

**官方教程命令**：`[官方文档：4.2.3.7]`

```bash
uv run --no-sync play Mjlab-Velocity-Flat-Wonderduck \
  --viewer viser \
  --num-envs 1 \
  --checkpoint-file logs/rsl_rl/wonderduck_velocity/2026-11-25_18-12-48_walk_v1_resume_shot/model_1000.pt
```

**它能做什么**：

- `play.py:run_play` 加载任务 `play=True` 配置（WonderDuck 速度任务 `play=True` 时 `num_envs=1`），构造 `VelocityRunner` 并 `runner.load(..., load_cfg={"actor": True})` 只加载 actor 策略；用 `--viewer viser` 启动 `ViserPlayViewer`，浏览器打开终端打印的 `http://localhost:8080/`（默认端口）。`[源码：mjlab/scripts/play.py:57-63,194-201,281-291；wonderduck_velocity_env_cfg.py:51]`
- 页面含 `Controls / Visualization / Rewards / Metrics / Groups / Checkpoints` 等标签；可用滑条给速度/头部指令、暂停/单步/重置、查看奖励负条和切换同一目录下其他 `model_*.pt`（Checkpoints 页）。`[官方文档：4.2.3.7]`
- 训练进行中也可以挑最新的 `model_<轮数>.pt` 开 viser，相当于每隔几百轮回看当前水平；但 viser 会占用另一份显存，4096 环境正式训练时不要同时开，避免抢占显存。`[官方文档：4.2.3.7]`

**预期输出与实际边界**：

- **常见失败原因**：`--checkpoint-file` 路径相对当前目录写错（找不到文件）；403/端口占用（8080 被另一份 play 占用）；没有 `--viewer viser` 且无图形界面时行为不同；在 4096 正式训练中同时打开导致显存不足；退出只关网页不关终端。见 6.9。
- 终端先打印策略网络结构和观测分组（Actor 输入 61 维、Critic 76 维），再打印 `viser (listening *:8080)` 框；首次启动可能等待约 1 分钟编译/加载。`[官方文档：4.2.3.7]`
- 退出按终端 `Ctrl+C`；只关浏览器页面不会停掉进程。TensorBoard 6006 与 viser 8080 同时开时互不干扰；两个 `play` 同时开会端口占用。`[官方文档：4.2.3.7]`
- **本章未实际启动 viser**（只读核对源码与官方步骤）；你可以在练习 6.2 中用上述命令自行验证，属于本地仿真。`[VERIFY: 本机 viser 默认端口/首次启动耗时/画面表现，以实际启动输出为准]`
- `play` 与 `scripts/infer_policy.py` 的区别、键盘控制、基线评估指标和策略切换属于第 7 章，本章只把它作为训练监控/检查工具。

### 6.6.7 ONNX 导出：官方命令与本机实测

#### 官方教程命令

`[官方文档：4.2.3.9]`

```bash
uv run --no-sync scripts/export.py Mjlab-Velocity-Flat-Wonderduck \
  --checkpoint-file logs/rsl_rl/wonderduck_velocity/2026-11-24_18-42-35_wd_v1/model_249.pt \
  --onnx-file walk.onnx
```

**参数解释**：

- `Mjlab-Velocity-Flat-Wonderduck`：任务 ID；导出程序会加载该任务 `play=True` 环境配置，重建观测/动作契约；
- `--checkpoint-file`：要导出的 `.pt` 路径（相对路径按当前工作目录解析；本机为 `wonderduck_rl/`）；也可以是 `hf://...` 训练 bundle（需要对应模块支持，本项目里由 `checkpoints.resolve` 解析）；
- `--onnx-file`：输出 ONNX 路径；默认 `output.onnx`，建议总是显式指定，避免覆盖当前目录已有文件；
- `--agent` 默认 `trained`；`--wandb-run-path` / `--checkpoint` 用于按 W&B run 定位，本章本地离线场景不需要。

**为什么导出必须使用这个脚本/runner**：`export.py` 底部调用 `mjlab_microduck.export.run_export`，后者用 `load_env_cfg(task_id, play=True)` 创建环境、加载 `runner`、`runner.export_policy_to_onnx(...)` 导出 `actor(normalizer(obs))`，再附加基础元数据和来源元数据（`task_id`、`checkpoint`、`checkpoint_sha256`、`export_commit`、`export_dirty`、`run_path` 等）。`[源码：export.py:90-290]`

**常见失败原因**：`--checkpoint-file` 路径写错或不是 `-Wonderduck` 任务对应 checkpoint（会在 `runner.load` 的 `joint_contract` 校验处报 HOME/关节不一致）；忘记 `--onnx-file` 覆盖旧文件；把输出写到不存在的父目录（需先 `mkdir -p`）；当前目录不在 `wonderduck_rl` 导致相对路径错误。见 6.9。

#### 本机实测（对已有 checkpoint 导出到临时目录，不修改工程包）

**执行命令**：

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
mkdir -p /tmp/wonderduck_ch6_export
uv run --no-sync scripts/export.py Mjlab-Velocity-Flat-Wonderduck \
  --checkpoint-file logs/rsl_rl/wonderduck_velocity/2026-11-25_18-12-48_walk_v1_resume_shot/model_1000.pt \
  --onnx-file /tmp/wonderduck_ch6_export/walk_export_test.onnx
```

**结果（`[本机实测]`）**：

- 退出码 `0`，加载 `model_1000.pt`，终端打印 Actor 61 维/critic 76 维网络结构，末尾 `Written /tmp/wonderduck_ch6_export/walk_export_test.onnx`；
- 输出文件 795,288 字节，SHA-256 `ed14a6f9ee4ef458700bb2933f291234b73ca0735a9d35173c7c1a71839cd56d`；
- 输入 `obs: [1, 61]`，输出 `actions: [1, 14]`；opset 18、IR version 8、producer `pytorch 2.9.1`；
- 元数据核对（用 `onnx.load` 读出）：

| 键 | 本机导出值（节选） |
|---|---|
| `collision_profile` | `walk` |
| `actuator_calibration` | JSON 字符串；含 `sha256` = `dc24ebc6…`（与标定 JSON 一致）、`delay_mode`=`official`、`delay_steps`=`[3,6]`、`fitted_delay_s`=`0.003034389286993531`、`firmware.kp`=15.0、`parameters_json` 完整参数 |
| `run_path` | `logs/rsl_rl/wonderduck_velocity/2026-11-25_18-12-48_walk_v1_resume_shot/model_1000.pt` |
| `task_id` | `Mjlab-Velocity-Flat-Wonderduck` |
| `checkpoint` | `1000` |
| `checkpoint_sha256` | `1e5d50504eab888928fdf5cd21793e25398fedb9f1f3290244b0394a703e1e91`（与 MANIFEST 的 `model_1000.pt` 哈希一致） |
| `export_commit` / `export_dirty` | `e87f03056` / `false` |
| `joint_names` | 14 个关节，按顺序 `left_hip_yaw,...,right_ankle` |
| `joint_stiffness` / `joint_damping` | 14 个值，本机为 `1.000,...` / `-0.000,...`（3 位小数文本） |
| `default_joint_pos` | 14 个值，3 位小数文本（如 `-0.011,-0.074,-0.387,...`） |
| `command_names` | `twist,head_pose,body_pose` |
| `observation_names` | `base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command,head_command,body_command` |
| `action_scale` | `1.0` |

#### 自动导出 vs 显式导出 vs 出厂 ONNX 的元数据差异（重点）

本机同时检查了三类文件：

1. **训练自动导出**：短跑 `2026-12-28_22-13-44_velocity.onnx`（795,218 字节，SHA `a14c20…`）——由 `WonderduckOnPolicyRunner.save` 每次保存时写入；
2. **脚本显式导出**：上面的 `/tmp/wonderduck_ch6_export/walk_export_test.onnx`（795,288 字节，SHA `ed14a6…`）——由 `scripts/export.py` 从 `model_1000.pt` 导出；
3. **出厂 `model/velocity.onnx`**（795,607 字节，SHA `b3e3d5…`）——随工程包提供、实机在用的策略文件。

| 元数据键 | 训练自动导出（短跑） | 脚本显式导出（`model_1000.pt`） | 出厂 `velocity.onnx` |
|---|---|---|---|
| `collision_profile` | `walk` | `walk` | `walk` |
| `actuator_calibration` | 有（JSON，含参数/标定 hash） | 有 | 有 |
| `joint_names` / `action_scale` / `command_names` / `observation_names` / `joint_stiffness` / `joint_damping` | 有 | 有 | 有 |
| `default_joint_pos` | 9 位有效数字（`-0.0107378652,…`） | **3 位小数**（`-0.011,-0.074,…`） | 9 位有效数字 |
| `policy_joint_reference` | **有**（与 HOME 9 位有效数字） | **无**（本机实测） | **有** |
| `run_path` | `local`（logger=tensorboard） | checkpoint 路径字符串 | `local` |
| `task_id` / `checkpoint` / `checkpoint_sha256` / `export_commit` / `export_dirty` | 无（自动导出只写策略元数据与标定） | 有 | 无（工程包内较早文件） |
| 出厂策略扩展键（如 `task`、`velocity_head_guidance` 等） | 无（短跑配置的新文件可能不含） | 无 | 有 |

**怎么解释这个差异**：`WonderduckOnPolicyRunner.save` 使用 `get_policy_metadata`，它用 `format(value, ".9g")` 写入精确的 `default_joint_pos` 和 `policy_joint_reference`；而 `scripts/export.py` 的 `run_export` 使用的是 `get_base_metadata`（被 Patch 4 过滤 `passive_*` 关节），其列表字段最终由 `attach_metadata_to_onnx` 默认 `decimals=3` 格式化，且没有追加 `policy_joint_reference`。`[源码：wonderduck/policy_metadata.py:6-27；mjlab/rl/exporter_utils.py:12-64；export.py:276-289]`

**这重要吗？** `scripts/infer_policy.py` 读取参考姿态时的逻辑是 `policy_joint_reference or default_joint_pos`，所以脚本导出的文件在回放时会退回使用 `default_joint_pos`；但 3 位小数会带来最大约 `4.4e-4 rad`（约 `0.025°`）的参考角舍入，而且没有显式的 `policy_joint_reference` 键。`[本机实测：对比两文件文本值；源码：scripts/infer_policy.py:132-146]` 对真机运行时 `robotd` 是否依赖 `policy_joint_reference`、以及该舍入是否在容差内，本章不能确认：`[VERIFY: robotd/部署校验是否要求 policy_joint_reference，以及 3 位小数 default_joint_pos 是否满足其动作/观测参考精度；正式部署前应在第 10–11 章核对运行时加载器和测试]`。若你只是用 `play`/`infer_policy` 做本地验收，官方教程的 `scripts/export.py` 路径可用；若需要严格保留训练契约，自动导出文件或出厂元数据格式可作为对照参考，但**不要手工改 ONNX 元数据来“修正”**，应先确认运行时需求并在源码/测试层解决。

**规范导出的最低校验清单**（建议每次导出后都做）：

1. 退出码 0、输出文件存在、大小与 SHA-256 记录到实验清单；
2. 输入/输出形状 `obs:[1,61]`、`actions:[1,14]`；
3. 元数据 `joint_names` 顺序与第 4 章一致，`action_scale=1.0`，`command_names`/`observation_names` 完整，`collision_profile` 符合任务；
4. `actuator_calibration` JSON 可解析，`sha256` 与 `actuator/wonderduck.json` 当前 SHA 一致，`delay_steps` 为本任务官方组 `[3,6]`，`q_offset_applied=false`；
5. 显式导出时 `checkpoint_sha256` 与 `sha256sum model_*.pt` 一致、`task_id` 正确、`run_path` 指向预期的 checkpoint；
6. 如用于部署候选，额外核对运行时加载器对 metadata 的要求（`policy_joint_reference` / `default_joint_pos` 精度）；本章只检查到文件层，不进行真机加载。

## 6.7 关键代码讲解

### 6.7.1 `train` 启动与环境/产物目录

关键链路（与第 5 章衔接，但这里侧重“产物如何产生”）：

```text
train (mjlab entry)
  -> maybe_print_top_level_help
  -> import mjlab.tasks 触发插件注册
  -> tyro 解析 task_id 和 CLI 覆盖，构造 TrainConfig.from_task(task_id)
  -> launch_training(task_id, args)
       log_root = logs/rsl_rl/<agent.experiment_name>
       log_dir = log_root / (<timestamp> + "_" + agent.run_name)
       select_gpus(args.gpu_ids) -> 设置 CUDA_VISIBLE_DEVICES / MUJOCO_GL=egl
       run_train(task_id, args, log_dir)
  -> run_train:
       ManagerBasedRlEnv(cfg=env)
       RslRlVecEnvWrapper(env, clip_actions)
       dump_yaml(log_dir/"params"/"env.yaml", env_cfg)
       dump_yaml(log_dir/"params"/"agent.yaml", agent_cfg)   # runner 创建前，防 runner 原地修改
       runner = runner_cls(env, agent_cfg, str(log_dir), device)
       runner.add_git_repo_to_log(__file__)
       if resume_path: runner.load(str(resume_path))
       runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=True)
       env.close()
```

对应源码：`[源码：mjlab/scripts/train.py:47-176,180-204；.venv/site-packages/mjlab/scripts/train.py]`

- `add_git_repo_to_log(__file__)` 把训练脚本路径注册给 logger；`Logger._store_code_state` 用 GitPython 找到其所在仓库（本机是 `/home/kelly/WonderDuck_RL`），写入 `git/WonderDuck_RL.diff`（包含 commit、status、diff）。`[源码：rsl_rl/utils/logger.py:278-303]`
- `params/env.yaml` 和 `agent.yaml` 由 `dump_yaml` 创建父目录并写入；因此即使 logger 尚未初始化，目录和 params 也已经存在。`[源码：mjlab/utils/os.py:8-19]`
- 日志目录名中的时间戳在本机是 `YYYY-MM-DD_HH-MM-SS`；`agent.run_name` 为空时不追加下划线后缀，默认 `velocity` 会得到 `<timestamp>_velocity`。`[源码：train.py:184-189；wonderduck_velocity_env_cfg.py:62-65]`

### 6.7.2 保存循环、checkpoint 命名与自动导出

`OnPolicyRunner.learn` 的保存逻辑在 `rsl_rl/runners/on_policy_runner.py:128-133`：

```python
if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
    self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))
# 循环结束后
if self.logger.writer is not None:
    self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))
```

`WonderduckOnPolicyRunner.save`（`src/mjlab_microduck/wonderduck/runner.py:42-53`）在父类保存基础上：

1. 写入 `infos = {"joint_contract": ..., "action_limit_origin_step": ..., "env_state": {"common_step_counter": ...}}`；`joint_contract` 由机器人关节名（排除 `passive_*`）和 `robot.data.default_joint_pos[0, indices]` 组成；
2. `MjlabOnPolicyRunner.save` 调用 `alg.save()` 得到 actor/critic/optimizer 状态，加 `iter` 和 `infos`，`torch.save` 到 `model_it.pt`；
3. `_get_export_paths(path)` 得到 `policy_dir=run_dir`、`filename=run_dir.name + ".onnx"`、`onnx_path=run_dir/run_dir.name.onnx`；
4. `self.export_policy_to_onnx(str(policy_dir), filename)` 重新导出 ONNX；
5. 用 `get_policy_metadata(env, run_name)`（`run_name` 在 tensorboard 日志下为 `"local"`）附加元数据，并在 W&B `upload_model` 开启时上传（本任务 `upload_model=false`）。

**本机 checkpoint 结构核验**（用 `.venv/bin/python -I` 加载 `.pt` 读取，不修改）：

```text
model_4.pt:
keys = ['actor_state_dict', 'critic_state_dict', 'infos', 'iter', 'optimizer_state_dict']
iter = 4
infos.joint_contract.keys = ['joint_names', 'home']   # 14 个关节
infos.action_limit_origin_step = 0
infos.env_state = {'common_step_counter': 120}        # 5 轮 × 24 步 = 120
actor_state_dict 包含:
  obs_normalizer._mean / _var / _std / count
  distribution.std_param
  mlp.0.weight / mlp.0.bias / ...（[512,256,128] ELU）
```

`obs_normalizer` 和 actor MLP 都在 `actor_state_dict` 里；`export_policy_to_onnx` 使用 `self.alg.get_policy().as_onnx()`，导出的计算图包含 normalizer。`[源码：rsl_rl/algorithms/ppo.py 的 get_policy/as_onnx；WonderduckOnPolicyRunner.export_policy_to_onnx]`

**为什么每次保存都自动导出**：训练中每个周期存档都生成一个对应 `.onnx`（同名覆盖），可以在不中断训练的情况下拿最新 `.onnx` 回放；但代价是同名 `.onnx` 只代表最后一次保存，不保留历史各轮的单独 ONNX 文件（历史 `.pt` 仍保留，需要哪轮可用 `scripts/export.py` 单独导出）。`[源码：wonderduck/runner.py:47-51；MjlabOnPolicyRunner._get_export_paths:61-64]`

### 6.7.3 续训与热启动的代码细节

- 路径解析：`train.py:112-138` 中若 `agent.resume=True` 且没有 `wandb_run_path`，调用 `get_checkpoint_path(log_root_path, agent.load_run, agent.load_checkpoint)`；`log_root_path = log_dir.parent` 即 `logs/rsl_rl/<experiment_name>/`；`get_checkpoint_path` 会按 `run_dir` 正则匹配目录并按名字排序取最后一个，再按 `checkpoint` 正则匹配文件排序取最后一个。`[源码：mjlab/utils/os.py:23-60]`
- 加载：`run_train` 打印 `[INFO]: Loading model checkpoint from: <path>`，调用 `runner.load(str(resume_path))`。`MjlabOnPolicyRunner.load` 恢复 `env.unwrapped.common_step_counter` 和 `current_learning_iteration`；`WonderduckOnPolicyRunner.load` 校验 `joint_contract` 一致（关节名/HOME 不一致会抛 `ValueError`），恢复 `action_limit_origin_step`、校验优化器学习率一致，并在非热启动时把 `current_learning_iteration = saved["iter"] + 1`。`[源码：mjlab/rl/runner.py:83-139；wonderduck/runner.py:75-100]`
- 热启动：`tasks/mdp.py:121-146` 在导入时替换 `MjlabOnPolicyRunner.load`；若 `MICRODUCK_WARM_START` 不是 `""`/`"0"`，在父类 load 之后把 `common_step_counter` 和 `current_learning_iteration` 置 0 并打印日志。由于 `WonderduckOnPolicyRunner.load` 被 `runner.py` 定义且其 `super().load` 会命中该补丁，热启动在 WonderDuck runner 上生效；启动时还会打印 `[mdp] Patch 5 active...`。`[源码：tasks/mdp.py:116-146；wonderduck/runner.py:75-90；本机短跑日志出现 Patch 5 active]`
- 注意：`WonderduckOnPolicyRunner.load` 的 `joint_contract` 校验发生在 `super().load` 之前；如果当前任务/机器人模型 HOME 或关节顺序与 checkpoint 不一致，会在加载阶段直接报错，不会悄悄加载错误策略。这是第 4 章“关节契约”在续训/导出入口的实际保护。`[源码：wonderduck/runner.py:75-79]`

### 6.7.4 `scripts/export.py` 与 ONNX 导出链

`scripts/export.py` 只是薄封装，实际逻辑在 `src/mjlab_microduck/export.py`：

```text
scripts/export.py <TASK_ID> [--checkpoint-file ...] [--onnx-file ...]
  -> export.main()
       import mjlab.tasks 注册任务
       tyro 解析 task_id + ExportConfig
       run_export(task_id, cfg)
  -> run_export:
       env_cfg = load_env_cfg(task_id, play=True)       # play 配置，单环境
       agent_cfg = load_rl_cfg(task_id)
       解析 checkpoint_file -> resolve()；或 wandb/checkpoint 选择
       env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
       env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
       runner_cls = load_runner_cls(task_id) or OnPolicyRunner
       runner = runner_cls(env, asdict(agent_cfg), device=device)
       runner.load(str(resume_path), map_location=device)
       runner.export_policy_to_onnx(path, filename)      # 导出 actor(normalizer(obs))
       metadata = get_base_metadata(runner.env.unwrapped, run_path=...)
       metadata.update(_provenance_metadata(task_id, resume_path))
       attach_metadata_to_onnx(onnx_path, metadata)
```

关键差异点：`WonderduckOnPolicyRunner.export_policy_to_onnx` 内部会附加 `collision_profile` 和（若有标定）`actuator_calibration`；随后 `run_export` 再用 `get_base_metadata` + `_provenance_metadata` 追加基础元数据和来源字段。`attach_metadata_to_onnx` 是把键值对追加到 `model.metadata_props` 并 `onnx.save`，`attach_policy_calibration` 则用 `onnx.helper.set_model_props` 写去重后的字典；这也是为什么导出文件元数据里能同时看到标定、关节顺序和来源字段。`[源码：export.py:260-290；wonderduck/runner.py:55-74；fitted_control.py:255-270；mjlab/rl/exporter_utils.py:66-82]`

`export_policy_to_onnx` 的导出细节：`policy = self.alg.get_policy().as_onnx(verbose=verbose)`；若 `clip_actions` 非空则把 deterministic output 接 `Hardtanh(-clip, clip)`；`policy.cpu().eval()`；`torch.onnx.export(..., opset_version=18, input_names=..., output_names=..., dynamic_axes={}, dynamo=False)`。本任务 `clip_actions: null`，所以没有额外的 Hardtanh 裁剪层；输入/输出名就是 `obs`/`actions`，静态 batch=1。`[源码：wonderduck/runner.py:55-70；agent.yaml clip_actions: null]`

### 6.7.5 日志器与 TensorBoard 指标来源

`Logger` 的流程：`[源码：rsl_rl/utils/logger.py]`

1. `process_env_step`（每步）：把 `extras["log"]` 追加到 `ep_extras`，累计 `cur_reward_sum`、`cur_episode_length`；环境 done 时把该环境当前累计值推入 `rewbuffer`/`lenbuffer`（保留最近 100 个）。
2. `log`（每轮）：把 `ep_extras` 中 24 个步骤的同类键拼起来取平均，写 `Episode_Reward/*`、`Episode_Termination/*`、`Curriculum/*`、`Metrics/*`；写 `Loss/*`、`Loss/learning_rate`、`Policy/mean_std`、`Perf/*`、`Train/mean_reward`、`Train/mean_episode_length`（以及 `/time` 版本）；同时打印控制台块。
3. `_store_code_state`：写 `git/<repo>.diff`；`save_model` 在 tensorboard logger 下不做外传（只有 wandb/neptune 才上传）。
4. 事件文件由 `torch.utils.tensorboard.SummaryWriter(log_dir=self.log_dir, flush_secs=10)` 创建；因此文件名包含 `events.out.tfevents.<时间戳>.<host>.<pid>.0`，是只读分析对象。

**终止计数补充**：`extras["log"]` 里的 `Episode_Termination/<key>` 来自 `TerminationManager.reset(env_ids)`，只统计本次被 reset 的 `env_ids` 中该项 `_term_dones` 为真的个数；24 个 rollout 步内每步可能有不同数量的环境 reset，logger 全部拼接取平均。因此短跑 256 环境下 `fell_over=8.41667` 不能解读为 8.4%，也不是“摔倒回合占比”。读这个指标应看：`nan_state` 必须 0；`time_out` 随训练上升通常说明回合能撑到超时；`fell_over` 下降通常是好事；需要精确比例时可自行在评估脚本中按 reset 环境数重新计算。`[源码：termination_manager.py:90-97；logger.py:157-179]`

### 6.7.6 `play` 的 checkpoint 加载与 viewer 选择

`play.py:run_play` 的关键点：`[源码：mjlab/scripts/play.py:57-299]`

- `env_cfg = load_env_cfg(task_id, play=True)`：使用任务注册的 `play_env_cfg`（WonderDuck velocity `make_velocity_config(play=True)` 设置 `num_envs=1`、`configure_rewards(play=True)`）；
- `--checkpoint-file` 直接构造 `Path(cfg.checkpoint_file)` 并检查存在；`log_dir = resume_path.parent`；随后 `runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner`，`runner.load(str(resume_path), load_cfg={"actor": True}, strict=True, ...)`——`play` 只加载 actor，不恢复 critic/优化器；
- `ckpt_manager` 在本地 checkpoint 目录中扫描 `*.pt`，供 viser 页面的 Checkpoints 列表热切换；
- `if cfg.viewer == "auto": resolved_viewer = "native" if (DISPLAY or WAYLAND_DISPLAY) else "viser"`；`--viewer viser` 强制使用 `ViserPlayViewer`；`--viewer native` 使用本地 MuJoCo 窗口。本机 `play --help` 实测 `--viewer` 的合法选项只有 `{auto,native,viser}`（`PORTABLE_README.md` 提到的 `--viewer newton` 不在当前 mjlab 1.3.0 的选项里，传入会报参数选择错误；无图形界面请用 `--viewer viser`）。`[源码：mjlab/scripts/play.py:28,281-293；本机实测：play --help]`
- 与 TensorBoard 无关：`play` 不读取 events 文件，也不写训练目录（不带 `--video` 时）。`[官方文档：4.2.3.7]`

## 6.8 为什么这样设计

| 设计 | 理由 | 代价/注意 |
|---|---|---|
| `.pt` 与 `.onnx` 分离 | `.pt` 要支持续训（critic、优化器、计数、归一化统计），体积大且含训练依赖；`.onnx` 只保留部署需要的推理图和元数据 | 不能从 `.onnx` 续训；每次导出都要校验元数据 |
| `params/env.yaml`、`agent.yaml` 在 runner 前 dump | 记录**初始**配置快照，不被 runner 原地修改或课程更新污染；用于事后复现对比 | 不是实时值；课程需看 `Curriculum/*`；不要试图改它影响训练 |
| `git/<repo>.diff` 自动记录 | 代码改动哪怕没 commit 也留下 diff 和 commit，便于定位“模型是在什么代码上训练的” | 只记录执行 train.py 所在仓库；未跟踪文件只出现在 status，不一定在 diff 内容里 |
| TensorBoard 本地 logger | 本任务 `logger="tensorboard"`、`upload_model=false`，离线可运行、不依赖 W&B 登录/网络；events 文件可本地复现分析 | 不自动上传/共享；跨机器要复制 run 目录或 events 文件 |
| 每次保存自动导出 ONNX | 训练过程中可直接拿最新 `.onnx` 检查/回放，不必等训练结束再手工导出 | 同名覆盖，只保留最后一次；要保留某轮 ONNX 必须显式导出；自动导出缺少来源字段 |
| `scripts/export.py` 可指定 checkpoint | 可从历史任意 `.pt` 导出到任意文件名，并写入 `task_id`/checkpoint hash 等来源元数据，适合实验归档 | 当前 `run_export` 使用 `get_base_metadata` 而非 `get_policy_metadata`，实测会丢 `policy_joint_reference` 并把 `default_joint_pos` 舍入到 3 位小数；部署前需核对运行时 |
| 续训用 `load-run` + `load-checkpoint` + `resume` | 三者职责分开：目录、文件、是否启用加载；不依赖隐式“最新”，也不会误覆盖旧 run | 必须显式布尔值；`load-run` 只填目录名；`max_iterations` 是新增轮数，需自行换算 |
| 热启动单独用环境变量 | 同任务续训要保留课程进度，换任务热启动要重置课程；两种语义相反，分开避免混用 | 必须确认日志出现 Patch 5 提示；热启动不重置权重/归一化器/优化器 |
| 不自动按显存选择环境数 | 本机实际安装的是 mjlab 的 `train` 入口，`train_cli` 的自动逻辑未生效；显式参数避免误判、便于复现 | 省略 `--env.scene.num-envs` 默认 4096，可能 OOM；必须显式指定并记录 |
| 导出元数据写入 ONNX 内部 | 策略文件离开仓库后仍自带关节顺序、HOME、动作缩放、标定 hash、碰撞配置，运行时能校验 | 元数据格式需与运行时加载器约定；不同导出路径存在字段差异（见 6.6.7） |

## 6.9 常见错误与排查方法

| 症状/错误做法 | 根因 | 诊断方法 | 正确处理 |
|---|---|---|---|
| 正式训练到显存不足/OOM | 省略 `--env.scene.num-envs` 使用默认 4096；本机 `train` 来自 mjlab 包，自动显存 sizing 未生效 | 看命令是否有 `--env.scene.num-envs`；看启动日志 `Number of environments`；`nvidia-smi` 看显存 | 显式传 `--env.scene.num-envs`；OOM 时按教程降低（如 2048/1024）并记录这是偏离官方配置的对照条件；短跑先用 256 |
| 启动后日志仍在旧目录/以为覆盖旧 run | `run-name` 复用或没注意时间戳；每次运行新建 `<timestamp>_<run_name>` | 看启动日志 `Logging experiment in directory:`；`ls logs/rsl_rl/wonderduck_velocity/` | 新起 `--agent.run-name`；旧目录不要改名/移动；续训也用新 run-name |
| 按教程设 `--agent.max-iterations 10000` 续训，实际跑得比预期久 | `max_iterations` 在续训时表示“再跑多少轮”，`start_it` 从 `saved.iter+1` 开始 | 看控制台 `Learning iteration k/total` 的 total；按 6.3.6 换算 | 想做到绝对 `it=T`，设 `K = T - k`（从 `model_k.pt`）；或用热启动从头计时 |
| 期待 10000 轮生成 `model_10000.pt` | 轮次索引 0 基；fresh 跑 `it=0..9999`，最终 `model_9999.pt` | `ls run_dir/model_*.pt`；读取 `.pt` 的 `iter` | 用 `iter` 判断；记录“实际完成轮数 = iter+1（fresh/续训连续时）”或按 6.3.6 公式核对 |
| `--agent.resume` 报 `Missing value for argument` | CLI 使用 `FlagConversionOff`，布尔开关要带值 | 看报错位置；查 `PORTABLE_README.md` 第 4 节 | 写 `--agent.resume True` |
| `No run directories found in ... matching ...` | `--agent.load-run` 写了全路径/通配/拼错目录名；或当前目录不在工程根，`log_root_path` 不对 | 核对 `ls logs/rsl_rl/wonderduck_velocity/`；确认 `--agent.experiment_name` 对应 `wonderduck_velocity` | `load-run` 只填目录名；先 `cd wonderduck_rl`；确认该实验目录存在 |
| 热启动日志没有 Patch 5 提示，课程一上来就是最终阶段 | `MICRODUCK_WARM_START` 未传入进程、值为 `0`、或写成别的变量名 | 看启动日志是否有 `[mdp] Patch 5 active` 和 `WARM START ... common_step_counter ... → 0` | 在命令前设置 `MICRODUCK_WARM_START=1`（与 `uv run` 同一行/同一环境）；确认同时有 `--agent.resume True`；若未生效不要继续长训 |
| TensorBoard 页面空白/Not found | URL 用了 `?tagFilter=` 或 `--logdir` 指向错误层级/端口冲突 | 看终端输出端口；访问 `http://localhost:6006/data/runs` 看识别到的 run；确认 `--logdir logs/rsl_rl` | 筛选用 `#scalars&tagFilter=...`；`--logdir` 指向上层 `logs/rsl_rl`；端口占用加 `--port 6007`；浏览器 F5 |
| TensorBoard 没有曲线但训练在跑 | 训练刚启动尚未写第一轮；或启动目录不是 `wonderduck_rl`，写到了别处 `logs/` | 查 `logs/rsl_rl/wonderduck_velocity/` 最近目录是否有 `events.out.tfevents.*`；看 `logger: tensorboard` 是否被改 | 从正确目录启动；等第一轮结束；不要用训练目录外的相对路径 |
| 看到 `No API key configured` 以为训练失败 | 任务被误改成了 wandb logger，或跑的是其他默认 wandb 任务；本任务默认 tensorboard | 查 `params/agent.yaml` 的 `logger`；查 `wonderduck_velocity_env_cfg.py:62` | 本任务保持 `logger=tensorboard` 即可不登录 wandb；若确实要用 wandb，按教程设 `WANDB_MODE=offline` 等，但会改变产物位置/行为 |
| 看到 `Loss/learning_rate` 短跑从 0.001 很快降到 `2.25e-05` 就判训练坏了 | 自适应学习率按 KL 调整，短跑随机初始策略 KL 变化大，5 轮样本不足 | 看 `Loss/learning_rate`、`Loss/surrogate`、`Train/...` 是否 NaN；看长训趋势 | 短跑不评估学习曲线；正式训练看学习率是否稳定在合理区间、loss 是否 NaN/爆炸；NaN 仍看 `nan_state` 与日志 |
| 把 `Episode_Termination/fell_over` 当成百分比 | 该指标是 reset 时每步触发计数平均，不是比例 | 看第 6.7.5 节的源码统计口径；对比环境数 | 用它做趋势对比（下降为好）并看是否异常；不要写“8.4% 摔倒” |
| 把 `Episode_Reward/*` 与权重直接比较 | 指标是 `raw×weight×dt` 再除以 20s；短回合被稀释 | 看第 5 章与 `RewardManager.compute`/`logger.py` | 看趋势与符号；需要原始量看 `Metrics/*` 或做诊断记录；不要用 0.0092 对比权重 2.0 |
| viser 打不开/第二个 play 报端口占用/训练显存变慢 | 默认端口 8080 被占；vis 占用独立显存；浏览器只看页面没停进程 | 看终端监听框和报错；`ss -ltnp`/关闭前一个 play；`nvidia-smi` | 先关掉旧 play（终端 Ctrl+C）；4096 正式训练时不要在训练机上并行开 viser；用空闲显存/另机或训练间隙看 |
| 用 `scripts/export.py` 导出后形状不对/缺元数据 | 忘记 `--onnx-file` 覆盖旧文件；用了错误 task（不是 `-Wonderduck`）或错误的 `play` 配置；手改过 `.pt`/ONNX | 看导出日志；用 `onnx.load` 检查输入/输出和 `metadata_props`；核对 `joint_names`、`action_scale`、`collision_profile` | 用正确 `Mjlab-Velocity-Flat-Wonderduck` + 正确 `.pt` + 显式 `--onnx-file`；不要手工转换 `.pt`；发现元数据差异按 6.6.7 记录并核对运行时 |
| 手工把 checkpoint 转 ONNX 或删掉归一化器，`play` 看着还行、`infer_policy` 动作怪 | 归一化器没烘焙；或导出图输入/输出名/形状/动作缩放不对 | 检查 ONNX 输入 `[1,61]`、输出 `[1,14]`、`actuator_calibration`、`joint_names`、`action_scale`；对比 `scripts/export.py` 导出物 | 永远使用 `scripts/export.py` 或 runner 自动导出；不要手改 ONNX；用 `infer_policy`/`play` 做仿真验收（第 7 章） |
| 把新导出的 ONNX 直接放到真机/覆盖出厂模型 | 忽略安全边界；`.onnx` 需要满足运行时版本、槽位、标定、碰撞配置与安全分级验证，仿真成功≠真机安全 | 本章不具备真机验证条件；部署前需第 10–11 章 | 本章只在本地保存/校验 ONNX；真机操作必须先有安全计划和明确确认，禁止跳过安全流程 |

## 6.10 动手练习

> 以下练习都在本地/仿真环境执行，不涉及真机。涉及写文件时写到 `learning/labs/stage6_*` 或 `/tmp`，不要改 `wonderduck_rl/` 原始文件、不要删除任何 run 目录。

### 练习 6.1（模仿/只读）：核对短跑 run 的可复现产物

**任务**：在 `wonderduck_rl/` 下完成：

1. 用 `sha256sum` 核对 `2026-12-28_22-13-44_velocity` 目录中的 `model_0.pt`、`model_4.pt`、`params/agent.yaml`、`params/env.yaml` 与 6.6.2 表格是否一致；
2. 用 `.venv/bin/python -I` 读取 `model_0.pt`、`model_4.pt`，打印 `iter`、`infos.env_state.common_step_counter`、`infos.joint_contract` 的关节数，并解释 `(iter+1)×24` 是否等于 `common_step_counter`；
3. 用 TensorBoard `EventAccumulator`（或直接启动 TensorBoard）查看短跑事件的 scalar tag 数量，并找出 `Episode_Termination/nan_state` 和 `Loss/learning_rate` 的最后值。

**参考命令片段**：

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
sha256sum logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/{model_0.pt,model_4.pt,params/agent.yaml,params/env.yaml}
.venv/bin/python -I - <<'PY'
import torch
for name in ("model_0.pt", "model_4.pt"):
    ck = torch.load("logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/" + name,
                    map_location="cpu", weights_only=False)
    print(name, "iter=", ck["iter"], "infos=", ck["infos"])
PY
```

**期望**：哈希与 6.6.2 一致；`model_0.pt` 的 `iter=0`、`common_step_counter=24`；`model_4.pt` 的 `iter=4`、`common_step_counter=120`；`joint_contract` 含 14 个关节；短跑 events 有 92 个 scalar tag（以实际读取为准），`nan_state` 为 0。

### 练习 6.2（模仿/观察）：启动 TensorBoard 与 viser

**任务**：

1. 开一个终端运行 TensorBoard，打开浏览器观察短跑 run 与官方 `2026-11-25_18-12-48_walk_v1_resume_shot` run；找到 `Train/`、`Episode_Reward/`、`Curriculum/`、`Loss/`、`Perf/` 各至少一条曲线，记录 `Curriculum/action_rate_weight` 在官方 run 最后一步的值。
2. 另开一个终端运行 `play --viewer viser` 加载 `model_1000.pt`（命令见 6.6.6），观察浏览器页面是否启动、能否看到机器人，结束后用 `Ctrl+C` 关闭进程；记录启动耗时和遇到的问题（没有图形界面时不要用 native viewer，显式用 `--viewer viser`）。
3. 说明两项工具分别读取什么、会不会修改训练目录、能否在训练进行时同时使用，以及显存注意事项。

**注意**：练习 2 需要占用一份 GPU/仿真显存；不要在 4096 正式训练运行时执行；不要修改任何文件；若端口冲突，先关闭自己的旧进程或按 TensorBoard `--port` 处理，viser 的具体端口参数以实际 `play --help`/viser 文档为准 `[VERIFY: viser 端口覆盖参数名请以 play --help/viser 文档核对]`。

### 练习 6.3（独立）：导出一个 ONNX 并做规范校验

**任务**：把官方推荐 checkpoint `model_1000.pt` 导出到学习目录并验证，不覆盖工程包已有文件：

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
mkdir -p ../learning/labs/stage6_export
uv run --no-sync scripts/export.py Mjlab-Velocity-Flat-Wonderduck \
  --checkpoint-file logs/rsl_rl/wonderduck_velocity/2026-11-25_18-12-48_walk_v1_resume_shot/model_1000.pt \
  --onnx-file ../learning/labs/stage6_export/walk_from_model_1000.onnx
sha256sum ../learning/labs/stage6_export/walk_from_model_1000.onnx
sha256sum logs/rsl_rl/wonderduck_velocity/2026-11-25_18-12-48_walk_v1_resume_shot/model_1000.pt
```

然后用 Python 读取 ONNX（`onnx` 已随环境安装）：

```bash
.venv/bin/python -I - <<'PY'
import onnx
m = onnx.load("../learning/labs/stage6_export/walk_from_model_1000.onnx")
print([(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print([(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])
print(sorted(kv.key for kv in m.metadata_props))
meta = {kv.key: kv.value for kv in m.metadata_props}
print("checkpoint=", meta.get("checkpoint"), "sha=", meta.get("checkpoint_sha256"))
print("has policy_joint_reference=", "policy_joint_reference" in meta)
print("default_joint_pos=", meta.get("default_joint_pos"))
PY
```

**要求回答**：

1. 输出文件 SHA-256 是多少？`checkpoint_sha256` 是否等于 `model_1000.pt` 的 `sha256sum`？`task_id`、`checkpoint` 是否正确？
2. 输入/输出形状是否为 `[1,61]`/`[1,14]`？`collision_profile`、`action_scale` 是什么？
3. 该导出文件是否包含 `policy_joint_reference`？`default_joint_pos` 是几位小数？与出厂 `model/velocity.onnx` 相比缺少或舍入了什么？最大舍入误差约多少 rad？
4. 为什么不能通过手工修改 ONNX 元数据或手工把 `.pt` 转 ONNX 来“修复”？如果之后要用于真机，还需要核对哪个运行时加载器要求？（写出 `[VERIFY]` 项）

**提示/参考答案方向**：若使用同一 checkpoint 和同一 `--checkpoint-file` 字符串（且环境/库版本相同），导出结果应与 6.6.7 的 `ed14…` 一致；若改变了路径字符串或环境版本，`run_path` 或 ONNX 字节会变化，此时重点核对 `checkpoint_sha256` 和结构字段。`policy_joint_reference` 缺失、`default_joint_pos` 3 位小数是 `run_export` 与 `runner.save` 的代码路径差异；最大误差约 `4.4e-4 rad`；部署前需核对第 10 章 robotd 加载器（标记 `[VERIFY]`）。

## 6.11 自测题

1. **一次训练 run 目录里通常有哪些文件/子目录？分别由哪段代码产生，哪些是复现证据、哪些是可执行产物？**
2. **为什么 `params/env.yaml` 和 `params/agent.yaml` 不能修改来改变训练行为？它们与 TensorBoard 的 `Curriculum/*` 有什么区别？**
3. **短跑 5 轮和正式 10000 轮时，`--env.scene.num-envs` 省略会发生什么？为什么官方教程特别提醒 `train` 的自动 sizing 不生效？**
4. **从 `model_999.pt` 普通续训，设 `--agent.max-iterations 10000`，循环从哪个 `it` 开始、到哪个 `it` 结束？最终保存哪个文件？如果想在 `it=9999` 结束，应该设多少？**
5. **普通续训和 `MICRODUCK_WARM_START=1` 热启动分别保留和重置了哪些状态？如何从日志确认热启动生效？**
6. **`.pt` 与 `.onnx` 各包含什么？为什么 `.onnx` 不能续训？为什么不能手工把 `.pt` 转换成 ONNX？**
7. **训练保存时的自动导出文件叫什么名字？如果保存了 `model_0.pt` 和 `model_4.pt`，同名 `.onnx` 最终对应哪个 checkpoint？如何保留某一轮单独的 ONNX？**
8. **`scripts/export.py` 的显式导出比训练自动导出多写了哪些元数据？本机实测它缺少/舍入了什么？你会如何校验一个 ONNX 是否规范？**
9. **`Episode_Termination/*` 的统计口径是什么？为什么短跑 `fell_over=8.41667` 不能读成“8.4% 摔倒”？**
10. **TensorBoard 和 viser 各自读什么、写不写训练目录、是否能同时开？如果正式训练 4096 环境时想观察策略动作，官方建议注意什么？**

### 参考答案（要点版）

1. `params/env.yaml`、`params/agent.yaml`（`train.py:162-163` 在 runner 构造前 dump，复现证据）；`git/<repo>.diff`（`Logger._store_code_state` 写入，代码状态证据）；`events.out.tfevents.*`（SummaryWriter/logger 写，训练曲线证据）；`model_*.pt`（`OnPolicyRunner.save`/`WonderduckOnPolicyRunner.save`，可执行训练存档）；`<run_dir>.onnx`（每次 save 自动导出，可执行推理产物）。其中 `.pt`/`.onnx` 可执行，YAML/diff/events 是审计与复现证据。
2. 它们是启动前的输出快照，训练读取的是内存中的 `env_cfg/agent_cfg` 由任务工厂+CLI 构造；改 YAML 不会被读取。`Curriculum/*` 是课程函数运行时写入 live manager cfg 后由课程管理器返回的实时值；`env.yaml` 只是初始值，二者在课程开启/推进后会不同（如 `head_pose_bias_weight` 初始 0、后期课程 1/2/3）。
3. 省略 `--env.scene.num-envs` 使用任务默认 `4096`（`make_velocity_config` 中 `1 if play else 4096`），不会按显存自动选择。因为本机安装的 `.venv/bin/train` 来自 mjlab 包（`mjlab.scripts.train:main`），`mjlab_microduck.train_cli` 的 `envs_for_vram` 逻辑没有执行；官方教程 Note 1 也明确说明。显存不足时要显式写较小 `--env.scene.num-envs` 并记录偏差。
4. `WonderduckOnPolicyRunner.load` 非热启动把 `current_learning_iteration = saved["iter"]+1`，从 `model_999.pt` 得到起始 `it=1000`；`learn(10000)` 算 `total_it=1000+10000=11000`，循环 `it=1000..10999`，最终保存 `model_10999.pt`。想在 `it=9999` 结束（循环 1000..9999 共 9000 轮）设 `--agent.max-iterations 9000`。公式：从 `model_k.pt` 到绝对 `it=T` 需 `K = T - k`。
5. 普通续训：保留/恢复权重、critic、优化器、归一化器、`common_step_counter`、`current_learning_iteration = saved.iter+1`（课程继续）。热启动：保留权重、critic、优化器、归一化器，但 Patch 5 把 `common_step_counter=0`、`current_learning_iteration=0`（课程从头）。确认方式：启动日志有 `[mdp] Patch 5: WARM START from ... common_step_counter <旧> → 0, iteration → 0`，控制台第一轮从 `Learning iteration 0/...` 开始；若没有该行则未生效，通常会看到起始轮次/课程接续旧值。
6. `.pt`（`actor_state_dict` 含 actor MLP + obs_normalizer，`critic_state_dict`，`optimizer_state_dict`，`iter`，`infos` 含 `joint_contract`、`action_limit_origin_step`、`env_state.common_step_counter`）。`.onnx` 只有 `actor(normalizer(obs))` 推理图（输入 obs、输出 actions）及元数据，没有 critic/优化器/课程计数，所以不能续训。`obs_normalization=true` 必须把归一化器烘焙进导出图；手工转换很容易漏掉或改错关节顺序/动作缩放/标定/元数据，且仿真 play 会自动套归一化掩盖错误，必须用 `scripts/export.py` 或 runner 自动导出。
7. 自动导出文件名为 `<run_dir>/<run_dir>.onnx`（`MjlabOnPolicyRunner._get_export_paths` 以 run 目录名命名）；每次 save 都写同一路径覆盖，所以短跑最终 `.onnx` 对应最后一次保存 `model_4.pt`。要保留某一轮单独 ONNX，用 `scripts/export.py <TASK> --checkpoint-file .../model_N.pt --onnx-file <新文件名>`。
8. 显式导出多写 `task_id`、`checkpoint`、`checkpoint_sha256`、`export_commit`、`export_dirty`，并将 `run_path` 设为 checkpoint 路径（自动导出为 `local`）；本机实测显式导出使用 `get_base_metadata`，没有 `policy_joint_reference`，且 `default_joint_pos` 被格式化为 3 位小数（与自动导出/出厂文件的 9 位有效数字和 `policy_joint_reference` 不同）。校验：退出码/大小/SHA-256、输入 `[1,61]` 输出 `[1,14]`、opset/producer、`joint_names` 14 个顺序、`action_scale=1.0`、`command_names`/`observation_names`、`collision_profile`、`actuator_calibration` JSON 的 sha/delay/firmware/q_offset_applied、`checkpoint_sha256` 等于 `.pt` 的 `sha256sum`、`task_id`/`run_path` 正确；部署前再核对运行时对元数据字段/精度的要求。
9. `TerminationManager.reset(env_ids)` 对每个终止项返回本次 reset 的 `env_ids` 中该项 `_term_dones` 为真的环境个数（`count_nonzero`）；logger 把 rollout 24 步的该值拼接取平均，写入 `Episode_Termination/*`。它不是“摔倒回合数/总回合数”的百分比，也不是除以 `num_envs` 的比例，所以 8.41667 是 256 环境下平均每控制步因 `fell_over` 重置的环境计数，不能读成 8.4%。
10. TensorBoard 只读 `logs/rsl_rl` 下的 events 文件，不写训练目录，训练中可随时开关；viser 通过 `play` 加载指定 `.pt`，开单环境仿真，默认不写训练目录（除非 `--video`），会额外占用一份显存。两者可同时开（端口 6006/8080 独立），但官方建议 4096 正式训练进行中先不要开 viser（显存冲突），可等存档点/停训后看，或另机查看；TensorBoard 可以同时开；退出 viser 用终端 Ctrl+C，只关网页无效。

## 6.12 阶段总结

### 已掌握（通过本章应能做到）

- 按官方教程顺序复述/执行：环境检查 → 短跑试跑（256×5，四判据）→ 正式训练命令（4096×10000，`--agent.run-name`、`tee`）→ TensorBoard 监控 → 中断续训/热启动 → `scripts/export.py` 导出 ONNX；知道哪些已经在本机验证、哪些尚未执行。
- 说出一个 run 目录的全部产物及生成代码：`params/*.yaml`、`git/*.diff`、`events.out.tfevents.*`、`model_*.pt`、自动 `.onnx`；能用 SHA-256 建立基线清单。
- 准确解释 `model_N.pt` 的 0 基索引、`common_step_counter=(iter+1)×24`（fresh 连续计数时）、`save_interval=250`、`--agent.max-iterations` 在续训时表示新增轮数，以及普通续训/热启动的状态差异；会做终点换算。
- 会启动 TensorBoard 并按前缀读主要指标；理解 `Episode_Reward`/`Mean reward`/`Episode_Termination` 的真实口径；知道短跑 `Mean reward` 为负、自适应学习率快速下降不能直接判失败。
- 会用 `play --viewer viser` 加载 checkpoint 做本地回放，知道它与 TensorBoard 的分工、端口和显存注意点；知道本章不涉及真机部署。
- 会用 `scripts/export.py` 导出并校验 ONNX 的输入/输出形状、opset、关节顺序、动作缩放、标定和来源元数据；理解归一化器必须烘焙；知道自动导出与显式导出在文件名、覆盖行为和元数据上的实际差异。

### 仍不确定 / 待验证

- `[VERIFY]` 本机 RTX A4000 16 GiB 上正式训练（4096 环境 / 10000 轮）的实际显存峰值、每轮耗时、是否 OOM、总时长（官方教程估算 10–12 小时未在本机复测）。
- `[VERIFY]` 正式训练 10000 轮的实际学习曲线、课程推进和收敛行为（本轮未启动正式长训）。
- `[VERIFY]` 本机未实际启动 viser；默认端口 8080、首次启动耗时、页面功能需按练习 6.2 实测确认；viser 端口覆盖参数名需查 `play --help`/viser 文档。
- `[VERIFY]` `scripts/export.py` 导出的 ONNX 缺少 `policy_joint_reference` 且 `default_joint_pos` 为 3 位小数，对 `scripts/infer_policy.py`（有 fallback）以外的 `robotd`/真机加载器是否完全兼容、是否影响 HOME/动作参考精度，需要第 10–11 章核对运行时加载器和测试；README/tutorial 默认推荐此导出路径，但元数据差异是实测事实。
- `[VERIFY]` `play=True` 与 `play=False` 配置在观测/动作契约上是否完全一致（本章依据源码假设关键契约一致；第 7 章进一步核对）。
- `[VERIFY]` 短跑事件 92 个 scalar tag 与官方教程所称约 98 条不同（版本/配置差异，需以实际事件文件为准）。
- `[VERIFY]` `Episode_Termination/*` 的新确认口径（reset 时计数在 24 步上平均）应在后续自建评估脚本中按同样定义复核，避免与百分比混淆。
- `[VERIFY]` `--agent.run-name` 复用/旧基线目录在正式训练中的组织方式：官方 2026-11-25 `walk_v1` 目录已存在，实际复现建议使用新名字；不要删除或覆盖旧基线。
- `[VERIFY]` 其他任务（StandUp/SitStand/GroundPick/BallKick/VelStand）的正式训练规模和导出元数据差异属于后续阶段，本章只覆盖 `Mjlab-Velocity-Flat-Wonderduck`。

### 下一章依赖什么

第 7 章「仿真推理与基线评估：play/infer_policy 与控制循环」将依赖本章：
- 本章的 `.pt`/`.onnx` 产物、ONNX 输入 `[1,61]`/输出 `[1,14]` 与元数据契约，是第 7 章回放和推理的前提；
- 本章说明 `play` 与 `infer_policy.py` 的区别（`.pt`/viser vs `.onnx`/CPU MuJoCo），第 7 章将展开 6 个出厂 ONNX 的键盘回放、指令空间、策略切换、评估指标和 CSV/录像记录；
- 本章记录的 `scripts/export.py` 元数据差异会在第 7 章 `infer_policy.py` 的元数据读取/回放中进一步验证（但第 7 章仍只做仿真，不进行真机操作）。

请先完成 6.10 的三个练习（至少完成 6.1 只读核对和 6.3 的导出校验；6.2 可按自己的时间安排），并回答 6.11 的 10 道自测题，特别关注第 4、5、6、7、8、9 题。能够放慢速度复述“`.pt` 与 `.onnx` 的区别 → 保存/自动导出 → 续训/max-iterations 换算 → 热启动计数器重置 → TensorBoard 指标口径 → 显式导出与元数据校验”这条链路后，再进入第 7 章。
