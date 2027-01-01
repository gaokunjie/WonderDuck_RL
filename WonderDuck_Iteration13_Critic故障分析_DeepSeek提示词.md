# DeepSeek 任务说明：WonderDuck Stage 1 PPO 训练在 Iteration 13 触发 Critic 梯度硬停止——原始数据审计与根因定位

> **任务目标**：请基于我提供的原始 Run 压缩包和 GitHub 仓库源码，完成一次可复现、可追溯的强化学习训练故障分析。不要只给通用 PPO 建议，也不要先入为主地认定是奖励函数问题。请先核对数据、追踪代码，再提出根因假设和验证实验。

---

## 0. 你的角色与工作原则

你是一名熟悉机器人强化学习、PPO、rsl_rl、MuJoCo/mjlab、价值函数估计和训练稳定性诊断的研究工程师。

请遵守以下原则：

1. **先证据、后结论**：每个重要判断都要指出对应文件、字段、行号或代码函数。没有证据的内容标记为“待验证假设”。
2. **区分事实、推断和建议**：
   - A：原始日志/配置/代码直接证明的事实；
   - B：由多项事实支持的推断；
   - C：尚未验证的假设；
   - D：后续建议或实验设计。
3. 不要把相关性直接写成因果关系。
4. 不要把 `critic_grad_norm_preclip` 和裁剪后的梯度混为一谈。
5. 不要仅凭 reward 均值推断 Return / TD Target 的真实尺度。必须检查 rollout storage、bootstrap、GAE 和 done/timeout 处理。
6. 不要仅凭 `Value Loss` 很大就断定奖励函数错误；要拆分目标值、预测值、误差和网络对参数的敏感性。
7. 不要通过提高 hard-stop 阈值、关闭安全检查或盲目降低学习率来“解决”问题。
8. 先做只读审计。未经明确批准，不要修改冻结资产、历史实验、奖励实现、PPO 超参数或安全阈值，不要启动正式长时间训练。
9. 如果你无法读取某个文件或运行某项检查，请明确说明，不要假装已经检查。
10. 不要补造缺失的指标。需要新增 telemetry 时，请明确指出应在哪个函数、哪个计算节点记录。

---

## 1. 项目与实验身份

GitHub 仓库：

`https://github.com/gaokunjie/WonderDuck_RL`

本次原始 Run 目录：

`learning/labs/golden_rooster_stage2_rl_stage1/runs/stage1_64env_250it_seed2001_20261231_115110`

运行时 Git 信息：

- Branch：`golden-rooster-stage1`
- Commit：`a854558a5d40d8ed293d343445dc80bd51ee295c`
- Python：3.12.16
- PyTorch：2.9.1+cu128
- CUDA：12.8
- rsl_rl：5.0.1
- MuJoCo：3.10.0
- mujoco_warp：3.8.1
- warp_lang：1.12.0

我会同时提供这个 Run 的 ZIP 原始数据。请把 ZIP 中的报告、CSV、JSON、stdout/stderr、telemetry 和 checkpoint 视为本次分析的主要实验依据；仓库源码用于追踪这些数据是如何产生的。

**必须以该 Run 对应的 commit 为准审计源码。** 如果 GitHub 当前 main 分支和该 commit 不同，请不要把当前 main 的代码误当成本次运行代码。请先确认相关文件在该 commit 的版本。

---

## 2. 已确认的实验配置

本次实验是 Stage 1 Residual PPO：

- 并行环境数：64
- 训练 seed：2001
- 计划训练：250 iterations
- 实际完成：13 iterations，随后 hard stop
- 每个环境每个 rollout 的步数：24
- 每轮 rollout 样本总数：64 × 24 = 1536
- Action 维度：14
- Actor observation：59D
- Critic observation：78D
- Actor / Critic 网络：`[512, 256, 128]`
- 激活函数：ELU
- Actor / Critic observation normalization：开启
- residual scale：0.01 rad
- PPO 实现：rsl_rl 5.0.1
- Reward version：`gate41_reward_v1`
- checkpoint/evaluation interval：50 iterations
- 独立 evaluation seeds：0、1、2（本次未到 evaluation interval，因此没有评估结果）

PPO 参数：

```yaml
num_learning_epochs: 5
num_mini_batches: 4
learning_rate: 0.0003
schedule: adaptive
desired_kl: 0.01
gamma: 0.995
lam: 0.95
clip_param: 0.2
entropy_coef: 0.01
value_loss_coef: 1.0
use_clipped_value_loss: true
max_grad_norm: 1.0
normalize_advantage_per_mini_batch: false
optimizer: adam
```

预期每个 iteration 有 5 × 4 = 20 次 optimizer step。本次 13 iterations 共 260 次 optimizer step，与报告一致。

---

## 3. 故障现象与硬停止事实

本次不是训练到 250 iterations，而是在 Iteration 13 触发硬停止：

```json
{
  "hard_stop": true,
  "reasons": ["grad_norm_preclip_hard"],
  "completed_iterations": 13,
  "ppo_update_calls": 13,
  "optimizer_step_calls": 260
}
```

Iteration 13 的关键指标（来自 `STAGE1_TRAINING_METRICS.csv`）：

| 指标 | Iteration 12 | Iteration 13 |
|---|---:|---:|
| Critic grad norm pre-clip（记录的迭代最大值） | 23.717269 | 447.770403 |
| Critic grad norm pre-clip mean | 5.552047 | 65.041421 |
| Critic grad norm post-clip max | 1.0 | 1.0 |
| Critic grad norm post-clip mean | 0.635699 | 0.505368 |
| Value loss mean | 3.500264 | 1292.511932 |
| Value loss last minibatch | 3.231558 | 1282.435791 |
| Reward total mean | -0.217346 | 3.638967 |
| Explained variance | -0.002621 | -0.003121 |
| Approx KL mean | 0.011225 | 0.012011 |
| Approx KL max | 0.035688 | 0.072848 |
| Learning rate | 0.000051 | 0.000256 |
| B_hold env steps in rollout | 0 | 1408 |

Iteration 13：

- Critic pre-clip grad max = **447.7704**
- Critic pre-clip grad mean = **65.0414**
- Critic post-clip grad max ≈ **1.0**
- Critic post-clip grad mean ≈ **0.5054**
- Value loss mean = **1292.5119**
- Explained variance ≈ **-0.00312**
- Actor pre-clip grad max = **2.2420**
- Actor pre-clip grad mean = **1.9341**
- Actor post-clip grad max ≈ **1.0**
- Approx KL mean/max = **0.01201 / 0.07285**
- Policy std mean ≈ **0.3037**
- Safety termination rate = **0**
- 没有记录到 NaN/Inf 或 OOM
- Hard-stop 原因：`grad_norm_preclip_hard`
- Gate4 临时 hard-stop 工程阈值：pre-clip grad norm > 100

请确认 `critic_grad_norm_preclip` 字段究竟是每个 iteration 所有 minibatch 中的最大值、最后一次值，还是其他聚合方式；不要仅凭字段名推测。`critic_grad_norm_preclip_mean` 是单独的均值字段。

**重要**：`max_grad_norm=1.0` 已经执行梯度裁剪。447.77 是裁剪前的记录值，并不意味着优化器直接使用了 447.77 的梯度。安全监控检查的是裁剪前梯度，所以即使裁剪后不超过 1.0，hard-stop 仍会触发。

---

## 4. 最重要的阶段切换线索：Iteration 13 首次出现 B_hold

来自 `STAGE1_TRAINING_METRICS.csv` 和 `STAGE1_REWARD_COMPONENTS.csv`：

- Iteration 1–12：`b_hold_env_steps_this_iter = 0`
- Iteration 13：`b_hold_env_steps_this_iter = 1408`
- 本轮 rollout 总样本数：1536
- B_hold 样本占比：1408 / 1536 ≈ **91.67%**
- 因此 Iteration 13 是训练中首次出现 B_hold，而且本轮大部分样本来自 B_hold。

Iteration 13 的 reward：

| Reward component | Iteration 12 全局均值 | Iteration 13 全局均值 |
|---|---:|---:|
| total | -0.217346 | 3.638967 |
| load | 0 | 2.402668 |
| peak_single | -0.006893 | -0.067732 |
| peak_roll10 | 0 | -0.541946 |
| support_com | 0 | 2.119706 |
| posture | -0.035998 | -0.010620 |
| angvel | -0.000221 | -0.000010 |
| soft_margin | -0.053902 | -0.054149 |
| slip | -0.101956 | -0.190141 |
| torque_sat | 0 | 0 |
| residual_smooth | -0.018376 | -0.018809 |

Iteration 13 的 B_hold 专属奖励均值：

| B_hold reward component | B_hold mean |
|---|---:|
| total | 3.994149 |
| load | 2.621093 |
| peak_single | -0.073365 |
| peak_roll10 | -0.591214 |
| support_com | 2.312406 |
| posture | -0.008014 |
| angvel | -0.000009 |
| soft_margin | -0.054148 |
| slip | -0.193891 |
| torque_sat | 0 |
| residual_smooth | -0.018709 |

从数据看，B_hold 阶段的正向奖励主要来自 `load` 和 `support_com`，二者分别约为 2.62 和 2.31；惩罚项会抵消其中一部分。

**可支持的推断**：Iteration 13 的训练数据分布和奖励分布发生了明显的阶段性变化；这个变化与 Value Loss 和 Critic gradient 的剧烈上升发生在同一 iteration。

**不能直接下的结论**：目前不能只凭这些均值认定“奖励函数是根因”，也不能认定 Return 必然等于某个简单的几何级数。必须从代码和 rollout buffer 中实际恢复 Return、TD target、bootstrap value、GAE、done/timeout mask 和 phase 对应样本。

请重点检查 B_hold 阶段激活的奖励计算，确认：
- `load` 奖励的数学公式、单位、裁剪/归一化、权重、激活条件；
- `support_com` 奖励的数学公式、单位、裁剪/归一化、权重、激活条件；
- 两者是否重复奖励同一物理目标；
- 阶段切换时奖励是否连续；
- 奖励是否是按 physics dt、environment dt 或纯步数累计；
- B_hold 阶段开始前是否有初始化/预热状态。

---

## 5. 逐步遥测中需要检查的现象

文件：`logs/metrics_step.csv`

本轮 B_hold 相关 step 记录从 global_step 291 开始，至 312。`b_hold_env_steps` 在这段期间累计增加，最终总计 1408（22 个 step × 64 env）。

可见的部分数据：

| Global step | single_step_peak | rolling10_peak |
|---:|---:|---:|
| 291 | 25.23 | 0 |
| 292 | 20.70 | 0 |
| 293 | 21.13 | 0 |
| 294 | 21.56 | 0 |
| 295 | 19.78 | 0 |
| 296 | 20.10 | 0 |
| 297 | 22.82 | 0 |
| 298 | 25.32 | 0 |
| 299 | 22.15 | 0 |
| 300 | 30.31 | 19.93 |
| 301 | 22.21 | 19.77 |

需要核实 `rolling10_peak` 前九个 step 为 0 是：
- 有意的窗口预热逻辑；
- buffer 初始化/掩码逻辑；
- 还是 bug。

不能直接认定它一定是 bug。请追踪其 deque/ring buffer 或 rolling window 实现，并检查它是否改变了 B_hold 初期的惩罚。

---

## 6. 训练早期并非完全稳定

在 B_hold 出现之前，Critic 已经有多次 pre-clip gradient review：

| Iteration | Critic pre-clip grad max | Value loss mean | Reward mean |
|---:|---:|---:|---:|
| 1 | 0.4599 | 0.0154 | -0.0293 |
| 2 | 8.0167 | 7.2643 | -0.2914 |
| 3 | 0.5921 | 1.6928 | -0.1645 |
| 4 | 8.8608 | 1.0327 | -0.1074 |
| 5 | 35.3094 | 9.9281 | -0.3138 |
| 6 | 30.0167 | 6.8182 | -0.2727 |
| 7 | 35.4550 | 13.8075 | -0.5067 |
| 8 | 1.9114 | 0.2707 | -0.0650 |
| 9 | 6.6623 | 0.4107 | -0.0988 |
| 10 | 2.2584 | 0.8046 | -0.1103 |
| 11 | 11.1649 | 1.1117 | -0.1281 |
| 12 | 23.7173 | 3.5003 | -0.2173 |
| 13 | 447.7704 | 1292.5119 | 3.6390 |

因此请不要把所有不稳定都归结为 B_hold：
- Iteration 5–7 已经出现过 30–35 的 Critic pre-clip gradient；
- Iteration 11–12 pre-clip gradient 也逐步升高；
- Iteration 13 才发生极端跃升。

请分别分析：
1. 训练前 12 iterations 的基础 Critic 不稳定来源；
2. Iteration 13 阶段切换是否触发/放大了异常；
3. 是否存在两个叠加因素。

---

## 7. Normalizer 与仿真配置风险

### 7.1 Observation Normalizer

本次开启 actor/critic observation normalization。

Iteration 13 telemetry 中：
- Critic non-phase zero-std dimension count = 2
- Critic unvisited phase dimension count = 4
- Critic numeric anomaly flag = 0
- `critic_obs_normalizer_min_std_nonphase` = 0

报告将非 phase 零方差维度列为 review 项，而不是数值异常 hard-stop。未访问 phase 维度为 0 方差可能是因为此前阶段尚未出现。

请追踪：
- normalizer 更新顺序；
- normalize 时是否使用 epsilon；
- running variance 是否存在极小值/零值；
- phase one-hot/phase scalar 的统计策略是否合理；
- B_hold 首次出现时是否有突然变化的归一化输入；
- actor 与 critic 是否共享或独立 normalizer；
- rollout 采样和 PPO update 使用的 normalizer snapshot 是否一致。

不要因为发现零方差就直接认定它导致梯度爆炸；需要证明归一化输出是否被放大或出现异常。

### 7.2 MuJoCo timestep 配置警告

`train_stderr.log` 记录：

```text
timestep: parent has 0.002, child has 0.005, keeping parent value
integrator: parent has 0, child has 3, keeping parent value
```

但 `train_stdout.log` 的环境打印表中显示：
- Physics step-size = 0.005
- Environment step-size = 0.02

这两处记录存在需要核实的差异。

请检查最终编译的 MuJoCo model 的 `model.opt.timestep`，并追踪：
- MjSpec attach 后最终 timestep；
- integrator 最终值；
- decimation；
- env dt；
- reward 计算中使用的 dt；
- phase transition 计时用的是 physics step 还是 env step。

请不要仅凭 warning 就认定 timestep mismatch 导致 Iteration 13 的 Critic 梯度异常。需要说明它是否真的影响了当前运行的物理时间和奖励计算。

---

## 8. 请重点审计的源码路径

请先从该 commit 的运行入口和导入关系出发，确定实际使用的代码文件。以下路径是优先调查目标，不要假设它们一定完整或一定是唯一实现：

1. `learning/labs/golden_rooster_stage2_rl_stage1/`
   - Stage 1 runner、训练入口、配置装载、hard-stop/telemetry 集成。
2. `learning/labs/stage6_stance_left_feasibility/stance_feasibility.py`
   - 阶段状态机、B_hold 切换、状态/观测构造、阶段时间。
3. `learning/labs/golden_rooster_stage2_rl_gate4_2/residual_vec_env_v42.py`
   - residual env、reward/observation 交接、done/timeout、PPO rollout 数据接口。
4. `gate41_reward_v1` 的实际 reward 实现文件。
   - Load、Support COM、Peak Single、Peak Roll10 等奖励的具体数学定义。
5. `rsl_rl` 5.0.1 中 PPO / ActorCritic / storage 实现。
   - 重点追踪 `compute_returns`、GAE、value target、clipped value loss、critic backward、gradient norm 计算和 optimizer step。
6. Normalizer 实现及其保存/更新逻辑。
7. hard-stop 监控实现。
   - 明确 pre-clip grad norm 的采样时点、聚合方式、阈值比较逻辑。

请给出实际调用链，例如：

`run_stage1.sh → train entry → env wrapper → rollout collection → storage.compute_returns → PPO.update → critic loss → backward → grad norm → clip → optimizer.step → hard-stop monitor`

若实际链路不同，请按真实代码修正。

---

## 9. 需要回答的核心技术问题

请逐项回答，不要只给结论：

### A. Return / GAE / Value Target
1. Iteration 13 的 Return Mean/Std/Min/Max/P01/P99 是多少？
2. Iteration 12 与 13 的 Return 分布变化有多大？
3. B_hold 样本的 Return 与非 B_hold 样本是否分开统计？
4. Critic bootstrap value 是否在 phase boundary 正确处理？
5. `done`、`timeout`、truncation、terminal observation 的 mask 是否正确？
6. GAE 是否跨越不应跨越的 episode 或 phase boundary？
7. gamma=0.995、lambda=0.95 与真实 env dt/任务时长是否匹配？
8. Value target 是否被归一化/裁剪？具体在哪里？

### B. Critic 梯度与 Loss
1. 447.77 是哪个 minibatch/epoch 产生的？具体是第几次 optimizer step？
2. 梯度在 iteration 内的时间顺序如何变化？
3. 是否集中在 Critic 的某一层？
4. Value loss 的 1292.51 是 clipped value loss 还是普通 MSE？公式是什么？
5. Critic 的 prediction 和 target 分别是什么尺度？
6. 是否有极少数异常样本主导了 loss/gradient？
7. `max_grad_norm=1.0` 的 clip 是否在正确的位置执行？
8. hard-stop 采集 pre-clip grad norm 的时点是否准确？

### C. Reward / Phase
1. Load 与 Support COM 的实际公式、权重、范围、单位和激活条件是什么？
2. 两个奖励项是否重复计算或存在量纲问题？
3. B_hold 阶段奖励是否从 0 不连续地跳到正值？
4. B_hold 阶段的奖励计算是否正确使用 dt？
5. Peak Roll10 的窗口预热是否符合设计？
6. reward clipping/scaling 是否存在？
7. 该阶段奖励均值约 3.994 是否正常，需结合公式和物理量判断。

### D. Optimizer / Normalizer / Observation
1. Adaptive learning rate 的变化是否由 KL 触发？为什么 Iteration 13 lr=0.000256？
2. Critic observation 的 78 个维度具体是什么？
3. 哪些维度零方差？哪些是 phase 未访问维度？
4. Normalizer 在阶段切换时是否可能放大输入？
5. 是否存在输入极值、NaN/Inf、单位不一致或 observation 顺序错位？
6. Actor 没有同步爆炸而 Critic 爆炸，是否与 Actor/Critic 输入差异有关？

### E. Timestep / Simulation
1. 最终运行的实际 physics timestep 是 0.002 还是 0.005？
2. env dt 和 phase/reward 计时是否一致？
3. 如果有 mismatch，它如何影响 reward、状态分布和 value target？
4. 该问题与 Iteration 13 是否有直接证据关联？

---

## 10. 根因分析：请提出并验证多个竞争假设

至少分析以下假设，不要只选一个：

- H1：B_hold 阶段首次进入造成 state/reward distribution shift，Critic 尚未拟合该阶段。
- H2：Load / Support COM 奖励项的尺度、单位或激活逻辑存在问题。
- H3：Return / GAE / bootstrap / done-timeout mask 在 phase transition 或 episode boundary 处理错误。
- H4：Critic observation normalizer 在新 phase 维度首次出现时产生异常归一化。
- H5：Critic 学习率 / adaptive KL schedule / Adam optimizer 状态放大了梯度异常。
- H6：Critic 网络对少量异常输入或异常 target 过于敏感。
- H7：物理 timestep / env dt / reward dt 不一致。
- H8：Iteration 5–12 已存在基础训练不稳定，B_hold 只是触发器而不是唯一根因。

请为每个假设给出：
- 支持证据；
- 反对证据；
- 缺失证据；
- 可证伪实验；
- 当前置信度（高/中/低，并解释依据）。

最后判断是：
- 单一根因；
- 多因素叠加；
- 或现有数据不足以确定。

---

## 11. 修复方案要求

请不要直接建议把 hard-stop 阈值从 100 调大，也不要关闭梯度检查。

请把修复方案分层：

### Level 0：补充诊断 telemetry
说明应在代码哪个位置增加哪些指标。至少包括：
- 每 minibatch 的 Return/Value target mean/std/min/max/P01/P99；
- Value prediction mean/std/min/max/P01/P99；
- TD error mean/std/max/P99；
- Advantage mean/std/max/P99；
- Critic grad norm pre/post clip；
- 每层 gradient norm；
- minibatch index、epoch index；
- phase label 和 phase-specific sample count；
- observation 各维度的输入范围及 normalized range；
- critic learning rate；
- done/timeout/truncation 计数；
- phase boundary 处 bootstrap mask。

### Level 1：奖励和阶段逻辑修复
只有代码审计确认有问题后才修改：
- 奖励连续性；
- reward scaling；
- load/support_com 量纲；
- rolling window warm-up；
- phase transition 的时间和状态初始化。

### Level 2：Critic/ PPO 稳定性
在数据和实现正确的前提下，再评估：
- Critic learning rate；
- value target normalization；
- PopArt；
- value clipping；
- gradient clipping；
- Critic 网络结构；
- 独立 actor/critic normalizer；
- phase-conditioned value function 或分阶段预训练。

每项修改必须说明理论依据、预期影响和副作用。不要把所有选项一次性全部改掉。

### Level 3：对照实验
至少设计：
- Baseline（保持原实现，仅补 telemetry）；
- 不改变奖励，只处理 phase curriculum/phase exposure 的实验；
- 单独调整 reward scale 的实验；
- 单独调整 critic target/normalization 的实验；
- 必要时单独调整 Critic LR 的实验。

控制 seed、env 数、rollout 长度和其余配置，单变量比较。先小规模短跑，再决定是否申请正式训练。

**任何新实验必须创建全新的 run directory，不得覆盖本次失败 run，不得覆盖冻结资产，不得自动续训。**

---

## 12. 最终交付格式

请输出一份结构化技术报告，包含：

1. Executive Summary：最可能根因和证据等级；
2. 实验身份与数据完整性检查；
3. Iteration 1–13 训练时间线；
4. Iteration 12→13 指标变化表；
5. B_hold 阶段切换和 reward 组件分析；
6. PPO / Critic 代码调用链；
7. Return / GAE / Value Target 数学审计；
8. Critic gradient 和 loss 代码级审计；
9. Reward 和 phase transition 代码审计；
10. Normalizer / Observation / timestep 审计；
11. 竞争假设矩阵；
12. 根因判断及置信度；
13. 分层修复建议；
14. 最小可复现验证实验；
15. 需要我补充的文件或日志清单。

所有关键结论都要附文件名、字段名、代码函数名或行号。最好提供小段代码/公式解释，但不要未经验证就直接给大规模重构补丁。

---

## 13. 必须保留的实验边界

本次 Run 的报告明确指出：
- 只完成 13 / 250 iterations；
- 仅保存 `model_0.pt`，没有最终 checkpoint；
- 第一次独立评估 interval 是 50，因此本次没有独立 evaluation；
- 没有 T15/21 checks 的独立评估结果；
- 训练已因 `grad_norm_preclip_hard` 停止；
- frozen assets 检查前后通过，463 entries 未变化；
- 当前没有授权自动续训或进入 Stage 2。

请不要把本次实验描述为训练成功，也不要声称策略已经学会 B_hold 或达到了任何评估目标。

**最终目标不是让训练“继续跑下去”，而是找出 Critic 在 Iteration 13 为什么产生极端 pre-clip gradient，并设计一个能验证根因、不会破坏既有实验资产的修复方案。**
