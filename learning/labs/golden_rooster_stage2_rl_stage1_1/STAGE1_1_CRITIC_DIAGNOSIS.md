# STAGE1_1_CRITIC_DIAGNOSIS

日期：2026-12-31  
Stage：Stage 1.1（Iteration 13 Critic 梯度异常离线诊断；**无 PPO optimizer update、无物理仿真、无训练/恢复、未修改任何参数/代码/阈值**）  
证据目录：`analysis/stage1_1_diagnosis.json`、`STAGE1_1_PHASE_DISTRIBUTION.csv`、`STAGE1_1_RETURN_VALUE_DISTRIBUTION.csv`、`STAGE1_1_MINIBATCH_GRADIENTS.csv`、`STAGE1_1_REWARD_DISTRIBUTION.csv`  
只读输入：Stage1 run `stage1_64env_250it_seed2001_20261231_115110`（`summary.json`, `STOP_REASON.json`, `training_metrics.csv`, `reward_components.csv`, `logs/metrics_step.csv`, `telemetry/*`）、`checkpoints/model_0.pt`、Gate4.2C `model_5.pt`、冻结 Gate4.1 `reward_v1.py`/`ppo_telemetry.py`、rsl_rl 5.0.1 源码。

> 证据分级：**A** 已由现有真实数据/代码/只读测试证明；**B** 有数据支持但尚未完全证明的假设；**C** 当前数据缺失/无法判断；**D** 建议的后续实验/工程改动（未批准、未执行）。  
> **关键数据缺口**：Stage1 未保存 iter13 rollout storage（逐 transition obs/action/value/return/advantage/done）、per-minibatch/epoch 指标序列、per-phase 逐 env 观测/回报分布；iter13 也未保存 checkpoint（仅 `model_0.pt`）。因此凡要求这些精确数值的问题，本报告明确给 `UNAVAILABLE`，不伪造。

## 1. Iteration 13 实际数据一览（A）

| 指标 | Iter12 | Iter13 | 变化 |
|---|---:|---:|---:|
| `value_loss_mean` | 3.500264 | **1292.511932** | ×369.3 |
| `value_loss_last_minibatch` | 3.231558 | **1282.435791** | — |
| `critic_grad_norm_preclip`（max across 20 minibatches） | 23.717269 | **447.770403** | ×18.88 |
| `critic_grad_norm_preclip_mean`（20 minibatch 均值） | 5.552047 | **65.041421** | ×11.71 |
| `critic_grad_norm_postclip` max / mean | 1.000000 / 0.635699 | 1.000000 / 0.505368 | clip生效 |
| `actor_grad_norm_preclip` max / mean | 2.910178 / 2.366392 | 2.242024 / 1.934069 | 正常 |
| `actor_grad_norm_postclip` max / mean | 1.000000 / 1.000000 | 1.000000 / 1.000000 | 正常 |
| `approx_kl_min/mean/max` | 3.81e-6 / 0.011225 / 0.035688 | 1.19e-6 / 0.012011 / 0.072848 | mean靠近desired0.01，未达hard |
| `value_loss_ema` / rolling20 median | 2.5836 / 1.4023 | 131.5765 / 1.6928 | EMA骤升 |
| `policy_std_mean` / min / max | 0.30308 / 0.28958 / 0.31279 | 0.30368 / 0.29267 / 0.31346 | 稳定 |
| `entropy_mean` | 3.14690 | 3.16144 | 稳定 |
| `explained_variance` | -0.00262 | -0.00312 | 接近0（价值预测解释度差） |
| `learning_rate_start → end` | 1e-5 → 5.0625e-5 | **5.0625e-5 → 2.562890625e-4** | adaptive |
| `reward_total_mean`（全 rollout） | -0.217346 | **+3.638967** | +3.8563 |
| `b_hold_env_steps` | 0 | **1408 / 1536（91.67%）** | 首次 B_hold |
| `episodes_completed` / timeout / safety | 0 / 0 / 0 | 0 / 0 / 0 | 无 episode 完成/reset |
| `actor/critic_obs_normalizer` count | 18432 / 18432 | 19968 / 19968 (=13×1536) | 正常 |
| normalizer numeric anomaly | 0 / 0 | 0 / 0 | 无 NaN/Inf |
| hard-stop | none | **`grad_norm_preclip_hard`** | critic>100 |

- 全部 loss/梯度/KL/reward/normalizer 有限；无 NaN/Inf/OOM/参数非有限/safety termination。`STOP_REASON.json`：hard_stop=true, completed_iterations=13, ppo_update_calls=13, optimizer_step_calls=260。

## 2. 逐问题回答（A/B/C；所有数值来自实际日志/CSV 或只读分析）

### Q1. value loss 从 Iter12 3.50 上升至 Iter13 1292.51 的具体原因？
- **A（实际数据证明的事实）**：
  1. Iter1–12 训练 rollout 从未进入 B_hold（`b_hold_env_steps=0`；global steps1–288 均处于 init/A_transfer/A_hold/B_transfer）。Iter12 `reward_total_mean=-0.2173`。
  2. Iter13 覆盖 global steps289–312：仅前2步为 B_transfer（step289–290，128 env-steps），后22步为 B_hold（step291–312，**1408 env-steps，占本轮1536样本的91.667%**）；无 episode 完成/reset/timeout/safety。
  3. Reward 在 B_transfer→B_hold 边界 **step290 → step291**：`reward_total_mean -0.270371 → +4.893062`（+5.163433）；`reward_load_mean 0 → +2.872127`；`reward_support_com_mean 0 → +2.317190`。Iter13 B_hold 22步 env-mean total：mean **3.994149**、std0.619401、min3.173469、max4.893062。
  4. 同一 iteration 的 critic `value_loss_mean=1292.5119`、critic pre-clip grad max/mean=447.770/65.041，而 actor grad/KL/policy std/entropy 均正常；reward 生成、contact gate、normalizer 均无非法/非有限。
  5. 从实际 step-mean reward 计算的**reward-only 折扣和 proxy**（gamma0.995，不是实际per-env GAE return target）：B_hold 步骤 mean **40.86**（range3.21–83.80），全iter mean44.36；相比之下 iter1–12 的 reward 均值约 -0.5..+0.01。Value loss 1292.51 对应 RMSE≈35.95；与首次遇到几十量级正折扣 reward 时的 value预测失配量级一致。
- **B（有强证据支持的根因假设）**：Critic 在 iter1–12 只见过近似负/近零 reward 分布（value 预测/目标小）；iter13 首次 encounter B_hold（91.67%样本）产生 +4/step 的持续正奖励，GAE return targets 量级突然抬升到数十（proxy 40.86），critic 预测仍接近早段尺度，导致平方误差 `(return-value)^2` 骤增到数百~1292、critic pre-clip梯度骤增到447.77并触发 Gate4 临时 hard-stop。B_hold 的 load + support 两个大正项同时出现（mean load2.621 + support2.312，合计4.93，扣减其他负项后 total3.994）进一步放大 reward 阶跃；load 与 support 在22个 B_hold step均值上的 Pearson r=**0.99771**（高度同向，见 Q/Reward 审计）。
- **C（无法从现有数据证明的细节）**：实际 per-env return target、critic value prediction、GAE advantage 未保存，无法给出精确 return/value 数值分布、MSE 分解或逐 minibatch 归因；不能把“reward jump”升级为已逐样本证明的唯一根因。需未来保存 storage dump 才能证明。

### Q2. Critic gradient norm 是全部 minibatch 共同上升，还是少数 minibatch 引起？
- **A**：TelemetryPPO 记录了 20 个 minibatch 的 max 与 mean：
  - Iter13 critic pre-clip grad：**max=447.7704**、**mean=65.0414**（20 minibatch 总和=1300.8284）。若仅一个 minibatch=447.77，其余19个均0，则 mean最多=22.39；实际 mean=65.04，说明**不是单一 minibatch 异常**，平均每个 minibatch 量级44.9（其余19个总和至少853.06，若max仅出现一次；若max出现多次则其余更小但仍显著）。
  - 对比 Iter12：max=23.717、mean=5.552（前者/后者比例约4.3×）；Iter13 max/mean比例约6.9×；整体20个minibatch均明显抬升。
  - Actor pre-clip grad max/mean=2.242/1.934，保持正常。
- **C**：精确的20个minibatch各自梯度序列、均值/中位数/min 未持久化，无法给出每个minibatch列表或“几个”精确计数。
- 输出：`STAGE1_1_MINIBATCH_GRADIENTS.csv`：含 iter1–13 实际 iteration aggregate（max/mean/last）和 iter13 的20行显式 `UNAVAILABLE_PER_MINIBATCH_NOT_LOGGED`。

### Q3. 哪个 minibatch 首次出现异常？ Q4. 异常发生在 PPO 哪个 epoch？
- **C（当前数据无法判断）**：Stage1 telemetry 只保存 iteration aggregate（max/mean/min/last），未记录每个 minibatch 的 value_loss/grad norm/KL/epoch index；没有 rollout/storage/optimizer-step日志。无法确定首次异常 minibatch 编号或首次 epoch。
- **A（可确定的部分）**：
  - 一个 PPO update 固定 5 epochs × 4 minibatches = **20 minibatches**；stock rsl_rl `mini_batch_generator` 以一次随机 `randperm` 后按 epoch 外循环、minibatch 内循环顺序 yield，因此 **last minibatch 是 epoch5 的第4个 minibatch**。
  - `value_loss_last_minibatch=1282.4358`，几乎等于均值 `1292.5119`（比值99.2%），说明到 **epoch5/minibatch4（最后 minibatch）** 异常仍处于高位，并非只出现在第一个 epoch 早期。
  - Iter12 的 `value_loss_last_minibatch=3.2316`，与 mean3.5003 同量级，正常。
- 因此只能证明异常贯穿到最终 minibatch；首次出现位置未知（C）。

### Q5. 异常是否与 B_hold 样本高度相关？
- **A（强实际数据关联）**：
  - Iter13 **91.667%** 样本是 B_hold（1408/1536 env-steps）；Iter12及以前 B_hold=0 时 value_loss 0.015–13.8、critic pre-clip grad max0.46–35.46（从未>100）；**首次 B_hold 样本出现（iter13）即出现** value_loss1292.51、critic pre-clip grad447.77；时间上完全同步。
  - Step 290(B_transfer)→291(B_hold) reward_total_env_mean -0.2704→4.8931，B_hold 22步 reward 始终3.173–4.893；早期 B_transfer 2步 -0.2657/-0.2704。
- **C（不能精确证明每一项相关性）**：minibatch 是 shuffle 混合样本，未保存每个 minibatch 的 B_hold 比例/逐样本 return/value/advantage；无法计算“B_hold 样本 return 与 value 误差的相关系数”或每个 minibatch 的 B_hold样本含量（按随机混合期望~91.67%，但实际未记录）。因此“与B_hold高度相关”是强时序/样本占比/奖励突变支持假设（B），不是逐样本因果证明。
- 注：没有 B_hold 之后的其他阶段样本（B_return等未到），所以不能比较 B_hold 后阶段。

### Q6. 是否存在异常 return target 或 value prediction？
- **C（数据未保存，无法给出实际值）**：Stage1 未 dump `RolloutStorage`（returns/values/advantages），也没有 iter13 checkpoint，无法读取或重算实际 per-sample GAE return target、critic value prediction、数值分布或极端样本。
- **A（可实际得到的间接数据）**：
  - `value_loss_mean=1292.5119`、`value_loss_last_minibatch=1282.4358`、`explained_variance=-0.00312`（critic value 解释度接近0，说明 return variance 中误差占主导）。
  - 实际 reward-only proxy（24步 step-mean奖励的γ=0.995折扣和，**不是实际per-env return target**）：B_hold mean40.86/std24.28/range3.21–83.80；全部样本44.36±25.97；显示 B_hold reward尺度足以使未适应的 critic target 发生数十量级偏移，和 observed value_loss 一致（B假设），但不能替代实际 return 数据。
  - 未发现任何 NaN/Inf；value loss/预测是否数值极端无法从实际 prediction 分布判断（C）。
- 输出 `STAGE1_1_RETURN_VALUE_DISTRIBUTION.csv` 以实际 reward stats + `UNAVAILABLE_ROLLOUT_STORAGE_NOT_SAVED` 标注所有 return/value/adv 字段，未伪造。
- **B（关于 value clipping）**：config `use_clipped_value_loss=true, clip_param=0.2`；stock PPO 代码确实执行 `value_clipped=batch.values+clamp(values-batch.values,-0.2,0.2)`，`max((values-returns)^2,(value_clipped-returns)^2).mean()`；但未记录 per-minibatch values/returns，无法证明每次 clipping 后的实际梯度路径；代码审计未发现 clipping 被禁用/绕过（A static）；实际 return/value 关系未知（C）。

### Q7. 是否存在异常 advantage？
- **C**：实际 advantages 未保存，无法统计其 mean/std/min/max/极端值；无 NaN/Inf 记录（A: loss/grad/KL finite）。
- **A（代码口径）**：`normalize_advantage_per_mini_batch=false`，所以 stock `PPO.compute_returns` 在 rollout 末尾对全部 `st.advantages` 做全局标准化 `(A-mean)/(std+1e-8)`（mean0/std1）；actor surrogate loss 使用标准化 advantages，critic value loss **不使用 advantage，直接使用 raw returns**。因此 actor loss/grad 正常（-0.0127/2.242）与 critic value loss/梯度极大并不矛盾：critic 的异常可由 raw return target vs value prediction解释；但实际 advantage 分布是否异常无法由现有数据判断。
- GAE 代码用合成数据对拍：const gamma0.995/lam0.95/dones=[0,0,1,0]，stock `PPO.compute_returns` 与手算 GAE returns/advantages 最大差 **4.77e-7**（A）；公式本身未发现实现错误。

### Q8. 是否存在非有限值、极端值或数据归一化异常？
- **A**：
  - 所有 loss/value_loss/actor_loss/entropy/KL/grad/policy_std/reward组件/normalizer/parameter metrics 均 finite；iter13 `safety_termination_count=0`、`timeout_count=0`、无NaN/Inf/OOM；所有reward components finite。
  - **极端值（实际存在）**：value_loss 1292.51（iter12 3.50）、value_loss_last1282.44、critic pre-clip grad max447.77/mean65.04（iter12 23.72/5.55）；这些是真实极端训练数值，但非NaN/Inf。
  - **Normalizer 无异常**：iter13 actor/critic count=19968（=13×64×24）、numeric_anomaly=false；9个phase one-hot normalizer均值总和=1.0000001；未访问4个phase（B_return/A_hold2/A_return/center）std=0被标 `phase_unvisited=1`，不误报；critic两个非phase零std维 `other_contact_count`/`self_collision_found` 是合法恒0（无接触/无自碰撞）；其他非phase最小std：actor 0.011996（joint_pos_rel_neck_pitch）、critic 0.0001219（foot_min_z_left）等，均有限且非零异常；normalizer统计来自累积样本，phase one-hot均值对应env.step后的下一控制步obs（B_hold fraction 0.073718≈23×64/19968；reward/step phase样本为1408=22×64，两者口径不同但一致，不混用）。
  - Reward/phase normalizer/phase样本统计已分开列于 `STAGE1_1_PHASE_DISTRIBUTION.csv`；raw per-phase observation mean/std 未持久化（C）。

## 3. 按 Phase 的 Iteration13 PPO/数据统计（B/C）

### 3.1 实际覆盖的阶段与样本数（A）
- B_transfer：global steps289–290，**2步×64=128 env-steps（8.333%）**。
- B_hold：global steps291–312，**22步×64=1408 env-steps（91.667%）**。
- init/A_transfer/A_hold/B_return/A_hold2/A_return/center：iter13样本数 **0**（在更早iter曾出现但不属于iter13 rollout）。
- 映射过程验证无reset：iter1–13所有 step logs 的 `episode_length_mean == global_step`（1..312）、safety=0、timeout=0；因此 phase 由全局step确定的映射精确成立。

### 3.2 Phase 关键统计（A；step-level 64-env mean，不是per-env样本分布）

| phase | env-steps | total mean±std (min/max) | load mean | rolling10 mean | peak_single mean | support_com mean | posture mean | slip mean | contact gate | terminal bonus |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B_transfer | 128 | -0.268±0.0023 (-0.270/-0.266) | 0.0 | 0.0 | -0.00576 | 0.0 | -0.03929 | -0.14888 | 128/128 | 0 |
| B_hold | 1408 | **3.994±0.619 (3.173/4.893)** | **2.621** | **-0.591** | **-0.0734** | **2.312** | -0.00801 | -0.19389 | 1408/1408 | 0 |

- 完整11组件/相位统计（含 angvel/soft_margin/torque_sat/residual_smooth/return/contact gate/slot_valid）见 `STAGE1_1_PHASE_DISTRIBUTION.csv` 与 `STAGE1_1_REWARD_DISTRIBUTION.csv`。
- **无法从现有数据给出的字段（C）**：per-phase raw observation mean/std（未记录 obs 行）、per-phase return target/value prediction/advantage mean/std/min/max（未保存 storage）、per-phase value loss/actor/critic grad norm（minibatch 跨phase混合且未记录 phase组成）；CSV 中均明确标 `UNAVAILABLE_*`。normalizer phase one-hot mean/std 已作为 observation-normalization 的间接相位统计列出，并注明其来源是运行累积的下一控制步 obs 而非iter13逐样本raw obs。

## 4. Reward v1 诊断（A/B/C）

- 读取冻结 Gate4.1 `reward_v1.py`（未修改；SHA `95242991…`）与真实 iter13 `logs/metrics_step.csv` / `STAGE1_REWARD_COMPONENTS.csv`。实际统计：
  - **load**：B_transfer 0；B_hold step env-mean 2.409–2.872（mean2.6211，std0.1075）；B_hold 首步 step291=2.8721，随后波动下降至 step312=2.4721。
  - **rolling10**：B_hold 前9步为0（完整10步窗口未形成），step300起出现 -0.9015，随后 -0.929..-1.119（B_hold mean -0.5912）；无padding/前9步0符合实现规则。B_hold 首步 load ~2.87/2.62与 rolling 目标 band [14,16]%一致（reward load<4表示当前load高于16%，rolling负表示10步均值高于16%——这是 B_hold 初次进入时负载仍高、从基线~20%开始下降的早期状态，非非法 reward）。
  - **peak_single**：B_hold step mean -0.0055..-0.1817（mean -0.0734），方向/范围正常；无 >18% 的极端惩罚峰值。
  - **contact gate**：iter13共24步×64=1536 env-steps，`contact_gate_true_count=64/64` 每步，gate true fraction=**1.0**（B_transfer与B_hold均如此）；`slot_valid_count=64/64`、`slot_invalid_count=0`；无悬空/接触丢失/reimpact门控关闭。未被关闭。
  - **slip**：B_hold -0.1555..-0.2298（mean -0.1939），随步数缓慢变负（累计滑移增加），无极端/NaN。
  - **support COM**：B_hold 2.3080–2.3172（mean2.3124）接近上限2.3475（target margin 1mm saturation附近），与 B_transfer 0 形成相位门控；**与 load step-means 的 Pearson r=0.99771**（B_hold 22步）：两者同向变化，都是“右足卸载/左足支撑增加”的正向 shaping，存在重复正向激励/量级叠加风险（B）。
  - **posture**：B_hold mean -0.0080（B_hold参考匹配好）；B_transfer mean -0.0393；尺度远小于load/support。
  - **angular velocity / residual smoothness / soft_margin**：B_hold mean angvel -8.65e-6、residual_smooth -0.01871、soft_margin -0.05415、torque_sat 0；均有限、量级小。
  - **terminal bonus**：**未触发（A）**：iter13 episode_step 289–312<780，timeout=0、safety=0、`episodes_completed=0`，未进入A_return/center，`reward_return_mean=0` 全部步，terminal bonus不可能发放；无错误触发。
  - **非法/极端奖励**：未发现 NaN/Inf/超界/负号错位；reward 合计在 B_hold 3.17–4.89、B_transfer -0.27，数值可解释；contact gate/terminal均正常。
- **不连续跳变（A）**：step290→291 全组件变化：total -0.2704→+4.8931（+5.1634）、load 0→2.8721、support 0→2.3172、posture -0.0393→-0.0086、slip -0.1512→-0.1555、peak_single -0.0055→-0.0574；这是首次进入 B_hold 的相位门控导致的正常 reward 阶跃，但幅度极大（占新 total 的4.9/5.16），恰好与 critic value loss/梯度异常同步（A/B）。
- **结论（Reward v1 尺度问题）**：未发现 Reward v1 实现错误、非法奖励、contact gate失效、terminal bonus错发；但存在明确的**首次 B_hold reward 尺度阶跃 + load/support 双正向高相关叠加**（A/B），是 Critic 首次遇到大正 return 分布的最可能直接外部诱因之一；不能据此擅自修改 Reward v1。

## 5. GAE / Return Target / Timeout / Auto-reset 审计（A/B/C）

1. **配置**（A）：gamma=0.995，lam=0.95，normalize_advantage_per_mini_batch=false，use_clipped_value_loss=true，clip_param=0.2，max_grad_norm=1.0；Stock rsl_rl5.0.1 `compute_returns`（经mjlab Patch 2仅额外 nan_to_num advantages/returns）。
2. **公式/对拍（A）**：stock `compute_returns` 对 synthetic 4-step storage（含 done 于 t=2、last bootstrap1.5、gamma/lam）与手算 GAE returns/advantages 最大绝对差 **4.77e-7**，公式实现正确；`next_is_not_terminal=0` 在 done 步正确截断 advantage/next_value；rollout 最后一步用当前 critic(obs_last) bootstrap。
3. **timeout bootstrap（A/C）**：stock `PPO.process_env_step` 在 extras 有 `time_outs` 时把 `gamma * transition.values * time_outs` 加到 reward（transition.values=V(s_t)），同时该步 done=1 使下一步 `next_is_not_terminal=0`。这是 stock rsl_rl5.0.1 的实际代码约定；本审计指出其使用 V(s_t) 而非严格 V(s_{t+1}) 的一个未来潜在语义风险（C），但 **Stage1 iter1–13 的 timeout_count=0、episode_step≤312<780、safety=0、auto-reset 从未触发**，因此该路径与 Iteration13 异常无关（A）。
4. **terminated vs truncated / auto-reset**（A）：Stage1 iter1–13 所有步 `terminated=0`、`timeout=0`、`completed_episodes=0`、`episode_length_mean==global_step`（max312）；无 auto-reset、无 done/terminal 造成的 return 截断或状态重置；phase transition 仅由固定 schedule step_idx 递增（step291进入B_hold），非 reset。
5. **return target 突变（B/C）**：实际 return target 分布未记录（C）；但实际 reward 在 step290→291跳变+5.163、B_hold reward mean3.994持续，gamma0.995下 reward-only折扣和 proxy 从早段负值变为 B_hold mean40.86（范围3.21–83.80），强烈支持“首次B_hold使 return target 量级突变”假设（B）；无法逐步对拍实际storage return target（未保存）。
6. **value clipping（A/C）**：代码确实启用 clipped value loss（max of clipped/unclipped MSE）；实际 per-minibatch values/returns未保存，无法验证 clipping 对每个样本的具体约束效果（C）。
7. **advantage（A/C）**：全局 advantage 标准化实现正确；实际 advantage 未记录，无法给分布数值；actor loss/grad正常与critic异常并存符合critic直接用raw returns的逻辑（A/B）。

## 6. A/B/C/D 根因分类

### A. 已由数据证明的原因/事实
- Stage1 iter13 首次进入 B_hold（1408/1536 env-steps=91.67%），此前iter1–12无B_hold；step290→291 reward_total env-mean -0.2704→+4.8931（+5.1634），B_hold total mean3.9941、load2.6211、support2.3124（load-support Pearson r=0.99771）。
- Iter13 value_loss 3.5003→1292.5119（last minibatch1282.4358），critic pre-clip grad max23.7173→447.7704、mean5.5520→65.0414；actor pre-clip grad normal2.2420/1.9341；KL mean0.01201/max0.07285；policy std0.3037；entropy3.1614；EV -0.00312。
- 无NaN/Inf/OOM/参数非有限/safety termination；normalizer count19968、numeric anomaly0、phase one-hot mean sum1.0000001、未访问phase std0被正确分类；contact gate全true、slot_valid全true、terminal bonus未触发；reward全有限且公式符合冻结Reward v1。
- 20 minibatches中critic grad mean65.04/max447.77，说明异常不是单一minibatch；last minibatch value_loss1282.44说明异常持续到epoch5/minibatch4；actor正常。
- GAE公式合成对拍通过（4.77e-7）；iter1–13无timeout/safety/auto-reset，phase transition为schedule推进；adaptive LR公式与stock一致（mean KL、阈值0.02/0.005、上下界1e-5/1e-2、每minibatch backward前更新）；iter13 LR start5.0625e-5→end2.562890625e-4；checkpoint缺少显式adaptive LR scalar，Gate4.2C model5只读加载后optimizer lr1.7086e-4 vs alg.learning_rate3e-4（A，未来恢复缺口）；model0 lr=3e-4一致。
- Stage1 未保存 rollout storage/per-minibatch序列/per-phase raw obs；hard stop时没有model13 checkpoint（仅model0）；无独立eval（首次在50）；这是实际证据缺口（A）。

### B. 有证据支持但尚未完全证明的假设
- **Iter13 critic梯度 hard-stop 的主因是首次 B_hold 的大正 reward 导致的 critic value-target 分布突变/价值函数失配**（reward scale jump + load/support双正项叠加；value loss/RMSE大幅上升、critic-only梯度、最后minibatch仍高）；没有实际 returns/values/advantages 与 per-minibatch 数据，不能把它叙述为已逐样本证明的因果链。
- Load 与 Support 在 B_hold 高度同向（r0.9977）构成重复正向激励，放大了首个B_hold reward阶跃（约4.9/step正项前）；是否对长期学习有害需未来实验。
- Adaptive LR 在 iter13 从5.06e-5升到2.56e-4可能通过更新步长间接影响critic，但pre-clip gradient峰值主要由value loss/return mismatch产生；LR不是直接因子（B/C）。
- 若未来从adaptive调整过的checkpoint续训，stock load不恢复PPO.learning_rate scalar，可能回到config初始lr（B：只读model5探针直接显示；C：未真实续训验证）。

### C. 当前数据无法判断的事项
- Iter13第一个异常minibatch编号/第几个epoch；per-minibatch critic/actor grad/value loss/phase组成/KL/learning_rate序列。
- Iter13实际 per-env return target / value prediction / advantage 的mean/std/min/max/极端样本；value clipping具体作用；B_hold sample与value误差的逐样本相关性。
- Per-phase raw observation mean/std、per-phase value loss/grad（minibatch混合phase且未记录）。
- 若调整reward/curriculum/critic warm-up后的学习效果与T15达标；未来timeout bootstrap（V_t vs V_{t+1}）在iter≥33的实际影响。
- 单凭现有数据无法区分“真实critic学习不稳定”与“reward设计尺度+首次phase exploration的合理但过大梯度”的长期意义；只能证明此次是真实数值异常、非NaN/非代码公式错误。

### D. 建议的后续实验/工程改动（未执行、未获批准）
1. **先补诊断可观测性（不改数学）**：未来独立 trainer 每iteration保存 rollout storage dump（至少 per-transition phase/obs summary/reward/value/return/advantage/done）、每minibatch `epoch,minibatch_index,kl_mean,lr_before,lr_after,actor/critic grad pre/post,value_loss,phase样本比例/统计`；hard stop 或每iter保存最后状态checkpoint（新目录、不覆盖）。
2. **修复adaptive LR checkpoint状态**：新trainer/checkpoint显式保存/恢复 `alg.learning_rate`（或加载后从optimizer param_group同步），并做无update恢复回归测试；不要改冻结Stage1/4.2C。
3. **针对首次B_hold critic value-target突变的受控方案（需人工批准）**：在保持Reward v1/PPO超参/原始安全阈值不变的前提下，可评估例如更早/渐进的B_hold覆盖、独立critic warm-up/价值目标缩放或分阶段课程；本阶段不选择、不执行、不声称哪种有效。
4. **首次进入B_hold后的独立监控**：对首入B_hold的value_loss/critic grad设置诊断报警/检查点，区分临时review与hard；不得私自提高hard阈值掩盖hard stop。
5. **GAE/timeout未来审计**：在iter≥33首次出现780-step timeout前，对stock timeout bootstrap（V_t vs V_{t+1}）与auto-reset后的obs/done语义做离线/单元对拍，决定是否保持stock约定或独立修正（需新版本/批准）。

## 7. 最终明确回答（对应任务十）

1. **Iteration 13 为什么触发 hard-stop？**  
   Iter13首次进入B_hold（1408/1536样本=91.67%）；B_hold reward由于load/support等正项使step290→291 total从-0.2704跳到+4.8931、B_hold total mean3.9941；critic value_loss从3.5003跳至1292.5119、critic pre-clip gradient norm最大447.7704（>Gate4临时硬阈值100）且20 minibatch均值65.0414（非单一异常minibatch）；按Stage1停止规则触发 `grad_norm_preclip_hard` 而停止。无NaN/Inf/OOM/safety termination；actor梯度/KL/策略std正常。

2. **是真实 Critic 学习不稳定，还是实现/统计问题？**  
   是**真实的critic value loss/梯度数值异常**（A），不是NaN/Inf或GAE/adaptive-LR核心公式实现错误（A：GAE合成对拍通过、KL/LR公式与stock一致、normalizer无异常）。现有数据支持主因为首次B_hold reward分布突变导致critic target/value失配（B），叠加load/support高相关双重正激励；但由于未保存实际returns/values/advantages及per-minibatch序列，无法完全证明，也不能把缺少记录当作统计错误来轻描淡写（C）。属于“真实critic学习/reward尺度交互不稳定 + 训练遥测覆盖不足”，不是已验证的Reward/GAE/AdaptiveLR代码错误。

3. **是否发现 Reward v1 尺度问题？**  
   未发现Reward v1代码错误、非法奖励、contact gate失效、terminal bonus错发（A）。但发现明确**尺度/相位进入问题**：首次B_hold step reward阶跃+5.1634，B_hold total3.994 vs 此前-0.27；load+support两正项在B_hold高同向（r0.99771），support接近上限2.3475，累计正项~4.9；这是与critic异常同步的主要外部尺度诱因（B）。不修改Reward v1。

4. **是否发现 GAE/timeout/bootstrap 问题？**  
   未发现GAE公式实现错误（合成对拍returns/advantages max diff4.77e-7）；iter1–13 timeout=0、safety=0、auto-reset未触发、无episode完成；phase transition无reset；因此GAE/timeout/bootstrap不是Iteration13异常原因（A）。另记录stock timeout bootstrap使用V(s_t)而非V(s_{t+1})的潜在未来语义风险（C/D），在当前0 timeout下未触发，未来iter≥33需单独审计。

5. **是否发现 Adaptive LR 实现问题？**  
   未发现adaptive LR公式错误：使用minibatch mean KL（非max），阈值0.02→÷1.5（floor1e-5）/0.005→×1.5（cap1e-2），在每minibatch backward/clip/step前更新并立即作用于当前optimizer.step；Iter13 start5.0625e-5→end2.562890625e-4（net +4×1.5，未触界）；per-minibatch LR/触发序列未记录（C）。发现**checkpoint恢复集成缺口**：checkpoint无显式 `alg.learning_rate`/scheduler字段，stock PPO.load后Gate4.2C model5 optimizer lr=1.7086e-4但alg.learning_rate仍3e-4（A，只读探针）；这不是iter13原因（无resume），但未来恢复前必须修复。

6. **当前 model_0.pt 是否适合用于恢复？**  
   `model_0.pt` 结构完整（actor/critic/optimizer/normalizer count0/RNG/iter0/update_counts/probe/config），只读加载probe输出差8.15e-10，optimizer lr=3e-4与config一致，因此**适合作为从初始状态重新开始一次新run的起点（结构上）**；但它只有0次更新，**不能恢复iter13失败状态**（没有model13；Stage1无model50/250），若以相同配置/种子直接重跑预期会重现首次B_hold的同类问题（B/C）。是否重跑/如何调整需人工决定；本阶段未续训。

7. **下一次训练最小需要改变什么？**  
   - 必须先在**新独立trainer/checkpoint/日志代码**中补齐：rollout storage/per-transition return/value/advantage dump、per-minibatch epoch/KL/LR前后/grad/value_loss/phase组成、per-phase raw obs/return统计、hard-stop/每iter checkpoint保存、显式 `alg.learning_rate` 保存/恢复（不改PPO数学）。
   - 在人工批准下，针对首次B_hold critic value-target冲击选择受控方案（例如分阶段B_hold覆盖/受控value warm-up；具体方案需另行设计/审计批准），并在启动前验证不改变Reward v1/PPO超参/安全阈值/21 checks；不要通过放宽hard阈值来“修复”。
   - 最小必要不是修改Reward v1/GAE/adaptive公式（当前未发现其实现错误），而是补齐可观测性+checkpoint状态+受控处理首次B_hold value分布突变；若未来从模型续训，先修adaptive LR scalar恢复。

8. **哪些设置必须保持不变？**  
   冻结adj6 controller、target减缩/trimmed目标、feedforward、BAM标定 `wonderduck.json`；原始21 checks与所有安全终止阈值；Reward v1实现与权重（未获新批准不改）；PPO超参：gamma0.995、lam0.95、clip0.2、entropy0.01、value_loss_coef1.0/use_clipped_value_loss、epochs5/minibatches4、adaptive schedule/desired_kl0.01/learning_rate起点、max_grad_norm1.0、Adam；observation合同actor59D/critic78D、action14D、residual scale0.01rad、action clip1.0、冻结注入位置；训练/评估seed隔离（train seed2001、eval0/1/2）、env数64与授权预算；Gate4临时hard-stop阈值在所有未来训练中未经批准不得修改，且不得降低官方安全标准；历史run/checkpoint/eval全部保留不覆盖。

## 8. 数据与产物说明

- 本报告所有数值来自 `STAGE1_1_PHASE_DISTRIBUTION.csv`、`STAGE1_1_RETURN_VALUE_DISTRIBUTION.csv`、`STAGE1_1_MINIBATCH_GRADIENTS.csv`、`STAGE1_1_REWARD_DISTRIBUTION.csv` 与 `analysis/stage1_1_diagnosis.json`；未执行 PPO optimizer update、无仿真 rollout、无训练/恢复、无参数修改。
- 缺失 per-minibatch/return/value/adv/per-phase raw obs 的相关字段在 CSV 中明确标 `UNAVAILABLE_...`；任何 `B` 假设均未写成已验证事实。
