# STAGE1_1_ADAPTIVE_LR_AUDIT

日期：2026-12-31  
Stage：Stage 1.1（Iteration 13 Critic 梯度异常离线诊断；**仅读取代码与日志，无 optimizer update/无仿真/无训练**）  
输入：`stage1_64env_250it_seed2001_20261231_115110/STAGE1_TRAINING_METRICS.csv`、`run_meta.json`、`run_dir/config.json`、冻结 Gate4.1 `ppo_telemetry.py`、rsl_rl 5.0.1 `PPO.update` 源码、冻结 Gate4.2C 恢复检查脚本  
结果 JSON：`analysis/stage1_1_diagnosis.json`（`adaptive_lr_table`, `checkpoint_audit`）

> 证据分级：**A** 代码/日志/只读探针证明；**B** 从日志推断的区间；**C** 未记录、无法从现有数据判断；**D** 后续建议但未执行/未批准。  
> 本阶段未修改任何 LR 配置、adaptive 规则、desired_kl、PPO 超参数或阈值。

## 1. 实际恢复/审计到的配置（A）

来自 Stage1 `run_meta.json` 与 `config.json`：

- PPO：rsl_rl 5.0.1，`schedule="adaptive"`，`learning_rate=3.0e-4`（初始），`desired_kl=0.01`，`num_learning_epochs=5`，`num_mini_batches=4`（每 PPO update =20 minibatches），`gamma=0.995`，`lam=0.95`，`clip_param=0.2`，`entropy_coef=0.01`，`value_loss_coef=1.0`，`use_clipped_value_loss=true`，`max_grad_norm=1.0`，`normalize_advantage_per_mini_batch=false`，`optimizer=adam`。
- 入口：Gate4.2C `CountingTelemetryPPO(PT.TelemetryPPO)`；`TelemetryPPO.update` 复制 rsl_rl 5.0.1 `PPO.update` 的非 recurrent/单设备/no-RND/no-symmetry 路径；`COUNTING` 只增加 `ppo_update_calls` 计数，不改变 LR 数学。

## 2. KL 计算口径与 adaptive LR 实现（A，源码行号以 rsl_rl5.0.1 `ppo.py` 为准）

- **KL 定义**：`kl = actor.get_kl_divergence(batch.old_distribution_params, distribution_params)`；对 GaussianDistribution，`kl_divergence` 返回每个样本在 14 个动作维度上的 KL 之和（`sum(dim=-1)`），形状 `(B,)`。
- **adaptive LR 使用 mean KL，不是 max KL**：`kl_mean = torch.mean(kl)`；随后：
  - `if kl_mean > desired_kl * 2.0`（0.02）→ `self.learning_rate = max(1e-5, self.learning_rate / 1.5)`；
  - `elif kl_mean < desired_kl / 2.0 and kl_mean > 0.0`（<0.005 且>0）→ `self.learning_rate = min(1e-2, self.learning_rate * 1.5)`；
  - 否则不变；
  - 然后 `for param_group in optimizer.param_groups: param_group["lr"] = self.learning_rate`。
- `approx_kl_max` 只是 Telemetry 额外记录的元素最大值，不参与 LR 调整。
- **更新位置/时序**：位于每个 minibatch 内：`actor(...) → get_output_log_prob → critic(...) → distribution_params/entropy → [adaptive LR block] → ratio/surrogate/value loss → zero_grad/backward → clip_grad_norm_ → optimizer.step`。
  - 即 **每个 minibatch 最多触发一次 LR 改变**（每 iteration 最多 20 次）；LR 改变发生在该 minibatch 的 backward/clip/optimizer.step **之前**，因此变化后的 LR 用于同一 minibatch 的 optimizer.step；不是 per-epoch 开始/结束一次性调整。
  - 单设备路径（`is_multi_gpu=false`）；无 `kl_mean` 分布式 all-reduce。
- **检查结论（A）**：冻结 Gate4.1 `TelemetryPPO.update` 的 adaptive LR 分支与 stock rsl_rl 5.0.1 源码逐行一致（mean KL、阈值 2×desired_kl / 0.5×desired_kl、下界1e-5、上界1e-2、因子1/1.5或×1.5、param_groups 更新、更新位置在 backward/step 前）；未发现实现公式错误。

## 3. Iteration 1–13 实际 LR 变化（A：start/end 来自真实 telemetry；中间逐 minibatch 序列未记录）

| iter | lr_start | lr_end | end/start | 净 1.5 指数 net | 是否触底 1e-5 | 备注（净变化最少事件数；实际逐minibatch触发次数未记录） |
|---:|---:|---:|---:|---:|---|---|
| 1 | 3.00e-4 | 1.00e-5 | 0.033333 | -8.388（截断到1e-5） | **是** | 至少9次 down 才到 floor；剩余 minibatch 无法从 end 排除 down/up 抵消 |
| 2 | 1.00e-5 | 7.59375e-5 | 7.59375 | +5.0 | 否 | 净+5 up（=1.5^5）；中间 down/up 对不可排除需额外 up |
| 3 | 7.59375e-5 | 7.59375e-5 | 1.0 | 0.0 | 否 | 净0 |
| 4 | 7.59375e-5 | 7.59375e-5 | 1.0 | 0.0 | 否 | 净0 |
| 5 | 7.59375e-5 | 3.8443359375e-4 | 5.0625 | +4.0 | 否 | 净+4 up |
| 6 | 3.8443359375e-4 | 1.00e-5 | 0.026012 | -9.0 | **是** | 净-9 down 到 floor（3.844e-4/1.5^9≈9.97e-6→clamp1e-5；实际 exact floor due clamp） |
| 7 | 1.00e-5 | 2.562890625e-4 | 25.62890625 | +8.0 | 否 | 净+8 up（=1.5^8） |
| 8 | 2.562890625e-4 | 2.562890625e-4 | 1.0 | 0.0 | 否 | 净0 |
| 9 | 2.562890625e-4 | 5.0625e-5 | 0.197531 | -4.0 | 否 | 净-4 down |
| 10 | 5.0625e-5 | 1.00e-5 | 0.197531 | -4.0（并触底1e-5） | **是** | 净-4 down 到 floor |
| 11 | 1.00e-5 | 1.00e-5 | 1.0 | 0.0 | **是** | 起点/终点均在floor；中间 up/down 不可排除 |
| 12 | 1.00e-5 | 5.0625e-5 | 5.0625 | +4.0 | 否 | 净+4 up |
| 13 | 5.0625e-5 | **2.562890625e-4** | **5.0625** | **+4.0** | 否 | 净+4 up；**Iteration13 记录的真实 LR 为 start=5.0625e-5 → end=2.562890625e-4** |

- **Iteration 13 使用的真实 LR（A/B）**：
  - 日志实际值：`learning_rate_start = 5.0625e-05`，`learning_rate`（iteration 结束值）= **2.562890625e-04**；ratio=5.0625=1.5^4；未触上下界。  
  - 由于 adaptive LR 在每个 minibatch 内可能变化且 Stage1 telemetry 只保存 iteration 的 start/end 标量（未保存 per-minibatch lr 序列或每次触发），**无法从现有数据确定 iteration13 的 20 个 optimizer.step 各自使用的精确 LR 序列**；只能确定起点、终点、净+4个1.5步进及未触界。不得声称 iteration13 全程使用单一 LR。
  - 与 hard-stop 的关系：hard-stop 使用的是 **pre-clip gradient norm**；该梯度在 `loss.backward()` 后、`clip_grad_norm_` 前计算，**不直接由 LR 大小决定**。Adaptive LR 可以通过此前 minibatch 的参数更新幅度间接影响后续梯度，但 Iteration13 actor pre-clip grad 正常（2.242/mean1.934），critic pre-clip grad 447.770/mean65.041；主要异常是 critic value loss/target 尺度，不能把梯度 hard-stop 归因于 LR 公式错误。LR 在 iter13 从5.06e-5升至2.56e-4 是观测到的共存现象（B/C），现有数据无法分解其间接贡献。
  - `approx_kl_mean=0.01201` 位于[0.005,0.02]中性区间附近，`kl_max=0.07285` 不参与 adaptive 决策；`kl_min=1.19e-6`；mean/max/min 均为真实 TelemetryPPO 计算，非 NaN。

## 4. 实现/统计口径缺口（A）

1. **Per-minibatch LR 序列/触发次数未记录**：TelemetryPPO 记录 `learning_rate_start`、iter end `learning_rate`、per-minibatch KL min/mean/max（aggregate），未记录 20 个 minibatch 各自的 `kl_mean`、LR 调整方向/次数、触发前后 LR；因此只能由 start/end 和1.5幂推算净变化，不能还原事件序列。
2. **Iteration13 seed/日志不伪填**：`STAGE1_TRAINING_METRICS.csv` 已记录 start/end、KL min/mean/max、minibatch count=20；本诊断不补造未记录的 per-minibatch 数据。
3. **Checkpoint adaptive LR 标量恢复缺口（A，只读 load probe）**：
   - 保存格式（`gate42c_v1`）包含 `actor_state_dict`/`critic_state_dict`/`optimizer_state_dict`/`iter`/`config`/`rng_state`/`update_counts` 等，但**没有显式保存 `alg.learning_rate` 标量、scheduler state 或 adaptive-LR state 字段**；adaptive LR 当前值仅存在于 `optimizer_state_dict.param_groups[0]["lr"]`。
   - 只读恢复探针（无 optimizer update）把 **Gate4.2C model_5.pt** 加载进 fresh stock `PPO`：`optimizer.param_groups[0]["lr"] = 1.70859375e-4`（正确恢复），但 `alg.learning_rate` 仍为配置初始值 **3.0e-4**；`adaptive_lr_scalar_matches_optimizer_after_load=False`。原因是 stock `PPO.load` 只 `optimizer.load_state_dict(...)`，不把 `PPO.learning_rate` 属性设为 optimizer lr；下一步 adaptive 分支将用 `self.learning_rate=3e-4` 而不是已恢复的1.7086e-4，并把 param_group 改回其调整值。
   - **stage1 model_0.pt** 的 optimizer lr=3e-4 与配置初始值相等，因此 model0 探针 `adaptive_lr_scalar_matches_optimizer_after_load=True`，此缺口在 model0 上不显现；一旦从任意经过 adaptive 调整的 checkpoint（如 Gate4.2C model5 或未来 iter50+）续训，adaptive lr 会被重置为 config 初始值，这是一个**未来恢复时必须修复的 checkpoint/trainer 集成缺陷**。
   - 本阶段无续训/无 optimizer update，仅只读探针；未修改 checkpoint/配置。
4. **与 Iteration13 hard-stop 的关系**：Stage1 从未 resume，从初始 config lr3e-4 开始；因此上述恢复缺陷**不是** Iteration13 异常的原因。Iteration13 的真实异常仍是首次进入 B_hold 时 critic value target/value loss 跳升；LR 调整只是共存/潜在放大因素（C）。

## 5. A/B/C/D 结论

- **A**：adaptive LR 使用 minibatch **mean KL**，不是 max；触发阈值0.02 / 0.005，下界1e-5、上界1e-2、因子1/1.5或1.5；每 minibatch 在 backward/clip/step 前更新并立即作用于当前 optimizer.step；代码与 stock rsl_rl5.0.1 逐行一致，无公式实现错误；Iteration1–13 start/end 实际值已列出；Iteration13 start=5.0625e-5、end=2.562890625e-4（net +4个1.5步进，未触界）；checkpoint 缺显式 adaptive scalar、fresh load 后 `alg.learning_rate` 与 optimizer lr 不一致（Gate4.2C model5 探针证明）；model0 lr一致。
- **B**：Iteration13 的 KL mean=0.01201/max=0.07285/min=1.19e-6、minibatch count=20；LR 从5.06e-5升到2.56e-4与 critic pre-clip grad 447.77/value_loss1292.51 共存，但 LR 不是 pre-clip gradient 的直接计算因子；由于无 per-minibatch LR 记录，无法精确量化各 minibatch LR 序列及其影响。
- **C**：无法判断每个 minibatch 的 LR 触发次数/方向及是否加剧 critic 更新；无法证明 adaptive LR 对 iter13 梯度峰的因果贡献；不得将猜测写成事实。
- **D（建议，未执行/未批准）**：① 未来 telemetry 增加 per-minibatch `kl_mean`、LR before/after、trigger direction、epoch/minibatch index、value_loss/grad norm；② checkpoint 显式保存 `alg.learning_rate`（或 trainer 加载后从 optimizer param_group 同步 `alg.learning_rate`）并加入回归测试；③ 在未获人工批准前不修改 adaptive LR 配置/desired_kl/阈值/PPO 超参，也不据此自动续训。
