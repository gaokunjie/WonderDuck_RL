# Stage 1.2 报告：训练可观测性记录、Minibatch 诊断、Phase 离线分析与 Checkpoint 完整性

日期：2026-12-31  
阶段目录：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1_2/`  
Git 仓库：`/home/kelly/WonderDuck_RL/wonderduck_rl`，分支 `golden-rooster-stage1`，HEAD `e4e40259331de2623381262ff385626ddfae1520`，工作树 clean（本阶段未修改仓库内既有文件，未提交 docs）。  
阶段边界：仅只读审计、实现可观测性/checkpoint 工具、合成与离线测试、只读历史分析、输出建议；**未启动任何 MuJoCo/MuJoCo Warp 仿真，未启动任何 PPO 训练或生产 optimizer update，未恢复 Stage1，未修改 Reward v1/GAE/PPO 超参/learning rate 规则/hard-stop 阈值/21 checks/BAM/冻结 baseline，未删除/覆盖/移动任何历史 run、checkpoint、报告或 manifest，未进入 Stage1.3。**

快速结论：

- 已实现独立的 rollout 样本诊断导出、逐 epoch/逐 minibatch PPO 诊断、离线 phase 分组统计、Stage1.2 checkpoint 保存/恢复与 hard-stop 保存路径，全部位于新的独立目录中。
- 新测试 20 项全部通过（`analysis/stage1_2_tests.log`）；既有阶段测试套件 84 项复跑全部通过（`analysis/stage1_2_frozen_tests.log`），合计 104 项通过。
- 所有既有冻结资产/历史产物校验通过：8 个 manifest 共 542 个条目、Stage1.1 manifest 17 个文件、冻结 baseline、BAM、原 21 checks 相关文件、Stage1 历史 run/checkpoint/report 均未变化。
- 历史 Stage1 iteration 13 的样本级 return/value/advantage 与逐 minibatch 原始值在 Stage1 训练时未保存，**不能从现有 checkpoint 恢复**，在离线输出中明确标记为 `UNAVAILABLE`；不是猜测或伪造。
- 历史 `load` 与 `support_com` 在 B_hold 的 step env-mean Pearson `r=0.997709854473` 可复现，但明确仅为描述性相关，**不代表因果关系**；样本级相关性需 E0/E1 新 dump。

---

## 1. 修改文件清单

### 1.1 既有文件修改情况

**修改的既有文件：无。** 本阶段仅新增独立目录 `golden_rooster_stage2_rl_stage1_2/` 下的文件；以下既有文件未被修改（SHA/内容校验见 `analysis/stage1_2_evidence_before.json`、`analysis/stage1_2_evidence_after.json`、`analysis/stage1_2_audit.json`）：

- Stage1 trainer/config/eval/report/run/checkpoint：`golden_rooster_stage2_rl_stage1/**`（含 `stage1_train.py`、`stage1_config.yaml`、`eval_stage1.py`、`runs/stage1_64env_250it_seed2001_20261231_115110/**`、`model_0.pt`、`STOP_REASON.json`）。
- Gate1/Gate2/Gate3/Gate4/Gate4.1/Gate4.2/Gate4.2C manifests 及全部 manifest 条目。
- Reward v1、TelemetryPPO、ResidualVectorEnvV42、Gate4.2C trainer、21 项原始安全 checks（Gate2 evaluator/terminations 等）、baseline/BAM。
- Git HEAD 仍为 `e4e40259331de2623381262ff385626ddfae1520`；git 工作树 clean。本阶段 Stage1.2 文件位于仓库外 sibling `learning/labs`，不进入 git。

### 1.2 新增文件（Stage1.2 独立目录）

| 文件（相对 Stage1.2 目录） | 用途 |
|---|---|
| `stage1_2_observability.py` | Task 1：独立开关的 rollout 样本诊断记录器（pre-GAE 记录 + post-GAE 复制存储字段；NPZ/JSON 原子导出；不修改输入张量） |
| `stage1_2_minibatch.py` | Task 2：`DiagnosticTelemetryPPO`（精确复制 TelemetryPPO update 数学 + 只读逐 minibatch 记录）与 `MinibatchDiagnosticRecorder`（CSV 原子导出、UNAVAILABLE 机制） |
| `stage1_2_checkpoint.py` | Task 4：`stage1_2_v1` checkpoint 保存/恢复/审计；explicit `adaptive_lr_state`、`ppo_state`、RNG 恢复、hard-stop 唯一命名保存、绝不覆盖已有文件 |
| `stage1_2_phase_analysis.py` | Task 3：独立离线 phase 分组分析（mean/std/min/max/P50/P90/P95/P99；B_transfer/B_hold 分开；load-support 相关系数及非因果声明；历史 step CSV 模式） |
| `stage1_2_integration.py` | 训练循环集成钩子 `Stage1_2TrainingHook`（库代码，不启动训练；明确调用顺序与错误传播） |
| `stage1_2_evidence.py` | 只读冻结资产/历史产物证据快照与校验（含 Stage1.1 保留校验、Stage1 历史文件显式 SHA、原 21 checks 文件校验） |
| `stage1_2_audit.py` | 只读历史日志与 checkpoint 审计，生成 `analysis/stage1_2_audit.json` |
| `tests/test_stage1_2_observability.py` | Task 5：20 项合成/离线/恢复测试（无仿真、无真实 PPO 训练；仅 toy 合成张量） |
| `analysis/stage1_2_evidence_before.json` | 阶段开始时冻结资产证据（542 条目，全部通过） |
| `analysis/stage1_2_evidence_after.json` | 阶段完成后冻结资产证据（542 条目，全部通过） |
| `analysis/stage1_2_audit.json` | 历史 run、adaptive LR 表、checkpoint 完整性、phase 分析引用审计 |
| `analysis/stage1_2_tests.log` | Stage1.2 新测试完整输出（20 passed） |
| `analysis/stage1_2_frozen_tests.log` | 既有阶段测试复跑输出（84 passed） |
| `analysis/stage1_2_diagnose_stdout.log` | 历史 phase 离线分析/审计命令输出（见本文档附录） |
| `analysis/STAGE1_2_HISTORICAL_PHASE_STATS.csv` | 历史 Stage1 iteration 13 的 phase 分组统计（150 行 = 9 phase + ALL × 15 指标；reward 可用，value/return/advantage 标 UNAVAILABLE） |
| `analysis/STAGE1_2_HISTORICAL_PHASE_CORRELATIONS.csv` | 历史 phase 分组 load-support 相关（B_hold r=0.997709854473；含非因果 caveat） |
| `analysis/STAGE1_2_HISTORICAL_PHASE_SUMMARY.json` | 历史 phase 分析摘要（step 数、phase 映射、样本类型） |
| `STAGE1_2_REPORT.md` | 本报告 |
| `stage1_2_manifest.json` | 本阶段全部文件 SHA256/size 与测试/证据汇总（生成于报告之后，文件 SHA 以 manifest 为准） |

---

## 2. 新增数据字段与数据格式

### 2.1 Rollout 样本诊断（Task 1）

**写入文件**：`<run_dir>/diagnostics/rollout/rollout_samples_iter{iteration:04d}.npz` + 同名 `.json` 元数据。仅在 `diagnostic_rollout_enabled=True`（独立开关）时创建；关闭时所有方法为 no-op，不复制张量、不写文件、不使用 RNG。每个 iteration 一个 NPZ，数组形状为 `[num_steps_per_env, num_envs]`（本配置 `[24, 64]`，每 iteration 1536 个样本）。

| 字段 | NPZ 键/格式 | dtype | 产生时序 | 来源/定义 |
|---|---|---|---|---|
| `env_id` | `env_id` | int64 | pre-GAE | 0..num_envs-1（校对为 canonical） |
| `rollout_step` | `rollout_step` | int64 | pre-GAE | 本次迭代内 1..num_steps（另给 `global_step` 全局控制步，缺失时元数据标 UNAVAILABLE） |
| `phase_id` | `phase_id` | int64 | pre-GAE | Gate4.2 env `last_step_diag["phase_id"]`（0..8） |
| `raw_reward_components` | `reward_<component>` 共 11 列 | float64 | pre-GAE（raw env reward，**未做 timeout bootstrap**） | `env.last_step_diag["reward_<component>"]`：`load, peak_single, peak_roll10, support_com, posture, angvel, soft_margin, slip, torque_sat, residual_smooth, return`；JSON metadata 的 `raw_reward_components_mapping` 明确映射 |
| `reward_total` | `reward_total` | float64 | pre-GAE（raw env reward） | `env.last_step_diag["reward_total"]` |
| `value_prediction` | `value_prediction` | float64 | pre-GAE | rollout storage 的 `values`：`V(s_t)`（在 GAE 计算前由 `alg.act` 的 critic 前向得到；`finalize_after_gae` 会与 `storage.values` 逐元素校验，不一致则抛错） |
| `advantage` | `advantage` | float64 | **post-GAE** | 复制自 `storage.advantages`（GAE 后，`normalize_advantage_per_mini_batch=false` 时已做全局标准化，即 PPO 实际使用的 advantage） |
| `return_target` | `return_target` | float64 | **post-GAE** | 复制自 `storage.returns`（GAE 后的未截断 return target；critic loss 使用） |
| `done` | `done` | int64 0/1 | pre-GAE | `safety_termination | timeout`（来自 env diag 的 `terminated_safety`/`truncated_timeout`） |
| `timeout` | `timeout` | int64 0/1 | pre-GAE | `env.last_step_diag["truncated_timeout"]` |
| `safety_termination` | `safety_termination` | int64 0/1 | pre-GAE | `env.last_step_diag["terminated_safety"]` |
| `episode_step` | `episode_step` | int64 | pre-GAE | `env.last_step_diag["step"]`（env 自动 reset 之前记录的 episode step） |

额外诊断字段（不替代必需字段）：`phase_name`（`<U16`，由 phase 名映射）、`global_step`、`reward_for_gae`（**pre-GAE** 的 `storage.rewards`，即 stock `PPO.process_env_step` timeout bootstrap 之后的实际 GAE 输入，用于区分 raw `reward_total` 与 bootstrap 后的 reward）、`advantage_unnormalized`（post-GAE 派生 `return_target - value_prediction`，便于看 raw GAE advantage，因为 `storage.advantages` 已被标准化覆盖）。

JSON metadata 明确包含 `format: "stage1_2_rollout_diagnostics_v1"`、`npz_sha256`、`arrays` shape/dtype、`field_timing`（每个字段 pre/post 时序）、`pre_gae_fields`、`post_gae_fields`、`unavailable_fields`、reward component 列表及映射、phase 列表；导出后计算 NPZ SHA。`write_iteration()` 使用临时文件 + `os.replace` 原子写，**不覆盖已有文件**；任何导出错误抛出 `DiagnosticExportError`（或 `FileExistsError`），不静默吞掉。

**时序声明（精简版）**：pre-GAE 字段在 env step 之后、`alg.compute_returns()` 之前产生；post-GAE 字段 `return_target`/`advantage` 在 `alg.compute_returns()` 之后由只读复制产生。`reward_total` 是 env 原始 reward；`reward_for_gae` 是送入 GAE 的 storage reward（含 stock timeout bootstrap），二者都显式注明。Stage1 iteration 13 无 timeout/safety，所以两者数值一致，但接口保留该区分。

### 2.2 PPO Minibatch 诊断（Task 2）

**写入文件**：`<run_dir>/diagnostics/minibatch/ppo_minibatch_iter{iteration:04d}.csv` + 同名 `.json` metadata。每个 epoch × 每个 minibatch 一行；本配置每 iteration 5×4=20 行，不保存为 iteration 汇总均值。CSV 使用 Python float 原始精度；`unavailable_reasons` 为 JSON 字符串。

| 必需字段 | 含义/产生时序 |
|---|---|
| `iteration` | 配置的 iteration |
| `epoch` | `0..num_learning_epochs-1`（由与 stock `mini_batch_generator` 完全相同的 epoch-major 循环次序确定） |
| `minibatch_index` | `0..num_mini_batches-1` |
| `minibatch_phase_composition` | JSON dict（9 个 phase 计数）；把 minibatch 的 `batch_idx` 映射到记录到的 `[T,E]` phase_id grid；无 phase map 时 literal `UNAVAILABLE` + reason |
| `value_prediction_mean/std/min/max` | minibatch 中 critic 重新前向得到的 `values`（优化器 step 前；总体 std ddof=0） |
| `return_target_mean/std/min/max` | `batch.returns` 统计（优化器 step 前） |
| `advantage_mean/std/min/max` | `batch.advantages` 统计（PPO 实际使用值，若 per-minibatch normalization 启用则是归一化后的值） |
| `value_loss` | 该 minibatch 的 clipped value loss（`loss.backward` / `optimizer.step` 所用同一标量） |
| `critic_pre_clip_grad_norm` | `clip_grad_norm_` 之前的全局 L2 梯度范数（与 `TelemetryPPO` 相同的 `PT._grad_global_norm` 调用点/顺序） |
| `critic_post_clip_grad_norm` | `clip_grad_norm_` 之后、`optimizer.step` 之前的全局 L2 梯度范数 |
| `actor_pre_clip_grad_norm` | actor 的 pre-clip 全局 L2 梯度范数 |
| `approximate_KL` | 该 minibatch 的 Gaussian KL 平均值（`kl_flat.mean()`；adaptive LR 判定用的同一 KL tensor） |
| `learning_rate` | 该 minibatch 自适应 LR 调整后实际用于 optimizer step 的 `self.learning_rate`（并已写入所有 param_groups） |
| `policy_std` | actor 前向输出 std 的均值（step 前；Gaussian `output_std`） |

额外原始列：`actor_post_clip_grad_norm`、`old_value_prediction_mean/std/min/max`（`batch.values`）、`learning_rate_before_update`、`adaptive_lr_action`（`increase/decrease/unchanged/not_adaptive`）、`adaptive_lr_bounds_hit`、`policy_std_min/max`、`approx_KL_min/max`、`surrogate_loss`、`entropy_mean`、`unavailable_reasons`。

缺失字段处理：`normalize_minibatch_row()` 对任何缺失必需/额外字段写入 literal `"UNAVAILABLE"`，并在 `unavailable_reasons` 中记录原因（如 `not_provided_to_recorder`、`phase_map_not_available_no_rollout_phase_diagnostics`、`actor_output_std_unavailable_or_nonfinite`、`batch_values_unavailable_or_nonfinite`）。在当前冻结 trainer 中若仅调用旧 `TelemetryPPO`，其 update 不暴露逐 minibatch 变量、也没有 epoch/minibatch/phase 组成信息，因此**不能可靠获得**这些逐 minibatch 字段；旧路径应全部视为 UNAVAILABLE。本阶段实现的 `DiagnosticTelemetryPPO` 在启用诊断并接入后提供以上全部字段；`minibatch_phase_composition` 在未提供/未记录 phase map 时仍可靠地标为 UNAVAILABLE（测试覆盖）。

### 2.3 Checkpoint 新格式（Task 4，`stage1_2_v1`）

`stage1_2_checkpoint.py` 保存/恢复一个严格超集（兼容 stock `PPO.load` 的 actor/critic/optimizer 键）：

- `actor_state_dict`、`critic_state_dict`：包含 `obs_normalizer._mean/_var/_std/count`（正常化器位于 state dict 内，与 rsl_rl 5.0.1 一致）。
- `optimizer_state_dict`：param_groups（含 lr）+ Adam state。
- `adaptive_lr_state`：显式保存 `schedule`、`desired_kl`、`learning_rate`（当前 scalar）、`learning_rate_before_last_update`、`optimizer_param_group_lrs`、`optimizer_param_groups_match_scalar`、`rules`（min 1e-5、max 1e-2、factor 1.5、KL 阈值 `desired_kl*2`/`desired_kl*0.5`）、`update_state`（`history_available`、`update_count_total`、`last_kl_mean`、`last_action`、逐 minibatch `history`）。未跟踪历史时 `history` 明确为 `UNAVAILABLE` 并给原因，不伪造。
- `ppo_state`：PPO 标量超参、`class`、`learning_rate`、`visited_phases`、`counters`、`last_telemetry_scalars`、`adaptive_lr_state`、stock `PPO.load` 不恢复 scalar 的说明。
- `iter` / `tag` / `training_iteration` / `update_counts`（`ppo_update_calls`、`optimizer_step_calls`）。
- `rng_state`：`python_random`、`numpy_random`、`torch_cpu`、如 CUDA 可用则 `torch_cuda`（clone 保存）。
- `config`、`env_metadata`、`probe_obs`、`probe_actor_output`（可选，传 `probe_obs` 时可计算 deterministic mean output）、`timestamp`、`checkpoint_format_version="stage1_2_v1"`。
- `hardstop`、`hardstop_reasons`。
- `rollout_state`：`saved=False`、`status="UNAVAILABLE"`，解释 rollout storage 张量/精确 env physics 状态未序列化；只保存 metadata（storage_step、num_envs、num_transitions_per_env、rollout_tensors_available=False），**不声称完整训练状态恢复**。

保存路径规则：iteration checkpoint 为 `checkpoints/model_{iteration}.pt`；若已存在直接 `FileExistsError`，**绝不覆盖**（包括历史 Stage1 `model_0.pt` 或任何历史 checkpoint）。hard-stop checkpoint 为 `checkpoints/model_hardstop_iter{N}.pt`，若已存在依次使用 `_1`、`_2`…；临时文件 + `os.replace` 原子落盘；`torch.save`/导出异常向上抛出并清理临时文件，不静默吞掉。

### 2.4 离线 phase 分组输出（Task 3）

`stage1_2_phase_analysis.py` 输出长表 CSV：列为 `phase, phase_id, metric, sample_count, finite_count, nonfinite_count, availability, unavailable_reason, mean, std, min, max, p50, p90, p95, p99, sample_count_kind, env_steps_represented`。每个 phase（包含 `B_transfer`、`B_hold` 分开，以及全部 9 phase + `ALL`）对 `reward_total`、全部 11 个 `reward_<component>`、`value_prediction`、`return_target`、`advantage` 输出统计；std 为总体 std（ddof=0），P50/P90/P95/P99 为线性插值 percentile。缺失指标行显式 `availability=UNAVAILABLE:<reason>` 且统计单元为 literal `UNAVAILABLE`。相关系数单独输出 CSV：列含 `phase, n_samples, n_finite_pairs, metric_a, metric_b, pearson_r, availability, unavailable_reason, caveat`；`caveat` 明确写“descriptive association only and does NOT imply causation”。

---

## 3. 数据记录时序

### 3.1 既有流程审计结论（只读）

- `RolloutStorage`（rsl_rl 5.0.1）：持有 `observations`、`actions`、`rewards`、`dones`、`values`、`actions_log_prob`、`distribution_params`、`returns`、`advantages`；`PPO.act()` 写入 actions/values/actions_log_prob/distribution_params；`PPO.process_env_step()` 更新 normalizer（用 next obs）、克隆 rewards、若 `extras["time_outs"]` 存在则执行 stock bootstrap `transition.rewards += gamma * transition.values * time_outs`（注意 stock 公式使用 `V(s_t)` 而非 `V(s_{t+1})`），然后 `storage.add_transition()` 并清空 transition。
- `PPO.compute_returns(obs)`：先用 critic 计算 `last_values=V(s_last)`；逆序计算 `delta = r_t + (1-done_t)*gamma*V_{t+1} - V_t`、`advantage = delta + (1-done_t)*gamma*lam*advantage_prev`、`st.returns[step] = advantage + st.values[step]`；最后 `st.advantages = st.returns - st.values`；因配置 `normalize_advantage_per_mini_batch=false`，执行全局 `(adv - mean)/(std+1e-8)`。critic loss 用 raw `returns`，不用归一化 advantage。
- `Gate4.1 TelemetryPPO.update()`：复制 stock PPO update 数学，仅保存 iteration aggregate（kl min/mean/max、actor/critic pre/post grad norm、policy std、entropy、value loss mean/last、surrogate loss、lr start/end、EV、normalizer 等）；**没有保存 per-minibatch 原始统计、epoch/minibatch index、phase composition、逐 minibatch adaptive LR 轨迹**。
- Stage1 `stage1_train.py`：每 iteration 采集 24×64 env steps，调用 `compute_returns` 与 `alg.update()`；hard-stop 检查在 update 完成后进行；checkpoint 仅按 interval/final 保存（Stage1 interval=50），hard-stop 触发时不保存 checkpoint；因此历史 Stage1 iter13 没有 `model_13.pt`，且 rollout storage 在 update 末尾已 clear，事后无法重建样本级/逐 minibatch 数据。
- `eval_stage1.py` 只读审计：独立 fresh worker process、eval seeds 0/1/2、deterministic actor mean、全 780 steps、调用冻结 Gate2 原 21 checks；本阶段未修改也未运行 evaluator（因禁止仿真）。

### 3.2 接入时的精确时序（`Stage1_2TrainingHook`，库实现）

```
for iteration in 1..N:
  hook.begin_iteration(iteration, num_envs, num_steps)       # 重置缓冲；独立开关
  for step_idx in 0..num_steps-1:
    actions = alg.act(obs)                                    # transition.values = V(s_t), actions/log_prob
    obs, rewards, dones, extras = env.step(actions)           # env.last_step_diag 在 auto-reset 前记录
    alg.process_env_step(obs, rewards, dones, extras)         # normalizer 更新；可能 timeout bootstrap；storage.add；transition.clear
    value_prediction = alg.storage.values[step_idx]           # pre-GAE V(s_t) 只读副本
    hook.record_rollout_step(step_idx, alg=alg, env_diag=env.last_step_diag,
                             value_prediction=value_prediction)
      # record_step 只做 detach/cpu/numpy copy；不写 storage/transition/env
  alg.compute_returns(obs)                                    # 未改动的 stock GAE
  hook.after_compute_returns(alg)
      # finalize_after_gae: 复制 storage.returns/advantages/rewards/values 到诊断缓冲；
      #   校验 value_prediction == storage.values；计算 advantage_unnormalized 派生；
      #   configure_diagnostics 给 DiagnosticTelemetryPPO 传入 iteration、phase_id_grid、recorders
  loss_dict = alg.update()                                    # DiagnosticTelemetryPPO.update（数值路径同 TelemetryPPO）
      # 每个 epoch/minibatch：记录原始 batch 统计、KL、grad norms、value_loss、lr、policy_std、phase composition
  hook.after_update(iteration, alg)                           # 原子写 NPZ/JSON 与 minibatch CSV；导出失败抛错
  if hard_stop_reasons:
      hook.save_hardstop_checkpoint(iteration, alg, hardstop_reasons=...)
  elif checkpoint_due:
      hook.save_iteration_checkpoint(iteration, alg, ...)
```

关键时序点：

1. **pre-GAE（rollout 采集阶段）**：`env_id/rollout_step/phase_id/raw_reward_components/reward_total/value_prediction/done/timeout/safety_termination/episode_step` 在 `env.step` 之后、`compute_returns` 之前复制；`value_prediction` 是 `V(s_t)`（rollout 时 critic 前向），不是更新后 critic 值。
2. **GAE 后**：`return_target = storage.returns`、`advantage = storage.advantages` 在 `alg.compute_returns` 之后复制；若 `normalize_advantage_per_mini_batch=false`，`advantage` 是全局标准化后的 PPO 实际输入；同时额外记录 `advantage_unnormalized = return_target - value_prediction` 以便诊断 raw GAE 幅度。
3. **timeout bootstrap 区分**：raw `reward_total`/`reward_<component>` 来自 env diag；`reward_for_gae` 是 `storage.rewards`（若 timeout 则含 stock bootstrap 增量），在 `finalize_after_gae` 中复制，时序为 pre-GAE 但晚于 `process_env_step`。
4. **update 内部**：`value_prediction_*` 统计使用 minibatch 前向重算的 critic `values`（`values`，优化器 step 前）；额外 `old_value_prediction_*` 用 `batch.values`；`return_target_*` 用 `batch.returns`；`advantage_*` 用 `batch.advantages`；`value_loss` 为该 minibatch clipped value loss；grad norms 在相同的 `clip_grad_norm_` 前后读取；`learning_rate` 是 adaptive 调整后应用到该 minibatch step 的值；`policy_std` 在 actor 前向后、step 前读取。

---

## 4. 是否改变原始计算路径

**未修改任何既有 Stage1/Gate/冻结文件的数值计算路径；未执行真实 rollout/GAE/PPO update/训练/仿真。**

新诊断代码的数值安全设计：

1. **只读复制**：`RolloutDiagnosticRecorder.record_step()` / `finalize_after_gae()` 对所有输入只做 `detach().cpu().numpy()` 的 `copy=True` 复制；不调用原地操作，不写 `storage`、`transition`、`obs`、`rewards`、`values`、`returns`、`advantages`。关闭开关时直接返回 no-op。
2. **GAE 未改动**：不包装、不替换 stock `PPO.compute_returns`；只在计算完成后复制结果。测试 `test_gae_matches_baseline_and_recorder_does_not_mutate_storage` 对相同 storage/critic 比较 baseline 与启用诊断的 `returns/advantages`（`torch.equal` 逐元素相等），并验证 `finalize_after_gae` 前后 storage 张量完全不变。
3. **PPO update 数学精确复制而非修改**：`DiagnosticTelemetryPPO.update()` 与冻结 Gate4.1 `TelemetryPPO.update()` 的运算顺序保持一致：相同 `storage` 展开、相同一次 `torch.randperm` 调用及参数、相同 actor/critic 前向调用、相同 KL/adaptive LR 分支、相同 surrogate/value loss、相同 zero_grad/backward、相同 pre-clip grad norm 调用（按 actor 再 critic）、相同 clip、post-clip norm、optimizer.step 顺序、相同最终 telemetry 字段。差别仅为：
   - 用 `iter_minibatch_with_indices()` 复制 stock `mini_batch_generator` 并在生成 batch 时保留 `batch_idx`（RNG 调用次数与顺序相同；测试与 stock generator 逐 tensor 对拍）；
   - 诊断开启时增加只读捕获（`.detach().float().cpu().numpy()` / `.item()` / Python 列表）；诊断关闭时不执行这些捕获。
   测试 `test_ppo_update_equivalence_diag_disabled_and_enabled` 在相同 toy 初始参数、相同 toy storage、相同 RNG seed 下对比 stock `TelemetryPPO`、`DiagnosticTelemetryPPO(enabled=False)`、`DiagnosticTelemetryPPO(enabled=True)`：3 组 actor/critic 参数逐 tensor `torch.equal`、loss/lr/optimizer param_group lr 一致、telemetry 关键标量差 ≤1e-12；同时确认开启组排序/phase composition 与预期 randperm 结果一致。
4. **checkpoint 不改变旧路径**：新 `stage1_2_checkpoint.py` 不改 rsl_rl/Gate4.2C/Stage1 的保存逻辑；仅提供独立函数。`load_checkpoint_v2` 仍调用 stock `alg.load`（actor/critic/optimizer）然后显式恢复 stock 未恢复的 `alg.learning_rate` 及 adaptive state；不调用 optimizer.step，恢复过程记录 `optimizer_steps_during_restore=0`。
5. **关键诚实边界**：当前 Stage1 历史 trainer 没有被本阶段修改，也没有用新 hook 重新运行；因此“新诊断在真实 Stage1/Gate4.2 环境中不改变数值”目前由以下证据支撑：(a) 代码级保持 stock 数学/调用顺序；(b) 合成 toy PPO update 确定性对照；(c) GAE 对拍；(d) 冻结路径未改动。**尚缺真实 64-env 环境下的 E0 对照验证**（需下一阶段人工批准后执行，且必须保持 Reward/GAE/PPO/阈值不变）。

---

## 5. 每项测试结果

测试命令（仅 CPU、合成 toy 数据、无仿真/无真实训练）：

```
cd /home/kelly/WonderDuck_RL/wonderduck_rl && uv run --with pytest pytest -v \
  /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1_2/tests/test_stage1_2_observability.py
```

结果：**20 passed in 1.84s**（完整日志：`analysis/stage1_2_tests.log`）。逐项：

| 测试 | 覆盖的 Task5/要求 | 结果 |
|---|---|---|
| `test_rollout_recorder_readonly_and_timing` | rollout dump 不改变原始训练张量；pre/post GAE 字段时序；NPZ/JSON；拒绝覆盖 | PASS |
| `test_rollout_recorder_disabled_is_noop` | 独立开关关闭时 no-op、不写文件 | PASS |
| `test_extract_env_diag_step_kwargs_readonly` | env diag 提取只读、done=timeout|safety、episode_step | PASS |
| `test_gae_matches_baseline_and_recorder_does_not_mutate_storage` | GAE 输出与启用诊断前/关闭诊断一致；storage 张量不变 | PASS |
| `test_iter_minibatch_generator_matches_stock_order_and_indices` | 自定义 minibatch 迭代与 stock generator 逐 tensor 一致 | PASS |
| `test_ppo_update_equivalence_diag_disabled_and_enabled` | PPO update 前后参数、loss、LR、telemetry 与关闭诊断确定性对照一致；逐 epoch/minibatch 原始字段；phase composition 与预期 randperm 一致 | PASS |
| `test_minibatch_phase_composition_unavailable_without_phase_map` | 无 phase map 时 composition 标 `UNAVAILABLE` 并解释；其他字段仍可用 | PASS |
| `test_phase_group_stats_and_correlation_math` | phase 分组统计 mean/std/min/max/P50/P90/P95/P99 正确；B_transfer/B_hold 分开；相关系数数值正确且 caveat 存在 | PASS |
| `test_phase_stats_missing_fields_marked_unavailable` | 缺失字段标 `UNAVAILABLE`；空 phase 统计标 UNAVAILABLE | PASS |
| `test_historical_stage1_analysis_reproduces_known_stats_and_unavailable` | 历史 Stage1 iter13 B_transfer/B_hold 统计复现；value/return/advantage 标 UNAVAILABLE；B_hold r=0.997709854473 复现 | PASS |
| `test_checkpoint_save_restore_model_optimizer_normalizer_adaptive_lr_rng` | save/restore 后 actor/critic/optimizer/normalizer/adaptive LR（含显式 scalar+history）/RNG 一致；probe 输出匹配 | PASS |
| `test_legacy_checkpoint_without_adaptive_state_reported_honestly` | 缺 adaptive state 的 legacy-like checkpoint 明确报告 `restore_ok=False`，不伪造恢复 | PASS |
| `test_checkpoint_refuses_overwrite_and_hardstop_never_overwrites` | 拒绝覆盖历史/已有 checkpoint；hard-stop 自动唯一命名且不覆盖之前文件 | PASS |
| `test_historical_checkpoint_audit_readonly` | 只读审计 Stage1 model_0/Gate4.2C model_5；缺失字段/optimizer lr 不一致明确检测 | PASS |
| `test_export_failure_not_swallowed` | rollout/minibatch/checkpoint 导出失败均抛异常、目标文件不存在、临时文件清理 | PASS |
| `test_dump_roundtrip_to_offline_phase_stats` | NPZ dump -> 离线 phase 分析 roundtrip；B_hold value/return/adv 与相关可用 | PASS |
| `test_missing_minibatch_fields_marked_unavailable` | missing minibatch 字段 literal UNAVAILABLE + reasons；missing rollout component 标 UNAVAILABLE | PASS |
| `test_integration_hook_independent_switches_and_error_propagation` | hook 独立开关；rollout off/minibatch on 仍追踪 phase grid；未完成 update 不静默跳过错误 | PASS |
| `test_frozen_assets_and_stage1_artifacts_unchanged` | 8 manifests 542 条目、Stage1.1 17 文件、baseline/BAM、Stage1 历史文件、21 checks 文件未变 | PASS |
| `test_no_simulation_or_training_modules_imported` | 测试过程未导入 `mujoco`/Gate4.2 env/Stage1 trainer/Gate4.2C trainer；库源码不含禁用导入 | PASS |

既有阶段测试复跑（只读已有文件，不改动）：`analysis/stage1_2_frozen_tests.log`：

- stage1_1：10 passed
- gate4_1：33 passed，1 warning
- gate4_2：28 passed
- gate4_2c：7 passed
- stage1：6 passed
- 既有合计：84 passed；加上 Stage1.2：**104 passed**。

关于“无 optimizer update”的透明说明：本阶段没有启动任何训练、仿真或生产 optimizer update；没有调用 `torch.optim.Adam.step`/rsl_rl PPO 更新生产模型、也没有修改/保存任何历史模型。为满足 Task5“PPO update 前后参数确定性对照”，测试 `test_ppo_update_equivalence_diag_disabled_and_enabled` 只在内存中用 toy 线性 actor/critic、`RolloutStorage`（T=4,E=4，16 样本）和测试专用 `SyntheticToyOptimizer`（并非 `torch.optim`，非 rsl_rl/Gate/Stage 生产代码）执行确定性梯度步，仅用于验证诊断开启/关闭的合成对照；不读写任何项目 checkpoint/日志，不启动环境。若审核要求连 toy 对照步也不能改动任何张量，可将其替换为 shadow-copy（副本）对照；本报告如实记录该测试行为。

---

## 6. Checkpoint 完整性审计

### 6.1 现有 checkpoint 内容（只读 `torch.load`，无 update；详见 `analysis/stage1_2_audit.json`）

| 内容 | Stage1 `model_0.pt`（历史，只读） | Gate4.2C `model_5.pt`（历史，只读） | 新格式 `stage1_2_v1` |
|---|---|---|---|
| SHA256 | `d6f0202295c3b4864a079ff072a37b5e62832cde333cf8ffa0b4ef7ef2b8b304` | `1391583d69be7c3d4297184e76ccb72d5d7c9920b8e8fcab1187ac5cee7e6211` | 保存时计算并写入 info/报告 |
| format / iter / tag | `gate42c_v1` / 0 / `initial_before_update` | `gate42c_v1` / 5 / `iter_5`（inspect） | `stage1_2_v1` / iteration |
| actor_state_dict | 有 | 有 | 有 |
| critic_state_dict | 有 | 有 | 有 |
| optimizer_state_dict | 有；`param_group_lrs=[0.0003]`；state 非空 0 | 有；`param_group_lrs=[0.000170859375]`；state 非空 17 params | 有；param_groups 含 lr + Adam state |
| scheduler / adaptive LR 状态 | **无** `adaptive_lr_state`/`scheduler_state`；无显式 learning_rate 字段（仅 config 初始 3e-4） | **无** `adaptive_lr_state`/`scheduler_state`；optimizer lr `1.70859375e-4` 与 config 初始 `3e-4` 不一致 | **有** `adaptive_lr_state`（scalar、param_group lrs、规则、history/update state、UNAVAILABLE 原因） |
| observation normalizer | 在 actor/critic state_dict 内：`obs_normalizer._mean/_var/_std/count`；count actor=0 critic=0 | 同键；count actor=7680 critic=7680 | 同键；精确保存/恢复并校验 keys/count/exact |
| rollout / training iteration | `iter=0`、`update_counts={ppo_update_calls:0, optimizer_step_calls:0}`；**rollout storage 内容未保存** | `iter=5`、`update_counts={5,100}`；**rollout storage 内容未保存** | `iter`、`training_iteration`、`update_counts`；`rollout_state` 明确 `saved=False`/UNAVAILABLE |
| RNG states | `python_random, numpy_random, torch_cpu, torch_cuda` 存在 | 同 4 keys 存在 | 同 keys 保存，`restore_rng_state()` 显式恢复并校验相等 |
| PPO 相关状态 | **无** `ppo_state`（仅 config + update_counts） | **无** `ppo_state` | **有** `ppo_state`（标量、class、learning_rate、visited_phases、counters、last_telemetry_scalars、adaptive state、stock load 说明） |
| probe obs/output | 有（Stage1.1 只读 probe diff ~8e-10） | 有（Stage1.1 只读 probe diff ~3.7e-8） | 可选保存；恢复验证 diff≤1e-7 |
| hard-stop 保存 | 无（Stage1 历史 hard-stop 未保存 checkpoint；无 `model_13.pt`） | 无 | `hardstop=true` + `hardstop_reasons`；唯一文件名不覆盖 |

关键审计结论：

1. 旧格式 checkpoint 缺显式 `adaptive_lr_state`/`ppo_state`/`scheduler_state`；stock `PPO.load()` 只加载 optimizer state（其 param_groups 带 lr），**不会给 `alg.learning_rate` scalar 赋值**。Gate4.2C model5 的 optimizer lr `1.70859375e-4` 与 `alg.learning_rate=3e-4`（若用 stock load）不一致（Stage1.1 只读 probe 已证实）；Stage1.2 `load_checkpoint_v2()` 只有在 checkpoint 含 `adaptive_lr_state` 时才显式恢复 scalar 与全部 param_groups lr；对旧 checkpoint 明确返回 `adaptive_lr_state_missing_in_checkpoint=True`、`adaptive_lr_restored=False`，不伪造。
2. 旧格式 `model_0.pt` 是 iter0 初始状态（normalizer count 0、Adam state 空），只能用于初始 fresh start，不能作为 iter13 继续训练的完整状态。
3. 新格式仍**不能恢复**：rollout storage 内存张量内容、精确 MuJoCo/physics/env 内部状态、当前 episode auto-reset/控制器内部状态、历史 checkpoint 缺失的逐 minibatch adaptive LR 历史。`load_checkpoint_v2()` 返回报告显式列出这些 unavailable 字段，`restore_ok` 只在 actor/critic/optimizer/normalizer/adaptive（在 check 存在时）/RNG/probe 均一致时为 true；不宣称完整训练状态可恢复。
4. 新格式 `save_hardstop_checkpoint()` 仅在 update 完成后调用（保证模型/optimizer 状态处于一致 iteration 边界）；若未来在 update 内部异常中断，不能保证保存到一致的 mid-update 状态，需要另行设计（本阶段不伪造）。

### 6.2 历史自适应 LR 只读审计

从 Stage1 `telemetry/metrics_telemetry_iteration.csv`（只读）得到 iter1–13 的 `learning_rate_start → learning_rate_end`（详见 `analysis/stage1_2_audit.json` 的 `adaptive_lr_table_iter1_13`）；Stage1 iter13：start `5.0625e-5` → end `2.562890625e-4`，而 iter13 逐 minibatch 触发次数/顺序未记录，历史标 UNAVAILABLE。新 `DiagnosticTelemetryPPO` 启用后会在每行 minibatch 记录 `learning_rate_before_update`、`learning_rate`、`adaptive_lr_action`、`adaptive_lr_bounds_hit`、`approximate_KL`，并由 `adaptive_lr_state` 保存完整 history/update_count。

### 6.3 历史产物未变更校验

- `analysis/stage1_2_evidence_before.json` / `after.json`：`frozen_assets_all_ok=True`，`manifest_file_entries_checked=542`；Gate1/Gate2/Gate3/Gate4/Gate4.1/Gate4.2/Gate4.2C/Stage1 八个 manifest 的 SHA 与条目全部一致，无 `files_changed`。
- Stage1.1 manifest SHA `26e22f69179170117b3cf56c8882eacbe53a29b01fd19cd3f1c4d45507d4ad80` 及 17 个文件全部一致。
- Stage1 历史 run 关键文件 SHA 固定校验通过（summary `23914c5d...`、STOP_REASON `83fad74f...`、model_0 `d6f02022...`、training_metrics `c04d1afd...`、reward_components `e649cfb8...`、training_report `ff253878...`、evaluation_report `303161ad...`、risk `02d0f9c6...`、telemetry `4a3a4b38...`、normalizer_dims `c2a2aa59...`、logs `e2be55ad...`）；Gate4.2C model_5 SHA `1391583d...` 未变。
- 原 21 checks 文件 `Gate2/evaluator.py`、`Gate2/terminations.py` 的 SHA 与 Gate2 manifest 一致（未改 21 checks）。

---

## 7. 未实现字段及原因

| 字段/数据 | 状态 | 原因/说明 |
|---|---|---|
| 历史 Stage1 rollout 样本级 `return_target/value_prediction/advantage`、phase composition、逐 minibatch 原始统计 | `UNAVAILABLE` | Stage1 trainer 只保存 iteration aggregate telemetry；`RolloutStorage` 在 `update()` 末尾 `clear()`；Stage1 iter13 无 checkpoint；无法从现有日志/`model_0.pt` 恢复。离线 CSV 对应单元格为 literal `UNAVAILABLE` + reason `rollout_storage_not_saved_in_stage1`。 |
| 历史 Stage1 逐 minibatch epoch/index/phase composition/value loss/grad norms/adaptive LR 轨迹 | `UNAVAILABLE` | 旧 `TelemetryPPO.update()` 只在 iteration 末尾保存 aggregate；Stage1.1 只能给出 iteration 级实际值；无法反推单 minibatch。 |
| 旧格式 checkpoint 的显式 `adaptive_lr_state`/`ppo_state`/`scheduler_state` | `UNAVAILABLE`（历史文件） | 旧 Gate4.2C/Stage1 checkpoint 格式 `gate42c_v1` 未保存这些键；不可补写到历史文件。Stage1.2 loader 对缺失字段报告并拒绝声称成功恢复。 |
| `rollout_state` 张量内容（in-flight storage） | `UNAVAILABLE` / 明确不保存 | stock `PPO.update()` 在 iteration 边界已 clear；本阶段不序列化 rollout tensors；只保存 metadata 并标明不可恢复。 |
| 精确 MuJoCo/physics/env/episode-controller 状态 | 未保存/不可恢复 | Stage1/Gate 环境未提供状态序列化；恢复只能从模型/optimizer/normalizer/RNG 重启环境 reset，不能保证 mid-episode 精确复现；不伪造完整恢复。 |
| 历史 checkpoint load 后的 `alg.learning_rate` scalar（stock PPO.load 行为） | 旧路径不恢复 | rsl_rl 5.0.1 `PPO.load()` 只加载 actor/critic/optimizer；新 loader 仅在显式 `adaptive_lr_state` 存在时修复；旧 checkpoint 无该字段时如实报告 `adaptive_lr_consistent=False`。 |
| 若只使用 stock `TelemetryPPO` 而不接入 `DiagnosticTelemetryPPO` 的逐 minibatch 字段 | `UNAVAILABLE` | epoch/minibatch index、phase composition、逐 minibatch values/returns/advantages/kl/lr/policy_std 在 stock `TelemetryPPO.update()` 的内部局部变量中，不暴露；不修改 stock 路径时无法可靠获得，必须使用新子类。新子类已测试全部字段可用；无 phase map 时仅 composition 标 `UNAVAILABLE`。 |
| `value_loss_unclipped` 分段值 | 未记录 | 当前配置 `use_clipped_value_loss=true`；任务要求的 `value_loss` 已记录（实际 clipped loss）；未额外记录 unclipped 分量，避免在数值路径增加额外计算。 |
| torch lr_scheduler 状态 | 不适用 | rsl_rl adaptive 规则不是 `torch.optim.lr_scheduler` 对象；无 scheduler state_dict。新格式用 `adaptive_lr_state` 保存 scalar/param_group lrs/rules/history。若未来引入 scheduler，需要扩展保存。 |

---

## 8. 资源开销估计

本阶段禁止真实仿真/训练，因此以下是基于代码与数据形状的估计，不是实测 profiler 结果：

| 项目 | 估算 |
|---|---|
| Rollout 诊断内存 | 每 iteration 26 个数组，shape `[24,64]`：25 个数值数组×8B + 1 个 `<U16` phase_name ≈ 0.33 MB／iteration；仅启用时存在；关闭时 no-op（0） |
| Rollout 诊断磁盘（未压缩 NPZ） | ≈0.30–0.35 MB／iteration；250 iterations ≈75–85 MB；仅启用时写；压缩会降低磁盘但增加 CPU，本实现选未压缩以最小化训练路径 CPU 开销 |
| Minibatch 诊断内存/磁盘 | 20 行／iteration、约 38 列 → <15 KB／iteration CSV；250 iterations <4 MB；内存仅当前 iteration 行列表（KB 级） |
| 诊断 CPU/GPU 额外开销 | 每 env-step 约 25 次小规模 detach/cpu 复制；每 minibatch 约 4–6 个小张量 CPU 拷贝/同步（values/returns/advantages/old values/policy_std）；本配置每 iteration 20 minibatches → 约 80–120 次同步。Stage1 总耗时约 14.68s/13 iterations（历史 summary），仿真/前向主导；估计诊断全开对总耗时影响较低（粗估 <1–2%），但**未在真实 64-env 仿真中测量**，E0 应实测 `collect_time_s`/`update_time_s` 与 CPU peak RSS。关闭开关时除 Python 分支外无捕获/IO 开销。 |
| 诊断额外 GPU 显存 | 无常驻额外 GPU 分配；只做小张量 `.cpu().numpy()` 临时复制（几十 KB 级），不会显著改变峰值显存 |
| Checkpoint 额外大小 | 新格式在既有 actor/critic/optimizer（历史 model_5 约 4.90 MB、model_0 约 1.67 MB）上增加 `adaptive_lr_state`/`ppo_state`/metadata；若完整保存 20 entries/iter×250 iter=5000 条 adaptive history（每条约 150–250 B 序列化）约 1–1.5 MB（仅当诊断历史完整跟踪时；否则 `UNAVAILABLE`）。每 50 iter checkpoint 增长约 0.2–0.3 MB；不会改变模型主体大小量级。 |
| 离线分析 | 历史 24 steps CSV：毫秒级；未来 250 iterations 全量 NPZ（约 80 MB）读取/统计为秒级 CPU，独立于训练进程。 |

---

## 9. E0/E1/E2 下一阶段受控实验设计建议（仅建议，未执行）

> 以下只是设计建议；**本阶段未启动任何训练/仿真/optimizer update，不会自动进入 E0/E1/E2 或 Stage1.3**。任何训练运行均需用户人工审核并明确批准；保持 GPU 同时最多 3 个训练/仿真进程（Stage 训练建议仅 1 个训练进程）；不修改冻结 Reward v1 权重/定义、GAE、PPO 超参数、LR 规则、hard-stop 阈值、21 项安全 checks、baseline/BAM。若未来需要改动上述任何项，必须列为独立阶段并单独审批，不能在诊断实验中混入。

### E0：观测开启的受控复现（只加可观测性，不改算法）

**目的**：在真实 64-env 环境验证新诊断不改变 Stage1 数值路径，并捕获 iteration 13 首次进入 B_hold 的完整 rollout/minibatch 数据及 hard-stop checkpoint。

- **配置**：与 Stage1 完全相同的授权配置（64 env、training_seed=2001、num_steps_per_env=24、5 epochs/4 minibatches、gamma=0.995、lam=0.95、clip=0.2、adaptive KL desired=0.01、初始 lr=3e-4、max_grad_norm=1.0、Reward v1、Gate4.2 env、Gate4.1 Reward v1/telemetry 数学不变）；只增加诊断开关（rollout+minibatch 开启）和 Stage1.2 checkpoint hook；hard-stop 阈值保持原样（>100 preclip hard stop 等），不绕过、不修改；budget 建议：最大 13 iteration 内预期复现 hard-stop，但若行为不同则按原 hard-stop 自动停止，不自动续训；不自动进入 E1/E2。
- **前置**：完成 Stage1.2 代码接入到新的独立 Stage1.3/E0 trainer（不得修改历史 Stage1 文件）；preflight dry-run 与静态/离线检查通过；确认无其他训练进程；确认历史模型0作为初始点与 Stage1 一致（仅当 E0 目的为精确复现时使用 fresh seed2001 初始状态；不得覆盖历史 model_0，必须写到全新 run 目录）。
- **采集**：每个 iteration 的 rollout NPZ/JSON、minibatch CSV/JSON、iteration telemetry、`model_hardstop_iter13*.pt`（唯一文件名）、阶段 summary/STOP_REASON；同时记录 `collect_time_s`/`update_time_s`/CPU peak RSS/GPU peak memory 以实测开销。
- **通过/失败判据**：
  1. 在进入 B_hold 前（iter1–12）iteration telemetry 与历史 Stage1 对应指标一致（数值容差按确定性复现记录，至少 loss/kl/grad/lr/reward 无诊断引起的系统性偏差；理想为逐 bitwise 参数/telemetry 一致；若环境非确定性导致偏移需明确量化并停止分析）；
  2. iter13 是否仍触发原 `grad_norm_preclip_hard`（不修改阈值）；若触发，确认保存了完整 `adaptive_lr_state` 的 hard-stop checkpoint 且无文件覆盖；
  3. 完整保存 iter13 B_transfer/B_hold 每样本 reward/value/return/advantage 及 20 个 minibatch 逐行记录；
  4. 无 NaN/Inf/OOM/安全终止异常；21 checks 未改。
- **安全/停止**：仅 1 个训练进程；诊断输出写独立新 run dir；hard-stop 后立即停止，不自动 resume；如发现诊断导致数值偏离或文件冲突，立即停止并保留日志，不覆盖。

### E1：E0 数据的离线 phase/逐 minibatch 根因诊断（不训练）

**目的**：只消费 E0 产生的 dump + 历史日志，验证/细化 Stage1.1 的“首次进入 B_hold 后 reward/value-target 分布冲击”假设；不执行任何训练/优化。

- **分析内容**：
  1. 用 `stage1_2_phase_analysis.py` 对 E0 iter13（及前序 iteration）按 phase 输出 sample count、reward_total、11 个 reward component、`value_prediction`、`return_target`、`advantage` 的 mean/std/min/max/P50/P90/P95/P99；重点 B_transfer 与 B_hold 分开；检查 B_hold 首次 step 的 reward jump 与 return_target 尾部（P95/P99/max）；
  2. 连接 `ppo_minibatch_iter0013.csv`：逐 epoch/minibatch 的 phase composition 与 `value_loss`、`critic_pre_clip_grad_norm`、`approximate_KL`、`learning_rate`、policy_std；定位大 value loss/grad 是否集中在含 B_hold 样本的特定 minibatch/epoch；
  3. 检查 `reward_total`（raw）与 `reward_for_gae`（含 timeout bootstrap）是否一致；检查 timeout/done/safety 计数（历史 iter13 为0，E0 应复核）；
  4. 计算 `reward_load` 与 `reward_support_com` 在 B_hold 的 sample-level Pearson r（含 n、散布图/分位表），并在报告中写明**相关不代表因果**：两者都受 `contact_gate` 和同一物理状态（右脚负载、CoM 余量）驱动，且 Reward v1 设计上存在共享门控/共线；不得据此单独断言 support_com 导致 load 或反之；
  5. 比较 raw advantage（`advantage_unnormalized`）与标准化 `advantage`、return_target 与 value_prediction 的残差分布，检验是否由 value target 外推/大幅 reward 跃迁触发 critic MSE 爆炸；检查是否某 minibatch 含极端 return_target 样本。
- **输出**：离线诊断报告（只读数据、图表/表、UNAVAILABLE 标注）；不修改 reward/GAE/PPO/阈值；不执行训练。
- **判据**：能够量化 B_hold 样本在 iter13 的 return target/value/grad 贡献与 minibatch 分布；若数据仍不足，明确标注无法判断的字段，不猜测；给出 E2 是否值得启动的建议。

### E2：仅在 E1 定位后、另行审批的单变量受控实验（默认不启动）

**目的**：验证 E1 提出的最小可干预机制；本阶段仅建议，不执行。

- **原则**：保持 Reward v1 权重/定义、GAE、PPO 超参、LR 规则、hard-stop 阈值、21 checks、BAM/baseline 全部不变；一次只改变**一个**被明确批准的实验变量；新 run 目录、保留所有历史与失败；禁止自动续训/自动进入下一阶段。
- **候选设计（按 E1 证据选择其一，须人工批准）**：
  - E2a（纯离线，优先）：若 E1 显示 `return_target` 尾部/`value_loss` 由 B_hold 奖励阶跃和 load/support_com 共线驱动，先用 E0 原始 dump 做离线重放/敏感性分析（裁剪 return target 范围、移除/缩放单个 reward component 仅用于离线计算 critic MSE，不改实际 Reward v1 文件），量化哪个统计量主导梯度；不训练。
  - E2b（训练侧单变量，若 E1 证明需验证训练动态）：仅在一个明确批准的后续阶段、固定相同 seed/配置下，对单一机制做 A/B（例如：仅诊断复现的独立对照、或经审批的 value target/advantage 稳定性措施），严格保持 Reward v1、GAE、PPO 学习率/adaptive 规则、clip、hard-stop 阈值不变；若任何建议需要修改 Reward v1/GAE/PPO 超参/LR/阈值，应拆分为独立阶段并单独记录理由，不能混入 E2 或 Stage1.2。
  - 禁止：自动降低 hard-stop 阈值、自动关闭 safety、自动从 iter13 从断点恢复、自动启动 +0.008/T12/T10/PPO/真机/Stage2。
- **通过判据（针对被批准的单变量）**：与 E0 对照相比能解释/消除 iter13 critic gradient hard-stop 触发，同时 reward 行为与安全统计无恶化、21 checks 完整可评估；任何不通过或硬停立即停止并保留证据。

---

## 10. 所有安全边界和未解决问题

### 10.1 安全边界（本阶段实际遵守）

- 无 MuJoCo/MuJoCo Warp 仿真进程启动；无 MuJoCo 环境构造；未导入 Gate4.2 训练环境或 Stage1 trainer 运行；无 PPO 训练/恢复；无生产 optimizer update（无任何真实模型/checkpoint 被更新）。
- 未修改 Reward v1 定义/权重、GAE 公式、PPO 超参数、learning rate 规则、hard-stop 阈值、21 项安全 checks、BAM/执行器配置、冻结 baseline、Gate/Stage manifests。
- 未删除、移动、覆盖任何历史 run/checkpoint/report/log/失败；历史 Stage1 `model_0.pt`、`STOP_REASON.json`、summary、报告、Gate4.2C `model_5.pt` 等 SHA 经证据校验不变。
- 未自动进入 Stage1.3 或 E0/E1/E2；所有新文件位于 `golden_rooster_stage2_rl_stage1_2/` 独立目录；Git 工作树 clean，HEAD 未变。
- 所有诊断导出路径使用原子写并拒绝覆盖已有文件；所有导出失败显式抛出异常，未静默吞掉。
- 测试只用合成 toy CPU 张量；无真实环境/真实模型训练。唯一 toy 参数变化来自测试专用 `SyntheticToyOptimizer`（非 `torch.optim`，见第 5 节透明说明），仅用于 Task5 合成对照；未触碰任何项目生产模型/checkpoint。

### 10.2 未解决问题与风险

1. **根因仍未确认**：历史 Stage1 iter13 的样本级 return/value/advantage 和逐 minibatch 数据从未保存，现有 checkpoint 仅 `model_0.pt`（iter0），无法事后重建；Stage1.1 的 reward/value-target 分布冲击仍是最值得验证假设，但需要 E0 捕获真实数据后才能确认。
2. **真实环境集成尚未执行**：本阶段实现了 `DiagnosticTelemetryPPO`/`Stage1_2TrainingHook`/`stage1_2_checkpoint.py` 并通过合成/离线测试，但没有修改冻结 Stage1 trainer，也没有在真实 64-env 环境运行；E0 前必须在一个新授权 trainer 中集成并重新做 preflight/数值对照；真实环境开销、RNG/参数逐 bitwise 等价尚未实测。
3. **`DiagnosticTelemetryPPO.update()` 是复制数学路径**：虽然与冻结 Gate4.1 `TelemetryPPO.update()` 保持相同运算符/调用顺序且有合成对照，但未来 rsl_rl/mjlab 版本或代码变动可能导致复制版本漂移；E0 前应做代码级 diff/测试锁定，并且真实训练中必须对照历史 Stage1 前序 iteration 的 telemetry。
4. **Checkpoint 仍非完整训练状态**：rollout storage 张量内容、精确 MuJoCo/physics 状态、env 内部 episode/auto-reset/controller 状态、历史 adaptive LR per-minibatch history 无法恢复；`load_checkpoint_v2` 明确报告这些 `UNAVAILABLE`，不应被解读为可无损续训。旧格式 checkpoint 无 explicit adaptive state/ppo_state，stock PPO.load 也不恢复 `alg.learning_rate` scalar；新 loader 只对含新字段的 checkpoint 保证一致。
5. **hard-stop checkpoint 时序限制**：`save_hardstop_checkpoint` 设计为 iteration update 完成后保存一致状态；若 update 内部抛异常中断（部分 optimizer step 已发生/部分未发生），无法保证 mid-update 一致 checkpoint；未来 trainer 需在 update 异常处理中明确记录并避免把不一致状态当完整 checkpoint 使用。
6. **历史 `load`/`support_com` 高相关（r=0.9977）不等于因果**：二者共享 contact_gate 与物理/奖励结构，可能由共同变量驱动；离线报告和相关系数输出已附明确非因果 caveat，E1 需用原始 dump 检查分布与机制，不能直接据此做因果干预。
7. **数据格式变更注意**：新 NPZ/CSV/checkpoint 格式版本为 `stage1_2_rollout_diagnostics_v1` / `stage1_2_ppo_minibatch_diagnostics_v1` / `stage1_2_v1`；未来修改字段需保持兼容或在独立版本中记录；旧 Stage1/Gate4.2C restore 工具不认识新字段但可读取旧键，本阶段未改旧工具。
8. **未跑真实 evaluator/21 checks**：因禁止仿真，本阶段只读审计 `eval_stage1.py` 并验证原 21 checks 文件 SHA 未变；E0/E2 的真实 eval 需在获批仿真阶段执行，当前不能宣称新训练/eval 通过 21 checks。
9. **阶段文件位置/仓库边界**：Stage1.2 目录位于 `/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1_2/`（仓库外）；git 中没有新增提交/修改；清单与 SHA 以本目录 `stage1_2_manifest.json` 和证据 JSON 为准。

---

## 附录 A：本阶段关键离线分析结果（历史只读）

历史 Stage1 iteration 13（24 个 rollout 控制步，1536 个 env-step；B_transfer 2 步=128 env-steps，B_hold 22 步=1408 env-steps；`phase_map_exact_without_reset=True`）：

| phase | metric | sample_count（step env-mean rows） | availability | mean | std | min | max | P50 | P90 | P95 | P99 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B_transfer | reward_total | 2 | AVAILABLE | -0.268034815788 | 0.002336323 | -0.270371139 | -0.265698493 | -0.268034816 | -0.266165757 | -0.265932125 | -0.265745219 |
| B_hold | reward_total | 22 | AVAILABLE | 3.994149457 | 0.619400799 | 3.173468828 | 4.893061638 | 3.697531223 | 4.770966053 | 4.871241379 | 4.889511223 |
| B_hold | reward_load | 22 | AVAILABLE | 2.621092775 | 0.107549670 | 2.409291744 | 2.872126818 | 2.630854964 | 2.739016938 | 2.827676082 | 2.863707049 |
| B_hold | reward_support_com | 22 | AVAILABLE | 2.312406475 | 0.002120426 | 2.308003902 | 2.317189693 | 2.312498689 | 2.314815521 | 2.316378915 | 2.317035234 |
| B_transfer / B_hold | value_prediction, return_target, advantage | 2 / 22 | `UNAVAILABLE:rollout_storage_not_saved_in_stage1` | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE | UNAVAILABLE |

全部 9 phase + ALL 的 150 行及所有 11 个 reward component 见 `analysis/STAGE1_2_HISTORICAL_PHASE_STATS.csv`。历史 CSV 是 **step 级 env-mean**（不是 1536 独立样本），表中 `sample_count_kind=step_level_env_mean_rows_not_env_samples`；`env_steps_represented` 对可用行给出（B_transfer 128、B_hold 1408）。

相关系数（step env-mean 级别；不是样本级；描述性，**不代表因果**）：

| phase | n_steps | n_env_steps | Pearson r (reward_load_mean vs reward_support_com_mean) | availability |
|---|---|---|---|---|
| B_transfer | 2 | 128 | UNAVAILABLE（`zero_variance`：两行 load/support 均恒 0） | UNAVAILABLE |
| B_hold | 22 | 1408 | 0.997709854873473 | AVAILABLE |
| ALL | 24 | 1536 | 0.9904896002520013 | AVAILABLE |

注意：此 r 是在 22 个 step env-mean 上计算，不是 1408 个独立样本；B_hold 的 load/support_com 高相关与 reward_v1 的 contact_gate 门控和共享状态变量一致，**不能据此推断因果**。未来 E0 样本级分析将由 `stage1_2_phase_analysis.py` 输出 sample-level 统计与相关性（同样附非因果 caveat）。

Stage1 iter13 只读 telemetry 摘要（与 Stage1.1 已记录历史一致）：`value_loss_mean=1292.5119323730469`、`critic_grad_norm_preclip=447.77040265753806`（mean 65.04142099251385）、`actor_grad_norm_preclip=2.242024245514501`（mean 1.9340688834397768）、`approx_kl_mean=0.01201097717275843`、`approx_kl_max=0.07284770905971527`、`policy_std_mean=0.3036828637123108`、`learning_rate_start=5.062500000000002e-05` → `learning_rate_end=0.0002562890625000001`、`b_hold_env_steps=1408`；`STOP_REASON.json`：`hard_stop=true, reasons=["grad_norm_preclip_hard"], completed_iterations=13, ppo_update_calls=13, optimizer_step_calls=260`。

## 附录 B：证据与日志索引

- 测试日志：`analysis/stage1_2_tests.log`（20 passed）、`analysis/stage1_2_frozen_tests.log`（84 passed）。
- 证据快照：`analysis/stage1_2_evidence_before.json`、`analysis/stage1_2_evidence_after.json`（均 `frozen_assets_all_ok=true`, entries=542）。
- 审计 JSON：`analysis/stage1_2_audit.json`（历史 checkpoint、adaptive LR 表、phase 分析引用、冻结校验摘要；`optimizer_steps_during_audit=0`）。
- 历史 phase 输出：`analysis/STAGE1_2_HISTORICAL_PHASE_STATS.csv`、`analysis/STAGE1_2_HISTORICAL_PHASE_CORRELATIONS.csv`、`analysis/STAGE1_2_HISTORICAL_PHASE_SUMMARY.json`。
- 阶段 manifest（文件 SHA/size，生成于报告之后）：`stage1_2_manifest.json`。
