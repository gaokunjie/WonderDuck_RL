# GATE41_TELEMETRY_AUDIT

日期：2026-12-30  
Gate：Gate 4.1（PPO 训练可观测性补齐；**仅独立代码实现 + 单元测试 + synthetic/mock PPO update；未运行真实 PPO 训练/环境/仿真**）  
实现：`ppo_telemetry.py`；测试：`tests/test_ppo_telemetry.py`（7 tests）  
参考只读审计：Gate4 `gate4_log_audit.py` / `analysis/gate4_log_audit.json`

> 证据分级：**A** 已由代码/测试证明；**B** 现有 smoke 观察；**C** 未验证训练稳定性/阈值；**D** 建议集成与阈值。  
> 未修改 Gate3 frozen `residual_trainer.py`/`residual_vec_env.py`/`residual_ppo` 配置；新 telemetry 为独立模块，未来需在批准的新 Gate4.1 训练配置中集成。

## 1. 现有 Gate3 smoke 日志缺口（A：Gate4 log audit）

`gate4_log_audit.py` 证明 Gate3 smoke iteration CSV 缺少以下 Gate4 训练前要求字段：
`approx_kl_mean`, `approx_kl_max`, `actor_grad_norm_preclip`, `critic_grad_norm_preclip`, `actor_obs_normalizer_count`, `actor_obs_normalizer_mean_l2`, `actor_obs_normalizer_min_std`, `critic_obs_normalizer_count`, `critic_obs_normalizer_mean_l2`, `critic_obs_normalizer_min_std`, `value_loss_ema`, `policy_entropy_mean`；同时没有 post-clip grad norm、normalizer 分维统计/未访问 phase 区分、explained variance、逐原因 termination rate。

B（smoke 10iter 观察）：`action_std_mean=0.304±0.0012`、`loss_entropy=3.186±0.057`、`loss_value=282.9±187.5 (max622.4)`、`loss_surrogate=-0.0090±0.0178`、`learning_rate=5.52e-5±7.49e-5 (1e-5–2.56e-4)`；checkpoint normalizer count 7680→15360，phase B_hold 等未覆盖导致部分 dim std=0；无 KL/grad/normalizer 日志，不能据此验证训练稳定性。

## 2. 新独立实现与不改变 PPO 数学的保证（A）

- `TelemetryPPO(PPO)` 继承 rsl_rl 5.0.1 `PPO`，重写 `update()` 的非 recurrent、单设备、`rnd=None`、`symmetry=None` 路径（与 Gate3/Gate4 T15 配置一致）；其他配置（multi-GPU/recurrent/rnd/symmetry）显式抛 `NotImplementedError`，绝不静默改变数学。
- 复制官方 update 的 forward/ratio/clipped surrogate/value loss/entropy/optimizer.zero_grad/backward/clip 顺序/Adam step/adaptive LR 分支；额外计算在 `torch.inference_mode()` 或 `torch.no_grad()` 下进行，不消耗 RNG、不修改梯度/优化器状态。
- **Mock/synthetic math invariance 测试（A）**：`tests/test_ppo_telemetry.py::test_telemetry_ppo_math_identical_to_stock_ppo` 参数化 fixed(lr=1e-4, desired_kl=None) 与 adaptive(desired_kl=0.01)：
  - 构造 4 env × 6 steps、actor obs59D / critic78D、action2D、MLP hidden8、2 epochs × 2 minibatches 的 synthetic rollout（只用 CPU 随机张量，不 import env/trainer，无仿真）；
  - 同种子初始化/同 RNG 下 stock PPO vs TelemetryPPO update：loss dict `value/surrogate/entropy` 差 <1e-12；actor_state_dict max diff **0.0**；critic_state_dict max diff **0.0**；optimizer state tensors 完全相等；learning_rate 相等；
  - 测试证明数学更新不变仅是这一 synthetic 配置下；未来 rsl_rl 升级必须重跑测试/保持版本 pin（风险 R41-3）。
- 尚**未**集成进 Gate3 frozen trainer/env（不允许改冻结文件）；未来批准训练前需在新独立 trainer 中实例化 TelemetryPPO/Recorder 并再跑一次 preflight（D，非本阶段）。

## 3. 字段、统计口径、采样频率（A 实现定义）

频率统一：**每次 PPO update（即每个 training iteration）记录一行**；T15 Gate4 配置 `num_envs=64, num_steps_per_env=24, num_learning_epochs=5, num_mini_batches=4` → 每次 update 20 个 minibatch（每 minibatch 384 transitions），每 env step 64 samples 用于 normalizer。

| 字段 | 口径/计算定义 | 频率/聚合 | 备注 |
|---|---|---|---|
| `approx_kl_mean` | 每个 minibatch 在更新前 forward 当前策略后，`actor.get_kl_divergence(batch.old_distribution_params, distribution_params)`（同官方 adaptive KL 公式，与 Gaussian distribution 一致），取该 minibatch 所有元素 KL 的均值；update 内对 20 个 minibatch 等权平均（minibatch等大，等价样本均值） | 每 update | `approx_kl_min`/`approx_kl_minibatch_count` 同时记录；fixed lr 下亦计算，仅 inference |
| `approx_kl_max` | 同一 update 所有 minibatch 所有元素 KL 的最大值（不是 minibatch 均值最大） | 每 update | 与 Gate4 max>0.10 review 对齐 |
| `actor_grad_norm_preclip` | `loss.backward()` 后、任何 clip 前，actor 所有有 grad 参数的全局 L2 norm `sqrt(sum(g^2))`；跨 20 minibatch 取 **max**；`_mean` 取均值 | 每 update | 也可看 `critic_grad_norm_preclip`、combined `grad_norm_preclip_max` |
| `actor_grad_norm_postclip` | 同一 minibatch 在官方 `nn.utils.clip_grad_norm_(parameters(), max_grad_norm=1.0)`（actor 后 critic，与官方同顺序）后、optimizer.step 前计算全局 L2 norm；跨 minibatch max/mean | 每 update | 测试中 postclip≤1.0 |
| `policy_std_mean/min/max` | `actor.output_std`（Gaussian std_param；std_type=scalar 时按参数/维度取扁平均值/极值）在 update 后 | 每 update | Gate3 已有 action_std_mean；新增 min/max 检查维度 collapse |
| `entropy_mean` / `policy_entropy_mean` | `actor.output_entropy` 在 batch 上均值；跨 minibatch/epoch 平均，与 PPO loss_entropy 相同；两个字段别名 | 每 update | 与旧 `loss_entropy` 一致 |
| `value_loss_mean` | PPO clipped value loss 每 minibatch mean 的 update 均值（`loss_dict["value"]`） | 每 update | 另有 `value_loss_last_minibatch`、recorder EMA(alpha=0.1) `value_loss_ema`、`value_loss_rolling20_median` |
| `surrogate_loss_mean` / `policy_loss_mean` | PPO clipped surrogate loss (`max(-A r, -A clip(r))` mean) update 均值；两者别名（本 PPO 中 policy loss 即 surrogate） | 每 update | 与 `loss_dict["surrogate"]` 一致 |
| `learning_rate` / `learning_rate_start` | update 结束时所有 param_group 使用的 `self.learning_rate`（adaptive 可能改动）；start 为 update 前值 | 每 update | fixed lr 时两者相等 |
| `explained_variance` | update 开始前对 storage `returns` 与 `values` flatten：`1 - Var(returns-values)/Var(returns)`（unbiased=False）；Var(returns)<=1e-12 时全零误差给1、否则0 | 每 update | 用同一 rollout 的 old value/returns；不是训练后新 value |
| `actor_obs_normalizer_count` / `critic_...` | `obs_normalizer.count`（EmpiricalNormalization 累计样本数，每 env step +64；T15每update +1536）；`mean_l2` 为 mean 向量 L2（double），`std_mean/std_min/std_max`、`min_std`；**`min_std_nonphase`** 仅非 phase 维；`min_std_excluding_unvisited_phase` 排除未访问 phase 维 | 每 update | 另写全 59/78 维 per-dim mean/std 到 CSV/TB；见§4 |
| `actor_obs_normalizer_unvisited_phase_dim_count` / `zero_std_nonphase_dim_count` / `numeric_anomaly` | phase 维=actor/critic obs index 48–56 inclusive（共9维，slice 48:57）；未访问 phase 维（显式 visited_phases 不含或 mean≈0&std≈0 推断）std=0 **不算 numeric anomaly**；非phase std=0 单列 `zero_std_nonphase` 信息；NaN/Inf 才置 `numeric_anomaly=true` | 每 update | 测试覆盖未访问 phase/常量非phase/NaN |
| `safety_termination_count` / `safety_termination_rate_per_env_step` | 每 rollout `safety_termination_count = Σ_step safety_termination_count`；率=`safety_count/(num_envs*num_steps_per_env)`（T15=1536 steps） | 每 update/rollout | 与 Gate4 review >5% 对齐 |
| `safety_termination_rate_per_done_episode` / `timeout_rate_per_done_episode` | `safety/(safety+timeout)` 与 `timeout/(safety+timeout)`；分母为本次 rollout done 事件（无 done ->0） | 每 update/rollout | 补充口径，避免小规模早期差异 |
| `termination_reason_counts_*` / `term_reason_count_*` / `term_rate_*` / `term_fraction_*` / `dominant_termination_reason` | 汇总每步 `term_<reason>_count` 与 timeout（`time_out_780`）；rate=/env_steps，fraction=/total reasons，dominant=argmax count；无则 `none` | 每 update/rollout | 逐原因（tilt/slip/contact loss/reimpact/soft/torque/sat/nonfinite/timeout 等） |
| `value_loss_ema` / `value_loss_rolling20_median` | Recorder 维护 EMA alpha=0.1；rolling 最近20 update 中位数 | 每 update/recorder | 用于 Gate4 stopping rule 的 rolling/EMA 参照 |

## 4. Normalizer 观察维度查看与未访问 phase 正确处理（A）

- **per-dim**：`normalizer_stats_for_model` 返回 59/78 维列表（name/index/mean/std/is_phase/phase_name/phase_unvisited/zero_std/finite）；`obs_names` 使用 Gate2 契约：
  - actor 59：base_ang_vel3 + projected_gravity3 + joint_pos_rel14 + joint_vel14 + last_residual14 + phase_one-hot9（索引48–56）+ sA + sB；
  - critic 78 = actor 59 + privileged19（base_lin_vel3, com_rel_home3, com_vel_fd3, foot_contact_count2, foot_normal_force_bw2, foot_min_z4, other_contact_count1, self_collision_found1）。
- `TelemetryRecorder.record()` 写入：
  - 主 CSV `metrics_telemetry_iteration.csv`：标量摘要 + 每个观测维度的 `actor_norm_mean__<name>`、`actor_norm_std__<name>`、`critic_norm_mean__<name>`、`critic_norm_std__<name>` 列（约 300+ 列，可按维度查看）；
  - 长表 `normalizer_dims.csv`：每 update 每 model 每 dim 一行（iteration/model/index/obs_name/mean/std/is_phase/phase_name/phase_unvisited/zero_std/finite），便于筛选/画图；
  - TensorBoard：所有标量字段 `Telemetry/<field>`，并额外记录 actor/critic 各 phase 维 std 曲线 `Telemetry/normalizer_std/<model>/phase_<name>`；测试用真实 `SummaryWriter` 验证生成 event 文件。
- **未访问 phase std=0 不误报**：测试 `test_obs_dimension_names_and_normalizer_phase_classification` 构造仅 init phase 的 59D 归一化样本：8个未访问 phase dim std=0 被标记 `phase_unvisited=True`、`unvisited_phase_dim_count=8`，`numeric_anomaly=False`；常量非phase维（base_ang_vel_x）进入 `zero_std_nonphase_dims` 而不是 numeric anomaly；把 mean 人工改 NaN 后 `numeric_anomaly=True` 且 `numeric_anomalies` 含该维。
- **建议停止规则口径更新（D）**：原“非phase连续维min_std<1e-4”应读 `actor_obs_normalizer_min_std_nonphase`（或 `_min_std_excluding_unvisited_phase`），避免把未访问 phase 的 std=0 误判；若 phase 已访问但恒定（one-hot恒1）也需与异常区分（字段 `visited_phase_zero_std_dim_count` 单独记录）。normalizer count 期望 `iteration*num_envs*num_steps_per_env` 累计（T15每iter+1536，从初始0；resume时按checkpoint count续）。

## 5. Termination telemetry 口径与测试（A）

- `TerminationTelemetry.observe(...)` 从每 rollout 计数计算：`safety_termination_rate_per_env_step`、`..._per_done_episode`、timeout率、逐原因计数/率/占比、dominant reason。
- `aggregate_step_logs()` 可直接聚合 Gate3 风格 step log rows（`safety_termination_count`, `timeout_count`, `term_*_count`），不 import env/code。
- 测试 `test_termination_telemetry_definitions`：64env×24步、safety=2、timeout=1、reasons tilt1+slip1 → per_env_step=2/1536、per_done=2/3、timeout率=1/3、time_out_780 count=1、fraction=1/3；zero done 不除零；step log 聚合正确。
- 口径明确：`safety_termination_rate_per_env_step` 是 Gate4 “单rollout safety_termination_count/(64*24)>5%” 使用的量；`per_done_episode` 是补充；两者不混用。

## 6. CSV/TensorBoard 与测试结果（A）

测试：`tests/test_ppo_telemetry.py` 共 7 tests 全部 PASS（总套件 33 passed）：
1. `test_telemetry_ppo_math_identical_to_stock_ppo[fixed-None]`
2. `...[adaptive-0.01]`
3. `test_obs_dimension_names_and_normalizer_phase_classification`
4. `test_termination_telemetry_definitions`
5. `test_recorder_csv_tensorboard_and_per_dim_normalizer`（fake writer + CSV/长表检查）
6. `test_recorder_actual_tensorboard_writer`（真实 SummaryWriter event 文件）
7. `test_unsupported_configs_fail_explicitly`

- Synthetic telemetry 样例（不是训练数据）：fixed/adaptive 均产生有限 `approx_kl_mean=0.0691`, `approx_kl_max=0.4017/0.4023`, `actor_grad_norm_preclip=6.7698/6.7662`, `actor_grad_norm_postclip≈1.0`, `policy_std_mean≈0.300`, `value_loss≈0.392`, `entropy≈0.4306`, `explained_variance≈-0.0777`, normalizer count=24（4env×6steps），actor/critic dims 59/78；这些只证明链路/字段计算，**不是训练稳定性或阈值验证**（合成随机数据 KL 不代表真实 T15）。
- 记录器 `record()` 对 `iteration` 字段保护（termination dict 中 iteration 不覆盖主 iteration），value_loss_ema/rolling 中位数、per-dim 列、long CSV、TB 标量均测试。
- 真实训练集成仍需将 `TelemetryPPO` 与 `TelemetryRecorder` 接入未来批准的新 trainer，并按 env `extras`/step logs 调 `TerminationTelemetry`；本阶段只交付独立模块与 testing，不改 Gate3 frozen 代码，未启动训练。

## 7. A/B/C/D 总结

- **A**：缺失日志字段已明确；新独立 `ppo_telemetry.py` 实现全部要求字段（approx KL、pre/post grad norm、actor/critic normalizer count/per-dim mean/std、policy std、entropy、value loss、surrogate/policy loss、lr、explained variance、termination reason/safety rate）；每 update 口径/频率定义清晰；未访问 phase std=0 不误报；CSV+真实 TensorBoard 写入测试；fixed/adaptive synthetic PPO update 与 stock rsl_rl 数学一致（参数差0.0/loss差<1e-12）；7 tests PASS。
- **B**：旧 smoke 观察值只作尺度参考；新 telemetry 在 synthetic 数据上验证链路，尚未在真实 T15 rollout 产生数据。
- **C**：真实 T15 的 KL/grad/normalizer/EV/淘汰率分布未知；新 reward 的 reward scale 变化也会改变 value loss；阈值未验证。
- **D**：训练前需将 telemetry 集成到未来批准的独立 trainer/env（含 slot mask 日志、terminal checklist 累加器）并获批；停止规则阈值仍为临时建议；本阶段未启动训练/仿真。
