# GATE42_TELEMETRY_REPORT

日期：2026-12-31  
Gate：Gate 4.2（Gate4.1 Telemetry 接入独立 trainer，无 PPO update 模式验证）  
实现：`residual_trainer_v42.py`（只读使用 Gate4.1 `ppo_telemetry.py`）+ `residual_vec_env_v42.py` 真实 step 日志  
测试：`tests/test_telemetry_integration.py`（3 tests）、`tests/test_simulation_audit.py`（4 tests）  
真实 64env telemetry 目录：`runs/residual0_64env_20261231_110923_seed1001_env64/telemetry/`

> 证据分级：**A** 代码/测试/真实运行日志；**B** 真实仿真观察；**C** 训练更新时的真实 KL/grad/value/EV 分布未验证；**D** 后续建议。

## 1. 集成方式与“绝不 update”保证（A）

- `ResidualTelemetryTrainerV42` 构造冻结 Gate3 架构 actor/critic（`GC.build_actor_critic`，MLP512-256-128 ELU、Gaussian init_std0.3、obs_normalization=True）和 Gate4.1 `TelemetryPPO` + `TelemetryRecorder` + `RolloutStorage`（只分配，不填 transition），但：
  - 从不调用 `PPO.update()`、`PPO.act()`、`process_env_step()`、`compute_returns()`、`optimizer.step()`、`backward()`、`clip_grad_norm_`；
  - `optimizer.step` 被替换为 guard：若误调用会递增 `optimizer_step_calls` 并抛 RuntimeError；实测 `ppo_update_calls=0`, `optimizer_step_calls=0`（所有真实运行/单测）；
  - actor/critic/optimizer state SHA256 每个运行前后严格 comparison，全部 `unchanged=True`（真实 64env 主运行 before/after SHA 见 `summary.json` 与 `telemetry_availability.json`）；
  - 初始化 actor/critic 时使用 `fork` 式保存/恢复 CPU+CUDA torch RNG，避免模型初始化扰动物理 RNG；记录 policy std/entropy 时使用 `actor(obs, stochastic_output=False)` 得到 deterministic mean，再 `actor.distribution.update(mean)` 填充分布，**不采样、不消耗 RNG**（单测断言 `torch.get_rng_state()` 在 trainer init 与 record 前后逐位相等；修复前因 `stochastic_output=True` 消耗 RNG 曾导致 residual=0 轨迹偏离，已修复并保留旧 run 记录）。
- 真实 64env×780 跑步长按 24-step chunks 记录 **33 个 telemetry chunk**（前32 chunk每24步，最后1个12步），对应每个 chunk 的 `num_envs=64, num_steps_per_env=chunk_steps`；termination rate 分母按 chunk 实际 env-steps 计算。

## 2. 无 PPO update 模式下字段可用性（A）

| 字段 | 无 update 真实运行状态 | 来源/口径（与 Gate4.1 audit 对齐） | 64env 真实观测值 |
|---|---|---|---|
| `policy_std_mean/min/max` | **available** | actor deterministic forward + distribution std（Gaussian scalar 14D），每 chunk；不采样 | mean/min/max 全为 **0.300000**（初始值，未更新） |
| `entropy_mean` / `policy_entropy_mean` | **available** | `actor.output_entropy` 14D Gaussian mean，每 chunk | **3.00952**（理论14维std0.3熵≈3.0095） |
| `learning_rate` / `learning_rate_start` | **available** | 初始配置3e-4；无 update 不变化 | 0.0003（全部33 chunks） |
| `actor_obs_normalizer_count` / `critic_obs_normalizer_count` | **available (read-only snapshot)** | 未调用 `update_normalization`；count保持初始0；无伪造更新 | 0（全部33 chunks） |
| normalizer per-dim mean/std + phase 未访问分类 | **available (read-only snapshot)** | Gate4.1 `normalizer_stats_for_model`；59/78维写入 CSV主表列+长表 `normalizer_dims.csv`；visited_phases=set() 显式标记 phase 未访问；std=1、mean=0，`numeric_anomaly=false` | 59+78 dims/ chunk；phase 未访问计数均9（actor/critic） |
| termination reason counts / rates / dominant | **available** | 真实 env step logs 每chunk聚合（`TerminationTelemetry`） | 32 chunks safety/timeout均0（dominant `none`）；最终chunk timeout_count=64、dominant `time_out_780` |
| `safety_termination_count` / `safety_termination_rate_per_env_step` / `per_done_episode` | **available** | safety_count/(64*chunk_steps) 与 safety/(safety+timeout) | 全部 chunks 0.0（0 safety termination） |
| `approx_kl_mean/max/min` | **unavailable** | 需 PPO update 内 forward 新策略对比 old_distribution_params；未执行 | CSV literal `"unavailable"`（非0/非伪造） |
| `actor_grad_norm_preclip` / `critic_grad_norm_preclip` / postclip | **unavailable** | 需 backward/clip；未执行 | literal `"unavailable"` |
| `value_loss_mean` / `value_loss_ema` / `value_loss_rolling20_median` | **unavailable** | 需 PPO update minibatch value loss；未执行 | literal `"unavailable"` |
| `surrogate_loss_mean` / `policy_loss_mean` | **unavailable** | 需 PPO update ratio/surrogate；未执行 | literal `"unavailable"` |
| `explained_variance` | **unavailable** | 需 rollout returns-values（PPO rollout/update路径未执行；避免伪填） | literal `"unavailable"` |
| `normalizer_update` | **unavailable** | 未调用 `update_normalization`（无 PPO 进程） | literal `"unavailable"`，另 `normalizer_state_updated=0` |

- `telemetry_availability.json` 明确列出 `available_fields` 与 `unavailable_fields`（逐字段 reason=`no_ppo_update_no_backward_no_optimizer_step_no_normalizer_update`）；`telemetry_chunks_availability.json` 保存33个chunk逐一可用性/状态；`metrics_telemetry_iteration.csv` 对不可用字段写字符串 `"unavailable"`，绝不以0或假值填充；TensorBoard 只写有限数值标量，跳过不可用字符串。
- Gate4.1 `TelemetryPPO` 的 update 数学一致性（fixed/adaptive synthetic PPO update 与 stock rsl_rl state diff0.0/loss<1e-12）由 Gate4.1 的7项测试继续提供；本阶段 `test_telemetry_integration.py` 3项测试验证无 update 集成、不采样/RNG不变、guard、CSV+长表、unavailable 字段、termination rate 口径、参数不变量。真实训练时启用 update 的 KL/grad/value/EV 尚未产生数据（C）。

## 3. 真实 64env 日志与文件（A/B）

`runs/residual0_64env_20261231_110923_seed1001_env64/telemetry/`：
- `metrics_telemetry_iteration.csv`：33行×380列（含每个 obs dim 的 `actor_norm_mean__*`/`actor_norm_std__*`、`critic_norm_mean__*`/`critic_norm_std__*`、available 标量、unavailable literal strings、termination reason counts/rates/fractions、chunk 元数据）；
- `normalizer_dims.csv`：33×(59+78)=4521行长表（iteration/model/index/obs_name/mean/std/is_phase/phase_name/phase_unvisited/zero_std/finite）；
- `tb/`：真实 `SummaryWriter` event 文件，记录可用标量（含 per-phase normalizer std 曲线）；
- `telemetry_availability.json`、`telemetry_chunks_availability.json`。
- 真实 64env 主运行 termination 汇总：safety_termination_count=0 全程；step780 chunk timeout_count=64（64 env 正常780 timeout/auto-reset），dominant=`time_out_780`；与 `summary.json` 的 64 completed/timeout=True/0 safety 一致。

## 4. 单元测试与回归（A）

`tests/test_telemetry_integration.py`（3 tests）：
1. `test_no_update_trainer_available_and_unavailable_fields`：fake env 2 env；验证 available 字段有限、unavailable 全部 literal `"unavailable"`、CSV/长表/dims、termination rates、`optimizer_step_calls=0`、actor/critic/optimizer state 不变、全局 RNG 在 init/record 前后逐位一致；`finalize()` 写入 availability JSON。
2. `test_optimizer_step_guard_and_multiple_chunks`：2 chunks、iteration递增；故意调用 guarded `optimizer.step()` 会抛异常并计数；state 仍未改变；`assert_no_param_update()` 捕获 guard 事件。
3. `test_trainer_records_termination_rate_zero_and_no_fabrication`：无 termination 时 rate0/dominant `none`；unavailable 字段仍标 unavailable；不出现伪造数值。
`tests/test_simulation_audit.py` 中额外验证真实 64env telemetry CSV 33行/每行 unavailable literal/可用字段>0/normalizer count0/safety rate0/最终timeout64、availability flags无 update/参数不变。

## 5. A/B/C/D 总结

- **A**：独立 trainer 已接入 Gate4.1 Telemetry；无 update 模式下所有要求字段有明确状态（可验证的 available；依赖训练的显式 unavailable，不伪造）；guard 与 SHA 证明 optimizer update=0、actor/critic 参数未改；CSV+长表 normalizer 分维+真实 TensorBoard 可写；RNG 不扰动，保证 residual=0 与冻结基线的控制一致；3+4项相关测试通过（总套件28 passed）。
- **B**：真实64env运行产生33个 chunk 的 policy std0.3/entropy3.0095/lr3e-4/normalizer count0/termination 0/最终timeout64 等真实数据；训练依赖的 KL/grad/value/EV 未产生（符合无 update 约束）。
- **C**：未来获批训练启用 `TelemetryPPO.update` 后，approx KL、grad norm、value loss、surrogate、EV、normalizer 更新分布以及 Gate4 停止规则阈值才可被真实数据验证；目前全部仍为未验证/D。
- **D**：训练阶段直接复用本集成（确保保留 RNG 保护/禁止未批准 update guard，仅在获授权的 trainer 路径启用 update，并继续按 Gate4 协议记录每update字段与可用性元数据；不得将 unavailable 填成数字）。
