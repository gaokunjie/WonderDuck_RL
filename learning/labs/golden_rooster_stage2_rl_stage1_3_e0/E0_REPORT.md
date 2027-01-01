# E0 报告：原始 Stage 1 配置下的可观测性受控复现

- 报告生成路径：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1_3_e0/E0_REPORT.md`
- 运行目录：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1_3_e0/runs/e0_stage1_repro_13it_seed2001_20261231_124240`
- 配置：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1_3_e0/e0_config.yaml`（SHA256 `81dfca052b477bd74e1b7c5186455cd9e7b17807298a492c94c5507a17eeb5c4`）
- 状态：**`hard_stopped` / `diagnostic_abort`**
- 已完成 iteration：**1 / 13**；PPO update calls：**1**；optimizer step calls：**20**
- 原始 hard-stop 阈值：**未触发**（`original_hard_stop=false`）；本次中止由预先设定的历史 Stage 1 数值偏差保护条件触发（`diagnostic_abort=true`），随后按授权要求立即停止，未重启、未续跑、未修改算法或阈值。
- 训练进程退出码：`3`；总墙钟时间：1.27489 s；CPU 峰值 RSS：8301.19 MiB；GPU 峰值 allocated：31.4121 MiB / reserved：60 MiB。

## 0. 执行摘要与关键结论

1. **授权使用情况**：只启动了 1 个真实训练进程（`e0_train.py`，单进程），预算上限 13 iterations；实际执行 1 个 iteration（1 次 PPO update、20 次 optimizer step）后，在 iteration 1 末尾预注册的历史数值偏差保护条件触发，进程立即结束（退出码 3）。未启动独立 evaluator，未自动重试/续跑，未进入 E1/E2/Stage1.3，未连接真机。
2. **数据可观测性交付**：iteration 1 的 rollout 样本级 NPZ/JSON（1536 样本、24 steps × 64 envs）、20 个 minibatch 的 CSV/JSON、iteration telemetry、20 条 adaptive LR 历史、`model_0.pt` / `model_1.pt` / `model_hardstop_iter1.pt`、阶段耗时与资源采样均已保存并通过审计。所有字段均可用，`unavailable_fields={}`；唯一缺失来自运行过早停止导致的 iteration 2–13 / B_transfer / B_hold 数据（明确标 UNAVAILABLE，不伪造）。
3. **数值偏差事实**：E0 与历史 Stage 1 在 iteration 1 的 393 个共同数值字段中有 161 个超出 1e-6 相对保护阈值；最大绝对差 `actor_grad_norm_preclip` = 0.0294518，最大相对差 1.423%；13 个共同字符串字段全部一致。保护条件因此在 iteration 1 触发中止。
4. **初始状态完全一致**：E0、历史 Stage 1、历史 Gate4.2C 三者的 `model_0` actor/critic/optimizer/probe_obs/probe_actor_output/RNG 状态逐张量完全一致（最大 probe 差 0.0）。因此偏差不是初始化、随机种子或模型构建差异造成的。
5. **基线非位级可复现证据**：同配置/同 seed 的 **Gate4.2C smoke（stock TelemetryPPO，未启用 Stage1.2 诊断）** 与 **Stage 1** 虽然初始 `model_0` 与 RNG 状态完全一致，但 iteration 1 第 1 步的物理量 `right_load_bw_mean` 已相差 0.000156403 N；E0 与 Stage 1 第 1 步相差 9.155e-05 N，落在基线跨运行差异量级之内（甚至更小）。这说明 MuJoCo Warp/GPU 环境 step 在真实运行中存在非位级可复现差异，不能仅凭该偏差判定是诊断代码改变 PPO 数学路径；但受单进程预算与中止规则限制，无法通过重跑将诊断特异性贡献完全隔离，因此 E0 保持中止状态并提交人工审核，未自行修正或重跑。
6. **未完成项**：因 iteration 1 即停止，**未采集到 iteration 13，也未采集到 B_transfer/B_hold 阶段样本**；重点验收 3–7 中依赖 iteration 13 / B_hold 的部分均为 `NOT COLLECTED`，不能对原始 Stage 1 iteration 13 异常作最终根因验证。

## 1. 授权、命令与配置

### 1.1 执行命令与进程边界

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl && uv run python /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1_3_e0/e0_train.py --config /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1_3_e0/e0_config.yaml --run-dir /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1_3_e0/runs/e0_stage1_repro_13it_seed2001_20261231_124240
```

- 单进程运行；运行结束后进程扫描无训练/仿真残留（`training_or_sim_process_scan.matches=[]`）。
- `eval_interval=0`，未启动独立评测（不额外占用仿真进程/GPU）。
- 使用冻结 Gate4.2 `ResidualVectorEnvV42` 与冻结 Reward v1（`reward_version=gate41_reward_v1`）；未修改 Reward v1、GAE、PPO 超参、adaptive LR 规则、hard-stop 阈值、21 项原始 safety checks、baseline/BAM/执行器配置。
- E0 目录位于仓库外实验区（`learning/labs/...`），未修改/覆盖任何历史 Stage1 run、checkpoint、报告或 Stage1.2 交付物。

### 1.2 配置与历史 Stage 1 的一致性

- 预检：`preflight_ok=True`；与 Stage 1 配置比较的 **未授权差异列表为空**（`unexpected_differences={}`）。
- 允许的差异项仅包括：checkpoint_interval, diagnostic_minibatch_enabled, diagnostic_rollout_enabled, eval_interval, gate, historical_comparison_guard_tolerance, max_iterations, source_stage1_config, source_stage1_run_dir, source_stage1_telemetry_csv, stage。
- Stage 1 配置 SHA256：`0c577d40b6263798bcb3b392c5e4c0316d7ecb0cc6d3ebd67cf3ab4cb87db5f2`；E0 配置 SHA256：`81dfca052b477bd74e1b7c5186455cd9e7b17807298a492c94c5507a17eeb5c4`。
- 核心配置严格复现：64 envs、training seed 2001、num_steps_per_env=24、5 learning epochs、4 minibatches、gamma=0.995、lam=0.95、clip=0.2、adaptive KL desired=0.01、initial LR=3e-4、max_grad_norm=1.0、冻结 Reward v1、冻结 Gate4.2 env、原始 hard-stop 阈值。
- E0 仅增加：Stage1.2 rollout diagnostics（开启）、minibatch diagnostics（开启）、iteration/hard-stop checkpoint v2、逐 iteration 历史 telemetry 偏差保护（仅观测与中止，不改变算法数值）。

### 1.3 训练耗时、CPU RSS、GPU 显存与每阶段时间

| 指标 | 值 |
|---|---|
| total_time_s | 1.27489 |
| init_checkpoint_time_s | 0.0112398 |
| iteration total_iter_s | 1.27483 |
| rollout_s | 1.10161 |
| compute_returns_s | 0.00161934 |
| diag_finalize_s | 0.000156164 |
| ppo_update_s | 0.120063 |
| diag_export_s | 0.00250125 |
| telemetry_s | 0.0223327 |
| checkpoint_s | 0.0101326 |
| hardstop_save_s | 0.00970817 |
| CPU RSS end / HWM (MiB) | 8300.32 / 8300.32 |
| CPU peak RSS (MiB) | 8301.19 |
| GPU allocated/reserved end (MiB) | 25.501 / 60 |
| GPU max allocated/reserved (MiB) | 31.4121 / 60 |

阶段级资源采样（`timing/stage_resources.csv` 摘要）：

| stage | wall_time_s | delta_s | rss_mb | rss_hwm_mb | gpu_alloc_mib | gpu_reserved_mib | gpu_max_alloc_mib |
|---|---|---|---|---|---|---|---|
| iter_start | 1.192e-06 | 1.192e-06 | 8154.17 | 8187.62 | 12.4565 | 28 | 17.0464 |
| rollout_done | 1.10205 | 1.10205 | 8201.81 | 8201.81 | 12.7593 | 30 | 21.0771 |
| compute_returns_done | 1.10404 | 0.00199485 | 8201.83 | 8201.83 | 12.7593 | 30 | 21.0771 |
| diag_finalize_done | 1.10453 | 0.000489235 | 8201.86 | 8201.86 | 12.7593 | 30 | 21.0771 |
| ppo_update_done | 1.22494 | 0.120407 | 8297.86 | 8297.86 | 25.501 | 60 | 31.4121 |
| diag_export_done | 1.22782 | 0.00287938 | 8298.29 | 8298.29 | 25.501 | 60 | 31.4121 |
| telemetry_done | 1.25047 | 0.0226526 | 8298.95 | 8298.95 | 25.501 | 60 | 31.4121 |
| iteration_checkpoint_done | 1.26348 | 0.0130064 | 8300.26 | 8300.26 | 25.501 | 60 | 31.4121 |
| hardstop_checkpoint_done | 1.27357 | 0.0100889 | 8300.32 | 8300.32 | 25.501 | 60 | 31.4121 |
| iter_end | 1.27396 | 0.000392675 | 8300.32 | 8300.32 | 25.501 | 60 | 31.4121 |

> 说明：诊断开关开启下的计时包含只读捕获/导出/每 iteration checkpoint 的开销。历史 Stage 1 iteration 1 collect_time=1.0866 s、update_time=0.1140 s；E0 对应 `collect_time_s_stage1_compatible` / `update_time_s_stage1_compatible` 见 `timing/iteration_timing.csv`（分别为 1.10205 s / 0.120063 s），差异主要来自每步只读诊断复制与 CPU/GPU 同步，未观察到明显内存量级增长（RSS 与历史 Stage 1 约 8.1 GiB 同量级）。

## 2. 冻结资产与安全边界校验

- 证据 before：`analysis/e0_evidence_before.json`，SHA256 `fb637643e79ea9858edd7b86cf84e0106caabe9f9370bbe218debf1cb28bbcc6`
- 证据 after：`analysis/e0_evidence_after.json`，SHA256 `545c717d93229f82ec5c632aae26f38f5ceb80b9a2c57c46a6ee332a8bd4b44b`
- 两次校验结果：`frozen_assets_all_ok=True` / `True`；覆盖 manifest 条目 **542** / **542**，全部一致。
- Git 分支 `golden-rooster-stage1`，HEAD `e4e40259331de2623381262ff385626ddfae1520`（训练前后一致），工作树 clean（`''`）。

| manifest | manifest_sha匹配 | 文件数 | 变更数 | manifest_sha256 |
|---|---|---|---|---|
| gate1 | True | 12 | 0 | 2490d029b53af92ce581f95c1a98d914db573cf7b6af2241a7b958b14b5c97d0 |
| gate2 | True | 35 | 0 | 1285f2f39e1806770eb30e212612e92c85d84f3588c11cfc2ca612598997cbfc |
| gate3 | True | 42 | 0 | ce6819dfef16c6f7848b50f86a7e0621d75908694da13f7d8df893f6b4063f13 |
| gate4 | True | 11 | 0 | 4099a39428497ad145472e0f7f2faca67237fe701f46c439873c3db4e7d29dd4 |
| gate41 | True | 25 | 0 | d1ffac9e48d010dc6a5857dbea114881051f9d576be16b900061842d855107a3 |
| gate42 | True | 246 | 0 | 43d0e2ed3b4c59fbe06c5cfe5e2629a0b7133d9f6081303c4efa108b00258d5d |
| gate42c | True | 92 | 0 | 1824bfcdc2e7b95981540991b769ac7564549c1e2aaa21dc5b6a038ab080cc8a |
| stage1 | True | 79 | 0 | 51d650a9cf4ea1633a195d41035821a754cdc1677991c19493b4ad208a1a50df |

- Stage 1.1 保留校验：`stage1_1_preserved.ok=True`，文件数 17。
- 21 项原始 safety checks 文件：`evaluator.py`、`terminations.py` 的 SHA 与 Gate2 manifest 一致（均 `ok=True`）。
- Stage 1 历史 run 关键文件 SHA 全部未变（`stage1_historical_run_artifacts` 全部 `ok=True`）。
- Stage 1.2 交付物未变：`stage1_2_manifest.json` SHA `dcd912844bafc9a9c3b0935c76463159cb1b79860c27bd841c9410576d43450f`；`STAGE1_2_REPORT.md` SHA `4506825cf0de9bcae0542864c22213f73d7310a0f033224f6f7988647527f02c`。
- 未修改/覆盖历史 Stage 1 `model_0.pt`、Gate4.2C `model_5.pt` 或任何历史 checkpoint；E0 全部新文件位于独立目录。

## 3. 可观测性原始数据（iteration 1）

### 3.1 原始文件清单

| 文件（相对 run_dir） | 大小 bytes |
|---|---|
| telemetry/metrics_telemetry_iteration.csv | 20315 |
| telemetry/normalizer_dims.csv | 11012 |
| logs/metrics_step.csv | 12469 |
| training_metrics.csv | 20946 |
| reward_components.csv | 762 |
| adaptive_lr_history.json | 5626 |
| timing/iteration_timing.csv | 613 |
| timing/stage_resources.csv | 1398 |
| diagnostics/rollout/rollout_samples_iter0001.npz | 412252 |
| diagnostics/rollout/rollout_samples_iter0001.json | 6508 |
| diagnostics/minibatch/ppo_minibatch_iter0001.csv | 16391 |
| diagnostics/minibatch/ppo_minibatch_iter0001.json | 2369 |
| diagnostics/historical_comparison/compare_iter0001.json | 41606 |
| checkpoints/model_0.pt | 1678325 |
| checkpoints/model_1.pt | 4911717 |
| checkpoints/model_hardstop_iter1.pt | 4913680 |
| summary.json | 56252 |
| STOP_REASON.json | 1624 |
| config.json | 2090 |
| run_meta.json | 18396 |

### 3.2 Rollout 样本级诊断

- 格式：`stage1_2_rollout_diagnostics_v1`；iteration=1，num_envs=64，num_steps=24，num_samples=1536；`unavailable_fields={}`。
- 字段时序（metadata `field_timing`）：pre-GAE 包含 `env_id, rollout_step, global_step, phase_id, phase_name, reward_total, reward_<11 components>, value_prediction, done, timeout, safety_termination, episode_step`；`reward_for_gae` 为 stock timeout bootstrap 后的 storage reward（pre-GAE 阶段、在 GAE 前写入）；post-GAE 包含 `advantage, return_target, advantage_unnormalized`。`value_prediction=V(s_t)`；`advantage` 是 PPO 实际使用的全局标准化后值（`normalize_advantage_per_mini_batch=false`）。
- 本次 iteration 1：全部 1536 样本 `phase_name=init`（episode_step 1–24）；done=0，timeout=0，safety_termination=0。**B_transfer / B_hold 阶段在本 iteration 无样本**（episode 尚未进入对应相位）。

Phase=`init`（=ALL）样本级关键指标统计（来自 `analysis/E0_PHASE_STATS_ITER1.csv`）：

| metric | n | availability | mean | std | min | max | P50 | P95 | P99 |
|---|---|---|---|---|---|---|---|---|---|
| reward_total | 1536 | AVAILABLE | -0.0292649 | 0.0348227 | -0.264904 | -0.00482181 | -0.0215677 | -0.0105601 | -0.00792772 |
| reward_load | 1536 | AVAILABLE | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| reward_support_com | 1536 | AVAILABLE | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| reward_angvel | 1536 | AVAILABLE | -0.0100823 | 0.0358651 | -0.252032 | -5.401e-08 | -0.000139655 | -1.400e-06 | -2.956e-07 |
| reward_slip | 1536 | AVAILABLE | -0.00149502 | 0.000314107 | -0.00250378 | -0.000768009 | -0.00149451 | -0.000963519 | -0.000877416 |
| reward_residual_smooth | 1536 | AVAILABLE | -0.0176876 | 0.00679366 | -0.0536558 | -0.00319463 | -0.017199 | -0.00772952 | -0.00502549 |
| value_prediction | 1536 | AVAILABLE | 0.0438838 | 0.042416 | -0.110446 | 0.198318 | 0.0451415 | 0.113173 | 0.141174 |
| return_target | 1536 | AVAILABLE | -0.140322 | 0.11627 | -0.647288 | 0.100312 | -0.131763 | 0.0279895 | 0.0695577 |
| advantage | 1536 | AVAILABLE | 9.758e-08 | 0.999674 | -4.36597 | 2.31966 | 0.0843055 | 1.44185 | 1.87518 |

B_transfer / B_hold：`sample_count=0`，全部指标 `availability=UNAVAILABLE:no_samples`，所有统计字段字面量 `UNAVAILABLE`（未伪造）。

- `reward_total` 样本级 mean=-0.0292649；`value_prediction` mean=0.0438838；`return_target` mean=-0.140322、std=0.11627、P95=0.0279895、P99=0.0695577、max=0.100312；`advantage` mean=9.758e-08、std=0.999674。
- 原始读取/统计：`reward_total` 等于 11 个 Reward v1 原始分量之和（init 阶段仅 `reward_angvel`、`reward_slip`、`reward_residual_smooth` 非零；其余分量在本阶段为 0）。

### 3.3 Reward 分量样本级均值（iteration 1, phase=init, N=1536）

| 指标 | n | availability | mean | std | min | max | P95 | P99 |
|---|---|---|---|---|---|---|---|---|
| reward_total | 1536 | AVAILABLE | -0.0292649 | 0.0348227 | -0.264904 | -0.00482181 | -0.0105601 | -0.00792772 |
| reward_load | 1536 | AVAILABLE | 0 | 0 | 0 | 0 | 0 | 0 |
| reward_peak_single | 1536 | AVAILABLE | 0 | 0 | 0 | 0 | 0 | 0 |
| reward_peak_roll10 | 1536 | AVAILABLE | 0 | 0 | 0 | 0 | 0 | 0 |
| reward_support_com | 1536 | AVAILABLE | 0 | 0 | 0 | 0 | 0 | 0 |
| reward_posture | 1536 | AVAILABLE | 0 | 0 | 0 | 0 | 0 | 0 |
| reward_angvel | 1536 | AVAILABLE | -0.0100823 | 0.0358651 | -0.252032 | -5.401e-08 | -1.400e-06 | -2.956e-07 |
| reward_soft_margin | 1536 | AVAILABLE | 0 | 0 | 0 | 0 | 0 | 0 |
| reward_slip | 1536 | AVAILABLE | -0.00149502 | 0.000314107 | -0.00250378 | -0.000768009 | -0.000963519 | -0.000877416 |
| reward_torque_sat | 1536 | AVAILABLE | 0 | 0 | 0 | 0 | 0 | 0 |
| reward_residual_smooth | 1536 | AVAILABLE | -0.0176876 | 0.00679366 | -0.0536558 | -0.00319463 | -0.00772952 | -0.00502549 |
| reward_return | 1536 | AVAILABLE | 0 | 0 | 0 | 0 | 0 | 0 |

### 3.4 load 与 support_com 样本级相关性（含非因果声明）

| phase | n_samples | n_finite_pairs | pearson_r | availability | unavailable_reason |
|---|---|---|---|---|---|
| init | 1536 | 1536 | UNAVAILABLE | UNAVAILABLE:zero_variance | zero_variance |
| B_transfer | 0 | 0 | UNAVAILABLE | UNAVAILABLE:no_samples | no_samples |
| B_hold | 0 | 0 | UNAVAILABLE | UNAVAILABLE:no_samples | no_samples |
| ALL | 1536 | 1536 | UNAVAILABLE | UNAVAILABLE:zero_variance | zero_variance |

> **相关性与因果声明**：Pearson r 仅描述变量之间的统计关联，**不代表因果关系**；`reward_load` 与 `reward_support_com` 同受 contact gate 与共享物理状态影响，即使可计算高相关也不表示一个变量导致另一个变量。本次 iteration 1 的 init 阶段两分量均为常数 0（方差为 0），因此协议正确返回 `UNAVAILABLE:zero_variance`；B_transfer / B_hold 无样本，返回 `UNAVAILABLE:no_samples`。历史 Stage 1 的 step env-mean r=0.99771 仅为历史 step 级描述性统计，不能替代本 E0 样本级验证。

### 3.5 图表

![iteration 1 样本分布](analysis/charts/fig4_iter1_sample_distributions.png)

*图 4：E0 iteration 1 样本级 `reward_total` / `value_prediction` / `return_target` / `advantage` 分布（N=1536，全部 phase=init）；虚线 P95、点线 P99、红线均值。*

![iteration 1 reward 分量](analysis/charts/fig5_iter1_reward_components.png)

*图 5：E0 iteration 1 Reward v1 原始分量样本均值；init 阶段仅 angvel/slip/residual_smooth 非零。*

![iteration 1 minibatch metrics](analysis/charts/fig3_iter1_minibatch_metrics.png)

*图 3：E0 iteration 1 的 20 个 PPO minibatch（5 epochs × 4 minibatches）的 value_loss、critic pre-clip grad norm、approximate_KL；竖线为 epoch 边界。*

## 4. 逐 Minibatch 结果（iteration 1，20 行原始数据）

原始文件：`diagnostics/minibatch/ppo_minibatch_iter0001.csv`（20 行；每行一个 epoch/minibatch；所有 `unavailable_reasons={}`，无 UNAVAILABLE 字段）。`minibatch_phase_composition` 全部为 `init:384`（384 = 1536/4；5 epochs × 4 minibatches = 20 次 optimizer step）。

### 4.1 Critic / value / return / advantage 逐 minibatch

| epoch | mb | phase composition | value_loss | critic_pre_clip | critic_post_clip | return_target mean | return_target min | return_target max | value_pred mean | advantage mean |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | init:384 | 0.0368937 | 0.45872 | 0.45872 | -0.13218 | -0.556968 | 0.0881623 | 0.0338533 | 0.107407 |
| 0 | 1 | init:384 | 0.0224088 | 0.296238 | 0.296238 | -0.139307 | -0.647288 | 0.0731587 | -0.0292984 | -0.0193139 |
| 0 | 2 | init:384 | 0.0125691 | 0.056837 | 0.056837 | -0.139403 | -0.576596 | 0.100312 | -0.129026 | -0.00314608 |
| 0 | 3 | init:384 | 0.024934 | 0.329514 | 0.329514 | -0.150401 | -0.615658 | 0.0837758 | -0.245694 | -0.0849469 |
| 1 | 0 | init:384 | 0.0241208 | 0.37375 | 0.37375 | -0.13218 | -0.556968 | 0.0881623 | -0.221033 | 0.107407 |
| 1 | 1 | init:384 | 0.0146578 | 0.170157 | 0.170157 | -0.139307 | -0.647288 | 0.0731587 | -0.188983 | -0.0193139 |
| 1 | 2 | init:384 | 0.0133779 | 0.123865 | 0.123865 | -0.139403 | -0.576596 | 0.100312 | -0.117223 | -0.00314608 |
| 1 | 3 | init:384 | 0.0168258 | 0.160758 | 0.160758 | -0.150401 | -0.615658 | 0.0837758 | -0.0871403 | -0.0849469 |
| 2 | 0 | init:384 | 0.0130161 | 0.214843 | 0.214843 | -0.13218 | -0.556968 | 0.0881623 | -0.0507839 | 0.107407 |
| 2 | 1 | init:384 | 0.014786 | 0.193561 | 0.193561 | -0.139307 | -0.647288 | 0.0731587 | -0.0597519 | -0.0193139 |
| 2 | 2 | init:384 | 0.0137838 | 0.166326 | 0.166326 | -0.139403 | -0.576596 | 0.100312 | -0.0683633 | -0.00314608 |
| 2 | 3 | init:384 | 0.0147736 | 0.149941 | 0.149941 | -0.150401 | -0.615658 | 0.0837758 | -0.0822346 | -0.0849469 |
| 3 | 0 | init:384 | 0.00937187 | 0.149865 | 0.149865 | -0.13218 | -0.556968 | 0.0881623 | -0.0708817 | 0.107407 |
| 3 | 1 | init:384 | 0.0117774 | 0.131034 | 0.131034 | -0.139307 | -0.647288 | 0.0731587 | -0.078745 | -0.0193139 |
| 3 | 2 | init:384 | 0.0117193 | 0.112408 | 0.112408 | -0.139403 | -0.576596 | 0.100312 | -0.0850111 | -0.00314608 |
| 3 | 3 | init:384 | 0.0133155 | 0.108221 | 0.108221 | -0.150401 | -0.615658 | 0.0837758 | -0.0954346 | -0.0849469 |
| 4 | 0 | init:384 | 0.0082961 | 0.120617 | 0.120617 | -0.13218 | -0.556968 | 0.0881623 | -0.0811079 | 0.107407 |
| 4 | 1 | init:384 | 0.0110738 | 0.111913 | 0.111913 | -0.139307 | -0.647288 | 0.0731587 | -0.0859262 | -0.0193139 |
| 4 | 2 | init:384 | 0.0112905 | 0.0993447 | 0.0993447 | -0.139403 | -0.576596 | 0.100312 | -0.0900462 | -0.00314608 |
| 4 | 3 | init:384 | 0.0130098 | 0.0970571 | 0.0970571 | -0.150401 | -0.615658 | 0.0837758 | -0.0990958 | -0.0849469 |

### 4.2 Actor / KL / adaptive LR / policy_std 逐 minibatch

| epoch | mb | actor_pre_clip | actor_post_clip | approx_KL | lr_before | lr_after | lr_action | bounds_hit | policy_std | surrogate_loss | entropy_mean | unavailable_reasons |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 1.19552 | 0.999999 | 1.776e-05 | 0.0003 | 0.00045 | increase | False | 0.3 | -0.10695 | 3.00952 | {} |
| 0 | 1 | 1.33675 | 0.999999 | 0.000372592 | 0.00045 | 0.000675 | increase | False | 0.300064 | 0.019449 | 3.01251 | {} |
| 0 | 2 | 1.54421 | 0.999999 | 0.00135464 | 0.000675 | 0.0010125 | increase | False | 0.300127 | 0.00280368 | 3.01538 | {} |
| 0 | 3 | 1.48772 | 0.999999 | 0.00367711 | 0.0010125 | 0.00151875 | increase | False | 0.300288 | 0.093378 | 3.02285 | {} |
| 1 | 0 | 0.932932 | 0.932932 | 0.00917011 | 0.00151875 | 0.00151875 | unchanged | False | 0.300562 | -0.143467 | 3.03548 | {} |
| 1 | 1 | 2.04081 | 1 | 0.0198501 | 0.00151875 | 0.00151875 | unchanged | False | 0.300787 | 0.0125751 | 3.04575 | {} |
| 1 | 2 | 1.24492 | 0.999999 | 0.0238902 | 0.00151875 | 0.0010125 | decrease | False | 0.300951 | -0.0298998 | 3.05313 | {} |
| 1 | 3 | 1.34094 | 0.999999 | 0.0255109 | 0.0010125 | 0.000675 | decrease | False | 0.30105 | 0.0491195 | 3.05757 | {} |
| 2 | 0 | 0.945234 | 0.945234 | 0.0265378 | 0.000675 | 0.00045 | decrease | False | 0.301125 | -0.160095 | 3.06096 | {} |
| 2 | 1 | 1.16963 | 0.999999 | 0.0275332 | 0.00045 | 0.0003 | decrease | False | 0.301146 | -0.0171108 | 3.06187 | {} |
| 2 | 2 | 1.03413 | 0.999999 | 0.0278112 | 0.0003 | 0.0002 | decrease | False | 0.301153 | -0.050511 | 3.06215 | {} |
| 2 | 3 | 1.37246 | 0.999999 | 0.02704 | 0.0002 | 0.000133333 | decrease | False | 0.30116 | 0.0374007 | 3.06248 | {} |
| 3 | 0 | 0.850427 | 0.850427 | 0.0268996 | 0.000133333 | 8.889e-05 | decrease | False | 0.301167 | -0.16656 | 3.0628 | {} |
| 3 | 1 | 1.21195 | 0.999999 | 0.0269267 | 8.889e-05 | 5.926e-05 | decrease | False | 0.301168 | -0.0234386 | 3.0628 | {} |
| 3 | 2 | 1.04469 | 0.999999 | 0.0272395 | 5.926e-05 | 3.951e-05 | decrease | False | 0.301167 | -0.0551833 | 3.06275 | {} |
| 3 | 3 | 1.29449 | 0.999999 | 0.0265464 | 3.951e-05 | 2.634e-05 | decrease | False | 0.301166 | 0.0333577 | 3.06272 | {} |
| 4 | 0 | 0.80837 | 0.80837 | 0.0265285 | 2.634e-05 | 1.756e-05 | decrease | False | 0.301166 | -0.167794 | 3.06273 | {} |
| 4 | 1 | 1.2052 | 0.999999 | 0.0266379 | 1.756e-05 | 1.171e-05 | decrease | False | 0.301166 | -0.0251018 | 3.06271 | {} |
| 4 | 2 | 1.01238 | 0.999999 | 0.0270272 | 1.171e-05 | 1.000e-05 | decrease | False | 0.301165 | -0.056076 | 3.06269 | {} |
| 4 | 3 | 1.31084 | 0.999999 | 0.0263925 | 1.000e-05 | 1.000e-05 | unchanged | False | 0.301165 | 0.0323973 | 3.06267 | {} |

- 汇总：value_loss mean=0.0156001、min=0.0082961、max=0.0368937；critic pre-clip grad norm max=0.45872（出现在 value_loss 最大的 minibatch，e0m0）；actor pre-clip grad norm max=2.04081；approx_KL mean=0.0203482、max=0.0278112；最终 learning_rate=1.000e-05。
- Adaptive LR 完整历史：共 20 条（`adaptive_lr_history.json`）；increase=4，decrease=13，unchanged=3；起点 lr_before=0.0003 → 末条 lr_after=1.000e-05，optimizer param_group lr=[1e-05]，与 checkpoint adaptive_lr_state 一致。
- 本 iteration 中 `critic_pre_clip_grad_norm` 与 `critic_post_clip_grad_norm` 相同，因每个 minibatch 的 critic pre-clip norm 均小于 `max_grad_norm=1.0`。

## 5. 诊断集成与历史 Stage 1 数值路径偏差分析

### 5.1 初始状态（iteration 0）精确对比

| pair | actor equal | critic equal | optimizer equal | probe_obs actor | probe_obs critic | probe output max\|diff\| | RNG state equal |
|---|---|---|---|---|---|---|---|
| e0_vs_stage1 | True | True | True | True | True | 0 | True |
| gate42c_vs_stage1 | True | True | True | True | True | 0 | True |
| e0_vs_gate42c | True | True | True | True | True | 0 | True |

结论：E0 的初始模型参数、优化器状态、probe 观测、probe 确定性输出以及 Python/NumPy/Torch CPU/CUDA RNG 状态与历史 Stage 1、Gate4.2C 完全一致。初始状态差异可排除；E0 初始化期间为 checkpoint 做的 probe forward 与 RNG 快照/恢复未造成初始 RNG 漂移。

### 5.2 Iteration 1 telemetry 对比（历史 Stage 1 vs Gate4.2C stock vs E0）

| field | Stage1 | Gate4.2C (stock) | E0 | Gate4.2C vs Stage1 | E0 vs Stage1 |
|---|---|---|---|---|---|
| reward_total_mean | -0.0292672 | -0.0292695 | -0.0292649 | -0.0078% | +0.0077% |
| critic_value_loss | 0.0153598 | 0.0154674 | 0.0156001 | +0.7006% | +1.5643% |
| value_loss_mean | 0.0153598 | 0.0154674 | 0.0156001 | +0.7006% | +1.5643% |
| approx_kl_mean | 0.020042 | 0.0210855 | 0.0203482 | +5.2064% | +1.5278% |
| approx_kl_max | 0.253181 | 0.236557 | 0.251053 | -6.5661% | -0.8404% |
| actor_grad_norm_preclip | 2.07027 | 1.85843 | 2.04081 | -10.2324% | -1.4226% |
| critic_grad_norm_preclip | 0.459865 | 0.458415 | 0.45872 | -0.3155% | -0.2490% |
| policy_std_mean | 0.30076 | 0.300936 | 0.301165 | +0.0586% | +0.1347% |
| entropy_mean | 3.03636 | 3.04228 | 3.05008 | +0.1949% | +0.4517% |
| surrogate_loss_mean | -0.0349326 | -0.0356325 | -0.0360853 | -2.0037% | -3.3000% |
| explained_variance | -0.0433412 | -0.0405713 | -0.0358124 | +6.3908% | +17.3710% |
| learning_rate | 1.000e-05 | 1.000e-05 | 1.000e-05 | +0.0000% | +0.0000% |

- 全字段自动比对（`diagnostics/historical_comparison/compare_iter0001.json`）：共同数值字段 393 个，其中 161 个超过 1e-6 相对保护容差；共同字符串字段 13 个，不一致 0 个。
- 最大绝对差字段：`actor_grad_norm_preclip`，绝对值 0.0294518；最大相对差字段：`actor_grad_norm_preclip`，相对值 0.0142261（1.423%）。
- 直接由环境 step 产生的 `reward_total_mean` 差异很小（E0−Stage1 = -1.639e-07，24 步最大绝对差 2.066e-05）；但经过 20 次 PPO/Adam 更新后，KL、梯度范数、价值损失等出现 0.1%–1.4% 级别差异，触发保护条件。
- 作为对照，**未启用 Stage1.2 诊断的 Gate4.2C stock 运行**与历史 Stage 1 在相同 iteration 1 也出现同量级甚至更大的差异（例如 `reward_total_mean` 差异 6.109e-07；`right_load_bw_mean` 第 1 步差异 0.000156403）。

### 5.3 环境 step 级跨运行非位级可复现证据

表：iteration 1 前 24 个 rollout step 的跨运行差异（单位：各字段原始单位；diff = 前者 − 后者）。

| metric | step1 Gate42C−Stage1 | step1 E0−Stage1 | step1 Gate42C−E0 | max\|Gate42C−Stage1\| | max\|E0−Stage1\| | mean\|Gate42C−Stage1\| | mean\|E0−Stage1\| |
|---|---|---|---|---|---|---|---|
| right_load_bw_mean | 0.000156403 | 9.155e-05 | 6.485e-05 | 0.438618 | 0.751816 | 0.119557 | 0.214556 |
| reward_total_mean | 6.109e-07 | -1.639e-07 | 7.749e-07 | 1.532e-05 | 2.066e-05 | 4.456e-06 | 5.488e-06 |
| reward_angvel_mean | 5.960e-07 | -1.788e-07 | 7.749e-07 | 1.555e-05 | 2.126e-05 | 3.970e-06 | 4.033e-06 |
| com_margin_mean | 0 | 0 | 0 | 0.00259972 | 0.00363541 | 0.000552734 | 0.00202378 |

- Gate4.2C smoke 与 Stage 1 都是 **stock CountingTelemetryPPO/TelemetryPPO**（无 Stage1.2 逐 minibatch 诊断），且在初始 `model_0`、probe obs、probe output 与 RNG 状态完全一致的情况下，第 1 个环境 step 的物理量 `right_load_bw_mean` 已经不同（Gate42C−Stage1 = 0.000156403，E0−Stage1 = 9.155e-05，E0−Gate42C = 6.485e-05）。
- 该差异来自 `env.step()` 之后的物理/接触/奖励测量；Stage1.2 rollout 诊断在 `env.step()` 与 `process_env_step()` 之后才只读复制，且诊断代码不调用 RNG、不写回环境/存储张量；因此同量级差异更符合 MuJoCo Warp/GPU 仿真 step 的跨运行非位级可复现性（或未显式序列化/固定次序的 GPU 物理计算），而非已证实的诊断数学路径修改。
- 但必须保持科学审慎：由于 E0 在 iteration 1 即按预注册保护条件停止，且只有 1 个训练进程预算，无法执行“关闭/开启诊断”的同进程/同运行严格 A/B 来完全隔离诊断特异性数值贡献；因此这一项不能标记为完成证明，只能记录为“基线环境非确定性可解释大部分观测偏差，诊断特异性贡献未隔离”。没有自行修改算法或重跑。

![step-level deviation](analysis/charts/fig1_stepwise_deviation_vs_stage1.png)

*图 1：iteration 1 前 24 步 reward_total_mean 与 right_load_bw_mean 相对历史 Stage 1 的差异；橙线为 Gate4.2C stock 基线，蓝线为 E0（开启诊断）。两条曲线在第 1 步即同时偏离 Stage 1，量级相近。*

![telemetry deviation](analysis/charts/fig2_telemetry_iter1_deviation.png)

*图 2：iteration 1 关键 telemetry 相对 Stage 1 的相对偏差（对数坐标）；Gate4.2C stock 与 E0 在多个指标上出现相近量级偏差。*

## 6. 重点验收逐项状态（1–9）

| 验收项 | 状态 | 证据/说明 |
|---|---|---|
| 1. 诊断开启后是否改变 PPO 数值路径 | 未决 / 部分证据 | 初始 model_0/optimizer/RNG/probe_obs 与历史完全一致；E0 iteration1 telemetry 与 Stage1 出现 393 个数值字段中 161 个超 1e-6 容差（最大相对 1.4226%）。同配置 stock Gate4.2C 与 Stage1 也出现同量级 step1 物理量差异（right_load step1 差 1.564e-4 vs E0 9.155e-5），说明环境/GPU 非位级可复现性是主要混杂因素；因单进程预算和中止规则未做同运行 A/B，不能宣称诊断完全无影响。未修改算法。 |
| 2. 前12 iterations telemetry 与历史 Stage1 对照 | 仅 iteration 1 完成；iterations 2–12 NOT COLLECTED | 完整 iteration1 对照见 §5.2 / E0_DEVIATION_TELEMETRY_ITER1.csv；iteration1 触发保护中止，后续未采集。 |
| 3. Iteration 13 B_transfer/B_hold 样本级 reward/value/return/advantage | NOT COLLECTED | 运行在 iteration 1 停止；无 iteration 13 数据。iteration 1 只有 init 阶段 1536 样本，统计见 §3.2；B_transfer/B_hold 为 UNAVAILABLE:no_samples。 |
| 4. B_hold return target 分布及 P95/P99/max | NOT COLLECTED | B_hold 无样本（UNAVAILABLE:no_samples）。iteration 1 init 阶段 return_target P95=0.0279895、P99=0.0695577、max=0.100312（仅供参考，不等于 B_hold）。 |
| 5. Critic 每个 minibatch 的 value loss 和 pre-clip gradient norm | iteration 1 完成；iteration 13 NOT COLLECTED | iteration 1 全部 20 个 minibatch 原始值见 §4/`ppo_minibatch_iter0001.csv`；max critic_pre_clip=0.458720（e0m0），value_loss mean=0.0156001。iteration13 未采集。 |
| 6. 各 minibatch phase composition | iteration 1 完成（全部 init:{384}）；iteration 13 NOT COLLECTED | 20 行均 `init:384`（B_transfer/B_hold=0）；iteration13 未采集。 |
| 7. load 与 support_com 样本级相关性 | iteration 1 为 UNAVAILABLE:zero_variance；B_transfer/B_hold no_samples；iteration13 NOT COLLECTED | init 与 ALL 1536 对有限值但两分量恒定 0，方差为 0 → `UNAVAILABLE:zero_variance`；B_transfer/B_hold 无样本。Pearson r 仅描述相关、不代表因果（`analysis/E0_PHASE_CORRELATIONS_ITER1.csv` 附完整 caveat）。 |
| 8. Hard-stop checkpoint 完整性与恢复审计 | PASS（但本次为 diagnostic guard 触发的保护中止，非原始阈值 hard-stop） | model_0/model_1/model_hardstop_iter1 均为 stage1_2_v1；唯一命名且未覆盖；全部 restore_ok=True，actor/critic/optimizer/normalizer exact、adaptive LR 恢复、RNG exact、probe diff 1.49e-8、恢复期间 optimizer/PPO step=0；model_1 与 hardstop 状态逐张量一致。详见 §7。 |
| 9. 21 项原始安全 checks 文件及冻结资产 SHA 不变 | PASS | before/after 均 `frozen_assets_all_ok=True`，542 manifest 条目全部一致；21 checks 文件 evaluator.py/terminations.py SHA 一致；Stage1.1/Stage1 历史/Stage1.2 交付物未变；git clean。详见 §2。 |

## 7. Checkpoint 完整性审计与恢复验证

### 7.1 Checkpoint 列表与字段

| file | size | sha256 | format | iter | tag | hardstop | hardstop reasons | norm count actor | norm count critic | lr | adaptive history n | last action | rng keys | rollout saved | restore ok | opt steps after load | ppo calls after load | probe diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model_0.pt | 1678325 | d11a8c4c5e61c8b0b22bfdbd89d97f35d079ba4346ff763f40f02f6a38624be9 | stage1_2_v1 | 0 | initial_before_update | False | [] | 0 | 0 | 0.0003 | 0 | UNAVAILABLE | ['numpy_random', 'python_random', 'torch_cpu', 'torch_cuda'] | False | True | 0 | 0 | 8.149e-10 |
| model_1.pt | 4911717 | 445511dad6536604411cbb300d6c7f765a097c599adac52a96c7563eb4c7c37f | stage1_2_v1 | 1 | iter_1 | False | [] | 1536 | 1536 | 1e-05 | 20 | unchanged | ['numpy_random', 'python_random', 'torch_cpu', 'torch_cuda'] | False | True | 20 | 1 | 1.490e-08 |
| model_hardstop_iter1.pt | 4913680 | 24872c705776e2109e82c15bb8aa93b5be9cd89231a15c9802b734e632bbb9e7 | stage1_2_v1 | 1 | hardstop_iter1 | True | ['historical_stage1_numerical_deviation_iter1:max_abs_diff=0.029451829249610206:max_rel_diff=0.014226114849595827'] | 1536 | 1536 | 1e-05 | 20 | unchanged | ['numpy_random', 'python_random', 'torch_cpu', 'torch_cuda'] | False | True | 20 | 1 | 1.490e-08 |

说明：`model_0.pt` 是初始化（iteration 0，未更新）checkpoint；`model_1.pt` 是 iteration 1 完成后的 iteration checkpoint；`model_hardstop_iter1.pt` 是诊断保护性中止时按唯一命名规则保存的 hard-stop checkpoint（`hardstop=true`，原因写入 checkpoint）。

### 7.2 恢复验证（离线 CPU 构建同配置模型，不使用仿真、不执行 optimizer step/PPO update）

- `model_0.pt`：`restore_ok=True`；actor/critic/optimizer/normalizer exact=`True/True/True/True`；`adaptive_lr_state_present=True`，`adaptive_lr_restored=True`，`adaptive_lr_consistent=True`，alg.learning_rate=0.0003，optimizer_param_group_lrs=[0.0003]；`rng_state_exact_after_restore=True`；`probe_actor_output_max_abs_diff=8.149e-10`；恢复后 counters: optimizer_step_calls=0、ppo_update_calls=0；`optimizer_steps_during_restore=0`、`ppo_updates_during_restore=0`；`rollout_state_saved=False`。
- `model_1.pt`：`restore_ok=True`；actor/critic/optimizer/normalizer exact=`True/True/True/True`；`adaptive_lr_state_present=True`，`adaptive_lr_restored=True`，`adaptive_lr_consistent=True`，alg.learning_rate=1.000e-05，optimizer_param_group_lrs=[1e-05]；`rng_state_exact_after_restore=True`；`probe_actor_output_max_abs_diff=1.490e-08`；恢复后 counters: optimizer_step_calls=20、ppo_update_calls=1；`optimizer_steps_during_restore=0`、`ppo_updates_during_restore=0`；`rollout_state_saved=False`。
- `model_hardstop_iter1.pt`：`restore_ok=True`；actor/critic/optimizer/normalizer exact=`True/True/True/True`；`adaptive_lr_state_present=True`，`adaptive_lr_restored=True`，`adaptive_lr_consistent=True`，alg.learning_rate=1.000e-05，optimizer_param_group_lrs=[1e-05]；`rng_state_exact_after_restore=True`；`probe_actor_output_max_abs_diff=1.490e-08`；恢复后 counters: optimizer_step_calls=20、ppo_update_calls=1；`optimizer_steps_during_restore=0`、`ppo_updates_during_restore=0`；`rollout_state_saved=False`。

### 7.3 `model_1.pt` 与 `model_hardstop_iter1.pt` 一致性及唯一性

- 两文件字节不同（SHA 不同：`445511dad6536604411cbb300d6c7f765a097c599adac52a96c7563eb4c7c37f` vs `24872c705776e2109e82c15bb8aa93b5be9cd89231a15c9802b734e632bbb9e7`），但：actor_state_equal=`True`，critic_state_equal=`True`，optimizer_state_equal=`True`，adaptive_lr_state_equal=`True` (history len 20 / 20)，rng_state_equal=`True`，probe_obs_equal=`True`，probe_actor_output max abs diff=0。
- tags：model_1=`iter_1`，hardstop=`hardstop_iter1`；hardstop flags：{'model_1': False, 'hardstop': True}；hardstop reasons：{'model_1': [], 'hardstop': ['historical_stage1_numerical_deviation_iter1:max_abs_diff=0.029451829249610206:max_rel_diff=0.014226114849595827']}。
- 硬停止 checkpoint 路径由 `make_unique_hardstop_path` 生成；本 run 中 `model_hardstop_iter1.pt` 为首次使用，未覆盖任何已有 checkpoint；`model_0.pt`、`model_1.pt` 写入前均检查路径不存在；历史 Stage 1/Gate4.2C checkpoint SHA 在 before/after 证据中未变。

### 7.4 明确不可恢复状态

- `rollout_state` 元数据明确 `saved=false`：rollout storage 张量未序列化（stock PPO.update 在每个 iteration 结束会 clear storage），精确环境物理状态/回合内部控制器状态未保存；恢复可还原模型/optimizer/normalizer/adaptive LR/RNG，但不能无缝复现 mid-episode 物理状态或 in-flight rollout。
- 新格式（`stage1_2_v1`）无 `scheduler_state` 独立字段，因为 adaptive LR 是 PPO.update 内规则、无独立 torch lr_scheduler；完整 adaptive LR 标量、param_group lr、规则参数与逐 minibatch history 已显式存入 `adaptive_lr_state`。

## 8. 未解决问题与人工审核建议

1. **E0 未完成 13 iterations**：仅完成 iteration 1，未触发原始 hard-stop 阈值（无 `grad_norm_preclip_hard` 等），而是触发 E0 预注册的 `historical_stage1_numerical_deviation_iter1` 保护中止。按授权“不得自动恢复/重跑/改阈值后重跑”，未执行第二次训练。
2. **原始 Stage 1 iteration 13 异常未在 E0 中复现/验证**：iteration 13 的 B_hold return/value/advantage、B_hold P95/P99/max、逐 minibatch critic value_loss/pre-clip grad、minibatch phase composition、iteration 13 样本级 load/support_com 相关性均 NOT COLLECTED。
3. **环境非位级可复现性需要单独确认**：已有证据显示 stock Gate4.2C 与 Stage1 在完全相同的初始 checkpoint/RNG/obs 下，迭代 1 第 1 步物理量即出现 1e-4 量级差异；建议人工审核是否批准离线/受控的“仿真确定性”诊断（不在本次授权内），确认差异来自 MuJoCo Warp/GPU 计算次序、未固定的内部随机源或驱动/库状态，而不是把其与诊断数学路径混为一谈。
4. **诊断数值路径的严格 A/B 尚未完成**：Stage1.2 合成测试已验证 disabled/enabled 数学等价，但真实 Gate4.2 GPU 环境未能在本次单进程预算内完成 13 iter A/B；若人工审核后允许新的 E0/E0b 授权，需要明确：(a) 是否放宽/重定义历史偏差保护容差（当前 1e-6 相对过严，环境噪声即可触发）；(b) 是否允许独立复现实验或同 run 对照；(c) 是否仍限制单进程。以上均需人工决定，本报告不自行执行。
5. **数据与历史保留**：E0 全部新产物保存在独立 run 目录；历史 Stage1、Stage1.1、Stage1.2 与 21 checks 文件均未改动；未进入 Stage1.3/E1/E2，等待人工审核。

## 9. 原始数据附录索引

- 分析汇总：`analysis/E0_ANALYSIS_SUMMARY.json`
- phase 统计：`analysis/E0_PHASE_STATS_ITER1.csv`、`analysis/E0_PHASE_CORRELATIONS_ITER1.csv`、`analysis/E0_PHASE_SUMMARY_ITER1.json`
- 逐 minibatch：`runs/.../diagnostics/minibatch/ppo_minibatch_iter0001.csv/.json`；分析子集 `analysis/E0_MINIBATCH_ITER1_KEY.csv`
- 偏差表：`analysis/E0_DEVIATION_TELEMETRY_ITER1.csv`、`analysis/E0_DEVIATION_STEPWISE_ITER1.csv`
- checkpoint 审计：`analysis/e0_checkpoint_audit.json`
- 冻结证据：`analysis/e0_evidence_before.json`、`analysis/e0_evidence_after.json`、`analysis/e0_preflight.json`
- 运行日志：`analysis/e0_train_stdout.log`、`analysis/e0_train_exit_code.txt`、`analysis/e0_launch_command.txt`
- 图表：`analysis/charts/fig1..fig5`

报告生成时间：2026-12-31T12:47:06.120703
