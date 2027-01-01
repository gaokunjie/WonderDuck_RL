# GATE42C_SMOKE_REPORT

日期：2026-12-31 11:41:02  
Gate：Gate 4.2C 首次真实 PPO optimizer update 集成 Smoke（64 env × max 5 iterations，seed 2001）  
运行目录：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811`  
配置：`gate42c_smoke_64env_5it_seed2001`；Git run-time commit：`d68b3acc97605d966857ca95d66d26f9e3fbbcc8`（分支 `golden-rooster-stage1`）

> 证据分级：**A** 真实运行日志/测试/哈希证明；**B** 真实 PPO smoke 观察；**C** 未验证训练/泛化假设；**D** 后续建议。

## 1. 实际执行与核心事实（A/B）

- 训练状态：`completed`；退出码：`0`；完成 iteration：`5` / 5
- **PPO optimizer update 实际次数**：PPO update 迭代调用 = **5**；optimizer.step 实际调用 = **100**（预期 max 5×5epochs×4minibatches=100）
- **actor/critic 参数是否变化**：actor `True`、critic `True`、optimizer state `True`
- **最终 checkpoint**：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_5.pt`；SHA256 `1391583d69be7c3d4297184e76ccb72d5d7c9920b8e8fcab1187ac5cee7e6211`
- **Checkpoint 可恢复**：`restore_ok=True`（actor_state_exact=True, critic_state_exact=True, optimizer_exact=True, normalizer=True, probe_output_max_diff=0.0）
- **Telemetry 真实记录**：Gate4.1 `TelemetryPPO`/`TelemetryRecorder`；训练 metrics CSV `/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/telemetry/metrics_telemetry_iteration.csv`、normalizer 长表 `/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/telemetry/normalizer_dims.csv`；所有 required fields 由实际 update 计算，无 unavailable 伪填（见 §4）
- 是否触发 hard stop：`False`；原因：`[]`；review flags 迭代级记录见 §7
- 总耗时：5.7699 s；CPU peak RSS：8340.9 MB；GPU peak allocated/reserved：33.8/60 MiB
- 启动命令记录：`run_id=smoke_gate42c_64env_5it_seed2001_20261231_113811
run_dir=/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811
started_at=2026-12-31T11:38:11+08:00
script=/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/scripts/run_smoke.sh
config=/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/smoke_config.yaml
command=scripts/run_smoke.sh 
repo=/home/kelly/WonderDuck_RL/wonderduck_rl
git_branch=golden-rooster-stage1
git_commit=d68b3acc97605d966857ca95d66d26f9e3fbbcc8
python=/home/kelly/WonderDuck_RL/wonderduck_rl/.venv/bin/python`

## 2. 训练前检查（A：`preflight/preflight_report.json`）

全部通过：**True**（18/18）

| 检查项 | 结果 |
|---|---|
| git_branch | PASS |
| git_worktree_clean | PASS |
| run_dir_unique_created | PASS |
| frozen_manifests_files_baseline_smoke_history | PASS |
| smoke_config_values | PASS |
| train_eval_seed_separated | PASS |
| deps_versions | PASS |
| reward_v1_sha_and_import | PASS |
| telemetry_integration_static | PASS |
| safety_thresholds_and_frozen_sha | PASS |
| independent_evaluator_static_and_gate2_eval | PASS |
| gpu_memory_available | PASS |
| no_concurrent_training_process | PASS |
| real_env_obs_action_shapes | PASS |
| reward_v1_real_step | PASS |
| normalizer_and_actor_critic | PASS |
| telemetry_ppo_instantiated_no_update | PASS |
| checkpoint_save_restore_preflight | PASS |

关键检查详情：配置值/依赖版本/冻结 SHA/安全阈值/真实 1env obs-action-reward/telemetry/checkpoint preflight/GPU 见 JSON。

## 3. 训练配置（D/已锁定执行）

- num_envs=64；training_seed=2001；eval_seeds=[0, 1, 2]；max_iterations=5
- PPO：rsl_rl 5.0.1，gamma=0.995，lam=0.95，clip=0.2，lr=0.0003（adaptive，desired_kl=0.01），epochs=5，minibatches=4
- actor/critic：[512, 256, 128]/[512, 256, 128] elu，obs_norm actor/critic=True/True，action_dim=14，obs59D/critic78D，residual_scale=0.01，action_clip=1.0
- reward：gate41_reward_v1（冻结 Gate4.1 reward_v1）；env = 独立 Gate4.2 Reward v1 + contact slot + terminal checklist；deps={"python": "3.12.16 (main, Oct 26 2026, 14:08:45) [Clang 23.1.3 ]", "torch": "2.9.1+cu128", "cuda": "12.8", "rsl_rl": "5.0.1", "mujoco": "3.10.0", "mujoco_warp": "3.8.1", "warp_lang": "1.12.0", "better_actuator_models": "1.0.1", "numpy": "2.4.1"}

## 4. 每 iteration 真实训练指标（B：`GATE42C_TRAINING_METRICS.csv`）

| iter | actor_loss | critic/value_loss | approx_kl_mean | approx_kl_max | actor_grad_pre | actor_grad_post | critic_grad_pre | critic_grad_post | policy_std | entropy | explained_var | lr | reward_total | episode_len_mean | safety_term_rate | review_flags | hard_flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | -0.035633 | 0.015467 | 0.021085 | 0.23656 | 1.8584 | 1 | 0.45841 | 0.45841 | 0.30094 | 3.0423 | -0.040571 | 1e-05 | -0.029269 | 12.5 | 0 | approx_kl_review;normalizer_min_std_nonphase_actor;normalizer_min_std_nonphase_critic |  |
| 2 | -0.019169 | 7.2205 | 0.010902 | 0.12749 | 1.4924 | 1 | 7.9798 | 1 | 0.30134 | 3.0594 | -0.016806 | 5.0625e-05 | -0.29128 | 36.5 | 0 | approx_kl_review;normalizer_min_std_nonphase_actor;normalizer_min_std_nonphase_critic |  |
| 3 | -0.0024806 | 1.6635 | 0.01034 | 0.031193 | 2.1237 | 1 | 0.6396 | 0.6396 | 0.30156 | 3.0753 | -0.25983 | 5.0625e-05 | -0.1646 | 60.5 | 0 | normalizer_min_std_nonphase_actor;normalizer_min_std_nonphase_critic |  |
| 4 | -0.0018839 | 1.0077 | 0.0075502 | 0.030986 | 2.0345 | 1 | 9.7432 | 1 | 0.30154 | 3.0821 | -0.19527 | 5.0625e-05 | -0.10723 | 84.5 | 0 | normalizer_min_std_nonphase_actor;normalizer_min_std_nonphase_critic |  |
| 5 | -0.018139 | 9.5136 | 0.013553 | 0.071044 | 2.679 | 1 | 34.32 | 1 | 0.30148 | 3.0748 | -0.31312 | 0.00017086 | -0.31387 | 108.5 | 0 | grad_norm_preclip_review;normalizer_min_std_nonphase_actor;normalizer_min_std_nonphase_critic |  |

- actor_loss 取 PPO surrogate loss（本 PPO 的 policy/actor loss 即 clipped surrogate）；critic/value loss 为 PPO clipped value loss。
- `output_distribution_std_param`/normalizer 分维统计与 TensorBoard 同时在 `telemetry/`；normalizer 长表覆盖 59+78 维/iteration。
- 无 unavailable 数值伪造；所有上述字段均由真实 `TelemetryPPO.update()` 产生。

## 5. 每 iteration Reward Components（B：`GATE42C_REWARD_COMPONENTS.csv`）

| iter | total | load | peak_single | peak_roll10 | support_com | posture | angvel | soft_margin | slip | torque_sat | residual_smooth | return |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | -0.029269 | 0 | 0 | 0 | 0 | 0 | -0.010082 | 0 | -0.0014997 | 0 | -0.017688 | 0 |
| 2 | -0.29128 | 0 | 0 | 0 | 0 | -0.27147 | -0.00032878 | 0 | -0.001378 | 0 | -0.018108 | 0 |
| 3 | -0.1646 | 0 | 0 | 0 | 0 | -0.12385 | -0.019751 | 0 | -0.0025408 | 0 | -0.018455 | 0 |
| 4 | -0.10723 | 0 | 0 | 0 | 0 | -0.061785 | -0.024404 | 0 | -0.0028145 | 0 | -0.018228 | 0 |
| 5 | -0.31387 | 0 | 0 | 0 | 0 | -0.28738 | -0.0047052 | -0.0018752 | -0.0019907 | 0 | -0.017914 | 0 |

- 5×24=120 控制步/env，处于 init/A_transfer/A_hold 早段，尚未进入 B_hold（B_hold 起始约 step 291）；因此 B_hold-only 的 load/rolling/support 等训练 reward 均为0或早期初值，不能用于评价 T15 学习。训练第5 iter末当前 episode 约120步<780，**训练 rollout 未完成任何 episode**（episodes_completed=0，timeout=0，safety termination=0；`logs/metrics_step.csv` 120行；episode length mean列是各步跨env运行平均：12.5/36.5/60.5/84.5/108.5）；termination reason均为none/0。C。

## 6. Checkpoint 保存/恢复（A）

| iteration | path | sha256 | ppo_update_calls | optimizer_step_calls |
|---|---|---|---|---|
| 0 | /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_0.pt | e8b0901c2b0a4e0c200480101a92ce431dd3fd4b30c362ad94d71143db2c7ae1 | 0 | 0 |
| 1 | /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_1.pt | cc487d32d798c65b2c4f11abe84119f3666518aaebcc78b95ad11b0efa73faa8 | 1 | 20 |
| 2 | /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_2.pt | 93239772130a4a81d46e07e2dc3758c225a9ce5cefb312de3444b7bafbf9a06a | 2 | 40 |
| 3 | /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_3.pt | 95f8f2dac700e4277b6465ad018a7070a69af80183da15772a97e830bf165a8b | 3 | 60 |
| 4 | /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_4.pt | fbf44a2d9238750af566b3424c1142a51d3d0a1548d6fcc5ecebe481011bbe49 | 4 | 80 |
| 5 | /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_5.pt | 1391583d69be7c3d4297184e76ccb72d5d7c9920b8e8fcab1187ac5cee7e6211 | 5 | 100 |

- 保存内容包括 actor/critic state_dict（含 normalizer buffers/count）、optimizer state_dict、iteration、config、RNG state、update_counts、probe obs/output；不覆盖既有 checkpoint。
- 独立 restore 检查：`restore_ok=True`，iter=5，actor_probe_output_max_abs_diff=0.0，RNG state present=True，checkpoint update_counts={'ppo_update_calls': 5, 'optimizer_step_calls': 100}；恢复过程 optimizer.step=0/PPO update=0。

## 7. 停止条件 / Review flags 审计（A/B/C）

- Hard stop 触发：`False`；原因：`[]`。
- Gate4 临时 hard/review 阈值仅用于工程监控，**不是已验证物理安全标准**；review 仅记录/分析，不混同 hard stop；本 smoke 结果：
- review_flags_history = `[{"iteration": 1, "hard": [], "review": ["approx_kl_review", "normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"]}, {"iteration": 2, "hard": [], "review": ["approx_kl_review", "normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"]}, {"iteration": 3, "hard": [], "review": ["normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"]}, {"iteration": 4, "hard": [], "review": ["normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"]}, {"iteration": 5, "hard": [], "review": ["grad_norm_preclip_review", "normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"]}]`
- **Review flags 逐项分析（B/C，所有均非 hard-stop）**：
  - `approx_kl_review`（iter1/2）：iter1 mean0.02109/max0.23656，iter2 mean0.01090/max0.12749；单update max>0.10 review阈值，但 mean<0.03 review均值阈值、远低于 Gate4 临时 hard 阈值（mean>0.10 或 max>0.5 或连续2 mean>0.05）；未触发 hard stop。
  - `normalizer_min_std_nonphase_actor/critic`（iter1–5）：normalizer count=iter×64×24=7680（iter5），expected一致；min_std_nonphase=0 源自早段恒定/零方差非phase维：actor `sB=0`；critic `other_contact_count=0`、`self_collision_found=0`、`sB=0`；低std还有 `joint_vel_right_hip_yaw/head_yaw` 等早段少动维；**不是 numeric anomaly**；未访问 phase（A_hold/B_transfer/B_hold/B_return/A_hold2/A_return/center）std=0已被 phase-aware 分类为 `phase_unvisited=1`，未误报（`telemetry/normalizer_dims.csv`）。
  - `grad_norm_preclip_review`（iter5）：critic pre-clip=34.32 >10 review阈值但 <100 hard 阈值；同一iter post-clip actor/critic≈1.0（clip max_grad_norm=1.0生效）；未触发 hard stop。
  - 其他：policy_std_mean 0.30094→0.30148（band内），entropy 3.0423→3.0821，value_loss 0.0155→9.5136（远低于review2000/hard10000），surrogate/actor_loss -0.0356→-0.00188，explained_variance -0.313..-0.0168，safety termination rate全部0.0，无NaN/Inf/OOM/参数非有限/checkpoint保存失败/PPO update异常。
  - Adaptive lr：iter末值1e-5→5.0625e-5→5.0625e-5→5.0625e-5→1.7086e-4（迭代间变化明显；是观察事实，未据此自行改配置；C长训稳定性未知）。
- 实际 hard 事件：`[]`；未出现 NaN/Inf/OOM/参数非有限/checkpoint 保存失败/PPO update 异常。
- 安全终止率与原因见 `logs/metrics_step.csv`/training metrics columns；原始安全终止条件/21 checks 未修改。

## 8. 冻结资产保护（A）

- before snapshot: `2026-12-31T11:38:12.810180`；frozen_assets_all_ok=True；manifests entries=371
- after snapshot: `2026-12-31T11:41:02.619173`；frozen_assets_all_ok=True；manifests entries=371
  - gate1: manifest_sha256=2490d029b53af92ce581f95c1a98d914db573cf7b6af2241a7b958b14b5c97d0, files_checked=12, changed=0
  - gate2: manifest_sha256=1285f2f39e1806770eb30e212612e92c85d84f3588c11cfc2ca612598997cbfc, files_checked=35, changed=0
  - gate3: manifest_sha256=ce6819dfef16c6f7848b50f86a7e0621d75908694da13f7d8df893f6b4063f13, files_checked=42, changed=0
  - gate4: manifest_sha256=4099a39428497ad145472e0f7f2faca67237fe701f46c439873c3db4e7d29dd4, files_checked=11, changed=0
  - gate41: manifest_sha256=d1ffac9e48d010dc6a5857dbea114881051f9d576be16b900061842d855107a3, files_checked=25, changed=0
  - gate42: manifest_sha256=43d0e2ed3b4c59fbe06c5cfe5e2629a0b7133d9f6081303c4efa108b00258d5d, files_checked=246, changed=0
- 冻结 adj6 controller/target/feedforward、BAM wonderduck.json、原始21 checks/安全阈值、Gate1/2/3/4/4.1/4.2 历史交付物与 runs/checkpoints 全部未修改/未删除；新文件全部位于独立 Gate4.2C 目录。

## 9. 异常/失败记录与 A/B/C/D 总结

- **异常/失败**：本 smoke 训练/preflight/restore/eval 均成功无异常。此前 dry-run preflight 曾因 preflight 脚本缺少 `RolloutStorage` import 失败（日志 `analysis/preflight_dryrun.log`，失败目录 `runs/preflight_check_20261231_113705` 保留），修复 import 后 dry-run2 19/19 通过（`runs/preflight_check_20261231_113735` 保留）；官方 run preflight 18/18通过；无失败训练 run，无自动续训/重试。
- **A（已验证事实）**：真实执行 5 次 PPO update（20 minibatch/iter=100 optimizer.step），actor/critic/optimizer state 已真实更新；Telemetry 真实记录；checkpoint 保存/独立恢复验证；独立 evaluator 完整运行；冻结 SHA 前后一致。
- **B（实际 PPO 训练观察）**：见 §4 每 iter 指标/review flags；5 iterations/120 steps 不足以判断学习/收敛/T15 达标；initial std0.3 与 adaptive lr 行为需按观测如实解读。
- **C（未验证事项）**：T15 训练效果、B_hold 训练覆盖、长期稳定性、停止阈值物理意义、256/512 env/T12/T10/Phase2/真机仍未验证；本次不是正式长训。
- **D（后续建议）**：不得自动继续 250 iteration/stage1；需人工审阅本报告与评估后另行批准；stage1 脚本/配置仅生成未执行。

