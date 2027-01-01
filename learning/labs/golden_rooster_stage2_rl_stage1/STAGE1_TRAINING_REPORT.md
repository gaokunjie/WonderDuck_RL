# STAGE1_TRAINING_REPORT

日期：2026-12-31 11:52:03  
Stage 1：已授权 64 env × 250 iterations Residual PPO 正式训练（seed 2001，eval seeds 0/1/2，每50 iter checkpoint+独立评估）  
运行目录：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1/runs/stage1_64env_250it_seed2001_20261231_115110`  
配置：`stage1_64env_250it_seed2001`；Git run-time commit：`a854558a5d40d8ed293d343445dc80bd51ee295c`（分支 `golden-rooster-stage1`）  
**状态：`stopped_or_failed`（HARD STOP）；退出码 2；完成 iterations 13 / 250；未达到授权预算终点，未完成 Stage1**

> 证据分级：**A** 真实运行/日志/哈希/测试证明；**B** 真实 PPO 训练/评估观察；**C** 未验证假设；**D** 后续建议。

## 1. 执行事实（A/B）

- **PPO optimizer update**：PPO update 迭代调用 = **13**；optimizer.step 调用 = **260**（预期 250×5×4=5000）
- **actor/critic 参数变化**：actor=True，critic=True，optimizer state=True
- **hard stop**：True；原因：`['grad_norm_preclip_hard']`
- **最终 checkpoint**：`None`（因 hard stop 发生在 iteration 13，未到首次 checkpoint_interval=50；仅保存了训练前 `checkpoints/model_0.pt`，SHA `d6f0202295c3b4864a079ff072a37b5e62832cde333cf8ffa0b4ef7ef2b8b304`）  
- **Checkpoint 可恢复**：最终 checkpoint 不存在，`restore_rc=97`（skip）；**未宣称最终模型恢复**；preflight 初始模型保存/恢复检查通过（19/19 项）。
- 训练循环总耗时：14.684 s；CPU peak RSS：8133.8 MB；GPU peak allocated/reserved：33.8/60 MiB
- 启动命令记录：`stage=stage1
run_id=stage1_64env_250it_seed2001_20261231_115110
run_dir=/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1/runs/stage1_64env_250it_seed2001_20261231_115110
started_at=2026-12-31T11:51:10+08:00
script=/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1/scripts/run_stage1.sh
config=/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1/stage1_config.yaml
command=scripts/run_stage1.sh 
repo=/home/kelly/WonderDuck_RL/wonderduck_rl
git_branch=golden-rooster-stage1
git_commit=a854558a5d40d8ed293d343445dc80bd51ee295c
python=/home/kelly/WonderDuck_RL/wonderduck_rl/.venv/bin/python`

## 2. 训练前检查（A）

全部通过：**True**（19/19）

| 检查项 | 结果 |
|---|---|
| git_branch | PASS |
| git_worktree_clean | PASS |
| run_dir_unique_created | PASS |
| frozen_manifests_files_baseline_smoke_history | PASS |
| stage1_config_values | PASS |
| verified_hyperparams_match_gate42c_stage1_config | PASS |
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

## 3. 训练配置（与 Gate4.2C 验证配置一致，未改 PPO 超参）

- num_envs=64；training_seed=2001；eval_seeds=[0, 1, 2]；max_iterations=250；checkpoint_interval=50；eval_interval=50
- PPO rsl_rl 5.0.1：lr=0.0003 (adaptive, desired_kl=0.01)；gamma=0.995；lam=0.95；clip=0.2；entropy=0.01；epochs=5；minibatches=4；max_grad_norm=1.0
- actor/critic=[512, 256, 128]/[512, 256, 128] elu，obs_norm=True，obs59D/critic78D，action14D，residual_scale=0.01，reward=gate41_reward_v1（冻结 Gate4.1 Reward v1 + Gate4.2 contact/terminal env），deps={"python": "3.12.16 (main, Oct 26 2026, 14:08:45) [Clang 23.1.3 ]", "torch": "2.9.1+cu128", "cuda": "12.8", "rsl_rl": "5.0.1", "mujoco": "3.10.0", "mujoco_warp": "3.8.1", "warp_lang": "1.12.0", "better_actuator_models": "1.0.1", "numpy": "2.4.1"}

## 4. KL / gradient norm / policy std / learning rate / loss 汇总（B：完整逐 iter 曲线见 `STAGE1_TRAINING_METRICS.csv`）

**训练仅完成 13 iterations（iter13 触发 hard stop），因此 51-250 块无数据（NA）；下表 1-50 块实际仅含 iter1-13。**

每 50-iter 块（min / mean / max）：

| metric | 1-50 | 51-100 | 101-150 | 151-200 | 201-250 |
|---|---|---|---|---|---|
| approx_kl_mean | 0.0063892 / 0.013063 / 0.022811 | NA | NA | NA | NA |
| approx_kl_max | 0.02738 / 0.081888 / 0.25318 | NA | NA | NA | NA |
| actor_grad_pre | 1.4723 / 2.426 / 3.9423 | NA | NA | NA | NA |
| critic_grad_pre | 0.45987 / 47.092 / 447.77 | NA | NA | NA | NA |
| actor_grad_post | 1 / 1 / 1 | NA | NA | NA | NA |
| critic_grad_post | 0.45987 / 0.92707 / 1 | NA | NA | NA | NA |
| policy_std | 0.30076 / 0.3023 / 0.30368 | NA | NA | NA | NA |
| entropy | 3.0364 / 3.1083 / 3.1614 | NA | NA | NA | NA |
| explained_var | -1.3423 / -0.15297 / 0.25267 | NA | NA | NA | NA |
| learning_rate | 1e-05 / 0.0001171 / 0.00038443 | NA | NA | NA | NA |
| value_loss | 0.01536 / 103.01 / 1292.5 | NA | NA | NA | NA |
| actor/surrogate_loss | -0.034933 / -0.01252 / 0.0094699 | NA | NA | NA | NA |
| reward_total | -0.50667 / 0.10258 / 3.639 | NA | NA | NA | NA |

关键 checkpoint iterations：

| iter | kl_mean | kl_max | actor_grad_pre | critic_grad_pre | actor_grad_post | critic_grad_post | std | entropy | EV | lr | value_loss | surrogate_loss | reward_total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

## 5. Reward Components 与 B_hold 阶段单独分析（B）

**注意：仅 iter13 首次进入 B_hold（1408 env-steps），随后即触发 hard stop；只有 1 个 B_hold iteration，不能作为卸载学习效果/趋势结论。**

全部 phase reward component 每50-iter块均值：

| component | 1-50 | 51-100 | 101-150 | 151-200 | 201-250 |
|---|---|---|---|---|---|
| total | 0.10258 | NA | NA | NA | NA |
| load | 0.18482 | NA | NA | NA | NA |
| peak_single | -0.053451 | NA | NA | NA | NA |
| peak_roll10 | -0.041688 | NA | NA | NA | NA |
| support_com | 0.16305 | NA | NA | NA | NA |
| posture | -0.079227 | NA | NA | NA | NA |
| angvel | -0.0053121 | NA | NA | NA | NA |
| soft_margin | -0.018037 | NA | NA | NA | NA |
| slip | -0.029315 | NA | NA | NA | NA |
| torque_sat | 0 | NA | NA | NA | NA |
| residual_smooth | -0.018262 | NA | NA | NA | NA |
| return | 0 | NA | NA | NA | NA |

B_hold 阶段 reward component 每50-iter块均值（仅计入 phase=B_hold env-steps；`b_hold_env_steps=0` 的 iter 不参与；早期未进入 B_hold 的 rollout 不作卸载学习解释）：

| B_hold component | 1-50 | 51-100 | 101-150 | 151-200 | 201-250 |
|---|---|---|---|---|---|
| total | 3.9941 | NA | NA | NA | NA |
| load | 2.6211 | NA | NA | NA | NA |
| peak_single | -0.073365 | NA | NA | NA | NA |
| peak_roll10 | -0.59121 | NA | NA | NA | NA |
| support_com | 2.3124 | NA | NA | NA | NA |
| posture | -0.0080139 | NA | NA | NA | NA |
| angvel | -8.6518e-06 | NA | NA | NA | NA |
| soft_margin | -0.054148 | NA | NA | NA | NA |
| slip | -0.19389 | NA | NA | NA | NA |
| torque_sat | 0 | NA | NA | NA | NA |
| residual_smooth | -0.018709 | NA | NA | NA | NA |
| return | 0 | NA | NA | NA | NA |

- B_hold 首次出现 iteration 13（env-steps=1408），最后 iteration 13（env-steps=1408）；共 1 个 iteration 覆盖 B_hold。
- 首个 B_hold iteration vs 最后：B_hold reward_total 3.9941 → 3.9941；load 2.6211 → 2.6211；peak_single -0.073365 → -0.073365；peak_roll10 -0.59121 → -0.59121；support 2.3124 → 2.3124；posture -0.0080139 → -0.0080139；slip -0.19389 → -0.19389。

## 6. Checkpoint 保存与恢复（A）

| iteration | path | sha256 | ppo_update_calls | optimizer_step_calls |
|---|---|---|---|---|
| 0 | /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1/runs/stage1_64env_250it_seed2001_20261231_115110/checkpoints/model_0.pt | d6f0202295c3b4864a079ff072a37b5e62832cde333cf8ffa0b4ef7ef2b8b304 | 0 | 0 |

- 最终 restore 检查：未执行（model_250.pt 不存在，restore_exit_code=97）；因此没有最终 checkpoint 可恢复性结论；仅保留初始 model_0.pt。训练在 iter13 硬停止，未自动续训/续存模型。

## 7. 独立评估进度摘要（C；完整见 `STAGE1_EVALUATION_REPORT.md` 与 `STAGE1_T15_PROGRESS.csv`）

**本次训练在 iteration 13 触发 hard stop，早于首个 eval_interval=50；独立 evaluator 未运行，无 seeds0/1/2 T15/21 checks 评估结果（不是跳过，而是停止规则触发后未到评估点）。**

- 无独立评估结果（训练未到评估点或评估失败）。

## 8. 停止事件 / Review flags（A/B/C）

- Hard stop 事件：`True`；原因：`['grad_norm_preclip_hard']`；若有 STOP_REASON.json 保留于 run_dir。
- 训练已按停止规则停止，未自动续训/恢复/跳过评估；全部日志/checkpoint/失败保留。
- Review flags 统计（仅记录分析，非 hard-stop；Gate4 临时工程阈值不是已验证物理安全标准）：`{"approx_kl_review": 3, "normalizer_min_std_nonphase_actor": 6, "normalizer_min_std_nonphase_critic": 13, "grad_norm_preclip_review": 6}`
- Review/Hard 逐 iter 历史：`[{"iteration": 1, "hard": [], "review": ["approx_kl_review", "normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"]}, {"iteration": 2, "hard": [], "review": ["approx_kl_review", "normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"]}, {"iteration": 3, "hard": [], "review": ["normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"]}, {"iteration": 4, "hard": [], "review": ["normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"]}, {"iteration": 5, "hard": [], "review": ["grad_norm_preclip_review", "normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"]}, {"iteration": 6, "hard": [], "review": ["grad_norm_preclip_review", "normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"]}, {"iteration": 7, "hard": [], "review": ["grad_norm_preclip_review", "normalizer_min_std_nonphase_critic"]}, {"iteration": 8, "hard": [], "review": ["normalizer_min_std_nonphase_critic"]}, {"iteration": 9, "hard": [], "review": ["approx_kl_review", "normalizer_min_std_nonphase_critic"]}, {"iteration": 10, "hard": [], "review": ["normalizer_min_std_nonphase_critic"]}, {"iteration": 11, "hard": [], "review": ["grad_norm_preclip_review", "normalizer_min_std_nonphase_critic"]}, {"iteration": 12, "hard": [], "review": ["grad_norm_preclip_review", "normalizer_min_std_nonphase_critic"]}, {"iteration": 13, "hard": ["grad_norm_preclip_hard"], "review": ["grad_norm_preclip_review", "normalizer_min_std_nonphase_critic"]}]`
- 说明：approx_kl_review 对应 mean>0.03 或 max>0.10；grad_norm_preclip_review 对应 preclip>10；normalizer_min_std_nonphase 来自早期恒定/零方差非phase维（如 sB=0、zero-contact），非 numeric anomaly；未访问 phase std=0按 phase_unvisited 单独分类；safety_termination_review 对应 safety rate>5% 或 catastrophic 事件；value_loss_review>2000；hard 阈值仅当 Gate4 临时 hard 条件满足才触发停止。

### 8.1 Hard-stop 根因与事实时间线（B；阈值是 Gate4 临时 hard-stop 工程监控阈值，不是已验证物理安全标准）
- iter1–12：处于 init/A_transfer 早段，无 B_hold rollout（b_hold_env_steps=0）；safe termination rate=0；critic pre-clip grad 在 0.46–35.31 之间波动（多次触发 review，不触发 hard）；value_loss 0.015–13.81；lr 自适应在 1e-5~3.84e-4 波动；review 记录未导致停止。
- iter13：训练 rollout 首次进入 B_hold（b_hold_env_steps=1408；第13个iteration共72步/env，B_hold从约step291开始，覆盖最后约22步×64 env）；reward_total 从 iter12 -0.2173 跳至 iter13 +3.6390；B_hold reward_total=3.9941、B_hold load=2.6211（Band reward 出现）；value_loss 从 3.50 跳至 **1292.51**（仍低于 review 2000/hard 10000 阈值，但显著升高）；**critic pre-clip gradient norm=447.770 >100 Gate4 临时 hard-stop 阈值**（actor pre-clip=2.242；post-clip actor=1.0、critic=1.0）；approx_kl mean/max=0.01201/0.07285（未达 hard）；policy_std=0.3037；safe termination rate=0；无NaN/Inf/OOM。**按停止规则触发 `grad_norm_preclip_hard`，立即停止训练；未进行后续 iteration、未自动续训。**
- 异常/失败记录补充：此前首次启动的 `runs/stage1_64env_250it_seed2001_20261231_115016` 在 preflight 完成后因该次启动被中止（尚未写入任何训练 step/checkpoint，train_stdout.log=0字节）而保留为 aborted-preflight-only 目录；随后修正 eval 输出目录冲突并以全新 run `stage1_64env_250it_seed2001_20261231_115110` 重新启动并完成上述13 iter直到 hard stop。两目录均保留未删。

## 9. 冻结资产保护（A）

- before snapshot：frozen_assets_all_ok=True，entries=463
- after snapshot：frozen_assets_all_ok=True，entries=463
  - gate1: manifest_sha256=2490d029b53af92ce581f95c1a98d914db573cf7b6af2241a7b958b14b5c97d0, files_checked=12, changed=0
  - gate2: manifest_sha256=1285f2f39e1806770eb30e212612e92c85d84f3588c11cfc2ca612598997cbfc, files_checked=35, changed=0
  - gate3: manifest_sha256=ce6819dfef16c6f7848b50f86a7e0621d75908694da13f7d8df893f6b4063f13, files_checked=42, changed=0
  - gate4: manifest_sha256=4099a39428497ad145472e0f7f2faca67237fe701f46c439873c3db4e7d29dd4, files_checked=11, changed=0
  - gate41: manifest_sha256=d1ffac9e48d010dc6a5857dbea114881051f9d576be16b900061842d855107a3, files_checked=25, changed=0
  - gate42: manifest_sha256=43d0e2ed3b4c59fbe06c5cfe5e2629a0b7133d9f6081303c4efa108b00258d5d, files_checked=246, changed=0
  - gate42c: manifest_sha256=1824bfcdc2e7b95981540991b769ac7564549c1e2aaa21dc5b6a038ab080cc8a, files_checked=92, changed=0
- 冻结 adj6 controller/target/feedforward、BAM wonderduck.json、原始21 checks/安全阈值、Gate1/2/3/4/4.1/4.2/4.2C 历史文件/checkpoint/eval 全部未改；Gate4.2C model_5.pt 已校验未变；所有 Stage1 新文件/运行结果位于独立 Stage1 目录及唯一 run 目录。

## 10. 异常/失败记录与 A/B/C/D 总结

- 异常/停止：**hard_stop=True，reason=grad_norm_preclip_hard（critic pre-clip 447.77>100，iter13首次进入B_hold）**；完成 **13/250 iterations**（13次PPO update、260次optimizer.step）；未自动续训；全部日志/metrics/telemetry/STOP_REASON 保留。
- **A（已验证事实）**：真实执行13次PPO update/260次optimizer.step；actor/critic/optimizer状态已变化（参数更新真实发生）；所有required训练指标、reward组件、normalizer分维、telemetry CSV/TB已记录；preflight 19/19 PASS；冻结463文件条目+7 manifests+历史资产前后一致；无NaN/Inf/OOM/参数非有限/safety termination；STOP_REASON.json已写出；评估未到50点未运行，最终model_250不存在故restore未执行。
- **B（实际训练观察）**：iter1–12早段（<B_hold）reward为负、critic grad多次>10 review、adaptive lr波动、value_loss小幅波动；iter13首次B_hold rollout触发reward跳变(+3.639)与critic value_loss 1292.51/critic pre-clip grad 447.77，触发Gate4临时grad hard-stop；仅13 iter且仅1个B_hold iteration，不能得出T15学习/卸载结论。
- **C（未验证事项）**：原定每50 iter独立3-seed评估没有执行（hard stop在iter13<50），**无任何独立T15/21 checks评估结果**；T15达标/泛化/长期稳定性/停止阈值物理意义均未验证。Stage1授权预算250未完成，未进入Stage2/T12/T10/Phase2/真机。
- **D（后续建议）**：已按停止规则停止，**不得自动续训/重跑/降低hard阈值/改PPO超参**；等待人工审阅本失败报告、telemetry与STOP_REASON，由用户决定后续（若未来需恢复/调整需另行明确授权并新建run）。

