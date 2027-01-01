# TRAINING_SYSTEM_REPORT

日期：2026-12-30  
Gate：Gate 3（独立 Residual PPO 最小训练系统；**仅执行一次 64 env × 10 iter smoke；未启动 256/512 env、T15长训、T12/T10、Phase2、真机**）  
独立工作目录：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate3/`

## 1. 基线保护审计

- Gate 3 开始前读取 Gate 1/Gate 2 manifest 并校验：
  - Gate 1 manifest：`analysis/gate1_gate2_sha_before.json`（Gate1 16 项、Gate2 39 项，含冻结基线4文件），全部 SHA 一致；
  - 结束后再次校验，全部仍一致：`analysis/gate1_gate2_sha_after.json`；`gate3_common.verify_gate1_gate2()` 返回 `pass=True`。
- **未修改**：frozen adj6 文件、`baseline_freeze/`、Gate1 `controller_batch.py`/测试/报告、Gate2 `residual_controller.py`/观测/奖励/终止/evaluator/报告、`wonderduck.json`、官方 WonderDuck task、原始21 checks、所有安全阈值。
- Gate 3 全部新代码/日志/报告位于独立目录 `golden_rooster_stage2_rl_gate3/`；历史 run 目录只增不删不覆盖（含 pretest 遗留目录）。
- Gate1/Gate2 基准 commit：`dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate3 文档 commit：`a3f2fe8bb589c68ea531aee311787f15e7e5cc18`。

## 2. 代码结构与职责

| 文件 | 作用 |
|---|---|
| `gate3_common.py` | 只读 import Gate2 组件；Gate1/Gate2 SHA 校验；冻结 PPO 默认配置；`build_actor_critic`（rsl_rl 5.0.1 MLPModel） |
| `residual_vec_env.py` | `ResidualVectorEnv(VecEnv)`：64-env 可并行 Residual PPO 环境（只读 Gate2 controller/obs/rewards/terminations） |
| `residual_trainer.py` | `ResidualPPOTrainer`：独立 PPO 训练循环（rsl_rl `PPO`/`RolloutStorage`/`MLPModel`）、日志、资源采样、checkpoint/resume |
| `train_residual_ppo.py` | smoke-only CLI：硬性要求 `num_envs=64`、`5 <= iterations <= 20`、训练seed≠eval seed0/1/2；唯一 run_id；失败信息保留 |
| `eval_residual.py` | 独立 evaluator：固定 eval seeds0/1/2，fresh process/单env，deterministic policy，调用 Gate2 evaluator 原始21 checks并单列指标 |
| `env_utils.py`/Gate2 modules | 只读复用（Gate2 目录），Gate3 未复制/修改其文件 |
| `tests/*.py` | auto-reset、checkpoint/resume、timeout bootstrap、eval interface、PPO config audit、64-env contract |

## 3. Vectorized Residual Environment（`residual_vec_env.py`）

### 3.1 基础栈
- 显式 `num_envs=64`（smoke）；绝不使用自动推导的 10752；`env_utils.build_env` 调用官方 stand/BAM `sf.build_smoke_cfg(num_envs, train_seed=1001, friction=1.0)` + `ManagerBasedRlEnv`，只使用 startup `foot_friction/encoder_bias/expand_bam_friction_fields`；BAM纯P/kp_fw15/effective vin 6.5–8.2/delay3–6 physics steps/soft factor0.9不变。
- 物理200Hz/控制50Hz；episode 780控制步；`ManagerBasedRlEnv.cfg.auto_reset=False`、terminations清空，由 `ResidualVectorEnv` 自己执行安全/超时判定和独立 auto-reset。

### 3.2 独立 per-env 状态
- `ResidualAdj6BatchController`（Gate2 read-only）：独立 `step_idx/phase/sA/sB`、`int_err`+leak、`anchor/ar_anchor`、`sag/lat`、`applied_prev` rate limiter。
- Env 自身独立：`episode_step (N,)`、`last_residual (N,14)`、`roll_buf (N,10)`/`roll_count`（仅B_hold更新）、`home_com (N,3)`、`init_left/right_sites`、每env episode accumulator、`just_reset_mask`、`_prev_measure_term`。
- 每步残差：policy raw14D → env clamp `[-1,1]`（action clip）→ Gate2 `ResidualAdj6BatchController.compute_step` 内部 `Δq=0.01*u` 注入 `q_base_pre` 后、冻结clip/rate limiter前；不修改 phase/anchor/int/feedback。
- Observation：actor 59D = `ang_vel3 + gravity3 + joint_pos_rel14 (actor含encoder bias) + joint_vel14 + last_residual14 + phase_onehot9 + sA + sB`；critic 78D = actor59 + privileged19；严格分离；`last_residual` 是上一步实际执行的clipped residual u；初始/重置为0。
- Env step顺序：`controller.compute_step(current_measure, u)` → `env.step(raw_action)` → `_measure(prev_com=current_com)` → 字段增强（projected_gravity/base_lin_vel/左足与双足support margin/slip）→ Gate2 termination评估 → reward components独立计算 → episode累加/完成记录 → done env独立auto-reset（env.reset(ids)→写HOME→controller.reset(ids)→清last_residual/roll/episode→重算obs）→返回 obs/reward/done/extras。

### 3.3 terminated / truncated / 780 step / auto-reset 语义
- Phase1：左右足接触全程要求；安全终止条件使用 Gate2 terminations（tilt>35°、非足触地、自碰撞、接触丢失、reimpact、物理越界、实际soft margin<0.03、B_hold左足COM margin<0、非有限、torque>0.30、sat99、slip>5mm）。
- `safety_terminated` = 任一 safety reason；`timeout_mask = (episode_step >= 780) & ~safety_terminated`；`terminated = safety_terminated`；`truncated = timeout_mask`；`dones = terminated | truncated`。
- `extras["time_outs"] = truncated`（仅正常780步timeout为True；安全终止为False），rsl_rl PPO据此只对timeout做 `gamma*value` bootstrap；正常timeout绝不当作摔倒。
- reset 仅重置 `done` 的env（`env.reset(env_ids)` + `write_home_subset` + `controller.reset(ids)` + 清last_residual/roll/episode/obs）；不碰其他env；下一条首步屏蔽 reimpact（接触获取非reimpact）。
- 返回obs：done env为reset后HOME/init phase/last_residual0；非done env为post-step更新；`get_observations` 返回当前obs（training env与eval env完全独立）。

### 3.4 Reward components（全部独立记录）
调用 Gate2 `rewards.py` 独立组件（权重初稿未训练验证）：
- `load`：正式 `right_load_BW_pct`（100*right_fn/W, W=sum(body_mass)*9.81），target15%，upper25%，B_hold/B_transfer/B_return按phase权重，safe_mask门控；
- `peak_single`：单步右负载超soft18%惩罚；`peak_roll10`：**B_hold-only trailing 10步完整窗口**滚动峰值惩罚（不足10步不惩罚、不padding）；
- `support_com`：B_hold左足支撑margin+left share；其他phase双足support polygon margin（静态HOME双足hull；不作为官方检查）；
- `posture`：phase-aware roll/pitch参考（B_hold≈-25.1°/3.28°；A_return/center权重0）；
- `angvel`、`soft_margin`（实际soft margin barrier）、`slip`、`torque_sat`、`residual_smooth`（u变化均方）、`return`（A_return/center，双接触safe gate，terminal bonus仅timeout且简化返回checks通过时）；
- `aggregate_reward_components` 求和并保留每项；每个component均值每步写入 `logs/metrics_step.csv`，每iteration均值/最大值写入 `logs/metrics_iteration.csv` 与TensorBoard `Reward/...`（实际 key `reward_*`）。

## 4. PPO Trainer（`residual_trainer.py`）

- 直接构建 audited rsl_rl 5.0.1：`MLPModel` actor(512-256-128 ELU obs_norm=True Gaussian init_std=0.3)、critic(512-256-128 ELU obs_norm=True)；actor最后Linear orthogonal gain0.01/bias0（初始deterministic residual mean max abs≈0.00086）；`RolloutStorage("rl", num_envs, num_steps_per_env, obs, [14], device)`；`PPO(...)`直接构造（未修改/继承官方 WonderDuckOnPolicyRunner）。
- PPO配置详见 `PPO_CONFIG_AUDIT.md`：lr3e-4 adaptive、gamma0.995、lam0.95、clip0.2、epochs5、minibatches4、entropy0.01、no symmetry/RND。
- 每iteration rollout 24控制步 ×64 env=1536 env-steps；check `obs/rewards/dones/actions` 全部 finite，异常即抛错停止并写 `failure.json`；`process_env_step`更新normalizer、存储奖励/dones、按 `extras["time_outs"]` bootstrap；`compute_returns`/`update` 正常执行。
- 保存：`checkpoints/model_<completed_iter>.pt`（actor/critic/optimizer state、normalizer buffers在模型state dict、`iter`、`rng_state` python/numpy/torch CPU/CUDA、config、env_metadata、infos）；`save_interval=5`；拒绝覆盖已存在checkpoint文件；run目录唯一且 `exist_ok=False`。
- 恢复：`load_checkpoint` 校验/加载actor/critic/optimizer、恢复RNG、设置 `current_iteration=saved["iter"]`；训练从下一iteration继续；`load_checkpoint`拒绝未知/损坏（strict=True）。
- 日志：`logs/metrics_step.csv`（240行/10iter smoke）、`logs/metrics_iteration.csv`（105列）、`logs/tb` TensorBoard、`resources.json`、`summary.json`、`config.json`、`run_meta.json`；每个reward component、right_load_BW mean/peak、rolling10、steps_gt15、COM margin、slip L/R、soft margin、torque ratio、saturation、residual magnitude/smoothness、termination reason counts、timeout、episode length全部记录；episode完成时写 `logs/metrics_episode.csv`（若有完成episode）。
- 资源采样：独立线程每0.5s调用 `nvidia-smi --query-gpu=utilization.gpu,memory.used` 记录GPU util/显存样本；`torch.cuda.max_memory_allocated/reserved`；`resource.getrusage` CPU峰值RSS；总时间/collect/update/env steps/s。

## 5. 独立 Evaluator（`eval_residual.py`）

- 固定 eval seeds **0/1/2**（与训练seed1001分离；CLI/worker拒绝非0/1/2 seed；不import trainer、不修改训练env）。
- worker单env fresh process、加载checkpoint actor（eval模式、deterministic mean）+ actor normalizer buffer、action clip [-1,1]、Gate2 `ResidualAdj6BatchController` + Gate2 observation contract；不使用任何training env/controller状态。
- 输出：完整780步才调用原始21 checks（不改阈值/实现）+ 单独 `T15_mean=right_load_BW B_hold mean`、single_step_peak、rolling_10step_peak、steps_gt15、contact_loss、hover、reimpact、com_margin、slip、soft_margin、torque_ratio、return_error、aux feet share及完整evaluator结果；若提前终止则 `complete_780=False`、原始21 checks全False且带incomplete reason（不伪造完整轨迹指标）。
- 本次 smoke model_10 评估结果见 `SMOKE_TEST_REPORT.md`；评估row CSV保存在 `runs/eval/<run>_seed{0,1,2}/rows.csv`。

## 6. 前置测试结果（smoke前全部通过）

| 测试命令（Gate3目录） | 结果 | 证据 |
|---|---|---|
| `python tests/test_env_auto_reset.py` | PASS | `analysis/auto_reset_test_summary.json` |
| `python tests/test_checkpoint_resume.py` | PASS | `analysis/checkpoint_resume_summary.json` |
| `python tests/test_timeout_bootstrap.py` | PASS | `analysis/timeout_bootstrap_summary.json` |
| `python tests/test_eval_interface.py` | PASS | `analysis/eval_interface_test_summary.json` |
| `python tests/test_ppo_config_audit.py` | PASS | `analysis/ppo_config_audit.json` |
| `python tests/test_env_contract_64.py` | PASS（2步契约预测试） | `analysis/env_contract_64_summary.json` |

- `test_env_auto_reset`：3env 初始契约、非零残差 last_residual obs、env0安全终止/env1 timeout/env2不受影响、subset reset qpos/qvel/controller/last_residual精确不变、自然780步全env timeout非safety、reset clean。
- `test_checkpoint_resume`：独立两进程 tiny2env pretest：保存iter2 checkpoint；新进程恢复后 actor输出diff0.0、normalizer exact、optimizer summary exact、RNG next draws match、iteration 2→续训3、新checkpoint生成、覆盖旧checkpoint被拒绝。
- `test_timeout_bootstrap`：真实rsl_rl `PPO.process_env_step`：timeout行存储reward=0.5+0.995*2=2.49，safety行=0.5，dones均1但 `time_outs=[True,False]`，bootstrap仅timeout。
- `test_ppo_config_audit`：rsl_rl5.0.1、59/78/14维度、action clip1、residual scale0.01、init std0.3、初始输出max abs0.00086、normalizer state dict存在、所有config检查通过。
- `test_env_contract_64`：显式64 env，obs (64,59)/(64,78)，action14，max_episode780，2步 finite/无done，init6.4s、step~42ms。

## 7. 限制/风险

1. Smoke仅10个PPO iteration=240控制步/env（<780，末尾约B_transfer，未到B_hold）；训练日志中 rolling10_peak/steps_gt15/completed episodes/timeout=0 是此长度所致，不能据此判断B_hold/T15策略；B_hold与780 timeout由独立auto-reset测试与smoke后evaluator覆盖。
2. Smoke仅验证最小训练系统可运行与日志/checkpoint/evaluator正确；**没有训练收敛结论**；reward权重、课程、DR均未进行训练验证；当前smoke checkpoint T15 mean约19–21%，未达14–16%。
3. 训练smoke使用 nominal friction1.0/固定startup BAM随机/无interval push/无速度噪声（`build_smoke_cfg`启动事件），非最终DR配置；训练协议审计只说明最小链路，不宣称鲁棒训练已配置。
4. Env不保存/恢复物理episode状态到checkpoint；重启恢复只保证policy/optimizer/normalizer/RNG/iteration一致，训练环境从新episode开始（符合本阶段checkpoint恢复测试要求；未宣称跨进程轨迹级bitwise续接）。
5. 训练日志中 `com_margin_mean` 跨所有phase平均包含 init/A 阶段左足单脚margin为负的时段；评估时COM margin仅 B_hold左足定义；不可混淆。
6. 未导出ONNX、未接真机、未实现Phase2、未启动256/512/large/T15长训/T12/T10。

## 8. 文件 SHA 与 Git commit

| 文件 | SHA256 |
|---|---|
| `gate3_common.py` | `0b743ec87cf073611a22b3ea13bb6b67d6392d8ad47da7bfdd1da379cf9d5bd5` |
| `residual_vec_env.py` | `aa279bd6583346d4550e06945e57ba109d112087b76192350a508c29f8a2f4d1` |
| `residual_trainer.py` | `b249f2f3c915e6dc025337e69b17c6d25c542f0242bb15500fec2a0faec2d53f` |
| `train_residual_ppo.py` | `cac267e148befe526f71787d51e993ff42ff04f6ee30387929264663de473164` |
| `eval_residual.py` | `081c426ca6035a18da816950524b776f9d021f4b431b45a14f7f956783b330d4` |
| 冻结基线 commit | `dbe5707ae5b47ce327db9d3dead10b46402d0695` |
| Gate3 docs commit | `a3f2fe8bb589c68ea531aee311787f15e7e5cc18` |

- 完整 Gate3 文件（代码/测试/报告/analysis/run summary）SHA：`gate3_manifest.json`。
- Gate1/Gate2 SHA 校验：`analysis/gate1_gate2_sha_before.json`、`analysis/gate1_gate2_sha_after.json`，均 `pass=True`。

**Gate 3 完成并按要求停止；等待人工审阅与下一阶段批准。**
