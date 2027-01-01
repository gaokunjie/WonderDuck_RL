# PPO_CONFIG_AUDIT

日期：2026-12-30  
Gate：Gate 3（Residual PPO 配置审计；**未修改官方 WonderDuckOnPolicyRunner；未启动非 smoke 训练**）  
实现：`gate3_common.py` / `residual_trainer.py`；审计测试：`tests/test_ppo_config_audit.py`；结果：`analysis/ppo_config_audit.json`

## 1. 结论

**Gate 3 PPO/模型配置审计 PASS。** 使用已审计安装的 **rsl_rl 5.0.1**（`rsl-rl-lib`）原生 `rsl_rl.algorithms.PPO`、`rsl_rl.models.MLPModel`、`rsl_rl.storage.RolloutStorage` 直接构建独立 trainer，不修改也不继承官方 `WonderDuckOnPolicyRunner`。所有配置在 smoke 前冻结并记录在 `config.json`/`run_meta.json`/checkpoint 中。初始策略均值接近零、探索 std 有界且动作 clip 保证安全；timeout bootstrap 语义单独测试通过。

## 2. 冻结配置

| 项 | 配置值 | 依据/说明 |
|---|---|---|
| rsl_rl | `5.0.1`（实测 metadata） | Gate1/2 已验证依赖；直接调用 PPO/MLPModel/RolloutStorage |
| 训练seed | `1001` | 与固定 eval seeds `0/1/2` 严格分离；CLI拒绝eval seed作训练seed |
| eval seeds | `0,1,2` | Gate1/2固定评估seeds；evaluator拒绝其他seed |
| num_envs | **64 显式** | Gate3仅允许smoke 64；CLI硬性拒绝非64；不使用自动10752 env |
| num_steps_per_env | `24` | 官方 WonderDuck 配置；每iter 64×24=1536 env-steps |
| actor obs | **59D** | Gate2独立contract：48本体+11 phase/sA/sB；无零填充 |
| critic obs | **78D** | actor59+privileged19严格分离 |
| action dim | **14** | residual raw action；joint顺序同Gate1/Gate2 |
| action clip | **[-1,1]** | 训练env step强制 clamp；rl wrapper未额外修改PPO log_prob语义（PPO存储raw action，env执行clipped u；last_residual观测为执行后clipped u） |
| residual scale | **0.01 rad** | Gate2/3冻结接口：`Δq=0.01*u`；注入q_base_pre后、冻结soft clip/rate limiter前 |
| actor hidden | `(512,256,128)` ELU | 沿用官方 WonderDuck actor 规模；`obs_normalization=True` |
| critic hidden | `(512,256,128)` ELU | 官方规模；`obs_normalization=True` |
| Gaussian distribution | `GaussianDistribution(std_type=scalar, init_std=0.3)` | Gate2设计审计范围0.3–0.5，Gate3选保守0.3；Δq σ≈0.003rad，±1 clip≈±0.01rad≈3.33σ；避免初始大幅扰动 |
| actor output init | 最后Linear orthogonal gain=0.01，bias=0 | 保持hidden层梯度非零的同时使初始deterministic mean≈0（probe max abs 0.00086，mean abs0.00029；Δq≈8.6e-6rad）；近似zero-residual起点，不直接把std置0 |
| optimizer | Adam | rsl_rl resolve_optimizer |
| learning_rate | `3e-4` adaptive, desired_kl=0.01 | 残差学习保守初值；smoke中adaptive按KL自动调整；记录实际lr |
| gamma | `0.995` | 有效视野约1/(1-γ)=200控制步=4s，覆盖hold1.5s+return；比0.99更适配15.6s完整轨迹 |
| lam | `0.95` | GAE标准 |
| clip_param | `0.2` | PPO标准 |
| num_learning_epochs / minibatches | `5 / 4` | 官方 WonderDuck配置 |
| entropy_coef | `0.01` | 官方配置量级；探索由Gaussian std直接控制 |
| value_loss_coef | `1.0` | 标准 |
| use_clipped_value_loss | `True` | 标准 |
| max_grad_norm | `1.0` | 标准 |
| normalize_advantage_per_mini_batch | `False` | 全rollout advantage归一化 |
| symmetry / RND / expert BC | **全部关闭/不使用** | 任务非对称；Gate3只做最小PPO，不引入额外扩展 |
| checkpoint save_interval | `5`（smoke） | smoke保存model_5/model_10；也支持其他interval；最终总保存 |
| max episode | 780控制步（15.6s） | 完整HOME→A→B→hold→return→center；正常timeout与安全终止分离 |

## 3. 初始探索与安全边界

- **std 0.3 审计计算**：归一化 residual `u~N(μ,0.3²)`；物理修正 `Δq=0.01*u`，σΔq=0.003 rad；clip ±1对应±0.01 rad=±3.33σ；初始 deterministic mean近似0（probe max abs0.00086），因此初始行为接近冻结adj6而非随机大幅偏离。
- **action clip**：env step `torch.clamp(actions, -1, 1)`强制动作边界；任何超过±1的网络动作被截断，`last_residual`记录执行后的clipped u（初始/重置为0）；smoke中观测到 action_saturation_fraction 约0.001–0.0018，说明主要动作在[-1,1]内部。
- **残差安全**：Gate2 `ResidualAdj6BatchController` 在q_base_pre后、冻结soft/physical clip和0.04/step rate limiter前注入；action clip不绕过冻结安全层；原始21 checks/阈值不变。

## 4. Timeout bootstrap 审计

- Env返回：`dones = terminated | truncated`（long tensor）；`extras["time_outs"] = truncated`（bool tensor）。
  - 安全终止（例如tilt/insufficient soft margin/接触丢失等）→ `terminated=True, truncated=False, time_outs=False`；
  - 正常第780步且无安全失败 → `truncated=True, time_outs=True`；
  - 正常timeout不作为摔倒终止，不触发safety reason（仅记录`time_out_780`）。
- 真实 rsl_rl `PPO.process_env_step` 单元测试（`tests/test_timeout_bootstrap.py`）：
  - 两环境当前value=[2.0,3.0]，reward=[0.5,0.5]，dones=[1,1]，time_outs=[True,False]，gamma=0.995；
  - storage.rewards[0]=[2.49, 0.5]：timeout行=0.5+0.995×2.0=2.49，安全终止行=0.5（无bootstrap）；
  - 两行dones均1，但只有timeout行被bootstrap；`compute_returns`使用`1-dones`终止next value。
- `tests/test_env_auto_reset.py`验证env层：env0安全终止time_outs=False、env1第780步timeout=True、extras/reasons正确；自然780步全env timeout且非safety，dones全1、time_outs全True、自动reset。

## 5. Checkpoint/恢复协议审计

- 保存内容（`ResidualPPOTrainer.save_checkpoint`）：`alg.save()`包含 actor_state_dict（含 `obs_normalizer._mean/_var/_std/count` buffers）、critic_state_dict（含normalizer）、optimizer_state_dict；顶层 `iter`=completed PPO updates；`rng_state`（python random、numpy random、torch CPU、torch CUDA）；`config`、`trainer_audit`、`env_metadata`、`infos`（run_id/timestamp）；保存为唯一文件，若目标已存在抛`FileExistsError`，不覆盖历史。
- 恢复协议：`load_checkpoint(path, strict=True)` 用 `PPO.load` 加载actor/critic/optimizer；`current_iteration=loaded["iter"]`；恢复RNG（CPU ByteTensor rng state转CPU uint8，CUDA rng states列表）；训练循环从下一update继续；不修改历史checkpoint。
- `tests/test_checkpoint_resume.py`（2env tiny pretest，非smoke规模）实测：保存iter2→独立新进程恢复→actor deterministic output max diff **0.0**、normalizer buffers exact、optimizer state checksum/norm/lr match、RNG next draws exact、续训到iter3、新checkpoint `model_3.pt`，重复保存被拒绝。
- 限制：不保存/恢复物理仿真episode状态；恢复从上一步的模型/optimizer/normalizer/RNG/iteration语义继续，但环境从新episode开始（本阶段要求仅验证优化器/normalizer/policy/iteration/随机数恢复与续接）。

## 6. 日志与评估分离审计

- 每个reward component独立写入step/iteration CSV及TensorBoard（`reward_load_mean`、`reward_peak_single_mean`、`reward_peak_roll10_mean`、`reward_support_com_mean`、`reward_posture_mean`、`reward_angvel_mean`、`reward_soft_margin_mean`、`reward_slip_mean`、`reward_torque_sat_mean`、`reward_residual_smooth_mean`、`reward_return_mean`等）。
- 训练日志还记录正式right_load_BW mean/peak、single peak、rolling10 peak、steps_gt15、COM margin、slip L/R、soft margin、torque ratio、saturation、residual magnitude/smoothness、termination reason counts、timeout、episode length（smoke 10iter=240步未到B_hold/timeout，因此部分B_hold指标为0，见SMOKE_TEST_REPORT）。
- Evaluator完全独立：不import trainer，不访问training env；固定eval seeds0/1/2，fresh worker process，单env；调用原始21 checks（未改实现/阈值）+单独T15/peak/rolling/steps/contact/hover/reimpact/COM/slip/soft/torque/return误差；`tests/test_eval_interface.py`验证seeds分离且拒绝非固定seed。
- 训练与评估seed分离：train seed1001 vs eval0/1/2；`eval_residual.py --train-seed 1001`记录分离检查。

## 7. 测试结果

命令：`python tests/test_ppo_config_audit.py` → **PPO_CONFIG_AUDIT_PASS=True**  
命令：`python tests/test_timeout_bootstrap.py` → **TIMEOUT_BOOTSTRAP_TEST_PASS=True**  
命令：`python tests/test_checkpoint_resume.py` → **CHECKPOINT_RESUME_TESTS_PASS=True**

关键数值：actor obs59/critic78/action14；init std=0.30000004；initial actor output max abs=0.000860，mean abs=0.000292；actor last layer weight norm0.0374 vs first layer13.0829；normalizer state keys存在；timeout bootstrap stored rewards [2.49,0.5]；checkpoint actor output diff0.0。

## 8. 风险与未验证项

1. Smoke仅10 iterations；配置初值/权重/课程尚未经过训练验证，不能声称能学成金鸡独立或T15通过。
2. Adaptive lr在smoke中出现较明显调整（见SMOKE_TEST_REPORT迭代日志）；未调参，仅验证机制可运行。
3. `gamma=0.995`、`init_std=0.3`、lr3e-4为审计后初稿；后续正式pilot如调整必须新配置/新run并保留当前配置记录，不得覆盖历史。
4. 无DR课程、无BC、无symmetry/RND；smoke使用nominal物理事件，不代表sim2real鲁棒性。
5. 恢复不保存env物理状态；如需断点精确续接轨迹，需要后续扩展env state checkpoint（当前只满足已审计的模型/优化器/normalizer/RNG/iteration恢复测试）。

## 9. 文件 SHA / commit

| 文件 | SHA256 |
|---|---|
| `gate3_common.py` | `0b743ec87cf073611a22b3ea13bb6b67d6392d8ad47da7bfdd1da379cf9d5bd5` |
| `residual_trainer.py` | `b249f2f3c915e6dc025337e69b17c6d25c542f0242bb15500fec2a0faec2d53f` |
| `tests/test_ppo_config_audit.py` | `f4af24fec9f9f1fd5eb259540265dab30a229ad9fc528537d659d1934806f774` |
| `tests/test_timeout_bootstrap.py` | `3dd3256c293e0780dbb6825e91c2bf55b2b61dd1174901ff154874673fdf93e0` |
| `analysis/ppo_config_audit.json` | `db04ebf0830a4960676a0732c5ea34369e67c6f5c826b6c0cefa0e73164b1048` |
| `analysis/timeout_bootstrap_summary.json` | `3b31c30a11a145f88cc873c820ef820883f827e831f17fe8e12ceae5f50d4818` |

- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate3 docs commit `a3f2fe8bb589c68ea531aee311787f15e7e5cc18`。
- 完整清单：`gate3_manifest.json`。
