# SMOKE_TEST_REPORT

日期：2026-12-30  
Gate：Gate 3（**唯一一次 64 env × 10 PPO iteration smoke**，单训练进程）  
运行目录：`learning/labs/golden_rooster_stage2_rl_gate3/runs/smoke_gate3_64env_10it_seed1001_20261230_223734/`  
结果：**SMOKE_OK（完成，无失败）**；未启动 256/512 env、T15长训、T12/T10、Phase2、真机。

## 1. 前置测试（smoke前全部通过）

| 测试 | 结果 | 证据 |
|---|---|---|
| `tests/test_env_auto_reset.py` | PASS | `analysis/auto_reset_test_summary.json` |
| `tests/test_checkpoint_resume.py` | PASS | `analysis/checkpoint_resume_summary.json` |
| `tests/test_timeout_bootstrap.py` | PASS | `analysis/timeout_bootstrap_summary.json` |
| `tests/test_eval_interface.py` | PASS | `analysis/eval_interface_test_summary.json` |
| `tests/test_ppo_config_audit.py` | PASS | `analysis/ppo_config_audit.json` |
| `tests/test_env_contract_64.py` | PASS | `analysis/env_contract_64_summary.json` |

Gate1/Gate2 manifest SHA 在 smoke 前后校验未变（`analysis/gate1_gate2_sha_before.json`、`analysis/gate1_gate2_sha_after.json`，`pass=True`）。

## 2. 启动配置与命令

```
cd learning/labs/golden_rooster_stage2_rl_gate3
python train_residual_ppo.py --num-envs 64 --iterations 10 --seed 1001 \
    --save-interval 5 --run-id smoke_gate3_64env_10it_seed1001_20261230_223734
```

- **num_envs=64 显式**（CLI硬性拒绝非64；未使用自动10752）；
- **iterations=10**（符合5–20 smoke限制）；
- 单训练进程；无并发其他训练/仿真进程；
- training seed=1001；eval seeds固定0/1/2，分离；
- rsl_rl 5.0.1 PPO，actor obs59D/critic78D/action14D，residual scale0.01rad，action clip[-1,1]，Gaussian init_std0.3，配置详见 `PPO_CONFIG_AUDIT.md`；
- 每 iteration `num_steps_per_env=24`：64×24=1536 env-steps；总10×1536=15,360 envsteps；每个环境累计240控制步（<780，尚未到episode timeout/B_hold；见第5节）。

## 3. 运行结果

- 退出码 **0**；`status: completed`；`final_iteration=10`；无 `failure.json`；
- 训练期间未出现 NaN、Inf、OOM、状态污染、reset 错误、安全终止逻辑异常、checkpoint 恢复异常；每次step的obs/rewards/dones/actions均通过 finite检查；未触发安全终止（`safety_termination_count=0`）、timeout=0、已完成 episode=0；
- stdout日志：`runs/smoke_gate3_64env_10it_seed1001_20261230_223734.stdout.log`
- 运行产物（全部保留）：
  - `config.json`、`run_meta.json`（含config/env_metadata/audit/Gate1/2验证/代码SHA）、`summary.json`、`resources.json`
  - `checkpoints/model_5.pt`（SHA256 `923f165195d00dd4a05d1674e27ead449fb4ce0c31a2aa88d635e7526645d7e8`）
  - `checkpoints/model_10.pt`（SHA256 `8193ec2f99611a173bcf9e1dc72c62880d31d7c2652a010ecbacbd8f13ef2f24`）
  - `logs/metrics_step.csv`（240行，逐控制步全部reward components与指标，105列左右）
  - `logs/metrics_iteration.csv`（10行、105列）
  - `logs/tb/events.out.tfevents.*`（TensorBoard）
  - 注：无 `metrics_episode.csv`，因240步<780且无早期安全终止，本smoke没有完整episode完成；episode日志代码在auto-reset测试/已完成episode路径验证。

### 3.1 资源记录

| 指标 | 实测值 |
|---|---:|
| 总运行时间 | **10.2648 s** |
| Rollout collect 总时间 | 9.6286 s |
| PPO update 总时间 | 0.5648 s（平均约0.0565 s/iteration；单iter 0.0479–0.0953s） |
| 总 env steps | 15,360 |
| env steps/s（总体） | **1,496.4**（各iteration约1,301–1,554） |
| GPU（A4000 16GB）峰值显存（nvidia-smi样本） | **1,759 MiB** |
| PyTorch GPU peak allocated / reserved | 33.72 MiB / 60.00 MiB |
| GPU util 平均 / 最大（20个采样） | **42.95% / 50%** |
| CPU进程峰值RSS | 8,267.3 MB（约8.07 GiB） |
| 采样数 | 20（0.5s间隔） |

资源远低于16GB GPU/30GB内存；无OOM。

### 3.2 每 iteration 日志摘要

| iter | collect s | update s | env steps/s | reward mean | right_load_BW mean % | single peak % | rolling10 peak % | steps_gt15 | timeouts | completed eps | lr | action_std | residual mag mean | smoothness mean | action sat frac |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0854 | 0.0953 | 1301 | 1.9674 | 51.054 | 56.602 | 0 | 0 | 0 | 0 | 1e-5 | 0.30209 | 0.2384 | 0.1749 | 0.00102 |
| 2 | 0.9381 | 0.0517 | 1552 | 0.6182 | 50.730 | 56.817 | 0 | 0 | 0 | 0 | 3.375e-5 | 0.30314 | 0.2409 | 0.1820 | 0.00121 |
| 3 | 0.9289 | 0.0592 | 1554 | 1.3309 | 44.566 | 49.746 | 0 | 0 | 0 | 0 | 1e-5 | 0.30319 | 0.2440 | 0.1828 | 0.00107 |
| 4 | 0.9397 | 0.0525 | 1548 | 1.6382 | 30.796 | 35.508 | 0 | 0 | 0 | 0 | 1e-5 | 0.30323 | 0.2448 | 0.1837 | 0.00140 |
| 5 | 0.9533 | 0.0514 | 1529 | 0.5337 | 23.938 | 30.579 | 0 | 0 | 0 | 0 | 2.25e-5 | 0.30352 | 0.2422 | 0.1828 | 0.00130 |
| 6 | 0.9567 | 0.0541 | 1520 | 1.3799 | 25.392 | 32.762 | 0 | 0 | 0 | 0 | 2.563e-4 | 0.30386 | 0.2431 | 0.1834 | 0.00093 |
| 7 | 0.9706 | 0.0481 | 1508 | 1.6062 | 22.321 | 27.524 | 0 | 0 | 0 | 0 | 1.139e-4 | 0.30504 | 0.2429 | 0.1852 | 0.00102 |
| 8 | 0.9557 | 0.0479 | 1530 | 2.7189 | 16.013 | 19.463 | 0 | 0 | 0 | 0 | 1e-5 | 0.30543 | 0.2454 | 0.1835 | 0.00116 |
| 9 | 0.9451 | 0.0520 | 1540 | 2.3749 | 18.706 | 21.318 | 0 | 0 | 0 | 0 | 1e-5 | 0.30544 | 0.2481 | 0.1860 | 0.00107 |
| 10 | 0.9549 | 0.0526 | 1525 | 2.4525 | 16.894 | 18.972 | 0 | 0 | 0 | 0 | 7.594e-5 | 0.30551 | 0.2487 | 0.1860 | 0.00177 |

（上表 `right_load_BW mean`/peak 是全phase/全env在当时的均值/峰值，包含了init/A/B_transfer；因240步尚未到B_hold，**不能**当作T15 B_hold指标；`rolling10 peak`仅B_hold完整10步窗口计算，故本smoke为0；`steps_gt15`仅在B_hold计数，故为0。模型/权重未调参，reward/lr波动属smoke现象，不宣称训练有效。）

- 日志包含的独立reward components（均值记录于step/iteration CSV/TB）：load、peak_single、peak_roll10、support_com、posture、angvel、soft_margin、slip、torque_sat、residual_smooth、return；另外记录right_load_BW mean/peak、single_step_peak、rolling10_peak、steps_gt15_count、COM margin mean/min、slip left/right max、soft_margin_min、torque_ratio_max、saturation_count、residual_magnitude mean/max、residual_smoothness mean、action_saturation_fraction、termination各reason计数、timeout_count、episode_length mean等。
- 所有reward component在smoke中均独立计算并记录（即使某phase权重为0也有对应列，例如return/rolling在240步内为0）。

## 4. Smoke后独立评估（固定eval seeds 0/1/2）

命令（eval与训练分离，fresh worker进程/单env，不触碰训练环境）：  
`python eval_residual.py --checkpoint <smoke model_10.pt> --seeds 0 1 2 --train-seed 1001 --output analysis/eval_smoke_model10.json`

结果：三seed均**完整780步**、合法结束 `time_out_780`（无safety终止）、原始 **21/21 checks全true**。关键指标（**smoke仅验证接口/安全/日志，T15目标未通过；不宣称训练成功**）：

| 指标 | seed0 | seed1 | seed2 |
|---|---:|---:|---:|
| complete 780 | True | True | True |
| 原始21 checks pass | 21/21 | 21/21 | 21/21 |
| T15_mean（B_hold right_load_BW mean%） | **19.8588** | **19.2250** | **20.9432** |
| single-step peak % | 26.0039 | 21.7877 | 29.2834 |
| rolling 10-step peak % | 22.8043 | 20.1584 | 23.4818 |
| steps_gt15 | 75 | 75 | 75 |
| contact loss (right/left whole) | 0 / 0 | 0 / 0 | 0 / 0 |
| hover (right/left z>2mm whole) | 0 / 0 | 0 / 0 | 0 / 0 |
| reimpact (whole/hold) | 0 / 0 | 0 / 0 | 0 / 0 |
| COM margin hold mean/min mm | 1.865 / 1.753 | 1.431 / 1.267 | 1.751 / 1.645 |
| slip left / right max mm | 1.797 / 4.354 | 1.885 / 4.659 | 1.839 / 4.352 |
| soft margin hold min / whole min rad | 0.03582 / 0.03511 | 0.03661 / 0.03592 | 0.03593 / 0.03523 |
| torque ratio max | 0.1773 | 0.1834 | 0.1763 |
| saturation count | 0 | 0 | 0 |
| return residual x / y mm | +0.155 / -0.640 | +0.131 / -0.235 | +0.274 / -0.646 |

- 21/21 checks通过与安全/返回保持有效，但 **T15_mean 19.86/19.22/20.94% 未进入14–16%带、单步峰值/rolling/steps_gt15均未达T15/T10门控**；这与仅10 PPO iteration、未调参/未开启完整训练/DR的预期一致，明确记录为“smoke checkpoint 只证明训练/评估系统可运行，不是通过候选”。
- 评估结果JSON：`analysis/eval_smoke_model10.json`；每个seed逐step rows CSV在 `runs/eval/smoke_gate3_64env_10it_seed1001_20261230_223734_seed{0,1,2}/rows.csv`。

## 5. 重要限制/解读

1. 10 iterations共240控制步/环境，小于780；环境在末尾约处于B_transfer，尚未进入B_hold。因此训练日志中B_hold专属指标（rolling10 peak、steps_gt15、completed episodes、timeout）为0是**采样长度导致**，不是逻辑缺失；auto-reset测试单独验证了780 timeout；独立evaluator完成了完整780步评估并给出B_hold指标。
2. Smoke奖励曲线/加载/学习率变化只说明闭环运行；权重、curriculum、DR、学习率调度未经过调参/验证；不得把训练reward当验收，也不得把21/21安全通过误读为卸载成功。
3. 训练smoke在nominal friction=1.0/启动BAM随机/无interval push设置下运行；这不是完整DR训练配置。
4. 未导出ONNX；未启动256/512 env、T15长时间训练、T12/T10、Phase2、真机；未自动升级任何规模。
5. 保留的预测试/调试失败记录：`test_checkpoint_resume.py` 初次运行发生过编程错误（`MLPModel`参数名、RNG ByteTensor device）后修复重跑通过；其run目录/日志保留；smoke本身一次成功无失败。`eval_residual.py` 首次评估因相对路径/worker chdir导致FileNotFoundError后修复并成功重跑；相关失败日志保留（未删除历史）。

## 6. 文件 SHA / commit

| 文件 | SHA256 |
|---|---|
| `run_meta.json` | `85af8bab319da50922f1269c0d4e24930c6529e6103b822916c8caa7909538fb` |
| `config.json` | `a173a10a24930364925eefbdfda9a5091a5d471029a090ae60eb33c81916b275` |
| `summary.json` | `2e272361c12f418cb3a8b21a3c21f67545273426191ef6e7c6468ced0e962d29` |
| `resources.json` | `458427506a4f74fdf303c76eab34d53e79e0efdb891c0056b1f26c9e94fe8e41` |
| `logs/metrics_iteration.csv` | `fad14c2cebbdfd1425f1de2575e892927328e7528225edd427e7031a3ed6fb37` |
| `logs/metrics_step.csv` | `a3133a1011dafe7a6aa9e84fbe07ca4997155b0a85b6962b26e07669d4e5da7d` |
| `checkpoints/model_5.pt` | `923f165195d00dd4a05d1674e27ead449fb4ce0c31a2aa88d635e7526645d7e8` |
| `checkpoints/model_10.pt` | `8193ec2f99611a173bcf9e1dc72c62880d31d7c2652a010ecbacbd8f13ef2f24` |
| `analysis/eval_smoke_model10.json` | `9595453503b5d5e46148cd45037b5220381223740f3bdbb2184d7c42b805dc85` |

- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate3 docs commit `a3f2fe8bb589c68ea531aee311787f15e7e5cc18`。
- 完整清单：`gate3_manifest.json`。

**Gate 3 完成 smoke 并严格停止；等待人工审阅和下一阶段批准，不自动升级训练规模。**
