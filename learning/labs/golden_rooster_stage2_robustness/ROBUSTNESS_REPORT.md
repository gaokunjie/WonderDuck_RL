# L-M1a 通过候选的扰动鲁棒性实验报告

日期：2026-12-30  
独立实验目录：`learning/labs/golden_rooster_stage2_robustness/`  
脚本：`controller_robust.py`（基于 `controller_fullpose_fix.py`，新增内存内 override：`--friction`、`--vin-min/max`、`--delay-min/max`、`--bias-min/max`、`--obs-noise-q-rad/qv/rpy-deg/com-mm/ang`、`--a-lhr-bias`；所有标定文件和历史库/历史实验均未改动）  
最终候选：`target_trimmed_small4_adj6.json`（B 期望姿态）、`ff_b_trimmed_small4.json`（来自 `golden_rooster_stage2_fullpose_fix/`）、`--a-lhr-bias -0.02`、center 矢状面修复 + 积分泄漏 0.5/s + 全姿态 B 相位静态前馈。  
官方验收阈值始终未修改；未启动 PPO、无真机操作；并行仿真最多同时 3 个，从未开第 4 个。

## 1. 基线候选（adj2，nominal 3 seed）已通过，但余量薄

`target_trimmed_small4_adj2.json` 在 friction=1.0、vin 6.5–8.2V、delay 3–6 下 seed0/1/2 全部 Strict PASS；但 seed0 全流程 soft_min 0.0301 rad（阈值 0.03），seed1 右滑移 4.72mm（阈值 5），并且初步扰动发现 friction=1.1 与 vin=6.2V 时 `left_hip_roll` 全流程 soft_min 分别 0.0277/0.0256 rad 失败（发生在 A_hold/B_transfer 过渡过冲及 B_hold 实际角度超软限位余量），因此需要增加软限位余量与滑移余量。

## 2. 鲁棒性改进（adj4/adj6）

1. **adj4**（`target_trimmed_small4_adj4.json`）：在原始柔顺平衡期望姿态基础上，用 CPU MuJoCo IK 把目标右足相对 HOME 的 xy 位移缩放至原位移的 **0.50**，左髋 roll 目标降低 0.020 rad；加入 `--a-lhr-bias -0.01` 抑制 A_hold/B_transfer 早期 left_hip_roll 过冲。  
   - 结果：单因素扰动全部 Strict PASS：friction 0.8/0.9/1.1/1.2、vin 固定 6.2V/8.2V、delay 4–8/6–10、编码器 bias 范围 ±0.03 rad（原 ±0.015）、观测噪声（q σ=0.005 rad、qvel σ=0.05、rpy σ=0.5°、COM σ=1mm、角速度 σ=0.05）；nominal seed0/1/2 也全部 PASS。  
   - 但**组合最坏条件** friction1.1/1.2 + vin6.2V + delay6–10 时 soft_min 0.0295/0.0270 rad，仅因软限位余量差 0.0005–0.003 rad 失败。
2. **adj6**（`target_trimmed_small4_adj6.json`）：在 adj4 基础上再把左髋 roll 目标降低 0.006 rad 并把 `--a-lhr-bias` 加强到 **-0.02**，进一步增加软限位余量。
   - nominal（friction1.0、vin6.5–8.2V、delay3–6）seed0/1/2 **全部 PASS**；
   - 组合最坏条件（friction1.2、固定 vin=6.2V、delay 6–10 物理步=30–50ms）seed0/1/2 **全部 PASS**；
   - 所有结果无其他接触、无自碰撞、无 NaN、无饱和，力矩比 ≤0.222（阈值 0.30）。

## 3. 最终结果汇总

### 3.1 adj6 nominal（官方配置，三 seed）

| seed | PASS | hold margin 均值/最小 (mm) | 右足负载 (%) | soft_min (rad) | 滑移 L/R (mm) | 返回 x/y (mm) | 力矩比 |
|---:|:---:|---:|---:|---:|---:|---:|---:|
| 0 | True | 1.85 / 1.72 | 20.3 | 0.0350 | 1.85 / 4.34 | 0.23 / -0.67 | 0.176 |
| 1 | True | 1.48 / 1.29 | 19.4 | 0.0359 | 1.91 / 4.67 | 0.05 / -0.36 | 0.183 |
| 2 | True | 1.79 / 1.68 | 20.8 | 0.0350 | 1.84 / 4.31 | 0.25 / -0.73 | 0.178 |

### 3.2 adj6 组合最坏条件（friction=1.2、vin=6.2V、delay 6–10 步，三 seed）

| seed | PASS | hold margin 均值/最小 (mm) | 右足负载 (%) | soft_min (rad) | 滑移 L/R (mm) | 返回 x/y (mm) | 力矩比 |
|---:|:---:|---:|---:|---:|---:|---:|---:|
| 0 | True | 2.24 / 2.00 | 23.6 | 0.0333 | 1.64 / 3.75 | -0.80 / -1.27 | 0.215 |
| 1 | True | 2.46 / 2.24 | 20.5 | 0.0327 | 1.66 / 4.01 | -0.70 / -1.19 | 0.217 |
| 2 | True | 1.97 / 1.93 | 23.7 | 0.0334 | 1.78 / 3.56 | -1.03 / -1.14 | 0.222 |

### 3.3 adj4 单因素扰动矩阵（seed0，全部 PASS）

| 扰动 | hold margin 均值 (mm) | soft_min (rad) | 滑移 L/R (mm) | 返回 x/y (mm) |
|---|---:|---:|---:|---:|
| friction 0.8 | 2.22 | 0.0346 | 1.52/4.29 | 0.62/0.08 |
| friction 0.9 | 2.32 | 0.0342 | 1.63/4.30 | 0.50/-0.55 |
| friction 1.1 | 1.95 | 0.0348 | 1.58/3.82 | -0.89/-0.15 |
| friction 1.2 | 1.45 | 0.0329 | 1.56/3.67 | -0.96/-0.32 |
| vin 固定 6.2V | 3.15 | 0.0329 | 1.89/4.01 | 0.26/-1.17 |
| vin 固定 8.2V | 1.85 | 0.0358 | 1.64/4.55 | 0.12/-0.14 |
| delay 4–8 步 | 2.23 | 0.0346 | 1.54/4.28 | 0.09/-0.46 |
| delay 6–10 步 | 2.27 | 0.0348 | 1.48/4.27 | 0.05/-0.55 |
| 编码器 bias ±0.03 rad | 2.31 | 0.0346 | 1.49/4.37 | 0.10/-0.47 |
| 观测噪声* | 2.56 | 0.0319 | 1.48/4.29 | -0.00/-0.49 |

*观测噪声：q σ=0.005 rad、qvel σ=0.05、roll/pitch σ=0.5°、COM σ=1mm、角速度 σ=0.05（控制器读取的测量值加噪，验收指标仍用无噪真实状态）。

## 4. 结论与限制

- 通过针对性的接触感知目标重定向（右足目标位移 0.50×原位移）、A 相 left_hip_roll 目标偏置、center 矢状面修复、积分泄漏和全姿态 B 相位静态前馈，候选在 nominal 3 seeds 与组合最坏执行器/摩擦/延迟条件下三 seed 均通过全部原始官方 L-M1a 检查。
- 观测噪声与 bias 扰动通过，但噪声实验仅在 seed0 单 seed、有限幅度下测试；尚未做长时间电池衰减、地面坡度/不平、IMU 安装偏差等实机因素测试，不能据此宣称硬件可直接部署。
- 当前右足负载约 20–24%BW（<50%BW），满足 L-M1a；未进入 L-M1b（<10%BW）、L-M1c（<5%），未启动 PPO，未连接或驾驶真机。
