# GATE42C_EVALUATION_REPORT

日期：2026-12-31 11:41:02  
Gate：Gate 4.2C 独立 evaluator（fresh process per seed，seeds 0/1/2，完整 780 步，deterministic policy）  
Checkpoint：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_5.pt`  
Checkpoint SHA256：`1391583d69be7c3d4297184e76ccb72d5d7c9920b8e8fcab1187ac5cee7e6211`  
Train seed：2001；Eval seeds：[0, 1, 2]；seeds_separated=True；evaluator independent=True  
Eval directory：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/eval`

> 独立 evaluator 不 import 训练 trainer / Gate4.2 training env；每个 seed fresh subprocess、fresh single env、无训练在线状态/训练 seed；原始 21 checks/阈值冻结不改。

## 1. 三 seeds 汇总

- all_complete_780=True；all_pass_21=True

| seed | steps | complete780 | termination | pass21 | T15_mean% | peak% | rolling10 peak% | steps_gt15 | slip L/R max mm | COM margin hold mean/min mm | soft hold min rad | torque max | return xy residual mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 780 | True | time_out_780 | True | 20.1243 | 28.9082 | 22.934 | 75 | 1.815/4.349 | 1.911/1.809 | 0.035789 | 0.1763 | 0.2007/-0.6203 |
| 1 | 780 | True | time_out_780 | True | 19.2063 | 23.1722 | 19.8602 | 75 | 1.908/4.657 | 1.454/1.294 | 0.036526 | 0.1856 | 0.09846/-0.287 |
| 2 | 780 | True | time_out_780 | True | 19.9466 | 26.481 | 22.2012 | 75 | 1.811/4.375 | 1.859/1.763 | 0.035442 | 0.1819 | 0.1943/-0.6233 |

## 2. 每个 seed 原始 21 checks（A）

| check | seed0 | seed1 | seed2 |
|---|---|---|---|
| hold_right_load_lt_50pct_bw | True | True | True |
| hold_left_is_primary_support_gt_50pct | True | True | True |
| hold_right_foot_in_contact_light | True | True | True |
| hold_com_margin_mean_ge_1p0mm | True | True | True |
| hold_com_margin_min_ge_0mm | True | True | True |
| left_hip_roll_soft_margin_ge_0p03rad | True | True | True |
| all_joint_soft_margin_ge_0p03rad | True | True | True |
| all_joint_soft_margin_ge_0p03rad_whole_run | True | True | True |
| max_torque_ratio_le_0p30 | True | True | True |
| max_slip_le_5mm | True | True | True |
| no_other_body_ground_contact | True | True | True |
| no_self_collision_sensor | True | True | True |
| no_nan_or_nonfinite | True | True | True |
| max_tilt_le_35deg | True | True | True |
| no_actuator_saturation_99 | True | True | True |
| min_physical_margin_gt_0 | True | True | True |
| return_center_y_residual_le_2mm | True | True | True |
| return_center_x_residual_le_2mm | True | True | True |
| return_center_roll_le_3deg | True | True | True |
| return_center_pitch_le_3deg | True | True | True |
| return_center_both_feet_contact | True | True | True |

## 3. Contact / hover / reimpact / termination 细节（B）

| seed | right contact loss hold | left contact loss hold | right hover hold | left hover hold | reimpact whole | reimpact hold | terminated safety | termination reasons |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | False | time_out_780 |
| 1 | 0 | 0 | 0 | 0 | 0 | 0 | False | time_out_780 |
| 2 | 0 | 0 | 0 | 0 | 0 | 0 | False | time_out_780 |

## 4. 与冻结 adj6 基线与 smoke 目标的关系（B/C）

- 冻结 adj6 基线正式/历史 B_hold mean 约 20.3378/19.3874/20.7644%、single peak约28.87/23.60/31.85%。本 smoke 三 seed 的 T15_mean=20.1243/19.2063/19.9466%（不在14–16%带）、single-step peak=28.9082/23.1722/26.4810%（均≥20%阈值），按冻结 T15 判据 **T15 未通过**；仅原始21 checks全通过/完整780/无contact loss/hover/reimpact；这是5-iter集成 smoke 的预期边界结果，**不将任何结果描述为 T15 成功或学习效果**。
- 本轮训练 rollout 只经历 5×24=120 步/env（早段，尚未到B_hold），因此本评估是对近初始策略+5次真实更新的接口/安全/可评估性验证；若结果接近基线/初始策略属预期（CI）。

## 5. A/B/C/D 总结

- **A**：独立 fresh worker/seeds0/1/2/deterministic/完整780/原始21 checks 由冻结 Gate2 evaluator 计算；训练/评估 seed 隔离（2001 vs 0/1/2）；未使用训练 env 状态。
- **B**：上述三 seed 数值与 termination/contact/hover/reimpact/COM/slip/soft/torque/return 结果来自真实仿真评估。
- **C**：5 iteration smoke 的评估不能证明 T15 收敛/泛化/扰鲁棒性；T15 mean/peak/rolling仅为报告指标，是否达到冻结 T15 gate由人工按冻结契约判断，本阶段不宣称成功。
- **D**：除非下一阶段获明确批准，不自动继续 stage1/250 iter/更多 env/T12/T10/Phase2/真机。

