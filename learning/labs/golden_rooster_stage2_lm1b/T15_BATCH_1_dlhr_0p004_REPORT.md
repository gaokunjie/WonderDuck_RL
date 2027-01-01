# L-M1b T15 第一批结果：dlhr_b=+0.004 rad（seed 0/1/2）

日期：2026-12-30
状态：三 seed 全部完成并暂停；未启动 +0.008、T12、T10、PPO、真机。所有 run/python 进程已结束，批后检查无残留进程；GPU 显存使用批前 900MiB、批后 899MiB / 16376MiB，可用内存正常。

## 配置（冻结 adj6 + 单参数 P1）

- 唯一改动参数：`--dlhr-b 0.004`（B 相位 left_hip_roll 目标 +0.004·sB）。
- 其余冻结：`--scheme C4 --path-style direct --z-arc 0.008 --return-b-s 4.0 --kp-lat-y 0 --kp-lat-roll 0 --kd-lat-vy 0 --sag-a-return 1 --sag-a-gain 0.5 --kp-joint 1.53929 --ki-joint 0.70059 --support-ki-scale 2.0254 --ff-lhr 0 --center-sagittal 1 --int-leak 0.5 --a-lhr-bias -0.02`，冻结 `target_trimmed_small4_adj6.json` / `ff_b_trimmed_small4.json`；friction=1.0、vin6.5–8.2V、delay3–6。
- 输出目录：`runs/t15_dlhr_0p004_seed{0,1,2}/`（config.json、summary.json、metrics.csv、stdout.log 完整保留）。

## 1. 结论

三个 seed 的 **21 项官方 checks 全部 true**，T15 安全/接触/数据有效性检查全部通过；但 **T15 目标未通过**：`right_load_BW_pct` 均值 19.69% / 19.12% / 19.69%，均不在 14.0–16.0% 带内；单步峰值 28.83% / 24.20% / 25.23%，均不满足 <20.0%。属于目标未达到（卸载量不足），不是安全失败；无接触丢失/离地/再撞击。按规则暂停，不自动启动 +0.008。

## 2. 全部 21 项官方 checks（三个 seed 均 true）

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

## 3. 全部 T15 checks

| T15 check | seed0 | seed1 | seed2 |
|---|---|---|---|
| hold_window_complete | True | True | True |
| hold_metric_valid | True | True | True |
| all_steps_metric_valid | True | True | True |
| right_load_bw_mean_in_14_16pct | False | False | False |
| right_load_bw_peak_lt_20pct | False | False | False |
| right_contact_all_trajectory | True | True | True |
| left_contact_all_trajectory | True | True | True |
| no_unexpected_liftoff | True | True | True |
| no_reimpact | True | True | True |
| all_21_official_checks | True | True | True |

- 官方 checks 失败项：无。T15 失败项（三 seed 相同）：`right_load_bw_mean_in_14_16pct`、`right_load_bw_peak_lt_20pct`。

## 4. right_load_BW_pct（正式指标，B_hold 75 步）

| seed | mean | min | median | p95 | max（单步峰值） | 峰值步号 | 10步滚动峰值 | >10/12/15/20% 步数 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 19.6867 | 15.5244 | 18.5442 | 24.8048 | 28.8265 | 337 | 23.5359 | [75, 75, 75, 21] |
| 1 | 19.1212 | 16.5114 | 19.0795 | 19.9408 | 24.2024 | 347 | 19.9095 | [75, 75, 75, 4] |
| 2 | 19.6878 | 16.4594 | 18.6684 | 24.8816 | 25.2270 | 362 | 22.2620 | [75, 75, 75, 19] |

## 5. right_share_feet_pct（辅助对照，B_hold 75 步）

| seed | mean | min | median | p95 | max | 峰值步号 | 10步滚动峰值 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 19.7152 | 15.4163 | 18.5180 | 24.8458 | 29.6637 | 337 | 23.8370 |
| 1 | 19.1162 | 16.3264 | 19.0786 | 19.9536 | 24.4032 | 347 | 19.8863 |
| 2 | 19.6817 | 16.3902 | 18.6311 | 24.8221 | 25.3741 | 362 | 22.2769 |

## 6. 左右足法向力与接触事件（全流程 780 步）

| seed | 左足最大法向力 全流程 / 步(阶段) (N) | 左足 B_hold 最大 (N) | 右足全流程最大 (N) | 右足 B_hold 均值/最小/最大 (N) | 接触缺失 L/R | 意外离地 L/R | reimpact L/R | 接触切换 L/R | 力跳变>0.1BW L/R | min_cnt L/R | hover(z>2mm) L/R | 最大 z L/R (mm) |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 7.373 / st414(B_return) | 6.520 | 4.679 | 1.507/1.188/2.207 | 0/0 | 0/0 | 0/0 | 58/207 | 22/13 | 2/1 | 0/0 | -0.82/-0.24 |
| 1 | 7.302 / st430(B_return) | 6.478 | 4.841 | 1.464/1.264/1.853 | 0/0 | 0/0 | 0/0 | 72/133 | 8/3 | 3/1 | 0/0 | -0.80/-0.30 |
| 2 | 7.296 / st427(B_return) | 6.427 | 4.657 | 1.507/1.260/1.931 | 0/0 | 0/0 | 0/0 | 60/198 | 15/4 | 3/1 | 0/0 | -0.81/-0.23 |

## 7. 左腿各关节跟踪误差（rad，B_hold 与全流程）与左腿软限位

| seed | 阶段 | left_hip_yaw | left_hip_roll | left_hip_pitch | left_knee | left_ankle |
|---:|---|---:|---:|---:|---:|---:|
| 0 | B_hold mean/max | 0.0005/0.0011 (st361,B_hold) | 0.0042/0.0053 (st291,B_hold) | 0.0049/0.0081 (st291,B_hold) | 0.0087/0.0115 (st365,B_hold) | 0.0051/0.0088 (st360,B_hold) |
| 0 | 全流程 mean/max | 0.0065/0.0330 (st456,B_return) | 0.0198/0.0927 (st627,A_return) | 0.0140/0.0641 (st2,init) | 0.0295/0.1380 (st629,A_return) | 0.0077/0.0477 (st2,init) |
| 1 | B_hold mean/max | 0.0013/0.0022 (st291,B_hold) | 0.0006/0.0013 (st291,B_hold) | 0.0053/0.0091 (st292,B_hold) | 0.0161/0.0193 (st365,B_hold) | 0.0018/0.0051 (st292,B_hold) |
| 1 | 全流程 mean/max | 0.0057/0.0292 (st455,B_return) | 0.0164/0.0802 (st623,A_return) | 0.0129/0.0506 (st2,init) | 0.0276/0.1138 (st624,A_return) | 0.0061/0.0393 (st2,init) |
| 2 | B_hold mean/max | 0.0005/0.0013 (st291,B_hold) | 0.0032/0.0043 (st291,B_hold) | 0.0056/0.0083 (st291,B_hold) | 0.0098/0.0129 (st365,B_hold) | 0.0040/0.0091 (st360,B_hold) |
| 2 | 全流程 mean/max | 0.0063/0.0324 (st457,B_return) | 0.0190/0.0896 (st626,A_return) | 0.0134/0.0824 (st3,init) | 0.0289/0.1315 (st630,A_return) | 0.0071/0.0603 (st2,init) |

| seed | 左腿 soft_min 全流程 (rad) / step(阶段,关节) | 左腿 soft_min B_hold (rad) / step(关节) | 左髋 soft_min B_hold (rad) |
|---:|---|---|---|
| 0 | 0.0429 / st160(B_transfer,left_hip_roll) | 0.0473 / st291(left_hip_roll) | 0.0473 |
| 1 | 0.0461 / st162(B_transfer,left_hip_roll) | 0.0512 / st291(left_hip_roll) | 0.0512 |
| 2 | 0.0438 / st159(B_transfer,left_hip_roll) | 0.0482 / st291(left_hip_roll) | 0.0482 |

## 8. COM margin、足底滑移、力矩比、倾角

| seed | hold COM margin 均值/最小 (mm) | COM y 均值 (mm) | 扭矩比 max | 倾角 max (°) | 滑移 L/R 全流程 (mm) | B_hold 滑移 L/R (mm) | 返回 center 滑移 L/R (mm) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.932/1.858 | 26.585 | 0.174 | 25.59 | 1.76/4.31 | 1.68/4.21 | 0.27/0.79 |
| 1 | 1.552/1.355 | 26.166 | 0.185 | 25.27 | 1.87/4.61 | 1.82/4.48 | 0.51/0.75 |
| 2 | 1.816/1.769 | 26.471 | 0.177 | 25.51 | 1.77/4.30 | 1.69/4.22 | 0.21/0.79 |

## 9. center 返回残差

| seed | 官方末步 x/y (mm) | 官方末步 roll/pitch (°) | 末10步 x 残差 mean/maxabs (mm) | 末10步 y 残差 mean/maxabs (mm) | 末10步 roll/pitch mean (°) | 末步左右 cnt |
|---:|---|---|---|---|---|---|
| 0 | +0.195/-0.608 | 0.41/0.55 | +0.2037/0.2147 | -0.5806/0.6076 | 0.399/0.562 | 4/4 |
| 1 | +0.125/-0.298 | 0.31/0.56 | +0.1557/0.1747 | -0.2746/0.2976 | 0.301/0.575 | 4/4 |
| 2 | +0.225/-0.588 | 0.40/0.56 | +0.2437/0.2547 | -0.5636/0.5876 | 0.387/0.569 | 4/3 |

## 10. 失败原因与下一步

- +0.004 相对冻结 adj6 的右足 B_hold 均值变化：baseline nominal seed0/1/2 = 20.338/19.387/20.764% → 19.687/19.121/19.688%，降幅约 0.65/0.27/1.08pp；仍远高于 14–16% 目标带，且瞬时峰值仍 >20%（seed0 28.83%、seed1 24.20%、seed2 25.23%），因此 T15 未通过。
- 无任何官方安全项失败、无接触/离地/再撞击，故不是安全失败；是单参数步长 +0.004 的卸载效果不足且峰值未降。
- 按用户指令：未自动启动 +0.008 或任何其他候选；所有 3 个 run 和日志已保留；等待用户决定下一步（例如是否允许在同一 P1 分支继续增加偏置，或其他指令）。T12/T10/PPO/真机均未启动。
