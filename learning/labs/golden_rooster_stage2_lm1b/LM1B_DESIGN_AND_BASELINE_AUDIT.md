# L-M1b 实验设计与基线冻结审计（尚未启动搜索）

日期：2026-12-30  
独立实验目录：`learning/labs/golden_rooster_stage2_lm1b/`  
审计状态：**仅完成独立目录建立、L-M1a adj6 基线冻结与 6 次基线复现；未启动 L-M1b 搜索、未改任何阈值、未触碰历史实验。**

## 0. 独立目录与文件保护

```
learning/labs/golden_rooster_stage2_lm1b/
├── baseline_freeze/                    # 冻结基线（只读副本 0444）
│   ├── controller_robust.py            # sha256 4cfbfb21…（仅 ROOT 路径查找 parents[2]→parents[3]，逻辑相同；原件未改）
│   ├── target_trimmed_small4_adj6.json # sha256 0cec7e07…
│   ├── ff_b_trimmed_small4.json        # sha256 2062bea4…
│   └── BASELINE_FREEZE_MANIFEST.json   # 版本、hash、参数、原 run 引用
├── runs/                               # 本次基线复现 run（repro_nominal_seed0-2、repro_combo_seed0-2）
├── analysis/baseline_repro_results.json
└── LM1B_DESIGN_AND_BASELINE_AUDIT.md
```

- L-M1a 原始文件（`golden_rooster_stage2_robustness/`、`golden_rooster_stage2_fullpose_fix/` 等）全部只读引用、未覆盖；后续 L-M1b 搜索脚本将另建副本 `controller_lm1b_search.py`，绝不修改 `baseline_freeze/`。
- 已校验冻结副本与原件 sha256 一致（冻结脚本仅路径查找一行因目录嵌套修正，已在 manifest 明确记录），校准文件 `wonderduck.json` 未修改。

## 1. L-M1b 实验设计

### 目标与边界
- **L-M1b 目标**：完整轨迹 HOME→A_transfer→A_hold→B_transfer→B_hold→B_return→A_hold2→A_return→center 中，B_hold 期间**实测右足法向力平均负载 <10.0%BW**，同时报告峰值与短时窗口峰值，禁止用均值掩盖短时重新承重。
- **不是单脚支撑**：右足仍允许/要求保持轻接触（沿用官方 `hold_right_foot_in_contact_light`：`right_cnt_min>0` 且平均右足法向力 >0；目标 `<10%BW` 不等于离地，也不宣称真正单脚支撑）。
- **唯一 baseline**：冻结的 L-M1a adj6（nominal 与组合最坏 3 seeds 全 PASS）。
- **渐进路线**：右足目标负载 15% → 12% → <10%（均由实测法向力验收）；不直接跳到完全卸载；不启动 PPO/真机；仅在每档三 seed nominal 全过后才进入下一档；最终候选通过 nominal 三 seed 后才做扰动测试。
- **禁止多参数同时改动**：每一候选相对 adj6 冻结基线**只改变一个与卸载直接相关的目标参数**（见第 3 节），控制器增益、center 修复、积分泄漏、全姿态前馈、A 相偏置、时序、阈值均冻结；不允许只用 hold-only 结果判定。

### 搜索流程（确认后执行）
1. **T15 档**：从 adj6 实测 B_hold 右足负载约 19.4–20.8% 出发，单参数小幅增加卸载；候选先跑 nominal seed0/1/2；只有三 seed 全通过官方 checks + T15 档判据才保留并进入 T12。
2. **T12 档**：在 T15 同一单参数分支上继续扫描该参数（或若软限位/接触约束先饱和，则退化切到备选单参数分支重新从 baseline 起算，不把两参数合并），三 seed 全过进入 T10。
3. **T10 档（正式 L-M1b）**：继续同一单参数分支达到实测 B_hold 平均 <10.0%BW；三 seed 全过官方与新增判据后冻结候选，再进入扰动测试。
4. **失败处理**：任何安全项失败立即停止该候选升级；失败 run 完整保留并记录原因，不清理、不改阈值；参数响应曲线（参数增量→实测右足负载/左足 margin/软限位/滑移）记录在 `analysis/`。
5. **最终候选扰动矩阵**：friction 0.8/0.9/1.1/1.2（seed0 单因素）、vin 固定 6.2V/8.2V、delay 4–8/6–10 步、编码器 bias ±0.03 rad、观测噪声（q σ=0.005 rad、qvel σ=0.05、rpy σ=0.5°、COM σ=1mm、ang σ=0.05），以及组合最坏（friction=1.2、vin=6.2V、delay 6–10 步）seed0/1/2；任一安全项失败立即停止该候选。

## 2. L-M1a adj6 基线冻结清单

### 2.1 版本与文件哈希
- 仓库：`/home/kelly/WonderDuck_RL/wonderduck_rl`，分支 `golden-rooster-stage1`，commit **`dbe5707ae5b47ce327db9d3dead10b46402d0695`**（`dbe5707`）。
- 校准文件：`src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/actuators/wonderduck.json`，sha256 `dc24ebc614f8ff7572848aab0976abe4362aab098e5a7c4d75680a21c02ba58d`（未改）。
- 冻结副本（0444，`baseline_freeze/`）：
  - `controller_robust.py` sha256 `4cfbfb21bc8fb52e89068eb94a2155876b73aeb5bf41297b922cfb477e09606f`（原始控制器 `71667bfb…`，仅 ROOT 路径查找修正）
  - `target_trimmed_small4_adj6.json` sha256 `0cec7e07d6e830545d6e9b0ad76ee5a0567324c2302c2e70f3e3bb6bbfbe2e29`（原件 `golden_rooster_stage2_robustness/`）
  - `ff_b_trimmed_small4.json` sha256 `2062bea4d4cb1c9689bdc99a9607c21fbd25ede1a1a5445d27c77b5c8e711440`（原件 `golden_rooster_stage2_fullpose_fix/`）
- 完整 manifest：`baseline_freeze/BASELINE_FREEZE_MANIFEST.json`。

### 2.2 冻结控制参数与验收阈值
- 控制器公共参数：`--scheme C4 --path-style direct --z-arc 0.008 --return-b-s 4.0 --kp-lat-y 0 --kp-lat-roll 0 --kd-lat-vy 0 --sag-a-return 1 --sag-a-gain 0.5 --kp-joint 1.53929 --ki-joint 0.70059 --support-ki-scale 2.0254 --ff-lhr 0 --center-sagittal 1 --int-leak 0.5 --a-lhr-bias -0.02`。
- 时序（s）：init 0.5、A_transfer 2.0、A_hold 0.3、B_transfer 3.0、B_hold 1.5、B_return 4.0、A_hold2 0.3、A_return 3.0、center 1.0；50 Hz 控制 / 200 Hz 物理（dt 0.02 / 0.005），`max_comp_rad=0.25`、`max_target_step_rad=0.04`、soft_clip_margin 0.02。
- 官方 BAM：`vin_range=(6.5,8.2)`（nominal）、纯 P：`kp_fw=15.0`、delay 3–6 physics steps、`delay_update_period=0`、`delay_per_env_phase=True`、`friction=1.0`、`kt=0.3786589`、`R=2.693920`；事件 `foot_friction`、`encoder_bias`（±0.015 rad）、`expand_bam_friction_fields`。真实地面接触剖面/关节限位未改。
- 原始官方 checks/阈值（全部保留）：右足负载均值 <50%BW、左足主支撑 >50%、右足轻接触（`right_cnt_min>0` 且右足平均法向力>0）、hold COM margin 均值 ≥1.0mm / 最小 ≥0mm、hold `left_hip_roll` soft ≥0.03rad、hold 所有关节 soft ≥0.03rad、全流程 soft_min ≥0.03rad、最大力矩比 ≤0.30、每足最大滑移 ≤5mm、无其他身体触地、无自碰撞、无 NaN、最大倾角 ≤35°、无执行器 99% 饱和、物理限位余量 >0、返回 COM x/y 残余各 ≤2mm、返回 roll/pitch ≤3°、返回双脚接触（每足法向力 >5%BW 且接触计数>0）。

### 2.3 基线复现结果（冻结副本，单进程最多 3 并行）

| 条件 | seed | PASS | hold margin 均值/最小 (mm) | 右足均值/峰值负载 (%) | soft_min (rad) | 滑移 L/R (mm) | 返回 x/y (mm) | 力矩比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nominal | 0 | True | 1.851 / 1.721 | 20.334 / 29.76 | 0.0350 | 1.85 / 4.34 | +0.235 / -0.668 | 0.176 |
| nominal | 1 | True | 1.476 / 1.289 | 19.402 / 23.71 | 0.0359 | 1.91 / 4.67 | +0.105 / -0.278 | 0.185 |
| nominal | 2 | True | 1.786 / 1.679 | 20.781 / 33.12 | 0.0350 | 1.84 / 4.31 | +0.255 / -0.728 | 0.178 |
| combo worst | 0 | True | 2.237 / 1.996 | 23.647 / 24.66 | 0.0333 | 1.64 / 3.75 | -0.795 / -1.268 | 0.215 |
| combo worst | 1 | True | 2.463 / 2.237 | 20.537 / 23.41 | 0.0327 | 1.84 / 3.96 | -0.665 / -1.218 | 0.217 |
| combo worst | 2 | True | 1.972 / 1.929 | 23.712 / 24.82 | 0.0334 | 1.78 / 3.56 | -1.035 / -1.138 | 0.222 |

- 6/6 全部 21 项官方 checks = true，无其他接触/自碰撞/NaN，右足全程接触（absent=0、hover=0），左/右足返回接触计数均 4（nominal seed0/2 结束右 cnt=4；复现记录见 `analysis/baseline_repro_results.json`）。
- 与 M1a 原始 adj6 结果对比：seed0/seed2 nominal 与 combo seed0/2 的 summary 完全一致；seed1 两条件存在极小浮点/调度差异（返回 y 约 0.08mm、左滑移 0.18mm、组合左端力 0.19N），所有 checks 仍全 true，属于可接受数值复现差异（均已记录）。
- 注意：复现已再次确认基线在 B_hold 右足**单步峰值**可达 23.4–33.1%（均值 19–24%），说明 L-M1b 必须额外约束峰值而非只看均值。

## 3. 目标负载与搜索参数映射

### 搜索参数（候选相对 adj6 只允许以下二选一，单参数分支；不修改控制器/前馈/增益/时序/阈值）
- **P1 `dlhr_b` [rad]**：给 B 目标姿态 `left_hip_roll`（adj6 值 0.33966 rad）加偏置，直接向左转移 COM、降低右足法向力。建议扫描初值：0.004、0.008、0.012、0.015 rad（步长约 0.004 rad）；上界由实际 `left_hip_roll` soft 余量 ≥0.03rad 与轨迹安全动态截断。
- **P2 `dz_r_retract` [mm]**：保持左腿/躯干/头/右足 xy 与足朝向不变，用右腿 5 关节 IK 将 B 目标右足垂直向上微抬（减小右腿长度/闭链正压力），直接降低右足负载；建议扫描初值 0.3、0.6、1.0、1.5 mm（步长 0.3–0.5mm）；若实测 B_hold `right_cnt` 下降/离地则立即停止该方向（L-M1b 仍要求轻接触）。
- **切换规则**：先在 P1 单参数分支扫描；若 P1 在达到目标档位前触发软限位/COM margin/滑移/其他安全限制，则保留失败记录，回到 adj6 基线另起 P2 单参数分支；**不允许同一候选同时改 P1 和 P2，也不允许修改 controller/FF 参数**。
- 目标档位与实测法向力映射（由仿真 `smoke_right_foot_contact` 净法向力计算，不依据姿态/命令）：

| 档位 | 实测 B_hold 右足平均负载目标（占总支撑法向力/BW） | 验收方式 | 备注 |
|---|---|---|---|
| T15 | 14.0–16.0%（每 seed 均值都落在带内，约为"约15%"） | 先扫 P1/P2 单参数，测到目标带后跑 nominal 3 seeds | 中间档，仍须全部官方 checks |
| T12 | 11.0–13.0%（每 seed 均值都在带内，约为"约12%"） | 同一单参数分支继续步进 | 中间档，仍须全部官方 checks |
| T10（正式 L-M1b） | **<10.0%**（每 seed均值均<10.0%）+ 峰值/短时门控见第 5 节 | 单参数分支达到；三 seed 全过才做扰动 | 不能用平均值掩盖峰值 |

- 负载定义：`right_share_pct_t = 100 * right_fn_t / max(left_fn_t + right_fn_t, 1e-9)`；同时报告相对总重 `right_fn_t / weight_n`；若二者一致（双脚支撑且无其他接触）取右足占总支撑法向力百分比作为判定量，单位为 %BW。
- 搜索响应表（确认后执行时填写）：`candidate_id / knob / delta / seed / hold_mean% / hold_peak% / rolling0.2s_peak% / hold_left_max_fn_N / margin_mean/min / left_leg_soft_min / slip_L/R / return_x/y / all_checks / verdict`。

## 4. 需要新增的日志指标（L-M1b 新脚本）

保留现有全部 per-step 列（com_x/y/z、margin、roll/pitch/yaw、tilt、left/right_fn、left/right_cnt、right_z/right_upper_z、soft_min/soft_arg、left_hip_roll_soft、phys_min、max_ratio、sat99、other_cnt、self_found、lslip/rslip、finite、10 腿关节 des/act/err/cmd/comp/int/obs、头颈 act/err、left/right site x/y、int_err_lhr），**新增/确保**：

1. **右足负载与峰值**（每个控制步 + B_hold 汇总）：
   - `right_share_pct_t`、`right_share_bw_pct_t`、`right_fn_n_t`、`left_fn_n_t`；
   - B_hold 汇总：`hold_right_share_mean_pct`、`min`、`median`、`p95`、**`max`（单步峰值）**、`max_rolling_10_pct`（0.2 s 滑动窗口均值峰值）、`steps_gt_10pct`、`steps_gt_12pct`、`steps_gt_15pct`、`right_fn_mean_n`、`right_fn_max_n`、`right_fn_min_n`、`left_fn_max_n`（B_hold 与全流程分别记录）。
2. **接触 geom 与事件**：
   - 每步 `right_contact_geom_count`、`left_contact_geom_count`（现有 cnt）、每只脚 active geom id/contact slot 数、`right_foot_min_z_mm`、`left_foot_min_z_mm`、`right_upper_min_z_mm`（已有）；
   - 派生事件：左/右足接触状态切换次数（0↔>0 或 geom 集合变化）、`left_contact_absent_steps`、`right_contact_absent_steps_B_hold/whole_run`、意外离地标记（B_hold 期间右足 cnt=0 或左足 cnt=0；A/center 双支撑期任一脚 cnt=0）、重新撞击/冲击事件计数（接触缺失后恢复，或法向力在相邻 1–2 控制步变化超过 0.05·BW 的时刻、冲击峰值与步号）、`right_hover_steps`（z>2mm 已有，新增 left hover）、max right/left z。
3. **左足最大法向力**：全流程与 B_hold 的 `left_fn_max_n`、最大左/右法向力比、支撑总分力时间序列。
4. **左腿关节跟踪误差**：每步已有 `err_left_*` 全部 5 关节；新增汇总 B_hold/全流程每关节 mean/max abs、`max_left_leg_err_rad` 及发生步/阶段，保持右腿误差同样统计便于比较。
5. **左腿软限位最小余量**：每步所有左腿 5 关节 soft margin、`left_leg_soft_min_rad` 与 argmin、全流程/ B_hold 分别汇总（现有 left_hip_roll_soft 保留并新增其他左腿关节）。
6. **双足滑移**：保留官方 `lslip/rslip`（相对 HOME 初始 site xy 位移）及每阶段起止/最大/步速；新增 `left_slip_phase_max_mm`、`right_slip_phase_max_mm`；可附加 contact-point slip（仅在接触帧）作诊断但**不替代**官方 5mm 定义。
7. **返回 HOME 残差**：保留官方 center 末步 x/y/roll/pitch/yaw 与双足接触；新增 `center_last_10_steps_mean/max` 的 COM x/y 残差、roll/pitch、base height 残差、左右足 site 残余、返回阶段接触计数/滑移；输出每阶段摘要表（init/A_transfer/A_hold/B_transfer/B_hold/B_return/A_hold2/A_return/center）。
8. **元数据**：run 目录记录脚本 sha256、冻结基线 hash、候选 knob 及值（P1 或 P2，单参数标记）、seed、扰动 override（friction/vin/delay/bias/noise）、目标/前馈文件 hash；确保可追溯未改阈值。

## 5. 阶段验收标准

### 5.1 原始官方 checks（全部继续生效，阈值不变，任何一项 false 即该 seed 不通过）
21 项：右足均值负载<50%BW；左足主支撑>50%；右足轻接触（hold right_cnt_min>0 且右足均值法向力>0）；hold COM margin 均值≥1.0mm；hold COM margin 最小≥0mm；hold left_hip_roll soft margin≥0.03rad；hold 全部关节 soft margin≥0.03rad；全流程 soft_min≥0.03rad；最大力矩比≤0.30；每足最大滑移≤5mm；无其他身体触地；无自碰撞；无 NaN/非有限；最大倾角≤35°；无 99% 执行器饱和；物理限位余量>0；返回 COM x/y 残余各≤2mm；返回 roll/pitch≤3°；返回双脚接触。

### 5.2 L-M1b 新增判据（需经用户确认；不修改 5.1 任何阈值）
- **T15 档**：nominal seed0/1/2 每 seed B_hold 实测 `right_share_mean` 均在 14.0–16.0%；附加报告峰值，要求 `max single-step right_share` <20.0% 且右足 B_hold 全程有接触（不作为正式 L-M1b 通过，只作升级门槛）。
- **T12 档**：nominal 3 seeds 每 seed 均值 11.0–13.0%；单步峰值 <15.0%；右足 B_hold 全程接触；全部官方 checks。
- **T10 档（正式 L-M1b 通过门槛）**：
  1. nominal seed0/1/2 每 seed B_hold 实测右足平均负载 **<10.0%**；
  2. **反掩盖峰值门控**：B_hold 单步峰值 <15.0%，0.2 s（10 步）滑动窗口均值峰值 <12.0%，且 `steps_gt_15pct == 0`（若任何 seed 超限，即使均值<10% 也判 L-M1b 不通过）；
  3. 左足始终为主要支撑（官方>50%），右足保持轻接触（不要求离地，是否轻接触由 `right_cnt_min>0` 与接触法向力门控验证），不得将 L-M1b 表述为真正单脚支撑；
  4. 全部官方 checks 通过（含返回 HOME、滑移、软限位、力矩、安全）；
  5. 每个候选必须先完整轨迹 nominal seed0/1/2 全部通过，才允许进入扰动测试；任何安全项失败立即停止该候选后续升级，不清理失败 run。
- **最终候选扰动验收**：nominal 三 seed 与扰动矩阵（上述单因素 seed0 + 组合最坏三 seed）均须通过官方 checks 与 L-M1b T10 新增门控（均值<10%、峰值/滚动门控）；报告各扰动下实际负载、峰值、左足最大力、左腿误差/软限位、滑移、离地/冲击、返回残差。未做完全部扰动前不宣称 L-M1b 鲁棒通过。
- **报告口径要求**：每个候选输出完整阶段误差/接触数据（非仅最终汇总）；右足峰值必须与均值并列；任何短时重新承重要明确列出步号/持续时间/峰值。

## 6. 预计计算量与并行调度方案

- 单次完整轨迹（1 env，780 控制步 + Warp/BAM 初始化）实测约 **30–40 s** 墙钟时间；同机最多 3 个仿真进程并行（之前实测 3 个可在约 45–70 s 完成一批，内存 ~26Gi 可用），**严格不超过 3 个并发，永不启动第 4 个**；每批完成后 `wait` 并检查无残留进程与可用内存再发下一批。
- 候选估算（按单参数严格渐进搜索，不启动大量搜索/PPO/512-env 批量）：
  - T15：预计 3–5 个候选（每次 3 seeds = 1 批）≈ 3–5 批；
  - T12：预计 3–5 个候选 ≈ 3–5 批；
  - T10：预计 3–6 个候选（若需切换 P2 分支另加约 3–4 候选）≈ 3–8 批；
  - 最终候选扰动：单因素约 10 个 run（seed0）+ 组合最坏 3 seeds = 13 runs ≈ 5 批；
  - 合计约 **17–27 批 × ~1 min ≈ 20–35 分钟**（保守预算 45 分钟）；若安全失败提前终止则更少。所有运行结果按候选/参数/seed 独立目录保存，不覆盖历史。
- 每次运行前记录参数/文件 hash，运行后自动生成 summary + per-step CSV + 阶段摘要；候选在 3 seeds 未全过时不得进入扰动/下一档；任何安全失败不重试隐藏、直接归档并停止该候选。当前阶段仅审计，**未执行上述 L-M1b 搜索**，等待用户确认后再实施代码改造与搜索。
