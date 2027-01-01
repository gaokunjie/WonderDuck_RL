# M0 双支撑左右重心转移（COM/CoP）验证报告

日期：2026-12-29  
状态：**M0 已执行并暂停；未运行 M1/M2/M3、未启动 PPO、未修改正式 task/config/源码/模型/checkpoint、未控制真机。等待审核。**  
主结果目录：`runs/20261229_195533_m0/`  
最终脚本：`learning/labs/stage6_stance_left_feasibility/m0_double_support_shift.py`

证据标签：**[事实]** 源码/配置/实验日志直接记录；**[实验分析]** 由本 run 数据计算；**[推导]** 由模型/控制关系推导；**[未知]** 当前无法判断。

---

## 1. 实验目标和假设

### 1.1 目标

验证 WonderDuck 能否在**双脚平放、持续接触地面、不抬脚**的条件下，通过协调躯干与双髋 roll、膝、踝、髋 pitch，完成可重复、方向正确的左右 COM/CoP 转移，并平滑安全地返回 HOME 附近中位姿态。M0 只测量实际侧向控制能力，不追求运动学理论最大值，不测试卸载/单脚离地（M1/M2）。

### 1.2 假设

- **H0-1**：在双脚支撑条件下，存在平滑关节目标轨迹与低增益实际状态反馈，可在不违反软/物理限位、不滑移、不失去双脚接触的情况下，将全机 COM 向左/右转移约 5 mm，再约 10 mm（10 mm 仅在前级通过后）。
- **H0-2**：COM 侧向转移应伴随合理的 CoP 与左右脚法向力重新分配：向左侧移时左脚法向力增加、右脚减小，左右 CoP 在各自支撑凸包内，合成 CoP/COM 位于双脚合成凸包内。
- **H0-3**：平滑返回中位（COM 回到起始附近）和重复左右转移可以实现；若不能，应诚实报告限制，而不通过放宽安全条件或增大倾斜追逐数值。

---

## 2. 实际代码修改范围

本轮仅在 `learning/labs/stage6_stance_left_feasibility/` 内新增：

| 文件/目录 | 修改内容 |
|---|---|
| `m0_double_support_shift.py`（新增，约 1437 行） | 最小 M0 单环境验证脚本：复用 `stance_feasibility.py` 的隔离配置与测量函数；实现 8 个腿关节（双髋 roll/pitch、膝、踝）的平滑前馈轨迹、低增益实际状态反馈、目标/反馈限幅与变化率限制、安全门控、异常近似返回 HOME、CSV/JSON 日志与自动分析。 |
| `M0_REPORT.md`（新增） | 本报告。 |
| `runs/20261229_*_m0/`（新增独立目录） | 原始 stdout、`m0_metrics.csv`、`m0_summary.json`、隔离 `MUJOCO_LOG.TXT`。历史 run 未改动。 |

**未修改**：`stance_feasibility.py`、`README.md`、`MARCHING_FEASIBILITY.md`、`wonderduck_rl/src/`、正式任务/奖励/训练配置、模型/checkpoint、Short_Textbook_Harness、教材、state ledger、RL_Toolbox、历史 1a/1b/1b-R 数据与日志。  
注：M0 调试过程中所有试跑均保留在 `runs/`，详见第 5 节；最终脚本已恢复到与主报告 run `20261229_195533_m0` 一致的控制器版本。

---

## 3. 实验配置及其来源

主结果配置复用 1b-R 已验证的隔离测量栈（`build_smoke_cfg()`，源自 `make_stand_config(play=True)` 的内存副本；未改任何正式文件）：

| 项目 | 值 | 来源/说明 |
|---|---|---|
| seed | 0 | 命令行 |
| 环境数 | **1** | 单环境足够满足全部测量项，未增加 |
| friction | 1.0 | 固定，无随机摩擦 |
| contact profile | **ground** (`get_wonderduck_contact_spec`) | 包含脚底 + 上足/身体地面传感器和自碰撞后部 |
| 地形 | 平面 plane | 无随机扰动、无 interval events |
| 执行器 | 官方 BAM；校准 SHA-256 `dc24ebc614f8ff7572848aab0976abe4362aab098e5a7c4d75680a21c02ba58d`；`kt=0.3786588946`、`R=2.6939199635`、`kp_fw=15.0`、`vin_range=(8.2 max → force_limit 1.1525966 Nm)` | 与 1b-R 相同 |
| 延迟 | `delay_min_lag=3`、`delay_max_lag=6` 物理步（15–30 ms），`delay_update_period=0`、`delay_per_env_phase=True` | 官方 BAM |
| 时间步 | 物理 0.005 s（200 Hz），decimation 4，控制 0.02 s（50 Hz） | 官方 |
| 保留 startup events | `expand_bam_friction_fields`、`foot_friction`、`encoder_bias` | 无随机扰动；encoder_bias 固定 seed 下采样（本 run 最大 \|bias\|=0.01465 rad，由动作目标显式补偿） |
| 测量传感器 | `smoke_left_foot_contact`、`smoke_right_foot_contact`（fields found/force/pos/normal/tangent，raw frame）、`smoke_other_body_ground_contact`、现有 `self_collision`、`feet_ground_contact` 参考 | 复用 1a/1b-R 验证栈 |
| 终止/课程/奖励 | 清空 terminations/curriculum；rewards 保留但不用于训练/控制 | 无 PPO |

---

## 4. 控制器设计与参数

### 4.1 前馈轨迹与运动学端点

- **目标生成**：从 HOME 双支撑开始；每个方向采用平滑五次多项式 smootherstep（端点速度为 0、加速度为 0）完成 0→1 前馈路径，保持，再 1→0 返回；初始 HOME 保持 0.5 s；每次转移 1.2 s、保持 0.3 s、返回 1.0 s、中位停 0.3 s；每个方向重复 2 个 cycle（左→右→左→右），目标 5 mm 通过后才允许 10 mm，10 mm 通过且满足稳定性门槛才允许 15 mm。**本轮只运行到 5 mm 左向第一次 return 结束即触发停止条件，10/15 mm 未运行。**
- **运动学端点**：使用 CPU 运动学最小二乘 IK，在双脚 site 位置/姿态锁定 HOME 平放、头/颈和 hip_yaw 固定 HOME、base yaw=0、关节软余量≥0.06 rad 条件下求解；采用**自然膝关节弯曲方向**（左膝≥0、右膝≤0）。只控制 8 个关节：`left/right_hip_roll, left/right_hip_pitch, left/right_knee, left/right_ankle`；头、颈、hip_yaw 保持 HOME（未把头部作为配重变量，未纳入控制）。

| 标称侧移 | 前馈端点（关节相对 HOME 增量 rad） | IK 端点 base roll | IK COM y/z (mm) |
|---:|---|---:|---:|
| **+5 mm（左）** | L hip_roll +0.09317, hip_pitch +0.07877, knee +0.14731, ankle +0.06686；R hip_roll +0.09322, hip_pitch -0.00147, knee 0, ankle +0.00116 | -5.340° | +4.961 / 140.062 |
| -5 mm（右） | L hip_roll -0.09275, hip_pitch +0.00147, knee 0, ankle -0.00115；R hip_roll -0.09271, hip_pitch -0.07840, knee -0.14662, ankle -0.06655 | +5.313° | -4.961 / 140.071 |
| ±10, ±15 | 同法求解并存于脚本 `M0_ENDPOINTS`；因门控未执行 | — | — |

说明：端点 IK 的 foot 残差约 2.4e-4（±5），端点 COM 与标称 5 mm 差约 0.04 mm；**运动学端点不等于实际动态响应**。

### 4.2 低增益状态反馈（使用实际状态）

每个控制步先基于上一步实际测量状态计算修正，再与当前前馈目标合成：

- **横向路径分数反馈**（作用于前馈运动学路径比例 `s_eff`，用于 COM-y / roll 修正；`gains` 见下）：
  - 输入：实际全机 COM y（`subtree_com`）、实际 COM-y 速度（FD）、实际 root roll（四元数 XYZ Euler）、实际关节位置在端点路径向量上的投影进度 `joint_progress`（用实际关节 q，不是目标回读）；
  - `e_y = (com_y_target - com_y_actual) * sign`，`e_vy = (com_y_vel_target - com_y_vel_actual) * sign`，`e_roll = (roll_target - roll_actual) * roll_sign`，`joint_lag = s_ff - joint_progress`；
  - `fb_raw_m = 0.6*e_y + 0.05*e_vy + 0.0188*e_roll + 0.15*joint_lag*(level_mm/1000)`；
  - COM 等效限幅 `±100% * 标称目标`（5 mm 档 ±5 mm）；修正变化率限幅 `2% * 标称目标 / 控制步`（5 mm 档 0.1 mm/step）；
  - `s_eff = clip(s_ff + fb_applied_m / |target_m|, -1.25, 1.25)`；该修正缩放整条运动学路径（会同时改变髋 roll、膝/髋 pitch/踝），不是单关节直接改 roll。
- **矢状面姿态反馈**（直接叠加到双踝 + 双髋 pitch 的物理对称模式）：
  - 输入：实际 root pitch、实际 COM x、实际 pitch 角速度（body-frame y）、实际 COM x 速度；
  - `sag_raw = 0.6*(pitch_actual - pitch_target) + 0.04*angvel_y + 4.0*(com_x_actual - com_x_target) + 0.8*com_vx_actual`（rad）；
  - 限幅 ±0.12 rad，变化率限幅 0.008 rad/step；分摊 60% 到踝、40% 到髋 pitch；施加为上、下物理对称模式：`left_ankle += 0.6*sag`、`right_ankle -= 0.6*sag`、`left_hip_pitch += 0.4*sag`、`right_hip_pitch -= 0.4*sag`。
- **共同目标限制**：合成目标先裁剪到软限位内并保留 **0.05 rad** 余量（同时防物理限位），再按关节做 **0.02 rad/control step** 目标变化率限制；记录 `target_soft_clipped`、`target_rate_limited`、`fb_clipped`、`fb_rate_limited`、`sag_fb_clipped`、`sag_fb_rate_limited` 计数。
- **安全监控/恢复**：实时检查实际双脚接触/法向力、其他身体触地、自碰撞、软/物理限位、执行器 sat99/ratio、滑移、倾角、NaN/Inf、传感器溢出、测量有效性、COM 反向、返回失败、反馈持续限幅、hold 振荡等；非严重触发时停止当前前馈动作，沿当前方向路径 scalar 用 1.0 s smootherstep 平滑退回 HOME（反馈保持激活）；严重情况（NaN/测量无效/物理限位/其他身体接触/自碰撞/倾角>45°或接触丢失且倾斜>30°）立即停止步进不继续。

未复用 1b-R 的 C1 v1 参数/结构；这里的反馈增益、限幅和关节模式均为本轮 M0 重新设计。

---

## 5. 实际执行的命令与运行记录

主结果命令（最终脚本对应运行）：

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python \
  ../learning/labs/stage6_stance_left_feasibility/m0_double_support_shift.py \
  --m0 --m0-levels-mm 5,10,15 --seed 0 --friction 1.0 \
  --out-dir /home/kelly/WonderDuck_RL/learning/labs/stage6_stance_left_feasibility/runs/20261229_195533_m0
```

所有 M0 运行目录（均保留）：

| 目录 | 说明 |
|---|---|
| `runs/20261229_194850_m0/` | 首次启动在步进前因脚本 `setup_home` 无方向端点 KeyError 退出；未产生步进数据（已修复）。 |
| `runs/20261229_194913_m0/` | 早期控制器试跑：旧 IK 膝方向 + 小反馈限幅；5 mm 左向在 step 82 因 `feedback_persistent_at_clamp` 停止；硬安全通过。 |
| `runs/20261229_195315_m0/` | 改用自然膝向 IK + 矢状反馈、较小反馈限幅；5 mm 左向在 step 120 因 `feedback_persistent_at_clamp` 停止；硬安全通过。 |
| **`runs/20261229_195533_m0/`** | **主 M0 结果**：最终代码版本；5 mm 左向完成一次 hold 与 return，但中心残余超阈值触发 `cannot_return_to_center` 停止；硬安全通过；50 步 recovery 完成。 |
| `runs/20261229_195658_m0/` | 探索性“直接双髋 roll 偏移”变体（表现更差，step 127 触发 clamp；代码已还原为上述最终版本，run 保留）。 |

以上全部为 1 环境、无 PPO、无 M1/M2、无网格；10/15 mm 因 5 mm 未通过门控而未运行。

---

## 6. 逐步实验结果（主 run `20261229_195533_m0`）

轨迹包含：step 1–25 setup_home（0.5 s）；step 26–85 transfer left（1.2 s）；step 86–100 hold left（0.3 s）；step 101–150 return left（1.0 s）；step 151–165 center pause（0.3 s）；step 166–215 recovery（1.0 s，50 步），共 215 步（4.3 s 仿真）。右向、cycle2 因停止条件未执行。

### 关键阶段数值（实际状态）

| 阶段（步数） | 平均 COM y 位移 / 范围 | 平均 COM x 位移 | 平均 tilt（最大） | 最小软余量 | 最大滑移 L/R | 平均法向力 L/R (N) | 平均 roll / pitch |
|---|---:|---:|---:|---:|---:|---:|---:|
| setup_home（1–25） | -0.24 mm（初始偏移） | +2.62 mm | 0.88°（1.43°） | 0.2670 rad | 0.48 / 0.42 mm | 3.90 / 3.84 | +0.09° / +0.52° |
| transfer left（26–85） | 向 +y 转移；hold 前达约 +5.0~5.2 mm | 约 +?→+4.5 mm（含 sag） | 最高约 6° | ≥0.2667 | ≤1.28 mm | 逐渐左增右减 | 负 roll |
| **hold left（86–100）** | **平均 +5.396 mm**（min +5.240 / max +5.760 mm） | **+4.54 mm**（相对初始） | **5.82°（max 6.01°）** | **0.2667 rad** | **1.14 / 1.28 mm** | **4.54 / 3.13**（左占比 59.2%） | **-5.08° / +2.85°** |
| return left（101–150） | 从 ~+5.8 回到 ~+2.7 mm（末步） | 约 +3.8~6.0 mm | 5.28°（max 6.11°） | ≥0.2665 | ≤2.06 mm | 4.29 / 3.36 | 末段 roll 趋于 0 |
| center（151–165） | 平均 +2.594 mm（末步 +2.577 mm） | +6.03 mm | 3.66°（max 3.78°） | 0.2665 rad | 2.10 / 2.18 mm | 3.87 / 3.81 | -0.50° / +3.62° |
| recovery（166–215） | 从 +2.58 → 末步 **+2.24 mm** | 末步 +6.78 mm | 4.11°（max 4.32°） | 0.2664 rad | 2.23 / 2.34 mm | 3.94 / 3.73 | -0.37° / +4.09° |

- **首次 transfer/hold 成功达到左侧 5 mm 方向与幅值**：hold 平均 +5.396 mm（标称 5 mm 的 108%），`direction_correct=true`、`target_reached_80pct=true`。
- **重复性/左右交替未完成**：cycle1_right、cycle2_left、cycle2_right 均为 `incomplete`；无法评估重复性与左右对称性。**[事实/实验分析]**
- **返回中位失败**：return_end/center 末步 COM y 残余 **+2.577 mm**（性能阈值 ≤1 mm，停止阈值 >2 mm 触发 `cannot_return_to_center`），COM x 残余 **+6.240 mm**（性能阈值 ≤2 mm）；return_success=false。Trigger step=165（第一个 center 最后一步）；停止后执行 50 步 recovery，COM y 残余降至 +2.24 mm、tilt 4.32°，仍未满足回中标准（`criteria_back_home_double_support_20deg=false`）。
- **COM 跟踪误差**：normal 阶段 COM-y 跟踪 RMS **1.87 mm**、峰值 **4.73 mm**；COM-x 跟踪 RMS **4.41 mm**、峰值 **6.24 mm**；`tracking_bounded=false`（峰值 4.73 mm > 阈值 4 mm；且 x 漂移明显）。**[实验分析]**
- **COM 速度**：主指标 `subtree_com` 50 Hz FD；与 `cvel[root].linear` 最大差 **0.0194 m/s**（无接触丢失/冲击，差异主要来自低速 FD/数值）；CoP 有效步数 L/R/combined 均 **215/215**，接触步数 215/215。**[事实]**

---

## 7. COM/CoP/法向力分析

### 7.1 Hold 阶段（左向 5 mm）统计

| 指标 | 数值 |
|---|---|
| 全机 COM xy（hold 平均） | (-4.854, +5.383) mm（相对世界 HOME (-9.395,-0.012) mm：Δx=+4.54 mm, Δy=+5.40 mm） |
| Hold COM 侧移（相对本 run 初始） | 平均 +5.396 mm，范围 +5.240 ~ +5.760 mm |
| 左足法向力（hold 平均 / 最小） | 4.541 N / 3.870 N |
| 右足法向力（hold 平均 / 最小） | 3.131 N / 2.864 N |
| 左足法向力占比 | 59.17% |
| 左 CoP 平均 xy | (-6.805, +30.423) mm；相对左足底 1 mm 凸包余量 **+5.79 mm**（在足底内） |
| 右 CoP 平均 xy | (-3.679, -31.179) mm；相对右足底 1 mm 凸包余量 **+5.63 mm**（在足底内） |
| 合成 CoP 平均 xy | (-5.525, +5.183) mm；相对双脚合成 1 mm 凸包余量 **+18.98 mm**（范围 16.09–21.16 mm） |
| Hold COM 相对双脚合成 1 mm 凸包余量 | **+19.65 mm**（范围 19.56–19.76 mm） |
| Hold 期间左右最大滑移 | 左 1.14 mm，右 1.28 mm（全过程最大 2.23 / 2.34 mm） |

### 7.2 关系判断

- 向左侧移时左脚法向力从 setup 的约 3.90 N 升至 hold 的 4.54 N，右脚从 3.84 N 降至 3.13 N；左占比约 59.2%，方向与 COM 向 +y 转移一致。**[实验分析]**
- 合成 CoP 从约 0 移至 +5.18 mm，与 COM +5.38 mm 同向且量级一致；左右 CoP 各自位于各自足底 1 mm 凸包内；COM/合成 CoP 始终位于双脚合成凸包内（余量约 19 mm），没有出现单脚/边缘支撑或失去支撑。**[实验分析]**
- 但 hold 时 COM x 相对初始已向前漂移 +4.54 mm、pitch +2.85°；说明矢状面 sagittal 跟踪误差使 COM 不是纯横向转移，而是“横向 + 前向漂移”的复合运动。**[实验分析]**
- 全过程中其他身体触地计数 0、自碰撞 0；双脚接触计数/法向力始终有效（硬安全通过）。**[事实]**

---

## 8. 关节跟踪误差和执行器分析

### 8.1 关节变化（setup 平均 → hold 平均，rad）与误差/力矩

| 关节 | 实际变化（hold-setup） | 全 normal 跟踪 RMS | 跟踪最大绝对值 | 最大 \|力矩\| (Nm) | hold 平均力矩 (Nm) |
|---|---:|---:|---:|---:|---:|
| left_hip_roll | **+0.0880** | 0.0416 | 0.1022 | 0.0458 | -0.0020 |
| left_hip_pitch | +0.0479 | 0.0578 | 0.1267 | 0.0805 | -0.0099 |
| left_knee | **+0.1756** | **0.1334** | **0.2813** | 0.1429 | -0.0458 |
| left_ankle | +0.0881 | 0.0343 | 0.0518 | 0.0860 | +0.0179 |
| right_hip_roll | **+0.0716** | 0.0309 | 0.0744 | 0.0370 | +0.0090 |
| right_hip_pitch | +0.0178 | 0.0359 | 0.0673 | 0.0760 | +0.0126 |
| right_knee | -0.0323 | 0.0712 | 0.0828 | 0.0494 | +0.0419 |
| right_ankle | -0.0131 | 0.0460 | 0.0572 | 0.1018 | -0.0246 |
| head/neck/hip_yaw | ≤0.02（目标保持 HOME；身体耦合） | — | — | ≤0.11 | — |

- Hold 期间最大单关节绝对跟踪误差 **0.0962 rad**；全 normal 阶段最大 **0.2813 rad**（`left_knee`），其次 `left_hip_pitch` 0.1267、`left_hip_roll` 0.1022 rad。误差方向主要集中在膝关节/髋 pitch：实际膝角大于目标（重力/接触下低刚度 sag），右膝为自然弯曲负向误差。**[实验分析]**
- **控制贡献判断**：横向转移的主要驱动关节是**双侧 hip_roll**（IK 目标两端各 +0.093 rad；实际 +0.088/+0.072 rad）；`left_knee +0.147 rad`、`left_hip_pitch +0.079`、`left_ankle +0.067` 与对侧小幅调整用于保持双脚平放/支撑几何；矢状反馈主要作用于双踝/双髋 pitch 对称模式；头/颈未被控制（保持 HOME），其小变化是基座姿态耦合/被动误差。**[推导 + 实验分析]**
- **执行器/延迟**：最大力矩比仅 **0.124**，最大 \|actuator_force\| **0.1429 Nm**（上限 1.1526 Nm），sat99=0；`actuator_force` 与 `qfrc_actuator` 差 0 Nm。可见**力矩饱和不是限制**。但有明显低刚度/摩擦/接触负载造成的跟踪误差与滞后：
  - setup_home 固定 HOME 目标 0.5 s 内实际已出现约 0.06 rad 的膝/髋 pitch 静态 sag 和 pitch 漂移（-0.88°→+1.06°，COM x +2.62 mm）；
  - transfer 时实际左膝比目标多弯约 0.07–0.08 rad；return 时左膝/髋 rolls 明显落后目标，反馈修正虽未触及限幅（`feedback_clipped_steps=0`，`feedback_sagittal_clipped_steps=0`），但横向反馈有 **50 步**触发变化率限制、矢状反馈 **6 步**触发变化率限制；这说明限制来自慢速低刚度执行器/接触均衡与修正速率，不是限幅饱和；
  - 1b-R 顺序探针已测执行器响应延迟约 3–4 控制步（0.06–0.08 s）；本 M0 的 COM/关节滞后与该延迟及低刚度一致。**[事实 + 推导]**
- 反馈修正：hold 期间横向 COM 等效修正平均 -0.36 mm（sagittal 平均 +0.048 rad）；return 期间横向修正累计到约 -2~-3 mm（s_eff 最低约 -0.56），驱动实际 COM 从 ~+5.8 回到 ~+2.6 mm；但不足以在 1.0 s return+0.3 s center 内回到 ≤1 mm。**[实验分析]**

---

## 9. 安全指标和异常情况

### 9.1 硬性安全条件（全部通过）

| 条件 | 结果 |
|---|---|
| 双脚持续有效接触 | **通过**：左/右接触计数每步有效、法向力全程 ≥3%? 实际最小值（hold 最小 3.87/2.86 N；全程最小见 CSV，均 >5% BW=0.383 N）；contact_steps=215/215 |
| 其他身体触地 | **0 步** |
| 自碰撞 | **0 步** |
| 物理限位越界 | **0 步**；最小物理余量 0.2960 rad |
| 软限位越界 | **0 步**；最小软余量 **0.2664 rad**（`head_roll`）；`soft_margin <0.05 rad` 步数 0 |
| 执行器饱和 | **0 步** sat99；最大 ratio 0.124 |
| NaN/Inf | **0 步** |
| 传感器溢出 | **0 步**；最大 found 计数 4（槽位 16/1），overflow 无 |
| 足底滑移 ≤5 mm | **通过**：最大左 2.226 mm、右 2.340 mm（全过程）；hold 内 1.14/1.28 mm |
| 躯干倾斜 ≤20° | **通过**：最大 6.111° |
| 测量有效性 | **通过**：215/215；接触力重建 vs 参考传感器最大差 **4.77e-7 N**；COM 质量加权误差最大 2.92e-8 m；COM FD vs cvel 最大差 0.0194 m/s；torque_field_diff=0；CoP 仅在有接触/有效时使用（215/215 有效） |

### 9.2 异常/停止事件

- 唯一停止条件：**step 165（第一个 center pause 末步）`cannot_return_to_center`**：COM y 残余 +2.577 mm > 2 mm 停止阈值（同时性能 return_success=false：y >1 mm 且 x 残余 +6.240 mm >2 mm）。未触发任何硬安全违背；未进入 10/15 mm；停止后执行 50 步 recovery，状态安全（双足接触、无其他接触/自碰撞、tilt 4.32°、软余量 0.2664），但 `criteria_back_home_double_support_20deg=false`（COM y +2.24 mm）。
- 反馈限幅/变化率：`feedback_clipped_steps=0`、`feedback_sagittal_clipped_steps=0`；横向反馈变化率限制 50 步、矢状 6 步。**无持续限幅**；停止原因是实际回中性能未达标，不是限幅饱和。
- 初始/瞬态：setup_home 出现 pitch -0.88°→+1.06° 瞬态及 COM x +2.62 mm 漂移；后续矢状反馈抑制了进一步前倾/pitch 失控，但仍有 2.85° hold pitch、3.62° center pitch。

---

## 10. 失败原因或性能限制

### 10.1 主要失败点

1. **返回中位不足**（直接触发停止）：return 目标平滑回到 HOME 前馈路径 scalar=0，但实际关节（尤其 knees/hip pitch/ankle）因低刚度/负载 sag 和变化率限制未能跟上；横向反馈把 s_eff 拉到约 -0.56 后，实际 COM 从 ~+5.8 mm 降到 ~+2.6 mm 后即停在 center；反馈速率限制（2% 标称目标/步 = 0.1 mm 等效/步）也限制了可用前馈修正速度。50 步 recovery 后仍有 y +2.24 mm、x +6.78 mm。**[实验分析/推导]**
2. **矢状面/COM-x 漂移与姿态 sag**：实际 COM x 从初始 -9.395 mm 漂移至 hold +4.54 mm（世界 x -4.854 mm）、center +6.03 mm；pitch hold +2.85°、center +3.62°。矢状反馈已显著避免更大前倾，但不足以消除低刚度/重力 sag；目标 COM-x 被视为常数且未纳入横向路径的主要约束，导致返回判断同时受 x 漂移影响。**[实验分析]**
3. **关节跟踪误差大**：全 normal 最大 0.281 rad（左膝），hold 最大 0.096 rad；低 BAM 力矩/刚度输出（最大仅 0.143 Nm = 12.4% 上限）意味着实际关节依赖较大目标-实际偏差产生力矩，开环前馈/有限反馈难以精确控制实际姿态。**[实验分析/推导]**
4. **控制器初版/变体诊断**：旧 IK 非自然膝向（试跑 `194913`）导致严重前倾/COM 漂移；自然膝向后（`195315`）减小；小限幅 25% 导致 feedback clamp（`195315`）；直接髋 roll 偏移变体（`195658`）表现更差（COM 反向滞后、clamp），已还原。这些说明**实际动态控制灵敏度不等于运动学灵敏度**，但尚未找到能兼顾返回与姿态的 M0 控制参数。**[实验分析]**
5. **实验覆盖不足**：右向、cycle2、10/15 mm 未运行；因此无法判断左右不对称、重复性、10 mm 可行性或最大安全位移。**[事实]**

### 10.2 不能得出的结论

- **不能断言物理上无法完成 M0**：左向 5 mm 已实际达到并保持（+5.396 mm，硬安全全部通过，CoP/法向力变化合理），说明双支撑下存在真实的侧向 COM/CoP 控制能力；失败集中在返回/跟踪/矢状漂移与控制器调参，不是接触几何硬失败。
- **也不能将当前结果视为 M0 通过**：未满足返回、COM 跟踪有界（峰值超阈值）、左右重复/双 cycle 性能目标；右向未测试；level_pass=false。
- **未放宽安全条件追目标**：没有尝试 20 mm/10 mm 越过停止门控；所有安全硬条件保持通过。

---

## 11. 结论及证据等级

### 11.1 结论

- **主结果（`20261229_195533_m0`）**：M0 的**硬性安全条件全部通过**（双脚持续接触、无其他接触/自碰撞、无软/物理越限、无饱和、无 NaN/溢出、滑移≤2.34 mm、倾角≤6.11°、测量有效 215/215）；左向 5 mm 第一次 hold 实现**+5.396 mm 平均 COM 侧移**（目标 5 mm，方向正确、力/CoP 关系合理）；但**返回中位失败**（center 残余 y +2.58 mm、x +6.24 mm），COM 跟踪峰值超阈值（y 4.73 mm，x 6.24 mm），右向/第二 cycle/10/15 mm 未执行；**M0 未通过（level_pass=false）**。
- 关键物理结论：WonderDuck 在双脚平放、ground 接触、官方 BAM/延迟和摩擦 1.0 下，**可以产生约 5 mm 量级的真实侧向 COM/CoP 转移**，且不依赖抬脚或牺牲软限位；但当前**传统前馈+低增益反馈在回中/矢状 sag/执行器跟踪误差**上不达标。这说明路线仍有物理基础，但需要更强的姿态/回中控制设计；**不足以进入 M1**。
- **建议下一步：修复/重新设计 M0 控制器（仍在 M0 范围内、需另行批准）**，例如：加入稳态 sag/摩擦补偿（前馈偏置或慢积分）、改变横向/矢状控制分配与回中轨迹（更慢/更明确 center settle 或分段），先解决回中与双侧/重复性，再考虑 10 mm；不得直接加倾斜/放宽软限位/上 PPO。

### 11.2 证据等级

- **[事实]** 所有配置/命令/run 目录/测量日志数值：硬安全全部通过、滑移/倾角/软限位/力矩/测量有效性、左向 hold 5.396 mm、return 残余 2.58/6.24 mm、恢复结果、反馈限幅/变化率计数、运行资源；这些均由 `m0_metrics.csv` / `m0_summary.json` 直接记录。
- **[实验分析]** COM/CoP/法向力关系、跟踪误差统计、关节变化与主要贡献判断、失败原因与控制器瓶颈推断。
- **[推导]** 运动学 IK 端点与反馈模式的方向依据；低刚度 sag/接触耦合解释回中不足；实际最大安全 COM 位移尚不能确定（仅完成 5 mm 左向首次转移）。
- **[未知/待验证]** 右侧方向、重复 cycle、10/15 mm 档、控制器重新设计后的回中能力、左右不对称、是否物理上可稳定达到更大位移、M1 卸载可行性。

---

## 12. 是否建议进入 M1 卸载实验？

**不建议进入 M1。理由：**

1. M0 **没有通过性能/回中门槛**：虽然硬安全通过且左向 5 mm 达到，但返回中位失败（y +2.58 mm、x +6.24 mm）、COM 跟踪峰值超界、仅完成左向一个 cycle；右向与重复性完全未验证。
2. M1 需要保持稳定支撑的同时进一步把一侧脚法向力降到 <50%/<10%/<5% BW，对姿态/COM/执行器前置要求更高；在 M0 回中与矢状 sag 尚未解决前进入 M1 会放大不稳定与假成功风险。
3. 需要先在不改变安全条件的情况下，针对 M0 的 controller/执行器 sag 补偿做小型优化并复测左右双向、至少两个 cycle；若 M0 在 5 mm 稳定通过，再按门控申请 10 mm、随后才评估 M1。**当前暂停，等待审核。**

---

## 13. 资源占用

- 主 run：1 个环境；脚本内部 `elapsed_s` **11.98 s**；运行目录创建（19:55:33）至 summary 生成（19:55:55）约 **22 s** 墙钟（含环境启动/编译）；共 215 控制步（165 normal + 50 recovery）× 4 物理子步 = 860 物理步（4.3 s 仿真）。
- GPU：本轮未单独采样进程显存；混合栈与 1b-R 相同（历史 1b-R 4 环境 150 步时总显存约 2.5–2.9 GB，含运行中的 TensorBoard/viser）；未启动 PPO/训练/新任务；未停止现有服务。
- 其他 M0 试跑：均为 1 环境、最多 5 mm 左向、单次短时运行（约 10–12 s 内部耗时），全部保留；无网格/无并发；总资源很小。CPU/内存峰值未采样。

---

## 14. Git 工作区状态

执行结束后检查：

```text
On branch main
?? WONDERDUCK_LEARNING_PROMPT_v3.md
?? WONDERDUCK_LEARNING_PROMPT_v4.md
?? learning/
```

- 无已跟踪文件被修改（`wonderduck_rl/` 通过 `.git/info/exclude` 不计；无 staged/commit 操作）。
- 新增文件均在 `learning/labs/stage6_stance_left_feasibility/`：`m0_double_support_shift.py`、`M0_REPORT.md`、`runs/*_m0/`；未删除/覆盖历史文件。

---

## 15. 历史文件和服务是否受到影响

- **历史实验数据**：`runs/` 下既有 1a/1b/1b-R 全部目录未修改/未覆盖；本轮新 run 均使用新 timestamp 目录。已核对存在目录：`20261229_194850_m0`、`194913_m0`、`195315_m0`、`195533_m0`、`195658_m0` 及全部历史 1a/1b/1b-R 目录。
- **MuJoCo 日志**：所有 M0 运行均在任何 MuJoCo 编译/环境构造前 `chdir` 到各自 run 目录，自动日志写入 `runs/<run>/MUJOCO_LOG.TXT`（247 B）；`wonderduck_rl/MUJOCO_LOG.TXT` 的 SHA-256 仍为 `d81750a5656267da2350930cca58680c276d1939de5f35a9d1335e51c5553984`，未修改。
- **服务**：TensorBoard PID 57817/57820、viser PID 61013/61017 仍在运行；未停止、未重启、未修改其配置。
- **工作区其他文件**：无新增 `__pycache__`/`.pyc`（运行使用 `PYTHONDONTWRITEBYTECODE=1`）；未修改源码、config、模型、ONNX、checkpoint、教材、Harness、state ledger、RL_Toolbox；未启动训练；未控制真机。

---

## 附：对用户 10 个分析问题的直接回答

| # | 问题 | 回答（证据见上文） |
|---|---|---|
| 1 | WonderDuck 实际能产生多大左右 COM 位移？ | 左向 5 mm 档一次完整 hold 达到 **平均 +5.396 mm（峰值 +5.760 mm）**；右向未执行；全程伴随 COM x +4.54 mm（hold）至 +6.24 mm（return）的前向漂移。运动学可达与动态实际值不同：IK 端点 +4.961 mm 仅几何参考，实际动态略有超调但含 x 漂移，安全重复达到值尚未确定。 |
| 2 | 左右方向是否明显不对称？ | **不能判断**：右向因首向左向 return 停止未测试；初始双脚法向力/位置基本对称（4.73/4.68 N；足底几何镜像），但禁止假设动态对称。 |
| 3 | COM 转移是否伴随合理 CoP/法向力变化？ | **是（左向 hold）**：左法向力 4.54 N / 右 3.13 N（左占比 59.2%）；合成 CoP +5.18 mm 与 COM +5.38 mm 同向同量级；左右 CoP 均在各自 1 mm 足底凸包内（余量 +5.79/+5.63 mm）；COM/合成 CoP 均在双脚合成凸包内（余量约 19 mm）。 |
| 4 | 是否真正实现双脚持续接触下的主动重心转移？ | **部分是**：全过程 215/215 双脚有效接触、无抬脚、COM/CoP/法向力发生真实方向性变化，硬安全全部通过；但只完成左向一次 hold 与不成功 return，未完成左右重复，故不能认定 M0 完整通过。 |
| 5 | 哪些关节对侧向 COM 转移贡献最大？ | 主动控制中**双侧 hip_roll** 是侧向主驱动（目标各 +0.093 rad，实际变化 +0.088/+0.072 rad）；**左膝 (+0.176)、左髋 pitch (+0.048)、左踝 (+0.088)** 及右腿小子集参与保持双脚平放/支撑几何；矢状反馈作用于双踝/双髋 pitch 对称模式；头/颈未作为控制器参与（保持 HOME，实际小变化为被动耦合）。 |
| 6 | 实际关节跟踪误差有多大？ | hold 最大单关节误差 **0.096 rad**；全 normal 最大 **0.281 rad**（left_knee），RMS 0.133；left_hip_pitch max 0.127、left_hip_roll max 0.102；COM-y 跟踪 RMS 1.87 mm / 峰值 4.73 mm；COM-x 跟踪 RMS 4.41 mm / 峰值 6.24 mm；pitch 误差 RMS 0.0444 rad / max 0.0651 rad。 |
| 7 | 执行器延迟和初始瞬态是否仍构成明显瓶颈？ | **是**：setup_home 0.5 s 内 pitch 从 -0.88° 瞬态到 +1.06°、COM x +2.62 mm；全过程最大力矩比仅 0.124、最大力矩 0.143 Nm（未饱和），低刚度/负载导致膝/髋明显 sag 和跟踪滞后；横向反馈 50 步、矢状 6 步触发变化率限制；1b-R 已测响应延迟 0.06–0.08 s，与本 run 滞后一致。 |
| 8 | 是否存在软限位余量不足？ | **否（本 5 mm run）**：最小软余量 **0.2664 rad**（head_roll），最小物理余量 0.2960 rad；软越界 0 步、低于 0.05 rad 0 步、目标软裁剪 0 步；不是本次失败原因。 |
| 9 | 是否能够平滑返回中位？ | **前馈目标轨迹平滑，但实际未成功回中**：return 目标 quintic 平滑，实际 center 末步残余 y **+2.58 mm**、x **+6.24 mm**，触发 `cannot_return_to_center`；recovery 50 步后 y +2.24 mm、x +6.78 mm，`criteria_back_home...=false`。 |
| 10 | 当前结果是否足以支持下一步 M1 卸载？ | **不足以支持，不建议进入 M1**；应先修复 M0 的回中、矢状 sag/COM-x 漂移、跟踪误差并完成左右双向/重复验证；详见第 12 节。 |
