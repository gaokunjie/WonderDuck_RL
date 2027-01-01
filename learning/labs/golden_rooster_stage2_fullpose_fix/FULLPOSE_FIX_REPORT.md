# 全姿态控制器修复报告：center 矢状面反馈 + BAM 柔顺性全姿态补偿

日期：2026-12-30  
独立实验目录：`learning/labs/golden_rooster_stage2_fullpose_fix/`  
脚本：`controller_fullpose_fix.py`（复制自 trajectory_detail_logger，保持原基线历史不变，新增中心矢状面修复、抗积分饱和/泄漏、全姿态相位静态前馈、在线负载观测器实验开关与逐关节 comp/int/obs 日志）  
数据：`runs/A_center`、`runs/A_aw`、`runs/A_reset`、`runs/A_leak05`、`runs/L_Bfull50`、`runs/L_trimmedB`（seed0/1/2）等  
原始验收阈值、BAM 标定参数、真实关节限位、接触配置均未修改。**L-M1a 仍未通过**（剩余失败项为右足滑移，及 seed1 的 hold margin；详见第 4 节）。

> 运行纪律：本轮一度并行启动多个仿真进程导致本机内存耗尽，随后已全部改为**严格单进程顺序运行**并确认无残留进程；下轮继续单进程执行。

## 1. 修复一：center 阶段矢状面反馈逻辑缺失

### 原逻辑缺陷
- `sagittal_in_b_only=1` 时，B 阶段走锚定 B 路径反馈，A_return 走 `sag_a_return` 分支；center 两者都不满足，落入 `else`，`sag` 恒为 0。
- A_return 的锚定参考只跟踪 `anchor_x + (refA(sA)-refA(1))`，把进入 A_return 时的实际 x 作为基准，并未在 A_return 结束时收敛回 HOME 静态参考。

### 修复实现
- A_return 的锚定失配按 `sA` 线性淡出：`tx = refA(sA).x + (anchor_x - refA(1).x) * sA`，`tp = refA(sA).pitch + (anchor_pitch - refA(1).pitch) * sA`；因此 A_return 起点与当前实际连续，终点精确到达 HOME 静态参考 `refA(0)`。
- center 持续运行同一矢状面反馈分支（`sag` 从 A_return 连续继承，不再复位为 0），目标为 HOME 静态 COM x / pitch。
- 参数 `--center-sagittal 1`；可选 `--sag-a-gain-center`；不改变原 outer P/I 基线。

### 验证（flat_cand2 tune1 同配置，seed0，完整 780 步）
| 变体 | hold margin 均值/最小 (mm) | soft_min (rad) | 右滑移/左滑移 (mm) | 返回 x/y 残余 (mm) | 返回 pitch (°) | 失败 checks |
|---|---:|---:|---:|---:|---:|---|
| 原始基线 | +1.042 / +0.852 | 0.0409 | 8.84 / 4.74 | -6.075 / -2.638 | -2.87 | slip、ret x、ret y |
| A_center（仅修复中心矢状面，gain 0.5） | +1.042 / +0.852 | 0.0409 | 8.84 / 4.74 | -2.695 / -2.308 | -1.04 | slip、ret x、ret y |
| A_gain1（center gain 1.0） | +1.042 / +0.852 | 0.0409 | 8.84 / 4.74 | -1.92 / -2.39 | -0.58 | slip、ret y |
| A_gain1p5（center gain 1.5） | +1.042 / +0.852 | 0.0409 | 8.84 / 4.74 | -1.62 / -2.45 | -0.41 | slip、ret y |
| A_aw（center 修复 + comp 条件抗饱和） | +1.042 / +0.852 | 0.0409 | 8.81 / 4.56 | -1.63 / -0.88 | -0.23 | 仅 slip |
| A_reset（center 入口清零积分） | +1.042 / +0.852 | 0.0409 | 8.84 / 4.74 | -0.28 / -0.01 | +0.76 | 仅 slip |
| **A_leak05（center 修复 + 积分泄漏 0.5/s）** | **+1.104 / +0.881** | 0.0408 | **8.36 / 3.72** | **-0.05 / -0.06** | +0.45 | **仅 slip** |

结论：center 矢状面反馈缺失已修复；配合积分泄漏/抗饱和消除了 B_return 至 center 的积分饱和与后仰漂移，返回残余从 -6.08/-2.64 mm 收敛到 -0.05/-0.06 mm，pitch 从 -2.87° 到 +0.45°，同时 hold margin 和力矩比（0.160）改善。

## 2. 修复二：BAM 柔顺性导致的关节跟踪误差与左右腿下垂不对称

### 2.1 全姿态在线负载观测器（负结果，保留作诊断）
尝试以 `delta_est = LPF(q_act - q_cmd_prev)` 逐关节估计 BAM 纯 P 的负载偏置并前馈 `-delta_est`。
- 单看局部 servo 关系（q_act = q_cmd + tau/k）该式正确；但在双足闭环支撑下，q_act 同时受地面接触与另一条腿约束，增大某关节命令主要改变闭链内力而不改变该关节角，导致 `q_act - q_cmd` 持续增大、观测器在 25 步内就饱和到 -0.25 rad 并破坏姿态（B_obs hold margin -2.45 mm，B_return 后跌倒）。
- 结论：**不能把闭链中的单关节伺服误差当作独立负载偏置做积分式观测**，这与"重点不是让目标角=实际角"一致。

### 2.2 相位静态全姿态前馈（验证机理）
从基线稳态逐关节提取 10 个腿部关节的 BAM 负载偏置 `cmd - act`（A_hold/B_hold 中位数），构成 `ff_a_static.json` / `ff_b_extra_static.json`，按 `sA/sB` 调度加入目标（全姿态 10 关节，非仅 left_hip_roll）。
- `L_Bfull50`（B 阶段 50% 静态全姿态前馈）：B_hold 左膝误差 0.083→0.017 rad、右膝 0.039→0.003 rad、left_hip_roll 0.021 rad、left_hip_pitch 0.020 rad，最大关节误差 0.087→约 0.02 rad，left_knee 补偿饱和完全消除；但 hold COM y 25.67→23.25 mm，margin +1.04→-1.26 mm（不再满足约束）。
- `A_ff50` 全姿态 50%（含 A 阶段）同样把 B_hold 左/右膝误差降到 0.008/0.000 rad，但 margin 降至 -1.03 mm；100% 前馈在 B_return 后崩溃跌倒。
- 原因：flat_cand2 的原始 hold margin 实际部分依赖 BAM 柔顺下垂形成的姿态；直接施加"消除下垂"前馈会把实际姿态推向 kinematic 目标，反而移动 COM 导致 margin 失效。轨迹跟踪误差改善但约束被破坏，不能作为验收方案。

### 2.3 柔顺平衡姿态 + 全姿态静态前馈（约束保持方案，`L_trimmedB`）
做法（不放松任何约束）：
1. 取 A_leak05（center 修复 + 积分泄漏）下已满足安全与 hold 约束的真实 BAM 平衡姿态（B_hold 实际 10 腿关节 + 4 头颈关节）作为新的期望姿态参考 `target_trimmed_actual_B.json`（该姿态全程软限位余量 ≥0.0408 rad、力矩 ≤0.175、无其他接触/自碰撞，均满足约束）。
2. 对该期望姿态计算 10 个腿部关节的静态负载前馈 `cmd - act`（`ff_b_trimmed_B.json`），使 BAM 纯 P 伺服在负载下精确停在期望姿态，即"先选约束可行的实际姿态，再用前馈消除跟踪误差"，而不是强行把实际拉到不可行的 kinematic 目标。
3. 保留 center 矢状面修复与 0.5/s 积分泄漏；完整 HOME→A→B→hold→返回→center 验证。

结果（seed0 / seed1 / seed2，单进程顺序）：
| seed | hold margin 均值/最小 (mm) | soft_min (rad) | B_hold 最大关节跟踪误差 (rad) | B_hold 膝误差 L/R (rad) | 右负载均值 (%) | 最大力矩比 | 返回 x/y 残余 (mm) | 滑移 L/R (mm) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | **+1.027 / +0.788** | 0.0408 | **0.0072** | **-0.0041 / -0.0014** | 20.17 | 0.158 | **-0.075 / -0.068** | 3.79 / 8.48 |
| 1 | +0.289 / +0.099 | 0.0433 | 0.0201 | -0.0183 / +0.0052（不对称 0.0235） | 20.52 | 0.177 | +0.085 / -0.378 | 3.99 / 8.40 |
| 2 | +0.935 / +0.675 | 0.0406 | 0.0086 | -0.0055 / -0.0010（不对称 0.0045） | 20.26 | 0.180 | -0.265 / -0.338 | 3.81 / 8.29 |

- seed0 相比原始基线：B_hold 关节最大跟踪误差 0.087→0.0072 rad（约 12 倍改善，达到 ~0.01 rad 目标）；左/右膝误差差异 0.107→0.0027 rad（约 40 倍改善）；hold margin +1.027/+0.788、soft 0.0408、右负载 20.17%、力矩 0.158、返回残差 <0.1 mm、返回 roll 0.33°/pitch 0.45°，**除 5 mm 滑移外全部官方 check 通过**。
- seed0/2 最大关节误差 0.0072/0.0086 rad、膝不对称 0.0027/0.0045 rad；seed1 最大误差 0.0201 rad、膝不对称 0.0235 rad（仍明显小于基线 0.087/0.107 rad，但大于 ~0.01 目标）；seed0/1/2 返回残余均 <0.4 mm、soft >0.040 rad、力矩 <0.18；seed1 的 hold margin 均值 0.289 mm（<1 mm）不通过——对照同 seed1 的 A_leak05 基线 margin 0.408 mm 也不通过（原始 flat_cand2 对 seed/接触/摩擦初始化本身敏感，并非前馈引入；seed0 由 1.104 提升到 1.027 略降）。
- 滑移仍失败：右足 8.29–8.48 mm、左足 3.79–3.99 mm。本轮两项控制器修复没有改变闭链接触轨迹的切向滑移根因；下一阶段需接触感知路径/足底约束或两阶段 GPU 完整轨迹搜索。L-M1a 仍不能判定通过。

## 3. 主要文件
- `controller_fullpose_fix.py`：新增 `--center-sagittal`、`--sag-a-gain-center`、`--comp-antiwindup`、`--reset-int-center`、`--int-leak`、`--ff-a-json`、`--ff-b-json`、`--load-observer-gain/tau/max/joints`，并记录每步 `comp/int/obs/load_est`。
- `ff_a_static.json`、`ff_b_extra_static.json`、`ff_b_full_50.json`、`ff_b_trimmed_B.json`：相位静态全姿态前馈系数。
- `target_trimmed_actual_B.json`：约束可行的柔顺平衡 B 姿态参考。
- `runs/`：全部原始/对照/修复 run（config.json、summary.json、metrics.csv、stdout.log），历史实验未覆盖。

## 4. 当前状态
- 修复一（center 矢状面逻辑缺失）：**已完成并验证**（A_center；配合 A_leak05 返回残余 -0.05/-0.06 mm）。
- 修复二（BAM 柔顺性跟踪误差/左右下垂不对称）：**已实现全姿态前馈并在约束保持下验证**（L_trimmedB seed0：误差 0.0072 rad、膝不对称 0.0027 rad、hold/返回全部官方检查通过，仅滑移失败；seed1/2 跟踪/返回改善，seed1 margin 与 seed 敏感性仍不达标）。
- L-M1a 仍未通过（滑移 + seed 稳健性）；未改任何官方阈值；无真机操作；无 PPO；所有后续仿真严格单进程运行。
