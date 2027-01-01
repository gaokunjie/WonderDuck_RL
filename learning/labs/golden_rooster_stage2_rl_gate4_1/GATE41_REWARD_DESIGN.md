# GATE41_REWARD_DESIGN

日期：2026-12-30  
Gate：Gate 4.1（T15 Reward v1 独立实现、离线验证与 PPO 可观测性补齐；**仅代码实现/单元测试/离线分析，未启动任何训练或仿真进程**）  
独立工作目录：`learning/labs/golden_rooster_stage2_rl_gate4_1/`  
独立实现：`reward_v1.py`（不导入 Gate2/3 `rewards.py`、不改 Gate1/2/3/4 冻结文件）

> 证据分级：**A** 已由代码/单元测试/现有日志证明；**B** 现有数据离线重放观察；**C** 尚未训练验证的假设；**D** 建议参数/设计但未获训练验证或批准。  
> 本文件所有新 reward 权重、band、barrier 参数均为 **D**：可作为受控训练候选配置，**不是**已验证最优参数，也**不改变**任何原始 21 checks、安全终止阈值、BAM 校准、冻结控制器/目标/前馈/冻结基线。

## 0. 冻结保护与隔离（A）

- 开始前校验：branch `golden-rooster-stage1`、HEAD `a7d133c6c2791f7ca306d600f08423a059c163bd`、git status clean；Gate1/2/3/4 manifest SHA 全部匹配（见 `GATE41_REGRESSION_REPORT.md`）。
- 本阶段未修改任何 Gate1/2/3/4 文件；新代码/测试/分析/报告全部位于独立目录 `golden_rooster_stage2_rl_gate4_1/`。
- `reward_v1.py` 自包含 9-phase 常量/公式，不 import 旧 `rewards.py`；`tests/test_frozen_sha_regression.py` 检查源码隔离和冻结 SHA。
- 未启动任何训练、eval worker、环境 step、64 env smoke、长时间仿真或真机操作。

## 1. 旧公式 → 问题 → 新设计 → 测试方法映射

| 需求 | 旧 Gate2/3 公式与已审计问题（A/B） | 新 `reward_v1.py` 设计（D 参数） | 验证方法（A 测试事实） |
|---|---|---|---|
| 1. Load band | `4.0*phase_w*clamp((25-L)/10,-1,1)`；`L<=15` 饱和 4.0，无下界惩罚；phase 权重 B_transfer .25/B_hold 1/B_return .5；T15 只计 B_hold（Gate4 audit A/B） | **14–16% 带内 4.0，带外线性双侧惩罚**；仅 B_hold 计分；正向部分乘 contact_quality_gate & safe_mask；负向带外惩罚保留 | 两候选 10–25% 表、边界/单调/无平台/梯度测试；启动/翻转/接触门控单元测试；基线/12 合成案例离线重放 |
| 2. Rolling10 | `-0.5*phase_w*relu(mean10-12)^2/25`；constant15 扣 -0.18、constant12 扣 0，组合 reward 偏好 <15，与 T15 mean14–16 冲突（Gate4 B） | **对称 band [14,16] 惩罚**：带内 0；带外 `-0.5*((d)/2)^2`；仅 B_hold、仅完整 10 步窗口、不 padding；不替代正式门控 | 窗口完整性/形状/None 测试；old/new 组合表与方向测试；瞬时峰值遮蔽测试；不改变 evaluator rolling 指标 |
| 3. Single-step peak | soft18、scale5、weight1、phase B_hold1/B_transfer .25/B_return .5；L20→-0.16、22→-0.64、25→-1.96；非硬门控（Gate4 A/B） | 保留同一 soft≤18 方向/公式/权重/phase 权重；负惩罚不乘 contact gate；新增梯度/与 mean band 冲突检查 | 边界/梯度/phase 测试；peak 被 rolling 带遮蔽但被 peak 项捕获的合成案例 4；评估仍以 peak<20% 门控 |
| 4. Contact quality gate | 旧正 reward 仅靠 safe_mask；hover(z>2mm)/槽切换无显式门控；reimpact/contact loss 在终止但 reward 未统一 gate（Gate4 A/B） | 新增 `contact_quality_gate`：双足 `cnt>0`、`z<=2mm`、无 reimpact（cnt0→>0 或 fn≤1e-6→>0.05W）、槽位 mask 不变（提供时；enforce=True 缺失 fail-closed）；正向 load/support/return 必须通过 | 有效/悬空/失去接触/reimpact/槽切换/缺少 mask fail-closed/offline 显式关闭测试；合成案例 7/8；既有 termination 不改 |
| 5. Slip soft barrier | `-0.3*(l/5)^2 -0.5*(r/5)^2`；右 4.3→4.9mm 仅 -0.110，1pp load 约 +0.4（Gate4 B） | 轻度二次 base（左 .10/右 .15）+ 3.75mm 起三次 soft barrier（左1.5/右2.0，/5mm）；连续、单调、5mm 以上继续增长；不改 5mm 终止/21 check | 0–6mm 单调/连续性/小滑移温和/近边界陡增测试；old/new 全表；4.3→4.9 差值 -1.420 vs 旧 -0.110；合成案例 6 |
| 6. Support COM / posture | non-B_hold support_com 恒 +2 常数；smoke posture 均值 -0.482 幅值>load 0.251；B_hold posture 近 0（Gate4 B） | support_com **仅 B_hold**、positive 乘 contact gate & safe；posture 保留 B_hold ref/sigma/weight1，降低非 B_hold phase 权重（0.5→0.10–0.20）；不放宽任何 tilt/return/COM 官方阈值 | phase/gate 测试；基线重放 all support 2.029→0.221、B_hold 2.298 不变；posture all -0.172→-0.035；合成案例 9/10 |
| 7. Terminal bonus | 旧 terminal_ok 为末步简化 checks（cnt>0 而非 force>5%BW；缺全轨迹 soft/COM/torque/slip/接触历史等）；Gate4 B | 新 `REQUIRED_TERMINAL_RETURN_CHECKS` 20 项**显式 fail-closed 清单**；任一缺项/False 不给 +5；dense return 需 safe+contact gate；不逐步跑完整 evaluator | 缺项/False/全True 测试；return dense/bonus 门控测试；合成案例 11：旧 return max6.779（含+5）vs 新1.899（拒绝 bonus）；仍由独立 evaluator/原21 checks 验收 |
| 额外 | `steps_gt15` 无直接 reward（T15 诊断/T10 后续） | v1 **不直接惩罚 steps_gt15**；只保留为日志/评估诊断 | 确认 v1 无此直接项；报告仍记录 |

## 2. Load band：候选比较、选择与数值表（A 计算；D 参数）

### 2.1 候选公式（独立函数）

- **候选 A（采用）piecewise linear band**：
  `R_A(L)=4.0 - 0.5*relu(14-L) - 0.5*relu(L-16)`
  带内 [14,16] 满额 4.0；低于 14 每低 1pp 减 0.5；高于 16 每高 1pp 减 0.5；无截断/无带外平台；连续；带边界处导数跳变（kink）。
- **候选 B（比较）smooth quadratic hinge**：
  `d=relu(14-L)+relu(L-16); R_B(L)=4.0 - 0.2*d^2`
  带内满额 4.0；边界处 C1（导数 0）；远离带 quadratic 增长。

### 2.2 10/12/13/14/15/16/17/18/20/25% 数值与局部趋势表

数据文件：`analysis/gate41_load_candidates.csv`；图：`analysis/figures/gate41_load_candidates.png`（上：old/A/B reward；下：A/B 局部梯度 dR/dL）。图用已校验 3 色 palette（蓝 old / 橙 A / 青 B），含直接标注与报告中表格。

| L (%) | 旧 load reward | 候选 A | 候选 B | A 左导数 dR/dL | A 右导数 dR/dL | B 中心导数 dR/dL |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 4.000 | **2.000** | 0.800 | +0.500 | +0.500 | +1.600 |
| 12 | 4.000 | **3.000** | 3.200 | +0.500 | +0.500 | +0.800 |
| 13 | 4.000 | **3.500** | 3.800 | +0.500 | +0.500 | +0.400 |
| 14 | 4.000 | **4.000** | 4.000 | +0.500 | 0.000 | +0.005 |
| 15 | 4.000 | **4.000** | 4.000 | 0.000 | 0.000 | 0.000 |
| 16 | 3.600 | **4.000** | 4.000 | 0.000 | -0.500 | -0.005 |
| 17 | 3.200 | **3.500** | 3.800 | -0.500 | -0.500 | -0.400 |
| 18 | 2.800 | **3.000** | 3.200 | -0.500 | -0.500 | -0.800 |
| 20 | 2.000 | **2.000** | 0.800 | -0.500 | -0.500 | -1.600 |
| 25 | 0.000 | **-0.500** | -12.200 | -0.500 | -0.500 | -3.600 |

说明：边界 14/16 的中心差分跨 kink 给出 +0.25/-0.25 的平均斜率（表以左右单边导数展示真实梯度）；B 在 14/16 附近 ±0.05pp 的差分约 ±0.005 说明带边界处梯度趋零。

### 2.3 选择依据与待训练验证参数

- **A（已证明公式性质）**：两候选均带内满额、带外无双侧平台、无反向梯度；A 在 [0,30]% 范围内有**立即非零恒定带外梯度**（±0.5/pp），像“硬带壁”防止轻微越界；B 虽 C1 光滑，但边界梯度为 0（越界 0.5pp 时惩罚仅 ~0.05），且远处快速二次爆炸（25% 时 -12.2 vs A -0.5），reward 尺度更易被极端步主导。
- **B（离线观察）**：旧 reward 在 L≤15 完全饱和 4.0（10/12/14/15 全 4.0），在 16 为 3.6（反而低于 15），无下界约束；这正是 Gate4 audit 发现的 T15 band 冲突。A 在 12/10 分别 3.0/2.0，低于 15 的 4.0，方向正确且幅度可解释。
- **选择**：采用 **A piecewise linear band**（D 初始选择）。若未来训练显示 kink 导致学习抖动或边界震荡，可再审计替换为 B/其他形式；不得因此放松正式 21 checks。
- **D 待训练验证参数**：`band=[14,16]%` 固定来自 T15 正式目标（不可放宽）；`band_reward=4.0` 沿用旧 load 满额量级；`slope_low=0.5/pp`、`slope_high=0.5/pp` 为初选；是否足够/过强、是否与 peak/slip/posture 相对尺度合适，需受控训练验证。
- **A 测试**：`tests/test_reward_v1.py` 覆盖 14/16 精确边界、13.999/16.001 连续、带外严格单调、无平台、正/负 side gate、非 B_hold 为 0、NaN/Inf 报错。

## 3. Rolling10：与 T15 band 相容的设计（A 公式/B 数据/C 未验证）

### 3.1 新公式与窗口规则

`rolling10_band_penalty_v1(window,p) = -0.5 * phase_weight_Bhold * (d/2.0)^2`，其中 `d=relu(14-mean10)+relu(mean10-16)`；`window` 必须恰为完整 10 步（(N,10)），不足 10 步/未完成窗口返回 0（不 padding、不 wrap、不插值）；仅 B_hold 相位有效；带内 14–16 惩罚 0。**它是 reward shaping/训练信号，不是正式成功硬门控**；评估中 rolling10 指标仍按契约报告，是否升为硬门控需另行批准。

### 3.2 mean 与 rolling10 组合、冲突和峰值遮蔽分析

数据：`analysis/gate41_rolling_peak_table.csv`。constant-L 稳态组合（phase=B_hold，完整 10 步窗口）：

| L (%) | 旧 load | 旧 roll10 | **旧组合** | 新 load | 新 roll10 | **新组合** | 旧 peak | 新 peak |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 4.0 | 0.00 | 4.00 | 2.0 | -2.000 | 0.00 | 0.00 | 0.00 |
| 12 | 4.0 | 0.00 | 4.00 | 3.0 | -0.500 | 2.50 | 0.00 | 0.00 |
| 13 | 4.0 | -0.02 | 3.98 | 3.5 | -0.125 | 3.375 | 0.00 | 0.00 |
| 14 | 4.0 | -0.08 | 3.92 | 4.0 | 0.000 | 4.00 | 0.00 | 0.00 |
| 15 | 4.0 | -0.18 | 3.82 | 4.0 | 0.000 | 4.00 | 0.00 | 0.00 |
| 16 | 3.6 | -0.32 | 3.28 | 4.0 | 0.000 | 4.00 | 0.00 | 0.00 |
| 17 | 3.2 | -0.50 | 2.70 | 3.5 | -0.125 | 3.375 | 0.00 | 0.00 |
| 18 | 2.8 | -0.72 | 2.08 | 3.0 | -0.500 | 2.50 | 0.00 | 0.00 |
| 20 | 2.0 | -1.28 | 0.72 | 2.0 | -2.000 | 0.00 | -0.16 | -0.16 |
| 25 | 0.0 | -3.38 | -3.38 | -0.5 | -10.125 | -10.625 | -1.96 | -1.96 |

- **冲突检查**：旧组合在 L≤12 得 4.00，而 T15 目标 15 仅 3.82，**偏好低于目标**；新组合 14/15/16 都是 4.00，12 为 2.50，低于 15，方向一致；持续偏低负载（mean/rolling<14）不再获高奖励；持续偏高（18）也受罚。
- **mean 与 rolling 组合**：新 load band 逐 step 惩罚偏离值，新 rolling band 惩罚 10 步平均持续偏离（对短时尖峰不敏感，对持续偏低/偏高加权）；两者方向一致，不互相抵消。
- **瞬时峰值遮蔽**：合成案例 4（B_hold mean=15、单步 25%、其余 14.8649%）的 rolling10 最大均值 15.878<16，rolling 惩罚为 0，确实会“内部掩盖单步尖峰”；但 single-step peak 项对 25% 给 -1.96，案例 4 在 B_hold peak min=-1.96；因此必须同时保留单步 peak 与评估 single_step_peak。案例 5（30步12%+45步17%，mean=15%）rolling 均值惩罚 -0.206、min -0.5，捕捉持续低负载，同时 peak=0（17<18）。
- **B 观察**：基线 B_hold replay 新 rolling mean -2.148 vs 旧 -1.204（基线 load 均值~20%，新 [14,16] 带对 >16 的惩罚比旧 soft12 更强）；这是 reward 尺度变化，不是 T15 训练结论；可能在训练初期对高负载历史产生更大负压，需 C 训练验证。
- **A 测试**：`test_rolling10_complete_windows_no_padding`、`test_rolling10_band_penalty_values_and_phase`、`test_rolling10_does_not_conflict_with_target15_and_catches_sustained_low`、`test_instant_peak_not_masked_by_rolling_or_mean`。

## 4. Single-step peak（保留 soft≤18 方向；A/B/C）

- 公式：`-1.0 * phase_weight * (relu(L-18)/5)^2`；phase 权重保持旧：B_hold 1.0、B_transfer 0.25、B_return 0.5，其余 0；不乘 safe_mask/contact gate（负惩罚，不产生正奖励）。
- 梯度/数值：L18=0；19=-0.04（dR/dL≈-0.08/pp）；20=-0.16（-0.16/pp）；22=-0.64（-0.32/pp）；25=-1.96（-0.56/pp）。方向正（越高越负），但 18–20 间梯度弱于新 band 上沿 -0.5/pp；它是 T15 peak<20 的余量软提醒，不是硬门控；评分仍需 evaluator single_step_peak<20。是否增强 weight/scale 属 D 待训练验证（当前先保留 Gate4 方向/权重，减少同时改动）。
- 与 mean band 冲突检查：新 band 对 >16 已持续惩罚，peak 项额外惩罚 >18；15% 目标下偶发 18–20 仍受控；合成案例 4 展示 peak 项能补 rolling 的遮蔽。二者无反向。
- 对姿态/接触质量风险：为了拿低 load 奖励可能降低右足接触力/悬空；新 contact gate 使 hover/接触丢失时 load/support/return 正项为 0，peak 项在 hover 时负惩罚消失但无正奖；安全终止/原始21 checks 不变；C 是否策略会牺牲姿态/接触质量待训练验证（停止规则与评估监控）。
- A 测试：`test_single_step_peak_values_phase_and_direction`、案例 4。

## 5. Contact quality gate（A 实现/测试；C 训练利用未知）

`contact_quality_gate(...)` 对所有输入做 finite/shape 检查，返回 `gate` 与各条件诊断：

1. **双足有效接触**：`left_count>0 & right_count>0`（接触丢失即不通过；`no_contact_loss=both_contact`）。
2. **hover**：`left_min_z_mm<=2.0 & right_min_z_mm<=2.0`（>2mm 记 hover，与 T15/评估定义一致；不把 z>2mm 当有效接触）。
3. **reimpact**：给定前一步时，`prev_cnt<=0 & curr_cnt>0` 或 `prev_fn<=1e-6 & curr_fn>0.05*W`（W=7.6551N；`0.05W=0.3828N`）；首步/无前一步不误报。
4. **右足接触稳定 / 接触切换**：当提供左/右当前与上一步 slot mask 时，要求 mask 逐行不变；`slot_stability_checked=True`。`enforce_slot_stability=True` 时缺少 mask **fail-closed**（gate=False），因此 T15 新配置必须记录接触槽 mask；这防止通过槽切换/接触切换获得卸载正奖励。
5. **作用范围**：正 load band 奖励必须 `gate & safe_mask`；support_com 与 return 正项也乘 gate & safe；带外 load 负惩罚仍生效（不因接触异常免罚）。**官方 termination/21 checks 未改**，gate 不替代 termination（例如接触丢失在真实 env 仍由原 safety termination 触发；离线合成案例 8 只演示 reward 门控）。
6. **离线局限**：现有 Gate1 trace/eval rows 没有 slot bitmask，离线重放必须显式 `enforce_slot_stability=False` 并标记 `slot_stability_checked=False`；这是 T15 训练前必须补齐的新日志字段（风险登记 R41-2）。合成案例使用推导 mask（count>0）并 enforce=True；槽切换本身由单元测试覆盖。

## 6. Slip soft barrier（A 公式/测试；B old/new 表；D 参数）

公式（左右分别）：
`penalty_f = -base_f*(slip_f/5)^2 - barrier_f*relu((slip_f-3.75)/(5-3.75))^3`
base 左0.10/右0.15；barrier 左1.5/右2.0；5mm 为冻结官方上限（未修改）；>5mm 连续继续增长；阈值3.75mm 处 barrier 连续且一/二阶观感平滑；小滑移仅轻度 base。数据：`analysis/gate41_slip_table.csv`；图：`analysis/figures/gate41_slip_barrier.png`。

| Right slip (mm) | 旧 penalty（L0,R=s） | 新 penalty（L0,R=s） | 新-旧 | 旧 left-only | 新 left-only |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 1.0 | -0.0200 | -0.0060 | +0.0140 | -0.0120 | -0.0040 |
| 2.0 | -0.0800 | -0.0240 | +0.0560 | -0.0480 | -0.0160 |
| 3.0 | -0.1800 | -0.0540 | +0.1260 | -0.1080 | -0.0360 |
| 3.75 | -0.2812 | -0.0844 | +0.1969 | -0.1688 | -0.0563 |
| 4.0 | -0.3200 | -0.1120 | +0.2080 | -0.1920 | -0.0760 |
| 4.3 | -0.3698 | -0.2813 | +0.0885 | -0.2219 | -0.2017 |
| 4.5 | -0.4050 | -0.5535 | -0.1485 | -0.2430 | -0.4050 |
| 4.7 | -0.4418 | -1.0105 | -0.5687 | -0.2651 | -0.7468 |
| 4.9 | -0.4802 | -1.7014 | -1.2212 | -0.2881 | -1.2641 |
| 5.0 | -0.5000 | -2.1500 | -1.6500 | -0.3000 | -1.6000 |
| 5.2 | -0.5408 | -3.2840 | -2.7432 | -0.3245 | -2.4495 |

- **A/B 结论**：4.3→4.9mm 边际惩罚旧 -0.110、新 -1.420（约13×）；新 band 1pp load 改善最大边际 +0.5（slope 0.5/pp），单个近边界滑移增量已远大于1pp load 改善；小滑移 1–3mm 新惩罚反而比旧轻（-0.006~-0.054），避免早期过度惩罚。
- **风险/局限（C）**：reward 每步惩罚滑移，不等于物理安全保证；冻结 official slip≤5mm termination/check 不改；长时间步数累积是否足够抑制滑移、barrier 参数是否过强影响尝试，需训练验证；基线右 slip 已 4.3–4.66mm，新基线 B_hold slip mean -0.259 vs 旧 -0.392（新在此区间反而略轻，4.7+才陡增），所以训练若接近 4.9 会明显受罚。
- A 测试：`test_slip_soft_barrier_monotone_and_small_slip_mild`、案例 6、slip 表测试。

## 7. Support COM / Posture 尺度（A/B/D；不改安全阈值）

### 7.1 Support COM v1

- 旧：non-B_hold 用双足静态 HOME margin clip→常 +2.0；B_hold 用左足 share+margin；smoke 240步全部 support_com=+2.0（B）。
- 新高：**只在 B_hold**，`weight_support=0.5*(left_share)` + `weight_margin=2.0*clip(left_margin/1mm,-1,1)`（与旧 B_hold 公式同），乘 `safe_mask & contact_gate`；其他 phase 返回 0。不放宽 COM 安全要求：B_hold margin<0 仍是原 termination；evaluator 左足 COM 定义/阈值不改。
- 离线观察（B）：基线 B_hold 2.298 旧/新完全相同（75/75 gate true）；全轨迹 support mean 2.029→0.221（非 B_hold 常数 +2 消除）；模型10 B_hold 2.300 不变。合成案例 9 COM margin 0.05mm 时 B_hold support 2.341→0.441（margin 信用塌缩，仅保留 left-share 部分）；CM safety 无放宽。

### 7.2 Posture 权重（D 初始）

参考表/σ（roll 5°、pitch 3°）/B_hold weight1.0 **保持不变**；只降低非 B_hold 相位权重，避免早期姿态惩罚压过任务 load：

| Phase | 旧 phase weight | 新 v1 phase weight | 说明 |
|---|---:|---:|---|
| init | 0 | 0 | 不变 |
| A_transfer | 0.5 | **0.10** | 早期过渡不主导 |
| A_hold | 0.5 | **0.15** | 同上 |
| B_transfer | 1.0 | **0.20** | 过渡 shaping 降低 |
| B_hold | 1.0 | **1.0** | 不变，目标姿态保持 |
| B_return | 0.5 | **0.10** | 返回由 return 项处理 |
| A_hold2 | 0.5 | **0.15** | 同上 |
| A_return | 0 | 0 | 不变 |
| center | 0 | 0 | 不变 |

- B 依据：smoke `reward_posture_mean=-0.482`（范围 -1.435..0），幅值大于 `reward_load_mean=0.251`（Gate4）；基线 B_hold posture≈-0.003，问题在非 B_hold 早期失配。
- 离线重放（B）：基线 all posture 旧 -0.172→新 -0.035（B_hold -0.003 不变）；合成案例 10（非 B_hold roll/pitch 置0造成大失配、B_hold load 保持基线~20.34% 未改善）posture all 旧 -3.775→新 -0.779，B_hold load reward 仍 1.831<4，不产生“姿态项替代 load 成功”的正 reward。
- 安全阈值声明：官方 tilt≤35° termination、return roll/pitch≤3°、原始21 checks、COM/slip/soft/torque 阈值**全部未改**；仅调整训练 shaping 权重。C：降低非 B_hold posture 权重是否会导致过渡姿态变差，需 T15 独立评估与 21 checks 验证；不得据此放松阈值。

## 8. Terminal bonus 审计与 v1 设计（A/B/D）

### 8.1 旧简化 `terminal_ok` vs 新显式清单

旧 Gate3/Gate4 简化条件仅看末步：`left_cnt>0 & right_cnt>0`、末步 COM xy 相对 HOME≤2mm、roll/pitch≤3°、当前/末步 `soft_min>=0.03`、当前/末步 `phys_min>0`、末步 other=0、self=0、safe_mask；缺少：

- **末步双足接触力阈值**：只查 count>0，未查 `left_fn/right_fn > 0.05*W`（0.3828N）；count>0 但力很小时旧仍可发 +5（案例11：旧 return max6.779 vs 新1.899）。
- **全轨迹历史检查**：whole-run soft min≥0.03、B_hold `left_hip_roll` soft≥0.03、全程 physical>0、全程 torque ratio≤0.30、sat99=0、other=0、self=0、finite、tilt≤35°、slip L/R≤5mm、全程无 contact loss、无 reimpact。
- **B_hold COM margin 历史**：min≥0mm 与 mean≥1mm（旧 termination 仅在 margin<0 终止；mean<1 不会终止但原21 check 失败，旧终末奖励仍可能发放）。
- 旧 return 只在 `is_terminal=truncated & ~safety_terminated` 发 bonus；真实安全终止会阻断部分历史错误，但无法阻断如上 `hold COM mean<1mm`、末步力阈值、非终止性检查失败。

### 8.2 新 `terminal_return_checks_passed(checks)`

必须提供全部 20 个键且全部 `True`，缺键/False/非 dict 一律 fail-closed 失败；键名见 `reward_v1.REQUIRED_TERMINAL_RETURN_CHECKS`：

`complete_780`, `timeout_not_safety_termination`, `both_feet_contact_force_final`, `com_xy_residual_le_2mm`, `roll_pitch_le_3deg_final`, `whole_soft_margin_ge_0p03`, `hold_left_hip_roll_soft_ge_0p03`, `physical_margin_gt_0`, `max_torque_ratio_le_0p30`, `sat99_count_zero`, `other_body_contact_zero`, `self_collision_zero`, `finite_all_steps`, `tilt_max_le_35deg`, `slip_left_le_5mm`, `slip_right_le_5mm`, `no_contact_loss_whole`, `no_reimpact_whole`, `hold_com_margin_min_ge_0mm`, `hold_com_margin_mean_ge_1mm`.

- 实现为**训练侧廉价整段累加器的布尔摘要**（不每步跑昂贵完整 evaluator，不改变原21 checks/阈值）；`return_home_reward_v1` 的 dense return 与 +5 terminal bonus 都需 `safe_mask & contact_gate`、return phase、双足接触，bonus 还需 `is_terminal & terminal_checks_pass`。
- **局限（C/D）**：训练侧累加器必须与 Gate2 evaluator/原21 checks 的字段定义、阈值、舍入/窗口（whole vs hold、step1 reimpact 屏蔽、count/force 口径）逐项对齐并测试，否则仍可能出现训练 checklist 与评估不一致；本阶段离线脚本只对已有 rows/模板计算，不声称替代 evaluator；正式 T15 验收仍由独立 evaluator/worker 完整 780 步 + 原21 checks 决定；terminal bonus 不作为验收。
- A 测试：`test_terminal_checks_fail_closed_and_missing_detected`、`test_return_reward_terminal_bonus_requires_full_checks_and_gate`、离线案例 11。

## 9. Reward v1 权重/参数总表（D：初始候选，未训练验证）

| 组件 | 关键参数 | 相位/门控 | 范围/备注 |
|---|---|---|---|
| `load` | band [14,16]%, R=4.0, slopes ±0.5/pp | B_hold only；positive×contact_gate×safe；negative 保留 | L0=-3.0, L10=2, L12=3, L14–16=4, L18=3, L20=2, L25=-0.5 |
| `peak_single` | soft18, scale5, weight1 | B_hold1/B_transfer.25/B_return.5；负项 | ≤18=0；20=-0.16；22=-0.64；25=-1.96 |
| `peak_roll10` | band[14,16], scale2, weight0.5 | B_hold only；完整10步窗口 | 带内0；L12/18=-0.5；L20=-2；L25=-10.125 |
| `support_com` | support0.5/margin2.0/target1mm | B_hold only；×safe×contact gate | B_hold 基线~2.30；非B_hold=0 |
| `posture` | refs same；σ 5°/3°；weight0.5；phase weights见7.2 | safe_mask；A_return/center0 | B_hold ref匹配≈0；非B_hold大幅降权 |
| `angvel` | scale1.0, weight0.15 | safe_mask | 保留 |
| `soft_margin` | warn0.06, scale0.03, weight1.0 | — | 保留 |
| `slip` | base .10/.15；barrier start3.75, weights1.5/2.0, power3 | — | 5mm不改；4.9右=-1.7014 |
| `torque_sat` | soft.25, scale.05, weights.3/.1 | — | 保留 |
| `residual_smooth` | weight0.10 | — | 保留 |
| `return` | sigma4mm/1.5°, weight2, dense phases .5/1 | A_return/center；×safe×contact gate；bonus需20项checks | bonus5；不改变 evaluator |

## 10. A/B/C/D 总结与尚未验证项

- **A（已通过测试/代码事实）**：`reward_v1.py` 独立实现；两 load 候选公式/表/图；band 边界/方向/无平台/梯度；rolling 完整窗口/相容/无冲突/峰值遮蔽验证；peak 方向/phase；contact gate（含 fail-closed 与槽切换）；slip barrier 单调/小滑移/陡峭近界；support/posture phase 调整且不动安全阈值；terminal 20项清单 fail-closed；`aggregate_reward_components_v1` finite/NaN 检查；18 个 reward 单元测试 + 离线 12 案例全部符合预期（详见 `GATE41_OFFLINE_REWARD_VALIDATION.md`）。
- **B（离线重放观察）**：旧 load 在 ≤15 饱和、旧 rolling 与 T15 冲突；新组合 14/15/16 均 4.0、12 仅2.5；新 slip 4.3→4.9 边际 -1.420 vs 旧 -0.110；基线 B_hold old/new total 2.126→1.299（proxy 差异）、all 2.166→0.042（非 B_hold +2 常数消除/posture 降权）；model10 B_hold old/new1.738→1.030；12 合成案例全部符合设计预期；这些是公式/离线数值事实，**不是训练效果证据**。
- **C（尚未训练验证）**：Band/slope/rolling scale、peak weight、slip barrier 参数是否使 PPO 在三 eval seeds 达到 T15 mean14–16%、peak<20%、保持 21 checks/安全、不过度牺牲姿态/接触；降低非 B_hold posture 是否会损害过渡；contact gate 是否过严（槽切换失败率）影响学习；terminal checklist 是否与 evaluator 完全一致；都应通过未来经批准的受控训练/评估验证。
- **D（建议未批准）**：`reward_v1.py` 作为 T15 新训练候选 reward 需先补齐 env logger slot mask/terminal accumulators/telemetry 集成、再获训练批准；不得修改 Gate1/2/3/4 冻结文件/原21 checks/安全阈值/冻结基线；本阶段无训练授权且未启动任何训练或仿真。
