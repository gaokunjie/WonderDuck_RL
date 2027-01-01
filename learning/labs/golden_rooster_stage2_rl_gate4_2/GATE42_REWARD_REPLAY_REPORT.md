# GATE42_REWARD_REPLAY_REPORT

日期：2026-12-31  
Gate：Gate 4.2（Reward v1 集成后的离线重放、真实输入检查与响应验证）  
实现：`residual_vec_env_v42.py`、`gate42_reward_replay.py`、`gate42_compare_audits.py`  
证据：`analysis/gate42_reward_replay_offline.json`、`analysis/gate42_reward_replay_audit.json`、`analysis/gate42_baseline_equivalence.json`、真实 64env 运行 `runs/residual0_64env_20261231_110923_seed1001_env64/reward_components_summary.json` & `reward_diagnostics_per_env_step.csv`

> 证据分级：**A** 离线公式/单测/逐项对拍；**B** 真实仿真观察；**C** 训练学习/奖励利用未验证；**D** 后续建议。  
> Reward v1 为冻结 Gate4.1 `reward_v1.py`（SHA `95242991…`），本阶段未修改其任何公式/权重/阈值。

## 1. 接入与输入口径（A）

- 每步在真实物理 `env.step` → `sf._measure` 后，将下列真实输入传入 `reward_v1.compute_components_v1`（CPU adapter；输出移回 device）：
  - `right_fn_n/left_fn_n`：`nxt_aug["right_fn"]/["left_fn"]`（N）；`right_load_bw_pct = 100*right_fn/weight_n`，`weight_n = sum(body_mass)*9.81 = 7.6551354N`（不是 feet-share）；env metadata 记录与 Gate4.1 默认 7.6551 相对差 4.6e-5%；
  - phase_ids：冻结 controller `out["phase_id"]`；load band/rolling/support 仅 B_hold；return 仅 A_return/center；
  - rolling10 window：每 env B_hold-only trailing 10 步 L（`roll_buf`/`roll_count`），仅完整窗口 `roll_count>=10` 启用；不 padding/wrap；
  - contact gate：`left/right_count`、`left/right_min_z_mm`（measurement m×1000）、prev counts/fn、canonical contact slot masks（`contact_slots.py`）、`enforce_slot_stability=True`；slot 无效时故意 mask 不匹配→gate=False；**从不关闭 gate**；
  - slip：真实 `lslip_mm/rslip_mm`；support COM：真实 `com_margin_left_mm`；posture：真实 `rpy_deg` 与冻结 phase refs/σ；angvel：`ang_vel_b[:, :2]`；soft_margin：`soft_margin_per_joint`；torque/sat：`actuator_max_ratio/actuator_sat99`；residual_smooth：实际 `last_residual` 与 `residual_clipped_action`；
  - terminal：`is_terminal=truncated & ~safety_terminated`；`terminal_checks_pass` 来自在线 20 项 accumulator（`terminal_checklist.py`）；return dense/bonus 另需 safe+contact gate。
- **独立逐组件日志**：`reward_diagnostics_per_env_step.csv` 每个 env/phase/step 一行（64env 主运行 49,920 行），列含 `reward_total` + 11 个 `reward_*` 分量 + 真实输入/接触/gate/terminal 状态；`metrics_step.csv` 每步汇总；`reward_components_summary.json` 分组件/分 phase 统计；episode JSON 保存每 env 组件总和。组件名：`load, peak_single, peak_roll10, support_com, posture, angvel, soft_margin, slip, torque_sat, residual_smooth, return, total`（总计12列，有限性检查全 true）。

## 2. 离线重放：集成 pipeline 输入 vs Gate4.1 旧离线结果（A）

`gate42_reward_replay.py` 将冻结 adj6 基线 trace（seeds0/1/2）与 Gate3 model10 eval rows（seeds0/1/2）按 Gate4.2 集成 pipeline 的输入/phase gating/terminal checklist/rolling window 规则重放（`weight_n=7.6551` 与 Gate4.1 对齐以便精确比较；inferred sole-ground masks，slots stable），与 Gate4.1 `gate41_offline_validation.json` 逐 seed/逐组件/逐 phase 对比：

| 数据 | seeds | Gate4.1 新 reward 各组件/phase mean 最大绝对差 | gate true / 780 | 在线 terminal checks |
|---|---:|---:|---:|---|
| 冻结 adj6 基线 | 3 | **2.19e-7** | 780 / 780 每 seed | 20/20 true（3/3） |
| Gate3 model10 rows | 3 | **3.18e-7** | 780 / 780 每 seed | 20/20 true（3/3） |

- **Phase gating 检查全 true**：baseline seed0 上 `load_phase(init/A_transfer/A_hold/center)=0`、rolling 非B_hold全0、support 非B_hold全0、return 非 return/center 全0、center return >0、B_hold peak_single 负值正常。
- **离线输入响应 checks 全 true**（同一基线段修改字段）：
  - B_hold 15% vs 12%：`load15>load12+0.5`；12% rolling mean 显著负（<15%-0.2）；
  - B_hold 右 hover z=2.5mm：gate true 数=0，新 load mean=0；
  - B_hold 右 slip 4.9mm：slip mean 比15%基线显著更负（差>0.5）；
  - B_hold COM margin0.05mm：support mean 比15%基线降低>1.0（margin信用塌缩）；
  - 末步左力0.2N：terminal pass=False，+5 bonus 被拒。
- 结论：Gate4.2 输入映射/phase gating/terminal 接线与 Gate4.1 Reward v1 数学一致；离线对比不是训练结果。

## 3. 真实仿真中的 reward（B）

### 3.1 真实 64env residual=0，780 步（`residual0_64env_20261231_110923_seed1001_env64`）
全部 11 组件 + total 全 finite（`reward_summary.all_finite=True`，`reward_components_summary.json`）：

| 组件 | mean(all env, all steps) | min | max |
|---|---:|---:|---:|
| load | 0.2018 | -3.9698 | 4.0000 |
| peak_single | -0.1764 | -8.6387 | 0.0000 |
| peak_roll10 | -0.1771 | -11.6654 | 0.0000 |
| support_com | 0.2213 | 0.0000 | 2.3475 |
| posture | -0.0355 | -0.3658 | 0.0000 |
| angvel | （见 summary） | — | — |
| soft_margin | （见 summary） | — | — |
| slip | -0.0756 | -1.2120 | -0.0004 |
| torque_sat | 0.0000 | 0.0000 | 0.0000 |
| residual_smooth | 0.0000 | 0.0000 | 0.0000 |
| return | 0.1606 | 0.0000 | 6.8246 |
| total | 0.0994 | -16.3845 | 6.8202 |

- 真实接触门控在 49,920/49,920 steps（含 4,800 B_hold steps）全 true；slot mask `L1_R1` 全稳定，0 invalid（详见接触审计）。
- 真实 phys 指标对应（每 env evaluator）：T15 mean 18.74–20.76%、peak 21.61–31.70%、rolling10 peak 19.48–24.77%、steps_gt15=75 每 env（该运行是冻结 adj6 residual=0 集成基线验证，**不是 T15 成功**，全部 env 21 checks 全 true）。
- 与 Gate4.1 离线基线新 reward 量级对照（B，非逐位对比）：离线冻结基线 B_hold old/new total 2.126→1.299（Gate4.1）；本次真实 64env 全轨迹 total mean 0.0994、load0.2018 等与 Gate4.1 离线基线全轨迹 total 0.0417/load0.1845 同量级，差异来自 seed/环境 64 env 初值分布、真实诊断与离线 replay 的 phase/weight_n 细微差及 CPU/GPU 数值；无异常值/NaN。

### 3.2 真实 1env residual=0（seed0，与冻结 trace 一致）
`residual0_1env_seed0_20261231_110836_seed0_env1`：total mean 0.02889，load 0.17607，peak_single -0.19203，peak_roll10 -0.22616，support 0.22083，posture -0.03522，angvel -0.003538，soft -0.017013，slip -0.05416，return 0.16010，torque/smooth=0；T15 mean 20.33768%（与冻结基线 seed0 20.3378% 差 1.2e-4pp，来自 weight_n 7.6551354 vs 7.6551）；21 checks 全 true。

### 3.3 真实确定性非零 residual 响应（B；非合成替代）

`nonzero_1env_seed0_20261231_111232_seed0_env1`（1env seed0，完整780步，真实 MuJoCo）：
- 确定性 residual 模式：`u_t` 在 `left_hip_roll/head_yaw/right_hip_roll/right_hip_pitch/right_knee/right_ankle` 上正弦/余弦（周期120/180步），`max|u|=0.12`，**每一步均非零**（最小每步 max|u|=0.02997），`|Δq|max=0.0012rad`；`residual_clipped_action` 与 residual0 差 max0.12。
- 真实物理/控制响应（vs 同 seed residual=0 1env，全部来自 env.step/measure，无手工伪造观测）：qpos maxdiff0.00804（rmse4.16e-4）、qvel max0.293、raw_action max0.0131、q_des_base max0.00479、left_fn max1.317N、right_fn max1.026N、com max4.03e-4m、rpy max0.1748°、soft min margin max0.00174rad、torque ratio max0.00771。
- Reward 组件真实响应（mean all steps，residual0→nonzero；11/12组件变化；torque_sat 仍为0）：
  - total 0.02889→-0.00976（Δ-0.03865）；
  - load 0.17607→0.16223（Δ-0.01384）；peak_single -0.19203→-0.19746（-0.00543）；peak_roll10 -0.22616→-0.24551（-0.01935）；
  - support 0.22083→0.22055（-0.00028）；posture -0.03522→-0.03532（-0.000105）；angvel -0.003538→-0.003515（+0.000023）；soft -0.017013→-0.017273（-0.000260）；slip -0.054155→-0.053624（+0.000532）；residual_smooth 0→极小负值（受确定性非零 u 变化影响）；return 0.16010→0.16016（+0.000060）。
- 该真实非零运行仍完整780步、原始21 checks 21/21 true、在线20项与 evaluator 无误配、接触槽 780/780 L1_R1 稳定、0 invalid；证明 reward 对真实输入变化/接触/物理响应且 gate 未被关闭。`input_response_checks` 全 true。

## 4. 与旧 Gate2/3 reward 对比（B，离线沿用 Gate4.1 + 真实集成）

- Gate4.1 离线表已证明旧 reward 问题：旧 load 在 L≤15 饱和4无下界；旧 rolling soft12 使 constant15 组合3.82 < L≤12 的4.00；旧 slip 4.3→4.9边际-0.110；旧非B_hold support恒+2；旧 posture 非B_hold幅值大；旧 terminal简化漏末步力/全轨迹/COM mean。新 Reward v1 按原设计修正，本阶段集成重放所有组件/phase 与 Gate4.1 一致（max diff 2–3e-7），真实仿真中逐项日志全部 finite 且旧实现完全未被调用。旧/new 的完整离线数值对照见 `GATE41_OFFLINE_REWARD_VALIDATION.md` 与 `analysis/gate42_reward_replay_offline.json`。
- 局限（C）：真实 residual=0 集成运行不是训练，不能判断新 reward 的梯度/学习效果；非零接口测试只验证真实输入→输出响应，不是策略优化；旧/新 reward 量级差异（例如真实64env total mean0.099）仍需训练验证稳定性；CPU adapter 与 GPU 数值一致性目前以 CPU 计算为准（冻结 reward_v1 CPU 数学）；训练集成时保持相同输入口径。
