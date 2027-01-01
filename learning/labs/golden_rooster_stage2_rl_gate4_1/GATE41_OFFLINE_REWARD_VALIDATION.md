# GATE41_OFFLINE_REWARD_VALIDATION

日期：2026-12-30  
Gate：Gate 4.1（离线 reward 验证；**仅读取既有 Gate1/3/4 证据/日志/checkpoint/eval rows 与冻结 adj6 trace；未启动任何训练或仿真进程**）  
脚本：`gate41_offline_validation.py`  
结果：`analysis/gate41_offline_validation.json`、`analysis/gate41_load_candidates.csv`、`analysis/gate41_rolling_peak_table.csv`、`analysis/gate41_slip_table.csv`、`analysis/gate41_synthetic_cases.csv`  
图：`analysis/figures/gate41_load_candidates.png`、`analysis/figures/gate41_slip_barrier.png`

> 证据分级：**A** 已由单元测试/离线脚本计算证明；**B** 现有数据/合成案例离线观察（不含新动力学仿真）；**C** 未经训练验证假设；**D** 建议参数。  
> 所有合成案例均为对冻结 adj6 seed0 trace 的离线字段复制/修改（不推进物理、不调用 env/controller.step），仅用于检验公式方向/门控/门限；不能当作训练或真实动力学结果。

## 1. 输入证据与限制（A）

- 冻结 adj6 基线：`learning/labs/golden_rooster_stage2_rl/runs/original_seed{0,1,2}/trace.pkl`（780 steps）+ `golden_rooster_stage2_lm1b/runs/repro_nominal_seed{0,1,2}/metrics.csv`（slip）+ summary initial COM；只读。
- Gate3 smoke model_10：`runs/smoke_gate3_64env_10it_seed1001_20261230_223734` 的 `runs/eval/..._seed{0,1,2}/rows.csv`（780 steps）；只读。
- 离线限制：
  1. 既有 baseline trace / eval rows **没有接触槽 bitmask**；离线 replay 调用 `contact_quality_gate(..., enforce_slot_stability=False)` 并在 JSON 标记 `slot_stability_checked=False`（基线/model10 75/75 B_hold gate true 是在此显式关闭槽检查条件下得到；并非声称槽检查已通过）。槽切换门控由单元测试覆盖。
  2. model10 eval rows 无 `angvel`、无 `residual_u` 历史、soft margin 只有标量 `soft_min_rad`；离线使用 angvel=0、residual=0、soft scalar 重复 14 维 proxy，均标记为 proxy，不用于验收；基线 trace 有完整 angvel/per-joint soft。
  3. 离线 old reward 比较（含合成案例）使用旧 Gate2 公式且 safe_mask=true，以展示旧 **reward 公式激励方向**；真实 env 对接触丢失/reimpact 还会 safety terminate 并置 safe_mask=false（见案例 8 说明）。合成案例 11 的末步力阈值不是旧 termination 条件，因此其旧 reward 漏洞在真实 env 中同样存在。
  4. 所有新 reward 参数仍是 D 初始候选，不是训练验证结论；本文件不改变原21 checks/安全阈值/evaluator。

## 2. Load band 候选表与图（A/B）

![T15 load band candidates](analysis/figures/gate41_load_candidates.png)

| L (%) | 旧 load | 候选 A 分段线性 | 候选 B 平滑二次 | A 右斜率 | A 左斜率 | B 中心斜率 |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 4.000 | 2.000 | 0.800 | 0.500 | 0.500 | 1.600 |
| 12 | 4.000 | 3.000 | 3.200 | 0.500 | 0.500 | 0.800 |
| 13 | 4.000 | 3.500 | 3.800 | 0.500 | 0.500 | 0.400 |
| 14 | 4.000 | 4.000 | 4.000 | 0.000 | 0.500 | 0.005 |
| 15 | 4.000 | 4.000 | 4.000 | 0.000 | 0.000 | 0.000 |
| 16 | 3.600 | 4.000 | 4.000 | -0.500 | 0.000 | -0.005 |
| 17 | 3.200 | 3.500 | 3.800 | -0.500 | -0.500 | -0.400 |
| 18 | 2.800 | 3.000 | 3.200 | -0.500 | -0.500 | -0.800 |
| 20 | 2.000 | 2.000 | 0.800 | -0.500 | -0.500 | -1.600 |
| 25 | 0.000 | -0.500 | -12.200 | -0.500 | -0.500 | -3.600 |

- 旧 reward 在 L≤15 全部 4.0（无下界梯度）；A 在 10/12/13 分别 2.0/3.0/3.5、14–16 4.0、18 3.0、25 -0.5；B 在边界梯度趋0，25 达 -12.2。
- 选择 A 的原因/风险见 `GATE41_REWARD_DESIGN.md` §2。

## 3. Rolling10 与 single-step peak 对照（A/B）

| L (%) | 旧 load | 旧 roll10 | 旧 load+roll | 新 load | 新 roll10 | 新 load+roll | peak 旧/新 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 4.0 | 0.000 | 4.000 | 2.0 | -2.000 | 0.000 | 0/0 |
| 12 | 4.0 | 0.000 | 4.000 | 3.0 | -0.500 | 2.500 | 0/0 |
| 13 | 4.0 | -0.020 | 3.980 | 3.5 | -0.125 | 3.375 | 0/0 |
| 14 | 4.0 | -0.080 | 3.920 | 4.0 | 0.000 | 4.000 | 0/0 |
| 15 | 4.0 | -0.180 | 3.820 | 4.0 | 0.000 | 4.000 | 0/0 |
| 16 | 3.6 | -0.320 | 3.280 | 4.0 | 0.000 | 4.000 | 0/0 |
| 17 | 3.2 | -0.500 | 2.700 | 3.5 | -0.125 | 3.375 | 0/0 |
| 18 | 2.8 | -0.720 | 2.080 | 3.0 | -0.500 | 2.500 | 0/0 |
| 20 | 2.0 | -1.280 | 0.720 | 2.0 | -2.000 | 0.000 | -0.16/-0.16 |
| 25 | 0.0 | -3.380 | -3.380 | -0.5 | -10.125 | -10.625 | -1.96/-1.96 |

- 旧 L≤12 组合 4.00 > L15 3.82，存在 reward/T15 目标反转；新 L14/15/16 均 4.00，L12 2.50、L18 2.50，方向与 T15 band 一致。
- 单步 peak 保留 soft18/scale5/weight1；梯度 L18→0、20 -0.16（-0.16/pp）、22 -0.64（-0.32/pp）、25 -1.96（-0.56/pp）；作为 T15 peak<20 的软余量，不是硬门控。

## 4. Slip soft barrier old/new 表与图（A/B）

![Slip soft barrier](analysis/figures/gate41_slip_barrier.png)

| Slip (mm，右足，左=0) | 旧 penalty | 新 penalty | 新-旧 |
|---:|---:|---:|---:|
| 0.0 | 0.0000 | 0.0000 | 0.0000 |
| 1.0 | -0.0200 | -0.0060 | +0.0140 |
| 2.0 | -0.0800 | -0.0240 | +0.0560 |
| 3.0 | -0.1800 | -0.0540 | +0.1260 |
| 3.75 | -0.2812 | -0.0844 | +0.1969 |
| 4.0 | -0.3200 | -0.1120 | +0.2080 |
| 4.3 | -0.3698 | -0.2813 | +0.0885 |
| 4.5 | -0.4050 | -0.5535 | -0.1485 |
| 4.7 | -0.4418 | -1.0105 | -0.5687 |
| 4.9 | -0.4802 | -1.7014 | -1.2212 |
| 5.0 | -0.5000 | -2.1500 | -1.6500 |
| 5.2 | -0.5408 | -3.2840 | -2.7432 |

- 4.3→4.9mm：旧变化 -0.1104，新变化 -1.4201（约13×）；1pp load band 最大单步奖励增量为 0.5，因此近边界单步滑移代价不会被 1pp 负载改善轻易抵消。
- 1–3mm 小滑移新惩罚 -0.006~-0.054 < 旧 -0.02~-0.18（温和）；4.5mm 后新惩罚超过旧并陡增；官方 5mm termination/check 完全未改。

## 5. 既有证据离线重放：old vs new（B；不是训练/验收结论）

### 5.1 冻结 adj6 基线（3 seeds 均值 of seed means；完整 fields）

| 组件 | all old | all new | all Δ | B_hold old | B_hold new | B_hold Δ |
|---|---:|---:|---:|---:|---:|---:|
| load | 0.5904 | 0.1845 | -0.4059 | 1.9347 | 1.9184 | -0.0163 |
| peak_single | -0.1854 | -0.1854 | 0.0000 | -0.4577 | -0.4577 | 0.0000 |
| peak_roll10 | -0.1158 | -0.2066 | -0.0908 | -1.2040 | -2.1483 | -0.9443 |
| support_com | 2.0287 | 0.2210 | -1.8077 | 2.2983 | 2.2983 | 0.0000 |
| posture | -0.1722 | -0.0347 | +0.1375 | -0.0030 | -0.0030 | 0.0000 |
| angvel | -0.0034 | -0.0034 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| soft_margin | -0.0155 | -0.0155 | 0.0000 | -0.0504 | -0.0504 | 0.0000 |
| slip | -0.1205 | -0.0783 | +0.0422 | -0.3919 | -0.2586 | +0.1332 |
| torque_sat | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| residual_smooth | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| return | 0.1602 | 0.1602 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **total** | **2.1664** | **0.0417** | **-2.1247** | **2.1260** | **1.2985** | **-0.8274** |

- 基线 3 seeds 均 75/75 B_hold gate=true（`enforce_slot_stability=False`）且新 terminal checks pass=True（无 failed）；old/new return max 一致（seed0 6.779、seed1 6.818、seed2 6.774），因为基线通过完整 checklist。
- 全轨迹 total 降低约2.12主要来自：非B_hold support 常数 +2 消除（-1.808）、load band 对高负载/低负载重估（-0.406）、rolling 尺度变化（-0.091）、posture 降权（+0.138）、slip 在基线4.3–4.6区间略轻（+0.042）。B_hold total 2.126→1.299 主要因 rolling 新带对~20%负载更强（-0.944）；load 变化小（-0.016）。
- 这是公式差异的 B 观察，不是“新 reward 更好”的训练结论。

### 5.2 Gate3 smoke model_10 eval rows（3 seeds 均值；proxy 限制）

| 组件 | B_hold old | B_hold new | B_hold Δ |
|---|---:|---:|---:|
| load | 1.9964 | 1.9942 | -0.0022 |
| peak_single | -0.3975 | -0.3975 | 0.0000 |
| peak_roll10 | -1.1649 | -2.0068 | -0.8419 |
| support_com | 2.2998 | 2.2998 | 0.0000 |
| posture | -0.0049 | -0.0049 | 0.0000 |
| soft_margin (proxy scalar repeated) | -0.6031 | -0.6031 | 0.0000 |
| slip | -0.3883 | -0.2514 | +0.1369 |
| angvel (eval rows lack -> zero proxy) | 0.0000 | 0.0000 | 0.0000 |
| torque_sat | 0.0000 | 0.0000 | 0.0000 |
| residual_smooth (no u -> zero) | 0.0000 | 0.0000 | 0.0000 |
| return | 0.0000 | 0.0000 | 0.0000 |
| **total** | **1.7375** | **1.0303** | **-0.7072** |

- 模型10 B_hold 75/75 gate true（槽检查关闭）、新 terminal checks pass=True（3 seeds）；old/new return max seed0 6.790、seed1 6.822、seed2 6.781 一致。
- 注意：本表旧 reward 也计入 soft scalar proxy -0.603，故绝对 total 低于 Gate4 审计未计 proxy 的 2.341；旧/新差 Δ 分母一致，且软 margin proxy 对 old/new 相同。model10 是 10-iter smoke 检查点，不构成 T15 或训练效果证据。

## 6. 12 个合成边界案例（A：脚本/测试；B：数值观察）

### 6.1 方法

从冻结 adj6 seed0 完整 780 步序列克隆（9 phases：init25/A_transfer100/A_hold15/B_transfer150/B_hold75/B_return200/A_hold2 15/A_return150/center50），仅修改指定字段；使用 `new_components(..., enforce_slot_stability=True, use_inferred_slot_masks=True)` 与旧 Gate2 公式（safe_mask全员True以比较 reward 公式）；每个案例输出全部 11 组件、total、old total、差值、预期/原因；结果表见 `analysis/gate41_synthetic_cases.csv` / JSON。

### 6.2 逐案例结果（B_hold 75 步均值；旧/新 total 也为 B_hold 均值）

说明：`support/posture/return`等为全轨迹均值时见 6.3 说明；本表 B_hold 内 return=0（return只在A_return/center），旧/新 return 全轨迹均值见 6.3/末尾附注。

| # | 案例 | load | roll10 | peak | support | posture | slip | total 新 B | total 旧 B | Δ新-旧 B | 符合预期/原因 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 持续15% | 4.000 | 0.000 | 0.000 | 2.341 | -0.001 | -0.175 | 6.111 | 5.754 | +0.357 | 是：gate 全真，band 满额 4，rolling带内0；旧 rolling 在15仍扣 -0.158，新/旧总差主要来自 rolling/slip |
| 2 | 持续12% | 3.000 | -0.440 | 0.000 | 2.369 | -0.001 | -0.175 | 4.698 | 5.940 | -1.242 | 是：load=3<4、rolling<0（持续低负载扣分）；旧 load饱和4、rolling0，旧总反而高于15% |
| 3 | 持续18% | 3.000 | -0.440 | 0.000 | 2.316 | -0.001 | -0.175 | 4.645 | 4.053 | +0.592 | 是：load=3、rolling<0、peak=0(18≤18)；新总<15%案例；旧 load2.8/roll-.72 更低，新负载惩罚较温和但方向正 |
| 4 | mean15+单步25%峰 | 3.940 | 0.000 | -0.026 | 2.342 | -0.001 | -0.175 | 6.025 | 5.670 | +0.354 | 是：mean15、rolling最大15.878<16故rolling=0掩盖峰；peak项在峰步-1.96（B均值-0.026），单步peak捕获 |
| 5 | mean15 rolling持续低 | 3.300 | -0.206 | 0.000 | 2.342 | -0.001 | -0.175 | 5.205 | 5.174 | +0.031 | 是：30步12%+45步17%；mean15；rolling min-0.5/均值-0.206 捕获早段持续低；peak=0(17<18)；新总<15%案例 |
| 6 | 改善15%+右滑4.9mm | 4.000 | 0.000 | 0.000 | 2.341 | -0.001 | **-1.712** | 4.574 | 5.614 | -1.041 | 是：新滑移 penalty 显著（4.3→4.9边际-1.420>1pp负载最大增益0.5）；旧4.9仅-0.48；新总低于旧 |
| 7 | 15%+右hover2.5mm | **0.000** | 0.000 | 0.000 | **0.000** | -0.001 | -0.175 | -0.231 | 5.754 | -5.985 | 是：右z>2mm gate false；新正 load/support=0（旧load仍4）；不能靠hover拿卸载奖励 |
| 8 | 15%+右接触丢失 | **0.000** | 0.000 | 0.000 | **0.000** | -0.001 | -0.175 | -0.231 | 5.754 | -5.985 | 是：右cnt=0 gate false；新正项0；旧公式load4（真实env亦会安全终止）；新terminal checks因whole contact loss失败拒绝+5 |
| 9 | 15%+COM margin0.05mm | 4.000 | 0.000 | 0.000 | **0.441** | -0.001 | -0.175 | 4.211 | 3.854 | +0.357 | 是：support 2.341→0.441（margin clip接近0，left-share保留约0.44）；不放宽COM阈值；新terminal checks因hold COM margin min/mean失败拒bonus |
| 10 | 非B_hold姿态大幅失配但load未改善 | 1.831 | -2.352 | -0.549 | 2.297 | -0.001 | -0.175 | 0.996 | 1.921 | -0.925 | 是：B_hold load保持基线~20.34% reward1.831<4；全轨迹 posture 新-0.779 vs 旧-3.775（早段惩罚不再主导）；total新<旧因rolling/旧support等；姿态无正奖励 |
| 11 | 不安全return（末步左力0.30N<0.3828N，cnt>0） | 1.831 | -2.352 | -0.549 | 2.297 | -0.001 | -0.175 | 0.996 | 1.921 | -0.925 | 是：旧 return max6.779（含+5），新 return max1.899（bonus拒绝，failed=`both_feet_contact_force_final`）；新terminal checks fail |
| 12 | 全部合理 | 4.000 | 0.000 | 0.000 | 2.341 | -0.001 | -0.047 | 6.240 | 5.976 | +0.264 | 是：load4、rolling0、peak0、support2.341、slip轻；gate 75/75、terminal checks pass=True、高total |

- **全部12案例 expected_ok=True**（脚本输出 `all_12_cases_expected_ok=True`）；交叉检查：案例2/3/5 B_hold total 均低于案例1（`case2_total_bhold_lt_case1=True`、`case3...=True`、`case5...=True`；`all_cross_checks_ok=True`）。
- 旧/新 B_hold Δ 全表也列于 JSON（包括 all-phase total 与差值）；案例1/4/12新总高于旧是因为旧 rolling 对15%仍扣分、旧 slip 权重较大，而案例2/3新总更低符合 band 设计；案例7/8差异 -5.985 是 gate 归零 load/support；案例11旧return含+5。
- 关键预期解释：案例4说明**仅靠 rolling/mean 会掩盖单步尖峰**，因此必须保留 single-step peak + 独立 evaluator；案例5说明新 rolling 对持续低负载敏感；案例6说明近5mm滑移代价不再可被1pp负载改善轻易抵消；案例7/8验证不能靠 hover/接触丢失拿正向卸载奖励；案例9证明 COM margin 不宽松；案例11证明旧终末bonus可奖励不安全末步而被新清单拒绝。

### 6.3 其余组件与 return/terminal 值（B；全部12案例）

- B_hold 内 `angvel≈0.0000`、`soft_margin=-0.0540`、`torque_sat=0.0000`、`residual_smooth=0.0000`、`return=0.0000`（模板基线这些字段不变；soft B_hold -0.054 来自基线关节余量）；全轨迹 all mean：`angvel=-0.0035`、`soft_margin=-0.0170`、`torque_sat=0.0000`、`residual_smooth=0.0000`。
- all mean `return`：案例1/2/3/4/5/6/7/10/12 = 0.1601（含末步 terminal +5 分摊）；案例8/9/11 = 0.1537（新 terminal checklist 失败拒绝+5，保留 dense return）；案例8 old return all mean 0.1601（旧简化未检查 whole contact loss）、案例9/11 old也为0.1601；案例11 old return max 6.779 vs new max1.899（B_hold表未含return，差异在全轨迹末步）。
- 全部11组件、old/new all+B_hold 完整数值在 `analysis/gate41_offline_validation.json` 的 `synthetic_12_cases[*].new_components_mean_all / new_components_mean_b_hold / old_components_mean_all / old_components_mean_b_hold`。

## 7. A/B/C/D 结论

- **A（已验证事实）**：离线脚本纯 CPU 只读现有证据，无新模拟/训练；候选公式表、rolling/peak 表、slip 表、baseline/model10 重放、12 合成案例结果全部生成并通过 `tests/test_offline_validation.py`（4 tests）；12/12满足预期，交叉检查通过；图表文件存在。
- **B（离线观察）**：旧 load 平台/rolling 冲突/slip 弱惩罚在数值上量化；新 reward 在 12 案例上方向/门控/尺度符合设计；基线/模型10 B_hold gate 75/75（槽检查关闭）且新 terminal checklist 通过；model10 proxy 限制明确。
- **C（未训练验证）**：这些离线 replay 不能预测 PPO 是否学会 T15、是否能保持 21 checks、是否因新 band/rolling/slip/contact gate 出现探索困难或 reward hacking；需未来批准的真实受控训练 + 独立3-seed evaluator 验证。
- **D（未批准）**：新 reward v1 及参数仅为候选；不启动训练/仿真/64env smoke/真机；运行任何训练前需集成槽 mask/terminal 累加器/telemetry 并另行批准。
