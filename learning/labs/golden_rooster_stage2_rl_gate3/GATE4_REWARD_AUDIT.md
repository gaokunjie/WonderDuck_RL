# GATE4_REWARD_AUDIT

日期：2026-12-30  
Gate：Gate 4（T15 训练协议审计；**仅离线审计，未启动任何训练或仿真进程**）  
项目目录：`learning/labs/golden_rooster_stage2_rl_gate3/`  
审计工具：`gate4_reward_audit.py`、`gate4_log_audit.py`  
数据：`analysis/gate4_reward_analysis.json`、`analysis/gate4_log_audit.json`

## 0. 证据分级约定

- **A 已被测试/代码/现有日志证明的事实**
- **B 从现有数据（smoke logs、smoke evaluator rows、冻结 adj6 基线 trace/CSV、checkpoint）得到的观察**
- **C 尚未验证的训练假设**
- **D 建议采用但尚未批准的配置/改动**

## 1. Reward 现状审计（A：已验证事实）

Gate3 训练环境逐项调用 Gate2 `rewards.py` 的独立组件；以下公式、权重、输入和门控已由 Gate2 单元测试（30/30 PASS）与 Gate3 env 代码核实：

| 组件 | 公式/相位门控 | 初稿权重 | 输入/来源 | 范围/数值 |
|---|---|---|---:|---|---|
| `load` | `4.0 * phase_weight * clamp((25-L)/10,-1,1) * safe_mask`；`L=100*right_fn/weight_n`；phase权重 B_hold1.0, B_transfer0.25, B_return0.5，其他0 | 4.0 | 每步实际右足法向力 `right_fn`（W=7.6551N），phase_ids，safe_mask | L=0→+4；L≤15→+4饱和；L=20→+2；L=25→0；L=30→-2（phase_weight1） |
| `peak_single` | `-1.0 * phase_weight * relu(L-18)^2/5^2`（未乘safe_mask） | 1.0 | 每步右足力/phase | L≤18→0；20→-0.16；22→-0.64；25→-1.96 |
| `peak_roll10` | `-0.5 * phase_weight * relu(mean10-12)^2/5^2`；env仅B_hold且完整10步窗口mask；不足10步不惩罚、不padding | 0.5 | B_hold-only trailing 10步L窗口 | L=14→-0.08；15→-0.18；16→-0.32；20→-1.28（phase_weight1） |
| `support_com` | `safe_mask*(0.5*support_term+2.0*clip(margin/1mm,-1,1))`；B_hold用左足支撑margin+left_share，其他phase用双足静态HOME hull margin | 0.5/2.0 | 实际COM、静态左足/双足support polygon | 双足margin>=1mm时反复饱和至 **+2.0常量**；B_hold约+2.17~+2.35 |
| `posture` | `-0.5 * phase_weight *((roll-ref_roll)/5°)^2+((pitch-ref_pitch)/3°)^2) * safe_mask`；B_hold参考(-25.11°,3.28°)；A_return/center权重0 | 0.5 | 实际roll/pitch、phase参考表（基线phase均值为初稿参考） | B_hold匹配时≈0；错配(0,0)约-13.2；A/B_transfer可大负值 |
| `angvel` | `-0.15 * ||ang_vel_xy||^2/(1rad/s)^2 * safe_mask` | 0.15 | 实际IMU/body角速度xy | 小尺度；[1,0.5]≈-0.1875 |
| `soft_margin` | `-1.0 * mean_j(relu(0.06-m_j)^2)/0.03^2` | 1.0 | 实际per-joint soft margin | 全关节0.035时约-0.694；基线/模型10因多数关节余量大实际均值约-0.05/-0.009 |
| `slip` | `-0.3*(lslip/5)^2 -0.5*(rslip/5)^2` | 0.3/0.5 | 实际足site相对episode初始xy位移 | 0→0；L2/R2→-0.128；L4/R4.5→-0.597；基线B_hold约-0.39 |
| `torque_sat` | `-0.3*relu(ratio-0.25)^2/0.05^2 -0.1*sat99` | 0.3/0.1 | 实际最大力矩比/99%饱和计数 | 基线/smoke常为0 |
| `residual_smooth` | `-0.10*mean((u_t-u_{t-1})^2)` | 0.10 | 实际执行clipped residual u变化 | 基线0；smoke约-0.018 |
| `return` | 仅A_return/center，双接触且safe；`2.0*phaseweight*exp(-dxy^2/(2*4mm^2))*exp(-ang^2/(2*1.5deg^2))`；terminal bonus5仅terminal且简化checks通过 | 2.0/5.0 | 实际COM相对HOME、roll/pitch、contacts、safe | B_hold=0；基线all mean+0.160；max约6.82含terminal bonus |
| 合计 | `aggregate_reward_components`逐项求和并保留日志 | — | — | 见第3节 |

- 正式负载口径为 `right_load_BW_pct=100*right_fn/weight_n`；`right_share_feet_pct`仅辅助，不进入reward load项；Gate2 evaluator保留旧 `hold_right_load_lt_50pct_bw` feet-share实现不变，并另列正式指标（A，Gate2/3测试与源码）。
- 原安全终止阈值与21 checks未被reward代码修改（A，Gate1/2/3 manifest SHA校验）。

## 2. 奖励项相互一致性与漏洞审计（A/B）

### 2.1 四项负载/峰值指标是否一致（A公式+B数值+结论）

| 现象 | 证据/数值 | 判断 |
|---|---|---|
| `load` 在 L≤15 平坦 | 网格：L0/5/10/12/14/15 全部 +4.0；16→+3.6；18→+2.8；20→+2.0；25→0 | 只奖励“降低到≤15”，无T15下限14%约束，低至0%也拿满额；T15门控要求均值14–16，reward可能把策略推到<14%而失败 |
| `peak_single` soft=18，T15要求peak<20 | L20→-0.16；22→-0.64；25→-1.96；18以下0 | 方向一致（20%产负惩罚留2pp余量），但**非硬约束**；没有在20%处终止/归零；靠evaluator gate判定 |
| `peak_roll10` soft=12 与T15均值15冲突 | constant14→-0.08；15→-0.18；16→-0.32；≤12→0。组合 load+peak+roll：L≤12=**4.0**；L14=3.92；L15=**3.82**；L16=3.28 | **不一致**：T15目标mean15时roll项持续扣分，而L≤12拿更高reward；当前reward偏好低于T15带的负载，可能与T15 14–16%门控冲突。另env只对B_hold且前9个B_hold步无rolling penalty |
| `steps_gt15` 无直接reward项 | env只记录 `steps_gt15_count`；reward网格 `steps_gt15_direct_penalty=0` 恒成立 | T15均值15本身必然有大量>15%步；步骤>15并非T15正式目标（是T10门控），不应在T15直接惩罚；但也不能靠reward保证steps_gt15=0；仅作诊断/后续阶段目标 |
| phase权重 | load/peak B_transfer0.25、B_hold1、B_return0.5；A_hold2/A_return0 | 训练reward在B_transfer/B_return也塑形，但T15评估只计B_hold；存在phase投机/跨阶段权衡空间，需监控全轨迹21 checks |

### 2.2 潜在奖励漏洞/利用通道（A代码事实 + B定量观察；C是否被利用尚待训练验证）

1. **过度卸载（over-unload）**：`load`在≤15%饱和且无下界罚；右足几乎不受力但`cnt>0`仍拿满额，不需要保持T15 14–16%带；虽然T15 evaluator会因<14%判失败，但训练reward没有防止。**B**：smoke 10 iter尚未B_hold，不能观察；基线/模型10 B_hold mean19.2–20.9%仍高于15。**D建议**：T15专用band reward（14–16带内满额，带外双侧惩罚），见第4节。
2. **滑移与卸载的边际权衡**：右足slip penalty在4.3→4.9mm仅变化约 **-0.110**；而B_hold load从20%→19%在load reward上收益约 **+0.4**（phase1）；奖励相对更鼓励牺牲滑移余量换卸载。基线右滑移已4.31–4.67mm接近5mm门控，风险真实。**D建议**：T15 reward版提高滑移权重/在4mm以上加软barrier，评估不变严格≤5mm，不能放宽滑移阈值。
3. **hover/接触异常无显式reward gate**：safe_mask由安全终止得出，安全终止在右/左cnt≤0才丢接触；`right_z>2mm` hover、接触槽/geom变化、altered contact quality没有reward/termination直接惩罚，evaluator单独记录 hover/contact loss；存在靠轻/异常接触拿load reward的通道。**D建议**：正load reward增加右/左实际接触、hover(z≤2mm)、无reimpact门控；训练侧可选更严格hover终止需单独审计批准，不能改原21 checks。
4. **姿态/支撑项尺度不平衡**：**B** smoke迭代均值 `reward_posture_mean=-0.482`（range-1.435..0），幅值大于 `reward_load_mean=0.251`（range-0.037..0.853）；`reward_support_com_mean`恒 **+2.0**（240步全部），因非B_hold双足margin>=1mm反复饱和，是常数偏移；基线B_hold posture≈-0.003很小（B_hold参考贴合基线），但A/B_transfer阶段posture惩罚可能主导早期梯度。**D建议**：非B_hold支撑项避免饱和常数/按冲突调整，posture参考/权重复核，T15版本重新标定测试。
5. **静态support polygon**：support_com和官方左足margin使用HOME静态足底polymer（Gate1/2冻结实现）；移动/滑移脚不改变静态polygon reward，与真实动态支撑可能偏离；evaluator与官方checks用同一冻结定义，因此奖励漏洞更多是物理泛化风险而非评测作弊；需评估足底site/滑移/接触日志。
6. **terminal bonus简化**：`return`的`terminal_checks_pass`用简化末步返回/安全条件，不是完整原始21 checks；可能hold COM margin均值<1mm等full-trajectory check失败而仍得+5终末bonus；量级相对总reward小（baseline return total mean0.16、最大6.82含bonus），evaluator会抓；**D建议**：T15训练不把简化terminal reward作为验收，或改用完整返回checks（不改原checheck阈值/实现，仅用于训练reward），并保留独立评估。
7. **瞬时力噪声**：load/peak用原始每步`right_fn`，未做时间滤波；residual_smooth惩罚仅-0.018均值、对动作/力影响小；接触力短时脉冲可能改变步奖励，虽有rolling penalty/peak/evaluator门控，仍需T15多seed/rollout日志监控；**D建议**：日志继续记录每步左右力/接触槽，评估单步&rolling峰值，不用均值掩盖。

### 2.3 现有 smoke/evaluator 数值尺度（B）

**Smoke训练日志（10 iter/240 step，64 env均值）**：

| 指标 | 迭代均值±std | 观测范围 | 备注 |
|---|---:|---|---|
| `reward_total_mean` | 1.662±0.700 | 0.534–2.719 | 240步未到B_hold |
| `reward_load_mean` | 0.251±0.349 | -0.037–0.853 | A/init/B_transfer混合；无B_hold |
| `reward_peak_single_mean` | -0.0605±0.130 | -0.426–0 | 早期load高时minor |
| `reward_peak_roll10_mean` | 0 | 0 | 未到B_hold/无完整窗口 |
| `reward_support_com_mean` | **2.0±0** | 2.0–2.0 | 常数偏移（双足margin饱和） |
| `reward_posture_mean` | **-0.482±0.486** | -1.435–0 | 幅值最大项之一；A照参考失配 |
| `reward_angvel_mean` | -0.0065±0.0084 | -0.0245–0.0001 | 小 |
| `reward_soft_margin_mean` | -0.0090±0.0090 | -0.021–0 | 小 |
| `reward_slip_mean` | -0.0128±0.0199 | -0.072–-0.003 | 小；但随slip累积增长 |
| `reward_torque_sat_mean` | 0 | 0 | baseline tq低 |
| `reward_residual_smooth_mean` | -0.0183±0.0003 | -0.0186–-0.0175 | residual u连续较平 |
| `reward_return_mean` | 0 | 0 | 未到A_return/center |

**冻结adj6基线 vs smoke model10评估轨迹（3 seeds完整780步；离线重算reward components）**：

| 组件 | 基线 all mean/min/max | 基线 B_hold mean | model10 all mean/min/max | model10 B_hold mean |
|---|---:|---:|---:|---:|
| load | 0.590 / -2.741 / 3.412 | 1.935 | 0.591 / -1.854 / 3.831 | 1.996 |
| peak_single | -0.185 / -7.675 / 0 | -0.458 | -0.185 / -5.296 / 0 | -0.398 |
| peak_roll10 | -0.116 / -3.403 / 0 | -1.204 | -0.112 / -2.637 / 0 | -1.165 |
| support_com | 2.029 / 2.000 / 2.341 | 2.298 | 2.029 / 2.000 / 2.350 | 2.300 |
| posture | -0.172 / -1.726 / 0 | -0.003 | -0.173 / -1.727 / 0 | -0.005 |
| angvel | -0.0034 / -0.194 / 0 | ≈0 | 不完整（eval rows无angvel） | — |
| soft_margin | -0.0155 / -0.0554 / 0 | -0.050 | proxy（scalar min重复） | — |
| slip | -0.121 / -0.479 / -0.002 | -0.392 | -0.120 / -0.475 / -0.002 | -0.388 |
| torque_sat | 0 | 0 | 0 | 0 |
| residual_smooth | 0 | 0 | 不完整（eval rows无u） | — |
| return | 0.160 / 0 / 6.818 | 0 | 0.161 / 0 / 6.822 | 0 |
| total | 2.166 / -11.577 / 8.805 | 2.126 | 2.191 / -6.405 / 8.810 | 2.341 |

- 基线 B_hold reward中 `load` +1.935 与 `peak_roll10` -1.204、`support_com` +2.298、`slip` -0.392 同量级；`peak_single` -0.458；总B_hold约2.13。model10与基线接近（总2.34），与其T15 mean19.2–20.9%基本仍在基线附近一致；**不能**把10iter smoke数值变化当作学习结论（B/C）。
- `soft_margin`/`angvel` proxy限制：smoke evaluator rows不含per-joint soft matrix/angvel/residual u；已用smoke日志和baseline完整trace互补；T15训练日志应直接记录所有组件（已有）。

## 3. A/B/C/D 总结

- **A（已证明事实）**：
  - 组件公式/权重/输入/门控与上表一致；30/30 Reward单元测试通过；Gate3 env逐组件记录、日志完整记录组件均值，evaluator字段覆盖所有要求指标（`gate4_log_audit.py`：step/eval required全通过）。
  - 原安全终止阈值、原始21 checks、Gate1/2/3证据SHA未被修改；T15评估仍可调用原21 checks。
- **B（当前数据观察）**：
  - 当前load reward在≤15%饱和；rolling10 soft12使T15目标15%的组合reward低于L≤12%；无steps_gt15直接reward；T15峰值soft18与T15<20一致但非硬门控；存在过度卸载、滑移权衡、hover/接触异常、posture/support常数尺度、terminal简化等通道（量化见第2节）。
  - smoke阶段posture惩罚均值-0.482大于load0.251，support_com恒+2；smoke未到B_hold/T15，训练数据不能验证卸载学习；基线/model10 B_hold各组件量级相近。
- **C（未验证训练假设）**：
  - 策略是否真的利用上述漏洞、哪些reward权重能稳定降低T15 mean且不破坏安全/21 checks、提高slip权重/加入hover gate是否改善或阻碍学习、band reward能否让三个eval seed均进14–16%、固定lr/分段预算是否足够——都**未经训练验证**，不可当作结论。
- **D（建议采用但未批准）**：
  1. 在T15正式训练前实现**新版本T15 reward v1（独立配置，不改Gate2/3冻结文件）**：load改为针对14–16%band的带奖励（如带内满额/带外双侧惩罚或平滑目标15并惩罚<14%）；rolling10惩罚与T15目标对齐（T15仅报告rolling，不应用12% soft去对抗mean15；可禁用T15阶段rolling惩罚或提高soft≥16%，T10再恢复12%）；保持peak soft≤18%以维护<20% T15门控；不直接惩罚steps_gt15（T15均值15自然超高，留T10）；正load奖励加 hover/contact gate（右cnt>0/left_cnt>0/right_z≤2mm等）；增强slip soft barrier权重（不改变官方5mm阈值）；避免非B_hold support_com恒+2和posture压过load的尺度失衡；terminal bonus改用明确返回条件/不作为验收；需要新reward单元测试+基线重放审计后由用户批准。
  2. 若不修改reward（保留Gate2/3 reward），必须明确当前reward与T15下限/Rolling不一致，T15只看独立评估gate、不计训练reward成功；但本审计不建议在未解决冲突时直接启动长训（D）。
  3. 训练日志：T15协议执行前补approx_kl/grad_norm/normalizer stats日志（详见GATE4_STOPPING_RULES.md），不改变冻结代码，仅新审计训练配置/脚本。
  4. 保留所有原 reward/安全/21 checks/冻结基线只读，不得为卸载修改安全终止阈值或原始21 checks。

## 4. 文件 SHA / commit

| 文件/证据 | SHA256 |
|---|---|
| `gate4_reward_audit.py` | `432aff85fda8420e8d709585001de34bd36e75392c46d19b48370b459fecf73e` |
| `gate4_log_audit.py` | `62e55576466a16699e678d4ba62c94ea1dd753dc59f5d44cb29991a152faf530` |
| `analysis/gate4_reward_analysis.json` | `3a548644db3316b6d9e6265a65d61d2dfbb1efb6377f6584d52ee299ca04b21e` |
| `analysis/gate4_log_audit.json` | `bc3b66297b59fcc284e32fd3884329473d0cb2cf4620218f55af65b300bf5f34` |
| `analysis/gate4_evidence_before.json` | `297d39e63310ae01647ad82edc7fc7bfc0c82f23c45c5b505e9a82b309112cce` |
| Gate3 `gate3_manifest.json`（只读） | `ce6819dfef16c6f7848b50f86a7e0621d75908694da13f7d8df893f6b4063f13` |

- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate1/Gate2/Gate3 docs commits：`1fcdb6a0…` / `45da33c7…` / `a3f2fe8b…`；Gate4 docs commit：`a7d133c6c2791f7ca306d600f08423a059c163bd`。
- 完整文件清单/SHA：`gate4_manifest.json`。

**本审计未启动任何训练或仿真进程。**
