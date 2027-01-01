# RESIDUAL_SAFETY_AUDIT

日期：2026-12-30  
Gate：Gate 2（安全边界审计；**未修改/放宽任何阈值；未启动 PPO/训练/真机**）  
结果：**PASS（未 BLOCKED）**；机器结果 `analysis/safety_boundary.json`

## 1. 结论摘要

- **安全语义一致，可证明，无需选择/删除任一阈值**：
  - **0.02 rad** 是冻结控制器的**目标命令侧 clip margin**：对 `q_after_residual`（经过冻结 soft clip/physical clip）作用，要求 target 与 `soft_joint_pos_limits` 至少留 0.02 rad；residual 注入在其之前，不能绕过。
  - **0.03 rad** 是**实际关节位置侧**的安全终止与原始 21 项验收阈值：对 BAM 执行后的 `q_actual`（`robot.data.joint_pos`）计算与 `soft_joint_pos_limits` 的余量，要求 `m_actual >= 0.03 rad`。
  - 二者作用于**不同变量**（target vs actual）、**不同阶段**（控制目标生成 vs 物理/BAM执行后测量）、且 **0.03 > 0.02**；0.02 是命令侧必要约束但**不是** 0.03 实际余量的充分条件。实际跟踪误差/柔顺可能使 `m_actual` 低于 `m_target` 约 0.01 rad 以上，因此保留实际位置 0.03 终止/验收检查是必要的，不会与 0.02 clip 矛盾。
- 14 个关节都满足 `P_lo < S_lo < S_lo+0.02 <= S_hi-0.02 < S_hi < P_hi`，target box 是 physical range 子集，HOME 在所有关节 target box 内；冻结 rate limiter 保持目标在凸 target box 内；Gate1 原始冻结轨迹780步的 target/applied 全在 box/physical 内且每步 applied 变化 ≤0.04 rad。
- encoder bias 逆映射与官方 action manager / BAM 输入一致，实测误差 7.45e-9 rad（远小于 1e-5）。
- **推荐安全语义：保留三者并存，不更改**：冻结 target clip 0.02 rad；冻结 rate limiter 0.04 rad/step；实际关节 soft margin ≥0.03 rad 终止/验收；实际 physical margin >0（`P_lo < q_act < P_hi`）。不得删除检查、放宽阈值或用 target 检查替代 actual 检查。

## 2. 每个 margin 的数学定义

对每个关节 `j` 和每个环境：

| 名称 | 数学定义 | 变量/来源 | 使用阶段 |
|---|---|---|---|
| 物理限位 `P_lo/P_hi` | `model.jnt_range[j]`（rad） | 机器人模型物理关节范围 | 物理/模型约束；target physical clip 也使用 |
| 物理余量 `m_p(q)` | `min_j min(q_act,j - P_lo,j, P_hi,j - q_act,j)`（rad） | 实际关节位置 `q_act = robot.data.joint_pos` | 每一步执行后测量；终止 `m_p <= 0`；官方 check `min_physical_margin_gt_0` 要求 `m_p > 0` |
| soft limits `S_lo/S_hi` | `S_mid = (P_lo+P_hi)/2`; `S_half = 0.5*(P_hi-P_lo)*soft_joint_pos_limit_factor(0.9)`; `S_lo=S_mid-S_half, S_hi=S_mid+S_half`（rad） | mjlab `robot.data.soft_joint_pos_limits`（factor=0.9） | 冻结 controller target soft clip 与所有 soft margin 检查的基准 |
| 目标 soft margin `m_t(q_cmd)` | `min_j min(q_cmd,j - S_lo,j, S_hi,j - q_cmd,j)`（rad） | `q_cmd=q_des_final`（以及 `q_after_safety_clip`） | 目标生成后、env.step 前；冻结 clip 以 0.02 rad 下界保护；**不是原始 21 checks 的 `soft_min`** |
| 实际 soft margin `m_a(q_act)` | `min_j min(q_act,j - S_lo,j, S_hi,j - q_act,j)`（rad） | 实际关节位置 `robot.data.joint_pos` | env.step + `_measure` 后；终止 `m_a < 0.03`；官方 check `soft_min>=0.03`、`left_hip_roll_soft>=0.03` |
| target clip margin `0.02` | `T_lo = S_lo + 0.02`, `T_hi = S_hi - 0.02`; `q_after_safety_clip = clamp(clamp(q_after_residual, T_lo,T_hi), P_lo,P_hi)` | 冻结 controller | residual 之后、rate limiter 之前；冻结阈值不可被残差覆盖 |
| rate limiter `0.04` | `q_des_final = q_prev + clamp(q_after_safety_clip - q_prev, -0.04, +0.04)`; `triggered = abs(q_after_safety_clip - q_prev) > 0.04` | per-env `q_prev=applied_prev`（初值 HOME） | 目标生成最后一步（50Hz控制/步）；目标变化硬约束 |
| encoder bias | `raw = (q_des_final - offset + bias)/scale`; 官方 action manager `processed=raw*scale+offset; target=processed-bias` | `robot.data.encoder_bias`, `term.offset`, `scale=1.0` | raw_action 转换后、env.step 前；目标写入 BAM 输入 |
| BAM 执行 | 纯P `kp_fw=15.0`、`vin_range=(6.5,8.2)`、`wonderduck.json` SHA `dc24ebc6…`、delay 3–6 physics steps；实际位置 `q_act` 由 MuJoCo/BAM 积分得到 | `FittedBamActuatorCfg` / 官方 BAM | env.step 内部；实际位置可因柔顺/跟踪误差与 target 不同，因此必须在实际位置检查安全 |

## 3. 每个检查发生在哪个控制阶段

按一个 50Hz 控制步顺序：

| 阶段 | 动作/检查 | 目标/实际变量 |
|---:|---|---|
| 1 | 冻结 adj6 基础反馈/积分/comp/FF 计算 `q_base_pre`（phase/sA/sB/anchor/ar_anchor/int_err/feedback 更新） | controller 内部 target 前置 |
| 2 | Gate2 residual：`u=clip(raw,-1,1)`, `Δq=0.01*u`, `q_after_residual=q_base_pre+Δq` | 命令目标 |
| 3 | 冻结 soft limit clip：`target=clamp(q_after_residual, S_lo+0.02, S_hi-0.02)` | 命令目标（**target clip 0.02**） |
| 4 | 冻结 physical clip：`target=clamp(target, P_lo, P_hi)` | 命令目标（physical target box） |
| 5 | 冻结 rate limiter：`q_des_final=q_prev+clamp(target-q_prev,±0.04)`；记录 `rate_limiter_triggered` | 命令目标（**rate limit 0.04**） |
| 6 | encoder bias 逆映射 `raw_action=(q_des_final-offset+bias)/scale`；官方 action manager 写入 BAM target | BAM 输入目标 |
| 7 | BAM 执行（延迟 3–6 physics steps、200Hz物理、50Hz控制）与 MuJoCo 积分 | 实际机器人状态 |
| 8 | `_measure` 后 Gate2 termination 与官方21 checks 读取**实际**关节位置：`m_a(q_act) <0.03`、`m_p(q_act)<=0`、tilt、other contact、self collision、contacts/reimpact、B_hold COM margin、torque/sat/slip/nonfinite | **实际位置/接触/状态** |
| 9 | evaluator 对完整780步轨迹输出原始21 checks + L-M1b指标 | 实际位置/接触/状态（check阈值不变） |

## 4. 目标位置 vs 实际关节位置分别如何检查

- **目标位置（command side）**：
  - `q_base_pre` → 残差 → `q_after_residual` → soft clip `S±0.02` → physical clip → rate limiter → `q_des_final`。
  - 目标 box 保证 `m_t(q_des_final) ≥ 0.02 rad`（见第5节归纳证明）且 `P_lo ≤ q_des_final ≤ P_hi`；每步变化 ≤0.04 rad。
  - 不把 `m_t` 当作实际软限位结果。
- **实际关节位置（actual side）**：
  - `q_act = robot.data.joint_pos`（`_measure`），`m_a = min_j(q_act-S_lo, S_hi-q_act)`、`m_p = min_j(q_act-P_lo, P_hi-q_act)`。
  - Gate2 termination：`m_a < 0.03` 终止；`m_p <= 0` 终止。
  - 原始21 checks：hold/full-run `soft_min≥0.03`（left_hip_roll≥0.03）；`min_physical_margin>0`；实际 tilt、接触、COM、torque、滑移等全部保持。
- **encoder bias / BAM**：
  - raw action 通过 `processed=raw*scale+offset`、`target=processed-bias` 精确还原 `q_des_final`（tests: action manager target error `7.45e-9 rad`，algebra roundtrip `7.45e-9 rad`）。
  - BAM 执行收到的是 `q_des_final`，经过纯P/电压/摩擦/延迟后产生 `q_act`；实际位置检查在物理步后对 `q_act` 执行。

## 5. 为什么这些检查不会互相矛盾（数学证明与数值验证）

1. **边界嵌套**：对14关节运行时 limit 核对：
   - 全部 `P_lo < S_lo < S_hi < P_hi`（soft factor0.9 严格嵌在 physical 内）；
   - 全部 `S_lo+0.02 ≤ S_hi-0.02`（每个关节目标 box 非空）；
   - 全部 `P_lo ≤ S_lo+0.02` 且 `S_hi-0.02 ≤ P_hi`（target box 是 physical range 子集）。
   - 结果 `all_physical_soft_nested=all_target_box_valid=all_target_box_subset_physical=True`。
2. **HOME 在 box 内**：全部关节 `HOME ∈ [S_lo+0.02, S_hi-0.02]`；最小 HOME soft margin 约 0.267 rad（head_roll）>0.02。
3. **clip 归入 box**：对密集 grid 与超界点 `T_lo-2, T_hi+2, HOME` 应用冻结 clip，输出全部在 `[T_lo,T_hi]`（`target_clip_lands_inside_target_box=True`）。
4. **rate limiter 保持 box**：box 是凸集；若 `q_prev` 和 `q_after_safety_clip` 都在 box 内，则 `q_prev + δ·(q_clipped-q_prev)`（δ∈[0,1]）仍在 box 内；因此每一步 `q_des_final` 保持 `m_t≥0.02`、`P_lo≤q_des_final≤P_hi`。数值 grid/凸组合抽样验证 `rate_limit_preserves_target_box_from_box_states=True`、`convex_box_sample_inside=True`。
5. **实际0.03检查与目标0.02不矛盾**：
   - `m_t(q_des_final)≥0.02` 是命令侧必要条件；`m_a(q_act)≥0.03` 是执行后更严格条件（0.03>0.02）。
   - 若 BAM/接触使实际跟踪误差向限位方向超过约 0.01 rad，则即使 target box 满足 0.02，`m_a` 仍可能 <0.03；此时 Gate2 终止/原始 check 判失败，是**期望且必要的安全行为**，不是定义冲突。
   - 反之，若实际位置保持≥0.03，target box 0.02 也自然满足；两者可同时满足。
   - 因此不需要改动/删除其中任何一个；不能把 target clip0.02 放宽成0.03（会改变冻结控制器）也不能把实际0.03降低成0.02（会放宽验收/终止）。
6. **原始冻结轨迹核验**（Gate1 original_seed0 trace，780步只读）：
   - `target` 与 `applied` 全部在 0.02 target box 内（`max_out_box=0`）；
   - `applied` 全部在 physical 范围；
   - 每一步 `|applied_t - applied_{t-1}|` 最大 `0.04 rad`（容差内）；
   - baseline 实际全流程 `soft_min≈0.035`（Gate1 报告）满足实际0.03；说明冻结控制器正常运行时二者一致兼容。
7. **encoder bias**：action manager 实测 target 与 desired 最大误差 `7.45e-9 rad`；algebra 逆映射/重建误差 `7.45e-9 rad`；容差1e-5通过。
8. **BAM 输入契约**：实际 env 断言 `FittedBamActuatorCfg`、kp_fw=15.0、vin_range=(6.5,8.2)、delay 3–6 physics steps、soft factor0.9、`wonderduck.json` SHA `dc24ebc6…` 不变。

### 关键关节 limit 示例（rad；全部14关节见 `analysis/safety_boundary.json`）

| joint | P_lo | P_hi | S_lo | S_hi | T_lo | T_hi | HOME |
|---|---:|---:|---:|---:|---:|---:|---:|
| `left_hip_roll` | -0.6981 | 0.4538 | -0.6405 | 0.3962 | -0.6205 | 0.3762 | -0.0736 |
| `left_ankle` | -1.4486 | 1.2217 | -1.3151 | 1.0882 | -1.2951 | 1.0682 | 0.3866 |
| `head_roll` | -0.2967 | 0.2967 | -0.2670 | 0.2670 | -0.2470 | 0.2470 | 0.0 |
| `right_knee` | -1.2915 | 1.2217 | -1.1659 | 1.0961 | -1.1459 | 1.0761 | 0.0 |

## 6. 最终推荐安全语义（Gate2 完成、无 BLOCKED）

1. **冻结命令侧**：
   - `q_after_safety_clip = clamp(clamp(q_base_pre + 0.01*clamp(u), S_lo+0.02, S_hi-0.02), P_lo, P_hi)`；
   - `q_des_final = q_prev + clamp(q_after_safety_clip - q_prev, ±0.04)`；
   - 残差不能绕过，也不改变 0.02/0.04/encoder bias/BAM 语义。
2. **实际位置侧**：
   - 训练 termination 与独立 evaluator 均按实际 `q_act` 检查 `soft_min <0.03` 终止/失败、`phys_min<=0` 终止/失败；
   - Hold COM margin 仅 B_hold 使用左足支撑多边形（<0 终止/失败）；其他 phase 不误用左足 margin；
   - 原始21 checks 保持原实现/原阈值，evaluator 不改检查。
3. **监控（不改变阈值）**：
   - 同时记录 `q_base_pre/q_after_residual/q_after_safety_clip/q_des_final/q_act`、`m_t`、`m_a`、`m_p`、rate_limiter_triggered；后续训练/评估应同时报告 target margin 与 actual margin，区分命令饱和与实际风险。
4. **结论**：数学与数值验证表明安全语义一致；Gate2 safety audit **PASS**，不需要也不能通过删检查或放宽阈值换取通过。未解决的问题：Phase2 真正离地时 21 checks 轻接触项需另行冻结新规范（本阶段未实现）。

## 7. 测试命令与文件 SHA

- 命令：`python tests/test_safety_audit.py` → `SAFETY_AUDIT_PASS=True`
- `analysis/safety_boundary.json`：`a0b0aa3e1acb044a9b0bf66320341e02a501645a3e1537f8c66938342b23747c`
- `safety_audit.py`：`828bad59f30303bd42970498c4245edc001e66dee5bd6ec04d7d919baa7a811e`
- `tests/test_safety_audit.py`：`8d74df8e442887965ad0a1d02246b054fa401c5085fa72fe6f25af8789f28ded`
- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate1 docs commit `1fcdb6a0edd1d2ebb74d514b85bfa6c4429c0c0a`；Gate2 docs commit `45da33c7b7395bc866ed80260bf564180936afa6`。
- 完整 SHA 清单：`gate2_manifest.json`。
