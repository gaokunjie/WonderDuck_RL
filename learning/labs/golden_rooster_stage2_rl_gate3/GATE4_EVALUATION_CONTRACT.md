# GATE4_EVALUATION_CONTRACT

日期：2026-12-30  
Gate：Gate 4（T15 评估接口与成功判据契约；**仅设计/预审计；未启动任何训练或仿真进程**）  
相关实现（只读、已通过Gate3）：`eval_residual.py`、Gate2 `evaluator.py`

> 证据分级：**A** 已由测试/代码/日志证明；**B** 现有数据观察；**C** 未验证训练假设；**D** 尚未批准的评估扩展/选择规则。

## 1. 评估独立性（A已实现+约束）

- 训练与评估完全分离：
  - `eval_residual.py` **不导入/不调用** `residual_trainer`/`ResidualPPOTrainer`；不访问训练环境或controller状态（A：`tests/test_eval_interface.py`检查源码+拒绝非固定seed通过）；
  - 固定 `eval_seeds = [0,1,2]`；worker拒绝除0/1/2外seed；训练seed必须与之分离（Gate3 smoke train seed1001；T15建议train seed2001，若扩展只用2001/2002/2003；A/C/D）；
  - 每个eval seed在**独立新进程、单env**运行，避免多env/顺序上下文污染；确定性策略 `stochastic_output=False`，action clip[-1,1]；不修改原21 checks或阈值；
  - T15评估建议在训练进程暂停/停止后顺序执行，避免GPU/内存竞争和任何状态耦合；eval结果独立目录保存，不覆盖历史。
- **禁止**：用训练reward、训练rollout短指标、未完成780步episode、单seed/平均值掩盖峰值、修改原始21 checks/阈值/物理/BAM/接触配置来宣称T15成功。

## 2. 评估过程与输入

- 当前checkpoint：读取 `actor_state_dict`（含obs_normalizer buffers）、config；actor eval模式 deterministic mean；
- 单env官方stack：`sf.build_smoke_cfg(1, eval_seed, friction=1.0)` / 官方BAM m6/servo_p/kp_fw15/vin6.5–8.2/delay3–6/soft factor0.9；写HOME；780控制步；trained teacher/Gate2 controller只读；
- 记录每step行 CSV（见第3节）与完整summary JSON；任何safety终止或step<780立即停止并标记incomplete；不补齐/不插值/不掩盖。
- 若评估期间出现NaN/Inf/异常/OOM/进程异常：保留失败日志、不宣布成功。

## 3. 每次评估必须输出（A：Gate3 eval JSON/rows已具备）

对每个seed及三seed汇总必须分别输出：

1. **原始21 checks**：`official_21` dict（21项名称原样，不修改实现/阈值）+ `pass_21_checks`；任何一项false即失败；incomplete episode时该项全部false并附 `official_21_incomplete_reason`（不伪造）。
2. `T15_mean`：B_hold 75步正式 `right_load_BW_pct = 100*right_fn/weight_n` 均值（weight_n=7.6551N）。
3. `single_step_peak`：B_hold 75步单步最大 right_load_BW_pct。
4. `rolling_10step_peak`：B_hold 75步完整10步窗口（stride1，66个窗口；不padding/不插值）右负载均值最大。
5. `steps_gt15`：B_hold right_load_BW>15%的步数。
6. `contact_loss`：左/右足whole及B_hold的 contact count缺失步数（cnt≤0）；`any_loss`。
7. `hover`：左右足 `min_z >2mm` 的whole/B_hold步数及最大z。
8. `reimpact`：whole/B_hold事件数/步号（cnt0→>0或fn≤1e-6→>0.05W）。
9. `com_margin`：B_hold 左足支撑polygon margin mean/min/max（仅B_hold定义；不将A/init左足only margin当作hold定义）。
10. `slip`：左/右足最大滑移（mm；官方≤5mm口径）。
11. `soft_margin`：hold min/whole min及 left_hip_roll hold min（实际关节位置相对soft limits；非target clip）。
12. `torque_ratio`：max torque ratio、max sat99 count/count steps。
13. `return_error`：center末步COM x/y residual相对initial、roll/pitch、双足接触力/计数。
14. 辅助诊断：`right_load_BW` min/median/p95、aux `right_share_feet` mean/peak（只作辅助）、roll/pitch/COM等；不清掉原始字段。

**A**：Gate3 smoke evaluator已在seeds0/1/2输出上述全部字段；`analysis/gate4_log_audit.json`验证 `eval_required_fields_complete_all_seeds=True`；T15协议D建议在summary中再加显式 `t15_pass`及与冻结基线的delta（不改变21 checks/阈值）。

## 4. 与冻结 adj6 基线对照（A/B）

冻结 adj6 基线（Gate1/3既有nominal seeds0/1/2正式指标，只读引用，不重跑/不覆盖）：

| 指标 | 基线 seed0 | 基线 seed1 | 基线 seed2 |
|---|---:|---:|---:|
| B_hold right_load_BW mean % | 20.3378 | 19.3874 | 20.7644 |
| single-step peak % | 28.8691 | 23.5980 | 31.8522 |
| rolling10 peak % | 23.2657 | 21.1439 | 25.0449 |
| steps_gt15 | 75 | 75 | 75 |
| 原始21 checks | 21/21 pass | 21/21 pass | 21/21 pass |

- 每次T15评估必须同时报告3 seeds与baseline逐项delta（T15_mean delta、peak delta、rolling delta、slip/soft/margin等）；**不**因baseline差而放宽任何check。
- Gate3 smoke model10评估（B观察）：complete780=True all seeds、21/21 true、T15_mean 19.8588/19.2250/20.9432%、peak26.0039/21.7877/29.2834%、rolling22.8043/20.1584/23.4818%、steps_gt15=75；未达T15 band/peak；仅作为evaluator接口与“smoke不构成T15证据”的记录。

## 5. T15 成功判据（D建议，基于既有冻结T15口径，不静默改阈值）

一个候选checkpoint被视为 **T15通过**，必须同时满足：

- 每个eval seed 0/1/2：**完整780步**、无safety提前终止；原始21 checks全true；
- 每个seed B_hold `T15_mean` **∈[14.0,16.0]%**（正式 right_load_BW口径）；
- 每个seed B_hold **single-step peak <20.0%**；
- Phase1右足全程轻接触（无right contact loss；left contact不丢失）；不得描述为真正单脚支撑；
- 必须报告rolling10 peak、steps_gt15、hover、reimpact、COM margin、slip、soft、torque、return residual并与baseline比较；若用户希望将其中某些升级为T15硬门控，需另行书面批准并冻结，不在本协议自动改变（existing T15 gate来自冻结L-M1b协议；不得修改原21 checks/安全阈值）。
- 任何seed incomplete/21 check失败/safety fail/未达上述T15数值→**T15失败**，不能通过均值/训练reward/短rollout宣称成功。

## 6. Best checkpoint选择（D未批准）

- 所有候选checkpoint必须经过上述独立完整评估；未评估、incomplete、21 checks失败、有contact loss/safety fail的checkpoint不具备best资格。
- eligible（建议）：3 seeds complete780、21/21 true、无contact loss/safety termination；建议附加要求无hover(z>2mm)/reimpact（D；若用户不批准则该条件仅作标记不自动排除，但需明确记录）。
- 排序键（越小越优先）：
  1. `T15_pass_all_seeds`（True优先，即满足第5节3 seeds全部条件）；
  2. `max_seed_band_violation_pp` = max over seeds of max(0, 14-mean, mean-16)；
  3. `max_seed_single_step_peak_pct`；
  4. `max_seed_rolling10_peak_pct`；
  5. `max_seed_return_xy_residual_mm`；
  6. `max_seed_right_slip_mm`。
- 若没有eligible checkpoint：不选best、不宣布成功；记录完整失败结果并暂停。best checkpoint记录路径+SHA+评估JSON SHA于新文件 `T15_CANDIDATE.json`，不覆盖任何历史文件。
- 选择/切换best不得以“训练reward最高”为依据；不得改变原21 checks；best仅作T15候选，后续扰动/阶段另行批准。

## 7. 评估输出布局与审计

建议每次评估独立目录：
```
learning/labs/golden_rooster_stage2_rl_gate3/runs/eval/<run_id>_<checkpoint_iter>_seed{0,1,2}/rows.csv
learning/labs/golden_rooster_stage2_rl_gate3/analysis/gate4_eval_<run_id>_<iter>.json
```
- 不得覆盖已有 `eval_smoke_model10.json`、rows CSV、Gate1/2/3文件、smoke checkpoint。
- 评估summary必须含：checkpoint SHA、model/actor config hash、eval seeds、train seed/run id、completed_780、official_21、pass21、T15_mean、peak、rolling10、steps_gt15、contact loss/hover/reimpact、COM margin、slip、soft、torque、saturation、return error、baseline deltas、T15 pass判据（D新增）；失败信息保留。
- 训练与评估seed完全隔离审计：每次输出 `eval_seeds`、`train_seed`、`seeds_separated`；不允许eval seed作为训练seed或训练seed作为正式eval结果。

## 8. 尚未批准/未验证项

- **C**：T15 reward/PPO配置是否能让三seed均进入14–16%且peak<20%；需要真实受控T15训练后才能判断，Gate4不预测。
- **D未批准**：T15 evaluator summary新增显式 `t15_pass`/baseline delta/最强建议选择排序/附加hover-reimpact eligibility；新T15 reward下的评估字段保持原21 checks不变；若未来加入扰动评估，只沿用冻结扰动矩阵和原21 checks/阈值，另行批准。
- **评估限制**：evaluator单env/fresh process完整780步要求确定；不能使用训练环境/state；不执行ONNX/真机评估（Gate4禁止真机）。

## 9. 文件 SHA / commit

- 引用的Gate3 `eval_residual.py` SHA `081c426ca6035a18da816950524b776f9d021f4b431b45a14f7f956783b330d4`；`analysis/eval_smoke_model10.json` SHA `9595453503b5d5e46148cd45037b5220381223740f3bdbb2184d7c42b805dc85`（只读未改）。
- Gate4报告/清单 SHA见 `gate4_manifest.json`；冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate4 docs commit `a7d133c6c2791f7ca306d600f08423a059c163bd`。
**本文件仅评估契约设计；没有启动任何训练或仿真进程。**
