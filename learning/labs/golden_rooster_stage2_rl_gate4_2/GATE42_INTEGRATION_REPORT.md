# GATE42_INTEGRATION_REPORT

日期：2026-12-31  
Gate：Gate 4.2（T15 Reward v1 + PPO Telemetry 集成到独立 Residual PPO 系统；**仅集成/测试/授权真实仿真，0 次 PPO optimizer update，未训练**）  
独立工作目录：`learning/labs/golden_rooster_stage2_rl_gate4_2/`  
代码：`residual_vec_env_v42.py`、`contact_slots.py`、`terminal_checklist.py`、`residual_trainer_v42.py`、`run_gate42_simulation.py`、`gate42_reward_replay.py`、`gate42_compare_audits.py`、`gate42_evidence.py`  
测试：28 passed, 0 failed（`tests/`：contact 5、terminal 9、telemetry 3、reward integration 3、frozen SHA regression 4、simulation audit 4）

> 证据分级：**A** 已由单元测试/离线对拍/真实仿真日志证明；**B** 真实仿真观察；**C** 未训练验证假设；**D** 后续建议。

## 1. 范围与不可变约束（A）

- **已执行**：独立代码集成、单元测试、离线 replay、真实 MuJoCo 仿真（1 env 与 64 env，单进程依次运行，最多 64 env）、residual=0 完整 780 步、确定性非零 residual 真实仿真接口测试。
- **未执行**：任何 PPO optimizer update（`ppo_update_calls=0`, `optimizer_step_calls=0`）、任何策略训练、5-iteration PPO smoke、250–6000 iteration 训练、256/512 env、T12/T10、Phase2 离地、真机操作。
- **actor/critic 参数**：所有 Gate4.2 仿真前后 actor/critic/optimizer state SHA256 完全一致（见 `GATE42_SIMULATION_REPORT.md`/`GATE42_TELEMETRY_REPORT.md`）；未调用 `PPO.update/act/process_env_step/compute_returns` 或 `optimizer.step`。`ResidualTelemetryTrainerV42` 对 `optimizer.step` 安装 guard，一旦误调用会抛异常；仅调用 actor deterministic forward 读取分布 std/entropy（不采样、不消耗 RNG、不改 state）。
- **冻结资产**：Gate1/2/3/4/4.1 五个 manifest SHA 全部未变；125 个 manifest 文件条目、冻结基线/BAM、Gate3 `model_5.pt`/`model_10.pt`、`eval_smoke_model10.json`、历史 run 目录全部保留并校验一致（A：`gate42_evidence.py` / `gate42_evidence_before.json` / `gate42_evidence_after.json`）。Gate2/3 原始 reward 实现、冻结控制器注入位置、原始 21 checks、安全终止阈值、BAM 标定均未修改。

## 2. 集成架构（A）

### 2.1 `residual_vec_env_v42.py`（独立 ResidualVectorEnv）
- 保留 Gate2/3 冻结控制注入顺序：`ResidualAdj6BatchController.compute_step(measure, residual_u)` → `env.step(raw_action)`；residual clip[-1,1]、Δq=0.01rad*u 在 `q_base_pre` 之后、冻结 soft/physical clip 与 rate limiter 之前注入，未改 controller/物理/BAM/termination/observation contract。
- **Reward 接入**：每步调用只读冻结 `Gate4.1 reward_v1.compute_components_v1`；**未调用** Gate2/3 旧 `rewards.py`（源码断言 `GC.REW` 不出现；仅 `gate3_common` 只读导入保留但未被使用）。Gate4.1 `reward_v1.py` 保持只读未改（SHA `95242991…`）。
- **CPU reward adapter（A）**：首次真实仿真发现冻结 Gate4.1 `posture_penalty_v1` 的 phase 参考表为 CPU tensor，在 CUDA 输入下 indexed tensor device 错误；未修改冻结 reward_v1，而是在 Gate4.2 env 中将 reward/gate 输入移到 CPU 调用纯函数，再把输出移回 env device。数值与 Gate4.1 CPU 单元/离线验证一致（离线 replay 对拍 max diff 2–3e-7），记录为集成适配；见风险登记 R42-8。
- **T15 phase gating**：`p=out["phase_id"]` 传入 reward_v1；load band/rolling10 仅 B_hold 计分、support_com 仅 B_hold、return 仅 A_return/center；离线与真实日志确认非目标 phase 对应组件为 0（A：`gate42_reward_replay_audit.json` phase checks 全 true）。
- **`right_load_BW_pct` 单位/口径（A）**：`weight_n = sum(body_mass)*9.81 = 7.6551354 N`（与 Gate3/Gate2 evaluator 实测质量口径一致；Gate4.1 reward_v1 默认常数 7.6551，相对差 4.6e-5%）。输入为实测右足法向力 N；`L=100*right_fn_N/weight_n`；**绝不使用 feet-share 作为 reward load**；诊断 CSV 同时保留 `right_load_bw_pct`、左右力、接触数。`env_metadata` 记录公式/权重/差值。
- **真实输入映射检查（A/B）**：
  - load/peak：`nxt_aug["right_fn"]`（实测法向力）；
  - rolling10：实际 B_hold trailing 10 步 L（`roll_buf`/`roll_count`），完整窗口 mask；不 padding；
  - contact gate：实际 `left/right_count`、`left/right_min_z_mm`、实际 residual/接触力、prev count/fn、canonical slot masks；`enforce_slot_stability=True`；**从不关闭 contact gate**；
  - slip：实际 `lslip_mm/rslip_mm`（相对 episode initial site xy 位移 mm）；
  - support COM/posture：实际 `com_margin_left_mm`（静态左足 hull）、实际 roll/pitch/phase refs/σ；
  - angvel/soft_margin/torque_sat/residual_smooth：实际 `ang_vel_b[:, :2]`、`soft_margin_per_joint`、`actuator_max_ratio/sat99`、`prev/curr clipped residual_u`；
  - terminal bonus：在线 20 项 accumulator 结果 tensor 传入 `return_home_reward_v1`；仅 timeout 且全部 true 且 safe/contact gate 通过时发 bonus。
- **逐项独立日志（A）**：所有 11 个 reward component + total 独立记录于 `reward_diagnostics_per_env_step.csv`（每 env、每 phase、每 step，共 49,920 行/64env×780）以及 `metrics_step.csv`/`reward_components_summary.json`；episode JSON/CSV 保存每 env 汇总与 20 项检查。诊断列含 env_id、step、phase、各 reward component、输入力/接触/COM/滑移/soft/torque、gate 子条件、slot masks/events、terminal accum 状态、termination flags。
- **Auto-reset**：沿用 Gate3 独立 per-env auto-reset 契约；done env 重置物理/controller/last_residual/roll/contact tracker/terminal accumulator；64env 780 步后全部 env `episode_step=0`、`last_residual=0`、controller step_idx=0、contact tracker has_prev=false、terminal accumulator step_count=0（A/B，`resources.json.auto_reset_after_loop_state`）。

### 2.2 `contact_slots.py`（稳定接触槽 mask；详见 `GATE42_CONTACT_SLOT_AUDIT.md`）
- 不使用 mjlab ContactSensor slot 顺序；从 `env.sim.data.contact` raw Warp 数组按 `worldid` 过滤，固定 geom ID 解析后定义 canonical geometry-pair 语义 slot（每足 4 bit：sole-ground、upper-ground、sole-other、upper-other）。
- 验证 raw 接触列表跨 env 交错/可重排、传感器 slot 顺序不可依赖；canonical mask 对 contact list permutation 完全不变；缺失/非法/非有限/计数不一致 fail-closed（slot_valid=False，reward gate=False，contact gate 永不关闭）。
- 记录 left/right slot mask、contact start/end/switch/reimpact、raw counts、invalid reason、slot_valid；正常接触稳定验证见审计报告。

### 2.3 `terminal_checklist.py`（20 项在线累加器；详见 `GATE42_TERMINAL_CHECKLIST_AUDIT.md`）
- 与 `reward_v1.REQUIRED_TERMINAL_RETURN_CHECKS` 完全一致的 20 项，每 env 在线累计；episode 结束保存逐项 bool 结果与 raw 值；缺失/不完整/非有限 fail-closed；从未修改原始21 checks/阈值。
- 与 Gate2 evaluator 逐项对拍：冻结 adj6 基线 seeds0/1/2、model10 eval rows seeds0/1/2、真实 64env residual=0 的 64/64 env 全部无映射差异（A/B）。

### 2.4 `residual_trainer_v42.py`（Telemetry 集成，无 PPO update；详见 `GATE42_TELEMETRY_REPORT.md`）
- 构造 Gate3 审计架构 actor/critic 与 Gate4.1 `TelemetryPPO`/`TelemetryRecorder`；`ppo_update_calls=0`、`optimizer_step_calls=0`；禁止调用 `update/act/process_env_step/compute_returns`；actor/critic/optimizer state SHA 前后一致。
- 真实 rollout 中可用字段：policy std（forward-only）、entropy（forward-only）、learning rate（初始配置）、normalizer 只读分维快照（count 仍为0，因无 PPO update/normalizer update）、termination reason/安全终止率（来自真实 step logs）。训练依赖字段（approx KL、pre/post grad norm、value loss/EMA、surrogate/policy loss、explained variance、normalizer update）在无 update 仿真中明确写为 `"unavailable"`，不填 0、不伪造；CSV/TB/长表 normalizer dims 正常写入。
- 修复两个 RNG 泄漏源以保证 residual=0 与冻结基线对拍：① runner 不再在 env 构造后重复调用 `env.reset()`（否则重采样/重置 actuator delay 状态）；② telemetry actor forward 改为 deterministic mean + `distribution.update(mean)`，不采样、不消耗 torch RNG（A：1env residual=0 与冻结 trace 控制输出全部精确 0 差）。

## 3. 保护资产与失败/修复记录（A/B）

- 起始与结束均执行 `gate42_evidence.py`：Gate1/2/3/4/4.1 五个 manifest SHA 均匹配；125 文件条目 0 变更；冻结基线/BAM 4 项一致；smoke checkpoint/eval 3 项一致。
- Gate4.2 新文件全部在独立目录，未覆盖任何旧 reward/trainer/checkpoint/history。
- **失败/异常记录（全部保留，未删除/覆盖）**：
  1. `analysis/pretest_new_env_1env_10step.log`：首次环境 step 在 CUDA 上调用冻结 reward_v1 时因 posture refs CPU 报 device 错误 → 采用 CPU reward adapter（未改冻结文件）；修复后 10-step/780-step 通过。
  2. `runs/residual0_1env_seed0_20261231_105711_seed0_env1`：diagnostics phase label 误用 phase_id 索引 step 表导致 CSV 全写 `init`，evaluator 报 `no B_hold rows`；修正为 `NEW_REWARD.PHASE_NAMES[phase_id]` 后通过（旧 run 保留）。
  3. `runs/residual0_1env_seed0_20261231_105922/110606/110707…`：因 runner 多调用一次 `env.reset()` 及 telemetry 采样消耗 RNG，导致与冻结 trace 偏离；修复后 `residual0_1env_seed0_20261231_110836_seed0_env1` 与冻结 trace 控制输出 max abs **0.0**，物理测量（joint_pos/vel/root/com/rpy/soft/phys/torque/fn）max ≤1e-6（rpy 9.53e-7，其余0）；旧 run 保留为 superseded 失败记录。
  4. `runs/residual0_64env_20261231_110008/110318…`：修复 RNG/extra-reset 前的 64env 运行虽然自身 64/64 complete/21 checks 全真，但不满足基线等价对拍，保留为 superseded；最终有效主运行 `runs/residual0_64env_20261231_110923_seed1001_env64`。
  5. 64env Gate4.2 vs 新跑冻结 Gate3 参考轨迹（同一 seed/residual=0/无额外 reset）仍存在小偏差（raw max0.039，qpos max0.0116）；进一步测得**冻结 Gate3 64env 自身跨进程也不可逐位复现**（Gate3 ref 780 vs ref 5-step 前5步 qpos max 4.89e-4；Gate4.2 自身 780 vs 5-step qpos max 9.63e-4；同量级）；1env residual=0 与冻结 Gate1 trace 控制输出 exact0 证明集成未改控制/物理。该差异如实记录，不宣称64env逐位相等（见 `GATE42_SIMULATION_REPORT.md` §4）。
  6. 其他非正式/探测运行 `runs/probe_*`、`runs/pretest_*`、5-step 确定性运行全部保留，不覆盖。

## 4. 测试与验收事实总览（A）

- 单元测试：**28 passed, 0 failed**：`test_contact_slots.py` 5、`test_terminal_checklist.py` 9、`test_telemetry_integration.py` 3、`test_reward_integration.py` 3、`test_frozen_sha_regression.py` 4、`test_simulation_audit.py` 4。
- 离线 reward replay：`analysis/gate42_reward_replay_offline.json`；与 Gate4.1 offline 对拍 baseline/model10 各 seed 组件 mean max diff 2.2e-7/3.2e-7；输入响应/phase gating checks 全 true。
- 真实 MuJoCo 仿真（单进程顺序，无 optimizer）：
  - `residual0_64env_20261231_110923_seed1001_env64`：64 env × 780 步全部完整、64/64 env 原始21 checks 全 true、64/64 在线20项通过且与 evaluator 无误配、0 safety termination、接触槽 49,920 步全部 valid 且 `L1_R1` 稳定、0 end/switch/reimpact、reward 全 finite、actor/critic/optimizer state SHA 前后一致；耗时46.02s、CPU peak 8008MB、GPU peak reserved30MiB。
  - `residual0_1env_seed0_20261231_110836_seed0_env1`：1env 780 步，与冻结 Gate1 trace 控制输出全部0差、21 checks 与 frozen baseline summary 一致。
  - `nonzero_1env_seed0_20261231_111232_seed0_env1`：真实仿真非零确定性 residual（max |u|=0.12，每一步非零，Δq max=0.0012rad），完整780步/21 checks全真/terminal match/0 slot invalid；与 residual0 相比 qpos/contact forces/control/reward 多组件响应，11/12 reward组件均值变化、total Δ=-0.0387（A/B）。
- **没有 PPO optimizer update；没有修改 actor/critic 参数；没有启动 PPO smoke/训练。**

## 5. A/B/C/D 总结

- **A（已验证事实）**：独立集成代码与 28 项测试通过；冻结资产 125 条目+baseline/smoke/history 全保护；reward_v1 输入/相位/单位/逐组件日志接入；contact slot 顺序无关+顺序随机置换测试+fail-closed；terminal 20项与 evaluator 对拍一致；telemetry 无 update 模式不伪造指标、保持 RNG/参数不变；1env residual=0 与冻结 trace 控制/物理一致（控制0差，物理≤1e-6）；64env 真实仿真完整/全21 checks/全接触/全terminal一致/0 update。
- **B（真实仿真观察）**：64env residual=0 完成780步耗时46s、资源正常（非异常）；原冻结基线指标 T15 mean 18.74–20.76%、peak 21.61–31.70%、rolling 19.48–24.77%、steps_gt15 均75、slip max4.16–4.74mm、COM margin min1.17–2.13mm、soft hold min0.0347–0.0367rad、torque max0.168–0.189；与冻结 adj6 基线同量级（该运行是集成基线验证，不是T15训练结果）。非零 residual 真实响应物理/控制/reward 11/12组件变化且仍过21 checks。
- **C（未训练验证）**：reward_v1 学习效果、contact gate/posture/slip 参数在训练中的行为、telemetry 训练版 KL/grad/value 分布、T15 3-seed达标能力均未验证（无 optimizer update/无训练）。
- **D（后续建议）**：如需训练，必须先获明确批准，在新独立 trainer 中启用 TelemetryPPO.update/训练循环、补齐 contact slot+terminal accumulator 与指标（本阶段已提供），并遵守 Gate4 协议分段/停止规则；不得将本次 residual0 集成仿真当作 T15 训练成功或启动 smoke/长训/真机。多世界 GPU 数值可复现性差异需在后续对比中按容差/同进程基准处理，不应伪称逐位一致。
