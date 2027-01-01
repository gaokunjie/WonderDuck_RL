# GATE42_SIMULATION_REPORT

日期：2026-12-31  
Gate：Gate 4.2（真实 MuJoCo 集成仿真报告；**未进行 PPO optimizer update，未修改 actor/critic 参数，未训练**）  
主运行：`runs/residual0_64env_20261231_110923_seed1001_env64/`  
结果 JSON：`analysis/gate42_sim_residual0_64env_20261231_110923.json`、`analysis/gate42_sim_residual0_1env_seed0_20261231_110836.json`、`analysis/gate42_sim_nonzero_1env_seed0_20261231_111232.json`、`analysis/gate42_baseline_equivalence.json`

> 证据分级：**A** 已由真实运行日志/哈希/测试证明；**B** 真实仿真观察；**C** 未训练/未扰动泛化验证；**D** 后续建议。

## 1. 本阶段是否进行真实物理仿真 / 是否 optimizer update / 是否修改 actor-critic（A）

- **真实物理仿真：是**。使用授权真实 MuJoCo Warp/BAM 环境，单仿真进程依次运行，最多 64 env；没有同时多进程并发；没有运行 PPO smoke/训练。
- **PPO optimizer update：0 次**。所有 `summary.json` 中 `ppo_update_calls=0`, `optimizer_step_calls=0`；`ResidualTelemetryTrainerV42` 禁止调用 `PPO.update/act/process_env_step/compute_returns` 并给 `optimizer.step` 安装抛错 guard；训练器从未执行 backward/clip/step/Adam update。
- **是否修改 actor/critic 参数：否（必须为否，已验证）**。每个运行前后计算 `actor_state_dict`、`critic_state_dict`、`optimizer_state_dict` SHA256 完全一致（示例主运行 before=after：actor `见 summary.json`、critic `见 summary.json`、optimizer `见 summary.json`；`actor_params_unchanged=true`, `critic_params_unchanged=true`, `optimizer_state_unchanged=true`）。`policy_std/entropy` 只通过 forward-only deterministic mean + distribution.update 读取，不采样、不改变参数。
- **原始 21 checks / 安全阈值 / BAM / 冻结控制器**：未修改；真实 64env 每个 env 的 official21 由冻结 Gate2 evaluator 在真实 780 行上评估，全部通过。

## 2. 主集成测试：64 env × 780 步 residual=0（B）

命令（单进程，无 update）：
```bash
python run_gate42_simulation.py --mode residual0_64env
```
- 运行目录：`runs/residual0_64env_20261231_110923_seed1001_env64/`
- 配置：num_envs=64（显式）、seed=1001、frozen adj6 args seed=1001、residual `u_t=0`（Δq=0）、无额外 `env.reset()`、训练器 RNG 保持。
- 结果：**780/780 步执行**；**64/64 env 完整 780 步**（`episode_length=780`, `terminated=False`, `time_out=True`, reasons=`['time_out_780']`）；`all_envs_complete_780=True`；**0 safety termination**（`safety_terminations_pre780=0`）；**64/64 env 原始21 checks 全 true**（`all_21_checks_pass_all_envs=True`；逐 env×21 bool 见 `per_env_21_checks.csv`）；**在线20项 terminal checks 64/64全true**且与 evaluator 映射 64/64 无差异（`terminal_checklist_mismatches=[]`）；**contact slot 49,920 步全部 valid**、`L1_R1` 全稳定、0 end/switch/reimpact、contact gate 全 true（含 B_hold 4,800 步）；所有 reward component finite。
- 每 env 关键指标范围（真实 evaluator，非仅均值；完整列表见 `per_env_21_checks.csv`/`summary.json`）：
  - T15_mean(B_hold right_load_BW%)：min 18.7392 / mean 19.7372 / max 20.7556（与冻结基线 20.34/19.39/20.76 同量级；**不是 T15 成功**，仅 residual=0 集成验证）；
  - single_step_peak%：21.611–31.701；rolling_10step_peak%：19.482–24.766；steps_gt15：每 env 75（全部）；
  - slip max mm：4.159–4.738（<5）；B_hold left COM margin min mm：1.173–2.129（mean1.630）；B_hold soft min rad：0.03468–0.03671（>0.03）；torque max：0.1685–0.1892（<0.30）；
  - 全部 env contact_loss/hover/reimpact/other/self/sat99 等按 official21 全 true；**每个 env 的21 checks 全部为 true**（64 行 CSV：`pass_21=1` 全部）。
- Auto-reset 检查（B/A）：第780步所有 env 正常 timeout 并 auto-reset；运行结束后内部状态：`episode_step_after_last_step=[0]*64`、`last_residual_max_abs_after_last_step=0.0`、`controller_step_idx=0`、`contact_tracker.has_prev=false`、`terminal_acc.step_count=0`；`completed_episodes=64` 全部长度780且非 safety 终止。这些证明 reset 清理与独立 per-env auto-reset 正常。
- 资源/耗时（A/B）：总时间 **46.02s**（单进程；avg step 0.0458s、max step0.101s；env_steps/s≈1085；CPU process peak RSS≈8008MB；torch GPU peak allocated 21.1MiB / reserved30MiB；结束后 free GPU≈14.94GB/16.75GB）；未触发任何反常停止（阈值单步>5s/总300s未触发）；无 OOM/NaN/异常终止。资源与 Gate3 smoke 量级一致，未发现异常。
- 日志完整性（A）：`reward_diagnostics_per_env_step.csv`（49,920行×约90列，每个env/step/phase所有reward分量+输入+contact/gate+terminal状态）、`metrics_step.csv`（780行）、`episodes.csv/json`（64 episodes，含20项checks）、`per_env_21_checks.csv`（64行）、`contact_slot_audit.json`、`reward_components_summary.json`、`resources.json`、`trajectory.npz`、`telemetry/`（33 chunks CSV+长表normalizer_dims+TB+availability）、`summary.json` 全部存在。

## 3. 1 env residual=0 对冻结基线（A）

运行 `runs/residual0_1env_seed0_20261231_110836_seed0_env1/`（1env seed0 args seed0 residual0 780步）：
- 与冻结 Gate1 原始 trace `golden_rooster_stage2_rl/runs/original_seed0/trace.pkl` 比较（`analysis/gate42_baseline_equivalence.json`）：
  - **控制输出**：`raw_action` vs `raw`、`q_des_base`、`q_after_safety_clip` vs `target`、`q_des_final` vs `applied` 全780步 **max abs diff = 0.0**（完全一致）；
  - **物理测量**：joint_pos/joint_vel/root_pos/root_quat/left_fn/right_fn/com/soft_min_margin/joint_min_margin/actuator_max_ratio 全780步 **max abs diff = 0.0**；rpy_deg max abs diff 9.53e-7（<1e-5；trace 浮点舍入级别）；`control_all_zero=True`, `physical_all_le_1e-5=True`；
  - 原始21 checks 与冻结基线 seed0 summary checks **完全一致（21/21 true）**；T15_mean=20.337679%（与冻结基线20.3378%差1.2e-4pp，来自 weight_n 7.6551354 与离线常数7.6551之差）；
  - 接触槽 780/780 `L1_R1` valid，0 invalid；reward 11组件+total 全 finite；在线20项与 evaluator无误配；auto-reset在780步后正常。

## 4. 64 env vs 冻结 Gate3 参考轨迹（B；如实记录局限）

- 运行冻结 Gate3 `ResidualVectorEnv` 同 seed=1001、64env、residual=0、780步参考：`runs/gate3_reference_64env_20261231_111024_seed1001_env64/`（仅只读 import冻结模块、无 optimizer/update）。
- 对比结果（`gate42_baseline_equivalence.json`）：`residual_clipped_action` max diff **0.0**；raw_action/q_des/qpos/qvel 从步0起出现小差异并因闭环平衡放大：raw max0.0393（step0 max0）、q_des_base max0.0152（前139步0）、qpos max0.0116、qvel max0.4998。**不能宣称64env逐位一致**。
- 原因定位实验（保留）：① 发现并修复 runner 额外 `env.reset()` 导致 actuator delay 状态重采样；② 发现并修复 telemetry actor 采样消耗全局 torch RNG（改为 deterministic forward+distribution.update）；修复后 1env residual0 与冻结 trace 达到 control exact0（§3）。③ 即便修复后，新跑**冻结 Gate3 64env 自身跨进程也不可逐位复现**：Gate3 ref 780步 vs Gate3 ref 5步 前5步 qpos max4.89e-4、qvel0.0164、raw2.59e-4、q_des_base0；Gate4.2 自身780 vs 5步 qpos max9.63e-4、qvel0.131；Gate4.2 5步 vs Gate3 ref5步 qpos max9.63e-4（同一量级）。因此多世界 GPU/Warp 数值轨迹存在环境级不可复现性（step0 qpos/qvel 已有 ~1e-6~1e-4 级差异，raw/q_des_base step0 0差），不是 Gate4.2 reward/contact/telemetry 逻辑改写控制器造成；Gate4.2 使用完全相同的冻结 controller/物理/观测/termination 接口且1env精确匹配冻结 trace。
- 本报告不降低要求、不伪造 equality：明确记录 **1env控制输出完全一致(0差)、1env物理≤1e-6；64env同配置结果在集成安全/21checks/contact/terminal层面全通过，但与独立64env参考存在多世界数值级差异（ambient nondeterminism）**。若后续要求64env逐位一致，需另行研究并冻结确定性仿真设置（本阶段不改物理设置/阈值）。

## 5. 确定性非零 residual 真实接口测试（B）

运行 `runs/nonzero_1env_seed0_20261231_111232_seed0_env1/`（1env seed0，780步，真实 MuJoCo，无 optimizer/update）：
- 确定性 residual `u_t`（正弦/余弦，6关节，max|u|=0.12，每步非零 min每步0.02997，Δq max0.0012rad）；结果：完整780步、21/21 checks true、在线20项与 evaluator无误配、0 slot invalid、L1_R1 全780步稳定；policy/control输出与物理轨迹相比同 seed residual0 明显变化（qpos max0.00804、qvel0.293、raw_action0.0131、left/right contact force max1.32/1.03N、rpy0.175°等）；reward 11/12组件均值变化，total 0.02889→-0.00976（Δ-0.03865），load Δ-0.01384，peak_roll10 Δ-0.01935，slip Δ+0.000532，return Δ+0.000060；torque_sat保持0。所有观测来自真实 env.step/measure，无手工伪造物理数据；接口响应 checks 全 true。

## 6. 所有运行目录、失败与异常记录（完整保留）

未删除/覆盖任何 run；`gate42_evidence.py` 前后扫描进程无训练/仿真残留。运行目录清单（`runs/`，总约265MB）：

| 目录 | 用途/状态 |
|---|---|
| `probe_contact_*`, `probe_2env`, `probe_asset` 等 | 接触数组/几何/属性只读探测，设计依据（保留） |
| `pretest_new_env_1env_10step` / `...2` | 首次 10-step pretest：第一次因 CUDA posture refs 报错失败（日志保留）；CPU adapter 后通过 |
| `residual0_1env_seed0_20261231_105711_seed0_env1` | diagnostics phase label bug（phase 全写 init，evaluator报no B_hold）；保留失败记录 |
| `..._105922`, `..._110606`, `..._110707` | phase fix 后但仍含 extra reset 或 trainer RNG 消耗，导致与冻结 trace 不一致；保留 superseded 失败记录 |
| `..._110836_seed0_env1` | **最终有效 1env residual0**：control 0差/物理≤1e-6/21 checks/frozen match；用于基线对拍与 nonzero 对照 |
| `residual0_64env_..._110008`, `..._110318` | 修复 extra-reset/RNG 前的 64env 运行；自身 64/64 完整/21 checks全真，但不用于基线等价结论；保留 superseded |
| `residual0_64env_..._110923_seed1001_env64` | **最终有效 64env residual0 主运行**：全部通过，时间46.02s/资源正常 |
| `residual0_64env_..._111152_seed1001_env64` | 5-step 确定性对照运行（用于量化环境级不自复现）；不作完整测试 |
| `gate3_reference_64env_..._110122/110423` | 参考运行早期（含extra reset等）；保留 |
| `gate3_reference_64env_..._111024_seed1001_env64` | 最终有效冻结 Gate3 参考 780步（无extra reset、seeded）；用于§4对照 |
| `gate3_reference_64env_..._111134_seed1001_env64` | 5-step冻结Gate3自复现对照；不作完整测试 |
| `nonzero_1env_seed0_..._111232_seed0_env1` | **最终有效非零 residual 接口测试**：完整780/21 checks/响应符合 |

- 失败根因均已修复并复测；没有为通过测试而放宽任何验收/安全阈值；没有调用 optimizer.update/step；没有启动 PPO smoke/训练。

## 7. 最终核对清单（对应任务最终报告要求）

- 真实物理仿真：**是**（1env/64env/非零 residual，单进程顺序）。
- PPO optimizer update：**0 次（必须为0）**。
- 修改 actor/critic 参数：**否（SHA before=after）**。
- 64 env 完成 780 步：**是（64/64 完整；step780 auto-reset 正常）**。
- 每个 env 21 checks：**64/64 env 全 true**（`per_env_21_checks.csv` 逐 env×21；与冻结基线 all-true 一致）。
- 新 reward 与冻结基线差异：见 §3/§4 + `GATE42_REWARD_REPLAY_REPORT.md`（离线 Gate4.1 对拍 max2–3e-7；真实64env reward全finite，T15 mean18.74–20.76%为baseline级非T15成功）。
- contact slot mask 与 terminal checklist 对拍：49,920步全valid/L1_R1稳定/0 end-switch-reimpact/gate never disabled；20项在线与0 evaluator的 baseline3 seeds/model10 3 seeds/真实64 env全部无误配。
- 全部 SHA256 / Git commit / 失败异常记录：见 `gate42_manifest.json`、`GATE42_REGRESSION` 内保护节、`gate42_evidence_*` 及本报告§6；当前无训练/仿真进程残留。
- **停点**：Gate4.2 完成并停止；不自动启动 PPO smoke/训练/256/512 env/T12/T10/Phase2/真机。
