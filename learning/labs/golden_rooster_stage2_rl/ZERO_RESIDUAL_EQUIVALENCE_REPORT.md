# ZERO_RESIDUAL_EQUIVALENCE_REPORT

日期：2026-12-30  
Gate：Gate 1（未启动 PPO/训练/真机；未修改冻结基线/阈值）  
工作目录：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl/`  
逐控制步误差数据：`ZERO_RESIDUAL_STEP_ERRORS.csv`（2340 行 = 3 seeds × 780 步，57 列）  
机器可读汇总：`analysis/zero_residual_summary.json`

## 1. 结论

**Gate 1 Zero-residual 等价性：PASS。**

- 固定 eval seeds **0 / 1 / 2**，原始冻结 adj6（未修改文件）与 `Adj6BatchController(residual=0)` 在相同 HOME、相同 seed/config、相同 BAM 执行器下各运行 **780 控制步**（50Hz，15.6s；200Hz 物理）。
- 目标生成路径逐控制步最大误差：
  - `raw_action`：**0.0 rad**（≤1e-5 阈值）
  - `target_final`（soft/phys clip 后、rate-limit 前）：**0.0 rad**（≤1e-5 阈值）
  - `applied`（rate-limit 后最终发送目标）：**0.0 rad**
  - `q_des_base`、`int_pre`、`int_err`、`comp_preclip`、`comp_clipped`、`obs_off`、`load_est`、`sag_app`、`lat_app`、`sag_prev`、`lat_prev`、`anchor`、`ar_anchor`：**全部最大误差 0.0**
  - `encoder_bias` 本身：0.0；仅 `bias_mapping` 重建公式 `(raw*scale+offset)-bias` 相对 `applied` 的浮点运算顺序差最大 **5.96e-8 rad**（远小于1e-5，且不影响实际 raw/applied 动作；raw/applied 均为0误差）。
- 物理状态/接触：`com`、`rpy_deg`、`joint_pos`、`joint_vel`、`root_pos`、`root_quat`、`left/right_fn`、`left/right_count`、`other_count`、`self_collision_found`、`soft_min`、`phys_min`、`max_ratio`、左右足 site pos 的最大误差均为 **0.0**。
- phase / `step_idx` / `sA` / `sB`、anchor/ar_anchor 有效性与数值、rate-limiter 触发标志：全部逐 step 匹配（rate-limited 步数 seed0/1/2 分别为 3/3/5）。
- 原始 frozen 与 batch 的 **21 项 checks 全部为 true，且逐项字典完全一致**。
- 未降低任何阈值、未修改冻结基线/官方 checks/校准文件、未用平均误差掩盖逐步误差。

## 2. 测试方法

### 2.1 A：原始冻结 adj6（未修改文件）

- 通过只读 import 加载 `learning/labs/golden_rooster_stage2_lm1b/baseline_freeze/controller_robust.py`（运行前校验 SHA `4cfbfb21…`），调用其原始 `run(args)`；不使用任何改写副本。
- 使用 `sys.settrace` 在冻结文件第 685 行（循环内 `row = dict(...)` 处，文件不可变）捕获该控制步的 locals：`raw`、`target`、`applied`、`q_des_base`、`int_pre`、`int_err`、`comp_preclip`、`comp`、`obs_off`、`load_est`、`sag_app/lat_app/sag_prev/lat_prev`、`anchor`、`ar_anchor`、`phase/sA/sB`、`encoder_bias`、`action_offset/scale` 及 `_measure` 的完整测量字典（com/rpy/joint/root/contact/soft/limits 等）。捕获逻辑不改变原控制计算，仅复制局部变量。
- 每个 seed 在**独立新进程**中运行（`tests/run_original_with_trace.py --seed s`），与原冻结脚本的命令/配置/随机性一致；冻结产物另存于 `runs/original_seed{0,1,2}/`（含原始 config/summary/metrics.csv/stdout + trace.pkl）。

### 2.2 B：Batch adj6，residual=0

- `tests/test_zero_residual_equivalence.py` 使用 `controller_batch.Adj6BatchController`（Gate1 尚未实现残差注入，等价性即控制器自身生成目标）；环境由同一个 `sf.build_smoke_cfg(1, seed, friction=1.0)`、相同 HOME 写入流程、相同 `env.reset(seed)` 构建，官方 BAM/m6/servo_p、`wonderduck.json`、kp_fw15、effective vin 6.5–8.2、delay3–6 physics steps、200Hz/50Hz 语义不变。
- 每个 seed 同样在**独立新进程**中运行 batch 侧（`--worker --seeds s`），批处理脚本主进程只负责顺序调度和汇总，任一时刻最多 1 个 GPU 进程；这一步是为了与原始终止逐 seed 进程对齐（见第3节）。
- 同一 `build_adj6_reference` 静态参考由只读冻结纯运动学函数生成；已核对 `profile_knots_q10`、`stage_B_path_q10`、`stage_B_path_qH` 与冻结 `config.json` 最大差 **0.0**，schedule 780 步 phase 与冻结 metrics 完全匹配。

### 2.3 比较项定义

逐控制步比较（同时写入 CSV 与 JSON）：

- 目标生成：`raw_action`（14维 raw joint target）、`target_final`（soft/phys clip 后、rate limit 前）、`applied`（rate limit 后最终目标）、`q_des_base`（comp/FF 前目标）、`encoder_bias`、`bias_mapping`（raw/scale/offset/encoder_bias 逆映射重建）；
- 内部状态：`int_pre`、`int_err`、`comp_preclip`、`comp_clipped`、`obs_off`、`load_est`、`sag_app`、`lat_app`、`sag_prev`、`lat_prev`、`anchor_valid/anchor`、`ar_valid/ar_anchor`、`rate_limited`（含原版 rate-limit 重构）、`phase`、`step_idx`、`sA`、`sB`；
- 接触：左右 `contact_count`、左右法向力 `left_fn/right_fn`、`other_count`、`self_collision_found`；
- 物理关键状态：`com`、`rpy_deg`、`joint_pos`、`joint_vel`、`root_pos`、`root_quat`、`soft_min_margin`、`joint_min_margin`、`actuator_max_ratio`、左右足 site pos；
- 21 checks 与 L-M1b 指标（见第5节）。

CSV 对每行给出逐步误差（max_abs/rms）；报告与 JSON 给出每 seed 的最大误差及其发生步（误差为0时发生步记为第1步，见 JSON `max_abs_step`）。

## 3. 控制器目标生成误差 vs 仿真数值误差 vs 接触动力学分叉

本阶段专门区分三类误差：

1. **控制器目标生成误差（本测试 Gate1 核心）**
   - 闭式等价：`raw_action`、`target_final`、`applied` 等最大误差 0.0；所有状态/anchor/积分/limiter 误差 0.0。
   - **无动力学 measurement-replay** 进一步隔离：把原始 trace 的每步 measurement 原样喂给 batch controller（不跑物理），`tests/test_measurement_replay.py` 对 seeds0/1/2 得到 `raw/target/applied/q_des/int_pre/int_err/comp/encoder_bias/sag/lat/anchor/ar_anchor` 最大误差**全部 0.0**（`analysis/measurement_replay_summary.json`）。因此控制器数学/状态更新/分支/anchor/promotion 与原版完全等价，不依赖物理轨迹。
2. **仿真数值误差**
   - 诊断发现：若在**同一进程顺序创建多个独立 env context**（例如先建 seed0 env 销毁后再建 seed1/seed2 env），即使 batch 控制器在早期步产生完全相同的 raw action，MuJoCo Warp/接触求解仍会出现极小数值差异（如 seed1 step41 `joint_pos` 1.86e-9、seed2 step39 `joint_pos` 1.8e-6；随后反馈使控制目标差值放大）。这不是控制器目标生成差异：measurement-replay 证明同一 measurement 下目标差 0。
3. **接触动力学分叉**
   - 上述极小物理差异在接触/摩擦约束下可被放大为后续轨迹分叉；由于它来源于仿真数值/接触求解而非控制器公式，等价性测试采用**每个 seed 独立新进程**（与原始终止逐 seed 进程同条件）来避免把环境上下文数值漂移误计为控制器误差；同时保留 measurement-replay 作为独立隔离证据。未降低 1e-5 阈值、未修改物理/BAM/接触配置。

## 4. 逐 seed 结果（闭式完整轨迹，fresh process per seed）

### 4.1 目标/状态误差

| 比较项 | seed0 max_abs / RMS | seed1 max_abs / RMS | seed2 max_abs / RMS |
|---|---:|---:|---:|
| `raw_action` (14D) | **0.0 / 0.0** | **0.0 / 0.0** | **0.0 / 0.0** |
| `target_final` | **0.0 / 0.0** | **0.0 / 0.0** | **0.0 / 0.0** |
| `applied` (rate-limit 后) | **0.0 / 0.0** | **0.0 / 0.0** | **0.0 / 0.0** |
| `q_des_base` | **0.0 / 0.0** | **0.0 / 0.0** | **0.0 / 0.0** |
| `int_pre` | **0.0** | **0.0** | **0.0** |
| `int_err` | **0.0 / 0.0** | **0.0 / 0.0** | **0.0 / 0.0** |
| `comp_preclip` | **0.0 / 0.0** | **0.0 / 0.0** | **0.0 / 0.0** |
| `comp_clipped` | **0.0** | **0.0** | **0.0** |
| `obs_off` / `load_est` | **0.0 / 0.0** | **0.0 / 0.0** | **0.0 / 0.0** |
| `sag_app` / `lat_app` / `sag_prev` / `lat_prev` | **0.0** | **0.0** | **0.0** |
| `anchor` / `ar_anchor` | **0.0 / 0.0** | **0.0 / 0.0** | **0.0 / 0.0** |
| `encoder_bias` | **0.0** | **0.0** | **0.0** |
| `bias_mapping`（重建） | 5.96e-8 (step67) | 5.96e-8 (step193) | 5.96e-8 (step4) |
| phase / `step_idx` | 全匹配 | 全匹配 | 全匹配 |
| `sA` / `sB` max_abs | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| anchor_valid / ar_valid | 全匹配 | 全匹配 | 全匹配 |
| rate_limited 标志 | 全匹配（3步触发） | 全匹配（3步触发） | 全匹配（5步触发） |
| 物理/接触（com/rpy/joint/root/contact/limits/site 等） | **0.0** | **0.0** | **0.0** |

- 目标阈值 `max_abs_target_error <= 1e-5 rad`：三 seed 均满足（实际 raw/target/applied 误差为 **0.0**）。
- `bias_mapping` 5.96e-8 仅来自诊断重建算术顺序 `((raw*scale+offset)-bias)` 与 `applied` 之间存在一次 float32 舍入差；`raw`、`applied`、`target` 本身均逐位一致，不影响控制链。
- 完整逐步误差序列见 `ZERO_RESIDUAL_STEP_ERRORS.csv`（每 seed 780 行；包含上述所有误差列及 phase/contact/pressure/physics 误差列）。

### 4.2 原始 21 项 checks

对 seeds0/1/2：原始 frozen `summary.json` checks 与 batch 重新计算 checks **全部为 true**，且两者 dict 完全相等（`checks_exact_match=True`）。21项名称/结论均为 true：

`hold_right_load_lt_50pct_bw`, `hold_left_is_primary_support_gt_50pct`, `hold_right_foot_in_contact_light`, `hold_com_margin_mean_ge_1p0mm`, `hold_com_margin_min_ge_0mm`, `left_hip_roll_soft_margin_ge_0p03rad`, `all_joint_soft_margin_ge_0p03rad`, `all_joint_soft_margin_ge_0p03rad_whole_run`, `max_torque_ratio_le_0p30`, `max_slip_le_5mm`, `no_other_body_ground_contact`, `no_self_collision_sensor`, `no_nan_or_nonfinite`, `max_tilt_le_35deg`, `no_actuator_saturation_99`, `min_physical_margin_gt_0`, `return_center_y_residual_le_2mm`, `return_center_x_residual_le_2mm`, `return_center_roll_le_3deg`, `return_center_pitch_le_3deg`, `return_center_both_feet_contact`。

### 4.3 L-M1b 指标（batch 重新计算；正式口径 `right_load_BW_pct`）

| 指标 | seed0 | seed1 | seed2 |
|---|---:|---:|---:|
| B_hold steps | 75 | 75 | 75 |
| `right_load_BW_pct` mean | **20.3378** | **19.3874** | **20.7644** |
| min | 16.4691 | 18.3981 | 17.2884 |
| median | 19.0278 | 19.2059 | 18.8954 |
| p95 | 25.6714 | 21.0361 | 25.7130 |
| max（单步峰值） | 28.8691 | 23.5980 | 31.8522 |
| 峰步 | 349 | 333 | 362 |
| 10步滚动峰值 | 23.2657 | 21.1439 | 25.0449 |
| `right_share_feet_pct` mean（辅助） | 20.3338 | 19.4018 | 20.7813 |
| `right_share_feet_pct` peak（辅助） | 29.7557 | 23.7108 | 33.1166 |
| `left_fn` max (N) | 7.3504 | 7.2555 | 7.3637 |
| `right_fn` max (N) | 4.6791 | 4.8414 | 4.6566 |
| 右足全程接触缺失步 | 0 | 0 | 0 |
| 右足 hover (z>2mm) 步 | 0 | 0 | 0 |
| 全流程 `soft_min` (rad) | 0.0350 | 0.0359 | 0.0350 |
| 滑移 L/R (mm) | 1.8492 / 4.3442 | 1.9071 / 4.6746 | 1.8439 / 4.3061 |

- 正式负载指标与辅助 feet-share 同时保留；二者略有差异，未互相替代。右足全程轻接触（`right_cnt_min>0`、`right_fn_mean>0`），**不将右足轻接触描述为真正单脚支撑**。
- 本 Gate1 的 batch 结果与冻结基线历史 nominal 三 seed 结果一致（seed0/1/2 的 `checks` 与冻结复现 summary 相同；L-M1b 口径下峰值/均值按上述正式口径报告）。

## 5. 文件 SHA 与 Git commit

| 文件 | SHA256 |
|---|---|
| `ZERO_RESIDUAL_STEP_ERRORS.csv` | `05c126ce050dc5c5af63f5b74da5b9f7eb8a58b58d1dede2c2fca6a26b3fb066` |
| `analysis/zero_residual_summary.json` | `305e96e529ac18a6761ee27453577bf2d3226eab81695d61cb0828fe9b7a751d` |
| `analysis/measurement_replay_summary.json` | `56f3899d314cbab9857c4c818a43ed50cf8bbaecec43a283a31071c7c89f5ef4` |
| `controller_batch.py` | `ce25aaabd5f9c02d5a64c0af3998235382a604b816a794e6a221e70a018fa7ef` |
| `tests/run_original_with_trace.py` | `43bcc3618c8a6d92b73e130f5ef037c9b53ddfba8712064011de839427b0070e` |
| `tests/test_zero_residual_equivalence.py` | `fd8e5ebe322362f42fed878bf34d58ee46608228f47504cbc9e84d13284166f8` |
| `tests/test_measurement_replay.py` | `f1e68ccb66b02124943b0c9a94d1178fd3960e9870c08aa49503b2052646e02c` |
| 冻结 `controller_robust.py` | `4cfbfb21bc8fb52e89068eb94a2155876b73aeb5bf41297b922cfb477e09606f` |
| 冻结 `target_trimmed_small4_adj6.json` | `0cec7e07d6e830545d6e9b0ad76ee5a0567324c2302c2e70f3e3bb6bbfbe2e29` |
| 冻结 `ff_b_trimmed_small4.json` | `2062bea4d4cb1c9689bdc99a9607c21fbd25ede1a1a5445d27c77b5c8e711440` |
| `wonderduck.json` | `dc24ebc614f8ff7572848aab0976abe4362aab098e5a7c4d75680a21c02ba58d` |

- 冻结基线 commit：`dbe5707ae5b47ce327db9d3dead10b46402d0695`
- Gate 1 文档 commit：`1fcdb6a`
- 完整清单：`analysis/gate1_manifest.json`

**Gate 1 等价性判定：PASS；本阶段结束，不自动进入 Gate 2，不创建 PPO trainer，不启动训练。**
