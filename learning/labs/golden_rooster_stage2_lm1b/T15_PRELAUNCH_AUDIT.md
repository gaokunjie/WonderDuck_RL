# L-M1b T15 启动前审计：指标定义与搜索脚本

日期：2026-12-30  
状态：**仅完成审计与脚本准备，未启动任何 T15 nominal / 扰动仿真。**  
冻结基线文件与 L-M1a 历史目录未改；`baseline_freeze/` 三个只读副本 sha256 复核仍与 manifest 一致。

## 一、指标定义审计结果

### 1. 两个右足负载指标严格区分

- `right_share_feet_pct = 100 * right_fn / (left_fn + right_fn)`：右足法向力占**实测双足支撑法向力之和**的比例（historical `right_share_pct` 即此定义）。
- `right_load_BW_pct = 100 * right_fn / (robot_mass * 9.81)`：右足法向力占**整机重量**比例；`robot_mass = sum(mj_model.body_mass)`，`weight_n = robot_mass * 9.81 = 7.6551 N`（与基线脚本完全一致）。
- 法向力来源：`smoke_left_foot_contact` / `smoke_right_foot_contact` 的 `normal_force_sum`（接触槽 contact-frame normal 分量有效值求和）；另记录 `right_fz_n`/`left_fz_n`（全局 |Fz|，来自 `_measure` 的 `right_fz/left_fz`）供交叉检查，但**不替换**官方法向力定义。
- 两种指标关系：`right_load_BW = right_share_feet * (left_fn + right_fn) / weight_n`。冻结 adj6 复现基线 B_hold 中双足法向力和/重量均值 0.9993–1.0006，故均值差仅 -0.017~+0.004pp；但单步峰值差可达 1.26pp（nominal seed0 峰值：feet 29.756% vs BW 28.870%；seed2：feet 33.112% vs BW 31.848%）。
- **正式目标指标选择（本审计结论）**：L-M1b / T15 正式目标使用 **`right_load_BW_pct`**（`right_fn / (mass*g)`），因为任务以 %BW 表述且分母固定、不受瞬态支撑力总和变化影响；`right_share_feet_pct` 同时逐 step 和汇总记录并在报告中并列展示。
- 重要审计发现：原始官方 check 名称 `hold_right_load_lt_50pct_bw` / `hold_left_is_primary_support_gt_50pct` 实际使用的是 `right_share_pct`（即 feet-share）而非 BW；**为保持历史官方 checks 不变，不重命名/不改其实现**，报告中明确其语义为 feet-share，并同时报告 `right_load_BW_pct`。

冻结基线实测（离线从 `runs/repro_*` CSV 计算，`analysis/metric_definition_audit.json`）：

| 条件/seed | B_hold 步数 | right_share_feet 均值 / min / max / 0.2s滚动max (%) | right_load_BW 均值 / min / max / 0.2s滚动max (%) | 双足和/重量均值 |
|---|---:|---:|---:|---:|
| nominal 0 | 75 | 20.334 / 15.864 / 29.756 / 23.315 | 20.338 / 16.473 / 28.870 / 23.266 | 1.00057 |
| nominal 1 | 75 | 19.401 / 18.403 / 23.706 / 21.203 | 19.387 / 18.393 / 23.592 / 21.144 | 0.99928 |
| nominal 2 | 75 | 20.781 / 17.173 / 33.112 / 25.180 | 20.764 / 17.283 / 31.848 / 25.045 | 1.00012 |
| combo 0 | 75 | 23.647 / 20.049 / 24.663 / 24.144 | 23.648 / 20.130 / 24.624 / 24.145 | 1.00002 |
| combo 1 | 75 | 20.537 / 15.617 / 23.409 / 21.047 | 20.536 / 15.780 / 23.370 / 20.991 | 0.99998 |
| combo 2 | 75 | 23.713 / 21.161 / 24.827 / 24.082 | 23.710 / 21.149 / 24.781 / 24.066 | 0.99988 |

### 2. B_hold 峰值、采样、边界、缺失数据处理规则（已固定）

- **采样**：控制步 50 Hz（`dt=0.02s`）；B_hold 定义为 phase 标签恰为 `"B_hold"` 的全部控制步，名义 1.5s = **75 步**（schedule 精确生成；包含首末步，不从两端裁掉，不做任何额外窗口平滑）；若步数 ≠75 则 `hold_window_complete=false`，候选直接失败。
- **单步峰值**：75 个 B_hold 步中 `right_load_BW_pct` 的最大值（同步报告该步号、以及 feet-share 峰值和步号）；T15 门控 **峰值 <20.0%**（严格小于）。
- **0.2 s 滚动窗口**：10 个连续控制步（0.2s），步幅 1，仅使用完整窗口；75 步共 66 个窗口（索引 0–9 至 65–74），**不填充边界、不循环、不使用不足 10 步的窗口、不跳步**；取窗口均值的最大值报告（`right_load_bw_rolling_10_max_pct` 与 feet-share 对应值）。T15 要求该值报告，正式 T15 门控按本轮要求只对均值 14–16% 和单步峰值 <20% 强制，滚动峰值作为必须报告/审计项。
- **缺失/非法数据**：B_hold 任一步 `right_fn`/`left_fn`/`weight_n` 非有限、`(left+right)<=0`、`weight_n<=0` 或接触读数缺失 → `metric_valid=false`；**禁止插值、禁止剔除缺步、禁止用 0 替代、禁止缩短窗口**；该候选直接判 T15 失败/停止升级。全流程任一步 metric_valid=false 也进入 `all_steps_metric_valid` 门控。
- **接触缺失**：任一步 `right_cnt==0` 或 `left_cnt==0`（双脚轻接触/支撑要求）即记录 `contact_missing_steps>0`，触发 `contact_missing_any=true` 并立即停止该候选；`right/left_hover_steps_z_gt_2mm` 同步统计并作为 T15 接触门控（必须为 0）。
- `right_z_mm`、`left_z_mm`、`right_upper_z_mm`、`left_upper_z_mm` 每控制步继续记录；右/左 `right_slot_mask`/`left_slot_mask` 记录 `right_foot_collision`/`left_foot_collision` 接触槽 found 位图（最多16槽；若底层 contact sensor 不返回 found 则安全回退 -1，不影响基于 `left_cnt/right_cnt/left_fn/right_fn` 的门控），另记录 `other_cnt` 与 self collision。

### 3. 接触/离地/再撞击事件与停止规则（已固定）

- `contact_missing`：任一控制步某足 `cnt==0` → **立即停止候选**。
- `unexpected_liftoff`：接触状态由 `cnt>0` 转为 `cnt==0`（任何阶段）；以及任一步 `cnt==0` 的缺失事件 → **立即停止**（T15 要求右足全程轻接触、左足全程支撑；基线 adj6 全程左右足 cnt>0、hover=0）。
- `reimpact`：某足 `cnt` 由 0→>0，或法向力由 ≤1e-6 恢复到 >0.05·weight_n → **立即停止候选**。
- `contact_switch`：接触存在期间 `cnt` 或 slot found 掩码发生变化（geom 接触点切换）；完整计数并记录前20个事件；**仅记录不单独停机**（冻结基线本身有约128–187次/run 的接触点切换，若以其停机会误杀基线），但与缺失/离地/再撞击/官方安全失败联合审计。
- `force_spike_events_gt_0p1bw`：相邻控制步法向力变化 >0.10·weight_n，记录计数/前20事件用于审计；若与 reimpact 关联则触发停机；单独的力波动报告不替代任何官方 check。
- **任何官方安全项失败（21 项中任一 false）或 T15 任一 check false → 立即停止该候选升级**，禁止改阈值继续搜索；失败 run 完整保留。

## 二、T15 搜索脚本审计结果

- 新脚本：`learning/labs/golden_rooster_stage2_lm1b/scripts/controller_lm1b_search.py`（独立文件，sha256 `1de126a560cb8b6ebbc21345c629c39e3bbfdfb4c8ffbffb7ce58ede7e60cca9`），`py_compile` 与 `--help` 通过；**尚未执行任何仿真**。
- 相对冻结 `baseline_freeze/controller_robust.py` 的改动范围（静态 diff 审计）：
  1. 仅新增一个卸载目标参数 `--dlhr-b`（默认 0）：在 B 相位目标 `left_hip_roll` 上叠加 `dlhr_b * sB`（B_hold sB=1；A 相 sB=0 不变；B_transfer/B_return 由既有目标速率限制平滑）；**不包含 P2 参数/实现，因此结构上不可能同时改 P1+P2**。
  2. 所有冻结控制器参数、增益、全姿态 B 前馈、center 矢状面修复、积分泄漏、A 相偏置、时序、BAM 标定/接触配置、官方 checks 全部沿用冻结基线代码，无修改。
  3. 新增 per-step 日志：`right_share_feet_pct`、`right_load_bw_pct`、`left_load_bw_pct`、`left_fz_n`、`right_fz_n`、`metric_valid`、左右 `slot_mask`、左腿 5 关节 soft margin 与 `left_leg_soft_min/arg`；保留原有每步法向力、接触计数、足底/上足高度、滑移、10 腿+4 头关节 des/act/err/cmd/comp/int、site xy。
  4. 新增 `summary["lm1b_metrics"]`（B_hold 双指标 mean/min/median/p95/max、峰值步号、10步滚动峰值、>10/12/15/20% 步数、左足最大法向力、接触事件、左腿误差与软限位、各阶段滑移、center 末10步残差）、`lm1b_t15_checks`（9 项：B_hold 75步完整、hold_metric_valid、全步 metric_valid、right_load_BW 均值 14–16%、峰值<20%、左右足全程接触且hover=0、无意外离地、无再撞击、全部21项官方 checks）与 `lm1b_stop_flags`；`pass`/`checks` 保持原始 21 项官方定义不变，新增 `pass_lm1b_t15`。
  5. config.json 内记录 `lm1b_search.knob/dlhr_b_rad/metrics/script_sha256/baseline_manifest`，确保参数与版本可追溯。
- 静态审计注意项：
  - 官方 `no_nan_or_nonfinite` 历史实现只检查 com/rpy，新脚本不改它；另以 `all_steps_metric_valid`/`hold_metric_valid` 保证力/分母非有限时 T15 判失败，避免漏检。
  - `slot_mask` 依赖 `sf._contact_data` 的 found 结构，异常时回退 -1；主要停机/门控使用稳定的 `left_cnt/right_cnt/left_fn/right_fn`，不依赖 mask 的可用性。
  - 接触 geom 说明：foot contact sensor 的 primary geom 固定为 `left_foot_collision`/`right_foot_collision`（匹配单 geom），因此 geom 时间序列由 foot sensor 接触计数+slot mask+足底/上足 min z 表示；其他身体接触由 `other_cnt`/self sensor 记录。
- 计划 T15 nominal 命令（确认后才运行；每次 `<delta>` 只改一个参数，seed0/1/2 各一次，冻结文件绝对路径）：
```bash
python scripts/controller_lm1b_search.py \
  --scheme C4 --path-style direct --z-arc 0.008 --return-b-s 4.0 \
  --kp-lat-y 0 --kp-lat-roll 0 --kd-lat-vy 0 --sag-a-return 1 --sag-a-gain 0.5 \
  --kp-joint 1.53929 --ki-joint 0.70059 --support-ki-scale 2.0254 \
  --ff-lhr 0 --center-sagittal 1 --int-leak 0.5 --a-lhr-bias -0.02 \
  --target-json baseline_freeze/target_trimmed_small4_adj6.json \
  --ff-b-json baseline_freeze/ff_b_trimmed_small4.json \
  --dlhr-b <delta> --seed <0|1|2> --out-dir runs/t15_dlhr_<delta>_seed<seed>
```
- 计划 T15 初始扫描：从 dlhr_b=0（冻结 adj6，已知右足负载均值约19.4–20.8%BW）向右增加到小步长初值 +0.004、+0.008、+0.012 rad（单参数分支；若软限位/安全先约束则记录并停止该方向）；每个候选先跑 nominal 3 seeds，三 seed 全部 `pass_lm1b_t15=true` 才保留作为 T15 候选，并进入后续扰动复验；否则失败 run 保留，不进入 T12/T10/PPO。并行最多 3 个，每批后检查无残留进程/内存。
