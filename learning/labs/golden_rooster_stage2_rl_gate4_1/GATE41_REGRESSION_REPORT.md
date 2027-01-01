# GATE41_REGRESSION_REPORT

日期：2026-12-30  
Gate：Gate 4.1（独立实现/单测/离线验证/PPO telemetry 的回归与冻结保护报告；**未启动任何训练或仿真进程**）  
独立工作目录：`learning/labs/golden_rooster_stage2_rl_gate4_1/`  
Git：分支 `golden-rooster-stage1`，Gate4.1 docs commit `dfed7dae1bfc2761600941bb4657eb28568df450`（前序 Gate4 docs `a7d133c6c2791f7ca306d600f08423a059c163bd`，冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`）

> 证据分级：**A** 已由测试/证据快照证明；**B** 离线数据观察；**C** 未训练验证假设；**D** 未批准建议。

## 1. 修改/未变文件与冻结资产保护（A）

### 1.1 修改文件
- Git 仓库内仅追加 `wonderduck_rl/docs/golden_rooster/03_actuator_identification_and_gpu.md`（Gate4.1 摘要），commit `dfed7dae1bfc2761600941bb4657eb28568df450`（工作树 clean）；**未修改**仓库代码、官方任务、BAM 标定、Gate1–4 文件。
- Gate4.1 所有新代码/测试/分析/报告均写入独立目录 `learning/labs/golden_rooster_stage2_rl_gate4_1/`，未覆盖/删除任何历史 run、checkpoint、日志或失败实验。

### 1.2 Gate1/2/3/4 冻结证据校验（A：`gate41_evidence.py` before/after + `tests/test_frozen_sha_regression.py`）

| 证据 | 文件 | 期望 SHA256 | 校验结果 |
|---|---|---|---:|
| Gate1 manifest | `golden_rooster_stage2_rl/analysis/gate1_manifest.json` | `2490d029b53af92ce581f95c1a98d914db573cf7b6af2241a7b958b14b5c97d0` | 一致 |
| Gate2 manifest | `golden_rooster_stage2_rl_gate2/gate2_manifest.json` | `1285f2f39e1806770eb30e212612e92c85d84f3588c11cfc2ca612598997cbfc` | 一致 |
| Gate3 manifest | `golden_rooster_stage2_rl_gate3/gate3_manifest.json` | `ce6819dfef16c6f7848b50f86a7e0621d75908694da13f7d8df893f6b4063f13` | 一致 |
| Gate4 manifest | `golden_rooster_stage2_rl_gate3/gate4_manifest.json` | `4099a39428497ad145472e0f7f2faca67237fe701f46c439873c3db4e7d29dd4` | 一致 |

- 文件条目校验总数：**100**（Gate1 12 + Gate2 35 + Gate3 42 + Gate4 11）；变更条目 **0**。
- 冻结基线/BAM（`frozen_baseline_sha256`）：`controller_robust.py` `4cfbfb21…`、`target_trimmed_small4_adj6.json` `0cec7e07…`、`ff_b_trimmed_small4.json` `2062bea4…`、`wonderduck.json` `dc24ebc6…` 全部一致。
- 冻结 Gate3 smoke 相关 artifact（`model_5.pt` `923f1651…`、`model_10.pt` `8193ec2f…`、`eval_smoke_model10.json` `95954535…`）在 Gate4 manifest/evidence 中保留，未改。
- 证据快照：`analysis/gate41_evidence_before.json`、`analysis/gate41_evidence_after.json`（SHA 见 `gate41_manifest.json`）；`tests/test_frozen_sha_regression.py` 4 tests 全部 PASS。
- 原始 21 checks、安全终止阈值、BAM 标定、冻结控制器/目标/前馈/官方任务均未修改。

## 2. 新增文件与测试（A）

### 2.1 新增独立目录文件
- 实现：`reward_v1.py`（独立 T15 Reward v1；不 import 旧 rewards）、`ppo_telemetry.py`（独立 TelemetryPPO/Recorder/TerminationTelemetry/normalizer per-dim 统计）、`gate41_offline_validation.py`、`gate41_evidence.py`。
- 测试：`tests/test_reward_v1.py`（18）、`tests/test_ppo_telemetry.py`（7）、`tests/test_offline_validation.py`（4）、`tests/test_frozen_sha_regression.py`（4）。
- 离线产物：`analysis/gate41_offline_validation.json`、`analysis/gate41_load_candidates.csv`、`analysis/gate41_rolling_peak_table.csv`、`analysis/gate41_slip_table.csv`、`analysis/gate41_synthetic_cases.csv`、`analysis/figures/gate41_load_candidates.png`、`analysis/figures/gate41_slip_barrier.png`、`analysis/offline_run.log`、`analysis/gate41_evidence_before.json`、`analysis/gate41_evidence_after.json`。
- 交付报告：`GATE41_REWARD_DESIGN.md`、`GATE41_OFFLINE_REWARD_VALIDATION.md`、`GATE41_TELEMETRY_AUDIT.md`、`GATE41_STOPPING_RULES.md`、`GATE41_REGRESSION_REPORT.md`、`GATE41_RISK_REGISTER.md`、`gate41_manifest.json`。

### 2.2 测试执行结果（A）

命令：
```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --with pytest pytest /home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_gate4_1/tests -q --disable-warnings
```
结果：**33 passed, 0 failed**（1 warning，来自上游库导入告警等，无测试失败）。

| 测试文件 | 数量 | 覆盖要求 | 结果 |
|---|---:|---|---|
| `tests/test_reward_v1.py` | 18 | load 两候选/边界/方向/无平台；rolling 完整窗口/相容/不冲突/峰值遮蔽；peak 方向/phase/梯度；contact gate 有效/hover/接触丢失/reimpact/槽切换/缺 mask fail-closed；slip 小滑移温和/近5mm陡增/5mm阈值不改；support B_hold-only/门控/COM近零；posture phase 权重且不改安全阈值；terminal checklist fail-closed/缺项/False/bonus 门控；aggregate finite/NaN 报错；phase gating；全组件有限 | 18/18 PASS |
| `tests/test_ppo_telemetry.py` | 7 | synthetic PPO update fixed/adaptive 与 stock 数学一致（state/loss/optimizer/lr）；13+字段存在且有限；obs名称59/78；normalizer per-dim/未访问phase std=0不误报/非phase常量分类/NaN异常；termination rate/reason口径；CSV主表+长表+TB fake；真实 SummaryWriter event；不支持配置显式失败 | 7/7 PASS |
| `tests/test_offline_validation.py` | 4 | 12合成案例齐全/字段齐全/全符合预期/交叉检查；具体案例量化断言；候选/slip表/图存在；baseline/model10 replay gate/delta断言 | 4/4 PASS |
| `tests/test_frozen_sha_regression.py` | 4 | Gate1–4 manifest SHA/文件条目；冻结基线/BAM；Gate4.1 源码隔离；独立目录 | 4/4 PASS |

### 2.3 要求覆盖对照
- Reward 组件/边界/方向/contact/slip/phase/terminal/finite：`test_reward_v1.py` 全部覆盖；离线 12 案例全部 `expected_ok=True`、交叉检查 `all_cross_checks_ok=True`。
- 旧/新 reward 离线对照：`gate41_offline_validation.py` 生成 baseline/model10 old/new 与 12 合成案例表；见 `GATE41_OFFLINE_REWARD_VALIDATION.md`。
- PPO update 数学一致性：fixed/adaptive 测试中 actor/critic state max diff **0.0**、loss dict 差 <1e-12、optimizer state tensors 完全相等、lr 相等；未运行真实训练。
- Gate2/3 frozen SHA regression：`test_frozen_sha_regression.py` 与 `gate41_evidence.py` before/after；未改任何 Gate1–4 冻结文件。
- 测试失败时未放宽任何阈值/期望；所有测试最终通过。

## 3. Reward v1 与旧版差异摘要（A 代码/B 离线观察；C 未训练验证）

| 维度 | 旧 Gate2/3 reward | Gate4.1 Reward v1 | 离线/数值证据 |
|---|---|---|---|
| Load | ≤15% 饱和4.0，无下界；phase权重 .25/1/.5 | [14,16] 4.0，外侧±0.5/pp双侧线性；B_hold only；正向×contact gate×safe，负向保留 | A：10% 2.0、12% 3.0、14–16% 4.0、18% 3.0、25% -0.5；旧10/12/14/15均4.0 |
| Rolling10 | soft12，const15扣-0.18，≤12不扣；与T15冲突 | 对称[14,16]带，scale2/weight0.5；带内0；完整10步窗口/B_hold only | A：const15 0，const12 -0.5，新组合12=2.5<15=4.0；旧12=4.0>15=3.82 |
| Peak | soft18/scale5/w1，phase .25/1/.5 | 保留同公式/权重/phase；负项不 gate | A：20 -0.16、22 -0.64、25 -1.96；合成案例4 rolling=0但peak min=-1.96 |
| Contact gate | 仅safe_mask（cnt>0终止） | 双足cnt>0、z≤2mm、无reimpact、槽mask不变；缺mask fail-closed | A：hover/contact loss案例 load 1→0（旧4）；槽切换单测 false |
| Slip | base 左.3/右.5 quadratic /5mm | base .10/.15 + 3.75mm起3次barrier 左1.5/右2.0；5mm不改 | A：4.3→4.9旧Δ-0.110，新Δ-1.420；4.9新-1.701 vs 旧-0.480 |
| Support COM | 非B_hold恒+2常数 | 仅B_hold；正项×safe×contact gate | B：基线all 2.029→0.221；B_hold 2.298不变；smoke旧恒+2问题消除（C训练效果待验证） |
| Posture | 非B_hold phase权重0.5/0.5/1/.5/.5 | B_hold保持1.0/ref/σ；非B_hold降为.10/.15/.20/.10/.15 | B：基线all -0.172→-0.035；案例10旧-3.775→新-0.779；安全阈值未改 |
| Terminal | 简化末步checks；缺force>5%BW/全轨迹检查 | 20项显式fail-closed清单；dense+bonus均需safe+contact gate | A：案例11旧return max6.779 vs 新1.899；缺项/False测试均拒绝bonus |
| Telemetry | 缺 KL/grad/normalizer per-dim/EV/safety reasons | 独立 TelemetryPPO/Recorder 全部补齐 | A：7 tests；fixed/adaptive math diff0.0；33 tests合计全PASS |

- 离线数值摘要（B，非训练结论）：baseline B_hold old/new total `2.1260→1.2985`（Δ-0.8274，主要 new rolling [14,16] 对~20%负载更强）；all `2.1664→0.0417`（Δ-2.1247，主要非B_hold support常数消除-1.8077/posture+0.1375/load-0.4059）；model10 B_hold `1.7375→1.0303`（Δ-0.7072，含soft scalar proxy -0.6031对old/new相同；绝对值与Gate4未计proxy的total不同已注明）。这些只说明公式重估，不证明训练效果。

## 4. 训练/仿真进程核查（A）

- 本阶段未执行 `train_residual_ppo.py`、`eval_residual.py`、`residual_vec_env`、任何 env.step/物理仿真、64env smoke、256/512 env、长训、真机命令；仅执行只读数据加载/纯函数/torch CPU tensor 单测/synthetic PPO update unit test。
- `gate41_evidence.py` 记录 `ps` 扫描（`train_residual_ppo|eval_residual|residual_trainer|residual_vec_env|mjlab|mujoco|gate41_offline`）无训练/仿真进程；见 before/after JSON。
- 测试中无 env/trainer import：`tests/test_frozen_sha_regression.py` 检查 `reward_v1.py`/`ppo_telemetry.py` 不 import `rewards`/`residual_vec_env`/`residual_trainer`；telemetry 测试只用 synthetic tensor/MLP。
- 明确声明：**没有启动过任何训练或仿真进程**。

## 5. A/B/C/D 总结与停点

- **A**：33/33 tests PASS；Gate1–4 四 manifest SHA 与 100 文件条目 + 冻结基线/BAM 全一致；独立目录/隔离源码；before/after evidence；git docs commit `dfed7da…`；无训练/仿真进程。
- **B**：离线重放与12合成案例符合新设计预期；旧 reward 漏洞（load平台/rolling冲突/slip弱/常数support/posture主导/terminal简化）均已量化；模型/基线 replay 限制（缺槽mask/ proxy）已记录。
- **C**：训练能否学会 T15、是否出现新 reward 尺度问题（rolling 对高负载更强、contact gate过严/槽切换、slip barrier 参数、posture 降温是否影响过渡）以及停止阈值是否合理，均未训练验证。
- **D**：新 reward/telemetry/停止规则均待用户审阅；训练前需将 reward_v1/telemetry/slot mask/terminal checklist 集成到未来经批准的独立 Gate4.1 trainer/env 并获批；**本阶段无训练授权，完成后停止**，不会自动启动任何 64env/长训/后续阶段。
