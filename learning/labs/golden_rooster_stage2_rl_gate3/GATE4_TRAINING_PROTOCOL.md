# GATE4_TRAINING_PROTOCOL

日期：2026-12-30  
Gate：Gate 4（**T15 受控 Residual PPO 训练协议设计，仅协议/预审计；未获批准不得启动任何训练或仿真进程**）  
项目目录：`learning/labs/golden_rooster_stage2_rl_gate3/`  
证据目录：`analysis/gate4_*`、`analysis/eval_smoke_model10.json`、Gate1/2/3 只读 manifest

> 证据分级：**A** 已由测试/代码/日志证明；**B** 现有数据观察；**C** 未验证训练假设；**D** 建议但未批准配置。本协议整体属于 **D（待批准）**；不能把协议参数当作已训练验证结论。

## 1. 范围与不可变约束

- **仅设计 T15**；不设计/不启动 T12、T10、Phase2、真机/长训。
- Gate1/Gate2/Gate3 已通过文件、冻结基线、原始21 checks、安全阈值、既有 smoke checkpoint、历史 run全部只读（A：Gate3 manifest SHA 已校验，见 `analysis/gate4_evidence_before.json`）。
- 禁止修改：frozen adj6/target/feedforward、BAM calibration `wonderduck.json`、Gate1 `controller_batch.py`、Gate2 residual controller/obs/rewards/terminations/evaluator、Gate3代码/manifest/smoke artifacts、原始21 checks/安全终止阈值。
- 任何新的 T15 reward/日志/训练脚本必须在新独立 Gate4 工作子目录或新 Gate4 文件中版本化实现，不覆盖 Gate1-3 文件；改动须先unit test/回归审计并获批准。
- 禁止为了降低右足负载而修改/放宽安全终止阈值或原始21 checks（A约束）；训练可新增更严格监控/停止规则，但不能替代评估。
- 只允许单训练进程；并发全局最多3进程，绝不第4个；本阶段不启动任何进程（A：Gate4仅离线分析）。

## 2. T15 对目标与成功判据（引用冻结 T15 口径）

- T15 阶段目标（沿用 Gate2/L-M1b 既有 T15 口径，**不修改**）：B_hold 75控制步（1.5s）实测 `right_load_BW_pct` 均值 **14–16%**，单步峰值 **<20%**，右足保持轻接触；完整 HOME→A→B→hold→return→center 780步，原始21 checks全通过。若后续要加入 rolling10/steps_gt15/hover/reimpact 硬门控，必须由用户另行确认定义；本协议将 rolling10、steps_gt15等作为必须报告的风险/selection诊断，不静默改写原21阈值/T15数值。
- **正式验收口径**：`right_load_BW_pct = 100*right_fn/(sum(body_mass)*9.81)`（weight_n=7.6551N）；右足轻接触不是真正单脚支撑；不得以 average-only、train reward、短 rollout 或未完成780步episode判成功（A：Gate2/3 evaluator contract）。

## 3. 启动前必须完成的预实现审计（P0；未批准前不做）

1. **T15 reward v1（D未批准）**：由 `GATE4_REWARD_AUDIT.md` 发现 current reward与T15 band冲突，建议在独立文件实现T15专用版本并先审计：
   - load band: 目标15% with band14–16；带内高/满额、带外双侧惩罚（避免<14仍满额、避免rolling12惩罚对抗mean15）；保留正式 `right_load_BW_pct` 输入；
   - peak: 保持soft≤18% (<20% T15门控留余量)，建议硬边界/evaluator gate不变；
   - rolling10: T15阶段不作为对抗mean15的惩罚项（可禁用T15 reward中rolling penalty或软阈值≥16%，T10再恢复12%）；仍必须每step/评估记录；
   - steps_gt15: T15不直接惩罚（mean15必然大量>15步骤；T10再作为门控）；只记录；
   - positive load reward增加实际双足接触/hover门控（右cnt>0/left_cnt>0/right_z≤2mm；不修改官方定义）；
   - slip barrier加强（不修改官方5mm阈值），避免4.3→4.9mm的微小惩罚被1pp load收益覆盖；
   - support_com非B_hold避免恒+2常数饱和/phase-gating，posture参考/权重需重审（当前smoke posture幅值>load）；
   - terminal return bonus不改变评估；不作为T15验收。
   - **必须**：新reward组件unit tests（方向/门控/相位/T15 band/tradeoff），并与基线轨迹重放审计（无仿真）后才可进入训练。
2. **稳定性日志补齐（D未批准，但训练前必须）**：Gate4日志审计（A）发现 Gate3 smoke 只记录 action_std/entropy/value/surrogate/lr；**缺少 approx_kl、actor/critic pre-clip grad norm、actor/critic normalizer count/mean_l2/min_std/zero-std-dim**。训练前新增独立日志（不改冻结代码）：每update记录 approx_kl mean/max、grad norms、normalizer statistics、value/policy/entropy、lr、reward components、safety termination counts；并在新日志上跑1–2次离线/极小预检测试（经单独批准，非本轮）。
3. **Evaluator T15汇总扩展（只读包装，不改21 checks）**：评估输出显式 `t15_pass` per seed/all、与冻结adj6基线差值、完整报告字段；独立worker/fixed seeds0/1/2。
4. **恢复/隔离复核**：复用Gate3 `tests/test_checkpoint_resume.py`、`test_timeout_bootstrap.py`、`test_env_auto_reset.py` 通过结果；新配置/新reward后需重跑等价回归/预测试，确认不会改变原21 checks/evaluator语义。

## 4. T15 训练配置（D建议；版本标识 `gate4_t15_v1`）

### 4.1 环境/动作/观测（A继承Gate3已审计合同，除非proposal明确变更）
- **num_envs = 64 显式**（禁止自动env推导；不启动256/512）；单训练进程。
- episode 780控制步；50Hz控制/200Hz物理；官方BAM m6/servo_p、kp_fw15、effective vin_range6.5–8.2、delay3–6 physics steps、soft factor0.9、wonderduck.json SHA `dc24ebc6…` 不变；
- actor 59D/critic78D/action14D；residual scale0.01rad；action clip[-1,1]；残差注入q_base_pre后、冻结clip/rate limiter前；冻结控制器/PPO结构不改；
- 训练条件（初始T15）：nominal friction=1.0、startup foot_friction/encoder_bias/expand_bam_friction_fields同Gate3 smoke栈；不加interval push；不附加额外DR（若后续需要DR，另行Gate/审计；不得改变评估物理/阈值）。Observation noise/encoder bias保持与Gate3/Gate2合同一致。
- 训练seed：主 `train_seed=2001`（与eval seeds0/1/2、smoke seed1001严格分离）；如需多训练seed复现，只允许训练seed集合 `{2001,2002,2003}`，绝不用0/1/2做训练，绝不用训练seed结果替代eval结果。

### 4.2 PPO/rollout/update/minibatch/lr
| 参数 | T15协议值 | 状态/依据 |
|---|---|---|
| algorithm | rsl_rl 5.0.1 PPO，直接调用；官方 WonderDuckOnPolicyRunner不改 | A（Gate3已验证） |
| rollout | `num_envs=64`, `num_steps_per_env=24` → 1536 transitions/iteration；每env每iteration 24步 | A smoke实测；D保留 |
| update | `num_learning_epochs=5`, `num_mini_batches=4` → 384 transitions/minibatch | A Gate3配置；D保留 |
| **learning rate** | **建议 fixed lr = 1e-4**（T15首个版本，不用adaptive自动lr） | D未批准；B依据：smoke10 iter adaptive lr在1e-5~2.56e-4振荡、多次触floor1e-5（384样本minibatch KL噪声）；fixed便于审计/停止。未被训练验证；如不批准则保持Gate3 adaptive，并强制KL日志与停止规则 |
| gamma / lam | 0.995 / 0.95 | A Gate3配置；D保留 |
| clip_param | 0.2 | A |
| entropy_coef | 0.01 | A |
| value_loss_coef / clipped value | 1.0 / True | A |
| max_grad_norm | 1.0 | A |
| advantage norm | false（全rollout） | A |
| actor/critic | MLP(512,256,128) ELU，obs_normalization=True；actor Gaussian init_std=0.3；output layer gain0.01/bias0 | A Gate3配置；C训练效果未验证 |
| optimizer | Adam | A |
| symmetry/RND/BC | 全部关闭 | A（Gate3 smoke配置） |
| action clip / residual scale | 1.0 / 0.01 rad | A Gate2/3冻结接口 |

### 4.3 预算估算与选择依据（B/C/D）
- Gate3 smoke实测单进程64env：总10.26s/10iter ≈ **1.03 s/iter**（collect0.963s/iter + update0.056s/iter）；GPU峰值1.76GB，CPU RSS8.27GB，env steps/s≈1496。T15训练加入额外日志/KL/grad/normalizer统计后按 **1.1–1.6 s/iter** 估算（C未验证；不可当作保证）。
- 一个完整780步episode相当于 `780/24 = 32.5` iterations/环境；6000 iterations相当于每环境144,000控制步≈**184.6 episode-equivalents**，包含约184个 B_hold（75步）窗口（若未早停）；1000 iterations≈30.8 episode-equivalents；250≈7.7。
- 估算（单进程，不含评测）：250 iter≈4.6–6.7min；1000≈18–27min；2000≈37–53min；4000≈73–107min；6000≈110–160min。Checkpoint约4.7MB/个（Gate3实测）；每100 iter保存，6000共≤60个≈282MB/run；全部日志另计。
- 选择6000为**上限**而非“足够训练量”结论；不假设收敛所需的iteration数；分段审批、独立评估、早停优先；不得自动扩至6000以上或自动转T12/T10。
- 评测成本未从smoke独立测量完整耗时，但每checkpoint必须独立3 seeds完整780步；评测期间不得与训练同时争用/污染环境（建议停止/暂停训练进程后顺序评测；最多1个训练进程/最多3全局进程）。

## 5. 保守分段训练计划（D，未批准）

每段有go/no-go人工审计；不自动扩展下一段；段间先保存checkpoint、离线汇总、独立eval、稳定性/安全审计。

| 段 | 预算/iteration | 累计iteration | 主要目的 | 强制eval点 | 进入下一段条件（D） |
|---|---:|---:|---|---|---|
| P0 | 0 | 0 | T15 reward v1/logging/eval summary实现+单测+基线重放；配置/恢复/回归预测试 | 只离线测试 | 用户批准P0产物/新配置；原Gate1-3证据SHA不变 |
| S0 | 250 | 250 | 首次覆盖≈7.7完整episode-equivalents/env，确认完整780/B_hold出现、reward/日志/KL/梯度/normalizer无基础异常 | 0(若save model_0), 250 | 无硬停止；S0评估完整/安全/日志齐全；有保守进展或问题已解释；用户批准 |
| S1 | 750 | 1000 | 建立初步趋势/奖励尺度稳定性；T15 band行为审计 | 500, 750, 1000 | 无硬停止；eval可比较；无持续退化；用户批准 |
| S2 | 1000 | 2000 | 更充分轨迹/多个checkpoint对比 | 1250,1500,1750,2000 | 同S1；若best无进展触发review pause |
| S3 | 2000 | 4000 | 在稳定曲线下延长；尝试达到T15 gate | 2500,3000,3500,4000 | 同S2；仅当best有改善趋势且稳定性合格 |
| S4(optional) | 2000 | 6000(max) | 最终受控延长；达到硬预算上限即停止 | 4500,5000,5500,6000 | 达到T15 pass或max停止；不自动再扩 |

- **checkpoint间隔**：每 **100 iterations** 保存 `model_<completed_iter>.pt`，并在 training start 保存 `model_0.pt`（新增要求，D；保留初始近零残差策略供对比/恢复）；每段末/提前停止/异常时额外保存；保存文件唯一，不覆盖历史；保留所有checkpoint（不删除低分/失败）。
- **独立evaluator频率**：在iteration 250/500/750/1000每250评估，之后每500评估；每个段末与提前停止前必须评估；每次评估使用**新进程、单env、确定性策略、完整780步、固定eval seeds 0/1/2**，训练进程暂停/停止；每次保存 `eval/*.json` 与 rows CSV，不覆盖历史。S0 iter0的model_0可评估作为初始近零残差 sanity，冻结adj6基线继续作为正式对照（禁止用训练seed做eval）。
- 若在某个checkpoint已满足T15正式成功判据且全部安全/隔离检查通过：停止训练并报告候选，不自动进入T12/T10或扩展预算；等待人工确认是否做后续鲁棒性/阶段。

## 6. 成功判据与 checkpoint 选择规则（D提案，引用冻结口径）

### 6.1 每个候选checkpoint必须完成（A/B约束）
- 独立 worker/single env/deterministic policy/完整780步/seeds0/1/2；任何seed未完成780、提前safety终止、原始21 checks任一false、NaN/Inf → **不合格**，不得用训练reward/short rollout/均值掩盖。
- 报告字段：T15_mean (B_hold right_load_BW mean per seed)、single-step peak、rolling10 peak、steps_gt15、contact loss、hover、reimpact、COM margin mean/min、slip L/R、soft margin、torque ratio、saturation、return residual、原始21 checks；并与冻结adj6 baseline（Gate1/3既有 nominal seeds0/1/2 formal指标：mean20.338/19.387/20.764%，peak28.869/23.598/31.852%，rolling23.266/21.144/25.045%，steps_gt15=75/75/75）对照。
- **T15正式成功**（沿用既有冻结T15口径，不改）：每个eval seed（0/1/2）B_hold `right_load_BW` mean ∈[14,16]%、single-step peak<20%、右足全程轻接触，且完整780步+原始21 checks全true。rolling10/steps_gt15/COM/slip/soft/torque/return作为必须输出的风险指标；若用户希望把它们加入T15硬门控必须另行书面确认并冻结，不在本协议自动放宽/收紧原21 checks。

### 6.2 Best checkpoint selection（D）
仅从**eligible checkpoints**中选择：
- eligible：3 seeds均complete780、21/21 checks true、无contact loss/safety termination；建议additional requirement（D）无hover(z>2mm)/reimpact，否则只可列审查候选不自动选best。
- 排序键（lexicographic）：1) `T15_pass_all_seeds`（True优先）；2) `max_seed_band_violation_pp = max_s(max(0,14-mean_s,mean_s-16))`；3) `max_seed_single_step_peak_pct`；4) `max_seed_rolling10_peak_pct`；5) `max_seed_return_xy_residual_mm`；6) `max_seed_right_slip_mm`；越小越好。
- 若没有eligible checkpoint：不准宣布best/成功；记录失败并停止段，等待人工审阅；不得修改阈值制造eligible。
- best checkpoint路径/SHA/完整eval JSON写入 `T15_CANDIDATE.json`（新文件），原run/checkpoint不覆盖；所有checkpoint保留供审计。

## 7. 停止、退化、无改善与中断恢复（摘要，完整阈值见GATE4_STOPPING_RULES.md）

- **立即停止（硬）**：NaN/Inf（loss/obs/reward/action/params/normalizer/checkpoint）、OOM、env reset/controller异常、非有限或非法动作、checkpoint恢复不一致、eval任一seed未完整780/原始21 checks失败/安全终止、数据/seed隔离错误、进程数>3或并发违规、文件基线被修改。
- **策略退化/异常（暂停段等待审阅）**：连续两个eval中最新checkpoint的T15 worst-seed mean比之前best恶化>1.0pp（≥2 seeds）或single peak恶化>5pp；policy std/KL/entropy/value loss/grad norm/reward scale超review阈值；训练safety termination率>5%（单24步rollout）或任何catastrophic reason；normalizer phase/mean/std异常（详见停止规则）。
- **无改善**：S0/S1等段末已有eval中，若连续两个eval点（相隔≥250 iter）best eligible T15 band violation无改善（尚未pass），暂停并人工审阅，不自动扩展预算；无改善定义不替代硬安全失败。
- **中断恢复**：仅从已保存checkpoint恢复；恢复必须在新run/segment目录或保存完整resume记录，不覆盖旧run；验证actor输出/normalizer/optimizer/iteration/RNG（Gate3已测）；恢复后继续iteration计数，不重置历史；若不一致/anomaly立即停止；所有父run/checkpoint/日志/失败记录保留。环境episode从新episode开始（与Gate3 checkpoint contract一致，不宣称轨迹级精确续接）。
- **日志要求**：每run保存 config/run_meta/env_metadata、stdout、metrics_step/iteration/episode CSV、TensorBoard、resources、summary、failure.json（若有）、checkpoints、所有eval JSON/rows；记录训练/评估seed、query参数、代码与Gate1/2/3 manifest SHA、内部/外部rng状态；所有run目录unique不覆盖。

## 8. 预算/资源/风险边界

- 单进程64env smoke实测GPU峰值1.76GB、CPU RSS8.27GB；T15按同等环境预计单进程资源相近（额外日志少量），远低于16GB/30GB；禁止256/512 env；GPU利用率预计约40–50%（smoke实测），需在T15运行资源日志中持续记录并监控。
- 预算上限6000 iter，预计1.7–2.7h训练+分段eval overhead（C估算；非承诺）；不假设足够；分段提前停止/失败保留。
- 本协议 **未批准、未执行**；等待人工审阅并决定是否实现P0/启动S0。

## 9. 文件 SHA / commit

- `GATE4_TRAINING_PROTOCOL.md` / 其他Gate4报告纳入 `gate4_manifest.json` SHA清单。
- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate4 docs commit `a7d133c6c2791f7ca306d600f08423a059c163bd`。
**本文件仅协议设计；没有启动任何训练或仿真进程。**
