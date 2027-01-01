# GATE41_STOPPING_RULES

日期：2026-12-30  
Gate：Gate 4.1（复核 Gate4 停止规则；**仅规则审计/口径明确，未启动训练或仿真**）  
依据：Gate4 `GATE4_STOPPING_RULES.md`、Gate4.1 `ppo_telemetry.py` + `GATE41_TELEMETRY_AUDIT.md`、Gate3 smoke/eval、Gate4.1 单元测试/离线重放

> 证据分级：**A** 已由测试/代码/日志证明；**B** 现有数据观察；**C** 未验证假设；**D** 临时建议阈值/规则（未训练验证、未批准）。  
> 复核结论：Gate4 的所有 review/hard 数值阈值 **全部仍是 D（临时工程监控建议）**，没有任何一条被现有数据验证为物理安全标准；`E=现有数据是否验证` 全部为 **否/不足以验证**（smoke 10iter 或 synthetic 单测只能证明日志链路/尺度，不能验证训练阈值）。任何阈值调整只影响训练监控/暂停/停止，**不得**放宽/替代原21 checks、安全终止阈值或冻结控制器/BAM/基线。

## 1. 统计口径总则（A：新 telemetry 实现定义）

- **采样频率**：稳定性标量按每 PPO update（每 iteration）记录一行；T15 配置 64 env × 24 steps、5 epochs × 4 minibatches=20 minibatch/update。T15 尚无真实训练数据。
- **A 口径**中列出的字段名与 `ppo_telemetry.py` 一致；`approx_kl_mean/max`、pre/post grad norm、normalizer 分维/汇总、EV、safety termination 口径见 `GATE41_TELEMETRY_AUDIT.md` §3–5。
- **C 动作**：`hard stop` = 立即停止训练进程、保留全部日志/最新 checkpoint/不自动续训；`review/pause` = 暂停并人工审计，不自动回滚覆盖或续跑；`success early stop` = 记录候选并停止，不自动继续/T12/T10/真机。
- **D**：Gate4 阈值原样保留在“临时建议”状态；Gate4.1 不新增/不放宽/不自动批准任何阈值；若未来经批准调整，只改监控规则且必须重新冻结记录。
- **E**：现有数据“否/不足”表示没有真实 T15 长训/多 eval 点可用于验证该阈值；具体已有证据在备注列（A/B）。

## 2. 立即硬停止（hard stop）逐条复核

| ID | 规则/阈值 | A 统计口径（字段/频率） | B 触发条件 | C 触发动作 | D 仍为临时建议？ | E 现有数据验证？ |
|---|---|---|---|---|---|---|
| H1 | 非有限 NaN/Inf | loss/value/surrogate/entropy/approx_kl/grad/normalizer mean/std/count/EV/obs/reward/action/checkpoint 任一非有限；每 update + 每 step/env check 已有 `_check_finite`，telemetry `numeric_anomaly` 检查 normalizer | 任一上述量 NaN/Inf（rsl_rl `check_nan` 之外需扩展 model/grad/normalizer/telemetry） | 立即 hard stop；保留日志/checkpoint；不自动重启 | **否（安全底线非临时阈值）**：非有限不是可调工程阈值，但“哪些字段全覆盖”属 D 集成规范 | 否：仅单元测试/NaN 注入 synthetic（A）证明检测；无真实训练长跑 |
| H2 | 进程/资源硬故障 | 进程状态/退出码；nvidia-smi/CPU RSS；每 run `resources.json`；`ps` 进程计数 | CUDA OOM、崩溃/重启失败、内存异常、资源耗尽、同时训练/仿真进程>3或违反本阶段并发允许（T15只允许1训练进程） | 立即停止/不重启；报告失败日志；不删除历史 | 并发上限为**用户硬约束（非临时）**；资源阈值属于 D 监控 | 否：smoke 资源 GPU1.76GB/CPU RSS8.27GB 仅作 B 参考；未发生 OOM |
| H3 | Env/reset/控制异常 | step/reset 返回值、action finite、controller state、reset 后 last_residual/phase/controller、evaluator/训练 seed 隔离审计（每 step/每次 eval） | env step/reset 异常、controller state 错、动作非有限、reset 后未清、读取异常、eval/seed 隔离破坏 | 立即停止；保留失败 | 检查项为 D 集成清单（Gate3 测试为 A 基线） | Gate3 auto-reset/timeout/seed 隔离测试 A 通过；但 T15 新 reward/env 集成未做，真实长训未验证 |
| H4 | Checkpoint/恢复不一致 | 恢复后 actor 输出 diff、normalizer state、optimizer state、iteration、RNG、checkpoint SHA/存在性；每 resume | 恢复后 actor 输出 diff>1e-7、normalizer/optimizer不一致、iteration 未续接、RNG未恢复、checkpoint缺失/不符、覆盖已有 checkpoint | 立即停止；不覆盖；记录恢复审计 | 恢复验证项为 D 规范；diff阈值1e-7来自 Gate3 A 测试基线 | Gate3 checkpoint tests A 通过（diff0/normalizer exact/optimizer match/RNG match/不覆盖）；T15 新配置尚未做 resume 预测试（不适用已启动训练） |
| H5 | 官方安全/Eval失败 | 每个候选独立 worker/seeds0/1/2 完整780；原21 checks、T15 gate、rows 字段完整性；每次 eval | 任一 seed 未完成780、提前 safety termination、原21 checks 任一 false、NaN/Inf/OOM、rows 缺失/非法 | 立即 hard stop/候选不合格；不修改阈值；保留失败 | 官方21 checks/阈值不是临时建议（冻结，不可改）；T15判据属于 Gate4评估契约（D 提案但与冻结口径一致） | 否（无 T15 训练候选）；Gate3 model10 eval A 证明 evaluator 可运行/字段完整，但 model10 不通过 T15 |
| H6 | 冻结基线被改动 | Gate1/2/3/4 manifest SHA 与文件条目、冻结基线、BAM SHA；每 gate 前后/训练前 | 任一 manifest SHA/文件/frozen baseline/BAM 改变，或官方 task/阈值/warm bench 被改 | 立即停止；禁止用被改证据宣称成功 | 冻结保护不是临时阈值（用户硬约束） | **是（A）**：Gate4.1 `gate41_evidence.py` / `tests/test_frozen_sha_regression.py` 校验100个文件条目+4 frozen baseline/ BAM 全一致（本阶段未改） |

## 3. 稳定性/训练异常阈值逐条复核（Gate4 数值全部 D）

| ID | 规则/阈值 | A 统计口径（字段/频率） | B 触发条件（Gate4 阈值原样） | C 触发动作 | D 仍为临时建议？ | E 现有数据验证？ |
|---|---|---|---|---|---|---|
| S1 | Normalizer 异常 | `actor/critic_obs_normalizer_count` 每 update（期望累计 +64*24=1536 vs iter）；`mean_l2`、`min_std_nonphase`、`min_std_excluding_unvisited_phase`、`zero_std_nonphase_dim_count`、`unvisited_phase_dim_count`、`numeric_anomaly`；per-dim CSV | Review：count 不等于 `iter*num_steps*num_envs` 期望；warm-up 后 mean_l2 相对前20iter变化>10%/eval interval；**非phase连续维 min_std<1e-4**（用 `min_std_nonphase`）；phase B_hold/HOME 未覆盖前 std0 属预期但需记录。Hard：任何 NaN/Inf；count冻结/倒退；normalizer buffer缺失；checkpoint normalizer mismatch | Review=pause/人工审阅；Hard=停止 | **是（D）**：10%/1e-4 是工程建议；phase未访问std0不是异常（Gate4.1 明确分类口径，A 测试） | 否：smoke checkpoint count7680/15360、部分 phase std0 仅 B 观察；Gate4.1 单测 A 证明未访问phase/NaN分类链路，不是阈值验证 |
| S2 | Policy std | `policy_std_mean/min/max` 每 update（14维 std；Gate3 `action_std_mean` 兼容） | Review：mean std<0.20 或>0.50；单 update/评估相对变化>10%。Hard：mean std<0.05 或>1.0 或非有限/NaN | Review=pause；Hard=停止 | **是（D）** | 否：smoke 0.302–0.306 在 review band 内仅 B 观察 10iter；不足以验证阈值 |
| S3 | Approx KL | `approx_kl_mean`（20 minibatch 等权均值）、`approx_kl_max`（全体元素max）、`approx_kl_minibatch_count`；每 update；Gate3 adaptive KL 同公式；`learning_rate` 辅助记录 | Review：连续3个 update mean KL>0.03（3×desired_kl 0.01）或单 update max>0.10；或 KL/desired_kl>3 持续。Hard：mean KL>0.10 或 max>0.5/NaN；或连续2个 update>0.05 | Review=pause；Hard=停止 | **是（D）**：0.03/0.10 等未训练验证 | 否：smoke 无 KL 日志（A缺口）；Gate4.1 fixed/adaptive synthetic 测试 A 证明 KL 记录且数学不变，但 synthetic KL~0.069/0.40 非训练分布，不能验证阈值 |
| S4 | Entropy | `entropy_mean`（`policy_entropy_mean` 别名）每 update；与 `loss_entropy` 同 | Review：连续3个 update <2.5 或>4.0。Hard：<1.0 或>6.0/NaN；与std同时异常 | Review=pause；Hard=停止 | **是（D）** | 否：smoke 3.083–3.260 仅 B 观察 |
| S5 | Value loss | `value_loss_mean` 每 update；recorder `value_loss_ema`（α=0.1）、`value_loss_rolling20_median`、`value_loss_last_minibatch` | Review：连续3个 update >2000（约3.2×smoke max622）或 >3×rolling20中位数；同时无T15进步。Hard：连续2个 update >10000 或非有限/NaN | Review=pause；Hard=停止 | **是（D）**：2000/10000 是相对 smoke 的工程警戒，不是科学界限 | 否：smoke loss_value 21–622 (mean283) 仅 B 观察 10iter；新 reward 尺度变化后阈值更未校准 |
| S6 | Policy loss/surrogate | `surrogate_loss_mean`、`policy_loss_mean`（别名）每 update | Review：连续3个 update `|surrogate mean|>0.5`（≈13×smoke maxabs0.039）或 >10×rolling中位数。Hard：非finite | Review=pause；Hard=停止 | **是（D）** | 否：smoke surrogate -0.0389–0.0291 仅 B 观察 |
| S7 | Gradient norm | `actor_grad_norm_preclip`/`critic_grad_norm_preclip`（每 minibatch 全局L2，跨update取max/mean）、`actor/critic_grad_norm_postclip`（clip后）、`grad_norm_preclip_max`；每 update | Review：pre-clip global norm 连续3个 update >10（clip阈值1.0的10×，actor或critic取max）或 >10×rolling median。Hard：单 update >100 或 NaN/Inf/clip失败 | Review=pause；Hard=停止 | **是（D）**：10/100 是相对 max_grad_norm=1.0 的工程警戒 | 否：Gate3 未记录 grad norm（A缺口）；Gate4.1 synthetic 测试 A 证明 pre/post norm 记录且 post≤1.0、数学一致；无真实 T15 曲线 |
| S8 | Reward scale/组件 | 每 step/iteration `reward_*_mean` 与各组件；`reward_total_mean`；recorder extra；每 update/rollout | Review：`reward_total_mean` 超出 rolling20 mean±5std；或某 active phase component 长期异常0/爆炸；任一component或total非finite。Hard：任一component NaN/Inf；reward总爆炸（如>100×初始中位） | Review=pause；Hard=停止 | **是（D）**：5std/100×为工程建议；组件方向/非负有单测但训练尺度未验证 | 否：smoke 10iter total0.534–2.719、baseline B_hold2.126（旧）仅 B；Gate4.1 新 reward 离线基线 B_hold1.299（新，proxy细节见离线报告）不是训练观察 |
| S9 | Training safety termination | 每 rollout `safety_termination_count`、`safety_termination_rate_per_env_step`（safety/(64*24)）、`safety_termination_rate_per_done_episode`、`term_reason_count_*`/fractions、`dominant_termination_reason`；每 update | Review：单24步rollout内 `safety_termination_count/(64*24) >5%`（5%*1536=76.8 events，整数计数≥77/rollout即触发；早期通常为0），或连续3个rollout出现任何；或单rollout出现≥1次 nonfinite/other_body/self_collision/physical_limit（before允许解释）。Hard：持续>10%或重复硬安全类别，或 evaluator 任一 safety fail | Review=pause/人工审阅；Hard=停止 | **是（D）**：5%/10% 为工程警戒，需按未来 T15 早期曲线调整；**不修改官方安全条件** | 否：smoke 10iter safety termination=0（240步未到 B_hold/trick）仅 B；无 T15 真实安全率分布 |
| S10 | 性能/资源 | `resources.json`：GPU峰值 allocated/reserved、nvidia-smi utilization/mem samples、CPU峰值RSS、env_steps_per_s、collect/update time；每 run/采样0.5s | Review/暂停：GPU显存>14GB 或 CPU RSS>24GB（16GB/30GB机器留余量）；env steps/s<300（smoke约1500）或单iter>5s持续。Hard：OOM/进程被杀/无进展死锁 | 资源告警暂停或 hard stop；保留资源日志 | **是（D）**：14GB/24GB/300/5s 是硬件余量/smoke参考工程阈值 | 否：smoke GPU1.76GB/CPU8.27GB/1496 steps/s 仅 B 一次10iter；未验证长训资源 |
| S11 | Env/eval 隔离 | 每次 eval summary 记录 `eval_seeds`, `train_seed`, `seeds_separated`, run_id, checkpoint SHA；源码测试确认 evaluator 不 import trainer/fresh worker；进程/状态检查 | Review：eval summary 缺失 seeds_separated/train_seed 或耗时/资源异常、eval与训练同时占用导致状态可疑。Hard：eval 修改训练 run/env、使用训练 seed 作 eval、训练进程被 eval 侵入 | Review=暂停并审计；Hard=停止+失败保留 | **否（隔离是硬规范）**；具体耗时阈值属 D | Gate3 `test_eval_interface.py` A 已证明隔离/固定seeds/拒绝非0/1/2；T15 尚未运行 eval 训练候选 |

## 4. 退化 / 无改善 / 成功提前停止 / 预算 / 恢复（逐条 A–E）

| ID | 规则/阈值 | A 统计口径 | B 触发条件（Gate4 原阈值） | C 触发动作 | D 仍为临时建议？ | E 现有数据验证？ |
|---|---|---|---|---|---|---|
| P1 | 策略退化 | 每 eval 点独立 seeds0/1/2 完整780步 summary：worst-seed `T15_mean`、`single_step_peak`、`max_seed_band_violation_pp`、21 checks pass；对比此前 best eligible；频率 Gate4 协议：每250 iter（≤2000）或每500 iter（>2000），段末/早停必评 | 至少两个 eval 点：最新 eligible checkpoint 的 worst-seed T15_mean 比此前 best eligible 恶化>1.0pp（至少2 eval seeds 同时恶化或 worst>1.0pp），或 single_peak 比 best 恶化>5pp；或连续两个 eval 点出现新的21 checks失败/安全失败（先 hard stop）；或稳定性 review 且 eval 无改善 | 暂停训练等待人工审阅；不自动续跑/不覆盖历史 | **是（D）**：1.0pp/5pp/两eval点均未训练验证 | 否：只有 model10 单次 smoke eval（不达标），没有多 checkpoint T15 eval 曲线 |
| P2 | 无改善 | 每 eval 点 `T15_pass_all_seeds` / `max_seed_band_violation_pp`（best eligible）与 eval 间隔；≥两次评估且间隔≥250iter | 两次连续 eval 点（间隔≥250iter）best eligible 的 band violation 无改善（Δviolation≤0.2pp且无新 pass）；S0末(iter250)未完/覆盖 B_hold 或 hard fail 不进入 S1 | 暂停并考虑停止训练、审查 reward/控制器/配置；不自动加预算 | **是（D）**：0.2pp/250iter/两次点均为设计值 | 否：无 T15 训练/多 eval 点 |
| P3 | 成功提前停止 | 独立 eval seeds0/1/2：complete780、无 safety termination、原21 checks全true、每 seed B_hold T15_mean∈[14,16]%、single_step_peak<20%、Phase1 右足全程轻接触（非真单脚）；并报告 rolling/slip/hover/reimpact/COM/return | 某 checkpoint 同时满足上述正式 T15 判据且无 safety/稳定性 hard stop | 记录为 T15 候选、停止训练、保存 best 证据并等待人工审阅；不自动进入 T12/T10/真机/继续训练 | T15 判据沿用冻结 Gate4 契约（对训练批准而言属 D 提案，但不得放宽）；**不是新阈值** | 否：无 T15 成功训练候选；Gate3 model10 T15_mean19.2–20.9%、peak21.8–29.3 不通过 |
| P4 | 预算上限停止 | 每 run iteration 计数/段落、checkpoint/logs；分段 250→1000→2000→4000→6000(max) | 达到当前段审批上限或 6000 硬上限，或当前段审批未通过 | 停止；每段末必须生成审计摘要+T15 eval+稳定性/安全/资源/checkpoint SHA并等批准；不自动扩展 | **是（D）**：分段/6000 上限为 Gate4 协议建议 | 否：仅 smoke 10iter≈1.03s/iter（A/B 参考）估算1.1–1.6s/iter、6000≈1.7–2.7h；未验证预算充分性 |
| P5 | 中止恢复/失败保留 | 每 save checkpoint 非覆盖；resume 记录父checkpoint SHA、iteration、RNG、actor/normalizer/optimizer一致性；`STOP_REASON.json`/failure.json 保留 | 任何 stop/failure/异常；resume 验证失败 | 保留全部日志/失败/历史；新 run/segment 目录不覆盖父run；resume失败 hard stop；恢复后从 checkpoint continuous counters/curricula（不重置历史） | 保留/不覆盖为硬规范；resume 验证项见 H4（A Gate3 测试） | Gate3 恢复测试 A 通过；T15 新配置尚未 resume 预测试或运行 |

## 5. 复核结论与训练前置缺口（A/B/C/D）

- **阈值状态（A/E）**：Gate4 的 KL 0.03/0.10、grad 10/100、std 0.05/1.0（及0.20/0.50）、value loss 2000/10000、entropy 2.5/4.0/1.0/6.0、surrogate 0.5、safety 5%/10%、退化1pp/5pp、无改善0.2pp、normalizer 10%/1e-4、资源14GB/24GB/300/5s 等**全部仍为 D 临时建议，E=否**；没有把任何未经验证阈值写成物理安全标准。正式硬约束只有：非有限/官方21 checks/安全终止阈值/冻结基线/进程并发上限/历史与checkpoint不覆盖。
- **已用新 telemetry 口径修正的点（A）**：
  1. KL 审计用 `approx_kl_mean/max` 明确 mean/max 定义与每 update 20 minibatch 采样；fixed lr 也计算（inference only），不再只能靠 adaptive lr 推断；
  2. Grad norm 明确 pre-clip（backward后clip前）与 post-clip，并记录 actor/critic max/mean；pre-clip 是 review/hard 触发量；
  3. Normalizer 停止规则应读 `min_std_nonphase` / `min_std_excluding_unvisited_phase`，未访问 phase std=0 已显式分类不误报；
  4. Safety termination 区分 `per_env_step`（对应原>5%规则）与 `per_done_episode`，并记录逐原因 rate/fraction/dominant；
  5. Value loss 规则使用 `value_loss_ema`/`value_loss_rolling20_median` 时定义已明确（α=0.1/window20），避免口径漂移。
- **Gate4.1 不验证训练阈值**：33 tests 中 telemetry 7 tests 只验证数据记录/数学不变/CSV/TB/phase分类；synthetic KL/grad 数值不是 T15 分布，不构成阈值依据；smoke 10iter 只有 B 参考，不能验证长期稳定性。
- **任何未来训练前仍缺（D 前置，C 未验证）**：把 `reward_v1.py`、`TelemetryPPO`/`TelemetryRecorder`、`TerminationTelemetry` 接入**新独立** Gate4.1 trainer/env；补齐 contact slot mask 日志和 20 项 terminal checklist 的在线累加器，并用单测/预检证明与 evaluator 原21 checks一致；重跑 Gate1/2/3/4 frozen SHA；获用户明确训练批准与分段预算；当前阶段无训练授权，未启动任何训练或仿真进程。
