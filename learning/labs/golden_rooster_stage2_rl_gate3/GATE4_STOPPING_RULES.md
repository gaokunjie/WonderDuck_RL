# GATE4_STOPPING_RULES

日期：2026-12-30  
Gate：Gate 4（T15 训练稳定性/异常/停止规则预审计；**仅规则设计，未启动训练或仿真进程**）  
相关工具：`gate4_log_audit.py`（离线覆盖审计）；结果：`analysis/gate4_log_audit.json`

> 证据分级：**A** 已证实事实/测试；**B** 现有smoke/eval观察；**C** 未验证假设；**D** 建议但未批准阈值/规则。所有建议阈值都是**训练运行监控与人工审计用**，**不是官方验收阈值/原始21 checks**；不得用它们替代/放宽官方 checks或安全终止阈值。

## 1. 当前训练稳定性审计事实（A）与观察（B）

### 1.1 已有日志可核查项（A：Gate4 log audit）
`tests/test_ppo_config_audit.py`与`gate4_log_audit.py`确认Gate3 smoke iteration日志已记录：
- `action_std_mean`、`loss_value`、`loss_surrogate`、`loss_entropy`、`learning_rate`；
- `actor_obs_normalization=True`、`critic_obs_normalization=True`；normalizer buffers存在于checkpoint state dict；optimizer/policy/iteration/RNG state已保存；
- checkpoint恢复测试A：actor输出diff0、normalizer exact、optimizer match、RNG match、iteration续接3、不覆盖历史；
- evaluator与trainer隔离A：不import trainer、fresh worker process、固定seeds0/1/2；
- **缺失日志（A，Gate3 smoke未记录）**：approx KL mean/max、actor/critic pre-clip gradient norm、actor/critic normalizer count/mean_l2/min_std/zero-std-dim、value-loss EMA/rolling、policy entropy alias等。**T15训练前必须补齐日志工具并审计（D/前置条件），不得盲目启动训练。**

### 1.2 Smoke稳定性观察（B，10 iterations，64env×24 steps）
| 指标 | 观测值（iter均值±std / min–max） | 备注 |
|---|---|---|
| `action_std_mean` | 0.30405±0.00116 / 0.30209–0.30551 | 初始std0.3；smoke未collapse |
| `loss_entropy` | 3.1856±0.0570 / 3.0828–3.2602 | 与14维Gaussian std≈0.3理论量级一致 |
| `loss_value` | 282.92±187.53 / 21.06–622.44 | 幅值大/波动大；价值函数未稳 |
| `loss_surrogate` | -0.00895±0.01781 / -0.03885–0.02909 | 当前量级小；绝对值≤0.039 |
| `learning_rate` | 5.524e-5±7.487e-5 / 1e-5–2.563e-4 | adaptive lr多次触底1e-5并反弹，10 iter内剧烈振荡 |
| `reward_total_mean` | 1.662±0.700 / 0.534–2.719 | 跨phase；未到B_hold |
| `actor normalizer count/std` | count7680@iter5→15360@iter10；std min0.0, max0.400@5/0.494@10；mean_l2 1.439→1.497 | 部分phase one-hot/未见特征std0；smoke未覆盖B_hold |
| `critic normalizer count/mean_l2` | count同；mean_l2 5.627→5.701；std max0.449→0.494 | 统计尚在漂移，未收敛 |
| `distribution_std_param` | mean0.3035@5→0.3055@10；range0.2983–0.3169 | 未collapse/爆炸 |
| `approx_kl` | **未记录（A缺口）** | adaptive内部计算但不返回；不能用lr代替 |
| `grad_norm` | **未记录（A缺口）** | rsl_rl clip返回值被丢弃 |
| `value_loss` | 10 iter均值283，最大622 | 没有足够长曲线判断趋势 |
| checkpoint大小 | 4.7MB/个 | 60 checkpoints≈282MB |

- **B结论**：smoke可证明训练系统链路与恢复机制工作，但只有10 iter、240步<B_hold、没有KL/grad/normalizer日志，**不能**据此判断T15训练稳定/收敛或选择学习率/阈值；adaptive lr振荡提示需要固定lr或增强KL日志（D协议已建议固定1e-4）。

## 2. 异常阈值与停止规则（D：建议但未批准；需用户批准后写入Gate4训练配置/工具）

### 2.1 立即硬停止（hard stop；停止训练进程、保留全部日志/最新checkpoint、不再继续自动训练）
| 类别 | 触发条件 | 依据/说明 |
|---|---|---|
| 非有限 | loss/value/surrogate/entropy/grad/normalizer/obs/reward/action/checkpoint任一项NaN/Inf | 数值崩溃；rsl_rl check_nan已有但仅obs/reward/dones，需扩展覆盖model/grad/normalizer |
| 进程/资源 | CUDA OOM、进程崩溃/重启失败、内存异常、GPU/CPU资源接近耗尽、同时训练/仿真进程>3或本阶段并发>允许 | 用户硬约束最多3全局，T15只允许1训练进程；smoke资源GPU1.76GB/CPU8.27GB |
| 环境/reset/控制 | env step/reset异常、controller state错误、动作非有限、reset后last_residual/phase/controller未清或读取异常、evaluator/训练seed隔离破坏 | Gate3 auto-reset/timeout/seed隔离测试为基线；任何偏离停止 |
| Checkpoint/恢复 | 恢复后actor输出diff>1e-7、normalizer/optimizer不一致、iteration未续接、RNG未恢复、checkpoint文件缺失/hash不匹配、试图覆盖已有checkpoint | Gate3 checkpoint tests给出可验证标准；恢复不一致即停 |
| 官方安全/Eval | 任何候选checkpoint在独立eval seeds0/1/2任一seed：未完成780步、提前safety termination、原始21 checks任一false、NaN/Inf/OOM、evaluator行缺失/非法 | 官方checks/阈值不改；安全失败绝不忽略；保留失败 |
| 基线保护 | Gate1/2/3 manifest SHA、冻结文件、warm bench/官方task/阈值被改动 | 只读证据保护 |

### 2.2 稳定性/训练异常阈值（触发 review/pause 或硬停止；在补日志后生效）

| 项 | Review/Pause触发（D建议） | Hard Stop触发（D建议） | 依据 |
|---|---|---|---|
| Actor/critic normalizer | count不等于 `iter×num_steps×num_envs` 的期望（应每步+64）；warm-up后actor mean_l2相对前20iter变化>10%/eval interval；非phase连续维min_std<1e-4；phase B_hold/HOME未覆盖前std0属预期但需记录 | normalizer任何NaN/Inf；count冻结/倒退；normalizer buffer缺失；checkpoint normalizer mismatch | Gate3 smoke checkpoint计数7680/15360证实可检查；smoke部分phase维度std=0说明需区分“未见phase”与异常；Gate3恢复测试exact |
| Policy std | mean std<0.20或>0.50；单update/评估相对变化>10% | mean std<0.05或>1.0或非有限；std_param NaN | 初始0.3，动作clip±1≈3.33σ；<0.05≈6×收缩=探索塌缩；>1.0≈3.3×=大量饱和；smoke0.302–0.306在band内 |
| Approx KL | 连续3个update mean KL >0.03（3× desired_kl0.01）或单update max>0.10；或 KL/desired_kl >3持续 | mean KL >0.10 or max>0.5/NaN；连续2个update >0.05 | PPO desired_kl=0.01、clip0.2；需新增日志；smoke无法测但adaptive lr触底提示KL可能大 |
| Entropy | 连续3个update <2.5或>4.0 | <1.0或>6.0/NaN；与std同时异常 | 初始Gaussian14维std0.3 entropy≈3.2，smoke3.08–3.26；硬界约3×收缩/1.9×扩张 |
| Value loss | 连续3个update >2000（约3.2× smoke max622）或 >3× rolling20中位数；同时无T15进步 | 连续2个update >10000或非有限 | smoke max622/mean283波动大；阈值是工程警戒非科学界限；需value_loss_ema/rolling日志 |
| Policy loss/surrogate | 连续3个update `|surrogate| >0.5`（约13× smoke max0.039）或 >10× rolling中位数 | 非finite | clip0.2；surrogate应近0，持续大值表示更新/ratio异常；需logging |
| Gradient norm | pre-clip global norm连续3个update >10（clip阈值1.0的10×）或 >10× rolling median | 单update >100或NaN/Inf；clip失败 | max_grad_norm=1.0；Gate3未记录，前置补日志；阈值待真实T15曲线审计，不宣称已验证 |
| Reward scale | `reward_total_mean`超出rolling20 mean±5std，或某active phase component长期异常0/爆炸，或任一component NaN | 任一component NaN/Inf；reward总爆炸（如>100×初始中位） | smoke total0.534–2.719、baseline B_hold2.126；必须逐component记录（已有）+新T15 reward审计；不把训练reward当成功 |
| Training safety termination | 单24步rollout内 `safety_termination_count / (64*24) >5%`，或连续3个rollout出现任何；或单个rollout出现≥1次nonfinite/other_body/self_collision/physical_limit（before允许解释） | 持续>10%或重复硬安全类别，或evaluator任何safety fail | smoke安全终止0；5%为工程警戒（约77 env-steps/rollout），需按T15早期曲线调整；绝不修改官方安全条件来避免触发 |
| 性能/资源 | GPU显存>14GB或CPU RSS>24GB（16GB/30GB机器留余量）；env steps/s <300（smoke约1500）；单iter>5s持续 | OOM、进程被杀、无进展死锁 | smoke GPU1.76GB/CPU8.27GB/1496steps/s；留硬件余量；benchmark受日志/硬件影响，非验收阈值 |
| Env/eval隔离 | eval summary缺失seeds_separated/train_seed记录、evaluator耗时/资源异常、eval与训练同时占用导致状态可疑 | 任何eval操作修改训练run/env、使用训练seed作为eval、训练进程被eval侵入 | Gate3测试A：evaluator不import trainer、固定seeds；运行前/中审计 |

### 2.3 策略退化 / 无改善 / 预算停止规则（D建议）
- **评估间隔**：每250 iter（≤2000）或每500 iter（>2000），段末必评；每候选必须独立3 seeds完整780步。
- **策略退化（暂停训练等待人工审阅，不自动继续/不自动回滚覆盖）**：
  - 在至少两个eval点上，最新eligible checkpoint的worst-seed `T15_mean`比此前best eligible恶化>1.0pp（至少2个eval seeds同时恶化或worst>1.0pp），或single-step peak比best恶化>5pp；
  - 或连续两个eval点出现新的21 checks失败/安全失败（此时先按hard stop处理）；
  - 或稳定性指标进入review区并伴随eval T15无改善；暂停，保留所有checkpoint/eval，等待人工决定是否回用best或终止。
- **无改善（pause review，不自动续期）**：
  - 已至少评估两次（间隔≥250 iter）；best eligible checkpoint的 `max_seed_band_violation_pp`（若T15未pass）或T15 pass状态没有改善（Δviolation ≤0.2pp且无新pass），连续两次eval点 → 暂停；考虑停止训练、审查reward/控制器/配置，不盲目加预算。
  - S0末（iter250）必须评估；若完整轨迹未覆盖B_hold（环境异常/过早终止）或hard fail，不进入S1。
- **成功提前停止**：
  - 若某checkpoint满足 `GATE4_EVALUATION_CONTRACT.md` 第5节T15正式判据（3 seeds完整780/21 checks全true/T15 mean14–16%/single peak<20%/接触无丢失）且无安全异常/无稳定性hard stop → 记录为T15候选，停止训练（不自动继续到更高iter/不自动T12/T10），保存best记录并等待人工审阅；是否继续训练/鲁棒性另行批准。
- **预算上限停止**：
  - 分段上限：250→1000→2000→4000→6000 iterations（见TRAINING_PROTOCOL）；到达6000硬上限或当前段审批未通过即停止，不自动扩展；
  - 每段末必须生成审计摘要（T15 eval、稳定性表、stop trigger、资源、checkpoint SHA）并等待批准才可启动下一段（D）。
- **失败/异常保留**：任何stop/failure必须写 `STOP_REASON.json`（或run failure.json）含时间/iter/指标/阈值/日志/checkpoint路径/SHA；不得删除/覆盖历史。

## 3. 中止恢复与完整审计日志（A已测+D要求）

- 恢复协议沿用Gate3已验证机制：从checkpoint恢复actor/critic/optimizer/normalizer/iteration/RNG；验证actor输出diff≤1e-7、normalizer exact、optimizer match、iteration续接、不覆盖历史（A：Gate3测试）。
- T15训练每个resume必须记录：父checkpoint SHA、恢复前/后iteration、RNG恢复、actor输出一致性、normalizer/optimizer验证结果；建议新建 `runs/<new_id>/` 保存恢复段日志并引用父run，不覆盖父日志；若恢复验证失败hard stop。
- 每个run必须保存（A基础+D要求）：config.json、run_meta.json（gate证据SHA/代码SHA/seed/环境/normalizer/参数）、stdout、metrics_step.csv、metrics_iteration.csv、metrics_episode.csv（若有）、TensorBoard、resources.json、summary.json、checkpoints（含model_0等）、所有独立eval JSON与rows CSV、failure/STOP_REASON（若有）、stdout/错误日志；T15新增approx_kl/grad_norm/normalizer日志字段（D前置）。
- 记录资源：GPU峰值显存/利用率、CPU峰值RSS、env steps/s、collect/update时间、总时间；单训练进程+评测进程顺序执行，全局并发≤3且T15只允许1训练进程（A约束）。

## 4. 阈值依据与未验证声明

- **A**：当前smoke值/checkpoint内容/恢复测试/evaluator隔离已验证；缺失日志字段已由`gate4_log_audit.py`证实。
- **B**：smoke 10 iter数值（std0.30、entropy3.18、value loss21–622、adaptive lr1e-5–2.56e-4、normalizer count/std漂移）提供警戒尺度参考；不足以验证长期稳定性。
- **C**：上述review/hard阈值（KL0.03/0.10、grad10/100、value2000/10000、safety5%、退化1pp/5pp、无改善0.2pp等）是工程建议，**未经验证**；真实T15训练前应审计/可调整（调整仅影响训练监控/停止规则，不得放宽官方checks/安全阈值）。
- **D**：所有阈值/分段/停止机制待用户批准；本Gate4未启动任何训练/仿真，不产生任何训练结论。

## 5. 文件 SHA / commit

- `gate4_log_audit.py` SHA `62e55576466a16699e678d4ba62c94ea1dd753dc59f5d44cb29991a152faf530`；`analysis/gate4_log_audit.json` SHA `bc3b66297b59fcc284e32fd3884329473d0cb2cf4620218f55af65b300bf5f34`；其余见`gate4_manifest.json`。
- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate4 docs commit `a7d133c6c2791f7ca306d600f08423a059c163bd`。
**本文件仅规则设计；没有启动任何训练或仿真进程。**
