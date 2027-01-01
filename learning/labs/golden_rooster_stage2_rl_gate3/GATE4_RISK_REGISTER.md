# GATE4_RISK_REGISTER

日期：2026-12-30  
Gate：Gate 4（T15 受控 Residual PPO 训练风险登记；**仅审计/设计；未启动任何训练或仿真进程**）

> 证据分级：**A** 已由测试/代码/日志证明；**B** 现有数据观察；**C** 未验证训练假设；**D** 建议但未批准的控制措施。  
> 本登记中的“训练/评测措施”不改变冻结基线、原始21 checks或任何官方安全阈值。

| ID | 风险 | 证据/分级 | 影响 | 检测/验证办法 | 缓解/前置条件（D未批准） | 状态 |
|---|---|---|---|---|---|---|
| R1 | 当前 reward 与 T15 gate 不一致：load在≤15%饱和（无<14惩罚），rolling10 soft12在T15 mean15持续扣分，组合reward偏好≤12%而非14–16% | **A**代码/公式 + **B**离线重算：L≤12总load+roll=4.0，L15=3.82；load plateau L≤15=4.0；**C**实际训练偏移待验证 | 训练可能under-unload到<14%而T15 mean判失败；Peak soft18与<20一致但非硬门控；steps_gt15无直接reward（T15不应直接罚） | Gate4离线分析`gate4_reward_analysis.json`；T15评估固定3 seeds完整780；若训练启动需reward单元测试+基线重放 | 实现独立T15 reward v1（band14–16、rolling与T15对齐/禁用、peak soft≤18、hover接触gate、slip barrier、support/posture尺度重审、terminal不作验收）；不修改Gate2/3冻结文件/原21 checks；待批准 | OPEN（未批准改动） |
| R2 | 过度卸载/右足接近离地但cnt>0仍拿满load reward；no lower-bound penalty | **A**公式/测试（Gate2 load cap）；**B**基线/模型10均值19–21%尚高于15；**C**训练是否利用未知 | T15 mean<14失败；可能变成事实单脚但未显式允许/验证；contact sensor漏洞风险 | 独立eval contact loss/hover/右足力时间序列；训练日志右/左count/force/max z；T15/hover gate；禁止通过摔倒/离地拿低负载 | T15 reward加右/左cnt>0、right_z≤2mm、无reimpact/hover门控；训练侧更严格hover终止需另行批准；官方轻接触/21 checks不变 | OPEN |
| R3 | 滑移换卸载边际交易：slip penalty权重偏小（右4.3→4.9mm仅约-0.110 reward，而1pp load reduction≈+0.4）；基线右滑移已4.31–4.67mm接近5mm | **A**公式/测试 + **B**基线/模型10 evaluator slip=4.30–4.66mm；**C**训练是否牺牲滑移未知 | 可能使evaluator滑移>5mm失败或余量变薄；物理稳定性下降 | 每次eval独立seed0/1/2报告slip L/R；训练step log slip max；评估gate≤5mm原样；提前停止若恶化 | T15 reward增强slip软barrier/权重（不改官方5mm阈值），并在训练停止规则中把evaluator slip退化列为review/hard检测；不修改原始checks | OPEN |
| R4 | Hover/接触质量异常 reward漏洞：safe_mask仅保cnt>0等安全终止，hover(z>2mm)/contact槽变化无reward/终止直接惩罚 | **A**环境/终止代码；**B**smoke/eval hover=0；**C**训练中是否发生未知 | 可刷低右负载但实际接触质量差；evaluator hover/reimpact指标可能失败 | eval每seed记录hover/reimpact/contact loss/右z/contact slot；训练日志term/contacts；auto-reset测试接触逻辑 | T15 reward正项加实际接触/hover门控；训练监控hover；若把hover/reimpact列为T15 hard gate需用户确认，不偷偷改原21 checks | OPEN |
| R5 | Reward尺度失衡/常数：smoke `support_com`恒+2（双足margin饱和）、`posture`均值-0.482大于`load`+0.251；Phase mean参考未必适合训练 | **A**代码/环境mask + **B**smoke logs/offline基线重算：baseline B_hold support+2.298/posture-0.003/load+1.935；smoke posture在A/B_transfer phase幅值大 | 早期/phase梯度和奖励排序被姿态/常数主导；可能偏离卸载目标或过拟合基线姿态均值 | T15 reward per-component日志/数值范围审计；基线/评估组件重算；消融/单元测试 | T15 reward v1重审support_com phase/饱和处理、posture参考/权重、总reward尺度；新reward先离线重放基线与unit tests；不修改原物理/checks | OPEN |
| R6 | Static support polygon / COM reward与动态足位脱节；terminal return简化checks不是完整21 checks；瞬时力奖励受接触脉冲噪声影响 | **A**代码（静态HOME hull/terminal简化/raw right_fn）；**B**smoke/eval baseline返回指标正常；**C**训练利用/噪声影响未知 | 奖励可能不反映真实动态支撑/返回完整安全；接触脉冲可改变步奖励 | 记录足site/接触槽/左右力时间序列；eval原始21 checks/COM/hover/reimpact；reward重放 | 静态support项仅作shaping不作验收；terminal bonus改用明确/完整返回条件或降低权重；保留原始21 checks评估；跨足位/接触槽分解后续审计 | OPEN |
| R7 | Normalizer偏差/phase shift：checkpoint normalizer count7680/15360，std含0（未见phase one-hot/B_hold）；smoke240步未覆盖B_hold/后续phase | **A**checkpoint buffers + **B**checkpoint stats/日志；**C**长训是否造成训练不稳定/性能退化未知 | 首次进入B_hold/return时obs分布突移；normalizer division eps0.01；可能影响策略稳定性 | Gate3 checkpoint恢复normalizer exact已验证；T15每update记录normalizer count/mean_l2/min_std/zero-dim；每eval检查 | T15训练前补normalizer统计日志（不改旧文件）；设定normalizer异常阈值（见STOPPING_RULES）；S0/S1先覆盖完整episodes观察；不把smoke统计当收敛 | OPEN |
| R8 | Adaptive lr振荡/更新不稳定：smoke10iter lr在1e-5~2.56e-4反复触底；minibatch仅384样本，KL估计噪声 | **A**smoke日志 + **C**T15长训是否稳定未知 | 学习率过低停滞/过高破坏安全/收敛不稳定 | 补approx_kl/grad_norm日志；T15评估与稳定性监控 | 协议建议T15 fixed lr=1e-4（D未批准），保留adaptive备选但必须KL日志；自适应lr触底/不可解释重复触发pause | OPEN |
| R9 | 缺失稳定性日志：Gate3 smoke未记录approx_kl、pre-clip grad norm、normalizer stats；现有日志不足以验证长训稳定 | **A**gate4_log_audit明确missing_gate4字段 | 无法执行协议中KL/grad/normalizer停止规则；问题发现延迟 | gate4_log_audit；训练前日志工具单测/基线运行 | T15训练前必须实现并审计新日志（独立新代码，不改Gate1-3文件）；未补齐不得启动T15训练（D建议） | OPEN |
| R10 | Value loss量级大/波动：smoke10iter value loss21–622均值283；只有10iter，无法判断趋势 | **A**日志 + **B**观察；**C**长训是否发散/拖慢学习未知 | 价值函数不稳/优势质量差；梯度异常 | T15监控value_loss、grad norm、KL；按STOPPING_RULES review/hard阈值 | 不据此直接调value_loss_coef；先补日志+固定lr候选；阈值仅工程暂停规则，需批准；保持原21评估 | OPEN |
| R11 | 预算假设未验证：smoke仅10iter=240步<780/B_hold；协议预算250–6000iter是估算，不假设足够；训练时间可能受日志/评测影响 | **A**smoke时长/步数 + **C**实际收敛预算未知 | 训练不足/过早停止；或超时/资源浪费 | 分段S0/S1...每段独立eval/审核；吞吐/资源实测；停止规则 | 保守分段（250/1000/2000/4000/6000上限）+每250/500评测+人工go/no-go；不自动扩展、不自动T12/T10；失败保留 | OPEN |
| R12 | T15评估/训练纠缠或seed泄漏：用训练reward/短rollout/单seed判成功，或训练/评估环境/seed混用 | **A**Gate3 evaluator隔离测试通过；协议D约束 | 错误宣布候选有效/过拟合；污染训练状态 | eval_residual不import trainer/fresh worker/固定seeds0/1/2；row CSV完整；summary记录train_seed/run_id/checkpoints；gate4_manifest校验 | T15评估必须训练暂停/单worker顺序执行，记录seeds_separated；train seed2001+与eval0/1/2和smoke1001分离；不得改21 checks/阈值；保留所有eval记录 | OPEN（协议执行约束） |
| R13 | Checkpoint恢复/历史覆盖：恢复不一致、RNG/optimizer/normalizer未恢复、覆盖旧run/checkpoint或清理历史 | **A**Gate3恢复测试通过、checkpoint不覆盖测试；**B**现有测试目录保留 | 训练不可复现/证据丢失 | 每次save拒绝覆盖；resume验证actor输出/normalizer/optimizer/iteration/RNG；run目录exist_ok=False；保留failure日志 | T15每个resume使用新run/segment记录并验证；中断从最近checkpoint续接；不删除历史/失败；禁止清理历史run | OPEN（需执行） |
| R14 | 资源/并发：单训练进程64env实测GPU1.76GB/CPU8.27GB；若额外起训练/eval/仿真并发>3或OOM | **A**smoke资源/约束；**B**当前空闲GPU15GB/内存25GB | OOM/系统内存耗尽/污染结果；违反用户最多3进程且T15只允许1训练进程 | 启动前/后ps+nvidia-smi+free；trainer资源日志；停止规则OOM/并发违规 | T15仅1训练进程，评测顺序/暂停训练后跑；GPU>14GB或CPU RSS>24GB暂停；绝不4进程 | OPEN（执行约束） |
| R15 | 评估指标/字段口径风险：`right_load_BW` vs旧feet-share check、left-only margin vs double support、scalar soft proxy、eval rows无angvel/residual u导致离线proxy差异 | **A**Gate2/3 evaluator/日志代码与测试；**B**Gate4离线审计明确指出model10 angvel/soft proxy缺失 | 误读指标/选择错误候选/奖励与评估口径混淆 | 始终报告正式right_load_BW并保留旧21 check；eval JSON明确definitions；T15新eval输出增加T15 pass/baseline delta（D）；不混用proxy结论 | T15 evaluator基线检查必须用真实全字段row（非proxy）；离线proxy仅审计辅助不作验收；不修改原21 checks | OPEN |
| R16 | 训练DR/sim2real不匹配：smoke nominal friction1.0/startup事件/无interval push/无额外obs噪声（除encoder bias合同）；T15若沿用nominal，后续扰动机器人可能退化；若加DR又改变训练分布 | **A**Gate3 build_smoke_cfg与日志；**C**sim2real/扰动泛化未验证 | 仿真过拟合，真实/扰动不稳；或训练配置改变未审计 | T15协议先nominal并冻结评估；后续扰动复验按冻结矩阵另行批准；记录env metadata/BAM sha | 不在T15协议暗增DR；若需DR做独立配置版本+审计+固定eval扰动；不在Gate4启动任何实验；不得改BAM校准 | OPEN（后续Gate） |
| R17 | Phase2/T15/T10门控混淆：将T15训练目标与T10 rolling12/steps_gt15=0混用，或未来Phase2轻接触冲突 | **A**冻结T15/T12/T10定义/21 checks；**B**reward rolling12与T15冲突已证；**C**未来阶段未知 | 错误停止/奖励冲突/错误宣称 | 协议仅T15；eval报告T15 gates；T12/T10/Phase2另行批准/冻结规范 | Gate4不设计/启动T12/T10/Phase2；不修改原21 checks；T15成功不等于单脚支撑；后续阶段独立协议 | OPEN（边界约束） |
| R18 | 证据/只读基线漂移：误改Gate1/2/3文件、smoke checkpoint、协议或修改阈值制造通过 | **A**Gate4开始校验Gate1/2/3 manifest均未变；D要求持续校验 | 不可追溯/结果不可比较/安全风险 | `gate4_evidence_before.json`/gate4 manifest SHA；每次Gate前后verify；只增新文件 | 所有Gate4新文件独立命名，不改旧文件/阈值；任何修改拒绝；每次manifest包含Gate1/2/3 SHA；失败/异常记录保留 | CONTROLLED（当前G3 SHA全一致；训练前需再验） |

## 总结优先级

- **高优先级（T15训练开始前必须解决/批准）**：R1（reward/T15 band冲突）、R2/R3/R4（over-unload/slip/hover漏洞）、R7/R8/R9（normalizer/adaptive lr/缺失KL-grad日志）、R12/R13/R18（评估隔离/恢复/历史保护）。
- **高优先级但可由协议/停止规则控制**：R10/R11（value loss/预算）、R14（资源/并发）、R16（DR/后续鲁棒性）。
- **评估/后续阶段边界**：R15/R17；Gate4不启动T12/T10/Phase2/真机。

**本风险登记仅审计/设计；没有启动任何训练或仿真进程。文件SHA与git commit见 `gate4_manifest.json`。**
