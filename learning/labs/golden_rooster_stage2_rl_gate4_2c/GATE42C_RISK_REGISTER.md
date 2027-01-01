# GATE42C_RISK_REGISTER

日期：2026-12-31  
Gate：Gate 4.2C 首次真实 PPO 5-iteration smoke 风险登记（不是正式训练结论）

| ID | 风险 | 证据/分级 | 影响 | 检测/缓解 | 状态 |
|---|---|---|---|---|---|
| R42C-1 | 5 iter/120 步/env 远不足以学习 T15；未进入 B_hold（约step291开始）；train reward 早期多数 B_hold-only项为0 | **A/B** 训练日志+配置；**C** 学习未验证 | 不能据 smoke 判断策略性能/收敛 | 仅作为集成 smoke；下一阶段250 iter需另行批准；独立评估只作接口/安全验证 | OPEN（未验证） |
| R42C-2 | PPO 更新真实发生：ppo_update_calls=5, optimizer.step=100；actor/critic参数已改变=True/True | **A/B** 真实日志/哈希 | 若误把 smoke 当正式模型可能误导 | checkpoint保留、报告标注smoke、不推广/不发布/不真机 | CONTROLLED（仅smoke） |
| R42C-3 | Gate4 临时监控阈值（KL/grad/std/value/lr）未训练验证；本 smoke review flags=[["approx_kl_review", "normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"], ["approx_kl_review", "normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"], ["normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"], ["normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"], ["grad_norm_preclip_review", "normalizer_min_std_nonphase_actor", "normalizer_min_std_nonphase_critic"]]；hard stop=False | **A/B** 日志；**C** 阈值物理/泛化意义未验证 | 阈值可能过紧/过松；未来正式训练需审查 | 将 review 与 hard 分开记录、不声称物理安全标准；保留硬安全/21 checks优先级；stage1未执行 | OPEN（阈值 D 建议） |
| R42C-4 | Adaptive lr / KL 在真实更新中可能波动；本次 lr 轨迹见 GATE42C_TRAINING_METRICS.csv | **B** 真实 iter 值；**C** 长训稳定未知 | 学习率抖动导致不稳或停滞 | 记录 lr/KL/grad；若未来阈值触发按规则暂停/hard stop；不自动调参 | OPEN（长训未验证） |
| R42C-11 | Review 噪声来源：KL max iter1/2=0.2366/0.1275触发approx_kl_review但mean0.021/0.011未达hard；iter5 critic preclip34.32触发grad review但<100 hard；normalizer min_std_nonphase=0来自sB/zero-contact等早期恒定维（非NaN，未访问phase未误报） | **A/B** telemetry CSV/长表；**C** 长训阈值未知 | 阈值噪声引起不必要停顿或掩盖真实异常 | report逐项解释；normalizer按phase-aware/非phase区分；hard与review分开；未来训练持续监控，不自动调参/不放宽官方安全 | CONTROLLED（smoke说明）/OPEN（长训） |
| R42C-5 | Checkpoint 恢复已验证 restore_ok=True（actor/critic/optimizer/normalizer/probe output）；但恢复后续训一iter未在smoke执行（避免超额update） | **A** 状态精确恢复；**C** 后续优化轨迹未验证 | 恢复后继续训练行为未知 | 保留 RNG/config/optimizer/normalizer；未来恢复使用新唯一 run/segment；不覆盖历史 | OPEN（续训未验证） |
| R42C-6 | 独立评估已运行 seeds0/1/2，train seed 2001 分离；eval是否通过/T15达标不等同训练成功 | **A/B** 评估 summary；**C** 5iter不足以达标 | 误判 smoke 结果 | 评估由独立 fresh worker/冻结evaluator/21 checks；报告明确smoke非T15成功；不自动进stage1 | CONTROLLED（说明） |
| R42C-7 | 冻结资产与历史保护：371 manifest 文件条目+baseline/BAM/smoke/eval/history 前后SHA检查；历史失败/预检 dry-run/重复 run 均保留且不得覆盖 | **A** evidence before/after + tests | 证据漂移/追溯失败 | 全阶段 SHA before/after；唯一 run 目录；不删失败；脚本 run_smoke 拒绝覆盖既有 run/checkpoint；stage1未执行 | CONTROLLED（当前） |
| R42C-8 | Telemetry 集成与 Gate4.1 一致性：真实 update 记录所有 required 字段；CSV+normalizer per-dim+TB；没有 unavailable 伪造 | **A/B** 训练 CSV/restore | 指标缺失导致误判 | 每 iteration 写 CSV/TB；preflight telemetry static/instantiate；report逐iter检查；未来stage1沿用 | CONTROLLED（smoke） |
| R42C-9 | Stage1 脚本/配置存在但未批准未执行：max_iterations250/ckpt50/eval50 仅配置；若误执行会超额训练 | **A** 脚本 guard/未运行；**C** 未验证 | 违反授权/预算 | run_stage1.sh要求显式批准flag并拒绝默认执行；本阶段未运行；manifest记录仅生成 | CONTROLLED（未执行） |
| R42C-10 | 资源/并发/自动化：run_smoke单进程64env后顺序eval；本次资源/退出码记录；未来GPU/内存/并发限制 | **A/B** resources；**C** 长训资源未知 | OOM/超时/覆盖 | 脚本记录资源/退出码/唯一run；异常即保留日志停止；不自动续训 | OPEN（长训） |
