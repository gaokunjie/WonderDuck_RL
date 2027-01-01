# STAGE1_RISK_REGISTER

日期：2026-12-31  
Stage 1：250 iteration Residual PPO 正式训练风险登记（仅限授权预算，不自动延伸）

| ID | 风险 | 证据/分级 | 影响 | 检测/缓解 | 状态 |
|---|---|---|---|---|---|
| S1-1 | **Stage1 未完成250 iter**：iter13首次进入B_hold时触发 gate4临时 grad_norm_preclip_hard（critic pre-clipped 447.77 >100），当时value_loss 3.50→1292.51、reward_total -0.217→+3.639；仅1个B_hold iteration，无T15训练结论 | **A/B** 真实日志/STOP_REASON；**C** 根因与阈值工程意义未验证 | 训练预算未完成；无最终模型/无独立评估 | 按规则立即停止，未自动续训/放宽阈值/改PPO超参；保留全部日志/telemetry/STOP_REASON/历史run | STOPPED_HARD（OPEN人工审阅） |
| S1-2 | 停止/异常事件：hard_stop=True，reasons=['grad_norm_preclip_hard']；review counts={"approx_kl_review": 3, "normalizer_min_std_nonphase_actor": 6, "normalizer_min_std_nonphase_critic": 13, "grad_norm_preclip_review": 6} | **A/B** 日志；**C** 阈值未验证 | 阈值噪声或真实异常 | review与hard分开；硬安全阈值/21 checks冻结；评估失败即停止保留；未自动续训 | STOPPED_HARD |
| S1-3 | 独立评估未运行：hard stop在iter13，早于首个eval_interval=50；无seeds0/1/2 T15/21 checks数据；model_50/model_250不存在，restore未执行（仅model_0存在，preflight初始保存恢复通过） | **A** exit logs/summary；**C** 未知 | 无法判断T15/泛化；不能把训练reward当成功 | eval/STAGE1_T15_PROGRESS保留无数据状态；未伪造/跳过；未自动恢复 | UNAVAILABLE（因hard stop） |
| S1-4 | Adaptive lr/KL/grad/policy std 训练动态：lr 范围见 metrics；review flags见报告；Gate4 临时硬阈值若触发已停止 | **B** 训练曲线；**C** 长训/阈值物理意义未验证 | 训练不稳定/过早停止 | 逐iter记录全部 telemetry；hard/review分开；不擅改 PPO 超参/奖励权重；不自动续训 | CONTROLLED/观察 |
| S1-5 | Checkpoint/恢复：hard stop前仅保存model_0.pt（初始）；未到50 iter无model_50/model_250；最终checkpoint不存在、restore未执行（rc97）；preflight初始checkpoint保存恢复PASS | **A** 文件/exit记录；**C** 续训未测 | 无最终checkpoint可发布/恢复；需人工处理 | 保留model_0与全部日志；不自动生成/覆盖；未来若恢复需另行批准并新建run | OPEN（未达checkpoint间隔） |
| S1-6 | 冻结资产/历史保护：7 manifests/463文件条目+冻结基线/BAM/Gate3 model5/10/Gate4.2C model5 + before/after SHA；历史 runs/eval 保留 | **A** evidence+manifest | 证据漂移/历史丢失 | 全阶段 before/after 校验；唯一 Stage1 run/checkpoint 不覆盖；失败/评估目录保留；不执行 Stage2 | CONTROLLED |
| S1-7 | B_hold 训练覆盖仅 iter13 一次（1408 env-steps；B_hold reward_total=3.9941/load=2.6211/support=2.3124/peak_roll10=-0.5912/slip=-0.1939）；紧接触发hard stop，不能作为卸载学习趋势 | **B/A** reward CSV；**C** 学习未验证 | 过度解读单次B_hold reward | 单独记录并明确仅1个iteration；与独立评估交叉（当前无评估） | OPEN（单iteration，不可下结论） |
| S1-8 | 资源/并发/预算：单训练进程64env；每50评估时训练暂停、独立 evaluator fresh subprocess（trainer+evaluator主+worker ≤3进程，无并发物理step）；250 iter 完成后停止 | **A/B** resources/exit logs；**C** 长时资源未测 | OOM/超时/并发/超训 | run_stage1.sh 唯一run/记录资源/退出码；不自动扩env/续训/T12/T10/Phase2/真机 | CONTROLLED（授权范围内） |
| S1-9 | 失败/异常保留：首次启动run `runs/stage1_64env_250it_seed2001_20261231_115016` 在preflight后被中止（无训练step/无checkpoint，仅保留preflight与空train_stdout），因eval目录创建冲突修复后新run `..._115110` 完成13 iter直到hard stop；所有失败/日志/STOP_REASON保留未删 | **A** 文件/日志 | 误用失败run/丢证据 | 不删除/不覆盖；报告/manifest标注；新run唯一 | RECORDED |
