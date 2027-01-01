# STAGE1_EVALUATION_REPORT

日期：2026-12-31 11:52:03  
Stage 1：每50 iterations 独立评估（fresh worker process per seed；seeds 0/1/2；单 env；确定性策略；完整780步；冻结 Gate2 evaluator 原始21 checks）  
运行目录：`/home/kelly/WonderDuck_RL/learning/labs/golden_rooster_stage2_rl_stage1/runs/stage1_64env_250it_seed2001_20261231_115110`；训练 seed=2001；eval seeds=[0,1,2]；seeds_separated=True（每 checkpoint summary 记录）  
评估 checkpoint：**无（训练在 iter13 触发 grad_norm_preclip_hard hard-stop，早于首个 eval_interval=50）；独立 evaluator 未启动，无 T15/21 checks 结果，未伪造/跳过**  
> 独立 evaluator 不导入 trainer/Gate4.2 训练 env，不使用训练在线状态或训练 seed 代替 eval seed；训练进程暂停后顺序运行评估；评估失败保留且不跳过（若失败将触发 hard stop）。

## 1. 每 50 iterations × 3 seeds T15 指标（C）

- **无评估结果**：训练在 iteration 13 hard stop（critic pre-clip gradient norm=447.77 >100 临时 hard threshold），早于首个 eval_interval=50，且未生成 model_50/model_250；因此独立 evaluator 没有任何 checkpoint 可评估；无 seeds0/1/2 的780步/21 checks/T15 数据。该结果不是评估跳过，而是停止规则先触发；不宣称任何 T15/21 成功或失败评估结论。

## 1.1 失败/停止事实
- 运行：`runs/stage1_64env_250it_seed2001_20261231_115110`；status=stopped_or_failed；hard_stop=true；reason=grad_norm_preclip_hard；STOP_REASON.json 已保存；最终 checkpoint=None；restore未执行。
- 首个B_hold rollout（iter13）lead 到 value_loss=1292.51、critic pre-clip grad=447.77；safety termination=0；无NaN/Inf/OOM。
- 因此本文件不包含“每50 iter三seed T15 mean”等结果：没有这些真实数据，不能用合成/旧评估替代。


## 4. T15 达标与趋势判断（C）


- 与冻结 adj6 基线（L-M1b 历史三 seed B_hold mean≈20.3378/19.3874/20.7644%，peak≈28.87/23.60/31.85%）对照仅作参考；不得修改21 checks/阈值。

## 5. A/B/C/D 总结

- **A**：独立 evaluator 脚本静态隔离/preflight 检查通过（不 import trainer/Gate4.2训练env；固定seeds0/1/2；训练seed2001分离）；但本次训练在 iter13 hard stop，未到50 eval点，因此没有实际 eval worker 输出/rows/T15/21 checks；未伪造或补造评估数据。
- **C**：没有独立评估数值；`STAGE1_T15_PROGRESS.csv` 无 checkpoint×seed 行（仅保留空进度结构/失败说明）；不得将训练reward当作评估结果。
- **C（未验证）**：T15、扰动泛化、T12/T10/Phase2、真机均未测试；Stage1 250 iter 未达到。
- **D**：已因 hard stop 停止；等待人工审阅，不自动恢复/续训/进入 Stage2/T12/T10/Phase2/真机。

