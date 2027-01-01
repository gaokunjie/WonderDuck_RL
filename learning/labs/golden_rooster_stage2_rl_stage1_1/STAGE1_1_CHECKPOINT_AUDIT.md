# STAGE1_1_CHECKPOINT_AUDIT

日期：2026-12-31  
Stage：Stage 1.1（只读 checkpoint 结构与恢复审计；**无 optimizer update/无参数修改/无续训/无仿真**）  
输入：`stage1/runs/stage1_64env_250it_seed2001_20261231_115110/checkpoints/model_0.pt`、`gate4_2c/runs/smoke_gate42c_64env_5it_seed2001_20261231_113811/checkpoints/model_5.pt`  
结果 JSON：`analysis/stage1_1_diagnosis.json` 的 `checkpoint_audit`

> 证据分级：**A** 实际读取/只读 load 探针证明；**B** 从结构推断的后果；**C** 未续训轨迹/未来 checkpoint 行为未验证；**D** 建议未实施。

## 1. 资产保护与实际 SHA（A）

| 文件 | SHA256 | 状态 |
|---|---|---|
| Stage1 `model_0.pt` | `d6f0202295c3b4864a079ff072a37b5e62832cde333cf8ffa0b4ef7ef2b8b304` | 只读；训练前初始 checkpoint（iter=0）；Stage1 因 iter13 hard stop 未产生 model_50/model_250，**不存在 iter13 checkpoint** |
| Gate4.2C `model_5.pt` | `1391583d69be7c3d4297184e76ccb72d5d7c9920b8e8fcab1187ac5cee7e6211` | 只读；Gate4.2C 5-iter smoke 最终 checkpoint（iter=5） |
| Stage1 `STOP_REASON.json` | `83fad74f339bba0d296be8768581767ce63dded8181dd5a3d00108af4d23ae60` | 只读；记录 hard_stop/grad_norm_preclip_hard、completed_iterations=13、ppo_update_calls=13、optimizer_step_calls=260 |
| 冻结 manifests | Gate1 `2490d029…` / Gate2 `1285f2f3…` / Gate3 `ce6819df…` / Gate4 `4099a394…` / Gate4.1 `d1ffac9e…` / Gate4.2 `43d0e2ed…` / Gate4.2C `1824bfcd…` / Stage1 `51d650a9…` | 全部校验一致，542 条目无变更（A） |

## 2. 两个 checkpoint 的字段逐项审计（A）

两个 checkpoint 均为 `checkpoint_format_version="gate42c_v1"`，顶层 keys：
`actor_state_dict, critic_state_dict, optimizer_state_dict, iter, tag, timestamp, config, env_metadata, update_counts, rng_state, probe_obs, probe_actor_output, checkpoint_format_version`。

| 项目 | Stage1 `model_0.pt` | Gate4.2C `model_5.pt` |
|---|---|---|
| `iter` / `tag` | **0 / `initial_before_update`** | **5 / `iter_5`** |
| actor state_dict | 有（MLP+distribution；含 normalizer buffers） | 有（同结构） |
| critic state_dict | 有 | 有 |
| optimizer state_dict | 有（Adam param_groups 1个，lr=**3.0e-4**；state为空，Adam step=[]） | 有（Adam param_groups lr=**1.70859375e-4**；Adam step values=[**100**]） |
| actor normalizer | 有 `_mean/_std/_var/count`，**count=0**（59维） | 有，**count=7680**（=5×64×24） |
| critic normalizer | 有 `_mean/_std/_var/count`，**count=0**（78维） | 有，**count=7680** |
| RNG state | 有 python_random/numpy_random/torch_cpu/torch_cuda 四键 | 同四键 |
| iteration index | 有（iter=0） | 有（iter=5） |
| update counts | `{ppo_update_calls:0, optimizer_step_calls:0}` | `{ppo_update_calls:5, optimizer_step_calls:100}` |
| config | 含 actor/critic/algorithm/seed/env/reward配置，lr3e-4、desired_kl0.01、schedule adaptive 等 | 同结构（Gate4.2C smoke config） |
| env_metadata | 含 Gate4.2 env/reward_sha/slot/terminal contract 等 | 同结构 |
| probe_obs / probe_actor_output | 有（64×…… probe batch；actor 14维 deterministic output shape (64,14)） | 有（shape (64,14)） |
| **scheduler / adaptive LR state** | **无独立 scheduler 字段；无显式 `alg.learning_rate` 标量；adaptive 当前值仅体现在 optimizer param_groups lr** | **同样缺失**（optimizer lr=1.70859375e-4，但无显式 `alg.learning_rate`/scheduler state） |

- 只读 load probe（CPU 模型加载 strict=True + 存储的 `probe_obs` deterministic forward，无 optimizer update/backward/文件写入）：
  - `stage1_model_0`：actor probe output max abs diff **8.15e-10**（float32 CPU 前向舍入级；≤1e-7）；actor/critic normalizer count=0；stock PPO 加载后 optimizer param_group lr=3e-4，`alg.learning_rate=3e-4`，二者一致。
  - `gate42c_model_5`：actor probe output max abs diff **3.73e-8**（≤1e-7）；normalizer count=7680；stock PPO 加载后 optimizer param_group lr=**1.70859375e-4**，但 `alg.learning_rate` 仍为配置初始值 **3.0e-4**，`adaptive_lr_scalar_matches_optimizer_after_load=False`。
  - 探针期间 optimizer_step/update 执行次数：**0**；未修改任何 checkpoint 或参数保存。

## 3. 缺失项与后果（A/B/C）

1. **Stage1 训练后期 checkpoint 缺失（A）**：由于 Stage1 `checkpoint_interval=50`，而 hard stop 发生在 iter13，只有训练前 `model_0.pt` 存在；没有 model_13/model_50/model_250。后果：无法从 iter13 状态恢复 critic/optimizer/normalizer，也无法对 iter13 训练后策略做独立评估。风险登记已记录；本阶段不自动恢复。
2. **Adaptive LR 标量/scheduler state 未显式保存（A）**：`optimizer_state_dict.param_groups[0]["lr"]` 保存了最近一次的 optimizer lr，可用于重建（Gate4.2C model5 中为1.70859375e-4），但 stock `PPO.load` 只加载 optimizer state dict，不会同步 `PPO.learning_rate` 属性；fresh PPO 的 `alg.learning_rate` 仍取 config 初始3e-4。若未来从 adaptive 已调整过的 checkpoint 续训，下一次 adaptive LR block 会以错误的 `self.learning_rate` 起点更新并覆盖 optimizer param_group lr（B：由代码路径证明；C：尚未进行真实续训验证，因为本阶段/Stage1 均未 resume）。**这是 checkpoint/trainer 集成缺陷，不是 iter13 hard-stop 的原因**（Stage1 从初始 config 开始训练，未执行 resume；model_0 lr恰好与config一致）。
3. **无独立 RNG 外部 CUDA/Warp 状态**：checkpoint 保存 torch CPU/CUDA、numpy、python RNG；Warp/环境内部随机状态不在 RNG state 中；未来精确续训的环境末状态/延迟 buffer/auto-reset 不在 checkpoint 中（Gate3/4.2C 契约是重启 episode 从环境新 episode 开始，而非轨迹级精确续接）。C。
4. **Stage1 model_0 是否适合用于恢复（最终回答）**：
   - **结构上适合作为“从初始状态重新开始一次新 run”的起点**：actor/critic/optimizer/normalizer(count0)/RNG/iteration0/update_counts/config/env_metadata/probe 都齐全；只读加载 probe diff≤8.15e-10；初始 optimizer lr=config lr=3e-4，adaptive scalar 在 model0 上恰好一致；preflight 初始保存/恢复也 PASS。
   - **不适合作为 iter13 失败训练的恢复点**：model_0 是完全未更新的初始权重（0更新），不能恢复 iter13 的 actor/critic/optimizer/normalizer/参数；用它 resume 等于重新从0开始，且若继续相同配置/随机种子/未处理 reward-value 分布突变，预计会重现 iter13 问题（B/C，未重跑验证）。**是否允许重跑/怎样修复，需人工决定；本阶段未续训。**
   - 未来若要允许恢复经过 adaptive 更新的 checkpoint，必须在新的独立 trainer/checkpoint 代码中显式保存/恢复 `alg.learning_rate`（或加载后从 optimizer state 同步）并加入回归测试；不得改冻结 Stage1/4.2C 文件。
