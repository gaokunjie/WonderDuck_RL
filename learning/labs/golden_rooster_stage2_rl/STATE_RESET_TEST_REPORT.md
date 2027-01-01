# STATE_RESET_TEST_REPORT

日期：2026-12-30  
Gate：Gate 1（未启动 PPO/训练/真机；未修改冻结基线/阈值）  
测试代码：`tests/test_state_reset.py`  
完整机器结果：`analysis/state_reset_summary.json`  
总体结论：**GATE1_STATE_RESET_PASS=True（failed=[]）**

## 1. 测试范围

针对 `Adj6BatchController` 的 per-env 独立状态与 reset 语义测试：

1. N=3 多环境同时运行（不同 seed trace 测量序列）各环境状态不互相污染；
2. 单独 reset 某一个环境不影响其他环境；
3. phase 切换（B_transfer/A_return）时 anchor 正确更新；
4. reset 后积分状态、rate limiter（`applied_prev`）、phase/step_idx、sag/lat、anchor/ar_anchor 全部正确初始化；
5. 连续运行多个 episode 后无上一 episode 状态残留；
6. 不同环境使用不同 seed/顺序时结果可重复且互相独立；
7. 额外真实 `ManagerBasedRlEnv` N=3 环境（官方 stand/BAM 栈）单 env reset 验证。

说明：Gate1 等价性测试已经证明，同一进程顺序创建多个独立 env context 时，MuJoCo Warp/接触求解可能出现极小仿真数值漂移（不是控制器目标生成差异；无动力学 measurement-replay 证明控制器目标生成误差为0）。因此本文件把 **控制器状态隔离测试**（合成 measurement 输入、确定性对比，可做到逐位0差）与 **真实 env 单 env reset 测试**（验证 qpos/qvel/controller tensor 的逐位隔离）分开报告；不把物理数值漂移混同为控制器状态污染。

## 2. 测试结果总表

| 测试 | 结论 | 关键结果 |
|---|---|---|
| T1 多环境状态隔离（合成，N=3，780步） | **PASS** | 3个env分别喂 seed0/1/2 trace measurement；每个env与独立 N=1 参考 controller 逐step比较，目标/积分/comp/sag/anchor/phase 等最大误差全部 **0.0**，mismatch={} |
| T2 单独 reset env1（合成，step140后重置并继续160步） | **PASS** | reset后字段全正确；env0/env2 所有controller状态逐位不变；env1继续轨迹与fresh单env参考误差 **0.0**；env0/env2与原轨迹误差 **0.0**；最后phase env0/2=B_hold、env1=B_transfer |
| T3 phase切换 anchor 更新 | **PASS** | B anchor 精确在 step141（B_transfer首步）设置；ar_anchor 精确在 step581（A_return首步）设置；值与当前measurement/refB0/refA1一致；reset清空；第二条轨迹按新measurement设置且值不同于第一条 |
| T4 reset初始化 | **PASS** | step_idx=0、int_err/load_est=0、applied_prev=home_row、sag_prev=lat_prev=0、prev_phase_id=-1、anchor_valid/ar_valid=False、anchor/ar数值恢复默认 |
| T5 连续多 episode 无残留（N=3，2×780步） | **PASS** | 第一episode末状态非零（int_err/anchor/ar有效）；reset全清零；第二episode与第一episode全字段误差 **0.0**（含 raw_action/encoder_bias） |
| T6 不同环境 seed 顺序重复性（[2,0,1] vs [0,1,2]） | **PASS** | 新N=3 controller按重排轨迹运行，每个env与对应原env目标/状态/anchor/phase误差 **0.0**（raw/bias因env行bias不同排除比较） |
| T7 真实 N=3 env 单位置 reset（官方 BAM/stand 环境） | **PASS** | step150仅reset env1：env0/env2 qpos/qvel 与controller状态逐位不变；env1 controller状态清零；继续30步后phase env0/2=B_transfer、env1=A_transfer（step_idx [181,31,181]） |
| measurement-replay（独立交叉证据） | **PASS** | seeds0/1/2 原始measurement输入batch，raw/target/applied/int/comp/anchor等最大误差 **0.0**（详见等价性报告） |

## 3. 分项细节

### 3.1 T1 多环境独立状态（N=3 合成输入）

- 构造真实 `ManagerBasedRlEnv` N=3（`sf.build_smoke_cfg(3, seed=0, friction=1.0)`，仅用于提供 action/entity/limit/bias 契约；本测试**不步进物理**，只把原始 trace measurement 作为确定性输入喂给 batch controller）。
- 三个 env 分别输入 seed0/seed1/seed2 轨迹的780步 measurement；同时用 N=1 env/controller（无物理步进）分别独立回放三条轨迹作为参考。
- 被比较字段：`raw_action`以外所有目标/状态字段 `applied, target_final, q_des_base, int_pre, int_err, comp_preclip, comp_clipped, obs_off, load_est, sag_app, lat_app, sag_prev, lat_prev, phase_id, phase_name, sA, sB, prev_phase_id, step_idx_before, anchor*, ar_*, rate_limited, action_offset`，以及 `encoder_bias`。
- 结果：三个env与三个独立参考的所有比较字段最大误差 **0.0**，mismatch `{}`。
- **忽略字段**：`raw_action` 与 `encoder_bias` 不参与该合成隔离比较，原因是 N=3 env 的第 i 行 encoder_bias 由 N=3 startup 采样产生，与 N=1 参考 env 的 startup encoder_bias 向量不同；encoded bias 是环境属性，不是 controller 状态。raw action 的精确性已由等价性测试（相同env/seed）与 T5（同 env 多 episode）证明，控制器状态独立性由上述 target/applied/状态字段逐位0误差证明。

### 3.2 T2/T4 单环境 reset 与其他环境不受影响

- N=3 合成 controller 先运行140步（到达 A_hold 结束），保存所有状态；仅对 env1 调用 `ctrl.reset([1])`：
  - env1：`step_idx=0`、`int_err=0`、`load_est=0`、`applied_prev==home_row`、`sag_prev=lat_prev=0`、`prev_phase_id=-1`、`anchor_valid=False`、`ar_valid=False`、`anchor_*`数值清零且 refB0 恢复默认、`ar_*`数值清零且 refA1 恢复默认——全部为 True；
  - env0/env2：全部状态张量（step_idx/int_err/load_est/applied_prev/sag/lat/prev_phase/anchor*/ar*）与 reset 前逐位相等（`np.array_equal` 全部 True）。
- 继续160步：
  - env1 输入重新从 seed1 trace 第0步开始（reset 后新 episode），与 fresh N=1 参考 controller 的160步所有比较字段误差 **0.0**；
  - env0/env2 继续原轨迹第140–299步，与原无 reset 参考对应切片误差 **0.0**（含 raw_action；因同一 env 行 bias 一致）；
  - 最后 phase：env0=B_hold、env2=B_hold、env1=B_transfer，证明各 env phase 独立。

### 3.3 T3 phase 切换 anchor 正确更新

- 对 seed0 轨迹完整780步：
  - 在 step141（B_transfer 首步）之前 `anchor_valid` 全 False；step141 精确变为 True；
  - step141 的 `anchor`（x,y,roll,pitch + refB0_rpy/com）与该步输入 measurement 的 `com32 x/y`、`rpy roll/pitch` 及冻结 `eval_refB(0)` 最大差 ≤1e-12；
  - 在 step581（A_return 首步）之前 `ar_valid` 全 False；step581 精确变为 True，`ar_anchor`（x,pitch,ref_x1,ref_pitch1）与当前 measurement `com32 x`、`rpy pitch` 及冻结 `eval_refA(1.0)` 最大差 ≤1e-12；
  - anchor 自 step141 保持 True 到 center；ar_anchor 自 step581 保持 True 到 center（与原始代码只在首次进入时设置、之后不清除的语义一致）。
- reset 后 anchor/ar 有效位均清空；再次运行第二条轨迹（seed2 测量输入）到 step141/step581，新 anchor/ar 值与新输入 measurement 匹配且明显不同于第一条轨迹（>1e-9），证明没有沿用上一 episode anchor。

### 3.4 T5 连续多 episode 无状态残留

- N=3 controller 连续运行第一 episode 780步（三个 env 不同 trace 输入）；episode 末确认状态非零（`max|int_err|>0`、存在有效 anchor/ar）；
- 调用 `ctrl.reset()`（all envs）：所有 env 的 step_idx/int_err/applied_prev/anchor/ar 等全部恢复初始，逐位检查通过；
- 第二 episode 用完全相同输入再运行780步：所有三个 env 与第一 episode 的逐 step 输出/状态（含 raw_action、encoder_bias、target、applied、int_err、comp、sag/lat、anchor、ar、phase、rate_limited）最大误差 **0.0**，无上一 episode 残留。

### 3.5 T6 不同 seed/环境顺序可重复且独立

- 用 fresh N=3 controller 将三条 seed trace 按顺序 `[2,0,1]` 重新分配输入 780步；
- 每个重排 env 与原先对应 env（`[0,1,2]` 排布）比较：`applied/target_final/q_des/int/comp/sag/anchor/ar/phase/rate_limited` 等全部最大误差 **0.0**，mismatch `{}`（忽略 raw_action/encoder_bias，原因同 T1 的 env 行 bias 差异）。
- 该结果说明 controller 输出只取决于该 env 自身的输入/状态序列与 schedule 进度，不依赖其他 env 的 seed、顺序或输入。

### 3.6 T7 真实 N=3 ManagerBasedRlEnv 单 env reset

- 构建与冻结基线相同的官方 stand/BAM 环境 N=3（`sf.build_smoke_cfg(3, seed=0, friction=1.0)`，写 HOME，reset seed0）；N=3 batch controller 正常闭环运行150步（含真实BAM延迟/接触），得到稳定多env运行状态。
- 在 step150 仅对 env1：
  - `env.reset(env_ids=[1], seed=0)`（重置 action manager/delay/actuator reset 等官方管理状态）；
  - 用 `write_home_subset` 将 env1 写回 HOME root/joint qpos/vel，`scene.write_data_to_sim/sim.forward/sim.sense`；
  - `ctrl.reset([1])`。
- 结果：
  - env0/env2 的 `sim.data.qpos/qvel` reset 前后**逐位相等**（`torch.equal` True）；
  - env0/env2 controller 全部状态张量 reset 前后逐位相等；
  - env1 controller 状态清零校验通过；
  - 继续30步真实闭环后，`step_idx=[181,31,181]`，下一步 phase probe 为 `['B_transfer','A_transfer','B_transfer']`——env1 从 reset 的入口阶段独立推进，env0/2 保持在原B阶段；所有动作有限、无错误。
- 该测试验证了真实 env 的单行 reset 不会污染其他 env 的物理状态和 controller 状态，且 controller reset 与 env reset 匹配（调用方需同时写回 HOME 或调用方自己的 reset 状态）。

## 4. 未解决/风险说明

1. `reset` 的职责边界：`Adj6BatchController.reset(env_ids)` 只清控制器状态；物理仿真/执行器/延迟缓存需由 mjlab `env.reset(env_ids)` 及 HOME 状态写入负责（本测试提供 `write_home_subset` 示例）。Gate 2 训练环境若将 controller reset 放在 env reset event/回调中，必须保证同一步内 controller state 与 env 物理 reset 顺序一致，否则会引入 stale applied/int/anchor。
2. 合成隔离测试中 raw_action/encoder_bias 因参考env与N=3 env的startup bias向量不同被排除比较；实际相同环境下等价性测试证明 raw_action 误差0.0，多episode T5 也证明同env raw误差0.0。
3. `anchor`/`ar_anchor` 在原始代码中进入对应阶段首步后保持到 episode 结束（不被显式清除），Batch 保留同一语义；reset 后必须清空，已测试通过。
4. Gate1 仍未实现残差注入/Gate2接口；本报告只覆盖冻结 adj6 batch controller 的状态与 reset 语义。

## 5. 文件 SHA 与 Git commit

| 文件 | SHA256 |
|---|---|
| `analysis/state_reset_summary.json` | `98f1d287fc7a85db1b3744e7aa8d5f7a940451e0f67afb2504c072ea8eb44667` |
| `tests/test_state_reset.py` | `9bb73da153d3af01440df4847bdcd87ebc6e585bcf20bf3484d81b6517cef2f0` |
| `controller_batch.py` | `ce25aaabd5f9c02d5a64c0af3998235382a604b816a794e6a221e70a018fa7ef` |
| `ZERO_RESIDUAL_STEP_ERRORS.csv` | `05c126ce050dc5c5af63f5b74da5b9f7eb8a58b58d1dede2c2fca6a26b3fb066` |
| 冻结 `controller_robust.py` | `4cfbfb21bc8fb52e89068eb94a2155876b73aeb5bf41297b922cfb477e09606f` |
| 冻结 `target_trimmed_small4_adj6.json` | `0cec7e07d6e830545d6e9b0ad76ee5a0567324c2302c2e70f3e3bb6bbfbe2e29` |
| 冻结 `ff_b_trimmed_small4.json` | `2062bea4d4cb1c9689bdc99a9607c21fbd25ede1a1a5445d27c77b5c8e711440` |
| `wonderduck.json` | `dc24ebc614f8ff7572848aab0976abe4362aab098e5a7c4d75680a21c02ba58d` |

- 冻结基线 commit：`dbe5707ae5b47ce327db9d3dead10b46402d0695`
- Gate 1 文档 commit：`1fcdb6a`
- 完整清单：`analysis/gate1_manifest.json`

**Gate 1 状态/reset 测试全部通过；本阶段结束，等待用户审阅并明确批准下一阶段。**
