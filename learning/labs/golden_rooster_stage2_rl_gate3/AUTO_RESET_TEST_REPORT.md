# AUTO_RESET_TEST_REPORT

日期：2026-12-30  
Gate：Gate 3（Vectorized Residual Env auto-reset / terminated-vs-truncated / 780 timeout 前置测试）  
测试：`tests/test_env_auto_reset.py`；结果：`analysis/auto_reset_test_summary.json`  
总体结果：**ENV_AUTO_RESET_TESTS_PASS=True**

## 1. 测试对象与语义

`ResidualVectorEnv`（`residual_vec_env.py`）显式支持 `num_envs`（smoke 强制64，本测试用3 env加速执行）；每 env 独立：
- `ResidualAdj6BatchController` state（`step_idx`、phase/sA/sB、int_err+leak、anchor/ar_anchor、sag/lat、applied_prev rate limiter）；
- `episode_step`（0..780）、`last_residual`（clipped u，初始/重置0）、`roll_buf`/`roll_count`、`home_com`、`init_left/right_sites`、episode accumulators、`just_reset_mask`、`_prev_measure_term`、obs（actor59/critic78）。

Auto-reset 语义：
- 安全终止：Gate2 `evaluate_terminations` 任一 safety reason → `terminated=True`、`truncated=False`、`extras["time_outs"]=False`、`done=1`、reason写入日志；
- 正常 timeout：`episode_step >= 780` 且无 safety → `terminated=False`、`truncated=True`、`extras["time_outs"]=True`、`done=1`、reason=`time_out_780`；
- `done = terminated | truncated`；`extras["time_outs"]` 仅正常 timeout 为 True（供PPO gamma*V bootstrap）；安全终止不 bootstrap；
- 仅对 `done` 的 env 执行独立 reset：`env.reset(env_ids)` → `write_home_subset` 写 HOME → 重算measure → `controller.reset(ids)` → `last_residual[ids]=0` → 清 rolling/episode state → 重算 obs；非 done env 状态不受影响；
- reset 后 episode 首步不误判 reimpact（reset接触获取不是reimpact）；下一步继续正常检测。

## 2. 测试步骤与结果

### 2.1 初始契约
- `num_envs=3`，actor `(3,59)`，critic `(3,78)`，action dim14，max_episode_length780；
- 初始 `episode_step=0`、controller `step_idx=0`、`last_residual=0`；
- actor obs 的 last_residual 切片全0，phase one-hot 全为 `init`；**通过**。

### 2.2 正常步与非零 residual/last_residual
- 3 env 连续20步输入 `residual=0.25`（14维全0.25），均在 init 阶段无 done；
- 结果：`controller.step_idx=20`、`episode_step=20`、`last_residual` 全0.25、actor obs last_residual 切片全0.25、int_err非零；**通过**。

### 2.3 同步步中的安全终止/timeout/未受影响 env（desynchronized）
测试设置：
- env0：在 step 前把实际 `left_hip_roll` 关节位置设置为 0.44 rad（soft_hi=0.3962 rad，实际 soft margin <0.03 rad），触发安全终止；
- env1：将 `episode_step[1]` 设为 779，下一步到达第780步触发正常 timeout；
- env2：不修改，保持前20步状态；
- 3 env 同一环境 step（input residual=0）。

结果（`done`, `time_outs`, `reasons`）：

| env | done | extras["time_outs"] | reasons | reset后 |
|---|---:|---:|---|---|
| 0 | 1 | **False** | `['unexpected_contact_loss','soft_margin_lt_0p03rad','slip_gt_5mm']` | episode_step=0、controller.step_idx=0、last_residual=0、obs init one-hot |
| 1 | 1 | **True** | `['time_out_780']` | episode_step=0、controller.step_idx=0、last_residual=0、obs init one-hot |
| 2 | 0 | False | `[]` | episode_step=21、controller.step_idx=21、非reset；int_err继续演化 |

- completed episode records：2条；env0 `terminated=True,time_out=False`；env1 `time_out=True,terminated=False,episode_length=780`；**通过**。
- 说明：env0 被人为破坏多个安全条件（软限位/接触/slip），Gate2 termination 同时捕获全部真实原因；本条验证的是 safe termination 与 timeout 的区分，不是跌倒训练结果。

### 2.4 子集 reset 不影响其他 env
- 快照 env1/env2 的 `sim.data.qpos/qvel`、controller `step_idx/int_err/applied_prev/anchor_valid/ar_valid`、`last_residual`；
- 调用 `env._reset_envs([0], measure)` 仅复位 env0；
- 结果：env1/env2 的 qpos/qvel 逐位不变、controller 全部状态逐位不变、last_residual逐位不变；env0 step_idx/episode_step=0；**通过**。

### 2.5 自然 780 步 timeout（非人工改 episode_step）
- 调用 `env.reset()` 重置3 env；输入全零 residual，完整运行780控制步：
  - step1–779：`done` 全0，无早停；
  - step780：`done` 全1，`extras["time_outs"]` 全True，`last_termination_reasons` 全为 `['time_out_780']`（无 safety reason）；
  - 随后自动 reset：`episode_step` 全0、controller.step_idx全0、last_residual全0、返回obs last_residual全0且phase one-hot全 `init`；
  - 产生3条 completed episode，全部 `episode_length=780, time_out=True, terminated=False`；**通过**。

## 3. Timeout bootstrap 交叉测试

`tests/test_timeout_bootstrap.py` 使用真实 rsl_rl 5.0.1 `PPO.process_env_step`：
- 两 env 的 value=[2.0,3.0]、reward=[0.5,0.5]、dones=[1,1]、`extras["time_outs"]=[True,False]`、gamma=0.995；
- 存储 reward=`[2.49, 0.5]`：timeout行 0.5+0.995×2.0=2.49；安全终止行 0.5无bootstrap；dones均存储为1；
- 结果：**TIMEOUT_BOOTSTRAP_TEST_PASS=True**（`analysis/timeout_bootstrap_summary.json`）。
- 证明不会把正常 timeout 当摔倒终止，也不会让安全终止错误获得timeout bootstrap。

## 4. 命令与结果

命令（Gate3目录）：`python tests/test_env_auto_reset.py`
结果：**ENV_AUTO_RESET_TESTS_PASS=True**；JSON `analysis/auto_reset_test_summary.json`。  
命令：`python tests/test_timeout_bootstrap.py`
结果：**TIMEOUT_BOOTSTRAP_TEST_PASS=True**。

未修改原始21 checks、安全阈值、Gate1/Gate2文件或冻结基线；未进行训练/大规模仿真。

## 5. 文件 SHA / commit

| 文件 | SHA256 |
|---|---|
| `tests/test_env_auto_reset.py` | `efdba54a970c86682d3173a9bcbc7e59325562ae24c97bb7fc30c888f2a4f566` |
| `analysis/auto_reset_test_summary.json` | `a105f04f2a683f0975513da2e4a94742a0f8a5098f9235be40dffd8e359bfc49` |
| `residual_vec_env.py` | `aa279bd6583346d4550e06945e57ba109d112087b76192350a508c29f8a2f4d1` |
| `tests/test_timeout_bootstrap.py` | `3dd3256c293e0780dbb6825e91c2bf55b2b61dd1174901ff154874673fdf93e0` |
| `analysis/timeout_bootstrap_summary.json` | `3b31c30a11a145f88cc873c820ef820883f827e831f17fe8e12ceae5f50d4818` |

- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate3 docs commit `a3f2fe8bb589c68ea531aee311787f15e7e5cc18`。
- 完整清单：`gate3_manifest.json`。

**Gate 3 auto-reset/timeout 测试通过。**
