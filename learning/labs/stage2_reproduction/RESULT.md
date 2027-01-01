# 阶段 2 官方短跑复现结果（2026-12-28）

> 依据：`1.教程资料/4.3 WonderDuck 训练与仿真推理(Ubuntu版本).pdf` 4.2.3.5「短跑试跑」。  
> 证据来源：`[官方教程]` + `[本机实测]`。

## 1. 可复现命令

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --no-sync train Mjlab-Velocity-Flat-Wonderduck \
  --env.scene.num-envs 256 \
  --agent.max-iterations 5 2>&1 | tee ../learning/labs/stage2_reproduction/short_trial_stage2.log
```

- 运行时间：2026-12-28 22:13:44 开始；日志记录的 `Time elapsed` 最后为 `00:00:07`。
- 日志文件：`learning/labs/stage2_reproduction/short_trial_stage2.log`
  - SHA-256：`2bfcab254ea00e1d04ab95fa043a4f43a2a0ac8c3a40defe9e7b5aa792639c06`
- 阶段 1 参考日志（同一官方命令，2026-12-28 21:58:46）：`stage1_short_trial_reference.log`
  - SHA-256：`a4cde2839760b4d3256842ee9642ed1046d281cdc1207e1f73912470659194a4`

## 2. 四个官方判据核对

| 判据 | 预期 | 实测（日志行号） | 结果 |
|---|---|---|---|
| 环境数 | 256 | `Number of environments \| 256`（L71）；日志目录 `2026-12-28_22-13-44_velocity`（L19） | 通过 |
| 动作维度 | 14 | `Active Action Terms (shape: 14)`（L148）；动作项 `joint_pos` 14 维 | 通过 |
| 观测维度 (actor) | 61 | `Active Observation Terms in Group: 'actor' (shape: (61,))`（L157）；critic 76 维 | 通过 |
| 5 轮跑完且无 NaN | iterations 0/5–4/5；nan_state 0 | `Learning iteration 0/5`–`4/5`（L293/392/491/590/689）；每轮 `Episode_Termination/nan_state: 0.0000`（L342/441/540/639/738）；无 Traceback | 通过 |

其他正常输出：`Physics step-size 0.005`、`Environment step-size 0.02`（50 Hz 控制）、seed 42、device `cuda:0`、Warp 1.12.0 / CUDA Toolkit 12.9 / Driver 13.2、BAM `m6` 14 joints、19 个 reward 项。  
预期警告：tyro Union 警告、actuator 匹配 14 关节 + 4 site 警告、MjSpec attach timestep/integrator 冲突警告、Warp deprecation warning、`[mdp]` 补丁提示。

## 3. 生成文件与基线（新 run 目录）

目录：`wonderduck_rl/logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/`

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| `model_0.pt` | 4,843,519 | `b1935fa7df484ab4b135dee77a9c0cdac971f62630995eb6a283303d118c6f20` |
| `model_4.pt` | 4,843,519 | `5899a05af41badd286490245bd67ee52c32b3b90d7ded60ee0001a062b7786b8` |
| `2026-12-28_22-13-44_velocity.onnx` | 795,218 | `a14c2007bc765716e8bc4298df9c0e8af38d901ed95be7da6ab92e7991f22156` |
| `params/agent.yaml` | 1,481 | `227d951cfd14e17b8e7cf759e266fabc93f0aee482a166eb979e5ee39b55ec3b` |
| `params/env.yaml` | 68,484 | `c1fb597f32aad1ab9f0e223011473491916e23c761c3fa009a83b85f55d3ff16` |
| `events.out.tfevents.1798467233.kelly.21401.0` | 31,038 | — |
| `git/WonderDuck_RL.diff` | 368 | — |

关键有效配置（来自 `params/agent.yaml`、`params/env.yaml`）：
- `seed: 42`、`num_steps_per_env: 24`、`max_iterations: 5`、`save_interval: 250`、`experiment_name: wonderduck_velocity`、`run_name: velocity`、`logger: tensorboard`
- `decimation: 4`、`scene.num_envs: 256`、`episode_length_s: 20.0`
- `model_0.pt` 因 `it=0` 满足 `it % save_interval == 0` 保存；`model_4.pt` 因 5 轮结束保存最终模型；`.onnx` 随每次 `save()` 自动导出（`WonderduckOnPolicyRunner.save`）。

## 4. 范围说明（诚实记录）

- 本次复现的是官方教程提供的**短跑试跑**（256 环境 / 5 轮），证明环境、配置、训练循环与保存链路可运行。
- 官方正式训练（4096 环境 / 10000 轮，教程估算 10–12 小时）**未在阶段 2 执行**；它属于后续需要时再单独确认的长时间任务（预计在第 6 章正式训练复现时决定是否执行）。
- 本次命令显式写了 `--env.scene.num-envs 256`；省略时会使用任务默认 4096（本机 `.venv/bin/train` 来自 mjlab 包，`train_cli` 的显存自适应不生效）。
