# 正式训练复刻记录：walk_v1_repro（2026-12-29 启动）

## 启动信息

- 启动时间：2026-12-29 16:01（本机时间）
- 命令（在 `wonderduck_rl/` 下）：

```bash
PYTHONUNBUFFERED=1 nohup uv run --no-sync train Mjlab-Velocity-Flat-Wonderduck \
  --env.scene.num-envs 4096 --agent.max-iterations 10000 \
  --agent.run-name walk_v1_repro \
  > ../learning/labs/stage2_reproduction/train_walk_v1_repro.log 2>&1 &
```

- 训练进程 PID：59676（记录于 `train_walk_v1_repro.pid`）
- 日志：`train_walk_v1_repro.log`
- run 目录：`wonderduck_rl/logs/rsl_rl/wonderduck_velocity/2026-12-29_16-01-16_walk_v1_repro/`

## 生效配置（params/agent.yaml、params/env.yaml）

- `num_envs: 4096`
- `max_iterations: 10000`
- `save_interval: 250`
- `run_name: walk_v1_repro`
- `resume: false`、`seed: 42`
- 动作 14 维，actor 观测 61 维，critic 观测 76 维；`nan_state: 0.0000`

## 启动后首批产物

- `model_0.pt`（4,843,519 字节）
- `2026-12-29_16-01-16_walk_v1_repro.onnx`（795,218 字节，训练自动导出，会在每次保存时覆盖）
- `events.out.tfevents.1798531288.kelly.59676.0`
- `params/agent.yaml`、`params/env.yaml`、`git/WonderDuck_RL.diff`

## 早期实测（本机，迭代 0–30 左右）

| 状态 | 每轮耗时 | GPU 总显存 | GPU 利用率 | 说明 |
|---|---|---|---|---|
| 仅训练（无 viser） | 3.10–3.14 s | 7286 / 16376 MiB（训练进程 6176 MiB） | 约 90–93% | 无 OOM，运行正常 |
| 训练 + viser（1 环境） | 4.84–4.89 s | 8598 / 16376 MiB（viser 1306 MiB） | 100% | 训练继续正常 |

- 第 28 轮左右：`Train/mean_reward ≈ 1.34`、`Train/mean_episode_length ≈ 38.7`、
  `Policy/mean_std ≈ 0.727`、`Loss/learning_rate ≈ 0.0022`、`Episode_Termination/nan_state = 0`、
  `Episode_Termination/fell_over ≈ 105.6`（4096 环境下的平均每控制步计数，不是百分比）。
- TensorBoard：<http://127.0.0.1:6006/>（自动显示本 run）
- viser：<http://localhost:8080/>（当前加载本 run 的 `model_0.pt`；
  每 250 轮后可在 Checkpoints 标签点 Sync → Use Latest 热切换）
- 只读终端监控：`uv run --no-sync python ../learning/labs/visualization/training_progress.py`

## 停止记录（2026-12-29，学习者要求停止）

- 16:16 左右向训练进程 PID 59676 发送 `SIGINT`（等效 Ctrl+C），进程退出，日志结尾为
  `KeyboardInterrupt`（发生在 `rsl_rl/algorithms/ppo.py:382` 的 `value_loss.item()` 处）。
- 停止时进度：事件文件最后 step=183，即完成 184 轮（1.8%，it 0..183），用时约 15.2 分钟。
- 最后指标：`Train/mean_reward 96.5196`、`Train/mean_episode_length 847.20`、
  `Policy/mean_std 0.4658`、`Loss/learning_rate 6.6667e-04`、`Policy` 正常，
  `Episode_Termination/nan_state 0`、`fell_over 1.2083`、`time_out 2.7917`。
- **未保存中途 checkpoint**：`save_interval=250`，尚未到第一个周期保存点；按 `SIGINT`
  中断时 `learn()` 循环未走到保存语句，因此目录中只有启动时保存的 `model_0.pt`
  （4,843,519 B）。自动导出的 `.onnx` 与 `model_0.pt` 对应。
- 训练进程已退出；TensorBoard（57820）和 viser（61017，仍加载 `model_0.pt`）保持运行。
  GPU 显存 2586 / 16376 MiB，利用率约 42%（viser 单独运行）。
- 若之后继续：可从 `model_0.pt` 用 `--agent.resume True --agent.load-run 2026-12-29_16-01-16_walk_v1_repro --agent.load-checkpoint model_0.pt`
  续训（第 6 章语义：`model_0.pt` 的 `iter=0`，续训从 it=1 开始，`max_iterations` 为本次新增轮数）；
  未验证实际续训命令，执行前需再次确认。

## 原计划待完成（已因停止而取消）

- 训练持续中（约 9 小时无 viser、约 13–14 小时与 viser 并行；以日志实测 ETA 为准）。
- 第 250 轮左右检查：`model_250.pt` 是否出现、`nan_state` 是否始终 0、每轮时间/显存是否稳定、TensorBoard 曲线是否正常。
- 训练结束后：核对最终 checkpoint 应为 `model_9999.pt`（`max_iterations=10000`，0 基迭代 0..9999），
  记录实际总耗时、最终指标、ONNX 导出校验，并回填状态账本与第 6 章 `[VERIFY]`。
