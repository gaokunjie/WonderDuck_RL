# 仿真与训练可视化（2026-12-29 更新）

本目录保存本地可视化服务日志、PID 文件和只读进度监控脚本。
**正式训练已于 2026-12-29 16:01 启动，并于 16:16 按要求停止**（停在 it=183，仅保存 `model_0.pt`），
run：`2026-12-29_16-01-16_walk_v1_repro`。TensorBoard 与 viser 仍在运行。

## 当前运行中的服务

### 1. TensorBoard —— 训练曲线实时监控

- 地址：<http://127.0.0.1:6006/>
- 日志：`tensorboard.log`
- PID：`tensorboard.pid`（进程 57820）
- 监控 `wonderduck_rl/logs/rsl_rl/` 下全部 run，新 run 的曲线会自动出现（刷新页面）。
- 当前最新 run：`2026-12-29_16-01-16_walk_v1_repro`（4096 env / 10000 iter / walk_v1_repro）。
- `TensorFlow installation not found - running with reduced feature set.` 是正常提示。
- 常用标签：`Train/mean_reward`、`Train/mean_episode_length`、`Policy/mean_std`、
  `Loss/learning_rate`、`Episode_Reward/*`、`Episode_Termination/*`、`Curriculum/*`。
- 过滤标签的 URL 片段：`#scalars&tagFilter=mean_reward`（不是 `?`）。
- 停止：`kill $(cat tensorboard.pid)`（只停止监控，不影响训练）。

### 2. viser —— 三维仿真观察（已指向新 run 的 model_0.pt）

- 地址：<http://localhost:8080/>
- 日志：`viser.log`
- PID：`viser.pid`（进程 61017）
- 当前加载：`logs/rsl_rl/wonderduck_velocity/2026-12-29_16-01-16_walk_v1_repro/model_0.pt`（1 个环境）
- 启动命令（在 `wonderduck_rl/` 下）：

```bash
nohup uv run --no-sync play Mjlab-Velocity-Flat-Wonderduck \
  --viewer viser --num-envs 1 \
  --checkpoint-file logs/rsl_rl/wonderduck_velocity/2026-12-29_16-01-16_walk_v1_repro/model_0.pt \
  > ../learning/labs/visualization/viser.log 2>&1 &
```

- 随着训练每 250 轮保存新的 `model_N.pt`，在页面 `Checkpoints` 标签点击 `Sync`，
  再点 `Use Latest` 即可热切换到最新检查点（会重置该环境）。
- 用途：`Controls` 暂停/单步/重置/速度/指令/状态；`Groups` 显示隐藏几何体等；
  `Checkpoints` 管理检查点。
- **性能影响（实测）**：不运行 viser 时每轮约 3.11 s；同时运行 viser 时每轮约
  4.86 s，训练总时长从约 9 小时增加到约 13–14 小时。仅在需要看画面时保留 viser，
  不观看时可 `kill $(cat viser.pid)` 释放 GPU，训练会提速。
- 显存：viser 约 1.3 GiB；训练约 6.2 GiB；显存总占用约 8.6 / 16.4 GiB，当前安全。
- 停止：`kill $(cat viser.pid)`。
- 注意：viser 默认监听 `0.0.0.0:8080`；仅本机观看请用 `localhost`。

### 3. 终端进度监控（只读）

`training_progress.py` 读取最新 run 的 tfevents，显示轮次进度条、速度/ETA、
关键指标、最新 checkpoint 与 GPU 占用；自动跟随最新 run。

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --no-sync python ../learning/labs/visualization/training_progress.py
```

- 单次查看：加 `--once`
- 指定 run：`--run 2026-12-29_16-01-16_walk_v1_repro`
- 刷新间隔：`--interval 5`
- 退出：Ctrl+C（只退出监控，不影响训练和 Web 服务）

### 4. 正式训练进程

- 进程 PID：59676（`learning/labs/stage2_reproduction/train_walk_v1_repro.pid`）
- 日志：`learning/labs/stage2_reproduction/train_walk_v1_repro.log`
- 启动命令（在 `wonderduck_rl/` 下）：

```bash
PYTHONUNBUFFERED=1 nohup uv run --no-sync train Mjlab-Velocity-Flat-Wonderduck \
  --env.scene.num-envs 4096 --agent.max-iterations 10000 \
  --agent.run-name walk_v1_repro \
  > ../learning/labs/stage2_reproduction/train_walk_v1_repro.log 2>&1 &
```

- **当前状态：已停止（2026-12-29 16:16，PID 59676 已退出，日志末尾 KeyboardInterrupt）。**
  停止时完成 184 轮（it 0..183），因未到 `save_interval=250`，目录中只有 `model_0.pt`。
- 停止命令：`kill -INT $(cat learning/labs/stage2_reproduction/train_walk_v1_repro.pid)`
  （只停止训练，不删除已有 checkpoint；未到周期保存点时不会有中途 checkpoint）。

## 一键停止全部可视化服务（不影响训练）

```bash
cd /home/kelly/WonderDuck_RL/learning/labs/visualization
kill $(cat tensorboard.pid) $(cat viser.pid)
```
