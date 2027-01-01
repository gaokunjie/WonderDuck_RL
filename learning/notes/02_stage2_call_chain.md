# 阶段 2 笔记：训练入口调用链（2026-12-28）

> 证据来源：`[源码]` 本机安装的 `mjlab 1.3.0`、`rsl_rl` 与项目 `src/`；`[本机实测]` 阶段 1 短跑 run 目录。
> 以 `uv run --no-sync train Mjlab-Velocity-Flat-Wonderduck --env.scene.num-envs 256 --agent.max-iterations 5` 为例。

## 1. 调用链总图

```mermaid
flowchart TD
  A["终端: uv run --no-sync train ..."] --> B["控制台脚本 train<br/>pyproject.toml 声明 train_cli:main<br/>但本机 .venv/bin/train 实际来自 mjlab 包"]
  B --> C["mjlab.scripts.train:main<br/>（本机未经过 train_cli 的显存自适应；未指定 num-envs 时用默认 4096）"]
  C --> D["import mjlab 触发插件加载<br/>mjlab/__init__.py:_import_registered_packages()"]
  D --> E["entry point group = mjlab.tasks<br/>加载 mjlab_microduck.tasks + mjlab_microduck.wonderduck.tasks"]
  E --> F["wonderduck/tasks/__init__.py 调用 register_mjlab_task()<br/>写入 _REGISTRY[task_id] = (env_cfg, play_env_cfg, rl_cfg, runner_cls)"]
  F --> G["scripts/train.py:main()<br/>list_tasks() → tyro 选择 task_id"]
  G --> H["TrainConfig.from_task(task_id)<br/>load_env_cfg() / load_rl_cfg() 深拷贝注册配置<br/>CLI 覆盖 num_envs=256、max_iterations=5"]
  H --> I["launch_training()<br/>创建 logs/rsl_rl/wonderduck_velocity/&lt;时间戳&gt;_velocity/<br/>设置 CUDA_VISIBLE_DEVICES 与 MUJOCO_GL=egl"]
  I --> J["run_train()<br/>device=cuda:0；configure_torch_backends()"]
  J --> K["ManagerBasedRlEnv(cfg.scene, device)<br/>Scene → Simulation(MuJoCo Warp) → load_managers()"]
  K --> L["RslRlVecEnvWrapper(env)<br/>dump_yaml(params/env.yaml, params/agent.yaml)"]
  L --> M["load_runner_cls(task_id) → VelocityRunner<br/>OnPolicyRunner.__init__: 取 obs → 构造 PPO → 构造 Logger"]
  M --> N["VelocityRunner.learn()<br/>安装 BalancedLearningPriority 加权钩子"]
  N --> O["OnPolicyRunner.learn() 循环 max_iterations 次<br/>24 步 rollout(act/step) → compute_returns → alg.update(PPO) → logger.log"]
  O --> P["it % save_interval == 0 或训练结束 → runner.save(model_N.pt)"]
  P --> Q["WonderduckOnPolicyRunner.save()<br/>写入 joint_contract/action_limit_origin_step<br/>→ MjlabOnPolicyRunner.save(): env_state + torch.save"]
  Q --> R["自动 export_policy_to_onnx()<br/>生成 &lt;run_dir&gt;.onnx + 附加元数据(碰撞档/标定等)"]
```

## 2. 每层关键文件与行号

| 步骤 | 文件 | 要点 |
|---|---|---|
| 控制台入口 | `wonderduck_rl/pyproject.toml:54` | 声明 `train = "mjlab_microduck.train_cli:main"`；但注意同名 console script 冲突：本机 `.venv/bin/train` 实际由 `mjlab-1.3.0` 写入，内容是 `from mjlab.scripts.train import main` [本机实测] |
| 显存自适应（本机未生效） | `src/mjlab_microduck/train_cli.py:54-89` | `envs_for_vram()` 本意是在未传 `--env.scene.num-envs` 时按显存选值；但本机 `train` 脚本绕过它，因此实际使用任务默认 `num_envs=4096`（教程 4.3 也注明）[官方教程 + 本机实测] |
| 插件加载 | `.venv/.../mjlab/__init__.py:34-46, 59` | `_import_registered_packages()` 读取 `importlib.metadata.entry_points(group="mjlab.tasks")` 并 `entry_point.load()`；`mjlab` 包导入时自动运行 |
| 任务注册 | `src/mjlab_microduck/wonderduck/tasks/__init__.py:25-33` | `Mjlab-Velocity-Flat-Wonderduck` → `make_velocity_config()` + `VelocityRunner` |
| 配置工厂 | `src/mjlab_microduck/wonderduck/tasks/wonderduck_velocity_env_cfg.py:27-66` | 基于 `make_microduck_velocity_env_cfg(play)` 深拷贝改造成 WonderDuck 配方；默认 `num_envs=4096`、`seed=42`、`experiment_name="wonderduck_velocity"`、`run_name="velocity"`、`logger="tensorboard"` |
| 基础配方 | `src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py:193-949` | `make_microduck_velocity_env_cfg()` 建场景/传感器/奖励/观测等；`MicroduckRlCfg`（912-949）定义 PPO/网络超参 |
| 奖励接续 | `src/mjlab_microduck/wonderduck/tasks/velocity/terms.py:8-53` | `configure_rewards()` 重设行走奖励项与 curriculum 权重阶段（速度/角速度/头姿/清除高度等） |
| 训练主脚本 | `.venv/.../mjlab/scripts/train.py:41-44, 108-177, 180-203, 230-254` | `TrainConfig.from_task` 读取配置；`ManagerBasedRlEnv` 建环境；`dump_yaml` 写参数；`runner_cls(...)` 构造 runner；`runner.learn(...)` |
| 环境构造 | `.venv/.../mjlab/envs/manager_based_rl_env.py:177-246` | `Scene` → `Simulation`（MuJoCo Warp）→ `scene.initialize` → `load_managers()`（事件/指令/动作/观测/奖励/终止/课程等管理器） |
| Runner 基类 | `.venv/.../rsl_rl/runners/on_policy_runner.py:26-54, 56-134, 136-143` | 构造 PPO 与 Logger；每次迭代 rollout 24 步 → 计算回报 → `alg.update()` → 记录日志 → 按 `save_interval` 保存；训练结束保存最后一个模型 |
| WonderDuck Runner | `src/mjlab_microduck/wonderduck/runner.py:17-91` | `save()` 写入 `joint_contract`/`action_limit_origin_step`，调用父类保存后自动导出 ONNX 并附加元数据；`load()` 校验关节契约与 HOME |
| 速度 Runner | `src/mjlab_microduck/wonderduck/velocity_runner.py:1-14` | `learn()` 期间安装 `BalancedLearningPriority`（`tasks/velocity/priority.py`），对停下/慢侧移样本的 advantage 加权，结束后恢复 |

## 3. 短跑 run 目录与配置证据 `[本机实测]`

目录：`wonderduck_rl/logs/rsl_rl/wonderduck_velocity/2026-12-28_21-58-46_velocity/`

- `params/agent.yaml`：`seed: 42`、`num_steps_per_env: 24`、`max_iterations: 5`、`save_interval: 250`、`experiment_name: wonderduck_velocity`、`run_name: velocity`、`logger: tensorboard`、`actor/critic hidden_dims [512,256,128]`、`activation elu`、`obs_normalization true`、`learning_rate 0.001`、`gamma 0.99`、`lam 0.95`、`clip_param 0.2`、`entropy_coef 0.01`。
- `params/env.yaml`：`decimation: 4`、`scene.num_envs: 256` 等（由 `train.py` 在创建 runner 前写入，避免 runner 修改后不可序列化）。
- `model_0.pt`、`model_4.pt`：第 0 次迭代因 `0 % 250 == 0` 触发保存；训练结束保存当前迭代 4。
- `2026-12-28_21-58-46_velocity.onnx`：每次 `save()` 自动导出的策略 ONNX，文件名来自 run 目录名 `_get_export_paths()`。
- `events.out.tfevents.*`：TensorBoard 事件文件；`git/WonderDuck_RL.diff`：训练时的仓库差异记录。

## 4. 一句话串起来

`train` 脚本 → 插件发现并注册任务 → 按 task_id 取配置快照并套用 CLI 覆盖 → 创建 `ManagerBasedRlEnv`（MuJoCo Warp 中构造机器人与管理器）→ 构造 `VelocityRunner`（PPO + 日志）→ 循环 rollout/PPO 更新 → 定期保存 `.pt` 并自动导出 `.onnx`。
