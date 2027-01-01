# GPU 并行搜索可行性评估报告

日期：2026-12-30  
脚本：`learning/labs/golden_rooster_stage2_identification/gpu_benchmark.py`  
数据：`runs/20261230_gpu_bench/results.json`（本机实测，seed 0，固定 friction=1.0，同一 ground contact/BAM 栈；旧 viser 仿真已停止，GPU 空闲约 14.6 GB）。

## 1. 基准方法

- 使用与 L-M0/L-M1a 相同的 `sf.build_smoke_cfg(num_envs, seed=0, friction=1.0)` 环境构造，仅改变 `num_envs` 与设备。
- 每个配置 warmup 后以零动作计时 `env.step` 的**完整 mjlab env step**（包含 action→BAM→physics、obs/reward/termination 管线；不含自定义 Python `_measure` 传感器采集），分别记录初始化时间、reset 时间、control-step 时间、env-steps/s、physics substeps/s 与显存。
- GPU：RTX A4000 16 GB（15976 MiB），torch 2.9.1+cu128，Warp CUDA。
- 额外说明：CPU 首次 reset 花了 49.3 s（Warp CPU 首次编译/JIT），其后的 step 才反映稳态吞吐。

## 2. 实测结果（same stand stack）

| 设备 / envs | 单 control-step 耗时 (ms) | control steps/s | **env steps/s**（N×control） | physics substeps/s | 相对 GPU 1 env 的 env-step 加速 |
|---|---:|---:|---:|---:|---:|
| CPU / 1 | 29.78 | 33.6 | 33.6 | 134 | 0.47× |
| GPU / 1 | 13.90 | 71.9 | 71.9 | 288 | 1× |
| GPU / 64 | 15.87 | 63.0 | **4,033** | 16,133 | 56× |
| GPU / 256 | 18.34 | 54.5 | **13,956** | 55,823 | 194× |
| GPU / 1024 | 28.88 | 34.6 | **35,459** | 141,836 | 493× |
| GPU / 2048（单独进程） | 44.59 | 22.4 | **45,926** | 183,705 | 638× |
| GPU / 4096（单独进程） | — | — | 失败：`Failed to allocate 1,690,828,800 bytes on cuda:0` | — | — |

- 关键观察：
  1. **GPU 单 env 比 CPU 单 env 快约 2.14×**（71.9 vs 33.6 control steps/s）；CPU 首次编译很慢；GPU 固定开销/延迟主导单 env。
  2. **GPU 多 env 的 env-step 吞吐近似线性放大**：64→4033、256→13956、1024→35459、2048→45926 env steps/s。单 control step 时间只从 13.9ms(1 env) 增到 28.9ms(1024 env) / 44.6ms(2048 env)；每 env 成本下降约 2–3 个数量级。
  3. 4096 env 在本机该栈下分配 1.69 GB 失败（即使 `nvidia-smi` 显示约 14.6 GB free；可能是通过 Warp/CUDA 分配器的单次 allocator/driver 限制或当前环境限制；未继续深挖）。**已验证稳定最大批量 = 2048 envs**；1024 更保守。
  4. 2048 env 时 1 次 50Hz control step 约 45 ms，相当于每秒可推进 **约 4.6 万次 env 物理控制步**；若每个候选姿态只需 ~1–2 s（50–100 control steps）的短 hold 筛选，1024–2048 个候选 wave 大约 2–4 s 墙钟（仅 env.step 计时；未含自定义评估开销）。

## 3. 搜索工作流可行性评估

- **技术可行性：高**。现有 `ManagerBasedRlEnv` 已支持任意 `num_envs` 的 Warp GPU 并行，不需要引入额外框架/训练管线；只需把 L-M1a 的控制器/评估从 Python 单 env 循环改为 **torch batched 张量**：
  - 每个 env 一个候选参数向量（`left_hip_roll` 目标、左腿其他关节、右腿内收/配重、躯干 pitch、头部、控制器增益、BAM 参数采样）；
  - 批量构建 `num_envs=256/1024/2048` 的 cfg（同一 stand 栈；启动事件/friction 固定；如需 BAM 响应参数变化可直接设 `actuator.friction_scale` 或采样 `vin`）；
  - 将当前 `lm1a_unload.py` 中 per-env 的 joint target 生成、外环 P/I、软限位裁剪、rate limit 改为 `(N,14)` torch 张量（已有 `_write_states`/`ActionManager` 均支持 batch）；
  - 评估指标（COM/支撑凸包 margin、左右足接触力/接触计数、`left_hip_roll` 实际-目标误差、软限位余量、扭矩比、滑移、其他接触）读取 `robot.data` / contact sensor 的 batch 张量并向量化计算，避免 Python `_measure` 对每个 env 逐个循环；
  - 短程筛选（如先 0.5–1 s 稳定保持 + 约束过滤）后再用单 env 完整 L-M1a 脚本（含 restore/return HOME、3 seed）做最终复核。
- **预期收益**：相比当前单 env 手动/单脚本试参数（每 run 约 15–25 s），GPU 批量可将候选搜索吞吐提升 2–3 个数量级；可在（`left_hip_roll` 目标、辅助关节、配重/头部、外环参数）空间内做数百到数千候选的筛选；同时可对 BAM 参数（vin/friction scale/延迟范围）做批量鲁棒性检查。
- **风险与限制**：
  - 当前 `lm1a_unload.py` 的传感器/安全监控是 Python 逐 env 实现，直接复制到多 env 会很慢；需要专门写一个向量化搜索脚本（新文件，不动 L-M1a 已保存结果）；
  - 2048 需要约数秒启动，4096 本机失败；先用 256–1024 最稳妥；
  - GPU 评测只适合“筛选”；最终验收必须回到单 env 完整轨迹（含返回 HOME 与安全阈值），并保留 seed 0/1/2 复核；
  - 不要把并行搜索当成放宽容许误差；搜索约束仍为既定阈值（`left_hip_roll` soft≥0.03、COM margin≥1.0mm mean/≥0 min、右负载<50%、力矩比≤0.30、滑移≤5mm、无其他接触/自碰撞、可安全返回 HOME）。

## 4. 建议

1. 先按执行器辨识结论做控制器改进（支撑腿力矩前馈/改进积分或目标补偿），把 `left_hip_roll` 实际-目标误差压到约 0.01 rad，且确认无振荡/饱和；
2. 再新增独立向量化 GPU 搜索脚本（`num_envs=256/1024/2048`；先 256/1024 验证速度与内存），在 A–C4 姿态域 + 控制器参数上批量筛选满足全部阈值的候选；
3. 每个筛出的候选再用单 env `lm1a_unload.py`（3 seeds）完整验证；不直接进行 L-M1b/M1c、PPO 或真机。
