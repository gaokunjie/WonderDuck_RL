# 阶段 2 关卡 L-M0 报告：双支撑向左重心转移

日期：2026-12-30  
状态：**L-M0 通过（3/3 seed）**。**L-M0 的正式定义：双支撑条件下的左侧重心转移与初步承重验证**（不是单腿站立成功，不能作为已具备金鸡独立能力的证据；hold 时右脚仍承担约 21% 体重）。未进入 L-M1，未启动 PPO，未连接真机，未修改正式源码/配置/模型。  
脚本：`learning/labs/golden_rooster_stage2/lm0_double_support_shift.py`  
运行目录：`learning/labs/golden_rooster_stage2/runs/20261230_lm0_seed0/`、`..._seed1/`、`..._seed2/`（每个含 `config.json`、`metrics.csv`、`summary.json`、`stdout.log`、`MUJOCO_LOG.TXT`）。

---

## 1. 物理/仿真配置（实际生效值，来自 `config.json`）[事实]

| 项目 | 值 |
|---|---|
| 环境数 / seed | 1 env；分别 seed 0、1、2（每次独立进程/独立环境） |
| 摩擦 / 地形 | friction = 1.0；平面 ground；`foot_friction` 固定 `(1.0,1.0)` |
| 接触配置 | `make_stand_config(play=True)` 内存副本，ground contact profile（stage6 `build_smoke_cfg`） |
| 执行器 | 官方 BAM `wonderduck.json`，SHA `dc24ebc614f8ff7572848aab0976abe4362aab098e5a7c4d75680a21c02ba58d`；**实际 `vin_range=(6.5, 8.2)`**、`kp_fw=15.0`、`delay_min_lag=3`、`delay_max_lag=6`、`delay_update_period=0`、`delay_per_env_phase=true` |
| 时间步 | 物理 0.005 s（200 Hz），decimation 4，控制 0.02 s（50 Hz） |
| 保留启动事件 | `foot_friction`、`encoder_bias`、`expand_bam_friction_fields`（确定性：固定 seed/friction；无 reset/interval 扰动，terminations/curriculum 清空） |
| 初始状态 | `env.reset(...)` 后写 HOME root pose + 14 关节 HOME（scene home keyframe） |

## 2. 控制器设计 [事实]

- **IK 稠密轨迹**：CPU 运动学以双脚锁定 HOME 平放位置/姿态求解右/左腿 10 个关节（`left/right hip_yaw, hip_roll, hip_pitch, knee, ankle`；头/颈固定 HOME），目标为 COM y 从 0 移到标称 22 mm，21 个路径节点；端点：`q10 = [-0.016, 0.331, -0.136, 0.488, 0.617, 0.006, 0.468, 0.443, 0.090, -0.355]`（顺序见 config `leg_joint_names`），末端 base roll ≈ -23.18°、COM y≈21.98 mm、双足残差约 1.0 mm。
- **外环关节跟踪**（因为 BAM 固件纯 P、`kp_fw=15` 跟踪误差大，开环会在 sag 下前倾失稳）：`cmd = q_des + Kp*(q_des-q_actual) + Ki*∫(q_des-q_actual)dt - Kd*qdot`，`Kp=2.0`、`Ki=0.5`、`Kd=0`，补偿限幅 `±0.25 rad`。
- **目标限幅/速率限制**：软限位保留 0.02 rad 后裁剪，再物理限位裁剪；目标变化率 ≤0.04 rad/control step；`sf._action_for_target` 补偿 encoder bias。
- **轨迹时序**（每 seed 一次 cycle）：init 0.5 s → transfer 2.0 s（smootherstep 0→1）→ hold 1.0 s → return 3.0 s（1→0）→ center 1.0 s；共 375 控制步（7.5 s 仿真）。原计划 2.0 s 返回在 22 mm 标称档出现过前倾/落地失败，经原型调试改为 3.0 s 并通过；该修改记录在脚本/本报告，未改正式配置。

## 3. 验收结果（3 个 seed）

| 指标 | seed 0 | seed 1 | seed 2 | 判据 | 结果 |
|---|---:|---:|---:|---|---|
| hold COM y 均值 (mm) | **24.811** | **24.640** | **24.785** | ≥24.0 mm | 通过 |
| hold COM y 最小/最大 (mm) | 24.71 / 24.90 | 24.55 / 24.73 | 24.69 / 24.87 | — | — |
| hold COM 左足 bottom-1mm 凸包 margin 均值 (mm) | **+0.280** | **+0.138** | **+0.254** | ≥0 | 通过（**刚刚进入凸包**） |
| hold margin 最小 (mm) | +0.169 | +0.041 | +0.149 | ≥ -0.5 | 通过 |
| hold COM x 均值 (mm) | -8.624 | -9.168 | -8.623 | — | — |
| hold base roll / pitch (deg) | -25.25 / +1.58 | -25.11 / +1.23 | -25.24 / +1.50 | — | — |
| hold 左/右足法向力均值 (N) | 6.043 / 1.612 | 6.026 / 1.626 | 6.041 / 1.612 | 两足均接触 | 通过（右足仍约 21% 体重） |
| 全程最小左/右足法向力 (N) | 3.21 / 1.50 | 3.23 / 1.54 | 3.23 / 1.53 | 每步均 >5% BW = 0.383 N | 通过 |
| 全程最大滑移 左/右 (mm) | 1.44 / 1.63 | 1.22 / 1.25 | 1.36 / 1.61 | ≤5 mm | 通过 |
| 全程最小软限位余量 (rad) | 0.0332 | 0.0359 | 0.0335 | ≥0.03 rad | 通过 |
| 全程最小物理限位余量 (rad) | 0.0908 | 0.0935 | 0.0911 | >0 | 通过 |
| 全程最大力矩比（对 6.5V 理论极限） | 0.173 | 0.185 | 0.176 | ≤0.30；sat99=0 | 通过 |
| 其他身体触地 / 自碰撞步数 | 0 / 0 | 0 / 0 | 0 / 0 | 0 | 通过 |
| 最大 tilt (deg) | 25.40 | 25.24 | 25.38 | ≤35° | 通过 |
| NaN/非有限步数 | 0 | 0 | 0 | 0 | 通过 |
| center 末 COM y 残余 / x 残余 (mm) | 0.032 / -1.065 | 0.022 / 0.015 | 0.062 / -0.965 | |dy|,|dx| ≤2 mm | 通过 |
| center 末 roll / pitch (deg) | +0.24 / -0.61 | +0.18 / +0.13 | +0.21 / -0.50 | ≤3° | 通过 |
| center 末双足接触力 (N) | 3.67 / 3.97 | 3.60 / 4.05 | 3.97 / 3.69 | 双足接触 | 通过 |
| **L-M0 总通过** | **True** | **True** | **True** | — | **通过** |

## 4. 结果解读与局限

1. **L-M0 目标达成**：3/3 seed 在双支撑下把 COM y 移到 24.6–24.8 mm（相对 HOME ≈0），进入了左足 bottom-1 mm 支撑凸包（margin 均值 +0.14~+0.28 mm），且全程双脚接触、无滑移/其他接触/自碰撞、无 NaN、软限位/力矩/倾角安全，并成功回到 HOME 附近（残余 ≤1.1 mm / 0.6°）。
2. **注意余量极薄**：hold 的 COM 凸包 margin 只有 **0.04–0.38 mm**，本质上是“刚好贴到左足内侧边”，与阶段 1 静力/运动学分析一致（可行域很窄）；L-M1 要真正卸载右脚还需要继续把 COM 向左移（或通过右腿内收/微调姿态），受 `left_hip_roll` 软限位（当前最小余量 0.033 rad）约束，不能靠简单加大倾斜无限推进。
3. **开环/旧 M0 控制器不可直接复用**：开环 IK 在 BAM 下垂（`kp_fw=15`）下会前倾失稳；外环关节 P/I（Kp2/Ki0.5）能近似跟踪平放双脚 IK 轨迹并把稳态误差压到毫米级。M0 旧控制器（8 关节、无积分、2s 返回）返回失败，本阶段重新设计了 10 关节 IK 轨迹 + 外环关节反馈。
4. **返回时间**：22 mm 标称目标在 2.0 s 返回时出现前倾/落地失败，3.0 s 返回稳定通过；这是阶段 2 调参结果，需在后续 gate/最终动作中继续验证更慢/更快轨迹的鲁棒性。
5. **局限**：目前只做 3 个确定性 seed、无外部扰动、无观测噪声/IMU 偏差/接触参数摄动；控制器使用仿真全机 COM 仅用于日志/评估（本 L-M0 控制器实际只用了关节 q/qdot 外环与离线 IK 轨迹，未用 COM 反馈）；未检查 full-contact 结构网格重叠；未进入单脚卸载/离地。

## 5. 复现命令

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --no-sync python ../learning/labs/golden_rooster_stage2/lm0_double_support_shift.py \
  --seed 0 --out-dir ../learning/labs/golden_rooster_stage2/runs/20261230_lm0_seed0
```

---

## 6. 下一步（等待确认后执行）

进入 **L-M1：双支撑→左脚承担大部分/全部重量，右脚卸载（法向力逐步降低，先不抬离或只极低高度）**。重点：
- 需要把 COM 进一步移向左足内部（从当前 y≈24.8 mm / 内侧边向足中心 y≈44 mm 方向推进，同时受左侧 hip_roll 软限位约束）；可能需要右腿内收（`right_hip_roll`/`right_hip_yaw` 向 +y）参与配重、或调整左腿/躯干 pitch/knee 组合；
- 用 L-M0 的 IK + 外环关节 P/I 框架逐级卸载右脚法向力，监控 COM margin、右足接触力、左足滑移、软限位余量、全接触自碰撞；
- L-M1 通过前不得进入 L-M2/L-M3，也不得启动 PPO 或真机。
