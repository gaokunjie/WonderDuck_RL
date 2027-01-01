# L-M1a 完整轨迹候选：三 seed 全部通过官方检查（名义条件）

日期：2026-12-30  
独立实验目录：`learning/labs/golden_rooster_stage2_fullpose_fix/`（历史实验全部保留）  
候选文件：`target_trimmed_small4_adj2.json`（期望 B 姿态）、`ff_b_trimmed_small4.json`（全姿态静态负载前馈）  
运行目录：`runs/L_adj2_small4_seed{0,1,2}/`  
所有原始阈值（右足负载<50%BW、COM margin 均值≥1.0mm/min≥0、left_hip_roll soft≥0.03rad、全流程 soft_min≥0.03rad、力矩比≤0.30、每足滑移≤5mm、返回 x/y≤2mm、roll/pitch≤3°、无其他接触/自碰撞/NaN、倾角≤35°、无饱和、物理限位）全部保留；真实 BAM 参数与接触配置未修改。

## 1. 候选如何得到

1. 起点为已有 GPU 搜索候选 `small_cand4`（`small_cand4.json`，原 hold 命中滑移余量小）；采用 center 矢状面修复 + 积分泄漏 0.5/s 的控制器 `A_leak05` 方案（`kp=1.53929, ki=0.70059, support_ki_scale=2.0254`）。
2. 运行 `leak_small4` 得到已满足约束的 BAM 平衡 B 姿态（soft_min≥0.0301、力矩 0.166、无异常接触），取其实际 14 关节均值作为期望姿态 `target_trimmed_small4.json`，并提取 10 腿部关节稳态 `cmd-act` 作为全姿态静态前馈 `ff_b_trimmed_small4.json`。该版本 `L_trimmed_small4`：margin 1.538/1.476、软限位 0.0301、B_hold 最大关节误差 0.0071 rad、返回残余 <0.2mm，仅右足滑移 5.67mm 失败。
3. 对期望姿态做接触感知重定向：固定左腿/躯干/头目标，用 MuJoCo CPU 模型（左足固定 HOME）反解右腿 5 关节，把目标右足 xy 相对 HOME 的位移缩放到原位移的 0.62（仍保持目标足朝向），同时把左髋 roll 目标降低 0.012 rad 增加软限位余量，生成 `target_trimmed_small4_adj2.json`（CPU 诊断：目标右足相对 HOME xy=(-2.00,+5.27)mm，soft 余量0.0425）。
4. 以同一 center 矢状面 + 泄漏积分 + 全姿态前馈配置对 seed 0/1/2 做完整 HOME→A→B→hold→返回→center 验证。

复现命令（单进程或最多 3 个 seed 并行，未使用 4 个）：

```bash
python controller_fullpose_fix.py --scheme C4 --seed {0|1|2} --path-style direct \
  --z-arc 0.008 --return-b-s 4.0 --kp-lat-y 0 --kp-lat-roll 0 --kd-lat-vy 0 \
  --sag-a-return 1 --sag-a-gain 0.5 --kp-joint 1.53929 --ki-joint 0.70059 \
  --support-ki-scale 2.0254 --ff-lhr 0 --center-sagittal 1 --int-leak 0.5 \
  --target-json target_trimmed_small4_adj2.json --ff-b-json ff_b_trimmed_small4.json \
  --out-dir runs/L_adj2_small4_seed{0|1|2}
```

## 2. 三 seed 结果（全部官方 checks = true）

| seed | pass | hold COM margin 均值/最小 (mm) | hold 右足负载 (%) | 全流程 soft_min (rad) | 滑移 L/R (mm) | 返回 x/y 残余 (mm) | 返回 roll/pitch (°) | 力矩比 | 其他接触/自碰撞 | 倾角 (°) | B_hold 最大关节误差 (rad) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | **True** | +2.120 / +2.028 | 16.21 | 0.0301 | 1.56 / 4.46 | +0.085 / -0.298 | 0.46 / 0.58 | 0.177 | 0 / 0 | 26.10 | 0.0097 |
| 1 | **True** | +1.599 / +1.427 | 16.51 | 0.0338 | 1.68 / 4.72 | +0.015 / -0.008 | 0.35 / 0.57 | 0.189 | 0 / 0 | 25.66 | 0.0185 |
| 2 | **True** | +2.043 / +1.956 | 16.28 | 0.0313 | 1.51 / 4.48 | +0.085 / -0.308 | 0.43 / 0.59 | 0.180 | 0 / 0 | 26.07 | 0.0100 |

补充：
- 全程右足保持轻接触（`right_contact_absent_steps=0`、`right_hover_steps_z_gt_2mm=0`、B_hold `right_cnt_min≥3`，右足 min 法向力 0.32–0.55N 出现在返回过渡，无离地）。
- 返回后双脚接触：`end_left_cnt=end_right_cnt=4`；返回残余均在 0.31mm 内，roll/pitch <0.6°。
- B_hold 左右膝误差：seed0 -0.0055/-0.0053 rad，seed1 -0.0159/+0.0029 rad，seed2 -0.0072/-0.0048 rad；最大关节误差 0.0097–0.0185 rad。
- 全流程最小软限位出现在 B_transfer 早期（left_hip_roll，des 仍为 A 段 0.3309 rad，实际因过渡略过冲到 0.362–0.366 rad，距软限位 0.0301–0.0338 rad）；B_hold 内 left_hip_roll soft 余量约 0.033–0.035 rad。
- 所有 run 无 NaN、无其他身体触地、无自碰撞、无 99% 执行器饱和、物理限位余量 >0.06 rad。

## 3. 结论与边界

- **名义条件（friction=1.0、官方 BAM vin 6.5–8.2V、delay3–6、seed 0/1/2）下，L-M1a 全部原始官方验收标准通过**：右足负载 16.2–16.5% BW（<50%）、左足主支撑、COM margin ≥1.43mm、软限位 ≥0.0301rad、力矩 ≤0.189、滑移 ≤4.72mm、无其他接触/自碰撞、安全返回 HOME（残余 ≤0.31mm）。
- 边缘余量提示：seed0 全流程软限位 0.0301 rad（阈值 0.03），seed1 右足滑移 4.72mm（阈值 5mm），余量较薄；尚未做摩擦/电压/延迟/观测噪声扰动鲁棒性测试，不应据此声称硬件可行。
- 未进入 L-M1b（右脚 <10%BW）或 L-M1c（<5%）；未启动 PPO；未连接/驱动真机；未修改任何历史 run 或放宽阈值。
