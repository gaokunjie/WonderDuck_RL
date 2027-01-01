# ZERO_RESIDUAL_REGRESSION_REPORT

日期：2026-12-30  
Gate：Gate 2（加入 residual action 注入后的 zero-residual regression；**未启动 PPO/训练/真机；未修改 Gate1 冻结结果/阈值**）  
测试：`tests/test_zero_residual_regression.py`；结果：`analysis/zero_residual_regression_summary.json`

## 1. 结论

**Gate 2 zero-residual regression PASS。**

对固定 eval seeds **0/1/2**，用 Gate2 `ResidualAdj6BatchController` 在每一步显式传入 `residual_raw_action = zeros((1,14))`，运行完整 **780 控制步**（官方 stand/BAM 环境，200Hz物理/50Hz控制，HOME起始，seed对应），与 Gate1 原始冻结 adj6 trace（只读，未修改）逐步比较：

- `raw_action` 最大误差 **0.0 rad**；
- `target_final / q_after_safety_clip` 最大误差 **0.0 rad**；
- `applied / q_des_final` 最大误差 **0.0 rad**；
- `q_des_base`、`int_pre`、`int_err`、`comp_preclip`、`comp_clipped`、`obs_off`、`load_est`、`sag_app`、`lat_app`、`sag_prev`、`lat_prev`、`anchor`、`ar_anchor`：全部最大误差 **0.0**；
- 物理/接触：`left_fn/right_fn`、`com`、`rpy_deg`、`joint_pos`、`joint_vel`、`root_pos`、`root_quat`、`soft_min`、`phys_min`、`actuator_max_ratio`、左右足 site pos，以及 phase/step_idx：全部最大误差 **0.0**；
- 目标生成误差要求 `<= 1e-5 rad`：实际为 **0.0**，RMS 全部 **0.0**；
- Gate2 evaluator 计算的原始 **21 checks 全部为 true，且与冻结 `summary.json` 的 checks 字典逐项完全一致**（`checks_exact_match=True`）；
- Gate1 冻结基线、`controller_batch.py`、Gate1 测试与报告 SHA 前后验证完全未变（见 `analysis/gate1_sha_verification.json` 与 `gate2_manifest.json`）。

## 2. 方法与隔离

- 与 Gate1 相同，每个 seed 在**独立新子进程**中运行（避免同一进程顺序创建多个 MuJoCo Warp env context 的极小数值漂移；单 GPU 进程顺序执行）。参照 trace 为 Gate1 的 `runs/original_seed{0,1,2}/trace.pkl`（只读）。
- 每一步都显式走 residual 路径：`residual_raw_action = torch.zeros((1,14))`（不是 `None`），经过 `clamp→0.01Δq→q_after_residual` 后由冻结 clip/rate limiter/encoder-bias 逆映射执行；同时另一项测试确认 `None` 与显式 zero 输出 `max_abs=0.0`。
- 不使用只看最终状态/均值/最终 checks 的简化比较；逐步误差、最大误差、RMS、最大误差步号均记录在 JSON（误差全0时发生步为第1步；非零项无）。
- 未修改原始 21 checks、阈值、物理/BAM/接触配置；未修改 Gate1 目录任何文件。

## 3. 逐 seed 结果

| 项目 | seed0 | seed1 | seed2 |
|---|---:|---:|---:|
| steps | 780 | 780 | 780 |
| `raw_action` max / RMS (rad) | **0.0 / 0.0** | **0.0 / 0.0** | **0.0 / 0.0** |
| `target_final` max / RMS | **0.0 / 0.0** | **0.0 / 0.0** | **0.0 / 0.0** |
| `applied` max / RMS | **0.0 / 0.0** | **0.0 / 0.0** | **0.0 / 0.0** |
| `q_des_base` / `int_pre` / `int_err` / `comp` | **0.0** | **0.0** | **0.0** |
| `sag/lat` / `anchor/ar_anchor` / `obs/load_est` | **0.0** | **0.0** | **0.0** |
| 物理/接触/phase 最大误差 | **0.0** | **0.0** | **0.0** |
| 原始 21 checks 全 true | **True** | **True** | **True** |
| Gate2 evaluator 21 checks 全 true | **True** | **True** | **True** |
| 与冻结 checks 字典一致 | **True** | **True** | **True** |

### L-M1b 正式指标（Gate2 evaluator 输出；正式 `right_load_BW_pct`）

| 指标 | seed0 | seed1 | seed2 |
|---|---:|---:|---:|
| B_hold `right_load_BW` mean | 20.3378 | 19.3874 | 20.7644 |
| 单步峰值 | 28.8691 | 23.5980 | 31.8522 |
| 峰值步 | 349 | 333 | 362 |
| 10步完整滚动峰值 | 23.2657 | 21.1439 | 25.0449 |
| `steps_gt15` | 75 | 75 | 75 |
| steps_gt10 / gt12 / gt20（参考） | 75 / 75 / 25 | 75 / 75 / 7 | 75 / 75 / 28 |

（以上为未卸载的冻结 adj6 基线回归值，全部符合 Gate1 既有 L-M1b 指标；此处右足保持轻接触，不是真正单脚支撑。完整含 min/median/p95/feet-share 辅助/contact loss/hover/reimpact/COM/slip/soft/torque/return 指标保存在 `analysis/zero_residual_regression_summary.json` 的每 seed `lm1b_metrics` 中。）

## 4. 接口一致性与回归结论

- 残差接口未改变原控制器内部逻辑：`ResidualAdj6BatchController` 在零残差时输出与 Gate1/原始冻结 trace 相同；所有 14 维 raw/target/applied 与内部状态以及物理轨迹均逐控制步一致。
- 独立 `tests/test_residual_interface.py` 进一步证明：残差只影响 `q_after_residual` 及后续冻结 clip/rate-limiter/最终目标/raw action/rate_limiter_triggered，不影响 phase/sA/sB/anchor/ar_anchor/int_err/comp/sag/lat/q_des_base/q_base_pre。
- 回归失败条件（任一 seed raw/target/applied >1e-5、内部状态/物理差异、21 checks false 或不一致）均未触发；未使用任何阈值放宽。

## 5. 测试命令与文件 SHA

命令（在 `golden_rooster_stage2_rl_gate2/`）：`python tests/test_zero_residual_regression.py --seeds 0 1 2`
结果：**ZERO_RESIDUAL_REGRESSION_PASS=True**；每 seed `GATE2_ZERO seed=0/1/2 pass=True raw_max=0 target_max=0 checks=True match=True`。

| 文件 | SHA256 |
|---|---|
| `residual_controller.py` | `fb3edfc30b741a010f939dc4c97010644e5911f5526eb3b551e2e1620a0aa4b5` |
| `tests/test_zero_residual_regression.py` | `7622a0a1f1a896a0066d78fba8b6ea0fa665fff3697ee8f3f7997d2fc996cb31` |
| `analysis/zero_residual_regression_summary.json` | `9201dfc911c668b83eebf6ccdf3f37dc7d2622fa8d0b97be0ca0de251fd13e62` |
| Gate1 `controller_batch.py`（未改） | `ce25aaabd5f9c02d5a64c0af3998235382a604b816a794e6a221e70a018fa7ef` |

- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate1 docs commit `1fcdb6a0edd1d2ebb74d514b85bfa6c4429c0c0a`；Gate2 docs commit `45da33c7b7395bc866ed80260bf564180936afa6`。
- 完整 SHA 清单：`gate2_manifest.json`。

**Gate 2 zero-residual regression 通过；本阶段停止，不启动 PPO/训练。**
