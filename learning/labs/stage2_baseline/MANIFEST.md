# 阶段 2 基线备份清单（2026-12-28）

> 目的：在后续任何训练、导出或源码修改前，保留官方原始压缩包、出厂模型与推荐初始 checkpoint 的可校验基线。
> 证据来源：`[本机实测]`，命令在 `/home/kelly/WonderDuck_RL` 与 `/home/kelly/WonderDuck_RL/wonderduck_rl` 执行。

## 1. 归档备份文件（本目录）

| 备份文件 | 大小 | SHA-256 | 原始位置 |
|---|---:|---|---|
| `wonderduck_rl_original_package.zip` | 119 MiB | `b6fd5897f5fda3ecc7032f8bfc0d996745346a0bee9ee81b1b94741b4517eba8` | `2 软件工具/5 模型训练工程包/wonderduck_rl.zip` |
| `wonderduck_rl-main_source.zip` | 77 MiB | `8cdf4785447975d318a865e80b3bf4d98d04663c58b7a85565fe7202002a2231` | `3 源码资料/wonderduck_rl-main.zip` |
| `wonderduck-main_runtime_source.zip` | 2.8 MiB | `42bc961c5ab5c05580925dfce53a50b00599449b0be2f7dac15aac7c1d640818` | `3 源码资料/wonderduck-main.zip` |

## 2. 完整性核验结果

- `unzip -tq` 检查 `wonderduck_rl.zip`：`No errors detected in compressed data`，退出码 0。
- 压缩包内普通文件数：484（目录条目另计）；工作区解压目录 `wonderduck_rl/` 中 484 个原始文件全部存在，且 SHA-256 与压缩包内对应条目一致（0 缺失、0 不一致）。
- 说明：阶段 1 短跑新增的 `logs/rsl_rl/wonderduck_velocity/2026-12-28_21-58-46_velocity/`、`.venv/`、`.pytest_cache/`、`scripts/__pycache__/`、`MUJOCO_LOG.TXT` 属于解压后新增内容，不在原始 484 个文件中。

## 3. 出厂 6 个 ONNX 模型（`wonderduck_rl/model/`）

| 文件 | 字节数 | SHA-256 | 与压缩包内条目一致 |
|---|---:|---|---|
| `ball_kick_left.onnx` | 812314 | `579986157a07a17bec70f16a66386eaff99327b414429856654ae235976f9e96` | 是 |
| `ball_kick_right.onnx` | 812315 | `df3eb877fd38834220261d5b3072eb9dfc88978565f3e4e5b4bb291437cd5b9b` | 是 |
| `model.onnx` | 795716 | `ea4a2f88f19fb55e56b06a08b01b835a6fd42be3248df81b789613113ed5e079` | 是 |
| `sitstand.onnx` | 795728 | `e09d14d97ecd94189c59c59165b933713d3ff120a92846d570102b8ffd286340` | 是 |
| `standing.onnx` | 795220 | `7441a40d123d6f5fa35dfa3046c38483b01e3d697e00bff618f5d071a4895bfa` | 是 |
| `velocity.onnx` | 795607 | `b3e3d59a9579456fe61fbe27502dcaec1354c4105f7d3d97a4eae7bf691aa9f4` | 是 |

## 4. 推荐初始 checkpoint 基线

目录：`wonderduck_rl/logs/rsl_rl/wonderduck_velocity/2026-11-25_18-12-48_walk_v1_resume_shot/`（5 个文件）

| 文件 | SHA-256 |
|---|---|
| `model_1000.pt` | `1e5d50504eab888928fdf5cd21793e25398fedb9f1f3290244b0394a703e1e91` |
| `2026-11-25_18-12-48_walk_v1_resume_shot.onnx` | `9ef57901a6a091c12b401bfcf5bf80fa27b203c5184336e7435cc5cce773762c` |
| `events.out.tfevents.1795601583.Horizon.77336.0` | `fd01c7cba0cc30a8a69303c56f57f2368de3ad4dca09766e283aba3c4403f3b` |
| `params/agent.yaml` | `212807e9b158216ecaf88acb9de6d2ccd921d8708ad19a212521f28e7ad71d59` |
| `params/env.yaml` | `da4b6e030bbe20260056258b9a1e5c24e3cc94353109fe4e2ffed9883a86f5e7` |

## 5. 恢复方法（只在需要时由导师确认后执行）

```bash
# 恢复整个训练工程（会覆盖同名文件，先确认目标目录）
cd /home/kelly/WonderDuck_RL
mkdir -p restore_tmp && unzip learning/labs/stage2_baseline/wonderduck_rl_original_package.zip -d restore_tmp
cp -a restore_tmp/wonderduck_rl/. wonderduck_rl/
rm -rf restore_tmp
```

注意：上面第一条恢复命令不会删除 `logs/` 中新增的 run（unzip 只覆盖/补充文件），但会覆盖原始同名文件。恢复前请先说明原因并取得学习者确认。
