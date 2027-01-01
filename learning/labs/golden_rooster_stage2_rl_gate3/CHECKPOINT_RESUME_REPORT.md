# CHECKPOINT_RESUME_REPORT

日期：2026-12-30  
Gate：Gate 3（checkpoint 保存、重启进程、恢复、续训测试；**tiny 2-env 前置测试，非 64-env smoke/非正式训练**）  
测试：`tests/test_checkpoint_resume.py` + `tests/checkpoint_worker.py`；结果：`analysis/checkpoint_resume_summary.json`  
总体结果：**CHECKPOINT_RESUME_TESTS_PASS=True**

## 1. 测试目的与流程

验证 `ResidualPPOTrainer`（独立实现，rsl_rl 5.0.1 PPO）：
1. 保存 checkpoint；
2. 结束进程；
3. 新进程启动并恢复 checkpoint；
4. 恢复前后 actor deterministic 输出一致；
5. normalizer 一致；
6. optimizer 状态可恢复；
7. training iteration 正确续接（从已完成 iteration 继续下一次update）。

测试使用 2 env（非 64 env smoke）、`num_steps_per_env=4`、seed1001、actor/critic 真实 512-256-128 配置；每个阶段使用**唯一新运行目录**，不覆盖任何历史 run/checkpoint。

## 2. 保存阶段（进程 A）

- 运行目录：`runs/pretest_checkpoint_save_20261230_223618/`
- 执行 `trainer.train(2, save_interval=2, save_final=True)`，完成2次PPO更新：
  - ITER1/ITER2完成，reward≈1.9140/1.9542，无NaN/Inf，env_steps=8/iter，collect≈0.1s/iter，update≈0.05–0.09s/iter；
  - 保存 `checkpoints/model_2.pt`；SHA256：`15cc66cfc3fadeef086061704df7b97498b70eb11b3b559975f3821281a6ce51`；
  - checkpoint 包含 `actor_state_dict`（含 `obs_normalizer._mean/_var/_std/count`）、`critic_state_dict`（含normalizer）、`optimizer_state_dict`、`iter=2`、`rng_state`（python random/numpy random/torch CPU/torch CUDA）、`config`、`trainer_audit`、`env_metadata`、`infos`。
- 保存后记录固定 probe（`runs/pretest_checkpoint_probe_20261230_223618.pt`）：
  - 固定 actor obs batch（2×59，pinned on device）；
  - 保存时 actor deterministic output；
  - actor/critic normalizer mean/std/var/count；
  - optimizer state summary（lr、state param count、tensor numel、checksum、norm）；
  - 保存时 iteration=2；
  - 紧随checkpoint save之后的 RNG 下一次抽样结果（python/numpy/torch_cpu/torch_cuda）。

## 3. 新进程恢复与验证（进程 B）

新进程运行 `checkpoint_worker.py --mode load_resume`（与进程A完全分离，使用新 run_dir `runs/pretest_checkpoint_resume_20261230_223618/`），加载 checkpoint 后验证：

| 检查 | 结果 |
|---|---|
| checkpoint 文件存在 | True |
| 恢复 iteration | **2**（等于保存值2） |
| actor deterministic output 最大绝对差 | **0.0**（阈值 ≤1e-7） |
| actor normalizer mean/std/var/count 逐位一致 | True |
| critic normalizer mean/std/var/count 逐位一致 | True |
| optimizer state lr/param count/checksum/norm 一致 | True（容差内） |
| RNG state 恢复（python/numpy/torch CPU/CUDA 下一次draw完全一致） | True |
| 恢复后继续1次PPO update | iteration **3**（正确续接） |
| 新checkpoint `model_3.pt` 生成 | True，SHA256 `015ee80d3cac66f33765fa1b8fb3f929ddc54631c04246f2a2699666b47f6db6` |
| 对已存在 checkpoint 再次保存 | 抛出 `FileExistsError`，**拒绝覆盖** True |
| 历史目录/文件保留 | True（没有删除/覆盖旧 run；失败/预测试日志也保留） |

- 进程 B 中恢复1次update的日志：ITER3，env_steps=8，reward≈1.9141，load≈51.47%，无NaN/Inf，正常写出 `metrics_step.csv`/`metrics_iteration.csv`/`resources.json`/`summary.json`。
- 说明：`trainer.load_checkpoint` 使用 strict=True 加载actor/critic，optimizer=True，iteration=True；恢复RNG的CPU ByteTensor被转为CPU uint8后调用 `torch.set_rng_state`，CUDA rng states转为CPU ByteTensor列表后调用 `torch.cuda.set_rng_state_all`（修复了map_location迁移RNG tensor到GPU导致的类型错误）。
- 恢复训练环境从新episode开始（不保存物理/controller episode状态到checkpoint）；测试验证的是本阶段要求的policy/optimizer/normalizer/iteration/RNG恢复及续接，不宣称跨进程轨迹级bitwise续接。

## 4. Smoke checkpoint

唯一 64env×10iter smoke 也保存了：
- `runs/smoke_gate3_64env_10it_seed1001_20261230_223734/checkpoints/model_5.pt`（SHA `923f165195d00dd4a05d1674e27ead449fb4ce0c31a2aa88d635e7526645d7e8`）
- `.../model_10.pt`（SHA `8193ec2f99611a173bcf9e1dc72c62880d31d7c2652a010ecbacbd8f13ef2f24`）
- 未覆盖任何checkpoint；`model_10.pt` 已由独立 evaluator 在 seeds0/1/2 评估（见 `SMOKE_TEST_REPORT.md`）。

## 5. 测试命令与结果

命令（Gate3目录）：`python tests/test_checkpoint_resume.py`  
结果：**CHECKPOINT_RESUME_TESTS_PASS=True**；JSON `analysis/checkpoint_resume_summary.json`。  
子命令进程记录：
- save 输出：`analysis/checkpoint_save_20261230_223618.json`
- load_resume 输出：`analysis/checkpoint_resume_20261230_223618.json`

## 6. 文件 SHA / commit

| 文件 | SHA256 |
|---|---|
| `tests/checkpoint_worker.py` | `4144ab0980d0bd79283449686fae619d16be1dceef1594a7021b9cb8e4a25ede` |
| `tests/test_checkpoint_resume.py` | `4751bb8df904d2d3307b3a250fe8ffd45b6d0583e06cf208b8b11330ac00d21f` |
| `analysis/checkpoint_resume_summary.json` | `c022d0aaf9ba9c7116c2fbf679392bd6a5bbefbc5e9ca756f12f72a02fc84a5a` |
| `residual_trainer.py` | `b249f2f3c915e6dc025337e69b17c6d25c542f0242bb15500fec2a0faec2d53f` |

- 冻结基线 commit `dbe5707ae5b47ce327db9d3dead10b46402d0695`；Gate3 docs commit `a3f2fe8bb589c68ea531aee311787f15e7e5cc18`。
- 完整清单：`gate3_manifest.json`。

**Gate 3 checkpoint/resume 测试通过；未启动额外训练。**
