# Golden Rooster — Stage 2 Identification & GPU feasibility lab

Independent lab (does not modify L-M0 / L-M1a results or formal source/config/model).

## Files
- `bam_left_hip_roll_id.py` — BAM actuator identification for `left_hip_roll`: parameter analysis, steady-state offset sweep, direct BAM step responses, slow linear ramp, delay comparison (0,0 vs official 3,6), C4-like direct hold, torque/error law checks. Outputs `runs/20261230_bam_id/results.json` + timeseries CSVs.
- `lm1a_c4_joint_log.py` — copy of the L-M1a C4 closed-loop controller with per-step logging of `left_hip_roll` desired base target, outer-loop command target, actual q, error and motor torque. Outputs `runs/20261230_c4_joint_log/`.
- `gpu_benchmark.py` — CPU 1-env vs GPU 1/64/256/1024/2048/4096 throughput benchmark on the same stand stack. Outputs `runs/20261230_gpu_bench/results.json`.
- `BAM_IDENTIFICATION_REPORT.md` — actuator identification report.
- `GPU_BENCHMARK_REPORT.md` — GPU parallel simulation feasibility report.

## Commands
```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --no-sync python ../learning/labs/golden_rooster_stage2_identification/bam_left_hip_roll_id.py \
  --seed 0 --out-dir ../learning/labs/golden_rooster_stage2_identification/runs/20261230_bam_id
uv run --no-sync python ../learning/labs/golden_rooster_stage2_identification/gpu_benchmark.py \
  --out-dir ../learning/labs/golden_rooster_stage2_identification/runs/20261230_gpu_bench
```
