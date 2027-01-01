# Golden Rooster — Stage 2 traditional-control lab

**Scope:** Stage-2 traditional-control validation for the stage-1 direction: **left leg support, right leg lifted/extended backward** (final right-support direction remains a separate later task).  
**Authorization:** only new files under this directory; no changes to `wonderduck_rl/src`, task configs, models, checkpoints, or existing stage6 lab artifacts. No PPO, no hardware.

## Files
- `lm0_double_support_shift.py` — L-M0 gate: double-support leftward COM shift to the left-foot support boundary using dense CPU IK flat-foot profiles + outer joint-space P/I tracking on the BAM stand stack. Saves `config.json`, `summary.json`, `metrics.csv`, `stdout.log` per run.
- `runs/20261230_lm0_seed{0,1,2}/` — L-M0 main results (seed 0/1/2).
- `LM0_REPORT.md` — L-M0 report: config, controller, results, pass/fail, limitations, next gate.

## Default reproduction
```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --no-sync python ../learning/labs/golden_rooster_stage2/lm0_double_support_shift.py \
  --seed 0 --out-dir ../learning/labs/golden_rooster_stage2/runs/20261230_lm0_seed0
```
The script imports the stage6 isolation/measurement helpers from `../stage6_stance_left_feasibility/stance_feasibility.py` (ground profile, official BAM calibration, delay 3–6 steps, 200 Hz physics / 50 Hz control, 1 env, fixed friction 1.0).
