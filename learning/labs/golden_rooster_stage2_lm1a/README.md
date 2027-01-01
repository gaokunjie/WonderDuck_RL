# Golden Rooster — Stage 2 / L-M1a lab

**Gate:** L-M1a — left leg primary support, right foot load progressively reduced below 50% BW, with pre-defined stability/soft-limit/slip/contact/return criteria. Independent directory/config from L-M0 (`../golden_rooster_stage2/` untouched).

## Files
- `lm1a_unload.py` — L-M1a experiment script: scheme A (larger flat-foot COM shift), scheme B (right-leg adduction counterweight, L-M0 left posture), scheme C variants (combined posture + right-leg adduction; C2/C3/C4/C4B/C4D/C4E/C4F), dense CPU-IK right-foot path, outer joint-space P/I tracking, optional sagittal/lateral feedback, soft/physical limit clip, target rate limit, per-step metrics and acceptance checks. Same physics stack as L-M0 (1 env, fixed friction 1.0, ground contact profile, official BAM calibration SHA `dc24ebc6…`, effective `vin_range=(6.5,8.2)`, `kp_fw=15`, delay 3–6 physics steps, 200 Hz physics / 50 Hz control).
- `runs/lm1a_schemeA_seed0/`, `runs/lm1a_schemeB_seed0/`, `runs/lm1a_schemeC4_seed0/` — representative scheme A/B/C runs (`config.json`, `summary.json`, `metrics.csv`, `stdout.log`).
- `runs/exploratory/` — exploratory variant runs preserved with `summary.json`/`config.json`/`metrics.csv`.
- `LM1A_REPORT.md` — L-M1a design, scheme comparison, pass/fail evaluation and failure analysis.

## Default reproduction (example: scheme C4)
```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --no-sync python ../learning/labs/golden_rooster_stage2_lm1a/lm1a_unload.py \
  --scheme C4 --seed 0 --path-style direct --z-arc 0.008 --return-b-s 4.0 \
  --kp-lat-y 0 --kp-lat-roll 0 --kd-lat-vy 0 --sag-a-return 1 --sag-a-gain 0.5 \
  --out-dir ../learning/labs/golden_rooster_stage2_lm1a/runs/lm1a_schemeC4_seed0
```
