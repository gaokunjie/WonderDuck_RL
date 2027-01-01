# Stage 6 Ad-hoc Lab: Left-Support / Right-Lift Stance Feasibility

**Status:** 阶段一（动力学仿真可行性验证）— **1a 冒烟测试实现中**，尚未运行 1b/1c。
**Task convention:** 左脚支撑（唯一主要支撑脚）、右脚抬起（摆动脚）；未来右脚支撑/左脚抬起必须作为独立任务重新验证。
**Authorization scope for this directory:** only new files under this directory may be created/modified. No existing `wonderduck_rl/src`, `scripts/`, task configs, training configs, Harness, textbook, ledger, RL_Toolbox, models or checkpoints are modified.

## Files

- `stance_feasibility.py` — standalone Stage-1 experiment harness (in-memory config adaptation, kinematic initial pose helper, measurement helpers, `--smoke` 1a validation).
- `README.md` — this protocol/notes file.
- `runs/` — independent experiment outputs (created by the script; never existing logs/models).

## Physics stack used by the harness

The script takes `make_stand_config(play=True)` and deep-copies/overrides it **in memory only**:

- robot: WonderDuck ground contact profile (`get_wonderduck_contact_spec`)
- actuator: official BAM calibration (`dc24ebc6...`), `kp_fw=15`, `vin_range=(6.5, 8.2)`
- command delay: official `3–6` physics steps (15–30 ms), `delay_update_period=0`
- timing: physics `dt=0.005 s` (200 Hz), decimation `4`, control `0.02 s` (50 Hz)
- action: existing `joint_pos` action, scale `1.0`, default offset HOME
- terrain: flat plane

Smoke overrides (in-memory): 3 envs, fixed seed, `episode_length_s=1000`, terminations/curriculum cleared, reset/interval events removed, startup deterministic friction `(friction, friction)`, `nconmax>=200`, `contact_sensor_maxmatch>=128`, plus three measurement contact sensors (`smoke_left_foot_contact`, `smoke_right_foot_contact`, `smoke_other_body_ground_contact`).

## 1a smoke test

Command (from `wonderduck_rl/` or repo root; paths resolve from the script file):

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --no-sync python ../learning/labs/stage6_stance_left_feasibility/stance_feasibility.py \
  --smoke --num-envs 3 --steps 15 --seed 0
```

Smoke env roles:
- env 0: left-support / right-lift candidate initial pose (kinematic flat-support solve; candidate support hip roll 0.38 rad, right knee -0.9 rad, right hip pitch HOME+0.3 rad, right ankle HOME-0.1 rad; head HOME). Note: at 0.38 rad initial soft-limit margin is +0.016 rad; during the unpowered/untuned 0.3 s smoke the left hip roll briefly approached/exceeded the soft limit (recorded in summary; smoke does not judge balance).
- env 1: double-support HOME (tests left/right contact distinction and both-foot contact).
- env 2: rolled side-lying trigger pose with ~2 mm non-foot ground penetration (validates non-foot body-ground contact sensor triggering).

### 1a measurement findings fixed/recorded in the harness

- `ContactSensorCfg(global_frame=True)` mis-ordered force axes in this mjlab/mjwarp version; per-foot sensors use `global_frame=False` raw contact-frame force `[normal, t1, t2]` and reconstruct world force with the sensor's `normal`/`tangent` fields. CoP uses the vertical (world z) contact-force component weights and contact `pos`; reconstructed vertical force matches the existing `feet_ground_contact` netforce sensor to <1e-6 N after cache refresh.
- mjlab `Sensor.data` caches per-step data; reward/termination managers can populate a stale cache before `env.step()`'s final `sim.forward()/sense()`. The harness invalidates sensor caches before measurement so all readings are from the current post-step state.
- Whole-body COM is read from `subtree_com[root_body_id]`; whole-body COM velocity is checked against finite difference and `cvel[root].linear`. `robot.data.root_com_vel_w` is the root-body COM velocity property, not whole-body COM velocity; do not use it as the latter without correction.
- Initial state uses existing `joint_pos` action path; encoder bias is compensated explicitly (`raw = (target - offset + encoder_bias) / scale`) and verified by target error <1e-4 rad.

The smoke test validates **measurement/infrastructure**, not single-leg balance success:
- config isolation and 50 Hz / 200 Hz timing;
- official BAM actuator, calibration SHA, delay 3–6;
- per-foot contact sensors, contact points/normals/forces and CoP calculation;
- whole-body COM position/velocity readout cross-check;
- `actuator_force`, `qfrc_actuator`, model force limits and saturation counters;
- right-foot geometric clearance and non-foot body contact detection;
- initial joint limits, self-collision, encoder-bias compensation and action target accuracy.

Outputs go only to `runs/<timestamp>_smoke/` (`smoke_summary.json`, `smoke_metrics.csv`).

## 1b small trial (authorized: implementation + small trial only; full grid NOT authorized)

Fixed trial configuration (recorded in `trial_summary.json`):
- left-foot support, right-foot swing; ground contact profile (`get_wonderduck_contact_spec`), flat plane, `friction=1.0`;
- official BAM calibration (`dc24ebc6...`), `delay_min/max=3/6` physics steps, `kp_fw=15`, `vin_range=(6.5,8.2)`;
- 200 Hz physics / 50 Hz control; no random perturbations; fixed seed; `encoder_bias` startup event kept and compensated;
- two screened candidates (`--candidates 0,22` nominal tilt targets) × controllers `c0,c1` = 4 envs; 150 control steps (3.0 s).

Candidate parameterization & screening:
- Fixed natural right-swing target (right knee `-0.9 rad`, hip pitch `HOME+0.3`, ankle `HOME-0.1`, head HOME); left support leg HOME except `left_hip_roll` shifted so the flat-support kinematic solve yields approximately the requested torso tilt (actual measured base roll/pitch/tilt is recorded, not assumed from the joint angle).
- Screening (`--screen-tilts`, default `0,4,10,15,20,22,24,26,28,30`, `--min-soft-margin 0.05 rad`, `--min-swing-clearance 0.02 m`) checks initial physical/soft margins, self-collision, support-foot flatness/site error, and swing-foot clearance. Unavailable candidates are recorded and not run.
- Soft-limit safety is monitored during rollout (min soft margin, excursion steps); candidates near/over soft limits are marked. Initial `0.38 rad` from 1a is NOT used as a default.

Controllers:
- **C0**: constant joint target from initial pose through `joint_pos` action path; no feedback, no extra correction/rate limit.
- **C1**: scripted full-state feedback using measured base roll/pitch (wrapped errors vs target), base body-frame angular velocity x/y, whole-body COM xy from `subtree_com` (target = initial COM xy), and whole-body COM xy velocity (FD of `subtree_com`). Only support `left_hip_roll` and `left_ankle` targets are adjusted:
  - `d_hip_roll = kp_roll*roll_err + kd_roll*ω_x + kp_com_y*com_y_err - kd_com_y*com_vy`
  - `d_ankle = kp_pitch*pitch_err + kd_pitch*ω_y - kp_com_x*com_x_err + kd_com_x*com_vx`
  - Defaults: `kp_roll=0.8, kd_roll=0.15, kp_pitch=0.5, kd_pitch=0.10, kp_com_x=0.10, kd_com_x=0.02, kp_com_y=0.30, kd_com_y=0.06`; correction clamp ±0.20 rad; final target clamped to soft limits minus 0.01 rad margin; target rate limit 0.05 rad per 20 ms control step; clip/rate-limit hits counted per step.
  - Controller inputs/outputs/errors/flags are recorded per step in `trial_metrics.csv` and `trial_summary.json`.

Measurement definitions:
- **Whole-body COM position**: `sim.data.subtree_com[:, root_body_id]` (validated vs mass-weighted `xipos` to ~2e-8 m).
- **Whole-body COM velocity (primary)**: time difference `(subtree_com[t] - subtree_com[t-1]) / 0.02 s` at 50 Hz, unit m/s. **Cross-check**: `sim.data.cvel[root_body_id].linear` (instantaneous whole-body COM velocity, m/s) recorded each step. `robot.data.root_com_vel_w` is the root-body COM velocity property, NOT used as whole-body COM velocity. In the first small trial the FD-vs-cvel difference reached ~0.07–0.38 m/s during impacts/falls (smaller in stable phases); both columns are preserved.
- **Contact force/CoP**: raw per-contact sensor force `[normal,t1,t2]` (`global_frame=False`) reconstructed with `normal`/`tangent`; vertical world-z force weights contact `pos` for CoP; cross-checked against `feet_ground_contact` netforce to <1e-6 N. Invalid/no-contact -> CoP NaN, not fabricated.
- **Right foot clearance**: min world-z of right foot collision + upper-foot collision mesh; **support slip**: left_foot site horizontal displacement from initial + FD site velocity; **other-body contact**: non-foot ground geom sensor; **self-collision**: existing sensor; **saturation**: `|actuator_force| / limit` (`sat95`, `sat99`).
- **Provisional failure/hold criteria for trial diagnosis**: first step with NaN, support contact lost (left contact count 0 or left normal force < 5% body weight), right-foot contact, right clearance <0.02 m, other-body ground contact, self-collision, physical joint limit, soft-limit excursion, or tilt >70°. These are provisional instrument/trial diagnostics, NOT final skill acceptance standards. `balance_success` is explicitly `not_evaluated_in_1b_small_trial`; distinguish measurement_valid / controller_running / balance_success.

Command:

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python \
  ../learning/labs/stage6_stance_left_feasibility/stance_feasibility.py \
  --trial --candidates 0,22 --screen-tilts 0,4,10,15,20,22,24,26,28,30 \
  --steps 150 --seed 0 --friction 1.0
```

Latest small trial output: `runs/20261229_184515_trial/` (`trial_summary.json`, `trial_metrics.csv`, isolated `MUJOCO_LOG.TXT`). Earlier trial `runs/20261229_184412_trial/` is retained as first-run history.

## 1b-R diagnosis / controller revision / small validation

Authorized scope: failure diagnosis from historical 1b data (no rerun), C1 review + single-joint perturbation probe, new coordinated candidate pose screening, and small single-factor validation. Historical runs are preserved.

### Diagnostic commands (new modes)

```bash
# Sequential same-env single-joint perturbation probe (baseline repeatability checked)
cd /home/kelly/WonderDuck_RL/wonderduck_rl
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python \
  ../learning/labs/stage6_stance_left_feasibility/stance_feasibility.py \
  --probe --probe-delta 0.02 --steps 15 --seed 0 --friction 1.0

# Small single-factor validation: old C22 C0 vs new coordinated C22 C0 vs new C1 v1/v2
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python \
  ../learning/labs/stage6_stance_left_feasibility/stance_feasibility.py \
  --validation --steps 150 --seed 0 --friction 1.0
```

### New coordinated candidate

`NEW_COORD_C22_TARGET` in the script (derived from CPU kinematic search under natural joint bounds, soft margin >= 0.06 rad, no self-collision, clearance > 0.02 m, tilt cap 22 deg):
- target joints: `left_hip_yaw -0.22, left_hip_roll 0.3101, left_hip_pitch -0.3596, left_knee 0.0, left_ankle 0.3456, neck_pitch 0.5245, head_pitch -0.05, head_yaw 0.55, head_roll 0.18, right_hip_yaw -0.30, right_hip_roll 0.50, right_hip_pitch 0.95, right_knee -0.35, right_ankle -0.80`
- actual measured initial tilt 22.0004 deg (roll -21.668, pitch -3.903, yaw -11.146), COM [-0.015007, 0.026683, 0.140029] m;
- conservative bottom-1mm support-hull COM margin **+2.48 mm** (old natural C22: -4.40 mm); bottom-2mm +3.91 mm; full hull +6.60 mm;
- initial min soft margin 0.0861 rad (`left_hip_roll`), min physical margin 0.1167 rad (`head_roll`), self contacts 0, right clearance 26.13 mm (lower than old 56.60 mm);
- **dynamic result**: under C0 the coordinated pose fell faster (hold 0.04 s, self-collision 9 steps, fall) than old C22 C0, despite better static COM margin; C1 v2 smoothed control and removed soft-clip hits but did not stabilize it. Not a validated skill pose.

### C1 versions

- `c1_v1` = original `C1_DEFAULTS`: kp_roll 0.8, kd_roll 0.15, kp_pitch 0.5, kd_pitch 0.10, kp_com_x 0.10, kd_com_x 0.02, kp_com_y 0.30, kd_com_y 0.06, correction clamp 0.20 rad, soft clip margin 0.01 rad, rate limit 0.05 rad/step, no velocity filter.
- `c1_v2` = same controlled DOFs (left_hip_roll, left_ankle) and feedback terms; lower derivative gains (kd_roll 0.03, kd_pitch 0.02), angular-velocity low-pass filter alpha=0.5, correction clamp 0.05 rad, soft clip margin 0.03 rad, rate limit 0.02 rad/step. v1 results are preserved as baseline; version distinction is recorded in `validation_summary.json`.

### Probe / validation findings (details in run dirs)

- Sequential same-env probe baseline repeatability: max abs diff 0.0 (com/joint_pos/ang_vel). Actual response latency: ~3–4 control steps (0.06–0.08 s) for a 0.02 rad single-joint target step, including official 3–6 physics-step command delay.
- Measured sensitivity (approx, step 5–8 after step): `left_hip_roll` + -> roll negative (roll sensitivity ~-0.37 to -0.67 rad/rad); `left_ankle` + -> pitch negative (~-0.22 to -0.81 rad/rad) and COM x negative; `left_hip_pitch` + -> pitch negative (~-0.50 to -0.86) and COM x negative; `left_knee` + -> pitch positive (~+0.28 to +1.59) and COM x positive. Signs match kinematic expectations for roll/pitch/COM-x; COM-y/hip_roll dynamic sensitivity was small/noisy and not confirmed in the 0.3 s probe (do not rely on it without further validation).
- C1 v1 diagnostic: initial angular-velocity transient (e.g., `ω_y ≈ -1.25 rad/s` at step 1) dominated early ankle/hip derivative terms; correction clamp saturated frequently; soft-limit clipping drove `left_hip_roll` target to 0.386 rad and target/actual soft margin went negative; COM feedback terms were much smaller than attitude terms. C1 v2 reduced initial correction spikes and had 0 soft-clip hits in validation (soft excursion steps 19 vs v1 32), but neither stabilized the pose.

### 1b-R output directories

- `runs/20261229_190050_probe/` — initial parallel probe attempt; candidate had tiny self-contact after rounding, correctly rejected by screening (not run).
- `runs/20261229_190212_probe/` — parallel-env probe (cross-env delay noise); retained as history.
- `runs/20261229_190259_probe_seq/` — sequential same-env probe (validated repeatability).
- `runs/20261229_190410_validation/` — small single-factor validation (old vs new pose, C1 v1/v2).
- Earlier 1a/1b run directories preserved unchanged.

## Planned (not yet authorized/run)

- **1b full grid**: only after review/approval of the small trial; improve C1/candidate design first if needed.
- **1c**: perturbation / friction / delay robustness sweep (only after 1b review).
- **Stage 2**: small-scale RL learnability experiment (only after Stage 1 positive result and explicit authorization).
- **Stage 3**: formal RL training (separate budget/checkpoint/eval approval).

## Key cautions

- C1 scripted full-state controller is only a physical/actuator feasibility upper-bound test; it does **not** imply the 61-D Actor observation can learn the skill or that a real robot can use this controller.
- CoP is reported only when contact data is valid/complete; sensor overflow or missing contact point data must be reported as invalid measurement.
- Do not treat a single deterministic success as robustness proof; do not equate training reward with skill success.
- No training, no real-robot control, no service changes, no overwriting official models/checkpoints.
