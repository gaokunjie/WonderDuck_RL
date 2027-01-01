# Stage 2 / L-M1a Report — left support + right-foot controlled unloading

Date: 2026-12-30  
Status: **L-M1a NOT accepted under the pre-defined criteria (FAIL on left_hip_roll soft-limit margin; best variant also misses COM-margin mean ≥1.0 mm). No safety threshold was relaxed.** No PPO, no hardware, no formal source/config/model changes. L-M0 directory/results untouched.

Script: `learning/labs/golden_rooster_stage2_lm1a/lm1a_unload.py`  
Representative runs: `runs/lm1a_schemeA_seed0/`, `runs/lm1a_schemeB_seed0/`, `runs/lm1a_schemeC4_seed0/`; exploratory variants in `runs/exploratory/`.

---

## 1. Physics / configuration (actual, from `config.json`) [fact]

Same verified stack as L-M0:
- 1 env; seed 0; friction = 1.0 (fixed); plane ground; stand ground-contact profile (`make_stand_config(play=True)` in-memory copy); 200 Hz physics (`dt=0.005`), 50 Hz control (`decimation=4`); `episode_length_s=1000`, terminations/curriculum cleared.
- Official BAM `wonderduck.json` SHA `dc24ebc614f8ff7572848aab0976abe4362aab098e5a7c4d75680a21c02ba58d`; effective `vin_range=(6.5, 8.2)`, `kp_fw=15.0`, `delay_min_lag=3`, `delay_max_lag=6`; kept startup events `foot_friction`, `encoder_bias`, `expand_bam_friction_fields`.
- Controller family: dense CPU kinematic IK/target joint profile + outer joint-space P/I (`Kp=2.0, Ki=0.5, Kd=0`; compensation clamp ±0.25 rad) + soft-limit reserve 0.02 rad + target rate limit 0.04 rad/step. Adds optional sagittal (ankle/hip-pitch symmetric) and lateral feedback; B_return→A_return recovery uses anchor-relative sagittal feedback.

## 2. Scheme design (A/B/C) [fact + model analysis]

- **A — increase leftward COM shift (double-support flat feet):** L-M0 IK family with nominal COM-y target 24 mm (vs 22 mm in L-M0). Both feet remain flat/contact. Expected benefit: larger COM margin; expected cost: larger left hip roll usage near soft limit.
- **B — right-leg adduction counterweight with L-M0 left/torso posture:** L-M0 left-leg joint targets kept; right-leg target adducts inward/up near ground. Static analysis: margin improves from -2.47 mm (L-M0 kinematic endpoint) to -0.28 mm, but static COM is still slightly outside left-foot hull; dynamic transition attempts also tested (direct path with z-arc 5–40 mm, waypoint vertical lift 10–25 mm, slow 8 s, lateral feedback variants).
- **C — combine B-style right-leg repositioning with torso/left-leg/head posture adjustment (C2/C3/C4/C4B/C4D/C4E/C4F explored):** constrained static optimization maximizes COM margin subject to soft margins, right-foot near-ground clearance 0–2 mm, no unintended contacts. The best dynamic candidate **C4** used a dense right-leg-foot IK transition path from L-M0 endpoint to target (with small vertical clearance arc), 3 s B-transfer, 1.5 s B-hold, 4 s B-return, A-settle and A-return with anchor-based sagittal feedback.
  - C4 target (q10 order = left_hip_yaw,left_hip_roll,left_hip_pitch,left_knee,left_ankle,right_hip_yaw,right_hip_roll,right_hip_pitch,right_knee,right_ankle):
    qL `[-0.107, 0.366, -0.212, 0.446, 0.643]`, qR `[-0.030, 0.592, 0.487, -0.015, -0.390]`, qH `[0.346, 0.115, 0.032, 0.222]` (static COM margin +2.34 mm, right foot clearance 0.65 mm, left hip roll static soft margin 0.030 rad).
  - Other variants tested: C4F lowered left hip roll target to 0.331 rad and added head yaw 0.35 rad to compensate (static margin +1.35 mm, soft min 0.045), but dynamic actual margin collapsed to ~0.055 mm and right slip 5.78 mm.

## 3. Scheme comparison results (seed 0) [experiment]

Each run uses the same criteria fixed before testing: right load <50% BW; left foot primary; right foot in light contact; hold COM margin mean ≥1.0 mm and min ≥0; all joints soft margin ≥0.03 rad (whole run) with left hip roll soft margin ≥0.03 rad in hold; max torque ratio ≤0.30; max slip ≤5 mm; no other body ground contact; no self-collision; no NaN; tilt ≤35°; no saturation; return center residual |y|,|x| ≤2 mm, |roll|,|pitch| ≤3°, both feet contact.

| Metric | L-M0 reference (seed0) | **A** (y_target 24 mm) | **B** (right-leg only) | **C4** (best combined; z_arc 8 mm, B_return 4 s) |
|---|---:|---:|---:|---:|
| Hold right foot load share (% BW) | 20.9% | **18.95%** | 100% (fallen) | **12.58%** (min 10.3) |
| Hold left/right normal force (N) | 6.05 / 1.56 | 6.205 / 1.451 | 0 / 2.07 | 6.692 / 0.963 |
| Hold COM y (mm) | 24.77 | 27.11 | -37.1 | 24.79 |
| Hold COM left-hull margin mean / min (mm) | +0.24 / +0.17 | **+2.674 / +2.634** | -157 / -158 | **+0.516 / +0.366** |
| Hold base roll / pitch (deg) | -25.22 / +1.60 | -27.70 / +0.57 | -100 / -62 | -26.80 / +0.01 |
| Hold left hip roll soft margin (rad) | +0.0339 | **-0.0074 (fail)** | +0.037 | **-0.006 (fail)** |
| Root cause | sag-assisted +0.3 mm margin | soft-limit violation | closed-chain drag/roll fall | soft overshoot ~0.033 rad above target |
| Max torque ratio (whole run, limit 0.30) | 0.173 | 0.177 | 0.304 (fail) | **0.167** |
| Max slip left/right (mm; ≤5) | 1.44 / 1.63 | 1.42 / 1.77 | 80.9 / 78.4 (fail) | **3.01 / 4.51** |
| Other body contact / self-collision | 0 / 0 | 0 / 0 | 3 / 2 (fail) | **0 / 0** |
| Max tilt (deg, ≤35) | 25.40 | 27.80 | 100.2 (fail) | **27.06** |
| NaN / sat99 | 0 / 0 | 0 / 0 | 0 / 0 | **0 / 0** |
| Return residual y / x (mm) | 0.032 / -1.065 | -0.538 / +0.145 | fall (fail) | **-1.898 / -0.095** |
| Return roll / pitch (deg) | +0.24 / -0.61 | +0.47 / +0.22 | fail | **+1.29 / -0.05** |
| Return both feet contact | yes | yes | no | **yes** |
| Soft-limit checks pass | yes (0.033) | **no** | failed early | **no** |
| **L-M1a accepted?** | n/a (L-M0) | **NO** | **NO** | **NO** |

Additional exploratory C-variants:
- **C4 original args** (z_arc 5 mm, B_return 3 s): hold margin **+1.544 mm**, right share 11.86%, soft margin -0.003, right slip 5.02 mm (just over 5.0), return y residual -1.70 mm/x -0.28 mm, all other contact/torque/tilt checks pass → only soft-margin check and slip criterion fail.
- **C4 with fixed slip** (z_arc 8 mm, B_return 4 s; saved as `lm1a_schemeC4_seed0`): slip 4.51 ≤5 passes, return passes, but hold COM margin mean 0.516 <1.0 and soft margin -0.006 fail.
- **C4E/F**: reducing left hip roll target to 0.332/0.331 with head-yaw/right-leg compensation fixed soft margin nearly (C4F hold soft 0.029, whole-run 0.0275, still slightly <0.03) but reduced COM margin to ~0.055 mm (C4F) / negative (C4E); not acceptable.
- **C2/C3** (optimized single-support-like poses): transition failed with naive path; fall; not accepted.

## 4. Failure analysis [experiment + inference]

1. **The left_hip_roll soft-limit bottleneck is structural.** In double/partial support, actual left hip roll consistently overshoots the kinematic target by ~0.033–0.036 rad (closed-chain contact + BAM pure-P compliance + 15–30 ms delay). L-M0 target 0.331 rad produced actual 0.362 rad (soft margin 0.034); C4 target 0.366 produced actual ~0.400 (soft margin -0.006). To keep actual soft margin ≥0.03 rad, the target left hip roll must be ~≤0.331 rad. But lowering the target to 0.331 removes ~1.5–2 mm of COM margin; the compensation DOFs tested (right hip roll/yaw, head roll/yaw, torso pitch) could not restore both ≥1.0 mm COM margin and ≥0.03 rad soft margin simultaneously in dynamic simulation.
2. **Scheme A alone fails the soft limit** even though it achieves margin 2.67 mm and right share 18.9% with all other checks passing (hold COM margin +2.67, torque 0.177, slip <1.8, return residual <0.6 mm). This confirms the user's warning: unloading/COM shift cannot be pushed by COM alone at the cost of soft-limit safety.
3. **Scheme B alone fails dynamically.** L-M0 posture has negative kinematic static COM margin (-2.47 mm); L-M0's actual +0.28 mm relied on closed-chain sag. Adducting the right leg without a supportive target posture pushes/rolls the trunk because the right foot remains grounded with friction (BAM compliance/sag keeps the foot in contact even when the IK path targets 10–40 mm clearance); the robot tips right in ~0.5–1 s. Pure vertical lift attempts caused the same roll/collapse.
4. **Scheme C4 is the closest**: right load 11.9–12.6% BW (between M1a and M1b thresholds, still light contact), COM margin positive (+0.52 to +1.54 mm), all contacts/slip/return/torque/tilt/NaN safety checks pass, but left_hip_roll soft margin is ~-0.005 rad (vs required ≥+0.03) and with the slip fix the COM margin mean falls to 0.52 mm (<1.0). **No threshold was relaxed to manufacture a pass.**
5. **Right-foot contact/slip**: increasing path clearance arc to 8 mm and slowing B_return to 4 s fixed right-foot slip (5.02→4.51 mm), at the cost of slightly lower hold COM margin (1.54→0.52 mm), showing the path-shape tradeoff.

## 5. Acceptance decision

**L-M1a: NOT PASSED.** Per user instruction, failure causes are recorded and thresholds were not relaxed. The right-foot load criterion (<50% BW) is achieved by A (18.95%) and C4 (12.58%) with light contact, but the conjunction of: right load + left primary support + COM margin + all-joint/left-hip-roll soft margin + torque + slip + no other contact + return — is not simultaneously satisfied.

## 6. Recommended next steps (before further L-M1a/b/c)

1. **Fix support-leg compliance / left_hip_roll overshoot** (highest leverage): add explicit support-leg gravity/torque compensation or a low-level current/feedforward term (or an inner-loop on left hip roll + ankle/knee) so actual joint tracks the target within ~0.01 rad; this would let C4 hold with target left roll ~0.35–0.36 and soft margin ≥0.03 while preserving COM margin ~1.5 mm. Also verify with CPU Monte-Carlo/BAM identification whether the overshoot is reduced by lower delay or different outer gains without destabilizing.
2. **Pose optimization with dynamic calibration**: optimize target using **simulated actual** (including sag/contact) rather than pure CPU kinematics, jointly maximize COM margin and left_hip_roll soft margin; include right-leg adduction/head compensation but keep visual yaw modest.
3. **Separate unloading force control**: once a static margin ≥1.5 mm target is reachable, add controlled right-foot force regulation (e.g., slow vertical offset/admittance on right leg) to transition through L-M1a (<50%) → L-M1b (<10%) → L-M1c (<5%) without dragging/tipping; then L-M2 low lift.
4. **Do not proceed to L-M1b or PPO** until L-M1a passes all pre-defined checks (including soft margin ≥0.03 rad, COM margin ≥1.0 mm, slip ≤5 mm, return).
