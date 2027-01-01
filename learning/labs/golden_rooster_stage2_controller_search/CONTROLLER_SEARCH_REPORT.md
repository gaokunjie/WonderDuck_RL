# Controller Improvements & Vectorized GPU Pose Search Report

Date: 2026-12-30  
Scope: L-M1a follow-up — controller comparison A/B/C/D on C4 target, vectorized 512-env GPU pose/controller search, full HOME→hold→HOME validation of top candidates. No formal source/config/model changes; L-M0/L-M1a results preserved; no thresholds relaxed; no L-M1b/c, PPO or hardware.

Scripts: `learning/labs/golden_rooster_stage2_controller_search/{lm1a_controller_variants.py, gpu_batch_search.py}`  
Runs: `.../runs/` (controller variants, GPU search generations, full validations).

---

## 1. BAM identification recap (drives controller design)

- BAM `servo_p` is pure P with `firmware_d_gain=0`, deadband 0.00307 rad, duty/rad 0.5436, torque per rad ≈ **0.54 Nm/rad** at sampled vin≈7.1 V (theoretical 0.588 at 7.7 V).
- C4 closed-loop hold needed **-0.0827 Nm** motor torque on `left_hip_roll` to balance external/contact/friction torque; pure-P law requires command–actual = `tau/K ≈ -0.153 rad`. Outer P/I supplied only -0.120 rad → residual actual error ≈ **+0.033 rad**. Steady-state sweep τ/error 0.50–0.55 (matches law); delay 0 vs 15–30 ms only changes onset by ~20 ms; no saturation/speed-limit; friction/contact stiction dominates slow/creep response.

## 2. Controller improvement comparison (C4 target, seed 0, full trajectory)

Thresholds are the fixed L-M1a checks; tracking goal discussed ~0.01 rad on `left_hip_roll`.

| Variant | Description | Hold COM margin mean (mm) | Hold `left_hip_roll` soft margin (rad) | Right share (%) | Hold qerr max (rad) | Slip max L/R (mm) | Return | Result |
|---|---|---:|---:|---:|---:|---:|---|---|
| A current IK + outer P/I (Kp2, Ki0.5, no FF) | saved C4 baseline (z_arc 8 mm, return_b 4 s) | +0.516 (min 0.366) | -0.006 | 12.58 | 0.085 | 3.01 / 4.51 | pass | fails margin & soft |
| A original C4 (z_arc5/ret3) | original L-M1a variant | +1.544 (min 1.24) | -0.003 | 11.86 | 0.085 | 1.36 / 5.02 | pass | fails soft & slip (5.02) |
| B static inverse-dynamics torque FF (all joints) | `ff_json` from C4 static ID tau/K | -2.546 | 0.021 | 13.87 | **0.034** | 1.36 / 5.02 | pass | tracking improved but COM margin/soft worse |
| C support-leg integral (Ki0.5×3, clamp0.3, leak0.5) | C4 | +1.243 (min 1.147) | 0.001 | 12.68 | ~0.08 | 3.0 / 4.46 | pass | margin passes; soft fails |
| D BAM-droop feedforward `ff_lhr=-0.153` | C4 | +0.601 | **+0.030** (whole run 0.0273) | 15.53 | lhr error≈0 | 3.16 / 5.58 | pass | soft nearly passes; margin/slip fail |
| High-Ki/max-comp experiment (Ki2×2, clamp0.5, leak0.2, max_comp0.5) | C4 | fell | — | — | — | 58 | fail | unstable; do not blindly raise gains |

Key controller findings:
- Static inverse-dynamics FF is only partially valid under the closed-chain/contact load: it reduced max joint error 0.085→0.034 rad but over-corrected roll (COM margin -2.55 mm).
- Left-hip-roll-specific BAM droop feedforward fixed `left_hip_roll` tracking (soft margin reached ~0.03 rad) but shifted the pose/COM margin down to 0.60 mm; return passed.
- Support-leg integral improved margin/soft slightly but could not eliminate the ~0.03 rad left-hip-roll residual (no saturation; max ratio 0.15); high-Ki/max-comp destabilized via windup.
- **Tracking goal ~0.01 rad on all support/leg joints is not yet achieved**; best single-run max-error reduction was 0.034 rad (static FF) with pose tradeoffs. A full-pose feedforward/observer or per-joint compensation (search/optimization) is needed rather than higher gains.

## 3. Vectorized GPU pose/controller search

### 3.1 Implementation
`gpu_batch_search.py` uses `ManagerBasedRlEnv` with **N=512 envs on cuda:0** (Warp), same stand stack; each env = one candidate (14 joint target pose + `ff_lhr`, Kp, Ki, support-Ki-scale). CPU static prefilter: left foot flat, right foot near ground, soft margins, static COM margin >0.5 mm, target right-foot xy displacement ≤10 mm. GPU hold: 80 steps (1.6 s), measure last 20; vectorized outer P/I + per-env FF; batched metrics: COM hull margin, contact force/share, soft/physical margins, torque ratio, other/self contacts, tilt, per-joint tracking error, foot slip/flatness (using body `xpos/xmat`; warp `site_xpos` returned placeholder, so corrected).

Measured per-generation timing at N=512: CPU sampling/filter ~0.6–2.3 s + GPU hold eval ~2.0–2.3 s (≈3 s per 512 candidates; ~6 generations in ~20 s). Feasible candidates found:

| Search | Constraints | Feasible at final gen | Best hold margin (mm) | Best lhr soft | Best right share |
|---|---|---:|---:|---:|---:|
| search1 (no foot slip/tilt) | original criteria | 232/512 (45.3%) | 7.06 | 0.036 | 17.7% |
| search2 (slip/flat added; body fix) | + foot flat/slip | 211/512 (41.2%) | 6.25 | 0.052 | 18.8% |
| search3 (flat left foot) | left tilt ≤1.5°, right tilt≤15°, left slip≤2, right≤5 | 139/512 (27.1%) | 3.45 | 0.041 | 10.2% |
| search4 (small right-foot displacement) | + static right-foot xy displacement ≤10 mm & flat left | 127/512 (24.8%) | 2.15 | 0.054 | 11.7% |

Top hold-screened candidates (examples): search1 cand1 margin 6.63 mm, soft 0.035, right 17.5%, lhr_err 0.0029; search2 cand0 margin 6.25 mm, soft 0.052, lhr_err 0.011; search4 cand2 margin 2.84 mm, soft 0.035, right 12.5%, lhr_err 0.010; all with torque ≤0.25, no contacts/self, tilt≤35.

### 3.2 Full trajectory validation (HOME → L-M0 stage → target → hold → return HOME)
Top GPU candidates were validated with `lm1a_controller_variants.py --target-json ... --ff-lhr ... --kp-joint ... --ki-joint ... --support-ki-scale ...` plus `--sag-a-return 1`:

| Candidate / settings | Hold margin mean/min (mm) | Hold `left_hip_roll` soft margin | Right share | Slip max L/R (mm) | Return residual y/x (mm) | Pass |
|---|---:|---:|---:|---:|---:|---|
| search1 cand1 | **-0.026 / -0.376** | 0.034 (pass) | 14.87% | 4.99 / 7.41 (fail) | -3.03 / -4.20 (fail) | NO |
| search1 cand3 | **-1.369 / -2.096** | 0.041 (pass) | 13.79% | 4.3 / 7.12 (fail) | -1.93 / -1.90 (pass) | NO |
| search3 flat_cand2 + ff=-0.16, z_arc8/ret_b4 | **+1.042 / +0.852 (pass)** | 0.048 (pass) | 22.87% | 3.44 / **7.17 (fail)** | **-2.64 / -6.08 (fail)** | NO |
| search4 small_cand2 | **-0.262 / -0.454** | 0.037 (pass) | 13.44% | 3.44 / **4.36 (pass)** | -4.39 / -6.68 (fail) | NO |

- **flat_cand2 tune1 is the closest full-trajectory result**: every hold metric passes (margin mean 1.042 mm, min 0.852; soft 0.048; right 22.9% with light contact; torque 0.187; no other/self contact; tilt pass; whole-run soft ≥0.03), failing only right-foot slip 7.17 mm (>5) and return-to-center residual (y -2.64, x -6.08 mm).
- `small_cand2` fixes slip (4.36 mm) and soft (0.037) / contacts / torque, but full-path COM margin becomes negative (-0.26 mm) and return fails.
- All L-M1a acceptance flags remain **False** (thresholds not relaxed).

### 3.3 Why GPU hold screening overestimated margin / full validation differs
- Search initializes each env at the candidate kinematic pose (left foot flat) and holds in place; full trajectory arrives from HOME through a contact/friction history, selecting a different closed-chain equilibrium branch. GPU hold metrics show e.g. margin 2.1–6.6 mm while full-path actual margin is -1.37 to +1.04 mm.
- Warp `site_xpos` in batch returned placeholder `[1,1,0]`; slip/tilt were re-measured via body `xpos/xmat` (fixed in later search). Left-foot tilt up to 1.5° still can shift COM relative the fixed HOME support hull by mm-level; the latest search enforces flat left foot and bounded right-foot displacement.
- Full trajectory requires controller tracking of ALL joints (max joint error ~0.05–0.09 rad), not just `left_hip_roll`; tracking mismatch is the main source of the hold-pose branch gap. Controller improvement across all support-leg joints and/or including the transition/return in GPU screening is required before a candidate can pass L-M1a.

## 4. Conclusions & recommended next steps
1. **L-M1a remains NOT passed** under full trajectory; no threshold relaxed.
2. Controller comparison: D (BAM-droop FF on left_hip_roll) solves the specific 0.033 rad left-hip-roll droop; B static inverse-dynamics FF reduces all-joint max error to 0.034 rad; C support integral improves margin/soft slightly; high gain/integral is unstable. Next: combine **full-pose feedforward** (per-joint torque/FF compensation, possibly GPU-search-optimized per-joint offsets or an outer observer) with the near-pass `flat_cand2` pose to achieve ≈0.01 rad tracking on support-leg joints without sacrificing COM margin.
3. GPU vectorized search is **fast and usable** (512 envs ≈3 s/generation; 1024–2048 envs scale to 35–46k env-steps/s as benchmarked). Extend it to screen with **HOME→transition→hold→return** (or two-stage: hold screen then GPU/parallel transition screen) and include flat-foot/slip/return criteria; then validate top candidates with single-env 3 seeds.
4. Do not enter L-M1b/L-M1c, PPO, or hardware until L-M1a passes.
