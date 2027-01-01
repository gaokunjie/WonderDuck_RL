# Golden Rooster — Stage 2 controller comparison & GPU pose search lab

Independent lab (L-M0/L-M1a results preserved untouched; formal source/config/models untouched).

## Files
- `lm1a_controller_variants.py` — copy of the L-M1a controller with selectable feedforward (`--ff-lhr`, `--ff-json`), support-leg integral scaling (`--support-ki-scale`), integral clamp/leak, `--max-comp`, `--reset-int-hold`, and `--target-json` to validate arbitrary 14-joint target poses.
- `gpu_batch_search.py` — vectorized 512-env GPU (Warp) hold screening + evolution: CPU static prefilter (left foot flat, right near ground, soft margins, target right-foot displacement bounded), vectorized outer joint P/I + per-env `ff_lhr`/kp/ki/support scale, batched metric extraction (COM support-hull margin, contact sensors, soft limits, torque ratio, foot slip/flatness via body xpos/xmat, tilt, tracking error), evolutionary mutation of top candidates.
- `candidates/` — exported candidate poses/controllers from searches.
- `runs/` — all controller comparison runs, GPU searches, and full-trajectory validations.
- `CONTROLLER_SEARCH_REPORT.md` — controller comparison, GPU search results, full-validation outcomes and next steps.
