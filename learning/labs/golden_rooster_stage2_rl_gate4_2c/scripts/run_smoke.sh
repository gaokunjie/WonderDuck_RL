#!/usr/bin/env bash
# Gate 4.2C automated 5-iteration PPO smoke runner.
# Creates a unique run directory (never overwrites), checks frozen assets,
# runs preflight -> training -> restore check -> independent eval -> report ->
# final frozen SHA check. No automatic continuation beyond the 5-iter smoke.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GATE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO="${REPO_DIR:-/home/kelly/WonderDuck_RL/wonderduck_rl}"
PY="${PYTHON_BIN:-$REPO/.venv/bin/python}"
CONFIG="${SMOKE_CONFIG:-$GATE_DIR/smoke_config.yaml}"
cd "$GATE_DIR"

echo "== Gate 4.2C run_smoke =="
echo "working_dir=$(pwd) script_dir=$SCRIPT_DIR gate_dir=$GATE_DIR repo=$REPO python=$PY config=$CONFIG"
[ -x "$PY" ] || { echo "FATAL: python not executable: $PY"; exit 10; }
[ -f "$GATE_DIR/gate42c_preflight.py" ] || { echo "FATAL: missing preflight script"; exit 11; }
[ -f "$CONFIG" ] || { echo "FATAL: missing config $CONFIG"; exit 12; }
# Refuse to overwrite already-generated stage deliverables (unique delivery guard).
for f in GATE42C_SMOKE_REPORT.md GATE42C_EVALUATION_REPORT.md GATE42C_RISK_REGISTER.md GATE42C_TRAINING_METRICS.csv GATE42C_REWARD_COMPONENTS.csv gate42c_manifest.json; do
  if [ -e "$GATE_DIR/$f" ]; then
    echo "FATAL: refusing to overwrite existing stage deliverable $GATE_DIR/$f"
    exit 13
  fi
done
# Auto frozen-asset check BEFORE any run.
"$PY" gate42c_evidence.py --check-only > "$GATE_DIR/analysis/gate42c_evidence_precheck.log" 2>&1
PRECHECK_RC=$?
if [ $PRECHECK_RC -ne 0 ]; then
  echo "FATAL: frozen asset precheck failed (rc=$PRECHECK_RC); see analysis/gate42c_evidence_precheck.log"
  exit 14
fi
# Unique run dir; never overwrite.
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_ID="smoke_gate42c_64env_5it_seed2001_${STAMP}"
RUN_DIR="$GATE_DIR/runs/$RUN_ID"
n=1
while [ -e "$RUN_DIR" ]; do
  n=$((n+1)); RUN_DIR="$GATE_DIR/runs/${RUN_ID}_${n}"
done
mkdir "$RUN_DIR" || { echo "FATAL: could not create unique run dir $RUN_DIR"; exit 15; }
RUN_ID="$(basename "$RUN_DIR")"
echo "run_id=$RUN_ID run_dir=$RUN_DIR"
# Record full launch command/config/git/deps metadata.
{
  echo "run_id=$RUN_ID"
  echo "run_dir=$RUN_DIR"
  echo "started_at=$(date -Iseconds)"
  echo "script=$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
  echo "config=$CONFIG"
  echo "command=$0 $*"
  echo "repo=$REPO"
  echo "git_branch=$(git -C "$REPO" branch --show-current 2>&1)"
  echo "git_commit=$(git -C "$REPO" rev-parse HEAD 2>&1)"
  echo "python=$PY"
} > "$RUN_DIR/launch_command.txt"
cp "$CONFIG" "$RUN_DIR/smoke_config.yaml"
"$PY" - "$RUN_DIR" <<'PY'
import json,sys,platform,importlib.metadata as md,torch,numpy
from pathlib import Path
out={"python":sys.version,"platform":platform.platform(),"torch":torch.__version__,"numpy":numpy.__version__,
     "rsl_rl_lib":md.version("rsl-rl-lib"),"mujoco":md.version("mujoco"),"mujoco_warp":md.version("mujoco-warp"),
     "warp_lang":md.version("warp-lang"),"better_actuator_models":md.version("better-actuator-models")}
Path(sys.argv[1],"environment_versions.json").write_text(json.dumps(out,indent=2))
PY
# Snapshot frozen evidence before training.
"$PY" gate42c_evidence.py --out "$RUN_DIR/evidence_before.json" > "$RUN_DIR/evidence_before_stdout.log" 2>&1
cp "$RUN_DIR/evidence_before.json" "$GATE_DIR/analysis/gate42c_evidence_before.json" 2>/dev/null || true

# 1) Preflight checks (no PPO update).
"$PY" gate42c_preflight.py --config "$CONFIG" --run-dir "$RUN_DIR" > "$RUN_DIR/preflight_stdout.log" 2> "$RUN_DIR/preflight_stderr.log"
PREFLIGHT_RC=$?
echo "preflight_rc=$PREFLIGHT_RC" | tee "$RUN_DIR/preflight_exit_code.txt"
if [ $PREFLIGHT_RC -ne 0 ]; then
  echo "PREFLIGHT FAILED rc=$PREFLIGHT_RC; skip training"
  echo "skipped_preflight_failed" > "$RUN_DIR/train_exit_code.txt"
  "$PY" gate42c_report.py --run-dir "$RUN_DIR" --gate-dir "$GATE_DIR" > "$RUN_DIR/report_stdout.log" 2>&1 || true
  "$PY" gate42c_evidence.py --check-only > "$RUN_DIR/evidence_final_check.log" 2>&1 || true
  exit 20
fi

# 2) Real 5-iteration PPO smoke training (only authorized optimizer updates).
"$PY" gate42c_train.py --config "$CONFIG" --run-dir "$RUN_DIR" > "$RUN_DIR/train_stdout.log" 2> "$RUN_DIR/train_stderr.log"
TRAIN_RC=$?
echo "$TRAIN_RC" > "$RUN_DIR/train_exit_code.txt"
echo "train_rc=$TRAIN_RC"
TAIL_OUT="$(tail -n 8 "$RUN_DIR/train_stdout.log" 2>/dev/null || true)"
[ -n "$TAIL_OUT" ] && echo "$TAIL_OUT"

# 3) Restore + independent evaluation only if training completed rc=0.
RESTORE_RC=99; EVAL_RC=99
if [ $TRAIN_RC -eq 0 ]; then
  CKPT="$RUN_DIR/checkpoints/model_5.pt"
  if [ -f "$CKPT" ]; then
    "$PY" gate42c_restore_check.py --checkpoint "$CKPT" --out "$RUN_DIR/restore_check.json" > "$RUN_DIR/restore_stdout.log" 2> "$RUN_DIR/restore_stderr.log"
    RESTORE_RC=$?
  else
    echo "missing model_5.pt" > "$RUN_DIR/restore_stdout.log"; RESTORE_RC=97
  fi
  echo "$RESTORE_RC" > "$RUN_DIR/restore_exit_code.txt"
  "$PY" eval_gate42c.py --checkpoint "$CKPT" --out-dir "$RUN_DIR/eval" --device cuda:0 --train-seed 2001 --eval-seeds 0 1 2 > "$RUN_DIR/eval_stdout.log" 2> "$RUN_DIR/eval_stderr.log"
  EVAL_RC=$?
  echo "$EVAL_RC" > "$RUN_DIR/eval_exit_code.txt"
  echo "restore_rc=$RESTORE_RC eval_rc=$EVAL_RC"
else
  echo "skipped_training_failed_rc_${TRAIN_RC}" > "$RUN_DIR/eval_exit_code.txt"
  echo "skipped_training_failed_rc_${TRAIN_RC}" > "$RUN_DIR/restore_exit_code.txt"
fi
# Evidence snapshot after train/eval.
"$PY" gate42c_evidence.py --out "$RUN_DIR/evidence_after.json" > "$RUN_DIR/evidence_after_stdout.log" 2>&1
EVID_AFTER_RC=$?
cp "$RUN_DIR/evidence_after.json" "$GATE_DIR/analysis/gate42c_evidence_after.json" 2>/dev/null || true
# 4) Generate automated Markdown reports + deliverable CSVs.
"$PY" gate42c_report.py --run-dir "$RUN_DIR" --gate-dir "$GATE_DIR" > "$RUN_DIR/report_stdout.log" 2> "$RUN_DIR/report_stderr.log"
REPORT_RC=$?
echo "report_rc=$REPORT_RC"
# 5) Final frozen SHA check.
"$PY" gate42c_evidence.py --check-only > "$RUN_DIR/evidence_final_check.log" 2>&1
FINAL_RC=$?
echo "final_frozen_check_rc=$FINAL_RC"
# 6) Manifest (all new Gate4.2C files; run dir included).
"$PY" "$GATE_DIR/gate42c_make_manifest.py" --run-dir "$RUN_DIR" --gate-dir "$GATE_DIR" > "$RUN_DIR/manifest_stdout.log" 2>&1
MANIFEST_RC=$?
echo "manifest_rc=$MANIFEST_RC"
{
  echo "run_id=$RUN_ID"
  echo "preflight_rc=$PREFLIGHT_RC"
  echo "train_rc=$TRAIN_RC"
  echo "restore_rc=$RESTORE_RC"
  echo "eval_rc=$EVAL_RC"
  echo "evidence_after_rc=$EVID_AFTER_RC"
  echo "report_rc=$REPORT_RC"
  echo "final_frozen_check_rc=$FINAL_RC"
  echo "manifest_rc=$MANIFEST_RC"
  echo "finished_at=$(date -Iseconds)"
} > "$RUN_DIR/exit_summary.txt"
if [ $TRAIN_RC -ne 0 ] || [ $RESTORE_RC -ne 0 ] || [ $EVAL_RC -ne 0 ] || [ $FINAL_RC -ne 0 ] || [ $MANIFEST_RC -ne 0 ]; then
  echo "SMOKE FAILED (train=$TRAIN_RC restore=$RESTORE_RC eval=$EVAL_RC final=$FINAL_RC manifest=$MANIFEST_RC)"
  exit 30
fi
echo "SMOKE COMPLETED run=$RUN_DIR"
