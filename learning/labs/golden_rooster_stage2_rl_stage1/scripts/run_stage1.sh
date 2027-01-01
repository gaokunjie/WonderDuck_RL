#!/usr/bin/env bash
# Stage 1 authorized automated runner: exactly 64 env x 250 iterations, seed 2001.
# Preflight -> training with automatic checkpoint+independent eval every 50 iter ->
# final checkpoint restore check -> reports/CSV -> evidence -> manifest -> final frozen check.
# Never auto-resumes after crash; never extends budget beyond 250; never enters Stage2.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO="${REPO_DIR:-/home/kelly/WonderDuck_RL/wonderduck_rl}"
PY="${PYTHON_BIN:-$REPO/.venv/bin/python}"
CONFIG="${STAGE1_CONFIG:-$STAGE_DIR/stage1_config.yaml}"
cd "$STAGE_DIR"

echo "== Stage 1 authorized runner =="
echo "working_dir=$(pwd) stage_dir=$STAGE_DIR repo=$REPO python=$PY config=$CONFIG"
[ -x "$PY" ] || { echo "FATAL: python not executable: $PY"; exit 10; }
[ -f "$STAGE_DIR/stage1_preflight.py" ] || { echo "FATAL: missing preflight"; exit 11; }
[ -f "$CONFIG" ] || { echo "FATAL: missing config"; exit 12; }
for f in STAGE1_TRAINING_REPORT.md STAGE1_EVALUATION_REPORT.md STAGE1_RISK_REGISTER.md STAGE1_TRAINING_METRICS.csv STAGE1_REWARD_COMPONENTS.csv STAGE1_T15_PROGRESS.csv stage1_manifest.json; do
  if [ -e "$STAGE_DIR/$f" ]; then
    echo "FATAL: refusing to overwrite existing Stage1 deliverable $STAGE_DIR/$f"
    exit 13
  fi
done
"$PY" stage1_evidence.py --check-only > "$STAGE_DIR/analysis/stage1_evidence_precheck.log" 2>&1
PRECHECK_RC=$?
if [ $PRECHECK_RC -ne 0 ]; then
  echo "FATAL: frozen asset precheck failed rc=$PRECHECK_RC"; exit 14
fi
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_ID="stage1_64env_250it_seed2001_${STAMP}"
RUN_DIR="$STAGE_DIR/runs/$RUN_ID"
n=1
while [ -e "$RUN_DIR" ]; do n=$((n+1)); RUN_DIR="$STAGE_DIR/runs/${RUN_ID}_${n}"; done
mkdir "$RUN_DIR" || { echo "FATAL: could not create unique run dir $RUN_DIR"; exit 15; }
RUN_ID="$(basename "$RUN_DIR")"
echo "run_id=$RUN_ID run_dir=$RUN_DIR"
{
  echo "stage=stage1"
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
cp "$CONFIG" "$RUN_DIR/stage1_config.yaml"
"$PY" - "$RUN_DIR" <<'PY'
import json,sys,platform,importlib.metadata as md,torch,numpy
from pathlib import Path
out={"python":sys.version,"platform":platform.platform(),"torch":torch.__version__,"numpy":numpy.__version__,
     "rsl_rl_lib":md.version("rsl-rl-lib"),"mujoco":md.version("mujoco"),"mujoco_warp":md.version("mujoco-warp"),
     "warp_lang":md.version("warp-lang"),"better_actuator_models":md.version("better-actuator-models")}
Path(sys.argv[1],"environment_versions.json").write_text(json.dumps(out,indent=2))
PY
"$PY" stage1_evidence.py --out "$RUN_DIR/evidence_before.json" > "$RUN_DIR/evidence_before_stdout.log" 2>&1
cp "$RUN_DIR/evidence_before.json" "$STAGE_DIR/analysis/stage1_evidence_before.json" 2>/dev/null || true
# 1) Preflight
"$PY" stage1_preflight.py --config "$CONFIG" --run-dir "$RUN_DIR" > "$RUN_DIR/preflight_stdout.log" 2> "$RUN_DIR/preflight_stderr.log"
PREFLIGHT_RC=$?
echo "$PREFLIGHT_RC" > "$RUN_DIR/preflight_exit_code.txt"
echo "preflight_rc=$PREFLIGHT_RC"
if [ $PREFLIGHT_RC -ne 0 ]; then
  echo "PREFLIGHT FAILED rc=$PREFLIGHT_RC; skip training"
  echo "skipped_preflight_failed" > "$RUN_DIR/train_exit_code.txt"
  "$PY" stage1_report.py --run-dir "$RUN_DIR" --gate-dir "$STAGE_DIR" > "$RUN_DIR/report_stdout.log" 2>&1 || true
  "$PY" stage1_evidence.py --check-only > "$RUN_DIR/evidence_final_check.log" 2>&1 || true
  exit 20
fi
# 2) Training: 250 iterations with automatic checkpoint+independent eval every 50.
"$PY" stage1_train.py --config "$CONFIG" --run-dir "$RUN_DIR" > "$RUN_DIR/train_stdout.log" 2> "$RUN_DIR/train_stderr.log"
TRAIN_RC=$?
echo "$TRAIN_RC" > "$RUN_DIR/train_exit_code.txt"
echo "train_rc=$TRAIN_RC"
tail -n 8 "$RUN_DIR/train_stdout.log" 2>/dev/null || true
# 3) Restore check of final checkpoint only if model_250 exists.
RESTORE_RC=99
if [ -f "$RUN_DIR/checkpoints/model_250.pt" ]; then
  "$PY" stage1_restore_check.py --checkpoint "$RUN_DIR/checkpoints/model_250.pt" --out "$RUN_DIR/restore_check.json" > "$RUN_DIR/restore_stdout.log" 2> "$RUN_DIR/restore_stderr.log"
  RESTORE_RC=$?
else
  echo "missing model_250.pt" > "$RUN_DIR/restore_stdout.log"; RESTORE_RC=97
fi
echo "$RESTORE_RC" > "$RUN_DIR/restore_exit_code.txt"
echo "restore_rc=$RESTORE_RC"
# 4) Evidence after, report/CSV, final frozen check, manifest.
"$PY" stage1_evidence.py --out "$RUN_DIR/evidence_after.json" > "$RUN_DIR/evidence_after_stdout.log" 2>&1
EVID_RC=$?
cp "$RUN_DIR/evidence_after.json" "$STAGE_DIR/analysis/stage1_evidence_after.json" 2>/dev/null || true
"$PY" stage1_report.py --run-dir "$RUN_DIR" --gate-dir "$STAGE_DIR" > "$RUN_DIR/report_stdout.log" 2> "$RUN_DIR/report_stderr.log"
REPORT_RC=$?
echo "report_rc=$REPORT_RC"
"$PY" stage1_evidence.py --check-only > "$RUN_DIR/evidence_final_check.log" 2>&1
FINAL_RC=$?
echo "final_frozen_check_rc=$FINAL_RC"
"$PY" "$STAGE_DIR/stage1_make_manifest.py" --run-dir "$RUN_DIR" --stage-dir "$STAGE_DIR" > "$RUN_DIR/manifest_stdout.log" 2>&1
MANIFEST_RC=$?
echo "manifest_rc=$MANIFEST_RC"
{
  echo "run_id=$RUN_ID"
  echo "preflight_rc=$PREFLIGHT_RC"
  echo "train_rc=$TRAIN_RC"
  echo "restore_rc=$RESTORE_RC"
  echo "evidence_rc=$EVID_RC"
  echo "report_rc=$REPORT_RC"
  echo "final_frozen_check_rc=$FINAL_RC"
  echo "manifest_rc=$MANIFEST_RC"
  echo "finished_at=$(date -Iseconds)"
} > "$RUN_DIR/exit_summary.txt"
if [ $TRAIN_RC -ne 0 ] || [ $RESTORE_RC -ne 0 ] || [ $FINAL_RC -ne 0 ] || [ $MANIFEST_RC -ne 0 ]; then
  echo "STAGE1 FAILED (train=$TRAIN_RC restore=$RESTORE_RC final=$FINAL_RC manifest=$MANIFEST_RC)"
  exit 30
fi
echo "STAGE1 COMPLETED run=$RUN_DIR"
