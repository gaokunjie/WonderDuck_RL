#!/usr/bin/env bash
# Gate 4.2C FUTURE Stage1 runner SCRIPT ONLY — NOT APPROVED / MUST NOT BE EXECUTED NOW.
# Stage1 config: 64 env, seed 2001, max_iterations=250, checkpoint_interval=50,
# eval_interval=50, eval_seeds=[0,1,2]. This script is generated for next-stage
# review only; Gate4.2C explicitly forbids execution.
set -uo pipefail

if [ "${STAGE1_APPROVED:-0}" != "1" ] || [ "${1:-}" != "--approved-stage1" ]; then
  echo "REFUSED: Stage1 (250 iterations) is NOT approved in Gate4.2C. This script must not be executed now."
  echo "Generation-only artifact. Requires explicit human approval and separate authorization."
  exit 77
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GATE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO="${REPO_DIR:-/home/kelly/WonderDuck_RL/wonderduck_rl}"
PY="${PYTHON_BIN:-$REPO/.venv/bin/python}"
CONFIG="${STAGE1_CONFIG:-$GATE_DIR/stage1_config.yaml}"
cd "$GATE_DIR"
echo "WARNING: Stage1 approved runner path is a future-stage template; current lock restricts gate42c_train to 5-iteration smoke only."
[ -x "$PY" ] || { echo "missing python"; exit 10; }
[ -f "$CONFIG" ] || { echo "missing stage1 config"; exit 11; }
"$PY" gate42c_evidence.py --check-only || { echo "frozen check failed"; exit 14; }
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$GATE_DIR/runs/stage1_gate42c_64env_250it_seed2001_${STAMP}"
[ -e "$RUN_DIR" ] && { echo "refusing existing run dir"; exit 15; }
mkdir "$RUN_DIR" || exit 15
cp "$CONFIG" "$RUN_DIR/stage1_config.yaml"
{
  echo "stage=stage1_DO_NOT_EXECUTE_WITHOUT_APPROVAL"
  echo "run_dir=$RUN_DIR"
  echo "approved_flag=$1 STAGE1_APPROVED=${STAGE1_APPROVED:-0}"
  echo "git_commit=$(git -C "$REPO" rev-parse HEAD 2>&1)"
  echo "command=$0 $*"
} > "$RUN_DIR/launch_command.txt"
# Future-stage flow (requires approved trainer support beyond Gate4.2C smoke lock):
# 1. preflight; 2. training with max_iterations=250 checkpoint_interval=50 eval_interval=50;
# 3. independent eval at interval checkpoints seeds 0/1/2; 4. automated reports; 5. final frozen check.
# Gate4.2C deliberately provides only frozen 5-iter smoke trainer; stage1 must be implemented/approved separately.
"$PY" gate42c_preflight.py --config "$CONFIG" --run-dir "$RUN_DIR" > "$RUN_DIR/preflight.log" 2>&1
PREFLIGHT_RC=$?
echo "preflight_rc=$PREFLIGHT_RC (Stage1 training intentionally not implemented in Gate4.2C smoke trainer)"
exit 78
