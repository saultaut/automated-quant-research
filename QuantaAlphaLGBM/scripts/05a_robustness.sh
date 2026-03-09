#!/bin/bash
# 05a_robustness.sh - Run robustness & FDR checks on best model
# Usage: 05a_robustness.sh <WINDOW_DIR>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/lib.sh"

WINDOW_DIR="${1:?Usage: 05a_robustness.sh <WINDOW_DIR>}"

BEST_MODEL="$WINDOW_DIR/best_model.json"
POP_PATH="$WINDOW_DIR/population.json"

if [ ! -f "$BEST_MODEL" ]; then
    log "ERROR: best_model.json not found"
    exit 1
fi

BEST_STATUS=$($PYTHON -c "import json; print(json.load(open('$BEST_MODEL')).get('status', 'unknown'))")

if [ "$BEST_STATUS" != "ok" ]; then
    log "WARNING: No valid best model (status=$BEST_STATUS), writing empty robustness report"
    $PYTHON -c "
import json
result = {
    'status': 'no_valid_model',
    'verdict': 'UNSTABLE',
}
with open('$WINDOW_DIR/robustness_report.json', 'w') as f:
    json.dump(result, f, indent=2)
"
    exit 0
fi

N_PERMS="${N_PERMS:-1000}"
SKIP_ROBUSTNESS="${SKIP_ROBUSTNESS:-}"

EXTRA_ARGS=""
if [ -n "$SKIP_ROBUSTNESS" ]; then
    EXTRA_ARGS="--skip-robustness"
fi

log "Running robustness tests (Val $VAL_START_DATE to $VAL_END_DATE, n_perms=$N_PERMS)..."
$PYTHON "$PROJECT_DIR/python/robustness_tests.py" \
    --best-model "$BEST_MODEL" \
    --population "$POP_PATH" \
    --data "$DATA_PKL_PATH" \
    --val-start "$VAL_START_DATE" \
    --val-end "$VAL_END_DATE" \
    --train-start "$TRAIN_START_DATE" \
    --train-end "$TRAIN_END_DATE" \
    --embargo-days "$EMBARGO_DAYS" \
    --n-perms "$N_PERMS" \
    --out "$WINDOW_DIR/robustness_report.json" \
    $EXTRA_ARGS

log "Robustness tests complete"
