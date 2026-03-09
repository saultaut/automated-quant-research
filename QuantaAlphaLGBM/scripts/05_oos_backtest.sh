#!/bin/bash
# 05_oos_backtest.sh - Run OOS backtest on best model
# Usage: 05_oos_backtest.sh <WINDOW_DIR>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/lib.sh"

WINDOW_DIR="${1:?Usage: 05_oos_backtest.sh <WINDOW_DIR>}"

BEST_MODEL="$WINDOW_DIR/best_model.json"

if [ ! -f "$BEST_MODEL" ]; then
    log "ERROR: best_model.json not found"
    exit 1
fi

BEST_STATUS=$($PYTHON -c "import json; print(json.load(open('$BEST_MODEL')).get('status', 'unknown'))")

if [ "$BEST_STATUS" != "ok" ]; then
    log "WARNING: No valid best model (status=$BEST_STATUS), writing empty OOS metrics"
    $PYTHON -c "
import json
result = {
    'oos_start': '$OOS_START_DATE',
    'oos_end': '$OOS_END_DATE',
    'n_trading_days': 0,
    'n_rows': 0,
    'metrics': {'IC': 0, 'RankIC': 0, 'ICIR': 0, 'RankICIR': 0,
                'annualized_return': 0, 'sharpe': 0, 'max_drawdown': 0,
                'calmar': 0, 'turnover': 0, 'net_annualized_return': 0, 'net_sharpe': 0}
}
with open('$WINDOW_DIR/oos_metrics.json', 'w') as f:
    json.dump(result, f, indent=2)
"
    exit 0
fi

# Compute effective embargo from best model's max lookback
BEST_MODEL_DIR=$($PYTHON -c "import json; print(json.load(open('$BEST_MODEL')).get('model_dir', ''))")
MAX_LOOKBACK=0
if [ -n "$BEST_MODEL_DIR" ] && [ -f "$BEST_MODEL_DIR/factor_status.json" ]; then
    MAX_LOOKBACK=$($PYTHON -c "import json; s=json.load(open('$BEST_MODEL_DIR/factor_status.json')); print(s.get('max_lookback', 0))")
fi
EFFECTIVE_EMBARGO=$(( MAX_LOOKBACK > EMBARGO_DAYS ? MAX_LOOKBACK : EMBARGO_DAYS ))
log "max_lookback=$MAX_LOOKBACK, effective_embargo=$EFFECTIVE_EMBARGO"

log "Running OOS backtest ($OOS_START_DATE to $OOS_END_DATE)..."
$PYTHON "$PROJECT_DIR/python/oos_backtest.py" \
    --best-model "$BEST_MODEL" \
    --data "$DATA_PKL_PATH" \
    --oos-start "$OOS_START_DATE" \
    --oos-end "$OOS_END_DATE" \
    --embargo-days "$EFFECTIVE_EMBARGO" \
    --out "$WINDOW_DIR/oos_metrics.json"

log "OOS backtest complete"
