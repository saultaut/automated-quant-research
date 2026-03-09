#!/bin/bash
# 02_generate_initial.sh - Generate initial population via Claude, then evaluate each
# Usage: 02_generate_initial.sh <WINDOW_DIR>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/lib.sh"

WINDOW_DIR="${1:?Usage: 02_generate_initial.sh <WINDOW_DIR>}"

POP_PATH="$WINDOW_DIR/population.json"
SYSTEM_FILE="$PROJECT_DIR/prompts/system_base.txt"
POP_MANAGER="$PROJECT_DIR/python/population_manager.py"

# Initialize population
$PYTHON "$POP_MANAGER" --init "$POP_PATH"

# ==========================================
# Call Claude to generate factor sets
# ==========================================
log "Generating $POPULATION_SIZE initial individuals with $INITIAL_FACTOR_COUNT factors each..."

POP_SIZE_MINUS_1=$((POPULATION_SIZE - 1))

PROMPT=$(substitute_vars "$PROJECT_DIR/prompts/generate_initial.txt" \
    "POPULATION_SIZE=$POPULATION_SIZE" \
    "POPULATION_SIZE_MINUS_1=$POP_SIZE_MINUS_1" \
    "INITIAL_FACTOR_COUNT=$INITIAL_FACTOR_COUNT" \
    "DIRECTION=$DIRECTION" \
    "WINDOW_DIR=$WINDOW_DIR")

claude_prompt "$PROMPT" "$SYSTEM_FILE"

# ==========================================
# Evaluate each individual
# ==========================================
log "Evaluating initial population..."

for idx in $(seq 0 $POP_SIZE_MINUS_1); do
    IND_DIR="$WINDOW_DIR/individuals/ind_${idx}"
    FACTORS_FILE="$IND_DIR/factors.json"

    if [ ! -f "$FACTORS_FILE" ]; then
        log "WARNING: Missing factors.json for individual $idx, creating fallback"
        mkdir -p "$IND_DIR"
        echo '[]' > "$FACTORS_FILE"
    fi

    # Check factor count
    N_FACTORS=$($PYTHON -c "import json; print(len(json.load(open('$FACTORS_FILE'))))")
    if [ "$N_FACTORS" -lt 3 ]; then
        log "WARNING: Individual $idx has only $N_FACTORS factors, marking as failed"
        echo '{"error": "Too few factors"}' > "$IND_DIR/train_summary.json"
        echo '{}' > "$IND_DIR/val_metrics.json"
        echo '{}' > "$IND_DIR/feature_importances.json"
        $PYTHON "$POP_MANAGER" --add "$POP_PATH" --individual-dir "$IND_DIR" \
            --generation 0 --phase initial
        continue
    fi

    log "Individual $idx: computing $N_FACTORS factors..."

    # Step 1: Compute factors
    $PYTHON "$PROJECT_DIR/python/compute_factors.py" \
        --factors "$FACTORS_FILE" \
        --data "$DATA_PKL_PATH" \
        --out-dir "$IND_DIR" \
        --start-date "$TRAIN_START_DATE" \
        --end-date "$VAL_END_DATE"

    # Check if enough factors succeeded (nested schema: {factors: {...}, max_lookback: N})
    N_OK=$($PYTHON -c "
import json
s = json.load(open('$IND_DIR/factor_status.json'))
factors = s.get('factors', s)
print(sum(1 for v in factors.values() if v == 'ok'))
")
    if [ "$N_OK" -lt 3 ]; then
        log "WARNING: Individual $idx: only $N_OK factors succeeded, marking as failed"
        echo '{"error": "Too few successful factors ('$N_OK')"}' > "$IND_DIR/train_summary.json"
        echo '{}' > "$IND_DIR/val_metrics.json"
        echo '{}' > "$IND_DIR/feature_importances.json"
        $PYTHON "$POP_MANAGER" --add "$POP_PATH" --individual-dir "$IND_DIR" \
            --generation 0 --phase initial
        continue
    fi

    # Compute effective embargo = max(EMBARGO_DAYS, max_lookback)
    MAX_LOOKBACK=$($PYTHON -c "import json; s=json.load(open('$IND_DIR/factor_status.json')); print(s.get('max_lookback', 0))")
    EFFECTIVE_EMBARGO=$(( MAX_LOOKBACK > EMBARGO_DAYS ? MAX_LOOKBACK : EMBARGO_DAYS ))
    log "Individual $idx: max_lookback=$MAX_LOOKBACK, effective_embargo=$EFFECTIVE_EMBARGO"

    # Step 2: Train LightGBM
    log "Individual $idx: training LightGBM ($N_OK features)..."
    $PYTHON "$PROJECT_DIR/python/train_lgbm.py" \
        --features "$IND_DIR/feature_matrix.pkl" \
        --data "$DATA_PKL_PATH" \
        --out-dir "$IND_DIR" \
        --train-start "$TRAIN_START_DATE" \
        --train-end "$TRAIN_END_DATE" \
        --val-start "$VAL_START_DATE" \
        --val-end "$VAL_END_DATE" \
        --embargo-days "$EFFECTIVE_EMBARGO" \
        --num-leaves "$LGBM_NUM_LEAVES" \
        --learning-rate "$LGBM_LEARNING_RATE" \
        --n-estimators "$LGBM_N_ESTIMATORS" \
        --subsample "$LGBM_SUBSAMPLE" \
        --colsample "$LGBM_COLSAMPLE"

    # Step 3: Evaluate on validation period
    log "Individual $idx: evaluating on validation period..."
    $PYTHON "$PROJECT_DIR/python/evaluate_model.py" \
        --predictions "$IND_DIR/val_predictions.pkl" \
        --data "$DATA_PKL_PATH" \
        --out "$IND_DIR/val_metrics.json"

    # Step 4: Add to population
    $PYTHON "$POP_MANAGER" --add "$POP_PATH" --individual-dir "$IND_DIR" \
        --generation 0 --phase initial

    log "Individual $idx: done"
done

# Show leaderboard
$PYTHON "$POP_MANAGER" --leaderboard "$POP_PATH"
log "Initial population generation complete"
