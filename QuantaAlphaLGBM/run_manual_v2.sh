#!/bin/bash
# run_manual.sh - Run pipeline with manually specified factors (bypasses Claude generation)
# Creates 8 individuals with R17's 12 families, each with different lookback combinations.
# Then evaluates, selects best, runs robustness + OOS.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Source config.env
while IFS='=' read -r key val; do
    [[ "$key" =~ ^[[:space:]]*# ]] && continue
    [[ -z "$key" ]] && continue
    key=$(echo "$key" | xargs)
    val=$(echo "$val" | sed 's/#.*//' | xargs)
    if [ -z "${!key+x}" ]; then
        export "$key=$val"
    fi
done < "$SCRIPT_DIR/config.env"
source "$SCRIPT_DIR/scripts/lib.sh"

# Rolling window setup
TRAIN_START_DATE="2016-01-01"
TRAIN_END_DATE="2022-12-31"
VAL_START_DATE="2023-01-01"
VAL_END_DATE="2024-12-31"
OOS_START_DATE="2025-01-01"
OOS_END_DATE="2025-12-31"

SEED="${MANUAL_SEED:-42}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
EXPERIMENT_DIR="$SCRIPT_DIR/experiments/manual_s${SEED}_${TIMESTAMP}"
WINDOW_DIR="$EXPERIMENT_DIR/window_1_2016_2022"
mkdir -p "$WINDOW_DIR/individuals"

# Step 1: Prepare data
log "Preparing data..."
DATA_PKL_PATH="$WINDOW_DIR/daily_pv.pkl"
if [ ! -f "$DATA_PKL_PATH" ]; then
    $PYTHON "$SCRIPT_DIR/python/prepare_data.py" \
        "$FUTURES_CSV_DIR" "$DATA_PKL_PATH" \
        "$MAX_INSTRUMENTS" "$INSTRUMENTS"
fi

# Step 2: Generate 8 individuals with R17's 12 families, different lookbacks
log "Creating 8 individuals with prescribed factors..."

export WINDOW_DIR
$PYTHON << 'PYEOF'
import json, os, itertools, random

window_dir = os.environ["WINDOW_DIR"]
import time
random.seed(int(time.time()) % 10000)

# R17's 12 signal families as DSL templates
# {N} will be replaced with lookback value
families = [
    ("momentum", 'RANK(TS_SUM($return, {N}))'),
    ("mean_reversion", 'RANK(DIVIDE(SUBTRACT($close, EMA($close, {N})), ADD(EMA($close, {N}), 1e-8)))'),
    ("volatility", 'RANK(TS_STD($return, {N}))'),
    ("skewness", 'RANK(TS_SKEW($return, {N}))'),
    ("kurtosis", 'RANK(TS_KURT($return, {N}))'),
    ("channel_position", 'RANK(DIVIDE(SUBTRACT($close, TS_MIN($close, {N})), ADD(SUBTRACT(TS_MAX($close, {N}), TS_MIN($close, {N})), 1e-8)))'),
    ("vol_price_corr", 'RANK(TS_CORR($volume, $close, {N}))'),
    ("vol_price_diverge", 'RANK(SUBTRACT(TS_RANK($volume, {N}), TS_RANK($close, {N})))'),
    ("relative_strength", 'RANK(TS_ZSCORE(TS_SUM($return, {N}), {N}))'),
    ("volume_trend", 'RANK(DIVIDE(SMA($volume, {N1}), SMA($volume, {N2})))'),
    ("price_acceleration", 'RANK(SUBTRACT(TS_SUM($return, {N1}), TS_SUM($return, {N2})))'),
]

# Lookback pools for single-N families
lookback_pools = [20, 22, 25, 28, 30, 35, 40, 45, 48, 50]

# (N1, N2) pairs for dual-lookback families (volume_trend, price_acceleration)
dual_lookback_pairs = [
    (20, 40), (20, 45), (20, 50), (22, 40), (22, 45),
    (25, 45), (25, 50), (22, 48),
]

n_individuals = 8

for ind_idx in range(n_individuals):
    factors = []
    # Shuffle lookbacks for this individual
    shuffled = lookback_pools.copy()
    random.shuffle(shuffled)

    for fam_idx, (fam_name, template) in enumerate(families):
        N = shuffled[fam_idx % len(shuffled)]

        if fam_name in ("volume_trend", "price_acceleration"):
            pair = dual_lookback_pairs[ind_idx % len(dual_lookback_pairs)]
            expr = template.format(N1=pair[0], N2=pair[1])
            name = f"{fam_name}_{pair[0]}_{pair[1]}"
        else:
            expr = template.format(N=N)
            name = f"{fam_name}_{N}"

        factors.append({"name": name, "expression": expr})

    ind_dir = os.path.join(window_dir, "individuals", f"ind_{ind_idx}")
    os.makedirs(ind_dir, exist_ok=True)
    with open(os.path.join(ind_dir, "factors.json"), "w") as f:
        json.dump(factors, f, indent=2)
    print(f"Individual {ind_idx}: {[f['name'] for f in factors]}")

PYEOF

# Step 3: Evaluate each individual
POP_PATH="$WINDOW_DIR/population.json"
POP_MANAGER="$SCRIPT_DIR/python/population_manager.py"
$PYTHON "$POP_MANAGER" --init "$POP_PATH"

for idx in $(seq 0 7); do
    IND_DIR="$WINDOW_DIR/individuals/ind_${idx}"
    FACTORS_FILE="$IND_DIR/factors.json"

    log "Individual $idx: computing factors..."
    $PYTHON "$SCRIPT_DIR/python/compute_factors.py" \
        --factors "$FACTORS_FILE" \
        --data "$DATA_PKL_PATH" \
        --out-dir "$IND_DIR" \
        --start-date "$TRAIN_START_DATE" \
        --end-date "$VAL_END_DATE"

    N_OK=$($PYTHON -c "
import json
s = json.load(open('$IND_DIR/factor_status.json'))
factors = s.get('factors', s)
print(sum(1 for v in factors.values() if v == 'ok'))
")
    MAX_LOOKBACK=$($PYTHON -c "import json; s=json.load(open('$IND_DIR/factor_status.json')); print(s.get('max_lookback', 0))")
    EFFECTIVE_EMBARGO=$(( MAX_LOOKBACK > EMBARGO_DAYS ? MAX_LOOKBACK : EMBARGO_DAYS ))

    log "Individual $idx: $N_OK ok factors, embargo=$EFFECTIVE_EMBARGO, training..."
    $PYTHON "$SCRIPT_DIR/python/train_lgbm.py" \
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

    $PYTHON "$SCRIPT_DIR/python/evaluate_model.py" \
        --predictions "$IND_DIR/val_predictions.pkl" \
        --data "$DATA_PKL_PATH" \
        --out "$IND_DIR/val_metrics.json"

    $PYTHON "$POP_MANAGER" --add "$POP_PATH" --individual-dir "$IND_DIR" \
        --generation 0 --phase initial

    log "Individual $idx: done"
done

$PYTHON "$POP_MANAGER" --leaderboard "$POP_PATH"

# Step 4: Select best
log "Selecting best model..."
$PYTHON "$SCRIPT_DIR/python/select_best_model.py" \
    --population "$POP_PATH" \
    --out "$WINDOW_DIR/best_model.json"

# Step 5: Robustness
BEST_MODEL="$WINDOW_DIR/best_model.json"
BEST_DIR=$($PYTHON -c "import json; print(json.load(open('$BEST_MODEL'))['model_dir'])")
MAX_LOOKBACK=$($PYTHON -c "import json; s=json.load(open('$BEST_DIR/factor_status.json')); print(s.get('max_lookback', 0))")
EFFECTIVE_EMBARGO=$(( MAX_LOOKBACK > EMBARGO_DAYS ? MAX_LOOKBACK : EMBARGO_DAYS ))

log "Running robustness tests (embargo=$EFFECTIVE_EMBARGO)..."
$PYTHON "$SCRIPT_DIR/python/robustness_tests.py" \
    --best-model "$BEST_MODEL" \
    --population "$POP_PATH" \
    --data "$DATA_PKL_PATH" \
    --val-start "$VAL_START_DATE" \
    --val-end "$VAL_END_DATE" \
    --embargo-days "$EFFECTIVE_EMBARGO" \
    --n-perms "${N_PERMS:-1000}" \
    --out "$WINDOW_DIR/robustness_report.json"

# Step 6: OOS
log "Running OOS backtest..."
$PYTHON "$SCRIPT_DIR/python/oos_backtest.py" \
    --best-model "$BEST_MODEL" \
    --data "$DATA_PKL_PATH" \
    --oos-start "$OOS_START_DATE" \
    --oos-end "$OOS_END_DATE" \
    --embargo-days "$EFFECTIVE_EMBARGO" \
    --out "$WINDOW_DIR/oos_metrics.json"

log "Done! Results in $WINDOW_DIR"
