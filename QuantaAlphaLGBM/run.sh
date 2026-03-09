#!/bin/bash
# run.sh - Rolling walk-forward LightGBM factor model evolution
#
# Runs the full pipeline on rolling windows: generate initial population,
# evolve factor sets via mutation/crossover, train LightGBM models,
# evaluate on validation, select best, OOS backtest.
#
# Usage: ./run.sh "commodity futures momentum and mean-reversion factors"
#        ./run.sh "your direction" --max-windows 1
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Source config.env as defaults — env vars set before invocation take precedence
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

DIRECTION="${1:?Usage: ./run.sh \"your direction\" [--max-windows N]}"
shift

# Parse optional args
MAX_WINDOWS="${MAX_WINDOWS:-5}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --max-windows)
            MAX_WINDOWS="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done
export DIRECTION

# Rolling window parameters
ROLLING_TRAIN_YEARS="${ROLLING_TRAIN_YEARS:-6}"
ROLLING_VAL_YEARS="${ROLLING_VAL_YEARS:-1}"
ROLLING_OOS_YEARS="${ROLLING_OOS_YEARS:-1}"
ROLLING_DATA_START="${ROLLING_DATA_START:-2016}"
ROLLING_DATA_END="${ROLLING_DATA_END:-2025}"
EMBARGO_DAYS="${EMBARGO_DAYS:-21}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ROLLING_DIR="$SCRIPT_DIR/experiments/rolling_${TIMESTAMP}"
mkdir -p "$ROLLING_DIR"

log "=========================================="
log "LightGBM Factor Model Evolution"
log "=========================================="
log "Direction: $DIRECTION"
log "Rolling dir: $ROLLING_DIR"
log "Train years: $ROLLING_TRAIN_YEARS, Val years: $ROLLING_VAL_YEARS, OOS years: $ROLLING_OOS_YEARS"
log "Evolution rounds: $MAX_EVOLUTION_ROUNDS"
log "Population size: $POPULATION_SIZE, Factors per individual: $INITIAL_FACTOR_COUNT"
log "Max windows: $MAX_WINDOWS"
log "=========================================="

# Resolve FUTURES_CSV_DIR relative to SCRIPT_DIR if relative
if [[ "$FUTURES_CSV_DIR" != /* ]]; then
    FUTURES_CSV_DIR="$SCRIPT_DIR/$FUTURES_CSV_DIR"
fi
export FUTURES_CSV_DIR

# Step 0: Prepare data once
log "Preparing data from $FUTURES_CSV_DIR (max_instruments=${MAX_INSTRUMENTS:-0})..."
$PYTHON "$SCRIPT_DIR/python/prepare_data.py" "$FUTURES_CSV_DIR" "$ROLLING_DIR/daily_pv.pkl" "${MAX_INSTRUMENTS:-0}" "${INSTRUMENTS:-}"

# Save rolling config snapshot
$PYTHON -c "
import json
config = {
    'direction': '''$DIRECTION''',
    'rolling_train_years': $ROLLING_TRAIN_YEARS,
    'rolling_val_years': $ROLLING_VAL_YEARS,
    'rolling_oos_years': $ROLLING_OOS_YEARS,
    'max_evolution_rounds': $MAX_EVOLUTION_ROUNDS,
    'population_size': $POPULATION_SIZE,
    'initial_factor_count': $INITIAL_FACTOR_COUNT,
    'mutations_per_round': $MUTATIONS_PER_ROUND,
    'crossovers_per_round': $CROSSOVERS_PER_ROUND,
    'keep_top_k': $KEEP_TOP_K,
    'max_windows': $MAX_WINDOWS,
    'embargo_days': $EMBARGO_DAYS,
    'data_start': $ROLLING_DATA_START,
    'data_end': $ROLLING_DATA_END,
    'lgbm_params': {
        'num_leaves': $LGBM_NUM_LEAVES,
        'learning_rate': $LGBM_LEARNING_RATE,
        'n_estimators': $LGBM_N_ESTIMATORS,
        'subsample': $LGBM_SUBSAMPLE,
        'colsample': $LGBM_COLSAMPLE,
    }
}
with open('$ROLLING_DIR/rolling_config.json', 'w') as f:
    json.dump(config, f, indent=2)
"

# Generate window definitions
WINDOW_IDX=0
TRAIN_START=$ROLLING_DATA_START

while true; do
    TRAIN_END=$((TRAIN_START + ROLLING_TRAIN_YEARS - 1))
    VAL_START_YEAR=$((TRAIN_END + 1))
    VAL_END_YEAR=$((VAL_START_YEAR + ROLLING_VAL_YEARS - 1))
    OOS_YEAR=$((VAL_END_YEAR + 1))

    # Stop if OOS year exceeds data range or max windows reached
    if [ "$OOS_YEAR" -gt "$ROLLING_DATA_END" ]; then
        break
    fi
    WINDOW_IDX=$((WINDOW_IDX + 1))
    if [ "$WINDOW_IDX" -gt "$MAX_WINDOWS" ]; then
        break
    fi

    WINDOW_DIR="$ROLLING_DIR/window_${WINDOW_IDX}_${TRAIN_START}_${TRAIN_END}"

    # Resume support: skip completed windows
    if [ -f "$WINDOW_DIR/COMPLETE" ]; then
        log "Window $WINDOW_IDX ($TRAIN_START-$TRAIN_END, Val $VAL_START_YEAR-$VAL_END_YEAR, OOS $OOS_YEAR): ALREADY COMPLETE, skipping"
        TRAIN_START=$((TRAIN_START + 1))
        continue
    fi

    log ""
    log "=========================================="
    log "Window $WINDOW_IDX: Train $TRAIN_START-$TRAIN_END, Val $VAL_START_YEAR-$VAL_END_YEAR, OOS $OOS_YEAR"
    log "=========================================="

    mkdir -p "$WINDOW_DIR/individuals"

    # Set window-specific env vars
    export TRAIN_START_DATE="${TRAIN_START}-01-01"
    export TRAIN_END_DATE="${TRAIN_END}-12-31"
    export VAL_START_DATE="${VAL_START_YEAR}-01-01"
    export VAL_END_DATE="${VAL_END_YEAR}-12-31"
    export OOS_START_DATE="${OOS_YEAR}-01-01"
    export OOS_END_DATE="${OOS_YEAR}-12-31"
    export DATA_PKL_PATH="$ROLLING_DIR/daily_pv.pkl"

    # Symlink data
    if [ ! -f "$WINDOW_DIR/daily_pv.pkl" ]; then
        ln -sf "$ROLLING_DIR/daily_pv.pkl" "$WINDOW_DIR/daily_pv.pkl"
    fi

    # Step 1: Generate initial population
    if [ ! -f "$WINDOW_DIR/INITIAL_COMPLETE" ]; then
        log "Window $WINDOW_IDX: Generating initial population..."
        bash "$SCRIPT_DIR/scripts/02_generate_initial.sh" "$WINDOW_DIR"
        touch "$WINDOW_DIR/INITIAL_COMPLETE"
    else
        log "Window $WINDOW_IDX: Initial population already generated"
    fi

    # Step 2: Evolution rounds
    for round in $(seq 1 "$MAX_EVOLUTION_ROUNDS"); do
        if [ -f "$WINDOW_DIR/EVOLVE_R${round}_COMPLETE" ]; then
            log "Window $WINDOW_IDX: Evolution round $round already complete"
            continue
        fi
        log "Window $WINDOW_IDX: Evolution round $round..."
        bash "$SCRIPT_DIR/scripts/03_evolve_round.sh" "$WINDOW_DIR" "$round"
        touch "$WINDOW_DIR/EVOLVE_R${round}_COMPLETE"
    done

    # Step 3: Select best model
    log "Window $WINDOW_IDX: Selecting best model..."
    bash "$SCRIPT_DIR/scripts/04_select_best.sh" "$WINDOW_DIR"

    # Step 4: Robustness & FDR checks
    log "Window $WINDOW_IDX: Running robustness tests..."
    bash "$SCRIPT_DIR/scripts/05a_robustness.sh" "$WINDOW_DIR"

    # Step 5: OOS backtest
    log "Window $WINDOW_IDX: Running OOS backtest..."
    bash "$SCRIPT_DIR/scripts/05_oos_backtest.sh" "$WINDOW_DIR"

    # Step 6: Write window result
    log "Window $WINDOW_IDX: Writing window result..."
    $PYTHON -c "
import json, os

best = json.load(open('$WINDOW_DIR/best_model.json'))
oos = json.load(open('$WINDOW_DIR/oos_metrics.json'))

# Load robustness report
rob_path = '$WINDOW_DIR/robustness_report.json'
robustness = json.load(open(rob_path)) if os.path.exists(rob_path) else {}

# Load population summary
pop = json.load(open('$WINDOW_DIR/population.json'))
n_total = len(pop['individuals'])
n_viable = len([i for i in pop['individuals'] if not i.get('failed', False)])

result = {
    'window_idx': $WINDOW_IDX,
    'train_start_year': $TRAIN_START,
    'train_end_year': $TRAIN_END,
    'val_start_year': $VAL_START_YEAR,
    'val_end_year': $VAL_END_YEAR,
    'oos_year': $OOS_YEAR,
    'best_model': {
        'id': best.get('id'),
        'status': best.get('status'),
        'generation': best.get('generation'),
        'phase': best.get('phase'),
        'n_factors': best.get('n_factors'),
        'val_metrics': best.get('val_metrics', {}),
    },
    'robustness_verdict': robustness.get('verdict', 'N/A'),
    'oos_metrics': oos,
    'population_summary': {
        'total_individuals': n_total,
        'viable_individuals': n_viable,
    }
}

with open('$WINDOW_DIR/window_result.json', 'w') as f:
    json.dump(result, f, indent=2)
print('Window result written.')
"

    # Mark complete
    touch "$WINDOW_DIR/COMPLETE"
    log "Window $WINDOW_IDX: COMPLETE"

    TRAIN_START=$((TRAIN_START + 1))
done

# ==========================================
# Generate rolling report
# ==========================================
log ""
log "=========================================="
log "Generating rolling report..."
log "=========================================="

$PYTHON -c "
import json, os, glob

rolling_dir = '$ROLLING_DIR'
window_dirs = sorted(glob.glob(os.path.join(rolling_dir, 'window_*')))

results = []
for wd in window_dirs:
    wr_path = os.path.join(wd, 'window_result.json')
    if os.path.exists(wr_path):
        results.append(json.load(open(wr_path)))

report = {
    'n_windows': len(results),
    'windows': results,
}

# Compute aggregate OOS stats
oos_rank_ics = [r['oos_metrics']['metrics'].get('RankIC', 0) for r in results]
oos_sharpes = [r['oos_metrics']['metrics'].get('sharpe', 0) for r in results]

if oos_rank_ics:
    import numpy as np
    report['aggregate_oos'] = {
        'mean_rank_ic': round(float(np.mean(oos_rank_ics)), 4),
        'std_rank_ic': round(float(np.std(oos_rank_ics)), 4),
        'mean_sharpe': round(float(np.mean(oos_sharpes)), 4),
        'std_sharpe': round(float(np.std(oos_sharpes)), 4),
    }

with open(os.path.join(rolling_dir, 'rolling_report.json'), 'w') as f:
    json.dump(report, f, indent=2)

# Markdown report
lines = ['# LightGBM Factor Model - Rolling Report\n']
lines.append(f'Windows: {len(results)}\n')

if results:
    lines.append('| Window | Train | Val | OOS | Verdict | Val RankIC | Val Sharpe | OOS RankIC | OOS Sharpe |')
    lines.append('|--------|-------|-----|-----|---------|-----------|-----------|-----------|-----------|')
    for r in results:
        bm = r.get('best_model', {})
        vm = bm.get('val_metrics', {})
        om = r.get('oos_metrics', {}).get('metrics', {})
        vd = r.get('robustness_verdict', 'N/A')
        val_label = f\"{r.get('val_start_year', r.get('val_year', '?'))}-{r.get('val_end_year', r.get('val_year', '?'))}\"
        lines.append(f\"| {r['window_idx']} | {r['train_start_year']}-{r['train_end_year']} | {val_label} | {r['oos_year']} | {vd} | {vm.get('RankIC', 0):.4f} | {vm.get('sharpe', 0):.4f} | {om.get('RankIC', 0):.4f} | {om.get('sharpe', 0):.4f} |\")

    agg = report.get('aggregate_oos', {})
    if agg:
        lines.append(f\"\nAggregate OOS: RankIC={agg['mean_rank_ic']:.4f}+/-{agg['std_rank_ic']:.4f}, Sharpe={agg['mean_sharpe']:.4f}+/-{agg['std_sharpe']:.4f}\")

with open(os.path.join(rolling_dir, 'rolling_report.md'), 'w') as f:
    f.write('\n'.join(lines))

print(json.dumps(report, indent=2))
"

log ""
log "=========================================="
log "Rolling walk-forward validation complete!"
log "Results: $ROLLING_DIR"
log "Report:  $ROLLING_DIR/rolling_report.md"
log "=========================================="
