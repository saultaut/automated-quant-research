#!/bin/bash
# 03_evolve_round.sh - One evolution round: mutation + crossover + evaluate
# Usage: 03_evolve_round.sh <WINDOW_DIR> <ROUND>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/lib.sh"

WINDOW_DIR="${1:?Usage: 03_evolve_round.sh <WINDOW_DIR> <ROUND>}"
ROUND="${2:?Usage: 03_evolve_round.sh <WINDOW_DIR> <ROUND>}"

POP_PATH="$WINDOW_DIR/population.json"
SYSTEM_FILE="$PROJECT_DIR/prompts/system_base.txt"
POP_MANAGER="$PROJECT_DIR/python/population_manager.py"

# ==========================================
# Check population viability
# ==========================================
N_VIABLE=$($PYTHON -c "
import json
pop = json.load(open('$POP_PATH'))
viable = [i for i in pop['individuals'] if not i.get('failed', False)]
print(len(viable))
")

if [ "$N_VIABLE" -lt 2 ]; then
    log "WARNING: Only $N_VIABLE viable individuals. Skipping evolution round $ROUND."
    exit 0
fi

# ==========================================
# Build evolution tasks
# ==========================================
EVOLUTION_TASKS=""
TASK_IDX=0
BRANCH_MANIFEST=""

# --- Mutation tasks ---
log "Round $ROUND: preparing $MUTATIONS_PER_ROUND mutation tasks..."

MUTATION_PARENTS=$($PYTHON "$POP_MANAGER" --get-parents "$POP_PATH" --n "$MUTATIONS_PER_ROUND")

for midx in $(seq 0 $((MUTATIONS_PER_ROUND - 1))); do
    BRANCH="$WINDOW_DIR/individuals/mutation_r${ROUND}_m${midx}"
    mkdir -p "$BRANCH"

    PARENT_INFO=$(echo "$MUTATION_PARENTS" | $PYTHON -c "
import json, sys
parents = json.load(sys.stdin)
if $midx >= len(parents):
    print('NO_PARENT')
else:
    p = parents[$midx]
    # Summary with factors and importances
    top_imp = sorted(p.get('feature_importances', {}).items(), key=lambda x: -x[1])[:5]
    top_str = ', '.join(f'{k}: {v:.3f}' for k, v in top_imp)
    vm = p.get('val_metrics', {})
    factors_str = json.dumps(p.get('factors', []), indent=2)
    print(f'''Parent ID: {p['id']}, Val RankIC: {vm.get('RankIC', 0):.4f}, Val Sharpe: {vm.get('sharpe', 0):.4f}
Top features by importance: {top_str}
Full factor list:
{factors_str}''')
")

    if [ "$PARENT_INFO" = "NO_PARENT" ]; then
        continue
    fi

    PARENT_ID=$(echo "$MUTATION_PARENTS" | $PYTHON -c "
import json, sys
parents = json.load(sys.stdin)
print(parents[$midx]['id'] if $midx < len(parents) else '')
")

    EVOLUTION_TASKS="${EVOLUTION_TASKS}
--- Task ${TASK_IDX} [MUTATION] ---
Branch directory: ${BRANCH}
${PARENT_INFO}
"
    BRANCH_MANIFEST="${BRANCH_MANIFEST}${BRANCH}|mutation|${PARENT_ID}
"
    TASK_IDX=$((TASK_IDX + 1))
done

# --- Crossover tasks ---
log "Round $ROUND: preparing $CROSSOVERS_PER_ROUND crossover tasks..."

N_CROSS_PARENTS=$((CROSSOVERS_PER_ROUND * 2))
CROSSOVER_PARENTS=$($PYTHON "$POP_MANAGER" --get-parents "$POP_PATH" --n "$N_CROSS_PARENTS")

for cidx in $(seq 0 $((CROSSOVERS_PER_ROUND - 1))); do
    BRANCH="$WINDOW_DIR/individuals/crossover_r${ROUND}_c${cidx}"
    mkdir -p "$BRANCH"

    P1_IDX=$((cidx * 2))
    P2_IDX=$((cidx * 2 + 1))

    PARENTS_INFO=$(echo "$CROSSOVER_PARENTS" | $PYTHON -c "
import json, sys
parents = json.load(sys.stdin)
if $P2_IDX >= len(parents):
    print('NO_PARENTS')
else:
    for label, pidx in [('Parent 1', $P1_IDX), ('Parent 2', $P2_IDX)]:
        p = parents[pidx]
        vm = p.get('val_metrics', {})
        top_imp = sorted(p.get('feature_importances', {}).items(), key=lambda x: -x[1])[:5]
        top_str = ', '.join(f'{k}: {v:.3f}' for k, v in top_imp)
        factors_str = json.dumps(p.get('factors', []), indent=2)
        print(f'''{label} (ID={p['id']}): Val RankIC={vm.get('RankIC', 0):.4f}, Sharpe={vm.get('sharpe', 0):.4f}
Top features: {top_str}
Factors:
{factors_str}
''')
")

    if [ "$PARENTS_INFO" = "NO_PARENTS" ]; then
        continue
    fi

    PARENT_IDS=$(echo "$CROSSOVER_PARENTS" | $PYTHON -c "
import json, sys
parents = json.load(sys.stdin)
print(f\"{parents[$P1_IDX]['id']},{parents[$P2_IDX]['id']}\")
")

    EVOLUTION_TASKS="${EVOLUTION_TASKS}
--- Task ${TASK_IDX} [CROSSOVER] ---
Branch directory: ${BRANCH}
${PARENTS_INFO}
"
    BRANCH_MANIFEST="${BRANCH_MANIFEST}${BRANCH}|crossover|${PARENT_IDS}
"
    TASK_IDX=$((TASK_IDX + 1))
done

if [ "$TASK_IDX" -eq 0 ]; then
    log "No evolution tasks for round $ROUND"
    exit 0
fi

# ==========================================
# Call Claude for evolution
# ==========================================
log "Calling Claude to evolve $TASK_IDX factor sets (round $ROUND)..."

PROMPT=$(substitute_vars "$PROJECT_DIR/prompts/batch_evolve.txt" \
    "EVOLUTION_TASKS=$EVOLUTION_TASKS" \
    "INITIAL_FACTOR_COUNT=$INITIAL_FACTOR_COUNT" \
    "BRANCH_DIR=<see task details>")

claude_prompt "$PROMPT" "$SYSTEM_FILE"

# ==========================================
# Evaluate each new individual
# ==========================================
log "Evaluating evolved individuals (round $ROUND)..."

while IFS='|' read -r BRANCH PHASE PARENT_IDS; do
    [ -z "$BRANCH" ] && continue

    FACTORS_FILE="$BRANCH/factors.json"
    if [ ! -f "$FACTORS_FILE" ]; then
        log "WARNING: Missing factors.json for $BRANCH, creating empty"
        echo '[]' > "$FACTORS_FILE"
    fi

    N_FACTORS=$($PYTHON -c "import json; print(len(json.load(open('$FACTORS_FILE'))))")
    if [ "$N_FACTORS" -lt 3 ]; then
        log "WARNING: $BRANCH has only $N_FACTORS factors, marking as failed"
        echo '{"error": "Too few factors"}' > "$BRANCH/train_summary.json"
        echo '{}' > "$BRANCH/val_metrics.json"
        echo '{}' > "$BRANCH/feature_importances.json"
        $PYTHON "$POP_MANAGER" --add "$POP_PATH" --individual-dir "$BRANCH" \
            --generation "$ROUND" --phase "$PHASE" --parent-ids "$PARENT_IDS"
        continue
    fi

    log "Evaluating $BRANCH ($N_FACTORS factors)..."

    # Compute factors
    $PYTHON "$PROJECT_DIR/python/compute_factors.py" \
        --factors "$FACTORS_FILE" \
        --data "$DATA_PKL_PATH" \
        --out-dir "$BRANCH" \
        --start-date "$TRAIN_START_DATE" \
        --end-date "$VAL_END_DATE"

    N_OK=$($PYTHON -c "
import json
s = json.load(open('$BRANCH/factor_status.json'))
factors = s.get('factors', s)
print(sum(1 for v in factors.values() if v == 'ok'))
")
    if [ "$N_OK" -lt 3 ]; then
        log "WARNING: $BRANCH: only $N_OK factors succeeded, marking as failed"
        echo '{"error": "Too few successful factors ('$N_OK')"}' > "$BRANCH/train_summary.json"
        echo '{}' > "$BRANCH/val_metrics.json"
        echo '{}' > "$BRANCH/feature_importances.json"
        $PYTHON "$POP_MANAGER" --add "$POP_PATH" --individual-dir "$BRANCH" \
            --generation "$ROUND" --phase "$PHASE" --parent-ids "$PARENT_IDS"
        continue
    fi

    # Compute effective embargo = max(EMBARGO_DAYS, max_lookback)
    MAX_LOOKBACK=$($PYTHON -c "import json; s=json.load(open('$BRANCH/factor_status.json')); print(s.get('max_lookback', 0))")
    EFFECTIVE_EMBARGO=$(( MAX_LOOKBACK > EMBARGO_DAYS ? MAX_LOOKBACK : EMBARGO_DAYS ))
    log "  max_lookback=$MAX_LOOKBACK, effective_embargo=$EFFECTIVE_EMBARGO"

    # Train
    $PYTHON "$PROJECT_DIR/python/train_lgbm.py" \
        --features "$BRANCH/feature_matrix.pkl" \
        --data "$DATA_PKL_PATH" \
        --out-dir "$BRANCH" \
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

    # Evaluate
    $PYTHON "$PROJECT_DIR/python/evaluate_model.py" \
        --predictions "$BRANCH/val_predictions.pkl" \
        --data "$DATA_PKL_PATH" \
        --out "$BRANCH/val_metrics.json"

    # Add to population
    $PYTHON "$POP_MANAGER" --add "$POP_PATH" --individual-dir "$BRANCH" \
        --generation "$ROUND" --phase "$PHASE" --parent-ids "$PARENT_IDS"

done <<< "$BRANCH_MANIFEST"

# ==========================================
# Selection: keep top K
# ==========================================
log "Round $ROUND: selecting top $KEEP_TOP_K survivors..."
$PYTHON "$POP_MANAGER" --select-survivors "$POP_PATH" --keep "$KEEP_TOP_K"

# Show leaderboard
$PYTHON "$POP_MANAGER" --leaderboard "$POP_PATH"
log "Evolution round $ROUND complete"
