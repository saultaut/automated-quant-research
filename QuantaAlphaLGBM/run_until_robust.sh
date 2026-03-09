#!/bin/bash
# run_until_robust.sh - Run experiments until a ROBUST verdict is found
# Reuses knowledge from previous runs to improve direction prompts
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MAX_ATTEMPTS="${1:-10}"
ATTEMPT=0

# Directions to try - ordered by likelihood based on previous experiment results
# Previous run showed: cross-sectional, mean-reversion, volatility, and multi-factor blend worked best
# Pure momentum and breakout signals failed
DIRECTIONS=(
    "cross-sectional relative value with mean-reversion z-scores, volatility regime detection, and volume-confirmed reversals for commodity futures"
    "commodity futures cross-sectional rank-based mean-reversion, realized volatility ratios, and inter-commodity correlation breakdowns with momentum at multiple horizons"
    "multi-factor commodity futures model blending cross-sectional relative strength, carry proxies from intraday returns, volatility-adjusted mean-reversion, and liquidity-driven signals"
    "commodity futures cross-sectional value and momentum interaction with volume climax detection, inter-commodity spread dynamics, and adaptive volatility scaling"
    "cross-instrument relative value for commodity futures using energy-agriculture spreads, volatility term structure proxies, and rank-based mean-reversion with multiple horizons"
    "commodity futures factor model combining cross-sectional z-scores, volume-price divergence, rolling correlation regime shifts, and multi-timeframe momentum-volatility interaction"
    "commodity futures alpha from cross-sectional dispersion timing, volatility clustering exploitation, volume-weighted mean-reversion, and inter-commodity beta residuals"
    "cross-sectional commodity futures signals using rank momentum at 5-20-60 day horizons, realized-vs-implied volatility proxies, carry from overnight returns, and volume surge detection"
    "commodity futures cross-sectional model with emphasis on mean-reversion confirmation via volume, volatility regime adaptation, inter-commodity correlation dynamics, and multi-horizon trend decomposition"
    "commodity futures alpha combining Bollinger band mean-reversion, cross-sectional rank dispersion, volume-adjusted price acceleration, energy-grains relative value, and adaptive lookback volatility"
)

RESULTS_LOG="$SCRIPT_DIR/experiments/robust_search_log.txt"
mkdir -p "$SCRIPT_DIR/experiments"

echo "========================================" | tee -a "$RESULTS_LOG"
echo "ROBUST Model Search - $(date)" | tee -a "$RESULTS_LOG"
echo "Max attempts: $MAX_ATTEMPTS" | tee -a "$RESULTS_LOG"
echo "========================================" | tee -a "$RESULTS_LOG"

while [ "$ATTEMPT" -lt "$MAX_ATTEMPTS" ]; do
    ATTEMPT=$((ATTEMPT + 1))
    DIRECTION="${DIRECTIONS[$((ATTEMPT - 1))]}"

    echo "" | tee -a "$RESULTS_LOG"
    echo "========================================" | tee -a "$RESULTS_LOG"
    echo "ATTEMPT $ATTEMPT/$MAX_ATTEMPTS" | tee -a "$RESULTS_LOG"
    echo "Direction: $DIRECTION" | tee -a "$RESULTS_LOG"
    echo "Started: $(date)" | tee -a "$RESULTS_LOG"
    echo "========================================" | tee -a "$RESULTS_LOG"

    # Run the experiment
    "$SCRIPT_DIR/run.sh" "$DIRECTION" --max-windows 1 2>&1 | tee -a "$RESULTS_LOG"
    EXIT_CODE=${PIPESTATUS[0]}

    if [ "$EXIT_CODE" -ne 0 ]; then
        echo "ERROR: run.sh failed with exit code $EXIT_CODE" | tee -a "$RESULTS_LOG"
        continue
    fi

    # Find the latest experiment directory
    LATEST_DIR=$(ls -td "$SCRIPT_DIR/experiments/rolling_"* 2>/dev/null | head -1)
    if [ -z "$LATEST_DIR" ]; then
        echo "ERROR: No experiment directory found" | tee -a "$RESULTS_LOG"
        continue
    fi

    # Find the window directory
    WINDOW_DIR=$(ls -td "$LATEST_DIR/window_"* 2>/dev/null | head -1)
    if [ -z "$WINDOW_DIR" ]; then
        echo "ERROR: No window directory found" | tee -a "$RESULTS_LOG"
        continue
    fi

    # Check verdict
    VERDICT="UNKNOWN"
    if [ -f "$WINDOW_DIR/robustness_report.json" ]; then
        VERDICT=$(python3 -c "import json; print(json.load(open('$WINDOW_DIR/robustness_report.json')).get('verdict', 'UNKNOWN'))")
    fi

    # Get metrics
    METRICS_SUMMARY=""
    if [ -f "$WINDOW_DIR/window_result.json" ]; then
        METRICS_SUMMARY=$(python3 -c "
import json
r = json.load(open('$WINDOW_DIR/window_result.json'))
vm = r.get('best_model', {}).get('val_metrics', {})
om = r.get('oos_metrics', {}).get('metrics', {})
print(f'Val: RankIC={vm.get(\"RankIC\",0):.4f} Sharpe={vm.get(\"sharpe\",0):.4f} net_Sharpe={vm.get(\"net_sharpe\",0):.4f}')
print(f'OOS: RankIC={om.get(\"RankIC\",0):.4f} Sharpe={om.get(\"sharpe\",0):.4f} net_Sharpe={om.get(\"net_sharpe\",0):.4f}')
")
    fi

    echo "" | tee -a "$RESULTS_LOG"
    echo "ATTEMPT $ATTEMPT RESULT:" | tee -a "$RESULTS_LOG"
    echo "  Verdict: $VERDICT" | tee -a "$RESULTS_LOG"
    echo "  $METRICS_SUMMARY" | tee -a "$RESULTS_LOG"
    echo "  Dir: $LATEST_DIR" | tee -a "$RESULTS_LOG"
    echo "  Finished: $(date)" | tee -a "$RESULTS_LOG"

    if [ "$VERDICT" = "ROBUST" ]; then
        echo "" | tee -a "$RESULTS_LOG"
        echo "========================================" | tee -a "$RESULTS_LOG"
        echo "ROBUST MODEL FOUND on attempt $ATTEMPT!" | tee -a "$RESULTS_LOG"
        echo "Experiment: $LATEST_DIR" | tee -a "$RESULTS_LOG"
        echo "========================================" | tee -a "$RESULTS_LOG"
        exit 0
    fi

    echo "Not ROBUST yet. Trying next direction..." | tee -a "$RESULTS_LOG"
done

echo "" | tee -a "$RESULTS_LOG"
echo "========================================" | tee -a "$RESULTS_LOG"
echo "Exhausted all $MAX_ATTEMPTS attempts without finding ROBUST model." | tee -a "$RESULTS_LOG"
echo "Review results in: $RESULTS_LOG" | tee -a "$RESULTS_LOG"
echo "========================================" | tee -a "$RESULTS_LOG"
exit 1
