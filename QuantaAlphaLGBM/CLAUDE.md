# QuantaAlphaLGBM

LLM-driven LightGBM factor model evolution for commodity futures. Uses Claude to generate and evolve sets of DSL factor expressions as features, trains LightGBM models on those features, and evaluates predictions via RankIC and Sharpe. Rolling walk-forward validation across multiple time windows.

## Pipeline Flow (per rolling window)

```
Window: Train 2016-2022, Val 2023-2024, OOS 2025
  1. Prepare data                   (prepare_data.py)
  2. Generate initial population    (02_generate_initial.sh)
     - Claude creates POPULATION_SIZE individuals, each with ~12 factor expressions
     - compute_factors -> train_lgbm (with CV) -> evaluate_model on validation
  3. Evolution rounds (x3)          (03_evolve_round.sh)
     - Claude: mutations + crossovers on factor sets
     - Evaluate each new individual
     - Selection: keep top K by validation RankIC
  4. Select best model              (04_select_best.sh)
  5. Robustness & FDR checks        (05a_robustness.sh)
     - Permutation test, Deflated Sharpe, subsample stability, decay analysis
     - CV consistency from training CV folds
     - Verdict: ROBUST / MARGINAL / UNSTABLE
  6. OOS backtest                   (05_oos_backtest.sh)
  7. Report results (with verdict)
```

## Running

```bash
cd QuantaAlphaLGBM
./run.sh "commodity futures momentum and mean-reversion factors"
./run.sh "your direction" --max-windows 1
```

## What Gets Evolved

An "individual" = a list of ~12 factor DSL expressions. When evaluated:
1. All expressions are computed into a feature matrix (instrument x date x N_factors)
2. LightGBM is trained: features=factor values, target=next-day return
3. Model predicts on validation period
4. RankIC of predictions = fitness score

Mutation: Claude analyzes feature importances + metrics, modifies 1-3 factors.
Crossover: Claude combines two parents' factor sets, keeping high-importance factors.

## Configuration

`config.env` controls:
- `EMBARGO_DAYS=21` - Minimum embargo days (actual = max of this and max factor lookback)
- `POPULATION_SIZE=8` - Number of individuals in population
- `INITIAL_FACTOR_COUNT=12` - Factors per individual
- `MAX_EVOLUTION_ROUNDS=4` - Evolution rounds per window
- `MUTATIONS_PER_ROUND=6` / `CROSSOVERS_PER_ROUND=2` - Offspring per round
- `KEEP_TOP_K=4` - Survivors per selection
- `N_PERMS=1000` - Permutation test iterations for robustness checks
- `SKIP_ROBUSTNESS=1` - Set to skip robustness tests (faster iteration)
- `PORTFOLIO_LONG` / `PORTFOLIO_SHORT` - Number of long/short positions in the L/S portfolio (read by `run_backtest.py` via env vars, fallback default=4)
- `LGBM_*` - LightGBM hyperparameters
- `ROLLING_*` - Window sizes

### Portfolio Size & min_instruments Interaction

`PORTFOLIO_LONG` and `PORTFOLIO_SHORT` control how many instruments to buy/sell. These must be consistent with the number of instruments in `INSTRUMENTS`:
- With 16 instruments → use `PORTFOLIO_LONG=4, PORTFOLIO_SHORT=4`
- With 8 instruments → use `PORTFOLIO_LONG=2, PORTFOLIO_SHORT=2`
- Avoid 1L/1S — maximally concentrated, amplifies noise and selection bias

`run_backtest.py` has a `min_instruments` parameter (default=3) that skips days with fewer instruments when computing IC/RankIC. This matters for the **subsample stability test**, which splits instruments into random halves. The halves must have ≥ `min_instruments` instruments or the test silently returns 0. Rule of thumb: need at least `2 × min_instruments` total instruments for subsample stability to work. With 16 instruments (halves of 8), `min_instruments=3` works well.

## Dynamic Embargo

The pipeline detects the max lookback window across all factor DSL expressions in each individual (e.g. `TS_STD($close, 60)` → 60 days). The effective embargo is `max(EMBARGO_DAYS, max_lookback)`. This prevents information leakage at train→val, val→OOS, and CV fold boundaries when factors use long lookback windows.

Applied in:
- `train_lgbm.py` — skips first N val days; CV folds use effective embargo
- `oos_backtest.py` — skips first N OOS days
- Shell scripts compute effective embargo from `factor_status.json`

## Model Selection (Step 4)

`select_best_model.py` uses **shrinkage-adjusted RankIC** to reduce validation overfitting:
- Blended score = 50% val RankIC + 50% mean CV RankIC
- This penalizes models that got lucky on validation but were weak during cross-validation
- Secondary sort key: val Sharpe

## Robustness & FDR Checks (Step 5)

After selecting the best model, `robustness_tests.py` evaluates the model's validation predictions:

1. **Permutation test** — Shuffles prediction date labels N times (default 1000). If real RankIC isn't in top 5% of null distribution, signal is indistinguishable from noise.
2. **Deflated Sharpe Ratio** (Bailey & Lopez de Prado 2014) — Adjusts observed Sharpe for number of viable individuals tested. More individuals tested → higher bar.
3. **Instrument subsample stability** — Splits instruments into random halves 20 times, computes RankIC on each half. Measures whether signal is broad-based or concentrated.
4. **Factor decay curve** — RankIC at horizons [1, 2, 5, 10, 20] days. Real signals decay smoothly; noise is erratic.
5. **CV consistency** — Fraction of internal CV folds with positive val RankIC, plus min/mean CV RankIC magnitude.
6. **Temporal stability** — Splits validation dates into halves + random date partitions. Tests signal consistency across time (not just instruments).
7. **Validation inflation** — Ratio of val RankIC to mean CV RankIC. High ratio (>3x) indicates the model was selected for fitting the val period, not for a genuine signal.
8. **RankICIR** — Consistency of daily information coefficient. Low RankICIR means noisy daily IC, predicting poor OOS.
9. **Feature stability (LOO)** — Retrains model N times, each time dropping one feature. Identifies fragile features (>50% RankIC drop on removal) and concentration risk. A robust model degrades gracefully.
10. **Instrument LOO** — Retrains model N times, each time dropping one instrument from training. Evaluates on full validation set. If dropping any single instrument flips the RankIC sign, the model is overfit to that instrument's patterns.

### Verdicts

- **ROBUST**: cv_consistency >= 0.66 AND perm_p < 0.05 AND subsample_stability > 0.5 AND val_net_sharpe > 0.3 AND val_inflation < 3.0 AND min_cv_rankic > -0.01 AND RankICIR > 0.05 AND temporal_stability > 0.5 AND no fragile features AND no instrument sign flips
- **MARGINAL**: cv_consistency >= 0.5 AND perm_p < 0.10
- **UNSTABLE**: everything else

### Standalone Usage

```bash
# Run robustness on an existing window
python3 python/robustness_tests.py \
  --best-model window_dir/best_model.json \
  --population window_dir/population.json \
  --data window_dir/daily_pv.pkl \
  --val-start 2022-01-01 --val-end 2022-12-31 \
  --embargo-days 21 --n-perms 1000 \
  --out window_dir/robustness_report.json

# Skip robustness (faster, for debugging)
python3 python/robustness_tests.py \
  --best-model window_dir/best_model.json \
  --population window_dir/population.json \
  --data window_dir/daily_pv.pkl \
  --val-start 2022-01-01 --val-end 2022-12-31 \
  --skip-robustness \
  --out window_dir/robustness_report.json
```

## Key Files

- `run.sh` - Main entry point (rolling walk-forward orchestrator)
- `python/compute_factors.py` - Batch compute DSL expressions into feature matrix; detects max lookback
- `python/train_lgbm.py` - Train LightGBM with purged time-series CV and val embargo
- `python/evaluate_model.py` - Evaluate model predictions via `evaluate_factors()`
- `python/population_manager.py` - Population CRUD (init, add, get-parents, select)
- `python/select_best_model.py` - Pick best model by validation RankIC
- `python/robustness_tests.py` - Robustness & FDR checks orchestrator
- `python/deflated_sharpe.py` - Deflated Sharpe Ratio (multiple testing adjustment)
- `python/permutation_test.py` - Permutation test for signal significance
- `python/subsample_test.py` - Instrument subsample stability test
- `python/temporal_stability.py` - Temporal subsample stability test (val half-split + random date splits)
- `python/feature_stability.py` - Leave-one-out feature stability test (fragility + concentration)
- `python/instrument_loo.py` - Leave-one-instrument-out stability test (training universe robustness)
- `python/decay_analysis.py` - Factor decay curve analysis
- `python/oos_backtest.py` - OOS evaluation of best model (with embargo)
- `python/run_backtest.py` - Factor evaluation engine (IC, RankIC, Sharpe, etc.)
- `python/expr_parser.py` - DSL expression parser
- `python/function_lib.py` - DSL operator implementations

## Output Structure

```
experiments/rolling_TIMESTAMP/
  rolling_config.json
  rolling_report.json / .md
  daily_pv.pkl
  window_1_2016_2021/
    population.json          # All individuals with metrics
    best_model.json          # Selected best model
    robustness_report.json   # Robustness tests + verdict
    oos_metrics.json         # OOS backtest results
    window_result.json       # Combined window result (includes verdict)
    individuals/
      ind_0/                 # Initial individual 0
        factors.json         # Factor expressions
        factor_status.json   # {factors: {name: status}, max_lookback: N}
        feature_matrix.pkl   # Computed features
        model.pkl            # Trained LightGBM
        cv_metrics.json      # Per-fold CV metrics
        val_predictions.pkl  # Validation predictions
        val_metrics.json     # Validation metrics
        feature_importances.json
      mutation_r1_m0/        # Mutation round 1, mutation 0
      crossover_r1_c0/       # Crossover round 1, crossover 0
```

## Time-Series CV (within training)

For a 2016-2022 training window, 3 expanding folds:

| Fold | Train      | CV-Val (after embargo) |
|------|------------|----------------------|
| 1    | 2016-2019  | 2020                 |
| 2    | 2016-2020  | 2021                 |
| 3    | 2016-2021  | 2022                 |

Embargo between train and CV-val = `max(EMBARGO_DAYS, max_factor_lookback)` trading days.

## Verification

```bash
# Test compute_factors (check nested schema + max_lookback)
python3 python/compute_factors.py \
  --factors test_factors.json --data daily_pv.pkl --out-dir /tmp/test
python3 -c "import json; d=json.load(open('/tmp/test/factor_status.json')); print('max_lookback:', d['max_lookback'], 'n_ok:', sum(1 for v in d['factors'].values() if v=='ok'))"

# Test train_lgbm (check val embargo in output)
python3 python/train_lgbm.py \
  --features /tmp/test/feature_matrix.pkl --data daily_pv.pkl --out-dir /tmp/test \
  --train-start 2016-01-01 --train-end 2021-12-31 \
  --val-start 2022-01-01 --val-end 2022-12-31 \
  --embargo-days 60

# Test robustness (standalone, fast)
python3 python/robustness_tests.py \
  --best-model window_dir/best_model.json \
  --population window_dir/population.json \
  --data window_dir/daily_pv.pkl \
  --val-start 2022-01-01 --val-end 2022-12-31 \
  --n-perms 100 \
  --out /tmp/robustness.json

# End-to-end first window
./run.sh "commodity futures momentum and mean-reversion factors" --max-windows 1
```
