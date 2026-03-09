# QuantaAlphaLGBM

LLM-driven LightGBM factor model evolution for commodity futures. Uses Claude to generate and evolve sets of DSL factor expressions as features, trains LightGBM models, and evaluates predictions via RankIC and Sharpe with rolling walk-forward validation.

Read the full write-up: [QuantaAlpha LightGBM — Recursive Self-Improvement](https://saulius.io/blog/quanta-alpha-lgbm-recursive-self-improvement)

## Prerequisites

- Python 3.8+ (defaults to `/opt/anaconda3/envs/cct/bin/python` if available, otherwise `python3`)
- [Claude CLI](https://docs.anthropic.com/en/docs/claude-cli) (`claude` command available in PATH)
- Commodity futures CSV data in `../price_data/` (or set `FUTURES_CSV_DIR` in `config.env`)

### Python Dependencies

```
numpy
pandas
scipy
lightgbm
matplotlib
pyparsing
joblib
```

Install with:

```bash
pip install numpy pandas scipy lightgbm matplotlib pyparsing joblib
```

Or override the Python interpreter by setting `PYTHON` in `config.env` or as an environment variable.

## Quick Start

```bash
cd QuantaAlphaLGBM

# Full pipeline: Claude generates & evolves factors across rolling windows
./run.sh "commodity futures momentum and mean-reversion factors"

# Limit to 1 window (faster, good for testing)
./run.sh "your factor direction description" --max-windows 1
```

## Run Modes

### 1. `run.sh` — Full Claude-Driven Pipeline (Rolling Walk-Forward)

```bash
./run.sh "<direction>" [--max-windows N]
```

- **Direction** (required): A text prompt describing the type of factors Claude should generate (e.g., "cross-sectional mean-reversion with volatility signals")
- **`--max-windows`** (optional): Maximum number of rolling windows to evaluate (default: 5)

**What it does per window:**
1. Prepare data from CSV files into `daily_pv.pkl`
2. Claude generates an initial population of factor sets
3. Evolve factor sets over multiple rounds (mutation + crossover)
4. Select the best model by shrinkage-adjusted RankIC
5. Run robustness & FDR checks (permutation test, deflated Sharpe, subsample stability, etc.)
6. Out-of-sample backtest
7. Generate a rolling report (`rolling_report.md`)

**Rolling windows** shift by 1 year. Default config:
- Train: 7 years, Val: 2 years, OOS: 1 year
- Data range: 2016–2025
- Example: Train 2016–2022, Val 2023–2024, OOS 2025

### 2. `run_manual.sh` — Manual Factor Sets (No Claude)

```bash
./run_manual.sh
```

Bypasses Claude generation entirely. Creates 8 individuals with predefined factor families (momentum, mean-reversion, volatility, skewness, etc.) using different lookback combinations. Useful for:
- Testing the pipeline without Claude API access
- Benchmarking known factor templates
- Quick iteration on factor definitions

Uses fixed date splits: Train 2016–2022, Val 2023–2024, OOS 2025.

### 3. `run_manual_v2.sh` — Manual Factors v2

```bash
MANUAL_SEED=42 ./run_manual_v2.sh
```

Similar to `run_manual.sh` but includes additional factor families (volume trend, price acceleration) with dual-lookback parameters. Set `MANUAL_SEED` to control randomization of lookback assignments.

### 4. `run_until_robust.sh` — Automated Search for Robust Models

```bash
./run_until_robust.sh [max_attempts]
```

Iterates through a list of pre-defined direction prompts, running `run.sh` for each until a model receives a **ROBUST** verdict from the robustness tests. Default: up to 10 attempts. Logs all results to `experiments/robust_search_log.txt`.

## Configuration

All settings are in `config.env`. Environment variables set before invocation take precedence.

| Variable | Default | Description |
|---|---|---|
| `FUTURES_CSV_DIR` | `../price_data` | Path to commodity futures CSV files |
| `CLAUDE_MODEL` | `opus` | Claude model for factor generation |
| `EMBARGO_DAYS` | `21` | Minimum embargo days between train/val/OOS |
| `INSTRUMENTS` | 13 futures | Comma-separated list of instrument codes |
| `POPULATION_SIZE` | `8` | Number of individuals in population |
| `INITIAL_FACTOR_COUNT` | `12` | Factors per individual |
| `MAX_EVOLUTION_ROUNDS` | `4` | Evolution rounds per window |
| `MUTATIONS_PER_ROUND` | `6` | Mutation offspring per round |
| `CROSSOVERS_PER_ROUND` | `2` | Crossover offspring per round |
| `KEEP_TOP_K` | `4` | Survivors after selection |
| `N_PERMS` | `1000` | Permutation test iterations |
| `SKIP_ROBUSTNESS` | (unset) | Set to `1` to skip robustness tests |
| `PORTFOLIO_LONG` | `4` | Number of long positions |
| `PORTFOLIO_SHORT` | `4` | Number of short positions |
| `LGBM_NUM_LEAVES` | `12` | LightGBM num_leaves |
| `LGBM_LEARNING_RATE` | `0.01` | LightGBM learning rate |
| `LGBM_N_ESTIMATORS` | `500` | LightGBM boosting rounds |
| `LGBM_SUBSAMPLE` | `0.7` | LightGBM row subsampling |
| `LGBM_COLSAMPLE` | `0.5` | LightGBM column subsampling |

Override any setting via environment variable:

```bash
POPULATION_SIZE=12 MAX_EVOLUTION_ROUNDS=6 ./run.sh "your direction"
```

## Output Structure

```
experiments/rolling_YYYYMMDD_HHMMSS/
  rolling_config.json          # Snapshot of all settings
  rolling_report.json / .md    # Aggregate results across windows
  daily_pv.pkl                 # Prepared price/volume data
  window_1_2016_2022/
    population.json            # All individuals with metrics
    best_model.json            # Selected best model
    robustness_report.json     # Robustness verdict + test results
    oos_metrics.json           # Out-of-sample backtest results
    window_result.json         # Combined window result
    individuals/
      ind_0/                   # Initial individual
        factors.json           # Factor DSL expressions
        feature_matrix.pkl     # Computed features
        model.pkl              # Trained LightGBM model
        val_metrics.json       # Validation metrics
        feature_importances.json
      mutation_r1_m0/          # Mutation from round 1
      crossover_r1_c0/         # Crossover from round 1
```

## Robustness Verdicts

After selecting the best model, robustness tests determine a verdict:

- **ROBUST**: Passes all checks — permutation test (p<0.05), CV consistency (≥66%), subsample stability (>0.5), no fragile features, etc.
- **MARGINAL**: Passes basic checks — CV consistency (≥50%), permutation test (p<0.10)
- **UNSTABLE**: Fails basic checks

## Pipeline Scripts (Internal)

These are called by the main run scripts and generally don't need to be run directly:

| Script | Purpose |
|---|---|
| `scripts/01_prepare_data.sh` | Prepare `daily_pv.pkl` from CSV data |
| `scripts/02_generate_initial.sh` | Claude generates initial factor population |
| `scripts/03_evolve_round.sh` | One evolution round: mutation + crossover + evaluate |
| `scripts/04_select_best.sh` | Select best model from population |
| `scripts/05a_robustness.sh` | Run robustness & FDR checks |
| `scripts/05_oos_backtest.sh` | Out-of-sample backtest on best model |
| `scripts/lib.sh` | Shared utilities (logging, Claude prompt helper) |

## Resume Support

`run.sh` supports resuming interrupted runs. Each completed window is marked with a `COMPLETE` file. Re-running the same experiment directory will skip completed windows and continue from where it left off.
