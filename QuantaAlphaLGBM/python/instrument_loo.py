"""
Leave-one-instrument-out stability test.

Retrains the model N times (N = number of instruments), each time dropping
one instrument from training data, then evaluates on the FULL validation set
(all instruments). Measures:
  - Whether removing any single instrument from training destroys the signal
  - Whether the model is overfit to specific instruments' patterns
  - How stable predictions are across training universe perturbations

A robust model should produce similar validation RankIC regardless of
which instrument is dropped from training.
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

sys.path.insert(0, os.path.dirname(__file__))
from run_backtest import evaluate_factors


def _build_target(price_df: pd.DataFrame) -> pd.Series:
    close = price_df["$close"].copy()
    fwd_return = close.groupby(level="instrument").pct_change().shift(-1)
    fwd_return.name = "target"
    return fwd_return


def leave_one_instrument_out(
    model_dir: str,
    features_path: str,
    data_path: str,
    train_start: str,
    train_end: str,
    val_start: str,
    val_end: str,
    embargo_days: int = 21,
    baseline_rankic: float | None = None,
) -> dict:
    """
    Retrain the model N times, each time dropping one instrument from training.
    Evaluate each retrained model on the full validation set (all instruments).

    Returns:
        baseline_rankic: full model RankIC on validation
        instrument_results: {instrument: {rankic, diff, pct_change}}
        mean_loo_rankic: mean RankIC across all LOO retrains
        std_loo_rankic: std of RankIC across LOO retrains
        min_loo_rankic: worst case LOO RankIC
        fragile_instruments: instruments whose removal drops RankIC by >50%
        stability_score: 0-1, based on consistency of LOO RankICs
    """
    import lightgbm as lgb

    feature_df = pd.read_pickle(features_path)
    price_df = pd.read_pickle(data_path)
    target = _build_target(price_df)

    # Load training params
    summary_path = os.path.join(model_dir, "train_summary.json")
    with open(summary_path) as f:
        summary = json.load(f)

    lgb_params = summary.get("lgb_params", {
        "objective": "regression",
        "metric": "mae",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    })
    lgb_params["verbose"] = -1
    lgb_params["n_jobs"] = -1
    lgb_params["seed"] = 42
    n_estimators = summary.get("mean_best_iteration", 50)

    # Filter valid features
    ok_ratio = feature_df.notna().mean()
    keep = ok_ratio[ok_ratio >= 0.2].index.tolist()
    feature_df = feature_df[keep]
    feature_names = feature_df.columns.tolist()

    # Align features and target
    common_idx = feature_df.index.intersection(target.dropna().index)
    X_all = feature_df.loc[common_idx]
    y_all = target.loc[common_idx]
    dates_all = X_all.index.get_level_values("datetime")

    ts_train_start = pd.Timestamp(train_start)
    ts_train_end = pd.Timestamp(train_end)
    ts_val_start = pd.Timestamp(val_start)
    ts_val_end = pd.Timestamp(val_end)

    train_mask = (dates_all >= ts_train_start) & (dates_all <= ts_train_end)
    val_mask = (dates_all >= ts_val_start) & (dates_all <= ts_val_end)

    # Apply embargo on val
    if embargo_days > 0:
        val_dates_all = dates_all[val_mask].unique().sort_values()
        if len(val_dates_all) > embargo_days:
            val_embargo_end = val_dates_all[embargo_days - 1]
            val_mask = val_mask & (dates_all > val_embargo_end)

    X_train = X_all[train_mask]
    y_train = y_all[train_mask]
    X_val = X_all[val_mask]

    if len(X_train) < 100 or len(X_val) < 50:
        return {"stability_score": 0.0, "error": "Insufficient data"}

    # Get all instruments in training data
    all_instruments = X_train.index.get_level_values("instrument").unique().tolist()
    n_instruments = len(all_instruments)

    if n_instruments < 4:
        return {"stability_score": 0.0, "error": "Too few instruments"}

    print(f"  LOO instrument test: {n_instruments} instruments")

    # --- Baseline ---
    if baseline_rankic is None:
        dtrain = lgb.Dataset(X_train, label=y_train,
                             feature_name=feature_names, free_raw_data=False)
        full_model = lgb.train(lgb_params, dtrain, num_boost_round=n_estimators)
        full_preds = full_model.predict(X_val)
        full_pred_series = pd.Series(full_preds, index=X_val.index, name="prediction")
        full_metrics = evaluate_factors(full_pred_series.to_frame("prediction"), price_df)
        baseline_rankic = full_metrics.get("RankIC", 0.0)

    print(f"  Baseline RankIC (all instruments): {baseline_rankic:.6f}")

    # --- Leave-one-instrument-out ---
    instrument_results = {}
    loo_rankics = []

    for i, drop_inst in enumerate(all_instruments):
        # Remove this instrument from training only
        train_instruments = X_train.index.get_level_values("instrument")
        keep_mask = train_instruments != drop_inst
        X_train_loo = X_train[keep_mask]
        y_train_loo = y_train[keep_mask]

        if len(X_train_loo) < 100:
            continue

        dtrain_loo = lgb.Dataset(X_train_loo, label=y_train_loo,
                                 feature_name=feature_names, free_raw_data=False)
        model_loo = lgb.train(lgb_params, dtrain_loo, num_boost_round=n_estimators)

        # Evaluate on FULL validation set (all instruments)
        preds_loo = model_loo.predict(X_val)
        pred_series_loo = pd.Series(preds_loo, index=X_val.index, name="prediction")
        metrics_loo = evaluate_factors(pred_series_loo.to_frame("prediction"), price_df)
        rankic_loo = metrics_loo.get("RankIC", 0.0)

        diff = rankic_loo - baseline_rankic
        pct_change = (diff / abs(baseline_rankic) * 100) if abs(baseline_rankic) > 1e-8 else 0.0

        instrument_results[drop_inst] = {
            "rankic": round(rankic_loo, 6),
            "diff": round(diff, 6),
            "pct_change": round(pct_change, 2),
        }
        loo_rankics.append(rankic_loo)

        direction = "+" if diff >= 0 else ""
        print(f"    [{i+1}/{n_instruments}] Drop {drop_inst}: "
              f"RankIC={rankic_loo:.6f} ({direction}{pct_change:.1f}%)")

    if not loo_rankics:
        return {"stability_score": 0.0, "error": "No valid LOO iterations"}

    # --- Summary metrics ---
    loo_arr = np.array(loo_rankics)
    mean_loo = float(np.mean(loo_arr))
    std_loo = float(np.std(loo_arr))
    min_loo = float(np.min(loo_arr))

    # Fragile instruments: dropping them causes >50% RankIC decline
    fragile = [inst for inst, r in instrument_results.items() if r["pct_change"] < -50]

    # Sign flips: dropping the instrument causes RankIC to change sign
    sign_flips = [inst for inst, r in instrument_results.items()
                  if (baseline_rankic > 0 and r["rankic"] < 0)
                  or (baseline_rankic < 0 and r["rankic"] > 0)]

    # Stability score: based on coefficient of variation and sign consistency
    # All LOO RankICs should be positive and tightly clustered
    n_positive = sum(1 for r in loo_rankics if r > 0)
    positive_frac = n_positive / len(loo_rankics)

    cv_coeff = std_loo / abs(mean_loo) if abs(mean_loo) > 1e-8 else 999.0
    # Score: high when all positive and low variance
    stability_score = positive_frac * max(0.0, 1.0 - cv_coeff)
    stability_score = round(max(0.0, min(1.0, stability_score)), 4)

    result = {
        "baseline_rankic": round(baseline_rankic, 6),
        "n_instruments": n_instruments,
        "instrument_results": instrument_results,
        "mean_loo_rankic": round(mean_loo, 6),
        "std_loo_rankic": round(std_loo, 6),
        "min_loo_rankic": round(min_loo, 6),
        "fragile_instruments": fragile,
        "sign_flips": sign_flips,
        "positive_fraction": round(positive_frac, 4),
        "stability_score": stability_score,
    }

    print(f"\n  Instrument LOO summary:")
    print(f"    Mean LOO RankIC: {mean_loo:.6f} (std={std_loo:.6f})")
    print(f"    Min LOO RankIC: {min_loo:.6f}")
    print(f"    Positive fraction: {positive_frac:.0%}")
    print(f"    Fragile instruments (>50% drop): {fragile if fragile else 'none'}")
    print(f"    Sign flips: {sign_flips if sign_flips else 'none'}")
    print(f"    Stability score: {stability_score:.4f}")

    return result
