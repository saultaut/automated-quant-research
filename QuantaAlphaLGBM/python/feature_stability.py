"""
Leave-one-out feature stability test.

Retrains the model N times (N = number of features), each time dropping
one feature. Measures:
  - How much RankIC drops when each feature is removed
  - Whether performance is concentrated in 1-2 features (fragile)
  - What fraction of features contribute positively

A robust model should degrade gracefully — no single feature removal
should destroy the signal entirely.
"""

import json
import os
import pickle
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


def leave_one_out_features(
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
    Retrain the model N times, each time dropping one feature.

    Returns:
        baseline_rankic: full model RankIC on validation
        feature_contributions: {feature_name: {rankic_without, contribution, pct_drop}}
        concentration: fraction of total RankIC explained by top-1 feature
        fragile_features: features whose removal drops RankIC by >50%
        n_positive_contributors: features whose removal hurts performance
        stability_score: 0-1, higher means more robust to feature removal
    """
    import lightgbm as lgb

    feature_df = pd.read_pickle(features_path)
    price_df = pd.read_pickle(data_path)
    target = _build_target(price_df)

    # Load training params from train_summary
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

    # Filter valid features (same as train_lgbm)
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

    # --- Baseline: full model ---
    if baseline_rankic is None:
        dtrain = lgb.Dataset(X_train, label=y_train,
                             feature_name=feature_names, free_raw_data=False)
        full_model = lgb.train(lgb_params, dtrain, num_boost_round=n_estimators)
        full_preds = full_model.predict(X_val)
        full_pred_series = pd.Series(full_preds, index=X_val.index, name="prediction")
        full_metrics = evaluate_factors(full_pred_series.to_frame("prediction"), price_df)
        baseline_rankic = full_metrics.get("RankIC", 0.0)

    print(f"  Baseline RankIC (all {len(feature_names)} features): {baseline_rankic:.6f}")

    # --- Leave-one-out ---
    contributions = {}
    for i, drop_feature in enumerate(feature_names):
        remaining = [f for f in feature_names if f != drop_feature]
        if len(remaining) < 2:
            continue

        X_train_loo = X_train[remaining]
        X_val_loo = X_val[remaining]

        dtrain_loo = lgb.Dataset(X_train_loo, label=y_train,
                                 feature_name=remaining, free_raw_data=False)
        model_loo = lgb.train(lgb_params, dtrain_loo, num_boost_round=n_estimators)

        preds_loo = model_loo.predict(X_val_loo)
        pred_series_loo = pd.Series(preds_loo, index=X_val_loo.index, name="prediction")
        metrics_loo = evaluate_factors(pred_series_loo.to_frame("prediction"), price_df)
        rankic_without = metrics_loo.get("RankIC", 0.0)

        # Contribution = how much RankIC drops when this feature is removed
        contribution = baseline_rankic - rankic_without
        pct_drop = (contribution / abs(baseline_rankic) * 100) if abs(baseline_rankic) > 1e-8 else 0.0

        contributions[drop_feature] = {
            "rankic_without": round(rankic_without, 6),
            "contribution": round(contribution, 6),
            "pct_drop": round(pct_drop, 2),
        }

        status = "+" if contribution > 0 else "-"
        print(f"    [{i+1}/{len(feature_names)}] Drop {drop_feature}: "
              f"RankIC={rankic_without:.6f} ({status}{abs(pct_drop):.1f}%)")

    # --- Compute summary metrics ---
    contribs = [v["contribution"] for v in contributions.values()]
    pct_drops = [v["pct_drop"] for v in contributions.values()]

    # Features whose removal hurts (positive contribution)
    n_positive = sum(1 for c in contribs if c > 0)

    # Fragile features: removal drops RankIC by >50%
    fragile = [name for name, v in contributions.items() if v["pct_drop"] > 50]

    # Concentration: what % of baseline RankIC does the top-1 contributor explain?
    if contribs:
        max_contribution = max(contribs)
        concentration = max_contribution / abs(baseline_rankic) if abs(baseline_rankic) > 1e-8 else 0.0
    else:
        concentration = 0.0

    # Features whose removal actually improves RankIC (noise features)
    n_noise = sum(1 for c in contribs if c < -0.001)

    # Stability score: higher is better
    # Based on: fraction of non-fragile features + breadth of contribution
    n_features = len(feature_names)
    fragile_penalty = len(fragile) / n_features if n_features > 0 else 0
    breadth_bonus = n_positive / n_features if n_features > 0 else 0
    concentration_penalty = min(concentration, 1.0)

    # Score: 1.0 = perfectly stable (no fragile features, broad contribution)
    # Penalize heavily for fragile features and concentration
    stability_score = max(0.0, breadth_bonus - fragile_penalty - 0.5 * concentration_penalty)
    stability_score = min(1.0, stability_score)

    result = {
        "baseline_rankic": round(baseline_rankic, 6),
        "n_features": n_features,
        "feature_contributions": contributions,
        "n_positive_contributors": n_positive,
        "n_noise_features": n_noise,
        "fragile_features": fragile,
        "concentration": round(concentration, 4),
        "stability_score": round(stability_score, 4),
    }

    print(f"\n  Feature stability summary:")
    print(f"    Positive contributors: {n_positive}/{n_features}")
    print(f"    Noise features: {n_noise}")
    print(f"    Fragile features (>50% drop): {fragile if fragile else 'none'}")
    print(f"    Top-1 concentration: {concentration:.1%}")
    print(f"    Stability score: {stability_score:.4f}")

    return result
