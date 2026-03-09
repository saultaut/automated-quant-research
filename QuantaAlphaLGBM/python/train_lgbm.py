"""
Train LightGBM model on factor features with purged time-series CV.

CLI: python3 train_lgbm.py --features feature_matrix.pkl --data daily_pv.pkl --out-dir DIR
     --train-start YYYY-MM-DD --train-end YYYY-MM-DD
     --val-start YYYY-MM-DD --val-end YYYY-MM-DD
     [--embargo-days 21]
     [--num-leaves 31] [--learning-rate 0.05] [--n-estimators 500]
     [--subsample 0.8] [--colsample 0.8]

Outputs:
  - model.pkl: trained LightGBM model
  - cv_metrics.json: per-fold CV metrics
  - feature_importances.json: {factor_name: importance_score}
  - val_predictions.pkl: predictions on validation period (Series, same index as data)
  - train_summary.json: summary of training
"""

import argparse
import json
import os
import pickle
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)


def _build_target(price_df: pd.DataFrame) -> pd.Series:
    """Next-day forward return (same as run_backtest.py:44)."""
    close = price_df["$close"].copy()
    fwd_return = close.groupby(level="instrument").pct_change().shift(-1)
    fwd_return.name = "target"
    return fwd_return


def _filter_valid_features(feature_df: pd.DataFrame, min_ok_ratio: float = 0.2) -> pd.DataFrame:
    """Drop columns that are >80% NaN."""
    ok_ratio = feature_df.notna().mean()
    keep = ok_ratio[ok_ratio >= min_ok_ratio].index.tolist()
    dropped = [c for c in feature_df.columns if c not in keep]
    if dropped:
        print(f"  Dropped {len(dropped)} features with >{(1-min_ok_ratio)*100:.0f}% NaN: {dropped[:5]}...")
    return feature_df[keep]


def _make_folds(dates: pd.DatetimeIndex, train_start: pd.Timestamp,
                train_end: pd.Timestamp, embargo_days: int) -> list:
    """
    Expanding time-series CV folds within the train period.
    E.g., for 2016-2021:
      Fold 1: Train 2016-2018, CV-Val 2019
      Fold 2: Train 2016-2019, CV-Val 2020
      Fold 3: Train 2016-2020, CV-Val 2021
    """
    all_years = sorted(set(dates.year))
    start_year = train_start.year
    end_year = train_end.year
    train_years = [y for y in all_years if start_year <= y <= end_year]

    if len(train_years) < 4:
        print(f"  WARNING: Only {len(train_years)} years available, need >=4 for CV. Using single fold.")
        mid = train_years[len(train_years) // 2]
        return [{"fold_train_end_year": mid - 1, "fold_val_year": mid}]

    # Use last 3 years as validation years for 3 expanding folds
    folds = []
    n_val_years = min(3, len(train_years) - 1)
    val_years = train_years[-n_val_years:]

    for val_year in val_years:
        folds.append({
            "fold_train_end_year": val_year - 1,
            "fold_val_year": val_year,
        })

    return folds


def train_lgbm(features_path: str, data_path: str, out_dir: str,
               train_start: str, train_end: str,
               val_start: str, val_end: str,
               embargo_days: int = 21,
               num_leaves: int = 31, learning_rate: float = 0.05,
               n_estimators: int = 500, subsample: float = 0.8,
               colsample: float = 0.8) -> None:
    import lightgbm as lgb

    os.makedirs(out_dir, exist_ok=True)

    feature_df = pd.read_pickle(features_path)
    price_df = pd.read_pickle(data_path)
    target = _build_target(price_df)

    # Filter valid features
    feature_df = _filter_valid_features(feature_df)

    if feature_df.shape[1] < 3:
        print("ERROR: Too few valid features (<3). Aborting.")
        _write_failure(out_dir, "Too few valid features")
        return

    feature_names = feature_df.columns.tolist()
    print(f"Training with {len(feature_names)} features")

    # Align features and target
    common_idx = feature_df.index.intersection(target.dropna().index)
    X_all = feature_df.loc[common_idx]
    y_all = target.loc[common_idx]

    dates_all = X_all.index.get_level_values("datetime")

    # Split into train and validation periods
    ts_train_start = pd.Timestamp(train_start)
    ts_train_end = pd.Timestamp(train_end)
    ts_val_start = pd.Timestamp(val_start)
    ts_val_end = pd.Timestamp(val_end)

    train_mask = (dates_all >= ts_train_start) & (dates_all <= ts_train_end)
    val_mask = (dates_all >= ts_val_start) & (dates_all <= ts_val_end)

    # Skip first embargo_days trading days of val period to prevent train→val leakage
    if embargo_days > 0:
        val_dates_all = dates_all[val_mask].unique().sort_values()
        if len(val_dates_all) > embargo_days:
            val_embargo_end = val_dates_all[embargo_days - 1]
            val_mask = val_mask & (dates_all > val_embargo_end)
            print(f"Val embargo: skipping first {embargo_days} trading days (up to {val_embargo_end.date()})")

    X_train_full = X_all[train_mask]
    y_train_full = y_all[train_mask]
    X_val = X_all[val_mask]
    y_val = y_all[val_mask]

    print(f"Train period: {train_start} to {train_end}, rows={len(X_train_full)}")
    print(f"Val period: {val_start} to {val_end}, rows={len(X_val)}")

    # ----------------------------
    # Time-series CV within train period
    # ----------------------------
    train_dates = X_train_full.index.get_level_values("datetime").unique().sort_values()
    folds = _make_folds(train_dates, ts_train_start, ts_train_end, embargo_days)

    lgb_params = {
        "objective": "regression",
        "metric": "mae",
        "num_leaves": num_leaves,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "colsample_bytree": colsample,
        "verbose": -1,
        "n_jobs": -1,
        "seed": 42,
    }

    cv_results = []
    best_iterations = []

    for fold_idx, fold in enumerate(folds):
        fold_train_end = pd.Timestamp(f"{fold['fold_train_end_year']}-12-31")
        fold_val_start_raw = pd.Timestamp(f"{fold['fold_val_year']}-01-01")
        fold_val_end = pd.Timestamp(f"{fold['fold_val_year']}-12-31")

        fold_train_dates = train_dates[train_dates <= fold_train_end]
        fold_val_dates_all = train_dates[(train_dates >= fold_val_start_raw) & (train_dates <= fold_val_end)]

        # Apply embargo
        if len(fold_val_dates_all) > embargo_days:
            fold_val_dates = fold_val_dates_all[embargo_days:]
        else:
            fold_val_dates = fold_val_dates_all

        ft_mask = X_train_full.index.get_level_values("datetime").isin(fold_train_dates)
        fv_mask = X_train_full.index.get_level_values("datetime").isin(fold_val_dates)

        X_ft = X_train_full[ft_mask]
        y_ft = y_train_full[ft_mask]
        X_fv = X_train_full[fv_mask]
        y_fv = y_train_full[fv_mask]

        if len(X_ft) < 100 or len(X_fv) < 50:
            print(f"  Fold {fold_idx}: skipping (train={len(X_ft)}, val={len(X_fv)})")
            continue

        print(f"  Fold {fold_idx}: train={len(X_ft)} rows (up to {fold['fold_train_end_year']}), "
              f"val={len(X_fv)} rows ({fold['fold_val_year']})")

        dtrain = lgb.Dataset(X_ft, label=y_ft, feature_name=feature_names, free_raw_data=False)
        dval = lgb.Dataset(X_fv, label=y_fv, feature_name=feature_names, free_raw_data=False)

        callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=False)]
        model_cv = lgb.train(
            lgb_params,
            dtrain,
            num_boost_round=n_estimators,
            valid_sets=[dval],
            callbacks=callbacks,
        )

        best_iter = model_cv.best_iteration if model_cv.best_iteration > 0 else n_estimators
        best_iterations.append(best_iter)

        # Evaluate fold: RankIC on CV validation
        preds_fv = model_cv.predict(X_fv)
        fold_pred_series = pd.Series(preds_fv, index=X_fv.index, name="pred")
        fold_ic = _compute_rank_ic(fold_pred_series, y_fv)

        cv_results.append({
            "fold": fold_idx,
            "fold_train_end_year": fold["fold_train_end_year"],
            "fold_val_year": fold["fold_val_year"],
            "best_iteration": best_iter,
            "val_mae": float(model_cv.best_score.get("valid_0", {}).get("l1", 0)),
            "val_rank_ic": fold_ic,
        })
        print(f"    best_iter={best_iter}, val_RankIC={fold_ic:.4f}")

    if not best_iterations:
        print("ERROR: No valid CV folds. Aborting.")
        _write_failure(out_dir, "No valid CV folds")
        return

    # ----------------------------
    # Train final model on full train period
    # ----------------------------
    mean_best_iter = max(int(np.mean(best_iterations)), 50)
    print(f"\nTraining final model: n_estimators={mean_best_iter} (mean of CV)")

    dtrain_full = lgb.Dataset(X_train_full, label=y_train_full,
                              feature_name=feature_names, free_raw_data=False)

    final_model = lgb.train(
        lgb_params,
        dtrain_full,
        num_boost_round=mean_best_iter,
    )

    # Feature importances
    importances_raw = final_model.feature_importance(importance_type="gain")
    importance_sum = importances_raw.sum()
    if importance_sum > 0:
        importances_norm = importances_raw / importance_sum
    else:
        importances_norm = importances_raw
    feature_importances = {name: round(float(imp), 6) for name, imp in zip(feature_names, importances_norm)}

    # ----------------------------
    # Predict on validation period
    # ----------------------------
    if len(X_val) > 0:
        val_preds = final_model.predict(X_val)
        val_pred_series = pd.Series(val_preds, index=X_val.index, name="prediction")
    else:
        val_pred_series = pd.Series(dtype=float, name="prediction")

    # ----------------------------
    # Save outputs
    # ----------------------------
    with open(os.path.join(out_dir, "model.pkl"), "wb") as f:
        pickle.dump(final_model, f)

    with open(os.path.join(out_dir, "cv_metrics.json"), "w") as f:
        json.dump(cv_results, f, indent=2)

    with open(os.path.join(out_dir, "feature_importances.json"), "w") as f:
        json.dump(feature_importances, f, indent=2)

    val_pred_series.to_pickle(os.path.join(out_dir, "val_predictions.pkl"))

    train_summary = {
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "n_train_rows": len(X_train_full),
        "n_val_rows": len(X_val),
        "n_cv_folds": len(cv_results),
        "mean_best_iteration": mean_best_iter,
        "lgb_params": {k: v for k, v in lgb_params.items() if k != "verbose"},
    }
    with open(os.path.join(out_dir, "train_summary.json"), "w") as f:
        json.dump(train_summary, f, indent=2)

    print(f"\nAll outputs written to {out_dir}")


def _compute_rank_ic(preds: pd.Series, targets: pd.Series) -> float:
    """Compute mean daily RankIC (Spearman correlation)."""
    merged = pd.DataFrame({"pred": preds, "target": targets}).dropna()
    if merged.empty:
        return 0.0

    daily_ic = merged.groupby(level="datetime").apply(
        lambda g: g["pred"].corr(g["target"], method="spearman") if len(g) >= 5 else np.nan
    ).dropna()

    return round(float(daily_ic.mean()), 6) if len(daily_ic) > 0 else 0.0


def _write_failure(out_dir: str, reason: str) -> None:
    """Write failure markers for all outputs."""
    with open(os.path.join(out_dir, "cv_metrics.json"), "w") as f:
        json.dump([], f)
    with open(os.path.join(out_dir, "feature_importances.json"), "w") as f:
        json.dump({}, f)
    with open(os.path.join(out_dir, "train_summary.json"), "w") as f:
        json.dump({"error": reason}, f, indent=2)
    pd.Series(dtype=float, name="prediction").to_pickle(
        os.path.join(out_dir, "val_predictions.pkl"))


def main():
    parser = argparse.ArgumentParser(description="Train LightGBM on factor features")
    parser.add_argument("--features", required=True, help="Path to feature_matrix.pkl")
    parser.add_argument("--data", required=True, help="Path to daily_pv.pkl")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--train-start", required=True, help="Train start date (YYYY-MM-DD)")
    parser.add_argument("--train-end", required=True, help="Train end date (YYYY-MM-DD)")
    parser.add_argument("--val-start", required=True, help="Validation start date (YYYY-MM-DD)")
    parser.add_argument("--val-end", required=True, help="Validation end date (YYYY-MM-DD)")
    parser.add_argument("--embargo-days", type=int, default=21, help="Embargo days between train and val folds")
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample", type=float, default=0.8)
    args = parser.parse_args()

    train_lgbm(
        features_path=args.features,
        data_path=args.data,
        out_dir=args.out_dir,
        train_start=args.train_start,
        train_end=args.train_end,
        val_start=args.val_start,
        val_end=args.val_end,
        embargo_days=args.embargo_days,
        num_leaves=args.num_leaves,
        learning_rate=args.learning_rate,
        n_estimators=args.n_estimators,
        subsample=args.subsample,
        colsample=args.colsample,
    )


if __name__ == "__main__":
    main()
