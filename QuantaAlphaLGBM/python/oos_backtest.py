"""
Out-of-sample backtest for best LightGBM model.

CLI: python3 oos_backtest.py --best-model best_model.json --data daily_pv.pkl
     --oos-start YYYY-MM-DD --oos-end YYYY-MM-DD
     [--embargo-days 21] --out oos_metrics.json

Loads best model's factors, recomputes features for OOS period,
loads trained model, predicts, evaluates via evaluate_factors().
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_backtest import evaluate_factors
from compute_factors import compute_factors as compute_factors_fn


def oos_backtest(best_model_path: str, data_path: str,
                 oos_start: str, oos_end: str,
                 embargo_days: int, out_path: str) -> None:

    with open(best_model_path) as f:
        best = json.load(f)

    if best.get("status") != "ok":
        print("No valid best model. Writing empty OOS metrics.")
        _write_empty(out_path, oos_start, oos_end)
        return

    model_dir = best["model_dir"]
    factors = best["factors"]
    model_pkl_path = os.path.join(model_dir, "model.pkl")

    if not os.path.exists(model_pkl_path):
        print(f"ERROR: model.pkl not found at {model_pkl_path}")
        _write_empty(out_path, oos_start, oos_end)
        return

    # Load model
    with open(model_pkl_path, "rb") as f:
        model = pickle.load(f)

    # Compute factors for OOS period
    # We need data starting earlier for lookback windows, so load all data
    # but only evaluate predictions on OOS period
    oos_feature_dir = os.path.join(os.path.dirname(out_path) or ".", "oos_features")
    compute_factors_fn(factors, data_path, oos_feature_dir)

    feature_df = pd.read_pickle(os.path.join(oos_feature_dir, "feature_matrix.pkl"))

    # Filter to OOS dates for prediction
    dates = feature_df.index.get_level_values("datetime")
    oos_mask = (dates >= pd.Timestamp(oos_start)) & (dates <= pd.Timestamp(oos_end))

    # Skip first embargo_days trading days of OOS period to prevent val→OOS leakage
    if embargo_days > 0:
        oos_dates_raw = dates[oos_mask].unique().sort_values()
        if len(oos_dates_raw) > embargo_days:
            embargo_end_date = oos_dates_raw[embargo_days - 1]
            oos_mask = oos_mask & (dates > embargo_end_date)
            print(f"OOS embargo: skipping first {embargo_days} trading days (up to {embargo_end_date.date()})")

    X_oos = feature_df[oos_mask].copy()

    if len(X_oos) == 0:
        print(f"WARNING: No data in OOS period {oos_start} to {oos_end}")
        _write_empty(out_path, oos_start, oos_end)
        return

    # Align features with model's expected columns
    model_features = model.feature_name()
    missing = [f for f in model_features if f not in X_oos.columns]
    if missing:
        print(f"WARNING: {len(missing)} features missing in OOS data, filling with NaN: {missing[:5]}...")
        for mf in missing:
            X_oos[mf] = np.nan
    X_oos = X_oos[model_features]

    print(f"OOS period: {oos_start} to {oos_end}, rows={len(X_oos)}")

    # Predict
    oos_preds = model.predict(X_oos)
    pred_series = pd.Series(oos_preds, index=X_oos.index, name="prediction")

    # Evaluate using evaluate_factors
    price_df = pd.read_pickle(data_path)
    oos_dates = X_oos.index.get_level_values("datetime").unique()
    pred_df = pred_series.to_frame("prediction")
    metrics = evaluate_factors(pred_df, price_df, date_mask=oos_dates)

    result = {
        "oos_start": oos_start,
        "oos_end": oos_end,
        "n_trading_days": len(oos_dates),
        "n_rows": len(X_oos),
        "metrics": metrics,
    }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"OOS metrics written to {out_path}")
    print(json.dumps(result, indent=2))


def _write_empty(out_path: str, oos_start: str, oos_end: str) -> None:
    from run_backtest import _empty_metrics
    result = {
        "oos_start": oos_start,
        "oos_end": oos_end,
        "n_trading_days": 0,
        "n_rows": 0,
        "metrics": _empty_metrics(),
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="OOS backtest for best LightGBM model")
    parser.add_argument("--best-model", required=True, help="Path to best_model.json")
    parser.add_argument("--data", required=True, help="Path to daily_pv.pkl")
    parser.add_argument("--oos-start", required=True, help="OOS start date (YYYY-MM-DD)")
    parser.add_argument("--oos-end", required=True, help="OOS end date (YYYY-MM-DD)")
    parser.add_argument("--embargo-days", type=int, default=21, help="Embargo days")
    parser.add_argument("--out", required=True, help="Output oos_metrics.json path")
    args = parser.parse_args()

    oos_backtest(args.best_model, args.data,
                 args.oos_start, args.oos_end,
                 args.embargo_days, args.out)


if __name__ == "__main__":
    main()
