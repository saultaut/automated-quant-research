"""
Evaluate LightGBM model predictions using existing evaluate_factors() infrastructure.

CLI: python3 evaluate_model.py --predictions val_predictions.pkl --data daily_pv.pkl --out metrics.json

Wraps model predictions as a "factor" and reuses run_backtest.py's evaluate_factors().
"""

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_backtest import evaluate_factors


def evaluate_model(predictions_path: str, data_path: str, out_path: str) -> dict:
    pred_series = pd.read_pickle(predictions_path)
    price_df = pd.read_pickle(data_path)

    if pred_series.empty:
        print("WARNING: Empty predictions, writing zero metrics")
        from run_backtest import _empty_metrics
        metrics = _empty_metrics()
    else:
        # evaluate_factors expects a DataFrame or Series with the factor values
        # It computes forward returns internally from price_df
        pred_df = pred_series.to_frame("prediction")
        metrics = evaluate_factors(pred_df, price_df)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Model evaluation metrics written to {out_path}")
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate model predictions")
    parser.add_argument("--predictions", required=True, help="Path to val_predictions.pkl")
    parser.add_argument("--data", required=True, help="Path to daily_pv.pkl")
    parser.add_argument("--out", required=True, help="Output metrics JSON path")
    args = parser.parse_args()

    evaluate_model(args.predictions, args.data, args.out)


if __name__ == "__main__":
    main()
