"""
Batch-compute factor DSL expressions into a feature matrix.

CLI: python3 compute_factors.py --factors factors.json --data daily_pv.pkl --out-dir DIR
     [--start-date YYYY-MM-DD] [--end-date YYYY-MM-DD]

Output:
  - feature_matrix.pkl: DataFrame with MultiIndex (instrument, datetime) and one column per factor
  - factor_status.json: {factor_name: "ok" | "error: ..."} for each factor
"""

import argparse
import json
import os
import re
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from expr_parser import parse_expression, parse_symbol
from function_lib import *


# DSL functions that take an integer window/period parameter
_WINDOW_FUNCTIONS = (
    "DELTA", "TS_KURT", "TS_SKEW", "TS_RANK", "TS_MAX", "TS_MIN",
    "TS_MEAN", "TS_MEDIAN", "PERCENTILE", "TS_SUM", "TS_ARGMAX", "TS_ARGMIN",
    "DELAY", "TS_CORR", "TS_COVARIANCE", "TS_STD", "TS_VAR",
    "SMA", "EMA", "WMA", "COUNT", "SUMIF", "PROD", "DECAYLINEAR",
    "HIGHDAY", "LOWDAY", "SUMAC", "REGBETA", "REGRESI",
    "TS_ZSCORE", "TS_MAD", "TS_QUANTILE", "TS_PCTCHANGE",
    "MACD", "RSI", "BB_MIDDLE", "BB_UPPER", "BB_LOWER",
    "XS_CONV", "XS_MEAN_CORR", "XS_LAG_CORR",
)

# Pattern to find window function names at a call site
_WINDOW_FUNC_RE = re.compile(
    r"\b(" + "|".join(_WINDOW_FUNCTIONS) + r")\s*\(",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"(?:,\s*)(\d+)")


def _extract_balanced_args(expr: str, start: int) -> str:
    """Extract the arguments string of a function call starting at '(' position."""
    depth = 0
    i = start
    while i < len(expr):
        if expr[i] == '(':
            depth += 1
        elif expr[i] == ')':
            depth -= 1
            if depth == 0:
                return expr[start + 1:i]
        i += 1
    return expr[start + 1:]


def extract_max_lookback(factors: list) -> int:
    """Scan factor expressions for DSL window functions and return the max window size."""
    max_lb = 0
    for factor in factors:
        expr = factor.get("expression", "")
        for m in _WINDOW_FUNC_RE.finditer(expr):
            # Find the balanced args for this function call
            paren_pos = m.end() - 1  # position of '('
            args_str = _extract_balanced_args(expr, paren_pos)
            for im in _INT_RE.finditer(args_str):
                val = int(im.group(1))
                if val > max_lb:
                    max_lb = val
    return max_lb


def extract_min_lookback(factor: dict) -> int:
    """Extract the minimum window size from a single factor expression."""
    expr = factor.get("expression", "")
    min_lb = None
    for m in _WINDOW_FUNC_RE.finditer(expr):
        paren_pos = m.end() - 1
        args_str = _extract_balanced_args(expr, paren_pos)
        for im in _INT_RE.finditer(args_str):
            val = int(im.group(1))
            if min_lb is None or val < min_lb:
                min_lb = val
    return min_lb if min_lb is not None else 0


def compute_factors(factors: list, data_path: str, out_dir: str,
                    start_date: str = None, end_date: str = None) -> None:
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_pickle(data_path)

    # Filter date range if specified
    if start_date or end_date:
        dates = df.index.get_level_values("datetime")
        mask = pd.Series(True, index=df.index)
        if start_date:
            mask &= dates >= pd.Timestamp(start_date)
        if end_date:
            mask &= dates <= pd.Timestamp(end_date)
        df = df[mask]

    print(f"Data shape: {df.shape}, instruments: {df.index.get_level_values('instrument').nunique()}")

    min_factor_lookback = int(os.environ.get("MIN_FACTOR_LOOKBACK", "0"))
    if min_factor_lookback > 0:
        print(f"Min factor lookback enforced: {min_factor_lookback} days")

    feature_columns = {}
    factor_status = {}

    for i, factor in enumerate(factors):
        name = factor.get("name", f"factor_{i}")
        expression = factor.get("expression", "")
        print(f"\n[{i+1}/{len(factors)}] Computing {name}: {expression[:80]}...")

        # Enforce min lookback if configured
        if min_factor_lookback > 0:
            factor_min_lb = extract_min_lookback(factor)
            if factor_min_lb > 0 and factor_min_lb < min_factor_lookback:
                msg = f"Lookback {factor_min_lb} < min {min_factor_lookback}"
                print(f"  REJECTED: {msg}")
                feature_columns[name] = np.full(len(df), np.nan)
                factor_status[name] = f"rejected: {msg}"
                continue

        try:
            # Same pattern as factor_template.py: parse_symbol -> parse_expression -> eval
            parsed = parse_symbol(expression, df.columns)
            parsed = parse_expression(parsed)

            # Replace column refs: close -> df['$close']
            eval_expr = parsed
            for col in df.columns:
                eval_expr = eval_expr.replace(col[1:], f"df['{col}']")

            result = eval(eval_expr)

            if isinstance(result, (pd.DataFrame, pd.Series)):
                result = result.reindex(df.index)
                vals = result.values.flatten() if isinstance(result, pd.DataFrame) else result.values
            else:
                vals = np.full(len(df), float(result))

            feature_columns[name] = vals.astype(np.float64)
            factor_status[name] = "ok"
            print(f"  OK: non-NaN ratio = {1 - np.isnan(vals.astype(np.float64)).mean():.2%}")

        except Exception as e:
            tb = traceback.format_exc()
            print(f"  FAILED: {e}")
            print(f"  {tb[-200:]}")
            feature_columns[name] = np.full(len(df), np.nan)
            factor_status[name] = f"error: {str(e)[:200]}"

    # Build feature matrix
    feature_df = pd.DataFrame(feature_columns, index=df.index)

    # Detect max lookback across all factor expressions
    max_lookback = extract_max_lookback(factors)
    print(f"Max lookback detected: {max_lookback} days")

    # Report
    n_ok = sum(1 for v in factor_status.values() if v == "ok")
    n_fail = len(factor_status) - n_ok
    print(f"\nFactor computation summary: {n_ok} ok, {n_fail} failed out of {len(factors)}")

    feature_df.to_pickle(os.path.join(out_dir, "feature_matrix.pkl"))
    status_output = {
        "factors": factor_status,
        "max_lookback": max_lookback,
    }
    with open(os.path.join(out_dir, "factor_status.json"), "w") as f:
        json.dump(status_output, f, indent=2)

    print(f"Wrote feature_matrix.pkl ({feature_df.shape}) and factor_status.json to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Batch compute factor expressions")
    parser.add_argument("--factors", required=True, help="Path to factors.json")
    parser.add_argument("--data", required=True, help="Path to daily_pv.pkl")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--start-date", default=None, help="Start date filter (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=None, help="End date filter (YYYY-MM-DD)")
    args = parser.parse_args()

    with open(args.factors) as f:
        factors = json.load(f)

    compute_factors(factors, args.data, args.out_dir,
                    start_date=args.start_date, end_date=args.end_date)


if __name__ == "__main__":
    main()
