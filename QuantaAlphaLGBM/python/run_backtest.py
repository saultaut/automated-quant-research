"""
Self-contained futures factor evaluator.

CLI: python3 run_backtest.py --factor result.pkl --data daily_pv.pkl --out metrics.json
     [--train-end DATE] [--embargo-days N]

When --train-end is given, outputs {"train": {...}, "test": {...}} instead of flat metrics.
Computes: IC, RankIC, ICIR, RankICIR, annualized_return, Sharpe, max_drawdown, Calmar
"""

import argparse
import json
import os
import sys
from datetime import timedelta
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

_DEFAULT_LONG = int(os.environ.get("PORTFOLIO_LONG", 4))
_DEFAULT_SHORT = int(os.environ.get("PORTFOLIO_SHORT", 4))


def evaluate_factors(
    factor_df: pd.DataFrame,
    price_df: pd.DataFrame,
    top_n: int = _DEFAULT_LONG,
    bottom_n: int = _DEFAULT_SHORT,
    date_mask: Optional[pd.Index] = None,
    min_instruments: int = 5,
) -> dict:
    """
    Evaluate factor values against forward returns.

    If date_mask is provided, only evaluate on those datetime values.
    Returns dict of metrics.
    """
    if factor_df.ndim == 2 and factor_df.shape[1] > 0:
        factor_series = factor_df.iloc[:, 0]
    else:
        factor_series = factor_df

    factor_series = factor_series.dropna()
    factor_series.name = "factor"

    close = price_df["$close"].copy()
    fwd_return = close.groupby(level="instrument").pct_change().shift(-1)
    fwd_return.name = "fwd_return"

    merged = pd.concat([factor_series, fwd_return], axis=1).dropna()

    if date_mask is not None:
        dt_level = merged.index.get_level_values("datetime")
        merged = merged[dt_level.isin(date_mask)]

    if merged.empty:
        print("WARNING: No overlapping data between factor and forward returns")
        return _empty_metrics()

    grouped = merged.groupby(level="datetime")

    # IC metrics
    ic_series = grouped.apply(
        lambda g: g["factor"].corr(g["fwd_return"]) if len(g) >= min_instruments else np.nan
    ).dropna()

    rank_ic_series = grouped.apply(
        lambda g: g["factor"].corr(g["fwd_return"], method="spearman") if len(g) >= min_instruments else np.nan
    ).dropna()

    ic_mean = float(ic_series.mean()) if len(ic_series) > 0 else 0.0
    ic_std = float(ic_series.std()) if len(ic_series) > 1 else 1.0
    icir = ic_mean / ic_std if ic_std > 1e-10 else 0.0

    rank_ic_mean = float(rank_ic_series.mean()) if len(rank_ic_series) > 0 else 0.0
    rank_ic_std = float(rank_ic_series.std()) if len(rank_ic_series) > 1 else 1.0
    rank_icir = rank_ic_mean / rank_ic_std if rank_ic_std > 1e-10 else 0.0

    # Long/Short portfolio with turnover tracking
    ls_returns = []
    daily_turnovers = []
    dates = sorted(merged.index.get_level_values("datetime").unique())
    prev_long = set()
    prev_short = set()

    for dt in dates:
        try:
            day_data = merged.loc[pd.IndexSlice[:, dt], :]
        except KeyError:
            continue
        if len(day_data) < top_n + bottom_n:
            continue

        ranked = day_data["factor"].sort_values()
        short_instruments = set(ranked.index.get_level_values("instrument")[:bottom_n])
        long_instruments = set(ranked.index.get_level_values("instrument")[-top_n:])

        long_ret = day_data.loc[
            day_data.index.get_level_values("instrument").isin(long_instruments), "fwd_return"
        ].mean()
        short_ret = day_data.loc[
            day_data.index.get_level_values("instrument").isin(short_instruments), "fwd_return"
        ].mean()

        ls_returns.append({"datetime": dt, "ls_return": long_ret - short_ret})

        # Turnover: fraction of positions that changed
        if prev_long or prev_short:
            total_positions = top_n + bottom_n
            long_changed = len(long_instruments.symmetric_difference(prev_long))
            short_changed = len(short_instruments.symmetric_difference(prev_short))
            turnover = (long_changed + short_changed) / (2 * total_positions)
            daily_turnovers.append(turnover)

        prev_long = long_instruments
        prev_short = short_instruments

    if ls_returns:
        ls_df = pd.DataFrame(ls_returns).set_index("datetime").sort_index()
        ls_ret = ls_df["ls_return"]

        annualized_return = float(ls_ret.mean() * 252)
        annualized_vol = float(ls_ret.std() * np.sqrt(252)) if ls_ret.std() > 1e-10 else 1.0
        sharpe = annualized_return / annualized_vol if annualized_vol > 1e-10 else 0.0

        cum_ret = (1 + ls_ret).cumprod()
        running_max = cum_ret.cummax()
        drawdown = (cum_ret - running_max) / running_max
        max_drawdown = float(drawdown.min())

        calmar = annualized_return / abs(max_drawdown) if abs(max_drawdown) > 1e-10 else 0.0

        # Turnover and net-of-cost metrics
        mean_daily_turnover = float(np.mean(daily_turnovers)) if daily_turnovers else 0.0
        # Cost: 10 bps per side for futures, applied to turnover
        cost_per_day = mean_daily_turnover * 2 * 0.0010  # 10bps each side
        net_daily_return = float(ls_ret.mean()) - cost_per_day
        net_annualized_return = net_daily_return * 252
        net_annualized_vol = annualized_vol  # vol unchanged by constant cost
        net_sharpe = net_annualized_return / net_annualized_vol if net_annualized_vol > 1e-10 else 0.0
    else:
        annualized_return = 0.0
        sharpe = 0.0
        max_drawdown = 0.0
        calmar = 0.0
        mean_daily_turnover = 0.0
        net_annualized_return = 0.0
        net_sharpe = 0.0

    metrics = {
        "IC": round(ic_mean, 6),
        "RankIC": round(rank_ic_mean, 6),
        "ICIR": round(icir, 6),
        "RankICIR": round(rank_icir, 6),
        "annualized_return": round(annualized_return, 6),
        "sharpe": round(sharpe, 6),
        "max_drawdown": round(max_drawdown, 6),
        "calmar": round(calmar, 6),
        "turnover": round(mean_daily_turnover, 6),
        "net_annualized_return": round(net_annualized_return, 6),
        "net_sharpe": round(net_sharpe, 6),
    }
    return metrics


def _empty_metrics() -> dict:
    return {
        "IC": 0.0,
        "RankIC": 0.0,
        "ICIR": 0.0,
        "RankICIR": 0.0,
        "annualized_return": 0.0,
        "sharpe": 0.0,
        "max_drawdown": 0.0,
        "calmar": 0.0,
        "turnover": 0.0,
        "net_annualized_return": 0.0,
        "net_sharpe": 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate a factor against price data")
    parser.add_argument("--factor", required=True, help="Path to factor result.pkl")
    parser.add_argument("--data", required=True, help="Path to daily_pv.pkl")
    parser.add_argument("--out", required=True, help="Output metrics JSON path")
    parser.add_argument("--top-n", type=int, default=2, help="Number of long positions")
    parser.add_argument("--bottom-n", type=int, default=2, help="Number of short positions")
    parser.add_argument("--train-end", default=None, help="Last train date (YYYY-MM-DD). Enables train/test split.")
    parser.add_argument("--embargo-days", type=int, default=21, help="Embargo gap in trading days between train and test")
    args = parser.parse_args()

    factor_df = pd.read_pickle(args.factor)
    price_df = pd.read_pickle(args.data)

    if args.train_end:
        train_end = pd.Timestamp(args.train_end)
        all_dates = price_df.index.get_level_values("datetime").unique().sort_values()

        train_dates = all_dates[all_dates <= train_end]
        # Embargo: skip embargo_days trading days after train_end
        post_train = all_dates[all_dates > train_end]
        if len(post_train) > args.embargo_days:
            test_dates = post_train[args.embargo_days:]
        else:
            test_dates = pd.DatetimeIndex([])

        print(f"Train: {len(train_dates)} days up to {train_end.date()}")
        print(f"Embargo: {args.embargo_days} trading days")
        print(f"Test: {len(test_dates)} days from {test_dates[0].date() if len(test_dates) > 0 else 'N/A'}")

        train_metrics = evaluate_factors(factor_df, price_df, top_n=args.top_n, bottom_n=args.bottom_n, date_mask=train_dates)
        test_metrics = evaluate_factors(factor_df, price_df, top_n=args.top_n, bottom_n=args.bottom_n, date_mask=test_dates)

        output = {"train": train_metrics, "test": test_metrics}
    else:
        output = evaluate_factors(factor_df, price_df, top_n=args.top_n, bottom_n=args.bottom_n)

    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Metrics written to {args.out}")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
