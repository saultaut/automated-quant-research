"""
Instrument subsample stability test.

Splits instruments into random halves, computes RankIC on each half,
repeats N times. Measures whether the factor signal is broad-based
or concentrated in a few instruments.
"""

import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from run_backtest import _DEFAULT_LONG, _DEFAULT_SHORT, evaluate_factors


def instrument_subsample_stability(
    factor_series: pd.Series,
    price_df: pd.DataFrame,
    n_splits: int = 20,
    top_n: int = _DEFAULT_LONG,
    bottom_n: int = _DEFAULT_SHORT,
    date_mask: Optional[pd.Index] = None,
    seed: int = 42,
) -> dict:
    """
    Test factor stability across random instrument subsamples.

    For each split: random 50/50 instrument partition, compute RankIC
    on each half.

    Returns dict with:
        stability_score: mean agreement of RankIC signs across splits (0-1)
        both_positive_frac: fraction of splits where both halves have positive RankIC
        per_split: list of {half_a_rankic, half_b_rankic} per split
    """
    factor_series = factor_series.dropna()
    if len(factor_series) == 0:
        return {"stability_score": 0.0, "both_positive_frac": 0.0, "per_split": []}

    # Get all instruments
    all_instruments = price_df.index.get_level_values("instrument").unique().tolist()
    n_instruments = len(all_instruments)

    if n_instruments < 4:
        return {"stability_score": 0.0, "both_positive_frac": 0.0, "per_split": []}

    rng = np.random.RandomState(seed)
    per_split = []
    sign_agreements = 0
    both_positive_count = 0

    # Adjust top_n/bottom_n for half-sized universe
    half_top = max(1, top_n // 2)
    half_bottom = max(1, bottom_n // 2)

    for _ in range(n_splits):
        shuffled = rng.permutation(all_instruments)
        mid = n_instruments // 2
        half_a_instruments = set(shuffled[:mid])
        half_b_instruments = set(shuffled[mid:])

        # Filter price_df and factor_series for each half
        def _filter_instruments(series, price, instruments):
            inst_level = series.index.get_level_values("instrument")
            filtered_series = series[inst_level.isin(instruments)]
            inst_level_p = price.index.get_level_values("instrument")
            filtered_price = price[inst_level_p.isin(instruments)]
            return filtered_series, filtered_price

        fa, pa = _filter_instruments(factor_series, price_df, half_a_instruments)
        fb, pb = _filter_instruments(factor_series, price_df, half_b_instruments)

        if len(fa) == 0 or len(fb) == 0:
            continue

        metrics_a = evaluate_factors(
            fa.to_frame("factor"), pa,
            top_n=half_top, bottom_n=half_bottom, date_mask=date_mask,
        )
        metrics_b = evaluate_factors(
            fb.to_frame("factor"), pb,
            top_n=half_top, bottom_n=half_bottom, date_mask=date_mask,
        )

        ric_a = metrics_a.get("RankIC", 0.0)
        ric_b = metrics_b.get("RankIC", 0.0)

        per_split.append({
            "half_a_rankic": round(ric_a, 6),
            "half_b_rankic": round(ric_b, 6),
        })

        # Sign agreement
        if (ric_a > 0 and ric_b > 0) or (ric_a < 0 and ric_b < 0):
            sign_agreements += 1
        if ric_a > 0 and ric_b > 0:
            both_positive_count += 1

    n_valid = len(per_split)
    if n_valid == 0:
        return {"stability_score": 0.0, "both_positive_frac": 0.0, "per_split": []}

    stability_score = sign_agreements / n_valid
    both_positive_frac = both_positive_count / n_valid

    return {
        "stability_score": round(stability_score, 4),
        "both_positive_frac": round(both_positive_frac, 4),
        "per_split": per_split,
    }
