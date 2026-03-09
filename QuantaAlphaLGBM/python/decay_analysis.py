"""
Factor decay curve analysis.

Evaluates RankIC at multiple forward-return horizons to understand the
signal's time structure. Real signals decay smoothly; noise is erratic.
"""

import os
import sys
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))


def factor_decay(
    factor_series: pd.Series,
    price_df: pd.DataFrame,
    horizons: Optional[list] = None,
    date_mask: Optional[pd.Index] = None,
) -> dict:
    """
    Compute RankIC at multiple forward-return horizons.

    Args:
        factor_series: Factor values (MultiIndex: instrument, datetime).
        price_df: Price data with $close column.
        horizons: List of forward-return horizons in days (default: [1,2,5,10,20]).
        date_mask: Optional date filter.

    Returns dict with:
        decay_curve: {horizon: rankic} for each horizon
        monotonic_decay: bool — whether RankIC decreases monotonically
        half_life_days: approximate horizon where RankIC drops to half of horizon-1
    """
    if horizons is None:
        horizons = [1, 2, 5, 10, 20]

    factor_series = factor_series.dropna()
    if len(factor_series) == 0:
        return {
            "decay_curve": {h: 0.0 for h in horizons},
            "monotonic_decay": False,
            "half_life_days": None,
        }

    factor_series.name = "factor"
    close = price_df["$close"].copy()

    decay_curve = {}

    for horizon in horizons:
        # Compute forward returns at this horizon
        fwd_return = close.groupby(level="instrument").pct_change(periods=horizon).shift(-horizon)
        fwd_return.name = "fwd_return"

        merged = pd.concat([factor_series, fwd_return], axis=1).dropna()

        if date_mask is not None:
            dt_level = merged.index.get_level_values("datetime")
            merged = merged[dt_level.isin(date_mask)]

        if merged.empty:
            decay_curve[horizon] = 0.0
            continue

        # Compute cross-sectional RankIC per day
        grouped = merged.groupby(level="datetime")
        rank_ic_series = grouped.apply(
            lambda g: g["factor"].corr(g["fwd_return"], method="spearman") if len(g) >= 5 else np.nan
        ).dropna()

        if len(rank_ic_series) > 0:
            decay_curve[horizon] = round(float(rank_ic_series.mean()), 6)
        else:
            decay_curve[horizon] = 0.0

    # Check for monotonic decay (|RankIC| should decrease with horizon)
    abs_values = [abs(decay_curve[h]) for h in horizons if h in decay_curve]
    monotonic_decay = all(
        abs_values[i] >= abs_values[i + 1]
        for i in range(len(abs_values) - 1)
    ) if len(abs_values) > 1 else False

    # Approximate half-life
    half_life_days = None
    if horizons[0] in decay_curve and abs(decay_curve[horizons[0]]) > 1e-6:
        target = abs(decay_curve[horizons[0]]) / 2.0
        for h in horizons[1:]:
            if h in decay_curve and abs(decay_curve[h]) <= target:
                half_life_days = h
                break

    return {
        "decay_curve": decay_curve,
        "monotonic_decay": monotonic_decay,
        "half_life_days": half_life_days,
    }
