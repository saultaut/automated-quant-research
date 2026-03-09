"""
Permutation test for factor signal significance.

Shuffles factor date labels to break temporal alignment, recomputes RankIC
on each permutation. If the real RankIC isn't in the top 5% of the shuffled
distribution, the signal is indistinguishable from noise.
"""

import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from run_backtest import _DEFAULT_LONG, _DEFAULT_SHORT, evaluate_factors


def permutation_test(
    factor_series: pd.Series,
    price_df: pd.DataFrame,
    n_perms: int = 1000,
    top_n: int = _DEFAULT_LONG,
    bottom_n: int = _DEFAULT_SHORT,
    date_mask: Optional[pd.Index] = None,
    seed: int = 42,
) -> dict:
    """
    Permutation test for factor signal.

    Shuffles the date labels of the factor series (keeps cross-sectional
    structure per date intact, but breaks the temporal mapping between
    factor values and forward returns).

    Returns dict with:
        p_value: two-sided p-value
        observed_rankic: the real RankIC
        null_mean: mean of null distribution
        null_std: std of null distribution
    """
    factor_series = factor_series.dropna()
    if len(factor_series) == 0:
        return {"p_value": 1.0, "observed_rankic": 0.0, "null_mean": 0.0, "null_std": 0.0}

    factor_df = factor_series.to_frame("factor")

    # Observed RankIC
    observed = evaluate_factors(
        factor_df, price_df, top_n=top_n, bottom_n=bottom_n, date_mask=date_mask,
    )
    observed_rankic = observed.get("RankIC", 0.0)

    # Get unique dates for shuffling
    factor_dates = factor_series.index.get_level_values("datetime").unique()
    if date_mask is not None:
        factor_dates = factor_dates.intersection(date_mask)
    dates_arr = np.array(factor_dates)

    rng = np.random.RandomState(seed)
    null_rankics = []

    for _ in range(n_perms):
        # Shuffle date labels: create a permutation mapping old_date -> new_date
        shuffled_dates = rng.permutation(dates_arr)
        date_map = dict(zip(dates_arr, shuffled_dates))

        # Remap factor series dates
        idx = factor_series.index
        dt_level = idx.get_level_values("datetime")
        inst_level = idx.get_level_values("instrument")

        # Only remap dates that are in our date set
        new_dt = pd.Index([date_map.get(d, d) for d in dt_level])
        new_idx = pd.MultiIndex.from_arrays([new_dt, inst_level], names=idx.names)
        shuffled_factor = pd.Series(factor_series.values, index=new_idx, name="factor")
        shuffled_factor = shuffled_factor[~shuffled_factor.index.duplicated(keep="first")]

        shuffled_df = shuffled_factor.to_frame("factor")
        perm_metrics = evaluate_factors(
            shuffled_df, price_df, top_n=top_n, bottom_n=bottom_n, date_mask=date_mask,
        )
        null_rankics.append(perm_metrics.get("RankIC", 0.0))

    null_rankics = np.array(null_rankics)
    null_mean = float(np.mean(null_rankics))
    null_std = float(np.std(null_rankics)) if len(null_rankics) > 1 else 1.0

    # Two-sided p-value: fraction of |null| >= |observed|
    p_value = float(np.mean(np.abs(null_rankics) >= abs(observed_rankic)))
    # Ensure p-value is at least 1/(n_perms+1) to avoid exact zero
    p_value = max(p_value, 1.0 / (n_perms + 1))

    return {
        "p_value": round(p_value, 6),
        "observed_rankic": round(observed_rankic, 6),
        "null_mean": round(null_mean, 6),
        "null_std": round(null_std, 6),
    }
