"""
Temporal subsample stability test.

Splits the validation period into halves (first half / second half),
computes RankIC on each half independently. Tests whether the signal
is stable across time within the validation window, not just across
instruments.
"""

import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from run_backtest import _DEFAULT_LONG, _DEFAULT_SHORT, evaluate_factors


def temporal_subsample_stability(
    factor_series: pd.Series,
    price_df: pd.DataFrame,
    n_splits: int = 10,
    top_n: int = _DEFAULT_LONG,
    bottom_n: int = _DEFAULT_SHORT,
    seed: int = 42,
) -> dict:
    """
    Test factor stability across temporal subsamples of the validation period.

    Two complementary checks:
      1. Half-split: first half vs second half of validation dates.
      2. Random date splits: random 50/50 date partitions, N times.

    Returns dict with:
        half_split: {first_half_rankic, second_half_rankic, consistent}
        random_splits: {stability_score, both_positive_frac, n_splits}
        stability_score: overall score (0-1), mean of half consistency + random stability
    """
    factor_series = factor_series.dropna()
    if len(factor_series) == 0:
        return {"stability_score": 0.0, "half_split": {}, "random_splits": {}}

    all_dates = sorted(factor_series.index.get_level_values("datetime").unique())
    n_dates = len(all_dates)

    if n_dates < 20:
        return {"stability_score": 0.0, "half_split": {}, "random_splits": {}}

    # --- 1. Deterministic half-split ---
    mid = n_dates // 2
    first_half_dates = set(all_dates[:mid])
    second_half_dates = set(all_dates[mid:])

    first_half_mask = pd.Index(sorted(first_half_dates))
    second_half_mask = pd.Index(sorted(second_half_dates))

    metrics_first = evaluate_factors(
        factor_series.to_frame("factor"), price_df,
        top_n=top_n, bottom_n=bottom_n, date_mask=first_half_mask,
    )
    metrics_second = evaluate_factors(
        factor_series.to_frame("factor"), price_df,
        top_n=top_n, bottom_n=bottom_n, date_mask=second_half_mask,
    )

    ric_first = metrics_first.get("RankIC", 0.0)
    ric_second = metrics_second.get("RankIC", 0.0)
    half_consistent = (ric_first > 0 and ric_second > 0)

    half_split = {
        "first_half_rankic": round(ric_first, 6),
        "second_half_rankic": round(ric_second, 6),
        "consistent": half_consistent,
    }

    # --- 2. Random date splits ---
    rng = np.random.RandomState(seed)
    sign_agreements = 0
    both_positive = 0
    n_valid = 0

    for _ in range(n_splits):
        shuffled = rng.permutation(all_dates)
        half_a_dates = set(shuffled[:mid])
        half_b_dates = set(shuffled[mid:])

        mask_a = pd.Index(sorted(half_a_dates))
        mask_b = pd.Index(sorted(half_b_dates))

        m_a = evaluate_factors(
            factor_series.to_frame("factor"), price_df,
            top_n=top_n, bottom_n=bottom_n, date_mask=mask_a,
        )
        m_b = evaluate_factors(
            factor_series.to_frame("factor"), price_df,
            top_n=top_n, bottom_n=bottom_n, date_mask=mask_b,
        )

        ric_a = m_a.get("RankIC", 0.0)
        ric_b = m_b.get("RankIC", 0.0)
        n_valid += 1

        if (ric_a > 0 and ric_b > 0) or (ric_a < 0 and ric_b < 0):
            sign_agreements += 1
        if ric_a > 0 and ric_b > 0:
            both_positive += 1

    random_stability = sign_agreements / n_valid if n_valid > 0 else 0.0
    random_both_pos = both_positive / n_valid if n_valid > 0 else 0.0

    random_splits = {
        "stability_score": round(random_stability, 4),
        "both_positive_frac": round(random_both_pos, 4),
        "n_splits": n_valid,
    }

    # Overall score: half-split consistency (0 or 1) averaged with random stability
    overall = (float(half_consistent) + random_stability) / 2.0

    return {
        "stability_score": round(overall, 4),
        "half_split": half_split,
        "random_splits": random_splits,
    }
