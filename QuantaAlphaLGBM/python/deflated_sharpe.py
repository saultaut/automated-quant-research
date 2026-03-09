"""
Deflated Sharpe Ratio (DSR) — Bailey & López de Prado (2014).

Adjusts the observed Sharpe ratio for the number of trials conducted
during factor search. The more factors you test, the more likely you
find one with a high Sharpe purely by chance.
"""

import numpy as np
from scipy import stats as sp_stats


def deflated_sharpe(
    observed_sharpe: float,
    n_trials: int,
    returns_series: "np.ndarray | None" = None,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    n_obs: int = 252,
) -> dict:
    """
    Compute the Deflated Sharpe Ratio.

    Args:
        observed_sharpe: The Sharpe ratio of the best factor.
        n_trials: Total number of factors evaluated during the search.
        returns_series: Optional daily returns array for computing
            skewness/kurtosis directly. If provided, overrides
            skewness/kurtosis/n_obs params.
        skewness: Skewness of returns (default 0 = normal).
        kurtosis: Kurtosis of returns (default 3 = normal).
        n_obs: Number of return observations.

    Returns dict with:
        dsr: Deflated Sharpe Ratio statistic
        p_value: Probability that the observed Sharpe is due to chance
        expected_max_sharpe: Expected maximum Sharpe under the null
        n_trials: Number of trials used
    """
    if n_trials < 1:
        n_trials = 1

    # Compute moments from returns if provided
    if returns_series is not None:
        returns_series = np.asarray(returns_series, dtype=float)
        returns_series = returns_series[~np.isnan(returns_series)]
        n_obs = len(returns_series)
        if n_obs > 3:
            skewness = float(sp_stats.skew(returns_series))
            kurtosis = float(sp_stats.kurtosis(returns_series, fisher=False))
        else:
            skewness = 0.0
            kurtosis = 3.0

    if n_obs < 2:
        return {
            "dsr": 0.0,
            "p_value": 1.0,
            "expected_max_sharpe": 0.0,
            "n_trials": n_trials,
        }

    # Expected maximum Sharpe under null hypothesis (all trials have SR=0)
    # Approximation from Bailey & López de Prado (2014):
    #   E[max(SR)] ≈ sqrt(2 * ln(N)) - (ln(π) + ln(ln(N))) / (2 * sqrt(2 * ln(N)))
    # where N = number of trials
    if n_trials <= 1:
        expected_max_sharpe = 0.0
    else:
        log_n = np.log(n_trials)
        sqrt_2logn = np.sqrt(2.0 * log_n)
        if sqrt_2logn > 1e-10:
            expected_max_sharpe = (
                sqrt_2logn
                - (np.log(np.pi) + np.log(log_n)) / (2.0 * sqrt_2logn)
            )
        else:
            expected_max_sharpe = 0.0

    # Standard error of the Sharpe ratio estimate, adjusted for skew/kurtosis
    # se(SR) = sqrt((1 - skew*SR + (kurt-1)/4 * SR^2) / (n_obs - 1))
    sr = observed_sharpe
    excess_kurt = kurtosis - 3.0
    var_sr = (1.0 - skewness * sr + (excess_kurt / 4.0) * sr * sr) / max(n_obs - 1, 1)
    se_sr = np.sqrt(max(var_sr, 1e-10))

    # DSR test statistic
    dsr = (observed_sharpe - expected_max_sharpe) / se_sr

    # p-value from standard normal (one-sided: observed > expected_max)
    p_value = 1.0 - float(sp_stats.norm.cdf(dsr))

    return {
        "dsr": round(float(dsr), 6),
        "p_value": round(float(p_value), 6),
        "expected_max_sharpe": round(float(expected_max_sharpe), 6),
        "n_trials": n_trials,
    }
