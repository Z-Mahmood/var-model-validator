"""Bootstrap confidence intervals for risk metrics.

The bootstrap lets you estimate uncertainty for ANY statistic without
knowing its distribution.

Classical approach:
    "I know VaR follows a normal distribution, so CI = estimate +/- 1.96*SE"
    Problem: VaR doesn't follow a normal distribution. Neither does Expected
    Shortfall, Sharpe ratio, or maximum drawdown.

Bootstrap approach:
    1. Resample your data with replacement
    2. Compute your statistic on the resample
    3. Repeat 10,000 times
    4. The distribution of bootstrap statistics IS your uncertainty estimate
    5. CI = [2.5th percentile, 97.5th percentile]

In risk management, this is especially useful for:
    - VaR confidence intervals (regulators want to know how uncertain your VaR is)
    - Expected Shortfall CIs (ES has even more estimation uncertainty than VaR)
    - Sharpe ratio CIs (is this strategy's Sharpe significantly > 0?)
"""

from typing import Callable

import numpy as np

from validator.models import BootstrapResult


def bootstrap_ci(
    data: np.ndarray,
    statistic_fn: Callable[[np.ndarray], float],
    statistic_name: str = "statistic",
    n_bootstrap: int = 10_000,
    confidence_level: float = 0.95,
    seed: int | None = None,
) -> BootstrapResult:
    """Compute a bootstrap confidence interval for any statistic.

    Generic bootstrap engine -- works for VaR, ES, Sharpe, volatility,
    mean, median, or any other function you pass in.

    Args:
        data: 1D array of observations (e.g. daily returns)
        statistic_fn: Function that takes an array and returns a scalar.
        statistic_name: Label for the result (e.g. "VaR_99")
        n_bootstrap: Number of bootstrap resamples (10k is standard)
        confidence_level: CI level, e.g. 0.95 for 95% CI
        seed: Random seed for reproducibility

    Returns:
        BootstrapResult with point estimate, CI bounds, and distribution
    """
    rng = np.random.default_rng(seed)
    point_estimate = statistic_fn(data)
    bootstrap_stats = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        resample = rng.choice(data, size=len(data), replace=True)
        bootstrap_stats[i] = statistic_fn(resample)

    lower_pct = (1 - confidence_level) / 2 * 100
    upper_pct = (1 + confidence_level) / 2 * 100
    ci_lower = np.percentile(bootstrap_stats, lower_pct)
    ci_upper = np.percentile(bootstrap_stats, upper_pct)

    return BootstrapResult(
        statistic_name=statistic_name,
        point_estimate=float(point_estimate),
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        bootstrap_distribution=bootstrap_stats,
    )


def bootstrap_var_es(
    returns: np.ndarray,
    confidence_level: float = 0.99,
    n_bootstrap: int = 10_000,
    ci_level: float = 0.95,
    seed: int | None = None,
) -> dict[str, BootstrapResult]:
    """Bootstrap confidence intervals for VaR and Expected Shortfall.

    VaR (Value at Risk): "What's the worst loss at the X% confidence level?"
        VaR_99 = 1st percentile of returns (left tail)

    ES (Expected Shortfall, aka CVaR):
        "If we DO breach VaR, how bad is the average loss?"
        ES = mean of returns BELOW the VaR threshold.
        ES is always worse (more negative) than VaR -- it captures tail risk.

    Why bootstrap? Both VaR and ES are tail statistics with few observations.
    Standard error formulas assume normality, but tails are NOT normal.
    Bootstrap gives honest uncertainty estimates without distributional assumptions.

    Note: ``confidence_level`` controls which VaR/ES percentile to compute
    (e.g. 0.99 = 99th percentile VaR). ``ci_level`` controls the width of
    the bootstrap confidence interval around that estimate (default 0.95
    = 95% CI). A 95% CI around a 99% VaR is standard practice.

    Args:
        returns: Array of daily returns (negative = losses)
        confidence_level: VaR confidence level (e.g. 0.99 for 99% VaR)
        n_bootstrap: Number of bootstrap resamples
        ci_level: Confidence level for the bootstrap CI (default 0.95)
        seed: Random seed for reproducibility

    Returns:
        Dict with keys "var" and "es", each mapping to a BootstrapResult
    """
    pct = (1 - confidence_level) * 100  # e.g. 1.0 for 99% VaR

    var_fn = lambda x: np.percentile(x, pct)

    def es_fn(x: np.ndarray) -> float:
        threshold = np.percentile(x, pct)
        tail = x[x <= threshold]
        return tail.mean() if len(tail) > 0 else threshold

    var_result = bootstrap_ci(
        returns, var_fn, f"VaR_{int(confidence_level * 100)}", n_bootstrap,
        confidence_level=ci_level, seed=seed,
    )
    es_result = bootstrap_ci(
        returns, es_fn, f"ES_{int(confidence_level * 100)}", n_bootstrap,
        confidence_level=ci_level, seed=seed,
    )

    return {"var": var_result, "es": es_result}
