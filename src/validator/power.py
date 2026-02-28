"""Power analysis for VaR backtesting.

Power = the probability of detecting a miscalibrated model when it IS
miscalibrated. It answers: "How much data do I need to validate my VaR model?"

This is a critical but often overlooked question in risk management.
Consider a 99% VaR model:
    - Expected breaches: 1% of trading days
    - 250 days (1 year): expect 2.5 breaches
    - 500 days (2 years): expect 5 breaches

With only 2-3 expected breaches per year, can you distinguish a correct
model (1% breach rate) from a broken one (2% breach rate)? Often NOT.

The Kupiec test at 99% VaR with 1 year of data has ~20% power against
a model that breaches at 2x the expected rate. That means 80% of the
time, you'd MISS a model that's twice as risky as it claims.

This module uses simulation-based power analysis:
    1. Simulate breach sequences under the alternative (bad model)
    2. Run Kupiec test on each simulation
    3. Power = proportion of simulations that correctly reject
"""

import numpy as np
from scipy import stats

from validator.models import PowerResult


def var_backtest_power(
    true_breach_rate: float,
    confidence_level: float = 0.99,
    sample_sizes: list[int] | None = None,
    alpha: float = 0.05,
    n_simulations: int = 5_000,
    seed: int | None = None,
) -> PowerResult:
    """Compute power of the Kupiec test for detecting a miscalibrated VaR model.

    "If my 99% VaR model actually breaches at 2% (instead of 1%),
     how likely is the Kupiec test to catch it with N days of data?"

    Args:
        true_breach_rate: The actual breach rate of the bad model (e.g. 0.02).
                          Must be > expected rate (1 - confidence_level).
        confidence_level: The VaR confidence level (e.g. 0.99)
        sample_sizes: List of sample sizes to test (trading days).
                      Default: [250, 500, 750, 1000, 1500, 2000]
        alpha: Significance level for the Kupiec test
        n_simulations: Number of Monte Carlo simulations per sample size
        seed: Random seed for reproducibility

    Returns:
        PowerResult with power at each sample size
    """
    if sample_sizes is None:
        sample_sizes = [250, 500, 750, 1000, 1500, 2000]

    expected_breach_rate = 1 - confidence_level
    rng = np.random.default_rng(seed)
    sample_sizes_arr = np.array(sample_sizes)
    powers = np.empty(len(sample_sizes))

    for idx, n in enumerate(sample_sizes):
        rejections = 0
        for _ in range(n_simulations):
            # Simulate breaches under the alternative (bad model)
            x = rng.binomial(n, true_breach_rate)

            if x == 0 or x == n:
                continue

            # Kupiec LR test (inline for performance)
            p0 = expected_breach_rate
            p1 = x / n
            log_L0 = x * np.log(p0) + (n - x) * np.log(1 - p0)
            log_L1 = x * np.log(p1) + (n - x) * np.log(1 - p1)
            lr = -2 * (log_L0 - log_L1)
            p_value = stats.chi2.sf(lr, 1)

            if p_value < alpha:
                rejections += 1

        powers[idx] = rejections / n_simulations

    return PowerResult(
        sample_sizes=sample_sizes_arr,
        powers=powers,
        true_breach_rate=true_breach_rate,
        expected_breach_rate=expected_breach_rate,
        alpha=alpha,
        n_simulations=n_simulations,
    )
