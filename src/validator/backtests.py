"""VaR backtesting -- Kupiec and Christoffersen tests.

Backtesting is how regulators (Basel Committee) verify that a bank's
VaR model actually works. The bank says "we expect to lose at most $X
with 99% confidence" -- backtesting checks if that claim held up historically.

Two main tests, used together:

1. Kupiec (1995) -- Proportion of Failures (POF) test
   "Is the OVERALL breach rate correct?"
   If your 99% VaR breaches on 3% of days instead of 1%, Kupiec catches it.

2. Christoffersen (1998) -- Conditional Coverage test
   "Are breaches INDEPENDENT, or do they cluster?"
   Even if the overall rate is 1%, breaches clustering in consecutive days
   indicates the model fails to capture volatility regimes.

Under Basel II/III, failing these tests means the bank must hold MORE
capital in reserve -- directly impacting profitability.

Both tests use likelihood ratio statistics:
    L0 = likelihood under H0 (model is correct)
    L1 = likelihood under H1 (model is wrong)
    LR = -2 * ln(L0/L1) ~ chi-squared(df)
"""

import numpy as np
from scipy import stats

from validator.models import BacktestData, BacktestResult


def kupiec_test(data: BacktestData, alpha: float = 0.05) -> BacktestResult:
    """Kupiec Proportion of Failures test for VaR model accuracy.

    Tests whether the observed breach rate matches the expected rate.
    H0: breach rate = (1 - confidence_level)
    H1: breach rate != (1 - confidence_level)

    A "breach" occurs when the actual loss exceeds the VaR prediction:
        breach_i = 1 if return_i < -var_estimate_i, else 0

    Args:
        data: BacktestData with returns, var_estimates, and confidence_level
        alpha: Significance level for the test (default 0.05)

    Returns:
        BacktestResult with test statistic, p-value, and rejection decision
    """
    breaches = data.returns < -data.var_estimates
    n = len(data.returns)
    x = int(breaches.sum())

    p0 = 1 - data.confidence_level  # expected rate (e.g. 0.01)
    p1 = x / n  # observed rate

    expected = n * p0

    # Log-likelihoods under H0 and H1
    # Handle x=0 and x=n where log(p1) or log(1-p1) is undefined.
    # By convention, 0*log(0) = 0 (L'Hopital), and the MLE at the
    # boundary is a perfect fit (log_L1 = 0).
    log_L0 = x * np.log(p0) + (n - x) * np.log(1 - p0)
    if x == 0:
        log_L1 = 0.0  # MLE at p1=0: L1 = (1-0)^n = 1
    elif x == n:
        log_L1 = 0.0  # MLE at p1=1: L1 = 1^n = 1
    else:
        log_L1 = x * np.log(p1) + (n - x) * np.log(1 - p1)

    lr = -2 * (log_L0 - log_L1)
    p_value = float(stats.chi2.sf(lr, 1))

    return BacktestResult(
        test_name="kupiec",
        statistic=float(lr),
        p_value=p_value,
        reject=p_value < alpha,
        expected_breaches=expected,
        actual_breaches=x,
        details={
            "observed_rate": p1,
            "expected_rate": p0,
            "log_likelihood_h0": log_L0,
            "log_likelihood_h1": log_L1,
        },
    )


def christoffersen_test(data: BacktestData, alpha: float = 0.05) -> BacktestResult:
    """Christoffersen Conditional Coverage test for VaR breach independence.

    Even if the overall breach rate is correct (Kupiec passes), breaches
    might cluster -- three bad days in a row, then nothing for months.
    This indicates the model doesn't adapt to changing market conditions.

    Tests independence using a first-order Markov chain:
        P(breach today | no breach yesterday) should equal
        P(breach today | breach yesterday)

    If they differ, breaches are dependent (clustering).

    Args:
        data: BacktestData with returns, var_estimates, and confidence_level
        alpha: Significance level for the test (default 0.05)

    Returns:
        BacktestResult with the independence test statistic and transition counts
    """
    breaches = (data.returns < -data.var_estimates).astype(int)
    n = len(breaches)
    x = int(breaches.sum())
    expected = n * (1 - data.confidence_level)

    # Build transition matrix
    n00 = n01 = n10 = n11 = 0
    for i in range(len(breaches) - 1):
        prev, curr = breaches[i], breaches[i + 1]
        if prev == 0 and curr == 0:
            n00 += 1
        elif prev == 0 and curr == 1:
            n01 += 1
        elif prev == 1 and curr == 0:
            n10 += 1
        else:
            n11 += 1

    # Transition probabilities (clipped to avoid log(0))
    pi01 = np.clip(n01 / (n00 + n01), 1e-10, 1 - 1e-10) if (n00 + n01) > 0 else 1e-10
    pi11 = np.clip(n11 / (n10 + n11), 1e-10, 1 - 1e-10) if (n10 + n11) > 0 else 1e-10
    pi = np.clip((n01 + n11) / (n00 + n01 + n10 + n11), 1e-10, 1 - 1e-10)

    # Log-likelihoods under independence (H0) vs dependence (H1)
    log_L0 = (n00 + n10) * np.log(1 - pi) + (n01 + n11) * np.log(pi)
    log_L1 = (
        n00 * np.log(1 - pi01)
        + n01 * np.log(pi01)
        + n10 * np.log(1 - pi11)
        + n11 * np.log(pi11)
    )

    lr = -2 * (log_L0 - log_L1)
    p_value = float(stats.chi2.sf(lr, 1))

    return BacktestResult(
        test_name="christoffersen",
        statistic=float(lr),
        p_value=p_value,
        reject=p_value < alpha,
        expected_breaches=expected,
        actual_breaches=x,
        details={
            "n00": n00, "n01": n01, "n10": n10, "n11": n11,
            "pi01": float(pi01), "pi11": float(pi11),
            "pi_unconditional": float(pi),
        },
    )
