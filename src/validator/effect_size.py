"""Effect sizes for VaR model validation.

Statistical significance != practical significance. A VaR model might
"fail" a backtest (p < 0.05) but only breach at 1.1% instead of 1%.
Is that a real problem? Probably not. Conversely, a model breaching at
3% might not reach significance with limited data, but it's clearly broken.

Effect sizes quantify HOW WRONG a model is, independent of sample size:

1. Breach Rate Ratio -- "How many times more than expected does it breach?"
   ratio = observed_rate / expected_rate
   - 1.0 = perfect calibration
   - 2.0 = breaching twice as often (clearly bad)
   - 0.5 = breaching half as often (over-conservative, wastes capital)

2. Conditional Coverage Gap -- "How clustered are the breaches?"
   Uses the Christoffersen transition probabilities:
   gap = |P(breach|breach) - P(breach|no breach)|
   - 0.0 = perfectly independent (good)
   - Large = breaches cluster (model doesn't adapt to vol regimes)

These complement the hypothesis tests: the test tells you IF there's
a problem, the effect size tells you HOW BAD it is.
"""

import numpy as np

from validator.models import BacktestData


def breach_rate_ratio(data: BacktestData) -> dict[str, float]:
    """Compute the breach rate ratio -- how wrong is the VaR model?

    This is the simplest and most intuitive effect size for VaR validation:
    how many times more (or fewer) than expected does the model breach?

    Interpretation guide:
        ratio ~= 1.0: Well-calibrated model
        ratio in [0.8, 1.2]: Acceptable (within normal variation)
        ratio in [1.2, 1.5]: Borderline -- investigate further
        ratio > 1.5: Clearly miscalibrated -- model underestimates risk
        ratio > 2.0: Seriously broken -- regulatory action likely
        ratio < 0.5: Over-conservative -- tying up excess capital

    Args:
        data: BacktestData with returns, var_estimates, and confidence_level

    Returns:
        Dict with ratio, observed_rate, expected_rate, excess_breaches,
        and interpretation string.
    """
    breaches = data.returns < -data.var_estimates
    n = len(data.returns)
    n_breaches = int(breaches.sum())

    observed_rate = n_breaches / n
    expected_rate = 1 - data.confidence_level
    ratio = observed_rate / expected_rate if expected_rate > 0 else float("inf")
    excess = n_breaches - n * expected_rate

    if ratio < 0.5:
        interpretation = "Over-conservative — tying up excess capital "
    elif ratio < 0.8:
        interpretation = "Slightly conservative"
    elif ratio <= 1.2:
        interpretation = "Well-calibrated"
    elif ratio <= 1.5:
        interpretation = "Borderline — investigate further"
    elif ratio <= 2.0:
        interpretation = "Clearly miscalibrated — model underestimates risk"
    else:
        interpretation = "Seriously broken — regulatory action likely"

    return {
        "ratio": ratio,
        "observed_rate": observed_rate,
        "expected_rate": expected_rate,
        "excess_breaches": excess,
        "interpretation": interpretation,
    }


def conditional_coverage_gap(data: BacktestData) -> dict[str, float]:
    """Measure how much breach clustering deviates from independence.

    Uses the same transition probabilities as the Christoffersen test,
    but instead of a hypothesis test, computes an interpretable effect size.

    The gap = |P(breach|breach yesterday) - P(breach|no breach yesterday)|

    If breaches are truly independent, these two probabilities should be
    equal. A large gap means the model doesn't adapt to changing market
    conditions.

    Args:
        data: BacktestData with returns, var_estimates, and confidence_level

    Returns:
        Dict with gap, pi01, pi11, pi_unconditional, and interpretation.
    """
    breaches = (data.returns < -data.var_estimates).astype(int)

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

    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    pi_unc = (n01 + n11) / (n00 + n01 + n10 + n11)
    gap = abs(pi11 - pi01)

    if gap < 0.02:
        interpretation = "Breaches appear independent (good)"
    elif gap < 0.05:
        interpretation = "Mild clustering detected"
    elif gap < 0.10:
        interpretation = "Moderate clustering — model may not adapt to vol regimes"
    else:
        interpretation = "Severe clustering — model fails to capture regime changes"

    return {
        "gap": gap,
        "pi01": pi01,
        "pi11": pi11,
        "pi_unconditional": pi_unc,
        "interpretation": interpretation,
    }
