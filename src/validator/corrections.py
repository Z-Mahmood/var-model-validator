"""Multiple testing corrections -- Bonferroni and Benjamini-Hochberg.

The multiple testing problem: if you run 100 hypothesis tests at alpha=0.05,
you expect ~5 false positives EVEN IF nothing is actually significant.
This is a real problem in risk management.

Scenario: a bank runs VaR backtests across 50 trading desks. By chance alone,
2-3 desks will "fail" even if all models are perfectly calibrated. Without
correction, the bank might waste months re-validating perfectly good models.

Two approaches:

1. Bonferroni -- controls Family-Wise Error Rate (FWER)
   "What's the probability that ANY of my rejections is a false positive?"
   Method: multiply each p-value by the number of tests.
   Simple but conservative -- may miss real problems.

2. Benjamini-Hochberg (1995) -- controls False Discovery Rate (FDR)
   "What PROPORTION of my rejections are false positives?"
   Method: rank p-values, apply adaptive threshold.
   Less conservative, better for exploratory analysis.

Real-world usage:
    - Bonferroni when false positives are costly (regulatory submissions)
    - BH when false negatives are costly (screening for model problems)
"""

import numpy as np

from validator.models import CorrectedResults


def bonferroni_correction(
    p_values: np.ndarray,
    alpha: float = 0.05,
) -> CorrectedResults:
    """Apply Bonferroni correction to a set of p-values.

    The simplest multiple testing correction: multiply each p-value by
    the number of tests. If the corrected p-value > 1, cap it at 1.

    Why it works: by Boole's inequality, if you test m hypotheses each
    at level alpha/m, the probability of ANY false rejection is <= alpha.

    Why it's conservative: it assumes the worst case -- all tests are
    independent. In practice, tests are often correlated (VaR models
    across desks use similar risk factors), making Bonferroni too strict.

    Args:
        p_values: Array of raw p-values from multiple tests
        alpha: Desired family-wise significance level

    Returns:
        CorrectedResults with corrected p-values and rejection decisions
    """
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    corrected = np.minimum(p_values * m, 1.0)
    rejected = corrected < alpha

    return CorrectedResults(
        original_p_values=p_values,
        corrected_p_values=corrected,
        rejected=rejected,
        method="bonferroni",
        alpha=alpha,
    )


def benjamini_hochberg(
    p_values: np.ndarray,
    alpha: float = 0.05,
) -> CorrectedResults:
    """Apply Benjamini-Hochberg procedure to control the False Discovery Rate.

    More powerful than Bonferroni: instead of controlling the probability
    of ANY false positive, it controls the expected PROPORTION of false
    positives among rejections.

    Example: if FDR = 5% and you reject 20 hypotheses, you expect ~1 of
    those 20 rejections to be a false positive. This is often acceptable.

    The algorithm:
        1. Sort p-values from smallest to largest
        2. For rank i (1-indexed), compute threshold: (i/m) * alpha
        3. Find the largest i where p_i <= threshold
        4. Reject all hypotheses with rank <= that i

    Args:
        p_values: Array of raw p-values from multiple tests
        alpha: Desired FDR level

    Returns:
        CorrectedResults with corrected p-values and rejection decisions
    """
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)

    # Sort and compute adjusted p-values
    sorted_indices = np.argsort(p_values)
    sorted_p = p_values[sorted_indices]
    adjusted = np.empty(m)
    for i in range(m):
        adjusted[i] = sorted_p[i] * m / (i + 1)

    # Enforce monotonicity (working backwards)
    for i in range(m - 2, -1, -1):
        adjusted[i] = min(adjusted[i], adjusted[i + 1])

    # Cap at 1.0 and map back to original order
    adjusted = np.minimum(adjusted, 1.0)
    corrected = np.empty(m)
    corrected[sorted_indices] = adjusted

    rejected = corrected < alpha

    return CorrectedResults(
        original_p_values=p_values,
        corrected_p_values=corrected,
        rejected=rejected,
        method="benjamini_hochberg",
        alpha=alpha,
    )
