"""Data models for risk model validation.

These are immutable value objects -- once created, they don't change.
A validation run may test many models across many desks, and you don't
want a bug accidentally mutating results mid-analysis.

This toolkit validates VaR (Value at Risk) models using the same
statistical methods regulators require: backtesting (Kupiec, Christoffersen),
bootstrap confidence intervals, multiple testing corrections, and power analysis.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, slots=True)
class BacktestData:
    """Historical P&L and VaR predictions for backtesting.

    A risk desk produces daily VaR forecasts ("we expect to lose at most
    $X with 99% confidence"). Backtesting checks if those forecasts were
    accurate by comparing them against actual P&L outcomes.

    A "breach" occurs when the actual loss exceeds the VaR prediction.
    For a well-calibrated 99% VaR model, you'd expect breaches on ~1%
    of trading days -- too many breaches means the model underestimates
    risk, too few means it's overly conservative (tying up excess capital).

    Attributes:
        returns: Daily P&L or returns series. Negative values = losses.
        var_estimates: Predicted VaR for each day. Positive numbers
                       representing the loss threshold.
        confidence_level: The VaR confidence level, e.g. 0.99 for 99% VaR.
                          Expected breach rate = 1 - confidence_level.
    """

    returns: np.ndarray
    var_estimates: np.ndarray
    confidence_level: float

    def __post_init__(self) -> None:
        if not isinstance(self.returns, np.ndarray):
            raise TypeError(f"returns must be a numpy array, got {type(self.returns).__name__}")
        if not isinstance(self.var_estimates, np.ndarray):
            raise TypeError(
                f"var_estimates must be a numpy array, got {type(self.var_estimates).__name__}"
            )
        if len(self.returns) != len(self.var_estimates):
            raise ValueError(
                f"returns and var_estimates must have the same length, "
                f"got {len(self.returns)} and {len(self.var_estimates)}"
            )
        if len(self.returns) < 10:
            raise ValueError(
                f"Need at least 10 observations for backtesting, got {len(self.returns)}"
            )
        if not 0 < self.confidence_level < 1:
            raise ValueError(
                f"confidence_level must be between 0 and 1, got {self.confidence_level}"
            )
        if np.any(self.var_estimates < 0):
            raise ValueError("var_estimates must be non-negative (they represent loss thresholds)")


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Result from a single VaR backtest (Kupiec or Christoffersen).

    Each backtest produces a test statistic and p-value. The null hypothesis
    is that the VaR model is correctly calibrated:
      - H0: The model's breach rate matches the expected rate
      - H1: The model is miscalibrated

    If reject=True, the model FAILS the backtest -- regulators would
    require the bank to increase capital reserves.

    Attributes:
        test_name: Identifier, e.g. "kupiec" or "christoffersen"
        statistic: The test statistic (likelihood ratio, chi-squared, etc.)
        p_value: Probability of observing this result if H0 is true.
                 Small p-value -> evidence against H0 -> model fails.
        reject: True if p_value < significance level. Model fails the test.
        expected_breaches: How many breaches a correct model would produce.
                           = n_observations * (1 - confidence_level)
        actual_breaches: How many breaches actually occurred.
        details: Test-specific extra information (e.g. transition matrix
                 for Christoffersen, likelihood values for Kupiec).
    """

    test_name: str
    statistic: float
    p_value: float
    reject: bool
    expected_breaches: float
    actual_breaches: int
    details: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """Result from a bootstrap confidence interval estimation.

    Bootstrap is a non-parametric method: resample with replacement from
    your data, compute the statistic each time, and use the distribution
    of bootstrap statistics to build confidence intervals.

    Especially useful for risk metrics where the sampling distribution is
    unknown or hard to derive analytically (e.g. Expected Shortfall,
    Sharpe ratio, maximum drawdown).

    Attributes:
        statistic_name: What was estimated, e.g. "VaR_99", "ES_99", "sharpe"
        point_estimate: The statistic computed on the original sample
        ci_lower: Lower bound of the confidence interval
        ci_upper: Upper bound of the confidence interval
        confidence_level: CI level, e.g. 0.95 for a 95% CI
        n_bootstrap: Number of bootstrap resamples used
        bootstrap_distribution: Array of all bootstrap statistics (for plotting)
    """

    statistic_name: str
    point_estimate: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    n_bootstrap: int
    bootstrap_distribution: np.ndarray

    def __post_init__(self) -> None:
        if not 0 < self.confidence_level < 1:
            raise ValueError(
                f"confidence_level must be between 0 and 1, got {self.confidence_level}"
            )
        if self.n_bootstrap < 100:
            raise ValueError(
                f"Need at least 100 bootstrap resamples for meaningful CIs, got {self.n_bootstrap}"
            )
        if self.ci_lower > self.ci_upper:
            raise ValueError(
                f"ci_lower ({self.ci_lower}) cannot exceed ci_upper ({self.ci_upper})"
            )


@dataclass(frozen=True, slots=True)
class CorrectedResults:
    """Results from applying multiple testing corrections.

    When you test 50 risk factors across 10 desks (= 500 hypothesis tests),
    some will be "significant" purely by chance. Multiple testing corrections
    adjust p-values to control the rate of false discoveries.

    Two approaches:
      - Bonferroni: controls FWER (probability of ANY false positive).
        Conservative -- may miss real effects.
      - Benjamini-Hochberg: controls FDR (proportion of false positives
        among rejections). Less conservative -- better for exploratory analysis.

    Attributes:
        original_p_values: The raw, uncorrected p-values
        corrected_p_values: P-values after applying the correction
        rejected: Boolean array -- True where corrected p-value < alpha
        method: Which correction was applied ("bonferroni" or "benjamini_hochberg")
        alpha: The significance level used for rejection decisions
    """

    original_p_values: np.ndarray
    corrected_p_values: np.ndarray
    rejected: np.ndarray
    method: str
    alpha: float

    def __post_init__(self) -> None:
        if len(self.original_p_values) != len(self.corrected_p_values):
            raise ValueError("original and corrected p-value arrays must have the same length")
        if self.method not in ("bonferroni", "benjamini_hochberg"):
            raise ValueError(
                f"method must be 'bonferroni' or 'benjamini_hochberg', got '{self.method}'"
            )
        if not 0 < self.alpha < 1:
            raise ValueError(f"alpha must be between 0 and 1, got {self.alpha}")


@dataclass(frozen=True, slots=True)
class PowerResult:
    """Result from a power analysis for VaR backtesting.

    Power = probability of detecting a miscalibrated model when it IS
    miscalibrated. A backtest with low power is dangerous: it gives
    false comfort that a bad model is acceptable.

    For 99% VaR, power is notoriously low with typical sample sizes
    (250 trading days = ~1 year). You might need 3-5 years of daily
    data to reliably detect a model that breaches at 2% instead of 1%.

    Attributes:
        sample_sizes: Array of sample sizes tested (trading days)
        powers: Estimated power at each sample size
        true_breach_rate: The actual breach rate of the miscalibrated model
        expected_breach_rate: What a correct model would produce (1 - confidence_level)
        alpha: Significance level used in the underlying test
        n_simulations: Number of Monte Carlo simulations per sample size
    """

    sample_sizes: np.ndarray
    powers: np.ndarray
    true_breach_rate: float
    expected_breach_rate: float
    alpha: float
    n_simulations: int

    def __post_init__(self) -> None:
        if len(self.sample_sizes) != len(self.powers):
            raise ValueError("sample_sizes and powers must have the same length")
        if not 0 < self.true_breach_rate < 1:
            raise ValueError(
                f"true_breach_rate must be between 0 and 1, got {self.true_breach_rate}"
            )
        if not 0 < self.expected_breach_rate < 1:
            raise ValueError(
                f"expected_breach_rate must be between 0 and 1, got {self.expected_breach_rate}"
            )
        if self.true_breach_rate <= self.expected_breach_rate:
            raise ValueError(
                f"true_breach_rate ({self.true_breach_rate}) must exceed "
                f"expected_breach_rate ({self.expected_breach_rate}) -- "
                "power analysis tests your ability to detect a WORSE model"
            )
