"""Automated validation report -- ties all tests together.

In practice, a risk model validation isn't just one test -- it's a
comprehensive assessment combining multiple backtests, effect sizes,
and corrections. Regulators (Basel Committee, PRA, OCC) expect a
structured report with clear pass/fail decisions.

This module produces a console-formatted validation report with a
traffic light system:
    GREEN  -- model passes all tests, effect sizes acceptable
    AMBER  -- borderline results, manual review recommended
    RED    -- model fails, requires remediation

The report follows the structure of a typical regulatory submission:
    1. Executive summary (pass/fail/review)
    2. Backtest results (Kupiec + Christoffersen)
    3. Effect sizes (how wrong is the model?)
    4. Bootstrap CIs (uncertainty in risk metrics)
    5. Recommendation
"""

import numpy as np

from validator.models import BacktestData


def generate_report(
    data: BacktestData,
    desk_name: str = "Trading Desk",
    n_bootstrap: int = 10_000,
    alpha: float = 0.05,
) -> str:
    """Generate a comprehensive VaR model validation report.

    Runs all available tests, computes effect sizes, and produces a
    formatted console report with traffic light assessments.

    Args:
        data: BacktestData with returns, var_estimates, and confidence_level
        desk_name: Name of the desk/portfolio being validated
        n_bootstrap: Number of bootstrap resamples for CIs
        alpha: Significance level for all tests

    Returns:
        Formatted string report ready for console output
    """
    from validator.backtests import kupiec_test, christoffersen_test
    from validator.effect_size import breach_rate_ratio, conditional_coverage_gap
    from validator.bootstrap import bootstrap_var_es

    kupiec = kupiec_test(data, alpha)
    chris = christoffersen_test(data, alpha)
    brr = breach_rate_ratio(data)
    ccg = conditional_coverage_gap(data)
    boot = bootstrap_var_es(
        data.returns, confidence_level=data.confidence_level, n_bootstrap=n_bootstrap, seed=42,
    )

    # Traffic light determination
    if kupiec.reject or chris.reject or brr["ratio"] > 2.0:
        light = "\U0001f534 FAIL"
    elif kupiec.p_value < 0.10 or chris.p_value < 0.10 or brr["ratio"] > 1.5 or ccg["gap"] > 0.05:
        light = "\U0001f7e1 REVIEW"
    else:
        light = "\U0001f7e2 PASS"

    conf = int(data.confidence_level * 100)
    var_r = boot["var"]
    es_r = boot["es"]

    lines = [
        "",
        "\u2550" * 50,
        f"  VaR Model Validation Report \u2014 {desk_name}",
        "\u2550" * 50,
        "",
        f"  Overall Assessment: {light}",
        "",
        "\u2500\u2500 Backtest Results " + "\u2500" * 32,
        f"  Kupiec (POF):",
        f"    Statistic: {kupiec.statistic:.4f}  |  p-value: {kupiec.p_value:.4f}  |  {'FAIL' if kupiec.reject else 'PASS'}",
        f"    Breaches: {kupiec.actual_breaches} / {kupiec.expected_breaches:.1f} expected",
        "",
        f"  Christoffersen (Independence):",
        f"    Statistic: {chris.statistic:.4f}  |  p-value: {chris.p_value:.4f}  |  {'FAIL' if chris.reject else 'PASS'}",
        "",
        "\u2500\u2500 Effect Sizes " + "\u2500" * 36,
        f"  Breach Rate Ratio: {brr['ratio']:.2f}  ({brr['interpretation']})",
        f"  Coverage Gap: {ccg['gap']:.4f}  ({ccg['interpretation']})",
        "",
        "\u2500\u2500 Bootstrap Confidence Intervals " + "\u2500" * 18,
        f"  VaR ({conf}%): {var_r.point_estimate:.4f}  [{var_r.ci_lower:.4f}, {var_r.ci_upper:.4f}]",
        f"  ES  ({conf}%): {es_r.point_estimate:.4f}  [{es_r.ci_lower:.4f}, {es_r.ci_upper:.4f}]",
        "",
        "\u2500\u2500 Recommendation " + "\u2500" * 34,
    ]

    if "\U0001f534" in light:
        lines.append("  Model FAILS validation. Remediate before next regulatory review.")
        lines.append("  Consider recalibrating vol estimates or switching methodology.")
    elif "\U0001f7e1" in light:
        lines.append("  Borderline results. Manual review recommended.")
        lines.append("  Monitor closely over the next quarter.")
    else:
        lines.append("  Model passes all tests. No action required.")

    lines.append("\u2550" * 50)
    lines.append("")

    return "\n".join(lines)
