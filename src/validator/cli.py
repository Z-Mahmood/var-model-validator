"""Command-line interface for the risk model validation toolkit.

Three commands, matching the validation workflow:

    validator backtest   -- Run Kupiec & Christoffersen on a dataset
    validator bootstrap  -- Bootstrap CIs for VaR and Expected Shortfall
    validator validate   -- Full validation report (everything together)

Usage:
    validator backtest --data data/sample_returns.csv --confidence 0.99
    validator bootstrap --data data/sample_returns.csv --confidence 0.99 --n-bootstrap 10000
    validator validate --data data/sample_returns.csv --desk "WTI Crude"
"""

import click
import numpy as np
import pandas as pd

from validator.models import BacktestData


@click.group()
def main() -> None:
    """Risk Model Validation Toolkit -- VaR backtesting and diagnostics."""
    pass


@main.command()
@click.option(
    "--data", "-d",
    type=click.Path(exists=True),
    required=True,
    help="Path to CSV with columns: date, return, var_99 (and/or var_95)",
)
@click.option(
    "--confidence", "-c",
    type=float,
    default=0.99,
    show_default=True,
    help="VaR confidence level (0.95 or 0.99)",
)
@click.option(
    "--alpha", "-a",
    type=float,
    default=0.05,
    show_default=True,
    help="Significance level for tests",
)
def backtest(data: str, confidence: float, alpha: float) -> None:
    """Run Kupiec and Christoffersen backtests on VaR predictions."""
    from validator.backtests import kupiec_test, christoffersen_test

    df = pd.read_csv(data)
    var_col = f"var_{int(confidence * 100)}"
    backtest_data = BacktestData(
        returns=df["return"].values,
        var_estimates=df[var_col].values,
        confidence_level=confidence,
    )

    kupiec_result = kupiec_test(backtest_data, alpha)
    chris_result = christoffersen_test(backtest_data, alpha)

    for r in [kupiec_result, chris_result]:
        status = click.style("FAIL", fg="red") if r.reject else click.style("PASS", fg="green")
        click.echo(f"{r.test_name:20s}  stat={r.statistic:.4f}  p={r.p_value:.4f}  {status}")


@main.command()
@click.option(
    "--data", "-d",
    type=click.Path(exists=True),
    required=True,
    help="Path to CSV with columns: date, return",
)
@click.option(
    "--confidence", "-c",
    type=float,
    default=0.99,
    show_default=True,
    help="VaR confidence level",
)
@click.option(
    "--n-bootstrap", "-n",
    type=int,
    default=10_000,
    show_default=True,
    help="Number of bootstrap resamples",
)
def bootstrap(data: str, confidence: float, n_bootstrap: int) -> None:
    """Bootstrap confidence intervals for VaR and Expected Shortfall."""
    from validator.bootstrap import bootstrap_var_es

    df = pd.read_csv(data)
    results = bootstrap_var_es(
        df["return"].values, confidence_level=confidence, n_bootstrap=n_bootstrap, seed=42,
    )

    for name, r in results.items():
        click.echo(
            f"{r.statistic_name}: {r.point_estimate:.4f}  "
            f"[95% CI: {r.ci_lower:.4f}, {r.ci_upper:.4f}]"
        )


@main.command()
@click.option(
    "--data", "-d",
    type=click.Path(exists=True),
    required=True,
    help="Path to CSV with columns: date, return, var_99 (and/or var_95)",
)
@click.option(
    "--desk", "-k",
    type=str,
    default="Trading Desk",
    show_default=True,
    help="Name of the desk/portfolio being validated",
)
@click.option(
    "--confidence", "-c",
    type=float,
    default=0.99,
    show_default=True,
    help="VaR confidence level",
)
def validate(data: str, desk: str, confidence: float) -> None:
    """Run full validation report -- backtests, bootstrap, effect sizes."""
    from validator.report import generate_report

    df = pd.read_csv(data)
    var_col = f"var_{int(confidence * 100)}"
    backtest_data = BacktestData(
        returns=df["return"].values,
        var_estimates=df[var_col].values,
        confidence_level=confidence,
    )

    report = generate_report(backtest_data, desk_name=desk)
    click.echo(report)


if __name__ == "__main__":
    main()
