# VaR Model Validation Toolkit

Regulatory-grade VaR model validation using the same statistical tests required under Basel II/III. Backtesting, bootstrap confidence intervals, effect sizes, and automated traffic light reporting.

## Features

- **Kupiec test** (Proportion of Failures) -- does the model produce the right number of breaches?
- **Christoffersen test** (Conditional Coverage) -- are breaches independent, or do they cluster during crises?
- **Bootstrap confidence intervals** for VaR and Expected Shortfall -- how uncertain are your risk estimates?
- **Multiple testing corrections** (Bonferroni, Benjamini-Hochberg) -- validate 50 desks without false alarms
- **Power analysis** -- how much data do you actually need to detect a miscalibrated 99% VaR model?
- **Effect sizes** -- the model failed, but HOW wrong is it? Breach rate ratios and clustering severity
- **Traffic light report** -- automated PASS / REVIEW / FAIL assessment with actionable recommendations

## Quick Start

```bash
git clone https://github.com/Z-Mahmood/var-model-validator.git
cd var-model-validator
pip install -e ".[dev]"
validator validate --data data/sample_returns.csv --desk "WTI Crude Desk"
```

## Example Output

The sample data includes a volatility regime shift (calm -> crisis -> recovery), which causes the rolling-window VaR model to lag behind actual risk -- exactly the scenario these tests are designed to catch.

```
$ validator validate --data data/sample_returns.csv --desk "WTI Crude Desk"

══════════════════════════════════════════════════
  VaR Model Validation Report -- WTI Crude Desk
══════════════════════════════════════════════════

  Overall Assessment: FAIL

-- Backtest Results ----------------------------------
  Kupiec (POF):
    Statistic: 6.4725  |  p-value: 0.0110  |  FAIL
    Breaches: 19 / 10.0 expected

  Christoffersen (Independence):
    Statistic: 8.2140  |  p-value: 0.0042  |  FAIL

-- Effect Sizes --------------------------------------
  Breach Rate Ratio: 1.90  (Clearly miscalibrated)
  Coverage Gap: 0.1416  (Severe clustering)

-- Bootstrap Confidence Intervals --------------------
  VaR (99%): -0.0553  [-0.0642, -0.0471]
  ES  (99%): -0.0679  [-0.0759, -0.0572]

-- Recommendation ------------------------------------
  Model FAILS validation. Remediate before next
  regulatory review. Consider recalibrating vol
  estimates or switching methodology.
══════════════════════════════════════════════════
```

Individual commands are also available:

```bash
# Run backtests only
validator backtest --data data/sample_returns.csv --confidence 0.99

# Bootstrap CIs for VaR and Expected Shortfall
validator bootstrap --data data/sample_returns.csv --confidence 0.99
```

## Architecture

```
src/validator/
├── models.py        Immutable data classes (BacktestData, BacktestResult, etc.)
├── backtests.py     Kupiec & Christoffersen likelihood ratio tests
├── bootstrap.py     Generic bootstrap CI engine + VaR/ES wrapper
├── corrections.py   Bonferroni (FWER) and Benjamini-Hochberg (FDR)
├── power.py         Monte Carlo power analysis for VaR backtesting
├── effect_size.py   Breach rate ratio and conditional coverage gap
├── report.py        Traffic light report generator
└── cli.py           Click CLI (backtest, bootstrap, validate)
```

The validation pipeline runs: backtests -> effect sizes -> bootstrap CIs -> traffic light decision -> formatted report.

## Why VaR Backtesting Matters

Banks produce daily VaR forecasts: "we expect to lose at most $X with 99% confidence." Regulators require backtesting to verify these claims actually hold up.

**Kupiec (1995)** checks the overall breach rate. A 99% VaR that breaches on 3% of days instead of 1% means the model systematically underestimates risk.

**Christoffersen (1998)** checks whether breaches are independent. Even if the overall rate is correct, breaches clustering during crises (three bad days in a row, then nothing for months) indicates the model doesn't adapt to volatility regimes.

Under Basel II/III, failing these tests means the bank must hold more capital in reserve -- directly impacting profitability. The traffic light system (green/amber/red) maps to regulatory capital multipliers.

## Sample Data

`data/sample_returns.csv` contains 1000 trading days (~4 years) of synthetic returns with three volatility regimes:

| Regime | Days | Daily Vol | Description |
|--------|------|-----------|-------------|
| Calm | 1-400 | ~1.5% | Normal market conditions |
| Crisis | 401-600 | ~3.0% | Market shock (vol doubles) |
| Recovery | 601-1000 | ~1.8% | Gradual normalization |

VaR estimates use a 250-day rolling historical simulation window that updates daily. During the crisis, the rolling window lags behind the vol spike -- producing clustered breaches that both Kupiec and Christoffersen detect.

To generate fresh data: `python scripts/generate_sample_data.py`

## Limitations

- **Single confidence level per run** -- validates one VaR level (95% or 99%) at a time
- **Assumes known VaR estimates** -- you supply pre-computed VaR predictions via CSV, not raw positions
- **Flat significance level** -- uses a fixed alpha across all tests (default 0.05)
- **No real-time data** -- works with historical CSV files, not live feeds
- **Single desk per report** -- for multi-desk validation with corrections, use the library API directly

For production risk systems, you'd typically add: GARCH-based VaR estimation, desk-level aggregation with correlation adjustments, and integration with your market data infrastructure.

## Running Tests

```bash
pytest tests/ -v
```

56 tests covering backtests, bootstrap, corrections, power analysis, effect sizes, and report generation.

## Author

**Zain Mahmood** -- Quantitative Risk & Data | Energy & Commodities

- [LinkedIn](https://www.linkedin.com/in/zain-mahmood-risk-data/)
- [GitHub](https://github.com/Z-Mahmood)

## License

MIT
