"""Generate realistic synthetic sample data with regime-switching volatility.

Three regimes:
  - Calm (days 1-400): vol ~1.5% daily
  - Crisis (days 401-600): vol ~3.0% daily (simulates a market shock)
  - Recovery (days 601-1000): vol ~1.8% daily

VaR estimates use a 250-day rolling historical simulation window,
updating daily like a real risk desk would compute.
"""

import numpy as np
import pandas as pd


def generate_sample_data(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 1000

    # Generate returns with regime-switching volatility
    returns = np.empty(n)
    returns[:400] = rng.normal(-0.0005, 0.015, 400)     # Calm
    returns[400:600] = rng.normal(-0.002, 0.030, 200)    # Crisis
    returns[600:] = rng.normal(-0.0005, 0.018, 400)      # Recovery

    # Rolling 250-day historical simulation VaR
    var_99 = np.empty(n)
    var_95 = np.empty(n)
    for i in range(n):
        window_start = max(0, i - 249)
        window = returns[window_start:i + 1]
        if len(window) < 30:
            var_99[i] = 0.035
            var_95[i] = 0.025
        else:
            var_99[i] = -np.percentile(window, 1)   # 99% VaR (positive)
            var_95[i] = -np.percentile(window, 5)   # 95% VaR (positive)

    # Generate dates (trading days only)
    dates = pd.bdate_range(start="2022-01-03", periods=n)

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "return": np.round(returns, 6),
        "var_99": np.round(var_99, 6),
        "var_95": np.round(var_95, 6),
    })

    return df


if __name__ == "__main__":
    df = generate_sample_data()
    df.to_csv("data/sample_returns.csv", index=False)
    print(f"Generated {len(df)} rows")
    print(f"Breach rate (99%): {(df['return'] < -df['var_99']).mean():.3f}")
    print(f"Breach rate (95%): {(df['return'] < -df['var_95']).mean():.3f}")
