"""Tests for power analysis."""

import numpy as np
import pytest

from validator.power import var_backtest_power


class TestPowerAnalysis:
    def test_power_increases_with_sample_size(self):
        result = var_backtest_power(
            true_breach_rate=0.03,
            confidence_level=0.99,
            sample_sizes=[250, 1000, 2000],
            n_simulations=2000,
            seed=42,
        )
        assert result.powers[0] < result.powers[-1]

    def test_power_increases_with_larger_effect(self):
        small_effect = var_backtest_power(
            true_breach_rate=0.015, sample_sizes=[1000],
            n_simulations=2000, seed=42,
        )
        large_effect = var_backtest_power(
            true_breach_rate=0.05, sample_sizes=[1000],
            n_simulations=2000, seed=42,
        )
        assert large_effect.powers[0] > small_effect.powers[0]

    def test_power_between_zero_and_one(self):
        result = var_backtest_power(
            true_breach_rate=0.03, sample_sizes=[250, 500],
            n_simulations=1000, seed=42,
        )
        assert np.all(result.powers >= 0)
        assert np.all(result.powers <= 1)

    def test_reproducible_with_seed(self):
        r1 = var_backtest_power(true_breach_rate=0.03, sample_sizes=[500], n_simulations=1000, seed=42)
        r2 = var_backtest_power(true_breach_rate=0.03, sample_sizes=[500], n_simulations=1000, seed=42)
        assert r1.powers[0] == pytest.approx(r2.powers[0])

    def test_result_fields_populated(self):
        result = var_backtest_power(
            true_breach_rate=0.03, sample_sizes=[250],
            n_simulations=500, seed=42,
        )
        assert result.true_breach_rate == 0.03
        assert result.expected_breach_rate == pytest.approx(0.01)
        assert result.n_simulations == 500
