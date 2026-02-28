"""Tests for bootstrap confidence intervals."""

import numpy as np
import pytest

from validator.bootstrap import bootstrap_ci, bootstrap_var_es


class TestBootstrapCI:
    def test_mean_ci_contains_true_value(self):
        rng = np.random.default_rng(42)
        data = rng.normal(0.0, 1.0, 1000)
        result = bootstrap_ci(data, np.mean, "mean", n_bootstrap=5000, seed=42)
        assert result.ci_lower < 0.0 < result.ci_upper

    def test_ci_width_decreases_with_more_data(self):
        rng = np.random.default_rng(42)
        small = rng.normal(0, 1, 100)
        large = rng.normal(0, 1, 10000)
        r_small = bootstrap_ci(small, np.mean, "mean", n_bootstrap=2000, seed=42)
        r_large = bootstrap_ci(large, np.mean, "mean", n_bootstrap=2000, seed=42)
        width_small = r_small.ci_upper - r_small.ci_lower
        width_large = r_large.ci_upper - r_large.ci_lower
        assert width_large < width_small

    def test_reproducible_with_seed(self):
        data = np.random.default_rng(0).normal(0, 1, 500)
        r1 = bootstrap_ci(data, np.mean, "mean", seed=123)
        r2 = bootstrap_ci(data, np.mean, "mean", seed=123)
        assert r1.ci_lower == r2.ci_lower
        assert r1.ci_upper == r2.ci_upper

    def test_bootstrap_distribution_length(self):
        data = np.random.default_rng(0).normal(0, 1, 200)
        result = bootstrap_ci(data, np.mean, "mean", n_bootstrap=5000, seed=42)
        assert len(result.bootstrap_distribution) == 5000


class TestBootstrapVarES:
    def test_returns_var_and_es(self):
        rng = np.random.default_rng(42)
        returns = rng.normal(-0.001, 0.02, 1000)
        results = bootstrap_var_es(returns, confidence_level=0.99, n_bootstrap=2000, seed=42)
        assert "var" in results
        assert "es" in results

    def test_es_worse_than_var(self):
        rng = np.random.default_rng(42)
        returns = rng.normal(-0.001, 0.02, 1000)
        results = bootstrap_var_es(returns, confidence_level=0.99, n_bootstrap=2000, seed=42)
        assert results["es"].point_estimate < results["var"].point_estimate

    def test_var_ci_ordered(self):
        rng = np.random.default_rng(42)
        returns = rng.normal(-0.001, 0.02, 1000)
        results = bootstrap_var_es(returns, confidence_level=0.99, n_bootstrap=2000, seed=42)
        var_r = results["var"]
        assert var_r.ci_lower <= var_r.point_estimate <= var_r.ci_upper

    def test_ci_level_widens_interval(self):
        """A 99% CI should be wider than a 95% CI around the same VaR estimate."""
        rng = np.random.default_rng(42)
        returns = rng.normal(-0.001, 0.02, 1000)
        r95 = bootstrap_var_es(returns, confidence_level=0.99, n_bootstrap=2000, ci_level=0.95, seed=42)
        r99 = bootstrap_var_es(returns, confidence_level=0.99, n_bootstrap=2000, ci_level=0.99, seed=42)
        width_95 = r95["var"].ci_upper - r95["var"].ci_lower
        width_99 = r99["var"].ci_upper - r99["var"].ci_lower
        assert width_99 > width_95
