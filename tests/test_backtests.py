"""Tests for Kupiec and Christoffersen VaR backtests."""

import numpy as np
import pytest

from validator.models import BacktestData
from validator.backtests import kupiec_test, christoffersen_test


def _make_good_model_data(n: int = 1000, seed: int = 42) -> BacktestData:
    rng = np.random.default_rng(seed)
    returns = rng.normal(-0.001, 0.015, n)
    var_99 = np.full(n, 0.036)
    return BacktestData(returns=returns, var_estimates=var_99, confidence_level=0.99)


def _make_bad_model_data(n: int = 1000, seed: int = 42) -> BacktestData:
    rng = np.random.default_rng(seed)
    returns = rng.normal(-0.001, 0.015, n)
    var_99 = np.full(n, 0.025)
    return BacktestData(returns=returns, var_estimates=var_99, confidence_level=0.99)


def _make_clustered_data(n: int = 1000, seed: int = 42) -> BacktestData:
    rng = np.random.default_rng(seed)
    returns = np.empty(n)
    returns[:400] = rng.normal(-0.001, 0.010, 400)
    returns[400:600] = rng.normal(-0.005, 0.035, 200)
    returns[600:] = rng.normal(-0.001, 0.012, 400)
    var_99 = np.full(n, 0.028)
    return BacktestData(returns=returns, var_estimates=var_99, confidence_level=0.99)


class TestKupiec:
    def test_good_model_passes(self):
        data = _make_good_model_data()
        result = kupiec_test(data)
        assert result.test_name == "kupiec"
        assert not result.reject, f"Good model should pass, p={result.p_value:.4f}"

    def test_bad_model_fails(self):
        data = _make_bad_model_data()
        result = kupiec_test(data)
        assert result.reject, f"Bad model should fail, p={result.p_value:.4f}"

    def test_breach_count_correct(self):
        data = _make_good_model_data()
        result = kupiec_test(data)
        breaches = (data.returns < -data.var_estimates).sum()
        assert result.actual_breaches == breaches

    def test_p_value_in_range(self):
        data = _make_good_model_data()
        result = kupiec_test(data)
        assert 0 <= result.p_value <= 1

    def test_zero_breaches_small_sample(self):
        """With 100 observations and 99% VaR, zero breaches is plausible (expected: 1)."""
        data = BacktestData(
            returns=np.array([0.01] * 100),
            var_estimates=np.array([0.005] * 100),
            confidence_level=0.99,
        )
        result = kupiec_test(data)
        assert result.actual_breaches == 0
        assert result.statistic > 0
        assert 0 <= result.p_value <= 1

    def test_zero_breaches_large_sample_rejects(self):
        """With 1000 observations and 99% VaR, zero breaches is implausible
        (expected: 10) -- the model is over-conservative."""
        data = BacktestData(
            returns=np.array([0.01] * 1000),
            var_estimates=np.array([0.005] * 1000),
            confidence_level=0.99,
        )
        result = kupiec_test(data)
        assert result.actual_breaches == 0
        assert result.reject, f"Over-conservative model should fail, p={result.p_value:.6f}"

    def test_details_populated(self):
        data = _make_good_model_data()
        result = kupiec_test(data)
        assert "observed_rate" in result.details
        assert "expected_rate" in result.details


class TestChristoffersen:
    def test_independent_breaches_pass(self):
        data = _make_good_model_data()
        result = christoffersen_test(data)
        assert result.test_name == "christoffersen"
        assert not result.reject, f"Independent breaches should pass, p={result.p_value:.4f}"

    def test_clustered_breaches_detected(self):
        data = _make_clustered_data()
        result = christoffersen_test(data)
        assert result.details["pi11"] != result.details["pi01"]

    def test_transition_matrix_sums(self):
        data = _make_good_model_data()
        result = christoffersen_test(data)
        d = result.details
        total = d["n00"] + d["n01"] + d["n10"] + d["n11"]
        assert total == len(data.returns) - 1

    def test_p_value_in_range(self):
        data = _make_good_model_data()
        result = christoffersen_test(data)
        assert 0 <= result.p_value <= 1
