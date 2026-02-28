"""Tests for effect size calculations."""

import numpy as np
import pytest

from validator.models import BacktestData
from validator.effect_size import breach_rate_ratio, conditional_coverage_gap


def _make_calibrated_data() -> BacktestData:
    rng = np.random.default_rng(42)
    returns = rng.normal(-0.001, 0.015, 1000)
    return BacktestData(returns=returns, var_estimates=np.full(1000, 0.034), confidence_level=0.99)


def _make_overbreaching_data() -> BacktestData:
    rng = np.random.default_rng(42)
    returns = rng.normal(-0.001, 0.015, 1000)
    return BacktestData(returns=returns, var_estimates=np.full(1000, 0.020), confidence_level=0.99)


class TestBreachRateRatio:
    def test_calibrated_near_one(self):
        result = breach_rate_ratio(_make_calibrated_data())
        assert 0.5 < result["ratio"] < 2.0

    def test_bad_model_ratio_high(self):
        result = breach_rate_ratio(_make_overbreaching_data())
        assert result["ratio"] > 1.5

    def test_has_interpretation(self):
        result = breach_rate_ratio(_make_calibrated_data())
        assert isinstance(result["interpretation"], str)
        assert len(result["interpretation"]) > 0

    def test_excess_breaches_sign(self):
        result = breach_rate_ratio(_make_overbreaching_data())
        assert result["excess_breaches"] > 0


class TestConditionalCoverageGap:
    def test_independent_breaches_small_gap(self):
        result = conditional_coverage_gap(_make_calibrated_data())
        assert result["gap"] < 0.10

    def test_has_transition_probabilities(self):
        result = conditional_coverage_gap(_make_calibrated_data())
        assert "pi01" in result
        assert "pi11" in result
        assert "pi_unconditional" in result

    def test_has_interpretation(self):
        result = conditional_coverage_gap(_make_calibrated_data())
        assert isinstance(result["interpretation"], str)
