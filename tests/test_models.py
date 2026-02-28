"""Tests for data models -- validation, immutability, edge cases."""

import numpy as np
import pytest

from validator.models import BacktestData, BacktestResult, BootstrapResult, CorrectedResults, PowerResult


class TestBacktestData:
    def test_valid_construction(self):
        data = BacktestData(
            returns=np.array([-0.01, 0.02, -0.03] * 10),
            var_estimates=np.array([0.025] * 30),
            confidence_level=0.99,
        )
        assert len(data.returns) == 30
        assert data.confidence_level == 0.99

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError, match="same length"):
            BacktestData(
                returns=np.array([-0.01, 0.02]),
                var_estimates=np.array([0.025]),
                confidence_level=0.99,
            )

    def test_too_few_observations_raises(self):
        with pytest.raises(ValueError, match="at least 10"):
            BacktestData(
                returns=np.array([-0.01] * 5),
                var_estimates=np.array([0.025] * 5),
                confidence_level=0.99,
            )

    def test_invalid_confidence_raises(self):
        with pytest.raises(ValueError, match="between 0 and 1"):
            BacktestData(
                returns=np.array([-0.01] * 20),
                var_estimates=np.array([0.025] * 20),
                confidence_level=1.5,
            )

    def test_negative_var_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            BacktestData(
                returns=np.array([-0.01] * 20),
                var_estimates=np.array([-0.025] * 20),
                confidence_level=0.99,
            )

    def test_immutable(self):
        data = BacktestData(
            returns=np.array([-0.01] * 20),
            var_estimates=np.array([0.025] * 20),
            confidence_level=0.99,
        )
        with pytest.raises(AttributeError):
            data.confidence_level = 0.95


class TestBacktestResult:
    def test_construction(self):
        result = BacktestResult(
            test_name="kupiec",
            statistic=3.84,
            p_value=0.05,
            reject=False,
            expected_breaches=7.5,
            actual_breaches=8,
        )
        assert result.test_name == "kupiec"
        assert result.details == {}


class TestBootstrapResult:
    def test_valid_construction(self):
        result = BootstrapResult(
            statistic_name="VaR_99",
            point_estimate=-0.03,
            ci_lower=-0.04,
            ci_upper=-0.02,
            confidence_level=0.95,
            n_bootstrap=1000,
            bootstrap_distribution=np.random.randn(1000),
        )
        assert result.statistic_name == "VaR_99"

    def test_too_few_bootstrap_raises(self):
        with pytest.raises(ValueError, match="at least 100"):
            BootstrapResult(
                statistic_name="VaR_99",
                point_estimate=-0.03,
                ci_lower=-0.04,
                ci_upper=-0.02,
                confidence_level=0.95,
                n_bootstrap=50,
                bootstrap_distribution=np.random.randn(50),
            )

    def test_inverted_ci_raises(self):
        with pytest.raises(ValueError, match="ci_lower"):
            BootstrapResult(
                statistic_name="VaR_99",
                point_estimate=-0.03,
                ci_lower=-0.02,
                ci_upper=-0.04,
                confidence_level=0.95,
                n_bootstrap=1000,
                bootstrap_distribution=np.random.randn(1000),
            )


class TestCorrectedResults:
    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="method must be"):
            CorrectedResults(
                original_p_values=np.array([0.01, 0.05]),
                corrected_p_values=np.array([0.02, 0.10]),
                rejected=np.array([True, False]),
                method="invalid",
                alpha=0.05,
            )


class TestPowerResult:
    def test_true_rate_must_exceed_expected(self):
        with pytest.raises(ValueError, match="must exceed"):
            PowerResult(
                sample_sizes=np.array([250, 500]),
                powers=np.array([0.2, 0.5]),
                true_breach_rate=0.005,
                expected_breach_rate=0.01,
                alpha=0.05,
                n_simulations=1000,
            )
