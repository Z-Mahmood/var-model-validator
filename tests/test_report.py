"""Tests for the validation report generator."""

import numpy as np
import pytest

from validator.models import BacktestData
from validator.report import generate_report


def _make_passing_data() -> BacktestData:
    rng = np.random.default_rng(42)
    returns = rng.normal(-0.001, 0.015, 1000)
    return BacktestData(returns=returns, var_estimates=np.full(1000, 0.034), confidence_level=0.99)


def _make_failing_data() -> BacktestData:
    rng = np.random.default_rng(42)
    returns = rng.normal(-0.001, 0.015, 1000)
    return BacktestData(returns=returns, var_estimates=np.full(1000, 0.018), confidence_level=0.99)


class TestReport:
    def test_report_is_string(self):
        report = generate_report(_make_passing_data(), n_bootstrap=500)
        assert isinstance(report, str)

    def test_report_contains_desk_name(self):
        report = generate_report(_make_passing_data(), desk_name="WTI Crude", n_bootstrap=500)
        assert "WTI Crude" in report

    def test_report_contains_kupiec(self):
        report = generate_report(_make_passing_data(), n_bootstrap=500)
        assert "Kupiec" in report

    def test_report_contains_christoffersen(self):
        report = generate_report(_make_passing_data(), n_bootstrap=500)
        assert "Christoffersen" in report

    def test_passing_model_shows_pass(self):
        report = generate_report(_make_passing_data(), n_bootstrap=500)
        assert "PASS" in report

    def test_failing_model_shows_fail(self):
        report = generate_report(_make_failing_data(), n_bootstrap=500)
        assert "FAIL" in report

    def test_report_contains_bootstrap_ci(self):
        report = generate_report(_make_passing_data(), n_bootstrap=500)
        assert "VaR" in report
        assert "ES" in report
