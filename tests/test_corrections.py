"""Tests for multiple testing corrections."""

import numpy as np
import pytest

from validator.corrections import bonferroni_correction, benjamini_hochberg


class TestBonferroni:
    def test_corrected_p_values_increase(self):
        p = np.array([0.01, 0.03, 0.05])
        result = bonferroni_correction(p)
        assert np.all(result.corrected_p_values >= result.original_p_values)

    def test_capped_at_one(self):
        p = np.array([0.5, 0.8])
        result = bonferroni_correction(p)
        assert np.all(result.corrected_p_values <= 1.0)

    def test_single_test_unchanged(self):
        p = np.array([0.03])
        result = bonferroni_correction(p)
        assert result.corrected_p_values[0] == pytest.approx(0.03)

    def test_rejection_at_corrected_level(self):
        p = np.array([0.001, 0.03, 0.20])
        result = bonferroni_correction(p, alpha=0.05)
        assert result.rejected[0]
        assert not result.rejected[1]
        assert not result.rejected[2]


class TestBenjaminiHochberg:
    def test_less_conservative_than_bonferroni(self):
        p = np.array([0.001, 0.01, 0.03, 0.05, 0.10])
        bon = bonferroni_correction(p, alpha=0.05)
        bh = benjamini_hochberg(p, alpha=0.05)
        assert bh.rejected.sum() >= bon.rejected.sum()

    def test_monotonicity(self):
        p = np.array([0.001, 0.004, 0.01, 0.02, 0.05])
        result = benjamini_hochberg(p)
        sorted_corrected = result.corrected_p_values[np.argsort(result.original_p_values)]
        for i in range(len(sorted_corrected) - 1):
            assert sorted_corrected[i] <= sorted_corrected[i + 1] + 1e-10

    def test_no_false_rejections_under_null(self):
        rng = np.random.default_rng(42)
        p = rng.uniform(0, 1, 50)
        result = benjamini_hochberg(p, alpha=0.05)
        assert result.rejected.sum() <= 5

    def test_corrected_capped_at_one(self):
        p = np.array([0.5, 0.8, 0.9])
        result = benjamini_hochberg(p)
        assert np.all(result.corrected_p_values <= 1.0)
