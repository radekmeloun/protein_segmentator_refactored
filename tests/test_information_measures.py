"""Tests for information-theoretic association measures."""

import math
import pytest

from protein_segmentator.measures.information import (
    mutual_information,
    t_score,
    t_score_pair,
    differential_t_score,
)


class TestMutualInformation:
    def test_independent(self):
        """MI should be 0 when joint = marginal product."""
        result = mutual_information(0.04, 0.2, 0.2)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_positive_association(self):
        """MI should be positive when joint > marginal product."""
        result = mutual_information(0.1, 0.2, 0.2)
        assert result > 0

    def test_negative_association(self):
        """MI should be negative when joint < marginal product."""
        result = mutual_information(0.01, 0.2, 0.2)
        assert result < 0

    def test_zero_joint(self):
        """MI should be 0 when joint probability is zero."""
        assert mutual_information(0.0, 0.2, 0.3) == 0.0

    def test_zero_marginal(self):
        """MI should be 0 when a marginal is zero."""
        assert mutual_information(0.1, 0.0, 0.2) == 0.0


class TestTScore:
    def test_basic(self):
        """T-score with known values."""
        result = t_score(100, 100, 10, 1000)
        # Expected: (10 - 100*100/1000) / sqrt(10) = (10 - 10) / sqrt(10) = 0
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_positive(self):
        """T-score positive when observed > expected."""
        result = t_score(100, 100, 20, 1000)
        assert result > 0

    def test_zero_joint(self):
        """T-score is 0 when joint frequency is zero."""
        assert t_score(100, 100, 0, 1000) == 0.0


class TestTScorePair:
    def test_symmetric(self):
        """T-score pair is 0 when frequencies are equal."""
        assert t_score_pair(10.0, 10.0) == pytest.approx(0.0, abs=1e-10)

    def test_left_dominant(self):
        """Negative when left frequency is higher (original uses fyz - fxy)."""
        result = t_score_pair(20.0, 10.0)
        assert result < 0

    def test_right_dominant(self):
        """Positive when right frequency is higher (original uses fyz - fxy)."""
        result = t_score_pair(10.0, 20.0)
        assert result > 0

    def test_both_zero(self):
        """Returns 0 when both frequencies are 0."""
        assert t_score_pair(0.0, 0.0) == 0.0


class TestDifferentialTScore:
    def test_basic(self):
        """DTS is the difference of two t-score pairs."""
        assert differential_t_score(2.0, 1.0) == pytest.approx(1.0)
        assert differential_t_score(1.0, 3.0) == pytest.approx(-2.0)
