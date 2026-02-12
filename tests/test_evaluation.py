"""Tests for evaluation metrics."""

import pytest

from protein_segmentator.evaluation.metrics import (
    evaluate_boundaries,
    read_positions,
    format_positions,
    positions_from_segmented_text,
)
from protein_segmentator.models.data_models import BoundaryPerformance


class TestEvaluateBoundaries:
    def test_perfect(self):
        """All predictions match reality."""
        perf = evaluate_boundaries([1, 5, 10], [1, 5, 10])
        assert perf.precision == 1.0
        assert perf.recall == 1.0
        assert perf.f_measure == 1.0

    def test_no_predictions(self):
        """No predictions made."""
        perf = evaluate_boundaries([], [1, 5, 10])
        assert perf.precision == 0.0
        assert perf.recall == 0.0
        assert perf.f_measure == 0.0

    def test_partial_match(self):
        """Some predictions match."""
        perf = evaluate_boundaries([1, 5], [1, 5, 10])
        assert perf.precision == 1.0
        assert perf.recall == pytest.approx(2 / 3)
        assert perf.true_positives == 2
        assert perf.false_negatives == 1

    def test_false_positives(self):
        """Extra predictions that don't match."""
        perf = evaluate_boundaries([1, 3, 5], [1, 5])
        assert perf.true_positives == 2
        assert perf.false_positives == 1

    def test_with_tolerance(self):
        """Predictions within tolerance should match."""
        perf = evaluate_boundaries([11], [10], tolerance=1)
        assert perf.true_positives == 1


class TestReadPositions:
    def test_read_positions(self, tmp_path):
        f = tmp_path / "pos.txt"
        f.write_text("26, 40, 49, 77, 84, ")
        positions = read_positions(f)
        assert positions == [26, 40, 49, 77, 84]

    def test_read_empty(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("")
        assert read_positions(f) == []


class TestFormatPositions:
    def test_format(self):
        assert format_positions([1, 5, 10]) == "1, 5, 10"


class TestBoundaryPerformance:
    def test_legacy_report(self):
        perf = BoundaryPerformance(
            real_positives=10,
            pred_positives=8,
            true_positives=6,
            false_positives=2,
            false_negatives=4,
        )
        report = perf.to_legacy_report()
        assert "pocet skutecnych p. =  10" in report
        assert "precision = 0.750" in report
        assert "recall = 0.600" in report
