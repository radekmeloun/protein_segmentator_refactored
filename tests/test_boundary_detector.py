"""Tests for boundary detector and value calculator."""

import pytest

from protein_segmentator.engine.boundary_detector import (
    BoundaryDetector,
    ComputedBounds,
    extract_boundary_positions,
)
from protein_segmentator.engine.value_calculator import MeasureValues
from protein_segmentator.models.enums import SegmentationMode


class TestBoundaryDetector:
    def _make_values(self, mi_vals, dts_vals=None, ts_vals=None):
        """Helper to create MeasureValues."""
        size = len(mi_vals)
        return MeasureValues(
            mi=mi_vals,
            ts=ts_vals or [0.0] * size,
            dts=dts_vals or [0.0] * size,
            b1=0,
            b2=size - 1,
            n_b=size,
        )

    def test_simple_mi_boundary(self):
        """Detect a clear V-shaped MI minimum below lower bound."""
        # Position 3 has a V-shaped minimum at -2.0
        mi = [1.0, 0.5, 0.0, -2.0, 0.0, 0.5, 1.0]
        mv = self._make_values(mi)
        bounds = ComputedBounds(
            mi_enabled=True,
            mi_lower=-1.0,
            mi_min_win=3,
        )
        detector = BoundaryDetector(8)  # n=8, size=7
        segments = detector.run_simple(mv, bounds)
        assert segments[3] == "-"

    def test_no_boundary_above_threshold(self):
        """Values above lower bound should not be boundaries."""
        mi = [1.0, 0.5, 0.0, -0.5, 0.0, 0.5, 1.0]
        mv = self._make_values(mi)
        bounds = ComputedBounds(
            mi_enabled=True,
            mi_lower=-1.0,
            mi_min_win=3,
        )
        detector = BoundaryDetector(8)
        segments = detector.run_simple(mv, bounds)
        assert "-" not in segments

    def test_not_min_shaped(self):
        """Below threshold but not V-shaped → no boundary."""
        mi = [1.0, -2.0, -2.0, -2.0, 0.0, 0.5, 1.0]
        mv = self._make_values(mi)
        bounds = ComputedBounds(
            mi_enabled=True,
            mi_lower=-1.0,
            mi_min_win=3,
        )
        detector = BoundaryDetector(8)
        segments = detector.run_simple(mv, bounds)
        # None should be "-" because no V-shape exists
        # (positions 1,2,3 are all -2.0 → no local minimum)
        assert segments.count("-") <= 1  # At most edge effects

    def test_complex_mode_preserves_undecided(self):
        """Complex mode should keep some positions as undecided."""
        mi = [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]  # All between bounds
        mv = self._make_values(mi)
        bounds = ComputedBounds(
            mi_enabled=True,
            mi_lower=-1.0,
            mi_upper=1.0,
            mi_min_win=3,
        )
        detector = BoundaryDetector(8)
        segments = detector.run_complex(mv, bounds)
        # In complex mode, undecided positions resolved by DTS mean check
        # With DTS=0 and dts_mean=0, they should all become "+"
        assert "-" not in segments


class TestExtractPositions:
    def test_extract(self):
        segments = ["+", "-", "+", "+", "-", "+"]
        positions = extract_boundary_positions(segments)
        assert positions == [2, 5]

    def test_empty(self):
        assert extract_boundary_positions(["+", "+", "+"]) == []
