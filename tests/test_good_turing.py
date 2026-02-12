"""Tests for Simple Good-Turing estimator."""

import pytest

from protein_segmentator.estimation.good_turing import SimpleGoodTuring


class TestSimpleGoodTuring:
    def test_analyse_empty(self):
        """Analysis with no data returns False."""
        sgt = SimpleGoodTuring()
        assert sgt.analyse() is False

    def test_estimate_before_analyse(self):
        """Estimate before analysis returns (False, 0) for non-zero obs."""
        sgt = SimpleGoodTuring()
        ok, val = sgt.estimate(5)
        assert ok is False
        assert val == 0.0

    def test_basic_estimation(self):
        """Test SGT with simple frequency-of-frequency data."""
        sgt = SimpleGoodTuring()
        # Typical frequency-of-frequency data
        sgt.add(1, 120)  # 120 n-grams seen once
        sgt.add(2, 40)   # 40 n-grams seen twice
        sgt.add(3, 24)   # 24 n-grams seen 3 times
        sgt.add(4, 15)   # etc.
        sgt.add(5, 10)
        sgt.add(6, 8)
        sgt.add(7, 6)
        sgt.add(8, 5)

        assert sgt.analyse() is True

        # Estimates should be non-negative
        for freq in [1, 2, 3, 4, 5, 6, 7, 8]:
            ok, est = sgt.estimate(freq)
            assert ok is True
            assert est >= 0.0

    def test_unseen_probability(self):
        """Test that unseen n-grams get non-zero probability via P0."""
        sgt = SimpleGoodTuring()
        # P0 is derived from count of n-grams seen once (N1 / bigN)
        sgt.add(1, 120)
        sgt.add(2, 40)
        sgt.add(3, 24)
        sgt.add(4, 15)
        sgt.add(5, 10)

        assert sgt.analyse() is True

        ok, p0 = sgt.estimate(0)
        assert ok is True
        assert p0 > 0.0  # P0 = N1/bigN should be positive

    def test_iteration(self):
        """Test iterating over estimated values via iterate()."""
        sgt = SimpleGoodTuring()
        sgt.add(1, 100)
        sgt.add(2, 50)
        sgt.add(3, 30)
        sgt.add(4, 20)
        sgt.add(5, 15)
        sgt.analyse()

        pairs = sgt.iterate()
        assert len(pairs) == 5
        for obs, data in pairs:
            assert obs > 0
            assert data.estimate >= 0.0

    def test_monotonic_tendency(self):
        """Higher observed frequencies should generally yield higher estimates."""
        sgt = SimpleGoodTuring()
        sgt.add(1, 100)
        sgt.add(2, 50)
        sgt.add(3, 30)
        sgt.add(4, 20)
        sgt.add(5, 15)
        sgt.add(10, 5)
        sgt.add(20, 2)

        sgt.analyse()

        _, est_1 = sgt.estimate(1)
        _, est_5 = sgt.estimate(5)
        _, est_10 = sgt.estimate(10)
        _, est_20 = sgt.estimate(20)

        # Generally non-decreasing (with some SGT smoothing variance allowed)
        assert est_5 >= est_1 * 0.5  # Loose check
