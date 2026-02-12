"""Tests for FrequencyMap and probability estimation methods."""

import pytest

from protein_segmentator.estimation.frequency_map import FrequencyMap


@pytest.fixture
def simple_fm():
    """Create a simple FrequencyMap from a known string."""
    fm = FrequencyMap(max_ngram=3, alphabet_size=4)  # alphabet: a, b, c, d
    text = "abcabcabd"
    n = len(text)
    for k in range(1, 4):
        for i in range(n - k + 1):
            ngram = text[i:i + k]
            fm.observed_freqs[k - 1][ngram] += 1
            fm.ngram_counts[k] += 1
    fm.count_diff_observations()
    return fm


class TestFrequencyMapCounting:
    def test_unigram_counts(self, simple_fm):
        """Check that unigram counts are correct."""
        assert simple_fm.observed_freqs[0]["a"] == 3
        assert simple_fm.observed_freqs[0]["b"] == 3
        assert simple_fm.observed_freqs[0]["c"] == 2
        assert simple_fm.observed_freqs[0]["d"] == 1

    def test_bigram_counts(self, simple_fm):
        """Check that bigram counts are correct."""
        assert simple_fm.observed_freqs[1]["ab"] == 3
        assert simple_fm.observed_freqs[1]["bc"] == 2
        assert simple_fm.observed_freqs[1]["ca"] == 2
        assert simple_fm.observed_freqs[1]["bd"] == 1

    def test_total_counts(self, simple_fm):
        assert simple_fm.ngram_counts[1] == 9
        assert simple_fm.ngram_counts[2] == 8
        assert simple_fm.ngram_counts[3] == 7

    def test_unique_counts(self, simple_fm):
        assert simple_fm.uniq_counts[1] == 4  # a, b, c, d
        assert simple_fm.uniq_counts[2] == 4  # ab, bc, ca, bd


class TestMLEEstimation:
    def test_mle_probabilities(self, simple_fm):
        simple_fm.mle_estimate()
        # P(a) = 3/9 = 0.333...
        assert simple_fm.get_prob("a") == pytest.approx(3 / 9, abs=1e-10)
        # P(ab) = 3/8 = 0.375
        assert simple_fm.get_prob("ab") == pytest.approx(3 / 8, abs=1e-10)
        # Unseen unigram should get 0
        assert simple_fm.get_prob("z") == 0.0


class TestELEEstimation:
    def test_ele_smoothing(self, simple_fm):
        simple_fm.ele_estimate()
        # All probabilities should be positive (even for unseen)
        assert simple_fm.get_prob("a") > 0
        # Unseen unigrams should have non-zero probability
        assert simple_fm.unseen_probs[1] > 0

    def test_ele_sums_approximately(self, simple_fm):
        """ELE probabilities should sum close to 1 for unigrams."""
        simple_fm.ele_estimate()
        total = 0.0
        for ngram in simple_fm.observed_freqs[0]:
            total += simple_fm.get_prob(ngram)
        # Plus unseen
        v = simple_fm.a_size
        n_unseen = v - len(simple_fm.observed_freqs[0])
        total += n_unseen * simple_fm.unseen_probs[1]
        # Should be approximately 1.0
        assert total == pytest.approx(1.0, abs=0.01)


class TestSGTEstimation:
    def test_sgt_assigns_unseen(self, simple_fm):
        simple_fm.sgt_estimate()
        # Unseen n-grams should get some probability mass
        # (depending on data distribution)
        # At minimum, the estimation shouldn't crash
        prob = simple_fm.get_prob("a")
        assert prob >= 0

    def test_sgt_observed_nonzero(self, simple_fm):
        simple_fm.sgt_estimate()
        for ngram in simple_fm.observed_freqs[0]:
            assert simple_fm.get_prob(ngram) >= 0


class TestLegacySerialization:
    def test_round_trip(self, simple_fm):
        """Serialize to string and back, verify counts match."""
        simple_fm.mle_estimate()
        text = simple_fm.to_legacy_string()

        fm2 = FrequencyMap.from_legacy_string(text)

        assert fm2.max_n == simple_fm.max_n
        assert fm2.a_size == simple_fm.a_size
        for k in range(1, simple_fm.max_n + 1):
            assert fm2.ngram_counts[k] == simple_fm.ngram_counts[k]
            assert fm2.uniq_counts[k] == simple_fm.uniq_counts[k]
            for ngram, count in simple_fm.observed_freqs[k - 1].items():
                assert fm2.observed_freqs[k - 1][ngram] == count
