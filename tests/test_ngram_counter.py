"""Tests for N-gram counter."""

import pytest

from protein_segmentator.analysis.ngram_counter import NgramCounter
from protein_segmentator.estimation.frequency_map import FrequencyMap
from protein_segmentator.models.data_models import ReadingWindow


class TestNgramCounter:
    def test_count_from_string(self):
        """Count n-grams from a simple string."""
        fm = FrequencyMap(max_ngram=3, alphabet_size=4)
        rw = ReadingWindow(max_ngram=3, context_size=1)
        counter = NgramCounter()
        counter.count_from_string("abcd", rw, fm)

        # Unigrams: a=1, b=1, c=1, d=1
        assert fm.observed_freqs[0]["a"] == 1
        assert fm.ngram_counts[1] == 4

        # Bigrams: ab=1, bc=1, cd=1
        assert fm.observed_freqs[1]["ab"] == 1
        assert fm.ngram_counts[2] == 3

        # Trigrams: abc=1, bcd=1
        assert fm.observed_freqs[2]["abc"] == 1
        assert fm.ngram_counts[3] == 2

    def test_repeated_characters(self):
        """Count n-grams with repeated chars."""
        fm = FrequencyMap(max_ngram=2, alphabet_size=2)
        rw = ReadingWindow(max_ngram=2, context_size=1)
        counter = NgramCounter()
        counter.count_from_string("aaba", rw, fm)

        assert fm.observed_freqs[0]["a"] == 3
        assert fm.observed_freqs[0]["b"] == 1
        assert fm.observed_freqs[1]["aa"] == 1
        assert fm.observed_freqs[1]["ab"] == 1
        assert fm.observed_freqs[1]["ba"] == 1

    def test_multiline(self):
        """Each line is counted independently."""
        fm = FrequencyMap(max_ngram=2, alphabet_size=3)
        rw = ReadingWindow(max_ngram=2, context_size=1)
        counter = NgramCounter()
        counter.count_from_string("ab\nba", rw, fm)

        assert fm.observed_freqs[0]["a"] == 2
        assert fm.observed_freqs[0]["b"] == 2
        assert fm.observed_freqs[1]["ab"] == 1
        assert fm.observed_freqs[1]["ba"] == 1

    def test_count_from_file(self, tmp_path):
        """Count n-grams from a file."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("hello\n", encoding="utf-8")

        fm = FrequencyMap(max_ngram=2, alphabet_size=26)
        rw = ReadingWindow(max_ngram=2, context_size=1)
        counter = NgramCounter()
        counter.count_from_file(test_file, rw, fm)

        assert fm.observed_freqs[0]["h"] == 1
        assert fm.observed_freqs[0]["l"] == 2
        assert fm.observed_freqs[1]["ll"] == 1
