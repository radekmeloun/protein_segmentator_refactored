"""N-gram counter for sequence analysis.

Reads character sequences and counts n-grams of all sizes up to the
maximum defined by the reading window configuration (thesis §2.2).
"""

from __future__ import annotations

from pathlib import Path

from protein_segmentator.estimation.frequency_map import FrequencyMap
from protein_segmentator.models.data_models import ReadingWindow


class NgramCounter:
    """Counts n-gram frequencies from a sequence file.

    Usage:
        counter = NgramCounter()
        counter.count_from_file(path, reading_window, freq_map)
    """

    def count_from_file(
        self, path: str | Path, rw: ReadingWindow, fm: FrequencyMap
    ) -> None:
        """Read a sequence file and count n-grams into the frequency map.

        Each line of the file is treated as a separate sequence. N-grams
        are counted for all orders from 1 to ``rw.max_ngram``.

        Args:
            path: Path to the input sequence file.
            rw: Reading window defining maximum n-gram order.
            fm: FrequencyMap to populate with counts.
        """
        text = Path(path).read_text(encoding="utf-8")
        for line in text.splitlines():
            if len(line) < rw.max_ngram:
                continue
            self._count_line(line, rw.max_ngram, fm)

    def count_from_string(
        self, sequence: str, rw: ReadingWindow, fm: FrequencyMap
    ) -> None:
        """Count n-grams from a string sequence.

        Args:
            sequence: The character sequence to analyze.
            rw: Reading window defining maximum n-gram order.
            fm: FrequencyMap to populate with counts.
        """
        for line in sequence.splitlines():
            line = line.strip()
            if not line:
                continue
            self._count_line(line, rw.max_ngram, fm)

    @staticmethod
    def _count_line(line: str, max_n: int, fm: FrequencyMap) -> None:
        """Count all n-grams in a single line.

        For each n-gram order k (1..max_n), slides a window of size k
        across the line and increments the count for each observed n-gram.
        """
        n = len(line)
        for k in range(1, max_n + 1):
            for i in range(n - k + 1):
                ngram = line[i : i + k]
                fm.observed_freqs[k - 1][ngram] += 1
                fm.ngram_counts[k] += 1
