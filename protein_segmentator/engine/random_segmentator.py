"""Random (permutation) segmentation for statistical significance testing.

Port of the original RandomSegmentator – generates random permutations
of a sequence and runs segmentation on each to build a null distribution.
"""

from __future__ import annotations

import random
from pathlib import Path

from protein_segmentator.analysis.ngram_counter import NgramCounter
from protein_segmentator.engine.segmentator import Segmentator
from protein_segmentator.estimation.frequency_map import FrequencyMap
from protein_segmentator.models.config import SegmentatorConfig
from protein_segmentator.models.data_models import ReadingWindow


class RandomSegmentator:
    """Permutation test for segmentation significance.

    Generates random permutations of the training sequence and counts
    how often each position is identified as a boundary, establishing
    a null distribution for the false rejection probability.
    """

    def __init__(
        self,
        config: SegmentatorConfig,
        reading_window: ReadingWindow,
        rng_seed: int | None = None,
    ) -> None:
        self._cfg = config
        self._rw = reading_window
        self._rng = random.Random(rng_seed)

    def run_permutation_test(
        self,
        training_sequence: str,
        segment_sequence: str,
        n_permutations: int = 100,
    ) -> dict[str, object]:
        """Run n random permutations and compare segmentation results.

        Args:
            training_sequence: The original training text.
            segment_sequence: The sequence to segment.
            n_permutations: Number of random permutations to run.

        Returns:
            Dictionary with statistics about the random segmentation
            including boundary counts per position and summary stats.
        """
        counter = NgramCounter()
        seq_len = len(segment_sequence)
        boundary_counts: list[int] = [0] * max(seq_len - 1, 0)
        total_boundaries: list[int] = []

        for _ in range(n_permutations):
            # Permute training sequence
            permuted = list(training_sequence)
            self._rng.shuffle(permuted)
            permuted_str = "".join(permuted)

            # Build frequency map from permuted data
            fm = FrequencyMap(
                max_ngram=self._rw.max_ngram,
                alphabet_size=len(self._cfg.complete_alphabet),
            )
            counter.count_from_string(permuted_str, self._rw, fm)
            fm.count_diff_observations()
            fm.estimate_probs(self._cfg.estimation_method.legacy_code)

            # Run segmentation
            seg = Segmentator(fm, self._cfg)
            result = seg.segment_sequence(segment_sequence, self._rw)

            # Accumulate counts
            for pos in result.positions:
                if 0 < pos <= len(boundary_counts):
                    boundary_counts[pos - 1] += 1
            total_boundaries.append(len(result.positions))

        return {
            "n_permutations": n_permutations,
            "boundary_counts": boundary_counts,
            "total_boundaries": total_boundaries,
            "mean_boundaries": (
                sum(total_boundaries) / len(total_boundaries)
                if total_boundaries
                else 0
            ),
        }

    def save_stats(
        self, stats: dict[str, object], prefix: str | Path
    ) -> None:
        """Save permutation test statistics to files.

        Creates two files:
        - {prefix}_random_stats.txt: per-position boundary counts
        - {prefix}_random_summary.txt: summary statistics
        """
        prefix_path = Path(prefix)
        prefix_path.parent.mkdir(parents=True, exist_ok=True)

        # Per-position counts
        stats_file = Path(f"{prefix_path}_random_stats.txt")
        boundary_counts = stats["boundary_counts"]
        with stats_file.open("w", encoding="utf-8") as f:
            for i, count in enumerate(boundary_counts):
                f.write(f"{i + 1}: {count}\n")

        # Summary
        summary_file = Path(f"{prefix_path}_random_summary.txt")
        with summary_file.open("w", encoding="utf-8") as f:
            f.write(f"n_permutations: {stats['n_permutations']}\n")
            f.write(f"mean_boundaries: {stats['mean_boundaries']:.4f}\n")
            totals = stats["total_boundaries"]
            if totals:
                f.write(f"min_boundaries: {min(totals)}\n")
                f.write(f"max_boundaries: {max(totals)}\n")
