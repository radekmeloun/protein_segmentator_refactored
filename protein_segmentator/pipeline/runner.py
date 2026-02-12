"""Pipeline runner — orchestrates the full segmentation workflow.

Replaces the original RunModule by coordinating:
1. Data processing (n-gram counting + frequency estimation)
2. Segmentation (value computation + boundary detection)
3. Output writing

Works with both YAML and legacy configuration objects.
"""

from __future__ import annotations

import logging
from pathlib import Path

from protein_segmentator.analysis.alphabet import SequenceAlphabet
from protein_segmentator.analysis.ngram_counter import NgramCounter
from protein_segmentator.engine.random_segmentator import RandomSegmentator
from protein_segmentator.engine.segmentator import Segmentator
from protein_segmentator.estimation.frequency_map import FrequencyMap
from protein_segmentator.io.output_writer import OutputWriter
from protein_segmentator.models.config import SegmentatorConfig
from protein_segmentator.models.data_models import ReadingWindow, SegmentationResult
from protein_segmentator.models.enums import WindowMode

logger = logging.getLogger(__name__)


class Pipeline:
    """Full segmentation pipeline, from config to output files.

    Replaces ``RunModule.run_all()``, ``run_data()``, ``run_segmentation()``,
    etc. from the original implementation.
    """

    def __init__(self, cfg: SegmentatorConfig) -> None:
        self._cfg = cfg

    def build_reading_window(self) -> ReadingWindow:
        """Build a ReadingWindow from the current config."""
        return ReadingWindow.from_legacy(
            is_usr_win=self._cfg.window_mode == WindowMode.FIXED,
            win_size=self._cfg.window_size,
            context_size=self._cfg.context_size,
        )

    def run_data(self) -> tuple[FrequencyMap, ReadingWindow]:
        """Phase 1: Count n-grams and estimate probabilities.

        Returns:
            Tuple of (populated FrequencyMap, ReadingWindow).
        """
        rw = self.build_reading_window()

        # Determine alphabet size
        if self._cfg.use_reduction:
            alpha = SequenceAlphabet(
                self._cfg.complete_alphabet, self._cfg.reduced_alphabet
            )
            a_size = len(alpha.reduced_unique)
        else:
            a_size = len(self._cfg.complete_alphabet)

        fm = FrequencyMap(max_ngram=rw.max_ngram, alphabet_size=a_size)

        # Count n-grams from training sequence
        training_path = self._cfg.resolve_path(self._cfg.training_sequence)
        logger.info("Counting n-grams from %s", training_path)
        counter = NgramCounter()

        if self._cfg.use_reduction:
            alpha = SequenceAlphabet(
                self._cfg.complete_alphabet, self._cfg.reduced_alphabet
            )
            text = training_path.read_text(encoding="utf-8")
            reduced_text = alpha.reduce(text)
            counter.count_from_string(reduced_text, rw, fm)
        else:
            counter.count_from_file(training_path, rw, fm)

        # Estimate probabilities
        fm.count_diff_observations()
        est_code = self._cfg.estimation_method.legacy_code
        logger.info("Estimating probabilities using %s", self._cfg.estimation_method.value)
        fm.estimate_probs(est_code)

        return fm, rw

    def run_data_save(self) -> tuple[FrequencyMap, ReadingWindow]:
        """Phase 1 + save: count, estimate, and persist the data file."""
        fm, rw = self.run_data()

        data_path = self._cfg.resolve_path(self._cfg.data_file)
        if data_path and str(data_path):
            logger.info("Saving frequency data to %s", data_path)
            fm.save_legacy_file(data_path)

        return fm, rw

    def run_segmentation(
        self, fm: FrequencyMap, rw: ReadingWindow
    ) -> SegmentationResult:
        """Phase 2: Run segmentation on the segment sequence.

        Args:
            fm: Populated FrequencyMap from run_data().
            rw: ReadingWindow from run_data().

        Returns:
            SegmentationResult with positions, states, and statistics.
        """
        seg = Segmentator(fm, self._cfg)
        seq_path = self._cfg.resolve_path(self._cfg.segment_sequence)
        logger.info("Segmenting sequence from %s", seq_path)
        result = seg.segment_file(seq_path, rw)

        # Save outputs
        results_prefix = self._cfg.resolve_path(self._cfg.results_prefix)
        if results_prefix and str(results_prefix):
            writer = OutputWriter()
            writer.save_all(result, results_prefix)
            logger.info("Results saved to %s_result_*", results_prefix)

        return result

    def run_segmentation_from_saved(
        self, rw: ReadingWindow | None = None
    ) -> SegmentationResult:
        """Phase 2 using a previously saved data file.

        Loads the frequency map from the saved data file and runs
        segmentation. Useful for re-running segmentation with different
        bounds without re-counting n-grams.

        Args:
            rw: ReadingWindow override. If None, built from config.

        Returns:
            SegmentationResult.
        """
        data_path = self._cfg.resolve_path(self._cfg.data_file)
        fm = FrequencyMap.from_legacy_file(data_path)

        if rw is None:
            rw = self.build_reading_window()

        return self.run_segmentation(fm, rw)

    def run_all(self) -> SegmentationResult:
        """Run the complete pipeline: data → segmentation → output.

        Returns:
            SegmentationResult.
        """
        fm, rw = self.run_data_save()
        return self.run_segmentation(fm, rw)

    def run_random_test(
        self,
        fm: FrequencyMap,
        rw: ReadingWindow,
        n_permutations: int = 100,
    ) -> dict[str, object]:
        """Run permutation significance test."""
        training_path = self._cfg.resolve_path(self._cfg.training_sequence)
        segment_path = self._cfg.resolve_path(self._cfg.segment_sequence)

        training_text = training_path.read_text(encoding="utf-8")
        training_seq = "".join(training_text.splitlines())

        segment_text = segment_path.read_text(encoding="utf-8")
        segment_seq = "".join(segment_text.splitlines())

        rand_seg = RandomSegmentator(self._cfg, rw)
        stats = rand_seg.run_permutation_test(
            training_seq, segment_seq, n_permutations
        )

        # Save stats
        prefix = self._cfg.resolve_path(self._cfg.random_stats_prefix)
        if prefix and str(prefix):
            rand_seg.save_stats(stats, prefix)
            logger.info("Random test stats saved to %s_random_*", prefix)

        return stats
