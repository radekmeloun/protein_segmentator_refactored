"""Thin orchestrator that ties value calculation and boundary detection.

This replaces the original monolithic SequenceSegmentator class by
composing MeasureValueCalculator and BoundaryDetector.
"""

from __future__ import annotations

from pathlib import Path

from protein_segmentator.engine.boundary_detector import (
    BoundaryDetector,
    ComputedBounds,
    extract_boundary_positions,
)
from protein_segmentator.engine.value_calculator import (
    MeasureValueCalculator,
    MeasureValues,
    compute_statistics,
)
from protein_segmentator.estimation.frequency_map import FrequencyMap
from protein_segmentator.models.config import SegmentatorConfig
from protein_segmentator.models.data_models import (
    ReadingWindow,
    SegmentationResult,
    SegmentationStats,
)
from protein_segmentator.models.enums import SegmentationMode


class Segmentator:
    """High-level segmentation orchestrator.

    Usage:
        seg = Segmentator(freq_map, config)
        result = seg.segment_file(sequence_path, reading_window)

    Replaces the 583-line SequenceSegmentator god class with clean
    composition of focused components.
    """

    def __init__(
        self, freq_map: FrequencyMap, config: SegmentatorConfig
    ) -> None:
        self._fm = freq_map
        self._cfg = config
        self._calculator = MeasureValueCalculator(freq_map)

    def segment_file(
        self, seq_path: str | Path, rw: ReadingWindow
    ) -> SegmentationResult:
        """Read a sequence file and perform segmentation."""
        seq_text = Path(seq_path).read_text(encoding="utf-8")
        sequence = "".join(seq_text.splitlines())
        return self.segment_sequence(sequence, rw)

    def segment_sequence(
        self, sequence: str, rw: ReadingWindow
    ) -> SegmentationResult:
        """Perform full segmentation on a character sequence.

        Steps:
            1. Compute MI, TS, DTS values per position
            2. Compute statistics over the valid range
            3. Compute actual bounds from stats (mean + factor * std_dev)
            4. Apply boundary detection (simple or complex mode)
            5. Extract boundary positions
        """
        # Step 1: Compute measure values
        mv = self._calculator.compute(sequence, rw)

        # Step 2: Compute statistics
        mi_stats = compute_statistics(mv.mi, mv.b1, mv.b2)
        ts_stats = compute_statistics(mv.ts, mv.b1, mv.b2)
        dts_stats = compute_statistics(mv.dts, mv.b1, mv.b2)

        # Step 3: Compute actual bounds from statistics
        # Config values are std dev multipliers, not absolute thresholds!
        # actual_bound = mean + config_factor * std_dev
        bounds = self._compute_bounds(mi_stats, ts_stats, dts_stats)

        # Step 4: Apply boundary detection
        detector = BoundaryDetector(len(sequence))
        if self._cfg.segmentation_mode == SegmentationMode.SIMPLE:
            segments = detector.run_simple(mv, bounds)
        else:
            segments = detector.run_complex(mv, bounds)

        # Step 5: Extract positions
        positions = extract_boundary_positions(segments)

        return SegmentationResult(
            positions=positions,
            segment_states=segments,
            mi_stats=mi_stats,
            ts_stats=ts_stats,
            dts_stats=dts_stats,
            mi_values=mv.mi,
            ts_values=mv.ts,
            dts_values=mv.dts,
            mi_expected=mv.mi_expected,
            ts_expected=mv.ts_expected,
        )

    def _compute_bounds(
        self,
        mi_stats: SegmentationStats,
        ts_stats: SegmentationStats,
        dts_stats: SegmentationStats,
    ) -> ComputedBounds:
        """Compute actual bounds using: actual = mean + factor * std_dev.

        This mirrors the original RunModule.run_segmentation() logic where
        id_lower_bound/id_mean_bound/id_upper_bound are std dev multipliers,
        converted to absolute thresholds.
        """
        cfg = self._cfg
        bounds = ComputedBounds(
            mi_min_win=cfg.mi_min_win,
            dts_min_win=cfg.dts_min_win,
            nearby_segm_win=cfg.nearby_segm_win,
            mi_enabled=cfg.mi_enabled,
            ts_enabled=cfg.ts_enabled,
            mi_ts_combined=cfg.mi_ts_combined,
            dts_enabled=cfg.dts_enabled,
        )

        if cfg.mi_enabled or cfg.mi_ts_combined:
            bounds.mi_lower = mi_stats.mean + cfg.mi_lower_bound * mi_stats.std_dev
            bounds.mi_mean = mi_stats.mean + cfg.mi_mean_bound * mi_stats.std_dev
            bounds.mi_upper = mi_stats.mean + cfg.mi_upper_bound * mi_stats.std_dev

        if cfg.ts_enabled or cfg.mi_ts_combined:
            bounds.ts_lower = ts_stats.mean + cfg.ts_lower_bound * ts_stats.std_dev
            bounds.ts_mean = ts_stats.mean + cfg.ts_mean_bound * ts_stats.std_dev
            bounds.ts_upper = ts_stats.mean + cfg.ts_upper_bound * ts_stats.std_dev

        if cfg.dts_enabled:
            bounds.dts_lower = dts_stats.mean + cfg.dts_lower_bound * dts_stats.std_dev
            bounds.dts_mean = dts_stats.mean + cfg.dts_mean_bound * dts_stats.std_dev
            bounds.dts_upper = dts_stats.mean + cfg.dts_upper_bound * dts_stats.std_dev

        return bounds
