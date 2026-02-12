"""Data models for segmentation parameters, bounds, statistics, and results."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MeasureBounds:
    """Threshold bounds for a single association measure.

    From thesis §2.4.1: bounds are typically set as multiples of the
    standard deviation from the mean of the measure's distribution.

    Attributes:
        upper_bound: Values above this → NO_BOUNDARY.
        mean_bound: Expected mean value (often 0).
        lower_bound: Values below this → BOUNDARY.
        min_win: Window size for searching nearest local minimum (§2.4.4).
                 Must be odd, minimum 3.
    """

    upper_bound: float = 0.0
    mean_bound: float = 0.0
    lower_bound: float = 0.0
    min_win: int = 3


@dataclass
class SegmentationParams:
    """Which association measures are active during segmentation.

    From thesis §2.3.4 and table 2.1.

    Attributes:
        simple_segm: If True, use simple mode (undecided → NO_BOUNDARY).
        mi_segm: Enable Mutual Information measure.
        ts_segm: Enable t-score measure.
        dts_segm: Enable Difference of t-score (secondary resolver).
        mi_ts_combined: Enable combined MI+TS mode (both must agree).
    """

    simple_segm: bool = True
    mi_segm: bool = True
    ts_segm: bool = False
    dts_segm: bool = False
    mi_ts_combined: bool = False


@dataclass
class SegmentationStats:
    """Descriptive statistics for association measure values.

    Computed over all positions of the segmented sequence.
    """

    mean: float = 0.0
    std_dev: float = 0.0
    minimum: float = 0.0
    maximum: float = 0.0


@dataclass
class ReadingWindow:
    """Reading window parameters for n-gram pair selection.

    From thesis §2.3: the window determines which n-gram pairs are read
    at each position for computing association measures.

    Attributes:
        max_ngram: Maximum n-gram size (= win_size for fixed, = win_size for avg).
        context_size: Context size for DTS computation (§2.3.3).
        is_fixed: True = fixed window (usrWin), False = average window (avgWin).
    """

    max_ngram: int = 6
    context_size: int = 3
    is_fixed: bool = False

    @classmethod
    def from_legacy(
        cls, *, is_usr_win: bool, win_size: int, context_size: int
    ) -> ReadingWindow:
        """Create from legacy config parameters.

        The legacy format uses ``isUsrWin`` (bool), ``winSize``, and
        ``contextSize``.  When ``isUsrWin`` is False (average mode), the
        max n-gram size equals ``winSize``.  When True (fixed mode), it
        equals ``winSize // 2``.
        """
        if is_usr_win:
            max_ngram = win_size // 2
        else:
            max_ngram = win_size
        return cls(
            max_ngram=max_ngram,
            context_size=context_size,
            is_fixed=is_usr_win,
        )


@dataclass
class BoundaryPerformance:
    """Evaluation metrics for boundary prediction quality.

    From thesis §1.2.2: boundary precision, recall, and F-measure.
    """

    real_positives: int = 0
    pred_positives: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    @property
    def precision(self) -> float:
        """Boundary precision: fraction of predicted boundaries that are real."""
        if self.pred_positives == 0:
            return 0.0
        return self.true_positives / self.pred_positives

    @property
    def recall(self) -> float:
        """Boundary recall: fraction of real boundaries that are predicted."""
        if self.real_positives == 0:
            return 0.0
        return self.true_positives / self.real_positives

    @property
    def f_measure(self) -> float:
        """Boundary F-measure: harmonic mean of precision and recall (eq 1.3)."""
        p, r = self.precision, self.recall
        if p + r == 0.0:
            return 0.0
        return 2.0 * p * r / (p + r)

    def to_legacy_report(self) -> str:
        """Format as legacy Czech-language performance report."""
        return (
            f"pocet skutecnych p. =  {self.real_positives}\n"
            f"pocet predpovezenych p. =  {self.pred_positives}\n"
            f"pocet spravne predpovezenych p. =  {self.true_positives}\n"
            f"pocet chybne predpovezenych p. =  {self.false_positives}\n"
            f"pocet nenalezenych p. =  {self.false_negatives}\n"
            f"precision = {self.precision:.3f}\n"
            f"recall = {self.recall:.3f}\n"
            f"f-measure = {self.f_measure:.3f}\n"
        )


@dataclass
class SegmentationResult:
    """Complete result from a segmentation run.

    Attributes:
        positions: List of boundary positions (0-indexed).
        segment_states: Per-position classification.
        mi_stats: Descriptive stats for MI values.
        ts_stats: Descriptive stats for t-score values.
        dts_stats: Descriptive stats for DTS values.
        mi_values: Raw MI values per position.
        ts_values: Raw t-score values per position.
        dts_values: Raw DTS values per position.
    """

    positions: list[int] = field(default_factory=list)
    segment_states: list[str] = field(default_factory=list)
    mi_stats: SegmentationStats = field(default_factory=SegmentationStats)
    ts_stats: SegmentationStats = field(default_factory=SegmentationStats)
    dts_stats: SegmentationStats = field(default_factory=SegmentationStats)
    mi_values: list[float] = field(default_factory=list)
    ts_values: list[float] = field(default_factory=list)
    dts_values: list[float] = field(default_factory=list)
    mi_expected: float = 0.0
    ts_expected: float = 0.0
