"""Association measure value calculator.

Extracts the MI/TS/DTS value computation logic from the original
SequenceSegmentator.count_avg_values() and count_usr_values() methods.

Computes per-position association measure values using either the
fixed (usrWin) or average (avgWin) reading window mode (thesis §2.3).
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

from protein_segmentator.estimation.frequency_map import FrequencyMap
from protein_segmentator.measures.information import (
    differential_t_score,
    mutual_information,
    t_score,
    t_score_pair,
)
from protein_segmentator.models.data_models import ReadingWindow, SegmentationStats


@dataclass
class MeasureValues:
    """Per-position values for all three association measures.

    Attributes:
        mi: Mutual information values per position.
        ts: T-score values per position.
        dts: Differential t-score values per position.
        b1: First valid analysis position (left boundary).
        b2: Last valid analysis position (right boundary).
        n_b: Number of valid positions (b2 - b1 + 1).
        mi_expected: Expected MI (usrWin mode only).
        ts_expected: Expected TS (usrWin mode only).
    """

    mi: list[float] = field(default_factory=list)
    ts: list[float] = field(default_factory=list)
    dts: list[float] = field(default_factory=list)
    b1: int = 0
    b2: int = 0
    n_b: int = 0
    mi_expected: float = 0.0
    ts_expected: float = 0.0


class MeasureValueCalculator:
    """Computes MI, TS, and DTS values along a sequence.

    This class encapsulates the sliding window computation that produces
    three arrays of association measure values — one value per inter-character
    position in the input sequence.
    """

    def __init__(self, freq_map: FrequencyMap) -> None:
        self._fm = freq_map

    def compute(
        self, sequence: str, rw: ReadingWindow
    ) -> MeasureValues:
        """Compute association measure values for the entire sequence.

        Delegates to either ``_compute_avg`` or ``_compute_usr`` based
        on the reading window mode.

        Args:
            sequence: The character sequence to analyze.
            rw: Reading window configuration.

        Returns:
            MeasureValues with per-position MI, TS, DTS arrays.
        """
        if rw.is_fixed:
            return self._compute_usr(sequence, rw)
        return self._compute_avg(sequence, rw)

    def _compute_avg(self, seq: str, rw: ReadingWindow) -> MeasureValues:
        """Average window mode (thesis §2.3.2, eq 2.1 and 2.2).

        For each position i, reads multiple n-gram pairs of sizes
        (winSize-1,1), (winSize-2,2), ..., (1,winSize-1) and computes
        weighted averages of MI and TS.
        """
        n = len(seq)
        win_size = rw.max_ngram  # In avg mode, max_ngram == winSize
        ctx = rw.context_size

        mit_win = 2 * win_size - 2
        dts_win = win_size + 2 * ctx
        rw_total = max(mit_win, dts_win)

        size = max(n - 1, 0)
        mv = MeasureValues(
            mi=[0.0] * size,
            ts=[0.0] * size,
            dts=[0.0] * size,
        )

        if n < rw_total:
            return mv

        mv.b1 = rw_total // 2 - 1
        mv.b2 = n - (rw_total // 2) - 1
        mv.n_b = mv.b2 - mv.b1 + 1

        half = win_size // 2

        for i in range(mv.b1, mv.b2 + 1):
            prob_weight_sum = 0.0
            freq_weight_sum = 0.0
            n_iter = 0

            # DTS computation: fixed half-window n-grams
            x = seq[i + 1 - half: i + 1]
            y = seq[i + 1: i + 1 + half]

            cx1 = seq[i + 1 - half - ctx: i + 1 - half]
            cx2 = seq[i + 1: i + 1 + ctx]
            cy1 = seq[i + 1 - ctx: i + 1]
            cy2 = seq[i + 1 + half: i + 1 + half + ctx]

            f_cx1x = self._fm.get_freq(cx1 + x)
            f_xcx2 = self._fm.get_freq(x + cx2)
            f_cy1y = self._fm.get_freq(cy1 + y)
            f_ycy2 = self._fm.get_freq(y + cy2)

            mv.dts[i] = differential_t_score(
                t_score_pair(f_cx1x, f_xcx2),
                t_score_pair(f_cy1y, f_ycy2),
            )

            # MI and TS: average over multiple n-gram pair sizes
            for j in range(1, win_size):
                xj = seq[i + 1 - j: i + 1]
                yj = seq[i + 1: i + 1 + (win_size - j)]
                xy = xj + yj

                px = self._fm.get_prob(xj)
                py = self._fm.get_prob(yj)
                pxy = self._fm.get_prob(xy)

                fx = self._fm.get_freq(xj)
                fy = self._fm.get_freq(yj)
                fxy = self._fm.get_freq(xy)

                mv.mi[i] += pxy * mutual_information(pxy, px, py)
                mv.ts[i] += fxy * t_score(fx, fy, fxy, self._fm.ngram_counts[len(xj)])

                n_iter += 1
                prob_weight_sum += pxy
                freq_weight_sum += fxy

            if n_iter > 0:
                if prob_weight_sum > 0:
                    mv.mi[i] /= prob_weight_sum
                else:
                    mv.mi[i] /= n_iter

                if freq_weight_sum > 0:
                    mv.ts[i] /= freq_weight_sum
                else:
                    mv.ts[i] /= n_iter

        return mv

    def _compute_usr(self, seq: str, rw: ReadingWindow) -> MeasureValues:
        """Fixed window mode (thesis §2.3.1).

        For each position i, reads exactly one n-gram pair (x, y) of
        fixed size winSize/2 each.
        """
        n = len(seq)
        # In fixed mode, max_ngram is already winSize // 2
        # But we need the original winSize for window computation
        win_size = rw.max_ngram * 2
        ctx = rw.context_size
        half = rw.max_ngram

        mit_win = win_size
        dts_win = win_size + 2 * ctx
        rw_total = max(mit_win, dts_win)

        size = max(n - 1, 0)
        mv = MeasureValues(
            mi=[0.0] * size,
            ts=[0.0] * size,
            dts=[0.0] * size,
        )

        if n < rw_total:
            return mv

        mv.b1 = rw_total // 2 - 1
        mv.b2 = n - (rw_total // 2) - 1
        mv.n_b = mv.b2 - mv.b1 + 1

        for i in range(mv.b1, mv.b2 + 1):
            x = seq[i + 1 - half: i + 1]
            y = seq[i + 1: i + 1 + half]

            cx1 = seq[i + 1 - half - ctx: i + 1 - half]
            cx2 = seq[i + 1: i + 1 + ctx]
            cy1 = seq[i + 1 - ctx: i + 1]
            cy2 = seq[i + 1 + half: i + 1 + half + ctx]

            f_cx1x = self._fm.get_freq(cx1 + x)
            f_xcx2 = self._fm.get_freq(x + cx2)
            f_cy1y = self._fm.get_freq(cy1 + y)
            f_ycy2 = self._fm.get_freq(y + cy2)

            mv.dts[i] = differential_t_score(
                t_score_pair(f_cx1x, f_xcx2),
                t_score_pair(f_cy1y, f_ycy2),
            )

            xy = x + y
            px = self._fm.get_prob(x)
            py = self._fm.get_prob(y)
            pxy = self._fm.get_prob(xy)

            fx = self._fm.get_freq(x)
            fy = self._fm.get_freq(y)
            fxy = self._fm.get_freq(xy)

            mv.mi[i] = mutual_information(pxy, px, py)
            mv.mi_expected += pxy * mv.mi[i]

            mv.ts[i] = t_score(fx, fy, fxy, self._fm.ngram_counts[len(x)])
            mv.ts_expected += pxy * mv.ts[i]

        return mv


def compute_statistics(values: list[float], b1: int, b2: int) -> SegmentationStats:
    """Compute descriptive statistics for measure values in [b1, b2]."""
    used = values[b1: b2 + 1]
    if not used:
        return SegmentationStats()
    return SegmentationStats(
        mean=statistics.mean(used),
        std_dev=statistics.stdev(used) if len(used) >= 2 else 0.0,
        minimum=min(used),
        maximum=max(used),
    )


def _cpp_float(value: float) -> str:
    """Format a float to match legacy C++ output format (6 significant digits)."""
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return format(value, ".6g")
