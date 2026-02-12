"""Boundary detection for sequence segmentation.

Extracts the segmentation decision logic from the original
SequenceSegmentator.run_simple_segmentation() and
run_complex_segmentation() methods (thesis §2.4).

Implements three decision stages:
1. Threshold classification (§2.4.2)
2. Local minimum shape test (§2.4.3) 
3. Nearest minimum search (§2.4.4) and nearby segmentation check (§2.4.5)
"""

from __future__ import annotations

from dataclasses import dataclass

from protein_segmentator.engine.value_calculator import MeasureValues
from protein_segmentator.models.enums import SegmentState


@dataclass
class ComputedBounds:
    """Actual thresholds computed as mean + factor * std_dev.

    The config file values (mi_lower_bound, etc.) are standard deviation
    multipliers. These are transformed into absolute thresholds by:
        actual_bound = mean + config_factor * std_dev
    """

    mi_lower: float = 0.0
    mi_mean: float = 0.0
    mi_upper: float = 0.0

    ts_lower: float = 0.0
    ts_mean: float = 0.0
    ts_upper: float = 0.0

    dts_lower: float = 0.0
    dts_mean: float = 0.0
    dts_upper: float = 0.0

    mi_min_win: int = 5
    dts_min_win: int = 5
    nearby_segm_win: int = 5

    mi_enabled: bool = False
    ts_enabled: bool = False
    mi_ts_combined: bool = False
    dts_enabled: bool = False


class BoundaryDetector:
    """Detects segment boundaries using threshold and local minimum rules.

    Uses the three-stage decision algorithm from thesis §2.4:
    position states are determined by comparing measure values against
    bounds, verifying local minimum shape, and checking for nearby
    already-decided boundaries.
    """

    def __init__(self, seq_length: int) -> None:
        self._n = seq_length
        self._size = max(seq_length - 1, 0)

    def run_simple(self, mv: MeasureValues, bounds: ComputedBounds) -> list[str]:
        """Simple segmentation mode (thesis §2.4.2).

        All undecided positions are marked as NO_BOUNDARY at the end.
        """
        segments = ["?"] * self._size

        if bounds.mi_enabled:
            for i in range(self._size):
                if segments[i] == "?":
                    if mv.mi[i] <= bounds.mi_lower:
                        if self._is_min_shaped(i, mv.mi):
                            half_w = (bounds.mi_min_win - 1) // 2
                            if self._is_minimum(
                                i - half_w, i + half_w, i, mv.mi
                            ):
                                segments[i] = "-"

        if bounds.ts_enabled:
            for i in range(self._size):
                if mv.ts[i] <= bounds.ts_lower:
                    if self._is_min_shaped(i, mv.ts):
                        half_w = (bounds.mi_min_win - 1) // 2
                        half_near = (bounds.nearby_segm_win - 1) // 2
                        if self._is_minimum(
                            i - half_w, i + half_w, i, mv.ts
                        ) and not self._is_segmented(
                            i - half_near, i + half_near, i, segments
                        ):
                            segments[i] = "-"

        if bounds.mi_ts_combined:
            for i in range(self._size):
                if segments[i] == "?":
                    if (mv.mi[i] <= bounds.mi_lower) and (
                        mv.ts[i] <= bounds.ts_lower
                    ):
                        if self._is_min_shaped(i, mv.mi) and self._is_min_shaped(
                            i, mv.ts
                        ):
                            mi_half = (bounds.mi_min_win - 1) // 2
                            ts_half = (bounds.mi_min_win - 1) // 2
                            if self._is_minimum(
                                i - mi_half, i + mi_half, i, mv.mi
                            ) and self._is_minimum(
                                i - ts_half, i + ts_half, i, mv.ts
                            ):
                                segments[i] = "-"

        if bounds.dts_enabled:
            self._apply_dts_simple(mv, bounds, segments)

        # Simple mode: all undecided → NO_BOUNDARY
        for i in range(self._size):
            if segments[i] == "?":
                segments[i] = "+"

        return segments

    def run_complex(self, mv: MeasureValues, bounds: ComputedBounds) -> list[str]:
        """Complex segmentation mode (thesis §2.4.2).

        Undecided positions remain as '?' or get resolved to '+'
        if DTS is above mean bound.
        """
        segments = ["?"] * self._size

        if bounds.mi_enabled:
            for i in range(self._size):
                if segments[i] == "?":
                    if mv.mi[i] <= bounds.mi_lower:
                        if self._is_min_shaped(i, mv.mi):
                            half_w = (bounds.mi_min_win - 1) // 2
                            if self._is_minimum(
                                i - half_w, i + half_w, i, mv.mi
                            ):
                                segments[i] = "-"
                    elif mv.mi[i] >= bounds.mi_upper:
                        segments[i] = "+"

        if bounds.ts_enabled:
            for i in range(self._size):
                if mv.ts[i] <= bounds.ts_lower:
                    if self._is_min_shaped(i, mv.ts):
                        half_w = (bounds.mi_min_win - 1) // 2
                        half_near = (bounds.nearby_segm_win - 1) // 2
                        if self._is_minimum(
                            i - half_w, i + half_w, i, mv.ts
                        ) and not self._is_segmented(
                            i - half_near, i + half_near, i, segments
                        ):
                            segments[i] = "-"
                elif mv.ts[i] >= bounds.ts_upper:
                    segments[i] = "+"

        if bounds.mi_ts_combined:
            for i in range(self._size):
                if segments[i] == "?":
                    if (mv.mi[i] <= bounds.mi_lower) and (
                        mv.ts[i] <= bounds.ts_lower
                    ):
                        if self._is_min_shaped(i, mv.mi) and self._is_min_shaped(
                            i, mv.ts
                        ):
                            mi_half = (bounds.mi_min_win - 1) // 2
                            ts_half = (bounds.mi_min_win - 1) // 2
                            if self._is_minimum(
                                i - mi_half, i + mi_half, i, mv.mi
                            ) and self._is_minimum(
                                i - ts_half, i + ts_half, i, mv.ts
                            ):
                                segments[i] = "-"
                    elif (mv.mi[i] >= bounds.mi_upper) and (
                        mv.ts[i] >= bounds.ts_upper
                    ):
                        segments[i] = "+"

        if bounds.dts_enabled:
            self._apply_dts_complex(mv, bounds, segments)

        # Complex mode: remaining undecided positions resolved by DTS mean
        for i in range(self._size):
            if segments[i] == "?":
                if mv.dts[i] >= bounds.dts_mean:
                    segments[i] = "+"

        return segments

    # -- DTS application (secondary measure) -------------------------------

    def _apply_dts_simple(
        self,
        mv: MeasureValues,
        bounds: ComputedBounds,
        segments: list[str],
    ) -> None:
        """Apply DTS as secondary measure in simple mode."""
        for i in range(self._size):
            if segments[i] == "?":
                if (bounds.mi_enabled and bounds.ts_enabled) or bounds.mi_ts_combined:
                    if (
                        mv.mi[i] > bounds.mi_lower
                        and mv.mi[i] < bounds.mi_upper
                        and mv.ts[i] > bounds.ts_lower
                        and mv.ts[i] < bounds.ts_upper
                    ):
                        self._try_dts_boundary(i, mv, bounds, segments)

                if bounds.ts_enabled:
                    if (
                        mv.ts[i] > bounds.ts_lower
                        and mv.ts[i] < bounds.ts_upper
                    ):
                        self._try_dts_boundary(i, mv, bounds, segments)

                if bounds.mi_enabled:
                    if (
                        mv.mi[i] > bounds.mi_lower
                        and mv.mi[i] < bounds.mi_upper
                    ):
                        self._try_dts_boundary(i, mv, bounds, segments)

    def _apply_dts_complex(
        self,
        mv: MeasureValues,
        bounds: ComputedBounds,
        segments: list[str],
    ) -> None:
        """Apply DTS as secondary measure in complex mode."""
        for i in range(self._size):
            if segments[i] == "?":
                if (bounds.mi_enabled and bounds.ts_enabled) or bounds.mi_ts_combined:
                    if (
                        mv.mi[i] > bounds.mi_lower
                        and mv.mi[i] < bounds.mi_upper
                        and mv.ts[i] > bounds.ts_lower
                        and mv.ts[i] < bounds.ts_upper
                    ):
                        if mv.dts[i] <= bounds.dts_lower:
                            self._try_dts_boundary(i, mv, bounds, segments)
                        elif mv.dts[i] >= bounds.dts_upper:
                            segments[i] = "+"

                if bounds.ts_enabled:
                    if (
                        mv.ts[i] > bounds.ts_lower
                        and mv.ts[i] < bounds.ts_upper
                    ):
                        if mv.dts[i] <= bounds.dts_lower:
                            self._try_dts_boundary(i, mv, bounds, segments)
                        elif mv.dts[i] >= bounds.dts_upper:
                            segments[i] = "+"

                if bounds.mi_enabled:
                    if (
                        mv.mi[i] > bounds.mi_lower
                        and mv.mi[i] < bounds.mi_upper
                    ):
                        if mv.dts[i] <= bounds.dts_lower:
                            self._try_dts_boundary(i, mv, bounds, segments)
                        elif mv.dts[i] >= bounds.dts_upper:
                            segments[i] = "+"

    def _try_dts_boundary(
        self,
        i: int,
        mv: MeasureValues,
        bounds: ComputedBounds,
        segments: list[str],
    ) -> None:
        """Try to mark position i as boundary using DTS criteria."""
        if mv.dts[i] <= bounds.dts_lower:
            if self._is_min_shaped(i, mv.dts):
                dts_half = (bounds.dts_min_win - 1) // 2
                near_half = (bounds.nearby_segm_win - 1) // 2
                if self._is_minimum(
                    i - dts_half, i + dts_half, i, mv.dts
                ) and not self._is_segmented(
                    i - near_half, i + near_half, i, segments
                ):
                    segments[i] = "-"

    # -- Geometric tests (thesis §2.4.3–2.4.5) ----------------------------

    def _is_min_shaped(self, x: int, score: list[float]) -> bool:
        """Test if position x forms a V-shaped local minimum (thesis eq 2.9–2.11)."""
        if (x - 1 >= 0) and (x + 1 < self._size):
            return (score[x - 1] > score[x]) and (score[x] < score[x + 1])
        return False

    def _is_minimum(
        self, a: int, b: int, x: int, score: list[float]
    ) -> bool:
        """Check that position x is the deepest local minimum in [a, b] (thesis §2.4.4)."""
        if (a >= 0) and (b < self._size):
            search_range = range(a, b + 1)
        elif (a >= 0) and (b >= self._size):
            search_range = range(a, self._size)
        elif (a < 0) and (b < self._size):
            search_range = range(0, b + 1)
        else:
            return False

        for i in search_range:
            if (score[i] < score[x]) and self._is_min_shaped(i, score):
                return False
        return True

    def _is_segmented(
        self, a: int, b: int, x: int, segm: list[str]
    ) -> bool:
        """Check if there's an already-decided boundary near position x (thesis §2.4.5)."""
        if (a >= 0) and (b < self._size):
            search_range = range(a, b + 1)
        elif (a >= 0) and (b >= self._size):
            search_range = range(a, self._size)
        elif (a < 0) and (b < self._size):
            search_range = range(0, b + 1)
        else:
            return False

        for i in search_range:
            if i != x and segm[i] == "-":
                return True
        return False


def extract_boundary_positions(segments: list[str]) -> list[int]:
    """Extract 1-indexed boundary positions from segment state list.

    Returns positions where segments[i] == "-", converted to 1-indexed
    to match the legacy output format.
    """
    return [i + 1 for i, s in enumerate(segments) if s == "-"]
