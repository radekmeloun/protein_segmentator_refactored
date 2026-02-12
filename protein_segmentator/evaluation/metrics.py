"""Boundary evaluation metrics.

Computes precision, recall, and F-measure for predicted vs. real
segmentation boundaries (thesis §2.5.1).
"""

from __future__ import annotations

from pathlib import Path

from protein_segmentator.models.data_models import BoundaryPerformance


def read_positions(path: str | Path) -> list[int]:
    """Read boundary positions from a file.

    Expects positions as comma-separated integers on one line,
    e.g. ``26, 40, 49, 77, 84, ...``
    """
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    # Handle trailing comma
    text = text.rstrip(", ")
    return [int(p.strip()) for p in text.split(",") if p.strip()]


def positions_from_segmented_text(segmented: str, original: str) -> list[int]:
    """Extract space positions from segmented text vs original.

    The segmented text has spaces inserted at predicted boundaries.
    Compare with the original to find where spaces were added.
    """
    positions: list[int] = []
    orig_idx = 0
    for ch in segmented:
        if ch == " ":
            positions.append(orig_idx)
        else:
            orig_idx += 1
    return positions


def evaluate_boundaries(
    predicted: list[int], real: list[int], tolerance: int = 0
) -> BoundaryPerformance:
    """Evaluate predicted boundaries against real boundaries.

    Args:
        predicted: List of predicted boundary positions.
        real: List of real (ground truth) boundary positions.
        tolerance: Maximum distance for a predicted boundary to be
                   considered a match (0 = exact match required).

    Returns:
        BoundaryPerformance with precision, recall, F-measure.
    """
    real_set = set(real)
    pred_set = set(predicted)

    if tolerance == 0:
        tp = len(real_set & pred_set)
    else:
        tp = 0
        matched_real: set[int] = set()
        for p in sorted(predicted):
            for r in sorted(real):
                if r not in matched_real and abs(p - r) <= tolerance:
                    tp += 1
                    matched_real.add(r)
                    break

    fp = len(pred_set) - tp
    fn = len(real_set) - tp

    return BoundaryPerformance(
        real_positives=len(real),
        pred_positives=len(predicted),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
    )


def format_positions(positions: list[int]) -> str:
    """Format positions as a comma-separated string (legacy format)."""
    return ", ".join(str(p) for p in positions)
