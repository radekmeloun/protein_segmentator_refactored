"""Output file writing utilities.

Handles all file I/O for segmentation results — predictions, values,
and statistics — in the legacy format required for backward compatibility.
"""

from __future__ import annotations

import math
from pathlib import Path

from protein_segmentator.models.data_models import SegmentationResult


class OutputWriter:
    """Writes segmentation results to output files.

    Produces three files per run (with given prefix):
    - ``{prefix}_result_pred.txt``: boundary positions
    - ``{prefix}_result_values.txt``: raw MI/TS/DTS values
    - ``{prefix}_result_stats.txt``: descriptive statistics
    """

    def save_all(
        self, result: SegmentationResult, prefix: str | Path
    ) -> None:
        """Save all three output files.

        Args:
            result: Segmentation result to write.
            prefix: File path prefix (e.g. 'results/bovine_rhodopsin_avg_sgt_6_3').
        """
        prefix_path = Path(prefix)
        prefix_path.parent.mkdir(parents=True, exist_ok=True)

        self.save_predictions(result, prefix_path)
        self.save_values(result, prefix_path)
        self.save_stats(result, prefix_path)

    def save_predictions(
        self, result: SegmentationResult, prefix: Path
    ) -> None:
        """Write boundary positions to ``{prefix}_result_pred.txt``."""
        pred_file = Path(f"{prefix}_result_pred.txt")
        with pred_file.open("w", encoding="utf-8") as f:
            for pos in result.positions:
                f.write(f"{pos}, ")

    def save_values(
        self, result: SegmentationResult, prefix: Path
    ) -> None:
        """Write raw measure values to ``{prefix}_result_values.txt``."""
        values_file = Path(f"{prefix}_result_values.txt")
        with values_file.open("w", encoding="utf-8") as f:
            f.write("mi values:\n")
            for v in result.mi_values:
                f.write(f"{v:.12f}\n")

            f.write("\n")
            f.write("t-score values:\n")
            for v in result.ts_values:
                f.write(f"{v:.12f}\n")

            f.write("\n")
            f.write("dts values:\n")
            for v in result.dts_values:
                f.write(f"{v:.12f}\n")

    def save_stats(
        self, result: SegmentationResult, prefix: Path
    ) -> None:
        """Write statistics to ``{prefix}_result_stats.txt``."""
        stats_file = Path(f"{prefix}_result_stats.txt")
        with stats_file.open("w", encoding="utf-8") as f:
            f.write(f"mi  mean: {_cpp_float(result.mi_stats.mean)}\n")
            f.write(f"mi  dev : {_cpp_float(result.mi_stats.std_dev)}\n")
            f.write(f"mi  min : {_cpp_float(result.mi_stats.minimum)}\n")
            f.write(f"mi  max : {_cpp_float(result.mi_stats.maximum)}\n")

            f.write("\n")
            f.write(f"ts  mean: {_cpp_float(result.ts_stats.mean)}\n")
            f.write(f"ts  dev : {_cpp_float(result.ts_stats.std_dev)}\n")
            f.write(f"ts  min : {_cpp_float(result.ts_stats.minimum)}\n")
            f.write(f"ts  max : {_cpp_float(result.ts_stats.maximum)}\n")

            f.write("\n")
            f.write(f"dts mean: {_cpp_float(result.dts_stats.mean)}\n")
            f.write(f"dts dev : {_cpp_float(result.dts_stats.std_dev)}\n")
            f.write(f"dts min : {_cpp_float(result.dts_stats.minimum)}\n")
            f.write(f"dts max : {_cpp_float(result.dts_stats.maximum)}\n")

            f.write("\n")
            f.write(f"mi expected: {result.mi_expected:.12f}\n")
            f.write(f"ts expected: {result.ts_expected:.12f}\n")


def _cpp_float(value: float) -> str:
    """Format float matching legacy C++ output (6 significant digits)."""
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return format(value, ".6g")
