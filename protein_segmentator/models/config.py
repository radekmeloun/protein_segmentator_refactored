"""YAML-based configuration with legacy .conf backward compatibility.

Replaces the original ``ParamConf`` dataclass with a cleaner YAML-native
format while retaining the ability to read legacy ``.conf`` files for
backward compatibility.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from protein_segmentator.models.enums import EstimationMethod, SegmentationMode, WindowMode


@dataclass
class SegmentatorConfig:
    """Complete configuration for a segmentation run.

    Can be loaded from YAML or legacy ``.conf`` files.
    """

    # Input files
    training_sequence: str = ""
    segment_sequence: str = ""
    reduced_sequence_out: str = ""
    segment_sequence_out: str = ""

    # Output files
    results_prefix: str = ""
    frequency_file: str = ""
    data_file: str = ""
    random_stats_prefix: str = ""

    # Alphabet
    complete_alphabet: str = "abcdefghijklmnopqrstuvwxyz"
    reduced_alphabet: str = "abcdefghijklmnopqrstuvwxyz"
    use_reduction: bool = False

    # Analysis parameters
    window_size: int = 6
    context_size: int = 3
    window_mode: WindowMode = WindowMode.AVERAGE
    estimation_method: EstimationMethod = EstimationMethod.SGT

    # Segmentation parameters
    segmentation_mode: SegmentationMode = SegmentationMode.SIMPLE
    mi_enabled: bool = True
    ts_enabled: bool = False
    dts_enabled: bool = True
    mi_ts_combined: bool = False

    # Measure bounds
    mi_upper_bound: float = 0.5
    mi_mean_bound: float = 0.0
    mi_lower_bound: float = -0.5
    ts_upper_bound: float = 0.5
    ts_mean_bound: float = 0.0
    ts_lower_bound: float = -0.5
    dts_upper_bound: float = 0.5
    dts_mean_bound: float = 0.0
    dts_lower_bound: float = -0.5

    # Minimum windows
    mi_min_win: int = 3
    dts_min_win: int = 3
    nearby_segm_win: int = 3

    # Random test
    random_test_enabled: bool = True
    false_reject_probability: float = 0.01

    # Runtime (not from config file — set programmatically)
    runtime_dir: Path = field(default_factory=lambda: Path.cwd())

    # -- Factory methods ---------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | Path) -> SegmentatorConfig:
        """Load configuration from a YAML file.

        See ``configs/`` directory for example YAML files.
        """
        path = Path(path)
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if data is None:
            data = {}

        inp = data.get("input", {})
        out = data.get("output", {})
        alpha = data.get("alphabet", {})
        analysis = data.get("analysis", {})
        segm = data.get("segmentation", {})
        measures = segm.get("measures", {})
        bounds = segm.get("bounds", {})
        mi_bounds = bounds.get("mi", {})
        ts_bounds = bounds.get("ts", {})
        dts_bounds = bounds.get("dts", {})
        min_win = segm.get("minimum_window", {})
        rand = data.get("random_test", {})

        # Parse estimation method
        est_str = analysis.get("estimation_method", "sgt")
        est_method = EstimationMethod(est_str)

        # Parse window mode
        use_fixed = analysis.get("use_fixed_window", False)
        win_mode = WindowMode.FIXED if use_fixed else WindowMode.AVERAGE

        # Parse segmentation mode
        mode_str = segm.get("mode", "simple")
        segm_mode = SegmentationMode(mode_str)

        return cls(
            training_sequence=inp.get("training_sequence", ""),
            segment_sequence=inp.get("segment_sequence", ""),
            results_prefix=out.get("results_prefix", ""),
            frequency_file=out.get("frequency_file", ""),
            data_file=out.get("data_file", ""),
            random_stats_prefix=out.get("random_stats_prefix", ""),
            complete_alphabet=alpha.get("complete", "abcdefghijklmnopqrstuvwxyz"),
            reduced_alphabet=alpha.get("reduced", "abcdefghijklmnopqrstuvwxyz"),
            use_reduction=alpha.get("use_reduction", False),
            window_size=analysis.get("window_size", 6),
            context_size=analysis.get("context_size", 3),
            window_mode=win_mode,
            estimation_method=est_method,
            segmentation_mode=segm_mode,
            mi_enabled=measures.get("mi", True),
            ts_enabled=measures.get("ts", False),
            dts_enabled=measures.get("dts", True),
            mi_ts_combined=measures.get("mi_ts_combined", False),
            mi_upper_bound=mi_bounds.get("upper", 0.5),
            mi_mean_bound=mi_bounds.get("mean", 0.0),
            mi_lower_bound=mi_bounds.get("lower", -0.5),
            ts_upper_bound=ts_bounds.get("upper", 0.5),
            ts_mean_bound=ts_bounds.get("mean", 0.0),
            ts_lower_bound=ts_bounds.get("lower", -0.5),
            dts_upper_bound=dts_bounds.get("upper", 0.5),
            dts_mean_bound=dts_bounds.get("mean", 0.0),
            dts_lower_bound=dts_bounds.get("lower", -0.5),
            mi_min_win=min_win.get("mi", 3),
            dts_min_win=min_win.get("dts", 3),
            nearby_segm_win=segm.get("nearby_segmentation_window", 3),
            random_test_enabled=rand.get("enabled", True),
            false_reject_probability=rand.get("false_reject_probability", 0.01),
            runtime_dir=path.parent,
        )

    @classmethod
    def from_legacy_conf(cls, path: str | Path) -> SegmentatorConfig:
        """Load from a legacy ``.conf`` file.

        Parses the key=value format used by the C++ SequenceSegmentator.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        raw: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            # Strip surrounding quotes from string values
            value = value.strip().strip('"')
            raw[key] = value

        def _bool(v: str) -> bool:
            return v.lower() in ("true", "1", "yes")

        def _float(v: str) -> float:
            return float(v)

        def _int(v: str) -> int:
            return int(v)

        # Determine runtime_dir: legacy C++ binary was executed from
        # `sequence_segmentator/segmentator/`. Config files are at
        # `sequence_segmentator/params/{type}/{file}.conf`, so
        # conf_path.parents[2] gives `sequence_segmentator/` and
        # we append `segmentator` to match the original working directory.
        runtime_dir = path.resolve().parents[2] / "segmentator"

        est_code = raw.get("freqEstimator", "g")
        est_method = EstimationMethod.from_legacy(est_code)

        is_usr_win = _bool(raw.get("isUsrWin", "false"))
        win_mode = WindowMode.FIXED if is_usr_win else WindowMode.AVERAGE

        simple_segm = _bool(raw.get("simpleSegm", "true"))
        segm_mode = SegmentationMode.SIMPLE if simple_segm else SegmentationMode.COMPLEX

        return cls(
            training_sequence=raw.get("inCompleteSeqFileName", ""),
            segment_sequence=raw.get("inSegmentSeqFileName", ""),
            reduced_sequence_out=raw.get("outReducedSeqFileName", ""),
            segment_sequence_out=raw.get("outSegmentSeqFileName", ""),
            results_prefix=raw.get("resultsFileName", ""),
            frequency_file=raw.get("freqFileName", ""),
            data_file=raw.get("saveDataFile", ""),
            random_stats_prefix=raw.get("randomStatsFileName", ""),
            complete_alphabet=raw.get("completeAlpha", "abcdefghijklmnopqrstuvwxyz"),
            reduced_alphabet=raw.get("reducedAlpha", "abcdefghijklmnopqrstuvwxyz"),
            use_reduction=_bool(raw.get("isReduced", "false")),
            window_size=_int(raw.get("winSize", "6")),
            context_size=_int(raw.get("contextSize", "3")),
            window_mode=win_mode,
            estimation_method=est_method,
            segmentation_mode=segm_mode,
            mi_enabled=_bool(raw.get("miSegm", "true")),
            ts_enabled=_bool(raw.get("tsSegm", "false")),
            dts_enabled=_bool(raw.get("dtsSegm", "true")),
            mi_ts_combined=_bool(raw.get("mitSegm", "false")),
            mi_upper_bound=_float(raw.get("miUpperBound", "0.5")),
            mi_mean_bound=_float(raw.get("miMeanBound", "0")),
            mi_lower_bound=_float(raw.get("miLowerBound", "-0.5")),
            ts_upper_bound=_float(raw.get("tsUpperBound", "0.5")),
            ts_mean_bound=_float(raw.get("tsMeanBound", "0")),
            ts_lower_bound=_float(raw.get("tsLowerBound", "-0.5")),
            dts_upper_bound=_float(raw.get("dtsUpperBound", "0.5")),
            dts_mean_bound=_float(raw.get("dtsMeanBound", "0")),
            dts_lower_bound=_float(raw.get("dtsLowerBound", "-0.5")),
            mi_min_win=_int(raw.get("miMinWin", "3")),
            dts_min_win=_int(raw.get("dtsMinWin", "3")),
            nearby_segm_win=_int(raw.get("nearSegmWin", "3")),
            random_test_enabled=_bool(raw.get("isRandomSeq", "true")),
            false_reject_probability=_float(raw.get("probFalseReject", "0.01")),
            runtime_dir=runtime_dir,
        )

    def resolve_path(self, relative: str) -> Path:
        """Resolve a path relative to the config file's directory.

        Legacy configs use paths like ``../data/texts/foo.txt`` relative
        to the params directory.
        """
        if not relative:
            return Path()
        p = Path(relative)
        if p.is_absolute():
            return p
        return (self.runtime_dir / p).resolve()

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration as a YAML file."""
        data: dict[str, Any] = {
            "input": {
                "training_sequence": self.training_sequence,
                "segment_sequence": self.segment_sequence,
            },
            "output": {
                "results_prefix": self.results_prefix,
                "frequency_file": self.frequency_file,
                "data_file": self.data_file,
                "random_stats_prefix": self.random_stats_prefix,
            },
            "alphabet": {
                "complete": self.complete_alphabet,
                "reduced": self.reduced_alphabet,
                "use_reduction": self.use_reduction,
            },
            "analysis": {
                "window_size": self.window_size,
                "context_size": self.context_size,
                "use_fixed_window": self.window_mode == WindowMode.FIXED,
                "estimation_method": self.estimation_method.value,
            },
            "segmentation": {
                "mode": self.segmentation_mode.value,
                "measures": {
                    "mi": self.mi_enabled,
                    "ts": self.ts_enabled,
                    "dts": self.dts_enabled,
                    "mi_ts_combined": self.mi_ts_combined,
                },
                "bounds": {
                    "mi": {"upper": self.mi_upper_bound, "mean": self.mi_mean_bound, "lower": self.mi_lower_bound},
                    "ts": {"upper": self.ts_upper_bound, "mean": self.ts_mean_bound, "lower": self.ts_lower_bound},
                    "dts": {"upper": self.dts_upper_bound, "mean": self.dts_mean_bound, "lower": self.dts_lower_bound},
                },
                "minimum_window": {
                    "mi": self.mi_min_win,
                    "dts": self.dts_min_win,
                },
                "nearby_segmentation_window": self.nearby_segm_win,
            },
            "random_test": {
                "enabled": self.random_test_enabled,
                "false_reject_probability": self.false_reject_probability,
            },
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
