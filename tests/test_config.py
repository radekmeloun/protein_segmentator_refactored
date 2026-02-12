"""Tests for configuration loading (YAML and legacy .conf)."""

import pytest
from pathlib import Path

from protein_segmentator.models.config import SegmentatorConfig
from protein_segmentator.models.enums import EstimationMethod, SegmentationMode, WindowMode


class TestYAMLConfig:
    def test_load_yaml(self, tmp_path):
        """Load a YAML config file."""
        yaml_content = """
input:
  training_sequence: "train.txt"
  segment_sequence: "segment.txt"
output:
  results_prefix: "results/out"
  data_file: "data/out.data"
alphabet:
  complete: "abcdefghijklmnopqrstuvwxyz"
  reduced: "abcdefghijklmnopqrstuvwxyz"
  use_reduction: false
analysis:
  window_size: 6
  context_size: 3
  use_fixed_window: false
  estimation_method: sgt
segmentation:
  mode: simple
  measures:
    mi: true
    ts: false
    dts: true
  bounds:
    mi:
      upper: 1.0
      mean: 0.0
      lower: -1.0
    ts:
      upper: 0.5
      mean: 0.0
      lower: -0.5
    dts:
      upper: 1.5
      mean: 0.0
      lower: -1.5
  minimum_window:
    mi: 7
    dts: 3
  nearby_segmentation_window: 7
"""
        yaml_file = tmp_path / "test.yaml"
        yaml_file.write_text(yaml_content)

        cfg = SegmentatorConfig.from_yaml(yaml_file)
        assert cfg.window_size == 6
        assert cfg.context_size == 3
        assert cfg.estimation_method == EstimationMethod.SGT
        assert cfg.window_mode == WindowMode.AVERAGE
        assert cfg.segmentation_mode == SegmentationMode.SIMPLE
        assert cfg.mi_enabled is True
        assert cfg.dts_enabled is True
        assert cfg.ts_enabled is False
        assert cfg.mi_lower_bound == -1.0
        assert cfg.dts_lower_bound == -1.5
        assert cfg.mi_min_win == 7

    def test_yaml_round_trip(self, tmp_path):
        """Save and reload YAML config."""
        cfg = SegmentatorConfig(
            window_size=8,
            context_size=4,
            estimation_method=EstimationMethod.ELE,
            mi_lower_bound=-2.0,
        )
        yaml_file = tmp_path / "out.yaml"
        cfg.to_yaml(yaml_file)

        cfg2 = SegmentatorConfig.from_yaml(yaml_file)
        assert cfg2.window_size == 8
        assert cfg2.context_size == 4
        assert cfg2.estimation_method == EstimationMethod.ELE
        assert cfg2.mi_lower_bound == -2.0


class TestLegacyConfig:
    def test_load_legacy_conf(self, tmp_path):
        """Load a legacy .conf file."""
        conf_content = """
winSize = 6
contextSize = 3
isUsrWin = false
freqEstimator = g
simpleSegm = true
miSegm = true
tsSegm = false
dtsSegm = true
mitSegm = false
miUpperBound = 1.0
miMeanBound = 0
miLowerBound = -1.0
tsUpperBound = 0.5
tsMeanBound = 0
tsLowerBound = -0.5
dtsUpperBound = 1.5
dtsMeanBound = 0
dtsLowerBound = -1.5
miMinWin = 7
dtsMinWin = 3
nearSegmWin = 7
completeAlpha = "abcdefghijklmnopqrstuvwxyz "
"""
        conf_file = tmp_path / "test.conf"
        conf_file.write_text(conf_content)

        cfg = SegmentatorConfig.from_legacy_conf(conf_file)
        assert cfg.window_size == 6
        assert cfg.estimation_method == EstimationMethod.SGT
        assert cfg.window_mode == WindowMode.AVERAGE
        assert cfg.mi_enabled is True
        assert cfg.mi_lower_bound == -1.0

    def test_convert_legacy_to_yaml(self, tmp_path):
        """Convert legacy .conf to YAML and verify."""
        conf_content = """
winSize = 6
contextSize = 3
isUsrWin = false
freqEstimator = g
simpleSegm = true
miSegm = true
dtsSegm = true
completeAlpha = "abcdefghijklmnopqrstuvwxyz"
"""
        conf_file = tmp_path / "test.conf"
        conf_file.write_text(conf_content)

        yaml_file = tmp_path / "test.yaml"
        cfg = SegmentatorConfig.from_legacy_conf(conf_file)
        cfg.to_yaml(yaml_file)

        cfg2 = SegmentatorConfig.from_yaml(yaml_file)
        assert cfg2.window_size == cfg.window_size
        assert cfg2.estimation_method == cfg.estimation_method

    def test_original_text_config(self, original_params_dir):
        """Load the original text segmentation config."""
        conf_path = original_params_dir / "texts" / "fish_patrol_brown_corpus_avg_sgt_6_3.conf"
        if not conf_path.exists():
            pytest.skip("Original config not available")
        cfg = SegmentatorConfig.from_legacy_conf(conf_path)
        assert cfg.window_size == 6
        assert cfg.context_size == 3
        assert cfg.estimation_method == EstimationMethod.SGT


class TestPathResolution:
    def test_resolve_relative(self, tmp_path):
        """Relative paths resolve against config directory."""
        cfg = SegmentatorConfig(
            training_sequence="../data/train.txt",
            runtime_dir=tmp_path / "configs",
        )
        resolved = cfg.resolve_path(cfg.training_sequence)
        expected = (tmp_path / "configs" / ".." / "data" / "train.txt").resolve()
        assert resolved == expected

    def test_resolve_absolute(self, tmp_path):
        """Absolute paths are returned as-is."""
        cfg = SegmentatorConfig(
            training_sequence="/absolute/path/train.txt",
            runtime_dir=tmp_path,
        )
        resolved = cfg.resolve_path(cfg.training_sequence)
        assert resolved == Path("/absolute/path/train.txt")
