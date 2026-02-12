"""Regression tests against the original project's datasets and expected results.

These tests verify that the refactored implementation produces identical
results to the original code for the thesis datasets.
"""

import pytest
from pathlib import Path

from protein_segmentator.models.config import SegmentatorConfig
from protein_segmentator.pipeline.runner import Pipeline


ORIGINAL = Path("/home/radek/ai_projects/proteinSegmantator_CD")
DATA_INPUTS_TEXTS = ORIGINAL / "data" / "inputs" / "texts"


def _parse_positions(text: str) -> list[int]:
    """Parse comma-separated positions from legacy output."""
    text = text.strip().rstrip(", ")
    if not text:
        return []
    return [int(p.strip()) for p in text.split(",") if p.strip()]


def _parse_stats(text: str) -> dict[str, float]:
    """Parse stats file into dict."""
    stats = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        try:
            stats[key] = float(val)
        except ValueError:
            continue
    return stats


class TestProteinRegression:
    """Regression test against bovine rhodopsin + GPCR dataset."""

    @pytest.fixture
    def protein_conf_path(self):
        return ORIGINAL / "sequence_segmentator" / "params" / "proteins" / "bovine_rhodopsin_gpcr_complete_avg_sgt_6_3.conf"

    @pytest.fixture
    def expected_pred_path(self):
        return ORIGINAL / "data" / "results" / "proteins" / "bovine_rhodopsin_gpcr_complete_avg_sgt_6_3_result_pred.txt"

    @pytest.fixture
    def expected_stats_path(self):
        return ORIGINAL / "data" / "results" / "proteins" / "bovine_rhodopsin_gpcr_complete_avg_sgt_6_3_result_stats.txt"

    def test_protein_segmentation_positions(self, protein_conf_path, expected_pred_path):
        """Verify protein segmentation produces identical boundary positions."""
        if not protein_conf_path.exists():
            pytest.skip("Original protein config not available")
        if not expected_pred_path.exists():
            pytest.skip("Expected protein predictions not available")

        cfg = SegmentatorConfig.from_legacy_conf(protein_conf_path)
        pipeline = Pipeline(cfg)
        fm, rw = pipeline.run_data()
        result = pipeline.run_segmentation(fm, rw)

        expected_text = expected_pred_path.read_text(encoding="utf-8")
        expected_positions = _parse_positions(expected_text)

        assert result.positions == expected_positions, (
            f"Protein positions mismatch!\n"
            f"Expected: {expected_positions}\n"
            f"Got:      {result.positions}"
        )

    def test_protein_statistics(self, protein_conf_path, expected_stats_path):
        """Verify protein segmentation statistics match within tolerance."""
        if not protein_conf_path.exists():
            pytest.skip("Original protein config not available")
        if not expected_stats_path.exists():
            pytest.skip("Expected protein stats not available")

        cfg = SegmentatorConfig.from_legacy_conf(protein_conf_path)
        pipeline = Pipeline(cfg)
        fm, rw = pipeline.run_data()
        result = pipeline.run_segmentation(fm, rw)

        expected_text = expected_stats_path.read_text(encoding="utf-8")
        expected_stats = _parse_stats(expected_text)

        # Check MI stats
        if "mi  mean" in expected_stats:
            assert result.mi_stats.mean == pytest.approx(
                expected_stats["mi  mean"], abs=1e-3
            )
        if "mi  dev" in expected_stats:
            assert result.mi_stats.std_dev == pytest.approx(
                expected_stats["mi  dev"], abs=1e-3
            )
            
            
class TestTextRegression:
    """Regression test against Fish Patrol + Brown Corpus dataset."""

    @pytest.fixture
    def text_conf_path(self):
        return ORIGINAL / "sequence_segmentator" / "params" / "texts" / "fish_patrol_brown_corpus_avg_sgt_6_3.conf"

    @pytest.fixture
    def expected_pred_path(self):
        return ORIGINAL / "data" / "results" / "texts" / "fish_patrol_brown_corpus_avg_sgt_6_3_result_pred.txt"

    def test_text_segmentation_positions(self, text_conf_path, expected_pred_path, tmp_path):
        """Verify text segmentation produces identical boundary positions."""
        if not text_conf_path.exists():
            pytest.skip("Original text config not available")
        if not expected_pred_path.exists():
            pytest.skip("Expected text predictions not available (run generate_text_truth.py?)")
        
        # Patch config paths
        content = text_conf_path.read_text(encoding="utf-8")
        
        # Replace legacy relative paths with absolute correct ones
        # ORIGINAL: ../data/texts/brown_corpus_line_inp.txt
        # TARGET:   DATA_INPUTS_TEXTS / brown_corpus_line_inp.txt
        
        content = content.replace(
            '../data/texts/brown_corpus_line_inp.txt',
            str(DATA_INPUTS_TEXTS / 'brown_corpus_line_inp.txt')
        )
        content = content.replace(
            '../data/texts/london_fish_patrol_segment.txt',
            str(DATA_INPUTS_TEXTS / 'london_fish_patrol_segment.txt')
        )
        
        # Disable file output for regression test
        content = content.replace(
            'resultsFileName="../results/texts/fish_patrol_brown_corpus_avg_sgt_6_3"',
            'resultsFileName=""'
        )
        
        tmp_conf = tmp_path / "text_regression_patched.conf"
        tmp_conf.write_text(content, encoding="utf-8")
        
        cfg = SegmentatorConfig.from_legacy_conf(tmp_conf)
        pipeline = Pipeline(cfg)
        fm, rw = pipeline.run_data()
        result = pipeline.run_segmentation(fm, rw)

        expected_text = expected_pred_path.read_text(encoding="utf-8")
        expected_positions = _parse_positions(expected_text)

        assert result.positions == expected_positions, (
            f"Text positions mismatch!\n"
            f"Expected ({len(expected_positions)}): {expected_positions[:20]}...\n"
            f"Got      ({len(result.positions)}): {result.positions[:20]}..."
        )
