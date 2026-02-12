"""pytest configuration and shared fixtures."""

import pytest
from pathlib import Path


# Path to the original project for regression data
ORIGINAL_PROJECT = Path("/home/radek/ai_projects/proteinSegmantator_CD")
REFACTORED_PROJECT = Path("/home/radek/ai_projects/protein_segmentator_refactored")


@pytest.fixture
def original_project_path():
    """Path to the original project root."""
    return ORIGINAL_PROJECT


@pytest.fixture
def original_data_dir():
    """Path to the original project's data directory."""
    return ORIGINAL_PROJECT / "data"


@pytest.fixture
def original_params_dir():
    """Path to the original project's params directory."""
    return ORIGINAL_PROJECT / "sequence_segmentator" / "params"


@pytest.fixture
def refactored_project_path():
    """Path to the refactored project root."""
    return REFACTORED_PROJECT
