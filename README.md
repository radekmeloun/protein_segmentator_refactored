# Protein Segmentator Refactored

A Python refactoring of the original C++ `SequenceSegmentator` project (2009) for protein and text segmentation using information-theoretic measures.

This project implements the segmentation algorithms described in the thesis:
> "Unsupervised Segmentation of Protein Sequences using Information Theory"

## Features

- **Faithful Implementation**: Core algorithms (SGT estimation, boundary detection, value computation) produce results identical to the original C++ implementation.
- **Modern Python**: Type hints, clean architecture, `pathlib`, and `argparse`.
- **YAML Configuration**: Supports modern YAML configs alongside legacy `.conf` files.
- **Comprehensive Testing**: 65+ unit tests and regression tests against thesis datasets.
- **Performance**: Optimized n-gram counting and value computation.

## Installation

Requires Python 3.9+.

```bash
# Clone the repository
git clone https://github.com/yourusername/protein_segmentator_refactored.git
cd protein_segmentator_refactored

# Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install in editable mode
pip install -e .[dev]
```

## Usage

### Command Line Interface

The main entry point is `protein_segmentator` (or `python -m protein_segmentator.cli.main`).

```bash
# Run with a YAML config
protein_segmentator run configs/text_fish_patrol.yaml

# Run with a legacy config
protein_segmentator run original/params/legacy.conf

# Re-run segmentation from existing data file (skips counting)
protein_segmentator run-segmentation configs/text_fish_patrol.yaml
```

### Configuration

The project supports both legacy `.conf` files (key=value) and modern YAML.

**Example YAML (`configs/example.yaml`):**

```yaml
input:
  training_sequence: "data/input.txt"
  segment_sequence: "data/input.txt"

output:
  results_prefix: "results/output"
  save_data_file: "data/counts.data"

window:
  mode: AVERAGE  # or FIXED
  size: 6
  context: 3

estimation:
  method: SGT  # MLE, ELE, ADDONE, SGT

segmentation:
  mode: SIMPLE # or COMPLEX
  mi:
    enabled: true
    lower: -1.0  # Standard deviations from mean
    min_win: 3
  dts:
    enabled: true
    lower: -0.5
    min_win: 3
```

## Algorithm Overview

The segmentation process involves:

1.  **N-gram Counting**: Counts all n-grams up to `window_size` in the training sequence.
2.  **Probability Estimation**: Estimates n-gram probabilities using Simple Good-Turing (SGT) smoothing to handle unseen events.
3.  **Value Computation**: Calculates Mutual Information (MI), T-Score (TS), and Differential T-Score (DTS) for every position in the segment sequence.
4.  **Boundary Detection**: Identifies segment boundaries based on:
    *   Statistical thresholds (e.g., local minima > 1 std dev below mean).
    *   Geometric shape of the measure value curve (V-shaped minima).
    *   Nearest-neighbor constraints (preventing boundaries too close together).

## Development

```bash
# Run tests
pytest

# Run regression tests (requires original data)
pytest tests/test_regression.py
```
