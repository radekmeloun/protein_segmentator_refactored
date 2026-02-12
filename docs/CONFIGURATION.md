# Configuration Reference

This project supports both modern YAML configuration (preferred) and legacy `.conf` files.

## YAML Configuration

The configuration file is divided into several main sections.

### Minimum Example

```yaml
input:
  training_sequence: "path/to/input.txt"
  segment_sequence: "path/to/input.txt"

output:
  results_prefix: "path/to/output_prefix"

segmentation:
  mode: SIMPLE
  mi:
    enabled: true
    lower: -1.0
```

### Full Reference

#### `input` Section
Paths to input data files.
*   `training_sequence`: (Required) Path to the file used for training N-gram statistics.
*   `segment_sequence`: (Required) Path to the file to be segmented. Can be the same as training sequence.

#### `output` Section
Paths for output files.
*   `results_prefix`: (Required) Base path for `_result_pred.txt` (positions) and `_result_stats.txt` (statistics).
*   `frequency_file`: (Optional) Where to save the frequency map.
*   `data_file`: (Optional) Where to save serialized frequency data.

#### `analysis` Section
N-gram analysis parameters.
*   `window_size`: (Default: 6) Maximum n-gram size to count.
*   `context_size`: (Default: equal to `window_size`) Context window size for measures.
*   `estimation_method`: Probability smoothing method.
    *   `SGT`: Simple Good-Turing (Recommended for proteins).
    *   `MLE`: Maximum Likelihood Estimation (Standard).
    *   `ELE`: Expected Likelihood Estimation (Add-0.5).
    *   `ADD_ONE`: Add-One Smoothing.

#### `segmentation` Section
Core segmentation parameters.
*   `mode`:
    *   `SIMPLE`: Undecided positions become "No Boundary".
    *   `COMPLEX`: Uses DTS to resolve undecided positions.
*   `bounds`: Thresholds as **Standard Deviation Multipliers** (e.g., -1.0 means 1 std dev below mean).
    *   `mi`: { `lower`, `mean`, `upper` }
    *   `ts`: { `lower`, `mean`, `upper` }
    *   `dts`: { `lower`, `mean`, `upper` }

#### `alphabet` Section (Advanced)
Character mapping for protein reduction.
*   `use_reduction`: (Default: false) Enable alphabet reduction.
*   `complete`: String of all valid characters.
*   `reduced`: Stringmapping characters to reduced alphabet.
