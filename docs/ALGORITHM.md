# Protein Segmentation Algorithm

This document details the segmentation algorithm implemented in the `protein_segmentator` package, based on the 2009 thesis.

## 1. Information Measures

The algorithm treats protein sequences as text, using characters (amino acids) as the alphabet. It calculates the association strength between adjacent segments using Information Theory measures.

### Mutual Information (MI)
Measures how much knowing one segment tells us about another.
$$MI(x, y) = \log_2 \frac{p(x, y)}{p(x) p(y)}$$

*   High MI indicates strong association (likely within a segment).
*   Low MI indicates weak association (likely a boundary).

### T-Score (TS)
A statistical measure of collocation strength, accounting for sample size.
$$TS(x, y) = \frac{f(x, y) - \frac{f(x)f(y)}{N}}{\sqrt{f(x, y)}}$$

### Differential T-Score (DTS)
Used to resolve ambiguous boundaries. It compares the T-Score of a position with its left and right context.
$$DTS(pos) = TS_{right} - TS_{left}$$

## 2. Probability Estimation using Simple Good-Turing (SGT)

Protein sequences are sparse (many specific n-grams never appear). Standard Maximum Likelihood Estimation (MLE) assigns zero probability to unseen events, which breaks logarithmic measures.

We use **Simple Good-Turing (SGT)** smoothing:
1.  **Frequency of Frequencies**: Count how many n-grams appear once ($N_1$), twice ($N_2$), etc.
2.  **Smoothing**: Adjust raw counts $r$ to $r^*$:
    $$r^* = (r+1) \frac{N_{r+1}}{N_r}$$
    (In SGT, we use a log-linear regression of $N_r$ vs $r$ to smooth these values).
3.  **Unseen Probability**: The total probability mass reserved for unseen n-grams is $P_0 = N_1 / N$.
4.  **Distribution**: This $P_0$ mass is distributed uniformly among all possible n-grams that were not observed.

## 3. Analysis Phases

### Phase 1: Training (N-gram Counting)
*   Scan the full training sequence.
*   Count all n-grams of size 1 to `window_size`.
*   Build a `FrequencyMap` with SGT-smoothed probabilities.

### Phase 2: Sequence Analysis (Value Calculation)
The algorithm slides a window along the sequence.
*   **Average Window Mode (`avgWin`)**: For each position $i$ and window size $W$, it considers all split points $j$ within the window.
    *   It calculates the weighted average of MI/TS/DTS for all n-gram pairs $(x, y)$ formed by the split.
    *   Weights are based on the probability $p(x, y)$, giving more importance to probable n-gram parsings.

### Phase 3: Boundary Detection
Once values are computed for every position, boundaries are identified in three stages:

#### Stage 1: Threshold Classification
*   Positions are classified based on configurable bounds (Standard Deviation multipliers).
*   **Boundary (`-`)**: Value $\le \mu + (k_{lower} \times \sigma)$
*   **No Boundary (`+`)**: Value $\ge \mu + (k_{upper} \times \sigma)$
*   **Undecided (`?`)**: Between thresholds.

#### Stage 2: Geometric Minimum Test
A position is a candidate boundary only if it forms a V-shaped local minimum:
*   $MI(i-1) > MI(i) < MI(i+1)$

#### Stage 3: Conflict Resolution
*   **Deepest Minimum**: In a small window (`mi_min_win`), only the deepest minimum remains a candidate.
*   **Nearby Check**: If a boundary was already placed within `nearby_segm_win`, newer weaker boundaries are suppressed.

#### Modes
*   **Simple Mode**: All remaining "Undecided" positions become "No Boundary".
*   **Complex Mode**: Uses DTS to further resolve "Undecided" positions.
