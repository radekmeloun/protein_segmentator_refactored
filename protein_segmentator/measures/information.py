"""Information-theoretic association measures for sequence segmentation.

Implements the three core measures from thesis §1.3:
- Pointwise Mutual Information (MI)
- T-score (TS)
- Difference of T-score (DTS)

All functions are pure — no side effects, no state.
"""

from __future__ import annotations

import math


def mutual_information(p_xy: float, p_x: float, p_y: float) -> float:
    """Pointwise mutual information (thesis eq 1.5).

    mi(x, y) = log₂(p(x,y) / (p(x)·p(y)))

    Measures how much the joint probability of the bigram xy exceeds
    what would be expected if x and y were independent.

    Args:
        p_xy: Joint probability p(x, y).
        p_x: Marginal probability p(x).
        p_y: Marginal probability p(y).

    Returns:
        MI value in bits. Positive = association, negative = avoidance.
    """
    denominator = p_x * p_y
    if denominator == 0.0 or p_xy == 0.0:
        return 0.0
    ratio = p_xy / denominator
    if ratio <= 0.0:
        return 0.0
    return math.log2(ratio)


def t_score(f_x: float, f_y: float, f_xy: float, n: int) -> float:
    """T-score association measure (thesis eq 1.8).

    t(x, y) ≈ (f(x,y) - f(x)·f(y)/N) / √f(x,y)

    Measures how many standard deviations the observed co-occurrence
    differs from expected under independence.

    Args:
        f_x: Frequency of x.
        f_y: Frequency of y.
        f_xy: Joint frequency of xy.
        n: Total corpus size (N).

    Returns:
        T-score value.
    """
    if f_xy == 0.0:
        return 0.0
    expected = (f_x * f_y) / n
    return (f_xy - expected) / math.sqrt(f_xy)


def t_score_pair(f_xy: float, f_yz: float) -> float:
    """T-score for comparing two adjacent bigrams (thesis eq 1.10).

    t(y)_{x,z} ≈ (f(y,z) - f(x,y)) / √(f(y,z) + f(x,y))

    Faithful port of the original C++ implementation where the
    second argument is subtracted from the first in the numerator.

    Args:
        f_xy: Frequency of bigram xy (first context pair).
        f_yz: Frequency of bigram yz (second context pair).

    Returns:
        T-score pair value.
    """
    denominator = f_yz + f_xy
    if denominator == 0.0:
        return 0.0
    return (f_yz - f_xy) / math.sqrt(denominator)


def differential_t_score(ts_x: float, ts_y: float) -> float:
    """Difference of t-score (thesis eq 1.11).

    dts(x, y) = t(y)_{cx1,cx2} - t(x)_{cy1,cy2}

    Used as a secondary measure for resolving undecided positions
    after MI or t-score analysis.

    Args:
        ts_x: T-score pair for the left n-gram.
        ts_y: T-score pair for the right n-gram.

    Returns:
        DTS value. Negative values indicate potential boundaries.
    """
    return ts_x - ts_y
