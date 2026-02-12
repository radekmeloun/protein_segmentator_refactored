"""Enumerations replacing magic strings throughout the codebase."""

from __future__ import annotations

from enum import Enum


class SegmentState(Enum):
    """State of a position during segmentation.

    In the thesis (§2.4.2), positions are classified as:
    - BOUNDARY ("-"): value below lower bound → segment break
    - NO_BOUNDARY ("+"): value above upper bound → no break
    - UNDECIDED ("?"): value in between → resolved by secondary measures or mode
    """

    BOUNDARY = "-"
    NO_BOUNDARY = "+"
    UNDECIDED = "?"


class EstimationMethod(Enum):
    """Probability estimation method for n-gram frequencies.

    From thesis §1.4 and §2.2:
    - MLE: Maximum Likelihood Estimate — simple relative frequency
    - ELE: Expected Likelihood Estimate — Lidstone smoothing with λ=0.5
    - ADD_ONE: Laplace (add-one) smoothing
    - SGT: Simple Good-Turing — re-estimates observed frequencies using
            frequency-of-frequency information; assigns mass to unseen events
    """

    MLE = "mle"
    ELE = "ele"
    ADD_ONE = "add_one"
    SGT = "sgt"

    @classmethod
    def from_legacy(cls, code: str) -> EstimationMethod:
        """Convert legacy single-char code to enum.

        Legacy codes: 'm' → MLE, 'e' → ELE, 'o' → ADD_ONE, 'g' → SGT.
        """
        mapping = {"m": cls.MLE, "e": cls.ELE, "o": cls.ADD_ONE, "g": cls.SGT}
        if code not in mapping:
            raise ValueError(
                f"Unknown legacy estimator code: {code!r}. "
                f"Expected one of {list(mapping.keys())}"
            )
        return mapping[code]

    @property
    def legacy_code(self) -> str:
        """Return the single-char legacy code."""
        reverse = {v: k for k, v in {"m": self.MLE, "e": self.ELE, "o": self.ADD_ONE, "g": self.SGT}.items()}
        return reverse[self]


class SegmentationMode(Enum):
    """Segmentation decision mode.

    From thesis §2.4.2:
    - SIMPLE: undecided positions are marked as NO_BOUNDARY
    - COMPLEX: undecided positions remain UNDECIDED in output
    """

    SIMPLE = "simple"
    COMPLEX = "complex"


class WindowMode(Enum):
    """Reading window mode for n-gram pair selection.

    From thesis §2.3:
    - FIXED (usrWin): one n-gram pair of fixed size per position
    - AVERAGE (avgWin): multiple pairs of varying sizes, weighted average
    """

    FIXED = "fixed"
    AVERAGE = "average"
