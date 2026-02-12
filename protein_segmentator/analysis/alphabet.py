"""Sequence alphabet reduction.

Maps a complete alphabet to a reduced one, allowing analysis of
protein or text sequences at a coarser granularity.
"""

from __future__ import annotations

from pathlib import Path


class SequenceAlphabet:
    """Handles alphabet reduction for sequence analysis.

    Given a mapping from a complete alphabet to a reduced one,
    can transform sequences to use the reduced character set.

    Example:
        >>> alpha = SequenceAlphabet("abcdef", "aabbcc")
        >>> alpha.reduce("abcdef")
        'aabbcc'
    """

    def __init__(self, complete: str, reduced: str) -> None:
        """Initialize with complete and reduced alphabets.

        Args:
            complete: Full alphabet characters.
            reduced: Corresponding reduced characters (same length).

        Raises:
            ValueError: If alphabets have different lengths.
        """
        if len(complete) != len(reduced):
            raise ValueError(
                f"Alphabet length mismatch: complete={len(complete)}, "
                f"reduced={len(reduced)}"
            )
        self._mapping: dict[str, str] = dict(zip(complete, reduced))
        self._complete = complete
        self._reduced = reduced

    @property
    def complete(self) -> str:
        """The complete alphabet string."""
        return self._complete

    @property
    def reduced(self) -> str:
        """The reduced alphabet string."""
        return self._reduced

    @property
    def reduced_unique(self) -> str:
        """Unique characters in the reduced alphabet, preserving order."""
        seen: set[str] = set()
        result: list[str] = []
        for ch in self._reduced:
            if ch not in seen:
                seen.add(ch)
                result.append(ch)
        return "".join(result)

    def reduce(self, sequence: str) -> str:
        """Apply alphabet reduction to a sequence.

        Characters not in the complete alphabet are left unchanged.
        """
        return "".join(self._mapping.get(ch, ch) for ch in sequence)

    def reduce_file(self, input_path: str | Path, output_path: str | Path) -> None:
        """Read a sequence file, apply reduction, and write the result."""
        text = Path(input_path).read_text(encoding="utf-8")
        reduced = self.reduce(text)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(reduced, encoding="utf-8")
