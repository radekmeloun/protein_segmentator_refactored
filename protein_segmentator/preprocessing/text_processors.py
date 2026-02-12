"""Text preprocessing utilities.

Ported from the original preprocess.py — functions for preparing
input sequences (text and protein) for segmentation.
"""

from __future__ import annotations

import re
from pathlib import Path


def concatenate_lines(text: str) -> str:
    """Join all lines into a single continuous string.

    Equivalent to ``''.join(text.splitlines())``.
    """
    return "".join(text.splitlines())


def to_lowercase(text: str) -> str:
    """Convert text to lowercase."""
    return text.lower()


def remove_spaces(text: str) -> str:
    """Remove all space characters."""
    return text.replace(" ", "")


def collapse_spaces(text: str) -> str:
    """Replace consecutive spaces with a single space."""
    return re.sub(r" +", " ", text)


def keep_alpha_and_spaces(text: str) -> str:
    """Keep only alphabetic characters and spaces, remove everything else."""
    return re.sub(r"[^a-zA-Z ]", "", text)


def prepare_text_sequence(text: str) -> str:
    """Full text preprocessing pipeline.

    Steps:
    1. Lowercase
    2. Keep only letters and spaces
    3. Collapse multiple spaces
    4. Strip leading/trailing whitespace
    """
    result = to_lowercase(text)
    result = keep_alpha_and_spaces(result)
    result = collapse_spaces(result)
    return result.strip()


def parse_fasta(text: str) -> list[tuple[str, str]]:
    """Parse FASTA-formatted text into (header, sequence) pairs.

    Args:
        text: Raw FASTA text content.

    Returns:
        List of (header, sequence) tuples.
    """
    entries: list[tuple[str, str]] = []
    current_header = ""
    current_seq: list[str] = []

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_header or current_seq:
                entries.append((current_header, "".join(current_seq)))
            current_header = line[1:].strip()
            current_seq = []
        else:
            current_seq.append(line)

    if current_header or current_seq:
        entries.append((current_header, "".join(current_seq)))

    return entries


def prepare_sequence_file(
    input_path: str | Path,
    output_path: str | Path,
    is_protein: bool = False,
) -> None:
    """Read, preprocess, and save a sequence file.

    For text: lowercase + keep alpha + collapse spaces.
    For protein: concatenate lines (FASTA parsing).
    """
    text = Path(input_path).read_text(encoding="utf-8")

    if is_protein:
        entries = parse_fasta(text)
        if entries:
            result = entries[0][1]
        else:
            result = concatenate_lines(text)
    else:
        result = prepare_text_sequence(text)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result + "\n", encoding="utf-8")
