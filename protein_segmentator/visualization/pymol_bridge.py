"""PyMOL visualization bridge for protein segmentation results.

Generates PyMOL scripts to visualize predicted segment boundaries
on 3D protein structures.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def generate_pymol_script(
    pdb_file: str | Path,
    positions: list[int],
    output_script: str | Path,
    chain: str = "A",
    color_segment: str = "red",
    color_default: str = "green",
) -> str:
    """Generate a PyMOL visualization script.

    Creates a .pml script that:
    - Loads the PDB structure
    - Colors the chain uniformly
    - Highlights residues at or near boundary positions
    - Labels boundary residues

    Args:
        pdb_file: Path to the PDB file.
        positions: Boundary positions (1-indexed residue numbers).
        output_script: Path to write the .pml script.
        chain: Chain identifier.
        color_segment: Color for boundary regions.
        color_default: Default chain color.

    Returns:
        The generated script as a string.
    """
    pdb_path = Path(pdb_file).resolve()
    lines: list[str] = [
        f"load {pdb_path}",
        f"color {color_default}, chain {chain}",
        "hide everything",
        f"show cartoon, chain {chain}",
        "",
    ]

    for pos in positions:
        selection = f"chain {chain} and resi {pos}"
        lines.append(f"color {color_segment}, {selection}")
        lines.append(f'label {selection} and name CA, "%s %s" % (resn, resi)')

    lines.append("")
    lines.append("zoom")
    lines.append("")

    script_text = "\n".join(lines)

    out_path = Path(output_script)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(script_text, encoding="utf-8")

    return script_text


def run_pymol(
    script_path: str | Path,
    pymol_cmd: str = "pymol",
    dry_run: bool = False,
) -> int:
    """Execute a PyMOL script.

    Args:
        script_path: Path to the .pml script.
        pymol_cmd: PyMOL executable name/path.
        dry_run: If True, print the command without executing.

    Returns:
        Exit code (0 if dry run or success).
    """
    cmd = [pymol_cmd, "-cq", str(script_path)]

    if dry_run:
        print(f"[dry-run] Would execute: {' '.join(cmd)}")
        return 0

    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode
