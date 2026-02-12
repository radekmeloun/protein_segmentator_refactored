"""Command-line interface for the protein segmentator.

Provides subcommands for the full segmentation workflow:
- ``run``: full pipeline (data → segmentation → output)
- ``run-data``: data processing only (n-gram counting)
- ``run-segmentation``: segmentation from saved data
- ``evaluate``: evaluate predicted vs. real boundaries
- ``preprocess``: prepare input sequence files
- ``convert-config``: convert legacy .conf to YAML
- ``visualize``: generate PyMOL visualization script
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from protein_segmentator.errors import SegmentatorError


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="protein-segmentator",
        description="Unsupervised sequence segmentation using association measures",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    sub = parser.add_subparsers(dest="command", help="Available commands")

    # -- run ---------------------------------------------------------------
    run_p = sub.add_parser("run", help="Run full pipeline (data + segmentation)")
    run_p.add_argument("config", help="Path to YAML or .conf config file")

    # -- run-data ----------------------------------------------------------
    data_p = sub.add_parser("run-data", help="Run data processing only")
    data_p.add_argument("config", help="Path to config file")

    # -- run-segmentation --------------------------------------------------
    seg_p = sub.add_parser("run-segmentation", help="Run segmentation from saved data")
    seg_p.add_argument("config", help="Path to config file")

    # -- evaluate ----------------------------------------------------------
    eval_p = sub.add_parser("evaluate", help="Evaluate predicted vs. real boundaries")
    eval_p.add_argument("predicted", help="Path to predicted positions file")
    eval_p.add_argument("real", help="Path to real positions file")
    eval_p.add_argument(
        "-t", "--tolerance", type=int, default=0,
        help="Position tolerance for boundary matching (default: 0)",
    )

    # -- preprocess --------------------------------------------------------
    prep_p = sub.add_parser("preprocess", help="Prepare input sequence file")
    prep_p.add_argument("input", help="Path to raw input file")
    prep_p.add_argument("output", help="Path for preprocessed output")
    prep_p.add_argument(
        "--protein", action="store_true",
        help="Treat input as protein (FASTA)",
    )

    # -- convert-config ----------------------------------------------------
    conv_p = sub.add_parser("convert-config", help="Convert legacy .conf to YAML")
    conv_p.add_argument("input", help="Path to legacy .conf file")
    conv_p.add_argument("output", help="Path for YAML output")

    # -- visualize ---------------------------------------------------------
    viz_p = sub.add_parser("visualize", help="Generate PyMOL visualization script")
    viz_p.add_argument("pdb", help="Path to PDB file")
    viz_p.add_argument("positions", help="Path to predicted positions file")
    viz_p.add_argument("output", help="Path for .pml output script")
    viz_p.add_argument("--chain", default="A", help="Chain ID (default: A)")
    viz_p.add_argument(
        "--run", action="store_true",
        help="Execute the script in PyMOL after generation",
    )

    return parser


def _load_config(config_path: str):
    """Load config from YAML or legacy .conf file."""
    from protein_segmentator.models.config import SegmentatorConfig

    path = Path(config_path)
    if path.suffix in (".yaml", ".yml"):
        return SegmentatorConfig.from_yaml(path)
    elif path.suffix == ".conf":
        return SegmentatorConfig.from_legacy_conf(path)
    else:
        # Try YAML first, fall back to legacy
        try:
            return SegmentatorConfig.from_yaml(path)
        except Exception:
            return SegmentatorConfig.from_legacy_conf(path)


def _handle_run(args: argparse.Namespace) -> int:
    """Handle 'run' subcommand."""
    from protein_segmentator.pipeline.runner import Pipeline

    cfg = _load_config(args.config)
    pipeline = Pipeline(cfg)
    result = pipeline.run_all()

    print(f"Segmentation complete. Found {len(result.positions)} boundaries.")
    if result.positions:
        print(f"Positions: {', '.join(str(p) for p in result.positions)}")
    return 0


def _handle_run_data(args: argparse.Namespace) -> int:
    """Handle 'run-data' subcommand."""
    from protein_segmentator.pipeline.runner import Pipeline

    cfg = _load_config(args.config)
    pipeline = Pipeline(cfg)
    pipeline.run_data_save()
    print("Data processing complete.")
    return 0


def _handle_run_segmentation(args: argparse.Namespace) -> int:
    """Handle 'run-segmentation' subcommand."""
    from protein_segmentator.pipeline.runner import Pipeline

    cfg = _load_config(args.config)
    pipeline = Pipeline(cfg)
    result = pipeline.run_segmentation_from_saved()

    print(f"Segmentation complete. Found {len(result.positions)} boundaries.")
    if result.positions:
        print(f"Positions: {', '.join(str(p) for p in result.positions)}")
    return 0


def _handle_evaluate(args: argparse.Namespace) -> int:
    """Handle 'evaluate' subcommand."""
    from protein_segmentator.evaluation.metrics import (
        evaluate_boundaries,
        read_positions,
    )

    predicted = read_positions(args.predicted)
    real = read_positions(args.real)
    perf = evaluate_boundaries(predicted, real, tolerance=args.tolerance)
    print(perf.to_legacy_report())
    return 0


def _handle_preprocess(args: argparse.Namespace) -> int:
    """Handle 'preprocess' subcommand."""
    from protein_segmentator.preprocessing.text_processors import (
        prepare_sequence_file,
    )

    prepare_sequence_file(args.input, args.output, is_protein=args.protein)
    print(f"Preprocessed: {args.input} → {args.output}")
    return 0


def _handle_convert_config(args: argparse.Namespace) -> int:
    """Handle 'convert-config' subcommand."""
    from protein_segmentator.models.config import SegmentatorConfig

    cfg = SegmentatorConfig.from_legacy_conf(args.input)
    cfg.to_yaml(args.output)
    print(f"Converted: {args.input} → {args.output}")
    return 0


def _handle_visualize(args: argparse.Namespace) -> int:
    """Handle 'visualize' subcommand."""
    from protein_segmentator.evaluation.metrics import read_positions
    from protein_segmentator.visualization.pymol_bridge import (
        generate_pymol_script,
        run_pymol,
    )

    positions = read_positions(args.positions)
    generate_pymol_script(args.pdb, positions, args.output, chain=args.chain)
    print(f"PyMOL script written: {args.output}")

    if args.run:
        rc = run_pymol(args.output)
        return rc
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(name)s: %(message)s")
    else:
        logging.basicConfig(level=logging.WARNING)

    if not args.command:
        parser.print_help()
        return 1

    handlers = {
        "run": _handle_run,
        "run-data": _handle_run_data,
        "run-segmentation": _handle_run_segmentation,
        "evaluate": _handle_evaluate,
        "preprocess": _handle_preprocess,
        "convert-config": _handle_convert_config,
        "visualize": _handle_visualize,
    }

    try:
        handler = handlers.get(args.command)
        if handler is None:
            parser.error(f"Unknown command: {args.command}")
            return 1
        return handler(args)
    except SegmentatorError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
