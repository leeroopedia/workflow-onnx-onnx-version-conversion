#!/usr/bin/env python3
"""Inspect an ONNX model's metadata and opset information.

Usage:
    python scripts/inspect_model.py model.onnx
    python scripts/inspect_model.py model.onnx --version-table
    python scripts/inspect_model.py --version-table --target-opset 17
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.model_info import print_model_summary, print_version_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect an ONNX model or display the opset version table.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Show model summary
  python scripts/inspect_model.py model.onnx

  # Show the ONNX opset version table
  python scripts/inspect_model.py --version-table

  # Show the version table highlighting a target opset
  python scripts/inspect_model.py --version-table --target-opset 17
        """,
    )
    parser.add_argument(
        "input",
        type=str,
        nargs="?",
        default=None,
        help="Path to the ONNX model file to inspect",
    )
    parser.add_argument(
        "--version-table",
        action="store_true",
        help="Print the ONNX release-to-opset version mapping table",
    )
    parser.add_argument(
        "--target-opset",
        type=int,
        default=None,
        help="Highlight this opset version in the version table",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"Error: Model file not found: {input_path}", file=sys.stderr)
            sys.exit(1)
        print_model_summary(input_path)
        print()

    if args.version_table:
        print("ONNX Version Table:")
        print()
        print_version_table(target_opset=args.target_opset)

    if not args.input and not args.version_table:
        print("Error: Provide a model path or use --version-table", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
