#!/usr/bin/env python3
"""Convert an ONNX model to a different opset version.

Usage:
    python scripts/convert.py input_model.onnx --target-opset 17
    python scripts/convert.py input_model.onnx --target-opset 13 --output output_model.onnx
    python scripts/convert.py input_model.onnx --config config/default.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.converter.version_converter import VersionConverter
from src.utils.config import ConversionConfig

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an ONNX model between opset versions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Upgrade a model to opset 17
  python scripts/convert.py model.onnx --target-opset 17

  # Downgrade a model to opset 13 with custom output path
  python scripts/convert.py model.onnx --target-opset 13 -o model_v13.onnx

  # Use a config file for conversion settings
  python scripts/convert.py model.onnx --config config/default.yaml

  # Convert with full validation (includes shape inference)
  python scripts/convert.py model.onnx --target-opset 17 --full-check
        """,
    )
    parser.add_argument(
        "input",
        type=str,
        help="Path to the input ONNX model file",
    )
    parser.add_argument(
        "--target-opset",
        type=int,
        default=None,
        help="Target opset version for the default domain (overrides config)",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output path for the converted model (overrides config)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip model validation after conversion",
    )
    parser.add_argument(
        "--full-check",
        action="store_true",
        help="Enable full validation including shape inference",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Logging level (overrides config)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load config
    if args.config:
        config = ConversionConfig.from_yaml(args.config)
    else:
        config = ConversionConfig()

    # CLI arguments override config
    target_opset = args.target_opset or config.target_opset
    validate = not args.no_validate and config.validation.check_model
    full_check = args.full_check or config.validation.full_check
    log_level = args.log_level or config.logging.level

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = config.resolve_output_path(args.input)

    # Run conversion
    logger.info("ONNX Version Conversion")
    logger.info("  Input:        %s", args.input)
    logger.info("  Output:       %s", output_path)
    logger.info("  Target opset: %d", target_opset)
    logger.info("  Validate:     %s", validate)

    converter = VersionConverter(
        target_opset=target_opset,
        validate=validate,
        full_check=full_check,
    )

    try:
        converter.convert(args.input, output_path)
        logger.info("Conversion completed successfully")
    except FileNotFoundError as e:
        logger.error("Input file not found: %s", e)
        sys.exit(1)
    except RuntimeError as e:
        logger.error("Conversion failed: %s", e)
        sys.exit(2)
    except Exception as e:
        logger.error("Validation failed: %s", e)
        sys.exit(3)


if __name__ == "__main__":
    main()
