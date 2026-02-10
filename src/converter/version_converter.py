"""Core version conversion logic for ONNX models.

This module wraps the ONNX version converter API and provides a higher-level
interface for converting models between opset versions, with built-in validation
and informative logging.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import onnx
from onnx import ModelProto, checker, version_converter

logger = logging.getLogger(__name__)


class VersionConverter:
    """Converts ONNX models between opset versions within the default domain.

    The converter handles the full pipeline: load, inspect, convert, validate,
    and save. It supports both upgrading (lower to higher opset) and downgrading
    (higher to lower opset) for operators with registered adapters.

    Example:
        >>> converter = VersionConverter(target_opset=17)
        >>> converter.convert("model_opset13.onnx", "model_opset17.onnx")
    """

    def __init__(
        self,
        target_opset: int,
        validate: bool = True,
        full_check: bool = False,
    ) -> None:
        """Initialize the version converter.

        Args:
            target_opset: Target opset version for the default domain ("ai.onnx").
            validate: Whether to run the ONNX checker after conversion.
            full_check: Whether to enable full validation (includes shape inference).
        """
        if not isinstance(target_opset, int) or target_opset < 1:
            raise ValueError(f"target_opset must be a positive integer, got {target_opset}")

        self.target_opset = target_opset
        self.validate = validate
        self.full_check = full_check

    def load_model(self, input_path: str | Path) -> ModelProto:
        """Load an ONNX model from disk.

        Args:
            input_path: Path to the ONNX model file.

        Returns:
            The loaded ModelProto.

        Raises:
            FileNotFoundError: If the model file does not exist.
            onnx.checker.ValidationError: If the model is invalid.
        """
        input_path = Path(input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Model file not found: {input_path}")

        logger.info("Loading model from %s", input_path)
        model = onnx.load_model(str(input_path))

        current_opset = self._get_default_opset(model)
        logger.info(
            "Loaded model: IR version=%d, opset=%d, nodes=%d",
            model.ir_version,
            current_opset,
            len(model.graph.node),
        )
        return model

    def convert(
        self,
        input_path: str | Path,
        output_path: Optional[str | Path] = None,
    ) -> ModelProto:
        """Convert an ONNX model to the target opset version.

        This is the main entry point that runs the full pipeline:
        load -> convert -> validate -> save.

        Args:
            input_path: Path to the source ONNX model.
            output_path: Path to save the converted model. If None, the model
                is converted in memory and returned without saving.

        Returns:
            The converted ModelProto.

        Raises:
            FileNotFoundError: If the input model does not exist.
            RuntimeError: If conversion fails (e.g., missing adapter).
            onnx.checker.ValidationError: If validation fails after conversion.
        """
        model = self.load_model(input_path)
        converted = self.convert_model(model)

        if output_path is not None:
            self.save_model(converted, output_path)

        return converted

    def convert_model(self, model: ModelProto) -> ModelProto:
        """Convert a loaded ModelProto to the target opset version.

        Args:
            model: The source ModelProto.

        Returns:
            A new ModelProto converted to the target opset version.

        Raises:
            RuntimeError: If the version converter encounters an unsupported
                operator transition (missing adapter).
        """
        current_opset = self._get_default_opset(model)

        if current_opset == self.target_opset:
            logger.info("Model is already at opset %d, no conversion needed", current_opset)
            return model

        direction = "Upgrading" if self.target_opset > current_opset else "Downgrading"
        logger.info(
            "%s model from opset %d to opset %d",
            direction,
            current_opset,
            self.target_opset,
        )

        converted = version_converter.convert_version(model, self.target_opset)

        new_opset = self._get_default_opset(converted)
        logger.info(
            "Conversion complete: opset %d -> %d, nodes: %d -> %d",
            current_opset,
            new_opset,
            len(model.graph.node),
            len(converted.graph.node),
        )

        if self.validate:
            self.validate_model(converted)

        return converted

    def validate_model(self, model: ModelProto) -> None:
        """Validate a model using the ONNX checker.

        Args:
            model: The ModelProto to validate.

        Raises:
            onnx.checker.ValidationError: If the model is invalid.
        """
        logger.info("Validating converted model (full_check=%s)...", self.full_check)
        checker.check_model(model, full_check=self.full_check)
        logger.info("Validation passed")

    def save_model(self, model: ModelProto, output_path: str | Path) -> None:
        """Save a ModelProto to disk.

        Args:
            model: The ModelProto to save.
            output_path: Destination file path.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Saving converted model to %s", output_path)
        onnx.save_model(model, str(output_path))
        logger.info("Model saved successfully")

    @staticmethod
    def _get_default_opset(model: ModelProto) -> int:
        """Extract the default domain opset version from a model.

        Args:
            model: The ModelProto to inspect.

        Returns:
            The opset version for the default domain ("" or "ai.onnx").
            Returns 0 if no default domain opset is found.
        """
        for opset in model.opset_import:
            if opset.domain in ("", "ai.onnx"):
                return opset.version
        return 0
