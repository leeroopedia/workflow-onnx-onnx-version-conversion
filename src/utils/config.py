"""Configuration loader for the version conversion workflow.

Reads YAML configuration files and provides typed access to parameters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class ValidationConfig:
    """Validation-related settings."""
    check_model: bool = True
    full_check: bool = False


@dataclass
class OutputConfig:
    """Output-related settings."""
    suffix: Optional[str] = "_converted"
    output_dir: Optional[str] = None
    format: Optional[str] = None


@dataclass
class LoggingConfig:
    """Logging-related settings."""
    level: str = "INFO"


@dataclass
class ConversionConfig:
    """Top-level configuration for the version conversion workflow."""
    target_opset: int = 17
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ConversionConfig:
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            A populated ConversionConfig instance.
        """
        path = Path(path)
        if not path.exists():
            logger.warning("Config file not found: %s. Using defaults.", path)
            return cls()

        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        validation = ValidationConfig(**raw.get("validation", {}))
        output = OutputConfig(**raw.get("output", {}))
        log_cfg = LoggingConfig(**raw.get("logging", {}))

        return cls(
            target_opset=raw.get("target_opset", cls.target_opset),
            validation=validation,
            output=output,
            logging=log_cfg,
        )

    def resolve_output_path(self, input_path: str | Path) -> Path:
        """Determine the output file path based on config and input path.

        Args:
            input_path: The source model file path.

        Returns:
            The resolved output file path.
        """
        input_path = Path(input_path)

        if self.output.output_dir:
            out_dir = Path(self.output.output_dir)
        else:
            out_dir = input_path.parent

        if self.output.suffix:
            stem = input_path.stem + self.output.suffix
        else:
            stem = input_path.stem

        return out_dir / (stem + input_path.suffix)
