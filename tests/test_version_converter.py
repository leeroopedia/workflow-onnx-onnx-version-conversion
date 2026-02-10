"""Tests for the ONNX version converter."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, checker, helper

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.converter.version_converter import VersionConverter


def _make_simple_model(opset_version: int = 13) -> onnx.ModelProto:
    """Create a minimal valid ONNX model at the specified opset."""
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])

    relu_node = helper.make_node("Relu", inputs=["X"], outputs=["Y"])

    graph = helper.make_graph([relu_node], "test_graph", [X], [Y])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset_version)],
    )
    model.ir_version = 7
    checker.check_model(model)
    return model


class TestVersionConverter:
    """Tests for VersionConverter class."""

    def test_init_valid(self) -> None:
        converter = VersionConverter(target_opset=17)
        assert converter.target_opset == 17
        assert converter.validate is True

    def test_init_invalid_opset(self) -> None:
        with pytest.raises(ValueError, match="positive integer"):
            VersionConverter(target_opset=-1)

    def test_convert_model_upgrade(self) -> None:
        model = _make_simple_model(opset_version=13)
        converter = VersionConverter(target_opset=17)
        converted = converter.convert_model(model)

        opset = VersionConverter._get_default_opset(converted)
        assert opset == 17

    def test_convert_model_same_version(self) -> None:
        model = _make_simple_model(opset_version=13)
        converter = VersionConverter(target_opset=13)
        converted = converter.convert_model(model)

        # Should return the same model unchanged
        opset = VersionConverter._get_default_opset(converted)
        assert opset == 13

    def test_convert_file_roundtrip(self) -> None:
        model = _make_simple_model(opset_version=13)

        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "input.onnx"
            output_path = Path(tmpdir) / "output.onnx"

            onnx.save_model(model, str(input_path))

            converter = VersionConverter(target_opset=17)
            converter.convert(input_path, output_path)

            assert output_path.exists()
            loaded = onnx.load_model(str(output_path))
            opset = VersionConverter._get_default_opset(loaded)
            assert opset == 17

    def test_convert_file_not_found(self) -> None:
        converter = VersionConverter(target_opset=17)
        with pytest.raises(FileNotFoundError):
            converter.convert("/nonexistent/model.onnx")

    def test_get_default_opset(self) -> None:
        model = _make_simple_model(opset_version=15)
        assert VersionConverter._get_default_opset(model) == 15
