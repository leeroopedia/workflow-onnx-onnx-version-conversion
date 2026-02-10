#!/usr/bin/env python3
"""Create a simple sample ONNX model for testing the version converter.

This script creates a minimal ONNX model with a MatMul + Relu graph at opset 13,
which can then be used to test upgrading/downgrading to other opset versions.

Usage:
    python examples/create_sample_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, checker, helper

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def create_sample_model(opset_version: int = 13) -> onnx.ModelProto:
    """Create a minimal ONNX model with MatMul + Relu at the given opset.

    Graph: input (3x4) @ weights (4x2) -> MatMul -> Relu -> output (3x2)

    Args:
        opset_version: The opset version for the model.

    Returns:
        A valid ModelProto.
    """
    # Define inputs and outputs
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 2])

    # Create weight initializer
    weights = np.random.randn(4, 2).astype(np.float32)
    W = helper.make_tensor("W", TensorProto.FLOAT, [4, 2], weights.flatten().tolist())

    # Create nodes
    matmul_node = helper.make_node("MatMul", inputs=["X", "W"], outputs=["matmul_out"])
    relu_node = helper.make_node("Relu", inputs=["matmul_out"], outputs=["Y"])

    # Assemble graph
    graph = helper.make_graph(
        [matmul_node, relu_node],
        "sample_graph",
        [X],
        [Y],
        [W],
    )

    # Build model
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset_version)],
    )
    model.ir_version = 7

    # Validate
    checker.check_model(model)
    return model


def main() -> None:
    output_dir = Path(__file__).parent
    output_path = output_dir / "sample_model_opset13.onnx"

    print(f"Creating sample model at opset 13...")
    model = create_sample_model(opset_version=13)

    onnx.save_model(model, str(output_path))
    print(f"Saved to: {output_path}")
    print(f"  IR version: {model.ir_version}")
    print(f"  Opset:      13")
    print(f"  Nodes:      {len(model.graph.node)}")
    print()
    print("Try converting it:")
    print(f"  python scripts/convert.py {output_path} --target-opset 17")


if __name__ == "__main__":
    main()
