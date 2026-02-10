"""Utilities for inspecting ONNX model metadata and the opset version table.

Provides helper functions to extract opset information from models and
display the ONNX version mapping table for reference.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import onnx
from onnx import ModelProto
from onnx.helper import VERSION_TABLE

logger = logging.getLogger(__name__)

# Column headers for the version table
_TABLE_HEADERS = ("Release", "IR Version", "ai.onnx", "ai.onnx.ml", "ai.onnx.training")


def get_model_opset(model_or_path: ModelProto | str | Path) -> dict[str, int]:
    """Get all opset versions declared in a model.

    Args:
        model_or_path: A loaded ModelProto or a path to an ONNX model file.

    Returns:
        A dictionary mapping domain names to opset versions.
        The default domain is normalized to "ai.onnx".
    """
    if isinstance(model_or_path, (str, Path)):
        model = onnx.load_model(str(model_or_path))
    else:
        model = model_or_path

    opsets: dict[str, int] = {}
    for opset in model.opset_import:
        domain = opset.domain if opset.domain else "ai.onnx"
        opsets[domain] = opset.version
    return opsets


def get_opset_version_table() -> list[dict[str, int | str]]:
    """Return the ONNX version table as a list of dictionaries.

    Each entry maps ONNX release versions to their corresponding
    IR version and opset versions for each domain.

    Returns:
        List of dicts with keys: release, ir_version, ai_onnx, ai_onnx_ml,
        and optionally ai_onnx_training.
    """
    rows = []
    for row in VERSION_TABLE:
        entry: dict[str, int | str] = {
            "release": row[0],
            "ir_version": row[1],
            "ai_onnx": row[2],
            "ai_onnx_ml": row[3],
        }
        if len(row) > 4:
            entry["ai_onnx_training"] = row[4]
        rows.append(entry)
    return rows


def print_model_summary(model_or_path: ModelProto | str | Path) -> None:
    """Print a human-readable summary of an ONNX model.

    Args:
        model_or_path: A loaded ModelProto or a path to an ONNX model file.
    """
    if isinstance(model_or_path, (str, Path)):
        model = onnx.load_model(str(model_or_path))
        source = str(model_or_path)
    else:
        model = model_or_path
        source = "<in-memory>"

    opsets = get_model_opset(model)
    graph = model.graph

    print(f"Model: {source}")
    print(f"  IR Version:  {model.ir_version}")
    print(f"  Producer:    {model.producer_name or '(not set)'} {model.producer_version or ''}")
    print(f"  Domain:      {model.domain or '(not set)'}")
    print(f"  Doc String:  {model.doc_string[:80] or '(not set)'}")
    print(f"  Opsets:")
    for domain, version in sorted(opsets.items()):
        print(f"    {domain}: {version}")
    print(f"  Graph:       {graph.name}")
    print(f"    Inputs:    {len(graph.input)}")
    print(f"    Outputs:   {len(graph.output)}")
    print(f"    Nodes:     {len(graph.node)}")
    print(f"    Inits:     {len(graph.initializer)}")


def print_version_table(target_opset: Optional[int] = None) -> None:
    """Print the ONNX version table to stdout.

    Args:
        target_opset: If provided, highlights the row matching this opset version.
    """
    header = f"{'Release':<10} {'IR':<5} {'ai.onnx':<9} {'ai.onnx.ml':<12} {'training':<10}"
    print(header)
    print("-" * len(header))

    for row in VERSION_TABLE:
        release, ir_ver, onnx_ver, ml_ver = row[0], row[1], row[2], row[3]
        train_ver = row[4] if len(row) > 4 else "-"
        marker = " <--" if target_opset is not None and onnx_ver == target_opset else ""
        print(f"{release:<10} {ir_ver:<5} {onnx_ver:<9} {ml_ver:<12} {train_ver:<10}{marker}")
