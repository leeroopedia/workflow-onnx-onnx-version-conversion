# ONNX Version Conversion

> Convert ONNX models between different opset versions to match your target runtime's requirements.

## Overview

### What is this?

ONNX models carry an "opset version" that determines which operators and behaviors are available. Different runtimes (e.g., ONNX Runtime, TensorRT, OpenVINO) support different opset ranges. This tool converts ONNX models from one opset version to another, so you can deploy the same model across runtimes with different opset requirements.

### Why use this?

Without version conversion, you would need to re-export models from their original training framework each time a target runtime requires a different opset. This workflow automates the transformation by applying per-operator adapters that handle renames, attribute changes, and operator decompositions between opset versions.

### When to use this?

- **Upgrading**: A runtime requires a minimum opset version that your model doesn't meet
- **Downgrading**: You need to deploy to an older runtime that doesn't support your model's opset
- **Standardizing**: You're combining models from different sources and need them at a common opset
- **Testing**: You want to verify model behavior across different opset versions

**Example use cases:**
- Upgrade an opset-13 model to opset-17 for the latest ONNX Runtime optimizations
- Downgrade an opset-18 model to opset-15 for a production edge device
- Align all models in a pipeline to opset-17 before composition

---

## Quick Start

### Prerequisites

- Python 3.10+
- An existing ONNX model file (`.onnx`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-onnx-onnx-version-conversion.git
cd workflow-onnx-onnx-version-conversion
pip install -r requirements.txt
```

### Basic Usage

```bash
# Convert a model to opset 17
python scripts/convert.py model.onnx --target-opset 17

# Convert with a custom output path
python scripts/convert.py model.onnx --target-opset 13 -o model_v13.onnx

# Use a config file
python scripts/convert.py model.onnx --config config/default.yaml
```

### Try It Out

```bash
# Create a sample model at opset 13
python examples/create_sample_model.py

# Convert it to opset 17
python scripts/convert.py examples/sample_model_opset13.onnx --target-opset 17

# Inspect the result
python scripts/inspect_model.py examples/sample_model_opset13_converted.onnx
```

---

## Project Structure

```
workflow-onnx-onnx-version-conversion/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml             # Default conversion parameters
├── src/
│   ├── __init__.py
│   ├── converter/
│   │   ├── __init__.py
│   │   └── version_converter.py # Core conversion logic (load, convert, validate, save)
│   └── utils/
│       ├── __init__.py
│       ├── config.py            # YAML configuration loader
│       └── model_info.py        # Model inspection and version table utilities
├── scripts/
│   ├── convert.py               # Main CLI entry point for conversion
│   └── inspect_model.py         # Model inspection and version table CLI
├── examples/
│   └── create_sample_model.py   # Generate a sample model for testing
└── tests/
    ├── __init__.py
    └── test_version_converter.py
```

**Why this structure?** The workflow is a model migration utility, so the code is organized around the conversion pipeline:
- `src/converter/` contains the core conversion logic as a reusable class
- `src/utils/` provides supporting functionality (config loading, model inspection)
- `scripts/` offers CLI entry points that wire configuration to the converter
- `config/` holds YAML files for reproducible conversion settings

---

## Configuration

Edit `config/default.yaml` to set default conversion parameters:

```yaml
target_opset: 17

validation:
  check_model: true
  full_check: false

output:
  suffix: "_converted"
  output_dir: null
  format: null

logging:
  level: INFO
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `target_opset` | Target opset version for the `ai.onnx` domain | `17` |
| `validation.check_model` | Run ONNX checker after conversion | `true` |
| `validation.full_check` | Include shape inference in validation | `false` |
| `output.suffix` | Appended to input filename (set `null` to overwrite) | `"_converted"` |
| `output.output_dir` | Output directory (`null` = same as input) | `null` |
| `logging.level` | Log verbosity: DEBUG, INFO, WARNING, ERROR | `INFO` |

CLI arguments override config file values.

---

## Detailed Usage

### Step-by-Step Guide

The conversion workflow follows five steps:

1. **Load** the source ONNX model and read its current opset version
2. **Determine** the target opset (from CLI argument or config)
3. **Convert** using `onnx.version_converter.convert_version()`, which applies per-operator adapters
4. **Validate** the converted model with the ONNX checker
5. **Save** the converted model to disk

### Programmatic Usage

```python
from src.converter import VersionConverter

# Quick conversion
converter = VersionConverter(target_opset=17)
converter.convert("input.onnx", "output.onnx")

# In-memory conversion
import onnx
model = onnx.load_model("input.onnx")
converter = VersionConverter(target_opset=17, full_check=True)
converted = converter.convert_model(model)
```

### Inspect Model Metadata

```bash
# Show model summary (opset, IR version, graph info)
python scripts/inspect_model.py model.onnx

# Display the ONNX opset version table
python scripts/inspect_model.py --version-table

# Highlight opset 17 in the table
python scripts/inspect_model.py --version-table --target-opset 17
```

### Advanced Options

```bash
# Skip post-conversion validation
python scripts/convert.py model.onnx --target-opset 17 --no-validate

# Full validation with shape inference
python scripts/convert.py model.onnx --target-opset 17 --full-check

# Verbose debug logging
python scripts/convert.py model.onnx --target-opset 17 --log-level DEBUG
```

### Limitations

- Only the default domain (`""` / `"ai.onnx"`) is converted; other domains pass through unchanged
- Not all operator transitions have adapters — the converter will raise `ConvertError` for unsupported transitions
- Some downgrade paths may not be available if operators were introduced without backward adapters

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows standard Python conventions. Run a linter with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [ONNX Version Converter Documentation](https://onnx.ai/onnx/repo-docs/VersionConverter.html)
- [ONNX Versioning Policy](https://onnx.ai/onnx/repo-docs/Versioning.html)
- [ONNX GitHub Repository](https://github.com/onnx/onnx)
- [ONNX Opset Changelog](https://github.com/onnx/onnx/blob/main/docs/Changelog.md)

---

## License

This project is licensed under the Apache 2.0 License. See the [ONNX License](https://github.com/onnx/onnx/blob/main/LICENSE) for the upstream project.
