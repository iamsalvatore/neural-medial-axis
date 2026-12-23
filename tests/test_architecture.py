"""Rules that keep the package modular."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

import neural_medial_axis

PACKAGE = Path(neural_medial_axis.__file__).parent
# Each layer may only import from itself and from the layers named here.
ALLOWED = {
    "core": {"config", "export"},
    "pipeline": {"config", "core"},
    "visualization": {"config", "core", "pipeline"},
    "evaluation": {"core", "pipeline", "visualization"},
}


def _layers_imported_by(path: Path) -> set[str]:
    package = path.relative_to(PACKAGE).parent.parts
    layers = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level:
            base = package[: len(package) - node.level + 1]
            layers.add((*base, *(node.module or "").split("."))[0])
    return layers


@pytest.mark.parametrize("layer", ALLOWED)
def test_layers_only_depend_on_lower_ones(layer):
    files = [PACKAGE / f"{layer}.py"] if layer == "pipeline" else (PACKAGE / layer).glob("*.py")
    for path in files:
        assert _layers_imported_by(path) <= ALLOWED[layer] | {layer}, path.name


def test_extraction_needs_no_plotting_library():
    blocked = "import sys; sys.modules.update(dict.fromkeys(['matplotlib', 'contourpy']));"
    code = blocked + "import neural_medial_axis, neural_medial_axis.cli"
    environment = {"PYTHONPATH": str(PACKAGE.parent), "PATH": ""}
    subprocess.run([sys.executable, "-c", code], check=True, env=environment)


def test_only_one_module_knows_the_hardware():
    named = {
        path.name
        for path in PACKAGE.rglob("*.py")
        if re.search(r"torch\.(cuda|mps|xpu|backends|accelerator)", path.read_text())
    }
    assert named == {"device.py"}
