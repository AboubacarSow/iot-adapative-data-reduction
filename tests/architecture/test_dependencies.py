
"""Architecture tests: each layer may only import what its rule allows."""

import ast
import sys
from pathlib import Path

import pytest


ROOT = "iot_reduction"
SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src" / ROOT
STDLIB = set(sys.stdlib_module_names)

# Layer -> allowed modules besides the standard library and the layer itself.
# New layers must be explicitly declared here.
ALLOWED = {
    "domain": set(),
    "ingestion": {"pandas", f"{ROOT}.domain"},
    "preprocessing": {f"{ROOT}.domain"},
    "edge": {f"{ROOT}.domain"},
    "cloud": set(),
    "experiments": set(),
}


def imports_in_source(source: str, package: str) -> set[str]:
    """Return absolute names of all imported modules."""
    found = set()

    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)

        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parent = package.split(".")
                parent = parent[: len(parent) - (node.level - 1)]

                module = node.module.split(".") if node.module else []
                base = ".".join([*parent, *module])
            else:
                base = node.module or ""

            found.add(base)
            found.update(
                f"{base}.{alias.name}"
                for alias in node.names
                if alias.name != "*"
            )

    return found


def package_of(path: Path) -> str:
    """Return the fully qualified package containing a source file."""
    return ".".join(
        (ROOT, *path.relative_to(SOURCE_ROOT).parts[:-1])
    )


def is_allowed(module: str, layer: str) -> bool:
    """Check whether a module import is allowed for a given layer."""
    if module == ROOT or module.split(".")[0] in STDLIB:
        return True

    allowed = ALLOWED[layer] | {f"{ROOT}.{layer}"}

    return any(
        module == name or module.startswith(name + ".")
        for name in allowed
    )


def test_all_source_layers_are_declared():
    """Ensure every source layer has an explicit dependency policy."""
    actual_layers = {
        path.name
        for path in SOURCE_ROOT.iterdir()
        if path.is_dir() and not path.name.startswith("__")
    }

    declared_layers = set(ALLOWED)

    assert actual_layers == declared_layers, (
        f"Undeclared layers: {sorted(actual_layers - declared_layers)}\n"
        f"Non-existent declared layers: {sorted(declared_layers - actual_layers)}"
    )


@pytest.mark.parametrize("layer", ALLOWED)
def test_layer_imports_only_allowed_modules(layer):
    """Ensure each layer respects its declared dependency policy."""
    violations = []

    for path in sorted((SOURCE_ROOT / layer).rglob("*.py")):
        source = path.read_text(encoding="utf-8")

        for module in sorted(imports_in_source(source, package_of(path))):
            if not is_allowed(module, layer):
                violations.append(
                    f"{path.relative_to(SOURCE_ROOT)} imports {module}"
                )

    assert not violations, "\n".join(violations)


# Tests of the architecture checker itself.

def test_checker_resolves_relative_and_package_imports():
    source = (
        "import pandas\n"
        "from ..ingestion import skab\n"
        "from . import models\n"
        "from iot_reduction import preprocessing"
    )

    found = imports_in_source(source, f"{ROOT}.domain")

    expected = {
        "pandas",
        f"{ROOT}.ingestion",
        f"{ROOT}.ingestion.skab",
        f"{ROOT}.domain",
        f"{ROOT}.domain.models",
        f"{ROOT}.preprocessing",
    }

    assert expected <= found


def test_rules_reject_forbidden_imports():
    assert not is_allowed("pandas", "domain")
    assert not is_allowed(f"{ROOT}.ingestion.skab", "domain")
    assert not is_allowed(f"{ROOT}.edge", "ingestion")

    assert is_allowed("dataclasses", "domain")
    assert is_allowed(f"{ROOT}.domain.models", "ingestion")
