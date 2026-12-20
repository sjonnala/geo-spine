"""The compute kernel registry, the kernel docstrings and the README agree on kernel numbers, and the
board's "Kernel #3" for the G-204 embedding delta maps to repo Kernel #4 without renaming anything."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import spine.compute as compute

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _docstring(module: str) -> str:
    path = SRC / (module.replace(".", "/") + ".py")
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")))
    assert doc is not None, module
    return doc


def test_registry_numbers_match_module_docstrings() -> None:
    assert sorted(compute.KERNEL_REGISTRY) == list(range(1, len(compute.KERNEL_REGISTRY) + 1))
    for n, module in compute.KERNEL_REGISTRY.items():
        assert _docstring(module).startswith(f"Kernel #{n},"), module


def test_each_number_claimed_by_exactly_one_kernel() -> None:
    claims: dict[int, list[str]] = {}
    for path in sorted((SRC / "spine" / "compute").glob("*.py")):
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
        m = re.match(r"Kernel #(\d+),", doc)
        if m:
            claims.setdefault(int(m.group(1)), []).append(path.stem)
    assert {n: v for n, v in claims.items() if len(v) > 1} == {}
    assert {n: f"spine.compute.{v[0]}" for n, v in claims.items()} == compute.KERNEL_REGISTRY


def test_board_alias_and_readme_agree() -> None:
    assert compute.BOARD_ALIASES == {"G-204 Kernel #3 (embedding delta)": 4}
    assert compute.KERNEL_REGISTRY[4] == "spine.compute.embedding_delta"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "also calls itself Kernel #3" not in readme
    for n, module in compute.KERNEL_REGISTRY.items():
        assert f"| #{n} | `{module.rsplit('.', 1)[1]}` |" in readme, module
