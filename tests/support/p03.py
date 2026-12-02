"""Shared Product 03 test helpers: the fixture generator module and one cached synthetic build."""

from __future__ import annotations

import importlib.util
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FX = ROOT / "tests" / "fixtures"
P03_CATALOG = FX / "releases_p03.fixture.yaml"
P03_MANIFEST = ROOT / "data" / "manifests" / "p03_camp_dixie_fixture.json"


@cache
def gen() -> ModuleType:
    """tools/fixtures/make_camp_dixie_fixtures.py, imported by path (tools/ is not a package)."""
    path = ROOT / "tools" / "fixtures" / "make_camp_dixie_fixtures.py"
    spec = importlib.util.spec_from_file_location("make_camp_dixie_fixtures", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@cache
def pipeline() -> tuple[Any, dict[str, object], Any, tuple[Any, ...]]:
    """Camp training -> pre-registration -> Dixie scored once -> flywheel, on the committed specs."""
    g = gen()
    sources = {k: (ROOT / k).read_text(encoding="utf-8") for k in g.source_files()}
    out: tuple[Any, dict[str, object], Any, tuple[Any, ...]] = g.run(sources)
    return out


@cache
def build() -> dict[str, str]:
    files: dict[str, str] = gen().build_all()
    return files
