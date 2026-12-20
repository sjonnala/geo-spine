"""Embed the SYNTHETIC 7-plot Product 05 receipt in the static Receipt Inspector (deterministic).

The bundled sample is the exact canonical receipt ``make p05-receipt`` releases for the synthetic
cocoa CI/GH plots at 2026-12-07T00:00:00Z with no producer salt. It replaces the text of the
``<script type="application/json" id="bundled-sample">`` block in
``web/p05-receipt-inspector/index.html``. A test regenerates it in memory and compares.

Run: ``make p05-inspector-sample``.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from spine.compute.p05_layers import LayerSummary
from spine.compute.p05_preflight import validate_feature_collection
from spine.decision.p05_config import load_config
from spine.surface.p05_receipt import build_receipt, canonical

ROOT = Path(__file__).resolve().parents[2]
HTML = ROOT / "web" / "p05-receipt-inspector" / "index.html"
FX = ROOT / "tests" / "fixtures" / "p05"
BLOCK = re.compile(r'(<script type="application/json" id="bundled-sample">)(.*?)(</script>)', re.S)


def sample_receipt_text() -> str:
    raw = (FX / "plots_synthetic.geojson").read_bytes()
    doc = json.loads((FX / "layers_synthetic.json").read_text(encoding="utf-8"))
    layers = {k: LayerSummary(**v) for k, v in doc["plots"].items()}
    cfg = load_config(ROOT / "data" / "config" / "p05_triage_config.json")
    report = validate_feature_collection(raw, "cocoa", producer_salt=None)
    receipt = build_receipt(
        report,
        layers,
        cfg,
        input_bytes=raw,
        data_mode=doc["data_mode"],
        generated_at=datetime(2026, 12, 7, tzinfo=UTC),
    )
    text = canonical(receipt)
    if "</" in text or "<!--" in text:
        raise ValueError("receipt text cannot be embedded in a script block")
    return text


def embedded(html: str) -> str:
    m = BLOCK.search(html)
    if m is None:
        raise ValueError("bundled-sample block not found")
    return m.group(2)


def render(html: str) -> str:
    text = sample_receipt_text()
    return BLOCK.sub(lambda m: m.group(1) + text + m.group(3), html, count=1)


def main() -> int:
    HTML.write_text(render(HTML.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"wrote {HTML.relative_to(ROOT)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
