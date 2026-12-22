"""Product 05 command line (Surface context; the board's ``cli.py``).

    python -m spine.surface.p05_cli PLOTS.geojson --commodity cocoa --layers LAYERS.json \
        [--config data/config/p05_triage_config.json] [--generated-at 2026-12-07T00:00:00Z] [--out R.json]

``LAYERS.json`` is ``{"data_mode": "synthetic"|"real", "plots": {plot_id: {"forest2020_frac": ...,
"hansen_loss_ha_2021_2025": ..., "aef_cos_delta_p95": ..., "aef_valid_pixels": ...}}}``, the output
of ``spine.compute.p05_layers.summarise_plot`` per plot.

The producer salt is read from the ``P05_PRODUCER_SALT`` environment variable only, so it never
lands in shell history or a committed file. Without it, ``producer_hash`` is null. A salt shorter
than 16 characters is refused (exit 3) and is never printed.

Output: the receipt as canonical JSON (to ``--out`` or stdout) and one summary line on stderr with
counts only. No producer name, address or property value is ever printed.
Exit codes: 0 released, 1 pre-flight rejected the file, 2 grounding blocked the release, 3 the
producer salt is too short.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from spine.compute.p05_layers import LayerSummary
from spine.compute.p05_preflight import COMMODITIES, validate_feature_collection
from spine.decision.p05_config import P05Config, load_config
from spine.identity.p05_producer import WeakSaltError
from spine.surface.p05_receipt import build_receipt, canonical

SALT_ENV = "P05_PRODUCER_SALT"
EXIT = {"RELEASED": 0, "REJECTED_PREFLIGHT": 1, "BLOCKED_GROUNDING": 2}


def _layers(doc: dict[str, Any]) -> dict[str, LayerSummary]:
    out: dict[str, LayerSummary] = {}
    for pid, v in doc.get("plots", {}).items():
        out[str(pid)] = LayerSummary(
            forest2020_frac=v.get("forest2020_frac"),
            hansen_loss_ha_2021_2025=v.get("hansen_loss_ha_2021_2025"),
            aef_cos_delta_p95=v.get("aef_cos_delta_p95"),
            aef_valid_pixels=int(v.get("aef_valid_pixels", 0)),
        )
    return out


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="p05", description="Product 05 EUDR plot evidence pack")
    ap.add_argument("plots", type=Path)
    ap.add_argument("--commodity", required=True, choices=COMMODITIES)
    ap.add_argument("--layers", type=Path, required=True)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--generated-at", help="UTC timestamp for a reproducible receipt")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    raw = a.plots.read_bytes()
    cfg = load_config(a.config) if a.config else P05Config()
    layers_doc = json.loads(a.layers.read_text(encoding="utf-8"))
    mode = layers_doc.get("data_mode")
    if mode not in ("synthetic", "real"):
        print("layers file needs data_mode 'synthetic' or 'real'", file=sys.stderr)
        return 1
    ts = datetime.fromisoformat(a.generated_at.replace("Z", "+00:00")) if a.generated_at else None
    try:
        report = validate_feature_collection(raw, a.commodity, producer_salt=os.environ.get(SALT_ENV) or None)
    except WeakSaltError as e:
        print(f"{SALT_ENV}: {e}", file=sys.stderr)
        return 3
    receipt = build_receipt(
        report, _layers(layers_doc), cfg, input_bytes=raw, data_mode=mode, generated_at=ts
    )
    text = canonical(receipt) + "\n"
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    s = receipt["summary"]
    print(
        f"p05: {receipt['release_status']} plots={len(receipt['plots'])} green={s['green']} "
        f"amber={s['amber']} red={s['red']} not_assessable={s['not_assessable']} "
        f"receipt_sha256={receipt['receipt_sha256']}",
        file=sys.stderr,
    )
    return EXIT[receipt["release_status"]]


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
