"""Product 06 command line (Surface context).

    python -m spine.surface.p06_cli PLUMES.json --facilities FACILITIES.json \
        --catalog RELEASES.yaml [--config data/config/p06_attribution_config.json] \
        [--generated-at 2026-12-07T00:00:00Z] [--out R.json]

``PLUMES.json`` is ``{"data_mode": "synthetic"|"real", "plumes": [{"plume_id", "lon", "lat",
"wind_from_deg", "wind_speed_m_s", "emission_rate_kg_hr"?, "observed_at_utc"?}, ...]}``.
``FACILITIES.json`` names its pinned ``release_id``; ``RELEASES.yaml`` must hold that release with
the file's SHA-256 (ADR-001).

Output: the receipt as canonical JSON (to ``--out`` or stdout) and one summary line on stderr with
counts only. Exit codes match ``p05_cli``: 0 released, 1 invalid input, 2 grounding blocked.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from spine.catalog.releases import CatalogError, load_catalog
from spine.compute.p06_attribution import AttributionInputError, load_facility_catalog
from spine.decision.p06_config import P06Config, load_config
from spine.surface.p05_receipt import canonical
from spine.surface.p06_receipt import build_receipt

EXIT = {"RELEASED": 0, "REJECTED_INPUT": 1, "BLOCKED_GROUNDING": 2}


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="p06", description="Product 06 plume attribution evidence pack")
    ap.add_argument("plumes", type=Path)
    ap.add_argument("--facilities", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, required=True)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--generated-at", help="UTC timestamp for a reproducible receipt")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    try:
        cfg = load_config(a.config) if a.config else P06Config()
        facilities = load_facility_catalog(a.facilities, load_catalog(a.catalog))
        ts = datetime.fromisoformat(a.generated_at.replace("Z", "+00:00")) if a.generated_at else None
        raw = a.plumes.read_bytes()
    except (AttributionInputError, CatalogError, ValueError, OSError) as e:
        print(f"p06: invalid input: {e}", file=sys.stderr)
        return EXIT["REJECTED_INPUT"]
    receipt = build_receipt(raw, facilities, cfg, generated_at=ts)
    text = canonical(receipt) + "\n"
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    s = receipt["summary"]
    print(
        f"p06: {receipt['release_status']} plumes={len(receipt['plumes'])} "
        f"high_likelihood={s['high_likelihood']} ambiguous_multi_source={s['ambiguous_multi_source']} "
        f"unattributed={s['unattributed']} low_wind_unreliable={s['low_wind_unreliable']} "
        f"receipt_sha256={receipt['receipt_sha256']}",
        file=sys.stderr,
    )
    return EXIT[receipt["release_status"]]


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
