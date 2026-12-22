"""Record REAL Valhalla drive times for Product 01 Santa Clara (Gate G1 step 4).

Needs a Valhalla server built from the pinned Santa Clara roads extract (``osm_geofabrik_ca_2026-12-21``
clip; see that catalog row) and the real tables from tools/real/build_p01_santa_clara.py.

* Sources: the centre of every H3 res-8 cell with children aged 0-5.
* Targets: every distinct point of a placed facility (several licences can share one address).
* Writes ``<out>/matrix_seconds.json``: cell ids, target points, the facility -> target index map
  and a durations grid in seconds (``null`` = unreachable). Requests are batched by source so each
  stays under the server's ``max_matrix_location_pairs``.

Like the tables it is built from, the matrix is per-cell data and stays outside git (Director
decision 1). It is an ODbL derivative database (ADR-005 L1): "© OpenStreetMap contributors".

Run: ``PYTHONPATH=src python3 tools/real/record_p01_routing.py --tables <build dir> --out <dir>``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import h3
import pyarrow.parquet as pq
import shapely

from spine.compute.valhalla_client import DEFAULT_URL, ValhallaClient, matrix_request

ROOT = Path(__file__).resolve().parents[2]
MAX_PAIRS = 50_000


def load_points(tables: Path) -> tuple[list[str], list[tuple[float, float]], dict[str, int]]:
    cells = sorted(str(r["h3_r8"]) for r in pq.read_table(tables / "children.parquet").to_pylist())
    targets: list[tuple[float, float]] = []
    index: dict[tuple[float, float], int] = {}
    fac_to_target: dict[str, int] = {}
    for r in sorted(pq.read_table(tables / "facility.parquet").to_pylist(), key=lambda r: r["facility_id"]):
        if r["geom"] is None or r["location_precision"] == "suppressed":
            continue
        g = shapely.from_wkb(r["geom"])
        key = (round(g.y, 6), round(g.x, 6))
        if key not in index:
            index[key] = len(targets)
            targets.append(key)
        fac_to_target[r["facility_id"]] = index[key]
    return cells, targets, fac_to_target


def record_matrix(
    client: ValhallaClient, cells: list[str], targets: list[tuple[float, float]]
) -> list[list[int | None]]:
    step = max(1, MAX_PAIRS // max(1, len(targets)))
    grid: list[list[int | None]] = []
    for k in range(0, len(cells), step):
        chunk = cells[k : k + step]
        body: dict[str, Any] = matrix_request([h3.cell_to_latlng(c) for c in chunk], targets)
        body["verbose"] = False
        resp = client.matrix(body)
        rows = resp["sources_to_targets"]["durations"]
        if len(rows) != len(chunk) or any(len(r) != len(targets) for r in rows):
            raise ValueError(f"matrix batch {k}: shape mismatch")
        grid.extend(rows)
        print(f"  sources {k + len(chunk)}/{len(cells)}", file=sys.stderr)
    return grid


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", type=Path, required=True, help="output folder of build_p01_santa_clara.py")
    ap.add_argument("--out", type=Path, required=True, help="output folder, outside the repository")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--note", required=True, help="provenance note: server version, extract, date")
    a = ap.parse_args(argv)
    out = a.out.resolve()
    if out == ROOT or ROOT in out.parents:
        print(f"refusing --out {out}: the real matrix never goes inside the repository", file=sys.stderr)
        return 2
    cells, targets, fac_to_target = load_points(a.tables)
    client = ValhallaClient(base_url=a.url, mode="live", timeout_s=600.0)
    grid = record_matrix(client, cells, targets)
    doc = {
        "_note": a.note,
        "units": "seconds",
        "sources_h3_r8": cells,
        "targets_latlon": [list(t) for t in targets],
        "facility_target": fac_to_target,
        "durations": grid,
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "matrix_seconds.json"
    path.write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
    reach = [sum(1 for s in row if s is not None and s <= m * 60) for row in grid for m in (15,)]
    summary = {
        "sources": len(cells),
        "targets": len(targets),
        "facilities": len(fac_to_target),
        "pairs": len(cells) * len(targets),
        "unreachable_pairs": sum(1 for row in grid for s in row if s is None),
        "cells_with_no_target_within_15min": sum(1 for n in reach if n == 0),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }
    (out / "matrix_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
