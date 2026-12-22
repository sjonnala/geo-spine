"""Record REAL Valhalla drive times for Product 01 Santa Clara (Gate G1 step 4).

Needs a Valhalla server built from the pinned Santa Clara roads extract (``osm_geofabrik_ca_2026-12-21``
clip; see that catalog row) and the real tables from tools/real/build_p01_santa_clara.py.

* Sources: the centre of every H3 res-8 cell with children aged 0-5, snapped to the nearest road of
  class ``residential`` or bigger (Valhalla ``search_filter.min_road_class``). A cell centre is not an
  address: left alone it lands on whatever way is nearest, often a farm track, fire road, parking
  aisle or driveway. The snap distance of every cell is recorded (``source_snap_m``) so the memo can
  say how far a cell centre sits from the road it was joined to. ``--source-min-road-class
  service_other`` turns the filter off.
* Targets: every distinct point of a placed facility (several licences can share one address).
* Writes ``<out>/matrix_seconds.json``: cell ids, target points, the facility -> target index map
  and a durations grid in seconds (``null`` = unreachable). Requests are batched by source so each
  stays under the server's ``max_matrix_location_pairs``.

Server setting: the matrix needs ``thor.costmatrix.allow_second_pass = true`` in valhalla.json (the
scripted image has no variable for it; set it and restart). Valhalla 3.9 ships it off, and then the
matrix search stops at its local-road hierarchy limits: in the 2026-12-22 run 110 of 1,965 cells
(all of them in the hills, joined by tracks and service roads) and 23,307 other pairs came back
``null`` although ``/route`` finds a path for them. The summary counts rows with no reachable target
(``sources_with_no_reachable_target``) so a run without the setting is easy to spot.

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
MAX_LOCATE = 500
# Valhalla road classes, biggest first (search_filter.min_road_class takes one of these).
ROAD_CLASSES = (
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "service_other",
)
SOURCE_MIN_ROAD_CLASS = "residential"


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


def source_locations(cells: list[str], min_road_class: str) -> list[dict[str, Any]]:
    """Valhalla locations for cell centres; ``service_other`` means no road-class filter."""
    if min_road_class not in ROAD_CLASSES:
        raise ValueError(f"unknown Valhalla road class {min_road_class!r}")
    out: list[dict[str, Any]] = []
    for c in cells:
        lat, lon = h3.cell_to_latlng(c)
        loc: dict[str, Any] = {"lat": round(lat, 6), "lon": round(lon, 6)}
        if min_road_class != "service_other":
            loc["search_filter"] = {"min_road_class": min_road_class}
        out.append(loc)
    return out


def record_snaps(client: ValhallaClient, cells: list[str], min_road_class: str) -> list[float | None]:
    """Metres from each cell centre to the road edge Valhalla joins it to (``None`` = no edge found)."""
    locs = source_locations(cells, min_road_class)
    snaps: list[float | None] = []
    for k in range(0, len(locs), MAX_LOCATE):
        chunk = locs[k : k + MAX_LOCATE]
        resp: Any = client.post("locate", {"locations": chunk, "costing": "auto", "verbose": True})
        if not isinstance(resp, list) or len(resp) != len(chunk):
            raise ValueError(f"locate batch {k}: shape mismatch")
        for item in resp:
            dists = [float(e["distance"]) for e in item.get("edges") or [] if e.get("distance") is not None]
            snaps.append(round(min(dists), 1) if dists else None)
    return snaps


def snap_summary(snaps: list[float | None]) -> dict[str, Any]:
    known = sorted(s for s in snaps if s is not None)
    if not known:
        return {"cells_without_edge": len(snaps)}

    def q(p: float) -> float:
        return known[min(len(known) - 1, int(p * len(known)))]

    return {
        "cells_without_edge": len(snaps) - len(known),
        "median_m": q(0.5),
        "p95_m": q(0.95),
        "max_m": known[-1],
        "cells_over_500m": sum(1 for s in known if s > 500),
        "cells_over_1000m": sum(1 for s in known if s > 1000),
    }


def record_matrix(
    client: ValhallaClient,
    cells: list[str],
    targets: list[tuple[float, float]],
    min_road_class: str = SOURCE_MIN_ROAD_CLASS,
) -> list[list[int | None]]:
    step = max(1, MAX_PAIRS // max(1, len(targets)))
    grid: list[list[int | None]] = []
    sources = source_locations(cells, min_road_class)
    for k in range(0, len(cells), step):
        chunk = cells[k : k + step]
        body: dict[str, Any] = matrix_request([], targets)
        body["sources"] = sources[k : k + step]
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
    ap.add_argument(
        "--source-min-road-class",
        default=SOURCE_MIN_ROAD_CLASS,
        choices=ROAD_CLASSES,
        help="smallest road class a cell centre may snap to (service_other = no filter)",
    )
    a = ap.parse_args(argv)
    out = a.out.resolve()
    if out == ROOT or ROOT in out.parents:
        print(f"refusing --out {out}: the real matrix never goes inside the repository", file=sys.stderr)
        return 2
    cells, targets, fac_to_target = load_points(a.tables)
    client = ValhallaClient(base_url=a.url, mode="live", timeout_s=600.0)
    snaps = record_snaps(client, cells, a.source_min_road_class)
    grid = record_matrix(client, cells, targets, a.source_min_road_class)
    doc = {
        "_note": a.note,
        "units": "seconds",
        "source_min_road_class": a.source_min_road_class,
        "sources_h3_r8": cells,
        "source_snap_m": snaps,
        "targets_latlon": [list(t) for t in targets],
        "facility_target": fac_to_target,
        "durations": grid,
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "matrix_seconds.json"
    path.write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
    summary = matrix_summary(grid, len(fac_to_target), a.source_min_road_class, snaps)
    summary["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary["bytes"] = path.stat().st_size
    (out / "matrix_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


def matrix_summary(
    grid: list[list[int | None]], facilities: int, min_road_class: str, snaps: list[float | None]
) -> dict[str, Any]:
    reach = [sum(1 for s in row if s is not None and s <= 15 * 60) for row in grid]
    targets = len(grid[0]) if grid else 0
    return {
        "sources": len(grid),
        "targets": targets,
        "facilities": facilities,
        "pairs": len(grid) * targets,
        "unreachable_pairs": sum(1 for row in grid for s in row if s is None),
        "sources_with_no_reachable_target": sum(1 for row in grid if all(s is None for s in row)),
        "cells_with_no_target_within_15min": sum(1 for n in reach if n == 0),
        "source_min_road_class": min_road_class,
        "source_snap": snap_summary(snaps),
    }


if __name__ == "__main__":
    raise SystemExit(main())
