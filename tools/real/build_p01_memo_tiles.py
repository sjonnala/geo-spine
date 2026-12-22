"""Product 01 Santa Clara: first REAL memo and map tiles (Gate G1 step 5).

Inputs (all outside git): the tables from build_p01_santa_clara.py, the matrix from
record_p01_routing.py, and the origin's isochrone (replayed from the committed real cassette, or
recorded live with --valhalla-url). Outputs (outside git, Director decision 1):

* ``memo_<cell>_15min.md`` + ``features_<cell>.json``: the 2SFCA memo, gated by the grounding
  verifier (the build fails if any figure is ungrounded);
* ``sensitivity.json``: region figures at 10, 15 and 20 minutes (decision 3 side checks);
* ``p01-santa-clara.pmtiles``: layers ``cells`` (per-cell verdicts) and ``centers`` (the same
  point rule as the static viewer), Mapbox Vector Tiles in PMTiles v3, zooms 8 to 12.

First stretch: the matrix measures drive time from the road each cell centre was snapped to
(``source_snap_m``, see record_p01_routing.py). Every pair time here adds that straight-line
distance at FIRST_STRETCH_KMH (20 km/h, ``--first-stretch-kmh``). The router's own speeds in these
tiles for the roads cell centres land on: paved service roads 20 or 25 km/h, driveways 10, gravel
service roads 12, dirt tracks 2 (hiking grade, not a driving speed). 20 km/h is the slower of the
two paved service road speeds, because a long first stretch is usually a rural drive or ranch road.
No detour factor is applied. A matrix without ``source_snap_m`` (the first 2026-12-22 run) gets no
first stretch.

Tiles are written with pmtiles + mapbox-vector-tile instead of tippecanoe (not installed in the
sandbox). Each feature is clipped per tile by the encoder; no simplification is applied.

Run: ``PYTHONPATH=src python3 tools/real/build_p01_memo_tiles.py --tables T --matrix M --out O``
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import h3
import mapbox_vector_tile
import pyarrow.parquet as pq
import shapely
from pmtiles.tile import Compression, TileType, zxy_to_tileid
from pmtiles.writer import Writer
from shapely.geometry import shape

from spine.compute.isochrone_diff import isochrone_diff, parse_valhalla_isochrone
from spine.compute.valhalla_client import ValhallaClient
from spine.decision.childcare_gap import (
    FacilitySeat,
    P01Releases,
    RegionAllocation,
    allocate_region,
    feature_rows,
)
from spine.surface.p01_memo import build_memo
from spine.surface.p01_tiles import ATTRIBUTION, cells_feature_collection, centers_feature_collection

ROOT = Path(__file__).resolve().parents[2]
REAL_CASSETTES = ROOT / "tests" / "fixtures" / "valhalla" / "cassettes_real"
ORIGIN_LATLON = (37.3541, -121.9552)  # same origin as the synthetic fixtures
RADIUS_MI = 2.0
BUILD_ID = "real-g1-step5"
REL = P01Releases(
    acs="acs5_2024",
    cdss="cdss_ccl_centers_2025-05-27",
    routing="osm_geofabrik_ca_2026-12-21",
    matrix="osm_geofabrik_ca_2026-12-21",
    cdss_homes="cdss_ccl_fcch_2025-05-27",
)
EXTENT = 4096
FIRST_STRETCH_KMH = 20.0


def first_stretch_seconds(snap_m: float | None, kmh: float) -> float:
    """Seconds to cover a cell centre's snap distance at ``kmh`` (no snap recorded = 0)."""
    if kmh <= 0:
        raise ValueError("first-stretch speed must be positive")
    return 0.0 if snap_m is None else float(snap_m) / (kmh / 3.6)


def load_snaps(matrix_doc: dict[str, Any]) -> dict[str, float | None]:
    snaps = matrix_doc.get("source_snap_m") or [None] * len(matrix_doc["sources_h3_r8"])
    return dict(zip(matrix_doc["sources_h3_r8"], snaps, strict=True))


def first_stretch_rows(snap_m: float, kmh: float) -> list[dict[str, Any]]:
    """Feature rows that ground the memo's first-stretch line (ADR-004)."""
    return [
        {"feature_id": "first_stretch_m", "value": round(snap_m), "unit": "m", "release_id": REL.matrix},
        {"feature_id": "param_first_stretch_kmh", "value": kmh, "unit": "km/h", "release_id": REL.matrix},
    ]


def load_region(
    tables: Path, matrix: Path, minutes: int, kmh: float = FIRST_STRETCH_KMH
) -> tuple[RegionAllocation, list[dict[str, Any]]]:
    kids = {
        str(r["h3_r8"]): int(r["children_0_5"])
        for r in pq.read_table(tables / "children.parquet").to_pylist()
    }
    fac = [
        r
        for r in pq.read_table(tables / "facility.parquet").to_pylist()
        if r["location_precision"] != "suppressed"
    ]
    m = json.loads(matrix.read_text(encoding="utf-8"))
    seats = [
        FacilitySeat(r["facility_id"], r["h3_r8"], r["licensed_capacity"] or 0, r["location_precision"])
        for r in fac
    ]
    tgt = m["facility_target"]
    snaps = load_snaps(m)
    travel: dict[tuple[str, str], float] = {}
    for cell, row in zip(m["sources_h3_r8"], m["durations"], strict=True):
        extra = first_stretch_seconds(snaps[cell], kmh)
        for f in fac:
            s = row[tgt[f["facility_id"]]]
            if s is not None:
                travel[(cell, f["facility_id"])] = (s + extra) / 60.0
    return allocate_region(kids, seats, travel, minutes=minutes), fac


def origin_isochrone(url: str | None) -> dict[str, Any]:
    lat, lon = h3.cell_to_latlng(h3.latlng_to_cell(*ORIGIN_LATLON, 8))
    body = {
        "locations": [{"lat": round(lat, 6), "lon": round(lon, 6)}],
        "costing": "auto",
        "contours": [{"time": 10}, {"time": 15}, {"time": 20}],
        "polygons": True,
    }
    client = (
        ValhallaClient(base_url=url, mode="live")
        if url
        else ValhallaClient(mode="replay", cassette_dir=REAL_CASSETTES)
    )
    return client.isochrone(body)


# --- tiles -------------------------------------------------------------------------------------------


def _lonlat_to_tile_px(lon: float, lat: float, z: int, x: int, y: int) -> tuple[float, float]:
    n = 2**z
    fx = (lon + 180.0) / 360.0 * n
    fy = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return (fx - x) * EXTENT, (1.0 - (fy - y)) * EXTENT  # MVT y axis flipped by the encoder default


def _tile_range(bounds: tuple[float, float, float, float], z: int) -> Iterable[tuple[int, int]]:
    w, s, e, n = bounds
    n2 = 2**z

    def tx(lon: float) -> int:
        return int((lon + 180.0) / 360.0 * n2)

    def ty(lat: float) -> int:
        return int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n2)

    for x in range(tx(w), tx(e) + 1):
        for y in range(ty(n), ty(s) + 1):
            yield x, y


def _tile_bbox(z: int, x: int, y: int) -> shapely.Polygon:
    n = 2**z

    def lat(yy: int) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * yy / n))))

    return shapely.box(x / n * 360 - 180, lat(y + 1), (x + 1) / n * 360 - 180, lat(y))


def write_pmtiles(layers: dict[str, dict[str, Any]], path: Path, minzoom: int = 8, maxzoom: int = 12) -> int:
    feats = {
        name: [(shape(f["geometry"]), f["properties"]) for f in fc["features"]] for name, fc in layers.items()
    }
    allg = [g for lst in feats.values() for g, _ in lst]
    bounds = shapely.GeometryCollection(allg).bounds if allg else (-180.0, -85.0, 180.0, 85.0)
    tiles: list[tuple[int, bytes]] = []
    for z in range(minzoom, maxzoom + 1):
        for x, y in _tile_range(bounds, z):
            box = _tile_bbox(z, x, y)
            out_layers = []
            for name, lst in feats.items():
                fs = []
                for g, props in lst:
                    if not g.intersects(box):
                        continue
                    clipped = g.intersection(box.buffer((box.bounds[2] - box.bounds[0]) / 64))
                    if clipped.is_empty:
                        continue
                    px = shapely.transform(clipped, lambda a, z=z, x=x, y=y: _project(a, z, x, y))
                    fs.append({"geometry": px.wkt, "properties": _flat(props)})
                if fs:
                    out_layers.append({"name": name, "features": fs})
            if out_layers:
                data = mapbox_vector_tile.encode(
                    out_layers, default_options={"extents": EXTENT, "y_coord_down": False}
                )
                tiles.append((zxy_to_tileid(z, x, y), gzip.compress(data, mtime=0)))
    tiles.sort()
    with path.open("wb") as f:
        w = Writer(f)  # type: ignore[no-untyped-call]
        for tid, data in tiles:
            w.write_tile(tid, data)  # type: ignore[no-untyped-call]
        w.finalize(  # type: ignore[no-untyped-call]
            {
                "tile_type": TileType.MVT,
                "tile_compression": Compression.GZIP,
                "min_zoom": minzoom,
                "max_zoom": maxzoom,
                "min_lon_e7": int(bounds[0] * 1e7),
                "min_lat_e7": int(bounds[1] * 1e7),
                "max_lon_e7": int(bounds[2] * 1e7),
                "max_lat_e7": int(bounds[3] * 1e7),
                "center_zoom": 10,
                "center_lon_e7": int((bounds[0] + bounds[2]) / 2 * 1e7),
                "center_lat_e7": int((bounds[1] + bounds[3]) / 2 * 1e7),
            },
            {
                "attribution": ATTRIBUTION,
                "vector_layers": [{"id": n, "fields": {}} for n in layers],
                "build_id": BUILD_ID,
            },
        )
    return len(tiles)


def _project(a: Any, z: int, x: int, y: int) -> Any:
    import numpy as np

    out = np.empty_like(a)
    for i, (lo, la) in enumerate(a):
        out[i] = _lonlat_to_tile_px(float(lo), float(la), z, x, y)
    return out


def _flat(props: dict[str, Any]) -> dict[str, Any]:
    return {k: (",".join(v) if isinstance(v, list) else v) for k, v in props.items() if v is not None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--matrix", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--valhalla-url", default=None, help="record the isochrone live instead of replaying")
    ap.add_argument(
        "--first-stretch-kmh",
        type=float,
        default=FIRST_STRETCH_KMH,
        help="speed for the cell-centre-to-road distance added to every drive time",
    )
    a = ap.parse_args(argv)
    out = a.out.resolve()
    if out == ROOT or ROOT in out.parents:
        print(f"refusing --out {out}: real per-cell outputs never go inside the repository", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    sens: dict[str, Any] = {}
    regions: dict[int, RegionAllocation] = {}
    fac: list[dict[str, Any]] = []
    for minutes in (10, 15, 20):
        region, fac = load_region(a.tables, a.matrix, minutes, a.first_stretch_kmh)
        regions[minutes] = region
        cells = list(region.cells.values())
        abst = [c for c in cells if c.children_0_5 > 0 and c.zip_centroid_seat_share > 0.5]
        none = [c for c in cells if c.raw_seats_in_reach == 0]
        gap = [c for c in cells if c.gap_seats > 0]
        sens[str(minutes)] = {
            "cells": len(cells),
            "abstain_cells": len(abst),
            "abstain_children": sum(c.children_0_5 for c in abst),
            "no_seats_cells": len(none),
            "no_seats_children": sum(c.children_0_5 for c in none),
            "gap_cells": len(gap),
            "gap_children": round(sum(c.gap_seats for c in gap), 1),
            "total_seats": region.total_seats,
            "double_count_factor": round(region.double_count_factor, 3),
            "first_stretch_kmh": a.first_stretch_kmh,
        }
    (out / "sensitivity.json").write_text(json.dumps(sens, indent=1) + "\n", encoding="utf-8")

    origin = h3.latlng_to_cell(*ORIGIN_LATLON, 8)
    region = regions[15]
    iso = origin_isochrone(a.valhalla_url)
    diff = next(
        d for d in isochrone_diff(origin, parse_valhalla_isochrone(iso), RADIUS_MI) if d.minutes == 15
    )
    cell = region.cells[origin]
    rows = feature_rows(cell, region, diff, REL)
    snap = load_snaps(json.loads(a.matrix.read_text(encoding="utf-8")))[origin]
    first = None if snap is None else (float(snap), a.first_stretch_kmh)
    if first is not None:
        rows += first_stretch_rows(*first)
    allowed = {REL.acs, REL.cdss, REL.routing, REL.matrix, str(REL.cdss_homes)}
    memo, findings = build_memo(
        cell, region, diff, REL, rows, allowed, datetime.now(UTC), synthetic=False, first_stretch=first
    )
    if findings:
        print(f"memo failed grounding: {findings}", file=sys.stderr)
        return 1
    (out / f"memo_{origin}_15min.md").write_text(memo.body_md, encoding="utf-8")
    (out / f"features_{origin}.json").write_text(
        json.dumps({"allowed_releases": sorted(allowed), "rows": rows}, indent=1) + "\n", encoding="utf-8"
    )

    layers = {
        "cells": cells_feature_collection(region, sorted(allowed), BUILD_ID),
        "centers": centers_feature_collection(
            (
                r["kind"],
                r["location_precision"],
                r["licensed_capacity"] or 0,
                shapely.from_wkb(r["geom"]).y,
                shapely.from_wkb(r["geom"]).x,
            )
            for r in fac
        ),
    }
    n_tiles = write_pmtiles(layers, out / "p01-santa-clara.pmtiles")
    summary = {
        "origin": origin,
        "memo": f"memo_{origin}_15min.md",
        "grounding_passed": memo.grounding_passed,
        "tiles": n_tiles,
        "cells_features": len(layers["cells"]["features"]),
        "centers_features": len(layers["centers"]["features"]),
        "sensitivity": sens,
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
