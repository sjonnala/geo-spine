"""Build the REAL Product 01 Santa Clara facility and children tables (Gate G1 step 3).

Inputs are the pinned raw files listed in data/config/p01_real_build.yaml, read from a raw-data
folder outside git. Every file's sha256 is checked against data/catalog/releases.yaml before it is
read; a mismatch or an unpinned release stops the build. Outputs go to ``--out`` (also outside
git) in the same schema as the synthetic fixtures:

* facility.parquet: curated.facility as GeoParquet (EPSG:4326 WKB points), licensed 0-5 sites;
* children.parquet: children aged 0-5 per H3 res-8 cell (ACS 2020-2024);
* build_summary.json: counts, seats, the ZIP-centroid seat share and every fallback used;
* geocode_unmatched.csv: centers that fell back to their ZIP point, for review.

Director decision 1 keeps the per-cell table internal, so this script refuses an --out inside the
repository. Nothing here touches the network.

Run: ``PYTHONPATH=src python3 tools/real/build_p01_santa_clara.py --raw <dir> --out <dir>``
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h3
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
import yaml

from spine.catalog.models import LicenseClass, Provenance
from spine.catalog.releases import assert_publishable, load_catalog
from spine.compute.children_alloc import (
    AllocationStats,
    round_preserving_total,
    split_tracts_to_block_groups,
    spread_to_cells,
)
from spine.identity.cdss_real import CdssConfig, CurationStats, Placed, curate_real_cdss
from spine.identity.facilities import facility_columns
from spine.identity.geocode import AddressRangeIndex, census_batch_points, zip_centroids
from spine.identity.tiger_io import (
    Ring,
    acs_rows_from_file,
    read_shapefile_zip,
    read_tsv_zip,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "data" / "config" / "p01_real_build.yaml"
CATALOG = ROOT / "data" / "catalog" / "releases.yaml"
METHOD_VER = "0.1.0"
BUILD_ID = "real-g1-step3"


class ChecksumError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs(cfg: Mapping[str, Any], catalog_path: Path, raw: Path) -> dict[str, Path]:
    """Resolve every configured input and check its sha256 against the pinned catalog row."""
    catalog = load_catalog(catalog_path)
    inputs: dict[str, str] = dict(cfg["inputs"])
    assert_publishable(catalog, inputs)
    paths: dict[str, Path] = {}
    for rid, rel in sorted(inputs.items()):
        p = raw / rel
        if not p.is_file():
            raise FileNotFoundError(f"{rid}: {p} not found")
        got, want = sha256_file(p), catalog[rid].sha256
        if got != want:
            raise ChecksumError(f"{rid}: sha256 {got} does not match the catalog pin {want}")
        paths[rid] = p
    return paths


def rings_to_geometry(parts: list[Ring]) -> shapely.Geometry:
    """Shapefile polygon parts -> (Multi)Polygon: clockwise rings are shells, the rest holes."""
    shells: list[list[Ring]] = []
    holes: list[Ring] = []
    for ring in parts:
        if shapely.LinearRing(ring).is_ccw:
            holes.append(ring)
        else:
            shells.append([ring])
    polys = [shapely.Polygon(s[0]) for s in shells]
    for hole in holes:
        pt = shapely.Point(hole[0])
        for k, poly in enumerate(polys):
            if poly.contains(pt):
                shells[k].append(hole)
                break
    built = [shapely.Polygon(s[0], s[1:]) for s in shells]
    return built[0] if len(built) == 1 else shapely.MultiPolygon(built)


def area_cells(
    records: list[tuple[dict[str, str], list[Ring]]], res: int
) -> tuple[dict[str, list[str]], dict[str, str]]:
    cells: dict[str, list[str]] = {}
    point: dict[str, str] = {}
    for row, parts in records:
        geoid = row["GEOID"]
        geom = rings_to_geometry(parts)
        cells[geoid] = sorted(h3.geo_to_cells(geom.__geo_interface__, res))
        point[geoid] = h3.latlng_to_cell(float(row["INTPTLAT"]), float(row["INTPTLON"]), res)
    return cells, point


def build_children(
    paths: Mapping[str, Path], cfg: Mapping[str, Any]
) -> tuple[dict[str, int], AllocationStats, dict[str, int]]:
    region, ch = cfg["region"], cfg["children"]
    fips, res = region["county_fips"], int(region["h3_res"])
    tracts = {
        r["GEO_ID"].split("US", 1)[1]: sum(int(r[c]) for c in ch["tract_columns"])
        for r in acs_rows_from_file(paths[ch["acs_release"]], f"1400000US{fips}")
    }
    county_row = acs_rows_from_file(paths[ch["acs_release"]], f"0500000US{fips}")
    county_total = sum(int(county_row[0][c]) for c in ch["tract_columns"]) if county_row else -1
    bgs = {
        r["GEO_ID"].split("US", 1)[1]: sum(int(r[c]) for c in ch["block_group_columns"])
        for r in acs_rows_from_file(paths[ch["split_release"]], f"1500000US{fips}")
    }
    stats = AllocationStats()
    bg_children, orphans = split_tracts_to_block_groups(tracts, bgs, stats)
    bg_recs = [
        rec
        for rec in read_shapefile_zip(paths["tiger_2024_06_bg"])
        if rec[0]["STATEFP"] + rec[0]["COUNTYFP"] == fips and rec[0]["GEOID"] in bg_children
    ]
    cells_of, point_of = area_cells(bg_recs, res)
    missing = sorted(set(bg_children) - set(cells_of))
    if missing:
        raise ValueError(f"block groups with ACS rows but no TIGER shape: {missing[:5]}")
    areas: dict[str, float] = dict(bg_children)
    if orphans:
        tr_recs = [r for r in read_shapefile_zip(paths["tiger_2024_06_tract"]) if r[0]["GEOID"] in orphans]
        tc, tp = area_cells(tr_recs, res)
        cells_of.update(tc)
        point_of.update(tp)
        areas.update({t: float(tracts[t]) for t in orphans})
    per_cell = round_preserving_total(spread_to_cells(areas, cells_of, point_of, stats))
    stats.total_children = sum(per_cell.values())
    checks = {
        "county_b09001_0_5": county_total,
        "tract_sum": sum(tracts.values()),
        "cell_sum": stats.total_children,
        "block_groups_b01001": len(bgs),
        "tracts_b09001": len(tracts),
    }
    return per_cell, stats, checks


def build_facilities(
    paths: Mapping[str, Path], cfg: Mapping[str, Any]
) -> tuple[list[Placed], dict[str, CurationStats]]:
    ccfg = CdssConfig.from_dict(cfg)
    index = AddressRangeIndex.from_addrfeat(read_shapefile_zip(paths["tiger_2024_06085_addrfeat"]))
    zips = zip_centroids(read_tsv_zip(paths["census_gaz_zcta_2024"]))
    with paths["census_geocoder_cdss_centers_2026-12-22"].open(encoding="utf-8", newline="") as f:
        census = census_batch_points(csv.reader(f))
    placed: list[Placed] = []
    stats: dict[str, CurationStats] = {}
    for rid in ("cdss_ccl_centers_2025-05-27", "cdss_ccl_fcch_2025-05-27"):
        prov = Provenance(
            release_id=rid, method_ver=METHOD_VER, build_id=BUILD_ID, license_class=LicenseClass.RESTRICTED
        )
        with paths[rid].open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        stats[rid] = CurationStats()
        placed += curate_real_cdss(rows, ccfg, prov, index.locate, zips, stats[rid], census)
    return placed, stats


def write_facility_geoparquet(placed: list[Placed], path: Path) -> None:
    recs = [facility_columns(p.facility) for p in placed]
    geoms = [
        shapely.to_wkb(shapely.Point(p.lon, p.lat)) if p.lat is not None and p.lon is not None else None
        for p in placed
    ]
    cols = ["facility_id", "gers_id", "kind", "licensed_capacity", "status", "location_precision", "h3_r8"]
    tail = ["release_id", "method_ver", "build_id", "license_class"]
    types = {"licensed_capacity": pa.int32()}
    table = pa.table(
        {
            **{c: pa.array([r[c] for r in recs], types.get(c, pa.string())) for c in cols},
            "geom": pa.array(geoms, pa.binary()),
            **{c: pa.array([r[c] for r in recs], pa.string()) for c in tail},
        }
    )
    geo = {
        "version": "1.1.0",
        "primary_column": "geom",
        "columns": {"geom": {"encoding": "WKB", "geometry_types": ["Point"]}},
    }
    pq.write_table(table.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)


def write_children(per_cell: Mapping[str, int], release_id: str, path: Path) -> None:
    rows = [
        {
            "h3_r8": c,
            "children_0_5": n,
            "release_id": release_id,
            "method_ver": METHOD_VER,
            "build_id": BUILD_ID,
            "license_class": "public_domain",
        }
        for c, n in sorted(per_cell.items())
        if n > 0
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)


def seat_summary(placed: list[Placed]) -> dict[str, Any]:
    seats: Counter[str] = Counter()
    sites: Counter[str] = Counter()
    for p in placed:
        key = f"{p.facility.kind}/{p.facility.location_precision}"
        seats[key] += p.facility.licensed_capacity or 0
        sites[key] += 1
    counted = {k: v for k, v in seats.items() if not k.endswith("/suppressed")}
    total = sum(counted.values())
    zip_seats = sum(v for k, v in counted.items() if k.endswith("/zip_centroid"))
    return {
        "sites_by_kind_precision": dict(sorted(sites.items())),
        "seats_by_kind_precision": dict(sorted(seats.items())),
        "seats_counted_0_5": total,
        "zip_centroid_seats": zip_seats,
        "zip_centroid_seat_share_county": round(zip_seats / total, 4) if total else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, required=True, help="raw-data folder holding the pinned files")
    ap.add_argument("--out", type=Path, required=True, help="output folder, outside the repository")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--catalog", type=Path, default=CATALOG)
    a = ap.parse_args(argv)
    out = a.out.resolve()
    if out == ROOT or ROOT in out.parents:
        print(f"refusing --out {out}: real derived tables never go inside the repository", file=sys.stderr)
        return 2
    cfg: dict[str, Any] = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    paths = verify_inputs(cfg, a.catalog, a.raw)
    placed, fstats = build_facilities(paths, cfg)
    per_cell, cstats, checks = build_children(paths, cfg)
    out.mkdir(parents=True, exist_ok=True)
    write_facility_geoparquet(placed, out / "facility.parquet")
    write_children(per_cell, cfg["children"]["acs_release"], out / "children.parquet")
    with (out / "geocode_unmatched.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["facility_id", "precision", "reason"])
        for p in placed:
            if p.reason in ("address_unmatched", "no_zip"):
                w.writerow([p.facility.facility_id, p.facility.location_precision, p.reason])
    summary = {
        "build_id": BUILD_ID,
        "inputs_sha256_verified": sorted(paths),
        "facilities": {
            rid: {
                "rows_in_county": s.rows_in_county,
                "by_status": dict(sorted(s.by_status.items())),
                "excluded_by_type": dict(s.excluded_by_type),
                "unknown_types": dict(s.unknown_types),
                "kept_licensed_0_5": s.kept,
                "placement": dict(sorted(s.reasons.items())),
            }
            for rid, s in fstats.items()
        },
        "seats": seat_summary(placed),
        "children": {
            **checks,
            "cells_with_children": sum(1 for n in per_cell.values() if n > 0),
            "tracts_even_split": cstats.tracts_even_split,
            "tracts_without_block_groups": cstats.tracts_without_block_groups,
            "areas_on_internal_point": cstats.areas_on_internal_point,
        },
        "access_config": cfg["access"],
    }
    (out / "build_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
