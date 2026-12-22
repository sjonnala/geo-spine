"""Product 01 real routing (Gate G1 step 4).

* The two small REAL cassettes in tests/fixtures/valhalla/cassettes_real/ replay offline and parse.
* The matrix recorder is tested with a fake client on SYNTHETIC tables only.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import h3
import pyarrow as pa
import pyarrow.parquet as pq
import record_p01_routing as rec
import shapely

from spine.compute.isochrone_diff import parse_valhalla_isochrone
from spine.compute.valhalla_client import ValhallaClient, matrix_request, parse_matrix_minutes

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "tests" / "fixtures" / "valhalla" / "cassettes_real"


def test_real_cassettes_replay_offline_and_carry_odbl_attribution() -> None:
    client = ValhallaClient(mode="replay", cassette_dir=REAL)
    lat, lon = h3.cell_to_latlng(h3.latlng_to_cell(37.3541, -121.9552, 8))
    iso = client.isochrone(
        {
            "locations": [{"lat": round(lat, 6), "lon": round(lon, 6)}],
            "costing": "auto",
            "contours": [{"time": 10}, {"time": 15}, {"time": 20}],
            "polygons": True,
        }
    )
    assert [c.minutes for c in parse_valhalla_isochrone(iso)] == [10, 15, 20]
    pts = [(37.3541, -121.9552), (37.3382, -121.8863), (37.4419, -122.1430)]
    minutes = parse_matrix_minutes(client.matrix(matrix_request(pts, pts)), ["a", "b", "c"], ["a", "b", "c"])
    assert minutes[("a", "a")] < 1.0 and 5.0 < minutes[("a", "b")] < 20.0  # Santa Clara -> San Jose
    for p in REAL.iterdir():
        note = json.loads(p.read_text(encoding="utf-8"))["_note"]
        assert "REAL" in note and "OpenStreetMap contributors" in note


class FakeClient:
    """Answers a concise matrix: 60 s per 0.01 degree, unreachable beyond 0.5 degree."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def matrix(self, body: dict[str, Any]) -> dict[str, Any]:
        self.bodies.append(body)

        def sec(a: dict[str, float], b: dict[str, float]) -> int | None:
            d = abs(a["lat"] - b["lat"]) + abs(a["lon"] - b["lon"])
            return None if d > 0.5 else round(d * 6000)

        return {
            "sources_to_targets": {
                "durations": [[sec(s, t) for t in body["targets"]] for s in body["sources"]]
            }
        }


def _tables(d: Path) -> None:
    cells = [h3.latlng_to_cell(37.30 + 0.01 * k, -121.90, 8) for k in range(5)]
    pq.write_table(
        pa.Table.from_pylist([{"h3_r8": c, "children_0_5": 10} for c in cells]), d / "children.parquet"
    )
    pts = {"F1": (37.30, -121.90), "F2": (37.30, -121.90), "F3": (37.32, -121.88), "F4": None}
    rows = [
        {
            "facility_id": fid,
            "location_precision": "suppressed" if p is None else "street",
            "geom": None if p is None else shapely.to_wkb(shapely.Point(p[1], p[0])),
        }
        for fid, p in pts.items()
    ]
    pq.write_table(pa.Table.from_pylist(rows), d / "facility.parquet")


def test_recorder_dedupes_targets_and_batches_under_the_pair_limit(tmp_path: Path, monkeypatch: Any) -> None:
    _tables(tmp_path)
    cells, targets, fac_to_target = rec.load_points(tmp_path)
    assert len(cells) == 5 and len(targets) == 2  # F1 and F2 share one address; F4 is suppressed
    assert fac_to_target == {"F1": 0, "F2": 0, "F3": 1}
    monkeypatch.setattr(rec, "MAX_PAIRS", 4)  # 2 targets -> 2 sources per request
    fake = FakeClient()
    grid = rec.record_matrix(fake, cells, targets)  # type: ignore[arg-type]
    assert len(fake.bodies) == 3 and all(len(b["sources"]) * len(b["targets"]) <= 4 for b in fake.bodies)
    assert all(b["verbose"] is False for b in fake.bodies)
    assert len(grid) == 5 and all(len(r) == 2 for r in grid)
    # cell centres snap to residential-or-bigger roads by default; facility points are left alone
    want = {"min_road_class": "residential"}
    assert all(s["search_filter"] == want for b in fake.bodies for s in b["sources"])
    assert all("search_filter" not in t for b in fake.bodies for t in b["targets"])


def test_source_filter_can_be_turned_off_and_rejects_unknown_classes() -> None:
    cell = h3.latlng_to_cell(37.30, -121.90, 8)
    (loc,) = rec.source_locations([cell], "service_other")
    assert "search_filter" not in loc
    (loc,) = rec.source_locations([cell], "tertiary")
    assert loc["search_filter"] == {"min_road_class": "tertiary"}
    try:
        rec.source_locations([cell], "footway")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown road class must be refused")


class FakeLocate:
    """Answers /locate: the snap distance is 100 m per source index; index 2 finds no edge."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def post(self, endpoint: str, body: dict[str, Any]) -> list[dict[str, Any]]:
        assert endpoint == "locate"
        self.bodies.append(body)
        out: list[dict[str, Any]] = []
        for loc in body["locations"]:
            i = round((loc["lat"] - 37.30) / 0.01)
            edges = [] if i == 2 else [{"distance": 100.0 * i + 50.0}, {"distance": 100.0 * i + 7.25}]
            out.append({"input_lat": loc["lat"], "edges": edges})
        return out


def test_snap_distances_are_recorded_per_cell_in_batches(monkeypatch: Any) -> None:
    cells = [h3.latlng_to_cell(37.30 + 0.01 * k, -121.90, 8) for k in range(5)]
    monkeypatch.setattr(rec, "MAX_LOCATE", 2)
    monkeypatch.setattr(h3, "cell_to_latlng", lambda c: (37.30 + 0.01 * cells.index(c), -121.90))
    fake = FakeLocate()
    snaps = rec.record_snaps(fake, cells, "residential")  # type: ignore[arg-type]
    assert len(fake.bodies) == 3 and all(b["verbose"] is True for b in fake.bodies)
    assert snaps == [7.2, 107.2, None, 307.2, 407.2]  # nearest edge, 0.1 m
    summ = rec.snap_summary(snaps)
    assert summ["cells_without_edge"] == 1 and summ["max_m"] == 407.2 and summ["cells_over_500m"] == 0


def test_summary_counts_sources_with_no_reachable_target() -> None:
    grid: list[list[int | None]] = [[60, None], [None, None], [1000, 2000]]
    s = rec.matrix_summary(grid, 3, "residential", [5.0, 600.0, 1200.0])
    assert s["sources_with_no_reachable_target"] == 1 and s["unreachable_pairs"] == 3
    assert s["cells_with_no_target_within_15min"] == 2  # row 3's nearest is 1000 s
    assert s["source_snap"]["cells_over_500m"] == 2 and s["source_snap"]["cells_over_1000m"] == 1


def test_recorder_refuses_output_inside_the_repository(tmp_path: Path) -> None:
    assert rec.main(["--tables", str(tmp_path), "--out", str(ROOT / "data" / "x"), "--note", "n"]) == 2


# --- memo + tiles (Gate G1 step 5), SYNTHETIC inputs only ------------------------------------------


def test_real_memo_banner_replaces_the_synthetic_one() -> None:
    import build_p01_memo_tiles  # noqa: F401  (import check: optional tile packages present)

    from spine.surface import p01_memo

    assert p01_memo.REAL_BANNER != p01_memo.SYNTHETIC_BANNER
    assert not any(ch.isdigit() for ch in p01_memo.REAL_BANNER)  # never trips the grounding verifier


def test_pmtiles_writer_round_trips_a_synthetic_cell(tmp_path: Path) -> None:
    import gzip

    import build_p01_memo_tiles as mt
    import mapbox_vector_tile
    from pmtiles.reader import MmapSource, Reader

    c = h3.latlng_to_cell(37.30, -121.90, 8)
    ring = [[lon, lat] for lat, lon in h3.cell_to_boundary(c)]
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"h3_r8": c, "release_ids": ["a_2024", "b_2024"]},
                "geometry": {"type": "Polygon", "coordinates": [[*ring, ring[0]]]},
            }
        ],
    }
    path = tmp_path / "t.pmtiles"
    assert mt.write_pmtiles({"cells": fc}, path, minzoom=8, maxzoom=9) >= 2
    with path.open("rb") as f:
        r = Reader(MmapSource(f))
        assert r.header()["max_zoom"] == 9 and "OpenStreetMap" in r.metadata()["attribution"]
        n = 2**8
        x = int((-121.90 + 180) / 360 * n)
        import math

        y = int((1 - math.asinh(math.tan(math.radians(37.30))) / math.pi) / 2 * n)
        tile = mapbox_vector_tile.decode(gzip.decompress(r.get(8, x, y)))
    (feat,) = tile["cells"]["features"]
    assert feat["properties"] == {"h3_r8": c, "release_ids": "a_2024,b_2024"}


def test_memo_tiles_refuses_output_inside_the_repository(tmp_path: Path) -> None:
    import build_p01_memo_tiles as mt

    args = [
        "--tables",
        str(tmp_path),
        "--matrix",
        str(tmp_path / "m.json"),
        "--out",
        str(ROOT / "data" / "x"),
    ]
    assert mt.main(args) == 2


def test_centers_layer_draws_rooftop_and_street_points_only() -> None:
    from spine.surface.p01_tiles import centers_feature_collection

    fc = centers_feature_collection(
        [
            ("childcare_center", "rooftop", 40, 37.30, -121.90),
            ("childcare_center", "street", 30, 37.31, -121.91),
            ("childcare_center", "zip_centroid", 20, 37.32, -121.92),
            ("childcare_center", "suppressed", 10, None, None),
            ("family_childcare_home", "street", 8, 37.33, -121.93),
        ]
    )
    assert [f["properties"]["licensed_capacity"] for f in fc["features"]] == [40, 30]


def test_memo_cites_the_family_home_file_when_it_is_separate() -> None:
    from spine.decision.childcare_gap import P01Releases
    from spine.surface.p01_memo import render_memo

    class _Cell:
        h3_r8, minutes, children_0_5 = "8828347029fffff", 15, 10
        seats_per_child, allocated_seats, gap_seats = 0.5, 5.0, 5.0
        facilities_in_reach, raw_seats_in_reach = 2, 30

    class _Region:
        total_seats, simple_ratio_seats_counted, double_count_factor = 30, 60, 2.0

    class _Diff:
        radius_mi, minutes, jaccard, radius_only, iso_only = 2.0, 15, 0.5, 1, 2

    rel = P01Releases("acs_2024", "cdss_c_2025", "osm_2026", "osm_2026", cdss_homes="cdss_h_2025")
    body = render_memo(_Cell(), _Region(), _Diff(), rel, synthetic=False)  # type: ignore[arg-type]
    assert "[src:cdss_c_2025] [src:cdss_h_2025]" in body and "county build" in body


# --- first stretch (cell centre -> snapped road), SYNTHETIC inputs only -----------------------------


def test_first_stretch_seconds_uses_the_stated_speed() -> None:
    import build_p01_memo_tiles as mt

    assert mt.FIRST_STRETCH_KMH == 20.0
    assert mt.first_stretch_seconds(1000.0, 20.0) == 180.0  # 1 km at 20 km/h = 3 minutes
    assert mt.first_stretch_seconds(None, 20.0) == 0.0
    try:
        mt.first_stretch_seconds(10.0, 0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("a zero speed must be refused")


def test_load_region_adds_the_first_stretch_to_every_pair(tmp_path: Path) -> None:
    import build_p01_memo_tiles as mt

    near, far = (h3.latlng_to_cell(37.30 + 0.01 * k, -121.90, 8) for k in range(2))
    pq.write_table(
        pa.Table.from_pylist([{"h3_r8": near, "children_0_5": 10}, {"h3_r8": far, "children_0_5": 10}]),
        tmp_path / "children.parquet",
    )
    fac = [
        {
            "facility_id": "F1",
            "h3_r8": near,
            "licensed_capacity": 20,
            "location_precision": "street",
            "kind": "childcare_center",
            "geom": shapely.to_wkb(shapely.Point(-121.90, 37.30)),
        }
    ]
    pq.write_table(pa.Table.from_pylist(fac), tmp_path / "facility.parquet")
    doc: dict[str, Any] = {
        "sources_h3_r8": [near, far],
        "targets_latlon": [[37.30, -121.90]],
        "facility_target": {"F1": 0},
        "durations": [[540], [540]],  # 9 minutes on the network for both cells
    }
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps(doc), encoding="utf-8")
    snapped = tmp_path / "snapped.json"
    snapped.write_text(json.dumps({**doc, "source_snap_m": [10.0, 500.0]}), encoding="utf-8")
    # +500 m at 20 km/h = +90 s: the far cell drops out of a 10-minute catchment, the near one stays
    region, _ = mt.load_region(tmp_path, snapped, 10)
    assert region.cells[near].raw_seats_in_reach == 20 and region.cells[far].raw_seats_in_reach == 0
    region, _ = mt.load_region(tmp_path, plain, 10)  # an old matrix has no snap: no first stretch
    assert region.cells[far].raw_seats_in_reach == 20


def test_memo_states_the_first_stretch_and_stays_grounded() -> None:
    import build_p01_memo_tiles as mt

    from spine.decision.grounding_verifier import FeatureRow, verify
    from spine.surface.p01_memo import render_memo

    class _Cell:
        h3_r8, minutes, children_0_5 = "8828347029fffff", 15, 10
        seats_per_child, allocated_seats, gap_seats = 0.5, 5.0, 5.0
        facilities_in_reach, raw_seats_in_reach = 2, 30

    class _Region:
        total_seats, simple_ratio_seats_counted, double_count_factor = 30, 60, 2.0

    class _Diff:
        radius_mi, minutes, jaccard, radius_only, iso_only = 2.0, 15, 0.5, 1, 2

    body = render_memo(_Cell(), _Region(), _Diff(), mt.REL, synthetic=False, first_stretch=(1234.4, 20.0))  # type: ignore[arg-type]
    (line,) = [x for x in body.splitlines() if "centre" in x]
    assert "1,234 m" in line and "20 km/h" in line and f"[src:{mt.REL.matrix}]" in line
    rows = [
        FeatureRow(r["feature_id"], Decimal(str(r["value"])), r["unit"], r["release_id"])
        for r in mt.first_stretch_rows(1234.4, 20.0)
    ]
    assert verify(line, rows, {mt.REL.matrix}) == []
    assert "centre" not in render_memo(_Cell(), _Region(), _Diff(), mt.REL, synthetic=False)  # type: ignore[arg-type]
