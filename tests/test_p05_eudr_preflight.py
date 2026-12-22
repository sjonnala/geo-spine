"""Product 05 pre-flight: the 17 G-401 tests ported (geometry 5, validation 8, grounding 4) plus the
edge cases G-402 adds. Synthetic coordinates only; no real plot or producer."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from spine.compute import p05_preflight as pf
from spine.compute.p05_preflight import (
    COMMODITIES,
    MAX_BYTES,
    R_AUTHALIC_M,
    geodesic_area_ha,
    point_buffer_radius_m,
    ring_self_intersects,
    trunc6,
    validate_feature_collection,
)
from spine.decision.p05_grounding import ground_memo


def square(lon0: float, lat0: float, side: float) -> list[list[float]]:
    return [[lon0, lat0], [lon0 + side, lat0], [lon0 + side, lat0 + side], [lon0, lat0 + side], [lon0, lat0]]


def fc(*features: dict[str, Any]) -> str:
    return json.dumps({"type": "FeatureCollection", "features": list(features)})


def feat(geom: dict[str, Any] | None, **props: Any) -> dict[str, Any]:
    return {"type": "Feature", "geometry": geom, "properties": props}


def poly(ring: list[list[float]]) -> dict[str, Any]:
    return {"type": "Polygon", "coordinates": [ring]}


# --- G-401 Geometry (5) -----------------------------------------------------------------------------


def test_area_small_square_equator() -> None:
    side = 0.0018  # about 200 m
    m = math.radians(side) * R_AUTHALIC_M
    got = geodesic_area_ha(poly(square(0, 0, side)))
    assert got == pytest.approx(m * m / 1e4, rel=0.001)


def test_area_shrinks_with_latitude() -> None:
    a0 = geodesic_area_ha(poly(square(0, 0, 0.002)))
    a60 = geodesic_area_ha(poly(square(0, 60, 0.002)))
    assert a60 / a0 == pytest.approx(math.cos(math.radians(60.001)), abs=5e-4)


def test_point_disc_radius() -> None:
    assert point_buffer_radius_m(4.0) == pytest.approx(112.838, abs=0.005)


def test_bowtie_crosses() -> None:
    assert ring_self_intersects([[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]])
    assert not ring_self_intersects(square(0, 0, 1))


def test_trunc_not_round() -> None:
    assert trunc6(1.2345679) == 1.234567
    assert trunc6(-1.2345679) == -1.234567


# --- G-401 Validation (8) ---------------------------------------------------------------------------


def test_good_polygon_and_point() -> None:
    r = validate_feature_collection(
        fc(
            feat(poly(square(-5.5, 6.8, 0.003)), ProducerCountry="CI"),
            feat({"type": "Point", "coordinates": [-5.51, 6.81]}, Area=2.5),
        ),
        "cocoa",
    )
    assert r.ok, r.all_errors()
    assert len(r.plots) == 2


def test_point_over_4ha_needs_polygon_except_cattle() -> None:
    doc = fc(feat({"type": "Point", "coordinates": [-47.9, -15.8]}, Area=6))
    assert not validate_feature_collection(doc, "soya").ok
    assert validate_feature_collection(doc, "cattle").ok


def test_point_without_area_warns_default() -> None:
    r = validate_feature_collection(fc(feat({"type": "Point", "coordinates": [1, 1]})), "coffee")
    assert r.ok
    assert r.plots[0].declared_area_ha == 4.0
    assert r.plots[0].point_disc_radius_m == pytest.approx(112.84)
    assert any("4 ha" in w for w in r.plots[0].warnings)


def test_string_area_rejected() -> None:
    r = validate_feature_collection(fc(feat({"type": "Point", "coordinates": [1, 1]}, Area="3")), "coffee")
    assert not r.ok


def test_holes_lines_open_rings_rejected() -> None:
    outer, hole = square(0, 0, 0.01), square(0.002, 0.002, 0.001)
    bad = [
        {"type": "Polygon", "coordinates": [outer, hole]},
        {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
        {"type": "Polygon", "coordinates": [square(0, 0, 0.01)[:-1] + [[0.0001, 0]]]},
        {"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]]},
    ]
    for g in bad:
        assert not validate_feature_collection(fc(feat(g)), "wood").ok, g["type"]


def test_lat_lon_swapped_out_of_range() -> None:
    r = validate_feature_collection(fc(feat({"type": "Point", "coordinates": [6.8, -120.0]})), "cocoa")
    assert not r.ok


def test_duplicate_after_truncation() -> None:
    ring = [[0, 0], [0.0000001, 0.0000001], [0.001, 0], [0.001, 0.001], [0, 0]]
    assert not validate_feature_collection(fc(feat(poly(ring))), "rubber").ok


def test_size_limit() -> None:
    big = fc(
        *[
            feat({"type": "Point", "coordinates": [1.123456, 1.123456]}, Area=1, ProductionPlace="x" * 2000)
            for _ in range(14000)
        ]
    )
    r = validate_feature_collection(big, "coffee")
    assert not r.ok and "25 MB" in r.errors[0]


# --- G-401 Grounding (4) ----------------------------------------------------------------------------

FACTS = {"f:forest2020_frac": 0.8734, "f:loss_px": 12.0, "f:cos_p95": 0.0566}
LEGAL = {"2023/1115", "2025/2650", "30 December 2026", "4 ha", "2020"}


def test_grounded() -> None:
    memo = (
        "Forest covered 0.873 of the plot in 2020 {f:forest2020_frac}. "
        "Hansen shows 12 loss pixels after the cut-off {f:loss_px}. "
        "Under Reg. 2023/1115 as amended by 2025/2650 this applies from 30 December 2026."
    )
    assert ground_memo(memo, FACTS, LEGAL).passed


def test_rounding_by_written_precision() -> None:
    assert ground_memo("Delta was 0.057 {f:cos_p95}.", FACTS, LEGAL).passed


def test_number_must_be_cited_in_same_sentence() -> None:
    assert not ground_memo(
        "Loss pixels were counted {f:loss_px}. There were 12 of them.", FACTS, LEGAL
    ).passed


def test_unknown_fact_and_wrong_value() -> None:
    assert not ground_memo("Loss was 13 {f:loss_px}.", FACTS, LEGAL).passed
    assert not ground_memo("Loss was 12 {f:nope}.", FACTS, LEGAL).passed


# --- G-402 edge cases -------------------------------------------------------------------------------


def test_multipolygon_valid_and_area_sums() -> None:
    g = {"type": "MultiPolygon", "coordinates": [[square(0, 0, 0.002)], [square(0.01, 0, 0.002)]]}
    r = validate_feature_collection(fc(feat(g)), "coffee")
    assert r.ok, r.all_errors()
    single = geodesic_area_ha(poly(square(0, 0, 0.002)))
    assert r.plots[0].computed_area_ha == pytest.approx(2 * single, rel=1e-4)
    assert r.plots[0].kind == "polygon"


def test_multipolygon_overlapping_parts_rejected() -> None:
    inside = {"type": "MultiPolygon", "coordinates": [[square(0, 0, 0.01)], [square(0.002, 0.002, 0.001)]]}
    crossing = {"type": "MultiPolygon", "coordinates": [[square(0, 0, 0.01)], [square(0.005, 0.005, 0.01)]]}
    for g in (inside, crossing):
        r = validate_feature_collection(fc(feat(g)), "coffee")
        assert any("overlap" in e for e in r.plots[0].errors)


def test_geometry_collection_mixed_point_and_polygon() -> None:
    g = {
        "type": "GeometryCollection",
        "geometries": [{"type": "Point", "coordinates": [1, 1]}, poly(square(1.01, 1.01, 0.002))],
    }
    r = validate_feature_collection(fc(feat(g, Area=1.5)), "cocoa")
    assert r.ok, r.all_errors()
    p = r.plots[0]
    assert p.kind == "mixed" and p.declared_area_ha == 1.5 and p.computed_area_ha


def test_geometry_collection_with_a_line_and_empty_collections_rejected() -> None:
    bad = [
        {
            "type": "GeometryCollection",
            "geometries": [{"type": "LineString", "coordinates": [[0, 0], [1, 1]]}],
        },
        {"type": "GeometryCollection", "geometries": []},
        {"type": "MultiLineString", "coordinates": [[[0, 0], [1, 1]]]},
        {"type": "MultiPoint", "coordinates": []},
    ]
    for g in bad:
        assert not validate_feature_collection(fc(feat(g)), "wood").ok, g


def test_winding_either_way_accepted_same_area() -> None:
    ccw = square(-5.5, 6.8, 0.003)
    cw = list(reversed(ccw))
    a = validate_feature_collection(fc(feat(poly(ccw))), "cocoa")
    b = validate_feature_collection(fc(feat(poly(cw))), "cocoa")
    assert a.ok and b.ok
    assert a.plots[0].computed_area_ha == b.plots[0].computed_area_ha


@pytest.mark.parametrize(
    "ring",
    [
        # figure-eight touching at one vertex
        [[0, 0], [0.002, 0.002], [0.004, 0], [0.004, 0.004], [0.002, 0.002], [0, 0.004], [0, 0]],
        # spike folding back along its own edge
        [[0, 0], [0.004, 0], [0.002, 0], [0.002, 0.003], [0, 0]],
        # all vertices on one line
        [[0, 0], [0.001, 0.001], [0.002, 0.002], [0.003, 0.003], [0, 0]],
    ],
)
def test_self_touching_folded_and_collinear_rings_rejected(ring: list[list[float]]) -> None:
    assert not validate_feature_collection(fc(feat(poly(ring))), "coffee").ok


def test_truncation_merges_distinct_vertices() -> None:
    ring = [[0, 0], [0.0010001, 0], [0.0010004, 0.0000002], [0.001, 0.001], [0, 0.001], [0, 0]]
    r = validate_feature_collection(fc(feat(poly(ring))), "rubber")
    assert any("6-decimal truncation" in e for e in r.plots[0].errors)


def test_size_limit_on_bytes_boundary() -> None:
    over = b" " * (MAX_BYTES + 1)
    assert "25 MB" in validate_feature_collection(over, "cocoa").errors[0]
    at_limit = validate_feature_collection(b" " * MAX_BYTES, "cocoa")
    assert all("25 MB" not in e for e in at_limit.errors)


@pytest.mark.parametrize("commodity", [c for c in COMMODITIES if c != "cattle"])
def test_non_cattle_point_over_4ha_rejected(commodity: str) -> None:
    over = fc(feat({"type": "Point", "coordinates": [10, 10]}, Area=4.01))
    at = fc(feat({"type": "Point", "coordinates": [10, 10]}, Area=4))
    assert not validate_feature_collection(over, commodity).ok
    assert validate_feature_collection(at, commodity).ok


def test_cattle_large_point_and_multipoint_accepted() -> None:
    g = {"type": "MultiPoint", "coordinates": [[10, 10], [10.01, 10.01]]}
    assert validate_feature_collection(fc(feat(g, Area=250)), "cattle").ok


def test_nested_point_bool_nan_and_bad_area_rejected() -> None:
    bad = [
        feat({"type": "Point", "coordinates": [[1, 1]]}),
        feat({"type": "Point", "coordinates": [True, 1]}),
        feat({"type": "Point", "coordinates": [float("nan"), 1]}),
        feat({"type": "Point", "coordinates": [1, 1]}, Area=0),
        feat({"type": "Point", "coordinates": [1, 1]}, Area=-2),
        feat({"type": "Point", "coordinates": [1, 1]}, Area=True),
    ]
    for f in bad:
        assert not validate_feature_collection(fc(f), "coffee").ok, f


def test_third_coordinate_warns() -> None:
    r = validate_feature_collection(fc(feat({"type": "Point", "coordinates": [1, 1, 300]})), "coffee")
    assert r.ok and any("third coordinate" in w for w in r.plots[0].warnings)


def test_declared_area_more_than_5pct_off_warns() -> None:
    ring = square(-5.5, 6.8, 0.003)
    computed = geodesic_area_ha(poly(ring))
    off = validate_feature_collection(fc(feat(poly(ring), Area=round(computed * 1.06, 3))), "cocoa")
    close = validate_feature_collection(fc(feat(poly(ring), Area=round(computed * 1.04, 3))), "cocoa")
    assert off.ok and any("more than 5%" in w for w in off.plots[0].warnings)
    assert close.ok and not close.plots[0].warnings


def test_address_only_micro_small_primary_operator() -> None:
    ok = feat(None, OperatorCategory="micro_small_primary", PostalAddress="SYNTHETIC ADDRESS")
    r = validate_feature_collection(fc(ok), "cocoa")
    assert r.ok and r.plots[0].kind == "address_only" and not r.plots[0].assessable
    assert any("no remote check possible" in w for w in r.plots[0].warnings)
    for bad in (
        feat(None),
        feat(None, PostalAddress="SYNTHETIC ADDRESS"),
        feat(None, OperatorCategory="large"),
    ):
        assert not validate_feature_collection(fc(bad), "cocoa").ok


def test_file_level_rejections() -> None:
    assert not validate_feature_collection("{", "cocoa").file_ok
    assert not validate_feature_collection(json.dumps({"type": "Feature"}), "cocoa").file_ok
    assert not validate_feature_collection(fc(), "cocoa").file_ok
    other_crs = json.dumps(
        {
            "type": "FeatureCollection",
            "crs": {"type": "name", "properties": {"name": "EPSG:3857"}},
            "features": [feat({"type": "Point", "coordinates": [1, 1]})],
        }
    )
    assert not validate_feature_collection(other_crs, "cocoa").file_ok
    with pytest.raises(ValueError):
        validate_feature_collection(fc(feat({"type": "Point", "coordinates": [1, 1]})), "tea")


def test_country_code_and_duplicate_plot_ids() -> None:
    r = validate_feature_collection(
        fc(
            feat({"type": "Point", "coordinates": [1, 1]}, ProducerCountry="Ghana"),
            feat({"type": "Point", "coordinates": [1, 1.1]}, PlotId="A-1"),
            feat({"type": "Point", "coordinates": [1, 1.2]}, PlotId="A-1"),
        ),
        "cocoa",
    )
    assert not r.plots[0].ok and r.plots[1].ok and not r.plots[2].ok


def test_messages_never_carry_producer_name_or_address() -> None:
    sentinel = "SENTINEL-PRODUCER-7f3a"
    addr = "SENTINEL-ADDRESS-91c2"
    doc = fc(
        feat({"type": "Point", "coordinates": [1, 1]}, ProducerName=sentinel, Area="3"),
        feat({"type": "LineString", "coordinates": [[0, 0], [1, 1]]}, ProducerName=sentinel),
        feat(None, ProducerName=sentinel, PostalAddress=addr),
        feat(None, ProducerName=sentinel, PostalAddress=addr, OperatorCategory="micro_small_primary"),
    )
    r = validate_feature_collection(doc, "cocoa", producer_salt="preflight-salt-0123456789")
    dumped = json.dumps([p.as_dict() for p in r.plots]) + json.dumps(r.errors + r.warnings)
    assert sentinel not in dumped and addr not in dumped
    assert all(p.producer_hash and len(p.producer_hash) == 64 for p in r.plots)
    assert "producer_hash" not in json.dumps([p.as_dict() for p in r.plots])  # hash lives on the receipt


def test_module_is_stdlib_only() -> None:
    src = Path(pf.__file__).read_text(encoding="utf-8")
    assert "import numpy" not in src and "shapely" not in src
