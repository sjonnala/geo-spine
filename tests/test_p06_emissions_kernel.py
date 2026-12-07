"""Product 06 Kernel #5: geodesic cone geometry on WGS84, bearing wrap-around, weights, the low-wind
guard and the pinned facility catalog. Synthetic facilities and plumes only."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from spine.catalog.releases import load_catalog
from spine.compute import p06_attribution as k5
from spine.compute.p06_attribution import (
    AttributionInputError,
    ConeParams,
    Facility,
    Plume,
    angular_offset,
    attribute,
    geodesic_inverse,
    load_facility_catalog,
)

ROOT = Path(__file__).resolve().parents[1]
FX = ROOT / "tests" / "fixtures"
FACILITIES = FX / "p06" / "facilities_synthetic.json"
RELEASES = FX / "releases_p06.fixture.yaml"


def place(lon: float, lat: float, bearing: float, km: float) -> tuple[float, float]:
    """Spherical direct problem, accurate enough to place test points by bearing and distance."""
    r = 6371.0088
    p1, l1, b = math.radians(lat), math.radians(lon), math.radians(bearing)
    d = km / r
    p2 = math.asin(math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(b))
    l2 = l1 + math.atan2(math.sin(b) * math.sin(d) * math.cos(p1), math.cos(d) - math.sin(p1) * math.sin(p2))
    return math.degrees(l2), math.degrees(p2)


def fac(fid: str, plume: Plume, bearing: float, km: float) -> Facility:
    lon, lat = place(plume.lon, plume.lat, bearing, km)
    return Facility(fid, lon, lat, "synthetic")


# --- geodesy ---------------------------------------------------------------------------------------


def test_vincenty_equator_degree_and_reference_line() -> None:
    d, az = geodesic_inverse(0.0, 0.0, 1.0, 0.0)
    assert d == pytest.approx(111319.4908, abs=1e-3) and az == pytest.approx(90.0)
    d, az = geodesic_inverse(0.0, 0.0, 0.0, 1.0)
    assert d == pytest.approx(110574.3886, abs=1e-3) and az == pytest.approx(0.0)
    # Vincenty (1975) test line, Flinders Peak to Buninyong: 54 972.271 m, azimuth 306 deg 52' 05.37".
    lat1 = -(37 + 57 / 60 + 3.72030 / 3600)
    lon1 = 144 + 25 / 60 + 29.52440 / 3600
    lat2 = -(37 + 39 / 60 + 10.15610 / 3600)
    lon2 = 143 + 55 / 60 + 35.38390 / 3600
    d, az = geodesic_inverse(lon1, lat1, lon2, lat2)
    assert d == pytest.approx(54972.271, abs=1e-3)
    assert az == pytest.approx(306 + 52 / 60 + 5.37 / 3600, abs=1e-5)


def test_coincident_points_and_antimeridian() -> None:
    assert geodesic_inverse(10.0, 10.0, 10.0, 10.0) == (0.0, 0.0)
    d, az = geodesic_inverse(179.99, 0.0, -179.99, 0.0)
    assert d == pytest.approx(2226.39, abs=0.1) and az == pytest.approx(90.0)


@pytest.mark.parametrize(
    ("bearing", "wind_from", "expected"),
    [(5, 355, 10), (355, 5, -10), (0, 0, 0), (180, 0, 180), (0, 180, 180), (90, 270, 180), (359.5, 0.5, -1)],
)
def test_angular_offset_wraps(bearing: float, wind_from: float, expected: float) -> None:
    assert angular_offset(bearing, wind_from) == pytest.approx(expected)


# --- cone geometry ---------------------------------------------------------------------------------


def test_equatorial_cone_upwind_only() -> None:
    p = Plume("EQ", 10.0, 0.0, wind_from_deg=90.0, wind_speed_m_s=4.0)
    facs = [fac("E", p, 90, 5), fac("W", p, 270, 5), fac("N", p, 0, 5), fac("EDGE", p, 119, 5)]
    att = attribute(p, facs)
    assert [c.facility_id for c in att.candidates] == ["E", "EDGE"]
    assert att.candidates[0].offset_deg == pytest.approx(0.0, abs=0.01)
    assert att.nearest_out_of_cone is not None and att.nearest_out_of_cone.facility_id in {"N", "W"}


def test_high_latitude_uses_geodesic_bearing_not_degree_ratios() -> None:
    p = Plume("HL", 24.0, 78.0, wind_from_deg=45.0, wind_speed_m_s=6.0)
    # +0.1 deg lon, +0.02 deg lat: a naive atan2(dlon, dlat) says ~79 deg, the true azimuth is ~46 deg.
    f = Facility("NE", 24.1, 78.02, "synthetic")
    naive = math.degrees(math.atan2(0.1, 0.02))
    assert abs(angular_offset(naive, 45.0)) > 30
    att = attribute(p, [f])
    assert len(att.candidates) == 1
    assert abs(att.candidates[0].offset_deg) < 5
    assert att.candidates[0].distance_km == pytest.approx(3.20, abs=0.05)


def test_wrap_around_355_and_5_degrees() -> None:
    p = Plume("WRAP", -102.45, 31.78, wind_from_deg=355.0, wind_speed_m_s=3.4)
    facs = [fac("B5", p, 5, 2), fac("B340", p, 340, 2), fac("B30", p, 30, 2), fac("B320", p, 320, 2)]
    att = attribute(p, facs)
    by = {c.facility_id: c for c in att.candidates}
    assert set(by) == {"B5", "B340"}
    assert by["B5"].offset_deg == pytest.approx(10.0, abs=0.2)
    assert by["B340"].offset_deg == pytest.approx(-15.0, abs=0.2)
    # The closer to the axis wins at equal distance.
    assert att.candidates[0].facility_id == "B5"


def test_fetch_limit_and_colocated_facility() -> None:
    p = Plume("F", 0.5, 45.0, wind_from_deg=180.0, wind_speed_m_s=5.0)
    att = attribute(p, [fac("FAR", p, 180, 12), fac("NEAR", p, 180, 9.9), Facility("AT", 0.5, 45.0, "x")])
    assert [c.facility_id for c in att.candidates] == ["AT", "NEAR"]
    assert att.candidates[0].offset_deg == 0.0 and att.candidates[0].distance_km == 0.0


def test_weights_normalised_sorted_and_order_independent() -> None:
    p = Plume("W", -102.2, 31.9, wind_from_deg=180.0, wind_speed_m_s=4.0)
    facs = [fac(f"F{i}", p, 180 + d, km) for i, (d, km) in enumerate([(-20, 1), (0, 3), (12, 5), (25, 8)])]
    att = attribute(p, facs)
    assert math.fsum(c.weight for c in att.candidates) == pytest.approx(1.0, abs=1e-12)
    weights = [c.weight for c in att.candidates]
    assert weights == sorted(weights, reverse=True)
    assert 1.0 <= att.effective_candidates <= len(facs)
    shuffled = facs[:]
    random.Random(7).shuffle(shuffled)
    assert attribute(p, shuffled).as_dict() == att.as_dict()


def test_empty_cone_gives_no_forced_attribution() -> None:
    p = Plume("E", 0.0, 0.0, wind_from_deg=0.0, wind_speed_m_s=5.0)
    att = attribute(p, [fac("S", p, 180, 2)])
    assert att.candidates == () and att.weights_sum == 0.0 and att.effective_candidates == 0.0


@pytest.mark.parametrize(("speed", "uncertain"), [(0.0, True), (1.49, True), (1.5, False), (8.0, False)])
def test_low_wind_flag(speed: float, uncertain: bool) -> None:
    p = Plume("L", 0.0, 0.0, wind_from_deg=0.0, wind_speed_m_s=speed)
    assert attribute(p, [fac("N", p, 0, 1)]).wind_direction_uncertain is uncertain


@pytest.mark.parametrize(
    "plume",
    [
        Plume("x", 0.0, 0.0, 360.0, 1.0),
        Plume("x", 0.0, 0.0, -1.0, 1.0),
        Plume("x", 0.0, 91.0, 0.0, 1.0),
        Plume("x", 181.0, 0.0, 0.0, 1.0),
        Plume("x", 0.0, 0.0, 0.0, -1.0),
        Plume("x", 0.0, 0.0, 0.0, 1.0, emission_rate_kg_hr=float("nan")),
        Plume("", 0.0, 0.0, 0.0, 1.0),
    ],
)
def test_invalid_plume_rejected(plume: Plume) -> None:
    with pytest.raises(AttributionInputError):
        attribute(plume, [Facility("A", 0.0, 0.0, "x")])


def test_invalid_params_and_duplicate_facilities() -> None:
    p = Plume("x", 0.0, 0.0, 0.0, 2.0)
    with pytest.raises(AttributionInputError):
        attribute(p, [Facility("A", 0.0, 0.1, "x")], ConeParams(cone_half_angle_deg=0.0))
    with pytest.raises(AttributionInputError):
        attribute(p, [Facility("A", 0.0, 0.1, "x"), Facility("A", 0.0, 0.2, "x")])


# --- pinned facility catalog (ADR-001) -------------------------------------------------------------


def test_catalog_loads_against_pinned_release() -> None:
    cat = load_facility_catalog(FACILITIES, load_catalog(RELEASES))
    assert cat.release.release_id == "fixture_p06_facilities_2026-12-07"
    assert cat.release.status == "pinned" and cat.file_sha256 == cat.release.sha256
    assert len(cat.facilities) == 9 and all(f.facility_id.startswith("SYN-GHGRP-") for f in cat.facilities)


def test_catalog_checksum_mismatch_rejected(tmp_path: Path) -> None:
    doc = json.loads(FACILITIES.read_text(encoding="utf-8"))
    doc["facilities"][0]["latitude"] += 0.001
    bad = tmp_path / "facilities.json"
    bad.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(AttributionInputError, match="does not match release"):
        load_facility_catalog(bad, load_catalog(RELEASES))


@pytest.mark.parametrize("rid", ["ghgrp_latest", "not_in_catalog_2026"])
def test_catalog_unpinned_or_unknown_release_rejected(tmp_path: Path, rid: str) -> None:
    doc = json.loads(FACILITIES.read_text(encoding="utf-8"))
    doc["release_id"] = rid
    bad = tmp_path / "facilities.json"
    bad.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(AttributionInputError):
        load_facility_catalog(bad, load_catalog(RELEASES))


def test_kernel_has_no_verdict_vocabulary() -> None:
    text = Path(k5.__file__).read_text(encoding="utf-8").lower()
    assert "violation" not in text and "liable" not in text and "compliant" not in text
