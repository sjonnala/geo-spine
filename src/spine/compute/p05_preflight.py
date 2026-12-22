"""Product 05 pre-flight GeoJSON validator (Compute context; the board's ``preflight.py``).

Promotes and hardens G-401's ``p05_plot_check.validate_feature_collection``. It checks an operator's
plot file against the EUDR Information System's published GeoJSON rules (page updated 2026-08-17)
and the Art. 2(28) polygon rule of Reg. (EU) 2023/1115, which Reg. (EU) 2025/2650 left unchanged:

- size: 25 MB per due diligence statement, all GeoJSON included;
- WGS84 (EPSG:4326) positions written ``[lon, lat]``; a Point is flat ``[lon, lat]``, never nested;
- Point, MultiPoint, Polygon, MultiPolygon, GeometryCollection; LineString and MultiLineString rejected;
- polygon rings: at least 4 positions, closed, no holes, no crossing or touching edges, not a straight
  line, no duplicate vertices once the system truncates coordinates to 6 decimals;
- ``Area`` in hectares must be a number (the system reads the string "3" as 0) and positive;
- a Point plot over 4 ha needs a polygon unless the commodity is cattle; a Point with no ``Area`` is
  given 4 ha by the system, so it is evaluated as a disc of radius 112.84 m;
- declared ``Area`` more than 5 % away from the computed geodesic area is a warning;
- Art. 4a(5) as inserted by Reg. (EU) 2025/2650: a micro or small primary operator may give a postal
  address instead of geolocation. Such a feature has ``geometry: null`` and is accepted as
  ``address_only``; it is never remotely assessable.

``ProducerName`` and ``PostalAddress`` are never copied into a report or a message (board ruling 5).
This is an engineering pre-flight, not the Information System's validator and not a verdict.
Python stdlib only; deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from spine.identity.p05_producer import PRODUCER_NAME_KEY, check_salt, producer_hash

METHOD_VER = "1.0.0"
R_AUTHALIC_M = 6371007.181  # WGS84 authalic sphere radius
MAX_BYTES = 25 * 1024 * 1024  # IS limit per DDS submission, all GeoJSON included
POLYGON_THRESHOLD_HA = 4.0  # Art. 2(28): plots over 4 ha need a polygon (not cattle)
DEFAULT_POINT_AREA_HA = 4.0  # IS sets Area = 4 ha when a Point has none
AREA_WARN_REL = 0.05  # declared vs computed area: warn above 5 %
COMMODITIES = ("cattle", "cocoa", "coffee", "oil_palm", "rubber", "soya", "wood")
ALLOWED = frozenset({"Point", "MultiPoint", "Polygon", "MultiPolygon", "GeometryCollection"})
REJECTED = frozenset({"LineString", "MultiLineString"})
MICRO_SMALL_PRIMARY = "micro_small_primary"  # value of OperatorCategory for Art. 4a records
ISO2_RE = re.compile(r"[A-Z]{2}")

Pos = tuple[float, float]
PlotKind = Literal["polygon", "point", "mixed", "address_only"]


@dataclass
class PlotPreflight:
    """One feature's result. Holds no producer name, address or raw properties."""

    index: int
    plot_id: str
    kind: PlotKind | None = None
    geometry_type: str | None = None
    declared_area_ha: float | None = None
    computed_area_ha: float | None = None
    point_disc_radius_m: float | None = None
    producer_country: str | None = None
    producer_hash: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def assessable(self) -> bool:
        """True when a remote check can run: the feature passed and has a geometry."""
        return self.ok and self.kind not in (None, "address_only")

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "plot_id": self.plot_id,
            "status": "passed" if self.ok else "rejected",
            "kind": self.kind,
            "geometry_type": self.geometry_type,
            "declared_area_ha": self.declared_area_ha,
            "computed_area_ha": self.computed_area_ha,
            "point_disc_radius_m": self.point_disc_radius_m,
            "producer_country": self.producer_country,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


@dataclass
class PreflightReport:
    commodity: str
    size_bytes: int = 0
    errors: list[str] = field(default_factory=list)  # file-level
    warnings: list[str] = field(default_factory=list)
    plots: list[PlotPreflight] = field(default_factory=list)

    @property
    def file_ok(self) -> bool:
        return not self.errors

    @property
    def ok(self) -> bool:
        return self.file_ok and all(p.ok for p in self.plots)

    def all_errors(self) -> list[str]:
        return [*self.errors, *(f"{p.plot_id}: {e}" for p in self.plots for e in p.errors)]


# ---------------------------------------------------------------- geometry


def trunc6(x: float) -> float:
    """The IS truncates (not rounds) coordinates to 6 decimals before storing."""
    return math.trunc(x * 1e6) / 1e6


def ring_area_m2(ring: Sequence[Sequence[float]]) -> float:
    """Area of a closed lon/lat ring on the authalic sphere (spherical-excess approximation used by
    common geodesy libraries; error well under 0.1 % for plots of a few hectares)."""
    if len(ring) < 4:
        return 0.0
    total = 0.0
    for a, b in zip(ring[:-1], ring[1:], strict=True):
        total += math.radians(b[0] - a[0]) * (2 + math.sin(math.radians(a[1])) + math.sin(math.radians(b[1])))
    return abs(total * R_AUTHALIC_M**2 / 2.0)


def geodesic_area_ha(geom: Mapping[str, Any]) -> float:
    """Polygon area in hectares (points contribute nothing; see ``point_buffer_radius_m``)."""
    t = geom.get("type")
    if t == "Polygon":
        return ring_area_m2(geom["coordinates"][0]) / 1e4
    if t == "MultiPolygon":
        return sum(ring_area_m2(p[0]) for p in geom["coordinates"]) / 1e4
    if t == "GeometryCollection":
        return sum(geodesic_area_ha(g) for g in geom["geometries"])
    return 0.0


def point_buffer_radius_m(area_ha: float = DEFAULT_POINT_AREA_HA) -> float:
    """Radius of the disc with the declared area (4 ha -> 112.84 m). The disc is a design choice;
    the Regulation does not define one."""
    return math.sqrt(area_ha * 1e4 / math.pi)


def _orient(a: Pos, b: Pos, c: Pos) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Pos, b: Pos, p: Pos) -> bool:
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def segments_intersect(p1: Pos, p2: Pos, p3: Pos, p4: Pos) -> bool:
    """True when the closed segments meet: a proper crossing, a touch, or a collinear overlap."""
    d1, d2 = _orient(p3, p4, p1), _orient(p3, p4, p2)
    d3, d4 = _orient(p1, p2, p3), _orient(p1, p2, p4)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True
    return (
        (d1 == 0 and _on_segment(p3, p4, p1))
        or (d2 == 0 and _on_segment(p3, p4, p2))
        or (d3 == 0 and _on_segment(p1, p2, p3))
        or (d4 == 0 and _on_segment(p1, p2, p4))
    )


def ring_self_intersects(ring: Sequence[Sequence[float]]) -> bool:
    """Non-adjacent edges of a closed ring that cross, touch or overlap. Adjacent edges may only
    share their common vertex: a fold-back along the same line counts as an intersection."""
    pts: list[Pos] = [(float(p[0]), float(p[1])) for p in ring]
    segs = list(zip(pts[:-1], pts[1:], strict=True))
    n = len(segs)
    for i in range(n):
        for j in range(i + 1, n):
            adjacent = j == i + 1 or (i == 0 and j == n - 1)
            if adjacent:
                a, b = segs[i], segs[j]
                shared = b[0] if j == i + 1 else a[0]
                other_a = a[0] if shared == a[1] else a[1]
                other_b = b[1] if shared == b[0] else b[0]
                # Collinear and pointing the same way from the shared vertex: the edges overlap.
                if _orient(shared, other_a, other_b) == 0 and (
                    (other_a[0] - shared[0]) * (other_b[0] - shared[0])
                    + (other_a[1] - shared[1]) * (other_b[1] - shared[1])
                    > 0
                ):
                    return True
                continue
            if segments_intersect(*segs[i], *segs[j]):
                return True
    return False


def _rings_cross(r1: Sequence[Pos], r2: Sequence[Pos]) -> bool:
    s1 = list(zip(r1[:-1], r1[1:], strict=True))
    s2 = list(zip(r2[:-1], r2[1:], strict=True))
    return any(segments_intersect(*a, *b) for a in s1 for b in s2)


def _point_in_ring(p: Pos, ring: Sequence[Pos]) -> bool:
    inside = False
    for a, b in zip(ring[:-1], ring[1:], strict=True):
        if (a[1] > p[1]) != (b[1] > p[1]):
            x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if p[0] < x:
                inside = not inside
    return inside


# ---------------------------------------------------------------- validation


def _is_num(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def _check_position(pos: object, where: str, plot: PlotPreflight) -> Pos | None:
    if not (isinstance(pos, list) and len(pos) in (2, 3) and all(_is_num(v) for v in pos)):
        plot.errors.append(f"{where}: position must be a flat [lon, lat] pair of numbers")
        return None
    lon, lat = float(pos[0]), float(pos[1])
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        plot.errors.append(f"{where}: lon/lat out of range (order must be lon, lat)")
        return None
    if len(pos) == 3:
        plot.warnings.append(f"{where}: third coordinate ignored (the system reads lon, lat only)")
    return lon, lat


def _check_ring(ring: object, where: str, plot: PlotPreflight) -> list[Pos] | None:
    if not isinstance(ring, list) or len(ring) < 4:
        plot.errors.append(f"{where}: polygon ring needs at least 4 positions")
        return None
    n_err = len(plot.errors)
    pts = [_check_position(p, f"{where}[{k}]", plot) for k, p in enumerate(ring)]
    if len(plot.errors) > n_err:
        return None
    pos: list[Pos] = [p for p in pts if p is not None]
    if pos[0] != pos[-1]:
        plot.errors.append(f"{where}: ring not closed (first position != last)")
        return None
    t = [(trunc6(p[0]), trunc6(p[1])) for p in pos]
    body = t[:-1]
    if len(set(body)) != len(body):
        plot.errors.append(f"{where}: duplicate vertices after 6-decimal truncation")
        return None
    if len(body) < 3 or ring_area_m2(t) == 0.0 or all(_orient(t[0], t[1], q) == 0 for q in body[2:]):
        plot.errors.append(f"{where}: degenerate ring (all vertices on one straight line)")
        return None
    if ring_self_intersects(t):
        plot.errors.append(f"{where}: ring edges cross, touch or overlap")
        return None
    return t


def _check_polygon(coords: object, where: str, plot: PlotPreflight) -> list[Pos] | None:
    if not isinstance(coords, list) or not coords:
        plot.errors.append(f"{where}: empty polygon")
        return None
    if len(coords) > 1:
        plot.errors.append(f"{where}: polygons with holes are not accepted")
        return None
    return _check_ring(coords[0], f"{where}.ring0", plot)


def _check_geometry(geom: object, where: str, plot: PlotPreflight, rings: list[list[Pos]]) -> int:
    """Validate one geometry; append valid polygon rings; return the number of point positions."""
    t = geom.get("type") if isinstance(geom, dict) else None
    if t in REJECTED:
        plot.errors.append(f"{where}: {t} is not accepted")
        return 0
    if t not in ALLOWED or not isinstance(geom, dict):
        plot.errors.append(f"{where}: unknown geometry type")
        return 0
    if t == "Point":
        return 1 if _check_position(geom.get("coordinates"), where, plot) else 0
    if t == "MultiPoint":
        pts = geom.get("coordinates")
        if not isinstance(pts, list) or not pts:
            plot.errors.append(f"{where}: empty MultiPoint")
            return 0
        return sum(1 for k, p in enumerate(pts) if _check_position(p, f"{where}.pt{k}", plot))
    if t == "Polygon":
        r = _check_polygon(geom.get("coordinates"), where, plot)
        if r:
            rings.append(r)
        return 0
    if t == "MultiPolygon":
        polys = geom.get("coordinates")
        if not isinstance(polys, list) or not polys:
            plot.errors.append(f"{where}: empty MultiPolygon")
            return 0
        for k, p in enumerate(polys):
            r = _check_polygon(p, f"{where}.poly{k}", plot)
            if r:
                rings.append(r)
        return 0
    parts = geom.get("geometries")
    if not isinstance(parts, list) or not parts:
        plot.errors.append(f"{where}: empty GeometryCollection")
        return 0
    return sum(_check_geometry(g, f"{where}.geom{k}", plot, rings) for k, g in enumerate(parts))


def _check_overlaps(rings: list[list[Pos]], where: str, plot: PlotPreflight) -> None:
    """Parts of one plot must not overlap: no shared edges and no part inside another."""
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            a, b = rings[i], rings[j]
            if _rings_cross(a, b) or _point_in_ring(a[0], b) or _point_in_ring(b[0], a):
                plot.errors.append(f"{where}: polygon parts {i} and {j} overlap or touch")


def _check_address_only(props: Mapping[str, Any], where: str, plot: PlotPreflight) -> None:
    addr = props.get("PostalAddress")
    if props.get("OperatorCategory") != MICRO_SMALL_PRIMARY or not (isinstance(addr, str) and addr.strip()):
        plot.errors.append(
            f"{where}: geometry missing; only a micro or small primary operator (Art. 4a(5)) may give a "
            "postal address instead"
        )
        return
    plot.kind = "address_only"
    plot.warnings.append(f"{where}: postal address only (Art. 4a(5)); no geometry, no remote check possible")


def _plot_id(props: Mapping[str, Any], index: int) -> str:
    pid = props.get("PlotId")
    if isinstance(pid, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", pid):
        return pid
    return f"plot-{index:04d}"


def _feature(feat: object, index: int, commodity: str, salt: str | None, seen: set[str]) -> PlotPreflight:
    where = f"feature[{index}]"
    if not isinstance(feat, dict) or feat.get("type") != "Feature":
        p = PlotPreflight(index=index, plot_id=f"plot-{index:04d}")
        p.errors.append(f"{where}: not a GeoJSON Feature")
        return p
    props_raw = feat.get("properties")
    props: dict[str, Any] = props_raw if isinstance(props_raw, dict) else {}
    plot = PlotPreflight(index=index, plot_id=_plot_id(props, index))
    if plot.plot_id in seen:
        plot.errors.append(f"{where}: PlotId repeats an earlier feature")
    seen.add(plot.plot_id)
    plot.producer_hash = producer_hash(props.get(PRODUCER_NAME_KEY), salt)

    country = props.get("ProducerCountry")
    if country is not None:
        if isinstance(country, str) and ISO2_RE.fullmatch(country):
            plot.producer_country = country
        else:
            plot.errors.append(f"{where}: ProducerCountry must be an ISO 3166-1 alpha-2 code")

    area_prop = props.get("Area")
    if area_prop is not None and not _is_num(area_prop):
        plot.errors.append(f"{where}: Area must be a number (a string is read as 0)")
        area_prop = None
    elif area_prop is not None and area_prop <= 0:
        plot.errors.append(f"{where}: Area must be greater than 0 ha")
        area_prop = None
    area: float | None = float(area_prop) if area_prop is not None else None

    geom = feat.get("geometry")
    if geom is None:
        _check_address_only(props, where, plot)
        return plot

    rings: list[list[Pos]] = []
    n_err = len(plot.errors)
    n_points = _check_geometry(geom, where, plot, rings)
    if len(plot.errors) > n_err:
        return plot
    _check_overlaps(rings, where, plot)
    plot.geometry_type = str(geom["type"])
    plot.kind = "mixed" if (n_points and rings) else ("point" if n_points else "polygon")

    if n_points:
        a = area if area is not None else DEFAULT_POINT_AREA_HA
        plot.declared_area_ha = a
        plot.point_disc_radius_m = round(point_buffer_radius_m(a), 2)
        if area is None:
            plot.warnings.append(f"{where}: point without Area; the system will assume 4 ha")
        if commodity != "cattle" and a > POLYGON_THRESHOLD_HA:
            plot.errors.append(f"{where}: point declared at {a:g} ha; plots over 4 ha need a polygon")
    elif area is not None:
        plot.declared_area_ha = area

    if rings:
        computed = sum(ring_area_m2(r) for r in rings) / 1e4
        plot.computed_area_ha = round(computed, 4)
        if area is not None and not n_points and abs(area - computed) > AREA_WARN_REL * computed:
            plot.warnings.append(
                f"{where}: declared Area {area:g} ha differs from computed {computed:.2f} ha by more than 5%"
            )
    return plot


def validate_feature_collection(
    data: str | bytes, commodity: str, *, producer_salt: str | None = None
) -> PreflightReport:
    """Pre-flight one plot file. ``commodity`` is one of ``COMMODITIES``. A salt shorter than
    ``MIN_SALT_CHARS`` raises ``WeakSaltError`` before the file is read."""
    if producer_salt is not None:
        check_salt(producer_salt)
    if commodity not in COMMODITIES:
        raise ValueError(f"unknown commodity {commodity!r}; expected one of {', '.join(COMMODITIES)}")
    raw = data.encode("utf-8") if isinstance(data, str) else data
    rep = PreflightReport(commodity=commodity, size_bytes=len(raw))
    if len(raw) > MAX_BYTES:
        rep.errors.append("file exceeds the 25 MB per-statement limit")
        return rep
    try:
        doc = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        msg = e.msg if isinstance(e, json.JSONDecodeError) else "not UTF-8"
        rep.errors.append(f"not valid JSON: {msg}")
        return rep
    if not isinstance(doc, dict) or doc.get("type") != "FeatureCollection":
        rep.errors.append("top level must be a FeatureCollection")
        return rep
    crs = doc.get("crs")
    if crs is not None and "4326" not in json.dumps(crs) and "CRS84" not in json.dumps(crs):
        rep.errors.append("only WGS84 (EPSG:4326) coordinates are accepted")
        return rep
    feats = doc.get("features")
    if not isinstance(feats, list) or not feats:
        rep.errors.append("FeatureCollection has no features")
        return rep
    if producer_salt is None and any(
        isinstance(f, dict) and isinstance(f.get("properties"), dict) and PRODUCER_NAME_KEY in f["properties"]
        for f in feats
    ):
        rep.warnings.append("producer names present but no salt given: producer_hash left empty")
    seen: set[str] = set()
    rep.plots = [_feature(f, i, commodity, producer_salt, seen) for i, f in enumerate(feats)]
    return rep
