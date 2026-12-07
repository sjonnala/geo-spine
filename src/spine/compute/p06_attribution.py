"""Kernel #5, upwind sector-cone attribution (Product 06, Compute context).

Given one observed plume or hotspot and a pinned catalog of registered facilities, the kernel says
which facilities lie upwind of the observation and how the evidence weight splits between them.
It is geometry only: it never says that a facility emitted, caused or must answer for anything.

Method (all on WGS84, EPSG:4326, deterministic, stdlib only):

1. Geodesic distance and the forward azimuth from the plume to each facility by Vincenty's inverse
   formula on the WGS84 ellipsoid (haversine fallback on the rare non-converging near-antipodal pair).
2. ``wind_from_deg`` is where the wind comes from, so a source sits upwind along that bearing. The
   angular offset is the signed difference between the facility's azimuth and ``wind_from_deg``,
   wrapped to (-180, 180], so 355 and 5 degrees are 10 degrees apart, not 350.
3. A facility is in the cone when ``|offset| <= cone_half_angle_deg`` and its distance is at most
   ``max_fetch_km``. A facility closer than ``colocated_m`` has no meaningful azimuth; it counts as
   in the cone with offset 0.
4. Raw score = ``exp(-0.5 * (offset / sigma)^2) * exp(-distance / decay_length)``, with
   ``sigma = cone_half_angle_deg * angular_sigma_frac``. Weights are raw scores normalised to sum to
   1.0 over the in-cone candidates. No candidate means an empty list, never a forced attribution.
5. Diagnostics: ``wind_direction_uncertain`` when ``wind_speed_m_s < low_wind_m_s``, the effective
   number of candidates ``1 / sum(w^2)`` and the margin between the top two weights.

The facility catalog must come from a pinned ``DatasetRelease`` (ADR-001): a release id containing
"latest" is refused, and the catalog file's SHA-256 must equal the release's pinned checksum.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from spine.catalog.models import DatasetRelease

METHOD_VER = "0.1.0"
KERNEL = "Kernel #5, upwind sector-cone attribution"

# WGS84 ellipsoid (EPSG:4326).
WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_B = WGS84_A * (1 - WGS84_F)
MEAN_RADIUS_M = 6371008.8


class AttributionInputError(ValueError):
    """The plume, the catalog or the parameters are not valid input."""


@dataclass(frozen=True)
class Plume:
    plume_id: str
    lon: float
    lat: float
    wind_from_deg: float
    wind_speed_m_s: float
    emission_rate_kg_hr: float | None = None
    observed_at_utc: str | None = None

    def validate(self) -> None:
        if not self.plume_id:
            raise AttributionInputError("plume_id is required")
        _check_lonlat(self.lon, self.lat, f"plume {self.plume_id}")
        if not (math.isfinite(self.wind_from_deg) and 0.0 <= self.wind_from_deg < 360.0):
            raise AttributionInputError(f"plume {self.plume_id}: wind_from_deg must be in [0, 360)")
        if not (math.isfinite(self.wind_speed_m_s) and self.wind_speed_m_s >= 0.0):
            raise AttributionInputError(f"plume {self.plume_id}: wind_speed_m_s must be >= 0")
        rate = self.emission_rate_kg_hr
        if rate is not None and not (math.isfinite(rate) and rate >= 0.0):
            raise AttributionInputError(f"plume {self.plume_id}: emission_rate_kg_hr must be >= 0")


@dataclass(frozen=True)
class Facility:
    facility_id: str
    lon: float
    lat: float
    sector: str
    reported_t_co2e: float | None = None


@dataclass(frozen=True)
class FacilityCatalog:
    release: DatasetRelease
    facilities: tuple[Facility, ...]
    file_sha256: str
    schema_model: str


@dataclass(frozen=True)
class ConeParams:
    cone_half_angle_deg: float = 30.0
    max_fetch_km: float = 10.0
    decay_length_km: float = 3.0
    angular_sigma_frac: float = 0.5
    low_wind_m_s: float = 1.5
    colocated_m: float = 1.0

    def validate(self) -> None:
        if not 0.0 < self.cone_half_angle_deg <= 90.0:
            raise AttributionInputError("cone_half_angle_deg must be in (0, 90]")
        if not self.max_fetch_km > 0.0:
            raise AttributionInputError("max_fetch_km must be > 0")
        if not self.decay_length_km > 0.0:
            raise AttributionInputError("decay_length_km must be > 0")
        if not 0.0 < self.angular_sigma_frac <= 1.0:
            raise AttributionInputError("angular_sigma_frac must be in (0, 1]")
        if not self.low_wind_m_s >= 0.0:
            raise AttributionInputError("low_wind_m_s must be >= 0")


@dataclass(frozen=True)
class Candidate:
    facility_id: str
    sector: str
    distance_km: float
    bearing_deg: float
    offset_deg: float
    in_cone: bool
    raw_score: float
    weight: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "facility_id": self.facility_id,
            "sector": self.sector,
            "distance_km": round(self.distance_km, 4),
            "bearing_deg": round(self.bearing_deg, 3),
            "offset_deg": round(self.offset_deg, 3),
            "in_cone": self.in_cone,
            "raw_score": round(self.raw_score, 6),
            "weight": round(self.weight, 6),
        }


@dataclass(frozen=True)
class Attribution:
    plume: Plume
    params: ConeParams
    candidates: tuple[Candidate, ...]  # in-cone only, by weight desc then facility_id
    nearest_out_of_cone: Candidate | None
    wind_direction_uncertain: bool
    effective_candidates: float
    top_margin: float

    @property
    def weights_sum(self) -> float:
        return math.fsum(c.weight for c in self.candidates)

    def as_dict(self) -> dict[str, Any]:
        n = self.nearest_out_of_cone
        return {
            "method": f"{KERNEL} {METHOD_VER}",
            "crs": "EPSG:4326",
            "candidates": [c.as_dict() for c in self.candidates],
            "nearest_out_of_cone": n.as_dict() if n else None,
            "diagnostics": {
                "wind_direction_uncertain": self.wind_direction_uncertain,
                "candidates_in_cone": len(self.candidates),
                "effective_candidates": round(self.effective_candidates, 6),
                "top_margin": round(self.top_margin, 6),
            },
        }


def _check_lonlat(lon: float, lat: float, what: str) -> None:
    finite = math.isfinite(lon) and math.isfinite(lat)
    if not (finite and -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        raise AttributionInputError(f"{what}: need WGS84 lon in [-180, 180] and lat in [-90, 90]")


def _haversine(lon1: float, lat1: float, lon2: float, lat2: float) -> tuple[float, float]:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    d = 2 * MEAN_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return d, math.degrees(math.atan2(y, x)) % 360.0


def geodesic_inverse(lon1: float, lat1: float, lon2: float, lat2: float) -> tuple[float, float]:
    """Distance in metres and forward azimuth in degrees [0, 360) from point 1 to point 2 (WGS84)."""
    if lon1 == lon2 and lat1 == lat2:
        return 0.0, 0.0
    a, b, f = WGS84_A, WGS84_B, WGS84_F
    big_l = math.radians(lon2 - lon1)
    u1 = math.atan((1 - f) * math.tan(math.radians(lat1)))
    u2 = math.atan((1 - f) * math.tan(math.radians(lat2)))
    su1, cu1, su2, cu2 = math.sin(u1), math.cos(u1), math.sin(u2), math.cos(u2)
    lam = big_l
    for _ in range(200):
        sl, cl = math.sin(lam), math.cos(lam)
        ss = math.hypot(cu2 * sl, cu1 * su2 - su1 * cu2 * cl)
        if ss == 0.0:
            return 0.0, 0.0
        cs = su1 * su2 + cu1 * cu2 * cl
        sigma = math.atan2(ss, cs)
        sa = cu1 * cu2 * sl / ss
        c2a = 1 - sa * sa
        c2sm = cs - 2 * su1 * su2 / c2a if c2a != 0.0 else 0.0
        c = f / 16 * c2a * (4 + f * (4 - 3 * c2a))
        prev = lam
        lam = big_l + (1 - c) * f * sa * (sigma + c * ss * (c2sm + c * cs * (-1 + 2 * c2sm * c2sm)))
        if abs(lam - prev) < 1e-12:
            break
    else:
        return _haversine(lon1, lat1, lon2, lat2)
    u_sq = c2a * (a * a - b * b) / (b * b)
    k1 = 1 + u_sq / 16384 * (4096 + u_sq * (-768 + u_sq * (320 - 175 * u_sq)))
    k2 = u_sq / 1024 * (256 + u_sq * (-128 + u_sq * (74 - 47 * u_sq)))
    t1 = cs * (-1 + 2 * c2sm * c2sm)
    t2 = k2 / 6 * c2sm * (-3 + 4 * ss * ss) * (-3 + 4 * c2sm * c2sm)
    ds = k2 * ss * (c2sm + k2 / 4 * (t1 - t2))
    dist = b * k1 * (sigma - ds)
    az = math.atan2(cu2 * math.sin(lam), cu1 * su2 - su1 * cu2 * math.cos(lam))
    return dist, math.degrees(az) % 360.0


def angular_offset(bearing_deg: float, wind_from_deg: float) -> float:
    """Signed smallest difference ``bearing - wind_from`` wrapped to (-180, 180]."""
    d = (bearing_deg - wind_from_deg) % 360.0
    return d - 360.0 if d > 180.0 else d


def attribute(plume: Plume, facilities: Sequence[Facility], params: ConeParams | None = None) -> Attribution:
    """Run the cone kernel for one plume. Deterministic: same inputs, same output, any order."""
    params = params or ConeParams()
    params.validate()
    plume.validate()
    seen: set[str] = set()
    for fac in facilities:
        if fac.facility_id in seen:
            raise AttributionInputError(f"duplicate facility_id {fac.facility_id!r}")
        seen.add(fac.facility_id)
        _check_lonlat(fac.lon, fac.lat, f"facility {fac.facility_id}")
    sigma = params.cone_half_angle_deg * params.angular_sigma_frac
    inside: list[Candidate] = []
    outside: list[Candidate] = []
    for fac in sorted(facilities, key=lambda x: x.facility_id):
        dist_m, bearing = geodesic_inverse(plume.lon, plume.lat, fac.lon, fac.lat)
        colocated = dist_m < params.colocated_m
        offset = 0.0 if colocated else angular_offset(bearing, plume.wind_from_deg)
        dist_km = dist_m / 1000.0
        in_cone = colocated or (abs(offset) <= params.cone_half_angle_deg and dist_km <= params.max_fetch_km)
        raw = math.exp(-0.5 * (offset / sigma) ** 2) * math.exp(-dist_km / params.decay_length_km)
        cand = Candidate(fac.facility_id, fac.sector, dist_km, bearing, offset, in_cone, raw, 0.0)
        (inside if in_cone else outside).append(cand)
    total = math.fsum(c.raw_score for c in inside)
    weighted = [replace(c, weight=c.raw_score / total if total > 0 else 1.0 / len(inside)) for c in inside]
    weighted.sort(key=lambda c: (-c.weight, c.facility_id))
    eff = 1.0 / math.fsum(c.weight**2 for c in weighted) if weighted else 0.0
    margin = (weighted[0].weight - (weighted[1].weight if len(weighted) > 1 else 0.0)) if weighted else 0.0
    nearest = min(outside, key=lambda c: (c.distance_km, c.facility_id)) if outside else None
    return Attribution(
        plume=plume,
        params=params,
        candidates=tuple(weighted),
        nearest_out_of_cone=nearest,
        wind_direction_uncertain=plume.wind_speed_m_s < params.low_wind_m_s,
        effective_candidates=eff,
        top_margin=margin,
    )


def _float(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise AttributionInputError(f"{what} must be a number")
    return float(v)


def plume_from_dict(d: Mapping[str, Any]) -> Plume:
    try:
        rate = d.get("emission_rate_kg_hr")
        p = Plume(
            plume_id=str(d["plume_id"]),
            lon=_float(d["lon"], "lon"),
            lat=_float(d["lat"], "lat"),
            wind_from_deg=_float(d["wind_from_deg"], "wind_from_deg"),
            wind_speed_m_s=_float(d["wind_speed_m_s"], "wind_speed_m_s"),
            emission_rate_kg_hr=None if rate is None else _float(rate, "emission_rate_kg_hr"),
            observed_at_utc=None if d.get("observed_at_utc") is None else str(d["observed_at_utc"]),
        )
    except KeyError as e:
        raise AttributionInputError(f"plume is missing field {e.args[0]!r}") from e
    p.validate()
    return p


def load_facility_catalog(path: str | Path, releases: Mapping[str, DatasetRelease]) -> FacilityCatalog:
    """Read a facility catalog file and check it against its pinned release (ADR-001).

    The file names its ``release_id``; the release must be in ``releases`` (a loaded catalog), must
    not be a "latest" reference (``DatasetRelease`` refuses those) and its ``sha256`` must equal the
    SHA-256 of the file's bytes.
    """
    raw = Path(path).read_bytes()
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as e:
        raise AttributionInputError(f"facility catalog is not JSON: {e.msg}") from e
    rid = str(doc.get("release_id", ""))
    if "latest" in rid.lower():
        raise AttributionInputError("facility catalog names an unpinned 'latest' release (ADR-001)")
    rel = releases.get(rid)
    if rel is None:
        raise AttributionInputError(f"facility catalog release {rid!r} is not in the release catalog")
    digest = hashlib.sha256(raw).hexdigest()
    if rel.sha256 != digest:
        raise AttributionInputError(f"facility catalog sha256 {digest} does not match release {rid}")
    facs: list[Facility] = []
    for i, row in enumerate(doc.get("facilities", [])):
        try:
            rep = row.get("reported_t_co2e")
            facs.append(
                Facility(
                    facility_id=str(row["facility_id"]),
                    lon=_float(row["longitude"], "longitude"),
                    lat=_float(row["latitude"], "latitude"),
                    sector=str(row["sector"]),
                    reported_t_co2e=None if rep is None else _float(rep, "reported_t_co2e"),
                )
            )
        except KeyError as e:
            raise AttributionInputError(f"facility row {i} is missing field {e.args[0]!r}") from e
        _check_lonlat(facs[-1].lon, facs[-1].lat, f"facility {facs[-1].facility_id}")
    if not facs:
        raise AttributionInputError("facility catalog has no facilities")
    return FacilityCatalog(rel, tuple(facs), digest, str(doc.get("schema_model", "")))
