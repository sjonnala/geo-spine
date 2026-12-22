"""Curate the real CDSS Community Care Licensing files into `curated.facility` (ADR-002).

The real files have 17 columns and no coordinates (see data/config/p01_real_build.yaml). Rows are
renamed through the column-alias config first, so names, licensees, administrators and phones are
never read past that step (ADR-005 P1). Each kept facility is then placed by a locator:

* centers: the pinned Census Geocoder batch point, else TIGER address-range interpolation (both
  precision ``street``), else the ZCTA internal point
  of their ZIP as a labelled interim (``zip_centroid``, reason ``address_unmatched``);
* family child care homes: the address is withheld by law, so always the ZCTA point;
* no usable ZIP either: ``suppressed`` (kept in the table, never routed or counted).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import h3

from spine.catalog.models import Provenance
from spine.identity.models import Facility

StreetLocator = Callable[[str, str], tuple[float, float, str] | None]  # (lat, lon, match pass)


@dataclass(frozen=True)
class CdssConfig:
    columns: Mapping[str, str]  # canonical -> raw
    kinds: Mapping[str, str]  # raw facility_type -> kind
    excluded_types: frozenset[str]
    county_name: str
    status_kept: str = "LICENSED"
    h3_res: int = 8

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> CdssConfig:
        region = cfg["region"]
        return cls(
            columns=dict(cfg["cdss_columns"]),
            kinds=dict(cfg["cdss_kind"]),
            excluded_types=frozenset(cfg["cdss_excluded_types"]),
            county_name=str(region["cdss_county_name"]),
            status_kept=str(cfg.get("cdss_status_kept", "LICENSED")),
            h3_res=int(region["h3_res"]),
        )


@dataclass(frozen=True)
class Placed:
    facility: Facility
    lat: float | None
    lon: float | None
    reason: str  # address_matched_<pass> | address_unmatched | address_withheld | no_zip


@dataclass
class CurationStats:
    rows_in_county: int = 0
    kept: int = 0
    by_status: Counter[str] = field(default_factory=Counter)
    excluded_by_type: Counter[str] = field(default_factory=Counter)
    unknown_types: Counter[str] = field(default_factory=Counter)
    reasons: Counter[str] = field(default_factory=Counter)


def alias_rows(rows: Iterable[Mapping[str, str]], columns: Mapping[str, str]) -> list[dict[str, str]]:
    """Rename raw columns to canonical names, dropping every column the config does not list."""
    out: list[dict[str, str]] = []
    for r in rows:
        missing = [raw for raw in columns.values() if raw not in r]
        if missing:
            raise KeyError(f"CDSS row is missing configured columns {missing}")
        out.append({canon: (r[raw] or "").strip() for canon, raw in columns.items()})
    return out


def curate_real_cdss(
    raw_rows: Iterable[Mapping[str, str]],
    cfg: CdssConfig,
    prov: Provenance,
    street: StreetLocator,
    zips: Mapping[str, tuple[float, float]],
    stats: CurationStats | None = None,
    census: Mapping[str, tuple[float, float]] | None = None,
) -> list[Placed]:
    """Place licensed 0-5 facilities. For a center, a pinned Census Geocoder point (``census``,
    by facility id) wins, then the TIGER address-range ``street`` locator, then the ZIP point."""
    st = stats if stats is not None else CurationStats()
    out: list[Placed] = []
    for r in alias_rows(raw_rows, cfg.columns):
        if r["county"].upper() != cfg.county_name:
            continue
        st.rows_in_county += 1
        status = r["status"].upper()
        st.by_status[status] += 1
        if status != cfg.status_kept:
            continue
        ftype = r["facility_type"].upper()
        if ftype in cfg.excluded_types:
            st.excluded_by_type[ftype] += 1
            continue
        kind = cfg.kinds.get(ftype)
        if kind is None:
            st.unknown_types[ftype] += 1
            kind = "other"
        z = r["zip"][:5]
        lat: float | None
        lon: float | None
        if kind == "family_childcare_home":
            hit, reason = None, "address_withheld"
        else:
            pinned = (census or {}).get(r["facility_id"])
            hit = (*pinned, "census_geocoder") if pinned else street(r["address"], z)
            reason = f"address_matched_{hit[2]}" if hit else "address_unmatched"
        if hit is not None:
            lat, lon, precision = hit[0], hit[1], "street"
        elif z in zips:
            (lat, lon), precision = zips[z], "zip_centroid"
        else:
            lat, lon, precision, reason = None, None, "suppressed", "no_zip"
        # A suppressed row keeps a cell only for its ZIP-less record; it is never routed or counted.
        cell = h3.latlng_to_cell(lat, lon, cfg.h3_res) if lat is not None and lon is not None else None
        fac = Facility(
            facility_id=r["facility_id"],
            kind=kind,
            licensed_capacity=int(r["capacity"]) if r["capacity"].isdigit() else None,
            status=status,
            h3_r8=cell or _NULL_CELL,
            location_precision=precision,
            prov=prov,
        )
        st.kept += 1
        st.reasons[reason] += 1
        out.append(Placed(fac, lat, lon, reason))
    out.sort(key=lambda p: p.facility.facility_id)
    return out


# Placeholder res-8 cell (null island) so a suppressed row still validates; it is never used.
_NULL_CELL = h3.latlng_to_cell(0.0, 0.0, 8)
