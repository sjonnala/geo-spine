"""Deterministic, offline geocoding for CDSS facilities (no web geocoder, no network at build time).

Two locators, both built from pinned Census files:

* ``AddressRangeIndex``: TIGER/Line ADDRFEAT address ranges. A street address is matched on its
  normalized street name, ZIP and house-number range (with parity), then placed by linear
  interpolation along the matched segment. Precision ``street``: the point lies on the street
  centreline at the interpolated position, not on the building.
* ``zip_centroids``: Census Gazetteer ZCTA internal points. A ZCTA approximates a USPS ZIP; it is
  not the same thing. Precision ``zip_centroid``. Product 01 abstains where such seats dominate.

Ties break on the lowest TIGER line id, so the same inputs always give the same point.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# USPS Publication 28 street suffix and directional abbreviations (the subset seen in CDSS).
SUFFIX = {
    "ALLEY": "ALY",
    "AVENUE": "AVE",
    "AV": "AVE",
    "BOULEVARD": "BLVD",
    "CIRCLE": "CIR",
    "COURT": "CT",
    "DRIVE": "DR",
    "EXPRESSWAY": "EXPY",
    "HIGHWAY": "HWY",
    "LANE": "LN",
    "LOOP": "LOOP",
    "PARKWAY": "PKWY",
    "PLACE": "PL",
    "PLAZA": "PLZ",
    "ROAD": "RD",
    "SQUARE": "SQ",
    "STREET": "ST",
    "TERRACE": "TER",
    "TRAIL": "TRL",
    "WAY": "WAY",
}
DIRECTION = {"NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W"}
ORDINAL = {
    "FIRST": "1ST",
    "SECOND": "2ND",
    "THIRD": "3RD",
    "FOURTH": "4TH",
    "FIFTH": "5TH",
    "SIXTH": "6TH",
    "SEVENTH": "7TH",
    "EIGHTH": "8TH",
    "NINTH": "9TH",
    "TENTH": "10TH",
}
# Everything after one of these tokens is a unit or building designator, not the street.
UNIT_TOKENS = frozenset({"BUILDING", "BLDG", "SUITE", "STE", "UNIT", "APT", "ROOM", "RM", "#", "SPACE", "SP"})
_HOUSE = re.compile(r"^(\d+)(?:-?[A-Z])?(?:-\d+[A-Z]?)?$")


def normalize_street(text: str) -> str:
    """Upper-case, strip punctuation, abbreviate suffixes, directionals and spelled ordinals."""
    t = re.sub(r"[.,]", " ", text.upper()).replace("-", " ").replace("#", " # ")
    out: list[str] = []
    for tok in t.split():
        if tok in UNIT_TOKENS:
            break
        out.append(SUFFIX.get(tok) or DIRECTION.get(tok) or ORDINAL.get(tok) or tok)
    return " ".join(out)


def split_address(address: str) -> tuple[int, str] | None:
    """Return (house number, normalized street) or None when there is no leading house number."""
    parts = address.strip().upper().split(maxsplit=1)
    if len(parts) != 2:
        return None
    m = _HOUSE.match(parts[0])
    if not m:
        return None
    street = normalize_street(parts[1])
    return (int(m.group(1)), street) if street else None


def _drop_suffix(street: str) -> str:
    toks = street.split()
    return " ".join(toks[:-1]) if len(toks) > 1 and toks[-1] in set(SUFFIX.values()) else street


def _num(s: str) -> int | None:
    return int(s) if s.isdigit() else None


@dataclass(frozen=True)
class Side:
    lo: int
    hi: int
    from_hn: int
    to_hn: int
    parity: str  # O, E, B (both) or "" (unknown)
    zip: str

    def covers(self, hn: int) -> bool:
        if not self.lo <= hn <= self.hi:
            return False
        return not ((self.parity == "O" and hn % 2 == 0) or (self.parity == "E" and hn % 2 == 1))


@dataclass(frozen=True)
class Segment:
    tlid: int
    street: str
    sides: tuple[Side, ...]
    line: tuple[tuple[float, float], ...]  # (lon, lat)


def interpolate(line: tuple[tuple[float, float], ...], frac: float) -> tuple[float, float]:
    """Point at ``frac`` (0..1) of the polyline length, local equirectangular metric. Returns (lat, lon)."""
    if len(line) == 1:
        return line[0][1], line[0][0]
    k = math.cos(math.radians(line[0][1]))
    lens = [math.hypot((b[0] - a[0]) * k, b[1] - a[1]) for a, b in zip(line, line[1:], strict=False)]
    target = max(0.0, min(1.0, frac)) * sum(lens)
    for (a, b), seg in zip(zip(line, line[1:], strict=False), lens, strict=True):
        if target <= seg:
            f = target / seg if seg else 0.0
            return a[1] + f * (b[1] - a[1]), a[0] + f * (b[0] - a[0])
        target -= seg
    return line[-1][1], line[-1][0]


class AddressRangeIndex:
    """Street-name index over TIGER ADDRFEAT segments."""

    def __init__(self, segments: Iterable[Segment]) -> None:
        self._by_street: dict[str, list[Segment]] = {}
        for s in segments:
            for key in {s.street, _drop_suffix(s.street)}:
                self._by_street.setdefault(key, []).append(s)
        for lst in self._by_street.values():
            lst.sort(key=lambda s: s.tlid)

    @classmethod
    def from_addrfeat(
        cls, records: Iterable[tuple[Mapping[str, str], list[list[tuple[float, float]]]]]
    ) -> AddressRangeIndex:
        segs: list[Segment] = []
        for row, parts in records:
            if not parts or not row.get("FULLNAME"):
                continue
            sides: list[Side] = []
            for pre in ("L", "R"):
                f, t = _num(row.get(f"{pre}FROMHN", "")), _num(row.get(f"{pre}TOHN", ""))
                if f is None or t is None:
                    continue
                sides.append(
                    Side(min(f, t), max(f, t), f, t, row.get(f"PARITY{pre}", ""), row.get(f"ZIP{pre}", ""))
                )
            if sides:
                line = tuple(p for part in parts for p in part)
                segs.append(Segment(int(row["TLID"]), normalize_street(row["FULLNAME"]), tuple(sides), line))
        return cls(segs)

    def _keys(self, street: str) -> list[str]:
        """Name variants to try, most specific first: as given, without suffix, without a leading
        one-letter house suffix ("A ROSWELL DR"), then trailing unit junk trimmed ("RD T 1")."""
        toks = street.split()
        if len(toks) > 1 and len(toks[0]) == 1 and toks[0] not in DIRECTION.values():
            toks = toks[1:]
        keys = [street, _drop_suffix(street), " ".join(toks), _drop_suffix(" ".join(toks))]
        keys += [" ".join(toks[:k]) for k in range(len(toks) - 1, 1, -1)]
        return [k for k in dict.fromkeys(keys) if k in self._by_street]

    def locate(self, address: str, zip_code: str) -> tuple[float, float, str] | None:
        """(lat, lon, pass) on the matched segment, or None.

        Passes, strictest first: ``zip`` (ZIP and parity agree), ``zip_any_parity`` (the house
        number sits on the other side's range of the right block), then ``name_only`` and
        ``name_only_any_parity``, which ignore the ZIP but are accepted only when every
        candidate point lies within ``CLUSTER_KM`` of the first (one street, not two namesakes)."""
        parsed = split_address(address)
        if parsed is None:
            return None
        hn, street = parsed
        keys = self._keys(street)
        passes: tuple[tuple[str, bool, bool], ...] = (
            ("zip", True, True),
            ("zip_any_parity", True, False),
            ("name_only", False, True),
            ("name_only_any_parity", False, False),
        )
        for name, need_zip, need_parity in passes:
            hits: list[tuple[float, float]] = []
            for key in keys:
                for seg in self._by_street[key]:
                    for side in seg.sides:
                        if need_zip and side.zip != zip_code:
                            continue
                        if not (side.covers(hn) if need_parity else side.lo <= hn <= side.hi):
                            continue
                        span = side.to_hn - side.from_hn
                        hits.append(interpolate(seg.line, (hn - side.from_hn) / span if span else 0.5))
                if hits and need_zip:
                    return hits[0][0], hits[0][1], name
                if hits:
                    break
            if hits and _spread_km(hits) <= CLUSTER_KM:
                return hits[0][0], hits[0][1], name
        return None


CLUSTER_KM = 1.0


def _spread_km(points: list[tuple[float, float]]) -> float:
    lat0, lon0 = points[0]
    k = math.cos(math.radians(lat0))
    return max(111.2 * math.hypot(lat - lat0, (lon - lon0) * k) for lat, lon in points)


def zip_centroids(gazetteer_rows: Iterable[Mapping[str, str]]) -> dict[str, tuple[float, float]]:
    """ZCTA GEOID -> (lat, lon) internal point from the Census Gazetteer."""
    return {r["GEOID"]: (float(r["INTPTLAT"]), float(r["INTPTLONG"])) for r in gazetteer_rows}
