"""CAL FIRE DINS structure records for Product 03 (Spatial Identity context), G-204 kit section 1.

Row rules, in order: incident filter, count gate, de-duplication, coordinates, structure scope,
labels, YEARBUILT sentinels, address-mismatch metric (quality only), differential-missingness gate
and the feature ban lists. Spatial joins use DINS latitude/longitude, never APN or SITEADDRESS
(G-101 Trap 2). Field value lists marked [U] are checked when the real CSV is first opened.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

DAMAGE_DESTROYED = "Destroyed (>50%)"
DAMAGE_NONE = "No Damage"
DAMAGE_PARTIAL = ("Major (25-50%)", "Minor (10-25%)", "Affected (>0-10%)")
DAMAGE_DROP = ("Inaccessible",)
ORDINAL = {
    DAMAGE_NONE: 0,
    "Affected (>0-10%)": 1,
    "Minor (10-25%)": 2,
    "Major (25-50%)": 3,
    DAMAGE_DESTROYED: 4,
}

PLACEHOLDER_YEARS = frozenset({0, 1900})
MIN_YEAR, MAX_YEAR = 1800, 2021  # nothing built after the later fire can be in either fire's record
MISSING_TOKENS = frozenset({"", "unknown", "none", "null", "n/a", "na", "-", "0"})
MAX_MISSINGNESS_GAP = 0.05  # 5 points (G-103 Trap 3)

# Construction attributes the missingness gate checks (Camp only); frozen with the model.
CONSTRUCTION_ATTRIBUTES = (
    "ROOFCONSTRUCTION",
    "EAVES",
    "VENTSCREEN",
    "EXTERIORSIDING",
    "WINDOWPANE",
    "DECKPORCHONGRADE",
    "DECKPORCHELEVATED",
    "PATIOCOVERCARPORT",
    "FENCEATTACHEDTOSTRUCTURE",
    "PROPANETANKDISTANCE",
    "UTILITYMISCSTRUCTUREDISTANCE",
)

# Never features in either track (ADR-005 P1 + identifiers).
PII_OR_ID_FIELDS = frozenset(
    {
        "APN",
        "SITEADDRESS",
        "OWNER",
        "TAXPAYER",
        "OCCUPANT",
        "STREETNUMBER",
        "STREETNAME",
        "GLOBALID",
        "OBJECTID",
    }
)
# Recorded after, or because of, the fire: label leaks or mediators for Track A (ex-ante).
POST_FIRE_FIELDS = frozenset(
    {"DAMAGE", "DEFENSIVEACTIONS", "INSPECTIONDATE", "EMB_COS_DELTA", "NDVI_DELTA", "EMB_POST"}
)

# Director call 5 [D, open]: residential STRUCTURECATEGORY rows (primary) or all structures. The exact
# value list is [U] until the real CSV is open; these are the values the synthetic fixtures use.
StructureScope = Literal["residential", "all"]
RESIDENTIAL_CATEGORIES = frozenset({"Single Residence", "Multiple Residence", "Mixed Commercial/Residential"})


@dataclass(frozen=True)
class CountGate:
    """Expected record counts per fire. ``None`` = not pinned yet; record it on first download."""

    fire: str
    incident_name: str
    records: int
    destroyed: int | None
    no_damage: int


# [V via G-101]. Dixie's Destroyed count and incident number are [U].
COUNT_GATES = {
    "camp": CountGate("camp", "Camp", 23624, 18804, 4066),
    "dixie": CountGate("dixie", "Dixie", 3841, None, 2426),
}


class CountGateError(ValueError):
    pass


def check_counts(fire: str, damage: Sequence[str]) -> None:
    """Fail the pipeline if any pinned count differs: a re-edited layer must not slip through."""
    g = COUNT_GATES[fire]
    got = (len(damage), sum(d == DAMAGE_DESTROYED for d in damage), sum(d == DAMAGE_NONE for d in damage))
    want = (g.records, g.destroyed, g.no_damage)
    for name, w, v in zip(("records", "destroyed", "no_damage"), want, got, strict=True):
        if w is not None and w != v:
            raise CountGateError(f"{fire}: {name} {v} != pinned {w}")


def label_binary(damage: str) -> int | None:
    """1 Destroyed, 0 No Damage, None for partial (secondary ordinal model) and Inaccessible."""
    if damage == DAMAGE_DESTROYED:
        return 1
    if damage == DAMAGE_NONE:
        return 0
    if damage in DAMAGE_PARTIAL or damage in DAMAGE_DROP:
        return None
    raise ValueError(f"unknown DAMAGE value: {damage!r}")


def label_ordinal(damage: str) -> int | None:
    return ORDINAL.get(damage)


def clean_year_built(v: object) -> tuple[int | None, int]:
    """YEARBUILT is parcel-derived and 1900 is a placeholder. Returns (value or None, missing flag)."""
    if v is None:
        return None, 1
    try:
        iv = int(str(v))
    except ValueError:
        return None, 1
    if iv in PLACEHOLDER_YEARS or iv < MIN_YEAR or iv > MAX_YEAR:
        return None, 1
    return iv, 0


def is_missing(v: object) -> bool:
    return v is None or str(v).strip().lower() in MISSING_TOKENS


@dataclass(frozen=True)
class MissingnessGap:
    destroyed: float
    no_damage: float

    @property
    def gap(self) -> float:
        return abs(self.destroyed - self.no_damage)


def differential_missingness(values: Sequence[object], y: npt.ArrayLike) -> MissingnessGap:
    """Unknown/blank share among Destroyed vs No Damage. A big gap means 'Unknown' predicts the
    label (an inspector cannot see the vents of a burned house)."""
    ya = np.asarray(y)
    miss = np.array([is_missing(v) for v in values])
    return MissingnessGap(float(miss[ya == 1].mean()), float(miss[ya == 0].mean()))


def missingness_gate(
    columns: Mapping[str, Sequence[object]], y: npt.ArrayLike, max_gap: float = MAX_MISSINGNESS_GAP
) -> tuple[list[str], dict[str, MissingnessGap]]:
    """Run on Camp only. Returns (allowed attributes, excluded attribute -> gap)."""
    allowed: list[str] = []
    excluded: dict[str, MissingnessGap] = {}
    for name, vals in columns.items():
        g = differential_missingness(vals, y)
        if g.gap > max_gap:
            excluded[name] = g
        else:
            allowed.append(name)
    return sorted(allowed), excluded


_SUFFIX = {
    "STREET": "ST", "ROAD": "RD", "DRIVE": "DR", "LANE": "LN", "COURT": "CT", "AVENUE": "AVE", "AV": "AVE",
    "HIGHWAY": "HWY", "CIRCLE": "CIR", "PLACE": "PL", "BOULEVARD": "BLVD", "TRAIL": "TRL", "PARKWAY": "PKWY",
    "TERRACE": "TER",
}  # fmt: skip


def normalize_address(a: str | None) -> str:
    if not a:
        return ""
    t = re.sub(r"[^A-Z0-9 ]", " ", a.upper()).split(" CA ")[0]
    return " ".join(_SUFFIX.get(w, w) for w in t.split())


def address_key(a: str | None) -> tuple[str, str]:
    toks = normalize_address(a).split()
    num = next((w for w in toks if w.isdigit()), "")
    rest = [w for w in toks if not w.isdigit()]
    return num, (rest[0] if rest else "")


def address_mismatch_share(site: Sequence[str | None], parcel: Sequence[str | None]) -> float:
    """Share of rows where both addresses exist and disagree on (house number, first street word).
    A data-quality metric only; addresses never become features or join keys."""
    pairs = [(address_key(s), address_key(p)) for s, p in zip(site, parcel, strict=True) if s and p]
    if not pairs:
        return float("nan")
    return sum(1 for a, b in pairs if a != b) / len(pairs)


def forbidden_features(feature_names: Iterable[str], track: Literal["A", "B"]) -> list[str]:
    """Features that break the protocol: identifiers/PII in either track, post-fire fields in Track A."""
    bad = []
    for f in feature_names:
        u = f.upper()
        if u in PII_OR_ID_FIELDS or (track == "A" and u in POST_FIRE_FIELDS):
            bad.append(f)
    return bad


def assert_disjoint(train_ids: Iterable[str], test_ids: Iterable[str]) -> None:
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise AssertionError(f"{len(overlap)} ids are in both train and test")


def in_scope(categories: Sequence[str], scope: StructureScope) -> npt.NDArray[np.bool_]:
    if scope == "all":
        return np.ones(len(categories), dtype=bool)
    return np.array([c in RESIDENTIAL_CATEGORIES for c in categories], dtype=bool)
