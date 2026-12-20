"""Product 03 curated fire table and its cleaning (Decision context), G-204 kit sections 1 and 2.

``FireTable`` is one fire's DINS structure rows joined to AlphaEarth pixels at each DINS point:
int8 64-D vectors for the pre-fire and post-fire years, exactly as the COGs store them.
``prepare`` applies the row rules in order and returns the modelling rows (Destroyed / No Damage).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from spine.compute import embedding_delta as ed
from spine.compute.survival_eval import F64
from spine.decision.p03_config import P03Config
from spine.identity import dins

Obj = npt.NDArray[np.object_]
Str = npt.NDArray[np.str_]


@dataclass(frozen=True)
class AttributeCoding:
    """How one DINS construction attribute becomes a 0/1 hardening feature. Value lists are [U]
    until the real CSV is open; the synthetic fixtures use exactly these strings."""

    attribute: str
    feature: str
    hardened_values: frozenset[str]


ATTRIBUTE_CODINGS: tuple[AttributeCoding, ...] = (
    AttributeCoding(
        "ROOFCONSTRUCTION", "roof_ignition_resistant", frozenset({"Asphalt", "Tile", "Metal", "Concrete"})
    ),
    AttributeCoding("EAVES", "eaves_enclosed", frozenset({"Enclosed"})),
    AttributeCoding("VENTSCREEN", "vent_fine_mesh", frozenset({'Mesh Screen <= 1/8"'})),
    AttributeCoding("WINDOWPANE", "window_multi_pane", frozenset({"Multi Pane"})),
    AttributeCoding(
        "FENCEATTACHEDTOSTRUCTURE", "fence_noncombustible", frozenset({"No Fence", "Non Combustible"})
    ),
    AttributeCoding("PROPANETANKDISTANCE", "propane_over_30ft", frozenset({">30'", "No Propane Tank"})),
)
CODING_BY_ATTR = {c.attribute: c for c in ATTRIBUTE_CODINGS}


@dataclass(frozen=True)
class FireTable:
    fire: str
    ids: Str
    damage: Obj
    category: Obj
    block7: Str
    cell8: Str
    year_raw: Obj
    slope_deg: F64
    q_pre: npt.NDArray[np.int8]
    q_post: npt.NDArray[np.int8]
    ndvi_delta: F64
    attrs: Mapping[str, Obj]
    site_address: tuple[str | None, ...]
    parcel_address: tuple[str | None, ...]

    def __len__(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class Prepared:
    """Modelling rows of one fire after the row rules, plus the cleaning report."""

    fire: str
    ids: Str
    y: npt.NDArray[np.int64]
    block7: Str
    cell8: Str
    year: F64  # NaN where missing
    year_missing: F64
    slope_deg: F64
    emb_pre: F64
    emb_post: F64
    emb_cos_delta: F64
    ndvi_delta: F64
    attrs: Mapping[str, Obj]
    report: Mapping[str, float] = field(default_factory=dict)

    def strata(self, year_fill: float) -> list[str]:
        """Res-7 block x building-code era: the confounding strata for the flywheel."""
        yr = np.where(np.isnan(self.year), year_fill, self.year)
        return [f"{b}|{'post2008' if v >= 2008 else 'pre2008'}" for b, v in zip(self.block7, yr, strict=True)]


def prepare(t: FireTable, cfg: P03Config) -> Prepared:
    dins.check_counts(t.fire, list(t.damage))
    labels = [dins.label_binary(str(d)) for d in t.damage]
    scope = dins.in_scope(list(t.category), cfg.structure_scope)
    keep = np.array([lab is not None for lab in labels]) & scope
    yb = [dins.clean_year_built(v) for v in t.year_raw]
    year = np.array([np.nan if v is None else float(v) for v, _ in yb])
    ymiss = np.array([float(m) for _, m in yb])
    pre = ed.dequantize(t.q_pre[keep])
    post = ed.dequantize(t.q_post[keep])
    n = len(t)
    raw_years = [v for v in t.year_raw if v is not None]
    report = {
        "records": float(n),
        "in_scope": float(scope.sum()),
        "rows_model": float(keep.sum()),
        "partial_kept_for_ordinal": float(np.isin(t.damage, list(dins.DAMAGE_PARTIAL)).sum()),
        "inaccessible_dropped": float((t.damage == dins.DAMAGE_DROP[0]).sum()),
        "inaccessible_share": float((t.damage == dins.DAMAGE_DROP[0]).mean()),
        "placeholder_year_share": float(np.mean([int(str(v)) in dins.PLACEHOLDER_YEARS for v in raw_years])),
        "address_mismatch_share": dins.address_mismatch_share(t.site_address, t.parcel_address),
    }
    y = np.array([lab for lab, k in zip(labels, keep, strict=True) if k], dtype=np.int64)
    report["destroyed_share"] = float(y.mean())
    return Prepared(
        fire=t.fire,
        ids=t.ids[keep],
        y=y,
        block7=t.block7[keep],
        cell8=t.cell8[keep],
        year=year[keep],
        year_missing=ymiss[keep],
        slope_deg=t.slope_deg[keep],
        emb_pre=pre,
        emb_post=post,
        emb_cos_delta=ed.cosine_delta(pre, post),
        ndvi_delta=t.ndvi_delta[keep],
        attrs={k: v[keep] for k, v in t.attrs.items()},
        report=report,
    )


def hardened(p: Prepared, attribute: str) -> tuple[F64, F64]:
    """(hardened 0/1, missing 0/1) for one construction attribute."""
    c = CODING_BY_ATTR[attribute]
    vals = p.attrs[attribute]
    miss = np.array([dins.is_missing(v) for v in vals], dtype=np.float64)
    hard = np.array([str(v) in c.hardened_values for v in vals], dtype=np.float64)
    return hard, miss


def track_a_matrix(p: Prepared, allowed: list[str], year_fill: float) -> tuple[F64, list[str]]:
    """Ex-ante features only: slope, cleaned year built + indicator, a 2008-code flag, the gated
    construction attributes (+ missing indicators) and the pre-fire 64-D vector."""
    year = np.where(np.isnan(p.year), year_fill, p.year)
    cols: list[F64] = [p.slope_deg, year, p.year_missing, (year >= 2008).astype(np.float64)]
    names = ["slope_deg", "year_built", "year_missing", "newer_code_2008"]
    for c in ATTRIBUTE_CODINGS:
        if c.attribute in allowed and c.attribute in p.attrs:
            hard, miss = hardened(p, c.attribute)
            cols += [hard, miss]
            names += [c.feature, f"{c.feature}_missing"]
    x = np.column_stack([*cols, p.emb_pre])
    names += [f"A{i:02d}" for i in range(ed.DIMS)]
    return x, names


TRACK_B_FEATURES = ("emb_cos_delta", "ndvi_delta", "newer_code_2008", "eaves_enclosed")


def track_b_matrix(p: Prepared, year_fill: float) -> F64:
    """Ex-post detection features: cosine delta, NDVI delta and two hardening controls."""
    year = np.where(np.isnan(p.year), year_fill, p.year)
    eaves = hardened(p, "EAVES")[0] if "EAVES" in p.attrs else np.zeros(len(p.y))
    return np.column_stack([p.emb_cos_delta, p.ndvi_delta, (year >= 2008).astype(np.float64), eaves])
