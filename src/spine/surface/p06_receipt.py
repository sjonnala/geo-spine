"""Product 06 canonical JSON audit receipt (Surface context).

One receipt per batch of plume observations. It carries the schema version, a UTC timestamp, the
attribution ``config_hash`` and calibration status, the pinned facility catalog release with the
catalog file's SHA-256, and for each plume: the Kernel #5 cone attribution, the evidence level with
reasons and facts, the templated memo and its grounding result. Then provenance and the
disclaimers. ``receipt_sha256`` is the SHA-256 of the canonical JSON of everything else (the same
``canonical`` and ``receipt_hash`` as Product 05), so the same inputs and timestamp always give the
same hash.

No serialised receipt may contain a legal-verdict term (``FORBIDDEN_TERMS``, case-insensitive and
bounded by non-letters, with plural and "non" forms listed); tests scan every receipt.

Release: an unreadable or invalid plume file gives ``REJECTED_INPUT`` with no plumes; if any memo
fails ``ground_memo`` the failing memo text is withheld and the release is ``BLOCKED_GROUNDING``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal

from spine.compute import p06_attribution as k5
from spine.compute.p06_attribution import AttributionInputError, FacilityCatalog, Plume, plume_from_dict
from spine.decision.p06_config import P06Config
from spine.decision.p06_triage import P06_CONSTANTS, STATUSES, build_memo, ground, triage_plume
from spine.surface.p05_receipt import _utc, canonical, receipt_hash

SCHEMA_VERSION = "p06-audit-receipt/1.0"
FORBIDDEN_TERMS = (
    "violation",
    "violations",
    "liable",
    "liability",
    "liabilities",
    "compliant",
    "noncompliant",
    "compliance",
    "noncompliance",
)
DataMode = Literal["synthetic", "real"]

DISCLAIMERS = (
    "Evidence pack for human review only. It reports where registered facilities sit relative to an "
    "observed plume and the wind; it does not find that any facility emitted, caused or must answer "
    "for anything, and it is not an enforcement or regulatory determination.",
    "Evidence levels high_likelihood, ambiguous_multi_source, unattributed and low_wind_unreliable "
    "describe the geometry of the evidence, not the conduct of any operator.",
    "The cone uses one wind vector at the observation point; real plumes meander, and terrain, "
    "stacked releases and unregistered sources can all mislead it.",
    "Below the low-wind threshold the wind direction is not trusted and no candidate is preferred.",
    "Only facilities in the pinned catalog release can appear; an unregistered source is never named.",
)
SYNTHETIC_NOTE = "Synthetic inputs: these results check the pipeline, not real plumes or facilities."


def parse_plumes(raw: bytes) -> tuple[list[Plume], list[str], str | None]:
    """Plumes, errors and the declared data_mode from a plume file. Any error rejects the batch."""
    try:
        doc = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        return [], [f"plume file is not JSON: {e}"], None
    if not isinstance(doc, dict):
        return [], ["plume file must be a JSON object"], None
    mode = doc.get("data_mode")
    errors: list[str] = []
    if mode not in ("synthetic", "real"):
        errors.append("data_mode must be 'synthetic' or 'real'")
    rows = doc.get("plumes")
    if not isinstance(rows, list) or not rows:
        return [], [*errors, "plumes must be a non-empty list"], mode if isinstance(mode, str) else None
    plumes: list[Plume] = []
    seen: set[str] = set()
    for i, row in enumerate(rows):
        try:
            if not isinstance(row, dict):
                raise AttributionInputError("plume must be an object")
            p = plume_from_dict(row)
        except AttributionInputError as e:
            errors.append(f"plume {i}: {e}")
            continue
        if p.plume_id in seen:
            errors.append(f"plume {i}: duplicate plume_id {p.plume_id!r}")
        seen.add(p.plume_id)
        plumes.append(p)
    return plumes, errors, mode if isinstance(mode, str) else None


def provenance(catalog: FacilityCatalog, mode: str | None) -> list[dict[str, Any]]:
    rel = catalog.release
    return [
        {
            "dataset": "Registered facility catalog",
            "release_id": rel.release_id,
            "source_id": rel.source_id,
            "vintage": rel.vintage,
            "sha256": rel.sha256,
            "license_spdx": rel.license_spdx,
            "license_class": rel.license_class.value,
            "schema_model": catalog.schema_model,
            "role": "candidate facility locations for the upwind cone",
        },
        {
            "dataset": "Plume or hotspot observations with wind",
            "role": "observation point, wind direction and speed; emission rate is reported, not weighted",
            "data_mode": mode,
        },
        {
            "dataset": "Schema models (not data used here)",
            "role": "field shapes the fixture follows: EPA GHGRP facility table, Climate TRACE assets, "
            "Carbon Mapper plume list",
            "note": "licence terms of the real sources are not asserted here; verify before reuse",
        },
    ]


def _catalog_block(catalog: FacilityCatalog) -> dict[str, Any]:
    return {
        "release_id": catalog.release.release_id,
        "file_sha256": catalog.file_sha256,
        "facility_count": len(catalog.facilities),
        "schema_model": catalog.schema_model,
    }


def build_receipt(
    raw: bytes,
    catalog: FacilityCatalog,
    cfg: P06Config,
    *,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    plumes, errors, mode = parse_plumes(raw)
    if catalog.release.release_id != cfg.facility_release_id:
        errors.append(
            f"config was registered against catalog release {cfg.facility_release_id}, "
            f"not {catalog.release.release_id}"
        )
    rows: list[dict[str, Any]] = []
    blocked = False
    if not errors:
        for p in plumes:
            att = k5.attribute(p, catalog.facilities, cfg.cone())
            tri = triage_plume(att, cfg)
            memo = build_memo(att, tri)
            g = ground(memo, att, tri)
            blocked = blocked or not g.passed
            rows.append(
                {
                    "plume_id": p.plume_id,
                    "observed_at_utc": p.observed_at_utc,
                    "location": {"lon": p.lon, "lat": p.lat},
                    "wind": {"from_deg": p.wind_from_deg, "speed_m_s": p.wind_speed_m_s},
                    "emission_rate_kg_hr": p.emission_rate_kg_hr,
                    "attribution": att.as_dict(),
                    "triage": tri.as_dict(),
                    "memo": {"text": memo if g.passed else None, "grounding": g.as_dict()},
                }
            )
    if errors:
        release = "REJECTED_INPUT"
    elif blocked:
        release = "BLOCKED_GROUNDING"
    else:
        release = "RELEASED"
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": _utc(generated_at),
        "data_mode": mode,
        "config_hash": cfg.config_hash,
        "calibration_status": cfg.calibration_status,
        "thresholds": cfg.thresholds(),
        "constants_sha256": hashlib.sha256(canonical(P06_CONSTANTS).encode("utf-8")).hexdigest(),
        "kernel": {"name": k5.KERNEL, "method_ver": k5.METHOD_VER, "crs": "EPSG:4326"},
        "facility_catalog": _catalog_block(catalog),
        "submission": {
            "input_sha256": hashlib.sha256(raw).hexdigest(),
            "plume_count": len(rows),
            "errors": errors,
        },
        "summary": {s: sum(1 for r in rows if r["triage"]["status"] == s) for s in STATUSES},
        "plumes": rows,
        "provenance": provenance(catalog, mode),
        "disclaimers": [*DISCLAIMERS, *([SYNTHETIC_NOTE] if mode != "real" else [])],
        "release_status": release,
    }
    receipt["receipt_sha256"] = receipt_hash(receipt)
    return receipt


def forbidden_hits(text: str, terms: Sequence[str] = FORBIDDEN_TERMS) -> list[str]:
    """Legal-verdict terms in ``text``: case-insensitive, bounded by non-letters, so "non-compliant",
    "Violations" and "liable," are caught while "unreliable" and "low_wind_unreliable" are not."""
    return [t for t in terms if re.search(rf"(?<![a-z]){re.escape(t)}(?![a-z])", text, re.I)]
