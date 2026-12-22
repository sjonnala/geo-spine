"""Product 05 grounded memo and deterministic audit receipt (Surface context; the board's
``receipt.py``).

One canonical JSON receipt per submission batch. It carries the schema version, a UTC timestamp,
the 31 Dec 2020 cut-off, the application dates of Art. 38 as replaced by Reg. (EU) 2025/2650, the
triage ``config_hash`` and calibration status, and for each plot: pre-flight result, triage level
with reasons and facts, the templated memo and its grounding result. Then dataset provenance and
attributions and the disclaimers the JRC non-binding note and the Copernicus no-warranty terms
require. ``receipt_sha256`` is the SHA-256 of the canonical JSON of everything else, so the same
inputs and timestamp always give the same hash.

Board ruling 1: no field says "compliant", "deforestation-free" or "legal"; tests scan the whole
serialised receipt for those words. Board ruling 5: no raw ``ProducerName`` or postal address
reaches the receipt; only the salted ``producer_hash``.

Release: if any memo fails ``ground_memo``, ``release_status`` is ``BLOCKED_GROUNDING``, the failing
memo text is withheld and the CLI exits non-zero.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Literal

from spine.compute import embedding_delta as ed
from spine.compute.p05_layers import LayerSummary
from spine.compute.p05_preflight import PlotPreflight, PreflightReport
from spine.decision.p05_config import P05Config
from spine.decision.p05_grounding import LEGAL_CONSTANTS, ground_memo
from spine.decision.p05_triage import REASONS, STATUSES, TriageResult, triage_plot

SCHEMA_VERSION = "p05-audit-receipt/1.1"
CUT_OFF_DATE = "2020-12-31"
APPLICATION_DATES = {
    "operators_traders_downstream": "2026-12-30",
    "micro_small_enterprises_established_by_2024_12_31": "2027-06-30",
    "timber_regulation_annex_products_all_sizes": "2026-12-30",
    "source": "Art. 38(2) and 38(3) of Regulation (EU) 2023/1115 as replaced by Regulation (EU) 2025/2650",
}
FORBIDDEN_WORDS = ("compliant", "deforestation-free", "legal")
DataMode = Literal["synthetic", "real"]

DISCLAIMERS = (
    "Evidence pack for human review only. It is not a verdict under Regulation (EU) 2023/1115 and does "
    "not replace the operator's due diligence statement.",
    "Triage levels green, amber, red and not_assessable describe remote-sensing evidence, not the "
    "status of any plot, product or producer.",
    "JRC Global Forest Cover 2020 is non-binding: the JRC states it does not determine whether an area "
    "was forest under the Regulation.",
    "Copernicus Sentinel data are provided free, full and open, without any express or implied warranty.",
    "Hansen Global Forest Change measures stand-replacing loss only; degradation is not measured.",
    "The AlphaEarth cosine delta detects surface change only; harvest, fire and cloud also move it, so "
    "it can raise a plot to amber but never to red on its own.",
    "Countries of production set rules this evidence cannot observe; checking them stays with the operator.",
)
SYNTHETIC_NOTE = "Synthetic inputs: these results check the pipeline, not real plots."


def provenance(cfg: P05Config) -> list[dict[str, Any]]:
    lp = cfg.layers
    return [
        {
            "dataset": "JRC Global Forest Cover 2020 (GFC2020)",
            "version": lp.jrc_gfc2020_version,
            "role": "forest baseline at the 2020 cut-off (forest2020_frac)",
            "terms": "free of charge, without restriction of use; attribution requested",
            "attribution": lp.jrc_gfc2020_citation,
            "note": "non-binding; V4 exists on Earth Engine and swaps in through the config",
        },
        {
            "dataset": "Hansen Global Forest Change",
            "version": lp.hansen_gfc_version,
            "role": "stand-replacing loss after the cut-off (hansen_loss_ha_2021_2025)",
            "terms": "CC-BY-4.0",
            "attribution": "Hansen et al. 2013, Science 342:850-853, doi:10.1126/science.1244693",
            "loss_years": list(lp.hansen_loss_years),
        },
        {
            "dataset": "AlphaEarth Foundations Satellite Embedding",
            "version": lp.aef_version,
            "role": "surface-change detection only (aef_cos_delta_p95), amber ceiling",
            "terms": "CC-BY-4.0",
            "attribution": ed.ATTRIBUTION,
            "years": [lp.aef_baseline_year, lp.aef_compare_year],
            "kernel": f"spine.compute.embedding_delta {ed.METHOD_VER} (G-204 kernel)",
        },
        {
            "dataset": "Copernicus Sentinel-2",
            "version": lp.sentinel2_product,
            "role": "true-colour and NDVI chips for the human reviewer (not produced in this version)",
            "terms": "Copernicus Sentinel data licence rev. 1: free, full and open, no warranty",
            "attribution": f"Contains modified Copernicus Sentinel data {lp.aef_compare_year}",
        },
    ]


def _num(v: float, dp: int) -> str:
    return f"{v:.{dp}f}"


def build_memo(plot: PlotPreflight, tri: TriageResult, commodity: str) -> str:
    """The templated memo. Every number carries a same-sentence ``{f:id}`` citation."""
    f = tri.facts
    lines = [f"Triage level for this {commodity.replace('_', ' ')} plot: {tri.status}."]
    lines += [f"Reason: {REASONS[r]}." for r in tri.reasons]
    if tri.status == "not_assessable":
        return " ".join(lines)
    if "f:computed_area_ha" in f:
        lines.append(
            f"Computed geodesic area is {_num(f['f:computed_area_ha'], 2)} ha {{f:computed_area_ha}}."
        )
    if "f:point_disc_radius_m" in f:
        lines.append(
            f"The point is evaluated as a disc of radius {_num(f['f:point_disc_radius_m'], 2)} m "
            f"{{f:point_disc_radius_m}} for a declared {f['f:declared_area_ha']:g} ha {{f:declared_area_ha}}."
        )
    lines.append(
        f"JRC GFC2020 gives a forest share of {_num(f['f:forest2020_frac'], 3)} {{f:forest2020_frac}} "
        f"against a threshold of {f['f:thr_forest2020_min_frac']:g} {{f:thr_forest2020_min_frac}}."
    )
    lines.append(
        f"Hansen shows {_num(f['f:hansen_loss_ha_2021_2025'], 2)} ha {{f:hansen_loss_ha_2021_2025}} of "
        f"stand-replacing loss in 2021-2025 against a red area of {f['f:thr_hansen_loss_red_ha']:g} ha "
        "{f:thr_hansen_loss_red_ha}."
    )
    lines.append(
        f"The AlphaEarth cosine delta between {int(f['f:aef_baseline_year'])} {{f:aef_baseline_year}} and "
        f"{int(f['f:aef_compare_year'])} {{f:aef_compare_year}} has a 95th percentile of "
        f"{_num(f['f:aef_cos_delta_p95'], 3)} {{f:aef_cos_delta_p95}} against a detection threshold of "
        f"{f['f:thr_aef_cos_delta_amber_p95']:g} {{f:thr_aef_cos_delta_amber_p95}}."
    )
    return " ".join(lines)


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def receipt_hash(receipt: Mapping[str, Any]) -> str:
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def _utc(ts: datetime | None) -> str:
    t = (ts or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    return t.isoformat().replace("+00:00", "Z")


def build_receipt(
    report: PreflightReport,
    layers: Mapping[str, LayerSummary],
    cfg: P05Config,
    *,
    input_bytes: bytes,
    data_mode: DataMode,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Assemble the batch receipt. ``layers`` maps plot_id to its summary; plots without one are
    ``not_assessable`` (layer_missing)."""
    plots: list[dict[str, Any]] = []
    blocked = False
    for p in report.plots:
        tri = triage_plot(p, layers.get(p.plot_id), cfg)
        memo = build_memo(p, tri, report.commodity)
        g = ground_memo(memo, tri.facts, LEGAL_CONSTANTS)
        blocked = blocked or not g.passed
        plots.append(
            {
                "plot_id": p.plot_id,
                "producer_hash": p.producer_hash,
                "preflight": p.as_dict(),
                "triage": tri.as_dict(),
                "memo": {"text": memo if g.passed else None, "grounding": g.as_dict()},
            }
        )
    countries = sorted({p.producer_country for p in report.plots if p.producer_country})
    lp = cfg.launch_profile
    in_profile = (
        report.commodity in lp.commodities
        and bool(countries)
        and set(countries) <= set(lp.producer_countries)
    )
    counts = {s: sum(1 for x in plots if x["triage"]["status"] == s) for s in STATUSES}
    if not report.file_ok:
        release = "REJECTED_PREFLIGHT"
    elif blocked:
        release = "BLOCKED_GROUNDING"
    else:
        release = "RELEASED"
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": _utc(generated_at),
        "cut_off_date": CUT_OFF_DATE,
        "application_dates": APPLICATION_DATES,
        "commodity": report.commodity,
        "data_mode": data_mode,
        "launch_profile": {"name": lp.name, "in_profile": in_profile, "producer_countries": countries},
        "config_hash": cfg.config_hash,
        "calibration_status": cfg.calibration_status,
        "thresholds": cfg.thresholds(),
        "constants_sha256": hashlib.sha256(canonical(LEGAL_CONSTANTS).encode("utf-8")).hexdigest(),
        "submission": {
            "input_sha256": hashlib.sha256(input_bytes).hexdigest(),
            "size_bytes": report.size_bytes,
            "file_errors": list(report.errors),
            "file_warnings": list(report.warnings),
            "plot_count": len(plots),
            # De-duplication (Director decision 5): how many distinct salted producer hashes the
            # file holds, and how many plots carry one. Names never reach the receipt.
            "producer_hash_count": len({p.producer_hash for p in report.plots if p.producer_hash}),
            "plots_with_producer_hash": sum(1 for p in report.plots if p.producer_hash),
        },
        "summary": counts,
        "plots": plots,
        "provenance": provenance(cfg),
        "disclaimers": [*DISCLAIMERS, *([SYNTHETIC_NOTE] if data_mode == "synthetic" else [])],
        "release_status": release,
    }
    receipt["receipt_sha256"] = receipt_hash(receipt)
    return receipt


def forbidden_hits(text: str) -> list[str]:
    """Forbidden verdict words present in ``text`` (case-insensitive, whole words)."""
    return [w for w in FORBIDDEN_WORDS if re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", text, re.I)]
