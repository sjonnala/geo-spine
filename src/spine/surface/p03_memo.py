"""Product 03 survivor-analysis memo (Surface context), gated by the ADR-004 grounding verifier.

Template ``template:p03_memo@0.1.0``; no LLM. Every figure is a deterministic feature row whose release
is cited, rounded exactly as printed (3 decimals for metrics, 1 for percentages). The memo says what
the evaluation can and cannot claim: association, never causation; Track A recalibration is a
labelled diagnostic unless the offset was pre-registered; Track B is detection only.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from spine.compute import survival_eval as se
from spine.compute.embedding_delta import ATTRIBUTION, DIMS
from spine.compute.wildfire_mitigation import MITIGATIONS
from spine.decision.grounding_verifier import CITE_RE, FeatureRow, Finding, verify
from spine.decision.p03_config import DIRECTOR_CALLS, P03Config
from spine.decision.p03_evaluate import Evaluation
from spine.decision.p03_flywheel import FireEffect, ItemEvidence
from spine.decision.p03_protocol import Training
from spine.identity import dins
from spine.surface.models import Memo
from spine.surface.p03_publication import PublicationTable, k_anon_aggregate

MODEL_ID = "template:p03_memo@0.1.0"
SYNTHETIC_BANNER = "_Synthetic fixture data for CI. These are not real Camp or Dixie structures or pixels._"
ASSOCIATION_LINE = (
    "Associations only. DINS attributes are recorded by inspectors after the fire, and no result here "
    "says a mitigation caused a home to survive."
)
CI_LEVEL = 95
CCR_TITLE, CCR_SECTION, CCR_PARAGRAPH = 10, Decimal("2644.9"), 1
RING_FT, OUTER_FT, CLEARANCE_IN = 5, 30, 6


@dataclass(frozen=True)
class P03Releases:
    camp_dins: str
    camp_aef: str
    dixie_dins: str
    dixie_aef: str
    protocol: str

    def all(self) -> set[str]:
        return {self.camp_dins, self.camp_aef, self.dixie_dins, self.dixie_aef, self.protocol}


def r3(x: float) -> float:
    return round(float(x), 3) + 0.0


def pct(x: float) -> float:
    return round(100 * float(x), 1) + 0.0


def _row(feature_id: str, value: float | int | Decimal, release_id: str, unit: str = "") -> dict[str, Any]:
    v = value if isinstance(value, Decimal) else Decimal(str(value))
    return {"feature_id": feature_id, "value": float(v), "unit": unit, "release_id": release_id}


def _ci(i: se.Interval) -> str:
    return f"{r3(i.point):.3f} (CI {r3(i.lo):.3f} to {r3(i.hi):.3f})"


def _ci_rows(fid: str, i: se.Interval, rel: str) -> list[dict[str, Any]]:
    return [
        _row(f"{fid}", r3(i.point), rel),
        _row(f"{fid}_lo", r3(i.lo), rel),
        _row(f"{fid}_hi", r3(i.hi), rel),
    ]


def _alt_publication(ev: Evaluation, cfg: P03Config) -> tuple[PublicationTable, PublicationTable]:
    cells, y = list(ev.test.cell8), list(ev.test.y)
    only = k_anon_aggregate(cells, y, k_min=cfg.k_min, policy="res8_only")
    fall = k_anon_aggregate(cells, y, k_min=cfg.k_min, policy="res8_with_res7_fallback")
    return only, fall


def feature_rows(
    tr: Training, ev: Evaluation, ranked: tuple[ItemEvidence, ...], rel: P03Releases, cfg: P03Config
) -> list[dict[str, Any]]:
    c, d = tr.prepared.report, ev.test.report
    m = tr.model
    a, b = ev.track_a, ev.track_b
    proto = rel.protocol
    rows = [
        _row("ref_ccr_title", CCR_TITLE, proto),
        _row("ref_ccr_section", CCR_SECTION, proto),
        _row("ref_ccr_paragraph", CCR_PARAGRAPH, proto),
        _row("ref_items_total", len(MITIGATIONS), proto),
        _row("ref_ring_ft", RING_FT, proto),
        _row("ref_combustible_structures_ft", OUTER_FT, proto),
        _row("ref_vertical_clearance_in", CLEARANCE_IN, proto),
        _row("param_ci_level_pct", CI_LEVEL, proto, "%"),
        _row("param_bootstrap_reps", cfg.reps, proto),
        _row("param_importance_reps", cfg.importance_reps, proto),
        _row("param_k_min", cfg.k_min, proto),
        _row("param_publication_res", cfg.publication_res, proto),
        _row("param_block_res", cfg.block_res, proto),
        _row("param_embedding_dims", DIMS, proto),
        _row("param_max_missingness_gap_pts", round(100 * dins.MAX_MISSINGNESS_GAP), proto),
        _row("param_min_informative_strata", cfg.min_informative_strata, proto),
        _row("model_l2", m.l2, proto),
        _row("model_validation_auroc", r3(m.validation_auroc), rel.camp_dins),
        _row("camp_records", int(c["records"]), rel.camp_dins),
        _row("camp_rows_model", int(c["rows_model"]), rel.camp_dins),
        _row("camp_destroyed_pct", pct(c["destroyed_share"]), rel.camp_dins, "%"),
        _row("camp_placeholder_year_pct", pct(c["placeholder_year_share"]), rel.camp_dins, "%"),
        _row("camp_address_mismatch_pct", pct(c["address_mismatch_share"]), rel.camp_dins, "%"),
        _row("dixie_records", int(d["records"]), rel.dixie_dins),
        _row("dixie_rows_model", int(d["rows_model"]), rel.dixie_dins),
        _row("dixie_destroyed_pct", pct(d["destroyed_share"]), rel.dixie_dins, "%"),
        _row("a_brier", r3(a.brier), rel.dixie_dins),
        _row("a_bss_raw", r3(a.bss_raw), rel.dixie_dins),
        _row("a_ece_raw", r3(a.ece_raw), rel.dixie_dins),
        _row("a_citl_raw", r3(a.citl_raw), rel.dixie_dins),
        _row("a_offset", r3(a.offset), rel.dixie_dins),
        _row("a_bss_recal", r3(a.bss_recal), rel.dixie_dins),
        _row("a_ece_recal", r3(a.ece_recal), rel.dixie_dins),
        *_ci_rows("a_auroc", a.auroc, rel.dixie_aef),
        *_ci_rows("b_emb_auroc", b.emb_auroc, rel.dixie_aef),
        *_ci_rows("b_ndvi_auroc", b.ndvi_auroc, rel.dixie_aef),
        *_ci_rows("b_diff", b.diff, rel.dixie_aef),
    ]
    for g, i in a.importance.items():
        rows += _ci_rows(f"a_importance_{g}", i, rel.dixie_aef)
    for attr, (gd, gn) in m.gate_excluded.items():
        rows += [
            _row(f"gate_{attr.lower()}_missing_destroyed_pct", pct(gd), rel.camp_dins, "%"),
            _row(f"gate_{attr.lower()}_missing_no_damage_pct", pct(gn), rel.camp_dins, "%"),
        ]
    for e in ranked:
        for fe, rid in ((e.train, rel.camp_dins), (e.test, rel.dixie_dins)):
            if fe is not None:
                rows += _ci_rows(f"rd_{fe.fire}_{e.item_id}", fe.stratified, rid)
                rows += _ci_rows(f"crude_{fe.fire}_{e.item_id}", fe.crude, rid)
    only, fall = _alt_publication(ev, cfg)
    rows += [
        _row("pub_res8_cells", only.res8_published, rel.dixie_dins),
        _row("pub_res8_suppressed", len(only.suppressed), rel.dixie_dins),
        _row("pub_res8_structures", only.structures_published, rel.dixie_dins),
        _row("pub_secondary_risk_parents", len(only.secondary_risk_parents), rel.dixie_dins),
        _row("pub_res7_remainders", fall.res7_remainders, rel.dixie_dins),
        _row("pub_fallback_structures", fall.structures_published, rel.dixie_dins),
    ]
    return rows


def _effect(fe: FireEffect) -> str:
    return f"{fe.fire.capitalize()} {_ci(fe.stratified)}, crude {_ci(fe.crude)}"


def render_memo(
    tr: Training, ev: Evaluation, ranked: tuple[ItemEvidence, ...], rel: P03Releases, cfg: P03Config
) -> str:
    c, d = tr.prepared.report, ev.test.report
    m = tr.model
    a, b = ev.track_a, ev.track_b
    cd, ca, dd, da, pr = rel.camp_dins, rel.camp_aef, rel.dixie_dins, rel.dixie_aef, rel.protocol
    reps = f"{cfg.reps} res-{cfg.block_res} block bootstrap reps"
    lines = [
        "# Camp and Dixie survivor analysis: trained on Camp (2018), scored once on Dixie (2021)",
        "",
        SYNTHETIC_BANNER,
        "",
        ASSOCIATION_LINE,
        "",
        f"Sources: [src:{cd}] [src:{ca}] [src:{dd}] [src:{da}] [src:{pr}]",
        "",
        "## Data and bias guards",
        f"- Camp: {int(c['records']):,} DINS records; {int(c['rows_model']):,} residential rows that are "
        f"Destroyed or No Damage; {pct(c['destroyed_share']):.1f}% destroyed [src:{cd}]",
        f"- Dixie: {int(d['records']):,} DINS records; {int(d['rows_model']):,} modelling rows; "
        f"{pct(d['destroyed_share']):.1f}% destroyed [src:{dd}]",
        "- Record counts match the pinned count gate for both fires; Inaccessible rows are dropped and "
        "partial-damage rows are kept only for the ordinal model.",
    ]
    for attr, (gd, gn) in m.gate_excluded.items():
        lines.append(
            f"- Missingness gate (Camp only): {attr} is excluded, missing in {pct(gd):.1f}% of destroyed "
            f"rows vs {pct(gn):.1f}% of No Damage rows, more than "
            f"{round(100 * dins.MAX_MISSINGNESS_GAP)} points apart [src:{cd}] [src:{pr}]"
        )
    lines += [
        f"- Year built: {pct(c['placeholder_year_share']):.1f}% of Camp records carry the placeholder year "
        f"and are treated as missing [src:{cd}]",
        f"- Site vs parcel address disagree on {pct(c['address_mismatch_share']):.1f}% of Camp rows; a "
        f"quality metric only, never a feature or a join key [src:{cd}]",
        f"- Frozen model hash `{m.sha256}` was committed before Dixie was opened; IDs are disjoint; "
        f"L2 {m.l2:g} chosen on Camp validation blocks (AUROC {r3(m.validation_auroc):.3f}) [src:{pr}] "
        f"[src:{cd}]",
        "",
        "## Track A: ex-ante (pre-fire features only)",
        f"- AUROC {_ci(a.auroc)}, {CI_LEVEL}% intervals from {reps} [src:{da}] [src:{pr}]",
        f"- Raw: Brier {r3(a.brier):.3f}, Brier skill {r3(a.bss_raw):.3f} against Dixie's own base rate, "
        f"ECE {r3(a.ece_raw):.3f}, calibration-in-the-large {r3(a.citl_raw):.3f} [src:{dd}]",
        f"- After intercept recalibration (offset {r3(a.offset):.3f}, {a.offset_source}): Brier skill "
        f"{r3(a.bss_recal):.3f}, ECE {r3(a.ece_recal):.3f}. Pass rule: {a.pass_label} [src:{dd}]",
        f"- Grouped permutation importance, AUROC drop over {cfg.importance_reps} block draws [src:{pr}]:",
    ]
    lines += [f"  - {g}: {_ci(i)} [src:{da}]" for g, i in a.importance.items()]
    verdict = (
        "the embedding delta beats NDVI on detection"
        if b.embedding_beats_ndvi
        else "the embedding delta does not beat NDVI on detection"
    )
    lines += [
        "",
        "## Track B: detection (post-fire signal, never a Track A feature)",
        f"- AlphaEarth {DIMS}-D cosine delta AUROC {_ci(b.emb_auroc)} [src:{da}]",
        f"- NDVI delta AUROC {_ci(b.ndvi_auroc)} [src:{da}]",
        f"- Paired difference {_ci(b.diff)}: {verdict} [src:{da}]",
        f"- {ATTRIBUTION}",
        "",
        "## Evidence flywheel back to the insurability copilot: "
        f"{len(MITIGATIONS)} items of {CCR_TITLE} CCR § {CCR_SECTION}(d)({CCR_PARAGRAPH}) [src:{pr}]",
        f"Risk difference in destroyed share, item present minus absent, stratified by res-{cfg.block_res} "
        "block and building-code era (Mantel-Haenszel); negative means fewer losses. Supported items lead; "
        "the rest keep the regulation's order. The copilot's Documentation Score is unchanged.",
    ]
    for n, e in enumerate(ranked, 1):
        head = f"{n}. {e.label}: {e.tier_text}"
        if e.train and e.test:
            head += f" ({e.proxy_note}). {_effect(e.test)}; {_effect(e.train)} [src:{dd}] [src:{cd}]"
        elif e.attribute:
            head += f" ({e.attribute})"
        lines.append(head)
    only, fall = _alt_publication(ev, cfg)
    lines += [
        "",
        f"## Publication privacy (res-{cfg.publication_res} cells, k of at least {cfg.k_min})",
        f"- Res-{cfg.publication_res} only: {only.res8_published} Dixie cells published, "
        f"{len(only.suppressed)} suppressed, {only.structures_published:,} of {only.structures_total:,} "
        f"structures shown; {len(only.secondary_risk_parents)} res-{cfg.block_res} parents with "
        f"secondary-suppression risk [src:{dd}] [src:{pr}]",
        f"- With the res-{cfg.block_res} remainder fallback: {fall.res7_remainders} pooled remainder rows, "
        f"{fall.structures_published:,} structures shown [src:{dd}]",
        f"- This run uses: {cfg.publication}",
        "",
        "## Open Director calls (defaults follow the approved Survival Reference Kit)",
    ]
    for call in DIRECTOR_CALLS:
        current = "enforced" if call.field.startswith("(") else str(getattr(cfg, call.field))
        lines.append(f"{call.number}. {call.title}: now {current}; alternative {call.alternative}")
    lines.append("")
    return "\n".join(lines)


def _frows(rows: list[dict[str, Any]]) -> list[FeatureRow]:
    return [FeatureRow(x["feature_id"], Decimal(str(x["value"])), x["unit"], x["release_id"]) for x in rows]


def build_memo(
    tr: Training,
    ev: Evaluation,
    ranked: tuple[ItemEvidence, ...],
    pub: PublicationTable,
    rel: P03Releases,
    cfg: P03Config,
    generated_at: datetime,
) -> tuple[Memo, list[Finding]]:
    del pub  # both policies are reported; the chosen one is named in the memo
    body = render_memo(tr, ev, ranked, rel, cfg)
    findings = verify(body, _frows(feature_rows(tr, ev, ranked, rel, cfg)), rel.all())
    memo = Memo(
        memo_id="p03:camp-dixie",
        subject_id="camp-dixie",
        body_md=body,
        cited_releases=tuple(sorted(set(CITE_RE.findall(body)))),
        grounding_passed=not findings,
        model_id=MODEL_ID,
        generated_at=generated_at,
    )
    return memo, findings


def features_payload(
    tr: Training,
    ev: Evaluation,
    ranked: tuple[ItemEvidence, ...],
    pub: PublicationTable,
    rel: P03Releases,
    cfg: P03Config,
) -> dict[str, Any]:
    del pub
    return {"allowed_releases": sorted(rel.all()), "rows": feature_rows(tr, ev, ranked, rel, cfg)}


def _iv(i: se.Interval) -> dict[str, float]:
    return {"point": round(i.point, 6), "lo": round(i.lo, 6), "hi": round(i.hi, 6)}


def results_payload(
    tr: Training, ev: Evaluation, ranked: tuple[ItemEvidence, ...], pub: PublicationTable
) -> dict[str, Any]:
    """Machine-readable results, rounded to 6 decimals, compared by the regeneration test."""
    a, b = ev.track_a, ev.track_b
    return {
        "frozen_model_sha256": tr.model.sha256,
        "gate_excluded": sorted(tr.model.gate_excluded),
        "l2": tr.model.l2,
        "camp_report": {k: round(v, 6) for k, v in tr.prepared.report.items()},
        "dixie_report": {k: round(v, 6) for k, v in ev.test.report.items()},
        "track_a": {
            "auroc": _iv(a.auroc),
            "brier": round(a.brier, 6),
            "bss_raw": round(a.bss_raw, 6),
            "ece_raw": round(a.ece_raw, 6),
            "citl_raw": round(a.citl_raw, 6),
            "offset": round(a.offset, 6),
            "offset_source": a.offset_source,
            "bss_recal": round(a.bss_recal, 6),
            "ece_recal": round(a.ece_recal, 6),
            "pass": a.pass_label,
            "importance": {k: _iv(v) for k, v in a.importance.items()},
        },
        "track_b": {
            "emb_auroc": _iv(b.emb_auroc),
            "ndvi_auroc": _iv(b.ndvi_auroc),
            "diff": _iv(b.diff),
            "embedding_beats_ndvi": b.embedding_beats_ndvi,
        },
        "guards": ev.guards,
        "flywheel": [
            {
                "item_id": e.item_id,
                "tier": e.tier,
                "attribute": e.attribute,
                "camp_stratified": _iv(e.train.stratified) if e.train else None,
                "dixie_stratified": _iv(e.test.stratified) if e.test else None,
            }
            for e in ranked
        ],
        "publication": {
            "policy_cells": len(pub.cells),
            "suppressed": len(pub.suppressed),
            "structures_published": pub.structures_published,
            "structures_total": pub.structures_total,
            "secondary_risk_parents": len(pub.secondary_risk_parents),
        },
    }
