"""Product 06 attribution triage and grounded memo (Decision context).

A pure, deterministic evaluator from one plume's cone attribution (Kernel #5) to an evidence level
with reason codes, a facts table and a templated memo. The levels describe how clearly the geometry
points at registered facilities. They are never a finding about any facility:

- ``low_wind_unreliable``: wind speed below ``low_wind_m_s``; the wind direction, and so the cone,
  cannot be trusted. Takes precedence over every other level.
- ``unattributed``: no registered facility inside the cone and fetch distance.
- ``high_likelihood``: the top candidate holds at least ``high_likelihood_min_weight`` of the weight.
- ``ambiguous_multi_source``: two or more candidates share the weight and none reaches that bar.

The memo reuses the Product 05 ``ground_memo`` contract (``spine.decision.p05_grounding``) unchanged:
every number must equal a same-sentence ``{f:id}`` fact at its written precision, or be a whole-token
entry of the constants table. Facility ids from the pinned catalog are passed as whole-token
identifiers, so the digits inside an id are never read as a figure, while a stray number next to
one still fails.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from spine.compute.p06_attribution import Attribution
from spine.decision.p05_grounding import GroundingResult, ground_memo
from spine.decision.p06_config import P06Config

TriageStatus = Literal["high_likelihood", "ambiguous_multi_source", "unattributed", "low_wind_unreliable"]
STATUSES: tuple[TriageStatus, ...] = (
    "high_likelihood",
    "ambiguous_multi_source",
    "unattributed",
    "low_wind_unreliable",
)

REASONS: dict[str, str] = {
    "low_wind_direction_untrusted": "wind speed is below the low-wind threshold, so the upwind cone "
    "is not reliable",
    "no_facility_in_cone": "no registered facility lies inside the upwind cone and fetch distance",
    "single_candidate_in_cone": "exactly one registered facility lies inside the upwind cone",
    "dominant_candidate": "one facility holds most of the cone weight among several candidates",
    "weight_shared_between_candidates": "several facilities lie inside the cone and none holds the "
    "high-likelihood share of the weight",
}

# Reviewed constants the memo may write without a fact (whole-token match, fail-safe).
P06_CONSTANTS: dict[str, str] = {
    "EPSG:4326": "WGS84 geographic coordinates",
}
ORDINALS = ("top", "second", "third")


@dataclass(frozen=True)
class P06Triage:
    plume_id: str
    status: TriageStatus
    reasons: tuple[str, ...]
    facts: dict[str, float]
    config_hash: str

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "reasons": list(self.reasons),
            "reason_text": [REASONS[r] for r in self.reasons],
            "facts": dict(sorted(self.facts.items())),
            "config_hash": self.config_hash,
        }


def _facts(att: Attribution, cfg: P06Config) -> dict[str, float]:
    f: dict[str, float] = {f"f:thr_{k}": v for k, v in cfg.thresholds().items()}
    p = att.plume
    f["f:wind_speed_m_s"] = p.wind_speed_m_s
    f["f:wind_from_deg"] = p.wind_from_deg
    if p.emission_rate_kg_hr is not None:
        f["f:emission_rate_kg_hr"] = p.emission_rate_kg_hr
    f["f:candidates_in_cone"] = float(len(att.candidates))
    if att.candidates:
        f["f:effective_candidates"] = att.effective_candidates
        f["f:top_margin"] = att.top_margin
    for i, c in enumerate(att.candidates[: len(ORDINALS)], start=1):
        f[f"f:c{i}_weight"] = c.weight
        f[f"f:c{i}_distance_km"] = c.distance_km
        f[f"f:c{i}_offset_deg"] = c.offset_deg
    n = att.nearest_out_of_cone
    if n is not None:
        f["f:nearest_out_distance_km"] = n.distance_km
        f["f:nearest_out_offset_deg"] = n.offset_deg
    return f


def triage_plume(att: Attribution, cfg: P06Config) -> P06Triage:
    facts = _facts(att, cfg)

    def result(status: TriageStatus, *reasons: str) -> P06Triage:
        return P06Triage(att.plume.plume_id, status, tuple(reasons), facts, cfg.config_hash)

    if att.wind_direction_uncertain:
        return result("low_wind_unreliable", "low_wind_direction_untrusted")
    if not att.candidates:
        return result("unattributed", "no_facility_in_cone")
    top = att.candidates[0].weight
    if len(att.candidates) == 1:
        return result("high_likelihood", "single_candidate_in_cone")
    if top >= cfg.high_likelihood_min_weight:
        return result("high_likelihood", "dominant_candidate")
    return result("ambiguous_multi_source", "weight_shared_between_candidates")


def _n(v: float, dp: int) -> str:
    return f"{v:.{dp}f}"


def build_memo(att: Attribution, tri: P06Triage) -> str:
    """The templated memo. Every number carries a same-sentence ``{f:id}`` citation."""
    f = tri.facts
    s = [f"Evidence level for plume {att.plume.plume_id}: {tri.status}."]
    s += [f"Reason: {REASONS[r]}." for r in tri.reasons]
    s.append(
        f"Wind from {_n(f['f:wind_from_deg'], 1)} degrees {{f:wind_from_deg}} at "
        f"{_n(f['f:wind_speed_m_s'], 1)} m/s {{f:wind_speed_m_s}}, against a low-wind threshold of "
        f"{f['f:thr_low_wind_m_s']:g} m/s {{f:thr_low_wind_m_s}}."
    )
    s.append(
        f"The upwind cone has a half-angle of {f['f:thr_cone_half_angle_deg']:g} degrees "
        f"{{f:thr_cone_half_angle_deg}} and a fetch of {f['f:thr_max_fetch_km']:g} km "
        f"{{f:thr_max_fetch_km}} on EPSG:4326; registered facilities inside it: "
        f"{int(f['f:candidates_in_cone'])} {{f:candidates_in_cone}}."
    )
    if "f:emission_rate_kg_hr" in f:
        s.append(
            f"The observation reports an emission rate of {_n(f['f:emission_rate_kg_hr'], 1)} kg/hr "
            "{f:emission_rate_kg_hr}; the kernel does not use it to weight candidates."
        )
    for i, c in enumerate(att.candidates[: len(ORDINALS)], start=1):
        s.append(
            f"The {ORDINALS[i - 1]} candidate {c.facility_id} lies {_n(f[f'f:c{i}_distance_km'], 2)} km "
            f"{{f:c{i}_distance_km}} upwind, {_n(f[f'f:c{i}_offset_deg'], 1)} degrees "
            f"{{f:c{i}_offset_deg}} off the wind axis, with a weight of {_n(f[f'f:c{i}_weight'], 3)} "
            f"{{f:c{i}_weight}}."
        )
    if not att.candidates and att.nearest_out_of_cone is not None:
        s.append(
            f"The nearest registered facility outside the cone, {att.nearest_out_of_cone.facility_id}, is "
            f"{_n(f['f:nearest_out_distance_km'], 2)} km {{f:nearest_out_distance_km}} away and "
            f"{_n(f['f:nearest_out_offset_deg'], 1)} degrees {{f:nearest_out_offset_deg}} off the wind axis."
        )
    if tri.status == "high_likelihood" and len(att.candidates) > 1:
        s.append(
            f"The top weight exceeds the next by {_n(f['f:top_margin'], 3)} {{f:top_margin}} against a "
            f"high-likelihood share of {f['f:thr_high_likelihood_min_weight']:g} "
            "{f:thr_high_likelihood_min_weight}."
        )
    s.append("This is geometric evidence for a human reviewer, not a finding about any facility.")
    return " ".join(s)


def memo_identifiers(att: Attribution) -> tuple[str, ...]:
    """Whole-token identifiers the memo may write: the plume id and the catalog facility ids it names."""
    ids = [att.plume.plume_id, *(c.facility_id for c in att.candidates[: len(ORDINALS)])]
    if att.nearest_out_of_cone is not None:
        ids.append(att.nearest_out_of_cone.facility_id)
    return tuple(ids)


def ground(memo: str, att: Attribution, tri: P06Triage) -> GroundingResult:
    """Run the unchanged Product 05 verifier with the P06 constants and the memo's identifiers."""
    return ground_memo(memo, tri.facts, (*P06_CONSTANTS, *memo_identifiers(att)))
