"""The 02 <-> 03 evidence flywheel (Decision context).

Product 02 scores how well each of the 12 items of 10 CCR § 2644.9(d)(1) is *documented*. Product 03
asks which of those items were *associated* with survival in Camp (training fire) and Dixie
(out-of-fire), and feeds that back as the order in which Product 02 suggests next evidence to collect.
Product 02's Documentation Score is never changed by this module.

Confounding and bias guards, per item:
- Mantel-Haenszel risk difference stratified by res-7 block x building-code era (pre/post 2008),
  so fire intensity (block) and code era cannot masquerade as a mitigation effect;
- the crude (unstratified) risk difference alongside it: crude protective with a CI excluding 0 but a
  stratified CI that does not (or flips sign) is flagged ``confounded``;
- attributes the training fire's differential-missingness gate excluded are never estimated;
- fewer than ``min_informative_strata`` strata holding both levels is ``insufficient_support``;
- a claim needs both fires (``supported``); one fire only is ``not_replicated``.
Every label is association, never causation; DINS attributes are post-fire inspector records.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from spine.compute import survival_eval as se
from spine.compute.wildfire_mitigation import MITIGATIONS
from spine.decision.insurability_copilot import P02Assessment
from spine.decision.p03_config import P03Config
from spine.decision.p03_data import Prepared, hardened

Tier = Literal[
    "supported",
    "not_replicated",
    "confounded",
    "contradicted",
    "inconclusive",
    "insufficient_support",
    "excluded_missingness",
    "no_dins_field",
]
TIER_TEXT: dict[Tier, str] = {
    "supported": "protective association in both fires after block x era stratification",
    "not_replicated": "protective in the training fire only",
    "confounded": "crude association disappears after block x era stratification",
    "contradicted": "stratified association points to higher loss",
    "inconclusive": "the intervals cannot separate the association from no effect",
    "insufficient_support": "too few strata hold both levels",
    "excluded_missingness": "differential missingness in the training fire; not estimated",
    "no_dins_field": "no DINS field records this item",
}


@dataclass(frozen=True)
class ItemLink:
    item_id: str
    attribute: str | None
    proxy_note: str


ITEM_LINKS: tuple[ItemLink, ...] = (
    ItemLink("community_frrc", None, "community listing, not a structure attribute"),
    ItemLink("community_firewise", None, "community listing, not a structure attribute"),
    ItemLink("surround_under_deck", None, "not recorded by DINS"),
    ItemLink("surround_5ft", None, "not recorded by DINS"),
    ItemLink("surround_fence_5ft", "FENCEATTACHEDTOSTRUCTURE", "attached fence material"),
    ItemLink("surround_30ft_structures", "PROPANETANKDISTANCE", "proxy: propane tank beyond 30 ft"),
    ItemLink("surround_defensible_space", None, "not recorded by DINS"),
    ItemLink("harden_class_a_roof", "ROOFCONSTRUCTION", "proxy: roof material, not the rating"),
    ItemLink("harden_enclosed_eaves", "EAVES", "eave construction"),
    ItemLink("harden_vents", "VENTSCREEN", "vent screen mesh"),
    ItemLink("harden_windows", "WINDOWPANE", "window panes"),
    ItemLink("harden_6in_clearance", None, "not recorded by DINS"),
)
LINK_BY_ITEM = {link.item_id: link for link in ITEM_LINKS}
assert [m.item_id for m in MITIGATIONS] == [link.item_id for link in ITEM_LINKS]


@dataclass(frozen=True)
class FireEffect:
    """P(destroyed | item present) - P(destroyed | absent); negative is protective."""

    fire: str
    n_present: int
    n_absent: int
    n_missing: int
    informative_strata: int
    crude: se.Interval
    stratified: se.Interval

    @property
    def protective(self) -> bool:
        return self.stratified.hi < 0

    @property
    def harmful(self) -> bool:
        return self.stratified.lo > 0

    @property
    def confounded(self) -> bool:
        crude_sig = self.crude.excludes_zero
        flips = np.sign(self.crude.point) != np.sign(self.stratified.point)
        return crude_sig and (not self.stratified.excludes_zero or bool(flips))


@dataclass(frozen=True)
class ItemEvidence:
    item_id: str
    subdivision: str
    label: str
    attribute: str | None
    proxy_note: str
    tier: Tier
    train: FireEffect | None
    test: FireEffect | None

    @property
    def tier_text(self) -> str:
        return TIER_TEXT[self.tier]


def fire_effect(p: Prepared, attribute: str, year_fill: float, cfg: P03Config) -> FireEffect:
    hard, miss = hardened(p, attribute)
    keep = miss == 0
    y = p.y[keep]
    e = hard[keep]
    strata = np.asarray(p.strata(year_fill))[keep]
    _, codes = np.unique(strata, return_inverse=True)
    blocks = list(p.block7[keep])
    crude = se.bootstrap_statistic(
        lambda ii: se.crude_risk_difference(y[ii], e[ii]), blocks, reps=cfg.reps, seed=cfg.seed
    )
    strat = se.bootstrap_statistic(
        lambda ii: se.mh_risk_difference(y[ii], e[ii], codes[ii]), blocks, reps=cfg.reps, seed=cfg.seed
    )
    return FireEffect(
        fire=p.fire,
        n_present=int(e.sum()),
        n_absent=int((1 - e).sum()),
        n_missing=int(miss.sum()),
        informative_strata=se.informative_strata(e, codes),
        crude=crude,
        stratified=strat,
    )


def _tier(train: FireEffect, test: FireEffect, cfg: P03Config) -> Tier:
    if min(train.informative_strata, test.informative_strata) < cfg.min_informative_strata:
        return "insufficient_support"
    if train.harmful or test.harmful:
        return "contradicted"
    if train.confounded or test.confounded:
        return "confounded"
    if train.protective and test.protective:
        return "supported"
    if train.protective:
        return "not_replicated"
    return "inconclusive"


def item_evidence(
    train: Prepared, test: Prepared, year_fill: float, gate_excluded: set[str], cfg: P03Config
) -> tuple[ItemEvidence, ...]:
    out = []
    for m in MITIGATIONS:
        link = LINK_BY_ITEM[m.item_id]
        a = link.attribute
        tr = te = None
        tier: Tier
        if a is None or a not in train.attrs or a not in test.attrs:
            tier = "no_dins_field"
        elif a in gate_excluded:
            tier = "excluded_missingness"
        else:
            tr = fire_effect(train, a, year_fill, cfg)
            te = fire_effect(test, a, year_fill, cfg)
            tier = _tier(tr, te, cfg)
        out.append(ItemEvidence(m.item_id, m.subdivision, m.label, a, link.proxy_note, tier, tr, te))
    return tuple(out)


def rank_mitigations(evidence: tuple[ItemEvidence, ...]) -> tuple[ItemEvidence, ...]:
    """Supported items first, most protective out-of-fire association first; every other item keeps
    the regulation's order. A ranking of what to document next, not a risk score."""
    sup = sorted(
        (e for e in evidence if e.tier == "supported"),
        key=lambda e: e.test.stratified.point if e.test else 0.0,
    )
    return (*sup, *(e for e in evidence if e.tier != "supported"))


@dataclass(frozen=True)
class NextStep:
    item_id: str
    label: str
    tier: Tier
    note: str


def p02_next_steps(assessment: P02Assessment, ranked: tuple[ItemEvidence, ...]) -> tuple[NextStep, ...]:
    """Product 02's items still lacking evidence, in the flywheel's order. Leaves the score alone."""
    missing = {r.item_id for r in assessment.items_needing_evidence}
    return tuple(NextStep(e.item_id, e.label, e.tier, e.tier_text) for e in ranked if e.item_id in missing)
