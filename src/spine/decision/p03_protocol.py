"""Product 03 training and freeze (Decision context). Sees the TRAINING fire only.

Order (G-204 4.2): clean -> missingness gate -> res-7 block split -> choose L2 on validation ->
freeze -> hash. Every fitted choice (gate list, year-built median, standardisation, L2) uses the
training fire. This module never names, opens or receives the out-of-fire test set:
``tests/test_p03_protocol.py`` asserts that on its source, and the scorer in ``p03_evaluate`` opens
the test set only after the frozen model's hash matches the pre-registered one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from spine.compute import survival_eval as se
from spine.compute.survival_eval import F64
from spine.decision.p03_config import METHOD_VER, P03Config
from spine.decision.p03_data import (
    ATTRIBUTE_CODINGS,
    TRACK_B_FEATURES,
    FireTable,
    Prepared,
    prepare,
    track_a_matrix,
    track_b_matrix,
)
from spine.identity import dins

PASS_RULES = (
    "Track A (ex-ante) claims usefulness only if out-of-fire Brier skill > 0 after intercept "
    "recalibration; with recalibration='diagnostic' that result is labelled diagnostic.",
    "Track B (detection) claims 'embedding beats NDVI' only if the paired block-bootstrap CI of the "
    "AUROC difference excludes 0.",
    "A mitigation is 'supported' only if its block x era stratified risk difference is protective with "
    "a CI excluding 0 in the training fire AND in the out-of-fire test, with no crude-vs-stratified "
    "confounding flag. Association, never causation.",
    "A negative result reported honestly passes.",
)
METRICS = (
    "AUROC + res-7 block bootstrap CI",
    "Brier",
    "Brier skill vs the test fire's base rate",
    "ECE (10 bins)",
    "calibration-in-the-large",
    "intercept recalibration",
    "grouped permutation importance",
    "Mantel-Haenszel risk difference by res-7 block x code era",
)


@dataclass(frozen=True)
class FrozenModel:
    features: tuple[str, ...]
    l2: float
    w: F64
    scaler: se.Standardizer
    year_fill: float
    gate_allowed: tuple[str, ...]
    gate_excluded: dict[str, tuple[float, float]]
    w_b: F64
    scaler_b: se.Standardizer
    config: dict[str, object]
    validation_auroc: float

    def payload(self) -> dict[str, Any]:
        return {
            "method_ver": METHOD_VER,
            "features": list(self.features),
            "l2": self.l2,
            "w": self.w,
            "mu": self.scaler.mu,
            "sd": self.scaler.sd,
            "year_fill": self.year_fill,
            "gate_allowed": list(self.gate_allowed),
            "track_b_features": list(TRACK_B_FEATURES),
            "w_b": self.w_b,
            "mu_b": self.scaler_b.mu,
            "sd_b": self.scaler_b.sd,
            "config": self.config,
        }

    @property
    def sha256(self) -> str:
        return se.model_hash(self.payload())

    def predict_a(self, x: F64) -> F64:
        return se.predict_logistic(self.w, self.scaler.transform(x))

    def predict_b(self, x: F64) -> F64:
        return se.predict_logistic(self.w_b, self.scaler_b.transform(x))


@dataclass(frozen=True)
class Training:
    prepared: Prepared
    train_mask: np.ndarray
    model: FrozenModel


def train(table: FireTable, cfg: P03Config) -> Training:
    p = prepare(table, cfg)
    attrs = {c.attribute: list(p.attrs[c.attribute]) for c in ATTRIBUTE_CODINGS if c.attribute in p.attrs}
    allowed, excluded = dins.missingness_gate(attrs, p.y)
    tr = se.block_split(list(p.block7), p.y, seed=cfg.seed)
    year_fill = float(np.nanmedian(p.year[tr]))
    x, names = track_a_matrix(p, allowed, year_fill)
    bad = dins.forbidden_features(names, "A")
    if bad:
        raise AssertionError(f"Track A features break the protocol: {bad}")
    scaler = se.Standardizer.fit(x[tr])
    best: tuple[float, float, F64] | None = None
    for l2 in cfg.l2_grid:
        w = se.fit_logistic(scaler.transform(x[tr]), p.y[tr], l2=l2)
        a = se.auroc(p.y[~tr], se.predict_logistic(w, scaler.transform(x[~tr])))
        if best is None or a > best[1]:
            best = (l2, a, w)
    assert best is not None
    l2, val_auc, w = best
    xb = track_b_matrix(p, year_fill)
    scaler_b = se.Standardizer.fit(xb[tr])
    w_b = se.fit_logistic(scaler_b.transform(xb[tr]), p.y[tr], l2=cfg.track_b_l2)
    model = FrozenModel(
        features=tuple(names),
        l2=l2,
        w=w,
        scaler=scaler,
        year_fill=year_fill,
        gate_allowed=tuple(allowed),
        gate_excluded={k: (round(g.destroyed, 4), round(g.no_damage, 4)) for k, g in excluded.items()},
        w_b=w_b,
        scaler_b=scaler_b,
        config=cfg.as_dict(),
        validation_auroc=val_auc,
    )
    return Training(p, tr, model)


def preregistration(model: FrozenModel, cfg: P03Config) -> dict[str, object]:
    """What gets committed before the test set is opened."""
    return {
        "frozen_model_sha256": model.sha256,
        "method_ver": METHOD_VER,
        "seed": cfg.seed,
        "reps": cfg.reps,
        "importance_reps": cfg.importance_reps,
        "metrics": list(METRICS),
        "pass_rules": list(PASS_RULES),
        "config": cfg.as_dict(),
    }
