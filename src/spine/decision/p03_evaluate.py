"""Product 03 out-of-fire scoring (Decision context): Camp-trained model, scored once on Dixie.

``score_out_of_fire`` re-hashes the frozen model and refuses to open the test set unless the hash
equals the pre-registered one; only then does it call the loader. IDs must be disjoint. Then:
Track A (ex-ante) discrimination and calibration, raw and after intercept recalibration (labelled
diagnostic unless the offset was pre-registered: Director call 2); Track B (detection) cosine delta
vs NDVI delta with a paired block bootstrap; grouped permutation importance for both tracks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from spine.compute import survival_eval as se
from spine.decision.p03_config import P03Config
from spine.decision.p03_data import FireTable, Prepared, prepare, track_a_matrix, track_b_matrix
from spine.decision.p03_protocol import Training
from spine.identity import dins


class FrozenModelMismatch(RuntimeError):
    pass


@dataclass(frozen=True)
class TrackA:
    auroc: se.Interval
    brier: float
    bss_raw: float
    ece_raw: float
    citl_raw: float
    offset: float
    offset_source: str  # "fitted_on_test_labels (diagnostic)" or "preregistered"
    bss_recal: float
    ece_recal: float
    base_rate: float
    importance: dict[str, se.Interval]

    @property
    def passes(self) -> bool:
        return self.bss_recal > 0

    @property
    def pass_label(self) -> str:
        verdict = "pass" if self.passes else "fail"
        return verdict if self.offset_source == "preregistered" else f"{verdict} (diagnostic)"


@dataclass(frozen=True)
class TrackB:
    emb_auroc: se.Interval
    ndvi_auroc: se.Interval
    diff: se.Interval
    detector_auroc: float
    importance: dict[str, se.Interval]

    @property
    def embedding_beats_ndvi(self) -> bool:
        return self.diff.lo > 0


@dataclass(frozen=True)
class Evaluation:
    model_sha256: str
    test: Prepared
    track_a: TrackA
    track_b: TrackB
    guards: dict[str, bool]


def score_out_of_fire(
    training: Training, expected_sha256: str, load_test: Callable[[], FireTable], cfg: P03Config
) -> Evaluation:
    model = training.model
    if model.sha256 != expected_sha256:
        raise FrozenModelMismatch(
            "frozen model hash differs from the pre-registered one; test set not opened"
        )
    test = prepare(load_test(), cfg)
    dins.assert_disjoint(training.prepared.ids.tolist(), test.ids.tolist())
    x, names = track_a_matrix(test, list(model.gate_allowed), model.year_fill)
    if tuple(names) != model.features:
        raise FrozenModelMismatch("test feature list differs from the frozen one")
    y = test.y
    blocks = list(test.block7)
    p = model.predict_a(x)
    if cfg.recalibration == "preregistered":
        assert cfg.preregistered_offset is not None
        off, source = cfg.preregistered_offset, "preregistered"
    else:
        off, source = se.intercept_offset(y, p), "fitted_on_test_labels (diagnostic)"
    pr = se.apply_offset(p, off)
    groups = {
        "emb_pre_64d": [names.index(f"A{i:02d}") for i in range(64)],
        "hardening": [i for i, n in enumerate(names) if n not in {"slope_deg", "year_built", "year_missing"}
                      and not n.startswith("A")],
        "slope": [names.index("slope_deg")],
        "year_built": [names.index("year_built"), names.index("year_missing")],
    }  # fmt: skip
    _, imp_a = se.grouped_permutation_importance(
        model.predict_a, x, y, groups, blocks, reps=cfg.importance_reps, seed=cfg.seed
    )
    track_a = TrackA(
        auroc=se.block_bootstrap(y, p, blocks, reps=cfg.reps, seed=cfg.seed),
        brier=se.brier(y, p),
        bss_raw=se.brier_skill(y, p),
        ece_raw=se.ece(y, p),
        citl_raw=se.calibration_in_the_large(y, p),
        offset=off,
        offset_source=source,
        bss_recal=se.brier_skill(y, pr),
        ece_recal=se.ece(y, pr),
        base_rate=float(y.mean()),
        importance=imp_a,
    )
    ndvi_score = -test.ndvi_delta  # greener-to-browner = higher score
    xb = track_b_matrix(test, model.year_fill)
    base_b, imp_b = se.grouped_permutation_importance(
        model.predict_b,
        xb,
        y,
        {"emb_cos_delta": [0], "ndvi_delta": [1], "hardening": [2, 3]},
        blocks,
        reps=cfg.importance_reps,
        seed=cfg.seed,
    )
    track_b = TrackB(
        emb_auroc=se.block_bootstrap(y, test.emb_cos_delta, blocks, reps=cfg.reps, seed=cfg.seed),
        ndvi_auroc=se.block_bootstrap(y, ndvi_score, blocks, reps=cfg.reps, seed=cfg.seed),
        diff=se.paired_block_bootstrap_diff(
            y, test.emb_cos_delta, ndvi_score, blocks, reps=cfg.reps, seed=cfg.seed
        ),
        detector_auroc=base_b,
        importance=imp_b,
    )
    guards = {
        "hash_matched_before_test_opened": True,
        "ids_disjoint": True,
        "track_a_has_no_post_fire_feature": not dins.forbidden_features(names, "A"),
        "inaccessible_share_ok_train": training.prepared.report["inaccessible_share"]
        <= cfg.max_inaccessible_share,
        "inaccessible_share_ok_test": test.report["inaccessible_share"] <= cfg.max_inaccessible_share,
        "base_rate_shift_reported": bool(np.isfinite(track_a.citl_raw)),
    }
    return Evaluation(model.sha256, test, track_a, track_b, guards)
