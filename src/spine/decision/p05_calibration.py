"""Product 05 threshold calibration harness (Decision context; Director decision 4, 2026-12-22).

Same method as Product 03 (``spine.decision.p03_protocol``): calibrate on one region with labels
that are independent of the layers under test, freeze, hash and pre-register, then open the
held-out region once. Product 03 trains on Camp and opens Dixie once; Product 05 calibrates on
Côte d'Ivoire (CI) and holds Ghana (GH) out (the launch slice of Director decision 6).

1. Labels must be independent of the layers: ``label_source`` has to be ``hand_labelled`` (a person
   reading imagery of the plot). Hansen-loss labels are refused, because scoring Hansen-based rules
   against Hansen-derived truth is circular (``CircularLabelError``).
2. Each labelled plot carries its producer country and an H3 res-7 block key. CI plots form the
   calibration split and GH plots the held-out split; a leakage guard refuses to score when a
   res-7 block appears on both sides.
3. For each pre-registered target (the Hansen red area and the AlphaEarth detection threshold) the
   threshold that maximises Youden's J on the calibration split is chosen from a fixed grid.
4. The chosen thresholds, the protocol hash and the calibration block keys are frozen into
   ``frozen_sha256``. ``preregistration`` is what gets committed before any held-out row is read.
5. ``score_held_out`` compares the frozen hash with the pre-registered one and only then calls the
   held-out loader, once: AUROC with a res-7 block-bootstrap 95 % interval
   (``survival_eval.block_bootstrap``) and sensitivity and specificity at the frozen threshold.

The proposed thresholds produce a candidate ``P05Config`` and its ``config_hash``; the committed
config is not changed. No hand-labelled cocoa plots exist yet, so everything here runs on synthetic
labelled plots from ``synthetic_labelled_plots`` and ``calibration_status`` stays
``UNCONFIRMED_SYNTHETIC``: these numbers check the harness, not the thresholds, which remain
PLACEHOLDERS in ``data/config/p05_triage_config.json``.

    python -m spine.decision.p05_calibration [--out report.json] [--prereg-out prereg.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from spine.compute import survival_eval as se
from spine.compute.h3_bits import h3_resolution, make_h3_cell
from spine.decision.p05_config import P05Config

SCHEMA = "p05-calibration-report/1.1"
PREREG_SCHEMA = "p05-preregistration/1.0"
CALIBRATION_STATUS = "UNCONFIRMED_SYNTHETIC"
F64 = npt.NDArray[np.float64]
# Labels a person made from imagery, independent of JRC, Hansen and AlphaEarth (Director decision 4).
INDEPENDENT_LABEL_SOURCES = ("hand_labelled",)
METRICS = (
    "AUROC + res-7 block bootstrap 95% CI on the held-out region",
    "sensitivity and specificity at the frozen threshold",
    "Youden J on the calibration region (threshold choice only)",
)
PASS_RULES = (
    "A threshold may replace a placeholder only if it was frozen and pre-registered before the "
    "held-out region was opened, and the held-out region was scored once.",
    "A threshold is reported as useful only if the lower bound of its held-out AUROC CI is above 0.5.",
    "Labels come from people reading imagery of the plot, never from Hansen, JRC or AlphaEarth.",
    "A negative result reported honestly passes; the placeholder then stays and is labelled so.",
)


class CalibrationLeakageError(RuntimeError):
    """Calibration and held-out splits share a spatial block, or the frozen record was changed."""


class CircularLabelError(ValueError):
    """A label came from a layer under test (for example Hansen loss), so scoring would be circular."""


@dataclass(frozen=True)
class LabelledPlot:
    plot_id: str
    block_r7: str
    region: str  # producer country, ISO 3166-1 alpha-2 (CI or GH in the launch slice)
    label_source: str  # must be in INDEPENDENT_LABEL_SOURCES
    forest2020_frac: float
    hansen_loss_ha_2021_2025: float
    aef_cos_delta_p95: float
    label: int  # 1 = post-cut-off conversion of 2020 forest (synthetic truth in this repo)


@dataclass(frozen=True)
class CalibrationProtocol:
    seed: int = 20261207
    n_blocks: int = 48
    plots_per_block: int = 10
    calibration_region: str = "CI"
    held_out_region: str = "GH"
    label_source: str = "hand_labelled"
    reps: int = 400
    alpha: float = 0.05
    loss_grid_ha: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5)
    delta_grid: tuple[float, ...] = (0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30)
    base_config: P05Config = field(default_factory=P05Config)

    def __post_init__(self) -> None:
        if self.label_source not in INDEPENDENT_LABEL_SOURCES:
            raise CircularLabelError(f"label source {self.label_source!r} is not independent of the layers")
        if self.calibration_region == self.held_out_region:
            raise ValueError("calibration and held-out regions must differ")

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("base_config")
        d["base_config_hash"] = self.base_config.config_hash
        d["schema"] = SCHEMA
        return d

    @property
    def protocol_hash(self) -> str:
        return _sha(self.as_dict())


def _sha(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def synthetic_labelled_plots(proto: CalibrationProtocol) -> list[LabelledPlot]:
    """SYNTHETIC labelled plots with block-level clustering (deterministic). Not real plots and not
    real hand labels: blocks are dealt to the calibration and held-out regions three to two."""
    rng = se.StableRng(proto.seed)
    out: list[LabelledPlot] = []
    for b in range(proto.n_blocks):
        digits = [(b // 7**k) % 7 for k in range(6)][::-1] + [b % 6]
        block = make_h3_cell(20 + b % 3, digits)
        region = proto.calibration_region if b % 5 < 3 else proto.held_out_region
        block_rate = 0.05 + 0.45 * float(rng.random(1)[0])
        u = rng.random(proto.plots_per_block * 6).reshape(proto.plots_per_block, 6)
        z = rng.normal((proto.plots_per_block, 2))
        for i in range(proto.plots_per_block):
            forest = 0.55 + 0.4 * u[i, 0] if u[i, 1] < 0.8 else 0.08 * u[i, 0]
            label = int(forest >= 0.1 and u[i, 2] < block_rate)
            if label:
                loss = max(0.0, 0.9 + 0.45 * z[i, 0])
                delta = max(0.0, 0.32 + 0.10 * z[i, 1])
            else:
                loss = 0.35 * u[i, 3] if u[i, 4] < 0.25 else 0.0
                delta = 0.02 + 0.14 * u[i, 5]
            out.append(
                LabelledPlot(
                    plot_id=f"SYN-P05-CAL-{b:03d}-{i:02d}",
                    block_r7=block,
                    region=region,
                    label_source=proto.label_source,
                    forest2020_frac=round(forest, 4),
                    hansen_loss_ha_2021_2025=round(loss, 4),
                    aef_cos_delta_p95=round(delta, 6),
                    label=label,
                )
            )
    return out


Score = Callable[[LabelledPlot, P05Config], float]


def _loss_score(p: LabelledPlot, cfg: P05Config) -> float:
    return p.hansen_loss_ha_2021_2025 if p.forest2020_frac >= cfg.forest2020_min_frac else 0.0


def _delta_score(p: LabelledPlot, cfg: P05Config) -> float:
    return p.aef_cos_delta_p95


# target (a P05Config field) -> (score, grid attribute on the protocol)
TARGETS: dict[str, tuple[Score, str]] = {
    "hansen_loss_red_ha": (_loss_score, "loss_grid_ha"),
    "aef_cos_delta_amber_p95": (_delta_score, "delta_grid"),
}


def youden(y: npt.ArrayLike, s: npt.ArrayLike, thr: float) -> tuple[float, float, float]:
    """(J, sensitivity, specificity) of the rule ``score >= thr``."""
    ya = np.asarray(y, dtype=np.int64)
    pred = np.asarray(s, dtype=np.float64) >= thr
    pos, neg = ya == 1, ya == 0
    sens = float(pred[pos].mean()) if pos.any() else float("nan")
    spec = float((~pred[neg]).mean()) if neg.any() else float("nan")
    return sens + spec - 1.0, sens, spec


def choose_threshold(y: npt.ArrayLike, s: npt.ArrayLike, grid: Sequence[float]) -> tuple[float, float]:
    """Grid threshold with the highest Youden J; ties go to the larger (more conservative) one."""
    best = max(grid, key=lambda t: (round(youden(y, s, t)[0], 12), t))
    return float(best), youden(y, s, best)[0]


@dataclass(frozen=True)
class Frozen:
    protocol_hash: str
    thresholds: dict[str, float]
    cal_blocks: tuple[str, ...]
    frozen_sha256: str

    @staticmethod
    def make(protocol_hash: str, thresholds: dict[str, float], cal_blocks: Sequence[str]) -> Frozen:
        blocks = tuple(sorted(set(cal_blocks)))
        body = {"protocol_hash": protocol_hash, "thresholds": thresholds, "cal_blocks": list(blocks)}
        return Frozen(protocol_hash, dict(thresholds), blocks, _sha(body))

    def verify(self) -> None:
        again = Frozen.make(self.protocol_hash, self.thresholds, self.cal_blocks)
        if again.frozen_sha256 != self.frozen_sha256:
            raise CalibrationLeakageError("frozen record changed after the hash was taken")


def check_labels(plots: Sequence[LabelledPlot]) -> None:
    """Refuse any plot whose label is not independent of the layers under test."""
    bad = sorted({p.label_source for p in plots if p.label_source not in INDEPENDENT_LABEL_SOURCES})
    if bad:
        raise CircularLabelError(f"labels from {', '.join(bad)} are not independent of the layers")


def split_blocks(plots: Sequence[LabelledPlot], proto: CalibrationProtocol) -> npt.NDArray[np.bool_]:
    """True = calibration region, False = held-out region. Refuses plots from any other region,
    plots without a res-7 block key and labels that are not independent."""
    if any(h3_resolution(p.block_r7) != 7 for p in plots):
        raise ValueError("every plot needs a res-7 block key")
    check_labels(plots)
    regions = {proto.calibration_region, proto.held_out_region}
    other = sorted({p.region for p in plots} - regions)
    if other:
        raise ValueError(f"plots from regions outside the protocol: {', '.join(other)}")
    return np.asarray([p.region == proto.calibration_region for p in plots], dtype=np.bool_)


def assert_disjoint(cal: Sequence[LabelledPlot], held: Sequence[LabelledPlot]) -> None:
    shared = {p.block_r7 for p in cal} & {p.block_r7 for p in held}
    if shared:
        raise CalibrationLeakageError(f"{len(shared)} res-7 blocks are in both splits")


def calibrate(cal: Sequence[LabelledPlot], proto: CalibrationProtocol) -> Frozen:
    """Choose every target's threshold on the calibration split only, then freeze."""
    check_labels(cal)
    if any(p.region != proto.calibration_region for p in cal):
        raise CalibrationLeakageError("a calibration plot is not from the calibration region")
    y = [p.label for p in cal]
    thr: dict[str, float] = {}
    for name, (score, grid_attr) in TARGETS.items():
        s = [score(p, proto.base_config) for p in cal]
        thr[name] = choose_threshold(y, s, getattr(proto, grid_attr))[0]
    return Frozen.make(proto.protocol_hash, thr, [p.block_r7 for p in cal])


@dataclass
class HoldoutScorer:
    """Opens the held-out split once. A second call raises."""

    frozen: Frozen
    proto: CalibrationProtocol
    opened: bool = False

    def score(self, cal: Sequence[LabelledPlot], held: Sequence[LabelledPlot]) -> dict[str, Any]:
        if self.opened:
            raise CalibrationLeakageError("the held-out split was already scored once")
        self.frozen.verify()
        if self.frozen.protocol_hash != self.proto.protocol_hash:
            raise CalibrationLeakageError("protocol changed after freezing")
        if {p.block_r7 for p in cal} != set(self.frozen.cal_blocks):
            raise CalibrationLeakageError("calibration blocks differ from the frozen record")
        assert_disjoint(cal, held)
        check_labels(held)
        if any(p.region != self.proto.held_out_region for p in held):
            raise CalibrationLeakageError("a held-out plot is not from the held-out region")
        self.opened = True
        y = np.asarray([p.label for p in held], dtype=np.int64)
        blocks = [p.block_r7 for p in held]
        out: dict[str, Any] = {}
        for name, (score, _) in TARGETS.items():
            s = np.asarray([score(p, self.proto.base_config) for p in held], dtype=np.float64)
            pr = self.proto
            ci = se.block_bootstrap(y, s, blocks, metric=se.auroc, reps=pr.reps, alpha=pr.alpha, seed=pr.seed)
            _, sens, spec = youden(y, s, self.frozen.thresholds[name])
            out[name] = {
                "threshold": self.frozen.thresholds[name],
                "auroc": round(ci.point, 6),
                "auroc_ci95": [round(ci.lo, 6), round(ci.hi, 6)],
                "bootstrap_valid_reps": ci.n_valid,
                "sensitivity": round(sens, 6),
                "specificity": round(spec, 6),
            }
        return out


def preregistration(frozen: Frozen, proto: CalibrationProtocol) -> dict[str, Any]:
    """What gets committed before the held-out region is opened (mirrors ``p03_protocol``)."""
    return {
        "schema": PREREG_SCHEMA,
        "frozen_sha256": frozen.frozen_sha256,
        "protocol_hash": proto.protocol_hash,
        "thresholds": dict(sorted(frozen.thresholds.items())),
        "calibration_region": proto.calibration_region,
        "held_out_region": proto.held_out_region,
        "label_source": proto.label_source,
        "calibration_blocks": len(frozen.cal_blocks),
        "metrics": list(METRICS),
        "pass_rules": list(PASS_RULES),
        "calibration_status": CALIBRATION_STATUS,
        "base_config_hash": proto.base_config.config_hash,
    }


def score_held_out(
    frozen: Frozen,
    proto: CalibrationProtocol,
    cal: Sequence[LabelledPlot],
    expected_frozen_sha256: str,
    load_held: Callable[[], Sequence[LabelledPlot]],
) -> dict[str, Any]:
    """Open the held-out region only if the frozen record matches the pre-registered hash."""
    frozen.verify()
    if frozen.frozen_sha256 != expected_frozen_sha256:
        raise CalibrationLeakageError(
            "frozen thresholds differ from the pre-registered hash; held-out region not opened"
        )
    return HoldoutScorer(frozen, proto).score(cal, list(load_held()))


def _split_counts(plots: Sequence[LabelledPlot]) -> dict[str, int]:
    return {
        "plots": len(plots),
        "blocks": len({p.block_r7 for p in plots}),
        "positives": sum(p.label for p in plots),
    }


def run_calibration(
    proto: CalibrationProtocol | None = None, plots: Sequence[LabelledPlot] | None = None
) -> dict[str, Any]:
    proto = proto or CalibrationProtocol()
    plots = list(plots) if plots is not None else synthetic_labelled_plots(proto)
    mask = split_blocks(plots, proto)
    cal = [p for p, m in zip(plots, mask, strict=True) if m]
    held = [p for p, m in zip(plots, mask, strict=True) if not m]
    assert_disjoint(cal, held)
    frozen = calibrate(cal, proto)
    prereg = preregistration(frozen, proto)
    cal_y = [p.label for p in cal]
    cal_j = {
        n: round(youden(cal_y, [s(p, proto.base_config) for p in cal], frozen.thresholds[n])[0], 6)
        for n, (s, _) in TARGETS.items()
    }
    holdout = score_held_out(frozen, proto, cal, str(prereg["frozen_sha256"]), lambda: held)
    proposed = replace(
        proto.base_config,
        hansen_loss_red_ha=frozen.thresholds["hansen_loss_red_ha"],
        aef_cos_delta_amber_p95=frozen.thresholds["aef_cos_delta_amber_p95"],
    )
    return {
        "schema": SCHEMA,
        "calibration_status": CALIBRATION_STATUS,
        "data_mode": "synthetic",
        "protocol": proto.as_dict(),
        "protocol_hash": proto.protocol_hash,
        "frozen_sha256": frozen.frozen_sha256,
        "preregistration": prereg,
        "splits": {
            "calibration": {"region": proto.calibration_region, **_split_counts(cal)},
            "held_out": {"region": proto.held_out_region, **_split_counts(held)},
            "shared_blocks": 0,
        },
        "calibration_youden_j": cal_j,
        "held_out": holdout,
        "base_config_hash": proto.base_config.config_hash,
        "proposed_thresholds": frozen.thresholds,
        "proposed_config_hash": proposed.config_hash,
        "note": "Synthetic labelled plots: this checks the harness, not the thresholds. No hand-labelled "
        "cocoa plots exist yet; the committed data/config/p05_triage_config.json keeps its placeholders.",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="p05-calibration")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--prereg-out", type=Path, help="write the pre-registration record alone")
    a = ap.parse_args(argv)
    report = run_calibration()
    if a.prereg_out:
        prereg = json.dumps(report["preregistration"], indent=2, sort_keys=True) + "\n"
        a.prereg_out.write_text(prereg, encoding="utf-8")
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
