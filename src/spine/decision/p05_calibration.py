"""Product 05 threshold calibration harness (Decision context).

Follows the G-204 / Product 03 discipline: split by spatial block, choose on one side, freeze by
hash, open the other side once.

1. Each labelled plot carries an H3 res-7 block key. Whole blocks go to the calibration split or
   the held-out split (``survival_eval.block_split``), never both: a leakage guard refuses to score
   when the two block sets meet.
2. For each pre-registered target (the Hansen red area and the AlphaEarth detection threshold) the
   threshold that maximises Youden's J on the calibration split is chosen from a fixed grid.
3. The chosen thresholds, the protocol hash and the calibration block keys are frozen into
   ``frozen_sha256`` before any held-out row is read.
4. The held-out split is scored once: AUROC with a res-7 block-bootstrap 95 % interval
   (``survival_eval.block_bootstrap``) and sensitivity and specificity at the frozen threshold.

The proposed thresholds produce a candidate ``P05Config`` and its ``config_hash``; the committed
config is not changed. Everything here runs on synthetic labelled plots from
``synthetic_labelled_plots``, so ``calibration_status`` stays ``UNCONFIRMED_SYNTHETIC``: these
numbers check the harness, not the thresholds.

    python -m spine.decision.p05_calibration [--out report.json]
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

SCHEMA = "p05-calibration-report/1.0"
CALIBRATION_STATUS = "UNCONFIRMED_SYNTHETIC"
F64 = npt.NDArray[np.float64]


class CalibrationLeakageError(RuntimeError):
    """Calibration and held-out splits share a spatial block, or the frozen record was changed."""


@dataclass(frozen=True)
class LabelledPlot:
    plot_id: str
    block_r7: str
    forest2020_frac: float
    hansen_loss_ha_2021_2025: float
    aef_cos_delta_p95: float
    label: int  # 1 = synthetic truth: post-cut-off conversion of 2020 forest


@dataclass(frozen=True)
class CalibrationProtocol:
    seed: int = 20261207
    n_blocks: int = 48
    plots_per_block: int = 10
    cal_frac: float = 0.60
    frac_tol: float = 0.05
    share_tol: float = 0.05
    reps: int = 400
    alpha: float = 0.05
    loss_grid_ha: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5)
    delta_grid: tuple[float, ...] = (0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30)
    base_config: P05Config = field(default_factory=P05Config)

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
    """SYNTHETIC labelled plots with block-level clustering (deterministic). Not real plots."""
    rng = se.StableRng(proto.seed)
    out: list[LabelledPlot] = []
    for b in range(proto.n_blocks):
        digits = [(b // 7**k) % 7 for k in range(6)][::-1] + [b % 6]
        block = make_h3_cell(20 + b % 3, digits)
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


def split_blocks(plots: Sequence[LabelledPlot], proto: CalibrationProtocol) -> npt.NDArray[np.bool_]:
    """True = calibration split. Whole res-7 blocks only."""
    if any(h3_resolution(p.block_r7) != 7 for p in plots):
        raise ValueError("every plot needs a res-7 block key")
    return se.block_split(
        [p.block_r7 for p in plots],
        [p.label for p in plots],
        train_frac=proto.cal_frac,
        frac_tol=proto.frac_tol,
        share_tol=proto.share_tol,
        seed=proto.seed,
    )


def assert_disjoint(cal: Sequence[LabelledPlot], held: Sequence[LabelledPlot]) -> None:
    shared = {p.block_r7 for p in cal} & {p.block_r7 for p in held}
    if shared:
        raise CalibrationLeakageError(f"{len(shared)} res-7 blocks are in both splits")


def calibrate(cal: Sequence[LabelledPlot], proto: CalibrationProtocol) -> Frozen:
    """Choose every target's threshold on the calibration split only, then freeze."""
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
    cal_y = [p.label for p in cal]
    cal_j = {
        n: round(youden(cal_y, [s(p, proto.base_config) for p in cal], frozen.thresholds[n])[0], 6)
        for n, (s, _) in TARGETS.items()
    }
    holdout = HoldoutScorer(frozen, proto).score(cal, held)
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
        "splits": {
            "calibration": _split_counts(cal),
            "held_out": _split_counts(held),
            "shared_blocks": 0,
        },
        "calibration_youden_j": cal_j,
        "held_out": holdout,
        "base_config_hash": proto.base_config.config_hash,
        "proposed_thresholds": frozen.thresholds,
        "proposed_config_hash": proposed.config_hash,
        "note": "Synthetic labelled plots: this checks the harness, not the thresholds. The committed "
        "data/config/p05_triage_config.json is unchanged.",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="p05-calibration")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    text = json.dumps(run_calibration(), indent=2, sort_keys=True) + "\n"
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
