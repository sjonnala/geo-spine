"""Regenerate the SYNTHETIC Product 05 fixtures (deterministic).

Nothing here is real data: no real plot, producer, address or pixel. Plot ids are ``SYN-P05-*``;
coordinates sit in cocoa regions of Cote d'Ivoire and Ghana but describe no actual field. No
``ProducerName`` appears in any committed file (board ruling 5): tests inject a sentinel name at
run time and check it never leaks.

Written:
* tests/fixtures/p05/plots_synthetic.geojson: 7 cocoa plots (polygons, a point, an Art. 4a(5)
  address-only record and one plot with no layer data), planted to cover every triage branch.
* tests/fixtures/p05/layers_synthetic.json: per-plot layer summaries computed from synthetic JRC,
  Hansen and raw int8 AlphaEarth pixels through ``spine.compute.p05_layers.summarise_plot``, so the
  numbers come out of the shared G-204 kernel, not typed in.
* data/config/p05_triage_config.json: the pre-registered triage config (defaults) with its hash.

Run: ``make fixtures-p05``. A test regenerates in memory and compares with the committed files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from spine.compute.embedding_delta import DIMS, quantize
from spine.compute.p05_layers import summarise_plot
from spine.decision.p05_config import P05Config

ROOT = Path(__file__).resolve().parents[2]
FX = ROOT / "tests" / "fixtures" / "p05"
SEED = 20261207
HANSEN_PX_HA = 0.0769  # ~1 arc-second pixel near 6-7 degrees N


def square(lon0: float, lat0: float, side: float) -> list[list[float]]:
    return [
        [lon0, lat0],
        [round(lon0 + side, 6), lat0],
        [round(lon0 + side, 6), round(lat0 + side, 6)],
        [lon0, round(lat0 + side, 6)],
        [lon0, lat0],
    ]


def _poly(pid: str, country: str, lon: float, lat: float, side: float) -> dict[str, Any]:
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [square(lon, lat, side)]},
        "properties": {"PlotId": pid, "ProducerCountry": country, "ProductionPlace": "SYNTHETIC"},
    }


def plots() -> dict[str, Any]:
    feats = [
        _poly("SYN-P05-CI-001", "CI", -5.512, 6.801, 0.003),
        _poly("SYN-P05-CI-002", "CI", -5.498, 6.812, 0.0028),
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [-1.623, 6.684]},
            "properties": {"PlotId": "SYN-P05-GH-003", "ProducerCountry": "GH", "Area": 2.5},
        },
        _poly("SYN-P05-GH-004", "GH", -1.641, 6.702, 0.0025),
        _poly("SYN-P05-CI-005", "CI", -5.531, 6.825, 0.0022),
        {
            "type": "Feature",
            "geometry": None,
            "properties": {
                "PlotId": "SYN-P05-GH-006",
                "ProducerCountry": "GH",
                "OperatorCategory": "micro_small_primary",
                "PostalAddress": "SYNTHETIC POSTAL ADDRESS",
            },
        },
        _poly("SYN-P05-CI-007", "CI", -5.545, 6.790, 0.002),
    ]
    return {"type": "FeatureCollection", "features": feats}


def _aef(
    rng: np.random.Generator, n: int, change: float
) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.int8]]:
    """Raw int8 pre/post pixels; ``change`` mixes in an unrelated direction (0 = same surface)."""
    base = rng.normal(size=(1, DIMS))
    other = rng.normal(size=(1, DIMS))
    pre = base + 0.05 * rng.normal(size=(n, DIMS))
    post = (1 - change) * base + change * other + 0.05 * rng.normal(size=(n, DIMS))
    norm = np.linalg.norm
    return (
        quantize(pre / norm(pre, axis=1, keepdims=True)),
        quantize(post / norm(post, axis=1, keepdims=True)),
    )


# plot id: (forest share, Hansen pixels lost in 2021..2025, pixels lost in 2020, AEF change mix)
PLANTED: dict[str, tuple[float, int, int, float]] = {
    "SYN-P05-CI-001": (0.70, 0, 3, 0.02),  # green: forest, loss only in 2020 (pre cut-off)
    "SYN-P05-CI-002": (0.82, 18, 0, 0.60),  # red: forest + loss + surface change agree
    "SYN-P05-GH-003": (0.40, 0, 0, 0.60),  # amber: surface change only, never red alone
    "SYN-P05-GH-004": (0.75, 12, 0, 0.02),  # amber: Hansen loss, no AEF change -> disagree
    "SYN-P05-CI-005": (0.02, 4, 0, 0.10),  # amber: loss where JRC saw no forest in 2020
}


def layers() -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    out: dict[str, Any] = {}
    for pid, (forest, lost, lost2020, change) in PLANTED.items():
        n_jrc, n_hansen, n_aef = 400, 160, 400
        jrc = np.zeros(n_jrc)
        jrc[: int(round(forest * n_jrc))] = 1.0
        ly = np.zeros(n_hansen, dtype=np.int16)
        ly[:lost] = rng.integers(21, 26, size=lost)
        ly[lost : lost + lost2020] = 20
        pre, post = _aef(rng, n_aef, change)
        pre[:3, 0] = -128  # a few NoData pixels: masked, never averaged
        s = summarise_plot(jrc, ly, HANSEN_PX_HA, pre, post)
        out[pid] = s.as_dict()
    return {"data_mode": "synthetic", "seed": SEED, "plots": out}


def dump(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def config_doc() -> dict[str, Any]:
    cfg = P05Config()
    return {**cfg.as_dict(), "config_hash": cfg.config_hash}


def outputs() -> dict[Path, str]:
    return {
        FX / "plots_synthetic.geojson": dump(plots()),
        FX / "layers_synthetic.json": dump(layers()),
        ROOT / "data" / "config" / "p05_triage_config.json": dump(config_doc()),
    }


def main() -> int:
    for path, text in outputs().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
