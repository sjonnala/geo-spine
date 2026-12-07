"""Product 05 pre-registered triage configuration (Decision context, board rulings 3, 4 and 6).

The thresholds, the dataset pins and the launch profile live in one deterministic JSON document.
Its SHA-256 over canonical JSON (sorted keys, no spaces, UTF-8) is ``config_hash``; every receipt
carries it, so a changed threshold or a JRC V3 -> V4 swap is visible as a new hash.

``calibration_status`` stays ``UNCONFIRMED_SYNTHETIC`` until real labelled plots are scored with
G-204's freeze-hash-score-once harness. The default numbers below are placeholders chosen to
exercise the pipeline on synthetic plots; they are not calibrated.

The committed copy is ``data/config/p05_triage_config.json``; a test keeps it equal to the defaults.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from spine.compute.p05_preflight import COMMODITIES

SCHEMA = "p05-triage-config/1.0"
CalibrationStatus = Literal["UNCONFIRMED_SYNTHETIC", "CALIBRATED"]


@dataclass(frozen=True)
class LayerPins:
    """Board ruling 3: JRC GFC2020 pinned at V3, structured so V4 swaps in by changing one field."""

    jrc_gfc2020_version: str = "V3"
    jrc_gfc2020_citation: str = "Bourgoin et al. (2025), JRC Global Forest Cover 2020, V3"
    hansen_gfc_version: str = "v1.13"
    hansen_loss_years: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025)
    aef_version: str = "v1"
    aef_baseline_year: int = 2020
    aef_compare_year: int = 2025
    sentinel2_product: str = "L2A"


@dataclass(frozen=True)
class LaunchProfile:
    """Board ruling 6: the default launch slice. The validator itself accepts all 7 commodities."""

    name: str = "cocoa-CI-GH"
    commodities: tuple[str, ...] = ("cocoa",)
    producer_countries: tuple[str, ...] = ("CI", "GH")


@dataclass(frozen=True)
class P05Config:
    # Board ruling 4: pre-registered thresholds, placeholders until calibrated.
    forest2020_min_frac: float = 0.10  # JRC forest share at or above this = "forest at 2020"
    hansen_loss_red_ha: float = 0.5  # post-cut-off loss at or above this, with forest, can be red
    hansen_loss_review_ha: float = 0.0  # any loss above this goes to human review (amber)
    aef_cos_delta_amber_p95: float = 0.15  # surface-change detection threshold (amber only)
    # Board ruling 2: any cross-layer disagreement routes to amber. With this on, red also needs the
    # AlphaEarth delta to agree; Hansen loss with no surface change is a disagreement.
    red_requires_delta_agreement: bool = True
    calibration_status: CalibrationStatus = "UNCONFIRMED_SYNTHETIC"
    layers: LayerPins = field(default_factory=LayerPins)
    launch_profile: LaunchProfile = field(default_factory=LaunchProfile)

    def __post_init__(self) -> None:
        if not 0.0 < self.forest2020_min_frac <= 1.0:
            raise ValueError("forest2020_min_frac must be in (0, 1]")
        if not 0.0 <= self.hansen_loss_review_ha < self.hansen_loss_red_ha:
            raise ValueError("need 0 <= hansen_loss_review_ha < hansen_loss_red_ha")
        if not 0.0 < self.aef_cos_delta_amber_p95 < 2.0:
            raise ValueError("aef_cos_delta_amber_p95 must be in (0, 2)")
        if any(c not in COMMODITIES for c in self.launch_profile.commodities):
            raise ValueError("launch profile names an unknown commodity")
        if self.layers.jrc_gfc2020_version not in ("V3", "V4"):
            raise ValueError("JRC GFC2020 version must be V3 or V4")

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema"] = SCHEMA
        return d

    def canonical_json(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @property
    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def thresholds(self) -> dict[str, float]:
        return {
            "forest2020_min_frac": self.forest2020_min_frac,
            "hansen_loss_red_ha": self.hansen_loss_red_ha,
            "hansen_loss_review_ha": self.hansen_loss_review_ha,
            "aef_cos_delta_amber_p95": self.aef_cos_delta_amber_p95,
        }


def config_from_dict(d: dict[str, Any]) -> P05Config:
    if d.get("schema") != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA}")
    body = {k: v for k, v in d.items() if k not in ("schema", "config_hash")}
    layers = dict(body.pop("layers"))
    profile = dict(body.pop("launch_profile"))
    layers["hansen_loss_years"] = tuple(layers["hansen_loss_years"])
    profile["commodities"] = tuple(profile["commodities"])
    profile["producer_countries"] = tuple(profile["producer_countries"])
    cfg = P05Config(**body, layers=LayerPins(**layers), launch_profile=LaunchProfile(**profile))
    if "config_hash" in d and d["config_hash"] != cfg.config_hash:
        raise ValueError("config_hash does not match the config body: the pre-registration was edited")
    return cfg


def load_config(path: str | Path) -> P05Config:
    return config_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
