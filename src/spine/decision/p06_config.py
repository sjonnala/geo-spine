"""Product 06 pre-registered attribution configuration (Decision context).

The cone parameters, the triage thresholds and the pinned facility catalog release live in one
deterministic JSON document. Its SHA-256 over canonical JSON (sorted keys, no spaces, UTF-8) is
``config_hash``; every receipt carries it, so a widened cone or a new catalog release shows up as a
new hash.

``calibration_status`` stays ``UNCONFIRMED_SYNTHETIC``: the numbers below exercise the pipeline on
synthetic plumes and are not calibrated against labelled detections. They are placeholders for the
Director to confirm or replace.

The committed copy is ``data/config/p06_attribution_config.json``; a test keeps it equal to the
defaults and pins its hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from spine.compute.p06_attribution import ConeParams

SCHEMA = "p06-attribution-config/1.0"
CalibrationStatus = Literal["UNCONFIRMED_SYNTHETIC", "CALIBRATED"]


@dataclass(frozen=True)
class P06Config:
    # Cone kernel (spine.compute.p06_attribution); placeholders until calibrated.
    cone_half_angle_deg: float = 30.0
    max_fetch_km: float = 10.0
    decay_length_km: float = 3.0
    angular_sigma_frac: float = 0.5
    # Below this wind speed the direction is not trusted (board: < 1.5 m/s).
    low_wind_m_s: float = 1.5
    # Top normalised weight at or above this, with wind trusted, is high_likelihood.
    high_likelihood_min_weight: float = 0.70
    # The pinned facility catalog release this config was registered against (never "latest").
    facility_release_id: str = "fixture_p06_facilities_2026-12-07"
    calibration_status: CalibrationStatus = "UNCONFIRMED_SYNTHETIC"

    def __post_init__(self) -> None:
        self.cone().validate()
        if not 0.5 < self.high_likelihood_min_weight <= 1.0:
            raise ValueError("high_likelihood_min_weight must be in (0.5, 1]")
        if "latest" in self.facility_release_id.lower() or not self.facility_release_id:
            raise ValueError("facility_release_id must name a pinned release, never 'latest' (ADR-001)")

    def cone(self) -> ConeParams:
        return ConeParams(
            cone_half_angle_deg=self.cone_half_angle_deg,
            max_fetch_km=self.max_fetch_km,
            decay_length_km=self.decay_length_km,
            angular_sigma_frac=self.angular_sigma_frac,
            low_wind_m_s=self.low_wind_m_s,
        )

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
            "cone_half_angle_deg": self.cone_half_angle_deg,
            "max_fetch_km": self.max_fetch_km,
            "decay_length_km": self.decay_length_km,
            "low_wind_m_s": self.low_wind_m_s,
            "high_likelihood_min_weight": self.high_likelihood_min_weight,
        }


def config_from_dict(d: dict[str, Any]) -> P06Config:
    if d.get("schema") != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA}")
    body = {k: v for k, v in d.items() if k not in ("schema", "config_hash")}
    cfg = P06Config(**body)
    if "config_hash" in d and d["config_hash"] != cfg.config_hash:
        raise ValueError("config_hash does not match the config body: the pre-registration was edited")
    return cfg


def load_config(path: str | Path) -> P06Config:
    return config_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def config_document(cfg: P06Config | None = None) -> str:
    """The committed JSON form: the body plus its ``config_hash``, pretty-printed, sorted keys."""
    cfg = cfg or P06Config()
    return json.dumps({**cfg.as_dict(), "config_hash": cfg.config_hash}, indent=2, sort_keys=True) + "\n"
