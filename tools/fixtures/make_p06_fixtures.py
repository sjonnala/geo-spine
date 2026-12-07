"""Regenerate the SYNTHETIC Product 06 fixtures (deterministic, stdlib only).

Nothing here is real data: no real facility, operator, plume or wind record. Facility ids are
``SYN-GHGRP-*`` and plume ids ``SYN-P06-*``; the rows follow the field shapes of an EPA GHGRP
facility table and a Carbon Mapper style plume list but describe nothing that exists. Positions are
placed by bearing and distance from each plume so every evidence level and geometry case is covered:
a single upwind source, two sources sharing the weight, a dominant source across the 355/5 degree
wrap, an empty cone, a low-wind plume, a high-latitude case and an equatorial case.

Written:
* tests/fixtures/p06/facilities_synthetic.json: the facility catalog, naming its pinned release.
* tests/fixtures/p06/plumes_synthetic.json: the plume observations with wind.
* tests/fixtures/releases_p06.fixture.yaml: the pinned release with the catalog file's SHA-256.
* data/config/p06_attribution_config.json: the pre-registered config (defaults) with its hash.

Run: ``make fixtures-p06``. A test regenerates in memory and compares with the committed files.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

from spine.decision.p06_config import P06Config, config_document

ROOT = Path(__file__).resolve().parents[2]
FX = ROOT / "tests" / "fixtures" / "p06"
RELEASE_ID = "fixture_p06_facilities_2026-12-07"


def offset(lon: float, lat: float, bearing_deg: float, km: float) -> tuple[float, float]:
    """A point ``km`` from (lon, lat) along ``bearing_deg`` (local flat approximation, 6 dp)."""
    b = math.radians(bearing_deg)
    dlat = km * math.cos(b) / 110.574
    dlon = km * math.sin(b) / (111.320 * math.cos(math.radians(lat)))
    return round(lon + dlon, 6), round(lat + dlat, 6)


# plume id: (lon, lat, wind_from_deg, wind_speed_m_s, emission_rate_kg_hr)
PLUMES: dict[str, tuple[float, float, float, float, float | None]] = {
    "SYN-P06-001": (-102.300, 31.850, 270.0, 5.2, 410.0),  # one upwind source -> high_likelihood
    "SYN-P06-002": (-102.200, 31.900, 180.0, 4.1, 655.0),  # two near-equal sources -> ambiguous
    "SYN-P06-003": (-102.050, 31.950, 90.0, 6.3, 220.0),  # nothing upwind -> unattributed
    "SYN-P06-004": (-102.297, 31.851, 270.0, 0.8, 120.0),  # low wind -> low_wind_unreliable
    "SYN-P06-005": (-102.450, 31.780, 355.0, 3.4, 980.0),  # 355/5 wrap, dominant source
    "SYN-P06-006": (-148.500, 70.250, 45.0, 7.5, 1500.0),  # high latitude, one source
    "SYN-P06-007": (9.400, 0.400, 200.0, 2.9, None),  # equatorial, one source, no rate
}

# facility id: (plume it is placed from, bearing from that plume, km, sector, reported t CO2e)
PLACED: dict[str, tuple[str, float, float, str, float]] = {
    "SYN-GHGRP-1000101": ("SYN-P06-001", 271.0, 2.1, "natural_gas_compressor_station", 81250.0),
    "SYN-GHGRP-1000202": ("SYN-P06-002", 186.0, 2.0, "natural_gas_processing", 142300.0),
    "SYN-GHGRP-1000203": ("SYN-P06-002", 174.0, 2.05, "natural_gas_processing", 98400.0),
    "SYN-GHGRP-1000304": ("SYN-P06-003", 270.0, 6.0, "landfill", 55100.0),
    "SYN-GHGRP-1000505": ("SYN-P06-005", 5.0, 1.6, "oil_production_tank_battery", 31900.0),
    "SYN-GHGRP-1000506": ("SYN-P06-005", 338.0, 7.5, "natural_gas_compressor_station", 67200.0),
    "SYN-GHGRP-1000607": ("SYN-P06-006", 47.0, 3.0, "oil_and_gas_gathering", 210500.0),
    "SYN-GHGRP-1000708": ("SYN-P06-007", 196.0, 4.0, "liquefied_natural_gas_terminal", 402000.0),
    "SYN-GHGRP-1000909": ("SYN-P06-002", 20.0, 3.0, "coal_mine_vent", 175000.0),
}


def facilities() -> dict[str, Any]:
    rows = []
    for fid, (pid, bearing, km, sector, rep) in sorted(PLACED.items()):
        lon0, lat0 = PLUMES[pid][:2]
        lon, lat = offset(lon0, lat0, bearing, km)
        rows.append(
            {
                "facility_id": fid,
                "facility_name": f"SYNTHETIC {sector.replace('_', ' ').upper()}",
                "latitude": lat,
                "longitude": lon,
                "sector": sector,
                "reported_t_co2e": rep,
                "reporting_year": 2025,
            }
        )
    return {
        "_note": "SYNTHETIC facility catalog for Product 06 tests. Describes no real facility.",
        "release_id": RELEASE_ID,
        "schema_model": "EPA GHGRP facility table fields (synthetic values)",
        "facilities": rows,
    }


def plumes() -> dict[str, Any]:
    rows = []
    for pid, (lon, lat, wfrom, ws, rate) in sorted(PLUMES.items()):
        row: dict[str, Any] = {
            "plume_id": pid,
            "lon": lon,
            "lat": lat,
            "wind_from_deg": wfrom,
            "wind_speed_m_s": ws,
            "observed_at_utc": "2026-12-01T17:30:00Z",
        }
        if rate is not None:
            row["emission_rate_kg_hr"] = rate
        rows.append(row)
    return {
        "_note": "SYNTHETIC plume observations with wind for Product 06 tests. Not real detections.",
        "data_mode": "synthetic",
        "plumes": rows,
    }


def dump(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def release_yaml(facilities_text: str) -> str:
    sha = hashlib.sha256(facilities_text.encode("utf-8")).hexdigest()
    return (
        "# SYNTHETIC Product 06 fixture catalog for CI. "
        "Regenerate with `make fixtures-p06`; do not hand-edit.\n"
        "releases:\n"
        f"- release_id: {RELEASE_ID}\n"
        "  source_id: fixture_p06_facility_registry\n"
        "  vintage: '2026-12-07'\n"
        "  url: fixture://tests/fixtures/p06/facilities_synthetic.json\n"
        f"  sha256: {sha}\n"
        "  license_spdx: LicenseRef-fixture-synthetic\n"
        "  license_class: permissive\n"
        "  commercial_ok: true\n"
        "  retrieved_at: '2026-12-07T00:00:00+00:00'\n"
        "  status: pinned\n"
        "  notes: SYNTHETIC GHGRP-shaped facility catalog for Product 06 (no real facility).\n"
    )


def outputs() -> dict[Path, str]:
    fac = dump(facilities())
    return {
        FX / "facilities_synthetic.json": fac,
        FX / "plumes_synthetic.json": dump(plumes()),
        ROOT / "tests" / "fixtures" / "releases_p06.fixture.yaml": release_yaml(fac),
        ROOT / "data" / "config" / "p06_attribution_config.json": config_document(P06Config()),
    }


def main() -> int:
    for path, text in outputs().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
