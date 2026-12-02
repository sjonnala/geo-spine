"""Regenerate the SYNTHETIC Camp (2018) and Dixie (2021) fixtures for Product 03 (deterministic).

Nothing here is real data: no real structure, address or person, and no real AlphaEarth pixel.
Structure ids are ``SYN-CAMP-*`` / ``SYN-DIXIE-*``; H3 ids are structurally valid but synthetic.

Source files (each a pinned fixture "release" in tests/fixtures/releases_p03.fixture.yaml):

* p03/camp_spec_synthetic.json, p03/dixie/dixie_spec_synthetic.json: the generator parameters of a
  DINS-shaped structure table joined to AlphaEarth-shaped int8 64-D vectors (pre- and post-fire).
  Rows are generated from the spec at test time (23,624 + 3,841 rows are too big to commit), at the
  real record counts so the count gate runs as it will on the real layers. Dixie sits in its own
  folder so the training code never has a reason to look there.
* p03/prereg.json: the pre-registration (frozen model hash, metrics, pass rules), written after
  Camp training and before Dixie is generated.

Planted, so the tests know the right answers: roof, eaves and vents lower the loss odds; vents are
differentially missing (destroyed rows far more often), so the gate must drop them; windows and
propane distance do nothing; fence material does nothing but is more common in low-intensity blocks,
so a crude comparison looks protective and the block-stratified one must not.

Derived: p03/results_synthetic.json, memos/p03_camp_dixie_{memo.md,features.json}.
Run: ``make fixtures-p03``. CI regenerates and checks the committed files.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from spine.catalog.models import DatasetRelease
from spine.compute import embedding_delta as ed
from spine.compute.h3_bits import make_h3_cell
from spine.compute.survival_eval import F64, StableRng, sigmoid
from spine.decision.p03_config import P03Config
from spine.decision.p03_data import FireTable
from spine.decision.p03_evaluate import Evaluation, score_out_of_fire
from spine.decision.p03_flywheel import ItemEvidence, item_evidence, rank_mitigations
from spine.decision.p03_protocol import Training, preregistration, train
from spine.identity import dins
from spine.surface.p03_memo import P03Releases, build_memo, features_payload, results_payload
from spine.surface.p03_publication import k_anon_aggregate

ROOT = Path(__file__).resolve().parents[2]
GENERATED_AT = datetime(2026, 12, 2, tzinfo=UTC)
RETRIEVED_AT = "2026-12-02T00:00:00+00:00"
NOTE = (
    "SYNTHETIC fixture for CI. Not real CAL FIRE DINS or AlphaEarth data; no real structure, address or "
    "person."
)
P = "tests/fixtures/p03"
CAMP_SPEC = f"{P}/camp_spec_synthetic.json"
DIXIE_SPEC = f"{P}/dixie/dixie_spec_synthetic.json"
PREREG = f"{P}/prereg.json"
RESULTS = f"{P}/results_synthetic.json"
CATALOG = "tests/fixtures/releases_p03.fixture.yaml"
MEMO = "tests/fixtures/memos/p03_camp_dixie_memo.md"
FEATURES = "tests/fixtures/memos/p03_camp_dixie_features.json"
REL = P03Releases(
    camp_dins="fixture_calfire_dins_camp_2018-11-08",
    camp_aef="fixture_aef_camp_2017_2019",
    dixie_dins="fixture_calfire_dins_dixie_2021-07-13",
    dixie_aef="fixture_aef_dixie_2020_2022",
    protocol="fixture_p03_protocol_2026-12-02",
)

COMMON: dict[str, Any] = {
    "structure_category_shares": [
        ["Single Residence", 0.76],
        ["Multiple Residence", 0.06],
        ["Mixed Commercial/Residential", 0.03],
        ["Nonresidential Commercial", 0.07],
        ["Other Minor Structure", 0.08],
    ],
    "attributes": {
        "ROOFCONSTRUCTION": {"present": "Asphalt", "absent": "Wood", "prevalence": 0.75, "missing": 0.02},
        "EAVES": {"present": "Enclosed", "absent": "Unenclosed", "prevalence": 0.35, "missing": 0.08},
        "VENTSCREEN": {
            "present": 'Mesh Screen <= 1/8"',
            "absent": 'Mesh Screen > 1/8"',
            "prevalence": 0.30,
            "missing_destroyed": 0.35,
            "missing_no_damage": 0.05,
        },
        "WINDOWPANE": {"present": "Multi Pane", "absent": "Single Pane", "prevalence": 0.60, "missing": 0.03},
        "FENCEATTACHEDTOSTRUCTURE": {
            "present": "Non Combustible",
            "absent": "Combustible",
            "prevalence_logit": 0.6,
            "prevalence_intensity_slope": -1.5,
            "missing": 0.03,
        },
        "PROPANETANKDISTANCE": {"present": ">30'", "absent": "<30'", "prevalence": 0.60, "missing": 0.04},
    },
    "loss_logit": {
        "intensity": 1.5,
        "slope_per_deg": 0.04,
        "newer_code": -0.5,
        "ROOFCONSTRUCTION": -0.8,
        "EAVES": -0.6,
        "VENTSCREEN": -0.6,
        "WINDOWPANE": 0.0,
        "FENCEATTACHEDTOSTRUCTURE": 0.0,
        "PROPANETANKDISTANCE": 0.0,
    },
    "embedding": {"intensity_weight": 0.6, "slope_weight": 0.3, "noise": 0.5, "post_noise": 0.2,
                  "burn_shift": {"destroyed": 0.65, "partial": 0.45, "no_damage": 0.25, "intensity": 0.12}},
    "res8_child_weights": [0.34, 0.22, 0.16, 0.11, 0.08, 0.05, 0.04],
    "ndvi": {"base": -0.15, "intensity": -0.05, "destroyed": -0.06, "noise": 0.08},
    "year_built": {"placeholder_1900": 0.12, "blank": 0.02, "pre_code_range": [1940, 2007],
                   "newer_code_range": [2008, 2017]},
    "address_mismatch": 0.08,
}  # fmt: skip


def camp_spec() -> dict[str, Any]:
    return {
        "_fixture_note": NOTE,
        "fire": "camp",
        "seed": 2018,
        "base_cell": 20,
        "blocks": 420,
        "records": {"destroyed": 18804, "no_damage": 4066, "partial": 700, "inaccessible": 54},
        "newer_code_share": 0.10,
        "intensity_mean": 0.4,
        "aef_years": [2017, 2019],
        **COMMON,
    }


def dixie_spec() -> dict[str, Any]:
    return {
        "_fixture_note": NOTE,
        "fire": "dixie",
        "seed": 2021,
        "base_cell": 21,
        "blocks": 90,
        "records": {"destroyed": 1329, "no_damage": 2426, "partial": 70, "inaccessible": 16},
        "newer_code_share": 0.20,
        "intensity_mean": -0.2,
        "aef_years": [2020, 2022],
        **COMMON,
    }


def dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def source_files() -> dict[str, str]:
    return {CAMP_SPEC: dumps(camp_spec()), DIXIE_SPEC: dumps(dixie_spec())}


# --------------------------------------------------------------------------- table generation


def _unit(v: F64) -> F64:
    out: F64 = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return out


def _digits(b: int, n: int = 7) -> list[int]:
    out = []
    for _ in range(n):
        out.append(b % 7)
        b //= 7
    return out[::-1]


def table_from_spec(text: str) -> FireTable:
    s = json.loads(text)
    rng = StableRng(int(s["seed"]))
    rec = s["records"]
    n = rec["destroyed"] + rec["no_damage"] + rec["partial"] + rec["inaccessible"]
    nb = int(s["blocks"])
    # blocks: res-7 cells under one base cell; each structure falls in one of the block's 7 res-8 children
    z_b = s["intensity_mean"] + rng.normal(nb)
    slope_b = np.clip(8 + 6 * np.abs(rng.normal(nb)) + 2 * z_b, 0, 40)
    blk = rng.integers(nb, n)
    cw = np.cumsum(s["res8_child_weights"])
    child = np.minimum(np.searchsorted(cw / cw[-1], rng.random(n), side="right"), 6)
    block_ids = [make_h3_cell(int(s["base_cell"]), _digits(b)) for b in range(nb)]
    cell_ids = {
        (b, c): make_h3_cell(int(s["base_cell"]), [*_digits(b), c]) for b in range(nb) for c in range(7)
    }
    block7 = np.array([block_ids[b] for b in blk])
    cell8 = np.array([cell_ids[(int(b), int(c))] for b, c in zip(blk, child, strict=True)])
    z = z_b[blk]
    slope = np.clip(slope_b[blk] + 3 * rng.normal(n), 0, 45)
    newer = rng.random(n) < s["newer_code_share"]
    # attributes: present (1) / absent (0)
    attr_cfg: Mapping[str, Any] = s["attributes"]
    present: dict[str, F64] = {}
    for a, c in attr_cfg.items():
        if "prevalence_logit" in c:
            p = sigmoid(c["prevalence_logit"] + c["prevalence_intensity_slope"] * z)
        else:
            p = np.full(n, c["prevalence"])
        present[a] = (rng.random(n) < p).astype(np.float64)
    co = s["loss_logit"]
    u = rng.random(n)
    latent = (
        co["intensity"] * z
        + co["slope_per_deg"] * (slope - 15)
        + co["newer_code"] * newer
        + sum(co[a] * present[a] for a in attr_cfg)
        + np.log(u / (1 - u))
    )
    # exact counts: inaccessible at random, then rank the rest by latent loss
    order = rng.permutation(n)
    inacc = order[: rec["inaccessible"]]
    rest = order[rec["inaccessible"] :]
    rest = rest[np.argsort(-latent[rest], kind="stable")]
    damage = np.empty(n, dtype=object)
    damage[inacc] = dins.DAMAGE_DROP[0]
    nd, npart = rec["destroyed"], rec["partial"]
    damage[rest[:nd]] = dins.DAMAGE_DESTROYED
    part = rest[nd : nd + npart]
    damage[part] = np.array(dins.DAMAGE_PARTIAL, dtype=object)[rng.integers(3, len(part))]
    damage[rest[nd + npart :]] = dins.DAMAGE_NONE
    destroyed = damage == dins.DAMAGE_DESTROYED
    partial = np.isin(damage, list(dins.DAMAGE_PARTIAL))
    # attribute strings with missingness (vents: differential by outcome)
    attrs: dict[str, np.ndarray] = {}
    for a, c in attr_cfg.items():
        vals = np.where(present[a] == 1, c["present"], c["absent"]).astype(object)
        if "missing_destroyed" in c:
            pm = np.where(destroyed, c["missing_destroyed"], c["missing_no_damage"])
        else:
            pm = np.full(n, c["missing"])
        vals[rng.random(n) < pm] = "Unknown"
        attrs[a] = vals
    # categories
    cats = [name for name, _ in s["structure_category_shares"]]
    cum = np.cumsum([share for _, share in s["structure_category_shares"]])
    cat_idx = np.minimum(np.searchsorted(cum / cum[-1], rng.random(n), side="right"), len(cats) - 1)
    category = np.array([cats[i] for i in cat_idx], dtype=object)
    # year built: placeholder 1900 and blanks, otherwise by code era
    yc = s["year_built"]
    lo0, hi0 = yc["pre_code_range"]
    lo1, hi1 = yc["newer_code_range"]
    yr = np.where(newer, lo1 + rng.integers(hi1 - lo1 + 1, n), lo0 + rng.integers(hi0 - lo0 + 1, n))
    r = rng.random(n)
    year_raw = np.array(
        [None if rr < yc["blank"] else (1900 if rr < yc["blank"] + yc["placeholder_1900"] else int(v))
         for rr, v in zip(r, yr, strict=True)],
        dtype=object,
    )  # fmt: skip
    # AlphaEarth-shaped vectors: pre encodes block intensity and slope; post shifts toward "burned"
    e = s["embedding"]
    basis = _unit(rng.normal((4, ed.DIMS)))
    pre = _unit(
        basis[0]
        + e["intensity_weight"] * z[:, None] * basis[1]
        + e["slope_weight"] * ((slope - 15) / 10)[:, None] * basis[2]
        + e["noise"] * rng.normal((n, ed.DIMS)) / np.sqrt(ed.DIMS) * 4
    )
    bs = e["burn_shift"]
    shift = np.where(destroyed, bs["destroyed"], np.where(partial, bs["partial"], bs["no_damage"]))
    shift = shift + bs["intensity"] * z
    post = _unit(
        pre + shift[:, None] * basis[3] + e["post_noise"] * rng.normal((n, ed.DIMS)) / np.sqrt(ed.DIMS) * 4
    )
    nv = s["ndvi"]
    ndvi = nv["base"] + nv["intensity"] * z + nv["destroyed"] * destroyed + nv["noise"] * rng.normal(n)
    # addresses (in memory only; quality metric, never a feature, never written)
    num = 100 + rng.integers(9000, n)
    mism = rng.random(n) < s["address_mismatch"]
    site = tuple(f"{k} SYNTHETIC RIDGE RD" for k in num)
    parcel = tuple(f"{k + 2 if m else k} SYNTHETIC RIDGE ROAD" for k, m in zip(num, mism, strict=True))
    tag = str(s["fire"]).upper()
    return FireTable(
        fire=str(s["fire"]),
        ids=np.array([f"SYN-{tag}-{i:06d}" for i in range(1, n + 1)]),
        damage=damage,
        category=category,
        block7=block7,
        cell8=cell8,
        year_raw=year_raw,
        slope_deg=slope,
        q_pre=ed.quantize(pre),
        q_post=ed.quantize(post),
        ndvi_delta=ndvi,
        attrs=attrs,
        site_address=site,
        parcel_address=parcel,
    )


# --------------------------------------------------------------------------- catalog

RELEASES = (
    (
        REL.camp_dins,
        "fixture_calfire_dins",
        "2018-11-08",
        CAMP_SPEC,
        "DINS-shaped Camp structure table spec.",
    ),
    (REL.camp_aef, "fixture_google_aef", "2019", CAMP_SPEC, "AlphaEarth-shaped Camp vectors (same spec)."),
    (
        REL.dixie_dins,
        "fixture_calfire_dins",
        "2021-07-13",
        DIXIE_SPEC,
        "DINS-shaped Dixie structure table spec.",
    ),
    (REL.dixie_aef, "fixture_google_aef", "2022", DIXIE_SPEC, "AlphaEarth-shaped Dixie vectors (same spec)."),
    (REL.protocol, "fixture_p03_protocol", "2026-12-02", PREREG, "Pre-registration written before Dixie."),
)


def releases_yaml(files: Mapping[str, str]) -> str:
    rows = []
    for rid, src, vintage, path, note in RELEASES:
        rows.append(
            {
                "release_id": rid,
                "source_id": src,
                "vintage": vintage,
                "url": f"fixture://{path}",
                "sha256": hashlib.sha256(files[path].encode("utf-8")).hexdigest(),
                "license_spdx": "LicenseRef-fixture-mirrors-CC-BY-4.0",
                "license_class": "permissive",
                "commercial_ok": True,
                "retrieved_at": RETRIEVED_AT,
                "status": "pinned",
                "notes": f"SYNTHETIC {note}",
            }
        )
    header = (
        "# SYNTHETIC Product 03 fixture catalog for CI. Regenerate with `make fixtures-p03`; do not "
        "hand-edit.\n"
    )
    body: str = yaml.safe_dump({"releases": rows}, sort_keys=False, allow_unicode=True)
    return header + body


def load_catalog_text(text: str) -> dict[str, DatasetRelease]:
    raw: Any = yaml.safe_load(text)
    return {r["release_id"]: DatasetRelease.model_validate(r) for r in raw["releases"]}


# --------------------------------------------------------------------------- pipeline


def run(sources: Mapping[str, str], cfg: P03Config | None = None) -> tuple[
    Training, dict[str, object], Evaluation, tuple[ItemEvidence, ...]
]:  # fmt: skip
    """Camp only -> freeze -> pre-register -> open Dixie once -> evaluate -> flywheel."""
    cfg = cfg or P03Config()
    training = train(table_from_spec(sources[CAMP_SPEC]), cfg)
    prereg = preregistration(training.model, cfg)
    ev = score_out_of_fire(
        training, str(prereg["frozen_model_sha256"]), lambda: table_from_spec(sources[DIXIE_SPEC]), cfg
    )
    evidence = item_evidence(
        training.prepared, ev.test, training.model.year_fill, set(training.model.gate_excluded), cfg
    )
    return training, prereg, ev, rank_mitigations(evidence)


def build_all(cfg: P03Config | None = None) -> dict[str, str]:
    cfg = cfg or P03Config()
    sources = source_files()
    training, prereg, ev, ranked = run(sources, cfg)
    files = {**sources, PREREG: dumps({"_fixture_note": NOTE, **prereg})}
    rel_text = releases_yaml(files)
    load_catalog_text(rel_text)  # validates every row
    pub = k_anon_aggregate(list(ev.test.cell8), list(ev.test.y), k_min=cfg.k_min, policy=cfg.publication)
    memo, findings = build_memo(training, ev, ranked, pub, REL, cfg, GENERATED_AT)
    if findings:
        raise SystemExit(f"P03 memo failed grounding: {findings}")
    files[CATALOG] = rel_text
    files[RESULTS] = dumps({"_fixture_note": NOTE, **results_payload(training, ev, ranked, pub)})
    files[MEMO] = memo.body_md
    files[FEATURES] = dumps(features_payload(training, ev, ranked, pub, REL, cfg))
    return files


def main(argv: list[str] | None = None) -> int:
    for rel_path, text in build_all().items():
        p = ROOT / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        print(f"wrote {rel_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
