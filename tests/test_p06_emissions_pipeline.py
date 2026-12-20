"""Product 06 pipeline: triage levels, the Product 05 grounding contract on attribution memos,
release blocking, the forbidden legal-verdict scan, the deterministic receipt, the config
pre-registration and the CLI. Synthetic plumes and facilities only."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from spine.catalog.releases import load_catalog
from spine.compute.p06_attribution import (
    Facility,
    FacilityCatalog,
    Plume,
    attribute,
    load_facility_catalog,
    plume_from_dict,
)
from spine.decision import p06_triage as tr
from spine.decision.p05_grounding import ground_memo
from spine.decision.p06_config import P06Config, config_document, config_from_dict, load_config
from spine.surface import p06_receipt as rc
from spine.surface.p05_receipt import canonical, receipt_hash
from spine.surface.p06_cli import run

ROOT = Path(__file__).resolve().parents[1]
FX = ROOT / "tests" / "fixtures" / "p06"
PLUMES = FX / "plumes_synthetic.json"
FACILITIES = FX / "facilities_synthetic.json"
RELEASES = ROOT / "tests" / "fixtures" / "releases_p06.fixture.yaml"
CONFIG = ROOT / "data" / "config" / "p06_attribution_config.json"
TS = datetime(2026, 12, 7, tzinfo=UTC)
# Pre-registration: the default config's hash. Changing a threshold or the catalog pin changes it.
PINNED_CONFIG_HASH = "7d478557aa9fb23622806848c0046163911d64bd8db82d0a23a10e351d0ca56d"

EXPECTED = {
    "SYN-P06-001": ("high_likelihood", ["single_candidate_in_cone"]),
    "SYN-P06-002": ("ambiguous_multi_source", ["weight_shared_between_candidates"]),
    "SYN-P06-003": ("unattributed", ["no_facility_in_cone"]),
    "SYN-P06-004": ("low_wind_unreliable", ["low_wind_direction_untrusted"]),
    "SYN-P06-005": ("high_likelihood", ["dominant_candidate"]),
    "SYN-P06-006": ("high_likelihood", ["single_candidate_in_cone"]),
    "SYN-P06-007": ("high_likelihood", ["single_candidate_in_cone"]),
}


def _catalog() -> FacilityCatalog:
    return load_facility_catalog(FACILITIES, load_catalog(RELEASES))


def _receipt(raw: bytes | None = None, cfg: P06Config | None = None, **kw: Any) -> dict[str, Any]:
    raw = PLUMES.read_bytes() if raw is None else raw
    return rc.build_receipt(raw, kw.pop("catalog", _catalog()), cfg or P06Config(), generated_at=TS, **kw)


def _by_id(r: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {p["plume_id"]: p for p in r["plumes"]}


# --- triage levels -----------------------------------------------------------------------------------


def test_fixture_covers_every_level_with_planted_reasons() -> None:
    r = _receipt()
    assert r["release_status"] == "RELEASED"
    got = {pid: (p["triage"]["status"], p["triage"]["reasons"]) for pid, p in _by_id(r).items()}
    assert got == {k: (s, list(rs)) for k, (s, rs) in EXPECTED.items()}
    assert r["summary"] == {
        "high_likelihood": 4,
        "ambiguous_multi_source": 1,
        "unattributed": 1,
        "low_wind_unreliable": 1,
    }
    assert set(r["summary"]) == set(tr.STATUSES)


def test_single_vs_multi_source_and_weights() -> None:
    p = _by_id(_receipt())
    single = p["SYN-P06-001"]["attribution"]
    multi = p["SYN-P06-002"]["attribution"]
    dominant = p["SYN-P06-005"]["attribution"]
    assert [c["weight"] for c in single["candidates"]] == [1.0]
    assert len(multi["candidates"]) == 2 and multi["candidates"][0]["weight"] < 0.7
    assert dominant["candidates"][0]["weight"] >= 0.7 and len(dominant["candidates"]) == 2
    for a in (single, multi, dominant):
        assert sum(c["weight"] for c in a["candidates"]) == pytest.approx(1.0, abs=1e-5)


def test_unattributed_plume_names_nearest_out_of_cone() -> None:
    p = _by_id(_receipt())["SYN-P06-003"]
    assert p["attribution"]["candidates"] == []
    near = p["attribution"]["nearest_out_of_cone"]
    assert near is not None and near["in_cone"] is False
    assert near["facility_id"] in p["memo"]["text"]


def test_low_wind_overrides_a_clear_candidate() -> None:
    p = _by_id(_receipt())["SYN-P06-004"]
    assert p["attribution"]["diagnostics"]["wind_direction_uncertain"] is True
    assert len(p["attribution"]["candidates"]) == 1  # still reported, never preferred
    assert p["triage"]["status"] == "low_wind_unreliable"


def test_high_likelihood_threshold_is_the_config_value() -> None:
    plume = Plume("T", -102.2, 31.9, wind_from_deg=180.0, wind_speed_m_s=4.0)
    facs = [Facility("A", -102.2, 31.88, "x"), Facility("B", -102.2, 31.86, "x")]
    att = attribute(plume, facs)
    top = att.candidates[0].weight
    assert 0.5 < top < 1.0
    at_bar = P06Config(high_likelihood_min_weight=round(top - 1e-6, 6))
    above = P06Config(high_likelihood_min_weight=min(1.0, round(top + 1e-3, 6)))
    assert tr.triage_plume(att, at_bar).status == "high_likelihood"
    assert tr.triage_plume(att, above).status == "ambiguous_multi_source"


# --- grounding (ADR-004 via the unchanged Product 05 verifier) ----------------------------------------


def test_every_released_memo_is_grounded_and_cites_facts() -> None:
    for p in _receipt()["plumes"]:
        assert p["memo"]["grounding"] == {"passed": True, "failures": []}
        assert "{f:wind_speed_m_s}" in p["memo"]["text"]


def _att_tri(pid: str) -> tuple[Any, Any]:
    cat = _catalog()
    doc = json.loads(PLUMES.read_text(encoding="utf-8"))
    plume = plume_from_dict(next(x for x in doc["plumes"] if x["plume_id"] == pid))
    att = attribute(plume, cat.facilities, P06Config().cone())
    return att, tr.triage_plume(att, P06Config())


def test_same_sentence_rule_and_precision() -> None:
    att, tri = _att_tri("SYN-P06-002")
    memo = tr.build_memo(att, tri)
    assert tr.ground(memo, att, tri).passed
    # A changed figure fails even with its citation in place.
    bad = memo.replace("2.01 km {f:c1_distance_km}", "2.51 km {f:c1_distance_km}")
    assert bad != memo and not tr.ground(bad, att, tri).passed
    # A number moved away from its citation into another sentence fails.
    moved = memo.replace(" km {f:c1_distance_km} upwind", " km upwind") + " See {f:c1_distance_km}."
    assert not tr.ground(moved, att, tri).passed
    # An unknown fact id fails.
    assert not tr.ground(memo + " Spread is 3 {f:no_such_fact}.", att, tri).passed


def test_identifier_digits_exempt_but_stray_numbers_fail() -> None:
    att, tri = _att_tri("SYN-P06-001")
    memo = tr.build_memo(att, tri)
    ids = tr.memo_identifiers(att)
    assert any(ch.isdigit() for ch in ids[1])
    assert tr.ground(memo, att, tri).passed
    # Without the identifier allow-list the same memo fails on the digits inside the ids.
    assert not ground_memo(memo, tri.facts, tr.P06_CONSTANTS).passed
    # A stray number next to an allowed id still fails.
    stray = memo.replace(f"candidate {ids[1]} lies", f"candidate {ids[1]} 7 lies")
    assert stray != memo and not tr.ground(stray, att, tri).passed


def test_grounding_failure_blocks_release(monkeypatch: pytest.MonkeyPatch) -> None:
    real = rc.build_memo
    monkeypatch.setattr(rc, "build_memo", lambda a, t: real(a, t) + " The plume was 99 kg/hr.")
    r = _receipt()
    assert r["release_status"] == "BLOCKED_GROUNDING"
    assert all(p["memo"]["text"] is None for p in r["plumes"])
    assert all(not p["memo"]["grounding"]["passed"] for p in r["plumes"])


# --- forbidden legal-verdict scan -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "term", ["Violation", "violations", "LIABLE", "liability", "non-compliant", "Noncompliant"]
)
def test_forbidden_scan_catches_variants(term: str) -> None:
    assert rc.forbidden_hits(f"the facility shows a {term} here")


def test_forbidden_scan_ignores_reliable_and_status_names() -> None:
    assert rc.forbidden_hits("low_wind_unreliable: the cone is not reliable") == []


def test_no_verdict_terms_in_any_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    receipts = [_receipt(), _receipt(raw=b"{not json")]
    real = rc.build_memo
    monkeypatch.setattr(rc, "build_memo", lambda a, t: real(a, t) + " Extra 5.")
    receipts.append(_receipt())
    for r in receipts:
        assert rc.forbidden_hits(canonical(r)) == []
    for text in (*rc.DISCLAIMERS, *tr.REASONS.values()):
        assert rc.forbidden_hits(text) == []


# --- receipt determinism and contents -------------------------------------------------------------------


def test_receipt_hash_deterministic_and_self_consistent() -> None:
    a, b = _receipt(), _receipt()
    assert canonical(a) == canonical(b)
    assert a["receipt_sha256"] == receipt_hash(a)
    later = rc.build_receipt(
        PLUMES.read_bytes(), _catalog(), P06Config(), generated_at=datetime(2026, 12, 8, tzinfo=UTC)
    )
    assert later["receipt_sha256"] != a["receipt_sha256"]
    tampered = json.loads(canonical(a))
    tampered["plumes"][0]["triage"]["status"] = "unattributed"
    assert receipt_hash(tampered) != a["receipt_sha256"]


def test_receipt_independent_of_facility_order() -> None:
    cat = _catalog()
    rev = dataclasses.replace(cat, facilities=tuple(reversed(cat.facilities)))
    assert _receipt(catalog=rev)["receipt_sha256"] == _receipt(catalog=cat)["receipt_sha256"]


def test_receipt_carries_pins_provenance_and_disclaimers() -> None:
    r = _receipt()
    assert r["schema_version"] == "p06-audit-receipt/1.0"
    assert r["config_hash"] == P06Config().config_hash
    assert r["calibration_status"] == "UNCONFIRMED_SYNTHETIC"
    assert r["facility_catalog"]["release_id"] == "fixture_p06_facilities_2026-12-07"
    assert r["facility_catalog"]["file_sha256"] == _catalog().release.sha256
    assert r["kernel"]["crs"] == "EPSG:4326"
    assert r["data_mode"] == "synthetic" and rc.SYNTHETIC_NOTE in r["disclaimers"]
    assert "latest" not in canonical(r).lower()


def test_invalid_plume_file_rejected_without_plumes() -> None:
    for raw in (b"{not json", b"[]", json.dumps({"data_mode": "synthetic", "plumes": []}).encode()):
        r = _receipt(raw=raw)
        assert r["release_status"] == "REJECTED_INPUT" and r["plumes"] == [] and r["submission"]["errors"]
    doc = json.loads(PLUMES.read_text(encoding="utf-8"))
    doc["plumes"][0]["wind_from_deg"] = 400
    doc["plumes"][1]["plume_id"] = doc["plumes"][2]["plume_id"]
    r = _receipt(raw=json.dumps(doc).encode())
    assert r["release_status"] == "REJECTED_INPUT" and len(r["submission"]["errors"]) == 2


def test_config_registered_against_other_release_is_rejected() -> None:
    r = _receipt(cfg=P06Config(facility_release_id="fixture_other_2026-01-01"))
    assert r["release_status"] == "REJECTED_INPUT"


# --- config pre-registration ---------------------------------------------------------------------------


def test_committed_config_equals_defaults_and_hash_is_pinned() -> None:
    assert CONFIG.read_text(encoding="utf-8") == config_document()
    cfg = load_config(CONFIG)
    assert cfg == P06Config() and cfg.config_hash == PINNED_CONFIG_HASH


def test_edited_config_body_fails_hash_and_latest_refused() -> None:
    doc = json.loads(CONFIG.read_text(encoding="utf-8"))
    doc["cone_half_angle_deg"] = 45.0
    with pytest.raises(ValueError, match="config_hash"):
        config_from_dict(doc)
    with pytest.raises(ValueError, match="latest"):
        P06Config(facility_release_id="ghgrp_latest")
    with pytest.raises(ValueError):
        P06Config(high_likelihood_min_weight=0.4)


def _gen() -> ModuleType:
    path = ROOT / "tools" / "fixtures" / "make_p06_fixtures.py"
    spec = importlib.util.spec_from_file_location("make_p06_fixtures", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fixtures_regenerate_exactly() -> None:
    for path, text in _gen().outputs().items():
        assert path.read_text(encoding="utf-8") == text, path


# --- CLI -----------------------------------------------------------------------------------------------


def _args(out: Path, plumes: Path = PLUMES, facilities: Path = FACILITIES) -> list[str]:
    return [
        str(plumes),
        "--facilities",
        str(facilities),
        "--catalog",
        str(RELEASES),
        "--config",
        str(CONFIG),
        "--generated-at",
        "2026-12-07T00:00:00Z",
        "--out",
        str(out),
    ]


def test_cli_released_matches_library(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "r.json"
    assert run(_args(out)) == 0
    assert out.read_text(encoding="utf-8") == canonical(_receipt()) + "\n"
    err = capsys.readouterr().err
    assert "RELEASED" in err and "SYN-GHGRP" not in err


def test_cli_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert run(_args(tmp_path / "r1.json", plumes=bad)) == 1
    fac = tmp_path / "fac.json"
    fac.write_text(FACILITIES.read_text(encoding="utf-8").replace("31.", "32.", 1), encoding="utf-8")
    assert run(_args(tmp_path / "r2.json", facilities=fac)) == 1
    real = rc.build_memo
    monkeypatch.setattr(rc, "build_memo", lambda a, t: real(a, t) + " Rate 12 kg/hr.")
    out = tmp_path / "r3.json"
    assert run(_args(out)) == 2
    assert json.loads(out.read_text(encoding="utf-8"))["release_status"] == "BLOCKED_GROUNDING"
