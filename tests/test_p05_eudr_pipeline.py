"""Product 05 pipeline: layer summaries through the G-204 kernel, triage, the grounded memo verifier,
the audit receipt and the CLI. Synthetic data only: these tests check the pipeline, not real plots.
No ProducerName is committed anywhere; the leak tests inject a sentinel at run time."""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import yaml

from spine.compute import embedding_delta as ed
from spine.compute import p05_layers as pl
from spine.compute.p05_layers import LayerSummary
from spine.compute.p05_preflight import PlotPreflight, validate_feature_collection
from spine.decision import p05_grounding as pg
from spine.decision.p05_config import BaselineRoles, LayerPins, P05Config, config_from_dict, load_config
from spine.decision.p05_grounding import LEGAL_CONSTANTS, ground_memo
from spine.decision.p05_triage import REASONS, STATUSES, triage_plot
from spine.identity.p05_producer import WeakSaltError, normalise_name, producer_hash
from spine.surface import p05_receipt as rc
from spine.surface.p05_cli import run

ROOT = Path(__file__).resolve().parents[1]
FX = ROOT / "tests" / "fixtures" / "p05"
PLOTS = FX / "plots_synthetic.geojson"
LAYERS = FX / "layers_synthetic.json"
CONFIG = ROOT / "data" / "config" / "p05_triage_config.json"
SALT = "test-salt-0123456789"
TS = datetime(2026, 12, 7, tzinfo=UTC)
SENTINEL = "SENTINEL-PRODUCER-NAME-c41d"
ADDR = "SYNTHETIC POSTAL ADDRESS"
# Pre-registration: the default config's hash. Changing a threshold or a pin must change this line.
PINNED_CONFIG_HASH = "11d95da8b6b0b70689e0bf5da9b8334703a0181f91a80f090d27e70d11845548"


def _fixture_layers() -> dict[str, LayerSummary]:
    doc = json.loads(LAYERS.read_text(encoding="utf-8"))
    return {k: LayerSummary(**v) for k, v in doc["plots"].items()}


def _with_names() -> bytes:
    doc = json.loads(PLOTS.read_text(encoding="utf-8"))
    for f in doc["features"]:
        f["properties"]["ProducerName"] = SENTINEL
    return json.dumps(doc).encode()


def _receipt(raw: bytes | None = None, salt: str | None = SALT, **kw: Any) -> dict[str, Any]:
    raw = raw if raw is not None else PLOTS.read_bytes()
    report = validate_feature_collection(raw, "cocoa", producer_salt=salt)
    return rc.build_receipt(
        report, _fixture_layers(), P05Config(), input_bytes=raw, data_mode="synthetic", generated_at=TS, **kw
    )


def _plot(**kw: Any) -> PlotPreflight:
    p = PlotPreflight(
        index=0, plot_id="SYN-1", kind="polygon", geometry_type="Polygon", computed_area_ha=10.0
    )
    for k, v in kw.items():
        setattr(p, k, v)
    return p


# --- layer summaries through Kernel #4, the G-204 kernel (board: "Kernel #3") ---------------------------


def test_bridge_reuses_kernel_functions_without_duplicating_math() -> None:
    assert pl.dequantize is ed.dequantize
    assert pl.cosine_delta is ed.cosine_delta
    src = inspect.getsource(pl)
    for dup in ("127.5", "QUANT_SCALE", "linalg.norm", "np.sign(", "** 2"):
        assert dup not in src, dup


def test_aef_p95_matches_kernel_by_hand_and_drops_nodata() -> None:
    rng = np.random.default_rng(7)
    pre = rng.integers(-127, 128, size=(50, 64)).astype(np.int8)
    post = rng.integers(-127, 128, size=(50, 64)).astype(np.int8)
    pre[0, 5] = ed.NODATA
    post[1, 9] = ed.NODATA
    p95, n = pl.aef_cos_delta_p95(pre, post)
    keep = np.ones(50, bool)
    keep[:2] = False
    want = np.percentile(ed.cosine_delta(ed.dequantize(pre[keep]), ed.dequantize(post[keep])), 95)
    assert n == 48 and p95 == pytest.approx(float(want), abs=1e-6)


def test_aef_refuses_float_input_and_all_nodata() -> None:
    a = np.zeros((4, 64))
    with pytest.raises(ValueError, match="raw int8"):
        pl.aef_cos_delta_p95(a, a)
    with pytest.raises(ValueError):
        pl.aef_cos_delta_p95(np.zeros((4, 63), np.int8), np.zeros((4, 63), np.int8))
    nod = np.full((3, 64), ed.NODATA, np.int8)
    assert pl.aef_cos_delta_p95(nod, nod) == (None, 0)


def test_same_surface_gives_small_delta_never_raw_int8_average() -> None:
    v = ed.quantize(np.tile(np.linspace(-0.2, 0.2, 64), (10, 1)))
    p95, _ = pl.aef_cos_delta_p95(v, v)
    assert p95 == pytest.approx(0.0, abs=1e-9)


def test_forest_fraction_and_hansen_years() -> None:
    assert pl.forest2020_frac([1, 0, 1, np.nan]) == pytest.approx(2 / 3, abs=1e-6)
    assert pl.forest2020_frac([np.nan]) is None
    with pytest.raises(ValueError):
        pl.forest2020_frac([0.5])
    ly = np.array([0, 20, 20, 21, 22, 25, 19], dtype=np.int16)
    assert pl.hansen_loss_ha(ly, 0.1) == pytest.approx(0.3)  # 21, 22, 25; never 20 (= 2020)
    with pytest.raises(ValueError):
        pl.hansen_loss_ha(np.array([26]), 0.1)
    with pytest.raises(ValueError):
        pl.hansen_loss_ha(np.array([21.0]), 0.1)


# --- triage --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("forest", "loss", "delta", "status", "reason"),
    [
        (0.8, 1.2, 0.4, "red", "forest_and_loss_layers_agree"),
        (0.8, 1.2, 0.01, "amber", "loss_without_surface_change"),
        (0.8, 0.2, 0.01, "amber", "loss_below_red_area"),
        (0.02, 2.0, 0.4, "amber", "loss_where_no_forest_2020"),
        (0.8, 0.0, 0.9, "amber", "surface_change_only"),
        (0.02, 0.0, 0.9, "amber", "surface_change_only"),
        (0.8, 0.0, 0.01, "green", "no_loss_no_change"),
        (0.0, 0.0, 0.0, "green", "no_loss_no_change"),
    ],
)
def test_triage_table(forest: float, loss: float, delta: float, status: str, reason: str) -> None:
    t = triage_plot(_plot(), LayerSummary(forest, loss, delta, 100), P05Config())
    assert (t.status, t.reasons[0]) == (status, reason)
    assert t.config_hash == P05Config().config_hash


def test_aef_delta_never_makes_red_on_its_own() -> None:
    cfg = P05Config()
    for forest in (0.0, 0.05, 0.5, 1.0):
        for loss in (0.0, 0.1, 0.49):
            for delta in (0.0, 0.2, 1.0, 1.99):
                t = triage_plot(_plot(), LayerSummary(forest, loss, delta, 100), cfg)
                assert t.status != "red", (forest, loss, delta)
    assert triage_plot(_plot(), LayerSummary(1.0, 0.0, 1.99, 100), cfg).status == "amber"


def test_red_without_delta_agreement_is_refused_by_director_decision_2() -> None:
    # Hansen loss with no AlphaEarth change is a disagreement, and disagreement goes amber.
    assert triage_plot(_plot(), LayerSummary(0.8, 1.2, 0.01, 100), P05Config()).status == "amber"
    with pytest.raises(ValueError, match="disagreement"):
        P05Config(red_requires_delta_agreement=False)


def test_not_assessable_cases() -> None:
    cfg = P05Config()
    addr = _plot(kind="address_only", geometry_type=None, computed_area_ha=None)
    assert triage_plot(addr, None, cfg).reasons == ("no_geometry_address_only",)
    bad = _plot(errors=["feature[0]: ring edges cross, touch or overlap"])
    assert triage_plot(bad, LayerSummary(0.8, 1.2, 0.4), cfg).reasons == ("preflight_rejected",)
    assert triage_plot(_plot(), None, cfg).reasons == ("layer_missing",)
    assert triage_plot(_plot(), LayerSummary(0.8, 1.2, None), cfg).status == "not_assessable"


def test_reason_texts_and_statuses_carry_no_verdict_words() -> None:
    assert not rc.forbidden_hits(" ".join([*REASONS.values(), *REASONS.keys(), *STATUSES]))


# --- config: pre-registration and hash discipline -------------------------------------------------------


def test_config_hash_pinned_and_committed_file_matches_defaults() -> None:
    cfg = P05Config()
    assert cfg.config_hash == PINNED_CONFIG_HASH
    assert cfg.calibration_status == "UNCONFIRMED_SYNTHETIC"
    assert load_config(CONFIG) == cfg
    assert json.loads(CONFIG.read_text())["config_hash"] == PINNED_CONFIG_HASH


def test_edited_preregistration_fails_to_load() -> None:
    doc = json.loads(CONFIG.read_text())
    doc["hansen_loss_red_ha"] = 0.4
    with pytest.raises(ValueError, match="pre-registration was edited"):
        config_from_dict(doc)


def test_jrc_v4_swap_changes_hash_only_through_config() -> None:
    v4 = P05Config(layers=LayerPins(jrc_gfc2020_version="V4", jrc_gfc2020_citation="Bourgoin et al. (2026)"))
    assert v4.config_hash != P05Config().config_hash
    assert rc.provenance(v4)[0]["version"] == "V4"
    with pytest.raises(ValueError):
        P05Config(layers=LayerPins(jrc_gfc2020_version="V5"))


def test_invalid_thresholds_rejected() -> None:
    for bad in (
        {"forest2020_min_frac": 0.0},
        {"hansen_loss_review_ha": 0.6},
        {"aef_cos_delta_amber_p95": 2.5},
    ):
        with pytest.raises(ValueError):
            P05Config(**bad)  # type: ignore[arg-type]


# --- grounding verifier: G-401 section 4 contract ----------------------------------------------------------


def test_written_precision_and_percent() -> None:
    facts = {"f:a": 0.0566, "f:b": 0.8734, "f:c": 1384.2}
    assert ground_memo("Delta 0.057 {f:a}.", facts, ()).passed
    assert ground_memo("Delta 0.06 {f:a}.", facts, ()).passed
    assert not ground_memo("Delta 0.056 {f:a}.", facts, ()).passed  # 0.0566 rounds to 0.057
    assert ground_memo("Forest 87.3% {f:b}.", facts, ()).passed
    assert ground_memo("Loss 1,384 ha {f:c}.", facts, ()).passed


def test_legal_constant_substring_collision_fails_safe() -> None:
    assert ground_memo("Polygons are needed above 4 ha.", {}, LEGAL_CONSTANTS).passed
    r = ground_memo("The plot is 14 ha.", {}, LEGAL_CONSTANTS)
    assert not r.passed and "'14'" in r.failures[0]
    assert not ground_memo("Reg. 2023/11150 applies.", {}, LEGAL_CONSTANTS).passed


def test_abbreviations_do_not_split_sentences() -> None:
    assert pg.split_sentences("Under Art. 4a(5) a postal address is allowed. Next.") == [
        "Under Art. 4a(5) a postal address is allowed.",
        "Next.",
    ]
    assert ground_memo("Under Art. 4a(5) a postal address is allowed.", {}, LEGAL_CONSTANTS).passed


def test_empty_memo_and_uncited_numbers_fail() -> None:
    assert not ground_memo("   ", {}, ()).passed
    assert not ground_memo("Loss was 3 ha.", {"f:x": 3.0}, ()).passed
    r = ground_memo("Loss was 3 ha {f:x} and 4 ha {f:y}.", {"f:x": 3.0}, ())
    assert "unknown fact f:y" in " ".join(r.failures)


def test_every_template_memo_is_grounded() -> None:
    r = _receipt()
    assert all(p["memo"]["grounding"]["passed"] for p in r["plots"])
    assert all(p["memo"]["text"] for p in r["plots"])


# --- receipt -----------------------------------------------------------------------------------------------


def test_fixture_triage_covers_every_branch() -> None:
    r = _receipt()
    got = {p["plot_id"]: (p["triage"]["status"], p["triage"]["reasons"][0]) for p in r["plots"]}
    assert got == {
        "SYN-P05-CI-001": ("green", "no_loss_no_change"),
        "SYN-P05-CI-002": ("red", "forest_and_loss_layers_agree"),
        "SYN-P05-GH-003": ("amber", "surface_change_only"),
        "SYN-P05-GH-004": ("amber", "loss_without_surface_change"),
        "SYN-P05-CI-005": ("amber", "loss_where_no_forest_2020"),
        "SYN-P05-GH-006": ("not_assessable", "no_geometry_address_only"),
        "SYN-P05-CI-007": ("not_assessable", "layer_missing"),
    }
    assert r["summary"] == {"green": 1, "amber": 3, "red": 1, "not_assessable": 2}
    assert r["release_status"] == "RELEASED"


def test_receipt_required_fields() -> None:
    r = _receipt()
    assert r["schema_version"] == "p05-audit-receipt/1.1"
    assert r["generated_at_utc"] == "2026-12-07T00:00:00Z"
    assert r["cut_off_date"] == "2020-12-31"
    assert r["application_dates"]["operators_traders_downstream"] == "2026-12-30"
    assert r["application_dates"]["micro_small_enterprises_established_by_2024_12_31"] == "2027-06-30"
    assert r["config_hash"] == PINNED_CONFIG_HASH
    assert r["calibration_status"] == "UNCONFIRMED_SYNTHETIC"
    assert r["launch_profile"] == {
        "name": "cocoa-CI-GH",
        "in_profile": True,
        "producer_countries": ["CI", "GH"],
    }
    versions = {d["dataset"].split(" (")[0]: d["version"] for d in r["provenance"]}
    assert versions == {
        "JRC Global Forest Cover 2020": "V3",
        "Hansen Global Forest Change": "v1.13",
        "AlphaEarth Foundations Satellite Embedding": "v1",
        "Copernicus Sentinel-2": "L2A",
    }
    text = " ".join(r["disclaimers"])
    assert "non-binding" in text and "without any express or implied warranty" in text
    assert rc.SYNTHETIC_NOTE in r["disclaimers"]
    assert any("Contains modified Copernicus Sentinel data" in d["attribution"] for d in r["provenance"])


def test_receipt_sha256_deterministic_and_tamper_evident() -> None:
    a, b = _receipt(), _receipt()
    assert a["receipt_sha256"] == b["receipt_sha256"] == rc.receipt_hash(a)
    assert rc.canonical(a) == rc.canonical(b)
    c = copy.deepcopy(a)
    c["plots"][0]["triage"]["status"] = "green" if a["plots"][0]["triage"]["status"] != "green" else "amber"
    assert rc.receipt_hash(c) != a["receipt_sha256"]
    report = validate_feature_collection(PLOTS.read_bytes(), "cocoa")
    d = rc.build_receipt(
        report,
        _fixture_layers(),
        P05Config(),
        input_bytes=PLOTS.read_bytes(),
        data_mode="synthetic",
        generated_at=datetime(2026, 12, 8, tzinfo=UTC),
    )
    assert d["receipt_sha256"] != a["receipt_sha256"]


def test_no_verdict_words_anywhere_in_the_receipt() -> None:
    r = _receipt(_with_names())
    assert rc.forbidden_hits(rc.canonical(r)) == []
    for p in r["plots"]:
        assert p["triage"]["status"] in STATUSES
    assert rc.forbidden_hits("This plot is Compliant.") == ["compliant"]
    assert rc.forbidden_hits("deforestation-free supply") == ["deforestation-free"]


def test_zero_producer_name_leak_in_receipt_with_and_without_salt() -> None:
    raw = _with_names()
    for salt in (SALT, None):
        r = _receipt(raw, salt=salt)
        s = rc.canonical(r)
        assert SENTINEL not in s and SENTINEL.lower() not in s.lower()
        assert ADDR not in s
        assert "ProducerName" not in s and "PostalAddress" not in s
    hashed = _receipt(raw, salt=SALT)
    assert {p["producer_hash"] for p in hashed["plots"]} == {producer_hash(SENTINEL, SALT)}
    assert all(p["producer_hash"] is None for p in _receipt(raw, salt=None)["plots"])


def test_producer_hash_rules() -> None:
    s1, s2 = "salt-one-0123456789", "salt-two-0123456789"
    h = producer_hash("  Ama  Mensah ", s1)
    assert h == producer_hash("ama mensah", s1) and h is not None and len(h) == 64
    assert producer_hash("ama mensah", s2) != h
    assert producer_hash("ama mensah", None) is None
    assert producer_hash("", s1) is None and producer_hash(None, s1) is None
    assert normalise_name("Ａｍａ") == normalise_name("ａｍａ")


def test_short_salt_is_refused_without_echoing_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    weak = "guessable"
    with pytest.raises(WeakSaltError) as e:
        producer_hash("ama mensah", weak)
    assert weak not in str(e.value)
    with pytest.raises(WeakSaltError):
        validate_feature_collection(_with_names(), "cocoa", producer_salt=weak)
    plots = tmp_path / "plots.geojson"
    plots.write_bytes(_with_names())
    monkeypatch.setenv("P05_PRODUCER_SALT", weak)
    args = [str(plots), "--commodity", "cocoa", "--layers", str(LAYERS), "--config", str(CONFIG)]
    assert run(args) == 3
    cap = capsys.readouterr()
    assert weak not in cap.out + cap.err and "at least 16 characters" in cap.err


def test_salt_never_reaches_the_receipt_and_dedup_counts_hashes() -> None:
    salt = "secret-salt-never-logged-01"
    r = _receipt(_with_names(), salt=salt)
    assert salt not in rc.canonical(r)
    sub = r["submission"]
    # every plot carries the one sentinel producer: one distinct hash across all plots
    assert sub["producer_hash_count"] == 1
    assert sub["plots_with_producer_hash"] == sub["plot_count"]
    none = _receipt(_with_names(), salt=None)["submission"]
    assert none["producer_hash_count"] == 0 and none["plots_with_producer_hash"] == 0


def test_grounding_failure_blocks_release(monkeypatch: pytest.MonkeyPatch) -> None:
    real = rc.build_memo
    monkeypatch.setattr(rc, "build_memo", lambda p, t, c: real(p, t, c) + " Loss was 99 ha.")
    r = _receipt()
    assert r["release_status"] == "BLOCKED_GROUNDING"
    assert all(p["memo"]["text"] is None for p in r["plots"])
    assert all("ungrounded number '99'" in " ".join(p["memo"]["grounding"]["failures"]) for p in r["plots"])


def test_launch_profile_flags_other_commodities() -> None:
    raw = PLOTS.read_bytes()
    report = validate_feature_collection(raw, "coffee")
    r = rc.build_receipt(report, _fixture_layers(), P05Config(), input_bytes=raw, data_mode="synthetic")
    assert r["launch_profile"]["in_profile"] is False
    assert r["generated_at_utc"].endswith("Z")


# --- CLI ---------------------------------------------------------------------------------------------------


def test_cli_end_to_end_no_leak_in_any_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    plots = tmp_path / "plots.geojson"
    plots.write_bytes(_with_names())
    out = tmp_path / "receipt.json"
    monkeypatch.setenv("P05_PRODUCER_SALT", "cli-salt-0123456789")
    caplog.set_level(logging.DEBUG)
    args = [str(plots), "--commodity", "cocoa", "--layers", str(LAYERS), "--config", str(CONFIG)]
    code = run([*args, "--generated-at", "2026-12-07T00:00:00Z", "--out", str(out)])
    cap = capsys.readouterr()
    assert code == 0
    body = out.read_text()
    for blob in (body, cap.out, cap.err, caplog.text):
        assert SENTINEL not in blob and ADDR not in blob
    r = json.loads(body)
    assert r["release_status"] == "RELEASED" and r["receipt_sha256"] == rc.receipt_hash(r)
    assert "RELEASED plots=7" in cap.err
    assert run([*args, "--generated-at", "2026-12-07T00:00:00Z"]) == 0  # stdout variant
    assert json.loads(capsys.readouterr().out)["receipt_sha256"] == r["receipt_sha256"]


def test_cli_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.geojson"
    bad.write_text("{", encoding="utf-8")
    assert (
        run([str(bad), "--commodity", "cocoa", "--layers", str(LAYERS), "--out", str(tmp_path / "r.json")])
        == 1
    )
    real = rc.build_memo
    monkeypatch.setattr(rc, "build_memo", lambda p, t, c: real(p, t, c) + " Loss was 99 ha.")
    assert (
        run([str(PLOTS), "--commodity", "cocoa", "--layers", str(LAYERS), "--out", str(tmp_path / "r2.json")])
        == 2
    )
    capsys.readouterr()


# --- fixtures ----------------------------------------------------------------------------------------------


def _gen() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "make_p05_fixtures", ROOT / "tools/fixtures/make_p05_fixtures.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_committed_fixtures_match_generator() -> None:
    for path, text in _gen().outputs().items():
        assert path.read_text(encoding="utf-8") == text, path.name


def test_no_producer_name_in_committed_p05_files() -> None:
    for path in [*FX.iterdir(), CONFIG]:
        assert "ProducerName" not in path.read_text(encoding="utf-8"), path.name


# --- Director decisions of 2026-12-22 -------------------------------------------------------------------


def test_scope_and_baseline_roles_are_pre_registered() -> None:
    cfg = P05Config()
    d = cfg.as_dict()
    assert d["product_scope"] == "evidence_pack"
    assert d["baseline_roles"] == {
        "forest_2020": "jrc_gfc2020",
        "loss_after_cut_off": "hansen_gfc",
        "surface_change": "aef_cos_delta",
        "surface_change_use": "corroboration_only",
        "disagreement": "amber",
    }
    with pytest.raises(ValueError, match="evidence pack"):
        P05Config(product_scope="attestation")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="corroboration only"):
        P05Config(baseline_roles=BaselineRoles(surface_change_use="primary"))  # type: ignore[arg-type]
    better = P05Config(baseline_roles=BaselineRoles(forest_2020="some_better_2020_map"))
    assert better.config_hash != cfg.config_hash  # a baseline swap is a new pre-registration


def test_layer_pins_name_catalog_rows_and_jrc_is_v3() -> None:
    doc = yaml.safe_load((ROOT / "data/catalog/releases.yaml").read_text(encoding="utf-8"))
    rows = {r["release_id"]: r for r in doc["releases"]}
    pins = P05Config().layers
    assert pins.jrc_gfc2020_version == "V3"
    jrc, hansen = rows[pins.jrc_gfc2020_release_id], rows[pins.hansen_gfc_release_id]
    assert jrc["source_id"] == "jrc_gfc2020" and "V3" in jrc["notes"]
    assert hansen["source_id"] == "hansen_gfc" and pins.hansen_gfc_version in hansen["url"]
    # pending until the first download fills a sha256 per file; never publishable before that
    assert jrc["status"] == hansen["status"] == "pending_download"


def test_upgrade_register_lists_every_pinned_item() -> None:
    doc = (ROOT / "docs/products/P05-EUDR-evidence-pack.md").read_text(encoding="utf-8")
    register = doc.split("## Upgrade register", 1)[1]
    items = (
        "JRC GFC2020",
        "Hansen GFC",
        "AlphaEarth",
        "Better forest baseline",
        "Product scope",
        "Delta and loss thresholds",
        "Regulation",
    )
    for item in items:
        assert item in register, item
