"""Product 05 calibration harness (CI calibrate / GH held out, independent hand labels only, res-7
block leakage guard, freeze-hash-pre-register-score-once as in Product 03) and the
static Receipt Inspector (single file, no network, Web Crypto hash parity with p05_receipt through
node). Synthetic plots only: these tests check the harness and the page, not real thresholds."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from spine.compute.h3_bits import h3_resolution
from spine.compute.p05_layers import LayerSummary
from spine.compute.p05_preflight import validate_feature_collection
from spine.decision import p05_calibration as cal
from spine.decision.p05_config import P05Config, load_config
from spine.surface import p05_receipt as rc

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "web" / "p05-receipt-inspector" / "index.html"
FX = ROOT / "tests" / "fixtures" / "p05"
NODE = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return cal.run_calibration()


@pytest.fixture(scope="module")
def split() -> tuple[list[cal.LabelledPlot], list[cal.LabelledPlot], cal.CalibrationProtocol]:
    proto = cal.CalibrationProtocol()
    plots = cal.synthetic_labelled_plots(proto)
    mask = cal.split_blocks(plots, proto)
    c = [p for p, m in zip(plots, mask, strict=True) if m]
    h = [p for p, m in zip(plots, mask, strict=True) if not m]
    return c, h, proto


# --- calibration harness -------------------------------------------------------------------------------


def test_report_deterministic_and_tagged_synthetic(report: dict[str, Any]) -> None:
    assert cal.run_calibration() == report
    assert report["calibration_status"] == "UNCONFIRMED_SYNTHETIC" and report["data_mode"] == "synthetic"
    assert report["base_config_hash"] == load_config(ROOT / "data/config/p05_triage_config.json").config_hash


def test_splits_are_whole_res7_blocks_and_disjoint(split: Any, report: dict[str, Any]) -> None:
    c, h, proto = split
    assert all(h3_resolution(p.block_r7) == 7 for p in c + h)
    assert not {p.block_r7 for p in c} & {p.block_r7 for p in h}
    assert report["splits"]["shared_blocks"] == 0
    assert {p.region for p in c} == {"CI"} and {p.region for p in h} == {"GH"}
    assert report["splits"]["calibration"]["region"] == "CI"
    assert report["splits"]["held_out"]["region"] == "GH"
    assert report["splits"]["calibration"]["plots"] == len(c)


def test_hansen_derived_labels_are_refused_as_circular(split: Any) -> None:
    c, h, proto = split
    with pytest.raises(cal.CircularLabelError):
        cal.CalibrationProtocol(label_source="hansen_loss")
    circular = [dataclasses.replace(p, label_source="hansen_loss") for p in c]
    with pytest.raises(cal.CircularLabelError):
        cal.calibrate(circular, proto)
    with pytest.raises(cal.CircularLabelError):
        cal.split_blocks([*circular, *h], proto)


def test_plots_outside_the_two_regions_are_refused(split: Any) -> None:
    c, h, proto = split
    with pytest.raises(ValueError, match="regions outside"):
        cal.split_blocks([*c, dataclasses.replace(h[0], region="NG")], proto)
    frozen = cal.calibrate(c, proto)
    with pytest.raises(cal.CalibrationLeakageError, match="held-out region"):
        cal.HoldoutScorer(frozen, proto).score(c, [dataclasses.replace(p, region="CI") for p in h])


def test_preregistration_is_committed_and_gates_the_held_out_region(
    split: Any, report: dict[str, Any]
) -> None:
    committed = json.loads((FX / "prereg.json").read_text(encoding="utf-8"))
    assert committed == report["preregistration"]
    assert committed["calibration_region"] == "CI" and committed["held_out_region"] == "GH"
    assert committed["label_source"] == "hand_labelled"
    assert committed["calibration_status"] == "UNCONFIRMED_SYNTHETIC"
    c, h, proto = split
    frozen = cal.calibrate(c, proto)
    assert frozen.frozen_sha256 == committed["frozen_sha256"]
    opened: list[int] = []

    def load() -> list[cal.LabelledPlot]:
        opened.append(1)
        return h

    with pytest.raises(cal.CalibrationLeakageError, match="not opened"):
        cal.score_held_out(frozen, proto, c, "0" * 64, load)
    assert opened == []
    out = cal.score_held_out(frozen, proto, c, committed["frozen_sha256"], load)
    assert opened == [1] and set(out) == set(committed["thresholds"])


def test_thresholds_come_from_grid_and_held_out_metrics_are_sane(report: dict[str, Any]) -> None:
    proto = cal.CalibrationProtocol()
    assert report["proposed_thresholds"]["hansen_loss_red_ha"] in proto.loss_grid_ha
    assert report["proposed_thresholds"]["aef_cos_delta_amber_p95"] in proto.delta_grid
    for m in report["held_out"].values():
        lo, hi = m["auroc_ci95"]
        assert 0.5 < lo <= m["auroc"] <= hi <= 1.0
        assert m["bootstrap_valid_reps"] > 0.9 * proto.reps
        assert 0.0 <= m["sensitivity"] <= 1.0 and 0.0 <= m["specificity"] <= 1.0


def test_proposed_config_is_new_hash_and_committed_config_untouched(report: dict[str, Any]) -> None:
    assert report["proposed_config_hash"] != report["base_config_hash"]
    committed = load_config(ROOT / "data/config/p05_triage_config.json")
    assert committed == P05Config() and committed.calibration_status == "UNCONFIRMED_SYNTHETIC"


def test_threshold_selection_sees_calibration_split_only(split: Any) -> None:
    c, h, proto = split
    frozen = cal.calibrate(c, proto)
    flipped = [dataclasses.replace(p, label=1 - p.label) for p in h]
    assert cal.calibrate(c, proto) == frozen
    out = cal.HoldoutScorer(frozen, proto).score(c, flipped)
    assert out["hansen_loss_red_ha"]["threshold"] == frozen.thresholds["hansen_loss_red_ha"]


def test_leakage_guard_refuses_shared_blocks(split: Any) -> None:
    c, h, proto = split
    leaky = [*h, c[0]]
    with pytest.raises(cal.CalibrationLeakageError, match="both splits"):
        cal.assert_disjoint(c, leaky)
    frozen = cal.calibrate(c, proto)
    with pytest.raises(cal.CalibrationLeakageError):
        cal.HoldoutScorer(frozen, proto).score(c, leaky)


def test_held_out_opens_once_and_frozen_record_is_tamper_evident(split: Any) -> None:
    c, h, proto = split
    frozen = cal.calibrate(c, proto)
    scorer = cal.HoldoutScorer(frozen, proto)
    scorer.score(c, h)
    with pytest.raises(cal.CalibrationLeakageError, match="once"):
        scorer.score(c, h)
    edited = dataclasses.replace(frozen, thresholds={**frozen.thresholds, "hansen_loss_red_ha": 0.1})
    with pytest.raises(cal.CalibrationLeakageError, match="changed"):
        cal.HoldoutScorer(edited, proto).score(c, h)
    fewer = [p for p in c if p.block_r7 != c[0].block_r7]
    with pytest.raises(cal.CalibrationLeakageError, match="differ"):
        cal.HoldoutScorer(frozen, proto).score(fewer, h)
    other = dataclasses.replace(proto, reps=proto.reps + 1)
    with pytest.raises(cal.CalibrationLeakageError, match="protocol"):
        cal.HoldoutScorer(frozen, other).score(c, h)


def test_choose_threshold_ties_go_to_the_larger_value() -> None:
    y = [0, 0, 1, 1]
    s = [0.0, 0.1, 0.9, 1.0]
    thr, j = cal.choose_threshold(y, s, [0.2, 0.5, 0.8])
    assert (thr, j) == (0.8, 1.0)


# --- static Receipt Inspector --------------------------------------------------------------------------


def _html() -> str:
    return HTML.read_text(encoding="utf-8")


def _sample_gen() -> ModuleType:
    path = ROOT / "tools" / "fixtures" / "make_p05_inspector_sample.py"
    spec = importlib.util.spec_from_file_location("make_p05_inspector_sample", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_inspector_is_single_file_with_no_network() -> None:
    html = _html()
    assert not re.search(r"https?://", html)
    assert not re.search(r"<script[^>]*\bsrc=", html) and "<link" not in html
    assert "fetch(" not in html and "XMLHttpRequest" not in html and "import(" not in html
    assert 'subtle.digest("SHA-256"' in html
    for label in ("Integrity Verified", "Tampered", "Load bundled 7-plot synthetic CI/GH sample"):
        assert label in html


def test_bundled_sample_is_the_released_synthetic_receipt() -> None:
    gen = _sample_gen()
    text = gen.embedded(_html())
    assert text == gen.sample_receipt_text()
    r = json.loads(text)
    assert r["release_status"] == "RELEASED" and len(r["plots"]) == 7
    assert r["receipt_sha256"] == rc.receipt_hash(r) and r["data_mode"] == "synthetic"


def _node_verify(tmp_path: Path, receipts: list[str]) -> list[dict[str, Any]]:
    html = _html()
    core = html[html.index("/* BEGIN core") : html.index("/* END core */")]
    (tmp_path / "core.js").write_text(core, encoding="utf-8")
    (tmp_path / "in.json").write_text(json.dumps(receipts), encoding="utf-8")
    script = (
        "if (!globalThis.crypto || !globalThis.crypto.subtle) {\n"
        "  globalThis.crypto = require('crypto').webcrypto;\n"
        "}\n"
        f"const core = require({json.dumps(str(tmp_path / 'core.js'))});\n"
        f"const src = {json.dumps(str(tmp_path / 'in.json'))};\n"
        "const items = JSON.parse(require('fs').readFileSync(src, 'utf8'));\n"
        "(async () => {\n"
        "  const out = [];\n"
        "  for (const t of items) {\n"
        "    const r = await core.verifyReceipt(t);\n"
        "    out.push({ verified: r.verified, computed: r.computed });\n"
        "  }\n"
        "  process.stdout.write(JSON.stringify(out));\n"
        "})().catch((e) => { console.error(e); process.exit(1); });\n"
    )
    res = subprocess.run(["node", "-e", script], check=True, capture_output=True, text=True)
    out: list[dict[str, Any]] = json.loads(res.stdout)
    return out


def _receipt(salt: str | None, **kw: Any) -> dict[str, Any]:
    raw = (FX / "plots_synthetic.geojson").read_bytes()
    doc = json.loads((FX / "layers_synthetic.json").read_text(encoding="utf-8"))
    layers = {k: LayerSummary(**v) for k, v in doc["plots"].items()}
    report = validate_feature_collection(raw, "cocoa", producer_salt=salt)
    ts = datetime(2026, 12, 7, tzinfo=UTC)
    cfg = P05Config()
    return rc.build_receipt(report, layers, cfg, input_bytes=raw, data_mode="synthetic", generated_at=ts)


@NODE
def test_inspector_hash_parity_with_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample = _sample_gen().sample_receipt_text()
    salted = _receipt("parity-salt-0123456789")
    real = rc.build_memo
    monkeypatch.setattr(rc, "build_memo", lambda p, t, c: real(p, t, c) + " Loss was 99 ha.")
    blocked = _receipt(None)
    # Edge cases for the canonical form: exponents, -0.0, big ints, escapes and non-ASCII text.
    edge: dict[str, Any] = {
        "a": 1e-07,
        "b": -0.0,
        "c": [1.0, 12345678901234567890, 2.5e300],
        "s": 'é ü "q" \\ \n\t\u0001 → ✓',
        "z": {"y": None, "x": True, "ä": False},
    }
    edge["receipt_sha256"] = rc.receipt_hash(edge)
    texts = [
        sample,
        json.dumps(json.loads(sample), indent=2, ensure_ascii=False),
        rc.canonical(salted),
        rc.canonical(blocked),
        json.dumps(edge, ensure_ascii=False),
    ]
    expected = [json.loads(sample)["receipt_sha256"], json.loads(sample)["receipt_sha256"]]
    expected += [salted["receipt_sha256"], blocked["receipt_sha256"], edge["receipt_sha256"]]
    out = _node_verify(tmp_path, texts)
    assert [o["computed"] for o in out] == expected
    assert all(o["verified"] for o in out)


@NODE
def test_inspector_flags_tampering(tmp_path: Path) -> None:
    sample = _sample_gen().sample_receipt_text()
    r = json.loads(sample)
    r["plots"][1]["triage"]["status"] = "green"
    missing = json.loads(sample)
    del missing["receipt_sha256"]
    out = _node_verify(tmp_path, [rc.canonical(r), rc.canonical(missing)])
    assert [o["verified"] for o in out] == [False, False]
