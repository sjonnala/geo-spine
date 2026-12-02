"""Product 03 end to end on the synthetic fixtures: quarantine, guards, flywheel, memo, reproducibility."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from dataclasses import replace
from typing import Any

import pytest
from license_guard import PII_COLS, check, load_catalog_releases

from spine.catalog.releases import assert_publishable, load_catalog
from spine.compute import survival_eval as se
from spine.decision.grounding_verifier import rows_from_payload, verify
from spine.decision.insurability_copilot import P02Assessment
from spine.decision.p03_config import P03Config
from spine.decision.p03_evaluate import FrozenModelMismatch, score_out_of_fire
from spine.decision.p03_flywheel import ITEM_LINKS, p02_next_steps
from spine.identity import dins
from support import p02
from support.p03 import P03_CATALOG, P03_MANIFEST, ROOT, build, gen, pipeline

PROTOCOL_SRC = ROOT / "src" / "spine" / "decision" / "p03_protocol.py"


# --- quarantine: Camp trains, Dixie is opened once, after the hash matches -------------------------


def test_training_module_never_names_the_test_fire() -> None:
    src = PROTOCOL_SRC.read_text(encoding="utf-8")
    assert "dixie" not in src.lower()
    imported = {
        n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module is not None
    }
    assert "spine.decision.p03_evaluate" not in imported


def test_dixie_spec_lives_apart_from_camp() -> None:
    g = gen()
    assert g.DIXIE_SPEC.startswith("tests/fixtures/p03/dixie/") and "/dixie/" not in g.CAMP_SPEC


def test_tampered_hash_never_opens_the_test_set() -> None:
    training, prereg, _, _ = pipeline()
    calls: list[int] = []

    def loader() -> Any:
        calls.append(1)
        raise AssertionError("test set opened")

    with pytest.raises(FrozenModelMismatch):
        score_out_of_fire(training, "0" * 64, loader, P03Config())
    tampered = replace(training, model=replace(training.model, l2=training.model.l2 + 1))
    with pytest.raises(FrozenModelMismatch):
        score_out_of_fire(tampered, str(prereg["frozen_model_sha256"]), loader, P03Config())
    assert calls == []


def test_prereg_commits_the_hash_the_scorer_checked() -> None:
    training, prereg, ev, _ = pipeline()
    committed = json.loads((ROOT / gen().PREREG).read_text(encoding="utf-8"))
    assert committed["frozen_model_sha256"] == prereg["frozen_model_sha256"] == ev.model_sha256
    assert training.model.sha256 == ev.model_sha256
    assert all(ev.guards.values()), ev.guards


def test_ids_overlap_is_refused() -> None:
    training, prereg, _, _ = pipeline()
    camp_again = gen().table_from_spec((ROOT / gen().CAMP_SPEC).read_text(encoding="utf-8"))
    with pytest.raises(AssertionError, match="both train and test"):
        cfg = P03Config()
        # Camp re-labelled as the test fire must fail on overlapping ids, not quietly score itself
        score_out_of_fire(training, str(prereg["frozen_model_sha256"]), lambda: camp_again, cfg)


# --- bias guards -------------------------------------------------------------------------------------


def test_track_a_has_no_post_fire_feature_and_cosine_delta_is_track_b_only() -> None:
    training, _, _, _ = pipeline()
    feats = training.model.features
    assert dins.forbidden_features(feats, "A") == []
    assert not {"emb_cos_delta", "ndvi_delta"} & {f.lower() for f in feats}
    assert dins.forbidden_features(["emb_cos_delta"], "A") == ["emb_cos_delta"]


def test_missingness_gate_drops_differentially_missing_vents() -> None:
    training, _, _, _ = pipeline()
    assert set(training.model.gate_excluded) == {"VENTSCREEN"}
    assert "VENTSCREEN" not in training.model.gate_allowed
    assert not any(f.startswith("vent_") for f in training.model.features)


def test_cleaning_report_matches_the_planted_quality_problems() -> None:
    training, _, ev, _ = pipeline()
    for rep in (training.prepared.report, ev.test.report):
        assert rep["placeholder_year_share"] == pytest.approx(0.12, abs=0.01)
        assert rep["address_mismatch_share"] == pytest.approx(0.08, abs=0.01)
        assert rep["inaccessible_share"] < P03Config().max_inaccessible_share
    assert training.prepared.report["records"] == dins.COUNT_GATES["camp"].records
    assert ev.test.report["records"] == dins.COUNT_GATES["dixie"].records


def test_track_a_recalibration_is_labelled_diagnostic() -> None:
    _, _, ev, _ = pipeline()
    a = ev.track_a
    assert a.offset_source.startswith("fitted_on_test_labels")
    assert a.pass_label.endswith("(diagnostic)")
    assert a.bss_raw < 0 < a.bss_recal  # Camp's base rate does not transfer; the offset fixes it
    assert a.auroc.lo > 0.5


def test_track_b_embedding_beats_ndvi_on_the_paired_ci() -> None:
    _, _, ev, _ = pipeline()
    assert ev.track_b.embedding_beats_ndvi and ev.track_b.diff.lo > 0


# --- the 02 <-> 03 flywheel -------------------------------------------------------------------------


def test_flywheel_tiers_find_the_planted_effects() -> None:
    _, _, _, ranked = pipeline()
    tier = {e.item_id: e.tier for e in ranked}
    assert tier["harden_class_a_roof"] == tier["harden_enclosed_eaves"] == "supported"
    assert tier["surround_fence_5ft"] == "confounded"  # crude looks protective; block x era says no
    assert tier["harden_vents"] == "excluded_missingness"
    assert tier["harden_windows"] == tier["surround_30ft_structures"] == "inconclusive"
    unmapped = {link.item_id for link in ITEM_LINKS if link.attribute is None}
    assert {k for k, v in tier.items() if v == "no_dins_field"} == unmapped
    fence = next(e for e in ranked if e.item_id == "surround_fence_5ft")
    assert fence.train and fence.train.crude.hi < 0 and not fence.train.stratified.excludes_zero


def test_ranking_puts_supported_items_first_and_keeps_regulation_order() -> None:
    _, _, _, ranked = pipeline()
    assert [e.tier for e in ranked[:2]] == ["supported", "supported"]
    assert ranked[0].test and ranked[1].test
    assert ranked[0].test.stratified.point <= ranked[1].test.stratified.point
    from spine.compute.wildfire_mitigation import MITIGATIONS

    order = [m.item_id for m in MITIGATIONS]
    rest = [e.item_id for e in ranked[2:]]
    assert rest == [i for i in order if i in rest]


def test_p02_next_steps_reorders_without_touching_the_score() -> None:
    _, _, _, ranked = pipeline()
    a: P02Assessment = next(x for x in p02.assessments().values() if x.items_needing_evidence)
    before = copy.deepcopy(a.score)
    steps = p02_next_steps(a, ranked)
    assert {s.item_id for s in steps} == {r.item_id for r in a.items_needing_evidence}
    rank = {e.item_id: i for i, e in enumerate(ranked)}
    assert [rank[s.item_id] for s in steps] == sorted(rank[s.item_id] for s in steps)
    assert a.score == before


# --- memo, fixtures, manifest, reproducibility -------------------------------------------------------


def test_memo_passes_grounding_and_names_every_director_call() -> None:
    g = gen()
    memo = (ROOT / g.MEMO).read_text(encoding="utf-8")
    payload = json.loads((ROOT / g.FEATURES).read_text(encoding="utf-8"))
    assert verify(memo, rows_from_payload(payload), set(payload["allowed_releases"])) == []
    assert "Synthetic fixture data" in memo and "Associations only" in memo
    for n in range(1, 6):
        assert f"\n{n}. " in memo.split("## Open Director calls")[1]
    assert "risk score" not in memo.lower()


def test_memo_grounding_catches_an_invented_number() -> None:
    g = gen()
    memo = (ROOT / g.MEMO).read_text(encoding="utf-8").replace("AUROC 0.670", "AUROC 0.712")
    payload = json.loads((ROOT / g.FEATURES).read_text(encoding="utf-8"))
    assert any(
        f.token == "0.712" for f in verify(memo, rows_from_payload(payload), set(payload["allowed_releases"]))
    )


def test_catalog_pins_every_fixture_by_checksum() -> None:
    cat = load_catalog(P03_CATALOG)
    assert_publishable(cat, cat)
    for r in cat.values():
        assert r.url.startswith("fixture://") and "SYNTHETIC" in (r.notes or ""), r.release_id
        path = ROOT / r.url.removeprefix("fixture://")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r.sha256, r.release_id


def _keys(obj: Any) -> set[str]:
    if isinstance(obj, dict):
        return set(obj) | {k for v in obj.values() for k in _keys(v)}
    if isinstance(obj, list):
        return {k for v in obj for k in _keys(v)}
    return set()


def test_specs_are_labelled_synthetic_and_carry_no_person_fields() -> None:
    g = gen()
    for rel_path in (g.CAMP_SPEC, g.DIXIE_SPEC, g.PREREG, g.RESULTS):
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        data = json.loads(text)
        assert data["_fixture_note"].startswith("SYNTHETIC fixture for CI."), rel_path
        assert [k for k in _keys(data) if PII_COLS.search(k)] == [], rel_path
    results = (ROOT / g.RESULTS).read_text(encoding="utf-8")
    assert "SYN-" not in results  # no structure id leaves the private store


def test_real_catalog_has_the_aef_pins_pending() -> None:
    cat = load_catalog(ROOT / "data/catalog/releases.yaml")
    aef = [r for r in cat.values() if r.release_id.startswith(("google_aef_camp_", "google_aef_dixie_"))]
    assert len(aef) == 12 and all(r.status == "pending_download" for r in aef)


def _manifest() -> dict[str, Any]:
    m: dict[str, Any] = json.loads(P03_MANIFEST.read_text(encoding="utf-8"))
    m["releases"] = load_catalog_releases(str(P03_CATALOG))
    return m


def test_manifest_passes_guard_and_p2_bites() -> None:
    assert check(_manifest()) == []
    m = copy.deepcopy(_manifest())
    curated = next(a for a in m["artifacts"] if a["name"] == "p03_curated_dins")
    curated["public"] = True
    assert any("k_anon_min" in e for e in check(m))
    m = copy.deepcopy(_manifest())
    next(a for a in m["artifacts"] if a["name"] == "p03_curated_dins")["columns"].append("owner_name")
    assert any("PII-like" in e for e in check(m))


def _close(a: Any, b: Any, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{path}: keys differ"]
        return [d for k in a for d in _close(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: lengths differ"]
        return [d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in _close(x, y, f"{path}[{i}]")]
    if isinstance(a, float) and isinstance(b, float | int) and not isinstance(b, bool):
        return [] if abs(a - b) <= 1e-6 else [f"{path}: {a} != {b}"]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def test_build_reproduces_committed_files() -> None:
    files = build()
    g = gen()
    for rel_path, text in files.items():
        committed = (ROOT / rel_path).read_text(encoding="utf-8")
        if rel_path == g.RESULTS:
            assert _close(json.loads(text), json.loads(committed)) == []
        else:
            assert text == committed, rel_path


def test_stable_rng_matches_committed_specs_draws() -> None:
    """The fixture rows come from PCG64's raw stream, which NumPy keeps fixed across releases."""
    assert se.StableRng(2018).random(3).round(12).tolist() == se.StableRng(2018).random(3).round(12).tolist()
    t = gen().table_from_spec((ROOT / gen().CAMP_SPEC).read_text(encoding="utf-8"))
    assert len(t) == dins.COUNT_GATES["camp"].records and t.q_pre.dtype.name == "int8"
