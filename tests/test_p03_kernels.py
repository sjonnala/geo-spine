"""Product 03 kernels: the G-204 kit's 24 unit tests, ported, plus the pieces G-303 adds."""

from __future__ import annotations

import itertools

import numpy as np
import numpy.typing as npt
import pytest

from spine.catalog.models import LicenseClass, Provenance
from spine.compute import embedding_delta as ed
from spine.compute import survival_eval as se
from spine.compute.h3_bits import h3_parent, h3_resolution, make_h3_cell
from spine.decision.p03_config import DIRECTOR_CALLS, P03Config
from spine.identity import dins
from spine.surface.p03_publication import k_anon_aggregate

# --- DINS cleaning (kit section 1) ------------------------------------------------------------------


def test_labels() -> None:
    assert dins.label_binary("Destroyed (>50%)") == 1
    assert dins.label_binary("No Damage") == 0
    for v in ("Major (25-50%)", "Minor (10-25%)", "Affected (>0-10%)", "Inaccessible"):
        assert dins.label_binary(v) is None
    assert dins.label_ordinal("Major (25-50%)") == 3
    assert dins.label_ordinal("Inaccessible") is None
    with pytest.raises(ValueError):
        dins.label_binary("Destroyed")  # an unexpected spelling must fail loudly


def test_year_built_sentinel() -> None:
    assert dins.clean_year_built(1900) == (None, 1)
    assert dins.clean_year_built(0) == (None, 1)
    assert dins.clean_year_built(None) == (None, 1)
    assert dins.clean_year_built("1978") == (1978, 0)
    assert dins.clean_year_built(2024) == (None, 1)  # after both fires


def test_missingness_gate() -> None:
    y = [1] * 10 + [0] * 10
    cols: dict[str, list[object]] = {
        "VENTSCREEN": ["Unknown"] * 8 + ["Mesh"] * 2 + ["Mesh"] * 9 + ["Unknown"],
        "ROOFCONSTRUCTION": ["Asphalt"] * 9 + ["Unknown"] + ["Asphalt"] * 9 + ["Unknown"],
    }
    allowed, excluded = dins.missingness_gate(cols, y)
    assert allowed == ["ROOFCONSTRUCTION"]
    assert excluded == {"VENTSCREEN": dins.MissingnessGap(0.8, 0.1)}


def test_address_mismatch() -> None:
    site = ["5800 Skyway Rd, Paradise, CA 95969", "1 Pentz Road", "14 Elm St", None]
    parcel = ["5800 SKYWAY ROAD", "17 Pentz Rd", "14 ELM STREET", "9 Oak Ln"]
    assert dins.address_mismatch_share(site, parcel) == pytest.approx(1 / 3)


def test_forbidden_features() -> None:
    feats = ["slope", "year_built", "emb_cos_delta", "APN", "DEFENSIVEACTIONS"]
    assert dins.forbidden_features(feats, "A") == ["emb_cos_delta", "APN", "DEFENSIVEACTIONS"]
    assert dins.forbidden_features(feats, "B") == ["APN"]


def test_disjoint() -> None:
    dins.assert_disjoint(["c1", "c2"], ["d1"])
    with pytest.raises(AssertionError):
        dins.assert_disjoint(["c1", "x"], ["x"])


def test_count_gate_rejects_a_re_edited_layer() -> None:
    g = dins.COUNT_GATES["camp"]
    ok = [dins.DAMAGE_DESTROYED] * g.destroyed + [dins.DAMAGE_NONE] * g.no_damage
    ok += ["Inaccessible"] * (g.records - len(ok))
    dins.check_counts("camp", ok)
    with pytest.raises(dins.CountGateError, match="destroyed"):
        dins.check_counts("camp", [*ok[1:], "Inaccessible"])
    dixie = [dins.DAMAGE_NONE] * 2426 + [dins.DAMAGE_DESTROYED] * (3841 - 2426)
    dins.check_counts("dixie", dixie)  # Dixie's destroyed count is not pinned yet [U]


def test_structure_scope() -> None:
    cats = ["Single Residence", "Outbuilding", "Mixed Commercial/Residential"]
    assert dins.in_scope(cats, "residential").tolist() == [True, False, True]
    assert dins.in_scope(cats, "all").all()


# --- AlphaEarth (kit section 2) ---------------------------------------------------------------------


def _unit_rows(seed: int, n: int) -> npt.NDArray[np.float64]:
    v = se.StableRng(seed).normal((n, 64))
    out: npt.NDArray[np.float64] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return out


def test_dequantize_values() -> None:
    d = ed.dequantize(np.array([127, -127, 64, 0, -1], dtype=np.int8))
    want = [(127 / 127.5) ** 2, -((127 / 127.5) ** 2), (64 / 127.5) ** 2, 0.0, -((1 / 127.5) ** 2)]
    np.testing.assert_allclose(d, want)


def test_nodata_masks_whole_pixel() -> None:
    raw = np.array([[10] * 64, [10] * 63 + [-128]], dtype=np.int8)
    d = ed.dequantize(raw)
    assert not np.isnan(d[0]).any()
    assert np.isnan(d[1]).all()


def test_roundtrip_keeps_unit_norm_and_direction() -> None:
    v = _unit_rows(0, 500)
    back = ed.dequantize(ed.quantize(v))
    assert np.max(np.abs(np.linalg.norm(back, axis=1) - 1)) < 0.02
    assert np.max(ed.cosine_delta(v, back)) < 1e-3


def test_pyramid() -> None:
    v = _unit_rows(1, 4)
    raw = np.vstack([ed.quantize(v), np.full((1, 64), -128, dtype=np.int8)])
    out = ed.pyramid(raw)
    assert float(np.linalg.norm(out)) == pytest.approx(1.0, abs=1e-6)
    ref = ed.dequantize(raw[:4]).sum(axis=0)
    assert float(ed.cosine_delta(out, ref / np.linalg.norm(ref))[0]) < 1e-12


def test_cosine_delta() -> None:
    a = np.eye(64)[:3]
    np.testing.assert_allclose(ed.cosine_delta(a, a), 0, atol=1e-12)
    np.testing.assert_allclose(ed.cosine_delta(a[0], a[1]), 1)
    np.testing.assert_allclose(ed.cosine_delta(a[0], -a[0]), 2)


# Real AlphaEarth index row (2017 Camp tile, EPSG:32610), read 2026-11-27: UTM bounds and every 12th
# vertex of its WGS84 footprint. Each vertex is a transformed point of the UTM rectangle's boundary.
UTM_BOUNDS = (581920.0, 4341760.0, 663840.0, 4423680.0)
FOOTPRINT = [
    (-122.050997447858, 39.22126437449504),
    (-122.0449679677703, 39.66409556359122),
    (-121.8490819142232, 39.95755151458475),
    (-121.2738281410262, 39.95041197418679),
    (-121.090309870673, 39.65231987755843),
    (-121.102359837914, 39.20967153132364),
    (-121.6714781942331, 39.21755394021019),
]


def test_utm_against_real_index_polygon() -> None:
    uw, us, ue, un = UTM_BOUNDS
    pts = np.array(FOOTPRINT)
    e, n = ed.wgs84_to_utm(pts[:, 0], pts[:, 1], zone=10)
    d = np.minimum.reduce([np.abs(e - uw), np.abs(e - ue), np.abs(n - us), np.abs(n - un)])
    assert float(d.max()) < 1.0  # metres
    assert ((e > uw - 1) & (e < ue + 1) & (n > us - 1) & (n < un + 1)).all()


def test_pixel_index() -> None:
    r, c = ed.pixel_index(
        [581920.0, 581929.9, 663839.9], [4423680.0, 4423670.1, 4341760.1], 581920.0, 4423680.0
    )
    assert r.tolist() == [0, 0, 8191]
    assert c.tolist() == [0, 0, 8191]


def test_pins_cover_both_windows_and_skip_fire_years() -> None:
    assert len(ed.AEF_PINS) == 12
    assert {p.year for p in ed.pins_for("camp", "pre")} == {2017}
    assert {p.year for p in ed.pins_for("camp", "post")} == {2019}
    assert {p.year for p in ed.pins_for("dixie", "pre")} == {2020}
    assert {p.year for p in ed.pins_for("dixie", "post")} == {2022}
    assert all(p.gcs_path.startswith("gs://alphaearth_foundations/") for p in ed.AEF_PINS)


def test_check_pin_policies() -> None:
    p = ed.AEF_PINS[0]
    ed.check_pin(
        p, policy="generation_md5", live_generation=p.generation, live_md5_b64=p.md5_b64, live_bytes=p.bytes
    )
    with pytest.raises(ed.PinMismatch):
        ed.check_pin(p, policy="generation_md5", live_generation=p.generation + 1, live_md5_b64=p.md5_b64,
                     live_bytes=p.bytes)  # fmt: skip
    with pytest.raises(ed.PinMismatch):
        ed.check_pin(p, policy="sha256_download")
    ed.check_pin(p, policy="sha256_download", sha256_hex="0" * 64)


def test_embedding_delta_rows_pyramid_per_cell() -> None:
    pre = ed.dequantize(ed.quantize(_unit_rows(2, 4)))
    post = ed.dequantize(ed.quantize(_unit_rows(3, 4)))
    prov = Provenance(release_id="fixture_aef_camp_2017_2019", method_ver="0.1.0", build_id="t",
                      license_class=LicenseClass.PERMISSIVE)  # fmt: skip
    c1, c2 = make_h3_cell(20, [1] * 9), make_h3_cell(20, [2] * 9)
    rows = ed.embedding_delta_rows([c1, c1, c2, c2], pre, post, 2017, 2019, prov)
    assert [r.h3_r9 for r in rows] == [c1, c2]
    assert all(0 <= r.cosine_distance <= 2 for r in rows)
    with pytest.raises(ValueError):
        ed.embedding_delta_rows([c1], pre, post, 2017, 2019, prov)


# --- H3 strings (kit section 3) ---------------------------------------------------------------------


def test_parent_known_example() -> None:
    assert h3_resolution("8828308281fffff") == 8
    assert h3_parent("8828308281fffff", 7) == "872830828ffffff"


def test_synthetic_cells() -> None:
    c8 = make_h3_cell(20, [1, 2, 3, 4, 5, 6, 0, 3])
    assert h3_resolution(c8) == 8
    p7 = h3_parent(c8, 7)
    assert p7 == make_h3_cell(20, [1, 2, 3, 4, 5, 6, 0])
    assert h3_parent(p7, 7) == p7
    with pytest.raises(ValueError):
        h3_parent(p7, 8)


def test_h3_bits_match_the_h3_library() -> None:
    h3 = pytest.importorskip("h3")
    for base, digits in ((20, [1, 2, 3, 4, 5, 6, 0, 3]), (21, [0, 0, 6, 5, 4, 3, 2, 1]), (20, [6] * 8)):
        c8 = make_h3_cell(base, digits)
        assert h3.is_valid_cell(c8)
        assert h3.get_resolution(c8) == 8
        assert h3.cell_to_parent(c8, 7) == h3_parent(c8, 7)
    assert h3.cell_to_parent("8828308281fffff", 7) == h3_parent("8828308281fffff", 7)


# --- metrics (kit section 4) ------------------------------------------------------------------------


def test_auroc_known() -> None:
    assert se.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert se.auroc([0, 1, 0, 1], [0.5] * 4) == 0.5
    assert se.auroc([1, 1, 1, 0, 0], [0.9, 0.7, 0.4, 0.3, 0.6]) == pytest.approx(5 / 6)


def test_auroc_matches_pairwise_with_ties() -> None:
    rng = se.StableRng(3)
    y = rng.integers(2, 200)
    p = np.round(rng.random(200), 1)  # many ties
    pos, neg = p[y == 1], p[y == 0]
    brute = sum((a > b) + 0.5 * (a == b) for a, b in itertools.product(pos, neg)) / (len(pos) * len(neg))
    assert se.auroc(y, p) == pytest.approx(brute, abs=1e-12)
    with pytest.raises(ValueError):
        se.auroc([1, 1], [0.2, 0.3])


def test_brier_skill() -> None:
    y = [1, 1, 1, 0]
    assert se.brier(y, [0.75] * 4) == pytest.approx(0.1875)
    assert se.brier_skill(y, [0.75] * 4) == pytest.approx(0.0)
    assert se.brier_skill(y, [1, 1, 1, 0]) == pytest.approx(1.0)
    assert se.brier_skill(y, [0, 0, 0, 1]) < 0


def test_ece_and_table() -> None:
    assert se.ece([1, 0], [1.0, 0.0]) == pytest.approx(0.0)
    assert se.ece([0, 0], [0.95, 0.95]) == pytest.approx(0.95)
    t = se.reliability_table([1, 0, 1, 1], [0.05, 0.05, 0.95, 1.0])
    assert [r.n for r in t] == [2, 2]


def test_intercept_recalibration() -> None:
    rng = se.StableRng(4)
    y = (rng.random(2000) < 0.35).astype(int)
    p = np.clip(0.8 + 0.1 * rng.normal(2000), 0.01, 0.99)  # Camp-like over-prediction
    a = se.intercept_offset(y, p)
    q = se.apply_offset(p, a)
    assert a < 0
    assert float(q.mean()) == pytest.approx(float(y.mean()), abs=1e-6)
    assert se.auroc(y, q) == pytest.approx(se.auroc(y, p), abs=1e-12)  # rank-preserving


@pytest.fixture(scope="module")
def blocks_y() -> tuple[list[str], npt.NDArray[np.int64]]:
    rng = se.StableRng(5)
    blocks: list[str] = []
    ys: list[int] = []
    shares = 0.5 + 0.45 * rng.random(120)
    sizes = 5 + rng.integers(55, 120)
    for b in range(120):
        draws = rng.random(int(sizes[b]))
        for u in draws:
            blocks.append(f"b{b:03d}")
            ys.append(int(u < shares[b]))
    return blocks, np.array(ys, dtype=np.int64)


def test_block_split_constraints(blocks_y: tuple[list[str], npt.NDArray[np.int64]]) -> None:
    blocks, y = blocks_y
    m = se.block_split(blocks, y)
    b = np.array(blocks)
    assert not set(b[m]) & set(b[~m])  # no block on both sides
    assert abs(m.mean() - 0.70) < 0.02 + 1e-9
    assert abs(y[m].mean() - y[~m].mean()) <= 0.03
    np.testing.assert_array_equal(m, se.block_split(blocks, y))  # seeded


def test_bootstrap_brackets_point_and_paired_zero(blocks_y: tuple[list[str], npt.NDArray[np.int64]]) -> None:
    blocks, y = blocks_y
    p = np.clip(0.6 + 0.25 * (2 * y - 1) + 0.3 * se.StableRng(6).normal(len(y)), 0, 1)
    iv = se.block_bootstrap(y, p, blocks, reps=300)
    assert iv.lo <= iv.point <= iv.hi
    assert iv.n_valid > 290
    d = se.paired_block_bootstrap_diff(y, p, p, blocks, reps=50)
    assert (d.point, d.lo, d.hi) == (0.0, 0.0, 0.0)


def test_logistic_hash_and_permutation(blocks_y: tuple[list[str], npt.NDArray[np.int64]]) -> None:
    blocks, _ = blocks_y
    rng = se.StableRng(7)
    n = len(blocks)
    x = rng.normal((n, 3))
    z = 2.0 * x[:, 0] - 1.0 * x[:, 1]
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    w = se.fit_logistic(x, y, l2=0.1)
    assert w[1] > 1.0
    assert w[2] < -0.4
    assert abs(w[3]) < 0.3
    h = se.model_hash({"w": w, "features": ["a", "b", "c"]})
    assert h == se.model_hash({"features": ["a", "b", "c"], "w": w.copy()})
    assert h != se.model_hash({"w": w + 1e-6, "features": ["a", "b", "c"]})
    base, imp = se.grouped_permutation_importance(
        lambda m: se.predict_logistic(w, m), x, y, {"x0": [0], "x1x2": [1, 2], "noise": [2]}, blocks, reps=60
    )
    assert base > 0.5
    assert imp["x0"].point > 0.1
    assert imp["x0"].lo > 0.0  # CI excludes 0
    assert abs(imp["noise"].point) < 0.02


def test_stable_rng_is_reproducible_and_uniform() -> None:
    a, b = se.StableRng(11).random(10_000), se.StableRng(11).random(10_000)
    np.testing.assert_array_equal(a, b)
    assert a.min() >= 0 and a.max() < 1 and abs(a.mean() - 0.5) < 0.01
    assert sorted(se.StableRng(1).permutation(50).tolist()) == list(range(50))


def test_mantel_haenszel_removes_a_confounder() -> None:
    """Exposure is common in the low-risk stratum only; inside each stratum it does nothing."""
    # low-risk stratum: 10% loss whether exposed or not; high-risk stratum: 90% either way
    y = np.array([0] * 90 + [1] * 10 + [0] * 9 + [1] * 1 + [0] * 10 + [1] * 90 + [0] * 1 + [1] * 9)
    exposed = np.array([1] * 100 + [0] * 10 + [0] * 100 + [1] * 10)
    strata = ["low"] * 110 + ["high"] * 110
    assert se.crude_risk_difference(y, exposed) < -0.5
    assert se.mh_risk_difference(y, exposed, strata) == pytest.approx(0.0, abs=1e-12)
    assert se.informative_strata(exposed, strata) == 2
    assert np.isnan(se.mh_risk_difference(y, np.ones(len(y)), strata))


# --- publication (kit section 5) and config ---------------------------------------------------------


def test_k_anon() -> None:
    a = make_h3_cell(20, [1, 2, 3, 4, 5, 6, 0, 1])
    b = make_h3_cell(20, [1, 2, 3, 4, 5, 6, 0, 2])  # same res-7 parent as a
    c = make_h3_cell(20, [1, 2, 3, 4, 5, 6, 1, 1])
    cells = [a] * 12 + [b] * 3 + [c] * 9
    y = [1] * 6 + [0] * 6 + [1] * 3 + [0] * 9
    pub = k_anon_aggregate(cells, y)
    assert [(x.cell, x.n, x.destroyed, x.destroyed_share) for x in pub.cells] == [(a, 12, 6, 0.5)]
    assert sorted(pub.suppressed) == sorted([b, c])
    assert pub.secondary_risk_parents == tuple(sorted([h3_parent(b, 7), h3_parent(c, 7)]))
    with pytest.raises(ValueError):
        k_anon_aggregate(cells, y, k_min=5)


def test_res7_fallback_pools_only_two_or_more_suppressed_children() -> None:
    kids = [make_h3_cell(20, [1, 2, 3, 4, 5, 6, 0, d]) for d in range(3)]
    lone = make_h3_cell(20, [1, 2, 3, 4, 5, 6, 1, 0])
    cells = [kids[0]] * 6 + [kids[1]] * 5 + [kids[2]] * 12 + [lone] * 9
    y = [1] * len(cells)
    only = k_anon_aggregate(cells, y)
    fall = k_anon_aggregate(cells, y, policy="res8_with_res7_fallback")
    assert only.res7_remainders == 0 and only.structures_published == 12
    assert fall.res7_remainders == 1 and fall.structures_published == 12 + 11  # the lone cell stays hidden
    assert [c.cell for c in fall.cells if c.res == 7] == [h3_parent(kids[0], 7)]


def test_config_defaults_are_the_kit_recommendations() -> None:
    cfg = P03Config()
    assert (cfg.aef_pin_policy, cfg.recalibration, cfg.publication, cfg.structure_scope) == (
        "generation_md5",
        "diagnostic",
        "res8_only",
        "residential",
    )
    assert (cfg.seed, cfg.reps, cfg.k_min) == (20261127, 500, 10)
    assert [c.number for c in DIRECTOR_CALLS] == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        P03Config(recalibration="preregistered")
    with pytest.raises(ValueError):
        P03Config(preregistered_offset=-1.0)
    with pytest.raises(ValueError):
        P03Config(k_min=5)
    assert P03Config(recalibration="preregistered", preregistered_offset=-2.0).preregistered_offset == -2.0
