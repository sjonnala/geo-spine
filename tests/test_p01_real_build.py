"""Product 01 real-data build (Gate G1 step 3), tested on SYNTHETIC inputs only.

No real CDSS, ACS or TIGER file is read here. Every input is generated in a temp folder with the
real files' layouts (CDSS's 17 columns, ACS Table-Based Summary File rows, TIGER dBASE/shapefile).
"""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import build_p01_santa_clara as build
import h3
import pyarrow.parquet as pq
import pytest
import yaml

from spine.catalog.models import LicenseClass, Provenance
from spine.compute.children_alloc import round_preserving_total, split_tracts_to_block_groups, spread_to_cells
from spine.identity.cdss_real import CdssConfig, CurationStats, alias_rows, curate_real_cdss
from spine.identity.geocode import (
    AddressRangeIndex,
    census_batch_points,
    interpolate,
    normalize_street,
    split_address,
)
from spine.identity.tiger_io import iter_acs_rows, read_dbf, read_shapefile_zip
from support.shapefile_writer import dbf_bytes, square, write_shapefile_zip

ROOT = Path(__file__).resolve().parents[1]
REAL_CONFIG = ROOT / "data" / "config" / "p01_real_build.yaml"
CDSS_COLS = [
    "facility_type",
    "facility_number",
    "facility_name",
    "licensee",
    "facility_administrator",
    "facility_telephone_number",
    "facility_address",
    "facility_city",
    "facility_state",
    "facility_zip",
    "county_name",
    "regional_office",
    "facility_capacity",
    "facility_status",
    "license_first_date",
    "closed_date",
    "file_date",
]
ADDR_FIELDS = [(n, 12) for n in ("TLID", "LFROMHN", "LTOHN", "RFROMHN", "RTOHN")] + [
    ("FULLNAME", 40),
    ("ZIPL", 5),
    ("ZIPR", 5),
    ("PARITYL", 1),
    ("PARITYR", 1),
]
# Synthetic "Main Ave": west-east line at lat 37.30, odd numbers on the left, even on the right.
MAIN = {
    "TLID": "1",
    "FULLNAME": "Main Ave",
    "LFROMHN": "101",
    "LTOHN": "199",
    "RFROMHN": "100",
    "RTOHN": "198",
    "ZIPL": "95000",
    "ZIPR": "95000",
    "PARITYL": "O",
    "PARITYR": "E",
}
MAIN_LINE = [[(-121.90, 37.30), (-121.88, 37.30)]]


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = yaml.safe_load(REAL_CONFIG.read_text(encoding="utf-8"))
    return cfg


def _prov(rid: str = "fixture_cdss_2025-05-27") -> Provenance:
    return Provenance(release_id=rid, method_ver="0.1.0", build_id="t", license_class=LicenseClass.RESTRICTED)


def _cdss_row(**kw: str) -> dict[str, str]:
    row = dict.fromkeys(CDSS_COLS, "")
    row.update(
        facility_type="DAY CARE CENTER",
        facility_name="Synthetic Center",
        licensee="SYNTHETIC LICENSEE",
        facility_telephone_number="(000) 000-0000",
        county_name="SANTA CLARA",
        facility_status="LICENSED",
        facility_capacity="40",
        facility_zip="95000",
        file_date="05252025",
    )
    row.update(kw)
    return row


# --- address normalization and the TIGER range locator -------------------------------------------


def test_normalize_street_matches_tiger_style() -> None:
    assert normalize_street("SOUTH WINCHESTER BOULEVARD, #120") == "S WINCHESTER BLVD"
    assert normalize_street("S. Saratoga-Sunnyvale Rd") == "S SARATOGA SUNNYVALE RD"
    assert normalize_street("NORTH FIRST STREET BLDG 2") == "N 1ST ST"
    assert split_address("4115 JACKOL DRIVE, BLDG 3 & 4") == (4115, "JACKOL DR")
    assert split_address("BLDG 270 R.T. JONES ROAD") is None
    assert split_address("12-B MAIN AVENUE") == (12, "MAIN AVE")


def test_interpolate_along_polyline() -> None:
    lat, lon = interpolate(((-121.0, 37.0), (-120.0, 37.0)), 0.25)
    assert lat == pytest.approx(37.0) and lon == pytest.approx(-120.75)


def _index(*extra: tuple[dict[str, str], list[list[tuple[float, float]]]]) -> AddressRangeIndex:
    return AddressRangeIndex.from_addrfeat([(MAIN, MAIN_LINE), *extra])


def test_locator_zip_and_parity_pass() -> None:
    hit = _index().locate("150 MAIN AVENUE", "95000")
    assert hit is not None and hit[2] == "zip"
    assert hit[1] == pytest.approx(-121.89, abs=5e-4) and hit[0] == pytest.approx(37.30)


def test_locator_relaxes_parity_but_never_the_zip() -> None:
    one_sided = dict(MAIN, LFROMHN="", LTOHN="")  # odd side has no range
    hit = AddressRangeIndex.from_addrfeat([(one_sided, MAIN_LINE)]).locate("151 MAIN AVE", "95000")
    assert hit is not None and hit[2] == "zip_any_parity"
    assert _index().locate("150 MAIN AVE", "95999") is None  # right street, wrong ZIP: no guess
    far = dict(MAIN, TLID="2", ZIPL="95111", ZIPR="95111")
    namesake = _index((far, [[(-121.60, 37.10), (-121.58, 37.10)]]))
    hit = namesake.locate("150 MAIN AVE", "95111")
    assert hit is not None and hit[2] == "zip" and hit[1] == pytest.approx(-121.59, abs=5e-4)
    assert _index().locate("999 MAIN AVE", "95000") is None


def test_locator_trims_unit_junk_and_house_letters() -> None:
    assert _index().locate("150 MAIN AVENUE T-1", "95000") is not None
    assert _index().locate("150 A MAIN AVE", "95000") is not None


# --- CDSS curation through the column-alias config ------------------------------------------------


def test_alias_drops_unlisted_columns_and_requires_configured_ones() -> None:
    cfg = CdssConfig.from_dict(_cfg())
    (row,) = alias_rows([_cdss_row()], cfg.columns)
    assert set(row) == set(cfg.columns)
    assert not {"licensee", "facility_name", "facility_telephone_number"} & set(row)
    bad = _cdss_row()
    del bad["facility_zip"]
    with pytest.raises(KeyError, match="facility_zip"):
        alias_rows([bad], cfg.columns)


def test_curation_applies_status_type_and_placement_rules() -> None:
    cfg = CdssConfig.from_dict(_cfg())
    rows = [
        _cdss_row(facility_number="C1", facility_address="150 MAIN AVENUE"),
        _cdss_row(facility_number="C2", facility_address="5 NOWHERE LANE"),  # unmatched -> ZIP point
        _cdss_row(facility_number="C3", facility_address="5 NOWHERE LANE", facility_zip="99999"),  # no ZIP
        _cdss_row(
            facility_number="S1", facility_type="SCHOOL AGE DAY CARE CENTER", facility_address="150 MAIN AVE"
        ),
        _cdss_row(facility_number="X1", facility_status="CLOSED", facility_address="150 MAIN AVE"),
        _cdss_row(facility_number="O1", county_name="ALAMEDA", facility_address="150 MAIN AVE"),
        _cdss_row(
            facility_number="H1",
            facility_type="FAMILY DAY CARE HOME",
            facility_address="Unavailable",
            facility_capacity="14",
        ),
    ]
    st = CurationStats()
    placed = curate_real_cdss(rows, cfg, _prov(), _index().locate, {"95000": (37.31, -121.89)}, st)
    got = {p.facility.facility_id: (p.facility.kind, p.facility.location_precision, p.reason) for p in placed}
    assert got == {
        "C1": ("childcare_center", "street", "address_matched_zip"),
        "C2": ("childcare_center", "zip_centroid", "address_unmatched"),
        "C3": ("childcare_center", "suppressed", "no_zip"),
        "H1": ("family_childcare_home", "zip_centroid", "address_withheld"),
    }
    assert st.rows_in_county == 6 and st.excluded_by_type == {"SCHOOL AGE DAY CARE CENTER": 1}
    assert st.by_status["CLOSED"] == 1
    h1 = next(p for p in placed if p.facility.facility_id == "H1")
    assert h1.facility.h3_r8 == h3.latlng_to_cell(37.31, -121.89, 8)


def test_census_geocoder_point_wins_then_tiger_then_zip() -> None:
    cfg = CdssConfig.from_dict(_cfg())
    rows = [
        _cdss_row(facility_number="C1", facility_address="150 MAIN AVENUE"),
        _cdss_row(facility_number="C2", facility_address="5 NOWHERE LANE"),
        _cdss_row(facility_number="H1", facility_type="FAMILY DAY CARE HOME", facility_address="Unavailable"),
    ]
    census = census_batch_points(
        [
            ["C1", "150 MAIN AVE, X, CA, 95000", "Match", "Exact", "150 MAIN AVE", "-121.8,37.4", "1", "R"],
            ["C2", "5 NOWHERE LANE, X, CA, 95000", "No_Match"],
            ["C3", "1 TIE ST, X, CA, 95000", "Tie"],
            ["H1", "1 HOME ST", "Match", "Exact", "1 HOME ST", "-121.7,37.5", "2", "L"],
        ]
    )
    assert census == {"C1": (37.4, -121.8), "H1": (37.5, -121.7)}
    placed = curate_real_cdss(rows, cfg, _prov(), _index().locate, {"95000": (37.31, -121.89)}, None, census)
    by_id = {p.facility.facility_id: p for p in placed}
    assert (by_id["C1"].reason, by_id["C1"].lat, by_id["C1"].lon) == (
        "address_matched_census_geocoder",
        37.4,
        -121.8,
    )
    assert by_id["C2"].reason == "address_unmatched"
    assert by_id["H1"].reason == "address_withheld"  # homes never take a street point


# --- children allocation ----------------------------------------------------------------------------


def test_tract_split_by_under5_share_conserves_totals() -> None:
    bg, orphans = split_tracts_to_block_groups(
        {"06085000100": 100, "06085000200": 10, "06085000300": 7},
        {"060850001001": 30, "060850001002": 10, "060850002001": 0, "060850002002": 0},
    )
    assert bg["060850001001"] == pytest.approx(75) and bg["060850001002"] == pytest.approx(25)
    assert bg["060850002001"] == pytest.approx(5)  # zero under-5 in the tract: even split
    assert orphans == ["06085000300"]


def test_spread_and_round_preserve_the_total() -> None:
    cells = spread_to_cells({"a": 10.0, "b": 1.0}, {"a": ["c1", "c2", "c3"], "b": []}, {"b": "c9"})
    assert cells["c9"] == pytest.approx(1.0) and cells["c1"] == pytest.approx(10 / 3)
    rounded = round_preserving_total(cells)
    assert sum(rounded.values()) == 11 and rounded == round_preserving_total(dict(reversed(cells.items())))


def test_readers_parse_dbf_and_acs_rows() -> None:
    rows = read_dbf(dbf_bytes([("GEOID", 5), ("NAME", 8)], [{"GEOID": "06085", "NAME": "Synth"}]))
    assert rows == [{"GEOID": "06085", "NAME": "Synth"}]
    lines = ["GEO_ID|B_E001", "1400000US06085000100|5", "1400000US06001000100|9"]
    assert [r["B_E001"] for r in iter_acs_rows(lines, "1400000US06085")] == ["5"]


# --- end to end on a synthetic raw folder -----------------------------------------------------------


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_raw(raw: Path) -> dict[str, str]:
    for d in ("cdss", "acs", "tiger", "gazetteer", "geocoder"):
        (raw / d).mkdir(parents=True)
    files = {
        "cdss_ccl_centers_2025-05-27": "cdss/centers.csv",
        "cdss_ccl_fcch_2025-05-27": "cdss/fcch.csv",
        "acs5_2024": "acs/b09001.dat",
        "acs5_2024_b01001": "acs/b01001.dat",
        "tiger_2024_06_tract": "tiger/tract.zip",
        "tiger_2024_06_bg": "tiger/bg.zip",
        "tiger_2024_06085_addrfeat": "tiger/addrfeat.zip",
        "census_gaz_zcta_2024": "gazetteer/zcta.zip",
        "census_geocoder_cdss_centers_2026-12-22": "geocoder/batch.csv",
    }
    for name, rows in (
        (
            "centers",
            [
                _cdss_row(facility_number="C1", facility_address="150 MAIN AVENUE", facility_capacity="60"),
                _cdss_row(facility_number="C2", facility_address="7 ELM ST", facility_capacity="30"),
                _cdss_row(facility_number="C4", facility_address="9 OAK ST", facility_capacity="20"),
                _cdss_row(facility_number="S1", facility_type="SCHOOL AGE DAY CARE CENTER"),
            ],
        ),
        (
            "fcch",
            [
                _cdss_row(
                    facility_number="H1",
                    facility_type="FAMILY DAY CARE HOME",
                    facility_address="Unavailable",
                    facility_capacity="14",
                )
            ],
        ),
    ):
        with (raw / f"cdss/{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CDSS_COLS)
            w.writeheader()
            w.writerows(rows)
    (raw / "acs/b09001.dat").write_text(
        "GEO_ID|B09001_E001|B09001_E003|B09001_E004|B09001_E005\n"
        "0500000US06085|500|60|30|10\n1400000US06085000100|500|60|30|10\n",
        encoding="utf-8",
    )
    (raw / "acs/b01001.dat").write_text(
        "GEO_ID|B01001_E001|B01001_E003|B01001_E027\n"
        "1500000US060850001001|900|30|30\n1500000US060850001002|900|10|10\n",
        encoding="utf-8",
    )
    bg_fields = [("STATEFP", 2), ("COUNTYFP", 3), ("GEOID", 12), ("INTPTLAT", 11), ("INTPTLON", 12)]
    bgs = [
        {
            "STATEFP": "06",
            "COUNTYFP": "085",
            "GEOID": "060850001001",
            "INTPTLAT": "+37.315",
            "INTPTLON": "-121.915",
        },
        {
            "STATEFP": "06",
            "COUNTYFP": "085",
            "GEOID": "060850001002",
            "INTPTLAT": "+37.315",
            "INTPTLON": "-121.885",
        },
    ]
    write_shapefile_zip(
        raw / "tiger/bg.zip",
        "bg",
        5,
        bg_fields,
        bgs,
        [[square(-121.93, 37.30, 0.03)], [square(-121.90, 37.30, 0.03)]],
    )
    write_shapefile_zip(
        raw / "tiger/tract.zip",
        "tract",
        5,
        [("GEOID", 11), ("INTPTLAT", 11), ("INTPTLON", 12)],
        [{"GEOID": "06085000100", "INTPTLAT": "+37.315", "INTPTLON": "-121.900"}],
        [[square(-121.93, 37.30, 0.06)]],
    )
    write_shapefile_zip(raw / "tiger/addrfeat.zip", "addrfeat", 3, ADDR_FIELDS, [MAIN], [MAIN_LINE])
    with zipfile.ZipFile(raw / "gazetteer/zcta.zip", "w") as zf:
        zf.writestr("zcta.txt", "GEOID\tINTPTLAT\tINTPTLONG   \n95000\t37.31\t-121.89\n")
    (raw / "geocoder/batch.csv").write_text(
        '"C2","7 ELM ST, SYNTH, CA, 95000","Match","Exact","7 ELM ST, SYNTH, CA, 95000",'
        '"-121.905,37.305","9","L"\n"C4","9 OAK ST, SYNTH, CA, 95000","No_Match"\n',
        encoding="utf-8",
    )
    return files


def _catalog_and_config(tmp: Path, raw: Path, files: dict[str, str]) -> tuple[Path, Path]:
    rows = [
        {
            "release_id": rid,
            "source_id": "fixture",
            "vintage": "2024",
            "url": f"fixture://{rel}",
            "sha256": _sha(raw / rel),
            "license_spdx": "LicenseRef-fixture",
            "license_class": "public_domain",
            "commercial_ok": True,
            "retrieved_at": "2026-12-22T00:00:00Z",
            "status": "pinned",
        }
        for rid, rel in files.items()
    ]
    cat = tmp / "releases.yaml"
    cat.write_text(yaml.safe_dump({"releases": rows}), encoding="utf-8")
    cfg = _cfg()
    assert list(cfg["inputs"]) == list(files)  # same release ids as the real build, synthetic files
    cfg["inputs"] = files
    cfg_path = tmp / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cat, cfg_path


def test_end_to_end_on_synthetic_raw_files(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    files = _write_raw(raw)
    cat, cfg_path = _catalog_and_config(tmp_path, raw, files)
    out = tmp_path / "out"
    assert (
        build.main(["--raw", str(raw), "--out", str(out), "--config", str(cfg_path), "--catalog", str(cat)])
        == 0
    )
    fac = pq.read_table(out / "facility.parquet")
    assert fac.column_names == [
        "facility_id",
        "gers_id",
        "kind",
        "licensed_capacity",
        "status",
        "location_precision",
        "h3_r8",
        "geom",
        "release_id",
        "method_ver",
        "build_id",
        "license_class",
    ]
    assert json.loads(fac.schema.metadata[b"geo"])["primary_column"] == "geom"
    prec = dict(
        zip(fac.column("facility_id").to_pylist(), fac.column("location_precision").to_pylist(), strict=True)
    )
    assert prec == {"C1": "street", "C2": "street", "C4": "zip_centroid", "H1": "zip_centroid"}  # no S1
    kids = pq.read_table(out / "children.parquet").to_pylist()
    assert sum(r["children_0_5"] for r in kids) == 100 and {r["release_id"] for r in kids} == {"acs5_2024"}
    summary = json.loads((out / "build_summary.json").read_text())
    assert summary["children"]["county_b09001_0_5"] == summary["children"]["cell_sum"] == 100
    assert summary["seats"]["seats_counted_0_5"] == 124
    assert summary["seats"]["zip_centroid_seat_share_county"] == pytest.approx(34 / 124, abs=1e-4)
    placement = summary["facilities"]["cdss_ccl_centers_2025-05-27"]["placement"]
    assert placement == {
        "address_matched_census_geocoder": 1,
        "address_matched_zip": 1,
        "address_unmatched": 1,
    }
    assert (out / "geocode_unmatched.csv").read_text().splitlines()[1:] == [
        "C4,zip_centroid,address_unmatched"
    ]


def test_checksum_mismatch_stops_the_build(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    files = _write_raw(raw)
    cat, cfg_path = _catalog_and_config(tmp_path, raw, files)
    (raw / files["acs5_2024"]).write_text("tampered\n", encoding="utf-8")
    with pytest.raises(build.ChecksumError, match="acs5_2024"):
        build.main(
            [
                "--raw",
                str(raw),
                "--out",
                str(tmp_path / "o"),
                "--config",
                str(cfg_path),
                "--catalog",
                str(cat),
            ]
        )


def test_refuses_output_inside_the_repository(tmp_path: Path) -> None:
    assert build.main(["--raw", str(tmp_path), "--out", str(ROOT / "data" / "real_out")]) == 2
    assert not (ROOT / "data" / "real_out").exists()


def test_real_config_records_the_director_decisions() -> None:
    cfg = _cfg()
    assert cfg["access"] == {
        "d0_minutes": 15,
        "decay": "binary",
        "sensitivity_minutes": [10, 20],
        "max_zip_centroid_seat_share": 0.5,
    }
    assert cfg["children"]["acs_release"] == "acs5_2024" and cfg["publish_per_cell_table"] is False
    assert "SCHOOL AGE DAY CARE CENTER" in cfg["cdss_excluded_types"]
    assert set(cfg["cdss_columns"].values()) <= set(CDSS_COLS)
    assert not {"licensee", "facility_name", "facility_telephone_number"} & set(cfg["cdss_columns"].values())


def test_shapefile_reader_pairs_rows_with_shapes(tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    write_shapefile_zip(path, "a", 3, ADDR_FIELDS, [MAIN], [MAIN_LINE])
    ((row, parts),) = read_shapefile_zip(path)
    assert row["FULLNAME"] == "Main Ave" and parts == MAIN_LINE
