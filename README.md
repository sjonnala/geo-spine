# geo-spine

**One Spine, Six Products.** An H3-keyed geospatial spine: pinned data releases, deterministic kernels,
first-class abstention, and memos whose every number is checked against the data.

Wave G2 shipped the five bounded contexts, the release catalog, the CI guards, Kernel #1 (Isochrone Diff)
and the Product 01 Santa Clara childcare **licensed-capacity gap** scaffold. Wave G3 (G-301) moves Product 01
to **2SFCA** (Kernel #2), adds licence rule L4 for restricted inputs, a pinned Valhalla compose file with a
replayable HTTP client, and a static MapLibre + PMTiles viewer. Wave G4 (G-302) adds Product 02, the
California **Insurability Copilot**, on the same spine. Wave G5 (G-303) adds Product 03, the Camp (2018) and
Dixie (2021) **survivor analysis** with the AlphaEarth embedding-delta kernel, and feeds its evidence back into
Product 02's mitigation order. G-402 adds Product 05, an **EUDR plot evidence pack**: a pre-flight GeoJSON
validator, per-plot evidence triage, a grounded memo verifier and a deterministic audit receipt.

All Santa Clara data in `tests/fixtures/` is **synthetic**. The Valhalla isochrone fixture and the
origin-destination matrix cassette are hand-built, not recordings from a Valhalla server. The Butte County
Product 02 data in `tests/fixtures/butte/` is synthetic too, and so is the Camp and Dixie data in
`tests/fixtures/p03/`: no real DINS record, structure, address or AlphaEarth pixel. The Product 05 plots and
layer summaries in `tests/fixtures/p05/` are synthetic as well, so its results check the pipeline, not real
plots.

## Product 02: Insurability Copilot
A homeowner tool for 10 CCR § 2644.9, California's "Safer from Wildfires" rule. It is not a risk score.
- `compute.wildfire_mitigation` scores how well the 12 § 2644.9(d)(1) mitigation items are documented
  (open data counts most, then a photo-backed attestation, then a plain one), and joins LANDFIRE canopy and
  3DEP slope to the structure's H3 res-9 cell. Cell ids stay internal.
- `decision.insurability_copilot` takes an allow-listed intake (no names, APNs or addresses), runs a
  five-reason abstention gate (out_of_domain, license_blocked, insufficient_coverage, stale_release,
  conflicting_evidence), and builds the appeal packet and the (h), (h)(4) and (i) deadlines.
- `surface.p02_memo` writes the evidence memo and draft letters. Every figure, regulation number and rubric
  parameter is a row of a pinned release, so ADR-004 grounding checks them all.
- `web/p02-insurability-copilot/` is a zero-build viewer. Its deadline calendar mirrors the Python one and
  is parity-tested through node. It never contacts an insurer; the homeowner sends every letter.

## Product 03: Camp + Dixie survivor analysis
Built from the approved G-204 Survival Reference Kit. Camp trains, Dixie tests, and Dixie is opened once.
- `compute.embedding_delta` (the embedding-delta kernel, numbered #3 on the task board; note that
  `wildfire_mitigation` also calls itself Kernel #3) dequantizes AlphaEarth 64-D vectors and computes the
  pre/post cosine delta per H3 res-9 cell. The 12 annual tiles are pinned by GCS generation and md5.
- `compute.survival_eval` holds the deterministic statistics: ridge logistic, AUROC, Brier skill, ECE,
  calibration-in-the-large, res-7 block bootstrap, grouped permutation importance, and the Mantel-Haenszel
  risk difference stratified by res-7 block and code era.
- `identity.dins` applies the DINS row rules: count gates, YEARBUILT sentinels, the differential-missingness
  gate, and the PII and post-fire feature bans.
- `decision.p03_protocol` trains on Camp only and freezes the model by hash; `decision.p03_evaluate` opens
  Dixie only after the hash matches the pre-registration. Track A is ex-ante; Track B (cosine delta vs NDVI)
  is detection only.
- `decision.p03_flywheel` tiers each Product 02 mitigation (supported, confounded, not replicated and so on)
  and re-ranks the next steps without changing the Product 02 score. Associations only, never causation.
- `surface.p03_publication` publishes res-8 cells with k >= 10; `surface.p03_memo` writes a grounded memo.
- The five Director calls still open after G-204 are config fields in `decision.p03_config`.

## Product 05: EUDR plot evidence pack
Built from the approved G-401 spec and the Director's rulings on G-402. It gives a per-plot triage level and
cited numbers for a human reviewer; it never says a plot is compliant, deforestation-free or legal.
- `compute.p05_preflight` checks a plot file against the EUDR Information System's GeoJSON rules and the
  Art. 2(28) rule of Reg. (EU) 2023/1115 (unchanged by 2025/2650): 25 MB cap, WGS84 `[lon, lat]`, accepted
  geometry types, closed rings with no holes, crossings or 6-decimal duplicates, numeric `Area`, a polygon
  for non-cattle plots over 4 ha, the 4 ha point disc (112.84 m), geodesic area with a 5 % warning, and
  Art. 4a(5) address-only records from micro and small primary operators (never remotely assessable).
- `compute.p05_layers` turns clipped pixels into `forest2020_frac` (JRC GFC2020 V3),
  `hansen_loss_ha_2021_2025` (Hansen v1.13 loss years 21..25; 20 is 2020 and excluded) and
  `aef_cos_delta_p95`. The last one calls `compute.embedding_delta`'s `dequantize` and `cosine_delta` (the
  G-204 kernel the board calls Kernel #3) and has no arithmetic of its own.
- `decision.p05_triage` returns green, amber, red or not_assessable with reason codes and a facts table.
  The AlphaEarth delta can raise amber but never red alone; any cross-layer disagreement goes to amber.
- `decision.p05_config` holds the pre-registered thresholds, dataset pins and the cocoa CI/GH launch profile
  in one JSON document with a SHA-256 `config_hash` (`data/config/p05_triage_config.json`);
  `calibration_status` is `UNCONFIRMED_SYNTHETIC` until real labelled plots are scored.
- `decision.p05_grounding` is the G-401 section 4 `ground_memo` contract: same-sentence `{f:id}` citations,
  written-precision matching, a reviewed constants table matched on whole tokens (fails safe).
- `surface.p05_receipt` and `surface.p05_cli` emit one canonical JSON receipt per batch with
  `receipt_sha256`, provenance, attributions and the JRC non-binding and Copernicus no-warranty notes. A
  memo that fails grounding blocks release. `ProducerName` is never stored or printed; with
  `P05_PRODUCER_SALT` set, plots carry a salted `producer_hash`.

## Why 2SFCA
The Wave G2 ratio gave each cell every seat within 15 minutes, so a seat reachable from five cells was
counted five times. 2SFCA (Luo & Wang 2003) first divides each facility's licensed seats by all children who
can reach it, then sums those shares per cell. Summed over cells, allocated seats equal the licensed seats of
reachable facilities exactly; `tests/test_childcare_gap.py` proves it on the fixtures. Facilities no cell can
reach are reported as orphans, not allocated.

## Layout
```
src/spine/
  catalog/    Source Catalog: DatasetRelease, Provenance, releases.yaml loader + publish gate (ADR-001)
  identity/   Spatial Identity: Parcel, Structure, Place, Facility; CDSS curation drops licensee names
  compute/    Kernels: #1 isochrone_diff, #2 two_sfca; valhalla_client (live/record/replay); adr003_sql
  compute/    ... wildfire_mitigation (Product 02 documentation scorer + res-9 exposure join)
  decision/   Score / Evidence / Recommendation, grounding_verifier (ADR-004), childcare_gap (Product 01),
              insurability_copilot (Product 02 gate, appeal packet, deadlines)
  surface/    Tileset / Memo / ApiResource, p01_memo (gap memo + FFN disclaimer), p01_tiles (map export),
              p02_memo (evidence memo + draft letters)
  */p05_*     Product 05 EUDR evidence pack: preflight, layers (compute), config, triage, grounding
              (decision), receipt + CLI (surface), producer hashing (identity)
data/config/p05_triage_config.json pre-registered Product 05 triage config and its config_hash
data/catalog/releases.yaml        G-101 source catalog seed (all rows pending_download)
data/manifests/                   build manifests checked by the licence guard
docs/adr/ADR-001..005             architecture decisions (from G-102)
tools/ci/license_guard.py         ADR-005 licensing + privacy guard (L1-L4, P1-P2)
docker/valhalla/compose.yaml      pinned Valhalla 3.9.3 (amd64 + arm64), Oracle A1 sizing notes
web/p01-access-gap/               static MapLibre GL JS + PMTiles viewer for Product 01
web/p02-insurability-copilot/     zero-build appeal-card viewer for Product 02
tests/fixtures/valhalla/cassettes/ replay recordings for the Valhalla client (synthetic in CI)
tools/fixtures/                   deterministic generator for the synthetic fixtures
tests/                            pytest suite; tests/fixtures/ holds the synthetic Santa Clara data
```
Imports point one way only: **Catalog → Identity → Compute → Decision → Surface** (import-linter contract
in `pyproject.toml`, plus `tests/test_boundaries.py`).

## Run
```bash
python3 -m pip install -e ".[dev]"
make ci          # lint, typecheck, import boundaries, catalog, licence guard, memo grounding, pytest
make fixtures    # regenerate the synthetic fixtures, cassette, viewer data and pinned checksums
make fixtures-p02 # regenerate the synthetic Butte County fixtures, memos and viewer cards (needs h3)
make fixtures-p03 # regenerate the synthetic Camp + Dixie fixtures, pre-registration and memo (numpy only)
make fixtures-p05 # regenerate the synthetic Product 05 plots, layer summaries and triage config (numpy only)
make p05-receipt # run the Product 05 CLI on the synthetic plots (also part of make ci)
make tiles       # build tiles/01/fixture-g301.pmtiles (needs tippecanoe)
make valhalla-up # start a local Valhalla (needs Docker and an OSM extract in docker/valhalla/custom_files)
```
The Valhalla client runs in `replay` mode unless `VALHALLA_MODE=live` or `record` is set; CI only replays.
`tests/test_duckdb_adr003.py::test_adr003_sql_native_extensions` needs DuckDB's `spatial` and `h3`
extensions and skips (never fakes) when they can't be downloaded; the shim variant always runs.

## Attribution
Routing data, when built, is © OpenStreetMap contributors (ODbL-1.0). See `data/catalog/releases.yaml` for
each source's licence and attribution notes. AlphaEarth embeddings, when used: "The AlphaEarth Foundations
Satellite Embedding dataset is produced by Google and Google DeepMind." (CC-BY-4.0). Product 05 receipts also
cite JRC GFC2020 V3 (Bourgoin et al. 2025), Hansen GFC v1.13 (Hansen et al. 2013, CC-BY-4.0) and "Contains
modified Copernicus Sentinel data [Year]".
