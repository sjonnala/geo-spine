PY ?= python3

.PHONY: ci test lint typecheck boundaries license-guard verify-memos catalog web fixtures fixtures-p02 fixtures-p03 \
	fixtures-p05 p05-receipt fixtures-p06 p06-receipt p05-calibration p05-inspector-sample tiles valhalla-up real-p01 real-p01-routing real-p01-memo-tiles

ci: lint typecheck boundaries catalog license-guard verify-memos p05-receipt p06-receipt p05-calibration web test

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tools tests
	$(PY) -m ruff format --check src tools tests

typecheck:
	$(PY) -m mypy src tools/ci tools/fixtures tools/real

boundaries:
	lint-imports

catalog:
	$(PY) -m spine.catalog.releases data/catalog/releases.yaml tests/fixtures/releases.fixture.yaml \
		tests/fixtures/releases_p02.fixture.yaml tests/fixtures/releases_p03.fixture.yaml \
		tests/fixtures/releases_p06.fixture.yaml

license-guard:
	$(PY) tools/ci/license_guard.py data/manifests/p01_santa_clara_fixture.json \
		--catalog tests/fixtures/releases.fixture.yaml
	$(PY) tools/ci/license_guard.py data/manifests/p02_butte_fixture.json \
		--catalog tests/fixtures/releases_p02.fixture.yaml
	$(PY) tools/ci/license_guard.py data/manifests/p03_camp_dixie_fixture.json \
		--catalog tests/fixtures/releases_p03.fixture.yaml

verify-memos:
	$(PY) -m spine.decision.grounding_verifier tests/fixtures/memos/p01_santa_clara_memo.md \
		tests/fixtures/memos/p01_santa_clara_features.json
	$(PY) -m spine.decision.grounding_verifier tests/fixtures/memos/p02_butte_memo.md \
		tests/fixtures/memos/p02_butte_features.json
	$(PY) -m spine.decision.grounding_verifier tests/fixtures/memos/p02_butte_abstain_memo.md \
		tests/fixtures/memos/p02_butte_abstain_features.json
	$(PY) -m spine.decision.grounding_verifier tests/fixtures/memos/p03_camp_dixie_memo.md \
		tests/fixtures/memos/p03_camp_dixie_features.json

# Product 05: the CLI must release a receipt for the synthetic plots (exit 0 = grounded and released).
p05-receipt:
	$(PY) -m spine.surface.p05_cli tests/fixtures/p05/plots_synthetic.geojson --commodity cocoa \
		--layers tests/fixtures/p05/layers_synthetic.json --config data/config/p05_triage_config.json \
		--generated-at 2026-12-07T00:00:00Z --out /dev/null

# Product 06: the CLI must release a receipt for the synthetic plumes (exit 0 = grounded and released).
p06-receipt:
	$(PY) -m spine.surface.p06_cli tests/fixtures/p06/plumes_synthetic.json \
		--facilities tests/fixtures/p06/facilities_synthetic.json --catalog tests/fixtures/releases_p06.fixture.yaml \
		--config data/config/p06_attribution_config.json --generated-at 2026-12-07T00:00:00Z --out /dev/null

# Product 05 calibration harness on synthetic labelled plots (block split, freeze, score once).
p05-calibration:
	$(PY) -m spine.decision.p05_calibration --out /dev/null

# Static viewer: the JavaScript must parse (no build step, no bundler).
web:
	node --check web/p01-access-gap/app.js
	node --check web/p02-insurability-copilot/app.js
	node --check web/p02-insurability-copilot/deadlines.js

# Regenerate the synthetic Santa Clara fixtures (deterministic) and their pinned checksums.
fixtures:
	PYTHONPATH=src $(PY) tools/fixtures/make_santa_clara_fixtures.py

# Regenerate the synthetic Butte County fixtures for Product 02 (needs h3; CI checks they match).
fixtures-p02:
	PYTHONPATH=src $(PY) tools/fixtures/make_butte_fixtures.py

# Regenerate the synthetic Camp + Dixie fixtures for Product 03 (numpy only; CI checks they match).
fixtures-p03:
	PYTHONPATH=src $(PY) tools/fixtures/make_camp_dixie_fixtures.py

# Regenerate the synthetic Product 05 plots, layer summaries and triage config (numpy only).
fixtures-p05:
	PYTHONPATH=src $(PY) tools/fixtures/make_p05_fixtures.py

# Regenerate the synthetic Product 06 facilities, plumes, release pin and config (stdlib only).
fixtures-p06:
	PYTHONPATH=src $(PY) tools/fixtures/make_p06_fixtures.py

# Re-embed the synthetic Product 05 receipt in the static Receipt Inspector.
p05-inspector-sample:
	PYTHONPATH=src $(PY) tools/fixtures/make_p05_inspector_sample.py

# Product 01 PMTiles from the fixture export (needs tippecanoe; not part of `make ci`).
tiles:
	PYTHONPATH=src $(PY) -c "import json; from spine.surface.p01_tiles import write_geojsonseq; \
		write_geojsonseq(json.load(open('web/p01-access-gap/data/cells.geojson')), 'tiles/01/cells.geojsonseq')"
	tippecanoe -o tiles/01/fixture-g301.pmtiles -zg --drop-densest-as-needed --force -l cells \
		tiles/01/cells.geojsonseq

# Local Valhalla (pinned multi-arch image); see docker/valhalla/compose.yaml for sizing notes.
valhalla-up:
	docker compose -f docker/valhalla/compose.yaml up -d

# REAL Product 01 Santa Clara tables (Gate G1 step 3; not part of `make ci`). RAW holds the pinned
# files (sha256-checked against data/catalog/releases.yaml); OUT must be outside the repository.
real-p01:
	PYTHONPATH=src $(PY) tools/real/build_p01_santa_clara.py --raw $(RAW) --out $(OUT)

# REAL Product 01 drive-time matrix from a running Valhalla (Gate G1 step 4; not part of `make ci`).
# TABLES = output of real-p01; OUT must be outside the repository. The server needs
# thor.costmatrix.allow_second_pass=true in custom_files/valhalla.json (see the recorder's docstring):
#   jq '.thor.costmatrix.allow_second_pass = true' valhalla.json > v.json && mv v.json valhalla.json
real-p01-routing:
	PYTHONPATH=src $(PY) tools/real/record_p01_routing.py --tables $(TABLES) --out $(OUT) \
		--url $(or $(VALHALLA_URL),http://localhost:8002) --note "$(NOTE)"

# REAL Product 01 memo + PMTiles (Gate G1 step 5; not part of `make ci`). OUT outside the repository.
real-p01-memo-tiles:
	PYTHONPATH=src $(PY) tools/real/build_p01_memo_tiles.py --tables $(TABLES) --matrix $(MATRIX) --out $(OUT)
