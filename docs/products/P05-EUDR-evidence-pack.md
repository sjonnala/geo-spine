# Product 05: EUDR plot evidence pack

Product 05 checks an operator's plot file (GeoJSON, Regulation (EU) 2023/1115 as amended by
2025/2650) and returns, per plot, a triage level with cited numbers: `green`, `amber`, `red` or
`not_assessable`. It is evidence for a human reviewer, never a compliance verdict.

The full spec, licensing matrix and sources are in the G-401 dossier, v2 (Drive, "Product05 EUDR Plot
Compliance Spec and Licensing v2"). This page records the Director decisions as the code applies them,
and the upgrade register to revisit on future upgrades.

## Director decisions (Satish, 2026-12-22)

| # | Decision | Where the code applies it |
|---|---|---|
| 1 | Ship as an evidence pack, never a verdict. A stronger scope is a later enhancement. | `P05Config.product_scope = "evidence_pack"` (anything else is refused); receipt disclaimers; forbidden-word scan in `spine.surface.p05_receipt`. |
| 2 | Best baseline for each question: JRC GFC2020 = forest at the 31 Dec 2020 cut-off (primary); Hansen GFC v1.13 = stand-replacing loss 2021-2025; AlphaEarth cosine delta = corroboration only. Any disagreement goes amber. | `P05Config.baseline_roles` (hashed into `config_hash`); `spine.decision.p05_triage`; `red_requires_delta_agreement` is fixed on, because Hansen loss without an AlphaEarth change is a disagreement. |
| 3 | Pin JRC GFC2020 V3 now; check V4 on future upgrades. | `LayerPins.jrc_gfc2020_version = "V3"` and catalog rows `jrc_gfc_2020_v3`, `hansen_gfc_2025_v1.13` in `data/catalog/releases.yaml` (pending: sha256 per file on first download). |
| 4 | Threshold set the same way as Product 03. | `spine.decision.p05_calibration`: independent hand labels only (Hansen-derived labels refused as circular), calibrate on Côte d'Ivoire, freeze and hash, commit the pre-registration (`tests/fixtures/p05/prereg.json` is the synthetic one), open Ghana once with res-7 block bootstraps. |
| 5 | Salted hash for producer de-duplication. | `spine.identity.p05_producer`: `ProducerName` is never stored; salt from `P05_PRODUCER_SALT` only, at least 16 characters, never logged; receipt counts distinct producer hashes. |
| 6 | Launch slice as proposed: cocoa, Côte d'Ivoire and Ghana. | `LaunchProfile("cocoa-CI-GH")`; the calibration split uses the same two countries. |

## What stays a placeholder

- **Thresholds.** `forest2020_min_frac` 0.10, `hansen_loss_red_ha` 0.5, `hansen_loss_review_ha` 0.0
  and `aef_cos_delta_amber_p95` 0.15 are placeholders. `calibration_status` stays
  `UNCONFIRMED_SYNTHETIC` until hand-labelled cocoa plots exist (none do yet) and the harness has
  been run on them once.
- **Layer data.** Every plot, pixel and label in the repo is synthetic. JRC V3 and Hansen v1.13 are
  catalogued but not downloaded, so no real receipt can be published (`assert_publishable`).
- **Sentinel-2 reviewer chips** are not produced yet.

## Running the real calibration (when labels exist)

1. Hand-label cocoa plots from imagery (conversion of 2020 forest after the cut-off: yes or no),
   with `label_source = "hand_labelled"`, the producer country and an H3 res-7 block key per plot.
2. Run the harness on the Côte d'Ivoire plots only and commit the pre-registration record
   (`python -m spine.decision.p05_calibration --prereg-out ...`) before anyone opens the Ghana plots.
3. Score Ghana once through `score_held_out`, which refuses to call the loader unless the frozen
   thresholds match the committed hash.
4. If the pass rules hold, write the frozen thresholds into `data/config/p05_triage_config.json`
   with `calibration_status = "CALIBRATED"`. That is a new `config_hash`, visible on every receipt.

## Upgrade register

Revisit each row at every upgrade. A change to any pinned item is a new `config_hash`.

| Item | Now | Revisit when |
|---|---|---|
| JRC GFC2020 | V3, JRC download (`jrc_gfc_2020_v3`) | V4 or later has a download outside Earth Engine |
| Hansen GFC | v1.13, loss years 2021-2025 (`hansen_gfc_2025_v1.13`) | a v1.14 adds 2026 loss |
| AlphaEarth | annual v1, 2020 vs 2025 | a new annual layer or version lands |
| Better forest baseline | none chosen; JRC stays primary | a higher-resolution or EU-endorsed 2020 map appears, or the Commission names one |
| Delta and loss thresholds | placeholders, `UNCONFIRMED_SYNTHETIC` | hand-labelled cocoa plots exist (CI calibrate, GH held out once) |
| Product scope | evidence pack | demand for attestation or legality checks (Director call) |
| Forest degradation (wood) | out of scope | a layer that measures structural change is available |
| Regulation | 2025/2650 + Delegated 2026/2102 | any new amending act, the June 2030 general review, or the French Guiana proposal |
