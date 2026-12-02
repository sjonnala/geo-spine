# Camp and Dixie survivor analysis: trained on Camp (2018), scored once on Dixie (2021)

_Synthetic fixture data for CI. These are not real Camp or Dixie structures or pixels._

Associations only. DINS attributes are recorded by inspectors after the fire, and no result here says a mitigation caused a home to survive.

Sources: [src:fixture_calfire_dins_camp_2018-11-08] [src:fixture_aef_camp_2017_2019] [src:fixture_calfire_dins_dixie_2021-07-13] [src:fixture_aef_dixie_2020_2022] [src:fixture_p03_protocol_2026-12-02]

## Data and bias guards
- Camp: 23,624 DINS records; 19,455 residential rows that are Destroyed or No Damage; 82.3% destroyed [src:fixture_calfire_dins_camp_2018-11-08]
- Dixie: 3,841 DINS records; 3,201 modelling rows; 34.9% destroyed [src:fixture_calfire_dins_dixie_2021-07-13]
- Record counts match the pinned count gate for both fires; Inaccessible rows are dropped and partial-damage rows are kept only for the ordinal model.
- Missingness gate (Camp only): VENTSCREEN is excluded, missing in 35.3% of destroyed rows vs 5.1% of No Damage rows, more than 5 points apart [src:fixture_calfire_dins_camp_2018-11-08] [src:fixture_p03_protocol_2026-12-02]
- Year built: 12.3% of Camp records carry the placeholder year and are treated as missing [src:fixture_calfire_dins_camp_2018-11-08]
- Site vs parcel address disagree on 7.8% of Camp rows; a quality metric only, never a feature or a join key [src:fixture_calfire_dins_camp_2018-11-08]
- Frozen model hash `58802a8a4df668eb8d592ebb1303b3cca0fab3905f596f24610a4e4ff1d68187` was committed before Dixie was opened; IDs are disjoint; L2 100 chosen on Camp validation blocks (AUROC 0.797) [src:fixture_p03_protocol_2026-12-02] [src:fixture_calfire_dins_camp_2018-11-08]

## Track A: ex-ante (pre-fire features only)
- AUROC 0.670 (CI 0.644 to 0.693), 95% intervals from 500 res-7 block bootstrap reps [src:fixture_aef_dixie_2020_2022] [src:fixture_p03_protocol_2026-12-02]
- Raw: Brier 0.409, Brier skill -0.798 against Dixie's own base rate, ECE 0.444, calibration-in-the-large 0.444 [src:fixture_calfire_dins_dixie_2021-07-13]
- After intercept recalibration (offset -2.204, fitted_on_test_labels (diagnostic)): Brier skill 0.076, ECE 0.032. Pass rule: pass (diagnostic) [src:fixture_calfire_dins_dixie_2021-07-13]
- Grouped permutation importance, AUROC drop over 200 block draws [src:fixture_p03_protocol_2026-12-02]:
  - emb_pre_64d: 0.047 (CI 0.025 to 0.069) [src:fixture_aef_dixie_2020_2022]
  - hardening: 0.080 (CI 0.067 to 0.106) [src:fixture_aef_dixie_2020_2022]
  - slope: 0.037 (CI 0.025 to 0.046) [src:fixture_aef_dixie_2020_2022]
  - year_built: 0.001 (CI -0.001 to 0.004) [src:fixture_aef_dixie_2020_2022]

## Track B: detection (post-fire signal, never a Track A feature)
- AlphaEarth 64-D cosine delta AUROC 0.901 (CI 0.886 to 0.913) [src:fixture_aef_dixie_2020_2022]
- NDVI delta AUROC 0.807 (CI 0.780 to 0.831) [src:fixture_aef_dixie_2020_2022]
- Paired difference 0.093 (CI 0.072 to 0.117): the embedding delta beats NDVI on detection [src:fixture_aef_dixie_2020_2022]
- The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind.

## Evidence flywheel back to the insurability copilot: 12 items of 10 CCR § 2644.9(d)(1) [src:fixture_p03_protocol_2026-12-02]
Risk difference in destroyed share, item present minus absent, stratified by res-7 block and building-code era (Mantel-Haenszel); negative means fewer losses. Supported items lead; the rest keep the regulation's order. The copilot's Documentation Score is unchanged.
1. Class-A fire rated roof: protective association in both fires after block x era stratification (proxy: roof material, not the rating). Dixie -0.124 (CI -0.154 to -0.090), crude -0.119 (CI -0.155 to -0.081); Camp -0.082 (CI -0.093 to -0.070), crude -0.085 (CI -0.098 to -0.072) [src:fixture_calfire_dins_dixie_2021-07-13] [src:fixture_calfire_dins_camp_2018-11-08]
2. Enclosed eaves: protective association in both fires after block x era stratification (eave construction). Dixie -0.091 (CI -0.123 to -0.061), crude -0.089 (CI -0.125 to -0.056); Camp -0.074 (CI -0.085 to -0.062), crude -0.075 (CI -0.087 to -0.062) [src:fixture_calfire_dins_dixie_2021-07-13] [src:fixture_calfire_dins_camp_2018-11-08]
3. Fire Risk Reduction Community: no DINS field records this item
4. Firewise USA site in good standing: no DINS field records this item
5. Cleared vegetation and debris under decks: no DINS field records this item
6. Cleared within 5 ft of the building: no DINS field records this item
7. Only noncombustible fences and gates within 5 ft: crude association disappears after block x era stratification (attached fence material). Dixie 0.014 (CI -0.022 to 0.047), crude -0.277 (CI -0.343 to -0.209); Camp -0.005 (CI -0.016 to 0.007), crude -0.168 (CI -0.192 to -0.144) [src:fixture_calfire_dins_dixie_2021-07-13] [src:fixture_calfire_dins_camp_2018-11-08]
8. No combustible structures within 30 ft: the intervals cannot separate the association from no effect (proxy: propane tank beyond 30 ft). Dixie -0.005 (CI -0.036 to 0.028), crude 0.002 (CI -0.033 to 0.033); Camp -0.002 (CI -0.012 to 0.007), crude -0.003 (CI -0.013 to 0.007) [src:fixture_calfire_dins_dixie_2021-07-13] [src:fixture_calfire_dins_camp_2018-11-08]
9. Defensible space per state law and local ordinance: no DINS field records this item
10. Fire-resistant vents: differential missingness in the training fire; not estimated (VENTSCREEN)
11. Multipane windows or functional shutters: the intervals cannot separate the association from no effect (window panes). Dixie -0.003 (CI -0.032 to 0.023), crude -0.012 (CI -0.049 to 0.023); Camp -0.004 (CI -0.014 to 0.006), crude -0.005 (CI -0.015 to 0.007) [src:fixture_calfire_dins_dixie_2021-07-13] [src:fixture_calfire_dins_camp_2018-11-08]
12. 6 in of noncombustible clearance at the wall base: no DINS field records this item

## Publication privacy (res-8 cells, k of at least 10)
- Res-8 only: 103 Dixie cells published, 484 suppressed, 1,287 of 3,201 structures shown; 0 res-7 parents with secondary-suppression risk [src:fixture_calfire_dins_dixie_2021-07-13] [src:fixture_p03_protocol_2026-12-02]
- With the res-7 remainder fallback: 90 pooled remainder rows, 3,201 structures shown [src:fixture_calfire_dins_dixie_2021-07-13]
- This run uses: res8_only

## Open Director calls (defaults follow the approved Survival Reference Kit)
1. AlphaEarth pinning: now generation_md5; alternative sha256_download
2. Brier recalibration on out-of-fire labels: now diagnostic; alternative preregistered
3. Dixie publication privacy fallback: now res8_only; alternative res8_with_res7_fallback
4. Cosine delta scope: now enforced; alternative none: Track A use is a leak
5. Structure scope: now residential; alternative all
