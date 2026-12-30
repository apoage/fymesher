# FYMESHER-M6 Bench: fymesher vs the project’s voxel + COLLAPSE lane (v02: reviewed V-FYMESHER-M6 PASS, wording fixes applied; v01 kept unchanged)

> **v02 corrections (FYMESHER-M6-fix-1, 2026-12-03; docs only, no re-run; numbers unchanged).** (1) `VC_v020` is the props' *reference* in this bench, not "production": since Q485 (2026-12-02) props use the per-LOD voxel ladder, which is stronger, so the bench favoured fymesher and it still lost. (2) The `tri_iso` stall cause is NOT only the M2 voting default (see 5b.1). (3) The colour-parity claim covers `VC_v020` only. (4) The blind-judge rule is conditional; the real blockers are named in §1. (5) Crease F1 is recorded but is not in the project’s pick rule. Margins table: §5c. Wherever v01 text below says "production VC lane" for `VC_v020`, read "the props' reference (`VC_v020`)".


**Status: BEFORE REVIEW** (run 2026-12-03T15:09:24+01:00; worktree `~/fymesher-wt/m6` branch `m6`, base `main` `3439000`, HEAD `3439000`; frozen binary `out/m6_v01/bin/fymesher_m6`).

## 1. Executive Summary & M6 Gate Verdict (BEFORE REVIEW)

- **M6 Gate (ROADMAP §M6):** *per class, fymesher wins or ties (within the project’s tie margins) the project’s voxel + COLLAPSE lane on S1 IoU, raking MAD, crease F1, and colour MAD after bake on >= 3 of 5 props; characters additionally show joint loops present.*
- **Verdict (BEFORE REVIEW): `FAIL`** against the project’s VC lane (reference `VC_v020` on barrel/crate/cooler, weaker than the props' per-LOD ladder, Q485; `VC_ladder` 0.5%/0.5%/1% on shotgun & shambler):
  - Primary fymesher arms (`tri_iso` / `quad_a` / `quad_guides`): **0/5 props** pass all 3 LODs strict (0/5 on LOD0 strict; 0/5 all LODs and 0/5 LOD0 with +/-0.005 colour noise margin).
  - Including `fymesher decimate` (`tri_qem`, unmodified in CLI): **0/5 props** pass all 3 LODs strict (0/5 on LOD0 strict; 0/5 all LODs and 0/5 LOD0 with +/-0.005 colour margin).
  - Against the project’s `VC_v020` (2% baseline on all 5 props): primary arms **0/5** all LODs strict (**1/5** LOD0); incl. `tri_qem` **0/5** all LODs strict (**1/5** LOD0).
- **Critical finding on `fymesher tri` (`remesh --mode tri`):** stalls **3.5x to 457.7x over budget** on all 5 props (9642 to 74027 tris vs 96 to 5000 budgets) and is therefore **ineligible (> 1.02x budget)** on 15/15 prop-LODs (and fails the project’s `prim.py gate` on 5/5 props). Cause (corrected per V-FYMESHER-M6): the M2 multiscale-voting default (`VotingParams::default()`) is a PART of it (barrel 13016 -> 1750 tris with M1 voting), but no setting tried got under 1.02x budget (M1, 35 deg crease angle, thinned feature bands, M1 + 60/90 deg); the floor is structural (collapse pass pins Corner-Corner pairs and feature-to-feature non-feature edges, on a 60k pre-decimate). The closest variant, M1 + 90 deg, run through the project’s full chain still loses everywhere (barrel L0 IoU 0.899 vs VC 0.991; shotgun L0 0.941 vs 0.994, and the project’s gate fails shotgun L0). `fymesher decimate` (`tri_qem`, already in CLI) is reported alongside as an unmodified diagnostic arm.
- **Scope notes (per brief):**
  - **M5 (VLM painter) is NOT built:** `quad_guides` runs with hand-made guides on `oil_barrel` (`barrel_hoops_v05.json`) and `shambler` (`shambler_v02.json`) and is **skipped** on `wooden_crate`, `cooler_box`, and `wpn_boat_shotgun_pump`.
  - **Route B:** reported as an **info row on LOD0 only** (not gated).
  - **LATO.2:** verified not installed anywhere on workstation or external storage -> **skipped**.
  - **Blind judge round:** skipped. When both judges are configured, `check` requires different model families (`tools/asset_bench/README.md` §1/§7, `PREREG_ONEBAY_DRAFT_v01.md` §4). Judge A required manual activation and Judge B was unavailable on weekdays from 08:00 to 19:00 (run: Thursday 15:09). Raking MAD lost on every row, so judging could not change the verdict. Ready-to-judge atlases are saved in `out/m6_v01/measure/<prop>/`.
  - **`wooden_crate` input:** ran on the cleaned full 31.6 M copy (`~/fymesher/out/m1_v02/crate/clean_v01.glb`, 9.08 M tris; fit in light lane < 4 GB RAM, so the 16 M fallback copy was not needed).

## 2. Protocol, Called game Tools & Tie Margins

Every game scorer, integrity gate, UV unwrapper, baker and atlas renderer was **called in place** from `~/game_props` (read-only; zero code copied):
- **Geometry arms:** `fymesher bench examples/bench/m6_game_props_5props_v01.json` (light lane; dense two-way Hausdorff/mean vs each prop's cleaned HIGH, 200k samples).
- **Integrity gate:** `~/game_props/tools/asset_bench/prim.py gate` (`c0_nonmanifold`, `c0_same_direction`, `d_backface <= 0.01`).
- **Geometry sharpness + silhouette scorer:** `~/game_props/assets_staging/prim_w4_v01/sharp_v01/score_fix_v01/score_v01/scripts_v01/score_sharp_v01.py` (the project’s fixed S1 scorer with canvas fix, 16 views x 2 raking lights against `bakeref_v01.glb` + S1 cache): outputs `s1_iou_mean`, `c_mad_flt` (raking MAD), `b_f1` (crease F1), `a1_flt_mean_deg`.
- **Bake line:** the project’s `~/game_props/tools/prop_pipeline/bin/xatlas_uv_v03.py` (falling back to Smart UV + Pack Islands if xatlas refuses/times out, noted per row) -> Blender 5.3.0 `~/game_props/tools/asset_bench/blender/bl_sharp_remesh.py --mode bake` (`bakecore.py`, Cycles CPU, 4 samples, metallic zeroed, cage 0.02 x size, max ray 0.06 x size, texture sizes **2048 / 1024 / 512 px** for LOD0/1/2 per `PRIM_BAKE_v01.md`, baked from each prop's `bakeref_v01.glb`). Both fymesher arms and the project’s VC refs (`VC_v020` and ladder `VC_v005`/`VC_v010`) went through this identical bake. Note: 12 items (`crate` `tri_qem` L0-2; `shambler` `tri_qem`, `ref_vc`, `ref_vc_alt` L0-2) had 1-2 duplicate undirected faces that tripped Blender `validate()`, matching the project’s documented `batch_unsub_v01` dedup step (`tools/asset_bench/README.md:379`, `SUMMARY_j01.md:430` `VC_L0 tris=4999`); these 12 items were deduplicated and re-baked into `bake_out_v02/` + `measure_v02/` (84/84 items baked cleanly with 0 errors).
- **Colour MAD:** Blender 5.3.0 `~/game_props/tools/asset_bench/blender/bl_render_atlas.py` (12 views against the project’s `views_v01.npz` of the HIGH; reports `colour_mad_ratio`, `colour_mad_inter_ratio`, `colour_mad_sil_ratio`; the project’s band gates `<= 0.06 / 0.07 / 0.09` for LOD0/1/2). the project’s original pre-baked `VC_L0..2.glb` (`ref_vc_prebaked`) were also measured as a bake-parity cross-check.
- **the project’s tie margins applied to the gate:**
  - Budget eligibility: `tris <= 1.02 x budget` (`core/sharp_remesh.py:32`, `BUDGET_TOL`).
  - S1 IoU: win/tie if `iou >= ref - 0.01` (`core/sharp_remesh.py:39`, `IOU_SLACK`).
  - Raking MAD: win/tie if `c_mad_flt <= ref + 0.001` (`core/sharp_remesh.py:40`, `MAD_TIE`).
  - Crease F1: **no tie margin coded in game** (`PRIM_CHAIN_v01.md:58`); evaluated strict `b_f1 >= ref` (exact delta shown).
  - Colour MAD: **no tie margin coded in game**; evaluated strict `<= ref` and also checked against `<= ref + 0.005` (`BAKE_QUALITY_v01.md:101` noise floor).

## 3. Per-Class Gate Summary (vs the project’s VC reference: VC_v020 / VC_ladder; not the props' per-LOD ladder)

| prop | class (SHARP_RESULT / sharp_remesh) | game reference (see v02 note) | arm | LOD0 (B/IoU/Rake/F1/Col) | LOD1 (B/IoU/Rake/F1/Col) | LOD2 (B/IoU/Rake/F1/Col) | char joint loops | all-LODs strict | all-LODs (+/-0.005 col) |
|---|---|---|---|---|---|---|---|---|---|
| oil_barrel | moulded / hard | VC_v020 | tri_iso | F/F/F/P/F | F/P/F/P/F | F/P/F/P/F | - | **FAIL** | FAIL |
| oil_barrel | moulded / hard | VC_v020 | tri_qem | P/P/F/P/F | P/F/F/P/F | P/F/F/F/F | - | **FAIL** | FAIL |
| oil_barrel | moulded / hard | VC_v020 | quad_a | P/F/F/P/F | P/F/F/P/F | P/P/F/F/F | - | **FAIL** | FAIL |
| oil_barrel | moulded / hard | VC_v020 | quad_guides | P/F/F/P/F | P/F/F/P/F | P/F/F/F/F | - | **FAIL** | FAIL |
| wooden_crate | hard | VC_v020 | tri_iso | F/P/P/P/P | F/P/P/P/P | F/P/P/P/P | - | **FAIL** | FAIL |
| wooden_crate | hard | VC_v020 | tri_qem | F/F/F/P/F | F/F/F/P/F | F/F/F/P/F | - | **FAIL** | FAIL |
| wooden_crate | hard | VC_v020 | quad_a | P/F/F/F/F | P/F/F/F/F | P/P/F/F/F | - | **FAIL** | FAIL |
| wooden_crate | hard | VC_v020 | quad_guides | skipped (M5 not built) | - | - | - | SKIP | SKIP |
| cooler_box | moulded | VC_v020 | tri_iso | F/F/F/P/F | F/F/F/P/F | F/P/P/P/F | - | **FAIL** | FAIL |
| cooler_box | moulded | VC_v020 | tri_qem | F/F/F/P/F | F/F/F/P/F | F/F/F/P/F | - | **FAIL** | FAIL |
| cooler_box | moulded | VC_v020 | quad_a | P/F/F/F/F | P/P/F/F/F | P/P/F/F/P | - | **FAIL** | FAIL |
| cooler_box | moulded | VC_v020 | quad_guides | skipped (M5 not built) | - | - | - | SKIP | SKIP |
| wpn_boat_shotgun_pump | weapon | VC_ladder (0.5%/0.5%/1%) | tri_iso | F/F/F/F/F | F/F/F/P/F | F/F/F/P/F | - | **FAIL** | FAIL |
| wpn_boat_shotgun_pump | weapon | VC_ladder (0.5%/0.5%/1%) | tri_qem | P/P/F/P/F | P/F/F/F/F | P/F/F/P/F | - | **FAIL** | FAIL |
| wpn_boat_shotgun_pump | weapon | VC_ladder (0.5%/0.5%/1%) | quad_a | P/F/F/F/F | P/F/F/F/F | P/F/F/F/F | - | **FAIL** | FAIL |
| wpn_boat_shotgun_pump | weapon | VC_ladder (0.5%/0.5%/1%) | quad_guides | skipped (M5 not built) | - | - | - | SKIP | SKIP |
| shambler | character | VC_ladder (0.5%/0.5%/1%) | tri_iso | F/P/F/P/F | F/P/P/P/P | F/P/P/P/P | none (no guides) | **FAIL** | FAIL |
| shambler | character | VC_ladder (0.5%/0.5%/1%) | tri_qem | P/F/F/P/F | F/F/F/F/F | F/F/F/P/F | none (no guides) | **FAIL** | FAIL |
| shambler | character | VC_ladder (0.5%/0.5%/1%) | quad_a | P/F/F/F/F | P/F/F/F/F | P/P/F/F/F | none (no guides) | **FAIL** | FAIL |
| shambler | character | VC_ladder (0.5%/0.5%/1%) | quad_guides | P/F/F/F/F | P/F/F/F/F | P/F/F/F/F | 5/6 (miss: neck) / 6/6 / 4/6 (miss: neck,elbow_r) | **FAIL** | FAIL |

Legend: `B/IoU/Rake/F1/Col` = Budget (`<=1.02x`), S1 IoU (`>=ref-0.01`), Raking MAD (`<=ref+0.001`), Crease F1 (`>=ref`), Colour MAD (`<=ref`). `P` = win/tie, `F` = fail.

### 3b. Weapon & Character vs game `VC_v020` (2% baseline, for reference)

| prop | arm | LOD0 vs VC_v020 | LOD1 vs VC_v020 | LOD2 vs VC_v020 | all-LODs strict |
|---|---|---|---|---|---|
| wpn_boat_shotgun_pump | tri_iso | F/F/F/P/F | F/F/F/P/F | F/F/F/P/F | **FAIL** |
| wpn_boat_shotgun_pump | tri_qem | P/P/P/P/P | P/P/P/P/P | P/F/F/P/F | **FAIL** |
| wpn_boat_shotgun_pump | quad_a | P/P/P/P/P | P/P/F/P/P | P/F/F/P/F | **FAIL** |
| shambler | tri_iso | F/P/P/P/P | F/P/P/P/P | F/P/P/P/P | **FAIL** |
| shambler | tri_qem | P/P/P/P/P | F/F/F/P/F | F/F/F/P/F | **FAIL** |
| shambler | quad_a | P/P/F/P/P | P/P/F/P/F | P/P/F/P/F | **FAIL** |
| shambler | quad_guides | P/P/F/P/P | P/P/F/F/F | P/F/F/F/F | **FAIL** |

## 4. Full Per-Prop, Per-LOD Benchmark Tables (BEFORE REVIEW)

### 4.1 `oil_barrel` (class: moulded; budgets: 508/380/124; sheet: `docs/m6/barrel_bench_v01.jpg`)

| LOD | arm | tris / budget | quads | game gate | S1 IoU (mean / min) | Raking MAD | Crease F1 (R/P) | Colour MAD (inter / sil) | UV / miss% | Haus mm (info) | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | tri_iso | 13016 / 508 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction | 0.9800 / 0.9689 | 0.0630 | 0.5852 (0.92/0.43) | 0.0261 (0.0213/0.0156) | npz / 2.85 | 52.79 | - |
| 0 | tri_qem | 508 / 508 | - | ok | 0.9849 / 0.9782 | 0.0453 | 0.4309 (0.80/0.30) | 0.0147 (0.0106/0.0129) | npz / 0.00 | 20.18 | - |
| 0 | quad_a | 496 / 508 | 0.872 | ok | 0.9695 / 0.9589 | 0.0531 | 0.5434 (0.58/0.51) | 0.0200 (0.0122/0.0246) | npz / 0.00 | 41.41 | - |
| 0 | quad_guides | 484 / 508 | 0.833 | ok | 0.9572 / 0.9422 | 0.0594 | 0.3314 (0.41/0.28) | 0.0232 (0.0127/0.0330) | npz / 0.21 | 62.41 | loops 2/2 |
| 0 | route_b_lod0 | 490 / 508 | 1.000 | FAIL d_backface | 0.9690 / 0.9573 | 0.0757 | 0.3688 (0.74/0.25) | 0.0335 (0.0257/0.0256) | npz / 4.60 | 84.56 | guard -> route-a-fallback |
| 0 | ref_vc | 508 / 508 | - | ok | 0.9911 / 0.9857 | 0.0378 | 0.3228 (0.59/0.22) | 0.0124 (0.0095/0.0092) | npz / 0.00 | 15.45 | VC_v020 |
| 0 | ref_vc_alt | 508 / 508 | - | ok | 0.9921 / 0.9876 | 0.0383 | 0.3094 (0.68/0.20) | 0.0116 (0.0094/0.0068) | npz / 0.00 | 16.52 | VC_v010 |
| 0 | ref_vc_prebaked | 508 / 508 | - | - | - | - | - | 0.0124 (0.0095/0.0092) | - | - | - |
| 1 | tri_iso | 13016 / 380 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction | 0.9800 / 0.9689 | 0.0630 | 0.5852 (0.92/0.43) | 0.0260 (0.0211/0.0156) | npz / 2.87 | 52.79 | - |
| 1 | tri_qem | 380 / 380 | - | ok | 0.9777 / 0.9721 | 0.0504 | 0.4969 (0.79/0.36) | 0.0174 (0.0115/0.0186) | npz / 0.00 | 20.35 | - |
| 1 | quad_a | 380 / 380 | 0.836 | ok | 0.9685 / 0.9589 | 0.0524 | 0.5905 (0.64/0.55) | 0.0201 (0.0123/0.0247) | npz / 0.00 | 37.21 | - |
| 1 | quad_guides | 358 / 380 | 0.738 | ok | 0.9662 / 0.9614 | 0.0601 | 0.4755 (0.66/0.37) | 0.0215 (0.0129/0.0268) | npz / 0.00 | 25.72 | loops 2/2 |
| 1 | ref_vc | 380 / 380 | - | ok | 0.9884 / 0.9798 | 0.0455 | 0.2598 (0.44/0.19) | 0.0141 (0.0107/0.0105) | npz / 0.00 | 15.19 | VC_v020 |
| 1 | ref_vc_alt | 380 / 380 | - | ok | 0.9878 / 0.9787 | 0.0423 | 0.2668 (0.55/0.18) | 0.0132 (0.0102/0.0094) | npz / 0.00 | 17.02 | VC_v010 |
| 1 | ref_vc_prebaked | 380 / 380 | - | - | - | - | - | 0.0142 (0.0108/0.0105) | - | - | - |
| 2 | tri_iso | 13016 / 124 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction | 0.9800 / 0.9689 | 0.0630 | 0.5852 (0.92/0.43) | 0.0259 (0.0210/0.0156) | npz / 2.90 | 52.79 | - |
| 2 | tri_qem | 124 / 124 | - | ok | 0.9430 / 0.9286 | 0.0933 | 0.3815 (0.47/0.32) | 0.0687 (0.0557/0.0485) | npz / 12.89 | 59.08 | - |
| 2 | quad_a | 118 / 124 | 0.788 | ok | 0.9523 / 0.9398 | 0.0649 | 0.3744 (0.62/0.27) | 0.0264 (0.0139/0.0396) | npz / 0.25 | 41.93 | - |
| 2 | quad_guides | 122 / 124 | 0.488 | ok | 0.9496 / 0.9440 | 0.0709 | 0.3013 (0.51/0.21) | 0.0302 (0.0174/0.0407) | npz / 0.85 | 36.99 | loops 2/2 (rel: hoop_high) |
| 2 | ref_vc | 124 / 124 | - | ok | 0.9622 / 0.9488 | 0.0535 | 0.4132 (0.53/0.34) | 0.0231 (0.0135/0.0302) | npz / 0.00 | 30.29 | VC_v020 |
| 2 | ref_vc_alt | 122 / 124 | - | ok | 0.9623 / 0.9490 | 0.0572 | 0.3352 (0.47/0.26) | 0.0228 (0.0134/0.0296) | npz / 0.00 | 24.34 | VC_v010 |
| 2 | ref_vc_prebaked | 124 / 124 | - | - | - | - | - | 0.0233 (0.0137/0.0302) | - | - | - |

### 4.2 `wooden_crate` (class: hard; budgets: 264/188/96; sheet: `docs/m6/crate_bench_v01.jpg`)

| LOD | arm | tris / budget | quads | game gate | S1 IoU (mean / min) | Raking MAD | Crease F1 (R/P) | Colour MAD (inter / sil) | UV / miss% | Haus mm (info) | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | tri_iso | 43935 / 264 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction | 0.9975 / 0.9965 | 0.0347 | 0.7947 (0.91/0.71) | 0.0132 (0.0121/0.0033) | npz / 0.21 | 28.98 | - |
| 0 | tri_qem | 2954 / 264 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.9405 / 0.9193 | 0.1043 | 0.3646 (0.31/0.44) | 0.0557 (0.0387/0.0579) | npz / 2.81 | 113.61 | - |
| 0 | quad_a | 262 / 264 | 0.885 | ok | 0.9613 / 0.9537 | 0.0978 | 0.0453 (0.03/0.14) | 0.0347 (0.0244/0.0336) | npz / 0.06 | 100.67 | - |
| 0 | route_b_lod0 | 244 / 264 | 1.000 | ok | 0.8141 / 0.7038 | 0.1937 | 0.0454 (0.03/0.11) | 0.1304 (0.0891/0.1682) | npz / 13.27 | 389.20 | guard -> route-a-fallback |
| 0 | ref_vc | 264 / 264 | - | ok | 0.9853 / 0.9829 | 0.0693 | 0.3590 (0.28/0.51) | 0.0234 (0.0185/0.0157) | npz / 0.00 | 97.81 | VC_v020 |
| 0 | ref_vc_alt | 264 / 264 | - | ok | 0.9850 / 0.9792 | 0.0681 | 0.4290 (0.32/0.65) | 0.0237 (0.0188/0.0154) | npz / 0.00 | 99.16 | VC_v010 |
| 0 | ref_vc_prebaked | 264 / 264 | - | - | - | - | - | 0.0234 (0.0185/0.0157) | - | - | - |
| 1 | tri_iso | 43935 / 188 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction | 0.9975 / 0.9965 | 0.0347 | 0.7947 (0.91/0.71) | 0.0168 (0.0158/0.0033) | npz / 0.28 | 28.98 | - |
| 1 | tri_qem | 2954 / 188 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.9405 / 0.9193 | 0.1043 | 0.3646 (0.31/0.44) | 0.0551 (0.0381/0.0579) | npz / 2.82 | 113.61 | - |
| 1 | quad_a | 188 / 188 | 0.880 | ok | 0.9597 / 0.9526 | 0.0942 | 0.0314 (0.02/0.12) | 0.0349 (0.0242/0.0346) | npz / 0.03 | 101.63 | - |
| 1 | ref_vc | 188 / 188 | - | ok | 0.9814 / 0.9764 | 0.0707 | 0.3062 (0.22/0.50) | 0.0280 (0.0213/0.0215) | npz / 0.00 | 98.41 | VC_v020 |
| 1 | ref_vc_alt | 188 / 188 | - | ok | 0.9810 / 0.9746 | 0.0727 | 0.3075 (0.22/0.50) | 0.0283 (0.0217/0.0211) | npz / 0.00 | 101.35 | VC_v010 |
| 1 | ref_vc_prebaked | 188 / 188 | - | - | - | - | - | 0.0282 (0.0214/0.0215) | - | - | - |
| 2 | tri_iso | 43935 / 96 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction | 0.9975 / 0.9965 | 0.0347 | 0.7947 (0.91/0.71) | 0.0247 (0.0237/0.0033) | npz / 0.31 | 28.98 | - |
| 2 | tri_qem | 2954 / 96 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.9405 / 0.9193 | 0.1043 | 0.3646 (0.31/0.44) | 0.0545 (0.0375/0.0579) | npz / 2.79 | 113.61 | - |
| 2 | quad_a | 90 / 96 | 0.837 | ok | 0.9681 / 0.9550 | 0.0852 | 0.0871 (0.05/0.31) | 0.0414 (0.0313/0.0334) | npz / 0.06 | 96.82 | - |
| 2 | ref_vc | 96 / 96 | - | ok | 0.9773 / 0.9721 | 0.0757 | 0.1204 (0.08/0.28) | 0.0362 (0.0272/0.0291) | npz / 0.00 | 94.22 | VC_v020 |
| 2 | ref_vc_alt | 96 / 96 | - | ok | 0.9768 / 0.9716 | 0.0753 | 0.1416 (0.09/0.30) | 0.0367 (0.0273/0.0306) | npz / 0.00 | 95.86 | VC_v010 |
| 2 | ref_vc_prebaked | 96 / 96 | - | - | - | - | - | 0.0363 (0.0274/0.0292) | - | - | - |
| all | quad_guides | - | - | - | - | - | - | - | - | - | skipped: M5 VLM painter not built; no hand-made guides.json for wooden_crate |

### 4.3 `cooler_box` (class: moulded; budgets: 598/390/180; sheet: `docs/m6/cooler_bench_v01.jpg`)

| LOD | arm | tris / budget | quads | game gate | S1 IoU (mean / min) | Raking MAD | Crease F1 (R/P) | Colour MAD (inter / sil) | UV / miss% | Haus mm (info) | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | tri_iso | 19468 / 598 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction | 0.9693 / 0.9533 | 0.0646 | 0.6573 (0.85/0.54) | 0.0450 (0.0312/0.0438) | npz / 0.87 | 73.50 | - |
| 0 | tri_qem | 865 / 598 **OVER** | - | ok | 0.9632 / 0.9406 | 0.0922 | 0.3874 (0.43/0.35) | 0.0937 (0.0715/0.0749) | npz / 1.82 | 51.07 | - |
| 0 | quad_a | 598 / 598 | 0.863 | ok | 0.9802 / 0.9679 | 0.0844 | 0.0714 (0.06/0.09) | 0.0360 (0.0234/0.0394) | npz / 0.01 | 37.19 | - |
| 0 | route_b_lod0 | 516 / 598 | 1.000 | ok | 0.9665 / 0.9320 | 0.0824 | 0.0830 (0.07/0.11) | 0.0685 (0.0448/0.0761) | npz / 1.16 | 79.64 | guard -> route-a-fallback |
| 0 | ref_vc | 598 / 598 | - | ok | 0.9920 / 0.9894 | 0.0588 | 0.3258 (0.36/0.30) | 0.0250 (0.0198/0.0164) | npz / 0.00 | 36.00 | VC_v020 |
| 0 | ref_vc_alt | 598 / 598 | - | ok | 0.9915 / 0.9862 | 0.0541 | 0.3388 (0.39/0.30) | 0.0247 (0.0201/0.0145) | npz / 0.00 | 47.19 | VC_v010 |
| 0 | ref_vc_prebaked | 598 / 598 | - | - | - | - | - | 0.0250 (0.0197/0.0164) | - | - | - |
| 1 | tri_iso | 19468 / 390 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction | 0.9693 / 0.9533 | 0.0646 | 0.6573 (0.85/0.54) | 0.0451 (0.0313/0.0438) | npz / 0.89 | 73.50 | - |
| 1 | tri_qem | 865 / 390 **OVER** | - | ok | 0.9632 / 0.9406 | 0.0922 | 0.3874 (0.43/0.35) | 0.0933 (0.0710/0.0750) | npz / 1.82 | 51.07 | - |
| 1 | quad_a | 384 / 390 | 0.846 | ok | 0.9793 / 0.9670 | 0.0807 | 0.0686 (0.06/0.08) | 0.0354 (0.0232/0.0383) | npz / 0.02 | 36.76 | - |
| 1 | ref_vc | 390 / 390 | - | ok | 0.9889 / 0.9832 | 0.0634 | 0.2289 (0.23/0.23) | 0.0302 (0.0233/0.0217) | npz / 0.00 | 59.61 | VC_v020 |
| 1 | ref_vc_alt | 390 / 390 | - | ok | 0.9878 / 0.9805 | 0.0643 | 0.2615 (0.26/0.26) | 0.0311 (0.0235/0.0239) | npz / 0.00 | 48.02 | VC_v010 |
| 1 | ref_vc_prebaked | 390 / 390 | - | - | - | - | - | 0.0301 (0.0232/0.0217) | - | - | - |
| 2 | tri_iso | 19468 / 180 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction | 0.9693 / 0.9533 | 0.0646 | 0.6573 (0.85/0.54) | 0.0452 (0.0314/0.0438) | npz / 0.91 | 73.50 | - |
| 2 | tri_qem | 865 / 180 **OVER** | - | ok | 0.9632 / 0.9406 | 0.0922 | 0.3874 (0.43/0.35) | 0.0930 (0.0707/0.0750) | npz / 1.82 | 51.07 | - |
| 2 | quad_a | 172 / 180 | 0.773 | ok | 0.9717 / 0.9607 | 0.0811 | 0.0529 (0.04/0.07) | 0.0429 (0.0257/0.0540) | npz / 0.33 | 48.07 | - |
| 2 | ref_vc | 180 / 180 | - | FAIL d_backface | 0.9783 / 0.9636 | 0.0723 | 0.0607 (0.05/0.08) | 0.0435 (0.0288/0.0465) | npz / 0.00 | 43.03 | VC_v020 |
| 2 | ref_vc_alt | 180 / 180 | - | FAIL d_backface | 0.9778 / 0.9647 | 0.0721 | 0.0855 (0.07/0.10) | 0.0436 (0.0290/0.0466) | npz / 0.00 | 38.36 | VC_v010 |
| 2 | ref_vc_prebaked | 180 / 180 | - | - | - | - | - | 0.0433 (0.0286/0.0465) | - | - | - |
| all | quad_guides | - | - | - | - | - | - | - | - | - | skipped: M5 VLM painter not built; no hand-made guides.json for cooler_box |

### 4.4 `wpn_boat_shotgun_pump` (class: weapon; budgets: 3200/1600/500; sheet: `docs/m6/shotgun_bench_v01.jpg`)

| LOD | arm | tris / budget | quads | game gate | S1 IoU (mean / min) | Raking MAD | Crease F1 (R/P) | Colour MAD (inter / sil) | UV / miss% | Haus mm (info) | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | tri_iso | 11160 / 3200 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.7268 / 0.6519 | 0.1614 | 0.6637 (1.00/0.50) | 0.0821 (0.0387/0.1635) | npz / 4.48 | 93.96 | - |
| 0 | tri_qem | 3200 / 3200 | - | ok | 0.9904 / 0.9886 | 0.0458 | 0.6897 (1.00/0.53) | 0.0103 (0.0078/0.0078) | npz / 0.00 | 4.65 | - |
| 0 | quad_a | 3158 / 3200 | 0.752 | ok | 0.9740 / 0.9638 | 0.0675 | 0.5430 (0.99/0.37) | 0.0184 (0.0121/0.0199) | npz / 0.30 | 20.33 | - |
| 0 | route_b_lod0 | - / 3200 | - | - | - | - | - | - | - | - | layout failed (route B layout failed (route-A extraction inside)); guard -> route-a-fallback |
| 0 | ref_vc | 3200 / 3200 | - | ok | 0.9943 / 0.9928 | 0.0376 | 0.6797 (0.99/0.52) | 0.0089 (0.0072/0.0051) | npz / 0.00 | 32.59 | VC_ladder (0.5%/0.5%/1%) |
| 0 | ref_vc_alt | 2596 / 3200 | - | ok | 0.9624 / 0.9524 | 0.0679 | 0.4506 (0.86/0.31) | 0.0247 (0.0161/0.0271) | npz / 0.57 | 38.61 | VC_v020 |
| 0 | ref_vc_prebaked | 2596 / 3200 | - | - | - | - | - | 0.0246 (0.0161/0.0271) | - | - | - |
| 1 | tri_iso | 9642 / 1600 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.8129 / 0.7550 | 0.1313 | 0.6279 (0.99/0.46) | 0.0612 (0.0317/0.1066) | npz / 5.04 | 68.86 | - |
| 1 | tri_qem | 1600 / 1600 | - | ok | 0.9760 / 0.9702 | 0.0623 | 0.6059 (1.00/0.43) | 0.0179 (0.0117/0.0196) | npz / 0.00 | 9.42 | - |
| 1 | quad_a | 1548 / 1600 | 0.636 | ok | 0.9703 / 0.9602 | 0.0777 | 0.5042 (0.99/0.34) | 0.0213 (0.0138/0.0237) | npz / 0.10 | 18.90 | - |
| 1 | ref_vc | 1600 / 1600 | - | ok | 0.9907 / 0.9871 | 0.0443 | 0.6085 (0.97/0.44) | 0.0111 (0.0086/0.0075) | npz / 0.00 | 32.51 | VC_ladder (0.5%/0.5%/1%) |
| 1 | ref_vc_alt | 1600 / 1600 | - | ok | 0.9622 / 0.9523 | 0.0682 | 0.4630 (0.87/0.32) | 0.0250 (0.0162/0.0282) | npz / 0.29 | 38.43 | VC_v020 |
| 1 | ref_vc_prebaked | 1600 / 1600 | - | - | - | - | - | 0.0250 (0.0162/0.0281) | - | - | - |
| 2 | tri_iso | 9646 / 500 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.7629 / 0.7128 | 0.1502 | 0.6455 (1.00/0.48) | 0.0696 (0.0336/0.1315) | npz / 7.12 | 98.86 | - |
| 2 | tri_qem | 500 / 500 | - | ok | 0.9212 / 0.8877 | 0.1051 | 0.5480 (0.93/0.39) | 0.0428 (0.0264/0.0552) | npz / 0.05 | 26.46 | - |
| 2 | quad_a | 494 / 500 | 0.293 | ok | 0.9125 / 0.8872 | 0.1347 | 0.3803 (0.77/0.25) | 0.0427 (0.0254/0.0589) | npz / 0.39 | 24.04 | - |
| 2 | ref_vc | 500 / 500 | - | ok | 0.9764 / 0.9712 | 0.0641 | 0.4577 (0.94/0.30) | 0.0209 (0.0146/0.0203) | npz / 0.00 | 38.65 | VC_ladder (0.5%/0.5%/1%) |
| 2 | ref_vc_alt | 500 / 500 | - | ok | 0.9539 / 0.9417 | 0.0785 | 0.3722 (0.80/0.24) | 0.0288 (0.0180/0.0344) | npz / 0.27 | 38.79 | VC_v020 |
| 2 | ref_vc_prebaked | 500 / 500 | - | - | - | - | - | 0.0286 (0.0180/0.0342) | - | - | - |
| all | quad_guides | - | - | - | - | - | - | - | - | - | skipped: M5 VLM painter not built; no hand-made guides.json for wpn_boat_shotgun_pump |

### 4.5 `shambler` (class: character; budgets: 5000/2000/1000; sheet: `docs/m6/shambler_bench_v01.jpg`)

| LOD | arm | tris / budget | quads | game gate | S1 IoU (mean / min) | Raking MAD | Crease F1 (R/P) | Colour MAD (inter / sil) | UV / miss% | Haus mm (info) | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | tri_iso | 74027 / 5000 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction | 0.9846 / 0.9748 | 0.0912 | 0.8400 (1.00/0.73) | 0.0284 (0.0253/0.0105) | npz / 0.04 | 29.40 | - |
| 0 | tri_qem | 5000 / 5000 | - | ok | 0.9638 / 0.9586 | 0.1105 | 0.7899 (0.98/0.66) | 0.0329 (0.0266/0.0219) | npz / 0.06 | 16.11 | - |
| 0 | quad_a | 4976 / 5000 | 0.793 | ok | 0.9643 / 0.9572 | 0.1357 | 0.6296 (0.91/0.48) | 0.0309 (0.0246/0.0216) | npz / 0.06 | 26.39 | - |
| 0 | quad_guides | 4914 / 5000 | 0.782 | ok | 0.9634 / 0.9541 | 0.1367 | 0.6263 (0.91/0.48) | 0.0319 (0.0252/0.0230) | npz / 0.06 | 43.88 | loops 5/6 (miss: neck) |
| 0 | route_b_lod0 | - / 5000 | - | - | - | - | - | - | - | - | layout failed (route B layout failed (route-A extraction inside)); guard -> route-a-fallback |
| 0 | ref_vc | 5000 / 5000 | - | ok | 0.9845 / 0.9813 | 0.0799 | 0.7427 (0.98/0.60) | 0.0187 (0.0158/0.0095) | npz / 0.05 | 25.65 | VC_ladder (0.5%/0.5%/1%) |
| 0 | ref_vc_alt | 5000 / 5000 | - | FAIL d_backface | 0.9561 / 0.9415 | 0.1314 | 0.5780 (0.79/0.45) | 0.0349 (0.0273/0.0264) | npz / 0.54 | 73.72 | VC_v020 |
| 0 | ref_vc_prebaked | 4999 / 5000 | - | - | - | - | - | 0.0350 (0.0274/0.0264) | - | - | - |
| 1 | tri_iso | 49644 / 2000 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction | 0.9878 / 0.9781 | 0.0828 | 0.8463 (1.00/0.74) | 0.0263 (0.0240/0.0076) | npz / 0.03 | 16.86 | - |
| 1 | tri_qem | 2261 / 2000 **OVER** | - | FAIL d_backface | 0.8245 / 0.7918 | 0.2264 | 0.6008 (0.65/0.56) | 0.1007 (0.0792/0.1057) | npz / 6.12 | 114.04 | - |
| 1 | quad_a | 1870 / 2000 | 0.720 | ok | 0.9551 / 0.9465 | 0.1553 | 0.5168 (0.76/0.39) | 0.0397 (0.0320/0.0275) | npz / 0.06 | 27.03 | - |
| 1 | quad_guides | 1908 / 2000 | 0.719 | ok | 0.9526 / 0.9411 | 0.1562 | 0.5121 (0.75/0.39) | 0.0409 (0.0328/0.0289) | npz / 0.06 | 26.97 | loops 6/6 |
| 1 | ref_vc | 2000 / 2000 | - | ok | 0.9661 / 0.9602 | 0.1125 | 0.6771 (0.90/0.54) | 0.0315 (0.0257/0.0202) | npz / 0.03 | 26.64 | VC_ladder (0.5%/0.5%/1%) |
| 1 | ref_vc_alt | 2000 / 2000 | - | FAIL d_backface | 0.9504 / 0.9323 | 0.1341 | 0.5167 (0.70/0.41) | 0.0387 (0.0303/0.0298) | npz / 0.33 | 74.97 | VC_v020 |
| 1 | ref_vc_prebaked | 1999 / 2000 | - | - | - | - | - | 0.0386 (0.0301/0.0298) | - | - | - |
| 2 | tri_iso | 41300 / 1000 **OVER** | - | FAIL c0_nonmanifold,c0_same_direction | 0.9901 / 0.9833 | 0.0834 | 0.8412 (1.00/0.73) | 0.0316 (0.0294/0.0076) | npz / 0.03 | 21.40 | - |
| 2 | tri_qem | 2261 / 1000 **OVER** | - | FAIL d_backface | 0.8245 / 0.7918 | 0.2264 | 0.6008 (0.65/0.56) | 0.0997 (0.0780/0.1058) | npz / 6.17 | 114.04 | - |
| 2 | quad_a | 992 / 1000 | 0.651 | ok | 0.9403 / 0.9277 | 0.1707 | 0.4393 (0.61/0.34) | 0.0488 (0.0395/0.0352) | npz / 0.11 | 45.11 | - |
| 2 | quad_guides | 950 / 1000 | 0.550 | ok | 0.9222 / 0.9126 | 0.1823 | 0.3894 (0.52/0.31) | 0.0557 (0.0442/0.0449) | npz / 0.08 | 64.01 | loops 4/6 (miss: neck,elbow_r) |
| 2 | ref_vc | 998 / 1000 | - | ok | 0.9478 / 0.9418 | 0.1360 | 0.5255 (0.70/0.42) | 0.0432 (0.0341/0.0330) | npz / 0.07 | 28.25 | VC_ladder (0.5%/0.5%/1%) |
| 2 | ref_vc_alt | 1000 / 1000 | - | ok | 0.9414 / 0.9286 | 0.1419 | 0.4238 (0.55/0.34) | 0.0453 (0.0355/0.0357) | npz / 0.15 | 76.37 | VC_v020 |
| 2 | ref_vc_prebaked | 999 / 1000 | - | - | - | - | - | 0.0446 (0.0347/0.0356) | - | - | - |

## 5. Per-Class Recommendation for the Owner (BEFORE REVIEW)

| class | bench prop(s) | best fymesher arm | vs game VC | recommendation |
|---|---|---|---|---|
| hard (board) | wooden_crate | crate:none | crate misses (quad_a L0 IoU 0.9613 vs 0.9853, rake 0.0978 vs 0.0693, F1 0.0453 vs 0.3590, col 0.0347 vs 0.0234) | Keep game VC lane |
| moulded | oil_barrel, cooler_box | barrel:none; cooler:none | barrel misses (quad_a L0 IoU 0.9695 vs 0.9911, rake 0.0531 vs 0.0378, F1 0.5434 vs 0.3228, col 0.0200 vs 0.0124); cooler misses (quad_a L0 IoU 0.9802 vs 0.9920, rake 0.0844 vs 0.0588, F1 0.0714 vs 0.3258, col 0.0360 vs 0.0250) | Keep game VC lane |
| weapon | wpn_boat_shotgun_pump | shotgun:none | shotgun misses (quad_a L0 IoU 0.9740 vs 0.9943, rake 0.0675 vs 0.0376, F1 0.5430 vs 0.6797, col 0.0184 vs 0.0089) | Keep game VC lane |
| character | shambler | shambler:none | shambler misses (quad_a L0 IoU 0.9643 vs 0.9845, rake 0.1357 vs 0.0799, F1 0.6296 vs 0.7427, col 0.0309 vs 0.0187) | Keep game VC lane |

- **Bake-parity cross-check:** re-baking the project’s `VC_v020` through our M6 bake pipeline matches the project’s pre-baked `judge_v01/VC_L0..2.glb` colour MAD to **<= 0.0007** across all 15 prop-LODs (worst: `shambler` L2 `0.0453` vs `0.0446`; well below the project’s `0.005` noise floor), confirming axis/UV/bake parity with game **for `VC_v020` only** (the pre-baked judge items are `VC_v020` on all 5 props; the ladder refs `VC_v005/v010` have no pre-baked twin, so parity is not shown for them).

### 5b. Diagnosis: why fymesher misses the project’s VC lane (BEFORE REVIEW)

1. **`fymesher remesh --mode tri` (`tri_iso`) is broken at game budgets:** stalls 3.5x-457.7x over budget on every prop-LOD. The M2 multiscale-voting default is a partial cause only; the review's variants (M1 voting, 35 deg, thinned bands, M1+60/90 deg) all stay over 1.02x budget (barrel best 556/430/320 vs 508/380/124), so the floor is structural (see §1); also fails the project’s integrity gate (`c0_nonmanifold`, `c0_same_direction`) on all 5 props.
2. **`fymesher quad` (route A) hits budgets cleanly (15/15) and passes the project’s integrity gate (15/15),** including on `cooler_box` L2 where the project’s `VC_v020` fails `d_backface`, and keeps all Colour MAD values well below the project’s absolute band gates (`<= 0.06/0.07/0.09`). However, its uniform quad-lattice extraction rounds hard corners and bevels, causing consistent losses vs the project’s voxel + COLLAPSE on **S1 IoU** (-0.011 to -0.025 at LOD0), **raking MAD** (+0.015 to +0.056), **crease F1** (especially on crate 0.045 vs 0.359 and cooler 0.071 vs 0.326; barrel L0/L1 is the sole exception where `quad_a` wins F1 0.543/0.591 vs 0.323/0.260; this F1 "win" is precision on a smoother surface that loses IoU, raking and colour, and **crease F1 is recorded by the project’s chain but is NOT in the project’s pick rule** (`PRIM_CHAIN_v01.md`: `b_f1` is recorded and not checked)), and **colour MAD** (+0.008 to +0.012 at LOD0, driven largely by silhouette mismatch `sil`).
3. **`quad_guides` (hand-made M4 guides on barrel & shambler):** does not close the gap vs game VC. On `oil_barrel` it hurts IoU (0.957 vs 0.970), raking MAD (0.059 vs 0.053), F1 (0.331 vs 0.543), and colour MAD (0.023 vs 0.020) relative to unguided `quad_a`. On `shambler` it misses the `neck` exact loop on L0 (`5/6`) and `neck,elbow_r` on L2 (`4/6`, `6/6` on L1 only), so it fails both the geometry/colour gate and the character joint-loop requirement.
4. **`wpn_boat_shotgun_pump` & `shambler` nuance (`VC_v020` vs `VC_ladder`):** against the project’s older 2% `VC_v020` baseline, `quad_a` beats `VC_v020` on all 4 metrics on shotgun LOD0 (`IoU 0.974 vs 0.962, rake 0.0675 vs 0.0679, F1 0.543 vs 0.451, col 0.0184 vs 0.0247`), and `tri_qem` beats `VC_v020` on shotgun LOD0+LOD1 and shambler LOD0. Against the project’s actual production pick (`VC_ladder` `0.5%/0.5%/1%`, Q448), the project’s finer voxel grid jumps to `IoU 0.994 / rake 0.038 / col 0.0089` on shotgun L0 and `IoU 0.985 / rake 0.080 / col 0.0187` on shambler L0, beating every fymesher arm on every LOD. Note that `tri_qem` on shotgun L0 comes closest to `VC_v005` (`IoU 0.9904` tie, `F1 0.6897` win, `Haus 4.65 mm` vs `32.59 mm`, `col 0.0103` vs `0.0089`, missing only raking MAD `0.0458` vs `0.0376` and strict colour `+0.0014`), but stalls on open/high-genus props (`crate` 2,954, `cooler` 865, `shambler` L1/L2 2,261) because `decimate` lacks S1c closing.
5. **`route_b_lod0` (info row):** layout fails on `shotgun` and `shambler`, produces worse geometry & colour than `quad_a` on `barrel` (col 0.0335, `d_backface` FAIL), `cooler` (col 0.0685), and `crate` (col 0.1304, IoU 0.8141); guard picks `route-a-fallback` on 5/5 props.

## 6. Sheets & Artifacts

- `oil_barrel`: `docs/m6/barrel_bench_v01.jpg` (196 KB)
- `wooden_crate`: `docs/m6/crate_bench_v01.jpg` (249 KB)
- `cooler_box`: `docs/m6/cooler_bench_v01.jpg` (194 KB)
- `wpn_boat_shotgun_pump`: `docs/m6/shotgun_bench_v01.jpg` (96 KB)
- `shambler`: `docs/m6/shambler_bench_v01.jpg` (148 KB)
- Raw bench data: `out/m6_v01/{geo,refs,gate,score,bake_in,uv_xatlas,bake_out,measure,bake_in_v02,uv_xatlas_v02,bake_out_v02,measure_v02}/`, summary JSON `out/m6_v01/bench_summary_v01.json`.
- Commands: `fymesher bench examples/bench/m6_game_props_5props_v01.json`, `tools/m6_game_props_eval_v01.py`, `tools/m6_table_v01.py`, `tools/m6_sheets_v01.py`.

## 5c. Review margins (V-FYMESHER-M6, 2026-12-03): best eligible fymesher arm minus the project’s VC reference per prop (VC_v020 on barrel/crate/cooler; VC_ladder 0.5%/0.5%/1% on shotgun & shambler)

Positive = fymesher better; ties per game margins (IoU .01, rake .001). Raking MAD (the metric the project’s pick rule uses) loses on 15/15 prop-LODs by >= 0.0049 (~5x the tie margin). Crease F1 is not in the project’s pick rule. Cooler L2 colour +.0006 is noise (< 0.005 floor). The M4 shambler IoU "win" (+.008/+.005 vs VC_v020) is inside the .01 slack = a tie; against the ladder it is -.020/-.011.

| prop LOD | IoU (tie .01) | rake (tie .001) | F1 (strict) | colour (strict) |
|---|---|---|---|---|
| barrel L0 | -.0062 qem tie | -.0075 qem | +.2206 quad_a | -.0023 qem |
| barrel L1 | -.0107 qem | -.0049 qem | +.3307 quad_a | -.0033 qem |
| barrel L2 | -.0099 quad_a tie | -.0114 | -.0317 | -.0033 |
| crate L0/L1/L2 | -.024/-.022/-.009 tie | -.029/-.024/-.010 | -.314/-.275/-.033 | -.011/-.007/-.005 |
| cooler L0/L1/L2 | -.012/-.010 tie/-.007 tie | -.026/-.017/-.009 | -.254/-.160/-.008 | -.011/-.005/+.0006 (noise) |
| shotgun L0 | -.0039 qem tie | -.0082 qem | +.0100 qem | -.0014 qem |
| shotgun L1/L2 | -.015/-.055 | -.018/-.041 | -.003/+.090 qem | -.007/-.022 |
| shambler L0 | -.0202 quad_a | -.0306 qem | +.0472 qem | -.0122 |
| shambler L1/L2 | -.011/-.0075 tie | -.043/-.035 | -.160/-.086 | -.008/-.006 |

## 5d. Lead decision (2026-12-03)

fymesher is PARKED for game props (2026-12-03): 0/5 vs VC_v020, raking loses 15/15 prop-LODs by >= 5x the tie margin; game keeps the VC ladder lane on all 4 classes. Kept: route A/B, guides + Blender add-on, bench. Not measured: quad/joint-loop topology for rigged characters (owner question FYM-Q6).
