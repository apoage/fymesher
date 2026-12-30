# FYM-M7 Re-Bench: fymesher (2026-12-12) vs the project’s Voxel + COLLAPSE Lane

**Status: BEFORE REVIEW** (run 2026-12-13T14:31:53+01:00; experiment `M7`, base `main` `9613979`, HEAD `a7ec084`; frozen binary `out/m7_v01/bin/fymesher_m7`; historical M6 kept unchanged in `docs/m6/BENCH_v01.md` and `docs/m6/BENCH_v02.md`).

## 1. Harness Reproduction Check (Frozen M6 Binary)

Re-ran `wpn_boat_shotgun_pump` LOD0 `tri_qem` with the frozen M6 binary (`out/m6_v01/bin/fymesher_m6`) through the project’s exact `prim.py gate`, `score_sharp_v01.py`, `xatlas_uv_v03.py`, `bl_sharp_remesh.py --mode bake`, and `bl_render_atlas.py`:
- Geometry GLB SHA-256: `82e236867144bb6eb1b29d30561ad4d1dc5173381394df6fdf94792a4ce68fe8` (exact match across L0/L1/L2).
- Metrics vs stored M6: tris `3200` vs `3200`, game gate `ok` vs `ok`, S1 IoU `0.9904 / 0.9886` vs `0.9904 / 0.9886`, Raking MAD `0.0458` vs `0.0458`, Crease F1 `0.6897` vs `0.6897`, Colour MAD `0.0103` vs `0.0103`, Haus `4.65 mm` vs `4.65 mm` (delta `0.0000` on every metric).

## 2. Colour & Attribute Accounting (Mandatory Disclosure)

- **No fymesher arm outputs colour, UVs, textures, or skin weights.** All 5 cleaned inputs (`clean_v01.glb`) carry `POSITION` only; attribute carry-through step 3 (`run --attributes` through decimate) is **not in the frozen binary** `out/m7_v01/bin/fymesher_m7` (main `9613979`: `fymesher run builtin:decimate ... --attributes` exits `2`: `step 'decimate' (decimate.qem) carries no attributes yet`; item 2(d) skipped). main gained attribute-aware decimation later (FYM-A5..A7, opt-in); it is NOT measured here.
- **How colour reaches every Colour MAD row below (identical to M6 and the project’s VC lane):** the project’s `VC_*.npz` geometry outputs also carry `V`/`F` only (no vertex colour, no UVs). Both the project’s VC refs and every fymesher arm enter the project’s external UV + Cycles texture-bake pipeline (`xatlas_uv_v03.py` -> Blender 5.3.0 `bl_sharp_remesh.py --mode bake`, 2D `DIFFUSE` + `NORMAL` image textures at `2048/1024/512 px` baked from the project’s textured `bakeref_v01.glb`) and are measured by `bl_render_atlas.py`. Colour MAD therefore measures **post-game-bake appearance**, not native fymesher colour transfer. Arms not baked (over-budget non-named pool stalls) have `-` in Colour MAD and are never compared on colour.

## 3. Summary Table: Gate Pass Rates per Arm (vs game VC Reference)

game reference per prop (identical to M6 `BENCH_v02.md`): `VC_v020` on `oil_barrel` / `wooden_crate` / `cooler_box`; `VC_ladder` (`0.5%/0.5%/1%`) on `wpn_boat_shotgun_pump` / `shambler`. M6 gate: `tris <= 1.02x budget`, `S1 IoU >= ref - 0.01`, `Raking MAD <= ref + 0.001`, `Crease F1 >= ref`, `Colour MAD <= ref` (strict; `+0.005` noise floor also shown), and `shambler` joint loops present (unguided arms have none -> `metrics_only` also shown; `no_F1` also shown because `BENCH_v02.md` notes Crease F1 is recorded but not in the project’s pick rule).

| arm | budget ok | game gate ok | props pass (strict / +0.005 col) | prop-LODs pass strict (gate / metrics) | prop-LODs pass +0.005 col (gate / metrics / no-F1) | raking margin (best / med / worst x 0.001) | worst blocking metric (strict) |
|---|---:|---:|---:|---:|---:|---|---|
| `m6_best_eligible` | 15/15 | 15/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -4.90x / -18.00x / -42.80x | rake (15/15) |
| `oracle_all` | 15/15 | 11/15 | 2/5 / 2/5 | 7/15 / 7/15 | 7/15 / 8/15 / 8/15 | +8.20x / +0.10x / -41.80x | colour (7/15) |
| `oracle_pool` | 12/15 | 11/15 | 2/5 / 2/5 | 7/15 / 7/15 | 7/15 / 8/15 / 8/15 | +8.20x / +1.40x / -25.90x | colour (4/15) |
| `route_k5` | 5/15 | 4/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 1/15 / 2/15 | +1.10x / -1.90x / -26.00x | missing (9/15) |
| `route_k3` | 9/15 | 8/15 | 0/5 / 0/5 | 2/15 / 2/15 | 2/15 / 3/15 / 4/15 | +2.70x / -1.90x / -26.00x | missing_or_failed (6/15) |
| `route_k3_main` | 10/15 | 9/15 | 0/5 / 1/5 | 2/15 / 2/15 | 3/15 / 4/15 / 5/15 | +2.70x / -0.90x / -30.20x | colour (6/15) |
| `route_k3_main_bf` | 5/15 | 1/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -23.60x / -43.90x / -86.30x | missing (10/15) |
| `builtin_game_multipart` | 15/15 | 8/15 | 0/5 / 0/5 | 0/15 / 0/15 | 1/15 / 1/15 / 1/15 | -0.60x / -34.20x / -134.60x | colour (15/15) |
| `protect_feat_cli` | 2/15 | 12/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -17.40x / -17.40x / -46.60x | rake (12/15) |
| `protect_feat_qem85` | 5/15 | 8/15 | 0/5 / 0/5 | 0/15 / 0/15 | 1/15 / 1/15 / 1/15 | +0.30x / -2.20x / -18.60x | colour (12/15) |
| `quad_flow` | 12/15 | 9/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -17.00x / -26.20x / -60.30x | rake (12/15) |
| `builtin_decimate` | 7/15 | 10/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -4.90x / -18.00x / -41.00x | rake (15/15) |
| `builtin_decimate_vis` | 7/15 | 10/15 | 0/5 / 0/5 | 0/15 / 0/15 | 1/15 / 1/15 / 1/15 | -0.60x / -14.20x / -28.10x | colour (15/15) |
| `builtin_work` | 8/15 | 9/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -2.80x / -9.10x / -31.90x | rake (15/15) |
| `game_clean_noseal_decimate` | 1/15 | 15/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -11.80x / -11.80x / -11.80x | rake (15/15) |
| `game_clean_remesh_decimate` | 2/15 | 0/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -78.00x / -78.00x / -97.70x | iou (15/15) |
| `game_clean_vis_qem_vis` | 5/15 | 14/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -5.60x / -24.00x / -31.60x | rake (15/15) |
| `game_qem_balanced` | 9/15 | 12/15 | 0/5 / 0/5 | 1/15 / 1/15 | 1/15 / 1/15 / 1/15 | +1.30x / -3.80x / -29.20x | rake (14/15) |
| `game_qem_cad_strict` | 1/15 | 15/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -41.90x / -41.90x / -41.90x | iou (15/15) |
| `game_qem_hard` | 2/15 | 12/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -13.70x / -13.70x / -109.50x | rake (15/15) |
| `game_qem_hard_nostall` | 9/15 | 13/15 | 0/5 / 0/5 | 0/15 / 0/15 | 2/15 / 2/15 / 2/15 | -0.10x / -8.90x / -54.90x | colour (15/15) |
| `game_qem_open_boundary` | 10/15 | 8/15 | 0/5 / 0/5 | 2/15 / 2/15 | 3/15 / 4/15 / 5/15 | +4.20x / -0.20x / -48.60x | colour (11/15) |
| `game_qem_scan` | 4/15 | 11/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -9.60x / -18.20x / -43.50x | rake (15/15) |
| `game_qem_smooth` | 5/15 | 11/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -2.20x / -7.10x / -20.20x | rake (15/15) |
| `game_qem_thin_open` | 4/15 | 12/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -5.40x / -17.90x / -47.30x | rake (15/15) |
| `game_qem_zero_crease` | 9/15 | 8/15 | 0/5 / 0/5 | 2/15 / 2/15 | 3/15 / 4/15 / 5/15 | +1.70x / -1.00x / -25.90x | colour (12/15) |
| `game_vis_drop_balanced` | 4/15 | 9/15 | 0/5 / 0/5 | 1/15 / 1/15 | 1/15 / 1/15 / 1/15 | -0.80x / -3.60x / -95.70x | rake (14/15) |
| `game_vis_drop_decimate` | 2/15 | 9/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -4.90x / -4.90x / -15.40x | rake (15/15) |
| `game_vis_drop_qem_vis` | 2/15 | 9/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -2.20x / -2.20x / -9.90x | rake (15/15) |
| `game_vis_drop_smooth` | 2/15 | 5/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -1.50x / -1.50x / -7.40x | rake (15/15) |
| `game_vis_qem_balanced` | 9/15 | 10/15 | 0/5 / 0/5 | 3/15 / 3/15 | 3/15 / 4/15 / 4/15 | +2.50x / -1.20x / -26.60x | rake (11/15) |
| `game_vis_qem_mild` | 9/15 | 11/15 | 0/5 / 0/5 | 2/15 / 2/15 | 2/15 / 3/15 / 4/15 | +2.70x / -1.90x / -30.20x | rake (11/15) |
| `game_vis_qem_strong` | 5/15 | 9/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -5.20x / -24.30x / -38.10x | rake (11/15) |
| `game_voxel_hi_decimate` | 11/15 | 12/15 | 0/5 / 1/5 | 2/15 / 2/15 | 4/15 / 4/15 / 4/15 | +8.20x / -2.60x / -23.60x | colour (10/15) |
| `game_voxel_nostall_decimate` | 12/15 | 12/15 | 1/5 / 1/5 | 3/15 / 3/15 | 4/15 / 4/15 / 4/15 | +8.10x / -1.00x / -11.40x | colour (9/15) |
| `game_voxel_proxy` | 12/15 | 12/15 | 0/5 / 0/5 | 1/15 / 1/15 | 1/15 / 1/15 / 3/15 | +6.70x / +1.70x / -21.70x | colour (11/15) |
| `game_voxel_sharp_decimate` | 12/15 | 11/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -3.30x / -19.00x / -29.90x | rake (12/15) |
| `game_voxel_smooth_decimate` | 12/15 | 11/15 | 1/5 / 1/5 | 4/15 / 4/15 | 5/15 / 5/15 / 5/15 | +5.20x / -2.80x / -14.20x | colour (8/15) |
| `game_work_tuned` | 5/15 | 11/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -8.00x / -20.80x / -41.80x | rake (12/15) |
| `vc_ours` | 12/15 | 12/15 | 0/5 / 0/5 | 0/15 / 0/15 | 0/15 / 0/15 / 0/15 | -6.30x / -16.50x / -44.30x | rake (12/15) |

## 4. Oracle & Margin Comparison vs M6 (Per Prop x LOD)

Positive margin = fymesher better than game reference; units of tie margin: IoU `0.01`, Raking MAD `0.001`, Colour noise floor `0.005` (so `>= -1.00x` ties/passes on IoU, Raking, and `+0.005` Colour; `>= 0` passes strict F1 and strict Colour).

| prop | LOD | budget | game ref | M6 best arm (rake margin) | M7 oracle_pool arm | M7 oracle_all arm | B/IoU/Rake/F1/Col (strict) | IoU margin (x0.01) | Rake margin (x0.001) | F1 delta | Col margin (x0.005) | blocking metric(s) (strict / +0.005) |
|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| `oil_barrel` | L0 | 508 | VC_v020 | tri_qem (-7.50x) | `game_vis_qem_mild` | `game_vis_qem_mild` | P/P/P/P/P | -0.0001 (-0.01x) | +0.0014 (+1.40x) | +0.0941 | +0.0010 (+0.20x) | PASS / PASS |
| `oil_barrel` | L1 | 380 | VC_v020 | tri_qem (-4.90x) | `game_qem_open_boundary` | `game_qem_open_boundary` | P/P/P/P/P | -0.0014 (-0.14x) | +0.0028 (+2.80x) | +0.0727 | +0.0006 (+0.12x) | PASS / PASS |
| `oil_barrel` | L2 | 124 | VC_v020 | quad_a (-11.40x) | `game_voxel_smooth_decimate` | `game_voxel_smooth_decimate` | P/P/P/P/P | +0.0027 (+0.27x) | -0.0009 (-0.90x) | +0.0918 | +0.0006 (+0.12x) | PASS / PASS |
| `wooden_crate` | L0 | 264 | VC_v020 | quad_a (-28.50x) | `none` | `builtin_game_multipart` | P/F/F/F/F | -0.0958 (-9.58x) | -0.0418 (-41.80x) | -0.1831 | -0.0520 (-10.40x) | iou,rake,f1,colour / iou,rake,f1,colour |
| `wooden_crate` | L1 | 188 | VC_v020 | quad_a (-23.50x) | `none` | `builtin_game_multipart` | P/F/F/F/F | -0.0975 (-9.75x) | -0.0390 (-39.00x) | -0.1475 | -0.0491 (-9.82x) | iou,rake,f1,colour / iou,rake,f1,colour |
| `wooden_crate` | L2 | 96 | VC_v020 | quad_a (-9.50x) | `none` | `builtin_game_multipart` | P/F/F/F/F | -0.1176 (-11.76x) | -0.0342 (-34.20x) | -0.0384 | -0.0551 (-11.02x) | iou,rake,f1,colour / iou,rake,f1,colour |
| `cooler_box` | L0 | 598 | VC_v020 | quad_a (-25.60x) | `game_voxel_hi_decimate` | `game_voxel_hi_decimate` | P/P/P/P/P | -0.0004 (-0.04x) | +0.0082 (+8.20x) | +0.2151 | +0.0022 (+0.44x) | PASS / PASS |
| `cooler_box` | L1 | 390 | VC_v020 | quad_a (-17.30x) | `game_voxel_nostall_decimate` | `game_voxel_nostall_decimate` | P/P/P/P/P | +0.0020 (+0.20x) | +0.0058 (+5.80x) | +0.0785 | +0.0045 (+0.90x) | PASS / PASS |
| `cooler_box` | L2 | 180 | VC_v020 | quad_a (-8.80x) | `game_voxel_proxy` | `game_voxel_proxy` | P/P/P/P/P | +0.0055 (+0.55x) | +0.0057 (+5.70x) | +0.0387 | +0.0075 (+1.50x) | PASS / PASS |
| `wpn_boat_shotgun_pump` | L0 | 3200 | VC_ladder (0.5%/0.5%/1%) | tri_qem (-8.20x) | `game_vis_qem_balanced` | `game_vis_qem_balanced` | P/P/P/P/P | +0.0006 (+0.06x) | +0.0001 (+0.10x) | +0.0126 | +0.0009 (+0.18x) | PASS / PASS |
| `wpn_boat_shotgun_pump` | L1 | 1600 | VC_ladder (0.5%/0.5%/1%) | tri_qem (-18.00x) | `game_vis_qem_balanced` | `game_vis_qem_balanced` | P/P/F/P/P | -0.0011 (-0.11x) | -0.0018 (-1.80x) | +0.0220 | +0.0003 (+0.06x) | rake / rake |
| `wpn_boat_shotgun_pump` | L2 | 500 | VC_ladder (0.5%/0.5%/1%) | tri_qem (-41.00x) | `game_vis_qem_balanced` | `game_vis_qem_balanced` | P/P/F/P/F | -0.0083 (-0.83x) | -0.0066 (-6.60x) | +0.0270 | -0.0011 (-0.22x) | rake,colour / rake |
| `shambler` | L0 | 5000 | VC_ladder (0.5%/0.5%/1%) | tri_qem (-30.60x) | `game_vis_qem_mild` | `game_vis_qem_mild` | P/P/P/P/F | -0.0009 (-0.09x) | +0.0011 (+1.10x) | +0.0293 | -0.0006 (-0.12x) | colour,joint_loops / joint_loops |
| `shambler` | L1 | 2000 | VC_ladder (0.5%/0.5%/1%) | quad_a (-42.80x) | `game_qem_zero_crease` | `game_qem_zero_crease` | P/F/F/P/F | -0.0172 (-1.72x) | -0.0259 (-25.90x) | +0.0266 | -0.0124 (-2.48x) | iou,rake,colour,joint_loops / iou,rake,colour,joint_loops |
| `shambler` | L2 | 1000 | VC_ladder (0.5%/0.5%/1%) | quad_a (-34.70x) | `game_voxel_proxy` | `game_voxel_proxy` | P/F/P/F/F | -0.0450 (-4.50x) | +0.0040 (+4.00x) | -0.2097 | -0.0085 (-1.70x) | iou,f1,colour,joint_loops / iou,f1,colour,joint_loops |

**Oracle blocker ranking across all 15 prop-LODs (strict / +0.005 col noise floor):**
- `colour`: blocks **7/15** prop-LODs strict (**5/15** at +0.005 colour floor)
- `rake`: blocks **6/15** prop-LODs strict (**6/15** at +0.005 colour floor)
- `iou`: blocks **5/15** prop-LODs strict (**5/15** at +0.005 colour floor)
- `f1`: blocks **4/15** prop-LODs strict (**4/15** at +0.005 colour floor)
- `joint_loops`: blocks **3/15** prop-LODs strict (**3/15** at +0.005 colour floor)

## 5. Router (`scripts/router/route.py`) Behavior on the 5 game Props

| prop | LOD | k=3 leaf | k=3 winner | k=3 widened | k=3 B/IoU/Rake/F1/Col | k=5 winner | k=5 widened | k=5 B/IoU/Rake/F1/Col | oracle_pool winner |
|---|---:|---|---|---|---|---|---|---|---|
| `oil_barrel` | L0 | rt.leaf3 | `recipe:recipes/game/vis_qem_mild.json` | False | P/P/P/P/P | `-` | - | - | `game_vis_qem_mild` |
| `oil_barrel` | L1 | rt.leaf3 | `recipe:recipes/game/vis_qem_mild.json` | False | P/P/P/P/P | `-` | - | - | `game_qem_open_boundary` |
| `oil_barrel` | L2 | rt.leaf3 | `recipe:recipes/game/vis_qem_mild.json` | False | P/P/F/P/F | `-` | - | - | `game_voxel_smooth_decimate` |
| `wooden_crate` | L0 | rt.leaf4 | `None` | True | F/F/F/F/F | `-` | - | - | `none` |
| `wooden_crate` | L1 | rt.leaf4 | `None` | True | F/F/F/F/F | `-` | - | - | `none` |
| `wooden_crate` | L2 | rt.leaf4 | `None` | True | F/F/F/F/F | `-` | - | - | `none` |
| `cooler_box` | L0 | rt.leaf4 | `recipe:recipes/game/qem_balanced.json` | False | P/P/F/P/F | `-` | - | - | `game_voxel_hi_decimate` |
| `cooler_box` | L1 | rt.leaf4 | `None` | True | F/F/F/F/F | `-` | - | - | `game_voxel_nostall_decimate` |
| `cooler_box` | L2 | rt.leaf4 | `None` | True | F/F/F/F/F | `-` | - | - | `game_voxel_proxy` |
| `wpn_boat_shotgun_pump` | L0 | rt.leaf3 | `recipe:recipes/game/vis_qem_mild.json` | False | P/P/P/F/P | `recipe:recipes/game/vis_qem_mild.json` | False | P/P/P/F/P | `game_vis_qem_balanced` |
| `wpn_boat_shotgun_pump` | L1 | rt.leaf3 | `recipe:recipes/game/vis_qem_mild.json` | False | P/P/F/P/P | `recipe:recipes/game/vis_qem_mild.json` | False | P/P/F/P/P | `game_vis_qem_balanced` |
| `wpn_boat_shotgun_pump` | L2 | rt.leaf3 | `recipe:recipes/game/vis_qem_mild.json` | False | P/F/F/P/F | `recipe:recipes/game/vis_qem_mild.json` | False | P/F/F/P/F | `game_vis_qem_balanced` |
| `shambler` | L0 | rt.leaf4 | `recipe:recipes/game/vis_qem_mild.json` | False | P/P/P/P/F | `recipe:recipes/game/vis_qem_mild.json` | False | P/P/P/P/F | `game_vis_qem_mild` |
| `shambler` | L1 | rt.leaf4 | `recipe:recipes/game/qem_open_boundary.json` | False | P/F/F/P/F | `recipe:recipes/game/qem_open_boundary.json` | False | P/F/F/P/F | `game_qem_zero_crease` |
| `shambler` | L2 | rt.leaf4 | `None` | True | F/F/F/F/F | `None` | True | F/F/F/F/F | `game_voxel_proxy` |

## 6. Full Per-Prop, Per-LOD, Per-Arm Benchmark Tables

Columns: `B/IoU/Rake/F1/Col` = strict pass (`P`) or fail (`F`) against game `ref_vc`; `Rake m` = `(ref - cand) / 0.001` (positive = fymesher better, `>= -1.0x` ties); `IoU m` = `(cand - ref) / 0.01` (`>= -1.0x` ties); `Col m` = `(ref - cand) / 0.005` (`>= 0` strict, `>= -1.0x` within 0.005 noise floor).

### 6.1 `oil_barrel` (class: moulded; budgets: 508/380/124; ref: VC_v020; sheet: `out/m7_v01/sheets/barrel_m7_v01.jpg`)

| LOD | arm | tris / budget | game gate | S1 IoU (m) | Raking MAD (m) | Crease F1 (d) | Colour MAD post-bake (m) | B/I/R/F/C | wall s | note |
|---:|---|---|---|---|---|---|---|---|---:|---|
| L0 | **ref_vc (VC_v020)** | 508/508 | ok | 0.9911 (ref) | 0.0378 (ref) | 0.3228 (ref) | 0.0124 (ref) | REF | - | game ref |
| L0 | *M6 best (`tri_qem`)* | 508/508 | ok | 0.9849 (-0.62x) | 0.0453 (-7.50x) | 0.4309 (+0.108) | 0.0147 (-0.46x) | P/P/F/P/F | - | M6 stored |
| L0 | `route_k3` | 508/508 | ok | 0.9910 (-0.01x) | 0.0364 (+1.40x) | 0.4169 (+0.094) | 0.0114 (+0.20x) | P/P/P/P/P | 474.8 | pick=recipe:recipes/game/vis_qem_mild.json |
| L0 | `route_k3_main` | 508/508 | ok | 0.9910 (-0.01x) | 0.0364 (+1.40x) | 0.4169 (+0.094) | 0.0114 (+0.20x) | P/P/P/P/P | 472.0 | pick=recipe:recipes/game/vis_qem_mild.json |
| L0 | `builtin_game_multipart` | 508/508 | ok | 0.9874 (-0.37x) | 0.0418 (-4.00x) | 0.4550 (+0.132) | 0.0135 (-0.22x) | P/P/F/P/F | 97.2 | - |
| L0 | `protect_feat_cli` | 2030/508 **OVER** | ok | 0.9479 (-4.32x) | 0.1208 (-83.00x) | 0.3730 (+0.050) | 0.1114 (-19.80x) | F/F/F/P/F | 44.7 | - |
| L0 | `protect_feat_qem85` | 508/508 | ok | 0.9890 (-0.21x) | 0.0397 (-1.90x) | 0.4435 (+0.121) | 0.0125 (-0.02x) | P/P/F/P/F | 55.8 | - |
| L0 | `quad_flow` | 468/508 | ok | 0.9601 (-3.10x) | 0.0640 (-26.20x) | 0.4842 (+0.161) | 0.0227 (-2.06x) | P/F/F/P/F | 65.9 | q=1.000 |
| L0 | `builtin_decimate` | 508/508 | ok | 0.9849 (-0.62x) | 0.0453 (-7.50x) | 0.4309 (+0.108) | 0.0147 (-0.46x) | P/P/F/P/F | 60.1 | - |
| L0 | `builtin_decimate_vis` | 508/508 | ok | 0.9874 (-0.37x) | 0.0418 (-4.00x) | 0.4550 (+0.132) | 0.0135 (-0.22x) | P/P/F/P/F | 95.9 | - |
| L0 | `builtin_work` | 492/508 | ok | 0.9577 (-3.34x) | 0.0406 (-2.80x) | 0.3512 (+0.028) | 0.0222 (-1.96x) | P/F/F/P/F | 141.6 | - |
| L0 | `game_clean_noseal_decimate` | 2823/508 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 61.6 | unbaked(over) |
| L0 | `game_clean_remesh_decimate` | 2588/508 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 73.2 | unbaked(over) |
| L0 | `game_clean_vis_qem_vis` | 508/508 | ok | 0.9710 (-2.01x) | 0.0514 (-13.60x) | 0.4802 (+0.157) | 0.0193 (-1.38x) | P/F/F/P/F | 147.9 | - |
| L0 | `game_qem_balanced` | 508/508 | ok | 0.9899 (-0.12x) | 0.0392 (-1.40x) | 0.4318 (+0.109) | 0.0120 (+0.08x) | P/P/F/P/P | 70.5 | - |
| L0 | `game_qem_cad_strict` | 2830/508 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 53.9 | unbaked(over) |
| L0 | `game_qem_hard` | 1216/508 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 52.1 | unbaked(over) |
| L0 | `game_qem_hard_nostall` | 508/508 | ok | 0.9891 (-0.20x) | 0.0401 (-2.30x) | 0.4045 (+0.082) | 0.0127 (-0.06x) | P/P/F/P/F | 82.1 | - |
| L0 | `game_qem_open_boundary` | 508/508 | ok | 0.9917 (+0.06x) | 0.0366 (+1.20x) | 0.4414 (+0.119) | 0.0113 (+0.22x) | P/P/P/P/P | 87.3 | - |
| L0 | `game_qem_scan` | 508/508 | ok | 0.9706 (-2.05x) | 0.0560 (-18.20x) | 0.5509 (+0.228) | 0.0198 (-1.48x) | P/F/F/P/F | 94.1 | - |
| L0 | `game_qem_smooth` | 508/508 | ok | 0.9864 (-0.47x) | 0.0442 (-6.40x) | 0.3849 (+0.062) | 0.0139 (-0.30x) | P/P/F/P/F | 73.0 | - |
| L0 | `game_qem_thin_open` | 508/508 | ok | 0.9683 (-2.28x) | 0.0557 (-17.90x) | 0.6260 (+0.303) | 0.0211 (-1.74x) | P/F/F/P/F | 70.8 | - |
| L0 | `game_qem_zero_crease` | 508/508 | ok | 0.9915 (+0.04x) | 0.0377 (+0.10x) | 0.3932 (+0.070) | 0.0114 (+0.20x) | P/P/P/P/P | 66.0 | - |
| L0 | `game_vis_drop_balanced` | 1457/508 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 117.7 | unbaked(over) |
| L0 | `game_vis_drop_decimate` | 2815/508 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 113.6 | unbaked(over) |
| L0 | `game_vis_drop_qem_vis` | 2747/508 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 151.4 | unbaked(over) |
| L0 | `game_vis_drop_smooth` | 3048/508 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 103.0 | unbaked(over) |
| L0 | `game_vis_qem_balanced` | 508/508 | ok | 0.9911 (+0.00x) | 0.0369 (+0.90x) | 0.3955 (+0.073) | 0.0118 (+0.12x) | P/P/P/P/P | 99.5 | - |
| L0 | `game_vis_qem_mild` | 508/508 | ok | 0.9910 (-0.01x) | 0.0364 (+1.40x) | 0.4169 (+0.094) | 0.0114 (+0.20x) | P/P/P/P/P | 115.5 | - |
| L0 | `game_vis_qem_strong` | 508/508 | ok | 0.9694 (-2.17x) | 0.0499 (-12.10x) | 0.5564 (+0.234) | 0.0197 (-1.46x) | P/F/F/P/F | 110.0 | - |
| L0 | `game_voxel_hi_decimate` | 508/508 | ok | 0.9899 (-0.12x) | 0.0372 (+0.60x) | 0.3499 (+0.027) | 0.0119 (+0.10x) | P/P/P/P/P | 32.1 | - |
| L0 | `game_voxel_nostall_decimate` | 508/508 | ok | 0.9808 (-1.03x) | 0.0388 (-1.00x) | 0.4113 (+0.088) | 0.0156 (-0.64x) | P/F/P/P/F | 12.6 | - |
| L0 | `game_voxel_proxy` | 508/508 | ok | 0.9436 (-4.75x) | 0.0361 (+1.70x) | 0.3014 (-0.021) | 0.0251 (-2.54x) | P/F/P/F/F | 14.2 | - |
| L0 | `game_voxel_sharp_decimate` | 508/508 | ok | 0.9756 (-1.55x) | 0.0598 (-22.00x) | 0.2950 (-0.028) | 0.0201 (-1.54x) | P/F/F/F/F | 13.7 | - |
| L0 | `game_voxel_smooth_decimate` | 508/508 | ok | 0.9826 (-0.85x) | 0.0406 (-2.80x) | 0.3675 (+0.045) | 0.0154 (-0.60x) | P/P/F/P/F | 15.6 | - |
| L0 | `game_work_tuned` | 454/508 | ok | 0.9317 (-5.94x) | 0.0581 (-20.30x) | 0.1970 (-0.126) | 0.0327 (-4.06x) | P/F/F/F/F | 58.5 | - |
| L0 | `vc_ours` | 508/508 | ok | 0.9767 (-1.44x) | 0.0543 (-16.50x) | 0.4782 (+0.155) | 0.0185 (-1.22x) | P/F/F/P/F | 10.9 | - |
| L1 | **ref_vc (VC_v020)** | 380/380 | ok | 0.9884 (ref) | 0.0455 (ref) | 0.2598 (ref) | 0.0141 (ref) | REF | - | game ref |
| L1 | *M6 best (`tri_qem`)* | 380/380 | ok | 0.9777 (-1.07x) | 0.0504 (-4.90x) | 0.4969 (+0.237) | 0.0174 (-0.66x) | P/F/F/P/F | - | M6 stored |
| L1 | `route_k3` | 380/380 | ok | 0.9868 (-0.16x) | 0.0428 (+2.70x) | 0.3515 (+0.092) | 0.0136 (+0.10x) | P/P/P/P/P | 647.5 | pick=recipe:recipes/game/vis_qem_mild.json |
| L1 | `route_k3_main` | 380/380 | ok | 0.9868 (-0.16x) | 0.0428 (+2.70x) | 0.3515 (+0.092) | 0.0136 (+0.10x) | P/P/P/P/P | 468.6 | pick=recipe:recipes/game/vis_qem_mild.json |
| L1 | `builtin_game_multipart` | 380/380 | ok | 0.9786 (-0.98x) | 0.0461 (-0.60x) | 0.5090 (+0.249) | 0.0170 (-0.58x) | P/P/P/P/F | 96.2 | - |
| L1 | `protect_feat_cli` | 2030/380 **OVER** | ok | 0.9479 (-4.05x) | 0.1208 (-75.30x) | 0.3730 (+0.113) | 0.1106 (-19.30x) | F/F/F/P/F | 53.6 | - |
| L1 | `protect_feat_qem85` | 380/380 | ok | 0.9807 (-0.77x) | 0.0452 (+0.30x) | 0.4018 (+0.142) | 0.0159 (-0.36x) | P/P/P/P/F | 55.8 | - |
| L1 | `quad_flow` | 370/380 | ok | 0.9612 (-2.72x) | 0.0655 (-20.00x) | 0.4439 (+0.184) | 0.0238 (-1.94x) | P/F/F/P/F | 64.4 | q=1.000 |
| L1 | `builtin_decimate` | 380/380 | ok | 0.9777 (-1.07x) | 0.0504 (-4.90x) | 0.4969 (+0.237) | 0.0174 (-0.66x) | P/F/F/P/F | 55.8 | - |
| L1 | `builtin_decimate_vis` | 380/380 | ok | 0.9786 (-0.98x) | 0.0461 (-0.60x) | 0.5090 (+0.249) | 0.0170 (-0.58x) | P/P/P/P/F | 106.2 | - |
| L1 | `builtin_work` | 374/380 | ok | 0.9510 (-3.74x) | 0.0495 (-4.00x) | 0.2918 (+0.032) | 0.0247 (-2.12x) | P/F/F/P/F | 134.2 | - |
| L1 | `game_clean_noseal_decimate` | 2823/380 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 75.6 | unbaked(over) |
| L1 | `game_clean_remesh_decimate` | 2588/380 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 73.1 | unbaked(over) |
| L1 | `game_clean_vis_qem_vis` | 380/380 | ok | 0.9524 (-3.60x) | 0.0746 (-29.10x) | 0.4705 (+0.211) | 0.0362 (-4.42x) | P/F/F/P/F | 182.0 | - |
| L1 | `game_qem_balanced` | 380/380 | ok | 0.9869 (-0.15x) | 0.0442 (+1.30x) | 0.3410 (+0.081) | 0.0139 (+0.04x) | P/P/P/P/P | 51.8 | - |
| L1 | `game_qem_cad_strict` | 2830/380 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 53.7 | unbaked(over) |
| L1 | `game_qem_hard` | 1216/380 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 71.9 | unbaked(over) |
| L1 | `game_qem_hard_nostall` | 380/380 | ok | 0.9790 (-0.94x) | 0.0456 (-0.10x) | 0.4185 (+0.159) | 0.0165 (-0.48x) | P/P/P/P/F | 78.4 | - |
| L1 | `game_qem_open_boundary` | 380/380 | ok | 0.9870 (-0.14x) | 0.0427 (+2.80x) | 0.3325 (+0.073) | 0.0135 (+0.12x) | P/P/P/P/P | 59.9 | - |
| L1 | `game_qem_scan` | 420/380 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 93.2 | unbaked(over) |
| L1 | `game_qem_smooth` | 380/380 | ok | 0.9746 (-1.38x) | 0.0532 (-7.70x) | 0.4548 (+0.195) | 0.0182 (-0.82x) | P/F/F/P/F | 90.5 | - |
| L1 | `game_qem_thin_open` | 414/380 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 68.5 | unbaked(over) |
| L1 | `game_qem_zero_crease` | 380/380 | ok | 0.9874 (-0.10x) | 0.0438 (+1.70x) | 0.3767 (+0.117) | 0.0138 (+0.06x) | P/P/P/P/P | 71.9 | - |
| L1 | `game_vis_drop_balanced` | 1457/380 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 117.1 | unbaked(over) |
| L1 | `game_vis_drop_decimate` | 2815/380 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 107.1 | unbaked(over) |
| L1 | `game_vis_drop_qem_vis` | 2747/380 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 151.5 | unbaked(over) |
| L1 | `game_vis_drop_smooth` | 3048/380 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 97.8 | unbaked(over) |
| L1 | `game_vis_qem_balanced` | 380/380 | ok | 0.9885 (+0.01x) | 0.0430 (+2.50x) | 0.3574 (+0.098) | 0.0137 (+0.08x) | P/P/P/P/P | 92.2 | - |
| L1 | `game_vis_qem_mild` | 380/380 | ok | 0.9868 (-0.16x) | 0.0428 (+2.70x) | 0.3515 (+0.092) | 0.0136 (+0.10x) | P/P/P/P/P | 110.2 | - |
| L1 | `game_vis_qem_strong` | 380/380 | ok | 0.9547 (-3.37x) | 0.0698 (-24.30x) | 0.6031 (+0.343) | 0.0380 (-4.78x) | P/F/F/P/F | 114.4 | - |
| L1 | `game_voxel_hi_decimate` | 380/380 | ok | 0.9852 (-0.32x) | 0.0432 (+2.30x) | 0.3338 (+0.074) | 0.0143 (-0.04x) | P/P/P/P/F | 13.7 | - |
| L1 | `game_voxel_nostall_decimate` | 380/380 | ok | 0.9761 (-1.23x) | 0.0429 (+2.60x) | 0.4328 (+0.173) | 0.0176 (-0.70x) | P/F/P/P/F | 13.2 | - |
| L1 | `game_voxel_proxy` | 380/380 | ok | 0.9446 (-4.38x) | 0.0388 (+6.70x) | 0.4813 (+0.222) | 0.0250 (-2.18x) | P/F/P/P/F | 15.6 | - |
| L1 | `game_voxel_sharp_decimate` | 380/380 | ok | 0.9712 (-1.72x) | 0.0617 (-16.20x) | 0.3685 (+0.109) | 0.0219 (-1.56x) | P/F/F/P/F | 17.1 | - |
| L1 | `game_voxel_smooth_decimate` | 380/380 | ok | 0.9785 (-0.99x) | 0.0456 (-0.10x) | 0.3871 (+0.127) | 0.0169 (-0.56x) | P/P/P/P/F | 16.7 | - |
| L1 | `game_work_tuned` | 344/380 | ok | 0.9007 (-8.77x) | 0.0663 (-20.80x) | 0.0047 (-0.255) | 0.0558 (-8.34x) | P/F/F/F/F | 53.3 | - |
| L1 | `vc_ours` | 380/380 | ok | 0.9730 (-1.54x) | 0.0610 (-15.50x) | 0.4730 (+0.213) | 0.0203 (-1.24x) | P/F/F/P/F | 11.1 | - |
| L2 | **ref_vc (VC_v020)** | 124/124 | ok | 0.9622 (ref) | 0.0535 (ref) | 0.4132 (ref) | 0.0231 (ref) | REF | - | game ref |
| L2 | *M6 best (`quad_a`)* | 118/124 | ok | 0.9523 (-0.99x) | 0.0649 (-11.40x) | 0.3744 (-0.039) | 0.0264 (-0.66x) | P/P/F/F/F | - | M6 stored |
| L2 | `route_k3` | 124/124 | ok | 0.9558 (-0.64x) | 0.0569 (-3.40x) | 0.4701 (+0.057) | 0.0246 (-0.30x) | P/P/F/P/F | 590.6 | pick=recipe:recipes/game/vis_qem_mild.json |
| L2 | `route_k3_main` | 124/124 | ok | 0.9549 (-0.73x) | 0.0544 (-0.90x) | 0.4881 (+0.075) | 0.0252 (-0.42x) | P/P/P/P/F | 471.2 | pick=recipe:recipes/game/voxel_hi_decimate.json |
| L2 | `builtin_game_multipart` | 124/124 | ok | 0.9510 (-1.12x) | 0.0816 (-28.10x) | 0.4429 (+0.030) | 0.0455 (-4.48x) | P/F/F/P/F | 79.5 | - |
| L2 | `protect_feat_cli` | 2030/124 **OVER** | ok | 0.9479 (-1.43x) | 0.1208 (-67.30x) | 0.3730 (-0.040) | 0.1099 (-17.36x) | F/F/F/F/F | 53.0 | - |
| L2 | `protect_feat_qem85` | 124/124 | ok | 0.9539 (-0.83x) | 0.0557 (-2.20x) | 0.5123 (+0.099) | 0.0253 (-0.44x) | P/P/F/P/F | 54.5 | - |
| L2 | `quad_flow` | 118/124 | ok | 0.9568 (-0.54x) | 0.0705 (-17.00x) | 0.4067 (-0.006) | 0.0248 (-0.34x) | P/P/F/F/F | 61.7 | q=1.000 |
| L2 | `builtin_decimate` | 124/124 | ok | 0.9430 (-1.92x) | 0.0933 (-39.80x) | 0.3815 (-0.032) | 0.0687 (-9.12x) | P/F/F/F/F | 64.2 | - |
| L2 | `builtin_decimate_vis` | 124/124 | ok | 0.9510 (-1.12x) | 0.0816 (-28.10x) | 0.4429 (+0.030) | 0.0455 (-4.48x) | P/F/F/P/F | 103.5 | - |
| L2 | `builtin_work` | 116/124 | ok | 0.8343 (-12.79x) | 0.0812 (-27.70x) | 0.0029 (-0.410) | 0.2125 (-37.88x) | P/F/F/F/F | 127.5 | - |
| L2 | `game_clean_noseal_decimate` | 2823/124 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 63.3 | unbaked(over) |
| L2 | `game_clean_remesh_decimate` | 2588/124 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 107.6 | unbaked(over) |
| L2 | `game_clean_vis_qem_vis` | 348/124 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 184.3 | unbaked(over) |
| L2 | `game_qem_balanced` | 124/124 | ok | 0.9540 (-0.82x) | 0.0573 (-3.80x) | 0.4968 (+0.084) | 0.0251 (-0.40x) | P/P/F/P/F | 49.7 | - |
| L2 | `game_qem_cad_strict` | 2830/124 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 54.3 | unbaked(over) |
| L2 | `game_qem_hard` | 1216/124 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 71.9 | unbaked(over) |
| L2 | `game_qem_hard_nostall` | 124/124 | ok | 0.9559 (-0.63x) | 0.0544 (-0.90x) | 0.6587 (+0.245) | 0.0250 (-0.38x) | P/P/P/P/F | 89.8 | - |
| L2 | `game_qem_open_boundary` | 124/124 | ok | 0.9570 (-0.52x) | 0.0591 (-5.60x) | 0.4043 (-0.009) | 0.0252 (-0.42x) | P/P/F/F/F | 60.9 | - |
| L2 | `game_qem_scan` | 420/124 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 81.9 | unbaked(over) |
| L2 | `game_qem_smooth` | 194/124 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 90.8 | unbaked(over) |
| L2 | `game_qem_thin_open` | 414/124 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 69.3 | unbaked(over) |
| L2 | `game_qem_zero_crease` | 124/124 | ok | 0.9586 (-0.36x) | 0.0551 (-1.60x) | 0.5535 (+0.140) | 0.0237 (-0.12x) | P/P/F/P/F | 71.8 | - |
| L2 | `game_vis_drop_balanced` | 1457/124 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 108.4 | unbaked(over) |
| L2 | `game_vis_drop_decimate` | 2815/124 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 109.8 | unbaked(over) |
| L2 | `game_vis_drop_qem_vis` | 2747/124 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 135.6 | unbaked(over) |
| L2 | `game_vis_drop_smooth` | 3048/124 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 103.3 | unbaked(over) |
| L2 | `game_vis_qem_balanced` | 124/124 | ok | 0.9550 (-0.72x) | 0.0565 (-3.00x) | 0.3844 (-0.029) | 0.0255 (-0.48x) | P/P/F/F/F | 107.8 | - |
| L2 | `game_vis_qem_mild` | 124/124 | ok | 0.9558 (-0.64x) | 0.0569 (-3.40x) | 0.4701 (+0.057) | 0.0246 (-0.30x) | P/P/F/P/F | 96.9 | - |
| L2 | `game_vis_qem_strong` | 358/124 **OVER** | ok | 0.9113 (-5.09x) | 0.1009 (-47.40x) | 0.4720 (+0.059) | 0.0920 (-13.78x) | F/F/F/P/F | 97.8 | - |
| L2 | `game_voxel_hi_decimate` | 124/124 | ok | 0.9549 (-0.73x) | 0.0544 (-0.90x) | 0.4881 (+0.075) | 0.0252 (-0.42x) | P/P/P/P/F | 13.8 | - |
| L2 | `game_voxel_nostall_decimate` | 124/124 | ok | 0.9610 (-0.12x) | 0.0530 (+0.50x) | 0.5860 (+0.173) | 0.0236 (-0.10x) | P/P/P/P/F | 15.4 | - |
| L2 | `game_voxel_proxy` | 124/124 | ok | 0.9416 (-2.06x) | 0.0490 (+4.50x) | 0.4711 (+0.058) | 0.0280 (-0.98x) | P/F/P/P/F | 15.6 | - |
| L2 | `game_voxel_sharp_decimate` | 124/124 | ok | 0.9516 (-1.06x) | 0.0797 (-26.20x) | 0.4757 (+0.062) | 0.0463 (-4.64x) | P/F/F/P/F | 14.9 | - |
| L2 | `game_voxel_smooth_decimate` | 124/124 | ok | 0.9649 (+0.27x) | 0.0544 (-0.90x) | 0.5050 (+0.092) | 0.0225 (+0.12x) | P/P/P/P/P | 18.0 | - |
| L2 | `game_work_tuned` | 360/124 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 71.0 | unbaked(over) |
| L2 | `vc_ours` | 124/124 | ok | 0.9543 (-0.79x) | 0.0875 (-34.00x) | 0.4866 (+0.073) | 0.0541 (-6.20x) | P/P/F/P/F | 11.4 | - |

### 6.2 `wooden_crate` (class: hard; budgets: 264/188/96; ref: VC_v020; sheet: `out/m7_v01/sheets/crate_m7_v01.jpg`)

| LOD | arm | tris / budget | game gate | S1 IoU (m) | Raking MAD (m) | Crease F1 (d) | Colour MAD post-bake (m) | B/I/R/F/C | wall s | note |
|---:|---|---|---|---|---|---|---|---|---:|---|
| L0 | **ref_vc (VC_v020)** | 264/264 | ok | 0.9853 (ref) | 0.0693 (ref) | 0.3590 (ref) | 0.0234 (ref) | REF | - | game ref |
| L0 | *M6 best (`quad_a`)* | 262/264 | ok | 0.9613 (-2.40x) | 0.0978 (-28.50x) | 0.0453 (-0.314) | 0.0347 (-2.26x) | P/F/F/F/F | - | M6 stored |
| L0 | `route_k3` | -/264 | - | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 920.8 | no_candidate_passed; unbaked(over) |
| L0 | `route_k3_main` | -/264 | - | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 1398.7 | no_candidate_passed; unbaked(over) |
| L0 | `route_k3_main_bf` | 264/264 | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.8978 (-8.75x) | 0.1147 (-45.40x) | 0.2233 (-0.136) | 0.0708 (-9.48x) | P/F/F/F/F | 1398.7 | pick=recipe:recipes/game/multipart_coverage.json |
| L0 | `builtin_game_multipart` | 264/264 | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.8895 (-9.58x) | 0.1111 (-41.80x) | 0.1759 (-0.183) | 0.0754 (-10.40x) | P/F/F/F/F | 155.3 | - |
| L0 | `builtin_decimate` | 2954/264 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 196.9 | unbaked(over) |
| L0 | `builtin_decimate_vis` | 2865/264 **OVER** | FAIL c0_nonmanifold,c0_same_direction | 0.9570 (-2.83x) | 0.0950 (-25.70x) | 0.3636 (+0.005) | 0.0481 (-4.94x) | F/F/F/P/F | 287.3 | dedup-1 |
| L0 | `builtin_work` | 6006/264 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 728.2 | unbaked(over) |
| L0 | `game_clean_noseal_decimate` | 50485/264 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 269.8 | unbaked(over) |
| L0 | `game_clean_remesh_decimate` | 14660/264 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 521.0 | unbaked(over) |
| L0 | `game_clean_vis_qem_vis` | 17200/264 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 802.9 | unbaked(over) |
| L0 | `game_qem_balanced` | 1195/264 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 172.2 | unbaked(over) |
| L0 | `game_qem_cad_strict` | 45515/264 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 256.8 | unbaked(over) |
| L0 | `game_qem_hard` | 24530/264 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 170.4 | unbaked(over) |
| L0 | `game_qem_hard_nostall` | 1471/264 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 121.8 | unbaked(over) |
| L0 | `game_qem_open_boundary` | 1043/264 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 165.8 | unbaked(over) |
| L0 | `game_qem_scan` | 21060/264 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 153.4 | unbaked(over) |
| L0 | `game_qem_smooth` | 16104/264 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 136.0 | unbaked(over) |
| L0 | `game_qem_thin_open` | 19152/264 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 118.2 | unbaked(over) |
| L0 | `game_qem_zero_crease` | 1090/264 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 169.6 | unbaked(over) |
| L0 | `game_vis_drop_balanced` | 3206/264 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 204.1 | unbaked(over) |
| L0 | `game_vis_drop_decimate` | 6686/264 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 201.0 | unbaked(over) |
| L0 | `game_vis_drop_qem_vis` | 5826/264 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 324.8 | unbaked(over) |
| L0 | `game_vis_drop_smooth` | 5855/264 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 224.1 | unbaked(over) |
| L0 | `game_vis_qem_balanced` | 1216/264 **OVER** | FAIL d_backface | 0.8810 (-10.43x) | 0.1064 (-37.10x) | 0.2754 (-0.084) | 0.0726 (-9.84x) | F/F/F/F/F | 224.7 | dedup-1 |
| L0 | `game_vis_qem_mild` | 1296/264 **OVER** | ok | 0.9559 (-2.94x) | 0.1027 (-33.40x) | 0.3096 (-0.049) | 0.0500 (-5.32x) | F/F/F/F/F | 358.0 | dedup-1 |
| L1 | **ref_vc (VC_v020)** | 188/188 | ok | 0.9814 (ref) | 0.0707 (ref) | 0.3062 (ref) | 0.0280 (ref) | REF | - | game ref |
| L1 | *M6 best (`quad_a`)* | 188/188 | ok | 0.9597 (-2.17x) | 0.0942 (-23.50x) | 0.0314 (-0.275) | 0.0349 (-1.38x) | P/F/F/F/F | - | M6 stored |
| L1 | `route_k3` | -/188 | - | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 923.8 | no_candidate_passed; unbaked(over) |
| L1 | `route_k3_main` | -/188 | - | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 1273.0 | no_candidate_passed; unbaked(over) |
| L1 | `route_k3_main_bf` | 186/188 | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.8970 (-8.44x) | 0.1146 (-43.90x) | 0.2091 (-0.097) | 0.0704 (-8.48x) | P/F/F/F/F | 1273.0 | pick=recipe:recipes/game/multipart_coverage.json |
| L1 | `builtin_game_multipart` | 188/188 | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.8839 (-9.75x) | 0.1097 (-39.00x) | 0.1587 (-0.147) | 0.0771 (-9.82x) | P/F/F/F/F | 181.6 | - |
| L1 | `builtin_decimate` | 2954/188 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 187.6 | unbaked(over) |
| L1 | `builtin_decimate_vis` | 2865/188 **OVER** | FAIL c0_nonmanifold,c0_same_direction | 0.9570 (-2.44x) | 0.0950 (-24.30x) | 0.3636 (+0.057) | 0.0476 (-3.92x) | F/F/F/P/F | 360.5 | dedup-1 |
| L1 | `builtin_work` | 6303/188 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 732.1 | unbaked(over) |
| L1 | `game_clean_noseal_decimate` | 50485/188 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 171.1 | unbaked(over) |
| L1 | `game_clean_remesh_decimate` | 14660/188 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 493.3 | unbaked(over) |
| L1 | `game_clean_vis_qem_vis` | 17200/188 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 725.8 | unbaked(over) |
| L1 | `game_qem_balanced` | 1195/188 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 171.4 | unbaked(over) |
| L1 | `game_qem_cad_strict` | 45515/188 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 144.4 | unbaked(over) |
| L1 | `game_qem_hard` | 24530/188 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 146.9 | unbaked(over) |
| L1 | `game_qem_hard_nostall` | 1471/188 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 131.5 | unbaked(over) |
| L1 | `game_qem_open_boundary` | 1043/188 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 164.1 | unbaked(over) |
| L1 | `game_qem_scan` | 21060/188 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 160.1 | unbaked(over) |
| L1 | `game_qem_smooth` | 16104/188 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 126.5 | unbaked(over) |
| L1 | `game_qem_thin_open` | 19152/188 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 123.6 | unbaked(over) |
| L1 | `game_qem_zero_crease` | 1090/188 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 157.9 | unbaked(over) |
| L1 | `game_vis_drop_balanced` | 3206/188 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 203.9 | unbaked(over) |
| L1 | `game_vis_drop_decimate` | 6686/188 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 178.0 | unbaked(over) |
| L1 | `game_vis_drop_qem_vis` | 5826/188 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 330.9 | unbaked(over) |
| L1 | `game_vis_drop_smooth` | 5855/188 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 222.0 | unbaked(over) |
| L1 | `game_vis_qem_balanced` | 1216/188 **OVER** | FAIL d_backface | 0.8810 (-10.04x) | 0.1064 (-35.70x) | 0.2754 (-0.031) | 0.0722 (-8.84x) | F/F/F/F/F | 245.6 | dedup-1 |
| L1 | `game_vis_qem_mild` | 1296/188 **OVER** | ok | 0.9559 (-2.55x) | 0.1027 (-32.00x) | 0.3096 (+0.003) | 0.0496 (-4.32x) | F/F/F/P/F | 289.9 | dedup-1 |
| L2 | **ref_vc (VC_v020)** | 96/96 | ok | 0.9773 (ref) | 0.0757 (ref) | 0.1204 (ref) | 0.0362 (ref) | REF | - | game ref |
| L2 | *M6 best (`quad_a`)* | 90/96 | ok | 0.9681 (-0.92x) | 0.0852 (-9.50x) | 0.0871 (-0.033) | 0.0414 (-1.04x) | P/P/F/F/F | - | M6 stored |
| L2 | `route_k3` | -/96 | - | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 1006.0 | no_candidate_passed; unbaked(over) |
| L2 | `route_k3_main` | -/96 | - | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 1409.3 | no_candidate_passed; unbaked(over) |
| L2 | `route_k3_main_bf` | 96/96 | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.8865 (-9.08x) | 0.1166 (-40.90x) | 0.1303 (+0.010) | 0.0746 (-7.68x) | P/F/F/P/F | 1409.3 | pick=recipe:recipes/game/multipart_coverage.json |
| L2 | `builtin_game_multipart` | 94/96 | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.8597 (-11.76x) | 0.1099 (-34.20x) | 0.0820 (-0.038) | 0.0913 (-11.02x) | P/F/F/F/F | 189.8 | - |
| L2 | `builtin_decimate` | 2954/96 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 159.0 | unbaked(over) |
| L2 | `builtin_decimate_vis` | 2865/96 **OVER** | FAIL c0_nonmanifold,c0_same_direction | 0.9570 (-2.03x) | 0.0950 (-19.30x) | 0.3636 (+0.243) | 0.0472 (-2.20x) | F/F/F/P/F | 268.2 | dedup-1 |
| L2 | `builtin_work` | 6452/96 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 645.5 | unbaked(over) |
| L2 | `game_clean_noseal_decimate` | 50485/96 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 206.2 | unbaked(over) |
| L2 | `game_clean_remesh_decimate` | 14660/96 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 519.4 | unbaked(over) |
| L2 | `game_clean_vis_qem_vis` | 17200/96 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 673.8 | unbaked(over) |
| L2 | `game_qem_balanced` | 1195/96 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 282.2 | unbaked(over) |
| L2 | `game_qem_cad_strict` | 45515/96 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 153.4 | unbaked(over) |
| L2 | `game_qem_hard` | 24530/96 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 126.4 | unbaked(over) |
| L2 | `game_qem_hard_nostall` | 1471/96 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 164.5 | unbaked(over) |
| L2 | `game_qem_open_boundary` | 1043/96 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 141.7 | unbaked(over) |
| L2 | `game_qem_scan` | 21060/96 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 159.4 | unbaked(over) |
| L2 | `game_qem_smooth` | 16104/96 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 128.0 | unbaked(over) |
| L2 | `game_qem_thin_open` | 19152/96 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 153.3 | unbaked(over) |
| L2 | `game_qem_zero_crease` | 1090/96 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 155.3 | unbaked(over) |
| L2 | `game_vis_drop_balanced` | 3206/96 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 204.4 | unbaked(over) |
| L2 | `game_vis_drop_decimate` | 6686/96 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 193.7 | unbaked(over) |
| L2 | `game_vis_drop_qem_vis` | 5826/96 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 287.3 | unbaked(over) |
| L2 | `game_vis_drop_smooth` | 5855/96 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 229.2 | unbaked(over) |
| L2 | `game_vis_qem_balanced` | 1216/96 **OVER** | FAIL d_backface | 0.8810 (-9.63x) | 0.1064 (-30.70x) | 0.2754 (+0.155) | 0.0719 (-7.14x) | F/F/F/P/F | 324.8 | dedup-1 |
| L2 | `game_vis_qem_mild` | 1296/96 **OVER** | ok | 0.9559 (-2.14x) | 0.1027 (-27.00x) | 0.3096 (+0.189) | 0.0494 (-2.64x) | F/F/F/P/F | 296.6 | dedup-1 |

### 6.3 `cooler_box` (class: moulded; budgets: 598/390/180; ref: VC_v020; sheet: `out/m7_v01/sheets/cooler_m7_v01.jpg`)

| LOD | arm | tris / budget | game gate | S1 IoU (m) | Raking MAD (m) | Crease F1 (d) | Colour MAD post-bake (m) | B/I/R/F/C | wall s | note |
|---:|---|---|---|---|---|---|---|---|---:|---|
| L0 | **ref_vc (VC_v020)** | 598/598 | ok | 0.9920 (ref) | 0.0588 (ref) | 0.3258 (ref) | 0.0250 (ref) | REF | - | game ref |
| L0 | *M6 best (`quad_a`)* | 598/598 | ok | 0.9802 (-1.18x) | 0.0844 (-25.60x) | 0.0714 (-0.254) | 0.0360 (-2.20x) | P/F/F/F/F | - | M6 stored |
| L0 | `route_k3` | 598/598 | ok | 0.9872 (-0.48x) | 0.0637 (-4.90x) | 0.4288 (+0.103) | 0.0280 (-0.60x) | P/P/F/P/F | 651.5 | pick=recipe:recipes/game/qem_balanced.json |
| L0 | `route_k3_main` | 597/598 | ok | 0.9719 (-2.01x) | 0.0800 (-21.20x) | 0.3891 (+0.063) | 0.0402 (-3.04x) | P/F/F/P/F | 498.5 | pick=recipe:recipes/game/multipart_coverage.json |
| L0 | `builtin_game_multipart` | 598/598 | ok | 0.9433 (-4.87x) | 0.1125 (-53.70x) | 0.3811 (+0.055) | 0.1667 (-28.34x) | P/F/F/P/F | 131.7 | - |
| L0 | `protect_feat_cli` | 1418/598 **OVER** | ok | 0.9592 (-3.28x) | 0.0973 (-38.50x) | 0.4012 (+0.075) | 0.0955 (-14.10x) | F/F/F/P/F | 46.4 | - |
| L0 | `protect_feat_qem85` | 973/598 **OVER** | ok | 0.8415 (-15.05x) | 0.1285 (-69.70x) | 0.3646 (+0.039) | 0.1680 (-28.60x) | F/F/F/P/F | 43.1 | - |
| L0 | `quad_flow` | 598/598 | ok | 0.9785 (-1.35x) | 0.0828 (-24.00x) | 0.0534 (-0.272) | 0.0374 (-2.48x) | P/F/F/F/F | 55.4 | q=1.000 |
| L0 | `builtin_decimate` | 865/598 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 56.2 | unbaked(over) |
| L0 | `builtin_decimate_vis` | 742/598 **OVER** | ok | 0.9433 (-4.87x) | 0.1127 (-53.90x) | 0.3756 (+0.050) | 0.1662 (-28.24x) | F/F/F/P/F | 90.5 | - |
| L0 | `builtin_work` | 585/598 | FAIL c0_nonmanifold,c0_same_direction | 0.9388 (-5.32x) | 0.0907 (-31.90x) | 0.2826 (-0.043) | 0.2008 (-35.16x) | P/F/F/F/F | 222.3 | - |
| L0 | `game_clean_noseal_decimate` | 2855/598 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 77.2 | unbaked(over) |
| L0 | `game_clean_remesh_decimate` | 4326/598 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 116.1 | unbaked(over) |
| L0 | `game_clean_vis_qem_vis` | 2466/598 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 165.7 | unbaked(over) |
| L0 | `game_qem_balanced` | 598/598 | ok | 0.9872 (-0.48x) | 0.0637 (-4.90x) | 0.4288 (+0.103) | 0.0280 (-0.60x) | P/P/F/P/F | 104.1 | - |
| L0 | `game_qem_cad_strict` | 7394/598 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 64.5 | unbaked(over) |
| L0 | `game_qem_hard` | 4074/598 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 65.8 | unbaked(over) |
| L0 | `game_qem_hard_nostall` | 598/598 | ok | 0.9836 (-0.84x) | 0.0677 (-8.90x) | 0.4159 (+0.090) | 0.0327 (-1.54x) | P/P/F/P/F | 58.4 | - |
| L0 | `game_qem_open_boundary` | 597/598 | ok | 0.9903 (-0.17x) | 0.0546 (+4.20x) | 0.4339 (+0.108) | 0.0253 (-0.06x) | P/P/P/P/F | 59.6 | - |
| L0 | `game_qem_scan` | 2539/598 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 82.4 | unbaked(over) |
| L0 | `game_qem_smooth` | 1787/598 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 70.2 | unbaked(over) |
| L0 | `game_qem_thin_open` | 2631/598 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 77.7 | unbaked(over) |
| L0 | `game_qem_zero_crease` | 598/598 | ok | 0.9879 (-0.41x) | 0.0592 (-0.40x) | 0.4495 (+0.124) | 0.0263 (-0.26x) | P/P/P/P/F | 60.1 | - |
| L0 | `game_vis_drop_balanced` | 953/598 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 114.4 | unbaked(over) |
| L0 | `game_vis_drop_decimate` | 2331/598 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 104.1 | unbaked(over) |
| L0 | `game_vis_drop_qem_vis` | 2435/598 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 163.2 | unbaked(over) |
| L0 | `game_vis_drop_smooth` | 1998/598 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 111.0 | unbaked(over) |
| L0 | `game_vis_qem_balanced` | 597/598 | ok | 0.9890 (-0.30x) | 0.0600 (-1.20x) | 0.4495 (+0.124) | 0.0262 (-0.24x) | P/P/F/P/F | 140.1 | - |
| L0 | `game_vis_qem_mild` | 597/598 | ok | 0.9869 (-0.51x) | 0.0642 (-5.40x) | 0.4620 (+0.136) | 0.0286 (-0.72x) | P/P/F/P/F | 97.3 | - |
| L0 | `game_vis_qem_strong` | 2675/598 **OVER** | ok | 0.9724 (-1.96x) | 0.0729 (-14.10x) | 0.4497 (+0.124) | 0.0403 (-3.06x) | F/F/F/P/F | 104.3 | - |
| L0 | `game_voxel_hi_decimate` | 598/598 | ok | 0.9916 (-0.04x) | 0.0506 (+8.20x) | 0.5409 (+0.215) | 0.0228 (+0.44x) | P/P/P/P/P | 26.4 | - |
| L0 | `game_voxel_nostall_decimate` | 598/598 | ok | 0.9934 (+0.14x) | 0.0507 (+8.10x) | 0.3318 (+0.006) | 0.0222 (+0.56x) | P/P/P/P/P | 13.8 | - |
| L0 | `game_voxel_proxy` | 597/598 | ok | 0.9895 (-0.25x) | 0.0586 (+0.20x) | 0.2445 (-0.081) | 0.0285 (-0.70x) | P/P/P/F/F | 30.4 | - |
| L0 | `game_voxel_sharp_decimate` | 598/598 | ok | 0.9848 (-0.72x) | 0.0621 (-3.30x) | 0.3577 (+0.032) | 0.0297 (-0.94x) | P/P/F/P/F | 25.0 | - |
| L0 | `game_voxel_smooth_decimate` | 598/598 | ok | 0.9922 (+0.02x) | 0.0536 (+5.20x) | 0.3424 (+0.017) | 0.0232 (+0.36x) | P/P/P/P/P | 25.3 | - |
| L0 | `game_work_tuned` | 1968/598 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 82.4 | unbaked(over) |
| L0 | `vc_ours` | 598/598 | ok | 0.9829 (-0.91x) | 0.0658 (-7.00x) | 0.3385 (+0.013) | 0.0307 (-1.14x) | P/P/F/P/F | 22.9 | - |
| L1 | **ref_vc (VC_v020)** | 390/390 | ok | 0.9889 (ref) | 0.0634 (ref) | 0.2289 (ref) | 0.0302 (ref) | REF | - | game ref |
| L1 | *M6 best (`quad_a`)* | 384/390 | ok | 0.9793 (-0.96x) | 0.0807 (-17.30x) | 0.0686 (-0.160) | 0.0354 (-1.04x) | P/P/F/F/F | - | M6 stored |
| L1 | `route_k3` | -/390 | - | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 901.7 | no_candidate_passed; unbaked(over) |
| L1 | `route_k3_main` | 390/390 | ok | 0.9831 (-0.58x) | 0.0660 (-2.60x) | 0.4687 (+0.240) | 0.0336 (-0.68x) | P/P/F/P/F | 770.4 | pick=recipe:recipes/game/voxel_hi_decimate.json |
| L1 | `builtin_game_multipart` | 390/390 | FAIL d_backface | 0.9385 (-5.04x) | 0.1198 (-56.40x) | 0.2502 (+0.021) | 0.1791 (-29.78x) | P/F/F/P/F | 99.1 | - |
| L1 | `protect_feat_cli` | 1410/390 **OVER** | ok | 0.9537 (-3.52x) | 0.1031 (-39.70x) | 0.3983 (+0.169) | 0.1222 (-18.40x) | F/F/F/P/F | 58.4 | - |
| L1 | `protect_feat_qem85` | 973/390 **OVER** | ok | 0.8324 (-15.65x) | 0.1366 (-73.20x) | 0.3706 (+0.142) | 0.1740 (-28.76x) | F/F/F/P/F | 50.9 | - |
| L1 | `quad_flow` | 354/390 | ok | 0.9694 (-1.95x) | 0.0857 (-22.30x) | 0.0257 (-0.203) | 0.0494 (-3.84x) | P/F/F/F/F | 55.9 | q=1.000 |
| L1 | `builtin_decimate` | 865/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 56.4 | unbaked(over) |
| L1 | `builtin_decimate_vis` | 742/390 **OVER** | ok | 0.9433 (-4.56x) | 0.1127 (-49.30x) | 0.3756 (+0.147) | 0.1656 (-27.08x) | F/F/F/P/F | 86.1 | - |
| L1 | `builtin_work` | 601/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 236.0 | unbaked(over) |
| L1 | `game_clean_noseal_decimate` | 2855/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 85.9 | unbaked(over) |
| L1 | `game_clean_remesh_decimate` | 4326/390 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 113.4 | unbaked(over) |
| L1 | `game_clean_vis_qem_vis` | 2466/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 182.9 | unbaked(over) |
| L1 | `game_qem_balanced` | 426/390 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 93.5 | unbaked(over) |
| L1 | `game_qem_cad_strict` | 7394/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 57.0 | unbaked(over) |
| L1 | `game_qem_hard` | 4074/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 63.8 | unbaked(over) |
| L1 | `game_qem_hard_nostall` | 464/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 56.0 | unbaked(over) |
| L1 | `game_qem_open_boundary` | 389/390 | FAIL d_backface | 0.9413 (-4.76x) | 0.1120 (-48.60x) | 0.2755 (+0.047) | 0.1343 (-20.82x) | P/F/F/P/F | 55.6 | - |
| L1 | `game_qem_scan` | 2539/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 88.8 | unbaked(over) |
| L1 | `game_qem_smooth` | 1787/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 67.8 | unbaked(over) |
| L1 | `game_qem_thin_open` | 2631/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 71.2 | unbaked(over) |
| L1 | `game_qem_zero_crease` | 398/390 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 86.2 | unbaked(over) |
| L1 | `game_vis_drop_balanced` | 953/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 117.2 | unbaked(over) |
| L1 | `game_vis_drop_decimate` | 2331/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 121.3 | unbaked(over) |
| L1 | `game_vis_drop_qem_vis` | 2435/390 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 164.1 | unbaked(over) |
| L1 | `game_vis_drop_smooth` | 1998/390 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 116.3 | unbaked(over) |
| L1 | `game_vis_qem_balanced` | 409/390 **OVER** | ok | 0.9438 (-4.51x) | 0.1139 (-50.50x) | 0.2439 (+0.015) | 0.1223 (-18.42x) | F/F/F/P/F | 145.3 | - |
| L1 | `game_vis_qem_mild` | 449/390 **OVER** | FAIL d_backface | 0.9017 (-8.72x) | 0.1273 (-63.90x) | 0.2848 (+0.056) | 0.1553 (-25.02x) | F/F/F/P/F | 101.9 | - |
| L1 | `game_vis_qem_strong` | 2675/390 **OVER** | ok | 0.9724 (-1.65x) | 0.0729 (-9.50x) | 0.4497 (+0.221) | 0.0402 (-2.00x) | F/F/F/P/F | 107.8 | - |
| L1 | `game_voxel_hi_decimate` | 390/390 | ok | 0.9831 (-0.58x) | 0.0660 (-2.60x) | 0.4687 (+0.240) | 0.0336 (-0.68x) | P/P/F/P/F | 19.4 | - |
| L1 | `game_voxel_nostall_decimate` | 390/390 | ok | 0.9909 (+0.20x) | 0.0576 (+5.80x) | 0.3074 (+0.079) | 0.0257 (+0.90x) | P/P/P/P/P | 22.7 | - |
| L1 | `game_voxel_proxy` | 389/390 | ok | 0.9877 (-0.12x) | 0.0603 (+3.10x) | 0.1966 (-0.032) | 0.0304 (-0.04x) | P/P/P/F/F | 33.0 | - |
| L1 | `game_voxel_sharp_decimate` | 390/390 | ok | 0.9756 (-1.33x) | 0.0747 (-11.30x) | 0.2554 (+0.026) | 0.0449 (-2.94x) | P/F/F/P/F | 24.4 | - |
| L1 | `game_voxel_smooth_decimate` | 390/390 | ok | 0.9886 (-0.03x) | 0.0606 (+2.80x) | 0.2990 (+0.070) | 0.0265 (+0.74x) | P/P/P/P/P | 16.1 | - |
| L1 | `game_work_tuned` | 2192/390 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 80.5 | unbaked(over) |
| L1 | `vc_ours` | 390/390 | ok | 0.9767 (-1.22x) | 0.0697 (-6.30x) | 0.3043 (+0.075) | 0.0349 (-0.94x) | P/F/F/P/F | 23.6 | - |
| L2 | **ref_vc (VC_v020)** | 180/180 | FAIL d_backface | 0.9783 (ref) | 0.0723 (ref) | 0.0607 (ref) | 0.0435 (ref) | REF | - | game ref |
| L2 | *M6 best (`quad_a`)* | 172/180 | ok | 0.9717 (-0.66x) | 0.0811 (-8.80x) | 0.0529 (-0.008) | 0.0429 (+0.12x) | P/P/F/F/P | - | M6 stored |
| L2 | `route_k3` | -/180 | - | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 910.0 | no_candidate_passed; unbaked(over) |
| L2 | `route_k3_main` | -/180 | - | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 903.8 | no_candidate_passed; unbaked(over) |
| L2 | `route_k3_main_bf` | 179/180 | FAIL c0_nonmanifold,c0_same_direction | 0.7442 (-23.41x) | 0.1586 (-86.30x) | 0.2400 (+0.179) | 0.3931 (-69.92x) | P/F/F/P/F | 903.8 | pick=recipe:recipes/game/multipart_coverage.json |
| L2 | `builtin_game_multipart` | 179/180 | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.6829 (-29.54x) | 0.1671 (-94.80x) | 0.1925 (+0.132) | 0.3073 (-52.76x) | P/F/F/P/F | 77.0 | - |
| L2 | `protect_feat_cli` | 1388/180 **OVER** | ok | 0.9529 (-2.54x) | 0.0946 (-22.30x) | 0.3759 (+0.315) | 0.0770 (-6.70x) | F/F/F/P/F | 59.7 | - |
| L2 | `protect_feat_qem85` | 971/180 **OVER** | ok | 0.8416 (-13.67x) | 0.1263 (-54.00x) | 0.3503 (+0.290) | 0.1642 (-24.14x) | F/F/F/P/F | 53.0 | - |
| L2 | `quad_flow` | 158/180 | ok | 0.9608 (-1.75x) | 0.0956 (-23.30x) | 0.0137 (-0.047) | 0.0552 (-2.34x) | P/F/F/F/F | 53.3 | q=1.000 |
| L2 | `builtin_decimate` | 865/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 65.1 | unbaked(over) |
| L2 | `builtin_decimate_vis` | 742/180 **OVER** | ok | 0.9433 (-3.50x) | 0.1127 (-40.40x) | 0.3756 (+0.315) | 0.1653 (-24.36x) | F/F/F/P/F | 79.4 | - |
| L2 | `builtin_work` | 623/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 248.0 | unbaked(over) |
| L2 | `game_clean_noseal_decimate` | 2855/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 93.8 | unbaked(over) |
| L2 | `game_clean_remesh_decimate` | 4326/180 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 126.2 | unbaked(over) |
| L2 | `game_clean_vis_qem_vis` | 2466/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 179.2 | unbaked(over) |
| L2 | `game_qem_balanced` | 426/180 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 80.3 | unbaked(over) |
| L2 | `game_qem_cad_strict` | 7394/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 71.5 | unbaked(over) |
| L2 | `game_qem_hard` | 4074/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 66.0 | unbaked(over) |
| L2 | `game_qem_hard_nostall` | 464/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 59.3 | unbaked(over) |
| L2 | `game_qem_open_boundary` | 385/180 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 57.7 | unbaked(over) |
| L2 | `game_qem_scan` | 2539/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 73.8 | unbaked(over) |
| L2 | `game_qem_smooth` | 1787/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 69.6 | unbaked(over) |
| L2 | `game_qem_thin_open` | 2631/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 61.2 | unbaked(over) |
| L2 | `game_qem_zero_crease` | 398/180 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 85.7 | unbaked(over) |
| L2 | `game_vis_drop_balanced` | 953/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 98.0 | unbaked(over) |
| L2 | `game_vis_drop_decimate` | 2331/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 118.7 | unbaked(over) |
| L2 | `game_vis_drop_qem_vis` | 2435/180 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 131.9 | unbaked(over) |
| L2 | `game_vis_drop_smooth` | 1998/180 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 116.0 | unbaked(over) |
| L2 | `game_vis_qem_balanced` | 409/180 **OVER** | ok | 0.9438 (-3.45x) | 0.1139 (-41.60x) | 0.2439 (+0.183) | 0.1216 (-15.62x) | F/F/F/P/F | 107.8 | - |
| L2 | `game_vis_qem_mild` | 449/180 **OVER** | FAIL d_backface | 0.9017 (-7.66x) | 0.1273 (-55.00x) | 0.2848 (+0.224) | 0.1542 (-22.14x) | F/F/F/P/F | 102.7 | - |
| L2 | `game_vis_qem_strong` | 2675/180 **OVER** | ok | 0.9724 (-0.59x) | 0.0729 (-0.60x) | 0.4497 (+0.389) | 0.0405 (+0.60x) | F/P/P/P/P | 117.9 | - |
| L2 | `game_voxel_hi_decimate` | 242/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 25.1 | unbaked(over) |
| L2 | `game_voxel_nostall_decimate` | 180/180 | ok | 0.9771 (-0.12x) | 0.0686 (+3.70x) | 0.1574 (+0.097) | 0.0372 (+1.26x) | P/P/P/P/P | 30.1 | - |
| L2 | `game_voxel_proxy` | 179/180 | ok | 0.9838 (+0.55x) | 0.0666 (+5.70x) | 0.0994 (+0.039) | 0.0360 (+1.50x) | P/P/P/P/P | 34.1 | - |
| L2 | `game_voxel_sharp_decimate` | 180/180 | ok | 0.9220 (-5.63x) | 0.0977 (-25.40x) | 0.1002 (+0.040) | 0.1151 (-14.32x) | P/F/F/P/F | 26.4 | - |
| L2 | `game_voxel_smooth_decimate` | 180/180 | ok | 0.9777 (-0.06x) | 0.0712 (+1.10x) | 0.1315 (+0.071) | 0.0373 (+1.24x) | P/P/P/P/P | 15.9 | - |
| L2 | `game_work_tuned` | 2272/180 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 149.7 | unbaked(over) |
| L2 | `vc_ours` | 180/180 | ok | 0.9640 (-1.43x) | 0.0826 (-10.30x) | 0.1626 (+0.102) | 0.0657 (-4.44x) | P/F/F/P/F | 26.7 | - |

### 6.4 `wpn_boat_shotgun_pump` (class: weapon; budgets: 3200/1600/500; ref: VC_ladder (0.5%/0.5%/1%); sheet: `out/m7_v01/sheets/shotgun_m7_v01.jpg`)

| LOD | arm | tris / budget | game gate | S1 IoU (m) | Raking MAD (m) | Crease F1 (d) | Colour MAD post-bake (m) | B/I/R/F/C | wall s | note |
|---:|---|---|---|---|---|---|---|---|---:|---|
| L0 | **ref_vc (VC_ladder (0.5%/0.5%/1%))** | 3200/3200 | ok | 0.9943 (ref) | 0.0376 (ref) | 0.6797 (ref) | 0.0089 (ref) | REF | - | game ref |
| L0 | *M6 best (`tri_qem`)* | 3200/3200 | ok | 0.9904 (-0.39x) | 0.0458 (-8.20x) | 0.6897 (+0.010) | 0.0103 (-0.28x) | P/P/F/P/F | - | M6 stored |
| L0 | `route_k3` | 3200/3200 | ok | 0.9947 (+0.04x) | 0.0380 (-0.40x) | 0.6683 (-0.011) | 0.0081 (+0.16x) | P/P/P/F/P | 54.4 | pick=recipe:recipes/game/vis_qem_mild.json |
| L0 | `route_k5` | 3200/3200 | ok | 0.9947 (+0.04x) | 0.0380 (-0.40x) | 0.6683 (-0.011) | 0.0081 (+0.16x) | P/P/P/F/P | 79.8 | pick=recipe:recipes/game/vis_qem_mild.json |
| L0 | `route_k3_main` | 3200/3200 | ok | 0.9947 (+0.04x) | 0.0380 (-0.40x) | 0.6683 (-0.011) | 0.0081 (+0.16x) | P/P/P/F/P | 64.6 | pick=recipe:recipes/game/vis_qem_mild.json |
| L0 | `builtin_game_multipart` | 3200/3200 | ok | 0.9916 (-0.27x) | 0.0444 (-6.80x) | 0.6889 (+0.009) | 0.0098 (-0.18x) | P/P/F/P/F | 11.7 | - |
| L0 | `protect_feat_cli` | 3200/3200 | ok | 0.9843 (-1.00x) | 0.0550 (-17.40x) | 0.6786 (-0.001) | 0.0139 (-1.00x) | P/P/F/F/F | 6.1 | - |
| L0 | `protect_feat_qem85` | 3200/3200 | ok | 0.9910 (-0.33x) | 0.0449 (-7.30x) | 0.6916 (+0.012) | 0.0100 (-0.22x) | P/P/F/P/F | 5.6 | - |
| L0 | `quad_flow` | 3174/3200 | FAIL d_backface | 0.9577 (-3.66x) | 0.0979 (-60.30x) | 0.4904 (-0.189) | 0.0248 (-3.18x) | P/F/F/F/F | 72.5 | q=0.999 |
| L0 | `builtin_decimate` | 3200/3200 | ok | 0.9904 (-0.39x) | 0.0458 (-8.20x) | 0.6897 (+0.010) | 0.0103 (-0.28x) | P/P/F/P/F | 8.1 | - |
| L0 | `builtin_decimate_vis` | 3200/3200 | ok | 0.9916 (-0.27x) | 0.0444 (-6.80x) | 0.6889 (+0.009) | 0.0098 (-0.18x) | P/P/F/P/F | 8.2 | - |
| L0 | `builtin_work` | 3190/3200 | ok | 0.9889 (-0.54x) | 0.0421 (-4.50x) | 0.6796 (-0.000) | 0.0121 (-0.64x) | P/P/F/F/F | 8.1 | - |
| L0 | `game_clean_noseal_decimate` | 3199/3200 | ok | 0.9874 (-0.69x) | 0.0494 (-11.80x) | 0.6326 (-0.047) | 0.0118 (-0.58x) | P/P/F/F/F | 8.4 | - |
| L0 | `game_clean_remesh_decimate` | 3200/3200 | FAIL c0_nonmanifold,c0_same_direction | 0.8689 (-12.54x) | 0.1156 (-78.00x) | 0.6378 (-0.042) | 0.0515 (-8.52x) | P/F/F/F/F | 20.6 | - |
| L0 | `game_clean_vis_qem_vis` | 3200/3200 | ok | 0.9919 (-0.24x) | 0.0432 (-5.60x) | 0.6539 (-0.026) | 0.0095 (-0.12x) | P/P/F/F/F | 35.9 | - |
| L0 | `game_qem_balanced` | 3200/3200 | ok | 0.9939 (-0.04x) | 0.0397 (-2.10x) | 0.6716 (-0.008) | 0.0085 (+0.08x) | P/P/F/F/P | 12.6 | - |
| L0 | `game_qem_cad_strict` | 3200/3200 | ok | 0.9574 (-3.69x) | 0.0795 (-41.90x) | 0.5582 (-0.121) | 0.0270 (-3.62x) | P/F/F/F/F | 11.7 | - |
| L0 | `game_qem_hard` | 3200/3200 | ok | 0.9858 (-0.85x) | 0.0513 (-13.70x) | 0.6184 (-0.061) | 0.0127 (-0.76x) | P/P/F/F/F | 5.7 | - |
| L0 | `game_qem_hard_nostall` | 3200/3200 | ok | 0.9917 (-0.26x) | 0.0434 (-5.80x) | 0.6984 (+0.019) | 0.0095 (-0.12x) | P/P/F/P/F | 4.9 | - |
| L0 | `game_qem_open_boundary` | 3200/3200 | ok | 0.9947 (+0.04x) | 0.0378 (-0.20x) | 0.6727 (-0.007) | 0.0081 (+0.16x) | P/P/P/F/P | 5.8 | - |
| L0 | `game_qem_scan` | 3200/3200 | ok | 0.9891 (-0.52x) | 0.0472 (-9.60x) | 0.6239 (-0.056) | 0.0113 (-0.48x) | P/P/F/F/F | 6.4 | - |
| L0 | `game_qem_smooth` | 3200/3200 | ok | 0.9937 (-0.06x) | 0.0398 (-2.20x) | 0.6909 (+0.011) | 0.0085 (+0.08x) | P/P/F/P/P | 5.4 | - |
| L0 | `game_qem_thin_open` | 3200/3200 | ok | 0.9917 (-0.26x) | 0.0430 (-5.40x) | 0.6554 (-0.024) | 0.0095 (-0.12x) | P/P/F/F/F | 5.4 | - |
| L0 | `game_qem_zero_crease` | 3200/3200 | ok | 0.9942 (-0.01x) | 0.0386 (-1.00x) | 0.6686 (-0.011) | 0.0084 (+0.10x) | P/P/P/F/P | 3.9 | - |
| L0 | `game_vis_drop_balanced` | 3199/3200 | ok | 0.9945 (+0.02x) | 0.0384 (-0.80x) | 0.6921 (+0.012) | 0.0083 (+0.12x) | P/P/P/P/P | 17.7 | - |
| L0 | `game_vis_drop_decimate` | 3199/3200 | ok | 0.9922 (-0.21x) | 0.0425 (-4.90x) | 0.6634 (-0.016) | 0.0094 (-0.10x) | P/P/F/F/F | 15.3 | - |
| L0 | `game_vis_drop_qem_vis` | 3199/3200 | ok | 0.9937 (-0.06x) | 0.0398 (-2.20x) | 0.6969 (+0.017) | 0.0086 (+0.06x) | P/P/F/P/P | 17.1 | - |
| L0 | `game_vis_drop_smooth` | 3199/3200 | FAIL c0_nonmanifold,c0_same_direction | 0.9943 (+0.00x) | 0.0391 (-1.50x) | 0.6897 (+0.010) | 0.0085 (+0.08x) | P/P/F/P/P | 10.6 | - |
| L0 | `game_vis_qem_balanced` | 3200/3200 | ok | 0.9949 (+0.06x) | 0.0375 (+0.10x) | 0.6923 (+0.013) | 0.0080 (+0.18x) | P/P/P/P/P | 8.5 | - |
| L0 | `game_vis_qem_mild` | 3200/3200 | ok | 0.9947 (+0.04x) | 0.0380 (-0.40x) | 0.6683 (-0.011) | 0.0081 (+0.16x) | P/P/P/F/P | 9.0 | - |
| L0 | `game_vis_qem_strong` | 3200/3200 | ok | 0.9923 (-0.20x) | 0.0428 (-5.20x) | 0.6652 (-0.015) | 0.0094 (-0.10x) | P/P/F/F/F | 8.6 | - |
| L0 | `game_voxel_hi_decimate` | 3200/3200 | ok | 0.9939 (-0.04x) | 0.0395 (-1.90x) | 0.6677 (-0.012) | 0.0091 (-0.04x) | P/P/F/F/F | 2.4 | - |
| L0 | `game_voxel_nostall_decimate` | 3200/3200 | ok | 0.9896 (-0.47x) | 0.0447 (-7.10x) | 0.6170 (-0.063) | 0.0112 (-0.46x) | P/P/F/F/F | 2.4 | - |
| L0 | `game_voxel_proxy` | 3200/3200 | ok | 0.9689 (-2.54x) | 0.0518 (-14.20x) | 0.4989 (-0.181) | 0.0210 (-2.42x) | P/F/F/F/F | 1.9 | - |
| L0 | `game_voxel_sharp_decimate` | 3200/3200 | ok | 0.9890 (-0.53x) | 0.0460 (-8.40x) | 0.6091 (-0.071) | 0.0118 (-0.58x) | P/P/F/F/F | 2.4 | - |
| L0 | `game_voxel_smooth_decimate` | 3200/3200 | ok | 0.9897 (-0.46x) | 0.0451 (-7.50x) | 0.6175 (-0.062) | 0.0113 (-0.48x) | P/P/F/F/F | 2.6 | - |
| L0 | `game_work_tuned` | 3068/3200 | ok | 0.9846 (-0.97x) | 0.0456 (-8.00x) | 0.6271 (-0.053) | 0.0133 (-0.88x) | P/P/F/F/F | 5.4 | - |
| L0 | `vc_ours` | 3200/3200 | ok | 0.9866 (-0.77x) | 0.0483 (-10.70x) | 0.6257 (-0.054) | 0.0128 (-0.78x) | P/P/F/F/F | 1.6 | - |
| L1 | **ref_vc (VC_ladder (0.5%/0.5%/1%))** | 1600/1600 | ok | 0.9907 (ref) | 0.0443 (ref) | 0.6085 (ref) | 0.0111 (ref) | REF | - | game ref |
| L1 | *M6 best (`tri_qem`)* | 1600/1600 | ok | 0.9760 (-1.47x) | 0.0623 (-18.00x) | 0.6059 (-0.003) | 0.0179 (-1.36x) | P/F/F/F/F | - | M6 stored |
| L1 | `route_k3` | 1600/1600 | ok | 0.9891 (-0.16x) | 0.0462 (-1.90x) | 0.6299 (+0.021) | 0.0111 (+0.00x) | P/P/F/P/P | 55.3 | pick=recipe:recipes/game/vis_qem_mild.json |
| L1 | `route_k5` | 1600/1600 | ok | 0.9891 (-0.16x) | 0.0462 (-1.90x) | 0.6299 (+0.021) | 0.0111 (+0.00x) | P/P/F/P/P | 85.0 | pick=recipe:recipes/game/vis_qem_mild.json |
| L1 | `route_k3_main` | 1600/1600 | ok | 0.9891 (-0.16x) | 0.0462 (-1.90x) | 0.6299 (+0.021) | 0.0111 (+0.00x) | P/P/F/P/P | 65.1 | pick=recipe:recipes/game/vis_qem_mild.json |
| L1 | `builtin_game_multipart` | 1600/1600 | ok | 0.9808 (-0.99x) | 0.0585 (-14.20x) | 0.6056 (-0.003) | 0.0151 (-0.80x) | P/P/F/F/F | 10.4 | - |
| L1 | `protect_feat_cli` | 1600/1600 | ok | 0.9457 (-4.50x) | 0.0909 (-46.60x) | 0.6158 (+0.007) | 0.0320 (-4.18x) | P/F/F/P/F | 7.1 | - |
| L1 | `protect_feat_qem85` | 1600/1600 | ok | 0.9765 (-1.42x) | 0.0629 (-18.60x) | 0.5878 (-0.021) | 0.0173 (-1.24x) | P/F/F/F/F | 7.8 | - |
| L1 | `quad_flow` | 1598/1600 | FAIL d_backface | 0.9600 (-3.07x) | 0.0837 (-39.40x) | 0.4283 (-0.180) | 0.0256 (-2.90x) | P/F/F/F/F | 45.7 | q=0.995 |
| L1 | `builtin_decimate` | 1600/1600 | ok | 0.9760 (-1.47x) | 0.0623 (-18.00x) | 0.6059 (-0.003) | 0.0179 (-1.36x) | P/F/F/F/F | 8.4 | - |
| L1 | `builtin_decimate_vis` | 1600/1600 | ok | 0.9808 (-0.99x) | 0.0585 (-14.20x) | 0.6056 (-0.003) | 0.0151 (-0.80x) | P/P/F/F/F | 10.8 | - |
| L1 | `builtin_work` | 1592/1600 | ok | 0.9736 (-1.71x) | 0.0534 (-9.10x) | 0.6185 (+0.010) | 0.0203 (-1.84x) | P/F/F/P/F | 10.0 | - |
| L1 | `game_clean_noseal_decimate` | 1639/1600 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 9.8 | unbaked(over) |
| L1 | `game_clean_remesh_decimate` | 1904/1600 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 18.9 | unbaked(over) |
| L1 | `game_clean_vis_qem_vis` | 1600/1600 | ok | 0.9733 (-1.74x) | 0.0683 (-24.00x) | 0.5240 (-0.085) | 0.0194 (-1.66x) | P/F/F/F/F | 37.9 | - |
| L1 | `game_qem_balanced` | 1600/1600 | ok | 0.9877 (-0.30x) | 0.0481 (-3.80x) | 0.6243 (+0.016) | 0.0118 (-0.14x) | P/P/F/P/F | 9.6 | - |
| L1 | `game_qem_cad_strict` | 2900/1600 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 8.5 | unbaked(over) |
| L1 | `game_qem_hard` | 1604/1600 | ok | 0.7936 (-19.71x) | 0.1538 (-109.50x) | 0.5041 (-0.104) | 0.0831 (-14.40x) | P/F/F/F/F | 5.7 | - |
| L1 | `game_qem_hard_nostall` | 1600/1600 | ok | 0.9813 (-0.94x) | 0.0569 (-12.60x) | 0.6199 (+0.011) | 0.0148 (-0.74x) | P/P/F/P/F | 5.7 | - |
| L1 | `game_qem_open_boundary` | 1600/1600 | ok | 0.9895 (-0.12x) | 0.0463 (-2.00x) | 0.6191 (+0.011) | 0.0110 (+0.02x) | P/P/F/P/P | 5.8 | - |
| L1 | `game_qem_scan` | 1600/1600 | ok | 0.9578 (-3.29x) | 0.0753 (-31.00x) | 0.5340 (-0.074) | 0.0268 (-3.14x) | P/F/F/F/F | 6.7 | - |
| L1 | `game_qem_smooth` | 1600/1600 | ok | 0.9859 (-0.48x) | 0.0514 (-7.10x) | 0.5995 (-0.009) | 0.0130 (-0.38x) | P/P/F/F/F | 6.1 | - |
| L1 | `game_qem_thin_open` | 1600/1600 | ok | 0.9744 (-1.63x) | 0.0681 (-23.80x) | 0.5557 (-0.053) | 0.0190 (-1.58x) | P/F/F/F/F | 5.1 | - |
| L1 | `game_qem_zero_crease` | 1600/1600 | ok | 0.9892 (-0.15x) | 0.0473 (-3.00x) | 0.6323 (+0.024) | 0.0112 (-0.02x) | P/P/F/P/F | 3.8 | - |
| L1 | `game_vis_drop_balanced` | 1600/1600 | ok | 0.9881 (-0.26x) | 0.0479 (-3.60x) | 0.6401 (+0.032) | 0.0116 (-0.10x) | P/P/F/P/F | 20.4 | - |
| L1 | `game_vis_drop_decimate` | 1599/1600 | ok | 0.9811 (-0.96x) | 0.0597 (-15.40x) | 0.5700 (-0.038) | 0.0153 (-0.84x) | P/P/F/F/F | 13.0 | - |
| L1 | `game_vis_drop_qem_vis` | 1599/1600 | ok | 0.9842 (-0.65x) | 0.0542 (-9.90x) | 0.5928 (-0.016) | 0.0141 (-0.60x) | P/P/F/F/F | 16.8 | - |
| L1 | `game_vis_drop_smooth` | 1599/1600 | ok | 0.9863 (-0.44x) | 0.0517 (-7.40x) | 0.5965 (-0.012) | 0.0128 (-0.34x) | P/P/F/F/F | 8.2 | - |
| L1 | `game_vis_qem_balanced` | 1600/1600 | ok | 0.9896 (-0.11x) | 0.0461 (-1.80x) | 0.6305 (+0.022) | 0.0108 (+0.06x) | P/P/F/P/P | 8.4 | - |
| L1 | `game_vis_qem_mild` | 1600/1600 | ok | 0.9891 (-0.16x) | 0.0462 (-1.90x) | 0.6299 (+0.021) | 0.0111 (+0.00x) | P/P/F/P/P | 8.8 | - |
| L1 | `game_vis_qem_strong` | 1600/1600 | ok | 0.9686 (-2.21x) | 0.0712 (-26.90x) | 0.5131 (-0.095) | 0.0217 (-2.12x) | P/F/F/F/F | 9.2 | - |
| L1 | `game_voxel_hi_decimate` | 1600/1600 | ok | 0.9863 (-0.44x) | 0.0528 (-8.50x) | 0.5352 (-0.073) | 0.0134 (-0.46x) | P/P/F/F/F | 1.9 | - |
| L1 | `game_voxel_nostall_decimate` | 1600/1600 | ok | 0.9799 (-1.08x) | 0.0539 (-9.60x) | 0.5657 (-0.043) | 0.0161 (-1.00x) | P/F/F/F/F | 2.1 | - |
| L1 | `game_voxel_proxy` | 1600/1600 | ok | 0.9678 (-2.29x) | 0.0545 (-10.20x) | 0.4984 (-0.110) | 0.0217 (-2.12x) | P/F/F/F/F | 1.9 | - |
| L1 | `game_voxel_sharp_decimate` | 1600/1600 | ok | 0.9754 (-1.53x) | 0.0633 (-19.00x) | 0.5286 (-0.080) | 0.0189 (-1.56x) | P/F/F/F/F | 2.3 | - |
| L1 | `game_voxel_smooth_decimate` | 1600/1600 | ok | 0.9795 (-1.12x) | 0.0536 (-9.30x) | 0.5549 (-0.054) | 0.0163 (-1.04x) | P/F/F/F/F | 2.4 | - |
| L1 | `game_work_tuned` | 1478/1600 | ok | 0.9603 (-3.04x) | 0.0671 (-22.80x) | 0.5907 (-0.018) | 0.0257 (-2.92x) | P/F/F/F/F | 5.4 | - |
| L1 | `vc_ours` | 1600/1600 | ok | 0.9738 (-1.69x) | 0.0616 (-17.30x) | 0.5431 (-0.065) | 0.0196 (-1.70x) | P/F/F/F/F | 1.8 | - |
| L2 | **ref_vc (VC_ladder (0.5%/0.5%/1%))** | 500/500 | ok | 0.9764 (ref) | 0.0641 (ref) | 0.4577 (ref) | 0.0209 (ref) | REF | - | game ref |
| L2 | *M6 best (`tri_qem`)* | 500/500 | ok | 0.9212 (-5.52x) | 0.1051 (-41.00x) | 0.5480 (+0.090) | 0.0428 (-4.38x) | P/F/F/P/F | - | M6 stored |
| L2 | `route_k3` | 500/500 | ok | 0.9650 (-1.14x) | 0.0751 (-11.00x) | 0.5349 (+0.077) | 0.0237 (-0.56x) | P/F/F/P/F | 53.4 | pick=recipe:recipes/game/vis_qem_mild.json |
| L2 | `route_k5` | 500/500 | ok | 0.9650 (-1.14x) | 0.0751 (-11.00x) | 0.5349 (+0.077) | 0.0237 (-0.56x) | P/F/F/P/F | 94.1 | pick=recipe:recipes/game/vis_qem_mild.json |
| L2 | `route_k3_main` | 500/500 | ok | 0.9650 (-1.14x) | 0.0751 (-11.00x) | 0.5349 (+0.077) | 0.0237 (-0.56x) | P/F/F/P/F | 59.8 | pick=recipe:recipes/game/vis_qem_mild.json |
| L2 | `builtin_game_multipart` | 500/500 | ok | 0.9363 (-4.01x) | 0.0892 (-25.10x) | 0.4981 (+0.040) | 0.0369 (-3.20x) | P/F/F/P/F | 9.9 | - |
| L2 | `protect_feat_cli` | 710/500 **OVER** | ok | 0.8155 (-16.09x) | 0.1478 (-83.70x) | 0.5138 (+0.056) | 0.0779 (-11.40x) | F/F/F/P/F | 6.0 | - |
| L2 | `protect_feat_qem85` | 532/500 **OVER** | FAIL d_backface | 0.7299 (-24.65x) | 0.1779 (-113.80x) | 0.5466 (+0.089) | 0.0998 (-15.78x) | F/F/F/P/F | 7.5 | - |
| L2 | `quad_flow` | 496/500 | FAIL d_backface | 0.9151 (-6.13x) | 0.1155 (-51.40x) | 0.2080 (-0.250) | 0.0397 (-3.76x) | P/F/F/F/F | 24.8 | q=1.000 |
| L2 | `builtin_decimate` | 500/500 | ok | 0.9212 (-5.52x) | 0.1051 (-41.00x) | 0.5480 (+0.090) | 0.0428 (-4.38x) | P/F/F/P/F | 4.2 | - |
| L2 | `builtin_decimate_vis` | 500/500 | ok | 0.9363 (-4.01x) | 0.0892 (-25.10x) | 0.4981 (+0.040) | 0.0369 (-3.20x) | P/F/F/P/F | 9.4 | - |
| L2 | `builtin_work` | 500/500 | ok | 0.9257 (-5.07x) | 0.0827 (-18.60x) | 0.4181 (-0.040) | 0.0402 (-3.86x) | P/F/F/F/F | 16.8 | - |
| L2 | `game_clean_noseal_decimate` | 1639/500 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 10.4 | unbaked(over) |
| L2 | `game_clean_remesh_decimate` | 1662/500 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 38.6 | unbaked(over) |
| L2 | `game_clean_vis_qem_vis` | 1054/500 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 39.8 | unbaked(over) |
| L2 | `game_qem_balanced` | 500/500 | ok | 0.9590 (-1.74x) | 0.0771 (-13.00x) | 0.4821 (+0.024) | 0.0270 (-1.22x) | P/F/F/P/F | 10.0 | - |
| L2 | `game_qem_cad_strict` | 2900/500 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 7.2 | unbaked(over) |
| L2 | `game_qem_hard` | 1604/500 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 6.0 | unbaked(over) |
| L2 | `game_qem_hard_nostall` | 500/500 | ok | 0.9457 (-3.07x) | 0.0884 (-24.30x) | 0.5151 (+0.057) | 0.0331 (-2.44x) | P/F/F/P/F | 6.9 | - |
| L2 | `game_qem_open_boundary` | 500/500 | ok | 0.9663 (-1.01x) | 0.0708 (-6.70x) | 0.4927 (+0.035) | 0.0231 (-0.44x) | P/F/F/P/F | 5.3 | - |
| L2 | `game_qem_scan` | 1244/500 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 6.5 | unbaked(over) |
| L2 | `game_qem_smooth` | 582/500 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 5.9 | unbaked(over) |
| L2 | `game_qem_thin_open` | 1026/500 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 4.7 | unbaked(over) |
| L2 | `game_qem_zero_crease` | 500/500 | ok | 0.9629 (-1.35x) | 0.0753 (-11.20x) | 0.4941 (+0.036) | 0.0255 (-0.92x) | P/F/F/P/F | 7.3 | - |
| L2 | `game_vis_drop_balanced` | 499/500 | ok | 0.9241 (-5.23x) | 0.0950 (-30.90x) | 0.5517 (+0.094) | 0.0409 (-4.00x) | P/F/F/P/F | 21.5 | - |
| L2 | `game_vis_drop_decimate` | 875/500 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 12.3 | unbaked(over) |
| L2 | `game_vis_drop_qem_vis` | 875/500 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 13.2 | unbaked(over) |
| L2 | `game_vis_drop_smooth` | 779/500 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 9.4 | unbaked(over) |
| L2 | `game_vis_qem_balanced` | 500/500 | ok | 0.9681 (-0.83x) | 0.0707 (-6.60x) | 0.4847 (+0.027) | 0.0220 (-0.22x) | P/P/F/P/F | 9.9 | - |
| L2 | `game_vis_qem_mild` | 500/500 | ok | 0.9650 (-1.14x) | 0.0751 (-11.00x) | 0.5349 (+0.077) | 0.0237 (-0.56x) | P/F/F/P/F | 8.8 | - |
| L2 | `game_vis_qem_strong` | 1098/500 **OVER** | FAIL d_backface | 0.7573 (-21.91x) | 0.1492 (-85.10x) | 0.3703 (-0.087) | 0.0943 (-14.68x) | F/F/F/F/F | 8.5 | - |
| L2 | `game_voxel_hi_decimate` | 500/500 | ok | 0.9645 (-1.19x) | 0.0725 (-8.40x) | 0.4694 (+0.012) | 0.0252 (-0.86x) | P/F/F/P/F | 2.1 | - |
| L2 | `game_voxel_nostall_decimate` | 500/500 | ok | 0.9425 (-3.39x) | 0.0755 (-11.40x) | 0.3451 (-0.113) | 0.0323 (-2.28x) | P/F/F/F/F | 1.9 | - |
| L2 | `game_voxel_proxy` | 500/500 | ok | 0.9402 (-3.62x) | 0.0769 (-12.80x) | 0.3816 (-0.076) | 0.0321 (-2.24x) | P/F/F/F/F | 2.0 | - |
| L2 | `game_voxel_sharp_decimate` | 500/500 | ok | 0.9347 (-4.17x) | 0.0835 (-19.40x) | 0.4372 (-0.021) | 0.0356 (-2.94x) | P/F/F/F/F | 2.3 | dedup-1 |
| L2 | `game_voxel_smooth_decimate` | 500/500 | ok | 0.9428 (-3.36x) | 0.0783 (-14.20x) | 0.3735 (-0.084) | 0.0326 (-2.34x) | P/F/F/F/F | 2.1 | - |
| L2 | `game_work_tuned` | 790/500 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 10.8 | unbaked(over) |
| L2 | `vc_ours` | 500/500 | ok | 0.9308 (-4.56x) | 0.0900 (-25.90x) | 0.3914 (-0.066) | 0.0371 (-3.24x) | P/F/F/F/F | 2.5 | dedup-1 |

### 6.5 `shambler` (class: character; budgets: 5000/2000/1000; ref: VC_ladder (0.5%/0.5%/1%); sheet: `out/m7_v01/sheets/shambler_m7_v01.jpg`)

| LOD | arm | tris / budget | game gate | S1 IoU (m) | Raking MAD (m) | Crease F1 (d) | Colour MAD post-bake (m) | B/I/R/F/C | wall s | note |
|---:|---|---|---|---|---|---|---|---|---:|---|
| L0 | **ref_vc (VC_ladder (0.5%/0.5%/1%))** | 5000/5000 | ok | 0.9845 (ref) | 0.0799 (ref) | 0.7427 (ref) | 0.0187 (ref) | REF | - | game ref |
| L0 | *M6 best (`tri_qem`)* | 5000/5000 | ok | 0.9638 (-2.07x) | 0.1105 (-30.60x) | 0.7899 (+0.047) | 0.0329 (-2.84x) | P/F/F/P/F | - | M6 stored |
| L0 | `route_k3` | 4999/5000 | ok | 0.9836 (-0.09x) | 0.0788 (+1.10x) | 0.7720 (+0.029) | 0.0193 (-0.12x) | P/P/P/P/F | 364.5 | pick=recipe:recipes/game/vis_qem_mild.json; dedup-1 |
| L0 | `route_k5` | 4999/5000 | ok | 0.9836 (-0.09x) | 0.0788 (+1.10x) | 0.7720 (+0.029) | 0.0193 (-0.12x) | P/P/P/P/F | 518.9 | pick=recipe:recipes/game/vis_qem_mild.json; dedup-1 |
| L0 | `route_k3_main` | 4999/5000 | ok | 0.9836 (-0.09x) | 0.0788 (+1.10x) | 0.7720 (+0.029) | 0.0193 (-0.12x) | P/P/P/P/F | 272.1 | pick=recipe:recipes/game/vis_qem_mild.json; dedup-1 |
| L0 | `builtin_game_multipart` | 5000/5000 | ok | 0.9683 (-1.62x) | 0.1037 (-23.80x) | 0.7798 (+0.037) | 0.0294 (-2.14x) | P/F/F/P/F | 40.1 | - |
| L0 | `protect_feat_cli` | 8571/5000 **OVER** | ok | 0.9046 (-7.99x) | 0.1794 (-99.50x) | 0.7452 (+0.003) | 0.0642 (-9.10x) | F/F/F/P/F | 29.3 | dedup-1 |
| L0 | `protect_feat_qem85` | 7026/5000 **OVER** | FAIL d_backface | 0.9084 (-7.61x) | 0.1932 (-113.30x) | 0.6940 (-0.049) | 0.0658 (-9.42x) | F/F/F/F/F | 22.3 | dedup-1 |
| L0 | `quad_flow` | 4990/5000 | ok | 0.9528 (-3.17x) | 0.1323 (-52.40x) | 0.5351 (-0.208) | 0.0350 (-3.26x) | P/F/F/F/F | 73.0 | q=1.000 |
| L0 | `builtin_decimate` | 5000/5000 | ok | 0.9638 (-2.07x) | 0.1105 (-30.60x) | 0.7899 (+0.047) | 0.0329 (-2.84x) | P/F/F/P/F | 20.5 | dedup-1 |
| L0 | `builtin_decimate_vis` | 5000/5000 | ok | 0.9683 (-1.62x) | 0.1038 (-23.90x) | 0.7802 (+0.037) | 0.0294 (-2.14x) | P/F/F/P/F | 35.5 | dedup-1 |
| L0 | `builtin_work` | 4814/5000 | ok | 0.9558 (-2.87x) | 0.1001 (-20.20x) | 0.7571 (+0.014) | 0.0377 (-3.80x) | P/F/F/P/F | 28.9 | - |
| L0 | `game_clean_noseal_decimate` | 10428/5000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 25.2 | unbaked(over) |
| L0 | `game_clean_remesh_decimate` | 5000/5000 | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.8836 (-10.09x) | 0.1776 (-97.70x) | 0.7026 (-0.040) | 0.0732 (-10.90x) | P/F/F/F/F | 108.2 | dedup-1 |
| L0 | `game_clean_vis_qem_vis` | 4999/5000 | ok | 0.9639 (-2.06x) | 0.1115 (-31.60x) | 0.7867 (+0.044) | 0.0324 (-2.74x) | P/F/F/P/F | 153.0 | dedup-1 |
| L0 | `game_qem_balanced` | 5000/5000 | ok | 0.9820 (-0.25x) | 0.0817 (-1.80x) | 0.7782 (+0.035) | 0.0208 (-0.42x) | P/P/F/P/F | 57.6 | dedup-1 |
| L0 | `game_qem_cad_strict` | 22460/5000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 70.2 | unbaked(over) |
| L0 | `game_qem_hard` | 6217/5000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 31.9 | unbaked(over) |
| L0 | `game_qem_hard_nostall` | 4999/5000 | ok | 0.9719 (-1.26x) | 0.0959 (-16.00x) | 0.7829 (+0.040) | 0.0269 (-1.64x) | P/F/F/P/F | 34.1 | dedup-1 |
| L0 | `game_qem_open_boundary` | 4999/5000 | ok | 0.9836 (-0.09x) | 0.0791 (+0.80x) | 0.7675 (+0.025) | 0.0195 (-0.16x) | P/P/P/P/F | 46.8 | dedup-1 |
| L0 | `game_qem_scan` | 4999/5000 | ok | 0.9539 (-3.06x) | 0.1234 (-43.50x) | 0.7953 (+0.053) | 0.0393 (-4.12x) | P/F/F/P/F | 39.9 | dedup-1 |
| L0 | `game_qem_smooth` | 5000/5000 | ok | 0.9717 (-1.28x) | 0.1001 (-20.20x) | 0.7828 (+0.040) | 0.0278 (-1.82x) | P/F/F/P/F | 27.7 | dedup-1 |
| L0 | `game_qem_thin_open` | 5000/5000 | ok | 0.9566 (-2.79x) | 0.1272 (-47.30x) | 0.7715 (+0.029) | 0.0390 (-4.06x) | P/F/F/P/F | 44.9 | dedup-1 |
| L0 | `game_qem_zero_crease` | 4999/5000 | ok | 0.9830 (-0.15x) | 0.0803 (-0.40x) | 0.7748 (+0.032) | 0.0200 (-0.26x) | P/P/P/P/F | 33.2 | dedup-1 |
| L0 | `game_vis_drop_balanced` | 5000/5000 | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.8994 (-8.51x) | 0.1756 (-95.70x) | 0.6856 (-0.057) | 0.0657 (-9.40x) | P/F/F/F/F | 62.1 | - |
| L0 | `game_vis_drop_decimate` | 7719/5000 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 88.2 | unbaked(over) |
| L0 | `game_vis_drop_qem_vis` | 7638/5000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 104.7 | unbaked(over) |
| L0 | `game_vis_drop_smooth` | 7991/5000 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 92.6 | unbaked(over) |
| L0 | `game_vis_qem_balanced` | 4999/5000 | ok | 0.9837 (-0.08x) | 0.0796 (+0.30x) | 0.7764 (+0.034) | 0.0195 (-0.16x) | P/P/P/P/F | 65.7 | dedup-1 |
| L0 | `game_vis_qem_mild` | 4999/5000 | ok | 0.9836 (-0.09x) | 0.0788 (+1.10x) | 0.7720 (+0.029) | 0.0193 (-0.12x) | P/P/P/P/F | 60.2 | dedup-1 |
| L0 | `game_vis_qem_strong` | 4999/5000 | ok | 0.9601 (-2.44x) | 0.1180 (-38.10x) | 0.7852 (+0.043) | 0.0351 (-3.28x) | P/F/F/P/F | 70.8 | dedup-1 |
| L0 | `game_voxel_hi_decimate` | 5000/5000 | ok | 0.9739 (-1.06x) | 0.0850 (-5.10x) | 0.7332 (-0.009) | 0.0244 (-1.14x) | P/F/F/F/F | 21.5 | dedup-28 |
| L0 | `game_voxel_nostall_decimate` | 5000/5000 | ok | 0.9626 (-2.19x) | 0.0913 (-11.40x) | 0.6672 (-0.075) | 0.0283 (-1.92x) | P/F/F/F/F | 11.7 | dedup-32 |
| L0 | `game_voxel_proxy` | 4999/5000 | ok | 0.9466 (-3.79x) | 0.1016 (-21.70x) | 0.5456 (-0.197) | 0.0335 (-2.96x) | P/F/F/F/F | 11.3 | - |
| L0 | `game_voxel_sharp_decimate` | 5000/5000 | FAIL c0_nonmanifold,c0_same_direction | 0.9573 (-2.72x) | 0.1098 (-29.90x) | 0.6262 (-0.117) | 0.0346 (-3.18x) | P/F/F/F/F | 11.6 | dedup-19 |
| L0 | `game_voxel_smooth_decimate` | 5000/5000 | FAIL c0_nonmanifold,c0_same_direction | 0.9628 (-2.17x) | 0.0933 (-13.40x) | 0.6726 (-0.070) | 0.0287 (-2.00x) | P/F/F/F/F | 11.6 | dedup-29 |
| L0 | `game_work_tuned` | 4662/5000 | ok | 0.9339 (-5.06x) | 0.1217 (-41.80x) | 0.7559 (+0.013) | 0.0475 (-5.76x) | P/F/F/P/F | 53.0 | - |
| L0 | `vc_ours` | 5000/5000 | ok | 0.9538 (-3.07x) | 0.1242 (-44.30x) | 0.6188 (-0.124) | 0.0381 (-3.88x) | P/F/F/F/F | 17.1 | dedup-23 |
| L1 | **ref_vc (VC_ladder (0.5%/0.5%/1%))** | 2000/2000 | ok | 0.9661 (ref) | 0.1125 (ref) | 0.6771 (ref) | 0.0315 (ref) | REF | - | game ref |
| L1 | *M6 best (`quad_a`)* | 1870/2000 | ok | 0.9551 (-1.10x) | 0.1553 (-42.80x) | 0.5168 (-0.160) | 0.0397 (-1.64x) | P/F/F/F/F | - | M6 stored |
| L1 | `route_k3` | 1999/2000 | FAIL d_backface | 0.9474 (-1.87x) | 0.1385 (-26.00x) | 0.7002 (+0.023) | 0.0442 (-2.54x) | P/F/F/P/F | 361.1 | pick=recipe:recipes/game/qem_open_boundary.json; dedup-1 |
| L1 | `route_k5` | 1999/2000 | FAIL d_backface | 0.9474 (-1.87x) | 0.1385 (-26.00x) | 0.7002 (+0.023) | 0.0442 (-2.54x) | P/F/F/P/F | 488.7 | pick=recipe:recipes/game/qem_open_boundary.json; dedup-1 |
| L1 | `route_k3_main` | 2000/2000 | FAIL d_backface | 0.9452 (-2.09x) | 0.1427 (-30.20x) | 0.6950 (+0.018) | 0.0450 (-2.70x) | P/F/F/P/F | 260.9 | pick=recipe:recipes/game/vis_qem_mild.json; dedup-1 |
| L1 | `builtin_game_multipart` | 2000/2000 | FAIL d_backface | 0.8302 (-13.59x) | 0.2133 (-100.80x) | 0.6162 (-0.061) | 0.0974 (-13.18x) | P/F/F/F/F | 56.5 | - |
| L1 | `protect_feat_cli` | 8379/2000 **OVER** | ok | 0.9032 (-6.29x) | 0.1827 (-70.20x) | 0.7361 (+0.059) | 0.0645 (-6.60x) | F/F/F/P/F | 28.8 | dedup-1 |
| L1 | `protect_feat_qem85` | 6848/2000 **OVER** | FAIL d_backface | 0.9044 (-6.17x) | 0.1949 (-82.40x) | 0.6885 (+0.011) | 0.0668 (-7.06x) | F/F/F/P/F | 18.2 | dedup-1 |
| L1 | `quad_flow` | 1990/2000 | ok | 0.9234 (-4.27x) | 0.1473 (-34.80x) | 0.3718 (-0.305) | 0.0489 (-3.48x) | P/F/F/F/F | 36.5 | q=1.000 |
| L1 | `builtin_decimate` | 2261/2000 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 19.4 | unbaked(over) |
| L1 | `builtin_decimate_vis` | 2184/2000 **OVER** | FAIL d_backface | 0.8303 (-13.58x) | 0.2132 (-100.70x) | 0.6157 (-0.061) | 0.0972 (-13.14x) | F/F/F/F/F | 34.6 | dedup-1 |
| L1 | `builtin_work` | 2213/2000 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 45.8 | unbaked(over) |
| L1 | `game_clean_noseal_decimate` | 10428/2000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 27.3 | unbaked(over) |
| L1 | `game_clean_remesh_decimate` | 4099/2000 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 85.4 | unbaked(over) |
| L1 | `game_clean_vis_qem_vis` | 3505/2000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 171.1 | unbaked(over) |
| L1 | `game_qem_balanced` | 2000/2000 | ok | 0.9440 (-2.21x) | 0.1417 (-29.20x) | 0.7105 (+0.033) | 0.0452 (-2.74x) | P/F/F/P/F | 66.5 | dedup-1 |
| L1 | `game_qem_cad_strict` | 22460/2000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 49.4 | unbaked(over) |
| L1 | `game_qem_hard` | 6217/2000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 24.8 | unbaked(over) |
| L1 | `game_qem_hard_nostall` | 1999/2000 | FAIL d_backface | 0.9102 (-5.59x) | 0.1674 (-54.90x) | 0.6933 (+0.016) | 0.0613 (-5.96x) | P/F/F/P/F | 40.0 | dedup-1 |
| L1 | `game_qem_open_boundary` | 1999/2000 | FAIL d_backface | 0.9474 (-1.87x) | 0.1385 (-26.00x) | 0.7002 (+0.023) | 0.0442 (-2.54x) | P/F/F/P/F | 37.5 | dedup-1 |
| L1 | `game_qem_scan` | 4025/2000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 27.8 | unbaked(over) |
| L1 | `game_qem_smooth` | 3444/2000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 29.0 | unbaked(over) |
| L1 | `game_qem_thin_open` | 4374/2000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 42.8 | unbaked(over) |
| L1 | `game_qem_zero_crease` | 2000/2000 | FAIL d_backface | 0.9489 (-1.72x) | 0.1384 (-25.90x) | 0.7037 (+0.027) | 0.0439 (-2.48x) | P/F/F/P/F | 28.3 | dedup-1 |
| L1 | `game_vis_drop_balanced` | 4944/2000 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 65.9 | unbaked(over) |
| L1 | `game_vis_drop_decimate` | 7719/2000 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 57.5 | unbaked(over) |
| L1 | `game_vis_drop_qem_vis` | 7638/2000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 102.1 | unbaked(over) |
| L1 | `game_vis_drop_smooth` | 7991/2000 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 54.5 | unbaked(over) |
| L1 | `game_vis_qem_balanced` | 1999/2000 | FAIL d_backface | 0.9486 (-1.75x) | 0.1391 (-26.60x) | 0.7064 (+0.029) | 0.0447 (-2.64x) | P/F/F/P/F | 59.6 | dedup-1 |
| L1 | `game_vis_qem_mild` | 2000/2000 | FAIL d_backface | 0.9452 (-2.09x) | 0.1427 (-30.20x) | 0.6950 (+0.018) | 0.0450 (-2.70x) | P/F/F/P/F | 75.1 | dedup-1 |
| L1 | `game_vis_qem_strong` | 3961/2000 **OVER** | FAIL d_backface | 0.8867 (-7.94x) | 0.2036 (-91.10x) | 0.6945 (+0.017) | 0.0767 (-9.04x) | F/F/F/P/F | 72.5 | dedup-1 |
| L1 | `game_voxel_hi_decimate` | 2000/2000 | ok | 0.9511 (-1.50x) | 0.1203 (-7.80x) | 0.6568 (-0.020) | 0.0389 (-1.48x) | P/F/F/F/F | 23.1 | dedup-29 |
| L1 | `game_voxel_nostall_decimate` | 2000/2000 | ok | 0.9403 (-2.58x) | 0.1186 (-6.10x) | 0.5012 (-0.176) | 0.0399 (-1.68x) | P/F/F/F/F | 9.8 | dedup-11 |
| L1 | `game_voxel_proxy` | 2000/2000 | ok | 0.9297 (-3.64x) | 0.1151 (-2.60x) | 0.4639 (-0.213) | 0.0409 (-1.88x) | P/F/F/F/F | 8.8 | - |
| L1 | `game_voxel_sharp_decimate` | 2000/2000 | ok | 0.9251 (-4.10x) | 0.1370 (-24.50x) | 0.4568 (-0.220) | 0.0505 (-3.80x) | P/F/F/F/F | 14.9 | dedup-7 |
| L1 | `game_voxel_smooth_decimate` | 2000/2000 | ok | 0.9408 (-2.53x) | 0.1242 (-11.70x) | 0.5002 (-0.177) | 0.0411 (-1.92x) | P/F/F/F/F | 11.2 | dedup-9 |
| L1 | `game_work_tuned` | 3303/2000 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 67.6 | unbaked(over) |
| L1 | `vc_ours` | 2000/2000 | ok | 0.9217 (-4.44x) | 0.1437 (-31.20x) | 0.4497 (-0.227) | 0.0507 (-3.84x) | P/F/F/F/F | 17.1 | dedup-8 |
| L2 | **ref_vc (VC_ladder (0.5%/0.5%/1%))** | 998/1000 | ok | 0.9478 (ref) | 0.1360 (ref) | 0.5255 (ref) | 0.0432 (ref) | REF | - | game ref |
| L2 | *M6 best (`quad_a`)* | 992/1000 | ok | 0.9403 (-0.75x) | 0.1707 (-34.70x) | 0.4393 (-0.086) | 0.0488 (-1.12x) | P/P/F/F/F | - | M6 stored |
| L2 | `route_k3` | -/1000 | - | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 1838.6 | no_candidate_passed; unbaked(over) |
| L2 | `route_k5` | -/1000 | - | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 1816.2 | no_candidate_passed; unbaked(over) |
| L2 | `route_k3_main` | -/1000 | - | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 578.2 | no_candidate_passed; unbaked(over) |
| L2 | `route_k3_main_bf` | 1000/1000 | ok | 0.9197 (-2.81x) | 0.1596 (-23.60x) | 0.5726 (+0.047) | 0.0577 (-2.90x) | P/F/F/P/F | 578.2 | pick=recipe:recipes/game/voxel_hi_decimate.json; dedup-29 |
| L2 | `builtin_game_multipart` | 1000/1000 | FAIL c0_nonmanifold,c0_same_direction,d_backface | 0.7533 (-19.45x) | 0.2706 (-134.60x) | 0.5220 (-0.004) | 0.1300 (-17.36x) | P/F/F/F/F | 48.0 | - |
| L2 | `protect_feat_cli` | 8265/1000 **OVER** | ok | 0.9048 (-4.30x) | 0.1793 (-43.30x) | 0.7321 (+0.207) | 0.0654 (-4.44x) | F/F/F/P/F | 25.1 | dedup-1 |
| L2 | `protect_feat_qem85` | 6754/1000 **OVER** | FAIL d_backface | 0.8939 (-5.39x) | 0.2037 (-67.70x) | 0.6870 (+0.162) | 0.0729 (-5.94x) | F/F/F/P/F | 18.5 | dedup-1 |
| L2 | `quad_flow` | 964/1000 | ok | 0.9318 (-1.60x) | 0.1765 (-40.50x) | 0.3474 (-0.178) | 0.0521 (-1.78x) | P/F/F/F/F | 45.8 | q=1.000 |
| L2 | `builtin_decimate` | 2261/1000 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 20.7 | unbaked(over) |
| L2 | `builtin_decimate_vis` | 2184/1000 **OVER** | FAIL d_backface | 0.8303 (-11.75x) | 0.2132 (-77.20x) | 0.6157 (+0.090) | 0.0963 (-10.62x) | F/F/F/P/F | 28.4 | dedup-1 |
| L2 | `builtin_work` | 2267/1000 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 72.3 | unbaked(over) |
| L2 | `game_clean_noseal_decimate` | 10428/1000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 27.8 | unbaked(over) |
| L2 | `game_clean_remesh_decimate` | 3813/1000 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 142.8 | unbaked(over) |
| L2 | `game_clean_vis_qem_vis` | 3505/1000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 164.7 | unbaked(over) |
| L2 | `game_qem_balanced` | 1388/1000 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 63.9 | unbaked(over) |
| L2 | `game_qem_cad_strict` | 22460/1000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 42.4 | unbaked(over) |
| L2 | `game_qem_hard` | 6217/1000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 31.8 | unbaked(over) |
| L2 | `game_qem_hard_nostall` | 1605/1000 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 47.5 | unbaked(over) |
| L2 | `game_qem_open_boundary` | 1374/1000 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 39.6 | unbaked(over) |
| L2 | `game_qem_scan` | 4025/1000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 31.7 | unbaked(over) |
| L2 | `game_qem_smooth` | 3444/1000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 31.3 | unbaked(over) |
| L2 | `game_qem_thin_open` | 4374/1000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 36.0 | unbaked(over) |
| L2 | `game_qem_zero_crease` | 1340/1000 **OVER** | FAIL d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 31.4 | unbaked(over) |
| L2 | `game_vis_drop_balanced` | 4944/1000 **OVER** | FAIL c0_nonmanifold,c0_same_direction,d_backface | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 85.2 | unbaked(over) |
| L2 | `game_vis_drop_decimate` | 7719/1000 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 55.1 | unbaked(over) |
| L2 | `game_vis_drop_qem_vis` | 7638/1000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 119.7 | unbaked(over) |
| L2 | `game_vis_drop_smooth` | 7991/1000 **OVER** | FAIL c0_nonmanifold,c0_same_direction | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 50.6 | unbaked(over) |
| L2 | `game_vis_qem_balanced` | 1405/1000 **OVER** | FAIL d_backface | 0.7977 (-15.01x) | 0.2568 (-120.80x) | 0.5314 (+0.006) | 0.1035 (-12.06x) | F/F/F/P/F | 57.2 | dedup-1 |
| L2 | `game_vis_qem_mild` | 1418/1000 **OVER** | FAIL d_backface | 0.8141 (-13.37x) | 0.2399 (-103.90x) | 0.5379 (+0.012) | 0.0967 (-10.70x) | F/F/F/P/F | 82.7 | dedup-1 |
| L2 | `game_vis_qem_strong` | 3961/1000 **OVER** | FAIL d_backface | 0.8867 (-6.11x) | 0.2036 (-67.60x) | 0.6945 (+0.169) | 0.0765 (-6.66x) | F/F/F/P/F | 79.1 | dedup-1 |
| L2 | `game_voxel_hi_decimate` | 1000/1000 | ok | 0.9197 (-2.81x) | 0.1596 (-23.60x) | 0.5726 (+0.047) | 0.0577 (-2.90x) | P/F/F/P/F | 13.0 | dedup-29 |
| L2 | `game_voxel_nostall_decimate` | 1000/1000 | ok | 0.9100 (-3.78x) | 0.1371 (-1.10x) | 0.3721 (-0.153) | 0.0517 (-1.70x) | P/F/F/F/F | 9.8 | dedup-3 |
| L2 | `game_voxel_proxy` | 999/1000 | ok | 0.9028 (-4.50x) | 0.1320 (+4.00x) | 0.3158 (-0.210) | 0.0517 (-1.70x) | P/F/P/F/F | 10.9 | - |
| L2 | `game_voxel_sharp_decimate` | 1000/1000 | ok | 0.8937 (-5.41x) | 0.1501 (-14.10x) | 0.3658 (-0.160) | 0.0624 (-3.84x) | P/F/F/F/F | 13.2 | dedup-4 |
| L2 | `game_voxel_smooth_decimate` | 1000/1000 | ok | 0.9111 (-3.67x) | 0.1430 (-7.00x) | 0.3699 (-0.156) | 0.0525 (-1.86x) | P/F/F/F/F | 11.8 | dedup-3 |
| L2 | `game_work_tuned` | 3308/1000 **OVER** | ok | - (-) | - (-) | - (-) | - (-) | F/F/F/F/F | 86.4 | unbaked(over) |
| L2 | `vc_ours` | 1000/1000 | ok | 0.8934 (-5.44x) | 0.1593 (-23.30x) | 0.3079 (-0.218) | 0.0623 (-3.82x) | P/F/F/F/F | 11.8 | dedup-4 |

## 7. Plain Answer (Numbers Only)

| class | prop(s) | router k=3 pass (strict / +0.005 col) | oracle_all pass (strict / +0.005 col / no-F1 +0.005) | best oracle rake margin (x0.001) | oracle blockers (strict) |
|---|---|---|---|---|---|
| hard (board) | wooden_crate | 0/3 / 0/3 | 0/3 / 0/3 / 0/3 | -34.20x .. -41.80x | iou:3/3, rake:3/3, f1:3/3, colour:3/3 |
| moulded | oil_barrel, cooler_box | 2/6 / 2/6 | 6/6 / 6/6 / 6/6 | +8.20x .. -0.90x | none |
| weapon | wpn_boat_shotgun_pump | 0/3 / 0/3 | 1/3 / 1/3 / 1/3 | +0.10x .. -6.60x | rake:2/3, colour:1/3 |
| character | shambler | 0/3 / 0/3 | 0/3 / 0/3 / 0/3 | +4.00x .. -25.90x | colour:3/3, joint_loops:3/3, iou:2/3, rake:1/3, f1:1/3 |

## 8. Plain answer (FYM-M7b, 2026-12-13; hand-written from the tables above, appended by `m7_table_v01.py --extra-md`)

**Question:** is fymesher usable for game_props asset work today? Scope: LOD chains (3 budgets per prop) against the project’s voxel + COLLAPSE lane, M6 gate, frozen binary `out/m7_v01/bin/fymesher_m7` (main `9613979`).

**Gate line (>= 3 of 5 props, all 3 LODs):**
- **No single arm meets it.** Best single arms reach 1/5 props: `game_voxel_nostall_decimate` and `game_voxel_smooth_decimate` strict; `game_voxel_hi_decimate` at +0.005.
- The deployable arm (router k=3) passes **0/5 props and 2/15 prop-LODs**.
- The per-cell post-hoc best recipe (oracle) passes **2/5 props and 7/15 prop-LODs** on measured data.

The crate is undecided (see below). It alone decides whether the oracle reaches the line: 3/5 if the crate passes all 3 LODs.

**Oracle caveat:** the oracle picks the best of up to 35 arms per prop-LOD (29 router-pool recipes, 4 extras, 2 router settings) *on the same metrics it is judged by*. It is a ceiling, not a tool behaviour. It used 6 different recipes for the 6 moulded prop-LODs it passes.

**Change since M6 (raking light, tie margin 0.001):**
- M6 best arm lost all 15/15 prop-LODs, by -4.9x to -42.8x the tie margin.
- Now the oracle is within the tie on 9/15: best +8.2x, median +1.4x, worst -25.9x (shambler L1).
- Router k=3: best +2.7x, median -1.9x, worst -26.0x.

| class (prop) | router k=3 | oracle | usable today for |
|---|---|---|---|
| moulded (oil_barrel, cooler_box) | 2/6 (barrel L0, L1) | **6/6** | LOD chain, only when a person (or a scorer) picks the recipe per prop-LOD. The router picks a recipe that passes on 2/6. On cooler L1/L2 it finds no candidate (rc 3, 902 / 910 s). |
| weapon (wpn_boat_shotgun_pump) | 0/3 | 1/3 (L0) | LOD0 only. L1 / L2 fail raking by -1.8x / -6.6x. L2 colour fails strict and passes at +0.005. |
| character (shambler) | 0/3 | 0/3 | nothing. Joint loops are not produced and skin weights are not carried by any arm (3/3). Colour fails strict 3/3 (L0 passes at +0.005); IoU fails on L1/L2. |
| hard board (wooden_crate) | 0/3 (no candidate passed, 921-1006 s) | not decided | not decided. 63 of the 66 crate meshes stall at 1,043-50,485 tris (>= 3.9x budget). `builtin:game-multipart` reaches budget on 3/3 (264 / 188 / 94 tris), but it is UNSCORED: the project’s evaluation tree is on an unmounted drive. Across the other 4 props, multipart passed the strict gate on 0/12 prop-LODs (1/12 at +0.005). |

**Jobs not measured by this bench:** hero mesh cleanup and collision proxy. This bench only measures LOD chains.

**What is missing, ranked by oracle prop-LODs blocked (strict / +0.005 colour; one prop-LOD can have several blockers):**
1. **Colour after the project’s bake:** 4/15 strict, 2/15 at +0.005. Colour reaches our meshes only through the project’s xatlas + Cycles bake; no arm carries colour itself.
2. **Raking-light smoothness (normals / shading):** 3/15 (shotgun L1, L2; shambler L1).
3. **Joint loops / skinning for rigged characters:** 3/15 (all shambler LODs; not supported at all).
4. **Crate not scorable** (game drive unmounted): 3/15.
5. **S1 IoU:** 2/15 (shambler L1, L2).
6. **Crease F1:** 1/15 (shambler L2).

**Separate from the oracle: router selection.** The router failed to deliver on 13/15 prop-LODs:
- 6/15 have no candidate that passed its guards (rc 3): cooler L1/L2, crate L0-2, shambler L2.
- 7/15 got a candidate that fails the gate where a passing recipe existed in the pool on 3 of them (barrel L2, cooler L0, shotgun L0).

