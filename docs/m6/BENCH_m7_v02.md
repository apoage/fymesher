# FYM-M7c re-bench v02: router of CURRENT main vs the frozen M7 router (game 5 props, M6 gate)

Generated from `out/m7_v01/bench_summary_m7_v01.json` (written by `tools/m7_table_v01.py`, generated 2026-12-13T14:31:53+01:00). v01 (`docs/m6/BENCH_m7_v01.md`) stays as written; this file adds the router arm of current main.

- `route_k3` (old): `scripts/router/route.py` of main 9613979, binary `out/m7_v01/bin/fymesher_m7 (main 9613979)`, k=3, time cap 1800 s.
- `route_k3_main` (new): `scripts/router/route.py` + `recipes/tree/router_v1.json` of current main, binary `out/m7_v02/bin/fymesher-56468d2`; defaults (k=3, `--pick diverse`, `--second-try closest`), `--time-cap-s 1200`, outer `timeout -s KILL 1500 prlimit --as=12e9`; a timeout / rc 3 is a recorded result, not retried.
- Gate (ROADMAP M6, same code as v01): tris <= 1.02x budget, S1 IoU >= ref - 0.01, raking MAD <= ref + 0.001, crease F1 >= ref, colour MAD <= ref (strict; +0.005 noise floor shown), shambler joint loops (no arm has them). Raking margin m = (ref - cand) / 0.001 (>= -1 ties).

## 1. Summary

| arm | props pass of 5 (strict / +.005) | prop-LODs pass of 15 (strict / +.005) | worst blocking metric (strict) | raking margin best / median / worst (x0.001) |
|---|---:|---:|---|---|
| M6 best (history) | 0 / 0 | 0 / 0 | rake (15/15) | -4.9 / -18.0 / -42.8 |
| oracle_all (post-hoc ceiling) | 2 / 2 | 7 / 7 | colour (7/15) | +8.2 / +0.1 / -41.8 |
| route_k3 OLD (9613979) | 0 / 0 | 2 / 2 | missing_or_failed (6/15) | +2.7 / -1.9 / -26.0 |
| route_k3_main NEW (current main) | 0 / 1 | 2 / 3 | colour (6/15) | +2.7 / -0.9 / -30.2 |
| best single: game_voxel_smooth_decimate | 1 / 1 | 4 / 5 | colour (8/15) | +5.2 / -2.8 / -14.2 |
| best single: game_voxel_nostall_decimate | 1 / 1 | 3 / 4 | colour (9/15) | +8.1 / -1.0 / -11.4 |
| best single: game_vis_qem_balanced | 0 / 0 | 3 / 3 | rake (11/15) | +2.5 / -1.2 / -26.6 |

## 2. Per cell: old router vs current-main router vs oracle

| prop | LOD | OLD winner | OLD B/I/R/F/C | OLD rake m | OLD result | NEW winner | NEW wall s | NEW B/I/R/F/C | NEW rake m | NEW result | NEW rc-3 best-failing mesh (info only) | oracle arm | oracle result |
|---|---:|---|---|---:|---|---|---:|---|---:|---|---|---|---|
| barrel | L0 | `recipe:recipes/game/vis_qem_mild.json` | P/P/P/P/P | +1.4 | PASS | `recipe:recipes/game/vis_qem_mild.json` | 472.0 | P/P/P/P/P | +1.4 | PASS | - | `game_vis_qem_mild` | PASS |
| barrel | L1 | `recipe:recipes/game/vis_qem_mild.json` | P/P/P/P/P | +2.7 | PASS | `recipe:recipes/game/vis_qem_mild.json` | 468.6 | P/P/P/P/P | +2.7 | PASS | - | `game_qem_open_boundary` | PASS |
| barrel | L2 | `recipe:recipes/game/vis_qem_mild.json` | P/P/F/P/F | -3.4 | fail: rake,colour | `recipe:recipes/game/voxel_hi_decimate.json` | 471.2 | P/P/P/P/F | -0.9 | PASS(+.005) | - | `game_voxel_smooth_decimate` | PASS |
| crate | L0 | `-` | - | - | no_candidate_passed (rc 3) | `-` | 1398.7 | - | - | no_candidate_passed (rc 3) | `recipe:recipes/game/multipart_coverage.json` 264/264: fail: iou,rake,f1,colour | `builtin_game_multipart` | fail: iou,rake,f1,colour |
| crate | L1 | `-` | - | - | no_candidate_passed (rc 3) | `-` | 1273.0 | - | - | no_candidate_passed (rc 3) | `recipe:recipes/game/multipart_coverage.json` 186/188: fail: iou,rake,f1,colour | `builtin_game_multipart` | fail: iou,rake,f1,colour |
| crate | L2 | `-` | - | - | no_candidate_passed (rc 3) | `-` | 1409.3 | - | - | no_candidate_passed (rc 3) | `recipe:recipes/game/multipart_coverage.json` 96/96: fail: iou,rake,colour | `builtin_game_multipart` | fail: iou,rake,f1,colour |
| cooler | L0 | `recipe:recipes/game/qem_balanced.json` | P/P/F/P/F | -4.9 | fail: rake,colour | `recipe:recipes/game/multipart_coverage.json` | 498.5 | P/F/F/P/F | -21.2 | fail: iou,rake,colour | - | `game_voxel_hi_decimate` | PASS |
| cooler | L1 | `-` | - | - | no_candidate_passed (rc 3) | `recipe:recipes/game/voxel_hi_decimate.json` | 770.4 | P/P/F/P/F | -2.6 | fail: rake,colour | - | `game_voxel_nostall_decimate` | PASS |
| cooler | L2 | `-` | - | - | no_candidate_passed (rc 3) | `-` | 903.8 | - | - | no_candidate_passed (rc 3) | `recipe:recipes/game/multipart_coverage.json` 179/180: fail: iou,rake,colour | `game_voxel_proxy` | PASS |
| shotgun | L0 | `recipe:recipes/game/vis_qem_mild.json` | P/P/P/F/P | -0.4 | fail: f1 | `recipe:recipes/game/vis_qem_mild.json` | 64.6 | P/P/P/F/P | -0.4 | fail: f1 | - | `game_vis_qem_balanced` | PASS |
| shotgun | L1 | `recipe:recipes/game/vis_qem_mild.json` | P/P/F/P/P | -1.9 | fail: rake | `recipe:recipes/game/vis_qem_mild.json` | 65.1 | P/P/F/P/P | -1.9 | fail: rake | - | `game_vis_qem_balanced` | fail: rake |
| shotgun | L2 | `recipe:recipes/game/vis_qem_mild.json` | P/F/F/P/F | -11.0 | fail: iou,rake,colour | `recipe:recipes/game/vis_qem_mild.json` | 59.8 | P/F/F/P/F | -11.0 | fail: iou,rake,colour | - | `game_vis_qem_balanced` | fail: rake,colour |
| shambler | L0 | `recipe:recipes/game/vis_qem_mild.json` | P/P/P/P/F | +1.1 | fail: colour,joint_loops | `recipe:recipes/game/vis_qem_mild.json` | 272.1 | P/P/P/P/F | +1.1 | fail: colour,joint_loops | - | `game_vis_qem_mild` | fail: colour,joint_loops |
| shambler | L1 | `recipe:recipes/game/qem_open_boundary.json` | P/F/F/P/F | -26.0 | fail: iou,rake,colour,joint_loops | `recipe:recipes/game/vis_qem_mild.json` | 260.9 | P/F/F/P/F | -30.2 | fail: iou,rake,colour,joint_loops | - | `game_qem_zero_crease` | fail: iou,rake,colour,joint_loops |
| shambler | L2 | `-` | - | - | no_candidate_passed (rc 3) | `-` | 578.2 | - | - | no_candidate_passed (rc 3) | `recipe:recipes/game/voxel_hi_decimate.json` 1000/1000: fail: iou,rake,colour,joint_loops | `game_voxel_proxy` | fail: iou,f1,colour,joint_loops |

## 3. Router selection quality

| router | passed (strict) | returned a failing mesh | rc 3 / timeout / no mesh | cells where a strict-passing arm exists: router passed | same at +.005 colour |
|---|---:|---:|---:|---:|---:|
| `route_k3` | 2/15 | 7/15 | 6/15 | 2/7 | 2/7 |
| `route_k3_main` | 2/15 | 8/15 | 5/15 | 2/7 | 3/7 |

## 4. Plain answer (FYM-M7c, 2026-12-13; numbers only, every number from the tables above or `docs/m6/BENCH_m7_v01.md`)

**Gate line (>= 3/5 props, M6 gate):** not met by any arm. The crate is now scored: the oracle stays at **2/5 props, 7/15 prop-LODs**. The router of current main: **0/5 props, 2/15 prop-LODs strict (3/15 at +0.005)**. The old router: 0/5, 2/15 (2/15).

**Crate (wooden_crate), the last open cell:** only `builtin:game-multipart` (old binary) and `multipart_coverage` (current main, rc-3 best-failing mesh, info only) reach the budget. Both fail IoU, raking and colour on 3/3 LODs (multipart also fails crease F1 on 3/3). Blocking metric: **raking** is the largest miss (multipart: -34x to -42x the 0.001 tie), then IoU (-9.6x to -11.8x the 0.01 margin) and colour (-9.8x to -11.0x the 0.005 floor). Behind it: 63/66 crate meshes of the old pool stall at >= 3.9x budget.

| class (prop) | router, current main | oracle | usable today for |
|---|---|---|---|
| moulded (oil_barrel, cooler_box) | 2/6 strict, 3/6 at +0.005 (barrel L0, L1; barrel L2 at +0.005) | 6/6 | LOD chain, only with a per-prop-LOD recipe pick (the router picks a failing recipe on cooler L0 / L1 and returns rc 3 on cooler L2) |
| weapon (wpn_boat_shotgun_pump) | 0/3 | 1/3 (L0) | LOD0 only |
| character (shambler) | 0/3 | 0/3 | nothing (joint loops / skin weights 3/3; colour 3/3 strict) |
| hard board (wooden_crate) | 0/3 (rc 3, 1273-1409 s) | 0/3 | nothing |

**Jobs not measured:** hero mesh cleanup and collision proxy (this bench measures LOD chains only).

**What is missing, ranked by oracle prop-LODs blocked (strict; one prop-LOD can have several):** colour after the project’s bake 7/15 (5/15 at +0.005); raking / normals 6/15; S1 IoU 5/15; crease F1 4/15; joint loops / skinning 3/15. Router selection on top of that: on the 7 cells where a strict-passing arm exists the current router delivers 2/7 (old: 2/7); it returns rc 3 on 5/15 cells (old: 6/15) and a failing mesh on 8/15 (old: 7/15). Changes old -> new per cell: barrel L2 fail -> pass at +0.005 (`voxel_hi_decimate` instead of `vis_qem_mild`); cooler L1 rc 3 -> failing mesh (raking -2.6x, colour); cooler L0 failing (`qem_balanced`, raking -4.9x) -> failing (`multipart_coverage`, raking -21.2x, IoU); shambler L1 raking -26.0x -> -30.2x; the other 11 cells unchanged.

**How colour reaches the mesh in each arm, and what this bench did NOT measure:**
- Every arm measured here (old pool, multipart, old router, current-main router) gets POSITION-only input (`clean_v01.glb`) and writes geometry only. Colour comes from the project’s pipeline: `xatlas_uv_v03.py` UVs, then Blender `bl_sharp_remesh.py --mode bake` (2048 / 1024 / 512 px diffuse + normal) from the project’s textured `bakeref_v01.glb`, then `bl_render_atlas.py`. the project’s VC references go through the same bake. The colour metric therefore measures the re-bake on our geometry, not fymesher colour transfer.
- Not measured: the attribute-preserving decimate landed on main since 9613979 (`run --attributes`, FYM-A5 seam slide, A6-A8 normal repair). It carries the ORIGINAL UVs and material instead of a re-bake. Under `--attributes` the CLI of 56468d2 accepts only `clean.t210` + `decimate.qem` steps. Voxel / remesh recipes are refused, and those are the recipes behind 4 of the 7 oracle passes.
- Is it measurable with the project’s scorer? Yes for geometry: `score_sharp_v01` reads only V/F. Colour needs one change: skip the bake and give the output GLB straight to `bl_render_atlas.py`. That tool reads the base-colour image and active UV layer of the GLB; this is how M6 measured the project’s pre-baked `VC_L*.glb`.
- Input for such an arm: the project’s `bakeref_v01.glb`, which carries POSITION / NORMAL / TEXCOORD_0, 1 material and 3 images (checked read-only on the crate). Not verified: whether fymesher's GLB writer embeds the base-colour image. If it does not, the next lane must re-attach the source image before rendering.
- Arm for the next lane: 5 props x 3 LODs `fymesher run builtin:decimate --attributes` (and `seam_mode=slide`) on `bakeref_v01.glb` -> game scorer + `bl_render_atlas.py` without the bake = 15 fymesher runs + 15 scorings. **Not run here.**
