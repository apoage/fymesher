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
