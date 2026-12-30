# RATE_DISTORTION_v01: every output scored as error against TOTAL bits (mesh + UVs + maps)

Lane FYM-RD1, 2026-12-15. Measurement lane: scripts + docs only, no product code. Harness: `scripts/rd/`.
Results (not tracked): `out/rd_v01/{rows.json, curves_<model>.png, summary.md, view/*.blend}`.

The owner's frame: retopology plus a baked texture is a compression problem with information split over layers
(triangles, UVs, colour / normal / height maps). This note puts every layer on ONE axis, bits, and asks which way of
spending them gives the least rendered error.

## 1. Method (choices and rationale where the three BK1 research notes differ)

**Rate, measured by real encoders, never face counts** (`scripts/rd/rate.py`):

| layer | R_gpu (resident, the primary x-axis) | R_disk (download, second x-axis) |
|---|---|---|
| vertices + UVs | interleaved quantised records: position 3 x u16 over the AABB + 2 pad bytes, normal snorm8 x 4, UV 2 x u16 over the UV AABB (vertex colour RGBA8 for arm f), after welding records that quantise identically (seams with a different UV stay split, so UV seams COST bytes) | Draco (edgebreaker, 14-bit quantisation, level 7) via DracoPy; meshoptimizer `encode_vertex_buffer` + `encode_index_buffer` + zstd 19 reported as a column |
| indices | u16 up to 65,536 vertices, else u32 | (inside the codec above) |
| base colour, metal-rough / ORM, emissive | BC7, every mip level counted block by block (16 B per 4x4 block) | KTX2 UASTC level 2 + zstd 18 with mips (KTX-Software 4.4.2 `ktx create`); PNG as upper bound column |
| tangent normal | BC5 (16 B per block) | KTX2 UASTC `--normal-mode` + zstd 18 |
| separate occlusion, height | BC4 (8 B per block) | KTX2 UASTC (R8) + zstd 18 |
| height scale, vertex-colour factors | 4 / 8 bytes | same |

Choices: GPU bits are the primary axis because they are what a game LOD costs at run time and they are exact (all
three notes list them; FYM-BK1g wants the wire rate first: we draw both). Maps are encoded AND decoded (etcpak encoder,
texture2ddecoder decoder) so block artefacts enter the distortion (FYM-BK1g's protocol; the other two only count
bytes). Draco is the download mesh codec because it was the smaller of the two installed codecs (water bottle source:
Draco 6.8 KB, meshopt + zstd 23.8 KB, measured with `rate.mesh_rate`); both are in rows.json.

**Distortion, after decode, as a tuple** (`scripts/rd/_blender_rd_render.py` + `run_rd.score`): the FYM-A3 / B3
evaluation scene of `scripts/bake/study/_blender_study.py` (EEVEE 16 samples, 768 px, Standard view transform, grey
studio world, camera fitted to the SOURCE bounding box), 12 Fibonacci-sphere views x 3 light rigs (rig 0 = the
study's 4-sun studio rig; rig 1 = one grazing sun at 12 deg elevation with a dim world, exposes relief; rig 2 = a
top-back key + front fill, specular / rim). Measures: PSNR (the FYM-A3 definition of `scripts/bake/study/metrics.py`:
composited over grey, masked to the union of the silhouettes) mean and worst view over the 36 images, and per rig;
FLIP (NVIDIA `flip-evaluator` 1.7, LDR) masked to the same union, mean and worst view; silhouette IoU mean and min;
`fymesher bench-score` (visible-weighted two-sided distance `mean_vis` / `haus_vis`, `normal_dev_vis_deg`) per mesh.
The proposed 48 views were cut to 12 x 3 rigs = 36 images, the brief's minimum, to limit FLIP runtime.

**Arms** (each on the same model, the same budgets; grid F x S, each arm keeps its lower convex hull):
a keep-UV decimate (`fymesher run`, the make_lods keep-uv recipe: clean.t210 + decimate.qem seam_mode slide) + the
source maps box-resized to S; b `fymesher decimate` + Blender Smart UV + `scripts/bake/bake.py` (5-map PBR bake at
1024 px, margin 16 px; smaller S are 2x2 box mips of the bake); c `fymesher quad` at the budget (one run per budget,
see 4.) + Smart UV + bake; d `scripts/structure/run.py --decline-exit` (function search) + Smart UV + bake, exit 10 =
an empty cell; e b's mesh and UVs + a height map instead of the normal map, rendered with Simple subdivision (the
level whose triangle count is closest to S^2 / 2, at most 1.5 M) + Displace along the smooth normal; f a's mesh with
the source base colour sampled per vertex (COLOR_0), no maps.

**Height map for arm e** (`scripts/rd/_blender_rd_disp.py`): no ray caster of our own: three Cycles EMIT bakes with
float images: the high's world position at the selected-to-active hit (cage = 2 % of the diagonal, the bake.py
`--cage auto` rule), the low's own position and its smooth normal. h = (P_high - P_low) . N_low, gutter by the same
8-neighbour propagation as bake.py, 8 bit centred at 128, scale = max |h|.

**Hull and budgets** (`scripts/rd/hull.py`): the operational RD curve of an arm is the lower convex hull of its
(rate, distortion) points: the points a Lagrangian search min D + lambda R reaches for some lambda (Shoham and
Gersho 1988). Per pre-registered budget (64 .. 8192 KiB R_gpu, 6 geometric steps) the best point under the budget is
taken per arm and over all arms.

## 2. Related work (records verified on Crossref / DataCite, 2026-12-15)

| work | record | what it says for this frame |
|---|---|---|
| Tian, AlRegib, "BaTex3: Bit Allocation for Progressive Transmission of Textured 3-D Models" | IEEE TCSVT 18(1):23-35, 2008, doi:10.1109/tcsvt.2007.903319 | bit allocation between mesh and texture by a rendered-quality measure: the first-order idea of this harness |
| Yang, Lee, Kuo, "Optimized mesh and texture multiplexing for progressive textured model transmission" | ACM MM 2004, 676-683, doi:10.1145/1027527.1027683 | a rate-distortion surface over (mesh level, texture level); texture refinement can raise the joint error when the mesh is too coarse |
| Shoham, Gersho, "Efficient bit allocation for an arbitrary set of quantizers" | IEEE Trans. ASSP 36(9):1445-1453, 1988, doi:10.1109/29.90373 | the convex-hull / Lagrangian allocation over a discrete set of operating points used in `hull.py` |
| Caillaud, Vidal, Dupont, Lavoué, "Progressive compression of arbitrary textured meshes" | CGF 35(7):475-484, 2016, doi:10.1111/cgf.13044 | interleaves geometry and texture refinements by rendered Delta D / Delta R |
| Portaneri, Alliez, Hemmer, Birklein, Schömer, "Cost-driven framework for progressive compression of textured meshes" | ACM MMSys 2019, 175-188, doi:10.1145/3304109.3306225 | the RD curve as a staircase over decimation, quantisation and texture reduction |
| Hasselgren, Munkberg, Lehtinen, Aittala, Laine, "Appearance-Driven Automatic 3D Model Simplification" | EGSR 2021 (DL-only track), 85-97, doi:10.2312/sr.20211293 | joint mesh + map optimisation by rendered appearance at a FIXED budget (one point, not a curve) |
| Nehmé, Delanoy, Dupont, Farrugia, Le Callet, Lavoué, "Textured Mesh Quality Assessment: Large-scale Dataset and Deep Learning-based Quality Metric" | ACM TOG 42(3), 2023, doi:10.1145/3592786 | subjective data on geometry + texture compression distortions; a learned metric (not used here) |
| Andersson, Nilsson, Akenine-Möller, Oskarsson, Åström, Fairchild, "FLIP: A Difference Evaluator for Alternating Images" | Proc. ACM CGIT 3(2), 2020, doi:10.1145/3406183 | the image metric used (flip-evaluator, BSD-3-Clause) |

Article numbers of the two ACM journal records were not returned by Crossref (not verified).

## 3. Results

Run 2026-12-15/16, CLI `fymesher-85455b8` (no release CLI of main's crates existed; the newest was used), Blender
5.3.0. Pre-registered set (hand-back, before the first run): khr-water-bottle, khr-lantern, khr-boombox (textured PBR
props, CC0-1.0), si-helen-keller-bust (dense scan, 150k faces, CC0-1.0), abc-00000050 (CAD, MIT), arena-trellis-sweatshirt
(generated, MIT). 380 candidates, all scored; tables and plots in `out/rd_v01/summary.md` / `curves_<model>.png`.

**Winner per R_gpu budget by FLIP mean** (arm, faces, map side; `-` = no candidate fits):

| model | 64 KiB | 169 | 446 | 1176 | 3104 | 8192 |
|---|---|---|---|---|---|---|
| khr-water-bottle | f 4000 | a 4510 S128 | a 4510 S256 | a 4510 S256 | a 4510 S512 | a 4510 S1024 |
| khr-lantern | f 1172 | b 1000 S128 | a 5394 S256 | a 5394 S256 | a 5394 S512 | a 5394 S1024 |
| khr-boombox | f 3999 | a 3999 S128 | a 6036 S256 | a 6036 S256 | a 6036 S512 | a 6036 S1024 |
| si-helen-keller-bust | f 4000 | e 999 S256 | a 15999 S256 | a 15999 S512 | a 15999 S1024 | a 149999 S1024 |
| abc-00000050 (clay) | a 1000 | a 4000 | a 16000 | a 44694 | a 44694 | a 44694 |
| arena-trellis-sweatshirt | e 300 S128 | a 4000 S128 | a 16000 S256 | a 50802 S512 | a 50802 S1024 | a 50802 S1024 |

What the curves say:
- **Keep the source's own UVs when the source has good ones.** Arm a (keep-UV decimate + the source maps resized)
  is on top at every budget >= 446 KiB on all six models. Its cost against the best arm is 0 there; the re-bake (b)
  costs +0.010..+0.055 FLIP at equal bits (446..8192 KiB). Caveat that favours a: the reference is the source with the SAME UVs, so a's
  only loss is texture resolution, while b / c / e resample through a second parameterisation (Smart UV) and pay for
  its seams: on khr-water-bottle at 4,000 faces the Smart-UV mesh costs 152 KiB against 58 KiB for the keep-UV mesh
  (`rate.mesh_rate`, more split vertices).
- **Re-bake wins only where reduction is deep:** khr-lantern at 169 KiB (b 1000 faces S128, FLIP 0.0985 vs a 0.1369).
- **Displacement (e) wins at the very low end on the scan and the generated mesh** (bust 169 KiB: e 999 faces + 256 px
  height, 0.1076 vs a 0.1096; sweatshirt 64 KiB: the only arm besides c that fits), and is worst-but-one on the props,
  where sharp edges become streaks (an 8-bit height cannot hold a step).
- **Vertex colour (f) wins 64 KiB** on the three props (the only arm that fits) and on the scan; on the scan it trails the best
  arm by 0.038 FLIP at 446 KiB and 0.009 at 3104 KiB (f 16000 faces against a 15999 faces + maps).
- **CAD (clay, no colour): maps never pay.** Decimation alone reaches FLIP 0.0012 at 67 KiB; the best normal-map point
  (b) stays at 0.0123 or worse at any budget.
- **Quad (c) is never on the overall hull**; **the function search (d) declined (exit 10) on 5 of 6 models** and on
  khr-lantern emits a wrong shape (post and beam missing, the base repeated three times; FLIP 0.36..0.39 at every
  budget).
- **Crossover triangles -> texels:** on the three props the winner's map share is 0.57-0.65 at 169 KiB and 0.93-0.99 at
  >= 3 MiB (the mesh is already a 4.5-6k-face game asset: 65-96 KiB). On the scan / generated mesh it stays 0.2-0.65:
  their winners spend 278-816 KiB on triangles.

Renderer-free proxy: `scripts/attrs/tex_err.py` PSNR ranks the keep-UV rows WITHIN a model (Spearman 0.81-0.94 against
rendered PSNR / -FLIP on four models) but not across models (pooled 0.31-0.34, n = 88); it has no base-colour texture
to read on the scan.

Cost of one evaluation: bake 7-30 s mean per model (bake.py, 1024 px, 5 maps), render 3.7 s median per candidate
(36 images, EEVEE, GPU), scoring 11 s median per candidate (FLIP dominates; cropped to the mask box + 48 px, identical
values to the full frame on 36 sampled images). The full run took about 4 h wall clock on a shared machine.

Gaps: no BC6H / ASTC / ETC1S comparison (UASTC only for KTX2); no Graphics-LPIPS; arm e's geometric distance is not
measured (bench-score runs on the undisplaced base); the reference's occlusion maps are not rendered by Blender's
importer but are counted as rate (they ship).
