# FYM-G2 Bridge Solver Spike (`v01`)

**Goal:** Fill simple, structured gaps $G \subset S$ between already-solved quad regions (a $k$-sided disc with fixed edge counts $n_1 \dots n_k$, an unequal-count annulus band, or a circle-in-grid fillet) using data-driven quad patterns + ILP search + surface-projected relaxation + watertight welding, declining amorphous/complex gaps to voxel/decimate glue.

## 1. Prior Art (Read vs Abstract / Summary)

1. **Pattern-based quadrangulation for $N$-sided patches** — Takayama, Panozzo & Sorkine-Hornung (*CGF / SGP 2014*) [abstract/summary; parent 2013 stroke-network patent `US9349216B2` read via `docs/research/PATENT_TAKAYAMA2013_v01.md`]: canonical patterns for $2 \le N \le 6$ + zero-singularity side padding + small ILPs guarantee all-quad fills minimizing irregular vertices. Note: `US9349216B2` targets user-sketched curve networks, not algorithmic gap bridging between solved meshes.
2. **Data-driven interactive quadrangulation** — Marcias, Takayama, Pietroni, Panozzo, Sorkine-Hornung, Puppo & Cignoni (*ACM TOG / SIGGRAPH 2015*) [abstract/summary]: mines artist-authored quad patch templates into a searchable pattern database indexed by boundary edge flow.
3. **Connectivity editing for quadrilateral meshes** — Peng, Zhang, Kobayashi & Wonka (*ACM TOG / SIGGRAPH Asia 2011*) [abstract/summary]: local graph-level operators (collapse, flip, split) packaged into singularity move/split/merge/cancel edits within minimal local support.
4. **Integer-linear edge-count matching in quad layouts** — Bommes et al. (*SIGGRAPH 2009* MIQ); Campen, Bommes & Kobbelt (*SIGGRAPH Asia 2015* Quantized Global Parametrization); Lyon, Campen & Kobbelt (*2021* Constrained T-Mesh Quantization) [abstracts/summaries]: global Diophantine/ILP interval quantization across multi-patch seams to prevent T-junctions; inspires our odd-parity neighbor `+1` edge request protocol.
5. **Paving** — Blacker & Stephenson (*IJNME 1991*) [abstract/summary]: advancing-front quad layering from arbitrary boundaries; strong boundary alignment, but interior front-collision rules yield more pole clusters than global pattern ILPs on small $k$-gons.
6. **Blender BMesh `fill_grid` & `bridge_edge_loops` + Practitioner Vocabulary (`topologyguides.com`)** [docs/web summaries; Blender 5.3.0 directly benchmarked below; web text treated strictly as data]: `fill_grid` maps even loops via Coons-style grid interpolation (fails on odd perimeters, distorts on unequal sides); `bridge_edge_loops` bridges unequal loops by injecting triangle fans (27–162 tris in our tests) instead of artist quad reducers (`3-to-1`, `4-to-2` 2-pole diamond, `5-to-3`, `2-to-1`, `circle-in-grid`, cylinder grid cap).

## 2. Prototype Architecture (`scripts/spikes/bridge/`)

- **`patterns.py`** (pure NumPy/SciPy): Declarative `PATTERN_CATALOG` (22 patterns) + parametric generators returning manifold CCW `PatchMesh` objects with bijective Tutte/polar UV and explicit pole audits: regular `grid_4`, `annulus_equal`, density-aware `annulus_reduced`, reducers (`reduce_3_to_1`, `reduce_3_to_1_minpole`, 2-pole diamond `reduce_4_to_2`, `reduce_5_to_3`, `reduce_2_to_1_quad`, odd `reduce_2_to_1_tri`), $k$-gons (`lens_2`, `tri_3_0`, `tri_3_collar`, `quad_4_diamond`, `quad_4_collar`, `pent_5_0`, `pent_5_split`, `hex_6_2pole`, `hex_6_1pole`, `hex_6_split`), `circle_in_grid`, `circle_cap_grid`, plus universal `pad_side`, `wrap_collar`, and `pillow_disc`.
- **`search.py`** (pure NumPy/SciPy `scipy.optimize.milp` HiGHS): Simplicity decline gate ($g > 0$, $b > 2$, $k > 6$, area $> 45\%$, disc normal spread $> 115^\circ$, $|\int K| > 2.2\pi$, ratio $> 8:1$) -> lexicographic search minimizing `(n_tris, n_degen, has_val6+, welded_poles, boundary_defects, distortion)` -> exact 1-triangle odd-parity repair + optimal neighbor `+1/-1` edge request.
- **`embed.py` & `weld.py`**: Floater MVC 2D parameterization + inverse barycentric lift for disc submeshes, harmonic-radial polar lift for `circle_in_grid`, 3D graph-harmonic init for curved annuli, face-normal pre-orientation, quad-centroid-aware tangential Laplacian relaxation with exact reprojection onto $S$ (`libigl` + NumPy fallback), and watertight welding verifying 0 boundary seam gaps, 0 non-manifold edges, and 0 T-junctions.

## 3. Test Results

### (a) Synthetic Unit Cases (22 Patterns Planar / Sphere / Cylinder + 4 Decline Gates vs Blender 5.3.0)

| Case (sides, surface) | Ours pattern | Q / T | Poles | SJ mean | Flip | Blender (`op`: status) | Bl +Q / +T | Bl SJ |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `grid_4` `[4,3,4,3]` (planar / sph) | `grid_4` | 12–16 / 0 | 0 | 1.000 / 0.987 | 0 | `grid_fill`: ok | 12–16 / 0 | 1.000 / 0.986 |
| `reduce_3to1` `[3,2,1,2]` (planar) | `reduce_3_to_1` | 7 / 0 | 4 | **0.866** | 0 | `grid_fill`: ok | 4 / 0 | 0.386 |
| `reduce_3to1` `[3,3,1,3]` (cyl) | `reduce_3_to_1_minpole` | 6 / 0 | **2** | **0.783** | 0 | `grid_fill`: ok | 6 / 0 | 0.534 |
| `reduce_4to2` `[4,3,2,3]` (pln / cyl) | `reduce_4_to_2` | 9 / 0 | **2** | **0.929 / 0.921** | 0 | `grid_fill`: ok | 9 / 0 | 0.628 / 0.630 |
| `reduce_5to3` `[5,3,3,3]` (planar) | `reduce_5_to_3_minpole` | 12 / 0 | **2** | **0.938** | 0 | `grid_fill`: ok | 12 / 0 | 0.704 |
| `reduce_2to1_quad` `[2,1,1,2]` (pln) | `reduce_2_to_1_quad` | 3 / 0 | **2** | **0.795** | 0 | `grid_fill`: ok | 2 / 0 | 0.447 |
| `reduce_2to1_odd` `[2,2,1,2]` (pln) | `grid_4+tri_pad` | 2 / **1** | 1 | **0.841** | 0 | `grid_fill`: **noop** | 0 / 0 | 0.000 |
| `lens_2` `[4,4]` (sphere) | `lens_2` | 7 / 0 | **2** | **0.764** | 0 | `grid_fill`: ok | 4 / 0 | 0.707 |
| `tri_3_0` `[4,5,3]` (pln / sphere) | `tri_3_0` | 11 / 0 | **1** | **0.885 / 0.869** | 0 | `grid_fill`: ok | 9–5 / 0 | 0.493 / 0.245 |
| `pent_5_0` `[4,3,4,3,4]` (pln / sph) | `pent_5_0` | 16 / 0 | **1** | **0.953 / 0.959** | 0 | `grid_fill`: ok | 14–20 / 0 | 0.688 / 0.747 |
| `hex_6_2pole` `[3,2,2,3,2,2]` (pln/sph) | `hex_6_2pole` | 8 / 0 | **2** | 0.872 / 0.865 | 0 | `grid_fill`: ok | 10–12 / 0 | 0.860 / 0.912 |
| `annulus_equal` `[12,12]` (cyl) | `annulus_equal` | 24 / 0 | 0 | 1.000 | 0 | `bridge_loops`: ok | 36 / 0 | 1.000 |
| `annulus_reduced` `[16,12]` (pln/cyl) | `annulus_reduced` | 42 / **0** | 4 | 0.748 / 0.834 | 0 | `bridge_loops`: ok | 56 / **28** | 0.898 / 0.886 |
| `annulus_odd` `[15,12]` (cyl) | `annulus_reduced` | 40 / **1** | 3 | 0.835 | 0 | `bridge_loops`: ok | 54 / **27** | 0.879 |
| `circle_in_grid` `[3,3,3,3,16]` (pln) | `circle_in_grid` | 54 / **0** | 8 | 0.635 | 0 | `bridge_loops`: ok | 56 / **28** | 0.677 |
| `circle_cap_cyl` `n=12` (planar) | `circle_cap_grid` | 21 / 0 | 4 (int) | **0.920** | 0 | `grid_fill`: ok | 9 / 0 | 0.771 |

All 22/22 synthetic cases achieved **0 flipped faces, 0 non-manifold edges, 0 T-junctions**; all 4/4 decline gates (`genus=1`, `k=7`, `area_share=0.65`, `normal_spread=145°`) cleanly declined to `voxel_or_decimate_glue`.

### (b) 300 Random $k$-Sided Holes ($k=2..6$, side counts $1..12$, 60/class)

| $k$ | Success (even / odd-1tri) | Even poles mean vs bound | Exact-opt rate | 2D SJ mean | Flipped | Mean ms |
|---:|---|---:|---:|---:|---:|---:|
| 2 | **60/60** (23/23, 37/37) | **2.00** vs 2.00 | **100.0%** | 0.774 | 0 | 4.3 |
| 3 | **60/60** (34/34, 26/26) | 3.76 vs 1.76 | 47.1% | 0.806 | 0 | 15.6 |
| 4 | **60/60** (34/34, 26/26) | **2.35** vs 2.00 | **82.4%** | 0.874 | 0 | 60.8 |
| 5 | **60/60** (34/34, 26/26) | 2.79 vs 1.00 | 14.7% | 0.875 | 0 | 1213.1 |
| 6 | **60/60** (26/26, 34/34) | 4.35 vs 2.00 | 26.9% | 0.822 | 0 | 622.8 |
| **All** | **300/300 (100.0%)** | — | — | **0.830** | **0** | — |

*Valid* / *Flipped 0* in (b) are the worker's own five 2-D pattern flags: side counts, 0 non-manifold edges, 0 duplicate directed edges, 0 flipped, 0 or 1 triangle. Not checked there: Euler characteristic, connectivity, vertex-manifoldness, the 3-D embed and the weld — two disjoint squares (as annulus `[4,4]`, Euler 2) and two squares sharing a corner (as disc `[1,1,1,1]`) pass that function; none of the solver's 740 patches does. Re-measured with independent checks (Euler 1, one component, one boundary loop, vertex-manifold): 300/300 on the worker's seed and 300/300 on a new seed; the 3-D stage the claim did not test (embed, relax, weld; 4 x 300) passes 1199/1200 by the worker's flags, with the boundary welded vertex-for-vertex 1200/1200 (re-measured, review R2).

### (c) Real Cross-Lane Joins (`fymesher bench-score`, 100k samples, vs K1 / T1 / QuadriFlow / Blender)

| Real Join (model) | Gap / Loops | Ours full (Q/T, WT, TJ, SJ, `mean_vis`, `haus_vis`, IoU) | Baseline 1 (K1 / T1 / QF) | Blender `bridge_loops` (+Q/+T, `mean_vis`, SJ mean (neg)) |
|---|---|---|---|---|
| **Rings 1a** (`crane_spot`) | 10 red (`80->36`) | 2298Q/0T, **WT, TJ=0**, SJ `0.774` (44), **`0.00133`**, `0.0214`, `0.971` | K1: 2956Q, SJ `0.858`, `0.00136`, `0.0324`; **QF**: 2327Q, SJ `0.967`, `0.00053` | +348Q / **+116T**, `0.00140`, `0.789` (39) |
| **Rings 1b** (`armadillo`) | 10 red (`64->36`) | 2255Q/0T, **WT, TJ=0**, SJ `0.758` (31), **`0.00311`**, `0.0754`, `0.872` | K1: 3137Q, SJ `0.868`, `0.00360`, `0.0893`; **QF**: 2401Q, SJ `0.929`, `0.00138` | +300Q / **+100T**, `0.00312`, `0.761` (30) |
| **Template 2** (`lincoln_mask`) | `[96, 66]` band | 1450Q/2910T (+309Q/**0T** bridge; 32 of the 309 band quads flipped, SJ min `-0.986`), **WT, TJ=0**, SJ `0.772` (37), **`0.00193`**, `0.967` | T1 explained face only: `0.06520`, IoU `0.217` (a partial mesh — 22.8 % of the surface covered, 96 open edges; not a stitched baseline) | +324Q / **+162T**, `0.00205`, `0.839` (15) |
| **Structure 3** (`box_boss_r2`) | `(3,3,3,3)->16` | **365Q/0T**, **WT, TJ=0**, SJ **`0.945`** (0), **`0.00145`**, `0.0246`, `0.919` | Clean 2-term fillet without boolean sliver triangles | +56Q / **+28T**, `0.00157`, `0.955` (0) |

Re-measured from the stored `benchmark.json` (review R2): on the same complete `lincoln_mask` mesh ours `0.001935` vs Blender's bridge `0.002047` is **1.06x** (Blender/ours 1.058); the **33.7x** compares the stitched mesh with the template alone, a partial mesh covering 22.8 % of the surface with 96 open edges — not two stitched meshes. "0 bridge tris" holds for the band only: by the worker's own stored metric 32 of the 309 band quads are flipped after embed + relax (SJ min `-0.986`, mean `0.420`) and the band is welded without a further relax; the final mesh is 1450 quads + 2910 triangles (33 % quads) with 37 negative-SJ quads vs Blender's 15. The table had compared the real joins with Blender on `mean_vis` and triangle count only: Blender's joined meshes have the higher mean `SJ` on all four joins (`0.789 / 0.761 / 0.839 / 0.955` vs `0.774 / 0.758 / 0.772 / 0.945`) and fewer or equal negative-SJ quads (`39 / 30 / 15 / 0` vs `44 / 31 / 37 / 0`); on `mean_vis` the Blender/ours ratio is `1.050 / 1.003 / 1.058 / 1.081`.

## 4. Blunt Verdict

- **Which gaps this solves:** Local, low-genus ($g=0, b \in \{1,2\}$) structured gaps between solved quad meshes: $k$-sided holes ($k \le 6$), CAD `circle_in_grid` fillets (`box_boss_r2`: 100% quads, `SJ=0.945`, 0 tris vs Blender's 28 tris), and template-to-remainder bands (`lincoln_mask`: `mean_vis` `0.00193` vs `0.00205` for Blender's bridge on the same complete mesh, 1.06x — the 33.7x is against the template alone; 0 bridge tris vs Blender's 162 tris, but 32 of the 309 band quads flipped). Outperforms Blender `fill_grid` dramatically on asymmetric $k$-gons/reducers and odd parity (where Blender fails), and eliminates Blender `bridge_edge_loops`'s 28–162 injected triangles across every unequal-loop join while matching or beating it on `mean_vis` (Blender/ours 1.003–1.081) — not on `SJ`: Blender's joined meshes have the higher mean `SJ` and fewer or equal negative-SJ quads on all four joins (re-measured, review R2).
- **Which gaps MUST go to voxel / decimate glue:** Non-zero genus cavities ($g > 0$), multi-boundary patches ($b > 2$), $>6$-sided complex boundaries, gaps $>45\%$ of area, high-curvature blobs ($>115^\circ$ disc normal spread or $|\int K| > 2.2\pi$), and seams with severe anisotropic edge-length ratios ($>5\times$) unless isotropically remeshed first (anisotropic QEM seams drifted $>100$ mm out of phase on Lincoln before we added isotropic `--target-edge` remesh + edge-length-guided reducer placement).
- **Does it fix the K1 ring mesher's distribution problem?** **Partially, not completely.** Replacing monotonic $n_L + n_R$ accumulation with annulus reducers cut quad count **22–28%** (`2956->2298` on Spot, `3137->2255` on Armadillo) while improving `mean_vis` (`-2%` to `-14%`), `haus_vis` (`-16%` to `-34%`), and `sil_iou_min`. However, inserting 10 local reducer bands across narrow Morse saddle necks doubled irregular vertices (`104->238`, `112->234`) and lowered `sj_mean` (`0.858->0.774`, `0.868->0.758`), leaving ring-meshing still **2.2–2.5x behind QuadriFlow** on `mean_vis`. Fixing K1 fully needs global quantized layout edge-count matching + bilateral mirroring (or emitting K1's rings as `guides.json` into M4 `quad.route_a`).
- **Cost & smallest next lane:** Python pattern search runs in `4–60 ms` for $k=2..4$ (mean `0.6–1.2 s` for ILP $k=5..6$, the `Mean ms` column of (b) — a mean, not a bound: `[1,12,12,12,12]` took `3.9 s`, `15.3 s` under load; re-measured, review R2); surface projection + relaxation takes `0.1–0.6 s` per gap. Smallest production Rust lane: **`stitch.bridge`** (~700 LOC `ModuleKind::Transform` implementing `grid_4`, `4-to-2`/`3-to-1` density-aware `annulus_reduced`, `circle_in_grid`, `tri`/`pent`/`hex` cores, and tangential reprojection), placed in `recipes/tree/bridge_tree.json` directly downstream of `template.head` (L9/L10 stitch) and `structure.emit` (fillet joins), with complex gaps falling back to `builtin:remesh-quad-dominant` / `voxel`.

## 5. Visual Sheets (`out/bridge_v01/`, all `< 600 KB`)

- `synth_reducers_sheet.jpg`, `synth_kgons_sphere_sheet.jpg`, `synth_annulus_circle_sheet.jpg`
- `real_rings_crane_spot_sheet.jpg`, `real_rings_armadillo_sheet.jpg`, `real_template_lincoln_stitch_sheet.jpg`, `real_structure_box_boss_fillet_sheet.jpg`
