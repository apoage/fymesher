# FYM-S2 Structure Spike v03: From Found Functions to Game-Ready Meshes

Date: 2026-12-10. experiment `S2` (merged `a7a1e54`, `FYM-S1b`). Prototype scripts (Python + `manifold3d 4.0` + `trimesh` in `$TMPDIR/venv`, zero Rust edits): `scripts/spikes/structure/{emit_mesh,widened,structure_arm,run_s2,blender_baseline,render_sheets}.py`. Full CSVs + 21 wire-over-shaded contact sheets (`76-110 KB < 600 KB`): `out/structure_v01/`.

## 1. Blunt Verdict

**Function emission wins decisively (2x-105x lower `mean_vis`, +0.06..+0.32 `sil_iou_min`, 10x-50x sharper normals) on noisy/rounded/voxelized analytic shapes at low budgets (`<= 0.25%` and `min`) — and loses on clean authored CAD and low-coverage multi-part real assemblies.**

- **Synthetic (15 objects x r0/r2/r4 x 3 budgets = 675 cells, 0 failures, scored vs CLEAN DESIGN)**:
  - On the 11 exact-program objects at `min` ("as few tris as the program needs"): **10/11 wins at r0** (median **9.34x** better `mean_vis`, max **894x**; **6.69x** even vs noisy input), **9/11 wins at r2** (median **5.95x**, max **105.1x** on `double_shell` 12t, **40.6x** `blind_pocket` 28t, **25.6x** `box` 20t, **24.8x** `two_boxes` 28t, **8.4x** `box_boss` 76t), and **8/11 wins at r4** (median **1.84x**, max **43.2x**). At `r2 0.25%`: **7/11 wins** (median **2.68x**). Emitting the found function de-rounds and denoises back to the true design while QEM/voxel/Blender preserve the rounded noisy mush.
  - **Stones (`stone`, `stone2`) & `taper_hex`**: 0 accepted terms everywhere (the S1b fidelity gate rejects stones; adding the S1b `|draft_vox| <= 2.0` gate eliminates the `taper_hex` FP completely). All 27 cells cleanly equal the `voxel` fallback (`1.00x`, `bnd=0`).
  - **Where synthetic loses**: (1) `fillet_box` (no fillet term -> sharp box loses 0.15-0.88x); (2) `sphere` (smooth crease-free surface: inscribed geodesic sphere has sagitta bias vs QEM -> 0.16-0.38x); (3) `cylinder` r2 (blur insets caps by 3.1h -> 0.37-0.89x); (4) `double_shell` at 1%/0.25% (buried inner shell dropped raw explained share to 71% < 92%, triggering hybrid residual that re-added inner faces — proves explained share must measure **visible exterior** surface only).
- **Real gallery models (4 CAD/hard-surface + 2 negative controls x 3 budgets = 90 cells, 200k samples, 0 failures)**:
  - **Negative controls (`nerdy_bear` organic, `lincoln_mask` scan)**: 0% explained, 0 false positives across all widened detectors -> cleanly falls back to `voxel` (`bnd=0`, `sliv=0.0%`).
  - **Real surface explained**: `gopro_clamp` **84.4%** (5 extrusions), `drill_press` **6.6%** (8 analytic parts: 1 revolve, 1 box, 5 cyl, 1 extrusion), `flight_helmet` **0.6%** (1 box stand), `deltic_engine` **0.0%** analytic (but **39.1%** input tris repeated across 23/24 parts!).
  - **Why real models mostly lost**: (1) `gopro_clamp` is *already clean sharp CAD* — plain `decimate` gets `mvis=0.00023` (1%) / `0.00064` (min) while structure's 5 grid-fitted extrusions omit 15.6% rounded bolt ears/holes (`0.00183` / `0.00393`, 0.13-0.16x); (2) `drill_press` 6.6% analytic coverage spent 300t on shafts/column and starved the 93.4% cast housing (`0.06999` at 0.25%); (3) `deltic_engine` instanced repeated *hidden interior* pistons/rods (39.7% hidden interior) at 1% instead of culling hidden parts first (`0.00709` vs `voxel 0.00400`); (4) `flight_helmet` **beat every baseline at 1%** (`0.00722` vs `voxel 0.00772`, crisp 12-tri base box; QEM/Blender stalled 1.2-1.9x over budget) and edged `voxel` at 0.25% (`0.02481` vs `0.02585`).
- **Runtime (Python prototype)**: cold analysis + emit median **36.5 s** (syn, max 136 s on 230k `double_shell`) / **36.6 s** (real, max 119 s on 150k `lincoln_mask`); warm LOD re-emit median **1.23 s** (syn) / **2.69 s** (real).

## 2. Emit, Budget Split & Residual Rules (`emit_mesh.py`, `structure_arm.py`)

| Term | Topology rule | Tri formula | Budget / LOD scaling |
|---|---|---|---|
| `box` | Exact cuboid (`Manifold.cube`) | `12` (fixed) | Fixed (never wastes tris subdividing flat faces) |
| `cyl` / `cone` | `n`-gon caps + `n` side quads | `4n-4` (frustum) / `2n-2` (pointed) | Even `n in [8, 96]` from visible curved area; halves per LOD |
| `sphere` | Geodesic sphere (`Manifold.sphere`) | `n^2 / 2` (`n` mult of 4) | `n = clamp(4*floor(sqrt(2*b_i)/4), 8, 64)` |
| `extrusion` | MDL 2D curve fit (`fit_curve`) + `CrossSection.extrude` | `4m - 4` (`m` profile verts) | Lines stay 1 segment w/ sharp corners; arcs by chord-error `delta_i` bisection |
| `revolve` | DP-simplified `(r, z)` profile + `Manifold.revolve` | `~2 * m_seg * n` | Even `n in [8, 64]` from visible area; halves per LOD |
| `planar_proxy` | MDL 2D outline + holes (`extrude` slab or `triangulate`) | `4m - 4` (slab) / `m - 2` (open) | Lines fixed; arcs by chord-error `delta_i` |

- **Budget split**: fixed-topology terms take `T_fixed`. Remaining curved budget `B_curved = floor(B / alpha_bool) - T_fixed` (`alpha_bool = 1.20` for `K > 1` Boolean seams) splits across curved terms proportionally to **visible curved area** `A_i * exposed_frac_i`. In `min` mode, flat terms get exact minimum and curved terms use `n = 12` (`8` if `r < 0.12*diag`).
- **Exact Booleans & contacts**: left-to-right `manifold3d` (`add: +`, `sub: -`) removes interior faces and guarantees watertight output (`bnd=0`). Before union, ADD axial ends touching `acc` extend `min(2.5h, 0.25L)` inward into `acc`; before difference, SUB air-facing faces extend `2.5h` outward into air (eliminates coplanar film/slivers). A tiny `simplify(1e-4 * diag)` cleans micro-slivers.
- **Residual & fallback**: explained share `< 5%` or 0 terms -> direct `fymesher voxel` (closed) or `decimate` (open), reported as `all_residual_fallback`. Explained `>= 92%` (or `>= 60%` at `min`) -> `program_only`. Between 5-92% -> emit program + cook unexplained faces/components with `fymesher` and join. Clean CAD meshes (`flat_share >= 0.28`) use dense area-uniform surface samples for fidelity (not sparse `cKDTree(V)`, which broke `gopro_clamp` until fixed).

## 3. Benchmark Results

### 3.1 Synthetic Set vs CLEAN DESIGN (r2, 0.2% noise; baselines at `min` get exact structure tris)

| Object (r2) | 1% struct / best base (`mvis`, tris) | 0.25% struct / best base (`mvis`, tris) | `min` struct (`tris, mvis, iou, ndev`) | `min` best base (`arm, mvis, iou, ndev`) | `min` gain (vs des / in) |
|---|---:|---:|---|---|---:|
| `box` | **0.00054** (20t) / 0.00103 (940t vox) | **0.00054** (20t) / 0.00186 (234t vox) | 20t, **0.00054**, 0.993, 0.2° | vox, 0.01388, 0.825, 8.1° | **25.6x** / 12.2x |
| `cylinder` | 0.00310 (572t) / **0.00115** (788t vox) | 0.00397 (140t) / **0.00259** (196t vox) | 68t, 0.00691, 0.937, 6.6° | vox, **0.00616**, 0.920, 10.1° | 0.89x / 0.90x |
| `box_boss` | **0.00056** (408t) / 0.00110 (1088t vox) | **0.00060** (124t) / 0.00227 (272t vox) | 76t, **0.00075**, 0.987, 1.4° | vox, 0.00633, 0.879, 9.6° | **8.41x** / 4.73x |
| `two_boxes` | **0.00080** (28t) / 0.00119 (1090t vox) | **0.00080** (28t) / 0.00226 (272t vox) | 28t, **0.00080**, 0.986, 1.2° | vox, 0.01980, 0.762, 16.8° | **24.8x** / 13.9x |
| `hex_prism` | 0.00315 (32t) / **0.00132** (680t vox) | 0.00315 (32t) / **0.00245** (170t vox) | 32t, **0.00315**, 0.969, 5.1° | blc, 0.01475, 0.808, 15.5° | **4.68x** / 4.05x |
| `sphere` | 0.00268 (412t) / **0.00056** (972t vox) | 0.01448 (100t) / **0.00231** (242t vox) | 100t, 0.01448, 0.911, 10.7° | vox, **0.00547**, 0.961, 10.6° | 0.38x / 0.38x |
| `l_extrusion` | **0.00125** (68t) / 0.00187 (606t vox) | **0.00125** (68t) / 0.00335 (152t vox) | 68t, **0.00125**, 0.981, 1.5° | vox, 0.00669, 0.902, 7.3° | **5.34x** / 3.09x |
| `double_shell` | 0.01137 (2242t hyb) / **0.00071** (vox) | 0.01122 (560t hyb) / **0.00101** (vox) | 12t, **0.00032**, 0.996, 0.0° | vox, 0.03327, 0.680, 10.4° | **105.1x** / 37.4x |
| `occluded_cyl` | 0.00171 (394t) / **0.00142** (952t vox) | **0.00177** (152t) / 0.00358 (238t vox) | 80t, **0.00221**, 0.977, 5.8° | vox, 0.00780, 0.875, 11.2° | **3.53x** / 2.43x |
| `cavity_sphere` | **0.00063** (412t) / 0.00110 (1030t vox) | **0.00063** (104t) / 0.00208 (256t vox) | 104t, **0.00063**, 0.993, 0.3° | vox, 0.00376, 0.932, 4.4° | **5.95x** / 2.65x |
| `blind_pocket` | **0.00057** (28t) / 0.00102 (1188t vox) | **0.00057** (28t) / 0.00182 (296t vox) | 28t, **0.00057**, 0.993, 0.3° | vox, 0.02325, 0.739, 12.5° | **40.6x** / 20.8x |
| `fillet_box`* | 0.00626 (862t hyb) / **0.00093** (vox) | 0.00673 (215t hyb) / **0.00153** (vox) | 36t, 0.00685, 0.887, 14.0° | vox, **0.00605**, 0.940, 9.9° | 0.88x / 0.86x |
| `taper_hex`* | 0.00137 (656t fb) / 0.00137 (vox) | 0.00239 (164t fb) / 0.00239 (vox) | 66t, 0.00607, 0.886, 8.2° (fb) | vox, 0.00607, 0.886, 8.2° | 1.00x (tie) |
| `stone` / `stone2`* | 0.00122 / 0.00142 (fb = vox) | 0.00327 / 0.00382 (fb = vox) | 72t / 60t, 0.00782 / 0.00858 | vox, identical (0 terms) | 1.00x (tie) |

Rounding sweep (11 exact objects, wins & median `mean_vis` gain vs clean design / vs noisy input):
- `r0`: 1% **6/11** (1.13x / 0.98x), 0.25% **9/11** (4.26x / 2.50x), `min` **10/11** (**9.34x** / 6.69x).
- `r2`: 1% **6/11** (1.48x / 0.60x), 0.25% **7/11** (2.68x / 1.31x), `min` **9/11** (**5.95x** / 4.05x).
- `r4`: 1% **4/11** (1.00x / 0.29x), 0.25% **5/11** (1.00x / 0.48x), `min` **8/11** (**1.84x** / 1.37x).

### 3.2 Real Gallery Models (6 models x 3 budgets, scored vs input at 200k samples)

| Model (role) | Expl% | 1% struct vs best base (`mvis`, `iou`, `tris`) | 0.25% struct vs best base (`mvis`, `iou`, `tris`) | `min` struct vs best base (`mvis`, `iou`, `tris`) | Verdict |
|---|---:|---|---|---|---|
| `gopro_clamp` (CAD) | 84.4% | 0.00183 / 0.847 (474t) vs **dec 0.00023** / 0.984 | 0.00334 (423t*) vs **dec 0.00473** (118t) | 0.00393 / 0.588 (262t) vs **dec 0.00064** / 0.964 | **LOSE** (clean CAD; QEM keeps bolt ears; struct overshot 0.25%) |
| `drill_press` (hard) | 6.6% | 0.02371 / 0.393 (584t) vs **vox 0.01086** / 0.460 | 0.06999 / 0.074 (300t*) vs **blc 0.01441** (1982t*) | 0.02124 / 0.211 (518t) vs **vox 0.01143** / 0.454 | **LOSE** (6.6% parts starved 93.4% casting) |
| `deltic_engine` (hard) | 0.0% | 0.00709 / 0.821 (1314t) vs **vox 0.00400** / 0.897 | 0.01312 / 0.719 (328t) vs vox 0.01312 (328t) | 0.02236 / 0.572 (262t) vs vox 0.02235 (262t) | **TIE** 0.25%/min; **LOSE** 1% (hidden instancing) |
| `flight_helmet` (hard) | 0.6% | **0.00722** / 0.795 (946t) vs vox 0.00772 / 0.837 | **0.02481** / 0.642 (714t*) vs vox 0.02585 (702t*) | 0.02481 / 0.642 (714t) vs **vox 0.01926** / 0.684 | **WIN** 1% & 0.25% (crisp 12t stand box); LOSE min |
| `nerdy_bear` (org-neg) | 0.0% | 0.00335 (fb=vox) vs **blc 0.00147** (794t) | 0.00979 (fb=vox) vs **blc 0.00724** (198t) | **0.02453** (80t, fb=vox) vs blc 0.03594 (80t) | **OK** (0 false terms; beats QEM/blc at 80t) |
| `lincoln_mask` (scan-neg) | 0.0% | 0.00170 (fb=vox) vs **blc 0.00137** (1500t) | 0.00761 (fb=vox) vs **blc 0.00398** (374t) | 0.01521 (fb=vox) vs **blc 0.00907** (150t) | **OK** (0 false terms; blc beats voxel fallback) |

(`*` = arm exceeded target budget due to minimum program tris or voxel cell clamp; `bl_planar` stalled 5-12x on noisy meshes and multi-part soups.)

## 4. Widened Functions (a-d): Findings & Measured Effect (`widened.py`)

- **(a) Global symmetry planes (`adj_p90 <= 0.010`, `adj_p98 <= 0.015`)**: Found on `gopro_clamp` (2 planes: `world_y 0.0000`, `world_x 0.00009`) and 9/11 symmetric synthetic objects (0 false planes on asymmetric `two_boxes`, `blind_pocket`, `nerdy_bear`, `lincoln_mask`, `drill_press`, `deltic_engine`, `flight_helmet`). Effect: on `gopro_clamp` `min` (262t), `mirror-asym` Hausdorff dropped **23.5x vs QEM** (`0.00066` vs `0.01544`, even 2.7x tighter than the 47k input `0.00180`); on `box_boss` `min`, mirror seam adds +16 tris (`76` vs `60`, `mvis 0.00075` vs `0.00063`) in exchange for exact symmetry.
- **(b) Repetition / instancing (PCA + 5-step Procrustes ICP)**: Found on **`deltic_engine`** (**5 groups, 23/24 comps: 51,428 input tris = 39.1% saved, 901.7 KB** — 5 gears, 6 pistons, 6 pins, 3+3 rods), **`flight_helmet`** (**15 groups, 36/82 comps: 13,072 tris = 13.8%, 228.8 KB**), **`drill_press`** (**17 groups, 45/190 comps: 3,400 tris = 5.8%, 60.9 KB**), and **0** on `nerdy_bear`/`lincoln_mask`. Effect: identical topology & huge memory savings when visible, **harmful if applied before visibility culling** on hidden interiors (`deltic_engine` 1%).
- **(c) Surface of revolution (`detect_revolve`, normal-moment axis + DP `(r,z)` profile)**: Found on `drill_press` (1 multi-step spindle/collar + 5 cylinders via open-tube check); 0 false positives on organic/scan/engine/helmet. Limited on real models because most turned parts have bolt holes, chamfers, or attached brackets breaking 360° axial symmetry.
- **(d) Planar proxies (`detect_planar_proxies`, coplanar regions + MDL outline + paired thin slabs)**: Large planar regions cover **51.3%** (`gopro_clamp`, 13 regions, 1 slab), **28.7%** (`drill_press`, 12 regions, 4 slabs = 20.0%), **20.3%** (`deltic_engine`, 6 regions, 3 slabs = 20.3%), **23.5%** (`flight_helmet`, 9 regions, 2 slabs = 15.1%), vs **1.1%** (`nerdy_bear`) and **0.0%** (`lincoln_mask`). Strongest cheap routing signal (`planar_area_share`), though paired whole-component slabs rarely trigger on compound castings.

## 5. Recipe Tree Placement & Smallest First-Class Rust Module

- **Tree placement (`recipes/tree/structure_tree.json`)**: Route to the structure branch ONLY when ALL hold:
  1. `planar_area_share >= 0.15` (cheap pre-screen; rejects `nerdy_bear`/`lincoln_mask`/`stone` in < 0.2 s),
  2. `flat_dihedral_share < 0.25` (noisy/voxelized/AI prop, OR `explained_surface_share >= 0.98` on clean CAD),
  3. **Visible exterior** `explained_surface_share >= 0.70` after fidelity + draft gates, and has sharp creases (excludes smooth spheres/filleted boxes),
  4. Target budget is low (`<= 0.25%` of input or `min`; optional at `1%` for pure prismatic shapes).
  Orthogonal pre-passes: run `analysis.visibility` BEFORE repetition/instancing on multi-part assemblies; apply global symmetry (`p98 <= 0.010`) when symmetric topology is requested.
- **Smallest Rust stage (fits existing frozen `Asset` / `Module` slots in `crates/fymesher-core`)**:
  - `structure.analyse` (`ModuleKind::Analysis`, ~1,800 LOC): reads `Surface::Tri` + optional `AnalysisKind::Features`/`Visibility`; runs bilateral denoise (when `flat_dihedral_share < 0.25`), region flood-fill/merge/RANSAC, planar loops, 2h-grid packed-bit beam search (beam 8, `lambda=0.01`), surface-sampled fidelity + draft gates, MDL curve fit, and symmetry/repetition detection. Produces **`Analysis::Structure`** (typed `Program { terms, explained_visible_share, draft_flags }`), **`Analysis::Relations`** (symmetry planes + instance transforms), **`Analysis::Guides`** (v1 guides), and **`Analysis::Measures`** (`planar_area_share`, `explained_visible_share`).
  - `structure.emit` (`ModuleKind::Transform`, ~800 LOC + CSG backend): consumes `Analysis::Structure` + `Budget` (+ optional `Analysis::Relations`), allocates curved segments by visible curved area, evaluates exact Booleans (either `manifold-rs`/FFI to Apache-2.0 `manifold` C++ — preferred for zero-sliver watertight Booleans — or a pure-Rust exact BSP CSG crate), and delegates unexplained visible faces (`< 0.92` coverage) to existing `voxel` / `decimate.qem` modules.

## FS1 result (2026-12-13, lane FYM-FS1, experiment `FS1`; not yet validated)

The spike became a callable path: `scripts/structure/run.py` (one command, program.json, exit codes, deterministic),
an open term interface (`scripts/structure/terms/`: propose / fit / emit(level) / describe on ONE common loss; box with
bevel(r), cylinder, cone, sphere and this spike's CSG program as families), one program drawn as a level ladder with a
guides.json per level, and the opt-in router family `structure` (`route.py --families +structure`). The four loss
causes above: (1) fillet: `fillet_box` is now found as `box with bevel(r=0.163)` (ground truth r = 0.15 plus 2-voxel
rounding; half extents within 0.002) and emits the plain box (12 tris) where the bevel's sagitta is under the level
tolerance, the bevel loops (92 tris) above it; (2) explained share = visible-exterior share (fymesher visibility);
(3) a term is emitted only when it pays (<= max(budget / visible area x its visible area, 12)); (4) never-seen
components are culled before search and cooking. First numbers (bench-score, 100k samples, the terms engine vs
`fymesher decimate` at equal triangles): box / fillet_box / cylinder synthetic cells 9 of 9 lower mean_vis; public
ph-wooden-crate-01 at 1,000 tris 0.00034 vs 0.00113 (mean_vis), at ~300 tris tie on mean_vis but silhouette IoU 0.968
vs 0.730 and normal deviation 7.4 vs 42.5 deg; ph-barrel-03 and t10k cube-in-sphere: the search declines (no program
under the loss gate) and the output is the plain cook.
