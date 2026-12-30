# FYM-TQ3 / FYM-TQ3v: Topology Score v1.2 — Fixes & Frozen Re-Measurement

> **VERDICT: NOT USABLE FOR AUTOMATED SELECTION.** Frozen v1.2 fixes the metric-layer bugs of review R3 part B (B1–B3, B5, B6; 12-rotation × 5-model `max ΔT <= 5e-5`), but held-out selection agreement against the unchanged pre-registered priors stays at **10–12 / 34** (no better than v1.1's 10–12 / 34; far below the `>= 24 / 34` bar) and **fails band sensitivity** (halving drops OOS hits to 2–7 / 34; doubling swings to 13–17 / 34). Use v1.2 only as an offline diagnostic metric.
>
> **Frozen v1.2 definition commit (recorded BEFORE any candidate scoring)**: **`fbd44792bebfbb4f5a27ff6fe1bbe860a1222a60`** (`scripts/spikes/toposcore/{toposcore_v12,loops_and_patches_v12,test_toposcore_v12}.py`, `SCORE_VERSION_V12 = "1.2.0"`). Pre-registered priors (`scripts/spikes/toposcore/oos_priors_v11.py`, commit `8a95e6e`) and all v1.0 / v1.1 files are untouched. Arbiter tree: `recipes/tree/toposcore_tree.json`.

## 1. Frozen Definition & What Changed (v1.1 → v1.2)

v1.2 retains v1.1's 10-component structure (`FOLLOWS` = unweighted mean of applicable `C1..C5`; `USABLE` = unweighted mean of `C6..C10`; `TOPO_SCORE = 0.5*(F+U)`), weights, and thresholds, changing **only** the five R3 part B defect areas:

- **B1 (Feature-edge id space)**: Default `features_mode="dihedral"` operates directly in scored polygon-mesh ids; opt-in `features_mode="fymesher"` maps `fymesher features --dump` first-use ids back to scored vertex ids (`map_dump_edges_first_use`). Verified against the compiled `fymesher` binary: 100% real mesh edges on `cube_tri` (48/48, relabelled Jaccard `1.0000`), `crane_spot` (640/640), `nerdy_bear` (5421/5421), and `gopro_clamp` (1838/1838).
- **B2 (Pose invariance)**: (a) Rotation-invariant normalisation frame: `center` = exact area centroid, `diag = 2*sqrt(3)*rms` (exact triangle integral; equals bbox diagonal for sphere/rod, +29% on a cube; kept for exact SO(3) invariance); right-handed signed PCA frame (`det = +1`, signs fixed by two highest-`|skewness|` axes). (b) Pose-free `detect_symmetry_plane_v12`: exact-moment PCA cube-group starts + 10° sweeps on near-degenerate pairs + 4th-moment octahedral starts when 3-way degenerate (`ev[0]/ev[2] < 1.05`), testing `d = 0` alongside `d_med`/`d_mean`, and preferring the unique axis on 2-way axially degenerate shapes when exact (`asym_med <= 0.002`). (c) Intrinsic radial-tangent SDF cone, `_detect_tube_stations_v12` (plane-local `(u, v)` slice chaining + rounded `mergesort` tie break), tolerant quad-diagonal triangulation (`_tri_arrays_v12`), and diameter-based loop winding extent (`loops_and_patches_v12.py`). (d) `_detect_consensus_landmarks_v12` runs v1.1 2-field consensus in the canonical right-handed PCA pose and pairs across v1.2's symmetry plane.
- **B3 (Curvature ridge bias)**: `_estimate_principal_curvatures_v12` solves the `k = 36` quadric in neighbourhood-scaled coordinates `(u/s, v/s, h/s)` with ridge `1e-7`, recovering analytic cylinder `|k1|` within 7.2% down to `R = 0.03` (v1.0: 13% of true).
- **B5 (Adversarial input validation)**: `load_poly_mesh_v12` validates raw file arrays *before* welding / construction (zero `RuntimeWarning`s); `validate_poly_mesh_v12` validates in-memory `PolyMeshData`. Non-finite coords, `< 3`-vert faces, out-of-range indices, and empty meshes raise `TopoScoreInputError(ValueError)`.
- **B6 (USABLE anti-gaming)**: `C6` counts irregular rim vertices (`ref_deg = 3`, excluding geometric rim corners `> 45°`), normalises over interior + rim vertices, and orients hazard normals toward the exact closest input triangle. `C9` multiplies by `s_orient * s_plan * s_no_dup`: exact closest-triangle orientation (`igl.point_mesh_squared_distance`), area-weighted quad planarity `max(0, min(d02, d13))` (`1.0` for tris; `0.955–1.000` on clean templates, `0.03–0.38` on folded waffle quads), and coincident same-side duplicate-face penalty (`1.0` on clean meshes, `0.0` on double shells). Closed manifold inputs are oriented outward before analysis.
- **Mutation verification**: 22/22 single-behaviour mutants disabled locally went RED against `test_toposcore_v12.py` (40 v1.2 tests; 58 total passing in `scripts/spikes/toposcore`).

## 2. Re-Measurement Tables (Frozen Commit `fbd4479`, Real `fymesher` Binary)

### 2.1 Table (i) — 8-Cell In-Sample Study (`TOPOLOGY_SCORE_v01.md`, `B = 5,000`)

Evaluated on TQ1's regenerated arm set (`decimate`, `remesh_budget`, `field_route_a`, `rings_quad`, `template_stitched`, `quadriflow`, `gallery_v01_quad`; whole-mesh `T` under `tq1_abs`: `mv <= best+0.0010`, `hv <= best+0.035`). Agreement vs TQ1's 8 approved arms: **`4/8` strict manifold** (`6/8` without manifold filter). On TQ2's 8 in-sample rows (`remesh_qd`): **`4/8` strict** (`6/8` relaxing manifold).

| Model (`B=5k`) | TQ1 Approved | Best-Error Arm (`mv / T`) | Highest-`T` Arm (`T / mv`) | v1.2 `tq1_abs` Strict (`F / U / T`) | v1.2 All-Arms | Match (S/A) |
|---|---|---|---|---|---|---|
| `synth_face` | `rings_quad` | `decimate` (.00010 / .442) | `rings_quad` (.580 / .00075) | `rings_quad` (.511 / .648 / .580) | `rings_quad` | Y / Y |
| `lincoln_mask` | `quadriflow` | `field_route_a` (.00049 / .413) | `quadriflow` (.532 / .00096) | `quadriflow` (.380 / .684 / .532) | `quadriflow` | Y / Y |
| `helen_bust` | `quadriflow` | `decimate` (.00029 / .274) | `quadriflow` (.572 / .00072) | `quadriflow` (.496 / .648 / .572) | `quadriflow` | Y / Y |
| `armadillo` | `field_route_a` | `decimate` (.00058 / .216) | `rings_quad` (.528 / .00366) | `field_route_a` (.276 / .380 / .328) | `field_route_a` | Y / Y |
| `crane_spot` | `quadriflow` | `decimate` (.00001 / .376) | `rings_quad` (.609 / .00136) | `field_route_a` (.617 / .525 / .571) | `field_route_a` | N / N |
| `spar3d_fox` | `field_route_a` | `decimate` (.00016 / .310) | `rings_quad` (.516 / .00213) | `decimate` (.379 / .241 / .310)* | `field_route_a` | N / Y |
| `nerdy_bear` | `field_route_a` | `decimate` (.00041 / .319) | `rings_quad` (.515 / .00233) | `decimate` (.422 / .216 / .319)* | `field_route_a` | N / Y |
| `gopro_clamp` | `field_route_a` | `decimate` (.00001 / .444) | `quadriflow` (.665 / .00085) | `quadriflow` (.697 / .633 / .665)† | `quadriflow` | N / N |

*\* `field_route_a` non-manifold on `spar3d_fox` / `nerdy_bear` -> strict fallback to `decimate`. † Blender QuadriFlow succeeded on `gopro_clamp` (`mf=True, T=.665`) and beat `field_route_a` (`T=.637`) inside the band. On `crane_spot`, ridge-free `C1` lifted `field_route_a` (`T=.571`) above `quadriflow` (`T=.491`).*

### 2.2 Table (ii) — 34 Held-Out OOS Picks (`TOPOLOGY_SCORE_v11.md` Protocol, Unchanged `oos_priors_v11.py`)

Exact TQ2 arm pool (`decimate`, `remesh_qd`, `rings_quad`, `template` [region-masked when stitched], `quadriflow`); strict `manifold==True` filter unless noted (`n_avail = 26`, `n_avail_manifold = 21` of 34 OOS cases).

| Split (`n`) | `tq1_abs` | `mixed_3x` | `bdg_sqrt` | `mix_bdg_sq` | `bdg_lin` | `one_sided_U30` | `error_only` | `topo_only` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **IN-SAMPLE** TQ1 @ 5k (`8`) | 4/8 (50%) | 4/8 (50%) | 4/8 (50%) | 4/8 (50%) | 4/8 (50%) | 4/8 (50%) | 0/8 (0%) | 4/8 (50%) |
| **OOS** Budget Shift 1.5k/20k (`16`) | 5/16 (31%) | 4/16 (25%) | 5/16 (31%) | 5/16 (31%) | 6/16 (38%) | 7/16 (44%) | 1/16 (6%) | 7/16 (44%) |
| **OOS** 10 New Models (`18`) | 5/18 (28%) | 5/18 (28%) | 5/18 (28%) | 6/18 (33%) | 3/18 (17%) | 5/18 (28%) | 1/18 (6%) | 5/18 (28%) |
| **OOS ALL (`34`) — v1.2** | **10/34 (29%)** | **9/34 (26%)** | **10/34 (29%)** | **11/34 (32%)** | **9/34 (26%)** | **12/34 (35%)** | **2/34 (6%)** | **12/34 (35%)** |
| **OOS ALL (`34`) — v1.1 ref** | 10/34 (29%) | 9/34 (26%) | 10/34 (29%) | 11/34 (32%) | 9/34 (26%) | 12/34 (35%) | 2/34 (6%) | 11/34 (32%) |
| OOS Prior Avail & Manifold (`21`) | 10/21 (48%) | 9/21 (43%) | 10/21 (48%) | 11/21 (52%) | 9/21 (43%) | 12/21 (57%) | 2/21 (10%) | 12/21 (57%) |
| OOS Decimate-Trap Rate (`34`) | 13/34 (38%) | 16/34 (47%) | 13/34 (38%) | 14/34 (41%) | 13/34 (38%) | 10/34 (29%) | 29/34 (85%) | 2/34 (6%) |
| *Diag: `strict_manifold=False` (`34`)* | *13/34 (38%)* | — | — | *13/34 (38%)* | — | *15/34 (44%)* | — | — |

### 2.3 Table (iii) — Selection-Rule Band Sensitivity (Halved / Doubled)

All tolerances (`mv`, `hv` offsets and relative excess above `1x`) multiplied by `m`:

| Band Scale `m` | TQ1 8-Cell Strict | TQ1 8-Cell All-Arms | OOS-34 `tq1_abs` (dec) | OOS-34 `mix_bdg_sq` (dec) | OOS-34 `one_sided_U30` (dec) |
|---|---:|---:|---:|---:|---:|
| `×0.25` | 1/8 | 1/8 | 3/34 (23) | 1/34 (31) | 3/34 (22) |
| **Halved (`×0.5`)** | **2/8** | **4/8** | **5/34 (19)** | **2/34 (22)** | **7/34 (17)** |
| **Baseline (`×1.0`)** | **4/8** | **6/8** | **10/34 (13)** | **11/34 (14)** | **12/34 (10)** |
| **Doubled (`×2.0`)** | **4/8** | **5/8** | **13/34 (9)** | **14/34 (10)** | **17/34 (7)** |
| `×4.0` | 3/8 | 3/8 | 13/34 (3) | 16/34 (3) | 16/34 (7) |
| No band (`topo_only`) | 3/8 | 3/8 | 12/34 (2) | 12/34 (2) | 12/34 (2) |

### 2.4 Table (iv) — Pose Invariance (12 Random SO(3) Rotations × 5 Models, Real CLI + Landmarks Active)

| Model (Faces) | Base `F / U / T` | `T` Range (12 rots) | `max \|ΔT\|` vs Base | `F` / `U` Range | `C5` Range | Tube Stations (all 13) | Landmarks (all 13) |
|---|---:|---:|---:|---:|---:|---|---|
| `human_head` (2,998 Q) | .644 / .614 / .629 | **0.000000** | 0.000000 | .00000 / .00000 | 0.00000 | `[1]` | `[2]` |
| `quadruped_body` (4,194 Q) | .836 / .547 / .691 | **0.000050** | 0.000050 | .00000 / .00010 | 0.00000 | `[19]` | `[6]` |
| `primitive_rounded_box` (864 Q) | .992 / .800 / .896 | **0.000000** | 0.000000 | .00000 / .00000 | 0.00000 | `[1]` | `[0]` |
| `crane_spot` (5,856 T) | .516 / .236 / .376 | **0.000000** | 0.000000 | .00000 / .00000 | 0.00000 | `[8]` | `[5]` |
| `nerdy_bear` (79,516 T) | .440 / .229 / .335 | **0.000000** | 0.000000 | .00000 / .00000 | 0.00000 | `[4]` | `[0]` |

## 3. Verdict: Usable for Selection? **NO**

1. **Metric bugs are fixed**: All five R3 part B metric defects (B1 id space, B2 pose invariance including real scans and active consensus landmarks, B3 curvature ridge bias, B5 adversarial inputs incl. raw files, B6 rim poles + inverted winding + folded quad planarity + coincident double shells) are closed and mutation-tested (22/22 killed).
2. **Selection still fails both acceptance bars**: (a) Frozen v1.2 held-out agreement is **`10/34` (`tq1_abs`) / `11/34` (`mixed_budget_sqrt`) / `12/34` (`one_sided_usable_floor`)** — identical to v1.1 (`10–12/34`) and far short of `>= 24/34`. Even restricting to the `21/34` cases where the prior arm exists and is manifold, agreement is `48–57%`, and relaxing manifoldness yields only `13–15/34`. (b) Band sensitivity fails: halving cuts OOS hits by 5–9 cases (`2–7/34`) and TQ1 strict hits to `2/8`, while doubling swings OOS up to `13–17/34` (`×4` drops TQ1 to `3/8`).
3. **Root cause**: Metric hygiene was necessary, not sufficient. `13/34` OOS prior arms fail upstream (QuadriFlow cancels, non-manifold `remesh_qd`, template declines), and the remaining disagreements are driven by brittle absolute error-band cutoffs vs error/topology tradeoffs, not by B1–B6 score noise. `recipes/tree/toposcore_tree.json` therefore keeps **`Not usable for selection`**; v1.2 stays an offline diagnostic tool only, not a router arbiter.
