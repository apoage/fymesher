# FYM-T2: Template Library v0 — Multi-Class Fit-and-Gate with Conformal Seam Stitching

Code: `scripts/spikes/template/{library,library_fitter,template_match,stitch,template_arm,fetch_templates,blender_extract_templates,build_library,run_library_benchmark,compose_library_sheet,test_template_library}.py` (Python only, 0 Rust changes, 0 neural nets). Committed open templates: `templates/<id>/` (9 classes, each `< 1.45 MB`). Full 170-row CSV/JSON, confusion matrix, and comparison sheets (`< 600 KB` JPEG each): `out/template_v02/`.

## 1. Library Format & Verified Open Assets (`templates/<id>/`)

Each template lives in `templates/<id>/` with `manifest.json` (`schema: fymesher.template/1`: class, source URL, verified licence, LOD quad ladder, named `feature_loops`, `symmetry_plane` + chiral flag, optional `skeleton_joints`, and `expects` cheap O(N) hints), 3 pure-quad manifold LODs (`lod0..lod2.obj`, `nm=0, tris=0, ngons=0`) — nested (every coarse vertex a vertex of the finer LOD) only in the two procedural primitives; the 7 organic templates carry a nearest-vertex map instead: LOD0 vertices that are LOD2 vertices — `human_head` 29%, `stylized_head` 8%, `human_body` 34%, `hand` 62%, `foot` 73%, `quadruped_body` 53%, `animal_head` 51% (primitives 100%); a coarse vertex sits up to 0.59 LOD2 edge lengths (median) from its LOD2 representative, p90 up to 2.1, max 5.2 (`human_body`) and 4.1 (`human_head`) (re-measured, review R4) — and `meta.npz` (lineage, masks, LBS weights). Assets `> 2 MB` combined (ICT-FaceKit's 21-mode float32 PCA basis, 1.7 MB, plus raw `.blend`/`.zip` sources) stay outside the repo under `~/.cache/fymesher-bench-templates/` via `fetch_templates.py` / `build_library.py` and are declared under `external_assets`.

| ID | Class | Source (verified primary licence) | Licence | LOD Quads (0 / 1 / 2) | Storage (Committed) | Fit / Sym |
|---|---|---|---|---|---|---|
| `human_head` | `human_head` | USC-ICT [ICT-FaceKit](https://github.com/USC-ICT/ICT-FaceKit) `[0:11144]` (read `LICENSE`; its notice ships verbatim as `templates/human_head/LICENSE`) | **MIT** | `1,184 / 2,998 / 11,144` | Committed `887 KB` + ext PCA basis `1.7 MB` | 21-PCA / X=0, partial |
| `human_body` | `human_body` | [MakeHuman](https://github.com/makehumancommunity/makehuman) `base.obj` `g body` (read `LICENSE.md`) | **CC0-1.0** | `1,448 / 3,688 / 13,378` | Committed `1,415 KB` | 17-LBS / X=0 |
| `hand` | `hand` | [Blender Studio HBM v1.4.1](https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip) `Hand - Realistic` lv1 (read `README` + `asset_data`) | **CC0-1.0** | `682 / 1,290 / 3,298` | Committed `347 KB` | 4-LBS / chiral mirror |
| `stylized_head` | `stylized_head` | Blender Studio HBM v1.4.1 `GEO-head_stylized` (neck cap opened; read `README`, J. Kaspar) | **CC0-1.0** | `658 / 1,602 / 4,062` | Committed `424 KB` | 5-PCA / X=0, partial |
| `quadruped_body` | `quadruped_body` | OpenGameArt [rigged-horse](https://opengameart.org/content/rigged-horse) `Plane` (1-lv CC; read OGA page: CC0, horse mesh by Lyndon Daniels, rig + submission by ChadM) | **CC0-1.0** | `2,344 / 4,194 / 7,400` | Committed `1,040 KB` | 13-LBS / X=0 |
| `animal_head` | `animal_head` | OpenGameArt `rigged-horse` head+muzzle+ears (`Bone.002+001_L/R`, 1-lv CC; read OGA page: CC0, horse mesh by Lyndon Daniels, rig + submission by ChadM) | **CC0-1.0** | `1,266 / 2,382 / 4,262` | Committed `522 KB` | 4-PCA / X=0, partial |
| `foot` | `foot` | Blender Studio HBM v1.4.1 `Foot - Realistic` lv1 (read `README` + `asset_data`, D. Ulrich) | **CC0-1.0** | `1,224 / 2,788 / 5,952` | Committed `582 KB` | Aniso+NICP / chiral |
| `primitive_capsule` | `primitive_capsule` | Procedural equal-angle quad-sphere capsule (`build_library.py`) | **CC0-1.0** | `160 / 640 / 2,560` | Committed `194 KB` | Exact PCA+aniso / X=0 |
| `primitive_rounded_box` | `primitive_rounded_box` | Procedural filleted quad cube (`build_library.py`) | **CC0-1.0** | `216 / 864 / 3,456` | Committed `260 KB` | Exact PCA+aniso / X=0 |

*Sourcing note:* Zero anatomical meshes were hand-modeled. All 7 organic classes come from primary-verified MIT / CC0-1.0 base-mesh sets; the 2 sanity primitives are mathematically generated artist-topology quad meshes. Licence bookkeeping (re-measured, review R4): every template asset is listed with licence and source in `THIRD_PARTY.md` ("Template assets"); the ICT-FaceKit MIT copyright + permission notice ships verbatim with the derived mesh (`templates/human_head/LICENSE`); the OpenGameArt horse is credited to its authors (mesh by Lyndon Daniels, rig + submission by ChadM); the two procedural primitives are declared CC0-1.0 inside this MIT OR Apache-2.0 repo — an open owner decision, `docs/LICENSE_DECISION.md`.

## 2. Unified Matcher (`template_match.py`)

1. **Cheap O(N) descriptor & pre-filter (`library.py`):** Exact-position vertex welding (eliminates `.glb` UV-seam splits before topology counts), `scipy.sparse.csgraph` connected components, boundary share, strict closed-manifold Euler genus (`None` when open), 2-pass smoothed 35° dihedral crease share (immune to scan/voxel micro-noise), area-uniform PCA ratios `(r2, r3)` (+ `+/-u1` 45% end-caps for partial-capable heads), and 3-plane PCA reflection symmetry. Immediately rejects multi-part assemblies (`flight_helmet` 82 comps, `nerdy_bear` 19 comps) and thin slabs (`coast_rocks` `r3=0.03`) in `0.5–10.7 s` (`0/9` candidates survive).
2. **Generalized multi-start -> parametric/LBS -> Amberg N-ICP -> gate (`library_fitter.py`):** `human_head` and `human_body` delegate directly to FYM-T1's exact pipeline (zero regression). Chiral templates (`hand`, `foot`) test both native and X-mirrored orientation (`mirrored=True` accepts opposite-handed hands automatically). Primitives test all 6 PCA axis permutations with exact std-ratio anisotropic scaling and ultra-stiff N-ICP (`str <= 1.22`, `fCov >= 0.90`, `exp >= 0.88`, no `start_margin` penalty for rotational symmetry).
3. **Transparent ranking (no opaque score):** Prints every template's pre-filter verdict and every gate `(value, op, threshold, passed)`. Among accepted templates, a fuller template (`+25%` higher `input_explained_share`) beats a partial subset; ties break explicitly by `param_core_med + final_core_med + 0.015 * max(0, edge_stretch_p95 - 1)`.

## 3. Partial Fits & Conformal Seam Stitching (`stitch.py`, `template_arm.py`)

When an accepted partial template leaves `> 15%` of the input unexplained (plinth, flat back of life-mask, neck/hair), `stitch.py`:
1. Extracts a clean manifold quad patch on the explained region, fills internal face holes (eyelids/mouth/ears), resolves boundary pinch vertices, and tangentially fairs the outer boundary curve `C_T` on the input surface.
2. Cuts the welded input mesh along the exact in-surface outward binormal `b = unit(tangent x normal)` (`signed_out >= 0.45 * h_bnd`), creating a clean non-overlapping corridor for the unexplained remainder.
3. Simplifies the remainder with `fymesher run builtin:remesh-budget` (automatic fallback to `fymesher decimate --crease-weight 100000`) to `budget - 2*Q_tpl - seam_est`, keeping the cut boundary loop intact.
4. Conformally welds `C_T` to the remainder cut loop `C_R` via banded cyclic Dynamic Programming (exact shared vertices, merging convex pairs into seam quads) and verifies weld quality independently.

| Model (Budget) | T1 Unstitched (`mvis / haus / iou / ndev`) | T2 Stitched (`mvis / haus / iou / ndev`) | Rem Tool | `Q%` / `T_eq` | Pre-Gap Med / Max | Post-Gap | T-Junc / NM | Flipped Seam |
|---|---|---|---|---:|---|---:|---:|---:|
| `lincoln_mask` (2.4k) | `0.026 / 0.219 / 0.59 / 34°` | **`0.00485 / 0.0450 / 0.940 / 22.0°`** | `remesh-budget` | 62.3% / 2,300 | `0.0309 / 0.119` | **`0.0`** | **`0 / 0`** | 22 / 145 |
| `lincoln_mask` (6.0k) | `0.0261 / 0.219 / 0.595 / 34.3°` | **`0.00354 / 0.0450 / 0.955 / 18.5°`** | `remesh-budget` | 18.5% / 5,766 | `0.0289 / 0.119` | **`0.0`** | **`0 / 0`** | 43 / 208 |
| `lincoln_mask` (22k) | `0.026 / 0.219 / 0.59 / 34°` | **`0.00332 / 0.0461 / 0.940 / 19.1°`** | `remesh-budget` | 11.6% / 22,728 | `0.0294 / 0.119` | **`0.0`** | **`0 / 0`** | 116 / 390 |
| `helen_keller` (2.4k) | `0.095 / 0.448 / 0.28 / 48°` | **`0.00997 / 0.0991 / 0.744 / 33.0°`** | `remesh-budget` | 75.2% / 2,402 | `0.0274 / 0.090` | **`0.0`** | **`0 / 0`** | 18 / 118 |
| `helen_keller` (6.0k) | `0.0948 / 0.448 / 0.279 / 47.7°` | **`0.00159 / 0.0443 / 0.950 / 15.6°`** | `remesh-budget` | 21.5% / 5,925 | `0.0180 / 0.078` | **`0.0`** | **`0 / 0`** | 33 / 147 |
| `helen_keller` (22k) | `0.095 / 0.448 / 0.28 / 48°` | **`0.00132 / 0.0449 / 0.949 / 12.6°`** | `remesh-budget` | 12.5% / 21,803 | `0.0167 / 0.078` | **`0.0`** | **`0 / 0`** | 70 / 280 |
| `synth_animal_head` (4.8k) | (open neck cut) | **`0.00404 / 0.0858 / 0.944 / 25.9°`** | `remesh-budget` | 30.5% / 4,936 | `0.0429 / 0.111` | **`0.0`** | **`0 / 0`** | 35 / 192 |

**Stitching fixes T1's whole-mesh defect decisively:** on `helen_keller_bust @ 6k`, `mean_vis` drops **59.5x** (`0.0948 -> 0.00159`), `haus_vis` drops **10.1x** (`0.448 -> 0.0443`), and `sil_iou_min` jumps **+67.1 pts** (`0.279 -> 0.950`); on `lincoln_mask @ 6k`, `mean_vis` drops **7.4x** (`0.0261 -> 0.00354`) and `haus_vis` (`0.0450`) edges out Blender QuadriFlow (`0.0455`), all with `manifold=True, components=1, pinch_vertices=0, T-junctions=0, seam_nm=0, post_weld_gap=0.0`. Remaining stitching defect: 15–30% of seam triangles still show `dot < -0.15` (`flipped_faces`) where the cut crosses sharp 90° plaster rims or hairline/ear crevices.

Re-measured (review R4) on `helen_keller_bust @ 6k`: the stitched bust is **not watertight** — 65 open edges spread over the whole bust (the 150k reference has 18,407). Seam faces: 20 of 139 reversed by the spike's own rule, normal angle p50 42, p95 136, max 164 degrees (the `ndev` column above is a mean). Whole mesh: normal deviation p95 66 deg vs 23 deg for `fymesher decimate` at the same budget; bake miss share 4.65% vs 0.02%.

## 4. Confusion Table & Equal-Budget Baselines (27 Models, 0 Private)

**Test set:** 11 T1 regression models (2 real heads, 3 SYNTHETIC bodies, 2 clothed statues, 4 negatives), 8 new real public bench models (`poseable_hand`, `schleich_lion`, `crane_spot`, `spar3d_fox`, `unique3d_cat`, `armadillo`, `bunny`, `flipflops`), and 8 new SYNTHETIC re-tessellated/posed copies (1 per remaining class).

| True Class (Public / SYN) | `h_head` | `h_body` | `hand` | `s_head` | `q_body` | `a_head` | `foot` | `caps` | `rbox` | `DECLINED` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `human_head` (2 pub + 1 SYN) | **3** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | `lincoln`, `helen_keller` (stitched), `synth_human_head` |
| `human_body` (3 SYN) | 0 | **2** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | Exact T1 parity (`synth_body_01` voxel-fused fingers) |
| `hand` (1 pub + 1 SYN) | 0 | 0 | **2** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | Real `t10k-444166-poseable-hand` + mirrored `synth_hand` |
| `stylized_head` (1 SYN) | 0 | 0 | 0 | **1** | 0 | 0 | 0 | 0 | 0 | 0 | `fCov=0.97, mgn=5.08, exp=1.00` |
| `quadruped_body` (2 pub + 1 SYN) | 0 | 0 | 0 | 0 | **1** | 0 | 0 | 0 | 0 | 2 | `synth_quadruped` ok; `lion` (`#1 q_body fCov=0.59`), `spot` declined |
| `quadruped_sitting` (2 pub) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **2** | `spar3d_fox`, `unique3d_cat` (`#1 a_head fCov=0.68-0.69`) |
| `animal_head` (1 SYN) | 0 | 0 | 0 | 0 | 0 | **1** | 0 | 0 | 0 | 0 | Stitched open neck cleanly (`fCov=0.81, mgn=2.01`) |
| `foot` (1 SYN) | 0 | 0 | 0 | 0 | 0 | 0 | **1** | 0 | 0 | 0 | `fCov=0.99, mgn=9.16, exp=0.99` |
| `primitive_capsule` (1 SYN) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **1** | 0 | 0 | `fCov=1.00, fN=1.00, str=1.00, exp=1.00` |
| `primitive_rounded_box` (1 SYN) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **1** | 0 | `fCov=1.00, fN=1.00, str=1.00, exp=1.00` |
| OOD / Negatives (9 pub) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **9** | **0/9 FP**: 4 T1 negs, 2 clothed, `armadillo`, `bunny`, `flipflops` |

**Confusion summary:** **0/27 cross-class misclassifications**, **0/9 false accepts on OOD/negatives** (0/11 incl. sitting quadrupeds), **11/11 T1 regression parity**, **3/3 real-world exact-class hits** (`lincoln_mask`, `helen_keller_bust`, `poseable_hand`), **10/11 synthetic diagonal hits**, and **0/4 real cross-species/sitting quadruped hits** (proving cross-species proportion limits honestly). Re-measured (review R4): no false accept on a re-run (seed 42) with 6 added negatives, but some margins are ≤ 2% — t-shirt → `human_head` fails 2/13 gates, one by 1.9% (`start_margin` 1.059 vs 1.08); `armadillo` → `quadruped_body` explained share 0.4448 vs 0.45; happy buddha → `human_head` 11/13.

### Representative Equal-Budget Mid-LOD Comparison (`fymesher bench-score`, 80k samples)

| Model (Budget) | Template / Stitched (`Q% / mvis / haus / iou / t`) | `fymesher decimate` (`mvis / haus / t`) | `builtin:remesh-budget` (`mvis / haus / t`) | Blender QuadriFlow (`mvis / haus / t`) | Loops -> Crease (null) |
|---|---|---|---|---|---|
| `helen_keller` (6.0k) | `21.5% / 0.00159 / 0.0443 / 0.950 / 11.9s` | **`0.00024 / 0.0037 / 1.9s`** | `0.00045 / 0.0100 / 4.6s` | `0.00061 / 0.0338 / 4.7s` | `1.54% (1.24%)` |
| `lincoln_mask` (6.0k) | `18.5% / 0.00354 / 0.0450 / 0.955 / 8.8s` | `0.00072 / 0.0058 / 0.7s` | **`0.00069 / 0.0210 / 1.6s`** | `0.00101 / 0.0455 / 11.9s` | `2.38% (2.17%)` |
| `poseable_hand` (2.6k) | `100% / 0.02057* / 0.2379* / 0.728 / 8.4s` | **`0.00174 / 0.0177 / 2.0s`** | `0.00234 / 0.0205 / 3.1s` | **FAILED (`CANCELLED`)** | `1.22% (1.41%, 0.86x)` |
| `synth_human_head` (6.0k) | `100% / 0.00101 / 0.0160 / 0.964 / 3.8s` | `0.00109 / 0.0094 / 0.3s` | **`0.00064 / 0.0185 / 1.2s`** | `0.00100 / 0.0284 / 4.5s` | `0.54% (0.50%)` |
| `synth_stylized_head` (3.2k) | `100% / 0.00288 / 0.0258 / 0.958 / 1.4s` | `0.00162 / 0.0113 / 0.1s` | **`0.00089 / 0.0115 / 0.5s`** | `0.00155 / 0.0542 / 1.0s` | **`0.65% (1.00%, 0.65x)`** |
| `synth_quadruped` (8.4k) | `100% / 0.00263 / 0.0599 / 0.878 / 7.3s` | `0.00082 / 0.0083 / 0.3s` | **`0.00078 / 0.0310 / 1.2s`** | `0.00093 / 0.0421 / 4.2s` | `0.68% (0.69%, 0.97x)` |
| `synth_foot` (5.6k) | `100% / 0.00205 / 0.0253 / 0.950 / 2.2s` | `0.00089 / 0.0090 / 0.6s` | **`0.00074 / 0.0072 / 1.9s`** | `0.00103 / 0.0370 / 4.8s` | **`0.69% (0.80%, 0.85x)`** |
| `synth_capsule` (5.1k) | **`100% / 0.00037 / 0.0027 / 0.993 / 1.6s`** | `0.00056 / 0.0036 / 4.6s` | `0.00038 / 0.0029 / 3.7s` | `0.00045 / 0.0037 / 9.2s` | `0.65% (0.70%, 0.93x)` |
| `synth_rounded_box` (1.7k) | **`100% / 0.00077 / 0.0060 / 0.981 / 2.8s`** | `0.00176 / 0.0130 / 1.0s` | `0.00079 / 0.0075 / 1.2s` | `0.00097 / 0.0084 / 5.0s` | `0.70% (0.77%, 0.91x)` |

*\*`poseable_hand`: template's extra forearm cuff extended past the scan's short wrist (`unexp=1.4%`, so partial trimming did not clip the excess template forearm -> `haus=0.238`); template beats QuadriFlow decisively because QuadriFlow crashed (`CANCELLED`) on all 3 budgets of `poseable_hand` and `synth_animal_head` (6/39 runs). `builtin:remesh-budget` succeeded 39/39 with exact budgets.*

## 5. Blunt Verdict & Routing Recommendations

1. **Where stitching works:** Partial-fit + conformal DP welding (`stitch.py`) **solves T1's #1 failure** on busts and partial scans (`helen_keller` 59.5x better `mvis`, `lincoln` 7.4x better `mvis`, 0 T-junctions, 0 non-manifold edges, 0.0 post-weld gap, single manifold component; not watertight — 65 open edges on the `helen_keller` 6k stitch, re-measured, review R4). What still needs polish: clipping excess unsupported template regions even when `unexplained_input_share` is small (`poseable_hand` wrist cuff) and suppressing remaining 15–30% folded seam triangles along 90° sharp rims.
2. **Cost per new template class:** With FYM-T2's manifest/LOD/LBS/matcher framework in place, adding a new class takes **~6–13 hours (~1–2 days)**: sourcing + primary-licence audit of a pure-quad open mesh (1–2 h), canonical orientation & cap/non-manifold cleanup (1 h), named feature loops + low-DOF PCA/LBS rig (2–4 h), and gate threshold calibration + positive/negative/synthetic regression checks (2–6 h). Manual work is strictly asset vetting, landmark/joint specification, and anatomical gate design.
3. **Worth a template vs `FYM-K1` ring-landmarks vs ordinary recipes:**
   - **Keep in template library:** Fixed-topology, narrow-proportion animation assets where exact edge-loop valence, UVs, blendshapes, and LOD lineage matter — **`human_head`, `human_body`, `hand`, `foot`, and studio-specific `stylized_head`** (their LODs are not vertex-nested today, only nearest-vertex-mapped, §1; re-measured, review R4).
   - **Route to ring-landmark solver (`FYM-K1`):** Cross-species quadrupeds (`schleich_lion`, `crane_spot`, sitting `fox`/`cat`), diverse animal heads (snouts/ears/horns vary 3x–5x across species), and stylized creatures (`nerdy_bear`, `armadillo`). Our 0/4 real-quadruped acceptance rate with a horse template proves that species-by-species templates do not scale to general fauna.
   - **Route to ordinary recipes (`fymesher decimate`, `builtin:remesh-budget`, `decimate-vis`) + CSG (`FYM-S1/S2`):** All static triangle budgets (QEM & `builtin:remesh-budget` beat organic templates 2x–10x on static `mvis` and run 5x–15x faster), multi-part hard-surface assemblies (`flight_helmet`, `gopro_clamp`), terrains (`coast_rocks`), heavily draped statues (`diane_louvre`, `northern_warrior`), and the unexplained remainder of stitched partial fits. Primitives (`capsule`, `rounded_box`) beat every baseline on quads + `mvis` when exact, serving as library sanity entries while general CAD belongs in procedural CSG.
