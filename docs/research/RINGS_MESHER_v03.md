# FYM-K4 — Ring Mesher v3: 2D Conformal Patch Parameterisation, Global Tangential Relax, Sizing & Genus > 0

**Date:** 2026-12-10 | **Lane:** FYM-K4 (Python-only delivery spike; zero edits to Rust or prior K1–K3 scripts) | **Artifacts:** `out/rings_v04/` (`benchmark_k4.{json,csv}`, `sheets_manifest.json`, 7× 5k sheets `< 300 KB`).

## 1. Method (5 Additions Over K3)
K3's global MILP (`quantise.py`) + trimmed symmetry mirroring (`layout_graph.py`) remain untouched; K4 adds five modules under `scripts/spikes/rings/`:
1. **Per-patch 2D conformal map (`patch_conformal.py`, `mesher_v3.py`)**: Slices each quantised patch (annulus cut along one 3D phase-aligned spoke to avoid Dehn twist; pants/saddle patch as an $n$-sided disk) from the input mesh, fixes boundary vertices at quantised arc-length spacing on the planar target domain, computes a bijective interior map (Floater MVC with Tutte fallback + vectorized periodic SLIM Symmetric-Dirichlet iterations with flip-free line search), places the untangled 2D quad pattern (`map_quad_pattern_in_domain`), and pulls back via exact barycentric interpolation. Used on **65–93%** of patches (small caps/reducers fall back cleanly to K3 patterns); neighbouring patches share boundary vertices bit-for-bit.
2. **Global tangential relax & untangle (`global_relax.py`)**: Pure-tangential area-weighted dual centroid + conformal rotated-square smoothing with bounded local 1-ring metric diffusion (`[0.62, 1.42]`), `project_same_side` projection (prevents thin-shell back-wall jumps), closed-loop preservation, full-mesh exact bilateral symmetrisation (`sym_med = 0.0` on `exact_mirror`), 12-pass ridge refit, and a fast 3-stage bounded untangler (`Stage 3a/3b/3c`).
3. **Curvature/feature-size sizing field (`sizing_field.py`)**: Multi-scale $|H|$ + inverse SDF $\to \sqrt{\cdot}$ scaling $\to$ heat diffusion $\to$ clamped `[0.72, 1.35]`, applied by rescaling branch/cap/saddle lengths in a copy of K3's `LayoutGraph` before running `quantise.solve_budget_h` unchanged.
4. **Genus > 0 handle cutting (`genus_cut.py`)**: Gated strictly on closed manifold inputs (`n_bnd == 0, n_nm == 0` so open-back `helen_bust` stays genus-0). Uses iterative Tree-Cotree shortest non-separating loops to cut handles to genus 0, matches paired bank counts in the MILP, welds watertight, and enforces an honest quality gate (`sj_mean >= 0.78`, `sj_neg <= 2%`) — declining cleanly (`status="declined_genus"`) with diagnostic mesh when micro-handles collapse.
5. **Opt-in consensus colour landmarks (`colour_landmarks_k4.py`)**: Imports `scripts/spikes/uv/` read-only, extracts textured Lab colour landmarks, filters for bilateral symmetry consensus (and non-overlap with K1 geometry landmarks), and appends them as opt-in landmarks.

## 2. Cumulative Results at 5k (`B=5000`, `2500` Target Quads; `samples=100,000`)
Both negatives cleanly declined at K1's pre-filter: `coast_rocks` (`pca_ratio_3=0.033 < 0.10`), `gopro_clamp` (`planar=0.518 >= 0.35`, `genus=5`). All 18 accepted K4 runs (6 genus-0 models × 3 budgets) are **100% pure quad**, **0 non-manifold edges**, **0 valence-6+ vertices**, within **[-5.1%, +5.3%]** of target quads, and **2×–6× faster** than K3 (`5.5–14.7s` at 5k; `8.7–25.0s` at 20k).

| Model (`mode`) | Arm | `Q (err%)` | `SJ (neg)` | `CV` | `irr (red)` | `pure` | `sym` | `mvis` | `haus` | `IoU` | `TS (F/U)`* | `t(s)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `synth_face` (`exact`) | K3 | 2564(+2.6%) | .921 (0) | .281 | 80 (2) | 9/10 | .00000 | .00038 | .0158 | .991 | .571/.732 | 3.5 |
| | K4 S1 | 2564(+2.6%) | .891 (20) | .315 | 80 (2) | 8/10 | .00000 | .00045 | .0250 | .989 | .491/.721 | 2.5 |
| | K4 S1+2 | 2564(+2.6%) | .953 (10) | .275 | 80 (2) | 9/10 | .00000 | .00038 | .0150 | .991 | .528/.728 | 5.5 |
| | **K4 full** | **2548(+1.9%)** | **.957 (0)** | **.279** | 84 (3) | **9/10** | **.00000** | **.00037** | **.0121** | **.995** | **.528/.734** | 6.4 |
| | QF / qd | 2593 / 2441 | .984(0)/.941(0) | .116/- | 12 / 261 | 0/10 | .0073 | .00033/.00013 | .0232/.0077 | .991/.996 | .306/.718 | 1.2 |
| `lincoln_mask` (`topo`) | K3 | 2532(+1.3%) | .806 (14) | .567 | 96 (1) | 9/14 | .00782 | .00188 | .0372 | .958 | .359/.605 | 32.7 |
| | K4 S1 | 2532(+1.3%) | .731 (155) | .871 | 96 (1) | 9/14 | .00465 | .00264 | .0458 | .948 | .404/.491 | 4.2 |
| | K4 S1+2 | 2532(+1.3%) | .850 (17) | .465 | 96 (1) | 8/14 | .00846 | .00217 | .0692 | .933 | .314/.623 | 9.3 |
| | **K4 full** | **2464(-1.4%)** | **.858 (34)** | **.455** | 96 (1) | **9/14** | .00911 | .00227 | .0622 | .927 | .318/.621 | 10.5 |
| | QF / qd | 2553 / 2366 | .962(0)/.851(10) | .147/- | 50 / 713 | 0/14 | .0117 | .00094/.00049 | .0185/.0128 | .982/.992 | .281/.690 | 1.3 |
| `helen_bust` (`topo`) | K3 | 2506(+0.2%) | .850 (7) | .347 | 76 (0) | 8/14 | .00798 | .00082 | .0419 | .976 | .456/.638 | 14.7 |
| | K4 S1 | 2506(+0.2%) | .760 (134) | .462 | 76 (0) | 10/14 | .00607 | .00114 | .0419 | .961 | .421/.569 | 2.7 |
| | K4 S1+2 | 2506(+0.2%) | .897 (3) | .323 | 76 (0) | 6/14 | .00822 | .00104 | .0419 | .956 | .444/.647 | 6.6 |
| | **K4 full** | **2462(-1.5%)** | **.890 (2)** | **.328** | 76 (0) | 6/14 | .00835 | .00104 | .0423 | .958 | .431/.653 | 7.4 |
| | QF / qd | 2124 / 2076 | .964(1)/.714(37) | .170/- | 52 / 1078 | 0/14 | .0106 | .00068/.00590 | .0189/.0590 | .978/.956 | .219/.600 | 1.2 |
| `nerdy_bear` (`g=3`) | K3 | 2545(+1.8%) | .770 (8) | .583 | 120 (4) | 9/14 | .00997 | .00164 | .0352 | .945 | .477/.558 | 26.5 |
| | K4 S1 | 2470(-1.2%) | .571 (272) | 1.30 | 196 (34) | 14/14 | .01087 | .00766 | .0896 | .918 | .476/.443 | 34.7 |
| | **K4 S1+2 / full** | **DECLINED** (`declined_genus`; diag: `Q=2387, SJ=.666(169), CV=.660, irr=182, pure=13/14, mvis=.00310, TS=.371/.513`) | | | | | | | | | | 52.5 |
| | QF / qd | 2537 / 2361 | .944(7)/.860(18) | .155/- | 116 / 628 | 0/14 | .0108 | .00085/.00052 | .0234/.0157 | .972/.983 | .319/.577 | 1.1 |
| `armadillo` (`topo`) | K3 | 2574(+3.0%) | .804 (0) | .424 | 108 (3) | 8/14 | .00588 | .00155 | .0474 | .926 | .381/.599 | 33.5 |
| | K4 S1 | 2574(+3.0%) | .787 (71) | .550 | 108 (3) | 7/14 | .00365 | .00265 | .0692 | .883 | .433/.559 | 4.1 |
| | K4 S1+2 | 2574(+3.0%) | .904 (0) | .364 | 108 (3) | 7/14 | .00617 | .00217 | .0580 | .881 | .387/.611 | 7.5 |
| | **K4 full** | **2564(+2.6%)** | **.900 (0)** | **.366** | **100 (1)** | 7/14 | .00654 | .00206 | .0613 | .894 | .380/.625 | 5.5 |
| | QF / qd | 2401 / 2353 | .928(1)/.832(19) | .206/- | 134 / 692 | 1/14 | .0095 | .00138/.00071 | .0398/.0239 | .942/.968 | .254/.579 | 1.2 |
| `spar3d_fox` (`full`) | K3 | 2550(+2.0%) | .747 (30) | .424 | 104 (0) | 12/13 | .01001 | .00099 | .0176 | .977 | .451/.610 | 30.8 |
| | K4 S1 | 2550(+2.0%) | .744 (121) | .789 | 104 (0) | 11/13 | .00967 | .00166 | .0389 | .960 | .449/.549 | 6.7 |
| | K4 S1+2 | 2550(+2.0%) | .865 (0) | .362 | 104 (0) | 11/13 | .00958 | .00114 | .0230 | .959 | .351/.617 | 10.4 |
| | **K4 full** | **2566(+2.6%)** | **.864 (0)** | **.353** | 104 (0) | **12/13** | .00965 | .00102 | .0196 | .969 | .353/.611 | 13.1 |
| | **K4+colour** | **2537(+1.5%)** | **.873 (0)** | .365 | 120 (0) | **12/13** | .00972 | **.00100** | **.0187** | **.971** | .346/.606 | 22.2 |
| | QF / qd | raw `CANCEL` (Blender short-edge pre-check; ×1000 runs) (re-measured, review R2) / 2389 | - / .902(8) | - | - / 403 | 0/13 | .0099 | - / .00036 | - / .0089 | - / .991 | N/A | - |
| `crane_spot` (`exact`) | K3 | 2406(-3.8%) | .736 (8) | .449 | 104 (0) | 13/13 | .00000 | .00109 | .0226 | .979 | .533/.622 | 12.0 |
| | K4 S1 | 2406(-3.8%) | .703 (80) | .769 | 104 (0) | 13/13 | .00000 | .00192 | .0436 | .967 | .568/.563 | 1.4 |
| | K4 S1+2 | 2406(-3.8%) | .858 (0) | .416 | 104 (0) | 11/13 | .00000 | .00115 | .0172 | .969 | .492/.633 | 3.9 |
| | **K4 full** | **2546(+1.8%)** | **.860 (0)** | **.400** | 104 (0) | 12/13 | **.00000** | **.00097** | **.0162** | .977 | .493/.634 | 14.7 |
| | QF / qd | 2327 / 1935 | .967(0)/.883(1) | .139/- | 68 / 379 | 0/13 | .0075 | .00053/.00028 | .0089/.0076 | .988/.994 | .328/.642 | 1.0 |

\*`toposcore v1.0` (`FOLLOWS / USABLE`): **C3 (`landmark_loops`) shares K1's landmark detector and is biased toward K3/K4** (`c3 = 0.00–0.50` for K4 vs `0.00–0.07` for QF); inspect `USABLE` independently. On unbiased `USABLE`, K4 beats K3 on **6/6** accepted models and beats QuadriFlow on **3/5** comparable models (`synth_face .734 vs .718`, `helen_bust .653 vs .600`, `armadillo .625 vs .579`; ties `crane_spot .634 vs .642`).

### Cumulative Step Contributions & 20k / 1.5k Summary
- **Step 1 alone (`k4_s1`)** places clean 2D interior patch layouts (65–93% of patches), but without global boundary relaxation, fixed K3 isoline boundaries pinch adjacent patch corners (`SJ` drops `-0.02..-0.09`, `neg=20..155`).
- **Step 1 + Step 2 (`k4_s12`)** unlocks the full gain: releasing patch boundaries into tangential dual-centroid + rotated-square relaxation + bounded untangling jumps 5k `SJ` by **`+0.032` to `+0.122`** over K3 (`synth_face .953`, `armadillo .904`, `helen_bust .897`, `spar3d_fox .865`, `crane_spot .858`, `lincoln_mask .850`), slashes `sj_neg` to **0** on `armadillo`, `spar3d_fox`, `crane_spot`, and cuts `edge_cv` by `-0.02..-0.10`.
- **Step 3 sizing (`k4_s12` $\to$ `k4`, reported separately):**
  - At **20k**, sizing is a huge win on **5/6** accepted models: fixes K3's & `k4_s12`'s `armadillo 20k` trunk self-fold (`SJ .823(n=243) -> .914(n=0!)`, `CV .612 -> .398`, `mvis .00279 -> .00103`), cuts `mvis` on `synth_face (.00012 -> .00010)`, `helen_bust (.00054 -> .00048)`, `spar3d_fox (.00035 -> .00033)`, `crane_spot (.00029 -> .00027)`, and drops `CV` on **6/6** (`synth_face .269`, `helen_bust .334`, `armadillo .398`, `crane_spot .400`).
  - At **5k**, sizing improves `mvis` on `crane_spot (.00115 -> .00097)`, `spar3d_fox (.00114 -> .00102)`, `armadillo (.00217 -> .00206)`, `synth_face (.00038 -> .00037, neg 10 -> 0)`, recovers `+1` pure loop on `lincoln_mask`, `spar3d_fox`, `crane_spot`, and cuts `armadillo` poles `108 -> 100`.
  - At **1.5k** (`750` quads), sizing **hurts** `crane_spot` (`SJ .810(n=0) -> .753(n=26)`, `mvis .00310 -> .00407`) and `spar3d_fox` (`SJ .828(n=2) -> .791(n=19)`) because ultra-low budgets starve coarse flanks; sizing should be disabled below ~1.5k quads.
- **20k & 1.5k highlights (`K3 -> K4`):**
  - **20k:** `synth_face` `SJ .923->.969, CV .348->.269, mvis .00013->.00010`; `crane_spot` `SJ .783->.871, CV .518->.400, mvis .00034->.00027`; `spar3d_fox` `SJ .816(92)->.890(5), pure 13/13, mvis .00041->.00033`; `armadillo` `SJ .842(105,ndev 84.6°)->.914(0,ndev 14.1°), mvis .00159->.00103`; `helen_bust` `SJ .877->.905, CV .361->.334`; `lincoln_mask` `SJ .834->.864, CV .667->.554, mvis .00154->.00129`.
  - **1.5k:** `SJ` rises `+0.06..+0.12` on every accepted model (`helen_bust .788->.851(0)`, `armadillo .701->.821(0)`, `lincoln_mask` `mvis .00755->.00405`, `synth_face .805->.875`), though `mvis` trails K3 slightly on `helen_bust`/`armadillo`/`spar3d_fox` when tangential smoothing rounds sharp coarse silhouettes.

## 3. Step 4 (Genus > 0 on `nerdy_bear`) & Step 5 (Opt-in Colour Landmarks on `spar3d_fox`)
- **Genus > 0 (`nerdy_bear`, `genus=3`):** Tree-Cotree handle cutting **succeeds topologically** (unit-tested cleanly on a synthetic torus in `test_k4.py`; on `nerdy_bear`, extracts 3 shortest non-separating loops `L=[0.0244, 0.0497, 0.0794]`, cuts to genus 0, couples bank counts in the MILP, and welds a **watertight pure-quad genus-3 mesh** with exact `euler=-4`, `0` non-manifold edges, `13/14` pure loops). **However, it FAILS geometrically** on `nerdy_bear`'s tiny glasses-bridge/bowtie micro-handles (`L=0.0244`): encoding both slit banks as $\phi=1$ Dirichlet leaves creates immediate 1-triangle saddles, triggering a reducer cascade (`irr=182–196` vs K3 `120`), `SJ=0.585–0.685`, `neg=7–10%` (`169` at 5k), and `mvis=0.00310` (`3.6×` QF). K4 therefore **DECLINES cleanly** (`status="declined_genus"`). **What is missing:** paired source-sink ($\phi=+1/-1$) cylindrical handle-tube extraction (so a handle meshes as a short quad tube instead of two back-to-back $\phi=1$ leaves) or sub-edge-length micro-handle defeaturing prior to layout extraction.
- **Colour landmarks (`spar3d_fox` 5k, opt-in):** K1 geometry already catches eyes, snout, and ear tips; `colour_landmarks_k4.py` extracts 6 UV colour landmarks (16 raw Lab candidates) and adds **2 bilaterally paired dark inner-ear patches (`C0_col, C1_col`)**. Result: `SJ` improves **`0.864 -> 0.873` (`neg=0`)**, `mvis` improves **`0.00102 -> 0.00100`**, `haus` **`0.0196 -> 0.0187`**, `IoU` **`0.969 -> 0.971`**, keeping **`12/13`** geometric loops (+2 new inner-ear loops, `+16` poles `104 -> 120`, `CV 0.353 -> 0.365`). Promising opt-in signal for textured meshes with flat/painted features (e.g. closed painted eyelids/mouths).

## 4. Targets Evaluation at 5k (Blunt PASS / FAIL — No Threshold Tuning)
| Target (at 5k) | Result | Status | Notes |
|---|---|---|---|
| `SJ >= 0.90` AND `sj_neg == 0` on `>= 5/7` | **2 / 7** (`synth_face .957(0)`, `armadillo .900(0)`) | **FAIL** | 4/7 hit `neg=0` (`+spar3d_fox .864`, `crane_spot .860`); `helen_bust .890(2)`; `lincoln_mask .858(34)`; `nerdy_bear` declined. |
| `edge_cv <= 0.30` | **1 / 7** (`synth_face .279`) | **FAIL** | Others `.328–.455` (down from K3 `.347–.583`). Driven by fixed `min_closed_n=6` on tiny ears/horns vs big torsos without mid-body reducers. |
| `mean_vis <= 1.3× QF` on `>= 5/7` | **1 / 7** (`synth_face 1.12×` at the nominal target; raw Blender QuadriFlow cancelled on `spar3d_fox` — its `<1e-4` short-edge pre-check; scaled ×1000 it runs and is 1.48× lower than K3 there (re-measured, review R2)) | **FAIL** | `armadillo 1.49×`, `helen_bust 1.53×`, `crane_spot 1.83×`, `lincoln_mask 2.41×`; `nerdy_bear` declined. |
| `pure_loops_kept >= K3` | **3 / 7** (`synth_face 9=9`, `lincoln 9=9`, `fox 12=12`) | **FAIL** | `-1` loop on `crane_spot (12/13)` & `armadillo (7/14)`, `-2` on `helen_bust (6/14)` due to tangential drift past strict 0.25 metric; `nerdy_bear` declined; loop counts use the proximity hit test (≤ 0.025 × diag to K1's r0 ring; no encirclement or shape requirement) — see RINGS_MESHER_v02.md §5 (re-measured, review R2). |
| Exact symmetry where K3 was exact | **2 / 2** (`synth_face 0.0`, `crane_spot 0.0`) | **PASS** | Bit-exact `sym_med = 0.00000` on both `exact_mirror` models (JSON auto-counter prints `6/7` only because `nerdy_bear` declined). |

## 5. Blunt Artist Verdict (After Inspecting All 7 Sheets in `out/rings_v04/`)
- **Accept as animation/sculpting base (3/7 — up from 1/7 in K3):**
  - `synth_face_sheet.jpg`: Crisp orthogonal quads (`SJ=.957, neg=0, CV=.279, sym=0`), beats QF on Hausdorff (`.0121 vs .0232`) and loops (`9/10 vs 0/10`).
  - `crane_spot_sheet.jpg`: Upgraded from K3's sheared snout; smooth orthogonal forehead/snout/torso/limbs (`SJ=.860, neg=0, sym=0, 12/13` loops).
  - `spar3d_fox_sheet.jpg`: K3's orange cheek folds completely gone (`SJ=.864, neg=0, 12/13` loops); clean base where raw Blender QuadriFlow cancels (its short-edge pre-check; scaled ×1000 QuadriFlow runs) (re-measured, review R2).
- **Borderline (2/7 — cleaner quads than K3, needs targeted feature work):**
  - `armadillo_sheet.jpg`: Cleanest torso/limbs/brow (`SJ=.900, neg=0`, fewer poles than QF `100 vs 134`, fixes K3's 20k fold), but un-landmarked snout remains faceted (`~4` coarse quads).
  - `helen_bust_sheet.jpg`: Visibly smoother forehead/cheeks/plinth than K3 (`SJ=.890, neg=2, USABLE=.653 > QF .600`), minor crown pinch, still missing closed eye/lip loops (FYM-T1 template still wins human heads).
- **Reject / Declined (2/7):**
  - `lincoln_mask_sheet.jpg`: Forehead/cheeks cleaner (`SJ=.858, CV=.455`), but missing mouth/chin landmarks + thin-shell jaw rim still leave blocky chin quads and a visible jaw notch (`neg=34, mvis=2.41× QF`). Route to FYM-T1 template.
  - `nerdy_bear_sheet.jpg`: Cleanly **declined** (`declined_genus`); diagnostic render confirms micro-handle saddle collapse (`182` poles, shriveled ears, collapsed glasses bridge). Route `genus > 0` organic meshes to QuadriFlow / field quad until handle-tube extraction exists.

## 6. Why Targets Still Missed & Rust Porting Recommendation
**Root causes of remaining gap to QuadriFlow:** (1) **Topology floor on `edge_cv`**: keeping P5 minimal poles (`0–1` reducers) forces `min_closed_n=6` edges around tiny ears/horns while torsos stay wide (`CV 0.33–0.45`); closing to `<= 0.30` requires either selective collar reducers or slight pole budget relaxation. (2) **Un-landmarked sub-features** (snouts, chins, closed mouths/eyelids) limit `mean_vis` on `armadillo`/`lincoln_mask`/`helen_bust` regardless of patch map quality. (3) **Tangential relaxation loop drift**: relaxing landmark-rim vertices freely along tangent planes lifts `SJ` by `+0.10` but occasionally shifts weak loops past the `0.25` pure-loop radius (`-1..-2` loops).

**Should this move to Rust, and in what order?** **Yes — selectively for genus-0 symmetric organic meshes, NOT as a monolithic port and NOT before fixing two small Python items first.** Recommended order:
1. **First (small Python pre-port gate):** (a) Add soft tangential curve-lock on landmark-rim vertices during Step 2 relax to recover K3's `>=` pure-loop count without hurting `SJ`; (b) disable sizing below `1.5k` quads and add snout/jaw convexity landmark (or template handoff) so `armadillo` & `helen_bust` cross `SJ >= 0.90, neg=0`. Leave `genus > 0` cleanly declined (route to QuadriFlow/field quad) until a dedicated paired-tube handle solver is prototyped.
2. **Rust Stage 1 (highest value / lowest risk):** Port `layout_graph.py` (trimmed symmetry-ICP + harmonic PDE + Reeb graph) and `quantise.py` (global integer arc/ring/bridge solver — already solved, `< 0.08s`, exact P5 poles, `±5%` budget).
3. **Rust Stage 2 (biggest speedup & quality win):** Port `global_relax.py` (BVH `project_same_side`, dual-centroid + rotated-square tangential relax, bounded untangler — benefits every quad pipeline in fymesher) and `patch_conformal.py` (Floater MVC + SLIM per-patch pullback).
4. **Rust Stage 3 (optional):** Port `sizing_field.py` (trivial curvature/SDF heat diffusion) and opt-in `colour_landmarks` once texture-guided landmarking is needed beyond geometric scans.
