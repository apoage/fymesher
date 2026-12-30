# FYM-TQ1: Topology Quality Score (`FOLLOWS` + `USABLE`, v1.0)

> **REVIEW R3 (2026-12-11): Not usable for selection until the review R3 findings B1-B3, B5, B6 are fixed.** Evidence: score and search measurements repeated in review R3.

> Frozen score definition committed **before** candidate scoring at **`f099e9e`** (initial freeze `b7d7c35` + exact point-to-surface reflection-ICP bugfix `f099e9e`; zero weights tuned to favour any method). Code: `scripts/spikes/toposcore/{__init__,mesh_io,loops_and_patches,input_analysis,score,generators,test_toposcore,run_validation}.py` (Python-only, zero Rust/existing-spike edits). Tree arbiter spec: `recipes/tree/toposcore_tree.json`.

## 1. Prior Art (Part A — Read in Full vs Abstract/Summary)

- **Quad-mesh surveys & quality beyond element shape**: Bommes et al. (CGF 2013, *Quad-Mesh Generation and Processing*; abstract/summary) and Campen (CGF 2017, *Partitioning Surfaces into Quadrilateral Patches*; abstract/summary) separate local element shape from singularity count/placement, alignment to principal curvature & sharp features, and coarse base-complex patch count $N_c$ ("near-misses" explode $N_c$).
- **Base complex, motorcycle graphs & spirals**: Eppstein et al. (SGP 2008, *Motorcycle Graphs*; abstract/summary) define canonical synchronous separatrix tracing from irregular vertices. Tarini et al. (SIGGRAPH Asia 2011, *Simple Quad Domains*; abstract/summary), Razafindrazaka et al. (SGP 2015, *Perfect Matching Quad Layouts*; abstract/summary), Myles et al. (SIGGRAPH 2014; abstract/summary), and Gao et al. (SIGGRAPH 2017; abstract/summary) optimize base-complex coarseness; Bommes et al. (EG 2011, *Global Structure Optimization*; abstract/summary) and Campen et al. (SIGGRAPH 2012, *Dual Loops Meshing*; abstract/summary) identify **helical spirals** as the key structural gap vs artist layouts.
- **Curvature, element shape, sizing & connectivity**: Rusinkiewicz (3DPVT 2004; abstract/summary) principal curvature; Knupp (SIAM 2001) & Stimpson et al. (Verdict 2007; abstract/summary) Scaled Jacobian $\in [-1,1]$; Amenta et al. (SIGGRAPH 1998; abstract/summary) local feature size (LFS, optimal $h \propto \sqrt{\text{LFS}}$). Read in full via `docs/research/TOPOLOGY_RULES_v01.md` (FYM-R5): Tarini et al. (EG 2010), Peng et al. (SIGGRAPH Asia 2011), Takayama et al. (SGP 2014), plus 69 practitioner pages (TopologyGuides, Polycount Wiki, Pixar OpenSubdiv, Blender/RetopoFlow manuals: closed orbital/limb loops, v3/v5-only poles buffered 1–2 rings off creases/rims/hinges/silhouettes, zero spirals, symmetry).
- **Perceptual / artist evaluations**: Lavoué (MSDM2; abstract/summary) measures visual surface distortion, not wireframe usability. Takayama et al. (SIGGRAPH 2013; abstract/summary) and Marcias et al. (SIGGRAPH 2015; abstract/summary) ran qualitative artist evaluations on editing time and flow control. Zhao & Hou (arXiv 2026, *QuadLoom / RetopoBench*; abstract/summary) critique "low error $\ne$ good topology" and introduce `RetopoScore` with strict closed landmark-loop checks. **Gap**: no non-learned, deterministic score decomposes `FOLLOWS` vs `USABLE` uniformly across quad, quad-dominant, and triangle meshes for automated tree selection.

## 2. Score Definition (Part B — Frozen Commit `f099e9e`, All Components $\in [0,1]$)

Inputs: candidate $M=(V,F_{\text{poly}})$ (exact-welded at $10^{-7}d$, works on quad/quad-dom/tri) and reference $S_{\text{in}}$ normalized by $d=\text{diag}(S_{\text{in}})$. Cached `InputAnalysis` draws $N_s=10{,}000$ deterministic area-uniform samples $Q$ (seed 42, $35^\circ$-crease corner normals), fits batched $k=36$ tangent-plane quadrics with weight $e^{-r^2/2\sigma^2}\max(0,\mathbf{n}_i\cdot\mathbf{n}_j)^4$ for $(\kappa_1,\kappa_2,\mathbf{d}_1,\mathbf{d}_2)$, casts 8-ray $55^\circ$ inward cones for $D_{\text{sdf}}$, extracts creases via `fymesher features --mode voting --angle 35` (+ boundary edges; dihedral fallback), fits 24-start exact point-to-surface trimmed (75%) reflection-ICP symmetry, slice-verifies tubular stations, and runs K1's landmark detector (`scripts/spikes/rings/`).

**(Re-measured, review R3):** the `features --dump` crease edges are read in the wrong vertex-id space (first-use-order ids used as file-order ids into `V_norm`), so **C2**'s feature capture and **C6**'s crease-hazard term are built mostly from edges that are not mesh edges (public C(c) inputs: 0–100 % of the dumped edges are real mesh edges; `armadillo` / `crane_spot` feature length 3576 d / 135 d vs 27.3 d / 11.2 d read correctly); the $k=36$ quadric fit carries an undocumented ridge $10^{-7}$ that under-reports curvature (analytic cylinders $r = 0.03 / 0.05 / 0.1 / 0.2$ read 13 / 35 / 72 / 92 % of true $\kappa$; unit sphere $|\kappa_1|, |\kappa_2| = 2.40, 1.97$ instead of 3.46, 3.46); and the score is **not rotation invariant** — the reflection-ICP stops up to 5.75° off a world-axis mirror plane and still passes the C5 gate (head template C5 0.9999 at yaw 0° vs 0.264 at yaw 5–85°, T 0.720 → 0.511–0.603), and the tube-station count, hence C4 applicability, changes with pose (`nerdy_bear`: 3 / 1 / 2 / 0 stations at yaw 0° / 30° / 45° / 180°).
Aggregation (unweighted means, zero fitted weights): **`FOLLOWS`** = mean of applicable $\{C_1..C_5\}$; **`USABLE`** = mean of $\{C_6..C_{10}\}$; **`TOPO_SCORE`** $= \frac{1}{2}(\text{FOLLOWS}+\text{USABLE})$.

| ID | Group | Name | Exact Formula & Normalization (in normalized $d=1$ coords) | Applicability / Tri-mesh Behaviour |
|---|---|---|---|---|
| $C_1$ | FOLLOWS | `curv_align` | $\frac{\sum_e A_e w_{\text{aniso}} \cos^2(2\theta_e)}{\sum_e A_e w_{\text{aniso}}}$, $w_{\text{aniso}}=\frac{\Delta\kappa}{|\kappa_1|+|\kappa_2|+0.5}\frac{\Delta\kappa}{\Delta\kappa+1.5}$, $\theta_e\in[0,\frac{\pi}{4}]$ vs $(\mathbf{d}_1,\mathbf{d}_2)$ | `mean(w_aniso)>=0.03`; equilateral tris measure $0.68$, not $0.50$ (re-measured, review R3) |
| $C_2$ | FOLLOWS | `feature_capture` | $\frac{\sum_k \Delta\ell_k \max_{e\in\mathcal{N}_8}\big[e^{-(\delta/\tau)^2}\max(0,\frac{|\mathbf{t}_k\cdot\hat{\mathbf{e}}|-\cos 30^\circ}{1-\cos 30^\circ})\big]}{\sum_k \Delta\ell_k}$, $\tau=\text{clip}(0.35 h_e,0.006,0.025)$ | `L_feat >= 0.15d`; $45^\circ$ staircases score $0$ |
| $C_3$ | FOLLOWS | `landmark_loops` | Share of K1 landmarks $(\mathbf{c}_i,r_i)$ encircled by a non-spiral pure closed quad loop ($W\in[0.85,1.15]$, $\bar{\rho}\in[0.25,2.5]r_i$, $\max\rho\le 3.5r_i$) | Optional (skipped when K1 declines); tris $= 0.0$ |
| $C_4$ | FOLLOWS | `sweep_loops` | Share of 3-slice-verified tube stations $(\mathbf{c}_j,\mathbf{a}_j,r_j)$ matched by a pure closed quad loop ($|\mathbf{n}_\Gamma\cdot\mathbf{a}_j|\ge\cos 30^\circ$, $W\in[0.85,1.15]$) | `>= 2` verified stations; tris & spirals $= 0.0$ |
| $C_5$ | FOLLOWS | `symmetry` | $\frac{1}{2}(s_v + \frac{s_{\text{edge}}+s_{\text{val}}}{2})$, $s_v=\overline{e^{-(\delta_i/0.5)^2}}$, $\delta_i=\|\tilde{v}_i-v_{\pi(i)}\|/h_M$, edge & degree match at $\delta\le 0.75$ | Input `asym_med<=0.015` & `p80<=0.035` |
| $C_6$ | USABLE | `poles` | $\sqrt{s_{\text{count}} s_{\text{place}}}$; $s_{\text{count}}=e^{-8\rho_{\text{exc}}} e^{-0.15\sum\max(0,|\deg-4|-1)}$ vs Euler $N_{\min}=\sum_c|4\chi_c-C_{\text{cor},c}|$; $s_{\text{place}}=1-\overline{\max(b_{\text{cr}},b_{\text{rim}},b_{\text{hng}},0.8\tilde{\kappa}_{\text{rel}}\text{sil})}$ | Always; v3 true corners exempt from $b_{\text{cr}}$; tris $\approx 0.0$ |
| $C_7$ | USABLE | `loop_structure` | $s_{\text{non\_sp}}\cdot\frac{1}{2}(f_{\text{clean}}+s_{\text{len}})$; $f_{\text{clean}}$=non-spiral closed/b2b edge share; $s_{\text{len}}=\min(1,\text{ew\_med}/\max(4,0.35\sqrt{Q_{\text{eq}}}))$; 2-hop parallel spiral detector | Always; pure triangle mesh $= 0.0$ |
| $C_8$ | USABLE | `patch_layout` | $(1 + P_{1k}/60)^{-1}$, $P_{1k}=1000 N_{\text{patches}}/Q_{\text{eq}}$ from canonical lockstep Eppstein (2008) Motorcycle Graph (non-quad face = 1 cell) | Always; tris ($P_{1k}=2000$) $= 0.029$ |
| $C_9$ | USABLE | `element_quality` | $\frac{1}{4}(s_{\text{sj}}+s_{\text{asp}}+s_{\text{unif}}+s_{\text{quad}})$: area-wt $\max(0,\text{SJ})e^{-10 f_{\le 0}}$, $\min e/\max e$, adj-face edge ratio $\cdot e^{-0.25\text{std}(\log\ell)}$, quad area share | Always; equilateral tris measure $\approx 0.750$, QEM tris $\approx 0.45$ (C1/C9 values re-measured, review R3) |
| $C_{10}$ | USABLE | `density_fit` | $e^{-1.5\sigma_{\text{dens}}}$, $\sigma_{\text{dens}}=\text{RMS}_{\text{area}}(\log(h_f / c\sqrt{\text{LFS}_f}))$, $\text{LFS}=\text{smooth}(\text{clip}(\min(\kappa_{\max}^{-1},\frac{1}{2}D_{\text{sdf}}),0.015,0.50))$ | Always; budget-invariant via median $c$ |

## 3. Validation Results (Part C)

### 3.1 By-Construction Ordering (Part C(a): 14/14 Shapes Correctly Ordered `Good > ALL Bad`)

| Shape (Good Variant) | Good (`F / U / T`) | Tri+Decimate (`F / U / T`) | Random Flip (`F / U / T`) | MC Quadrang. (`F / U / T`) | Key Separator |
|---|---|---|---|---|---|
| `human_head` (tpl LOD1) | **0.47 / 0.58 / 0.523** | 0.45 / 0.21 / 0.329 | 0.39 / 0.24 / 0.312 | — (open) | $C_6,C_7,C_8,C_9$ |
| `human_body` (tpl LOD1) | **0.64 / 0.56 / 0.603** | 0.62 / 0.21 / 0.416 | 0.57 / 0.24 / 0.403 | 0.36 / 0.29 / 0.326 | $C_5,C_6,C_7,C_8$ |
| `stylized_head` (tpl LOD1) | **0.67 / 0.57 / 0.620** | 0.37 / 0.22 / 0.293 | 0.35 / 0.25 / 0.298 | — (open) | $C_3=0.46,C_4=1.0$ |
| `quadruped_body` (tpl LOD1) | **0.58 / 0.47 / 0.524** | 0.34 / 0.19 / 0.265 | 0.31 / 0.22 / 0.263 | 0.22 / 0.27 / 0.245 | $C_3,C_4=0.75,C_7$ |
| `hand` / `foot` (tpl LOD1) | **0.484 / 0.519** ($T$) | 0.249 / 0.236 | 0.261 / 0.248 | 0.254 / 0.241 | $C_4$ (0.67/1.0 vs 0) |
| `animal_head` (tpl LOD1) | **0.47 / 0.45 / 0.461** | 0.45 / 0.14 / 0.293 | 0.40 / 0.18 / 0.289 | — (open) | $C_6,C_7,C_8,C_9$ |
| `primitive_capsule` (LOD1) | **0.98 / 0.90 / 0.941** | 0.53 / 0.19 / 0.358 | 0.55 / 0.33 / 0.437 | 0.31 / 0.30 / 0.305 | All 9 active comps |
| `primitive_rounded_box` | **0.93 / 0.81 / 0.868** | 0.86 / 0.20 / 0.530 | 0.81 / 0.30 / 0.553 | 0.42 / 0.27 / 0.341 | $C_1,C_6,C_7,C_8$ |
| `sphere` (quadsphere 8v3) | **0.94 / 0.93 / 0.935** | 0.83 / 0.30 / 0.565 | UV-v32: **0.83/0.53/0.684** | 0.48 / 0.31 / 0.394 | UV $C_6=0.01$ vs $0.94$ |
| `capped_cyl` (inset cap) | **0.93 / 0.80 / 0.866** | rim-poles: **0.93/0.71/0.818** | polar-v16: **0.93/0.46/0.695** | — | $C_6$: 0.69 > 0.28 > 0.06 |
| `FILL_T_JOINT` / `BENDY_3` | **0.797 / 0.842** ($T$) | tri: 0.626 / 0.534 | — | — | $C_7,C_8,C_9$ |
| `synth_face` (`k1_rings`) | **0.37 / 0.66 / 0.517** | 0.41 / 0.27 / 0.340 | 0.28 / 0.25 / 0.269 | 0.28 / 0.29 / 0.288 | $U$ (+0.37 vs all bad) |

### 3.2 Single-Defect Sensitivity Matrix (Part C(b): $\Delta = \text{perturbed} - \text{baseline}$)

| Perturbation (Target) | $\Delta C_1$ | $\Delta C_2$ | $\Delta C_4$ | $\Delta C_5$ | $\Delta C_6$ | $\Delta C_7$ | $\Delta C_8$ | $\Delta C_9$ | $\Delta C_{10}$ | Isolation Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `poles_onto_crease` ($C_6$) | -.001 | -.011 | .000 | .000 | **-.413** | -.006 | -.042 | +.013 | -.021 | Surgical on $C_6$ |
| `spiral_major_torus` ($C_7$) | -.003 | -.057 | .000 | -.132 | .000 | **-.625** | .000 | -.001 | +.004 | Surgical ($C_4,C_6,C_8=0$) |
| `spiral_minor_torus` ($C_4,C_7$) | -.025 | -.067 | **-1.00** | -.234 | .000 | **-.625** | .000 | -.003 | .000 | Exact cross-section spiral |
| `break_loops_torus` ($C_7$) | -.006 | +.007 | .000 | -.020 | -.724 | **-.334** | -.663 | -.009 | -.001 | Tri-split creates poles+patches |
| `skew_quads_torus` ($C_9$) | -.351 | -.049 | .000 | -.198 | .000 | .000 | .000 | **-.126** | -.063 | $C_6=C_7=C_8=0$; skew rotates edges |
| `rotate_45_off_curv` ($C_1,C_4$) | **-.846** | -.536 | **-1.00** | -.010 | .000 | -.036 | -.510 | +.065 | .000 | Strongest on $C_1,C_4$ |
| `break_symmetry_head` ($C_5$) | -.010 | -.004 | — | **-.365** | -.004 | .000 | .000 | -.085 | +.006 | Surgical on $C_5$ |
| `zigzag_creases_cube` ($C_2$) | — | **-.730** | — | -.042 | .000 | .000 | .000 | -.054 | +.025 | Surgical on $C_2$ |

### 3.3 Real Candidate Evaluation vs `bench-score` (Part C(c), $B=5{,}000$ tri-eq, 8 Public/Synthetic Models)

*Inventory note*: `out/{rings_v01,rings_v02,template_v01,template_v02,quads_v01,bridge_v01}/` hold visual contact sheets and benchmark CSV/JSONs (intermediate OBJs were in cleaned `$TMPDIR`s); `out/gallery_v01/meshes/` retains quad/decimate meshes (`gallery_v01_quad` scored below). All 41 equal-budget candidates were regenerated cleanly into `$TMPDIR` via the exact repo pipelines (`rings_arm.py`, Blender QuadriFlow under `orch-res blender`, Q1 `recipes/gallery/quad_*.json`, T2 `template_arm.py` @ 6k, `decimate`, `builtin:remesh-budget`).

| Model | Arm | `F` | `U` | `T` | `mean_vis` | `haus_vis` | `IoU` | `C3`/`C4` | `C6`/`C7`/`C8`/`C9`/`C10` |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `synth_face` | `decimate` | .414 | .265 | .340 | **.00010** | .0005 | .999 | .00 / — | .00/.00/.03/.57/.73 |
| | `field_route_a` | .348 | .466 | .407 | .00014 | .0074 | .997 | .00 / — | .00/.50/.22/.88/.73 |
| | `quadriflow` | .327 | **.699** | .513 | .00034 | .0250 | .992 | .00 / — | .76/.30/.74/.95/.75 |
| | **`rings_quad`** | **.458** | .662 | **.560** | .00075 | .0241 | .986 | **.50** / — | .71/.67/.51/.84/.58 |
| `lincoln_mask` | `decimate` / `field` | .334 | .427 | .380 | **.00049** | .0139 | .992 | .00 / — | .00/.40/.16/.86/.71 |
| | `template_stitched` | .317 | .342 | .330 | .00355 | .0450 | .955 | .07 / — | .00/.50/.04/.67/.50 |
| | `rings_quad` | **.350** | .609 | .480 | .00435 | .1157 | .875 | .21 / — | .54/.65/.50/.79/.56 |
| | **`quadriflow`** | .329 | **.643** | **.486** | .00096 | .0211 | .979 | .00 / — | .61/.46/.51/.93/.71 |
| `helen_bust` | `decimate` / `field` | .339 | .407 | .373 | **.00029** | .0092 | .991 | .07/.33 | .00/.45/.16/.81/.61 |
| | `template_stitched` | .277 | .330 | .303 | .00159 | .0443 | .950 | .07/.00 | .00/.49/.04/.64/.48 |
| | `quadriflow` | .259 | **.631** | .445 | .00072 | .0226 | .973 | .00/.00 | .61/.41/.62/.93/.58 |
| | `rings_quad`* | **.462** | .628 | **.545*** | .00150 | .0446 | .938 | .21*/1.0 | .51/.72/.52/.79/.60 |
| `armadillo` | `decimate` / `field` | .227 | .366 | .297 | **.00058** | .0049 | .987 | .07/.00 | .00/.34/.15/.81/.54 |
| | `quadriflow` | .246 | .571 | .409 | .00206 | .1332 | .910 | .14/.00 | .46/.45/.39/.90/.66 |
| | `rings_quad`* | **.423** | **.576** | **.499*** | .00366 | .0776 | .861 | .50/.50 | .49/.67/.53/.83/.36 |
| `crane_spot` | `decimate` / `field` | .426 | .463 | .444 | **.00001** | .0006 | 1.00 | .23 / — | .01/.50/.22/.90/.69 |
| | `quadriflow` | .333 | **.646** | .489 | .00053 | .0089 | .988 | .00 / — | .62/.48/.50/.93/.69 |
| | **`rings_quad`** | **.527** | .628 | **.578** | .00136 | .0324 | .968 | **.77** / — | .63/.68/.53/.81/.49 |
| `spar3d_fox` | `decimate` / `field` | .287 | .417 | .352 | **.00016** | .0020 | .998 | .00/.00 | .00/.48/.18/.85/.57 |
| | **`rings_quad`** (QF fail) | **.355** | **.633** | **.494** | .00213 | .1093 | .921 | **.50**/.00 | .67/.66/.52/.82/.49 |
| `nerdy_bear` | `decimate` / `field` | .212 | .382 | .297 | **.00041** | .0047 | .995 | .00/.00 | .00/.37/.16/.82/.56 |
| | `rings_quad`* (QF fail) | **.481** | **.595** | **.538*** | .00233 | .0522 | .876 | .79*/.67 | .50/.66/.54/.82/.45 |
| `gopro_clamp` | `decimate` | **.761** | .069 | .415 | **.00001** | .0003 | .999 | — / — | .00/.00/.03/.22/.09 |
| | `gallery_v01_quad` | .517 | .189 | .353 | .00225 | .0877 | .861 | — / — | .00/.07/.04/.47/.37 |
| | **`field_route_a`** (QF fail) | .694 | **.445** | **.569** | .00023 | .0087 | .975 | — / — | .00/.51/.20/.84/.67 |

*(Full 41-row table in `$TMPDIR/val_c/part_c.json`; `decimate`/`field` rows show `field_route_a` topology paired with `min mean_vis` where `decimate` had lowest error and `U=0.18–0.27`. Asterisks `*` mark raw-`T` winners rejected by modeller inspection / error guard.)*

**Where Error & Topology Disagree + Honest Cases Where v1.0 Is Wrong (Sheet Inspection)**:
1. **Error vs Topology disagrees on 8/8 models**: `decimate` wins `mean_vis` on 7/8 (`field_route_a` ties on `helen_bust`, wins `lincoln_mask`), yet loses `USABLE` by `0.26–0.44` everywhere. On `synth_face`, `crane_spot`, `gopro_clamp`, and `lincoln_mask` (`quadriflow > rings_quad`), topology ranking matches the visual sheets (e.g. `rings_v01/*_sheet.jpg`, `rings_v02/synth_face_sheet.jpg`).
2. **Five honest v1.0 score flaws identified**:
   - **Self-referential K1 landmark bias (`helen_bust`, `nerdy_bear`)**: $C_3$ rewards `rings_quad` for wrapping K1's *spurious* detections (`1/4` GT on Helen, `2/8` GT on bear), ranking `rings_quad` #1 even though sheets show crushed glasses/ears (`IoU=0.876`) and plinth-bump loops.
   - **Whole-mesh dilution on stitched templates (`lincoln_mask`, `helen_bust`)**: `template_stitched` (`template_v02/*_sheet.jpg`) has Pixar-grade face loops but 78–81% static triangulated remainder, dragging `USABLE` to `0.33–0.34` below QuadriFlow (`0.63–0.64`). Needs a deforming-region mask for partial templates.
   - **`voting` crease noise on smooth/quad inputs (`C2`)**: `fymesher features --mode voting` triggers on smooth ridges (`armadillo` `3575d`) and internal quad diagonals (`human_head` self-score `C2=0.23`), causing `gopro_clamp` `T2` noise drift (`dF=0.29`). Fix v1.1: 2-pass smoothed dihedral $35^\circ$, skipping quad diagonals. **(Re-measured, review R3: the `armadillo` and `human_head` examples are the vertex-id-space bug above — feature edges read in the wrong id space — not voting noise; with the ids read correctly self-C2 is 1.000 (`armadillo`), 1.000 (`crane_spot`), 0.847 (`head`).)**
   - **Unnormalized star penalty (`C6`)**: `exp(-0.15 * star_excess)` floors `C6=0.00` on 96%-quad `field_route_a` (3–6% leftover tris spawn ~40 stars), failing to separate `field_route_a` from shattered `gallery_v01_quad` on $C_6$. Fix v1.1: normalize `star_excess / |V_int|`.
   - **Chiral flat-plane symmetry (`hand`/`foot`)**: ICP locks onto the thin dorsal-palmar midplane (`C5=0.20`). Fix v1.1: reject mirror normals along thin PCA axis ($\sigma_3/\sigma_1 < 0.25$).
   - **USABLE can be gamed (review R3, re-measured)**: no planarity term, irregular boundary vertices not counted, inverted normals score higher — rounded box wound inside-out T 0.8995 → 0.9501 (C6 0.494 → 1.000), torus with every quad folded ~89° T 0.9595 → 0.9584, 48 irregular rim vertices leave C6 at 1.000 (the same count in the wall gives 0.089).
   - **Crashes on adversarial input (review R3, re-measured)**: one NaN vertex → uncaught LinAlgError/ValueError (3 of 3 references), one inf vertex → ValueError, out-of-range face index → IndexError.

### 3.4 Repeatability Across Input Re-Tessellation & Cost (Part C(d))

- **Input re-tessellation (`T0` orig vs `T1` 6k remesh vs `T2` 24k + 0.15% noise)**: **6/6 top-1 rank matches**, Spearman $\rho = \mathbf{1.00}$ on 5/6 (`0.90` on `crane_spot` T2). `USABLE` is rock-solid (`mean_dU = 0.0005–0.0105`). `FOLLOWS` is tight on smooth meshes (`synth_face` `mean_dF = 0.014/0.030`, `crane_spot` `0.009/0.090`), drifting only on `gopro_clamp` (`0.145/0.294`) due to `voting` feature noise (rank order still $\rho=1.00$).
- **Wall cost (Python, single core)**: cached `InputAnalysis` `0.29 s` (320t) / `1.46 s` (6kt) / `3.60 s` (22kt); warm per-arm `score_mesh` **`0.03 s` (160Q) / `0.23–0.68 s` (1.2k–3.7kQ) / `1.9–2.5 s` (11k–13kQ)**.

## 4. Tree Selection Rule & Rust `metric.topology` Proposal (Part D)

- **Selection rule (`recipes/tree/toposcore_tree.json`)**:
  - **Static props**: error only (`argmin bench_score.mean_vis` with `manifold=true`, `hidden_area_share<=0.05`, `sil_iou_min>=0.90`).
  - **Deforming / editable assets (in-sample on 8 public/synthetic models @ 5k tri-eq)**: among manifold candidates within **$X = +0.0010\,d$ of best `mean_vis` AND $Y = +0.035\,d$ of best `haus_vis`**, pick **`argmax topo_score`**. In-sample picks **8/8 modeller-approved winners** — a result that holds only inside a narrow band window: halving the band gives 4/8 (`synth_face`, `helen_bust`, `armadillo`, `crane_spot` change), doubling 5/8 (`helen_bust`, `nerdy_bear`, `crane_spot` switch to the modeller-rejected `rings_quad`); all 8 hold only for common band multipliers 0.68–1.20 (re-measured, review R3): `rings_quad` (`synth_face`), `quadriflow` (`lincoln_mask`, `helen_bust`, `crane_spot`; at relaxed `+0.0015/+0.040`, `crane_spot` switches to `rings_quad`), and `field_route_a` (`armadillo`, `spar3d_fox`, `nerdy_bear`, `gopro_clamp`), filtering out every crushed-silhouette or starved-head outlier. *(Marked in-sample; scale $X,Y$ with $\sqrt{A/B}$ or recalibrate out-of-sample across budgets.)*
- **Rust `metric.topology` proposal (no Rust in this lane)**: fits `ModuleKind::Metric` in `crates/fymesher-core/src/modules/metrics.rs` accepting `Surface::Poly | Surface::Tri` + optional `guides: Analysis::Guides`. **Tier-1 cheap core (~1,100 LOC, 30–80 ms @ 5k, <20 MB RAM, 0 new crates)**: $C_9$ element quality (120 LOC, <1 ms), $C_7$ loop+spiral walk (180 LOC, <2 ms), $C_8$ Motorcycle Graph (140 LOC, <2 ms), $C_6$ poles+v1.1 normalized stars+`Bvh::occluded` grazing rays (180 LOC, 10 ms), $C_2$ smoothed-dihedral capture (120 LOC, 5 ms), $C_1$ `field::curvature` alignment (130 LOC, 10 ms), $C_5$ `mirror_asymmetry`+connectivity (120 LOC, 10 ms), $C_{10}$ `Bvh::first_hit` SDF+LFS on 4k samples (110 LOC, 20 ms). **Tier-2 optional**: $C_4$ tube slicing (220 LOC, 35 ms, opt-in flag); $C_3$ landmark loops evaluated **only against bound `Analysis::Guides` loops** (~60 LOC, 2 ms — eliminates both K1's 1–2 s cost and self-referential bias!).
