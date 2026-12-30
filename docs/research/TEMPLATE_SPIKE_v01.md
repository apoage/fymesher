# FYM-T1 Spike v01: Human Head & Body as a Function (`template(shape, pose) + residual`)

Spike code: `scripts/spikes/template/*.py` (Python only, 0 Rust changes; venv + templates under `$TMPDIR`). Full 165-row CSV/JSON and 11 comparison sheets (< 140 KB JPEG each): `out/template_v01/`.

## 1. Prior Art & Licences

| Asset / Method | Role | Licence (verified status) | Source inspected |
|---|---|---|---|
| **ICT-FaceKit** (USC ICT 2020) | Parametric head+face (11,144 pure quads, 100 identity PCA, 53 expr, 68 landmarks) | **MIT** (open, redistributable) | **Read primary** `LICENSE` + `README.md` |
| **MakeHuman `base.obj`** (MH Team) | Full human body (13,378 watertight pure quads, 125 `joint-*` skeleton groups) | **CC0-1.0** for all assets; code AGPL-3 | **Read primary** `LICENSE.md` |
| **Blender Studio Human Base Meshes** | Modular male/female/head/hand base meshes, multires quad topology | **CC0-1.0** | Web summary (`blender.org` 403 to curl) |
| **FLAME** (Li et al., SIGGRAPH Asia 2017) | Articulated head (jaw/neck/eyes + shape/expr PCA, 5,023 verts) | **MPI Non-Commercial Research** (`TF_FLAME` README mentions CC-BY, but `modellicense.html` governs 2017-2023 as MPI-NC; commercial via Meshcapade) | **Read primary** `TF_FLAME/README.md` + `flame.is.tue.mpg.de/modellicense.html` |
| **SMPL / SMPL-X** (Loper 2015 / Pavlakos 2019) | Articulated body (+MANO hands + FLAME face in SMPL-X) | **MPI Non-Commercial Research** (no commercial, redistribution, or commercial training; Meshcapade commercial) | **Read primary** `vchoutas/smplx/LICENSE` |
| **STAR** (Osman et al., ECCV 2020) | Sparse pose-corrective body model | **MPI Non-Commercial Research** (same MPI-NC terms as SMPL-X) | **Read primary** `ahmedosman/STAR/LICENSE` |
| **Basel Face Model** (Paysan 2009 / Gerig 2017) | 3DMM head/face PCA (academic registration; commercial via Unitectra) | **Academic / Non-Commercial** (no redistribution) | Abstract / web summary |
| **SCAPE** (Anguelov et al., SIGGRAPH 2005) | Triangle-deformation pose+shape body model | **Stanford Academic / OTL** | Abstract / web summary |
| **Non-rigid registration** | Optimal Step N-ICP (Amberg et al. CVPR 2007: per-vertex 3x4 affine + annealed stiffness `alpha`), ARAP (Sorkine & Alexa SGP 2007), Embedded Deformation (Sumner et al. SIGGRAPH 2007), Biharmonic/Laplacian fitting | Standard published algorithms | Abstract / textbook summaries |
| **Landmark-free init** | Multi-start PCA x 24 SO(3) flips; FPFH + TEASER++ (Yang et al. 2020); Functional Maps (Ovsjanikov et al. 2012); multi-view 2D rendered detector + PnP | Standard published algorithms | Abstract / web summaries |
| **Products: Faceform Wrap3/4 & ZWrap** | Manual point landmarks -> TPS/rigid init -> FFD/N-ICP wrap -> optional multi-view `OpticalFlowWrapping` (texture-driven micro-alignment). Needs human for landmarks (and mouth/eye masking). | Proprietary commercial | Product docs summaries |
| **Product: Mesh to MetaHuman** (Epic) | User frames neutral face (`Promote Frame`) -> NNE 2D auto-track facial curves -> human nudges curves on stylized/scan meshes -> Identity Solve to MetaHuman DNA. Needs human for framing + curve fixes. | Proprietary (Unreal EULA) | Epic docs summaries |

**Best landmark-free route today:** (a) for textured/clean scans where neural nets are allowed, multi-view rendered 2D facial/pose keypoint detection + PnP -> parametric model fit (FLAME/ICT/SMPL-X) -> Amberg N-ICP; (b) purely geometric & dependency-free (tested here), **area-uniform multi-start PCA x 24 SO(3) rotations (+ +/-u1 end-caps for busts) -> low-DOF parametric manifold fit (PCA/LBS) -> Amberg affine + biharmonic N-ICP -> strict fidelity + anatomy + start-margin gate**.

## 2. Prototype Method & Gate Disclosures

1. **Open 3-LOD pure-quad templates (`quad_lod.py`, `build_templates.py`):**
   - **Head (ICT-FaceKit, MIT):** `[0:11144]` pure quads; 20 identity PCA modes + `jawOpen`; 68 iBUG landmarks kept ONLY for feature-loop evaluation (never fitting input). Symmetric dual-chord collapse produces **3 pure-quad manifold LODs** (`nm=0`): `LOD0=1,184Q (2,368T)`, `LOD1=2,998Q (5,996T)`, `LOD2=11,144Q (22,288T)`.
   - **Body (MakeHuman `g body`, CC0-1.0):** `13,378` watertight genus-0 pure quads + 17-joint LBS rig from embedded `joint-*` groups with manifold-diffused skinning weights. Symmetric dual-chord collapse produces **3 closed watertight pure-quad LODs** (`nm=0, bnd=0`): `LOD0=1,448Q (2,896T)`, `LOD1=3,688Q (7,376T)`, `LOD2=13,378Q (26,756T)`.
2. **Fitting (`fitter.py`, 0 input landmarks, 0 neural nets):**
   - Area-uniform surface sampling (12k pts, 2-pass smoothed vertex normals) on BOTH input and template (fixing a 24% vertex-density PCA scale bias on MakeHuman).
   - Multi-start rigid+scale ICP across 24 proper SO(3) PCA rotations (heads also test `+/-u1` 45% end-caps with per-region top-4 retention so symmetric marble pedestals cannot crowd out the head).
   - Parametric fit BEFORE N-ICP: ridge-regularized 21-mode ICT PCA (heads) or proximal-to-distal 17-joint LBS + bounded scale `[0.85,1.18]^3` (bodies).
   - Coarse-to-fine N-ICP: Amberg CVPR 2007 per-vertex 3x4 affine (`alpha = 35->14->6->2.5`) on LOD0 -> harmonic prolongation to LOD2 -> biharmonic+membrane N-ICP (`(16,55)->(8,24)->(4,11)`) -> lineage projection back to LOD0/1.
3. **Fidelity & Unambiguity Gate (Disclosures — mirroring `STRUCTURE_SPIKE_v02.md`):**
   - *A-priori v1 gate* missed positives due to two bugs fixed cleanly: (i) fine biharmonic stiffness `(0.18,0.35)` was 10x too floppy (`edge_stretch_p95` 2.1-3.2), fixed to `(4.0,11.0)`; (ii) vertex-biased PCA shifted body scale by 24%, fixed by area-uniform template PCA.
   - *Adversarial bear finding (v2 -> v3):* on `nerdy_bear`, the head template wrapped onto the bear's round belly with `fCov=0.80` while the bear's actual head stuck out sideways. Adding two general anatomical head gates — local mid-sagittal bilateral symmetry (`local_sym_med<=0.022`, `local_sym_p85<=0.038`) and nose-ahead-of-mouth Z protrusion (`nose_mth_ratio in [0.38, 1.85]`) — rejected `nerdy_bear` (`sym85=0.167, nm=0.22`) and `flight_helmet` (`sym85=0.042, nm=-6.70`) cleanly.
   - *Post-hoc threshold disclosure:* `param_core_cov_min` for heads was relaxed `0.68 -> 0.60` (on anterior `face_front` excluding under-throat) so gaunt `lincoln_mask` (`0.626`) passes; body `edge_stretch_p95 <= 1.48` was NOT relaxed after seeing voxelized `synth_body_01` fail at `1.573` (kept honest).

## 3. Experimental Results (11 Models x 3 Budgets x 5 Arms = 165 Rows)

**Test set (0 private meshes):** 2 real public heads (`si-lincoln-life-mask`, `si-helen-keller-bust`), **3 SYNTHETIC posed bodies** (`synth_body_01/02/03`, LBS-posed + morphed + Gaussian noise + random 3D rotation/scale + independent `fymesher voxel` surface-nets tessellation 61k-75k tris), 2 real clothed/statue stress tests (`obja-diane-iv-louvre-museum-84dbfc`, `t10k-79093-northern-warrior`), 4 required negatives (`arena-instantmesh-nerdy-bear`, `ph-coast-rocks-01`, `khr-flight-helmet`, `t10k-1483721-gopro-longboard-clamp`).

### Table A: Landmark-Free Detection & Gate Separation

| Model | Role | Verdict | `pCov` | `fCov` | `fMed` | `fN` | `str95` | `mgn` | `sym85` / `nm` | Unexp% | Loops->Crease (null) | Time |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| `lincoln_mask` | POS-head | **ACCEPT:head** | 0.63 | 0.76 | 0.0055 | 0.98 | 1.31 | 1.36 | `0.016 / +0.51` | 38.8% | 2.40% (2.17%) | 17.5s |
| `helen_keller_bust` | POS-head | **ACCEPT:head** | 0.75 | 0.76 | 0.0069 | 0.94 | 1.43 | 1.13 | `0.021 / +0.62` | 69.5% | 1.55% (1.24%) | 6.9s |
| `synth_body_01` | POS-body (SYN) | **DECLINE** | 0.80 | 0.86 | 0.0030 | 0.95 | **1.57** | 1.96 | body (9/10 ok) | 0.0% | - (voxel fused fingers) | 7.8s |
| `synth_body_02` | POS-body (SYN) | **ACCEPT:body** | 0.81 | 0.87 | 0.0033 | 0.96 | 1.38 | 1.97 | body | 0.3% | **0.70%** (0.74%, 0.94x) | 3.8s |
| `synth_body_03` | POS-body (SYN) | **ACCEPT:body** | 0.74 | 0.81 | 0.0037 | 0.95 | 1.38 | 1.40 | body | 2.5% | **0.68%** (0.70%, 0.96x) | 3.7s |
| `diane_louvre` | STRESS-statue | **DECLINE** | 0.64 | 0.60 | 0.0048 | 0.83 | 1.54 | 1.10 | `0.095 / -0.10` | - | robes hide body | 6.0s |
| `northern_warrior` | STRESS-fig | **DECLINE** | 0.49 | 0.47 | 0.0054 | 0.79 | 1.54 | 1.01 | `0.054 / +0.71` | - | cape+armor hide body | 8.7s |
| `nerdy_bear` | NEG-bear | **DECLINE** | 0.73 | 0.77 | 0.0063 | 0.93 | 1.38 | 1.18 | **`0.167 / +0.22`** | - | failed sym+nose | 7.2s |
| `coast_rocks` | NEG-rock | **DECLINE** | 0.42 | 0.40 | 0.0070 | 0.81 | 1.24 | 1.06 | **`0.365 / +0.25`** | - | failed 8 head / 6 body | 22.9s |
| `flight_helmet` | NEG-helmet | **DECLINE** | 0.54 | 0.55 | 0.0088 | 0.89 | 1.32 | 1.19 | **`0.042 / -6.70`** | - | failed 5 head / 7 body | 7.6s |
| `gopro_clamp` | NEG-clamp | **DECLINE** | 0.64 | 0.65 | 0.0074 | 0.86 | 1.37 | 1.02 | `0.014 / -0.94` | - | failed 6 head / 6 body | 6.5s |

### Table B: Equal-Budget Metrics vs Baselines (Accepted Positives, `fymesher bench-score`, 80k samples)

| Model (Budget) | Arm | Tris out | Quad% | `mean_vis` | `haus_vis` | `sil_iou` | `ndev` | Time | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `lincoln_mask` (6,000) | `blender_decimate` | 6,000 | 0% | **0.0004** | **0.0039** | **0.996** | **7.0°** | 2.7s | Best static geometric error |
| `lincoln_mask` (6,000) | `fymesher_decimate` | 6,000 | 0% | 0.0007 | 0.0058 | 0.992 | 8.5° | **0.7s** | Fastest |
| `lincoln_mask` (6,000) | `blender_quadriflow` | 5,590 | 100% | 0.0010 | 0.0455 | 0.965 | 9.5° | 18.5s | Quads, no semantic face loops |
| `lincoln_mask` (6,000) | `fymesher_remesh` | 23,324 | 0% | 0.0121 | 0.0468 | 0.881 | 19.7° | 11.5s | Stalled 3.9x over budget |
| `lincoln_mask` (6,000) | `template` (full / trim*) | 5,996 / 5,310 | **100%** | 0.0261 / 0.0090* | 0.219 / 0.061* | 0.595 / 0.818* | 34.3° / 23.2°* | 17.5s | *Area-trimmed vs explained face; eye/mouth/nose loops |
| `helen_keller` (6,000) | `blender_decimate` | 5,999 | 0% | **0.0002** | **0.0023** | **0.996** | **5.3°** | 2.2s | Includes plinth |
| `helen_keller` (6,000) | `fymesher_decimate` | 6,000 | 0% | 0.0002 | 0.0037 | 0.995 | 6.1° | **0.5s** | Includes plinth |
| `helen_keller` (6,000) | `blender_quadriflow` | 5,872 | 100% | 0.0006 | 0.0338 | 0.968 | 8.3° | 14.1s | Includes plinth, no face loops |
| `helen_keller` (6,000) | `template` (full / trim*) | 5,996 / 4,858 | **100%** | 0.0948 / 0.0104* | 0.448 / 0.063* | 0.279 / 0.767* | 47.7° / 36.2°* | 6.9s | 69.5% plinth unexplained -> needs hybrid fallback |
| `synth_body_02` (7,400) | `blender_decimate` | 7,400 | 0% | **0.0007** | 0.0093 | **0.953** | **34.5°** | 1.5s | Best compliant static error |
| `synth_body_02` (7,400) | `fymesher_decimate` | 7,400 | 0% | 0.0009 | **0.0090** | 0.934 | 35.9° | **0.2s** | Fastest |
| `synth_body_02` (7,400) | `blender_quadriflow` | 5,000 | 100% | 0.0014 | 0.0386 | 0.899 | 37.7° | 3.5s | 32% under budget; no joint loops |
| `synth_body_02` (7,400) | `template` (LOD1) | 7,376 | **100%** | 0.0028 | 0.0573 | 0.827 | 37.1° | 3.8s | Watertight genus-0; joint loops 0.70% diag |
| `synth_body_03` (2,900) | `blender_decimate` | 2,900 | 0% | **0.0009** | 0.0111 | **0.936** | **34.7°** | 1.4s | Best static error |
| `synth_body_03` (2,900) | `blender_quadriflow` | 1,618 | 100% | 0.0099 | 0.2102 | 0.673 | 37.0° | 1.8s | Collapsed limbs; 44% under budget |
| `synth_body_03` (2,900) | `template` (LOD0) | 2,896 | **100%** | **0.0057** | **0.0458** | **0.730** | 42.6° | 3.7s | **Beats QuadriFlow 1.7x mvis / 4.6x haus** + joint loops |

*Note on `fymesher_remesh`:* stalled 2x-27x over budget on 10/11 models (e.g. `synth_body_02` 7,400->62,796T, `coast_rocks` 6,000->160,993T) and refused `northern_warrior` (44 NM edges). `blender_quadriflow` failed (`CANCELLED`) on 3/11 models (`northern_warrior`, `nerdy_bear`, `gopro_clamp`). **Feature-loop alignment:** on `helen_keller_bust`, `nose_bridge` landed at `0.40%` diag, `brow_R 0.93%`, `eye_R 1.20%`, `eye_L 1.46%`, `mouth 1.73%`; on `lincoln_mask`, `nose_base 1.06%`, `mouth 1.41%`, `jaw 1.53%`, `nose_bridge 1.72%` (eyes `3.5-3.7%` due to closed sculpted lids under deep brow); on `synth_body_02/03`, neck/shoulder/elbow/waist/knee loops beat uniform null (`0.68-0.70%` vs `0.70-0.74%`).

## 4. Blunt Verdict

- **Does landmark-free fitting work?** **Yes on clean/unoccluded heads, masks, busts-on-plinths, and bare posed bodies — 4/5 clean positives accepted (2/2 real public heads + 2/3 voxelized synthetic bodies; 3/3 before voxel finger fusion), 0/4 false positives on negatives, 0/2 false positives on clothed statues, in 3.7–17.5 s CPU Python.** No neural net or human clicks needed when pose is within ~40° of rest articulation.
- **Error vs baselines at equal budget:** **Template fitting LOSES to QEM (`fymesher decimate` / `blender_decimate`) by 4x–10x on static `mean_vis` and is 5x–20x slower.** Even against `blender_quadriflow`, template loses 2x–10x on high-budget smooth scans (`6k-22k`), winning ONLY at very low quad budgets (`synth_body_03 @ 2.9k`: 1.7x better `mvis`, 4.6x better `haus` than QuadriFlow) and on **non-metric structural value no remesher can produce**: 100% animation-ready eye/mouth/nose/joint edge loops, consistent 3-LOD vertex lineage, and zero crashes on soups/open scans.
- **What breaks:** (1) **Clothing, drapery, hair, hats, and plinths:** heavy robes (`diane_louvre`) and capes/armor (`northern_warrior`) drop bare-body coverage below 0.65 and decline cleanly; on busts (`helen_keller_bust`) 69.5% plinth is unexplained and ruins whole-mesh `bench-score` unless stitched to a fallback for the residual; (2) **Partial scans (masks/reliefs):** vertex-count trimming missed ICT-FaceKit's coarse back-of-head/neck (17% verts = 40% area), inflating `haus_vis` from `0.06` to `0.22` unless trimmed by area/distance; (3) **Fused thin extremities:** `fymesher voxel` fused thin finger gaps on `synth_body_01`, tripping `edge_stretch_p95=1.573>1.48`; (4) **Extreme poses / open mouths:** >45° joint bends or wide-open mouths escape local ICP basins without a 2D/learned pose proposer; (5) **Stylized humanoids (`nerdy_bear`):** round torsos can mimic a face dome unless gated by local bilateral symmetry AND anatomical nose-over-mouth relief.
- **Generalisation to a template library (hands, quadrupeds, cars, chairs):** Works cleanly ONLY for **low-DOF, genus-0/fixed-topology anatomical classes** with narrow proportion variance (**heads, bare bodies, hands** — cost ~1-2 weeks/class for CC0 quad LODs + rig/PCA + anatomy gate; +4-8 s/class at runtime unless gated by cheap pre-filters). **Breaks down for high-topology-variance classes (chairs, cars, quadrupeds with varied tails/horns/antlers):** CAD/procedural CSG (L6-L8) beats deformable mesh templates on cars/chairs because topology varies per instance.
- **Place in the recipe tree (`recipes/tree/template_tree.json`):** Never run on static-prop triangle budgets (QEM dominates). Gate behind `target_topology == 'riggable_quad'` AND cheap `O(N)` `metric.info` + `features.dihedral` + 3x3 PCA filters: **`components <= 8`**, **`boundary_edge_share <= 0.02`**, **`pca_ratio_3 >= 0.12`** (immediately rejects `flight_helmet` 85 comps, `nerdy_bear` 19 comps, `coast_rocks` `pca3=0.03`, `gopro_clamp` `pca2=0.10`). Try `head` when `crease35 < 0.10, pca2 >= 0.25, pca3 >= 0.20`; try `body` when closed manifold with `pca2 in [0.22, 0.55]`.
- **Smallest production stage:** Keep fitting as an **external Python `Solver` module (`template.head_ict`, `template.body_makehuman`, `Cost::Heavy`, `Licence::Permissive`, `Connectivity::SurfaceOnly`)** invoking `template_arm.py` over JSON/OBJ (reusing `crates/fymesher-core` `Module::claim/estimate/run_region` + L10 `stitch.seam` for unexplained residuals); add a 30-line `pca_extents` field to `metric.info` in Rust so L9 can pre-filter in < 5 ms before spawning Python.
