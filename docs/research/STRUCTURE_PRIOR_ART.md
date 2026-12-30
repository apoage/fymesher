# Structure prior art (FYM-S1): primitives, extrusions, feature loops, hidden geometry

Survey for the FYM-S1 structure spike. The idea being tested: (1) feature edges are sampled curves; (2) find
natural closed loops on them, and the loops guide topology; (3) primitive search for box, cylinder, sphere and cone
regions; (4) **profile casting**: a closed planar feature loop is cast through the volume along the negative normal
of the face it would bound, and a matching profile on the far side or at an intermediate depth means an extrusion,
that is, internal structure or a merged object; (5) whatever is left unexplained goes to voxels. Inputs are
AI-generated, watertight, voxel-remeshed props: creases are rounded over 1-3 voxels, noise is about 0.2 %, and merged
parts sit inside one shell.

## Verification method

- Date: 2026-12-05. Tools used:
  - WebSearch to find each citation.
  - WebFetch to read arXiv abstract pages, project pages, vendor documentation and Google Patents.
  - `gh api` (GitHub REST). Licences were checked with `repos/{owner}/{repo}` -> `license.spdx_id`. Where the result
    was NOASSERTION, none, or contradicted the README, I read the LICENSE file through `repos/{r}/license`.
  - `pdftotext` on one downloaded PDF (Goyal et al. 2012).
- `verified: Y (url)` means that title, authors, venue and year were confirmed on that page: a publisher, dblp,
  arXiv, CVF, Eurographics digital library or project page. Method summaries come from abstracts or pages I read,
  not from the full text, unless the entry says otherwise.
- `from memory, unverified` is used where I could not confirm a fact. No URL, author or licence has been filled in
  from memory without that label.
- Licence policy: fymesher is MIT OR Apache-2.0. GPL, AGPL, CC-BY-NC or "no licence" code may only be reimplemented
  clean-room from the paper. Port only MIT, BSD or Apache code.
- Reuse labels: **idea** (concept only), **reimpl** (reimplement from the paper), **port** (licence allows copying
  code), **ref** (comparison or background only), **nothing**.

### Corrections to the task brief and the repo docs (found during this survey)

1. **VSA is `docs/PAPERS.md` row #22**, not #14 as the brief says. Row #14 is sharp-feature detection
   (dihedral + hysteresis). `docs/DESIGN.md` line 16 already cites both correctly as "(#14, #22)".
2. **LATO.2 (arXiv 2607.10623)** is titled "LATO.2: Factorized 3D Mesh Generation with Vertex and Topology Flow"
   (Long et al., v1 2026-07-12). Its abstract and README say nothing about a **flood fill + exact visibility pass**.
   That pass belongs to the **ComfyUI-LATO2 wrapper** (`sakalond/ComfyUI-LATO2`, **GPL-3.0** per the GitHub spdx
   field). Its README describes it this way: a voxel flood fill from the grid border drops faces the outside cannot
   reach; hairline gaps are closed first; then "an exact visibility pass keeps every face that can be seen"
   (`runners/exterior_fill.py`, "from StableGen's *Make Solid*"). `docs/research/SOURCES_GAME_PROPS_v01.md` lines 273-274
   already list the wrapper as GPL-3.0. The brief attributes the pass to LATO.2 itself, which is wrong.
3. Kaiser et al. 2019: the third author is **Tamy Boubekeur**.
4. Mitra et al., "Structure-Aware Shape Processing", Eurographics 2013 STAR: the authors are Mitra, Wand, Zhang,
   Cohen-Or and **Bokeloh**. Kim and Huang are authors of the SIGGRAPH Asia 2013 *course* with the same title.
5. Marching-Primitives: the authors are Liu, Wu, Ruan and Chirikjian. There is no "Chen".
6. **"Point2Skh" was not found** under that name. The closest 2025 match is Point2Primitive (arXiv 2505.02043).

## 1. Classical primitive detection and fitting

| # | citation | solves | input | code + licence | fymesher reuse | verified |
|---|---|---|---|---|---|---|
| P1 | Schnabel, Wahl, Klein, *Efficient RANSAC for Point-Cloud Shape Detection*, CGF 26(2):214-226, 2007 | randomised detection of planes, spheres, cylinders, cones and tori, plus a set of **left-over points** | point cloud with normals (normal use: from memory); the abstract claims robustness to outliers and high noise | original Bonn code licence **not verified**; the CGAL `Shape_detection` port is **GPL-3+** (CGAL `package_info/Shape_detection/license.txt` read via gh); `pyRANSAC-3D` is Apache-2.0 (spdx) | **reimpl** (step 3). The "remaining points" concept is step 5 | Y (https://diglib.eg.org/handle/10.2312/CGF.v26i2pp214-226) |
| P2 | Kaiser, Ybanez Zepeda, Boubekeur, *A Survey of Simple Geometric Primitives Detection Methods for Captured 3D Data*, CGF 38(1):167-196, 2019 | survey of RANSAC, Hough, region growing and learned primitive detection; evaluation guidance | captured (noisy) 3D data | n/a | **ref** (taxonomy, evaluation protocol for the spike) | Y (https://diglib.eg.org/handle/10.1111/cgf13451) |
| P3 | Li, Wu, Chrysathou, Sharf, Cohen-Or, Mitra, *GlobFit: Consistently Fitting Primitives by Discovering Global Relations*, ACM TOG 30(4) (SIGGRAPH 2011) | starts from RANSAC primitives, then enforces global relations (parallel, coaxial, equal radius) | noisy, incomplete scans | Google Code archive `globfit` exists (https://code.google.com/archive/p/globfit); licence **not verified** | **idea**: snapping primitive parameters (equal radii, parallel axes) after step 3/4 | Y (https://geometry.stanford.edu/lgl_2024/papers/lwcscm-gfcfpdgr-11/lwcscm-gfcfpdgr-11.pdf). Author spelled "Chrysathou" or "Chrysanthou" depending on the source |
| P4 | Open3D `segment_plane` (RANSAC plane) | plane RANSAC utility | point cloud | Open3D **MIT** (LICENSE file read via gh; spdx says NOASSERTION) | **ref** / test oracle (Python side) | Y (licence only) |

## 2. Planar proxies, region growing, slippage

| # | citation | solves | input | code + licence | fymesher reuse | verified |
|---|---|---|---|---|---|---|
| R1 | Cohen-Steiner, Alliez, Desbrun, *Variational Shape Approximation*, ACM TOG 23(3):905-914 (SIGGRAPH 2004). **PAPERS.md #22** | Lloyd-style clustering of faces into planar proxies; discrete and error-driven, with no curvature estimation | triangle mesh | CGAL `Surface_mesh_approximation` (licence not read); game numpy staging was never merged (SOURCES_GAME_PROPS line 282) | **reimpl** (step 3, planar regions; the boundaries of the proxy regions are a source of loops for step 2) | Y (https://dblp.dagstuhl.de/rec/journals/tog/Cohen-SteinerAD04.html) |
| R2 | Gelfand, Guibas, *Shape Segmentation Using Local Slippage Analysis*, SGP 2004:219-228 | segments a shape into regions by their slippable motions: planes, spheres, cylinders, surfaces of revolution and **surfaces of linear extrusion** | scanned meshes or points with normals | none found | **reimpl**. This is the textbook test for an extrusion's *side wall* (one translational slippable direction = the extrusion axis). It complements step 4 | Y (https://diglib.eg.org/items/9b99e09a-63ca-49a1-8a15-3a01524e2c4f/full) |

## 3. Sweep and extrusion recovery ("sketch-extrude" reverse engineering)

### 3a. Classical (non-learned)

| # | citation | solves | input | code + licence | fymesher reuse | verified |
|---|---|---|---|---|---|---|
| E1 | Goyal, Murugappan, Piya, Benjamin, Fang, Liu, Ramani, *Towards locally and globally shape-aware reverse 3D modeling*, Computer-Aided Design 44 (2012) 537-553 | computes **prominent cross-sections (PCS)** at seed points (an iterated plane fit on the sectional Gauss map), then clusters them into **sweep components** (LLE + affinity propagation) | triangle meshes, including laser-scanned parts; reports 5-15 % outlier PCS from noise and sweep ends (pdf text read) | none found | **idea / reimpl**: the closest classical analogue of step 4. It slices across the sweep rather than casting cap loops, but its outlier handling matters | Y (PDF title page read: https://engineering.purdue.edu/cdesign/wp/wp-content/uploads/2012/05/reverse_3d_modeling_cad2012.pdf) |
| E2 | Sellamani, Muthuganapathy, Kalyanaraman, Murugappan, Goyal, Ramani et al., *PCS: Prominent Cross-Sections for Mesh Models*, CAD&A 7(4):601-620, 2010 | the original PCS algorithm used by E1 | meshes | none found | **ref** (read together with E1) | partial: from E1's reference list only (no primary page fetched) |
| E3 | Bartoň, Pottmann, Wallner, *Detection and Reconstruction of Freeform Sweeps*, CGF 33(2):23-32 (Eurographics 2014) | finds parts of a surface generated by moving a planar profile; uses curve analysis and comparison, **a search over planar cuts**, and global optimisation | freeform surfaces / meshes | none found | **idea** (profile-comparison tests; necessary conditions for a curve to be a sweep profile) | Y (https://diglib.eg.org/handle/10.1111/v33i2pp023-032) |
| E4 | Benkő, Martin, Várady, *Algorithms for reverse engineering boundary representation models*, Computer-Aided Design 33(11):839-851, 2001 | classical RE pipeline: segmentation, translational and rotational surfaces, B-rep topology, blends | multi-view point clouds of engineering objects | none | **ref** (translational-surface fitting) | Y (https://orca.cardiff.ac.uk/1811) |

### 3b. Learned sketch-extrude (all trained on clean CAD datasets)

All of these learn from **DeepCAD, Fusion 360 Gallery, ABC or ShapeNet**: clean, sharp CAD or synthetic data. None
targets voxel-rounded, noisy, merged AI props.

| # | citation | solves | input | code + licence | fymesher reuse | verified |
|---|---|---|---|---|---|---|
| L1 | Uy, Chang, Sung, Goel, Lambourne, Birdal, Guibas, *Point2Cyl: Reverse Engineering 3D Objects from Point Clouds to Extrusion Cylinders*, CVPR 2022:11850-11860 | per-point segmentation into extrusion cylinders plus a **base/barrel** label, then axis, extent and 2D sketch | point cloud; Fusion Gallery, DeepCAD | `mikacuy/point2cyl` **MIT** (spdx) | **idea**: the base/barrel split = our cap-loop vs side-wall split; closed-form axis from barrel normals (E1/R2-style) | Y (https://openaccess.thecvf.com/content/CVPR2022/html/Uy_Point2Cyl_Reverse_Engineering_3D_Objects_From_Point_Clouds_to_Extrusion_CVPR_2022_paper.html) |
| L2 | Hong, Nguyen, Uy, Sung, *MV2Cyl: Reconstructing 3D Extrusion Cylinders from Multi-View Images*, NeurIPS 2024 | 2D curve and surface priors from multi-view images, fused in neural fields into sketch-extrude parameters | images; Fusion360, DeepCAD | `KAIST-Visual-AI-Group/MV2Cyl` **MIT** (spdx) | **ref** (its finding that base curves beat surface-only segmentation backs loop-first step 4) | Y (https://neurips.cc/virtual/2024/poster/93972) |
| L3 | Li, Guo, Zhang, Yan, *SECAD-Net: Self-Supervised CAD Reconstruction by Learning Sketch-Extrude Operations*, CVPR 2023 | implicit 2D sketches + extrusions, union-combined, self-supervised | voxels / points; ABC, Fusion 360 | `BunnySoCrazy/SECAD-Net` **MIT** (spdx) | **ref** | Y (https://arxiv.org/abs/2303.10613v1) |
| L4 | Ren, Zheng, Cai, Li, Zhang, *ExtrudeNet: Unsupervised Inverse Sketch-and-Extrude for Shape Parsing*, ECCV 2022 | unsupervised sketch (2D SDF) + extrude; extrusion orthogonal to the sketch plane only | point cloud; ShapeNet | `kimren227/ExtrudeNet` **MIT** (spdx) | **ref** | Y (https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/194_ECCV_2022_paper.php) |
| L5 | Ma, Wang, Tang, Wang, Tang, Meng, Wang, Huang, *Point2Primitive: CAD Reconstruction from Point Cloud by Direct Primitive Prediction*, arXiv 2505.02043 (v3 2025-11-17) | extrusion segmentation, then transformer set-prediction of sketch curves | point cloud | no code link on arXiv | **ref**. Stand-in for the brief's "Point2Skh" (not found) | Y (https://arxiv.org/abs/2505.02043) |
| L6 | Rukhovich et al., *CAD-Recode: Reverse Engineering CAD Code from Point Clouds*, ICCV 2025 | Qwen2-1.5B + point projector emits CadQuery Python; trained on 1 M synthetic sketch-extrude sequences | point cloud; DeepCAD, Fusion360, CC3D | `filaPro/cad-recode` **CC BY-NC 4.0** (`LICENSE.md` read via gh) | **nothing / ref** (NC) | Y (https://iccv.thecvf.com/virtual/2025/poster/612) |
| L7 | Liu, Obukhov, Schindler et al., *Point2CAD: Reverse Engineering CAD Models from 3D Point Clouds* (venue CVPR 2024: from memory, unverified) | segment, then fit primitives + neural freeform surfaces, then B-rep topology | point cloud; ABC | `prs-eth/point2cad`: the LICENSE file is Apache-2.0, but the README says "**CC-BY-NC 4.0** ... personal and research use only". **Conflicting: treat as NC** | **ref** | partial (title and authors from the repo README; venue unverified) |

## 4. CSG / program synthesis

| # | citation | solves | input | code + licence | fymesher reuse | verified |
|---|---|---|---|---|---|---|
| C1 | Du, Inala, Pu, Spielberg, Schulz, Rus, Solar-Lezama, Matusik, *InverseCSG: Automatic Conversion of 3D Models to CSG Trees*, ACM TOG 37(6):213 (SIGGRAPH Asia 2018) | geometric processing **discretises** the primitive candidates, then program synthesis (Sketch) finds a CSG tree | clean meshes | the project page's "Code" link points to the ACM DOI (supplementary material); GitHub mirror `yijiangh/InverseCSG` has **no licence** (spdx none) | **idea**: "discretise candidates first, then search exactly" is a published approach to keeping the search space finite and manageable | Y (https://inversecsg.csail.mit.edu) |
| C2 | Sharma, Goyal, Liu, Kalogerakis, Maji, *CSGNet: Neural Shape Parser for Constructive Solid Geometry*, CVPR 2018:5515-5523 | RNN emits a CSG program top-down | 2D/3D shapes (synthetic) | `Hippogriff/CSGNet` **MIT** (spdx) | **ref** | Y (https://openaccess.thecvf.com/content_cvpr_2018/html/Sharma_CSGNet_Neural_Shape_CVPR_2018_paper.html) |
| C3 | Kania, Zięba, Kajdanowicz, *UCSG-Net: Unsupervised Discovering of Constructive Solid Geometry Tree*, NeurIPS 2020 | unsupervised CSG parse tree | voxels / points (ShapeNet) | `kacperkan/ucsgnet` **MIT** (spdx) | **ref** | Y (https://arxiv.org/abs/2006.09102) |
| C4 | Yu, Chen, Li, Sanghi, Shayani, Mahdavi-Amiri, Zhang, *CAPRI-Net: Learning Compact CAD Shapes with Adaptive Primitive Assembly*, CVPR 2022:11768-11778 | quadric primitives + CSG, fine-tuned per shape | voxels / points; ABC, ShapeNet | `FENGGENYU/CAPRI-Net` **MIT** (spdx) | **ref** | Y (https://openaccess.thecvf.com/content/CVPR2022/html/Yu_CAPRI-Net_Learning_Compact_CAD_Shapes_With_Adaptive_Primitive_Assembly_CVPR_2022_paper.html) |
| C5 | Wu, Xu, Wang, *Constructing 3D CSG Models from 3D Raw Point Clouds*, CGF 37(5):221-232 (SGP 2018) | candidate primitives + binary optimisation selects a subset and Booleans | **raw scans** | not looked up | **idea**: parsimony selection over a discrete candidate set | Y (https://diglib.eg.org/handle/10.1111/cgf13504) |
| C6 | Fayolle, Friedrich, *A Survey of Methods for Converting Unstructured Data to CSG Models*, arXiv 2305.01220 (2023; the arXiv page lists DOI 10.1016/j.cad.2023.103655) | survey of segmentation and fitting, program synthesis, evolutionary methods, learning, and sketch-extrude | points / meshes | n/a | **ref** (entry point for anything missed here) | Y (https://arxiv.org/abs/2305.01220) |

## 5. Thickness along inward normals, medial axis, skeletons

| # | citation | solves | input | code + licence | fymesher reuse | verified |
|---|---|---|---|---|---|---|
| T1 | Shapira, Shamir, Cohen-Or, *Consistent mesh partitioning and skeletonisation using the shape diameter function*, The Visual Computer 24:249-259, 2008 | **SDF**: local thickness from a cone of rays cast **opposite the normal** (ray-cone detail: from memory); part segmentation | closed meshes | CGAL `Surface_mesh_segmentation` **GPL-3+** (`license.txt` via gh) | **reimpl**. The SDF ray *is* the probe of step 4. Its robust statistics over a ray cone (rather than one ray) are the known fix for rays that hit a side wall | Y (https://link.springer.com/doi/10.1007/s00371-007-0197-5) |
| T2 | Tagliasacchi, Alhashim, Olson, Zhang, *Mean Curvature Skeletons*, CGF 31(5):1735-1744 (SGP 2012) | curve skeleton by mean-curvature-flow contraction | watertight meshes | `taiya/starlab-mcfskel` **Apache-2.0** (spdx); CGAL `Surface_mesh_skeletonization` **GPL-3+** | **port possible** (Apache). Skeleton branches = candidate extrusion axes for amorphous parts | Y (https://dblp.org/rec/journals/cgf/TagliasacchiAOZ12) |
| T3 | Tagliasacchi, Delamé, Spagnuolo, Amenta, Telea, *3D Skeletons: A State-of-the-Art Report*, CGF 35(2):573-597 (EG 2016 STAR) | taxonomy of medial axis vs curve skeletons; known instability of the medial axis under noise | survey | n/a | **ref** (why medial axis is fragile at 0.2 % noise) | Y (https://diglib.eg.org/handle/10.1111/cgf12865) |
| T4 | ray-based vs inscribed-sphere thickness: arXiv 2609.15245, *Process-Aware Thickness Analysis in CAD Models using Hybrid Geometric Methods* | documents the asymmetry of inward-normal ray thickness (p->q differs from q->p) and spuriously long rays | CAD meshes | not looked up | **ref** (failure modes of step 4's cast) | partial (title and quotes from a search snippet; authors not checked) |

## 6. Symmetry and structure-aware processing

| # | citation | solves | input | code + licence | fymesher reuse | verified |
|---|---|---|---|---|---|---|
| S1 | Mitra, Guibas, Pauly, *Partial and Approximate Symmetry Detection for 3D Geometry*, ACM TOG 25(3):560-568 (SIGGRAPH 2006) | transformation-space voting of local signature pairs + clustering + verification gives a symmetry graph | meshes / points | none found | **reimpl** (later; mirror detection for DESIGN.md symmetry guides). Translational symmetry of a cross-section *is* an extrusion | Y (https://graphics.stanford.edu/~niloy/research/approx_symmetry/approx_symm_sig_06.html) |
| S2 | Mitra, Wand, Zhang, Cohen-Or, Bokeloh, *Structure-Aware Shape Processing*, Eurographics 2013 STAR, pp. 175-197 | survey: structure = relations between parts (symmetry, regularity, hierarchy) | survey | n/a | **ref** | Y (https://diglib.eg.org/items/b1ec6055-8632-488b-8326-a7f5828144f4/full) |

## 7. Cuboid, superquadric and abstraction methods

| # | citation | solves | input | code + licence | fymesher reuse | verified |
|---|---|---|---|---|---|---|
| A1 | Tulsiani, Su, Guibas, Efros, Malik, *Learning Shape Abstractions by Assembling Volumetric Primitives*, CVPR 2017:2635-2643 | CNN predicts a set of cuboids | ShapeNet voxels | `shubhtuls/volumetricPrimitives`: **no licence** (spdx none) | **ref** | Y (https://openaccess.thecvf.com/content_cvpr_2017/html/Tulsiani_Learning_Shape_Abstractions_CVPR_2017_paper.html) |
| A2 | Paschalidou, Ulusoy, Geiger, *Superquadrics Revisited: Learning 3D Shape Parsing beyond Cuboids*, CVPR 2019:10344-10353 | learned superquadric parse | ShapeNet, SURREAL | `paschalidoud/superquadric_parsing` **MIT** (LICENSE file read; spdx NOASSERTION) | **ref** | Y (https://openaccess.thecvf.com/content_CVPR_2019/html/Paschalidou_Superquadrics_Revisited_Learning_3D_Shape_Parsing_Beyond_Cuboids_CVPR_2019_paper.html) |
| A3 | Liu, Wu, Ruan, Chirikjian, *Marching-Primitives: Shape Abstraction from Signed Distance Function*, CVPR 2023 | grows superquadrics from SDF level-set connectivity; **non-learned** | SDF (any watertight mesh) | `ChirikjianLab/Marching-Primitives` **MIT** (spdx) | **port possible**. A deterministic primitive grower on exactly our kind of input (watertight -> SDF); candidate for steps 3 and 5 on amorphous props | Y (https://cvpr.thecvf.com/virtual/2023/poster/22168) |
| A4 | Wu, Sun, Gong, Xian, Wang, Chen, Mo, Dong, *Hi-TOPS: Hierarchical Topology-aware Scoring Prior for 3D Part Decomposition*, arXiv 2608.00767 (2026-08-01) | multi-scale voxel Flow-Freeze prior + TSDF-guided superquadric fitting gives connected parts without supervision | meshes | no code link on arXiv | **ref** (game used "Hi-TOPS superquadrics": SOURCES_GAME_PROPS line 283) | Y (https://arxiv.org/abs/2608.00767) |

## 8. Feature curves, loops, cycle bases

| # | citation | solves | input | code + licence | fymesher reuse | verified |
|---|---|---|---|---|---|---|
| F1 | Ohtake, Belyaev, Seidel, *Ridge-valley lines on meshes via implicit surface fitting*, ACM TOG 23(3):609-612 (SIGGRAPH 2004) | curvature-extremum ridge and valley lines with derivatives from **multi-level implicit fitting** | dense meshes | none found | **reimpl** (step 1 on rounded creases: a rounded crease is a ridge, not a dihedral jump) | Y (https://dblp.dagstuhl.de/rec/journals/tog/OhtakeBS04.html) |
| F2 | Yoshizawa, Belyaev, Seidel, *Fast and robust detection of crest lines on meshes*, ACM SPM 2005:227-232; journal version with Yokota, CAGD 25(8):545-560, 2008 | crest lines by local polynomial fitting + thresholding | dense meshes | none found | **reimpl** (step 1, alternative to F1) | Y (https://dblp.uni-trier.de/rec/conf/sma/YoshizawaBS05.html) |
| F3 | Pietroni, Nuvoli, Alderighi, Cignoni, Tarini, *Reliable Feature-Line Driven Quad-Remeshing* (QuadWild), ACM TOG 40(4):155 (SIGGRAPH 2021). PAPERS.md #5 | feature lines become **patch boundaries**; a coarse polygonal patch layout, then quads | meshes (Thingi10K batch, < 0.5 % failures) | `nicopietroni/quadwild` **GPL-3.0** (spdx) | **reimpl** (step 2: "loops guide topology" is exactly QuadWild's layout premise) | Y (https://vcg.isti.cnr.it/publication/2021/PNACT21) |
| F4 | Horton, *A Polynomial-Time Algorithm to Find the Shortest Cycle Basis of a Graph*, SIAM J. Computing 16(2), 1987 | first polynomial minimum cycle basis algorithm (candidate cycles + greedy) | graphs | textbook | **reimpl** (step 2: "natural loops" = short cycles of the feature graph) | Y (https://www.bohrium.com/paper-details/a-polynomial-time-algorithm-to-find-the-shortest-cycle-basis-of-a-graph/812301620120387584-2532; DOI 10.1137/0216026) |
| F5 | de Pina, *Applications of shortest path methods*, PhD thesis, University of Amsterdam, 1995 | orthogonality-based minimum cycle basis (support vectors + shortest paths) | graphs | textbook | **reimpl** (the standard practical MCB algorithm) | Y (https://dare.uva.nl/id/93573ea1-c3ea-4321-a479-294c74b7f0bb) |
| F6 | Kavitha, Liebchen, Mehlhorn, Michail, Rizzi, Ueckerdt, Zweig, *Cycle bases in graphs: characterization, algorithms, complexity, and applications*, Computer Science Review 3:199-243, 2009 | survey of MCB algorithms and basis classes | graphs | n/a | **ref** | Y (https://people.mpi-inf.mpg.de/~mehlhorn/ftp/SurveyCycleBases.pdf) |

Note on step 2: on a surface, the "natural" loops of a well-embedded feature graph are the boundaries of its faces
(patches). A minimum cycle basis is the graph-only fallback for when the embedding is broken, for example when
feature chains have gaps.

## 9. Hidden and interior geometry removal (production tools)

| # | tool | what it does (as documented) | method | licence | reuse | verified |
|---|---|---|---|---|---|---|
| H1 | InstaLOD Studio "Occlusion Cull" | "automatically removing hidden interior geometry"; settings Resolution and Adjacency Depth | not documented in the post | commercial | **ref** | partial: community post (Pixby, 2025-06-17) https://community.abstract3d.com/t/automatically-remove-hidden-geometry-with-occlusion-culling-in-instalod-studio/1746; no official docs found |
| H2 | Simplygon Remeshing / Occlusion mesh / Geometry culling | the remesher drops "any interior mesh that cannot be seen" and fills concavities by volume and opening size; output is always 2-manifold. Visibility culling uses a sphere of cameras | method not described | commercial | **ref** (behaves like our voxel route) | Y (https://documentation.simplygon.com/overview/concepts/remeshing.html) |
| H3 | Unity Asset Transformer `removeOccludedGeometriesAdvanced` | voxelises the selection, places **one camera per voxel face**, deletes what no camera captures; detects interior cavities; part, patch or polygon granularity | camera-based, documented | commercial | **ref** | Y (https://docs.unity.com/en-us/asset-transformer-sdk/2026.4/manual/functions/deleteoccludedadvanced) |
| H4 | ComfyUI-LATO2 exterior fill (see Correction 2) | voxel flood fill from outside + exact visibility pass | documented in README | **GPL-3.0** (spdx) | **reimpl** of the idea only (fymesher T210 shell clean already covers it) | Y (gh README read, `sakalond/ComfyUI-LATO2`) |
| H5 | insideOUT (kleinARt / Valentin Klein), Blender add-on, v2.0.2 | deletes hidden interior faces and enclosed objects by "millions of visibility rays"; "deletes faces, it does not rebuild them" | ray casting | marketplace lists **GPL** | **ref** (GPL; concept is generic) | Y (https://superhivemarket.com/products/insideout) |
| H6 | Unreal Engine `TRemoveOccludedTriangles` (DynamicMesh plugin) | removes occluded triangles | from memory, unverified (doc page loaded empty) | Unreal EULA | **ref** | partial (the page URL exists: https://dev.epicgames.com/documentation/unreal-engine/API/Plugins/DynamicMesh/TRemoveOccludedTriangles) |

All of these **delete** what is invisible. None **recovers** the hidden boundaries of merged parts. On our inputs the
voxel remesher already did the union, so the interior faces no longer exist.

## 10. CAD feature recognition from B-rep / STL, and commercial mesh-to-CAD

| # | citation / tool | solves | input | code + licence | reuse | verified |
|---|---|---|---|---|---|---|
| K1 | Sunil, Pande, *Automatic recognition of features from freeform surface CAD models*, Computer-Aided Design 40(4):502-517, 2008 | protrusion and depression features of sheet-metal parts | **STL** of freeform CAD models (clean) | none | **ref** | Y (https://www.bohrium.com/paper-details/automatic-recognition-of-features-from-freeform-surface-cad-models/811938021594103808-2539; DOI 10.1016/j.cad.2008.01.006) |
| K2 | Hase, Bhalerao, Verma, Vikhe Patil, *Intelligent systems for volumetric feature recognition from CAD mesh models*, Int. J. Intelligent Enterprise 7(1/2/3):267-278, 2020 | hybrid mesh segmentation (facet, vertex, rule, ANN threshold) gives blends and intersecting holes | CAD meshes (clean) | none | **ref** | Y (https://econpapers.repec.org/RePEc:ids:ijient:v:7:y:2020:i:1/2/3:p:267-278) |
| K3 | Han, Pratt, Regli, B-rep feature recognition status report, IEEE Trans. Robotics and Automation, 2000 | survey: graph-based, volumetric decomposition, hint-based | B-rep | n/a | **ref** | from memory, unverified (only a search snippet named it) |
| K4 | Autodesk Fusion **Convert Mesh -> Prismatic** + Generate Face Groups | face groups infer prismatic features, merged into single B-rep faces | meshes; the user prepares face groups | commercial | **ref** (shows that commercial mesh-to-CAD relies on segmentation, not cap matching) | Y (https://help.autodesk.com/cloudhelp/ENU/Fusion-Mesh/files/MESH-CONVERT-TO-SOLID.htm) |
| K5 | Geomagic Design X: auto-segmentation into regions, Auto Sketch, Mesh Sketch (section profile at a chosen plane and offset), Extrude | user-guided reverse modelling: region classification, then section profiles, then extrude | scan meshes | commercial | **ref** | partial (vendor and university tutorial pages: https://www.goengineer.com/en-us/blog/geomagic-design-x-features-and-tutorials , https://dozuki.umd.edu/Guide/Converting+3D+Scanning+Result+into+Editable+CAD+Model/32); no official docs read |
| K6 | **Dassault Systèmes, US 11,100,710 B2 "Extracting a feature tree from a mesh"** (Randon, State, Sanchez Bermudez; priority 2018-12-29; Google lists it Active, est. expiry 2039-12-30) | mesh -> adjacency graph of fitted surfaces -> per surface, a **sketch from its intersection loop(s)** with neighbours -> **sweep** (extrusion direction from vectors joining sketch points to target points, or revolution) -> add/remove Boolean combinations scored against the mesh -> feature tree | meshes | patent | **patent risk**. This is the closest published match to steps 2+4. Needs a proper claims read before shipping step 4 (not legal advice) | Y (https://patents.google.com/patent/US11100710; claim 1 summarised by WebFetch, not read verbatim) |
| K7 | Dassault, US 11,195,330 "Generation of a structured 3D model from a raw mesh" (same inventors, priority 2018-12-29) | curvature histogram -> dominant ranges -> regions -> primitive type and parameters | raw meshes | patent | **patent check** for step 3 | Y (https://patents.google.com/patent/US11195330; summary section, not claims) |

## 11. Opposite-side profile matching on noisy meshes: search log

Question: does anything detect extrusions or merged parts by casting a closed planar boundary loop through the
volume and matching a profile on the far side or at an intermediate depth, on **noisy** meshes?

| query (WebSearch, 2026-12-05) | what came back |
|---|---|
| `extrusion detection mesh cross-section matching opposite faces noisy triangle mesh` | Sandia/RPI SCOREC reports pair triangles on *opposite model faces* of **thin sections** (for prism meshing): thickness pairing, not profile matching. Plus a mesh-merge patent and an IFC extrusion *generator* crate |
| `translational sweep surface recognition point cloud reverse engineering extruded surface fitting` | **Goyal et al. 2012** (E1), Benkő/Martin/Várady 2001 (E4), a slippage-based sweep detector (Miandarhoie & Khalili 2016: search snippet only, unverified), Pottmann line-geometry work (not followed), Point2Cyl / Point2CAD / Point2Primitive |
| `generalized cylinder recovery from mesh or point cloud cross-section sweep axis` | arXiv 1912.11932 (cross-section clusters grown into generalized-cylinder parts; not verified further), an IJAT paper fitting ellipses to section planes, Point2Cyl's axis-from-normals |
| `prismatic feature recognition from STL mesh model holes slots pockets` | Hase et al. (K2), B-rep rule systems, NIST/UMD MRSEV volumes. Little STL-specific work |
| `feature recognition from mesh models CAD survey STL faceted model feature extraction review` | B-rep surveys (Han/Pratt/Regli), a 2020 CAD&A critical review, Hase et al. All assume clean CAD |
| `detect extruded parts mesh matching planar boundary loops cap faces through-hole recognition triangle mesh` | open-boundary hole detection, PTC Creo loop-based candidate features (B-rep), `mesh2cad` (prismatic to CadQuery). No paper on noisy meshes |
| `"sweep" OR "extrusion" recognition "noisy mesh" profile curve matching both ends translational symmetry detection` | **Bartoň et al. 2014** (E3), Goyal 2012, **Dassault US 11,100,710** (K6), CADFit arXiv 2605.01171 (extrusion-height sweep scored by Chamfer distance; not verified further), SweepNet 2024 |
| `ray casting along inward normal opposite surface correspondence cross-section profile matching extrusion depth mesh` | thickness-by-inward-ray literature and tool docs (T4, Dragonfly, Unreal bake fallbacks). Pitfalls: ray asymmetry, side-wall hits, self-hits at the origin |
| `recover internal structure merged parts from watertight mesh union decomposition "hidden" intersecting primitives` | plane-arrangement and space-partition papers (arXiv 2404.06154, 2606.04891), convex decomposition, CelloCut. Nothing recovers hidden interior boundaries from a union surface |

**Finding:** I found **no published method that matches planar boundary loops on opposite sides (or at an
intermediate depth) by casting them along the loop normal through the volume of a noisy, watertight mesh**. The
nearest neighbours are:

- E1/E2 (PCS): cross-sections across sweeps, run on noisy scanned meshes, but not cap-loop casting.
- R2 (slippage): detects extrusion side walls.
- E3: planar-cut search for freeform sweeps.
- L1 (Point2Cyl): a learned base/barrel split on clean CAD.
- K6 (Dassault patent): a sketch from a region's intersection loop is extruded toward target points, and candidate
  Booleans are scored against the mesh. Conceptually the closest, and patented.

## What the proposal adds to published work

Literature-side verdict only. The spike's numbers decide feasibility.

**Per step**

| step | status in the literature | closest refs |
|---|---|---|
| 1. feature edges as sampled curves | **textbook** (crest and ridge lines; dihedral chains). Rounded creases call for ridge-style detection, not dihedral detection | F1, F2, PAPERS #14 |
| 2. closed loops on the feature graph guide topology | **textbook in pieces**: feature lines as patch boundaries (QuadWild); cycle bases for loop extraction | F3, F4-F6, PAPERS #29 (Dual Loops) |
| 3. primitive search (box, cylinder, sphere, cone) | **textbook** (RANSAC, VSA, GlobFit, superquadric and Marching-Primitives abstraction). game already ran Efficient RANSAC, VSA, Hi-TOPS and Light-SQ (SOURCES_GAME_PROPS line 283): primitives win on board props and fail on moulded or revolved ones (line 240) | P1-P3, R1, A3, A4 |
| 4. profile casting of a planar loop through the volume to find a matching profile | **combination exists, the exact operator does not**. Extrusion recovery from meshes is published (PCS sweeps E1, slippage R2, freeform sweeps E3, learned L1-L7). "Loop -> sketch -> sweep toward a target -> score against the mesh" is in Dassault's patent K6. The inward-ray probe is the SDF (T1). **Not found:** casting a feature loop's own profile and matching it at the far side or at an **intermediate depth** of a watertight, noisy, voxel-remeshed union, and treating a mid-depth match as evidence of a merged part | E1, E3, R2, L1, K6, T1 |
| 5. unexplained remainder to voxels | **textbook as a pattern**: RANSAC's "remaining points", hybrid primitive + freeform (Point2CAD), the project’s voxel ladder | P1, L7 |
| Deterministic search over a small, finite candidate set | **published in spirit**: InverseCSG discretises the candidates and then searches exactly; Wu 2018 solves a binary selection over discrete candidates; Marching-Primitives and VSA are deterministic. RANSAC is randomised because its candidate space is continuous. Seeding candidates from loops makes it discrete (#loops x 1 direction each, plus a depth scan) | C1, C5, A3, R1 |

**What looks new (as far as this search reaches):** using **closed planar feature loops as the only
seeds**, with the loop normal as the only cast direction, and treating **matched intermediate-depth profiles** as
evidence of merged or stacked parts, on **noisy, rounded AI meshes**, with a deterministic enumeration instead of
learning. The individual operators are not new: ridge lines, cycle extraction, plane fit, inward ray, and profile
comparison. The combination and the target domain are where the novelty lies. **Caveat:** K6 claims a close
pipeline (loop-derived sketch, sweep, Boolean scoring), so novelty is not the same as freedom to operate.

**Main known risks from the literature**

1. **Learned sketch-extrude methods (L1-L7) are trained on clean CAD** (DeepCAD, Fusion 360, ABC). Nothing shows
   them transferring to voxel-rounded, merged, 0.2 %-noise props. Several are NC (L6, L7) or unlicensed (A1, C1).
   They are useful as ideas (base/barrel split, axis from normals), not as components.
2. **RANSAC and region growing need normals and tolerances.** Rounded creases turn primitive boundaries into
   1-3 voxel bands. The fitted regions shrink and leave seams that step 5 must absorb (P1, P2; game results).
3. **Hidden geometry in a watertight union cannot be recovered from the surface alone.** Once the voxel remesher
   unions the parts, interior boundaries are gone. Infinitely many decompositions explain the same outer surface.
   The literature resolves this with a **parsimony prior**, the fewest or simplest primitives (C1, C5, K6
   scoring), not with recovery. A mid-depth profile match is only evidence where the step is **visible on the
   outside** (a ledge, a shoulder, a hole wall). A fully enclosed part leaves no trace. Production tools (§9) only
   delete hidden geometry; none reconstructs it.
4. **The inward-normal cast is fragile.**
   - Single rays hit side walls or return asymmetric depths (T4).
   - SDF uses a ray cone and robust statistics for this reason (T1).
   - Normals on a rounded rim tilt, so the cast direction must come from the loop's plane fit, not from vertex
     normals.
   - The medial axis is unstable under noise (T3).
5. **Loop extraction depends on feature-graph completeness.** Gaps in feature chains break cycles. PCS reports 5-15 %
   outlier sections even on scanned mechanical parts (E1). Expect a gap-closing or tolerance stage before step 2.
6. **Amorphous objects** (stones): the literature uses superquadrics (A2-A4) or skeleton-axis generalized cylinders
   (T2), not fixed triangle, square or hexagon profiles. Matching a prescribed profile family to a blob is
   unexplored and may not converge to anything meaningful. This is a spike question, not a literature answer.
7. **Patents:** Dassault US 11,100,710 and US 11,195,330 (active per Google Patents) cover mesh -> regions ->
   loop-derived sketches -> sweeps -> Boolean scoring, and curvature-histogram primitive detection. Do a claims
   read before step 4 ships.

Citation count in this file: 52 table entries (P1-P4, R1-R2, E1-E4, L1-L7, C1-C6, T1-T4, S1-S2, A1-A4, F1-F6,
H1-H6, K1-K7).
- 45 verified (Y).
- 6 partially verified: E2, L7 (venue from memory), T4, H1, H6, K5.
- 1 from memory, unverified: K3.
- The search log also names 3 further items from search snippets only (Miandarhoie & Khalili 2016, arXiv
  1912.11932, CADFit arXiv 2605.01171). They are not counted.

<!-- spike numbers: see STRUCTURE_SPIKE_v01.md -->

**Spike outcome (STRUCTURE_SPIKE_v01.md):** casting found 26-28/29 extrusions at 0-2 voxel rounding with 1 FP (taper);
the literal feature-curve -> loop route failed and was replaced by VSA/RANSAC-style segmentation; hidden extents in a
watertight union were not recovered (as the literature predicts); template profiles for stones: NO-GO.

Numbering note: the "steps 1-5" in this file follow the owner idea (1 curves, 2 loops, 3 primitives, 4 casting, 5
residual); the spike report uses the brief prototype steps (1 test set, 2 curves, 3 loops, 4 primitives, 5 casting,
6 residual, 7 decision).

## S1b addendum (2026-12-05): inverse CSG / program search, closest relatives

Web search on 2026-12-05 (worker FYM-S1b). Re-verified: C1 InverseCSG (project page, ACM DOI 10.1145/3272127.3275006),
C2 CSGNet (CVF open access, CVPR 2018:5515-5523; extended version arXiv 1912.11393), L1 Point2Cyl (CVF open access,
CVPR 2022:11850-11860; arXiv 2112.09329). New entries:

| id | reference | what it does | input | licence | use | verified |
|---|---|---|---|---|---|---|
| C7 | Friedrich, Fayolle, Gabor, Linnhoff-Popien, *Optimizing Evolutionary CSG Tree Extraction*, GECCO 2019:1183-1191 (DOI 10.1145/3321707.3321771) | **classical (non-learned)** CSG tree extraction from point clouds: primitives fitted first, then a genetic algorithm searches the tree; adds deterministic point filtering, redundancy removal and local search | point clouds (the group's 2018 paper names noisy clouds with holes) | n/a (paper); `fayolle/csg_recovery` on GitHub, licence not checked | **idea**: the closest classical relative of S1b (generate primitive candidates, then search the Boolean combination against the data) | Y (abstract-level: GP bibliography + LMU repository record; full text not read) |
| C8 | Fayolle, Pasko, *An Evolutionary Approach to the Extraction of Object Construction Trees from 3D Point Clouds*, Computer-Aided Design 2016 | evolutionary search for a construction tree over fitted primitives | point clouds | n/a | ref | partly (named in the C7 search results; venue/year from the snippet, paper not opened) |

**Question (d): Are there published methods for searching noisy meshes without machine learning?**
Yes, in the point-cloud form: C8/C7 fit primitives (RANSAC-style) and then search the Boolean tree with a genetic
algorithm, explicitly for reverse engineering of possibly noisy scans; C1 (InverseCSG) is the exact-synthesis form on
clean meshes (discretise candidates, then solve). What we did NOT find published: (1) extrusion terms whose profiles
are the object's own **feature loops** (S1 casting) inside such a search; (2) the occupancy-IoU + lambda x terms
objective with a beam search on a voxel grid, applied to **voxel-remeshed, rounded AI meshes**; (3) the same program
emitting its **curve terms as remeshing guides** (loops linked to the term whose profile they are). Point2Cyl's
positive/negative extrusion combination, named in the owner addendum, was **not verified** here: the abstract and the
CVF page describe a set of extrusion cylinders with base/barrel segmentation and closed-form parameter estimation; the
Boolean sign handling is not in what I read. Measured S1b numbers: STRUCTURE_SPIKE_v02.md.
