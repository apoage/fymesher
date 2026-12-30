# fymesher literature and licence sweep v01

Date: 2026-12-02. Method: licences read from the actual LICENSE/COPYING file (raw.githubusercontent.com, saved and head-read) or, where noted, from the GitHub licence API plus a file header. Crate licences: crates.io API `license` field (that is the published manifest metadata, not a LICENSE file read: marked "crates.io metadata"). Paper facts (year, venue, idea) are from memory unless a URL is given: treat them as "recall, not re-read". Items marked **unverified** were not checked. Patent searching was one web search only (no Google Patents access from this environment), so every patent note is "none found in a quick search" and is NOT a clearance.

**Errata (2026-12-02, review V-FYMESHER-v01; `docs/PAPERS.md` is the corrected record):** Takayama 2013 is Takayama,
Panozzo, A. Sorkine-Hornung, O. Sorkine-Hornung, and its code exists (igl.ethz.ch, non-commercial academic licence:
never downloaded). "RTFM" is dropped: no method of that name was identified (FYM-Q2 closed by the lead). Instant Meshes and QuadriFlow `LICENSE.txt` carry an
"Enhancements" grant-back clause. Added: winding numbers (Jacobson 2013, Barill 2018), Liepa 2003, Dual Loops 2012,
Myles-Pietroni-Zorin 2014.

Licence legend: Y = LICENSE file read. Copyleft that a port would inherit is in **bold**.

Repo licence target: MIT OR Apache-2.0. Anything GPL/LGPL/AGPL/MPL/S-Lab/NC is reference-only (read the paper, do not read-and-translate the code) unless the owner decides otherwise.

---

## 1. Instant Field-Aligned Meshes (Instant Meshes)
- Method/year/venue: Jakob, Tarini, Panozzo, Sorkine-Hornung, SIGGRAPH Asia 2015, ACM TOG 34(6) 189. (paper page: https://rgl.epfl.ch/publications/Jakob2015Instant)
- Idea: smooth the orientation field (4-RoSy) and position field (4-PoSy, lattice offsets) with a multiresolution hierarchy of point clouds and Gauss-Seidel-style local smoothing, then extract an isotropic (quad-dominant) mesh by integer-lattice extraction/ edge tracing. No global integer solve, so it is fast and tolerant of dirty input, but does not guarantee valid all-quad or exact sharp features (it has a crease-line option).
- Value for game assets: the best speed/robustness baseline; field smoothing is simple enough to reimplement and to run in JAX; its lack of singularity control is exactly what guide strokes could fix.
- Reference code: https://github.com/wjakob/instant-meshes
- Licence: **BSD-3-Clause** (file `LICENSE.txt` read, "Copyright (c) 2015 Wenzel Jakob, Daniele Panozzo, Marco Tarini, Olga Sorkine-Hornung", 3 clauses). URL: https://raw.githubusercontent.com/wjakob/instant-meshes/master/LICENSE.txt. Verified Y.
- Dependencies that matter: not checked in this sweep (repo uses Eigen, TBB, nanogui as submodules; **unverified**). Permissive-compatible if only the Instant Meshes code is ported.
- Patent: none found in a quick search (one search; nothing surfaced). Note: Modo ships the algorithm (EPFL page), so commercial use is established, still not a legal clearance.
- Recommendation: **port** (BSD allows it; keep copyright notice) core field smoothing + extraction into Rust; reimplement hierarchy cleanly rather than lifting the Qt/nanogui parts.

## 2. QuadriFlow
- Huang, Zhou, Niessner, Shewchuk, Guibas, "QuadriFlow: A Scalable and Robust Method for Quadrangulation", SGP 2018 (CGF 37(5)).
- Idea: starts from an Instant-Meshes-style orientation field, then replaces the integer-position solve with a min-cost-flow formulation on the (cut) field graph to choose integer edge offsets while guaranteeing a valid quad mesh with controlled singularities; adaptive subdivision to a target face count.
- Value: guaranteed-valid all-quad output with a face-count target, scalable, no commercial solver needed: this is the most direct "all-quad guaranteed" path.
- Reference code: https://github.com/hjwdzh/QuadriFlow
- Licence: **MIT** (file `LICENSE.txt`, "Copyright (c) 2018 Jingwei Huang, Yichao Zhou, Matthias Niessner, Jonathan Shewchuk and Leonidas Guibas", BSD-3 text per head read: **the file text begins with the BSD-style "Redistribution and use" paragraph, i.e. BSD-3-Clause, not MIT; README says MIT. Discrepancy: treat as permissive, record both**). URL: https://raw.githubusercontent.com/hjwdzh/QuadriFlow/master/LICENSE.txt. Y (head only read; README text at .../README.md line "released under MIT License").
- Dependencies (README "Licenses" section read): Boost/Lemon = Boost Software License; Eigen = MPL2 except **Sparse Cholesky parts LGPL** (avoid with `BUILD_FREE_LICENSE=ON` -> SparseLU); `pcg32.h` Apache-2.0; `parallel_stable_sort.h` MIT; Gurobi optional "for benchmark purpose" (commercial, never needed).
- Patent: none found in a quick search (no specific search beyond the Instant Meshes one: **treat as not searched**).
- Recommendation: **reimplement from paper** for the flow-based quantisation in Rust (min-cost flow is generic; use own graph code), referencing the repo (permissive) freely; port is also legal. Avoid LGPL Eigen paths.

## 3. QuadWild, Bi-MDF quantisation and solvers
- Pietroni, Nuvoli, Alderighi, Cignoni, Tarini, "Reliable Feature-Line Driven Quad-Remeshing", SIGGRAPH 2021 (TOG 40(4)). The repo README title is exactly this, so "QuadWild" = this paper (README read). This also answers the "Reliable Feature-Line Driven" query in the brief.
- Idea: detect feature lines, expand them into a patch layout (a coarse motorcycle-graph-like partition of the surface into quad-ish patches using a field-guided tracing), enforce patch-level validity, then solve for per-patch subdivisions (ILP) and generate quads with pattern tables; output edge flow follows features.
- Bi-MDF: Heistermann, Warnett(?), Bommes et al., "Min-deviation-flow in bi-directed graphs for T-mesh quantization", SIGGRAPH 2023 (TOG 42(4)) (authors from recall, **unverified**). Replaces the Gurobi/ILP step with a min-deviation-flow on a bi-directed graph, removing the commercial solver.
- Value: the state-of-the-art for feature-aligned, artist-like layout; the patch-layout stage is a natural attachment point for LLM guide strokes (strokes become extra feature lines).
- Code: https://github.com/nicopietroni/quadwild ; Bi-MDF fork: https://github.com/cgg-bern/quadwild-bimdf
- Licence: quadwild **GPL-3.0** (LICENSE exists; GitHub API spdx GPL-3.0; README "GPL3 licensed" read). quadwild-bimdf **GPL-3.0** (LICENSE file read: "GNU GENERAL PUBLIC LICENSE Version 3"). URLs: https://raw.githubusercontent.com/cgg-bern/quadwild-bimdf/main/LICENSE ; README https://raw.githubusercontent.com/nicopietroni/quadwild/master/README.md. Y (quadwild: spdx API + README; LICENSE file content not displayed, head fetch 404 on `LICENSE`/`.txt` guesses: the repo's `LICENSE` listed via contents API).
- Dependencies (README, .gitmodules, libs list read): vcglib (**GPL-3.0**, LICENSE read), CoMISo (**GPL-3.0**, LICENSE read), libigl (GPL/MPL2 dual, see #11), Eigen, Boost, **Gurobi (commercial)** for the original ILP path, quadretopology with bundled OpenMesh (BSD-3), xfield_tracer (licence **unverified**).
- Patent: none found in a quick search (not specifically searched). 
- Recommendation: **reference-only / reimplement-from-paper**. Do not copy or closely translate the GPL code. Reimplementing the paper is permitted by the owner's rule only if we never read the code closely; the Bi-MDF quantisation is a self-contained flow problem and can be done clean-room from the paper. Big job; defer behind Instant-Meshes + QuadriFlow route.

## 4. QEx / libQEx
- Ebke, Bommes, Campen, Kobbelt, "QEx: Robust Quad Mesh Extraction", SIGGRAPH Asia 2013 (TOG 32(6)).
- Idea: given a seamless integer-grid map (triangle mesh with per-corner UVs whose transitions are integer rotations/translations), robustly trace the integer iso-lines/ grid points and connect them into quads; handles degenerate/flipped triangles.
- Value: the standard extractor for any parametrisation-based pipeline (MIQ, IGM, QGP). Needed if we do a global param route.
- Code: https://github.com/hcebke/libQEx
- Licence: **GPL-3.0** (LICENSE read: "GNU GENERAL PUBLIC LICENSE Version 3"). URL: https://raw.githubusercontent.com/hcebke/libQEx/master/LICENSE. Y.
- Dependencies: OpenMesh (BSD-3 per header read in Lawrencemm/OpenMesh fork: https://raw.githubusercontent.com/Lawrencemm/OpenMesh/master/LICENSE; note this is a fork, upstream OpenMesh licence **not directly checked**), Eigen-ish.
- Patent: none found in a quick search (not specifically searched).
- Recommendation: **reimplement from paper** (extraction logic is conceptually small; robustness is the hard part). Never port libQEx (GPL).

## 5. MIQ and CoMISo
- Bommes, Zimmer, Kobbelt, "Mixed-Integer Quadrangulation", SIGGRAPH 2009 (TOG 28(3)).
- Idea: cross field -> choose singularity-consistent integer-valued constraints -> solve a mixed-integer quadratic program for a seamless parametrisation whose iso-lines align with the field; greedy rounding with re-solves.
- Value: conceptual basis of global-param remeshing; the integer solve is the numerically fragile bit that QuadriFlow/Bi-MDF route around.
- Code/solver: CoMISo https://github.com/libigl/CoMISo ; libigl wrapper in `igl/copyleft/comiso` (copyleft module).
- Licence: CoMISo **GPL-3.0** (LICENSE and COPYING files exist; LICENSE read: GPL v3). URL: https://raw.githubusercontent.com/libigl/CoMISo/master/LICENSE. Y. MIQ code in libigl sits in the `copyleft` namespace (directory `include/igl/copyleft` present, read; `comiso` subfolder path not individually confirmed).
- Dependencies: CoMISo can link Gurobi/CPLEX (commercial), Eigen (MPL2), SuiteSparse (some LGPL/GPL parts) **unverified**.
- Patent: none found in a quick search (not specifically searched).
- Recommendation: **reference-only**; reimplement a mixed-integer rounding (greedy rounding on a seamless param) in Rust over faer sparse solvers only if the global-param route is chosen.

## 6. Integer-Grid Maps and Quantized Global Parametrization
- Bommes, Campen, Ebke, Alliez, Hildebrandt, Kobbelt, "Integer-Grid Maps for Reliable Quad Meshing", SIGGRAPH 2013 (TOG 32(4)). Conditions on the parametrisation (seamless, integer-valued singularities, transition functions) that make QEx extraction valid.
- Campen, Bommes, Kobbelt, "Quantized Global Parametrization", SIGGRAPH Asia 2015 (TOG 34(6)). Idea: the original quantisation fix: choose integer positions via an iterative, topology-based approach guaranteeing no degenerate/flipped elements (robust integer-grid map).
- Value: theory for guaranteed validity, background for any "global param" method; QGP's code is part of an academic release (**unverified**).
- Code: no public reference found for QGP in this sweep (unverified); IGM is realised by the CoMISo/QEx stack (GPL-3).
- Licence: n/a / GPL for the CoMISo-based tools (see #5).
- Patent: none found in a quick search (not specifically searched).
- Recommendation: **reimplement-from-paper only if** global param is pursued; otherwise **skip** (QuadriFlow's flow covers the validity need).

## 7. Directional (libdirectional), N-RoSy design, PolyVector fields
- Knöppel, Crane, Pinkall, Schröder, "Globally Optimal Direction Fields", SIGGRAPH 2013 (TOG 32(4)): smoothest N-RoSy field as the smallest eigenvector of a complex Hermitian (sparse) problem (or its constrained variant); singularities positioned automatically. Diamanti, Vaxman, Panozzo, Sorkine-Hornung, "Designing N-PolyVector Fields with Complex Polynomials", SGP 2014: fields as roots of polynomials, allows non-orthogonal / feature-aligned crosses with a linear solve. Vaxman et al. "Directional-Field Synthesis, Design, and Processing", Eurographics STAR 2016.
- Value for us: **best differentiable-field starting point**: Knöppel's smoothing is a sparse eigen/linear problem (faer), PolyVector fits constraints (guide strokes as soft alignments); also the natural JAX loss (smoothness + alignment).
- Code: Directional https://github.com/avaxman/Directional (C++ header library).
- Licence: **MPL-2.0 per file header** (read in `include/directional/principal_matching.h`: "subject to the terms of the Mozilla Public License v. 2.0"); the repo has **no top-level LICENSE file** (contents listing showed only README; GitHub API says "none"). Bundled `external/eigen` has COPYING.APACHE/BSD/MPL2. Verified Y at header level only, not a repo licence file. URL: https://raw.githubusercontent.com/avaxman/Directional/master/include/directional/principal_matching.h (read via API).
- Patent: none found in a quick search (not specifically searched).
- Recommendation: **reimplement from paper** (all three are short linear-algebra formulations; MPL file-level copyleft makes direct porting awkward under MIT/Apache; do not translate headers).

## 8. Curvature-aligned and feature-preserving cross fields, sharp feature detection
- Curvature-aligned: principal-direction estimation (Cohen-Steiner & Morvan normal-cycle curvature 2003; Rusinkiewicz 2004 per-vertex curvature) as the field's alignment term; Instant Meshes uses a similar smoothing with a curvature term. (recall)
- Feature detection: dihedral-angle thresholding with hysteresis + connected-chain filtering; normal voting / "feature-sensitive" detection (Weber et al. 2012 "Sharp feature detection in point clouds", recall, **unverified title**); QuadWild computes feature lines by dihedral thresholds with sharp-feature expansion (README read mentions feature detection; details recall). Feature-aligned cross fields: Jakob 2015 crease handling; PolyVector fields (#7) handle sharp alignments; NeurCross (#10) learns curvature-aware fields.
- Value: for game assets, hard-surface props need sharp-edge alignment: dihedral with hysteresis is cheap, deterministic and adequate; the LLM/VLM can add or remove feature edges.
- Code/licence: no single reference; algorithms are textbook. Nothing to port.
- Patent: none found in a quick search (not specifically searched).
- Recommendation: **reimplement from paper** (small, own code).

## 9. Sketch / stroke-guided quad layout
- Takayama, Sorkine, Nealen, Igarashi, "Sketch-Based Generation and Editing of Quad Meshes", SIGGRAPH 2013 (TOG 32(4)) (title and venue from recall; **unverified** by fetch). Idea: user strokes on the mesh define edge-flow loops; the system solves for a quad layout consistent with strokes and edits it interactively.
- Marcias, Pietroni, Panozzo, Puppo, Sorkine-Hornung, "Animation-Aware Quadrangulation", SGP 2013 (adds a deformation-aware field). (recall)
- Marcias, Pietroni, et al. "Data-Driven Interactive Quadrangulation", SIGGRAPH 2015 (TOG 34(4)) (recall): a database of local patterns drives layout suggestions from strokes.
- Bommes, Campen, Ebke... survey: "Quad-Mesh Generation and Processing: A Survey" (CGF 2013) (recall). Interactive QuadWild-style tooling: QuadWild's repo includes a Qt UI for feature editing (recall; README not read for this).
- Value: the closest prior art to the "topology painter" product idea: strokes -> constraints. Useful design reference: strokes as hard alignment constraints in the cross field (PolyVector) plus optional singularity placements.
- Code: Takayama: **no public code found/unverified**; none of these have verified reference licences.
- Patent: none found in a quick search (not specifically searched); Takayama (Adobe/Autodesk-adjacent affiliations) is the one worth a proper Google Patents check **before** shipping a stroke-to-layout feature.
- Recommendation: **reimplement from paper** concept; **reference-only** for details; flag a manual patent check.

## 10. Neural and learned
- NeurCross: Dong, Wen, ... "NeurCross: A Self-Supervised Neural Approach for Representing Cross Fields in Quad Mesh Generation", arXiv 2405.13745 (v3 title "A Neural Approach to Computing Cross Fields for Quad Mesh Generation"), 2024 (NeurIPS 2024 per recall, **unverified**) (https://arxiv.org/abs/2405.13745). Idea: two networks jointly learn an SDF of the input and the cross field with curvature-alignment and smoothness losses, no training data. Code: https://github.com/QiujieDong/NeurCross. Licence: **AGPL-3.0** (LICENSE file read: "GNU AFFERO GENERAL PUBLIC LICENSE Version 3"). URL: https://raw.githubusercontent.com/QiujieDong/NeurCross/main/LICENSE. Y. Value: shows a JAX-friendly, optimisation-based field (per-shape, no dataset). Recommendation: **reference-only** (AGPL); the loss design can be reimplemented from the paper.
- Dielen, Lim, Bommes... "Learning Direction Fields for Quad Mesh Generation", CGF 40(5) (SGP 2021) (https://graphics.rwth-aachen.de/publication/03337). Idea: GNN predicts the direction field fed to a field-guided quadrangulator. Code/licence: not found, **unverified**. Recommendation: **reference-only**.
- Follow-up: "Learning Conjugate Direction Fields for Planar Quadrilateral Mesh Generation", arXiv 2511.11865, AAAI (search result only; not read).
- MeshAnything (Chen et al., 2024) and MeshAnything V2 (adjacent-mesh tokenisation): autoregressive transformer producing artist-like meshes from point clouds. Code licence: **S-Lab License 1.0, "Redistribution and use for non-commercial purpose"** (LICENSE.txt read in both repos: https://raw.githubusercontent.com/buaacyw/MeshAnything/main/LICENSE.txt, .../MeshAnythingV2/main/LICENSE.txt). **Non-commercial code**. HF weights: MeshAnything card has no licence field (`None`), V2 weights tagged `mit` on Hugging Face API (https://huggingface.co/api/models/Yiwen-ntu/MeshAnythingV2). Code and weights conflict; V2 also depends on Michelangelo's encoder (**unverified**). Recommendation: **skip** (NC code; ambiguity).
- BPT (Blocked and Patchified Tokenization, Weng et al., Tencent): code in https://github.com/Tencent-Hunyuan/bpt under the **Tencent Hunyuan 3D 2.0 Community License; first line of the file: "THIS LICENSE AGREEMENT DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA"** (file `License` read: https://raw.githubusercontent.com/Tencent-Hunyuan/bpt/main/License). **EU exclusion = flag.** HF weights tagged `mit` in the HF API (https://huggingface.co/api/models/whaohan/bpt) which conflicts with the repo licence: treat as unusable until the owner decides. Recommendation: **skip** (EU exclusion).
- DeepMesh (Zhao et al., 2025, RL-aligned autoregressive mesh generation): repo LICENSE file is **Apache-2.0** (read; https://raw.githubusercontent.com/zhaorw02/DeepMesh/main/LICENSE) while README badge says MIT; HF weights tagged `mit` (https://huggingface.co/api/models/zzzrw/DeepMesh). Both permissive, but trained-data provenance **unverified** (likely Objaverse mix, mixed licences). Recommendation: **reference-only** (an offline benchmark candidate, outputs usable per owner offline-tool rule only after a data check).
- Meshtron (NVIDIA, arXiv 2412.09548, Dec 2024; https://arxiv.org/abs/2412.09548): large autoregressive hourglass transformer, up to 64K faces, conditioned on point cloud and face-count/quad control. **No public code or weights found** in the search (unverified). Recommendation: **reference-only**.
- Value for fymesher: none of these are a base for the core; they are optional "propose a topology" baselines for comparisons. Autoregressive output has no edge-flow guarantees and wrecks UV/bake needs.
- Patent: NVIDIA (Meshtron): not searched, **unverified**.

## 11. Dependency licences (build-time facts, verified where noted)
| dependency | licence | verification |
|---|---|---|
| libigl | dual: files default **MPL-2.0** (header of cotmatrix.h read), copyleft module under `igl/copyleft` **GPL** (LICENSE.GPL and LICENSE.MPL2 both exist; GitHub API spdx says GPL-3.0 for the repo) | Y (file listing + one header); per-file check needed |
| Geogram | **BSD-3-Clause** (LICENSE read: "BSD 3-Clause License, Copyright (c) 2000-2022 Inria") https://raw.githubusercontent.com/BrunoLevy/geogram/main/LICENSE | Y. Caveat: some Geogram third-party parts (Tetgen, etc.) are under other licences: **unverified** |
| OpenMesh | BSD-3-Clause (LICENSE header read in a fork `Lawrencemm/OpenMesh`; upstream not read) | partial |
| Eigen | **MPL-2.0** (COPYING.MPL2 read from gitlab.com/libeigen/eigen); a few sparse modules LGPL (QuadriFlow README) | Y |
| vcglib | **GPL-3.0** (LICENSE.txt read) | Y |
| CoMISo | **GPL-3.0** | Y |
| CGAL | GPL/LGPL/commercial dual per module: **not checked here** | N (from memory only) |
| Gurobi | commercial | not checked (well known; no verification performed) |
| OptCuts | **MIT** (LICENSE.txt read) | Y |

Recommendation for the repo: use libigl/Geogram/OpenMesh only as references; no linking into the Rust core.

## 12. QEM decimation and meshoptimizer
- Garland & Heckbert, "Surface Simplification Using Quadric Error Metrics", SIGGRAPH 1997. Idea: collapse the edge minimising a sum-of-squared-plane-distance quadric; optional boundary/attribute extensions (Hoppe 1999, "New Quadric Metric for Simplifying Meshes with Appearance Attributes").
- Value: the triangle-LOD half of the product (when quads are not needed) and a cheap pre-simplifier before the field solve; cheap to reimplement in Rust.
- Reference: meshoptimizer https://github.com/zeux/meshoptimizer. Licence **MIT** (LICENSE.md read: "MIT License, Copyright (c) 2016-2026 Arseny Kapoulkine"). URL: https://raw.githubusercontent.com/zeux/meshoptimizer/master/LICENSE.md. Y.
- Rust binding: `meshopt` crate 0.7.0, crates.io metadata `MIT OR Apache-2.0` (binding; the bundled C++ is MIT).
- Patent: the QEM method is old (1997); none found in a quick search (not specifically searched).
- Recommendation: **reimplement from paper** for our own collapse (control over feature edges, bake-friendly); **port/use** meshoptimizer for index/vertex-cache/LOD utilities.

## 13. Isotropic remeshing and pmp-library
- Botsch & Kobbelt, "A Remeshing Approach to Multiresolution Modeling", SGP 2004: iterate split-long / collapse-short / flip-for-valence / tangential smoothing with reprojection.
- Value: a triangle remesher to regularise a triangle mesh before field computation or after extraction; trivial and parallel-safe in Rust.
- Reference: pmp-library https://github.com/pmp-library/pmp-library . Licence **MIT** (LICENSE.txt read: "MIT License Copyright (C) 2011-2026 the Polygon Mesh Processing Library developers; Copyright (C) 2001-2005 Computer Graphics Group, RWTH Aachen"). URL: https://raw.githubusercontent.com/pmp-library/pmp-library/master/LICENSE.txt. Y. (The RWTH Aachen header means the code descends from OpenMesh-era code; still MIT as read.)
- Patent: none found in a quick search (not specifically searched).
- Recommendation: **reimplement from paper**; may **port** pmp's MIT algorithms with attribution.

## 14. Edge-flow, RTFM-class, quad-dominant with edge flow
- "Reliable Feature-Line Driven Quad-Remeshing" is QuadWild (#3).
- **RTFM**: I could not identify a retopology method called "RTFM" in this sweep (no source found; I did not run a dedicated search). If the owner has a citation, send it.
- Other edge-flow-aware references (from recall, **unverified**): Pietroni et al. "Arc-Swept Quadrangulation"? not confirmed; "Instant Meshes with orientation and position singularities"; Quadriflow's singularity-aware flow; "Quad-Dominant Remeshing with Edge Flow"? **no confirmed title**. Do not cite these without checking.
- Recommendation: **skip** until the user supplies an identification.

## 15. UV-aware / bake-aware topology
- xatlas: https://github.com/jpcy/xatlas . Licence **MIT** (LICENSE read: "MIT License, Copyright (c) 2018-2020 Jonathan Young"). URL: https://raw.githubusercontent.com/jpcy/xatlas/master/LICENSE. Y. Mesh parametrisation/atlas packer (derived from thekla_atlas; the README attributes parts to other licences: **unverified** here).
- Boundary First Flattening: Sawhney & Crane, "Boundary First Flattening", TOG 2018 (SIGGRAPH 2018 talk). Licence **MIT** (LICENSE read, "Copyright (c) 2017 Rohan Sawhney and Keenan Crane"). URL: https://raw.githubusercontent.com/GeometryCollective/boundary-first-flattening/master/LICENSE. Y. Idea: conformal flattening by prescribing boundary curvature/length: exposes the cut/seam placement.
- OptCuts: Li, Panozzo, Zorin..., "OptCuts: Joint Optimization of Surface Cuts and Parameterization", SIGGRAPH Asia 2018. Licence **MIT** (`LICENSE.txt` read). URL: https://raw.githubusercontent.com/liminchen/OptCuts/master/LICENSE.txt. Y. Dependencies (libigl, Eigen etc.) **unverified**.
- Seamless parametrisation (Bommes 2009, Myles & Zorin "Global Parametrization by Incremental Flattening" 2012): reference-only. "Texture-aware remeshing" is not a single identified paper: **no citation confirmed**.
- Value: game assets need UV/seam-aware topology (seams on edge-flow lines, bake reprojection). Seam placement could be another thing the LLM/VLM paints; xatlas gives a pragmatic packer baseline.
- Patent: none found in a quick search (not specifically searched).
- Recommendation: **use xatlas via FFI or port** (MIT); **reimplement-from-paper / reference** for BFF and OptCuts (MIT: even porting is legal, but each has heavy library deps).

## 16. Rust ecosystem crates (crates.io metadata, queried 2026-12-02; the GitHub repos' LICENSE files not individually read)
| crate | version | licence (crates.io metadata) | use |
|---|---|---|---|
| gltf | 1.4.1 | MIT OR Apache-2.0 | glTF I/O |
| tobj | 4.0.5 | MIT | OBJ I/O |
| nalgebra | 0.35.0 | Apache-2.0 | linear algebra |
| glam | 0.34.3 | MIT OR Apache-2.0 | small vec/mat |
| faer | 0.24.4 | MIT (repo at codeberg.org/sarah-quinones/faer) | sparse Cholesky/LU/eig: replaces Eigen/SuiteSparse |
| sprs | 0.11.6 | MIT OR Apache-2.0 | sparse mats |
| rayon | 1.12.0 | MIT OR Apache-2.0 | parallelism |
| kiddo | 6.3.2 | MIT OR Apache-2.0 | kd-tree |
| rstar | 0.14.0 | MIT OR Apache-2.0 | r-tree |
| pyo3 | 0.30.1 | MIT OR Apache-2.0 | Python bindings |
| maturin | 1.16.0 | MIT OR Apache-2.0 | wheel builds |
| meshopt | 0.7.0 | MIT OR Apache-2.0 | binding to meshoptimizer |
| half-edge, mesh-remesh | (crate names not found) | n/a | no crates found under those exact names; a broader search for Rust half-edge / remeshing crates was **not done**: do before writing our own mesh kernel |
- Other tools: JAX **Apache-2.0** (LICENSE read: https://raw.githubusercontent.com/jax-ml/jax/main/LICENSE). MCP Python SDK **MIT** (LICENSE read, "Copyright (c) 2024 Anthropic, PBC": https://raw.githubusercontent.com/modelcontextprotocol/python-sdk/main/LICENSE).
- Caveat: `nalgebra` is Apache-2.0 only per metadata (compatible with the repo's dual); `faer` MIT only.
- Recommendation: use all of the above; faer is the key replacement for the GPL/LGPL solver stack.

---

## Summary table

| method | year | ref impl | licence (verified? Y/N) | recommendation |
|---|---|---|---|---|
| Instant Meshes | 2015 | wjakob/instant-meshes | BSD-3 (Y) | port |
| QuadriFlow | 2018 | hjwdzh/QuadriFlow | BSD-style file / README says MIT (Y, head-read); Eigen Cholesky LGPL parts avoidable | reimplement (flow), may reference |
| QuadWild | 2021 | nicopietroni/quadwild | GPL-3 (Y; API+README) | reference-only / clean-room from paper |
| Bi-MDF quantisation | 2023 | cgg-bern/quadwild-bimdf | GPL-3 (Y) | reimplement from paper (clean room), deferred |
| QEx / libQEx | 2013 | hcebke/libQEx | GPL-3 (Y) | reimplement from paper |
| MIQ + CoMISo | 2009 | libigl/CoMISo | GPL-3 (Y) | reference-only |
| IGM / QGP | 2013/2015 | none public found | n/a (N) | skip unless global param route taken |
| Directional / N-RoSy / PolyVector | 2013/2014 | avaxman/Directional | MPL-2.0 per header, no top-level LICENSE (partial) | reimplement from paper |
| curvature / feature cross fields, dihedral features | various | n/a | n/a | reimplement |
| Sketch-based quad layout (Takayama; Marcias) | 2013/2015 | none found | n/a (N) | reimplement concept; manual patent check |
| NeurCross | 2024 | QiujieDong/NeurCross | AGPL-3 (Y) | reference-only |
| Dielen et al. learned fields | 2021 | not found | N | reference-only |
| MeshAnything / V2 | 2024 | buaacyw/MeshAnything(V2) | S-Lab NC code (Y); V2 weights tagged MIT on HF (API) | skip |
| BPT | 2024/25 | Tencent-Hunyuan/bpt | Tencent Hunyuan 3D 2.0 licence, **EU/UK/South Korea excluded** (Y) | skip |
| DeepMesh | 2025 | zhaorw02/DeepMesh | Apache-2.0 file, README badge MIT, HF MIT (Y); data provenance N | reference-only |
| Meshtron | 2024 | no code found | N | reference-only |
| QEM + meshoptimizer | 1997 / 2016 | zeux/meshoptimizer | MIT (Y) | reimplement + use meshoptimizer |
| Isotropic remeshing + pmp | 2004 | pmp-library | MIT (Y) | reimplement / may port |
| xatlas | 2018 | jpcy/xatlas | MIT (Y) | use/port |
| Boundary First Flattening | 2018 | GeometryCollective/BFF | MIT (Y) | reference / port possible |
| OptCuts | 2018 | liminchen/OptCuts | MIT (Y) | reference |
| RTFM | ? | not identified | N | skip until identified |
| Rust crates (gltf, tobj, nalgebra, glam, faer, sprs, rayon, kiddo, rstar, pyo3, maturin) | n/a | crates.io | metadata only (partial) | use |

## Must-port dependency notes
- The two recommended ports (Instant Meshes, QuadriFlow) are permissive. QuadriFlow's only copyleft exposure is Eigen's LGPL sparse Cholesky, which `BUILD_FREE_LICENSE` avoids and which faer replaces entirely.
- Every feature-aligned layout method of high quality (QuadWild, Bi-MDF, libQEx, CoMISo/MIQ) is GPL-3 or depends on GPL-3 (vcglib, CoMISo); QuadWild's original ILP also uses commercial Gurobi. Those can only be clean-room reimplemented from the papers.
- NeurCross is AGPL; the NC / EU-exclusion terms apply to MeshAnything (S-Lab NC), BPT (Tencent: EU, UK, South Korea excluded).
- Open gaps: patent searching (only one web search), CGAL / Gurobi / OpenMesh upstream licences, xfield_tracer licence, RTFM identity, Takayama/Marcias code availability.
