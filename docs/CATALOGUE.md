# Algorithm catalogue

<!-- GENERATED FILE - do not edit. Source: docs/CATALOGUE.json. Regenerate: python3 scripts/docs/catalogue.py --render; verify: --check. -->

Generated from [`CATALOGUE.json`](CATALOGUE.json) by `python3 scripts/docs/catalogue.py --render` (do not edit by hand; `--check` fails when this file is stale). Every algorithm, paper and tool considered for fymesher, one row each, with its status in this repo. Origin: research survey, 2026-12-06 ([`research/SURVEY_2026-12.md`](research/SURVEY_2026-12.md)); the survey's verification level is kept in column *ver*.

Status: **implemented** = the repo implements the algorithm (module or file:line in the notes); **planned** = in the survey's ranked first modules (rank in the notes); **candidate** = not started ("partial: ..." when the repo has a part of it); **rejected** = decided against (reason in the notes).

## Counts

| status | rows |
|---|---|
| implemented | 10 |
| planned | 31 |
| candidate | 79 |
| rejected | 0 |
| **total** | **120** |

| family | rows | implemented | planned | candidate | rejected |
|---|---|---|---|---|---|
| hidden | 11 | 2 | 3 | 6 | 0 |
| repair | 3 | 0 | 0 | 3 | 0 |
| simplify | 19 | 1 | 4 | 14 | 0 |
| voxel | 8 | 1 | 2 | 5 | 0 |
| features | 7 | 2 | 2 | 3 | 0 |
| structure | 23 | 0 | 4 | 19 | 0 |
| relations | 8 | 0 | 4 | 4 | 0 |
| template | 6 | 0 | 4 | 2 | 0 |
| stitch | 8 | 0 | 3 | 5 | 0 |
| quad | 10 | 4 | 0 | 6 | 0 |
| learned-gen | 9 | 0 | 1 | 8 | 0 |
| uv-bake | 4 | 0 | 1 | 3 | 0 |
| eval | 4 | 0 | 3 | 1 | 0 |

## Hidden geometry, shells and solids (`hidden`, ids H..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| H01 | Visibility drop shell clean (game T210, ours) | 2026 | double-shell blob; thin shell with interior junk | have | implemented | VERIFIED-REPO | [paper](../docs/research/SHELL_CLEAN_T210_v01.md) [code](../crates/fymesher-core/src/clean.rs) `fymesher-core::clean` | implemented: crates/fymesher-core/src/clean.rs:2064 clean() - weld, two-sided visibility drop (clean.rs:439), confetti strip, bounded repairs, Liepa-style seal (clean.rs:1968), second pass; survey rank: top-8 #8 (as a component) |
| H02 | Per-face visibility score (ours, V1) | 2026 | any generated mesh (router measurement) | have | implemented | VERIFIED-REPO | [paper](../docs/status/FYM-V1.md) [code](../crates/fymesher-core/src/visibility.rs) `fymesher-core::visibility` | implemented: crates/fymesher-core/src/visibility.rs:259 face_visibility(), visibility.rs:429 hidden_share(); paper: docs/status/FYM-V1.md |
| H03 | Generalized winding number (Jacobson, Kavan, Sorkine-Hornung) | 2013 | open, self-intersecting, non-manifold soups; solidify before voxel | M | planned | VERIFIED-REPO | [paper](https://users.cs.utah.edu/~ladislav/jacobson13robust/jacobson13robust.html) | survey rank: top-8 #8; code: libigl (repo spdx GPL-3.0; winding_number files MPL-2.0 per PAPERS #26) |
| H04 | Fast winding numbers (Barill et al.) | 2018 | as H03 at 1-31 M tris | M | candidate | VERIFIED-REPO |  | paper: SIGGRAPH 2018 (docs/PAPERS.md #27); code: libigl fast_winding_number (MPL-2.0 per PAPERS #27) |
| H05 | Antipodal method for 3D generalized winding numbers | 2026 | as H03, GPU | M | candidate | VERIFIED | [paper](https://arxiv.org/abs/2605.01536) | code: not checked |
| H06 | 3D alpha wrapping with offset (Portaneri et al., CGAL Alpha_wrap_3) | 2022 | double-shell blob; soup with gaps (outer hull only) | M (port) / S (Python bench arm) | planned | SNIPPET | [paper](https://doc.cgal.org/latest/Alpha_wrap_3/) | survey rank: top-8 #8; code: CGAL Alpha_wrap_3 |
| H07 | CelloCut: watertight remeshing via tetrahedral cell cuts (Yang et al.) | 2026 | double shells, single-layer sheets, large missing regions | S (bench arm) / L (port) | planned | VERIFIED | [paper](https://arxiv.org/abs/2605.17853) [code](https://github.com/rangeryx-66/CelloCut) | survey rank: top-8 #8 |
| H08 | fTetWild envelope tetrahedralisation (Hu et al.) | 2020 | soups with self-intersections (solid extraction) | S (arm) / XL (port) | candidate | VERIFIED | [paper](https://arxiv.org/abs/1908.03581) [code](https://github.com/wildmeshing/fTetWild) |  |
| H09 | ManifoldPlus (Huang, Zhou, Guibas) | 2020 | soup -> outer manifold | S (arm) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2005.11621) [code](https://github.com/hjwdzh/ManifoldPlus) | partial: crates/fymesher-core/src/close.rs:316 close_handles_for() (voxel closing + projection; no octree exterior-face extraction) |
| H10 | Mesh arrangements for solid geometry (Zhou, Grinspun, Zorin, Jacobson) | 2016 | interpenetrating fused parts (generated assemblies) | L | candidate | SNIPPET | [paper](https://www.cs.columbia.edu/cg/mesh-arrangements) | code: libigl copyleft/cgal |
| H12 | Commercial interior removal (InstaLOD occlusion cull, Unity deleteOccludedAdvanced, Simplygon geometry culling, UE Proxy Geometry) | 2025 | hidden interior junk | ref | candidate | SNIPPET | [paper](https://docs.unity.com/en-us/asset-transformer-sdk/2026.1/manual/functions/deleteoccludedadvanced) | code: commercial |

## Repair (`repair`, ids RP..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| RP1 | Liepa hole filling (min-weight triangulation + refine + fair) | 2003 | small holes after shell clean | have | candidate | VERIFIED-REPO | [paper](https://diglib.eg.org/handle/10.2312/SGP.SGP03.200-206) | partial: seal triangulation in crates/fymesher-core/src/clean.rs: liepa_dp() min-weight triangulation via fill_polygon() (chord split for big loops; fairness acceptance check in seal_loop()), inside seal(); opt-in post-pass (clean.t210 param fill = refine or fair, default minimal = none): clean_welded_once() calls refine_fair() in crates/fymesher-core/src/fill.rs on the final fill patches (refine = refinement and edge relaxation, fair = also fairing); code: CGAL (GPL) |
| RP2 | Robust repair of polygonal models via octree sign (Ju) | 2004 | large holes, cracks, soups | M | candidate | SNIPPET | [paper](https://www.cs.wustl.edu/~taoju/research/scanpaper_final.pdf) | code: PolyMender (licence not checked) |
| RP3 | Zippering (Turk & Levoy 1994; controlled zipping Marras et al. 2010) | 2010 | stitch repair; scan patches | M | candidate | SNIPPET | [paper](https://www.scitepress.org/Papers/2010/28343/28343.pdf) |  |

## Simplification and LOD (`simplify`, ids S..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| S01 | QEM edge collapse (Garland & Heckbert), crease-aware | 1997 | any; the universal budget step | have | implemented | VERIFIED-REPO | [code](../crates/fymesher-core/src/decimate.rs) `fymesher-core::decimate` | implemented: crates/fymesher-core/src/decimate.rs:149 decimate() - QEM edge collapse, boundary/crease constraint planes (decimate.rs:195); survey rank: first-10 #2, top-8 #1 (as a component); paper: SIGGRAPH 1997 (docs/PAPERS.md #2) |
| S02 | Attribute quadrics with discontinuities (Hoppe, New Quadric Metric) | 1999 | artist meshes with UV seams; baked LODs that keep UVs | M | candidate | SNIPPET | [paper](https://hhoppe.com/newqem.pdf) | code: meshoptimizer simplifyWithAttributes (MIT) as reference |
| S03 | Probabilistic quadrics (Trettner & Kobbelt) | 2020 | noisy generated surfaces; QEF in dual contouring | S | planned | VERIFIED | [paper](https://diglib.eg.org/handle/10.1111/cgf13933) [code](https://github.com/Philip-Trettner/probabilistic-quadrics) | survey rank: first-10 #4, first-10 #5, top-8 #2, top-8 #3 |
| S04 | Memoryless simplification (Lindstrom & Turk) | 1998 | volume/area-preserving LODs | S | candidate | FROM MEMORY |  | paper: IEEE Vis 1998 / TVCG 1999; URL not checked |
| S05 | Vertex clustering (Rossignac & Borrel) | 1993 | far LODs, soups, many crumbs | S | candidate | SNIPPET | [paper](https://www.cs.princeton.edu/courses/archive/fall06/cos526/lectures/simplification.pdf) | code: VTK, meshoptimizer simplifySloppy |
| S06 | Quadric vertex clustering / out-of-core (Lindstrom) | 2000 | 31 M-tri HIGH -> working copy in one pass | S | candidate | SNIPPET | [paper](https://www.cs.princeton.edu/courses/archive/spr01/cs598b/papers/lindstrom00.pdf) | code: VTK vtkQuadricClustering (BSD) |
| S07 | meshoptimizer 1.0 simplify (QEM w/ attributes, vertex lock, permissive, sloppy) | 2025 | everything game-LOD (Godot's own importer LOD uses it) | S (bench arm via meshopt crate) | planned | VERIFIED | [paper](https://zeux.io/2025/12/09/meshoptimizer-v1/) [code](https://github.com/zeux/meshoptimizer) | survey rank: top-8 #3 |
| S08 | Simplifying textured triangle meshes in the wild (Liu et al.) | 2024 | generated/wild meshes with many components | M | candidate | VERIFIED | [paper](https://arxiv.org/abs/2409.15458) | code: not checked |
| S09 | FA-QEM feature-aware quadric (Bhosikar et al.) | 2026 | AI-generated and real-world assets | M | candidate | VERIFIED | [paper](https://arxiv.org/abs/2605.14029) | code: no code found |
| S10 | PaMO GPU remesh + intersection-free simplify + safe projection (Oh et al.) | 2025 | any mesh -> low poly; 2 M -> 20 k in 3 s on RTX 4090 | M (algorithm) / bench arm if code lands | candidate | VERIFIED | [paper](https://arxiv.org/abs/2509.05595) [code](https://github.com/seonghunn/PaMO) | code: (no licence, 0 stars at check) |
| S11 | Robust low-poly meshing for general 3D models (Chen, Pan, Wu, Vouga, Gao) | 2023 | in-the-wild props (Thingi10K subset) | bench arm only (Windows/Wine) | candidate | VERIFIED | [paper](https://robust-low-poly-meshing.github.io/) | code: Windows EXE only (RoLoPM_EXE.zip) |
| S12 | Low-poly mesh generation for building models: visual hull + primitive carving (Gao, Wu, Pan) | 2022 | planar hard-surface; far LOD | M | candidate | SNIPPET | [paper](https://dyingbrain.github.io/assets/LowPoly-2022.pdf) |  |
| S13 | Visibility-guided simplification (Zhang & Turk) | 2002 | hidden/low-visibility regions; owner idea (1) | S | planned | SNIPPET | [paper](https://faculty.cc.gatech.edu/~turk/vis_simp/vis_simp.html) | survey rank: first-10 #4, top-8 #3 |
| S14 | Appearance-driven simplification via differentiable rendering (Hasselgren et al., nvdiffmodeling) | 2021 | final polish of LOD0/LOD1 vertex positions | L | candidate | VERIFIED | [paper](https://arxiv.org/abs/2104.03989) [code](https://github.com/NVlabs/nvdiffmodeling) |  |
| S15 | Mesh optimization refit, fixed connectivity (Hoppe et al.) | 1993 | every LOD after decimation | S (tri port) | planned | VERIFIED-REPO | [code](../crates/fymesher-core/src/quad/refit.rs) | partial: crates/fymesher-core/src/quad/refit.rs:165 refit(), refit.rs:196 refit_creases() - Hoppe 1993 refit on the quad PolyMesh in the quad pipeline (quad/mod.rs:894); no triangle-LOD path; survey rank: first-10 #3, top-8 #1; paper: SIGGRAPH 1993 (docs/PAPERS.md #21) |
| S16 | Feature-preserving mesh decimation for normal integration (Heep & Zell) | 2025 | 2.5D detail panels | M | candidate | VERIFIED | [paper](https://arxiv.org/abs/2504.00867) | code: not checked |
| S17 | Progressive meshes / nested LOD chain (Hoppe) | 1996 | LOD ladders (game nested-LOD rule) | S | candidate | FROM MEMORY |  | partial: crates/fymesher-core/src/quad/lod.rs:305 reduce() - nested quad LODs by ring collapse; no progressive-mesh collapse record; paper: SIGGRAPH 1996; URL not checked; code: quad/lod.rs (ring collapse) |
| S18 | GPU QEM + clean + normal bake + parallel UV (AssetGen) | 2026 | generated assets at fixed budget | ref | candidate | VERIFIED | [paper](https://arxiv.org/abs/2605.26137) | code: not checked |
| S19 | Simplygon remeshing (OnScreenSize, closed 2-manifold, interior removal) | 2025 | proxies, far LODs, hard-surface props | ref | candidate | SNIPPET | [paper](https://documentation.simplygon.com/overview/concepts/remeshing.html) | code: commercial |

## Voxel / isosurface fallback (`voxel`, ids V..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| V01 | Morphological closing on voxel grid + project to HIGH (ours, S1c) | 2026 | high-genus / open / crumb meshes that QEM cannot take to budget | have | implemented | VERIFIED-REPO | [paper](../crates/fymesher-core/src/close.rs) [code](../crates/fymesher-core/src/close.rs) `fymesher-core::close` | implemented: crates/fymesher-core/src/close.rs:316 close_handles_for() - voxel morphological closing, well-composed boundary, Taubin smooth + projection to the HIGH; survey rank: first-10 #2, top-8 #1 (as a component) |
| V02 | Solid voxel ladder + COLLAPSE + pick by raking with IoU guard (game VC lane) | 2026 | moulded, organic, weapons, characters (game winners) | M | planned | VERIFIED-REPO | [paper](../docs/research/SOURCES_GAME_PROPS_v01.md) | survey rank: first-10 #2, top-8 #1; code: game tools (not copied); paper: docs/research/SOURCES_GAME_PROPS_v01.md section 3.1 |
| V03 | Marching cubes / surface nets | 1987 | smooth/organic remainder | S | candidate | FROM MEMORY | [paper](https://en.wikipedia.org/wiki/Marching_cubes) | code: many (e.g. fast-surface-nets crate) |
| V04 | Dual contouring with QEF (Ju et al.) + manifold DC (Schaefer, Ju, Warren) | 2002 | planar hard-surface remainder; crisp creases at voxel res | M | planned | SNIPPET | [paper](https://www.cs.wustl.edu/~taoju/research/dualContour.pdf) | survey rank: first-10 #5, top-8 #2 |
| V05 | Dual marching cubes (Schaefer & Warren) | 2004 | adaptive fallback | M | candidate | SNIPPET | [paper](https://people.engr.tamu.edu/schaefer/research/dmc.pdf) |  |
| V06 | Dual contouring of signed distance data (Carrera et al.) | 2026 | SDF-only inputs; generator SDF grids | M | candidate | VERIFIED | [paper](https://arxiv.org/abs/2604.00157) | code: not checked |
| V07 | FlexiCubes (Shen et al.) | 2023 | gradient-based extraction/refit (GPU) | M | candidate | VERIFIED | [paper](https://arxiv.org/abs/2308.05371) [code](https://github.com/nv-tlabs/FlexiCubes) |  |
| V08 | Neural dual contouring (Chen et al.) | 2022 | learned sharp extraction | L | candidate | VERIFIED | [paper](https://arxiv.org/abs/2202.01999) | code: not checked |

## Features and curves (`features`, ids F..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| F01 | Dihedral threshold + hysteresis + chain filter (ours, M0) | 2026 | clean sharp creases | have | implemented | VERIFIED-REPO | [paper](../docs/PAPERS.md) [code](../crates/fymesher-core/src/features.rs) `fymesher-core::features` | implemented: crates/fymesher-core/src/features.rs:89 detect_features() (dihedral threshold); hysteresis (angle_hi/angle_lo) and chain filter in features.rs:522 detect_features_voting(), VotingParams at features.rs:340; paper: docs/PAPERS.md row 14 |
| F02 | Multi-ring normal voting + multiscale (ours, M1) | 2026 | voxel-rounded creases (1-3 voxels) | have | implemented | VERIFIED-REPO | [paper](../docs/DESIGN.md) [code](../crates/fymesher-core/src/features.rs) `fymesher-core::features` | implemented: crates/fymesher-core/src/features.rs:522 detect_features_voting() - multi-ring strength with multiscale (features.rs:390), NMS, bridging, chain filter; paper: docs/DESIGN.md section 1. Pipeline stages, S2 features |
| F03 | Crest lines by local polynomial fitting (Yoshizawa, Belyaev, Seidel) | 2005 | rounded creases (a rounded crease is a ridge) | M | candidate | VERIFIED-REPO | [paper](https://dblp.uni-trier.de/rec/conf/spm/YoshizawaBS05) | code: none found |
| F04 | Bilateral normal filtering + vertex update (Zheng et al.) | 2011 | 0.2 % noise generated meshes (S1 spike pre-step) | S | planned | FROM MEMORY |  | survey rank: first-10 #6; paper: IEEE TVCG 2011; URL not checked; code: libigl/others |
| F05 | Curve terms: line/arc/circle/spline MDL fit of feature chains (S1b spike) | 2026 | feature curves -> loops -> guides (owner idea 2) | M | planned | VERIFIED-REPO |  | survey rank: first-10 #10, top-8 #5; paper: S1b structure spike notes v02 (unmerged research branch, not in this repo); code: scripts/spikes/structure (branch) |
| F06 | Minimum cycle basis / face loops of the feature graph (Horton; de Pina) | 1987 | closed feature loops for caps/profiles | S | candidate | VERIFIED-REPO | [paper](https://dare.uva.nl/id/93573ea1-c3ea-4321-a479-294c74b7f0bb) | code: textbook |
| F07 | NerVE neural volumetric edges | 2023 | CAD-like parts | L | candidate | VERIFIED | [paper](https://arxiv.org/abs/2303.16465) | code: not checked |

## Structure: segmentation, primitives, programs (`structure`, ids P..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| P01 | Efficient RANSAC primitives + leftovers (Schnabel, Wahl, Klein) | 2007 | planar hard-surface; simple round parts | M | planned | VERIFIED-REPO |  | survey rank: first-10 #6, top-8 #4; paper: S1 prior-art notes P1 (CGF 26(2):214-226); code: CGAL Shape_detection (GPL) |
| P02 | Variational shape approximation (Cohen-Steiner, Alliez, Desbrun) | 2004 | planar hard-surface (crate) | M | planned | VERIFIED-REPO | [paper](https://doc.cgal.org/latest/Surface_mesh_approximation/) | survey rank: first-10 #6, top-8 #4; code: CGAL Surface_mesh_approximation |
| P03 | Slippage segmentation (Gelfand & Guibas) | 2004 | revolution and extrusion surfaces | M | candidate | VERIFIED-REPO |  | paper: S1 prior-art notes R2 (SGP 2004:219-228); code: none found |
| P04 | Surface-of-revolution axis by line-complex fit to normals (Pottmann & Randrup) | 1998 | surface of revolution (barrel, bottles, cans, wheels) | S | planned | SNIPPET |  | survey rank: first-10 #10, top-8 #5; paper: Computing (Springer) 1998; URL not checked |
| P05 | Profile casting extrusion search (S1 spike, ours) | 2026 | extruded parts (prismatic) | M | candidate | VERIFIED-REPO |  | paper: S1b structure spike notes v01 (unmerged research branch, not in this repo); code: scripts/spikes/structure (branch) |
| P06 | Program search: inverse CSG add/sub terms, MDL, beam (S1b spike, ours) | 2026 | prismatic / CSG-like hard-surface parts | L | candidate | VERIFIED-REPO |  | paper: S1b structure spike notes v02 (unmerged research branch, not in this repo); code: scripts/spikes/structure (branch) |
| P07 | InverseCSG (Du et al.) | 2018 | clean CAD | ref | candidate | VERIFIED-REPO | [paper](https://doi.org/10.1145/3272127.3275006) | code: project page code (licence not confirmed) |
| P08 | Evolutionary CSG tree extraction (Friedrich, Fayolle et al.) | 2019 | noisy scans of CAD-like parts | ref | candidate | VERIFIED-REPO | [paper](https://doi.org/10.1145/3321707.3321771) |  |
| P09 | Point2Cyl extrusion cylinders (Uy et al.) | 2022 | sketch-extrude CAD | L | candidate | VERIFIED | [paper](https://arxiv.org/abs/2112.09329) [code](https://github.com/mikacuy/point2cyl) | code: (licence per S1 doc) |
| P10 | CAD-Recode point cloud -> CadQuery code (Rukhovich et al.) | 2025 | sketch-extrude CAD parts | M (bench arm, GPU) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2412.14042) [code](https://github.com/filaPro/cad-recode) |  |
| P11 | cadrille (RL multimodal CAD) / CADReasoner (iterative program editing) | 2026 | sketch-extrude CAD | ref | candidate | VERIFIED | [paper](https://arxiv.org/abs/2603.29847) | code: not checked |
| P12 | Point2CAD: segments + primitives + neural freeform + B-rep | 2023 | mixed CAD with freeform | ref | candidate | VERIFIED | [paper](https://arxiv.org/abs/2312.04962) [code](https://github.com/prs-eth/point2cad) | code: (see S1 doc) |
| P13 | PrimitiveAnything (Ye et al.) | 2025 | coarse abstraction of any object; far LOD / collision | S (bench arm) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2505.04622) [code](https://github.com/PrimitiveAnything/PrimitiveAnything) |  |
| P14 | Marching-Primitives superquadrics from SDF (Liu, Wu, Ruan, Chirikjian) | 2023 | amorphous / organic parts abstraction (stones) | M (port) | candidate | VERIFIED-REPO | [paper](https://github.com/ChirikjianLab/Marching-Primitives) [code](https://github.com/ChirikjianLab/Marching-Primitives) |  |
| P15 | CoACD approximate convex decomposition (Wei et al.) | 2022 | collision hulls; part proposals for assemblies | S (crate/FFI or bench) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2205.02961) [code](https://github.com/SarahWeiii/CoACD) |  |
| P16 | Kinetic surface reconstruction (Bauchet & Lafarge) / PolyFit (Nan & Wonka) | 2020 | planar hard-surface (boards, crates, buildings) | L (port) / S (arm) | candidate | SNIPPET | [paper](https://doc.cgal.org/latest/Kinetic_surface_reconstruction/) | code: CGAL KSR / Polygonal_surface_reconstruction |
| P17 | MeshCoder point cloud -> Blender Python parts (Dai et al.) | 2025 | man-made objects in 41 categories | M (bench arm) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2508.14879) [code](https://github.com/Sage-PhysicalAI/MeshCoder) |  |
| P18 | ShapeCoder / ShapeMOD abstraction discovery (Jones et al.) | 2023 | families of props (kit pieces, repeated designs) | ref | candidate | VERIFIED | [paper](https://arxiv.org/abs/2305.05661) [code](https://github.com/rkjones4/ShapeCoder) |  |
| P19 | PartField feature fields (Liu et al., NVIDIA) | 2025 | assemblies / mixed props; generated meshes | S (wrap) | planned | VERIFIED | [paper](https://arxiv.org/abs/2504.11451) [code](https://github.com/nv-tlabs/PartField) | survey rank: top-8 #7 |
| P20 | SAMPart3D / PartSAM / P3-SAM (3D part segmentation) | 2025 | assemblies; semantic parts | S (wrap) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2509.21965) [code](https://github.com/Pointcept/SAMPart3D) | code: (MIT) |
| P21 | HoloPart amodal part completion (Yang et al.) | 2025 | fused/merged parts in generated meshes | M (bench arm) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2504.07943) [code](https://github.com/VAST-AI-Research/HoloPart) |  |
| P22 | Shape diameter function segmentation (Shapira, Shamir, Cohen-Or) | 2008 | thin shells vs thick parts; limb/part splits | S | candidate | VERIFIED-REPO | [paper](https://doc.cgal.org/latest/Surface_mesh_segmentation/) | code: CGAL (GPL) |
| P23 | Generalised cylinders from cross-section clusters / mean curvature skeleton (Tagliasacchi et al.) | 2012 | limbs, pipes, handles, ropes (sweeps) | M | candidate | VERIFIED-REPO | [paper](https://github.com/taiya/starlab-mcfskel) | code: starlab-mcfskel |

## Relation regularisation (`relations`, ids RG..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| RG1 | GlobFit: global relations between primitives (Li et al.) | 2011 | generated hard-surface with near-relations | M | planned | VERIFIED-REPO |  | survey rank: first-10 #7, top-8 #4; paper: S1 prior-art notes P3 (TOG 30(4), SIGGRAPH 2011); code: Google Code archive (see S1 doc) |
| RG2 | RAPter regular arrangements of planes (Monszpart et al.) | 2015 | planar hard-surface (boards, crates, buildings) | M (port) | planned | VERIFIED | [paper](https://geometry.cs.ucl.ac.uk/projects/2015/regular-arrangements-of-planes/) [code](https://github.com/amonszpart/RAPter) | survey rank: first-10 #7, top-8 #4 |
| RG3 | Joint fitting with inferred constraints / beautification (Langbein et al.; LIRMM orientation beautification) | 2004 | CAD reverse engineering | M | candidate | SNIPPET | [paper](https://orca.cardiff.ac.uk/1848/1/ApproximateGeometricRegularities.pdf) |  |
| RG4 | Partial and approximate symmetry detection (Mitra, Guibas, Pauly) | 2006 | mirror/rotational symmetric props | M | candidate | VERIFIED-REPO |  | partial: CLI `mirror-asym` (crates/fymesher-cli/src/main.rs:283) measures asymmetry at a given plane; no symmetry detection; paper: S1 prior-art notes S1 (TOG 25(3):560-568, SIGGRAPH 2006); code: none found |
| RG5 | Robust symmetry detection via Riemannian Langevin dynamics (Je et al.) | 2024 | noisy generated meshes | M | candidate | VERIFIED | [paper](https://arxiv.org/abs/2410.02786) | code: not checked |
| RG6 | Structural regularity / repeated instances (Pauly et al. 2008; Mitra et al. STAR 2013) | 2008 | slats, bolts, planks, rails (patterns) | M | planned | FROM MEMORY | [paper](https://diglib.eg.org/items/b1ec6055-8632-488b-8326-a7f5828144f4/full) | survey rank: top-8 #7 |
| RG7 | Constraint-aware learning of coaxial/parallel labels (CstNet) | 2024 | CAD-like parts | ref | candidate | VERIFIED | [paper](https://arxiv.org/abs/2411.07747) | code: not checked |
| RG8 | MDL / significance snap rule (own; from S1b MDL objective) | 2026 | all relation snaps | S | planned | VERIFIED-REPO |  | survey rank: first-10 #7, top-8 #4; paper: S1b structure spike notes v02 (unmerged research branch, not in this repo) |

## Templates (`template`, ids T..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| T01 | Box / bevelled box template mesh | 2026 | planar hard-surface part (plank, crate side) | S | planned | VERIFIED-REPO |  | partial: crates/fymesher-core/src/primitives.rs:8 cube() (12-tri test mesh; no bevel, no fitted parameters); survey rank: first-10 #8, top-8 #4; paper: router design notes ROUTER_v01 (not in this repo) |
| T02 | Cylinder / cone / frustum template with chordal segment count | 2026 | round parts (barrel, can, pipe, wheel) | S | planned | FROM MEMORY |  | survey rank: first-10 #10; paper: (textbook: sagitta s = r(1-cos(pi/n))) |
| T03 | Lathe (surface of revolution) template from fitted profile | 2026 | barrels, bottles, vases, lamp shades | M | planned | FROM MEMORY |  | survey rank: first-10 #10, top-8 #5 |
| T04 | Extrusion / sweep template (polygon profile x depth, with caps) | 2026 | extruded hard-surface parts (P05) | M | planned | FROM MEMORY |  | survey rank: first-10 #8, top-8 #4 |
| T05 | Sphere / torus / capsule templates | 2026 | round knobs, handles, rings | S | candidate | FROM MEMORY |  |  |
| T06 | Quad templates per primitive (cylinder caps: polar fan vs quad-grid cap) | 2026 | characters/deformables needing quads | M | candidate | FROM MEMORY |  | partial: crates/fymesher-core/src/quad/caps.rs:86 layout_caps() re-lays planar caps of an extracted quad mesh; no per-primitive quad templates |

## Stitching (`stitch`, ids J..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| J01 | Shared boundary discretisation: mesh the seam curve once, both sides conform (B-rep meshing practice; router design notes) | 2026 | every template/remainder seam | M | planned | FROM MEMORY |  | survey rank: first-10 #9; paper: router design notes ROUTER_v01, 'seams' (not in this repo) |
| J02 | Stitch in solid space: remainder = input solid minus template solids, then exact boolean union (manifold library) | 2026 | hybrid template + voxel remainder | M | planned | VERIFIED | [paper](https://github.com/elalish/manifold) [code](https://github.com/elalish/manifold) | survey rank: first-10 #9 |
| J03 | Zipper with T-junction edge splits (Schmidt & Brochu, Adaptive Mesh Booleans) | 2016 | repair of near-matching seams | S | planned | VERIFIED | [paper](https://arxiv.org/abs/1605.01760) | survey rank: first-10 #9 |
| J04 | Seamless stitching using curve approximation (Gobeawan, Xu, Turner) | 2007 | seams between independently meshed patches | M | candidate | SNIPPET | [paper](https://diglib.eg.org/handle/10.2312/LocalChapterEvents.TPCG.TPCG07.165-172) |  |
| J05 | Constrained Delaunay band retriangulation in a local parametrisation | 1996 | closing the gap strip between two patches; template caps | M | candidate | FROM MEMORY | [paper](https://www.cs.cmu.edu/~quake/triangle.html) | code: Triangle (non-free licence) / spade crate (FROM MEMORY: MIT/Apache) |
| J06 | Advancing front from boundary loops (Schreiner et al. 2006; patent US 12,367,645) | 2006 | remeshing a remainder region with fixed boundary | M | candidate | SNIPPET | [paper](https://www.sci.utah.edu/~csilva/papers/eg2006.pdf) |  |
| J07 | Boundary-locked isotropic remesh of the remainder (Botsch & Kobbelt with fixed boundary) | 2004 | remainder region adjacent to a template | S | candidate | VERIFIED-REPO | [paper](../docs/PAPERS.md) [code](../crates/fymesher-core/src/remesh/isotropic.rs) | partial: crates/fymesher-core/src/remesh/isotropic.rs:505 remesh_isotropic() never flips boundary/feature edges, but their vertices slide and collapse along them; no hard-locked boundary; paper: docs/PAPERS.md row 1 |
| J08 | MeshFIM: learned fill-in-the-middle with exact boundary attachment (Yang et al.) | 2026 | learned stitch/repair of low-poly regions | bench arm | candidate | VERIFIED | [paper](https://arxiv.org/abs/2605.08744) | code: not checked |

## Quads and fields (`quad`, ids Q..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| Q01 | Instant Meshes position field (Jakob et al.) | 2015 | organic quads at mid/high counts | have | implemented | VERIFIED-REPO | [paper](https://rgl.epfl.ch/publications/Jakob2015Instant) [code](https://github.com/wjakob/instant-meshes) `fymesher-core::quad::posfield` | implemented: crates/fymesher-core/src/quad/posfield.rs:431 position_field() (Instant Meshes extrinsic position field on a vertex hierarchy; route A) |
| Q02 | QuadriFlow min-cost-flow integer offsets (Huang et al.) | 2018 | organic quads | have | implemented | VERIFIED-REPO | [paper](https://github.com/hjwdzh/QuadriFlow) [code](https://github.com/hjwdzh/QuadriFlow) `fymesher-core::quad::offsets` | implemented: crates/fymesher-core/src/quad/offsets.rs:104 build(), offsets.rs:202 repair() - integer offsets repaired by min-cost flow (successive shortest paths) |
| Q03 | QuadWild + Bi-MDF quantisation (Pietroni et al. 2021; Heistermann et al. 2023) | 2023 | hard-surface quads following features | have | implemented | VERIFIED | [paper](https://cgg.unibe.ch/publication/011282/) [code](https://github.com/cgg-bern/quadwild-bimdf) `fymesher-quadwild` | implemented (route B, CLI default feature route-b; GPL-3.0 crate; --no-default-features for the permissive build): crates/fymesher-quadwild/src/lib.rs:4 pipeline, crates/fymesher-quadwild/src/bimdf.rs:2 Bi-MDF quantisation |
| Q04 | Quad mesh quantisation without a T-mesh (Coudert-Osmont et al.) | 2024 | feature-rich quad remeshing | L | candidate | SNIPPET | [paper](https://diglib.eg.org/handle/10.1111/cgf14928) | code: not checked |
| Q05 | Blossom-Quad tri-to-quad perfect matching (Remacle et al.) | 2012 | quad-dominant conversion of a good tri LOD | M | candidate | SNIPPET | [paper](https://orbi.uliege.be/handle/2268/113152) | code: gmsh (GPL) |
| Q06 | Knoppel globally optimal direction fields | 2013 | all quad routes | have | implemented | VERIFIED-REPO | [paper](../docs/PAPERS.md) [code](../crates/fymesher-core/src/field.rs) `fymesher-core::field` | implemented: crates/fymesher-core/src/field.rs:539 solve(), field.rs:1051 cross_field() - Knoppel 2013 connection energy (field.rs:7); paper: docs/PAPERS.md row 10 |
| Q07 | CrossGen feed-forward cross fields (Dong et al.) | 2025 | noisy/open surfaces needing a field | S (arm) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2506.07020) [code](https://github.com/QiujieDong/CrossGen) |  |
| Q08 | TopGen structural layouts + cross fields (Chen et al.) | 2026 | quad layout for hard-surface; owner idea (2) learned | ref | candidate | VERIFIED | [paper](https://arxiv.org/abs/2603.10606) | code: not found |
| Q09 | CrossLift: cross fields from 2D image priors (Decatur et al.) | 2026 | semantic edge flow (characters, ornaments) | M | candidate | VERIFIED | [paper](https://arxiv.org/abs/2605.26062) [code](https://crosslift.github.io/) | code: (code not checked) |
| Q10 | SQuadGen simple quad layouts via chart distance fields | 2026 | coarse quad layouts | ref | candidate | VERIFIED | [paper](https://arxiv.org/abs/2604.27329) | code: not checked |

## Learned generators (bench arms) (`learned-gen`, ids G..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| G01 | LATO.2 factorized vertex + topology flow (Long et al.) | 2026 | LOD0 artist topology, organic/character, 200-5000 verts | S (bench arm on GPU box) | planned | VERIFIED | [paper](https://arxiv.org/abs/2607.10623) [code](https://github.com/LoHhhha/LATO.2) | survey rank: top-8 #6; code: (weights HF 0x4c48/LATO.2) |
| G02 | DeepMesh (Zhao et al.) | 2025 | LOD0 artist topology | S (arm) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2503.15265) [code](https://github.com/zhaorw02/DeepMesh) |  |
| G03 | TreeMeshGPT (Lionar et al.) | 2025 | LOD0 <= 5.5 k tris | S (arm) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2503.11629) [code](https://github.com/sail-sg/TreeMeshGPT) |  |
| G04 | Mesh Silksong (Song et al.) | 2025 | LOD0 artist topology | S (arm) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2507.02477) [code](https://github.com/gaochao-s/Mesh-Silksong) |  |
| G05 | MeshRipple frontier BFS generation (Lin et al.) | 2025 | LOD0 | S (arm, local) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2512.07514) [code](https://github.com/MayMhappy/MeshRipple) |  |
| G06 | MeshMosaic patch-wise generation >100 k tris (Xu et al.) | 2025 | high-count artist meshes | ref | candidate | VERIFIED | [paper](https://arxiv.org/abs/2509.19995) [code](https://github.com/xrvitd/MeshMosaic) |  |
| G07 | QuadGPT native quad AR (Liu et al.) / QuadLink / Q-MAGIC / Mesh-Pro / SATO | 2026 | character/deformable quads | ref | candidate | VERIFIED | [paper](https://arxiv.org/abs/2509.21420) | code: QuadLink: github.com/Graphic-Kiliani/QuadLink (no licence); others none found |
| G08 | MeshAnything V2 / BPT / Meshtron / EdgeRunner / Nautilus / FastMesh / iFlame / MeshXL / MeshWeaver | 2025 | LOD0 | ref | candidate | VERIFIED | [paper](https://arxiv.org/abs/2412.09548) | code: see survey table A |
| G09 | Hunyuan3D-Studio PolyGen (hosted) | 2025 | LOD0 | ref | candidate | VERIFIED | [paper](https://arxiv.org/abs/2509.12815) | code: hosted only; no weights found |

## UV and bake (`uv-bake`, ids U..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| U01 | xatlas chart + pack | 2018 | every baked LOD | S (FFI) | candidate | VERIFIED-REPO | [paper](https://github.com/jpcy/xatlas) [code](https://github.com/jpcy/xatlas) |  |
| U02 | PartUV part-based UV unwrapping (Wang et al.) | 2025 | AI-generated meshes | S (arm) | candidate | VERIFIED | [paper](https://arxiv.org/abs/2511.16659) [code](https://github.com/EricWang12/PartUV) |  |
| U03 | Boundary First Flattening (Sawhney & Crane) | 2018 | template patches -> exact UV islands | M | candidate | VERIFIED-REPO | [paper](../docs/PAPERS.md) [code](https://github.com/GeometryCollective/boundary-first-flattening) | paper: docs/PAPERS.md row 23 |
| U04 | Ray-cast normal/colour bake proxy (own; AssetGen-style angular error) | 2026 | evaluation of every arm (no baker in repo) | M | planned | VERIFIED | [paper](https://arxiv.org/abs/2605.26137) | survey rank: first-10 #1 |

## Evaluation (`eval`, ids U..)

| id | name | year | problem class | cost | status | ver | links | notes |
|---|---|---|---|---|---|---|---|---|
| U05 | Silhouette IoU from N views on coverage masks (game S1, render-free) | 2026 | every class (fidelity truth) | S | planned | VERIFIED-REPO | [paper](../docs/research/SOURCES_GAME_PROPS_v01.md) | not implemented: crates/fymesher-core/src/metrics.rs has quality (metrics.rs:25) and two-way distance (metrics.rs:108), no silhouette IoU; survey rank: first-10 #1; paper: docs/research/SOURCES_GAME_PROPS_v01.md section 5 |
| U06 | Raking-light normal MAD proxy (normal deviation, visible-area weighted) | 2026 | hard-surface sharpness | S | planned | VERIFIED-REPO | [paper](../docs/research/SOURCES_GAME_PROPS_v01.md) | not implemented: metrics.rs has no normal/raking proxy; survey rank: first-10 #1; paper: docs/research/SOURCES_GAME_PROPS_v01.md section 5 |
| U07 | Scaled Jacobian + irregular-vertex % + loop simplicity (quad metrics) | 2018 | quad outputs | S | candidate | VERIFIED | [paper](https://arxiv.org/abs/2506.07020) |  |
| U08 | Degrader: synthetic clean design -> generator-like artefacts (own, addendum 3b) | 2026 | benchmark truth for generated class | M | planned | VERIFIED-REPO |  | partial: scripts/perf/double_shell_ico.py generates one artefact class (analytic double shell); no degrader; survey rank: first-10 #1; paper: router design notes ROUTER_v01 (not in this repo) |
