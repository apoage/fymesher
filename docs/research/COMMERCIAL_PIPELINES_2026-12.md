# What commercial retopology / LOD tools actually do (FYM-R2b, 2026-12-06)

Research question: do commercial retopology tools rely on proprietary algorithms or on careful pipeline tuning?
This document collects what each vendor
DOCUMENTS (settings pages, patents, talks, papers, open source) and, for Unreal, what the engine source shows. It is the
evidence base for [`docs/SPINE.md`](../SPINE.md).

**Confidence tags.** **documented** = the vendor's or author's own page / patent / paper / source states it (URL given,
fetched 2026-12-06). **source-read** = read in the Unreal Engine 5.8.4 source tree (paths relative to `Engine/`; read
only, described in our own words, no engine code copied). **inferred** = our reading of documented facts, or a
secondary source (trade press, search snippet). **[unverified]** = model knowledge, not checked. Sources are numbered
[C1]..[C47] at the end; Unreal file references are given inline. Pages that blocked the fetch are listed at the end.

## 1. The answer, in one paragraph

**There is no secret algorithm; there is a meticulous pipeline.** Every triangle-LOD tool whose method can be read is
edge-collapse simplification from the 1997-2000 literature (Garland-Heckbert quadrics, Hoppe's attribute quadrics,
Lindstrom-Turk volume terms): meshoptimizer cites exactly these papers in its source [C1], Godot uses meshoptimizer [C3],
Unreal's reducer is a Hoppe attribute quadric with a volume constraint (source-read, §2), Simplygon's patent is edge
collapse with a projection-based error bound [C9], Unity documents "clustering and edge collapse" [C5]. What separates
them is the pipeline around that core: error targets in screen pixels instead of triangle counts (Simplygon, Godot,
Unreal, Nanite), hidden-geometry removal by visibility rays (Simplygon, InstaLOD, Unreal's mesh approximation), seams /
borders / hard edges classified and penalised or locked (meshoptimizer, Simplygon importance weights, Unreal edge
quadrics), flip and degree guards, fallbacks when a target cannot be reached, and for far LODs a different method
altogether: a voxel / distance-field proxy (Unreal ProxyLOD: OpenVDB SDF + gap closing + isosurface, source-read; Unreal
mesh approximation: winding-number solidify, documented and source-read; Simplygon remeshing: documented behaviour,
method not disclosed), new UVs (UVAtlas / xatlas) and a material bake. The quad remeshers are the same story one level
up: the only vendor that describes its method (Houdini) describes the published cross-field -> seams -> integer-grid
parametrisation -> grid-line extraction pipeline of Mixed-Integer Quadrangulation [C17][C26]; ZBrush ZRemesher and Exoside
Quad Remesher (same author [C19]) are unpublished, so their edge is unknown, and we can only infer it is robustness and
tuning. Learned generators are a different family with documented limits (800-64k faces, §5).
For fymesher, the evidence supports implementing published methods as modules and measuring the effects of
defaults, guards and the choice of method per class. One caveat the evidence adds: some vendor
settings are cosmetic. Unreal's static-mesh reducer ignores 12 of its own settings (§2.1), so "a setting exists" is
not proof "a stage exists".

## 2. Unreal Engine 5.8.4 (source-read unless marked)

### 2.1 Static-mesh LOD reduction (`QuadricMeshReduction`)
- **Module.** The default static-mesh reducer is `QuadricMeshReduction` (`r.MeshReductionModule`;
  `Source/Runtime/Engine/Private/MeshSimplificationSettings.cpp:15-16`, `Config/BaseEngine.ini:3678-3679`), code in
  `Source/Developer/MeshSimplifier/Private/QuadricMeshReduction.cpp` (version string `QuadricMeshReduction_V2.1`).
  Epic's public docs call it "quadratic mesh simplification" that collapses the least-visible edge until the triangle
  target [C11] (documented).
- **Settings actually used.** `FMeshReductionSettings` (`Source/Runtime/Engine/Public/MeshReductionSettings.h:34-120`);
  `ReduceMeshDescription` (`QuadricMeshReduction.cpp:94-490`) reads only `WeldingThreshold`,
  `TerminationCriterion`, `PercentTriangles`, `PercentVertices`, `MaxNumOfTriangles`, `MaxNumOfVerts`. It never reads
  `MaxDeviation`, `PixelError`, `HardAngleThreshold`, the Silhouette / Texture / Shading importances,
  `bRecalculateNormals`, `bKeepSymmetry`, `bVisibilityAided`, `bCullOccluded`, `VisibilityAggressiveness`,
  `VertexColorImportance`; `bCullOccluded` / `bVisibilityAided` are used nowhere in the tree (inferred: leftovers of the
  former third-party Simplygon integration). `PixelError` is used only for screen sizes (below).
- **Pipeline.** (1) Weld only if `WeldingThreshold > 0` (default 0). (2) One "wedge" vertex per corner (position,
  tangent frame, colour, 8 UV sets); corners merged only when all attributes are equal, so UV seams and hard edges stay
  split; degenerate triangles dropped; NaN tangents zeroed. (3) Target = ceil(tris x `PercentTriangles`) with a floor
  of **64 triangles** and 4 vertices. (4) Fixed attribute weights: normal **16**, tangents 0.1, colour 0.1, each UV
  channel 0.5 / max(1, UV range). (5) Simplifier settings: edge weight 512, degree penalty 100, inversion penalty 1e6.
  (6) Reported deviation = sqrt(max quadric error) / 8 (an empirical scale). Lines 109-355.
- **Simplifier core (`FMeshSimplifier`, shared with Nanite).** `MeshSimplify.{h,cpp}`, `Quadric.{h,cpp}` (licence
  header "Nine Realms, Inc 2009"). Hoppe 1999 attribute quadric per triangle (`Quadric.h:8-9` cites Hoppe 1999 and 2000),
  area-weighted, plus a volume-preservation constraint (`WEIGHT_BY_AREA`, `VOLUME_CONSTRAINT`, `Quadric.h:17-18`).
  Attribute seams are separate wedges with separate quadrics (not averaged). Open boundaries, material borders and UV
  seams get an edge quadric (distance to the edge line x edge weight x length; half weight on a seam because both sides
  add one): **penalised, not locked** (`MeshSimplify.cpp:117-181`). Position solve: volume-constrained optimum, else
  unconstrained, else best point on the edge, else midpoint; rejected if any neighbour flips or the point leaves 2x the
  local bounding box (`:387, 398-460, 779-810`). Pairs are keyed by POSITION, so all wedges at a point collapse together.
  If the target is not reached, triangles are removed arbitrarily (`:1085-1115`). No normal-cone limit and no link
  condition beyond duplicate-triangle removal.
- **LOD chain defaults.** `Config/BaseEngine.ini:2683-2690` LOD groups: LevelArchitecture / SmallProp / LargeProp / Deco
  4 LODs at 50 % per step (PixelError 12 / 10 / 10 / 10), HighDetail 6 LODs at 50 % (PixelError 6), Vista / Foliage 1 LOD.
  LOD n = LOD(n-1) x the percentage (`StaticMesh.cpp:3229-3258`), so 100 / 50 / 25 / 12.5 %. Our own pack census found
  exactly these fractions (0.5, 0.25, 0.125, 0.0625, 0.03125) on engine-generated chains (FYM-B0d hand-back Q4). In the editor export 411 of 437 generated chains halve exactly; 26 use per-asset percentages (0.4, 0.6, 0.3, ...) (FYM-B0e), so 50 % is the default, not a rule.
- **LOD switch.** `bAutoComputeLODScreenSize` default true; LOD0 screen size 2.0; LOD i gets the screen size of the bounds
  sphere seen from distance `MaxDeviation x 960 / PixelError` (1080p, 90 deg FOV), or 0.75^i when there is no deviation
  (`StaticMesh.cpp:305-316, 3064-3159`). This is the one place a pixel error enters, and it sets WHEN a LOD shows, not
  HOW it is reduced.
- **Skeletal meshes.** Own quadric simplifier in `Plugins/Experimental/SkeletalReduction` on the posed mesh, weights
  normal 16, tangent / bitangent 0.1, UV 0.5, bone 0.25, colour 0.1; importance table commented out.

### 2.2 Nanite (`Source/Developer/NaniteBuilder`)
- Leaf clusters of 124-128 triangles by **METIS** k-way partitioning of the triangle graph (`ClusterDAG.cpp:116-176`,
  `GraphPartitioner.cpp:47-56`); groups of 8-32 clusters (METIS again); each DAG level merges a group, simplifies to about
  half (`GetMaxParents`), and re-splits. **Group borders are hard-locked** (`Cluster.cpp:1023-1040`), which makes the
  DAG crack-free; UV mirroring is forced into a seam. Same `FMeshSimplifier` with weights normal 1, tangent 0.0625, UV
  1 / (128 x mean UV size). Error is propagated monotonically (parent error = max(children, own)).
- Runtime: a cluster is drawn when its projected error is below `r.Nanite.MaxPixelsPerEdge` = **1 pixel**
  (`NaniteShared.cpp:195-203`, `NaniteCullRaster.cpp:133-137`; shader read partially).
- Fallback (non-Nanite) mesh: `FallbackTarget` Auto = relative error 1.0 = 1 % of an area-based size
  (`NaniteBuilder.cpp:36-42, 779-787`), made by cutting the DAG and simplifying again (`:395-470`), floor 64 triangles.
  Epic's overview confirms the cluster hierarchy and the Fallback Relative Error setting [C12] (documented).
- Our census of 169 Nanite meshes in the reference packs: fallback / source triangle ratio median 0.63, fallback
  Hausdorff / diagonal median 0.0027 (FYM-B0e hand-back, "Census").

### 2.3 ProxyLOD plugin (HLOD proxies; `Plugins/Editor/ProxyLODPlugin`, off by default, Win64 only)
- **Voxel proxy, confirmed in source.** OpenVDB narrow-band SDF of the input (half band 2 voxels); voxel size = major
  axis / clamp(ScreenSize, 50, 900) x 1.95 / 3, i.e. about 0.65 % of the major axis at the default **ScreenSize 300 px**
  (`ProxyLODPlugin.cpp:447-475, 756`).
- Gap filling = morphological **close** (dilate then erode) with radius 0.5 x `MergeDistance`, in steps of <= 1.5 voxels,
  max 7 steps (`ProxyLODMeshSDFConversions.cpp:56+`). Optional CSG clip.
- Isosurface: OpenVDB `volumeToMesh` (iso 0.5 voxel, adaptivity 0.01); vertices projected back onto the source so
  single-sided input does not thicken (`:748-827`).
- Simplification: its own quadric simplifier in 31 then 7 parallel slabs with **locked slab seams**, then a global pass;
  stop at `MaxFeatureCost = (diag / ScreenSize)^3 x 170` ("magic number" in the code) (`ProxyLODParallelSimplifier.cpp:60-108`).
- Normals: angle-weighted; optional hard-angle split at 130 deg (off by default).
- UVs: **UVAtlas** isochart, `MaxStretch` 0.125, unlimited charts, gutter 4 (`ProxyLODMeshParameterization.cpp:112-296`).
- **Bake:** flatten source materials; per texel cast two rays (forward / backward along the interpolated normal) into a
  kDOP tree of the source, max length 6 voxels; **16x supersampling** with luma-preserving downsample; per-vertex tangent
  space, **not MikkTSpace** (`ProxyLODMaterialTransferUtilities.cpp:146-375`, `ProxyLODPlugin.cpp:981-1090`).
- Public docs describe the same settings (screen size in pixels, sampling distance, gap filling, hard-edge angle, new
  textures) without the word "voxel" [C13][C14] (documented).

### 2.4 Mesh approximation ("Approximate" merge, World Partition HLOD)
- Documented by Epic: "Approximation Accuracy" sets "(for example) voxel resolution"; targets by tolerance, triangle
  count or triangles per m^2; winding-threshold hole filling; "Visibility Based Filtering" removes hidden geometry; UVs by
  UVAtlas / XAtlas / PatchBuilder; materials baked by render capture [C15] (documented). This is the clearest vendor
  statement of the whole proxy pipeline.
- Source (`Plugins/Experimental/MeshModelingToolsetExp/.../ApproximateActorsImpl.cpp:408-880`; defaults in
  `Source/Runtime/Engine/Public/MeshMerge/MeshApproximationSettings.h:60-260`): auto-thicken thin parts to 1.5 x accuracy,
  drop tiny parts (< 0.05 x) -> **fast winding number** solidify on a grid of 2 x accuracy (iso 0.5) -> morphological close
  at `GapDistance` 0.1 m -> volume-preserving quadric simplification with `bAllowSeamCollapse = false` down to a
  predicted point-to-surface tolerance of 0.1 m -> **hidden-face removal** (`TRemoveOccludedTriangles`: rays along
  +-X/Y/Z plus 50 random directions from vertices, centroids and 50 extra samples per triangle; a triangle goes only if
  every sample is blocked in every direction; optional ground occluder; 1-ring grow / 2-ring shrink of the selection;
  note: AFTER simplification) -> hard normals at 60 deg -> **xatlas** UVs (default; UVAtlas / PatchBuilder optional; box
  projection on failure) -> **bake from 22 render captures** (FOV 30 deg, 2048 px; base colour, world normal, emissive,
  roughness / metallic / specular) with a visibility ray and marching infill (`SceneCapturePhotoSet.cpp:801-870`).

### 2.5 UV and bake utilities
- `FLayoutUV` (lightmap UVs; `Source/Runtime/MeshUtilitiesCommon/Private/LayoutUV.cpp`) does **not** cut seams: it takes
  the charts of an existing UV channel, scales them to world size and packs them (scale search + 2D allocator, several
  orientations).
- `FMeshMapBaker` (`Plugins/Runtime/GeometryProcessing/.../Sampling/`): projection distance 3.0; correspondence = ray
  inward from point + thickness x normal, then forward, then backward, then nearest point (`MeshBakerCommon.cpp:22-95`):
  an offset-along-normal "cage", no separate cage mesh. Gutter 4 texels, BSpline filter, 1 sample per pixel default;
  AO 32 cosine rays, 15 deg bias.

## 3. Triangle LOD tools outside Unreal

| tool | what is documented | tag |
|---|---|---|
| **meshoptimizer** (zeux, MIT) | `simplifier.cpp` header cites Garland-Heckbert 1997, Garland 1999, Lindstrom 2000, Hoppe 1999, Hoppe-Marschner 2000; quadric edge collapse with a flip check (`hasTriangleFlips`); vertex kinds Manifold / Border / Seam / Complex / Locked with a collapse table [C1]. README: relative error target in [0..1] of the extents, `LockBorder`, `Permissive` with seam protection, `Prune` (drop small components), `Regularize`, `simplifyWithAttributes` (weighted attribute error), `simplifySloppy` = grid vertex clustering with per-cell quadrics (Lindstrom-style; "doesn't follow the topology"), `clusterlod.h` for Nanite-like continuous LOD, experimental voxel remesh [C2]. | documented |
| **Godot 4** | "The meshoptimizer library is used for LOD mesh generation behind the scenes"; LODs made on import; switch at "Threshold Pixels", default 1 px, "perceptually lossless" [C3]. | documented |
| **Unity 6.2+ Mesh LOD** | Generator "determines the edges to collapse"; each LOD about half the indices; "doesn't add any new vertices" (shared vertex buffer); needs >= 256 triangles; warns on high curvature and many pieces [C4]. Staff: "clustering and edge collapse", "does not build on external technologies" [C5]. Quadrics not named. | documented; quadric = inferred only |
| **Unity AutoLOD** (experimental) | Default simplifier = UnityMeshSimplifier, a C# port of Fast Quadric Mesh Simplification with PreserveBorders / Seams / Foldovers; Simplygon / InstaLOD pluggable; SceneLOD = hierarchical LOD [C6][C7]. | documented |
| **Simplygon** (Microsoft, ex Donya Labs) | Reducer described as collapses ("collapses performed by the triangle reducer"); targets TriangleCount / TriangleRatio / **MaxDeviation** / **OnScreenSize** with any / all stop; importance weights Geometry, Material borders, Texture (UV borders + stretch), Shading (hard normals), VertexColor, Skinning, EdgeSet, Group; LockGeometricBorder, KeepSymmetry, Inward / OutwardMove [C8]. Patent US8860723 (priority 2009, granted 2014): edge collapses with removed vertices projected onto the reduced mesh to bound distance and volume; quadrics only an optional edge ranking [C9]. deviation = bounding-sphere diameter / on-screen size [C10]. **Visibility**: cameras (perspective, ortho, omni, geometry), weights the reduction AND the UV space by visibility, can cull invisible triangles [C16]. **Remeshing**: "lightweight proxy geometry", "always generates two-manifold outputs", hole filling, cavity removal, pixel-size driven, gaps under a pixel filled [C18][C20]. **Aggregation**: one object, one material, re-packed atlas, volumetric interior culling [C21]. Voxel / isosurface method: NOT documented. | documented (method of remesher [unverified]) |
| **InstaLOD** (now Abstract) | Vendor docs site renders empty to the fetcher (blocked). Verified elsewhere: Occlusion Cull removes "hidden interior geometry" with Resolution and Adjacency Depth [C22]; Quad Remesh with feature alignment and sharp-feature / boundary preservation, run after Optimize on million-poly input [C23] (trade press); integrators expose percentage / face count + Bake Texture [C24]. Algorithm unpublished. | documented (partial) / inferred |

## 4. Quad remeshers

| tool | what is documented | tag |
|---|---|---|
| **Houdini Quad Remesh SOP** (H21) | Builds a "direction field" (edge flow), singularities where 3 or 5 quads meet, "creates seams between the singularity points", "computes a UV parameterization ... extracts a quadrilateral mesh by tracing integer grid lines"; Uniform / Rectangular solvers; alignment = weighted curvature + boundary + guides; symmetry planes [C17]. No paper cited. | documented; that it is the MIQ family [C26] = inferred (matches step by step) |
| **ZBrush ZRemesher** | Help page lists controls (target polygon count, retry, ...) and no method [C25]. | documented that nothing is disclosed |
| **Exoside Quad Remesher** | About page by "Maxime": joined Pixologic in 2006 and created "an automatic remesher which is now integrated in ZBrush", then founded Exoside [C19]: **same author as ZRemesher**. Product pages: "automatic quad remeshing" only [C27]. Surname "Rouca" from trade press only. | documented (authorship); algorithm unpublished |
| **Maya Retopologize** | Target face count or edge deviation; Topology Regularity (controls singularities), Face Uniformity (curvature-adaptive vs uniform), Anisotropy, Preserve Hard Edges [C28]. No origin stated; "reportedly based on ..." NOT confirmed. | documented controls; method unknown |
| **3DCoat AUTOPO** | "no longer crease based", curvature as the main crease cue, hard-surface mode, auto / painted density, flow guides, symmetry; **Instant Meshes** offered as an alternative engine [C29]. | documented |
| **Modo auto retopology** | Names no algorithm (curvature metric, crease angle) [C30]. "Uses Instant Meshes since 10.2": search snippet only. | documented / [unverified] |
| **Blender QuadriFlow remesh** | Blender manual blocked (403); snippet says it "uses the Quadriflow algorithm". QuadriFlow (Huang et al., SGP 2018): builds on Instant Meshes, adds global min-cost flow + local SAT, about 4x fewer singularities, < 10 s per model [C31]. | paper documented; Blender link = search snippet |
| Reference methods | Instant Meshes (Jakob et al. 2015: local smoothing of orientation + position fields, linear scaling) [C32]; Mixed-Integer Quadrangulation (Bommes et al. 2009: smooth cross field, cut, seamless parametrisation, greedy integer rounding) [C26]; QuadWild (Pietroni et al. 2021: feature-aligned field -> patch layout -> quad tessellation; < 0.5 % failures on Thingi10K) [C33]. | documented |

Verdict for the quad family: the lead's claim holds for Houdini (documented) and Blender / 3DCoat (via Instant Meshes /
QuadriFlow); ZRemesher, Quad Remesher, Maya and InstaLOD Quad Remesh are unpublished, so "their edge is robustness and
tuning" is **inferred**, not documented. Houdini is NOT documented as Instant Meshes / QuadriFlow-based; its description
is the MIQ pipeline.

## 5. Learned mesh generators and the generators' "smart retopology"

| model | face count (verified) | source |
|---|---|---|
| MeshGPT (2023) | training meshes "fewer than 800 faces post-decimation" | [C34] |
| MeshAnything (2024) | filters out meshes > 800 faces | [C35] |
| MeshAnything V2 (2024) | "up to 1600 faces" | [C36] |
| BPT (Tencent, CVPR 2025) | "meshes exceeding 8k faces" | [C37] |
| Meshtron (NVIDIA 2024) | "up to 64K faces at 1024-level coordinate resolution" | [C38] |
| Hunyuan3D Studio PolyGen (2025) | learned autoregressive retopology on BPT tokens that "abandons traditional graphics-based retopology methods"; trained on ~4k-face slices; UV = learned seams (SeamGPT) then classic geodesic paths + Blender "Minimum Stretch" unwrap | [C39] |
| Tripo retopology API | v2.0 "Smart low-poly retopology", 500-20k tris / 500-10k quads; v1.0 "Basic decimation"; method not stated | [C40] |
| Meshy, Rodin Gen-2 | remesh 100-300k polys (Meshy), quad mode 4k-50k (Rodin, third-party docs); methods not stated | [C41][C42] |

Verdict: the face-count limits are confirmed. "Wrapped with classic methods" is **refuted as a documented claim**: the
one vendor that documents its pipeline (Tencent) documents a LEARNED retopology plus a classic unwrap; Tripo / Meshy /
Rodin disclose nothing (Tripo's "Basic decimation" reads as classic, inferred).

## 6. What studios ship

- Turn 10 (Forza Motorsport 7): goal "90+%" of track-object LODs auto-generated with per-category Simplygon templates;
  the 9 farthest of 24 cars are Simplygon proxy LODs; earlier titles mixed manual LODs with one-off Simplygon use [C43].
- Microsoft (2025): vehicles = triangle reducer with vertex weights + ShadingImportance, distant vehicles = remeshed
  proxy "with a new simple baked material" [C44]; characters = reduction + painted vertex weights + bone reduction +
  material merge, LOD0 authored [C45].
- EA Frostbite, GDC 2020: "Bioware historically spent days per model hand-authoring their character LODs", replaced by an in-house quad-aware
  LOD tool; popular LOD tools "ignore topology" [C46].
- Epic, Valley of the Ancient: Megascans are about 90 % of the environment and "None of these assets use traditional
  LODs" (Nanite) [C47].
- Insomniac, Spider-Man 2 (GDC 2024): automated distant-city LODs by mesh analysis beyond middleware: search snippet
  only (page 403), inferred.
- "Studios hand-retopologise hero assets": **no fetched source says it explicitly** [unverified]; the evidence supports
  "hero LOD0 is authored, hero LODs and all prop / environment LODs are increasingly automated".

## 7. Pipeline stage x tool

d = documented, s = source-read, i = inferred, - = none documented / none in source, ? = vendor docs blocked.

| stage | UE static LOD | UE Nanite | UE ProxyLOD | UE mesh approx. | Simplygon | InstaLOD | meshoptimizer / Godot | Unity 6 | Houdini Quad Remesh |
|---|---|---|---|---|---|---|---|---|---|
| cleaning | degenerate drop, NaN tangents (s) | input checks (s) | voxel remesh replaces topology (s) | winding solidify, tiny parts dropped, auto-thicken (s, d) | remesher two-manifold, hole fill, cavity removal (d) | ? | `Prune` small components (d) | - | - |
| welding | only if threshold > 0, default 0 (s) | by position (s) | implicit in SDF (s) | implicit (s) | - | ? | caller's job; seams classified (d) | shared vertex buffer, no new verts (d) | - |
| visibility culling | none; `bCullOccluded` unused (s) | - | CSG clip only (s) | 6 axes + 50 random rays, after simplify (s, d) | cameras; cull + weight reduction and UVs (d) | Occlusion Cull (d) | - | - | - |
| error metric | Hoppe attribute quadric + volume + edge quadrics (s) | same; error -> 1 px per edge (s) | own quadric, stop at (diag/ScreenSize)^3 x 170 (s) | volume-preserving quadric to 0.1 m predicted distance (s) | collapse + projected distance bound (patent, d); MaxDeviation / OnScreenSize (d) | ? | quadric, relative error (d) | edge collapse + clustering (d) | - (remesh) |
| attribute handling | normal 16, UV 0.5/range, per-wedge quadrics (s) | normal 1, UV 1/(128 UV size) (s) | normals only (s) | discarded, regenerated (s) | importance weights (d) | ? | `simplifyWithAttributes` (d) | - | - |
| locked features | seams / borders penalised, not locked (s) | group borders hard-locked; UV mirror = seam (s) | slab seams locked (s) | seam collapse off (s) | LockGeometricBorder, EdgeSet, KeepSymmetry (d) | ? | Border / Seam / Locked kinds, LockBorder (d) | - | guides, symmetry (d) |
| proxy remesh | - | optional voxel levels (s) | OpenVDB SDF + close + isosurface (s) | winding grid + close (s, d) | Remeshing processor, method not disclosed (d) | Remesh / quad remesh (i) | experimental voxel remesh (d) | - | cross field -> param -> grid lines (d) |
| UV generation | keeps source UVs; lightmap = repack existing charts (s) | keeps source UVs (s) | UVAtlas, stretch 0.125 (s) | xatlas default (s, d) | Parameterizer, visibility-weighted UV space (d) | ? | - | - | - |
| baking | - | - | normal-ray transfer, 16x SS, not MikkT (s) | 22 render captures (s, d) | material casting (d) | Bake Texture (d, integrator) | - | - | - |
| LOD selection | screen size from deviation x 960 / PixelError, else 0.75^i (s) | per-cluster DAG cut < 1 px (s, d) | ScreenSize 300 px sets voxel (s) | HLOD distance | OnScreenSize (d) | ? | Godot: 1 px threshold (d) | ~half per LOD (d) | - |

## 8. The lead's claims, checked

| # | claim | verdict | evidence |
|---|---|---|---|
| 1 | Triangle LOD tools are quadric edge collapse (GH97 + Hoppe 99) | **confirmed** for meshoptimizer / Godot (cited in source) and Unreal (source-read); **corrected** for Simplygon (edge collapse + projection-bounded error; quadric optional, not in docs) and Unity 6 (edge collapse + clustering; quadric not stated); InstaLOD **unverifiable** (docs blocked) | §2.1, §3 |
| 2 | ... plus screen-pixel error targets | **confirmed** for Simplygon, Godot, Nanite, Unreal LOD switching; **corrected** for Unreal static reduction: `PixelError` / `MaxDeviation` do not drive the reduction, only the switch distance | §2.1, §3 |
| 3 | ... plus hidden-geometry removal | **confirmed** Simplygon, InstaLOD, Unreal mesh approximation; **refuted** for Unreal static LODs (flags unused) | §2.1, §2.4 |
| 4 | ... plus seam / border / hard-edge protection | **confirmed** (meshoptimizer kinds, Simplygon weights, Unreal edge quadrics: penalised not locked) | §2.1, §3 |
| 5 | ... plus voxel / isosurface proxy + material bake for far LODs | **confirmed** for Unreal ProxyLOD (OpenVDB, source) and mesh approximation (documented + source); Simplygon remeshing documented as proxy + bake, voxel method **not documented** | §2.3, §2.4, §3 |
| 6 | ... plus many guards | **confirmed** (flip checks everywhere; degree penalty, 64-triangle floor, arbitrary-removal fallback in Unreal) | §2.1 |
| 7 | Quad tools are cross field -> global parametrisation -> extraction | **confirmed** for Houdini (documented), Blender (QuadriFlow), 3DCoat (Instant Meshes option); ZRemesher, Quad Remesher, Maya, InstaLOD **unpublished** | §4 |
| 8 | Their edge is robustness / tuning | **inferred** only (no vendor discloses) | §4 |
| 9 | ZRemesher and Quad Remesher same author? | **confirmed** by the author's own page | [C19] |
| 10 | Learned generators: artist flow only at low face counts | **confirmed** limits 800 / 800 / 1600 / > 8k / 64k | §5 |
| 11 | ... and the commercial generators wrap them with classic methods | **refuted as documented** (Tencent documents learned retopo + classic unwrap; others undisclosed) | §5 |
| 12 | Studios hand-retopo heroes, auto-LOD props | **partly confirmed**: props / environments auto (Forza, Valley of the Ancient); hero LOD0 authored, hero LODs increasingly automated (Frostbite); explicit "hand retopo of heroes" **unverified** | §6 |

## 9. What this means for fymesher (feeds docs/SPINE.md)

1. The core methods we need are already in our hands or in the catalogue: QEM (`decimate.rs`, catalogue S01), attribute
   quadrics (S02, meshoptimizer as reference S07), winding-number solidify (H03 / H04), voxel close + isosurface (V01-V04,
   the L4a ladder), visibility rays (`visibility.rs`, H02), xatlas / UVAtlas-class UVs (U01).
2. The measurable "magic" to copy: (a) error targets (distance or pixels) instead of only face counts; (b) visibility as
   a WEIGHT and a UV-space allocator, not only a cull (Simplygon); (c) per-wedge attribute quadrics with seams penalised
   (Unreal) or classified (meshoptimizer); (d) a floor and a fallback for every target; (e) the hidden-face test of
   Unreal's approximation (all directions blocked from all samples) as a conservative cull.
3. Two things NOT to copy blindly: hidden-face removal after simplification (Unreal approximation) wastes budget on
   faces that are later dropped; and a bake from render captures (22 views) misses concave detail that a per-texel ray
   cast reaches.

## Sources (fetched 2026-12-06 unless marked)

- [C1] meshoptimizer `src/simplifier.cpp`, https://raw.githubusercontent.com/zeux/meshoptimizer/master/src/simplifier.cpp
- [C2] meshoptimizer README, https://github.com/zeux/meshoptimizer
- [C3] Godot docs, Mesh level of detail, https://docs.godotengine.org/en/stable/tutorials/3d/mesh_lod.html
- [C4] Unity 6.4 manual, Mesh LOD generator, https://docs.unity3d.com/6000.4/Documentation/Manual/lod/mesh-lod-generator.html
- [C5] Unity discussions, "Mesh LOD 2025" (staff), https://discussions.unity.com/t/mesh-lod-2025/1620503
- [C6] Unity-Technologies AutoLOD, https://github.com/Unity-Technologies/AutoLOD
- [C7] Whinarn UnityMeshSimplifier, https://github.com/Whinarn/UnityMeshSimplifier
- [C8] Simplygon ReductionSettings reference, https://documentation.simplygon.com/api/reference/processingandmaterialcasting/settingsobject/reductionsettings.html
- [C9] Patent US8860723 "Bounded simplification of geometrical computer data", https://patents.google.com/patent/US8860723
- [C10] Simplygon, deviation vs screen size, https://documentation.simplygon.com/SimplygonSDK_9.1.42900.0/concepts/deviationscreensize.html
- [C11] Epic, Static Mesh automatic LOD generation, https://dev.epicgames.com/documentation/en-us/unreal-engine/static-mesh-automatic-lod-generation-in-unreal-engine
- [C12] Epic, Nanite virtualized geometry, https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-virtualized-geometry-in-unreal-engine
- [C13] Epic, Proxy Geometry tool overview, https://dev.epicgames.com/documentation/unreal-engine/proxy-geometry-tool-overview-in-unreal-engine?lang=en-US
- [C14] Epic, Proxy Geometry tool reference, https://dev.epicgames.com/documentation/unreal-engine/proxy-geometry-tool-reference-in-unreal-engine
- [C15] Epic, Merging actors (Approximate), https://dev.epicgames.com/documentation/en-us/unreal-engine/merging-actors-in-unreal-engine
- [C16] Simplygon, Visibility, https://documentation.simplygon.com/api/tools/visibility.html
- [C17] SideFX, Quad Remesh SOP, https://www.sidefx.com/docs/houdini/nodes/sop/quadremesh.html
- [C18] Simplygon, Remeshing concept, https://documentation.simplygon.com/overview/concepts/remeshing.html
- [C19] Exoside, About, https://exoside.com/company/about/
- [C20] Simplygon 10.4, RemeshingProcessor, https://documentation.simplygon.com/SimplygonSDK_10.4.156.0/api/reference/processingandmaterialcasting/processingobject/remeshingprocessor.html
- [C21] Simplygon, Aggregation, https://documentation.simplygon.com/overview/concepts/aggregation.html
- [C22] Abstract / InstaLOD community, occlusion culling, https://community.abstract3d.com/t/automatically-remove-hidden-geometry-with-occlusion-culling-in-instalod-studio/1746
- [C23] Digital Production, InstaLOD geometry toolchain (2026-07-16), https://digitalproduction.com/2026/07/16/instalod-extends-geometry-toolchain.md
- [C24] Reallusion Character Creator 4 manual, InstaLOD polygon reduction, https://manual.reallusion.com/Character-Creator-4/Content/ENU/4.0/09_InstaLOD/Polygon_Reduction_Object.htm
- [C25] Maxon ZBrush help, ZRemesher, https://help.maxon.net/zbp/en-us/Content/html/4_palettes_tool-3-geometry-zremesher.html
- [C26] Bommes, Zimmer, Kobbelt, Mixed-Integer Quadrangulation (SIGGRAPH 2009), https://www.graphics.rwth-aachen.de/publication/0344/
- [C27] Exoside Quad Remesher, https://exoside.com/ and https://exoside.com/quadremesher/quadremesher-doc/
- [C28] Autodesk Maya 2023 help, Retopologize, https://help.autodesk.com/cloudhelp/2023/ENU/Maya-Modeling/files/GUID-8B176ACA-FBEA-4756-B55E-130AD3E75BA9.htm
- [C29] 3DCoat documentation, AUTOPO, https://3dcoat.com/documentation/?p=2321
- [C30] Foundry Modo, automatic retopology, https://learn.foundry.com/modo/content/help/pages/modeling/edit_geometry/auto_retopo.html
- [C31] Huang et al., QuadriFlow (SGP 2018), https://stanford.edu/~jingweih/papers/quadriflow/
- [C32] Jakob et al., Instant Field-Aligned Meshes (TOG 2015), http://vcg.isti.cnr.it/publication/2015/JTPS15/
- [C33] Pietroni et al., QuadWild (SIGGRAPH 2021), http://vcg.isti.cnr.it/publication/2021/PNACT21/
- [C34] Siddiqui et al., MeshGPT, https://arxiv.org/html/2311.15475
- [C35] Chen et al., MeshAnything, https://arxiv.org/html/2406.10163
- [C36] MeshAnything V2, https://arxiv.org/abs/2408.02555 and https://buaacyw.github.io/meshanything-v2
- [C37] Weng et al., BPT "Scaling Mesh Generation via Compressive Tokenization", https://arxiv.org/abs/2411.07025
- [C38] Hao et al., Meshtron, https://arxiv.org/abs/2412.09548
- [C39] Hunyuan3D Studio (PolyGen, SeamGPT), https://arxiv.org/html/2509.12815v1
- [C40] Tripo retopology API reference (Alibaba Model Studio), https://help.aliyun.com/en/model-studio/tripo-retopology-api-reference
- [C41] Meshy, AI retopology guide, https://www.meshy.ai/tutorials/ai-retopology-guide
- [C42] Runware, Rodin Gen-2 topology and polygon budget, https://runware.ai/docs/models/hyper3d-rodin-gen-2/guides/topology-and-polygon-budget
- [C43] Simplygon customer story, Forza Motorsport 7, https://simplygon.com/posts/5f1e97cd-b9e9-4746-b669-d6d6e893b662
- [C44] Microsoft Game Dev, LOD for vehicle models with Simplygon (2025-12), https://developer.microsoft.com/en-us/games/articles/2025/12/level-of-detail-vehicle-models-simplygon/
- [C45] Microsoft Game Dev, four Simplygon tools for character optimization (2025-09), https://developer.microsoft.com/en-us/games/articles/2025/09/four-fundamental-simplygon-tools-for-automated-character-optimization/
- [C46] Ashton Mason, Quad Mesh Simplification in Frostbite (GDC 2020), https://gdcvault.com/play/1026752/contactUs
- [C47] Epic, Valley of the Ancient sample, https://dev.epicgames.com/documentation/en-us/unreal-engine/valley-of-the-ancient-sample-game-for-unreal-engine

## Blocked or not verifiable

- InstaLOD docs (`docs.instalod.io`) render as an empty JS shell; `instalod.com/features` redirects to a 404. InstaLOD's
  Optimize settings (percent, screen size, UV-seam protection) are therefore unverified.
- Blender manual (retopology / QuadriFlow remesh page): HTTP 403 to the fetcher.
- EA Frostbite quad-simplification blog: three URLs 404. GDC schedule page for Insomniac's 2024 talk: 403.
- Not found: any zeux.io blog post on the simplifier; a package called `com.unity.meshsimplifier`; any origin for Maya
  Retopologize; any disclosure of Simplygon's remeshing method, ZRemesher or Quad Remesher internals.
- arXiv 1712.05136 is NOT QuadriFlow (a queueing paper); do not cite it.
