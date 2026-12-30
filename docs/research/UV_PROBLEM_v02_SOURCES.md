# UV_PROBLEM_v02 annotated bibliography (FYM-R3, 2026-12-13)

Companion of `docs/research/UV_PROBLEM_v02.md`. Entries were collected by six research sub-agents of lane FYM-R3 and
merged by the lane worker; marks per entry: `[read]` / `[source read]` = full text or source file fetched and read,
`[fetched]` = page fetched, `[abstract only]` = abstract / landing page only. Numbers are the sources' own, with their
table / page; self-reported tool benchmarks are marked as such. Entries taken over from the parallel source survey
(`out/uv_research_v02/hermes_sources.md`) are in section H, each URL re-checked by HTTP in this lane. Spot checks done by
the lane worker itself: farthing repo / crate metadata (GitHub + crates.io API), meshoptimizer 1.3 header flags
(`meshopt_SimplifyPermissive`, `meshopt_SimplifyVertex_Protect`), crates `uvunwrap` / `xatlas-rs-v2` / `meshopt`, PyPI
`xatlas` (MIT), arXiv 2609.04751 (SeamFlow) and 2610.02507 (MeshQuery) titles, and the Smart UV island recount (G2-01).

## 1. Seam-aware / attribute-preserving simplification (route A)


Collector G1, 2026-12-13. Sources were read from fetched PDFs (text extracted with pdftotext) or from raw source files. The source snapshots are the GitHub HEAD on 2026-12-13: meshoptimizer `src/simplifier.cpp` (last commit 67a14bf484, 2026-12-13) and Blender `bmesh_decimate_collapse.cc` (last commit 065ea123d7, 2026-12-08). Line numbers refer to those snapshots.
PDFs kept under `out/uv_research_v02/papers/` in the fymesher checkout (untracked): hoppe1996_pm.pdf, hoppe1999_newqem.pdf, garland1998_quadric2.pdf, cohen1998_aps.pdf, sander2001_tmpm.pdf. Two PDFs were read in full and then deleted because they are over the 20 MB limit: Seamless 2017 (26.5 MB) and arXiv 2409.15458 (41 MB).

Terms: "wedge" = one distinct (position, attribute) corner set at a vertex (Hoppe 1999). "Junction" = a seam vertex where 3 or more wedges meet, or where 3 or more seam edges meet.

---

#### G1-01 meshoptimizer simplifier: vertex kinds, collapse table, permissive mode
- Citation: A. Kapoulkine, meshoptimizer, `src/simplifier.cpp`, `src/meshoptimizer.h`, README "Permissive simplification", release notes v0.25 (2025-08-20) to v1.3 (2026-09-25). https://raw.githubusercontent.com/zeux/meshoptimizer/master/src/simplifier.cpp `[source read]`; README.md and meshoptimizer.h `[source read]`; release notes via `gh api repos/zeux/meshoptimizer/releases` `[fetched]`.
- Code: https://github.com/zeux/meshoptimizer. MIT (LICENSE.md, "Copyright (c) 2016-2026 Arseny Kapoulkine").
- What it does / input: an indexed triangle mesh in which seams are implicit: vertices with the same position but different attributes. It builds `remap` (position-equivalence classes) and `wedge` (a cyclic list of the wedges at one position). Collapses are greedy and pass-based. Default placement is a half-edge collapse onto an existing vertex. `meshopt_simplifyWithUpdate` re-solves positions and attributes afterwards. Attribute error uses per-wedge attribute quadrics with gradients (`fillAttributeQuadrics`, l.1208).
- Measured results: no numbers in the files read.
- At seams / junctions (`enum VertexKind`, l.296-306):
  - **Manifold**: not on a seam or border.
  - **Border**: no seam, exactly 2 open edges.
  - **Seam**: exactly 2 wedges (`wedge[wedge[i]]==i`), whose open half-edges connect consistently (l.437-456).
  - **Complex**: "can move as long as all wedges move to the target vertex".
  - **Fringe**: complex and on a geometric border.
  - **Locked**: can't move.
  - **By default, a vertex with 3 or more wedges is Locked** ("more than one vertex maps to this one; we don't have classification available", l.458-462). So are mismatched seam endpoints (l.451-455). **This is the same rule as ours.**
  - `kCanCollapse` (l.314-321), row = from, column = onto:
    - Manifold onto anything.
    - Border onto Border, Fringe, Locked.
    - Seam onto Seam or Locked only.
    - Complex onto Complex, Fringe, Locked.
    - Fringe onto Fringe only.
    - Locked onto nothing. So Locked-Locked (junction to junction) is impossible.
  - `kHasOpposite` (l.328-335): de-duplicates manifold and seam edges, which occur twice.
  - `pickEdgeCollapses` (l.1353-1414) skips border/seam edges whose ends lie on different edge loops (`loop[i0] != i1`, l.1390-1393). A seam vertex therefore moves only ALONG its seam loop, onto the next seam vertex or onto a Locked junction.
  - `performEdgeCollapses` (l.1599-1630): a Seam collapse moves the twin wedge together with it (`s0 = wedge[i0]`, `s1` found via loop/loopback; `collapse_remap[i0]=i1; collapse_remap[s0]=s1`). `rankEdgeCollapses` (l.1436-1449) adds the attribute error of BOTH sides of the seam.
  - Seam edge quadric weight `kEdgeWeightSeam = 0.5` vs `kEdgeWeightBorder = 10` (l.1124-1128). The comment says seam quadrics "aren't critical" "due to topological restrictions on collapses".
  - `solvePositions` (l.1707-1710) never moves Seam, Border or Locked vertices ("moving vertices on an attribute discontinuity may result in extrapolating UV outside of the chart bounds"). Seam UVs and positions are therefore always original input values.
  - **`meshopt_SimplifyPermissive`** (flag 1<<5; header: "Allow collapses across attribute discontinuities, except for vertices that are tagged with meshopt_SimplifyVertex_Protect"; l.472-508):
    - Every Seam or Locked vertex that is not protected becomes Complex, or Fringe if on a border.
    - A Complex collapse remaps ALL wedges of the source position. `getComplexTarget` (l.1321-1333) uses the loop metadata to send each wedge to the matching wedge at the target; otherwise it goes to the target wedge `i1` (l.1599-1605).
    - The ranking sums the attribute error over all wedges (l.1452-1468).
    - `meshopt_SimplifyVertex_Protect` (1<<1) keeps chosen discontinuities. The README example protects only UV seams and lets normal seams go.
    - Release notes: added as experimental in v0.25 (2025-08-20); quality improved in v1.0 (2025-12-08); "is now stable" in v1.3 (2026-09-25).
    - gltfpack exposes it as `-sp`.
  - Other options: `meshopt_SimplifyLockBorder` turns Border/Fringe into Locked (l.526-529). The `vertex_lock` flag `Lock` (1<<0) forces Locked; `Priority` (1<<2) raises the regularisation weight (l.1073). `meshopt_SimplifyPrune` (1<<3) removes small disconnected components "regardless of the topological restrictions" (`pruneComponents` l.2004, loop l.2538-2546). `meshopt_simplifyPrune` (l.2779) is the standalone version.
  - The README (l.567) acknowledges our symptom: "For meshes with ... many seams ... it can result in simplifier getting 'stuck'".
- Route: A (default mode = our rule set; permissive + Protect = a relaxed rule set). It also suits C, because collapses are half-edge collapses onto existing vertices.
- Cost: S to call it through FFI or the `meshopt` crate, as a comparator or fallback. M to port the Complex-vertex rule into our collapser.

#### G1-02 Blender Decimate modifier, Collapse mode (bmesh_decimate_collapse.cc + MOD_decimate.cc)
- Citation: Blender Authors, `source/blender/bmesh/tools/bmesh_decimate_collapse.cc`, `source/blender/modifiers/intern/MOD_decimate.cc`. https://raw.githubusercontent.com/blender/blender/main/source/blender/bmesh/tools/bmesh_decimate_collapse.cc `[source read]`; https://raw.githubusercontent.com/blender/blender/main/source/blender/modifiers/intern/MOD_decimate.cc `[source read]`.
- Code licence: GPL-2.0-or-later (SPDX headers in both files). We can read the algorithm but must not copy the code.
- What it does / input: works on a BMesh, which has ONE vertex per position. UVs are per-loop (face corner) data, so a UV seam is not a topological feature at all. The cost is a position-only Garland-Heckbert quadric with optimal placement (`bm_decim_calc_target_co_db`, l.131-149; falls back to the midpoint if singular). Collapses come from one global heap and run until `face_tot_target = totface * factor`.
- Modifier options for Collapse (MOD_decimate.cc l.173-183, UI l.236-254): ratio, `use_collapse_triangulate`, `use_symmetry` + axis, vertex group + factor. **There is no "delimit" in Collapse mode.** Delimit (normal / material / seam / sharp / UV) exists only for Planar/Dissolve mode (`BM_mesh_decimate_dissolve(..., BMO_Delimit(dmd->delimit))`, l.190-192).
- Measured results: no numbers.
- At seams / junctions:
  1. **Quadrics:** face planes plus, only for MESH BOUNDARY edges (`BM_edge_is_boundary`), a perpendicular plane weighted `BOUNDARY_PRESERVE_WEIGHT 100.0f` (l.55, l.101-126). **UV seams get no boundary plane and no penalty**: `bm_decim_build_quadrics` never looks at loop data.
  2. **Legality** (`bm_decim_build_edge_cost_single`, l.234-331):
     - An edge is collapsible if it is boundary or manifold and its face(s) are triangles; otherwise it gets no heap entry.
     - At collapse time (`bm_decim_edge_collapse`, l.1128) it is refused only by `bm_edge_collapse_is_degenerate_topology` (l.858-940: non-manifold disk, or shared edges/faces outside the 2 flaps) or `bm_edge_collapse_is_degenerate_flip` (l.158-211: a face normal flips relative to the opposite edge, 1 % tolerance).
     - Refused edges are re-queued with `COST_INVALID` and recomputed when a neighbour changes (l.1255-1278).
     - `USE_TOPOLOGY_FALLBACK` (l.49-53, l.214-232, l.293-318): for costs < 1e-12 (flat areas) the cost becomes −|n1·n2|/len², so short edges on flat areas go first.
     - **No vertex is ever locked:** there is no seam test and no junction test. A vertex group weight of 0 is the only user lock (l.244-248).
  3. **Along and across seams, UV update** (`bm_edge_collapse_loop_customdata`, l.694-801, called for both flap faces, l.1022-1031 and l.1086-1090):
     - `customdata_fac = line_point_factor_v3(optimize_co, v1, v2)` (l.1175): the projection of the optimal point onto the edge.
     - For each flap face, it walks the face fan of `v_clear` (and then of `v_other`) with `BM_vert_step_fan_loop` (l.754), stopping at the other flap face.
     - In each loop it interpolates a layer ONLY IF that loop's value equals the flap corner's value (`CustomData_data_equals`, l.778). The comment: "detect seams".
     - So the corners in the same UV island as the flap get the interpolated UV. Corners of the same vertex in OTHER islands keep their old UV while the vertex moves to `optimize_co`.
     - The explicit seam break (`USE_SEAM`) is commented out (l.697-699: "the seam check would have to be done per layer, its not really that important").
     - Result: a seam edge collapses like any edge. Each side's UVs are interpolated along that side's own copy of the edge, because each flap face carries its own corner UVs. A cross-seam edge also collapses. The far-island wedges are not moved in UV, so they stretch, but the collapse is never refused.
  4. **Junctions:** nothing special. A junction is an ordinary vertex. Its wedges in the two flap islands are interpolated; the others keep their UV.
  5. Symmetry (l.360-456, l.1383+) pairs mirrored edges. Triangulate (l.458-684) triangulates temporarily and re-joins faces that were not collapsed.
- **What Blender does at seams that a junction-locking tool does not:**
  - (a) No vertex is ever fixed, so it never runs out of legal collapses before the target.
  - (b) Seams add zero cost, so seam edges compete on purely geometric error.
  - (c) Junctions and seam endpoints move to the QEM optimum.
  - (d) Cross-seam collapses are allowed. Wedges that are not interpolated keep stale UVs, which shows up as UV stretch, not as stalls.
  - (e) UVs are interpolated by the 3D projection factor, not solved with an attribute quadric.
  - (f) There is no UV-flip or normal-turn guard; only the 3D face-flip test.
  - (g) The only hard stops are non-manifold and degenerate topology.
- Route: A (but UV fidelity at seams is not guaranteed).
- Cost: S to reproduce the rule set (heap QEM + fan-walk UV interpolation); a clean-room re-implementation is needed because of the GPL.

#### G1-03 Hoppe 1999, New QEM with wedges
- Citation: H. Hoppe, "New quadric metric for simplifying meshes with appearance attributes", IEEE Visualization 1999. https://hhoppe.com/newqem.pdf `[fetched, read in full]`.
- Code: none found.
- What it does / input: attribute quadric based on closest-point correspondence in 3D (dimension 3+m, cheaper than the G&H 3+m-D one). Supports memoryless simplification and volume preservation.
- Measured results (Table 2, 1000-face mandrill): rms colour error 0.086 for the [GH98] row vs 0.054 for new Q + memoryless + volume; [Hoppe96] 0.056. Table 3: geometry rms 0.00135 → 0.00089 and colour 0.035 → 0.029.
- At seams / junctions (Sec. 5):
  - A vertex has k ≥ 1 wedges. Q_v is the sum of the k wedge quadrics (Eq. 4) and is minimised jointly: ONE position and k attribute vectors.
  - After a collapse, wedges w_a and w_b are unified if both extended into flap face f1 (and likewise for f2), so 0, 1 or 2 pairs merge; all other wedges survive unchanged (Fig. 5).
  - Discontinuity curve geometry is preserved by an extra edge quadric on every sharp edge, added to the 4 adjacent corners (2 on a boundary).
  - **No rule forbids any collapse at junctions**: a vertex with many wedges is simply a larger quadric.
  - The paper defers parametric (texture-coordinate) error to future work (Sec. 8).
- Route: A.
- Cost: S, because it is what we already do. The difference is that we lock junctions and Hoppe does not.

#### G1-04 Hoppe 1996, Progressive Meshes: discontinuity-curve topology rule with a penalty fallback
- Citation: H. Hoppe, "Progressive meshes", SIGGRAPH 1996. https://hhoppe.com/pm.pdf `[fetched, read Sec. 4.5-4.6]`.
- Code: none found.
- What it does / input: energy-based edge collapses (E_dist + E_spring + E_scalar + E_disc). Sharp edges (boundary, or a discrete or scalar attribute that differs across the edge) define the discontinuity curves.
- Measured results: Table 1 lists per-model counts and times (not extracted here). Otherwise no numbers.
- At seams / junctions (Sec. 4.5), the collapse ecol({vs,vt}) changes curve topology if any of these holds:
  - sharp(vs,vl) and sharp(vt,vl); or the same with vr;
  - #sharp(vs) ≥ 1 and #sharp(vt) ≥ 1 and not sharp(vs,vt);
  - #sharp(vs) ≥ 3 and #sharp(vt) ≥ 3 and sharp(vs,vt);
  - sharp(vs,vt) and #sharp(vs)=1 and #sharp(vt)≠2, or the same with vs and vt swapped.

  pdftotext dropped the "≥" signs; the rule list is read from the PDF layout. Consequences:
  - **Only junction-to-junction collapses along a curve, and endpoint-onto-non-degree-2 collapses, are topology-changing.**
  - A junction (≥3) collapsing with a degree-2 seam neighbour along the seam is legal, so the junction MOVES.
  - Sec. 4.6: "strictly preserving the topology of the discontinuity curves unnecessarily curtails simplification". The hybrid instead PERMITS topology changes and adds the cost |X_disc{vs,vt}|·‖vs−vt‖².
- Route: A.
- Cost: S, a legality predicate plus a penalty term.

#### G1-05 Garland & Heckbert 1998, colour and texture QEM
- Citation: M. Garland, P. Heckbert, "Simplifying surfaces with color and texture using quadric error metrics", IEEE Visualization 1998. https://www.cs.cmu.edu/~garland/Papers/quadric2.pdf `[fetched, read in full]`.
- Code: none found (the paper points to the old CMU page).
- What it does / input: a (3+m)-D quadric over (x,y,z,attributes), one attribute vector per vertex.
- Measured results: Fig. 10 shows a 3,872-face textured model reduced to 53 faces, with and without updating texture coordinates (qualitative only). Fig. 8 reports times for 1,085,634 faces (not extracted).
- At seams / junctions (Sec. 4, 6.1):
  - Boundary constraint planes perpendicular to the face, through each boundary edge, with a large penalty weight. Edges between differently coloured faces "can be marked as a boundary".
  - For a texture seam (a wrapped cylinder) the vertices must be duplicated so the surface is cut into a topological plane, with boundary constraints on the seam. "This might produce acceptable results", but "will not work" when constraints proliferate.
  - Multiple attribute values per vertex are left as future work.
  - There are no junction rules.
- Route: A.
- Cost: S (this is our base).

#### G1-06 Cohen, Olano, Manocha 1998, Appearance-preserving simplification
- Citation: J. Cohen, M. Olano, D. Manocha, "Appearance-preserving simplification", SIGGRAPH 1998. http://gamma.cs.unc.edu/APS/APS.pdf `[fetched, read Sec. 3-6]`.
- Code: none found.
- What it does / input: a parameterised mesh (patches plus texture/normal maps). Edge collapses are ordered by a conservative texture-deviation bound, measured in 3D between corresponding points through the 2D parameterisation (mapping cells, Sec. 6.3).
- Measured results: Fig. 1 bumpy torus, 44,252 → 5,531 triangles. Fig. 6 lion tail, 1,740 triangles → 108 without the metric vs 434 with it (qualitative). Table 1 timings (not extracted).
- At seams / junctions (Sec. 6.2): placement of the new texture coordinate vgen at patch borders:
  - Edge entirely on a map border → vgen restricted to that edge.
  - One vertex at a map corner → vgen at that vertex.
  - Only one vertex on the border → vgen at that vertex.
  - **The two vertices on different borders → collapse disallowed.**
  - Shared patch borders must be simplified identically on both patches (same Vgen/vgen).

  Corners are therefore fixed, and a seam vertex slides only along its own border. This is the same as our rule.
- Route: A.
- Cost: M (texture-deviation bound with mapping cells).

#### G1-07 Sander, Snyder, Gortler, Hoppe 2001, Texture mapping progressive meshes
- Citation: P. Sander, J. Snyder, S. Gortler, H. Hoppe, "Texture mapping progressive meshes", SIGGRAPH 2001. https://hhoppe.com/tmpm.pdf `[fetched, read Sec. 4]`.
- Code: none found.
- What it does / input: the method builds its OWN atlas:
  1. Greedily merge charts. A merge is disallowed if a chart would get fewer than 3 corners or a non-connected boundary.
  2. Straighten the chart boundaries (shortest paths between corners).
  3. Simplify by minimising texture deviation.
  4. Optimise the parameterisation for stretch.
- Measured results: stretch values in Fig. 1 (e.g. L2 = 1.28, L∞ = 1.65 for their L∞ method); other numbers are in later tables (not extracted).
- At seams / junctions:
  - A "chart corner" is any vertex adjacent to 3 or more charts, which is our junction.
  - Collapses are half-edge collapses (v1,v2)→v1. Sec. 4.4: "we disallow an edge collapse (v1,v2)→v1 if vertex v2 is a chart corner (to preserve corners), or if v2 is on a chart boundary and edge (v1,v2) is not on a chart boundary (to preserve boundary straightness)". Parametrically flipped or degenerate triangles are also prevented.
  - **Corners are fixed exactly as in our tool.** It works because the charts are made few and their boundaries straight before simplification: each chart boundary can reduce to a single edge in the base mesh.
- Route: B (re-chart and re-parameterise), with A-style rules during the collapse.
- Cost: L (chart merging, straightening, stretch optimisation).

#### G1-08 Liu, Ferguson, Jacobson, Gingold 2017, Seamless + SeamAwareDecimater
- Citation: S. Liu, Z. Ferguson, A. Jacobson, Y. Gingold, "Seamless: seam erasure and seam-aware decoupling of shape from mesh resolution", ACM TOG 36(6) 216, SIGGRAPH Asia 2017. Project page https://cragl.cs.gmu.edu/seamless/ `[fetched]`; paper PDF `[fetched, read Sec. 5-6]`.
- Code: https://github.com/songrun/SeamAwareDecimater, MIT ("Copyright (c) 2017 Songrun Liu") `[source read: cost_and_placement.cpp, collapse_edge_seam.cpp, decimater.cpp, README]`. Uses libigl and eiquadprog.
- What it does / input: an OBJ with V/F and TC/FT. A 5-D QSlim metric is kept per (vertex, texcoord) pair ("Z vertices", similar to Hoppe's wedges). A seam edge solves a 2×5-D quadric under the constraints x1=x2 plus UV collinearity and length-ratio (Goldfarb-Idnani QP). An optional preprocessing step straightens seams in 4-D (Ramer-Douglas-Peucker) and warps the texture (Sec. 6).
- Measured results: the README and Fig. 1 show qualitative results at about 1 % and 3 % of vertices; the decimation section gives no numeric table.
- At seams / junctions (paper Sec. 5; `cost_and_placement.cpp`):
  - An edge joining two UV-silhouette vertices that is not itself a seam edge is not collapsible (l.93; `collapse_edge_seam.cpp` l.48-51).
  - A seam-edge end is "free" only if:
    - it has exactly 2 seam edges (`size() != 2 → continue`, l.141), so **a junction is never free**; and
    - for strictness 1, the neighbouring seam edge is UV-collinear on BOTH sides; for strictness 2, the default, the UV length ratios must also agree within 1e-3 (l.155-161).
  - Neither end free → infinite cost, no collapse (l.166-169). One end free → collapse onto the non-free end (l.171-189). Both free → constrained QP placement on the seam (l.191-301).
  - A non-seam edge with one seam vertex collapses to the seam vertex, which stays fixed (l.311-322).
  - **This is STRICTER than our rule:** we let any seam vertex slide, Seamless requires UV collinearity.
  - Liu, Zhang & Yuksel 2025 (G1-11) note that this "can lead to ... early termination of the simplification process".
- Route: A (exact texture reuse). Seam straightening is an A/B hybrid: it changes the UVs but keeps the charts.
- Cost: M for the rules plus a small QP; L including seam straightening and texture warp.

#### G1-09 MeshLab / vcglib "Quadric Edge Collapse Decimation (with texture)"
- Citation: Visual Computing Lab ISTI-CNR, vcglib `vcg/complex/algorithms/local_optimization/tri_edge_collapse_quadric_tex.h`. https://raw.githubusercontent.com/cnr-isti-vclab/vcglib/devel/vcg/complex/algorithms/local_optimization/tri_edge_collapse_quadric_tex.h `[source read]`.
- Code licence: GPL (header: "GNU General Public License ... version 2 of the License, or ... later").
- What it does / input: per-wedge-texcoord storage. Each vertex keeps a 3-D quadric plus a vector of (texcoord, 5-D quadric) pairs (l.88-96). Parameters (l.43-73): `BoundaryWeight` 0.5, `ExtraTCoordWeight` 0.0, `PreserveBoundary` false.
- Measured results: no numbers.
- At seams / junctions:
  - `GetTexCoords` (l.239-276) looks only at the ≤2 faces of the edge: ncoords=1 if both flaps share UVs, 2 if the edge is a seam edge.
  - For a seam edge, both 5-D quadrics are minimised. The worse side is then re-solved under the geometry of the better one (`ComputeMinimalWithGeoContraints`, l.454-463), so both sides share one position.
  - The priority is multiplied by `1 + ExtraTCoordWeight·(#texcoords(v0)+#texcoords(v1)−2)` (l.436, l.466), a soft wedge-count penalty that is off by default.
  - Execute (l.715-790): corners matching the edge UVs get the new UVs. **Corners of other wedges keep their UV** and get a 5-D quadric made of their own quadric plus the other vertex's 3-D quadric.
  - **No junction or seam lock exists**, so it can move any vertex. This is the "G&H [1998] implemented by MeshLab" baseline that Seamless (Fig. 1) and Liu 2025 (Fig. 2) show producing seam deviation and texture bleeding.
- Route: A.
- Cost: S, the same rule shape as Blender.

#### G1-10 Simplygon ReductionSettings (public SDK 10.4 docs)
- Citation: Simplygon SDK v10.4.156.0 API reference, class ReductionSettings. https://documentation.simplygon.com/SimplygonSDK_10.4.156.0/api/reference/processingandmaterialcasting/settingsobject/reductionsettings.html `[fetched]`.
- Code: closed source.
- What it does / input: a reducer driven by "FeatureFlags" plus relative importances (default 1.0; 0 disables).
- Measured results: no numbers.
- At seams / junctions (docs text):
  - TextureImportance: "The importance value of the UV coordinates of the Geometry, both the boundary of the UV charts, as well as the UV stretch across the triangles". It is a soft weight relative to the other features.
  - EdgeSetImportance: user-selected edges (`SgEdgeSelectionSet` field).
  - MaterialImportance: boundary between materials.
  - AllowDegenerateTexCoords: default **true**, "triangles can have 0 area in texture space".
  - LockGeometricBorder: default false; "will reduce overall reduction quality".
  - KeepSymmetry: requires mirrored texture coordinates.
  - CreateGeomorphGeometry and DataCreationPreferences (how freely vertex data may be altered) are also listed.
  - No "UVSeamImportance" or "UseVertexWeights" property exists on this page.
  - **Chart boundaries are an importance (cost), not a lock**, and UV-degenerate triangles are allowed by default.
  - The junction behaviour is not documented.
- Route: A.
- Cost: S to mimic (penalty weights instead of locks).

#### G1-11 Liu, Zhang, Yuksel 2025, Simplifying textured triangle meshes in the wild
- Citation: H.-T. D. Liu, X. Zhang, C. Yuksel, "Simplifying Textured Triangle Meshes in the Wild", ACM TOG 44(6), SIGGRAPH Asia 2025, DOI 10.1145/3763277. arXiv 2409.15458v2 https://arxiv.org/pdf/2409.15458 `[fetched, read Sec. 1-5]`.
- Code: none found in the paper text read.
- What it does / input: decimates simplicial 2-complexes (non-manifold meshes with many components) with a modified quadric. **It does not preserve UVs.** It tracks a successive closest-point map from the simplified mesh back to the input, then generates a new UV map and bakes the texture (Sec. 4.3).
- Measured results:
  - Table 1 (Thingi10K, 0.1 % / 1 % / 10 %): Hausdorff ×10⁻¹ is 1.05/0.57/0.13 for G&H98 and 0.84/0.44/0.10 for theirs. Chamfer ×10⁻¹ is 2.36/1.37/0.46 vs 2.06/1.11/0.29.
  - Table 2 (textured Chamfer ×10⁻¹ at 1 %, Real-World Textured Things / Polyhaven): G&H98 0.18/0.11 vs theirs 0.10/0.09.
- At seams / junctions:
  - The paper argues that approximate UV preservation (G&H98 / Hoppe99) causes texture bleeding on multi-island meshes (Fig. 10, 12), while exact island-boundary preservation (Seamless) "can lead to significant geometric distortion and possibly result in the early termination of the simplification process" (Fig. 11).
  - So it ignores seams in the collapse and moves the texture problem to a bake.
- Route: B, using a C-like correspondence (successive mapping).
- Cost: L (successive projection, re-UV and bake).

#### G1-12 Unreal Engine mesh reduction + Nanite (public docs and talk only)
- Citation: (1) Epic, Python API `unreal.MeshReductionSettings`. https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/MeshReductionSettings `[fetched]`. (2) B. Karis, R. Stubbe, G. Wihlidal, "Nanite: A Deep Dive", SIGGRAPH 2021 Advances course. https://advances.realtimerendering.com/s2021/Karis_Nanite_SIGGRAPH_Advances_2021_final.pdf `[fetched, read simplification section]`.
- Code: closed for the public. The MeshSimplifier source is licensee-only and was not read.
- What it does / input:
  - The MeshReductionSettings fields are: texture_importance ("Higher values reduce texture stretching."), silhouette_importance ("minimize change to border edges"), shading_importance, vertex_color_importance, welding_threshold, hard_angle_threshold, max_deviation, percent_triangles / vertices, pixel_error, keep_symmetry, recalculate_normals, generate_unique_lightmap_uvs.
  - Nanite simplifier: "Edge collapsing ... Error calculated using QEM ... Optimizes position of new vertex"; "Quadrics with attributes mix all errors in one with weights — Complete heuristic hack". The mesh is rescaled so that the average triangle area is a constant, which makes the position/attribute balance scale-independent.
  - Nanite locks only cluster-GROUP boundaries, and alternates the groups every level so that "locked edges ... don't stay locked over many levels ... Locked one level, unlocked the next".
- Measured results: no numbers for simplification.
- At seams / junctions: **not documented publicly.** Texture is exposed only as an importance weight; no UV-seam lock option exists in the public settings. The Nanite deck mentions UV seams only for voxels and vertex encoding.
- Route: A.
- Cost: n/a (closed). The transferable idea is Nanite's "don't keep the same lock across levels": unlock and re-lock at a coarser granularity.

#### G1-13 Pixyz / Unity Asset Transformer decimate UV importance (InstaLOD: blocked)
- Citation: Unity Asset Transformer SDK 2026.1, `UVImportanceEnum`. https://docs.unity.com/en-us/asset-transformer-sdk/2026.1/api/csharp/algo_uvimportanceenum `[fetched]`. InstaLOD Character Creator 5 manual page https://manual.reallusion.com/Character-Creator-5/Content/ENU/5.0/09_InstaLOD/Polygon_Reduction_Element.htm `[fetched]`.
- Code: closed.
- What it does: the Pixyz decimate options are `IgnoreUV`, `PreserveSeams`, `PreserveSeamsAndReduceDeformation`; the page gives no descriptions. The Reallusion InstaLOD page has no UV or seam options (only percentage, face count and bake texture). No InstaLOD "Protect UV seams" documentation was found publicly.
- Measured results: no numbers.
- At seams / junctions: the docs only show that seam preservation is a user-selectable mode, not always on; no junction semantics.
- Route: A.
- Cost: n/a.

#### G1-14 Trettner & Kobbelt 2020, Probabilistic quadrics (Fast and robust QEF minimisation)
- Citation: P. Trettner, L. Kobbelt, "Fast and Robust QEF Minimization using Probabilistic Quadrics", Computer Graphics Forum 39(2), Eurographics 2020, DOI 10.1111/cgf.13933. README with the citation and DOI: https://raw.githubusercontent.com/Philip-Trettner/probabilistic-quadrics/master/README.md `[fetched]`; the paper itself `[abstract only, via search snippet; diglib returned 403]`.
- Code: https://github.com/Philip-Trettner/probabilistic-quadrics, MIT (GitHub licence API), header-only C++17.
- What it does / input: plane and triangle quadrics under Gaussian position/normal noise. The result is always invertible, so no SVD or ad-hoc regularisation is needed.
- Measured results: the abstract reports the minimiser is about 50× faster than SVD (not verified in the paper).
- At seams / junctions: nothing seam-specific. It is relevant because junction and seam-segment optimum solves are often ill-conditioned (a 5-D quadric with few planes). Liu 2025, Table 1, uses it as a baseline: Hausdorff 1.05/0.58/0.14.
- Route: A (numerical robustness of the placement).
- Cost: S (closed-form formulas, easy to port).

#### G1-15 Hasselgren et al. 2021, Appearance-driven automatic 3D model simplification
- Citation: J. Hasselgren, J. Munkberg, J. Lehtinen, M. Aittala, S. Laine, "Appearance-Driven Automatic 3D Model Simplification", arXiv 2104.03989 (EGSR 2021). https://arxiv.org/abs/2104.03989 `[abstract only]`.
- Code: https://github.com/NVlabs/nvdiffmodeling, Nvidia Source Code License (1-Way Commercial) (LICENSE.txt read), so it is non-commercial.
- What it does / input: jointly optimises a triangle mesh and its shading or texture through a differentiable rasteriser so that renders match the reference. Uses include decimation and LOD.
- Measured results: not read.
- At seams / junctions: no collapse rules. UVs and textures are optimised, so seams are an output, not a constraint.
- Route: B (post-optimisation of texture on a coarse mesh). It could repair route-A bleeding.
- Cost: L (differentiable renderer, GPU).

---

### Blocked / not reached
- https://diglib.eg.org/handle/10.1111/cgf13933: HTTP 403 (Trettner paper body not read).
- InstaLOD official docs (docs.instalod.io): no page found by search; no public "Protect UV seams" documentation located.
- Unreal `MeshSimplifier` / `QuadricMeshReduction` source: licensee-only, not read. Simplygon "UVSeamImportance" / "UseVertexWeights": not present on the 10.4 ReductionSettings page.
- Seamless PDF (26.5 MB) and arXiv 2409.15458 (41 MB): read, but not kept because they exceed the 20 MB cap.
- CGAL Surface_mesh_simplification constrained-edge docs were fetched but gave no seam or junction semantics or licence detail, so there is no entry.

### Key answer
Only meshoptimizer's default mode, Seamless 2017, Cohen 1998 and Sander 2001 fix junctions the way we do. Blender, MeshLab, Hoppe 1999, Hoppe 1996 (penalty mode), Simplygon and meshoptimizer's permissive mode do not.

**Along a seam:**
- meshopt default: a Seam vertex moves its twin wedge with it, only onto the next vertex on the same seam loop, or onto a Locked junction. It does not optimise the position. Seam edge quadric weight is 0.5 vs 10 for borders.
- Seamless: allows it only if the neighbouring seam segment is UV-collinear on both sides with an equal length ratio.
- Sander 2001 / Cohen 1998: slide along the boundary; corners are fixed.
- Blender: seam edges are ordinary edges with zero seam cost.
- Ours: the same as meshopt plus segment-optimum sliding.

**Across a seam:**
- Blender and MeshLab allow it. Wedges in the two flap faces' islands are interpolated (Blender: by the projection factor of the QEM point onto the edge, `bm_edge_collapse_loop_customdata`). Corners in other islands keep their old UVs, which shows up as stretch or bleeding (Liu 2025 Fig. 10), not as a stall.
- meshopt permissive: allows it. All wedges move to the target's matching wedge via loop metadata (`getComplexTarget`), and the error is summed over all wedges.
- Hoppe 1996 hybrid: allows it with the penalty |X_disc|·‖vs−vt‖².
- Seamless, Sander and Cohen refuse it.

**At junctions:**
- Blender and MeshLab: no special case; junctions move to the QEM optimum.
- Hoppe 1999: no special case; a junction is just a bigger wedge quadric.
- Hoppe 1996: forbids only junction-to-junction (≥3 and ≥3) collapses along a curve and endpoint-onto-non-degree-2 collapses. A junction may merge with a degree-2 seam neighbour along its seam and move.
- meshopt default: Locked. Permissive mode turns it into Complex (movable, all wedges together) unless it is tagged Protect.
- Seamless, Sander and Cohen: fixed. Sander can afford this only because it re-charts to a few charts with straight boundaries first.

**Rule changes that could unstall us:**
- **R1.** Let a junction collapse along one of its own seam edges onto a degree-2 seam neighbour, i.e. "junction moves" (PM 1996 rule set). This is legal whenever the target's wedges map one-to-one onto the junction's wedges, so the curve topology is kept. Forbid only junction-to-junction collapses.
- **R2.** Replace the hard refusals with a penalty, as Hoppe 1996 Sec. 4.6 and Simplygon TextureImportance do. Do it in an escalation pass: only after the queue stalls, or for tiny charts.
- **R3.** Add a meshopt-permissive-style "Complex" collapse: move all wedges together, map each wedge to the target wedge along its seam loop, sum the per-wedge errors, and refuse it via the UV-flip check. Keep a Protect set for the seams that matter.
- **R4.** Use Blender's fallback for wedges outside the flaps: keep their UVs instead of refusing. Gate it by a UV-stretch or bleed bound.
- **R5.** Use Nanite/meshopt Prune ideas to cut the junction floor: prune tiny components and charts, and re-lock at coarser granularity instead of locking permanently.

Our 14,865 locked junctions on the shuttle are a hard vertex floor in our tool, in meshopt's default mode, in Seamless and in Sander. Blender has no such floor, which is the most likely reason it wins on these cells.

## 2. Parameterisation, chart segmentation, packing (route B, unwrapper)


Date 2026-12-13. Tags: `[source read]` = code read at the URL; `[fetched]` = full text read; `[abstract only]` = abstract / landing page only.
Licence verdict = for linking or vendoring into a MIT/Apache Rust tool.

#### G2-01 Blender Smart UV Project: how islands form, and what our 37,488 / 74,984 numbers really are
- Citation: Blender Foundation, `UV_OT_smart_project` in source/blender/editors/uvedit/uvedit_unwrap_ops.cc (main, read 2026-12-13), lines ~3079-3450; island finder `bm_mesh_calc_uv_islands` in source/blender/editors/uvedit/uvedit_islands.cc. https://raw.githubusercontent.com/blender/blender/main/source/blender/editors/uvedit/uvedit_unwrap_ops.cc `[source read]`, https://raw.githubusercontent.com/blender/blender/main/source/blender/editors/uvedit/uvedit_islands.cc `[source read]`. (The old Python file scripts/startup/bl_operators/uvcalc_smart_project.py returns 404 on main; the operator is C++ only.)
- Code: GPL-2.0-or-later (Blender). Calling Blender as an external process is fine; copying the code is not.
- What it does:
  1. Sort selected faces by area. Drop faces with area <= 1e-12 (their UVs are set to 0).
  2. Pick K projection directions greedily (`smart_uv_project_calculate_project_normals`). Start from the largest face's normal. Collect every face within angle_limit/2 of it (`dot > cos(angle_limit/2)`) and average their normals. How much face area counts in the average is set by `area_weight` (0 = unweighted, 1 = area-weighted). Then take the face whose best dot to all existing directions is lowest. If that face is more than angle_limit away (`dot < cos(angle_limit)`), it seeds a new direction. Stop when no such face is left.
  3. Assign every face to the direction with the highest dot product. This is a nearest-normal Voronoi split of the Gauss sphere; mesh connectivity plays no part.
  4. Project each face orthographically onto its direction's plane (`axis_dominant_v3_to_m3`; UV = matrix · vertex position). No relaxation follows.
  5. Pack with `uvedit_pack_islands_multi` (margin_method default SCALED, rotate_method default AXIS_ALIGNED_Y, `correct_aspect`, `use_seams = true`). Then clip/scale to the 0-1 square.
- Island = connected set of faces joined across a BMesh edge where both loops carry identical UVs and the edge is not marked as a seam (`bm_loop_uv_shared_edge_check` -> `BM_mesh_calc_face_groups`). Two adjacent faces in the same group share a vertex, so they get bit-identical UVs and join. Faces in different groups never join.
- Why it shatters a remeshed curved mesh: step 3 uses only the face normal. On a curved or noisy surface, the faces near a boundary between two directions flip back and forth from triangle to triangle. Each run of one to a few triangles becomes its own island, with no merge step and no boundary smoothing. Also, because each island is a planar projection, a smooth region whose normals span more than ~angle_limit can never be one island.
- Measured here (my own check on the FYM-LOD1v artefacts, `$TMPDIR/scripts/uvisl.py`; edge-connected components where both ends have equal position + UV):
  - Lincoln@25 % (`routed.glb` 37,500 tris; welded, 18,752 verts, POSITION only): Smart UV gave **2,252 islands**. Largest 4,522 / 4,250 / 3,103 tris; **1,187 single-triangle islands**; 10,065 seam edges of 56,250.
  - Shuttle@50 % (74,999 tris, one edge-connected component): **18,136 islands**, 9,428 single-triangle.
  - kbake Shuttle (keep-UV geometry, no UVs): 29,801 islands. This matches the handback.
- The reported 37,488 / 74,984 are not UV islands. The counter in `FYM-LOD1v-validate.1/step3_texel.py::uv_stats` unions glTF vertex indices. `routed.glb` has no NORMAL attribute, so Blender imports it flat-shaded. `low_baked.glb` then carries one normal per face (37,487 unique normals, 112,476 verts ≈ 3 × tris), so every triangle is index-disjoint. The counter therefore counts faces. Correct: Lincoln 2,252 islands, Shuttle 18,136.
- The UV-area loss is real. At fixed island count, `uv_area` goes 0.054 -> 0.137 -> 0.271 for 1024 / 2048 / 4096 px (step3_texel_diag.json). Over those sizes the script's `island_margin = max(0.002, 16/size)` drops 0.0156 -> 0.0078 -> 0.0039. So the gutter around 2,252 (resp. 18,136) islands takes most of the page. Fragmentation × fixed 8 px margin is the cause, not 1 island per face.
- Island count on 500-50k smooth remeshes: hundreds to thousands, with many single-triangle islands (evidence above).
- Route B: keep only as fallback. Cost S to change parameters (angle_limit up to 89°, `margin_method='FRACTION'`, smaller margin). It cannot produce few islands on curved meshes. Licence: external process only.

#### G2-02 Blender `uv.unwrap` (Angle Based / Conformal / Minimum Stretch = SLIM): needs seams; closed charts are dropped
- Citation: `UV_OT_unwrap` in uvedit_unwrap_ops.cc (as G2-01) `[source read]`; `uv_parametrizer.cc` (source/blender/geometry/intern) `[source read]`; bpy API page https://docs.blender.org/api/current/bpy.ops.uv.html `[fetched]`.
- Code: GPL-2.0-or-later; usable as an external Blender process.
- Signature from the API page: `unwrap(method='CONFORMAL', fill_holes=False, correct_aspect=True, use_subsurf_data=False, use_original_bounds=False, margin_method='SCALED', margin=0.001, no_flip=False, iterations=10, use_weights=False, weight_group='uv_importance', weight_factor=1.0)`. Methods: ANGLE_BASED (ABF++), CONFORMAL (LSCM), MINIMUM_STRETCH (SLIM; `iterations` and `no_flip` apply to SLIM only).
- Charts = face groups split by marked seams (`use_seams = !topology_from_uvs`). In `uv_parametrizer.cc` (~line 4091): `if (!topology_from_uvs && chart->nboundaries == 0) { delete chart; count_failed++; }`. So a closed, watertight chart with no seams is **dropped (UVs left unchanged)**. Our outputs are watertight (`watertight: true` in the diag), so `uv.unwrap` with no seams does nothing useful. Seams must come first.
- Cheapest scripted few-island routes, all in Blender:
  - (a) `mesh.edges_select_sharp(sharpness=θ)` + `mesh.mark_seam()`, then `uv.unwrap(method='ANGLE_BASED' or 'MINIMUM_STRETCH')`. On a smooth remesh with no sharp edges this still leaves closed charts, so it fails on blobs.
  - (b) Smart UV (G2-01) -> `uv.seams_from_islands(mark_seams=True)` -> `uv.unwrap(...)`. This keeps Smart UV's fragmentation, so island count is unchanged.
  - (c) Compute seams outside Blender (xatlas charts, G2-06) and write them as seam edges, then `uv.unwrap(MINIMUM_STRETCH)`. Few islands come from (c) only.
  - Geometry Nodes "UV Unwrap" node (node_geo_uv_unwrap.cc `[source read]`) takes a Seam field, Margin, Fill Holes, Method (incl. Minimum Stretch), Iterations and No Flip, and packs with `rotate_method = ANY`. With "Edge Angle > θ" as the Seam field it is route (a) as a node, with the same closed-chart problem.
- Numbers: none in source.
- Route B: (c) is cost S on top of G2-06. Licence: external process only.

#### G2-03 Blender Lightmap Pack, Pack Islands (3.6 packer) and Seams-from-Islands
- Citation: scripts/startup/bl_operators/uvcalc_lightmap.py (main) `[source read]`; Blender 3.6 release notes, Modeling & UV, https://developer.blender.org/docs/release_notes/3.6/modeling/ `[fetched]`; bpy.ops.uv API page `[fetched]`.
- Code: GPL-2.0-or-later.
- Lightmap Pack: "Pack each face's UVs into the UV bounds" (`PREF_BOX_DIV` = pack quality 1-48, default 12; `PREF_MARGIN_DIV` default 0.1). One island per face or face pair by design, so it is the wrong tool for us.
- 3.6 packer: the release notes say the packer was upgraded, "dramatically improving performance on large meshes". It added shape methods "Bounding Box", "Exact Shape" and "Convex Hull" (operator default now CONCAVE), "Merge Overlapped", and "Pack To > Original Bounding Box". `pack_islands` options read in source: rotate, rotate_method, scale, merge_overlap, margin_method (SCALED / ADD / FRACTION), margin, pin, shape_method.
- Numbers: none.
- Route B: `uv.pack_islands(shape_method='CONCAVE', margin_method='FRACTION', margin=8/size)` after any unwrap is cost S. It fixes gutter waste, not island count. Licence: external process only.

#### G2-04 Iso-charts (stretch-driven chartification via spectral analysis)
- Citation: K. Zhou, J. Snyder, B. Guo, H.-Y. Shum, "Iso-charts: Stretch-driven Mesh Parameterization using Spectral Analysis", Eurographics SGP 2004, DOI 10.2312/SGP/SGP04/047-056. PDF https://microsoft.com/en-us/research/wp-content/uploads/2017/01/isochart.pdf `[fetched]` (saved papers/isochart_sgp04.pdf).
- Code: implemented in Microsoft UVAtlas (MIT, archived 2026-04-22; verified via GitHub API, `archived: true`). There is a Microsoft patent on the method (US7224356B2, from search listing; status not checked).
- What it does: Isomap/MDS spectral embedding of geodesic distances flattens a chart. If stretch is above the threshold, it splits spectrally into ≤10 sub-charts, optimises boundaries with graph cut, and recurses. Charts are then merged while merged stretch stays under the bound. Input: manifold triangle mesh plus a stretch bound (L2, L∞).
- Measured (Table 1, p. 7; stretch bound L2=1.1, L∞=5.0; Xeon 3.0 GHz, 2004):

  | model | faces | charts | charts before merge | L2 | total s |
  |---|---|---|---|---|---|
  | bunny | 69k | 15 | 21 | 1.01 | 70 |
  | horse | 97k | 19 | 32 | 1.03 | 98 |
  | dino | 48k | 20 | 36 | 1.04 | 56 |
  | feline | 150k | 38 | 67 | 1.07 | 287 |
  | skull | 40k | 6 | 6 | 1.03 | 17 |
  | dinosaur | 112k | 23 | 39 | 1.06 | 162 |

  Packing ratio 0.65-0.72.
- Island count on our meshes: few, large, stretch-bounded (15-38 charts at 40-150k faces). This is the behaviour we want, but 2004 timings are 17-287 s.
- Route B: via UVAtlas (archived, Windows/DirectXMath-centred C++) it is M. Licence MIT OK, but check the patent before porting.

#### G2-05 Thekla atlas (ancestor of xatlas)
- Citation: I. Castaño, "Lightmap Parameterization" (blog, The Witness), http://web.archive.org/web/2020/http://www.ludicon.com/castano/blog/articles/lightmap-parameterization/ `[fetched]` (the live ludicon.com URL returned HTTP 500). Repo https://github.com/Thekla/thekla_atlas `[source read: README, LICENSE]`.
- Code: MIT ("Copyright (c) 2013 Thekla, Inc"); last commit 2026-04-09 (merge PR #22), 503 stars.
- What it does:
  - Segmentation: Lloyd-style chart growing and reseeding, in the manner of MCGIM. The seed count is automatic (insert seeds one by one; the next seed is the worst candidate face). The metric combines normal deviation with D-Charts-style roundness and straightness, used as preferences rather than hard limits.
  - Charts snap to existing texture seams and to normal seams.
  - Holes are closed except the longest boundary. Each chart is flattened with LSCM, then the charts are packed.
- Numbers: none in the blog (qualitative).
- Island count on our meshes: same family as xatlas (G2-06).
- Route B: superseded by xatlas, which is an independent fork per the xatlas README. Licence MIT OK; use xatlas instead.

#### G2-06 xatlas: ChartOptions / PackOptions, useInputMeshUvs, status
- Citation: J. Young (jpcy), xatlas, https://github.com/jpcy/xatlas. README `[fetched]`; source/xatlas/xatlas.h `[source read]`.
- Code: MIT. Last commit 2022-07-25; pushed 2024-06-16; not archived; 50 open issues (GitHub API 2026-12-13). Two files (xatlas.cpp + xatlas.h), C++11, no dependencies.
- ChartOptions (defaults):
  - Chart growth limits: `maxChartArea` 0 (no limit), `maxBoundaryLength` 0.
  - Cost weights: `normalDeviationWeight` 2.0, `roundnessWeight` 0.01, `straightnessWeight` 6.0, `normalSeamWeight` 4.0 (>1000 = normal seams fully respected), `textureSeamWeight` 0.5.
  - `maxCost` 2.0 ("lower values result in more charts"), `maxIterations` 1 (grow + reseed passes; higher = better charts).
  - `useInputMeshUvs` false (use MeshDecl::vertexUvData for charts), `fixWinding` false.
  - `paramFunc` lets you plug in your own per-chart parameteriser.
- PackOptions (defaults):
  - Size and density: `maxChartSize` 0, `padding` 0 px, `texelsPerUnit` 0 (auto), `resolution` 0 (≈1024 if both 0).
  - Placement: `bilinear` true, `blockAlign` false, `bruteForce` false (random placement otherwise).
  - Rotation and output: `rotateChartsToAxis` true, `rotateCharts` true, `createImage` false.
- `ComputeCharts` and `PackCharts` can each be re-run with new options. `AddUvMesh` + `PackCharts` = "pack multiple atlases into a single atlas", which repacks existing charts. So xatlas can repack the input mesh's own UV charts (`useInputMeshUvs`) as a route-C fallback.
- Measured elsewhere:
  - farthing BENCHMARKS (G2-09): xatlas with maxIterations 4 gave 848 charts on DamagedHelmet, 42 on Duck, 286 on Lantern; one pack at fixed density 90-350 ms.
  - MeshQuery Table 1 (G2-15): xatlas (LSCM) mean 355.5 / 885.0 charts on Substance-50 / Toys4K-50 vs Blender Smart UV 162.6 / 151.6.
  - AssetGen Table 3 (G2-18): serial xatlas 4.70 s per generated asset.
- Island count on our meshes: tens to hundreds on smooth organic meshes; hundreds-plus on noisy or hard-surface ones. Raise `maxCost` / `normalDeviationWeight` to trade charts for stretch. Each chart is LSCM, so stretch is not bounded explicitly.
- Route B: call it from Python (G2-07) and feed the UVs to the Blender bake (cost S), or link it via a crate (cost S-M). Licence MIT OK.

#### G2-07 xatlas bindings: xatlas-python (PyPI), xatlas-rs / xatlas-rs-v2 (crates.io)
- Citation: https://github.com/mworchel/xatlas-python (README `[fetched]`); PyPI JSON https://pypi.org/pypi/xatlas/json `[fetched]`; crates.io API for xatlas-rs and xatlas-rs-v2 `[fetched]`; docs.rs xatlas_rs_v2::ChartOptions `[fetched]`.
- Code / licence:
  - xatlas (PyPI) 0.0.11, uploaded 2025-07-04, MIT (Markus Worchel). Repo pushed 2025-07-04, 214 stars. API: `xatlas.parametrize(V, F)` -> (vmapping, indices, uvs); `Atlas.add_mesh` / `generate(ChartOptions, PackOptions)`; repack of existing UV meshes.
  - xatlas-rs 0.1.3: 2019-06-01, MIT, by Jasper-Bekkers. Stale.
  - xatlas-rs-v2 0.1.4: 2025-11-02, MIT. crates.io owner is Bendzae (the smesh author); its repository field points at the same Jasper-Bekkers repo. docs.rs shows the full ChartOptions in Rust form: `max_chart_area`, ..., `max_cost`, `max_iterations`, `use_input_mesh_uvs`, `fix_winding`.
- What it does: thin FFI that compiles the vendored xatlas.cpp with build.rs (cc). Needs a C++ toolchain.
- Numbers: none of their own.
- Route B: Python is cost S (pip wheel; Blender bake script reads UVs). Rust is cost S via xatlas-rs-v2. Licence MIT OK. The vendored C++ adds a cc build step.

#### G2-08 uvunwrap (pure-Rust xatlas-style unwrapper, 2026)
- Citation: archonic, uvunwrap 0.3.0, https://github.com/archonic/uvunwrap (README `[fetched]`); crates.io API `[fetched]`.
- Code: MIT (LICENSE file present). Created ~2026-10, last commit 2026-10-24, 1 star, 691 downloads. Also on PyPI (`pip install uvunwrap`, wheels, Python 3.11+). Deps: faer (sparse Cholesky) and rayon, both optional; zero deps with no default features.
- What it does:
  - Welds positions, then grows charts xatlas-style on crease-preserving smoothed normals (`max_chart_angle`), merges small enclosed charts and smooths single-triangle teeth.
  - Flattens with planar projection, or LSCM + ARAP to even out area. Charts with flips, overlaps or area distortion above `max_area_distortion` are split and retried.
  - Packs rasterised shapes into concavities and holes. `Packing::Fast` is the TABI-style row packer.
  - Optional seams, polygons, and `existing_uvs` (repack input islands, one chart per island). Deterministic bit-exact output without faer.
- Measured (README "Performance"; 1024² page, 2 px padding, Apple M2 Pro, best of 5):

  | model | tris | charts | 1 core | multi | utilisation |
  |---|---|---|---|---|---|
  | Spot | 5.9K | 47 | 53 ms | 26 ms | 73 % |
  | bunny | 69K | 63 | 0.56 s | 0.20 s | 62 % |
  | Armadillo | 100K | 248 | 0.88 s | 0.29 s | 60 % |
  | Nefertiti | 100K | 459 | 1.81 s | 0.90 s | 64 % |
  | Igea | 269K | 84 | 2.40 s | 0.87 s | 63 % |

  Self-reported by the author; not reproduced.
- Island count on our meshes: expected tens to a few hundred (bunny 69K -> 63 charts).
- Route B: the best fit. Native Rust, MIT, `existing_uvs` repack, seconds or less. Cost S to try from Python (wheel) or as a Cargo dependency. Risk: one-author repo, 2 months old; pin the version and vendor if adopted.

#### G2-09 farthing (MIT-0 mesh LOD library with UV atlas + bake) and snugly (packer)
- Citation: Azazel-Labs, farthing 0.24.0, https://github.com/Azazel-Labs/farthing (README `[fetched]`, docs/BENCHMARKS.md "UV atlases" `[fetched]`); snugly 0.2.0 (crates.io API `[fetched]`).
- Code: MIT-0 (both). farthing repo created 2026-11-13, last push 2026-12-07. It is a direct competitor to fymesher (LOD, attribute-aware QEM, re-unwrap, bake, impostors).
- What it does: `farthing::uv::parameterize(mesh, ParamOptions{atlas_size, padding, ..})` does LSCM + ARAP charts with exact overlap tests, split and merge under stretch limits, then packs with snugly. snugly does MaxRects and skyline packing plus outline-based shape packing with hole filling.
- Measured (BENCHMARKS.md, "Best against best (v16)": 1024², 2 px padding; xatlas via xatlas-rs-v2 with max_iterations 4 and a density search):

  | asset | charts farthing / xatlas | L2 stretch | utilisation |
  |---|---|---|---|
  | DamagedHelmet | 277 / 848 | 1.0034 / 1.0064 | 0.697 / 0.457 |
  | Duck | 12 / 42 | 1.0037 / 1.0061 | 0.677 / 0.593 |
  | WaterBottle | 23 / 47 | 1.0030 / 1.0034 | 0.659 / 0.690 |
  | Lantern | 163 / 286 | 1.0013 / 1.0009 | 0.792 / 0.639 |

  Fewer charts on 8/8 assets. Mean utilisation 0.673 vs 0.589. UV time 0.11-0.54 s per asset (hole filling on).
- Island count on our meshes: expected 2-3× fewer than xatlas (on the same 8 assets). Self-reported by a competitor.
- Route B: use snugly as a Rust packer dependency (cost S). The farthing UV module could be a dependency or reference (cost S-M). Licence MIT-0 (public-domain-like) OK.

#### G2-10 Geogram `mesh_make_atlas` (ABF++ charts + xatlas packing)
- Citation: B. Lévy, geogram, https://github.com/BrunoLevy/geogram. src/lib/geogram/parameterization/mesh_atlas_maker.h `[source read]`; LICENSE `[source read]`.
- Code: BSD-3-Clause (Inria); GitHub reports NOASSERTION. Last push 2026-12-06, 2,592 stars.
- What it does: `mesh_make_atlas(mesh, hard_angles_threshold=45.0, param=PARAM_ABF, pack=PACK_XATLAS)`.
  - Decomposes the mesh into charts, flattens each with PROJECTION / LSCM / SPECTRAL_LSCM / ABF.
  - "If distortion is too high, the chart is further decomposed into smaller charts".
  - Packs with TETRIS or xatlas. A facet attribute "chart" can seed the segmentation.
- Numbers: none in header.
- Island count on our meshes: unknown (no numbers read).
- Route B: external C++ library (CMake). Cost M to wrap. Licence BSD-3 OK.

#### G2-11 Rust rectangle / atlas packers (crates.io)
- Citation: crates.io API `[fetched]` 2026-12-13.
- Code / licence / last update:

  | crate | version | updated | licence | notes |
  |---|---|---|---|---|
  | etagere | 0.3.1 | 2026-11-30 | MIT OR Apache-2.0 | shelf packing, dynamic alloc |
  | guillotiere | 0.7.0 | 2026-03-18 | MIT/Apache-2.0 | guillotine |
  | rectangle-pack | 0.4.2 | 2021-05-03 | MIT/Apache-2.0 | deterministic bin packer |
  | binpack2d | 1.0.1 | 2023-02-05 | MIT | port of Jylänki RectangleBinPack |
  | crunch | 0.5.3 | 2023-04-01 | MIT OR Apache-2.0 | sprite packer |
  | snugly | 0.2.0 | 2026-11-14 | MIT-0 | MaxRects + skyline + irregular shapes with holes |
  | bin-packing | 0.7.0 | 2026-12-13 | n/r | rect + irregular nesting |

  - Also found: smesh 0.2.7 (MPL-2.0, halfedge mesh based on pmp).
  - viewport-lib-lightbake 0.3.0 (GPL-3.0-only): UV1 unwrap + pack. Flag GPL.
  - No standalone LSCM / ABF crate other than uvunwrap / farthing. Searching "parameterization" returns only test-macro crates.
- Numbers: none.
- Route B: rectangle packers (bounding boxes of charts) are cost S. Only snugly / uvunwrap pack by shape. All OK except the GPL one.

#### G2-12 Jylänki, "A Thousand Ways to Pack the Bin" (rectangle bin packing survey) + RectangleBinPack
- Citation: J. Jylänki, "A Thousand Ways to Pack the Bin - A Practical Approach to Two-Dimensional Rectangle Bin Packing", 2010-02-27 (self-published PDF in repo). https://raw.githubusercontent.com/juj/RectangleBinPack/master/RectangleBinPack.pdf `[fetched]` (saved papers/jylanki_rectbinpack_2010.pdf); repo https://github.com/juj/RectangleBinPack `[source read: README]`.
- Code: "All the code is released to Public Domain" (README). C++: Shelf, Guillotine, MaxRects, Skyline. ~1,000 stars, last push 2023-09-25. Rust port: binpack2d (MIT).
- What it does: classifies and benchmarks heuristic rectangle packers, including on texture atlases, with 90° rotation.
- Measured (Sec. 4.5-5, p. 32-33; score = bins used, lower is better):
  - Offline: MAXRECTS-BSSF-BBF-GLOBAL best, 1.005 (1.068); MAXRECTS-BSSF-BBF-DESCSS 1.009 (1.087); SKYLINE-MW-WM-BFF-DESCSS 1.013 (1.090).
  - Online single bin: SKYLINE-BL-WM-BNF 1.392 (1.654) best.
  - Conclusion: "MAXRECTS algorithms perform the best"; GUILLOTINE is asymptotically faster but slightly worse; SHELF only for simplicity.
- Island count: n/a (packer).
- Route B: MaxRects-BSSF on chart bounding boxes is cost S in Rust (binpack2d). Public domain / MIT OK.

#### G2-13 Campen, Capouellez, Shen, Zhu, Panozzo, Zorin 2021: discrete conformal equivalence with boundary
- Citation: "Efficient and Robust Discrete Conformal Equivalence with Boundary", ACM TOG 40(6) (SIGGRAPH Asia 2021), DOI 10.1145/3478513.3480557, arXiv 2104.04614 (from search listing). Code README https://github.com/geometryprocessing/ConformalIdealDelaunay `[source read: README]`.
- Code: MIT (GitHub API). Last push 2023-11-16. Deps: libigl, spdlog, pybind11, boost (MPFR optional via CGAL). The follow-up `geometryprocessing/penner-optimization` is **GPL-3.0** (flag).
- What it does: computes a conformal metric with prescribed cone angles and boundary geodesic curvature. Ideal Delaunay flips make it reliable. Produces a single-chart (cut-to-disk) parameterisation given cones.
- Numbers: not read (README only).
- Island count on our meshes: 1 chart plus a cut graph through cones. It needs a cone/cut placement step, and the area distortion near cones is large for baking unless there are many cones.
- Route B: research-grade. Cost L to get a usable atlas (cones + cut + pack). Licence MIT OK. Not recommended for a first lane.

#### G2-14 MeshTailor: cutting seams via generative mesh traversal (2026)
- Citation: X. Ma, X. Yan, C. Zhang, H. Huang, "MeshTailor: Cutting Seams via Generative Mesh Traversal", arXiv 2603.27309v2 (20 May 2026). https://arxiv.org/html/2603.27309v2 `[fetched]`.
- Code: none found. Paper licence CC BY-NC-ND 4.0.
- What it does: an autoregressive pointer network walks seams vertex by vertex over the mesh graph (1-ring constrained), with a GraphSAGE + point-cloud encoder. Trained at ≤2,000 triangles; generalises to 800-2,800 (Fig. 11).
- Measured (Table 1, # charts / overall distortion):
  - TexVerse: Blender 48.9 / 1.182; xatlas 47.1 / 1.087; PartUV 16.2 / 1.134; MeshTailor 8.6 / 1.218.
  - GarmentCodeData: PartUV 5.2 is lower than MeshTailor's 10.4.
  - No runtime reported.
- Island count: few (~9). But the input size is ≤2.8k tris, below most of our band.
- Route B: not usable (no code, size cap). Licence: flag.

#### G2-15 MeshQuery: agentic seam planning (Adobe, 2026)
- Citation: M. Schouten, A. Roullier, É. Michel, R. Wiersma, A. Paris, T. Boubekeur, "MeshQuery: Agentic Seam Planning for UV Parameterization", arXiv 2610.02507 (1 Oct 2026). https://arxiv.org/html/2610.02507 `[fetched]`.
- Code: not stated.
- What it does: an LLM agent (Claude Opus 5 in Claude Code) writes seam-selection programs against a SQL mesh database and iterates on UV-quality feedback. Charts are flattened with LSCM / Min Stretch (ABF++ fallback) and packed in Blender.
- Measured (Table 1; charts / area distortion):

  | set | PartUV | xatlas (LSCM) | Blender Smart UV | MeshQuery |
  |---|---|---|---|---|
  | Substance-50 | 56.8 / 1.117 | 355.5 / 1.095 | 162.6 / 1.102 | 19.6 / 1.178 |
  | Toys4K-50 | 39.9 / 1.143 | 885.0 / 1.094 | 151.6 / 1.097 | 9.3 / 1.201 |

  Runtime ~11.8 min per mesh plus 2.6 min preprocessing. Meshes 61-330,640 polygons.
- Island count: very few, but at minutes per mesh.
- Route B: not usable for "seconds". Useful as an independent table: Smart UV gives 150-160 charts mean and xatlas 355-885 on asset sets.

#### G2-16 DreamUV: artist-like UV via end-to-end flow matching (2026)
- Citation: Q. Ruan, J. Lei, X. Du, X. Gao, "DreamUV: Unwrap Artist-like UV by End-to-End Flow Matching", arXiv 2606.22445 (21 Jun 2026). https://arxiv.org/html/2606.22445 `[fetched]`.
- Code: none found. Paper CC BY 4.0.
- What it does: a mesh-conditioned flow-matching model (118 M params, BASE) generates the UV layout directly, with boundary-weighted training and model-in-the-loop fine-tuning.
- Measured (Table 2, Lightspeed Games test set; Conf / Islands / Pack):
  - ABF++: 1.0517 / 1.00 / 0.488.
  - xatlas: 3.2621 / 2.53 / 0.594.
  - DreamUV-MITL: 6.6260 / 1.00 / 0.708.
  - Artist: 4.6906 / 1.00 / 0.787.
  - No time or face-count limit reported.
- Island count: 1 per (artist-segmented) part. The test-set meshes appear to be pre-split into parts.
- Route B: not usable (no code). Licence n/a.

#### G2-17 Zamani, Roy, Rampini: unsupervised parameterisation with semantic + visibility objectives (Autodesk, 2025/26)
- Citation: "Unsupervised Representation Learning for 3D Mesh Parameterization with Semantic and Visibility Objectives", arXiv 2509.25094v3 (27 Feb 2026). https://arxiv.org/html/2509.25094 `[fetched]` (first 100k chars).
- Code: https://github.com/AHHHZ975/Semantic-Visibility-UV-Param. **No LICENSE file** (GitHub API: no licence; contents README / Scripts / Utils). Paper CC BY-NC-SA 4.0. Flag.
- What it does: SDF-based semantic parts, each with a per-part cycle-mapping MLP, then grid packing. An ambient-occlusion-weighted seam loss pushes cuts into occluded areas.
- Measured (Table 1): OptCuts 240 s; FlexPara 2 s; ours visibility 2 s, semantic+visibility 15 s. Table 3 times: xatlas 12 s, Blender < 1 s. No chart counts.
- Island count: no evidence.
- Route B: no (no licence). The "seams into occluded regions" idea is reusable for our own chart cost.

#### G2-18 AssetGen (Meta, 2026): parallel xatlas chart segmentation in a production bake pipeline
- Citation: D. Wang, X. Xiang, ..., A. Vedaldi, R. Ranjan (Reality Labs, Meta), "AssetGen: Deployable 3D Asset Generation at Interactive Speed", arXiv 2605.26137 (22 May 2026). https://arxiv.org/html/2605.26137 `[fetched]` (Sec. 6.3-6.4).
- Code: none found for the parallel unwrap. It cites CuMesh (https://github.com/visualbruno/CuMesh, MIT per GitHub API, GPU chart segmentation by normal-cone edge collapse), which they rejected as too slow because it rebuilds the graph every round.
- What it does: the production route is simplify -> xatlas UV -> GPU normal bake. They parallelise xatlas segmentation:
  - recursive median-area spatial bisection;
  - an N-ring halo per partition;
  - xatlas segmentation per partition;
  - reconciliation and a pairwise merge pass ported from xatlas's merge rules (single-face absorption, quad absorption, enclosed chart, shared boundary, normal gate).
- Measured:
  - Table 3: serial xatlas 4.70 s vs parallel 2.56 s; human preference 51.9 % vs 48.1 % over 604 pairs.
  - Table 4 (50 assets, 5K faces, 1024², xatlas UVs): Blender bake 2,920 ms mean vs GPU 271 ms; baked normal error 9.89° vs 9.66°.
- Island count: not reported. The paper states segmentation (not LSCM or packing) dominates xatlas runtime.
- Route B: confirms that "xatlas + bake at 1024²" is a shipping recipe at ~5K-22K faces. The parallel trick is cost M if xatlas time becomes the bottleneck.

#### G2-19 FastAtlas: real-time compact atlases (2025)
- Citation: N. Vining, A. Majercik, F. Gu, T. Takikawa, T. Trusty, P. Lalonde, M. McGuire, A. Sheffer, "FastAtlas: Real-Time Compact Atlases for Texture Space Shading", arXiv 2502.17712. https://arxiv.org/abs/2502.17712 `[abstract only]`.
- Code: none linked.
- What it does: per-frame GPU chartification, parameterisation and packing with a constant texel-to-pixel ratio. Same group as TABI (already covered).
- Numbers: none in abstract.
- Route B: no code. Licence n/a.

#### G2-20 In-repo cross-check: the script's margin vs. island count (no new tool; recommendation input)
- Source: out/lod_v01/validate/step3_texel_diag.json (untracked, in the fymesher checkout) and scripts/bake/_blender_bake.py:377 `[source read]`.
- `smart_unwrap` calls `bpy.ops.uv.smart_project(angle_limit=66°, island_margin=max(0.002, 2*margin_px/size))` with Blender's default `margin_method='SCALED'` and no `area_weight`. Nothing welds vertices or sets shading/normals before export. This explains the flat-normal vertex split that inflated the reported island count (G2-01).
- uv_area numbers (Lincoln): 0.0543 / 0.1365 / 0.2712 at 1024 / 2048 / 4096 with the same 2,252 islands. Shuttle: 0.0013 / 0.005 / 0.0175 with 18,136 islands.
- Route B: cost S. Any unwrapper with ≤ a few hundred charts plus `margin_method='FRACTION'` (or xatlas `padding` in px) should lift uv_area by an order of magnitude at 1024 px. Not measured here.

### Blocked / not reached
- Castaño blog live URL (ludicon.com) HTTP 500; read via web.archive.org instead.
- Blender 3.6 release notes: WebFetch 403; read via curl with a browser UA.
- AssetGen PDF > 10 MB for WebFetch; read the arXiv HTML instead.
- Not checked:
  - PolyCube-style atlases beyond Box Cutter / AAAtlas (already covered).
  - "Packing irregular shapes" / no-fit-polygon papers.
  - UniTEX / TEXGen / OmniUV / UVReady / ParaPoint / SAMesh (search did not surface UV-specific code for them in the time spent).
  - The Campen 2021 paper body (README only).
  - FastAtlas and TABI full text.
- Not run: xatlas / uvunwrap on our Lincoln / Shuttle meshes. Neither is installed in .venv, and I did not install packages.

### Key answer
1. **Why Smart UV shatters our meshes** (source read, G2-01):
   - Smart UV picks K projection directions on the Gauss sphere and assigns each face to the nearest one by normal only. It projects without relaxation, and an island is a connected run of same-direction faces.
   - On curved or noisy remeshes the direction boundaries are ragged. Lincoln@25 % gives **2,252 islands (1,187 single-triangle)** and Shuttle@50 % **18,136 (9,428 single)**.
   - It is not 37,488 / 74,984. Those numbers count glTF vertex-index components, and the flat-shaded export (`routed.glb` has no normals) splits every face. Please correct the handback figure.
   - The texel loss comes from that fragmentation times a fixed 8 px SCALED margin: uv_area 0.054 -> 0.27 as the margin shrinks at the same island count.
   - `uv.unwrap` (ABF / LSCM / SLIM) cannot help alone. On a watertight mesh with no seams Blender drops the closed chart (`nboundaries == 0` -> failed).
2. **Cheapest ways to few large islands in seconds, permissive licence, ranked:**
   1. **xatlas via `pip install xatlas` (MIT)** in the bake script. Pass the routed mesh, set `ChartOptions.maxIterations` 2-4 and maybe a higher `maxCost`, and set `PackOptions.padding = 8, resolution = size`. Write UVs into the Blender mesh and bake. Cost S (≤ 1 day). Expect tens to hundreds of charts at 5-75k tris. Time: seconds (AssetGen 4.7 s serial on production assets). Rust later via xatlas-rs-v2 (MIT).
   2. **uvunwrap (pure Rust, MIT; also a PyPI wheel)**. xatlas-style growth plus merge of small charts, LSCM+ARAP, shape packing, `existing_uvs` repack. Self-reported 63 charts / 0.2-0.56 s on a 69K bunny. Native to a Rust tool. Cost S to trial, S-M to adopt. Risk: 2-month-old single-author crate.
   3. **farthing `uv::parameterize` / snugly (MIT-0)**. Self-reported 2-3× fewer charts than tuned xatlas at higher utilisation (0.67 vs 0.59) in ~0.1-0.5 s. Cost S-M. Note it is a competing LOD tool.
   - Fallback inside Blender only: Smart UV at angle_limit 80-89°, then `pack_islands(shape_method='CONCAVE', margin_method='FRACTION', margin=8/size)`. Cost S. This recovers gutter waste but not island count.
   - Higher-quality, slower option: Iso-charts (UVAtlas, MIT, archived; patent) bounds stretch with 6-38 charts at 40-150k faces, but took 17-287 s in 2004.

## 2b. Unwrappers in depth: commercial / DCC tools, learned 2024-2026, multi-layer UV practice (owner priority)


Collected 2026-12-13. Status tags: `[fetched]` = page fetched and read through WebFetch/curl; `[read]` = PDF downloaded and the relevant sections read; `[source read]` = source file read; `[abstract only]` = arXiv abstract only; `[search snippet]` = seen only in a search-engine summary, the page itself could not be fetched (treat as unverified).
PDFs saved: `papers/g2b_2606.10050.pdf`, `papers/g2b_2309.10329.pdf`, `papers/g2b_2611.16701.pdf` (about 25 MB).
These items were already collected and are not repeated: xatlas, UVAtlas, Blender, SeamGPT (= arXiv 2506.18017 "Auto-Regressive Surface Cutting"), ArtUV, DreamUV, SeamGen, SeamFlow, MeshQuery, PartUV, Zamani et al. (= arXiv 2509.25094), AAAtlas (= Liu et al. 2019 "Atlas refinement with bounded packing efficiency"), Box Cutter, FastAtlas, TABI.

---

### A. Commercial / DCC automatic unwrappers

#### G2b-01 Ministry of Flat (MoF)
- Source: Eskil Steenberg / Quel Solaar, product page, https://www.quelsolaar.com/ministry_of_flat `[fetched]`. CLI argument doc for v3.7.2 at https://zenmastersteam.github.io/Zen-UV/latest/MOF_Arguments: 404 on fetch, so the arguments are known only from a `[search snippet]`.
- Code / licence / price: closed-source C. Under the free licence you may unwrap for "hobby, academic, or commercial purposes" and sell the unwrapped meshes. The free licence does NOT allow redistributing the software, running it in the cloud, AI/ML training, or offering it as SaaS. Custom commercial licences are available, including "perpetual source licences" and inclusion in other software. Headless: yes, there is a command-line build for batch pipelines. Input is OBJ.
- Seam method / readable features: seams are fully automatic and placed "where they are best hidden". The page says it "think[s] like an artist" by detecting more than 20 topology types. It merges triangle pairs into quads. Islands are "intelligently rotated" for jagged lines, and it sometimes trades stretch to follow topology. Snippet-only CLI options: `-QUAD` (default TRUE), `-SEPARATE` (forces hard edges to be split, default FALSE), `-RESOLUTION` (gap sizing, default 1024), `-ASPECT`. Tested on 300 MB files. Runtime is "a few seconds" and roughly linear in mesh size.
- Numbers: none published.
- Verdict: UV0 STUDY ONLY / optional user-installed CALL. Its licence bans bundling and SaaS, so it cannot ship with fymesher, but it is the strongest closed "artist-like, zero-parameter" reference to benchmark against. Cost S to wire as an external OBJ round-trip.

#### G2b-02 Cinema 4D Automatic UV Unwrap (licensed MoF technology)
- Source: Maxon, https://help.maxon.net/c4d/2027/en-us/Content/html/TOOLAUTOUNWRAP-MDATA_MAINGROUP.html.md `[fetched]`. That Maxon licensed MoF for this tool (S22, 2020) is from a `[search snippet]` of maxon.net/en/article/ministry-of-flat.
- Code / licence / price: part of the commercial Cinema 4D. Headless use is not documented.
- Seam method / readable features: three modes. **Packed** is "most modern … recommended", gives the fewest islands, and recognises cylinders, cones and strip contours. **Cubic** groups faces by box orientation. **Angle** uses a 0-180° neighbour threshold. Packed mode also offers Stretch 0-0.5 (non-uniform fill), **Stack Identical Islands** and **Stack Mirrored Islands**. Other options: Gap Size in px and an aspect override.
- Numbers: none.
- Verdict: UV0 STUDY ONLY. Use it as a feature checklist (shape recognition for cylinders and strips, identical/mirrored stacking). Cost S.

#### G2b-03 RizomUV (Virtual Spaces app + C++ Library)
- Source: Rizom-Lab, https://www.rizomuv.com/c-library/ `[fetched]`, https://www.rizomuv.com/virtual-spaces/plans-prices/ `[fetched]`, https://www.rizomuv.com/real-space/ `[fetched]`. Mosaic hung in the Houdini bridge in 2019 (SideFX forum topic 70688, `[search snippet]`).
- Code / licence / price: closed source. Indie (revenue under €100k) is €149.90 perpetual or €14.90/month rent-to-own. Pro is €34.90/month node-locked or per floating token. The **C++ Library** is priced as an annual entry fee plus seats or tokens, by quote only. In-house use is described as straightforward; commercial integration needs a separate agreement. Runs on Windows 10/11 and Linux (RHEL 8.6+, Rocky 9+). Real Space lists Python scripting, a "headless mode" (which "requires a graphical session"), and RizomUVLink.
- Seam method / readable features: the library has automatic segmentation modes **Stretch Limiter, Single-Cut, Mosaic, Sharpest Angles, Box, Handle Cutter, Smooth**. They "can be combined to cut your mesh in a single API call". Unfold works with or without overlaps or flips and supports edge/point constraints and weight-map pinning. Optimize is a stretch reducer. The packer runs on GPU (CUDA) and multithreaded CPU and supports grouping, locking and stacking. Texel density can be driven by an AO map. Also offered: similar-island detection, alignments, hot-spotting, "Unwrap with Constraints". Users report meshes above 10 M polygons.
- Numbers: none (marketing only: "minimal island count and minimal distortion").
- Verdict: UV0 STUDY ONLY. The combinable seam-mode list is the best published taxonomy of auto-seam strategies to copy; a commercial SDK is not compatible with an MIT/Apache deliverable. Cost L to license, S to copy the taxonomy.

#### G2b-04 Unwrella-IO (3d-io)
- Source: 80.lv, https://80.lv/articles/new-uv-unwrapping-tool-unwrella-io-released (2025-03-05) `[fetched]`. The cgchannel 2025-03 article returned 403, and https://www.3d-io.com/unwrella-io/ returned 404. The UV-Packer engine, texel density, "thousands of clusters / millions of polygons" and free UnwrellaConnect for Blender are from a `[search snippet]`.
- Code / licence / price: closed source, Windows standalone, "permanent license: no subscriptions". No CLI is documented in what was fetched.
- Seam method / readable features: "preset modes for hard-surface and organic models", "mosaic unwrapping for 3D scans", and adjustable key parameters (not named).
- Numbers: none.
- Verdict: SKIP; no documented algorithm or headless path. Cost n/a.

#### G2b-05 SideFX Labs Auto UV SOP (+ Houdini UV Autoseam)
- Source: SideFX, `help/nodes/sop/labs--autouv-1.0.txt` in github.com/sideeffects/SideFXLabs (Development branch) `[source read]`. LICENSE.md `[source read]`. The HDK `SOP_UVAutoseam` page is `[search snippet]` (boilerplate only).
- Code / licence / price: the Labs repo is BSD-style ("Redistribution and use … permitted", no-endorsement clause). The tool ships as an HDA that needs Houdini (Houdini Engine/hython) to run. Headless only through Houdini.
- Seam method / readable features: four seam methods. **Shortest Path** finds high-curvature points and joins them by shortest paths, with a Convex Multiplier "for hard-surface" and an Occlusion Multiplier that biases seams toward high AO "for organic". **Cluster** groups faces by position and normal, with a fixed island count. **Angle Based** uses a normal threshold. **Curvature Based** starts from small "grain" seed islands and merges them, with Merge Threshold 0..1 "centering around 0.5". Flatten uses Spectral (SCP, the default, "faster, more robust") or ABF ("may not always solve, higher quality"). Also: Merge Small Islands + cutoff, Optimize UV Border, layout with rotation step.
- Numbers: none. The forum reports Shortest Path as "completely unusable" in some cases (`[search snippet]`).
- Verdict: UV0 PORT the ideas, not the code. "AO-biased seam cost" and "grain merge with a single 0..1 knob" are cheap, readable-friendly heuristics to fold into fymesher's seam cost. Cost S-M.

#### G2b-06 Maya Auto Seams (Unfold3D lineage)
- Source: Autodesk Maya help, https://help.autodesk.com/cloudhelp/ENU/MayaCRE-Modeling/files/GUID-461CA58E-E485-4F0F-AE45-1DE077C664AB.htm `[fetched]`.
- Code / licence / price: commercial Maya; scriptable through mayapy (not documented on this page).
- Seam method / readable features: "default algorithm" or "along all hard edges". Shell Splitting Tolerance ("0 prevents the creation of new shells"). Connect Holes (default on). Refuses non-manifold input unless Cleanup runs first.
- Numbers: none.
- Verdict: SKIP. The algorithm is undocumented. The only takeaway is the "hard edges as seams" toggle, which fymesher should expose too. Cost S.

#### G2b-07 Adobe Substance 3D Painter auto-unwrap on import
- Source: Adobe, https://experienceleague.adobe.com/en/docs/substance-3d-painter/using/features/automatic-uv-unwrapping `[fetched]` (first 100k chars).
- Code / licence / price: commercial. Painter has a Python API, but headless unwrap is not documented on this page.
- Seam method / readable features: the algorithm is undocumented. Options: Seams / UV islands / Packing, each "Generate missing data" or "Recompute all". Margin None, 0.2 % (default), 0.5 % or 1 %. Island orientation "Unconstrained" (default) or "Align with 3D mesh". Max UV tiles. "Avoid elongated UV islands", which splits long islands. Known limits stated by Adobe: texel ratio "can be non-uniform or highly distorted within one island", islands can be "very elongated", and high-poly meshes "can take a long time".
- Numbers: none.
- Verdict: SKIP. Adobe's own limitation list (elongated islands, non-uniform texel ratio) is a ready-made list of failure modes fymesher's UV0 must beat. Cost n/a.

#### G2b-08 Unreal Engine AutoUV — PatchBuilder (`FPatchBasedMeshUVGenerator`), UVAtlas, XAtlas
- Source: Epic, UV Editor docs https://dev.epicgames.com/documentation/en-us/unreal-engine/uv-editor-in-unreal-engine `[fetched]`. The API class page https://dev.epicgames.com/documentation/unreal-engine/API/Plugins/DynamicMesh/FPatchBasedMeshUVGenerator rendered empty on fetch, so the member list is from a `[search snippet]`. The Python `GenerateStaticMeshLODProcess_UVSettings_PatchBuilder` page returned 403.
- Code / licence / price: the source is in the UE GeometryProcessing/DynamicMesh plugins under the Unreal EULA (registration required, not permissive). It is scriptable through editor Python and Geometry Script.
- Seam method / readable features: PatchBuilder is "the default option built in-engine" and "supports large models, such as Nanite". Snippet description: it decomposes the mesh into many small patches (`TargetPatchCount`, `MinPatchSize`), then region-merges them into islands under `MergingThreshold` (stretch), `CompactnessThreshold` and `MaxNormalDeviationDeg`, with an optional `GroupConstraint` so islands respect PolyGroup borders. `bAutoPack` and `PackingTextureResolution` control packing. In the docs, UVAtlas is "for organic objects … does not work on Linux" and XAtlas is "designed for light maps and mechanical meshes". The Layout tool offers Stack, Repack and Allow Flips.
- Numbers: none.
- Verdict: UV0 PORT the idea (cost M). "Over-segment into patches, then greedy region-merge under stretch, compactness and normal-deviation caps, optionally constrained to user groups" is a clean, scalable baseline. fymesher can feed its own feature-line or material groups as the `GroupConstraint` equivalent.

#### G2b-09 Unity Asset Transformer (ex-Pixyz): segmentMesh → unwrapUV → repackUV
- Source: Unity, https://docs.unity.com/en-us/asset-transformer-sdk/2025.7/manual/functions/segmentmesh `[fetched]` and https://docs.unity.com/en-us/asset-transformer-sdk/2026.4/manual/functions/unwrap-uv `[fetched]`.
- Code / licence / price: commercial SDK with a Python API, headless.
- Seam method / readable features: **segmentMesh** is documented step by step. (1) Tag sharp edges above a threshold. (2) Grow feature curves by depth-first search, keeping curves that "remain sharp on average" and reach a minimum length. (3) Compute a distance field from each face to the nearest feature curve, and take local maxima within radius R as seeds. (4) Grow clusters from the seeds in order of highest distance, merging two clusters "if they meet close by their seeds". (5) Clusters with a low border-to-surface ratio ("sock shape") get an extra seed-to-border cut. The output is "lines of interest", which become seams in `unwrapUV(createSeamsFromLoI=True)`. Unwrap solvers: Isometric (ARAP) or Conformal (ABF++). `unwrapUV` does not pack; `repackUV` packs (iterations and resolution parameters).
- Numbers: none.
- Verdict: UV0 PORT (cost M). This is the most fully documented commercial seam algorithm found. Feature curves plus a distance-field watershed with a "sock cut" fits hard-surface low-poly output well, and every step is reimplementable from the description.

#### G2b-10 Simplygon Parameterizer / ChartAggregator
- Source: Microsoft Simplygon, https://documentation.simplygon.com/api/tools/parameterizer.html `[fetched]`. ChartAggregatorSettings (SDK 9.0-10.4) is from a `[search snippet]`.
- Code / licence / price: commercial SDK, headless.
- Seam method / readable features: the Parameterizer "unwraps a whole new set of unique UVs based on the connectivity of the geometry". Its only documented knob is max stretch (higher gives larger charts) plus gutter. ChartAggregator re-packs existing charts from a source texcoord into a new atlas (snippet). Its options: keep relative texel density (`TextureSizeProportions` default), `LockUVRotation`, `SeparateOverlappingCharts`, `SplitMirroredCharts`.
- Numbers: none.
- Verdict: UV1 STUDY ONLY. ChartAggregator is the industrial "repack UV0 charts into a unique UV1" pattern, with explicit handling of overlapping and mirrored charts, which fymesher's UV1 must also do. Cost S.

#### G2b-11 RapidCompact / RapidPipeline (DGG)
- Source: https://docs.rapidpipeline.com/docs/componentDocs/actions/3d-processor-actions `[fetched]` (first 100k chars). The old CLI unwrap pages (rapidcompact.com/doc/cli/v04-v06/Unwrap) now 301-redirect to the docs root. Method list is from a `[search snippet]`.
- Code / licence / price: commercial CLI (`rpdx`) and cloud; headless.
- Seam method / readable features: per the snippet, `unwrapping:method` ∈ {isometric (default), forwardBijective, fixedBoundary, fastConformal, conformal}, plus `unwrapping:cutOverlappingPieces` and `unwrapping:maxAngleErrorDeg` (114 in v06). The v05 table says fixedBoundary is "very fast/high stretch" and forwardBijective is "slow/low stretch, no overlaps". The fetched docs add "Paintable Single Atlas", where UVs are "created through cube Unwrapping (Box Mapping) and atlas packing".
- Numbers: none.
- Verdict: SKIP. The only idea worth keeping is the bijective-by-construction fallback when overlaps are forbidden (UV1).

#### G2b-12 3D-Coat, InstaLOD, Meshy, Tripo — not documented enough
- 3D-Coat docs (https://3dcoat.com/documentation/library/uv/) were seen only as a `[search snippet]`: "3DCoat will try to guess best where the seams should be". No algorithm or numbers. InstaLOD: no public UV-unwrap documentation found. Meshy and Tripo: nothing on their production unwrappers beyond SeamFlow (already collected). Verdict: SKIP.

### B. Research / open pipelines 2023-2026 not on the done list

#### G2b-13 Hunyuan3D-2 / 2.1 texture pipeline UV step = plain xatlas
- Source: Tencent, `hy3dpaint/utils/uvwrap_utils.py`, https://huggingface.co/spaces/tencent/Hunyuan3D-2.1/raw/main/hy3dpaint/utils/uvwrap_utils.py `[source read]`.
- Code / licence: "TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT" header.
- Method: `xatlas.parametrize(mesh.vertices, mesh.faces)` with default options, after concatenating a trimesh Scene. Guard: more than 500,000,000 faces raises an error.
- Numbers: none.
- Verdict: SKIP. This confirms that the open generators ship default-xatlas UVs, which is the bar fymesher's UV1 already clears by calling xatlas.

#### G2b-14 Hunyuan3D Studio — SeamGPT section: professional-artist user study
- Source: Tencent Hunyuan3D team, "Hunyuan3D Studio: End-to-End AI Pipeline for Game-Ready 3D Asset Generation", arXiv 2509.12815 (2025), https://arxiv.org/pdf/2509.12815 `[read]` (§7 "Semantic UV").
- Code / licence: SeamGPT weights are not found in this paper. Method is already collected under SeamGPT.
- Seam → UV recipe: snap predicted seam points to the nearest vertices, connect them by shortest geodesic edge paths, duplicate vertices to cut, then run **Blender's Minimum Stretch** (SLIM) to flatten.
- Numbers: Table 4 (FAM benchmark) and Table 5 (Toys4K, artist-made non-manifold meshes) report average conformal face distortion. Toys4K avg: xatlas 1.98, Nuvo 12.63, FAM 8.52, **SeamGPT 1.95**. Table 6 is a **user study with 20 professional 3D artists** on a 5-point scale. Avg Boundary/Editability: xatlas 3.30/3.09, Nuvo 1.30/1.32, FAM 1.88/1.63, Edge-CLS 3.09/2.77, **SeamGPT 4.00/4.02**. On the hard-surface Fandisk, xatlas wins on boundary quality (4.42 vs 4.37) and editability (4.42 vs 4.32).
- Verdict: STUDY ONLY. This is the protocol to copy for a fymesher artist panel (two 1-5 scales: boundary quality, editability). Note that no artist-made UV was included as a reference arm, so it is not superhuman evidence.

#### G2b-15 Learning-based 2D Irregular Shape Packing (Yang, Pan, Li, Wu, Gao)
- Source: ACM TOG 42(6) (SIGGRAPH Asia 2023), arXiv 2309.10329, `papers/g2b_2309.10329.pdf` `[read]`.
- Code / licence: no code URL found in the paper text.
- Method: reinforcement-learned low-level placement of H=4 patches into near-rectangular "super-patches", a learned high-level selector, then bin-packing, joint optimisation and scanline hole filling. Rotation search included.
- Numbers (Table 1, avg packing ratio). Building: xatlas 0.670, NFP 0.707, ours 0.827. Object: xatlas 0.588, ours 0.687. General: xatlas 0.688, ours 0.776. With fixed aspect 1: 0.801 / 0.680 / 0.757. Runtime (General): xatlas 1.81 s, Sander 2003 33.52 s, NFP 93.62 s, ours 37.76 s (Python hole-filler). 784 charts: xatlas 4.68 s vs ours 278.87 s.
- Verdict: UV1 STUDY ONLY. It gives a quantified ceiling: +5-10 points of packing ratio over xatlas are available. The non-learned part (group into near-rectangles, then bin-pack) is PORTable, at M cost.

#### G2b-16 Continuous Neural Reparameterization for Fixed-Chart UV Repair (Salehi)
- Source: arXiv 2606.10050 (2026), `papers/g2b_2606.10050.pdf` `[read]`. Code: https://github.com/01C-Amara/NeuralUVAtlas (GitHub API: MIT, Python) `[fetched]`.
- Method: per chart, an untrained SIREN maps Laplace-Beltrami spectral features to UV. It uses a Tutte warm-up, symmetric Dirichlet with a C² determinant extension, and an injectivity barrier, with validity-checked retry and fallback (PCA or per-face). A separate **Rust atlas implementation** handles large-scale routing and packing. It is not cutting: charts are supplied.
- Numbers. Table 5 (Thingi10K, xatlas-cut charts): 280/287 valid on small charts, 42/47 on stratified 1K-197K-face charts (mean 48.7 s each). Table 7/8 (25 generated Amara assets): **Blender Smart UV Project leaves 246 flipped UV triangles across 11/25 assets** (0.020 %), and Blender Angle Based and Conformal leave 162 and 146 flips. Only 52.1 % of faces were disk-like enough for the neural solver; 47.9 % went to fallback. Table 9: Rust run on 1,000 assets / 48.5 M faces, 0 flips, median 11.37 s.
- Verdict: STUDY ONLY. It is too slow for the default path, but it gives the validation-first pattern (check every chart for flips; route failures to a guaranteed-valid fallback) and evidence that Blender Smart UV is not flip-free on generated meshes. That is a cheap win fymesher can claim. Cost S for the validate-and-fallback idea.

#### G2b-17 Sprint3D — GPU single-pass chart segmentation replacing xatlas
- Source: Kuno et al., arXiv 2611.16701 (2026), `papers/g2b_2611.16701.pdf` `[read]`. Code: https://github.com/AlayaLab/sprint3d (GitHub API licence: NOASSERTION).
- Method: in the profiled Pixal3D pipeline, post-processing took 85 % of wall time, "most of it in CPU-based UV unwrapping" (xatlas). The replacement assigns each face the nearest of a fixed set of directions (SF3D-style box projection), takes connected components as charts (FastAtlas-style), merges or cuts them by size, applies a per-chart projection, and uses a GPU row packer (FastAtlas/TABI).
- Numbers: Fig. 3, one validation object. Base xatlas: 25,561 charts, 66 % covered. 16-tile xatlas: 20,243 charts, 37 %. GPU segmentation: **3,947 charts, 58 %**. Removing the CPU unwrap saved 30.5 s per asset. End-to-end time per asset went from 133 s to 4.05 s.
- Verdict: UV1 STUDY ONLY. It shows that on dense generated meshes, xatlas output is "25 k charts". Fymesher's low-poly output avoids this regime, but the projection-plus-connected-components path is a sensible fast fallback for UV1 on dense inputs. Cost S.

#### G2b-18 Cyc3D — a UV quality score for generated assets
- Source: Liwen Zhang, arXiv 2608.28080 (2026) `[read]` (§UV Parameterization Quality).
- Method: UVScore = Φ(occupancy, effective utilisation discounted by padding from fragmentation, 1 − seam ratio). The seam ratio is the fraction of mesh edges that introduce a UV discontinuity. Applied to 95 objects and five image-to-3D systems.
- Numbers: per-system UV scores are in its table (not transcribed). The aggregation Φ is not given explicitly in the snippet read.
- Verdict: STUDY ONLY. It is a ready-made scalar for fymesher's UV report. Seam ratio, occupancy and effective utilisation are trivial to compute. Cost S.

#### G2b-19 "Is This 3D Asset Usable?" — Diagnostic Rendered Evidence (Zawar, Kim)
- Source: arXiv 2611.04102 (2026) `[abstract only]`, plus a skim of the results table in the PDF.
- Method: frozen-ViT classifiers on beauty, wireframe and **UV-seam-plus-wireframe** renders, trained on human keep/reject labels.
- Numbers: 86.36 % balanced accuracy and 88.32 % bad-asset recall on 1,234 TexVerse assets. The UV-seam+wire pass alone scores highest among single passes (≈84.6-85.9 in its ablation table).
- Verdict: STUDY ONLY. This is a possible automatic "would an artist reject this UV?" judge for regression tests, though not open-weight as far as found. Cost M.

#### G2b-20 Human-in-the-Loop Atlas-Based 3D Asset Segmentation (Kühn et al.)
- Source: arXiv 2606.17824 (2026) `[abstract only]`. Code: https://github.com/saptarshineil/ai_assisted_atlas_segmentation (no licence reported by the GitHub API).
- Method: SAM 2 masks on greedy-set-cover views, back-projected into an existing UV atlas. It does not unwrap.
- Verdict: SKIP for unwrapping.

### C. "Superhuman" evidence (new items only; see also the collected Shay/Solomon/Stein benchmark, ArtUV, DreamUV, SeamFlow)
- G2b-14 is the only new item with professional artists: 20 artists, SeamGPT 4.00/4.02 vs xatlas 3.30/3.09 out of 5. It has **no artist-UV arm**, so it shows "better than xatlas", not "better than artists". On a CAD part (Fandisk), xatlas was rated slightly higher than SeamGPT.
- A search summary (DreamUV Table 2 and ArtUV Table 1, both already collected; not re-read here) says: optimisation baselines (ABF/xatlas) reach lower distortion than artist UVs but lose on packing and boundary rectilinearity; ArtUV claims to "slightly surpass" manual artist adjustments on distortion. Verify this against those entries.
- No new source found that beats artist UVs on seam length, chart count, packing and preference at the same time.

### D. Multi-layer UV practice (UV0 readable + UV1 unique/packed)

#### G2b-21 Unity Asset Transformer "Recommended UV Pipeline" — UV0 tileable + UV1 bake in one script
- Source: https://docs.unity.com/en-us/asset-transformer-sdk/2025.7/manual/functions/uv-pipeline `[fetched]`.
- Content: an explicit two-channel contract. UV0 (tileable): "seams are noticeable", texture size must match UV size, any range, overlaps OK. UV1 (baking): [0,1], overlaps forbidden, distortion "driven by importance area". B-Rep recipe: tessellate with `ConformalScaledUV` into UV0; `copyUV` 0→1; visibility → polygon weights; **`mergeUVIslandsAffine(channel 0, TRSOnly, usePolygonsWeights, rotationStep=90)`**, which merges seams where they are most visible and keeps axis alignment; `resizeUVsToTextureSize` on UV0 (real-world mm); **repack UV1 from the *unmerged* copy**, because "merged islands are elongated and pack poorly"; `normalizeUV(uniform=False)` on UV1; bake AO and normals into UV1.
- Verdict: UV0+UV1 PORT the structure (cost S-M). This is the closest published analogue of the fymesher plan. Two rules to copy: UV1 should be derived from the pre-merge segmentation, not from the readable UV0 islands; and UV0 merging should be visibility-weighted, with 90° rotation steps.

#### G2b-22 Unreal Engine lightmap UV — generated into channel 1 by repacking channel 0
- Source: https://dev.epicgames.com/documentation/en-us/unreal-engine/generating-lightmap-uvs-in-unreal-engine `[fetched]`.
- Content: Source Lightmap Index (usually 0) → Destination Lightmap Index (import default UV channel 1). "UE5 will not split UV chart edges to create separate UV islands." Charts are normalised to equal density, then packed with padding set by Min Lightmap Resolution (a power of 2, ≤ the mesh's Lightmap Resolution). The quality of UV1 depends on how well UV0's charts are broken up.
- Verdict: UV1 = repack of UV0 charts at uniform density with resolution-aware padding. fymesher should write UV1 to the same contract. Cost S.

#### G2b-23 Unity "Generate Lightmap UVs" → Mesh.uv2 ("UV1")
- Source: https://docs.unity.com/en-us/engine/current/manual/lighting-overview/direct-and-indirect-lighting/lightmapping/lighting-gi-uvs/generating-lightmapping-uvs and …/lighting-gi-uvs/reference `[fetched]`.
- Content: output goes to `Mesh.uv2`, "also called 'UV1'". Defaults: Hard Angle 88°, Angle Error 8 %, Area Error 15 %, Pack Margin 4 px at 1024² (range 1-64). Margin Method Calculate derives the margin from Min Lightmap Resolution and Min Object Scale.
- Verdict: UV1 acceptance defaults to mirror. These are the numbers Unity users expect. Cost S.

#### G2b-24 Godot — UV2 on import via xatlas
- Source: https://docs.godotengine.org/en/stable/tutorials/3d/global_illumination/using_lightmap_gi.html `[fetched]`. Godot source `modules/xatlas_unwrap/register_types.cpp` (MIT) `[source read]`.
- Content: Light Baking = Static Lightmaps generates UV2 on import. Lightmap Texel Size defaults to 0.2. Cached in `*.unwrap_cache`, which the docs recommend committing to version control. Source settings: `chart_options.fixWinding=true`, `pack_options.padding=1`, `maxChartSize=4094`, `blockAlign=true`, `texelsPerUnit=1/texel_size`.
- Verdict: UV1 CALL-equivalent. fymesher already has xatlas, and these are proven engine defaults to reuse. Cost S.

#### G2b-25 glTF 2.0 — TEXCOORD_1 is a first-class second UV set
- Source: Khronos glTF 2.0 spec, https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html `[fetched]`.
- Content: "Client implementations SHOULD support at least two texture coordinate sets". Every textureInfo (including `occlusionTexture`, `normalTexture`, base colour) has `texCoord` (default 0), which selects `TEXCOORD_<n>`, and "a mesh primitive MUST have the corresponding" attribute. The spec example puts base colour, metal-roughness and normal on `texCoord: 1`.
- Verdict: output contract. Write UV0 = readable (`TEXCOORD_0`) and UV1 = packed unique (`TEXCOORD_1`), and point occlusion (or any baked map) at `texCoord: 1`. Fully portable. Cost S.

---

### Blocked / not reached
- RizomUV online docs: docs.rizom-lab.com does not resolve, and the per-mode descriptions (what "Mosaic" or "Box" do internally) are not public. The Lua/Python command reference was not reached.
- Ministry of Flat CLI argument page (zenmastersteam.github.io/Zen-UV/…/MOF_Arguments): 404. Arguments are known only from a search snippet.
- Unreal `FPatchBasedMeshUVGenerator` API page rendered empty, the Python API page returned 403, and the UE source needs an Epic account. PatchBuilder parameters are from a search snippet only.
- Unwrella-IO: the official page returned 404 and cgchannel returned 403. Only 80.lv was read.
- RapidPipeline: the old unwrap CLI pages redirect, and the current settings page returned 404. The method list is from a snippet.
- InstaLOD UV docs, 3D-Coat auto-seam algorithm, Simplygon full Parameterizer settings page, Meshy/Tripo production unwrappers: not found.
- OpenReview PDF 9094d407… (an anonymous UV submission surfaced by search) is served as HTML, not a PDF. Unread.
- No SIGGRAPH 2026 (main conference) UV paper surfaced beyond the already-collected list.

### Key answer
1. **UV0 (readable), ranked by what fymesher can actually ship (MIT/Apache, headless):**
   - (a) PORT the Pixyz segmentMesh scheme (G2b-09): sharp feature curves, distance-field seeds, watershed growth, and a "sock cut" for low border-to-area clusters.
   - (b) Add the Unreal PatchBuilder region-merge caps (G2b-08: stretch, compactness, normal deviation, group constraint).
   - (c) Flatten with ABF/SLIM, then do the Pixyz visibility-weighted affine merge with 90° rotation steps (G2b-21).
   - (d) Add Labs AutoUV's AO-biased seam cost (G2b-05) and C4D/Rizom-style cylinder/strip recognition plus identical/mirrored stacking (G2b-02, G2b-03).
   - Learned seam models (SeamGPT/SeamFlow, collected elsewhere) remain optional, Python-side.
2. **UV0 external references to benchmark against (not shippable):** Ministry of Flat CLI (free for commercial unwraps but no redistribution or SaaS), RizomUV C++ SDK (paid), and Blender SLIM (GPL, call-only).
3. **UV1 (packed), ranked:**
   - (a) Repack the *pre-merge* UV0 charts at uniform density into [0,1], with resolution-aware padding (G2b-21 and G2b-22 contract; Unity defaults G2b-23).
   - (b) xatlas with Godot's lightmap settings (G2b-24) as the default packer.
   - (c) Optional near-rectangle super-patch grouping, worth up to +5-10 points of packing ratio over xatlas (G2b-15: 0.688 → 0.776 avg).
   - (d) For dense inputs only, a projection-plus-connected-components fast path (G2b-17).
   - Always validate for flips and route failures to a guaranteed-valid fallback (G2b-16: Blender Smart UV leaves 246 flips on 11/25 generated assets).
4. **Output:** glTF `TEXCOORD_0` = UV0 and `TEXCOORD_1` = UV1, with baked maps using `texCoord: 1` (G2b-25).
5. **What "superhuman" should mean, in numbers, on the Shay/Solomon/Stein artist-UV benchmark (collected) plus a Toys4K-style artist set:**
   - Against the artist's own UV of the same mesh, at the same time: distortion ≤ artist (SeamGPT-class tools already reach about 1.95 avg conformal on Toys4K vs xatlas 1.98); chart count ≤ artist; seam ratio ≤ artist; and UV1 packing ratio ≥ artist, which artists beat optimisers on per DreamUV (not re-verified here).
   - Plus a panel of professional artists rating Boundary and Editability on the Hunyuan3D-Studio 5-point protocol ≥ the artist-made arm. Best published so far: 4.00/4.02, but with no artist arm.
6. **The gap no tool fills:** no available unwrapper combines artist-like seams, rectilinear and straightened islands with 90° alignment, symmetry and stacking, a guaranteed flip-free result, a permissive licence with headless use, and both a readable UV0 and a packed UV1 in one step. Pixyz comes closest in pipeline shape but is commercial and CAD-oriented. The learned seam models are Python/GPU, and none is evaluated against an artist arm on all of these metrics together.

## 3. UV transfer through simplification and atlas-free textures (route C)


Collector G3, 2026-12-13. Every URL below was fetched in this session. PDFs copied to `papers/` where < 20 MB.
Correction to the brief: "Surface Multigrid via Intrinsic Prolongation" is by Liu, Zhang, **Ben-Chen, Jacobson** (SIGGRAPH 2021),
not Liu/Zhang/Chien/Solomon/Bommes (checked on the arXiv PDF title page).

---

#### G3-01 MAPS: multiresolution adaptive parameterization of surfaces
- Citation: A. W. F. Lee, W. Sweldens, P. Schröder, L. Cowsar, D. Dobkin, "MAPS: Multiresolution Adaptive Parameterization of Surfaces", SIGGRAPH 1998. https://multires.caltech.edu/pubs/maps.pdf `[fetched]` (papers/lee1998_maps.pdf)
- Code: none found.
- What it does: removes vertices one at a time (DK hierarchy); after each removal the 1-ring is flattened with a conformal map (z^a) and the removed vertex is assigned barycentric coordinates in a coarse triangle. Composing these gives a bijection from the input to the coarse base mesh. Needs a manifold mesh. Point location uses Brown and Faigle; triangles can flip and are fixed afterwards (Sec. 2–3).
- Numbers: Table 1, p. 9: hierarchy creation took 18 s for 11,776 triangles, 23 s for 12,946, 160 s for 100,000 and 163 s for 96,966. All on a 200 MHz PentiumPro.
- Route C: this is where "store each removed vertex's barycentric position in the coarse mesh" comes from, the map that route C needs. MAPS uses it to remesh, not to keep texture coordinates. Charts and seams are not handled (only user "feature" constraints).
- Rust cost: M. A conformal 1-ring flattening plus a barycentric record per removed vertex fits into an edge-collapse loop. Handling non-manifold input and seams is the hard part.

#### G3-02 Successive mappings (Cohen, Manocha, Olano 1997)
- Citation: J. Cohen, D. Manocha, M. Olano, "Simplifying Polygonal Models Using Successive Mappings", IEEE Visualization 1997, DOI 10.1109/VISUAL.1997.663908. https://userpages.cs.umbc.edu/olano/papers/succ_map.pdf `[fetched]` (papers/cohen1997_successive_mappings.pdf)
- Code: none found.
- What it does: for each edge collapse it finds a plane onto which the local neighbourhood projects one-to-one (Sec. 4.1). It places the new vertex in that plane and keeps a piecewise-linear map between the levels. Sec. 5.2: "We use linear interpolation to find texture coordinates for the corresponding point on the old surface, and assign these coordinates to the generated vertex". The authors note "there can still be some sliding of the texture".
- Numbers: Table 1, p. 6: building a full progressive mesh took 9:05 min (bunny, 69,451 triangles), 10:53 (torus, 79,202), 8:52 (lion, 49 parts, 86,844) and 6:55 (Bronco, 339 parts, 74,308) on an HP 735/125. Sec. 7.1: the bunny reaches 129 triangles without self-intersection, against about 500 with simplification envelopes.
- Route C: this is the original "inherit UVs through the collapse map" idea: the new vertex reads its UV from the mapped point on the previous level. It is per-vertex only, with no handling of triangles that cross a chart.
- Rust cost: S–M. Projecting the 1-ring onto a plane and interpolating barycentrically is simple. A planar projection is not always valid (Sec. 4.1.2 searches for a direction), and fallback rules are needed.

#### G3-03 Appearance-preserving simplification (texture deviation)
- Citation: J. Cohen, M. Olano, D. Manocha, "Appearance-Preserving Simplification", SIGGRAPH 1998. https://userpages.cs.umbc.edu/olano/papers/aps/APSlossy.pdf `[fetched]` (already in papers/cohen1998_aps.pdf)
- Code: none found.
- What it does: defines texture deviation as T_i(X) = ||X − F0⁻¹(F_i(X))|| (Eq. 2, Sec. 6). This is the 3D distance from a point on the simplified mesh to the input point that has the same UV. The bound is kept per collapse through mapping cells in the texture plane. Sec. 4.1: "The triangles of the simplified surface must each lie in a single patch". Sec. 6.2 limits where the new vertex may go when a collapse touches a patch border (it must stay on the border or at the corner, and collapses spanning two borders are refused).
- Numbers: Table 1, p. 5: 4.4 min (torus, 1 patch, 44,252 triangles), 7.4 min (lion, 49 patches, 86,844) and 190 min (armadillo, 102 patches, 2,040,000), on a MIPS R10000.
- Route C: this is route A, because borders are locked. The texture-deviation metric is still the right acceptance test for route C: after inheriting UVs, sample points on each output triangle and check the APS deviation.
- Rust cost: S for a sampled (not conservative) deviation check on output triangles, using the existing BVH. M for the exact bound with mapping cells.

#### G3-04 Texture mapping progressive meshes (chart compliance)
- Citation: P. V. Sander, J. Snyder, S. J. Gortler, H. Hoppe, "Texture Mapping Progressive Meshes", SIGGRAPH 2001. https://hhoppe.com/tmpm.pdf `[fetched]` (already in papers/sander2001_tmpm.pdf)
- Code: none found.
- What it does: Sec. 4 states two constraints: "(1) mesh faces cannot span more than one chart, since it is impractical to specify and render disjoint pieces of texture over any single triangle. (2) chart boundaries must be straight in the parametric domain". Sec. 4.4 refuses any collapse that moves a chart-corner or chart-boundary vertex off its chart. The parametrisation is then re-optimised over the whole PM sequence for stretch and deviation.
- Numbers: Table 1, p. 6: base meshes of 230–470 faces from inputs of 43,866–96,956 faces with 60–120 charts. Texture efficiency is 0.40–0.56 and packing efficiency 0.62–0.70.
- Route C: this is route A with chart boundaries straightened first, and it shows the price: about 60–120 charts allow roughly 230–470 faces at the coarsest level. Constraint (1) is exactly the condition route C has to restore afterwards, by cutting straddling triangles.
- Rust cost: L. It needs a chart partition, boundary straightening and stretch optimisation. Not recommended.

#### G3-05 Neural Subdivision: successive self-parameterization (SSP)
- Citation: H.-T. D. Liu, V. G. Kim, S. Chaudhuri, N. Aigerman, A. Jacobson, "Neural Subdivision", ACM TOG 39(4) (SIGGRAPH 2020). arXiv 2005.01819 https://arxiv.org/pdf/2005.01819 `[fetched]` (papers/liu2020_neural_subdivision_2005.01819.pdf)
- Code: https://github.com/HTDerekLiu/neuralSubdiv, MPL-2.0 (LICENSE read). Python and MATLAB prototype.
- What it does (Sec. 4.1–4.3, App. B): for each collapse of edge (j,k) it conformally flattens the edge 1-ring, collapses the edge in 3D and in UV, then flattens the new vertex 1-ring with the boundary held fixed. Because both patches share one 2D domain, any barycentric point maps across the collapse in either direction (Fig. 14). The full map is the composition f_L0 = f_LL-1 ∘ … ∘ f_10. App. C refuses a collapse if a face normal changes by more than n·n' ≤ δ = 0.2, if a UV triangle has negative signed area, or if the angle sum at an interior vertex is not 2π (overlap). The paper notes the map can carry texture (Fig. 3).
- Numbers: Sec. 4.3 gives the complexity only, O(N log N), "flattening is a constant cost on top of each collapse". No timings.
- Route C: this is the cleanest bijective collapse map for meshes that stay manifold. Applying it to UVs means taking an output triangle's corner or sample, mapping it back to (input face, barycentric) and reading the input UV. It assumes a manifold mesh with no topology change.
- Rust cost: M–L. Needs LSCM on 1-rings with a fixed boundary (small dense solves), the joint-boundary handling of G3-06, the validity checks and a per-collapse record store.

#### G3-06 Surface Multigrid via Intrinsic Prolongation (joint flattening SSP)
- Citation: H.-T. D. Liu, J. E. Zhang, M. Ben-Chen, A. Jacobson, "Surface Multigrid via Intrinsic Prolongation", ACM TOG 40(4) Art. 80 (SIGGRAPH 2021). arXiv 2104.13755 https://arxiv.org/pdf/2104.13755 `[fetched]` (papers/liu2021_surface_multigrid_2104.13755.pdf)
- Code: https://github.com/HTDerekLiu/surface_multigrid_code, **GPL-3.0** (LICENSE read). C++ on libigl. `src/` contains SSP_collapse_edge, SSP_qslim, joint_lscm, query_fine_to_coarse and query_coarse_to_fine `[source read: file list]`. Because of GPL it can only be studied, not copied into an MIT/Apache crate.
- What it does: improves the 2020 SSP with a "joint flattening". The edge 1-ring before the collapse and the vertex 1-ring after it are flattened together with LSCM, with a joint variable that keeps the boundary consistent and handles boundary edges (Sec. 4.2–4.3, Figs. 8–9). App. C: "Implementing successive self-parameterization only requires a small change to an existing edge collapse algorithm". A query walks the stored list of local joint UV maps and updates barycentric coordinates. The face indices of each collapse are stored, so points outside the collapse are skipped.
- Numbers: Fig. 18 plots the build time and the per-point query time, but the values are only in the plot, not in the text. Sec. 7: "bijectivity is not guaranteed". Default coarsening is 0.25 per level down to at least 500 vertices (App. D).
- Route C: this is the most complete published "collapse map" for this purpose. Output triangle corners can be queried output→input to get the input face and barycentric coordinates, and therefore UVs. Like G3-05 it assumes manifold input.
- Rust cost: M–L. About 1–2 weeks to reach robustness (joint LSCM, boundary cases, validity checks, history store). It must be written from the paper because the code is GPL.

#### G3-07 Surface Simplification using Intrinsic Error Metrics
- Citation: H.-T. D. Liu, M. Gillespie, B. Chislett, N. Sharp, A. Jacobson, K. Crane, SIGGRAPH 2023, DOI 10.1145/3592403. arXiv 2305.06410 `[abstract only]`
- Code: https://github.com/HTDerekLiu/intrinsic-simplification, **MIT** (GitHub API spdx and README read) `[source read: README]`.
- What it does: builds a coarse *intrinsic* triangulation. Its edges are geodesics drawn on the input surface, not 3D straight segments. The abstract says this "yields a bijective map between the fine and coarse mesh", plus prolongation operators.
- Numbers: no numbers (abstract only).
- Route C: the correspondence is exact, but the output is intrinsic (no new 3D positions). It is useful for solvers, not as the geometry of a game LOD. The MIT code is a permissive reference for keeping a fine↔coarse common subdivision.
- Rust cost: L. Intrinsic triangulation data structures (signpost or integer coordinates) are a large piece of work, and the benefit for an extrinsic LOD is indirect.

#### G3-08 Simplifying Textured Triangle Meshes in the Wild (Liu, Zhang, Yuksel 2025)
- Citation: H.-T. D. Liu, X. Zhang, C. Yuksel, "Simplifying Textured Triangle Meshes in the Wild", ACM TOG 44(6) (SIGGRAPH Asia 2025), DOI 10.1145/3763277. arXiv 2409.15458v2 https://arxiv.org/pdf/2409.15458 `[fetched]` (41 MB, not copied)
- Code: none found (searched HTDerekLiu repos and GitHub).
- What it does: QEM-style collapse of vertex pairs on simplicial 2-complexes, with "virtual edges" that merge separate components. For texture, Sec. 4.3 says: "instead of following existing strategies to preserve UVs … computing mesh correspondences throughout the decimation, independent of the UV layout". Because SSP needs manifold input with no topology change, the map T is built by *successive closest-point projection inside edge one-rings*. Each collapse stores the edge 1-ring before and the vertex 1-ring after (App. C.2). A point on M_c is walked back through the vertex splits and projected into the local 1-ring at each step, reusing its M_c position for the closest-point queries. They then **bake a new texture**, using mesh color textures [Yuksel 2017], so the original UVs and texture are *not* reused. Fig. 22 states the limitation: it is a localised closest-point projection, so it can be wrong on thin shells. Fig. 17 shows that the localisation already helps there compared with naive closest point.
- Numbers: Sec. 5, p. 8 gives under 5 µs per texel correspondence, independent per texel, so it parallelises trivially. Table 1 (Thingi10K, decimated to 0.1/1/10 %): Hausdorff ×10⁻¹ 0.84/0.44/0.10 (ours) against 1.05/0.57/0.13 (G&H 1998). Table 2 (decimated to 1 %): textured Chamfer ×10⁻¹ 0.10/0.09 (ours) against 0.18/0.11 (G&H), on Real-World Textured Things and PolyHaven. Sec. 3.2 / Fig. 10: methods that keep UVs cause texture bleeding when a mesh has many UV islands. Liu et al. 2017 (seam-preserving) "struggled to achieve target resolutions".
- Route C: this is the published state of the art for "decimate freely, keep the map", but it ends in a re-bake (route B on the texture side). Its successive local projection is the robust map to adopt. Route C's extra step is to *reuse input UVs* where an output triangle maps into one chart, which this paper does not do.
- Rust cost: M. Store the 1-ring before and after each collapse, walk each query point back by face id and do local closest point. That is simpler than SSP and works on non-manifold "wild" input.

#### G3-09 Inter-surface mapping (and consistent / cross-parameterization)
- Citation: J. Schreiner, A. Asirvatham, E. Praun, H. Hoppe, "Inter-Surface Mapping", SIGGRAPH 2004. https://hhoppe.com/intersurf.pdf `[fetched]` (papers/schreiner2004_intersurface_mapping.pdf); project page https://hhoppe.com/proj/intersurf/ `[fetched]`
- Code: none found.
- What it does: optimises a continuous symmetric-distortion map between two arbitrary meshes directly, refining both coarse-to-fine and keeping a mutual tessellation. It can also parametrise onto a coarse simplicial domain.
- Numbers: Sec. 8, p. 7: "a couple of hours to create inter-surface maps between meshes of ~64K faces". When M1 is coarse it takes "about 20 minutes", and the mutual tessellation is about 8n in practice.
- Route C: overkill. For a mesh and its own decimation the collapse history already gives the map for free. The mutual tessellation (overlay) is the same object that cutting seam triangles needs. Praun et al. 2001 and Kraevoy & Sheffer 2004 were not fetched (see Blocked).
- Rust cost: L. Global optimisation plus overlay maintenance.

#### G3-10 Blender Data Transfer modifier (UV transfer by projection, with island handling)
- Citation: Blender Manual 5.2, "Data Transfer Modifier". https://docs.blender.org/manual/en/5.2/modeling/modifiers/modify/data_transfer.html `[fetched]`. Source: https://raw.githubusercontent.com/blender/blender/main/source/blender/blenkernel/intern/mesh_remap.cc `[source read]`
- Code: Blender, GPL-2.0-or-later (SPDX header of mesh_remap.cc). Can be studied only.
- What it does: face-corner (UV) mappings are Nearest Corner and Best Matching Normal / Face Normal, Nearest Corner of Nearest Face, Nearest Face Interpolated and Projected Face Interpolated. "Islands Precision … prevents a destination face from receiving UV coordinates from disparate source UV islands … small values like 0.02 are enough … if you are mapping from a very high-poly source towards a very low-poly destination, you may have to raise it quite significantly." The source builds one BVH per source island and scores every island for all corners of a destination face (normal dot / hit distance). It picks the best island per face (`best_island_index`, around lines 1664–1680) and then uses an A* walk over that island's face graph to keep consecutive corners connected.
- Numbers: no numbers.
- Route C: this is the closest shipped implementation of "closest point plus chart consistency per output face". Each output face takes all its corner UVs from one input island. A face that straddles a seam is **not split**: its corners are forced into one island, which stretches the texture.
- Rust cost: S. One BVH per chart, or a chart id per triangle in the existing BVH, plus a per-face island vote. Splitting is extra (see G3-14 and the Key answer).

#### G3-11 Houdini Attribute Transfer SOP
- Citation: SideFX Houdini docs, "Attribute Transfer". https://www.sidefx.com/docs/houdini/nodes/sop/attribtransfer.html `[fetched, first 100k chars]`
- Code: proprietary.
- What it does: "Each destination vertex is first mapped to the closest position and primitive in the source geometry", with "barycentric-like interpolation", a Distance Threshold and a Blend Width. Vertex attributes such as uv can be transferred. The page says nothing about seams or islands. There is a separate "Attribute Transfer by UV" node.
- Numbers: no numbers.
- Route C: this is plain closest-point UV transfer without chart consistency. It is the naive baseline that blends UVs across seams.
- Rust cost: S. It is a subset of G3-10.

#### G3-12 xatlas `useInputMeshUvs` / `AddUvMesh`
- Citation: jpcy/xatlas header. https://raw.githubusercontent.com/jpcy/xatlas/master/source/xatlas/xatlas.h `[source read]`
- Code: https://github.com/jpcy/xatlas, MIT (LICENSE read).
- What it does: `ChartOptions::useInputMeshUvs` uses "MeshDecl::vertexUvData for charts", and `AddUvMesh(UvMeshDecl)` takes existing UVs. The note there says "Overlapping UVs should be assigned a different material". xatlas then re-packs the existing charts into a new atlas.
- Numbers: no numbers.
- Route C: useful *after* route C. Output faces that inherited UVs keep their chart shapes, and the new small patches for cut or baked triangles can be packed next to them. Re-packing moves charts, so texels must be copied from the old position to the new one. That is a blit of chart pixels, not a re-bake, so resampling is exact if charts are only translated (no scaling).
- Rust cost: S–M. Call xatlas through FFI or port the packer; the chart pixel blit with padding is S.

#### G3-13 Commercial decimators: Unity Asset Transformer, Simplygon (UV handling = route A or B)
- Citation: Unity Asset Transformer Studio 2026.5, "Decimate To Target". https://docs.unity.com/en-us/asset-transformer-studio/2026.5.0/manual/data-preparation-fundamentals/about-decimation/decimate-to-target.md `[fetched]`. Simplygon, "Reduction". https://documentation.simplygon.com/overview/concepts/reduction.html `[fetched]`
- Code: proprietary.
- What it does: Unity offers UV Importance = Preserve Seams And Reduce Deformation / Preserve Seams / Ignore UV. With Ignore UV, "UVs are not preserved at all … resulting in potential UV and texture stretching/displacement/overlapping". Even then, UVs "are still attributes potentially preventing decimation". Simplygon has a "UV importance" weight ("not introducing new stretch or distortions in the texture coordinates"), and its docs list Parameterizer and Chart aggregator for new atlases.
- Numbers: no numbers on UV quality. Unity gives a memory rule of thumb, "5 GB of RAM for 1,000,000 triangles", for the iterative mode.
- Route C: neither offers "ignore seams, then re-derive UVs from the input". It is either weighted seam locking (A) or a new atlas plus casting (B). I found no shipped route C.
- Rust cost: n/a (reference only).

#### G3-14 Seamless texture atlases (seam handling in simplification)
- Citation: B. Purnomo, J. D. Cohen, S. Kumar, "Seamless Texture Atlases", SGP 2004, DOI 10.2312/SGP/SGP04/067-076. https://people.engr.tamu.edu/schaefer/teaching/689_Fall2006/sta.pdf `[fetched]` (papers/purnomo2004_seamless_texture_atlases.pdf)
- Code: none found.
- What it does: builds an atlas of quad charts only, with matching boundary texels, so filtering and mip levels are seamless across charts. Sec. 5 restricts simplification: "Interior vertices may collapse to chart boundary vertices, but not vice versa … Corner vertices are never moved … edge collapses along chart boundaries must be applied to both sides", as in APS.
- Numbers: fps table in Sec. 6. The text extraction was garbled, so the numbers are not quoted.
- Route C: another confirmation that the literature locks chart borders (route A). No published method was found that decimates freely and then *cuts* output triangles along the mapped input seams. This step is new work for fymesher: map the input seam polylines onto the output surface through the stored correspondence, then split each output triangle along them (G3-09's overlay, limited to seams).
- Rust cost: M for the seam-cutting step. Map seam vertices to output (face, barycentric), trace the polyline across output faces, split triangles and add the new corners with UVs from both sides. Robustness near vertices and edges needs snapping.

#### G3-15 Ptex (and glTF / engine support)
- Citation: Ptex, "Per-Face Texture Mapping for Production Rendering" (Burley & Lacewell, EGSR 2008). Repository https://github.com/wdas/ptex `[source read: LICENSE header, repo metadata]`. glTF issue "Do you have plan to supports the Ptex?" https://github.com/KhronosGroup/glTF/issues/1857 `[fetched via GitHub API]`
- Code: wdas/ptex, Disney "PTEX SOFTWARE" BSD-style licence (GitHub spdx: NOASSERTION).
- What it does: one texture per face, with adjacency used for seamless filtering. No UVs.
- Numbers: no numbers. The glTF issue (2020) was closed with "We don't currently have plans for Ptex" and the answer that it would have to be a community extension. A GitHub issue search for "ptex" in KhronosGroup/glTF returns only #1857 and an unrelated NV_materials_mdl PR.
- Route C: an alternative to C that needs no UV seams, but there is no glTF extension and no engine path. It was already noted in the repo; no evidence of shipping in games.
- Rust cost: L, since it would also need a custom runtime on the consumer side.

#### G3-16 Mesh Color Textures (Yuksel 2017)
- Citation: C. Yuksel, "Mesh Color Textures", HPG 2017, DOI 10.1145/3105762.3105780. https://www.cemyuksel.com/research/meshcolors/mesh_color_textures.pdf `[fetched]` (text partly unextractable)
- Code: none checked.
- What it does: converts mesh colours (colour samples per vertex, edge and face) into a 2D texture that hardware can filter, using a 4D texture coordinate formulation that gives correct filtering at all mip levels without seam artefacts (abstract).
- Numbers: no numbers extracted. The abstract claims a negligible run-time overhead, but I did not verify that against the body.
- Route C: G3-08 bakes into this format. It needs a custom shader (4D texcoords), so it does not work in standard glTF PBR viewers. Not a drop-in for fymesher's GLB output.
- Rust cost: M for the baker plus layout. A viewer/engine shader would be needed on top.

#### G3-17 Htex: per-halfedge texturing
- Citation: W. Barbier, J. Dupuy (Unity Technologies), "Htex: Per-Halfedge Texturing for Arbitrary Mesh Topologies", HPG 2022. arXiv 2207.05618 https://arxiv.org/pdf/2207.05618 `[fetched]` (papers/barbier2022_htex_2207.05618.pdf)
- Code: none checked.
- What it does: one texture per halfedge-pair quad (E textures), giving seamless filtering and crack-free displacement on any topology.
- Numbers: Table 1 (RTX 3090, 1920×1080): UVs 0.40 ms against Htex 0.42 ms for RGB, and 0.59 against 0.68 ms with displacement. Table 2: borderless Ptex 0.9/2.4 ms against Htex 0.77/1.7 ms.
- Route C: like G3-15 it avoids seams, but there is no glTF or engine support (GitHub search for "htex" in KhronosGroup/glTF found 0 hits). Already noted in the repo.
- Rust cost: L, for the same reasons as Ptex.

---

### Blocked / not reached
- Praun, Sweldens, Schröder 2001 "Consistent mesh parameterizations" and Kraevoy & Sheffer 2004 "Cross-parameterization": not fetched; only the ISM paper (G3-09) was read for this family.
- Khodakovsky, Litke, Schröder 2003: skipped as not relevant (global smooth parametrisation, not map-through-collapse).
- McDonald & Burley 2011 "Per-face texture mapping for real-time rendering" and NVIDIA real-time Ptex: not fetched. McDonald 2013 "borderless Ptex" appears only as cited in Htex Table 2.
- Blender manual "latest" URL returned 404/403, so the 5.2 page was used.
- RapidCompact "Simplify UVs" page now 301-redirects to docs.rapidpipeline.com and was not read. Unreal "keep UVs" settings and Houdini "UV Transfer" were not reached (Houdini's node is "Attribute Transfer").
- Liu/Zhang/Yuksel 2025 runtime inset (Sec. 5): the plot values were not extractable. No public code found.
- Surface Multigrid Fig. 18 timings exist only as a plot.

### Key answer
1. **Is route C published?** Only in parts. Successive mapping (G3-02, 1997) already gives each new vertex the UV of its mapped point on the previous level, but within one patch. APS, TMPM and Seamless Atlases (G3-03/04/14) all *forbid* a face spanning two charts and lock the borders, which is route A. The 2025 "wild" paper (G3-08) decimates freely and keeps a correspondence, but re-bakes into a new layout (mesh color textures) instead of reusing input UVs. I found no paper or tool that decimates freely, inherits input UVs per face and cuts only seam-straddling faces. Blender Data Transfer (G3-10) comes closest, with a per-face island vote, but it never splits.
2. **Simplest correct algorithm (recommended):**
   (a) Decimate freely, logging each collapse's before/after 1-ring (as in G3-08).
   (b) For each output face, map its corners and a few interior samples back to (input face, barycentric) by walking that log with local closest-point projection. Plain global closest point with a normal check is a cheaper first version. Full SSP (G3-05/06) is needed only if bijectivity matters.
   (c) Look up the input UV-chart id of every hit. If all hits share one chart, assign the input UVs at the corners. Then check the texture deviation at the interior samples (APS metric, G3-03); if it exceeds tolerance, treat the face as straddling.
   (d) Straddling faces: either cut them along the mapped seam polyline (G3-14, cost M) or bake them into a small new atlas region packed beside the original charts (G3-12, only these faces are re-baked).
   (e) Keep the original texture. If packing has to move charts, move them by integer texel translation only.
3. **Failure modes:**
   - Straddling faces: their share grows with the decimation ratio, and no published number exists, so measure it on the corpus.
   - Interpolation outside the chart footprint: linear interpolation on a big output face can leave a curved or non-convex chart, which causes bleeding (G3-08 Fig. 10).
   - Overlapping or mirrored input UVs: harmless if chart identity comes from mesh connectivity rather than UV space, but packing must treat each overlapped chart as its own material (xatlas note).
   - Folded or wrong projections on thin shells and in concave regions: local, history-guided projection fixes most cases (G3-08 Fig. 17), though not all (Fig. 22).
   - UDIM: the chart id must include the tile, and a face may never span tiles.
   - Non-manifold input breaks SSP (G3-05/06); the local closest-point walk (G3-08) does not need manifold input.
4. **Expected cost in Rust:**
   - Global closest point with a per-face chart vote and a deviation check: S (2 days; the BVH exists).
   - Collapse-history local projection: M (3–5 days).
   - Seam cutting of straddling faces: M (5–7 days, robustness).
   - Local bake for leftovers plus packing: S–M with the existing bake code.
   - Full SSP: L. GPL reference code only (G3-06); the MIT intrinsic code (G3-07) does not fit extrinsic LODs.

## 4-5. Texel density, gutter, lightmap UVs, atlas metrics; datasets


Collector: G4/G5 agent, 2026-12-13. Only sources actually fetched or source-read are cited.
PDFs saved this run under `out/uv_research_v02/papers/`: `sander2002_ssp.pdf` (4.4 MB), `floater2005_survey.pdf` (0.5 MB),
`shay2022_uvbenchmark.pdf` (17.9 MB). `sander2001_tmpm.pdf` was already there (another collector); I read it for G4-07.
Owner-note relevance: G4-07/08/10 give the "how UV quality is measured against artists" section; G4-03/05/13 bear on
mechanism 7 (texel-density rule for bake resolution); G4-01..04 bear on the multi-layer (UV0 readable + UV1 packed) output.

---

### Group 4 — texel density, packing, gutter / margin, lightmap UVs, metrics

#### G4-01 Unity "Generate Lightmap UVs": the importer settings (it CUTS charts itself)
- Citation / source: Unity Technologies, "Lightmap UVs settings reference", Unity 6000.7 manual, 2026.
  https://docs.unity.com/en-us/engine/6000.7/manual/lighting-overview/direct-and-indirect-lighting/lightmapping/lighting-gi-uvs/reference `[fetched]`;
  legacy page https://docs.unity3d.com/355/Documentation/Manual/LightmappingUV.html `[fetched]`;
  how-to page https://docs.unity.com/en-us/engine/current/manual/lighting-overview/direct-and-indirect-lighting/lightmapping/lighting-gi-uvs/generating-lightmapping-uvs `[fetched]`.
- Code / licence: closed source (Unity engine).
- What it says:
  - **Hard Angle** default **88°** (range 0–180): the angle between neighbouring triangles "after which Unity considers it a hard edge and creates a seam"; 180 = all edges smooth (organic), 88 "realistic for mechanical models".
  - **Angle Error** default **8 %** (max deviation of UV angles from 3D angles); **Area Error** default **15 %** (max deviation of relative UV areas; raising it gives fewer charts).
  - **Pack Margin** default **4 px**, range 1–64, "assuming the Mesh takes up the entire 1024x1024 lightmap". **Margin Method** = Manual or Calculate.
  - Output goes to `Mesh.uv2` ("UV1"); the how-to page's UV rules: stay in [0,1]², enough margin, no overlap, UV angles and relative scale close to 3D.
- So Unity **segments from scratch** (seams at Hard Angle, charts grown under angle / area error caps), unlike Unreal (repack of UV0 charts, already covered in-repo).
- Applies to: lightmap UV2 output (and Route B unwrap). Our UV2 generator should expose the same three knobs (hard angle, angle error, area error) plus a margin; defaults 88° / 8 % / 15 % / 4 px@1024 are a sane baseline to copy. Cost S (parameters only).

#### G4-02 Unity "Calculate" pack margin and scene-level Lightmap Padding
- Citation / source: Unity forum announcement "[2020.1] New Feature - Auto Pack Margin", https://discussions.unity.com/t/2020-1-new-feature-auto-pack-margin/776483 `[fetched]`;
  Unity 6 "Lightmaps reference" https://docs.unity3d.com/6/Documentation/Manual/Lightmaps-reference.html `[fetched]`;
  Unity 2019.1 "Lightmapping Settings" https://docs.unity3d.com/2019.1/Documentation/Manual/LightmappingSettings.html `[fetched]`.
- What it says:
  - Calculate mode takes **Min Lightmap Resolution** (texels per unit) and **Min Object Scale**; these are "a contract": if the model is used at
    a lightmap resolution of at least that and scaled to at least that, Unity computes "conservatively" "a pack margin that is large enough to avoid leaks";
    "larger margins can of course also cause lower texture utilization". The exact formula is **not published** on any page fetched.
  - Scene **Lightmap Padding**: "separation (in texel units) between separate shapes in the baked lightmap", default **2**; **Max Lightmap Size** default **1024**;
    Lightmap Resolution in texels per unit ("doubling this value causes the number of texels to quadruple").
- Applies to: UV2 output. Copy the *contract* idea: our UV2 margin should be computed from a declared minimum texel density (px/m) and minimum
  scale, i.e. margin_uv = margin_px / (min_px_per_m × chart_world_size), not a fixed fraction. Cost S.

#### G4-03 Godot "Unwrap UV2 for Lightmap/AO": xatlas from scratch, padding 1, block-aligned
- Citation / source: Godot docs "Using Lightmap global illumination", https://docs.godotengine.org/en/stable/tutorials/3d/global_illumination/using_lightmap_gi.html `[fetched]`;
  Godot source `modules/xatlas_unwrap/register_types.cpp` (master), https://raw.githubusercontent.com/godotengine/godot/master/modules/xatlas_unwrap/register_types.cpp `[source read]`.
- Code / licence: Godot MIT; xatlas MIT.
- What it says / does:
  - Docs: import option **Meshes > Lightmap Texel Size**, "The default value of `0.2` is suited for small/medium-sized scenes"; **Lightmap Size Hint** = size the mesh takes on the lightmap (auto-set); primitives have a **UV2 Padding** "tuned to avoid most lightmap bleeding" (no number given).
  - Source (lines ~120–142): `input_mesh.vertexUvData = nullptr` (UV0 is **ignored** → xatlas **cuts and parameterizes from scratch**, using positions + normals);
    `chart_options.fixWinding = true`; `pack_options.padding = 1`; `pack_options.maxChartSize = 4094` (comment: "Lightmap atlassing needs 2 for padding between meshes, so 4096-2");
    `pack_options.blockAlign = true`; `pack_options.texelsPerUnit = 1.0 / p_texel_size` (so default 0.2 m/texel = **5 texels per metre**).
    The output atlas width/height become the mesh's size hint; UVs are normalised by them.
- Applies to: UV2 output. This is exactly the "reuse xatlas with texelsPerUnit" recipe; Godot's choices (padding 1 + blockAlign + bilinear default true) are a tested low-padding lightmap configuration. Cost S (we already use xatlas).

#### G4-04 Unreal "Understanding Lightmapping": the 4-texel / DXT-block reason and grid spacing (new facts beyond the in-repo page)
- Citation / source: Epic Games, "Understanding Lightmapping in Unreal Engine", via JSON API
  https://dev.epicgames.com/community/api/documentation/document.json?path=en-us/unreal-engine/understanding-lightmapping-in-unreal-engine `[fetched]`.
- What it says (quotes):
  - "A minimum of four texels is usually required to avoid all bleeding artifacts since DXT texture compression operates on 4x4 texel blocks."
  - "1 / Target Lightmap Texture Resolution = Texel Grid Spacing"; "UE4 uses a pixel for padding meaning that we need to subtract one from each side" when snapping charts to the grid.
  - "The edges of the lightmap UV do not need additional padding because Lightmass already pads around the edges of the lightmap" (padding the [0,1] border wastes space).
  - Auto-generated lightmap UVs "repack the islands" of UV channel 0 "with no overlapping or wrapping islands, and enough padding between islands ... based on the targeted lightmap resolution".
  - An Overridden Light Map Res lower than the generated UV's **Min Lightmap Resolution** "will cause seams and potential light leaks"; Min Lightmap Resolution "should be the lowest resolution you ever intend to set".
- Applies to: UV2 output and Route B bake atlases. Adds the *why* behind the 4-texel rule (BC/DXT 4×4 blocks) and the "no padding at the outer border" saving. Cost S.

#### G4-05 xatlas packing: padding = dilation, bilinear footprint, 4×4 block align, and its "utilization" metric
- Citation / source: J. Young, xatlas, `source/xatlas/xatlas.h` and `xatlas.cpp` (master), https://github.com/jpcy/xatlas `[source read]`.
- Code / licence: MIT ("Copyright (c) 2018-2020 Jonathan Young").
- What it does:
  - `PackOptions::padding` "Number of pixels to pad charts with" (default **0**); `bilinear = true` "Leave space around charts for texels that would be sampled by bilinear filtering";
    `blockAlign` "Align charts to 4x4 blocks"; `bruteForce` (slow, best); `rotateChartsToAxis`, `rotateCharts` default true; `maxChartSize`; `resolution` / `texelsPerUnit` (0/0 → ≈1024² atlas).
  - Packing rasterises each chart into a bit image, expands it by the bilinear footprint, then applies `dilate()` `padding` times (xatlas.cpp ~8413–8476); the dilated image is what is tested against the atlas
    (~8490–8500). Since previously placed charts are stored dilated too, the nominal texel gap between two chart footprints is ≈ 2 × padding (+ bilinear ring) — my reading of the code, not a documented statement.
  - Texel centres: UVs get `+0.5 + padding` offset; outer-border padding is removed afterwards (~8586–8615), same idea as Unreal G4-04.
  - **`Atlas::utilization[i]` = (number of set texels in the atlas bit image) / (width × height)** (~8618–8628). Because the bit image holds the *padded* footprints, this utilization counts padding as used.
  - Source TODO (~8426–8427): padding could be reduced by one texel with a rasterizer aware of the 2-texel bilinear tent footprint.
- Applies to: Route B and UV2. If we report "packing efficiency" we must say which one: xatlas utilization (padded raster) ≠ Sander / Box Cutter area ratio (G4-07, G4-11). Cost S.

#### G4-06 Substance 3D Painter: padding "infinite" dilation and why
- Citation / source: Adobe, "Texture dilation or Padding", Substance 3D Painter docs,
  https://experienceleague.adobe.com/en/docs/substance-3d-painter/using/technical-support/workflow-issues/export-issues/texture-dilation-or-padding `[fetched]` (first 100 k chars).
- What it says: "Substance 3D Painter can generate an infinite padding: this means a pixel will be stretched until it reaches an other UV island or the borders of the texture."
  "Padding is very important for mipmaps as it avoids incorrect colors to bleed inside the UVs of the mesh"; good padding "ensure[s] good mipmaps generation later by game engines". Padding is applied at bake, texture-set generation and export. No pixel default stated in the part read.
- Applies to: Route B bake output. Our baker should fill **every** empty texel by nearest-chart dilation (or pull-push, cf. Sander 2001 Fig. "before pull-push") so that the gutter *colour* is right at all mip levels, independent of the gutter *width* chosen at pack time. Cost S–M (a jump-flood / BFS dilation pass).

#### G4-07 Sander, Snyder, Gortler, Hoppe 2001: L2 / L∞ stretch, stretch / packing / texture efficiency, 1-texel gutter
- Citation / source: P. V. Sander, J. Snyder, S. J. Gortler, H. Hoppe, "Texture Mapping Progressive Meshes", SIGGRAPH 2001. PDF `papers/sander2001_tmpm.pdf` (from https://hhoppe.com/tmpm.pdf) `[fetched]`.
- What it says (§3 "Texture stretch metric", p. 2):
  - Per triangle with UV p_i=(s_i,t_i) and 3D q_i: A = ((s2−s1)(t3−t1) − (s3−s1)(t2−t1))/2;
    S_s = (q1(t2−t3) + q2(t3−t1) + q3(t1−t2))/(2A); S_t = (q1(s3−s2) + q2(s1−s3) + q3(s2−s1))/(2A);
    a = S_s·S_s, b = S_s·S_t, c = S_t·S_t; Γ = sqrt(((a+c) + sqrt((a−c)²+4b²))/2), γ = sqrt(((a+c) − sqrt((a−c)²+4b²))/2).
  - **L2(T) = sqrt((Γ²+γ²)/2) = sqrt((a+c)/2); L∞(T) = Γ**; both infinite if A ≤ 0 (flipped / degenerate).
  - Mesh norms: **L2(M) = sqrt( Σ L2(T)² A′(T) / Σ A′(T) )**, **L∞(M) = max L∞(T)**, A′ = 3D area. Normalise by scaling UV area to 3D area, or multiply by sqrt(ΣA/ΣA′); then **1.0 is the lower bound**.
  - §5 / Table 1 (p. 7): **stretch efficiency** = ΣA′/ΣA after per-chart resizing; **packing efficiency** = Σ chart UV area / rectangular domain area; **texture efficiency** = product = surface area / domain area.
    "A 1-texel gutter is required between texture charts"; Table 1 efficiencies ignore that gutter overhead.
- Numbers (Table 1, p. 7, "Corrected 2001/06/18", four models): stretch efficiency 0.84 / 0.63 / 0.80 / 0.68 (uniform param: 0.63 / 0.003 / 0.61 / 0.11); packing efficiency 0.67 / 0.63 / 0.70 / 0.62; texture efficiency 0.56 / 0.40 / 0.56 / 0.42.
  Fig. 1 (p. 2) chart comparison: Floater L2 2.26 / L∞ 9.86, MIPS 2.31 / 7.46, their L2-opt 1.22 / 2.13, L∞-opt 1.28 / 1.65.
- Applies to: all routes — this is the metric to compute on every output UV set (A: inherited UVs after collapse; B: new atlas; UV2). Cost S (closed form per triangle).

#### G4-08 Sander, Gortler, Snyder, Hoppe 2002: signal-specialized parametrization and optimal chart scaling
- Citation / source: P. V. Sander, S. J. Gortler, J. Snyder, H. Hoppe, "Signal-Specialized Parametrization", Thirteenth Eurographics Workshop on Rendering, 2002. PDF `papers/sander2002_ssp.pdf` (from https://hhoppe.com/ssp.pdf) `[fetched]`.
- What it says:
  - Signal-stretch E_h(S) = (δ²/3) tr(ℳ_h(S)), with ℳ_h the **integrated metric tensor** (IMT) of the signal h (colour, normal) over the surface (§3.2, p. 3); equals geometric stretch when the signal is the geometry. IMTs transform under affine re-parameterization by J_eᵀ M J_e (§3.4), so they can be precomputed once.
  - **Optimal per-chart area scale** (§4.x, p. 6–7): given chart domain areas a_i and errors E_i, minimise Σ E_i/α_i s.t. Σ α_i a_i = 1 → **α_i = sqrt(E_i/a_i) / Σ_k sqrt(E_k a_k)**. With E_i = geometric stretch this is texel-density equalisation; with signal stretch it gives more texels to detailed charts.
  - Abstract: "Texture area can often be reduced by a factor of 4 for a desired signal accuracy compared to non-specialized parametrizations." Also notes many charts cost "more inter-chart gutter space, leads to mipmap artifacts".
- Numbers: Table 1 (p. 7), 128×128 textures: Floater + brute force signal stretch 552.0 / SAE 38.7; final CTF + IMTs + boundary-rect 28.7 / 15.6.
- Applies to: Route B (bake). The α_i formula is the principled "texel budget per chart" rule; using the source texture's gradient as the signal lets the re-unwrap spend texels where the albedo/normal has detail. Cost S for the α_i rescale (before packing), M for full signal-stretch optimisation.

#### G4-09 Floater & Hormann 2005 survey: singular-value distortion measures; MIPS; Degener et al. 2003
- Citation / source: M. S. Floater, K. Hormann, "Surface Parameterization: a Tutorial and Survey", in Advances in Multiresolution for Geometric Modelling, Springer 2005, pp. 157–186. PDF `papers/floater2005_survey.pdf` (https://vcg-legacy.isti.cnr.it/Publications/2005/FH05/survey_mingle04.pdf) `[fetched]`.
- What it says:
  - §3.4 Proposition 1 (p. 6): for J with singular values σ1, σ2: **isometric ⇔ σ1 = σ2 = 1; conformal ⇔ σ1/σ2 = 1; equiareal ⇔ σ1σ2 = 1**; isometric ⇔ conformal + equiareal (Thm 4).
  - §7.1 MIPS: E_M = κ_F(J) = **σ1/σ2 + σ2/σ1** (≥ 2; = 2 iff conformal). σ1σ2 = det J = A(g(S))/A(S).
  - **Degener et al. 2003** (as summarised, p. 21–22): area term **E_A = σ1σ2 + 1/(σ1σ2)**; total **E(f) = Σ_T E_M(f|T) · E_A(f|T)^q · A(T)**, q ≥ 0 trading angle vs area (q = 0 → conformal only; no q gives pure area).
  - Sander's stretch in this notation: E2 = ‖J‖_F = sqrt(σ1²+σ2²), E∞ = σ1, accumulated on the inverse map (UV→surface).
- Applies to: metric set. Per triangle, compute σ1, σ2 once, then report conformal (σ1/σ2+σ2/σ1), area (σ1σ2+1/σ1σ2), Sander L2/L∞. Cost S.

#### G4-10 Shay, Solomon, Stein 2022: benchmark metrics against artist UVs (defines "superhuman")
- Citation / source: G. Shay, J. Solomon, O. Stein (MIT), "A Dataset and Benchmark for Mesh Parameterization", arXiv:2208.01772, 2022. https://arxiv.org/abs/2208.01772 `[abstract only]`; PDF `papers/shay2022_uvbenchmark.pdf` `[fetched]`.
- What it says (§5.1 "Measures", pp. 5–7). Mesh and UV each scaled to total area 1 (except Resolution). Per triangle T with 3D area A_T, UV area A_UV,T, singular values σ1, σ2:
  - **Max area distortion** max_T (A_T/A_UV,T + A_UV,T/A_T − 2); **average area discrepancy** of |A_T − A_UV,T|.
  - **Max angle distortion** max_T (σ1/σ2 + σ2/σ1 − 2); **average angle discrepancy** Σ_T (|a−α|+|b−β|+|c−γ|)·A_T / Σ A_T (collapsed triangles = 2π).
  - **Symmetric Dirichlet** E_Dir,T = ½(σ1²+σ2²+σ1⁻²+σ2⁻²), mesh E_Dir = Σ A_T E_Dir,T.
  - **Resolution**: UV fit to unit square, mesh not rescaled; R_T = max(1/σ1, 1/σ2); required resolution = max_T R_T (the texel size needed so no triangle is under-sampled).
  - **Flipped triangles** % (reported as min(x, 100−x) to allow mirroring); **mesh cut length** (area normalised to 1, only new cuts);
    **artist cut-length match** max(0, C − C_ART); **artist correlation** = c_UV,ART/(s_UV,UV s_ART,ART) − 1 over area-weighted singular values (smaller = more like the artist; "not a measure of parameterization geometric quality").
- Applies to: our UV evaluation harness. This is the only fetched source that scores an unwrapper *against artist UVs*; add cut length, flip %, resolution and artist correlation to our metrics; run on the G5-08 dataset. Cost S–M (metrics) + dataset download.

#### G4-11 Limper, Vining, Sheffer 2018 "Box Cutter": packing-efficiency definition and gain
- Citation / source: M. Limper, N. Vining, A. Sheffer, "Box Cutter: Atlas Refinement for Efficient Packing via Void Elimination", ACM TOG 37(4) (SIGGRAPH 2018). Abstract via https://history.siggraph.org/?p=100812 `[abstract only]`;
  replicability page https://graphicsreplicability.github.io/replicability.graphics/papers/10.1145-3197517.3201328/index.html `[fetched]`.
- Code / licence: Windows executable `BoxCutter_Executable.zip`, licence listed **MIT** on the replicability page (binary only, no build).
- What it says: "Packing efficiency, or the ratio between the areas of the packed atlas and its bounding box"; method cuts and repacks charts without changing distortion.
- Numbers (abstract): "with boundary length increase capped at 50% we improve packing efficiency by 68% on average".
- Applies to: Route B / UV2 packing. Defines PE = Σ chart UV area / bounding-box area (same as Sander's "packing efficiency"). Box-cut post-pass is an option if our PE is low; cost M (binary only, would be a re-implementation).

#### G4-12 Liu, Fu, Ye, Chai, Liu: "Atlas refinement with bounded packing efficiency"
- Citation / source: H.-Y. Liu, X.-M. Fu, C. Ye, S. Chai, L. Liu, "Atlas refinement with bounded packing efficiency", ACM TOG (SIGGRAPH 2019). https://history.siggraph.org/?p=100094 `[abstract only]`.
- What it says: converts "general polygon packing problem to a rectangle packing problem"; guarantees packing efficiency above a user bound.
- Numbers (abstract): at an **80 %** bound, boundary length +78.7 % on average, distortion +0.0533 % on average, over 5,000+ models; faster than prior art.
- Applies to: Route B / UV2. Gives the realistic trade-off curve: ~80 % PE costs ~+80 % seam length. Our readable UV0 should not chase PE; the packed UV1 may. Cost M–L.

#### G4-13 Texel density: definition and the Texel Density Checker formula
- Citation / source: I. Vostrikov (mrven), "Blender Texel Density Checker", https://github.com/mrven/Blender-Texel-Density-Checker `[source read]` (`docs/texel_units.md`, `tdcore/tdcore.cpp`).
- Code / licence: **GPL-3.0** (GitHub API `license.spdx_id`) — do not copy code into fymesher (MIT/Apache); formula only.
- What it does: per polygon, **TD = TextureSize_px × sqrt(A_UV / A_3D)** (`tdcore.cpp` line 40, A_UV in [0,1]² units), then a unit switch multiplies by 100, 2.54 or 30.48 (the code's base unit is per-cm; `Scale` is passed from Python, not read). Units offered: px/cm, px/m, px/in, px/ft; texture sizes 512–4096 or custom W×H.
- Applies to: mechanism 7 (texel-density rule for bake resolution). Bake size for a target density D px/m: **N = D × sqrt(Σ A_3D / (PE × Σ A_UV_normalised))**, i.e. N = D·sqrt(A_3D_total / PE) when charts are uniformly scaled, rounded up to a power of two. Cost S.

---

### Group 5 — public benchmarks / datasets with UVs

#### G5-01 Khronos glTF-Sample-Assets (licences counted per model)
- Source: KhronosGroup/glTF-Sample-Assets, README + every `Models/*/metadata.json` `[source read]` (sparse clone, 2026-12-13). https://github.com/KhronosGroup/glTF-Sample-Assets
- Size: 153 models with metadata. Licences: 62 CC0-1.0; 46 CC-BY-4.0; 17 CC0 + Khronos legal mark; 8 CC-BY + Khronos mark; 5 CC-BY + CC0; 4 CC-BY + Cesium mark; 2 CC0 + Stanford-Graphics; others single.
- **Not usable in an open test set** (non-CC0/CC-BY): BrainStem (Poser EULA), **DamagedHelmet (CC-BY-NC-4.0)**, DragonAttenuation / DragonDispersion (Stanford-Graphics), Duck (SCEA), EnvironmentTest (Adobe Stock), PlaysetLightTest (CC-BY-NC-SA-4.0), Sponza (CRYENGINE agreement), VirtualCity (3DRT testing).
- Artist UVs: yes (hand-made glTF assets with PBR textures), many small feature tests. Licence OK for ~140 models with attribution. Applies to Route A tests. Cost S.

#### G5-02 Objaverse 1.0
- Source: allenai/objaverse dataset card, https://huggingface.co/datasets/allenai/objaverse `[fetched]`.
- Size: 798,759 GLB assets ("800K+"). Dataset as a whole **ODC-By v1.0**; per object: CC-BY 4.0 721K, CC-BY-NC 4.0 25K, CC-BY-NC-SA 4.0 52K, CC-BY-SA 4.0 16K, CC0 3.5K (card's rounded numbers).
- UVs / textures: not documented on the card (Sketchfab-origin GLBs; presence must be checked per file). Filter to CC0 / CC-BY for a test set. Cost M (filtering + UV presence scan).

#### G5-03 Objaverse-XL
- Source: https://huggingface.co/datasets/allenai/objaverse-xl `[fetched]`; paper https://arxiv.org/abs/2307.05663 `[abstract only]`.
- Size: 10,850,997 rows ("over 10 million" deduplicated objects); 4 sources; dataset ODC-By v1.0; "Individual objects ... are licensed under different licenses" (42 distinct values, e.g. MIT, GPL-3.0, empty).
- UVs: not documented; licence hygiene is harder (empty licences). Low priority for us. Cost L.

#### G5-04 Poly Haven models
- Source: https://polyhaven.com/license `[fetched]`.
- Licence: "Our assets are all licensed as CC0" (HDRIs, textures, 3D models); no credit needed; redistribution allowed. Terms of Service prohibit "Web scraping or data mining without express permission" — use the public API under its terms, or download by hand.
- Artist UVs and PBR textures: yes (curated artist assets; also used as a source in G5-08). Count not fetched. Best licence for a committed test set. Cost S.

#### G5-05 Google Scanned Objects (GSO)
- Source: Google Research blog, https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/ `[fetched]`; paper https://arxiv.org/abs/2204.11918 `[abstract only]`.
- Size: **1030** objects, ~13 GB, **CC-BY 4.0**; SDF models referencing Wavefront OBJ (~1.4 MB avg) + PNG textures (~11.2 MB avg).
- UVs: textured scans → UVs are **automatic (scan pipeline), not artist-made** (the blog does not describe the unwrap). Good for Route B (re-unwrap + bake) and for "auto UV in, better UV out" tests. Cost S–M.

#### G5-06 Amazon Berkeley Objects (ABO)
- Source: https://amazon-berkeley-objects.s3.amazonaws.com/index.html `[fetched]`.
- Size: 3D models for "more than 7'900 products", glTF 2.0 (.glb), full archive 154 GB, "4K texture maps for physically based rendering".
- Licence on the fetched page: "Creative Commons Attribution 4.0 International Public License (**CC BY 4.0**)" — this **contradicts** the brief's "CC-BY-NC" flag; re-check the archive's LICENSE file before committing assets.
- UVs: artist/vendor-made product models (UV origin not stated). Large; pick a subset. Cost M.

#### G5-07 Smithsonian Open Access 3D (CC0 items)
- Source: Harvard LIL mirror, https://source.coop/harvard-lil/smithsonian-open-access `[fetched]` (si.edu pages returned 403).
- Content: `3d/` folder per object id with GLB / GLTF / OBJ (USDZ in example) + `scene.svx.json` Voyager metadata; whole archive ~828 TB / 9.1 M files. README calls it "public domain data" and links the CC0 filter; **check the per-item CC0 flag** (the mirror does not state CC0 for the whole repo).
- UVs: photogrammetry scans → automatic UVs, very high-poly; good stress tests for Route B. Cost M.

#### G5-08 Shay–Solomon–Stein artist-UV parameterization dataset (best match for "vs artists")
- Source: arXiv:2208.01772, PDF `papers/shay2022_uvbenchmark.pdf` `[fetched]` (§4, pp. 4–5).
- Size: **11,913 cut meshes + 6,478 uncut meshes** derived from **337** manually selected source meshes; median 192 faces. Sources: Blenderkit, Sketchfab, Thingiverse, PolyHaven, Keenan Crane's repository.
  Preprocessing in Blender: triangulate, merge close vertices (3D + UV), keep ≤ 50 largest components; tags Disk / Closed / Manifold etc.
- Artist UVs: **yes** — "The meshes and their UV maps were created by digital artists"; "We have reviewed the copyright for each mesh ... and provide the license information for each mesh in the supplemental material" (per-mesh licences; download location not reached).
- Applies to: the "superhuman" test — run our unwrapper on the uncut set, compute G4-10 metrics incl. artist correlation / cut-length match. Cost M.

#### G5-09 OptCuts benchmark meshes
- Source: https://github.com/liminchen/OptCuts README + tree `[source read]` (GitHub API).
- Code / licence: **MIT**. `input/` holds "the 71 input meshes from our benchmark" (`input/benchmark`), plus RSP, highGenus, multiComp, scalability, edgeCases, invalidMeshes; 103 .obj files under `input/` in total.
- UVs: geometry-only inputs (OptCuts computes cuts) — no artist UVs. Note "OptCuts takes input meshes with only one connected component". Good for seam-length vs distortion tests. Cost S.

#### G5-10 Progressive Parameterizations benchmark (20,712 meshes)
- Source: https://ustc-gcl-f.github.io/projects/ProgressivePara/dataset.html `[fetched]`.
- Size: D1 10,273 ("well cut"), D2 6,189 ("moderately bad"), D3 4,250 ("extremely challenging"); 7z on Dropbox; D1 small meshes were cut with the sphere-based method (Chai et al., SMI 2018). **No licence stated**, no format stated. Pre-cut disks: tests the flattener only, not seam placement. Use for internal runs only, not for a committed test set. Cost M.

#### G5-11 Flagged / not suitable as committed test data
- **PartObjaverse-Tiny** (used by PartUV): 200 GLB objects, **cc-by-nc-4.0**, https://huggingface.co/datasets/yhyang-myron/PartObjaverse-Tiny `[fetched]` — NC: local evaluation only.
- **Thingi10K**: 10,000 models from a 3D-printing site, https://arxiv.org/abs/1605.04797 `[abstract only]` — no dataset licence on the abstract; 3D-print meshes (UVs not documented; Shay et al. describe it as mostly for 3D printing).
- **ABC**: ~1 M CAD models, STEP/OBJ/STL…, "The copyright of the CAD models is owned by their creators" (Onshape Terms 1.g.ii), https://deep-geometry.github.io/abc-dataset/ `[fetched]`; no UV maps mentioned (only B-rep surface parameters).
- **3D-FUTURE**: 9,992 furniture models "with high-resolution textures", https://arxiv.org/abs/2009.09633 `[abstract only]` — no licence on the abstract; Alibaba terms page 404.
- **Toys4K**: https://github.com/rehg-lab/lowshot-shapebias/tree/main/toys4k `[fetched]` — form-gated download, licence not stated, OBJ "without materials".

---

### Blocked / not reached
- polycount wiki "Edge padding" (connection refused; web.archive.org not fetchable); polycount forum threads (403) — the "16 px for 4 mips" folklore is therefore NOT cited.
- Ignacio Castaño blog (The Witness "Lightmap parameterization", 2010; "Hemicube rendering"): HTTP 500 / host timeouts; WP JSON API also down.
- gamedev.net thread with the "padding = filter footprint at coarsest mip" rule: 403.
- Yoshizawa, Belyaev, Seidel 2004 (SMI): pure.mpg.de PDF returned HTML, RIKEN page timed out — no entry.
- Degener et al. 2003 original paper not fetched (only the Floater–Hormann summary, G4-09). Sheffer, Praun, Rose 2006 survey not reached.
- Box Cutter PDF (UBC URL 404); Unity Pack Margin "Calculate" formula (not published on fetched pages); Blender manual (403); Zen UV licence; Sketchfab CC-BY download terms; Smithsonian si.edu FAQ (403); Shay et al. supplemental download location; NVIDIA/AMD filtering notes.
- No paper found/fetched on mip-aware LOD texture sizing.

### Key answer
1. **Padding rule to adopt (derived, not a cited rule):** at mip k one texel spans 2^k base texels; bilinear needs ≥ 1 clean texel per side. With nearest-chart dilation filling the gutter (G4-06), each chart owns half the gap, so a gap of **g ≥ 2^(k+1) base texels** keeps mips 0..k clean; with BC/DXT compression round to 4-texel blocks (G4-04) → **g = max(4, 2^(k+1))**, e.g. 4 px for mips 0–1, 8 px to mip 2, 16 px to mip 3. Always dilate the whole empty area (Substance "infinite"), and skip padding on the outer [0,1] border (Unreal, xatlas).
2. For lightmap UV2 the engines use far less: Unity Pack Margin 4 px@1024 (G4-01), scene padding 2 texels (G4-02), Godot xatlas padding 1 + blockAlign (G4-03), Unreal "minimum of four texels" (G4-04). Lightmaps are low-res and rarely mipped deeply.
3. **Who cuts vs repacks:** Unity cuts from scratch (Hard Angle 88°, Angle Error 8 %, Area Error 15 %); Godot cuts from scratch with xatlas (UV0 ignored, texelsPerUnit = 1/0.2 m); Unreal only repacks UV0 charts. Our UV2 = xatlas from scratch with texelsPerUnit from a declared min density, Unity-style "contract" margin.
4. **Texel-density rule (mechanism 7):** TD = N·sqrt(A_UV/A_3D) px/m (G4-13); bake size N = D·sqrt(A_3D_total/PE) rounded to pow2; per-chart scale by Sander 2002 α_i = sqrt(E_i/a_i)/Σ sqrt(E_k a_k) (G4-08). Reuse: formula is public; no code to port (TDC is GPL).
5. **Metric set per UV layer:** Sander L2(M), L∞(M) (normalised, ≥ 1); stretch efficiency, packing efficiency (Σ A_UV / bbox, G4-07/G4-11) and xatlas utilization (padded raster, G4-05) — report both; texture efficiency; flipped %; max/avg area and angle distortion and symmetric Dirichlet (G4-10); required resolution max 1/σ; chart count; seam (cut) length on area-normalised mesh; and, on artist data, artist correlation + cut-length excess (G4-10).
6. **Best 3 public datasets for UV tests:** (1) Shay et al. 2022 artist-UV set (18,391 meshes from 337 sources, per-mesh licences, G5-08); (2) Poly Haven CC0 models (artist UVs + PBR, cleanest licence, G5-04); (3) Khronos glTF-Sample-Assets CC0/CC-BY subset (~140 models, G5-01; exclude DamagedHelmet = CC-BY-NC). For Route B stress: GSO (CC-BY, scan UVs, G5-05).

## 6. Existing tools for the owner-note mechanisms (stall guard, chooser, glTF LOD tools, bakers)


Collector G6, 2026-12-13. Scope: M5, M6, M7, M10, M11, M12, plus new finds that touch M1-M4.
Tags: `[source read]` = I fetched the code and read it. `[fetched]` = I fetched the docs page.
`[search snippet]` = seen only in search-engine results.

**Headline find:** **farthing** (Azazel-Labs, MIT-0, pure Rust, crates.io 0.24.0, repo created
2026-11-13) covers most of the fymesher scope. It does attribute-aware QEM with strict or
permissive seams, a priced "gutter" rule for UV islands, a stall-escalation loop, LOD chains
with switch distances, geometry-only far levels, its own LSCM/ARAP unwrap with
`texels_per_unit`, and a MikkTSpace bake through a host trait. See G6-06..G6-08. Someone should
benchmark it against fymesher before more is built.

---

#### G6-01 meshoptimizer error-bounded stop: `target_error`, `result_error`, `meshopt_SimplifyErrorAbsolute` (M5)
- Source: Arseny Kapoulkine (zeux), meshoptimizer master, 2026. `raw.githubusercontent.com/zeux/meshoptimizer/master/src/meshoptimizer.h` and `.../src/simplifier.cpp` `[source read]`.
- Licence + language: MIT, C/C++.
- What it does:
  - `target_error` is "the error relative to mesh extents that can be tolerated, e.g. 0.01 = 1% deformation (unless absolute error option is used)". `result_error` returns the error reached.
  - `meshopt_SimplifyErrorAbsolute`: "Treat error limit and resulting error as absolute instead of relative to mesh extents". `meshopt_simplifyScale` converts between the two.
  - The loop stops when `pickEdgeCollapses` returns 0 ("no edges can be collapsed any more due to topology restrictions") or a pass performs 0 collapses (error limit hit).
  - Each pass sets `error_goal = 1.5 * cost of the collapse at index edge_collapse_goal`. It ends the pass early when `c.error > error_goal && c.error > result_error && triangle_collapses > triangle_collapse_goal / 6`.
  - That is a cost-ratio cutoff inside a pass, not a stop for the whole run. It is the closest relative of our "4x median" rule.
  - New flags in the header: `meshopt_SimplifyPermissive` plus per-vertex `meshopt_SimplifyVertex_Protect`, `_Priority` and `_Lock`; `meshopt_SimplifyRegularize` / `RegularizeLight`; `meshopt_SimplifyPreserveFolds` (experimental); `meshopt_SimplifyErrorClamped` (experimental, "clamp attribute error to match position error scale"); `meshopt_SimplifyPrune`.
  - New functions: `meshopt_simplifyWithUpdate` (moves positions and attributes) and `meshopt_simplifyPrune`.
- What it does that ours does not:
  - It gives a user-facing error bound in model units and reports the error reached.
  - Per-vertex Protect lets collapses cross seams except at chosen vertices.
- What ours does that it does not:
  - We stop on a refusal rate (> 50 % of popped candidates refused) combined with a cost jump.
  - meshopt has no refusal-rate signal. It simply runs out of legal collapses or hits the error bound.
- Verdict for fymesher: REUSE the idea. Add an absolute error-bound target and report `result_error` the same way. Keep our refusal-rate guard as a secondary stop, since no existing tool uses it.

#### G6-02 gltfpack simplification path (`-si`, `-se`, `-sa`, `-sp`, `-sv`, `-slb`) (M5, M10, M11)
- Source: zeux, `gltf/gltfpack.cpp` (help text) and `gltf/mesh.cpp` `simplifyMesh()` / `simplifyUvSplit()` / `simplifyProtect()`, master 2026 `[source read]`. `gltf/README.md` `[fetched]`.
- Licence + language: MIT, C++.
- What it does:
  - Options (help text):
    - `-si R`: "simplify meshes targeting triangle/point count ratio R (default: 1)"
    - `-se E`: "limit simplification error to E (default: 0.01 = 1% deviation)"
    - `-sa`: "aggressively simplify to the target ratio disregarding quality"
    - `-sp`: "permissive simplification mode to allow simplification across attribute discontinuities"
    - `-sv`: "simplify with vertex position and attribute optimization"
    - `-slb`: "lock border vertices"
  - Stall handling: "if the precise simplifier got "stuck", we'll try to simplify using the sloppy simplifier". With `-sa`, if the index count is still above target it falls back to `meshopt_simplifySloppy` with error 1e-1. That breaks attribute discontinuities.
  - UV handling:
    - TEXCOORD_0 goes into the attribute metric with weight 0, or 1 under `-sv`.
    - Vertices on UV-mirror seams (triangles of both UV winding signs) are split before simplification, and the split is undone after.
    - Under `-sp`, positions with differing UVs get `meshopt_SimplifyVertex_Protect`.
    - TEXCOORD_1 is carried along because only indices change. `-sv` is disabled when a second texcoord exists: "we don't currently update it and moving vertices may create UV distortion".
  - LOD chain: none. One ratio per call. `-slb` locks borders and has nothing to do with LOD levels.
- What it does that ours does not:
  - The UV-mirror split trick.
  - An automatic fallback to a sloppy (seam-breaking) simplifier when stuck.
  - Lossless carry of TEXCOORD_1, because vertices are never moved without `-sv`.
- What ours does that it does not:
  - We decide to stop or bake when stuck. gltfpack either stays above target or breaks the seams with sloppy.
  - We produce a chain.
- Verdict for fymesher: REUSE. Port the UV-mirror split and the Protect-vertex idea. Treat gltfpack `-si`/`-se` as the baseline comparator, not as a stall guard.

#### G6-03 Godot importer automatic LODs: `ImporterMesh::generate_lods` (M5, M11)
- Source: Godot Engine, `scene/resources/3d/importer_mesh.cpp` and `editor/import/3d/resource_importer_scene.cpp`, master 2026 `[source read]`.
- Licence + language: MIT, C++ (meshoptimizer via `SurfaceTool::simplify_with_attrib_func`).
- What it does:
  - Vertices are merged only when UV, UV2, colour and tangent match and the normals are within `lods/normal_merge_angle` (default 20.0). UV seams therefore stay discontinuities that meshopt keeps.
  - Attribute weights cover only normal (1.0) and colour (1.0). UVs are not weighted.
  - Options are `SIMPLIFY_SPARSE | SIMPLIFY_LOCK_BORDER`, `PRUNE` until a level hits 0 triangles, and `REGULARIZE` for deformable meshes.
  - Each level targets half the previous index count (`min_target_indices = 12`). `current_error = MAX(current_error*1.5, step_error)` keeps the error rising from level to level.
  - Stop rules: "if (new_index_count == 0 || (new_index_count >= current_index_count * 0.75f))", logged as "LOD stop: got N triangles when asking for M", or cumulative error > `max_mesh_error = 1.0`.
  - Each level's switch distance is `current_error * scale`.
  - `normal_split_angle` "is unused, but kept for compatibility". Import option `meshes/generate_lods` defaults to true.
- What it does that ours does not:
  - Fully automatic chain with error-derived switch distances.
  - A stall guard at chain level: stop if a halving step removes less than 25 %.
- What ours does that it does not:
  - We detect the stall inside one simplification run.
  - We fall back to re-unwrap plus bake. Godot never bakes; it just emits fewer LODs.
- Verdict for fymesher: REUSE the "< 25 % progress, stop chain" rule and the monotonic error. These are 5 lines and already proven in a shipped engine.

#### G6-04 Simplygon ReductionSettings: stop conditions and deviation targets (M5)
- Source: Microsoft Simplygon SDK v10.4.516.0, `documentation.simplygon.com/api/reference/processingandmaterialcasting/settingsobject/reductionsettings.html` `[fetched]` (truncated at 100k chars). Blog "Multiple Reduction targets and Stop conditions" `simplygon.com/posts/01634ca8-...` `[fetched]`.
- Licence + language: commercial, closed (C++ SDK, C#/Python bindings).
- What it does:
  - `ReductionTargetMaxDeviation`: "the maximum surface-deviation between the reduced geometry and the original". `...MaxDeviationEnabled`: "The reducer will stop when the set max deviation has been reached."
  - `ReductionTargetOnScreenSize` is used "to calculate the maximum surface-deviation allowed".
  - `ReductionTargetStopCondition` is Any or All. The blog says Any is "the conservative option" and All is "the aggressive option".
  - Also `TextureImportance` (UV chart boundaries), `AllowDegenerateTexCoords` (default true) and `KeepSymmetry`.
- What it does that ours does not:
  - Several targets combined with Any/All.
  - A screen-size to deviation conversion.
  - Seam importance is a weight, not a hard lock.
- What ours does that it does not:
  - A stop on refusal rate. Simplygon documents no stall heuristic, only targets.
- Verdict for fymesher: REUSE the Any/All target model (farthing copies it as `StopWhen::Any/All`). BUILD nothing new.

#### G6-05 Unreal static-mesh reduction "Max Deviation" and Nanite fallback (M5)
- Source: Epic, "Static Mesh Automatic LOD Generation" via the JSON API (`path=en-us/unreal-engine/static-mesh-automatic-lod-generation-in-unreal-engine`) `[fetched]`. Nanite page via the JSON API `[fetched]`.
- Licence + language: proprietary (UE EULA), C++.
- What it does:
  - Auto LOD by **LOD Group** presets or manual Percent Triangles. The docs example uses 50/25/12.
  - Nanite: "The Fallback Mesh is used for Nanite-enabled meshes by default. Lower the Fallback Relative Error parameter ... to use more of the source mesh's triangles."
  - The brief says UE's QuadricMeshReduction ignores MaxDeviation. I did NOT re-verify that here.
- What it does that ours does not: the relative-error fallback for Nanite. Nothing stall-related is documented.
- Verdict for fymesher: nothing to reuse for M5.

#### G6-06 farthing reducer: seams, gutter pricing, stall escalation (M5, M10; new for M1-M4)
- Source: Azazel-Labs, `github.com/Azazel-Labs/farthing`, README and `crates/farthing/src/reduce/simplify.rs` `[source read]`. crates.io API: farthing 0.24.0, updated 2026-12-07, MIT-0 `[fetched]`.
- Licence + language: **MIT-0**, pure Rust (no `unsafe`, as the README claims).
- What it does:
  - `SeamMode::Permissive` (default) crosses seams "when the attribute-aware cost says it is the cheapest collapse". `SeamMode::Strict`: "Seam vertices only slide along their seam ... reduction can stop short of a triangle target".
  - `Gutter::Priced` (default) costs island-corner cuts and UV folds ("a spill like a UV error of its depth, a fold like a seam tear"). A hard variant keeps island boundaries within half a texel at 1024².
  - Stall escalation in the main loop: "1 = open the round to every candidate, 2 = re-rank everything, 3 = stop". When nothing can collapse, it deletes the cheapest connected part under `part_protection`.
  - Targets are `target_ratio`, `target_triangles` and `max_error`, combined by `StopWhen::Any/All`. `screen_size_to_max_error()` converts screen size to an error bound.
  - It carries any number of UV sets, colours, skin weights and morphs. It returns `vertex_remap` and `source_vertex`.
  - Its own benchmark claims lower error than meshopt at matched counts and 5-9x slower speed. I did not verify this.
- What it does that ours does not:
  - The gutter/fold pricing of UV islands.
  - Part deletion when stalled.
  - Escalation before giving up.
  - Multiple UV sets carried through.
- What ours does that it does not:
  - Our stall test is explicit and measurable: 4x median of the last 32 accepted and > 50 % refused. farthing escalates on "no candidate in round", not on a cost jump.
- Verdict for fymesher: REUSE. MIT-0 allows copying code with no attribution. At minimum benchmark it head-to-head and port `Gutter::Priced`.

#### G6-07 farthing `lods` CLI and `lod_chain`, `--far-from` (M6, M11)
- Source: farthing `crates/farthing-cli/src/main.rs` `Cmd::Lods` and README `[source read]`.
- Licence + language: MIT-0, Rust.
- What it does:
  - `farthing lods model.glb -o lods/ --levels 4 --step 0.5 [--far-from N]` writes `lod0..N.glb` and `lods.json` with `switch_distance_1px = err * screen_height / (2 tan(fov/2))`. Defaults are 1080 px and 60 degrees.
  - Levels below `--far-from` use `lod_chain` with seams kept.
  - Levels from `--far-from` on use `repair::geometry_only` (UVs and normals dropped), are reduced, and get `compute_normals(60.0)`.
  - The README says "far levels baked". The CLI code does NOT call a bake: the far GLBs are geometry-only, and the comment says "re-bake those levels". Baking needs the `RenderHost` library API (G6-08).
- What it does that ours does not:
  - A per-level switch distance computed from the measured error.
  - One command for the chain.
- What ours does that it does not:
  - We choose keep-UV vs bake AUTOMATICALLY per asset (texel rule, stall). farthing's switch level is a manual `--far-from`.
  - Our CLI bakes.
- Verdict for fymesher: BUILD the chooser (nobody automates it). REUSE the 1-px switch-distance formula and the lods.json idea.

#### G6-08 farthing UV and bake: `parameterize`, `texels_per_unit`, `bake_with_host`, `bake_flattened` (M7, M12)
- Source: farthing README sections "New UVs for far levels" and "Baking through your engine" `[fetched]`. The source tree lists `bake/cast.rs`, `bake/tangents.rs` and `bake/correspondence.rs` (I did not read them).
- Licence + language: MIT-0, Rust (WASM-capable).
- What it does:
  - `parameterize(&mesh, &ParamOptions{atlas_size: 512, padding: 2, ..})`: LSCM + ARAP charts packed by the `snugly` crate. "Every chart gets the same texel density. Set `texels_per_unit` to choose that density yourself."
  - The bake supersamples 2x2 by default and dilates into the gutters. Channels are BASE_COLOR, NORMAL (converted into MikkTSpace tangent space) and ORM.
  - `bake_flattened` "copies texels and needs no host" when the materials are images in the source UVs.
  - Impostor atlases are "sized for one texel per screen pixel". HLOD error counts one atlas texel as error.
- What it does that ours does not:
  - A screen-pixel-based texture size for impostors and HLOD.
  - Host-shaded bakes, so procedural materials bake too.
  - A correspondence cache for re-bakes.
- What ours does that it does not:
  - A per-triangle texel floor (>= 64 texels per triangle) to pick the bake size. farthing uses atlas size or density instead.
- Verdict for fymesher: REUSE (MIT-0, Rust). Evaluate `bake_flattened` and `snugly` as drop-ins before extending our own baker.

#### G6-09 libigl `igl::decimate` with a user `stopping_condition` (M5)
- Source: libigl, `include/igl/decimate.h` `[source read]`.
- Licence + language: MPL-2.0, C++ header library.
- What it does:
  - A greedy priority-queue collapse with four callbacks: `cost_and_placement`, `pre_collapse`, `post_collapse` and `stopping_condition`.
  - A refused collapse gets cost infinity ("cost[ e ] = ∞").
  - "any of these functions can capture user-defined book-keeping variables". A refusal-rate guard can therefore be written as a callback.
- What it does that ours does not: the stop is a pluggable callback.
- What ours does that it does not: libigl ships no stall heuristic.
- Verdict for fymesher: BUILD (ours is already the "book-keeping callback"). Nothing to port.

#### G6-10 CGAL Surface_mesh_simplification stop predicates and visitor (M5, M10)
- Source: CGAL, `doc.cgal.org/latest/Surface_mesh_simplification/index.html` `[fetched]`.
- Licence + language: the licence is not stated on the fetched page. CGAL packages are generally GPL/commercial, but that is unverified here. C++.
- What it does:
  - Stop predicates `Edge_count_stop_predicate` and `Edge_count_ratio_stop_predicate`, plus any user predicate.
  - Visitor callbacks `OnCollected`, `OnSelected`, `OnCollapsing`, `OnNonCollapsable` and `OnCollapsed`.
  - Filters `Bounded_normal_change_filter` and `Polyhedral_envelope_filter`, the latter an error-bound envelope.
  - The page says nothing about texture coordinates.
- What it does that ours does not: the envelope filter is a hard geometric bound.
- What ours does that it does not: a refusal-rate guard. `OnNonCollapsable` would be where one counts refusals.
- Verdict for fymesher: BUILD. Licence-incompatible in any case.

#### G6-11 Simplygon pipelines: Reduction / Aggregation / Remeshing, cascaded (M6)
- Source: Simplygon 3ds Max / Maya pipeline references (SDK 10.2 to 10.4) `[search snippet]`. I did not fetch an individual page; the overview URL returned 404.
- Licence + language: commercial.
- What it does:
  - ReductionPipeline, AggregationPipeline and RemeshingPipeline each have a processor plus a MaterialCaster.
  - Remeshing "cannot preserve the original materials but can bake them".
  - Cascaded pipelines base each LOD on the previous LOD. PassthroughPipeline lets siblings share the same input.
  - The user picks the pipeline per LOD. I found no documented automatic choice.
- What it does that ours does not: aggregation and multi-object remeshing.
- What ours does that it does not: an automatic per-asset choice of keep-UV vs bake.
- Verdict for fymesher: BUILD the chooser. REUSE the cascaded/passthrough vocabulary.

#### G6-12 Unreal World Partition HLOD layer types (M6, M7)
- Source: Epic, "World Partition - Hierarchical Level of Detail", doc JSON updated 2026-12-07 `[fetched]`.
- Licence + language: proprietary, C++.
- What it does:
  - Layer types, quoted:
    - Instancing: "No new geometry or materials are generated"
    - Merged Mesh: "merged to create a single proxy mesh"
    - Simplified Mesh: "mesh simplification is performed, with the source materials baked into a single material"
    - Approximated Mesh: "remeshed into a single watertight approximation using a voxel-based approach ... Suited to dense architecture"
    - Custom Builder
    - Custom HLOD Actor
  - The user picks the type per layer ("Choosing a Layer Type").
  - Landscape HLOD has "Texture Size Policy ... automatically, based on the expected HLOD draw distance". The Simplified Mesh "Screen Size ... is computed automatically at build time from the bounds ... and the minimum distance".
- What it does that ours does not: the bake size comes from draw distance and screen size.
- What ours does that it does not: the method is chosen per asset automatically (Unreal: per layer, by the user).
- Verdict for fymesher: BUILD the chooser. Consider the "texture size from draw distance" input as an alternative to texels per triangle.

#### G6-13 Unity Asset Transformer (Pixyz) SDK 2026.4 "LOD guidelines" (M6)
- Source: `docs.unity.com/en-us/asset-transformer-sdk/2026.4/manual/sdktips/lod-guidelines` `[fetched]`.
- Licence + language: commercial; Python/C# API.
- What it does:
  - Progressive `algo.decimateTarget` ratios [50, 25, 10].
  - "For the farthest LOD levels (typically LOD3 or LOD4), you should generate a single mesh with a single baked material". Methods: "Merge and decimate ... OR use retopology" plus `bakeMaterials`.
  - "Closer LODs (LOD1-LOD2) should maintain separate meshes and materials".
- What it does that ours does not: nothing beyond a fixed rule of thumb.
- What ours does that it does not:
  - The decision is data-driven (texel budget, stall), not by LOD index.
  - The guideline gives no texel rule ("small resolution texture").
- Verdict for fymesher: BUILD. The industry practice is "bake from LOD3 on" by index, which confirms our direction.

#### G6-14 RapidPipeline (DGG) 3D Processor optimize settings (M6, M7)
- Source: `docs.rapidpipeline.com/docs/componentDocs/3dProcessor/03settingsGuide/3d-processor-optimize-settings` `[fetched]`. The rapidcompact.com docs redirect there.
- Licence + language: commercial (© Darmstadt Graphics Group).
- What it does:
  - Decimation by face count, %, vertex limit or "Deviation Percentage ... of the largest edge dimension".
  - "Preserve Mesh Borders" is on by default.
  - The remesher "will invoke the Decimator if the remeshed output exceeds this value". Remesher resolution 0 means automatic ("usually 7").
  - Bake default is 2048². "Texture Resolution Auto Scaling" gives smaller meshes smaller power-of-two sizes based on 3D size.
  - The docs describe no automatic remesh-vs-decimate choice.
- What it does that ours does not: texture-size scaling by object size across atlases.
- What ours does that it does not: a per-triangle texel floor and an automatic method choice.
- Verdict for fymesher: BUILD. Its 3D-size-proportional auto scaling is a cheap extra rule to note.

#### G6-15 Simplygon MappingImageSettings automatic texture size (M7)
- Source: SDK v10.4.148.0 `.../mappingimagesettings.html` `[fetched]`. SDK v10.4.516.0 `.../mappingimageoutputmaterialsettings.html` `[fetched]`.
- Licence + language: commercial.
- What it does:
  - `UseAutomaticTextureSize`: "If true, then texture sizes will be computed for the reduced mesh depending on its pixel size on screen." (default false)
  - `AutomaticTextureSizeMultiplier`: "Texture dimension length multiplier" (default 1.0).
  - `ForcePower2Texture` (default false).
  - Fixed sizes: `TextureWidth/Height` default 1024, `MultisamplingLevel` 2, `GutterSpace` 4.
  - `UseFullRetexturing`: "all original texcoord sets are replaced by a single new one".
- What it does that ours does not: the size is driven by on-screen pixel size, with a multiplier and power-of-2 rounding.
- What ours does that it does not: a per-triangle texel floor that guarantees bakeability of small triangles.
- Verdict for fymesher: REUSE the concept. Offer `--bake-size auto=screen:<px>` next to our 64-texel rule, with power-of-2 rounding.

#### G6-16 Unreal MaterialProxySettings `TextureSizingType` / `target_texel_density_per_meter` (M7)
- Source: Unreal Python API `MaterialProxySettings` and `TextureSizingType` (UE 5.6 pages via curl with a browser UA) `[fetched]`.
- Licence + language: proprietary.
- What it does:
  - `TextureSizingType` values: `USE_AUTOMATIC_BIASED_SIZES`, `USE_MANUAL_OVERRIDE_TEXTURE_SIZE`, `USE_SIMPLYGON_AUTOMATIC_SIZING`, `AUTOMATIC_FROM_TEXEL_DENSITY`, `AUTOMATIC_FROM_MESH_SCREEN_SIZE` and `AUTOMATIC_FROM_MESH_DRAW_DISTANCE`, plus a single-size mode.
  - Fields include `target_texel_density_per_meter` ("Target texel density"), `mesh_max_screen_size_percent` and `mesh_min_draw_distance`.
- What it does that ours does not: three automatic sizing modes (texel density per metre, screen size, draw distance).
- What ours does that it does not: a texel budget per *triangle* rather than per metre, which protects tiny triangles.
- Verdict for fymesher: REUSE the idea. A texels-per-metre mode is the established unit, so offer it alongside ours.

#### G6-17 xatlas `PackOptions::texelsPerUnit` / `resolution` (M7)
- Source: jpcy/xatlas, `source/xatlas/xatlas.h` `[source read]`.
- Licence + language: MIT, C++. Rust bindings exist (farthing benchmarks against "xatlas-rs-v2").
- What it does:
  - "Unit to texel scale. e.g. a 1x1 quad with texelsPerUnit of 32 will take up approximately 32x32 texels".
  - "If 0, an estimated value will be calculated to approximately match the given resolution."
  - The output field `Atlas::texelsPerUnit` reports the value used.
- What it does that ours does not: two-way density/resolution coupling inside the packer.
- What ours does that it does not: a texel floor on the smallest triangle.
- Verdict for fymesher: REUSE. Derive our bake size by feeding `texelsPerUnit` back from the 64-texel floor.

#### G6-18 glTF-Transform `simplify()` / `weld()` (M10, M11)
- Source: Don McCurdy, `packages/functions/src/simplify.ts` (main) `[source read]`. LICENSE `[fetched]`.
- Licence + language: MIT, TypeScript (meshoptimizer WASM).
- What it does:
  - `SimplifyOptions{ratio (default 0.0), error (default 0.0001 "fraction of mesh radius"), lockBorder (default false)}`.
  - "If error exceeds the specified 'error' threshold, the algorithm will quit before reaching the target ratio".
  - It runs `weld` first, so vertices merge only when all attributes match. UV seams stay as discontinuities.
  - It calls the positions-only `simplifier.simplify`. All attributes (TEXCOORD_n, materials) are kept as index remaps.
  - One ratio per call; there is no chain.
- What it does that ours does not: a library API inside a full glTF document model (extensions, materials untouched).
- What ours does that it does not:
  - UV-aware cost: it uses no attribute metric.
  - A chain.
  - Bake fallback.
- Verdict for fymesher: REUSE as a comparator. Its "weld then index-only simplify" is the baseline for carrying TEXCOORD_1.

#### G6-19 three.js `SimplifyModifier` (M10)
- Source: mrdoob/three.js dev, `examples/jsm/modifiers/SimplifyModifier.js` `[source read]`.
- Licence + language: MIT, JS.
- What it does:
  - It now wraps meshoptimizer ("based on meshoptimizer"): `mergeVertices`, then `MeshoptSimplifier` with attribute weights normal 0.25 and uv 0.5.
  - The comment says collapses "that would distort shading or texture seams are penalized".
  - It reads only `uv` (set 0).
- What it does that ours does not: nothing.
- What ours does that it does not: a second UV set, a stall guard and bake.
- Verdict for fymesher: no reuse. Note that the old "three.js loses UVs" claim is outdated.

#### G6-20 PMP library `decimate()` with texture-seam check (M10; also M1-M4)
- Source: pmp-library main, `src/pmp/algorithms/decimation.h/.cpp` `[source read]`. LICENSE `[fetched]`.
- Licence + language: **MIT**, C++.
- What it does:
  - `decimate(mesh, n_vertices, aspect_ratio, edge_length, max_valence, normal_deviation, hausdorff_error, seam_threshold=1e-2, seam_angle_deviation=1)`.
  - `texcoord_check(h)` makes a collapse illegal unless "texture seams [are] preserved". It runs `preprocess_collapse` to adjust texcoords.
  - The loop ends when the queue is empty.
- What it does that ours does not: a Hausdorff-error filter and a seam angle tolerance (a seam may bend slightly).
- What ours does that it does not: a stall guard. Its seam check is the same "protect seams" idea.
- Verdict for fymesher: REUSE `seam_angle_deviation` as a reference: let seams straighten within a tolerance instead of locking them.

#### G6-21 MeshLab "Quadric Edge Collapse Decimation (with texture)" (M10)
- Source: cnr-isti-vclab/meshlab, `src/meshlabplugins/filter_meshing/meshfilter.cpp` `[source read]`.
- Licence + language: GPL (MeshLab), C++ via VCGlib.
- What it does:
  - "Simplify a textured mesh ... preserving UV parametrization", after Garland and Heckbert 1998 (colour and texture QEM).
  - Parameters: `TargetFaceNum` (default fn/2), `TargetPerc`, `QualityThr` (0.3), `Extratcoordw` "Texture Weight", `PreserveBoundary`, `BoundaryWeight`, `OptimalPlacement`, `PreserveNormal` and `PlanarQuadric`.
  - It needs per-wedge texcoords. It throws "Mesh has some inconsistent tex coordinates" otherwise.
- What it does that ours does not: the UV goes into the quadric (5D QEM), so wedge UVs are optimised, not just kept.
- What ours does that it does not: a stall guard, glTF I/O, a second UV set and bake.
- Verdict for fymesher: no reuse (GPL). It remains a quality comparator.

#### G6-22 Open3D `simplify_quadric_decimation` (M10)
- Source: isl-org/Open3D main, `cpp/open3d/geometry/TriangleMeshSimplification.cpp` `[source read]`.
- Licence + language: MIT, C++/Python.
- What it does:
  - It logs "This mesh contains triangle uvs that are not handled in this function". UVs are dropped.
  - Parameters `maximum_error` (default inf) and `boundary_weight` (1.0).
- Verdict for fymesher: not usable for textured meshes.

#### G6-23 sp4cerat Fast-Quadric-Mesh-Simplification (M10)
- Source: `src.cmd/Simplify.h` `[source read]`. Header says "License : MIT".
- Licence + language: MIT, C++.
- What it does:
  - Triangles store per-corner `uvs[3]`. With the `TEXCOORD` attr flag, `update_uvs()` re-interpolates corner UVs barycentrically at the new position.
  - There is no seam detection. Interpolation across a seam smears.
- Verdict for fymesher: no reuse. It is the classic example of "keeps UVs but breaks seams".

#### G6-24 OpenMesh Decimater modules (M10)
- Source: RWTH GitLab API tree listing of `src/OpenMesh/Tools/Decimater` `[fetched]` (file list only).
- Licence + language: BSD-3 per the brief (not re-verified), C++.
- What it does:
  - Modules: ModQuadric, ModNormalFlipping, ModNormalDeviation, ModHausdorff, ModAspectRatio, ModEdgeLength, ModRoundness, ModIndependentSets and ModProgMesh, plus Mc/Mixed decimaters and an Observer.
  - There is **no texcoord/seam module**.
- Verdict for fymesher: no reuse for UV work.

#### G6-25 Rust crates: `meshopt`, `meshoptimizer-rs`, `meshopt-rs` (M10)
- Source: crates.io API `[fetched]`.
- What they are:
  - `meshopt` 0.7.0 (2026-10-17, MIT OR Apache-2.0, gwihlidal/meshopt-rs): FFI bindings to the C++ library.
  - `meshoptimizer-rs` 0.2.20 (2026-11-21, MIT, Tavrin): "Rust port of meshoptimizer 1.3 with byte-identical output", pure Rust. Covers simplification, meshlets and cluster LOD.
  - `meshopt-rs` 0.1.2 (2022, MIT, yzsolt): an older partial port.
  - A crates.io search for "simplify mesh" also returned `farthing` (G6-06) and `baozi` (I did not read it).
- What they do that ours does not: you get meshopt's Permissive/Protect simplifier and `simplifyWithUpdate` in-process from Rust.
- Verdict for fymesher: REUSE `meshoptimizer-rs` (pure Rust, MIT) as an in-tree comparator, or as a fallback simplifier for the "stalled" case.

#### G6-26 Unity 6.2+ "Mesh LOD" importer generation (M11)
- Source: Unity Manual 6000.7 "How the Mesh LOD generator works" and "Generate LODs on import" `[fetched]`.
- Licence + language: proprietary engine.
- What it does:
  - Start condition: "at least 256 triangles".
  - Stop conditions: "reaches a LOD index specified in the Limit LODs setting"; "not enough triangles ... around 64"; "The generator can't omit any more vertices."
  - "Each subsequent LOD contains approximately half the number of indices". "doesn't add any new vertices. All LODs reuse the same vertex buffer". Index buffer growth is at most 100 %.
  - The docs say nothing about UV/seam handling or the library used.
- What it does that ours does not: a shared vertex buffer, so all LODs are index ranges.
- What ours does that it does not: separate GLBs per level, bake, and a seam-aware stall guard.
- Verdict for fymesher: REUSE the "shared vertex buffer, index-range LODs" output option for keep-UV levels. It is cheap and engine-friendly.

#### G6-27 MSFT_lod glTF extension and Babylon.js loader (M11)
- Source: KhronosGroup/glTF `extensions/2.0/Vendor/MSFT_lod/README.md` `[fetched]`.
- Licence + language: spec. Babylon.js is Apache-2.0, TS.
- What it does:
  - `MSFT_lod.ids` on a node or material lists lower LODs.
  - `extras.MSFT_screencoverage` gives switch hints.
  - Known implementation: Babylon.js (node and material level, progressive loading).
- What it does that ours does not: one GLB holds the whole chain.
- Verdict for fymesher: REUSE (emit MSFT_lod plus screencoverage from our switch distances). No KHR_lod exists.

#### G6-28 NormalBake (mattscott/normalbake) (M12)
- Source: GitHub README (repo pushed 2026-12-12) `[fetched]`.
- Licence + language: MIT, C# (.NET 8), no native deps.
- What it does:
  - Bakes high-to-low into existing low UVs: normal (MikkTSpace-synced), AO, curvature, position, thickness and object ID.
  - Uses a cage/projection with a Woop watertight BVH. Output is deterministic.
  - CLI `normalbake high.obj low.obj -o out.png --res 2048 [--map ao] [--space object] [--convention dx]`.
  - It bakes no basecolor or ORM transfer from source textures, per the map list.
- What it does that ours does not: AO, curvature and thickness maps, and BC5/EXR output.
- What ours does that it does not: basecolor and PBR texture transfer, glTF I/O, and Rust.
- Verdict for fymesher: REUSE as a reference or comparator only (C#). Port the AO idea if needed.

#### G6-29 Other open high-to-low bakers found (M12)
- `zloy-pingvin/unigine-texture-baker`: MIT, C++, UNIGINE 2.22 editor plugin. "As rendered" GPU bake of albedo, shading, normals and emission onto low-poly UV0, with cages and bake groups. README `[fetched]`. Engine-bound.
- `giuliom95/baker`: C++ + Embree normal map baker, 2018, **no licence**. Listing only.
- `ffmad/bluedraft-baker`: AGPL-3.0, Rust. Recipe-driven PBR texturing of untextured GLB, NOT high-to-low. README `[fetched]`.
- `metarex21/PolyBake` (MIT) and `danielboxer/AutoLow` (GPL-3.0) are Blender add-ons. Listing only.
- Verdict for fymesher: nothing permissive and standalone for glTF PBR in Rust except farthing (G6-08).

#### G6-30 xatlas + bake: no open "xatlas bake" pipeline found (M12)
- The GitHub search found no maintained permissive standalone glTF PBR baker built on xatlas.
- Verdict for fymesher: farthing or ours. No third option.

---

### Blocked / not reached
- InstaLOD docs (optimize/remesh/imposterize settings, deviation/screen-size targets, texel density): no official page came up in two searches. Unverified.
- Houdini LOD / PolyReduce / Labs Maps Baker / "Game Res": not reached.
- Unreal "Bake Textures" modeling tool and `FMeshApproximationSettings` page: the API JSON endpoint redirects. Only the Python-API pages for MaterialProxySettings and TextureSizingType loaded.
- Simplygon: pipeline-overview URL 404. Reduction defaults for StopCondition, MaxDeviation and TextureImportance were cut off in the truncated fetch.
- Blender LOD add-ons, Marmoset, Substance, xNormal, Open3D texture transfer, nvdiffrast bake, AssetGen 2026 baker: not reached.
- CGAL licence not shown on the fetched page.
- farthing: the README's benchmark claims and the "far levels baked" CLI claim conflict with the source read (G6-07). bake/*.rs not read.

### Table
| Mechanism | Exists already? | Closest existing implementation | What it does that ours does not | Verdict |
|---|---|---|---|---|
| M5 stall guard | Partly: error bounds are standard; a refusal-rate stall rule was not found | meshoptimizer pass cutoff (1.5x goal cost) + `target_error`/`result_error`, github.com/zeux/meshoptimizer, MIT, C++. gltfpack sloppy fallback when "stuck". Godot "< 25 % progress, stop", MIT, C++. farthing stall escalation, github.com/Azazel-Labs/farthing, MIT-0, Rust | Absolute error bound plus reported error; Any/All targets; escalate/re-rank and part deletion before giving up | BUILD (keep ours) + REUSE error-bound/Any-All targets |
| M6 keep-UV vs bake chooser | No automatic per-asset chooser found | farthing `lods --far-from N` (manual), MIT-0, Rust. Simplygon pipelines, Unreal HLOD layer types, Unity Asset Transformer "bake from LOD3/4" (all manual, commercial) | Aggregation/remesh options; per-layer vocabulary | BUILD |
| M7 texel rule for bake size | Yes, in other units (screen px, texels/m, object size), not per triangle | Unreal `TextureSizingType::AUTOMATIC_FROM_TEXEL_DENSITY` / `target_texel_density_per_meter` (proprietary). Simplygon `UseAutomaticTextureSize` (screen size, pow2). xatlas `texelsPerUnit`, github.com/jpcy/xatlas, MIT, C++. farthing `texels_per_unit` | Screen-size and draw-distance driven sizing; pow2 rounding; per-metre density | REUSE (add screen/per-metre modes; keep per-triangle floor) |
| M10 carry materials / UV sets through simplification | Yes | gltfpack, MIT, C++ (TEXCOORD_1 carried index-only, UV-mirror split, Protect). glTF-Transform `simplify` (MIT, TS). farthing (any number of UV sets, MIT-0, Rust). PMP decimate seam check (MIT, C++). meshoptimizer-rs (MIT, pure Rust) | UV-mirror split; Permissive+Protect; gutter/fold pricing (farthing); seam angle tolerance (PMP) | REUSE |
| M11 one-command LOD chain | Yes | Godot `generate_lods` (auto, MIT). Unity Mesh LOD (proprietary). farthing `lods` (MIT-0, Rust, switch distance per level). MSFT_lod spec (Babylon.js). gltfpack: one ratio per call, no chain | Error-derived 1-px switch distances; shared-vertex-buffer index LODs; MSFT_lod packaging | REUSE |
| M12 open high-to-low PBR bake | Yes, but few permissive standalone ones | farthing `bake_with_host` / `bake_flattened` (MikkT normal, basecolor, ORM; MIT-0, Rust). NormalBake (MIT, C#; normal/AO/curvature only). unigine-texture-baker (MIT, engine-bound) | Host-shaded procedural materials; correspondence cache for re-bake; AO/curvature maps | REUSE (evaluate farthing first) |

## H. Entries taken over from the source survey (`out/uv_research_v02/hermes_sources.md`, state of 2026-12-13 13:22)

Only entries whose URL is not already cited in G1-G6 (several cover a topic of a G entry through another page). Every
first URL below returned HTTP 200 when re-fetched by the lane worker on 2026-12-13 (44 / 44); the GitHub repos of
Island-Preserving UV Transfer (no licence, Python, 2 stars) and texture-defrag (GPL-3.0, C++) were checked via the
GitHub API. Text is the source survey's, unedited; its `[read]` / `[abstract]` marks are its own.

#### H-01 (1) Simplifying surfaces with color and texture using quadric error metrics
- **Simplifying surfaces with color and texture using quadric error metrics** - Michael Garland, Paul S. Heckbert, 1998, IEEE Visualization 1998. https://mgarland.org/files/papers/quadric2.pdf | DOI not stated on the PDF | no code found on the page `[read]`
  Extends the quadric error metric to vertices in R^(3+m) (position plus colour, texture coordinates or normals) and contracts edges in that space.
  Section 4 "Preserving discontinuities": boundary edges get a penalty-plane quadric (perpendicular plane through the edge, large weight); the text notes that a texture seam on a cylinder forces two texture coordinates per seam vertex and so a discontinuity at each of them.
  Numbers reported: a 30,000 face model with colour and normals (9-dimensional quadrics) simplifies in under 30 seconds on a PentiumPro 200; another example needs 46 s initialisation plus 130 s simplification and about 200 MB.
  Input: triangle mesh with one attribute vector per vertex (seam vertices duplicated).
  Relevance: route A baseline; the boundary-penalty quadric is the standard way to treat a seam as a protected curve.

#### H-02 (1) Blender manual: Decimate Modifier
- **Blender manual: Decimate Modifier** - Blender Foundation, manual "latest" (search result title: Blender 5.3 Manual). https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/decimate.html | no DOI | manual text CC-BY-SA 4.0 (page footer) `[read]`
  Collapse mode options listed: Ratio, Symmetry, Triangulate, Vertex Group, Factor. No delimit option is listed under Collapse.
  "Delimit" (Normal, Material, Seam, Sharp, UVs: "Does not dissolve edges that are part of a UV map") is listed under Planar mode (limited dissolve by Angle Limit), not under Collapse.
  Numbers: none.
  Relevance: route A. Confirms from documentation that the "UVs" delimit applies to Planar decimation only; Blender's Collapse keeps UVs by interpolation, without seam locking.

#### H-03 (1) Simplygon SDK 10.4 API reference: class ReductionSettings
- **Simplygon SDK 10.4 API reference: class ReductionSettings** - Microsoft / Simplygon, SDK v10.4.391.0. https://documentation.simplygon.com/SimplygonSDK_10.4.391.0/api/reference/processingandmaterialcasting/settingsobject/reductionsettings.html | no DOI | closed source, commercial (licence terms not stated on the page) `[read]`
  Settings of the reduction processor. TextureImportance: "importance value of the UV coordinates of the Geometry, both the boundary of the UV charts, as well as the UV stretch across the triangles", relative to other feature importances, 0 disables, default 1.0. So UV chart boundaries are a weighted cost term, not a hard lock.
  ReductionTargetMaxDeviation / ReductionTargetMaxDeviationEnabled: "The reducer will stop when the set max deviation has been reached"; also an on-screen-size target and an EStopCondition enum. LockGeometricBorder locks the geometric border ("will reduce overall reduction quality"). AllowDegenerateTexCoords lets triangles reach 0 area in texture space. MaterialImportance weights material boundaries.
  Numbers: none. Algorithm internals: not stated.
  Relevance: route A. Industry reference for (a) seams as soft, weighted features, (b) an error-bounded stop rule (max deviation), i.e. the stall-guard idea exists as a product setting.

#### H-04 (1) InstaLOD Studio documentation: Optimize (mesh operation)
- **InstaLOD Studio documentation: Optimize (mesh operation)** - InstaLOD GmbH, undated. https://docs.instalod.io/Products/InstaLOD_Studio/Mesh_Operations/Optimize | no DOI | closed source, commercial (licence not stated on the page) `[read]`
  Polygon optimiser with targets Percent Triangles, Absolute Triangles, Screen Size In Pixels, Maximum Deviation ("Optimizes as far as possible until a specified quality threshold is reached"; suggested use: Percent Triangles 0 % plus a Maximum Deviation value).
  Feature importances: Boundary, Texture ("importance of textures and UVs"; can be Off for bad UVs), Shading, Silhouette, Skinning. Advanced: "Lock Splits: Locks vertices along a UV boundary. Enabling this feature can fix texture stretching on models with very bad UVs"; Lock Boundaries locks mesh boundary vertices.
  So the default is unlocked UV boundaries with a weighted texture term; locking is an opt-in.
  Numbers: none.
  Relevance: route A. Second commercial tool where seam locking is optional and off by default, plus a deviation-bounded stop rule.

#### H-05 (1) Unreal Engine API: FMeshReductionSettings
- **Unreal Engine API: FMeshReductionSettings** - Epic Games, Unreal Engine 5.6 documentation. https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/Engine/FMeshReductionSettings?application_version=5.6 | no DOI | engine source available under the Unreal Engine EULA (licence not stated on the page) `[read]`
  Per-LOD reduction settings struct (MeshReductionSettings.h). Fields include TerminationCriterion (EStaticMeshReductionTerimationCriterion), MaxNumOfTriangles, MaxDeviation ("maximum distance in object space by which the reduced mesh may deviate from the original mesh"), TextureImportance ("Higher values reduce texture stretching"), SilhouetteImportance ("Higher values minimize change to border edges"), VertexColorImportance, HardAngleThreshold, WeldingThreshold, bKeepSymmetry, bRecalculateNormals, bGenerateUniqueLightmapUVs.
  No field on the page locks UV seams; UV handling is an importance weight.
  Numbers: none.
  Relevance: route A (soft texture term, deviation-based termination) and route B / group 4 (bGenerateUniqueLightmapUVs = a re-unwrapped second UV set per LOD).

#### H-06 (1) gltfpack (README and gltfpack.cpp option list)
- **gltfpack (README and gltfpack.cpp option list)** - Arseny Kapoulkine, meshoptimizer repository. https://raw.githubusercontent.com/zeux/meshoptimizer/master/gltf/README.md and https://raw.githubusercontent.com/zeux/meshoptimizer/master/gltf/gltfpack.cpp | no DOI | code https://github.com/zeux/meshoptimizer/tree/master/gltf, MIT (README: "under the terms of MIT License") `[read]`
  Command-line glTF / GLB optimiser. Simplification options in the help text: `-si R` (target triangle ratio), `-se E` (error limit, default 0.01 = 1 % deviation), `-sv` (simplify with vertex position and attribute optimisation), `-sp` (permissive mode, "allow simplification across attribute discontinuities"), `-sa` (aggressive, disregards quality), `-slb` (lock border vertices). Texture options `-ts R` / `-tl N` scale or limit texture dimensions; `-vt N` quantises UVs (default 12 bit).
  Keeps glTF materials through simplification; README lists KHR_materials_* extensions, KHR_texture_transform, KHR_materials_variants as fully supported.
  The fetched README and help text contain no option that writes several LODs in one run; one ratio per invocation. No UV re-unwrap, no baking.
  Numbers: none.
  Relevance: route A. Existing one-command "simplify a glTF and keep materials / textures"; a LOD chain needs one call per ratio.

#### H-07 (1) glTF-Transform: simplify() and unwrap() functions (source)
- **glTF-Transform: simplify() and unwrap() functions (source)** - Don McCurdy. https://raw.githubusercontent.com/donmccurdy/glTF-Transform/main/packages/functions/src/simplify.ts and https://raw.githubusercontent.com/donmccurdy/glTF-Transform/main/packages/functions/src/unwrap.ts | no DOI | code https://github.com/donmccurdy/glTF-Transform, MIT (LICENSE.md fetched), TypeScript `[read]`
  simplify(): wraps MeshoptSimplifier.simplify with options ratio (default 0.0), error (default 0.0001 = 0.01 % of mesh radius), lockBorder (default false); it passes indices and positions only (stride 3) to the simplifier, then compacts the primitive, so UVs are kept through the index buffer and are not part of the cost. Quits before the target ratio if the error limit is exceeded.
  unwrap() / unwrapPrimitives(): generates texture coordinates with the watlas package (source comments call its output "xatlas UVs") into a chosen TEXCOORD index (default 0), options overwrite, groupBy 'primitive' / 'mesh' / 'scene', per-primitive texel density weights ("Texel space in the atlas is allocated proportionally with geometry dimensions in local space").
  Numbers: none. No baking function in the two fetched files.
  Relevance: route A (materials and all vertex attributes survive simplification in a glTF document model) and route B (xatlas unwrap into TEXCOORD_1 for lightmap / bake sets).

#### H-08 (1) Godot Engine: automatic mesh LOD (docs "Mesh level of detail" and ImporterMesh::generate_lods source)
- **Godot Engine: automatic mesh LOD (docs "Mesh level of detail" and ImporterMesh::generate_lods source)** - Godot contributors. https://docs.godotengine.org/en/stable/tutorials/3d/mesh_lod.html and https://raw.githubusercontent.com/godotengine/godot/master/scene/resources/3d/importer_mesh.cpp | no DOI | code https://github.com/godotengine/godot (licence not stated on the two fetched pages) `[read]`
  LOD meshes are generated on import for 3D scenes (glTF, .blend, Collada, FBX) with meshoptimizer; not automatic for OBJ.
  generate_lods(): merges vertices only when UV, UV2, normal, tangent and colour are close (so UV seams stay as separate vertices), then loops `while (current_indices.size() > min_target_indices * 2)` calling the simplify-with-attributes function with 6 attributes (3 normal with weight 1.0, 3 colour if present); UVs are not attributes in the cost. max_mesh_error = 1.0; geometric boundary locked when the mesh has several material subsets; small components pruned; SIMPLIFY_REGULARIZE for deformable meshes; error accumulated as max(current_error * 1.5, step_error) and stored as LOD distance.
  Output is index buffers per LOD over the original vertex array (no new UVs, no baking).
  Numbers: none.
  Relevance: route A. An open LOD-chain generator with a loop-until-stalled structure and a monotone error rule for LOD switching.

#### H-09 (1) Unreal Engine: Static Mesh Automatic LOD Generation
- **Unreal Engine: Static Mesh Automatic LOD Generation** - Epic Games, UE 5.6 documentation. https://dev.epicgames.com/documentation/unreal-engine/static-mesh-automatic-lod-generation-in-unreal-engine?application_version=5.6 | no DOI | engine source under Unreal Engine EULA (not stated on page) `[read]`
  LOD chain from the editor: LOD Group presets from BaseEngine.ini (example on page: `HighDetail=(NumLODs=6,LODPercentTriangles=50,PixelError=6)`) or manual per-LOD Percent Triangles (example 75 / 25 / 12 %).
  States that it uses "quadratic mesh simplification" (edge collapse ranked by visual difference) and that "Auto Compute LOD Distances" derives the switch screen size from the error each collapse adds.
  UV seam handling: not stated on this page.
  Relevance: route A; reference for a LOD-chain preset format (number of LODs, percent per step, pixel error).

#### H-10 (2) PartUV: Part-Based UV Unwrapping of 3D Meshes
- **PartUV: Part-Based UV Unwrapping of 3D Meshes** - Zhaoning Wang, Xinyue Wei, Ruoxi Shi, Xiaoshuai Zhang, Hao Su, Minghua Liu, 2025, SIGGRAPH Asia 2025 Conference Papers (arXiv v2 17 Feb 2026). https://arxiv.org/pdf/2511.16659 , https://www.zhaoningwang.com/PartUV , https://raw.githubusercontent.com/EricWang12/PartUV/main/README.md | arXiv:2511.16659 | code https://github.com/EricWang12/PartUV, Apache-2.0 (LICENSE file section 1 "Project License"; the file has further sections for bundled parts) `[read]`
  Seam placement: top-down. A learned part-feature field (PartField) gives a hierarchical part tree; the tree is searched top-down and each node is tested for flattening with ABF under a user distortion threshold; geometric heuristics ("Normal", "Merge") split parts further (cylinders, spheres). Goal stated: every chart below the distortion threshold with the fewest charts. Packing: own, Blender (bpy) or UVPackmaster (needs a UVPackmaster licence); can pack one atlas per part.
  Islands: part-aligned (semantic parts); no straightening or axis alignment step is described in the fetched text.
  Numbers, Table 1 (read from flattened PDF text, order Blender Smart UV / xatlas / PartUV): Common Shapes (24 shapes) average charts 1360.3 / 974.8 / 48.6, median charts 332.5 / 301.0 / 16.5, median seam length 44.7 / 42.9 / 16.6, angular distortion 0.906 / 0.987 / 0.990 (higher is better), time 0.3 / 77.9 / 39.4 s. PartObjaverseTiny (200 shapes) average charts 1509.2 / 1142.1 / 544.8, median 647.5 / 491.5 / 177.0, time 0.2 / 4.4 / 10.1 s. Also Trellis (114 AI-generated meshes) and ABC.
  Runtime stated as "a few to several tens of seconds"; needs a CUDA GPU (PyTorch) per README. Non-manifold edges are split as seams. Comparison with artist UVs or user study: none found in the fetched text.
  Relevance: route B. Open, permissive candidate for the "few large islands" unwrap of a 500-50,000 triangle LOD; directly addresses the Smart UV fragmentation numbers of the brief.

#### H-11 (2) Auto-Regressive Surface Cutting (SeamGPT)
- **Auto-Regressive Surface Cutting (SeamGPT)** - Yang Li, Victor Cheung, Xinhai Liu, Yuguang Chen, Zhongjin Luo, Biwen Lei, Haohan Weng, Zibo Zhao, Jingwei Huang, Zhuo Chen, Chunchao Guo (Tencent Hunyuan and others), 2025, arXiv preprint (venue not stated in the PDF). https://arxiv.org/pdf/2506.18017 and https://victorcheung12.github.io/seamgpt | arXiv:2506.18017 | project page shows a "Code" link label; repository URL and licence not stated in the fetched text `[read]`
  Seam placement: learned. Point clouds sampled on mesh vertices and edges condition a GPT-style transformer that predicts seam segments as quantised 3D coordinates, one token at a time. Trained on artist seams extracted from UV-mapped meshes of Objaverse, Objaverse-XL and 3D-FUTURE (1.9 million objects after filtering, then fine-tuning on a subset).
  Islands: aims at artist-style, semantically meaningful cuts; flattening is done by a separate parameteriser.
  Numbers: Table 1 (Flatten-Anything benchmark, face distortion, average) xatlas 18.37, Nuvo 52.95, FAM 86.95, SeamGPT 13.04; Table 2 (Toys4K, average) xatlas 1.98, Nuvo 12.63, FAM 8.52, SeamGPT 1.95. User study (Table 3), 20 professional 3D artists, 5-point scale, average Boundary / Editability: xatlas 3.30 / 3.09, Nuvo 1.30 / 1.32, FAM 1.88 / 1.63, Edge-CLS 3.09 / 2.77, SeamGPT 4.00 / 4.02.
  Limits: "degraded performance on meshes exceeding 20K triangular faces", remeshing needed above that. Runtime: see SeamCrafter entry (446 s on Toys4K in that paper's Table 1).
  Relevance: route B, readable UV0. Evidence that artist-seam imitation is measurable by artist rating; mesh-size limit fits low-poly LODs.

#### H-12 (2) ArtUV: Artist-style UV Unwrapping
- **ArtUV: Artist-style UV Unwrapping** - Yuguang Chen, Xinhai Liu, Yang Li, Victor Cheung, Zhuo Chen, Dongyu Zhang, Chunchao Guo, 2025, arXiv (search result lists an ICLR 2026 proceedings page; not fetched). https://arxiv.org/pdf/2509.20710 and https://chenyg59.github.io/ArtUV | arXiv:2509.20710 | code: project page says "Code(Coming Soon)"; no code found `[read]`
  Two stages: seams from SeamGPT; then a rough UV from an optimisation-based method plus the mesh goes into an auto-encoder that refines it into an "artist-style" UV map (clean boundaries, space utilisation, semantic coherence; losses include silhouette, distortion, overlap terms).
  Numbers: Table 1 (ArtUV-200K benchmark; Distortion / Utilisation % / Artist-Level): Blender 9.85 / 62.74 / 3.34, Maya 9.66 / 67.53 / 1.32, 3ds Max 11.88 / 67.01 / 1.53, Artist-manual 10.90 / 70.08 / 4.12, ArtUV 9.52 / 72.57 / 4.22. Artist-Level = user study, 10 cases, 30 professional 3D artists, five-point Likert scale of similarity to artist-created UV maps. Table 2 (FAM benchmark; Distortion / Runtime s / Fragments): xatlas 9.44 / 80.4 / 1292, Nuvo 32.24 / 2925.8 / 1, FAM 76.28 / 5656.3 / 1, ArtUV 8.91 / 36 / 14.
  Limits: quality depends on the seams; GPU memory "not exceeding 10 GB when the model contains fewer than 1000 faces".
  Relevance: route B, readable UV0. The only fetched source that reports a score above "Artist-manual" on an artist rating (4.22 against 4.12, 10 cases); no code.

#### H-13 (2) SeamCrafter: Enhancing Mesh Seam Generation for Artist UV Unwrapping via Reinforcement Learning
- **SeamCrafter: Enhancing Mesh Seam Generation for Artist UV Unwrapping via Reinforcement Learning** - Duoteng Xu, Yuguang Chen, Jing Li, Xinhai Liu, Xueqi Ma, Zhuo Chen, Dongyu Zhang, Chunchao Guo, 2025, arXiv v2 26 Sep 2025. https://arxiv.org/pdf/2509.20725 | arXiv:2509.20725 | no code found in the PDF text (project page https://chenyg59.github.io/SeamCrafter named, not fetched) `[read]`
  Seam placement: autoregressive GPT-style seam generator conditioned on point clouds, dual-branch encoder (points on vertices / edges for topology, uniform surface samples for geometry), then fine-tuning with Direct Preference Optimization on preference pairs from a seam-evaluation framework that scores UV distortion and fragmentation.
  Numbers, Table 1 (flattened text; order xatlas / Nuvo / FAM / SeamGPT / ours without DPO / ours with DPO): Toys4K distortion 1.86 / 11.43 / 8.05 / 1.85 / 1.41 / 1.39, fragments 44.71 / - / - / 7.86 / 11.57 / 7.28, runtime 19.28 / 2569.06 / 3090.06 / 446.11 / 51.43 / 50.67 s. AIGC-100 fragments 135.42 / - / - / 68.77 / 45.12 / 33.72, runtime 2.56 / 2154.23 / 3544.78 / 29.39 / 8.73 / 13.55 s. Table 2: optimising distortion only gives 2.18 distortion with 127.20 fragments; joint DPO 10.63 / 33.72.
  Distortion = average conformal energy over faces; fragmentation = number of UV islands. User study: none found in the fetched text.
  Relevance: route B. Shows the distortion-versus-island-count trade-off as an explicit two-metric preference; same data pipeline as SeamGPT.

#### H-14 (2) SeamFlow: Structure-Aware Flow Matching on Edge Probabilities for Artist-Like UV Unwrapping
- **SeamFlow: Structure-Aware Flow Matching on Edge Probabilities for Artist-Like UV Unwrapping** - Yuming Zhao, Zangyueyang Xian, Qijian Zhang, Rendong Liang, Qin Jia, Ying He, Junhui Hou (CityU Hong Kong, Meshy AI, Bambu Lab, NTU), 2026, SIGGRAPH Asia 2026 Conference Papers (per PDF footer). https://arxiv.org/pdf/2609.04751 | arXiv:2609.04751 | no code found in the PDF text `[read]`
  Seam placement: learned; flow matching in a continuous per-edge probability space (each mesh edge gets a seam probability), with a global condition; seams lie on mesh edges. Trained on 350,000 Objaverse models with UVs and "expert-crafted seam layouts", tested on 2,000 unseen models.
  Numbers, Table 1 (Blender / xatlas / PartUV / Nuvo / FlexPara / OptCuts / SeamFlow / GT): angle distortion 1.69 / 0.14 / 0.13 / 1.34 / 0.36 / 0.18 / 0.12 / 0.22; islands 202.8 / 178.0 / 47.4 / 8.0 / 5.4 / 19.06 / 28.72 / 21.2; time 0.25 / 3.75 / 7.94 / 526 / 312 / 4.71 / 5.63 s; mean dihedral angle along seams 53.59 / 56.65 / 55.97 / 44.92 / 42.10 / 32.44 / 67.59 / 64.81 degrees (seams on creases score higher).
  Ablation: autoregressive baseline (SeamGPT-style) 11.46 s against 5.63 s. User study (Table 3), share of participants picking each method as best: Blender 3.5 %, FlexPara 7.8 %, Nuvo 0 %, OptCuts 4.3 %, PartUV 4.3 %, xatlas 19.1 %, SeamFlow 61.0 % (number of participants not extracted).
  Limits: context length on meshes with very many edges.
  Relevance: route B. Edge-probability output is easy to combine with a classical cut-and-flatten back end; reports GT artist values for the same metrics.

#### H-15 (2) GraphSeam: Supervised Graph Learning Framework for Semantic UV Mapping
- **GraphSeam: Supervised Graph Learning Framework for Semantic UV Mapping** - Fatemeh Teimury, Bruno Roy, Juan Sebastian Casallas, David MacDonald, Mark Coates (McGill, Autodesk), 2020, arXiv v2 3 Dec 2020. https://arxiv.org/pdf/2011.13748 | arXiv:2011.13748 | no code found in the PDF text `[read]`
  Seam placement: supervised edge classification with graph neural networks (GCN, GAT, GraphSAGE, GIN; 3 layers, 64 hidden units; weighted cross-entropy 100:1 because fewer than 10 % of edges are seams) trained on artist seams, then graph post-processing: a Distortion Steiner Tree step adds missing seams, skeletonisation removes small shells.
  Aim stated: replicate an artist's "seam style"; Autocuts and OptCuts "fail to produce semantic seam styles". Data: Autodesk Character Generator characters; augmentation and decimation tools so artists can build their own training set.
  Numbers: Table 1 reports FPR / TPR / accuracy of seam detection against ground truth and average distortion and shell count before and after post-processing, with OptCuts and Autocuts columns; ground-truth artist layouts have 10 shells (flattened table, other values not reliably assignable). Table 2: after post-processing distortion drops from 0.524 to 0.135 (GAT + DST).
  Relevance: route B, readable UV0 for rigged characters; early evidence (2020) that per-edge seam classification can reproduce a studio seam convention on a character family.

#### H-16 (2) Nuvo: Neural UV Mapping for Unruly 3D Representations
- **Nuvo: Neural UV Mapping for Unruly 3D Representations** - Pratul P. Srinivasan, Stephan J. Garbin, Dor Verbin, Jonathan T. Barron, Ben Mildenhall (Google Research), 2023, arXiv v1 11 Dec 2023. https://arxiv.org/pdf/2312.05283 | arXiv:2312.05283 | no official code found in the PDF text (a third-party implementation https://github.com/ruiqixu37/Nuvo is named in the Flatten Anything paper) `[read]`
  Per-shape optimisation of a neural field that assigns each surface point to one of n charts (n = 1, 2, 8, 32 tested) and maps it to UV, with losses for bijectivity, conformality, stretch and chart compactness; works on point samples, so it accepts NeRF density fields and bad meshes.
  Islands: chart count is fixed by the user; no semantic or artist criteria.
  Numbers: runtime "~20 minutes" per mesh, "~40" on NeRF density; comparison text: OptCuts "over 2 hours" for the bunny mesh (72K vertices), "over 35 hours" for the lion mesh; xatlas "~2 minutes" on bunny and "~40 minutes" on lion. Table 2: "Boundary" (fraction of rendered pixels not on chart boundaries) and "Editability" metrics against NeuTex, xatlas, Blender Smart UV, OptCuts.
  Limits stated: bijectivity is not guaranteed.
  Relevance: route B, low. Per-shape optimisation time is 2 to 3 orders above the classical tools; the Boundary / Editability metrics are reused by later papers (SeamGPT user study names).

#### H-17 (2) Flatten Anything: Unsupervised Neural Surface Parameterization (FAM)
- **Flatten Anything: Unsupervised Neural Surface Parameterization (FAM)** - Qijian Zhang, Junhui Hou, Wenping Wang, Ying He, 2024, NeurIPS 2024 (venue per the MeshQuery reference list; arXiv v2 26 Oct 2024). https://arxiv.org/pdf/2405.14633 | arXiv:2405.14633 | code https://github.com/keeganhk/FlattenAnything (URL from the paper; README fetch returned 404 on branch main, licence not verified) `[read]`
  Per-shape unsupervised optimisation of sub-networks for cutting, deforming, unwrapping and wrapping in a bi-directional cycle (3D to 2D to 3D); learns the cutting seam itself; global (single-chart) parameterisation of point-sampled surfaces of any topology.
  Numbers: Table 1 conformality against SLIM on 8 open surfaces (for example human-face SLIM 0.635, FAM 0.074); Table 5 optimisation time "around 18 min" for FAM, 17 to 40 min for SLIM on the same models.
  Islands: 1 chart; later papers report high distortion and long runtime for it on their benchmarks (ArtUV Table 2: distortion 76.28, 5656.3 s).
  Follow-up: FlexPara (arXiv:2504.19210, Zhao, Zhang, Hou, Xia, Wang, He; abstract page https://arxiv.org/abs/2504.19210 fetched) adds multi-chart parameterisation with learned chart assignment.
  Relevance: route B, low for production; it is the common weak baseline in the 2025-2026 seam papers.

#### H-18 (2) UVAtlas (isochart texture atlasing)
- **UVAtlas (isochart texture atlasing)** - Microsoft, README dated October 29, 2025; repository archived (GitHub API: archived true). https://raw.githubusercontent.com/microsoft/UVAtlas/main/README.md and https://api.github.com/repos/microsoft/UVAtlas | no DOI | code https://github.com/microsoft/UVAtlas, MIT, C++ `[read]`
  Library and command-line tool (UVAtlasTool) "for creating and packing an isochart texture atlas". API: UVAtlasCreate, UVAtlasPartition, UVAtlasPack, UVAtlasComputeIMTFromTexture / FromSignal (signal-specialised atlases), UVAtlasApplyRemap.
  Seam placement: Iso-charts (Zhou et al. 2004): stretch-driven spectral clustering with a user stretch bound, graph-cut boundary optimisation (see Iso-charts entry).
  README states: "This project is 'archived' ... use of it for new projects is not recommended". Builds with Visual Studio, clang, MinGW, and GCC 11 under WSL.
  Numbers: none in README.
  Relevance: route B. Existing open implementation with an explicit stretch bound (chart count against stretch trade-off) and signal-aware chart sizing; maintenance status is the risk.

#### H-19 (2) D-Charts: Quasi-Developable Mesh Segmentation
- **D-Charts: Quasi-Developable Mesh Segmentation** - Dan Julius, Vladislav Kraevoy, Alla Sheffer, 2005, Eurographics 2005 (Computer Graphics Forum 24(3)). https://cs.ubc.ca/~vlady/dcharts/EG05.pdf | DOI 10.1111/j.1467-8659.2005.00883.x (from the Wiley URL in search results) | no code found `[read]`
  Lloyd-style segmentation into nearly developable charts with a developability metric (proxy = cone / axis + angle fitted per chart), so atlas distortion is bounded during segmentation; charts also scored for compactness and straight boundaries.
  Numbers: fandisk (10K faces) under 10 s; gargoyle (20K faces) 100 s; bunny / feline up to 500 s on a P4 3 GHz. Table 1 reports L2 stretch, L-infinity stretch (Sander 2001) and L2 shear against Iso-charts with the same or fewer charts.
  Relevance: route B. Mechanical / hard-surface models split into their developable parts, which coincides with how artists cut hard-surface props; xatlas lists it as background.

#### H-20 (2) Least Squares Conformal Maps for Automatic Texture Atlas Generation (LSCM)
- **Least Squares Conformal Maps for Automatic Texture Atlas Generation (LSCM)** - Bruno Levy, Sylvain Petitjean, Nicolas Ray, Jerome Maillot, 2002, SIGGRAPH 2002. https://brunolevy.github.io/papers/LSCM_SIGGRAPH_2002.pdf | DOI 10.1145/566654.566590 (from ACM URL in search results) | no code on the page; used inside xatlas according to the PartUV paper `[read]`
  Quasi-conformal parameterisation as a least-squares form of the Cauchy-Riemann equations: unique minimum, independent of mesh resolution, handles large charts with complex borders. Also proposes feature-based segmentation into charts "with natural shapes" and a packing algorithm.
  States the motivation that matters here: earlier atlas methods "generate a large number of small charts with simple borders" and "discontinuities between the charts cause artifacts, and make it difficult to paint large areas".
  Numbers: timings in the paper (not extracted).
  Relevance: route B. Flattening kernel used by xatlas (per PartUV's description of xatlas). The abstract claims the map "cannot generate triangle flips".

#### H-21 (2) ABF++: Fast and Robust Angle Based Flattening
- **ABF++: Fast and Robust Angle Based Flattening** - Alla Sheffer, Bruno Levy, Maxim Mogilnitsky, Alexander Bogomyakov, 2005, ACM Transactions on Graphics (PDF marked "Temporary version - In print"). https://www.cs.ubc.ca/~sheffa/papers/abf_plus_plus.pdf | DOI not stated on the PDF | implementations: Blender "Angle Based" unwrap (default per Blender 4.3 release notes), PartUV uses ABF `[read]`
  Angle-space conformal flattening with a reduced linear system per iteration and a hierarchical solver; "parameterizes meshes of hundreds of thousands and millions of triangles within minutes"; hierarchical mode "millions of faces in seconds" with a small distortion increase; no flipped triangles.
  Needs a disk-topology chart (cuts given).
  Relevance: route B. Per-chart flattener (abstract: "provably valid conformal parameterizations with low stretch"); PartUV uses ABF as its per-part flattening test.

#### H-22 (2) Scalable Locally Injective Mappings (SLIM)
- **Scalable Locally Injective Mappings (SLIM)** - Michael Rabinovich, Roi Poranne, Daniele Panozzo, Olga Sorkine-Hornung, 2017, ACM Transactions on Graphics. https://igl.ethz.ch/projects/slim/SLIM2017.pdf | DOI not stated on the PDF | reference implementation in libigl (repository licence field on GitHub API: GPL-3.0; repository description says "MPL-2.0-licensed"), used by Blender 4.3 "Minimum Stretch" `[read]`
  Minimises flip-preventing distortion energies (symmetric Dirichlet and others) by reweighted local / global proxy iterations with line search; result is locally injective. Needs an initial injective map (for example Tutte) and given cuts.
  Numbers: per-iteration time 0.6 s at 0.6M faces up to 22.7 s at 10M faces (Fig. 1); a mesh with over 25 million triangles in 80 minutes, 40 iterations; 2 to 6 times faster than Kovalsky et al. 2016 on simple data, up to 14 times on hard models.
  Relevance: route B. Isometric (stretch-minimising) flattener for a fixed seam set; at 500-50,000 triangles the cost is negligible.

#### H-23 (2) Blender 4.3 release notes: new unwrapping method "Minimum Stretch"
- **Blender 4.3 release notes: new unwrapping method "Minimum Stretch"** - Blender Foundation, 2024 (release 4.3). https://developer.blender.org/docs/release_notes/4.3/modeling/ | no DOI | Blender source, GPL (file headers GPL-2.0-or-later) `[read]`
  "A new iterative unwrapping method has been added which can deliver results with less distortion by iteratively refining the result"; available in Unwrap and Live Unwrap; "uses the SLIM algorithm (Scalable Local Injective Mappings) internally" (commit 788bc5158e). Methods listed: Minimum Stretch (SLIM), Conformal, Angle Based (default).
  It is a flattener: seams still come from the user or from another operator (Smart UV Project, seams from islands).
  Numbers: none.
  Relevance: route B. Replaces angle-based flattening inside the existing Blender bake route without new code; does not change island count.

#### H-24 (2) Autocuts: Simultaneous Distortion and Cut Optimization for UV Mapping
- **Autocuts: Simultaneous Distortion and Cut Optimization for UV Mapping** - Roi Poranne, Marco Tarini, Sandro Huber, Daniele Panozzo, Olga Sorkine-Hornung, 2017, ACM Transactions on Graphics (SIGGRAPH Asia 2017). https://igl.ethz.ch/projects/autocuts/autocuts-SA-2017-poranne-et-al.pdf and https://api.github.com/repos/Roipo/Autocuts | DOI not stated on the PDF | code https://github.com/Roipo/Autocuts, MPL-2.0, C++ (last push 2018-04-24) `[read]`
  Seam placement: joint optimisation. Starts from a triangle soup and minimises distortion plus an edge "separation" energy with homotopy, so edges drift to seam or non-seam and are snapped; interactive tools (move vertices, paint regions that attract or repel seams, bounding boxes for packing, overlap removal).
  Numbers: one iteration 15 ms for 3K triangles, about 100 ms for 20K triangles, roughly linear; runs until the user stops it. Quad meshes: cuts never split quads (Fig. 12).
  States that segmentation-first methods give patches "smaller and more numerous than desirable" and forbid cuts inside a patch, unlike "typical manually designed" layouts.
  Relevance: route B. Interactive rather than batch; convergence depends on initialisation (GraphSeam's criticism).

#### H-25 (2) Boundary First Flattening (BFF)
- **Boundary First Flattening (BFF)** - Rohan Sawhney, Keenan Crane, application page (paper: ACM Transactions on Graphics; year not stated on the fetched page; version history v1.1 January 2019). https://geometrycollective.github.io/boundary-first-flattening/ and https://api.github.com/repos/GeometryCollective/boundary-first-flattening | DOI not stated | code https://github.com/GeometryCollective/boundary-first-flattening, MIT, C++, command-line interface `[read]`
  Conformal flattening with direct control of the boundary (length or angle data): automatic minimal-area-distortion map, flattening to a polygon with sharp corners such as a rectangle, automatic or manual cone singularities to cut area distortion, seamless maps, bin packing (v1.3). "interactive editing of meshes with millions of triangles". Supports arbitrary topology, quad and polygon meshes since v1.1. SGP 2019 Outstanding Software Project Award.
  Seam placement: cuts through automatically placed cones; not semantic.
  Numbers: none on the page.
  Relevance: route B, readable UV0. The only fetched open tool that can force an island boundary to a rectangle / given corner angles, i.e. the classical counterpart of "straightened borders".

#### H-26 (2) Variational Surface Cutting
- **Variational Surface Cutting** - Nicholas Sharp, Keenan Crane, 2018, SIGGRAPH 2018 / ACM Transactions on Graphics. https://www.cs.cmu.edu/~kmcrane/Projects/VariationalCuts/ and https://api.github.com/repos/nmwsharp/variational-surface-cutting | DOI not stated on the page | code https://github.com/nmwsharp/variational-surface-cutting, GPL-2.0, C++ (research code) `[abstract]`
  Seam placement: a flow on the cut curve that directly minimises the distortion induced by cutting and flattening (shape derivative of the Yamabe equation), integrated with an Eulerian scheme; cuts are not restricted to mesh edges; can take user data "such as importance or occlusion".
  Numbers: not on the fetched page.
  Relevance: route B, low to medium. Cuts off mesh edges need remeshing, which conflicts with a fixed low-poly LOD; visibility / occlusion weighting of seams is the reusable idea.

#### H-27 (2) RizomUV C++ Library (product page)
- **RizomUV C++ Library (product page)** - Rizom-Lab, undated. https://rizomuv.com/c-library | no DOI | closed source, commercial SDK ("Ask for a quote"), Windows and Linux `[read]`
  Claims a full automatic pipeline "From 3D geometry to packed UVs": auto segmentation + unfold with "Minimal island count and minimal distorsion", then GPU (CUDA) / multithreaded CPU packing with "Maximum coverage, no overlaps, padding respected". The "Full Auto Generation algorithm utilizes an iterative approach to efficiently segment the input", with parameters to trade texture memory against distortion.
  Unfold: "hundreds of thousands of triangles, in seconds", with or without overlaps / flips, constraints on edge orientations and point positions, pinning by weight maps. Packing: "tens of thousands of islands in a second", grouping, locking, stacking, per-shell texel density; "Texel Density from Ambient Occlusion"; "Optimize" stretch reducer.
  Seam method details, island counts, comparisons with artists: not stated on the page.
  Relevance: route B. Commercial state of practice for unfold-with-edge-orientation-constraints (straight borders) and density-aware packing; no open code.

#### H-28 (2) Unwrella-IO documentation: Unwrapping Options
- **Unwrella-IO documentation: Unwrapping Options** - 3d-io GmbH, undated. https://docs.3d-plugin.com/unwrella-io/05_unwrapping-options/01_uio_unwrapping_options | no DOI | closed source, commercial (licence terms on other pages, not fetched) `[read]`
  Three unwrap modes: Hard Surface ("based on angle detection", fast, for mechanical forms), Organic (analyses curvature, places "UV seams along natural transitions", then unfolds and relaxes into "pelted UV charts"; for clean quad topology), Mosaic (for triangulated / scanned surfaces; "minimize UV stretching while keeping the number of UV charts as low as possible"). Two packing methods; "Keep" mode leaves existing UVs.
  Multi-channel UVs: supports up to 8 UV channels with a Source -> Target workflow: keep the original layout in channel 0 and pack into channel 1; documented use: "UV Channel 0 might contain the base UV set with proportionally packed UV islands. UV Channel 1 could be used to pack all UV data with larger padding, optimizing it for light map calculations". Page lists channel limits: Unreal 8, Unity 4, 3ds Max up to 99.
  Numbers: none.
  Relevance: route B and the multi-layer UV design: a shipped product documents exactly the "readable UV0 + repacked UV1 with larger padding" pattern.

#### H-29 (2) Houdini: UV Auto Seam, UV Flatten 3.0 and Labs Auto UV geometry nodes
- **Houdini: UV Auto Seam, UV Flatten 3.0 and Labs Auto UV geometry nodes** - SideFX, Houdini 22.0 documentation. https://www.sidefx.com/docs/houdini/nodes/sop/uvautoseam.html , https://www.sidefx.com/docs/houdini/nodes/sop/uvflatten.html , https://www.sidefx.com/docs/houdini/nodes/sop/labs--autouv.html | no DOI | closed source, commercial `[read]`
  UV Auto Seam (since 17.0): outputs an edge group of suggested seams. "works by starting from a set of small grain seed islands and merging them up to get the larger islands"; grains from curvature (Grain tolerance) or from existing islands; "Merge threshold" 0 = never merge, 1 = merge all (no seams), tune around 0.5; an "Avoid attribute" (per-point float) makes the node avoid cutting there; edges can be excluded from seams.
  UV Flatten 3.0: flattens pieces defined by seams; methods Spectral (SCP) (default, faster, more robust) and Angle Based (ABF) (slower, less area distortion); constraints: pins, "Straighten edges (ABF only)", "Align vertices to the U or V axis", "Making quads rectangular"; packing left to UV Layout.
  Labs Auto UV: methods Shortest Path (seams along shortest paths between high-curvature points; "Convex Multiplier" for hard-surface, "Occlusion Multiplier" biases seams to occluded regions for organic), Cluster (position + normal clustering, fixed island count), UV Unwrap, UV AutoSeam; "Merge Small Islands".
  Numbers: none.
  Relevance: route B. Documented production heuristics: bottom-up grain merging with one threshold, occlusion-biased seams, straighten / axis-align constraints in the flattener.

#### H-30 (2) Maya: Auto Seams
- **Maya: Auto Seams** - Autodesk, Maya 2026 help. https://help.autodesk.com/cloudhelp/2026/ENU/Maya-Modeling/files/GUID-461CA58E-E485-4F0F-AE45-1DE077C664AB.htm | no DOI | closed source, commercial `[read]`
  "automatically identify and select the best edges on the selected mesh(es) or UV Shell(s) to act as a seam". Settings: select or cut; Method = default algorithm or "seams along all hard edges"; "Shell Splitting Tolerance" (0 prevents new shells); "Connect Holes" (default on) to reduce distortion. Does not run on non-manifold meshes.
  Algorithm: not stated. Numbers: none. Third-party rating: ArtUV Table 1 gives Maya automatic unwrap an Artist-Level of 1.32 of 5 against 4.12 for artist-manual.
  Relevance: route B; baseline only.

#### H-31 (2) 3DCoat documentation: UV tools (Auto seams, Sharp Seams, AutoMap)
- **3DCoat documentation: UV tools (Auto seams, Sharp Seams, AutoMap)** - Pilgway, undated. https://3dcoat.com/documentation/manual/workspaces-rooms/uv-workspace/uv-tools-functions | no DOI | closed source, commercial `[read]`
  "Auto seams: ... creates all the required seams automatically, using a best-guess approach based on the shape of the object"; "Sharp Seams: Set seams in dependence on the angle between faces. It is useful for hard surface UV mapping"; "AutoMap: ... planar mapping with a test of clusters self-intersection. This method is the most stable and eats any (even nonmanifold) geometry but creates too many islands".
  Algorithm details and numbers: not stated.
  Relevance: route B; baseline only. Confirms from a vendor that planar-projection automapping (the Smart UV family) "creates too many islands".

#### H-32 (2) UVPackmaster 3 documentation: Heuristic Search
- **UVPackmaster 3 documentation: Heuristic Search** - UVPackmaster, Blender edition documentation 3.4.4. https://uvpackmaster.com/doc3/blender/latest/20-packing-functionalities/40-heuristic-search | no DOI | closed source, commercial `[read]`
  Packing only. Default algorithm gives "a decent packing"; Heuristic Search runs "many packing iterations (slightly randomizing the process every time), saving the best result" for a set Search Time in seconds (0 = until stopped), in parallel on CPU and all GPUs (CUDA or Vulkan); an "Advanced Heuristic" option exists.
  Numbers: none on the page. Used as an optional packer by PartUV (including multi-atlas, one atlas per part).
  Relevance: route B, machine-efficient UV1. Packing is a separate, replaceable stage; randomised restarts with a time budget is the documented method.

#### H-33 (2) Blender manual: UV Operators (Unwrap, Smart UV Project, Lightmap Pack, Pack Islands margin methods)
- **Blender manual: UV Operators (Unwrap, Smart UV Project, Lightmap Pack, Pack Islands margin methods)** - Blender Foundation, manual "latest". https://docs.blender.org/manual/en/latest/modeling/meshes/editing/uv.html | no DOI | manual CC-BY-SA 4.0; Blender source GPL `[read]`
  Smart UV Project: "Examines the angles between the selected faces, cuts them along any sharp edges, then projects each separated group of faces along its average normal"; "good method for, say, mechanical objects or architecture". Angle Limit: "A low limit will create lots of small UV islands with little distortion, while a high limit will create a few large islands with potentially more distortion".
  Unwrap: Angle Based, Conformal, Minimum Stretch; "Cuts the selected faces along their seams, flattens them"; "Useful for organic shapes".
  Margin Method: Scaled, Add, Fraction ("if you have a 1024x1024 texture and set the Margin to 1/1024, each UV island will have a margin of 1 pixel around it (and islands will be no closer than 2 pixels to each other)").
  Lightmap Pack: "Places each selected face separately on the UV map" with a "New UV Map" option that writes a second UV map instead of overwriting.
  Relevance: route B. Smart UV is projection per normal group (collector inference, not on the page: this is consistent with the brief's one-island-per-triangle result on decimated meshes); the documented alternative inside Blender is seams + Unwrap (Minimum Stretch). The Fraction margin gives an exact pixel gutter.

#### H-34 (2) Atlas Refinement with Bounded Packing Efficiency
- **Atlas Refinement with Bounded Packing Efficiency** - Hao-Yu Liu, Xiao-Ming Fu, Chunyang Ye, Shuangming Chai, Ligang Liu (USTC), 2019, ACM Transactions on Graphics (SIGGRAPH) 38(4). http://staff.ustc.edu.cn/~fuxm/projects/AAAtlas/ | DOI 10.1145/3306346.3323001 (from search result URL) | project page lists "Code" and "Data set (16GB)" downloads; licence not stated on the page `[abstract]`
  Refines an existing atlas (not a seam finder): deforms charts to axis-aligned shapes ("angle-driven deformation"), decomposes them into rectangles with a motorcycle graph, packs rectangles, then reduces distortion while keeping bijection and the packing-efficiency bound.
  Numbers (abstract): data set of over 5,000 models; with the bound at 80 % the boundary length grows by 78.7 % on average and distortion by 0.0533 % on average. Figure 1 labels: PE packing efficiency, BL boundary length, CN number of charts, symmetric Dirichlet distortion.
  Relevance: route B, machine-efficient UV1. Axis-aligned, rectangle-decomposable charts give a guaranteed packing ratio at the price of more seam length; also a published route to "axis-aligned islands".

#### H-35 (2) Texture Defragmentation for Photo-Reconstructed 3D Models
- **Texture Defragmentation for Photo-Reconstructed 3D Models** - Andrea Maggiordomo, Paolo Cignoni, Marco Tarini, 2021, Computer Graphics Forum (January 2021). http://vcg.isti.cnr.it/publication/2021/MCT21/ and https://api.github.com/repos/maggio-a/texture-defrag | DOI 10.1111/cgf.142615 | code https://github.com/maggio-a/texture-defrag, GPL-3.0, C++ `[abstract]`
  Improves an existing fragmented UV map instead of replacing it: merges charts and resamples only where needed, "balancing the reduction of the map fragmentation with signal degradation due to resampling, while also avoiding oversampling of the original signal"; fully automatic; tested "on a large benchmark of photo-reconstructed models".
  States why full re-unwrap + rebake is avoided: resampling "leads to unnecessary signal degradation because this process is unaware of the original texel densities".
  Numbers: not on the fetched page.
  Relevance: routes B and C. Existing open implementation of "re-cut only where needed and keep the original texels elsewhere"; applicable both to a shattered Smart UV atlas and to inherited UVs after free decimation. GPL-3.0 limits linking.

#### H-36 (2) InstaLOD Studio documentation: UV Unwrap and Pack
- **InstaLOD Studio documentation: UV Unwrap and Pack** - InstaLOD GmbH, undated. https://docs.instalod.io/Products/InstaLOD_Studio/Mesh_Operations/UV_Unwrap_and_Pack | no DOI | closed source, commercial `[read]`
  UV Unwrap settings: Texture Width / Height and "Gutter Size in Pixels" ("can be used to remove potential mipmap bleeding"), Output UV Set, "Stretch Importance" ("Increasing the importance generates less warping/stretching but increases the number of UV splits"), "Insert Normal Splits" at UV splits, "Post-Processing-Layout: A feature that drastically reduces the number of small UV shells. This algorithm detects tiny shells and stitches them into their larger counterparts". Separate UV Pack operation re-packs an Input UV Set into an Output UV Set without unwrapping.
  Algorithm and numbers: not stated.
  Relevance: route B and multi-layer UVs. Documents two reusable steps: a post-pass that stitches tiny shells into neighbours, and re-pack of an existing set into another UV set.

#### H-37 (3) Island-Preserving UV Transfer for Simplified Meshes (code README)
- **Island-Preserving UV Transfer for Simplified Meshes (code README)** - Suil Hwang, Q Youn Hong, 2025, 21st International Conference on Multimedia Information Technology and Applications (per README BibTeX). https://raw.githubusercontent.com/suil-hwang/island-preserving-uv-transfer/main/README.md and https://api.github.com/repos/suil-hwang/island-preserving-uv-transfer | no DOI found | code https://github.com/suil-hwang/island-preserving-uv-transfer, no licence file (GitHub API licence: none), Python (trimesh, libigl) `[read]`
  Post-process that gives UVs to an already simplified mesh from the original: "transfers UV coordinates from original meshes to simplified meshes while preserving the UV island structure. It enables any geometric simplification method (e.g., QEM, CWF) to support textured models without modifying their core algorithms".
  Steps (README): UV island detection by BFS in UV space; each simplified face assigned to its nearest original island; UV by barycentric interpolation within the island; island reconstruction. CLI: `python uv_transfer.py --original a.obj --simplified b.obj --output c.obj`. Figure: Blub model at about 1 % of vertices.
  Numbers: none in README. Paper PDF link returned 404.
  Relevance: route C. An existing (small, unlicensed) implementation of "decimate freely, then inherit original UVs per island" using nearest-point assignment instead of a collapse map.

#### H-38 (3) Mesh Color Textures
- **Mesh Color Textures** - Cem Yuksel, 2017, High Performance Graphics 2017. http://www.cemyuksel.com/research/meshcolors/mesh_color_textures.pdf | DOI 10.1145/3105762.3105780 (from ACM URL in search results) | no code found on the PDF `[read]`
  Converts mesh colors (per-vertex, per-edge and per-face colour samples, no UV map) into a 2D texture layout that standard GPU texture filtering can sample, using a 4D texture coordinate so that "correct filtering for all mipmap levels" holds and seam artefacts disappear; overhead reported as "less than 0.01 milliseconds per frame"; Table 1 compares wasted texture space per mipmap level with standard 2D textures.
  States the seam problem for mipmaps: "manual efforts of hiding seams cannot work beyond a few mipmap levels (if that), as the mipmap levels store wrong information".
  Relevance: atlas-free option that still uses ordinary 2D textures and hardware filtering; named as a supported output mapping in Liu, Zhang, Yuksel 2025 (Fig. 19). Collector note: output is not a plain glTF UV set (4D coordinates).

#### H-39 (4) Unreal Engine: Generating Lightmap UVs
- **Unreal Engine: Generating Lightmap UVs** - Epic Games, UE documentation (search result title: 5.9). https://dev.epicgames.com/documentation/unreal-engine/generating-lightmap-uvs-in-unreal-engine | no DOI | engine source under Unreal Engine EULA (not stated on page) `[read]`
  The generated lightmap UV is a REPACK of the charts of an existing UV channel: "During repacking, UE5 will not split UV chart edges to create separate UV islands. It only repacks the existing UV charts from the source UV index"; charts are normalised to equal density, then packed with padding. Source Lightmap Index (default UV channel 0) and Destination Lightmap Index (default 1) select the channels.
  "Min Lightmap Resolution: Dictates the minimum padding needed for UV charts when packing the UVs ... packing is texel accurate down to the minimum lightmap resolution used"; advice: set it to the lowest power-of-2 lightmap resolution the mesh will ever use.
  Numbers: none.
  Relevance: multi-layer UV design and group 4: engine precedent for "UV1 = same charts as UV0, uniform density, padding sized for the lowest resolution"; the padding rule is tied to the smallest texture / mip that will be sampled.

#### H-40 (4) Unity manual: Lightmap UVs settings (Model Import Settings)
- **Unity manual: Lightmap UVs settings (Model Import Settings)** - Unity Technologies, Unity 6000.7 manual (redirect target). https://docs.unity3d.com/Manual/LightingGiUvs-Reference.html | no DOI | closed source `[read]`
  "Generate Lightmap UVs" unwraps into the second UV set with these controls: Hard Angle (default 88 degrees; edge above it becomes a seam; 180 = all smooth, "realistic for organic models"), Angle Error (default 8 %, maximum deviation of UV angles), Area Error (default 15 %; "Increasing the value allows you to create fewer charts"), Margin Method (Manual, or Calculate: "Based on expected lightmap resolution and object scale, Unity calculates a Pack Margin just large enough to avoid UV overlaps"), Pack Margin (1 to 64 pixels, default 4, "assuming the Mesh takes up the entire 1024x1024 lightmap"), Min Lightmap Resolution (texels per unit), Min Object Scale.
  Numbers: the defaults above.
  Relevance: group 4 and route B. A shipped rule set: chart count is driven by two distortion tolerances (angle %, area %) plus a hard-angle seam rule; gutter is derived from the lowest expected texel density.

#### H-41 (4) Lightmap Parameterization (The Witness engine blog)
- **Lightmap Parameterization (The Witness engine blog)** - Ignacio Castano, 2010 (post dated March 2010 in the URL). https://the-witness.net/news/2010/03/graphics-tech-texture-parameterization/ | no DOI | this work became thekla_atlas, of which xatlas is a fork (per xatlas README) `[read]`
  Pipeline: divide geometry into disk-topology charts, parameterise each, pack into a rectangle. Segmentation: iterative clustering in the style of multi-chart geometry images (chart growing + reseeding, metric from normal deviation and centroid distance). Packing: charts inserted one by one, all positions tested with "a conservative rasterizer that tags all the texels touched by a chart, plus an extra texel for padding"; atlas extents grow as needed.
  Comment thread: lightmaps are mostly magnified, so a 1-texel gutter is used; with mipmaps a larger gutter would be needed.
  Numbers: none extracted.
  Relevance: route B and group 4. Source of the xatlas design; padding is defined in texels after conservative rasterisation, i.e. it is resolution-dependent and must be chosen for the smallest mip that will be sampled.

#### H-42 (4) Simplygon SDK 10.4 API reference: class MappingImageSettings
- **Simplygon SDK 10.4 API reference: class MappingImageSettings** - Microsoft / Simplygon. https://documentation.simplygon.com/SimplygonSDK_10.4.391.0/api/reference/processingandmaterialcasting/settingsobject/mappingimagesettings.html | no DOI | closed source, commercial `[read]`
  Settings for the mapping image (reduced-mesh texel -> original triangle map) used by material casting. "UseAutomaticTextureSize ... texture sizes will be computed for the reduced mesh depending on its pixel size on screen"; AutomaticTextureSizeMultiplier; ForcePower2Texture; GenerateMappingImage ("maps triangles on the reduced geometry back to triangles on the original geometry"); UseFullRetexturing ("all original texcoord sets are replaced by a single new one"); new UVs are written to a named texcoord level (TexCoordName / TexCoordLevel); gutter and parameteriser options exist on the page (not extracted).
  Numbers: none.
  Relevance: route B and group 4. A product-level texel-density rule: bake resolution derived from the LOD's on-screen pixel size times a multiplier, rounded to a power of 2.

#### H-43 (5) Real-World Textured Things (RWTT): A Repository of Textured Models Generated with Modern Photo-Reconstruction Tools
- **Real-World Textured Things (RWTT): A Repository of Textured Models Generated with Modern Photo-Reconstruction Tools** - Andrea Maggiordomo, Federico Ponchio, Paolo Cignoni, Marco Tarini, 2020 (author version; journal not stated in the text read). https://vcgdata.isti.cnr.it/Publications/2020/MPCT20/RWTTAuthorVersionFinal.pdf | DOI not stated in the text read | dataset site http://texturedmesh.isti.cnr.it/ (not fetched); tool TexMetro named in the paper `[read]`
  568 photo-reconstructed textured models "released with permissive licenses" (per-model licence), with mesh and UV quality measures computed for each; TexMetro computes the same measures on any UV-mapped model.
  UV measures defined: UV occupancy (texels strictly inside any UV triangle over all texels) and atlas crumbliness (sum of chart perimeters over the perimeter of a circle with the same total chart area; lower bound 1; invariant to mesh subdivision and UV scale), plus solidity. The paper argues that chart count, seam-edge count and seam length are each inadequate alone.
  Finding: existing UV optimisation tools often fail on these models or do not improve the measures.
  Relevance: routes A, B, C test data (used for the textured Chamfer numbers in Liu, Zhang, Yuksel 2025) and group 4: crumbliness and occupancy are scale-free atlas metrics for the fragmentation problem of the brief.

#### H-44 (5) TexVerse: A Universe of 3D Objects with High-Resolution Textures
- **TexVerse: A Universe of 3D Objects with High-Resolution Textures** - Yibo Zhang, Li Zhang, Rui Ma, Nan Cao, 2025, arXiv v2 3 Sep 2025. https://arxiv.org/abs/2508.10868 and https://huggingface.co/datasets/YiboZhang2001/TexVerse | arXiv:2508.10868 | data on Hugging Face, dataset tag odc-by; code repository https://github.com/yiboz2001/TexVerse (not fetched) `[abstract]`
  858,669 unique models from Sketchfab (158,518 with PBR materials), 1,659,097 instances with resolution variants, GLB files; subsets TexVerse-Skeleton (69K rigged) and TexVerse-Animation (54K animated); total 23.3 TB.
  Licence per object (dataset card): CC BY 699,075; CC BY-NC-SA 88,710; CC BY-NC 31,514; CC BY-SA 14,624; CC BY-NC-ND 11,599; CC BY-ND 7,008; CC0 6,139.
  Used by MeshTailor as the source of artist UV layouts (300K part-level samples after filtering).
  Relevance: test and training data with artist-made UVs, PBR textures and rigs; the CC0 + CC BY part (705,214 objects) is usable for a public benchmark with attribution.

