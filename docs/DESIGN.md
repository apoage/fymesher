# DESIGN: the ideal pipeline for OUR meshes

**Goal:** Optimise for the target workflow rather than general-purpose remeshing, focusing on one input
family: **AI-generated game props** (TRELLIS.2, voxel-remeshed at 768, 1.2-31.6 M triangles, thin double shells).
The outputs are game LODs plus a bake handoff. Facts with `§x` refer to `docs/research/SOURCES_GAME_PROPS_v01.md`. Method rows `#n`
refer to `docs/PAPERS.md`.

## 0. The input, as measured (why the pipeline looks like this)

| fact | consequence for fymesher |
|---|---|
| GLB, one primitive, POSITION/NORMAL/TANGENT/UV0, UV seams split vertices (8.81 M tris, 4.94 M verts, 4.40 M welded) §1.4 | weld first. Geometry stages work on welded positions only. UV and texture stay with the HIGH for the bake. |
| **thin double shell**: 92-98 % of rays cross >= 4 surfaces, skin 4-13 mm, the inner skin JOINED to the outer one §1.5.1 | the shell stage comes before anything else. A field solved on both skins is wasted, and a remesh fuses them. |
| stacked slabs (6-8 crossings) on stele / boulder / wall §1.5.2; thick hollow boards are real shape §1.5.3 | the shell classifier must tell a hidden skin from a legitimately thick part (keep the board's 150 mm gap). |
| non-manifold edges. **Measured by fymesher M0 on the shotgun (1,239,172 tris): 4,761 non-manifold edges, 5 components, 0 boundary edges** (`docs/status/M0.md`) | the core refuses non-manifold input (M0 does). The clean stage must split pinches and resolve 3+-face edges. |
| creases are rounded over 1-3 voxels (768 grid ≈ 1.3 mm cells, an inference §1.5.9) | a single-edge dihedral test under-detects. Feature detection needs multi-ring / normal-voting and VSA planes (#14, #22). |
| low-poly results erode inward §1.5.10 | refit after extraction (Hoppe #21), measured as signed distance. |
| one-sided rendering in Godot (Q528) | output must be closed, outward, with no hidden skin. |
| budgets: small 1500/750/240, medium 3200/1600/500, large 12000/4000/1200, characters 5000/2000/1000 §2.1 | face-budget targeting is a first-class parameter, and LODs are nested. |
| the bar: solid voxel + COLLAPSE beats every remesher tried at equal count §3.1 | M6 bench compares against that lane with the project’s own metrics, and a stage ships only if it wins or ties. |

## 1. Pipeline stages

```
 HIGH.glb ─► S0 load+weld ─► S1 shell/clean ─► S2 features ─► S3 guidance ─► S4 cross-field ─► S5 param/quantise
          ─► S6 extract ─► S7 cleanup+refit ─► S8 LODs ─► S9 UV ─► S10 bake handoff ─► S11 score
```

Each stage is a pure function `(mesh, state, params) -> (mesh, state, report)`. It is callable alone from Rust,
Python, the CLI and MCP, and writes a JSON report. A run is a recipe (`recipe.json`: stage list + params), so the bench can
pick a recipe per asset class, as the project’s bench does. Heavy stages run on a pre-decimated working copy (S1b). Stages that need
fidelity (S7 refit, S10 bake) always read the HIGH, never a processed copy (game owner rule, §2.3).

| stage | does | methods | status |
|---|---|---|---|
| S0 load + weld | GLB/OBJ in, weld seam-split vertices (exact, then tolerance), topology report; later units/frame (glTF Y-up -> bench Z-up via (x,-z,y)) | own | **M0 done** for load, weld and report (`io.rs`, `TriMesh::weld`, `topology_report`); the Y-up -> Z-up frame change is **not implemented** (M1, with the GLB writer; today positions keep the file's frame) |
| S1 shell + clean | (a) classify faces outer / hidden by ray visibility (game T210 idea, face-centric, many directions), with a partner test for skin pairs within `slab_max` (keeps thick boards); (b) drop hidden skin; (c) non-manifold edges: keep one consistently oriented pair, detach the rest (M1 as built: a split with duplicated vertices would re-weld on reload); pinch vertices: loops traced through the fan, split before decimate/remesh; orientation: patches seen from one side keep it, weak patches flip by consistent edge length; remove degenerate / duplicate faces and tiny crumbs (before and after the seal); (d) seal holes: Liepa DP with a normal constraint along candidate normals, chord split for big loops, centroid fan, a guarded unconstrained fill, least-pierced fallback (switch); (e) optional winding-number solidify for stubborn cases (not built) | ray casting (own BVH, later embree-free); game T210 method + gates (`docs/research/SHELL_CLEAN_T210_v01.md`); hole fill Liepa 2003 (#28); winding numbers #26-27 | M1 |
| S1b working copy | QEM pre-decimation to ~200-500 k tris with crease-aware quadrics (feature edges get large boundary quadrics) so S4-S6 stay interactive | Garland-Heckbert #2 | M1 |
| S2 features | dihedral + hysteresis + chain filtering (drop chains under k edges), multi-ring normal voting for voxel-rounded creases, VSA planar regions on board props, turn-angle corners; output: feature graph (polylines + corners) | #14, #22 | **M0: dihedral + turn-angle corners**; rest M1 |
| S3 guidance | load the guide file (strokes, loops, density, symmetry, poles; `docs/API.md` §guides), project polylines onto the surface, convert to constraints: feature strokes -> feature graph; flow strokes -> field alignment; loops -> alignment + snapped edge loops; density -> sizing field; poles -> prescribed singularities; symmetry -> mirrored constraints + mirror-consistent field | own; PolyVector #12 for hard alignments | **M0: schema + validation + density as sizing field**; rest M4 |
| S4 cross-field | 4-RoSy field: smoothness (Knöppel #10, face-based complex form #11) + feature alignment (hard on features, soft on flow strokes) + curvature alignment where anisotropic (#13) + guide weights; solve: sparse linear/eigen (`faer`) in Rust; prototypes + new energies in JAX | #3, #10-13, #17 ideas | **M0: JAX energy + gradient optimiser + tests**; Rust solve M2 |
| S5 param / quantise | route A (default): Instant-Meshes position field (#3) + QuadriFlow min-cost-flow integer offsets (#4) for valid quads at a face budget. Route B (feature-line layout): QuadWild-style patch layout traced from features + strokes, Bi-MDF quantisation (#5, #6). Route C: MIQ/IGM parametrisation (#8, #9) | #3-#9 | **M3 built (A, `quad/posfield.rs`, `quad/offsets.rs`)**; B later behind `QuadBackend` (FYM-Q1) |
| S6 extract | route A: lattice extraction (#3); routes B/C: QEx-style robust extraction (#7) | | **M3 built (A: link-checked collapse of zero-offset edges + pairing, `quad/extract.rs`)** |
| S7 cleanup + refit | valence cleanup (collapse doublets, fix 2-valent / 3-3 poles near features), quad relaxation, **Hoppe refit to the HIGH** (signed, normal-aware, sparse, no 6,000-vertex cap; game measured +0.2..0.5 pt IoU), hole and thin-part checks | #21 | **M3 built** (doublets, strip pairing, relax, untangle; refit sparse CG, `quad/cleanup.rs`, `quad/refit.rs`); 2-valent / 3-3 pole fixes near features not built |
| S8 LODs | quads: loop/ring collapse along edge flow (removes whole loops, keeps flow), then triangulate along the shorter diagonal; triangles: feature/UV-aware QEM. Nested LODs (LOD k+1 ⊂ LOD k where possible). Kit tiles: end-plane vertices fixed, rim vertices removed only in pairs (game tile rules §2.5). Floor rule: below the budget where shape breaks, hand over to the project’s primitive/proxy LODs | #2, own | **M3 built: ring collapse + QEM fallback (flagged), `quad/lod.rs`**; tiles M6 |
| S9 UV | seams on feature lines and painted `seam` strokes, preferring hidden sides (bottom, back). Quad patches flatten trivially; the remainder goes through xatlas (#25) / BFF (#23); padding, pixel-aligned islands, `uv_overlap_pct` and `uv_used_ratio` as the project’s gates | #23-#25 | M4-M6 |
| S10 bake handoff | write LOD GLBs + a `bake.json`: HIGH path, cage extrusion (0.02 x size, the project’s convention), per-LOD texture size from texel density (256 px/m LOD0, halved per LOD), seams, the tangent basis note. The bake itself stays in the project’s Blender/Cycles line (selected-to-active from the HIGH). Optional: our own CPU bake later | game conventions §2.3 | M5-M6 |
| S11 score | `fymesher score`: Hausdorff / mean distance (M0), quality (M0); bench adds the project’s metrics (S1 IoU, raking MAD, crease F1, colour MAD after bake, integrity gate) by calling the project’s existing scorers, never reimplementing them | §5 | M0 part, M6 |

## 2. Topology drawing tricks we support (the "all topology drawing tricks we can have")

These are the moves a retopology artist uses, mapped to guide-file entries (`docs/API.md` §guides) and to field / layout
constraints. "Who draws" says whether a human (Blender), the VLM painter, or an auto rule proposes each.

| trick | what the artist wants | guide entry | how fymesher honours it | who draws |
|---|---|---|---|---|
| **Feature lines / hard edges** | an edge loop exactly on every crease | `strokes[kind=feature]`, `features.sharp_angle_deg`, `features.force` | added to the feature graph; field hard-aligned; extraction snaps; S7 never relaxes across | auto (S2) + human + VLM |
| **Flow strokes** | quads run along a direction (planks, staves, muscle direction) | `strokes[kind=flow]`, `weight` | soft (or hard, weight >= 10) alignment term in S4 | human + VLM |
| **Loops to keep** | a closed loop must exist (around an eye, a hoop, a lid rim, a mouth) | `loops[keep=exact\|soft]` | exact: the loop becomes a feature cycle and the extraction snaps to it; soft: alignment only | human + VLM |
| **Deformation zones** | extra parallel loops where it bends (elbow, knee, hinge, neck) | `loops[].extra_loops` | density x (1/(1+extra)) across the loop's band + parallel alignment; S8 never collapses those loops below LOD1 | human + VLM (from a joint list for characters) |
| **Pole placement** | put 3- and 5-valent poles where they hurt least (flat, hidden, concave areas) and never on a silhouette edge or a crease | `poles[{position, valence}]` | prescribed singularities in S4 (index (4-valence)/4); auto singularities are pushed away from features / silhouettes by a penalty | human + VLM + auto rule |
| **Density paint** | more faces where detail lives (tap, face, hands), fewer on flat or hidden faces (bottom) | `density[sphere\|box]` (painted vertex group -> spheres in the add-on) | sizing field in S1b / S4 / S5 (target edge length x scale); **M0: implemented in the isotropic remesher** | human + VLM + auto (curvature) |
| **Symmetry** | mirror-identical topology (characters, many props) | `symmetry{axis, offset, tolerance}` | solve on one half with mirror-consistent constraints on the plane, mirror, weld on the plane | auto detect + human confirm |
| **Seams** | UV seams on hidden or feature lines | `strokes[kind=seam]` | S9 cuts there first | human + VLM + auto (bottom/back) |
| **Silhouette protection** | no poles or triangles on the outline from main views | (derived) | auto: the render-view silhouette is computed and singularities are penalised there | auto |
| **Quad / tri budget per region** | hero parts get faces, the rest is starved | `density` + global `--target-faces` | budget split by area x density | human + VLM |
| **Edge-flow for animation** | loops around joints, radial loops at mouth/eyes, loops following muscle | `loops` + `flow` strokes + joint list (from the project’s rig) | same as above; characters get a preset guide template per enemy family | template + VLM |
| **Terminate loops cleanly** | reduce density with 3-to-1 / 2-to-1 transitions instead of stray poles | (derived from density) | S7 inserts standard transition patterns at density steps | auto |
| **Keep end planes exact (kit tiles)** | modular pieces join | `features.force` on the end-plane outline + a `tile` flag (M6) | end-plane vertices pinned, rim pairs removed together (game tile rules) | auto from the kit's metadata |

## 3. The LLM/VLM topology painter

**Idea:** a vision-language model looks at rendered views of the prop the way a retopology artist does and proposes
the guide file. The human reviews and edits it in Blender, and fymesher remeshes with it.

```
 HIGH ─► render_views (N views: shaded + normal + curvature + feature overlay; per-pixel face-id + depth buffers)
      ─► VLM prompt: asset class, budget, the trick list (§2), the view images, an output schema (2D polylines per view
         with kind / loop / pole / density / symmetry labels and a confidence)
      ─► 2D -> 3D: each 2D polyline is sampled, every sample is looked up in that view's face-id + depth buffer -> barycentric
         surface point; samples that land on a silhouette or background are dropped; multi-view agreement (the same stroke
         seen from 2+ views within ε) raises confidence; strokes are smoothed and resampled on the surface
      ─► guides.json (source: "vlm", meta: model, prompt hash, view set) ─► Blender: strokes shown as editable curves,
         density as a vertex group, poles as empties; the human edits, deletes or accepts ─► fymesher remesh
      ─► score + a sheet of the result back to the VLM for one critique round (optional, capped)
```

Design rules:
- The painter **proposes constraints, never geometry**. Everything it outputs passes `validate-guides` and is visible and
  editable. A bad proposal costs a bad guide file, never a broken mesh.
- **Projection is exact, not guessed.** The renderer writes face-id and depth per pixel, so a 2D stroke maps to surface
  points without the VLM estimating 3D.
- **Templates first.** Each asset class (board prop, moulded, organic, weapon, character per enemy family) has a written
  guide template (rules plus an example guides.json). The VLM fills a template instead of inventing.
- **Which model:** a local VLM on the box (game allows subagents to call the box's local models directly, from the owner's
  2026-11-20 note) or an API model. For any online service, read and quote its terms before the first scripted call (the project’s
  2026-11-25 rule). The MCP tool `propose_guides` takes `model` as a parameter, and no call is made in M0.
- **Evaluation:** a guide file is good if the remesh with it beats the remesh without it on the bench metrics (§5). Look claims
  need blind judges (the project’s rule), not the VLM's own opinion.

## 4. Rust / JAX split (why both)

- **Rust core:** everything that touches 1-31 M triangles (IO, weld, BVH, ray visibility, QEM, features, extraction, refit,
  LODs) is multithreaded with rayon (M1). Memory is a flat `Vec<[f64;3]>` + `Vec<[u32;3]>`; 31 M tris take about 1.2 GB
  plus adjacency. the project’s caps apply: 12-16 GB per job, bigger jobs on the box.
- **JAX:** the place to prototype and differentiate field energies (smoothness, alignment, curvature, stroke terms, learned
  priors like NeurCross-style losses) and to run them on a GPU later. Once an energy is settled, its quadratic part moves to a
  `faer` sparse solve in Rust for speed and zero-dependency CLI use. JAX stays optional at run time.
- **Exchange:** numpy arrays (vertices f64 (N,3), faces i64 (M,3), per-face complex fields as f64 (F,2)), see
  `docs/API.md` §exchange. M0 copies once per call; zero-copy (buffer protocol / DLPack) is an M2 optimisation.
- GPU: the installed jaxlib is CPU-only on purpose. The workstation's GPU is shared with the sister project and game forbids
  GPU benchmark runs unless a brief says so.

## 5. Quality metrics and the bench

**fymesher's own (M0, `metrics.rs`):** faces, vertices, edge-length mean and CV (isotropy), min angle, share of
triangles under 30°, irregular-vertex share, closed manifold, components, Hausdorff and mean distance both ways (sampled at
vertices and face centroids). For quads (M3): quad share, singularity count, valence histogram, scaled Jacobian min/mean,
feature-alignment error (angle between edge and nearest feature tangent), stroke-alignment error per guide stroke, and
loop-exists flags for `loops[keep=exact]`.

**the project’s (reused, never reimplemented; §5):** S1 silhouette IoU (LOD0 >= 0.95), raking-light MAD + crease F1 (the sharpness
headline), accuracy and coverage in mm, colour MAD after the 2048 px bake (limits 0.06/0.07/0.09), the integrity gate
(`c0_nonmanifold`, `c0_same_direction`, culled-pass holes), bake gates (`uv_overlap_pct` <= 0.1, `missed_texels_pct` <= 1.0),
the nested-LOD check, tile checks, and the budget rule (<= 1.02 x budget).

**The bench (M6):** 5 props spanning the project’s classes (§7): oil_barrel 8.8 M (moulded, lathe), wooden_crate 31.6 M (16 M copy
when RAM-bound; board, sharp), cooler_box 19.2 M (moulded, handles, through-hole), wpn_boat_shotgun_pump 1.24 M (weapon,
thin parts; the fast iteration case), shambler 3.87 M (character, edge flow matters). Each runs fymesher (with and without
guides) and **the voxel + COLLAPSE reference lane** at the same budgets. The same views and the same scorers are used. Results
are labelled "before review" until reviewed (game rule). A stage or recipe is adopted per class only when it wins or ties
(ties go to the simpler recipe, as in the project’s bench).

## 6. Non-goals (for now)

Not a general remesher for scanned or CAD data at large. No real-time remeshing in the game: the game ships no generative
model and fymesher only makes offline outputs. No autoregressive mesh generation in the core (#19).
The pipeline must work without Quad Remesher (Q127).
