# API

Status tags: **[M0]** = exists and is tested today; **[Mn]** = planned at milestone n (`docs/ROADMAP.md`). Every M0 item
here is real code; every planned item is the target signature, and it may change when it is built.

## 1. Rust core: `fymesher-core`

```rust
// data
pub struct TriMesh { pub positions: Vec<[f64; 3]>, pub triangles: Vec<[u32; 3]> }        // [M0]
impl TriMesh { fn weld(&mut self, tol: f64) -> Vec<u32>; fn remove_unreferenced(&mut self) -> Vec<u32>;
               fn area(&self) -> f64; fn bbox_diag(&self) -> f64; fn edges(&self) -> Vec<(u32,u32)>;
               fn vertex_normals(&self) -> Vec<[f64;3]>; fn mean_edge_length(&self) -> f64 }  // [M0]
pub struct QuadMesh { positions, faces: Vec<[u32; 4]>, tris: Vec<[u32; 3]> /* quad-dominant leftovers */ } // [M3]

// topology
pub struct HalfEdgeMesh { he_vert, he_twin, vert_he }   // implicit next/prev (h = 3f+i)                 [M0]
HalfEdgeMesh::from_mesh(&TriMesh) -> Result<HalfEdgeMesh>  // Err on non-manifold / flipped              [M0]
pub fn topology_report(&TriMesh) -> TopologyReport        // never fails: boundary / non-manifold /
                                                          // inconsistent edges, components, Euler       [M0]

// io
io::load(&Path) -> Result<TriMesh>      // .obj (tobj, f64), .glb/.gltf (node transforms applied)       [M0]
io::save(&Path, &TriMesh)               // .obj [M0], .glb [M1] (by extension)
io::save_glb(&Path, &TriMesh)           // POSITION f32 + u32 indices, the input's frame                 [M1]
io::save_glb(&Path, &Lods, &SaveOpts)   // LOD chain GLB(s) + UVs                                        [M5]
TriMesh::split_pinch_vertices(&mut self) -> usize   // fans meeting at one vertex get own copies    [M1]

// storage [M1]
edges::EdgeTable::build(&[[u32;3]]) -> EdgeTable  // CSR: sorted u64 edge keys + flat incidences (rayon sort)
bvh::Bvh::from_parts(positions, tris)             // flat indexed tree, f32 nodes, f32 leaf triangles for rays
Bvh::{closest, occluded, first_hit, query_box}    // closest point / any-hit / nearest hit / box overlap

// stages
detect_features(&TriMesh, angle_deg) -> FeatureSet {edges, kinds: Smooth|Feature|Corner}               [M0]
features::detect_features_voting(&TriMesh, &VotingParams, Option<&Guides>) -> FeatureSet               [M1, M2]
   // multi-ring crease strength, NMS across the crease, hysteresis (angle_hi / angle_lo), chain filter,
   // boundary + non-manifold edges, guide strokes of kind "feature" snapped to shortest edge paths
   // M2 (default; VotingParams::m1() = the M1 detector): multiscale strength (max of own dihedral and rings 1..r),
   // NMS never suppresses a sharp edge nor across convexity, non-sharp edges touching a sharp one suppressed,
   // gap bridging from chain ends (bridge_rel / bridge_deg), spur pruning (spur_rel), min_chain_edges
visibility::face_visibility(&TriMesh, &VisParams{dirs, seed, eps: Option<f64>, views: Sphere|Cone{axis, half_angle_deg}|
                Views{dirs}, ground_z, ground_tol}) -> Result<Visibility{score, outer, inner: Vec<f32>, directions,
                views_per_side_max, eps, eps_relative, ray_slack, ..}>  [V1, V1b]
   // Err(Invalid) for non-finite vertices ("vertex i [..] is not finite") and bad params (dirs 0 / over MAX_DIRS = 4096,
   // eps <= 0 or non-finite, cone angle outside (0, 180], zero / non-finite axis or view vectors)
visibility::hidden_share(&TriMesh, &Visibility, max_component_rows) -> HiddenShare                     [V1]
visibility::{weld_keep_faces, vertex_scores, save_visibility_glb, params_json, check_finite}         [V1, V1b]
Bvh::occluded_slack (barycentric, V1), Bvh::occluded_world_slack (world-space, V1b; `occluded` unchanged)
   // definitions: section 2, `fymesher visibility`
clean::clean(&TriMesh, &CleanParams, log) -> (TriMesh, CleanReport)                                    [M1]
   // S1: weld grid -> deterministic visibility -> strip -> k3 / partner / patches -> manifold fix -> seal
   //     -> post-seal strip -> sanitize; passes until a pass drops < passes_stop. Every T210 rule is a
   //     CleanParams switch with T210's default (serde JSON; `--params` on the CLI)
clean::repair_manifold(&TriMesh) -> (TriMesh, ManifoldRepairStats)                                     [D2]
   // non-destructive manifold + orientation + degeneracy repair (fix_nonmanifold + BFS orient + sanitize + pinch split)
decimate::decimate(&TriMesh, &DecimateParams{target_faces, crease_deg, crease_weight, face_weights, locked, ..}) -> (TriMesh, DecimateStats) [M1, L5a]
decimate::try_decimate(&TriMesh, &DecimateParams) -> Result<(TriMesh, DecimateStats)>                   [L5a]
decimate::try_decimate_detailed(&TriMesh, &DecimateParams) -> Result<(TriMesh, DecimateStats, DecimateDetail)> [L5a]
remesh_isotropic(&TriMesh, &IsotropicParams{.., features: Dihedral|Voting, guarded, max_normal_turn_deg, min_angle_deg}, Option<&Guides>) [M0, M1, D2]
remesh::isotropic::remesh_isotropic_with_ref(&TriMesh, Option<&Bvh>, Option<&Bvh>, &IsotropicParams, Option<&Guides>, Option<&FeatureSet>) [D2]
field::cross_field(&TriMesh, &FeatureSet, Option<&Guides>, &FieldParams) -> (CrossField, FieldReport)  [M2]
   // S4: face-based 4-RoSy (Knoppel 2013 / Ray 2008), hard chain-feature constraints, feature clusters ->
   // soft min-curvature, curvature alignment (Rusinkiewicz 2004), flow strokes + loops, prescribed poles,
   // faer sparse Cholesky (AMD), inverse iteration for unconstrained components; CrossField {frames, z,
   // theta, singularities (vertex, index x 4), constraints}; FieldReport (singularities, Euler minimum,
   // crease alignment raw / chord, timings). FieldParams: serde JSON, every weight a switch (docs/status/M2.md §M2)
field::{frames, build_constraints, solve, singularities, alignment_errors, vertex_fans, split_clusters, taubin}  [M2]
field::position_field(&TriMesh, &CrossField, edge_len) -> PositionField      // Instant-Meshes style    [M3]
quantise::flow(&.., target_faces) -> IntegerOffsets                           // QuadriFlow-style       [M3]
extract::lattice(&..) -> QuadMesh; cleanup::quads(&mut QuadMesh); refit::hoppe(&mut QuadMesh, &TriMesh)  [M3]
lod::chain(&QuadMesh | &TriMesh, budgets: &[usize], &LodParams) -> Lods                                [M3-M6]
metrics::quality(&TriMesh) -> Quality; metrics::distance(&a, &b) -> Distance                          [M0]
remesh::edge_for_faces(area, faces) -> f64                                                             [M0]

// linear router + stage modules [L1b-3]
pub mod bounds;  // shared count/size limits & check_params (re-exported by fymesher-cli)
pub mod router { // crates/fymesher-core/src/router/{recipe,bind,live,exec}.rs
    pub struct Recipe { pub recipe: u32, pub id: String, pub doc: String,
                        pub budget: Option<Budget>, pub load: Option<LoadOpts>, pub steps: Vec<Step> }
    pub fn plan_recipe(&Recipe, &Registry) -> Result<PlannedRecipe>;
    pub fn execute(&PlannedRecipe, &mut Asset, &Registry, ExecOpts) -> Result<RunSummary>;
    pub fn run_recipe_on_files(&Recipe, input: &Path, candidate: Option<&Path>, out_dir: &Path, &Registry, explain: bool) -> Result<RunSummary>;
}
```

Errors: `fymesher_core::Error {Io, Obj, Gltf, Json, Format, Topology, Invalid}`. No panics on bad input; a test covers
non-manifold refusal.

### glTF / GLB input contract (`io::load_gltf`, FYM-T18s/T18t)

Everything below is checked before the gltf crate's accessor reader runs. A violation is a one-line
`Error::Invalid("glb: ..." / "gltf: ...")`; the CLI prints `fymesher: cannot read '<file>': ...` and exits 2. The
gltf crate's importer is not used: images are never decoded, and buffers are read by fymesher.

- Container: a GLB needs a 12-byte header with version 2 and a length field equal to the file size. Then a JSON chunk
  and an optional BIN chunk, each with a length inside the file; anything after the BIN chunk is ignored. A file that
  does not start with `glTF` is parsed as JSON. Invalid JSON or non-UTF-8 text is an error, and so is nesting deeper
  than serde_json's recursion limit (128) inside parsed values. A scene without `nodes` (optional in glTF 2.0; Blender
  writes one for a second scene with nothing selected) is an empty scene.
- Validation: gltf-json's validation runs, which covers index bounds, enums and POSITION min/max. Primitive attribute
  accessor indices are pre-checked because that validation hook indexes them unchecked.
- `extensionsRequired`: on every path (FYM-IO1: also without `--attributes`; before, any entry was an error there;
  with `--attributes`: `attrs::load_gltf_attrs` / `run --attributes`, FYM-W1v OQ2), material and texture extensions that are
  carried verbatim as JSON and do not alter geometry, buffers or accessors (`EXT_texture_webp`, `KHR_texture_basisu`,
  `KHR_texture_transform`, and the 13 `KHR_materials_*` appearance extensions; incl. WebP/KTX2 textures that omit a
  fallback top-level `textures[].source`) are accepted in `extensionsRequired` (provided they are also listed in
  `extensionsUsed`, glTF 2.0 §5.14); any unknown or geometry-affecting required extension (`KHR_draco_mesh_compression`,
  `KHR_mesh_quantization`, `KHR_materials_variants`, ...) is still an error. FYM-IO1: a REQUIRED
  `KHR_draco_mesh_compression` / `EXT_meshopt_compression` / `KHR_meshopt_compression` is refused as
  `compressed: not supported: extensionsRequired lists '<ext>' (decompress the file first)` (no decoder is a
  dependency); one that is only USED (uncompressed fallback buffers present) loads.
- Buffers:
  - `data:` URIs must be valid base64.
  - Every other buffer URI must name a file inside the glTF file's own directory or a subdirectory of it (FYM-T25;
    restricted by default, there is no opt-out flag for now), and may not name the glTF/GLB container file itself. The URI is percent-decoded (`%XX`, as before) and must be
    UTF-8; it is refused when it has a scheme other than `data:` (any `:` as written, before decoding; `file:` URIs are refused too; `%3A` decodes to an ordinary file-name character), contains
    a NUL, is absolute, or has a `..` component (`%2e%2e` decodes to `..` and is refused the same way). The path is
    joined to the glTF file's directory and resolved with symlinks; when the result is not inside the (resolved)
    directory, the URI is refused, so a symlink in the directory that points elsewhere does not work. The error is one
    line naming the URI (escaped, shortened past 200 characters), for example
    `gltf: buffer 0 uri '../x.bin' refused: '..' component (buffer URIs must stay inside the glTF file's directory)`,
    exit 2. Plain names and relative paths into subdirectories (`sub/x.bin`, `./sub/x.bin`, `sub%2Fx.bin`) and symlinks
    that stay inside load as before. The check runs once, before the file is opened; a directory swapped for a symlink
    after the check is not detected.
  - External files must be regular files: a directory, device or FIFO is an error. At most `byteLength` bytes are read.
  - A buffer holding fewer than `byteLength` bytes is an error. A GLB buffer without a URI needs the BIN chunk.
- Primitive modes:
  - TRIANGLES (4) is read.
  - POINTS / LINES / LINE_LOOP / LINE_STRIP (0-3) are skipped because they are not surfaces. A file made only of them
    loads with 0 faces, and the CLI reports "has no faces".
  - TRIANGLE_STRIP / TRIANGLE_FAN (5, 6) are an error, so they are never silently dropped.
  - A primitive with a zero-count POSITION or index accessor is skipped.
- Accessors that are read (POSITION and indices; NORMAL, TEXCOORD and other attributes are never read by the default
  loaders, so they are not checked; the opt-in attribute loader `attrs::load_gltf_attrs` / `run --attributes` validates
  and reads TEXCOORD_0..3, NORMAL and COLOR_0, and on primitives of a skinned node contiguous JOINTS_0..k / WEIGHTS_0..k
  pairs [carried as up to 8 influences in JOINTS_0..1 / WEIGHTS_0..1] (FYM-SK1 / FYM-SK1v), see `docs/design/ATTRIBUTES_v01.md`):
  - POSITION must be FLOAT VEC3 and not normalized. Indices must be UNSIGNED_BYTE, UNSIGNED_SHORT or UNSIGNED_INT
    SCALAR. Quantized positions (`KHR_mesh_quantization`) are not supported: when the file lists that extension in
    `extensionsUsed`, the error says so and asks for a re-export with float positions (for example `gltfpack -noq`).
  - Spans are computed with checked arithmetic: `view.offset + view.length <= buffer`, and
    `offset + stride*(count-1) + elem <= view.length`.
  - `byteStride` must be at least the element size and a multiple of the component size. `view.offset +
    accessor.offset` must be a multiple of the component size.
  - Sparse: `0 < sparse.count <= count`. The index and value views get the same span and alignment checks. Sparse
    indices must be strictly increasing and `< count`.
  - An accessor without a bufferView (sparse, zero-filled base) must have `count <= GLTF_MAX_ELEMENTS` (2^28 =
    268,435,456 elements), since nothing on disk bounds it. In addition (FYM-T25), the elements of such accessors,
    summed over every TRIANGLES primitive that reads them (each mesh once, however often it is instanced), must not
    exceed max(`GLTF_VIEWLESS_FLOOR` = 65,536, the byte size of the glTF/GLB file plus its external buffers). So a file
    can make fymesher allocate zero-filled vertices only in proportion to its own size: the audit's 600-byte file
    (sparse POSITION, count 2^28, 6.3 GB) is refused before anything is allocated. Accessors with a bufferView are
    unaffected. Instancing is not covered by this bound: a mesh instanced N times costs N times its vertices, bounded
    only by the vertex cap below.
- Indices: every index, including those of a dropped trailing partial triangle, must be `<` the primitive's own vertex
  count.
- Scene graph: a node with two parents is an error. A scene root that is some node's child is an error, so a cycle
  reachable from a scene root is an error; unreachable nodes are never walked (an unreachable cycle loads). A scene
  that lists the same root twice is an error (glTF 2.0: scene `nodes` are unique), so each scene walks each node at
  most once. Different scenes may share a root; without a default `scene` every scene is loaded. The walk is
  iterative, so a 200k-deep chain is fine. Total node visits are capped at `GLTF_MAX_NODE_VISITS` (2^24 =
  16,777,216).
- Size: the vertex total over all mesh instances is summed while the scene graph is walked and capped at
  `GLTF_MAX_VERTICES` (2^31 = 2,147,483,648 vertices, so every vertex index fits in 31 bits: the topology code uses
  `u32::MAX` as a sentinel and Blender meshes index vertices with int32); the error comes as soon as the sum
  passes the cap. The triangle total has no fixed cap. Only mesh instances that add vertices are kept (a node whose
  mesh has only POINTS/LINES or empty primitives costs nothing).
- Memory: every allocation whose size a file can choose beyond its own size is fallible (`try_reserve`), so running
  out of memory is an error ("cannot allocate memory for ..."), not an abort: the output vertex and triangle arrays,
  the mesh-instance list, the copy of the GLB BIN chunk and buffer padding, and external buffer reads (capped at
  `byteLength`; `read_to_end` reports out of memory as an error). Allocations proportional to the file's own JSON
  (the parsed document, node/scene tables, the walk stack, base64 decoding of `data:` URIs) are ordinary ones.
- Not errors: non-finite positions or node transforms (for example a translation of 1e39) load as they are. The CLI
  then refuses the mesh ("NaN/inf coordinates", exit 2), as before.

Python (PyO3, M2): `fymesher.feature_edges_voting(v, f, params_json=None)`, `fymesher.cross_field(v, f, feature_edges,
params_json=None, guides_json=None) -> (directions (F,3), hard (F,2) nan=free, soft (F,3) [alpha, re, im], report_json)`;
no welding (the arrays are the mesh). JAX cross-check: `jax_fields.field_m2.field(v, f, feature_edges, params, guides)`.

## 2. CLI: `fymesher`

Every command prints **one JSON object on stdout** (the contract the MCP server, the Blender add-on and the bench parse);
human notes go to stderr; every error exits 2 with one `fymesher: ...` line on stderr, except: an unknown flag or
subcommand prints clap's own `error: unexpected argument ...` / `error: unrecognized subcommand ...` message with usage, and a tip for a near miss (`a similar subcommand exists: 'info'`, `a similar argument exists: '--weld'`) or for an unknown `--flag` (`to pass '--bogus' as a value, use '-- --bogus'`);
a bare `fymesher` prints the help on stderr and exits 2, with no `error:` line.
Errors found after argument parsing (missing or unreadable files, refused outputs, IO) also print `{"error": "..."}` on
stdout; argument errors (unknown flag, missing value, a bad, non-finite or out-of-range number) print nothing on stdout.

**The WATERTIGHT RULE post-condition (FYM-WT1 / FYM-WT1v; `crates/fymesher-core/src/watertight.rs`).** A closed input gives a closed
output; the one exception is a deliberate card / billboard output, labelled. Every mesh-writing command (`clean`,
`decimate`, `remesh` (tri and quad), `quad`, `voxel`, `uv`, `run`, `run --attributes`; since FYM-F1 also `visibility
--glb / -o` and `field --predecimate`'s `work.glb`) compares the input as loaded with every
mesh it writes and puts one record into its stdout JSON (and into `clean --report` and `run.json`; `info` reports the
same position-welded `TopoSummary` under `"watertight"`; `quad_report.json` stays byte-identical to the router's
`quad.lod_dir` file):

    "watertight_check": {"watertight": bool, "boundary_edges": n, "nonmanifold_edges": n, "inconsistent_edges": n,
                         "nonpositive_volume_components": n, "volume": v, "input_watertight": bool, "opened": bool,
                         "open_by_design": bool, "meshes_checked": n, "allow_open": bool}

- `watertight` = 0 boundary edges, 0 non-manifold edges, 0 edges whose two faces are wound the same way, positive total
  signed volume (`volume > 1e-9 x bbox diagonal^3` whenever any component has 3D volume `|V_c| > eps`, rejecting
  coincident opposite-wound double walls; `volume >= -eps` when every component is flattened to ~0 volume, e.g. two
  back-to-back faces), AND every strictly negative-volume component (`V_c < -eps`) enclosed as an interior cavity
  (`solid-angle winding >= 0.5` from the remaining closed 3D components, rejecting an exposed inside-out component
  beside a larger outward shell while accepting hollow interior cavity shells). Both enclosed cavity shells and tiny
  closed parts flattened by decimation are counted in `nonpositive_volume_components`. Pinch non-manifold vertices with
  clean edges do not break `watertight` (`TriMesh::split_pinch_vertices` splits to identical 3D coordinates that the
  position weld merges back; vertex pinch is tracked under `manifold`). Both sides are measured on the POSITION-welded mesh: vertices with
  bit-identical f32 positions (`-0.0` = `0.0`) are one vertex, so a UV seam or a material border that the attribute
  writers split is not a crack; faces that repeat a vertex after that weld are skipped. An empty mesh counts as
  watertight. Several written meshes (quad LODs, voxel ladder, several `save` steps) fold into one record: the worst
  case (`watertight` all, counts maximum, `opened` any); quad also lists each LOD (`lods[].watertight` /
  `lods[].opened` on stdout). `run` checks every surface `save` and `quad.quadriflow_dir` artefact `save` (the final
  surface when the recipe saves none); a quad `lod_dir` artefact save is not checked separately.
- `opened` = `input_watertight` and not `watertight`. An OPEN input is never an error (fields only).
- `open_by_design`: a step of the recipe declares its output open on purpose (`topo.drop_hidden` param
  `open_by_design: true`; a step's report `detail.open_by_design`). It labels, it never hides: `opened` stays true.
  A router purpose file may not set it (`scripts/router/purpose.py`, fail closed).
- **Exit 3** (new): `opened` and not `open_by_design` and no `--allow-open`: the output IS written (inspect it), the
  JSON is printed as on success, one `fymesher: watertight rule broken: ...` line goes to stderr. `--allow-open` (on
  every command above) turns it into exit 0 with a `warning:` line; the fields still say so. Exit codes of the CLI:
  0 ok, 2 error (nothing written or a partial write is reported), 3 output written but the watertight rule is broken
  (or, `remesh --guarded` only, its `orientation_check` failed: FYM-RM1f; `--allow-open` does not accept that),
  4 output written but more faces than its face budget x (1 + tolerance) (FYM-BH1, `--allow-over-budget`; 3 wins over
  4), 101 internal error (panic), 130 cancelled (SIGINT/SIGTERM, FYM-P1).
- `decimate.qem_multipart` (and any decimation with `stall_recovery` + `stall_allow_topology_change`): the
  topology-changing stall-recovery passes 2-3 keep a closed mesh closed (`DecimateParams::stall_keep_closed`, default
  true): a collapse that would leave an edge with one or 3+ faces, or two faces wound the same way, is refused
  (`recovery_refusals.opens_closed`) and the component stops above its budget instead (the stalled-budget convention).
- The router (`scripts/router/route.py`): an arm whose run reports `opened` without `open_by_design` fails the hard
  guard `opened (watertight rule: closed input, open output)` on every purpose (the arm exits 3, so it has no
  candidate); a best-failing row that opened a closed input (`opened` / `watertight lost`) ranks after every row that
  did not; an `open_by_design` arm is labelled `open_by_design: true` in route.json.

Input rules (FYM-T20), each an exit-2 one-line error, nothing written:
- Every number flag (`--weld`, `--angle`, `--feature-angle`, `--crease-deg`, `--crease-weight`, `--parallel-nms`,
  `--s0`, `--offset`, `--target-edge`, `--target-rel`) must be finite: `nan`, `inf`, `-inf` give
  `fymesher: --weld must be finite, got 'inf'`. Angles (`--angle`, `--feature-angle`, `--crease-deg`,
  `--max-normal-turn-deg`, `--prepass-crease-deg`) must be in
  0..=180. Negative values may follow the flag with a space (`--offset -0.5`); a flag in the value slot
  (`--weld -o x.obj`) is named: `--weld needs a number, got the flag '-o'`. A `--weld` so large that it collapses the
  mesh to 0 faces is the error itself (`--weld 1e300 collapsed the mesh to 0 faces`).
- Input meshes with NaN/inf coordinates, or coordinates beyond the f32 range (|x| > 3.4e38: no glTF / Blender scene can
  hold them, areas would overflow), are refused.
- OBJ polygon faces (`n > 3`): convex polygons use the fan from their first vertex (identical to `tobj`), concave polygons up to 4096 vertices are ear-clipped in their Newell best-fit plane, and degenerate, self-intersecting, or > 4096-vertex polygons fall back to the fan.
- Every input file argument (`<in>`, reference / candidate / `--design` of `dist` / `score` / `bench-score`,
  `--guides`, `quad --work`, `guide-check --surface` / `--report`, `dist --cand-bench-frame`, `visibility --views`,
  `bench` spec, and `run` recipe / `--candidate`) is checked via `fymesher_core::io::check_regular_file` before opening:
  a missing file, directory, FIFO, device node, or socket is refused immediately with a one-line exit-2 error (never a
  hang).
- An output (`-o`, `--report`, `--dump`, or a file `quad` / `field` / `remesh --mode quad` write into their directory)
  may not be an input file (the mesh, `--guides` even where the run ignores it, `quad --work`, `visibility --views`),
  also through a symlink, a hard link, `./x` or `sub/../x` (same device + inode, or the same resolved path). Only the
  files a run actually writes count: `field` without `--predecimate` writes no `work.glb`, route A writes nothing under
  `raw/`. Two outputs of one run may not be the same file either (also when one is a dangling symlink to the other).
  The messages:
  - `fymesher: output path is the input file: 'x.obj'`, or `... : 'l.obj' is 'x.obj'` when the two names differ
    (every command but `visibility`);
  - `visibility`: `fymesher: -o 'x.obj' is the input file; choose another output path` (also `--scores`, `--glb`),
    `fymesher: --scores 'v.json' is the --views file 'v.json'; choose another output path`,
    `fymesher: --scores and --glb name the same file 's.glb'`;
  - `clean`: `fymesher: --report 'c.obj' is the same file as -o 'c.obj'`.
  An input that does not exist is reported as `not found`, also when an output names it.
- An output path (`-o`, `--report`, `--dump`, `--scores`, `--glb`, or a file inside the directory `quad` / `field` /
  `voxel --budgets` / `bench` write into) must not be a symlink at all — whether its target exists or is dangling —
  and is refused with exit 2 and nothing written, on every subcommand, as `run` and the attribute writers already refuse
  a symlink inside `--out`: `fymesher: cannot write 'link.obj': refusing to follow symlink`. (If a symlink resolves to
  an input file or another output of the same run, the same-file protection rule above refuses it first.) A symlink
  given as `--out` of `run` itself (a symlink to an existing directory) stays accepted: only symlinks along the paths
  written inside `--out` are refused. Name the real file instead.
- `guide-check <MESH>` (an OBJ is read as polygons): face indices follow the OBJ rules of the core loader: 1..=N
  (a vertex defined later in the file counts), negative = relative to the vertices read so far (`-1` = the last one).
  An index that is 0, out of range or not an integer, or a face with fewer than 3 vertices, is an error naming the
  line: `fymesher: 'm.obj' line 4: face index 9 is out of range 1..=3 (3 vertices)`. A mesh it cannot check is an
  error, exit 2, never a pass (FYM-FIX342): no vertices and no faces, vertices without faces, NaN / inf coordinates,
  coordinates beyond the f32 range, zero total area. This includes a LOD file without faces (`quad` refuses to write
  one, with or without guides, FYM-FIX302 / FYM-FIX344). `--lod K` needs `--report`, and the
  report must have a LOD K.
- `guide-check --s0` is an edge length: > 0 and within 1e-4 x .. 1e6 x the `--surface` bounding-box diagonal (a quad
  run reports an s0 above the diagonal for tiny LOD0 budgets; guide-check accepts it).
- Count and size bounds (FYM-T23; `crates/fymesher-core/src/bounds.rs`, re-exported by `crates/fymesher-cli/src/bounds.rs`). A value outside its bound is an exit-2 one-line
  error naming the flag, the value and the bound, given before anything is allocated for it
  (`fymesher: --samples 99999999999 is above the maximum 50000000 (~59 bytes per sample: 5e7 is ~3 GB) (see --help)`);
  a value inside runs exactly as before. Integer counts must be integers (`--samples expects an integer, got '1.5'`).

  | flag | bound | why |
  |---|---|---|
  | `dist --samples`, `mirror-asym --samples` | 1 ..= 5e7 | ~59 bytes per sample at peak (1e7 measured 593 MB, 5e7 2.94 GB; 1e8 aborted at a 6 GB cap) |
  | `remesh --iterations`, `--budget-iterations`; `field --thin-bands` | 0 ..= 1000 | each is a full pass over the mesh (defaults 10, 3, 8) |
  | `remesh --target-faces` (also with `--mode quad`), `quad --budgets` (each) | <= max(1e7, input faces) | the remesh peaks at ~250-420 bytes per output face: 1e7 faces is ~2.5-4 GB. At the maximum a remesh takes ~5 min (359 s at `--target-faces 1e7`, 292 s at the minimum edge: measured), so the at-limit acceptance is a unit test, not a CLI test |
  | `voxel --faces`, `voxel --budgets` (each) | 1 ..= 1e7 (`bounds::MAX_FACES`; fixed, not raised by the input's size: the voxel output does not grow with the input) | the ladder holds a surface of 8 x the largest budget faces; the cell clamp (0.25 % of the longest side) already caps it at ~1.5 M faces |
  | `voxel --budgets` (number of entries) | <= 16 (`bounds::MAX_LODS`), checked before the mesh is loaded | the ladder keeps every LOD until the last is made (250 x 2e6 aborted at 5 GB); `--cell` errors print the cell in short form (`cell 1e-300`) |
  | `quad --budgets` (number of entries), bench `props[].budgets` | <= 16 | each entry is a full LOD run (1000 entries ran past 120 s) |
  | `remesh --target-edge L`, `--target-rel F` | L (or F x bbox diagonal) >= the edge that gives max(1e7, input faces) faces on the input's area | same face bound; the message shows the minimum, rounded up. The default edge (`--target-rel 0.01`, when none of the three is given) is checked the same way and the message says "the default --target-rel 0.01" |
  | `features --params`, `field --feature-params`: `rings` | <= 32 | every edge walks that many vertex rings (cost ~rings^3 per edge; default 2) |
  | `visibility --dirs`, `--views` | <= 4096 directions (V1) | |
  | `bench-score --samples` | 1 ..= 1e7 | samples per surface and direction: ~150 bytes per sample at peak, ~220 with `--design` (four directions); 1e7 measured 1.57 GB / 6.4 s, with `--design` 2.20 GB / 15.1 s (on top of the meshes) |
  | `guide-check --s0` | 1e-4 x .. 1e6 x the surface diagonal (T20) | |

  Not bounded, because a big value cannot allocate or loop: `decimate --target-faces` and `--predecimate` (decimation
  only removes faces; a budget at or above the input is a no-op), `field --thin-min-edges` (a threshold),
  `field --parallel-nms` (a radius; the chain comparisons do not depend on it), `guide-check --lod` (must name a LOD of
  `--report`), `visibility --seed`, `bench-score --seed` (seeds a hash, allocates nothing).

  Unknown keys in JSON params (`clean --params`, `features --params`, `field --params` / `--feature-params`, `quad --params`,
  `quad --rb-params`, `guide-check --params` (FYM-T42; also the nested `guide` object of `quad --params`), `decimate --work` including its nested `fair_params` (FYM-T41), and the PyO3 bindings `feature_edges_voting` / `cross_field` `params_json`) are rejected (`#[serde(deny_unknown_fields)]`):
  exit 2 on the CLI naming the flag and unknown key (nothing written), or `ValueError` in Python. Counts inside JSON params (`clean --params`, `field --params` / `--feature-params`, `quad --params` / `--rb-params`,
  `remesh --rb-params`, `decimate --work`, `guide-check --params`, and the bench spec's `dist_samples`, `arms`,
  `props[].budgets`) go through `bounds::check_params` after the JSON is parsed: a one-line exit-2 error
  `fymesher: --params: k1 4000000000 is above the maximum 4096 (rays per face; the default is 8) (see --help)`; nested
  fields show their path (`field.eig_iters`). The table is `PARAM_BOUNDS` in bounds.rs, matched on the field's last
  name (or the path's end for a dotted key); every integer field of every params struct is in it or in `UNBOUNDED` with a reason (a unit test fails for a new
  field that is neither). Lists (`scale_ladder`, `walk_guards`, `layout_scales`): <= 64 entries. A few fields also have a lower bound (one line `below the minimum`, exit 2, instead of an exit-101 internal error); the dotted names (`refit.rounds`, `close.max_cells_axis`) match on the path's end.

  | fields | bound | why |
  |---|---|---|
  | `k1`, `k2`, `k3`, `seal_big_dirs` | <= 4096 (`k1` also >= 1) | rays / directions per face or loop (defaults 8, 56, 192, 24); `k1` 0 is a divide by zero (`k2` / `k3` 0 skip stage 2 / stage 3) |
  | `seal_dp_max` | <= 512 | the fill DP is O(n^3) time for a loop of n edges (two holes: 512 3.5 s, 2048 138 s, 4096 > 300 s) |
  | `close.max_cells_axis` | >= 1, <= 640 | voxel grid of axis^3 cells (320 = 33 M); 1 works, 0 is an index out of bounds |
  | `close.min_close`, `close.max_close` | <= 16 | closing radius in voxel cells; the grid is padded by max_close + 3 cells per side (at max_cells_axis 640: 16 took 134 s / 1.5 GB, 64 ran past 300 s; max_close 1000 aborted) |
  | every `*_rounds`, `*_iters`, `*_smooth`, `passes`, `iters`, `rounds`, `eig_iters`, `iters_coarse`, `iters_fine`, `relax_steps`, `thin_chains`, `collapse_passes`, `untangle_*`, `taubin_iters` | <= 1000 | each is a pass over the mesh |
  | `tangent_hops`, `cluster_hops`, `ring0`, `ring_max`, `cap_ring_max`, `relax_rings`, `spread_rings`, `zone_rings` | <= 1000 | breadth-first rings / hops |
  | `refit.rounds` | <= 300 | each round is a full Hoppe refit (1000 rounds took 275 s on a 20k-face mesh; default 6) |
  | `min_escapes` | >= 0, <= 1 | a face is seen from a side when at least `min_escapes` rays escape; `1` (default) requires >= 1 escaping ray, `0` keeps all non-degenerate faces without visibility dropping, > 1 is rejected |
  | `rings` (voting) | <= 32 | cost ~rings^3 per edge |
  | `symmetry_asym_samples`, `refit.samples`, `guard_samples`, bench `dist_samples` | <= 5e7 | ~59 bytes per sample |
  | `keep_largest` | >= 1, <= 1024 | largest components protected from culling (default 1) |
  | `min_component_tris` | >= 1, <= 10000 | minimum triangle floor per surviving component (default 6) |
  | `max_cap_steps` | >= 1, <= 64 | capacity escalation steps in the flow integer solver (default 16) |
  | `max_subdiv_steps`, `max_hole_edges` | <= 64 | lattice-edge splitting steps (default 12) and O(n^4) DP hole-fill cap (default 16 = `flow::DEFAULT_MAX_HOLE_EDGES`, was 24 before FYM-T37; measured: holes of up to 9-12 edges occur, see `docs/QUADS.md`) in `flow` |
  | `scale_ladder`, `walk_guards`, `layout_scales`, bench `arms` (entries) | <= 64 (`scale_ladder` also >= 1 entry, each 1e-6 <= abs(entry) <= 1e6) | each entry is a full pass; an empty `scale_ladder` is an unwrap on None, an entry 0 a lattice spacing 0 (index out of bounds), a tiny one overflows the lattice index (1e-300: integer overflow, 1e-310: index out of bounds); a negative entry works as its absolute value (default 0.8 to 1.04) |
  | `seed`, `strip_max_tris`, `patch_max_faces`, `seal_max_edges`, `seal_big_max_edges`, `confetti_faces`, `refill_max`, `max_loop_corners`, `min_faces`, `min_loop`, `chi_trigger`, `coarsest`, `flow_max_pops`, `predecimate`, `work_faces_min`, `target_faces`, `thin_min_edges`, `min_chain_edges`, `walk_len_dominant` | not bounded | thresholds and caps: nothing is allocated from them (reasons in `UNBOUNDED`) |
- The bounds are per field: they prevent aborts and unbounded memory, they do not bound the run time of combinations (`refit` runs once per LOD: `refit.rounds` 300 with 16 `--budgets` did not finish within 600 s on a small icosphere).
- IO errors name the path: `cannot write 'ro/x.obj': Permission denied (os error 13)`.
- Paths that are not valid UTF-8 work in every command (`visibility` included since FYM-T20t); JSON reports and
  messages render them lossily (U+FFFD for the bad bytes) while the real file is opened and written. (`bench` refuses a non-UTF-8 config / `--out`: its report stores them as JSON
  strings.)

```
fymesher info <in> [--weld TOL]                                                        [M0]
fymesher diagnose <in> [--json OUT] [--mark OUT.glb] [--mark-max-faces N] [--max-list N] [--weld TOL] [--debris-area S]
                  [--self-intersections] [--visibility] [--uv-overlaps]                 [FYM-DG1]
// every subcommand also takes the global --progress <stderr|fd:N|append:PATH|PATH> (FYM-P1 additions, below)
fymesher features <in> [--angle 35] [--weld TOL]                                       [M0]
                [--mode dihedral|voting] [--params '{VotingParams}'] [--dump edges.json] [--guides g.json]  [M2]
                [--length-per-area]                                              [FYM-FIX306]
  // JSON: feature_edges, corners, feature_length; with --length-per-area also feature_length_per_sqrt_area
  // (= length / sqrt(area), scale- and tessellation-free; the router's crease35_length)
fymesher decimate <in> -o <work.glb> --target-faces N [--crease-deg 60] [--crease-weight 0.5]
                [--max-normal-turn-deg 90] [--stall-recovery on|off]                  [DC1: defaults changed]
                [--keep-components]                                                    [DC3: opt-in]
                (the stall recovery refuses collapses below 80 % of a closed component's volume) [FIX295]
                (whole input parts with no face left, open or closed: one stderr `note:` with their count and area
                 share; not with --work)                                                      [FIX312]
                (volume stop, default: every closed part, whichever way its faces are wound; open parts are not protected and
                 are counted in the report. No collapse takes the signed volume of a closed, not flat vertex-connected part below
                 80 % of that part's input volume: the first one that would freezes that part (no more collapses in it) and
                 the other parts go on reducing [FIX345]. A run that reaches its budget exits 0; one with no allowed
                 collapse left writes the mesh and exits 4 at any overshoot of the budget (no 10 % tolerance), with one
                 stderr line naming faces, budget, the frozen parts and the faces they hold, and the lowest volume ratio;
                 stats.volume_floor (only on that miss) = {ratio (all bound parts together), part_ratio (the lowest),
                 min_volume_ratio, and on a model of more than one part parts_frozen, faces_frozen},
                 (a run that stall_guard stops is an error bound stop, also with parts frozen: no stats.volume_floor, no
                 volume line, the ordinary tolerance)
                 on a model with both closed and open parts stats.volume_parts = {bound, open, flat} and one stderr
                 `note:` names the bound and open counts. A part with inconsistently wound faces has no signed volume and counts as open.
                 --allow-over-budget accepts the miss (exit 0, the mesh stays stopped). --work is not bound. After
                 --prepass the bound is against each input part's volume; a part the pre-pass alone takes below it is named
                 on stderr. --keep-components and --weights / --controls are bound. The recipe module decimate.qem
                 (builtin:decimate, not its attribute-carrying run) follows the same rule and its step report carries
                 stats.volume_parts; its param `allow_volume_loss: true` is the recipe form of the flag)  [FIX319, FIX331, FIX333, FIX345]
                [--allow-volume-loss]  (continue to the budget and only report the loss) [FIX319, FIX331]
                (report only: when the output / input volume of the closed, not flat components, in total or for one of
                 them, is below 80 %: stats.volume = {ratio, components[] when > 1}; stderr `note:` when the input is
                 closed and the total is below; with --prepass the whole meshes are compared, without components, and
                 --work reports `work.volume` = {ratio} the same way)                                  [FIX303]
                [--work '{WorkParams}' | --weights weights.json] [--controls c.json]   [M2, R4b, X2] (S1b: pinch split + QEM)
                [--guard-folds]  (plain, weights or controls; see Visible folds below)
                [--allow-open]                                                         [WT1]
                [--allow-over-budget]                                                  [BH1]
                [--prepass off|on|auto] [--prepass-faces 1500000] [--prepass-threshold 4000000]  [P3]
                [--prepass-crease-deg 30]                                              [P5]
fymesher remesh <in> -o <out.obj|.glb> [--target-faces N | --target-edge L | --target-rel F]
                [--iterations 10] [--feature-angle 35] [--guides g.json] [--weld TOL]
                [--mode tri]                                                           [M0: tri]
                [--features voting|dihedral] [--predecimate N] [--budget-iterations 3] [M1]
                [--guarded] [--no-repair]                                              [FYM-RM1]
                [--mode quad|quad-dominant] [--backend route-a|route-b]                [M3] (-o is a directory)
                [--allow-open]                                                         [WT1]
                [--allow-over-budget]                                                  [BH1]
fymesher score <reference> <candidate> [--weld TOL]                                    [M0]
fymesher validate-guides <g.json>                                                      [M0]
fymesher quad <in> -o <dir> --budgets a,b,c [--mode quad|quad-dominant] [--backend route-a|route-b]
                [--params '{QuadParams}'] [--rb-params '{RouteBParams}'] [--work work_v01.glb]
                [--guides g.json]                                                      [M3, M4]
                [--allow-open]                                                         [WT1]
                [--allow-over-budget]                                                  [BH1]
                [--prepass off|on|auto] [--prepass-faces N] [--prepass-threshold N] [--prepass-crease-deg 30]  [P5]
fymesher guide-check <lod_quads.obj> --guides g.json --surface work_v01.glb --s0 S     [M4]
                [--params '{GuideParams}'] [--report quad_report.json [--lod K]]
fymesher dist <reference> <candidate> [--samples 200000] [--cand-bench-frame bakeref_v01.json]  [M3]
fymesher mirror-asym <mesh> [--axis x|y|z] [--offset 0] [--samples 200000]             [M4]
fymesher clean <in> -o <out.glb|.obj> [--report full.json] [--params '{"passes":1,..}']  [M1]
                [--allow-open]                                                         [WT1]
                [--prepass off|on|auto] [--prepass-faces N] [--prepass-threshold N] [--prepass-crease-deg 30]  [P5]
fymesher field <in> -o <dir> [--predecimate N] [--weld=-1|0|TOL] [--features voting|dihedral|none]
                [--feature-angle 35] [--feature-params '{..}'] [--params '{FieldParams}'] [--guides g.json]
                [--thin-bands 8] [--thin-min-edges 3] [--parallel-nms 0] [--allow-open]  [M2]
   // writes <dir>/field_report.json, features.json, field_dirs.f32 (F x 3 f32, one cross direction per face),
   // singularities.json, work.glb (when pre-decimated). --weld=-1 loads a pinch-split working copy as is
fymesher visibility <in> [--dirs 64] [--seed S] [--cone AXIS,DEG | --views v.json] [--ground-z Z] [--eps E]
                [--weld TOL] [--scores s.json] [--glb vis.glb] [-o mesh.obj|.glb] [--allow-open]  [V1]
                [--prepass off|on|auto] [--prepass-faces N] [--prepass-threshold N] [--prepass-crease-deg 30]  [P5]
fymesher bench <bench.json> [--dry-run] [--only PROP] [--out DIR]                      [M6]
fymesher voxel <in> -o <out.obj|.glb> [--faces N | --cell S] [--no-project] [--sharp] [--solid] [--weld TOL]   [L4a]
                [--budgets a,b,c]    (ladder: -o is a directory, one lod<i>.glb per budget; not with --faces)
                [--allow-open]                                                         [WT1]
                [--allow-over-budget]                                                  [BH1]
                [--prepass off|on|auto] [--prepass-faces N] [--prepass-threshold N] [--prepass-crease-deg 30]  [P5]
fymesher uv <in> -o <out.glb|.obj> [--set 0|1] [--texture-size N] [--margin-px M] [--max-stretch S] [--max-stretch-linf L] [--max-charts K] [--params JSON] [--developable] [--quad-loops] [--upright] [--up-axis A] [--stack-symmetric] [--wrap] [--link-images] [--allow-open]   [FYM-UV1, FYM-UV2, FYM-UV4, FYM-UV6]
fymesher modules [--json] [--kind KIND] [--class CLASS]                                [L1b-3]
fymesher recipes [--json]                                                              [L1b-3]
fymesher run <recipe.json|builtin:NAME> <in> -o <dir> [--candidate MESH]               [L1b-3]
                [--set STEP.FIELD=VAL] [--save [WHAT=]REL_PATH] [--weld TOL]
                [--provenance PROV] [--explain] [--attributes]
                [--embed-images | --link-images] [--allow-open]                       [WT1]
                [--allow-over-budget]                                                  [BH1]
                [--prepass off|on|auto] [--prepass-faces N] [--prepass-threshold N] [--prepass-crease-deg 30]  [P5]
fymesher bench-score <reference> <candidate> [--design <mesh>] [--samples 200000] [--seed 1] [--json]  [L2a]
                [--unreg <mesh>] [--delta-inj <DELTA_INJ>] [--degrader-calibrated] [--generated-no-truth]
fymesher bake --high <HIGH> --low <LOW> [-o <dir>] [--maps LIST] [--size 1024] [--tile-size 512]       [FYM-BK3]
                [--margin-px N] [--supersample 1|2|4] [--rays 64] [--seed 42]
                [--normal-y opengl|directx] [--bit-depth auto|8|16] [--cage auto|survey|DIST]
                [--max-distance D] [--ao-distance D] [--thickness-distance D] [--backface-cos -0.25]
                [--no-closest-fallback] [--auto-unwrap] [--orm] [--force-textures] [--no-glb]
                [--match-by-name] [--udim] [--probe-only] [--backend auto|cpu|gpu] [--params '{BakeParams}']
                [--allow-open]                                                         [FYM-BK3v]
                [--height-range global|tile]                                           [FYM-BK5]
                [--double-sided auto|on|off]                                           [FYM-FIX347]
```

`info` adds `topology.dropped_degenerate_faces` when the weld drops triangles (polygons are fanned into triangles
first, so one bad polygon can count more than once): those with a repeated vertex, in the
file (`f 1 2 2`) or after welding (`--weld`). The key is omitted when 0; the other `topology` counters
(`degenerate_faces`, `closed_manifold`, ...) describe the mesh after the drop.

What a command drops or changes is said on stderr, one line each; a note changes no output byte (FYM-FIX328):
- `clean` (and a `clean.t210` step of `run`): `note: clean: dropped 19 of 20 parts (19 small components of at most 64 triangles); the output keeps 1 part` (when any part is dropped whole, small or large: a large part alone reads `(1 component of more than 64 triangles)`), with `parts_dropped` + `notes` in the summary / report; `clean` and every `clean.t210` step of `run` also warn (`warning: ...`, kept in the summary's `notes` / the step's `warnings` in run.json) when the retry snapshot cannot be written and is held in memory.
- every command that welds its input on load: `note:` with the number of degenerate faces the weld dropped.
- `decimate`: `--work` names the faces of small components it drops (whole parts that disappear were named already).
- `run`: `note:` per step (named `(step ID)`) that drops parts or faces (`clean.t210`, `cull.*`, `topo.drop_hidden`, `decimate.*`, `skin.*`, `weld.components`, `remesh.tri` flat / missing parts) or clamps the voxel cell.
- `run --attributes`: the same notes (also in `notes`), plus `uv.unwrap` replacing a sampled set 0, the input's animations / cameras / other nodes, and UV sets above 0 on an OBJ write.
- geometry-only outputs: the `dropped from the input` warning also names cameras, scene nodes, the normals / colours / UVs of a PLY input, lights, other glTF extensions, extras, and OBJ object / group / smoothing names (`groups`).
- every command that loads a mesh (not `bench` / `bench-score`): `note:` with the number of glTF POINTS / LINES primitives skipped, and of polygons triangulated; the degenerate-face line also for `decimate --weights / --controls` and recipe loads. These lines are also in the `notes` of `clean`, `uv` and `run --attributes`.
- `decimate`: one `note:` each for split pinch vertices and for a stall recovery that ran.
- `quad` and `remesh --mode quad`: a `note:` per stage (working copy, each LOD) with fewer parts than the one before (also `notes` in the summary).
- `--prepass`: a `note:` with the face counts before and after the clustering.
- `voxel`: a `note:` (also `notes`) when the output has fewer parts than the input.
- `uv`: every entry of `notes` is on stderr too. `run --attributes`: the transfer's replaced normals and synthesized faces.
- `bake`: a `note:` (also `notes` in bake_report.json) naming what `low_baked.glb` does not carry of the low mesh.

`uv` says what it breaks or loses (FYM-FIX307), one stderr line each plus the same text in `notes`, output bytes unaffected:
`note:` when set 0 is replaced while a written material samples a texture through it (remedy: `.glb` output without
`--set` (the new UVs then go to a free set), or a re-bake); `note:` with the counts of animations, cameras and other nodes of a glTF input that the one flattened output mesh
does not hold (printed before the write); `warning:` when less than 0.2 of the atlas is used (stats key `low_utilisation`).

`uv` UV set (FYM-FIX326): without `--set`, the new UVs go into set 0, unless a material of the input samples a texture
through set 0 and the output is `.glb`: then into the first UV set that does not exist yet (1, or 2 / 3), set 0 and the
materials stay as they are, and a `note:` (also in `notes`; report `set`) names the set and the re-bake commands (with the non-default unwrap flags of this run and a small `--cage`, 1e-4 of the bbox diagonal: both meshes are the same
surface). An OBJ material counts as sampling set 0 for a `.glb` output only through `map_Kd` / `map_Ke`, the two maps the GLB holds (FYM-FIX328). Exit 2 when
no set is free. `--set 0` replaces set 0 (with the warning above). An `.obj` output holds one UV layer: set 0 is replaced and
the note says so. A kept set 0 of an OBJ / PLY input is V-flipped into the GLB convention. The router module `uv.unwrap`
keeps its own `set` param (default 0).

`clean` default weld (FYM-FIX211): `1e-6` mesh units, times the bbox diagonal when that is below 1, so a small mesh is not
welded away; an explicit `--params '{"weld": ..}'` is absolute. A run that would remove every face exits 2 and writes
nothing. Recipe steps (`clean.t210`) keep the absolute default. `bake` lists a missing texture or material library of the
high mesh in `warnings` and on stderr (exit 0).

`features --mode voting` size scaling (FYM-FIX315): the largest input measured is a 30.72 M-face noisy box, 4 min 15 s
and 4.0 GiB peak RSS raw (4 min 3 s cleaned; 4 threads, dev box, shared machine). Time grows faster than the face count
on a noisy mesh: 7.68 M / 17.28 M / 30.72 M faces take 9 / 45 / 255 s (gap bridging dominates at 30.72 M).

This block lists every subcommand and every flag of its `--help` (a test, `api_md_synopsis_matches_help`, keeps
them equal). There is no `render-views` subcommand (M5, not built: the MCP tool `render_views` is a stub), no `--lods` (use
`quad --budgets a,b,c`) and no `--recipe`.

Example (the form the brief asked for): `fymesher remesh in.glb -o out.obj --target-faces 3200 --guides g.json`.
`remesh` (tri) is the **isotropic** remesher: near-equilateral triangles of one edge length over the whole surface, at a
face budget (`--target-faces N`) or an edge length (`--target-edge` / `--target-rel`). For the fewest faces at a given
error use `decimate` (QEM, adaptive); for one closed outer shell use `voxel`. It accepts open boundaries.

**Since FYM-RM1 (2026-12-18)** (measurements: `docs/research/rm1/RM1_REMESH_BUDGET_v01.md`):
- Without `--guarded`, input that is non-manifold / inconsistently oriented / has degenerate faces is refused (exit 2,
  nothing written), as before RM1 (FYM-RM1f). With `--guarded` it is repaired first (`clean::repair_manifold`:
  non-manifold faces detached, orientation by area-majority BFS, degenerate / duplicate faces dropped) and the report
  gets a `repair` member; exit 2 when the repair leaves no faces or still non-manifold edges, or (FYM-RM1g) when it
  re-wound an inside-out shell whose nesting is ambiguous (below); `--guarded --no-repair` keeps the refusal.
- Default `--target-faces N` (unchanged): pre-decimation to max(40 x N, 60 000), edge from the area, at most 3 re-runs
  rescaling the edge by sqrt(faces / N), stop inside 0.9..1.1 N. On feature-rich, multi-part or high-genus input it
  stalls 2-60x above N (PG9b: 11 of 12 runnable cells miss N by more than 10 %). A result above 1.1 N gets one guarded
  recovery pass (reported in `budget_recovery`). Its output is rejected (legacy output kept, exit 4, `rejected_reason`)
  when the sub-resolution components it would retire hold more than 5 % of the input surface area in total.
- Flattened parts (FYM-FIX312): the default loop's collapse has no link condition and can fold a smooth closed part into
  two faces of zero volume. After the loop each closed input part of positive volume is compared with its output
  counterpart. When the parts that came out flat or missing hold more than 5 % of the input surface area, the recovery
  pass runs even within the budget (`budget_recovery.legacy_flattened`); if its output is rejected too, the run is
  refused: exit 4, the output IS written, one stderr `fymesher:` line naming the count and the share, and
  `flattened_parts` = {input_parts, count, area_share} in the report. `--allow-over-budget` does not accept it. At or
  below 5 % one stderr `note:` names them and the run continues. An adopted recovery names the share of the parts it
  retired (stderr note and `budget_recovery.retired_area_share`).
- Per-part sizing (FYM-FIX334): on a model of two or more vertex-connected parts, a part's target edge is the shorter
  of the model's edge and the part's bounding-box diagonal / 8, so a small part beside a large one is not dissolved. The
  refined parts add at most 25 % of the face count estimated at the model's edge alone; parts are refined largest first,
  one that no longer fits keeps the model's edge. A one-part model is not affected. An explicit `--target-edge` is taken
  literally (no per-part sizing).
- Per-part sizing under `--target-faces N` (FYM-FIX346): a small part gets the edge bounding-box diagonal / 8 of its own,
  largest part first, while the faces this adds stay within 25 % of the faces the other parts' area gives them at N, so
  these keep at least 75 % of theirs. Not sized: a part below 2.5 faces' share of the area whose input has fewer faces
  than it would be given, a part that would be given fewer than 4 faces, and a part that decimation cannot bring down
  to the faces it would be given (many holes or handles). These faces are a reserve and a limit: at every stage (pre-decimation, retirement, remesh, budget loop, QEM
  trim) the sized parts are handled apart from the rest, together they never end with more than their reserve, and the
  budget loop steers the other parts with what is left. A part that is not sized keeps the model's edge or is retired as
  before, and is named when it shrinks. When the sized parts cannot be brought down to their reserve after a remesh run,
  the result without sizing is taken (with and without `--guarded`). When the guarded run with sized parts still ends
  above 1.1 N, the remesh is repeated without sizing, from the same pre-decimated mesh, and the lower face count wins. A one-part model is not
  affected, nor is `--iterations 0` without `--guarded`.
- Parts that lose area (FYM-FIX331): a part that per-part sizing does not reach (thin and long, beyond the 25 % of
  faces, or under `--target-edge`) can still shrink. Every output is compared with the input part by part
  (vertex-connected, numbered by face count, largest first): a part that keeps less than 90 % of its surface area is
  named on stderr (`note:`; number, faces, bounding-box centre, ratio), in `shrunk_parts` = [{part, input_parts, faces,
  center, area_ratio}] (for `run --attributes`: in each entry of `remesh`) and, for `remesh` and `run --attributes`, in
  `notes`. At most 8 parts are named (the worst), the rest are counted. The exit code does not change. `--mode quad`
  has no per-part sizing; it names such a part per LOD (`quad: LOD k: ...` in `notes`, all of them in `shrunk_parts`,
  each with its `lod`).
- `--guarded` (opt-in, needs `--target-faces`): the guarded budget remesh of FYM-D2 (the settings of
  `builtin:remesh-budget` with the CLI's 10 passes): sub-resolution components retired (area < 2.5 N-th of the total,
  or beyond the largest N/16), pre-decimation to clamp(4 N, 2 000, max(2 N, 120 000)), guarded Botsch-Kobbelt split /
  collapse / flip / relax with the Dey-Edelsbrunner-Guha link condition, scale-aware `dihedral` features at 40 deg
  (`--features` / `--feature-angle` / `--budget-iterations` / `--iterations` still override), a bracketed edge-length
  controller (default 5 re-runs, band 0.92..1.05 N) and a final QEM trim when still above 1.05 N. The report adds
  `pipeline: "guarded-budget"`, `components_retired`, `qem_trimmed`, `repair`, `orientation_check`. It lands within 10 % of N on 15 of
  PG9b's 16 cells and 16 of 16 held-out cells; the miss is a high-genus surface (the link condition keeps every
  handle, so the face count floors above N: gso-squirrel, genus 98, 1,074 tris for N = 674). Not the default: at equal
  faces it beats the default on 21 of 26 comparable cells and loses 5 (held-out, where the default's overshoot, QEM-decimated to
  the same count, is closer to the input), so the default rule keeps it opt-in.
- `--guarded` orientation (FYM-RM1f / RM1g / RM1h, `shell_orient`): the area-majority repair has no outward test, so
  a closed component the repair re-wound and left inside-out is decided against the FINAL orientation of the shells
  that enclose it (enclosure sign-normalised at up to 33 face centroids, enclosing shells first): reversed when nothing
  encloses it or when its enclosing chain alternates in sign and ends inward, kept as a cavity when its innermost
  enclosing shell ends outward; when its nesting cannot be resolved from the samples (mixed inside / outside samples:
  it intersects or touches another closed shell; or the chain does not alternate) the guarded remesh refuses the input:
  exit 2, nothing written, no override. Components the repair did not re-wind (a consistently inside-out input) and
  positive shells are never reversed. A cavity whose MAJORITY of faces pointed outward is repaired into a positive
  shell and kept as a nested solid (rc 0; indistinguishable from an intended nested solid; FYM-RM1run).
  After the remesh every closed 3D output shell is matched to source shells (the nearest source face at up to 9 of its
  face centroids) and their own-volume signs are compared: `orientation_check` counts `new_inside_out` (positive source
  -> negative output, exposed OR nested), `flipped_negative_source`, `exposed_negative_source` (FYM-RM1h: a negative
  source shell that lay inside another closed source shell comes out negative inside NO closed output shell: its parent
  was lost, a solid became an exposed inside-out shell), `ambiguous_lineage` (FYM-RM1h: the samples matched source
  shells whose verdicts differ and one of them fails; no lineage is chosen), `inherited_inside_out` (same sign and same
  containment: a cavity that stays enclosed, or an inside-out input part that was and stays exposed), `undetermined`
  (source match open or flat), `repair_shells_reoriented`, and lists up to 32 such shells (each with `enclosed`,
  `source_enclosed`, and for `ambiguous_lineage` the `candidates` verdicts with their votes). `new_inside_out +
  flipped_negative_source + exposed_negative_source + ambiguous_lineage > 0` exits 3 (the output IS written; neither
  `--allow-open` nor `--allow-over-budget` accepts it; 3 wins over BH1's 4, and the budget / watertight stderr lines
  then say that their flag would not clear the exit). Limits (not a general safety proof): correspondence is geometric
  (no provenance through the remesh; an output shell that lands on another source shell of the same verdict passes); 9
  samples and ONE containment probe per shell (the centroid of its largest face: intersecting or folded shells can be
  misjudged); f32 position weld; output shells with |V| <= 1e-9 x diag^3 are not classified; the in-memory output is
  checked, the saved file is not re-read; open output parts (their sign depends on the origin) and the default path (no
  `--guarded`, whose new inversions FYM-RM1x measured: helmet, toy car) are unguarded. The exit-3 wiring test uses a
  debug-only hook (`FYMESHER_DEBUG_TEST_INVERT_OUTPUT`, compiled out of release builds); release test builds check the
  hook is inert and have no CLI-level exit-3 orientation test.

### `fymesher voxel` [L4a]

Voxel remesh of the **outer visible shell** of any input (soups, open, non-manifold, self-intersecting, double-shell
and inside-out parts are fine), and the voxel + QEM ladder `vc_ours`. Implementation and the full method:
`fymesher_core::voxel` (module docs). Core API:

```rust
voxel::voxel_remesh(&TriMesh, &VoxelParams) -> Result<(TriMesh, VoxelReport)>
voxel::vc_ladder(&TriMesh, &LadderParams) -> Result<(VoxelReport, Vec<(TriMesh, LodReport)>)>
VoxelParams { resolution: Resolution::{Cell(s) | Faces(n)}, band: 2.0, sign: SignMethod::{AxisVote | ZWinding},
              fill_cavities: true, project: true, project_max_cells: 1.5, project_normal_min: 0.3,
              project_rounds: 2, visibility: true, vis_dirs: 16, sharp: false, min_cell_rel: 0.0025,
              max_cell_rel: 0.02, max_nodes_axis: 2048, pad: 2, max_faces: 20_000_000 }   // serde, partial JSON ok
LadderParams { budgets, oversample: 8.0, voxel: VoxelParams, crease_deg: 35.0, crease_weight: 100.0 }
```

- `--faces N`: one LOD of N faces: voxel remesh at `Resolution::Faces(8 N)`, then QEM (`decimate`) to N. Budgets
  (`--faces`, `--budgets`) must be >= 4 (a closed surface needs 4 triangles; smaller ones used to give a 2-face
  zero-volume pillow).
- `--cell S`: the raw voxel surface at cell S (mesh units), no QEM.
- `--budgets a,b,c`: `-o` is a directory (created if missing; `lod<i>.glb` per budget, in the given order). One voxel
  remesh at 8 x the largest budget (or at `--cell S`), each LOD decimated from that one surface.
- **Resolution rule** (`Resolution::Faces(n)`): `cell = sqrt(3 A / n)`, A = the area of the input faces some camera
  sees (`face_visibility`, 16 directions): a surface-nets surface has about `(|nx|+|ny|+|nz|) A / cell^2` quads
  (1.5 on average), 2 triangles each. Clamped to [0.25 %, 2 %] of the longest box side (JSON `cell_clamped`; a
  `note:` line on stderr when the clamp bit).
- **Memory bound**: two estimates before any grid allocation and one exact count after the sign stage, each a one-line exit 2 above its bound. Output faces:
  `3 x visible area / cell^2` against `max_faces` (20 M; about 4.0 GB peak at 19.2 M faces for a single shell, about 200 bytes per output face).
  Sign stage: line crossings of ALL input faces, hidden ones included, `sum of (|nx|+|ny|+|nz|) x area / cell^2`
  (one O(n) pass) against `max_crossings` (3e8, about 11 bytes per crossing measured; JSON `estimated_crossings`). A shell
  with 200 hidden nested copies has the same visible area but about 100 x the crossings: it is refused at a cell where
  the single shell runs. Third bound: closed parts no ray sees (a cloud of bubbles) pass both estimates, so after
  the sign stage `2 x surface cells` (about 2 faces per cell, 1.96-2.05 measured) is checked against `max_faces` (message
  contains "surface cells"). Hidden area can still make the peak per output face larger than 200 bytes below the bound.
- **`--solid`** (`VoxelParams::solid`, `voxel.remesh` parameter `solid`, default off; FYM-FIX348): the input is a
  solid body; when its mean wall `2 |V| / A` is below 1 cell, the hollow is filled wherever none of the 3 principal
  axes and fewer than 2 of 32 spread lines leave the body on both sides and at least 4 hit it on both, so
  holes and one open side are closed, while the channel between two opposite openings (at least 2 spread lines through
  both, or a principal axis) and walls of 1 cell or more stay open.
- Without `--solid` nothing is filled. When the thin wall breaks into pieces that the fill would make fewer, one line on
  stderr and in `notes` says so, with the pieces `--solid` would leave after tunnel repair (`voxel.thin_shell_pieces`,
  `thin_shell_pieces_solid`). JSON `voxel` also has `wall_cells`, `shell_nodes_filled`
  and `nonpositive_components`; all need `fill_cavities`, except the last. An output with fragments of zero or
  negative volume is named on stderr and in `notes`, also after a `voxel.remesh` step of `run` (the exit code does not
  change).
- **Limits of `--solid`**: one wall measure for the whole input (a thick part next to a thin shell turns the fill
  off); two holes that face each other keep a channel between them when 2 of the lines pass through both; an opening
  seen only under a small angle (a long bent pipe) is filled; a wide mouth is closed with a shallow dimple (about an
  eighth of its radius), not exactly flat.
- **Thin parts (below 1.42 cells)**: surface nets itself can leave near back-to-back ridge edges (no crossing) on
  parts thinner than 1.42 cells (also with `--no-project`); the guard never adds one. The thin-part rule is L5's.
- **Output**: closed, edge-manifold, no pinch vertices, oriented outward, **no self-intersections from the vertex
  moves** (projection and `--sharp` go through a guard: a move is kept only if no incident face touches or crosses
  another face, no edge folds to a normal cos below -0.9 and the vertex stays 1e-3 cell from every vertex it shares
  no face with; otherwise it backs off to 1/2, 1/4, 1/8 of the move or stays; JSON `guard`, `*_backed_off`,
  `*_rejected`; the guard is single-threaded, about 10-15 us per vertex: 11.6 s at 1.5 M faces); one component per
  separate solid. Hidden
  inner shells and enclosed cavities vanish (also behind walls thinner than a cell). An open sheet alone encloses
  nothing (error); holes are closed where the other axes agree (an open hemisphere becomes a half ball).
- **Thin parts**: >= sqrt(2) = 1.42 cells thick keep every axis line's inside node and stay connected (no tear) at
  any orientation; thinner parts can vanish or break.
- **Accuracy** (projection on; tests `smooth_shapes_*`, `cube_*`): two-sided Hausdorff <= 0.25 cell on smooth
  surfaces (measured 0.03-0.05), <= 1 cell at sharp edges (measured 0.52-0.59: surface nets round them; `--sharp` puts
  the cube's back to 0.17), mean <= 0.05 cell.
- Deterministic (1 vs 16 threads byte-identical), position- and scale-invariant (the grid lives in `(p - lo) / cell`).
- JSON: `voxel` (the `VoxelReport`: cell, dims, crossings, leaky lines, cavity fills, surface cells, split cells,
  projection counts, sparse-structure bytes, seconds per stage), `lods` (`output`, `lod`: faces, closed_manifold,
  components, decimate stats) or `topology` (`--cell` alone), `seconds`, `peak_rss_mb`.
- **Not checked: self-intersections of the ladder LODs.** `lods[i].lod.closed_manifold: true` means closed and
  edge-manifold only; the QEM step (`decimate`, unchanged) can make faces cross, as plain `decimate` does (counted
  in docs/status/FYM-L4a.md, not fixed). The raw voxel surface (`--cell` alone) is free of them.
- Errors (exit 2, one line): none of `--faces`/`--cell`/`--budgets`; `--faces` with `--cell`/`--budgets` (the
  command's own check, not clap's usage block); a budget below 4; a cell needing more than 2048 nodes per axis or
  more than `max_faces` estimated faces; an input enclosing no volume; the output path equal to the input; the usual
  input/output path errors.

### `fymesher bench-score` [L2a]

The benchmark's metric command (docs/design/ROUTER_v02.md 5.3; the CSV of 5.1 takes its columns from `metrics`). One
call scores one candidate (an arm's output) against one item and prints one JSON row. Core API:

```rust
metrics::bench_score(reference: &TriMesh, candidate: &TriMesh, design: Option<&TriMesh>, &BenchParams) -> Result<BenchScore>
metrics::sample_surface_faces(&TriMesh, n, seed) -> Vec<(V3, u32 face)>     // area-uniform, hashed per (seed, i)
metrics::candidate_status(&TriMesh) -> CandidateStatus                       // ok | empty | non_finite | zero_area
metrics::{sil_frame, silhouette_mask, mask_iou, contour_chamfer, corner_normals, weighted_quantile, AreaCdf}
metrics::mean_vis_two_sided(&Direction, &Direction, &Coverage) -> f64       // the mean_vis combination (below)
BenchParams { samples: 200_000, seed: 1, vis: VisParams::default() /* 64 dirs */, vis_threshold: 0.05,
              sil_width: 512, sil_margin: 0.05, cage_rel: 0.02, smooth_split_deg: 60.0, wrong_sheet_deg: 60.0 }
```

- **Truth.** Without `--design` the reference is the truth (truth type `input`). With `--design <mesh>` (truth type
  `design`: the reference is the degraded input the arm was given, the design the clean mesh) every fidelity column is
  measured against the design and only the `dev_*` columns against the reference. `d` = the truth's bounding-box
  diagonal (vertices its faces use); **every distance column is divided by `d`**.
- **Weights `w`.** `face_visibility` of the TRUTH (default parameters), once per call. A truth sample has its face's
  score; a candidate sample has the score of the truth face closest to it. The candidate's own visibility is never a
  weight (it is only used for `hidden_tri_share` and `hidden_area_share`).
- **Samples.** `--samples N` area-uniform samples per surface and direction (stream = hash of (seed, i): any thread
  count draws the same points). The used vertices of a surface are added to the maxima (`haus_*`, `dev_*_max`) when
  there are at most 4 N of them (as `dist` does), so a zero-area spike still counts.

| column (`metrics.*`) | definition as implemented |
|---|---|
| `mean_vis` | per direction sum(w dist) / sum(w): a = truth -> candidate (weight sum W_a), b = candidate -> truth. Truth-side coverage of a truth sample (weight w > 0): c_a = min(1, w(g') / (0.5 w)), g' = the truth face closest to the sample's nearest candidate point (`COVERAGE_BAND` 0.5), K_a = sum(w c_a) / W_a, a_cov = sum(w c_a dist) / sum(w c_a); candidate-side coverage of a candidate sample (closest truth face g): c_b = min(1, w(g) / (0.5 w_bar_a)), w_bar_a = mean w over truth samples with w > 0, K_b = mean(c_b). With K = min(K_a, K_b): `mean_vis = a + K / 2 x (b - a_cov)`: the two-sided average on the share K that both directions see, the truth -> candidate distance alone where candidate surface lies nearer a hidden truth sheet. Full coverage (every w > 0 truth sample has c_a = 1 and every candidate sample has c_b = 1, so K = 1) gives literally (a + b) / 2; no visible candidate sample or K = 0: a; no visible truth sample: b; neither: null (`metrics::mean_vis_two_sided`) |
| `p99_vis` | per direction the w-weighted 99th percentile; the larger of the two |
| `haus_vis` | max dist over samples and vertices with w >= 0.05, both directions |
| `mean_all`, `p99_all`, `haus_all` | the same without weights (every sample counts 1) |
| `normal_dev_vis_deg`, `normal_dev_vis_p95_deg` | per candidate sample: angle between its face normal and the normal of the closest truth face (0..180: a flipped face is 180); w-weighted mean and 95th percentile (null when no candidate sample has a visible closest truth face). One-sided: it sees only candidate surface whose closest truth face is visible, so it says nothing about candidate surface next to a hidden sheet |
| `back_facing_vis_share` | per truth sample (the same `truth -> candidate` samples as `mean_vis`): w-weighted share of visible (`w > 0`) truth samples whose nearest candidate face normal is strictly more than 90 deg from the truth face normal (`dot(n_truth, n_cand) < 0`; null when no truth sample has `w > 0`). Complementary to `bake_wrong_share`: `bake_wrong_share` casts candidate-side cage rays (`0.02 d`, unweighted over all candidate faces, > 60 deg), so it misses in-place flipped faces (ray hits the same face from inside) and coarse > `0.02 d` folds while catching thin-sheet in-cage QEM fold-overs; `back_facing_vis_share` is visibility-weighted, cage-free, and catches in-place flips and poke-throughs |
| `sil_iou_mean`, `sil_iou_min` | 32 orthographic views (the first of each antipodal pair of the 64 visibility directions); per view a 512 x 512 coverage mask (pixel set when its centre lies in a face's projection, edges included) in a square frame = the truth bbox's projection + 5 % per side (the same frame for every arm; candidate parts outside it are not drawn); IoU of truth and candidate masks |
| `sil_contour_px_mean`, `sil_contour_px_max` | per view the symmetric chamfer distance (pixels) between the masks' boundary pixels (set pixels with an unset 4-neighbour or on the frame edge): mean of the two directed mean nearest distances (exact Euclidean distance transform); 0 when both masks are empty, the frame diagonal (724 px) when one is |
| `bake_miss_share` | per candidate sample: shading normal n = barycentric mix of the corner normals (area-weighted normals of the faces at the vertex within 60 deg of the face's own normal); ray from p + c n along -n, c = 0.02 d, first truth hit in [0, 2c]; no hit = miss |
| `bake_wrong_share` | hit, but the hit face normal is > 60 deg from the normal of the truth face closest to p (wrong sheet) |
| `bake_normal_err_deg` | mean of that angle over the other hits; `bake_calibrated` is always false (no Blender calibration yet: a proxy, not a baker) |
| `dev_out_p99`, `dev_out_max` | candidate -> reference, unweighted P99 / max (with `--design` from separate rays to the reference; without, the `candidate_to_truth` P99 / max) |
| `dev_in_p99`, `dev_in_max` | reference -> candidate over reference samples with w >= 0.05 (the reference's own visibility), P99 / max |
| `hidden_tri_share` | count share of candidate faces no view sees (`hidden_share` of the candidate, threshold 0) |
| `hidden_area_share` | area share of candidate faces no view sees (`hidden_share` of the candidate, threshold 0; blocks count-only bypasses with few large hidden faces); like `hidden_tri_share` the denominator skips degenerate faces (repeated vertex index or twice-area < 1e-14 in mesh units) |
| `sliver_area_share`, `sliver_tri_share` | area share and count share of candidate triangles whose smallest interior angle is `< 2` degrees (`SLIVER_ANGLE_DEG`); zero-area / degenerate triangles count as slivers with area 0 (entering `sliver_tri_share`, contributing 0 to `sliver_area_share`); unlike the hidden shares no face is skipped: `sliver_tri_share` is over all candidate faces and `sliver_area_share` over the whole candidate area; strict `<`, so exactly 2 degrees is not a sliver |
| `area_out` | candidate surface area divided by `d^2` (truth bounding-box diagonal squared; scale-invariant like the distances) |
| `area_ratio` | candidate surface area divided by truth surface area (`cand_area / truth_area`; output / input area when `--design` is absent; 1.0 on identical meshes; scale- and translation-invariant) |
| `component_coverage` | share of truth edge-connected components (same component partition as `topology_report` / `components_out`, skipping repeated-vertex faces), weighted by visible area (`sum_{f in c} area(f) * w(f)`), that are covered by candidate surface: a visible component counts as covered when at least 50 % of its visible sample weight (`w > 0`, from the `truth -> candidate` samples) lies within `cage_rel * d` (`0.02 d`) of the candidate (or, when a visible component receives 0 area samples, its largest visible-area face centroid lies within `0.02 d`). Completely hidden interior components (`w = 0`) carry weight 0 and do not reduce `component_coverage`; null when truth has no visible area |
| `manifold`, `watertight`, `components_out`, `pinch_vertices` | `topology_report` of the candidate: no non-manifold edge and no pinch vertex / `closed_manifold` / components; `pinch_vertices` = vertex copies `split_pinch_vertices` would add |
| `boundary_edges` | candidate's open-edge count (`topology_report().boundary_edges`, equal to `fymesher info`): edges with exactly one incident face; only faces with a repeated vertex index are ignored, so a zero-area collinear face counts with its edges |

**Why `mean_vis` has the coverage term (REV-FYM-L2ar M1, REV-FYM-L2as).** b weights a candidate sample by its closest
truth face, so candidate surface nearer a hidden truth sheet (a double shell's inner sheet) is invisible to b. Averaging
a with b over only the remaining visible-adjacent surface let a small accurate patch speak for the whole candidate: on
the 5.6 double shell (1.0 / 0.97) a sphere at r = 0.9785 with a cap on the outer shell (cap 0.25 .. 6 % of its area)
scored 0.52 .. 0.63 x an honest r = 1.02 sphere although it is 7.5 % farther from the visible shell on the rest, and one
visible triangle halved `mean_vis`. Taking K = min(K_a, K_b) bounds b's share from both sides, so neither a small cap
nor sub-area crests / micro-debris stealing nearest-point assignments can claim K = 1 while leaving most of the
candidate's area hidden-adjacent: those ratios stay > 1 (the worse sphere loses) and one visible triangle moves
`mean_vis` by about 0.1 % (0.105 % on the REV-FYM-L2as fixture). `p99_vis` and `haus_vis` take the larger of the two directions, so a new visible candidate sample
can only raise them (no cliff).

**Known limits.** `bench-score` assumes candidates produced by remeshing, not surfaces built to game it. Three reviews
(REV-FYM-L2a, REV-FYM-L2ar, REV-FYM-L2as) found crafted candidates — micro-debris at the shell midpoint, narrow crests
in front of deep hidden-adjacent troughs, folded self-occluded pockets, and rim holes on open surfaces — that the
distance columns alone do not rank correctly. Two-sided coverage `K = min(K_a, K_b)` closes the midpoint micro-debris
and small-cap cheats, but distance columns cannot catch every crafted shape on their own: for example, with
K = min(K_a, K_b) a single-component ribbed sphere with narrow crests at r = 0.98518 in front of 75 % deep troughs at
r = 0.9710 (REV-FYM-L2as `A03`) scores `mean_vis` = 0.939 x an honest r = 1.0165 sphere (0.784 x its outward mirror
twin; 0.919 x before the two-sided K) with `haus_vis` = 1.044 x and `sil_contour_px_max` -0.18 px while spiking
`normal_dev_vis_deg` to 73.4 deg, a folded polar pocket on a single shell (`A06b`) scores 0.949 x with
`normal_dev_vis_deg` 3.6 deg but `hidden_tri_share` 0.737 (honest 0), and 30 vertex-disjoint holes placed near
the silhouette rim of an open hemisphere (`A11b`) scored `mean_vis` = 0.223 x, `haus_vis` = 0.252 x, `sil_iou_min`
+0.033 and `sil_contour_px_max` -1.36 px (`normal_dev_vis_deg` 0.51 deg, `hidden_tri_share` 0) while matching
`watertight = false`. A win rule must therefore check `normal_dev_vis_deg`, `hidden_tri_share`, and the guard fields
emitted by `bench-score` (`normal_dev_vis_p95_deg`, `back_facing_vis_share`, `bake_wrong_share`, `hidden_area_share`,
`boundary_edges`, `sliver_area_share` / `sliver_tri_share`, `area_out`, `area_ratio`, and `component_coverage`), not
distances and silhouettes alone.

**What a win rule must also check (5.5).** `mean_vis` and the other distance columns are unsigned and blind to how a
surface is oriented, self-occluded, or whether it is closed:
- **Orientation:** an inside-out copy of the truth scores `mean_vis` = `haus_vis` = 0, IoU 1, contour 0 px, manifold
  and watertight (REV-FYM-L2ar C5); only `normal_dev_vis_deg` shows it (180). A win needs a finite
  `normal_dev_vis_deg` not above the comparator's by more than a few degrees, and because that column only sees
  visible-adjacent candidate surface (null when there is none), a null one is not a pass.
- **Self-occluded area stuffing:** packing extra hidden sheets near a small accurate patch dilutes the area-uniform `b`
  direction even on a single-shell truth (`K` = 1) while keeping `normal_dev_vis_deg` small if return folds sit next to
  a hidden truth sheet; check both `hidden_tri_share` and `hidden_area_share` against the comparator's (e.g. `<= comparator + 0.05`).
- **Holes:** 1 % of an OPEN surface removed in small vertex-disjoint holes moved only `sil_contour_px_max` (18.7 px
  against 1.6 px, or < 1 px for holes near the silhouette rim); every distance column and IoU beat the honest comparator
  (REV-FYM-L2ar C6d). Compare `watertight`, `components_out` and `boundary_edges` with the comparator's, not only the distances.

The CSV columns `excess_out_max`, `excess_in_max` and `guard` are filled by the harness (`scripts/bench/score.py`). This
command reports the same guard as a `deviation_guard` JSON object, only with `--unreg`; within the limits its `guard` is
`uncalibrated` on `generated-no-truth` without `--degrader-calibrated`, and it is `uncalibrated` on a guard row without
`--delta-inj` when that threshold is needed. Claims (`claimed_vis_area_share`, `false_claim_vis_area_share`) and
`pred_err` are not computed by either yet (empty cells in the CSV).

**Statuses.** The reference and `--design` must load like any input (missing file, unsupported extension, NaN/inf,
no faces, zero area: exit 2, one line). The candidate only has to exist, have a mesh extension and parse; then
`status` is `empty` (0 faces), `non_finite` (a NaN / inf coordinate or one beyond the f32 range), `zero_area` (every
face degenerate) or `ok`. A non-`ok` candidate is a row with exit 0 (typed `status`, after the inputs were validated): every numeric metric and the optional topology fields (`manifold`, `watertight`, `components_out`, `pinch_vertices`, `boundary_edges`) are `null`, and `views` is empty. The
boolean `bake_calibrated` is not a numeric metric: it stays `false` (it is never `null`).

**JSON** (`schema` = `fymesher.bench_score/1`; NaN prints as `null`):

```
{ "schema", "reference", "candidate", "design" (path | null), "status", "status_detail" ("" when ok), "truth",
  "d", "reference_faces", "design_faces" (| null), "tris_out", "candidate_vertices",
  "params": BenchParams (incl. "vis": the VisParams),
  "metrics": { the columns above },
  "truth_to_candidate", "candidate_to_truth": { "samples", "vertices", "weight_sum", "mean_vis", "p99_vis",
      "max_vis", "mean_all", "p99_all", "max_all", "p99_thr" (unweighted P99 over w >= 0.05) },
  "bake": { "rays", "miss", "wrong", "ok", "cage" (mesh units) },
  "views": [ { "dir", "iou", "contour_px", "reference_pixels", "candidate_pixels" } x 32 ],
  "load_seconds", "seconds", "peak_rss_mb" }
```

Everything but `load_seconds`, `seconds`, `peak_rss_mb` and the paths is deterministic: identical for 1 and 16
threads (tests `bench_score_is_identical_on_1_and_16_threads`, `identical_metrics_on_1_and_16_threads`). `--json` is
accepted for the form of ROUTER_v02 5.3; the output is JSON with or without it.

`peak_rss_mb` is a best-effort figure with no accuracy or platform guarantee. Where `/proc/self/status` exists and has
a `VmHWM` line, it is that value in kB divided by 1024 (e.g. 1024 kB gives 1.0). The code has no OS check. If the file
or line is absent or unparseable, the value is `0`, and a `0` cannot be told apart from a measured zero.

## 3. Guide file (`guides.json`, version 1) [M0 schema; consumption grows M0 -> M4]

Example: `examples/guides/barrel_v01.json`. Unknown keys are rejected (typos fail loudly). Coordinates are in mesh units
in the mesh's own frame. Polylines are projected onto the surface on load (M4).

```jsonc
{
  "version": 1,
  "meta": { "asset": "...", "model": "vlm id", "views": "render set id", "note": "..." },   // free-form provenance
  "strokes": [ { "id": "s1", "kind": "flow|feature|seam", "points": [[x,y,z], ...],          // >= 2 points
                 "closed": false, "weight": 1.0, "source": "human|vlm|auto" } ],
  "loops":   [ { "id": "l1", "points": [[x,y,z], ...],                                         // >= 3 points, closed
                 "keep": "exact|soft", "extra_loops": 0, "source": "human",
                 "keep_at_lod": 1, "priority": 0 } ],                                         // [M4 rework-2] both optional
  "density": [ { "id": "d1", "shape": "sphere", "center": [x,y,z], "radius": r,                // or "box": min, max
                 "scale": 0.5, "falloff": 0.05, "source": "vlm" } ],                           // scale = edge-length multiplier
  "symmetry": { "axis": "x|y|z", "offset": 0.0, "tolerance": 0.001 },
  "poles":   [ { "position": [x,y,z], "valence": 3, "source": "human" } ],                     // valence 3, 5, 6+ (never 4)
  "features": { "sharp_angle_deg": 35, "force": ["s1"] }                                       // override + forced strokes
}
```

What consumes what: `density` drives the sizing field and `features.sharp_angle_deg` sets the crease threshold **[M0]**;
`strokes[feature]` and `features.force` feed the feature graph **[M1]**; `strokes[flow]`, `loops` and `poles` are field
constraints **[M2-M4]**; `symmetry` **[M4]**; `strokes[seam]` **[M5]**.

**M4, the quad pipeline (route A; `fymesher quad --guides g.json`, `crates/fymesher-core/src/quad/guided.rs`):**
- `strokes[flow]`, `loops[keep=soft]`: cross-field directions (soft; a flow stroke with `weight` >= 10 is hard).
- `loops[keep=exact]` (+ `extra_loops`, offset along the surface by `guide.extra_loop_spacing_rel` x the LOD0 quad edge,
  alternating sides), `strokes[feature]`, `features.force`: hard field directions, crease snaps of the lattice, then
  **imprinted** (the nearest edge path of the extraction and of every LOD is moved onto the line) and **locked** through
  the LOD ring / diagonal collapses and the triangle pairing. On a feature stroke (or `features.force` line), a
  polyline point whose turning angle exceeds 45 degrees (plus a 1e-6 degree tolerance) receives a fixed mesh vertex
  when a usable free or already-placed vertex lies within one mean edge, so sharp corners are not cut; otherwise the
  stroke is imprinted without that corner vertex, falling back without corner placement if the constrained path search
  fails.
  An extra loop is skipped on a LOD whose mean edge exceeds
  1.5 x its spacing (reported `skipped_coarse`).
- **Exact loops at coarse LODs [M4 rework-2]:** `loops[].keep_at_lod` (optional) = the coarsest LOD index at which the
  loop stays exact; coarser LODs **release** it (and its extra loops): not locked, not imprinted, not required by the check
  (reported per LOD in `quad_report.json` `lods[k].guides.released`, and `released: true` in the check). Without it, the
  **lock-share rule** (`guide.lock_share_max`, default 0.25; 0 = off) releases loops on a LOD whose exact lines (not the
  mirror seams) would hold more than that share of the LOD's vertices (line length / the LOD's quad edge, against
  budget / 2 vertices), lowest `loops[].priority` first (default 0; extra loops before their parent, then the later line).
  A release stays for the coarser LODs. `guide-check --report quad_report.json --lod k` applies a run's releases.
- `poles`: prescribed field singularities; the check reports the nearest irregular vertex.
- `strokes[seam]`: each LOD's nearest edge path is written to `lod<k>_seams_v01.json` (vertex index pairs of the quads OBJ).
- `density`: route A's per-vertex lattice spacing (`Guides::sizing`).
- `symmetry` (`guide.symmetry_mode` "seam", default): the plane section of the working copy becomes an exact loop
  (`mirror_seam_<k>`); every LOD keeps its faces on the positive side and is mirrored + welded, so the output is
  mirror-identical by construction. The guides are symmetrised first (`guided::symmetrize`): a line crossing the plane is
  rebuilt from its positive half, a line within 10 % of its extent of the plane is put on it, a negative-side line gets its
  mirror image on the positive side (unless one is there already). **Convention: draw on one side and mirror** (the add-on
  and the shambler example do); an asymmetric left-side line is replaced by the right side's mirror image in the output.
  **Symmetry gate [M4 rework-2]:** the symmetry is applied only when the working copy's mirror Hausdorff (the surface
  against its own mirror image, `fymesher mirror-asym`) is at most `guide.symmetry_max_asym_rel` (default 0.01) x its
  bounding-box diagonal; otherwise the run prints a warning, skips the symmetry, remeshes the guides as given and reports
  it (`guides.symmetry_gate`; the check then ignores the symmetry). Set it to 1.0 to force the mirror. **Crossing
  vertices [M4 rework-2]:** where an exact line crosses a mirror seam, a vertex is put at the crossing (computed on the
  lines as the symmetric output and the check see them) before the seam is imprinted, and both lines' paths go through it
  (`guide.crossing_insert`, `guide.crossing_max_rel` x the mean edge).
- The gate check (`fymesher guide-check`, and `lod<k>_guides_check_v01.json` from `quad`): a `loops[keep=exact]` line
  exists when the output has an edge cycle whose vertices lie within `guide.check_tol_rel` (1e-3) x the bounding-box
  diagonal of the line and step forward along it (each edge < half the line, its midpoint within 0.25 x its length);
  stroke alignment = per sample along each flow stroke, the angle between its tangent and the nearest quad direction (mod
  90 degrees) of the nearest output face; mirror identity = every vertex's mirror image has a vertex within
  `symmetry.tolerance` and every mirrored face exists. With symmetry the lines are projected onto the symmetrised working
  copy (its positive half + mirror image).
- **Integer alignment [FYM-G1q, opt-in, default off]:** `guide.align_integer: true` pins, in the greedy route A, the
  integer step ACROSS every edge of an exact line's edge path on the working copy to 0 (the alignment constraint of
  Bommes, Zimmer, Kobbelt 2009) and keeps those edges out of the triangle pairing. Not used by `integer_solver: "flow"`.
  Measured (docs/research/GUIDES_INTO_QUADS_v01.md): it makes the parametrisation follow each line exactly, but it does
  NOT make landmark rings into edge loops of the output; the output with it off is byte-identical to before.

### `fymesher visibility` [V1]

A per-face visibility score and the mesh's **hidden share** (how much of the topology no camera ever sees). It reads any
mesh `info` reads (no topology requirement: non-manifold, open, double-shell and inside-out input are fine) and never
changes it. Implementation: `fymesher_core::visibility` (module docs are the reference).

**View directions D** (unit vectors from the mesh towards a camera at infinity): by default the full sphere, `--dirs`
directions as antipodal pairs (`dirs / 2` Fibonacci directions on a hemisphere plus their negations; `--dirs` must be
even), rotated as a whole by a rotation derived from `--seed`; `--cone AXIS,DEG` = `--dirs` Fibonacci directions within
DEG degrees of AXIS (`z,60` = cameras above, `-x,30`, or a vector `0,0.2,1,45`); `--views FILE` = an explicit list
(`[[x,y,z], ...]` or `{"views": [...]}`; `--dirs` is ignored). At most 4096 directions (`--dirs` and the list length;
64 x the default work); more is an error naming the cap.

**Score.** For face f (unit normal n from its winding, centroid c) and a view v: v is on f's *outer* side when
dot(v, n) > 0, on its *inner* side when dot(v, n) < 0 (dot = 0: neither). f is *seen from v* when the ray from
c + s * eps * n (s = +1 outer, -1 inner) along v hits nothing of the mesh: f is the first thing that camera sees.
**eps** defaults to 1e-4 x the bounding-box diagonal of the faces' vertices, so the result does not depend on the mesh's
units (`--eps E` sets an absolute offset in mesh units instead); the JSON `params` report the `eps` used and
`eps_relative`. A gap between two surfaces thinner than about eps is jumped by the ray origin: set `--eps` below the
thinnest gap that matters (the default is 0.17 mm on a 1.7 m prop). **Position and scale:** the ray test runs on the
mesh recentred on its bounding-box centre (in f64), so a mesh at +1e6 scores like the same mesh at the origin, and with
the relative eps a x0.001 or x1000 copy scores the same (tests `translation_invariant_double_shell_and_pit`,
`scale_invariant_default_eps_is_relative`). **Cracks:** an f32 ray test is not watertight, so rays could leak through
the edge between two triangles of a closed surface (15,191 of 145,926 rays aimed at the edges and vertices of a closed
f32 icosphere leak with the plain test). Near the edges the hit is decided in f64 with every triangle grown by
1e-9 x the diagonal perpendicular to each edge: a ray is falsely blocked only when it crosses a triangle's plane
within that length of its edges (within 1e-9 x diagonal / sin(alpha / 2) near a corner of angle alpha), whatever the
triangle's size (V1 used a barycentric 1e-5, a band of 1e-5 x the triangle's height: 10 mm beside a triangle 1000 units
tall). Derivation in the module docs of `fymesher_core::visibility`. With H = the most views one side of a face can face
(`dirs / 2` for the sphere; the cone views on the axis side, = `dirs` for DEG <= 90; the number of listed views for
`--views`):

- `outer = min(1, seen outer views / H)`, `inner = min(1, seen inner views / H)`,
- `score = min(1, (seen outer + seen inner) / H)` = the share of the views a fully exposed one-sided face gets.

With `--views`, H is the number of listed views (the score is the fraction of the listed cameras that see the face), so
a list of cameras all around (antipodal pairs) caps a convex face at 0.5, where the default sphere gives 1.0.

So every face of a convex closed mesh scores 1 (outer 1, inner 0) on the full sphere; a face inside a closed shell scores
0; an open sheet scores 1 from both sides. Degenerate faces (zero area or a repeated vertex) score 0 and are not counted.
`--ground-z Z`: faces whose three vertices all lie within 0.01 mesh units of z = Z score 0 (counted as never seen; the
ground does not block other rays). Deterministic: one global direction set, no random state, faces processed in Morton
order and scattered back (1 vs 16 threads byte-identical, a face's score follows it under any face permutation).

**Hidden share** (`hidden_share` in the JSON), over the counted faces (all minus degenerate): for each rule
`score == 0` (never seen), `score < 0.05`, `score < 0.25`: faces, area, `count_share` = faces / counted faces,
`area_share` = area / total area; `inner_only` = faces with inner > 0 and outer == 0 (seen only from behind: an inside-out
or inner skin); `mean_score` (area-weighted); `components` = edge-connected components of the counted faces after the
`--weld` (default 0: exact duplicate vertices, so a seam-split or soup export gives the same components as the indexed
mesh; faces are never dropped or reordered), `components_fully_hidden` (every face never seen) and their area, and
`component_rows` for the 20 largest components (per rule hidden faces / area, inner-only area, mean score).

**Outputs** (each must differ from the input and from each other, also through symlinks, `./` `../` spellings and
hard links (device + inode on unix); errors name the path): `--scores FILE` = JSON
`{"format": "fymesher-visibility-scores/1", "input", "input_fnv1a64" (FNV-1a 64 of the input file bytes), "faces",
"face_order": "input", "directions", "views_per_side_max", "params", "weld", "score": [f32 per face]}`; `--glb FILE.glb`
= the analysed mesh with COLOR_0 (VEC3 float, linear: red (1,0,0) = 0 to green (0,1,0) = 1) and the custom float vertex
attribute `_VISIBILITY` (the mean score of the vertex's non-degenerate faces); `-o FILE` = the analysed (welded) mesh,
faces in score order. stdout: one JSON object with `faces`, `vertices`, `params`, `directions`, `views_per_side_max`,
`hidden_share`, the output paths, `input_fnv1a64` (with `--scores`), `seconds` {load, weld, visibility, report, write,
total} and `peak_rss_mb`. Python: `fymesher.face_visibility(v, f, params_json=None, weld=0.0)` (section 4).

Memory: the mesh, its BVH (as `clean` builds it) and 38 bytes per face of working memory; measured peak 380 MB on
2,621,440 triangles vs 541 MB for `clean` on the same mesh (`docs/perf/visibility_devbox_20261205.csv`).

Worked example (a unit cube [0,1]^3 with a cube [0.25,0.75]^3 inside it, 24 faces, `cic.obj`):

```
fymesher visibility cic.obj --scores s.json --glb vis.glb
```

prints (abridged) `"directions": 64, "views_per_side_max": 32` and

```json
"hidden_share": {"faces": 24, "total_area": 7.5, "mean_score": 0.8,
  "hidden": [{"rule": "score == 0", "faces": 12, "area": 1.5, "count_share": 0.5, "area_share": 0.2}, ...],
  "inner_only": {"faces": 0, ...}, "components": 2, "components_fully_hidden": 1, "fully_hidden_area": 1.5, ...}
```

and `s.json` holds `"score": [1.0 x 12, 0.0 x 12]`: half of the faces, a fifth of the area, is never seen (the CLI test
`visibility_cube_in_cube_hidden_share` pins these numbers). `--cone z,60` on the outer cube alone gives top 1.0,
bottom 0.0 and the sides about 0.5 (seen from the half of the cone in front of them).

Overlapping density regions (`Guides::sizing`, order-independent): each covering region gives `v = 1 + (scale - 1) * w`
(`w` = 1 inside, linear to 0 across `falloff`). **Refinement wins**: if any covering region has `v < 1` the multiplier is
the smallest such `v`; otherwise the largest `v > 1`; 1.0 where no region covers the point. The order of regions in the
file never changes the result (test `overlapping_density_is_order_independent`).

## 4. Python bindings: `fymesher` (PyO3 + maturin, abi3 >= 3.10) [M0]

```python
import fymesher
v2, f2, stats_json = fymesher.remesh_isotropic(v, f, target_edge, iterations=10, feature_angle_deg=35.0, guides_json=None, weld=0.0)
fymesher.topology_report(v, f, weld=0.0) -> str (json)
fymesher.feature_edges(v, f, angle_deg=35.0) -> np.ndarray (E, 2) int64
fymesher.quality(v, f) -> str (json)
# v: (N,3) float64, f: (M,3) int64. Releases the GIL during remeshing (py.detach).
# fymesher.feature_edges_voting / cross_field: see the table below. Not exported (planned only): remesh_quad, load.
score, outer, inner, report_json = fymesher.face_visibility(v, f, params_json=None, weld=0.0)   # [V1] (F,) float32 each;
#   params_json = VisParams JSON, e.g. '{"dirs": 64, "views": {"kind": "cone", "axis": [0,0,1], "half_angle_deg": 60}}';
#   report_json = {"directions", "views_per_side_max", "params" (eps used, eps_relative), "hidden_share"}; weld < 0 = no
#   weld; row i = face i. ValueError (the core's message) for non-finite vertices, bad or unknown params keys, NaN weld
```

Documented | exported (checked against `crates/fymesher-py/src/lib.rs`, the `#[pymodule]` list, 2026-12-12; the module also
exports `__version__`):

| function | signature | documented here | exported |
|---|---|---|---|
| `remesh_isotropic` | `(vertices, faces, target_edge, iterations=10, feature_angle_deg=35.0, guides_json=None, weld=0.0)` | yes | yes |
| `topology_report` | `(vertices, faces, weld=0.0)` -> json str | yes | yes |
| `feature_edges` | `(vertices, faces, angle_deg=35.0)` -> (E,2) int64 | yes | yes |
| `feature_edges_voting` | `(vertices, faces, params_json=None)` | yes (the "Python (PyO3, M2)" paragraph above) | yes |
| `cross_field` | `(vertices, faces, feature_edges, params_json=None, guides_json=None)` | yes (the "Python (PyO3, M2)" paragraph above) | yes |
| `quality` | `(vertices, faces)` -> json str | yes | yes |
| `face_visibility` | `(vertices, faces, params_json=None, weld=0.0)` | yes | yes |

Build: `maturin develop --release -m crates/fymesher-py/Cargo.toml` inside the venv (see `docs/status/M0.md`). Blender
needs a wheel built for **Blender's** Python. One abi3 wheel covers 3.10+, so it can be placed in the add-on's
`wheels/` folder for the Blender extension format (M4).

## 5. JAX side: `python/jax_fields` [M0]

```python
from jax_fields import mesh_frames, smoothness_energy, total_energy, optimize_crossfield, crossfield_directions, feature_constraints
fr = mesh_frames(v, f)                          # per-face frames, interior-edge transport angles
z, fr, e = optimize_crossfield(v, f, feature_edges, steps=2000, lr=0.05)   # z: (F,2) re/im of the 4-RoSy representative
d = crossfield_directions(z, fr)                # (F,3) world-space representative directions
jax.grad(lambda z: total_energy(z, fr, cf, ct))  # every energy is differentiable
```

Energies [M0]: Knöppel/Ray face-based smoothness `Σ |z_f e^{-4i t_f} - z_g e^{-4i t_g}|²`, feature alignment
`Σ |z_f - c_f|²`, unit penalty. [M2]: curvature alignment, stroke alignment, pole (singularity) prescription, density.
[M2+] the same energies' quadratic parts as `faer` sparse systems in Rust, cross-checked against JAX on the test meshes.

### §exchange: how Rust and JAX trade arrays

- **M0:** numpy is the interchange. Rust returns `PyArray2<f64>` / `PyArray2<i64>` (one copy). JAX reads numpy
  (`jnp.asarray`, one host copy); fields come back as numpy `(F,2) float64`. Index dtype is int64 on the Python side and u32 in
  Rust (validated on entry).
- **M2:** zero-copy into Rust via `PyReadonlyArray` views (no `to_vec`), and JAX -> Rust via DLPack (`jax.dlpack`) when
  arrays live on CPU. On GPU, fields come back to host once per solve.
- **Files:** `field.npz` (keys `z`, `faces`, `vertices`, `frames_e1`) for CLI <-> notebook round trips [M2].

## 6. MCP server: `mcp/fymesher_mcp` (MCP Python SDK 2.x, `MCPServer`) [M0 skeleton]

Run: `PYTHONPATH=mcp python -m fymesher_mcp.server` (stdio). All tools return JSON. Mesh-heavy work runs in the `fymesher` CLI subprocess,
so the agent's server never holds a 31 M-triangle mesh.

| tool | args | returns | status |
|---|---|---|---|
| `remesh` | input_path, output_path, target_faces?, target_edge?, guides_path?, feature_angle=35, mode="tri", weld=0 | CLI remesh JSON (stats, quality, distance) | **M0** |
| `quad` | input_path, out_dir, budgets (list of triangle budgets), mode="quad-dominant" (`quad`\|`quad-dominant`), integer_solver="greedy" (`greedy`\|`flow`), guides_path? | CLI quad JSON (`out`, `mode`, `lods`, ...); writes `lod<k>_*` and `quad_report.json` into `out_dir`; a LOD without faces is refused (exit 2, FYM-FIX302); the greedy solver pre-subdivides very coarse inputs (longest edge over 5.1 quad spacings) | **G11** |
| `info` | input_path, weld=0 | topology + quality | **M0** |
| `score` | reference_path, candidate_path, weld=0 | distance + quality | **M0** (M6 adds game metrics) |
| `validate_guides` | guides_path | counts or error | **M0** |
| `visibility` | input_path, dirs=64, cone?, ground_z?, weld=0, scores_path?, glb_path? | CLI visibility JSON (hidden_share, directions, params) | **V1** (MCP: T16u) |
| `render_views` | input_path, out_dir, views=6 | image paths + face-id/depth buffers | stub -> M5 |
| `propose_guides` | input_path, views_dir, model="local", brief="" | guides.json path (source vlm) | stub -> M5 (no service call in M0) |

## 7. Blender add-on: `blender_addon/fymesher_blender` [M0 skeleton]

- Operators: `fymesher.remesh` (target faces, feature angle; in-process via the `fymesher` module when Blender's Python can
  import it, else via the CLI with OBJ temp files) **[M0 code, not yet run inside Blender]**; `fymesher.strokes_to_guides`
  (annotation layers named `flow` / `feature` / `seam` -> guide strokes stored on the object as a JSON custom property)
  **[M0 code, not run in Blender; the annotation API differs per Blender version, verified in M4]**.
- Pure helpers `guides_io.py` (strokes -> guides, painted vertex-group weights -> density spheres) **[M0, tested by pytest]**.
- Panel: sidebar tab "fymesher" **[M0 code]**.
- M4: stroke tool (draw on the surface with snapping), loop tool (pick an edge ring on the HIGH or draw closed), pole
  empties, density paint mode (vertex group), symmetry toggle, a "guides from VLM" import with accept/reject per stroke, and
  a live preview at low budget (a background thread calling the core).
- M5: "Propose guides" button = `render_views` + `propose_guides` through the same Python functions the MCP server uses.
- game rule for automated runs: Blender only through the project’s job runner, never a snap launcher. M0 did not run
  Blender.

### FYM-B3 additions (2026-12-14): UV unwrap, consolidate, clean fill / keep_closed, function search, watertight record

User page: `docs/blender/ADDON_v03.md`. Pure command lines and parsing: `blender_addon/fymesher_blender/commands.py`
(no bpy); operators and the panel `FYM_PT_tools`: `cli_ops.py`.

| operator | CLI call | attributes |
|---|---|---|
| `fymesher.uv_unwrap` (`uv_set` 0/1, `texture_size`, `margin_px`, `allow_open`) | `fymesher uv in.glb -o out.glb --set S --texture-size N --margin-px M [--allow-open]` | GLB in / out: UV maps, materials, active colour, skin |
| `fymesher.consolidate` (`variant` SURFACE / QUAD, `budget`, `allow_open`) | `fymesher run recipes/gallery/generated_consolidate.json in.glb -o DIR --attributes`; QUAD: `generated_consolidate_quad.json ... --set budget.tris=N` (no `--attributes`: quad steps carry none) | SURFACE: as above; QUAD: geometry |
| `fymesher.clean` (`fill` minimal / refine / fair, `keep_closed`, `allow_open`) | `fymesher run <tmp recipe: raw load, clean.t210 {fill, keep_closed}, save out.glb> in.glb -o DIR --attributes` | as above |
| `fymesher.function_search` (`levels`, `split_parts`, `timeout_s`) | `<python> scripts/structure/run.py --in in.obj --out DIR --levels L --timeout T [--split parts] --fymesher CLI` | geometry (OBJ) |

- Every result object: `fymesher_watertight` (the `watertight_check` JSON) and `fymesher_watertight_summary`
  (`closed in -> closed out`, `closed in -> OPEN out (N boundary edges)[, allowed (--allow-open)]`); function search
  levels use `program.json`'s `levels[].watertight`. Exit 3: `commands.WatertightError`, the operator reports
  `fymesher: watertight rule broken: <summary>; the result was not imported (tick 'Allow open' ...)` and imports
  nothing. `allow_open` also on `fymesher.remesh` (CLI path; the in-process path reports `not checked`),
  `fymesher.preview` and `fymesher.decimate_with_weights`.
- Function search availability (`commands.function_search_status`): a checkout with `scripts/structure/run.py`
  (`$FYMESHER_REPO`, else the add-on's own checkout) and a Python that imports numpy + scipy (`$FYMESHER_PYTHON`, else
  `<checkout>/.venv/bin/python`, else `python3`); else `poll()` is False with the reason (`poll_message_set`).
- Recipe lookup: `recipes/gallery` of the same checkout; a missing file is an error naming it.

### FYM-B4 additions (2026-12-14): the Mesh panel, add-on preferences, Live re-run with cancel

User page: `docs/blender/N_PANEL_v04.md`. Pure parts (no bpy, tested by the repo-root pytest): command lines and result
lines `blender_addon/fymesher_blender/meshing.py`; the async job and the debounce / cancel scheduler `live.py`. Blender
side: `mesh_panel.py` (panel `FYM_PT_mesh`, `bl_order = 0`; the older panels `FYM_PT_main`, `FYM_PT_attributes`,
`FYM_PT_tools` follow, collapsed by default).

| box (key) | properties (`Object.fymesher_mesh`) | CLI call (input written by the add-on) | result |
|---|---|---|---|
| LOD chain (`lod`) | `lod_levels` '50,25,10,4', `lod_route` auto / keep-uv / bake / best | `<python> scripts/lod/make_lods.py --in in.glb --out DIR --lods L --route R --fymesher CLI --force` | `<name>_LOD<n>` (LOD0 = the input copy) in collection `<name>_LODs`, glTF attributes |
| Quad remesh (`quad`) | `quad_faces` (quads), `quad_solver` greedy / flow / quadriflow, `quad_mode`, `quad_guides` | greedy / flow: `fymesher quad in.obj -o DIR --budgets 2F --mode M [--params {"integer_solver":"flow"}] [--guides g.json]`; quadriflow: `fymesher run recipes/gallery/quad_quadriflow.json in.obj -o DIR --set budget.tris=2F` | `<name>_quad_<N>f` (OBJ quads) |
| Voxel remesh (`voxel`) | `voxel_faces` | `fymesher voxel in.obj -o out.obj --faces N` | `<name>_voxel_<N>f` |
| Decimate (`decimate`) | `dec_use_ratio` + `dec_ratio` (of the triangles) / `dec_target`, `dec_keep_uvs`, `dec_protect` (when `fym_protect` exists) | keep UVs: `fymesher run <tmp recipe: make_lods.py's keep-UV recipe at N> in.glb -o DIR --attributes`; else `fymesher decimate in.obj -o out.obj --target-faces N [--weights w.json]` | `<name>_dec_<N>f` |
| Clean / fill (`clean`), UV unwrap (`uv`), Consolidate (`consolidate`), Function search (`fsearch`) | as the FYM-B3 operators (`clean_fill` default fair, `clean_keep_closed` default on; `uv_set`, `uv_texture_size`, `uv_margin`; `cons_variant`, `cons_budget`; `fs_levels`, `fs_split`) | the FYM-B3 command lines above | `<name>_clean_<N>f`, `<name>_uv_<N>f`, `<name>_consolidated_<N>f`, `<name>_fs_<level>_<N>f` |
| Auto (`router`) | `router_purpose` static_prop / low_poly, `router_budget` (triangles), `router_quads` | `<python> scripts/router/route.py --in in.obj --budget N --out DIR --purpose P [--want quads] --fymesher CLI` | `<name>_auto_<N>f`, `fymesher_router_winner` = the winning arm |

- Every run is an asynchronous job (`live.Job`: own process group, stdout / stderr to files, `timeout_s`, optional
  RLIMIT_AS cap on direct CLI calls), polled by a `bpy.app.timers` timer every 0.1 s. `fymesher.mesh_run(box, wait)`
  starts one (`wait=True` blocks: scripts / background mode); `fymesher.mesh_cancel(key)` kills the process group and
  removes the job's temp directory. `mesh_panel.pump()` drives the scheduler without an event loop.
- Live (`live_<box>`): a property change of that box re-runs it 0.6 s after the last change (`live.DEBOUNCE_S`); a change
  while it runs kills the run first; the new result REPLACES the box's previous Live result (deleted; the new object
  takes its transform). Above the preference `live_max_faces` (default 200,000) Live switches itself off with a message.
- Result objects carry `fymesher_source`, `fymesher_box`, `fymesher_live_key`, `fymesher_result_line` (e.g.
  `189 faces, 99 % quads, WATERTIGHT, 1.8 s`; `OPEN n` = boundary + non-manifold edges counted with vertices at the same
  position merged; `(budget N not reached)` when the CLI report says so), `fymesher_cmd`, and the CLI's
  `fymesher_watertight` record when there is one. Exit 3: the FYM-B3 error, nothing imported, unless `allow_open`.
- Preferences (`FymAddonPreferences`): `cli_path`, `repo_path`, `python_path`, `quadriflow_path` are written to
  `FYMESHER_BIN`, `FYMESHER_REPO`, `FYMESHER_PYTHON`, `FYMESHER_QUADRIFLOW` when set (empty: the environment as
  before); `timeout_s` (900), `mem_cap_gb` (16; not applied to the LOD chain, router and function search, which set
  their own `prlimit`), `live_max_faces`. `fymesher.check_setup` runs `fymesher --version` + `modules --json` and
  lists QuadriFlow (module + executable + recipe), function search, LOD chain and router availability.
- Helpers: `fymesher.side_by_side` (results along +X by bounding width), `Scene.fymesher_wire` (wire on results),
  `fymesher.select_source`.

## M2 rework-1 additions (2026-12-02)

- `fymesher decimate <in> -o <out> --target-faces N --work '<WorkParams JSON>'`: the S1b working copy
  (`decimate::working_copy`): QEM with `creases` = `chains` (default) | `dihedral` | `none`, `min_edge_rel` (0.5),
  `min_angle_deg` (1), sliver flips, then `fair::fair_defects` (`fair_params`: `fold_deg` 150, `cone_deg` 40 here,
  `rounds`, `ring0`, `ring_max`, `iters`, `lambda`, `monotone`, `refill_max`, `fold_weight`, `sliver_deg`,
  `sliver_area_rel`, `corner_turn_deg`); `fair_input` (off, slow). `--crease-weight` for plain QEM.
- `fymesher field ... --thin-bands N` (default 8; 0 = off), `--thin-min-edges M` (3), `--parallel-nms R` (0 = off).
  `field_report.json` gains `align_chord_single`, `align_chord_multi`, `feature_edges_before_thinning`,
  `thin_bands_removed`, `parallel_dropped`.
- `FieldParams` soft weights are now `A_f / total area` (were `/ mean area`); `w_cluster` is scaled by anisotropy.

## M2 rework-2 additions (2026-12-02)

- `WorkParams` (new fields, defaults in brackets): `thin_chains` (8; rounds of `features::thin_bands` before the
  cluster split when picking QEM creases, 0 = rework-1), `fold_flips` (true; `fair::flip_folds` + `fair::remove_valence3_defects`
  before and after the fairing), `zone_rings` (1; -1 = short-edge priority everywhere), `zone_fold_deg` (150),
  `zone_cone_deg` (25), `max_shift_rel` (0.2 x the target edge -> `FairParams::max_shift`), `confetti_faces` (4);
  changed defaults: `target_faces` 16,000, `crease_weight` 0.5, `fair_params.cap_ring_max` 2.
- `WorkStats`: `zone_vertices`, `fold_flips`, `valence3_removed`, `confetti_faces_dropped`, `f32_zero_area_faces`.
- `FairParams`: `max_shift` (0 = off), `cap_ring_max` (0 = `ring_max`), `cap_protect_chains` (false); `FairStats`:
  `refill_refused_shift`, `refill_refused_chain`, `clamped_steps`, `max_vertex_shift`, `seconds_smooth`.
- `decimate::clean_chains_thin`, `decimate::crevice_zone`, `DecimateParams::min_edge_zone`.
- `fair::drop_confetti`, `fair::f32_area`, `fair::flip_folds`, `fair::remove_valence3_defects`, `fair::point_tri_dist`.
- `field::Frames::{degenerate, skipped_degenerate}`, `field::DEGENERATE_AREA_REL` (1e-12), `field::MASS_FLOOR` (1e-6),
  `FieldReport::degenerate_faces`; JAX `field_m2.Geo.degenerate`, same constants.
- `features::thin_bands` also drops closed 3-edge loops.


## M3 additions (2026-12-02): quads (route A)

Rust (`fymesher_core::quad`):
```
quad::quad_remesh(&high, &budgets, &QuadParams, &dyn QuadBackend) -> (Vec<PolyMesh>, QuadReport)      [M3]
quad::quad_remesh_work(&high, Option<TriMesh> work, &budgets, &QuadParams, &dyn QuadBackend)
    -> (Vec<PolyMesh>, QuadReport, TriMesh work)                                                       [M3]
quad::make_work(&high, budget0, &QuadParams) -> (work, predecimate faces, WorkStats)                    [M3]
trait quad::QuadBackend { name(); extract(work, work_bvh, face_dirs, snaps, scale, params)
    -> (PolyMesh, per-vertex snap flags, BackendReport) }     route A = quad::RouteA; a route-B crate plugs in here
quad::posfield::{vertex_normals, vertex_orientation, orientation_smooth, position_field, compat_index, middle_point}
quad::offsets::{build(work, &PosField, clamp), repair(&mut Offsets, max_pops, rounds)}  (QuadriFlow-style flow)
quad::extract::extract(work, bvh, &PosField, &Offsets, snaps, &ExtractParams) -> (PolyMesh, flags, ExtractStats)
quad::cleanup::{cleanup, pair_by_walk, untangle_against, repair_nonmanifold, collapse_short_edges, separate_coincident}
quad::refit::{sample_surface, refit(&mut PolyMesh, samples, &RefitParams)}  (Hoppe 1993, sparse CG)
quad::lod::{rings, reduce(&PolyMesh, budget, ref_bvh, ref_mesh)}  (ring collapse; QEM fallback flagged)
quad::poly::{PolyMesh (tris + quads), PolyCheck, defects, is_valid}
metrics::dense_distance(&reference, &candidate, samples) -> DenseDistance (Hausdorff, mean, p99 both ways)
```
`QuadParams` (JSON, partial OK; defaults in `quad/mod.rs`): `mode` (`quad` | `quad-dominant`), `predecimate` 200000,
`work_faces_min` 16000, `work_faces_per_budget` 8, `work` (M2 `WorkParams`), `work_mode` (`s1b` | `qem` | `as_is`; any other value is refused),
`feature_angle` 35, `thin_rounds` 8, `feature_min_extent_rel` 1.0, `parallel_snap_rel` 0.75, `field` (M2
`FieldParams`), `pos` {`iters_coarse` 40, `iters_fine` 400, `coarsest` 64, `snap_features`, `orient_smooth` 10},
`clamp_offsets`, `flow_max_pops`, `flow_rounds`, `extract` {`collapse_passes`, `flip_fix_rounds`, `untangle_iters`,
`pair_min_quality`, `pair_fold_deg`}, `overshoot` 0.15, `scale_ladder` [1.04 .. 0.8], `ladder_window` 1.35,
`walk_len_dominant` 8, `relax_iters` 3, `untangle_high_iters` 10, `weld_guard` (mesh units, `>= 0`; default when not given: `3e-5 * high_diag`, the input's bounding-box diagonal, shown as `null` in `quad_report.json`; a given value is taken as given; `0` disables `separate_coincident`, while `collapse_short_edges` still floors at `1e-5 * high_diag`), `refit` {`samples` 300000,
`rounds` 6, `spring` 0.02, ...}, `refit_enabled`.

CLI:
```
fymesher quad <cleaned HIGH.glb> -o <dir> --budgets 508,380,124 [--mode quad|quad-dominant] [--params JSON]
              [--work <work_v01.glb from an earlier run>]
    -> <dir>/lod<k>_v01.glb (triangulated; quads split along the flatter diagonal, never duplicating an edge),
       <dir>/lod<k>_quads_v01.obj (the quads), <dir>/work_v01.glb, <dir>/quad_report.json
fymesher remesh <in> -o <out> --target-faces N --mode quad|quad-dominant      (same chain, one LOD; -o is used verbatim as the output directory, files <out>/lod0_*)
fymesher dist <reference> <candidate> [--samples 200000] [--cand-bench-frame <game bakeref_v01.json>]
```
Budgets count triangles (the project’s rule): a quad is 2. `FYM_DEBUG_DIR=<dir>` dumps the position field, offsets, snaps and
the raw extraction.

## M3 rework-1 additions (2026-12-02, V-FYMESHER-M3 MUSTs M1-M5)

Rust:
```
close::close_handles(&TriMesh, &CloseParams) -> (TriMesh, CloseStats)       S1c: voxel morphological closing [M3r1]
close::close_handles_for(&TriMesh, &CloseParams, min_budget: Option<usize>)  budget-aware trigger           [M3r1]
close::topology_numbers(&TriMesh) -> (euler, components, boundary_edges)                                   [M3r1]
quad::make_work_for(&high, budget0, min_budget, &QuadParams) -> (work, pre faces, WorkStats, CloseStats, Option<closed>)
quad::make_work(..) as before plus (CloseStats, Option<closed>) at the end (closing with the chi trigger only)
quad::closed_refit_samples(&high, &closed, near, &RefitParams) -> (samples, kept, added)
quad::ridge_loops(&work, &FeatureSet, angle, hops, min_edges, rounds, min_extent) -> (loops, edges)
quad::posfield::{position_field_adaptive(.., s, rel: Option<&[f64]>, ..), compat_index2 (one spacing per vertex)}
quad::posfield::PosField { rel, s_at(i) }      (rel empty = uniform)
quad::sizing::density(&work, &bvh, snaps, s0, &SizingParams) -> (per-vertex density, SizingStats)
quad::caps::layout_caps(&mut PolyMesh, &mut flags, &bvh, &CapParams) -> CapStats
quad::lod::diagonal_collapse(&PolyMesh, budget, ref_bvh, ref_mesh) -> (PolyMesh, collapses)
quad::cleanup::{pair_by_walk_guarded(&mut PolyMesh, max_len, Option<WalkGuard>), split_double_diagonal_quads}
quad::refit::{refit_creases(&mut PolyMesh, samples, crease samples, &RefitParams), crease_samples, crease_edges}
```
`QuadBackend` is unchanged (same trait, same signature). New: `QuadParams.sizing_rel` (serde-skipped, set by
`quad_remesh_work` before the backend runs: the relative lattice spacing per working-copy vertex; a backend with its own
sizing may ignore it).

New `QuadParams` fields (defaults): `close` {`mode` auto | off | always, `cell_rel` 0.006, `max_cells_axis` 320,
`min_close` 1, `max_close` 3, `chi_trigger` 6, `tris_per_handle` 40, `taubin_iters` 6, `project_cells` 1.5,
`project_normal_min` 0.3, `project_rounds` 3}, `walk_guards` [{0.25, 35 deg}, {0.1, 50 deg}] (empty = one unguarded
walk, M3), `chain_skips_fallback` true, `lod_doublets` true, `caps` {`enabled` true, `crease_deg` 35, `planar_deg` 12,
`min_loop` 8, `round_tol` 0.35, `inner_rel` 0.6, `min_faces` 6, `regularise_loop` true, `max_loop_corners` 2}, `ridge_angle` 15,
`ridge_min_extent_rel` 3, `sizing` {`enabled` false, `min_density` 0.5, `max_density` 2, `flat_density` 0.75,
`curv_angle_deg` 25, `feature_density` 1.4, `thin_rel` 2, `spread_grad` 1.5, `smooth_iters` 2, `normal_smooth` 2}.
Changed defaults: `pos` {`iters_fine` 400 -> 40, `coarsest` 64 -> 1, new `snap_all_levels` true}; `refit` new
{`max_move_rel` 0.5, `crease_deg` 35, `crease_weight` 0 (off: measured harmful, STATUS §M3R1), `crease_max_dist_rel`
0.75}. Debug env: `FYM_DEBUG_WALK`, `FYM_DEBUG_CAPS`.

### FYM-QF3 additions (2026-12-10): pure-Rust QuadriFlow-style downstream stages (`integer_solver: "flow"`)

Default-off downstream solver on `quad.route_a` (`QuadParams.integer_solver`: `"greedy"` (default, byte-identical legacy
path) | `"flow"`), keeping our `field.cross` orientation field and Hoppe `refit::refit_creases`. Implemented cleanly from
Huang et al. SGP 2018 (§§3.2–3.6) and Knupp 2001:
```
quad::maxflow::MaxFlow                                                        iterative-DFS Dinic max-flow fallback
quad::flow::{FlowParams, FlowStats, FlowMesh, pre_subdivide_long_edges,       Stage A: balanced SSP min-cost flow +
             balance_equations, solve_integer_flow, split_long_lattice_edges}      multi-res Dinic fallback + Fig. 6 split
quad::flip::{FlipStats, eliminate_flips}                                      Stage B: Eq. 4 discrete flip removal
quad::pos_solve::{PosSolveStats, solve_positions_static_offsets,                    Stage C: cluster-reduced & dynamic Eq. 9
                  solve_positions_on_quads, quad_scaled_jacobian,           sparse Cholesky (faer) + Knupp SJ
                  untangle_negative_sj}                                       surface-constrained untangler
quad::flow_extract::{FlowExtractStats, extract_pure_quads,                    Stage D: pinch-fan splitting, diagonal
                     split_pinch_fans, clean_valence}                           pairing, DP hole fill, pinch-split neck
                                                                                bridge, valence cleanup
quad::poly::{PolyMesh::n_components, face_components}                         vertex-connected component count over faces
```
`QuadParams.flow` (`FlowParams` defaults): `seed` 1, `max_cap_steps` 16 (`1..=64`), `max_subdiv_steps` 12 (`0..=64`),
`flip_fix_iters` 20 (`0..=1000`), `pos_solve_fixed` true, `pos_solve_dynamic` true, `pos_anchor_weight` 0.01 (`(0, 1e6]`),
`fill_holes` true, `max_hole_edges` 16 (`0..=64`), `valence_cleanup` true (renamed from `fix_valence`; passing `flow.fix_valence` is rejected with an error naming `flow.valence_cleanup`), `valence_iters` 16 (`0..=1000`), `target_subdiv_rel`
0.75 (`0..=10`), `allow_component_split` false (FYM-QF4/QF4v: when false, Stage D bridges pinch-split necks with a
manifold 4-quad connected-sum collar and any rung whose vertex-connected components still exceed the working mesh's
falls back to the greedy extraction for that rung; true keeps split flow extractions). Invalid bounds are rejected with
`Error::Invalid` (never clamped). `BackendReport.flow: Option<FlowStats>` is serialized only when `integer_solver == "flow"`
(omitted under `"greedy"`); `FlowStats` includes `components_in`, `components_out` (vertex-connected component counts of
the working mesh and the flow extraction before any fallback; omitted from JSON while 0), and `component_fallback`
(`true` when the greedy extraction replaced a split flow rung; omitted while `false`).

### FYM-Q3 / FYM-Q3v additions (2026-12-13): timing block, flow tear fallback, `pole_ops`, `ladder_closest`

- `run.json`: every entry of `steps` (run AND save steps) carries `seconds`, the step's wall time as the executor saw it
  (input binding, the module or the writer, eviction). Volatile like every `seconds` key (excluded from
  `Report::identity_json`, `legacy_golden` `VOLATILE_KEYS_EXACT`, and `router_cli` `strip_volatile`).
- `quad.route_a` `timing: bool` (default `false`; `quad --params` too): adds `report.timing` (`QuadTiming`) to the quad
  report; the output meshes do not change and, with `timing` off, the report bytes do not change. Fields (wall
  seconds): `work`, `field`, `sizing`, `rungs[] {scale, total, position, integer, extraction, other}` (one per
  `scale_ladder` rung: `integer` = greedy offsets repair or flow Stages A + B + C-fixed; `extraction` = lattice / Stage D),
  `ladder`, `cleanup`, `caps`, `lod_setup`, `lods[] {lod, reduce, refit, untangle_repair, walk, report, total}`, `total`,
  and `stages[] {stage, faces, quads, quad_share, irregular, irregular_share}` (interior valence != 4 after: the chosen
  flow rung's Stage D steps `D_paired`, `D_filled_walked`, `D_valence`; `extract`; `cleanup`; per LOD `lod<k>_reduce`,
  `lod<k>_final`). `timing` is a volatile key of `Report::identity_json`. Note: opt-in `timing`, `pole_ops`, and
  `ladder_closest` are intentionally omitted from `quad.route_a`'s default canonical params (and `ParamDoc`) so default
  recipe/cache hashes stay unchanged.
- Flow tear fallback (`quad::flow_extract::close_holes_fallback`, always on with `flow.fill_holes`, plus closed-manifold
  greedy solver safety net in `quad::quad_remesh_prepared`): interior holes Stage D left open (longer than
  `max_hole_edges`, odd / unfillable, figure-8 pinched at a shared vertex, or zero-area collinear T-junction slits) are
  closed by: (1) splitting pinch vertices on new open hole boundaries into per-fan vertices when `defects` strictly drops
  without increasing `n_components`, (2) DP pure-quad/ear fill up to `FALLBACK_DP_MAX_EDGES` = 64 edges, (3) a fan of
  quads (+ one triangle on an odd loop) around a new vertex at the loop's projected centroid (`> 64` edges or chord-blocked
  loops), and (4) edge-zipping remaining collinear/slit loops; original input boundaries are never closed. On a closed
  working copy the same fallback runs at the end of each flow LOD. If any flow LOD on a closed edge-manifold working mesh
  still ends with `boundary_edges > 0` or `!poly::is_valid` (e.g. `flow.fill_holes: false` or an unclosable defect),
  `quad_remesh_prepared` falls back to `IntegerSolver::Greedy` for that run (or exits non-zero if greedy also fails).
  Reported: `FlowStats.holes_fallback_dp`, `holes_fallback_fan`, `holes_fallback_zip`, `holes_left`,
  `hole_fallback_max_edges` (all omitted while 0) and `FlowStats.tear_fallback` (`bool`, omitted while `false`);
  `LodReport.flow_holes_closed`, `flow_holes_left` (omitted while 0); plus step warnings in `run.json`.
- `quad.route_a` `pole_ops: bool` (default `false`; not with guides): `quad::poles::reduce_poles` after the extraction
  (each ladder rung) and after each LOD's reduction: edge rotations and diagonal collapses (Tarini et al., Practical Quad
  Mesh Simplification, EG 2010) applied only when they strictly lower `sum (valence - 4)^2` over free interior vertices
  (not crease / corner snaps) **and** do not increase the irregular free-vertex count (`d_irr <= 0`), keep valence >= 3,
  add no topological defect or component split (incl. double-diagonal quads), and make quads of `quad_quality` > 0.1 with
  all triangulated sub-triangles unflipped against both the replaced faces and the reference surface BVH. Verified on 200
  seeded 3D quad meshes (`0` energy/irregular increases, `0` flipped faces, manifold preserved); empirical regularity gain
  on its own is small. Reported: `BackendReport.pole_ops`, `LodReport.pole_ops`
  (`{passes, rotations, collapses, energy_before, energy_after}`, omitted when off).
- `quad.route_a` `ladder_closest: bool` (default `false`): the `scale_ladder` rung whose triangle count is closest to the
  LOD0 budget wins (cost `|t - b| / b`, an overshoot counted 3x; exact guide lines keep the old rule) instead of the
  highest quad share inside `[0.98, ladder_window] x budget`. Avoids pole-creating diagonal collapses when a flow rung
  overshoots the budget.
- LOD reduction (`quad::lod::reduce_guarded`, `diagonal_collapse_guarded`): the fold guard counts folds incrementally
  (only faces touching the collapsed ring / diagonal are re-tested; exact, `debug_assert_eq!`-verified across `>= 3,291`
  tried collapses on 6 profile cells), keeping outputs `6 / 6` byte-identical while speeding up LOD `reduce` `1.51–1.81x`
  (`1.29–1.47x` total wall time) on the `10,000`-quad `quad_default` cells.
- Symmetric-crease determinism (`quad::suppress_parallel_snaps`): feature edges are sorted before accumulating component
  lengths so equal-length symmetric rims (e.g. `quadwild300-hub`) never flip `la < lb` across runs.
### FYM-QF2 additions (2026-12-13): `quad.quadriflow` (optional crate `fymesher-quadriflow`, CLI feature `quadriflow`)

Off by default (`cargo build -p fymesher-cli --features quadriflow`). Router module `quad.quadriflow` (`Transform`,
`Licence::External`, `Determinism::Seeded`, `Cost::Heavy`) runs the **upstream QuadriFlow executable** (commit
`810b7a0`, built out of tree by `scripts/quadriflow/build_upstream.sh`; found via `$FYMESHER_QUADRIFLOW`, else
`quadriflow` on `PATH`) as a separate process: the main `Tri` surface is written as an OBJ (shortest round-trip `f64`
text), the solver's quad OBJ is read back as the `Poly` surface and as artefact `quadriflow_dir`, which writer
`quad.quadriflow_dir` saves as `<dir>/lod0_quads_v01.obj`, `<dir>/lod0_v01.glb` (triangulated) and
`<dir>/quadriflow_report.json`. No QuadriFlow source is vendored or linked (owner decision FYM-OQ-13).

| param | default | meaning |
|---|---|---|
| `target_faces` | `null` | quads, upstream `-f` (`1..=1e7`); `null` with `target_tris` `null` = upstream default |
| `target_tris` | `null` | triangles, quads = `ceil(tris / 2)` (for `"$budget.tris"`); exclusive with `target_faces` |
| `seed` | `0` | upstream `-seed` |
| `preserve_sharp` / `preserve_boundary` | `false` | upstream `-sharp` / `-boundary` |
| `normalize` | `false` | extra: solve in a unit box (centre at origin, longest side 1) and map back |
| `budget_retries` | `0` | extra: up to 2 more solves when the quad count misses the target by more than `budget_tol`; request `f * target / reached`, clamped to `[target/4, 4 target]`; the solve closest to the target is kept |
| `budget_tol` | `0.05` | relative tolerance of the retry, `(0, 1)` |
| `timeout_s` | `900` | per solve; the process is killed on expiry (`Error::External`); the router deadline gives `Error::Timeout` |

Report: `counts.quads`, `counts.solves`, `counts.budget_hit` (with a target), `quality.budget_ratio`; `detail.solves[]`
(`requested`, `faces`, `verts`, `seconds`), `detail.chosen_solve`, `detail.box_map`, `detail.executable`. Arguments are
passed directly as an OS `argv` list (never through a shell), scratch files live in a unique directory under `$TMPDIR`
removed on completion or error, and the solver's output OBJ must be a regular file of at most 512 MiB
(`MAX_OUTPUT_OBJ_BYTES`) with finite `f64` vertex coordinates and valid face indices. A non-zero exit maps to
`Error::External` with a 4 KiB-bounded tail of stdout/stderr and the hint to put `clean.t210` in front; a missing,
directory or non-executable path is `Error::Invalid` naming `FYMESHER_QUADRIFLOW` (CLI exit 2, one line, nothing
written). Rust API: `fymesher_quadriflow::{MODULES, WRITERS, QuadriflowParams, MAX_OUTPUT_OBJ_BYTES, solve, solve_once,
upstream_args, next_request, read_poly_obj, write_tri_obj, BoxMap, find_executable}`. Recipe:
`recipes/gallery/quad_quadriflow.json`.

## M6 additions (2026-12-03): `fymesher bench`

CLI (`crates/fymesher-cli/src/bench.rs`, spec example `examples/bench/m6_game_props_5props_v01.json`):
```
fymesher bench <bench.json> [--dry-run] [--only PROP] [--out DIR]
```
- Runs resumable per-prop, per-arm remeshing (`tri_iso`, `tri_qem`, `quad_a`, `quad_guides`, `route_b_lod0`) at the spec's LOD budgets, writes each arm's meshes, `dist_lod<k>.json` (dense two-way Hausdorff/mean vs the prop's HIGH), `lod<k>_guides_check_v01.json` (when guided), and `_done.json` marker (skipping already completed arms on re-run), plus top-level `bench_manifest.json`.
- Unknown keys or arm names fail loudly (`#[serde(deny_unknown_fields)]`). Companion M6 evaluation/reporting scripts calling the project’s read-only tools in place: `tools/m6_game_props_eval_v01.py`, `tools/m6_table_v01.py`, `tools/m6_sheets_v01.py`.

## L1b-3 / L1b-4 / L5a / D1 / D2 / B1 additions (2026-12-07..10): linear router (`modules`, `recipes`, `run`), 21 stage modules (26 since FYM-UV1 / GM1 / BK3 / GM3q, see the table below), and 4 writers (5 since FYM-BK3: `bake.dir`)

What runs today: **unconditional linear recipes** (`do = "run"` and `do = "save"`) over the 26 wrapped permissive stages
listed below, with 5 registered output writers (`obj`, `glb`, `glb.visibility`, `quad.lod_dir`, `bake.dir`), static slot bindings
(M3 rules 1-5), named reference surfaces (`"ref": "<name>"` + `"source"` pinned only when referenced), static liveness
eviction right after each value's last consumer (M4), and shared count/size bounds (`fymesher_core::bounds`).
Intentionally **not** wrapped: `close.handles` (the legacy CLI has no standalone handle-closing subcommand; S1c runs
inside `quad.route_a` via `QuadParams.close`) and `quad.route_b` (`fymesher-quadwild`, GPL, **PARKED** under owner
decision W2). What does **not** run yet: conditional `when`, `choose` branching and per-region `regions` routing +
stitching (lane L9); structure recovery and geometric templates (lanes L6-L8).

### Subcommands

- `fymesher modules [--json] [--kind KIND] [--class CLASS]`: prints a JSON object `{count, modules, loaders, writers}`
  on stdout (and a human summary table on stderr unless `--json` is given). Every module entry includes `id`, `version`,
  `kind`, `classes`, `connectivity`, `licence`, `determinism`, `cost`, `timeout_s`, `weights`, `summary`, `catalogue`,
  `bytes_per_tri`, `params` (`ParamDoc`), `inputs` (`InputSlot`) and `provides` (`AnalysisKind`).
- `fymesher recipes [--json]`: lists the 21 embedded builtin recipes (`builtin:clean`, `builtin:decimate`,
  `builtin:decimate-vis`, `builtin:dist`, `builtin:features`, `builtin:features-voting`, `builtin:field`,
  `builtin:field-predec`, `builtin:game-multipart`, `builtin:guide-check`, `builtin:info`, `builtin:mirror-asym`,
  `builtin:quad`, `builtin:quad-all`, `builtin:remesh`, `builtin:remesh-budget`, `builtin:remesh-quad`,
  `builtin:remesh-quad-dominant`, `builtin:score`, `builtin:visibility`, `builtin:work`; underscore aliases
  `decimate_vis`, `features_voting`, `field_predec`, `game_multipart`, `guide_check`, `mirror_asym`, `quad_all`,
  `remesh_budget`, `remesh_quad`, `remesh_quad_dominant` are also accepted).
- `fymesher run <recipe.json|builtin:NAME> <in> -o <dir> [--candidate MESH] [--set STEP.FIELD=VAL]... [--save [WHAT=]REL_PATH]... [--weld TOL] [--provenance PROV] [--explain] [--attributes] [--embed-images | --link-images]`:
  statically validates the recipe, bindings, parameter bounds (recipe and guides JSON files capped at 1 MiB and nesting
  depth 64; only regular files are read) and output-collision guards (no output onto an input, guides file, external
  `work_mesh`, `run.json`, existing directory for file writers, existing regular file for `quad.lod_dir`, or planted
  symlink inside `--out`) before reading any mesh, loads `<in>` once, executes the steps in order (aborting on the first
  error without retry, reporting if a failing step partly changed the surface), writes any saved outputs plus
  `<dir>/run.json`, and prints the `RunSummary` JSON on stdout.

### Recipe JSON schema (`"recipe": 1`)

```json
{
  "recipe": 1,
  "id": "decimate",
  "doc": "Pinch-vertex split + crease-aware QEM triangle decimation",
  "budget": { "tris": 50000, "tolerance": 1.02 },
  "load": { "weld": { "mode": "exact" }, "provenance": "unknown" },
  "steps": [
    { "do": "run", "id": "feat", "module": "features.voting" },
    { "do": "run", "id": "decimate", "module": "decimate.qem",
      "params": { "target_faces": "$budget.tris" }, "inputs": { "creases": "feat" } },
    { "do": "save", "id": "out", "path": "out.glb", "what": "surface" }
  ]
}
```

  `--attributes` (FYM-A1..FYM-A9v, FYM-E1/E1v, FYM-W1/W1v, FYM-SK1/SK1v skins, attributes steps 1–3e + `stall_guard` + material / texture / UV-set / glTF skin passthrough): opt-in (default paths without `--attributes` are
  byte-identical; 12/12 non-`--attributes` and 16/16 unskinned `--attributes` invocations verified `cmp`-identical to `main`).
  The recipe may hold only `clean.t210` and `decimate.qem` run steps and `save` steps of the surface (`what` omitted or
  `"surface"`, `writer` omitted); any other `run` step except `remesh.tri` and `voxel.remesh` (closest-point post-pass, `docs/ATTRS_REBUILD.md`) (`quad.route_a`, `close`,
  `decimate.qem_vis`, `decimate.qem_multipart`, `cull.*`, `topo.*`, analysis/metric modules), `regions`, `choose`,
  conditional `when`, bound `inputs`, pinned `ref`, explicit `writer`, or non-surface `save` step is refused with
  `not yet supported: step 3`. `--weld`, `--candidate`, or a recipe `load.weld` other than `raw` / `exact` are also
  refused (the input is loaded raw and `clean.t210` welds internally without merging corner values). FYM-IO1: a recipe
  with `load.weld` `exact` whose steps all carry attributes (e.g. `builtin:decimate`) gets the attribute-preserving
  exact weld (`attrs::clean::weld_attrs`, tolerance 0: positions merged as `TriMesh::weld(0.0)`, corner tables kept, so
  UV / normal / material seams stay seams) right after the load; together with `decimate.controls` it is refused
  (the weld renumbers the vertices the controls name). Without `--attributes`, `builtin:decimate` is unchanged. All input/output regular-file,
  FIFO, overwrite, and planted-symlink checks (including OBJ `.mtl` sidecars) run before creating or writing any file.
  The overwrite check covers every file the run READS: the mesh, the recipe, the `.mtl` libraries an OBJ input names
  with `mtllib` (and the texture files those libraries reference with `map_*`) and the external buffers / images of a
  `.gltf` / `.glb` input, so an output (or the `.mtl` written next to an OBJ output) that would replace one of them is
  refused
  (`output path is the input file`); an unrelated existing file of an output name is overwritten as without
  `--attributes`. How the names are read (FYM-A6 / FYM-A6v, one shared parser in `fymesher_core::attrs::obj` for both
  the loader and this check, including `\` line continuations): a texture statement
  (`map_*`, `bump`, `disp`, `decal`, `refl`, `norm`) skips its leading options with validated operands (`-s 1 1 1`,
  `-o`, `-t`, `-bm 0.5`, `-mm`, `-clamp on|off`, `-imfchan r|g|b|m|l|z`, `-blendu/-blendv on|off`, `-boost`,
  `-cc on|off`, `-texres`, `-type sphere|cube_*`) and takes the REST of the line
  as the file name, inner spaces and `#` included (`#` starts a comment only at the start of a line; a tail with no file
  name after an option, such as `map_Kd -bm`, `map_Kd -bm 0.5`, or `map_Kd -s 1 -bm`, is kept whole as the name). An
  `mtllib` line is ONE file name when the whole rest of the line names an existing file (`mtllib my lib.mtl`,
  `mtllib o#t.mtl`); otherwise every whitespace-separated name up to a token that starts with `#` is a library
  (`mtllib a.mtl b.mtl`, the Wavefront OBJ spec), loaded in order, missing ones noted. Material precedence: within ONE
  multi-library `mtllib a.mtl b.mtl` line, the first library on that line defining a material wins (Wavefront
  search-list order; neither Blender 5.3.0 nor `tobj` 4.0.5 splits a single `mtllib` line on whitespace); across
  SEPARATE `mtllib` lines (`mtllib a.mtl` followed later by `mtllib b.mtl`), a later `mtllib` line overrides an earlier
  one, matching Blender 5.3.0 (`wm.obj_import`), `tobj` 4.0.5 (`TmpMaterials::merge`), and pre-A6 `main` (within one
  `.mtl` file, a later `Kd` also overrides an earlier one). Each name
  still has to be relative and inside the OBJ's directory. The overwrite check protects EVERY reading (both
  space-joined and tight-joined `\` continuations, the whole line, each token, the text before a `#`, and for textures
  also the last token, backslashes read as `/` and the name without surrounding quotes). A glTF with a sparse
  `TEXCOORD_0..3` / `NORMAL` / `COLOR_0` accessor is refused here (`... is sparse (not supported for attributes)`), while
  the default loader ignores sparse texture coordinates.
  - `decimate.qem` with attributes (FYM-A3 / FYM-A3v, `fymesher_core::attrs::decimate`): attribute-discontinuity edges
    (UV, normal beyond `normal_seam_deg`, colour, material, plus non-manifold edges; open boundaries are not added, the
    decimator keeps them itself) become protected curves of the X2 collapse controls (with opt-in `normal_creases: "cost"`,
    normal-only creases are omitted from the curves and kept by cost, see below); each collapse groups incident
    corners around the edge into attribute/material-consistent wedges and gives each wedge one new value from the
    closest pre-collapse triangle's attribute map (barycentric clamped; normals renormalised). A collapse that flips or
    degenerates a UV triangle (checked against both the input signed UV area and current area) or raises a face's UV
    anisotropy above `max_stretch` times its initial anisotropy (when worsening it) is refused. Normals after
    decimation (FYM-A6 / FYM-A6v, audit D7 P3-1, `out/attrs_v05/`): in both `seam_mode: "locked"` and
    `seam_mode: "slide"`, a collapse is non-relaxably refused when it would leave any corner normal of a surviving face
    around the collapsed edge more than 90 degrees from that face's new winding (`dot < 0`, checked in both `f64` and
    `f32`-quantized GLB positions) where it was not before (`refused_normal_flip`) — since FYM-A8 only with
    `attributes.normal_fix: "refuse"`; the default `"repair"` does the collapse and re-derives the offending corners'
    normal wedges from the output geometry instead (below) — and a corner that already opposed its face in the input
    does not block collapses
    (`normals_opposed_in` / `normals_opposed_out` in the report: `out <= in` on `36/36` A6v cells and `24/24` A7v/A8v
    cells across public textured models x 25/10/4% x `locked`/`slide`; on the 8-model textured study, refusing opposed
    normals lifted stalled PSNR on `khr-lantern@10%` `+0.22 dB` and `khr-boombox@4%` `+1.01/+1.19 dB`, while breaking
    `budget_reached` on `khr-water-bottle@4%` [`179 -> 248` faces, `-2.36 dB`] and `khr-chair-damask@10%` [`998 -> 1,351`
    faces], raising `si-shuttle-discovery` `45,742 -> 56,248`, dropping `obja-diane@4%` `-1.84 dB`, and moving `slide` vs
    Blender from pre-A6 `8W/1T/15L` to `6W/3T/15L` by nudging `obja-diane@25%` `+0.25 -> +0.09 dB` and
    `arena-spar3d-fox@4%` `-0.03 dB` into `±0.2 dB` ties).
    - **Normals (FYM-A8 / FYM-A8v, `out/attrs_v07/`)**: `attributes.normal_fix` (`"repair"` default, `"refuse"` = the FYM-A6
      refusal, `"off"` = no check): with `repair`, a collapse that passes every geometric and UV check but would leave
      a carried corner normal opposed to its new face is done, and the wedge of each offending corner (the corners
      around its vertex joined across shared edges whose normals agree within `normal_seam_deg`) takes the
      angle-weighted average of its new face normals; if that average would oppose one of the wedge's faces, the wedge
      sub-splits along sharp output edges (`> normals_crease_deg`), falling back to per-corner face normals only when a
      smooth sub-wedge still spans more than a half-space (report `normals_repaired` corners, `normal_repair_collapses`).
      `attributes.normals` (`"carry"` default = interpolated per wedge as before so authored custom/weighted/smooth-across-crease
      normals survive, `"rederive"` opt-in pending `FYM-OQ-19`): with opt-in `rederive`, at the end every
      output corner normal is re-derived from the output geometry, per wedge (faces joined when their carried normals
      agree within `normal_seam_deg` AND their face normals within `normals_crease_deg`, finite `0..=180`, default
      `30`), angle-weighted; a wedge whose average would oppose one of its faces keeps per-corner face normals (report
      `normals`, `normals_rederived` = corners that changed by more than 1 degree). Input corners that already opposed
      their face are re-derived too under `rederive` (`normals_opposed_out` is `0` on all 24 study cells). Measured on 8 public models
      x 25/10/4 % with `seam_mode: "slide"` vs Blender Decimate (`out/attrs_v07/validate/`): `refuse` + `carry` (= FYM-A6) `6W/3T/15L` (`23.88` vs `26.88 dB`; budgets `7/8, 5/8, 2/8`), default `repair` +
      `carry` **`7W/2T/15L`** (`23.92` vs `26.67 dB`; budgets `7/8, 5/8, 3/8`, recovering `khr-water-bottle@4%` `248 -> 180` faces, `khr-chair-damask@10%` `1,351 -> 1,010`, `si-shuttle-discovery` `56,248 -> 45,744`), opt-in `repair` + `rederive` **`10W/2T/12L`** (`25.23` vs `26.67 dB`; `khr-lantern@25%`
      `27.86 -> 35.74 dB` vs Blender `32.31`; 0 normal refusals, 0 UV flips, 0 opened seams on all cells). These A8v numbers
      are with `normal_weight: 0` (kept as the default after FYM-A9v held-out validation, `FYM-OQ-20`); opt-in `normal_weight: 0.03` (below) lifts `repair` + `carry` on the 24 study cells to **`11W/1T/12L`** (`25.73 dB`), and scores `6W/5T/7L` (`11/18` W+T, `+0.51 dB` mean) vs weight `0` on 18 held-out cells.
    `stall_recovery` is refused with attributes.
    - **Staged budget relaxation** (FYM-A3v, on by default via `relax_to_budget: true`): pass 1 runs strict at
      `(max_stretch, curve_tol)` (default `(1.25, 0.002)`). If `faces_out > target_faces`, subsequent passes relax
      stepwise along `(2.0, 0.005) -> (4.0, 0.015) -> (8.0, 0.05)` up to `(relax_max_stretch, relax_curve_tol)`,
      allowing collapses ALONG seams up to the larger `curve_tol` while never allowing UV flips, never crossing seams,
      and never unlocking seam junctions/endpoints. In non-final passes, once stretch or `curve_tol` refusals occur,
      collapses whose normalized geometric error exceeds `max(curve_tol, 0.002) * bbox_diag` are deferred to the next
      pass so low-error relaxed collapses execute before large geometric deviations. If the budget still cannot be
      reached (e.g. locked seam junctions or UV-flip guards), the run exits 0 with the best flip-free mesh, sets
      `budget_reached: false`, and explains why in `decimate[].attributes.budget_message` and `notes`.
    - **Params** (unknown keys are exit-2 errors): the usual `decimate.qem` params plus an optional `"attributes"`
      object: `protect_seams` (bool, default `true`), `uv_eps` (finite `>= 0`, default `1e-5`), `normal_seam_deg`
      (finite `0..=90`, default `10.0`), `color_eps` (finite `>= 0`, default `0.01`), `curve_tol` (finite `0..=1`,
      default `0.002` of bbox diagonal), `max_stretch` (finite `1..=100`, default `1.25`), `relax_to_budget` (bool,
      default `true`), `relax_max_stretch` (finite `1..=100`, default `8.0`), `relax_curve_tol` (finite `0..=1`,
      default `0.05`); FYM-A5: `seam_mode` (`"locked"`, the default = the rules above, `"slide"` or FYM-X3b `"free"`), `uv_weight`
      (finite `0..=1e6`; default 0 with `locked`, 10 with `slide`), `seam_uv_tol` (finite `0..=1`, default
      `0.004`), `seam_uv_cap` (finite `0..=1`, default `0.016`), `slide_curve_tol` (finite `0..=1`, default `0.01`),
      `seam_penalty` (finite `0..=1e6`, default `1`), `seam_weight` (finite `0..=1e6`, default `0`); FYM-A7:
      `normal_creases` (`"lock"` default, or opt-in `"cost"`); FYM-A8 / FYM-A8v:
      `normal_fix` (`"repair"` default, `"refuse"` = FYM-A6 refusal, `"off"`), `normals` (`"carry"` default, opt-in `"rederive"`),
      `normals_crease_deg` (finite `0..=180`, default `30`); FYM-A9 / FYM-A9v: `normal_weight` (finite `0..=1e3`, default `0`;
      opt-in e.g. `0.03`, default flip = open owner question `FYM-OQ-20`); FYM-SK1 / FYM-SK1v: `skin_weight` (finite `0..=1e3`,
      default `0`).
    - **`normal_weight`** (FYM-A9 / validated & patched in FYM-A9v, opt-in, default `0` = byte-identical FYM-A8 outputs pending `FYM-OQ-20`, `out/attrs_v09/` + `out/attrs_v09/validate/`): the carried corner NORMAL field enters the collapse
      cost as a per-wedge attribute quadric (Hoppe 1999): on each input face the normal is interpolated linearly and a
      collapse pays `(normal_weight * bbox_diag)^2 * sum_f A_f |n_f(p) - n|^2` over the faces of each merged wedge, so a
      unit-vector normal error `|dn|` over an area costs like a height error of `normal_weight * bbox_diag * |dn|`.
      Coplanar support loops that hold authored bevel shading (zero geometric error) are no longer removed first. With an
      effective weight `> 0` the carried normal of a collapsed wedge is the quadric's optimum (the area-averaged interpolated
      normal of the wedge's faces at the new vertex, renormalised) instead of the closest-triangle sample; hard edges
      keep one wedge per side, and `normal_fix` and `out <= in` work as before. When `normals: "rederive"` is set or the
      input carries no normals, `normal_weight` is ignored (no normal quadric built; bytes and report identical to weight `0`).
      Measured (`slide`): on the 24-cell study set (`8` models x `25/10/4 %`, reproduced to `0.00 dB` max diff in FYM-A9v),
      `normal_weight: 0.03` reaches **`11W/1T/12L`** vs Blender (`25.73` vs `26.67 dB`; default weight `0`: `7W/2T/15L`,
      `23.92 dB`; opt-in `normals: "rederive"`: `10W/2T/12L`, `25.23 dB`), cutting independent 15-pt/face area-weighted
      normal error at 25 % on traffic cone `1.88 -> 0.32` deg, lantern `20.80 -> 8.83` deg, and fox `3.26 -> 2.40` deg
      (rederive `0.97`, `10.49`, `4.04`) while preserving all authored-shading fixtures (`<= 0.005` deg). On 18 pre-committed
      held-out cells (`6` new public textured GLBs x `25/10/4 %`), `0.03` vs `0` scores **`6W/5T/7L`** (`W+T = 11/18 < 12/18`
      pre-committed default threshold, mean `+0.51 dB`, min `-0.50 dB`, `0` losses `> 1 dB`, `haus_vis > 1.5x` on `2/18`
      [`khr-toy-car@25%` `x2.13` `+8.00 dB`, `arena-sf3d-tshirt@25%` `x1.64` `+1.41 dB`], `mean_vis > 1.1x` on `10/18`; vs
      Blender `10W/0T/8L` `26.62 dB` vs weight `0`'s `9W/4T/5L` `26.11 dB` vs Blender `25.42 dB`), so the default stays `0`
      (`FYM-OQ-20`). Cost when enabled: `mean_vis` rises `> +10 %` on `7/24` study cells (budget redistribution from curved
      walls to coplanar bevel strips: untextured flat-shaded PSNR changes `-0.44..-0.60 dB` on bottle/lantern, `IoU 0.9959..0.9999`),
      23 `f64` per wedge (`si-shuttle-discovery` 150k faces: peak RSS `112.6 -> 135.9 MB`, `+20.7 %`; wall `2.89 -> 3.36 s`,
      `+16 %`). Combined with default `stall_guard` (FYM-I8): `15/15` non-stalled `slide` study cells reach `target` and are
      `cmp`-identical to `stall_guard: false`, while all `9` stalled study cells stop within `2.5 %` (`-2.46 % .. -0.36 %`) of
      their weight-`0` guarded face counts (`khr-lantern@10/4%` `1,104 -> 1,148` faces, `mean_vis` `9.95e-4 -> 2.29e-4`;
      `khr-boombox@4%` `339 -> 371`, `mean_vis` `4.57e-2 -> 1.86e-2`). The report key `normal_weight` is present only when the effective weight is `> 0`.
    - **Skins (FYM-SK1 / validated & patched in FYM-SK1v, `docs/design/ATTRIBUTES_v01.md` section 9, `out/skin_v01/` + `out/skin_v01/validate/`)**: a glTF/GLB input whose every face belongs to ONE skin
      (with each skinned mesh instanced at most once and all skinned instances sharing one node transform) keeps its skin in `.glb` output: `JOINTS_0..1` / `WEIGHTS_0..1` per corner (up to 8 sorted influences), the skin (inverse bind
      matrices rewritten as `IBM * W^-1` for the baked mesh-node transform `W`), the input node array (indices kept; old
      nodes lose `mesh` / `skin` / `camera` / `weights` / `extensions`; the output mesh is a new root node with `skin: 0`)
      and the node TRS animations verbatim (sampler accessors copied byte-for-byte; `extensions` stripped from animations, samplers and channels); the stdout report gains `"skin": {"joints", "influence_sets", "animations"}`
      (only for skinned outputs). Validated across 6 public rigged models x 7 cases (`Fox`, `CesiumMan`, `RiggedFigure`, `BrainStem`, `RiggedSimple`, `Michelle`: weld-only + 50/25/10 % `locked`/`slide`) plus `SimpleSkin.gltf`, a rotated + non-uniformly scaled mesh-node fixture, and `normal_weight` + `stall_guard` combinations: `0` Khronos `gltf-validator` errors on `50/50` outputs, weld-only posed LBS match `<= 1.27e-7 x` bbox diagonal across rest + 5 animation times, `0` new boundary edges / `0` opened seams on `36/36` decimated cells, and byte-identical repeats / `1` vs `16` threads. Influences are not a seam and are not interpolated: a collapsed corner takes the
      influences of the kept endpoint (gltfpack / meshoptimizer; at 10 % decimation the largest posed error sits at bending joints on `5/5` smooth-skinned rigs, `1.39x..6.28x` bone interior). Refused with exit 2, one line (nothing written): NaN / inf / negative
      weights, a vertex with all weights 0, a weighted joint index `>= joints`, unpaired or non-contiguous `JOINTS_n` / `WEIGHTS_n` sets (`JOINTS` without `WEIGHTS` or `WEIGHTS` without `JOINTS`), `JOINTS` / `WEIGHTS` / `inverseBindMatrices` of an invalid type, sparse, viewless or out-of-buffer span, duplicate or out-of-range joint/skeleton node indices, an inverse-bind-matrix count that differs from the joint count, any cycle in the node hierarchy (including disconnected joint cycles), or a singular mesh-node transform. Repaired with a note: `> 8` distinct influences across `JOINTS_2+` / `WEIGHTS_2+` (sorted largest-first, truncated to 8, and renormalised), weight sums off by
      `> 1e-6` (renormalised), zero-weight slots outside the joint list (cleared), a skin without `inverseBindMatrices`
      (identity, the glTF default). **Not carried** (dropped explicitly): morph targets and animation
      channels on morph `weights` (`warning: gltf: morph targets ... dropped` on stderr + note), `TANGENT` (dropped with a note; readers recompute MikkTSpace tangents when absent), `TEXCOORD_4+` / `COLOR_1+` (note), a partial / multi-skin / multi-instanced or differently-transformed skin (`warning: gltf: skin dropped: ...` on stderr + note, e.g. 84-skin `RecursiveSkeletons`), and the skin on an OBJ output (`warning: obj: skin ... dropped`).
      **`attributes.skin_weight`** (finite `0..=1e3`, default `0` = byte-identical; report key only when `> 0` on a
      skinned input): a collapse whose endpoint influences differ by the total-variation distance `D` pays
      `(skin_weight * bbox_diag * D)^2 * A` (`A` = live face area around both endpoints). Negative result (`out/skin_v01/bench/` + 6-cell re-measurement in `out/skin_v01/validate/`): lowers posed mean error with `rest_mean_vis <= 1.1x` on only `1/12` (`0.1`) / `3/12` stalled (`1.0`) cells (`1/6` at `0.1` and `0/6` at `1.0` on `Fox` + `CesiumMan` x 50/25/10 %, raising rest error up to `84x`), so the default stays `0`.
    - **`normal_creases: "cost"`** (FYM-A7 / FYM-A7v, opt-in; `"lock"` stays default, default flip =
      open owner question `FYM-OQ-18`, `out/attrs_v06/`): a NORMAL-ONLY crease is an edge whose two faces agree in UV,
      colour and material and differ only in the corner normal beyond `normal_seam_deg` (a hard-shading edge).
      `"lock"` (default): normal-only creases are protected curves like UV seams (with `normal_fix: "refuse"` and
      `normals: "carry"`, byte-identical to A3..A6). `"cost"` (opt-in): such edges are NOT traced into protected curves, so their vertices and junctions may
      collapse like any other; the surviving vertex keeps one wedge per side (each side's normal from its own closest
      pre-collapse triangle), the geometric quadric (crease planes above `crease_deg`) prices flattening, and every other
      check (UV flip, stretch cap, `normal_fix`, `max_normal_turn_deg`) still applies. UV / colour / material
      seams stay protected curves in both settings. Measured on the 8-model x 25/10/4 % set (`normal_fix: "refuse"`): only the two models with
      normal-only creases change (`khr-lantern` 368 of 1,268 seam edges, `khr-boombox` 47 of 449); `khr-lantern@10%`
      `slide` stops at 680 instead of 1,212 faces (locked junctions 366 -> 170, crease edges out 251 -> 1; `@25%`
      253 -> 82, `+1.03 dB`); `cost` vs `lock` `3W/19T/2L` (`slide`), the two losses (`-1.17 dB`) are the lantern stall
      cells at 44 % fewer faces; vs Blender Decimate `6W/3T/15L` under `refuse`. The report gains `normal_creases`,
      `normal_crease_edges_in/out`, `locked_junctions` (vertices locked by this run's curves), `locked_junctions_lock`
      (what `lock` would lock), `crease_collapses_along` / `crease_collapses_across` (accepted collapses that shortened
      a normal crease / touched a crease vertex across it).
    - **Error bound `stall_guard`** (FYM-E1 / validated & patched in FYM-E1v, `out/errbound_v01/validate/`; ON by default with `--attributes`, opt-in elsewhere):
      when locks, seams or checks make a budget unreachable, the greedy loop used to take ever costlier legal collapses
      until none was left (`khr-lantern@10%` under default `normal_fix: "repair"`: going from 1,172 to 1,102 faces cost
      6.61 dB). With the guard the strict QEM loop stops BEFORE an otherwise legal collapse when, for `consecutive`
      (default `3`) legal collapses in a row, its queue cost exceeds `k` (default `4`) x the median cost of the
      previous `window` (default `32`) non-trivial (`e_rel >= 1e-6`, ignoring flat-plane `f64` rounding dust) accepted
      collapses, its relative error `sqrt(cost / trace(Q)) / bbox_diag` (`cost` = the queue key, see "What the guard's error is"
      below) is at least `min_error` (default
      `1e-3`, i.e. 0.1 % of bbox diagonal), AND more than `refused_share` (default `0.5`) of the candidates popped over
      the `window + consecutive` collapses were refused; optionally also on the first collapse whose relative geometric
      error exceeds `max_error` (default `0` = off: measured, an absolute bound alone does not separate stalls from
      clean runs). A cost jump alone is not a stall (a fox run jumps 21 x with 0 % refused) and the refused share alone
      is not either (clean runs near their budget refuse 50-60 %). The output then has MORE faces than `target_faces`.
      With `seam_mode: "locked"` (staged relaxation) only the FINAL pass is guarded while the running cost window carries
      across stages (deferrals to the next stage are not refusals), so clean locked runs stay 100 % byte-identical to
      unguarded runs. The run exits 0, prints `decimate: stopped at F faces (target N): error bound` on stderr, and
      reports it: `decimate[].stopped` (`"target"` | `"error_bound"` | `"no_legal_collapse"`), `stop_cost`,
      `attributes.stall_guard`, `attributes.stopped`, `budget_reached: false`, and the `budget_message` names the bound
      and actual `stop_error`.
      **What the guard's error is** (FYM-A10, review GLM-R11 F2): the guard's window, its `min_error` gate, the
      `max_error` bound, `stop_cost` and `stop_error` all read the QUEUE KEY of the collapse, `cost`. Without attribute
      cost terms (`--attributes` with `seam_mode: "locked"` and `uv_weight` / `normal_weight` 0, and every non-attribute
      path) the key IS the geometric quadric error, so `stop_error` is the geometric error in bbox-diagonal units. With
      `seam_mode: "slide"` (`uv_weight` default 10), `uv_weight > 0` or `normal_weight > 0` the key also holds `uv_weight`
      x the texture quadric, `(normal_weight x diag)^2` x the normal quadric and the seam-slide penalty, so there
      `stop_cost` / `stop_error` are an upper bound of the geometric error, in the same units but not purely geometric
      (same `slide` model, same geometry: `stop_cost` 1005.0 `slide` vs 17.5 `locked` on the shuttle; `stop_error`
      9.03e-3 -> 1.02e-2 with `normal_weight` on `khr-chair-damask@4%`). A guard on the pure geometric part was built and
      measured and NOT kept: on the 24 `slide` cells (`docs/perf/study/a10_guard_geometric_study_20261213.csv`) it changes 9 cells,
      among them 2 clean ones (`khr-water-bottle@4%` reaches its 180-face budget with the full key but stops at 427 faces
      geometric-only; `arena-spar3d-fox@10%` 2,434 -> 2,458) and it moves the stall of `arena-spar3d-fox@4%` from 1,330 to
      2,458 faces (+84.8 %), `khr-chair-damask@10/4%` 1,016 -> 1,228 (+20.9 %); the thresholds `k`, `window`, `min_error`
      were fitted on the full key. The 8 `locked` stalls are unchanged byte for byte either way.
      Recipe key in `decimate.qem` / `decimate.qem_vis` params (not in `attributes`; validated at plan time in both
      modules): `"stall_guard": true | false | {"k", "window", "refused_share", "max_error", "min_error",
      "consecutive"}` (missing keys = defaults; `k > 1`, `window` 1..=1e6, `refused_share` in `0..1`, `max_error >= 0`,
      `min_error >= 0`, `consecutive` 1..=1000). With `--attributes` absent = on, `false` = the pre-E1 bytes (`8/8`
      `cmp`-identical). Without `--attributes` (`decimate.qem`, `decimate.qem_vis`, the legacy `fymesher decimate`
      subcommand, every builtin and game recipe) absent = off and the output is byte-identical to `main` (`16/16`
      `cmp`-identical, `legacy_golden` green); with it on, `DecimateStats` (the module report's `stats`) gains
      `stopped`, `target_faces`, `budget_reached`, `stop_cost`, `stop_median_cost`, `stop_error` (absent when off). The
      router's `tris_out` guard (`> 1.02 * budget`) treats an over-budget mesh as a failed arm whatever stopped it.
      Measured on current `main` (`normal_fix: "repair"`, `normals: "carry"`, 8 public models x 25/10/4 %, Blender 5.3
      6-view textured PSNR, 0.2 dB band, `out/errbound_v01/validate/`): in `slide`, 9 of 24 cells change (all 9 stalls;
      15/15 clean cells byte-identical), guard on vs off `8W/16T/0L`, mean `+0.76 dB`, `0` cells losing `> 0.3 dB`; vs
      Blender Decimate at our face count `7W/2T/15L` (mean `24.68` vs `26.71 dB`, up from `23.92` vs `26.67 dB` off);
      `khr-lantern@10/4%` 1,102 faces 20.48 dB -> 1,172 faces 27.09 dB (`+6.61 dB`, Blender 31.91), `khr-boombox@4%`
      343 / 10.27 -> 373 / 12.78 (`+2.51 dB`), `khr-chair-damask@10/4%` 1,010 / 14.31 -> 1,018 / 14.87 (`+0.56 dB`),
      `si-shuttle-discovery@25/10/4%` 45,744 / 22.49 -> 45,760 / 22.90 (`+0.41 dB`). In default `locked`, 8 of 24 cells
      change (all 8 stalls; 16/16 clean cells byte-identical with the guard on: `cmp` of the 24 cells guard on vs off,
      `docs/perf/study/a10_guard_locked_cmp_20261213.csv`, FYM-A10), on vs off `7W/1T/0L`, mean `+0.91 dB` on changed cells
      (`0` cells losing `> 0.3 dB`; `arena-spar3d-fox@4%` 17.81 L -> 18.99 T vs Blender 18.91, `khr-boombox@4%` 10.40 ->
      12.75). False stops with opt-in `stall_guard: true`: `0/160` (`0/120` router cells, `0/30` legacy runs, `0/10`
      synthetic adversaries).
      Diagnostic: `FYMESHER_DECIMATE_TRACE=<csv>` appends every accepted collapse of the strict loop (`call, pass,
      faces, cost, err_rel, refused_since_prev`) to that file; output bytes are unchanged.
    - `attributes.textured: true` (off by default; requires UV0 and seam protection) selects slide, retry and
      the texture weights below with a lighter normal cost (0.01 instead of 0.03). It also retries a successful
      reduction if the number of locked seam junctions exceeds one per 16 output faces. This estimates when
      fixed vertices crowd out shape detail. The same retry guards apply; this can nearly double the work and
      can lose charts or silhouette detail. See the [textured recipe and LOD example](../scripts/lod/README.md#textured).
    - `attributes.texture_weights: true` (off by default) adapts the cost for UV0 meshes with carried normals.
      If more than 5% of input edges are seams and none are normal-only seams, it sets `crease_deg` to 180
      (keep boundary penalties and explicit crease sets, not inferred sharp edges). Otherwise it raises a zero
      `normal_weight` to 0.03. Nonzero normal weights and the UV weight are unchanged. This heuristic can lose
      detail or change where the error bound stops; compare at the achieved counts, especially with `slide_retry`.
    - `attributes.keep_parts: true` (off by default) rejects collapses that remove the last face of any input
      vertex-connected component, including open ones. It applies to both passes of `slide_retry`. It can cost
      faces elsewhere or miss the budget; it does not preserve volume, visibility, or individual UV charts.
    - `attributes.slide_retry: true` (off by default; requires `seam_mode: "slide"` and seam protection) trades
      chart retention for shape when slide reduces a textured mesh but stops above budget. It restarts from the
      original mesh in `free` mode at the slide output count, not the smaller requested target. Small charts can
      disappear. A volume-floor stop is not retried. A larger result, reported seam opening or UV flip keeps the
      first mesh. On replacement, `attributes.slide_retry_faces` records the first count and `seam_mode` reports
      `free`. Budget checks still use the original request; this option is not a way to force a target.
    - **`seam_mode: "free"`** (FYM-X3b, opt-in; `"locked"` stays the default and every other mode keeps its bytes): seams stay
      WELDED in 3D (one vertex, one wedge per side: 0 opened seams) but are not traced into protected curves, so small charts
      can shrink and vanish. Rules: a seam vertex keeps its place when the other end is off the seams, two seam vertices
      collapse onto an end point (Hoppe 1996 discontinuity curves, meshoptimizer's half-edge rule for seam vertices), a seam
      vertex against an off-seam boundary vertex is refused (`refused_seam_place`); a wedge value that would flip a UV
      triangle falls back to the wedge's value at the kept, then the removed end (`flip_fallbacks`); UV stretch over
      `max_stretch` (soft cap 8) is priced in the cost (`seam_penalty * trace(Qa + Qb) * (slide_curve_tol * diag)^2` per unit
      of excess, `stretch_priced`), hard cap 100; UV flips stay refused. `junction_rule: "price"` (default) lets two
      junctions joined by a seam edge merge at one unit of that price (`junction_merges`), `"refuse"` is Hoppe's rule
      (`refused_junction`; the junction count then never drops and budgets stall); `seam_place: false` is a study switch
      (QEM placement). Texture quadric on (`uv_weight` 10), one pass. Measured (`out/seamstall_v02/`, 24 study cells):
      21/24 budgets within 2 % (main `slide` 16/24), 0 UV flips, 0 opened seams (CLI), no non-stalled cell's seam band more
      than 1 dB below main; it misses the lane's default bar (22/24; lantern@4 stops at 226 / 215 by the stall guard, the
      shuttle at 25,960 / 15,000 crushed), so it stays opt-in.
    - **`seam_mode: "slide"`** (FYM-A5 / FYM-A5v `95604d1`, opt-in; `"locked"` stays default and byte-identical, default flip = open owner question `FYM-OQ-17`): seam vertices may
      move ALONG their seam: a collapse of a seam edge goes to either end or to the quadric's minimum on the edge
      segment, and both sides' corner values at the new point are the two sides' values at the edge's ends interpolated
      with ONE parameter (no cross-seam bleed by construction). Junctions, seam ends, vertices on two seams, seam
      vertices on the mesh boundary and vertices whose two sides cannot be read within `uv_eps` stay where they are
      (their seam edges still collapse toward them, and an edge whose two ends are both fixed is refused); an edge with
      one end on a seam still snaps to the seam vertex; UV flips are refused and the stretch cap is `relax_max_stretch`.
      ONE pass (no staged relaxation), ordered by geometric QEM + `uv_weight` x the wedge texture quadrics (Garland &
      Heckbert 1998 5-D quadric over position and `s` x UV, one per wedge, `s = sqrt(3D area / UV area)`) + a seam
      penalty: a slide that moves an original seam vertex further than `slide_curve_tol` x bbox diagonal in 3D or
      `seam_uv_tol` in UV (either side, from that side's new seam polyline) costs `seam_penalty` x trace(Q) x tol^2 x
      (squared relative excess); beyond `relax_curve_tol` (3D, at least `slide_curve_tol`) or `seam_uv_cap` (UV, at
      least `seam_uv_tol`) it is refused. `seam_weight > 0` adds seam constraint planes to the geometric quadric
      (measured worse on the A5 set; off by default). Validated across the 24-cell textured study (8 public GLBs x
      25%/10%/4%, 6 views @ 768 px; pre-A6 `out/attrs_v04/`, post-A6 `out/attrs_v06/`, post-A8v `out/attrs_v07/validate/`): `0` UV flips and `0`
      opened seams on `24/24` cells; under default `normal_fix: "repair"` + `normals: "carry"` + `stall_guard: true` (`normal_weight: 0`), `slide` reaches **`7W/2T/15L`** vs Blender Decimate Collapse (`24.68` vs `26.71 dB`, up from `23.92` vs `26.67 dB` unguarded and A6 `refuse` `6W/3T/15L`, `23.88` vs `26.88 dB`, budgets `7/8, 5/8, 3/8`; opt-in `normals: "rederive"` unguarded reaches **`10W/2T/12L`**, `25.23` vs `26.67 dB`; opt-in FYM-A9/A9v `normal_weight: 0.03` unguarded reaches **`11W/1T/12L`**, `25.73` vs `26.67 dB` on the 24 study cells, `6W/5T/7L` vs weight `0` / `10W/0T/8L` vs Blender on 18 held-out cells, `FYM-OQ-20`). The report gains `seam_mode`,
      `seam_edges_shared_in/out` (seam edges whose two sides share one 3D edge), `boundary_loops_in/out` and
      `opened_seams` (seam edges no longer shared by two faces plus new boundary loops; `0` = no crack), in both modes.
    - **Report & recipe note**: stdout JSON includes `decimate[].budget_reached`, `decimate[].attributes`
      (`seam_mode`, `normal_creases`, `normal_crease_edges_in/out`, `locked_junctions`, `locked_junctions_lock`,
      `crease_collapses_along/across`, `seam_edges_in/out`, `seam_edges_shared_in/out`, `seam_length_in/out`, `seam_curves`,
      `boundary_loops_in/out`, `opened_seams`, `wedge_updates`, `refused_uv_flip`, `refused_uv_stretch`,
      `refused_normal_flip`, `normals_opposed_in/out`, `normal_fix`, `normals_repaired`, `normal_repair_collapses`,
      `normals`, `normals_rederived`, `normal_weight` (FYM-A9, omitted when `0`), `uv_flips_out` (`uv0` only), `uv_flips_out_sets` (FYM-A10: one count per carried extra UV set, `[i]` = `TEXCOORD_{i+1}`; absent without extra sets; the refusal checks stay on `uv0`), `stretch_p95`, `budget_reached`, `relaxed`,
      `passes[]` with per-pass `faces_removed` and refusal counts, `budget_message`, `stall_guard`, `stopped`), and `notes`. When `decimate.qem` runs under `run --attributes` without a preceding `clean.t210` step (and without explicit vertex-index `controls`), `run --attributes` automatically exact-welds 3D positions (`attrs::clean::weld_attrs(..., 0.0)`, leaving all per-corner wedge tables untouched) before `decimate.qem`, so seam-split glTF/GLB and multi-body OBJ inputs keep UV/normal/material seams welded in 3D instead of opening cracks (FYM-WT1v). Preceding `decimate.qem` with non-destructive weld-only `clean.t210` (`weld: 1e-7, min_escapes: 0,
      strip: false, strip_after_seal: false, repair_*: false, fix_*: false, seal: false, passes: 1`) remains byte-identical when sub-ulp tolerance welding is wanted rather than
      default T210 visibility-cull/hole-seal (which can drop open ground/post parts or add zero-UV hole caps). On
      `Asset`, `Asset::content_hash()` (and `surface_hash()`) folds attached non-empty `WedgeAttrs` tables into the
      FNV-1a hash while staying bit-identical to `Surface::content_hash()` when tables are absent or empty.
  - Carried: per-corner (wedge, corner id `3*f + c`) `uv0` (OBJ `vt` 2D truncated to `f32`; glTF `TEXCOORD_0` `VEC2`
    `f32` or normalized `u8`/`u16`), `normal` (OBJ `vn` `f32`; glTF `NORMAL` `VEC3` `f32` transformed by inverse
    transpose `(A^-1)^T` per node and renormalised, with identity transforms preserving exact bits; a mirrored node, negative determinant, also has its triangle winding reversed so the normals agree with the faces: the default loader does not do that), `color0` (glTF
    `COLOR_0` `VEC3`/`VEC4` `f32` or normalized `u8`/`u16` widened to `f32` RGBA), and per-face `material` assignment +
    `materials` table (OBJ `usemtl` names + `.mtl` `Kd` and verbatim `.mtl` statements; glTF primitive material names + `baseColorFactor` and verbatim glTF material/texture/image/sampler JSON, see below). Through
    `clean.t210` (and `attrs::clean::{weld_attrs, weld_grid_attrs, remove_unreferenced_attrs,
    split_pinch_vertices_attrs}`): exact face origins `(src_face, flipped)` are threaded through every pass; kept faces
    keep their corner values, orientation flips swap corners 1 and 2 in every wedge table and negate the carried normals of the flipped face (a reversed face keeps normals that agree with its winding), dropped/collapsed faces drop
    their 3 wedges and material entry, and vertex-only remaps / welds never merge corner values so UV seams survive.
    Hole-fill cap faces copy `uv0` and `color0` from the lowest-numbered kept face touching each corner vertex (new
    centroid vertices copy the first resolved corner of their own fill face in the pass that creates them; in a later
    `clean` pass a face made by an earlier pass is a kept face, so a vertex only those faces touch resolves to the
    lowest-numbered of them; no interpolation), set `normal` to the
    geometric face normal, and take the donor face's `material`. Writers emit `.obj` (`v`/`vt`/`vn`, triple-indexed
    faces, `usemtl` runs, `.mtl` with the input's statements, else stub `newmtl` + `Kd`) and `.glb` (one primitive per used material id; vertices
    deduplicated by `(position, uv0..uv3, normal, color0)` so UV/normal seams stay split). FYM-W1: `TEXCOORD_1`
    .. `TEXCOORD_3` (`uv_extra`, same accessor rules as `TEXCOORD_0`) are carried like `uv0` when every face carries
    them and every lower set is carried (glTF sets are contiguous): through `clean.t210` (copied, fill faces copy from
    the donor like `uv0`) and `decimate.qem` (interpolated per wedge like `uv0`; a discontinuity in ANY carried UV set,
    with the same `uv_eps`, is a seam and becomes a protected curve like a `uv0` seam; the UV flip / stretch checks
    stay on `uv0`). Cost of that rule: a model whose `TEXCOORD_1` has seams where `TEXCOORD_0` has none gets more
    protected curves, so it may stop above the face budget earlier (measured on the chair, see the hand-back of FYM-W1).
  - Materials, textures and images (FYM-W1 / FYM-W1v): with a glTF / GLB input the output GLB carries the input's
    `materials`, `textures`, `images` and `samplers` VERBATIM as JSON (no interpretation: every field, `extensions` and
    `extras` object is copied as-is, e.g. `KHR_texture_transform` inside a textureInfo, `KHR_materials_sheen` /
    `_clearcoat` / `_transmission` / ... blocks), compacted and re-indexed to the materials that actually survive on at
    least one output face: output material `k` is the `k`-th surviving material (first-use order), and only the
    textures / images / samplers a surviving written material references are written, in first-use order (a textureInfo
    is any key ending in `Texture` outside `"extras"` whose value is an object; a texture's images are its `source` and
    every `extensions.<EXT>.source`, deduplicated by input image index). `extensionsUsed` / `extensionsRequired` keep,
    in input order, the names still referenced by a written material, texture, image or sampler (plus any undeclared
    extension used in written JSON; dropped ones such as `KHR_lights_punctual` are listed in `notes`). Image bytes held
    in a bufferView are copied byte for byte into the output BIN chunk (new bufferView, 4-byte aligned, `mimeType`
    kept; zero unreferenced bufferViews left behind). Image URIs (FYM-W1v OQ1): `data:` URIs are kept as-is; for `.glb`
    outputs, external relative file URIs are **embedded into the GLB by default** (`SaveOptions::default()`, explicit
    synonym `--embed-images`: regular file, at most 1 GiB, `mimeType` from the image or PNG / JPEG / WebP / KTX2 magic
    bytes / file extension) so every `.glb` output is self-contained and always re-loadable by both fymesher and
    Blender regardless of output directory. Passing `--link-images` keeps relative image URIs in the `.glb` (rewritten
    relative to the output directory, percent-encoded) and **refuses** (exit 2, one-line error, nothing written) when
    the rewritten link would require a `..` component (`--embed-images` and `--link-images` conflict). `.gltf` +
    sidecar output (`--save x.gltf`) is NOT built and is refused with a one-line format error (`writers: .obj, .glb`).
    Input image URIs follow the buffer-URI rules: a scheme (`http:`, `file:`, ..., also percent-encoded), Windows drive
    (`C:...`, also percent-encoded), UNC / network path or backslash (`\\server\...`, `//...`), absolute path, `..`
    component (also percent-encoded), NUL or newline, or a symlink leaving the glTF file's directory at any hop (including
    symlinked directories, dangling symlinks, bounce-out-and-back chains, and trailing `/.`) is an exit-2 error
    (`image <i> uri '...' refused: ...`), as are invalid or dangling indices (image -> bufferView -> buffer span with checked arithmetic,
    texture -> image / sampler including extension `source`s, material textureInfo -> texture incl. negative or `>= 2^32`
    indices in extension slots); JSON nested deeper than 128 levels is refused by the JSON parser (`invalid JSON:
    recursion limit exceeded`). All loader checks and GLB image encoding run before any output directory or file is
    created on disk. A primitive without a material gets an empty material `{}` when other primitives have one (as
    before). Without `--attributes` nothing of this is read or written.
  - `TANGENT` is not carried: tangents go stale after any geometry change and glTF 2.0 says a reader computes
    MikkTSpace tangents when they are absent (Blender and the common engines do); an input with `TANGENT` gets a note.
    A `--tangents keep` for geometry-free recipes is NOT implemented (FYM-W1 open item).
  - OBJ materials (FYM-W1): the `.mtl` statements of each used material (everything after its `newmtl` line, comment
    and blank lines dropped; same library precedence as `Kd`) are written VERBATIM into the output `.mtl`; a texture
    statement (`map_*`, `bump`, `disp`, `decal`, `refl`, `norm`, matched ASCII case-insensitively and across `\` line
    continuations with the one shared operand parser) keeps its options and gets its file name rewritten relative to the
    output `.mtl`. FYM-A10 / FYM-A10v (GLM-R11 F1): a texture name must stay inside the OBJ's directory with the glTF
    image-URI rule: `..` components, absolute paths, URI schemes, UNC / Windows drive forms, a NUL or newline, or a path
    that leaves the directory through a symlink at any hop (including symlinked directories, dangling symlinks,
    bounce-out-and-back chains, and trailing `/.`; only `ENAMETOOLONG` on a leaf whose resolved prefix is already inside
    the directory counts as a missing file) are refused at load (one line, exit 2, nothing written), for every texture
    keyword and for `--embed-images`, `--link-images` and `.obj` outputs; `attrs::input_sidecars` likewise never opens
    or collects `mtllib` / texture / buffer / image paths outside the input's directory. Both sides of the containment
    test are canonical paths (FYM-E1): a symlink whose target is spelled through a symlinked ancestor of the input
    directory is accepted when its canonical path stays inside it; only a canonical path outside is refused. A material that
    no library defines keeps the stub (`Kd`). OBJ -> GLB maps `Kd` -> `baseColorFactor`, `d` (or `1 - Tr`) -> its
    alpha (`alphaMode: BLEND` below 1), `map_Kd` -> `baseColorTexture`, `Ke` / `map_Ke` -> `emissiveFactor` /
    `emissiveTexture`, `Pr` / `Pm` -> `roughnessFactor` / `metallicFactor` (`metallicFactor` 0 when the material has
    a `.mtl` block); NOT mapped (listed in `notes`): `map_Bump` / `bump` / `norm` (an OBJ bump map is a height map,
    not a glTF tangent-space normal map), `map_Ks`, `map_d`, `map_Pr`, `map_Pm`, `disp`, `refl`, `Ks`, `Ns`, `illum`.
    glTF -> OBJ writes the stub `.mtl` (name + `Kd`) as before.
  - OBJ material names (FYM-T38): the OBJ writer emits `usemtl` / `newmtl` names that are valid for the format and
    unique: every whitespace or control character, `#` (starts a comment in OBJ / MTL) and `\` (continues the line) becomes `_`
    (`Plane Material` -> `Plane_Material`, `a#b` -> `a_b`), an empty or
    missing name becomes `material_<i>` (`<i>` = the material's index in the table; `.glb` keeps the original names),
    and a name that is already taken gets `_<i>` appended (`_<i+1>`, ... until unique). Every renamed material is recorded in the
    stdout `notes` as `obj: material <i> renamed '<old>' -> '<new>'` (an unnamed material as `'<unnamed>'`), once per
    material and only when an `.obj` is written.
  - Noted / dropped (recorded in stdout JSON `notes` when triggered, never hidden):
    - `clean.t210` hole fills: the neighbour-copy policy is recorded whenever surviving fill faces exist; surviving
      hole-fill faces whose copied UVs produce a zero-area UV triangle (`area <= 1e-12`, e.g. centroid-fan caps and
      collinear-UV rims) are counted and recorded (`clean: <N> of <M> hole-fill face(s) have zero-area UV triangles
      (area <= 1e-12)`); isolated fill faces with no kept neighbour receive UV `(0,0)`, white colour, and material `0`
      and are counted in `notes`.
    - Loader / writer drops: `TEXCOORD_4+` / `COLOR_1+` (four UV sets and one colour set carried), a `TEXCOORD_n`
      above a set that is not carried (every dropped higher set is noted), and a `TEXCOORD_n` that only some primitives
      carry when a material of a primitive WITHOUT it samples set `n` or neither `n` nor any higher contiguous
      carryable set is sampled by any carrying material (FYM-W1 / FYM-W1v: when every set `0..=n` has no lacking-face
      material sampling it and `n` or a higher contiguous carryable set `hi >= n` is sampled by a carrying face's
      material, set `n` is kept with `(0, 0)` on the faces that lack it and a note, so contiguous sets like an
      unsampled `TEXCOORD_0` prefix reaching a sampled `TEXCOORD_1` stay valid without ever fabricating `(0, 0)` where
      a shader reads it; a material that samples a set the output does not carry is noted); any attribute table
      not present on every face (invariant I2: tables are never partial or fabricated); OBJ `vt` third component (2D
      UVs only) and OBJ 3-component per-vertex `v` colours (4-component `v` colours are an error); `color0` when saving
      to `.obj` (Wavefront OBJ has no standard per-corner colour table); `TANGENT` (see above); glTF material
      fields on an `.obj` output (stub `.mtl`); missing `.mtl`
      `Kd` colours (names and face assignments are still preserved); and `f64` OBJ `vt` precision beyond `f32` (matches
      glTF and Blender `f32` storage).
  - stdout JSON: `recipe`, `attributes`, `input`, `faces_in`, `faces`, `clean` (array of `{faces_in, faces_out,
    passes}`), `decimate` (array of `{faces_in, faces_out, target_faces, budget_reached, stopped, stop_cost, collapses,
    refused, attributes}`), `voxel` (only after `voxel.remesh`: array of `{faces_in, faces_out, cell, cell_clamped,
    source_faces, faces_synthesized, synthesized_share, transfer}`; since FYM-FIX312 an output face the visible set
    misses but the full input holds, e.g. a deep recess wall, takes the full input's attributes and only faces far from
    the FULL input are synthesized; `remesh.tri` adds a note when the output UV area is below 0.5 of the input's), `uv0`, `normal`, `color0`, `materials`, `notes`, `saved` (no `run.json` is written on this path).
- `load.weld`: `{"mode": "raw"}` | `{"mode": "exact"}` | `{"mode": "tol", "tol": 1e-5}` | `{"mode": "keep_faces", "tol": 0.0}`.
- `budget.tris` and each `budget.lods` entry are capped at `1 ..= 1e7` (`bounds::MAX_FACES`; `budget.lods` has at most
  16 entries, `bounds::MAX_LODS`).
- Recipe `id` and every step `id` must be non-empty and free of NUL or control characters.
- `steps[].do`: `"run"` (`id`, `module`, optional `params`, `inputs` map `slot -> step_id`, `ref` name `[a-z_]+` with
  `"source"` reserved) or `"save"` (relative `path` inside `-o <dir>`, optional `id`, `what` in `surface` (default) |
  `report[:step]` | `scores[:step]` | `visibility_glb[:step]` | `features[:step]` | `field_dirs[:step]` |
  `artefact:<name>`, optional `writer`).
  `"when"`, `"regions"` and `"choose"` parse in the schema and return a clear `Error::Recipe` pointing to lane L9.
- Save checks at plan time (before loading any mesh): no two `save` steps may target the same normalised path or paths
  where one is a prefix directory of the other (including a `quad.lod_dir` directory save and any child or nested path
  inside it, in either order, or under `run.json`); an explicit `writer` must match the path's file extension (e.g.
  `writer: "glb"` on `.obj` is refused); an unknown or unproduced `artefact:<name>`, or a polygon surface / artefact
  saved to an incompatible writer, is refused at plan time naming the compatible writer(s) (`quad.lod_dir`, `.json`, or
  `obj` / `glb`).
- Artefact staleness: saving an index-bearing artefact (`artefact:field_features`, `artefact:field_singularities`, or
  any artefact holding vertex / face / edge indices) after an intervening surface-replacing transform is refused at plan
  time as stale (with the same wording family as `features` and `field_dirs`); self-contained artefacts that do not
  index the main surface (reports such as `artefact:field_report`, working meshes `field_work` / `work`, and
  `quad_lod_dir`) stay allowed.
- Bindings (ROUTER_v02 1.3): an explicit `inputs` binding to a producer that a later transform made stale is an error;
  an unbound OPTIONAL slot whose only earlier producer is stale is left absent (`--explain` shows `<slot><-none`), e.g.
  `features -> topo.split_pinch -> decimate.qem` decimates WITHOUT creases; bind `creases` explicitly to get the error.
- `source` is pinned at the load when any `Metric` step runs after a transform without `--candidate` (also single-mesh
  metrics such as `metric.info`): the first transform then copies the loaded mesh once.

### Registered builtin modules (26) and writers (5)

| id | kind | wraps | inputs / provides | key bounded params |
|---|---|---|---|---|
| `analysis.visibility` | `Analysis` | `drivers::visibility` (`check_views` + `visibility_on_mesh`) | provides `Visibility`, `Measures` | `dirs` <= 4096 (even on sphere), `views` <= 4096, `eps` > 0 |
| `bake.maps` | `Transform` | `bake::bake_in_memory` + `bake::write_bake_output_dir` (FYM-BK3; surface unchanged) | optional `high` file path, optional `high_ref` pinned surface (`source`\|`high`), `bake` options | `bake.maps` subset, `bake.size` 16..=16384, `bake.tile_size` 32..=4096, `bake.margin_px` 0..=256, `bake.rays` 1..=1024, `bake.normal_y` `opengl`\|`directx`, `bake.backend` `auto`\|`cpu`\|`gpu`, `bake.cage` `survey`\|`auto`\|<float> |
| `clean.t210` | `Transform` | `clean::clean` | surface `Tri` -> `Tri` | `k1` 1..=4096, `k2`/`k3`/`seal_big_dirs` <= 4096, `passes`/`*_rounds` <= 1000, `seal_dp_max` <= 512, `min_escapes` 0..=1 |
| `cull.crumbs` | `Transform` | `multipart::drop_crumbs` | required `vis: Visibility`; `Tri` -> `Tri`; provides filtered `Visibility` | `target_faces` 1..=1e7, `min_component_tris` 1..=10000, `keep_largest` 1..=1024, `min_diag_edges`/`min_px` in 0..=1e6, `screen_px` in (0, 1e6] |
| `cull.hidden_components` | `Transform` | `multipart::cull_hidden_components` | required `vis: Visibility`; `Tri` -> `Tri`; provides filtered `Visibility` | `min_vis_area_share`/`face_vis_threshold` in 0..=1, `keep_largest` 1..=1024 |
| `decimate.qem` | `Transform` | `drivers::decimate` (`Plain` / `decimate_params`) | optional `creases: Features`; `Tri` -> `Tri` | `target_faces` >= 1, angles in 0..=180, `min_edge` >= 0 |
| `decimate.qem_multipart` | `Transform` | `multipart::decimate_multipart` | required `vis: Visibility`, optional `creases: Features`; `Tri` -> `Tri` | `target_faces` 1..=1e7, `min_component_tris` 1..=10000, `keep_largest` 1..=1024, angles in 0..=180, `w_floor` in 1e-6..=1.0, `0 <= vis_low < vis_high <= 1`, MP1: `part_fallback` (`none\|hull\|box`), `small_part_tris` 1..=10000, `part_min_px` >= 0, `proxy_budget_share` 0..=1, `proxy_max_tris` 12..=1000, `merge_tol_rel` 0..=0.01 |
| `decimate.qem_vis` | `Transform` | `decimate::try_decimate_detailed` + `modules::decimate_vis::visibility_weight` | required `vis: Visibility`, optional `creases: Features`; `Tri` -> `Tri` | `target_faces` >= 1, angles in 0..=180, `crease_weight`/`min_edge` >= 0, `w_floor` in 1e-6..=1.0, `0 <= vis_low < vis_high <= 1` |
| `decimate.work` | `Transform` | `drivers::decimate` (`Work`) | `Tri` -> `Tri` | `target_faces` >= 1, `cluster_hops`/`thin_chains`/`zone_rings`/`fair_params.*` <= 1000 |
| `features.dihedral` | `Analysis` | `features::detect_features` | provides `Features` | `angle_deg` in 0..=180 |
| `features.voting` | `Analysis` | `features::detect_features_voting` | provides `Features` | `rings` <= 32, angles in 0..=180, inline optional `guides` |
| `field.cross` | `Analysis` | `drivers::field::field_chain_ref` | optional `guides: Guides` (`use_guides_slot`); provides `CrossField` + artefacts `field_{features,singularities,report,work}` | `thin_bands` <= 1000, `feature_params.rings` <= 32, `params.*_iters/*_hops/*_smooth` <= 1000, `params.eps`/`curv_r0_rel` > 0 |
| `metric.dist` | `Metric` | `metrics::dense_distance` | `evaluate(ref, cand)` | `samples` 1..=5e7, `cand_frame.scale` != 0 |
| `metric.guide_check` | `Metric` | `quad::guided::check_lod` | `evaluate(surface, lod)` | `s0` in 1e-4..=1e6 x `bbox_diag`, `symmetry_asym_samples` <= 5e7 |
| `metric.info` | `Metric` | `topology_report` + `metrics::quality` | `evaluate(_, cand)` | none |
| `metric.mirror_asym` | `Metric` | `quad::guided::mirror_asymmetry` | `evaluate(_, cand)` | `axis` in `x\|y\|z`, `samples` 1..=5e7 |
| `metric.quality` | `Metric` | `metrics::distance` + `metrics::quality` | `evaluate(ref, cand)` | none |
| `quad.route_a` | `Transform` | `drivers::quad::run_route_a` (+ `run_route_a_with_work_ref`, `run_route_a_with_high_ref`) | optional `guides: Guides` (`use_guides_slot`), optional `ref:work` (`use_work_ref`), optional `ref:source\|high` (`high_ref`), optional `field: CrossField` + `features: Features` (`use_field_slot`); `Tri` -> `Poly` (LOD0) + artefacts `lod<k>`, `work`, `quad_lod_dir` | `budgets` 1..=16 entries each 1..=max(1e7, faces_in), `work_mode` in `s1b\|qem\|as_is`, `integer_solver` in `greedy\|flow` (default `greedy` = byte-identical legacy path), `flow.{max_cap_steps 1..=64, max_subdiv_steps/max_hole_edges 0..=64, flip_fix_iters/valence_iters 0..=1000, pos_anchor_weight (0,1e6], target_subdiv_rel 0..=10}`, `refit.rounds` <= 300, `close.max_cells_axis` 1..=640, `close.*_close` <= 16, `scale_ladder`/`walk_guards` <= 64 |
| `remesh.tri` | `Transform` | `drivers::remesh::remesh_budgeted_with_features` | optional `features: Features`, optional `guides: Guides` (`use_guides_slot`); `Tri` -> `Tri` | at most one of `target_{edge,faces,rel}`, `iterations`/`budget_iterations` <= 1000, `check_remesh_size` <= 1e7 est. faces, `smoothing` in 0..=1, `max_normal_turn_deg` in 0..=180, `min_angle_deg` in 0..=60 |
| `skin.outer` | `Transform` | `skin::outer_skin` (FYM-GM1b) | `Tri` -> `Tri` (opt-in) | `cut`, `drop_buried`, `max_components` <= 4096 |
| `skin.self_shell` | `Transform` | `self_shell::self_shell` (FYM-GM3q; class `double-shell-generated`) | `Tri` -> `Tri` (opt-in; components it cannot close stay unchanged) | `min_region_share` 0..=1 (default 0.01), `max_bridge_rel` 0..=0.5 (default 0.1), `max_loops` 2..=10000 (default 64) |
| `topo.drop_hidden` | `Transform` | `modules::topo::TopoDropHidden` | required `vis: Visibility`; `Tri` -> `Tri` | `threshold` in 0..=1, `drop_inner_only`, `min_component_faces` |
| `topo.split_pinch` | `Transform` | `TriMesh::split_pinch_vertices` (`tri_mut`) | `Tri` -> `Tri` (in place) | none |
| `uv.unwrap` | `Transform` | `uv::unwrap` + `uv::write_set` | surface `Tri` -> `Tri` (positions and triangles untouched; writes one UV set) | `set` 0..=1, `uv.texture_size` 16..=16384, `uv.margin_px` 0..=64, `uv.max_stretch` >= 1, `uv.max_charts` |
| `voxel.remesh` | `Transform` | `voxel::voxel_remesh` | `Tri` -> `Tri` | `target_faces` 4..=1e7 (excl. `cell` > 0), `oversample` 0.1..=64, `project_rounds` <= 1000, `vis_dirs` even 2..=4096, `min_cell_rel`/`max_cell_rel` in 1e-4..=0.5, `band` 1..=16. A budget missed because the cell was clamped to `min/max_cell_rel` says so in `stop_reason` (raise `max_cell_rel` or set `cell`). Under `run --attributes`, UVs / colours / normals / materials are transferred from the visible faces and faces without a direct source are counted (`docs/ATTRS_REBUILD.md`) |
| `weld.components` | `Transform` | `zip::zip_components` (FYM-GM1) | `Tri` -> `Tri` | `edge_ratio` in 0..=2, `max_gap_rel` in 0..=0.1, `rounds` 1..=64, `t_split` |

Registered writers (in CLI registration order): `obj` (`Writable::Tri`, `.obj`), `glb` (`Writable::Tri`, `.glb`),
`glb.visibility` (`Writable::Visibility`, `.glb`), `quad.lod_dir` (`Writable::Artefact`, directory layout `work_v01.glb`
+ `lod<k>_v01.glb` + `lod<k>_quads_v01.obj` + optional `lod<k>_guides_check_v01.json` / `lod<k>_seams_v01.json` +
`quad_report.json`, empty `extensions`).

Known limits of the L1b-4 modules (REV-FYM-L1b4):
- `remesh.tri` uses a bound `features` slot only when the remesher works on the bound surface itself; when its pinch
  split or pre-decimation (automatic when `target_faces` is set and the input has more than max(40 x target_faces,
  60000) faces; or an explicit `predecimate`) changes the vertex indices, it detects its own features and says so in
  the step's `warnings`.
- `field.cross` with `predecimate` solves the field on its pre-decimated working mesh (artefact `field_work`): the
  provided `CrossField` is per face of that mesh, not of the main surface. Only `field_dirs` saves read it today.
- After `quad.route_a` the main surface is a polygon mesh (LOD0): triangle-only steps after it fail when they run, and
  `save surface` has no polygon writer; write the LODs with `artefact:quad_lod_dir` + `writer: quad.lod_dir`.

### Visible folds (`decimate --guard-folds`)

Try this on a closed, outward-wound mesh when a low face budget exposes the backs of thin surfaces.
At 40,000 live faces or fewer, the guard rejects placements that increase the number of visible back-facing
samples across 14 orthographic views (80 × 80 each), including during stall recovery. A ray with more than
64 layers on either side of the comparison is ignored in both. Sampling cannot guarantee a fold-free mesh.
The extra checks take time and memory, may leave more faces than requested and can worsen the silhouette.
The flag is off by default, works with `--weights` and `--controls`, and conflicts with `--work` and `--keep-components`.

For measurable outputs up to 40,000 faces, `visible_backface_share` is the fraction of covered samples facing
away. By default it is reported only for closed inputs and nonzero shares; the flag includes zero and open
inputs too. At 1% or more on closed inputs the CLI warns on stderr without changing the exit code.

### L5a visibility-weighted QEM (`decimate.qem_vis`, `builtin:decimate-vis`)

- Core: `DecimateParams` gains `face_weights: Option<Vec<f32>>` (`>= 0`, finite, `len == n_faces`; scales each face's
  area-weighted plane quadric and its incident boundary/crease constraint planes with pure, scale-invariant
  Garland-Heckbert QEM placement) and `locked: Option<Vec<bool>>`
  (`len == n_verts`; locked vertices are never moved, never collapsed together, never pulled onto an open boundary, and
  never orphaned when their last incident triangle collapses). `None` for both (and `Some(vec![1.0; n_faces])`, or any
  uniform power-of-two scale) is
  byte-identical to `main`. `decimate::try_decimate` / `try_decimate_detailed` return `Err(Error::Invalid)` before doing
  any work when lengths or float values are invalid.
- Module `decimate.qem_vis` (`QemVisParams`): maps `vis.score[f]` (`0..=1`) from its required `vis: Visibility` slot
  (missing or stale `vis` is an `Error::Recipe` during planning, never an unweighted fallback) through a `C^1` cubic
  Hermite smoothstep ramp across `[vis_low, vis_high]` onto `[w_floor, 1.0]` (`w_floor = 0.125`, `vis_low = 0.02`,
  `vis_high = 0.25` by default). Its `Report` records `pred_err_sqrt_qem` (`sqrt(max_error)`), `pred_err_world` /
  `pred_err_rel_d` (trace-normalised distance estimate), `measured_collapse_disp_{max,max_rel_d,rms_rel_d}`, and
  `{hidden,ramp,visible}_faces_in` / `collapsed_*` / `kept_*`.
- Builtin recipe `builtin:decimate-vis` (alias `builtin:decimate_vis`): `analysis.visibility -> decimate.qem_vis -> save out.glb`,
  parameterised by `$budget.tris` (`fymesher run builtin:decimate-vis <in> -o <dir> --set budget.tris=N`).

### D2 guarded isotropic remesh (`remesh.tri` opt-in params, `builtin:remesh-budget`)

- Core: `IsotropicParams` gains `guarded: bool` (`false` default keeps legacy `remesh` and `builtin:remesh`
  byte-identical), `max_normal_turn_deg: f64` (`0..=180`, default `60.0`), and `min_angle_deg: f64` (`0..=60`,
  default `0.0`); `bounds::check_remesh_guarded_params` validates `smoothing` (`0..=1`), `max_normal_turn_deg`
  (`0..=180`), and `min_angle_deg` (`0..=60`, `bounds::MAX_REMESH_MIN_ANGLE_DEG`) with typed `Error::Invalid`.
  `Bvh::closest_oriented` and `Bvh::closest_segment_aligned` prevent thin-wall opposite-side and cross-chain snaps;
  `clean::repair_manifold` provides non-destructive manifold + orientation + degeneracy cleanup (`fix_nonmanifold` +
  area-majority BFS orientation + `sanitize` + `split_pinch_vertices`).
- Guarded Botsch-Kobbelt (`guarded: true`): interleaved splits (<= 2 sub-passes/iter), Dey-Edelsbrunner-Guha
  full link condition + boundary-pinch / tetrahedron / coincident-position / normal-flip / min-angle collapse guards
  with on-surface midpoint projection + endpoint fallback and `O(deg)` feature transfer, valence + Delaunay sliver
  flips, area-weighted tangential relaxation (Botsch et al. 2010 §6.6) with deterministic Gauss-Seidel backtracking,
  Nyquist + budget-capacity interior crease filtering, sub-resolution component retirement, shared original-surface
  BVH, warm-started bracketed Illinois/log-secant budget controller (clamped `[0.20 L0, 3.0 L0]`), and optional
  `qem_trim` + 2-round guarded polish.
- Module `remesh.tri` (`RemeshTriParams`) and `drivers::remesh::RemeshBudget` add opt-in `guarded`, `smoothing`,
  `max_normal_turn_deg`, `min_angle_deg`, `repair_input`, and `qem_trim` (all defaulted to legacy behaviour).
- Builtin recipe `builtin:remesh-budget` (alias `builtin:remesh_budget`): runs `remesh.tri` with `guarded: true`,
  `repair_input: true`, `qem_trim: true`, `features: "dihedral"`, `feature_angle: 40.0`, `iterations: 8`,
  `budget_iterations: 5`, `smoothing: 0.5`, `max_normal_turn_deg: 60.0`, `min_angle_deg: 5.0`, parameterised by
  `$budget.tris` (`fymesher run builtin:remesh-budget <in> -o <dir> --set budget.tris=N`).

### FYM-X2 native collapse controls (`decimate --controls`, `controls` module parameter)

One JSON document, the same for `fymesher decimate --controls <file>` and the `controls` parameter of `decimate.qem`,
`decimate.qem_vis` and `decimate.qem_multipart` (core: `fymesher_core::decimate_controls::DecimateControls`, set as
`DecimateParams::controls`):

```json
{"version": 1,
 "locked_vertices": [3, 17],
 "edge_cost": [[4, 5, 10.0], [8, 9, "inf"]],
 "protected_curves": [{"vertices": [10, 11, 12, 13], "closed": true, "corners": [12]}],
 "curve_tol": 0.001}
```

- The document must be a JSON **object**: a positional list (`[1, [0]]`), a string, a number or `null` is refused (it
  used to be accepted and filled with defaults); `version` (required, `1`); every other key optional; unknown keys
  are errors.
- `locked_vertices`: never moved, never removed (a collapse touching one keeps it at its exact position; an edge
  between two locked vertices never collapses; a locked interior vertex never takes a boundary vertex's place).
  Repeated ids are allowed.
- `edge_cost`: `[a, b, m]` with `(a, b)` an edge of the mesh and `m` a finite number `>= 0` or the string `"inf"` (JSON
  has no infinity): the collapse cost of the edge is multiplied by `m`; `"inf"` = the edge is protected **as an edge**: it never collapses itself, and no
  collapse that would merge it with another `inf` edge (`(a, x)` and `(b, x)` both `inf` for a collapse of `(a, b)`) or
  remove it from the faces is made, so every `inf` edge of the input is still an edge of the output (report:
  `inf_edges_out == inf_edges_in`). What is NOT guaranteed: its end points may slide (a neighbouring collapse moves
  or replaces an end point; its position follows the QEM placement); to keep an end point at its position, also list
  it in `locked_vertices` (or use `protected_curves` with `curve_tol 0`). The multiplier scales the QEM cost, so it cannot make a zero-cost (flat) collapse more expensive;
  the negative short-edge keys of `min_edge > 0` are not scaled. Multipliers follow collapses: an edge that moves keeps
  its multiplier; when two edges merge (`(a, x)` and `(b, x)` of a collapsed `(a, b)`) the result carries the larger
  one (an edge without an entry counts as 1). Reported errors / stats (`max_error`) stay the unscaled QEM error.
- `protected_curves`: polylines of vertex ids; consecutive vertices (and last-first for `closed: true`) must be mesh
  edges; no repeated vertex (a closed curve does not repeat its first vertex); `corners` must be curve vertices. Curve
  vertices never move. A curve vertex is removed only by a collapse onto a curve neighbour along the same curve, and
  only when every original curve vertex between the two remaining neighbours stays within `curve_tol x bbox_diag` of
  the new chord (point-to-segment distance; survivors are original vertices at their original positions); a closed
  curve keeps >= 3 vertices. An off-curve vertex may collapse onto a curve vertex (at the curve vertex's position); two
  curve vertices that are not consecutive on a common curve never merge. Open-curve end points, `corners` and vertices
  on more than one curve are locked.
- `curve_tol`: finite, `>= 0`, relative to the bounding-box diagonal of the mesh handed to the decimator (for
  `decimate.qem_multipart`: of the whole input; it is rescaled per component); required when `protected_curves` is not
  empty.
- Per-face weights (`--weights` `face_weights`, `decimate.qem_vis`) are unchanged and combine with the controls;
  `--weights` `locked` and `locked_vertices` are OR-ed.

**Vertex numbering (CLI `--weights` and `--controls`).** Both `fymesher decimate --weights` (`locked`,
`crease_edges`) and `fymesher decimate --controls` (`locked_vertices`, `edge_cost`, `protected_curves`) use ONE
implicit rule: **vertex ids are in the input file's 0-based vertex order**, mapped internally to the exact-welded mesh
(no pinch-vertex split runs when vertex-indexed inputs are present):

- **OBJ (`.obj`)**: 0-based order of `v` statements across the file (`0 .. n_v - 1`, i.e. 1-based OBJ `v` index minus
  1), independent of face traversal order (`tobj` reorders vertices internally by first use, which the CLI maps
  transparently back from file `v` order). `v x y z w` divides by `w` before matching exact duplicates.
- **glTF / GLB (`.gltf`, `.glb`)**: 0-based concatenation of the `POSITION` accessors of all loaded `TRIANGLES`
  primitives in scene-graph pre-order DFS (default scene if set, else all scenes in order; empty and non-`TRIANGLES`
  primitives skipped). For the common single-mesh, single-primitive glTF / GLB, this is simply the primitive's
  `POSITION` accessor order `0 .. count - 1`.
- **Welded-away exact duplicates**: if two referenced file vertices share bit-identical coordinates (after `-0.0 -> 0.0`
  canonicalization and glTF node transforms), `weld(0.0)` merges them into one surviving vertex and both file ids map
  to that surviving vertex (locking either locks it; an edge or curve connecting two copies of the same welded vertex
  is refused with exit 2; two `edge_cost` entries welding to the same edge are refused as duplicate).
- **Unreferenced file vertices** (a `v` line or `POSITION` entry used by no surviving triangle, **including one that
  duplicates the position of a referenced vertex**, in OBJ and GLB alike): still counted in the file's 0-based
  numbering (`--weights` `locked` has length `n_file` and allows `false` there), and any explicit reference
  (`locked[i] == true`, `locked_vertices`, `crease_edges`, `edge_cost`, `protected_curves`) is refused with exit 2
  (`not referenced by any face`); an unreferenced duplicate is never silently mapped to the welded vertex.
- **Face weights (`--weights` `face_weights`)**: index the loaded triangles `0 .. faces_in - 1` after polygon
  triangulation and exact-weld degenerate-triangle removal.
- **Router module steps (`fymesher run`)** (FYM-T38): the same file numbering applies, with one exact rule. The `controls`
  parameter of `decimate.qem`, `decimate.qem_vis` and `decimate.qem_multipart` may carry `"ids": "file"` or
  `"ids": "step"` (no other value; `decimate --controls` accepts only `"file"` or no key):
  - no `ids` key, or `"ids": "file"`: the ids are input-FILE ids. They are mapped through the file's vertex map (as the
    legacy path does) when the mesh handed to the step is exactly the exact-welded load of the input file (no earlier step
    changed it and `load.weld` is `exact`). If the mesh differs (an earlier step such as `clean.t210` changed it, or
    `load.weld` is `raw` / `tol` / `keep_faces`) the file ids no longer exist and the step is refused with exit 2 and the
    asset untouched: `decimate.qem: params: controls: vertex ids are input-file ids ... add "ids": "step" to the controls
    to index the mesh this step receives`;
  - `"ids": "step"`: the ids index the `TriMesh` handed to that module step (the numbering the step sees; no tool
    prints it), whatever came before. An asset without an input file (an in-memory mesh, library use) always uses this
    numbering, and `"ids": "file"` there is refused.

  Example (`clean.t210` runs first, so the marker is required):
  `{"do":"run","id":"decimate","module":"decimate.qem","params":{"target_faces":100,"controls":{"version":1,"ids":"step","locked_vertices":[3,17]}}}`.
  On any OBJ (first-use-ordered or reordered) and when no step changed the mesh, `--set decimate.controls=...` and
  `decimate --controls` lock the same vertices.

Example (OBJ with scrambled face order, an unreferenced `v` line at index 1, and a duplicate of index 4 at index 9):

```obj
v 0 0 0      # file id 0
v 99 99 99   # file id 1 (unreferenced -> error if locked; allowed as false in --weights locked)
v 1 0 0      # file id 2
v 2 0 0      # file id 3
v 3 0 0      # file id 4  <- lock with {"version":1,"locked_vertices":[4]}
v 0 1 0      # file id 5
v 1 1 0      # file id 6
v 2 1 0      # file id 7
v 3 1 0      # file id 8
v 3 0 0      # file id 9  <- exact duplicate of id 4; locking 9 also locks (3,0,0)
f 5 3 7
f 10 7 9
f 4 1 6
f 4 6 8
```

**Errors** (CLI: one `fymesher: --controls '<file>': ...` line, exit 2, no output written; modules: `Invalid` naming
`<module>: params: controls: <reason>`, the asset untouched; this includes the serde-level rejections: unknown key, wrong type, a list instead of an object): file missing / not a regular file / above 64 MiB; nesting deeper
than 8; invalid JSON (incl. a non-number multiplier other than `"inf"`, numbers out of f64 range, negative ids);
`version` not 1; any list above 2^24 entries (`decimate_controls::MAX_CONTROL_ENTRIES`; curve vertices and corners each
counted in total); an id out of range or not referenced by any face; a multiplier negative / NaN / `-inf`; an
`edge_cost` edge with equal ends, endpoints welding to the same position, not in the mesh, or listed twice (including
after exact weld); a curve with < 2 vertices (< 3 closed), a repeated vertex (including after exact weld), a corner not
on it, or a segment that is not an edge; `curve_tol` negative / non-finite, or missing with curves. Nothing is clamped.

**Report.** With controls the CLI JSON and the module detail carry `controls` (`decimate.qem_multipart`:
`report.controls`, summed over components): `locked_vertices`, `edge_cost_entries`, `curves`, `curve_vertices`,
`curve_vertices_out`, `inf_edges_in`, `inf_edges_out`, `curve_tol_abs`, `curve_collapses`, `refused_edge_inf`, `refused_inf_merge`, `refused_curve`,
`refused_curve_tol`, `stalled_locked`, `stalled_edge_inf`, `stalled_curve`, `budget_reached`, `lower_bound_faces`, `message`. An
unreachable budget follows the existing stalled-QEM convention: `stats.faces_out > target_faces`, the best
feasible mesh written (exit 0 when `faces_out` is within the command's tolerance, `decimate` 10 %, `run` the recipe's; else exit 4 since FYM-BH1, `--allow-over-budget`: exit 0; see "FYM-BH1" below); with controls `budget_reached: false`, the `message` (printed as a `note:` on stderr by `fymesher decimate` only; through `fymesher run` it is in `run.json`, step detail `controls.message`, and no `note:` line is printed: a module library does not write to stderr) and
`lower_bound_faces`, a bound implied by the locked vertices `L` (used by faces) and the input's Euler characteristic
`chi`: `max(0, 2 L - 2 chi)` on a closed input, `max(0, L - 2 chi)` with boundaries; `null` when it does not hold
(non-edge-manifold input, a boundary vertex with other than 2 boundary edges, or topology-changing stall recovery on).

**Module specifics.** `controls` is not in the default params (absent = byte-identical, canonical JSON and hashes of
existing recipes unchanged) and not in `params_doc` (the Blender node generator does not show it yet).
`decimate.qem` with controls runs plain QEM with its scalar params (no pinch split, bound `creases` honoured).
`decimate.qem_multipart`: controls are mapped into each component; a component holding a locked vertex or a protected
curve is never retired (it gets its floor budget instead); the final budget-trim pass re-decimates slack components
from the original input component so `face_weights`, `crease_edges`, and `controls` are all preserved.

### FYM-D1 multi-part game-prop decimation (`cull.hidden_components`, `cull.crumbs`, `decimate.qem_multipart`, `builtin:game-multipart`)

- Core (`fymesher_core::decimate`): `DecimateDetail` records per-reason collapse refusal counts (`RefusalCounts`:
  `nonmanifold_edge`, `locked`, `link_condition`, `boundary_pinch`, `degenerate_face`, `normal_flip`, `min_angle`)
  for strict pass 1 (`refusals`), surviving live edges at a pass-1 stall (`stalled_edges`), recovery refusals
  (`recovery_refusals`), and per-stage collapse counts (`stage_collapses: [pass1, pass2, pass3, pass4]`), without
  altering `DecimateStats` JSON. `DecimateParams` adds opt-in `stall_recovery: bool` (default `false`: byte-identical
  to main), `stall_max_normal_turn_deg: f64` (`0..=180`, default `89.0`), and `stall_allow_topology_change: bool`
  (default `true`). When `stall_recovery` is enabled and strict pass 1 stalls above `target_faces`, pass 2 stays
  manifold-preserving while relaxing normal turn to `stall_max_normal_turn_deg`, trying all QEM candidate placements
  `[opt, pa, pb, mid]` in ascending quadric cost order, and using Garland-Heckbert (1997) §4 boundary quadrics
  instead of hard-locking boundary-interior edges; pass 3 (if still stalled) applies Garland-Heckbert (1997) /
  Popovic-Hoppe (1997) topology-simplifying contraction (closing 3-edge holes, pinching narrow handles/vents,
  collapsing non-manifold edges, removing folded/duplicate triangles) while forbidding normal inversion; pass 4 is a
  non-degenerate last resort. Drift limit (FYM-FIX295): every recovery pass refuses a placement that would take a
  closed, not flat component below `RECOVERY_MIN_VOLUME_RATIO` (0.80) of its signed volume at recovery start (so a
  closed component is not deleted either; `DecimateParams::stall_min_volume_ratio`, `0.0` = off); the run stops above its budget when nothing else is legal. When the
  recovery ran, `DecimateStats` has `recovery: {collapses, refused_volume_drift, min_volume_ratio}` (absent otherwise);
  the `decimate.qem_multipart` report has the same key, summed over its parts.
- Core (`fymesher_core::multipart`) & modules:
  - `cull.hidden_components` (`CullHiddenParams`): drops non-protected edge-connected components whose visible area
    share (`area(score >= face_vis_threshold) / area`, default `face_vis_threshold = 0.05`) is `< min_vis_area_share`
    (default `0.15`), keeping partly visible components whole and protecting the top `keep_largest` (default `1`,
    bounded `1..=1024`). Forwards filtered `Analysis::Visibility` to downstream steps.
  - `cull.crumbs` (`DropCrumbsParams`): drops non-protected islands whose bounding-box diagonal falls below
    `max(min_diag_edges * L_target, (min_px / screen_px) * D)` (`min_diag_edges = 0.75`, `L_target = sqrt(4 A_vis /
    (sqrt(3) * target_faces))`), but this diagonal floor applies only when the input has MORE faces than
    `target_faces` or `min_px > 0` (an input already within budget keeps its small islands; the report still prints
    `diag_floor` and `dropped_by_diag` is 0), or whose proportional visible-area budget share falls below the tetra-class floor
    `min_component_tris` (default `6`, bounded `1..=10000`), never dropping the top `keep_largest`. Forwards filtered
    `Analysis::Visibility`.
  - `decimate.qem_multipart` (`QemMultipartParams`): splits `target_faces` across surviving components by visible area
    via exact capped water-filling with largest-remainder rounding and per-component floor `min_component_tris`, runs
    per-component visibility-weighted QEM (`w_floor = 0.125`) with `stall_recovery: true` in parallel via Rayon in
    deterministic component order, and rolls any small per-component rounding surplus into the largest-visible-area
    anchor component. Non-stalling single-component inputs take the direct path and reproduce `decimate.qem_vis`
    byte-for-byte.
- Builtin recipe `builtin:game-multipart` (alias `builtin:game_multipart`):
  `topo.split_pinch -> analysis.visibility -> cull.hidden_components -> cull.crumbs -> decimate.qem_multipart -> save out.glb`,
  parameterised by `$budget.tris` (`fymesher run builtin:game-multipart <in> -o <dir> --set budget.tris=N`). Running
  `topo.split_pinch` first separates pinch-attached hidden interior parts (e.g. engine pistons/cranks) before
  visibility culling while remaining a no-op on manifold single-part inputs.

### FYM-MP1 / FYM-MP1v additions (2026-12-12): multi-part small-part plan, cross-part weld, and router visible-area guard

- **`decimate.qem_multipart` parameters (default off = byte-identical geometry; always serialised in canonical JSON / `Params::hash()`):**
  - `part_fallback`: `"none"` (default) | `"hull"` | `"box"` — parts whose visible-area budget share (`target_faces * vis_area / total_vis_area`) is below `small_part_tris` (`1..=10000`, default `24`) leave the floor-based allocation (minimum 0): hidden parts and parts whose bounding-box diagonal is `< part_min_px` pixels at 512 px (`>= 0`, default `0.0` = off) are dropped; remaining small visible parts become their convex hull (`part_proxy::convex_hull`, when `<= proxy_max_tris` faces, `12..=1000`, default `12`) or a PCA-oriented 12-triangle box (`part_proxy::oriented_box`) while stand-ins fit within `proxy_budget_share` (`0..=1`, default `0.5`) of `target_faces`, and the rest are dropped. `keep_largest` parts and parts holding `controls` are never touched.
  - `merge_tol_rel` (`0..=0.01`, default `0.0`): weld vertices across touching parts within `merge_tol_rel * bbox_diag` before component analysis so collapses can cross part boundaries (refused with `controls` or bound `creases`).
  - `stall_guard` (FYM-T42, opt-in; absent / `false` = off, byte-identical to before; `true` = the FYM-E1 defaults or an object with any of `k`, `window`, `refused_share`, `max_error`, `min_error`, `consecutive`, validated like `decimate.qem`): the QEM error bound of FYM-E1 for every component's strict loop. A component the bound stops above its budget keeps its faces (`error_bound`); its overshoot is not charged to the budget balancing (the anchor component is not shrunk to make up for it, the slack trim ignores it), so the total can end above `target_faces`. Report fields, only with the key on and only when non-trivial: `components_stopped_error_bound`, `stopped` (`"error_bound"`), `budget_reached` (`faces_out <= target_faces`); `fymesher run` prints `decimate: stopped at N faces (target T): error bound (K component(s))` on stderr, exit code unchanged.
  - Report: `parts` (`Vec<PartReport>`: `component`, `faces_in`, `vis_area_share_of_model`, `action` in `decimated|untouched|hull|box|dropped_hidden|dropped_px|dropped_budget|retired_floor`, `faces_out`; omitted when inactive) and `welded_vertices` (omitted when 0). Module report counts `parts_*` and `welded_vertices` appear only when active.
  - Recipes: `recipes/game/multipart_coverage.json`, `multipart_merge.json`, `multipart_hull_fallback.json`, `thin_shell_tight.json`; tree leaves in `recipes/tree/multipart_tree.json`.
- **Router area & comparator-absent guards (`scripts/bench/score.py` + `scripts/router/route.py`):**
  - `score.area_ratio_visible(row, selfrow) = area_ratio * (1 - hidden_area_share_out) / (1 - hidden_area_share_in)` (exact over all faces via `face_visibility` with fixed `VisParams::default()` — invariant to `bench-score --samples` 50k vs 200k; returns `None` when any input is missing/non-finite/out of domain, causing callers to fall back to total `area_ratio`). `score.win()` comparative rule is unchanged.
  - `route.guard_reasons` enforces `area_ratio_visible` in `[AREA_RATIO_MIN_FACTOR=0.80, AREA_RATIO_MAX_FACTOR=1.25]`, total `area_ratio <= 1.25`, and `hidden_area_share <= hidden_in + HIDDEN_DELTA (0.05)` (falling back to `area_ratio` in `[0.80, 1.25]` when visibility is absent). When the `builtin:decimate` comparator is absent (`comparator=None`), input-anchored `pinch_vertices <= in`, `components_out <= in`, `haus_vis <= ABS_HAUS_VIS_CAP (0.12)`, and `sil_iou_min >= ABS_SIL_IOU_MIN_FLOOR (0.65)` stay active so collapsed/crushed parts cannot slip through (GLM-R8 F3); FYM-RT5 adds `score.abs_selfcheck_guard_reasons`: `back_facing_vis_share <= in + ABS_BACK_FACING_DELTA (0.20)` and the uniform-error check (reject when `normal_dev_vis_deg > 15` and `haus_vis < 5 * mean_vis`: vertex noise).

### FYM-UV1 (2026-12-14): automatic UV unwrap (`fymesher uv`, module `uv.unwrap`, `fymesher_core::uv`)
Design, sources and measurements: docs/design/UV_UNWRAP_v01.md. No baking: UVs only.

- **CLI**: `fymesher uv <in> -o <out.glb|out.obj> [--set 0|1] [--texture-size N] [--margin-px M] [--max-stretch S]
  [--max-charts K] [--params JSON] [--link-images]`. Loads with the attribute loader (`run --attributes`'s), writes the
  new UVs into set 0 (`TEXCOORD_0` / OBJ `vt`, replaced) or set 1 (`TEXCOORD_1`, `.glb` only, needs an input set 0;
  without `--set` see "`uv` UV set (FYM-FIX326)" above;
  set 0 is untouched). Positions and triangles are written unchanged (a closed input stays closed in 3D: seams
  only split UV wedges); normals, colours, materials, textures and the other UV sets pass through. Defaults:
  `--texture-size 1024 --margin-px 4 --max-stretch 1.1 --max-charts 0` (0 = no cap). `--params` takes the whole
  `UvParams` JSON (`merge_stretch` 1.02, `arap_iters` 12, `merge_passes` 12, `seg`: `max_cost` 2, `normal_deviation_weight`
  2, `roundness_weight` 0.01, `straightness_weight` 6, `normal_seam_weight` 4, `seam_deg` 40, `max_normal_deg` 75,
  `max_chart_area` 0); the flags override their fields. Prints one JSON object: `report` (charts, single_tri_charts,
  splits, merges, stretch_l2 / stretch_linf (Sander 2001), utilisation, texels_per_unit, flipped, overlapping,
  out_of_bounds, ...), `unwrap_seconds`, `seconds`, `peak_rss_mb`, `notes`. Exit 2 with one stderr line on bad input,
  `--set 1` with an `.obj` output or without an input set 0, or `uv: ...` when the guarantees cannot be met.
- **Guarantees** (checked on the written values; else the typed error `Error::Uv`): 0 flipped UV triangles (exact signed
  area < 0 since FYM-UV5, including 3D-degenerate faces whose count `area <= 1e-12 * bbox_diag^2` is reported as
  `degenerate_faces` since FYM-F1), 0 overlapping triangle pairs (exact `i128` 6-edge separating-axis test on the `2^-24`
  grid since FYM-UV5 / FYM-UV5v; touching does not count), every UV in [0, 1]^2, every chart edge-connected and a
  topological disk.
  UVs are multiples of 2^-24, so the glTF `1 - v` values are exact too. Deterministic: equal bytes for any thread count.
- **Router**: module `uv.unwrap` (kind transform, surface unchanged, determinism exact), params
  `{"set": 0, "uv": {UvParams}}`; it sets the asset's wedge attributes (V up). `fymesher run --attributes` accepts
  `uv.unwrap` run steps next to `clean.t210` / `decimate.qem` (V flipped for `.glb` saves), so a recipe can end with
  `{"do": "run", "id": "uv", "module": "uv.unwrap"}` followed by a `save` step (recipe `load.weld` must be raw or, since FYM-IO1, exact).
- **Core**: `fymesher_core::uv::{unwrap, UvParams, SegParams, UvOut, UvReport, write_set, VConvention}`.
- **Harness arm**: scripts/uv/methods.py `fymesher-uv` (needs `$FYMESHER_BIN`).

### FYM-UV2 (2026-12-14): unwrapper second pass (chart borders, Linf bound, packing)
Design, sources and measurements: docs/design/UV_UNWRAP_v01.md section 5. Changes the output of `fymesher uv` and
`uv.unwrap` only (new defaults, chosen on a DEV half and checked on a held-out half of 28 meshes); no other command.

- **CLI**: new flag `--max-stretch-linf L` (>= 1, or 0 = off; default 1.1): a chart whose worst triangle stretch
  (Sander 2001 Linf, the larger singular value of the map UV -> surface, UV area = surface area) exceeds `L` is split
  and redone, and a merge whose union exceeds it is refused. Without the flag the `--params` value (or the default) holds.
- **`UvParams` (JSON via `--params` / module `uv.unwrap`)**: `max_stretch_linf` (default 1.1); `border`:
  `reroute` (default true: chart borders re-routed by shortest paths between chart corners, Sander et al. 2003),
  `on_segments` (true: on the segmentation's charts), `on_final` (true: on the final charts, kept only when both
  charts re-flatten validly with no growth of their area-weighted L2 or worst-triangle stretch), `band_rings` (3,
  0..=64), `feature_weight` (1; edge cost = length x (1 + w x (1 - feature strength))), `passes` (2, 0..=100),
  `merge_straightness_weight` (0 = off; ranks merges of crooked shared borders first); `pack`: `rotations` (4: 0 /
  90 / 180 / 270 degrees; 2 = UV1), `order_by_height` (false; true = xatlas order: height, then area).
  UV1 behaviour: `--max-stretch-linf 0 --params '{"border":{"reroute":false},"pack":{"rotations":2}}'`.
- **Report**: `reroutes` (borders re-routed; omitted when 0).
- **Harness**: scripts/uv/methods.py arm `fymesher-uv` passes `$FYMESHER_UV_ARGS` (shell-quoted) to the CLI.

### FYM-GM1 additions (2026-12-13): `weld.components` and the opt-in recipe `recipes/gallery/generated_consolidate.json`

- **`weld.components`** (`zip::zip_components`, `ZipParams`, opt-in; no default path or builtin recipe runs it): zips the
  open borders of patches that belong to one surface (generated meshes split one surface into colour / material patches).
  Method: border zippering after Turk and Levoy 1994 ("Zippered polygon meshes from range images"), clip-free: (0) exact
  weld of duplicate positions, then per round (at most `rounds`): mutual-nearest boundary vertex pairs within
  `min(tol(u), tol(v))` are welded to their mean, `tol(v) = edge_ratio x shortest boundary edge at v`, capped at
  `max_gap_rel x bbox diagonal`; vertices that share an edge never weld; with `t_split` an unmatched boundary vertex
  within `tol` of another boundary edge (projection parameter in 0.02..=0.98) splits that edge's face (fan from the
  opposite corner, the T-junction removal step); faces made degenerate or duplicate by a weld are dropped. Interior
  vertices never move. Params: `edge_ratio` (0.5), `max_gap_rel` (0.01), `rounds` (4), `t_split` (true).
- **Report** (`ZipReport`, the module's `detail`; counts / quality copy the main fields): `before` / `after`
  (`faces`, `boundary_edges`, `boundary_loops`, `nonmanifold_edges`, `components`), `exact_welded`, `vertex_pairs`,
  `t_splits`, `gaps_bridged` (welds or splits over a non-zero distance), `max_snap` / `max_snap_rel` (largest vertex
  move, mesh units / share of the diagonal), `dropped_degenerate`, `dropped_duplicate`, `rounds`.
- **Attributes:** `fymesher run --attributes` accepts `weld.components` steps: every output face keeps its source face
  and per-corner barycentric weights (`ZipFace`), `zip::carry_attrs` mixes the corner tables by those weights (a weight
  of exactly 1 copies the value bit for bit), so a colour border becomes an interior attribute seam with each side's
  colours / UVs / material kept. The `--attributes` JSON gains a `weld_components` array only when such a step ran.
- **Recipe** `recipes/gallery/generated_consolidate.json` (opt-in): load raw -> `weld.components` -> `clean.t210`
  (hidden inner walls dropped, open loops sealed by its bounded fill) -> save `consolidated.glb`. Not built (named, not
  in this recipe): an outer skin by generalized winding number for interpenetrating closed parts (docs/PAPERS.md 26-27).

### FYM-GM1b additions (2026-12-14): `skin.outer`, the zipper's clip step, `clean.t210` `keep_closed`

- **`skin.outer`** (`skin::outer_skin`, `SkinParams`, opt-in): ONE closed outer skin for closed interpenetrating parts.
  Candidates: vertex-connected components (exact position weld) that are closed, edge-manifold, consistently oriented and
  of positive volume; open sheets, non-manifold and inverted parts are left as they are. Cuts: triangle-triangle
  intersection by exact `orient3d` predicates (crate `robust` 1.2, MIT OR Apache-2.0) in the edge-face formulation of
  Zhou, Grinspun, Zorin, Jacobson 2016; cut faces re-triangulated by a constrained Delaunay triangulation (crate `spade`
  2.15, MIT OR Apache-2.0); patches classified by the generalized winding number (Jacobson, Kavan, Sorkine-Hornung 2013):
  a union keeps faces with winding < 1/2; a solid fully inside another is dropped; several solids: pairwise inside each
  cluster of overlapping boxes; degenerate contact: re-tried after a tiny generic translation (1e-9..1e-5 of the
  diagonal), else the pair stays separate (`failed_pairs`). Params: `cut` (true), `drop_buried` (true),
  `max_components` (4096). Report (`SkinReport`): `components_in/out`, `closed_components`, `open_components`,
  `inverted_components`, `merged`, `buried_dropped`, `failed_pairs`, `failed_reasons`, `perturbed_pairs`,
  `max_perturb_rel`, `faces_cut`, `faces_new`, `faces_dropped`, `intersection_points`, `watertight_in/out`,
  `boundary_edges_out`, `nonmanifold_edges_out`. Original faces outside are kept bit for bit; cut faces carry their
  source face's attributes (`attrs::outer::outer_skin_attrs`, FYM-A14: `zip::carry_attrs` plus interpolated skin weights)
  under `--attributes`.
- **`weld.components` param `clip`** (default true): Turk and Levoy 1994's removal of redundant triangles before the
  zipper: a border face of an open component whose three vertices lie within `min(longest edge, max_gap_rel x diag)`
  of the interior of another open component (or strictly inside one of its border faces) and BEHIND it (inner side of
  that face's normal; exactly coincident layers: the higher component id) is removed, in rounds from the border inward
  (at most 256 rounds, at most 4096 components); report field `clipped_faces`. `clip: false` = FYM-GM1 behaviour.
- **`clean.t210` param `keep_closed`** (default false; not written to the report's `params` when off, so default
  reports are byte-identical): after the passes, `clean::restore_closing_regions` puts dropped input faces back, region
  by region (edge-connected dropped faces), flooding face by face from the output's open loops: a face goes in when no
  edge gets a third face and it is oriented consistently with the faces already there (reversed when they all run the
  same way); a region is kept when it closes loop edges and leaves at most 5 % as many new open edges, else it is
  rolled back. If open edges remain, one seal-only pass (every face kept, no strip / repairs) runs. The report gains
  `keep_closed` (`KeepClosedStats`: `input_watertight`, `boundary_edges_before/after`, `loops_before/after`,
  `restored_regions`, `flipped_regions`, `restored_faces`, `refused_regions`, `output_watertight`,
  `seal_pass_boundary_edges`) and the module's counts gain `input_watertight`, `output_watertight`,
  `open_loops_final`, `keep_closed_restored_regions/faces`, `keep_closed_refused_regions`; `boundary_edges_final` is
  then the count after the restore.
- **Recipe** `recipes/gallery/generated_consolidate.json` now: load raw -> `weld.components` -> `skin.outer` ->
  `clean.t210` `{"keep_closed": true}` -> save `consolidated.glb`.

### FYM-H1 additions (2026-12-14): `clean.t210` param `fill` (hole fills that are not slivers)

`fill` (string, default `"minimal"`): what happens to the patches the seal makes. Design + sources:
`docs/design/HOLE_FILL_v01.md`.

| value | what the seal's fill patches get |
|---|---|
| `minimal` | Liepa 2003 min-weight triangulation as before (default; reports and meshes byte-identical to before FYM-H1) |
| `refine` | + Liepa 2003 refinement: split fill triangles until their edges match the loop's density (sigma = mean kept edge length, alpha = sqrt 2), circumsphere edge relaxation; collinear slit loops are zipped (Borodin et al. 2002) |
| `fair` | + Liepa 2003 fairing: interior fill vertices solve U^2 = 0 (uniform umbrella, the loop vertices' whole one-ring included) by faer sparse Cholesky (CG fallback); a patch whose fairing adds a fold (two adjacent faces > 120 degrees apart) or adds a non-adjacent triangle-triangle intersection against kept or fill faces (local BVH pierce guard, FYM-H1v) goes back to its refined positions |

Accepted wherever the clean params are: `fymesher clean --params '{"fill": "fair"}'`, a recipe step
`{"do": "run", "module": "clean.t210", "params": {"fill": "refine"}}`. Any other value is an error (`clean.t210: params: fill must be
one of minimal, refine, fair, got '<v>'`; CLI `clean`: `--params: fill must be ...`). Bounds: at most 200,000 new
vertices per hole and 5,000,000 per pass (`bounds::MAX_FILL_NEW_VERTS_PER_HOLE`, `MAX_FILL_NEW_VERTS`).

Refinement and fairing run ONCE, after the last pass, on every fill face that survived the passes (the passes
themselves seal exactly as with `minimal`, plus the slit zip): the topology the seal reached is kept.

Report (only when `fill` is not `minimal`; default reports unchanged): `params.fill`; top-level `fill` =
{`mode`, `patches`, `fill_faces_in`, `fill_faces`, `fill_vertices`, `refine_new_vertices`, `relax_swaps`,
`capped_patches`, `faired_vertices`, `cg_iters`, `cg_rel_residual`, `solver`, `fair_reverted_patches`};
`seal.zipped_slits` and `seal.slit_zip_failed` when > 0; a slit the zip refuses is an open loop with reason
`slit_unzipped`.

With `--attributes` (`run ... --attributes`) and `fill` refine / fair: fill corners on interior fill vertices get the
harmonic interpolation of the loop's donor uv0 / extra UVs / colour0 (instead of a copied corner), and all fill faces
of one patch take the patch's dominant donor material. Loop corners keep the donor rule of FYM-A2.

### FYM-GM2 additions (2026-12-14): opt-in recipe `recipes/gallery/generated_consolidate_quad.json`

- **Why** (measured, `docs/research/QUADS_AFTER_CONSOLIDATION_v01.md`): `quad`'s S1c handle closing (`close`, mode
  `auto`) fires on any input with open boundary edges, or by the budget-aware genus trigger (`(|chi - 2 c| / 2) x
  close.tris_per_handle > smallest budget`). A raw generated mesh usually has a few open edges, so S1c voxel-closes its
  sub-quad tunnels; `generated_consolidate.json` seals those edges, the genus trigger stays off (harp: 30 handles x 40 <
  5,000), and the tunnels reach the cross field.
- **Recipe** `recipes/gallery/generated_consolidate_quad.json` (opt-in, no Rust change): load raw -> `weld.components`
  -> `skin.outer` -> `clean.t210` `{"keep_closed": true}` -> save `consolidated.glb` -> `quad.route_a`
  `{"budgets": ["$budget.tris"], "close": {"tris_per_handle": 0}}` (the plain genus trigger: S1c runs when the
  consolidated skin has more than 3 handles) -> save `quad/` (`quad.lod_dir`). Budget: `"budget": {"tris": 5000}`;
  other budgets: `--set quad.budgets=[N]`. The same trigger on the CLI: `fymesher quad in.glb --out d --budgets N
  --params '{"close":{"tris_per_handle":0}}'`.
- **Test** `scripts/quads_after_consolidation/test_gm2_recipe.py` (repo-root pytest): a closed genus-4 plate with
  sub-quad holes at 500 triangles: default `quad` leaves S1c off, the recipe runs it and raises chi.

### FYM-A11 additions (2026-12-14): `clean.t210` `cut_nonmanifold`, on by default under `run --attributes`

- **`clean.t210` param `cut_nonmanifold`** (default false; not written to the report's `params` when off): before the
  passes, `clean::cut_nonmanifold` (Gueziec et al. 2001 cutting) drops same-winding duplicate faces once and cuts every
  edge with 3+ faces of the welded input: faces sorted by angle around the edge, a face running b->a paired with the next
  unmatched face counter-clockwise running a->b; end vertices split per fan (copies at the same position). Every face
  keeps its index order and corners. With the switch the manifold sanitize drops fill faces only and opposite-winding
  duplicate pairs are kept, so an edge the cut cannot resolve stays non-manifold instead of being opened (exception to
  "0 non-manifold edges" in the module doc). Report: `nonmanifold_cut` (`NonmanifoldCutStats`:
  `nonmanifold_edges_in`, `same_winding_duplicates_dropped`, `opposite_duplicate_pairs`, `edges_paired`,
  `edges_unpaired`, `vertices_split`, `nonmanifold_edges_after`, `reasons {odd, unmatched, degenerate, nested}`);
  module counts `nonmanifold_edges_in`, `nonmanifold_edges_cut`, `nonmanifold_edges_unpaired`,
  `nonmanifold_vertices_split`.
- **`run --attributes`**: a `clean.t210` step whose params do not name `cut_nonmanifold` runs with it ON (except when
  `clean.close` is `"outer"` or `"force"`, where `cut_nonmanifold` stays OFF unless explicitly set; see `## FYM-C2`);
  the step's entry in the `clean` array gains `nonmanifold_cut` only when the welded input had a non-manifold edge or a
  doubled face (manifold inputs: same bytes as `cut_nonmanifold: false`).
- **`decimate.qem` attribute report** (only when the budget is NOT reached): `stall_refusals` (core refusal counts of the
  run), `stall_edges` (each live output edge by the first core rule that blocks it), `stall_edges_core_legal`,
  `stall_edges_live`.

### FYM-A12 additions (2026-12-14): the multi-part chain under `run --attributes` + recipe `recipes/attrs/game_multipart_attrs.json`

- **`run --attributes` accepts** `topo.split_pinch`, `analysis.visibility`, `cull.hidden_components`, `cull.crumbs` and
  `decimate.qem_multipart` steps (besides `clean.t210`, `weld.components`, `skin.outer`, `decimate.qem`). Their only input
  slot is `vis` (`inputs: {"vis": "<step id>"}`: an `analysis.visibility` step or a cull step after it; a `vis` computed
  before the mesh changed is refused as stale). `$budget.tris` references are substituted. The first of these steps
  exact-welds positions when no `clean.t210` ran before (as `decimate.qem` does), so components are pieces, not charts.
- **Face drops carry the tables**: `cull.hidden_components` / `cull.crumbs` decide exactly as without attributes
  (`multipart::cull_hidden_mask` / `drop_crumbs_mask`) and the per-corner tables follow the kept faces
  (`attrs::multipart::filter_faces`). A dropped piece takes its corners and texels with it.
- **`decimate.qem_multipart` with attributes** (`multipart::decimate_multipart_attrs`): the budget split, the small-part
  plan, the anchor and the trim pass are those of the position-only module; each component runs the single-mesh attribute
  engine (`attrs::decimate::decimate_attrs`: seams, materials, colours, extra UV sets, skins as on `decimate.qem`) on its
  share. Params: the module's own plus an `"attributes"` object (same keys as on `decimate.qem`). Differences under
  attributes: `stall_recovery` is forced off (the attribute engine refuses it), the error bound `stall_guard` is ON unless
  the step says `false` (as on `decimate.qem`), `merge_tol_rel > 0` and `controls` are refused. A hull / box stand-in
  (`part_fallback`) gets tables by `attrs::multipart::proxy_attrs`: its vertices projected on the piece's two principal
  axes, mapped into the middle 80 % of the UV box of the piece's largest chart (same chart's box in each extra UV set), the
  chart's material, flat normals, the piece's mean colour, the nearest corner's skin influences (`proxy_uv: approximate`,
  no re-bake).
- **Report** (only when the recipe has one of these steps, other outputs keep their bytes): `stages[]` (`module`,
  `faces_after`, `components_after`; the multipart stage adds `parts` = count per part action and `budget_reached`) and
  `multipart[]` (per step: the module report; cull steps add `dropped` = `components_dropped`, `faces_dropped`,
  `area_share`, `uv_area_freed`, `uv_area_freed_share`; `decimate.qem_multipart` adds `attributes` =
  `AttrMultipartReport`: `budget_reached`, `components_decimated`, `components_budget_missed`, `faces_over_share`,
  `components_stopped_error_bound`, `uv_flips_out`, `opened_seams`, `stretch_p95_max`, `refused_*`, `seam_edges_in/out`,
  `parts_dropped`, `proxies`, `proxy_faces_in`, `proxy_uv`). A missed budget also prints one stderr line.
- **Recipe `recipes/attrs/game_multipart_attrs.json`** (opt-in): load raw; `clean.t210` weld only (non-manifold cut on);
  `analysis.visibility`; (a) `cull.hidden_components` with `face_vis_threshold: 0`, `min_vis_area_share: 1e-9` (pieces no
  ray from outside sees); (b) `cull.crumbs` at `$budget.tris`, `min_component_tris: 6`; (c) `decimate.qem_multipart` at
  `$budget.tris`, `attributes.seam_mode: free`, stand-ins OFF (`part_fallback: none`; stage (c) = `--set decimate.part_fallback=hull` with `small_part_tris: 24`, `proxy_budget_share: 0.25` in the recipe; measured worse on equal-size pieces);
  (d) a budget the remaining pieces cannot reach is reported (`budget_reached: false`, `stopped`). Use
  `run recipes/attrs/game_multipart_attrs.json IN -o OUT --attributes --set budget.tris=N`.

### FYM-A13 additions (2026-12-14): why one bake-mesh piece floors, and two opt-in remedies

- **Diagnosis key `attributes.diagnose_floor`** (`decimate.qem` under `run --attributes`; default `false`, the mesh and
  tables do not change; refused on `decimate.qem_multipart`): the attribute report gains `floor_in` / `floor_out`
  (`attrs::floor::FloorStats` of the run's input and output in the decimator's index topology): `faces`, `edges`,
  `components`, `closed_components`, `euler`, `boundary_loops`, `nonmanifold_edges`, `genus_sum` / `genus_max` /
  `components_with_handles`, `topo_floor_faces` (sum of the minimum faces of a triangulated closed surface of that genus:
  Heawood bound, attained except for genus 2 [Jungerman and Ringel 1980]; weak bound for open components),
  `welded_components` / `welded_nonmanifold_edges` (bitwise-equal positions welded: where cut sheets touch),
  `charts` / `chart_border_edges` (UV0), `pinch_vertices`, `sheets` / `sheets_closed` / `sheet_genus_sum` /
  `sheet_floor_faces` (vertices split per face fan: the closed surfaces the piece is glued from), `link_fail_edges` /
  `link_fail_at_pinch` (edges failing the link condition; those with an end at a pinch vertex or on a non-manifold edge).
  Runner: `scripts/attrs/a13_floor.py`.
- **`clean.t210` `cut_sheets`** (opt-in, default `false`, every path; not written to the report's params when off): after
  `cut_nonmanifold` (A11), the cut of Gueziec, Taubin, Lazarus, Horn 2001 is finished at the singular edges and vertices
  it left, stitched back by SHEET: on an edge with more than two faces a sheet (faces joined across two-face edges) that
  owns exactly two of them with opposite direction keeps them as its own manifold edge; faces no sheet can take that way
  stay joined (never one face alone, never an inconsistent pair: no boundary edge is made); then every vertex is split per
  fan. A vertex-only remap (faces keep order and corners; tables untouched). Report: `clean[].sheet_cut`
  (`nonmanifold_edges_in`, `edges_separated`, `edge_copies`, `vertices_split`, `vertex_copies`,
  `nonmanifold_edges_after`, `components_in`, `components_after`); module counts `sheet_edges_separated`,
  `sheet_vertex_copies`, `sheet_components_after`. Use with the A12 recipe:
  `run recipes/attrs/game_multipart_attrs.json IN -o OUT --attributes --set budget.tris=N --set clean.cut_sheets=true`:
  the sheets become parts, so the hidden / crumb culls and the per-part budgets of `decimate.qem_multipart` apply to them.
- **`stall_guard.until_budget`** (opt-in key of the `stall_guard` object, default `false`; every module that takes
  `stall_guard`): today's rule (FYM-E1) stays the default: with `--attributes` the error bound is on and a trip ends the
  run above the budget (`stopped: "error_bound"`, one stderr line; exit 0 when the final deliverable step is within
  its tolerance, else exit 4 since FYM-BH1, `--allow-over-budget`: exit 0; see "FYM-BH1" below). With `until_budget: true` the trip is reported
  (`DecimateStats::error_bound_passed` = `faces`, `cost`, `error`; `decimate[].error_bound_passed`; stderr
  `decimate: error bound passed at F faces ..., continued to ...`) and the loop goes on to the budget or until no legal
  collapse is left (the mesh equals the unguarded run's). `--set decimate.stall_guard={"until_budget":true}`.

### FYM-A14 additions (2026-12-14): `skin.outer` under `run --attributes` (outer skin with UVs carried exactly)

- **`skin.outer` with attributes** (`attrs::outer::outer_skin_attrs`; every `run --attributes` recipe with a `skin.outer`
  step): a union only CUTS input triangles and DROPS the pieces inside other solids (Zhou, Grinspun, Zorin, Jacobson 2016;
  `skin.rs` follows its edge-face formulation), so every output triangle is a piece of ONE input triangle and the
  module records that triangle + the barycentric weights of the piece's corners (`zip::ZipFace`). The wedge tables are
  rebuilt from those records: UV sets, normals (renormalised), colours = barycentric mix of the source corners (a source
  corner is copied bit for bit); materials per source face; skin influences INTERPOLATED per joint, sorted, truncated to
  8 and renormalised (the zipper keeps gltfpack's nearest-corner rule); tangents are not carried (dropped at load with a
  note). New seams appear only along the intersection curves (two faces of different solids meet there, each keeps its
  own corners). Open / non-manifold components take no part and are kept as they are (GM1b's rule), reported, never
  dropped. The run report's `skin_outer[]` gains `attributes` (`OuterSkinAttrReport`: `faces_in/out`,
  `input_faces_kept_whole` / `input_faces_cut` / `input_faces_dropped`, `area_in`, `area_dropped`,
  `area_dropped_share`, `uv_area_in/out/freed` (UV0 area no longer referenced), `curve_edges` (both ends made by the
  cut), `new_seam_edges` (curve edges whose sides differ in a UV set, normal, colour or material),
  `open_components_kept`, `open_component_faces`, `open_components_inside_union` (of up to 16 faces spread over the
  component, more than half the area has its centre at winding number > 1/2 against the closed output part), `skin_corners_interpolated`); under the multi-part chain `stages[]` gains
  a `skin.outer` row (`faces_after`, `components_after`).
- **`skin.outer` param `keep_vertex_ids`** (opt-in, default `false`, every path; not written when false, so the module's
  default params and reports keep their bytes): components by the input's vertex ids, no exact position weld first. Use
  after `clean.t210` `cut_sheets` (A13): the weld would glue the cut sheets back into one non-manifold component that
  takes no part.
- **`skin.outer` key `diagnose_floor`** (attributes only, default `false`; read by the `--attributes` runner, refused by
  the position-only module as an unknown param): adds `floor_in` / `floor_out` (A13's `attrs::floor::FloorStats`:
  sheets, sheet genus, sheet floor, ...) of the skin's input and output to `skin_outer[]`.
- **Recipes** (opt-in, `run ... --attributes --set budget.tris=N`): `recipes/attrs/game_outer_skin_attrs.json` = clean
  weld + A11 cut + A13 `cut_sheets` -> `analysis.visibility` -> `cull.hidden_components` -> `skin.outer`
  `{"keep_vertex_ids": true}` -> `analysis.visibility` -> `cull.crumbs` -> `decimate.qem_multipart` (keep-UV, free
  seams) -> save; `recipes/attrs/game_outer_skin_crumbs_first_attrs.json` = the same with the crumb cull before the
  skin. Runners: `scripts/attrs/a12_measure.py --arms O1,O2`, `tools/a12_multipart_arm.py --arm o1|o2`.

### FYM-FS10 additions (2026-12-14): the function search's boundary-representation family `brep_patches` (opt-in)

- **What**: `scripts/structure/terms/patches.py` describes a mesh as analytic surface PATCHES (plane, sphere,
  cylinder, cone, torus, general extrusion; else free-form) bounded by FEATURE CURVES (line, arc / circle, cubic
  B-spline; open creases that fade out inside a face are open curves) meeting at CORNERS, and draws it at a triangle
  budget with the curves sampled first and shared by both neighbouring patches (welded, watertight by construction;
  edge loops follow the curves at every level; quad-dominant). Methods and sources: the module docstring and
  `docs/research/FS10_BREP_PATCHES_v01.md`.
- **Entry** (stand-alone, Python with numpy + scipy; trimesh only for `.glb`):
  `python3 scripts/structure/patch_bench/run_patches.py --in MODEL --out DIR [--levels 300,1500,6000]
  [--decline-free 0.5] [--force]` writes `DIR/description.json` (schema `fymesher.brep_patches/1`: `patches` with
  type, parameters, area, curve ids; `curves` with geometry, adjacent patches, sides, `open_crease`; `corners`;
  `summary`; `face_patch` = the patch id of every input face), `DIR/level_<b>.obj` (quads + triangles),
  `DIR/level_<b>.patch.json` (patch id per output face), `DIR/guides_<b>.json` (guides.json version 1: closed curves
  as loops, open curves as strokes; accepted by `fymesher validate-guides`), `DIR/levels.json`. Exit 0 ok, 2 bad
  arguments, 3 no mesh, 10 declined (free-form share above `--decline-free` or fewer than 3 curves; `--force` draws
  anyway). Deterministic.
- **Term family** `brep_patches` (registered in `terms.FAMILY_MODULES`): proposes ONLY when `FYMESHER_PATCHES=1` or
  `region.hints["patches"]` is true, so `run.py` output is unchanged by default except that `program.json`'s
  `families` list now names `brep_patches`. Its `emit(params, level)` returns the level mesh triangulated, with the
  curves as guides.
- **Python API**: `describe_mesh(V, F)`, `emit_level(desc, budget)`, `emit_at_spacing(desc, s)`,
  `guides_from(desc, em)`, `watertight(V, faces)`.
- **Bench**: `patch_bench/run_all.py` (fixed model list `patch_bench/models.py`), `patch_bench/measure.py`,
  `patch_bench/make_view.py` + `blend_scene.py` (Blender scene: input | patches + curves | ours per level | `quad`
  per level).
- **Tests**: `scripts/structure/tests/test_patches.py` (ground truth from `patch_bench/gt_shapes.py`, built without the
  family code).

### FYM-IO1 additions (2026-12-14): input formats (PLY in; texture-extension GLBs on the default path; `builtin:decimate --attributes`)

| input | default loader (`io::load`, registry loader id) | attributes (`attrs::load_attrs`, `run --attributes`) | refused with one line |
|---|---|---|---|
| `.obj` | `io::load_obj` (`obj`) | `vt` / `vn` / `usemtl` + `.mtl` | see `io_malformed.rs` |
| `.glb` / `.gltf` | `io::load_gltf` (`gltf`) | `TEXCOORD_0..3`, `NORMAL`, `COLOR_0`, materials / textures / images verbatim, skins | contract above; required unknown or compression extensions |
| `.ply` (FYM-IO1) | `io_ply::load_ply` (`ply`) | per-vertex `nx ny nz`, `red green blue [alpha]` (uchar / ushort scaled to 0..1, floats as is), `s t` / `u v` / `texture_u texture_v` / `texture_s texture_t`, or a per-corner face list `texcoord` (wins over vertex UVs); no materials | point clouds, truncated bodies, out-of-range / negative indices, NaN/inf, counts beyond the body or `bounds::PLY_MAX_ELEMENTS` (2^31) |

- **PLY** (reader only; the Stanford format of Turk 1994 as written by the Stanford repository, MeshLab, Blender,
  Open3D): `ascii`, `binary_little_endian`, `binary_big_endian` 1.0; the `vertex` element (`x y z` required) and
  the `face` element (`vertex_indices` or `vertex_index`, an integer list of >= 3 indices); duplicate `element` /
  `property` / `format` lines and non-empty property-less elements are refused, and every other element and property is
  read and skipped. Polygons are triangulated exactly as OBJ polygons (`io::triangulate_obj_polygon`: convex = tobj's
  fan, concave ear-clipped); the same polygons in OBJ and PLY give the same `TriMesh`. UVs are stored verbatim (V up,
  as OBJ). Every element count is checked against the bytes left in the body (binary: the fixed bytes per entry; ascii:
  2 bytes per value) before anything is allocated. Errors read `ply: ...`, e.g. `ply: point cloud (N vertices, no
  faces): fymesher reads triangle / polygon meshes only; reconstruct a surface first (e.g. screened Poisson)`,
  `ply: face 1 names vertex 7 of 5`, `ply: the header declares 2000000000 'vertex' entries but the body holds only
  <N> bytes (truncated file or a hostile count)`. Every command that loads through the registry reads `.ply`; the
  unknown-extension hint is `(use .obj, .glb, .gltf or .ply)`. Not changed: `bench-score` candidates stay
  `.obj` / `.glb` / `.gltf`; writers stay `.obj` / `.glb`.
- **glTF textures whose image index lives only in `EXT_texture_webp` / `KHR_texture_basisu`** (TRELLIS.2 output):
  the default path (positions + triangles) now resolves `textures[i].source` from the extension like the
  `--attributes` path did; textures are never decoded, so the WebP / KTX2 bytes are carried unchanged by
  `--attributes` writes, with `extensionsUsed` / `extensionsRequired` kept (FYM-W1v). A texture with no source at all,
  or an extension source naming a missing image, is still refused.
- **`run builtin:decimate --attributes`** (and **`run builtin:game-multipart --attributes`**, with FYM-A12's multi-part
  steps) works (the attribute-preserving exact weld, section on `run --attributes`
  above); `builtin:decimate` without `--attributes` is byte-identical to main before FYM-IO1.
- **`scripts/lod/make_lods.py --in`** accepts `.gltf` (with its external `.bin` / images, under the CLI's path rules),
  `.obj` and `.ply` besides `.glb`: such an input is first converted by the CLI (`fymesher run` with a load-raw +
  save `input.glb` recipe and `--attributes`, images embedded) to `work/input.glb`; the chain runs on that file,
  `LOD0.glb` is the converted copy (route `input (converted to .glb by fymesher)`) and `lods.json` `input.converted`
  records file, sha256, command and the CLI's notes. Outputs stay `.glb`. An input the CLI cannot read is a one-line
  refusal (`make_lods: input: fymesher cannot read <name>: <the CLI's error>`, exit 2, nothing written).
## FYM-Q4 additions (2026-12-15): size rule for S1c handle closing (opt-in)

New `CloseParams` fields (`QuadParams.close`; `--params '{"close": {...}}'`, recipe step `quad.route_a` params `close`):

| key | default | meaning |
|---|---|---|
| `noise_quad_edges` | 0 (off) | k. Mode `auto`, input closed, more than `chi_trigger` / 2 handles (|chi - 2 c| > `chi_trigger`), the budget trigger (`tris_per_handle`) off, smallest budget B known: quad edge h = sqrt(2 x area / B); closing radii 1 .. r_max with r_max = min(floor((k h / cell - 1) / 2), `max_close`) (a radius r fills gaps up to ~2 r + 1 cells); the closing is used only if it removed handles, else the input goes on unchanged. Measured best: 2. |
| `noise_min_cell_ratio` | 2 | guard: r_max = 0 when h < this x cell (the voxel surface would be coarser than the quad level). |

Validation: both must be finite and >= 0 (`quad.route_a: params: close.noise_quad_edges must be ...`).
Report: `close.size_rule` = {`budget`, `quad_edge`, `noise_width`, `radius_max`, `handles_in`, `handles_out`, `closed`},
present only when the rule was evaluated (default reports unchanged). `close.cell` is set when it was evaluated.
`close_handles(m, p)` (no budget) never evaluates it. Example:
`fymesher quad in.glb --out d --budgets 5000 --params '{"close":{"noise_quad_edges":2}}'`.
Measurements and the default decision: `docs/status/FYM-Q4.md`, `docs/QUADS.md` section "Sub-quad tunnels".
## FYM-P2 additions (2026-12-15): parallel quad ladder

- `quad::ladder_extract(backend, work, work_bvh, dirs, snap, s_exact, p, parallel) -> Vec<LadderRung>`: runs every
  rung of `p.scale_ladder` and returns `(scale, wall seconds, extraction)` in ladder order; `quad_remesh*` calls it
  with `parallel = true` unless `FYM_DEBUG_DIR`, `FYM_DEBUG_STAGES` or `FYMESHER_QUAD_SERIAL_LADDER` is set. Rungs run
  in a local rayon pool (threads = `min(current_num_threads, rungs)`, 8 MiB stacks) only when the backend's new
  `QuadBackend::parallel_rungs()` returns true (default false; `RouteA` true; route B stays serial because it logs per
  rung). Output bytes are unchanged (test `crates/fymesher-core/tests/p2_quad_ladder.rs`).
- `quad::refit`: the closest-point queries of each round run in parallel; the normal-equation accumulation stays in
  sample order (bit-identical).
- The GPU visibility spike (cargo feature `gpu`, wgpu) is NOT in this tree: it was tested in experiment `P2`; study: docs/perf/GPU_STUDY_v01.md.


## FYM-C1 additions (2026-12-15): `clean` param `close` (a cleanup that ends closed)

`clean --params '{"close": "outer"}'` (also the `clean.t210` module param and `run` recipes; values `outer`, `force`,
`none` / absent = off). Off by default: without it every `clean` output and report is byte-identical to before (the
key is not written to the report's `params` while off). With it, after the passes (and after `keep_closed`, before the
`fill` refinement):

1. **Closing rounds** (at most 6, `clean::CLOSE_ROUNDS`): each is a seal-only clean pass over the current surface
   (every face kept: `min_escapes: 0`, no strip / repairs; T210's seal with its fairness and pierce checks, Liepa 2003
   min-weight triangulation). A loop whose every fill is crossed by kept faces lists those faces. The ones within 24
   vertex rings of the loop (`clean::CLOSE_NEAR_RINGS`) and every face touching one of their vertices are removed, and
   the bigger hole is filled in the next round: Attene 2010, "A lightweight approach to repairing digitized polygon
   meshes" (MeshFix: remove the intersecting triangles, fill, repeat). Debris islands the removal leaves are stripped
   by T210's post-seal strip rule (`strip_after_seal`).
2. **Forced last round** (`seal_force`): a loop still refused gets its least-pierced fill (else its first
   triangulation, see-through openings included), and the loop-size cap is lifted, so the surface ends with 0 boundary
   edges. The fill faces that still cross kept faces are counted (`close.rounds[].forced_pierced_tris`).
3. **`skin.outer`** (`outer` only; `crate::skin::outer_skin`: closed components unioned along their crossing curves,
   Zhou et al. 2016 mesh arrangements + Jacobson et al. 2013 generalized winding numbers; buried ones dropped), then
   the post-seal strip rule once more.

`force` = one forced round, no erosion, no `skin.outer` (comparison mode). Vertices of the kept surface never move:
only the erosion bands and the fills change (`close.input_vertex_share` = share of output vertices that sit exactly on
an input vertex). Report: `close` = {`mode`, `boundary_edges_before`, `loops_before`, `census` (per loop refused in the
first round: `edges`, `reason`, `class`, `fill_tris`, `pierced_tris`, `piercers`, `piercers_near`, `piercer_min_ring`,
`piercers_same_component`, `rim_crossing_faces`, `planarity`, `flatness`, bbox), `classes`, `rounds` (per round:
loops, sealed, refused, forced, forced pierced fill faces, boundary edges before / after, eroded and stripped faces,
seconds), `round_passes` (each round's pass report), `eroded_faces`, `skin` / `skin_error`, `stripped_components`,
`stripped_faces`, `boundary_edges_after`, `nonmanifold_edges_after`, `components_after`, `watertight_after`,
`fill_faces`, `input_vertices`, `input_vertex_share`, `seconds`}. Census classes: `crossing_layer` (the loop's rim
crosses other kept faces: two layers of the surface intersect there), `near_fold` (the fill's piercers lie within 24
rings of the loop, ring 0 = the rim's own faces: the hole sits on a folded / curled part of the wall), `through_body`
(the piercers are far: another part of the body), `see_through`, `unfilled`. The module's `counts` gain
`close_boundary_edges_before`, `close_boundary_edges_after`, `close_eroded_faces`, `close_watertight` when on.
`run --attributes`: the tables follow every round (removed faces drop their corners; fill corners copy the nearest
kept corner as for every seal fill, see `notes`).


## FYM-C2 additions (2026-12-15): `clean` keeps a closed input closed; `close` under `run --attributes`

- **Determinism (finding, no code change):** the "different pass-0 k3 counts" reported for the 17.4 M-face reference
  (111,399 / 108,415 / 108,305) are the k3 counts of passes 0 / 2 / 3 of ONE run, identical in every recorded run.
  `clean` output bytes and every report count (except paths, seconds and peak RSS) are identical at 1, 4 and 16
  threads (measured on stanford-happy-buddha, 1.09 M faces, 2 runs each).
- **Closed-input retry (default path, WATERTIGHT RULE):** when the welded input is closed, consistently oriented and
  edge-manifold and the result of the passes is not watertight (`watertight::topo_summary`), `clean` runs once more
  from the same welded input with `orient_closed: true` and keeps that result only if it is watertight. The report then
  carries `closed_retry` (first / retry boundary, non-manifold, inconsistent edges and non-positive components,
  `accepted`, seconds); `params` stay the caller's. A first result that is watertight is never touched, and an input
  that is not closed never triggers it, so only outputs that broke the rule (exit 3) change.
  The welded input waits in an unnamed scratch file, gone when the run ends: in `$FYMESHER_SCRATCH_DIR` when set, else
  the system temp directory when a disk holds it (not tmpfs / ramfs, Linux), else beside the output of `clean` / `run`.
- **`orient_closed`** (new `CleanParams` key, opt-in, not written to `params` while off): faces of an edge-connected
  component of the pass input that is a closed, consistently oriented, positive-volume 2-manifold keep the input
  orientation; visibility then decides keep / drop for them, never flip. Cause it removes: a face "seen only from its
  back" because the ray origin offset `eps` (2e-4 mesh units) crosses a thin part or a self-intersection was flipped,
  the orientation fix dropped the inconsistent faces and the seal refused the holes (stanford-dragon: 30 boundary
  edges, exit 3).
- **`run --attributes` with `clean.close` = `outer` / `force`:** FYM-A11's automatic `cut_nonmanifold` stays OFF
  unless the recipe sets it (the cut keeps the edges it cannot pair non-manifold by design, so the closed result kept
  non-manifold edges). `--set clean.cut_nonmanifold=true` restores the previous behaviour.
- **`decimate` on a watertight input with coincident distinct vertices** (split pinch points / touching parts /
  `f32`-coincident seams, e.g. the closed `clean close: outer` result; extended in `FYM-C2v`):
  - Position-only watertight inputs whose index-space mesh still has open seam boundaries (`1` `f64`-ULP seam duplicates
    with identical `f32` bits, or unwelded per-wedge `TriMesh` inputs) first weld `f32`-coincident vertices
    (`watertight::position_welded`'s key) and split pinch vertices so seams simplify freely without opening cracks.
  - Across strict pass 1 and stall-recovery stages 1–3, the link condition is checked in `f32` position space
    (`coincident_conflict` + `PosLink`): a collapse is refused (counted under `link_condition`) when two surviving
    neighbours sit at one `f32` position, when the placement lands at an `f32` position of a surviving neighbour
    (`f32`-degenerate face), or when the placement lands at an `f32` position already occupied by another live vertex
    that shares a surviving neighbour `f32` position (e.g. a subdivided solid collapsing onto an endpoint of an
    unsubdivided solid touching along that edge). Inputs without coincident vertices, and open inputs, run the plain
    check (same bytes as before).

### FYM-GM1v additions (2026-12-15): generated-mesh consolidation validation fixes

- **Multi-save `quad.lod_dir` watertight check** (`router::exec::execute`): a recipe that saves an intermediate
  `Surface` (`consolidated.glb`) before saving `artefact:quad_lod_dir` (`writer: "quad.lod_dir"`, e.g.
  `recipes/gallery/generated_consolidate_quad.json`) now merges `watertight::watertight_check` across every triangulated
  LOD of the saved `quad_lod_dir` bundle (matching `fymesher quad` and `quad.quadriflow_dir`), exiting 3 when any saved
  quad LOD opens a watertight input instead of leaving `meshes_checked == 1`.
- **`clean.t210` `keep_closed` sub-weld thin-solid guard & large-offset BVH centering** (`clean::clean` /
  `clean::clean_owned`; default `keep_closed: false` outputs near the origin are byte-identical):
  - When `keep_closed` is `true` and the input is watertight (`watertight::topo_summary`), if `weld_grid` at cell
    `CleanParams::weld` would break watertightness (a closed plate thinner than `weld = 1e-6`), `clean` falls back to
    exact bit-equality welding so the thin closed solid is not collapsed before the `keep_closed` snapshot.
  - When coordinates lie far from the origin (`f32` ULP at `max |coord|` exceeds `0.05 * CleanParams::eps`), `clean`
    translates positions to a rounded local origin during the `f32` BVH ray passes and restores original vertex bits
    afterward, preventing `(centroid + eps * normal) as f32` from rounding behind its own triangle and self-occluding
    visible outer faces at `1e4`+ world offsets.
- **`weld.components` thin-plate protection & 3D T-junction indexing** (`zip::zip_components`):
  - `clip` requires `dot(n_border, n_target) > 0` so opposite-facing back walls of a thin open card are never peeled as
    redundant overlap, and non-zero-distance vertex snaps / T-splits refuse strongly anti-parallel boundary surfaces
    (`dot < -0.7`).
  - The T-junction spatial hash rasterizes boundary segments in 1D (`0.5 * h` steps, with a direct fallback list above
    4,096 steps) instead of an $O(L^3)$ 3D bounding box, and scales the endpoint margin by `min(0.02, 0.1 * tol / len)`,
    closing tilted 3D coarse edges at high subdivision ratios.
- **`skin.outer` centered volume, pinched solids, and crossing inverted solids** (`skin::outer_skin`):
  - Component signed volume subtracts a local vertex origin (matching `attrs::outer` and `watertight::topo_summary`) so
    small solids at `1e4`+ offsets do not lose sign to catastrophic cancellation.
  - A `closed_oriented` vertex-component formed by two or more closed 2-manifold solids sharing only pinch vertices is
    split into edge-connected closed sub-solids (duplicating shared pinch vertices in `pos` for perturbation retries) so
    interpenetrating solids sharing one vertex are cut and unioned.
  - When `cut` is `true` and at least one positive-volume solid is present, a negative-volume closed component whose
    surface crosses a positive-volume solid (`cross_edge_face != None`, i.e. not an enclosed interior cavity) is flipped
    outward (swapping corners 1 and 2 and their `ZipFace` barycentric rows) and included in the boolean union.
## FYM-A15 additions (2026-12-15): keep-UV decimation floor report

- `attrs::floor::patch_floor(m, seams, locked) -> PatchFloor { patches, corners, floor_faces }`: patches = faces joined
  across two-face edges not in `seams` (sorted `(lo, hi)`; boundary and 3+-face edges are borders too); each patch is
  cut open on its own; per border loop `max(3, locked vertices on it)` (capped at the loop length) corners `L`; per
  patch with `h > 0` loops and genus `g` at least `max(1, L - 4 + 4 g + 2 h)` faces (Euler's formula with every vertex
  on the border), a closed patch the closed-surface floor of its genus (`closed_floor_faces`). A lower bound on any
  triangulation that keeps every patch and its locked vertices.
- `AttrDecimateReport.keep_uv_floor: Option<KeepUvFloor>` (JSON `decimate[].attributes.keep_uv_floor`), present only
  when the budget is missed and `uv0` is carried: `charts`, `chart_corners`, `layout_floor_faces` (`patch_floor` over
  the input's UV / colour / material seams and non-manifold edges, locks = the traced curves' ends and junctions:
  `seam_controls(..).locked_mask`), `lock_floor_faces` (the same over this run's protected seams: with the default
  `normal_creases: "lock"` normal-only creases count; `seam_mode: "free"` = no locks), `at_stop` (`LockCensus`: output
  vertices by first match of `nonmanifold`, `boundary`, `material_border`, `chart_corner` (UV seam degree != 2),
  `seam_vertex`, `crease_vertex`, `interior`), `cause` (`uv_layout` when the output is within 5 % of
  `lock_floor_faces`, else `error_bound`, else the largest of the live-edge stall histogram: `attribute_refusals` =
  edges legal for the core rules, or a core rule name), `message`.
- `run --attributes`: after a `decimate.qem` step that missed its budget, `message` is printed on stderr (one line,
  after the existing error-bound line); the exit code and the output mesh are unchanged. `decimate.qem_multipart` does
  not print it (its per-part reports carry the field).
- Below `layout_floor_faces` the existing UV layout cannot be kept: charts must vanish (opt-in `seam_mode: "free"`,
  no re-bake, texture of vanished charts is lost) or a new layout must be made and baked.
- Scripts: `scripts/attrs/a15_bench.py` (model x budget x arm runs), `scripts/attrs/a15_seamcheck.py` (independent
  welded seam / boundary / chart / UV-orientation counter), `scripts/attrs/a15_report.py` (stall table, W / T / L).
  `scripts/attrs/tex_err.py` now reads `EXT_texture_webp` texture sources (before: such textures were skipped and the
  PSNR was 99 dB). Measurements: `docs/status/FYM-A15.md`, `docs/perf/study/a15_*_20261215.csv`.

### FYM-P3 additions (2026-12-15): `decimate --prepass` (fast first stage for 10-30 M face inputs)

- **`fymesher decimate ... --prepass off|on|auto`** (default `off`: the output bytes of every existing invocation are
  unchanged): before the QEM, the input is reduced by **uniform-grid vertex clustering with a quadric-optimal
  representative per cell** (`fymesher_core::prepass::cluster_decimate`; P. Lindstrom, "Out-of-core simplification of
  large polygonal models", SIGGRAPH 2000; grid clustering after Rossignac & Borrel 1993) to about `--prepass-faces`
  faces (default 1 500 000; never below `--target-faces`), then the usual QEM runs on that result. `auto` runs the
  pre-pass only when the input has more than `--prepass-threshold` faces (default 4 000 000). Refused with
  `--weights` / `--controls` / `--work` (vertex ids and fairing need the full mesh).
- **Method**: one pass over the triangles; each triangle's area-weighted plane quadric goes to the cells of its three
  vertices; the representative minimises the cell quadric (truncated pseudo-inverse about the vertex mean,
  eigenvalues below 1e-3 of the largest dropped) and is clamped to the cell box; a triangle survives iff its corners
  fall in three different cells; equal cell triples are merged and opposite windings cancel pairwise (a collapsed
  thin sheet disappears instead of leaving coincident faces). Cell size `h = sqrt(2 * area / target)`, corrected at
  most twice by `sqrt(faces_out / target)` until within 15 %. Deterministic: the output depends on the mesh and the
  parameters only (cells in grid-key order, faces in sorted order), not on the thread count.
- **Report** (`prepass` object in the decimate JSON when `--prepass` is not `off`): `mode`, `ran`, `threshold`,
  `report` (`faces_in/out`, `vertices_in/out`, `target_faces`, `cell_size`, `passes`, `error_bound` = cell diagonal
  `h * sqrt(3)`: every input vertex lies within this distance of its representative, `max_vertex_shift` (measured),
  `collapsed_faces`, `duplicate_faces`, `seconds`), `seconds_load`, `seconds_qem`, `attributes` (the decimate command
  carries positions only).
- **Manifold repair** (always on in the CLI): clustering can create non-manifold contacts where two sheets fall into
  one cell. After the cell-size search, every cell on an edge with more than 2 faces, on an inconsistently wound edge
  or (closed input) on a boundary edge is re-clustered at half the cell size (rounds 1-3), from round 4 on (or past
  level 7) its vertices stay unclustered (original positions); at most 32 rounds. Report: `repair_rounds`,
  `bad_edges_first`, `bad_edges_last`, `refined_vertices`, `unclustered_vertices`.
- **Watertightness**: the WATERTIGHT RULE is checked on the final output against the ORIGINAL input (closed in ->
  closed out, else exit 3).
- **Inputs for scale tests**: `cargo run --release -p fymesher-core --example bigmesh_gen -- <base> <faces> <noise>
  <copies> <prefix>` writes `<prefix>.obj/.glb/.ply` (uniform n x n split of a public base mesh + deterministic
  displacement noise; `copies` > 1 = separate components).

### FYM-P5 additions (2026-12-15): the pre-pass finished and offered on every long command

- **One option set on `decimate`, `quad`, `voxel`, `clean`, `visibility`, `run`** (`PrepassArgs`, same names as
  FYM-P3): `--prepass off|on|auto` (default `auto` on `visibility` without `--scores`, `--glb` or `-o`, `off` on `voxel`,
  `decimate`, `quad`, `clean` and `run`; see `FYM-P5v`), `--prepass-faces N` (default 1 500 000; never below the command's own
  face budget: decimate `--target-faces`, quad / voxel the largest budget), `--prepass-threshold N` (default 4 000 000;
  `auto` runs only above it), `--prepass-crease-deg A` (default 30; 0 = FYM-P3's one representative per cell). Hidden,
  for comparisons: `--prepass-clamp C` (default 1.5) and `--prepass-no-weld-check`.
- **Report**: when `--prepass` is not `off` (or when default `auto` runs), the command's JSON has a `prepass` object: `mode`, `ran`, `threshold`,
  `target_faces`, `crease_deg`, `clamp_cells`, `faces_in`, `faces_out`, `error_bound` (world units: `clamp_cells x` the
  cell diagonal; every input vertex lies within it of its representative), the full `report`
  (`fymesher_core::prepass::ClusterReport`), `attributes` and `meaning` (what the pre-pass means for this command's
  answer). `run` also writes it into `run.json` (`RunSummary.prepass`), `quad` writes it into `quad_report.json` when
  `--prepass` is given, `clean --report` includes it under `summary.prepass`, and `visibility --scores` writes it into the
  scores JSON; whenever the pre-pass actually runs, `stderr` prints one deterministic line (`note: pre-pass reduced ...`).
  Without the option (and below `--prepass-threshold` on `visibility` summary) nothing changes (no key, same bytes).
- **What the answers refer to**: the WATERTIGHT RULE always compares with the ORIGINAL input. `clean`: `tris_in`,
  `kept_share`, the per-pass counts and boundary edges are those of the reduced mesh. `visibility`: `faces`, the
  per-face scores (`--scores`, `--glb`, `-o`) and the hidden share are those of the REDUCED mesh; the scores file says
  `"face_order": "prepass_output"` (not mapped back to input faces). `quad`: the working copy, LODs and refit use the
  reduced mesh as HIGH. `voxel`: `faces_in` is the reduced count. `run`: step 0 sees the reduced mesh.
- **Refused** (exit 2, one line): `run --attributes --prepass on|auto` (the pre-pass carries positions only: no UVs,
  normals or materials; attribute-aware clustering is NOT built), `quad --work ... --prepass on|auto`, recipes that bind
  input-file vertex ids, and FYM-P3's `decimate --weights / --controls / --work`.
- **Pre-pass changes** (`fymesher_core::prepass`, new `ClusterParams` fields `weld_check` (default true), `crease_deg`
  (default `None`), `clamp_cells` (default 1.0); the CLI passes 30 deg and 1.5):
  - (a) *weld-aware repair*: once the cell-id test is clean, the representatives are computed and the same test runs on
    the f32 position-welded output (what `watertight::topo_summary` sees): cells whose representatives coincide in f32
    and whose faces would lose a corner, or that meet on a new defect edge after the weld, are refined like any bad
    cell. Unclustered vertices keep their welded id (coincident input vertices stay one vertex). A round that cannot
    refine any vertex ends the repair. Report: `weld_check`, `weld_rounds`, `weld_bad_first`.
  - (b) *crease split*: inside a cell, vertices are grouped by their ring-smoothed normals (area-weighted vertex
    normals, then 2 passes of summing over each vertex's triangles), greedily in vertex order, at most 4 groups per
    cell; each group gets its own quadric and representative (multiple quadrics per cell by normal cluster: Lindstrom
    2000 sec. 5; normal-clustered cells as in Shaffer and Garland 2001). It also keeps the two sides of a thin part
    apart. Report: `crease_deg`, `split_cells`.
  - (b') *clamp box*: the representative is clamped to its cell grown to `clamp_cells` cell sizes (1.5 in the CLI), so
    a corner or crease optimum just outside the cell stands; the error bound grows by the same factor.
  - (c) *open / non-manifold / layered inputs*: the input's own boundary, non-manifold and inconsistent edges are found
    on its f32 position weld; an output edge of such a kind is a defect to repair unless both of its cells hold input
    vertices of that kind. Report: `input_boundary_edges`, `input_nonmanifold_edges`. A closed input (the caller's
    `input_closed`) skips this and treats every boundary edge as a defect (FYM-P3).

## FYM-DG1 additions (2026-12-15): `fymesher diagnose`, a read-only defect report

`fymesher diagnose <in> [--json OUT] [--mark OUT.glb] [--max-list N] [--weld TOL] [--debris-area S]
[--self-intersections] [--visibility] [--uv-overlaps]` says WHAT is wrong with a mesh and WHERE (ids + bounding boxes),
before a cleanup is chosen. It prints one JSON object (`"format": "fymesher-diagnose/1"`, schema
`docs/schemas/diagnose.schema.json`); `--json` writes the same object to a file. The input is only read; exit 0 with
or without findings, exit 2 when the input cannot be read or an output path is refused (before anything is loaded:
`--json` / `--mark` naming the input or each other, a directory, a missing parent, `--mark` not `.glb`). No other
command changes. Code: `crates/fymesher-core/src/diagnose/` (+ `crates/fymesher-cli/src/diagnose_cmd.rs`).

Loading: one read with the attribute loader (`attrs::load_attrs`: geometry + UV sets, normals, colours, materials,
textures; a glTF mirrored node is re-wound as under `run --attributes`), falling back to the plain loader (same
errors as `info`) when the attribute tables cannot be read (`attributes.notes` says so). The attribute section is
computed on the mesh as loaded; every other section on the welded mesh (`--weld` as `info --weld`: `<= 0` exact
duplicates only). `loaded` / `weld_result` give the counts before the weld (faces with a repeated index in the file,
faces the weld collapsed).

Sections (taxonomy: Attene, Campen, Kobbelt 2013, "Polygon mesh repairing: an application perspective"; each check's
basis is listed in the report's `methods`):
- `components`: ALL edge-connected components (rows capped at 100,000), each with faces, area, bbox, boundary /
  non-manifold edges, signed volume (divergence theorem about the bbox centre) and its sign (`0` within
  `1e-9 x component diagonal^3`), and one class, first match wins: `open_sheet` (has boundary edges), `flat_shell`
  (closed, volume ~0), `inverted` (closed, negative volume), `inner_hidden` (only with `--visibility`: every face has
  visibility score 0), `debris` (area below `--debris-area` x the total area, default 0.001), `body`.
- `nonmanifold`: edges with 3+ faces, histogram `faces_per_edge`, faces touching them, clusters (union-find over the
  edges' vertices: count, largest, worst `--max-list` with bbox), `on_hidden_layers` (with `--visibility`: edges whose
  faces are all hidden).
- `boundary`: boundary edges walked into loops (`open_chains` when a walk cannot return); per loop edges, length,
  bbox, `planar` (every vertex within 1 % of the loop's box diagonal of its Newell plane), `pierced` (a face sharing no
  loop vertex meets the loop's centroid fan; Moller 1997 triangle test on BVH candidates). Longest loops listed.
- `duplicates` (same-winding duplicate faces, opposite-winding pairs), `degenerate` (zero area as
  `clean::face_nc`), `isolated_vertices`, `t_junctions` (port of `scripts/structure/owner_scene/scene_score.py`
  `t_junctions`: a vertex inside a boundary edge it does not belong to, tolerance 1e-5 x diag).
- `orientation`: inconsistent edges, `faces_to_flip` (union-find with parity over two-face edges: the smaller side of
  each patch), `non_orientable_edges`, `inside_out_components`.
- `double_walls`: port of `scene_score.py` `double_walls` (a face with an opposite-facing face, dot < -0.9, sharing no
  vertex, within 0.004 x diag): faces, area, area share; candidates by BVH rays along +-normal (not area samples).
- `self_intersections` (opt-in `--self-intersections`): intersecting face pairs (BVH box broad phase + Moller 1997;
  pairs sharing a vertex are skipped), faces, clusters.
- `attributes`: UV sets; for the first set the sign census (`flipped_faces` = the smaller of positive / negative
  signed-area faces over the whole set, which counts mirrored charts) and `flipped_within_charts` (per chart the
  smaller side: the count the verdict uses), `corners_outside_01`, `charts` (faces joined across two-face edges whose corner UVs match
  bit-for-bit), `overlap_faces` (opt-in `--uv-overlaps`, the `uv` command's stage-4 check); normals present and
  `normals_opposed_corners` (corner normal . face normal < 0); colours; materials with face counts; textures with
  source (embedded / file / missing_file), format and size read from the image header (PNG, JPEG, WebP, KTX2; never
  decoded).
- `verdict`: `watertight` (the WATERTIGHT RULE definition, `watertight::topo_summary`, also given in full), `clean`
  (watertight and no finding), and `findings`: one entry per non-zero finding with the commands of this repository that
  address it, from the data table `diagnose::REMEDIES` (nothing generated).
- `seconds` per stage, `seconds_total`, `peak_rss_mb`.

`--mark OUT.glb` writes only the defect neighbourhoods: the defect faces of every class plus 2 vertex rings, one
material (`defect_<class>`, base colour) and the same vertex colour per class (`context_ring` grey for the rings),
priority self_intersection > nonmanifold > boundary > t_junction > duplicate > degenerate > orientation >
inverted_component > double_wall > debris_component; at most 1,000,000 seed faces per class and 2,000,000 faces in the
file (`mark.truncated_classes` names a class that was cut). A mesh with no defect faces writes nothing
(`mark.written: false`).


## FYM-P1 additions (2026-12-14): progress events and cancel

**Progress events** (opt-in; absent = no event, every other output byte unchanged). Global flag `--progress <T>` on
every subcommand, or env `FYMESHER_PROGRESS=<T>` (the flag wins). `T` = `stderr` | `fd:N` / `N` (an open descriptor,
N >= 2; 0 / 1 are refused: stdout carries the JSON result) | `append:PATH` (several runs share one file; one write per
line, so lines of concurrent runs never interleave) | `PATH` (truncated). An unusable target is exit 2 before any work.
The stream is newline-delimited JSON, flushed per event; schema `docs/schemas/progress_event.schema.json`:

```json
{"event": "progress", "t": 3.214, "cmd": "decimate", "stage": "decimate", "stage_index": 1, "stage_count": 3,
 "fraction": 0.4123, "overall": 0.4592, "eta_s": 3.8, "detail": {"faces_in": 1310720, "target": 1000, "done": 540000, "total": 1309720}}
```

- `event`: `start` (a stage began) | `progress` (the state changed) | `heartbeat` (nothing written for 1 s) |
  `stage_done` | `done` | `error`. The LAST event is always `done` or `error` with `exit_code` (0 ok, 2 error, 3
  watertight rule broken = `done`, 101 internal error, 130 cancelled); `error` has `reason` (the error message or
  `cancelled`). A panic while the sink is locked can leave the stream without a terminal event: the exit code decides.
- `fraction`: of the current stage, only where the algorithm knows it (decimate: faces removed / faces to remove;
  multipart: input faces of finished components / all; remesh: iterations / cap; clean: passes / passes; uv.param:
  faces in solved charts / faces; uv.pack: `(round * charts + chart) / (12 * charts)` across the scale search; voxelize:
  steps / 6; integer: scale-ladder rungs / rungs; lod_reduce: LODs / LODs; field.eig: iterations / cap). `null` =
  unknown (loading, UV border re-routing `uv.borders` / `uv.borders.final`, a sparse factorisation, the QuadriFlow
  executable): a UI shows "working", never a fake percent; heartbeats keep coming every second.
- `stage` / `stage_index` / `stage_count`: the subcommand's stage plan (`load`, ..., `write`; `run`: `load` then one
  `step:<id>` / `save:<path>` per recipe step); a core stage outside the plan (`clean.seal`, `decimate.work`,
  `uv.borders`, `uv.borders.final`, `field.factor`, `quadriflow`, ...) is a sub-stage: the name changes, the index stays.
  `overall` = the plan's weighted share done (weights = measured stage shares, docs/research/PROGRESS_P1.md; clamped
  monotone so it never decreases within a run); `eta_s` = elapsed x (1 - overall) / overall, `null` below 1 %.
- Rate & non-blocking I/O: at most 10 events per second (one rate limiter, `fymesher_core::progress::emit`); a stage
  change inside the 100 ms gap is folded into the next event; the terminal event waits for its slot. Events are written
  on a background I/O thread (`AsyncWriter`, 64-event bounded ring, 250 ms terminal flush cap) with `SIGPIPE` ignored,
  so a slow / stalled pipe reader or an early-closed progress fd (`EPIPE`) never blocks or aborts the mesher.

**Cancel & atomic outputs.** Every file output goes through `fymesher_core::io::atomic_write` (sibling
`.fymesher-tmp-<base>-<pid>-<seq>` + `checkpoint()` + `rename`; symlinks are refused on CLI output flags), and created
output directories are tracked component by component (`create_dir_all_tracked`). SIGINT / SIGTERM (unix; a signal the
parent set to ignore stays ignored) stop the run at the next progress checkpoint (every `tick`, every clean / UV / pack
sub-step, before every atomic `rename`, the QuadriFlow poll loop); a stage without a checkpoint (a load, a
factorisation) is stopped by the watchdog 0.5 s after the signal. Then: child processes (the QuadriFlow executable's
process group) are killed, registered temp files / dirs (`.fymesher-tmp-*`, QuadriFlow scratch) and every newly created
output file (including new files written inside a pre-existing `--out` directory; paths are anchored to the initial working
directory across any `chdir`) are unlinked, directories created by this run are removed via empty-only `rmdir` (never
`remove_dir_all`, so pre-existing or sibling-process files in a shared `--out` directory are untouched, and any
pre-existing destination file stays byte-identical even if cancelled mid-write), the `error` event
`{"reason": "cancelled", "via": "checkpoint" | "watchdog", "latency_ms": ...}` is written and the process exits **130**.
Without `--progress` the cancel works the same (no event). `SIGKILL` (signal 9) cannot be caught: pre-existing
destination files remain intact (never half-written), while an in-flight `.fymesher-tmp-*` file, already-renamed early
files of a multi-file `--out` command, or an external child / scratch dir (unless the caller kills the whole process
group) may remain on disk and no terminal event is written.

**Reference reader** `scripts/progress/reader.py`: `parse_line`, `ProgressState` (monotone overall, smoothed ETA,
`line()` = one-line terminal bar), `run_cli(cmd, on_event)` (runs the CLI with `--progress fd:N` on a private pipe),
`Forwarder` (a wrapper script's own stage list on top of the CLI calls it makes: it sets
`FYMESHER_PROGRESS=append:<private file>`, tails it and forwards). `scripts/lod/make_lods.py`, `scripts/router/route.py`
and `scripts/structure/run.py` take `--progress <T>` (same targets) and write the same event shape: make_lods one stage
per LOD (plus stage 0 `convert <input> to .glb` on non-`.glb` inputs), route.py one per arm (`arm 3 of 9: quad`),
structure/run.py `load` / `analyse` / `emit` (spike) or `load` / `terms`; `fraction` = the inner CLI run's `overall`,
`detail.inner` = its cmd / stage / fraction / event. `python3 scripts/progress/reader.py [FILE]` renders a stream as a
terminal bar.

## FYM-I14 additions (2026-12-15): the P1 progress + cancel protocol over the P3 / C1 / H1v / DG1 / I13 stages

- `decimate --prepass on|auto`: when the pre-pass runs, the decimate plan becomes `load`, `prepass`, `decimate`,
  `write` (without it the stream is P1's `load`, `decimate`, `write`); the `prepass` stage ticks once per clustering pass
  and per manifold-repair round, and its serial face / edge loops are cancel checkpoints (every 65,536 items).
- `clean` param `close: outer|force`: the closing rounds are the sub-stage `clean.close` (one tick per round; each
  round's seal-only clean pass runs muted under `progress::nest`).
- `clean` param `fill: fair`: the pierce / fold revert of the fairing is the sub-stage `fill.pierce_revert` (ticks over
  its at most 4 intersection sweeps of the fill faces; checkpoints in the kept-face scan).
- `diagnose` takes the global `--progress`; plan `load`, `diagnose`, `write`; the `diagnose` stage ticks once per
  analysis stage (15 at most; `detail.step` = the stage name, the same names as the report's `seconds` keys).
  `--json` / `--mark` are P1 outputs: written atomically (`.fymesher-tmp-*` + `rename`), removed on cancel when the run
  created them, a pre-existing file is left byte-identical; symlinks (also dangling) and an output equal to the input
  are refused with exit 2 (as before).
- `quad`: the parallel scale ladder (FYM-P2) ticks once per finished rung in the `integer` stage (a shared counter:
  rungs finish out of order), and every rung starts with a cancel checkpoint.
- Test hook (debug builds only): `FYMESHER_DEBUG_TEST_CANCEL_AT_STAGE=<stage>` requests a cancel at the first tick
  made inside `<stage>`; crates/fymesher-cli/tests/i14_progress_stages.rs uses it to show that each of the stages above
  stops at its own checkpoint within 1.5 s and leaves no output.

## FYM-FS11 additions (2026-12-15): whole-shape families priced by description length; `run.py --families`

Python only (`scripts/structure`), opt-in; default outputs unchanged.

- `run.py --families +name[,+name]` (terms engine, not with `--split`): opt-in term families join the search; today
  `+brep_patches` (FS10's patches bounded by feature curves). Unknown names exit 2. program.json gains
  `families_opt_in`.
- `terms.TermFamily.whole_shape` (default False): a whole-shape family is not in the greedy set search; its
  candidates compete with the finished greedy program (or the null program = the region cooked) by
  `terms.description_bits` / `terms.program_bits` (two-part MDL in bits: k/2 log2 n + coded residual; covered samples
  1 + 2 log2(1 + d/delta), uncovered or residual samples 3 log2(diag/delta); `docs/research/FS11_PRICED_PATCHES_v01.md`).
  `Program.mdl` = the comparison table, `Program.alternative` = the losing program. `Emission.residual_faces` marks
  faces that only copy the input (priced as uncovered).
- `terms_engine.emit_level`: a region decided that way is re-priced at every level (delta = max(h, CHORD_FRAC x level
  resolution)); program.json `levels[].per_region[].description_length` = {delta, whole_bits, whole_k, alt, alt_bits,
  alt_k, winner[, forced]}. When the shorter program cannot meet the level's budget (the level would decline) the
  whole-shape term is drawn (`forced`).
- `terms/patches.py`: `description_params(desc)` (honest parameter count: surfaces + profile / spline coefficients +
  arc / circle parameters + 3 per used corner); `description_ladder(V, F)` + `emit_ladder(desc, budget)` (coarse
  rungs: coplanar planes merged, small patches dissolved into the adjacent surfaces; a rung is kept only when it emits
  closed; opt-in through the region hint `patches_ladder`); `separable_parts(desc, V, F)` +
  `split_description(desc, part)` (a closed sub-shell standing on a plane patch along one loop -> part + rest, each
  closed, the part capped on the host plane).
- `patch_bench/run_patches.py --ladder` (emit from the ladder; levels.json `ladder` rows) and `--parts`
  (DIR/part<k>_<b>.obj + DIR/rest_<b>.obj, levels.json `parts` rows). `patch_bench/fs11_measure.py OUT --cli BIN`.
## FYM-H2 additions (2026-12-15): crease-aware `fair` hole fill

`clean.t210` param `fill: "fair"` now fills a hole that a crease crosses piecewise (Jun 2005, "A piecewise hole filling
algorithm in reverse engineering"): crease ends on the hole loop (kept edge with dihedral > 30 degrees, continued by a
second crease edge) are paired across the hole by direction (within 35 degrees of the chord) and dihedral sign, joined by
a cubic Hermite polyline at the loop density; three unpaired ends whose lines meet ahead of them are joined at that
corner. Each side is refined and faired on its own with the crease held. `minimal` and `refine` are unchanged; holes
without a crease are filled byte-identically to before. Method and bounds: `docs/design/HOLE_FILL_v01.md` section 6.

New report fields under `fill` (only with `fill: "fair"`, each only when non-zero / non-empty):

| key | meaning |
|---|---|
| `crease_patches` | fill patches filled piecewise |
| `crease_lines` | crease polylines restored across holes (pairs) |
| `crease_corners` | corners restored (three creases meeting inside a hole) |
| `crease_vertices` | vertices placed on restored crease lines / corners |
| `crease_declined` | `{reason: patches}` for patches with >= 2 crease ends filled in one piece: `unpaired`, `unpaired_not_3`, `corner_rejected`, `loop_not_simple`, `loop_size`, `ends_lt_2`, `split_failed`, `subloop_size`, `cut_edge_exists`, `subloop_dp_failed` |

Constants (`fymesher_core::fill`): `CREASE_DEG` = 30, `CREASE_PAIR_DEG` = 35, `CREASE_PAIR_DIHEDRAL_DEG` = 30,
`CREASE_MAX_LOOP` = 1,500, `CREASE_MAX_SUBLOOP` = 400. The fairing pierce guard's segment-triangle test now treats a
segment parallel to the triangle's plane (|det| <= 1e-12 |d| |e1| |e2|) as no hit.
Progress (FYM-H2m): with `fill: "fair"` the crease planning and piecewise sub-loop fills run as the sub-stage
`fill.crease` of `fill` (one tick per fill patch; the sub-loop DP checkpoints once per diagonal length).
Example: `fymesher clean in.obj -o out.glb --params '{"fill":"fair"}'`.
### FYM-P5v additions (2026-12-15): pre-pass default validation, origin-offset invariance, and P1 progress across all six commands

- **Measured defaults**: `visibility` summary (without `--scores`, `--glb` or `-o`) keeps `--prepass auto` above
  `--prepass-threshold` (4 000 000 faces: all 7 complex multi-layer / debris / open-scan / thin-sheet held-out cells
  stayed within `|hidden_area_share diff| <= 0.00114 <= 0.01` at `0.21x..0.62x` wall time). `voxel` flips back to
  `--prepass off` by default (thin wire / strut components narrower than a pre-pass cell were dropped on multi-part
  thin-wire inputs; `--prepass on|auto` remains opt-in alongside `decimate`, `quad`, `clean` and `run`).
- **Origin-offset invariance**: when an input sits far from the origin (where 1 ULP of world-space `f32` exceeds
  `1e-5 x` the bounding-box extent, e.g. `+10 000` units on a metre-scale model), `cluster_decimate` and the CLI's
  `input_closed` check recentre coordinates by the bounding-box minimum for the `f32` position weld, normal smoothing and
  cell quadric solve, then translate the reduced positions back (zero extra allocation on normal origin-centred inputs).
- **Reporting & P1 progress**: every command that runs the pre-pass emits one deterministic `stderr` line
  (`note: pre-pass reduced <in> -> <out> faces (--prepass <mode>, error bound <eb>; see prepass in the JSON)`), records
  `prepass` in `quad_report.json` when `quad` runs with `--prepass`, clarifies `clean`'s `prepass.meaning` (its counts and
  `topology` describe the simplified pre-pass surface, while `watertight_check.input_watertight` refers to the original
  input), and streams the `"prepass"` P1 stage (`decimate.prepass`, `quad.prepass`, `voxel.prepass`, `clean.prepass`,
  `visibility.prepass`, and `run`'s `"prepass"` step) with `exit 130` checkpoint cancellation.
## FYM-R5 / FYM-R5v additions (2026-12-15): router consolidation arm for generated meshes (`scripts/router/route.py`)

- `route.py --consolidate auto|off|on` (`on` added by FYM-R6; default `off` after FYM-R5v held-out validation; `route.route(..., consolidate=)`;
  `auto` = opt-in signal-gated consolidation for generated meshes).
  Arbiter mode only. When `--consolidate auto` is set and the rule fires (or with `--consolidate on`), ONE extra candidate runs after the leaf picks:
  `route.CONSOLIDATE_ARMS` `tris` -> `recipe:recipes/gallery/generated_consolidate_decimate.json` (zip -> skin.outer ->
  clean.t210 keep_closed -> decimate.qem with the `qem_balanced` parameters), `quads` ->
  `recipe:recipes/gallery/generated_consolidate_quad_noise.json` (same consolidation -> quad.route_a with
  `close.noise_quad_edges: 2`). Family `consolidate` (new row of `route.FAMILY_BY_MODULE`: `weld.components`); a purpose
  whose family list excludes it skips both the arm (`consolidate.skipped`) and the watertight preference. The arm is
  additive: it is not a leaf pick, does not stop the widening wave or the second try, and its wall time does not count
  against them (same handling as `--families +structure`).
- Signal of `--consolidate-rule r5` (since FYM-R6 the default rule is `layers`, see the FYM-R6 section) (`route.CONSOLIDATE_RULES`, fires when ANY rule holds; a missing value never fires):
  `buried_under_main_body` = components >= 2 and `components_fully_hidden` >= 1 and `largest_component_area_share`
  >= 0.5; `split_patches_of_one_body` = components >= 2 and `components_welded` == 1 (`fymesher info --weld
  route.WELD_REL x bbox_diag`, `WELD_REL` = 1e-5). Values: `route.consolidation_signals(info, info_welded,
  visibility)`; `route.consolidation_fires(sig) -> (fired, trace)`. `CliBackend.measure_consolidation(mesh, props)`
  runs `fymesher info --weld` and `fymesher visibility` only for 2+ components (1 component: no call; the `info` of
  `measure()` is reused; a sub-report CLI failure such as `--weld` collapsing all faces to 0 records `None` + `errors`
  without aborting the route).
- Watertight preference of `--wt-preference banded` (`route.apply_watertight_preference`, `WT_MAX_LOSS_DB = 1.0`; since
  FYM-R7v the default `--wt-preference` is `absolute`, see the FYM-R7 / FYM-R7v section below): on a fired input (when the
  purpose allows `consolidate`), if any guard-passing row is watertight and its `mean_vis` is within `+1.0 dB`
  (`1.122x`) of the best guard-passing non-watertight row, every guard-passing non-watertight row gets
  `route.WT_PREFERENCE_REASON`; when the best watertight row exceeds `+1.0 dB` loss against the best open row, open
  rows are kept and `skipped_loss_db` is recorded. Under `banded`, not applied when the signal did not fire or with `--consolidate off`.
- `route.json` gains `consolidate`: {`mode`, `fired`, `arm`, `signals`, `rules` (per rule: tests with measured
  values), `seconds_signal`, `commands`, `watertight_preference`: {`demoted_rows`, `reason`, `max_loss_db`, optional
  `skipped_loss_db`}, optional `skipped`}.
- Measurement scripts: `scripts/router/r5_signals.py`, `r5_table.py`, `r5_eval.py`; data
  `scripts/router/data/r5_{split,signals,eval_held_tris,eval_held_quads}.json`.
  Status and numbers: `docs/status/FYM-R5-consolidate-arm.md`, `docs/status/FYM-R5v.md`.
- Progress / cancel (FYM-R5m, with FYM-P1's `--progress`): with `--consolidate auto` the signal measurement is its own
  wrapper stage `consolidation signal` (index 1 after `measure`; rule `r5`: its `info --weld` / `visibility` calls are forwarded; rule `layers`: one `diagnose` call),
  and a fired consolidation candidate is one of the planned `arm i of N` stages (N counts it). All of its CLI calls run
  through the bounded runner, so a cancelled route (SIGINT / SIGTERM) kills them and exits 130 with no routed output.

## FYM-B5 additions (2026-12-15): the Mesh panel on big meshes

User page: `docs/blender/N_PANEL_v05.md`. Pure parts (no bpy): `blender_addon/fymesher_blender/progress_view.py`
(`FileTail`, `ProgressFold`, `eta_allowed`, `NO_SIGNAL_S = 5`, `ETA_CMDS = decimate, uv, quad`), `live.py`, `meshing.py`.

- `live.Job(cmd, workdir, progress=True, steps=[...])`: appends `--progress <workdir>/_progress.jsonl` (step i > 0:
  `_progress_<i>.jsonl`, stdout `_stdout_<i>.txt`) to every step; `poll()` folds new lines into `job.fold` and starts
  the next step after exit 0. `request_cancel()`: first call SIGTERM to the process group (`kill_at = +15 s`,
  `AUTO_KILL_S`), second call SIGKILL at first + 3 s (`SECOND_CANCEL_KILL_S`); `kill_now()` SIGKILL at once. Children
  start with `PR_SET_PDEATHSIG = SIGTERM` (Linux; `pdeathsig=False` turns it off). `cancel()` (blocking, Live
  re-runs) is unchanged.
- `live.LiveScheduler.request_cancel(key)` (the Cancel button, Esc): state `cancelling`; when the group is gone the slot
  is `cancelled` with `progress_view.cancel_message(rc, signals)` (`cancelled (exit 130, SIGTERM)`), `last_exit` = the
  exit code, the finisher is NOT called, the work dir is removed. `cancel_running()`, `kill_all_now()` (Blender exit /
  load_pre), `view(key)` (the progress view dict: factor, text, stage, percent, eta_s, elapsed, no_signal, silent_s),
  `tick_ms` / `finish_ms` (tick durations without / with a finisher).
- `meshing`: `diagnose_cmd`, `diagnose_summary` (watertight, lines, findings with their first command, mark
  faces_per_class), `defect_class_of`, `clean_close_params(close, keep_uvs)` (`{"close": "outer"}` + `cut_nonmanifold:
  false` under --attributes), `prepass_args`, `prepass_problem`, `PREPASS_WARN` (FYM-P5 numbers), `cli_has_flag(cli,
  sub, flag)` (parses `<sub> --help`, cached), `route_supports_consolidate(root)`, `router_cmd(..., generated=True)` ->
  `--consolidate auto` (ValueError when route.py lacks it), `keep_uv_floor(doc)` / `keep_uv_floor_line`,
  `mesh_file_faces(path)` (PLY header / glTF accessors / OBJ `f` lines), `file_space`, `preview_cmd`, `export_fit`.
  `commands.clean_recipe(..., extra=)` merges extra `clean.t210` params.
- `mesh_panel` (Blender): operators `fymesher.diagnose`, `fymesher.use_file` (an Empty with `fymesher_file`,
  `fymesher_file_faces`, `fymesher_file_faces_how`), `fymesher.watch_jobs` (modal, Esc -> `cancel_running`, every event
  passes through); `fymesher.mesh_run(box="diagnose")`; `fymesher.mesh_cancel` now calls `request_cancel`. New
  `Object.fymesher_mesh` props: `clean_close`, `router_generated`, `decimate_prepass` / `quad_prepass` /
  `voxel_prepass` (off / on / auto), `import_reduced`, `preview_faces` (200,000), `out_dir`, `diag_self_intersections`,
  `diag_visibility`. Result props: `fymesher_full_result` (reduced import), `fymesher_keep_uv_floor`; source props:
  `fymesher_diagnose` (JSON summary), `fymesher_keep_uv_floor_decimate`. Defect overlay objects carry
  `fymesher_defects_of`, `fymesher_defect_class`, `fymesher_defect_faces`. `mesh_panel.EXPORT_TIMES` records every
  object export (kind, faces, seconds).

## FYM-DG2 additions (2026-12-15): `fymesher diagnose` second pass (body role, plan, mark caps, layers)

All additions are new keys; every DG1 key stays (docs/schemas/diagnose.schema.json only gained keys).

- `components.items[i].role` = `body` | `part` | `sheet` | `debris`; `.flags` ⊂ {`open`, `inverted`, `flat`,
  `non_manifold`, `hidden`, `small`}; `.boundary_length`, `.boundary_ratio` (= boundary length / sqrt(area)).
  `components.body` = id of the body or null; `by_role`, `by_flag`; constants `body_min_share` (0.5: the largest
  component by area is the body when it holds >= 0.5 of the area or of the faces) and `sheet_min_boundary_ratio` (1.0).
  `class` keeps its DG1 values, with two deliberate changes: the body is `body` whatever its defects (DG1: an open body
  was `open_sheet`), and an open non-body component is `open_sheet` only when its boundary ratio is >= 1.0 (else it
  keeps its solid class + the `open` flag). `orientation.inside_out_components` now counts every component flagged
  `inverted` (also an inside-out body).
- `layers` (on by default; core `DiagParams::layers`): `{computed, sampled_faces, stride, reach, pairs, by_verdict,
  double_shell_area_share, thresholds, items[]}`. Per sampled face (stride sample, at most 2 M faces) one ray along
  +normal and one along -normal (reach = bbox diagonal); the first face hit sharing no vertex gives the gap to the next
  layer and the normal relation (central ray of the shape diameter function, Shapira, Shamir, Cohen-Or 2008, Vis.
  Comput. 24(4):249-259). Rows per component pair `{a, b, kind: pair|self, gap_mean, gap_rel, gap_cv, aligned_share,
  parallel_share, coverage_a, coverage_b, area_ratio, nested, volume_share, gap_per_edge, area_share, small,
  verdict, nested_verdict, gap_p10, gap_p50, gap_p90, gap_spread, aligned_share_45, area_a, area_b, diag_a}`; verdict:
  `offset_shell` (coverage of the smaller side >= 0.8, share aligned within 45 degrees >= 0.7, robust gap spread
  (p90 - p10) / p50 <= 1.5 from a quarter-octave histogram, median gap <= 0.02 x the larger side's bbox diagonal, area
  ratio >= 0.5; self rows: >= 0.5 of the component is a thin aligned layer of itself (one nearest sample per face) and
  the spread bound; 0.7 and 1.5 were chosen on the tune half of the FYM-DG2 pre-registered set), `cavity`
  (closed, inside the other's bbox, negative volume), `inner_part` (closed, inside, positive volume), `unclear`.
  Known limit: a deliberately thin closed wall looks like a back-to-back double skin (`offset_shell`).
- `route_signals` (null when the layer pass is off): `double_shell_area_share`, `offset_shells`, `inner_parts`,
  `inner_parts_small` (debris-sized), `cavities`. New finding `double_shell_layers` (count = offset_shells).
- `verdict.plan[]`: `{step, rule, command, does, addresses, why, seconds_estimate, time_class, time_source}` from the
  data table `diagnose::plan::PLAN_RULES`, tried in order (what to do first); a rule whose findings are already
  addressed is skipped. `verdict.unaddressed[]`: `{finding, reason}`. `verdict.findings[i].commands[0]` is now the
  plan step addressing that finding (`plan_step` = its number) when there is one. Every command line of both tables
  runs on main (test `dg2_plan_commands_run`).
- `--mark-max-faces N` (default 300 000, 1..=50 000 000): half the cap for the defect faces (water-filled between the
  classes; inside a class spread over its clusters, even stride, never the first N), the rest for the 2 rings.
  `mark.max_faces`, `mark.truncated` = `{class: {shown, total}}`; `truncated_classes` stays.
## FYM-D3 additions (2026-12-15): plain decimation on noise-free dense meshes

- Cause (measured, `FYMESHER_DECIMATE_COUNTS`): inside an exactly flat region every collapse costs 0 and keeps costing
  0, so the queue's tie order (edge key, lowest vertex id first) let one vertex absorb its neighbours over and over: a
  fan of hundreds of faces (max valence 457 on a noise-free 200k fandisk vs 14 with noise), every pop / link check /
  normal check over that fan, about 20 refused pops per accepted collapse and a queue 12x the edge count.
- `DecimateParams::zero_ties_by_length: bool` (default `false` = the legacy order): when set and the input has at least
  `decimate::ZERO_TIE_MIN_FACES` (20 000) faces, candidates of cost exactly `+0.0` pop shortest edge first, then by edge
  key (a deterministic rule; every other candidate keeps the (cost, edge key) order). Set in FYM-D3 by `fymesher decimate`
  (plain, `--prepass`, `--weights`, `--controls`) and by the `decimate.qem` router step (so `builtin:decimate`), and
  extended in FYM-D4 (below) to `decimate.qem_vis` and unguarded remesh pre-decimation; not set by the remaining
  internal callers (quad / guarded-remesh / field pre-decimation, `working_copy`, `--attributes` decimation, multipart). The
  choice follows the "well-shaped triangles when the objective is constant on coplanar vertices" rule of Lindstrom &
  Turk 1998 (section 4.2.5, there for the placement), here for the queue order; Garland & Heckbert 1997 do not specify
  a tie order.
- Outputs: identical to main on inputs without exact zero-cost ties; inputs of >= 20 000 faces with such ties (noise-
  free CAD, scans with flat cuts such as the Stanford dragon / buddha bases) get a different, equally valid result.
- Diagnostics: `FYMESHER_DECIMATE_COUNTS=1` (stderr only, output bytes unchanged) prints one line
  `decimate_counts {pushes, pops, stale, not_edge, accepted, max_valence, max_heap, zero_cost_pops}` per QEM run (also
  `DecimateDetail::loop_counts`). `FYMESHER_DECIMATE_TIES=key|length` forces the legacy / the length order everywhere
  and therefore CHANGES output bytes; since FYM-D4 it says so (one stderr line, `tie_order` in the report).
- Same bytes, less time and memory (all callers): the queue is a 4-ary heap pre-sized with +12.5 % headroom above the
  initial edge count; before a push would double a full heap buffer the stale entries are dropped (if > 87.5 % are
  still live, exact +25 % headroom is reserved so shallow decimations never thrash `retain`); the edge
  incidence arrays are freed before the queue is allocated; vertex->face lists are allocated at their exact length;
  `decimate::try_decimate_owned(TriMesh, ..)` (used by the CLI and `decimate.qem`) reuses the input's buffers instead
  of copying them. Measurements: `docs/status/FYM-D3-flat.md`, `docs/perf/study/d3_decimate_20261215.csv`.

## FYM-B6 additions (2026-12-15): the Blender add-on's fast mesh bridge (Python only)

Two new add-on modules; the Mesh panel (`mesh_panel.py`) uses them for every hop between Blender and the CLI. No CLI
change: the CLI already reads PLY / OBJ / GLB and writes OBJ / GLB.

- `blender_addon/fymesher_blender/fast_io.py` (numpy only, importable without Blender):
  - `MeshData(positions (V,3) f32, corner_verts (L,) i32, poly_sizes (F,) i32, edges, corner_edges, attrs, materials,
    meta)` and `Attr(name, domain, data_type, values)`; `check_topology`, `tri_mesh_data(positions, tris)`.
  - `write_ply(path, md, container=True)`: binary little-endian PLY, `vertex` (float x y z) + `face`
    (`list int int vertex_indices`). `container=True` adds `fym_poly`, `fym_edge`, `fym_corner_edge` and one
    `fym_attr<k>` element per attribute, described by one `comment fym_meta <json>` line: a LOSSLESS Blender mesh that
    the CLI still reads (its PLY reader skips unknown elements). `read_ply(path)` reads it back (or any binary LE PLY
    with fixed-size elements and uniform faces).
  - `read_obj_fast(path)`: OBJ `v` / `f` -> MeshData (polygons kept; `a/b/c` tokens, negative indices, CRLF, tabs);
    equal to `mesh_bridge.read_poly_obj`. `write_obj_fast(...)`: the same text as `mesh_bridge.write_obj`.
  - `GlbMesh`, `write_glb(path, g)`: one node (the world matrix as `matrix`, Y-up), one primitive per material,
    glTF vertices = distinct (vertex, NORMAL, TEXCOORD_0..3, COLOR_0) corner tuples (bitwise), V stored as 1 - v.
    `read_glb_full(path, weld=True, zup=True)`: every triangle primitive, node matrices applied, per-corner UVs /
    colour / normals, material per triangle; `weld` merges bit-identical positions (the importer's merge_vertices);
    `zup=False` keeps the stored axes (a GLB the CLI wrote from an object-space input). `glb_info(path)`: skins,
    textures, morph targets, non-triangle primitives, material names (header only). `indices_to_int32(idx)` (FYM-F3):
    an index array becomes int32 for Blender, and an index beyond 2^31 - 1 raises `ValueError` ("vertex index beyond
    2^31-1: Blender meshes cannot hold it") instead of wrapping (used by `fast_mesh.mesh_from_glb`).
  - `unique_rows`, `split_vertices`: exact (bitwise) row dedupe by a 64-bit hash sort, verified, with a raw-sort
    fallback on a real collision.
- `blender_addon/fymesher_blender/fast_mesh.py` (bpy): `source_mesh(obj, evaluated=True)` (context manager: the
  evaluated mesh when the object has viewport modifiers, else `obj.data`), `tri_arrays(me)` (= loop_triangles),
  `mesh_data(me)` (lossless), `glb_mesh(obj, me)`, `new_mesh(name, md)` (foreach_set; polygons stay polygons; edges,
  corner edges and attributes restored bit for bit), `mesh_from_glb(name, g, materials=resolver)`,
  `set_corner_normals(me, normals)` (FLOAT_VECTOR `custom_normal` corner attribute: Blender 5 free normals, exact),
  `STAGES` (stage timings).
- Mesh panel: geometry boxes send `in.ply` (object-space triangles; was `in.obj`), decimate / voxel write `out.glb`
  (was `out.obj`; bit-identical positions and triangles), the reduced preview is `preview.glb`; quads, the router's
  and the function search's results stay OBJ (the function search still gets `in.obj`: scripts/structure/run.py reads
  OBJ / glTF only). Attribute boxes send a native GLB (the glTF exporter only for an object with a deforming armature)
  and import results natively (the glTF importer only for skins, morph targets, non-triangle primitives, or textures
  whose materials are not the source's). `mesh_panel.EXPORT_TIMES` / `IMPORT_TIMES` record kind, faces, seconds, via.
- Preferences: `legacy_bridge` (default off; or env `FYMESHER_LEGACY_BRIDGE=1`): the pre-B6 bridge (OBJ text +
  from_pydata, glTF exporter / importer). `bridge_evaluated` (default on): send the evaluated mesh; off = the base mesh
  as before B6. Guides (quad) and Protect (decimate) always use the base mesh.
- Tests: `blender_addon/tests/test_fast_io_b6.py` (13, no Blender; the CLI one needs FYMESHER_BIN),
  `blender_addon/tests/blender_b6_suite.py` (22 checks, `-m blender`, test_blender_b6.py). Bench:
  `scripts/blender_bridge/b6_bench.py`, `scripts/blender_bridge/b6_panel_e2e.py`. User page:
  `docs/blender/N_PANEL_v06.md`.

## FYM-UV4: developable charts, quad-loop charts, upright orientation, mirror stacking (`fymesher uv`, opt-in)

Four switches of `fymesher uv` (and the same keys in `--params` / the `uv.unwrap` module's `uv` object); every one is
off by default and the default output is byte-identical to the FYM-UV2 unwrapper. Design and sources:
docs/design/UV_UNWRAP_UV4.md.

| flag | `--params` key | what it does |
|---|---|---|
| `--developable` | `dev.on` (+ `feature_deg` 30, `defect_deg` 1, `fit_deg` 3, `min_faces` 2) | regions bounded by feature edges (dihedral > `feature_deg`) whose interior vertices have angle defect <= `defect_deg` are unrolled isometrically (stretch 1); a tube / ring is cut along the shortest path between its rims first (a ruling on a cylinder); a region that does not unroll validly is split twice, then left to the default charts |
| `--quad-loops` | `quad.on` (+ `pair_deg` 25, `consecutive_deg` 45, `min_share` 0.5, `max_linf` 1.25, `merge` true, `rect_only` false) | on quad / quad-dominant inputs (triangle pairs re-joined to quads: consecutive fan pairs as a loader writes them first, within `consecutive_deg` of a right angle; other pairs within `pair_deg` and only across the longest edge of both triangles): motorcycle-graph patches, each rectified to an axis-aligned grid (column widths / row heights = mean 3D edge lengths): every edge loop is a straight U or V line; a patch above `max_linf` is cut along its middle loop; neighbours whose union still embeds in one grid are merged (`rect_only`: only unions that are full rectangles) |
| `--upright`, `--up-axis x\|y\|z\|-x\|-y\|-z` | `orient.upright`, `orient.up` (default `[0,1,0]`) | after the minimum-area rotation each chart is turned by quarter turns so world up points to +V; the packer then places charts without turning them |
| `--stack-symmetric` | `stack.symmetric` (+ `tol` 1e-5 of the bbox diagonal, `min_paired` 0.3) | finds the best mirror plane (coordinate + principal planes, each through the area centroid, the vertex mean and the middle of the extent); when >= `min_paired` of the area pairs, only one half is unwrapped and every mirrored face takes its partner's corner UVs. BREAKS UNIQUE BAKING (both halves share texels); the copies are wound the other way in UV |

Report additions (present only when the switch is on): `report.dev` {charts, faces, planes, cylinders, cones, other,
exact, cut_edges, fallback_regions, curved_faces}, `report.quad` {quads, quad_share, extraordinary, trails, patches,
splits, merges, charts, faces, fallback_faces}, `report.upright_turned` (charts turned), `report.stack` {plane
[nx, ny, nz, d] or null, stacked_faces, stacked_area_share, paired_share}. With stacking, `flipped` / `overlapping` in the
report are those of the unwrapped half (0); the stacked copies are by construction mirror images of it. Progress:
sub-stages `uv.charts.quadloops`, `uv.charts.developable`, `uv.charts.segment` of `uv.charts`.

## FYM-Q5 additions (2026-12-16): quad budgets in any order; budget misses are reported

- `fymesher quad --budgets` (and every route-A caller: `quad::quad_remesh*`, `quad.lod_dir`, the guided modes, route
  B's route-A guard / fallback) accepts the budgets in any order. The LOD chain extracts at the LARGEST budget and
  reduces each LOD from the one before it, so it runs from the largest budget down; `lod<k>_*` and `lods[k]` are still
  for the k-th budget as given. Before FYM-Q5 the chain ran in the given order and extracted at the FIRST budget, so an
  ascending list (`250,1000,4000`) gave every LOD about the first budget (248 / 248 / 246 triangles on
  khr-water-bottle). A non-increasing list runs exactly as before (byte-identical output).
- `quad_report.json` `report.chain_order` (omitted when the given order already was non-increasing): the LOD indices
  in the order the chain ran them (largest budget first, ties in the given order). `lods[k].carried` keeps its meaning:
  this LOD is the input of the next LOD of the CHAIN (it is not a miss flag; false only when the LOD fell back to
  triangles and `chain_skips_fallback` is on).
- Budget band: a LOD meets its budget when `(1 - BUDGET_TOL) * budget <= tris <= budget`, `quad::BUDGET_TOL = 0.10`
  (the band the ring collapse aims at). A LOD outside it gets `lods[k].budget_miss = {reason, tris_in, ratio}` and its
  index in `report.budgets_missed`; both are omitted when every LOD is inside (the report of such a run is unchanged).
  `reason`: `over_budget` (the reduction stopped above the budget, e.g. locked guide lines, or a repair added faces) |
  `input_below_budget` (the mesh this LOD is reduced from, the extraction or the previous LOD of the chain, already had
  fewer triangles than the band: a LOD is never refined up) | `reduced_below_budget` (the input was inside or above the
  band, the ring collapse and the repairs after it ended below). `tris_in` = `reduce.tris_in`. In the guided half /
  seam modes the band is checked on the mirrored (final) LOD against the full budget; the reason uses the half's own
  chain pair (`reduce.budget`, `reduce.tris_in`).
- CLI: each missed LOD is named on stderr (`quad: LOD k has T triangles for budget B (ratio r; reason; it was reduced
  from N triangles)`) and the stdout summary gets `lods[k].budget_miss`, `budgets_missed` and `chain_order` (only when
  present). The band itself does not change the exit code: a LOD below the band or at most 10 % above its budget is reported
  with exit 0. Since FYM-BH1 a LOD with more than budget x (1 + `quad::BUDGET_TOL` = 0.10) triangles exits 4 (written;
  `--allow-over-budget`: exit 0; see "FYM-BH1" below).
- Not affected (checked): `fymesher voxel --budgets` decimates every LOD from the one voxel surface (order-independent;
  `250,1000,4000` and `4000,1000,250` give the same files, swapped); `scripts/lod/make_lods.py --faces` refuses a list
  that is not distinct and decreasing (exit 2) and does not call `quad --budgets`.


## FYM-F1 additions (2026-12-16): fixes from the third-model review of 2026-12-15

- **WATERTIGHT RULE on every mesh writer (review LC3).** `visibility --glb / -o` and `field --predecimate`'s
  `<out>/work.glb` now run the post-condition too: `watertight_check` in the JSON, exit 3 when a closed input gives an
  open written mesh, `--allow-open` (new flag on both) accepts it. The visibility check compares the written mesh with
  the welded input (the direct path writes the input itself, so it can only fail after the pre-pass). A table test
  (`crates/fymesher-cli/tests/f1_findings.rs`) lists every subcommand from `fymesher --help` as a mesh writer or not
  (with the reason) and runs every writer once with the debug-build hook `FYMESHER_DEBUG_TEST_FORCE_OPEN=1` (every
  checked output reported open): a writer that skips the check fails it. Not covered: `bench` (benchmark harness) and
  `diagnose --mark` (a selection of defect faces, open by design).
- **`visibility` pre-pass fallback (review LA1-2).** When the pre-pass ran (`--prepass on`, or `auto` above the
  threshold) and its result is not clean (the manifold repair gave up: `bad_edges_last > 0`, or a closed input came out
  not watertight), visibility runs on the input mesh instead: one stderr line `note: the pre-pass result is not clean
  (...)`, `prepass.ran` true, `prepass.fallback` = the reason, `faces` and the per-face outputs refer to the input faces
  (`face_order: input`). A clean pre-pass result is used as before (same numbers). Hidden experimental flag
  `--prepass-cell-size S` (all pre-pass commands): a fixed grid cell size, one pass (tests and comparisons).
- **Closed stderr (review LA3-1).** A stderr write that fails (the reader of `2>&1 | head` is gone) no longer panics:
  the line is dropped and the run keeps its real exit code (it was 101).
- **Hole fill guards before the fairing (review LA2-1, LA2-2).** `fill: fair`: a crease plan (FYM-H2) whose piecewise
  fill (restored crease lines / corner + sub-loop fills) crosses more kept faces than the one-piece fill the seal
  checked is not used: the one-piece fill is filled and faired instead (`seal.fill.crease_declined.pierced`).
  `fill: refine` and `fair`: a relaxation swap whose two new triangles cross more kept faces than the two old ones is
  refused (`seal.fill.relax_pierce_refused`, absent when 0). Kept faces = those near the fill patches (boxes grown by a
  quarter of the patch diagonal).
- **`uv` report (DG2 section 7).** `flipped` / `overlapping` / `out_of_bounds` are the counts of the atlas that is
  written (always 0 on success); what failed repair rounds found and fixed is in `flipped_repaired` /
  `overlapping_repaired` / `out_of_bounds_repaired` (absent when 0). Faces of zero 3D area are not flips
  (`degenerate_faces`, absent when 0). Before, a run that needed a repair round reported the failed round's count (a
  public lantern model: `flipped: 1`, exit 0, with 0 flipped faces in the file).

## FYM-DG3 additions (2026-12-16): the diagnose plan does not destroy and does not name no-op steps; `clean` `keep_inner_parts`

No `--help` text changed. Default outputs: only `fymesher diagnose`'s `verdict.plan` / `verdict.unaddressed` (and the
`commands` of the findings, which repeat the plan step); every other command's default bytes are unchanged (14
default invocations `cmp`-identical to main 770254b, FYM-DG3 hand-back).

- **`clean.t210` param `keep_inner_parts`** (FYM-K1: now an alias of `inner_parts: keep|drop`, whose default is keep,
  see "FYM-K1 additions"; the DG3 text follows: default false; not written to the report's `params` when off; set with
  `fymesher clean --params '{"keep_inner_parts": true}'` or `run builtin:clean --set clean.keep_inner_parts=true`):
  components that diagnose's layers verdict calls `inner_part` (closed, bbox nested in a larger component, positive
  enclosed volume, not an offset shell of it, not debris-sized: `diagnose::layers::inner_part_components`, the same
  code diagnose runs) and that are consistently oriented closed 2-manifolds are set aside before the passes and appended
  unchanged at the end (positions bit-copied; with `--attributes` their corner tables too). The visibility drop, strip,
  seal, `keep_closed`'s restore and `close: outer`'s skin.outer never see them. Cavities (inward-facing nested shells),
  offset shells and debris-sized parts are cleaned as before. `keep_closed` is independent (it restores dropped walls of
  the remaining mesh). Report key `inner_parts_kept` = `{found, components, faces, not_oriented, seconds}`; module counts
  `inner_parts_found`, `inner_parts_kept`, `inner_parts_kept_faces`; `run --attributes` clean report
  `inner_parts_kept`. Measured on the Khronos barn lamp: plain clean 10,203 -> 7,436 faces (the 280-face part inside the
  glass is gone), with the param 7,716 faces, watertight, one inner part found by diagnose in the output.
- **Plan table** (`diagnose::plan::PLAN_RULES`, data only; FYM-K1: the `keep_inner` forms are gone, every clean form
  keeps by default and states `keeps_inner_parts`, the step names the plain command): each rule states `drops_inner_parts` and its `keep_inner`
  form. When `route_signals.inner_parts >= 1` a step whose command can drop closed hidden components runs in its
  `keep_inner` form and gets `caution` = "this input has N deliberate inner part(s) ..." (N = distinct components; the
  plan step key `caution` is new, null otherwise). The consolidation recipe (`generated_double_shell`) is named only
  when the double shell is made of two or more components (new measure `pair_double_shell_area_share` >= 0.5): on a
  one-component double shell (a thin wall, a skin folded back) clean, `close: outer`, the recipe and voxel all return the
  same surface (measured on the trellis bowl), so `double_shell_layers` goes to `verdict.unaddressed` with that reason.
  `multi_layer_open_shell` is split the same way (the self case keeps `close: outer` for its open edges but does not
  claim the double shell). New rule `closed_one_body_noisy` (before `closed_but_noisy`): a closed ONE-component input
  that is not watertight gets `clean --params '{"close": "outer"}'` (the closing rounds after the clean passes in the
  same run): plain clean left 569 open edges on the Stanford happy buddha, this 0 (57.5 s vs 54.4 s, 1.09 M faces).
  Multi-part closed inputs keep plain clean (skin.outer would merge their parts).
- Test `dg3_plan_cli.rs` runs every emitted plan step on fixtures of each class (open lamp with a bulb, closed noisy
  lamp, two-component double shell, one-component thin bowl, closed one-body scan, closed two-part input), chained,
  diagnoses each output and fails when the summed count of the findings the step addresses does not drop or when a
  deliberate inner part is lost.
- `fymesher voxel`: an error message with a computed cell (no `--cell`) printed the cell as `0.0.19e17`; the 17+-digit
  shortening now works on whole number tokens (decimals print with 6 significant digits: `cell 0.0019`).

## FYM-C3 additions (2026-12-15): `close: outer` self-crossing resolution (one skin not yet reached); exact clean ray speed-ups

`clean --params '{"close":"outer"}'` (and module `clean.t210` / `run --set clean.close=outer`) only; default
`clean` outputs are byte-identical (no output of a run without `close: outer` changes).

- (FYM-C3b: opt-in, key `close_resolve_fill_crossings`; see the FYM-C3b section) Self-crossings of the fills: after the forced closing round, the fill faces (every seal fill of the run, forced or
  not) that cross faces of their own vertex-connected part are cut by a local mesh arrangement and the outer boundary of
  "winding number > 0" is kept (Zhou, Grinspun, Zorin, Jacobson 2016, "Mesh arrangements for solid geometry",
  sections 4-5; Jacobson, Kavan, Sorkine-Hornung 2013 generalized winding numbers; Shewchuk 1997 exact orient3d /
  orient2d through crate `robust`). Crossing pairs are grouped into regions (overlapping boxes); every face whose box
  touches a region forms the soup; every crossing inside the soup is cut (faces of one part against each other
  included, triple points shared by the three faces), each touched face is re-triangulated by a constrained Delaunay
  triangulation (crate `spade`), and each patch is kept when the winding number of the whole surface just outside it is
  < 1/2 and just inside it >= 1/2. A region whose result does not join its surroundings as a closed manifold is tried
  with a bigger box (x1, x3, x9 of its extent), else left as it was. Report: `close.self_crossings`
  (`skin::SelfCrossReport`: `pairs_before`, `regions`, `regions_resolved`, `regions_failed` {reason: count},
  `faces_cut`, `faces_dropped`, `faces_new`, `triple_points`, `pairs_after`). Crossings between two parts are left to
  `skin.outer`.
- (FYM-C3b: opt-in, key `close_skin_arrangement`) `skin.outer` under `close: outer` runs with the new
  `SkinParams::resolve_crossings` (not written when false, so the module's default params keep their bytes): a pair whose pairwise cut
  fails (`retriangulation`, `face_pair_points`, `not_closed_manifold`, `no_curve`: one solid is not embedded, e.g. a
  thin folded flap whose own faces cross inside a face of the other) is cut by the same local arrangement (every face
  of the smaller solid plus the faces of the other whose boxes touch its box) and labelled by the winding number of
  both solids. Report: `skin.arranged_pairs` (absent when 0); the arrangement's failure reasons join
  `failed_reasons` (`attempt<k>:<reason>`).
- (FYM-C3b: replaced) C3's opt-out key `close_keep_crossings` never reached main; the two steps above are opt-in
  keys now (FYM-C3b section).
- `fymesher_core::skin::{seed_crossing_pairs, resolve_self_crossings, SelfCrossReport}` are public (exact crossing
  pairs of a mesh with a seed set; the region resolution on any closed surface).
- Diagnosis aid: with `FYMESHER_SKIN_DUMP_DIR=<dir>` every pair `skin.outer` leaves apart is written as
  `<dir>/pair<k>.obj` (groups `a`, `b`: the faces whose boxes touch the other solid; full f64 precision) and
  `pair<k>.txt` (why each attempt failed, with the face and the CDT failure: `crossing_constraints`, `same_2d_point`,
  `area_mismatch`, ...). Off when unset.

Exact speed-ups of the clean visibility stages (same booleans, same bytes; every clean, default on):
- Hinted occlusion walk (`Bvh::occluded_hinted`): for the bundle of rays one face shoots from one origin, the subtree
  above the leaf that blocked the previous ray is walked first; a hit there counts only when every ancestor box passes
  the same slab test the full walk applies, else the full walk runs (occluder caching, Haines and Greenberg 1986). The
  boolean is the OR of the same per-triangle tests over the same reachable triangles, independent of walk order.
- Escape memo (C2's idea): per face key the index of the ray that escaped in the k1 / k2 stage of the previous pass;
  the next pass tries that ray first ("any ray escapes" does not depend on the order).
- Measurement switches (environment, no output change): `FYMESHER_CLEAN_RAY_HINT=0` (plain walk),
  `FYMESHER_CLEAN_RAY_WIDE=0` (hinted binary walk instead of the default 8-wide walk),
  `FYMESHER_CLEAN_RAY_HINT_UP=<n>` (hint height above the blocking leaf, default 4), `FYMESHER_CLEAN_ESCAPE_MEMO=0`.
- Not used: an enclosure early-out for the k2 stage ("a face inside a closed hidden layer cannot be visible"): the
  f32 ray test is not watertight (`Bvh::occluded_slack` doc: a ray through a shared edge can slip through a closed
  surface), so the early-out could hide a face the rays see: not the same verdict.

## FYM-C3b additions (2026-12-16): the two `close: outer` steps of FYM-C3 are opt-in; their regression fixed

`clean --params '{"close":"outer"}'` without the new keys gives FYM-C1 / C2's result again, byte for byte (C3's
two steps were on under `close: outer`; they now need their own key). Default `clean` outputs and `close: outer`
outputs are byte-identical to the base (owner reference, 18 public models, 14 default invocations).

- New `clean` keys (bool, default false, not written to the report's `params` while false; listed in the module
  schema so a recipe step can set them; only with `close: outer`):
  - `close_resolve_fill_crossings`: FYM-C3's resolution of the fills' self-crossings before `skin.outer` (local
    arrangement, winding-number label). Report `close.self_crossings`.
  - `close_skin_arrangement`: FYM-C3's arrangement fallback inside `skin.outer` for a pair whose pairwise cut fails
    (`SkinParams::resolve_crossings`). Report `close.skin.arranged_pairs`.
- Guards (only when one of the keys is on; every output must be watertight):
  - every check counts in the weld of the written file (f32 positions, `watertight::topo_summary`): FYM-C3's
    regression on the owner reference (one edge with four faces) was two curve points of a pairwise cut 1.2e-8 apart,
    distinct in f64, one position in the written f32 file. New `SkinParams::check_f32` (opt-in, not written when false;
    on under either key): a merged pair whose new points land on another vertex's f32 position is a failed attempt
    (perturbation retry, then the pair stays apart). Both arrangement paths refuse such a result too
    (`arrangement_f32_collapse`, region reason `f32_collapse`).
  - the fill resolution: a region's closure check also counts the pieces earlier regions added; regions next to a
    boundary / non-manifold edge of the result are put back as they were (at most 4 rounds; report
    `regions_reverted`); a soup above `skin::MAX_SOUP_FACES` (250,000) faces is refused (`soup_too_big`; report
    `max_soup_faces`).
  - the whole step: when the opt-in result has more boundary + non-manifold edges than the default path's result on
    the same input, the default path's result is used (report `close.optin_fallback`).
- `skin.outer` no longer panics (index out of bounds) when an inside-out shell that crosses a solid is followed by one
  that does not (C3's fix, now with a test that reproduces the panic).
- Escape memo (FYM-C3, every clean): stores only entries that change the ray order (a face whose first escaping ray
  is ray 0, or none, needs no entry), as a sorted vector: less memory, same bytes.
- Diagnosis aids (environment; no output change): `FYMESHER_CLOSE_CHECK=1` logs the boundary / non-manifold /
  collapsed faces of the written-file weld and the peak RSS after each step of the opt-in path;
  `FYMESHER_CLOSE_STAGE_DUMP=<file>` writes the input of the last step of `close: outer` and the example
  `cargo run --release -p fymesher-core --example c3b_stage_replay -- <file> <resolve 0|1> <arrangement 0|1> [out]`
  replays that step alone (minutes instead of an hour on a 17 M-face input); `FYMESHER_SELFCROSS_GUARD=0` gives
  FYM-C3's unguarded arrangement steps (no f32 check, no put-back, no soup cap).

## FYM-R6 additions (2026-12-16): the router's consolidation arm decides from `fymesher diagnose` (`scripts/router/route.py`)

- `--consolidate auto|off|on` (default `off`, unchanged). New `on`: the consolidation arm (family `consolidate`) is
  added on every input (forced); the watertight preference and the safety net below apply as for a fired input.
- `--consolidate-rule layers|r5` (default `layers`): the rule behind `--consolidate auto`.
  - `layers` (FYM-R6): ONE `fymesher diagnose <input>` call (no `--visibility`); fire iff
    `route_signals.inner_parts == 0 AND (route_signals.double_shell_area_share >= 0.5 OR route_signals.cavities >= 3)`
    (`route.LAYERS_RULES`, thresholds as FYM-DG2 states them). A missing report never fires.
  - `r5`: FYM-R5's `CONSOLIDATE_RULES` (`info --weld 1e-5 x diag` + `visibility`, 2+ components only), unchanged.
- route.json `consolidate` (when the mode is not `off`): `mode`, `rule`, `signals` (layers: the five route_signals +
  `components` + `seconds`; r5: as FYM-R5), `rules` (per-test trace), `rule_fired`, `fired` (= rule_fired, or true
  under `on`), `verdict` (`fired` | `not fired` | `forced (--consolidate on)`), `seconds_signal`, `commands`, and
  `safety_net` when the arm produced a candidate. With `--consolidate off` the record is
  `{"mode": "off", "fired": false, "arm": null}` and no extra CLI call is made (as before).
- Safety net (every rule and mode): `fymesher diagnose` of the input (reused under `layers`) and of the consolidated
  candidate; when the input has `route_signals.inner_parts >= 1` (closed, positive volume, nested in another component
  by BOUNDING-BOX containment (not ray parity: a part poking out of its container's box is not counted), area share >= 0.001 = diagnose's debris share) and the candidate has fewer (or none could be measured), the
  candidate row gets `inner_parts_lost: true` and the guard reason `inner_parts_lost (FYM-R6 safety net: ...)`: it
  stays in route.json and cannot win. `safety_net` = `{input_inner_parts, output_inner_parts, input_signals,
  output_signals, inner_parts_lost, reason, seconds, commands}`.
- Blender Mesh panel, router box: 'Generated mesh' is a choice Off / Auto / On (default Off): Auto passes
  `--consolidate auto`, On `--consolidate on` (`meshing.router_cmd(generated="OFF"|"AUTO"|"ON")`; the FYM-B5 bool
  `True` still means Auto). On needs a route.py with `--consolidate-rule` (`meshing.route_supports_consolidate_on`).

## FYM-R7 / FYM-R7v additions (2026-12-16): `--wt-preference` (default `absolute`) and `--keep-inner-parts` (`scripts/router/route.py`)

Validated by FYM-R7v on 40 fresh pre-registered models + 6 open-input attacks (`docs/status/FYM-R7v.md`):
`DEFAULT_WT_PREFERENCE = "absolute"` (with the input-openness condition below); `DEFAULT_CONSOLIDATE` stays `"off"`
(4/24 false fires on deliberate multi-part models; harmful false fire on `abc-00000050` `--want quads`); and
`DEFAULT_KEEP_INNER_PARTS` stays `"off"` (superseded by FYM-K1: inner parts are kept by default, `--inner-parts keep`;
see "FYM-K1 additions" at the end).
- `--wt-preference absolute|banded|wide` (default `absolute`; `route.route(..., wt_preference=)`):
  - `absolute` (default): whenever the input has no open boundary (`boundary_edges == 0`, including non-manifold inputs
    such as `double_shell_00__gen`) OR consolidation fired / was forced (and `--purpose` allows `consolidate`), when at
    least one guard-passing candidate is watertight, every guard-passing non-watertight candidate gets the guard reason
    `not watertight (FYM-R7 --wt-preference absolute: ...)`; no dB band. When the input has open boundary edges
    (`boundary_edges > 0`) and consolidation did not fire (`route.wt_preference_state`, `route.input_boundary_edges`),
    open rows are NOT demoted (`verdict: "skipped_open_input"`, `input_boundary_edges` recorded) so deliberate openings
    and open components (e.g. `ph-barrel-03`, open scans, sleeves, vessel mouths, windows) are never sealed or dropped;
  - `banded`: FYM-R5v's pre-R7v preference, only when the consolidation arm fired, within `WT_MAX_LOSS_DB` = 1.0 dB
    (record under `consolidate.watertight_preference`, no top-level `watertight_preference` key);
  - `wide`: on every arbiter route within `WT_WIDE_MAX_LOSS_DB` = 3.0 dB.
  On a closed manifold input nothing changes: the guard `watertight lost` already fails every open candidate.
  route.json (`absolute` / `wide`): top-level `watertight_preference` = {`mode`, `verdict` (`watertight_preferred` |
  `watertight_skipped` | `skipped_open_input` | `not_applicable`), `loss_db`, `max_loss_db` (null = no band),
  `demoted_rows`, `reason`, optional `input_boundary_edges`, optional `skipped_loss_db`}.
- `--keep-inner-parts off|on` (FYM-K1: now an alias of `--inner-parts drop|keep`, default keep; the record is
  route.json `inner_parts` and a pass never turns into no-candidate because of inner parts, see "FYM-K1 additions"; the
  R7 text follows; `route.route(..., keep_inner_parts=)`): with `on`, the would-be winner of
  ANY arm (also the static `--no-arbiter` pick) is checked lazily: `fymesher diagnose` of the input (once; reused from
  the layers rule when it ran) and of the candidate (cached by path); `route.inner_parts_lost` (FYM-R6) true -> the row
  gets `inner_parts_lost: true` + guard reason `route.KEEP_INNER_PARTS_REASON` and the next would-be winner is checked
  (the watertight preference is applied again without the removed row; at most one check per row). Exception: when
  every `--purpose` is in `route.INTERIOR_DROP_PURPOSES` (`low_poly`: card LP_DELETE_HIDDEN) the row may win and is
  labelled `interior_dropped_by_design: true`. When every passing row lost inner parts the route ends
  `no_candidate_passed` (exit 3, best_failing as before; no extra widening). route.json: top-level `keep_inner_parts` =
  {`mode`, `by_design`, `by_design_purposes`, `input_inner_parts`, `checked` (per check: `row`, `arm`,
  `inner_parts_lost`, `input_inner_parts`, `output_inner_parts`, `seconds`), `seconds`, `commands`}.
- Pure functions: `route.wt_preference_state(wt_mode, *, cons_active, input_boundary_edges) -> (wt_active, skipped_open)`
  and `route.select_with_preferences(rows, select_fn=, wt_mode=, wt_active=, keep_inner=, inner_lost_fn=, by_design=,
  skipped_open_input=, input_be=) -> (winner, select_trace, wt_record, inner_record)` (the arbiter's last step; used by
  `scripts/router/r7_eval.py` to replay every switch combination from one route.json).
- Measurement: `scripts/router/r7_eval.py`, `scripts/router/r7v_fixtures.py`, `scripts/router/r7v_eval.py`; status and
  numbers: `docs/status/FYM-R7.md`, `docs/status/FYM-R7v.md`.

## FYM-FS12 additions (2026-12-16): `scripts/structure/run.py` output guard; spike multi-part labels

- Spike engine (`--engine spike`, the default for `--budget` / `--min`): `analysis.json` gains `face_comp` (per-face
  component labels of the welded, culled input: the ids its `analytic_terms` and `repetition.groups` use). The
  emission uses them (`structure_arm.face_components`); an `analysis.json` cache without `face_comp` is not reused
  (run.py) / re-analysed (structure_arm.py main). Before: the emission recomputed labels from the welded OBJ, whose
  vertices `common.save_obj` renumbers, and instanced / dropped the wrong parts (khr-lantern).
- Output guard, every engine (spike, terms, `--split parts`), always on: after the meshes are emitted and before
  `status: ok`, each level is measured against the input (`scripts/structure/output_guard.py`):
  `fymesher bench-score <input> <level mesh>` (default 200,000 samples; when the CLI cannot read the input file, exit
  2, e.g. a `.gltf` whose buffer URI has a `..` component, the welded input written as GLB is the reference) and a
  missing-parts measure on the welded input. A level FAILS when any of:
  `sil_iou_mean < 0.5` (FYM-FSv's part-found line; not judged at the `min` level unless `--guard-min-silhouette`);
  `mean_vis x d > 2.5 x delta` (terms.ACCEPT_LOSS; delta = max(h, CHORD_FRAC x terms.Level.for_budget(output
  triangles, input area, diag).resolution), h = min(median edge, diag / 256));
  missing input components carry more than 0.05 of the visible area (bench `score.COMPONENT_COVERAGE_DELTA`; a
  component is missing when less than 0.5 of its visible area, face area x `fymesher visibility` score, has its face
  centroid within terms.MDL_COVER_H x delta = 3 delta of the output); or bench-score did not return status `ok`.
  Any failing level: exit 10 (with or without `--decline-exit`), `status: declined`, `mesh: null`,
  `decision.why` = `output guard, level <L>: <reasons>`, (terms / scene) `decision.declined_level`; no
  `structure.obj` / `level_<L>.obj`: each emitted level is renamed `guard_rejected_<L>.obj`; `--copy-to` not written.
- `program.json` `guard` (every run that emitted a mesh): list per level `{level, pass, why[], reference
  ("input file" | "welded input"), measured {sil_iou_mean, sil_iou_min, mean_vis_rel, mean_vis_abs, haus_vis_rel,
  component_coverage_bench, d, tris_out, missing_visible_share, missing_components, components}, thresholds
  {sil_iou_mean_min (null at min), part_found_min, missing_visible_share_max, cover_tol, mean_vis_abs_max,
  accept_loss, delta, source}}`.
- New flag `--guard-min-silhouette`: judge the silhouette line at the `min` level too.

## FYM-Q6 additions (2026-12-16): quad LODs at large budgets (no interface change)

- No flag, parameter, report field or output byte changes. `fymesher quad` at large budgets runs up to 7x faster
  (armadillo 32,000: 948 -> 130 s; a 16000,4000,1000 chain 5x to 8x; cells whose LOD takes few rings gain little) (docs/perf/study/q6_quad_large_budgets_20261216.csv; docs/status/FYM-Q6.md).
- `quad::lod::LodStats.work` (`LodWork {steps, step_faces, attempts, attempt_faces, attempt_ring_quads}`): operation
  counts of the ring loop, not serialised (the report is unchanged). `quad::cleanup::WALK_CANDIDATES` /
  `WALK_CHECK_FACES`: process-wide counters of the walk's candidate checks. Tests: `crates/fymesher-core/tests/
  q6_ring_work.rs` (a tried ring visits at most 40 faces per ring quad), `q6_walk_work.rs` (a candidate path at most
  200 faces), `quad::lod::tests::q6_fast_ring_check_matches_apply_ring_on_every_ring`,
  `quad::lod::tests::q6_defects_after_equals_the_full_count_on_random_edits`.
- `poly::quad_diagonal_at(pos, q)`: `PolyMesh::quad_diagonal` with positions from a closure (same arithmetic).
- Cancel: the ring loop and the walk now hit `progress::checkpoint()` per step / ring tried / triangle tried (exit 130).

## FYM-Q7 additions (2026-12-16): quad vertices stay on their own sheet (route A; opt-in switch since FYM-Q7f)

- **`QuadParams.extract.oriented_projection`** (bool, default `true` until FYM-Q7f, `false` since FYM-Q7f): route A's greedy extraction projects each quad
  vertex (its cluster's mean lattice point) and each untangle move onto the working copy's sheet whose normal agrees with
  the cluster's summed vertex normals, and reads the flip test's reference normal on that sheet; the cleanup relaxation
  (`relax_iters`) and the LOD untangle (`untangle_high_iters`) use the same rule with the mesh's own vertex normals. The
  nearest point is kept whenever its face does not turn away (cos >= 0) from that normal, so single-sheet surfaces
  without a self-approaching fold-back or > 90-degree step within 2 spacings keep the old projection (self-approaching
  regions within 2 spacings, such as `fandisk` at 1,500 triangles, can project to an agreeing face instead); otherwise
  the nearest agreeing face within 2 lattice spacings (2 mean edges in cleanup / untangle) is used, else the nearest
  point. `false` restores the nearest-point projection everywhere (the output before FYM-Q7). Only with
  `integer_solver: "greedy"` (the default) without guided half/seam extraction (`quad/guided.rs`); the flow solver's and
  guided driver's projections are unchanged. `--params '{"extract":{"oriented_projection":true}}'` turns it on (FYM-Q7f).
- Rust: `quad::extract::{closest_on_sheet(work, bvh, p, n, radius) -> Option<(point, face normal)>,
  sheet_closest(bvh, p, n, radius) -> Option<point>, OTHER_SHEET_COS}`, `quad::cleanup::{cleanup_with(.., oriented),
  relax_with(.., oriented), untangle_against_with(.., oriented)}` (the old `cleanup`, `relax`, `untangle_against` keep
  their signatures and the nearest-point behaviour).
- Report: `params.extract.oriented_projection` is echoed in `quad_report.json` (every quad report's bytes change).
- Measurement scripts: `scripts/quads_q7/sheet_blender.py` (contact sheet: 4 views wireframe over shaded, back faces
  red, triangles orange, + a clipped half with its cut curve), `scripts/quads_q7/view_blender.py` (viewing file, one
  model per Blender call), `scripts/quads_q7/feature_edges.py` (share of the FS10 feature-curve length on output
  edges per quad stage, vs `decimate` and `quad --guides`).

## FYM-K1 additions (2026-12-16): deliberate inner parts are KEPT by default; `drop` is the aggressive result; the policy depends on the target

Decision 2026-12-16: keep inner parts by default and remove them for targets that require aggressive simplification.
ONE vocabulary everywhere: `inner parts: keep | drop` (keep = default; drop = 'aggressive').
`fymesher --help` / `fymesher clean --help`: unchanged (params are JSON). `route.py --help`: new `--inner-parts`.
Default outputs CHANGE on inputs that have deliberate inner parts (router and `clean`); inputs without one keep their
bytes (measured: docs/status/FYM-K1.md).

- **`clean.t210` param `inner_parts`** `"keep"` (default) | `"drop"`. keep = FYM-DG3's code path (the parts diagnose's
  layers verdict calls `inner_part` and that are closed, consistently oriented 2-manifolds are set aside before the
  passes and put back unchanged). Generated-shell layers evidence (`diagnose::layers::generated_shell`: double-shell
  area share >= 0.5 or 3+ cavities, FYM-DG2's thresholds without its 'no inner part' test) is recorded as advisory in
  `inner_parts_kept.generated_shell: true` (FYM-K1v conservative default: nested closed parts are still kept under
  `keep` so thin sheet-metal props and multi-chamber housings do not lose protection; only `drop` removes them). drop =
  the clean before FYM-K1. The FYM-DG3 boolean `keep_inner_parts` stays as an alias (true = keep, false = drop;
  contradicting `inner_parts: "drop"` + `keep_inner_parts: true` OR `inner_parts: "keep"` + `keep_inner_parts: false`
  is refused, exit 2; `CleanParams::check_json`, `CleanParams::keeps_inner_parts`). `inner_parts` is written to the
  report's `params` only when `drop`; the report key `inner_parts_kept` (+ module counts) appears only when an inner
  part was found (or the alias `true` was given), so the report of an input without inner parts is unchanged.
- **Recipes that are outer-shell by design set `"inner_parts": "drop"` on their clean step** (their outputs stay
  byte-identical): `recipes/gallery/generated_consolidate.json`, `generated_consolidate_decimate.json`,
  `generated_consolidate_quad.json`, `generated_consolidate_quad_noise.json`, `recipes/attrs/game_multipart_attrs.json`,
  `game_outer_skin_attrs.json`, `game_outer_skin_crumbs_first_attrs.json`, `recipes/longshot/l24_clean_drop_hidden_qem.json`.
  Every other recipe with a clean step (and `builtin:clean`) keeps by default.
- **`fymesher diagnose`**: `route_signals` gains `inner_part_components` (distinct components; `inner_parts` counts
  container pairs) and `inner_part_volume` (their summed |enclosed volume|; the router's kept-share test). Plan
  (`diagnose::plan::PLAN_RULES`): the `keep_inner` forms are gone (`PlanRule::keeps_inner_parts` instead): a clean step
  on an input with inner parts names the PLAIN command (it keeps them) with `caution` = "this input has N deliberate
  inner part(s) ...; clean keeps them by default (inner_parts: keep) ...; for the aggressive result ... add
  \"inner_parts\": \"drop\""; when `generated_shell` matches, the advisory caution notes that `clean` still keeps them
  by default and names `"inner_parts": "drop"`.
- **`scripts/router/route.py --inner-parts keep|drop`** (default: the purpose's policy, else keep;
  `route.route(..., inner_parts=, keep_inner_parts=)`); `--keep-inner-parts on|off` = alias (on = keep, off = drop;
  contradicting values refused). Policy in DATA: each purpose rule file has `inner_parts: {policy, card, why}`
  (`static_prop`: keep, SP_KEEP_INNER_PARTS; `low_poly`: drop, LP_DELETE_HIDDEN); several purposes: drop only when every
  one drops; the switch overrides (`purpose.plan()["inner_parts"]`). keep: FYM-R7's lazy check of the would-be winner,
  judged by the kept inner-part VOLUME share (`route.inner_parts_kept_share`: out / in `inner_part_volume`, capped at 1;
  the count ratio with a CLI that has no volume) against `INNER_KEEP_ALL_SHARE` = 0.9 (stated before measuring);
  `GENERATED_SHELL_RULES` is recorded as advisory (`generated_shell.advisory: true` in `route.json`, FYM-K1v). Fallback
  order (`INNER_PARTS_FALLBACK`, data): `all_kept` (normal) -> `largest_share` (the guard-passing candidate with the
  largest kept share > 0; ties lowest mean_vis; watertight rows only when the watertight preference is active; row key
  `inner_parts_partially_kept`) -> `best_lost` (the purpose's own best one; stderr `route: warning: every guard-passing
  candidate ...`). A route never exits 3 only because of inner parts; the `--no-arbiter` static pick stays and is
  labelled. drop from the switch = the router before FYM-K1 (no check, no extra CLI call); drop from a purpose = check
  the winner, label `interior_dropped_by_design`. route.json: top-level `inner_parts` = {`policy`, `source` (`default`
  | `purpose` | `switch`), `why`, `purposes`, `keep_all_share`, `input_inner_parts`, `input_inner_part_components`,
  `input_inner_part_volume`, `generated_shell` {fired, advisory, rules, note}, `outcome` (`kept` | `partially_kept` |
  `lost` | `dropped_by_design` | `no_inner_parts` | `not_judged` | `not_checked` | null), `interior_dropped_by_design`,
  `fallback` {order, pool, shares, step, winner, kept_share, watertight_only}, `checked` (+ `kept_share` per check),
  `seconds`, `commands`}; `winner.inner_parts` = the outcome. The FYM-R7 top-level key `keep_inner_parts` is no longer
  written. The FYM-R6 consolidation safety net (count-based, `INNER_PARTS_LOST_REASON`) is unchanged.
- **`scripts/lod/make_lods.py --inner-parts keep|drop|LIST|drop-from:N`** (default `keep` for all LODs; FYM-K1v):
  accepts a single policy (`keep` or `drop`), a comma-separated per-LOD list as long as the chain
  (e.g. `keep,keep,drop,drop` for 4 LODs), or `drop-from:N` (LOD `N` and higher use `drop`, `1 <= N <= len(lods)`),
  passed per LOD to `route.py` for the bake geometry; `lods.json` records `inner_parts`, `inner_parts_per_lod`,
  per-LOD `inner_parts` (`LOD1..LODn`), and per bake LOD `route.inner_parts` {policy, outcome}.
- **Blender Mesh panel**: one control **Inner parts** (By target / Keep / Remove (aggressive); default By target) in the
  Clean and Auto (router) boxes: router -> no flag (`Purpose` decides: `static_prop` keeps, `low_poly` drops) /
  `--inner-parts keep` / `--inner-parts drop` (`meshing.router_cmd(inner_parts=)`, `meshing.route_supports_inner_parts`);
  clean -> `inner_parts: drop` only for Remove (`meshing.clean_inner_parts_params`).
- Measurement: `scripts/router/k1_eval.py`, `scripts/router/k1v_fixtures.py`, `scripts/router/k1v_eval.py`; tests:
  `crates/fymesher-core/tests/k1_inner_parts.rs`, `scripts/router/test_k1_inner_parts.py`,
  `blender_addon/tests/test_inner_parts_k1.py` (+ headless `blender_k1v_inner_parts.py`),
  `scripts/lod/test_make_lods.py` (`test_k1_...`, `test_k1v_...`); numbers: `docs/status/FYM-K1.md`,
  `docs/status/FYM-K1v.md`.

## FYM-D4 additions (2026-12-16): decimate tie order for the internal callers; the quad_hardsurface panic

- `DecimateParams::zero_ties_by_length` is now also set by `decimate.qem_vis` (so `builtin:decimate-vis` and the
  gallery quad recipes' pre-decimation step; `decimate.qem_multipart` keeps the legacy order) and by the
  unguarded remesh pre-decimation (`fymesher remesh --predecimate N` / automatic, `remesh.tri` without `guarded`,
  `builtin:remesh`). Still legacy, after measurement against the owner's 1 dB rule: quad pre-decimation and the
  quad `work_mode: "qem"` copy, the S1b `decimate::working_copy` (`quad` default, `decimate --work`,
  `builtin:work`), the guarded remesh pre-decimation (`builtin:remesh-budget`), `--attributes` decimation, multipart,
  field pre-decimation. Numbers: `docs/status/FYM-D4.md`.
- `decimate::ZERO_TIE_MIN_FACES` (20,000) is kept as a hard step: below it every caller pops ties by edge key, at or
  above it the callers listed above pop zero-cost ties shortest edge first. A mesh of 19,999 vs 20,000 faces can
  therefore decimate differently (both results are valid; the length order is faster on exactly flat regions).
  Removing the step was measured (24 small public models x 2 budgets) and refused: one cell lost 3.18 dB.
- `FYMESHER_DECIMATE_TIES=key|length` (diagnostic): changes output bytes, so it is announced: the first decimation
  of a process that reads it prints one stderr line (`fymesher: FYMESHER_DECIMATE_TIES=<v> forces the decimate tie
  order (diagnostic): output bytes may differ from the default; recorded as tie_order in the decimate report`; any
  other value: `... is not key or length: ignored`), and every decimation it forces carries
  `"tie_order": "key"|"length"` and `"tie_order_source": "env FYMESHER_DECIMATE_TIES"` in its `DecimateStats`
  (`fymesher decimate` stdout `stats`, run reports, quad / remesh reports that embed decimate stats). Unset: no line,
  no keys. Core API: `decimate::tie_order_override() -> Option<TieOrder>`, `decimate::TIE_ORDER_ENV`.
- `Bvh::closest(p)` returns `None` when no primitive matched (an empty tree, a non-finite `p`, or a query point so far
  from the root box that squared distance overflows `f64`); it used to return a `Hit` whose
  `prim` was the `u32::MAX` start value. `quad::extract::ExtractStats::nonfinite_points` (serialized only when > 0):
  vertices whose lattice point was not finite (left out of their cluster's position). The position-field hierarchy
  merges two vertices that touch only zero-area faces with equal weights (it put them at the origin with lattice
  spacing 0: a NaN field, then rc 101 in `quad_hardsurface` on a noise-free 207k-face fandisk).
  `overlapping_repaired` / `out_of_bounds_repaired` (absent when 0), and 3D-degenerate faces (`area <= 1e-12 *
  bbox_diag^2`) are counted in `degenerate_faces` (absent when 0; under FYM-UV5 below their written UV area is also
  guaranteed `>= 0`). Before, a run that needed a repair round reported the failed round's count (a public lantern
  model: `flipped: 1`, exit 0, with 0 flipped faces in the file).

## FYM-UV5 (+ FYM-UV5v): the `uv` guarantee is exact, with a fallback that always ends (`fymesher uv`)

No new flag; `--help` is unchanged. Design, causes and the termination argument: docs/design/UV_UNWRAP_UV5.md.

- The final check is exact on the written values (2^-24 grid in [0, 1]): `flipped` = signed area < 0 (it allowed
  down to -1e-12 before); `overlapping` = open interiors of two non-zero-UV-area triangles meet by any amount, tested
  by the exact `i128` 6-edge Separating Axis Theorem on integer grid coordinates (`x * 2^24`; necessary and sufficient,
  closing both `overlaps`' 1e-9 slack and UV4's vertex-on-edge blind spot).
- After the 6 split-and-re-pack repair rounds (or as soon as only single triangles offend), a guarantee fallback
  runs up to 24 more rounds (`0..=6 + 24` pack-and-check evaluations): offending faces leave their charts as single
  triangles laid out with edge 0-1 on U and packed without rotation (their written area is >= 0 for any placement), the
  rest of each such chart is re-solved; after 8 fallback rounds a failing chart goes to single triangles whole. The
  "guarantee failed after repair rounds" error remains only for the bound, and no input of the tests or of the
  120-model measurements reaches it.
- Report keys: `flipped`, `overlapping`, `out_of_bounds` report the **written** atlas (`0` on success, matching FYM-F1);
  `flipped_repaired`, `overlapping_repaired`, `out_of_bounds_repaired` sum what failed repair rounds found and fixed
  (omitted when 0); `degenerate_faces` counts 3D-degenerate faces (`area <= 1e-12 * bbox_diag^2`, omitted when 0;
  their written UV area is still >= 0); `guarantee_fallback_faces` and `guarantee_fallback_rounds` appear only when
  the guarantee fallback ran (`report.quad.fallback_faces` is a different count: quad-stage faces left to the default
  charts).
- Default output bytes change only where the old run had a repair round that the exact check judges differently
  (measured: 56 of 60 public models byte-identical on the lane's set, 57 of 60 on the unseen validation set; the fire
  truck `.glb` succeeds instead of exit 2).

## FYM-UV6: proper wrap (`fymesher uv --wrap`, opt-in)

New flag `--wrap` (`--help` and the synopsis above changed with it); the same switch is `{"wrap":{"on":true}}` in
`--params` and in the `uv.unwrap` module's `uv` object. Off by default: the default output does not change. Method and
sources: docs/design/UV_UNWRAP_UV6.md. **Since FYM-UV7 the switch also wraps scans and messy meshes and merges wrap
charts (section FYM-UV7 below): the keys `split_depth` (now 8) and the report below describe the UV6 method; the
defaults in `WrapParams::default()` are the UV7 ones.**

- What it does: regions bounded by closed crease loops (dihedral > `wrap.feature_deg`, 60) are opened into one disk
  each by cheapest-cost cuts (cost = length x (1 + `visibility_weight` x visibility) / (1 + `curvature_weight` x
  dihedral / 90 deg)), then cut further only while a chart breaks `wrap.max_stretch` (L2, 1.15) or
  `wrap.max_stretch_linf` (worst triangle, 3.0): first to cone points (angle defect > `wrap.cone_deg`, 30), then from
  the worst-stretch vertex of a Tutte probe map (Gu, Gortler, Hoppe 2002), at most `wrap.max_cuts` (16) times; then
  the region is halved (up to `wrap.split_depth`, 4) and what is left goes through the default charts.
- Keys of `wrap` (all optional): `on` (false), `feature_deg` (60), `max_stretch` (1.15), `max_stretch_linf` (3.0),
  `max_cuts` (16), `visibility_weight` (2.0; 0 skips the visibility computation), `curvature_weight` (2.0),
  `min_region_share` (0.002), `split_depth` (4 in UV6; 8 since FYM-UV7), `arap_iters` (30), `cone_deg` (30). Out-of-range values are refused
  naming the key.
- Report: `report.wrap` (present only with the switch): `regions`, `charts`, `faces` (in wrap charts), `cut_edges`,
  `augment_cuts`, `splits`, `exact` (charts unrolled isometrically), `fallback_faces` (given to the default charts).
  The usual `charts`, `stretch_l2`, `stretch_linf` cover the whole atlas. The guarantee is the same: 0 flipped, 0
  overlapping (exact check of FYM-UV5), every UV in [0, 1].
- Trade-off (measured, docs/design/UV_UNWRAP_UV6.md section 3): fewer and larger islands and shorter seams, bought with
  a higher worst-triangle stretch (bound 3.0 instead of the default's 1.1); not the default.

## FYM-BK4 / FYM-BK4v additions (2026-12-16): `scripts/bake/bake.py` baked-alpha mode decision and `--double-sided`

- **Baked material `alphaMode` on `BLEND` sources (`bake_mem.alpha_histogram`, `bake_mem.alpha_mode_from_histogram`):**
  when any high material is `alphaMode: "BLEND"`, per-texel alpha is still baked into `basecolor.png`'s A channel and
  the one exported material's `alphaMode` is chosen from the 8-bit alpha histogram over the ray-hit texels only:
  `OPAQUE` when every hit texel has `alpha >= 0.999` (`u8 == 255`); `MASK` with `alphaCutoff: 0.5` when two levels
  within `+-2` LSB — one of them opaque (`>= 0.5 %` of hit texels) and the second either cut-out (`u8 <= 2`) or
  `>= 0.5` (`u8 >= 128`) — hold `>= 99.5 %` of hit texels; `BLEND` otherwise (graded alpha, two-valued with a
  translucent level `0 < alpha < 0.5` that would vanish under `MASK` 0.5, or one translucent level everywhere).
  Recorded in `bake_report.json` `material.alpha_decision` and `maps.basecolor.alpha.decision`
  (`{mode, cutoff, reason, levels, share, hit_texels, source_mode}`). `MASK`-only and `OPAQUE`-only sources do not
  enter this path.
- **`--double-sided auto|on|off` (default `auto`, `_blender_bake.resolve_double_sided`):** `auto` exports the baked GLB
  material single-sided (`doubleSided` false / omitted) iff every high material exists and is single-sided
  (`use_backface_culling` true on import), else `doubleSided: true`; `on` forces `doubleSided: true` (the pre-BK4v
  behaviour); `off` forces single-sided. `bake_report.json` `material` gains `double_sided` (`bool`) and
  `double_sided_mode`, and `model_probe.glb_material_slots` gains `doubleSided` (`bool`). All PNG map files are
  unaffected.

## FYM-BK3 additions (2026-12-16): native high-to-low surface baker (`fymesher bake`, `bake.maps`, `probe_residuals`, `wgpu` GPU stage, Blender `'Bake (internal)'`)

User page: `docs/BAKE.md`; method & citations: `docs/research/BAKER_v01.md`; parity / scale / probe evidence:
`docs/perf/study/bk3_parity_v01.csv`, `docs/perf/study/bk3_scale_gpu_v01.csv`, `docs/perf/study/bk3_probe_v01.csv`.

- **Vendored permissive MikkTSpace crate (`crates/fymesher-mikk`, `MIT OR Apache-2.0` + Mikkelsen 2011 Zlib `NOTICE`)**:
  `Geometry` trait, `generate_tangents`, `compute_tri_tangents(positions, triangles, corner_normals, corner_uvs)`
  (tangents `[Tx, Ty, Tz, sign]` on the exact shipped triangle index buffer), `world_to_tangent_exact`, and
  `tangent_to_world_exact` (Mikkelsen's exact unnormalised interpolated vertex frame adjugate inverse).
- **Core baker (`fymesher_core::bake`)**:
  - Types: `BakeMap` (`Normal`, `Height`, `Color`, `BaseColor`, `Position`, `Id`, `Ao`, `BentNormal`, `Thickness`,
    `Curvature`, `MetalRough`, `Emission`), `BakeParams`, `NormalY` (`OpenGl` `+Y` default, `DirectX` `-Y`),
    `BitDepth` (`Auto` = 16-bit `height` & `position`, 8-bit others; `Bits8`; `Bits16`), `CageMode` (`Survey` per-vertex
    BVH signed-distance survey + welded 1-ring smoothing; `Auto` 2 % of high bbox diagonal; `Fixed(f64)`),
    `BakeBackend` (`Auto`, `Cpu`, `Gpu`), `BakeReport` (schema `fymesher.bake.report.v1`), `BakeMapReport`,
    `BakeOutput`.
  - Entry points: `bake_files(high_path, low_path, out_dir, params) -> Result<BakeReport>`,
    `bake_in_memory(high_mesh, high_attrs, high_uv_v_up, low_mesh, low_attrs, low_uv_v_up, params) -> Result<BakeOutput>`,
    `write_bake_output_dir(output, out_dir, input_guards) -> Result<()>`.
  - Multi-part & UDIM (`fymesher_core::bake::parts`, Stage S5): `canonical_part_stem`, `extract_face_part_names`,
    `match_parts_by_name` (`_low` / `_high` + `.001` stem pairing via `BakeParams::match_by_name`),
    `discover_udim_tiles` (`1001..1100` multi-tile `<map>.<UDIM>.png` via `BakeParams::udim`).
  - Fast in-process residual probe (`fymesher_core::bake::probe`, Stage S6): `ProbeParams`, `FaceResidual`,
    `ResidualProbeReport`, `probe_residuals(high_mesh, high_attrs, high_uv_v_up, low_mesh, params)`,
    `probe_residuals_on_scene(high_scene, low_mesh, params)` — evaluates 7-point barycentric height, normal, and
    intra-face linear RGB colour residual energy per low face without UVs or image allocation.
  - Optional vendor-neutral GPU stage (`fymesher_core::bake::gpu`, Cargo feature `gpu`, `wgpu` 31 + pure WebGPU-core
    WGSL `bake_gpu.wgsl`, Stage S4): `requested_core_features_and_limits` (`wgpu::Features::empty()`, core buffer-size
    limits clamped to adapter), `GpuBakeContext::try_init` (2-bank `nodes0..nodes1` + 4-bank `tris0..tris3` storage split, `16 MiB` chunked BVH
    upload), `trace_correspondence_tile`, `trace_hemisphere_tile`. Automatic CPU fallback with one stderr line when no
    WebGPU/Vulkan adapter is available.
- **Router & CLI (`fymesher bake`, module `bake.maps`, writer `bake.dir`)**:
  - `fymesher bake --high H --low L [-o DIR | --probe-only] [--maps ...] [--size N] [--tile-size T] [--margin-px M]
    [--supersample 1|2|4] [--cage auto|survey|<float>] [--max-distance D] [--normal-y opengl|directx]
    [--bit-depth auto|8|16] [--rays R] [--seed S] [--orm] [--force-textures] [--no-glb] [--auto-unwrap]
    [--match-by-name] [--udim] [--backend auto|cpu|gpu] [--progress <sink>]`.
  - Recipe module `bake.maps` (consumes current low mesh + `high_ref` pinned surface `"source" | "high"` or `high`
    external file, stores `"bake_dir"` artefact) paired with save writer `bake.dir`.
  - Progress / cancel stages (`progress.rs` / `progress_cli.rs`): `load`, `bake.bvh`, `bake.cage`, `bake.tiles`,
    `bake.write`.
- **Blender add-on (`blender_addon/fymesher_blender`, Stage S7)**:
  - `meshing`: `parse_bake_maps`, `bake_internal_cmd`, `bake_reference_cmd`, `bake_material_map_slots`,
    `bake_result_summary`.
  - `mesh_panel`: Bake box in `FYM_PT_mesh` with `'Bake (internal)'` (`fymesher.bake_internal`, supporting scene high
    objects and zero-import `Mesh from FILE` anchors) and `'Bake (Blender, reference)'` (`fymesher.bake_reference`),
    building and assigning a Principled BSDF material (`sRGB` Base Color / Emission, `Non-Color` Tangent Normal Map,
    `Non-Color` Roughness / Metallic / AO, plus frame nodes for extra maps) on the active low object.

## FYM-BK3v additions (validation of the internal baker)

- **Cage default `auto`**: `fymesher bake --cage` defaults to `auto` (uniform `2 %` of the high bounding-box diagonal
  along the shading normal, as `scripts/bake/bake.py --cage auto`); `survey` is opt-in. Same default in
  `BakeParams::default()` (so recipe module `bake.maps` without `cage`), the Blender panel's `Cage` field and
  `meshing.bake_internal_cmd(cage=...)`. Reason and numbers: `docs/BAKE.md` ("Cage default").
- **`bake` is a mesh writer**: `low_baked.glb` is checked by the WATERTIGHT RULE post-condition like every other mesh
  writer (exit 3 when a closed `--low` comes out open); `--allow-open` (new flag) accepts it. `--no-glb` writes no mesh.
- **Alpha MASK cut-outs**: correspondence rays pass through high texels with glTF `alphaMode: MASK` and
  `alpha < alphaCutoff` (base colour factor x texture alpha x `COLOR_0` alpha) on the CPU; GPU hits on a cut-out are
  re-traced on the CPU. `ao` / `bent_normal` / `thickness` rays still treat cut-outs as opaque.
- **GPU failure paths**: a BVH that does not fit the adapter's storage-buffer limits (4 triangle banks) and any GPU
  initialisation error fall back to the CPU with one stderr line `note: GPU stage unavailable (...); falling back to
  CPU` (`--backend auto` and `gpu`); a device error / loss during the bake exits 2 and writes no map. wgpu device
  errors are recorded instead of panicking.
- **Test hooks (environment, GPU build only)**: `FYMESHER_GPU_MAX_BINDING_BYTES=<bytes>` lowers (never raises) the
  per-bank binding size (min 64) to emulate small adapters; `FYMESHER_GPU_FAIL_AFTER_BATCHES=<n>` simulates a device
  loss after `n` GPU batches.

## FYM-KL1 additions (2026-12-16): `make_lods.py --route aggressive` and the missed-budget exit

- **Exit 3 on a missed budget (every route; behaviour change; superseded by FYM-BH1: now exit 4, `--allow-over-budget`
  exits 0 with a warning; see "FYM-BH1" below).** `scripts/lod/make_lods.py` writes every LOD as before,
  but when at least one LOD's `reached` is false (faces > target x 1.02) it exited **3** (it exited 0), printing one
  stderr line `make_lods: budget missed by more than 2 % on LOD<i>, ... (exit 3)` (now `(exit 4; pass --allow-over-budget to accept it)`), and `lods.json` has the new top-level
  key `all_reached` (bool). Exit 1 (a LOD with no mesh) keeps precedence. LOD files and the other `lods.json` keys are
  unchanged.
- **`--route aggressive`** (new value; geometry only, the input's UVs are dropped on purpose): once per input `fymesher
  diagnose` (no visibility) and `fymesher clean --params '{"close":"outer"}'`; per LOD the first watertight attempt
  within 2 % of `decimate` / handle-closed working copy (`fymesher quad --params '{"close":{"mode":"always"}}'`'s
  `work_v01.glb`, once) + `decimate` / `voxel --faces`; then `fymesher uv --texture-size <tex> --margin-px 8` and
  `scripts/bake/bake.py --unwrap none --cage C` from the original (C measured on double-walled sources). `lods.json`:
  top-level `inner_parts` (`"drop"`) and `aggressive` (`diagnose`, `clean` with `facts`, `closed_work`, `targets`,
  `dir`); per LOD `route: "aggressive"`, `watertight`, `components`, `candidates.aggressive` = {`geometry` (`pick`,
  `attempts[]` with faces / watertight / components / euler / missed_pct, optional `functions`), `uv`, `cage`
  (`mode`, `wall_gap`, `dist_p99_low_to_high`, `cage`), `bake`, `report.ray_miss_pct` per map}.
- **`--inner-parts drop`** (new; `--route aggressive` only, refused otherwise; `drop` is the only value: K1's
  `keep | drop` vocabulary, `keep` is not offered by this route). **`--functions PY`** (new, opt-in, aggressive only):
  the function search candidate per LOD (`scripts/structure/run.py --decline-exit --families +brep_patches` on a
  decimation of the clean skin to min(200,000, 16 x N) faces); `geometry.functions` = {`status` emitted | declined |
  failed, `rc`, `faces`, `watertight`, `mean_vis`, `mean_vis_decimation`, `kept`}; kept only when watertight, within
  the budget and `mean_vis <= 1.05 x` the decimation's.

## FYM-KL2 additions (2026-12-17): `--source auto|generated|authored`; the aggressive route's guard, closing ladder, skin choice and bake fallback; `close: outer` zips slits

Decision 2026-12-17: use aggressive cleanup for generated meshes.
Keep the default conservative but offer aggressive settings, especially for higher LODs. Precedence everywhere: explicit switch >
`--source` hint > purpose / route default > default.

- `scripts/router/route.py --source auto|generated|authored` (default `auto`). `generated`: `--consolidate on` unless
  `--consolidate` is given (the default of `--consolidate` is now "unset" = the hint, else `off`: same result as before),
  inner parts `drop` unless `--inner-parts` / `--keep-inner-parts` is given (the hint ranks above `--purpose`'s policy).
  `authored`: `--consolidate off`, inner parts `keep` (also over a purpose whose policy is drop). `auto`: route.json is
  unchanged (no new key); when the strict layers rule (no inner parts AND a double shell or cavities) holds on the
  report it measured anyway, one stderr line `route: may be generated: try --source generated` (it never changes
  routing). With a hint given, route.json has `source` = {`hint`,
  `consolidate`, `consolidate_origin` (switch | source_hint | default), `inner_parts`, `inner_parts_origin` (switch |
  source_hint | purpose | default), `generated_signal` (bool, null when not measured)}; `inner_parts.source` can now be
  `source_hint`. Python API: `route.route(..., consolidate=None, source="auto")`, `route.resolve_consolidate(switch,
  source)`, `route.inner_parts_policy(switch, alias, pplan, source="auto")`.
- `scripts/lod/make_lods.py --source auto|generated|authored` (default `auto`). `--route` default is now "unset":
  `generated` -> `aggressive`, else `auto` (`lods.json` `route_mode` holds the resolved route). `--inner-parts` (K1v
  grammar, every route) unset -> `generated`: `drop`; `authored`: `keep`; else `drop` on `--route aggressive`, `keep`
  otherwise. FYM-KL1's aggressive-only `--inner-parts drop` switch is gone (K1v's grammar replaces it: `--inner-parts
  keep|drop|LIST|drop-from:N` is accepted with `--route aggressive` too; each policy gets its own clean skin). The bake
  candidate passes `--source` to route.py only when a hint is given. `lods.json`: `source` = {`hint`, `route`,
  `inner_parts`} when a hint is given; `aggressive.guard`, `aggressive.skins.<policy>` (`clean`, `clean_mesh`,
  `invented` {`p99_rel`, `max_rel`}, `keep_closed_alternative` {`used`, `why`, `facts`, `invented`}, `closed_work`,
  `closed_work_r1`, `closed_work_r2`), `aggressive.policies`; per aggressive LOD `inner_parts`,
  `candidates.aggressive.report.fallback_pct` per map, `geometry.attempts[]` kinds `decimate`, `closed_r1`,
  `closed_r2`, `closed_r3`, `voxel` (KL1's `closed_decimate` = `closed_r3`). New exit: **2** with one stderr line
  `make_lods: --route aggressive would drop visible parts (...): this looks like an authored multi-part asset; pass
  --source generated to force it` when, without `--source generated`, a clean skin's `fymesher bench-score` against
  the input has `sil_iou_min < 0.9` or its bbox diagonal is < 0.9 of the input's (`work/aggressive/prepare.json` keeps
  the measurement; no LOD written).
- Aggressive route (`scripts/lod/aggressive.py`): clean params `{"close": "outer", "inner_parts": "drop"}` for the drop
  policy (K1: `clean` keeps deliberate inner parts by default), `{"close": "outer"}` for keep; the closing is a radius
  ladder (`fymesher quad --params '{"close":{"mode":"always","max_close":r}}'` for r = 1, 2; r = 3 is KL1's
  `{"close":{"mode":"always"}}`), smallest first, each made only when needed; a skin whose `fymesher dist SKIN IN` p99
  exceeds 2 % of the diagonal is compared with the `keep_closed: true` skin; bake with `--miss-fallback nearest`.
- `scripts/bake/bake.py --miss-fallback none|nearest` (default `none`: outputs unchanged). `nearest`: for every texel
  inside the low's UV mask that the low's cage rays miss, the point on the low (barycentric in its UV triangle), the
  nearest source point (Blender `BVHTree.find_nearest` over every high object, aimed 2 % of the way into the nearest
  face) and a probe micro-triangle above it whose UV covers that texel are baked by the same Cycles passes with a short
  cage; the probe's value replaces the fill in basecolor (+ alpha), metalrough and emission. Report: per map
  `fallback_pct` (normal / ao: 0.0; constant factor maps: absent) next to `ray_miss_pct`, which keeps its meaning (the
  low's own rays); top level `miss_fallback` {`mode`, `missed_texels_located`, `probes`, `cage`, `fallback_texels`,
  `maps`}.
- `fymesher clean --params '{"close":"outer"|"force"}'` with the default `fill: minimal` now zips collinear slit loops
  (FYM-H1's `crate::fill::zip_slit`, which ran only under `fill: refine | fair`): a 3-edge zero-area slit has no
  triangulation, so the forced seal left it open and `close: outer` opened a closed input (public unirig-tripo-carrot:
  2 slit loops, 6 boundary edges, exit 3). Output bytes change only for `close: outer | force` runs that meet a slit;
  the default clean (no `close`) is unchanged.
- Blender add-on: one 'Source' drop-down (Auto / Generated (aggressive) / Authored (conservative)) in the LOD and router
  boxes -> `--source` (`meshing.SOURCE_ITEMS`, `meshing.source_flag`, `meshing.lod_cmd(source=)`,
  `meshing.router_cmd(source=)`; Generated with route auto passes no `--route`).
- Tests: `scripts/router/test_route_kl2_source.py`, `scripts/lod/test_kl2_source.py`, `scripts/bake/test_bake_kl2.py` (one
  Blender opt-in), `blender_addon/tests/test_source_kl2.py`, `clean::tests::kl2_close_outer_zips_a_collinear_slit_with_the_default_fill`.
  Numbers: `docs/status/FYM-KL2.md`; harness `scripts/lod/study/kl2_study.py` (pre-registration `KL2_PREREG.md`).

## FYM-KL2v additions (2026-12-17): authored-asset guard second bound and validation

- **Authored-asset guard second bound (`scripts/lod/aggressive.py`, `GUARD_SINGLE_WALL_INVENTED_MAX = 0.03`):** without
  `--source generated`, `aggressive.guard` now also refuses (`exit 2`, one line) single-walled inputs
  (`diagnose.double_walls_area_share < 0.2`) whose chosen clean skin (`keep_closed` when used, else `close: outer`) still
  invents `p99_rel > 0.03` (`3 %` of the input bbox diagonal, reusing `_choose_skin`'s `fymesher dist` measurement with
  zero extra CLI calls). `guard()` records `bounds.single_wall_invented_p99_max` (`0.03`), `single_walled` (`bool`), and
  per-skin `invented_p99_rel`. Catches single-walled open-cavity authored props lidded inside their outer silhouette
  (`khr-water-bottle`: `sil_iou_min 0.9988`, `invented_p99_rel 0.1051`, `-7.3 / -6.0 dB` -> refused) with `0 / 17` false
  refusals across 15 public generated models and game props A/B.
- **Tests & numbers:** `scripts/lod/test_kl2_source.py::test_kl2v_guard_second_bound_catches_single_walled_lidded_cavity`,
  `scripts/bake/test_bake_kl2.py::test_kl2v_report_cannot_confuse_ray_miss_and_fallback_pct`; validation report in
  `docs/status/FYM-KL2v.md`.

## FYM-GM3 additions (2026-12-16): `skin.self_shell`, the clean visibility proxy, progress in clean's long loops

- **Module `skin.self_shell`** (Transform, problem class `double_shell_generated`, `--attributes`: yes). Removes the
  HIDDEN inner layer of a SELF offset shell: one closed, edge-manifold, consistently oriented component whose wall is
  folded back on itself (two thin slabs with a gap open only at the rim, as on generated bowls), then bridges the two
  rim loops the removal opens (greedy shortest-diagonal contour tiling, Christiansen and Sederberg 1978; the optimal
  form is Fuchs, Kedem and Uselton 1977). Rule: a face is a candidate when its visibility score is 0 (default 64
  directions) in a closed component; edge-connected candidates form a region; a region goes when it holds at least
  `min_region_share` of its component's area and at least half of its area is a thin self layer by the FYM-DG2 layers
  rule (`diagnose::layers`: a normal ray hits the same component within 0.02 x the bbox diagonal, normals within about
  45 degrees of anti-parallel). It then grows over the gap faces facing it, takes small cut-off kept pieces (islands,
  < 5 % of the removed area) with it, and every opened loop must pair with another loop of its component at a mean
  distance <= `max_bridge_rel` x the component diagonal. After bridging the component must again be closed and
  oriented and the strip must cross no other face; otherwise the component is left UNCHANGED and the reason is
  counted. Params: `min_region_share` (0..=1, default 0.01), `max_bridge_rel` ((0, 0.5], default 0.1), `max_loops`
  (2..=10000, default 64). Report `detail`: `components`, `closed_components`, `thin_self_faces`,
  `hidden_thin_faces`, `regions`, `regions_removed`, `components_changed`, `faces_removed`, `grown_faces`,
  `island_faces`, `bridge_faces`, `loops_bridged`, `refused` {reason: count} (`no_closed_component`,
  `no_thin_self_layer`, `no_hidden_thin_faces`, `rim_not_simple_loops`, `rim_single_loop`, `rim_too_many_loops`,
  `rim_loops_unpaired`, `bridge_degenerate`, `bridge_not_closed`, `bridge_self_intersects`), `visibility_run`,
  `watertight_in`, `watertight_out`, `seconds_layers`, `seconds_visibility`; a `rim_*` / `bridge_*` refusal is also a
  warning. An empty mesh is a typed error (as for every module). With `--attributes` the kept faces keep their attributes and a bridge face
  takes those of the kept face across the loop edge it closes; `run.json` gains `skin_self_shell` (one report per
  step). Not told apart: a deliberately hollow double wall whose gap cannot be seen is filled the same way; a thin
  wall seen from both sides (bowl, vase, lens) has no hidden thin faces and is never changed.
- **Recipes.** `recipes/gallery/generated_consolidate.json`, `generated_consolidate_decimate.json` (the router arm),
  `generated_consolidate_quad.json` and `generated_consolidate_quad_noise.json` run `skin.self_shell` after
  `clean.t210` (the recipes stay opt-in; default invocations are unchanged).
- **`clean.t210` visibility proxy (opt-in): `vis_proxy_above`** (faces; 0 = off, the default) and
  **`vis_proxy_faces`** (1000..=100000000, default 2000000). When a pass has more faces than `vis_proxy_above`, a
  vertex-clustering copy of about `vis_proxy_faces` faces (`prepass::cluster_decimate`, Lindstrom 2000, no manifold
  repair; its `error_bound` is the published distance bound) gets the same k1 / k2 ray test; a proxy face that is
  hidden and has no visible proxy face within two vertex rings is DEEP hidden, and a pass face whose nearest proxy face
  is deep and lies within 2 x `error_bound` (+ `eps`) is dropped without casting its own rays (every other face casts
  them as before). Report: `passes[].vis_proxy` {proxy_faces, error_bound, proxy_hidden, proxy_deep_hidden,
  transferred, seconds}, present only when the proxy ran. Without the param, outputs are byte-identical.
- **Progress.** clean's k1 and k2 visibility maps (and the proxy's) tick per 32,768 faces (a cancel checkpoint each);
  new stages `clean.visibility_proxy`, `clean.visibility_transfer`, `clean.keep_closed`, `clean.keep_closed_seal`
  and `skin.self_shell`. (Stage names were set when a segment ENDED until FYM-LOD351, below.)

## FYM-GM3n notes (2026-12-17): FYM-K1's inner parts with FYM-GM3's proxy and `skin.self_shell` (no new behaviour)

- `clean.t210` with `inner_parts: keep` (the default) and `vis_proxy_above` on: deliberate inner parts are set aside
  BEFORE the passes, so the visibility proxy is built from the pass input without them and never judges a kept part
  deep hidden; the output equals the one without the proxy (test `gm3n_vis_proxy_does_not_drop_a_kept_inner_part`,
  `crates/fymesher-core/tests/k1_inner_parts.rs`). The FYM-GM3 proxy test now runs with `inner_parts: drop` (under
  keep its nested sphere is set aside and nothing is left for the proxy to transfer).
- The four `generated_consolidate*.json` recipes set `"inner_parts": "drop"` on their clean step (FYM-K1); `skin.outer`
  before it already removes buried closed parts, so on a lamp with a nested bulb `keep` and `drop` give the same
  result there.
- `skin.self_shell` and a hollow wall: a hidden gap that is NOT a thin self layer (wider than 0.02 x the component
  diagonal over most of its area) is not removed (test `gm3n_wide_gap_flask_keeps_its_hollow_the_thin_layer_share_decides`);
  only a hidden THIN gap is filled. The proxy's 2-ring margin: test `gm3n_vis_proxy_margin_keeps_faces_seen_next_to_the_deep_region`
  (`crates/fymesher-core/tests/gm3_self_shell.rs`).

## FYM-Q7b additions (2026-12-16): quad on thin walls, finished

- With `extract.oriented_projection: true` (opt-in since FYM-Q7f; default mesh outputs stay unchanged except where the
  topology guards below refuse an exit-3 collapse), `fymesher quad` (route A, greedy) output changes on thin /
  double-walled / shelled working copies; numbers in `docs/status/FYM-Q7b.md` and `docs/status/FYM-Q7f.md`.
- LOD fold test is sheet-aware: `quad::lod::reduce_sheet(pm, budget, reference, ref_mesh, lock, rim_deg, sheet)`
  (`reduce_guarded` = `sheet: false`). With `sheet: true` (quad uses it when `extract.oriented_projection` is on; opt-in
  since FYM-Q7f) a face's fold test reads the reference sheet its own normal faces (`extract::closest_on_sheet` within 2
  mean polygon edges, each vertex carrying the normal of the reference face nearest to it at the start; a merged
  vertex carries the sum), not the nearest face, which on a wall thinner than the spacing is often the other side;
  a face whose normal is turned against the sheet of one of its corners (cosine < -0.5: corners on both walls) also
  counts as folded, and a ring or diagonal collapse never merges two vertices whose hints are turned against each
  other (opposite walls).
  The per-try cost stays local (Q6 step tables unchanged). `quad::poly::PolyMesh::compact_map() -> Vec<u32>` (old ->
  new index, `u32::MAX` = dropped; `compact()` calls it).
- `quad::cleanup::collapse_short_edges` takes a merge only when no topological defect the watertight rule reads grows
  (non-manifold, inconsistent, triangulated non-manifold, boundary edges; and the total), and ends with
  `separate_face_sharing(pm, tol) -> usize`: two vertices that share a face and are still closer than `tol` are moved
  apart (the larger index by the first of 10, 20, 40, 80, 160 x `tol` that clears every face neighbour), so the output's
  f32 weld cannot make them a non-manifold edge (exit 3).
- `diagnose::layers::thin_shell(&TriMesh) -> Option<(share, gap_p50)>`: double-shell area share and median wall gap of a
  mesh (the `diagnose` layers pass on one mesh).
- `fymesher quad` prints ONE stderr line `quad: hint: the working copy is a thin double-walled shell (...)` when at
  least 25 % of the working copy's area is a double-walled shell whose median gap is below the quad spacing. Open input
  (quad closed it into that shell): `fymesher clean <in> -o <cleaned.glb>` first. Closed input, when the spacing is
  above 3 gaps: the budget that puts the spacing at about 3 gaps (`fymesher quad <in> --budgets N`). No output,
  report or exit-code change.
- Diagnostics (no default effect, measurement only): `FYM_DEBUG_Q7B_OFF=relax,lodfold` (cleanup relaxation /
  LOD fold test back to the nearest sheet), `FYM_DEBUG_Q7B_FOLD=sheet|either` (LOD fold test without the straddle
  term and the opposite-wall merge refusal / plus the nearest-face test).
- Test fixture: `gm1v_validate` `gm1v_d1` sinks a sphere of radius 1.0 (was 0.6, smaller than the quad spacing: the
  test pinned an open output that FYM-Q7 closes).

## FYM-Q7bv additions (2026-12-17): second-model validation and hardening of FYM-Q7 + FYM-Q7b

- **LOD topological non-increase (`quad::lod::StepCounts::keeps_topology`, `quad::cleanup::keeps_topology_check`).**
  Ring collapses (`try_ring`, `apply_ring`), diagonal collapses (`diagonal_collapse_sheet`), doublet dissolution
  (`remove_doublets`), and strip-walk pairing (`pair_by_walk_keep`) now forbid growing any individual topological defect
  that the watertight rule checks (`nonmanifold_edges`, `inconsistent_edges`, `tri_nonmanifold_edges`, `boundary_edges`)
  in addition to total `poly::defects`. Fixes the remaining `buddha` 10,000-triangle exit-3 case (renumbering 42, where
  the LOD reduction traded zero-area extraction defects for a 4-face non-manifold edge with unchanged total defect count)
  at zero extra face-visit cost (`q6_ring_work` and `q6_walk_work` bounds unchanged).
- **Near-zero sheet hint guard (`quad::extract::MIN_SHEET_HINT_NORM = 1e-6`, GLM-LE2-3).** `closest_on_sheet` and
  `sheet_closest` fall back to the plain nearest point whenever `norm(n) <= 1e-6` (was `< 1e-300`), so opposing unit
  normals in a cluster that cancel to floating-point rounding noise never normalise noise into an arbitrary jump across a
  thin wall.
- **Consistent-winding fallback (`quad::has_consistent_winding`, GLM-LE2-2).** When more than 5 % of the working copy's
  shared edges are inconsistently oriented (unoriented triangle soups / checkerboard winding), greedy extraction,
  relaxation, LOD fold checks, and HIGH-reference untangling fall back automatically to unoriented nearest-point
  projection instead of discarding opposed faces.
- **Route-B merged report `chain_order` (`fymesher_quadwild::driver::remesh_lods_raw`, GLM-LE1-2).** Preserves route A's
  `chain_order` in the merged `QuadReport` whenever the route-A guard or fallback chain ran reordered on non-decreasing
  budgets (was unconditionally cleared).
- Validation artefacts, viewing file, and sheets: `docs/status/FYM-Q7bv.md`, `out/quads_v05/view/Q7bv.blend`,
  `out/quads_v05/sheets/Q7bv_contact_sheet.png`, `scripts/quads_q7bv/`.

## FYM-Q7f additions (2026-12-18): the oriented projection is a switch (default off)

- **Default changed back:** `ExtractParams::default().oriented_projection` is `false` (owner rule: the default is what is
  universally better; an edge-case win is a switch). The FYM-Q7 / Q7b sheet projection, the sheet-aware LOD fold test
  (`reduce_sheet(.., sheet: true)`) and the oriented cleanup / untangle run only with
  `--params '{"extract":{"oriented_projection":true}}'`. Reason: on open foliage cards shelled by `close`
  (`ph-anthurium-botany-01` at 1,500, `--allow-open`) the projection cost +4.61 dB visible error (FYM-Q7bv).
- **Still default (independent of the switch):** the exit-3 topology guards (`StepCounts::keeps_topology` in the ring
  collapse, `keeps_topology_check` in `diagonal_collapse_sheet` / `remove_doublets` / `pair_by_walk_keep`,
  `merge_keeps_topology` in the short-edge merge), `separate_face_sharing`, FYM-Q6's bounded-work ring / walk tables,
  and the stderr `quad: hint:` line on thin double-walled working copies.
- `quad_report.json` echoes `params.extract.oriented_projection: false`. Measurements: `docs/status/FYM-Q7f.md`.
- Tests: `q7f_default_params_leave_the_oriented_projection_off`, `q7f_the_switch_turns_the_oriented_projection_on`
  (`crates/fymesher-core/tests/q7_thin_wall_quads.rs`).
## FYM-Q8 additions (2026-12-18): no inside-out quads on thin closed shells; no closing skin on open scans

- **Inside-out retry (default, `extract.oriented_if_inverted: true`):** when the lattice extraction of a closed,
  outward working copy has a negative signed volume, the quad chain runs once more with FYM-Q7's oriented projection
  (`extract.oriented_projection`) and that run is written. Cause (stage dumps, `FYM_DEBUG_STAGES`): on a wall thinner
  than the quad spacing the nearest-point projection and the nearest-face flip test cross the wall; the untangle moves
  the outer wall's vertices onto the inner wall and the flip fix collapses the outer wall (t10k-53858-vase at 400
  triangles: +14,083 in, -27,529 after the extraction; flipped faces 26 -> 266 during the untangle). Only inputs whose
  extraction is inside-out are affected; `quad_report.json` then has `"oriented_auto": true`. With
  `--params '{"extract":{"oriented_if_inverted":false}}'` the first run is written and `"extract_inverted": true`
  says so.
- **`extract.oriented_closed` (opt-in, default false):** the oriented projection from the start on every closed,
  consistently wound working copy. Measured on the FYM-Q8 set (32 cells x 3 inputs): big wins on thin shells and
  generated double shells (arena-trellis2-bowl -10.6 / -15.5 dB, sweatshirt 5 % -5.5 dB, spar3d-fox 1 % -2.8 dB) but
  losses on a closed scan (gso-squirrel 5 % +2.2 dB) and a multi-part prop (khr-flight-helmet 5 %: +16 dB on 2 of 3
  inputs: the refit pulls a third of the surface inward), so it is not the default.
- **S1c skin guard (default, `close.skin_max_area_ratio: 1.5`; 0 = off):** the handle closing is dropped (the input
  goes on unchanged, `close.triggered: false`, `close.skin_area_ratio` = the ratio) when the closed surface has more
  than 1.5 x the input's area. A hole wider than the closing radius lets the outside flood in, so the "solid" is only
  the surface dilated by r cells and its boundary a thin double-walled skin (si-helen-keller-bust, open at the
  bottom: 1.89 x; quads then folded between the skin's walls). Every other closing on the set: <= 1.0 x.
- Measurements, protocol and pre-registration: `docs/status/FYM-Q8.md`, `scripts/quads_q8/`.
- Tests: `q8_thin_closed_shells_never_come_out_inside_out`, `q8_retry_runs_only_on_an_inside_out_extraction`,
  `q8_oriented_closed_key_turns_the_projection_on_for_closed_working_copies_only`
  (`crates/fymesher-core/tests/q7_thin_wall_quads.rs`); `crates/fymesher-core/tests/q8_close_skin.rs`.

## FYM-UV7: `fymesher uv --wrap` on scans, messy meshes and CAD (opt-in; no interface change)

Same switch as FYM-UV6 (`--wrap`, `{"wrap":{"on":true}}`); `--help` unchanged; the default output does not change
(the new steps run only with the switch). Method, sources and measurements: docs/design/UV_UNWRAP_UV7.md.

- What changed inside `--wrap`, in order: faces around singular edges (edges of more than two faces: duplicated
  triangles, coincident sheets) are joined pairwise for the unwrapper's adjacency (`wrap.pair_singular`); small
  handles (topological noise of scans, Guskov and Wood 2001) are found by growing balls of radius `wrap.handle_share` x
  the bounding-box diagonal and the smallest region around each goes to the default charts (`wrap.handle_share`);
  feature edges count only as lines (hysteresis between `wrap.feature_lo_deg` and `wrap.feature_deg`, at least
  `wrap.min_line_share` x the diagonal long); regions that cannot be wrapped are halved up to `wrap.split_depth` (now
  8); adjacent wrap charts merge, largest shared border first, when the shared border's curvature is small
  (`wrap.merge_curv_deg`), the union wraps within both stretch bounds with a shorter seam and fills its rectangle as
  well as the default merge requires (`wrap.merge_min_fill`), at most `wrap.merge_tries` attempts; islands of at most
  `wrap.tiny_faces` triangles are unfolded onto a neighbouring chart when the bound holds; and when the result still
  has more charts than the default unwrap of the same model, the default result is returned (`wrap.cap_default`).
- New keys of `wrap` (defaults): `pair_singular` (true), `handle_share` (0.05; 0 = off), `feature_lo_deg` (40;
  >= `feature_deg` = no hysteresis), `min_line_share` (0.05; 0 = keep every feature edge), `merge` (true),
  `merge_curv_deg` (90), `merge_min_fill` (0.7), `merge_max_bbox_growth` (1.1 since FYM-UV7v; 1e6 = off: a merge is
  refused when the union's bounding rectangle's area exceeds the sum of its parts' by more than this factor),
  `merge_tries` (2000), `tiny_faces` (2; 0 = off), `cap_default` (true). Changed default: `split_depth` 4 -> 8.
  Unchanged on purpose: `max_stretch` (1.15) and `max_stretch_linf` (3.0). Setting `pair_singular` false,
  `handle_share` 0, `min_line_share` 0, `feature_lo_deg` 60, `merge` false, `tiny_faces` 0, `cap_default` false,
  `merge_max_bbox_growth` 1e6 and `split_depth` 4 gives the FYM-UV6 wrap.
- Measured (the lane's, 24 public models, 16 unseen by the lane): islands median 1,050 (default) / 775 (UV6 wrap) /
  304 (UV7 wrap); atlas packing 0.572 / 0.583 / 0.660; wrapped surface share median 0.97 (scans 0.88 to 0.97);
  worst-triangle stretch up to 2.98 against 1.10 for the default; 0 flipped and 0 overlapping triangles on every
  output; default output byte-identical to main on 48 of 48 files. Known: 1 M-face scans take 13 to 15 minutes or
  time out.
- New keys of `report.wrap`: `wrapped_area_share` (surface share in wrap charts of the written atlas; 0 when the
  default was kept), `tiny_islands` (charts of <= 2 triangles in the written atlas), `tiny_merged`, `handles`,
  `handle_faces`, `singular_pairs`, `dropped_feature_edges`, `merges`, `merge_tries`, `merge_refused_curv`,
  `default_charts`, `kept_default`, and why attempts ended without a chart: `fail_cut`, `fail_disk`, `fail_map`,
  `fail_bound`, `fail_bound_linf_only`.
- With `cap_default` the default unwrap runs too, so `--wrap` takes the default's time on top of its own.
- The guarantee is unchanged: 0 flipped, 0 overlapping (exact check of FYM-UV5), every UV in [0, 1]; positions and
  triangles are never changed (the singular-edge pairing and the handle regions only change which faces share a chart).

## FYM-UV7v: second-model validation of `--wrap` (two fixes inside the opt-in path; no interface change)

Validation as a second model on 16 public models the lane had not used (pre-registered in
docs/design/UV_UNWRAP_UV7v_PREREG.md), attacks on every new step, both as tests in
`crates/fymesher-core/src/uv/tests_uv7v.rs`. `--help` unchanged; the default output is byte-identical to main (48 / 48
files, 24 models as .glb and .obj).

- **`report.wrap.wrapped_area_share` is inside [0, 1]** and exactly 1.0 when every face is wrapped. Before: two float
  sums in different orders could print 1.0000000000000009 (quadwild300-impeller). The UVs are not changed by this.
- **New key `wrap.merge_max_bbox_growth` (default 1.1; 1e6 = off).** A wrap-chart merge is refused when the union's
  bounding-rectangle area exceeds the sum of its two parts' by more than this factor. Cause measured with the trace
  below: `wrap.merge_min_fill` compares the union with the WORSE of its two parts, so a part that already fills its
  rectangle badly hands its low floor to the union (quadwild300-bracketinches: a chart filling 0.74 took a strip filling
  0.05, the union filled 0.09 with a 30 % larger rectangle, then took three more neighbours; the atlas fill fell from
  0.43 without merging to 0.23). `merge_min_fill` 0.75 .. 0.9 changed nothing on that model.
- **Diagnostics: `FYMESHER_UV_WRAP_TRACE=1`** (environment, any set value) prints one line per merge pass to stderr
  (`wrap.merge pass <tries> charts <n> uv_area .. bbox_area .. predicted_fill ..`: the atlas fill the live chart set
  would reach if every bounding rectangle were packed perfectly) and one line per merge attempt (`wrap.merge try charts
  a+b faces .. shared .. fill a+b .. uv .. bbox .. -> KEPT fill .. uv .. bbox .. cut .. < ..` or `-> refused`). The
  lines are diagnostics, not an interface: their format may change.
- **Known, pre-existing on main's default path (not changed here):** the worst-triangle stretch measured on the
  written atlas by an independent checker can exceed `report.stretch_linf` for 3D sliver triangles whose UV height is
  below the 2^-24 grid cell (si-apollo11-cm-exterior: 17.4 against 2.998; stanford-happy-buddha default: 3.86 against
  1.10). The report's stretch is that of the chart maps before the snap and the pack scaling.
- Results, the default rule under both readings of 1 dB (fails; worst-triangle stretch 3.0 against the default's 1.1),
  time on 1 M-face scans (13 .. 14 min at `split_depth` 8 and 4, peak RSS 715 .. 739 MB): the hand-back of the lane.

## FYM-UV8 + FYM-UV8b: `fymesher uv`, same output at default settings; `--wrap` wall time 33 -> 20 s at 4 threads (two new opt-in keys: `border.final_band`, `border.final_band_resolve`)

At default settings (the two new opt-in keys off) every change below keeps the output of `fymesher uv` byte-identical to
the serial code at any thread count (the 1-thread pool runs the serial reference; tests in
`crates/fymesher-core/src/uv/tests_uv8.rs`, `tests_uv8b.rs`). Uncapped comparison: the GLBs of plain and `--wrap` runs
matched main 6aca8f84, whose wrap attempts have no early stop, byte for byte on 38 repo models at 1, 4 and 16 threads.
Wall time, main -> this code, median of 3 on a loaded machine, `templates/human_body/lod2.obj` (26756 faces), at 1 / 4 /
16 threads: plain 4.6 -> 4.5 / 3.0 -> 2.5 / 2.5 -> 1.6 s; `--wrap` 45 -> 41 / 33 -> 20 / 33 -> 19 s.

- **`--wrap` (`wrap.cap_default`, on by default): the wrap unwrap and the default unwrap of the same model run side by
  side** (`rayon::join`). Their progress events interleave: the default arm's stages are named `uv.default:<stage>`
  (`uv.default:uv.charts`, `uv.default:uv.param`, `uv.default:uv.borders.final`, `uv.default:uv.pack`, ...). Such a
  name is never a plan stage, so it never moves `stage_index`; it is a sub-stage of the wrap arm's current stage. While
  both arms run, `fraction` comes from whichever arm ticked last.
- Packing: the masks of every (chart, rotation) of a scale try are built in parallel before the (serial) placement.
- `--wrap` chart merge (FYM-UV7): a union's wrap attempt stops as soon as its cut is as long as the bound the merge
  would refuse it at (exact: a cut only grows).
- **New key `border.final_band` (default false; opt-in).** The final border pass judges a re-route by re-flattening
  only the faces that changed chart: the vertices a chart had keep their UV, the new ones are placed by LSCM with the
  kept vertices pinned (Sander et al. 2003, "Multi-chart geometry images", section 4); the pair is kept when that map
  is valid, inside `max_stretch` / `max_stretch_linf` and its stretch does not grow (the same test as before), and the
  chart keeps that map. Example: `--params '{"border":{"final_band":true}}'`. Not serialised when false.
- **New key `border.final_band_resolve` (default false; opt-in, with `final_band`).** The band test is only a cheap
  filter: a pair it keeps is re-solved in full (both charts, as without `final_band`) and kept only when that passes
  the same test too.
- Measurements (time per model, thread scaling, quality against main): the FYM-UV8 / FYM-UV8b hand-backs.

## FYM-DC1: new defaults of plain `fymesher decimate` (default output CHANGED)

Plain `fymesher decimate` (also with `--prepass`, `--weights`, `--controls`) now runs QEM with crease planes only above
60 deg (`--crease-deg`, was 35), crease / boundary plane weight 0.5 (`--crease-weight`, was 100), a 90 deg normal-turn
guard (new flag `--max-normal-turn-deg`, was a fixed 60) and stall recovery on (new flag `--stall-recovery on|off`, was
off: when strict QEM stalls above the budget, the FYM-D1 passes 2-4 run; a closed mesh stays closed, FYM-WT1).

- Why: against Blender's Decimate COLLAPSE on 8 public models x 5 % / 1 % the old default won 4 / tied 1 / lost 11
  cells (median 1.26x Blender's error); the new one wins 15 / 0 / 1 (median 0.79x) and on 8 pre-registered held-out
  models 14 / 1 / 1 (median 0.79x; old: 6 / 0 / 10). Cause: weight-100 crease planes on every edge above 35 deg (scan
  noise) dominated the queue. Blender puts constraint planes on boundary edges only. Measurements, ablation and the
  two remaining losing cells: docs/research/dc1/DC1_DECIMATE_DEFAULT.md.
- Budget: gso-squirrel (genus 98) and khr-flight-helmet now reach 1 % (674 / 946 faces; before 1418 / 1791, Blender
  1238 / 1047).
- Report: the JSON has a new member `qem` = `{crease_deg, crease_weight, max_normal_turn_deg, stall_recovery}`, the
  settings the run used (not with `--work`).
- The pre-DC1 bytes: `--crease-deg 35 --crease-weight 100 --max-normal-turn-deg 60 --stall-recovery off`.
- Not changed: `--work`, the `decimate.qem` module and `builtin:decimate` (their defaults stay 35 / 100 / 60, no stall
  recovery), every internal caller (quad, remesh, field pre-decimation, bench).
- Rust: `drivers::decimate::DecimateMode::Plain` has two more fields (`max_normal_turn_deg`, `stall_recovery`);
  `DecimateMode::plain_cli()` (the new defaults, constants `CLI_CREASE_DEG` ...) and `DecimateMode::plain_legacy(deg,
  weight)` (the old plain path). `--stall-recovery`'s CLI default is derived from `CLI_STALL_RECOVERY` (FYM-DC1v).
  Tests: crates/fymesher-cli/tests/dc1_decimate_default.rs.
- Second-model validation (`FYM-DC1v`, `docs/research/dc1/heldout2_models.json`): on 10 unseen public models across 5
  classes (CAD, scan, generated, game props, organic) x 5 % / 1 %, the new default beats the old default 18 / 0 / 2
  (median 0.68x; all 5 classes improve, the 2 losses are 1 % stalls where `old` stops at 2.1-3.5x budget) and beats
  Blender Decimate COLLAPSE 16 / 1 / 3 (median 0.89x; old: 5 / 1 / 14). All 52 cells (20 + 32) exit 0, are `cmp`-identical
  at `RAYON 1 vs 4`, keep 0 boundary edges in the `.glb` file on closed inputs, and preserve signed volume sign; 36 / 36
  unchanged-caller invocations `cmp`-match `main`.

### Equal-count check for function-search levels

For numeric terms levels that draw a program or redraw a partial region (not `min`, `--split parts` or the spike),
`scripts/structure/run.py` also runs plain `decimate` on the input file targeting the actual emitted triangle count.
Only an exact-count result that preserves closure on closed inputs and passes FS12 can replace the program. It does so
if the program fails FS12 or has higher `mean_vis`, lower `sil_iou_mean` or higher `back_facing_vis_share` on the same
bench-score settings. Ties keep the program. `program.json` records `levels[].comparison` (faces, selected, why,
available scores) and `levels[].cook_failures` on failed calls. A missing comparator is not a win: the reason is
reported and FS12 still applies. The selected mesh is used for copies and imports; plain levels have empty guides.
Blender shows the choice and failed calls in the level summary. Exit codes and ladder decline rules are unchanged.

## FYM-FS13: regions inside one component (`scripts/structure/run.py --regions partial`, opt-in)

New option of the terms engine (`--engine terms` / `--levels`, not with `--split`): `--regions whole|partial`, default
`whole` (outputs byte-identical to before: 12 of 12 inputs `cmp`-identical to main in the lane). `--regions partial`
with `--split parts` or the spike engine exits 2. Method and citations: docs/design/FUNCTION_SEARCH_FS13.md.

- What it does: a component that the search does not explain as a whole (program not accepted, or > 3 % of it
  unexplained) gets primitive region proposals inside it (plane, cylinder, cone, sphere; Efficient-RANSAC style).
  A region is accepted at the existing per-term line (loss <= `terms.ACCEPT_LOSS` 2.5 h, p90 <= `terms.MDL_COVER_H`
  3 h) plus a systematic-error line (`region_partial.BIAS_H`, 0.25 h). The component is cooked as before; on the
  cooked mesh every accepted plane / cylinder / cone piece is redrawn from its own boundary loops (no new vertex);
  a piece that cannot be stitched watertight is dropped (mesh kept there), never the run. Freed faces go back to the
  cook (at most 3 cooks); the budget stays hard; the FYM-FS12 output guard judges every level.
- `program.json` additions (only with `--regions partial`): `regions_mode: "partial"`; `regions_partial`: one row per
  proposal `{id, component, term, params, faces, face_share_of_component, area_share_of_component, visible_share,
  residual_h {mean_h, p90_h, nrm_dev, bias_h, loss_h}, accepted, drawn_if_accepted, why}`; per level
  `residual.partial`: `cooks` (per cook: `cook_budget`, `cooked_tris`, `after_regions_tris`, `pieces` (per piece:
  `proposal`, `kind`, `faces_before`, `emitted`, `faces_after`, `how` or `why`), `undone` when a redraw would open
  the mesh), `final_tris`, `redrawn_face_range` `[start, end)` (the redrawn triangles in the level OBJ's face order).
- `decision.explained_visible_share` counts the accepted drawable regions too (the `--decline-exit` 5 % line), without
  counting a face twice; `decision.accepted_regions` counts them as regions.
- Exit codes unchanged (0 ok, 2 bad arguments, 10 declined, 124 timeout).

## FYM-FS13v additions (2026-12-18): `run.py` `_clean` exact-key fix and `--regions partial` validation

- **`scripts/structure/run.py` `_clean` key-drop fix:** `_clean` now drops exact path / timing / per-face array keys
  (`seconds`, `times`, `wall`, `welded_obj`, `input`, `output`, `path`, `mesh`, `face_vis`, `fids`) and timing suffixes
  (`_seconds`, `_times`, `_s`), instead of any key whose name ends in one of those words (which previously dropped user
  and report metrics ending in `input`, `path`, `output`, `mesh`, or `wall` such as `visible_share_of_input`,
  `snapped_to_input`, and `mem_kb_saved_input`). Top-level `input` and `mesh` file names in `program.json` remain
  preserved by `_dump`.
- **Validation & tests:** `scripts/structure/tests/test_fs13_regions_partial.py` (+4 unit tests: `_clean` key retention,
  acceptance `accept_h` / `cover_h` bounds under zero-bias ripple, `_check_patch` fold-normal refusal, and `3 h` vertex
  transfer gate; `11/11` mutants killed); default `--regions whole` verified `14/14` (`110/110` files) `cmp`-identical
  to `main`; held-out numbers in `docs/status/FYM-FS13v.md`.

### FYM-FS9 additions (2026-12-15): head cage ladder and the budget by need (scene mode, `run.py --split parts`)

- `scripts/structure/terms/head_cages.py`: `python head_cages.py build [--out DIR]` regenerates
  `templates/human_head/cages/` (`cage_<n>.obj` in template space, `cages.npz` with per-cage quads `<n>_Q`, weights CSR
  `<n>_W_data/_indices/_indptr` over the ICT LOD2 vertices and one-to-one parents `<n>_parent`, `cages.json` manifest
  with `role_loops`, `features`, `licence_note`). API: `closed_fine_head()`, `build_ladder()`, `load_ladder()`,
  `load_features()`, `place_cage(cage, V_lod2_fitted, mirrored, flip) -> (V, Q)`, `dissolve_doublets(Q)`.
- `scripts/structure/scene_head.py`: switches `HEAD_CAGE`, `NEED_BUDGET`, `PLANES_MIN_QUADS`, `SEAM_RESERVE`;
  `allocate_common_error(parts, budget)`, `term_options`, `box_options`, `residual_curve`, `head_cages(an, t)`,
  `cage_for_tris`, `head_loops`.
- `program.json` levels (scene mode) gain `head` (`drawn` cage / planes, `cage`, `quads`, `err_vs_fine_cage`, `fit`:
  input head region <-> cage mean / p90 and cage -> input mean, x diag) and `need_budget` (method, `lambda_x_diag`,
  per part `tris`, `err_x_diag`, `options`, residual `trials`, `head_planes_why`); `face.loops_measured` is the cage's
  output loop count by role when the head is a cage.
- `terms/chord_lod.reduce_keep_loops(..., return_pin=False)`: opt-in, returns the pin labels in the report.
- `scripts/structure/owner_scene/fs9_score.py` (FS8 scorer + progress row), `fs9_blend.py` (owner view file).

### FYM-FS9b additions (2026-12-18): low head cages by a global re-layout (scene mode data; default mode unchanged)

- `scripts/structure/terms/head_relayout.py` (new): `LOW_RUNGS` (cage_60 / cage_250 specs: box cuts by feature
  name, sockets, refit), `SPLIT_RUNG` (cage_1000), `box_surface(X, Y, Z) -> (P, Q, cells)`, `add_socket(P, Q, qi,
  centre_uv, radii_uv) -> (P, Q, loops, inset, corners)`, `HeadFrame(Vf, Ff)` (`project`, `star_samples`,
  `to_box_front`), `build_layout`, `refit(V, Q, samples, rounds, spring, pin, pin_w)` (Hoppe et al. 1993, fixed
  connectivity), `place_sockets`, `affine_weights(P, Vf, k, Ff, spacing)`, `build_low_rung(spec, Vf, Qf, Wf, feats,
  ...)`, `split_quads(V, Q)`, `build_split_rung(...)`.
- `scripts/structure/terms/head_cages.py`: `LADDER` entries carry `method` (`relayout` for cage_60 / cage_250,
  `split` for cage_1000; cage_3000 stays a collapse); `derived_rungs(fine, cages)`, `rebuild_derived(cage_dir)`;
  `python head_cages.py build --derived-only [--out DIR]` rebuilds cage_60 / cage_250 / cage_1000 inside existing
  ladder data (cage_3000 and the fine head unchanged; about 40 s); a full `build` collapses only fine -> cage_3000 and
  then derives the rest. The derived rungs store their weights as float64 (`<n>_W_data`; affine, rows sum to 1).
- Data `templates/human_head/cages/`: cage_60 56 quads, cage_250 246, cage_1000 984 (cage_250 split once), cage_3000
  3,000 (unchanged). Parents: cage_250 -> cage_1000 is the identity (the split keeps cage_250's vertex ids);
  cage_60 -> cage_250 and cage_1000 -> cage_3000 by the Hungarian assignment as before.

## FYM-BK5 additions (known gaps of the internal baker)

- **High normal map on `TEXCOORD_1..3`**: `HighScene::tangent_sets[n]` holds MikkTSpace tangents built from UV set `n`
  for every set a material's `normalTexture` samples (was: set 0 only, `corner_tangents`); a high without
  `TEXCOORD_0` keeps its set numbering (`uv_sets[0]` empty) instead of dropping the normal map (GLM-LF1-1).
- **UDIM height**: `BakeParams::height_range` / `fymesher bake --height-range global|tile` (default `global`).
  `global`: every `height.<UDIM>.png` uses ONE `scale` (`2 x` the largest `|h|` over all tiles); `tile`: each tile its
  own. `bake_report.json` `maps.height` gains `range_mode` and `tiles` (`{"1001": {range, observed_range, midlevel,
  scale}, ...}`, keyed by tile number); decode `h = (v - midlevel) * scale`. With `tile` the top-level `scale` is
  omitted (no single scale decodes every tile). Single-atlas bakes: unchanged (no `tiles`, no `range_mode`) (GLM-LF1-3).
- **Alpha cut-outs in hemisphere rays**: `ao`, `bent_normal` and `thickness` rays pass through alpha-MASK texels below
  `alphaCutoff` (as correspondence rays since FYM-BK3v). The GPU kernel has no textures: a high with an alpha-MASK
  material traces its hemisphere rays on the CPU (`backend_used` stays `gpu` for the correspondence rays); bytes equal
  the CPU's. `HighScene::has_mask` (new field). Highs without MASK: the same BVH queries as before (bytes unchanged).
- **Default gutter**: `BakeParams::margin_px` is now `Option<u32>` (`None` = `bake::default_margin_px_for_size(size)`
  = `16` at `size >= 1024`, `8` below; `BakeParams::effective_margin_px()`); `fymesher bake --margin-px` has no fixed
  default any more; `bake_report.json` `margin_px` is the width used. Recipes that set `margin_px` keep it. Only texels
  no ray hit change (gutter texels, and ray-miss texels inside islands that the wider dilation now reaches); `--auto-unwrap` still packs with `8` px unless `margin_px` is given.
- **Texture decode on demand**: `HighScene::build_with_needs(mesh, attrs, v_up, TextureNeeds)` decodes only the
  texture slots a requested map samples (`bake::texture_needs(&maps)`: base colour <- `color` / `basecolor`;
  metal-rough <- `metalrough`; normal <- `normal` / `ao` / `bent_normal` / `curvature`; emissive <- `emission`; the
  base-colour texture of an alpha-MASK material always). `HighScene::build` = all slots (the probe). A corrupt texture
  that no requested map samples no longer fails the bake.
- **Study hook (environment)**: `FYMESHER_BAKE_SURVEY_FLOOR=<fraction of the high diagonal>` raises the floor of the
  surveyed per-vertex cage offset (`--cage survey`, default `0.0005`); a measurement switch, not a product setting.

## FYM-BH1 (2026-12-18): a missed face budget never exits 0

- **Exit 4 = `EXIT_BUDGET_MISSED`** (crates/fymesher-cli/src/budget.rs, next to `EXIT_WATERTIGHT_BROKEN` = 3): the
  command wrote its output, but the written mesh has more faces than `budget x (1 + tolerance)`. The output IS written,
  the stdout JSON is printed as on success with two extra keys (only on a miss; the report of a run that meets its
  budget is unchanged): `budget_missed: true` and `budget_check = {missed: [{what, reached, budget, tolerance, limit,
  stop_reason}], allow_over_budget}`; one stderr line `fymesher: budget missed: N faces for a budget of T (more than P %
  over; <what>: <stop reason>) (exit 4; pass --allow-over-budget to accept it)`. `--allow-over-budget` turns it into
  exit 0 with a `warning:` line; the fields still say so. A broken watertight rule wins (exit 3; both blocks present).
- Paths and tolerances (a miss is strictly above the limit; under-budget outputs are never refused by this rule):

| command | budget | tolerance | `what` | stop reason |
|---|---|---|---|---|
| `decimate --target-faces` (plain, `--work`, `--weights`, `--controls`) | target | 10 % (none documented) | `output` | `stats.stopped`, the controls `message`, else `stalled (no legal collapse left)` |
| `remesh --target-faces` (tri mode) | target | 10 % (its documented "within 10 %") | `output` | the budget re-runs that did not converge |
| `quad --budgets`, `remesh --mode quad*` | each LOD's budget (triangles) | `quad::BUDGET_TOL` = 10 % | `LOD k` | `budget_miss.reason` (`over_budget`) |
| `voxel --faces` / `--budgets` | each LOD's budget | 10 % | `output` / `lod<i>` | the ladder QEM's `stopped`, else its stall |
| `run` (plain): the final deliverable budget step (`decimate.qem`, `decimate.qem_vis`, `decimate.qem_multipart`, `decimate.work`, `remesh.tri`, standalone `voxel.remesh` scaled by `oversample`, or `quad.route_a`; intermediate working-copy steps and `cull.crumbs` are not deliverable budgets) | the final surface `faces_out` vs `target_faces` (`quad.route_a`: each LOD's `tris` vs `budget`) | the recipe's `budget.tolerance - 1` (default 1.02 -> 2 %; 10 % without a `budget` block; `quad.route_a`: `quad::BUDGET_TOL` = 10 %) | `step <id>` (`quad.route_a`: `step <id> LOD k`) | the step's `stopped` (`quad.route_a`: `budget_miss.reason`); `decimate.qem_multipart` also names the recovery's volume limit when it refused collapses (FYM-FIX295) |
| `run --attributes`: the final `decimate.qem` (keep-UV) or `decimate.qem_multipart` step vs the written surface `faces` | `target_faces` | as `run` | `step decimate.qem` / `step <id>` | `keep-UV floor: <cause>` (FYM-A15), the multipart parts above their share |

- In `run` the fields are on stdout only (`run.json` is written by the executor before the check and is unchanged).
- Since FYM-DC1 the plain `decimate` default is `--stall-recovery on`, which takes most inputs to any budget (disjoint
  tets, cubes, a single torus reach 4 faces; since FYM-FIX295 the volume limit can stop it above the budget): the plain path exits 4 only where the recovery itself
  stalls (many disjoint closed components: 8 toruses (R 1, r 0.3, 16 x 8, 4 apart) stall at 42 to 48 faces, depending on how the file writes the same geometry) or with `--stall-recovery off` (the pre-DC1
  stall on 10 tets: 20 faces for a budget of 4). `crates/fymesher-cli/tests/bh1_budget_cli.rs` tests both settings.
- Callers (`FYM-BH1` + `FYM-BH1v`): `scripts/lod/make_lods.py` exits **4** (was 3, FYM-KL1) when a LOD misses its budget by more than 2 %
  (`--allow-over-budget`: exit 0 + a warning); a CLI step that exits 4 is read as written (keep-UV run, the fallback
  decimate, `aggressive.py`'s decimate / voxel) and `reached` decides as before. `scripts/router/route.py`,
  `scripts/router/evaluate.py`, `scripts/bench/baselines/arms.py`, `scripts/bench/score.py`, `scripts/bench/run.py`,
  `scripts/gallery/run_gallery.py`, `scripts/search/cache.py`, and `scripts/rd/run_rd.py` read an arm that exits 4 as
  written (`WRITTEN_RCS = (0, 4)`) and score it so the budget guards / curves judge `tris_out` as when such a run exited
  0; `route.py`'s own exit codes are unchanged (it never exits 0 with a candidate above 1.02 x budget: `usable_row`).
  `scripts/structure/{fym_io.py,scene_engine.py,terms_engine.py}` cooks, `scripts/bake/study/run_study.py` fallback
  decimate, and `scripts/attrs/{a12_measure.py,a13_floor.py,a15_bench.py}` floor sweeps accept 4. `scripts/longshot/_common.py:run_fymesher`
  (every longshot family's candidate), `scripts/gallery/quad_bench.py`, `scripts/quadriflow/{acceptance.py,rejected12.py}`,
  `scripts/structure/fs13/study.py`, `scripts/uv/compare/make_inputs.py`, `scripts/progress/measure_p1.py` and
  `scripts/guides_quads/synth.py` read 4 as written too. The Blender add-on
  (`commands.run_checked`, `mesh_bridge.run_cli` for Node Trees, `mesh_panel._check_exit`, `live.Job` chains) imports a
  result that exited 4 and prints a warning. The MCP server reports exit 4 as before for any non-zero exit (`error` =
  the stderr line, the JSON kept).

## FYM-BK7 additions (2026-12-19): `fymesher bake` speed lane (same bytes on the CPU path)

The CPU baker stays the reference; every fast path below is tested against its scalar oracle and gives the same PNG
bytes (unit / integration tests, and 1 vs 4 rayon threads identical in `tests/bk7_bake_fast.rs`). Measured CLI
evidence is revision-bound (FYM-BK7 hand-back, audited by GPT-BK7r): at lane revision `5aa9a869` the CPU maps were
`cmp`-identical to main's fymesher bakes on 24/24 PG9d files (6 models x 1024 / 2048 px x normal / ao); at the BK7
tip `fe32da68` only on 6 files (cone, gearbox, shuttle at 2048 px). The FYM-BK7f fixes below were not re-measured on
the PG9d set.
- **AO / bent-normal rays**: the valid rays of one subsample (one origin) walk the BVH in packets of up to
  `bvh::PACKET_MAX` = 16 rays (`Bvh::occluded_packet`, packet traversal after Wald et al. 2001); a subsample with
  more valid rays takes several packets in ray order (`--rays 64` -> up to 4 packets). Each ray's box and triangle
  tests are exactly the ones `Bvh::occluded` applies, so each answer is the same bit, and the counts / bent-normal
  sums are accumulated in the original ray order. `Bvh::occluded_hinted_tmax` is the finite-length form of the
  FYM-C3 occluder cache. Timing switch (environment, read once per process, same bytes):
  `FYMESHER_BAKE_AO_WALK=plain|hint|packet|packet_base` (default `packet`: 16-lane branch-free box and triangle
  tests, AVX2 when the CPU has it at run time, else the baseline ISA = `packet_base`). Highs with alpha-MASK
  cut-outs keep the per-ray cut-out walk whatever the switch says.
- **Parent table (FYM-BK7f)**: `HighScene` has no new field. The BVH parent table the `hint` walk needs is built on
  first use inside the `Bvh` (`Bvh::parents_cached`; the bake builds it before measuring the heap, and only for
  `FYMESHER_BAKE_AO_WALK=hint` with `ao` / `bent_normal` requested and no MASK material, also with `--backend gpu`
  where it stays unused), and `Bvh::heap_bytes` /
  `bake_report.json` `high_heap_bytes` / `bvh_heap_bytes` count it (4 bytes per node) exactly when it is held.
  `Bvh::parents()` still returns an owned copy and retains nothing.
- **Rasteriser**: tiles are rasterised in bands of 16 rows in parallel (`raster::rasterize_tile`; the whole-tile pass
  is `rasterize_tile_reference`, the oracle; exact UV ties at band boundaries, conservative edges off / on, are
  tested). Correspondence queries are built in parallel.
- **Gutter dilation**: a row-parallel gather (`dilate::dilate_gutter`), byte-identical to the scalar offset-major
  reference (oracle test on random masks). FYM-BK7f: the gather keeps per-row `(column, offset)` entries and computes
  linear texel indices in `usize`, so a public call on a map whose `width * height` exceeds `u32::MAX` (e.g.
  65536 x 65537) addresses the right texel (the CLI's `--size` <= 16384 never got there).
- **Report**: `bake_report.json` `stage_seconds` gains six sub-stage keys: `tiles.raster` (rasterisation + building
  the correspondence queries), `tiles.trace` (correspondence rays; GPU backend: the GPU ray stages, incl. GPU AO
  rays), `tiles.shade` (shading and reduction, incl. the CPU hemisphere / AO rays), `tiles.blit` (copy into the
  atlas buffers), `write.dilate` (gutter dilation calls), `write.encode` (PNG encode calls). Semantics: elapsed
  (wall-clock) seconds of the calling thread around those sections, NOT CPU-seconds (a parallel section reports its
  wall time); each value is measured per bake in local accumulators (FYM-BK7f: no thread-local state). In one atlas
  the four `tiles.*` keys are parts of `tiles` and the two `write.*` keys parts of `write` (the rest is not timed
  separately, so they do not add up to the parent). With `--udim` the six keys are the SUM over every atlas, and
  `write.encode` also counts the deferred height encode once (`--maps height` encodes after the last atlas); the
  pre-existing parent keys (`tiles`, `write`, `gpu_upload`) still hold the FIRST atlas only, so in a UDIM report a
  sub-stage may exceed its parent. The keys are diagnostics; their values differ on every run.
- **GPU** (`--features gpu`, `--backend gpu`): kernels unchanged by BK7 (the shared rasteriser / query / write code
  did change). Measured once (build `gpu-s3`, revision `5aa9a869`) vs the CPU path on the six PG9d models at
  2048 px: `normal.png` byte-identical; `ao.png` NOT byte-identical (f32 rays): max error 4-24 LSB, on at most 257
  texels = 0.0061 % (gearbox; toy car 8 LSB on 89 texels = 0.0021 %). Not re-measured at the BK7 tip or here; no
  bound is claimed for other models, and no Cycles pixel or speed parity is claimed.
## FYM-DC3: `decimate --keep-components` (opt-in; the default recovery changed under FYM-FIX295)

FYM-DC2 found that the stall recovery of plain `fymesher decimate` can delete a whole closed part (until FYM-FIX295,
whose volume limit refuses that for a part that is not flat when the recovery starts): on 3 / 8 disjoint
tori at `--target-faces 4` the output keeps 1 or 2 of them (`watertight: true`, because a deleted part is "closed"
vacuously; exit 0 for the 3 tori, whose 4 faces meet the budget; since FYM-BH1 exit 4 for the 8 tori, whose two kept
tori miss it). DC3 measured where (`dc3_unlimited_recovery_deletes_parts_in_the_topology_stages`): strict pass 1
and recovery stage 1 (manifold, link condition) keep every part; the topology-changing stages 2-3 (pass 3 / pass 4:
the edge's own faces plus the folded / duplicate faces it drops are every live face of a part) delete them. The only
emptiness guard before DC3 is global (a collapse may not empty the whole mesh).

- `fymesher decimate ... --keep-components` (default off): a collapse whose dropped faces are every live face of one
  CLOSED vertex-connected part of the input is refused, and so is a placement that would lose such a part's input
  volume sign (`sign(V_in) x V <= 1e-9 x |V_in|`: inside out or flat; an inward-wound part stays inward-wound: this
  is the SIGN only, a cavity part is not kept inside its solid, see Scope). FYM-DC3f:
  both checks run from strict pass 1 on (two tetrahedra at `--target-faces 4` were flattened there to back-to-back
  triangle pairs), volumes are taken about a fixed part-local origin (bbox centre) with compensated sums (world-origin
  determinants cancelled on a 0.1-unit tetrahedron at 1e6), and in the recovery a guarded closed part is kept closed
  even when an open part elsewhere disarms the global closure check (`stall_keep_closed`). The output stops above the
  budget instead: that is a missed budget like any other (FYM-BH1): exit 4 with the mesh written only when the face
  count is outside BH1's tolerance band (`--allow-over-budget` -> 0, same bytes); inside the band exit 0 with
  `target_met: false` (e.g. 12 faces at `--target-faces 11`); an unallowed WT1 failure takes precedence (exit 3, also
  written; `--allow-open` alone then leaves the 4). The stderr line `note: --keep-components: target_faces N not
  reached: ...` is printed whenever `target_met` is false.
- Fail closed (FYM-DC3f), exit 2 and nothing written: (a) an input with a closed part of (near) zero volume
  (`|V| <= 1e-9 x bbox_diag^3`, e.g. two back-to-back triangles; WT1-closed but with no orientation to protect),
  refused before decimating; (b) an output that fails the independent output check
  (`decimate::check_kept_parts`): every closed, not flat input part (labels of the mesh handed to the QEM, traced
  through `DecimateDetail::face_alive`) must have faces in the output, those faces must be a closed surface of their
  own, and keep the input volume sign, at the precision the file stores (OBJ: f64 exactly; GLB: positions rounded
  to f32). This catches what the loop cannot see: the f32 weld of seam inputs (C2v) dropping a tiny closed part that
  lies inside one f32 cell, and a part that rounds flat in a GLB (a unit tetrahedron at 1e8). A missed budget is never
  turned into exit 2, and an exit-2 refusal never writes.
- JSON (only with the flag): `qem.keep_components: true` and an object `keep_components` with `guarded`, `parts_in`
  (vertex-connected parts of the mesh the QEM ran on: after the pinch split, and after the f32 weld when the seam path
  runs), `closed_parts_in` (every index edge has two faces wound oppositely), `closed_parts_in_inward`,
  `closed_parts_in_flat`, `closed_parts_out` (closed input parts with a face in the output), `closed_parts_out_closed`,
  `closed_parts_out_sign_lost` (input sign not kept), `closed_parts_lost_per_stage` (`[pass1, pass2, pass3, pass4]`),
  `refused_empties_part`, `refused_inverts_part` (counted whenever a placement failed only by the volume check and none
  won), `target_faces`, `faces_out`, `target_met` (exact: `faces_out <= target_faces`, also inside the 10 % band where
  BH1 reports no miss), `output_check: {precision: "f64"|"f32", parts_checked, parts_position_checked, seam_weld?}`.
- FYM-DC3g, which parts are checked (review GPT-DC3fr): when the decimator runs on its f32 seam-welded copy (C2v: f32-
  coincident vertices, watertight by position, index boundary edges), the guarded parts are the WELDED parts, and a part
  open before the weld may be closed after it. The driver predicts that weld (`decimate::seam_weld_lineage`), censuses
  the welded mesh too and refuses before decimating (exit 2) a welded closed part that is flat, and any closed input part
  the weld changes (faces removed, split, merged with other faces, or opened: its membership is ambiguous). After the
  run the weld that actually ran (`DecimateDetail::seam_weld_face_map`) and the report's part counts must match the
  prediction (else exit 2), and the output check runs on BOTH censuses at the written precision; JSON
  `output_check.seam_weld: {faces_dropped, parts, closed_parts, parts_checked}` (only when the weld ran; then
  `closed_parts_in` of the report equals `seam_weld.closed_parts`, while `parts_checked` counts input parts). Closure
  is also checked by POSITION (`PartCensus::pos_closed`): with equal positions welded at the written precision, every
  edge of a guarded part has two faces of that part wound oppositely and no face has a repeated corner position, for
  every guarded part that was so in the input (two disjoint tetrahedra whose edges round onto one f32 edge at 1e8 are
  refused as GLB, kept as OBJ; parts sharing only a corner, e.g. split pinch copies, pass). FYM-DC3h (review GPT-DC3gr):
  and no face of a guarded part has zero AREA at the written precision (exact test: the cross product of its stored
  edge vectors is the zero vector, `decimate::face_zero_area`), so three distinct corners that round onto one line are
  refused too (a tetrahedron at y = 1e8 with a face split at E = (1, 1e8 + 1, 0), which rounds strictly between two
  corners, is refused as GLB and kept as OBJ; the safe control needs BOTH E = (1, 1e8 + 8, 0) AND C = (0, 1e8 + 32, 0),
  then it is kept as GLB: with C at 1e8 + 16, C B E already round onto one f32 line). Required for every guarded part
  without a zero-area face in the input (`PartCensus::pos_nondegenerate`, separate from `pos_closed`: a part
  degenerate in the input keeps its position-closure check). Messages: "would have a face of zero area at the output's
  f32 precision"; no new JSON field (`parts_position_checked` still counts `pos_closed` parts). With the flag, `FYMESHER_DECIMATE_TRACE` naming
  the output or the input is refused before any I/O (the trace is written during the QEM, before the check). FYM-DC3i
  (review GPT-DC3runv): the trace path is resolved through up to 40 symlinks (the Linux limit) INCLUDING the final
  name a dangling chain ends at, and a trace (or output) whose destination cannot be established (a longer chain, a
  loop, a directory that does not resolve) is refused the same way (exit 2, fail closed) instead of being compared as
  literal text. A trace at a distinct path is still written (also when the mesh is refused): "nothing written" means
  the mesh destination, the separate diagnostic is not a mesh output.
- Scope, what it does NOT do: open parts (any boundary / non-manifold / mis-wound edge) are not guarded (counted in
  `parts_in` only). A part may still change genus, split in two (it then counts once), get slivers or, in stage 3,
  locally inverted faces as long as its total signed volume keeps its sign; self-intersection and nesting (a cavity
  part that ends up outside its solid) are not checked. Only geometry is guarded: UVs / normals / materials are not
  written by this path (plain `Writable::Tri`). Parts
  are the input's after `split_pinch_vertices` (a part joined only at a pinch vertex counts as two). The budget is a
  request: n closed parts need at least 4n faces (a tetrahedron each; 14 per torus if the genus stays).
  Measured on the DC2 fixtures at `--target-faces 4` (DC3 hand-back, before DC3f; re-measured on the `repr` files by
  FYM-DC3run after DC3h: 12 / 52 faces, both exit 4): 3 tori -> 12 faces (3 of 3 kept; default: 4
  faces, 1 torus), 8 tori -> 32 faces (`%.12g` file) / 52 faces (`repr` file; two tori stop at 14 faces with their
  genus), 8 of 8 kept either way (default: 1 / 2 tori). Inputs that differ in the last bits may still give different
  meshes; the guard makes the part count the same, not the geometry.
- Refused (exit 2, nothing written) instead of ignored: with `--stall-recovery off` (no recovery to guard), `--work`,
  `--weights`, `--controls` and `--prepass on|auto` (other code paths whose parts the guard does not see).
- Cost: one vertex-connected labelling of the input (`edges::face_components_by_vertex`, O(F), one `u32` per face;
  the driver holds a second census for the output check), O(1) per collapse for the emptiness check, O(valence) per
  tried placement for the volume check, one O(F) census at the end and one O(F) output check. Single-threaded and deterministic like the rest of the QEM.
- Core API: `DecimateParams::stall_keep_components` (guard) and `stall_track_parts` (report only, no guard, same output
  bytes); `DecimateDetail::parts: Option<PartsReport>`; `decimate::PartCensus`, `decimate::check_kept_parts`; driver
  `drivers::decimate::decimate_keep_components(.., f32_positions) -> Result<(out, PartsReport, KeptPartsCheck)>`. Both
  default `false`: every existing caller (`decimate.qem`, multipart, attributes) is byte-identical to before.

## FYM-GM4 additions (2026-12-18): the generated-mesh consolidation recipes end CLOSED; `skin.self_shell` `per_region` and `drop_debris_below`

- **Recipes** `recipes/gallery/generated_consolidate.json`, `_decimate.json`, `_quad.json`, `_quad_noise.json` (all
  opt-in): the `clean.t210` step now also sets `close: "outer"` and `close_skin_arrangement: true` (FYM-C1 / FYM-C3b,
  already on main: closing rounds of MeshFix-style erosion + Liepa re-fill (Attene 2010; Liepa 2003), a forced last
  seal, then `skin.outer` with the local-arrangement fallback), so a rim the hidden-wall drop opens and the seal refuses
  (`big_pierced`, near folds) is closed; the `skin.self_shell` step sets `per_region: true` and
  `drop_debris_below: 0.001`. Default invocations (no recipe, or other recipes) are unchanged.
- **`skin.self_shell` `per_region`** (bool, default false; not written to the params JSON while false): regions are
  decided one by one, largest first (ties: smaller root face id). Each accepted region (the FYM-GM3 rule) is removed
  together with the facing gap faces ITS breadth-first growth reaches first and the small kept pieces its removal cuts
  off; its rim loops are closed by the FYM-GM3 bridge when they pair, otherwise every loop is capped by a fan around
  the loop's centroid (the last-resort fill form of the T210 seal); the closure is kept only when the component is
  closed and consistently oriented again and no new face crosses a face of the component (exact triangle-triangle
  test), else that region alone stays and the next one is tried. Report `detail` adds (only when non-zero / non-empty):
  `regions_bridged`, `regions_capped`, `cap_faces`, `regions_refused` {`bridge_<why>+cap_<why>` | `rim_not_simple_loops`
  | `rim_none` | `rim_too_many_loops`: count}; `counts` adds `regions_bridged`, `regions_capped`, `regions_refused` when
  `per_region` is on. With `per_region` false the module is byte-identical to FYM-GM3.
- **`skin.self_shell` `drop_debris_below`** (f64 in [0, 0.5], default 0 = off; not written while 0): after the step,
  every vertex-connected component whose area is below this share of the mesh's area is removed; the largest is never
  removed (ties: the first in face order). 1e-3 is `diagnose`'s debris class. Report: `debris_components_dropped`,
  `debris_faces_dropped` (detail, when non-zero), `counts.debris_components_dropped` when on.
- **`skin.outer`** (all callers): a pair that failed every attempt is not attempted again while the accumulated solid is
  unchanged (`union_retry` is a pure function of the two solids' positions, which a failed attempt restores); its
  `failed_pairs` / `failed_reasons` counts are replayed, so output and report are byte-identical.
- Tests: `crates/fymesher-core/tests/gm4_self_shell_regions.rs` (single rim loop capped region-wise and refused
  component-wise, bridge parity with the component path, one refusal does not block another component, crossing caps
  refused, debris drop + largest kept, default params JSON, determinism), `crates/fymesher-core/tests/gm4_recipe_closed.rs`
  (the consolidation recipe on an open near-fold rim + inverted component + non-manifold fin: open before, closed and
  one component after).

## FYM-GM4b additions (2026-12-18): the closing is undone where it hides a seen inside; debris only when buried; caps only when small

- **`clean.t210` `close_reject_crossings`** (bool, default false, omitted when off):
  `clean --params '{"close":"outer","close_reject_crossings":true}'` keeps a snapshot before erosion on open inputs.
  If forced sealing pierced a triangle and any surviving fill still crosses the surface after skinning, clean warns,
  restores that snapshot and sets `close.undone` in `--report`. The result can be open. The round history describes
  the attempt; final topology and input vertex share describe the restored skin. This skips the hidden-area check
  below. It does not change `close: force`. Inspect subsequent reductions: try `decimate --guard-folds` as plain
  decimation can expose more back faces on open surfaces.
- **`clean.t210` `close_max_hidden_gain`** (f64 in [0, 1], default 0 = off; not written to the params JSON while 0; only
  with `close: outer | force`): an acceptance test on the closed result in the spirit of `keep_closed`'s put-back. The
  hidden area (visibility score 0 over the default 64 directions, `visibility::face_visibility`: the measure T210's drop
  is built on) is measured before and after the closing; when the closing hid more than this share of the pre-close
  area (an open thin-walled shape whose inside is seen: a cap, a garment), the closing is undone and the pre-close
  surface (with its attribute and fill trackers) is kept, open as without `close`. Report `detail.close` adds
  `hidden_area_before`, `hidden_area_after`, `hidden_gain` (absent while off) and `undone: true` when undone. Costs two
  visibility runs (about 90 s each at 5 M faces).
- **`skin.self_shell` `drop_debris_below`** now removes a debris-sized component only when it is BURIED in the largest
  component: every sampled vertex (at most 8, an even stride over its vertices) has a generalized winding number above
  0.5 with respect to the largest component (Jacobson et al. 2013, summed over fixed chunks in parallel, so the value
  does not depend on the thread count). A small part that can be seen (an eye, a button) stays. Report:
  `debris_components_kept_visible` (detail when non-zero; `counts` when the key is on).
- **`skin.self_shell` `per_region`**: a closure (bridge strip or caps) is kept only when its area is at most
  `CLOSURE_MAX_AREA_SHARE` = 0.5 of the area the region's removal takes out; else that region stays and
  `regions_refused` counts `bridge_not_smaller` / `cap_not_smaller`. The acceptance test is `closure_check`
  (non-degenerate, closed + consistently oriented, no crossing).
- **Recipes** `recipes/gallery/generated_consolidate{,_decimate,_quad,_quad_noise}.json`: the clean step adds
  `close_max_hidden_gain: 0.1`. Default invocations are unchanged.
- **PARAMS_DOC**: `skin.self_shell`'s opt-in keys `per_region` / `drop_debris_below` are not listed (like every other
  opt-in key of `clean.t210` and `skin.outer`); `parse_params` accepts them.
- Tests: `crates/fymesher-cli/tests/gm4_recipe_closed_cli.rs` (the CLI path: the pre-GM4 recipe leaves the fixture open,
  the gallery recipe closes it), `crates/fymesher-core/tests/gm4_recipe_closed.rs` (the fixture as `io::load` hands it
  on: unreferenced vertices dropped and the rest renumbered in first-use order; the pre-GM4 recipe closes the same mesh
  in its own vertex order, so its result depends on the numbering), `gm4_self_shell_regions.rs`
  (`gm4b_small_visible_part_is_not_dropped_as_debris`, buried debris dropped), `self_shell.rs` unit tests (a bridge that
  closes every edge but mis-orients is refused; the closure area test).

## FYM-GM4c additions (2026-12-19): results independent of the vertex numbering; hidden debris; skin.outer's pair unions in parallel

- **`clean.t210` `order_free`** (bool, default false; not written while false): the result no longer depends on the
  VERTEX NUMBERING of the input (the same geometry numbered differently gave a different seal on GM4b's fixture: 7, 0 or
  8 open edges). Three places followed the ids: (1) the seal traced each boundary loop from its smallest vertex id (the
  fan / DP fill then had another apex) and merged the loops in id order: with the key each loop starts at its vertex with
  the smallest position (x, then y, then z, `total_cmp`) and the loops are filled in the order of those positions
  (`clean::canonical_loop_order`); (2) `fix_orientation` and (3) `fix_nonmanifold` visited the edges in vertex-key order
  and broke ties by face id: with the key they visit edges in the order of their endpoint positions and break ties by
  the faces' sorted corner positions (the DSU-root tie of the weak-patch order too). Face order still matters where it
  did (duplicates keep the first face). Off = the bytes as before.
- **`skin.self_shell` `drop_hidden_debris`** (f64 in [0, 1], default 0 = off; not written while 0; acts only with
  `drop_debris_below`): a debris-sized component that is NOT buried is dropped too when the share of its area on faces
  seen from at least one of the default 64 view directions is below the value (rays cast from its faces only, against
  the whole mesh: `visibility::faces_seen_counts`, the same counts `face_visibility` gives those faces). A crumb in a
  closed fold behind the body goes; a small part outside the body (about half its area seen) stays. Report:
  `debris_components_dropped_hidden` (detail when non-zero; `counts` when the key is on); they are also counted in
  `debris_components_dropped`.
- **`visibility::faces_seen_counts(mesh, params, faces)`** (Rust API): (seen outer, seen inner) view counts of the
  listed faces against the whole mesh; `face_visibility` now calls the same code for all faces (output unchanged).
- **`skin.outer` speed (all callers; output byte-identical, tested at 1 and 4 threads and against the sequential
  reference)**: `union_pair`'s edge-face tests run in parallel over fixed chunks of the first solid's faces and are
  replayed in the sequential order (same point ids, same verdicts); the touched faces are re-triangulated in parallel
  and merged in face order (the first failing face decides, as before); each patch's winding number is one task; the
  accumulated solid's box is computed once per state (it was recomputed for every pair: about 400 times on the 8 M
  synthetic) and big boxes are reduced in parallel (min / max are exact). `FYMESHER_SKIN_REFERENCE=1` (measurement aid)
  runs FYM-GM1's sequential edge-face loop instead: the oracle of the fast path.
- **Recipes** `recipes/gallery/generated_consolidate{,_decimate,_quad,_quad_noise}.json`: clean adds `order_free: true`,
  self_shell adds `drop_hidden_debris: 0.1`. Default invocations are unchanged.
- Tests: `gm4_recipe_closed.rs` `gm4c_consolidation_does_not_depend_on_the_vertex_numbering` (the gallery recipe on the
  fixture and two renumberings: the same faces; red without `order_free`), `gm4_self_shell_regions.rs`
  `gm4c_hidden_crumb_is_dropped_only_with_drop_hidden_debris` (a crumb in a narrow well: not buried, not seen).

## FYM-GM4d additions (2026-12-19): `skin.self_shell` `min_weight_fill`: a guarded non-fan closure for refused regions

- **`skin.self_shell` `min_weight_fill`** (bool, default false; not written while false; acts only with `per_region`; no
  recipe sets it): a per_region unit's closure is tried as before (bridge of paired loops, else a centroid fan per loop).
  When BOTH are refused, every rim loop is filled by a minimum-weight triangulation without new vertices (Liepa 2003
  section 3: lexicographic (worst dihedral, area); the O(n^3) DP of Barequet and Sharir 1995; the same weight and
  recursion as the clean seal's `liepa_dp`), every face turned to the loop's Newell normal (cos > 0), each loop started
  at its vertex with the smallest position (the DP's tie-breaks do not follow the vertex numbering). On a planar simple
  loop every such triangulation lies inside the polygon (all faces positive, so each point is covered winding-number
  times). Loops longer than `self_shell::FILL_DP_MAX` = 160 are first split by chords (the clean seal's `fill_polygon`
  rule without its backtracking: of 64 evenly spaced vertices, the partner n/4..=n/2 steps on with the smallest 3D
  length per loop step; one chord per split) into DP pieces of at most 160, so the work is O(n) pieces of O(160^3): no
  unbounded cubic pass. The fill is kept only when: every loop has at most `FILL_LOOP_MAX` = 4096 vertices (else
  `fill_loop_too_long`); the kept surface is ONE edge-connected piece (`fill_pieces_apart`:
  loops on two pieces, e.g. a ring's inner loop around a cut-off top, are holes within holes and only a bridge joins
  them); the fan's checks pass (non-degenerate, closed and consistently oriented, no crossing of a face it shares no
  vertex with); no new face crosses a face it shares ONE vertex with (`fill_touching_cross`: segment of the far edge
  against the other face, both ways) or lies folded onto a face it shares an edge with (`fill_fold`); the closed
  component's signed volume is positive (`fill_volume_not_positive`); and the area guard of FYM-GM4b
  (`fill_not_smaller`). Each loop is first filled with every face turned to its Newell normal; when no such fill exists
  (a loop that wraps around) the DP runs without that constraint (the clean seal's `seal_free` last attempt) and the
  same checks decide. Refusals read `bridge_<why>+cap_<why>+fill_<why>`; with the key off they are as before. Report:
  `regions_filled`, `fill_faces`, `fill_refusals` (at most 32: reason, vertices and flatness |vector area| /
  (perimeter^2 / 4 pi) of each rim loop; detail when non-empty) and `counts.regions_filled` when the key is on.
- Carry of a fill face: the kept face across one of its rim edges (any position), else the kept face owning the rim edge
  that leaves one of its corners (every fill corner is a rim vertex); never the component's first face as a stand-in.
- The per_region closure decision is one function (`decide_closure`, since FYM-GM4f `decide_closure_in`); FYM-GM4b's surviving mutant M5 (no closure-area
  guard) is killed by a unit test whose closure passes every check and is refused by the area guard alone.
- Tests: `self_shell.rs` `gm4d_tests` (M5; the refusal sequence by loop class: convex planar and convex non-planar loops
  are fanned, a concave planar loop's fan crosses the notch walls and the fill closes it with the polygon's area, two
  nested coplanar loops are refused by fan and fill; loops on two pieces; adjacent crossings), `gm4_self_shell_regions.rs`
  `gm4d_*` (a hidden C-shaped slot: refused before, filled with the key; 1 vs 4 threads and a renumbered input; a
  shallow (seen) slot and a ring slot's nested loops are not filled; the well is still fanned, byte-identical).

## FYM-GM4f additions (2026-12-19): with `min_weight_fill`, every closure choice is guarded against all retained faces

Branch only, statically written (not built or run in its lane); opt-in; no recipe and no default changes. With
`skin.self_shell` `min_weight_fill: false` (the default, and `per_region` without the key) the closure checks, bytes and
refusal strings are FYM-GM4's, unchanged, including its known gaps listed below.

- **One guard for every choice** (`self_shell::guarded_check`): with `min_weight_fill: true` the bridge, the centroid fan
  and the min-weight fill of a per_region unit all must pass, in this order (the first failure is the reason in
  `bridge_<why>+cap_<why>+fill_<why>`): FYM-GM4's checks (`degenerate`, `not_closed`, `self_intersects`); every new
  face has an area (`zero_area`: |normal| > 1e-12 x longest edge^2; distinct indices are not enough); the link of every
  vertex of a new face is ONE cycle (`pinch`); the closed component is one edge-connected piece (`pieces_apart`: also
  for fans over separate pieces); no new face crosses or folds onto a face it shares a vertex or an edge with, the fan's
  own faces included (`touching_cross`, `fold`); the signed volume about the component's mean corner is positive and
  agrees with the volume about its bbox corner (`volume_not_positive`: not the origin-based sum); and no new face
  crosses or touches ANY other retained face of the mesh (`crosses_retained`): every other solid and every face an
  earlier unit added, not only the unit's own component. The fill keeps its FYM-GM4d checks first, then this guard.
  Refusals are atomic: positions, faces and carries are as before the unit.
- **Fill carry**: a fill face that shares one corner with its source takes the source's two other corners in cyclic
  order (three distinct corners, independent of where its corner list starts; FYM-GM4d gave both the same corner: a
  zero-area UV triangle); a source added by an earlier unit has its carry rows re-ordered to the new face's corners.
  Bridge and fan carries are unchanged (they still return an added source's rows as they are: a known gap).
- Limits (stated, not solved): the predicates are floating point (Moller tri-tri; plane signs and interpolation in
  the touching test; the fold test is a 1e-9 tolerance on anti-parallel normals), not exact; nesting of one solid inside
  another is not decided (only crossings are); a component that already touches itself at a vertex is refused, never
  repaired; the guard does not make a hidden region's choice of faces safe (visibility, growth and islands are as in
  FYM-GM4 / GM4b); seam continuity across several UV charts or materials around one fill is not checked. The FYM-GM4 /
  GM4d sentences above that say "exact triangle-triangle test" or that a planar fill "lies inside the polygon" describe
  floating-point tests and hold up to their rounding.
- Cost: the other retained faces are gathered once per unit and only those within the new faces' bbox are put in a
  BVH: O(faces) per unit, single-threaded (the reference; RULES 3a).
- Tests (written unrun in this lane; built and run green by FYM-GM4run below): `self_shell.rs` `gm4f_tests` (M12 at the caller; GPT-GM4v's fan counterexample E =
  (4,2,1): accepted by default, refused guarded; fans over two pieces; inside-out fan and bridge; zero-area face; pinched
  vertex; a fill through another solid refused atomically and the same positions filled after; carry corners; stable
  volume), `gm4_self_shell_regions.rs` `gm4f_*` (a tetrahedron straddling the C slot's mouth: refused
  `fill_crosses_retained`, nothing changes; beside the block: filled; untouched faces keep identity carries).

## FYM-GM4g additions (2026-12-19): the guard fails closed on ambiguous contacts

Branch only, statically written (not built or run in its lane); changes only the `min_weight_fill: true` guard. The
default path (`min_weight_fill: false`) and the global triangle-triangle test (`diagnose::tritri::tri_tri`, used by
diagnose, clean, fill and the default closure checks) are unchanged.

- **Pair semantics** (`self_shell::may_meet`): two faces that share no vertex are taken as apart only when
  `tris_certainly_apart` PROVES it: a separating-axis test (two normals, nine edge-edge cross products, the in-plane edge
  normals of both faces) on corners relative to the first face's first corner, where an axis separates only when its
  gap exceeds a forward rounding bound of its own computation (16 x f64::EPSILON x |axis|_1 x the largest relative
  coordinate). Anything else (crossing, exact touch, a gap rounding cannot prove, zero-area faces, non-finite corners)
  counts as meeting. `may_meet` is that OR the Moller test, so every pair the GM4f guard refused stays refused (e.g.
  parallel faces 5e-13 apart: provably apart, still refused by Moller's snap).
- **Where**: `crosses_retained` (new faces vs other retained faces; a shared index still counts as a crossing) and a
  new last step `contact_unsure` (`self_contact_unsure`: new faces vs the component's kept and new faces they share no
  vertex with, which FYM-GM4's strip test judged by Moller alone). Refusal reason order is unchanged before it.
- Fixed by this (GPT-GM4fr P1): a tetrahedron tip 5e-13 above a lid whose edges cross the lid at x of about 1e-12
  (Moller snapped the tip onto the plane, outside the face, and missed it), at the origin and translated; a zero-area
  retained face (three collinear corners) through a lid (Moller skips zero normals).
- Not changed (still limits): the shared-vertex / shared-edge tests of `adjacent_crossing` (`touching_cross` plane
  signs, the 1e-9 `fold`); remote pinches on one edge-connected sheet; nesting / newly enclosed solids; carry seams; the
  visible-loss policy (GPT-GM4fr P2 and findings 3-4).
- Cost: the certified test is up to 23 axes per bbox-overlapping pair, single-threaded (the reference; RULES 3a).
- Tests (written unrun in this lane; built and run green by FYM-GM4run below): `self_shell.rs` `gm4g_tests`: P1 at the caller (origin and translated by (16, -32, 7)),
  with an independent edge-plane oracle and the Moller count pinned at 0; exact vertex / edge / face touches refused,
  the same lifted 1e-9 and 1e-3 accepted as if alone; zero-area retained face through the lid refused (and seen as a
  kept face), above the lid accepted; predicate semantics incl. translation.

## FYM-GM4h additions (2026-12-19): the shared-vertex contact test uses exact orientation signs (a conservative union)

Branch only, statically written (not built or run in its lane); changes only the `min_weight_fill: true` guard
(`adjacent_crossing`, reached from `guarded_check` and `fill_loops`). The default path and the global
`diagnose::tritri::tri_tri` are unchanged; the non-adjacent pair test of FYM-GM4g (`may_meet`) is unchanged.

- **Pair semantics** (`self_shell::seg_meets_tri`): for faces (s, a, b) and (s, c, d) sharing one vertex, segment a-b
  against the closed face (s, c, d) and the reverse are now judged by `seg_meets_tri_exact`: signs of Shewchuk's
  adaptive `orient3d` / `orient2d` (exact barring overflow / underflow inside the predicates; see FYM-GM4run below) (crate `robust`, already used by `skin.outer`), with no reconstructed plane hit;
  coplanar pairs in a projection where the face keeps a nonzero exact area. Zero-area faces and non-finite corners
  count as meeting. The result is that OR the previous floating-point test, so no pair the GM4f/GM4g guard refused is
  accepted now (the float test's near-miss refusals, e.g. a 7e-18 miss, stay).
- Fixed by this (review GPT-GM4gr P1): a kept edge D-E crossing the fill ABC about 2^-57 inside its edge AB (exactly
  y = (k - 35) / (2^57 + 20) at k = 36; 2^-57 is the numerator's scale only) (the float test
  reconstructed the hit at y = -2.2e-16 and accepted the fill); its exact touch on AB is refused too.
- Not changed (still limits): the shared-edge `fold` test (unit normals within 1e-9 of anti-parallel; a face whose
  normal underflows, e.g. an apex 1e-170 off the shared edge, is not seen folded); remote pinches, containment, carry
  seams, visible loss (as FYM-GM4g).
- Tests (written unrun in this lane; built and run green by FYM-GM4run below): `self_shell.rs` `gm4h_tests`: the pair
  at k = 36 / 35 / 34 (only k = 36 also reversed and scaled by 2^-20 and 2^30), vertex-only and shared-edge controls, degenerate and non-finite input; the caller (`guarded_check`,
  `fill_loops`, `decide_closure` with and without the key): refused with `pos` rolled back, a safe disk keeps its fan
  and fill.

## FYM-GM4run additions (2026-12-19): GM4f/g/h compiled and run; the shared-vertex test adds exact integer signs in the underflow range

Branch only. Changes only the `min_weight_fill: true` guard's `self_shell::seg_meets_tri`; the default path, the global
`diagnose::tritri::tri_tri`, `may_meet` and the `fold` test are unchanged.

- The GM4f / GM4g / GM4h tests above were built and run here for the first time (they were written unrun): all pass
  (`--lib gm4`, `--test gm4_self_shell_regions`).
- Underflow (lane FYM-GM4proof): robust's `orient3d` / `orient2d` signs are exact only when no intermediate term
  underflows. With a subnormal kept corner P (about 3e-313) robust returns -1e-323 for the exact +2^-1076.7, and the
  GM4h pair test missed a real crossing of the closed new face (pair level; the disk tested at caller level was refused
  by another pair anyway). `seg_meets_tri` now also ORs `seg_meets_tri_int`: the same construction with exact signs on
  big integers (each f64 as x * 2^1074), evaluated only when a coordinate is off the 2^-340 grid (`on_exact_grid`:
  zero, |x| >= 2^-288, or a multiple of 2^-340). What this guarantees, and no more: off the grid the integer half's
  signs are exact; on the grid robust's adaptive signs are exact only while nothing OVERFLOWS (the grid test has no
  upper bound: coordinates scaled by 2^400 pass it, but their cubic orientation terms overflow f64; no specific
  unsafe pair of that kind is claimed or tested). Coordinates with |x| >= 2^-288 never take the slow path. The result
  is a conservative union (exact signs OR robust OR the legacy float test), not an exact classification: no pair
  refused before is accepted now, and false refusals remain (the conservative 1e-170 refusal, R1, stays).
- Tests: `gm4run_tests` (R1 conservative refusal and its 2^50-scaled acceptance, the R2 crossing and its 2^10 copy,
  the R2 disk at caller level with rollback, integer-vs-robust sign agreement on 8000 ordinary cases including exact
  zeros, contacts at a 2^-1000 scale).

## FYM-FIX294 additions (2026-12-26): `clean.t210` `seal_zip`, a minimum-area fill for slit loops the strip seal cannot close

- **`clean.t210` `seal_zip`** (bool, default false; not written to the params JSON while false, so default output bytes
  do not change): one more seal attempt, after every other one was refused, for a loop of more than `seal_max_edges`
  and at most `bounds::MAX_SEAL_ZIP` = 2000 edges: the minimum-area triangulation of the whole loop (Barequet and Sharir
  1995; serial dynamic program, no repeated vertex or existing edge as a diagonal). It closes a long narrow slit folded
  round a surface, where the chord-split Liepa strip fills are all pierced. The see-through test and the pierce test
  apply (`seal_pierce_max_share`); the mean-cosine fairness test and the fill's self-intersection test do not.
- **Cost:** O(n^3) time and O(n^2) memory (about 52 MB of tables per loop at n = 2000; loops are filled in parallel).
  The dynamic program takes 6 to 9 s on one core for a 2000-edge loop (machine load 15 to 30) and about 2.5 s on the
  hat's 830-edge loop. A loop that stays refused pays it again in every pass and closing round.
- **What it costs in quality** (the generated baseball hat): hidden share 0.022 -> 0.039, self-intersecting pairs
  4 -> 21 (7 -> 37 faces); no check gates self-intersections.
- **Recipes** `recipes/gallery/generated_consolidate{,_decimate,_quad,_quad_noise}.json` set `seal_zip: true`.
- Tests: `crates/fymesher-core/tests/fix294_seal_zip.rs` (a 302-edge folded slit: open without the switch, closed with
  it; default params).

## FYM-FIX347 additions (2026-12-29): `fymesher bake` reports missed rays apart from the fallback; `--double-sided`

- **`bake_report.json`, per map.** `ray_miss_pct` is the share of UV texels that no cage ray reached (the meaning of
  `scripts/bake/bake.py`), whether or not something filled them; it used to count a filled texel as hit, so it was 0 on
  a broken bake. A **cage ray** is the inward ray from the cage. The new `fallback_pct` (and `fallback_texels`) is the
  part of those texels that the fallback filled (outward ray, then closest point; `--no-closest-fallback` gives 0).
  `coverage_pct`, `hit_share`, `hit_texels` and `missed_texels` follow the same rule: `coverage_pct` = 100 -
  `ray_miss_pct`, `missed_texels` = `uv_texels` - `hit_texels`. A texel counts as hit when at least one of its
  subsamples was reached by a cage ray. `--udim` sums the counts over the tiles. PNG bytes do not change. The
  `bake.maps` step report and its `hit_share` quality follow too; its `detail` carries `maps.<map>.ray_miss_pct`,
  `maps.<map>.fallback_pct` and `material.double_sided`.
- **`--double-sided auto|on|off`** (default `auto`; `BakeParams::double_sided`, also in `bake.maps` `bake` options) sets
  `doubleSided` of the `low_baked.glb` material. `auto`: single-sided only when every material the high mesh's faces
  use is single-sided (a glTF material without `doubleSided: true`); a face without a material, an OBJ or a PLY high
  counts as double-sided. `on` writes the file as before. `bake_report.json` `material` gains `double_sided` and
  `double_sided_mode`.

## FYM-LOD351 additions (2026-12-29): `make_lods.py --reduce-first`, and truthful `clean` progress

- **`scripts/lod/make_lods.py --reduce-first N|off`** (default `off`; N = 8..100000000). The input is decimated once
  (`fymesher decimate IN --target-faces N --prepass auto`, `work/reduced.glb`), every geometry step reads that mesh, and
  every bake reads the ORIGINAL. LOD0 and the budgets (`--faces` / `--lods`) still refer to the original. The reduced
  mesh has no textures, so only the bake routes apply: `--route auto` becomes `bake` (`route_mode` says so), `keep-uv`
  and `best` are refused, and there is no keep-UV fallback. Also refused (exit 2, nothing written): no UVs or no
  base-colour texture, N at or below the largest LOD budget. A failed decimation is exit 1. N at or above the input's
  face count changes nothing. `lods.json` gains `reduce_first` {requested, faces, file, command, seconds} only when the
  input was reduced. Without the option the LOD files are the same bytes as before; above 4,000,000 input faces one
  line on stderr names the option only for bakeable inputs with budgets below 1 M (not on `keep-uv` / `best`).
  Aggressive preparation has its own progress stage, separate from reduction.
- **`make_lods.py --source generated --solid`** (off by default): for a hollow model of a solid object, replace
  cleaning and the aggressive geometry attempts with `voxel --solid --faces N` on the input or reduced copy per LOD.
  The original still supplies the bake. Requires aggressive routing, inner parts `drop`, no `--functions`. Can fill
  real openings (e.g. a bowl). `aggressive.solid_input` replaces the skin records; geometry pick `voxel_solid`.
- **Surface advisory:** a written LOD gets `surface_warning` and one stderr warning if measured low-to-original
  p99 exceeds 3% of the diagnosed diagonal (aggressive) or base-colour ray misses exceed 20% (either bake route).
  No new measurements or exit codes. A filled opening can also trigger this; inspect the result.
- **`clean` progress.** A stage is named when it STARTS: `clean.scene` (BVH build), `clean.visibility_k1`,
  `clean.visibility_k2`, `clean.strip`, `clean.repair_k3`, `clean.repair_partner`, `clean.repair_patches` (the repair
  stages only when on), `clean.manifold_fix`, `clean.seal`, `clean.sanitize`. `fraction` is the running stage's, or
  `null`. How long clean will take is not known in advance (passes, seal, closing rounds), so while it runs `overall`
  stays at the start of the plan's `clean` stage, `eta_s` is `null` and `detail.eta_unknown` is `true`;
  `scripts/progress/reader.py` (`ProgressState`, `Forwarder`) then shows no ETA of its own. Mesh and report bytes do
  not change.

## Frond cards (opt-in, Python + NumPy + SciPy)

    python scripts/lod/frond_cards.py --in palm.glb --material Leaflets --faces 1000,500 --out palm-cards --fymesher fymesher

Use a new directory. Instead of the exact material name, `--uv 0.3,0,0.5,1` selects complete
leaflet islands within a UV0 rectangle (choose it for your atlas; do not include the ribs).
Inputs are static Y-up GLBs with one untransformed mesh node, indexed triangles, float UV0,
embedded non-interlaced RGB(A)8 PNG base colour or constant factors, and no tiling on the fronds.
Use a full-detail source. Each rib must be an open tube with matching end rings, either connected
or made of pieces meeting at ring centres. The tool looks for at least six separate small leaflets
along a rib, spreading to both sides. Joined foliage, vertical ribs and detached leaflets are not
supported. A bad selection, no recognisable fronds or an unreachable target exits 2. Detection is
geometric, not botanical: check the selection and inspect the crown, especially near crossing ribs.

`LOD1.glb`, `LOD2.glb`, ... follow decreasing triangle ceilings, not exact counts. Two crossed,
three-segment strips per frond share bent normals and one double-sided MASK atlas. This gives level
fronds thickness but can make overhead views denser. Tight budgets retain a prefix ordered by source
triangle count (source face IDs in the card primitive's `extras.fronds`). Remaining support keeps its
materials and goes through `run builtin:decimate --attributes` if necessary. Standard output is JSON
with the atlas dimensions, PNG bytes versus all input image bytes, and per-level counts.

The GLBs embed the base atlas with linear, non-mipmapped sampling. For engines importing custom
mips, use the shared `mip1.png` through 1×1 **instead of automatic mip generation**. PNG in core
glTF cannot carry a mip chain. Each level keeps the atlas-wide fraction passing cutoff 0.5 to the
nearest texel, not necessarily every individual leaflet. Colour is dilated inside each tile.
