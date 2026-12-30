# ROUTER v02.1: modules, router, regions, stitch, templates, voxel fallback, benchmark, lanes (FYM-L0 + FYM-L0b, design only)

> **Superseded by [ROUTER_v03.md](ROUTER_v03.md)** (D1, 2026-12-10). Kept as history; do not build from this file.
>
> The counts in the `Status:` line below (21 wrapped stage modules, 4 writers, 21 builtin recipes) are the dated
> status as of FYM-I8 / LOD1v and are kept as history. Live counts: `fymesher modules --json` / `docs/map/map_data.json`
> (2026-12-19: 26 modules = 17 Transform + 5 Metric + 4 Analysis, 5 writers, 3 loaders; 21 builtin recipes);
> see `ROUTER_v03.md` section 7.

Status: DESIGN + PARTIAL IMPLEMENTATION (L1b-3 + L1b-4 + L5a + D2 + D1 + B1 + M2 + QF2 + QF3/QF4 + X2 + A1..A9v + E1/E1v + W1/W1v + RT1..RT6 + B2..B4v + LOD1/LOD1v: 21 wrapped stage modules incl. `remesh.tri`, `field.cross`, `quad.route_a` (+ opt-in `integer_solver: "flow"` with QF4 connected-component guard), `decimate.qem` (+ `--controls`, opt-in `stall_guard`), `decimate.qem_vis` (+ opt-in `stall_guard`), `cull.hidden_components`, `cull.crumbs`, `decimate.qem_multipart`, `topo.drop_hidden` and `voxel.remesh`, 4 writers incl. `glb.visibility` and `quad.lod_dir` [plus opt-in `crates/fymesher-quadriflow` behind `--features quadriflow` adding `quad.quadriflow` + `quad.quadriflow_dir` running an out-of-tree upstream QuadriFlow executable, nothing vendored per `FYM-OQ-13`], shared `fymesher_core::bounds`, opt-in `fymesher_core::attrs` (`run --attributes` steps 1–3e + A4/A6v fixes + E1v `stall_guard` + W1v PBR/UV0..3 passthrough: load/write + `clean.t210`/weld + `decimate.qem` carrying `TEXCOORD_0..3` & verbatim glTF/OBJ materials/textures/images incl. default `stall_guard`, opt-in `seam_mode: "slide"`, opt-in `normal_creases: "cost"`, default `normal_fix: "repair"` + `normals: "carry"`, opt-in `normals: "rederive"`, opt-in Hoppe 1999 `normal_weight` [default `0` pending `FYM-OQ-20`], and single `attrs/obj.rs` parser), 21 builtin recipes incl. `builtin:decimate-vis`, `builtin:remesh-budget` and `builtin:game-multipart`, the Rust linear recipe executor `router::{recipe,bind,live,exec}` + CLI `fymesher modules`/`recipes`/`run`, the Python explicit-tree router + measured arbiter `scripts/router/` + `recipes/tree/router_v1.json`, the scripted Blender PBR bake `scripts/bake/`, and the game-ready LOD chain driver `scripts/lod/make_lods.py`; `close.handles` skipped as non-standalone, route B parked; Rust conditional `when`/`choose`/per-region `regions` routing in L9, attribute carry-through beyond `clean.t210` + `decimate.qem`, and Rust structure/templates in L6-L8 are NOT built yet). Of the lane table (6.1) built: L0 (this design), L1a (golden test), L1b-1 (framework types), L1b-2 (core drivers `drivers::*`, `io::load_checked`, `Asset::load`), L1b-3 (first 12 stage modules + linear executor), L1b-4 (`remesh.tri` / `field.cross` / `quad.route_a` wrappers + `glb.visibility` / `quad.lod_dir` writers), L2a + L2c + M2 (`fymesher bench-score` incl. native guard fields `hidden_area_share`, `boundary_edges`, `sliver_area_share`, `sliver_tri_share`, `area_out`, `area_ratio`, `back_facing_vis_share`, `component_coverage`; known limits in `docs/API.md`), L2b (benchmark harness `scripts/bench/{run.py,score.py,baselines/}`, baselines `qem` / `vclust` / `vc_ours` / `builtin:*` / `bl_*` and the shared fail-closed per-item §5.5 comparison with P1/M2 guards — real `design` / `generated-no-truth` rows still cannot win by default until the §5.4 deviation guard is computed; class-level rules 1-4 and 8 not built), L3 (generators), L4a (voxel ladder, as `fymesher voxel`), L5a (Rust part of L5: `DecimateParams::{face_weights, locked}`, `decimate.qem_vis`, `builtin:decimate-vis`, preliminary numbers measured; win-rule verdict pending the §5.4 guard and voxel QEF sharp switch) and the catalogue (L12a); everything else not started (status line refreshed in FYM-I8; the design text below is unchanged). Later addition (FYM-TQ5 / TQ5v): the topology-preference pair tool exists as a python spike (`scripts/spikes/toposcore/pairs/`, built, not yet labelled; `docs/research/TOPOLOGY_PREFERENCE_DESIGN_v01.md` §6). This is the historical v02.1 design; see `ROUTER_v03.md` for the current top-level router design. It replaces `ROUTER_v01.md` (kept as history) and folds
in the review REV-FYM-A1 (verdict PASS, conditional on MUST M1-M7, B1-B5 and SHOULD S1-S8). Base: `main` 6bccf44.
`crates/` is byte-identical between 4862e58 (the commit v01 and the review cite) and 6bccf44 (`git diff --stat`
touches only README, docs, mcp, blender_addon, tests, conftest), so every `file:line` below was re-read at 6bccf44.
Paper statements I did not re-read here are marked **FROM MEMORY** (FYM-R1 verifies them).

**v02.1 (FYM-L0b)** = v02 + the reviewed patch list of REV-FYM-L0 (signature fixes SF1-SF8, text patches P1-P30, lane
corrections LC1-LC14) + the owner decisions since v02 (section D). The `crates/` cites were re-checked on main
d231c8c (crates identical to 6bccf44). Changelog: the last section.

Path legend: `main.rs` = `crates/fymesher-cli/src/main.rs`; `bench.rs` = `crates/fymesher-cli/src/bench.rs`;
`py/lib.rs` = `crates/fymesher-py/src/lib.rs`; `tools.py` = `mcp/fymesher_mcp/tools.py`; every other `*.rs` is under
`crates/fymesher-core/src/`.

Owner definition (project goals, 2026-12-06): fymesher is a **router of algorithms** for mesh geometry and
model-optimised approximation, mainly for games. Collect what works, implement each as a separate module, add
neighbouring ideas, order modules into pipelines. Solve what can be solved (explained regions keep known-good
topology), voxel-remesh the rest. Addendum 2: a module is judged only on its own problem class and must abstain
elsewhere; only the whole router is judged on the mixed set. Addendum 3: generated meshes invent topology and get
relations slightly wrong: the structure path recovers the intended shape, scored against a clean design, and never
uses input connectivity as design intent.

Contents: D decisions; 0 what exists; 1 module interface (1.2 = the FINAL signatures for L1b-1; 1.7 = the 11 future
modules walked through them); 2 router, regions, budget, stitch; 3 templates; 4 voxel fallback; 5 benchmark and win
rule; 6 lanes (who touches which file); 7 catalogue (landed in L12a) + router additions; 8 risks. Appendix A: decisions with the
rejected alternative. Appendix B: review items not adopted. Last: changelog v02 -> v02.1.

---

## D. Decisions recorded (by the orchestrator on the review's owner questions; reversible)

| # | question | decision | consequence in this design |
|---|---|---|---|
| Q2 | legacy subcommands: recipe wrappers or core functions? | **DECIDED: they STAY on core functions.** The router is a parallel path, proven equal by goldens: `fymesher run builtin:X` produces the same output hashes as legacy `fymesher X` | L1b-2 moves CLI-side logic into core functions; both the CLI subcommand and the module wrapper call that one function (1.8). No stdout or RSS drift risk on the CLI everyone uses |
| Q3 | first quality lane? | **DECIDED: the voxel ladder + visibility weights (L4a -> L5)** run in parallel with the framework (L1b-*); the structure/template chain (L6 -> L7 -> L8 -> L9 -> L10 -> L11) follows | lane table 6.1: L4a and L2a/L2b/L3 start next to L1b-1; the first claimable number is `vc_ours+vis` vs `vc_ours` / `qem` |
| Q1 | game-derived local generated meshes for DEGRADER CALIBRATION (read-only; v02 said "nothing copied", the owner's decision allows copies in the private dir)? | **DECIDED by the owner (project goals 2026-12-06): game generated meshes and crafted outputs may be used for the benchmark and for degrader calibration, read-only, copies only under ~/.cache/fymesher-bench/private, no game file names in tracked docs.** | L14 is designed to calibrate on ANY generated meshes found in the private bench dir (`$FYMESHER_BENCH_DIR/private/`, listed in the untracked `models.local.json` with provenance `generated`); game-derived copies are included (5.6) |
| Q4 | which truth classes does the benchmark use? (owner, since v02) | **DECIDED:** the professional reference class comes from Unreal marketplace packs and raw + LOD scan pairs (private, untracked, under `~/.cache/fymesher-bench/private`). game outputs (generated meshes and optimised outputs, read-only copies) are a SECONDARY "crafted" class | 5.2 rows for UE packs, raw + pro-LOD pairs and `crafted-game-output`; the pro-LOD arm stays info-only until >= 40 pairs |
| Q5 | publish? (owner, since v02) | **DECIDED: the project is local-only.** Publish-related items (licence choice, public README claims, release) are notes, not lanes | nothing in 6.1 depends on publishing |

---

## 0. What exists today (the parts the design builds on)

| piece | where | shape today |
|---|---|---|
| mesh type | `mesh.rs:7-10` | `TriMesh { positions: Vec<V3>, triangles: Vec<[u32;3]> }`, f64 positions |
| poly mesh (quads) | `quad/poly.rs:9-12` | `PolyMesh { positions, faces: Vec<Vec<u32>> }` |
| error type | `lib.rs:34-53` | `Error { Io, Obj, Gltf, Json, Format, Topology, Invalid }`; only `matches!` uses in tests (`tests/io_roundtrip.rs:165-167`, `tests/visibility.rs:529,553`), so adding variants breaks nothing |
| load (THREE semantics) | core `io::load` (`io.rs:8`) only dispatches by extension. The CLI's `load_raw` (`main.rs:366-389`) adds the validation core lacks: extension allow-list, no faces, NaN/inf, out-of-range indices, zero total area. `load` (`main.rs:415-423`) = `load_raw` + `weld(tol)` (tol <= 0 means exact duplicates). `features` / `field` with `--weld < 0` take the raw mesh (`main.rs:436`, `462`). Visibility uses a third path: `load_raw` then `vis::weld_keep_faces` (`visibility.rs:507`, called `main.rs:934`), which keeps face count and order | |
| writers | `io::save_obj` `io.rs:101`, `save_glb` `io.rs:116`, `save` by extension `io.rs:180`; `save_visibility_glb` (COLOR_0 + `_VISIBILITY`) `visibility.rs:538`; the quad file layout is written by the CLI in `run_quad` (`main.rs:1049-1158`) | **io drops UVs, normals, materials** (`io.rs:1-2`) |
| clean (T210) | `clean.rs:1892` `clean(&TriMesh, &CleanParams, log) -> (TriMesh, CleanReport)` (infallible) | CLI feeds it the UNWELDED mesh (`main.rs:734`) |
| features | dihedral `features.rs:89`, voting `features.rs:522` (`VotingParams` `features.rs:340-367`, serde) -> `FeatureSet { edges: HashSet<(u32,u32)>, kinds }` (`features.rs:21-25`) | |
| decimate | `decimate.rs:149` `decimate(&TriMesh, &DecimateParams) -> (TriMesh, DecimateStats)`; `DecimateParams` `decimate.rs:22-45` (`Clone, Debug` only; holds `HashSet` crease edges `:35` and a `Vec<bool>` zone `:45`); working copy `decimate.rs:535` | the CLI runs `split_pinch_vertices` (`mesh.rs:274`) before it (`main.rs:537`) and passes only crease deg/weight (`main.rs:547`) |
| isotropic remesh | `remesh/isotropic.rs:505`; own feature detection (`remesh/isotropic.rs:36-41`) | budget logic in the CLI: pinch split `main.rs:603`, pre-decimate `(40*t).max(60_000)` `main.rs:621`, edge from budget `main.rs:633` (`remesh/mod.rs:5`: `sqrt(4 A / (sqrt3 n))`), budget loop `main.rs:644`, `distance_to_input` against the pinch-split input `main.rs:662` |
| close handles (S1c) | `close.rs:311`, method `close.rs:1-17`, `impl Grid` `close.rs:118` | the only voxel code in the repo |
| quads route A | **Permissive default: our Instant-Meshes-style port.** **CLI entry = `quad::guided::quad_remesh_guided` (`main.rs:1105`, `1110` -> `quad/guided.rs:2121`)**. It branches: no symmetry plane -> `quad_remesh_work` (`quad/mod.rs:614`); `symmetry_mode == "half"` -> `quad_remesh_half` (`guided.rs:2126-2127`, fn at `guided.rs:2638`); else the symmetric-guides path (`guided.rs:2129-`). `quad_remesh_prepared` (`quad/mod.rs:627`) is an inner stage only | backend seam `QuadBackend` `quad/mod.rs:187`; `make_work` `quad/mod.rs:538` |
| quads route B (GPL-3; PARKED, W2) | `crates/fymesher-quadwild/src/lib.rs:316` implements `QuadBackend`; CLI `remesh_lods_raw` `main.rs:1087` behind cargo feature `route-b` | |
| cross-field | `field.rs:1051` | |
| visibility | `face_visibility` `visibility.rs:259`; `view_directions` `visibility.rs:174` (sphere sets are antipodal pairs: `dirs` must be even, `k = dirs / 2`); `HIDDEN_THRESHOLDS = [0, 0.05, 0.25]` `visibility.rs:361`; `hidden_share` `visibility.rs:429`; `WORK_BYTES_PER_FACE` `visibility.rs:135`; `fnv1a64` `visibility.rs:615` | |
| BVH | `Bvh` `bvh.rs:70-72` (`Clone, Debug`, no serde); `Hit` `bvh.rs:87`; `closest` `bvh.rs:261`; `from_segments` `bvh.rs:129`; `first_hit` `bvh.rs:565` | |
| edge table | `EdgeTable` `edges.rs:21-22` (`Clone, Debug, Default`, no serde); `face_components` `edges.rs:239` | |
| topology report | `TopologyReport` `halfedge.rs:125-141` (boundary / non-manifold / inconsistent edges, degenerate faces, components, euler): **no pinch-vertex count**; `topology_report` `halfedge.rs:144` | |
| metrics | `quality` `metrics.rs:25`, `dense_distance` `metrics.rs:153`; `metrics.rs:141` sorts with `partial_cmp().unwrap()` (panics on NaN) | no normal deviation, silhouette, visibility weighting |
| surface sampler | `quad::refit::sample_surface(m, n, seed) -> Vec<(V3, V3)>` = (position, face normal) `quad/refit.rs:72`; route A calls it (`quad/mod.rs:575, 580, 846`) | **no face id**; changing it risks quad bytes |
| guides | `guides.rs:10-29`, loops `guides.rs:66-88` | |
| determinism harness | `tests/determinism.rs:141-158` (4 fixtures; `check` = 2 runs x {1, 4} threads equal) | |
| peak RSS reader | `peak_rss_mb` `main.rs:1160`; panic hook `main.rs:1170` | |
| Python binding | `py/lib.rs` calls core functions directly (`remesh_isotropic` :59/73, `topology_report` :81, `feature_edges` :90, `feature_edges_voting` :124/135, `cross_field` :151/166, `quality` :176, `face_visibility` :191/209) | |
| MCP server | `tools.py` shells out to the CLI binary (`subprocess`, `tools.py:15`; binary lookup `FYMESHER_BIN` then `target/release` `tools.py:23`) | it depends on the LEGACY CLI subcommands, not on core |
| M6 bench | `bench.rs` (fixed arm list `bench.rs:16`) | |
| perf CSV renderer | `scripts/docs/refresh_facts.py:351` (`_read_perf`), `:398-403` (x0/xn peak rows required) | a quality CSV under `docs/perf/` breaks `--check` |
| structure spike | experiment `S1b`, `docs/research/STRUCTURE_SPIKE_v02.md` | GO for `fymesher structure --json` |
| bench model set | experiment `B0` (tip fb03cc3, not merged): `scripts/bench/models.json` (120 public models, 11 classes), private `models.local.json` (untracked) | classes in 5.2 |

Two facts that shape everything below:
1. Each CLI subcommand is its own pipeline and part of it lives IN THE CLI (validation, weld variants, budget loops,
   quad file layout). Q2 moves that into core functions; it does NOT convert the subcommands into recipes.
2. Many "one stage" commands run several stages inside (route A makes its own working copy and features;
   `remesh_isotropic` detects its own features; `clean` has its own exact visibility). Migration wraps them whole.

### 0.1 What each wrapper must carry to be byte-identical (from the review's fact check; all `main.rs`)

| stage | logic outside the core function today | lands in (L1b-2) |
|---|---|---|
| load | `load_raw` validation 366-389; weld variants: exact (415-423), tol, raw (`weld < 0` for features/field, 436, 462), `weld_keep_faces` (visibility, 934) | `io::load_checked` + `Weld` (1.2) |
| clean | unwelded input (734); `--report` file; log closure to stderr | `clean::clean` unchanged; CLI keeps the file/log |
| decimate | exact weld + `split_pinch_vertices` BEFORE (537); only crease deg/weight passed (547); `--work` JSON branch with `wp.target_faces` override (539-545) | `decimate::decimate_cli_equivalent` (name final in L1b-2) |
| remesh tri | 584-663: `nm_in` refusal, pinch split, second topology check reusing `rep0` when split == 0, pre-decimate rule, edge from the area of the PRE-DECIMATED mesh (633), budget loop with ratio band 0.9-1.1, `distance_to_input` vs the pinch-split input, stdout refine note | `remesh::remesh_budgeted` |
| remesh quad | output-extension refusal, ignored-flag warnings (561-573), dispatch to `run_quad` with route-specific guides | stays CLI (flag handling) + `quad::driver` |
| quad | `run_quad` 1049-1158: `out_is_not_a_dir`, `select_backend`, `qp.mode`, guides load (route A only), `load(., 0.0)` high + optional `--work` raw, route-B `raw/` subtree + `route_b_report.json`, `work_v01.glb`, `lod<k>_v01.glb` + `lod<k>_quads_v01.obj`, guide `check_lod` (`guided.rs:1893`) with the symmetry-gate override, seams JSON, `quad_report.json` | `quad::driver::run_route_a`; route B stays a legacy CLI path (PARKED, W2: not moved); file layout = writer `quad.lod_dir` |
| features / field | raw path for `weld < 0`; `--dump` sorted edge list; field: pre-decimate, thin-band and parallel-NMS chain, 4 output files | `field::field_cli_chain` (name final in L1b-2) |
| visibility | flag validation before load, output collision checks (`same_path` 835, dev+inode in `run_visibility` 862), `drop(raw)` early (memory), scores JSON with the FNV of the INPUT FILE bytes, `_VISIBILITY` GLB | `visibility::run_checked` + writer `glb.visibility` |
| all | output format by extension (`check_output` 392: obj/glb only), stdout JSON shapes, error -> `{"error"}` + exit 2, panic hook (1170). Thread pool: none set up (ambient rayon pool, `RAYON_NUM_THREADS`) | CLI |

---

## 1. The module interface

### 1.1 Decisions

- **One `Module` trait** with a `kind` and default-`Unsupported` methods per kind (not seven traits): a new paper
  is still one file + one registry line.
- **Whole-asset and per-region entry points are different methods** (M1). Analyses, transforms and regularisers use
  `run`; solvers and fallbacks use `claim` + `estimate` + `run_region`, which return a `Patch` (surface + seam-vertex
  map), never mutate the asset; stitchers use `stitch`; metrics use `evaluate(reference, candidate, design)` (S2).
- **The router owns budgets** (M2): solvers and fallbacks report an error-vs-triangles curve (`estimate`), the
  router allocates by equal-error bisection (2.4.4).
- **Inputs are bound, never guessed** (M3): a module declares input slots; the recipe binds each slot to a step id
  (default: the latest earlier step that provided that kind). Only cheap BASE analyses (edge table, topology,
  components, BVH, base measures) are computed lazily; a slot whose producer step was skipped by `when` is a typed
  error naming that step.
- **Memory has a lifecycle** (M4): the surface is an `Arc`, shared with named reference surfaces only when a later
  step declares it needs them; cache entries are evicted after their last consumer (the executor computes this from
  the static recipe).
- **IO is not a module** (M5): `Asset::load(path, LoadOpts)` with the validation moved into core, plus a loader /
  writer registry by extension.
- **Params** are typed serde structs (`deny_unknown_fields`) reached through `serde_json::Value`; `parse_params`
  returns the typed value AND its canonical JSON (the cache key hashes the canonical JSON).
- **ModuleInfo carries determinism class, cost class, timeout** (M7); errors carry module, step and region context;
  every cache key includes the build id and, for external models, a weights hash.
- **Provenance** (scan / artist / generated / synthetic / unknown) decides which truth applies and which modules may
  use input connectivity (1.6).

### 1.2 FINAL Rust signatures (L1b-1 implements this section verbatim)

New files: `asset.rs`, `regions.rs`, `module.rs`, `registry.rs`, `modules/mod.rs` (empty list at L1b-1 except the
dummy test module), `build.rs` (crate root of fymesher-core, sets `FYMESHER_BUILD_ID`). `lib.rs` gets the `pub mod`
lines and the new `Error` variants. Everything below is the frozen interface; later lanes ADD modules, loaders and
writers, never change these types without a reviewed `ROUTER_v03`.

```rust
// ---------- lib.rs: Error additions (existing 7 variants unchanged) ----------
pub enum Error {
    // ... Io, Obj, Gltf, Json, Format, Topology, Invalid (lib.rs:37-50, unchanged) ...
    /// Context wrapper added by the executor around any module error (M7).
    #[error("{module}{}{}: {source}", step.as_ref().map(|s| format!(" (step {s})")).unwrap_or_default(),
            region.map(|r| format!(" (region {r})")).unwrap_or_default())]
    Module { module: String, step: Option<String>, region: Option<u32>, #[source] source: Box<Error> },
    /// Recipe validation or binding failure: unknown module / measure, unbound slot, slot whose producer was skipped.
    #[error("recipe: {0}")]
    Recipe(String),
    /// A method the module's kind does not implement (default bodies of the trait).
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// External process / model failure (exit code, stderr tail) (M7).
    #[error("external {tool}: {msg}")]
    External { tool: String, code: Option<i32>, msg: String },
    /// Cooperative deadline passed (in-process) or child killed (external) (M7).
    #[error("timeout after {seconds} s")]
    Timeout { seconds: u64 },
}
```

```rust
// ---------- asset.rs ----------
use std::{collections::BTreeMap, path::{Path, PathBuf}, sync::{Arc, OnceLock}};
use crate::{mesh::TriMesh, quad::poly::PolyMesh, regions::Regions, registry::Registry, Result};

/// Build identity: crate version + git sha (+ "-dirty"), from build.rs. Part of every on-disk cache key (S3, M7).
pub const BUILD_ID: &str = env!("FYMESHER_BUILD_ID");   // e.g. "0.0.1+6bccf44" or "0.0.1+unknown"

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct Hash64(pub u64);                               // FNV-1a 64 (visibility.rs:615 has the byte version)

/// The surface is shared, never copied on read (M4). Cloning a Surface clones an Arc.
#[derive(Clone, Debug)]
pub enum Surface { Tri(Arc<TriMesh>), Poly(Arc<PolyMesh>) }
impl Surface {
    pub fn tri(&self) -> Result<&TriMesh>;                 // Err(Invalid) on Poly
    pub fn n_faces(&self) -> usize;
    /// Canonical content hash: LE f64 positions + LE u32 indices, face order as stored. Word-wise FNV
    /// (~0.2 s at 31 M tris, estimate). Used for disk keys only; in-memory validity uses `surface_gen`.
    pub fn content_hash(&self) -> Hash64;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provenance { Scan, Artist, Generated, Synthetic, #[default] Unknown }

/// The four load semantics that exist today (0.1), as data (M5).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", tag = "mode", content = "tol")]
pub enum Weld {
    Raw,                   // load_checked only (features/field `--weld < 0`, clean's input)
    Exact,                 // + TriMesh::weld(0.0)          (CLI `load`, tol <= 0)
    Tol(f64),              // + TriMesh::weld(tol), tol > 0 (CLI `load`, tol > 0)
    KeepFaces(f64),        // + visibility::weld_keep_faces (face count and order kept)
}
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)] #[serde(deny_unknown_fields)]
pub struct LoadOpts { pub weld: Weld, #[serde(default)] pub provenance: Provenance }   // Serialize: hashed into the step-0 key (2.6)

/// Named reference surfaces (M4). "source" = as loaded (after the load weld); "cleaned" = the surface after the
/// step the recipe marks `"ref": "cleaned"`; recipes may add names (`[a-z_]+`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct RefName(pub String);

/// Where a cached analysis lives: on the current main surface, or on a named reference surface.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
pub enum Scope { Main, Ref(RefName) }

pub struct InputInfo { pub path: PathBuf, pub file_hash: Hash64, pub bytes: u64 }   // FNV of the input FILE bytes

pub struct Artefact { pub surface: Option<Surface>, pub files: Vec<PathBuf>, pub json: Option<serde_json::Value> }

pub struct Asset {
    surface: Surface,
    surface_gen: u64,                                     // +1 on every replace; in-memory validity (S3)
    surface_hash: OnceLock<Hash64>,                       // OnceLock: Asset is Sync (S3)
    refs: BTreeMap<RefName, (Surface, u64 /*gen it was pinned at*/)>,
    cache: crate::asset::Cache,                           // see below; BTreeMap-ordered, evictable
    regions: Option<Regions>,                             // ROUTER STATE (M1): one home; cleared by replace_surface
    artefacts: BTreeMap<String, Artefact>,                // "lod1", "work", "route_b_raw", "regions", ...
    pub provenance: Provenance,
    pub input: Option<InputInfo>,
    pub trace: Vec<StepRecord>,                           // feeds --explain and run.json
}

impl Asset {
    /// The ONLY constructor from a file (M5): loader by extension -> load_checked validation -> weld variant.
    pub fn load(path: &Path, opts: &LoadOpts, reg: &Registry) -> Result<Asset>;
    pub fn from_mesh(m: TriMesh, provenance: Provenance) -> Asset;
    pub fn surface(&self) -> &Surface;
    pub fn tri(&self) -> Result<&TriMesh>;
    pub fn surface_gen(&self) -> u64;
    pub fn surface_hash(&self) -> Hash64;                 // lazy
    /// Replace the main surface: drops every Scope::Main cache entry and `regions` (M1). Refs are untouched.
    pub fn replace_surface(&mut self, s: Surface);
    /// In-place edit of a Tri surface: Arc::make_mut (copies ONLY if a ref pins the same Arc; M4). Bumps the gen.
    pub fn tri_mut(&mut self) -> Result<&mut TriMesh>;
    /// Executor-only: pin the current main surface as a named ref (Arc clone, no copy) / release it.
    pub fn pin_ref(&mut self, name: RefName);
    pub fn drop_ref(&mut self, name: &RefName);
    pub fn reference(&self, name: &RefName) -> Result<&Surface>;   // Err(Recipe) if not pinned
    pub fn regions(&self) -> Option<&Regions>;
    /// Executor-only: router state (M1).
    pub(crate) fn set_regions(&mut self, r: Option<Regions>);
    /// Executor-only: key + insert provided values, evict after the last consumer (M3, M4).
    pub(crate) fn cache(&self) -> &Cache;
    pub fn artefact(&self, name: &str) -> Option<&Artefact>;
    pub fn put_artefact(&mut self, name: &str, a: Artefact);
    /// Read a BOUND or BASE analysis (1.3). Never runs a recipe step.
    pub fn analysis(&self, scope: &Scope, key: &AnalysisKey) -> Result<Analysis>;   // Err(Recipe) if absent
    /// BASE analyses only (`AnalysisKind::is_base()`): computed on first use, cached, evictable.
    pub fn base(&self, scope: &Scope, kind: AnalysisKind) -> Result<Analysis>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub enum AnalysisKind {
    // BASE (lazy, cheap, no params): computed on demand by core functions
    EdgeTable, Topology, Components, Bvh, BaseMeasures,
    // PRODUCED (only by a recipe step; bound by id)
    Features, Visibility, CrossField, Labels, Curves, Structure, Relations, Guides, Measures,
}
impl AnalysisKind { pub fn is_base(self) -> bool; }

/// Content address of a cached value. `producer` = module id; `step` = recipe step id (binding target).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub struct AnalysisKey {
    pub kind: AnalysisKind,
    pub producer: &'static str,      // "features.voting"; "base" for base analyses
    pub version: u32,                // ModuleInfo.version
    pub params: Hash64,              // FNV of the canonical (sorted-key) params JSON
    pub inputs: Hash64,              // FNV of the bound input keys (order = slot order)
    pub step: Option<String>,        // None for base analyses
}

/// Typed shared values. One variant per kind (14 kinds, 14 variants: fixes v01's gap).
/// NOT all serialisable: EdgeTable and Bvh are memory-only (`is_persistable() == false`);
/// the disk cache stores persistable ones and recomputes the rest on resume (2.6).
#[derive(Clone)]
pub enum Analysis {
    EdgeTable(Arc<crate::edges::EdgeTable>),
    Topology(Arc<crate::TopologyReport>),
    Components(Arc<(Vec<u32>, Vec<usize>)>),              // edges::face_components output (edges.rs:239)
    Bvh(Arc<crate::bvh::Bvh>),
    BaseMeasures(Arc<BTreeMap<String, f64>>),
    Features(Arc<crate::FeatureSet>),
    Visibility(Arc<crate::Visibility>),
    CrossField(Arc<crate::field::CrossField>),
    Labels(Arc<crate::regions::FaceLabels>),              // segmentation PROPOSAL (immutable); Regions are built from it
    Curves(Arc<Vec<crate::regions::CurveTerm>>),
    Structure(Arc<serde_json::Value>),                    // the structure program; typed struct lands with L6a
    Relations(Arc<serde_json::Value>),                    // typed with L7
    Guides(Arc<crate::Guides>),
    Measures(Arc<BTreeMap<String, f64>>),
}
impl Analysis {
    pub fn kind(&self) -> AnalysisKind; pub fn heap_bytes(&self) -> usize; pub fn is_persistable(&self) -> bool;
    /// Canonical content hash of any payload (4 of the 14 types have no Serialize): hand-written per variant,
    /// FeatureSet edges sorted, f64 as LE bits. Used by the Exact-determinism rule (1.4) and the resume key (2.6).
    pub fn canonical_hash(&self) -> Hash64;
}

/// Interior mutability so `Asset::base(&self, ..)` can fill base analyses from a shared `&Asset` (RegionCtx).
/// The lock is held only for lookup / insert; values are Arcs, so a computation runs outside the lock (two threads
/// may compute the same base value once each; the first insert wins; both values are identical by determinism).
pub struct Cache { map: std::sync::Mutex<BTreeMap<(Scope, AnalysisKey), Entry>> }
struct Entry { value: Analysis, on_gen: u64, heap_bytes: usize }
impl Cache {
    pub fn get(&self, scope: &Scope, key: &AnalysisKey) -> Option<Analysis>;   // Arc clone
    pub fn insert(&self, scope: Scope, key: AnalysisKey, v: Analysis, on_gen: u64);
    pub fn evict(&self, scope: &Scope, key: &AnalysisKey);     // executor: after the last consumer (M4)
    pub fn heap_bytes(&self) -> usize;                         // reported per step in the trace
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct StepRecord {
    pub step: String, pub module: Option<String>,
    pub decision: String,              // "run" | "skip: <cond text with values>" | "cache-hit" | "region-fallback: <why>"
    pub report: Option<crate::module::Report>,
    pub evicted: Vec<String>,          // cache keys / refs released after this step (M4)
    pub cache_heap_bytes: usize,
}
```

```rust
// ---------- regions.rs (FROZEN in L1b-1; L6, L8, L9, L4b, L10 only read/fill it) ----------
use crate::{asset::{Hash64, Surface}, math::V3};

/// Global id of a seam vertex: every curve-polyline vertex and every corner has exactly one (stitch joins by it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct SeamVertexId(pub u32);

/// Segmentation PROPOSAL from a `segment.*` module: per-face label, u32::MAX = unassigned. Immutable analysis.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FaceLabels { pub labels: Vec<u32>, pub hint: Vec<Option<ClaimPayload>> /* per label, optional fitted term */ }

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CurveTerm {
    Line { a: V3, b: V3 },
    Arc { c: V3, n: V3, r: f64, from: V3, angle: f64 },
    Circle { c: V3, n: V3, r: f64 },
    Ellipse { c: V3, n: V3, major: V3, a: f64, b: f64 },
    Polyline(Vec<V3>),                                   // always-available fallback form (e.g. face-label boundaries)
}

/// Solver-specific fitted data carried from claim() to run_region() (small; canonical JSON: hashable, explainable).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ClaimPayload(pub serde_json::Value);

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum RegionStatus { Proposed, Claimed, Fallback, Done, FailedToFallback, Merged { into: u32 } }

#[derive(Clone, Debug, serde::Serialize)]
pub struct Region {
    pub id: u32,
    pub owner: Option<&'static str>,               // winning module id; None until resolved; fallback id for fallback
    pub claim: Option<crate::module::Claim>,       // the winning claim (evidence kept for --explain)
    pub loops: Vec<Vec<(u32 /*curve*/, bool /*reversed*/)>>,   // CCW seen from outside; first loop = outer
    pub tris_budget: Option<usize>,                // set by the router (2.4.4)
    pub status: RegionStatus,
    pub label: Option<u32>,                        // source label in FaceLabels; None = unassigned component
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Curve {
    pub id: u32,
    pub left: u32, pub right: u32,                 // region ids; u32::MAX = open boundary of the input
    pub start: SeamVertexId, pub end: SeamVertexId,// corners; equal for a closed curve (synthetic corner if none)
    pub term: CurveTerm,
    pub count: Option<u32>,                        // negotiated segment count (2.4.5); None before
    pub polyline: Vec<SeamVertexId>,               // start..=end, filled by the router before any run_region
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Regions {
    pub surface_gen: u64,                          // the surface the labels index (validity in memory)
    pub on_surface: Hash64,                        // same, for disk / trace
    pub face_region: Vec<u32>,                     // per face -> region id; after resolution EVERY face has a region
    pub regions: Vec<Region>,                      // index = id
    pub curves: Vec<Curve>,                        // index = id
    pub seam: Vec<V3>,                             // positions by SeamVertexId; copied bit-equal into patches
    pub is_corner: Vec<bool>,                      // by SeamVertexId
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeamMode { #[default] Shared, SolidUnion }

/// What a solver / fallback works on (M1). Built by the router; immutable for the module.
#[derive(Clone, Debug)]
pub struct RegionScope {
    pub region: u32,
    pub faces: std::sync::Arc<[u32]>,              // faces of the analysed surface, sorted
    pub margin_faces: std::sync::Arc<[u32]>,       // extra rings for overlap (fallback pull-back, 2.5.4), sorted
    pub margin_cells: f64,                         // margin in fallback cells (S5: cells, not curve spacings)
    pub claim: Option<ClaimPayload>,               // see the notes below (SF7)
    /// With `SolidUnion`, a patch is a closed solid, `seam_map` is empty, and the stitcher computes the union.
    pub seam_mode: SeamMode,
}

/// A solver's / fallback's output for one region (M1).
#[derive(Clone, Debug)]
pub struct Patch {
    pub surface: Surface,                          // Tri or Poly
    /// Patch vertex index -> seam vertex, sorted by patch vertex. Exactly the patch's boundary vertices.
    pub seam_map: Vec<(u32, SeamVertexId)>,
}

/// Error-vs-triangles curve (M2): points (err, tris) with err strictly increasing and tris non-increasing.
/// `err` = predicted max deviation (world units) of the region's output from the region's reference surface.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ErrCurve { pub points: Vec<(f64, usize)>, pub min_tris: usize }
impl ErrCurve { pub fn tris_at(&self, err: f64) -> usize; /* step-wise, monotone; >= min_tris */ }

/// Admissible segment counts a side needs on one curve (S5 count negotiation).
#[derive(Clone, Debug, serde::Serialize)]
pub struct CurveDemand {
    pub curve: u32,
    pub count_at_err: Vec<(f64, u32)>,             // same err grid as the ErrCurve
    pub multiple_of: u32,                          // 1 = any; quad caps: 4; cylinder grid: n_theta's factor
    pub tie: Vec<u32>,                             // curves that must get the SAME count (cylinder rims)
    pub min: u32,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Estimate { pub curve: ErrCurve, pub demands: Vec<CurveDemand> }
```

```rust
// ---------- module.rs ----------
use std::any::Any;
use crate::{asset::*, regions::*, registry::Registry, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum ModuleKind { Analysis, Transform, Segment, Solver, Fallback, Stitch, Regulariser, Metric }

/// Problem classes = the benchmark labels (5.2), aligned with FYM-B0 `models.json` names (serde strings).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProblemClass {
    // geometry
    PlanarHardSurface, RevolutionRound, Extrusion, CadSharpFeatures, Organic, ThinShell, MixedAssembly,
    // condition (a module may declare one: e.g. a shell extractor's class is DoubleShellGenerated)
    DoubleShellGenerated, RawSoup, Scan,
    Any,                                    // general-purpose (clean, QEM, voxel fallback): judged on the full set
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Connectivity { SurfaceOnly, Neighbourhood, Preserving }            // 1.6

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Licence { Permissive, Gpl3, External }  // External = a separate process/model; licence text in `catalogue`

/// M7: determinism class decides what the registry tests compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Determinism { Exact /* 1 vs N threads byte-equal */, Seeded /* equal for equal seed + same thread count */, Nondeterministic }

/// M7: cost class decides where the module may run in tests and benches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Cost { Light /* cargo test, all fixtures */, Heavy /* cargo test: 2 smallest fixtures; bench under orch-res heavy */,
                Gpu /* never in cargo test; bench under `orch-res run gpu --` */ }

pub struct ModuleInfo {
    pub id: &'static str,                   // "decimate.qem", "template.cylinder"
    pub version: u32,                       // bump when output bytes change on purpose (in every cache key)
    pub kind: ModuleKind,
    pub classes: &'static [ProblemClass],   // multi-label (S7); [Any] for general stages
    pub connectivity: Connectivity,
    pub licence: Licence,
    pub determinism: Determinism,
    pub cost: Cost,
    pub timeout_s: Option<u32>,             // None = no limit; executor enforces (cooperative / kill for external)
    pub weights: Option<&'static str>,      // external models: "<file name>@sha256:<hex>"; hashed into cache keys
    pub summary: &'static str,
    pub catalogue: &'static [&'static str], // docs/CATALOGUE.json ids, e.g. ["S01", "S13"] (7)
    pub bytes_per_tri: f64,                 // declared peak state per input triangle (1.4)
}

pub struct ParamDoc { pub name: &'static str, pub ty: &'static str, pub default: &'static str, pub doc: &'static str }

/// Parsed params: the typed struct (downcast by the module) + its canonical JSON (sorted keys, defaults filled).
pub struct Params { pub typed: Box<dyn Any + Send + Sync>, pub canonical: serde_json::Value }

/// An input the module reads (M3). The recipe binds `name` to a step id; default = latest earlier provider of `kind`.
pub struct InputSlot { pub name: &'static str, pub kind: AnalysisKind, pub scope: SlotScope, pub required: bool }
pub enum SlotScope { Main, Ref(&'static str) /* e.g. "cleaned": the module reads that reference surface */ }

/// Resolved inputs handed to the module: slot name -> value (+ the key, for provenance).
pub struct Inputs { pub(crate) map: std::collections::BTreeMap<&'static str, (AnalysisKey, Analysis)> }
impl Inputs { pub fn get(&self, slot: &str) -> Option<&Analysis>; pub fn require(&self, slot: &str) -> Result<&Analysis>; }

/// Context for whole-asset modules.
pub struct RunCtx<'a> { pub asset: &'a mut Asset, pub reg: &'a Registry, pub inputs: &'a Inputs,
                        pub step: &'a str, pub deadline: Option<std::time::Instant>,
                        pub(crate) allowed: Vec<AnalysisKind>, pub(crate) provided: Vec<(AnalysisKind, Analysis)> }
/// Context for per-region work: the asset is SHARED (`&Asset`, Asset: Sync), so regions can run in parallel later.
pub struct RegionCtx<'a> { pub asset: &'a Asset, pub regions: &'a Regions, pub scope: &'a RegionScope,
                           pub reg: &'a Registry, pub inputs: &'a Inputs, pub step: &'a str,
                           pub deadline: Option<std::time::Instant> }
impl RunCtx<'_> {
    pub fn check_deadline(&self) -> Result<()>;
    /// Buffer a produced analysis; the executor keys it (producer, version, params, inputs, step id) and caches it
    /// after `run` returns. Err(Recipe) if `kind` is not in the module's `provides()` (`allowed`, set by the executor).
    pub fn provide(&mut self, kind: AnalysisKind, v: Analysis) -> Result<()>;
}
impl RegionCtx<'_> { pub fn check_deadline(&self) -> Result<()>; }

/// A solver's claim on ONE region (S1: region-granular; a solver never splits a region).
#[derive(Clone, Debug, serde::Serialize)]
pub struct Claim {
    pub region: u32,
    pub confidence: f64,                    // 0..1; THRESHOLD ONLY (min_confidence), never used for ranking
    pub evidence: std::collections::BTreeMap<String, f64>,   // e.g. {"axis_residual_d": 4e-4}
    pub payload: ClaimPayload,
}

pub trait Module: Send + Sync {
    fn info(&self) -> &'static ModuleInfo;
    fn params_doc(&self) -> &'static [ParamDoc];
    fn default_params(&self) -> serde_json::Value;
    /// Typed parse (deny_unknown_fields, ranges checked). Errors name the module and the field.
    fn parse_params(&self, v: &serde_json::Value) -> Result<Params>;
    fn inputs(&self, _p: &Params) -> Vec<InputSlot> { vec![] }
    fn provides(&self, _p: &Params) -> Vec<AnalysisKind> { vec![] }

    /// Analysis / Transform / Regulariser / Segment: whole asset. Analyses hand values to `cx.provide`;
    /// transforms call `cx.asset.replace_surface` / `tri_mut`.
    fn run(&self, _cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> { Err(unsupported(self.info().id, "run")) }

    /// Solver: the applicability test per region (Addendum 2). Default: abstain.
    fn claim(&self, _cx: &RegionCtx<'_>, _p: &Params) -> Result<Option<Claim>> { Ok(None) }
    /// Solver / Fallback: error-vs-tris curve + per-curve count demands for this region (M2, S5).
    fn estimate(&self, _cx: &RegionCtx<'_>, _p: &Params) -> Result<Estimate> { Err(unsupported(self.info().id, "estimate")) }
    /// Solver / Fallback: produce the region's patch at the allocated budget, reproducing every boundary curve's
    /// polyline exactly (seam_map covers all of them) (M1).
    fn run_region(&self, _cx: &RegionCtx<'_>, _p: &Params, _tris: usize) -> Result<(Patch, Report)> {
        Err(unsupported(self.info().id, "run_region"))
    }
    /// Stitch: join patches by SeamVertexId into one surface (2.5). Never welds by position.
    fn stitch(&self, _regions: &Regions, _patches: &[(u32, Patch)], _p: &Params) -> Result<(Surface, Report)> {
        Err(unsupported(self.info().id, "stitch"))
    }
    /// Metric (S2): no &mut Asset. `design` = the clean design for design-truth items (5.4).
    fn evaluate(&self, _reference: &Asset, _candidate: &Asset, _design: Option<&Asset>, _p: &Params) -> Result<Report> {
        Err(unsupported(self.info().id, "evaluate"))
    }
}
pub fn unsupported(id: &str, what: &str) -> crate::Error;   // Error::Unsupported(format!("{id}: {what}"))

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Report {
    pub module: String, pub version: u32,
    pub seconds: f64,                                        // excluded from identity comparisons
    pub peak_rss_mb: Option<f64>,                            // excluded too
    pub faces_in: usize, pub faces_out: usize, pub verts_out: usize,
    pub counts: std::collections::BTreeMap<String, i64>,
    pub quality: std::collections::BTreeMap<String, f64>,
    pub warnings: Vec<String>,
    pub detail: serde_json::Value,                           // the existing stats struct verbatim (CleanReport, ...)
}
```

```rust
// ---------- registry.rs ----------
use crate::{mesh::TriMesh, module::Module, Result};

/// M5: loaders and writers are registry entries, not modules.
pub trait Loader: Send + Sync {
    fn id(&self) -> &'static str;                            // "obj", "gltf", later "ply", "stl" (L13)
    fn extensions(&self) -> &'static [&'static str];         // lower-case, no dot
    fn load(&self, path: &std::path::Path) -> Result<TriMesh>;   // raw; validation is io::load_checked's job
}
pub enum Writable<'a> {
    Tri(&'a TriMesh),
    Poly(&'a crate::quad::poly::PolyMesh),
    Visibility(&'a TriMesh, &'a crate::Visibility),          // save_visibility_glb (visibility.rs:538)
    Artefact(&'a crate::asset::Artefact),                    // e.g. the quad LOD directory layout
}
pub trait Writer: Send + Sync {
    fn id(&self) -> &'static str;                            // "obj", "glb", "glb.visibility", "quad.lod_dir"
    fn extensions(&self) -> &'static [&'static str];         // [] for directory writers (selected by id)
    fn accepts(&self, w: &Writable<'_>) -> bool;
    fn write(&self, path: &std::path::Path, w: &Writable<'_>) -> Result<()>;
}

pub struct Registry {
    modules: Vec<&'static dyn Module>,                       // sorted by id at build: deterministic listing
    loaders: Vec<&'static dyn Loader>,
    writers: Vec<&'static dyn Writer>,
}
impl Registry {
    /// The one list (each lane appends lines; sorted at build, so line order never matters for merges).
    pub fn builtin() -> Registry;
    /// Route B lives in fymesher-quadwild (depends on core): the CLI adds it behind feature `route-b`.
    pub fn with(self, extra: &[&'static dyn Module]) -> Registry;
    pub fn get(&self, id: &str) -> Result<&'static dyn Module>;      // Recipe("unknown module x; see `fymesher modules`")
    pub fn iter(&self) -> impl Iterator<Item = &'static dyn Module> + '_;
    pub fn loader_for(&self, path: &std::path::Path) -> Result<&'static dyn Loader>;   // Invalid, CLI wording kept
    pub fn writer_for(&self, path: &std::path::Path, w: &Writable<'_>, id: Option<&str>) -> Result<&'static dyn Writer>;
}
```

Notes that are part of the contract:
- `Asset::load` = `reg.loader_for(path)` -> `io::load_checked` (the `load_raw` checks, moved verbatim with the same
  messages, `main.rs:366-389`) -> weld variant. The CLI's `load_raw` / `load` become one-line calls (L1b-2). L1b-2 also exposes the checks as `io::validate(&TriMesh) -> Result<()>` (no file IO) so meshes from loaders called inside modules (external tools) get the same validation.
- `Analysis::Labels` replaces v01's `Analysis::Segmentation(Arc<Regions>)`: segmentation is an immutable proposal;
  `Regions` exists only as router state in `Asset.regions` (M1), built by the executor from the labels (2.4.1).
- `ClaimPayload` and `CurveTerm` are serialisable and hashable, so claims appear verbatim in `--explain` / `run.json`.
- `RegionScope.claim` = during `claim()`: `FaceLabels.hint[region.label]` (None if none); during `estimate` / `run_region`: the winning claim's payload (None for the fallback).
- `Asset::load` is declared in L1b-1 and returns `Err(Unsupported("Asset::load: lands in L1b-2"))` until L1b-2 provides `io::load_checked` (LC1).
- `Patch` may be `Poly` (template quads); the stitcher triangulates Poly patches when any patch is Tri (2.5.2).

### 1.3 Bindings, laziness and the memory lifecycle (M3, M4)

**Binding (M3).** Recipe steps may carry `"inputs": {"<slot>": "<step id>"}`. Validation resolves every
`InputSlot` of every step BEFORE anything runs:
1. explicit binding -> that step must exist EARLIER and `provides` the slot's kind; else `Error::Recipe`;
2. no binding -> candidates = every earlier step (recipe order, same branch or before the `choose`) that provides the kind; at run time the LATEST candidate that ran is bound (1.7 d); validation fails only when there is no candidate;
3. kind `is_base()` and no provider -> base analysis on the slot's scope (computed lazily, never a recipe step);
4. a required slot with no candidate -> `Error::Recipe("step <s>: input '<slot>' (<kind>) has no producer")`;
5. a slot on SlotScope::Main whose producer precedes a step that replaces the main surface (a Transform, a regions step, a tri_mut) is Error::Recipe("step <s>: input '<slot>' from step '<p>' is stale: step '<t>' replaced the surface"); bind a Ref-scope slot instead.
At run time, if the bound producer was skipped by its `when`, a required slot fails with
`Error::Recipe("step <s>: input '<slot>' bound to step '<p>', which was skipped (<cond text with values>)")`;
an optional slot is passed as absent. **A skipped step is never computed lazily.**

**Named reference surfaces (M4, review (k)).** A step may carry `"ref": "<name>"`: after it runs, the executor pins
the main surface as that ref (Arc clone). `source` is pinned at the load only when a later step declares it (below). A slot with `SlotScope::Ref("cleaned")`
reads the ref's surface and its own base analyses (`Scope::Ref`), e.g. a BVH of the cleaned shell for projection.
Projection targets `cleaned`, never `source` (projecting onto the raw load would snap to the inner sheet of a double
shell).

**Liveness and eviction (M4).** The recipe is static (branches of `choose` are unioned conservatively), so the
executor computes for each produced analysis, each base analysis and each ref the index of its LAST consumer. After
that step it evicts the entry (`Cache::evict`, `Asset::drop_ref`) and logs it in `StepRecord.evicted`. `source` is
pinned only if a later step declares it (a metric or a `Ref("source")` slot); otherwise the load's Arc is the
surface, so the first transform that replaces it frees it (and `tri_mut` edits in place without a copy). Base
analyses computed inside a module call (EdgeTable inside `decimate`, freed at `decimate.rs:272`) are NOT cached:
the module's own early `drop`s (`clean.rs:704, 966`, `visibility.rs:320, 437`) stay as they are.

**Acceptance (L1b-3 / L1b-4 gate):** for every builtin recipe, pipeline peak RSS <= legacy peak + 3 % on ds_ico8
(2.6 M tris, `scripts/perf/double_shell_ico.py`, local), recorded as `docs/perf/router_rss_<date>.csv` (x0 = legacy,
xn = router; the existing renderer accepts that shape); the M1 meshes (`docs/perf/m1_large_server_20261204.csv`,
box_31: decimate 5.87 GB, info 2.81 GB) once on the benchmark server as a measurement, not a gate.

### 1.4 Rules every module obeys (registry-wide tests, `crates/fymesher-core/tests/modules.rs`, iterate `Registry::builtin()`)

| rule | test |
|---|---|
| **Determinism** per `ModuleInfo.determinism` | `Exact`: every fixture, 2 runs x {1, 4} threads byte-equal (the `check` of `tests/determinism.rs:150-158`) on canonical bytes (surface hash, `Analysis::canonical_hash` of every provided analysis, `Report` minus `seconds`/`peak_rss_mb`). `Seeded`: 2 runs, same seed, same thread count equal; a different seed must be allowed to differ. `Nondeterministic`: run twice, both `Ok`; no equality claim; the bench must run it with >= 3 seeds |
| **Cost class** | `Light`: all fixtures. `Heavy`: the 2 smallest fixtures only. `Gpu`: excluded from `cargo test` (listed in the test output as skipped-by-class); benched via `orch-res run gpu --` |
| **Typed errors, never panic** | every Light/Heavy module x adversarial fixtures (empty, 1 triangle, NaN vertex, non-manifold fan, all-degenerate, open sheet, two coincident shells) under `catch_unwind`: `Ok` or `Err`, never a panic. Panic-reachable `unwrap`s on those paths are fixed in the lane that adds the module (e.g. `metrics.rs:141` -> `total_cmp` in L2a) |
| **Errors carry context** | the executor wraps every module error in `Error::Module{module, step, region}`; test: a module that returns `Invalid` surfaces with its id in the message |
| **Unknown params rejected** | `parse_params({"no_such_field": 1})` is `Err` naming the module |
| **Kind contract** | a `Solver` implements `claim`, `estimate`, `run_region`; a `Fallback` `estimate`, `run_region`; a `Stitch` `stitch`; a `Metric` `evaluate`; others `run`. Test: call each required method on a fixture, none returns `Unsupported`; L1b-1's dummies cover every kind incl. Segment |
| **Bindings** | every module's `inputs()` kinds are produced by some registered module or are base kinds |
| **Memory** `bytes_per_tri` | bench, not cargo test: the 2.6 M double-shell icosphere under `/usr/bin/time -v`; fail when peak > base + `bytes_per_tri` x tris x 1.25 (precedent `visibility.rs:135`). Pipelines: 1.3 acceptance |
| **Abstain** (solvers) | on the out-of-class fixtures `claim` returns `None` or confidence below its threshold |
| **Retriangulation invariance** (`SurfaceOnly`, `Neighbourhood`) | fixture vs an isotropic retriangulation of it: claims / fitted parameters agree within stated tolerances in surface units (e.g. claimed area share +-2 %, radius +-1e-3 d) |
| **Timeout** | modules with `timeout_s` call `check_deadline` at least once per outer iteration; test: a 1 ms deadline returns `Error::Timeout`, not a hang |
| **Listed** | `fymesher modules --json` lists every module with id, version, kind, classes, licence, connectivity, determinism, cost; the README facts block is generated from it (L12) |

### 1.5 How each existing stage maps onto the interface (bytes unchanged)

| stage | module id(s) | kind | maps how | notes |
|---|---|---|---|---|
| load + weld | none: `Asset::load` + `LoadOpts` (M5) | - | `io::load_checked` (moved from `main.rs:366-389`) + `Weld::{Raw, Exact, Tol, KeepFaces}` | `clean` recipes load with `Raw` (`main.rs:734`); visibility with `KeepFaces(tol)` (`main.rs:934`) |
| clean (T210) | `clean.t210` | Transform | `clean::clean` (`clean.rs:1892`), `CleanParams` serde; `CleanReport` -> `detail` | infallible: wrapper returns `Ok`; its internal exact visibility is NOT the `visibility` analysis (two measurements) |
| features dihedral / voting | `features.dihedral`, `features.voting` | Analysis -> `Features` | `features.rs:89`, `features.rs:522` (+ optional `Guides` slot) | `HashSet` edges serialised sorted (`tests/determinism.rs:35` does the equivalent) |
| pinch split | `topo.split_pinch` | Transform | `TriMesh::split_pinch_vertices` (`mesh.rs:274`) via `tri_mut` | the CLI runs it before decimate (`main.rs:537`) and inside remesh (`main.rs:603`) |
| decimate (QEM) | `decimate.qem` | Transform | `decimate` (`decimate.rs:149`) through the L1b-2 core function; serde wrapper `target_faces`, `crease_deg`, `crease_weight`, `max_normal_turn_deg`, `min_edge`, `min_angle_deg`; slot `creases: Features` (optional) -> `crease_edges` | `DecimateParams` gains fields ONLY in L5 (6.2 ownership) |
| working copy | `decimate.work` | Transform | `working_copy` (`decimate.rs:535`), `WorkParams` serde | |
| isotropic remesh | `remesh.isotropic` | Transform | `remesh::remesh_budgeted` (L1b-2: the `main.rs:584-663` block moved verbatim, 0.1) | own features inside (`remesh/isotropic.rs:36-41`); `distance_to_input` vs the pinch-split input kept; KNOWN BUG carried byte-identically: stalls 3.5-457x over budget at game budgets (docs/status/M6.md; survey Corrections 3); not a bench arm; its fix is a separate lane that updates the goldens on purpose |
| close handles | `close.handles` | Transform | `close_handles` (`close.rs:311`), `CloseParams` (`close.rs:27`) | |
| cross-field | `field.cross` | Analysis -> `CrossField` | `cross_field` (`field.rs:1051`); the CLI `field` chain = builtin recipe `field` over the L1b-2 core chain | |
| quad route A | `quad.route_a` | Transform (whole asset; class `Any`), multi-artefact | **`quad::guided::quad_remesh_guided` (`guided.rs:2121`) + `run_quad`'s post-processing moved to `quad::driver::run_route_a` (L1b-2)** (M6). LOD0 = main surface (`Surface::Poly`), `lod<k>`, `work` -> artefacts; files via writer `quad.lod_dir` | v01 wrapped `quad_remesh_prepared` (`quad/mod.rs:627`), which skips the `half` and symmetric-guides branches (`guided.rs:2122-2128`): output bytes would change. Becomes a `Solver` only when it gets a region mode (not planned) |
| quad route B | `quad.route_b` (crate fymesher-quadwild) | Transform, `Licence::Gpl3` | `remesh_lods_raw` as `main.rs:1087`, `raw/` subtree + `route_b_report.json` as artefacts | PARKED (owner W2): stays a legacy CLI path; not moved (L1b-2) and not wrapped (L1b-4) until W2 is lifted; then L1a first adds a route-B golden |
| visibility | `analysis.visibility` | Analysis -> `Visibility` (+ `hidden_share` into `Measures`) | `face_visibility` (`visibility.rs:259`), `VisParams` serde; scores JSON + `_VISIBILITY` GLB through writer `glb.visibility` | the input-file FNV in the scores JSON comes from `Asset.input.file_hash`; output-collision guards (`same_path`, dev+inode) stay in the CLI / writer layer (files, not geometry) |
| info / score / dist / mirror-asym / guide-check | `metric.info`, `metric.quality`, `metric.dist`, `metric.mirror_asym`, `metric.guide_check` | Metric (`evaluate`) | `topology_report`, `quality` (`metrics.rs:25`), `dense_distance` (`metrics.rs:153`), `mirror_asymmetry` (`guided.rs:2086`), `check_lod` (`guided.rs:1893`) | the second mesh is a second `Asset` loaded by the executor (S2), never a file path inside the module |
| bench (M6) | not a module | - | `bench.rs` stays for its M6 spec; the class bench is section 5 | |

**Golden identity (how the migration is proven; Q2).**
1. **L1a (before any move):** `crates/fymesher-cli/tests/legacy_golden.rs` runs every legacy subcommand that writes
   geometry or JSON on the fixtures of `tests/determinism.rs:141` + `examples/quickstart/icosphere.obj` + a 163 k
   double-shell icosphere, PLUS the review's missing cases: guides with a symmetry plane, `symmetry_mode=half`,
   `quad --work`, `remesh --guides`, `features --params`, `visibility --weld > 0` (KeepFaces), `guide-check`,
   `mirror-asym`. It records FNV-64 of every output file and of stdout JSON minus `seconds*`, `peak_rss_mb`,
   absolute paths, into `crates/fymesher-cli/tests/golden/legacy_v1.json`. Red-first: shown failing on a 1-line
   change (pre-decimate factor 40 -> 41). Also records the legacy peak RSS on ds_ico8 per subcommand (baseline for
   1.3).
2. **L1b-2:** CLI bodies call the new core functions; goldens unchanged; RSS within +3 %.
3. **L1b-3 / L1b-4:** `fymesher run builtin:<name>` must reproduce the same hashes (second test in the same file).
4. Large meshes (measurement): M1 identity method (`docs/perf/m1_large_server_20261204_identity.csv`) on the 2.6 M
   meshes, x0 = legacy, xn = router, committed as `_identity.csv`.

### 1.6 Connectivity rule for generated meshes (Addendum 3 d)

- `SurfaceOnly` (samples, closest points, SDF: voxel, templates, structure fitting, relation regularisation, bench
  metrics): any provenance; the only modules whose OUTPUT connectivity may be called "designed".
- `Neighbourhood` (feature voting `features.rs:382-522`, region growing): on generated input only if the module passes
  the retriangulation test (1.4).
- `Preserving` (QEM, clean, Hoppe refit `quad/refit.rs`): on `Provenance::Generated` only as fallback tools or on
  surfaces a SurfaceOnly module produced (decimating a voxel surface is fine).
- Enforced at recipe validation: a `Preserving` step whose output feeds a step that claims designed topology on a
  generated asset is rejected, with the reason in `--explain`.

### 1.7 The review's 11 future modules walked through the final signatures

| # | module | fits? | how (methods, slots, outputs) |
|---|---|---|---|
| (a) | visibility-weighted decimate | yes | `Transform` `decimate.qem_vis`; slot `vis: Visibility` (bound by step id, e.g. `"inputs": {"vis": "vis_outer"}`) + optional `creases: Features`; weights go through the L5 `DecimateParams` field. A skipped visibility step -> `Error::Recipe` naming it (never lazily computed) |
| (b) | voxel remesh of one region, fixed polyline | yes | `Fallback` `voxel.remesh`: `estimate` -> `ErrCurve` from the cell-size ladder + QEM error trace, `CurveDemand{multiple_of: 1}`; `run_region(cx, p, tris)` -> `Patch` whose seam_map covers every curve vertex (pull-back + bridge, 2.5.4); locked seam vertices via L5's `locked` field |
| (c) | structure -> regions + terms + curves | yes | `Analysis` `analysis.structure` provides `Structure` + `Curves`; `Segment` `segment.from_structure` provides `Labels` (with `hint` payloads). The executor builds `Regions` (router state); `replace_surface` clears it (M1) |
| (d) | relation regularisation edits terms | yes | `Regulariser` `regularise.relations`: slot `structure: Structure`, provides a NEW `Structure` under its own step id. Templates bind `"structure": "<regulariser step>"` explicitly, or take the default "latest provider", which is the regulariser when it ran. When skipped (`when: provenance == generated` false), the default binding falls back to the analysis step (rule 2 picks the latest provider that RAN: validation keeps both candidates, run time picks the latest non-skipped one) |
| (e) | template claims + patch | yes | `Solver` `template.box` etc.: `claim(cx)` on ONE region (no face subsets: S1); ranking by predicted triangles at the common error (2.4.3), confidence = threshold; `run_region` -> `Patch` (Tri or Poly) reproducing the polylines |
| (f) | stitch | yes | `Stitch` `stitch.seam`: `stitch(regions, patches)` joins by `SeamVertexId`; mixed Tri/Poly -> triangulate Poly by the fixed shorter-diagonal rule; `stitch::check(regions, patches, union) -> Report` is a core function the executor calls after it (not a Metric: `evaluate` sees no Regions or seam maps) |
| (g) | GPL quadwild | yes (interface fits; not built while W2 parks route B) | `Registry::with(&[&ROUTE_B])`, `Licence::Gpl3`; multi-artefacts (`raw/`, report) via `Artefact.files` |
| (h) | learned model, external process, GPU, minutes, seeded | yes | `Licence::External`, `Determinism::Seeded`, `Cost::Gpu`, `timeout_s: Some(1800)`, `weights: Some("<file>@sha256:..")`; spawns the child directly (std::process) and checks the weights file's sha256 against `ModuleInfo.weights` before running (mismatch -> `Error::External`); the BENCH wraps GPU runs in `orch-res run gpu --`, never the module; failures -> `Error::External{tool, code, msg}`; deadline -> child killed, `Error::Timeout`; cache key includes the weights hash; excluded from `cargo test` by its cost class |
| (i) | PLY / STL loader | yes (not a module) | `Loader` in the registry (`id "ply"`, `extensions ["ply"]`); validation stays in `io::load_checked`; writers likewise. Lane L13 |
| (j) | metric / evaluator | yes | `Metric`: `evaluate(reference, candidate, design)`, three `Asset`s loaded by the executor / bench; each has its own cache (BVH, visibility of the REFERENCE: 5.3) |
| (k) | needs the ORIGINAL surface after N stages | yes | slot `SlotScope::Ref("cleaned")` (or `"source"`); the recipe marks the producing step `"ref": "cleaned"`; base analyses (BVH) on `Scope::Ref`; ref released after its last consumer (1.3) |

### 1.8 Legacy path, Python binding and MCP (Q2, S6)

- Legacy subcommands call the L1b-2 core functions directly; they never build recipes. `fymesher run builtin:X`
  calls the same functions through module wrappers; the goldens prove `run builtin:X` == `X`.
- The Python binding (`py/lib.rs:59-221`) keeps calling core functions (`remesh_isotropic`, `detect_features*`,
  `cross_field`, `quality`, `face_visibility`, `weld_keep_faces` `py/lib.rs:209`). No router lane changes its
  signatures or outputs. A `fymesher.run_recipe(...)` Python entry is a later, separate lane (not in 6.1).
- MCP (`tools.py`) shells out to the legacy CLI subcommands (`tools.py:15-38`). Its tool schemas and results stay
  stable because the legacy subcommands stay byte-identical; an MCP `run_recipe` tool is a later, separate lane.
- Stability promise (through L11): legacy CLI flags, stdout JSON shapes, output files, Python function signatures and
  MCP tool schemas do not change in router lanes; any change goes through its own brief and the README facts
  regeneration (`refresh_facts.py --write`).

---

## 2. The router

### 2.1 Pipelines as data: the recipe

Format: **JSON** (serde, `deny_unknown_fields`), like guide files (`guides.rs:10-29`) and the bench spec
(`bench.rs:28`). TOML would add a dependency (`toml` is not in `Cargo.lock`). Built-ins are embedded JSON under
`crates/fymesher-core/recipes/*.json`, addressable as `builtin:<name>`.

```rust
// router/recipe.rs (lane L1b-3 for linear `run`/`save`; L9 adds `regions`, `choose`, `when`)
#[derive(Deserialize)] #[serde(deny_unknown_fields)]
pub struct Recipe {
    pub recipe: u32,                                   // format version = 1
    pub id: String,
    #[serde(default)] pub doc: String,
    #[serde(default)] pub budget: Option<Budget>,      // "$budget.tris" references
    #[serde(default)] pub load: Option<LoadOpts>,      // default {weld: exact, provenance: unknown}; CLI overrides
    pub steps: Vec<Step>,
}
#[derive(Deserialize)] #[serde(deny_unknown_fields)]
pub struct Budget { pub tris: Option<usize>, pub lods: Option<Vec<usize>>, pub screen: Option<ScreenSpec>,
                    #[serde(default = "tol_102")] pub tolerance: f64 }   // output <= tolerance x tris (1.02)
#[derive(Deserialize)] #[serde(deny_unknown_fields)]
pub struct ScreenSpec { pub height_px: u32, pub fov_deg: f64, pub distance: f64, pub max_error_px: f64 }

#[derive(Deserialize)] #[serde(deny_unknown_fields, tag = "do", rename_all = "snake_case")]
pub enum Step {
    Run { id: String, module: String, #[serde(default)] params: serde_json::Value,
          #[serde(default)] inputs: BTreeMap<String, String>,   // slot -> step id (M3)
          #[serde(rename = "ref")] pin: Option<String>,           // pin the surface after this step (M4)
          when: Option<String> },
    Regions { id: String, segment: String, solvers: Vec<SolverRef>, fallback: SolverRef, stitch: String,
              #[serde(default)] inputs: BTreeMap<String, String>,
              #[serde(default)] post_decimate: PostDecimate,       // M2 global-budget semantics (2.4.4)
              when: Option<String> },
    Choose { id: String, branches: Vec<Branch> },                 // first branch whose `when` holds; last has none
    Save { path: String, #[serde(default)] what: Option<String>, #[serde(default)] writer: Option<String> },
}
#[derive(Deserialize)] #[serde(deny_unknown_fields)]
pub struct SolverRef { pub module: String, #[serde(default)] pub params: serde_json::Value,
                       pub min_confidence: Option<f64>, #[serde(default)] pub inputs: BTreeMap<String, String> }
#[derive(Deserialize)] #[serde(deny_unknown_fields)]
pub struct Branch { pub when: Option<String>, pub steps: Vec<Step> }
#[derive(Deserialize, Default)] #[serde(rename_all = "snake_case")]
pub enum PostDecimate { #[default] Off, LockSolved }               // 2.4.4
```

Step ids are mandatory (bindings, resume keys and `--explain` name them). `Save.what` = `surface` (default) |
`artefact:<name>` | `report`; the writer is chosen by `Registry::writer_for` (extension, or `writer` id for
directory writers such as `quad.lod_dir`).

Example: the hybrid recipe (lane L11).

```json
{ "recipe": 1, "id": "hybrid-v1", "budget": { "tris": 2000 },
  "load": { "weld": { "mode": "raw" } },
  "steps": [
    { "do": "run", "id": "clean", "module": "clean.t210", "ref": "cleaned",
      "when": "nonmanifold_edges > 0 || hidden_area_share > 0.02" },
    { "do": "run", "id": "vis", "module": "analysis.visibility" },
    { "do": "run", "id": "structure", "module": "analysis.structure" },
    { "do": "run", "id": "relations", "module": "regularise.relations", "when": "provenance == generated" },
    { "do": "regions", "id": "hybrid", "segment": "segment.from_structure",
      "inputs": { "structure": "relations" },
      "solvers": [ { "module": "template.box" }, { "module": "template.cylinder" }, { "module": "template.extrusion" } ],
      "fallback": { "module": "voxel.remesh", "inputs": { "vis": "vis" } },
      "stitch": "stitch.seam" },
    { "do": "save", "path": "out.glb" }
  ] }
```

(When `relations` is skipped, the explicit binding `"structure": "relations"` would fail; a recipe that wants the
fallback to the unregularised program omits the binding and gets "latest provider that ran" (1.3 rule 2). `clean`
skipped -> the executor pins `cleaned` at the load instead, logged.)

Survey pipelines -> builtin recipes (thresholds converted to d / u(b) per B4):

| pipeline | recipe | applies when | lanes |
|---|---|---|---|
| R1 solid fallback | builtin:fallback-v1 = clean -> vis -> vc_ours ladder (+QEF when planarity >= 0.3) -> vis-weighted QEM -> refit | always; the bar every pipeline must beat | L4a, L5, L5b |
| R2 planar hard-surface | builtin:planar-v1 = R1 + regions(segment.planar, template.box / template.extrusion) | planarity >= 0.7 at t = 1e-3 d and thickness_p50_cells >= 2 | L6a, L7, L8 |
| R3 revolution | builtin:revolution-v1 = regions(segment.from_structure, template.lathe + caps) | revolution residual p90 <= 1e-3 d on >= 50 % of the area, axis stable under 5 % subsampling (< 1 deg) | L8r |
| R4 organic | builtin:organic-v1 = R1 without QEF (+ optional lato2 arm) | every solver abstains (structure_coverage < 0.2) | L4a-L5b |
| R5 assembly / double shell | builtin:hybrid-v1 with per-component routing + equal-error split | components >= 3 or hidden_area_share > 0.3 | L11 |

CLI:

```
fymesher run <recipe.json | builtin:NAME> <mesh> -o <dir> [--set step.param=value]... [--provenance generated]
             [--explain] [--cache] [--resume] [--json-trace <file>]
fymesher modules [--json] [--kind solver] [--class revolution-round]
fymesher recipes [--json]
```

`-o <dir>` holds `run.json` (trace + every `Report`), the saved outputs, and with `--cache` `.cache/`.

### 2.2 Conditions (S8 semantics)

Grammar: `<measure> <op> <number|enum>` joined by `&&`, `||`, `!`, parentheses; `op` in `< <= > >= == !=`.
Hand-written parser (~150 lines), errors carry the column. Semantics:
- **Static checks (recipe validation):** unknown measure -> error. A measure produced by a step that comes LATER in
  the recipe -> error. `==` / `!=` are allowed only on enums (`provenance`) and integer measures (`tris`, `verts`,
  `components`, edge / face counts); on a float measure -> error ("use a range").
- **Three-valued evaluation:** a measure is UNDEFINED when its producer step did not run (skipped), when its own
  definition says so (`genus` with `boundary_edges > 0`), or when the value is NaN. Any comparison with an undefined
  value is UNDEF; `!UNDEF = UNDEF`; `false && UNDEF = false`, `true && UNDEF = UNDEF`; `true || UNDEF = true`,
  `false || UNDEF = UNDEF`. A final UNDEF counts as **false**, and `--explain` prints `undefined: <measure>
  (<reason>)`.
- Conditions read only measures of steps that already ran plus base measures of the current surface; they never
  trigger computation of a produced analysis or any `claim()` (v01's `class_confidence.*` is removed for that reason).

### 2.3 Measurements available to conditions

| measure | definition | source | defined when |
|---|---|---|---|
| `tris`, `verts` | counts | `TriMesh` | always (base) |
| `components` | edge-connected components | `edges::face_components` (`edges.rs:239`) | always (base) |
| `boundary_edges`, `nonmanifold_edges`, `inconsistent_edges`, `degenerate_faces` | | `topology_report` (`halfedge.rs:144`) | always (base) |
| `genus` | `g = (2 c - chi) / 2` per closed component, summed | `close::topology_numbers` (`close.rs:90`) | `boundary_edges == 0` |
| `bbox_diag`, `area` | | `TriMesh` | always (base) |
| `hidden_area_share`, `hidden_count_share`, `inner_only_area_share` | never-seen / inner-only shares | `hidden_share` (`visibility.rs:429`) | a visibility step ran |
| `feature_density` | feature length / sqrt(area) | `feature_length` (`features.rs:142`) | a features step ran |
| `planarity` | area share of faces in planar proxies within 1e-3 d (VSA-style, PAPERS #22) | `Labels` of a planar segmenter | that step ran |
| `thickness_p50_cells` | median local thickness / fallback cell size | voxel SDF (L4a) | that step ran |
| `structure_coverage` | area share explained by ACCEPTED structure terms | `Structure` | structure ran |
| `provenance` | enum | `Asset` | always |

### 2.4 The `regions` step (per-region routing)

Executed by `router/exec.rs` (lane L9). Order is fixed and deterministic (region id order everywhere).

**2.4.1 Build and normalise the region graph.** The `segment` module provides `Labels` on the current surface. The
executor builds `Regions` (labels -> regions; unassigned faces -> connected components, each a fallback candidate
region) and normalises:
1. **Vertex-manifold regions (stitch counter-example 1):** a region whose faces are connected only through a vertex,
   or whose boundary loop touches itself at a vertex, is split at that vertex into separate regions (by
   edge-connected components; a pinched loop becomes two loops). Afterwards every region boundary vertex has a link
   that is one cycle (the precondition of I6).
2. **Curve extraction:** maximal boundary-edge chains between two regions (or a region and the open boundary) become
   `Curve`s; points where >= 3 regions meet, or where a curve meets the open boundary, become corners. A closed curve
   with no corner gets one synthetic corner at its vertex with the smallest (x, y, z) (deterministic).
3. **Curve-graph normalisation (counter-example 3):** a curve that touches itself (equal-radius T-pipe, Steinmetz
   crossing) is split at the touch point, which becomes a corner of valence 4. Fitted `CurveTerm`s (from `Curves`)
   are attached where the chain matches a term within 1e-3 d; else `CurveTerm::Polyline`.
4. **Short curves (counter-example 5):** a curve shorter than 1 target spacing (spacing from 2.4.5 at the provisional
   error) is collapsed into a corner: its two end corners merge; the region graph is updated; logged.

**2.4.2 Claims (S1, region-granular).** For every non-fallback region, in region-id order, every solver's
`claim(cx)` runs once (cx.scope = that region). Claims with `confidence < min_confidence` (SolverRef, else the
module's default) are dropped. A solver claims a WHOLE region or nothing; regions are split only by `segment`.

**2.4.3 Ranking (S1).** Confidence is a threshold only. Every surviving claimant AND the fallback return
`estimate(cx)` for the region. Provisional error `e0` = the equal-error solution of 2.4.4 with the FALLBACK on
every region. A claimant's rank = `tris_at(e0)` on that region (fewer triangles for the same predicted error =
better); a claimant whose `tris_at(e0)` is above the fallback's on the same region loses to the fallback
(abstain by construction; an equal count goes to the claimant: known topology wins ties). Ties: lower module id. The winner becomes `Region.owner`; losers and their numbers go to
the trace. (The predicted error is the module's own model; the bench (5.5) checks it against the measured visible
error per region, and a module whose predictions are optimistic loses its class win, so over-promising is caught.)

**2.4.4 Budget allocation (M2): the router owns the budget.**
- **Semantics of `budget.tris` (global):** the stitched output of the `regions` step has `<= tolerance x tris`
  triangles (tolerance 1.02, the project’s budget rule) and that is the only global budget. Seams add no triangles beyond
  what the patches contain.
- **Equal-error bisection:** total(e) = sum over regions of `tris_at_r(e)` (each region uses its owner's
  `ErrCurve`). `total` is non-increasing in `e`. Find the smallest `e*` with `total(e*) <= budget` by bisection on
  `log e` over `[e_min, e_max]` = (1e-6 d, 0.1 d), 60 iterations or until the integer total stops changing;
  deterministic (no floating reductions in parallel). Each region gets `tris_budget = tris_at_r(e*)`; the leftover
  (`budget - total(e*)`) is not redistributed (keeps the rule monotone and simple).
- **Infeasible:** if `sum min_tris > budget`: `Error::Recipe("budget <b> below the regions' minimum <m>: raise the
  budget or use a fallback-only recipe")`; no silent overshoot.
- **No global post-stitch QEM by default** (`post_decimate: off`). `lock_solved` runs `decimate.qem` on the stitched
  surface with every vertex of a solver-owned region and every seam vertex locked (L5's `locked` field), so only
  fallback interiors collapse; used only when the allocation undershoots by > 2 % and the recipe asks for it.
- **Screen mode:** with `budget.screen`, `e*` is fixed from the screen spec (`e_world = max_error_px * D * 2
  tan(fov/2) / H`) and the budget is the outcome, not the input.

**2.4.5 Curve count negotiation (S5, counter-example 4).** After allocation, every curve gets one segment count:
1. each side's `CurveDemand` gives `n_side = count_at(e*)`, `multiple_of`, `min`, and ties (e.g. both rims of a
   cylinder grid must match);
2. the raw count `n = max(n_left, n_right, min_left, min_right)`;
3. tie groups (union-find over all `tie` lists, deterministic by curve id) take the max `n` of the group;
4. round `n` up to the lcm of every `multiple_of` that applies to the group;
5. if a region's demands become unsatisfiable (lcm > 4 x n), the solver on the smaller-area side is replaced by the
   fallback for that region (logged); repeat once.
The curve is then sampled at `n` equal-parameter steps of its `CurveTerm` (arc length for polylines), corners exact;
each sample gets a `SeamVertexId`; `Curve.polyline` and `Regions.seam` are filled. Nothing after this point changes
a seam position.

**2.4.6 Run.** For each region in id order: `run_region(cx, p, tris_budget)` (sequential in v1; `RegionCtx` holds
`&Asset` and `Asset: Sync`, so a later lane can run regions in parallel without changing the trait). Each patch is
checked locally: I2 (edge-manifold, boundary = its curves' polylines) and I3 (orientation) of 2.5.3.

**2.4.7 Failure semantics (S4).**
| event | action |
|---|---|
| solver `run_region` returns `Err`, times out, or its patch fails local I2/I3 | region -> fallback (status `FailedToFallback`, error text in the trace). Its tris budget stays. |
| two FALLBACK-owned regions are now adjacent | **re-merge rule:** they merge into one fallback region (lower id survives, `Merged{into}`); their shared curve is dissolved (its seam vertices are dropped); every other curve keeps its polyline and count (no re-negotiation); the merged region's budget = sum; the fallback (re)runs once on the merged region |
| fallback `Err` / timeout | the whole `regions` step fails: `Error::Module{module, step, region}`; no partial output is written |
| `stitch::check` fails on a seam between a solver region and a fallback region | that solver region goes to the fallback, merge rule, fallback re-runs, stitch again; at most ONE such round per step; a second failure -> typed `Err` |
| `stitch::check` fails on a seam between two fallback regions | impossible after the merge rule (they are one region); if it happens, `Err` (bug) |

**2.4.8 Explain.** `--explain` prints per region: claims with evidence, each claimant's `tris_at(e0)`, winner and
why, allocated budget, negotiated counts per curve, failures and merges. The same data is in `run.json`.

### 2.5 The stitch contract

**2.5.1 Rule.** Curves are discretised once by the router (2.4.5) before any `run_region`. Every patch's boundary
vertices are EXACTLY its curves' seam vertices; `Patch.seam_map` says which patch vertex is which `SeamVertexId`;
positions are copied from `Regions.seam` (bit-equal). Two sides traverse a shared curve in opposite directions.

**2.5.2 Join by ID (counter-example 2).** `stitch.seam` builds the output vertex array as: all seam vertices
(by id), then each patch's interior vertices in region-id order. Patch faces are re-indexed through `seam_map`.
**Nothing is welded by position**, so bit-equal interior vertices of two touching templates stay distinct. If any
patch is `Tri`, `Poly` patches are triangulated by the fixed rule (split each quad on the shorter diagonal; ties ->
the diagonal from the lower local index; n-gons by fan from the lowest index, which only templates' caps produce
and which they avoid by emitting triangles).

**2.5.3 Invariants (checked by `stitch::check` after every `regions` step).**

| # | invariant | check |
|---|---|---|
| I1 | every seam vertex appears in exactly the patches adjacent to its curve (corners: in every adjacent patch) | from `seam_map`s (by id, not by position) |
| I2 | each patch is edge-manifold and its boundary edges are exactly its curves' polyline edges | `topology_report` per patch + boundary-loop trace (`clean::trace_loops`, `clean.rs:1116`) |
| I3 | opposite orientation on shared curves | for each polyline edge (a, b): one patch has a->b, the other b->a |
| I4 | no non-seam patch vertex lies on a curve (no T-junction) | `Bvh::from_segments` (`bvh.rs:129`), tolerance 1e-9 d |
| I5 (global) | no intersection between ANY two patches (not only near curves: counter-example 6) | BVH over the union, triangle-triangle tests between faces of different patches, excluding pairs that share a seam vertex and only touch there |
| I6 | every vertex of the union is vertex-manifold (its link is one cycle) | new pinch count over the union (the `TopologyReport` has none: `halfedge.rs:125-141`) |
| I7 | seam-adjacent faces have min angle >= 5 deg (hard gate; counter-example 5); the share below 15 deg (survey seam rule) is reported as `seam_angle_lt15_share` | per face incident to a seam vertex |
| I8 | each curve's polyline deviates from its `CurveTerm` by <= 0.5 u(b) (survey's 0.5 h in B4 units) | per curve: max distance of polyline edge midpoints to the term |

Union gate: `nonmanifold_edges == 0`, `inconsistent_edges == 0`, I6 pinch count 0, `boundary_edges ==` the kept open
boundary edges of the input.

**2.5.4 The fallback side: pull-back + bridge (S5 default; replaces v01's imprint zipper).** A fallback cannot
place its vertices on a given polyline (surface nets put one vertex per cell). So:
1. Run the fallback on `scope.faces` plus `scope.margin_faces` (margin 2 cells), so its surface overlaps every curve.
2. **Pull back:** delete fallback faces within `k` cells of any of the region's curves (`k = 1.5`, measured in
   fallback cells, never in curve spacings: counter-example 7), by BVH distance to the curve polylines.
3. Trace the trimmed boundary: per region boundary loop there must be exactly ONE trimmed loop facing it
   (detectable failure otherwise: thin parts -> the region is merged with its neighbour per 2.4.7).
4. **Bridge:** triangulate the strip between the trimmed loop and the fixed polyline with the deterministic
   two-polyline strip rule of 3.3 (shortest diagonal; ties to the lower index). The polyline vertices are the seam
   vertices themselves, so the patch boundary is exact by construction.
5. Lock seam vertices + bridge vertices in the fallback's QEM (L5 `locked`), decimate the interior to the budget.
Regularised template vs unregularised fallback (counter-example 7): the seam misfit can reach the guard (about 1 % d);
the pull-back width is therefore `max(1.5 cells, misfit + 1 cell)` with `misfit` = the max distance between the
fixed polyline and the fallback surface, measured before the pull-back.

**2.5.5 Named acceptance tests (lane L10; each a synthetic fixture in `crates/fymesher-core/tests/stitch.rs`).**

| test | fixture | must hold |
|---|---|---|
| ST1 `pinched_region` | annulus region pinched at one vertex; face-label region joined only through a vertex | 2.4.1 splits it; union I6 = 0 pinches |
| ST2 `touching_twins` | two boxes touching face-to-face, templates with bit-equal interior vertices; mirrored instances | join by ID keeps them distinct; nonmanifold_edges 0 |
| ST3 `steinmetz_t_pipe` | equal-radius cylinder T-join (self-touching intersection curve) | curve split at the touch point into a valence-4 corner; I1-I7 hold |
| ST4 `cylinder_rims` | cylinder side grid + two quad caps (multiple of 4) | both rims get the SAME count, a multiple of 4; no transition strip on the side |
| ST5 `short_seam` | a seam shorter than one spacing between a template and the fallback | collapsed to a corner; I7 min angle holds |
| ST6 `open_rim_vs_watertight_fallback` | open template rim (curve side `u32::MAX`) next to a watertight SDF fallback | global I5 detects the crossing away from any curve (red on a check limited to 2 spacings, green after the fix: the fallback is clipped at the open boundary) |
| ST7 `regularised_misfit` | template moved by 0.8 % d (regularised) next to the fallback at cell size 2 % d | pull-back width from the measured misfit in cells; I1-I7 hold; union manifold |

### 2.6 Caching, resume, explain (S3)

- **In memory:** entries keyed by `(Scope, AnalysisKey)`, valid while `on_gen == surface_gen` (no hashing in the
  hot path). Eviction after the last consumer (1.3).
- **On disk (`--cache`):** after each step, `<out>/.cache/<key>.fyma` (header JSON + LE f64 positions + LE u32
  indices; persistable analyses as JSON / LE arrays; `EdgeTable` and `Bvh` are NOT stored and are recomputed).
  `key = FNV(BUILD_ID, prev key, step id, module id, module version, weights hash, canonical params, bound input
  step ids)`, and the key of step 0 also hashes `Asset.input.file_hash` and the `LoadOpts`. Off by default (a 31 M
  snapshot is about 1 GB).
- **`--resume`:** replay, skipping every step whose key file exists; the first changed step and everything after
  runs again. If `BUILD_ID` ends in `+unknown` or `-dirty`, `--resume` refuses (`Error::Recipe`) unless
  `--resume-unsafe`: a bug fix without a version bump must not reuse stale snapshots.
- **`--explain`:** per step one line: id, module, `when` with the values read (or `undefined: ...`), bindings used,
  cache hit/miss, evictions, wall s, faces in/out; for `regions` the table of 2.4.8.
- `fymesher modules --json` feeds the README facts block `<!-- facts:begin modules -->` (L12).

---

## 3. Known-optimal topology templates

### 3.1 What a template is

A `Solver` (`SurfaceOnly`) that takes a fitted, possibly regularised primitive (claim payload) + a triangle budget
and emits a patch whose connectivity is CHOSEN, not inherited. `claim` = "my primitive type covers this region with
fit residual P90 <= the fit gate (3.4)". `estimate` = the analytic chord-rule curve (3.2) + `CurveDemand`s (e.g.
cylinder rims tied, quad caps multiple of 4). `run_region` = build the patch, conform to the region's polylines.

Output form: triangles first (game props); quads where the template is naturally quad.

| term | template | poles | caps / ends | notes |
|---|---|---|---|---|
| box | 6 grids `nx x ny x nz` (1 x 1 x 1 = the 12-tri box) | 8 corners of valence 3 (closed genus-0 quad mesh: sum of (4 - valence) = 8) | - | rounded box: `k` bevel segments per edge; corners = octant of a quad-sphere |
| cylinder | side `n_theta x n_h` (`n_h = 1` on straight sides) | cap-dependent | (a) n-gon strip (`n - 2` tris), (b) fan (centre pole valence n), (c) quad grid cap (`n_theta = 4 m`, quad output only) | default (a) for flat caps <= 24 sides, (b) above, (c) only in quad mode; demands: both rims tied, (c) multiple of 4 |
| cone | side tris to the apex; truncated = cylinder | apex pole valence `n_theta` | base as cylinder caps | |
| sphere | icosphere (tris; FROM MEMORY: geodesic subdivision is the usual near-optimal choice); cube-sphere (quads) | 12 valence-5 / 8 valence-3 | - | UV sphere rejected (2 poles of valence n) |
| torus | `n_major x n_minor` grid | none | - | not in the spike vocabulary yet |
| profile extrusion | profile vertices = line corners + arc segments; one quad strip per profile segment | profile corners only | CDT of the profile polygon (tris); quad caps only for convex / rectilinear profiles | arbitrary quad caps = open (3.5) |
| revolution (lathe) | profile x `n_theta` grid | axis points: fan pole or cap patch | | needs the revolution-axis test (L6) |

### 3.2 Parameters from an error (feeds `estimate`)

Chord error: an arc of radius `r`, angle `theta`, split into `n` segments deviates at most
`e = r (1 - cos(theta / (2 n)))`, so `n(e) = ceil(theta / (2 acos(1 - e / r)))` (for `e < r`; `n >= 3` for a full
circle). Flat faces cost their minimum at any `e`. A template's `ErrCurve` is this rule summed over its terms at a
log-spaced `e` grid (64 points over `[1e-6 d, 0.1 d]`), exact, no fitting. Screen error to world error: one pixel
spans `D * 2 tan(fov/2) / H` world units. The router's equal-error allocation (2.4.4) is the classic equal-error LOD
rule (FROM MEMORY: a standard idea, not one paper).

### 3.3 Trimming where terms intersect

- plane / plane: line segment; plane / cylinder: line, circle or ellipse; plane / sphere, plane / cone: conics: exact.
- cylinder / cylinder, cylinder / sphere, general: space curves, marched numerically (sample one surface's parameter
  domain, Newton on the other's implicit equation), adaptive step by the chord rule. Tangential or self-touching
  intersections (Newton singular) are split per 2.4.1 step 3.
Each curve becomes a `Curve` with its term, discretised once (2.4.5). A template places grid lines along the curve
where the curve is a parameter line; else it stops one row short and fills a **transition strip** (two-polyline
zig-zag by shortest diagonal, ties to the lower index, deterministic; the same rule as the fallback bridge 2.5.4).
Triangle output of trimmed patches is solved (parameter-domain constrained Delaunay; Shewchuk's Triangle licence is
not free for commercial use, FROM MEMORY: so CDT is reimplemented from the textbook). Quad-only trimmed patches with
good flow are open (3.5).

### 3.4 When the primitive deviates from the real surface (units per B4)

Units: `d` = bbox diagonal of the `cleaned` reference; `u(b) = edge_for_faces(A, b)` (`remesh/mod.rs:5`) = the mean
edge length a `b`-triangle mesh of area `A` would have. **No gate uses the median input edge `h`** (it depends on
the input's triangulation: the same shape at 20 k / 200 k / 2 M tris got different gates in v01).

- **Fit gate (claim):** residual of the region's reference samples to the fitted primitive, P90 <= `g_fit`.
  `g_fit` starts at 1e-3 d and is fixed by L6a from the spike set: the spike's accepted terms (`P90 <= 2.5 h` at its
  known `h`) are converted to diag fractions and `g_fit` is set to their 95th percentile, recorded in the L6a
  hand-back and the module's params doc.
- **Scan / artist (fidelity truth):** after `run_region`, vertices are projected onto the `cleaned` ref (closest
  point with normal agreement, as `close.rs:12-13`), then fixed-connectivity refit (Hoppe 1993: `refit_tri.rs` (L5b) for Tri patches, `quad/refit.rs` for Poly patches;
  a NEW face-id sampler is used, never a changed `sample_surface`, 0). Gate on the tessellated patch: P90 distance
  to the reference <= chord error at the allocated budget + 0.25 `u(b_r)`. Fail -> region to the fallback (2.4.7).
- **Generated (design truth):** no projection (it would put the generator's wobble back). Keep the regularised
  primitive. Guard per B4/B5 (5.4): the EXCESS deviation over the unregularised arm at the same budget, two-sided,
  above the degrader's injected jitter. Fail -> the regulariser's snap for that term is undone; if the unsnapped term
  fails the fit gate, the region goes to the fallback.

### 3.5 Solved vs open

| part | state |
|---|---|
| fitting planes, spheres, cylinders, cones, tori to points (RANSAC, Schnabel/Wahl/Klein 2007, FROM MEMORY) | solved |
| segmentation into primitive regions on clean CAD-like meshes | solved enough on clean input; on rounded / noisy generated meshes the spike shows it is THE weak point (`STRUCTURE_SPIKE_v02.md` "Search cost") |
| inverse CSG (InverseCSG 2018; evolutionary CSG, Fayolle & Pasko 2016, Friedrich et al. 2019: FROM MEMORY) | research-grade; the spike's beam search reaches the exhaustive optimum on its set |
| tessellating a known primitive to an error bound | solved |
| triangulating trimmed patches | solved for triangles |
| quad-only meshing of trimmed / arbitrary caps with good flow | open (QuadWild PAPERS #5, Dual Loops #29, motorcycle graphs #30 are closest) |
| hidden extents of add terms | not identifiable from the volume (spike verdict a): a convention |
| fillets / drafts as terms | vocabulary gap |

---

## 4. The voxel fallback

### 4.1 What it is

`voxel.remesh` (`Fallback`, classes `[Any]`, `SurfaceOnly`, `Determinism::Exact`, `Cost::Light`): **signed
distance from the `cleaned` ref -> iso-surface -> projection -> QEM to the budget -> refit**, on a region (+ margin) or the
whole asset. The same core, without regions, is the `vc_ours` baseline (L4a), so the fallback and the baseline share
code.

1. **Sign:** winding number from signed crossings of +z rays (the spike's method, `STRUCTURE_SPIKE_v02.md`
   "Objective": counts a nested double shell once and leaves the cavity shell empty); generalised / fast winding
   number (PAPERS #26, #27, on our BVH) for open or leaky inputs.
2. **Distance:** unsigned distance by `Bvh::closest` (`bvh.rs:261`) in a narrow band (|d| < 3 cells); sign only
   outside.
3. **Extraction:** surface nets first (one vertex per cell; manifold on a well-composed grid, the repo already does
   well-composition, `close.rs:10-11`); a DC-style QEF vertex (closest points + normals of the input, clamped to the
   cell) as a switch for sharp cells (L5), falling back to the surface-nets vertex where the QEF vertex folds a face.
   Alternatives (MC 1987, DC 2002, manifold DC 2007, DMC 2004: FROM MEMORY) are catalogue rows.
4. **Project** onto the `cleaned` ref where close and normal-consistent; keep the voxel position over filled gaps.
5. **Decimate** with QEM (`decimate.rs:149`) to the budget: crease planes from a bound `Features` slot, seam and
   bridge vertices locked through the `locked` field that **L5 adds to `DecimateParams`** (L4a uses `decimate`
   read-only; one owner, 6.2).
6. **Refit** (survey S15, first-10 #3): fixed-connectivity triangle refit onto the `cleaned` ref (Hoppe 1993), `refit_tri.rs` (lane L5b); `quad/refit.rs` is quads only and is not changed.

### 4.2 Estimate (M2)

The fallback's `ErrCurve` on a region: run steps 1-4 at the cell size of the region's provisional budget `b_r = budget.tris x area_r / area_total` (4.3), then
one QEM pass down to `min_tris` (= 4 x the number of region boundary loops, or 12 for a closed region) recording
`(sqrt(max quadric error so far), faces)` after every collapse; the monotone envelope of that trace is the curve.
The QEM error is a squared plane distance, so `sqrt` approximates the deviation; L5 reports predicted vs measured
`haus_vis` per region (rank correlation) so a bad model is visible. Demands: `multiple_of: 1`, no ties.

### 4.3 Resolution from the budget

Surface nets give about `2 A / s^2` triangles (`A` = area, `s` = cell size). QEM keeps quality when it starts from
`k` x the budget (`k` = 4-10), so `s = sqrt(2 A / (k b))`, clamped to `[0.25 %, 2 %]` of the longest side. The ladder
(3 rungs around `s`: x0.5, x1, x2) is the bench sweep; the pick rule is the visible-metric rule of 5.5, not the project’s
raking MAD (we have no renderer) (`docs/research/SOURCES_GAME_PROPS_v01.md` §3.1 "Voxel-size ladder").

### 4.4 Sharp features, thin parts

- Sharp edges: QEF switch + crease planes (`decimate.rs:25-29`).
- Region seams: pull-back + bridge (2.5.4), locked in QEM.
- Thin parts below 2 cells vanish or fuse (SOURCES_GAME_PROPS table "thin parts vanish/fuse"): the fallback reports
  `thin_loss_area_share` (reference area farther than 1 cell from the output, weighted by the reference's
  visibility) so the router or the recipe can refine `s` or flag the item.
- Thin-shell rule (survey 0b): where the local thickness p50 < 2 cells (measure `thickness_p50_cells`, 2.3), the region is NOT voxelised (a voxel remesh of an open sheet inflates into a slab, SOURCES_GAME_PROPS §1.5.9): it is kept as a one-sided sheet, cleaned, and QEM'd with its boundary locked.

### 4.5 Memory at 2 M input triangles (estimate; measured in L4a)

- Mesh + flat BVH: the 2.6 M double shell's visibility run peaked at 389,596 kB (`docs/perf/visibility_devbox_20261205.csv:19`).
- Dense grid at 0.5 % (200^3 = 8 M nodes): sign bits 1 MB, f32 distances 32 MB; at 0.25 % (400^3): 256 MB dense;
  narrow-band bricks bring it to about `6 A / s^2` nodes (tens of MB).
- Target: < 1 GB peak at 2 M tris at 0.25 %; dense grid first, bricks only if the measurement misses.

---
## 5. The benchmark ("nothing is implemented without a number")

### 5.1 Layout and CSV

```
scripts/bench/                 (FYM-B0 already adds fetch_models.py, models.json, census/ on its branch)
  gen/          synthetic generators (numpy; deterministic seeds; >= 40 shapes per class)   L3
    degrade.py  the Addendum-3 degrader; reads degrader_calibration.json when present        L3 / L14
  manifest/     set manifests: items, multi-labels, truth type, shape_id (committed)        L3
  run.py        arms x items x budgets, each under timeout + prlimit + /usr/bin/time -v, sequential   L2b
  baselines/    qem, vclust, vc_ours (core example binary until L4b), optional Blender arms (orch-res blender)  L2b
  score.py      calls `fymesher bench-score` and writes CSV rows                             L2b
docs/bench/*.csv  committed results (NOT docs/perf/: its renderer needs x0/xn peak rows, refresh_facts.py:398-403)
```

Private data (scans, Megascans, UE packs, game-derived meshes) stays under `~/.cache/fymesher-bench/private`, listed
only in the untracked `models.local.json`; committed CSVs name private items by an opaque slug only, and tracked docs
carry no private file names (GOALS 2026-12-06).

CSV (provenance `#` lines as in `docs/perf`, parsed like `_read_perf`, `refresh_facts.py:351`), columns:

```
set,item,shape_id,labels,provenance,truth,budget,arm,module_version,rc,tris_out,
mean_vis,haus_vis,mean_all,haus_all,normal_dev_vis_deg,normal_dev_vis_p95_deg,
sil_iou_mean,sil_iou_min,sil_contour_px_mean,sil_contour_px_max,hidden_tri_share,
manifold,watertight,pinch_vertices,components_out,quad_share,singularities,
bake_miss_share,bake_wrong_share,bake_normal_err_deg,bake_calibrated,
claimed_vis_area_share,false_claim_vis_area_share,pred_err,
dev_out_p99,dev_out_max,dev_in_p99,dev_in_max,excess_out_max,excess_in_max,guard,degrader_calibrated,
wall_s,peak_kb
```

All distances are divided by `d` (the reference's bbox diagonal). `labels` = `;`-joined multi-labels (5.2). `truth`
in {`input`, `design`, `generated-no-truth`, `pro-lod`} (5.4). `rc != 0`, NaN outputs or 0 faces still produce a
row (metrics `NaN`, `rc` set), never a crash (L2a).

### 5.2 Inputs and classes (S7: multi-label, aligned with FYM-B0)

Every item carries: `labels.geometry` (subset of planar-hard-surface, revolution-round, extrusion,
cad-sharp-features, organic, thin-shell, mixed-assembly), `labels.condition` (subset of double-shell-generated,
raw-soup, scan), a `provenance`, a `truth` type and a `shape_id` (the distinct-shape unit for statistics: a
generator family + seed; rounding / noise / size / budget variants of one shape share it). These are exactly the 11
FYM-B0 classes (`models.json` `classes`) minus `reference-game-topology`, which is a REFERENCE class, plus the
backlog classes below. A module is "in class" on an item when one of its `ModuleInfo.classes` is among the item's
labels.

| source | classes | truth | count / status |
|---|---|---|---|
| synthetic generators (L3): spike objects ported + parametric families with random proportions (box assemblies, lathe profiles, extrusions, tori, noise-displaced spheres, open sheets, thin-walled boxes, CSG assemblies, double shells) | all geometry classes + double-shell-generated | `input` (clean) or `design` (degraded) | **>= 40 distinct shapes per class**, sizes 20 k / 200 k for quality runs (2 M only for memory rows) |
| FYM-B0 public set (experiment `B0`, `scripts/bench/models.json`) | 11 classes (organic 30, mixed-assembly 24, scan 21, revolution-round 20, planar-hard-surface 19, cad-sharp-features 18, thin-shell 18, reference-game-topology 17, double-shell-generated 17, raw-soup 13, extrusion 13 labels) | `input` | 120 models; too few per class for a module gate alone: they are the "real" rows next to the synthetic N |
| private photogrammetry archive (FYM-B0 addendum; ~30 selected scans) | scan (+ geometry labels by hand) | `input` (fidelity) | private; the scans class |
| Megascans raw + professional LOD pairs (BACKLOG FYM-B0b; e.g. a boat: raw 1,001,266 faces vs pro LOD 3,198) | `scan-raw-with-pro-answer` (reference) | `pro-lod` | 2 pairs today; the folder is rescanned at run time |
| UE packs (FYM-B0c) + Megascans LODs + B0 public kits | `reference-game-topology` (reference) | none (statistics) | topology statistics: tris, quad share, valence spread, hidden share, feature density |
| real generated meshes (TRELLIS-class outputs; FYM-B0b `generated-raw`, `crafted-game-output`) | double-shell-generated + geometry labels | `generated-no-truth` | rows only under the B5 guard; game-derived copies are included as the secondary "crafted" class (owner 2026-12-06, read-only, never named in tracked files); the professional reference class comes from UE packs and raw + LOD pairs (D, Q4) |

**The professional-LOD reference class.** For a raw + pro-LOD pair, the budget is THEIR LOD's triangle count `b_pro`;
arm `pro_lod` is their LOD as a fixed arm; every arm (ours, baselines, `pro_lod`) is measured against the RAW with
the same metrics and the RAW's visibility. "Compare our output at THEIR triangle count against their LOD, both
measured to the raw." The class reports ratios ours / `pro_lod`; it is info-only (not a module gate) until it has
>= 40 pairs. B0 finding F4 (hand-made props with 0.4-38 % never-seen area, buried caps) means hidden share is NOT a
defect signal on reference props without a visual check.

### 5.3 Metrics (Rust, `fymesher bench-score <ref> <cand> [--design <mesh>] --json`, lane L2a)

| metric | definition (B3, B4) | exists? |
|---|---|---|
| sampler | new `metrics::sample_surface_faces(m, n, seed) -> Vec<(V3, u32 face)>` (area-uniform); `quad::refit::sample_surface` (`quad/refit.rs:72`) is NOT changed (route A uses it, `quad/mod.rs:575, 580, 846`) | new |
| reference visibility `w` | `face_visibility` of the REFERENCE (`visibility.rs:259`, default params), computed once per item; a reference sample gets its face's score; a CANDIDATE sample gets the score of its closest reference face (`Hit.prim`, `bvh.rs:87`). The candidate's own visibility is never used (it would let a module push error into faces it hides) | function exists |
| `mean_vis` | weighted: sum(w dist) / sum(w) per direction, the two directions averaged | new |
| `haus_vis` | thresholded: max dist over samples with `w >= 0.05` (`HIDDEN_THRESHOLDS[1]`, `visibility.rs:361`) | new |
| `mean_all`, `haus_all` | unweighted two-sided | `dense_distance` (`metrics.rs:153`), with `metrics.rs:141` switched to `total_cmp` |
| `normal_dev_vis` | angle between candidate face normal at a sample and the reference face normal at its closest point; weighted mean and weighted p95 by `w` | new |
| silhouette | orthographic coverage masks (W = 512) for **32 unique directions** = one of each antipodal pair of `view_directions` (`visibility.rs:174`, `dirs = 64`; antipodes give identical masks); the pixel frame comes from the REFERENCE bbox (same frame for every arm); `sil_iou_mean/min` | new rasteriser |
| silhouette contour | per view, symmetric chamfer distance (px) between the two masks' boundary pixels; `sil_contour_px_mean/max` (catches thin parts that barely move IoU: the ladder's known failure) | new |
| bake proxy | like a baker: per candidate sample, the INTERPOLATED vertex normal `n` (area-weighted, split at candidate edges > 60 deg = smoothing groups); start at `p + c n` with cage `c = 0.02 d` (the project’s bake cage, `docs/m6/BENCH_v02.md` "Bake line"); cast along `-n` to the reference (`Bvh::first_hit`, `bvh.rs:565`) within `[0, 2c]`, take the first hit. `bake_miss_share` = no hit; `bake_wrong_share` = hit normal > 60 deg from the reference normal at the closest point of `p` (wrong sheet); `bake_normal_err_deg` = mean angle on correct hits. **Calibrated once** against a Blender bake (`orch-res run blender --`) on >= 10 small items x all arms: Spearman rank correlation >= 0.8 -> `bake_calibrated = true`; until then the columns are reported as uncalibrated | new |
| topology | manifold / watertight / components (`topology_report`); `pinch_vertices` (new, I6) | partly |
| quad share, singularities | `valence_stats` (`quad/mod.rs:487`) | yes |
| `hidden_tri_share` | `hidden_share(out)` never-seen count share (`visibility.rs:429`) | yes |
| claims | `claimed_vis_area_share` (claimed area weighted by `w`), `false_claim_vis_area_share`, `pred_err` (the router's predicted error, for the prediction check) | from `run.json` |
| deviation from input | `dev_out_*` = candidate -> input (P99, max; invented shape); `dev_in_*` = input -> candidate over input samples with `w >= 0.05` (deleted VISIBLE features); `excess_*` = minus the unregularised arm at the same budget (5.4) | new combination |
| wall, peak RSS | `/usr/bin/time -v` | method exists |

Raking-light MAD needs a renderer; visible normal deviation is its geometric stand-in. Colour MAD needs a real bake:
out of scope until a baker exists (`docs/ROADMAP.md` parking lot "Own CPU bake").

### 5.4 Truth types, units and guards (B4, B5)

- **Units:** `d` and `u(b)` only (3.4). No metric or gate uses the median input edge.
- `input` (scans, artist, raw soups, public models, clean synthetic): metrics against the input (fidelity).
- `design` (synthetic degraded): metrics against the CLEAN design mesh; guard below.
- `generated-no-truth` (real generated meshes): metrics against the input are reported but a "win" there needs the
  guard; no design metrics exist.
- `pro-lod`: metrics against the raw (5.2).
- **Two-sided deviation guard (B5) with EXCESS semantics (B4)** on `design` and `generated-no-truth` items, for any
  arm that regularises (moves the surface on purpose): `excess_out_max = dev_out_max(arm) - dev_out_max(unreg)`,
  `excess_in_max = dev_in_max(arm) - dev_in_max(unreg)`, where `unreg` = the same recipe without the regulariser, at
  the same budget. Guard: `excess_out_max <= g` AND `excess_in_max <= g` (and the P99 excesses <= g / 3), with
  `g = max(1.5 x delta_inj, 0.005 d)`; `delta_inj` = the degrader's max injected displacement for that item (from its
  log) on synthetic items, the calibrated P95 jitter (L14) on real generated items. **Until L14 lands, real
  generated items use `g = 0.01 d` and every such row has `degrader_calibrated = false`, `guard = uncalibrated`.**
  (v01's 2 deg rotation of a 0.3 d part moves its far end about 1 % d, so `g = 1.5 x delta_inj` sits above it: a
  correct snap back is not rejected.)

### 5.5 Win rule, abstain rule, router rule (B1, B2)

Arms at budgets `{100, 500, 2000, 5000}` (the M6 game range 96-5,000 tris; survey Corrections 3) (output tris `<= 1.02 x` budget). `best_C(b)` = the best baseline arm per item
per metric (`qem`, `vclust`, `vc_ours`; `vc_ours` is in the table from L4a on, Blender arms optional).

**Module win on class C (B1: through the router, on ALL in-class items):** for every in-class item the bench runs
`R+M` (the router recipe with module M enabled), `R-M` (the same recipe without M: fallback + other solvers) and the
baselines. Per item and budget, `r = mean_vis(R+M) / min(mean_vis(R-M), mean_vis(best_C))`. Per distinct shape `s`,
`score_s` = median of `log r` over its variants (budgets x rounding x noise x size). Then:
1. **N:** >= 40 distinct shapes in C (B2).
2. **Coverage:** claimed visible-area share (by the reference's `w`) has median >= 0.5 over the shapes and >= 0.2 on
   >= 80 % of them (a module cannot win by claiming only the easy regions).
3. **Win share:** >= 70 % of shapes with `score_s < log 0.95`; shapes with `|score_s| < log 1.01` (noise floor) count
   as ties and are dropped from the test.
4. **Statistics (named):** one-sided exact binomial **sign test** on the non-tied shapes, H0: P(win) <= 0.5,
   p < 0.05 (N about 37 gives power 0.8 at a true 70 %); plus a paired **bootstrap** (10,000 resamples over shapes,
   seed 0) 95 % CI of the median `score_s` that lies entirely below 0. Both are in the acceptance test.
5. **Never much worse:** no shape whose any variant has `mean_vis` or `haus_vis` > 1.10 x the comparator,
   `sil_iou_min` < comparator - 0.01, or `sil_contour_px_max` > comparator + 1 px. (0 failures in N = 40 bounds the
   failure rate at 3/40 = 7.5 % with 95 % confidence, rule of three: stated in the summary.)
6. Manifold / watertight / `pinch_vertices` never worse than the best baseline on the same item.
7. On `design` / `generated-no-truth` items: the 5.4 guard holds.
8. **Prediction check:** Spearman correlation between `pred_err` and the measured `haus_vis` per region >= 0.6
   (an over-promising `estimate` would otherwise win the ranking 2.4.3).

Margins (5 %, 70 %, 10 %, 0.01, 1 px, 0.5 / 0.2) are starting values (owner may change; reversible).

**Module abstains (outside C):** >= 60 distinct out-of-class shapes (B2). A false-claim item = the module's claims
cover > 2 % of the item's visible area that is not its class or fails the truth fidelity. Gate: the
**Clopper-Pearson** one-sided 95 % upper bound of the false-claim rate <= 5 % (0 of 60 gives 4.9 %; 1 false claim
needs N >= 93), AND `R+M` is not worse than `R-M` on any out-of-class item beyond the noise floor (the dense sampler's
seed-to-seed spread, 3 seeds, stored per item).

**Whole-asset modules of class `Any` or a condition class** (e.g. L5's visibility-weighted QEM, which claims no
regions): judged as arms against the best baseline on the classes they declare with rules 1, 3-7, and "do no harm"
(never worse beyond noise) on all other classes.

**Router (full mixed set):** the hybrid recipe is (1) never worse than the fallback-only recipe on any item beyond
the noise floor, and (2) better (rule 3's 5 %, with the sign test) on >= 70 % of the items where some module claims
>= 20 % of the visible area.

**Acceptance test per module (lane template):** `scripts/bench/manifest/<module>.json` names its class set and
out-of-class set; `run.py --module <id>` writes `docs/bench/<module>_<date>.csv`; a pytest checks rules 1-8 and the
abstain gate on that CSV. A CSV that does not pass cannot back a catalogue row with status `implemented` (7).

### 5.6 The degrader and its calibration (L3, L14)

Degrader (L3): clean design (program JSON + exact mesh) -> degraded mesh + a log of every injection: relation jitter
(part rotation, radius scale, coaxial offset, broken equal spacing), lumpy rounding, wobble on straight edges and
circles, fused parts, double shells (inner copy at 0.97), hidden junk, then a voxel remesh at a TRELLIS-like grid (768
over the longest side; `SOURCES_GAME_PROPS_v01.md` §1.5 item 9). Magnitudes start as INVENTED defaults and every row says
`degrader_calibrated = false`.

Calibration (L14): `scripts/bench/gen/calibrate.py` measures, on every mesh listed in `models.local.json` with
provenance `generated` (any generated mesh the owner drops into the private bench dir; game-derived copies included,
owner 2026-12-06), the generator's artefact statistics: plane-normal spread inside near-planar proxies, hoop
axis / radius residuals of near-cylinders, straight-edge wobble spectrum, rounding-radius variation, double-wall
offset. It writes `scripts/bench/gen/degrader_calibration.json` (quantiles only, no file names, committed); the
degrader samples from it and sets `degrader_calibrated = true`. Until then design-truth results are labelled
"degrader uncalibrated" everywhere they are quoted.

### 5.7 Baselines

| arm | what | notes |
|---|---|---|
| `qem` | `fymesher decimate --target-faces N` (`decimate.rs:149`) | stalls on open / high-genus props (M6: `docs/status/M6.md` §M6.2): the stall is a measured result |
| `vclust` | vertex clustering (Rossignac & Borrel 1993, FROM MEMORY) with the QEM-optimal representative per cell | L2b, small |
| `vc_ours` | voxel + QEM ladder (2 / 1 / 0.5 % of the longest side; pick by the 5.5 visible rule with a silhouette-IoU guard of best - 0.01; stall guard > 1.02 x budget -> second pass; drop islands < 0.1 % area up to 2 % total) (`SOURCES_GAME_PROPS_v01.md` §3.1). Built from L4a's core: labelled `vc_ours`, never "the project’s lane" | from L4a |
| `vc_ours+vis` | `vc_ours` with L5's visibility weights | the first claimable result (Q3) |
| `vc_ours+refit` | `vc_ours` + L5b tri refit | survey first-10 #3 |
| `lato2` | LATO.2 learned retopology (catalogue G01; MIT code + weights, ~8 GB VRAM, 200-5,000 vertices) as an external `Cost::Gpu` arm | optional; GPU box off-hours via the bench; organic class |
| `pro_lod` | the professional LOD of a raw + LOD pair (5.2) | reference class only |
| `blender_*` | voxel / decimate / quadriflow via `orch-res run blender --` | optional, small sets only |
| `meshopt` | meshoptimizer simplifier | MIT/Apache per crates.io metadata (`docs/PAPERS.md`, not a LICENSE read), not in `Cargo.lock`, compiles C++: optional, bench-only crate or Python package (open owner question carried from v01) |
| `quad_a` | current route A | quad rows only |

---

## 6. Build order

### 6.1 Lanes (corrected table; `||` = can run in parallel)

| lane | what | files it may touch (plus, for every lane, the generated README facts blocks and the docs/perf or docs/bench CSV it adds; everything else is off limits) | acceptance | size | after |
|---|---|---|---|---|---|
| **L0** | this design (docs only) | `docs/design/ROUTER_v02.md`, `ROUTER_v02_summary.md`, the superseded line in `ROUTER_v01*.md` | reviewer PASS | S | - |
| **L1a** | golden capture + legacy RSS baseline (1.5) | NEW `crates/fymesher-cli/tests/legacy_golden.rs`, NEW `crates/fymesher-cli/tests/golden/{legacy_v1,legacy_rss_ds_ico8}.json`; README facts block (`--write`) | green on main; red on a 1-line change; fixtures include guides with a symmetry plane, `symmetry_mode=half`, `quad --work`, `remesh --guides`, `features --params`, `visibility --weld > 0`, `guide-check`, `mirror-asym` | S | - |
| **L1b-1** | types only (1.2, with SF1-SF8 applied): Asset (Arc surface), Regions, Module, Report, Registry, loader / writer traits, Error variants, BUILD_ID; generic tests on dummy modules (identity Transform, dummy Solver / Fallback / Segment / Stitch for the kind contract; L9's 2-region test needs the Segment). `Asset::load` is declared and returns `Err(Unsupported("Asset::load: lands in L1b-2"))` until L1b-2 provides `io::load_checked` | NEW `core/src/{asset,regions,module,registry}.rs`, NEW `core/src/modules/mod.rs`, NEW `core/build.rs`, NEW `core/tests/modules.rs`; `core/src/lib.rs` (mod lines + Error variants only); README facts | compiles; registry tests green on the dummies; no stage moved; goldens green | S-M | L0, L1a |
| **L1b-2** | move CLI-side logic into core functions (0.1): `io::load_checked` + `io::validate` + `Weld`, `drivers::{decimate, remesh_budgeted, field_chain, visibility_checked, quad::run_route_a}`; the base loaders (`obj`, `gltf`) and writers (`obj`, `glb`) in the registry and the `Asset::load` body; CLI calls them. Route B is PARKED (W2): its CLI code stays as it is | `core/src/io.rs` (load_checked, validate only), `core/src/asset.rs` (`Asset::load` body only), `core/src/registry.rs` (lines: loaders `obj`, `gltf`; writers `obj`, `glb`), NEW `core/src/drivers/*.rs`, `crates/fymesher-cli/src/main.rs` (bodies only), `core/src/lib.rs` (`drivers` line) | goldens unchanged; RSS within +3 % per subcommand on ds_ico8 | M | L1a, L1b-1 |
| **L1b-3** | wrap clean / features / pinch split / decimate / work / visibility / metrics; LINEAR executor with bindings (M3), refs + liveness eviction (M4), in-memory cache; `fymesher modules`, `fymesher run`, `fymesher recipes` | NEW `core/src/modules/{clean,features,topo,decimate,visibility,metrics}.rs`, NEW `core/src/router/{mod,recipe,exec,bind,live}.rs`, NEW `core/recipes/*.json`; `registry.rs` (lines); `modules/mod.rs` (lines); `lib.rs` (`router` line); `main.rs` (3 subcommands); `cli/tests/legacy_golden.rs` (second test); README facts | `run builtin:*` == golden hashes; binding + eviction unit tests; pipeline peak RSS <= legacy + 3 % (`docs/perf/router_rss_<date>.csv`, x0 legacy / xn router) | M | L1b-2 |
| **L1b-4** | wrap remesh tri and quad route A (`drivers::quad` over `quad_remesh_guided`); writers `quad.lod_dir`, `glb.visibility`. Route B is not wrapped (PARKED, W2) | NEW `core/src/modules/{remesh,quad}.rs`; `registry.rs` (lines); `modules/mod.rs` (lines); `crates/fymesher-cli/tests/legacy_golden.rs` (its cases); recipes | same as L1b-3, incl. the symmetry / half fixtures | M | L1b-3 |
| **L2a** | `bench-score` (5.3): face-id sampler, reference-visibility weighting, normal deviation, 32-view silhouette + contour, bake proxy, `total_cmp` fix, NaN / empty arm -> row | `core/src/metrics.rs` (EXCLUSIVE owner), NEW `core/tests/bench_metrics.rs`, NEW `cli/src/bench_score.rs`, `main.rs` (one `Cmd` variant + one dispatch line, rebased after L1b-2) | metric unit tests (axis-view silhouette of a cube = exact square; identical meshes -> 0 normal deviation, 0 bake miss; NaN / 0-face candidate -> a row, no panic) | M | code `||` L1b; merges after L1b-2 |
| **L2b** | `run.py`, `score.py`, baselines `qem`, `vclust` (+ Blender optional) | NEW `scripts/bench/{run,score}.py`, NEW `scripts/bench/baselines/**`, NEW `scripts/bench/tests/**` | byte-equal CSV on rerun (minus wall / peak) | S | L2a |
| **L3** | generators (>= 40 shapes / class + >= 60 out-of-class controls), multi-label manifests (5.2), degrader with `degrader_calibrated = false` | NEW `scripts/bench/gen/**`, NEW `scripts/bench/manifest/**`, tests | seeds deterministic; spike objects reproduce the spike's GT programs; degrader log matches the injection | M | `||` L1b |
| **L4a** | voxel core (sign + narrow-band SDF + surface nets + QEM) and the `vc_ours` ladder as plain functions; a cargo example as the bench entry (no CLI line) | NEW `core/src/voxel/{mod,sdf,extract,ladder}.rs`, NEW `core/examples/vc_ours.rs`; `lib.rs` (`voxel` line); uses `decimate` READ-ONLY | manifold + watertight on synthetic; double shell -> one shell; < 1 GB peak at 2 M tris (`docs/perf/voxel_<date>.csv`, x0 = `decimate` to the same budget, xn = `vc_ours`) | M | `||` L1b |
| **L5** | QEM: per-face visibility weights + locked-vertex set (owns `DecimateParams`: fields `face_weights: Option<Vec<f32>>`, `locked: Option<Vec<bool>>`, default `None` = byte-identical; every constructor already uses `..Default::default()`) + QEF sharp switch in L4a's extraction | `core/src/decimate.rs` (EXCLUSIVE owner of `DecimateParams`), `core/src/voxel/extract.rs`, `core/examples/vc_ours.rs`; `docs/bench/*` | goldens unchanged with the fields `None`; `vc_ours+vis` wins vs best baseline (incl. `vc_ours`) on double-shell-generated + mixed-assembly per 5.5 (rules 1, 3-7, do-no-harm elsewhere) | M | L4a, L2b |
| **L5b** | tri refit (survey S15, first-10 #3): fixed-connectivity tri refit onto `cleaned` (Hoppe 1993). `quad/refit.rs` is quads only and stays unchanged | NEW `core/src/refit_tri.rs`, `core/src/lib.rs` (1 line), `core/examples/vc_ours.rs` | median `sil_iou_mean` gain >= +0.002 (0.2 pt) vs `vc_ours` without refit, 0 flipped faces, no class worse by > 0.005 | S | L5 (serial on `vc_ours.rs`) |
| **L13** | PLY / STL loaders via the loader registry + FYM-B0 findings F1 (gltf without textures), F2 (texture-only `extensionsRequired`), F3 (dropped-degenerate count) (BACKLOG FYM-L13) | NEW `core/src/io_ply.rs`, NEW `core/src/io_stl.rs`, `core/src/io.rs` (gltf path for F1 / F2), `registry.rs` (loader lines), `lib.rs` (2 mod lines), tests | round-trip + malformed tests; B0 repro files load | S | L1b-2 |
| **L14** | degrader calibration (5.6) | NEW `scripts/bench/gen/calibrate.py`, NEW `scripts/bench/gen/degrader_calibration.json`, tests | magnitudes come from measurements; rows flip to `degrader_calibrated = true` | S-M | L3; generated meshes in the private bench dir |
| **L6a** | structure: segmentation + primitives + occupancy; `g_fit` calibration (3.4) | NEW `core/src/structure/{mod,segment,loops,primitives,occupancy}.rs`, NEW `core/src/modules/{structure,segment}.rs`; `modules/mod.rs` (lines); `lib.rs` (`structure` line); `registry.rs` lines | per-term fits on the spike objects match the spike's; `g_fit` recorded | M | L1b-1, L3 |
| **L6b** | structure: hypotheses + beam search | NEW `core/src/structure/{hypotheses,search}.rs`; `structure/mod.rs` (line) | >= 48/55 exact programs at lambda 0.01; 0 accepted terms on the stones; taper rejected by the draft gate (`STRUCTURE_SPIKE_v02.md`) | M | L6a |
| **L6c** | structure: curve terms (MDL) + guide export | NEW `core/src/structure/{curves,guides}.rs`; `structure/mod.rs` (line) | all guide files pass `validate-guides` | M | L6a |
| **L9** | regions execution (2.4), conditions (2.2), `choose` / `when`, explain, budget allocation (M2), count negotiation (S5), failure semantics (S4), disk cache + resume (S3) | NEW `core/src/router/{cond,regions,alloc,negotiate,cache,explain}.rs`; `router/exec.rs` (after L1b-3) | condition tests incl. the UNDEF table; 2-region run with L1b-1's dummy solver + fallback whose explain names every claim; bisection test (monotone curves; infeasible -> typed error); negotiation tests (ties, lcm); failure-table tests; resume skips unchanged steps, refuses on a dirty BUILD_ID | M | L1b-3 |
| **L7** | relation regularisation (6.3), units per B4 | NEW `core/src/structure/relations.rs`, NEW `core/src/modules/regularise.rs`; `registry.rs` line; `modules/mod.rs` line | on degrader output: angle error to the clean design < 0.5 deg, radius error < 1 %, injected relations recovered >= 90 %, false snaps <= 5 % (designs with real 2-3 deg differences keep them), 5.4 guard holds (`mean_vis` vs unregularised moves to L11) | M | L6a-c, L14 (with L3 only: labelled uncalibrated) |
| **L8** | templates box / cylinder / extrusion (section 3) with `estimate` + count demands | NEW `core/src/template/{mod,box,cylinder,extrusion,cdt,chord,strip}.rs`, NEW `core/src/modules/template_*.rs`; `lib.rs` (`template` line); `registry.rs` lines; `modules/mod.rs` lines | unit: chord-rule counts, `CurveDemand` ties / multiples, pole counts per 3.1, patch boundary == polylines bit-exact, `ErrCurve` monotone (the per-class win through the router moves to L11) | M each | L6a-c, L9 |
| **L8r** | revolution (survey first-10 #10): revolution-axis test (P04 line-complex fit) + lathe template (T03) + caps (T02) | NEW `core/src/template/lathe.rs`, NEW `core/src/structure/axis.rs`, NEW `core/src/modules/template_lathe.rs`; `registry.rs`, `modules/mod.rs`, `template/mod.rs`, `structure/mod.rs` (lines) | as L8; the class win moves to L11 | M | L8 |
| **L4b** | voxel region mode (`Fallback`) + pull-back / bridge (2.5.4) + whole-asset `voxel.vc_ours` Transform wrapper | NEW `core/src/voxel/{region,bridge}.rs`, `voxel/mod.rs` (line), NEW `core/src/modules/voxel_remesh.rs`; `registry.rs` lines; `modules/mod.rs` lines | own patches on a hand-built 2-region `Regions` fixture (L1b-1 dummy solver): I2 boundary == polylines bit-exact, I3, I7; the pull-back loop count is checked (thin part -> detectable failure). ST6 / ST7 move to L10 | M | L4a, L5, L9 |
| **L10** | `stitch.seam` (join by ID) + `stitch::check(regions, patches, union) -> Report` (I1-I8, global I5; a core function, P8) | NEW `core/src/stitch/{mod,join,check}.rs`, NEW `core/src/modules/stitch.rs`, `modules/mod.rs` (line), NEW `core/tests/stitch.rs`; `lib.rs` (`stitch` line); `registry.rs` lines | ST1-ST7 green in full (incl. the ST6 / ST7 fallback side); ST6 shown red with an I5 limited to 2 spacings | M | L8, L4b |
| **L11** | hybrid recipe end to end | NEW `core/recipes/hybrid_v1.json`, NEW `scripts/bench/manifest/hybrid.json`, `docs/bench/*` | router rule on the mixed set (5.5); per-class win of each L8 / L8r template through the router (B1), then the router rule; design-truth `mean_vis` of L7 vs unregularised | M | all above |
| **L12** | facts blocks `modules` and `bench`; extend `scripts/docs/catalogue.py --check`: a row with `module` set must match a `fymesher modules --json` id (once L1b-3 lands); a `bench` link must point to a CSV that passed 5.5 (the catalogue itself landed as L12a, d231c8c) | `scripts/docs/catalogue.py`, `python/fymesher_py_tests/test_catalogue.py`, `scripts/docs/refresh_facts.py` (EXCLUSIVE owner), `docs/CATALOGUE.{json,md}` | `--check` green; a module row naming an unknown id fails; a bench CSV with a missing column fails `--check` | S | facts blocks after L1b-3 (modules) and L2b (bench) |

**Parallel tracks.** Now: L1a, L1b-1, L2a (code), L3, L4a (the catalogue landed as L12a; L12 now only adds the facts blocks and checks), L14 waits for L3. After L1b-1 / L1a:
L1b-2; after it L1b-3 -> L1b-4, L13, L2a merges. Quality track (Q3): L4a -> L5 (with L2b) gives the first number; L5b (tri refit) follows L5 serially on `vc_ours.rs`; L8r (revolution) follows L8.
Structure chain after: L6a -> L6b / L6c -> L7; L9 after L1b-3; L8 after L6 + L9; L4b after L5 + L9; L10; L11.

### 6.2 Shared-file ownership (no two parallel lanes edit the same lines)

| file / item | owner(s) and what exactly |
|---|---|
| `DecimateParams` + the collapse loop (`decimate.rs`) | **L5 only.** L4a, L4b and the drivers call `decimate` read-only |
| `metrics.rs` | **L2a only** (new functions + the `:141` fix) |
| `quad/refit.rs` `sample_surface` | nobody (new sampler lives in `metrics.rs`) |
| `regions.rs` types | **frozen in L1b-1**; L6, L8, L9, L4b, L10 read / fill them; a change needs ROUTER_v03 + review |
| `asset.rs`, `module.rs`, `registry.rs` types | frozen in L1b-1 (same rule) |
| `registry.rs` `builtin()` list | append one line per module / loader / writer: L1b-2 (loaders `obj`, `gltf`; writers `obj`, `glb`), L1b-3, L1b-4, L13, L6a-c, L7, L8, L8r, L4b, L10. The list is sorted at build, so line order never matters; merges are append-only |
| `lib.rs` | one `pub mod` line each: L1b-1 (`asset`, `regions`, `module`, `registry`, `modules` + Error variants), L1b-2 (`drivers`), L1b-3 (`router`), L4a (`voxel`), L5b (`refit_tri`), L6a (`structure`), L8 (`template`), L10 (`stitch`), L13 (`io_ply`, `io_stl`) |
| `mod.rs` of `modules/`, `structure/`, `router/`, `voxel/`, `template/`, `stitch/` | append one `pub mod` line each, append-only like `registry.rs`. Parallel appenders: L6b and L6c on `structure/mod.rs`; L1b-3, L1b-4, L6a, L7, L8, L8r, L4b and L10 on `modules/mod.rs` (each lists the mod file it appends to) |
| `main.rs` | L1b-2 (bodies), L1b-3 (`run`, `modules`, `recipes`), L2a (`bench-score` variant + dispatch line). No other lane |
| `io.rs` | L1b-2 (`load_checked`), then L13 (gltf F1 / F2). Serial |
| `router/exec.rs` | L1b-3 creates, L9 extends. Serial |
| `voxel/extract.rs` | L4a creates, L5 adds the QEF switch. Serial |
| `scripts/docs/refresh_facts.py`, `scripts/docs/catalogue.py` | L12 only |
| README facts blocks | GENERATED: every lane that adds a test or changes CLI output runs `refresh_facts.py --write`; on a merge conflict inside a generated block, take either side and re-run `--write` (never hand-merge) |
| `scripts/bench/` | FYM-B0 (`fetch_models.py`, `models.json`, `census/`), L2b (`run.py`, `score.py`, `baselines/`), L3 (`gen/`, `manifest/`), L14 (`gen/calibrate.py`, `gen/degrader_calibration.json`) |

### 6.3 Relation regularisation (Addendum 3 a; lane L7)

`regularise.relations` (`Regulariser`, `SurfaceOnly`): input slot `structure: Structure` (+ `curves: Curves`);
provides a new `Structure` with near-relations snapped and a `Relations` record (what was snapped, by how much).
Relations: parallel / orthogonal / coplanar, coaxial / concentric, equal radius / size, equal spacing and patterns
(1D, circular), mirror / rotational symmetry, repeated instances. Method (GlobFit-style, Li et al. 2011, FROM
MEMORY): (1) candidates by clustering parameters with tolerances in `d` units (B4); (2) accept a group only if MDL
says the description with the relation is shorter AND every member's residual after the snap stays within `g_fit`;
(3) constrained refit (small nonlinear least squares; `faer` is a dependency, `crates/fymesher-core/Cargo.toml`);
(4) the 5.4 guard (two-sided excess). Prior art to verify (FYM-R1): GlobFit, RAPter (2015), symmetry detection
(Mitra, Guibas, Pauly 2006), regularity in CAD reverse engineering (Benko, Varady et al.): all FROM MEMORY.

### 6.4 State of out-of-scope

UV and attribute carry-over is OUT OF SCOPE for the router lanes: io keeps positions + triangles only and drops UVs,
normals and materials (`io.rs:1-2`), and every module works on geometry. It is named here as **the first thing a game
pipeline needs next**: the optimised mesh needs UVs (transfer from the source or a fresh unwrap, xatlas-like) and a
normal / AO bake from the source to be usable in an engine; both get catalogue rows (7) and their own design when the
geometric router has a measured win. Also out of scope for now: materials, skinning / deformation quality, meshlets,
LOD chains beyond the `budget.lods` list.

---

## 7. Catalogue (landed in L12a; router additions in lane L12)

The catalogue landed in L12a (d231c8c): `docs/CATALOGUE.json` (meta + 120 rows; fields per `scripts/docs/catalogue.py` FIELDS: id, family, name, year, paper_url, code_url, licence, inputs_outputs, problem_class, repo_overlap, cost, dependencies, input_connectivity, expected_gain, isolation_test, verified, status, module, lane, bench, notes; status in {implemented, planned, candidate, rejected}; ids = family prefix + number, e.g. S13, V01, J02), rendered to `docs/CATALOGUE.md` by `scripts/docs/catalogue.py --render`, validated by `--check`. `ModuleInfo.catalogue` holds these ids. Router additions (lane L12): (1) a row's `module` names its router module id once wrapped (e.g. `decimate.qem`; crate paths stay in `notes`); `--check` verifies it against `fymesher modules --json`; (2) status `implemented` for a NEW module requires a `bench` link to a `docs/bench` CSV that passed 5.5; (3) `rejected` requires the measured reason in `notes`. There is no importer script: the v02 schema (`R1-017` ids, `import_r1.py`) is obsolete.

---

## 8. Risks, and what to cut first

| risk | why it matters | mitigation |
|---|---|---|
| hypothesis generation on real rounded meshes | every spike failure at rounding 3-4 is a missing hypothesis; never run on a real prop | L6 measures on real items early (info rows); low coverage = fallback-only, which costs nothing but the win |
| the fallback IS the product on most real props | voxel + COLLAPSE beat every remesher (game; `docs/PAPERS.md` last section); M6 0/5 | Q3: L4a -> L5 first; `vc_ours` is the honest bar |
| stitching breaks hybrids | one non-manifold seam fails the gate | join by ID, I1-I7 + global I5, ST1-ST7, pull-back + bridge with a detectable failure -> merge |
| `estimate` models are wrong (QEM error vs real deviation; chord rule vs fit residual) | allocation and ranking go wrong | rule 8 (prediction check) in the win rule; per-region pred vs measured columns |
| benchmark cost: >= 40 shapes x classes x 3 budgets x variants x arms | hours per module run | 20 k / 200 k sizes only; per-module manifests; sequential under `timeout` + `prlimit`; heavy rows on the benchmark server off-time |
| byte identity of the migration (quad path) | many internal stages | Q2: legacy stays on core functions; wrappers call the same functions; goldens incl. symmetry / half fixtures |
| metric proxies differ from renderer metrics | wins may not be render wins | silhouette + contour + visible normal deviation; bake proxy calibrated against Blender once |
| generated-mesh "intent" invents shape | a snap deletes a real difference | MDL + two-sided excess guard above the injected jitter; "degrader uncalibrated" label until L14 |
| memory at 31 M tris | grids + BVH + structure | Arc surfaces, eviction, pipeline RSS acceptance (1.3); heavy runs on the benchmark server only |
| scope creep into quads | M3 / M4 history | triangles first; quad templates only after the triangle path wins |

**Cut first (in order):** (1) quad output of templates, (2) disk cache / resume (keep in-memory), (3) Blender and
meshopt arms, (4) torus / cone templates, (5) general space-curve trimming (keep
exact plane / quadric intersections). **Never cut:** the QEF sharp switch (survey first-10 #5: M6 lost on creases), the golden identity test, the per-class win / abstain rule with
its statistics, the stitch invariants and ST1-ST7, the pipeline RSS gate.

---

## Appendix A: decisions, with the rejected alternative

| # | decision | rejected alternative (why) |
|---|---|---|
| 1 | one `Module` trait, per-kind methods with `Unsupported` defaults | seven traits (ceremony per paper) |
| 2 | per-region output = `Patch` with a seam-vertex map; `Regions` only as router state (M1) | `run` returning a `Report` only (no place for the patch); `Regions` both cached and mutated (two homes) |
| 3 | router-owned budget, equal-error bisection over `ErrCurve`s; no global post-stitch QEM by default (M2) | passing the whole budget to the fallback (templates get none); global QEM (destroys template topology) |
| 4 | explicit input bindings, default "latest provider that ran"; no lazy run of skipped steps (M3) | lazy computation of any missing key (runs skipped steps behind the recipe's back) |
| 5 | Arc surfaces, named refs pinned on demand, eviction after the last consumer, pipeline RSS gate (M4) | owned surface + clone of the source + unbounded cache (+2.5 GB at 31 M tris, review estimate) |
| 6 | IO = `Asset::load` + loader / writer registry (M5) | `io.load` as a module (circular: it constructs the Asset) |
| 7 | route A wraps `quad_remesh_guided` + the run_quad post-processing (M6) | `quad_remesh_prepared` (skips the half / symmetric branches: bytes change) |
| 8 | determinism / cost / timeout / weights in `ModuleInfo`; error context (M7) | one test matrix for all modules (GPU / seeded modules cannot pass it) |
| 9 | legacy subcommands on core functions; router proven equal (Q2) | subcommands as recipe wrappers (stdout / RSS drift on the main CLI) |
| 10 | ranking by predicted triangles at a common error; confidence = threshold (S1) | highest self-reported confidence (uncalibrated across modules) |
| 11 | join by seam-vertex ID; pull-back + bridge (S5) | weld by position (fuses unrelated vertices); imprint zipper (undefined on curved / thin patches) |
| 12 | JSON recipes, tiny condition language with three-valued logic (S8) | TOML (new dep); embedded scripting (arbitrary code) |
| 13 | win rule per class, through the router, N >= 40 shapes, sign test + bootstrap; abstain by Clopper-Pearson on >= 60 (B1, B2) | 70 % of (item, budget) pairs of a few shapes (one family dominates) |
| 14 | visibility of the REFERENCE weights both directions (B3) | candidate's own visibility (gameable) |
| 15 | units `d` / `u(b)`; guard = two-sided EXCESS over the unregularised arm (B4, B5) | median input edge `h` (triangulation-dependent); one-sided absolute guard (allows deleting features) |
| 16 | bench CSVs in `docs/bench/` with their own facts block | `docs/perf/` (its renderer requires x0 / xn peak rows) |
| 17 | catalogue as JSON + generated Markdown (landed in L12a, section 7) | Markdown only |
| 18 | J01 seam discretised once by the router + pull-back / bridge as the default | J02 solid-space union (survey's recommendation for hybrids): kept possible through `SeamMode::SolidUnion` (1.2) as a later `stitch.solid_union` module (catalogue J02), benched against J01 in L11; J03 zipper only as repair |

## Appendix B: review items adopted in a different form, or not adopted

| review item | v02 | reason |
|---|---|---|
| M1 `run_region(&self, a: &Asset, scope, budget)` | `run_region(&self, cx: &RegionCtx, p, tris)` | the context bundles asset, regions, scope, bindings and deadline; same semantics, no signature churn when a field is added |
| M2 `estimate(&self, a, scope, err) -> tris` | `estimate(&self, cx, p) -> Estimate { ErrCurve, demands }` | the review allows "or the inverse"; one call per region instead of ~60 bisection calls (a fallback estimate costs a voxel + QEM run), and it carries the S5 count demands |
| M7 `cost: Light/Heavy/Gpu` | adopted, plus `Licence::External` | external processes need their own licence marker |
| §4 "split such regions in segmentation" | done once by the router's normalisation (2.4.1) | one place instead of every segment module |
| §4 counter-example 5 "min-angle check" | adopted as invariant I7 | |
| §5 bake calibration "as a rank correlation" | threshold Spearman >= 0.8 on >= 10 items | the review gave no number; starting value |
| L5 acceptance "(B1-B3)" | B2, B3 and the best-baseline bar adopted; B1's through-the-router comparison does not apply | L5 is a whole-asset module that claims no regions; it is judged as an arm (5.5 "whole-asset modules") |
| owner Q1 recommended answer "Yes" | superseded: the owner decided yes (GOALS 2026-12-06) | v02 kept Q1 open (the L0 brief said so); decided yes on 2026-12-06, so L14 reads game-derived copies too (read-only) |
| tables listing local game-derived mesh paths (v01 §5.2) | dropped from v02 | GOALS 2026-12-06: no game file names in tracked docs |

---

## Changelog: v02 -> v02.1 (review REV-FYM-L0, research survey docs/research/SURVEY_2026-12.md)

Signature fixes (section 1.2):
- SF1: `Provenance` gets `Default` (`#[default] Unknown`); `LoadOpts` gets `Serialize`, `#[serde(default)]`; the missing `unknown` fn is gone.
- SF2: unused `ProblemClass` import removed from regions.rs; trait default bodies take `_`-prefixed params (clippy `-D warnings`).
- SF3: `Asset::set_regions` and `Asset::cache` (executor-only) so the executor can store regions and fill the cache.
- SF4: `Inputs` gets its `BTreeMap` field.
- SF5: `RunCtx` gets `allowed` and `provided`; `provide` only buffers, the executor keys the values after `run`.
- SF6: `Analysis::canonical_hash` (4 of the 14 payload types have no Serialize).
- SF7: `Region.label` + the `RegionScope.claim` note (which payload is visible when).
- SF8: `SeamMode { Shared, SolidUnion }` and `RegionScope.seam_mode` (room for the survey's J02 stitch).
- Nits: "14 kinds, 14 variants"; `Determinism::None` -> `Nondeterministic`.

Text patches:
- P1: Q1 decided by the owner (game-derived copies may be read for benchmark and calibration); all "Q1 open" mentions updated.
- P2: SF1-SF8 applied to the 1.2 code blocks.
- P3: 14 kinds / 14 variants.
- P4: `source` pinned at the load only when a later step declares it.
- P5: binding rule 2 = run-time latest candidate that ran; new rule 5 (stale Main slot across a surface-replacing step).
- P6: Exact-determinism compares `Analysis::canonical_hash`.
- P7: the isotropic-remesh budget stall is a known bug carried byte-identically.
- P8: `stitch::check` is a core function, not a Metric (1.7 f, 2.4.7, 2.5.3, L10).
- P9: external modules spawn the child directly and check the weights sha256; the bench, not the module, wraps `orch-res`.
- P10: `io::validate(&TriMesh)` exposed by L1b-2.
- P11: ranking tie goes to the claimant (known topology wins).
- P12: provisional budget `b_r = budget.tris x area_r / area_total`.
- P13: fallback gets a refit step (6) and the chain ends "-> refit".
- P14: thin-shell rule (thickness p50 < 2 cells: not voxelised).
- P15: refit for Tri patches is `refit_tri.rs` (L5b), Poly patches keep `quad/refit.rs`.
- P16: bench budgets {100, 500, 2000, 5000}.
- P17: baseline rows `vc_ours+refit` and `lato2`.
- P18: I7 reports the share below 15 deg; new invariant I8 (curve deviation <= 0.5 u(b)).
- P19: Appendix A row 18 (J01 default, J02 via `SeamMode::SolidUnion`).
- P20: the five survey pipelines R1-R5 as builtin recipes, thresholds in d / u(b).
- P21: section 7 rewritten to the catalogue that landed (docs/CATALOGUE.json, ids S13 / V01 / J02); importer dropped.
- P22: LC1-LC9 and LC11-LC13 applied to the lane table.
- P23: LC10 ownership row; `catalogue.py` owned by L12.
- P24: lane-table header allows README facts blocks and docs/perf / docs/bench CSVs for every lane.
- P25: measure `thickness_p50_cells`.
- P26: cut list loses the QEF switch (now "never cut") and lathe (L8r exists).
- P27: route A named as the permissive default, route B PARKED (W2): not moved, not wrapped.
- P28: nothing to change (class names match B0 `models.json`).
- P29: kind-contract row: L1b-1 dummies cover every kind incl. Segment.
- P30: summary lane count 25.

Lane corrections:
- LC1: L1b-1 after L0, L1a; dummy Segment; `Asset::load` stub; SF1-SF8.
- LC2: L1b-2 drops route-B driver; adds base loaders / writers and the `Asset::load` body.
- LC3: L1b-4 drops route B and the `Registry::with` line; extends `legacy_golden.rs`.
- LC4: README facts / perf / bench CSVs allowed for every lane (header, P24).
- LC5: L4b acceptance on a hand-built 2-region fixture; ST6 / ST7 move to L10.
- LC6: L8 acceptance = unit tests; the class win through the router moves to L11.
- LC7: L7 acceptance = the survey's parameter tests; `mean_vis` moves to L11.
- LC8: new lane L5b (tri refit, Hoppe 1993).
- LC9: new lane L8r (revolution axis + lathe + caps).
- LC10: `mod.rs` append-only ownership row.
- LC11: L10 `stitch::check` takes ST6 / ST7 in full.
- LC12: L12 reduced to facts blocks + `catalogue.py --check` extensions.
- LC13: L14 "after" no longer waits for the owner.
- LC14: cut list (see P26).

Owner decisions since v02 (section D): Q1 decided yes; Q4 the professional reference class comes from Unreal marketplace packs and raw + LOD scan pairs (private, untracked) with game outputs as a secondary "crafted" class; Q5 the project is local-only, publish-related items are notes.

Extra consistency edits (not in the patch list, same meaning): 0.1 quad row "route B in its crate" -> parked; 6.2 `registry.rs` / `main.rs` / `lib.rs` rows follow LC2, LC3, LC8; "Parallel tracks" names L5b / L8r and the landed L12a; Appendix A row 17 and Appendix B Q1 row reworded; Q1 question text in D.
