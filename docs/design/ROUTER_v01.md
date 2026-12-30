# ROUTER v01: modules, router, templates, voxel fallback and the local benchmark (FYM-A1, design only)

> **Superseded by [ROUTER_v02.md](ROUTER_v02.md)** (FYM-L0, 2026-12-06). Kept as history; do not build from this file.

Status: DESIGN, not built. Base: `main` 4862e58. Nothing in `crates/` changed. Every statement about existing code
cites `file:line` at that commit. Statements about papers that I did not re-read in this job are marked
**FROM MEMORY**; the parallel survey FYM-R1 should verify them.

Owner definition (2026-12-06, short): fymesher is a **router of algorithms** for mesh geometry and model-optimised
approximation, mainly for games. First collect what works, implement each as a separate module, then add neighbouring
ideas, then order modules so they produce the wanted output. Solve what can be solved (explained regions keep known-good
topology) and voxel-remesh the rest. Addendum 2: every module is judged **only on its own problem class** and must
**abstain** elsewhere; only the whole router is judged on the mixed set. Addendum 3: generated meshes invent topology
and get relations slightly wrong, so the structure path recovers the **intended** shape (regularised), is scored
against a clean design, and must not use input connectivity as design intent.

Contents: 1 module interface, 2 router + regions + stitch, 3 topology templates, 4 voxel fallback, 5 benchmark,
6 build order + catalogue format, 7 risks. Appendix A: what exists today (inventory with cites).

---

## 0. What exists today (the parts the design builds on)

| piece | where | shape today |
|---|---|---|
| mesh type | `crates/fymesher-core/src/mesh.rs:7-10` | `TriMesh { positions: Vec<V3>, triangles: Vec<[u32;3]> }`, f64 positions |
| poly mesh (quads) | `crates/fymesher-core/src/quad/poly.rs:9-12` | `PolyMesh { positions, faces: Vec<Vec<u32>> }` |
| error type | `crates/fymesher-core/src/lib.rs:34-53` | `Error { Io, Obj, Gltf, Json, Format, Topology, Invalid }`, `Result<T>` |
| load | `crates/fymesher-core/src/io.rs:8`; CLI `load` welds exact duplicates `crates/fymesher-cli/src/main.rs:415-423`; `load_raw` does not weld `main.rs:366` | |
| clean (T210) | `crates/fymesher-core/src/clean.rs:1892` `clean(&TriMesh, &CleanParams, log) -> (TriMesh, CleanReport)` (infallible signature) | CLI feeds it the unwelded mesh `main.rs:734-741` |
| features | dihedral `features.rs:89`, voting `features.rs:522` (`VotingParams` `features.rs:340-367`, serde) -> `FeatureSet { edges: HashSet<(u32,u32)>, kinds }` `features.rs:21-25` | |
| decimate | `decimate.rs:149` `decimate(&TriMesh, &DecimateParams) -> (TriMesh, DecimateStats)`; `DecimateParams` `decimate.rs:23-45` is NOT serde (holds `HashSet` / `Vec<bool>`); working copy `decimate.rs:535` | |
| isotropic remesh | `remesh/isotropic.rs:505` `remesh_isotropic(&TriMesh, &IsotropicParams, Option<&Guides>) -> Result<(TriMesh, RemeshStats)>`; detects its own features inside (`FeatureMode`, `isotropic.rs:36-41`) | the budget logic lives in the CLI: pinch split `main.rs:603`, pre-decimate rule `(40*t).max(60_000)` `main.rs:621`, edge from budget `main.rs:633` (`remesh/mod.rs:5`), budget loop `main.rs:644` |
| close handles (S1c) | `close.rs:311`, method `close.rs:1-17` | a voxel morphological closing + well-composed boundary + Taubin + projection: **the only voxel code in the repo** |
| quads route A | `quad/mod.rs:531-627` (`quad_remesh*`, multi-budget, returns `Vec<PolyMesh>` + `QuadReport` + work mesh); backend trait `quad/mod.rs:187-190` | builds its own working copy and features inside (`make_work` `quad/mod.rs:538`) |
| quads route B (GPL-3) | `crates/fymesher-quadwild/src/lib.rs:316` implements `QuadBackend`; CLI behind cargo feature `route-b` `main.rs:1080` | |
| cross-field | `field.rs:1051` | |
| visibility | `visibility.rs:259` `face_visibility(&TriMesh, &VisParams) -> Result<Visibility>`, `hidden_share` `visibility.rs:429`; memory constant `WORK_BYTES_PER_FACE` `visibility.rs:135` | |
| BVH | `bvh.rs:72`; closest point with face id `bvh.rs:87-91,261`; rays `bvh.rs:350-620` | |
| metrics | `metrics.rs:25` quality, `metrics.rs:153` dense two-way distance (area samples, Hausdorff/mean/p99/rms) | no normal deviation, no silhouette, no visibility weighting |
| guides | `guides.rs:10-29`; loops with `keep`, `keep_at_lod`, `priority` `guides.rs:66-88` | the hand-off format the structure spike already writes |
| determinism harness | `crates/fymesher-core/tests/determinism.rs:150-158` (`check`: 2 runs x {1, 4} threads equal) | |
| M6 bench | `crates/fymesher-cli/src/bench.rs:1-40` (fixed arm list `bench.rs:16`) | game scorers external; not reusable as the class-labelled bench |
| perf CSV renderer | `scripts/docs/refresh_facts.py:351-433` | accepts ONLY before/after (`x0`/`xn`) rows with a peak (`refresh_facts.py:398-403`): a quality table would make `--check` fail |
| structure spike | experiment `S1b`, `docs/research/STRUCTURE_SPIKE_v02.md`, `scripts/spikes/structure/*.py` (12 files) | numpy/scipy, throwaway; GO for `fymesher structure --json` |

Two facts that shape everything below:
1. Today each CLI subcommand is its own little pipeline, and some pipeline logic lives **in the CLI**, not the core
   (the tri remesh budget loop, `main.rs:584-663`). A router needs that logic in the core.
2. Stages that are "one stage" in the CLI often run several stages inside (quad route A makes its own working copy and
   features; `remesh_isotropic` detects its own features; `clean` computes its own exact visibility). Migration wraps
   them whole. Splitting them is later work, each split behind its own byte-identity test.

---

## 1. The module interface

### 1.1 Decision

The proposal (shared `Asset` with cached analyses + `trait Module` + typed `Report`) is right in shape. Corrections:

- **`requires()` depends on params.** `remesh` with `features=dihedral` needs different analyses from `features=voting`.
  So `requires(&self, p) -> Vec<AnalysisKey>`, not a static slice.
- **Split "what a module does" into kinds.** Analyses (add cache entries, never touch the surface), transforms (replace
  the surface), solvers (claim regions and produce patches), fallbacks (handle whatever no solver claimed), stitchers,
  regularisers and metrics behave differently in the router (caching, region scope, judging). One trait with a `kind()`
  plus optional methods with defaults, not seven traits: a new paper is still one file.
- **Claim step (Addendum 2).** Solvers implement `claim()` returning regions + confidence. Default = abstain.
- **Params are typed structs with serde + `deny_unknown_fields`**, reached through a `serde_json::Value` at the registry
  boundary. A JSON-schema crate is not needed: `params_doc()` returns a static list (name, type, default, one line).
  Existing serde params (`VotingParams`, `CleanParams`, `VisParams`) are reused; non-serde ones (`DecimateParams`,
  `IsotropicParams`) get a thin serde wrapper whose non-scalar fields (crease edge sets, zones) come from analyses.
- **Outputs can be more than one surface.** Quad route A returns a LOD chain. The Asset has named artefacts besides
  the main surface.
- **Provenance per cache entry** = hash of (surface hash, producer id + version, canonical params). A stage can tell
  whether its input changed by comparing keys, and the on-disk resume cache uses the same keys.
- **Asset provenance class** (scan / artist / generated / synthetic) decides which ground truth applies and which
  modules may use input connectivity (Addendum 3, section 1.6).

### 1.2 Rust signatures (new file `crates/fymesher-core/src/module.rs`, plus `asset.rs`, `registry.rs`)

```rust
// asset.rs
pub enum Surface {
    Tri(TriMesh),
    Poly(PolyMesh),            // quad / quad-dominant output (quad/poly.rs:9)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Provenance { Scan, Artist, Generated, Synthetic, Unknown }

/// 64-bit content hash: FNV-1a over a canonical byte form (little-endian f64 positions, u32 indices, face order as stored).
/// visibility.rs:615 already has fnv1a64; the determinism tests use FNV (tests/determinism.rs:12).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct Hash64(pub u64);

pub struct Asset {
    surface: Surface,
    surface_gen: u64,                       // bumps on every replace; the hash is computed lazily (31 M tris: ~0.3 s)
    surface_hash: std::cell::OnceCell<Hash64>,
    pub source: std::sync::Arc<TriMesh>,    // the mesh as loaded: the fidelity reference; never mutated
    pub provenance: Provenance,
    cache: std::collections::BTreeMap<AnalysisKey, CachedAnalysis>,  // BTreeMap: deterministic iteration
    pub regions: Option<Regions>,           // section 2.4
    pub artefacts: std::collections::BTreeMap<String, Surface>,     // e.g. "lod1", "work"
    pub trace: Vec<StepRecord>,             // one per executed / skipped step (feeds --explain and the run JSON)
}

impl Asset {
    pub fn surface(&self) -> &Surface;
    pub fn tri(&self) -> crate::Result<&TriMesh>;          // Err(Invalid) when the surface is Poly
    pub fn replace_surface(&mut self, s: Surface);         // drops every cache entry keyed on the old surface
    pub fn surface_hash(&self) -> Hash64;
    /// Get or compute an analysis through the registry (lazy). The value is shared, never cloned.
    pub fn analysis(&mut self, reg: &Registry, key: &AnalysisKey) -> crate::Result<Analysis>;
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub enum AnalysisKind {
    EdgeTable, Topology, Components, Bvh,
    Features, Visibility, CrossField,
    Segmentation, Curves, Structure, Relations, Guides,
    Measures,                               // the scalar routing measurements (section 2.3)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct AnalysisKey {
    pub kind: AnalysisKind,
    pub producer: &'static str,             // module id, e.g. "features.voting"
    pub params: Hash64,                     // hash of the canonical (sorted-key) params JSON
}

/// Typed, shared analysis values (Arc: cache hits are free; no dyn Any so the cache stays serialisable).
#[derive(Clone)]
pub enum Analysis {
    EdgeTable(Arc<crate::edges::EdgeTable>),
    Topology(Arc<crate::TopologyReport>),
    Features(Arc<crate::FeatureSet>),
    Visibility(Arc<crate::Visibility>),
    CrossField(Arc<crate::field::CrossField>),
    Segmentation(Arc<Regions>),
    Curves(Arc<Vec<CurveTerm>>),
    Structure(Arc<StructureProgram>),
    Relations(Arc<RelationSet>),
    Guides(Arc<crate::Guides>),
    Measures(Arc<std::collections::BTreeMap<Measure, f64>>),
}

pub struct CachedAnalysis {
    pub key: AnalysisKey,
    pub on_surface: Hash64,                 // provenance: the surface it was computed on
    pub value: Analysis,
    pub heap_bytes: usize,                  // reported; the memory rule (1.4) checks it
}
```

```rust
// module.rs
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum ModuleKind { Analysis, Transform, Solver, Fallback, Stitch, Regulariser, Metric }

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProblemClass {           // Addendum 2 (d); also the bench labels and the catalogue's mandatory field
    PlanarHard, Revolution, Extrusion, Organic, ThinShell, Assembly, DoubleShell,
    Any,                          // general-purpose stages (clean, QEM, voxel fallback): judged on the full set
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Connectivity {           // Addendum 3 (d), section 1.6
    SurfaceOnly,                  // samples / closest points / SDF only: invariant to retriangulation
    Neighbourhood,                // uses adjacency only as a neighbourhood (rings); must pass the retriangulation test
    Preserving,                   // output edges are (subsets of) input edges: QEM, clean, refit
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Licence { Permissive, Gpl3 }   // route B (crates/fymesher-quadwild) is GPL-3: `fymesher modules` shows it

pub struct ModuleInfo {
    pub id: &'static str,              // "decimate.qem", "template.cylinder"
    pub version: u32,                  // bump when output bytes change on purpose (part of every cache key)
    pub kind: ModuleKind,
    pub class: ProblemClass,
    pub connectivity: Connectivity,
    pub licence: Licence,
    pub summary: &'static str,         // one line: `fymesher modules` and the README facts generator
    pub catalogue: &'static [&'static str],   // catalogue row ids this module implements (section 6.3)
    pub bytes_per_tri: f64,            // declared state bytes per input triangle (upper bound; 1.4)
}

pub struct ParamDoc { pub name: &'static str, pub ty: &'static str, pub default: &'static str, pub doc: &'static str }

/// A region this solver says it can do, with a confidence in 0..1 and the measured applicability numbers.
pub struct Claim {
    pub faces: Vec<u32>,               // faces of the analysed surface (sorted)
    pub confidence: f64,
    pub evidence: std::collections::BTreeMap<String, f64>,  // e.g. {"axis_residual_h": 0.4, "p90_fidelity_h": 1.1}
    pub payload: ClaimPayload,         // e.g. the fitted primitive / term id, so run() need not refit
}

pub trait Module: Send + Sync {
    fn info(&self) -> &'static ModuleInfo;
    fn params_doc(&self) -> &'static [ParamDoc];
    fn default_params(&self) -> serde_json::Value;
    /// Parse + validate (typed struct, deny_unknown_fields; ranges checked). Errors name the module and the field.
    fn parse_params(&self, v: &serde_json::Value) -> crate::Result<Box<dyn std::any::Any + Send + Sync>>;
    fn requires(&self, p: &dyn std::any::Any) -> Vec<AnalysisKey>;
    fn provides(&self, p: &dyn std::any::Any) -> Vec<AnalysisKey>;     // empty for transforms
    /// Addendum 2: the applicability test. Default: abstain (no claims). Solvers override.
    fn claim(&self, a: &mut Asset, reg: &Registry, p: &dyn std::any::Any) -> crate::Result<Vec<Claim>> { Ok(vec![]) }
    /// Run on the whole asset (analysis / transform / metric) or on one region (solver / fallback: `scope` is Some).
    fn run(&self, a: &mut Asset, reg: &Registry, p: &dyn std::any::Any, scope: Option<&RegionScope>) -> crate::Result<Report>;
}
```

`dyn Any` for params is the one place the design gives up static typing: the registry has to hold heterogenous
modules. Each module downcasts its own params in one line (`p.downcast_ref::<Params>()`); a mismatch is an
`Error::Invalid`, never a panic.

```rust
#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    pub module: String, pub version: u32,
    pub seconds: f64,                       // excluded from byte-identity comparisons
    pub peak_rss_mb: Option<f64>,           // process peak after the step (main.rs:1160 has the reader); excluded too
    pub faces_in: usize, pub faces_out: usize, pub verts_out: usize,
    pub counts: std::collections::BTreeMap<String, i64>,   // module-specific integers (collapses, claims, ...)
    pub quality: std::collections::BTreeMap<String, f64>, // module-specific metrics
    pub warnings: Vec<String>,
    pub detail: serde_json::Value,          // the module's existing stats struct, verbatim (CleanReport, RemeshStats, ...)
}
```

`detail` keeps the existing JSON shapes (`CleanReport` `clean.rs:210`, `DecimateStats` `decimate.rs:54`, `RemeshStats`
`isotropic.rs:57`, `QuadReport` `quad/mod.rs:450`), so the legacy subcommands can print exactly what they print today.

### 1.3 Registry: one file + one line

```rust
// registry.rs
pub struct Registry { modules: Vec<&'static dyn Module> }   // sorted by id at build: deterministic listing
impl Registry {
    pub fn builtin() -> Self;                                // the one list
    pub fn get(&self, id: &str) -> crate::Result<&'static dyn Module>;   // unknown id -> Invalid("unknown module x; see `fymesher modules`")
    pub fn iter(&self) -> impl Iterator<Item = &'static dyn Module>;
    pub fn provider(&self, key: &AnalysisKey) -> crate::Result<&'static dyn Module>;
}

pub fn builtin() -> Registry {
    Registry::new(vec![
        &crate::modules::io_load::LOAD,
        &crate::modules::clean_t210::CLEAN,
        &crate::modules::features::DIHEDRAL,
        &crate::modules::features::VOTING,
        // ... one line per module
        #[cfg(feature = "route-b")] &fymesher_quadwild::module::ROUTE_B,   // feature-gated, licence = Gpl3
    ])
}
```

Route B lives in another crate that depends on core, so core cannot name it. The CLI builds the registry as
`core::registry::builtin().with(extra)` and the route-B crate exports its module static; that keeps the permissive
build (`--no-default-features`) free of GPL code as today (`README.md` Licence).

A new paper = `crates/fymesher-core/src/modules/<id>.rs` (the `Module` impl around the algorithm, which can live in
the same file or an existing one) + one line in `builtin()` + one catalogue row. The generic tests in 1.4 then run on
it with no further code.

### 1.4 Rules every module obeys, each enforced by a registry-wide test

| rule | test (new, `crates/fymesher-core/tests/modules.rs`, iterates `Registry::builtin()`) |
|---|---|
| **Determinism**: 1 vs N threads byte-equal (repo property today: `tests/determinism.rs:150-158`) | every module x every fixture: run with default params in a 1-thread and a 4-thread pool twice each (the existing `check`), compare the canonical asset bytes (surface hash, every provided analysis serialised, `Report` with `seconds` / `peak_rss_mb` removed) |
| **Typed errors, never panic** | every module x adversarial fixtures (empty mesh, 1 triangle, NaN vertex, non-manifold fan, all-degenerate, open sheet, two coincident shells) under `catch_unwind`: result must be `Ok` or `Err`, never a panic. Today core has 120 `unwrap()` / `expect(` / `panic!` lines (tests included; e.g. `metrics.rs:141` sorts with `partial_cmp().unwrap()`, which panics on NaN). Lane L1 audits the ones reachable from module entry points; the rest stay. |
| **Unknown params rejected** | `parse_params({"no_such_field": 1})` is `Err`, message contains the module id |
| **Memory**: declared `bytes_per_tri` | not a cargo test (RSS in tests is noise). The bench harness (section 5) runs each module on the 2.6 M double-shell icosphere (`scripts/perf/double_shell_ico.py`) under `/usr/bin/time -v` and fails the row when peak RSS > base + `bytes_per_tri` x tris x 1.25. Precedent: `visibility.rs:135` declares `WORK_BYTES_PER_FACE` |
| **Abstain** (solvers only) | on the out-of-class fixtures (stones, noisy sphere for a box solver, ...) `claim()` returns no claim with confidence >= its threshold (false-claim rate, section 5.5) |
| **Retriangulation invariance** (`SurfaceOnly` / `Neighbourhood` modules) | run on a fixture and on an isotropic retriangulation of it (same surface, different connectivity); analyses must agree within a stated tolerance (e.g. claimed area share +-2 %, fitted radius +-0.5 h). `Preserving` modules are exempt and are not allowed to claim design intent (1.6) |
| **Listed** | `fymesher modules --json` lists every module; the README facts block is generated from it (section 2.6) |

### 1.5 How each existing stage maps onto the interface (without changing output bytes)

| stage | module id(s) | kind | maps how | what does not fit (and the answer) |
|---|---|---|---|---|
| load + weld | `io.load` | Transform | `io::load` (`io.rs:8`) + `weld(tol)` with the CLI's rule (`main.rs:415-423`: tol 0 = exact duplicates); param `weld: "none" \| "exact" \| <f64>`; `none` = `load_raw` (`main.rs:366`) | load is not a "stage on an asset" but the asset constructor. It stays a module so recipes can say how they load (clean must get the unwelded mesh, `main.rs:734`) |
| clean (T210) | `clean.t210` | Transform | `clean::clean` (`clean.rs:1892`) with `CleanParams` (already serde) as params; `CleanReport` -> `detail` | its signature is infallible (no `Result`): the wrapper returns `Ok` always; the internal exact visibility is NOT the `visibility` analysis (V1 notes `clean` keeps its own exact test and byte-identical outputs, `docs/status/FYM-V1.md` V1b paragraph), so clean does not read the cache. Fine: two different measurements |
| features dihedral | `features.dihedral` | Analysis -> `Features` | `detect_features` (`features.rs:89`), param `angle_deg` | `FeatureSet.edges` is a `HashSet` (`features.rs:23`): the canonical serialisation sorts it (the determinism test already does the equivalent, `tests/determinism.rs:35`) |
| features voting | `features.voting` | Analysis -> `Features` | `detect_features_voting` (`features.rs:522`), params = `VotingParams` (serde) + optional guides analysis | none |
| decimate (QEM) | `decimate.qem` | Transform | `decimate` (`decimate.rs:149`); serde wrapper with `target_faces`, `crease_deg`, `crease_weight`, `max_normal_turn_deg`, `min_edge`, `min_angle_deg`; `crease_edges` comes from a named `Features` analysis when the recipe asks for it | `DecimateParams` holds sets/zones (`decimate.rs:35,45`): they become `requires()` keys, not JSON. The pinch split (`mesh.rs:274`) is a separate transform `topo.split_pinch` because the CLI runs it before (`main.rs:537`) |
| working copy | `decimate.work` | Transform | `working_copy` (`decimate.rs:535`) with `WorkParams` (serde, `main.rs:539`) | none |
| isotropic remesh (tri) | `remesh.isotropic` | Transform | moves the CLI's orchestration (`main.rs:584-663`: preconditions, pinch split, pre-decimate rule `(40 t).max(60000)`, edge from budget, budget loop with `budget_iterations`) into the module, in the same order, so the bytes cannot change | `remesh_isotropic` detects its own features (`isotropic.rs:36-41`) so it cannot use the cached `Features`. Kept as is in the migration; a later lane may add an entry point that takes a `FeatureSet` and proves byte identity when the cached set is the same one. Its JSON `distance_to_input` is computed against the pinch-split input (`main.rs:662`): the module reports it the same way |
| close handles (S1c) | `close.handles` | Transform | `close_handles` (`close.rs:311`) with `CloseParams` (serde, `close.rs:27`) | none |
| cross-field | `field.cross` | Analysis -> `CrossField` | `cross_field` (`field.rs:1051`) | the CLI `field` subcommand has its own pre-decimate / thin-band / parallel-NMS chain (`main.rs:460-530`): that chain becomes a built-in recipe, not one module |
| quad route A | `quad.route_a` | Solver (class `Any` at first, whole asset only) | `quad_remesh_prepared` (`quad/mod.rs:627`) with `QuadParams` + budgets; LODs go to `artefacts["lod<k>"]`, the main surface = LOD0 as `Surface::Poly`; files written as `run_quad` does (`main.rs:1049`) | builds its own working copy + features + close inside (`quad/mod.rs:538-560`); multi-output. Wrapped whole. `QuadBackend` (`quad/mod.rs:187`) stays the backend seam inside it |
| quad route B | `quad.route_b` (crate `fymesher-quadwild`) | Solver, `Licence::Gpl3` | `remesh_lods_raw` as `main.rs:1087` | feature-gated registration (1.3) |
| visibility | `analysis.visibility` | Analysis -> `Visibility` (+ `hidden_share` into `Measures`) | `face_visibility` (`visibility.rs:259`), `VisParams` (serde, `visibility.rs:73-96`) | the CLI's output guards (hard-link refusal, `main.rs:833`) stay in the CLI: they are about files, not geometry |
| info / score / dist / mirror-asym / guide-check | `metric.*` | Metric | `topology_report`, `quality` (`metrics.rs:25`), `dense_distance` (`metrics.rs:153`), `mirror_asymmetry`, `check_lod` | they compare two meshes: a metric module takes a second asset (the reference) as a param path; they never change the surface |
| bench | not a module | - | the M6 runner (`bench.rs`) is a harness; it is replaced by the section-5 harness, and kept for its M6 spec | - |

**Byte-identity of the migration (how it is tested).** Lane L1 is split so the test exists before the code moves:
1. **L1a, golden capture (on the unmigrated code):** a test `crates/fymesher-cli/tests/legacy_golden.rs` runs every
   legacy subcommand that writes geometry (`clean`, `decimate`, `decimate --work`, `remesh` tri, `remesh --mode quad`,
   `quad`, `features --dump`, `field`, `visibility --scores --glb`, `info`, `score`, `dist`) on the fixtures of
   `tests/determinism.rs:141` (sphere, creased box, noisy torus, grid cube) + `examples/quickstart/icosphere.obj` + a
   163 k double-shell icosphere (`scripts/perf/double_shell_ico.py`, 6 subdivisions). It records FNV-64 of every output
   file and of the stdout JSON after removing `seconds*`, `peak_rss_mb`, absolute paths. The hashes go to
   `crates/fymesher-cli/tests/golden/legacy_v1.json`, committed.
2. **L1b, migration:** each legacy subcommand becomes a thin wrapper that builds a built-in recipe and calls the router.
   The same test must pass unchanged, and a second test runs `fymesher run builtin:<name>` and requires the same hashes.
3. **Red-first proof:** the hand-back shows the golden test failing on a deliberate one-line change (e.g. the
   pre-decimate factor 40 -> 41) and green on the real migration.
4. **Large meshes (measurement, not a gate):** the M1 identity method (`docs/perf/m1_large_server_20261204_identity.csv`,
   34/34 same) is re-run on the 2.6 M mid meshes with x0 = legacy, xn = router; result committed as an `_identity.csv`.

### 1.6 Connectivity rule for generated meshes (Addendum 3 d)

Input edges of a generated or voxel-remeshed mesh carry no design intent; only the surface (and its visible part) does.

- `Connectivity::SurfaceOnly` modules (SDF / voxel, templates, structure fitting on samples, relation regularisation,
  the bench metrics) may be used on every provenance and are the only ones whose **output connectivity** may be called
  "designed" (templates, regularised structure).
- `Connectivity::Neighbourhood` modules (feature voting, `features.rs:382-522`, uses vertex rings as a scale proxy;
  segmentation by region growing) may run on generated meshes **only** if they pass the retriangulation test (1.4),
  because their result must be a property of the surface, not of the triangulation.
- `Connectivity::Preserving` modules (QEM decimate, clean, Hoppe refit `quad/refit.rs`) inherit input edges. On
  `Provenance::Generated` they are allowed only as **fallback** tools (triangles with no flow promise) or on surfaces
  that a SurfaceOnly module produced (e.g. decimating a voxel surface is fine: its connectivity is ours).
- The router enforces it: a recipe step whose module is `Preserving` and whose output is consumed by a step that claims
  "designed topology" on a generated asset is rejected at recipe validation time, with the reason in `--explain`.

---

## 2. The router

### 2.1 Pipelines as data: the recipe

Format decision: **JSON** (serde, `deny_unknown_fields`), like the guide files (`guides.rs:8-29`) and the bench spec
(`bench.rs:26-36`). TOML reads nicer by hand but adds a dependency (`toml` is not in `Cargo.lock` today) and a second
syntax; it can be added later as a second reader into the same structs. Built-in recipes are embedded JSON files under
`crates/fymesher-core/recipes/*.json` (`include_str!`), addressable as `builtin:<name>`.

```rust
#[derive(Deserialize)] #[serde(deny_unknown_fields)]
pub struct Recipe {
    pub recipe: u32,                    // format version = 1
    pub id: String,
    #[serde(default)] pub doc: String,
    #[serde(default)] pub budget: Option<Budget>,     // shared targets, referenced as "$budget.tris"
    #[serde(default)] pub provenance: Option<Provenance>,  // default Unknown; CLI --provenance overrides
    pub steps: Vec<Step>,
}
#[derive(Deserialize)] #[serde(deny_unknown_fields)]
pub struct Budget { pub tris: Option<usize>, pub lods: Option<Vec<usize>>, pub screen: Option<ScreenSpec> }
#[derive(Deserialize)] #[serde(deny_unknown_fields)]
pub struct ScreenSpec { pub height_px: u32, pub fov_deg: f64, pub distance: f64, pub max_error_px: f64 }  // section 3.2

#[derive(Deserialize)] #[serde(deny_unknown_fields, tag = "do", rename_all = "snake_case")]
pub enum Step {
    Run { id: Option<String>, module: String, #[serde(default)] params: serde_json::Value, when: Option<String> },
    /// Per-region routing: claim with every solver, resolve overlaps, run winners per region, fallback on the rest.
    Regions { id: Option<String>, segment: String, solvers: Vec<SolverRef>, fallback: SolverRef,
              stitch: String, when: Option<String> },
    /// Pick the first branch whose condition holds (else the last branch, which must have no condition).
    Choose { id: Option<String>, branches: Vec<Branch> },
    Save { path: String, what: Option<String> },    // "surface" | "artefact:<name>" | "report"
}
#[derive(Deserialize)] #[serde(deny_unknown_fields)]
pub struct SolverRef { pub module: String, #[serde(default)] pub params: serde_json::Value, pub min_confidence: Option<f64> }
#[derive(Deserialize)] #[serde(deny_unknown_fields)]
pub struct Branch { pub when: Option<String>, pub steps: Vec<Step> }
```

Example: the hybrid recipe (section 6, lane L11).

```json
{ "recipe": 1, "id": "hybrid-v1", "budget": { "tris": 2000 },
  "steps": [
    { "do": "run", "module": "io.load", "params": { "weld": "none" } },
    { "do": "run", "module": "clean.t210", "when": "nonmanifold_edges > 0 || hidden_area_share > 0.02" },
    { "do": "run", "module": "analysis.visibility" },
    { "do": "run", "module": "analysis.structure" },
    { "do": "run", "module": "regularise.relations", "when": "provenance == generated" },
    { "do": "regions", "segment": "segment.from_structure",
      "solvers": [ { "module": "template.box" }, { "module": "template.cylinder" }, { "module": "template.extrusion" } ],
      "fallback": { "module": "voxel.remesh", "params": { "budget": "$budget.tris" } },
      "stitch": "stitch.zipper" },
    { "do": "run", "module": "metric.integrity" },
    { "do": "save", "path": "out.glb" }
  ] }
```

CLI:

```
fymesher run <recipe.json | builtin:NAME> <mesh> -o <dir> [--set step.param=value]... [--provenance generated]
             [--explain] [--cache] [--resume] [--json-trace <file>]
fymesher modules [--json] [--kind solver] [--class revolution]
fymesher recipes [--json]                     # built-ins with their doc line
```

`-o <dir>` holds `run.json` (the trace + every `Report`), the saved surfaces, and (with `--cache`) `.cache/`.

### 2.2 Conditions

A condition is a tiny expression over **named measurements** (no arbitrary code): `<measure> <op> <number>` joined by
`&&`, `||`, `!`, parentheses; `op in < <= > >= == !=`; enums compared by name (`provenance == generated`). Parser:
hand-written, ~150 lines, errors carry the column. Unknown measure = recipe validation error before anything runs.

### 2.3 Measurements available to conditions (computed lazily, cached in `Measures`)

| measure | definition | source |
|---|---|---|
| `tris`, `verts` | counts | `TriMesh` |
| `components` | edge-connected components | `edges::face_components` (`edges.rs:239`) |
| `genus` | from Euler per closed component: `g = (2 c - chi) / 2` (only meaningful when `boundary_edges == 0`) | `close::topology_numbers` (`close.rs:90`) |
| `boundary_edges`, `nonmanifold_edges`, `inconsistent_edges`, `degenerate_faces` | | `topology_report` (`halfedge.rs:144`) |
| `hidden_area_share`, `hidden_count_share` | never-seen area / count share | `hidden_share` (`visibility.rs:429`) |
| `inner_only_area_share` | double-shell indicator | same |
| `feature_density` | feature length / sqrt(area) (dimensionless) | `feature_length` (`features.rs:142`) |
| `planarity` | area share of faces in planar proxies within 1 h (VSA-style, PAPERS #22) | new, from `Segmentation` |
| `structure_coverage` | area share of the surface explained by ACCEPTED structure terms (spike: fidelity P90 <= 2.5 h) | new, `Structure` |
| `class_confidence.<class>` | max claim confidence of any solver of that class | new, from claims |
| `provenance` | enum | `Asset` |

### 2.4 Regions (per-region routing data model)

```rust
pub struct Regions {
    pub on_surface: Hash64,          // the surface the labels index (the cleaned shell, usually)
    pub face_label: Vec<u32>,        // per face; u32::MAX = unassigned (goes to the fallback)
    pub regions: Vec<Region>,        // index = region id
    pub curves: Vec<BoundaryCurve>,  // shared between exactly two regions (or a region and the open boundary)
    pub corners: Vec<Corner>,        // points where >= 3 regions meet, or curve ends on the open boundary
}
pub struct Region {
    pub id: u32,
    pub owner: Option<String>,       // module id that won the claim; None = fallback
    pub confidence: f64,
    pub class: ProblemClass,
    pub payload: Option<ClaimPayload>,   // the primitive / term the solver fitted
    pub boundary: Vec<Vec<(u32, bool)>>, // loops of (curve id, reversed?) in CCW order seen from outside
}
pub struct BoundaryCurve {
    pub id: u32,
    pub left: u32, pub right: u32,   // region ids (u32::MAX = open boundary of the input)
    pub start: u32, pub end: u32,    // corner ids (equal for a closed curve with one corner; closed curves without corners use a synthetic one)
    pub term: Option<CurveTerm>,     // line / arc / circle / ellipse / chain / spline (spike curve terms, MDL)
    pub polyline: Vec<V3>,           // the DISCRETISED curve, set by the router before any solver runs (2.5)
}
pub struct Corner { pub id: u32, pub p: V3 }
```

Claim resolution (in the `regions` step):
1. `segment` module labels faces (from the structure program: one region per accepted term's exposed boundary,
   unassigned elsewhere).
2. Every solver's `claim()` runs on the regions; claims below `min_confidence` are dropped.
3. Overlaps: highest confidence wins per region; ties by module id (deterministic). A region may be split only by the
   segment module, never by a solver.
4. Unclaimed regions merge into one or more fallback regions (connected components of the unclaimed faces).
5. `--explain` lists every claim with its evidence numbers and why it won or lost.

### 2.5 The stitch contract

**Rule: curves are discretised once, by the router, before any solver runs.** For each `BoundaryCurve`, the router
picks a spacing from the finer of its two sides (each solver reports `edge_length_at(curve)` from its budget through
its claim payload), samples the curve term (or the polyline when there is no term) at that spacing with both corners
as exact end points, and stores `polyline`. Both sides then **must reproduce the polyline vertex for vertex**: the
patch boundary of each solver's output is exactly the polyline's vertices, same count, positions bit-equal (they are
copied, not recomputed), traversed in opposite directions by the two sides.

Invariants that make the union watertight (checked by `stitch.check`, a metric module run after every `regions` step):

| # | invariant | check |
|---|---|---|
| I1 | every curve vertex appears in exactly the two patches adjacent to the curve (corners: in every adjacent patch) | position-exact hash map over patch boundary vertices |
| I2 | each patch is edge-manifold and its boundary edges are exactly the polyline edges of its curves | `topology_report` per patch + boundary-loop trace (`clean::trace_loops`, `clean.rs:1116`) |
| I3 | opposite orientation on shared curves | for each polyline edge (a, b): one patch has a->b, the other b->a |
| I4 | no patch vertex other than curve vertices lies on a curve (no T-junction) | BVH segment query (`Bvh::from_segments`, `bvh.rs:129`) with tolerance 1e-9 x diagonal |
| I5 | no intersection between patches near the curve | triangle-triangle test of faces within 2 spacings of the curve (new, small) |

After the weld by exact position, the union must have `nonmanifold_edges == 0`, `inconsistent_edges == 0` and
`boundary_edges == ` the input's open boundary edges that are kept. That is the gate line for every stitched output.

**When a side cannot honour the polyline** (the voxel fallback produces its own boundary; a template whose grid does
not align), the **zipper** module repairs it:
1. Run the solver on its region **plus a margin** (2 spacings) so its surface overlaps the curve.
2. Imprint the polyline: project each polyline vertex onto the patch (closest point, `bvh.rs:261`), split the faces
   along the projected polyline (edge-face splits in the patch's own parameter-free way: walk faces between
   consecutive projected points), then delete the part beyond the curve.
3. Snap the imprinted vertices to the polyline positions (bit-equal). Run I1-I5.
4. If I5 fails (the snap folded a face), shrink the margin by one ring and retry once; then report the region as
   failed and give it to the fallback without a neighbour (the regions merge).

The zipper is the general case and works for any pair; the "reproduce the polyline" path is the fast, exact one for
solvers that can (templates, section 3).

### 2.6 Per-stage caching, resume, explain

- In memory: analyses are cached per `AnalysisKey` + surface hash (1.2). Transforms drop stale entries.
- On disk (`--cache`): after each step, the asset snapshot (surface in a small own binary: header JSON + LE f64
  positions + LE u32 indices; analyses as JSON or LE arrays) goes to `<out>/.cache/<key>.fyma`, where
  `key = FNV(prev key, module id, version, canonical params)`. Off by default: a 31 M-tri snapshot is ~1 GB.
- `--resume`: replays the recipe, skipping every step whose key file exists; the first changed step and everything
  after it runs again. Same rule as the Workflow tool's positional cache.
- `--explain`: for each step, one line: step id, module, `when` text with the values it read
  (`hidden_area_share=0.4848 > 0.02 -> run`), cache hit/miss, wall seconds, faces in/out; for `regions`: the claim
  table. The same data is in `run.json` (`trace`).
- `fymesher modules --json` (id, version, kind, class, licence, connectivity, summary) feeds a new README facts block
  `<!-- facts:begin modules -->` in `scripts/docs/refresh_facts.py` (lane L12).

---

## 3. Known-optimal topology templates

### 3.1 What a template is

A template module takes a fitted primitive (from the structure analysis, regularised) + a budget and emits a patch
whose connectivity is **chosen**, not inherited (`Connectivity::SurfaceOnly`). It is a `Solver`: `claim()` = "my
primitive type is in the structure program, accepted, with fidelity P90 <= 2.5 h" (the spike's gate,
`STRUCTURE_SPIKE_v02.md` "Per-term checks"); `run()` = build the patch, conform to the region's boundary polylines.

Output form: **triangles first** (game props), quads where the template is naturally quad (the same code emits quads
and a triangulation rule). Per primitive:

| term | template | poles (irregular vertices) | caps / ends | notes |
|---|---|---|---|---|
| box | 6 grids `nx x ny x nz` (1 x 1 x 1 = the 12-tri box) | 8 corners of valence 3 and nothing else irregular (Euler for a closed genus-0 quad mesh: the sum over vertices of (4 - valence) is 8) | - | rounded box: `k` bevel segments per edge (3.2); corners become 3-sided patches (an octant of a quad-sphere) |
| cylinder | side `n_theta x n_h` quads (`n_h = 1` on straight sides) | cap-dependent | three choices: **(a) n-gon strip** (no centre vertex, `n - 2` tris, slivers at large n), **(b) fan** (centre pole of valence n, `n` tris, even triangles, needed when the cap is shaded smooth), **(c) quad grid cap** (`n_theta = 4 m`: an `m x m` inset grid + one ring of quads, the 'grid fill' pattern; the 4 rim vertices at the grid's corners get valence 3, the interior is regular; only for quad output) | default: (a) for flat caps at <= 24 sides, (b) above, (c) only in quad mode |
| cone | side triangles to the apex; truncated cone = cylinder | apex pole of valence `n_theta` (unavoidable for a sharp apex) | base as cylinder caps | |
| sphere | **icosphere** for triangles (most uniform error per triangle; FROM MEMORY: geodesic subdivisions are the usual near-optimal choice); **cube-sphere** for quads (8 valence-3 poles) | 12 valence-5 (ico) / 8 valence-3 (cube) | - | UV sphere rejected: 2 poles of valence n waste triangles near the poles |
| torus | `n_major x n_minor` quad grid | none (genus 1, all valence 4) | - | not in the spike vocabulary yet (add if FYM-R1 finds it worth it) |
| profile extrusion | profile curve term (lines + arcs) -> profile vertices = line corners + arc segments (3.2); sides = one quad strip per profile segment, 1 quad deep unless the depth needs more for shading | at profile corners only | caps = constrained Delaunay triangulation of the profile polygon (with holes from subtract terms) for triangles; quad caps for convex / rectilinear profiles only | quad-only caps of arbitrary polygons = open (3.4) |
| revolution (lathe) | profile x `n_theta` grid | where the profile meets the axis: fan pole of valence `n_theta`, or a cap patch | | spike has no lathe term yet: needs the revolution-axis test (residual of distances to a fitted axis) |

### 3.2 Parameters from a triangle budget

Chord error: a circular arc of radius `r` and angle `theta` split into `n` straight segments deviates at most
`e = r (1 - cos(theta / (2 n)))`, so the segments needed for a max error `e` are
`n(e) = ceil(theta / (2 acos(1 - e / r)))` (for `e < r`; clamp `n >= 3` for a full circle).

Screen-space error to world error: with a vertical field of view `fov`, image height `H` px, object distance `D`,
one pixel spans `D * 2 tan(fov / 2) / H` world units, so `e_world = max_error_px * D * 2 tan(fov/2) / H`.

Budget mode (no screen spec): one error `e` for the whole asset (equal-error allocation): every template and the
fallback report `tris(e)`; `tris(e)` is monotone decreasing in `e`, so bisection on `e` finds the largest `e` whose
total `<= budget`. Flat faces cost their minimum regardless of `e`; curved terms take the rest. This is the classic
"equal error" rule (FROM MEMORY: the standard LOD allocation idea, e.g. in view-dependent refinement; not a single
paper to cite). The fallback's `tris(e)` comes from its voxel size (section 4.3).

### 3.3 Trimming where terms intersect

Where an add / subtract term meets another, the region boundary is the intersection curve of the two analytic
surfaces:

- plane / plane: a line segment (exact). plane / cylinder: a line (axis parallel), a circle (axis normal) or an
  ellipse (oblique), exact. plane / sphere, plane / cone: conics, exact.
- cylinder / cylinder (T-pipes, bosses on round bodies), cylinder / sphere, general: space curves (a quartic for two
  cylinders). Computed numerically: march along the curve (sample one surface's parameter domain, Newton-solve the
  other's implicit equation), adaptive step by the chord rule in 3.2.

Then the curve becomes a `BoundaryCurve`, discretised once (2.5), and each template **conforms**: it places its grid so
grid lines run along the curve where the curve is a parameter line (circle on a cylinder whose axis is normal to the
face, line along a box face), else it stops its grid one row short and fills the gap with a **transition strip**
(triangles between the last grid row and the curve polyline: a two-polyline zig-zag triangulation by shortest
diagonal, deterministic). For triangle output this is fully solved (CAD tessellation of trimmed surfaces does exactly
this: parameter-domain constrained Delaunay; Shewchuk's Triangle is the classic tool, **its licence is not free for
commercial use (FROM MEMORY: verify)**, so the CDT is reimplemented from the textbook algorithm). For quad-only output
with good flow, trimmed patches are an open research problem (3.4).

### 3.4 When the primitive deviates from the real surface

Two cases, decided by provenance (Addendum 3 c):

- **Scan / artist (fidelity truth):** after building the template, project its vertices to the input surface
  (closest point with normal agreement, as `close.rs:12-13` does), then a fixed-connectivity refit (Hoppe 1993,
  already in `quad/refit.rs`). Gate: P90 distance to the input <= 2.5 h and max <= 6 h (h = median input edge, the
  spike's unit). Fail -> the region goes back to the fallback.
- **Generated (design truth):** do **not** project (projection puts the generator's wobble back). Keep the regularised
  primitive. Guard: **max allowed deviation from input** (proposal: P99 <= 3 h and max <= 1 % of the bbox diagonal;
  owner question 4). Fail -> the regulariser's snap for that term is undone; if the unsnapped term still fails the
  fidelity gate, the region goes to the fallback.

### 3.5 What is solved and what is open (honest)

| part | state |
|---|---|
| fitting planes, spheres, cylinders, cones, tori to points (RANSAC, Schnabel, Wahl, Klein 2007, **FROM MEMORY**) | solved, mature |
| segmentation into primitive regions on clean CAD-like meshes | solved enough on clean input; on rounded / noisy generated meshes the spike shows it is THE weak point (every r3/r4 failure is a missing hypothesis, `STRUCTURE_SPIKE_v02.md` "Search cost") |
| inverse CSG from a clean mesh (InverseCSG, Du et al. 2018, **FROM MEMORY**); evolutionary CSG from point clouds (Fayolle & Pasko 2016; Friedrich et al. 2019, cited by the spike) | research-grade; the spike's beam search reaches the exhaustive optimum on its set |
| tessellating a known primitive to an error bound (chord rule, 3.2) | solved (textbook) |
| triangulating trimmed patches (CDT in the parameter domain) | solved for triangles |
| quad-only meshing of trimmed / arbitrary-polygon caps with good flow | open (quad layout research: QuadWild PAPERS #5, Dual Loops #29, motorcycle graphs #30 are the closest) |
| hidden extents of add terms | proved NOT identifiable from the volume (spike verdict a): a convention, never a measurement |
| fillets / drafts as terms | vocabulary gap (spike: taper FP, fillet approx.) |

---

## 4. The voxel fallback

### 4.1 What "voxel remeshing" means here

`voxel.remesh` (Fallback, class `Any`, `SurfaceOnly`): **signed distance from the cleaned shell -> iso-surface
extraction -> projection -> decimation to the budget**, restricted to a region (with margin) or the whole asset.

1. **Sign.** Inside/outside per grid node: ray-parity / winding number. The spike computes the input's volume as the
   winding number from signed crossings of +z rays (`STRUCTURE_SPIKE_v02.md` "Objective"); that counts a nested
   double shell once and leaves the inward cavity shell empty: exactly what a double-shell blob needs. For open or
   leaky inputs: the generalised / fast winding number (PAPERS #26, #27, reimplement on our BVH) is the robust version.
2. **Distance.** Unsigned distance from `Bvh::closest` (`bvh.rs:261`) only in a narrow band (|d| < 3 cells); outside the
   band only the sign is stored.
3. **Extraction.** Options (one chosen below):
   - Marching cubes (Lorensen & Cline 1987; patent expired) - simple, many slivers, no sharp features.
   - Surface nets (Gibson 1998, **FROM MEMORY**) - one vertex per cell, quads, smooth, no sharp features; easy to make
     manifold on a well-composed solid (the repo already does the well-composed step, `close.rs:10-11`).
   - Dual contouring with QEF on Hermite data (Ju, Losasso, Schaefer, Warren 2002, **FROM MEMORY**) - sharp edges and
     corners, but can be non-manifold and self-intersect.
   - Manifold dual contouring (Schaefer, Ju, Warren 2007, **FROM MEMORY**) - DC with manifold guarantees, more complex.
   - Dual marching cubes (Nielson 2004, **FROM MEMORY**).
   **Choice:** surface nets first (lane L4, small, manifold on a well-composed grid), then DC-style vertex placement
   (QEF from the input's closest points + face normals, clamped to the cell) as a **switch** for sharp regions, with a
   manifold check that falls back to the surface-nets vertex per cell when the QEF vertex folds a face. Manifold DC
   only if that switch fails the bench.
4. **Project** vertices onto the input where the input is close and the normal agrees (as `close.rs:12-13`); keep the
   smooth voxel position over filled gaps.
5. **Decimate** with QEM to the budget (`decimate.rs:149`), crease planes from the features analysis, boundary
   polylines locked (new param: locked vertex set; QEM already supports boundary constraint planes,
   `decimate.rs:27-29`).

This is the reimplementation target for the "VC" baseline too (section 5.4), so the fallback and the baseline share
code: the fallback is "VC-ours" plus feature/curve preservation.

### 4.2 What exists, what is built

| exists | `close.rs` (voxel grid marks, dilate, flood, well-composed, boundary quads, Taubin, projection: `close.rs:1-17`, `close.rs:118` Grid, entry `close.rs:311`); `Bvh::closest`; `decimate`; spike's ray-parity occupancy (Python) |
| built new | SDF narrow band + sign (`voxel/sdf.rs`), surface nets + QEF switch (`voxel/extract.rs`), region mask + margin + locked curves (`voxel/region.rs`), the module (`modules/voxel_remesh.rs`) |

### 4.3 Resolution from the budget

the project’s ladder used voxel sizes of 2 / 1 / 0.5 % of the longest side and picked per LOD by raking MAD with an IoU guard
(`docs/research/SOURCES_GAME_PROPS_v01.md` §3.1 "Voxel-size ladder"). Here: a surface-nets surface has about
`A / s^2` quads (`A` = area, `s` = cell size), i.e. `2 A / s^2` triangles. Decimation keeps quality when it starts from
`k` times the budget (`k` = 4-10; QEM is good at 4-10x reduction, worse beyond). So
`s = sqrt(2 A / (k * budget))`, clamped to `[0.25 %, 2 %]` of the longest side, and the ladder (the 3 rungs around
that `s`) is the bench's sweep. The pick rule is the visible-metric rule of section 5.5, not raking MAD (we have no
renderer).

### 4.4 Sharp features and region boundaries

- Sharp edges: the QEF switch (4.1 step 3) + crease planes in the decimation (`decimate.rs:25-29`).
- Region boundary curves: the zipper (2.5) imprints them; the decimation locks their vertices.
- Thin parts below 2 cells vanish or fuse (game measured it, `SOURCES_GAME_PROPS_v01.md` table "thin parts vanish/fuse"): the
  fallback reports `thin_loss_area_share` (area of the input farther than 1 cell from the output) so the router can
  refine `s` locally or flag it.

### 4.5 Memory at 2 M input triangles (estimate, to be measured in lane L4)

- Input + BVH: the visibility stage on the 2.6 M double shell peaked at 380 MB in total (`docs/perf/visibility_devbox_20261205.csv`), a fair proxy for mesh + flat BVH.
- Dense grid at 0.5 % of the longest side: 200^3 = 8 M nodes: sign bits 1 MB, f32 distances 32 MB.
- At 0.25 %: 400^3 = 64 M nodes: f32 dense = 256 MB. Narrow band in 8^3 bricks (hash map of active bricks) brings it to
  ~band cells only: about `6 A / s^2` nodes, tens of MB.
- Surface nets output before decimation at `k = 8`, budget 8 k: 64 k tris (negligible).
Target: **< 1 GB peak at 2 M input tris at 0.25 %**, declared `bytes_per_tri` checked by the bench (1.4). Dense grid
first (simpler); bricks only if the measurement misses the target.

---

## 5. The benchmark ("nothing is implemented without a number")

### 5.1 Layout and CSV format

```
scripts/bench/
  gen/              synthetic generators (Python, numpy only; deterministic seeds)
    objects.py      spike objects ported (box, cylinder, box_boss, two_boxes, hex_prism, sphere, stone, stone2,
                    l_extrusion, double_shell, taper_hex, fillet_box, occluded_cyl, cavity_sphere, blind_pocket)
    assemblies.py   CSG assemblies (3-8 terms), repeated instances, mirror pairs
    degrade.py      the Addendum-3 degrader (5.2)
    sets.py         writes set manifests: items + class labels + truth type
  run.py            runs arms x items x budgets, each under timeout + prlimit + /usr/bin/time -v, sequential
  baselines/        vertex clustering, VC-ours ladder, optional Blender arms (orch-res run blender --)
  score.py          calls `fymesher bench-score` (5.3) and writes the CSV
  manifest/*.json   set definitions (committed); meshes are generated into $TMPDIR, never committed
docs/bench/*.csv    committed results (NOT docs/perf/: see below)
```

**Why not `docs/perf/`:** `refresh_facts.py` renders every non-identity CSV there as a before/after peak table and
raises `CollectError` when a `(mesh, stage)` has no `x0` / `xn` row with a peak (`refresh_facts.py:398-403`). A quality
table would break `--check`. Lane L12 adds a `bench` facts block that renders `docs/bench/*.csv` per class.

CSV format (same provenance convention as `docs/perf`: `#` lines `title`, `measured`, `inputs`, `commit`, `host`,
`date`, `reproduce`, parsed by `_read_perf`, `refresh_facts.py:351-359`), columns:

```
set,class,item,truth,budget,arm,module_version,rc,tris_out,
haus_vis,mean_vis,haus_all,mean_all,normal_dev_vis_deg,normal_dev_vis_p95_deg,
sil_iou_mean,sil_iou_min,hidden_tri_share,manifold,watertight,components_out,
quad_share,singularities,bake_miss_share,bake_wrong_share,bake_normal_err_deg,
claimed_area_share,false_claim_area_share,max_dev_from_input,wall_s,peak_kb
```

Distances are divided by the item's bbox diagonal (unit-free). `truth` = `input` (fidelity) or `design` (Addendum 3).

### 5.2 Inputs

**Synthetic with ground truth (committed generators, generated on demand):**

| class label | items |
|---|---|
| planar_hard | box, two_boxes, blind_pocket, cavity_sphere (box part), l_extrusion, assemblies of boxes |
| revolution | cylinder, sphere, occluded_cyl, cones, lathe profiles (new), tori (new) |
| extrusion | hex_prism, l_extrusion, extruded arc profiles (new) |
| organic | stone, stone2, noise-displaced spheres (new) |
| thin_shell | open sheets, thin-walled boxes (new) |
| assembly | box_boss, CSG assemblies, repeated instances |
| double_shell | double_shell, `scripts/perf/double_shell_ico.py` |
| out-of-vocabulary controls | taper_hex, fillet_box (must be abstained on or flagged) |

Each at rounding 0-4 voxels and noise 0-0.2 % (the spike's axes), at 3 sizes (20 k / 200 k / 2 M tris).

**The degrader (Addendum 3 b):** clean design (program JSON + exact mesh) -> degraded mesh, with a log of what was
done: relation jitter (rotate parts 0.5-2 deg, scale radii +-1-3 %, offset coaxial axes 0.5-2 h, break equal spacing),
lumpy rounding (rounding radius varying along an edge), wobble (low-frequency normal displacement on straight edges
and circles), fused parts (blend unions), double shells (inner copy at 0.97), hidden junk (internal floating
components), then a voxel remesh at a TRELLIS-like grid (768 over the longest side; `SOURCES_GAME_PROPS_v01.md` §1.5 item 9).
Scored against the clean design (`truth=design`) and guarded by `max_dev_from_input`.

**Repo-local real meshes (local only, never committed; they are derivatives of private game props, untracked under the
main checkout's `out/`; precedent: the V1 crate row in `docs/perf/visibility_devbox_20261205.csv`):**

| file (main checkout) | tris | size | class (proposed) |
|---|---:|---:|---|
| `out/m1_v02/barrel/clean_v01.glb` | 4,433,426 | 79.8 MB | revolution |
| `out/m1_v02/cooler/clean_v01.glb` | 4,931,482 | 88.8 MB | planar_hard / assembly (moulded) |
| `out/m1_v02/crate/clean_v01.glb` | 9,077,141 | 163.5 MB | planar_hard / assembly |
| `out/m1_v02/shotgun/clean_v01.glb` | 566,124 | 10.2 MB | assembly |
| `out/m1_v02/barrel/eq_voting_11374_v01.glb` | 11,370 | 0.2 MB | revolution (work copy) |
| `out/m1_v02/cooler/eq_voting_12998_v01.glb` | 13,986 | 0.3 MB | planar_hard |
| `out/m1_v02/crate/eq_voting_66998_v01.glb` | 73,325 | 1.4 MB | planar_hard |
| `out/m2r2_v01/gate/{barrel,crate}_work16k_v01.glb` | 15,980 / 14,937 | 0.3 MB | revolution / planar_hard |

(Triangle counts read from the GLB accessor headers in this job.) Licence: game project assets, private; the bench may
read them locally and name them in a CSV, nothing else (owner question 1). `examples/` has only
`quickstart/icosphere.obj` (1,280 tris) and `guides/make_cylinder.py` (2,400 tris): both usable, both trivial.

**Public datasets (candidates only, nothing downloaded; licences FROM MEMORY, to be verified by FYM-R1):**
Thingi10K (per-file licences, mixed CC), ABC (Onshape public CAD; terms to read), Fusion 360 Gallery reconstruction set
(sketch + extrude programs: ideal ground truth for program search; research licence), DeepCAD (derived from ABC),
Stanford 3D Scanning Repository (scans; research use), Objaverse / Objaverse-XL (per-object CC licences), generated
samples from TRELLIS (MIT code; output terms to read) or Hunyuan3D (Tencent licence excludes the EU, as BPT in
`docs/PAPERS.md` #19: skip).

### 5.3 Metrics (all in Rust, one new CLI command `fymesher bench-score <ref> <cand> [--design <mesh>] --json`)

| metric | how | exists? |
|---|---|---|
| two-sided Hausdorff, mean | area samples both ways | yes, `metrics.rs:153` |
| visible-only Hausdorff / mean | the same samples, weighted by the visibility score of the face they lie on (reference samples by the reference's score, candidate samples by the candidate's); "visible" = score >= 0.05 (a `HIDDEN_THRESHOLDS` value, `visibility.rs:361`) | new: needs the sample's face id (sampler `quad/refit.rs` `sample_surface` returns positions; extend it to return faces) |
| normal deviation (all / visible), mean and p95 | angle between the candidate face normal at a sample and the reference face normal at its closest point (`Hit.prim`, `bvh.rs:89`) | new, small |
| silhouette IoU from N views (render-free) | orthographic coverage masks: rasterise every triangle's 2D projection into a W x W bit mask (W = 512) per view, no depth needed (a silhouette is coverage); IoU per view; report mean and min. Views = the visibility module's direction set (`view_directions`, `visibility.rs:174`), 32 views. This is the render-free analogue of the project’s S1 IoU | new (rasteriser ~150 lines) |
| hidden-triangle share of the output | `hidden_share(out).never_seen count share` | yes, `visibility.rs:429` |
| manifold / watertight / components | `topology_report` | yes |
| quad share, singularities | `PolyCheck`, `valence_stats` (`quad/mod.rs:487`) | yes |
| bake proxy | **no baker in the repo** (grep: `bake` appears only in comments, `io.rs:2`, `lib.rs:4`). Cheapest sound proxy = simulate the normal-map bake's ray step: from candidate samples, cast along the candidate normal both ways within a cage of 0.02 x size (the project’s bake cage, `docs/m6/BENCH_v02.md` "Bake line") to the reference; `bake_miss_share` = no hit; `bake_wrong_share` = hit whose normal differs > 60 deg from the closest-point normal (hit the wrong sheet); `bake_normal_err_deg` = mean angle between hit normal and closest-point normal on correct hits. A real bake reproduces the reference normal where the ray hits the right surface, so these three numbers are what goes wrong | new, uses `Bvh::first_hit` (`bvh.rs:565`) |
| design truth | the same metrics against the clean design mesh + `max_dev_from_input` (P99 and max, candidate -> degraded input) | new combination |
| claims | `claimed_area_share`, `false_claim_area_share` (claimed area whose true label is another class, or whose fidelity fails against truth) | new, from the run trace |
| wall, peak RSS | `/usr/bin/time -v` around each run, like `docs/perf` | method exists |

Raking-light MAD (game) needs a renderer; normal deviation on visible samples is its geometric stand-in. Colour MAD
needs a bake: out of scope until a baker exists (parking lot item "Own CPU bake", `docs/ROADMAP.md`).

### 5.4 Baselines (in the table from day one)

| arm | what | notes |
|---|---|---|
| `qem` | `fymesher decimate --target-faces N` (`decimate.rs:149`) | ours; stalls on open / high-genus props (M6: `docs/status/M6.md` §M6.2) - the stall is itself a measured result |
| `vclust` | vertex clustering (Rossignac & Borrel 1993, **FROM MEMORY**): grid-cluster vertices, keep the QEM-optimal representative per cell, drop degenerate faces | new, small (S); the classic floor |
| `vc_ours` | the voxel + COLLAPSE ladder reimplemented from its description: voxel at 2 / 1 / 0.5 % of the longest side -> QEM to the budget; pick per budget by the visible-metric rule with a silhouette-IoU guard of best - 0.01, ties to the coarser rung; stall guard > 1.02 x budget -> retry with a second pass, then drop islands < 0.1 % area up to 2 % total (`SOURCES_GAME_PROPS_v01.md` §3.1 "Voxel-size ladder"; the project’s voxel step was Blender's remesher, ours is section 4, so it is labelled `vc_ours`, never "the project’s lane") | built from lane L4's code; until then via Blender (next row) |
| `blender_voxel`, `blender_decimate`, `blender_quadriflow` | via `orch-res run blender --` | optional, slow; only on the small sets |
| `meshopt` | meshoptimizer's simplifier | `meshopt` crate is MIT/Apache per crates.io metadata (`docs/PAPERS.md` "Rust ecosystem", not a LICENSE read) and is not in `Cargo.lock`; it compiles C++ sources, which breaks the README's "no C++ dependencies" build claim. So: optional, in a separate bench-only crate behind a feature, or via its Python package. Owner question 5 |
| `quad_a` | current route A | for the quad rows only |

### 5.5 The win rule (per problem class) and acceptance tests

Notation: item set `S_C` = items (or, inside hybrids, regions) labelled class `C`; budgets `B = {500, 2000, 8000}`;
`best_C(b)` = the best baseline on class `C` at budget `b` per metric (per item). Primary metric = `mean_vis`
(design truth where the label says so); guards = `sil_iou_min`, `haus_vis`, manifoldness.

**Module win (class C):** a module wins its class when, at equal budget (output tris <= 1.02 x budget, the project’s budget
tolerance `SOURCES_GAME_PROPS_v01.md` "Budget rule"):
1. `mean_vis` <= 0.95 x `best_C` on >= 70 % of the (item, budget) pairs in `S_C`;
2. no pair worse than 1.10 x `best_C` on `mean_vis`, or worse than `best_C - 0.01` on `sil_iou_min`;
3. manifold / watertight never worse than the best baseline on the same pair;
4. on design-truth items, `max_dev_from_input` within the guard (3.4).
(Margins 5 % / 70 % / 10 % / 0.01 are starting values: owner question 3.)

**Module abstains (outside C):** on every item not labelled `C`:
1. `false_claim_area_share` <= 2 % (area it claims that is not its class, or fails truth fidelity);
2. the router with the module enabled is not worse than with it disabled on any metric beyond the metric's noise
   floor (the dense sampler's seed-to-seed spread, measured once per item with 3 seeds and stored).

**Router (the full mixed set):** the hybrid recipe must be (1) never worse than the fallback-only recipe on any item
beyond the noise floor, and (2) better (the module win rule, 5 %) on >= 70 % of the items where some module claims
>= 20 % of the visible area.

**Acceptance test per module (lane template):** a manifest `scripts/bench/manifest/<module>.json` naming its class set
and out-of-class control set; `run.py --module <id>` produces `docs/bench/<module>_<date>.csv`; a Python test checks the
win and abstain rules on that CSV (so a CSV that does not win cannot be committed as "implemented": the catalogue row
status stays `candidate`).

---

## 6. Build order

### 6.1 Lanes (dependency-ordered)

| lane | what | files | acceptance | size | depends on |
|---|---|---|---|---|---|
| **L1a** golden capture | the legacy golden-hash test (1.5), on the unmigrated code | `crates/fymesher-cli/tests/legacy_golden.rs`, `tests/golden/legacy_v1.json` | green on main; red on a deliberate 1-line change | S | - |
| **L1b** Asset / Module / Report / registry + migration | 1.2-1.5; `fymesher run` (linear recipes, `run` steps only), `fymesher modules`; legacy subcommands become recipe wrappers | `core/src/{asset,module,registry}.rs`, `core/src/modules/*.rs`, `core/recipes/*.json`, `cli/src/main.rs` (dispatch) | L1a goldens unchanged; `fymesher run builtin:*` = same hashes; registry tests 1.4 green | L | L1a |
| **L2** bench harness + metrics + baselines | 5.1, 5.3, 5.4 (`qem`, `vclust`, Blender arms optional); `fymesher bench-score` | `scripts/bench/{run,score}.py`, `scripts/bench/baselines/`, `core/src/metrics.rs` (new fns), `cli/src/bench_score.rs` | determinism: two runs give byte-equal CSV rows except wall/peak; metric unit tests (silhouette of a cube from an axis view = exact square; normal deviation 0 for identical meshes; bake proxy 0 miss on identical meshes) | M | none (calls the CLI): **parallel with L1b** |
| **L3** generators + degrader + set manifests | 5.2 | `scripts/bench/gen/*.py`, `scripts/bench/manifest/*.json`, pytest | the spike's objects reproduce the spike's GT programs; the degrader's log matches what it did; seeds deterministic | M | **parallel with L1b, L2** |
| **L4** voxel fallback | section 4; also gives `vc_ours` | `core/src/voxel/{sdf,extract,region}.rs`, `core/src/modules/voxel_remesh.rs` | manifold + watertight output on all synthetic items; double shell -> one shell; `vc_ours` row on every class; < 1 GB at 2 M tris (bench) | M-L | L1b (interface; can start as plain functions in parallel) |
| **L5** visibility-weighted decimate | QEM with per-face weights from `Visibility` (hidden faces' quadrics scaled down, so hidden detail goes first) | `core/src/decimate.rs` (new optional field, default None = byte-identical), `core/src/modules/decimate.rs` | goldens unchanged with weights off; wins `mean_vis` vs `qem` on `double_shell` + `assembly` classes (5.5) | S-M | L1b, L2 |
| **L6** structure analysis (`fymesher structure --json`) | port of the spike: segmentation, planar loops, primitive solids, hypotheses, occupancy by ray parity on a 2 h grid, packed-bit beam search (width 8, lambda 0.01), per-term fidelity / draft / hidden-extent interval, curve terms (MDL), guide export | `core/src/structure/{segment,loops,primitives,hypotheses,occupancy,search,curves,guides}.rs`, `core/src/modules/structure.rs` | the spike's own acceptance: >= 48/55 exact programs at lambda 0.01, 0 accepted terms on the stones, taper rejected by a draft gate, all guide files pass `validate-guides` (`STRUCTURE_SPIKE_v02.md` "Smallest first Rust deliverable") | L | L1b (for the module wrapper; the algorithm files can start in parallel), L3 (test objects) |
| **L7** relation regularisation | 6.2 below | `core/src/structure/relations.rs`, `core/src/modules/regularise.rs` | on degrader output: recovers >= 90 % of the injected relations with <= 5 % false snaps (snapped pairs that were not related in the design); design-truth `mean_vis` improves vs unregularised | M | L6, L3 |
| **L8** templates box / cylinder / extrusion | section 3 (triangles first) | `core/src/template/{box,cylinder,extrusion,cdt,chord}.rs`, `core/src/modules/template_*.rs` | per class (planar_hard, revolution, extrusion): win rule 5.5 vs best baseline; abstain on organic + controls | M each | L6, L1b; L7 for generated items |
| **L9** regions + router per-region execution + conditions + `--explain` + cache/resume | 2.2-2.6 | `core/src/router/{recipe,cond,regions,exec,cache}.rs` | unit tests of the condition parser; a 2-region synthetic run whose `--explain` names every claim; resume skips unchanged steps (counted) | M | L1b |
| **L10** stitch (exact path + zipper + `stitch.check`) | 2.5 | `core/src/stitch/{polyline,zipper,check}.rs` | I1-I5 hold on every synthetic hybrid output; union manifold + watertight; a deliberately misaligned pair gets zipped | M-L | L9, L4, L8 |
| **L11** hybrid recipe end to end | `builtin:hybrid-v1` on the synthetic set (+ local real props as info rows) | `core/recipes/hybrid_v1.json`, bench manifest | router rule 5.5 on the full mixed synthetic set | M | all above |
| **L12** catalogue + README facts (modules, bench) | 6.3; `refresh_facts.py` blocks `modules` and `bench` | `docs/CATALOGUE.json`, `docs/CATALOGUE.md` (generated), `scripts/docs/refresh_facts.py`, its tests | `--check` green; a bench CSV with a missing column fails `--check` | S | catalogue format: none (**start first**, FYM-R1 fills it); facts blocks: L1b, L2 |

**Parallel vs serial:** L1a first (tiny). Then three parallel tracks on disjoint files: **L1b** (core framework + CLI
dispatch), **L2** (scripts/bench + new metric functions in `metrics.rs` + a new CLI file), **L3** (Python generators)
and **L12-catalogue**. `main.rs` is touched by L1b and L2 (one dispatch line each): L2 adds its command in its own file
and one line, merged after L1b. Once L1b is in: **L4, L5, L6, L9** in parallel (different files; L5 touches
`decimate.rs`, L4 uses it read-only). Serial chain after that: L6 -> L7 -> L8 -> L10 -> L11. `lib.rs` and
`registry.rs` get one line per lane: trivial merges.

### 6.2 Relation regularisation (Addendum 3 a)

`regularise.relations` (Regulariser, `SurfaceOnly`): input = the structure program (terms with axes, normals, centres,
radii, extents) + curve terms; output = the same program with near-relations snapped, plus a `RelationSet` (what was
snapped, by how much). Relations: parallel / orthogonal / coplanar (planes, axes), coaxial / concentric, equal radius /
size, equal spacing and patterns (1D arrays, circular arrays), mirror and rotational symmetry, repeated instances.

Method (GlobFit-style, Li et al. SIGGRAPH 2011, **FROM MEMORY**): (1) candidate relations by clustering parameters
(orientation clustering on the sphere, radius clustering, axis-line clustering) within tolerances tied to h; (2) accept
a relation group only when it passes an **MDL / significance rule**: the description with the relation (shared
parameter + per-member residuals) is shorter than without it, and the fit residual after the snap stays within the
fidelity gate (P90 <= 2.5 h) for every member; (3) solve the constrained refit (a small nonlinear least squares with
the accepted relations as hard constraints, `faer` is in the tree, `crates/fymesher-core/Cargo.toml` deps); (4) the
**max-deviation guard** (3.4) against the input. Prior art to verify (FYM-R1): GlobFit (2011), RAPter (Monszpart et al.
2015), symmetry detection (Mitra, Guibas, Pauly 2006), regularity in CAD reverse engineering (Benko, Varady et al.),
sketch constraint recovery; newer learned work. All **FROM MEMORY**.

### 6.3 Catalogue format (FYM-R1 drops rows in)

`docs/CATALOGUE.json` (machine; validated by a pytest) + `docs/CATALOGUE.md` (generated table, by `refresh_facts.py`).

```json
{ "catalogue": 1,
  "rows": [
    { "id": "C-0001",
      "paper": "Garland & Heckbert, Surface Simplification Using Quadric Error Metrics",
      "year": 1997, "venue": "SIGGRAPH", "url": "", "doi": "",
      "problem_class": ["any"],
      "role": "transform",
      "status": "implemented",
      "module_id": "decimate.qem",
      "decision": "reimplement",
      "reference_code": [ { "url": "", "licence": "MIT", "verified": true } ],
      "applicability": "any manifold triangle mesh; abstain: none (general-purpose)",
      "connectivity": "preserving",
      "bench": [ { "csv": "docs/bench/qem_20261210.csv", "class": "any", "result": "baseline" } ],
      "papers_md_row": 2,
      "from_memory": false,
      "notes": "" } ] }
```

Field rules: `problem_class` is **mandatory** and non-empty (values = `ProblemClass` names, `any` allowed only for
roles transform / fallback / analysis / metric); `role` in {analysis, transform, solver, fallback, stitch,
regulariser, metric}; `status` in {candidate, in_progress, implemented, rejected, parked}; `implemented` requires
`module_id` (must exist in `fymesher modules --json`) and at least one `bench` entry whose CSV exists; `rejected`
requires `notes` with the reason; `decision` uses the `docs/PAPERS.md` key (port / reimplement / reference / skip);
`result` in {win, tie, lose, untested, baseline}. `docs/PAPERS.md` rows map by `papers_md_row` (kept; the catalogue
supersedes it for new rows).

---

## 7. Risks, and what I would cut first

| risk | why it matters | mitigation |
|---|---|---|
| **Hypothesis generation on real rounded meshes** | every spike failure at rounding 3-4 is a missing hypothesis; the program search was never run on a real prop (`STRUCTURE_SPIKE_v02.md` "What would still need research") | L6 measures on the local props early (info rows); the router degrades to fallback-only when coverage is low, so a weak L6 costs nothing but the win |
| **The fallback is the product on most real props** | the project’s finding: voxel + COLLAPSE beat every remesher (`docs/PAPERS.md` last section); M6 0/5 | build L4 early and make `vc_ours` the honest baseline; if the hybrid never beats it on real props, the answer is "use the fallback", which is still a usable tool |
| **Stitching is where hybrids break** (T-junctions, slivers, folds at the seam) | a single non-manifold seam fails the integrity gate | exact-polyline contract + I1-I5 check on every run; zipper only as repair |
| **Byte-identity of the migration** costs time on the quad path (many internal stages) | wrapping whole stages keeps bytes; splitting them later is where drift enters | wrap whole in L1b; every later split behind the goldens |
| **Metric proxies differ from the project’s renderer-based metrics** | wins on our proxies might not be wins on renders | silhouette IoU and visible normal deviation are the geometric cores of S1 IoU and raking MAD; a Blender render check (optional arm) on the small set calibrates once |
| **Generated-mesh "intent" can invent shape** | regularisation snaps a real difference away | MDL significance + max-deviation guard + design-truth bench with a degrader whose log is the answer key |
| **Memory at 31 M tris** | voxel grid + BVH + structure grids | per-module `bytes_per_tri` declared and checked; heavy runs on the benchmark server only (`project notes`) |
| **Scope creep into quads** | the M3/M4 history shows quads eat weeks | templates emit triangles first; quad variants only after the triangle path wins |

**Cut first (in order):** (1) quad output of templates (triangles only), (2) on-disk cache / resume (keep in-memory
caching), (3) Blender and meshopt baseline arms (keep `qem`, `vclust`, `vc_ours`), (4) DC / QEF sharp switch in the
fallback (surface nets + crease-plane decimation only), (5) lathe / torus / cone templates (keep box, cylinder,
extrusion), (6) the general space-curve trimming (keep exact plane/quadric intersections). Never cut: the golden
byte-identity test, the per-class win / abstain rule, the stitch invariants check.

---

## Appendix A: decisions taken in this design, with the rejected alternative

| # | decision | rejected alternative (why) |
|---|---|---|
| 1 | one `Module` trait with a `kind` and default methods | seven traits (`Analysis`, `Transform`, ...): more ceremony per paper, the registry needs trait objects of each |
| 2 | typed `Analysis` enum in the cache, keyed by (kind, producer, params hash) + surface hash | `dyn Any` cache (not serialisable, no deterministic dump) |
| 3 | params = typed serde structs behind `serde_json::Value`; `params_doc()` static list | a JSON-schema crate (new dependency; the docs list is enough for `fymesher modules`) |
| 4 | migration wraps existing stages whole; CLI orchestration moves into modules unchanged | splitting stages during migration (bytes drift; no way to tell a bug from a refactor) |
| 5 | golden-hash test captured before the migration (L1a) | comparing old and new code paths at runtime (needs both kept forever) |
| 6 | recipes in JSON, conditions as a tiny expression language over named measurements | TOML (new dep, second syntax) / embedded scripting (Lua, Rhai: arbitrary code, non-deterministic risks) |
| 7 | curves discretised once by the router; both sides reproduce the polyline; zipper only as repair | each side meshes its own boundary and a zipper always reconciles (slivers, T-junctions on every seam) |
| 8 | voxel fallback = SDF (ray-parity sign) + surface nets + QEF switch + QEM; dense grid first | manifold DC from the start (complex, slower to a first number) / OpenVDB (C++ dependency) |
| 9 | bench CSVs in `docs/bench/` with their own facts block | `docs/perf/` (its renderer requires before/after peak rows: `--check` would fail) |
| 10 | win rule per class with an abstain rule; only the router is judged on the full set (Addendum 2) | one global win rule (a planar solver could never win on round objects, so nothing would ship) |
| 11 | provenance decides truth (input vs design) and which modules may use input connectivity | always fidelity to input (rewards reproducing generator artefacts) |
| 12 | catalogue as JSON + generated Markdown | Markdown table only (cannot be validated against `fymesher modules` and bench CSVs) |
