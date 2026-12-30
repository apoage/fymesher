//! The asset a router pipeline works on (ROUTER_v02 1.2, FYM-L1b-1): one shared surface (`Arc`, never copied on
//! read, M4), named reference surfaces, the analysis cache (typed values keyed by content address, evictable), router
//! state (`Regions`, M1), artefacts and the step trace. Frozen interface: later lanes add modules, loaders and
//! writers, never change these types without a reviewed ROUTER_v03.

#![warn(missing_docs)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

use crate::{mesh::TriMesh, quad::poly::PolyMesh, regions::Regions, registry::Registry, Error, Result};

/// Build identity: crate version + git sha (+ "-dirty"), part of every on-disk cache key (S3, M7). Taken from the
/// compile-time environment variable `FYMESHER_BUILD_ID` when set; otherwise "<version>+unknown", which the
/// resume logic (L9) treats as unsafe to reuse.
pub const BUILD_ID: &str = match option_env!("FYMESHER_BUILD_ID") {
    Some(s) => s,
    None => concat!(env!("CARGO_PKG_VERSION"), "+unknown"),
};

/// FNV-1a 64 content hash (`visibility::fnv1a64` is the byte-stream version).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct Hash64(pub u64);

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// FNV-1a 64 accumulator: `bytes` hashes byte by byte; `word` folds one 64-bit word per step (the word-wise FNV of
/// `Surface::content_hash`, ~8x fewer multiplies on large arrays). Every numeric value is hashed by its LE bits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fnv(u64);

impl Fnv {
    pub(crate) fn new() -> Self {
        Fnv(FNV_OFFSET)
    }
    pub(crate) fn bytes(&mut self, b: &[u8]) -> &mut Self {
        for &x in b {
            self.0 = (self.0 ^ x as u64).wrapping_mul(FNV_PRIME);
        }
        self
    }
    pub(crate) fn word(&mut self, w: u64) -> &mut Self {
        self.0 = (self.0 ^ w).wrapping_mul(FNV_PRIME);
        self
    }
    pub(crate) fn f64(&mut self, x: f64) -> &mut Self {
        self.word(x.to_bits())
    }
    pub(crate) fn f32(&mut self, x: f32) -> &mut Self {
        self.word(x.to_bits() as u64)
    }
    pub(crate) fn usize(&mut self, x: usize) -> &mut Self {
        self.word(x as u64)
    }
    /// Length-prefixed string, so concatenations cannot collide.
    pub(crate) fn str(&mut self, s: &str) -> &mut Self {
        self.usize(s.len()).bytes(s.as_bytes())
    }
    pub(crate) fn v3s(&mut self, v: &[[f64; 3]]) -> &mut Self {
        self.usize(v.len());
        for p in v {
            self.f64(p[0]).f64(p[1]).f64(p[2]);
        }
        self
    }
    /// Canonical JSON (keys sorted recursively) of a serialisable value.
    pub(crate) fn json<T: serde::Serialize + ?Sized>(&mut self, v: &T) -> &mut Self {
        let c = match serde_json::to_value(v) {
            Ok(v) => canonical_json(&v),
            Err(e) => serde_json::Value::String(format!("<unserialisable: {e}>")),
        };
        let s = serde_json::to_string(&c).unwrap_or_default();
        self.str(&s)
    }
    pub(crate) fn finish(&self) -> Hash64 {
        Hash64(self.0)
    }
}

/// The same JSON value with every object's keys sorted (recursively), independent of serde_json's map feature.
pub(crate) fn canonical_json(v: &serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let mut out = serde_json::Map::new();
            for k in keys {
                out.insert(k.clone(), canonical_json(&m[k]));
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(canonical_json).collect()),
        x => x.clone(),
    }
}

/// The surface is shared, never copied on read (M4). Cloning a Surface clones an Arc.
#[derive(Clone, Debug)]
pub enum Surface {
    /// a triangle mesh
    Tri(Arc<TriMesh>),
    /// a polygon (quad-dominant) mesh
    Poly(Arc<PolyMesh>),
}

impl Surface {
    /// The triangle mesh; `Err(Invalid)` on a polygon surface.
    pub fn tri(&self) -> Result<&TriMesh> {
        match self {
            Surface::Tri(m) => Ok(m),
            Surface::Poly(_) => Err(Error::Invalid("this step needs a triangle surface, the current one is a polygon mesh".into())),
        }
    }
    /// Number of faces (triangles or polygons).
    pub fn n_faces(&self) -> usize {
        match self {
            Surface::Tri(m) => m.n_faces(),
            Surface::Poly(m) => m.faces.len(),
        }
    }
    /// Feed canonical surface bytes (tag + LE f64 positions + LE u32 indices) into `h`.
    pub(crate) fn hash_into(&self, h: &mut Fnv) {
        match self {
            Surface::Tri(m) => {
                h.word(0).v3s(&m.positions).usize(m.triangles.len());
                for t in &m.triangles {
                    h.word(t[0] as u64).word(t[1] as u64).word(t[2] as u64);
                }
            }
            Surface::Poly(m) => {
                h.word(1).v3s(&m.positions).usize(m.faces.len());
                for f in &m.faces {
                    h.usize(f.len());
                    for &v in f {
                        h.word(v as u64);
                    }
                }
            }
        }
    }
    /// Canonical content hash: LE f64 positions + LE u32 indices, face order as stored, folded word-wise (one FNV
    /// step per value; ~0.2 s at 31 M tris, estimate). A tag word separates Tri from Poly; Poly faces are
    /// length-prefixed. Used for disk keys only; in-memory validity uses `Asset::surface_gen`.
    pub fn content_hash(&self) -> Hash64 {
        let mut h = Fnv::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Where the mesh came from: decides which truth applies and which modules may use input connectivity (1.6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provenance {
    /// a scan (reconstructed surface)
    Scan,
    /// artist-made
    Artist,
    /// produced by a generator (e.g. image-to-3D)
    Generated,
    /// a synthetic test mesh
    Synthetic,
    /// not declared (default)
    #[default]
    Unknown,
}

/// The four load semantics that exist today (ROUTER_v02 0.1), as data (M5).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", tag = "mode", content = "tol")]
pub enum Weld {
    /// load_checked only (features/field `--weld < 0`, clean's input)
    Raw,
    /// + TriMesh::weld(0.0) (CLI `load`, tol <= 0)
    Exact,
    /// + TriMesh::weld(tol), tol > 0 (CLI `load`, tol > 0)
    Tol(f64),
    /// + visibility::weld_keep_faces (face count and order kept)
    KeepFaces(f64),
}

/// How `Asset::load` reads a file (serialisable: hashed into the step-0 key, 2.6).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadOpts {
    /// the load semantics
    pub weld: Weld,
    /// where the mesh came from (default `Unknown`)
    #[serde(default)]
    pub provenance: Provenance,
}

/// Named reference surfaces (M4). "source" = as loaded (after the load weld); "cleaned" = the surface after the
/// step the recipe marks `"ref": "cleaned"`; recipes may add names (`[a-z_]+`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct RefName(pub String);

/// Where a cached analysis lives: on the current main surface, or on a named reference surface.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
pub enum Scope {
    /// the current main surface
    Main,
    /// a pinned reference surface
    Ref(RefName),
}

/// The input file: path, FNV of the input FILE bytes, size.
#[derive(Clone, Debug)]
pub struct InputInfo {
    /// the input path as given
    pub path: PathBuf,
    /// FNV of the input FILE bytes
    pub file_hash: Hash64,
    /// file size in bytes
    pub bytes: u64,
}

/// A named side output of a step ("lod1", "work", "regions", ...): a surface, files, and / or JSON.
#[derive(Clone, Debug, Default)]
pub struct Artefact {
    /// a side surface (e.g. an LOD)
    pub surface: Option<Surface>,
    /// files the step wrote
    pub files: Vec<PathBuf>,
    /// structured side output
    pub json: Option<serde_json::Value>,
}

/// Process-unique id of each `Asset` instance: `(epoch, surface_gen)` names one surface state across instances (a
/// module that overwrites `*cx.asset` gets a new epoch, so a value provided before is never cached as current).
static NEXT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// File-vertex map captured from a `Weld::Exact` load (FYM-T38v Decision d) so router decimation steps with controls
/// never re-read the input file. `orig_hash` is populated lazily on the first surface mutation so `gen == 0` pays zero
/// hashing cost and a no-op earlier step (`topo.split_pinch` with 0 splits, or unchanged `clean.t210`) still matches
/// without re-reading disk.
struct LoadedFileMap {
    map: Arc<crate::drivers::load::FileVertexMap>,
    orig_verts: usize,
    orig_faces: usize,
    orig_hash: Option<Hash64>,
}

/// The asset a pipeline works on: the main surface (shared, never copied on read), its generation counter, named
/// reference surfaces, the analysis cache, the router state (`Regions`), artefacts and the step trace.
pub struct Asset {
    surface: Surface,
    /// +1 on every replace / in-place edit; in-memory validity (S3)
    surface_gen: u64,
    /// process-unique instance id (see `NEXT_EPOCH`)
    epoch: u64,
    /// OnceLock: Asset is Sync (S3)
    surface_hash: OnceLock<Hash64>,
    /// Optional per-corner wedge attributes (`uv0`, `normal`, `color0`, `material`/`materials`), cleared on geometry
    /// replacement unless updated alongside the surface (FYM-A3v).
    attrs: Option<Arc<crate::attrs::WedgeAttrs>>,
    /// name -> (surface, the gen it was pinned at)
    refs: BTreeMap<RefName, (Surface, u64)>,
    cache: Cache,
    /// ROUTER STATE (M1): one home; cleared by replace_surface
    regions: Option<Regions>,
    artefacts: BTreeMap<String, Artefact>,
    /// optional file-vertex map carried from `Asset::load_with_file_vertex_map` (FYM-T38v)
    file_vmap: Option<LoadedFileMap>,
    /// where the mesh came from (1.6)
    pub provenance: Provenance,
    /// the input file, when loaded from one
    pub input: Option<InputInfo>,
    /// feeds --explain and run.json
    pub trace: Vec<StepRecord>,
}

impl Asset {
    /// The ONLY constructor from a file (M5): loader by extension -> load_checked validation -> weld variant
    /// (`drivers::load::load`), then a fresh asset (`from_mesh`: new epoch, gen 0) with `input` = the path as given,
    /// the FNV-1a 64 of the file's bytes (read again after the load) and the file size. Errors are the CLI's
    /// (`Err(Invalid)`), e.g. the unsupported-extension message lists the registered extensions in registration order.
    pub fn load(path: &Path, opts: &LoadOpts, reg: &Registry) -> Result<Asset> {
        let m = crate::drivers::load::load(path, opts.weld, reg)?;
        let cannot = |e: std::io::Error| Error::Invalid(format!("cannot read input file '{}': {e}", path.display()));
        let mut f = std::fs::File::open(path).map_err(cannot)?;
        let bytes = f.metadata().map_err(cannot)?.len();
        let file_hash = Hash64(crate::visibility::fnv1a64(&mut f).map_err(cannot)?);
        let mut a = Asset::from_mesh(m, opts.provenance);
        a.input = Some(InputInfo { path: path.to_path_buf(), file_hash, bytes });
        Ok(a)
    }

    /// Like [`Asset::load`], and when `opts.weld` is [`Weld::Exact`] also captures the input file's
    /// [`crate::drivers::load::FileVertexMap`] during the single load so router decimation steps with controls never
    /// re-read the input file (FYM-T38v Decision d).
    pub fn load_with_file_vertex_map(path: &Path, opts: &LoadOpts, reg: &Registry) -> Result<Asset> {
        if opts.weld != Weld::Exact {
            return Asset::load(path, opts, reg);
        }
        let (m, vmap) = crate::drivers::load::load_exact_with_vertex_map(path, reg)?;
        let orig_verts = m.n_verts();
        let orig_faces = m.n_faces();
        let cannot = |e: std::io::Error| Error::Invalid(format!("cannot read input file '{}': {e}", path.display()));
        let mut f = std::fs::File::open(path).map_err(cannot)?;
        let bytes = f.metadata().map_err(cannot)?.len();
        let file_hash = Hash64(crate::visibility::fnv1a64(&mut f).map_err(cannot)?);
        let mut a = Asset::from_mesh(m, opts.provenance);
        a.input = Some(InputInfo { path: path.to_path_buf(), file_hash, bytes });
        a.file_vmap = Some(LoadedFileMap {
            map: Arc::new(vmap),
            orig_verts,
            orig_faces,
            orig_hash: None,
        });
        Ok(a)
    }

    /// An asset over an in-memory mesh (gen 0, empty cache, no refs, no input file).
    pub fn from_mesh(m: TriMesh, provenance: Provenance) -> Asset {
        Asset {
            surface: Surface::Tri(Arc::new(m)),
            surface_gen: 0,
            epoch: NEXT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            surface_hash: OnceLock::new(),
            attrs: None,
            refs: BTreeMap::new(),
            cache: Cache::default(),
            regions: None,
            artefacts: BTreeMap::new(),
            file_vmap: None,
            provenance,
            input: None,
            trace: Vec::new(),
        }
    }

    /// An asset over an in-memory mesh plus per-corner wedge attributes (validated against `m.n_faces()`; empty tables
    /// are stored as `None` so [`Self::content_hash`] stays identical to [`Self::from_mesh`]).
    pub fn from_mesh_with_attrs(m: TriMesh, attrs: crate::attrs::WedgeAttrs, provenance: Provenance) -> Result<Asset> {
        let mut a = Asset::from_mesh(m, provenance);
        if !attrs.is_empty() {
            attrs.validate(a.surface.n_faces())?;
            a.attrs = Some(Arc::new(attrs));
        }
        Ok(a)
    }

    /// Optional per-corner wedge attributes attached to the main surface (`None` when absent or empty).
    pub fn attrs(&self) -> Option<&crate::attrs::WedgeAttrs> {
        self.attrs.as_deref()
    }

    /// Attach, update, or clear per-corner wedge attributes on the main triangle surface (validated against
    /// `self.surface.n_faces()`; empty tables clear the slot). Invalidates [`Self::content_hash`] / [`Self::surface_hash`].
    pub fn set_attrs(&mut self, attrs: Option<crate::attrs::WedgeAttrs>) -> Result<()> {
        let next = match attrs {
            Some(w) if !w.is_empty() => {
                let m = self.surface.tri()?;
                w.validate(m.n_faces())?;
                Some(Arc::new(w))
            }
            _ => None,
        };
        self.snapshot_file_map_hash();
        self.attrs = next;
        self.main_changed();
        Ok(())
    }

    /// The main surface.
    pub fn surface(&self) -> &Surface {
        &self.surface
    }

    /// The main surface as a triangle mesh; `Err(Invalid)` on a polygon surface.
    pub fn tri(&self) -> Result<&TriMesh> {
        self.surface.tri()
    }

    /// The main surface's generation: +1 on every replace / in-place edit (in-memory validity, S3).
    pub fn surface_gen(&self) -> u64 {
        self.surface_gen
    }

    /// (instance epoch, surface gen): what `run_step` compares to decide whether a provided value is current.
    pub(crate) fn validity(&self) -> (u64, u64) {
        (self.epoch, self.surface_gen)
    }

    /// Content hash of the asset's main surface plus any non-empty per-corner wedge tables (FYM-A3v). When no wedge
    /// tables are attached (or all are empty), this is bit-identical to [`Surface::content_hash`]. Computed on first use
    /// and reset by every surface or attribute update.
    pub fn content_hash(&self) -> Hash64 {
        *self.surface_hash.get_or_init(|| {
            let mut h = Fnv::new();
            self.surface.hash_into(&mut h);
            if let Some(w) = self.attrs.as_deref().filter(|w| !w.is_empty()) {
                h.word(0x4154_5452_5f57_4544);
                h.usize(w.uv0.len());
                for u in &w.uv0 {
                    h.f32(u[0]).f32(u[1]);
                }
                h.usize(w.normal.len());
                for n in &w.normal {
                    h.f32(n[0]).f32(n[1]).f32(n[2]);
                }
                h.usize(w.color0.len());
                for c in &w.color0 {
                    h.f32(c[0]).f32(c[1]).f32(c[2]).f32(c[3]);
                }
                h.usize(w.material.len());
                for &m in &w.material {
                    h.word(m as u64);
                }
                h.usize(w.materials.len());
                for mr in &w.materials {
                    match &mr.name {
                        Some(name) => {
                            h.word(1).str(name);
                        }
                        None => {
                            h.word(0);
                        }
                    }
                    match mr.base_color {
                        Some(c) => {
                            h.word(1).f32(c[0]).f32(c[1]).f32(c[2]).f32(c[3]);
                        }
                        None => {
                            h.word(0);
                        }
                    }
                }
                // FYM-W1: extra UV sets fold in only when present (hash unchanged for every pre-W1 table set)
                if w.uv_extra.iter().any(|t| !t.is_empty()) {
                    h.word(0x5556_5f45_5854_5241);
                    h.usize(w.uv_extra.len());
                    for t in &w.uv_extra {
                        h.usize(t.len());
                        for u in t {
                            h.f32(u[0]).f32(u[1]);
                        }
                    }
                }
                // FYM-SK1: skin influences fold in only when present
                if !w.skin.is_empty() {
                    h.word(0x534b_494e_5f57_4754);
                    h.usize(w.skin.len());
                    for s in &w.skin {
                        for b in s.bits() {
                            h.word(b as u64);
                        }
                    }
                }
            }
            h.finish()
        })
    }

    /// Content hash of the main surface (and attached non-empty wedge tables); alias of [`Self::content_hash`].
    pub fn surface_hash(&self) -> Hash64 {
        self.content_hash()
    }

    fn snapshot_file_map_hash(&mut self) {
        if self.file_vmap.as_ref().is_some_and(|fm| fm.orig_hash.is_none()) {
            let h = if self.attrs.is_none() {
                self.surface_hash()
            } else {
                self.surface.content_hash()
            };
            if let Some(ref mut fm) = self.file_vmap {
                fm.orig_hash = Some(h);
            }
        }
    }

    /// Carried [`crate::drivers::load::FileVertexMap`] from [`Asset::load_with_file_vertex_map`], plus whether the
    /// current main surface is still identical to that exact-welded load (FYM-T38v Decision d).
    pub(crate) fn carried_file_vertex_map(&self) -> Option<(&crate::drivers::load::FileVertexMap, bool)> {
        let fm = self.file_vmap.as_ref()?;
        if self.surface_gen == 0 {
            return Some((&fm.map, true));
        }
        let Ok(m) = self.surface.tri() else {
            return Some((&fm.map, false));
        };
        if m.n_verts() != fm.orig_verts || m.n_faces() != fm.orig_faces {
            return Some((&fm.map, false));
        }
        let cur_hash = if self.attrs.is_none() {
            self.surface_hash()
        } else {
            self.surface.content_hash()
        };
        let same = fm.orig_hash == Some(cur_hash);
        Some((&fm.map, same))
    }

    /// The main surface changed: bump the gen, forget its hash, drop every `Scope::Main` cache entry and the
    /// router state (M1).
    fn main_changed(&mut self) {
        self.surface_gen += 1;
        self.surface_hash = OnceLock::new();
        self.cache.retain(|s| *s != Scope::Main);
        self.regions = None;
    }

    /// Replace the main surface: drops every Scope::Main cache entry, `regions` (M1), and any attached wedge tables
    /// (use [`Self::replace_surface_with_attrs`] to carry updated wedges). Refs are untouched.
    pub fn replace_surface(&mut self, s: Surface) {
        self.snapshot_file_map_hash();
        self.surface = s;
        self.attrs = None;
        self.main_changed();
    }

    /// Replace the main triangle surface and its per-corner wedge tables atomically (validates before mutating).
    pub fn replace_surface_with_attrs(&mut self, s: Surface, attrs: crate::attrs::WedgeAttrs) -> Result<()> {
        let next = if !attrs.is_empty() {
            let m = s.tri()?;
            attrs.validate(m.n_faces())?;
            Some(Arc::new(attrs))
        } else {
            None
        };
        self.snapshot_file_map_hash();
        self.surface = s;
        self.attrs = next;
        self.main_changed();
        Ok(())
    }

    /// In-place edit of a Tri surface: `Arc::make_mut` (copies ONLY if a ref pins the same Arc; M4). Bumps the gen
    /// and, like `replace_surface`, drops the `Scope::Main` cache entries, `regions`, and any attached wedge tables
    /// (they index the old surface).
    pub fn tri_mut(&mut self) -> Result<&mut TriMesh> {
        if matches!(self.surface, Surface::Poly(_)) {
            return Err(Error::Invalid("in-place triangle edit on a polygon surface".into()));
        }
        self.snapshot_file_map_hash();
        self.attrs = None;
        self.main_changed();
        match &mut self.surface {
            Surface::Tri(a) => Ok(Arc::make_mut(a)),
            Surface::Poly(_) => Err(Error::Invalid("in-place triangle edit on a polygon surface".into())),
        }
    }

    /// Executor-only: pin the current main surface as a named ref (Arc clone, no copy). Re-pinning a name drops
    /// that ref's cached analyses.
    pub fn pin_ref(&mut self, name: RefName) {
        let scope = Scope::Ref(name.clone());
        self.cache.retain(|s| *s != scope);
        self.refs.insert(name, (self.surface.clone(), self.surface_gen));
    }

    /// Executor-only: release a ref and its cached analyses (M4).
    pub fn drop_ref(&mut self, name: &RefName) {
        let scope = Scope::Ref(name.clone());
        self.cache.retain(|s| *s != scope);
        self.refs.remove(name);
    }

    /// A pinned reference surface; `Err(Recipe)` if not pinned.
    pub fn reference(&self, name: &RefName) -> Result<&Surface> {
        self.refs
            .get(name)
            .map(|(s, _)| s)
            .ok_or_else(|| Error::Recipe(format!("reference surface '{}' is not pinned", name.0)))
    }

    /// The router state (M1), only if it indexes the CURRENT main surface (`Regions.surface_gen` equals
    /// `surface_gen()`); every surface change clears it.
    pub fn regions(&self) -> Option<&Regions> {
        self.regions.as_ref().filter(|r| r.surface_gen == self.surface_gen)
    }

    /// A named side output of an earlier step ("lod1", "work", ...). Artefacts are outputs, not analyses: they are
    /// kept across surface changes and carry no validity for the current surface.
    pub fn artefact(&self, name: &str) -> Option<&Artefact> {
        self.artefacts.get(name)
    }

    /// Store a named side output (replaces an artefact of the same name).
    pub fn put_artefact(&mut self, name: &str, a: Artefact) {
        self.artefacts.insert(name.to_string(), a);
    }

    /// Executor-only: router state (M1). First caller: the L9 region executor (unused until then). Regions built on
    /// another surface gen are an executor bug: `Err(Recipe)` in every profile and the stored regions are cleared (never a
    /// silent loss of regions the executor just computed).
    #[allow(dead_code)]
    pub(crate) fn set_regions(&mut self, r: Option<Regions>) -> Result<()> {
        if let Some(x) = r.as_ref().filter(|x| x.surface_gen != self.surface_gen) {
            let e = format!("regions built on surface gen {}, the surface is at gen {}: a step changed the surface after segmentation", x.surface_gen, self.surface_gen);
            self.regions = None;
            return Err(Error::Recipe(e));
        }
        self.regions = r;
        Ok(())
    }

    /// Executor-only: key + insert provided values, evict after the last consumer (M3, M4).
    pub(crate) fn cache(&self) -> &Cache {
        &self.cache
    }

    /// The surface a scope names and the gen its cache entries must carry.
    fn scope_surface(&self, scope: &Scope) -> Result<(&Surface, u64)> {
        match scope {
            Scope::Main => Ok((&self.surface, self.surface_gen)),
            Scope::Ref(n) => self
                .refs
                .get(n)
                .map(|(s, g)| (s, *g))
                .ok_or_else(|| Error::Recipe(format!("reference surface '{}' is not pinned", n.0))),
        }
    }

    /// Read a BOUND or BASE analysis (1.3). Never runs a recipe step. `Err(Recipe)` if absent (or computed on an
    /// older surface).
    pub fn analysis(&self, scope: &Scope, key: &AnalysisKey) -> Result<Analysis> {
        let (_, gen) = self.scope_surface(scope)?;
        self.cache.get_on(scope, key, gen).ok_or_else(|| {
            Error::Recipe(format!(
                "analysis {:?} from '{}'{} is not available on {}",
                key.kind,
                key.producer,
                key.step.as_ref().map(|s| format!(" (step {s})")).unwrap_or_default(),
                scope_name(scope)
            ))
        })
    }

    /// BASE analyses only (`AnalysisKind::is_base()`): computed on first use, cached, evictable. Never panics on a
    /// bad mesh: out-of-range indices (every kind) and non-finite positions (`Bvh`) are `Err(Invalid)`.
    pub fn base(&self, scope: &Scope, kind: AnalysisKind) -> Result<Analysis> {
        if !kind.is_base() {
            return Err(Error::Recipe(format!("{kind:?} is not a base analysis: bind it to the step that produces it")));
        }
        let (surface, gen) = self.scope_surface(scope)?;
        let key = AnalysisKey::base(kind);
        if let Some(v) = self.cache.get_on(scope, &key, gen) {
            return Ok(v);
        }
        let m = surface.tri()?;
        let nv = m.positions.len();
        if m.triangles.iter().any(|t| t.iter().any(|&v| v as usize >= nv)) {
            return Err(Error::Invalid(format!("{kind:?} on {}: faces reference missing vertices", scope_name(scope))));
        }
        let v = match kind {
            AnalysisKind::EdgeTable => Analysis::EdgeTable(Arc::new(crate::edges::EdgeTable::build(&m.triangles))),
            AnalysisKind::Topology => Analysis::Topology(Arc::new(crate::halfedge::topology_report(m))),
            AnalysisKind::Components => {
                let et = match self.base(scope, AnalysisKind::EdgeTable)? {
                    Analysis::EdgeTable(et) => et,
                    // `Cache::insert` refuses a value of another kind, so this cannot happen; build it, never panic
                    _ => Arc::new(crate::edges::EdgeTable::build(&m.triangles)),
                };
                Analysis::Components(Arc::new(crate::edges::face_components(&m.triangles, &et, |_| true)))
            }
            AnalysisKind::Bvh => {
                if m.positions.iter().any(|p| p.iter().any(|x| !x.is_finite())) {
                    return Err(Error::Invalid(format!("Bvh on {}: NaN/inf vertex coordinates", scope_name(scope))));
                }
                Analysis::Bvh(Arc::new(crate::bvh::Bvh::from_mesh(m)))
            }
            AnalysisKind::BaseMeasures => {
                let mut b = BTreeMap::new();
                b.insert("tris".to_string(), m.n_faces() as f64);
                b.insert("verts".to_string(), m.n_verts() as f64);
                b.insert("area".to_string(), m.area());
                b.insert("bbox_diag".to_string(), if nv == 0 { 0.0 } else { m.bbox_diag() });
                Analysis::BaseMeasures(Arc::new(b))
            }
            other => return Err(Error::Recipe(format!("{other:?} is not a base analysis: bind it to the step that produces it"))),
        };
        self.cache.insert(scope.clone(), key.clone(), v.clone(), gen);
        // first insert wins (another thread may have filled it meanwhile): return the cached value, else ours
        Ok(self.cache.get_on(scope, &key, gen).unwrap_or(v))
    }
}

fn scope_name(scope: &Scope) -> String {
    match scope {
        Scope::Main => "the main surface".into(),
        Scope::Ref(n) => format!("reference '{}'", n.0),
    }
}

/// The kind of a cached analysis: five BASE kinds (lazy, cheap, no params; `Asset::base`) and nine PRODUCED kinds
/// (only by a recipe step; bound by id). One `Analysis` variant per kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub enum AnalysisKind {
    // BASE (lazy, cheap, no params): computed on demand by core functions
    /// base: the CSR edge table (`edges::EdgeTable`)
    EdgeTable,
    /// base: the topology report
    Topology,
    /// base: edge-connected face components
    Components,
    /// base: the bounding volume hierarchy
    Bvh,
    /// base: tris, verts, area, bbox_diag
    BaseMeasures,
    // PRODUCED (only by a recipe step; bound by id)
    /// produced: feature edges and vertex kinds
    Features,
    /// produced: per-face visibility
    Visibility,
    /// produced: a cross field
    CrossField,
    /// produced: a segmentation proposal (per-face labels)
    Labels,
    /// produced: fitted curve terms
    Curves,
    /// produced: the structure program
    Structure,
    /// produced: relations between parts
    Relations,
    /// produced: guide curves
    Guides,
    /// produced: named measures
    Measures,
}

impl AnalysisKind {
    /// Every kind, in declaration order (14).
    pub const ALL: [AnalysisKind; 14] = [
        AnalysisKind::EdgeTable,
        AnalysisKind::Topology,
        AnalysisKind::Components,
        AnalysisKind::Bvh,
        AnalysisKind::BaseMeasures,
        AnalysisKind::Features,
        AnalysisKind::Visibility,
        AnalysisKind::CrossField,
        AnalysisKind::Labels,
        AnalysisKind::Curves,
        AnalysisKind::Structure,
        AnalysisKind::Relations,
        AnalysisKind::Guides,
        AnalysisKind::Measures,
    ];
    /// True for the five BASE kinds (computed on demand by `Asset::base`).
    pub fn is_base(self) -> bool {
        matches!(
            self,
            AnalysisKind::EdgeTable
                | AnalysisKind::Topology
                | AnalysisKind::Components
                | AnalysisKind::Bvh
                | AnalysisKind::BaseMeasures
        )
    }
}

/// Content address of a cached value. `producer` = module id; `step` = recipe step id (binding target).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub struct AnalysisKey {
    /// the value's kind
    pub kind: AnalysisKind,
    /// "features.voting"; "base" for base analyses
    pub producer: &'static str,
    /// ModuleInfo.version
    pub version: u32,
    /// FNV of the canonical (sorted-key) params JSON
    pub params: Hash64,
    /// FNV of the bound input keys (order = slot order)
    pub inputs: Hash64,
    /// None for base analyses
    pub step: Option<String>,
}

impl AnalysisKey {
    /// The key of a base analysis: producer "base", version 1, no params, no inputs, no step.
    pub fn base(kind: AnalysisKind) -> AnalysisKey {
        AnalysisKey { kind, producer: "base", version: 1, params: Hash64(0), inputs: Hash64(0), step: None }
    }
}

/// Typed shared values. One variant per kind (14 kinds, 14 variants).
/// NOT all serialisable: EdgeTable and Bvh are memory-only (`is_persistable() == false`);
/// the disk cache stores persistable ones and recomputes the rest on resume (2.6).
#[derive(Clone)]
pub enum Analysis {
    /// the CSR edge table (memory-only)
    EdgeTable(Arc<crate::edges::EdgeTable>),
    /// the topology report
    Topology(Arc<crate::TopologyReport>),
    /// edges::face_components output (per-face component id, component sizes)
    Components(Arc<(Vec<u32>, Vec<usize>)>),
    /// the bounding volume hierarchy (memory-only)
    Bvh(Arc<crate::bvh::Bvh>),
    /// tris, verts, area, bbox_diag
    BaseMeasures(Arc<BTreeMap<String, f64>>),
    /// feature edges and vertex kinds
    Features(Arc<crate::FeatureSet>),
    /// per-face visibility
    Visibility(Arc<crate::Visibility>),
    /// a cross field
    CrossField(Arc<crate::field::CrossField>),
    /// segmentation PROPOSAL (immutable); Regions are built from it
    Labels(Arc<crate::regions::FaceLabels>),
    /// fitted curve terms
    Curves(Arc<Vec<crate::regions::CurveTerm>>),
    /// the structure program; typed struct lands with L6a
    Structure(Arc<serde_json::Value>),
    /// typed with L7
    Relations(Arc<serde_json::Value>),
    /// guide curves
    Guides(Arc<crate::Guides>),
    /// named measures
    Measures(Arc<BTreeMap<String, f64>>),
}

fn map_bytes(m: &BTreeMap<String, f64>) -> usize {
    m.keys().map(|k| k.capacity() + 8 + 48).sum()
}

fn json_bytes(v: &serde_json::Value) -> usize {
    serde_json::to_string(v).map(|s| s.len()).unwrap_or(0)
}

impl Analysis {
    /// The kind of this value (one variant per kind).
    pub fn kind(&self) -> AnalysisKind {
        match self {
            Analysis::EdgeTable(_) => AnalysisKind::EdgeTable,
            Analysis::Topology(_) => AnalysisKind::Topology,
            Analysis::Components(_) => AnalysisKind::Components,
            Analysis::Bvh(_) => AnalysisKind::Bvh,
            Analysis::BaseMeasures(_) => AnalysisKind::BaseMeasures,
            Analysis::Features(_) => AnalysisKind::Features,
            Analysis::Visibility(_) => AnalysisKind::Visibility,
            Analysis::CrossField(_) => AnalysisKind::CrossField,
            Analysis::Labels(_) => AnalysisKind::Labels,
            Analysis::Curves(_) => AnalysisKind::Curves,
            Analysis::Structure(_) => AnalysisKind::Structure,
            Analysis::Relations(_) => AnalysisKind::Relations,
            Analysis::Guides(_) => AnalysisKind::Guides,
            Analysis::Measures(_) => AnalysisKind::Measures,
        }
    }

    /// Approximate heap size in bytes (capacity-based where the type exposes it; JSON values by their text size).
    pub fn heap_bytes(&self) -> usize {
        match self {
            Analysis::EdgeTable(e) => e.keys.capacity() * 8 + e.off.capacity() * 4 + e.inc.capacity() * 4,
            Analysis::Topology(_) => std::mem::size_of::<crate::TopologyReport>(),
            Analysis::Components(c) => c.0.capacity() * 4 + c.1.capacity() * 8,
            Analysis::Bvh(b) => b.heap_bytes(),
            Analysis::BaseMeasures(m) | Analysis::Measures(m) => map_bytes(m),
            Analysis::Features(f) => f.edges.capacity() * 8 + f.kinds.capacity(),
            Analysis::Visibility(v) => (v.score.capacity() + v.outer.capacity() + v.inner.capacity()) * 4,
            Analysis::CrossField(c) => {
                let f = &c.frames;
                (f.e1.capacity() + f.e2.capacity() + f.n.capacity()) * 24
                    + f.area.capacity() * 8
                    + f.dual.capacity() * 40
                    + f.degenerate.capacity()
                    + c.z.capacity() * 16
                    + c.theta.capacity() * 8
                    + c.singularities.capacity() * 8
                    + c.constraints.hard.capacity() * 24
                    + c.constraints.soft.capacity() * 24
            }
            Analysis::Labels(l) => l.labels.capacity() * 4 + l.hint.iter().map(|h| h.as_ref().map_or(8, |p| json_bytes(&p.0))).sum::<usize>(),
            Analysis::Curves(c) => c.capacity() * std::mem::size_of::<crate::regions::CurveTerm>()
                + c.iter().map(|t| if let crate::regions::CurveTerm::Polyline(p) = t { p.capacity() * 24 } else { 0 }).sum::<usize>(),
            Analysis::Structure(v) | Analysis::Relations(v) => json_bytes(v),
            Analysis::Guides(g) => serde_json::to_string(&**g).map(|s| s.len()).unwrap_or(0),
        }
    }

    /// False for the memory-only kinds (EdgeTable, Bvh): the disk cache recomputes them (2.6).
    pub fn is_persistable(&self) -> bool {
        !matches!(self, Analysis::EdgeTable(_) | Analysis::Bvh(_))
    }

    /// Canonical content hash (SF6): hand-written per variant over the value's data, f64 / f32 as LE bits, hash
    /// sets sorted, JSON payloads with sorted keys. Equal values give equal hashes regardless of thread count or
    /// insertion order; the kind is hashed first, so two kinds never collide by layout. `Bvh` hashes its positions
    /// and primitive count (its node layout is private and a deterministic function of the mesh it was built from).
    pub fn canonical_hash(&self) -> Hash64 {
        let mut h = Fnv::new();
        h.str(&format!("{:?}", self.kind()));
        match self {
            Analysis::EdgeTable(e) => {
                h.usize(e.keys.len());
                e.keys.iter().for_each(|&k| {
                    h.word(k);
                });
                h.usize(e.off.len());
                e.off.iter().for_each(|&x| {
                    h.word(x as u64);
                });
                h.usize(e.inc.len());
                e.inc.iter().for_each(|&x| {
                    h.word(x as u64);
                });
            }
            Analysis::Topology(t) => {
                for x in [
                    t.vertices,
                    t.faces,
                    t.edges,
                    t.boundary_edges,
                    t.nonmanifold_edges,
                    t.inconsistent_edges,
                    t.degenerate_faces,
                    t.isolated_vertices,
                    t.components,
                ] {
                    h.usize(x);
                }
                h.word(t.euler as u64).word(t.closed_manifold as u64);
            }
            Analysis::Components(c) => {
                h.usize(c.0.len());
                c.0.iter().for_each(|&x| {
                    h.word(x as u64);
                });
                h.usize(c.1.len());
                c.1.iter().for_each(|&x| {
                    h.usize(x);
                });
            }
            Analysis::Bvh(b) => {
                h.v3s(b.positions()).usize(b.len());
            }
            Analysis::BaseMeasures(m) | Analysis::Measures(m) => {
                h.usize(m.len());
                for (k, v) in m.iter() {
                    h.str(k).f64(*v);
                }
            }
            Analysis::Features(f) => {
                let mut e: Vec<(u32, u32)> = f.edges.iter().copied().collect();
                e.sort_unstable();
                h.usize(e.len());
                for (a, b) in e {
                    h.word(((a as u64) << 32) | b as u64);
                }
                h.usize(f.kinds.len());
                for k in &f.kinds {
                    h.word(match k {
                        crate::VertexKind::Smooth => 0,
                        crate::VertexKind::Feature => 1,
                        crate::VertexKind::Corner => 2,
                    });
                }
            }
            Analysis::Visibility(v) => {
                for a in [&v.score, &v.outer, &v.inner] {
                    h.usize(a.len());
                    a.iter().for_each(|&x| {
                        h.f32(x);
                    });
                }
                h.usize(v.directions).usize(v.views_per_side_max).usize(v.degenerate_faces).usize(v.ground_faces);
                h.f64(v.eps).word(v.eps_relative as u64).f64(v.ray_slack);
            }
            Analysis::CrossField(c) => {
                let f = &c.frames;
                h.v3s(&f.e1).v3s(&f.e2).v3s(&f.n);
                h.usize(f.area.len());
                f.area.iter().for_each(|&x| {
                    h.f64(x);
                });
                h.f64(f.mean_area).f64(f.total_area);
                h.usize(f.dual.len());
                for &(a, b, ta, tb, w) in &f.dual {
                    h.word(a as u64).word(b as u64).f64(ta).f64(tb).f64(w);
                }
                h.usize(f.skipped_inconsistent);
                h.usize(f.degenerate.len());
                f.degenerate.iter().for_each(|&x| {
                    h.word(x as u64);
                });
                h.usize(f.skipped_degenerate);
                h.usize(c.z.len());
                c.z.iter().for_each(|z| {
                    h.f64(z.re).f64(z.im);
                });
                h.usize(c.theta.len());
                c.theta.iter().for_each(|&x| {
                    h.f64(x);
                });
                h.usize(c.singularities.len());
                for &(v, i) in &c.singularities {
                    h.word(v as u64).word(i as i64 as u64);
                }
                let k = &c.constraints;
                h.usize(k.hard.len());
                for x in &k.hard {
                    match x {
                        None => h.word(0),
                        Some(z) => h.word(1).f64(z.re).f64(z.im),
                    };
                }
                h.usize(k.soft.len());
                for (a, z) in &k.soft {
                    h.f64(*a).f64(z.re).f64(z.im);
                }
                for x in [k.hard_feature_faces, k.conflict_faces, k.soft_curv_faces, k.stroke_faces, k.cluster_faces, k.cluster_edges] {
                    h.usize(x);
                }
            }
            Analysis::Labels(l) => {
                h.usize(l.labels.len());
                l.labels.iter().for_each(|&x| {
                    h.word(x as u64);
                });
                h.usize(l.hint.len());
                for x in &l.hint {
                    match x {
                        None => h.word(0),
                        Some(p) => h.word(1).json(&p.0),
                    };
                }
            }
            Analysis::Curves(c) => {
                h.usize(c.len());
                for t in c.iter() {
                    hash_curve_term(&mut h, t);
                }
            }
            Analysis::Structure(v) | Analysis::Relations(v) => {
                h.json(&**v);
            }
            Analysis::Guides(g) => {
                h.json(&**g);
            }
        }
        h.finish()
    }
}

fn hash_curve_term(h: &mut Fnv, t: &crate::regions::CurveTerm) {
    use crate::regions::CurveTerm as T;
    let v = |h: &mut Fnv, p: &[f64; 3]| {
        h.f64(p[0]).f64(p[1]).f64(p[2]);
    };
    match t {
        T::Line { a, b } => {
            h.word(0);
            v(h, a);
            v(h, b);
        }
        T::Arc { c, n, r, from, angle } => {
            h.word(1);
            v(h, c);
            v(h, n);
            h.f64(*r);
            v(h, from);
            h.f64(*angle);
        }
        T::Circle { c, n, r } => {
            h.word(2);
            v(h, c);
            v(h, n);
            h.f64(*r);
        }
        T::Ellipse { c, n, major, a, b } => {
            h.word(3);
            v(h, c);
            v(h, n);
            v(h, major);
            h.f64(*a).f64(*b);
        }
        T::Polyline(p) => {
            h.word(4).v3s(p);
        }
    }
}

/// Interior mutability so `Asset::base(&self, ..)` can fill base analyses from a shared `&Asset` (RegionCtx).
/// The lock is held only for lookup / insert; values are Arcs, so a computation runs outside the lock (two threads
/// may compute the same base value once each; the first insert wins; both values are identical by determinism).
/// A poisoned lock is recovered (the map holds only immutable Arcs, so it cannot be left half-updated).
#[derive(Default)]
pub struct Cache {
    map: Mutex<BTreeMap<(Scope, AnalysisKey), Entry>>,
}

struct Entry {
    value: Analysis,
    on_gen: u64,
    heap_bytes: usize,
}

impl Cache {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<(Scope, AnalysisKey), Entry>> {
        self.map.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The cached value (an Arc clone), whatever surface gen it was computed on.
    pub fn get(&self, scope: &Scope, key: &AnalysisKey) -> Option<Analysis> {
        self.lock().get(&(scope.clone(), key.clone())).map(|e| e.value.clone())
    }

    /// The cached value only if it was computed on surface gen `gen` (in-memory validity, S3).
    pub(crate) fn get_on(&self, scope: &Scope, key: &AnalysisKey, gen: u64) -> Option<Analysis> {
        self.lock().get(&(scope.clone(), key.clone())).filter(|e| e.on_gen == gen).map(|e| e.value.clone())
    }

    /// Insert; an existing entry on the same gen is kept (first insert wins), an entry on another gen is replaced.
    /// A value whose kind differs from `key.kind` is never stored (a caller bug: debug builds panic, release builds
    /// skip it), so a cached value always has its key's kind.
    pub fn insert(&self, scope: Scope, key: AnalysisKey, v: Analysis, on_gen: u64) {
        if v.kind() != key.kind {
            debug_assert!(false, "Cache::insert: a {:?} value under a {:?} key", v.kind(), key.kind);
            return;
        }
        let mut m = self.lock();
        let k = (scope, key);
        if m.get(&k).is_some_and(|e| e.on_gen == on_gen) {
            return;
        }
        let heap_bytes = v.heap_bytes();
        m.insert(k, Entry { value: v, on_gen, heap_bytes });
    }

    /// Executor: after the last consumer (M4). The value is freed once no other Arc holds it.
    pub fn evict(&self, scope: &Scope, key: &AnalysisKey) {
        self.lock().remove(&(scope.clone(), key.clone()));
    }

    /// Sum of the entries' heap sizes; reported per step in the trace.
    pub fn heap_bytes(&self) -> usize {
        self.lock().values().map(|e| e.heap_bytes).sum()
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// True when the cache holds no entry.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The cached keys in deterministic (BTreeMap) order.
    pub fn keys(&self) -> Vec<(Scope, AnalysisKey)> {
        self.lock().keys().cloned().collect()
    }

    fn retain(&self, keep_scope: impl Fn(&Scope) -> bool) {
        self.lock().retain(|(s, _), _| keep_scope(s));
    }
}

/// One line of the step trace (`Asset.trace`): what the executor decided for a step and what it released.
#[derive(Clone, Debug, serde::Serialize)]
pub struct StepRecord {
    /// the recipe step id
    pub step: String,
    /// the module id; None for executor-only steps
    pub module: Option<String>,
    /// "run" | "skip: <cond text with values>" | "cache-hit" | "region-fallback: <why>"
    pub decision: String,
    /// the module's report, when it ran
    pub report: Option<crate::module::Report>,
    /// cache keys / refs released after this step (M4)
    pub evicted: Vec<String>,
    /// `Cache::heap_bytes` after the step
    pub cache_heap_bytes: usize,
    /// FYM-Q3: wall seconds of the step as the executor saw it (input binding, the module or the save, eviction);
    /// volatile like every `seconds` key (excluded from identity comparisons)
    pub seconds: f64,
}

#[cfg(test)]
mod tests {
    //! Executor-side policy that needs the crate-private cache handle (SF3): eviction after the last consumer.
    use super::*;
    use crate::module::{parse_typed, run_step, Inputs, Module, ModuleInfo, ModuleKind, ParamDoc, Params, Report, RunCtx};
    use crate::module::{Connectivity, Cost, Determinism, Licence, ProblemClass};

    #[derive(serde::Serialize, serde::Deserialize, Default)]
    #[serde(deny_unknown_fields)]
    struct NoParams {}

    /// Provides `Measures` (face count) on the main surface.
    struct Producer;
    static PRODUCER: ModuleInfo = ModuleInfo {
        id: "test.producer",
        version: 1,
        kind: ModuleKind::Analysis,
        classes: &[ProblemClass::Any],
        connectivity: Connectivity::SurfaceOnly,
        licence: Licence::Permissive,
        determinism: Determinism::Exact,
        cost: Cost::Light,
        timeout_s: None,
        weights: None,
        summary: "test producer",
        catalogue: &[],
        bytes_per_tri: 0.0,
    };
    impl Module for Producer {
        fn info(&self) -> &'static ModuleInfo {
            &PRODUCER
        }
        fn params_doc(&self) -> &'static [ParamDoc] {
            &[]
        }
        fn default_params(&self) -> serde_json::Value {
            serde_json::json!({})
        }
        fn parse_params(&self, v: &serde_json::Value) -> Result<Params> {
            parse_typed::<NoParams>(PRODUCER.id, v)
        }
        fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
            vec![AnalysisKind::Measures]
        }
        fn run(&self, cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
            let n = cx.asset.surface().n_faces() as f64;
            cx.provide(AnalysisKind::Measures, Analysis::Measures(Arc::new(BTreeMap::from([("faces".to_string(), n)]))))?;
            Ok(Report::default())
        }
    }

    fn tet() -> TriMesh {
        TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
        )
    }

    /// A static 3-step recipe: p (producer), c1 and c2 consume p's value. A tiny liveness pass (what L1b-3's
    /// executor computes) finds the last consumer; the entry is evicted right after it, and the value is freed.
    #[test]
    fn eviction_after_last_consumer_frees_the_value() {
        let reg = Registry::builtin();
        let mut a = Asset::from_mesh(tet(), Provenance::Synthetic);
        let p = Producer.parse_params(&serde_json::json!({})).unwrap();
        let out = run_step(&Producer, &mut a, &reg, &Inputs::default(), "p", &p, None).unwrap();
        assert_eq!(out.provided.len(), 1);
        let key = out.provided[0].clone();
        assert_eq!(a.cache().len(), 1);
        assert!(a.cache().heap_bytes() > 0);
        // consumers by step index; last consumer of `key` = step 2
        let consumers: [(&str, Vec<&AnalysisKey>); 3] = [("p", vec![]), ("c1", vec![&key]), ("c2", vec![&key])];
        let last = consumers.iter().rposition(|(_, ks)| ks.contains(&&key)).unwrap();
        assert_eq!(last, 2);
        let weak = match a.analysis(&Scope::Main, &key).unwrap() {
            Analysis::Measures(m) => Arc::downgrade(&m),
            _ => panic!("kind"),
        };
        let mut evicted = Vec::new();
        for (i, (step, ks)) in consumers.iter().enumerate() {
            for k in ks {
                // the consumer reads the value; it must still be there
                assert!(a.analysis(&Scope::Main, k).is_ok(), "step {step} lost its input");
            }
            if i == last {
                a.cache().evict(&Scope::Main, &key);
                evicted.push(format!("{:?}@{}", key.kind, key.step.clone().unwrap()));
            }
        }
        assert_eq!(evicted, vec!["Measures@p".to_string()]);
        assert!(a.cache().is_empty());
        assert_eq!(a.cache().heap_bytes(), 0);
        assert!(weak.upgrade().is_none(), "evicted value is still alive");
        assert!(matches!(a.analysis(&Scope::Main, &key), Err(Error::Recipe(_))));
    }

    #[test]
    fn set_regions_is_cleared_by_replace_surface() {
        let mut a = Asset::from_mesh(tet(), Provenance::Unknown);
        let r = Regions {
            surface_gen: 0,
            on_surface: a.surface_hash(),
            face_region: vec![0; 4],
            regions: vec![],
            curves: vec![],
            seam: vec![],
            is_corner: vec![],
        };
        a.set_regions(Some(r)).unwrap();
        assert!(a.regions().is_some());
        a.replace_surface(Surface::Tri(Arc::new(tet())));
        assert!(a.regions().is_none());
    }

    #[test]
    fn stale_gen_entry_is_invisible_and_replaced() {
        let a = Asset::from_mesh(tet(), Provenance::Unknown);
        let k = AnalysisKey::base(AnalysisKind::BaseMeasures);
        let v = Analysis::BaseMeasures(Arc::new(BTreeMap::new()));
        a.cache().insert(Scope::Main, k.clone(), v, 7);
        assert!(a.cache().get(&Scope::Main, &k).is_some());
        assert!(a.cache().get_on(&Scope::Main, &k, 0).is_none());
        // base() recomputes on the current gen and replaces the stale entry
        let b = a.base(&Scope::Main, AnalysisKind::BaseMeasures).unwrap();
        assert_eq!(b.kind(), AnalysisKind::BaseMeasures);
        assert_eq!(a.cache().len(), 1);
    }

    /// Fill the Main cache with a provided value and two base values; return the step's key.
    fn filled(a: &mut Asset) -> AnalysisKey {
        let reg = Registry::builtin();
        let p = Producer.parse_params(&serde_json::json!({})).unwrap();
        let k = run_step(&Producer, a, &reg, &Inputs::default(), "p", &p, None).unwrap().provided.remove(0);
        a.base(&Scope::Main, AnalysisKind::EdgeTable).unwrap();
        a.base(&Scope::Main, AnalysisKind::BaseMeasures).unwrap();
        assert_eq!(a.cache().keys().iter().filter(|(s, _)| *s == Scope::Main).count(), 3);
        assert!(a.cache().heap_bytes() > 0);
        k
    }

    /// S3: a surface change RELEASES the Main entries (the gen filter alone would hide them but keep them resident).
    #[test]
    fn replace_surface_releases_the_main_entries() {
        let mut a = Asset::from_mesh(tet(), Provenance::Unknown);
        let k = filled(&mut a);
        let weak = match a.analysis(&Scope::Main, &k).unwrap() {
            Analysis::Measures(m) => Arc::downgrade(&m),
            _ => panic!("kind"),
        };
        a.replace_surface(Surface::Tri(Arc::new(tet())));
        assert!(a.cache().is_empty(), "Main entries kept after replace_surface: {:?}", a.cache().keys());
        assert_eq!(a.cache().heap_bytes(), 0);
        assert!(weak.upgrade().is_none(), "the released value is still alive");
    }

    #[test]
    fn tri_mut_releases_the_main_entries() {
        let mut a = Asset::from_mesh(tet(), Provenance::Unknown);
        filled(&mut a);
        a.tri_mut().unwrap().positions[0][0] = 0.5;
        assert!(a.cache().is_empty(), "Main entries kept after tri_mut: {:?}", a.cache().keys());
        assert_eq!(a.cache().heap_bytes(), 0);
    }

    /// Only Main is released: a pinned reference keeps its entries.
    #[test]
    fn surface_change_keeps_the_ref_entries() {
        let mut a = Asset::from_mesh(tet(), Provenance::Unknown);
        let r = RefName("cleaned".into());
        a.pin_ref(r.clone());
        a.base(&Scope::Ref(r.clone()), AnalysisKind::EdgeTable).unwrap();
        filled(&mut a);
        a.replace_surface(Surface::Tri(Arc::new(tet())));
        assert_eq!(a.cache().keys(), vec![(Scope::Ref(r), AnalysisKey::base(AnalysisKind::EdgeTable))]);
    }

    /// S5: a value of another kind is never stored under a key (it would make `base(Components)` read a non-EdgeTable).
    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "a Measures value under a EdgeTable key"))]
    fn cache_insert_refuses_a_value_of_another_kind() {
        let c = Cache::default();
        let v = Analysis::Measures(Arc::new(BTreeMap::new()));
        c.insert(Scope::Main, AnalysisKey::base(AnalysisKind::EdgeTable), v, 0);
        assert!(c.is_empty(), "release builds skip the entry");
    }

    /// Sibling of M1: router state of another surface gen is never served.
    #[test]
    fn regions_of_another_gen_are_not_served() {
        let mut a = Asset::from_mesh(tet(), Provenance::Unknown);
        let r = |gen| Regions {
            surface_gen: gen,
            on_surface: Hash64(0),
            face_region: vec![0; 4],
            regions: vec![],
            curves: vec![],
            seam: vec![],
            is_corner: vec![],
        };
        a.set_regions(Some(r(0))).unwrap();
        assert!(a.regions().is_some());
        // a stale value in the field (as if set before a change without clearing) is filtered on read
        a.regions = Some(r(0));
        a.surface_gen = 1;
        assert!(a.regions().is_none());
        let e = a.set_regions(Some(r(0))).err().unwrap();
        assert_eq!(e.to_string(), "recipe: regions built on surface gen 0, the surface is at gen 1: a step changed the surface after segmentation");
        assert!(a.regions.is_none(), "stale regions are not stored");
    }

    #[test]
    fn set_regions_of_another_gen_is_an_error() {
        let mut a = Asset::from_mesh(tet(), Provenance::Unknown);
        a.replace_surface(Surface::Tri(Arc::new(tet())));
        let _ = a.set_regions(Some(Regions {
            surface_gen: 0,
            on_surface: Hash64(0),
            face_region: vec![],
            regions: vec![],
            curves: vec![],
            seam: vec![],
            is_corner: vec![],
        })).err().unwrap();
    }
}
