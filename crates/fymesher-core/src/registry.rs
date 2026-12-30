//! The registry (ROUTER_v02 1.2, FYM-L1b-1..L1b-3): every module, loader and writer, one line each. Modules are sorted
//! by id at build (deterministic listing); loaders and writers keep REGISTRATION order, which is the order the "use
//! ..." hint of `loader_for` / `writer_for` lists their extensions in (the CLI's wording: `(use .obj, .glb or
//! .gltf)` / `(use .obj or .glb)`).
//!
//! Registration invariants enforced at build time (`try_with`, `try_with_io`, `validate`, and surfaced by `get`,
//! `loader_for`, `writer_for` if an invalid registry was built through the frozen `with` / `with_io` signatures):
//! - no two modules share an `id`;
//! - loader and writer extensions are matched case-insensitively without a leading dot (`"OBJ"` and `".glb"` match
//!   `.obj` and `.glb` and format cleanly as `.obj`, `.glb`); an empty extension (`""` or `"."`) is rejected;
//! - no extension is claimed by two loaders, and no extension by two writers that accept the same `Writable` variant,
//!   nor may two loaders or two writers share an `id`.

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::path::Path;

use crate::{mesh::TriMesh, module::Module, Error, Result};

/// M5: a mesh file reader, selected by extension.
pub trait Loader: Send + Sync {
    /// "obj", "gltf", later "ply", "stl" (L13)
    fn id(&self) -> &'static str;
    /// lower-case, no dot (normalised case-insensitively without a leading dot on registration and lookup)
    fn extensions(&self) -> &'static [&'static str];
    /// raw; validation is io::load_checked's job
    fn load(&self, path: &Path) -> Result<TriMesh>;
}

/// What a writer can be asked to write.
pub enum Writable<'a> {
    /// a triangle mesh
    Tri(&'a TriMesh),
    /// a polygon (quad-dominant) mesh
    Poly(&'a crate::quad::poly::PolyMesh),
    /// save_visibility_glb (visibility.rs:538)
    Visibility(&'a TriMesh, &'a crate::Visibility),
    /// e.g. the quad LOD directory layout
    Artefact(&'a crate::asset::Artefact),
}

/// M5: an output writer, selected by extension or by id.
pub trait Writer: Send + Sync {
    /// "obj", "glb", "glb.visibility", "quad.lod_dir"
    fn id(&self) -> &'static str;
    /// [] for directory writers (selected by id)
    fn extensions(&self) -> &'static [&'static str];
    /// Whether this writer can write `w` (lookup by extension skips writers that cannot).
    fn accepts(&self, w: &Writable<'_>) -> bool;
    /// Write `w` to `path`.
    fn write(&self, path: &Path, w: &Writable<'_>) -> Result<()>;
}

/// Every module, loader and writer (one line each in `builtin`; external crates add theirs with `try_with` / `with` /
/// `try_with_io` / `with_io`).
pub struct Registry {
    /// sorted by id at build: deterministic listing
    modules: Vec<&'static dyn Module>,
    /// registration order (the CLI wording lists extensions in this order)
    loaders: Vec<&'static dyn Loader>,
    /// registration order
    writers: Vec<&'static dyn Writer>,
    /// registration error detected at `build` time, if any
    build_error: Option<String>,
}

impl Default for Registry {
    /// = `Registry::builtin()`.
    fn default() -> Self {
        Registry::builtin()
    }
}

/// Normalise a declared extension: strip leading `.` and ASCII-lowercase (`".OBJ"` -> `"obj"`).
fn norm_ext(s: &str) -> String {
    s.trim_start_matches('.').to_ascii_lowercase()
}

/// "use .obj, .glb or .gltf" from a list of extensions (the CLI's `load_raw` / `check_output` wording): given order,
/// normalised without leading dots, each extension once (first occurrence).
fn ext_list(exts: &[&str]) -> String {
    let mut e: Vec<String> = Vec::with_capacity(exts.len());
    for x in exts {
        let clean = norm_ext(x);
        if clean.is_empty() {
            continue;
        }
        let x = format!(".{clean}");
        if !e.contains(&x) {
            e.push(x);
        }
    }
    match e.len() {
        0 => "none registered".to_string(),
        1 => format!("use {}", e[0]),
        n => format!("use {} or {}", e[..n - 1].join(", "), e[n - 1]),
    }
}

fn lower_ext(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

fn check_registry(
    modules: &[&'static dyn Module],
    loaders: &[&'static dyn Loader],
    writers: &[&'static dyn Writer],
) -> Option<String> {
    for w in modules.windows(2) {
        if w[0].info().id == w[1].info().id {
            return Some(format!("duplicate module id '{}'", w[0].info().id));
        }
    }
    let mut seen_ext: BTreeMap<String, (usize, &'static str)> = BTreeMap::new();
    let mut seen_loader_id: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (idx, l) in loaders.iter().enumerate() {
        for raw in l.extensions() {
            let clean = norm_ext(raw);
            if clean.is_empty() {
                return Some(format!("loader {} declares an empty extension '{raw}'", l.id()));
            }
            if let Some(&(prev_idx, other)) = seen_ext.get(&clean) {
                if prev_idx != idx {
                    return Some(format!("extension .{clean} claimed by loaders {other} and {}", l.id()));
                }
            } else {
                seen_ext.insert(clean, (idx, l.id()));
            }
        }
        if seen_loader_id.insert(l.id(), idx).is_some() {
            return Some(format!("duplicate loader id '{}'", l.id()));
        }
    }
    for wr in writers {
        for raw in wr.extensions() {
            if norm_ext(raw).is_empty() {
                return Some(format!("writer {} declares an empty extension '{raw}'", wr.id()));
            }
        }
    }
    let (m, p, vis, art) = (
        TriMesh::default(),
        crate::quad::poly::PolyMesh::default(),
        crate::Visibility::default(),
        crate::asset::Artefact::default(),
    );
    let samples = [
        ("Tri", Writable::Tri(&m)),
        ("Poly", Writable::Poly(&p)),
        ("Visibility", Writable::Visibility(&m, &vis)),
        ("Artefact", Writable::Artefact(&art)),
    ];
    for (what, sample) in &samples {
        let mut seen: BTreeMap<String, (usize, &'static str)> = BTreeMap::new();
        for (idx, wr) in writers.iter().enumerate().filter(|(_, x)| x.accepts(sample)) {
            for raw in wr.extensions() {
                let clean = norm_ext(raw);
                if let Some(&(prev_idx, other)) = seen.get(&clean) {
                    if prev_idx != idx {
                        return Some(format!("extension .{clean} for {what} claimed by writers {other} and {}", wr.id()));
                    }
                } else {
                    seen.insert(clean, (idx, wr.id()));
                }
            }
        }
    }
    let mut seen_writer_id: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (idx, wr) in writers.iter().enumerate() {
        if seen_writer_id.insert(wr.id(), idx).is_some() {
            return Some(format!("duplicate writer id '{}'", wr.id()));
        }
    }
    None
}

impl Registry {
    /// The one list (each lane appends lines; modules are sorted at build, so their line order never matters for
    /// merges; loaders and writers keep line order, which is the CLI's extension order).
    #[allow(clippy::vec_init_then_push)] // one `push` line per entry: append-only merges (6.2)
    pub fn builtin() -> Registry {
        #[allow(unused_mut)]
        let mut modules: Vec<&'static dyn Module> = Vec::new();
        // modules: one line per module, e.g. `modules.push(&crate::modules::clean::CLEAN_T210);` (L1b-3 on)
        modules.push(&crate::modules::clean::CLEAN_T210);
        modules.push(&crate::modules::features::FEATURES_DIHEDRAL);
        modules.push(&crate::modules::features::FEATURES_VOTING);
        modules.push(&crate::modules::topo::TOPO_SPLIT_PINCH);
        modules.push(&crate::modules::decimate::DECIMATE_QEM);
        modules.push(&crate::modules::decimate::DECIMATE_WORK);
        modules.push(&crate::modules::visibility::ANALYSIS_VISIBILITY);
        modules.push(&crate::modules::metrics::METRIC_INFO);
        modules.push(&crate::modules::metrics::METRIC_QUALITY);
        modules.push(&crate::modules::metrics::METRIC_DIST);
        modules.push(&crate::modules::metrics::METRIC_MIRROR_ASYM);
        modules.push(&crate::modules::metrics::METRIC_GUIDE_CHECK);
        modules.push(&crate::modules::remesh::REMESH_TRI);
        modules.push(&crate::modules::field::FIELD_CROSS);
        modules.push(&crate::modules::quad::QUAD_ROUTE_A);
        modules.push(&crate::modules::decimate_vis::DECIMATE_QEM_VIS);
        modules.push(&crate::modules::cull_hidden::CULL_HIDDEN_COMPONENTS);
        modules.push(&crate::modules::cull_crumbs::CULL_CRUMBS);
        modules.push(&crate::modules::decimate_multipart::DECIMATE_QEM_MULTIPART);
        modules.push(&crate::modules::topo::TOPO_DROP_HIDDEN);
        modules.push(&crate::modules::voxel::VOXEL_REMESH);
        modules.push(&crate::modules::uv::UV_UNWRAP);
        modules.push(&crate::modules::weld_components::WELD_COMPONENTS);
        modules.push(&crate::modules::outer_skin::SKIN_OUTER);
        modules.push(&crate::modules::bake::BAKE_MAPS);
        modules.push(&crate::modules::self_shell::SKIN_SELF_SHELL);
        #[allow(unused_mut)]
        let mut loaders: Vec<&'static dyn Loader> = Vec::new();
        // loaders: one line each (L1b-2: obj, gltf; L13: ply, stl)
        loaders.push(&crate::drivers::base_io::OBJ_LOADER);
        loaders.push(&crate::drivers::base_io::GLTF_LOADER);
        loaders.push(&crate::drivers::base_io::PLY_LOADER);
        #[allow(unused_mut)]
        let mut writers: Vec<&'static dyn Writer> = Vec::new();
        // writers: one line each, in the CLI's order (L1b-2: obj, glb; L1b-4: glb.visibility, quad.lod_dir; BK3: bake.dir)
        writers.push(&crate::drivers::base_io::OBJ_WRITER);
        writers.push(&crate::drivers::base_io::GLB_WRITER);
        writers.push(&crate::drivers::base_io::GLB_VISIBILITY_WRITER);
        writers.push(&crate::modules::quad::QUAD_LOD_DIR_WRITER);
        writers.push(&crate::modules::bake::BAKE_DIR_WRITER);
        Registry::build(modules, loaders, writers)
    }

    /// Modules sorted by id; loaders and writers as given (registration order); uniqueness checked at build time.
    fn build(
        mut modules: Vec<&'static dyn Module>,
        loaders: Vec<&'static dyn Loader>,
        writers: Vec<&'static dyn Writer>,
    ) -> Registry {
        modules.sort_by_key(|m| m.info().id);
        let build_error = check_registry(&modules, &loaders, &writers);
        Registry { modules, loaders, writers, build_error }
    }

    /// Verify that the registry was built without duplicate module ids, duplicate / empty loader or writer extensions,
    /// or duplicate loader / writer ids (`Err(Recipe)` on any clash).
    pub fn validate(&self) -> Result<()> {
        match &self.build_error {
            Some(e) => Err(Error::Recipe(e.clone())),
            None => Ok(()),
        }
    }

    /// Fallible module registration: returns `Err(Recipe)` at build time on a duplicate module id.
    pub fn try_with(self, extra: &[&'static dyn Module]) -> Result<Registry> {
        let r = self.with(extra);
        r.validate()?;
        Ok(r)
    }

    /// Route B lives in fymesher-quadwild (depends on core): the CLI adds it behind feature `route-b`. Keeps the
    /// frozen §1.2 signature; on a duplicate id the registry records the build error and refuses lookups (`validate`,
    /// `get`). Prefer [`Registry::try_with`] when a `Result` can be handled at construction time.
    pub fn with(self, extra: &[&'static dyn Module]) -> Registry {
        let mut modules = self.modules;
        modules.extend_from_slice(extra);
        Registry::build(modules, self.loaders, self.writers)
    }

    /// Fallible loader / writer registration: returns `Err(Recipe)` at build time on a duplicate or empty extension or
    /// duplicate loader / writer id.
    pub fn try_with_io(self, loaders: &[&'static dyn Loader], writers: &[&'static dyn Writer]) -> Result<Registry> {
        let r = self.with_io(loaders, writers);
        r.validate()?;
        Ok(r)
    }

    /// Loaders and writers from outside core (an external crate, a test harness), like `with` for modules; appended
    /// after the registered ones, in the given order. Prefer [`Registry::try_with_io`] to surface clashes immediately.
    pub fn with_io(self, loaders: &[&'static dyn Loader], writers: &[&'static dyn Writer]) -> Registry {
        let (mut l, mut w) = (self.loaders, self.writers);
        l.extend_from_slice(loaders);
        w.extend_from_slice(writers);
        Registry::build(self.modules, l, w)
    }

    /// `Err(Recipe("unknown module x; see `fymesher modules`"))` when absent, or `Err(Recipe)` if registration had a
    /// clash.
    pub fn get(&self, id: &str) -> Result<&'static dyn Module> {
        self.validate()?;
        self.modules
            .iter()
            .copied()
            .find(|m| m.info().id == id)
            .ok_or_else(|| Error::Recipe(format!("unknown module {id}; see `fymesher modules`")))
    }

    /// The modules, sorted by id.
    pub fn iter(&self) -> impl Iterator<Item = &'static dyn Module> + '_ {
        self.modules.iter().copied()
    }

    /// The loaders, in registration order.
    pub fn loaders(&self) -> impl Iterator<Item = &'static dyn Loader> + '_ {
        self.loaders.iter().copied()
    }

    /// The writers, in registration order.
    pub fn writers(&self) -> impl Iterator<Item = &'static dyn Writer> + '_ {
        self.writers.iter().copied()
    }

    /// The loader for a path's extension (case-insensitive, leading dot stripped on declared extensions);
    /// `Err(Invalid)` in the CLI's wording when unsupported, or `Err(Recipe)` if registration had a clash.
    pub fn loader_for(&self, path: &Path) -> Result<&'static dyn Loader> {
        self.validate()?;
        let ext = lower_ext(path);
        if let Some(l) = self
            .loaders
            .iter()
            .copied()
            .find(|l| !ext.is_empty() && l.extensions().iter().any(|e| norm_ext(e) == ext))
        {
            return Ok(l);
        }
        let shown = if ext.is_empty() { "(none)".to_string() } else { format!(".{ext}") };
        let all: Vec<&str> = self.loaders.iter().flat_map(|l| l.extensions().iter().copied()).collect();
        Err(Error::Invalid(format!("unsupported input extension {shown} for '{}' ({})", path.display(), ext_list(&all))))
    }

    /// With `id`: that writer, which must accept `w`. Without: the writer whose extensions contain the path's
    /// extension (case-insensitive, leading dot stripped on declared extensions) and which accepts `w`.
    /// `Err(Invalid)` in the CLI's wording otherwise, or `Err(Recipe)` if registration had a clash.
    pub fn writer_for(&self, path: &Path, w: &Writable<'_>, id: Option<&str>) -> Result<&'static dyn Writer> {
        self.validate()?;
        if let Some(id) = id {
            let wr = self
                .writers
                .iter()
                .copied()
                .find(|x| x.id() == id)
                .ok_or_else(|| Error::Invalid(format!("unknown writer {id} for '{}'", path.display())))?;
            return if wr.accepts(w) {
                Ok(wr)
            } else {
                Err(Error::Invalid(format!("writer {id} cannot write this output to '{}'", path.display())))
            };
        }
        let ext = lower_ext(path);
        if let Some(wr) = self
            .writers
            .iter()
            .copied()
            .find(|x| !ext.is_empty() && x.extensions().iter().any(|e| norm_ext(e) == ext) && x.accepts(w))
        {
            return Ok(wr);
        }
        let all: Vec<&str> =
            self.writers.iter().filter(|x| x.accepts(w)).flat_map(|x| x.extensions().iter().copied()).collect();
        Err(Error::Invalid(format!("unsupported output extension for '{}' ({})", path.display(), ext_list(&all))))
    }
}
