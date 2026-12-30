//! fymesher-core: the Rust core of fymesher, a remesher for AI-generated / voxel-remeshed game props.
//!
//! Stage map (see docs/DESIGN.md): clean/shell -> features -> cross-field -> guidance -> param/IGM ->
//! quad extraction -> cleanup -> LODs -> UV -> bake handoff. M0 implements IO, topology report,
//! sharp-feature detection, guide files, a feature-preserving isotropic remesher (Botsch & Kobbelt 2004)
//! and quality metrics.

/// FYM-F1 (review LA3-1): stderr lines never panic. std's `eprintln!` panics when stderr is closed (`2>&1 | head`
/// after the reader exits: EPIPE, SIGPIPE being ignored), which turned a healthy run into exit 101; this crate-wide
/// shadow (textual `macro_rules!` scope covers every module declared below) writes the same line under the stderr
/// lock and drops a write error, so the run keeps its real exit code (the line is lost, as on a closed stdout).
macro_rules! eprintln {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr(), $($arg)*);
    }};
}

pub mod asset;
pub mod attrs;
pub mod bake;
pub mod bounds;
pub mod bvh;
pub mod clean;
pub mod close;
pub mod decimate;
pub mod decimate_controls;
pub mod diagnose;
pub mod drivers;
pub mod edges;
pub mod fair;
pub mod features;
pub mod fill;
pub mod field;
pub mod guides;
pub mod halfedge;
pub mod io;
pub mod io_ply;
pub mod math;
pub mod mesh;
pub mod metrics;
pub mod module;
pub mod modules;
pub mod multipart;
pub mod part_proxy;
pub mod prepass;
pub mod primitives;
pub mod progress;
pub mod quad;
pub mod regions;
pub mod registry;
pub mod remesh;
pub mod skin;
mod spd;
pub mod self_shell;
pub mod scratch_dir;
pub mod shell_orient;
pub mod router;
pub mod uv;
pub mod visibility;
pub mod voxel;
pub mod watertight;
pub mod zip;

/// FYM-FIX318 test instrumentation: a counting allocator with per-thread counters (tests running in parallel are not
/// seen; a measured closure runs inside a 1-thread rayon pool).
#[cfg(test)]
mod test_alloc {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    thread_local! {
        static LIVE: Cell<isize> = const { Cell::new(0) };
        static PEAK: Cell<isize> = const { Cell::new(0) };
    }
    struct Counting;
    fn add(d: isize) {
        let l = LIVE.get() + d;
        LIVE.set(l);
        PEAK.set(PEAK.get().max(l));
    }
    // SAFETY: every call is forwarded to the system allocator unchanged; the counters never allocate.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            add(l.size() as isize);
            System.alloc(l)
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            add(-(l.size() as isize));
            System.dealloc(p, l)
        }
    }
    #[global_allocator]
    static ALLOC: Counting = Counting;

    /// The result of `f` and the most bytes this thread held above its starting point while `f` ran.
    pub(crate) fn peak_of<T>(f: impl FnOnce() -> T) -> (T, usize) {
        let base = LIVE.get();
        PEAK.set(base);
        let r = f();
        (r, (PEAK.get() - base).max(0) as usize)
    }
}

pub use asset::{Analysis, AnalysisKind, Asset, Surface};
pub use features::{detect_features, FeatureSet, VertexKind};
pub use guides::Guides;
pub use halfedge::{topology_report, HalfEdgeMesh, TopologyReport};
pub use mesh::TriMesh;
pub use module::{Module, ModuleInfo, ModuleKind, Params, Report};
pub use registry::Registry;
pub use remesh::isotropic::{remesh_isotropic, IsotropicParams, RemeshStats};
pub use visibility::{face_visibility, hidden_share, HiddenShare, VisParams, Visibility, ViewSet};
pub use voxel::{vc_ladder, voxel_remesh, LadderParams, LodReport, Resolution, SignMethod, VoxelParams, VoxelReport};

/// Errors surfaced by fymesher-core.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("obj: {0}")]
    Obj(#[from] tobj::LoadError),
    #[error("gltf: {0}")]
    Gltf(#[from] gltf::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported file format: {0}")]
    Format(String),
    #[error("topology: {0}")]
    Topology(String),
    #[error("invalid input: {0}")]
    Invalid(String),
    // ---- router framework (ROUTER_v02 1.2, FYM-L1b-1); appended after the existing variants, which keep their
    // order and Display text ----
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
    /// FYM-UV1: the unwrapper could not meet its guarantees (0 flipped, 0 overlapping, inside [0, 1]^2) or pack.
    #[error("uv: {0}")]
    Uv(String),
}

pub type Result<T> = std::result::Result<T, Error>;
