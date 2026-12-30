//! `quad.quadriflow`: the router module that runs the UPSTREAM QuadriFlow executable (Huang, Zhou, Niessner,
//! Shewchuk, Guibas, "QuadriFlow: A Scalable and Robust Method for Quadrangulation", SGP 2018;
//! <https://github.com/hjwdzh/QuadriFlow>), the solver behind Blender's "QuadriFlow Remesh", as a separate process.
//!
//! No QuadriFlow source is vendored, linked or translated here (owner decision FYM-OQ-13, 2026-12-11: the
//! upstream C++ is not vendored, not even behind a feature). The user builds the upstream executable out of tree
//! (`scripts/quadriflow/build_upstream.sh`) and points `FYMESHER_QUADRIFLOW` at it (or puts `quadriflow` on
//! `PATH`). This crate is `MIT OR Apache-2.0`: a triangle mesh goes out as an OBJ, the quad OBJ comes back.
//!
//! With the default parameters the module is a literal pass-through: the same `-i/-o/-f/-seed/-sharp/-boundary`
//! flags Blender's remesher sets, the mesh written with shortest round-trip `f64` text, the output read back
//! unchanged, so the result equals a standalone run on the same input. The extras are opt-in:
//! - `normalize`: solve in a unit box and map back (Blender refuses meshes with an edge shorter than 1e-4 object
//!   units; upstream itself has no such check, this makes the solve independent of the input's units);
//! - `budget_retries`: up to 2 extra solves with a proportional correction of the requested face count
//!   (QuadriFlow's scale is `sqrt(area / faces)`, so the face count it reaches is about proportional to the request;
//!   docs/research/QUADRIFLOW_PATH_v01.md section E), keeping the solve closest to the target.
//!
//! Cleaning in front (open / non-manifold inputs that QuadriFlow rejects) is a recipe step (`clean.t210`), not
//! hidden in here: `recipes/gallery/quad_quadriflow.json`.
//!
//! Unix hosts must retain normal SIGCHLD child-wait semantics (no auto-reap) and leave waiting for
//! solver children exclusively to this module. Timeout termination targets the private process group;
//! it does not cover descendants that leave the group or reap grandchildren on behalf of the host.

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{BufReader, Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use fymesher_core::asset::{Artefact, Surface};
use fymesher_core::module::{
    parse_typed, Connectivity, Cost, Determinism, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx,
};
use fymesher_core::quad::poly::PolyMesh;
use fymesher_core::registry::{Writable, Writer};
use fymesher_core::{Error, Result, TriMesh};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Environment variable naming the upstream QuadriFlow executable.
pub const ENV_BIN: &str = "FYMESHER_QUADRIFLOW";
/// Upstream commit the build script and the acceptance test pin.
pub const UPSTREAM_COMMIT: &str = "810b7a0";
const MAX_TARGET: usize = 10_000_000;
const MAX_RETRIES: usize = 2;
/// Maximum byte size of QuadriFlow's output OBJ (512 MiB), checked before and while streaming.
pub const MAX_OUTPUT_OBJ_BYTES: u64 = 512 * 1024 * 1024;
const MAX_OUTPUT_ELEMS: usize = 25_000_000;
const MAX_FACE_ARITY: usize = 64;
const MAX_LOG_TAIL_BYTES: u64 = 4096;

fn def_timeout() -> u64 {
    900
}
fn def_tol() -> f64 {
    0.05
}

/// Parameters of [`QuadQuadriflow`] (`quad.quadriflow`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct QuadriflowParams {
    /// Target quad count (QuadriFlow `-f`); `null` with `target_tris` also `null` = upstream's own default.
    pub target_faces: Option<usize>,
    /// Target in triangles (a quad = 2 triangles): `target_faces = round(target_tris / 2)`; for `$budget.tris`.
    pub target_tris: Option<usize>,
    /// QuadriFlow `-seed` (upstream default 0).
    pub seed: i32,
    /// QuadriFlow `-sharp`: keep dihedral > 60 degree edges.
    pub preserve_sharp: bool,
    /// QuadriFlow `-boundary`: keep open boundaries.
    pub preserve_boundary: bool,
    /// Extra: solve in a unit box (centre to the origin, longest side 1) and map back.
    pub normalize: bool,
    /// Extra: extra solves (0..=2) when the quad count misses the target by more than `budget_tol`.
    pub budget_retries: usize,
    /// Relative tolerance of the budget retry (0 < tol < 1, default 0.05).
    #[serde(default = "def_tol")]
    pub budget_tol: f64,
    /// Wall-clock limit per solve in seconds (1..=86400, default 900); the process is killed on expiry.
    #[serde(default = "def_timeout")]
    pub timeout_s: u64,
}

impl Default for QuadriflowParams {
    fn default() -> Self {
        QuadriflowParams {
            target_faces: None,
            target_tris: None,
            seed: 0,
            preserve_sharp: false,
            preserve_boundary: false,
            normalize: false,
            budget_retries: 0,
            budget_tol: def_tol(),
            timeout_s: def_timeout(),
        }
    }
}

impl QuadriflowParams {
    /// The quad target the upstream `-f` flag receives on the first solve.
    pub fn target(&self) -> Option<usize> {
        self.target_faces.or(self.target_tris.map(|t| t.div_ceil(2).max(1)))
    }

    fn validate(&self) -> Result<()> {
        let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{}: params: {f} {msg}", INFO.id)));
        if self.target_faces.is_some() && self.target_tris.is_some() {
            return bad("target_tris", "cannot set both `target_faces` and `target_tris`");
        }
        for (name, v) in [("target_faces", self.target_faces), ("target_tris", self.target_tris)] {
            if let Some(t) = v {
                if !(1..=MAX_TARGET).contains(&t) {
                    return bad(name, &format!("must be in 1..={MAX_TARGET}, got {t}"));
                }
            }
        }
        if self.budget_retries > MAX_RETRIES {
            return bad("budget_retries", &format!("must be in 0..={MAX_RETRIES} (at most 3 solves)"));
        }
        if self.budget_retries > 0 && self.target().is_none() {
            return bad("budget_retries", "needs `target_faces` or `target_tris`");
        }
        if !(self.budget_tol.is_finite() && self.budget_tol > 0.0 && self.budget_tol < 1.0) {
            return bad("budget_tol", "must be finite and in (0, 1)");
        }
        if !(1..=86_400).contains(&self.timeout_s) {
            return bad("timeout_s", "must be in 1..=86400");
        }
        Ok(())
    }
}

/// The upstream QuadriFlow executable as a router module (`quad.quadriflow`).
pub struct QuadQuadriflow;
/// Registered instance of [`QuadQuadriflow`].
pub static QUAD_QUADRIFLOW: QuadQuadriflow = QuadQuadriflow;
/// Writer of the module's output directory (`quad.quadriflow_dir`).
pub struct QuadriflowDirWriter;
/// Registered instance of [`QuadriflowDirWriter`].
pub static QUADRIFLOW_DIR_WRITER: QuadriflowDirWriter = QuadriflowDirWriter;

/// Modules this crate adds to a registry (`Registry::with`).
pub static MODULES: [&'static dyn Module; 1] = [&QUAD_QUADRIFLOW];
/// Writers this crate adds to a registry (`Registry::with_io`).
pub static WRITERS: [&'static dyn Writer; 1] = [&QUADRIFLOW_DIR_WRITER];

static INFO: ModuleInfo = ModuleInfo {
    id: "quad.quadriflow",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::Organic, ProblemClass::Scan, ProblemClass::CadSharpFeatures, ProblemClass::Any],
    connectivity: Connectivity::SurfaceOnly,
    licence: Licence::External,
    determinism: Determinism::Seeded,
    cost: Cost::Heavy,
    timeout_s: None,
    weights: None,
    summary: "Upstream QuadriFlow (SGP 2018, the solver of Blender's QuadriFlow Remesh) run as an external process; \
              opt-in unit-box solve and budget retry",
    catalogue: &["QuadriFlow: BSD-3-Clause with an enhancements clause; external executable, not linked or vendored"],
    bytes_per_tri: 400.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "target_faces", ty: "Option<usize>", default: "null", doc: "target quads (QuadriFlow -f; 1..=1e7)" },
    ParamDoc { name: "target_tris", ty: "Option<usize>", default: "null", doc: "target in triangles, quads = ceil(tris / 2) (excl. target_faces)" },
    ParamDoc { name: "seed", ty: "i32", default: "0", doc: "QuadriFlow -seed" },
    ParamDoc { name: "preserve_sharp", ty: "bool", default: "false", doc: "QuadriFlow -sharp (dihedral > 60 deg)" },
    ParamDoc { name: "preserve_boundary", ty: "bool", default: "false", doc: "QuadriFlow -boundary" },
    ParamDoc { name: "normalize", ty: "bool", default: "false", doc: "solve in a unit box and map back" },
    ParamDoc { name: "budget_retries", ty: "usize", default: "0", doc: "extra solves (0..=2) to land within budget_tol of the target" },
    ParamDoc { name: "budget_tol", ty: "f64", default: "0.05", doc: "relative budget tolerance for the retry (0..1)" },
    ParamDoc { name: "timeout_s", ty: "u64", default: "900", doc: "wall-clock limit per solve, process killed on expiry (1..=86400)" },
];

fn is_executable_file(p: &Path) -> bool {
    let Ok(md) = std::fs::metadata(p) else {
        return false;
    };
    if !md.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        (md.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn resolve_against_cwd(p: PathBuf) -> Result<PathBuf> {
    if p.is_relative() {
        let cwd = std::env::current_dir()
            .map_err(|e| Error::Invalid(format!("{}: cannot resolve current directory for '{}': {e}", INFO.id, p.display())))?;
        Ok(cwd.join(p))
    } else {
        Ok(p)
    }
}

/// The executable: `$FYMESHER_QUADRIFLOW`, else `quadriflow` on `PATH`.
pub fn find_executable() -> Result<PathBuf> {
    find_executable_with(std::env::var_os(ENV_BIN), std::env::var_os("PATH"))
}

/// [`find_executable`] with the two environment values passed in (tests must not rewrite the process `PATH`: every
/// concurrently running stub script would lose `cp` / `grep`; FYM-T44).
pub fn find_executable_with(env_bin: Option<OsString>, path: Option<OsString>) -> Result<PathBuf> {
    if let Some(p) = env_bin.filter(|p| !p.is_empty()) {
        let p = PathBuf::from(p);
        if !p.is_file() {
            return Err(Error::Invalid(format!(
                "{}: {ENV_BIN}='{}' is not a file (build it with scripts/quadriflow/build_upstream.sh)",
                INFO.id,
                p.display()
            )));
        }
        if !is_executable_file(&p) {
            return Err(Error::Invalid(format!(
                "{}: {ENV_BIN}='{}' is not executable (build it with scripts/quadriflow/build_upstream.sh)",
                INFO.id,
                p.display()
            )));
        }
        return resolve_against_cwd(p);
    }
    if let Some(path) = path {
        for dir in std::env::split_paths(&path) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let c = dir.join("quadriflow");
            if is_executable_file(&c) {
                return resolve_against_cwd(c);
            }
        }
    }
    Err(Error::Invalid(format!(
        "{}: no QuadriFlow executable: set {ENV_BIN}=<path> or put `quadriflow` on PATH \
         (build it out of tree with scripts/quadriflow/build_upstream.sh)",
        INFO.id
    )))
}

/// One QuadriFlow solve as recorded in the report.
#[derive(Clone, Debug, Serialize)]
pub struct SolveRecord {
    /// `-f` passed (None = flag omitted)
    pub requested: Option<usize>,
    /// faces read back
    pub faces: usize,
    /// vertices read back
    pub verts: usize,
    /// wall seconds of the process
    pub seconds: f64,
}

/// Unit-box map: `p' = (p - centre) / scale`.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct BoxMap {
    /// bounding-box centre
    pub centre: [f64; 3],
    /// longest bounding-box side (1 when degenerate)
    pub scale: f64,
}

impl BoxMap {
    /// The map that puts `m` into a box of longest side 1 centred at the origin.
    pub fn of(m: &TriMesh) -> BoxMap {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in &m.positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let centre = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
        let side = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max);
        let scale = if side.is_finite() && side > 0.0 { side } else { 1.0 };
        BoxMap { centre, scale }
    }
}

/// Write a triangle OBJ with shortest round-trip `f64` text (`{}`), optionally through a [`BoxMap`].
pub fn write_tri_obj(path: &Path, m: &TriMesh, map: Option<&BoxMap>) -> std::io::Result<()> {
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    for p in &m.positions {
        let q = match map {
            Some(b) => [(p[0] - b.centre[0]) / b.scale, (p[1] - b.centre[1]) / b.scale, (p[2] - b.centre[2]) / b.scale],
            None => *p,
        };
        writeln!(w, "v {} {} {}", q[0], q[1], q[2])?;
    }
    for t in &m.triangles {
        writeln!(w, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1)?;
    }
    w.flush()
}

/// Read QuadriFlow's output OBJ (`v x y z`, `f a b c d`; 1-based; only `v` and `f` lines are used; `a/b/c` index
/// forms take the first number). Non-finite coordinates and faces with out-of-range indices are errors.
pub fn read_poly_obj(text: &str, map: Option<&BoxMap>) -> Result<PolyMesh> {
    if text.len() as u64 > MAX_OUTPUT_OBJ_BYTES {
        return Err(Error::Invalid(format!(
            "{}: output OBJ is {} bytes, above the {MAX_OUTPUT_OBJ_BYTES}-byte limit",
            INFO.id,
            text.len()
        )));
    }
    read_poly_obj_reader(std::io::Cursor::new(text.as_bytes()), map)
}

fn read_poly_obj_reader<R: std::io::BufRead>(mut reader: R, map: Option<&BoxMap>) -> Result<PolyMesh> {
    let mut positions = Vec::new();
    let mut faces: Vec<Vec<u32>> = Vec::new();
    let mut line = String::new();
    let mut total_bytes = 0u64;
    let mut ln = 0usize;
    loop {
        line.clear();
        let n_read = reader
            .read_line(&mut line)
            .map_err(|e| Error::Invalid(format!("{}: output line {}: bad OBJ data: {e}", INFO.id, ln + 1)))?;
        if n_read == 0 {
            break;
        }
        total_bytes = total_bytes.saturating_add(n_read as u64);
        if total_bytes > MAX_OUTPUT_OBJ_BYTES {
            return Err(Error::Invalid(format!(
                "{}: output OBJ exceeds the {MAX_OUTPUT_OBJ_BYTES}-byte limit",
                INFO.id
            )));
        }
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                if positions.len() >= MAX_OUTPUT_ELEMS {
                    return Err(Error::Invalid(format!(
                        "{}: output vertex count exceeds {MAX_OUTPUT_ELEMS}",
                        INFO.id
                    )));
                }
                let mut c = [0.0f64; 3];
                for x in c.iter_mut() {
                    *x = it
                        .next()
                        .and_then(|s| s.parse::<f64>().ok())
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| Error::Invalid(format!("{}: output line {}: bad vertex", INFO.id, ln + 1)))?;
                }
                if let Some(b) = map {
                    for k in 0..3 {
                        c[k] = c[k] * b.scale + b.centre[k];
                        if !c[k].is_finite() {
                            return Err(Error::Invalid(format!("{}: output line {}: non-finite vertex", INFO.id, ln + 1)));
                        }
                    }
                }
                positions.push(c);
            }
            Some("f") => {
                if faces.len() >= MAX_OUTPUT_ELEMS {
                    return Err(Error::Invalid(format!(
                        "{}: output face count exceeds {MAX_OUTPUT_ELEMS}",
                        INFO.id
                    )));
                }
                let mut f = Vec::with_capacity(4);
                for tok in it {
                    if f.len() >= MAX_FACE_ARITY {
                        return Err(Error::Invalid(format!(
                            "{}: output line {}: face arity exceeds {MAX_FACE_ARITY}",
                            INFO.id,
                            ln + 1
                        )));
                    }
                    let i: i64 = tok
                        .split('/')
                        .next()
                        .and_then(|s| s.parse().ok())
                        .ok_or_else(|| Error::Invalid(format!("{}: output line {}: bad face", INFO.id, ln + 1)))?;
                    if i < 1 || i > u32::MAX as i64 {
                        return Err(Error::Invalid(format!("{}: output line {}: index {i} out of range", INFO.id, ln + 1)));
                    }
                    f.push((i - 1) as u32);
                }
                faces.push(f);
            }
            _ => {}
        }
        ln += 1;
    }
    let n = u32::try_from(positions.len()).unwrap_or(u32::MAX);
    if let Some(f) = faces.iter().find(|f| f.len() < 3 || f.iter().any(|&v| v >= n)) {
        return Err(Error::Invalid(format!("{}: output face {f:?} is invalid ({n} vertices)", INFO.id)));
    }
    Ok(PolyMesh { positions, faces })
}

static SCRATCH: AtomicU64 = AtomicU64::new(0);

/// A unique scratch directory under the system temp dir (`$TMPDIR`), removed on drop.
struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Result<Scratch> {
        let base = std::env::temp_dir();
        std::fs::create_dir_all(&base)
            .map_err(|e| Error::Invalid(format!("{}: temp dir '{}': {e}", INFO.id, base.display())))?;
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let d = base.join(format!(
            "fymesher-quadriflow-{}-{nanos}-{}",
            std::process::id(),
            SCRATCH.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&d)
            .map_err(|e| Error::Invalid(format!("{}: scratch dir '{}': {e}", INFO.id, d.display())))?;
        Ok(Scratch(d))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tail(p: &Path) -> String {
    let Ok(mut f) = std::fs::File::open(p) else {
        return String::new();
    };
    if let Ok(md) = f.metadata() {
        if md.len() > MAX_LOG_TAIL_BYTES {
            let _ = f.seek(SeekFrom::End(-(MAX_LOG_TAIL_BYTES as i64)));
        }
    }
    let mut buf = Vec::with_capacity(MAX_LOG_TAIL_BYTES as usize);
    if f.take(MAX_LOG_TAIL_BYTES).read_to_end(&mut buf).is_err() {
        return String::new();
    }
    let s = String::from_utf8_lossy(&buf);
    let t: Vec<&str> = s.lines().rev().take(6).collect();
    t.into_iter().rev().collect::<Vec<_>>().join(" | ")
}

/// Upstream command-line flags for one solve (the same set Blender's remesher passes through its C API).
pub fn upstream_args(input: &Path, output: &Path, faces: Option<usize>, p: &QuadriflowParams) -> Vec<String> {
    let mut a = vec!["-i".to_string(), input.display().to_string(), "-o".to_string(), output.display().to_string()];
    if let Some(f) = faces {
        a.push("-f".into());
        a.push(f.to_string());
    }
    a.push("-seed".into());
    a.push(p.seed.to_string());
    if p.preserve_sharp {
        a.push("-sharp".into());
    }
    if p.preserve_boundary {
        a.push("-boundary".into());
    }
    a
}

fn upstream_os_args(input: &Path, output: &Path, faces: Option<usize>, p: &QuadriflowParams) -> Vec<OsString> {
    let mut a = vec![
        OsString::from("-i"),
        input.as_os_str().to_owned(),
        OsString::from("-o"),
        output.as_os_str().to_owned(),
    ];
    if let Some(f) = faces {
        a.push(OsString::from("-f"));
        a.push(OsString::from(f.to_string()));
    }
    a.push(OsString::from("-seed"));
    a.push(OsString::from(p.seed.to_string()));
    if p.preserve_sharp {
        a.push(OsString::from("-sharp"));
    }
    if p.preserve_boundary {
        a.push(OsString::from("-boundary"));
    }
    a
}

#[cfg(unix)]
fn kill_solver_group(child: &fymesher_core::progress::GuardedChild) -> std::io::Result<()> {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGKILL: i32 = 9; // Unix ABI, as in fymesher_core::progress
    let pgid = i32::try_from(child.id())
        .ok()
        .filter(|&p| p > 1)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid solver process group"))?;
    // SAFETY: process_group(0) made this leader the group ID. The sole waiter just observed
    // Ok(None); even if it exits now, the unreaped leader pins that ID until we wait below.
    if unsafe { kill(-pgid, SIGKILL) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

fn terminate_solver(mut child: fymesher_core::progress::GuardedChild) -> std::io::Result<()> {
    #[cfg(unix)]
    let group_error = match kill_solver_group(&child) {
        // ECHILD (10): SIGCHLD is ignored, so the kernel reaped the killed leader itself. The kill succeeded.
        Ok(()) => {
            return match child.release().wait() {
                Err(e) if e.raw_os_error() != Some(10) => Err(e),
                _ => Ok(()),
            }
        }
        Err(e) => Some(e),
    };
    #[cfg(not(unix))]
    let group_error: Option<std::io::Error> = None;
    if let Err(e) = child.kill() {
        let mut child = child.release();
        // A concurrent exit is not a failed kill. Never send another signal after a reap or poll error.
        if child.try_wait()?.is_some() {
            return group_error.map_or(Ok(()), Err);
        }
        // Don't block the caller on a child we couldn't stop. Only wait for this specific child.
        std::thread::Builder::new().spawn(move || {
            let _ = child.wait();
        })?;
        return Err(e);
    }
    child.release().wait()?;
    group_error.map_or(Ok(()), Err) // direct fallback cannot certify group termination
}

/// One solve: write `input.obj`, run the executable, read `output.obj`. `deadline` is the router's (Error::Timeout).
pub fn solve_once(
    exe: &Path,
    m: &TriMesh,
    faces: Option<usize>,
    p: &QuadriflowParams,
    deadline: Option<Instant>,
) -> Result<(PolyMesh, SolveRecord)> {
    let exe = resolve_against_cwd(exe.to_path_buf())?;
    let sc = Scratch::new()?;
    // FYM-P1: a cancelled run removes the scratch dir and kills the solver's process group
    let _p1_temp = fymesher_core::progress::guard_temp(sc.0.clone());
    let (inp, out) = (sc.0.join("input.obj"), sc.0.join("output.obj"));
    let map = p.normalize.then(|| BoxMap::of(m));
    write_tri_obj(&inp, m, map.as_ref()).map_err(|e| Error::Invalid(format!("{}: write '{}': {e}", INFO.id, inp.display())))?;
    let (log_out, log_err) = (sc.0.join("stdout.txt"), sc.0.join("stderr.txt"));
    let open = |q: &Path| std::fs::File::create(q).map_err(|e| Error::Invalid(format!("{}: '{}': {e}", INFO.id, q.display())));
    let tool = exe.display().to_string();
    let t0 = Instant::now();
    let own = t0
        .checked_add(Duration::from_secs(p.timeout_s))
        .ok_or_else(|| Error::Invalid("timeout_s overflows deadline".into()))?;
    let mut cmd = Command::new(&exe);
    cmd.args(upstream_os_args(&inp, &out, faces, p))
        .current_dir(&sc.0)
        .stdin(Stdio::null())
        .stdout(open(&log_out)?)
        .stderr(open(&log_err)?);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0);
    }
    // ETXTBSY ("Text file busy") is transient: a thread that forks while another thread still holds a write fd on a
    // just-written executable leaves that fd in the child until its exec. Bounded retry, 20 x 25 ms (FYM-T44).
    let mut tries = 0;
    let mut child = loop {
        match fymesher_core::progress::spawn_guarded(&mut cmd) {
            Ok(c) => break c,
            Err(e) if e.raw_os_error() == Some(26) && tries < 20 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => return Err(Error::External { tool: tool.clone(), code: None, msg: format!("spawn: {e}") }),
        }
    };
    fymesher_core::progress::stage("quadriflow");
    let status = loop {
        // the external solver reports no fraction: `fraction: null` + heartbeats; also the cancel checkpoint
        fymesher_core::progress::working();
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()), // ECHILD or uncertain ownership: no numeric signals
        }
        let now = Instant::now();
        if deadline.is_some_and(|d| now >= d) || now >= own {
            terminate_solver(child).map_err(|e| Error::External {
                tool: tool.clone(),
                code: None,
                msg: format!("timeout cleanup failed: {e}"),
            })?;
            if deadline.is_some_and(|d| now >= d) {
                let budget = deadline.map_or(0, |d| d.saturating_duration_since(t0).as_secs().max(1));
                return Err(Error::Timeout { seconds: budget });
            }
            return Err(Error::External {
                tool,
                code: None,
                msg: format!("killed after timeout_s = {} s (stdout: {})", p.timeout_s, tail(&log_out)),
            });
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let seconds = t0.elapsed().as_secs_f64();
    if !status.success() {
        return Err(Error::External {
            tool,
            code: status.code(),
            msg: format!(
                "exited with {status} (QuadriFlow needs a manifold, consistently oriented mesh: put clean.t210 in \
                 front); stdout: {}; stderr: {}",
                tail(&log_out),
                tail(&log_err)
            ),
        });
    }
    let md = std::fs::symlink_metadata(&out).map_err(|e| Error::External {
        tool: tool.clone(),
        code: status.code(),
        msg: format!("no output OBJ: {e}; stdout: {}", tail(&log_out)),
    })?;
    if !md.file_type().is_file() {
        return Err(Error::External {
            tool,
            code: status.code(),
            msg: "output OBJ is not a regular file".into(),
        });
    }
    if md.len() > MAX_OUTPUT_OBJ_BYTES {
        return Err(Error::External {
            tool,
            code: status.code(),
            msg: format!("output OBJ is {} bytes, above the {MAX_OUTPUT_OBJ_BYTES}-byte limit", md.len()),
        });
    }
    let out_file = std::fs::File::open(&out).map_err(|e| Error::External {
        tool: tool.clone(),
        code: status.code(),
        msg: format!("cannot open output OBJ: {e}; stdout: {}", tail(&log_out)),
    })?;
    let pm = read_poly_obj_reader(BufReader::new(out_file.take(MAX_OUTPUT_OBJ_BYTES + 1)), map.as_ref())?;
    if pm.faces.is_empty() {
        return Err(Error::External { tool, code: status.code(), msg: format!("produced no faces; stdout: {}", tail(&log_out)) });
    }
    let rec = SolveRecord { requested: faces, faces: pm.faces.len(), verts: pm.positions.len(), seconds };
    Ok((pm, rec))
}

/// Next requested count of the budget retry: `f * target / got` (QuadriFlow's reached count is about proportional
/// to the request), clamped to `[target / 4, 4 * target]`.
pub fn next_request(prev_request: usize, got: usize, target: usize) -> usize {
    let got = got.max(1) as f64;
    let f = (prev_request as f64 * target as f64 / got).round();
    f.clamp((target as f64 / 4.0).max(1.0), (target as f64 * 4.0).min(MAX_TARGET as f64)) as usize
}

/// The whole module solve with the opt-in budget retry: returns the solve closest to the target and all records.
pub fn solve(
    exe: &Path,
    m: &TriMesh,
    p: &QuadriflowParams,
    deadline: Option<Instant>,
) -> Result<(PolyMesh, Vec<SolveRecord>, usize)> {
    let target = p.target();
    let (mut best, r0) = solve_once(exe, m, target, p, deadline)?;
    let mut recs = vec![r0];
    let mut best_i = 0usize;
    if let Some(t) = target {
        let miss = |f: usize| (f as f64 - t as f64).abs() / t as f64;
        let mut req = t;
        for _ in 0..p.budget_retries {
            let last = recs.last().map_or(t, |r| r.faces);
            if miss(last) <= p.budget_tol {
                break;
            }
            let next = next_request(req, last, t);
            if next == req {
                break;
            }
            req = next;
            let (pm, r) = solve_once(exe, m, Some(req), p, deadline)?;
            let better = miss(r.faces) < miss(recs[best_i].faces);
            recs.push(r);
            if better {
                best = pm;
                best_i = recs.len() - 1;
            }
        }
    }
    Ok((best, recs, best_i))
}

impl Module for QuadQuadriflow {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(QuadriflowParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<QuadriflowParams>(INFO.id, v)?;
        p.get::<QuadriflowParams>()?.validate()?;
        Ok(p)
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let qp = p.get::<QuadriflowParams>()?.clone();
        let exe = find_executable()?;
        let m = cx.asset.tri()?;
        fymesher_core::io::validate(m)?;
        let faces_in = m.n_faces();
        let map = qp.normalize.then(|| BoxMap::of(m));
        let (pm, recs, best_i) = solve(&exe, m, &qp, cx.deadline)?;
        let quads = pm.faces.iter().filter(|f| f.len() == 4).count();
        let (faces_out, verts_out) = (pm.faces.len(), pm.positions.len());
        let target = qp.target();
        let ratio = target.map(|t| faces_out as f64 / t as f64);
        let pm = Arc::new(pm);
        cx.asset.replace_surface(Surface::Poly(Arc::clone(&pm)));
        let detail = json!({
            "executable": exe.display().to_string(),
            "upstream_commit_expected": UPSTREAM_COMMIT,
            "target_faces": target,
            "params": qp,
            "box_map": map,
            "solves": recs,
            "chosen_solve": best_i,
            "budget_ratio": ratio,
        });
        cx.asset.put_artefact(
            "quadriflow_dir",
            Artefact {
                surface: Some(Surface::Poly(Arc::clone(&pm))),
                files: Vec::new(),
                json: Some(json!({"kind": INFO.id, "report": detail})),
            },
        );
        let mut counts = BTreeMap::from([
            ("quads".to_string(), quads as i64),
            ("solves".to_string(), recs.len() as i64),
        ]);
        let mut quality = BTreeMap::new();
        if let (Some(r), Some(_)) = (ratio, target) {
            quality.insert("budget_ratio".to_string(), r);
            counts.insert("budget_hit".to_string(), i64::from((r - 1.0).abs() <= qp.budget_tol));
        }
        Ok(Report { faces_in, faces_out, verts_out, counts, quality, detail, ..Report::default() })
    }
}

impl Writer for QuadriflowDirWriter {
    fn id(&self) -> &'static str {
        "quad.quadriflow_dir"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &[]
    }

    fn accepts(&self, w: &Writable<'_>) -> bool {
        // like quad.lod_dir: any artefact at plan time (no payload yet); `write` checks the payload kind
        matches!(w, Writable::Artefact(_))
    }

    /// `<dir>/lod0_quads_v01.obj` (polygons, shortest round-trip text), `<dir>/lod0_v01.glb` (triangulated) and
    /// `<dir>/quadriflow_report.json`: the file names of the `quad.lod_dir` layout, so quad tools read both.
    fn write(&self, path: &Path, w: &Writable<'_>) -> Result<()> {
        let bad = |m: String| Error::Invalid(format!("writer {}: {m}", self.id()));
        let Writable::Artefact(a) = w else { return Err(bad(format!("cannot write this output to '{}'", path.display()))) };
        if a.json.as_ref().and_then(|j| j.get("kind")).and_then(|k| k.as_str()) != Some(INFO.id) {
            return Err(bad(format!("'{}': the artefact is not a quad.quadriflow output", path.display())));
        }
        let Some(Surface::Poly(pm)) = &a.surface else { return Err(bad("artefact has no polygon surface".into())) };
        fymesher_core::io::refuse_symlink_output(path)?;
        if std::fs::metadata(path).is_ok_and(|md| !md.is_dir()) {
            return Err(bad(format!("'{}' is a file, a directory is written", path.display())));
        }
        fymesher_core::progress::create_dir_all_tracked(path).map_err(|e| bad(format!("cannot create directory '{}': {e}", path.display())))?;
        let obj = path.join("lod0_quads_v01.obj");
        let glb = path.join("lod0_v01.glb");
        for f in [&obj, &glb] {
            fymesher_core::io::refuse_symlink_output(f)?;
        }
        let mut s = String::with_capacity(pm.positions.len() * 48 + pm.faces.len() * 32);
        for q in &pm.positions {
            s.push_str(&format!("v {} {} {}\n", q[0], q[1], q[2]));
        }
        for f in &pm.faces {
            let ix: Vec<String> = f.iter().map(|v| (v + 1).to_string()).collect();
            s.push_str(&format!("f {}\n", ix.join(" ")));
        }
        fymesher_core::io::atomic_write_bytes(&obj, s.as_bytes()).map_err(|e| bad(format!("cannot write '{}': {e}", obj.display())))?;
        fymesher_core::io::save_glb(&glb, &pm.triangulate())?;
        let rep = json!({
            "report": a.json.as_ref().and_then(|j| j.get("report")).cloned().unwrap_or(Value::Null),
            "files": {"quads_obj": obj.display().to_string(), "glb": glb.display().to_string()},
            "check": pm.check(),
        });
        let rp = path.join("quadriflow_report.json");
        fymesher_core::io::refuse_symlink_output(&rp)?;
        fymesher_core::io::atomic_write_bytes(&rp, serde_json::to_string_pretty(&rep)?.as_bytes()).map_err(|e| bad(format!("cannot write '{}': {e}", rp.display())))?;
        Ok(())
    }
}
