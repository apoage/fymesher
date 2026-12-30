//! Linear recipe executor (ROUTER_v02 1.3, 2.1; FYM-L1b-3).
//!
//! Executes a statically validated [`PlannedRecipe`] on an [`Asset`]:
//! - pins `"source"` at load ONLY when [`LivenessPlan::pin_source_at_load`] requires it (M4, N2);
//! - runs whole-asset modules (`Analysis`, `Transform`, `Segment`, `Regulariser`) exclusively through
//!   [`crate::module::run_step`], and `Metric` modules through `Module::evaluate`;
//! - aborts immediately on the first failed step (never retries on the same `Asset`), and if a failing step replaced or
//!   mutated the main surface before returning `Err`, reports that the asset surface was partly changed (D4 P3 #2);
//! - writes `Step::Save` outputs (streaming `scores` and `features` JSON directly to buffered files without building
//!   intermediate `serde_json::Value` arrays);
//! - evicts dead produced analyses, base analyses, and reference surfaces right after their last consumer (M4),
//!   recording every eviction and `Cache::heap_bytes()` in `Asset.trace` and `<out_dir>/run.json`.

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::asset::{Analysis, AnalysisKey, AnalysisKind, Asset, Provenance, RefName, Scope, StepRecord, Surface, Weld};
use crate::mesh::TriMesh;
use crate::module::{run_step, Inputs, ModuleKind, Report};
use crate::registry::{Registry, Writable};
use crate::router::bind::{plan_recipe, PlannedRecipe, PlannedRun, PlannedSave, PlannedStep, ResolvedBinding, SaveTarget};
use crate::router::live::LivenessPlan;
use crate::router::recipe::Recipe;
use crate::visibility::{params_json, save_visibility_glb, VisParams};
use crate::{Error, Result};

/// Execution options for [`execute`].
#[derive(Clone, Copy, Default)]
pub struct ExecOpts<'a> {
    /// Output directory for `Step::Save` files and `run.json`.
    pub out_dir: Option<&'a Path>,
    /// Write `<out_dir>/run.json` after all steps succeed.
    pub write_run_json: bool,
    /// Optional external candidate `Asset` for two-mesh `Metric` steps (`score`, `dist`, `guide-check`).
    pub candidate: Option<&'a Asset>,
    /// Optional clean design `Asset` for design-truth `Metric` evaluations.
    pub design: Option<&'a Asset>,
    /// Populate human-readable per-step explanation lines in [`RunSummary::explain`].
    pub explain: bool,
}

/// Summary of a completed linear recipe execution (written to `<out_dir>/run.json` and printed on stdout by
/// `fymesher run`).
#[derive(Clone, Debug, Serialize)]
pub struct RunSummary {
    /// Recipe identifier.
    pub recipe: String,
    /// Compile-time build identity (`Asset::BUILD_ID`).
    pub build_id: &'static str,
    /// Input file path when loaded from disk.
    pub input: Option<String>,
    /// Hex FNV-1a 64 of the input file bytes when loaded from disk.
    pub input_fnv1a64: Option<String>,
    /// Asset provenance.
    pub provenance: Provenance,
    /// Face count of the loaded asset before step 0.
    pub faces_in: usize,
    /// Face count of the main surface after the final step.
    pub faces_out: usize,
    /// Hex FNV-1a 64 content hash of the final main surface.
    pub surface_fnv1a64: String,
    /// Relative paths under `out_dir` written by `Step::Save`.
    pub saved: Vec<String>,
    /// Wall-clock duration in seconds.
    pub seconds: f64,
    /// Process peak RSS in MiB (`/proc/self/status` `VmHWM`), when available.
    pub peak_rss_mb: Option<f64>,
    /// Step-by-step execution trace (`Asset.trace`).
    pub steps: Vec<StepRecord>,
    /// Command notes in execution order, shared by stdout and run.json.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// Optional `--explain` lines describing bindings, decisions, and evictions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub explain: Option<Vec<String>>,
    /// The WATERTIGHT RULE post-condition (FYM-WT1): the loaded input against every saved surface (the final surface
    /// when nothing is saved). `None` when the run writes no files (no output directory).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub watertight_check: Option<crate::watertight::WatertightCheck>,
    /// FYM-P5: the pre-pass that reduced the loaded input before step 0 (`fymesher run --prepass`); absent when off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prepass: Option<serde_json::Value>,
}

fn surface_tri(s: &Surface) -> std::borrow::Cow<'_, TriMesh> {
    match s {
        Surface::Tri(m) => std::borrow::Cow::Borrowed(m.as_ref()),
        Surface::Poly(pm) => std::borrow::Cow::Owned(pm.triangulate()),
    }
}

/// A step's report labels its output open on purpose (`detail.open_by_design == true`, e.g. `topo.drop_hidden`).
fn step_open_by_design(r: &Report) -> bool {
    r.detail.get("open_by_design").and_then(|v| v.as_bool()) == Some(true)
}

/// Read Linux `VmHWM` (peak RSS) from `/proc/self/status` in MiB, rounded to 0.1 MiB; `None` if unavailable.
/// The CLI's `peak_rss_mb` differs: it returns the unrounded `kB / 1024.0`, and `0.0` if unavailable.
pub fn read_peak_rss_mb() -> Option<f64> {
    let s = fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some((kb / 102.4).round() / 10.0);
        }
    }
    None
}

/// Zero-allocation serializer writing `&[f32]` with each element widened to `f64`, matching `serde_json::json!(score)`
/// byte-for-byte without allocating an 84 MB `Vec<serde_json::Value>` on 2.6 M-triangle meshes.
struct F32AsValueNumbers<'a>(&'a [f32]);

impl Serialize for F32AsValueNumbers<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for &x in self.0 {
            seq.serialize_element(&(x as f64))?;
        }
        seq.end()
    }
}

/// Streaming serializer matching `json!({"format": "fymesher-visibility-scores/1", ...})` (alphabetical key order).
#[derive(Serialize)]
struct ScoresDoc<'a> {
    directions: usize,
    face_order: &'static str,
    faces: usize,
    format: &'static str,
    input: &'a str,
    input_fnv1a64: &'a str,
    params: serde_json::Value,
    score: F32AsValueNumbers<'a>,
    views_per_side_max: usize,
    weld: f64,
}

/// Streaming serializer matching `json!({"input": ..., "mode": ..., "edges": ...})` (alphabetical key order).
#[derive(Serialize)]
struct FeaturesDoc<'a> {
    edges: &'a [(u32, u32)],
    input: &'a str,
    mode: &'a str,
}

fn build_inputs(
    pr: &PlannedRun,
    asset: &Asset,
    produced_keys: &BTreeMap<(usize, AnalysisKind), AnalysisKey>,
) -> Result<Inputs> {
    let mut inputs = Inputs::default();
    for b in &pr.bindings {
        match &b.source {
            ResolvedBinding::Step { producer_step, producer_id, kind } => {
                let key = produced_keys.get(&(*producer_step, *kind)).ok_or_else(|| {
                    Error::Recipe(format!(
                        "step {}: input '{}' ({kind:?}) from step '{producer_id}' was not produced",
                        pr.id, b.slot
                    ))
                })?;
                let val = asset.analysis(&Scope::Main, key)?;
                inputs.bind(b.slot, key.clone(), val);
            }
            ResolvedBinding::Base { scope, kind } => {
                let val = asset.base(scope, *kind)?;
                inputs.bind(b.slot, AnalysisKey::base(*kind), val);
            }
            ResolvedBinding::Unbound => {}
        }
    }
    Ok(inputs)
}

fn evict_after_step(
    step_idx: usize,
    liveness: &LivenessPlan,
    asset: &mut Asset,
    produced_keys: &BTreeMap<(usize, AnalysisKind), AnalysisKey>,
) -> Vec<String> {
    let mut evicted = Vec::new();
    let sched = &liveness.after_step[step_idx];

    for &(p_idx, kind) in &sched.produced {
        if let Some(key) = produced_keys.get(&(p_idx, kind)) {
            if asset.cache().get(&Scope::Main, key).is_some() {
                asset.cache().evict(&Scope::Main, key);
                let p_name = key.step.as_deref().unwrap_or(key.producer);
                evicted.push(format!("{kind:?}@{p_name}"));
            }
        }
    }

    for (scope, kind) in &sched.base {
        let key = AnalysisKey::base(*kind);
        if asset.cache().get(scope, &key).is_some() {
            asset.cache().evict(scope, &key);
            evicted.push(format_base_eviction(scope, *kind));
        }
    }

    // Also evict any base analysis computed dynamically inside a module (`cx.asset.base(..)`) that no future step binds.
    let keep_base = &liveness.live_base_after[step_idx];
    for (scope, key) in asset.cache().keys() {
        if key.producer == "base" && key.step.is_none() && !keep_base.contains(&(scope.clone(), key.kind)) {
            asset.cache().evict(&scope, &key);
            evicted.push(format_base_eviction(&scope, key.kind));
        }
    }

    for rname in &sched.refs {
        if asset.reference(rname).is_ok() {
            asset.drop_ref(rname);
            evicted.push(format!("ref:{}", rname.0));
        }
    }

    evicted
}

fn format_base_eviction(scope: &Scope, kind: AnalysisKind) -> String {
    match scope {
        Scope::Main => format!("{kind:?}@base"),
        Scope::Ref(r) => format!("{kind:?}@base:{}", r.0),
    }
}

/// Refuse any symlink component planted inside `out_dir` along `rel` (S7: prevents escaping `out_dir` through a
/// pre-existing symlinked subdirectory or file).
fn reject_symlinks_under(out_dir: &Path, rel: &str) -> Result<()> {
    let mut cur = out_dir.to_path_buf();
    for comp in Path::new(rel).components() {
        if let std::path::Component::Normal(seg) = comp {
            cur.push(seg);
            if fs::symlink_metadata(&cur).is_ok_and(|md| md.file_type().is_symlink()) {
                return Err(Error::Invalid(format!(
                    "cannot write '{}': refusing to follow symlink inside output directory",
                    cur.display()
                )));
            }
        }
    }
    Ok(())
}

fn reject_dir_dest(dest: &Path) -> Result<()> {
    if dest.is_dir() {
        return Err(Error::Invalid(format!("cannot write '{}': it is a directory", dest.display())));
    }
    crate::io::check_output_file("output file", dest)
}

fn execute_save(
    ps: &PlannedSave,
    plan: &PlannedRecipe,
    asset: &Asset,
    reg: &Registry,
    out_dir: &Path,
    produced_keys: &BTreeMap<(usize, AnalysisKind), AnalysisKey>,
    reports_by_step: &BTreeMap<usize, Report>,
) -> Result<()> {
    let dest = out_dir.join(&ps.path);
    reject_symlinks_under(out_dir, &ps.path)?;
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            crate::progress::create_dir_all_tracked(parent)
                .map_err(|e| Error::Invalid(format!("cannot create directory '{}': {e}", parent.display())))?;
        }
    }
    let input_path = asset
        .input
        .as_ref()
        .map(|i| i.path.to_string_lossy().into_owned())
        .unwrap_or_default();
    let input_hash = asset
        .input
        .as_ref()
        .map(|i| format!("{:016x}", i.file_hash.0))
        .unwrap_or_else(|| "0000000000000000".to_string());

    match &ps.target {
        SaveTarget::Surface => match asset.surface() {
            Surface::Tri(m) => {
                reject_dir_dest(&dest)?;
                let wr = reg.writer_for(&dest, &Writable::Tri(m), ps.writer.as_deref())?;
                crate::router::bind::check_writer_path_ext(wr, &ps.path)?;
                wr.write(&dest, &Writable::Tri(m))?;
            }
            Surface::Poly(pm) => {
                reject_dir_dest(&dest)?;
                let wr = reg
                    .writer_for(&dest, &Writable::Poly(pm), ps.writer.as_deref())
                    .map_err(|_| crate::router::bind::poly_writer_error(reg, &ps.path, "surface", ps.writer.as_deref()))?;
                crate::router::bind::check_writer_path_ext(wr, &ps.path)?;
                wr.write(&dest, &Writable::Poly(pm))?;
            }
        },
        SaveTarget::Report { step_idx } => {
            reject_dir_dest(&dest)?;
            let rep = reports_by_step.get(step_idx).ok_or_else(|| {
                Error::Recipe(format!("save '{}': report for step {step_idx} is unavailable", ps.path))
            })?;
            crate::io::atomic_write(&dest, |f| {
                let mut w = BufWriter::new(f);
                serde_json::to_writer_pretty(&mut w, rep).map_err(std::io::Error::other)?;
                w.write_all(b"\n")?;
                w.flush()
            })
            .map_err(|e| Error::Invalid(format!("cannot write '{}': {e}", dest.display())))?;
        }
        SaveTarget::Artefact { name } => {
            let art = asset
                .artefact(name)
                .ok_or_else(|| Error::Recipe(format!("save '{}': artefact '{name}' was not produced", ps.path)))?;
            let w_art = Writable::Artefact(art);
            if reg.writer_for(&dest, &w_art, ps.writer.as_deref()).is_ok() {
                let wr = reg.writer_for(&dest, &w_art, ps.writer.as_deref())?;
                crate::router::bind::check_writer_path_ext(wr, &ps.path)?;
                wr.write(&dest, &w_art)?;
            } else if let Some(surf) = &art.surface {
                reject_dir_dest(&dest)?;
                match surf {
                    Surface::Tri(m) => {
                        let wr = reg.writer_for(&dest, &Writable::Tri(m), ps.writer.as_deref())?;
                        crate::router::bind::check_writer_path_ext(wr, &ps.path)?;
                        wr.write(&dest, &Writable::Tri(m))?;
                    }
                    Surface::Poly(pm) => {
                        let wr = reg
                            .writer_for(&dest, &Writable::Poly(pm), ps.writer.as_deref())
                            .map_err(|_| {
                                crate::router::bind::poly_writer_error(
                                    reg,
                                    &ps.path,
                                    &format!("artefact:{name}"),
                                    ps.writer.as_deref(),
                                )
                            })?;
                        crate::router::bind::check_writer_path_ext(wr, &ps.path)?;
                        wr.write(&dest, &Writable::Poly(pm))?;
                    }
                }
            } else if let Some(j) = &art.json {
                if ps.writer.is_some() {
                    let wr = reg.writer_for(&dest, &w_art, ps.writer.as_deref())?;
                    crate::router::bind::check_writer_path_ext(wr, &ps.path)?;
                    wr.write(&dest, &w_art)?;
                } else {
                    reject_dir_dest(&dest)?;
                    crate::io::atomic_write(&dest, |f| {
                        let mut w = BufWriter::new(f);
                        if name == "field_features" || name == "field_singularities" {
                            serde_json::to_writer(&mut w, j).map_err(std::io::Error::other)?;
                        } else if name == "field_report" {
                            serde_json::to_writer_pretty(&mut w, j).map_err(std::io::Error::other)?;
                        } else {
                            serde_json::to_writer_pretty(&mut w, j).map_err(std::io::Error::other)?;
                            w.write_all(b"\n")?;
                        }
                        w.flush()
                    })
                    .map_err(|e| Error::Invalid(format!("cannot write '{}': {e}", dest.display())))?;
                }
            } else {
                let wr = reg.writer_for(&dest, &w_art, ps.writer.as_deref())?;
                crate::router::bind::check_writer_path_ext(wr, &ps.path)?;
                wr.write(&dest, &w_art)?;
            }
        }
        SaveTarget::Scores { producer_step } => {
            reject_dir_dest(&dest)?;
            let PlannedStep::Run(pr) = &plan.steps[*producer_step] else {
                return Err(Error::Recipe(format!("save '{}': invalid visibility producer", ps.path)));
            };
            let vp = pr.params.get::<VisParams>()?;
            let key = produced_keys.get(&(*producer_step, AnalysisKind::Visibility)).ok_or_else(|| {
                Error::Recipe(format!("save '{}': Visibility analysis from '{}' is not cached", ps.path, pr.id))
            })?;
            let Analysis::Visibility(vis) = asset.analysis(&Scope::Main, key)? else {
                return Err(Error::Recipe(format!("save '{}': cached analysis is not Visibility", ps.path)));
            };
            let weld = match plan.load.weld {
                Weld::Tol(t) | Weld::KeepFaces(t) => t,
                Weld::Raw | Weld::Exact => 0.0,
            };
            let doc = ScoresDoc {
                directions: vis.directions,
                face_order: "input",
                faces: asset.surface().n_faces(),
                format: "fymesher-visibility-scores/1",
                input: &input_path,
                input_fnv1a64: &input_hash,
                params: params_json(vp, &vis),
                score: F32AsValueNumbers(&vis.score),
                views_per_side_max: vis.views_per_side_max,
                weld,
            };
            crate::io::atomic_write(&dest, |f| {
                let mut w = BufWriter::new(f);
                serde_json::to_writer(&mut w, &doc).map_err(std::io::Error::other)?;
                w.flush()
            })
            .map_err(|e| Error::Invalid(format!("cannot write '{}': {e}", dest.display())))?;
        }
        SaveTarget::VisibilityGlb { producer_step } => {
            let PlannedStep::Run(pr) = &plan.steps[*producer_step] else {
                return Err(Error::Recipe(format!("save '{}': invalid visibility producer", ps.path)));
            };
            let key = produced_keys.get(&(*producer_step, AnalysisKind::Visibility)).ok_or_else(|| {
                Error::Recipe(format!("save '{}': Visibility analysis from '{}' is not cached", ps.path, pr.id))
            })?;
            let Analysis::Visibility(vis) = asset.analysis(&Scope::Main, key)? else {
                return Err(Error::Recipe(format!("save '{}': cached analysis is not Visibility", ps.path)));
            };
            let m = asset.tri()?;
            let w_vis = Writable::Visibility(m, &vis);
            if let Ok(wr) = reg.writer_for(&dest, &w_vis, ps.writer.as_deref()) {
                wr.write(&dest, &w_vis)?;
            } else if ps.writer.is_none()
                && dest.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("glb"))
            {
                save_visibility_glb(&dest, m, &vis)
                    .map_err(|e| Error::Invalid(format!("cannot write '{}': {e}", dest.display())))?;
            } else {
                let wr = reg.writer_for(&dest, &w_vis, ps.writer.as_deref())?;
                wr.write(&dest, &w_vis)?;
            }
        }
        SaveTarget::Features { producer_step } => {
            reject_dir_dest(&dest)?;
            let PlannedStep::Run(pr) = &plan.steps[*producer_step] else {
                return Err(Error::Recipe(format!("save '{}': invalid features producer", ps.path)));
            };
            let key = produced_keys.get(&(*producer_step, AnalysisKind::Features)).ok_or_else(|| {
                Error::Recipe(format!("save '{}': Features analysis from '{}' is not cached", ps.path, pr.id))
            })?;
            let Analysis::Features(fs_val) = asset.analysis(&Scope::Main, key)? else {
                return Err(Error::Recipe(format!("save '{}': cached analysis is not Features", ps.path)));
            };
            let mut edges: Vec<(u32, u32)> = fs_val.edges.iter().copied().collect();
            edges.sort_unstable();
            let mod_id = pr.module.info().id;
            let mode = mod_id.strip_prefix("features.").unwrap_or(mod_id);
            let doc = FeaturesDoc { edges: &edges, input: &input_path, mode };
            crate::io::atomic_write(&dest, |f| {
                let mut w = BufWriter::new(f);
                serde_json::to_writer(&mut w, &doc).map_err(std::io::Error::other)?;
                w.flush()
            })
            .map_err(|e| Error::Invalid(format!("cannot write '{}': {e}", dest.display())))?;
        }
        SaveTarget::FieldDirs { producer_step } => {
            reject_dir_dest(&dest)?;
            let PlannedStep::Run(pr) = &plan.steps[*producer_step] else {
                return Err(Error::Recipe(format!("save '{}': invalid field_dirs producer", ps.path)));
            };
            let key = produced_keys.get(&(*producer_step, AnalysisKind::CrossField)).ok_or_else(|| {
                Error::Recipe(format!("save '{}': CrossField analysis from '{}' is not cached", ps.path, pr.id))
            })?;
            let Analysis::CrossField(cf) = asset.analysis(&Scope::Main, key)? else {
                return Err(Error::Recipe(format!("save '{}': cached analysis is not CrossField", ps.path)));
            };
            crate::io::atomic_write(&dest, |f| {
                let mut w = BufWriter::new(f);
                for d in cf.directions() {
                    for x in d {
                        w.write_all(&(x as f32).to_le_bytes())?;
                    }
                }
                w.flush()
            })
            .map_err(|e| Error::Invalid(format!("cannot write '{}': {e}", dest.display())))?;
        }
    }
    Ok(())
}

/// Execute a statically planned linear recipe on an already-loaded [`Asset`].
pub fn execute(plan: &PlannedRecipe, asset: &mut Asset, reg: &Registry, opts: ExecOpts<'_>) -> Result<RunSummary> {
    execute_inner(plan, asset, reg, opts, None)
}

/// FYM-P5: what a pre-pass before step 0 leaves for the run: the ORIGINAL input's topology summary (the WATERTIGHT
/// RULE compares saved surfaces with it, not with the reduced mesh) and its JSON report for `run.json`.
struct PrepassDone {
    wt_in: crate::watertight::TopoSummary,
    json: serde_json::Value,
    ran: bool,
}

/// FYM-P5: a first stage on the loaded input before step 0: gets the input mesh, whether it is closed, and a hook to
/// run right before the clustering starts (so `fymesher run` installs its progress plan with `"prepass"` only when the
/// pre-pass actually runs); returns the reduced mesh (`None` = not run) and the JSON report put into `run.json`.
pub type PrepassFn<'a> = dyn Fn(&TriMesh, bool, &dyn Fn()) -> Result<(Option<TriMesh>, serde_json::Value)> + 'a;

fn p1_step_names(plan: &PlannedRecipe) -> Vec<String> {
    plan.steps
        .iter()
        .map(|s| match s {
            PlannedStep::Run(pr) => format!("step:{}", pr.id),
            PlannedStep::Save(ps) => format!("save:{}", ps.path),
        })
        .collect()
}

fn install_p1_plan(plan: &PlannedRecipe, p1_names: &[String], with_prepass: bool) {
    if crate::progress::enabled() {
        let mut stages: Vec<(&str, f64)> = vec![("load", 0.5)];
        if with_prepass {
            stages.push(("prepass", 1.0));
        }
        for (s, n) in plan.steps.iter().zip(p1_names) {
            stages.push((
                n.as_str(),
                match s {
                    PlannedStep::Run(pr) => crate::progress::module_weight(pr.module.info().id),
                    PlannedStep::Save(_) => 0.2,
                },
            ));
        }
        crate::progress::plan(&stages);
    }
}

fn execute_inner(
    plan: &PlannedRecipe,
    asset: &mut Asset,
    reg: &Registry,
    opts: ExecOpts<'_>,
    pre: Option<PrepassDone>,
) -> Result<RunSummary> {
    let t_start = Instant::now();
    let has_saves = plan.steps.iter().any(|s| matches!(s, PlannedStep::Save(_)));
    if (has_saves || opts.write_run_json) && opts.out_dir.is_none() {
        return Err(Error::Invalid("recipe writes output files, so an output directory (-o) is required".into()));
    }
    if let Some(dir) = opts.out_dir {
        if dir.exists() && !dir.is_dir() {
            return Err(Error::Invalid(format!("output '{}' exists and is not a directory", dir.display())));
        }
    }

    let liveness = LivenessPlan::compute(plan, opts.candidate.is_some());
    let faces_in = asset.surface().n_faces();
    // FYM-WT1: the input's topology summary, taken before step 0 (only when files are written)
    let (wt_pre, pre_json, pre_ran) = match pre {
        Some(p) => (Some(p.wt_in), Some(p.json), p.ran),
        None => (None, None, false),
    };
    let wt_in = opts.out_dir.map(|_| match wt_pre {
        Some(w) => w,
        None => crate::watertight::topo_summary(&surface_tri(asset.surface())),
    });
    let mut wt = crate::watertight::WatertightCheck::default();
    if liveness.pin_source_at_load {
        asset.pin_ref(RefName("source".to_string()));
    }

    let mut produced_keys: BTreeMap<(usize, AnalysisKind), AnalysisKey> = BTreeMap::new();
    let mut reports_by_step: BTreeMap<usize, Report> = BTreeMap::new();
    let mut saved: Vec<String> = Vec::new();
    let mut explain_lines: Vec<String> = Vec::new();
    if opts.explain && liveness.pin_source_at_load {
        explain_lines.push("load: pinned ref 'source'".to_string());
    }

    // FYM-P1: one progress stage per step (`step:<id>` / `save:<path>`), weighted by module family
    let p1_names = p1_step_names(plan);
    if !pre_ran {
        install_p1_plan(plan, &p1_names, false);
    }
    for (idx, step) in plan.steps.iter().enumerate() {
        let t_step = Instant::now();
        crate::progress::stage(&p1_names[idx]);
        match step {
            PlannedStep::Run(pr) => {
                let info = pr.module.info();
                crate::progress::detail("module", serde_json::json!(info.id));
                crate::progress::detail("step", serde_json::json!(format!("{} of {}", idx + 1, plan.steps.len())));
                let inputs = build_inputs(pr, asset, &produced_keys)?;
                let report = if info.kind == ModuleKind::Metric {
                    let t0 = Instant::now();
                    let wrap = |e: Error| Error::Module {
                        module: info.id.to_string(),
                        step: Some(pr.id.clone()),
                        region: None,
                        source: Box::new(e),
                    };
                    let mut rep = if let Some(cand) = opts.candidate {
                        pr.module.evaluate(asset, cand, opts.design, &pr.params).map_err(wrap)?
                    } else if liveness.pin_source_at_load
                        && asset.reference(&RefName("source".to_string())).is_ok()
                    {
                        let src_surf = asset.reference(&RefName("source".to_string()))?.clone();
                        let mut ref_asset = Asset::from_mesh(TriMesh::default(), asset.provenance);
                        ref_asset.replace_surface(src_surf);
                        pr.module.evaluate(&ref_asset, asset, opts.design, &pr.params).map_err(wrap)?
                    } else {
                        pr.module.evaluate(asset, asset, opts.design, &pr.params).map_err(wrap)?
                    };
                    rep.module = info.id.to_string();
                    rep.version = info.version;
                    rep.seconds = t0.elapsed().as_secs_f64();
                    rep
                } else {
                    let deadline = info
                        .timeout_s
                        .map(|s| Instant::now() + Duration::from_secs(u64::from(s)));
                    let validity_before = asset.validity();
                    match run_step(pr.module, asset, reg, &inputs, &pr.id, &pr.params, deadline) {
                        Ok(out) => {
                            for key in out.provided {
                                produced_keys.insert((idx, key.kind), key);
                            }
                            out.report
                        }
                        Err(err) => {
                            let partly_changed = asset.validity() != validity_before;
                            let decision = if partly_changed {
                                "failed: asset is partly changed; run aborted".to_string()
                            } else {
                                "failed; run aborted".to_string()
                            };
                            asset.trace.push(StepRecord {
                                step: pr.id.clone(),
                                module: Some(info.id.to_string()),
                                decision,
                                report: None,
                                evicted: Vec::new(),
                                cache_heap_bytes: asset.cache().heap_bytes(),
                                seconds: t_step.elapsed().as_secs_f64(),
                            });
                            if partly_changed {
                                return Err(match err {
                                    Error::Module { module, step, region, source } => Error::Module {
                                        module,
                                        step,
                                        region,
                                        source: Box::new(Error::Invalid(format!(
                                            "{source} (asset is partly changed; run aborted)"
                                        ))),
                                    },
                                    other => Error::Invalid(format!(
                                        "{other} (asset is partly changed; run aborted)"
                                    )),
                                });
                            }
                            return Err(err);
                        }
                    }
                };

                if let Some(pin_name) = &pr.pin {
                    asset.pin_ref(RefName(pin_name.clone()));
                }
                let evicted = evict_after_step(idx, &liveness, asset, &produced_keys);
                let cache_heap_bytes = asset.cache().heap_bytes();
                if opts.explain {
                    let binds: Vec<String> = pr
                        .bindings
                        .iter()
                        .map(|b| match &b.source {
                            ResolvedBinding::Step { producer_id, .. } => format!("{}<-{}", b.slot, producer_id),
                            ResolvedBinding::Base { kind, .. } => format!("{}<-base:{kind:?}", b.slot),
                            ResolvedBinding::Unbound => format!("{}<-none", b.slot),
                        })
                        .collect();
                    explain_lines.push(format!(
                        "step {} ({}): run; inputs=[{}]; faces {}->{}; evicted=[{}]; cache_bytes={}",
                        pr.id,
                        info.id,
                        binds.join(", "),
                        report.faces_in,
                        report.faces_out,
                        evicted.join(", "),
                        cache_heap_bytes
                    ));
                }
                reports_by_step.insert(idx, report.clone());
                asset.trace.push(StepRecord {
                    step: pr.id.clone(),
                    module: Some(info.id.to_string()),
                    decision: "run".to_string(),
                    report: Some(report),
                    evicted,
                    cache_heap_bytes,
                    seconds: t_step.elapsed().as_secs_f64(),
                });
            }
            PlannedStep::Save(ps) => {
                let out_dir = opts
                    .out_dir
                    .ok_or_else(|| Error::Invalid("save step requires an output directory (-o)".into()))?;
                crate::progress::create_dir_all_tracked(out_dir)
                    .map_err(|e| Error::Invalid(format!("cannot create directory '{}': {e}", out_dir.display())))?;
                execute_save(ps, plan, asset, reg, out_dir, &produced_keys, &reports_by_step).map_err(|e| match e {
                    Error::Io(io) => Error::Invalid(format!("cannot write '{}': {io}", out_dir.join(&ps.path).display())),
                    other => other,
                })?;
                saved.push(ps.path.clone());
                match (&wt_in, &ps.target) {
                    (Some(wi), SaveTarget::Surface) => {
                        wt.merge(&crate::watertight::watertight_check(wi, &surface_tri(asset.surface()), false));
                    }
                    (Some(wi), SaveTarget::Artefact { name })
                        if name == "quadriflow_dir" || ps.writer.as_deref() == Some("quad.quadriflow_dir") =>
                    {
                        if let Some(surf) = asset.artefact(name).and_then(|a| a.surface.as_ref()) {
                            wt.merge(&crate::watertight::watertight_check(wi, &surface_tri(surf), false));
                        }
                    }
                    (Some(wi), SaveTarget::Artefact { name })
                        if name == "quad_lod_dir" || ps.writer.as_deref() == Some("quad.lod_dir") =>
                    {
                        if let Some(art) = asset.artefact(name) {
                            let bundle_lods = art
                                .json
                                .as_ref()
                                .and_then(|j| j.get("bundle_id"))
                                .and_then(|v| v.as_u64())
                                .and_then(crate::modules::quad::upgrade_weak_bundle)
                                .map(|(lods, _, _)| lods);
                            if let Some(lods) = bundle_lods {
                                for lod in &lods {
                                    wt.merge(&crate::watertight::watertight_check(wi, &lod.triangulate(), false));
                                }
                            } else if let Some(surf) = art.surface.as_ref() {
                                wt.merge(&crate::watertight::watertight_check(wi, &surface_tri(surf), false));
                            }
                        }
                    }
                    _ => {}
                }
                let evicted = evict_after_step(idx, &liveness, asset, &produced_keys);
                let cache_heap_bytes = asset.cache().heap_bytes();
                if opts.explain {
                    explain_lines.push(format!(
                        "step {}: save '{}'; evicted=[{}]; cache_bytes={}",
                        ps.label,
                        ps.path,
                        evicted.join(", "),
                        cache_heap_bytes
                    ));
                }
                asset.trace.push(StepRecord {
                    step: ps.label.clone(),
                    module: None,
                    decision: format!("save: {}", ps.path),
                    report: None,
                    evicted,
                    cache_heap_bytes,
                    seconds: t_step.elapsed().as_secs_f64(),
                });
            }
        }
    }

    let watertight_check = wt_in.map(|wi| {
        if wt.meshes_checked == 0 {
            wt = crate::watertight::watertight_check(&wi, &surface_tri(asset.surface()), false);
        }
        wt.open_by_design = reports_by_step.values().any(step_open_by_design);
        wt
    });
    let summary = RunSummary {
        recipe: plan.id.clone(),
        build_id: crate::asset::BUILD_ID,
        input: asset.input.as_ref().map(|i| i.path.to_string_lossy().into_owned()),
        input_fnv1a64: asset.input.as_ref().map(|i| format!("{:016x}", i.file_hash.0)),
        provenance: asset.provenance,
        faces_in,
        faces_out: asset.surface().n_faces(),
        surface_fnv1a64: format!("{:016x}", asset.surface_hash().0),
        saved,
        seconds: t_start.elapsed().as_secs_f64(),
        peak_rss_mb: read_peak_rss_mb(),
        steps: asset.trace.clone(),
        notes: super::notes::collect(&asset.trace, watertight_check.as_ref()),
        explain: opts.explain.then_some(explain_lines),
        watertight_check,
        prepass: pre_json,
    };

    if opts.write_run_json {
        if let Some(out_dir) = opts.out_dir {
            crate::progress::create_dir_all_tracked(out_dir)
                .map_err(|e| Error::Invalid(format!("cannot create directory '{}': {e}", out_dir.display())))?;
            reject_symlinks_under(out_dir, "run.json")?;
            let run_path = out_dir.join("run.json");
            reject_dir_dest(&run_path)?;
            crate::io::atomic_write(&run_path, |f| {
                let mut w = BufWriter::new(f);
                serde_json::to_writer_pretty(&mut w, &summary).map_err(std::io::Error::other)?;
                w.write_all(b"\n")?;
                w.flush()
            })
            .map_err(|e| Error::Invalid(format!("cannot write '{}': {e}", run_path.display())))?;
        }
    }

    Ok(summary)
}

fn plan_uses_poly_candidate(plan: &PlannedRecipe) -> bool {
    let mut saw_metric = false;
    for st in &plan.steps {
        if let PlannedStep::Run(pr) = st {
            if pr.module.info().kind == ModuleKind::Metric {
                saw_metric = true;
                if pr.module.info().id != "metric.guide_check" {
                    return false;
                }
            }
        }
    }
    saw_metric
}

/// True when `plan` loads with `Weld::Exact` and runs a decimation step whose `controls` need input-file vertex ids
/// (anything except `"ids": "step"`). Carrying the map from the single load avoids re-reading the input file inside the
/// step (FYM-T38v Decision d) while leaving non-controls runs at zero extra cost.
fn plan_needs_file_vertex_map(plan: &PlannedRecipe) -> bool {
    if plan.load.weld != Weld::Exact {
        return false;
    }
    plan.steps.iter().any(|st| match st {
        PlannedStep::Run(pr) => {
            matches!(pr.module.info().id, "decimate.qem" | "decimate.qem_vis" | "decimate.qem_multipart")
                && pr.params.canonical.get("controls").is_some_and(|c| {
                    c.is_object() && c.get("ids").and_then(|v| v.as_str()) != Some("step")
                })
        }
        PlannedStep::Save(_) => false,
    })
}

/// Convenience entry point for `fymesher run`: statically validate `recipe` BEFORE touching disk, load `input_path`
/// (and optional `candidate_path`), execute into `out_dir`, and write `<out_dir>/run.json`.
pub fn run_recipe_on_files(
    recipe: &Recipe,
    input_path: &Path,
    candidate_path: Option<&Path>,
    out_dir: &Path,
    reg: &Registry,
    explain: bool,
) -> Result<RunSummary> {
    run_recipe_on_files_prepass(recipe, input_path, candidate_path, out_dir, reg, explain, None)
}

/// [`run_recipe_on_files`] with an optional pre-pass ([`PrepassFn`]) on the loaded input before step 0 (FYM-P5).
/// Refused for recipes that bind input-file vertex ids (their ids would not survive the reduction).
pub fn run_recipe_on_files_prepass(
    recipe: &Recipe,
    input_path: &Path,
    candidate_path: Option<&Path>,
    out_dir: &Path,
    reg: &Registry,
    explain: bool,
    prepass: Option<&PrepassFn<'_>>,
) -> Result<RunSummary> {
    // 1. Validate recipe, bindings, params, bounds, and views BEFORE any mesh load (N1, N3).
    let plan = plan_recipe(recipe, reg)?;
    if out_dir.exists() && !out_dir.is_dir() {
        return Err(Error::Invalid(format!("output '{}' exists and is not a directory", out_dir.display())));
    }

    // 2. Load primary asset once (N3: never load twice; refuse FIFOs / device nodes before opening).
    crate::io::check_regular_file("input file", input_path)?;
    let mut asset = if plan_needs_file_vertex_map(&plan) {
        Asset::load_with_file_vertex_map(input_path, &plan.load, reg)?
    } else {
        Asset::load(input_path, &plan.load, reg)?
    };

    // 3. Load optional candidate asset (as `Surface::Poly` for `metric.guide_check` so quad OBJ loops stay intact,
    //    otherwise through `Asset::load` with the recipe's weld semantics).
    if let Some(cp) = candidate_path {
        crate::io::check_regular_file("candidate file", cp)?;
    }
    let cand_asset = match candidate_path {
        Some(cp) if plan_uses_poly_candidate(&plan) => {
            let pm = crate::drivers::load::load_poly(cp, reg)?;
            let mut ca = Asset::from_mesh(TriMesh::default(), plan.load.provenance);
            ca.replace_surface(Surface::Poly(Arc::new(pm)));
            Some(ca)
        }
        Some(cp) => Some(Asset::load(cp, &plan.load, reg)?),
        None => None,
    };

    let pre = match prepass {
        None => None,
        Some(f) => {
            if plan_needs_file_vertex_map(&plan) {
                return Err(Error::Invalid(
                    "--prepass: this recipe binds input-file vertex ids (weights / controls), which the pre-pass does not keep; run it without --prepass".into(),
                ));
            }
            let p1_names = p1_step_names(&plan);
            let before_run = || install_p1_plan(&plan, &p1_names, true);
            let tri = surface_tri(asset.surface());
            let wt_in = crate::watertight::topo_summary(&tri);
            let (reduced, json) = f(&tri, wt_in.watertight, &before_run)?;
            drop(tri);
            let ran = reduced.is_some();
            if let Some(d) = reduced {
                asset.replace_surface(Surface::Tri(Arc::new(d)));
            }
            Some(PrepassDone { wt_in, json, ran })
        }
    };
    execute_inner(
        &plan,
        &mut asset,
        reg,
        ExecOpts {
            out_dir: Some(out_dir),
            write_run_json: true,
            candidate: cand_asset.as_ref(),
            design: None,
            explain,
        },
        pre,
    )
}
