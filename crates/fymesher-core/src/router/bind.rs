//! Static recipe validation and input slot binding resolution (ROUTER_v02 1.3 M3 rules 1-5, FYM-L1b-3).
//!
//! Everything here runs BEFORE `Asset::load` reads any mesh file: registry validation, recipe version / budget / load
//! bounds, step-id uniqueness, `$budget.tris` substitution, per-module `parse_params` (including N1 parameter bounds
//! and N3 visibility view checks), M3 bindings (rules 1-5: explicit, default latest, base, missing required, stale
//! across a surface-replacing transform), and relative `Save` path / writer checks.

#![warn(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Component, Path};

use serde_json::{json, Value};

use crate::asset::{AnalysisKind, LoadOpts, RefName, Scope, Weld};
use crate::bounds::{MAX_FACES, MAX_LIST, MAX_LODS};
use crate::mesh::TriMesh;
use crate::module::{Module, ModuleKind, Params, SlotScope};
use crate::quad::poly::PolyMesh;
use crate::registry::{Registry, Writable, Writer};
use crate::router::recipe::{reject_control_id, Budget, Recipe, Step, RECIPE_VERSION};
use crate::{Error, Result};

/// Fully validated, bound linear execution plan produced from a [`Recipe`] before loading any mesh.
pub struct PlannedRecipe {
    /// Recipe identifier.
    pub id: String,
    /// One-line recipe summary.
    pub doc: String,
    /// Validated input load options.
    pub load: LoadOpts,
    /// Validated optional budget.
    pub budget: Option<Budget>,
    /// Ordered execution steps with statically resolved bindings.
    pub steps: Vec<PlannedStep>,
}

/// One statically validated step in a [`PlannedRecipe`].
pub enum PlannedStep {
    /// Run a whole-asset module (`run_step`) or metric (`evaluate`).
    Run(PlannedRun),
    /// Write an output file inside the run's output directory.
    Save(PlannedSave),
}

/// Validated `Step::Run` entry.
pub struct PlannedRun {
    /// Step identifier.
    pub id: String,
    /// Registered module implementation.
    pub module: &'static dyn Module,
    /// Parsed, range-checked module parameters.
    pub params: Params,
    /// Resolved input bindings in `Module::inputs` slot order.
    pub bindings: Vec<SlotBinding>,
    /// Analysis kinds declared by `Module::provides`.
    pub provides: Vec<AnalysisKind>,
    /// True when the module replaces or mutates the main surface (`Transform` / `Regulariser`).
    pub mutates_surface: bool,
    /// Optional reference-surface name pinned after this step runs.
    pub pin: Option<String>,
}

/// One resolved `InputSlot` binding on a [`PlannedRun`].
#[derive(Clone, Debug)]
pub struct SlotBinding {
    /// Module input slot name.
    pub slot: &'static str,
    /// Expected analysis kind.
    pub kind: AnalysisKind,
    /// Surface scope (`Scope::Main` or `Scope::Ref(..)`).
    pub scope: Scope,
    /// Whether the module requires this slot.
    pub required: bool,
    /// Statically resolved producer or base source.
    pub source: ResolvedBinding,
}

/// How an [`InputSlot`](crate::module::InputSlot) is satisfied at run time (M3 rules 1-5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedBinding {
    /// Bound to an earlier `Step::Run` that provides `kind` on the current surface.
    Step {
        /// Index in [`PlannedRecipe::steps`].
        producer_step: usize,
        /// Producer step identifier.
        producer_id: String,
        /// Provided analysis kind.
        kind: AnalysisKind,
    },
    /// Lazy base analysis (`AnalysisKind::is_base()`) on `scope` (rule 3).
    Base {
        /// Surface scope (`Main` or `Ref`).
        scope: Scope,
        /// Base analysis kind.
        kind: AnalysisKind,
    },
    /// Optional slot with no current-surface producer.
    Unbound,
}

/// Validated `Step::Save` entry.
#[derive(Clone, Debug)]
pub struct PlannedSave {
    /// Trace step name (`id` when provided, else `save_<index>`).
    pub label: String,
    /// Normalized relative path inside the output directory.
    pub path: String,
    /// What data to write.
    pub target: SaveTarget,
    /// Optional explicit writer id.
    pub writer: Option<String>,
}

/// What a [`PlannedSave`] writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaveTarget {
    /// Current main surface (`Tri` or `Poly`) through `Registry::writer_for`.
    Surface,
    /// Pretty-printed `Report` JSON of an earlier `Run` step.
    Report {
        /// Index of the `PlannedStep::Run` in `PlannedRecipe::steps`.
        step_idx: usize,
    },
    /// Named `Artefact` stored on `Asset`.
    Artefact {
        /// Artefact name (`artefact:<name>`).
        name: String,
    },
    /// Streaming `fymesher-visibility-scores/1` JSON from an earlier `Visibility` producer.
    Scores {
        /// Index of the `Visibility`-producing `PlannedStep::Run`.
        producer_step: usize,
    },
    /// Coloured `_VISIBILITY` `.glb` from the current `Tri` surface + an earlier `Visibility` producer.
    VisibilityGlb {
        /// Index of the `Visibility`-producing `PlannedStep::Run`.
        producer_step: usize,
    },
    /// Streaming `{"edges": ..., "input": ..., "mode": ...}` JSON from an earlier `Features` producer.
    Features {
        /// Index of the `Features`-producing `PlannedStep::Run`.
        producer_step: usize,
    },
    /// Streaming per-face `(x, y, z)` LE `f32` cross direction bytes (`field_dirs.f32`) from an earlier `CrossField`
    /// producer.
    FieldDirs {
        /// Index of the `CrossField`-producing `PlannedStep::Run`.
        producer_step: usize,
    },
}

impl PlannedRecipe {
    /// External input file paths referenced inside module parameters (`guides` file paths, `quad.route_a` `work_mesh`).
    pub fn extra_input_paths(&self) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        for st in &self.steps {
            let PlannedStep::Run(pr) = st else { continue };
            if let Some(p) = pr
                .params
                .get::<crate::modules::remesh::RemeshTriParams>()
                .ok()
                .and_then(|rp| rp.guides.as_ref())
                .and_then(|g| g.source_path.as_ref())
            {
                out.push(p.clone());
            }
            if let Some(p) = pr
                .params
                .get::<crate::modules::field::FieldCrossParams>()
                .ok()
                .and_then(|fp| fp.guides.as_ref())
                .and_then(|g| g.source_path.as_ref())
            {
                out.push(p.clone());
            }
            if let Ok(qp) = pr.params.get::<crate::modules::quad::QuadRouteAParams>() {
                if let Some(p) = qp.guides.as_ref().and_then(|g| g.source_path.as_ref()) {
                    out.push(p.clone());
                }
                if let Some(wm) = &qp.work_mesh {
                    out.push(std::path::PathBuf::from(wm));
                }
            }
            if let Ok(bp) = pr.params.get::<crate::modules::bake::BakeModuleParams>() {
                if let Some(hp) = &bp.high {
                    out.push(std::path::PathBuf::from(hp));
                }
            }
        }
        out
    }

    /// Files inside `out_dir.join(&ps.path)` that a `quad.lod_dir` or `quad.quadriflow_dir` save step will write (for
    /// pre-flight overwrite guards).
    pub fn quad_lod_dir_writes(&self, ps: &PlannedSave, out_dir: &Path) -> Vec<std::path::PathBuf> {
        let mut writes = Vec::new();
        let dest = out_dir.join(&ps.path);
        if ps.writer.as_deref() == Some("quad.quadriflow_dir") {
            writes.push(dest.join("quadriflow_report.json"));
            writes.push(dest.join("lod0_v01.glb"));
            writes.push(dest.join("lod0_quads_v01.obj"));
            return writes;
        }
        if ps.writer.as_deref() != Some("quad.lod_dir") {
            return writes;
        }
        writes.push(dest.join("quad_report.json"));
        let quad_params = self.steps.iter().rev().find_map(|st| match st {
            PlannedStep::Run(pr) => pr.params.get::<crate::modules::quad::QuadRouteAParams>().ok(),
            PlannedStep::Save(_) => None,
        });
        if let Some(qp) = quad_params {
            if qp.work_mesh.is_none() && !qp.use_work_ref {
                writes.push(dest.join("work_v01.glb"));
            }
            let has_guides = qp.guides.is_some() || qp.use_guides_slot;
            for k in 0..qp.budgets.len() {
                writes.push(dest.join(format!("lod{k}_v01.glb")));
                writes.push(dest.join(format!("lod{k}_quads_v01.obj")));
                if has_guides {
                    writes.push(dest.join(format!("lod{k}_guides_check_v01.json")));
                    writes.push(dest.join(format!("lod{k}_seams_v01.json")));
                }
            }
        }
        writes
    }
}

fn validate_budget(b: &Budget) -> Result<()> {
    if !(b.tolerance.is_finite() && b.tolerance > 0.0) {
        return Err(Error::Invalid(format!("recipe budget.tolerance must be finite and > 0, got {}", b.tolerance)));
    }
    if let Some(t) = b.tris {
        if t < 1 {
            return Err(Error::Invalid("recipe budget.tris must be >= 1, got 0".into()));
        }
        if t > MAX_FACES {
            return Err(Error::Invalid(format!("recipe budget.tris {t} is above the maximum {MAX_FACES}")));
        }
    }
    if let Some(lods) = &b.lods {
        if lods.is_empty() {
            return Err(Error::Invalid("recipe budget.lods must not be empty".into()));
        }
        if lods.len() > MAX_LODS {
            return Err(Error::Invalid(format!("recipe budget.lods has {} entries, at most {MAX_LODS}", lods.len())));
        }
        for &t in lods {
            if !(1..=MAX_FACES).contains(&t) {
                return Err(Error::Invalid(format!("recipe budget.lods entry {t} must be in 1..={MAX_FACES}")));
            }
        }
    }
    if let Some(sc) = &b.screen {
        if sc.height_px == 0
            || !(sc.fov_deg.is_finite() && sc.fov_deg > 0.0 && sc.fov_deg < 180.0)
            || !(sc.distance.is_finite() && sc.distance > 0.0)
            || !(sc.max_error_px.is_finite() && sc.max_error_px > 0.0)
        {
            return Err(Error::Invalid("recipe budget.screen requires positive finite viewport parameters".into()));
        }
    }
    Ok(())
}

fn validate_load(load: &LoadOpts) -> Result<()> {
    match load.weld {
        Weld::Raw | Weld::Exact => Ok(()),
        Weld::Tol(t) => {
            if !t.is_finite() {
                return Err(Error::Invalid(format!("recipe load.weld.tol {t}: must be a finite number")));
            }
            Ok(())
        }
        Weld::KeepFaces(t) => {
            if !(t.is_finite() && t >= 0.0) {
                return Err(Error::Invalid(format!("recipe load.weld.tol {t}: must be finite and >= 0")));
            }
            Ok(())
        }
    }
}

/// `"$budget.tris"` references in `v` replaced by the recipe's `budget.tris` (FYM-A12 / FYM-IO1: also used by `run --attributes`).
pub fn substitute_budget(step_id: &str, recipe_id: &str, v: &Value, budget: Option<&Budget>) -> Result<Value> {
    match v {
        Value::String(s) if s == "$budget.tris" => {
            let tris = budget.and_then(|b| b.tris).ok_or_else(|| {
                Error::Recipe(format!(
                    "step {step_id}: parameter references '$budget.tris', but recipe '{recipe_id}' has no budget.tris"
                ))
            })?;
            Ok(json!(tris))
        }
        Value::String(s) if s.starts_with("$budget.") => {
            Err(Error::Recipe(format!("step {step_id}: unknown budget reference '{s}'")))
        }
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(substitute_budget(step_id, recipe_id, item, budget)?);
            }
            Ok(Value::Array(out))
        }
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, val) in map {
                out.insert(k.clone(), substitute_budget(step_id, recipe_id, val, budget)?);
            }
            Ok(Value::Object(out))
        }
        other => Ok(other.clone()),
    }
}

fn validate_ref_name(step_id: &str, name: &str) -> Result<()> {
    if name == "source" {
        return Err(Error::Recipe(format!("step {step_id}: ref name 'source' is reserved for the loaded surface")));
    }
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
        return Err(Error::Recipe(format!(
            "step {step_id}: invalid ref name '{name}' (expected non-empty [a-z_]+)"
        )));
    }
    Ok(())
}

fn validate_save_rel_path(raw: &str) -> Result<()> {
    if raw.is_empty() || raw.contains('\0') {
        return Err(Error::Invalid("save path must not be empty".into()));
    }
    let p = Path::new(raw);
    if p.is_absolute() {
        return Err(Error::Invalid(format!(
            "save path '{raw}' must be a relative path inside the output directory"
        )));
    }
    let mut normal_count = 0usize;
    for comp in p.components() {
        match comp {
            Component::Normal(_) => normal_count += 1,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Error::Invalid(format!(
                    "save path '{raw}' must stay inside the output directory (no '..' or root prefix)"
                )));
            }
        }
    }
    if normal_count == 0 {
        return Err(Error::Invalid(format!("save path '{raw}' must name a file inside the output directory")));
    }
    Ok(())
}

fn first_intervening_transform(steps: &[PlannedStep], after: usize, before: usize) -> Option<&str> {
    for st in &steps[(after + 1)..before] {
        if let PlannedStep::Run(r) = st {
            if r.mutates_surface {
                return Some(r.id.as_str());
            }
        }
    }
    None
}

fn resolve_save_producer(
    save_path: &str,
    what_label: &str,
    explicit_step: Option<&str>,
    want_kind: AnalysisKind,
    planned: &[PlannedStep],
    all_step_positions: &BTreeMap<String, usize>,
) -> Result<usize> {
    let cur_idx = planned.len();
    if let Some(target_id) = explicit_step {
        let Some(&p_idx) = all_step_positions.get(target_id) else {
            return Err(Error::Recipe(format!(
                "save '{save_path}' ({what_label}): unknown step '{target_id}'"
            )));
        };
        if p_idx >= cur_idx {
            return Err(Error::Recipe(format!(
                "save '{save_path}' ({what_label}): step '{target_id}' has not run yet"
            )));
        }
        let PlannedStep::Run(pr) = &planned[p_idx] else {
            return Err(Error::Recipe(format!(
                "save '{save_path}' ({what_label}): '{target_id}' is not a 'run' step"
            )));
        };
        if !pr.provides.contains(&want_kind) {
            return Err(Error::Recipe(format!(
                "save '{save_path}' ({what_label}): step '{target_id}' ({}) does not provide {want_kind:?}",
                pr.module.info().id
            )));
        }
        if let Some(t_id) = first_intervening_transform(planned, p_idx, cur_idx) {
            return Err(Error::Recipe(format!(
                "save '{save_path}' ({what_label}) from step '{target_id}' is stale: step '{t_id}' replaced the surface"
            )));
        }
        return Ok(p_idx);
    }
    let mut latest_any: Option<(usize, &str)> = None;
    for (idx, st) in planned.iter().enumerate() {
        if let PlannedStep::Run(pr) = st {
            if pr.provides.contains(&want_kind) {
                latest_any = Some((idx, pr.id.as_str()));
            }
        }
    }
    let Some((p_idx, p_id)) = latest_any else {
        return Err(Error::Recipe(format!(
            "save '{save_path}' ({what_label}): no earlier step provides {want_kind:?}"
        )));
    };
    if let Some(t_id) = first_intervening_transform(planned, p_idx, cur_idx) {
        return Err(Error::Recipe(format!(
            "save '{save_path}' ({what_label}) from step '{p_id}' is stale: step '{t_id}' replaced the surface"
        )));
    }
    Ok(p_idx)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KnownSurface {
    Tri,
    Poly,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArtefactKind {
    Tri,
    Poly,
    Json,
    QuadLodDir,
    BakeDir,
}

#[derive(Clone, Debug)]
struct PlannedArtefact {
    producer_step: usize,
    producer_id: String,
    kind: ArtefactKind,
    indexes_surface: bool,
}

/// Ids of the modules `Registry::builtin()` registers. Derived, never hand-listed (T34 L-1: a hand-kept list lacked
/// `topo.drop_hidden` and `voxel.remesh`, which silently switched plan-time artefact checks off after them).
fn is_builtin_module_id(id: &str) -> bool {
    static IDS: std::sync::OnceLock<BTreeSet<&'static str>> = std::sync::OnceLock::new();
    IDS.get_or_init(|| Registry::builtin().iter().map(|m| m.info().id).collect()).contains(id)
}

fn is_known_builtin_artefact_name(name: &str) -> bool {
    matches!(
        name,
        "field_features" | "field_singularities" | "field_report" | "field_work" | "work" | "quad_lod_dir" | "bake_dir"
    ) || name
        .strip_prefix("lod")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

fn format_writer_list(writers: &[&'static dyn Writer]) -> String {
    let items: Vec<String> = writers
        .iter()
        .map(|w| {
            let exts = w.extensions();
            if exts.is_empty() {
                w.id().to_string()
            } else {
                let es: Vec<String> = exts
                    .iter()
                    .map(|e| format!(".{}", e.trim_start_matches('.').to_ascii_lowercase()))
                    .collect();
                format!("{} ({})", w.id(), es.join(", "))
            }
        })
        .collect();
    match items.len() {
        0 => String::new(),
        1 => items[0].clone(),
        n => format!("{} or {}", items[..n - 1].join(", "), items[n - 1]),
    }
}

pub(crate) fn check_writer_path_ext(wr: &dyn Writer, path: &str) -> Result<()> {
    let exts = wr.extensions();
    if exts.is_empty() {
        if wr.id() == "quad.lod_dir" {
            crate::modules::quad::check_quad_lod_dir_ext(Path::new(path))?;
        } else if wr.id() == "bake.dir" {
            crate::modules::bake::check_bake_dir_ext(Path::new(path))?;
        }
        return Ok(());
    }
    let got = Path::new(path)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let norm = |s: &str| s.trim_start_matches('.').to_ascii_lowercase();
    if !got.is_empty() && exts.iter().any(|e| norm(e) == got) {
        return Ok(());
    }
    let clean: Vec<String> = exts.iter().map(|e| format!(".{}", norm(e))).collect();
    let req = match clean.len() {
        1 => format!("a {} path", clean[0]),
        n => format!("a {} or {} path", clean[..n - 1].join(", "), clean[n - 1]),
    };
    Err(Error::Invalid(format!("writer {} requires {req}, got '{path}'", wr.id())))
}

pub(crate) fn poly_writer_error(reg: &Registry, path: &str, what_desc: &str, writer: Option<&str>) -> Error {
    if let Some(w_id) = writer {
        if !reg.writers().any(|w| w.id() == w_id) {
            return Error::Invalid(format!("unknown writer {w_id} for '{path}'"));
        }
    }
    let sample = Writable::Poly(&PolyMesh::default());
    let poly_ws: Vec<_> = reg.writers().filter(|w| w.accepts(&sample)).collect();
    if !poly_ws.is_empty() {
        return Error::Recipe(format!(
            "save '{path}' ({what_desc}): incompatible writer for polygon mesh (compatible writers: {})",
            format_writer_list(&poly_ws)
        ));
    }
    let tri_sample = Writable::Tri(&TriMesh::default());
    let tri_ws: Vec<_> = reg.writers().filter(|w| w.accepts(&tri_sample)).collect();
    let tri_note = if tri_ws.is_empty() {
        String::new()
    } else {
        format!("triangle writers: {}; ", format_writer_list(&tri_ws))
    };
    Error::Recipe(format!(
        "save '{path}' ({what_desc}): no single-file polygon writer handles '{path}' ({tri_note}save polygon LODs with what: 'artefact:quad_lod_dir' and writer: 'quad.lod_dir')"
    ))
}

fn validate_tri_save(reg: &Registry, path: &str, what_desc: &str, writer: Option<&str>) -> Result<()> {
    let sample = Writable::Tri(&TriMesh::default());
    match reg.writer_for(Path::new(path), &sample, writer) {
        Ok(wr) => check_writer_path_ext(wr, path),
        Err(_) if writer.is_some_and(|id| reg.writers().any(|w| w.id() == id)) => {
            let w_id = writer.unwrap_or_default();
            let tri_ws: Vec<_> = reg.writers().filter(|w| w.accepts(&sample)).collect();
            let hint = if tri_ws.is_empty() {
                "use a triangle writer".to_string()
            } else {
                format!("use {}", format_writer_list(&tri_ws))
            };
            Err(Error::Recipe(format!(
                "save '{path}' ({what_desc}): writer '{w_id}' cannot write a triangle mesh ({hint})"
            )))
        }
        Err(e) => Err(e),
    }
}

/// Statically validate a [`Recipe`] against `reg` and resolve all M3 input slot bindings before any file IO.
pub fn plan_recipe(recipe: &Recipe, reg: &Registry) -> Result<PlannedRecipe> {
    reg.validate()?;
    if recipe.recipe != RECIPE_VERSION {
        return Err(Error::Recipe(format!(
            "unsupported recipe format version {} (expected {RECIPE_VERSION})",
            recipe.recipe
        )));
    }
    if recipe.id.trim().is_empty() {
        return Err(Error::Recipe("recipe id must not be empty".into()));
    }
    reject_control_id("recipe id", &recipe.id)?;
    if recipe.steps.is_empty() {
        return Err(Error::Recipe(format!("recipe '{}' has no steps", recipe.id)));
    }
    if recipe.steps.len() > MAX_LIST {
        return Err(Error::Recipe(format!(
            "recipe '{}' has {} steps, above the maximum {MAX_LIST}",
            recipe.id,
            recipe.steps.len()
        )));
    }
    if let Some(b) = &recipe.budget {
        validate_budget(b)?;
    }
    let load = recipe.effective_load();
    validate_load(&load)?;

    // First pass: check step forms, collect unique step IDs and their indices for cycle / forward-reference checks.
    let mut step_positions: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, st) in recipe.steps.iter().enumerate() {
        match st {
            Step::Run { id, when, .. } => {
                if id.trim().is_empty() {
                    return Err(Error::Recipe(format!("step {idx}: step id must not be empty")));
                }
                reject_control_id(&format!("step {idx}: step id"), id)?;
                if step_positions.insert(id.clone(), idx).is_some() {
                    return Err(Error::Recipe(format!("duplicate step id '{id}'")));
                }
                if when.is_some() {
                    return Err(Error::Recipe(format!(
                        "step {id}: conditional 'when' lands in lane L9 (linear executor runs unconditional steps)"
                    )));
                }
            }
            Step::Regions { id, .. } => {
                reject_control_id(&format!("step {idx}: step id"), id)?;
                return Err(Error::Recipe(format!(
                    "step {id}: 'regions' routing lands in lane L9 (linear executor supports 'run' and 'save')"
                )));
            }
            Step::Choose { id, .. } => {
                reject_control_id(&format!("step {idx}: step id"), id)?;
                return Err(Error::Recipe(format!(
                    "step {id}: 'choose' branching lands in lane L9 (linear executor supports 'run' and 'save')"
                )));
            }
            Step::Save { id: Some(id), .. } => {
                if id.trim().is_empty() {
                    return Err(Error::Recipe(format!("step {idx}: save step id must not be empty")));
                }
                reject_control_id(&format!("step {idx}: save step id"), id)?;
                if step_positions.insert(id.clone(), idx).is_some() {
                    return Err(Error::Recipe(format!("duplicate step id '{id}'")));
                }
            }
            Step::Save { id: None, .. } => {}
        }
    }

    let mut planned: Vec<PlannedStep> = Vec::with_capacity(recipe.steps.len());
    let mut pinned_refs: BTreeSet<String> = BTreeSet::new();
    let mut saved_paths: Vec<(String, Vec<OsString>)> = Vec::new();
    let mut current_surface = KnownSurface::Tri;
    let mut known_artefacts: BTreeMap<String, PlannedArtefact> = BTreeMap::new();
    let mut saw_custom_module = false;

    for (step_idx, st) in recipe.steps.iter().enumerate() {
        match st {
            Step::Run { id, module: mod_id, params, inputs, pin, .. } => {
                let m = reg.get(mod_id)?;
                let kind = m.info().kind;
                if matches!(kind, ModuleKind::Solver | ModuleKind::Fallback | ModuleKind::Stitch) {
                    return Err(Error::Recipe(format!(
                        "step {id}: module '{mod_id}' has kind {kind:?}, which runs inside a 'regions' step (lane L9)"
                    )));
                }
                if let Some(rname) = pin {
                    validate_ref_name(id, rname)?;
                }
                let sub = substitute_budget(id, &recipe.id, params, recipe.budget.as_ref())?;
                let parsed = m.parse_params(&sub)?;
                let slots = m.inputs(&parsed);

                // Every explicit binding key must match a declared slot on `m`.
                for slot_key in inputs.keys() {
                    if !slots.iter().any(|s| s.name == slot_key) {
                        return Err(Error::Recipe(format!(
                            "step {id}: module '{mod_id}' has no input slot '{slot_key}'"
                        )));
                    }
                }

                let mut bindings = Vec::with_capacity(slots.len());
                for slot in &slots {
                    let scope = match slot.scope {
                        SlotScope::Main => Scope::Main,
                        SlotScope::Ref(rname) => {
                            if rname != "source" && !pinned_refs.contains(rname) {
                                return Err(Error::Recipe(format!(
                                    "step {id}: input '{}' reads reference '{rname}', which no earlier step pins",
                                    slot.name
                                )));
                            }
                            Scope::Ref(RefName(rname.to_string()))
                        }
                    };

                    let source = if let Some(target_id) = inputs.get(slot.name) {
                        // Rule 1: explicit binding -> target must exist EARLIER and provide `slot.kind`.
                        if target_id == id {
                            return Err(Error::Recipe(format!(
                                "step {id}: input '{}' binds to itself ('{target_id}')",
                                slot.name
                            )));
                        }
                        let Some(&p_idx) = step_positions.get(target_id) else {
                            return Err(Error::Recipe(format!(
                                "step {id}: input '{}' binds to unknown step '{target_id}'",
                                slot.name
                            )));
                        };
                        if p_idx > step_idx {
                            return Err(Error::Recipe(format!(
                                "step {id}: input '{}' binds to later step '{target_id}' (forward / cyclic binding)",
                                slot.name
                            )));
                        }
                        let PlannedStep::Run(pr) = &planned[p_idx] else {
                            return Err(Error::Recipe(format!(
                                "step {id}: input '{}' binds to '{target_id}', which is not a 'run' step",
                                slot.name
                            )));
                        };
                        if !pr.provides.contains(&slot.kind) {
                            return Err(Error::Recipe(format!(
                                "step {id}: input '{}' wants {:?}, but step '{target_id}' ({}) provides {:?}",
                                slot.name,
                                slot.kind,
                                pr.module.info().id,
                                pr.provides
                            )));
                        }
                        if slot.scope != SlotScope::Main {
                            return Err(Error::Recipe(format!(
                                "step {id}: input '{}' is on {:?}, so it cannot bind to Main-scope step '{target_id}'",
                                slot.name, slot.scope
                            )));
                        }
                        // Rule 5: Main-scope producer followed by a surface-replacing step is stale.
                        if let Some(t_id) = first_intervening_transform(&planned, p_idx, step_idx) {
                            return Err(Error::Recipe(format!(
                                "step {id}: input '{}' from step '{target_id}' is stale: step '{t_id}' replaced the surface",
                                slot.name
                            )));
                        }
                        ResolvedBinding::Step {
                            producer_step: p_idx,
                            producer_id: target_id.clone(),
                            kind: slot.kind,
                        }
                    } else if slot.scope != SlotScope::Main {
                        // Ref-scoped slots take base analyses on `Scope::Ref(rname)` (rule 3).
                        if slot.kind.is_base() {
                            ResolvedBinding::Base { scope: scope.clone(), kind: slot.kind }
                        } else if slot.required {
                            return Err(Error::Recipe(format!(
                                "step {id}: input '{}' ({:?}) has no producer",
                                slot.name, slot.kind
                            )));
                        } else {
                            ResolvedBinding::Unbound
                        }
                    } else {
                        // Rule 2: no explicit binding on SlotScope::Main -> latest earlier provider on current surface.
                        let mut latest_any: Option<(usize, &str)> = None;
                        let mut latest_current: Option<(usize, &str)> = None;
                        for (p_idx, prev) in planned.iter().enumerate() {
                            if let PlannedStep::Run(pr) = prev {
                                if pr.provides.contains(&slot.kind) {
                                    latest_any = Some((p_idx, pr.id.as_str()));
                                    if first_intervening_transform(&planned, p_idx, step_idx).is_none() {
                                        latest_current = Some((p_idx, pr.id.as_str()));
                                    }
                                }
                            }
                        }
                        if let Some((p_idx, p_id)) = latest_current {
                            ResolvedBinding::Step {
                                producer_step: p_idx,
                                producer_id: p_id.to_string(),
                                kind: slot.kind,
                            }
                        } else if slot.kind.is_base() {
                            // Rule 3: base kind with no step provider -> lazy base analysis on scope.
                            ResolvedBinding::Base { scope: scope.clone(), kind: slot.kind }
                        } else if slot.required {
                            // Rule 5 vs Rule 4: if an earlier provider existed before a transform, report staleness;
                            // otherwise report no producer.
                            if let Some((p_idx, p_id)) = latest_any {
                                if let Some(t_id) = first_intervening_transform(&planned, p_idx, step_idx) {
                                    return Err(Error::Recipe(format!(
                                        "step {id}: input '{}' from step '{p_id}' is stale: step '{t_id}' replaced the surface",
                                        slot.name
                                    )));
                                }
                            }
                            return Err(Error::Recipe(format!(
                                "step {id}: input '{}' ({:?}) has no producer",
                                slot.name, slot.kind
                            )));
                        } else {
                            ResolvedBinding::Unbound
                        }
                    };

                    bindings.push(SlotBinding {
                        slot: slot.name,
                        kind: slot.kind,
                        scope,
                        required: slot.required,
                        source,
                    });
                }

                let provides = m.provides(&parsed);
                let mutates_surface = matches!(kind, ModuleKind::Transform | ModuleKind::Regulariser);
                let registered_id = m.info().id;
                if !is_builtin_module_id(registered_id) {
                    saw_custom_module = true;
                }
                let produced_at = planned.len();
                match registered_id {
                    "clean.t210"
                    | "cull.crumbs"
                    | "cull.hidden_components"
                    | "decimate.qem"
                    | "decimate.qem_multipart"
                    | "decimate.qem_vis"
                    | "decimate.work"
                    | "remesh.tri"
                    | "topo.drop_hidden"
                    | "topo.split_pinch"
                    | "voxel.remesh"
                    | "uv.unwrap"
                    | "weld.components"
                    | "skin.outer" => {
                        current_surface = KnownSurface::Tri;
                    }
                    "bake.maps" => {
                        current_surface = KnownSurface::Tri;
                        known_artefacts.insert(
                            "bake_dir".to_string(),
                            PlannedArtefact {
                                producer_step: produced_at,
                                producer_id: id.clone(),
                                kind: ArtefactKind::BakeDir,
                                indexes_surface: false,
                            },
                        );
                    }
                    "quad.route_a" => {
                        current_surface = KnownSurface::Poly;
                        known_artefacts.insert(
                            "work".to_string(),
                            PlannedArtefact {
                                producer_step: produced_at,
                                producer_id: id.clone(),
                                kind: ArtefactKind::Tri,
                                indexes_surface: false,
                            },
                        );
                        known_artefacts.insert(
                            "quad_lod_dir".to_string(),
                            PlannedArtefact {
                                producer_step: produced_at,
                                producer_id: id.clone(),
                                kind: ArtefactKind::QuadLodDir,
                                indexes_surface: false,
                            },
                        );
                        if let Ok(qp) = parsed.get::<crate::modules::quad::QuadRouteAParams>() {
                            for k in 0..qp.budgets.len() {
                                known_artefacts.insert(
                                    format!("lod{k}"),
                                    PlannedArtefact {
                                        producer_step: produced_at,
                                        producer_id: id.clone(),
                                        kind: ArtefactKind::Poly,
                                        indexes_surface: false,
                                    },
                                );
                            }
                        }
                    }
                    "field.cross" => {
                        for (art_name, indexes) in [
                            ("field_features", true),
                            ("field_singularities", true),
                            ("field_report", false),
                        ] {
                            known_artefacts.insert(
                                art_name.to_string(),
                                PlannedArtefact {
                                    producer_step: produced_at,
                                    producer_id: id.clone(),
                                    kind: ArtefactKind::Json,
                                    indexes_surface: indexes,
                                },
                            );
                        }
                        if parsed
                            .get::<crate::modules::field::FieldCrossParams>()
                            .is_ok_and(|fp| fp.predecimate.is_some())
                        {
                            known_artefacts.insert(
                                "field_work".to_string(),
                                PlannedArtefact {
                                    producer_step: produced_at,
                                    producer_id: id.clone(),
                                    kind: ArtefactKind::Tri,
                                    indexes_surface: false,
                                },
                            );
                        }
                    }
                    _ if mutates_surface => {
                        current_surface = KnownSurface::Unknown;
                    }
                    _ => {}
                }
                if let Some(rname) = pin {
                    pinned_refs.insert(rname.clone());
                }
                planned.push(PlannedStep::Run(PlannedRun {
                    id: id.clone(),
                    module: m,
                    params: parsed,
                    bindings,
                    provides,
                    mutates_surface,
                    pin: pin.clone(),
                }));
            }
            Step::Save { id, path, what, writer } => {
                validate_save_rel_path(path)?;
                let comps: Vec<OsString> = Path::new(path)
                    .components()
                    .filter_map(|c| match c {
                        Component::Normal(s) => Some(s.to_os_string()),
                        _ => None,
                    })
                    .collect();
                if comps.len() == 1 && comps[0] == "run.json" {
                    return Err(Error::Recipe(format!(
                        "save '{path}': run.json is written by the run itself (pick another file name)"
                    )));
                }
                if comps.first().is_some_and(|c| c == "run.json") {
                    return Err(Error::Recipe(format!(
                        "save '{path}': 'run.json' is written as a file by the run itself and cannot be a parent directory"
                    )));
                }
                for (prev_raw, prev_comps) in &saved_paths {
                    if prev_comps == &comps {
                        return Err(Error::Recipe(format!(
                            "recipe '{}' has two 'save' steps writing to '{}'",
                            recipe.id, path
                        )));
                    }
                    if comps.starts_with(prev_comps) || prev_comps.starts_with(&comps) {
                        return Err(Error::Recipe(format!(
                            "recipe '{}' has colliding 'save' paths '{}' and '{}' (one lies inside the other)",
                            recipe.id, prev_raw, path
                        )));
                    }
                }
                saved_paths.push((path.clone(), comps));

                let what_str = what.as_deref().unwrap_or("surface");
                let target = if what_str == "surface" {
                    match current_surface {
                        KnownSurface::Tri => {
                            validate_tri_save(reg, path, "surface", writer.as_deref())?;
                        }
                        KnownSurface::Poly => {
                            let sample = Writable::Poly(&PolyMesh::default());
                            match reg.writer_for(Path::new(path), &sample, writer.as_deref()) {
                                Ok(wr) => check_writer_path_ext(wr, path)?,
                                Err(_) => return Err(poly_writer_error(reg, path, "surface", writer.as_deref())),
                            }
                        }
                        KnownSurface::Unknown => {
                            let p = Path::new(path);
                            match reg.writer_for(p, &Writable::Tri(&TriMesh::default()), writer.as_deref()) {
                                Ok(wr) => check_writer_path_ext(wr, path)?,
                                Err(tri_err) => {
                                    match reg.writer_for(p, &Writable::Poly(&PolyMesh::default()), writer.as_deref()) {
                                        Ok(wr) => check_writer_path_ext(wr, path)?,
                                        Err(_) => return Err(tri_err),
                                    }
                                }
                            }
                        }
                    }
                    SaveTarget::Surface
                } else if what_str == "report" || what_str.starts_with("report:") {
                    if let Some(w_id) = writer.as_deref() {
                        return Err(Error::Recipe(format!(
                            "save '{path}' ({what_str}): explicit writer '{w_id}' is not supported for report JSON"
                        )));
                    }
                    let explicit = what_str.strip_prefix("report:");
                    let step_idx = if let Some(tid) = explicit {
                        let Some(&idx) = step_positions.get(tid) else {
                            return Err(Error::Recipe(format!("save '{path}' (report): unknown step '{tid}'")));
                        };
                        if idx >= step_idx || !matches!(planned.get(idx), Some(PlannedStep::Run(_))) {
                            return Err(Error::Recipe(format!(
                                "save '{path}' (report): step '{tid}' has not run before this save"
                            )));
                        }
                        idx
                    } else {
                        planned
                            .iter()
                            .rposition(|s| matches!(s, PlannedStep::Run(_)))
                            .ok_or_else(|| Error::Recipe(format!("save '{path}' (report): no earlier 'run' step")))?
                    };
                    SaveTarget::Report { step_idx }
                } else if let Some(name) = what_str.strip_prefix("artefact:") {
                    if name.is_empty() {
                        return Err(Error::Recipe(format!("save '{path}': empty artefact name in '{what_str}'")));
                    }
                    if let Some(pa) = known_artefacts.get(name) {
                        if pa.indexes_surface {
                            if let Some(t_id) = first_intervening_transform(&planned, pa.producer_step, planned.len()) {
                                return Err(Error::Recipe(format!(
                                    "save '{path}' ({what_str}) from step '{}' is stale: step '{t_id}' replaced the surface",
                                    pa.producer_id
                                )));
                            }
                        }
                        match pa.kind {
                            ArtefactKind::Tri => {
                                validate_tri_save(reg, path, what_str, writer.as_deref())?;
                            }
                            ArtefactKind::Poly => {
                                let sample = Writable::Poly(&PolyMesh::default());
                                match reg.writer_for(Path::new(path), &sample, writer.as_deref()) {
                                    Ok(wr) => check_writer_path_ext(wr, path)?,
                                    Err(_) => return Err(poly_writer_error(reg, path, what_str, writer.as_deref())),
                                }
                            }
                            ArtefactKind::QuadLodDir => {
                                if writer.as_deref() == Some("bake.dir") {
                                    return Err(Error::Recipe(format!(
                                        "save '{path}' ({what_str}): writer 'bake.dir' writes a bake_dir artefact (use writer: quad.lod_dir)"
                                    )));
                                }
                                let sample = Writable::Artefact(&crate::asset::Artefact::default());
                                match reg.writer_for(Path::new(path), &sample, writer.as_deref()) {
                                    Ok(wr) => check_writer_path_ext(wr, path)?,
                                    Err(_) => {
                                        if let Some(w_id) = writer.as_deref() {
                                            if !reg.writers().any(|w| w.id() == w_id) {
                                                return Err(Error::Invalid(format!(
                                                    "unknown writer {w_id} for '{path}'"
                                                )));
                                            }
                                        }
                                        let art_ws: Vec<_> = reg
                                            .writers()
                                            .filter(|w| w.accepts(&sample) && w.id() != "bake.dir")
                                            .collect();
                                        let hint = if art_ws.is_empty() {
                                            "quad.lod_dir".to_string()
                                        } else {
                                            format_writer_list(&art_ws)
                                        };
                                        return Err(Error::Recipe(format!(
                                            "save '{path}' ({what_str}): requires a compatible artefact writer (use writer: {hint})"
                                        )));
                                    }
                                }
                            }
                            ArtefactKind::BakeDir => {
                                let sample = Writable::Artefact(&crate::asset::Artefact::default());
                                match reg.writer_for(Path::new(path), &sample, writer.as_deref()) {
                                    Ok(wr) if wr.id() == "bake.dir" => check_writer_path_ext(wr, path)?,
                                    Ok(wr) => {
                                        return Err(Error::Recipe(format!(
                                            "save '{path}' ({what_str}): writer '{}' cannot write a bake_dir artefact (use writer: bake.dir)",
                                            wr.id()
                                        )));
                                    }
                                    Err(_) => {
                                        if let Some(w_id) = writer.as_deref() {
                                            if !reg.writers().any(|w| w.id() == w_id) {
                                                return Err(Error::Invalid(format!(
                                                    "unknown writer {w_id} for '{path}'"
                                                )));
                                            }
                                        }
                                        return Err(Error::Recipe(format!(
                                            "save '{path}' ({what_str}): requires a compatible artefact writer (use writer: bake.dir)"
                                        )));
                                    }
                                }
                            }
                            ArtefactKind::Json => {
                                if let Some(w_id) = writer.as_deref() {
                                    if !reg.writers().any(|w| w.id() == w_id) {
                                        return Err(Error::Invalid(format!("unknown writer {w_id} for '{path}'")));
                                    }
                                    return Err(Error::Recipe(format!(
                                        "save '{path}' ({what_str}): writer '{w_id}' cannot write a JSON artefact (omit 'writer' and use a .json path)"
                                    )));
                                }
                                let is_json_ext = Path::new(path)
                                    .extension()
                                    .and_then(|e| e.to_str())
                                    .is_some_and(|e| e.eq_ignore_ascii_case("json"));
                                if !is_json_ext {
                                    return Err(Error::Recipe(format!(
                                        "save '{path}' ({what_str}): JSON artefact requires a .json path, got '{path}'"
                                    )));
                                }
                            }
                        }
                    } else if !saw_custom_module {
                        if is_known_builtin_artefact_name(name) {
                            return Err(Error::Recipe(format!(
                                "save '{path}': artefact '{name}' is not produced by any earlier step"
                            )));
                        }
                        return Err(Error::Recipe(format!(
                            "save '{path}': unknown artefact '{name}' (known artefacts: field_features, field_singularities, field_report, field_work, quad_lod_dir, work, lod0..lod<k>)"
                        )));
                    } else if writer.is_some() {
                        let wr = reg.writer_for(
                            Path::new(path),
                            &Writable::Artefact(&crate::asset::Artefact::default()),
                            writer.as_deref(),
                        )?;
                        check_writer_path_ext(wr, path)?;
                    }
                    SaveTarget::Artefact { name: name.to_string() }
                } else if what_str == "scores" || what_str.starts_with("scores:") {
                    if let Some(w_id) = writer.as_deref() {
                        return Err(Error::Recipe(format!(
                            "save '{path}' ({what_str}): explicit writer '{w_id}' is not supported for scores JSON"
                        )));
                    }
                    let explicit = what_str.strip_prefix("scores:");
                    let producer_step = resolve_save_producer(
                        path,
                        "scores",
                        explicit,
                        AnalysisKind::Visibility,
                        &planned,
                        &step_positions,
                    )?;
                    SaveTarget::Scores { producer_step }
                } else if what_str == "visibility_glb" || what_str.starts_with("visibility_glb:") {
                    let ext = Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                    if writer.is_some() {
                        let wr = reg.writer_for(
                            Path::new(path),
                            &Writable::Visibility(&TriMesh::default(), &crate::Visibility::default()),
                            writer.as_deref(),
                        )?;
                        check_writer_path_ext(wr, path)?;
                    } else if ext != "glb" {
                        return Err(Error::Invalid(format!(
                            "save '{path}': the coloured visibility mesh is written as .glb"
                        )));
                    }
                    let explicit = what_str.strip_prefix("visibility_glb:");
                    let producer_step = resolve_save_producer(
                        path,
                        "visibility_glb",
                        explicit,
                        AnalysisKind::Visibility,
                        &planned,
                        &step_positions,
                    )?;
                    SaveTarget::VisibilityGlb { producer_step }
                } else if what_str == "features" || what_str.starts_with("features:") {
                    if let Some(w_id) = writer.as_deref() {
                        return Err(Error::Recipe(format!(
                            "save '{path}' ({what_str}): explicit writer '{w_id}' is not supported for features JSON"
                        )));
                    }
                    let explicit = what_str.strip_prefix("features:");
                    let producer_step = resolve_save_producer(
                        path,
                        "features",
                        explicit,
                        AnalysisKind::Features,
                        &planned,
                        &step_positions,
                    )?;
                    SaveTarget::Features { producer_step }
                } else if what_str == "field_dirs" || what_str.starts_with("field_dirs:") {
                    if let Some(w_id) = writer.as_deref() {
                        return Err(Error::Recipe(format!(
                            "save '{path}' ({what_str}): explicit writer '{w_id}' is not supported for field_dirs"
                        )));
                    }
                    let explicit = what_str.strip_prefix("field_dirs:");
                    let producer_step = resolve_save_producer(
                        path,
                        "field_dirs",
                        explicit,
                        AnalysisKind::CrossField,
                        &planned,
                        &step_positions,
                    )?;
                    SaveTarget::FieldDirs { producer_step }
                } else {
                    return Err(Error::Recipe(format!(
                        "save '{path}': unknown 'what' value '{what_str}' (expected surface, report, scores, visibility_glb, features, field_dirs, or artefact:<name>)"
                    )));
                };

                let label = id.clone().unwrap_or_else(|| format!("save_{step_idx}"));
                planned.push(PlannedStep::Save(PlannedSave {
                    label,
                    path: path.clone(),
                    target,
                    writer: writer.clone(),
                }));
            }
            Step::Regions { id, .. } | Step::Choose { id, .. } => {
                return Err(Error::Recipe(format!("step {id}: unsupported in linear executor")));
            }
        }
    }

    Ok(PlannedRecipe { id: recipe.id.clone(), doc: recipe.doc.clone(), load, budget: recipe.budget.clone(), steps: planned })
}
