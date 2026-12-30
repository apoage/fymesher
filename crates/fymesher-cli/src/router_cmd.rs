//! `fymesher modules`, `fymesher recipes` and `fymesher run` (ROUTER_v02 1.4, 2.1; FYM-L1b-3).

use std::path::{Path, PathBuf};

use fymesher_core::asset::{Provenance, Weld};
use fymesher_core::module::{Module, ModuleKind, ProblemClass, SlotScope};
use fymesher_core::router::{
    apply_set, builtin_recipe, builtin_recipes, load_recipe, plan_recipe, run_recipe_on_files_prepass, PlannedStep, Step,
};
use fymesher_core::Error;
use serde_json::{json, Value};

use super::{bounds, finite, invalid, out_is_not_a_dir, refuse_overwrite, reg};

/// Arguments for `fymesher modules`.
#[derive(clap::Args)]
pub struct ModulesArgs {
    /// Emit only the JSON listing on stdout (suppress the human summary table on stderr).
    #[arg(long)]
    pub json: bool,
    /// Filter by module kind: analysis | transform | segment | solver | fallback | stitch | regulariser | metric.
    #[arg(long)]
    pub kind: Option<String>,
    /// Filter by problem class (kebab-case, e.g. any, double-shell-generated, cad-sharp-features).
    #[arg(long)]
    pub class: Option<String>,
}

/// Arguments for `fymesher recipes`.
#[derive(clap::Args)]
pub struct RecipesArgs {
    /// Emit only the JSON listing on stdout (suppress the human summary table on stderr).
    #[arg(long)]
    pub json: bool,
}

/// Arguments for `fymesher run`.
#[derive(clap::Args)]
pub struct RunArgs {
    /// Recipe JSON file path or `builtin:<NAME>` (see `fymesher recipes`).
    pub recipe: String,
    /// Input mesh (.obj, .glb, .gltf, .ply).
    pub input: PathBuf,
    /// Output directory (created if missing; holds `run.json` and any saved outputs; existing files with the same names are overwritten).
    #[arg(short, long)]
    pub out: PathBuf,
    /// Optional second mesh for two-mesh metric recipes (`builtin:score`, `builtin:dist`, `builtin:guide-check`).
    #[arg(long)]
    pub candidate: Option<PathBuf>,
    /// Override a parameter or recipe field: `<step>.<field>=<json-or-string>` (repeatable, at most 64).
    #[arg(long)]
    pub set: Vec<String>,
    /// Append an output save step inside `--out`: `[what=]REL_PATH` where `what` is surface, report, scores, visibility_glb, features, field_dirs or artefact:<name>.
    #[arg(long)]
    pub save: Vec<String>,
    /// Override `load.weld`: `< 0` loads raw; `0` welds exact duplicates (or keeps faces at 0 for visibility); `> 0` welds within TOL.
    #[arg(long, value_parser = finite(), allow_hyphen_values = true)]
    pub weld: Option<f64>,
    /// Override `load.provenance`: scan | artist | generated | synthetic | unknown.
    #[arg(long)]
    pub provenance: Option<String>,
    /// Print step bindings, decisions and cache evictions to stderr and include them in `run.json`.
    #[arg(long)]
    pub explain: bool,
    /// Carry UVs, normals, vertex colours and material ids (attributes steps 1-3): load raw -> `clean.t210` and
    /// `decimate.qem` steps -> write. The recipe may hold only those run steps and `save` steps (surface); quad, close
    /// and the other decimate modules are refused (`remesh.tri` and `voxel.remesh` are carried by a post-pass). The input is loaded raw (no pre-weld); `clean.t210` welds
    /// internally without merging corner values; `decimate.qem` protects attribute seams, updates the corner values per
    /// collapse and refuses collapses that flip or stretch UV triangles (OBJ: vt/vn/usemtl + the input's .mtl statements;
    /// GLB: one primitive per material, the input's materials / textures / images carried, TEXCOORD_0..3).
    #[arg(long)]
    pub attributes: bool,
    /// With --attributes and a .glb output: copy images the input references by relative file URI into the GLB
    /// (default behaviour; kept as an explicit flag). Image bufferViews are always copied.
    #[arg(long, requires = "attributes", conflicts_with = "link_images")]
    pub embed_images: bool,
    /// With --attributes and a .glb output: keep external image file URIs as relative links instead of embedding
    /// them into the GLB; refused when the link from the output directory would require '..'.
    #[arg(long, requires = "attributes", conflicts_with = "embed_images")]
    pub link_images: bool,
    /// Accept an output that breaks the WATERTIGHT RULE (closed input, open saved surface, no step labelled
    /// `open_by_design`): exit 0 instead of 3 (the `watertight_check` fields in run.json and on stdout still say so).
    #[arg(long)]
    pub allow_open: bool,
    /// Accept a step output with more faces than its `target_faces` x the recipe's `budget.tolerance` (10 % without a
    /// `budget` block): exit 0 instead of 4 (the `budget_missed` / `budget_check` fields on stdout still say so; FYM-BH1).
    #[arg(long)]
    pub allow_over_budget: bool,
    #[command(flatten)]
    pub pre: super::PrepassArgs,
}

fn parse_kind(s: &str) -> fymesher_core::Result<ModuleKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "analysis" => Ok(ModuleKind::Analysis),
        "transform" => Ok(ModuleKind::Transform),
        "segment" => Ok(ModuleKind::Segment),
        "solver" => Ok(ModuleKind::Solver),
        "fallback" => Ok(ModuleKind::Fallback),
        "stitch" => Ok(ModuleKind::Stitch),
        "regulariser" | "regularizer" => Ok(ModuleKind::Regulariser),
        "metric" => Ok(ModuleKind::Metric),
        _ => Err(invalid(format!(
            "--kind '{s}': expected analysis|transform|segment|solver|fallback|stitch|regulariser|metric"
        ))),
    }
}

fn parse_class(s: &str) -> fymesher_core::Result<ProblemClass> {
    serde_json::from_value(Value::String(s.trim().to_ascii_lowercase())).map_err(|_| {
        invalid(format!(
            "--class '{s}': expected planar-hard-surface|revolution-round|extrusion|cad-sharp-features|organic|thin-shell|mixed-assembly|double-shell-generated|raw-soup|scan|any"
        ))
    })
}

fn parse_provenance(s: &str) -> fymesher_core::Result<Provenance> {
    serde_json::from_value(Value::String(s.trim().to_ascii_lowercase()))
        .map_err(|_| invalid(format!("--provenance '{s}': expected scan|artist|generated|synthetic|unknown")))
}

fn single_line_err(e: Error) -> Error {
    let clean = |s: String| s.replace(['\n', '\r'], " ");
    match e {
        Error::Invalid(m) => Error::Invalid(clean(m)),
        Error::Recipe(m) => Error::Recipe(clean(m)),
        other => Error::Invalid(clean(other.to_string())),
    }
}

/// Execute `fymesher modules`.
pub fn run_modules(a: ModulesArgs) -> fymesher_core::Result<Value> {
    let r = reg();
    r.validate().map_err(single_line_err)?;
    let want_kind = a.kind.as_deref().map(parse_kind).transpose()?;
    let want_class = a.class.as_deref().map(parse_class).transpose()?;

    let mut list = Vec::new();
    let mut table_lines = Vec::new();
    for m in r.iter() {
        let info = m.info();
        if want_kind.is_some_and(|k| info.kind != k) {
            continue;
        }
        if want_class.is_some_and(|c| !info.classes.contains(&c)) {
            continue;
        }
        let def_params = m.parse_params(&m.default_params()).map_err(single_line_err)?;
        let inputs: Vec<Value> = m
            .inputs(&def_params)
            .into_iter()
            .map(|s| {
                let scope = match s.scope {
                    SlotScope::Main => "main".to_string(),
                    SlotScope::Ref(rn) => format!("ref:{rn}"),
                };
                json!({
                    "name": s.name,
                    "kind": s.kind,
                    "scope": scope,
                    "required": s.required,
                })
            })
            .collect();
        let provides = m.provides(&def_params);
        let mut entry = serde_json::to_value(info)?;
        if let Some(obj) = entry.as_object_mut() {
            obj.insert("params".to_string(), serde_json::to_value(m.params_doc())?);
            obj.insert("inputs".to_string(), Value::Array(inputs));
            obj.insert("provides".to_string(), serde_json::to_value(&provides)?);
        }
        table_lines.push(format!(
            "  {:<22} v{:<2} {:<11} {:<12} {}",
            info.id,
            info.version,
            format!("{:?}", info.kind),
            format!("{:?}", info.determinism),
            info.summary
        ));
        list.push(entry);
    }

    if !a.json {
        eprintln!("modules ({}):", list.len());
        for l in &table_lines {
            eprintln!("{l}");
        }
    }

    let loaders: Vec<Value> = r
        .loaders()
        .map(|l| json!({"id": l.id(), "extensions": l.extensions()}))
        .collect();
    let writers: Vec<Value> = r
        .writers()
        .map(|w| json!({"id": w.id(), "extensions": w.extensions()}))
        .collect();

    Ok(json!({
        "count": list.len(),
        "modules": list,
        "loaders": loaders,
        "writers": writers,
    }))
}

/// Execute `fymesher recipes`.
pub fn run_recipes(a: RecipesArgs) -> fymesher_core::Result<Value> {
    let mut list = Vec::new();
    let mut table_lines = Vec::new();
    for b in builtin_recipes() {
        let rec = builtin_recipe(b.name).map_err(single_line_err)?;
        let uri = format!("builtin:{}", b.name);
        table_lines.push(format!("  {:<26} {}", uri, rec.doc));
        list.push(json!({
            "id": rec.id,
            "uri": uri,
            "alias": b.alias.map(|al| format!("builtin:{al}")),
            "doc": rec.doc,
            "load": rec.effective_load(),
            "budget": rec.budget,
            "steps": rec.steps,
        }));
    }
    if !a.json {
        eprintln!("builtin recipes ({}):", list.len());
        for l in &table_lines {
            eprintln!("{l}");
        }
    }
    Ok(json!({
        "count": list.len(),
        "recipes": list,
    }))
}

fn parse_save_arg(raw: &str) -> fymesher_core::Result<Step> {
    if raw.trim().is_empty() {
        return Err(invalid("--save requires a relative path (or <what>=<relative_path>)".into()));
    }
    let (what, path) = match raw.split_once('=') {
        Some((w, p)) => {
            if w.trim().is_empty() || p.trim().is_empty() {
                return Err(invalid(format!("--save '{raw}': expected <what>=<relative_path>")));
            }
            (Some(w.trim().to_string()), p.trim().to_string())
        }
        None => (None, raw.trim().to_string()),
    };
    Ok(Step::Save { id: None, path, what, writer: None })
}

/// Execute `fymesher run`.
/// S7 pre-flight (REV-FYM-L1b4): a symlink planted inside `--out` along a save path is refused BEFORE the load, with the
/// wording of the executor's own save-time check (`router::exec`), which stays as the second line of defence.
fn refuse_planted_symlink(out: &Path, rel: &Path) -> fymesher_core::Result<()> {
    let mut cur = out.to_path_buf();
    for comp in rel.components() {
        if let std::path::Component::Normal(seg) = comp {
            cur.push(seg);
            if std::fs::symlink_metadata(&cur).is_ok_and(|md| md.file_type().is_symlink()) {
                return Err(invalid(format!(
                    "cannot write '{}': refusing to follow symlink inside output directory",
                    cur.display()
                )));
            }
        }
    }
    Ok(())
}

/// The face target a `voxel.remesh` step is held to: `target_faces` scaled by `oversample`.
fn voxel_target(target_faces: usize, oversample: f64) -> usize {
    ((target_faces as f64) * oversample).round().max(1.0) as usize
}

/// Why a `voxel.remesh` step ended above its budget (a clamped cell is not a stall).
fn voxel_miss_why(cell_clamped: bool) -> &'static str {
    if cell_clamped {
        "voxel cell clamped to min/max_cell_rel; raise max_cell_rel or set cell"
    } else {
        "stalled above the budget"
    }
}

/// Sum of the corner-UV triangle areas.
fn uv_area(uv: &[[f32; 2]]) -> f64 {
    uv.as_chunks::<3>()
        .0
        .iter()
        .map(|c| {
            let d = |i: usize, k: usize| f64::from(c[i][k]) - f64::from(c[0][k]);
            0.5 * (d(1, 0) * d(2, 1) - d(1, 1) * d(2, 0)).abs()
        })
        .sum()
}

/// Why a `remesh.tri` step ended above its budget, naming the params that get it there (the `remesh` command's wording).
fn remesh_miss_why(
    rp: &fymesher_core::modules::remesh::RemeshTriParams,
    feature_edges: usize,
    m: &fymesher_core::TriMesh,
) -> String {
    let base = "stalled above the budget";
    if rp.guarded {
        return if rp.qem_trim {
            base.to_string()
        } else {
            format!("{base} (set \"qem_trim\": true in the remesh.tri params for a final guarded QEM trim)")
        };
    }
    let et = fymesher_core::edges::EdgeTable::build(&m.triangles);
    let n_comp = fymesher_core::edges::face_components(&m.triangles, &et, |_| true).1.len();
    let set = "set \"guarded\": true in the remesh.tri params";
    match (feature_edges > 0, n_comp > 1) {
        (true, true) => format!(
            "{base} ({feature_edges} feature/boundary edges and {n_comp} components kept; \
             {set} to filter sub-scale features and retire sub-resolution components)"
        ),
        (true, false) => format!(
            "{base} ({feature_edges} feature/boundary edges kept; {set} to filter sub-scale features)"
        ),
        (false, true) => format!(
            "{base} ({n_comp} components kept; {set} to retire sub-resolution components)"
        ),
        (false, false) => format!("{base} ({set} for the bracketed budget controller and QEM trim)"),
    }
}

mod leaves;

enum AttrOp {
    Clean(Box<fymesher_core::clean::CleanParams>),
    Zip(fymesher_core::zip::ZipParams),
    /// FYM-A14: the params + `diagnose_floor` (an attributes-only key: A13's floor statistics before / after the skin)
    Skin(fymesher_core::skin::SkinParams, bool),
    /// FYM-GM3: `skin.self_shell` (kept faces keep their corners; bridge faces copy a neighbour's)
    SelfShell(fymesher_core::self_shell::SelfShellParams),
    Decimate(Box<(fymesher_core::decimate::DecimateParams, fymesher_core::attrs::decimate::AttrDecimateParams)>, Option<leaves::Mask>),
    DecimateVis(
        String,
        String,
        Box<(fymesher_core::modules::decimate_vis::QemVisParams, fymesher_core::attrs::decimate::AttrDecimateParams)>,
    ),
    /// FYM-UV1: `uv.unwrap` (new UVs in one set, surface unchanged)
    Uv(Box<fymesher_core::modules::uv::UvModuleParams>),
    /// AGY-FIX289: `remesh.tri` (closest-point single-source-face transfer from the exact-welded input)
    Remesh(Box<fymesher_core::modules::remesh::RemeshTriParams>),
    /// FYM-INT297: `voxel.remesh` (the same transfer as a post-pass; hidden faces and synthesized faces handled by
    /// `attrs::transfer::transfer_voxel`)
    Voxel(Box<fymesher_core::modules::voxel::VoxelRemeshParams>),
    Save(usize),
    /// FYM-A12: the multi-part chain under `--attributes` (step id, module, its `vis` input).
    Pinch,
    Vis(String, Box<fymesher_core::visibility::VisParams>),
    CullHidden(String, String, fymesher_core::multipart::CullHiddenParams),
    Crumbs(String, Option<String>, fymesher_core::multipart::DropCrumbsParams),
    Multipart(
        String,
        String,
        Box<(fymesher_core::multipart::QemMultipartParams, fymesher_core::attrs::decimate::AttrDecimateParams)>,
    ),
}

/// FYM-FIX329: `attrs::clean::weld_attrs` (exact weld), saying the faces it drops.
fn weld_said(
    m: &mut fymesher_core::TriMesh,
    w: &mut fymesher_core::attrs::WedgeAttrs,
    input: &Path,
    said: &mut Vec<String>,
) -> fymesher_core::Result<()> {
    let loaded = m.n_faces();
    fymesher_core::attrs::clean::weld_attrs(m, w, 0.0)?;
    if loaded > m.n_faces() {
        say(said, format!("'{}': the weld dropped {} degenerate face(s) of {loaded}", input.display(), loaded - m.n_faces()));
    }
    Ok(())
}

/// Run one single-mesh attribute-preserving decimation step (`decimate.qem` or `decimate.qem_vis`) and append its report.
#[allow(clippy::too_many_arguments)]
fn run_decimate_attrs_step(
    m: &fymesher_core::TriMesh,
    w: &fymesher_core::attrs::WedgeAttrs,
    dp: &fymesher_core::decimate::DecimateParams,
    ap: &fymesher_core::attrs::decimate::AttrDecimateParams,
    step_label: String,
    module: &str,
    step_id: &str,
    last_budget_step: &mut Option<(String, usize, String)>,
    decimate_reports: &mut Vec<Value>,
    said: &mut Vec<String>,
) -> fymesher_core::Result<(fymesher_core::TriMesh, fymesher_core::attrs::WedgeAttrs)> {
    let o = fymesher_core::attrs::decimate::decimate_attrs(m, w, dp, ap)?;
    // FYM-FIX328: whole parts that disappear are named, as on the positions-only path
    if let Some(v) = fymesher_core::drivers::decimate::PartAreas::of(m).vanished(&o.detail.face_alive) {
        let parts = json!({ "count": v.count, "input_parts": v.input_parts, "area_share": v.area_share });
        say_step(said, module, step_id, json!({ "vanished_parts": parts }));
    }
    if o.stats.stopped.as_deref() == Some("error_bound") {
        eprintln!("decimate: stopped at {} faces (target {}): error bound", o.stats.faces_out, dp.target_faces);
    }
    // FYM-A15: a keep-UV run above its budget names its floor and the cause on stderr (exit code unchanged)
    if let Some(k) = &o.report.keep_uv_floor {
        eprintln!("{}", k.message);
    }
    // FYM-A13 (`stall_guard.until_budget`): the bound tripped, the run went on to the budget
    if let Some(x) = &o.stats.error_bound_passed {
        eprintln!(
            "decimate: error bound passed at {} faces (error {:.2e} x bbox diag), continued to {} faces (target {}): stall_guard.until_budget",
            x.faces, x.error, o.stats.faces_out, dp.target_faces
        );
    }
    let why = match &o.report.keep_uv_floor {
        Some(k) => format!("keep-UV floor: {}", k.cause),
        None => o.stats.stopped.clone().unwrap_or_else(|| "stalled (no legal collapse left)".into()),
    };
    *last_budget_step = Some((step_label, dp.target_faces, why));
    let ebp = o.stats.error_bound_passed.clone();
    decimate_reports.push(json!({
        "faces_in": o.stats.faces_in,
        "faces_out": o.stats.faces_out,
        "target_faces": dp.target_faces,
        "budget_reached": o.report.budget_reached,
        "stopped": o.stats.stopped,
        "stop_cost": o.stats.stop_cost,
        "collapses": o.stats.collapses,
        "refused": o.stats.refused,
        "attributes": o.report,
    }));
    if let (Some(x), Some(r)) = (ebp, decimate_reports.last_mut()) {
        r["error_bound_passed"] = serde_json::to_value(&x)?;
    }
    Ok((o.mesh, o.attrs))
}

/// FYM-A12: visibility per producing step id, tagged with the mesh generation it was computed on.
type VisBy = std::collections::BTreeMap<String, (u64, fymesher_core::visibility::Visibility)>;

/// FYM-A12: the params of a multi-part step under `--attributes`: `$budget.tris` substituted, null = defaults.
fn a12_params(recipe: &fymesher_core::router::Recipe, id: &str, params: &Value) -> fymesher_core::Result<Value> {
    let v = fymesher_core::router::bind::substitute_budget(id, &recipe.id, params, recipe.budget.as_ref())?;
    Ok(if v.is_null() { json!({}) } else { v })
}

/// FYM-A12: the one `vis` input of a multi-part step (`inputs: {"vis": "<step id>"}`); any other slot is refused.
fn a12_vis_input(module: &str, inputs: &std::collections::BTreeMap<String, String>, required: bool) -> fymesher_core::Result<Option<String>> {
    if let Some(k) = inputs.keys().find(|k| k.as_str() != "vis") {
        return Err(invalid(format!("--attributes: {module}: input slot '{k}' is not supported (only 'vis')")));
    }
    match inputs.get("vis") {
        Some(v) => Ok(Some(v.clone())),
        None if required => Err(invalid(format!("--attributes: {module}: needs inputs {{\"vis\": <analysis.visibility step>}}"))),
        None => Ok(None),
    }
}

/// FYM-IO1 / FYM-IO1v: every step is a run step the `--attributes` path carries (including FYM-A12's multi-part chain
/// with its `"vis"` input slot, so `builtin:game-multipart --attributes` works) or a surface save.
fn attr_steps_only(recipe: &fymesher_core::router::Recipe) -> bool {
    recipe.steps.iter().all(|s| match s {
        Step::Run { module, inputs, pin: None, when: None, .. } => match module.as_str() {
            "clean.t210"
            | "decimate.qem"
            | "remesh.tri"
            | "voxel.remesh"
            | "uv.unwrap"
            | "weld.components"
            | "skin.outer"
            | "skin.self_shell"
            | "topo.split_pinch"
            | "analysis.visibility" => inputs.is_empty(),
            "cull.hidden_components" | "decimate.qem_multipart" | "decimate.qem_vis" => {
                inputs.len() == 1 && inputs.contains_key("vis")
            }
            "cull.crumbs" => inputs.keys().all(|k| k == "vis"),
            _ => false,
        },
        Step::Save { what, writer: None, .. } => what.as_deref().is_none_or(|w| w == "surface"),
        _ => false,
    })
}

/// `--attributes`: load (raw, attributes kept) -> `clean.t210` / `decimate.qem` -> write. Only those run steps and
/// surface `save` steps are accepted.
fn run_attributes_passthrough(a: &RunArgs, recipe: &fymesher_core::router::Recipe) -> fymesher_core::Result<Value> {
    // FYM-IO1: resolve `"$budget.tris"` in run-step params as the plain path's binder does (`builtin:decimate` sets
    // `target_faces: "$budget.tris"`)
    let mut resolved = recipe.clone();
    for st in resolved.steps.iter_mut() {
        if let Step::Run { id, params, .. } = st {
            *params = fymesher_core::router::bind::substitute_budget(id, &recipe.id, params, recipe.budget.as_ref())?;
        }
    }
    let recipe = &resolved;
    if a.weld.is_some()
        || a.candidate.is_some()
        || recipe.load.as_ref().is_some_and(|l| match l.weld {
            Weld::Raw => false,
            // FYM-IO1: `load.weld exact` is carried (see `load_exact` below) when every step carries attributes;
            // otherwise the refusal below names the weld and the first step that does not
            Weld::Exact => !attr_steps_only(recipe),
            _ => true,
        })
    {
        // FYM-T38 (audit D6 P3-2): name the real cause: the recipe's own `load.weld` / its first step that carries no
        // attributes yet, not only the flags
        let cause = if a.weld.is_some() {
            "--weld is not supported with --attributes (the input is loaded raw, no weld)".to_string()
        } else if a.candidate.is_some() {
            "--candidate is not supported with --attributes".to_string()
        } else {
            let weld = recipe.load.as_ref().map(|l| format!("{:?}", l.weld).to_lowercase()).unwrap_or_default();
            let step = recipe.steps.iter().find_map(|s| match s {
                Step::Run { id, module, .. } if !matches!(module.as_str(), "clean.t210" | "decimate.qem" | "decimate.qem_vis" | "remesh.tri" | "voxel.remesh" | "uv.unwrap" | "weld.components" | "skin.outer" | "skin.self_shell" | "topo.split_pinch" | "analysis.visibility" | "cull.hidden_components" | "cull.crumbs" | "decimate.qem_multipart") => {
                    Some(format!("; step '{id}' ({module}) carries no attributes yet"))
                }
                _ => None,
            });
            format!(
                "recipe '{}' loads the input with load.weld {weld}{}; --attributes loads the input raw (no weld) or exact-welded with the corner tables kept, so only recipes with load.weld raw or exact, `clean.t210` / `decimate.qem` run steps and surface `save` steps are supported",
                recipe.id,
                step.unwrap_or_default()
            )
        };
        return Err(invalid(format!("--attributes: not yet supported: {cause}")));
    }
    // ops in recipe order: `clean.t210` or `decimate.qem` run steps, or a surface save
    let mut saves: Vec<&str> = Vec::new();
    let mut ops: Vec<AttrOp> = Vec::new();
    for st in &recipe.steps {
        match st {
            Step::Save { path, what, writer: None, .. } if what.as_deref().is_none_or(|w| w == "surface") => {
                ops.push(AttrOp::Save(saves.len()));
                saves.push(path);
            }
            Step::Run { module, params, inputs, pin: None, when: None, .. } if module == "clean.t210" && inputs.is_empty() => {
                let mut cp = fymesher_core::attrs::clean::clean_params_from_json(params)?;
                // FYM-A11: under --attributes, `clean.t210` cuts non-manifold edges instead of dropping faces there
                // (a closed game mesh whose sheets touch at a face / an edge stayed closed only this way); a recipe
                // that sets `cut_nonmanifold` itself keeps its value
                // FYM-C2: except with `close` (outer / force): the cut keeps the edges it cannot pair non-manifold by
                // design and the closing rounds then end with non-manifold edges (the owner's hi-res reference: 1,015,
                // not watertight); closing is the explicit request, so the cut stays off unless the recipe sets it
                let closing = matches!(cp.close.as_str(), "outer" | "force");
                if params.get("cut_nonmanifold").is_none() && !closing {
                    cp.cut_nonmanifold = true;
                }
                ops.push(AttrOp::Clean(Box::new(cp)));
            }
            Step::Run { module, params, inputs, pin: None, when: None, .. } if module == "weld.components" && inputs.is_empty() => {
                let zp: fymesher_core::zip::ZipParams = if params.is_null() {
                    Default::default()
                } else {
                    serde_json::from_value(params.clone())
                        .map_err(|e| invalid(format!("weld.components: params: {e}")))?
                };
                zp.validate("weld.components")?;
                ops.push(AttrOp::Zip(zp));
            }
            Step::Run { module, params, inputs, pin: None, when: None, .. } if module == "skin.outer" && inputs.is_empty() => {
                // FYM-A14: `diagnose_floor` is read here (attributes only), the rest are the module's params
                let mut v = params.clone();
                let diag = match v.as_object_mut().and_then(|o| o.remove("diagnose_floor")) {
                    None => false,
                    Some(Value::Bool(b)) => b,
                    Some(x) => return Err(invalid(format!("skin.outer: params: diagnose_floor must be true or false, got {x}"))),
                };
                let sp: fymesher_core::skin::SkinParams = if v.is_null() {
                    Default::default()
                } else {
                    serde_json::from_value(v).map_err(|e| invalid(format!("skin.outer: params: {e}")))?
                };
                sp.validate("skin.outer")?;
                ops.push(AttrOp::Skin(sp, diag));
            }
            Step::Run { module, params, inputs, pin: None, when: None, .. } if module == "skin.self_shell" && inputs.is_empty() => {
                let pp = reg().get("skin.self_shell")?.parse_params(params)?;
                ops.push(AttrOp::SelfShell(pp.get::<fymesher_core::self_shell::SelfShellParams>()?.clone()));
            }
            Step::Run { module, params, inputs, pin: None, when: None, .. } if module == "decimate.qem" && inputs.is_empty() => {
                let mut params = params.clone();
                let mask = params.as_object_mut().and_then(|p| p.remove("thin_leaves")).map(leaves::Mask::parse).transpose()?;
                let pair = fymesher_core::attrs::decimate::decimate_params_from_json(&params)?;
                if mask.is_some() && pair.0.controls.is_some() {
                    return Err(invalid("thin_leaves renumbers support vertices; cannot use controls".into()));
                }
                ops.push(AttrOp::Decimate(Box::new(pair), mask));
            }
            Step::Run { id, module, params, inputs, pin: None, when: None } if module == "decimate.qem_vis" => {
                let vis = a12_vis_input(module, inputs, true)?.unwrap_or_default();
                let mut v = a12_params(recipe, id, params)?;
                let ap = match v.as_object_mut().and_then(|o| o.remove("attributes")) {
                    Some(a) => fymesher_core::attrs::decimate::attr_params_from_json("decimate.qem_vis", &a)?,
                    None => Default::default(),
                };
                ap.validate()?;
                let p = fymesher_core::modules::decimate_vis::DECIMATE_QEM_VIS.parse_params(&v)?;
                let qp = p.get::<fymesher_core::modules::decimate_vis::QemVisParams>()?.clone();
                ops.push(AttrOp::DecimateVis(id.clone(), vis, Box::new((qp, ap))));
            }
            Step::Run { module, params, inputs, pin: None, when: None, .. } if module == "uv.unwrap" && inputs.is_empty() => {
                let pp = reg().get("uv.unwrap")?.parse_params(params)?;
                ops.push(AttrOp::Uv(Box::new(pp.get::<fymesher_core::modules::uv::UvModuleParams>()?.clone())));
            }
            Step::Run { module, params, inputs, pin: None, when: None, .. } if module == "remesh.tri" && inputs.is_empty() => {
                let pp = reg().get("remesh.tri")?.parse_params(params)?;
                ops.push(AttrOp::Remesh(Box::new(pp.get::<fymesher_core::modules::remesh::RemeshTriParams>()?.clone())));
            }
            Step::Run { module, params, inputs, pin: None, when: None, .. } if module == "voxel.remesh" && inputs.is_empty() => {
                let pp = reg().get("voxel.remesh")?.parse_params(params)?;
                ops.push(AttrOp::Voxel(Box::new(pp.get::<fymesher_core::modules::voxel::VoxelRemeshParams>()?.clone())));
            }
            Step::Run { module, inputs, pin: None, when: None, .. } if module == "topo.split_pinch" && inputs.is_empty() => {
                ops.push(AttrOp::Pinch);
            }
            Step::Run { id, module, params, inputs, pin: None, when: None } if module == "analysis.visibility" && inputs.is_empty() => {
                let vp: fymesher_core::visibility::VisParams = serde_json::from_value(a12_params(recipe, id, params)?)
                    .map_err(|e| invalid(format!("analysis.visibility: params: {e}")))?;
                ops.push(AttrOp::Vis(id.clone(), Box::new(vp)));
            }
            Step::Run { id, module, params, inputs, pin: None, when: None } if module == "cull.hidden_components" => {
                let vis = a12_vis_input(module, inputs, true)?.unwrap_or_default();
                let cp: fymesher_core::multipart::CullHiddenParams = serde_json::from_value(a12_params(recipe, id, params)?)
                    .map_err(|e| invalid(format!("cull.hidden_components: params: {e}")))?;
                cp.validate("cull.hidden_components")?;
                ops.push(AttrOp::CullHidden(id.clone(), vis, cp));
            }
            Step::Run { id, module, params, inputs, pin: None, when: None } if module == "cull.crumbs" => {
                let vis = a12_vis_input(module, inputs, false)?;
                let cp: fymesher_core::multipart::DropCrumbsParams = serde_json::from_value(a12_params(recipe, id, params)?)
                    .map_err(|e| invalid(format!("cull.crumbs: params: {e}")))?;
                cp.validate("cull.crumbs")?;
                ops.push(AttrOp::Crumbs(id.clone(), vis, cp));
            }
            Step::Run { id, module, params, inputs, pin: None, when: None } if module == "decimate.qem_multipart" => {
                let vis = a12_vis_input(module, inputs, true)?.unwrap_or_default();
                let mut v = a12_params(recipe, id, params)?;
                let ap = match v.as_object_mut().and_then(|o| o.remove("attributes")) {
                    Some(a) => fymesher_core::attrs::decimate::attr_params_from_json("decimate.qem_multipart", &a)?,
                    None => Default::default(),
                };
                ap.validate()?;
                // as on `decimate.qem` (FYM-E1): with attributes the error bound is ON unless the step says `false`
                if let Some(o) = v.as_object_mut() {
                    if matches!(o.get("stall_guard"), None | Some(Value::Null)) {
                        o.insert("stall_guard".into(), json!(true));
                    }
                }
                let qp: fymesher_core::multipart::QemMultipartParams = serde_json::from_value(v)
                    .map_err(|e| invalid(format!("decimate.qem_multipart: params: {e}")))?;
                qp.validate("decimate.qem_multipart")?;
                if qp.controls.is_some() {
                    return Err(invalid("--attributes: decimate.qem_multipart: params: controls are not supported with attributes yet".into()));
                }
                if ap.diagnose_floor {
                    return Err(invalid("--attributes: decimate.qem_multipart: params: attributes.diagnose_floor is a decimate.qem key (FYM-A13 diagnostics run on one mesh)".into()));
                }
                ops.push(AttrOp::Multipart(id.clone(), vis, Box::new((qp, ap))));
            }
            Step::Run { module, .. } => {
                return Err(invalid(format!(
                    "--attributes: not yet supported: step 3 (attributes through '{module}': quad, close and the other modules drop or rebuild corners); only `clean.t210`, `weld.components`, `skin.outer`, `skin.self_shell`, `decimate.qem`, `decimate.qem_vis`, `remesh.tri`, `voxel.remesh`, the multi-part chain (`topo.split_pinch`, `analysis.visibility`, `cull.hidden_components`, `cull.crumbs`, `decimate.qem_multipart`) and `save` steps of the surface carry attributes"
                )))
            }
            _ => {
                return Err(invalid(
                    "--attributes: not yet supported: step 3 (attributes through regions / conditional / bound / pinned steps / non-surface saves); the recipe may only contain `clean.t210` and `decimate.qem` run steps and `save` steps of the surface"
                        .into(),
                ))
            }
        }
    }
    // FYM-IO1: a recipe that loads with `load.weld exact` (e.g. `builtin:decimate`) gets the attribute-preserving
    // exact weld (`attrs::clean::weld_attrs`, tolerance 0: the weld `TriMesh::weld(0.0)` of the plain path, corner
    // tables kept, so UV / normal / material seams stay seams) right after the load. Collapse controls address the
    // loaded vertices, which that weld renumbers: refused together.
    let load_exact = recipe.load.as_ref().is_some_and(|l| matches!(l.weld, Weld::Exact));
    if load_exact
        && ops.iter().any(|o| match o {
            AttrOp::Decimate(b, _) => b.0.controls.is_some(),
            AttrOp::DecimateVis(_, _, b) => b.0.controls.is_some(),
            _ => false,
        })
    {
        return Err(invalid(format!(
            "--attributes: not yet supported: recipe '{}' loads with load.weld exact and passes decimate controls (the weld renumbers the vertices the controls name); use a recipe with load.weld raw",
            recipe.id
        )));
    }
    if saves.is_empty() {
        return Err(invalid("--attributes: nothing to write: give the recipe a `save` step or pass --save PATH".into()));
    }
    let recipe_file = (!a.recipe.starts_with("builtin:")).then(|| Path::new(&a.recipe));
    // FYM-A4 (GLM-R9 F3): the input's own side files (OBJ `mtllib` libraries, `.gltf` external buffers / images) are
    // inputs too: no output, including the stub `.mtl` of an OBJ output, may overwrite them
    let sidecars = fymesher_core::attrs::input_sidecars(&a.input);
    let ins: Vec<&Path> =
        [Some(a.input.as_path()), recipe_file].into_iter().flatten().chain(sidecars.iter().map(PathBuf::as_path)).collect();
    refuse_overwrite(&ins, &a.out)?; // (no run.json check: the --attributes path writes none, FYM-T41)
    let mut targets: Vec<(&str, PathBuf, PathBuf, String)> = Vec::with_capacity(saves.len());
    for rel in &saves {
        let relp = Path::new(rel);
        if relp.is_absolute() || relp.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
            return Err(invalid(format!("save path '{rel}' must be relative and stay inside --out")));
        }
        let ext = relp.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if !matches!(ext.as_str(), "obj" | "glb") {
            return Err(fymesher_core::Error::Format(format!("{ext} (writers: .obj, .glb)")));
        }
        let dest = a.out.join(relp);
        refuse_overwrite(&ins, &dest)?;
        refuse_planted_symlink(&a.out, relp)?;
        fymesher_core::io::check_output_file("output file", &dest)?;
        targets.push((rel, relp.to_path_buf(), dest, ext));
    }
    fymesher_core::io::check_regular_file("input file", &a.input)?;
    let (mut m, mut w) = fymesher_core::attrs::load_attrs(&a.input)
        .map_err(|e| invalid(format!("cannot read '{}': {e}", a.input.display())))?;
    let load_notes = super::say_load_notes();
    fymesher_core::io::validate(&m).map_err(|e| invalid(format!("'{}': {e}", a.input.display())))?;
    let faces_in = m.n_faces();
    let mut positions_welded = false;
    let mut weld_notes: Vec<String> = Vec::new();
    if load_exact {
        weld_said(&mut m, &mut w, &a.input, &mut weld_notes)?;
        positions_welded = true;
    }
    let materials_loaded = w.materials.len();
    let mut materials_written = 0usize;
    let wt_in = fymesher_core::watertight::topo_summary(&m);
    let mut wt = fymesher_core::watertight::WatertightCheck::default();
    let writes_mtl = !w.material.is_empty() && !w.materials.is_empty();
    if writes_mtl {
        for (_, relp, dest, ext) in &targets {
            if ext == "obj" {
                let rel_mtl = relp.with_extension("mtl");
                let dest_mtl = dest.with_extension("mtl");
                if dest_mtl == *dest {
                    return Err(invalid("attributes: the .mtl would overwrite the output file".into()));
                }
                refuse_overwrite(&ins, &dest_mtl)?;
                refuse_planted_symlink(&a.out, &rel_mtl)?;
                fymesher_core::io::check_output_file("output file", &dest_mtl)?;
            }
        }
    }
    let opts = fymesher_core::attrs::SaveOptions { embed_images: !a.link_images };
    type PendingSave = (usize, Option<Vec<u8>>, fymesher_core::TriMesh, fymesher_core::attrs::WedgeAttrs);
    let mut pending_saves: Vec<PendingSave> = Vec::new();
    let mut saved = Vec::new();
    let mut wrote_obj = false;
    let mut write_notes: Vec<String> = Vec::new();
    let mut clean_reports = Vec::new();
    let mut decimate_reports = Vec::new();
    // FYM-BH1 / BH1v: track the final deliverable budget step; check the written mesh against it after all steps run
    let tol = recipe_tol(recipe);
    let mut last_budget_step: Option<(String, usize, String)> = None;
    let mut uv_reports = Vec::new();
    let mut remesh_reports = Vec::new();
    let mut voxel_reports: Vec<Value> = Vec::new();
    // FYM-UV1 / FYM-UV2v: every UV set `uv.unwrap` wrote holds V-up values until a save converts them for its format
    let mut uv_up_sets: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let mut zip_reports: Vec<Value> = Vec::new();
    let mut skin_reports: Vec<Value> = Vec::new();
    let mut self_shell_reports: Vec<Value> = Vec::new();
    // FYM-A12: visibility per producing step id, tagged with the mesh generation it belongs to
    let mut vis_by: VisBy = Default::default();
    let mut mesh_gen: u64 = 0;
    let mut stages: Vec<Value> = Vec::new();
    let mut multipart_reports: Vec<Value> = Vec::new();
    // FYM-FIX328: what a step dropped or changed, on stderr and in the report's `notes`
    let mut said: Vec<String> = weld_notes;
    let weld_once = |m: &mut fymesher_core::TriMesh, w: &mut fymesher_core::attrs::WedgeAttrs, done: &mut bool, said: &mut Vec<String>| -> fymesher_core::Result<()> {
        if !*done {
            weld_said(m, w, &a.input, said)?;
            *done = true;
        }
        Ok(())
    };
    let vis_of = |vis_by: &VisBy,
                  module: &str,
                  id: &str,
                  gen: u64|
     -> fymesher_core::Result<fymesher_core::visibility::Visibility> {
        match vis_by.get(id) {
            Some((g, v)) if *g == gen => Ok(v.clone()),
            Some(_) => Err(invalid(format!("--attributes: {module}: input vis '{id}' is stale (the mesh changed after that step)"))),
            None => Err(invalid(format!("--attributes: {module}: input vis '{id}' names no earlier visibility / cull step"))),
        }
    };
    // one op per recipe step, in order (every other step was refused above)
    for (op, st) in ops.iter().zip(&recipe.steps) {
        let step_id = match st {
            Step::Run { id, .. } => id.as_str(),
            _ => "",
        };
        match op {
            AttrOp::Pinch => {
                weld_once(&mut m, &mut w, &mut positions_welded, &mut said)?;
                fymesher_core::attrs::clean::split_pinch_vertices_attrs(&mut m, &w)?;
            }
            AttrOp::Vis(id, vp) => {
                weld_once(&mut m, &mut w, &mut positions_welded, &mut said)?;
                let ev = fymesher_core::drivers::visibility::visibility_on_mesh(&m, vp, std::time::Instant::now())?;
                vis_by.insert(id.clone(), (mesh_gen, ev.vis));
            }
            AttrOp::CullHidden(id, vin, cp) => {
                weld_once(&mut m, &mut w, &mut positions_welded, &mut said)?;
                let vis = vis_of(&vis_by, "cull.hidden_components", vin, mesh_gen)?;
                let (keep, rep) = fymesher_core::multipart::cull_hidden_mask(&m, &vis, cp)?;
                let drop = fymesher_core::attrs::multipart::drop_report(&m, &w, &keep, rep.dropped_components, rep.components_out);
                let (m2, v2) = fymesher_core::multipart::filter_mesh_and_vis(&m, Some(&vis), &keep);
                w = fymesher_core::attrs::multipart::filter_faces(&w, &keep)?;
                m = m2;
                mesh_gen += 1;
                vis_by.insert(id.clone(), (mesh_gen, v2.expect("vis given")));
                say_step(&mut said, "cull.hidden_components", id, serde_json::to_value(&rep)?);
                stages.push(json!({"step": id, "module": "cull.hidden_components", "faces_after": m.n_faces(), "components_after": rep.components_out}));
                multipart_reports.push(json!({"step": id, "module": "cull.hidden_components", "report": rep, "dropped": drop}));
            }
            AttrOp::Crumbs(id, vin, cp) => {
                weld_once(&mut m, &mut w, &mut positions_welded, &mut said)?;
                let vis = match vin {
                    Some(v) => Some(vis_of(&vis_by, "cull.crumbs", v, mesh_gen)?),
                    None => None,
                };
                let (keep, rep) = fymesher_core::multipart::drop_crumbs_mask(&m, vis.as_ref(), cp)?;
                let drop = fymesher_core::attrs::multipart::drop_report(&m, &w, &keep, rep.dropped_components, rep.components_out);
                let (m2, v2) = fymesher_core::multipart::filter_mesh_and_vis(&m, vis.as_ref(), &keep);
                w = fymesher_core::attrs::multipart::filter_faces(&w, &keep)?;
                m = m2;
                mesh_gen += 1;
                if let Some(v2) = v2 {
                    vis_by.insert(id.clone(), (mesh_gen, v2));
                }
                say_step(&mut said, "cull.crumbs", id, serde_json::to_value(&rep)?);
                stages.push(json!({"step": id, "module": "cull.crumbs", "faces_after": m.n_faces(), "components_after": rep.components_out}));
                multipart_reports.push(json!({"step": id, "module": "cull.crumbs", "report": rep, "dropped": drop}));
            }
            AttrOp::Multipart(id, vin, b) => {
                weld_once(&mut m, &mut w, &mut positions_welded, &mut said)?;
                let vis = vis_of(&vis_by, "decimate.qem_multipart", vin, mesh_gen)?;
                let (m2, w2, rep, arep) =
                    fymesher_core::multipart::decimate_multipart_attrs(std::mem::take(&mut m), &w, &vis, &b.0, &b.1)?;
                if !arep.budget_reached {
                    eprintln!(
                        "decimate.qem_multipart: stopped at {} faces (target {}): {} of {} decimated parts above their share",
                        arep.faces_out, arep.target_faces, arep.components_budget_missed, arep.components_decimated
                    );
                }
                last_budget_step = Some((
                    format!("step {id}"),
                    arep.target_faces,
                    format!("{} of {} decimated parts above their share", arep.components_budget_missed, arep.components_decimated),
                ));
                let parts: std::collections::BTreeMap<&str, usize> = rep.parts.iter().fold(Default::default(), |mut acc, p| {
                    *acc.entry(p.action).or_default() += 1;
                    acc
                });
                if let Some(n) = fymesher_core::router::notes::pinch(rep.pinch_vertices_split) {
                    say(&mut said, n);
                }
                say_step(&mut said, "decimate.qem_multipart", id, serde_json::to_value(&rep)?);
                stages.push(json!({
                    "step": id, "module": "decimate.qem_multipart", "faces_after": m2.n_faces(),
                    "components_after": rep.components_out, "parts": parts,
                    "budget_reached": arep.budget_reached,
                }));
                multipart_reports.push(json!({"step": id, "module": "decimate.qem_multipart", "report": rep, "attributes": arep}));
                m = m2;
                w = w2;
                mesh_gen += 1;
            }
            AttrOp::Decimate(b, mask) => {
                // FYM-WT1v: glTF / multi-body OBJ attribute loads keep seam-split vertex indices (`load.weld = raw`).
                // When no `clean.t210` step ran before `decimate.qem`, exact-weld 3D positions (carrying all per-corner
                // wedge tables untouched) so UV / normal / material seams are protected curves, not open 3D borders.
                if !positions_welded {
                    if b.0.controls.is_none() {
                        weld_said(&mut m, &mut w, &a.input, &mut said)?;
                    }
                    positions_welded = true;
                }
                if let Some(mask) = mask {
                    let split = leaves::Split::new(&m, &w, mask, b.0.target_faces)?;
                    let (m2, w2, report) = split.reduce(&w, &b.0, &b.1)?;
                    last_budget_step = Some(("step decimate.qem".into(), b.0.target_faces, "support above its multipart QEM share".into()));
                    decimate_reports.push(report);
                    m = m2;
                    w = w2;
                    mesh_gen += 1;
                    continue;
                }
                let (m2, w2) = run_decimate_attrs_step(
                    &m,
                    &w,
                    &b.0,
                    &b.1,
                    "step decimate.qem".to_string(),
                    "decimate.qem",
                    step_id,
                    &mut last_budget_step,
                    &mut decimate_reports,
                    &mut said,
                )?;
                m = m2;
                w = w2;
                mesh_gen += 1;
            }
            AttrOp::DecimateVis(id, vin, b) => {
                weld_once(&mut m, &mut w, &mut positions_welded, &mut said)?;
                let vis = vis_of(&vis_by, "decimate.qem_vis", vin, mesh_gen)?;
                let (face_weights, _, _) = fymesher_core::modules::decimate_vis::vis_face_weights(&vis, m.n_faces(), &b.0)?;
                // as on `decimate.qem` (FYM-E1): with attributes the error bound is ON unless the step says `false`
                let stall_guard = match &b.0.stall_guard {
                    None => Some(fymesher_core::decimate::StallGuard::default()),
                    Some(s) => s.resolve(),
                };
                let dp = fymesher_core::modules::decimate_vis::qem_vis_decimate_params(
                    &b.0,
                    face_weights,
                    None,
                    b.0.controls.clone(),
                    stall_guard,
                );
                let (m2, w2) = run_decimate_attrs_step(
                    &m,
                    &w,
                    &dp,
                    &b.1,
                    format!("step {id}"),
                    "decimate.qem_vis",
                    id,
                    &mut last_budget_step,
                    &mut decimate_reports,
                    &mut said,
                )?;
                m = m2;
                w = w2;
                mesh_gen += 1;
            }
            AttrOp::Uv(up) => {
                let o = fymesher_core::uv::unwrap(&m, &up.uv)?;
                if up.set == 0 && !w.uv0.is_empty() && targets.iter().any(|t| fymesher_core::attrs::input_material_samples_uv0(&w, &t.3)) {
                    say(&mut said, format!("uv.unwrap (step {step_id}): UV set 0 replaced, but materials sample their old textures through it: re-bake the textures onto the new UVs"));
                }
                fymesher_core::uv::write_set(&mut w, &o.uv, up.set, fymesher_core::uv::VConvention::Up)?;
                uv_up_sets.insert(up.set);
                uv_reports.push(json!({ "set": up.set, "report": o.report }));
            }
            AttrOp::Remesh(rp) => {
                weld_once(&mut m, &mut w, &mut positions_welded, &mut said)?;
                fymesher_core::io::validate(&m)?;
                let faces_step_in = m.n_faces();
                let m_ref = (!w.is_empty()).then(|| m.clone());
                let resolved_guides = rp.guides.as_ref().map(|gi| gi.guides.clone());
                let r = fymesher_core::drivers::remesh::remesh_budgeted_with_features(
                    std::mem::take(&mut m),
                    &rp.to_budget(),
                    None,
                    || Ok(resolved_guides),
                    &|s| eprintln!("{s}"),
                )?;
                let (mut w2, trep) = match m_ref {
                    Some(ref_mesh) => fymesher_core::attrs::transfer::transfer_attrs(ref_mesh, &w, &r.mesh)?,
                    None => (
                        w.meta_only(),
                        fymesher_core::attrs::transfer::TransferReport {
                            faces_out: r.mesh.n_faces(),
                            ..Default::default()
                        },
                    ),
                };
                // FYM-FIX312: a per-triangle atlas collapses under closest-point transfer (by design): say so
                let (uv_in, uv_out) = (uv_area(&w.uv0), uv_area(&w2.uv0));
                if uv_in > 0.0 && uv_out < 0.5 * uv_in {
                    w2.notes.push(format!(
                        "remesh.tri: the output's UV area is {:.3} of the input's (below 0.5): the atlas did not survive the remesh (charts near the size of a triangle collapse); re-unwrap the output",
                        uv_out / uv_in
                    ));
                }
                say_step(&mut said, "remesh.tri", step_id, json!({ "flattened_parts": r.flattened, "shrunk_parts": r.shrunk }));
                if let Some(t) = rp.target_faces {
                    let why = remesh_miss_why(rp, r.stats.feature_edges_out, &r.mesh);
                    last_budget_step = Some(("step remesh.tri".to_string(), t, why));
                }
                let mut report = json!({
                    "faces_in": faces_step_in,
                    "faces_out": r.mesh.n_faces(),
                    "target_edge": r.target_edge,
                    "budget_runs": r.budget_runs,
                    "stats": r.stats,
                    "transfer": trep,
                });
                // FYM-FIX334: the "more part(s)" note points here
                if !r.shrunk.is_empty() {
                    report["shrunk_parts"] = json!(r.shrunk);
                }
                remesh_reports.push(report);
                stages.push(json!({"module": "remesh.tri", "faces_after": r.mesh.n_faces()}));
                m = r.mesh;
                w = w2;
                mesh_gen += 1;
            }
            AttrOp::Voxel(vp) => {
                weld_once(&mut m, &mut w, &mut positions_welded, &mut said)?;
                fymesher_core::io::validate(&m)?;
                let core_p = vp.to_voxel_params();
                let (m2, rep) = fymesher_core::voxel::voxel_remesh(&m, &core_p)?;
                let parts = fymesher_core::router::notes::voxel_parts(super::part_count(&m), super::part_count(&m2));
                let faces_step_in = m.n_faces();
                let (w2, trep) = fymesher_core::attrs::transfer::transfer_voxel(std::mem::take(&mut m), &w, &m2, &core_p)?;
                if let Some(t) = vp.target_faces {
                    let target = voxel_target(t, vp.oversample);
                    last_budget_step =
                        Some(("step voxel.remesh".to_string(), target, voxel_miss_why(rep.cell_clamped).to_string()));
                }
                say_step(&mut said, "voxel.remesh", step_id, json!({ "cell_clamped": rep.cell_clamped }));
                if let Some(n) = parts {
                    say(&mut said, n);
                }
                if let Some(n) = fymesher_core::router::notes::voxel_shell(step_id, rep.thin_shell_pieces, rep.thin_shell_pieces_solid) {
                    say(&mut said, n);
                }
                let mut vj = serde_json::to_value(&trep)?;
                vj["faces_in"] = json!(faces_step_in);
                vj["faces_out"] = json!(m2.n_faces());
                vj["cell"] = json!(rep.cell);
                vj["cell_clamped"] = json!(rep.cell_clamped);
                voxel_reports.push(vj);
                stages.push(json!({"module": "voxel.remesh", "faces_after": m2.n_faces()}));
                m = m2;
                w = w2;
                mesh_gen += 1;
            }
            AttrOp::Zip(zp) => {
                let (m2, faces, rep) = fymesher_core::zip::zip_components(&m, zp)?;
                w = fymesher_core::zip::carry_attrs(&w, &faces);
                say_step(&mut said, "weld.components", step_id, serde_json::to_value(&rep)?);
                zip_reports.push(serde_json::to_value(&rep)?);
                m = m2;
                mesh_gen += 1;
            }
            AttrOp::Skin(sp, diag) => {
                // FYM-A14: every output triangle is a piece of one input triangle; its wedges are the barycentric mix
                // of that triangle's (attrs::outer); the report gets an `attributes` block
                let floor_in = diag.then(|| fymesher_core::attrs::floor::floor_stats(&m, &w.uv0, 1e-5));
                let o = fymesher_core::attrs::outer::outer_skin_attrs(&m, &w, sp)?;
                let mut sj = serde_json::to_value(&o.report)?;
                sj["attributes"] = serde_json::to_value(&o.attrs_report)?;
                if let Some(fi) = floor_in {
                    sj["floor_in"] = serde_json::to_value(&fi)?;
                    sj["floor_out"] = serde_json::to_value(fymesher_core::attrs::floor::floor_stats(&o.mesh, &o.attrs.uv0, 1e-5))?;
                }
                say_step(&mut said, "skin.outer", step_id, serde_json::to_value(&o.report)?);
                skin_reports.push(sj);
                stages.push(json!({"module": "skin.outer", "faces_after": o.mesh.n_faces(), "components_after": o.report.components_out}));
                m = o.mesh;
                w = o.attrs;
                mesh_gen += 1;
            }
            AttrOp::SelfShell(sp) => {
                let (m2, faces, rep) = fymesher_core::self_shell::self_shell(&m, sp)?;
                w = fymesher_core::zip::carry_attrs(&w, &faces);
                say_step(&mut said, "skin.self_shell", step_id, serde_json::to_value(&rep)?);
                self_shell_reports.push(serde_json::to_value(&rep)?);
                m = m2;
                mesh_gen += 1;
            }
            AttrOp::Clean(cp) => {
                // FYM-FIX328b: the clean's warnings (the retry snapshot) go to stderr and into the notes
                let warned = std::cell::RefCell::new(Vec::new());
                let log = |s: &str| {
                    if s.starts_with("warning: ") {
                        eprintln!("{s}");
                        warned.borrow_mut().push(s.to_string());
                    }
                };
                let (m2, rep, w2) = fymesher_core::attrs::clean::clean_attrs(&m, &w, cp, &log)?;
                said.extend(warned.into_inner());
                let mut cj = json!({ "faces_in": rep.tris_in, "faces_out": m2.n_faces(), "passes": rep.passes.len() });
                if let Some(k) = &rep.keep_closed {
                    cj["keep_closed"] = serde_json::to_value(k)?;
                }
                // FYM-DG3 / FYM-K1: only when an inner part was found (inner_parts keep is the default)
                if let Some(k) = &rep.inner_parts_kept {
                    cj["inner_parts_kept"] = serde_json::to_value(k)?;
                }
                // FYM-A11: the cut's counts, only when the welded input had something to cut (other outputs keep their bytes)
                if let Some(c) = rep.nonmanifold_cut.as_ref().filter(|c| c.nonmanifold_edges_in + c.same_winding_duplicates_dropped > 0) {
                    cj["nonmanifold_cut"] = serde_json::to_value(c)?;
                }
                // FYM-A13: only when the recipe turned `cut_sheets` on
                if let Some(c) = &rep.sheet_cut {
                    cj["sheet_cut"] = serde_json::to_value(c)?;
                }
                if let Some(d) = &rep.parts_dropped {
                    cj["parts_dropped"] = serde_json::to_value(d)?;
                }
                say_step(&mut said, "clean.t210", step_id, serde_json::to_value(&rep)?);
                clean_reports.push(cj);
                stages.push(json!({"module": "clean.t210", "faces_after": m2.n_faces()}));
                m = m2;
                w = w2;
                positions_welded = true;
                mesh_gen += 1;
            }
            AttrOp::Save(i) => {
                wt.merge(&fymesher_core::watertight::watertight_check(&wt_in, &m, false));
                let (_, _, dest, ext) = &targets[*i];
                let flipped_w;
                let w = if !uv_up_sets.is_empty() && ext == "glb" {
                    let mut c = w.clone();
                    for &set in &uv_up_sets {
                        let t = if set == 0 { Some(&mut c.uv0) } else { c.uv_extra.get_mut(set - 1) };
                        if let Some(t) = t {
                            t.iter_mut().for_each(|q| q[1] = 1.0 - q[1]);
                        }
                    }
                    flipped_w = c;
                    &flipped_w
                } else {
                    &w
                };
                materials_written = materials_written.max(fymesher_core::attrs::written_material_count(w, ext));
                if ext == "glb" && !w.is_empty() {
                    let (bytes, n) = fymesher_core::attrs::encode_glb_attrs(dest, &m, w, &opts)?;
                    write_notes.extend(n);
                    pending_saves.push((*i, Some(bytes), fymesher_core::TriMesh::default(), fymesher_core::attrs::WedgeAttrs::default()));
                } else {
                    pending_saves.push((*i, None, m.clone(), w.clone()));
                }
            }
        }
    }
    fymesher_core::progress::create_dir_all_tracked(&a.out)?;
    for (i, glb_bytes, sm, sw) in pending_saves {
        let (rel, _, dest, ext) = &targets[i];
        if let Some(parent) = dest.parent() {
            fymesher_core::progress::create_dir_all_tracked(parent)?;
        }
        if let Some(bytes) = glb_bytes {
            fymesher_core::io::check_output_file("output file", dest)?;
            fymesher_core::io::atomic_write_bytes(dest, &bytes)?;
        } else {
            write_notes.extend(fymesher_core::attrs::save_attrs_with(dest, &sm, Some(&sw), &opts)?);
        }
        if ext == "obj" {
            wrote_obj = true;
        }
        saved.push((*rel).to_string());
    }
    let mut notes = load_notes;
    if !voxel_reports.is_empty() {
        if let Some(n) = fymesher_core::router::notes::voxel_fragments(&wt) {
            eprintln!("note: {n}");
            notes.push(n);
        }
    }
    // FYM-FIX329: what the transfer replaced or synthesized is on stderr, not only in the report
    for n in w.notes.iter().filter(|n| n.starts_with("attrs transfer:") || n.starts_with("voxel.remesh:")) {
        eprintln!("note: {n}");
    }
    notes.extend(w.notes.clone());
    for n in write_notes {
        if !notes.contains(&n) {
            notes.push(n);
        }
    }
    if wrote_obj {
        notes.extend(fymesher_core::attrs::obj_material_renames(&w));
    }
    if wrote_obj && !w.color0.is_empty() {
        notes.push("obj: color0 dropped on OBJ write (Wavefront OBJ has no standard per-corner colour table)".into());
    }
    if wrote_obj && !w.skin.is_empty() {
        notes.push("obj: skin (joints / weights / skeleton / animations) dropped on OBJ write (Wavefront OBJ has no skinning)".into());
    }
    if wrote_obj && w.uv_extra.iter().any(|t| !t.is_empty()) {
        let n = "obj: UV sets above 0 dropped on OBJ write (an OBJ file holds one UV set)";
        eprintln!("note: {n}");
        notes.push(n.into());
    }
    // FYM-FIX328: animations, cameras and nodes of the input's scene that the one mesh does not hold
    let scene_ext = if wrote_obj { "obj" } else { "glb" };
    if let Some(n) = super::uv_cmd::dropped_scene("run", &a.input, &w, scene_ext) {
        eprintln!("note: {n}");
        notes.push(n);
    }
    notes.extend(said);
    // FYM-SK1: what is dropped from a rigged / morphing input is also a one-line warning on stderr
    for n in notes.iter().filter(|n| n.starts_with("gltf: morph targets") || n.starts_with("gltf: skin dropped") || n.starts_with("obj: skin")) {
        eprintln!("warning: {n}");
    }
    let mut j = json!({
        "recipe": recipe.id,
        "attributes": true,
        "input": a.input.display().to_string(),
        "faces_in": faces_in,
        "faces": m.n_faces(),
        "clean": clean_reports,
        "decimate": decimate_reports,
        "uv0": !w.uv0.is_empty(),
        "normal": !w.normal.is_empty(),
        "color0": !w.color0.is_empty(),
        // FYM-T42: the count in the written file(s) (the GLB writer drops materials no face uses any more); the count the
        // input carried is `materials_loaded`
        "materials": materials_written,
        "materials_loaded": materials_loaded,
        "notes": notes,
        "saved": saved,
    });
    // FYM-SK1: only for skinned outputs (unskinned reports keep their bytes)
    if let Some(src) = w.skin_src.as_ref().filter(|_| !w.skin.is_empty()) {
        j["skin"] = json!({"joints": src.n_joints, "influence_sets": src.sets, "animations": src.animations.len()});
    }
    // FYM-UV1: only when a `uv.unwrap` step ran (the default output keeps its bytes)
    if !uv_reports.is_empty() {
        j["uv"] = json!(uv_reports);
    }
    // AGY-FIX289: only when a `remesh.tri` step ran (other recipes keep their bytes)
    if !remesh_reports.is_empty() {
        j["remesh"] = json!(remesh_reports);
    }
    // FYM-INT297: only when a `voxel.remesh` step ran
    if !voxel_reports.is_empty() {
        j["voxel"] = json!(voxel_reports);
    }
    if !zip_reports.is_empty() {
        // FYM-GM1: only when the recipe ran `weld.components` (every other recipe's output keeps its bytes)
        j["weld_components"] = Value::Array(zip_reports);
    }
    if !skin_reports.is_empty() {
        // FYM-GM1b: only when the recipe ran `skin.outer`
        j["skin_outer"] = Value::Array(skin_reports);
    }
    if !self_shell_reports.is_empty() {
        // FYM-GM3: only when the recipe ran `skin.self_shell`
        j["skin_self_shell"] = Value::Array(self_shell_reports);
    }
    if !multipart_reports.is_empty() {
        // FYM-A12: only when the recipe ran the multi-part chain (faces after each stage + each step's report)
        j["stages"] = Value::Array(stages);
        j["multipart"] = Value::Array(multipart_reports);
    }
    super::watertight_post(&mut j, &wt, a.allow_open);
    let budget_misses: Vec<super::budget::Miss> = last_budget_step
        .and_then(|(what, target, why)| super::budget::check(what, m.n_faces(), target, tol, why))
        .into_iter()
        .collect();
    super::budget::post(&mut j, &budget_misses, a.allow_over_budget);
    Ok(j)
}

/// FYM-FIX328: print one note of the `--attributes` run and keep it for the report.
fn say(said: &mut Vec<String>, n: String) {
    eprintln!("note: {n}");
    said.push(n);
}

/// FYM-FIX328: [`step_notes`] for an `--attributes` op, from the op's own stats.
fn say_step(said: &mut Vec<String>, module: &str, step: &str, detail: Value) {
    let r = fymesher_core::module::Report { module: module.into(), detail, ..Default::default() };
    for n in step_notes(step, &r) {
        say(said, n);
    }
}

/// FYM-FIX328: one line for a `parts` block of a step report (`vanished_parts` / `flattened_parts`).
fn parts_line(v: &Value, what: &str) -> Option<String> {
    Some(format!(
        "{} of {} input part(s) {what}, holding {:.1} % of the input surface area",
        v.get("count")?.as_u64()?,
        v.get("input_parts")?.as_u64()?,
        100.0 * v.get("area_share")?.as_f64()?
    ))
}

/// FYM-FIX328: what a step dropped or changed that nothing else puts on stderr (one line each; none: it did not).
fn step_notes(step: &str, r: &fymesher_core::module::Report) -> Vec<String> {
    let d = &r.detail;
    // a module step has its counts; an `--attributes` op hands over its stats as the detail
    let count = |k: &str| r.counts.get(k).copied().or_else(|| d.get(k).and_then(Value::as_i64)).unwrap_or(0);
    let m = r.module.as_str();
    let mut out: Vec<String> = Vec::new();
    match m {
        "clean.t210" => {
            if let Some(p) = d.get("parts_dropped").and_then(|v| serde_json::from_value::<fymesher_core::clean::DroppedParts>(v.clone()).ok()) {
                out.push(p.note());
            }
            if d.pointer("/closed_retry/accepted").and_then(Value::as_bool) == Some(true) {
                out.push("clean: the first result of a closed input was open: the output is the retry with orient_closed".into());
            }
        }
        "cull.hidden_components" | "cull.crumbs" if count("dropped_components") > 0 => {
            out.push(format!("dropped {} of {} parts ({} faces)", count("dropped_components"), count("components_in"), count("dropped_tris")));
        }
        "topo.drop_hidden" if count("faces_dropped") > 0 => {
            out.push(format!("dropped {} of {} faces", count("faces_dropped"), r.faces_in));
        }
        "decimate.qem_multipart" if count("retired_components") > 0 => {
            out.push(format!("retired {} of {} parts ({} faces)", count("retired_components"), count("components_in"), count("retired_tris")));
        }
        "skin.outer" if count("buried_dropped") > 0 => out.push(format!("dropped {} buried part(s)", count("buried_dropped"))),
        "skin.self_shell" => {
            // the hidden ones are already counted in `debris_components_dropped`
            let (debris, hidden) = (count("debris_components_dropped"), count("debris_components_dropped_hidden"));
            if count("faces_removed") > 0 || debris > 0 {
                let share = if hidden > 0 { format!(", of which {hidden} hidden") } else { String::new() };
                out.push(format!("removed {} faces and {debris} debris part(s){share}", count("faces_removed")));
            }
        }
        "weld.components" if count("clipped_faces") > 0 => out.push(format!("clipped {} face(s)", count("clipped_faces"))),
        "decimate.work" => {
            if let Some(n) = d.pointer("/work/confetti_faces_dropped").and_then(Value::as_u64).filter(|&n| n > 0) {
                out.push(format!("dropped {n} face(s) of small components (confetti_faces)"));
            }
        }
        "voxel.remesh" if d.get("cell_clamped").and_then(Value::as_bool) == Some(true) => {
            out.push("the voxel cell was clamped: the budget rule asked for a cell outside 0.25-2 % of the longest box side".into());
        }
        _ => {}
    }
    out.extend(d.get("vanished_parts").and_then(|v| parts_line(v, "disappeared")));
    out.extend(d.get("flattened_parts").and_then(|v| parts_line(v, "came out flat or missing")));
    if let Some(s) = d.get("shrunk_parts").and_then(|v| serde_json::from_value::<Vec<fymesher_core::drivers::remesh::ShrunkPart>>(v.clone()).ok()) {
        out.extend(fymesher_core::drivers::remesh::shrunk_notes(&s));
    }
    let at = if step.is_empty() { String::new() } else { format!(" (step {step})") };
    out.into_iter().map(|n| if n.starts_with("clean:") { format!("{n}{at}") } else { format!("{m}{at}: {n}") }).collect()
}

/// FYM-BH1 / BH1v: the deliverable budget modules in a recipe (`cull.crumbs` reads `target_faces` as a scale, not an
/// output budget). Only the FINAL such step in a recipe determines the deliverable mesh's budget; earlier steps (e.g.
/// 20x-oversampled `voxel.remesh` before `decimate.qem`, or 48k `remesh.tri` before `quad.route_a`) are working copies.
const BUDGETED_MODULES: [&str; 8] = [
    "decimate.qem",
    "decimate.qem_vis",
    "decimate.qem_multipart",
    "decimate.work",
    "remesh.tri",
    "voxel.remesh",
    "quad.route_a",
    "quad.quadriflow",
];

/// FYM-BH1: the relative tolerance of a recipe's step budgets: `budget.tolerance - 1` (a multiplier, default 1.02)
/// when the recipe has a `budget` block, else `budget::DEFAULT_TOL` (10 %).
fn recipe_tol(recipe: &fymesher_core::router::Recipe) -> f64 {
    recipe.budget.as_ref().map_or(super::budget::DEFAULT_TOL, |b| (b.tolerance - 1.0).max(0.0))
}

pub fn run_exec(a: RunArgs) -> fymesher_core::Result<Value> {
    if a.set.len() > bounds::MAX_LIST {
        return Err(invalid(format!(
            "--set given {} times, at most {} (see --help)",
            a.set.len(),
            bounds::MAX_LIST
        )));
    }
    if a.save.len() > bounds::MAX_LIST {
        return Err(invalid(format!(
            "--save given {} times, at most {} (see --help)",
            a.save.len(),
            bounds::MAX_LIST
        )));
    }
    if let Some(what) = out_is_not_a_dir(&a.out) {
        return Err(invalid(format!("run writes a directory: {} {what}", a.out.display())));
    }

    // FYM-FIX318c: a clean step's retry snapshot goes beside the output when the temp directory is in memory
    fymesher_core::scratch_dir::set_output_dir(&a.out);
    let mut recipe = load_recipe(&a.recipe).map_err(single_line_err)?;
    for expr in &a.set {
        apply_set(&mut recipe, expr).map_err(single_line_err)?;
    }
    if let Some(w) = a.weld {
        let mut load = recipe.effective_load();
        load.weld = if w < 0.0 {
            Weld::Raw
        } else if matches!(load.weld, Weld::KeepFaces(_)) {
            Weld::KeepFaces(w)
        } else if w == 0.0 {
            Weld::Exact
        } else {
            Weld::Tol(w)
        };
        recipe.load = Some(load);
    }
    if let Some(prov_str) = &a.provenance {
        let mut load = recipe.effective_load();
        load.provenance = parse_provenance(prov_str)?;
        recipe.load = Some(load);
    }
    for s in &a.save {
        recipe.steps.push(parse_save_arg(s)?);
    }

    if a.attributes {
        if !a.pre.off() {
            // FYM-P5 step 2: the pre-pass clusters positions only; merging cells across UV seams / materials with
            // attribute-extended quadrics (Garland and Heckbert 1998, Hoppe 1999) is not built
            return Err(invalid("--prepass with --attributes: refused: the pre-pass carries positions only (no UVs, normals or materials); run --attributes without --prepass, or --prepass without --attributes".into()));
        }
        return run_attributes_passthrough(&a, &recipe).map_err(single_line_err);
    }
    let r = reg();
    // Statically validate recipe, bindings, params, bounds, views and save paths BEFORE touching inputs/outputs.
    let plan = plan_recipe(&recipe, r).map_err(single_line_err)?;

    // Output overwrite guards: neither `--out`, `run.json`, nor any `Step::Save` file may alias an input or the recipe.
    let recipe_file = (!a.recipe.starts_with("builtin:")).then(|| Path::new(&a.recipe));
    let extra_inputs = plan.extra_input_paths();
    let mut ins: Vec<&Path> = [Some(a.input.as_path()), a.candidate.as_deref(), recipe_file]
        .into_iter()
        .flatten()
        .collect();
    for p in &extra_inputs {
        ins.push(p.as_path());
    }
    refuse_overwrite(&ins, &a.out)?;
    refuse_overwrite(&ins, &a.out.join("run.json"))?;
    refuse_planted_symlink(&a.out, Path::new("run.json"))?;
    for st in &plan.steps {
        if let PlannedStep::Save(ps) = st {
            let dest = a.out.join(&ps.path);
            refuse_overwrite(&ins, &dest)?;
            refuse_planted_symlink(&a.out, Path::new(&ps.path))?;
            let is_dir_writer = matches!(&ps.target, fymesher_core::router::SaveTarget::Artefact { .. })
                && r.writer_for(
                    &dest,
                    &fymesher_core::registry::Writable::Artefact(&fymesher_core::asset::Artefact::default()),
                    ps.writer.as_deref(),
                )
                .is_ok_and(|w| w.extensions().is_empty());
            if is_dir_writer {
                if let Some(what) = out_is_not_a_dir(&dest) {
                    return Err(invalid(format!("quad mode writes a directory: {} {what}", dest.display())));
                }
                for child in plan.quad_lod_dir_writes(ps, &a.out) {
                    refuse_overwrite(&ins, &child)?;
                    if let Some(name) = child.file_name() {
                        refuse_planted_symlink(&a.out, &Path::new(&ps.path).join(name))?;
                    }
                }
            } else if dest.is_dir() {
                return Err(invalid(format!("cannot write '{}': it is a directory", dest.display())));
            }
        }
    }

    // FYM-P5: the shared pre-pass on the loaded input before step 0 (the recipe's own load / weld runs first)
    let pre = &a.pre;
    let pre_fn = |m: &fymesher_core::TriMesh, closed: bool, before_run: &dyn Fn()| -> fymesher_core::Result<(Option<fymesher_core::TriMesh>, Value)> {
        let r = pre.reduce_with_plan(m, 1, closed, Some(before_run))?;
        let (d, rep) = match r {
            Some((d, rep)) => (Some(d), Some(rep)),
            None => (None, None),
        };
        let j = pre.json(&rep, "the recipe ran on the pre-pass result: faces_in and every step report refer to the reduced mesh; watertight_check compares every saved surface with the ORIGINAL input");
        Ok((d, j))
    };
    let pre_dyn: Option<&fymesher_core::router::PrepassFn<'_>> = if pre.off() { None } else { Some(&pre_fn) };
    let summary = run_recipe_on_files_prepass(
        &recipe,
        &a.input,
        a.candidate.as_deref(),
        &a.out,
        r,
        a.explain,
        pre_dyn,
    )
    .map_err(single_line_err)?;

    // FYM-E1: a decimation stopped by its error bound says so on stderr (exit code unchanged)
    for s in &summary.steps {
        let Some(r) = &s.report else { continue };
        for n in step_notes(&s.step, r) {
            eprintln!("note: {n}");
        }
        let st = r.detail.get("stats");
        if st.and_then(|x| x.get("stopped")).and_then(|x| x.as_str()) == Some("error_bound") {
            let target = st.and_then(|x| x.get("target_faces")).and_then(|x| x.as_u64()).unwrap_or(0);
            eprintln!("decimate: stopped at {} faces (target {target}): error bound", r.faces_out);
        }
        // FYM-T42: the multipart decimator reports the same through `detail.report`
        let mp = r.detail.get("report");
        if mp.and_then(|x| x.get("stopped")).and_then(|x| x.as_str()) == Some("error_bound") {
            let target = r.detail.get("params").and_then(|x| x.get("target_faces")).and_then(|x| x.as_u64()).unwrap_or(0);
            let n = mp.and_then(|x| x.get("components_stopped_error_bound")).and_then(|x| x.as_u64()).unwrap_or(0);
            eprintln!("decimate: stopped at {} faces (target {target}): error bound ({n} component(s))", r.faces_out);
        }
    }

    if a.explain {
        if let Some(lines) = &summary.explain {
            for l in lines {
                eprintln!("{l}");
            }
        }
    }

    let writes_geom_only = plan
        .steps
        .iter()
        .any(|st| matches!(st, PlannedStep::Save(ps) if save_target_writes_geom_only(ps)));
    if writes_geom_only {
        super::warn_dropped_attributes(&a.input);
    }

    let mut j = serde_json::to_value(&summary)?;
    for n in &summary.notes {
        eprintln!("note: {n}");
    }
    if let Some(c) = &summary.watertight_check {
        super::watertight_post(&mut j, c, a.allow_open);
    }
    // FYM-BH1 / BH1v: check the final deliverable budget step against the final written surface (`summary.faces_out` for
    // triangle pipelines, or each LOD of `quad.route_a` at `quad::BUDGET_TOL`). Intermediate working-copy steps (such
    // as oversampled `voxel.remesh` before `decimate.qem` or 48k `remesh.tri` before `quad.route_a`) are not checked.
    let tol = recipe_tol(&recipe);
    let mut misses = Vec::new();
    let last_budget_run = plan.steps.iter().rev().find_map(|st| match st {
        PlannedStep::Run(pr) if BUDGETED_MODULES.contains(&pr.module.info().id) => Some(pr),
        _ => None,
    });
    if let Some(pr) = last_budget_run {
        let mod_id = pr.module.info().id;
        if mod_id == "quad.route_a" {
            if let Some(r) = summary.steps.iter().find(|s| s.step == pr.id).and_then(|s| s.report.as_ref()) {
                let lods = r
                    .detail
                    .pointer("/report/lods")
                    .or_else(|| r.detail.get("lods"))
                    .and_then(Value::as_array);
                if let Some(lods) = lods {
                    for l in lods {
                        let (Some(lod), Some(tris), Some(b)) = (
                            l.get("lod").and_then(Value::as_u64),
                            l.get("tris").and_then(Value::as_u64),
                            l.get("budget").and_then(Value::as_u64),
                        ) else {
                            continue;
                        };
                        let why = l
                            .pointer("/budget_miss/reason")
                            .and_then(Value::as_str)
                            .unwrap_or("over_budget")
                            .to_string();
                        misses.extend(super::budget::check(
                            format!("step {} LOD {lod}", pr.id),
                            tris as usize,
                            b as usize,
                            fymesher_core::quad::BUDGET_TOL,
                            why,
                        ));
                    }
                }
            }
        } else if mod_id != "quad.quadriflow" {
            if let Some(raw_target) = pr.params.canonical.get("target_faces").and_then(Value::as_u64) {
                let target = if mod_id == "voxel.remesh" {
                    let ov = pr.params.canonical.get("oversample").and_then(Value::as_f64).unwrap_or(1.0);
                    voxel_target(raw_target as usize, ov)
                } else {
                    raw_target as usize
                };
                let report = summary.steps.iter().find(|s| s.step == pr.id).and_then(|s| s.report.as_ref());
                let mut why = report
                    .map(|r| {
                        if r.detail.get("cell_clamped").and_then(Value::as_bool) == Some(true) {
                            return voxel_miss_why(true).to_string();
                        }
                        super::budget::stop_reason_of(
                            r.detail.get("stats").or_else(|| r.detail.get("report")).or_else(|| r.detail.get("work")),
                            "stalled above the budget",
                        )
                    })
                    .unwrap_or_else(|| "stalled above the budget".to_string());
                // FYM-FIX295: `decimate.qem_multipart` reports the recovery's volume limit in `detail.report`
                if let Some(drift) = super::recovery_drift_why(report.and_then(|r| r.detail.get("report")), summary.faces_out, target) {
                    why = if why == "stalled above the budget" { drift } else { format!("{why}; {drift}") };
                }
                // FYM-FIX319: a final step stopped at the volume bound is reported below
                if report.is_none_or(|r| r.detail.pointer("/stats/volume_floor").is_none()) {
                    misses.extend(super::budget::check(format!("step {}", pr.id), summary.faces_out, target, tol, why));
                }
            }
        }
    }
    // FYM-FIX319: a `decimate.qem` step that stopped at the volume bound is a refusal, whatever the tolerance: the final
    // budget step misses its budget; an earlier (working copy) step is named on stderr only
    for pr in plan.steps.iter().filter_map(|st| match st {
        PlannedStep::Run(pr) if pr.module.info().id == "decimate.qem" => Some(pr),
        _ => None,
    }) {
        let report = summary.steps.iter().find(|s| s.step == pr.id).and_then(|s| s.report.as_ref());
        let Some(r) = report else { continue };
        let Some(why) = super::volume_stop_why(r.detail.get("stats"), &format!("--set {}.allow_volume_loss=true", pr.id)) else {
            continue;
        };
        let target = pr.params.canonical.get("target_faces").and_then(Value::as_u64).unwrap_or(0) as usize;
        if last_budget_run.is_some_and(|l| l.id == pr.id) {
            misses.extend(super::budget::check(format!("step {}", pr.id), summary.faces_out, target, 0.0, why));
        } else {
            eprintln!("note: step {}: {} faces remain (target {target}): {why}", pr.id, r.faces_out);
        }
    }
    super::budget::post(&mut j, &misses, a.allow_over_budget);
    Ok(j)
}

/// Whether a save target writes geometry only (no UVs, normals, materials or textures):
/// - `SaveTarget::Surface` (every single-surface writer in `run` without `--attributes`)
/// - `quad.route_a` (`crates/fymesher-core/src/modules/quad.rs`): `work`, `lod<k>`, `quad_lod_dir`
/// - `quad.quadriflow` (`crates/fymesher-quadriflow/src/lib.rs`): `quadriflow_dir`
/// - `field.cross` (`crates/fymesher-core/src/modules/field.rs`): `field_work`
///
/// Non-mesh artefacts (`field_features`, `field_singularities`, `field_report`) and texture-writing `bake_dir` are
/// excluded so they stay silent.
fn save_target_writes_geom_only(ps: &fymesher_core::router::PlannedSave) -> bool {
    match &ps.target {
        fymesher_core::router::SaveTarget::Surface => true,
        fymesher_core::router::SaveTarget::Artefact { name } => {
            matches!(name.as_str(), "quad_lod_dir" | "quadriflow_dir" | "work" | "field_work")
                || name
                    .strip_prefix("lod")
                    .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
                || matches!(ps.writer.as_deref(), Some("quad.lod_dir" | "quad.quadriflow_dir"))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::save_target_writes_geom_only;
    use fymesher_core::router::{PlannedSave, SaveTarget};

    fn save(target: SaveTarget, writer: Option<&str>) -> PlannedSave {
        PlannedSave {
            label: "s".into(),
            path: "out".into(),
            target,
            writer: writer.map(str::to_string),
        }
    }

    #[test]
    fn fix281b_geom_only_save_targets() {
        assert!(save_target_writes_geom_only(&save(SaveTarget::Surface, None)));
        for name in ["work", "lod0", "lod1", "lod12", "quad_lod_dir", "quadriflow_dir", "field_work"] {
            assert!(
                save_target_writes_geom_only(&save(SaveTarget::Artefact { name: name.into() }, None)),
                "expected artefact:{name} to warn"
            );
        }
        for writer in ["quad.lod_dir", "quad.quadriflow_dir"] {
            assert!(
                save_target_writes_geom_only(&save(SaveTarget::Artefact { name: "custom".into() }, Some(writer))),
                "expected writer {writer} to warn"
            );
        }
        for name in ["field_features", "field_singularities", "field_report", "bake_dir", "lod", "lodx", "other"] {
            assert!(
                !save_target_writes_geom_only(&save(SaveTarget::Artefact { name: name.into() }, None)),
                "expected artefact:{name} to stay silent"
            );
        }
        for target in [
            SaveTarget::Report { step_idx: 0 },
            SaveTarget::Scores { producer_step: 0 },
            SaveTarget::Features { producer_step: 0 },
            SaveTarget::FieldDirs { producer_step: 0 },
        ] {
            assert!(!save_target_writes_geom_only(&save(target, None)));
        }
    }
}

#[cfg(test)]
mod fix328_tests {
    use super::*;

    fn said(module: &str, detail: Value) -> Vec<String> {
        let r = fymesher_core::module::Report { module: module.into(), faces_in: 100, detail, ..Default::default() };
        step_notes("s", &r)
    }

    #[test]
    fn fix328_every_step_that_drops_or_changes_says_so_and_a_clean_run_says_nothing() {
        let part = json!({"input_parts": 4, "count": 1, "area_share": 0.25});
        let clean = json!({"parts_dropped": {"parts_in": 2, "parts_kept": 1, "dropped": 1, "small": 1, "max_faces": 64},
                           "closed_retry": {"accepted": true}});
        let cases: Vec<(&str, Value, Vec<&str>)> = vec![
            ("clean.t210", clean, vec!["clean: dropped 1 of 2 parts (1 small component of at most 64 triangles); the output keeps 1 part (step s)",
                "clean: the first result of a closed input was open: the output is the retry with orient_closed (step s)"]),
            ("cull.hidden_components", json!({"dropped_components": 2, "components_in": 5, "dropped_tris": 24}), vec!["cull.hidden_components (step s): dropped 2 of 5 parts (24 faces)"]),
            ("cull.crumbs", json!({"dropped_components": 1, "components_in": 3, "dropped_tris": 12}), vec!["cull.crumbs (step s): dropped 1 of 3 parts (12 faces)"]),
            ("topo.drop_hidden", json!({"faces_dropped": 7}), vec!["topo.drop_hidden (step s): dropped 7 of 100 faces"]),
            ("decimate.qem_multipart", json!({"retired_components": 1, "components_in": 3, "retired_tris": 12}), vec!["decimate.qem_multipart (step s): retired 1 of 3 parts (12 faces)"]),
            ("skin.outer", json!({"buried_dropped": 2}), vec!["skin.outer (step s): dropped 2 buried part(s)"]),
            ("skin.self_shell", json!({"faces_removed": 9, "debris_components_dropped": 1}), vec!["skin.self_shell (step s): removed 9 faces and 1 debris part(s)"]),
            ("weld.components", json!({"clipped_faces": 3}), vec!["weld.components (step s): clipped 3 face(s)"]),
            ("decimate.work", json!({"work": {"confetti_faces_dropped": 4}}), vec!["decimate.work (step s): dropped 4 face(s) of small components (confetti_faces)"]),
            ("voxel.remesh", json!({"cell_clamped": true}), vec!["voxel.remesh (step s): the voxel cell was clamped: the budget rule asked for a cell outside 0.25-2 % of the longest box side"]),
            ("remesh.tri", json!({"flattened_parts": part.clone()}),
                vec!["remesh.tri (step s): 1 of 4 input part(s) came out flat or missing, holding 25.0 % of the input surface area"]),
            ("decimate.qem", json!({"vanished_parts": part}), vec!["decimate.qem (step s): 1 of 4 input part(s) disappeared, holding 25.0 % of the input surface area"]),
        ];
        for (module, detail, want) in cases {
            assert_eq!(said(module, detail), want, "{module}");
        }
        for m in ["clean.t210", "cull.crumbs", "topo.drop_hidden", "skin.outer", "skin.self_shell", "voxel.remesh", "remesh.tri", "decimate.qem"] {
            let zero = json!({"dropped_components": 0, "faces_dropped": 0, "buried_dropped": 0, "faces_removed": 0, "cell_clamped": false, "flattened_parts": null});
            assert!(said(m, zero).is_empty(), "{m}");
        }
    }

    #[test]
    fn fix328b_hidden_debris_parts_are_a_share_of_the_total_not_added_to_it() {
        for (hidden, suffix) in [(3, ", of which 3 hidden"), (0, "")] {
            let rep = fymesher_core::self_shell::SelfShellReport {
                faces_removed: 9,
                debris_components_dropped: 3,
                debris_components_dropped_hidden: hidden,
                ..Default::default()
            };
            let want = format!("skin.self_shell (step s): removed 9 faces and 3 debris part(s){suffix}");
            assert_eq!(said("skin.self_shell", serde_json::to_value(&rep).unwrap()), vec![want]);
        }
    }
}
