//! `quad.route_a` and `quad.lod_dir`: permissive route-A multi-LOD quad / quad-dominant remesher
//! (`drivers::quad::run_route_a`, legacy `fymesher quad` / `fymesher remesh --mode quad|quad-dominant`) and its LOD
//! directory writer (`Writable::Artefact`, `extensions = &[]`).
//!
//! Route B (`fymesher-quadwild`) is PARKED (owner W2) and is intentionally not wrapped as a router module.

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::asset::{canonical_json, Analysis, AnalysisKind, Artefact, RefName, Surface};
use crate::bounds::{check_faces, check_params, reject_unknown_fields, MAX_ITERATIONS, MAX_LODS};
use crate::drivers::quad::{run_route_a, run_route_a_with_high_ref, run_route_a_with_work_ref};
use crate::features::FeatureSet;
use crate::io::GLTF_MAX_VERTICES;
use crate::mesh::TriMesh;
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, InputSlot, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx, SlotScope,
};
use crate::modules::field::validate_inner_field_params;
use crate::modules::remesh::GuidesInput;
use crate::quad::cleanup::WalkGuard;
use crate::quad::guided::GuideCheck;
use crate::quad::poly::PolyMesh;
use crate::quad::{ExternalField, QuadParams, RouteA};
use crate::registry::{Registry, Writable, Writer};
use crate::{Error, Guides, Result};

// ------------------------------------------------------------------------------------------------ zero-copy bundle

struct WeakLodBundle {
    lods: Vec<Weak<PolyMesh>>,
    work: Option<Weak<TriMesh>>,
    checks: Arc<Vec<(usize, GuideCheck)>>,
}

impl WeakLodBundle {
    fn is_alive(&self) -> bool {
        self.lods.iter().all(|w| w.strong_count() > 0)
            && self.work.as_ref().is_none_or(|w| w.strong_count() > 0)
    }
}

static NEXT_BUNDLE_ID: AtomicU64 = AtomicU64::new(1);

fn bundle_table() -> &'static Mutex<BTreeMap<u64, WeakLodBundle>> {
    static TABLE: OnceLock<Mutex<BTreeMap<u64, WeakLodBundle>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn register_weak_bundle(
    lods: &[Arc<PolyMesh>],
    work: Option<&Arc<TriMesh>>,
    checks: Arc<Vec<(usize, GuideCheck)>>,
) -> u64 {
    let id = NEXT_BUNDLE_ID.fetch_add(1, Ordering::Relaxed);
    let entry = WeakLodBundle {
        lods: lods.iter().map(Arc::downgrade).collect(),
        work: work.map(Arc::downgrade),
        checks,
    };
    if let Ok(mut map) = bundle_table().lock() {
        map.retain(|_, b| b.is_alive());
        map.insert(id, entry);
    }
    id
}

pub(crate) type UpgradedBundle = (Vec<Arc<PolyMesh>>, Option<Arc<TriMesh>>, Arc<Vec<(usize, GuideCheck)>>);

pub(crate) fn upgrade_weak_bundle(id: u64) -> Option<UpgradedBundle> {
    let mut map = bundle_table().lock().ok()?;
    map.retain(|_, b| b.is_alive());
    let b = map.get(&id)?;
    let mut lods = Vec::with_capacity(b.lods.len());
    for w in &b.lods {
        lods.push(w.upgrade()?);
    }
    let work = match &b.work {
        Some(w) => Some(w.upgrade()?),
        None => None,
    };
    Some((lods, work, Arc::clone(&b.checks)))
}

// ------------------------------------------------------------------------------------------------ quad.route_a

fn def_budgets() -> Vec<usize> {
    vec![400]
}

/// Parameters for [`QuadRouteA`] (`quad.route_a`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct QuadRouteAParams {
    /// Triangle budgets per LOD (`1..=16` entries, each `>= 1`; a quad counts as 2 triangles).
    #[serde(default = "def_budgets")]
    pub budgets: Vec<usize>,
    /// Route-A pipeline parameters (`QuadParams`).
    #[serde(flatten)]
    pub quad: QuadParams,
    /// Optional guides (inline [`Guides`] JSON object or regular-file path string).
    pub guides: Option<GuidesInput>,
    /// Bind an optional `guides` (`AnalysisKind::Guides`) input slot from an earlier step (lane L6c).
    pub use_guides_slot: bool,
    /// Optional regular-file path to a pre-built working copy (`work_v01.glb` / `.obj`; legacy `quad --work`).
    pub work_mesh: Option<String>,
    /// Read a pinned reference surface `"work"` (`"ref": "work"` on an earlier step) as the working copy instead of
    /// running internal pre-decimation + S1b.
    pub use_work_ref: bool,
    /// Optional pinned reference surface name (`"source"` or `"high"`) used as the Hoppe refit / untangle HIGH target
    /// while the current main surface is used to build the working copy (honouring `work_mode` and S1c `close`).
    pub high_ref: Option<String>,
    /// Bind an upstream `field` (`AnalysisKind::CrossField`) and optional `features` (`AnalysisKind::Features`) slot on
    /// the current main surface instead of re-solving the cross field internally when the working copy face count matches.
    pub use_field_slot: bool,
}

impl Default for QuadRouteAParams {
    fn default() -> Self {
        QuadRouteAParams {
            budgets: def_budgets(),
            quad: QuadParams::default(),
            guides: None,
            use_guides_slot: false,
            work_mesh: None,
            use_work_ref: false,
            high_ref: None,
            use_field_slot: false,
        }
    }
}

/// Route-A multi-LOD quad / quad-dominant remesher (`drivers::quad::run_route_a`).
pub struct QuadRouteA;

/// Registered instance of [`QuadRouteA`].
pub static QUAD_ROUTE_A: QuadRouteA = QuadRouteA;

static INFO: ModuleInfo = ModuleInfo {
    id: "quad.route_a",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::SurfaceOnly,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Heavy,
    timeout_s: None,
    weights: None,
    summary: "Route-A multi-LOD quad remesher: working copy, 4-RoSy field, IM position field, flow, extraction and Hoppe refit",
    catalogue: &["Q01", "Q02", "S15", "V01"],
    bytes_per_tri: 320.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "budgets", ty: "Vec<usize>", default: "[400]", doc: "triangle budgets per LOD (1..=16 entries, each >= 1)" },
    ParamDoc { name: "mode", ty: "QuadMode", default: "\"quad-dominant\"", doc: "output polygon mode: quad | quad-dominant" },
    ParamDoc { name: "predecimate", ty: "usize", default: "200000", doc: "initial QEM face target before working copy" },
    ParamDoc { name: "work_faces_min", ty: "usize", default: "16000", doc: "minimum working-copy face target" },
    ParamDoc { name: "work_faces_per_budget", ty: "f64", default: "8.0", doc: "working-copy faces per LOD0 budget triangle (>= 0)" },
    ParamDoc { name: "work_mode", ty: "str", default: "\"s1b\"", doc: "working-copy mode: s1b | qem | as_is" },
    ParamDoc { name: "feature_angle", ty: "f64", default: "35.0", doc: "dihedral crease angle in degrees (0..=180)" },
    ParamDoc { name: "thin_rounds", ty: "usize", default: "8", doc: "feature band-thinning rounds (0..=1000)" },
    ParamDoc { name: "relax_iters", ty: "usize", default: "3", doc: "quad cleanup tangential relaxation passes (0..=1000)" },
    ParamDoc { name: "refit_enabled", ty: "bool", default: "true", doc: "Hoppe sparse refit of each LOD to the HIGH" },
    ParamDoc { name: "integer_solver", ty: "IntegerSolver", default: "\"greedy\"", doc: "downstream integer solver: greedy (default, byte-identical legacy) | flow (balanced max-flow + flip fix + Eq. 9 Cholesky + pure-quad cleanup)" },
    ParamDoc { name: "flow", ty: "FlowParams", default: "{...}", doc: "parameters for integer_solver=\"flow\" (seed, max_cap_steps 1..=64, max_subdiv_steps 0..=64, flip_fix_iters 0..=1000, pos_solve_fixed, pos_solve_dynamic, pos_anchor_weight (0,1e6], fill_holes, max_hole_edges 0..=64, valence_cleanup, valence_iters 0..=1000, target_subdiv_rel 0..=10, allow_component_split: keep a flow extraction that splits a connected input into more components; default false = bridge pinch-split necks with a manifold 4-quad collar and fall back to greedy if a split remains)" },
    ParamDoc { name: "guides", ty: "Option<Guides|str>", default: "null", doc: "optional guides path string or inline Guides object" },
    ParamDoc { name: "use_guides_slot", ty: "bool", default: "false", doc: "declare an optional AnalysisKind::Guides input slot (lane L6c)" },
    ParamDoc { name: "work_mesh", ty: "Option<str>", default: "null", doc: "optional external working-copy mesh file path (legacy --work)" },
    ParamDoc { name: "use_work_ref", ty: "bool", default: "false", doc: "read pinned reference surface 'work' as the working copy" },
    ParamDoc { name: "high_ref", ty: "Option<str>", default: "null", doc: "pinned reference surface ('source' | 'high') used as Hoppe refit HIGH target" },
    ParamDoc { name: "use_field_slot", ty: "bool", default: "false", doc: "consume upstream AnalysisKind::CrossField (+ optional Features) from Main" },
];

fn ensure_flow_fields(v: &mut Value) {
    if let Some(obj) = v.as_object_mut() {
        obj.entry("integer_solver".to_string())
            .or_insert_with(|| serde_json::to_value(crate::quad::IntegerSolver::default()).unwrap_or(Value::Null));
        obj.entry("flow".to_string())
            .or_insert_with(|| serde_json::to_value(crate::quad::flow::FlowParams::default()).unwrap_or(Value::Null));
    }
}

fn validate_work_mesh_path(raw: &str) -> Result<()> {
    if raw.is_empty() {
        return Err(Error::Invalid("quad.route_a: params: work_mesh path must not be empty".into()));
    }
    let p = Path::new(raw);
    crate::io::check_regular_file("work_mesh", p).map_err(|e| match e {
        Error::Invalid(m) => Error::Invalid(format!("quad.route_a: params: {m}")),
        other => Error::Invalid(format!("quad.route_a: params: {other}")),
    })?;
    Registry::builtin()
        .loader_for(p)
        .map_err(|e| Error::Invalid(format!("quad.route_a: params: work_mesh: {e}")))?;
    Ok(())
}

fn validate_quad_route_a(p: &QuadRouteAParams) -> Result<()> {
    let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{}: params: {f} {msg}", INFO.id)));
    if p.budgets.is_empty() || p.budgets.contains(&0) {
        return bad("budgets", "must contain at least 1 budget and every budget must be >= 1");
    }
    if p.budgets.len() > MAX_LODS {
        return Err(Error::Invalid(format!(
            "{}: params: budgets has {} LODs, at most {MAX_LODS} (each is a full LOD run)",
            INFO.id,
            p.budgets.len()
        )));
    }
    for &b in &p.budgets {
        if b > GLTF_MAX_VERTICES {
            return Err(Error::Invalid(format!(
                "{}: params: budget {b} exceeds the maximum {GLTF_MAX_VERTICES}",
                INFO.id
            )));
        }
    }

    let q = &p.quad;
    if !matches!(q.work_mode.as_str(), "s1b" | "qem" | "as_is") {
        return Err(Error::Invalid(format!(
            "{}: params: work_mode '{}': expected s1b | qem | as_is",
            INFO.id, q.work_mode
        )));
    }
    if let Some(hr) = &p.high_ref {
        if !matches!(hr.as_str(), "source" | "high") {
            return Err(Error::Invalid(format!(
                "{}: params: high_ref '{}': expected source | high",
                INFO.id, hr
            )));
        }
    }
    if !matches!(q.close.mode.as_str(), "off" | "auto" | "always") {
        return Err(Error::Invalid(format!(
            "{}: params: close.mode '{}': expected off | auto | always",
            INFO.id, q.close.mode
        )));
    }
    if !matches!(q.guide.symmetry_mode.as_str(), "seam" | "half") {
        return Err(Error::Invalid(format!(
            "{}: params: guide.symmetry_mode '{}': expected seam | half",
            INFO.id, q.guide.symmetry_mode
        )));
    }

    for (name, deg) in [
        ("feature_angle", q.feature_angle),
        ("ridge_angle", q.ridge_angle),
        ("extract.pair_fold_deg", q.extract.pair_fold_deg),
        ("refit.crease_deg", q.refit.crease_deg),
        ("caps.crease_deg", q.caps.crease_deg),
        ("caps.planar_deg", q.caps.planar_deg),
        ("guide.rim_guard_deg", q.guide.rim_guard_deg),
        ("work.crease_deg", q.work.crease_deg),
        ("work.min_angle_deg", q.work.min_angle_deg),
        ("work.zone_fold_deg", q.work.zone_fold_deg),
        ("work.zone_cone_deg", q.work.zone_cone_deg),
        ("work.fair_params.fold_deg", q.work.fair_params.fold_deg),
        ("work.fair_params.cone_deg", q.work.fair_params.cone_deg),
        ("work.fair_params.corner_turn_deg", q.work.fair_params.corner_turn_deg),
        ("work.fair_params.sliver_deg", q.work.fair_params.sliver_deg),
    ] {
        if !(deg.is_finite() && (0.0..=180.0).contains(&deg)) {
            return bad(name, "must be finite and in 0..=180");
        }
    }
    if !(q.sizing.curv_angle_deg.is_finite() && q.sizing.curv_angle_deg > 0.0 && q.sizing.curv_angle_deg <= 180.0) {
        return bad("sizing.curv_angle_deg", "must be finite and in (0, 180]");
    }

    for (name, x) in [
        ("work_faces_per_budget", q.work_faces_per_budget),
        ("feature_min_extent_rel", q.feature_min_extent_rel),
        ("parallel_snap_rel", q.parallel_snap_rel),
        ("ridge_min_extent_rel", q.ridge_min_extent_rel),
        ("weld_guard", q.weld_guard.unwrap_or(0.0)),
        ("work.min_edge_rel", q.work.min_edge_rel),
        ("refit.spring", q.refit.spring),
        ("refit.spring_decay", q.refit.spring_decay),
        ("refit.max_dist_rel", q.refit.max_dist_rel),
        ("refit.max_move_rel", q.refit.max_move_rel),
        ("refit.crease_weight", q.refit.crease_weight),
        ("refit.crease_max_dist_rel", q.refit.crease_max_dist_rel),
        ("close.tris_per_handle", q.close.tris_per_handle),
        ("close.noise_quad_edges", q.close.noise_quad_edges),
        ("close.noise_min_cell_ratio", q.close.noise_min_cell_ratio),
        ("close.skin_max_area_ratio", q.close.skin_max_area_ratio),
        ("close.project_cells", q.close.project_cells),
        ("caps.round_tol", q.caps.round_tol),
        ("caps.max_growth", q.caps.max_growth),
        ("sizing.thin_rel", q.sizing.thin_rel),
        ("sizing.spread_grad", q.sizing.spread_grad),
        ("guide.path_weight", q.guide.path_weight),
        ("guide.clip_snap_rel", q.guide.clip_snap_rel),
        ("guide.ladder_gap_weight", q.guide.ladder_gap_weight),
        ("guide.symmetry_max_asym_rel", q.guide.symmetry_max_asym_rel),
        ("guide.lock_share_max", q.guide.lock_share_max),
        ("guide.crossing_max_rel", q.guide.crossing_max_rel),
    ] {
        if !(x.is_finite() && x >= 0.0) {
            return bad(name, "must be finite and >= 0");
        }
    }

    for (name, x) in [
        ("ladder_window", q.ladder_window),
        ("close.cell_rel", q.close.cell_rel),
        ("sizing.min_density", q.sizing.min_density),
        ("sizing.flat_density", q.sizing.flat_density),
        ("sizing.feature_density", q.sizing.feature_density),
        ("guide.extra_loop_spacing_rel", q.guide.extra_loop_spacing_rel),
        ("guide.resample_rel", q.guide.resample_rel),
        ("guide.check_tol_rel", q.guide.check_tol_rel),
        ("guide.align_window_rel", q.guide.align_window_rel),
    ] {
        if !(x.is_finite() && x > 0.0) {
            return bad(name, "must be finite and > 0");
        }
    }
    if !(q.sizing.max_density.is_finite() && q.sizing.max_density >= q.sizing.min_density) {
        return bad("sizing.max_density", "must be finite and >= sizing.min_density");
    }
    if !(q.caps.inner_rel.is_finite() && q.caps.inner_rel > 0.0 && q.caps.inner_rel <= 1.0) {
        return bad("caps.inner_rel", "must be finite and in (0, 1]");
    }
    if !(q.overshoot.is_finite() && q.overshoot > -1.0) {
        return bad("overshoot", "must be finite and > -1");
    }
    if !(q.extract.pair_min_quality.is_finite() && (0.0..=1.0).contains(&q.extract.pair_min_quality)) {
        return bad("extract.pair_min_quality", "must be finite and in 0..=1");
    }
    for (name, x) in [
        ("refit.normal_min", q.refit.normal_min),
        ("close.project_normal_min", q.close.project_normal_min),
    ] {
        if !(x.is_finite() && (-1.0..=1.0).contains(&x)) {
            return bad(name, "must be finite and in -1..=1");
        }
    }
    for (name, x) in [
        ("work.crease_weight", q.work.crease_weight),
        ("work.max_shift_rel", q.work.max_shift_rel),
        ("work.fair_params.lambda", q.work.fair_params.lambda),
        ("work.fair_params.fold_weight", q.work.fair_params.fold_weight),
        ("work.fair_params.sliver_area_rel", q.work.fair_params.sliver_area_rel),
        ("work.fair_params.max_shift", q.work.fair_params.max_shift),
        ("sizing.spread_decay", q.sizing.spread_decay),
        ("guide.ladder_gcost_cap", q.guide.ladder_gcost_cap),
    ] {
        if !x.is_finite() {
            return bad(name, "must be finite");
        }
    }
    if q.work.zone_rings > MAX_ITERATIONS as i64 {
        return Err(Error::Invalid(format!(
            "{}: params: work.zone_rings {} is above the maximum {MAX_ITERATIONS}",
            INFO.id, q.work.zone_rings
        )));
    }
    for wg in &q.walk_guards {
        if !(wg.min_quality.is_finite() && (0.0..=1.0).contains(&wg.min_quality)) {
            return bad("walk_guards.min_quality", "must be finite and in 0..=1");
        }
        if !(wg.max_fold_deg.is_finite() && (0.0..=180.0).contains(&wg.max_fold_deg)) {
            return bad("walk_guards.max_fold_deg", "must be finite and in 0..=180");
        }
    }

    validate_inner_field_params(INFO.id, "field.", &q.field)?;
    crate::quad::validate_flow_params(&format!("{}: params", INFO.id), &q.flow)?;
    check_params(&format!("{}: params", INFO.id), q)?;

    if p.use_guides_slot && p.guides.is_some() {
        return bad("use_guides_slot", "cannot combine inline/file `guides` with `use_guides_slot: true`");
    }
    if p.use_work_ref && p.work_mesh.is_some() {
        return bad("use_work_ref", "cannot combine `work_mesh` with `use_work_ref: true`");
    }
    if p.high_ref.is_some() && (p.use_work_ref || p.work_mesh.is_some()) {
        return bad("high_ref", "cannot combine `high_ref` with `use_work_ref` or `work_mesh`");
    }
    if p.use_field_slot && (p.use_work_ref || p.work_mesh.is_some()) {
        return bad("use_field_slot", "cannot combine `use_field_slot` with `use_work_ref` or `work_mesh`");
    }
    if let Some(wm) = &p.work_mesh {
        validate_work_mesh_path(wm)?;
    }
    Ok(())
}

impl Module for QuadRouteA {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        let mut v = serde_json::to_value(QuadRouteAParams::default()).unwrap_or_else(|_| json!({}));
        ensure_flow_fields(&mut v);
        canonical_json(&v)
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        if !v.is_null() {
            crate::quad::check_renamed_flow_keys(&format!("{}: params", INFO.id), v)?;
            let mut filtered = v.clone();
            if let Some(obj) = filtered.as_object_mut() {
                if obj.contains_key("guides") {
                    obj.insert("guides".to_string(), Value::Null);
                }
                // FYM-Q3: opt-in timing block; not in default_params so the default canonical params (and their hash)
                // stay as they were
                obj.remove("timing");
                obj.remove("pole_ops");
                obj.remove("ladder_closest");
                // FYM-G1q: opt-in key, skipped from the default params while false (same reason)
                if let Some(Value::Object(g)) = obj.get_mut("guide") {
                    g.remove("align_integer");
                }
                // FYM-Q4 (FYM-I13) / FYM-Q8v: keys skipped from the default params at their defaults
                // (same reason); a typo is still refused by `parse_typed` / `reject_unknown_fields` below
                if let Some(Value::Object(c)) = obj.get_mut("close") {
                    c.remove("noise_quad_edges");
                    c.remove("noise_min_cell_ratio");
                    c.remove("skin_max_area_ratio");
                }
                if let Some(Value::Object(e)) = obj.get_mut("extract") {
                    e.remove("oriented_if_inverted");
                    e.remove("oriented_closed");
                }
                if let Some(Value::Array(wgs)) = obj.get("walk_guards") {
                    let wg_schema = serde_json::to_value(WalkGuard::default()).unwrap_or_else(|_| json!({}));
                    for item in wgs {
                        reject_unknown_fields(INFO.id, item, &wg_schema)?;
                    }
                }
            }
            reject_unknown_fields(INFO.id, &filtered, &self.default_params())?;
        }
        let mut p = parse_typed::<QuadRouteAParams>(INFO.id, v)?;
        validate_quad_route_a(p.get::<QuadRouteAParams>()?)?;
        ensure_flow_fields(&mut p.canonical);
        p.canonical = canonical_json(&p.canonical);
        Ok(p)
    }

    fn inputs(&self, p: &Params) -> Vec<InputSlot> {
        let mut slots = Vec::new();
        if let Ok(qp) = p.get::<QuadRouteAParams>() {
            if qp.use_guides_slot {
                slots.push(InputSlot {
                    name: "guides",
                    kind: AnalysisKind::Guides,
                    scope: SlotScope::Main,
                    required: false,
                });
            }
            if qp.use_work_ref {
                slots.push(InputSlot {
                    name: "work",
                    kind: AnalysisKind::Topology,
                    scope: SlotScope::Ref("work"),
                    required: true,
                });
            }
            if let Some(hr) = qp.high_ref.as_deref() {
                let ref_static: &'static str = if hr == "source" { "source" } else { "high" };
                slots.push(InputSlot {
                    name: "high",
                    kind: AnalysisKind::Topology,
                    scope: SlotScope::Ref(ref_static),
                    required: true,
                });
            }
            if qp.use_field_slot {
                slots.push(InputSlot {
                    name: "field",
                    kind: AnalysisKind::CrossField,
                    scope: SlotScope::Main,
                    required: true,
                });
                slots.push(InputSlot {
                    name: "features",
                    kind: AnalysisKind::Features,
                    scope: SlotScope::Main,
                    required: false,
                });
            }
        }
        slots
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let t0 = Instant::now();
        let qp_mod = p.get::<QuadRouteAParams>()?;
        let (faces_in, verts_in) = {
            let m_ref = cx.asset.tri()?;
            crate::io::validate(m_ref)?;
            let n_in = m_ref.n_faces();
            let n_v = m_ref.n_verts();
            // Input-dependent budget bounds right after load and before any quad work.
            for &b in &qp_mod.budgets {
                check_faces("--budgets", b, n_in)?;
            }
            (n_in, n_v)
        };

        let resolved_guides: Option<Guides> = if let Some(gi) = &qp_mod.guides {
            Some(gi.guides.clone())
        } else {
            match cx.inputs.get("guides") {
                Some(Analysis::Guides(g)) => Some((**g).clone()),
                _ => None,
            }
        };

        let has_external_work = qp_mod.work_mesh.is_some() || qp_mod.use_work_ref;
        let ext_work: Option<TriMesh> = if let Some(wm_path) = &qp_mod.work_mesh {
            Some(crate::io::load_checked(Path::new(wm_path), cx.reg)?)
        } else {
            None
        };
        if qp_mod.use_work_ref {
            let surf = cx.asset.reference(&RefName("work".to_string()))?;
            crate::io::validate(surf.tri()?)?;
        }
        if let Some(hr) = &qp_mod.high_ref {
            let surf = cx.asset.reference(&RefName(hr.clone()))?;
            crate::io::validate(surf.tri()?)?;
        }

        let mut warnings = Vec::new();
        let mut qp = qp_mod.quad.clone();
        qp.guides = resolved_guides;
        let mut expected_field_faces: Option<usize> = None;
        if qp_mod.use_field_slot {
            let Analysis::CrossField(cf) = cx.inputs.require("field")? else {
                return Err(Error::Recipe(format!("{}: input 'field' must be CrossField", INFO.id)));
            };
            let dirs = cf.directions();
            expected_field_faces = Some(dirs.len());
            let ext_fs: Option<FeatureSet> = match cx.inputs.get("features") {
                Some(Analysis::Features(fs)) => Some((**fs).clone()),
                _ => cx
                    .asset
                    .artefact("field_features")
                    .and_then(|a| a.json.as_ref())
                    .and_then(|j| j.get("edges"))
                    .and_then(|e| e.as_array())
                    .map(|arr| {
                        let mut fs = FeatureSet::default();
                        for pair in arr {
                            if let Some(p) = pair.as_array() {
                                if let (Some(a), Some(b)) = (p.first().and_then(|x| x.as_u64()), p.get(1).and_then(|x| x.as_u64())) {
                                    let (u, v) = (a as u32, b as u32);
                                    if (u as usize) < verts_in && (v as usize) < verts_in {
                                        fs.edges.insert(if u < v { (u, v) } else { (v, u) });
                                    }
                                }
                            }
                        }
                        fs.classify(verts_in);
                        fs
                    }),
            };
            qp.external_field = Some(ExternalField { dirs, features: ext_fs });
        }
        let input_path = cx
            .asset
            .input
            .as_ref()
            .map(|i| i.path.to_string_lossy().into_owned())
            .unwrap_or_default();

        // N2 ownership: take main surface without cloning when unpinned, drop it before replacing with LOD0.
        let main_mesh = std::mem::take(cx.asset.tri_mut()?);
        let out = if qp_mod.use_work_ref {
            let surf = cx.asset.reference(&RefName("work".to_string()))?;
            run_route_a_with_work_ref(&main_mesh, surf.tri()?, &qp_mod.budgets, &qp, &RouteA)?
        } else if let Some(hr) = &qp_mod.high_ref {
            let surf = cx.asset.reference(&RefName(hr.clone()))?;
            run_route_a_with_high_ref(surf.tri()?, &main_mesh, &qp_mod.budgets, &qp, &RouteA)?
        } else {
            run_route_a(&main_mesh, ext_work, &qp_mod.budgets, &qp, &RouteA)?
        };
        drop(main_mesh);
        if let Some(nf) = expected_field_faces {
            if out.work.n_faces() != nf {
                warnings.push(format!(
                    "quad.route_a: upstream cross-field has {nf} faces but working copy has {} faces; solved field internally",
                    out.work.n_faces()
                ));
            }
        }

        // FYM-Q3: say when the flow tear fallback had to close holes (or could not, or fell back to greedy)
        if let Some(fs) = out.report.extraction.flow.as_ref() {
            let closed = fs.holes_fallback_dp + fs.holes_fallback_fan + fs.holes_fallback_zip;
            let total = closed + fs.holes_left;
            if total > 0 {
                warnings.push(format!(
                    "quad.route_a: the flow extraction left {total} hole(s) open (longest {} edges); closed {closed} by the fallback ({} DP fill, {} fan around a new vertex, {} slit zip); {} still open",
                    fs.hole_fallback_max_edges, fs.holes_fallback_dp, fs.holes_fallback_fan, fs.holes_fallback_zip, fs.holes_left
                ));
            }
            if fs.tear_fallback {
                warnings.push(
                    "quad.route_a: integer_solver \"flow\" left an open or non-manifold mesh on a closed input; fell back to the greedy solver".to_string(),
                );
            }
        }
        for l in &out.report.lods {
            if l.flow_holes_closed > 0 || l.flow_holes_left > 0 {
                warnings.push(format!(
                    "quad.route_a: LOD {} (flow): the LOD steps opened {} hole(s) in a closed input; closed {} by the fallback; {} still open",
                    l.lod,
                    l.flow_holes_closed + l.flow_holes_left,
                    l.flow_holes_closed,
                    l.flow_holes_left
                ));
            }
        }
        let lod_arcs: Vec<Arc<PolyMesh>> = out.lods.into_iter().map(Arc::new).collect();
        let work_arc = Arc::new(out.work);
        let (faces_out, verts_out) = lod_arcs
            .first()
            .map(|l| (l.faces.len(), l.positions.len()))
            .unwrap_or((0, 0));

        if let Some(l0) = lod_arcs.first() {
            cx.asset.replace_surface(Surface::Poly(Arc::clone(l0)));
        }
        for (k, la) in lod_arcs.iter().enumerate() {
            cx.asset.put_artefact(
                &format!("lod{k}"),
                Artefact {
                    surface: Some(Surface::Poly(Arc::clone(la))),
                    ..Artefact::default()
                },
            );
        }
        cx.asset.put_artefact(
            "work",
            Artefact {
                surface: Some(Surface::Tri(Arc::clone(&work_arc))),
                ..Artefact::default()
            },
        );

        let checks_arc = Arc::new(out.checks);
        let bundle_id = register_weak_bundle(&lod_arcs, (!has_external_work).then_some(&work_arc), Arc::clone(&checks_arc));
        let elapsed = t0.elapsed().as_secs_f64();

        let mut guide_checks_summary = Vec::new();
        for (k, c) in checks_arc.iter() {
            guide_checks_summary.push(json!({
                "lod": *k,
                "exact_loops_all_exist": c.exact_loops_all_exist,
                "exact_loops": c.exact_loops.iter().map(|x| (x.id.clone(), x.exists)).collect::<Vec<_>>(),
                "extra_loops": c.extra_loops.iter().map(|x| (x.id.clone(), x.exists)).collect::<Vec<_>>(),
                "features": c.feature_strokes.iter().map(|x| (x.id.clone(), x.exists)).collect::<Vec<_>>(),
                "flow_mean_deg": c.flow_mean_deg,
                "flow_p95_deg": c.flow_p95_deg,
                "poles": c.poles.iter().map(|x| (x.valence, x.nearest_irregular_valence, x.matched)).collect::<Vec<_>>(),
                "mirror": c.mirror.as_ref().map(|m| json!({
                    "identical": m.identical,
                    "max_vertex_dist": m.max_vertex_dist,
                    "faces_matched": m.faces_matched,
                    "faces": m.faces,
                })),
            }));
        }

        let lods_summary: Vec<Value> = out
            .report
            .lods
            .iter()
            .map(|l| {
                json!({
                    "lod": l.lod,
                    "budget": l.budget,
                    "tris": l.tris,
                    "quads": l.quads,
                    "tri_faces": l.tri_faces,
                    "quad_share": l.quad_share,
                    "nonmanifold": l.check.nonmanifold_edges,
                    "inconsistent": l.check.inconsistent_edges,
                    "degenerate": l.check.degenerate_faces,
                    "pinch": l.check.pinch_vertices,
                    "boundary": l.check.boundary_edges,
                    "flipped_vs_high": l.flipped_vs_high,
                    "tri_fallback": l.tri_fallback,
                    "irregular_share": l.irregular_share,
                })
            })
            .collect();

        let mode_str = match qp.mode {
            crate::quad::QuadMode::Quad => "quad",
            crate::quad::QuadMode::QuadDominant => "quad-dominant",
        };

        let bundle_json = json!({
            "bundle_id": bundle_id,
            "write_work": !has_external_work,
            "input": input_path,
            "budgets": qp_mod.budgets,
            "params": qp,
            "report": out.report,
            "seconds": elapsed,
        });
        cx.asset.put_artefact(
            "quad_lod_dir",
            Artefact {
                surface: lod_arcs.first().map(|l0| Surface::Poly(Arc::clone(l0))),
                files: Vec::<PathBuf>::new(),
                json: Some(bundle_json),
            },
        );

        let lod0_quad_share = out.report.lods.first().map_or(0.0, |l| l.quad_share);
        let lod0_tris = out.report.lods.first().map_or(0, |l| l.tris);
        let counts = BTreeMap::from([
            ("lods".to_string(), lod_arcs.len() as i64),
            ("work_faces".to_string(), out.report.work_faces as i64),
            ("lod0_tris".to_string(), lod0_tris as i64),
        ]);
        let quality = BTreeMap::from([("lod0_quad_share".to_string(), lod0_quad_share)]);
        let detail = json!({
            "mode": mode_str,
            "backend": out.report.backend,
            "budgets": qp_mod.budgets,
            "work_faces": out.report.work_faces,
            "scale_search": out.report.scale_search,
            "lods": lods_summary,
            "guide_checks": guide_checks_summary,
            "report": out.report,
        });

        Ok(Report {
            faces_in,
            faces_out,
            verts_out,
            counts,
            quality,
            warnings,
            detail,
            ..Report::default()
        })
    }
}

// ------------------------------------------------------------------------------------------------ quad.lod_dir writer

/// Directory writer for `quad.route_a`'s multi-LOD output layout (`work_v01.glb`, `lod<k>_v01.glb`,
/// `lod<k>_quads_v01.obj`, optional `lod<k>_guides_check_v01.json` + `lod<k>_seams_v01.json`, and `quad_report.json`).
pub struct QuadLodDirWriter;

/// Registered instance of [`QuadLodDirWriter`].
pub static QUAD_LOD_DIR_WRITER: QuadLodDirWriter = QuadLodDirWriter;

/// Reject known mesh / report file extensions on a `quad.lod_dir` target path (N6: checked both at plan time and in
/// `QuadLodDirWriter::write`).
pub(crate) fn check_quad_lod_dir_ext(path: &Path) -> Result<()> {
    let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase());
    if matches!(
        ext.as_deref(),
        Some("obj" | "glb" | "gltf" | "ply" | "stl" | "fbx" | "usd" | "usdz" | "json" | "f32")
    ) {
        return Err(Error::Invalid(format!(
            "quad mode writes a directory of LOD meshes: pass a directory path without a file extension, got '{}'",
            path.display()
        )));
    }
    Ok(())
}

fn check_target_file(p: &Path) -> Result<()> {
    if p.is_dir() {
        return Err(Error::Invalid(format!("cannot write '{}': it is a directory", p.display())));
    }
    if std::fs::symlink_metadata(p).is_ok_and(|md| md.file_type().is_symlink()) {
        return Err(Error::Invalid(format!("cannot write '{}': refusing to follow symlink", p.display())));
    }
    crate::io::check_output_file("output file", p)
}

fn write_bytes(p: &Path, data: impl AsRef<[u8]>) -> Result<()> {
    check_target_file(p)?;
    crate::io::atomic_write_bytes(p, data.as_ref()).map_err(|e| Error::Invalid(format!("cannot write '{}': {e}", p.display())))
}

fn save_glb_checked(p: &Path, m: &TriMesh) -> Result<()> {
    check_target_file(p)?;
    crate::io::save_glb(p, m).map_err(|e| match e {
        Error::Io(io_err) => Error::Invalid(format!("cannot write '{}': {io_err}", p.display())),
        other => other,
    })
}

fn save_poly_obj(p: &Path, pm: &PolyMesh) -> Result<()> {
    check_target_file(p)?;
    crate::io::atomic_write(p, |f| {
        let mut w = BufWriter::new(f);
        for q in &pm.positions {
            writeln!(w, "v {} {} {}", q[0], q[1], q[2])?;
        }
        for face in &pm.obj_faces() {
            let s: Vec<String> = face.iter().map(|v| (v + 1).to_string()).collect();
            writeln!(w, "f {}", s.join(" "))?;
        }
        w.flush()
    })
    .map_err(|e| Error::Invalid(format!("cannot write '{}': {e}", p.display())))
}

impl Writer for QuadLodDirWriter {
    fn id(&self) -> &'static str {
        "quad.lod_dir"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &[]
    }

    fn accepts(&self, w: &Writable<'_>) -> bool {
        matches!(w, Writable::Artefact(_))
    }

    fn write(&self, path: &Path, w: &Writable<'_>) -> Result<()> {
        let Writable::Artefact(art) = w else {
            return Err(Error::Invalid(format!(
                "writer {} cannot write this output to '{}'",
                self.id(),
                path.display()
            )));
        };
        check_quad_lod_dir_ext(path)?;

        let trimmed: PathBuf = path.components().collect();
        if std::fs::symlink_metadata(&trimmed).is_ok_and(|md| md.file_type().is_symlink()) {
            return Err(Error::Invalid(format!(
                "cannot write '{}': refusing to follow symlink",
                path.display()
            )));
        }
        if std::fs::metadata(&trimmed).is_ok_and(|md| !md.is_dir()) {
            return Err(Error::Invalid(format!(
                "quad mode writes a directory: '{}' is a file",
                path.display()
            )));
        }

        let payload = art.json.as_ref().and_then(|j| j.as_object()).ok_or_else(|| {
            Error::Invalid(format!(
                "writer {}: artefact for '{}' is missing quad LOD metadata",
                self.id(),
                path.display()
            ))
        })?;
        let bundle_id = payload.get("bundle_id").and_then(|v| v.as_u64()).ok_or_else(|| {
            Error::Invalid(format!(
                "writer {}: artefact for '{}' is not a quad.route_a LOD bundle",
                self.id(),
                path.display()
            ))
        })?;
        let (lods, work, checks) = upgrade_weak_bundle(bundle_id).ok_or_else(|| {
            Error::Invalid(format!(
                "writer {}: quad LOD surfaces for '{}' are no longer live on the asset",
                self.id(),
                path.display()
            ))
        })?;

        let write_work = payload.get("write_work").and_then(|v| v.as_bool()).unwrap_or(false);
        let input = payload.get("input").cloned().unwrap_or_else(|| json!(""));
        let budgets = payload.get("budgets").cloned().unwrap_or_else(|| json!([]));
        let params = payload.get("params").cloned().unwrap_or_else(|| json!({}));
        let report = payload.get("report").cloned().unwrap_or_else(|| json!({}));
        let seconds = payload.get("seconds").and_then(|v| v.as_f64()).unwrap_or(0.0);

        crate::progress::create_dir_all_tracked(path)
            .map_err(|e| Error::Invalid(format!("cannot create directory '{}': {e}", path.display())))?;

        if let (true, Some(wm)) = (write_work, &work) {
            save_glb_checked(&path.join("work_v01.glb"), wm)?;
        }

        let mut files = Vec::with_capacity(lods.len());
        for (k, lod) in lods.iter().enumerate() {
            let g = path.join(format!("lod{k}_v01.glb"));
            save_glb_checked(&g, &lod.triangulate())?;
            let o = path.join(format!("lod{k}_quads_v01.obj"));
            save_poly_obj(&o, lod)?;
            files.push(json!({
                "glb": g.to_string_lossy(),
                "quads_obj": o.to_string_lossy(),
            }));
        }

        for (k, c) in checks.iter() {
            let gc_text = serde_json::to_string_pretty(c)?;
            write_bytes(&path.join(format!("lod{k}_guides_check_v01.json")), gc_text)?;
            let seams_text = serde_json::to_string_pretty(&crate::quad::guided::seams_json(c))?;
            write_bytes(&path.join(format!("lod{k}_seams_v01.json")), seams_text)?;
        }

        let full = json!({
            "input": input,
            "budgets": budgets,
            "params": params,
            "report": report,
            "files": files,
            "seconds": seconds,
            "peak_rss_mb": crate::router::exec::read_peak_rss_mb(),
        });
        let report_text = serde_json::to_string_pretty(&full)?;
        write_bytes(&path.join("quad_report.json"), report_text)?;
        Ok(())
    }
}
