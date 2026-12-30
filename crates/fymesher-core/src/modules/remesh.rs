//! `remesh.tri`: feature-preserving isotropic triangle remeshing with automatic pre-decimation and face-budget
//! rescaling loop (`drivers::remesh::remesh_budgeted_with_features`, legacy `fymesher remesh --mode tri`).
//!
//! Also provides [`GuidesInput`], shared by `remesh.tri`, `field.cross`, and `quad.route_a`: accepts either an inline
//! [`Guides`] JSON object or a regular-file path string, validating size, JSON nesting depth, regular-file status
//! (never hanging on FIFOs / device nodes), and [`Guides::validate`] inside `parse_params` BEFORE any mesh load.

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{json, Value};

use crate::asset::{Analysis, AnalysisKind, Surface};
use crate::bounds::{check_remesh_size, MAX_ITERATIONS};
use crate::drivers::remesh::{remesh_budgeted_with_features, RemeshBudget};
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, InputSlot, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx, SlotScope,
};
use crate::router::recipe::{check_json_depth, MAX_JSON_DEPTH, MAX_RECIPE_BYTES};
use crate::{Error, Guides, Result};

// ------------------------------------------------------------------------------------------------ GuidesInput

/// Guide specification in module parameters: deserialises from either a regular-file path string (`"guides.json"`) or
/// an inline [`Guides`] JSON object, validates eagerly during deserialisation / `parse_params`, and serialises back as
/// the canonical [`Guides`] JSON object so `Params::hash()` addresses the guide content and `parse_params(&canonical)`
/// is a fixed point.
#[derive(Clone, Debug)]
pub struct GuidesInput {
    /// Parsed and validated guides.
    pub guides: Guides,
    /// Original file path when loaded from a path string (`None` when given inline).
    pub source_path: Option<PathBuf>,
}

impl GuidesInput {
    /// Load and validate a guides JSON file, rejecting directories, FIFOs / device nodes, files exceeding
    /// [`MAX_RECIPE_BYTES`], and JSON deeper than [`MAX_JSON_DEPTH`] before parsing.
    pub fn from_path(path: &Path) -> Result<Self> {
        if path.as_os_str().is_empty() {
            return Err(Error::Invalid("guides file path must not be empty".into()));
        }
        let md = crate::io::check_regular_file("guides file", path)?;
        if md.len() > MAX_RECIPE_BYTES {
            return Err(Error::Invalid(format!(
                "guides file '{}' is {} bytes, above the {} byte limit",
                path.display(),
                md.len(),
                MAX_RECIPE_BYTES
            )));
        }
        let f = std::fs::File::open(path)
            .map_err(|e| Error::Invalid(format!("cannot read guides file '{}': {e}", path.display())))?;
        let mut buf = Vec::new();
        f.take(MAX_RECIPE_BYTES + 1)
            .read_to_end(&mut buf)
            .map_err(|e| Error::Invalid(format!("cannot read guides file '{}': {e}", path.display())))?;
        if buf.len() as u64 > MAX_RECIPE_BYTES {
            return Err(Error::Invalid(format!(
                "guides file '{}' exceeds the {} byte limit",
                path.display(),
                MAX_RECIPE_BYTES
            )));
        }
        check_json_depth(&buf, MAX_JSON_DEPTH)
            .map_err(|e| Error::Invalid(format!("guides file '{}': {e}", path.display())))?;
        let text = String::from_utf8(buf)
            .map_err(|e| Error::Invalid(format!("guides file '{}' is not valid UTF-8: {e}", path.display())))?;
        let g: Guides = serde_json::from_str(&text)
            .map_err(|e| Error::Invalid(format!("guides file '{}': {e}", path.display())))?;
        g.validate()
            .map_err(|e| Error::Invalid(format!("guides file '{}': {e}", path.display())))?;
        Ok(GuidesInput { guides: g, source_path: Some(path.to_path_buf()) })
    }
}

impl Serialize for GuidesInput {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.guides.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for GuidesInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let v = Value::deserialize(deserializer)?;
        match v {
            Value::String(s) => GuidesInput::from_path(Path::new(&s)).map_err(serde::de::Error::custom),
            Value::Object(_) => {
                let g: Guides = serde_json::from_value(v).map_err(serde::de::Error::custom)?;
                g.validate().map_err(serde::de::Error::custom)?;
                Ok(GuidesInput { guides: g, source_path: None })
            }
            _ => Err(serde::de::Error::custom("expected a guides file path string or inline Guides object")),
        }
    }
}

// ------------------------------------------------------------------------------------------------ remesh.tri

fn def_iterations() -> usize {
    10
}
fn def_feature_angle() -> f64 {
    35.0
}
fn def_features() -> String {
    "voting".to_string()
}
fn def_budget_iterations() -> usize {
    3
}

/// Parameters for [`RemeshTri`] (`remesh.tri`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RemeshTriParams {
    /// Target edge length in mesh units (`> 0`; mutually exclusive with `target_faces` and `target_rel`).
    pub target_edge: Option<f64>,
    /// Target output face budget (`>= 1`; mutually exclusive with `target_edge` and `target_rel`).
    pub target_faces: Option<usize>,
    /// Target edge length relative to the bounding-box diagonal (`> 0`; `None` defaults to `0.01` when neither
    /// `target_edge` nor `target_faces` is set).
    pub target_rel: Option<f64>,
    /// Isotropic remesh passes (`0..=1000`, default `10`).
    #[serde(default = "def_iterations")]
    pub iterations: usize,
    /// Dihedral feature angle threshold in degrees (`0..=180`, default `35.0`).
    #[serde(default = "def_feature_angle")]
    pub feature_angle: f64,
    /// Internal feature detector when no `features` slot is bound: `"voting"` (default) or `"dihedral"`.
    #[serde(default = "def_features")]
    pub features: String,
    /// Optional QEM pre-decimation face target (`0` = off; `None` = `max(40 * target_faces, 60000)` when
    /// `target_faces` is set, else off).
    pub predecimate: Option<usize>,
    /// Maximum extra remesh passes in the face-budget rescaling loop (`0..=1000`, default `3`).
    #[serde(default = "def_budget_iterations")]
    pub budget_iterations: usize,
    /// Optional guides (inline [`Guides`] JSON object or regular-file path string).
    pub guides: Option<GuidesInput>,
    /// Bind an optional `guides` (`AnalysisKind::Guides`) input slot from an earlier step (lane L6c).
    pub use_guides_slot: bool,
    /// Enable guarded Botsch-Kobbelt remeshing (manifold link + fold-over + coincident-position guards,
    /// area-weighted tangential relaxation, oriented BVH projection, scale-aware features, sub-resolution
    /// component retirement, warm-started bracketed budget controller). `false` keeps legacy output byte-identical.
    pub guarded: bool,
    /// Tangential relaxation weight per iteration (`0..=1`; `None` = `1.0` legacy, `0.5` when `guarded: true`).
    pub smoothing: Option<f64>,
    /// Maximum per-face normal turn in degrees (`0..=180`; `None` = `60.0` in guarded mode).
    pub max_normal_turn_deg: Option<f64>,
    /// Minimum triangle angle guard in degrees (`0..=60`, default `0.0`) in guarded mode.
    pub min_angle_deg: f64,
    /// Route non-manifold / inconsistent / degenerate inputs through `clean::repair_manifold` instead of refusing.
    pub repair_input: bool,
    /// Run a final guarded crease-aware QEM trim (+ 2 guarded polish rounds) if the budget loop still exceeds
    /// `1.05 * target_faces`.
    pub qem_trim: bool,
}

impl RemeshTriParams {
    /// Convert module parameters into the [`RemeshBudget`] passed to [`remesh_budgeted_with_features`].
    pub fn to_budget(&self) -> RemeshBudget {
        RemeshBudget {
            target_edge: self.target_edge,
            target_faces: self.target_faces,
            target_rel: self.target_rel,
            iterations: self.iterations,
            feature_angle: self.feature_angle,
            features: self.features.clone(),
            predecimate: self.predecimate,
            budget_iterations: self.budget_iterations,
            guarded: self.guarded,
            smoothing: self.smoothing,
            max_normal_turn_deg: self.max_normal_turn_deg,
            min_angle_deg: self.min_angle_deg,
            repair_input: self.repair_input,
            qem_trim: self.qem_trim,
            orientation_guard: false,
        }
    }
}

impl Default for RemeshTriParams {
    fn default() -> Self {
        RemeshTriParams {
            target_edge: None,
            target_faces: None,
            target_rel: None,
            iterations: def_iterations(),
            feature_angle: def_feature_angle(),
            features: def_features(),
            predecimate: None,
            budget_iterations: def_budget_iterations(),
            guides: None,
            use_guides_slot: false,
            guarded: false,
            smoothing: None,
            max_normal_turn_deg: None,
            min_angle_deg: 0.0,
            repair_input: false,
            qem_trim: false,
        }
    }
}

/// Feature-preserving isotropic triangle remesher (`drivers::remesh::remesh_budgeted_with_features`).
///
/// Carries the legacy isotropic remesher's known over-budget stall at game budgets byte-identically (ROUTER_v02 1.5).
pub struct RemeshTri;

/// Registered instance of [`RemeshTri`].
pub static REMESH_TRI: RemeshTri = RemeshTri;

static INFO: ModuleInfo = ModuleInfo {
    id: "remesh.tri",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::SurfaceOnly,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Heavy,
    timeout_s: None,
    weights: None,
    summary: "Feature-preserving Botsch-Kobbelt isotropic triangle remesh with pre-decimation and budget loop",
    catalogue: &["J07"],
    bytes_per_tri: 260.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "target_edge", ty: "Option<f64>", default: "null", doc: "target edge length in mesh units (> 0, finite)" },
    ParamDoc { name: "target_faces", ty: "Option<usize>", default: "null", doc: "target face budget (>= 1, <= max(1e7, input faces))" },
    ParamDoc { name: "target_rel", ty: "Option<f64>", default: "null", doc: "target edge / bbox diagonal (> 0; null = 0.01 when no target set)" },
    ParamDoc { name: "iterations", ty: "usize", default: "10", doc: "isotropic remesh passes (0..=1000)" },
    ParamDoc { name: "feature_angle", ty: "f64", default: "35.0", doc: "dihedral crease angle in degrees (0..=180)" },
    ParamDoc { name: "features", ty: "str", default: "\"voting\"", doc: "internal feature detector: voting | dihedral" },
    ParamDoc { name: "predecimate", ty: "Option<usize>", default: "null", doc: "QEM pre-decimation face cap (0 = off; null = auto with target_faces)" },
    ParamDoc { name: "budget_iterations", ty: "usize", default: "3", doc: "maximum extra remesh runs in budget loop (0..=1000)" },
    ParamDoc { name: "guides", ty: "Option<Guides|str>", default: "null", doc: "optional guides path string or inline Guides object" },
    ParamDoc { name: "use_guides_slot", ty: "bool", default: "false", doc: "declare an optional AnalysisKind::Guides input slot (lane L6c)" },
    ParamDoc { name: "guarded", ty: "bool", default: "false", doc: "enable guarded Botsch-Kobbelt remeshing and bracketed budget controller" },
    ParamDoc { name: "smoothing", ty: "Option<f64>", default: "null", doc: "tangential relaxation weight in 0..=1 (null = 1.0 legacy, 0.5 guarded)" },
    ParamDoc { name: "max_normal_turn_deg", ty: "Option<f64>", default: "null", doc: "max per-face normal turn in degrees in 0..=180 (null = 60.0 guarded)" },
    ParamDoc { name: "min_angle_deg", ty: "f64", default: "0.0", doc: "minimum triangle angle guard in degrees (0..=60) in guarded mode" },
    ParamDoc { name: "repair_input", ty: "bool", default: "false", doc: "repair non-manifold / inconsistent / degenerate inputs via clean::repair_manifold instead of refusing" },
    ParamDoc { name: "qem_trim", ty: "bool", default: "false", doc: "run final guarded QEM trim + polish if budget loop still exceeds 1.05 * target_faces" },
];

fn validate_remesh_tri(rp: &RemeshTriParams) -> Result<()> {
    let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{}: params: {f} {msg}", INFO.id)));
    let targets_set =
        usize::from(rp.target_edge.is_some()) + usize::from(rp.target_faces.is_some()) + usize::from(rp.target_rel.is_some());
    if targets_set > 1 {
        return bad(
            "target_edge",
            "at most one of target_edge, target_faces, or target_rel may be set",
        );
    }
    if let Some(l) = rp.target_edge {
        if !(l.is_finite() && l > 0.0) {
            return bad("target_edge", "must be a finite number > 0");
        }
    }
    if let Some(t) = rp.target_faces {
        if t < 1 {
            return bad("target_faces", "must be >= 1, got 0");
        }
    }
    if let Some(r) = rp.target_rel {
        if !(r.is_finite() && r > 0.0) {
            return bad("target_rel", "must be a finite number > 0");
        }
    }
    if rp.iterations as u64 > MAX_ITERATIONS {
        return Err(Error::Invalid(format!(
            "{}: params: iterations {} is above the maximum {MAX_ITERATIONS} (each pass is a full remesh pass)",
            INFO.id, rp.iterations
        )));
    }
    if rp.budget_iterations as u64 > MAX_ITERATIONS {
        return Err(Error::Invalid(format!(
            "{}: params: budget_iterations {} is above the maximum {MAX_ITERATIONS} (each re-run is a full remesh)",
            INFO.id, rp.budget_iterations
        )));
    }
    if !(rp.feature_angle.is_finite() && (0.0..=180.0).contains(&rp.feature_angle)) {
        return bad("feature_angle", "must be a finite number in 0..=180");
    }
    if !matches!(rp.features.as_str(), "voting" | "dihedral") {
        return Err(Error::Invalid(format!(
            "{}: params: features '{}': expected voting | dihedral",
            INFO.id, rp.features
        )));
    }
    if rp.use_guides_slot && rp.guides.is_some() {
        return bad("use_guides_slot", "cannot combine inline/file `guides` with `use_guides_slot: true`");
    }
    crate::bounds::check_remesh_guarded_params(
        &format!("{}: params: ", INFO.id),
        rp.smoothing,
        rp.max_normal_turn_deg,
        rp.min_angle_deg,
    )?;
    Ok(())
}

impl Module for RemeshTri {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(RemeshTriParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<RemeshTriParams>(INFO.id, v)?;
        validate_remesh_tri(p.get::<RemeshTriParams>()?)?;
        Ok(p)
    }

    fn inputs(&self, p: &Params) -> Vec<InputSlot> {
        let mut slots = vec![InputSlot {
            name: "features",
            kind: AnalysisKind::Features,
            scope: SlotScope::Main,
            required: false,
        }];
        if p.get::<RemeshTriParams>().is_ok_and(|rp| rp.use_guides_slot) {
            slots.push(InputSlot {
                name: "guides",
                kind: AnalysisKind::Guides,
                scope: SlotScope::Main,
                required: false,
            });
        }
        slots
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let rp = p.get::<RemeshTriParams>()?;
        {
            let m_ref = cx.asset.tri()?;
            crate::io::validate(m_ref)?;
            // Input-dependent size bound right after load and before any remesh allocation.
            let default_rel =
                (rp.target_edge.is_none() && rp.target_faces.is_none() && rp.target_rel.is_none()).then_some(0.01);
            check_remesh_size(
                m_ref,
                rp.target_faces,
                rp.target_edge,
                rp.target_rel.or(default_rel),
                default_rel.is_some(),
            )?;
        }

        let bound_features = match cx.inputs.get("features") {
            Some(Analysis::Features(fs)) => Some(Arc::clone(fs)),
            _ => None,
        };
        let resolved_guides: Option<Guides> = if let Some(gi) = &rp.guides {
            Some(gi.guides.clone())
        } else {
            match cx.inputs.get("guides") {
                Some(Analysis::Guides(g)) => Some((**g).clone()),
                _ => None,
            }
        };

        let faces_in = cx.asset.surface().n_faces();
        // N2 ownership: take TriMesh without cloning when unpinned.
        let m_in = std::mem::take(cx.asset.tri_mut()?);
        let budget = rp.to_budget();
        let warnings = std::cell::RefCell::new(Vec::new());
        let r = remesh_budgeted_with_features(
            m_in,
            &budget,
            bound_features.as_deref(),
            || Ok(resolved_guides),
            &|s| {
                eprintln!("{s}");
                warnings.borrow_mut().push(s.to_string());
            },
        )?;
        let warnings = warnings.into_inner();
        let topo = crate::topology_report(&r.mesh);
        let qual = crate::metrics::quality(&r.mesh);
        let (faces_out, verts_out) = (r.mesh.n_faces(), r.mesh.n_verts());
        let mut counts = BTreeMap::from([
            ("pinch_vertices_split".to_string(), r.pinch_vertices_split as i64),
            ("budget_runs".to_string(), r.budget_runs.len() as i64),
            ("splits".to_string(), r.stats.splits as i64),
            ("collapses".to_string(), r.stats.collapses as i64),
            ("flips".to_string(), r.stats.flips as i64),
            ("feature_edges_in".to_string(), r.stats.feature_edges_in as i64),
            ("feature_edges_out".to_string(), r.stats.feature_edges_out as i64),
        ]);
        if rp.guarded || rp.repair_input || rp.qem_trim {
            counts.insert("components_retired".to_string(), r.components_retired as i64);
            counts.insert("qem_trimmed".to_string(), i64::from(r.qem_trimmed));
        }
        let quality = BTreeMap::from([
            ("target_edge".to_string(), r.target_edge),
            ("hausdorff".to_string(), r.distance_to_input.hausdorff),
            ("mean_a_to_b".to_string(), r.distance_to_input.mean_a_to_b),
            ("mean_b_to_a".to_string(), r.distance_to_input.mean_b_to_a),
            ("min_angle_deg".to_string(), qual.min_angle_deg),
        ]);
        let mut detail = json!({
            "target_edge": r.target_edge,
            "features": rp.features,
            "pinch_vertices_split": r.pinch_vertices_split,
            "budget_runs": r.budget_runs,
            "predecimate": r.predecimate,
            "stats": r.stats,
            "topology": topo,
            "quality": qual,
            "distance_to_input": r.distance_to_input,
        });
        if rp.guarded || rp.repair_input || rp.qem_trim {
            if let Some(obj) = detail.as_object_mut() {
                obj.insert("guarded".to_string(), json!(rp.guarded));
                obj.insert("components_retired".to_string(), json!(r.components_retired));
                obj.insert("qem_trimmed".to_string(), json!(r.qem_trimmed));
                obj.insert("repair".to_string(), json!(r.repair));
            }
        }
        // FYM-FIX328: only when parts came out flat or missing
        if let Some(f) = &r.flattened {
            detail["flattened_parts"] = json!(f);
        }
        // FYM-FIX331: only when a part lost more than a tenth of its area
        if !r.shrunk.is_empty() {
            detail["shrunk_parts"] = json!(r.shrunk);
        }
        cx.asset.replace_surface(Surface::Tri(Arc::new(r.mesh)));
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
