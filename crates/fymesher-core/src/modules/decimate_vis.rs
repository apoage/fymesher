//! `decimate.qem_vis`: visibility-weighted crease-aware Garland-Heckbert QEM triangle decimation (ROUTER_v02 1.7 a,
//! lane L5a).
//!
//! Maps each face's ray-escape visibility score `s = vis.score[f]` (`0..=1`) from a required bound
//! [`Analysis::Visibility`] slot onto a plane-quadric multiplier `w(s)` in `[w_floor, 1.0]` using a `C^1` cubic Hermite
//! smoothstep ramp across `[vis_low, vis_high]`:
//! - `s <= vis_low` -> `w_floor` (default `0.125 = 1/8 = 0.5^3`): under Garland-Heckbert QEM on curved surfaces,
//!   collapse cost scales as `w * R^5 / N^3`, so equal marginal cost gives `N_hidden / N_vis = w_floor^(1/3) = 0.5`
//!   (~2/3 of the triangle budget on the visible outer shell vs 1/2 in plain QEM) and caps the hidden-to-visible chord
//!   sagitta ratio at `w_floor^(-1/3) = 2.0` (`sqrt(2) = 1.41x` edge length). Keeping the floor at `0.125` prevents
//!   circumscribing tangent-plane apexes of 0.97-offset inner shells from inflating through the visible outer skin at
//!   coarse game budgets while keeping pure, scale-invariant weighted QEM with no ad-hoc vertex-placement hacks;
//! - `vis_low < s < vis_high` -> `w_floor + (1 - w_floor) * t^2 * (3 - 2 t)` with
//!   `t = (s - vis_low) / (vis_high - vis_low)` (`dw/ds = 0` at both ends, avoiding density cliffs across cavity mouths);
//! - `s >= vis_high` -> `1.0` (default `vis_high = 0.25`, matching [`crate::visibility::HIDDEN_THRESHOLDS`]`[2]`):
//!   faces seen from at least a quarter of their hemisphere pay full quadric price, preserving concave visible details,
//!   protecting `bench-score`'s `haus_vis` (`score >= 0.05`), and reproducing plain QEM byte-for-byte on single closed
//!   shells without occluded regions.

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::asset::{Analysis, AnalysisKind, Surface};
use crate::bounds::check_params;
use crate::decimate::{try_decimate_detailed, DecimateParams};
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, InputSlot, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx, SlotScope,
};
use crate::{Error, Result};

/// Default quadric weight floor for occluded faces (`score <= vis_low`).
pub const DEFAULT_W_FLOOR: f64 = 0.125;

/// Minimum allowed `w_floor` in [`QemVisParams`] (keeps hidden quadrics positive-definite).
pub const MIN_W_FLOOR: f64 = 1e-6;

/// Default visibility score at or below which a face receives `w_floor`.
pub const DEFAULT_VIS_LOW: f64 = 0.02;

/// Default visibility score at or above which a face receives full weight `1.0` (`HIDDEN_THRESHOLDS[2]`).
pub const DEFAULT_VIS_HIGH: f64 = 0.25;

/// Map a per-face visibility score `score` in `[0, 1]` to a QEM plane weight in `[w_floor, 1]` via a `C^1` cubic
/// Hermite smoothstep ramp over `[vis_low, vis_high]`.
#[inline]
pub fn visibility_weight(score: f32, w_floor: f64, vis_low: f64, vis_high: f64) -> f32 {
    let s = score as f64;
    if s >= vis_high { return 1.0; }
    if s <= vis_low { return w_floor as f32; }
    let t = ((s - vis_low) / (vis_high - vis_low)).clamp(0.0, 1.0);
    let u = t * t * (3.0 - 2.0 * t);
    (w_floor + (1.0 - w_floor) * u) as f32
}

/// Validate `vis` scores against `faces_in` and map them to QEM plane weights via [`visibility_weight`].
/// Returns `(face_weights, w_min, w_max)`.
pub fn vis_face_weights(
    vis: &crate::visibility::Visibility,
    faces_in: usize,
    qp: &QemVisParams,
) -> Result<(Vec<f32>, f64, f64)> {
    if vis.score.len() != faces_in {
        return Err(Error::Invalid(format!(
            "{}: stale or mismatched visibility: {} face scores for {} mesh faces",
            QEM_VIS_INFO.id,
            vis.score.len(),
            faces_in
        )));
    }
    if let Some((i, &s)) = vis.score.iter().enumerate().find(|(_, &s)| !(s.is_finite() && s >= 0.0)) {
        return Err(Error::Invalid(format!(
            "{}: visibility score[{i}] = {s} must be finite and >= 0",
            QEM_VIS_INFO.id
        )));
    }
    let mut face_weights = Vec::with_capacity(faces_in);
    let (mut w_min, mut w_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &s in &vis.score {
        let w = visibility_weight(s, qp.w_floor, qp.vis_low, qp.vis_high);
        w_min = w_min.min(w as f64);
        w_max = w_max.max(w as f64);
        face_weights.push(w);
    }
    if faces_in == 0 {
        (w_min, w_max) = (0.0, 0.0);
    }
    Ok((face_weights, w_min, w_max))
}

/// Build the shared [`DecimateParams`] for `decimate.qem_vis` (reused by both the plain module and `--attributes`).
pub fn qem_vis_decimate_params(
    qp: &QemVisParams,
    face_weights: Vec<f32>,
    crease_edges: Option<std::collections::HashSet<(u32, u32)>>,
    controls: Option<crate::decimate_controls::DecimateControls>,
    stall_guard: Option<crate::decimate::StallGuard>,
) -> DecimateParams {
    DecimateParams {
        target_faces: qp.target_faces,
        crease_deg: qp.crease_deg,
        crease_weight: qp.crease_weight,
        max_normal_turn_deg: qp.max_normal_turn_deg,
        crease_edges,
        min_edge: qp.min_edge,
        min_angle_deg: qp.min_angle_deg,
        min_edge_zone: None,
        face_weights: Some(face_weights),
        locked: None,
        controls,
        stall_guard,
        zero_ties_by_length: true, // FYM-D4
        ..Default::default()
    }
}

/// Parameters of [`DecimateQemVis`] (`decimate.qem_vis`): scalar QEM parameters plus the three visibility-ramp constants.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct QemVisParams {
    /// Target output triangle count (`>= 1`).
    pub target_faces: usize,
    /// Dihedral crease angle threshold in degrees (`0..=180`).
    pub crease_deg: f64,
    /// Crease / boundary constraint-plane weight (`>= 0`, finite).
    pub crease_weight: f64,
    /// Maximum allowed face-normal turn per collapse in degrees (`0..=180`).
    pub max_normal_turn_deg: f64,
    /// Short-edge priority threshold in mesh units (`>= 0`, `0` = off).
    pub min_edge: f64,
    /// Minimum allowed triangle angle after collapse in degrees (`0..=180`, `0` = off).
    pub min_angle_deg: f64,
    /// Minimum quadric weight floor for occluded faces (`score <= vis_low`), in `1e-6..=1.0`.
    pub w_floor: f64,
    /// Visibility score at or below which a face gets `w_floor` (`[0, 1)`, `< vis_high`).
    pub vis_low: f64,
    /// Visibility score at or above which a face gets full weight `1.0` (`(0, 1]`, `> vis_low`).
    pub vis_high: f64,
    /// FYM-X2: native collapse controls (locked vertices, per-edge cost multipliers, protected curves; schema in
    /// [`crate::decimate_controls`]); vertex ids index the mesh handed to the module; no pinch split runs with
    /// controls. Absent = byte-identical to main (not in the default params).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub controls: Option<crate::decimate_controls::DecimateControls>,
    /// FYM-E1: error bound of the QEM loop (`true`, `false` or `{k, window, refused_share, max_error}`; see
    /// [`crate::decimate::StallGuard`]). Absent = off (byte-identical to main).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stall_guard: Option<crate::decimate::StallGuardSpec>,
}

impl Default for QemVisParams {
    fn default() -> Self {
        let d = DecimateParams::default();
        QemVisParams {
            target_faces: d.target_faces,
            crease_deg: d.crease_deg,
            crease_weight: d.crease_weight,
            max_normal_turn_deg: d.max_normal_turn_deg,
            min_edge: d.min_edge,
            min_angle_deg: d.min_angle_deg,
            w_floor: DEFAULT_W_FLOOR,
            vis_low: DEFAULT_VIS_LOW,
            vis_high: DEFAULT_VIS_HIGH,
            controls: None,
            stall_guard: None,
        }
    }
}

/// Visibility-weighted Garland-Heckbert QEM triangle decimation (`decimate.qem_vis`).
pub struct DecimateQemVis;

/// Registered instance of [`DecimateQemVis`].
pub static DECIMATE_QEM_VIS: DecimateQemVis = DecimateQemVis;

static QEM_VIS_INFO: ModuleInfo = ModuleInfo {
    id: "decimate.qem_vis",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::DoubleShellGenerated, ProblemClass::MixedAssembly, ProblemClass::Any],
    connectivity: Connectivity::Preserving,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Visibility-weighted crease-aware Garland-Heckbert QEM triangle decimation",
    catalogue: &["S01", "S13"],
    bytes_per_tri: 230.0,
};

static QEM_VIS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "target_faces", ty: "usize", default: "50000", doc: "target triangle count (>= 1)" },
    ParamDoc { name: "crease_deg", ty: "f64", default: "35.0", doc: "dihedral crease angle in degrees (0..=180)" },
    ParamDoc { name: "crease_weight", ty: "f64", default: "100.0", doc: "crease / boundary plane weight (finite, >= 0)" },
    ParamDoc { name: "max_normal_turn_deg", ty: "f64", default: "60.0", doc: "maximum face-normal turn per collapse (0..=180)" },
    ParamDoc { name: "min_edge", ty: "f64", default: "0.0", doc: "short-edge priority threshold in mesh units (>= 0)" },
    ParamDoc { name: "min_angle_deg", ty: "f64", default: "0.0", doc: "minimum post-collapse triangle angle in degrees (0..=180)" },
    ParamDoc { name: "w_floor", ty: "f64", default: "0.125", doc: "quadric weight floor for occluded faces (1e-6..=1.0)" },
    ParamDoc { name: "vis_low", ty: "f64", default: "0.02", doc: "visibility score at or below which weight is w_floor ([0, 1), < vis_high)" },
    ParamDoc { name: "vis_high", ty: "f64", default: "0.25", doc: "visibility score at or above which weight is 1.0 ((0, 1], > vis_low)" },
];

fn validate_qem_vis(qp: &QemVisParams) -> Result<()> {
    let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{}: params: {f} {msg}", QEM_VIS_INFO.id)));
    if qp.target_faces < 1 {
        return bad("target_faces", "must be >= 1, got 0");
    }
    for (name, deg) in [
        ("crease_deg", qp.crease_deg),
        ("max_normal_turn_deg", qp.max_normal_turn_deg),
        ("min_angle_deg", qp.min_angle_deg),
    ] {
        if !(deg.is_finite() && (0.0..=180.0).contains(&deg)) {
            return bad(name, "must be finite and in 0..=180");
        }
    }
    if !(qp.crease_weight.is_finite() && qp.crease_weight >= 0.0) {
        return bad("crease_weight", "must be finite and >= 0");
    }
    if !(qp.min_edge.is_finite() && qp.min_edge >= 0.0) {
        return bad("min_edge", "must be finite and >= 0");
    }
    if !(qp.w_floor.is_finite() && (MIN_W_FLOOR..=1.0).contains(&qp.w_floor)) {
        return bad("w_floor", "must be finite and in 1e-6..=1.0");
    }
    if !(qp.vis_low.is_finite() && (0.0..1.0).contains(&qp.vis_low)) {
        return bad("vis_low", "must be finite and in [0, 1)");
    }
    if !(qp.vis_high.is_finite() && qp.vis_high > 0.0 && qp.vis_high <= 1.0) {
        return bad("vis_high", "must be finite and in (0, 1]");
    }
    if qp.vis_low >= qp.vis_high {
        return bad("vis_low", "must be strictly < vis_high (smooth ramp requires vis_low < vis_high)");
    }
    if let Some(c) = &qp.controls {
        c.validate_shape(&format!("{}: params: controls", QEM_VIS_INFO.id))?;
    }
    if let Some(g) = qp.stall_guard.as_ref().and_then(|s| s.resolve()) {
        g.validate(&format!("{}: params", QEM_VIS_INFO.id))?;
    }
    check_params(&format!("{}: params", QEM_VIS_INFO.id), qp)
}

impl Module for DecimateQemVis {
    fn info(&self) -> &'static ModuleInfo {
        &QEM_VIS_INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        QEM_VIS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(QemVisParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<QemVisParams>(QEM_VIS_INFO.id, v)?;
        validate_qem_vis(p.get::<QemVisParams>()?)?;
        Ok(p)
    }

    fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
        vec![
            InputSlot { name: "vis", kind: AnalysisKind::Visibility, scope: SlotScope::Main, required: true },
            InputSlot { name: "creases", kind: AnalysisKind::Features, scope: SlotScope::Main, required: false },
        ]
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let qp = p.get::<QemVisParams>()?;
        let Analysis::Visibility(vis) = cx.inputs.require("vis")? else {
            return Err(Error::Recipe(format!("{}: input 'vis' must be Visibility", QEM_VIS_INFO.id)));
        };
        let bound_creases = match cx.inputs.get("creases") {
            Some(Analysis::Features(fs)) => Some(fs.edges.clone()),
            _ => None,
        };
        let m_ref = cx.asset.tri()?;
        let faces_in = m_ref.n_faces();
        let (face_weights, w_min, w_max) = vis_face_weights(vis, faces_in, qp)?;
        crate::io::validate(m_ref)?;
        // FYM-T38: file ids (or `"ids": "step"`) resolved to the mesh as handed in
        let ctl = match &qp.controls {
            Some(c) => Some(c.resolve_for_step(&format!("{}: params: controls", QEM_VIS_INFO.id), cx.asset, cx.reg)?),
            None => None,
        };
        if let Some(c) = &ctl {
            c.validate(&format!("{}: params: controls", QEM_VIS_INFO.id), m_ref)?;
        }
        let diag = m_ref.bbox_diag();
        let area_in = m_ref.area();

        // N2 ownership: take without cloning when unpinned (all validation passed above, so Asset stays untouched on Err).
        let mut m = std::mem::take(cx.asset.tri_mut()?);
        // If `creases` is bound, its vertex indices refer to `m` as handed in; otherwise split pinch vertices like `decimate.qem`.
        // `split_pinch_vertices` only appends vertex copies and never reorders or drops faces, so `face_weights` stays aligned.
        let pinch = if bound_creases.is_none() && ctl.is_none() { m.split_pinch_vertices() } else { 0 };
        let dp = qem_vis_decimate_params(
            qp,
            face_weights,
            bound_creases,
            ctl,
            qp.stall_guard.as_ref().and_then(|s| s.resolve()),
        );
        let part_areas = crate::drivers::decimate::PartAreas::of(&m);
        let (out_mesh, st, det) = try_decimate_detailed(&m, &dp)?;
        drop(m);

        let (mut hidden_in, mut ramp_in, mut visible_in) = (0i64, 0i64, 0i64);
        let (mut collapsed_hidden, mut collapsed_ramp, mut collapsed_visible) = (0i64, 0i64, 0i64);
        let (mut kept_hidden, mut kept_ramp, mut kept_visible) = (0i64, 0i64, 0i64);
        for (f, &s) in vis.score.iter().enumerate() {
            let sf = s as f64;
            let alive = det.face_alive.get(f).copied().unwrap_or(false);
            if sf <= qp.vis_low {
                hidden_in += 1;
                if alive {
                    kept_hidden += 1;
                } else {
                    collapsed_hidden += 1;
                }
            } else if sf >= qp.vis_high {
                visible_in += 1;
                if alive {
                    kept_visible += 1;
                } else {
                    collapsed_visible += 1;
                }
            } else {
                ramp_in += 1;
                if alive {
                    kept_ramp += 1;
                } else {
                    collapsed_ramp += 1;
                }
            }
        }

        let (faces_out, verts_out) = (out_mesh.n_faces(), out_mesh.n_verts());
        let area_out = out_mesh.area();
        let pred_err_sqrt_qem = st.max_error.max(0.0).sqrt();
        let pred_err_world = det.max_norm_error_sq.max(0.0).sqrt();
        let inv_d = if diag > 0.0 { 1.0 / diag } else { 0.0 };
        let pred_err_rel_d = pred_err_world * inv_d;
        let measured_disp_max_rel_d = det.max_collapse_disp * inv_d;
        let measured_disp_rms_rel_d = if st.collapses > 0 {
            (det.sum_collapse_disp_sq / st.collapses as f64).sqrt() * inv_d
        } else {
            0.0
        };
        let inv_fo = if faces_out > 0 { 1.0 / faces_out as f64 } else { 0.0 };

        let counts = BTreeMap::from([
            ("pinch_vertices_split".to_string(), pinch as i64),
            ("collapses".to_string(), st.collapses as i64),
            ("refused".to_string(), st.refused as i64),
            ("hidden_faces_in".to_string(), hidden_in),
            ("ramp_faces_in".to_string(), ramp_in),
            ("visible_faces_in".to_string(), visible_in),
            ("collapsed_hidden_faces".to_string(), collapsed_hidden),
            ("collapsed_ramp_faces".to_string(), collapsed_ramp),
            ("collapsed_visible_faces".to_string(), collapsed_visible),
            ("kept_hidden_faces".to_string(), kept_hidden),
            ("kept_ramp_faces".to_string(), kept_ramp),
            ("kept_visible_faces".to_string(), kept_visible),
        ]);
        let quality = BTreeMap::from([
            ("pred_err_sqrt_qem".to_string(), pred_err_sqrt_qem),
            ("pred_err_world".to_string(), pred_err_world),
            ("pred_err_rel_d".to_string(), pred_err_rel_d),
            ("measured_collapse_disp_max".to_string(), det.max_collapse_disp),
            ("measured_collapse_disp_max_rel_d".to_string(), measured_disp_max_rel_d),
            ("measured_collapse_disp_rms_rel_d".to_string(), measured_disp_rms_rel_d),
            ("area_in".to_string(), area_in),
            ("area_out".to_string(), area_out),
            ("kept_visible_face_share".to_string(), kept_visible as f64 * inv_fo),
            ("kept_hidden_face_share".to_string(), kept_hidden as f64 * inv_fo),
        ]);
        let mut detail = json!({
            "pinch_vertices_split": pinch,
            "stats": st,
            "bbox_diag": diag,
            "weights": {
                "w_floor": qp.w_floor,
                "vis_low": qp.vis_low,
                "vis_high": qp.vis_high,
                "min_weight": w_min,
                "max_weight": w_max,
            },
            "regions": {
                "hidden_faces_in": hidden_in,
                "ramp_faces_in": ramp_in,
                "visible_faces_in": visible_in,
                "collapsed_hidden_faces": collapsed_hidden,
                "collapsed_ramp_faces": collapsed_ramp,
                "collapsed_visible_faces": collapsed_visible,
                "kept_hidden_faces": kept_hidden,
                "kept_ramp_faces": kept_ramp,
                "kept_visible_faces": kept_visible,
            },
            "error": {
                "pred_err_sqrt_qem": pred_err_sqrt_qem,
                "pred_err_world": pred_err_world,
                "pred_err_rel_d": pred_err_rel_d,
                "measured_collapse_disp_max": det.max_collapse_disp,
                "measured_collapse_disp_max_rel_d": measured_disp_max_rel_d,
                "measured_collapse_disp_rms_rel_d": measured_disp_rms_rel_d,
            },
        });

        // FYM-FIX328: only when whole parts disappeared
        if let Some(v) = part_areas.vanished(&det.face_alive) {
            detail["vanished_parts"] = json!({ "input_parts": v.input_parts, "count": v.count, "area_share": v.area_share });
        }
        if let Some(r) = &det.controls {
            detail["controls"] = serde_json::to_value(r).map_err(|e| Error::Invalid(format!("{}: {e}", QEM_VIS_INFO.id)))?;
        }
        cx.asset.replace_surface(Surface::Tri(Arc::new(out_mesh)));
        Ok(Report {
            faces_in,
            faces_out,
            verts_out,
            counts,
            quality,
            detail,
            ..Report::default()
        })
    }
}
