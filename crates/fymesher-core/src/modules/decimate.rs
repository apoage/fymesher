//! `decimate.qem` and `decimate.work`: crease-aware QEM decimation and S1b working-copy decimation + defect fairing
//! through [`crate::drivers::decimate`].

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::asset::{Analysis, AnalysisKind, Surface};
use crate::bounds::{check_params, reject_unknown_fields};
use crate::decimate::{DecimateParams, WorkParams};
use crate::drivers::decimate::{decimate as run_decimate_driver, decimate_params, DecimateMode, DecimateRun};
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, InputSlot, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx, SlotScope,
};
use crate::{Error, Result};

// ------------------------------------------------------------------------------------------------ decimate.qem

/// Serde wrapper around the scalar fields of [`DecimateParams`] (ROUTER_v02 1.5; `DecimateParams` itself is owned by
/// lane L5).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct QemParams {
    /// Target output triangle count (`>= 1`).
    pub target_faces: usize,
    /// Dihedral crease angle threshold in degrees (`0..=180`).
    pub crease_deg: f64,
    /// Crease / boundary constraint-plane weight (finite).
    pub crease_weight: f64,
    /// Maximum allowed face-normal turn per collapse in degrees (`0..=180`).
    pub max_normal_turn_deg: f64,
    /// Short-edge priority threshold in mesh units (`>= 0`, `0` = off).
    pub min_edge: f64,
    /// Minimum allowed triangle angle after collapse in degrees (`0..=180`, `0` = off).
    pub min_angle_deg: f64,
    /// FYM-X2: native collapse controls (locked vertices, per-edge cost multipliers, protected curves; schema in
    /// [`crate::decimate_controls`]); vertex ids index the mesh handed to the module; no pinch split runs with
    /// controls. Absent = byte-identical to main (not in the default params).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub controls: Option<crate::decimate_controls::DecimateControls>,
    /// FYM-E1: error bound of the QEM loop (`true`, `false` or `{k, window, refused_share, max_error}`; see
    /// [`crate::decimate::StallGuard`]). Absent = off (byte-identical to main), except with `--attributes`, where
    /// absent = on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stall_guard: Option<crate::decimate::StallGuardSpec>,
    /// FYM-FIX319 / FIX333: the run stops before the first collapse that would take the volume of any closed part,
    /// whichever way its faces are wound, below [`crate::decimate::RECOVERY_MIN_VOLUME_RATIO`]; open parts are not
    /// protected and are counted in the report. `true` continues to the budget. Absent = `false` (not in the default
    /// params).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub allow_volume_loss: bool,
}

impl Default for QemParams {
    fn default() -> Self {
        let d = DecimateParams::default();
        QemParams {
            target_faces: d.target_faces,
            crease_deg: d.crease_deg,
            crease_weight: d.crease_weight,
            max_normal_turn_deg: d.max_normal_turn_deg,
            min_edge: d.min_edge,
            min_angle_deg: d.min_angle_deg,
            controls: None,
            stall_guard: None,
            allow_volume_loss: false,
        }
    }
}

/// Crease-aware Garland-Heckbert QEM decimation (`drivers::decimate`).
pub struct DecimateQem;

/// Registered instance of [`DecimateQem`].
pub static DECIMATE_QEM: DecimateQem = DecimateQem;

static QEM_INFO: ModuleInfo = ModuleInfo {
    id: "decimate.qem",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::Preserving,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Pinch-vertex split + crease-aware Garland-Heckbert QEM triangle decimation",
    catalogue: &["S01"],
    bytes_per_tri: 225.0,
};

static QEM_DOC: &[ParamDoc] = &[
    ParamDoc { name: "target_faces", ty: "usize", default: "50000", doc: "target triangle count (>= 1)" },
    ParamDoc { name: "crease_deg", ty: "f64", default: "35.0", doc: "dihedral crease angle in degrees (0..=180)" },
    ParamDoc { name: "crease_weight", ty: "f64", default: "100.0", doc: "crease / boundary plane weight (finite)" },
    ParamDoc { name: "max_normal_turn_deg", ty: "f64", default: "60.0", doc: "maximum face-normal turn per collapse (0..=180)" },
    ParamDoc { name: "min_edge", ty: "f64", default: "0.0", doc: "short-edge priority threshold in mesh units (>= 0)" },
    ParamDoc { name: "min_angle_deg", ty: "f64", default: "0.0", doc: "minimum post-collapse triangle angle in degrees (0..=180)" },
];

fn validate_qem(qp: &QemParams) -> Result<()> {
    let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{}: params: {f} {msg}", QEM_INFO.id)));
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
    if !qp.crease_weight.is_finite() {
        return bad("crease_weight", "must be finite");
    }
    if !(qp.min_edge.is_finite() && qp.min_edge >= 0.0) {
        return bad("min_edge", "must be finite and >= 0");
    }
    if let Some(c) = &qp.controls {
        c.validate_shape(&format!("{}: params: controls", QEM_INFO.id))?;
    }
    if let Some(g) = qp.stall_guard.as_ref().and_then(|s| s.resolve()) {
        g.validate(&format!("{}: params", QEM_INFO.id))?;
    }
    Ok(())
}

impl Module for DecimateQem {
    fn info(&self) -> &'static ModuleInfo {
        &QEM_INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        QEM_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(QemParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<QemParams>(QEM_INFO.id, v)?;
        validate_qem(p.get::<QemParams>()?)?;
        Ok(p)
    }

    fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
        vec![InputSlot { name: "creases", kind: AnalysisKind::Features, scope: SlotScope::Main, required: false }]
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        crate::io::validate(cx.asset.tri()?)?;
        let qp = p.get::<QemParams>()?;
        let bound_creases = match cx.inputs.get("creases") {
            Some(Analysis::Features(fs)) => Some(fs.edges.clone()),
            _ => None,
        };
        let faces_in = cx.asset.surface().n_faces();
        // FYM-T38: file ids (or `"ids": "step"`) resolved to the mesh as handed in
        let ctl = match &qp.controls {
            Some(c) => Some(c.resolve_for_step(&format!("{}: params: controls", QEM_INFO.id), cx.asset, cx.reg)?),
            None => None,
        };
        if let Some(c) = &ctl {
            // ids index the mesh as handed in: checked before the surface is taken (Asset untouched on Err)
            c.validate(&format!("{}: params: controls", QEM_INFO.id), cx.asset.tri()?)?;
        }
        // N2 ownership: take without cloning when unpinned
        let m = std::mem::take(cx.asset.tri_mut()?);
        let d_def = DecimateParams::default();
        let mut ctl_report = None;
        // FYM-FIX319 / FIX333: the volume bound of each closed part
        let volume_floor = (!qp.allow_volume_loss).then_some(crate::decimate::RECOVERY_MIN_VOLUME_RATIO);
        let guard = qp.stall_guard.as_ref().and_then(|s| s.resolve());
        let plain_cli = bound_creases.is_none()
            && ctl.is_none()
            && guard.is_none()
            && qp.max_normal_turn_deg == d_def.max_normal_turn_deg
            && qp.min_edge == d_def.min_edge
            && qp.min_angle_deg == d_def.min_angle_deg;
        // FYM-FIX328: for the controls path, whose run does not say which parts disappeared
        let part_areas = ctl.is_some().then(|| crate::drivers::decimate::PartAreas::of(&m));
        let mut vanished_ctl = None;
        let out = if let Some(c) = &ctl {
            // FYM-X2: no pinch split (the ids index `m` as handed in); the detailed run carries the controls report
            let dp = DecimateParams {
                target_faces: qp.target_faces,
                crease_deg: qp.crease_deg,
                crease_weight: qp.crease_weight,
                max_normal_turn_deg: qp.max_normal_turn_deg,
                crease_edges: bound_creases,
                min_edge: qp.min_edge,
                min_angle_deg: qp.min_angle_deg,
                controls: Some(c.clone()),
                stall_guard: guard.clone(),
                volume_floor,
                zero_ties_by_length: true, // FYM-D3
                ..Default::default()
            };
            let (d, st, det) = crate::decimate::try_decimate_detailed(&m, &dp)?;
            ctl_report = det.controls;
            vanished_ctl = part_areas.as_ref().and_then(|p| p.vanished(&det.face_alive));
            crate::drivers::decimate::DecimateOut { mesh: d, pinch_vertices_split: 0, run: DecimateRun::Plain(st), volume: None, vanished: None }
        } else if plain_cli {
            let mut mode = DecimateMode::plain_legacy(qp.crease_deg, qp.crease_weight);
            if let DecimateMode::Plain { volume_floor: f, .. } = &mut mode {
                *f = volume_floor;
            }
            run_decimate_driver(m, qp.target_faces, mode)
        } else {
            // If `creases` is bound, its vertex indices refer to `m` as handed in: do not renumber vertices via pinch split.
            let split = bound_creases.is_none();
            decimate_params(
                m,
                split,
                &DecimateParams {
                    target_faces: qp.target_faces,
                    crease_deg: qp.crease_deg,
                    crease_weight: qp.crease_weight,
                    max_normal_turn_deg: qp.max_normal_turn_deg,
                    crease_edges: bound_creases,
                    min_edge: qp.min_edge,
                    min_angle_deg: qp.min_angle_deg,
                    stall_guard: guard.clone(),
                    volume_floor,
                    zero_ties_by_length: true, // FYM-D3
                    ..Default::default()
                },
                0,
            )
        };
        let (faces_out, verts_out, pinch) = (out.mesh.n_faces(), out.mesh.n_verts(), out.pinch_vertices_split);
        let mut detail = match &out.run {
            DecimateRun::Plain(st) => json!({ "pinch_vertices_split": pinch, "stats": st }),
            DecimateRun::Work { params, stats } => json!({ "pinch_vertices_split": pinch, "work_params": params, "work": stats }),
        };
        if let Some(r) = &ctl_report {
            detail["controls"] = serde_json::to_value(r).map_err(|e| Error::Invalid(format!("{}: {e}", QEM_INFO.id)))?;
        }
        // FYM-FIX328: only when whole parts disappeared (other runs keep their report)
        if let Some(v) = out.vanished.or(vanished_ctl) {
            detail["vanished_parts"] = json!({ "input_parts": v.input_parts, "count": v.count, "area_share": v.area_share });
        }
        let (collapses, refused) = match &out.run {
            DecimateRun::Plain(st) => (st.collapses as i64, st.refused as i64),
            DecimateRun::Work { stats, .. } => (stats.decimate.collapses as i64, stats.decimate.refused as i64),
        };
        cx.asset.replace_surface(Surface::Tri(Arc::new(out.mesh)));
        Ok(Report {
            faces_in,
            faces_out,
            verts_out,
            counts: BTreeMap::from([
                ("pinch_vertices_split".to_string(), pinch as i64),
                ("collapses".to_string(), collapses),
                ("refused".to_string(), refused),
            ]),
            detail,
            ..Report::default()
        })
    }
}

// ------------------------------------------------------------------------------------------------ decimate.work

/// S1b working copy: pinch split + feature-chain QEM decimation + defect fairing (`drivers::decimate` `DecimateMode::Work`).
pub struct DecimateWork;

/// Registered instance of [`DecimateWork`].
pub static DECIMATE_WORK: DecimateWork = DecimateWork;

static WORK_INFO: ModuleInfo = ModuleInfo {
    id: "decimate.work",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::Preserving,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "S1b working copy: pinch split, feature-chain QEM decimation and fold/cone defect fairing",
    catalogue: &["S01"],
    bytes_per_tri: 240.0,
};

static WORK_DOC: &[ParamDoc] = &[
    ParamDoc { name: "target_faces", ty: "usize", default: "16000", doc: "target triangle count (>= 1)" },
    ParamDoc { name: "creases", ty: "str", default: "\"chains\"", doc: "crease selection: dihedral | chains | none" },
    ParamDoc { name: "crease_deg", ty: "f64", default: "35.0", doc: "dihedral crease angle in degrees (0..=180)" },
    ParamDoc { name: "crease_weight", ty: "f64", default: "0.5", doc: "crease constraint-plane weight (finite)" },
    ParamDoc { name: "min_edge_rel", ty: "f64", default: "0.5", doc: "short-edge priority / target edge (>= 0)" },
    ParamDoc { name: "min_angle_deg", ty: "f64", default: "1.0", doc: "minimum triangle angle in degrees (0..=180)" },
    ParamDoc { name: "cluster_hops", ty: "usize", default: "2", doc: "feature-junction cluster hops (0..=1000)" },
    ParamDoc { name: "thin_chains", ty: "usize", default: "8", doc: "band-thinning rounds (0..=1000)" },
    ParamDoc { name: "fair", ty: "bool", default: "true", doc: "run defect fairing on the decimated working copy" },
    ParamDoc { name: "fold_flips", ty: "bool", default: "true", doc: "flip folded edges open before fairing" },
    ParamDoc { name: "confetti_faces", ty: "usize", default: "4", doc: "drop components with at most this many faces (0 = off)" },
];

fn validate_work(wp: &WorkParams) -> Result<()> {
    let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{}: params: {f} {msg}", WORK_INFO.id)));
    if wp.target_faces < 1 {
        return bad("target_faces", "must be >= 1, got 0");
    }
    for (name, deg) in [
        ("crease_deg", wp.crease_deg),
        ("min_angle_deg", wp.min_angle_deg),
        ("zone_fold_deg", wp.zone_fold_deg),
        ("zone_cone_deg", wp.zone_cone_deg),
        ("fair_params.fold_deg", wp.fair_params.fold_deg),
        ("fair_params.cone_deg", wp.fair_params.cone_deg),
        ("fair_params.corner_turn_deg", wp.fair_params.corner_turn_deg),
        ("fair_params.sliver_deg", wp.fair_params.sliver_deg),
    ] {
        if !(deg.is_finite() && (0.0..=180.0).contains(&deg)) {
            return bad(name, "must be finite and in 0..=180");
        }
    }
    for (name, x) in [
        ("crease_weight", wp.crease_weight),
        ("min_edge_rel", wp.min_edge_rel),
        ("max_shift_rel", wp.max_shift_rel),
        ("fair_params.lambda", wp.fair_params.lambda),
        ("fair_params.fold_weight", wp.fair_params.fold_weight),
        ("fair_params.sliver_area_rel", wp.fair_params.sliver_area_rel),
        ("fair_params.max_shift", wp.fair_params.max_shift),
    ] {
        if !x.is_finite() {
            return bad(name, "must be finite");
        }
    }
    if wp.min_edge_rel < 0.0 {
        return bad("min_edge_rel", "must be >= 0");
    }
    if wp.zone_rings > crate::bounds::MAX_ITERATIONS as i64 {
        return Err(Error::Invalid(format!(
            "{}: params: zone_rings {} is above the maximum {} (rings of the crevice zone)",
            WORK_INFO.id,
            wp.zone_rings,
            crate::bounds::MAX_ITERATIONS
        )));
    }
    check_params(&format!("{}: params", WORK_INFO.id), wp)
}

impl Module for DecimateWork {
    fn info(&self) -> &'static ModuleInfo {
        &WORK_INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        WORK_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(WorkParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        if !v.is_null() {
            reject_unknown_fields(WORK_INFO.id, v, &self.default_params())?;
        }
        let p = parse_typed::<WorkParams>(WORK_INFO.id, v)?;
        validate_work(p.get::<WorkParams>()?)?;
        Ok(p)
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        crate::io::validate(cx.asset.tri()?)?;
        let wp = p.get::<WorkParams>()?.clone();
        let faces_in = cx.asset.surface().n_faces();
        // N2 ownership: take without cloning when unpinned
        let m = std::mem::take(cx.asset.tri_mut()?);
        let out = run_decimate_driver(m, wp.target_faces, DecimateMode::Work(wp));
        let (faces_out, verts_out, pinch) = (out.mesh.n_faces(), out.mesh.n_verts(), out.pinch_vertices_split);
        let (detail, collapses) = match &out.run {
            DecimateRun::Work { params, stats } => (
                json!({ "pinch_vertices_split": pinch, "work_params": params, "work": stats }),
                stats.decimate.collapses as i64,
            ),
            DecimateRun::Plain(st) => (json!({ "pinch_vertices_split": pinch, "stats": st }), st.collapses as i64),
        };
        cx.asset.replace_surface(Surface::Tri(Arc::new(out.mesh)));
        Ok(Report {
            faces_in,
            faces_out,
            verts_out,
            counts: BTreeMap::from([
                ("pinch_vertices_split".to_string(), pinch as i64),
                ("collapses".to_string(), collapses),
            ]),
            detail,
            ..Report::default()
        })
    }
}
