//! `analysis.visibility`: per-face ray-escape visibility and hidden-share measures (`drivers::visibility`).

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Value};

use crate::asset::{Analysis, AnalysisKind};
use crate::drivers::visibility::{check_views, visibility_on_mesh};
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx,
};
use crate::visibility::{params_json, VisParams, WORK_BYTES_PER_FACE};
use crate::{Error, Result};

/// Per-face visibility analysis producing [`Analysis::Visibility`] and hidden-share [`Analysis::Measures`].
pub struct AnalysisVisibility;

/// Registered instance of [`AnalysisVisibility`].
pub static ANALYSIS_VISIBILITY: AnalysisVisibility = AnalysisVisibility;

static INFO: ModuleInfo = ModuleInfo {
    id: "analysis.visibility",
    version: 1,
    kind: ModuleKind::Analysis,
    classes: &[ProblemClass::DoubleShellGenerated, ProblemClass::Any],
    connectivity: Connectivity::SurfaceOnly,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Per-face ray-escape visibility score and hidden-area / inner-only-skin share",
    catalogue: &["H02"],
    bytes_per_tri: 150.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "dirs", ty: "usize", default: "64", doc: "view directions (sphere: even, 2..=4096; cone: 1..=4096)" },
    ParamDoc { name: "seed", ty: "u64", default: "20261201", doc: "deterministic view-set rotation seed" },
    ParamDoc { name: "eps", ty: "Option<f64>", default: "null", doc: "ray origin offset along normal (> 0; null = 1e-4 x bbox diagonal)" },
    ParamDoc { name: "views", ty: "ViewSet", default: "{\"kind\":\"sphere\"}", doc: "view set: sphere | cone | views (<= 4096)" },
    ParamDoc { name: "ground_z", ty: "Option<f64>", default: "null", doc: "optional ground plane z height (finite)" },
    ParamDoc { name: "ground_tol", ty: "f64", default: "0.01", doc: "ground plane tolerance in mesh units (>= 0)" },
];

impl Module for AnalysisVisibility {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(VisParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<VisParams>(INFO.id, v)?;
        // N3: validate views & bounds during recipe validation BEFORE `Asset::load` reads any mesh
        check_views(p.get::<VisParams>()?).map_err(|e| {
            let msg = match e {
                Error::Invalid(m) => m,
                other => other.to_string(),
            };
            Error::Invalid(format!("{}: params: {msg}", INFO.id))
        })?;
        Ok(p)
    }

    fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
        vec![AnalysisKind::Visibility, AnalysisKind::Measures]
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let vp = p.get::<VisParams>()?;
        let m = cx.asset.tri()?;
        crate::io::validate(m)?;
        let ev = visibility_on_mesh(m, vp, Instant::now())?;
        let never = ev.hidden.hidden.first().cloned().unwrap_or_default();
        let meas = BTreeMap::from([
            ("hidden_area_share".to_string(), never.area_share),
            ("hidden_count_share".to_string(), never.count_share),
            ("inner_only_area_share".to_string(), ev.hidden.inner_only.area_share),
            ("mean_score".to_string(), ev.hidden.mean_score),
        ]);
        let pjson = params_json(vp, &ev.vis);
        let detail = json!({
            "faces": m.n_faces(),
            "vertices": m.n_verts(),
            "params": pjson,
            "directions": ev.vis.directions,
            "views_per_side_max": ev.vis.views_per_side_max,
            "hidden_share": ev.hidden,
            "work_bytes_per_face": WORK_BYTES_PER_FACE,
        });
        let counts = BTreeMap::from([
            ("directions".to_string(), ev.vis.directions as i64),
            ("never_seen_faces".to_string(), never.faces as i64),
            ("components".to_string(), ev.hidden.components as i64),
            ("components_fully_hidden".to_string(), ev.hidden.components_fully_hidden as i64),
        ]);
        let quality = meas.clone();
        let (faces, verts) = (m.n_faces(), m.n_verts());
        cx.provide(AnalysisKind::Visibility, Analysis::Visibility(Arc::new(ev.vis)))?;
        cx.provide(AnalysisKind::Measures, Analysis::Measures(Arc::new(meas)))?;
        Ok(Report {
            faces_in: faces,
            faces_out: faces,
            verts_out: verts,
            counts,
            quality,
            detail,
            ..Report::default()
        })
    }
}
