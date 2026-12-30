//! `cull.crumbs`: budget-tied small-island / crumb drop (FYM-D1).
//!
//! Removes edge-connected components too small to survive at `target_faces` without shattering into shards —
//! either because their bounding-box diagonal falls below the budget-derived equilateral edge scale
//! (`min_diag_edges * L_target`, or an explicit screen-pixel floor `min_px / screen_px * D`) or because their
//! proportional visible-area budget share falls below the tetra-class floor `min_component_tris`. Never drops
//! the `keep_largest` most-visible components, and forwards filtered [`Analysis::Visibility`] to downstream steps.

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::asset::{Analysis, AnalysisKind, Surface};
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, InputSlot, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx, SlotScope,
};
use crate::multipart::{drop_crumbs, DropCrumbsParams};
use crate::{Error, Result};

/// Budget-tied small-island / crumb drop (`cull.crumbs`).
pub struct CullCrumbs;

/// Registered instance of [`CullCrumbs`].
pub static CULL_CRUMBS: CullCrumbs = CullCrumbs;

static INFO: ModuleInfo = ModuleInfo {
    id: "cull.crumbs",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::MixedAssembly, ProblemClass::RawSoup, ProblemClass::Any],
    connectivity: Connectivity::Neighbourhood,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Drop sub-scale / sub-budget island components tied to target_faces, protecting the largest k",
    catalogue: &["H02", "S01"],
    bytes_per_tri: 80.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "target_faces", ty: "usize", default: "50000", doc: "target triangle budget (1..=1e7)" },
    ParamDoc {
        name: "min_component_tris",
        ty: "usize",
        default: "6",
        doc: "tetra-class minimum triangle floor per surviving component (1..=10000)",
    },
    ParamDoc {
        name: "min_diag_edges",
        ty: "f64",
        default: "0.75",
        doc: "diagonal floor as a multiple of L_target = sqrt(4*A_vis/(sqrt(3)*target_faces)) (0..=1e6; 0 = off)",
    },
    ParamDoc {
        name: "min_px",
        ty: "f64",
        default: "0.0",
        doc: "optional screen-pixel diagonal floor d/D < min_px/screen_px (0..=1e6; 0 = off)",
    },
    ParamDoc {
        name: "screen_px",
        ty: "f64",
        default: "512.0",
        doc: "reference viewport height in pixels for min_px (> 0, <= 1e6)",
    },
    ParamDoc {
        name: "face_vis_threshold",
        ty: "f64",
        default: "0.05",
        doc: "per-face visibility score threshold for visible area (0..=1; 0 = score > 0)",
    },
    ParamDoc {
        name: "keep_largest",
        ty: "usize",
        default: "1",
        doc: "number of most-visible components always protected from culling (1..=1024)",
    },
];

impl Module for CullCrumbs {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(DropCrumbsParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<DropCrumbsParams>(INFO.id, v)?;
        p.get::<DropCrumbsParams>()?.validate(INFO.id)?;
        Ok(p)
    }

    fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
        vec![InputSlot { name: "vis", kind: AnalysisKind::Visibility, scope: SlotScope::Main, required: true }]
    }

    fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
        vec![AnalysisKind::Visibility]
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let dp = p.get::<DropCrumbsParams>()?;
        let Analysis::Visibility(vis) = cx.inputs.require("vis")? else {
            return Err(Error::Recipe(format!("{}: input 'vis' must be Visibility", INFO.id)));
        };
        let vis = Arc::clone(vis);
        let m_ref = cx.asset.tri()?;
        let faces_in = m_ref.n_faces();
        let (out_mesh, out_vis_opt, rep) = drop_crumbs(m_ref, Some(&vis), dp)?;
        let out_vis = out_vis_opt.expect("vis was Some");

        let (faces_out, verts_out) = (out_mesh.n_faces(), out_mesh.n_verts());
        if rep.dropped_components > 0 {
            cx.asset.replace_surface(Surface::Tri(Arc::new(out_mesh)));
        }
        cx.provide(AnalysisKind::Visibility, Analysis::Visibility(Arc::new(out_vis)))?;

        let counts = BTreeMap::from([
            ("components_in".to_string(), rep.components_in as i64),
            ("components_out".to_string(), rep.components_out as i64),
            ("dropped_components".to_string(), rep.dropped_components as i64),
            ("dropped_by_diag".to_string(), rep.dropped_by_diag as i64),
            ("dropped_by_budget_floor".to_string(), rep.dropped_by_budget_floor as i64),
            ("dropped_tris".to_string(), rep.dropped_tris as i64),
        ]);
        let quality = BTreeMap::from([
            ("dropped_area".to_string(), rep.dropped_area),
            ("dropped_area_share".to_string(), rep.dropped_area_share),
            ("l_target".to_string(), rep.l_target),
            ("diag_floor".to_string(), rep.diag_floor),
            ("diag_floor_rel".to_string(), rep.diag_floor_rel),
            ("kept_vis_area_share".to_string(), rep.kept_vis_area_share),
        ]);
        let detail = json!({
            "params": dp,
            "report": rep,
        });
        Ok(Report { faces_in, faces_out, verts_out, counts, quality, detail, ..Report::default() })
    }
}
