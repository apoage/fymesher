//! `cull.hidden_components`: visibility-based connected-component culling (FYM-D1).
//!
//! Removes edge-connected components whose visible area share (from a required [`Analysis::Visibility`] slot) falls
//! below `min_vis_area_share`, keeping partly visible components whole and protecting the `keep_largest` most-visible
//! components. Provides the filtered [`Analysis::Visibility`] on the surviving faces so downstream modules reuse the
//! visibility analysis without re-casting rays.

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::asset::{Analysis, AnalysisKind, Surface};
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, InputSlot, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx, SlotScope,
};
use crate::multipart::{cull_hidden_components, CullHiddenParams};
use crate::{Error, Result};

/// Visibility-based hidden connected-component culling (`cull.hidden_components`).
pub struct CullHiddenComponents;

/// Registered instance of [`CullHiddenComponents`].
pub static CULL_HIDDEN_COMPONENTS: CullHiddenComponents = CullHiddenComponents;

static INFO: ModuleInfo = ModuleInfo {
    id: "cull.hidden_components",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::MixedAssembly, ProblemClass::DoubleShellGenerated, ProblemClass::Any],
    connectivity: Connectivity::Neighbourhood,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Drop edge-connected components whose visible area share falls below a threshold",
    catalogue: &["H02"],
    bytes_per_tri: 80.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc {
        name: "min_vis_area_share",
        ty: "f64",
        default: "0.15",
        doc: "drop non-protected components with visible area share < threshold (0..=1; 0 = off)",
    },
    ParamDoc {
        name: "face_vis_threshold",
        ty: "f64",
        default: "0.05",
        doc: "per-face visibility score threshold to count as visible (0..=1; 0 = score > 0)",
    },
    ParamDoc {
        name: "keep_largest",
        ty: "usize",
        default: "1",
        doc: "number of most-visible components always protected from culling (1..=1024)",
    },
];

impl Module for CullHiddenComponents {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(CullHiddenParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<CullHiddenParams>(INFO.id, v)?;
        p.get::<CullHiddenParams>()?.validate(INFO.id)?;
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
        let cp = p.get::<CullHiddenParams>()?;
        let Analysis::Visibility(vis) = cx.inputs.require("vis")? else {
            return Err(Error::Recipe(format!("{}: input 'vis' must be Visibility", INFO.id)));
        };
        let vis = Arc::clone(vis);
        let m_ref = cx.asset.tri()?;
        let faces_in = m_ref.n_faces();
        let (out_mesh, out_vis, rep) = cull_hidden_components(m_ref, &vis, cp)?;

        let (faces_out, verts_out) = (out_mesh.n_faces(), out_mesh.n_verts());
        if rep.dropped_components > 0 {
            cx.asset.replace_surface(Surface::Tri(Arc::new(out_mesh)));
        }
        cx.provide(AnalysisKind::Visibility, Analysis::Visibility(Arc::new(out_vis)))?;

        let counts = BTreeMap::from([
            ("components_in".to_string(), rep.components_in as i64),
            ("components_out".to_string(), rep.components_out as i64),
            ("dropped_components".to_string(), rep.dropped_components as i64),
            ("dropped_tris".to_string(), rep.dropped_tris as i64),
        ]);
        let quality = BTreeMap::from([
            ("dropped_area".to_string(), rep.dropped_area),
            ("dropped_area_share".to_string(), rep.dropped_area_share),
            ("kept_area".to_string(), rep.kept_area),
            ("kept_vis_area_share".to_string(), rep.kept_vis_area_share),
        ]);
        let detail = json!({
            "params": cp,
            "report": rep,
        });
        Ok(Report { faces_in, faces_out, verts_out, counts, quality, detail, ..Report::default() })
    }
}
