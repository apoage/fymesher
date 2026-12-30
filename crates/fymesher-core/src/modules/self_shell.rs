//! `skin.self_shell` (FYM-GM3): remove the hidden inner layer of a SELF offset shell (one closed component whose wall
//! is two thin layers with a hidden gap) and bridge the rim loops the removal opens: [`crate::self_shell`]. Faces are
//! chosen by the `diagnose` layers measure (FYM-DG2, thin self layer) AND visibility (hidden); a component is left
//! unchanged when its rim cannot be closed into a closed, oriented, edge-manifold surface (the report says why).

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::asset::Surface;
use crate::bounds::reject_unknown_fields;
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx,
};
use crate::self_shell::{self_shell, SelfShellParams};
use crate::Result;

/// Wrapper module for [`self_shell`].
pub struct SelfShell;

/// Registered instance of [`SelfShell`].
pub static SKIN_SELF_SHELL: SelfShell = SelfShell;

static INFO: ModuleInfo = ModuleInfo {
    id: "skin.self_shell",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::DoubleShellGenerated],
    connectivity: Connectivity::Neighbourhood,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Remove the hidden inner layer of a self offset shell (thin self layer AND hidden) and bridge the rim loops; components it cannot close stay unchanged",
    catalogue: &["RP3"],
    bytes_per_tri: 300.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "min_region_share", ty: "f64", default: "0.01", doc: "a hidden thin region goes only when it holds at least this share of its component's area (0..=1)" },
    ParamDoc { name: "max_bridge_rel", ty: "f64", default: "0.1", doc: "rim loops pair when their mean nearest-vertex distance is at most this x the component's bbox diagonal (0..=0.5)" },
    ParamDoc { name: "max_loops", ty: "usize", default: "64", doc: "more rim loops per component than this: refused (2..=10000)" },
    // FYM-GM4 opt-in keys `per_region` (bool) and `drop_debris_below` (f64 share) are not written while off (default
    // canonical bytes), so like clean.t210's opt-in keys they are not listed here: `parse_params` adds them to the schema
    // and `crate::self_shell::SelfShellParams` documents them.
];

impl Module for SelfShell {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(SelfShellParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        if !v.is_null() {
            // the opt-in keys are not written while off (default bytes), so the schema adds them
            let mut schema = self.default_params();
            if let Some(o) = schema.as_object_mut() {
                o.insert("per_region".into(), json!(false));
                o.insert("drop_debris_below".into(), json!(0.0));
                // FYM-GM4c: same rule
                o.insert("drop_hidden_debris".into(), json!(0.0));
                // FYM-GM4d: same rule
                o.insert("min_weight_fill".into(), json!(false));
            }
            reject_unknown_fields(INFO.id, v, &schema)?;
        }
        let p = parse_typed::<SelfShellParams>(INFO.id, v)?;
        p.get::<SelfShellParams>()?.validate(INFO.id)?;
        Ok(p)
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        crate::io::validate(cx.asset.tri()?)?;
        let sp = p.get::<SelfShellParams>()?;
        let m = cx.asset.tri()?;
        let faces_in = m.n_faces();
        let (out, _faces, rep) = self_shell(m, sp)?;
        let (faces_out, verts_out) = (out.n_faces(), out.n_verts());
        let counts = BTreeMap::from([
            ("thin_self_faces".to_string(), rep.thin_self_faces as i64),
            ("hidden_thin_faces".to_string(), rep.hidden_thin_faces as i64),
            ("regions_removed".to_string(), rep.regions_removed as i64),
            ("components_changed".to_string(), rep.components_changed as i64),
            ("faces_removed".to_string(), rep.faces_removed as i64),
            ("bridge_faces".to_string(), rep.bridge_faces as i64),
            ("refused".to_string(), rep.refused.values().sum::<usize>() as i64),
        ]);
        let mut counts = counts;
        if sp.per_region {
            counts.insert("regions_bridged".into(), rep.regions_bridged as i64);
            counts.insert("regions_capped".into(), rep.regions_capped as i64);
            counts.insert("regions_refused".into(), rep.regions_refused.values().sum::<usize>() as i64);
            if sp.min_weight_fill {
                counts.insert("regions_filled".into(), rep.regions_filled as i64);
            }
        }
        if sp.drop_debris_below > 0.0 {
            counts.insert("debris_components_dropped".into(), rep.debris_components_dropped as i64);
            counts.insert("debris_components_kept_visible".into(), rep.debris_components_kept_visible as i64);
            if sp.drop_hidden_debris > 0.0 {
                counts.insert("debris_components_dropped_hidden".into(), rep.debris_components_dropped_hidden as i64);
            }
        }
        let mut warnings = Vec::new();
        for (why, n) in &rep.refused {
            if why.starts_with("rim_") || why.starts_with("bridge_") {
                warnings.push(format!("skin.self_shell: {n} component(s) left unchanged: {why}"));
            }
        }
        let detail = serde_json::to_value(&rep)?;
        cx.asset.replace_surface(Surface::Tri(Arc::new(out)));
        Ok(Report { faces_in, faces_out, verts_out, counts, warnings, detail, ..Report::default() })
    }
}
