//! `skin.outer` (FYM-GM1b step 1): ONE closed outer skin for closed interpenetrating components (generated meshes'
//! "metaball" look): `skin::outer_skin`: exact-predicate triangle-triangle cuts, cut faces re-triangulated (constrained
//! Delaunay), patches classified by the generalized winding number (Jacobson et al. 2013), buried parts removed;
//! original triangles outside are kept, cut triangles carry their source face's attributes.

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
use crate::skin::{outer_skin, SkinParams};
use crate::Result;

/// Wrapper module for [`outer_skin`].
pub struct OuterSkin;

/// Registered instance of [`OuterSkin`].
pub static SKIN_OUTER: OuterSkin = OuterSkin;

static INFO: ModuleInfo = ModuleInfo {
    id: "skin.outer",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::DoubleShellGenerated, ProblemClass::RawSoup],
    connectivity: Connectivity::Neighbourhood,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "One closed outer skin of closed interpenetrating parts: exact cuts + winding-number classification (union); buried parts removed; open sheets untouched",
    catalogue: &["RP3"],
    bytes_per_tri: 400.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "cut", ty: "bool", default: "true", doc: "cut and merge closed parts whose surfaces cross" },
    ParamDoc { name: "drop_buried", ty: "bool", default: "true", doc: "drop closed parts fully inside another closed part" },
    ParamDoc { name: "max_components", ty: "usize", default: "4096", doc: "closed parts that take part, largest volume first (1..=100000)" },
];

impl Module for OuterSkin {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(SkinParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        if !v.is_null() {
            // FYM-A14 / FYM-A14v: `keep_vertex_ids` is skipped from `default_params` while false so default canonical
            // params and their hash keep their bytes, while recipe steps on every path may set it (docs/API.md).
            let mut filtered = v.clone();
            if let Some(obj) = filtered.as_object_mut() {
                obj.remove("keep_vertex_ids");
            }
            reject_unknown_fields(INFO.id, &filtered, &self.default_params())?;
        }
        let p = parse_typed::<SkinParams>(INFO.id, v)?;
        p.get::<SkinParams>()?.validate(INFO.id)?;
        Ok(p)
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        crate::io::validate(cx.asset.tri()?)?;
        let sp = p.get::<SkinParams>()?;
        let m = cx.asset.tri()?;
        let faces_in = m.n_faces();
        let (out, _faces, rep) = outer_skin(m, sp)?;
        let (faces_out, verts_out) = (out.n_faces(), out.n_verts());
        let counts = BTreeMap::from([
            ("components_in".to_string(), rep.components_in as i64),
            ("components_out".to_string(), rep.components_out as i64),
            ("closed_components".to_string(), rep.closed_components as i64),
            ("merged".to_string(), rep.merged as i64),
            ("buried_dropped".to_string(), rep.buried_dropped as i64),
            ("failed_pairs".to_string(), rep.failed_pairs as i64),
            ("faces_cut".to_string(), rep.faces_cut as i64),
            ("boundary_edges_out".to_string(), rep.boundary_edges_out as i64),
        ]);
        let quality = BTreeMap::from([("max_perturb_rel".to_string(), rep.max_perturb_rel)]);
        let mut warnings = Vec::new();
        if rep.failed_pairs > 0 {
            warnings.push(format!("skin.outer: {} part pairs stayed separate (degenerate contact or a non-manifold result)", rep.failed_pairs));
        }
        let detail = serde_json::to_value(&rep)?;
        cx.asset.replace_surface(Surface::Tri(Arc::new(out)));
        Ok(Report { faces_in, faces_out, verts_out, counts, quality, warnings, detail, ..Report::default() })
    }
}
