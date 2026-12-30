//! `weld.components` (FYM-GM1 step 2): zip the open borders of patches that belong to one surface (colour / material
//! splits of generated meshes): `zip::zip_components`, Turk and Levoy 1994 border zippering (vertex snap + T-junction
//! split), only boundary vertices move, wedge attributes kept on both sides of the new interior seam.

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
use crate::zip::{carry_attrs, zip_components, ZipParams};
use crate::Result;

/// Wrapper module for [`zip_components`].
pub struct WeldComponents;

/// Registered instance of [`WeldComponents`].
pub static WELD_COMPONENTS: WeldComponents = WeldComponents;

static INFO: ModuleInfo = ModuleInfo {
    id: "weld.components",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::DoubleShellGenerated, ProblemClass::RawSoup],
    connectivity: Connectivity::Neighbourhood,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Zip coincident / near borders of split patches (Turk-Levoy 1994 zippering: snap + T-junction split); only boundary vertices move",
    catalogue: &["RP3"],
    bytes_per_tri: 160.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "edge_ratio", ty: "f64", default: "0.5", doc: "weld tolerance as a share of the shortest boundary edge at the vertex (0..=2)" },
    ParamDoc { name: "max_gap_rel", ty: "f64", default: "0.01", doc: "cap of a snap distance as a share of the bbox diagonal (0..=0.1)" },
    ParamDoc { name: "rounds", ty: "usize", default: "4", doc: "zip rounds; stops early when a round changes nothing (1..=64)" },
    ParamDoc { name: "t_split", ty: "bool", default: "true", doc: "split boundary edges at T-junctions before welding" },
    ParamDoc { name: "clip", ty: "bool", default: "true", doc: "Turk-Levoy clip first: peel the overlap band of a patch lying just behind another patch (FYM-GM1b)" },
];

impl Module for WeldComponents {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(ZipParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        if !v.is_null() {
            reject_unknown_fields(INFO.id, v, &self.default_params())?;
        }
        let p = parse_typed::<ZipParams>(INFO.id, v)?;
        p.get::<ZipParams>()?.validate(INFO.id)?;
        Ok(p)
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        crate::io::validate(cx.asset.tri()?)?;
        let zp = p.get::<ZipParams>()?;
        let m = cx.asset.tri()?;
        let faces_in = m.n_faces();
        // wedge tables (uv / normals / colours / materials / skin) must follow the zipped faces, not be dropped
        let w_in = cx.asset.attrs().filter(|w| !w.is_empty()).cloned();
        if let Some(w) = &w_in {
            w.validate(faces_in)?;
        }
        let (out, faces, rep) = zip_components(m, zp)?;
        let (faces_out, verts_out) = (out.n_faces(), out.n_verts());
        let counts = BTreeMap::from([
            ("boundary_edges_before".to_string(), rep.before.boundary_edges as i64),
            ("boundary_edges_after".to_string(), rep.after.boundary_edges as i64),
            ("boundary_loops_before".to_string(), rep.before.boundary_loops as i64),
            ("boundary_loops_after".to_string(), rep.after.boundary_loops as i64),
            ("components_before".to_string(), rep.before.components as i64),
            ("components_after".to_string(), rep.after.components as i64),
            ("nonmanifold_edges_after".to_string(), rep.after.nonmanifold_edges as i64),
            ("vertex_pairs".to_string(), rep.vertex_pairs as i64),
            ("t_splits".to_string(), rep.t_splits as i64),
            ("gaps_bridged".to_string(), rep.gaps_bridged as i64),
            ("clipped_faces".to_string(), rep.clipped_faces as i64),
        ]);
        let quality = BTreeMap::from([("max_snap".to_string(), rep.max_snap), ("max_snap_rel".to_string(), rep.max_snap_rel)]);
        let detail = serde_json::to_value(&rep)?;
        match w_in {
            Some(w) => cx.asset.replace_surface_with_attrs(Surface::Tri(Arc::new(out)), carry_attrs(&w, &faces))?,
            None => cx.asset.replace_surface(Surface::Tri(Arc::new(out))),
        }
        Ok(Report { faces_in, faces_out, verts_out, counts, quality, detail, ..Report::default() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::{Asset, Provenance};
    use crate::attrs::WedgeAttrs;
    use crate::mesh::TriMesh;
    use crate::module::{run_step, Inputs};
    use crate::registry::Registry;

    fn two_patches() -> TriMesh {
        TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.001, 0.0, 0.0], [2.0, 0.0, 0.0], [1.001, 1.0, 0.0]],
            vec![[0, 1, 2], [3, 4, 5]],
        )
    }

    #[test]
    fn defaults_match_descriptor_and_reject_unknown_fields() {
        let m = &WELD_COMPONENTS;
        let d = m.default_params();
        let obj = d.as_object().unwrap();
        let mut names: Vec<&str> = obj.keys().map(String::as_str).collect();
        let mut docs: Vec<&str> = m.params_doc().iter().map(|d| d.name).collect();
        names.sort_unstable();
        docs.sort_unstable();
        assert_eq!(names, docs);
        assert!(m.parse_params(&d).is_ok());
        assert!(m.parse_params(&Value::Null).is_ok());
        assert!(m.parse_params(&json!({"bogus": 1})).is_err());
        assert!(m.parse_params(&json!({"rounds": 0})).is_err());
    }

    /// Regression (wrapper dropped wedge attributes through `replace_surface`; the module doc promises they are kept).
    #[test]
    fn run_carries_wedge_attributes_to_the_zipped_faces() {
        let uv: Vec<[f32; 2]> = (0..6).map(|i| [i as f32 * 0.1, 0.5]).collect();
        let w = WedgeAttrs { uv0: uv.clone(), ..WedgeAttrs::default() };
        let mut a = Asset::from_mesh_with_attrs(two_patches(), w, Provenance::Synthetic).unwrap();
        let reg = Registry::builtin();
        let p = WELD_COMPONENTS.parse_params(&json!({})).unwrap();
        let rep = run_step(&WELD_COMPONENTS, &mut a, &reg, &Inputs::default(), "w", &p, None).unwrap().report;
        let attrs = a.attrs().expect("wedge attributes were dropped by weld.components");
        attrs.validate(rep.faces_out).unwrap();
        assert_eq!(attrs.uv0.len(), 3 * rep.faces_out);
        // the first source face keeps its own corner values on the first output face
        assert_eq!(attrs.uv0[0], uv[0]);
    }
}
