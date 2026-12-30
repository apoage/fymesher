//! `topo.split_pinch` and `topo.drop_hidden`: topology-level triangle transforms.

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::asset::{Analysis, AnalysisKind, Surface};
use crate::edges::EdgeTable;
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, InputSlot, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx, SlotScope,
};
use crate::{Error, Result, TriMesh};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct NoParams {}

/// Split non-manifold pinch vertices (`TriMesh::split_pinch_vertices`) in place via `Asset::tri_mut`.
pub struct TopoSplitPinch;

/// Registered instance of [`TopoSplitPinch`].
pub static TOPO_SPLIT_PINCH: TopoSplitPinch = TopoSplitPinch;

static INFO: ModuleInfo = ModuleInfo {
    id: "topo.split_pinch",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::Preserving,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Split pinch vertices (multiple face fans sharing one vertex) in place",
    catalogue: &[],
    bytes_per_tri: 16.0,
};

impl Module for TopoSplitPinch {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }

    fn default_params(&self) -> Value {
        json!({})
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<NoParams>(INFO.id, v)
    }

    fn run(&self, cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        crate::io::validate(cx.asset.tri()?)?;
        let faces_in = cx.asset.surface().n_faces();
        let m = cx.asset.tri_mut()?;
        let split = m.split_pinch_vertices();
        let (faces_out, verts_out) = (m.n_faces(), m.n_verts());
        Ok(Report {
            faces_in,
            faces_out,
            verts_out,
            counts: BTreeMap::from([("pinch_vertices_split".to_string(), split as i64)]),
            detail: json!({ "pinch_vertices_split": split }),
            ..Report::default()
        })
    }
}

// ------------------------------------------------------------------------------------------------ topo.drop_hidden

/// Parameters of [`TopoDropHidden`] (`topo.drop_hidden`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DropHiddenParams {
    /// Drop every face whose visibility score is `<= threshold` (in `0.0..=1.0`, default `0.0`).
    pub threshold: f64,
    /// Also drop faces seen only from the inner side (`inner > 0 && outer == 0`; default `false`).
    pub drop_inner_only: bool,
    /// Drop surviving edge-connected components with fewer than this many faces (`0` = off).
    pub min_component_faces: usize,
    /// The recipe drops faces of a closed shell ON PURPOSE (a card / shell-strip style output): label the run
    /// `open_by_design` so the WATERTIGHT RULE post-condition (FYM-WT1) does not fail it (default `false`: a closed
    /// input that ends open is the exit-3 case of `fymesher run`).
    pub open_by_design: bool,
}

/// Drop occluded faces using a bound [`Analysis::Visibility`] slot without sealing or altering visible shells.
pub struct TopoDropHidden;

/// Registered instance of [`TopoDropHidden`].
pub static TOPO_DROP_HIDDEN: TopoDropHidden = TopoDropHidden;

static DROP_HIDDEN_INFO: ModuleInfo = ModuleInfo {
    id: "topo.drop_hidden",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::DoubleShellGenerated, ProblemClass::MixedAssembly, ProblemClass::RawSoup, ProblemClass::Any],
    connectivity: Connectivity::SurfaceOnly,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Drop faces with visibility score <= threshold (and optional tiny disconnected fragments)",
    catalogue: &["H02"],
    bytes_per_tri: 48.0,
};

static DROP_HIDDEN_DOC: &[ParamDoc] = &[
    ParamDoc { name: "threshold", ty: "f64", default: "0.0", doc: "drop faces with visibility score <= threshold (0.0..=1.0)" },
    ParamDoc { name: "drop_inner_only", ty: "bool", default: "false", doc: "also drop faces seen only from behind (inner > 0, outer == 0)" },
    ParamDoc { name: "min_component_faces", ty: "usize", default: "0", doc: "drop surviving edge-connected components smaller than this (0 = off)" },
    ParamDoc { name: "open_by_design", ty: "bool", default: "false", doc: "the output is open on purpose (card / shell strip): labels the run so the watertight post-condition does not fail it" },
];

fn validate_drop_hidden(p: &DropHiddenParams) -> Result<()> {
    if !(p.threshold.is_finite() && (0.0..=1.0).contains(&p.threshold)) {
        return Err(Error::Invalid(format!(
            "{}: params: threshold must be finite and in 0.0..=1.0",
            DROP_HIDDEN_INFO.id
        )));
    }
    Ok(())
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

impl Module for TopoDropHidden {
    fn info(&self) -> &'static ModuleInfo {
        &DROP_HIDDEN_INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        DROP_HIDDEN_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(DropHiddenParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<DropHiddenParams>(DROP_HIDDEN_INFO.id, v)?;
        validate_drop_hidden(p.get::<DropHiddenParams>()?)?;
        Ok(p)
    }

    fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
        vec![InputSlot {
            name: "vis",
            kind: AnalysisKind::Visibility,
            scope: SlotScope::Main,
            required: true,
        }]
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let dp = p.get::<DropHiddenParams>()?;
        let Analysis::Visibility(vis) = cx.inputs.require("vis")? else {
            return Err(Error::Recipe(format!("{}: input 'vis' must be Visibility", DROP_HIDDEN_INFO.id)));
        };
        let m_ref = cx.asset.tri()?;
        crate::io::validate(m_ref)?;
        let faces_in = m_ref.n_faces();
        if vis.score.len() != faces_in || vis.outer.len() != faces_in || vis.inner.len() != faces_in {
            return Err(Error::Invalid(format!(
                "{}: stale or mismatched visibility: {} face scores for {} mesh faces",
                DROP_HIDDEN_INFO.id,
                vis.score.len(),
                faces_in
            )));
        }

        let mut kept: Vec<[u32; 3]> = Vec::with_capacity(faces_in);
        let mut dropped_vis = 0usize;
        let mut dropped_inner = 0usize;
        for (f, &tri) in m_ref.triangles.iter().enumerate() {
            let s = vis.score[f] as f64;
            if !s.is_finite() || s <= dp.threshold {
                dropped_vis += 1;
                continue;
            }
            if dp.drop_inner_only && vis.inner[f] > 0.0 && vis.outer[f] == 0.0 {
                dropped_inner += 1;
                continue;
            }
            kept.push(tri);
        }

        let mut dropped_comp_faces = 0usize;
        let mut components_dropped = 0usize;
        if dp.min_component_faces > 1 && !kept.is_empty() {
            let n = kept.len();
            let et = EdgeTable::build(&kept);
            let mut parent: Vec<usize> = (0..n).collect();
            for e in 0..et.len() {
                let inc = et.incidences(e);
                if inc.len() >= 2 {
                    let f0 = (inc[0] >> 2) as usize;
                    for &other in &inc[1..] {
                        uf_union(&mut parent, f0, (other >> 2) as usize);
                    }
                }
            }
            let mut comp_sizes = vec![0usize; n];
            for i in 0..n {
                let r = uf_find(&mut parent, i);
                comp_sizes[r] += 1;
            }
            for &sz in &comp_sizes {
                if sz > 0 && sz < dp.min_component_faces {
                    components_dropped += 1;
                }
            }
            let mut filtered = Vec::with_capacity(n);
            for (i, tri) in kept.into_iter().enumerate() {
                let r = uf_find(&mut parent, i);
                if comp_sizes[r] >= dp.min_component_faces {
                    filtered.push(tri);
                } else {
                    dropped_comp_faces += 1;
                }
            }
            kept = filtered;
        }

        if kept.is_empty() {
            return Err(Error::Invalid(format!(
                "{}: all {} faces dropped (threshold={}, drop_inner_only={}, min_component_faces={})",
                DROP_HIDDEN_INFO.id, faces_in, dp.threshold, dp.drop_inner_only, dp.min_component_faces
            )));
        }

        let mut out = TriMesh::new(m_ref.positions.clone(), kept);
        out.remove_unreferenced();
        let (faces_out, verts_out) = (out.n_faces(), out.n_verts());
        let faces_dropped = faces_in.saturating_sub(faces_out);
        cx.asset.replace_surface(Surface::Tri(Arc::new(out)));

        let counts = BTreeMap::from([
            ("faces_dropped".to_string(), faces_dropped as i64),
            ("dropped_visibility".to_string(), dropped_vis as i64),
            ("dropped_inner_only".to_string(), dropped_inner as i64),
            ("dropped_small_components_faces".to_string(), dropped_comp_faces as i64),
            ("components_dropped".to_string(), components_dropped as i64),
        ]);
        let detail = json!({
            "threshold": dp.threshold,
            "drop_inner_only": dp.drop_inner_only,
            "min_component_faces": dp.min_component_faces,
            "faces_dropped": faces_dropped,
            "dropped_visibility": dropped_vis,
            "dropped_inner_only": dropped_inner,
            "dropped_small_components_faces": dropped_comp_faces,
            "components_dropped": components_dropped,
            "open_by_design": dp.open_by_design,
        });
        Ok(Report {
            faces_in,
            faces_out,
            verts_out,
            counts,
            detail,
            ..Report::default()
        })
    }
}
