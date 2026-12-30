//! `decimate.qem_multipart`: per-component visible-area budget allocation + visibility-weighted QEM with staged
//! stall recovery (FYM-D1).
//!
//! Splits `target_faces` across surviving edge-connected components by visible area (exact capped water-filling with a
//! tetra-class per-component floor `min_component_tris`), then runs visibility-weighted Garland-Heckbert QEM per
//! component with per-reason refusal diagnostics and staged stall recovery (boundary quadric + relaxed normal turn +
//! Garland-Heckbert 1997 / Popovic-Hoppe 1997 topology-simplifying contraction) engaging only on individual components
//! where strict pass-1 QEM stalls.

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::asset::{Analysis, AnalysisKind, Surface};
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, InputSlot, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx, SlotScope,
};
use crate::multipart::{decimate_multipart, validate_visibility, QemMultipartParams};
use crate::{Error, Result};

/// Multi-part visibility-weighted QEM decimation with per-component budget allocation and staged stall recovery.
pub struct DecimateQemMultipart;

/// Registered instance of [`DecimateQemMultipart`].
pub static DECIMATE_QEM_MULTIPART: DecimateQemMultipart = DecimateQemMultipart;

static INFO: ModuleInfo = ModuleInfo {
    id: "decimate.qem_multipart",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::MixedAssembly, ProblemClass::DoubleShellGenerated, ProblemClass::Any],
    connectivity: Connectivity::Neighbourhood,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Per-component visible-area budgeted vis-QEM with per-reason refusal report and staged stall recovery",
    catalogue: &["S01", "S13"],
    bytes_per_tri: 240.0,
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
        name: "keep_largest",
        ty: "usize",
        default: "1",
        doc: "most-visible components protected from floor retirement (1..=1024)",
    },
    ParamDoc {
        name: "face_vis_threshold",
        ty: "f64",
        default: "0.05",
        doc: "per-face visibility score threshold for visible-area budget weights (0..=1)",
    },
    ParamDoc { name: "crease_deg", ty: "f64", default: "35.0", doc: "dihedral crease angle in degrees (0..=180)" },
    ParamDoc {
        name: "crease_weight",
        ty: "f64",
        default: "100.0",
        doc: "crease / boundary plane weight (finite, >= 0)",
    },
    ParamDoc {
        name: "max_normal_turn_deg",
        ty: "f64",
        default: "60.0",
        doc: "maximum face-normal turn per collapse in strict pass 1 (0..=180)",
    },
    ParamDoc {
        name: "min_edge",
        ty: "f64",
        default: "0.0",
        doc: "short-edge priority threshold in mesh units (>= 0)",
    },
    ParamDoc {
        name: "min_angle_deg",
        ty: "f64",
        default: "0.0",
        doc: "minimum post-collapse triangle angle in strict pass 1 (0..=180)",
    },
    ParamDoc {
        name: "w_floor",
        ty: "f64",
        default: "0.125",
        doc: "quadric weight floor for occluded faces (1e-6..=1.0)",
    },
    ParamDoc {
        name: "vis_low",
        ty: "f64",
        default: "0.02",
        doc: "visibility score at or below which weight is w_floor ([0, 1), < vis_high)",
    },
    ParamDoc {
        name: "vis_high",
        ty: "f64",
        default: "0.25",
        doc: "visibility score at or above which weight is 1.0 ((0, 1], > vis_low)",
    },
    ParamDoc {
        name: "stall_recovery",
        ty: "bool",
        default: "true",
        doc: "enable staged stall recovery on components where strict pass 1 stalls above budget",
    },
    ParamDoc {
        name: "stall_max_normal_turn_deg",
        ty: "f64",
        default: "89.0",
        doc: "maximum face-normal turn in stall-recovery passes 2-3 (0..=180)",
    },
    ParamDoc {
        name: "stall_allow_topology_change",
        ty: "bool",
        default: "true",
        doc: "allow Garland-Heckbert topology-simplifying contraction in stall-recovery pass 3+",
    },
    ParamDoc {
        name: "part_fallback",
        ty: "none|hull|box",
        default: "none",
        doc: "FYM-MP1: replace a small visible part by its convex hull / oriented box (none = off: every part keeps its floor)",
    },
    ParamDoc {
        name: "small_part_tris",
        ty: "usize",
        default: "24",
        doc: "FYM-MP1: a part whose visible-area budget share is below this many triangles is small (1..=10000)",
    },
    ParamDoc {
        name: "part_min_px",
        ty: "f64",
        default: "0.0",
        doc: "FYM-MP1: a small part whose bbox diagonal is below this many pixels at 512 px is dropped (>= 0, 0 = off)",
    },
    ParamDoc {
        name: "proxy_budget_share",
        ty: "f64",
        default: "0.5",
        doc: "FYM-MP1: at most this share of target_faces goes to hull / box stand-ins; the rest of the small parts are dropped (0..=1)",
    },
    ParamDoc {
        name: "proxy_max_tris",
        ty: "usize",
        default: "12",
        doc: "FYM-MP1: a hull with more faces than this becomes the 12-triangle box (12..=1000)",
    },
    ParamDoc {
        name: "merge_tol_rel",
        ty: "f64",
        default: "0.0",
        doc: "FYM-MP1: weld vertices of different parts within this share of the bbox diagonal first (0..=0.01, 0 = off)",
    },
];

impl Module for DecimateQemMultipart {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(QemMultipartParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<QemMultipartParams>(INFO.id, v)?;
        p.get::<QemMultipartParams>()?.validate(INFO.id)?;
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
        let qp = p.get::<QemMultipartParams>()?;
        let Analysis::Visibility(vis) = cx.inputs.require("vis")? else {
            return Err(Error::Recipe(format!("{}: input 'vis' must be Visibility", INFO.id)));
        };
        let vis = Arc::clone(vis);
        let bound_creases = match cx.inputs.get("creases") {
            Some(Analysis::Features(fs)) => Some(fs.edges.clone()),
            _ => None,
        };
        // Validate BEFORE taking surface so `Asset` stays untouched on Err.
        let m_ref = cx.asset.tri()?;
        crate::io::validate(m_ref)?;
        validate_visibility(INFO.id, m_ref, &vis)?;
        // FYM-T38: file ids (or `"ids": "step"`) resolved to the mesh as handed in
        let mut qp_owned;
        let qp = match &qp.controls {
            Some(c) => {
                let who = format!("{}: params: controls", INFO.id);
                let resolved = c.resolve_for_step(&who, cx.asset, cx.reg)?;
                resolved.validate(&who, m_ref)?;
                qp_owned = qp.clone();
                qp_owned.controls = Some(resolved);
                &qp_owned
            }
            None => qp,
        };
        let faces_in = m_ref.n_faces();
        let diag = m_ref.bbox_diag();
        let area_in = m_ref.area();

        let m = std::mem::take(cx.asset.tri_mut()?);
        let (out_mesh, rep) = decimate_multipart(m, &vis, bound_creases, qp)?;

        let (faces_out, verts_out) = (out_mesh.n_faces(), out_mesh.n_verts());
        let area_out = out_mesh.area();
        let inv_d = if diag > 0.0 { 1.0 / diag } else { 0.0 };
        let pred_err_sqrt_qem = rep.max_error.max(0.0).sqrt();
        let pred_err_world = rep.max_norm_error_sq.max(0.0).sqrt();
        let pred_err_rel_d = pred_err_world * inv_d;
        let measured_disp_max_rel_d = rep.max_collapse_disp * inv_d;
        let measured_disp_rms_rel_d = if rep.collapses > 0 {
            (rep.sum_collapse_disp_sq / rep.collapses as f64).sqrt() * inv_d
        } else {
            0.0
        };

        let counts = BTreeMap::from([
            ("components_in".to_string(), rep.components_in as i64),
            ("components_out".to_string(), rep.components_out as i64),
            ("retired_components".to_string(), rep.retired_components as i64),
            ("retired_tris".to_string(), rep.retired_tris as i64),
            ("pinch_vertices_split".to_string(), rep.pinch_vertices_split as i64),
            ("collapses".to_string(), rep.collapses as i64),
            ("refused".to_string(), rep.refused as i64),
            ("refused_nonmanifold_edge".to_string(), rep.refusals.nonmanifold_edge as i64),
            ("refused_locked".to_string(), rep.refusals.locked as i64),
            ("refused_link_condition".to_string(), rep.refusals.link_condition as i64),
            ("refused_boundary_pinch".to_string(), rep.refusals.boundary_pinch as i64),
            ("refused_degenerate_face".to_string(), rep.refusals.degenerate_face as i64),
            ("refused_normal_flip".to_string(), rep.refusals.normal_flip as i64),
            ("refused_min_angle".to_string(), rep.refusals.min_angle as i64),
            ("stage1_collapses".to_string(), rep.stage_collapses[0] as i64),
            ("stage2_collapses".to_string(), rep.stage_collapses[1] as i64),
            ("stage3_collapses".to_string(), rep.stage_collapses[2] as i64),
            ("stage4_collapses".to_string(), rep.stage_collapses[3] as i64),
            ("components_stalled_pass1".to_string(), rep.components_stalled_pass1 as i64),
            ("components_stalled_final".to_string(), rep.components_stalled_final as i64),
        ]);
        let quality = BTreeMap::from([
            ("pred_err_sqrt_qem".to_string(), pred_err_sqrt_qem),
            ("pred_err_world".to_string(), pred_err_world),
            ("pred_err_rel_d".to_string(), pred_err_rel_d),
            ("measured_collapse_disp_max_rel_d".to_string(), measured_disp_max_rel_d),
            ("measured_collapse_disp_rms_rel_d".to_string(), measured_disp_rms_rel_d),
            ("area_in".to_string(), area_in),
            ("area_out".to_string(), area_out),
            ("retired_area".to_string(), rep.retired_area),
        ]);
        let mut counts = counts;
        if qp.part_fallback != crate::multipart::PartFallback::None || qp.part_min_px > 0.0 {
            let n = |a: &str| rep.parts.iter().filter(|p| p.action == a).count() as i64;
            for a in ["hull", "box", "dropped_hidden", "dropped_px", "dropped_budget", "retired_floor"] {
                counts.insert(format!("parts_{a}"), n(a));
            }
        }
        if qp.merge_tol_rel > 0.0 {
            counts.insert("welded_vertices".to_string(), rep.welded_vertices as i64);
        }
        let detail = json!({
            "params": qp,
            "report": rep,
            "bbox_diag": diag,
        });

        cx.asset.replace_surface(Surface::Tri(Arc::new(out_mesh)));
        Ok(Report { faces_in, faces_out, verts_out, counts, quality, detail, ..Report::default() })
    }
}
