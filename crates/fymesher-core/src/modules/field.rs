//! `field.cross`: sharp-feature detection + band thinning + parallel NMS + Knöppel 4-RoSy cross-field solve
//! (`drivers::field::field_chain_ref`, legacy `fymesher field`).

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::asset::{Analysis, AnalysisKind, Artefact, Surface};
use crate::bounds::{check_params, reject_unknown_fields, MAX_ITERATIONS};
use crate::drivers::field::{field_chain_ref, FieldChain, FieldSources};
use crate::features::VotingParams;
use crate::field::FieldParams;
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, InputSlot, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx, SlotScope,
};
use crate::modules::remesh::GuidesInput;
use crate::{Error, Guides, Result};

fn def_features() -> String {
    "voting".to_string()
}
fn def_feature_angle() -> f64 {
    35.0
}
fn def_thin_bands() -> usize {
    8
}
fn def_thin_min_edges() -> usize {
    3
}

/// Parameters for [`FieldCross`] (`field.cross`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct FieldCrossParams {
    /// Optional QEM pre-decimation target (`None` = solve directly on the main surface without cloning; `Some(n)` =
    /// pinch-split + QEM to `n` faces and expose the working mesh as artefact `field_work`).
    pub predecimate: Option<usize>,
    /// Feature detector: `"voting"` (default), `"dihedral"`, or `"none"`.
    #[serde(default = "def_features")]
    pub features: String,
    /// Dihedral feature angle and pre-decimation crease angle in degrees (`0..=180`, default `35.0`).
    #[serde(default = "def_feature_angle")]
    pub feature_angle: f64,
    /// Rounds of `features::thin_bands` (`0..=1000`, default `8`).
    #[serde(default = "def_thin_bands")]
    pub thin_bands: usize,
    /// Minimum edge count kept per feature component after thinning (default `3`).
    #[serde(default = "def_thin_min_edges")]
    pub thin_min_edges: usize,
    /// Parallel-chain suppression radius in mean edge lengths (`>= 0`, `0` = off).
    pub parallel_nms: f64,
    /// Voting detector parameters (used when `features == "voting"`).
    pub feature_params: VotingParams,
    /// Cross-field solver parameters (`FieldParams`).
    pub params: FieldParams,
    /// Optional guides (inline [`Guides`] JSON object or regular-file path string).
    pub guides: Option<GuidesInput>,
    /// Bind an optional `guides` (`AnalysisKind::Guides`) input slot from an earlier step (lane L6c).
    pub use_guides_slot: bool,
}

impl Default for FieldCrossParams {
    fn default() -> Self {
        FieldCrossParams {
            predecimate: None,
            features: def_features(),
            feature_angle: def_feature_angle(),
            thin_bands: def_thin_bands(),
            thin_min_edges: def_thin_min_edges(),
            parallel_nms: 0.0,
            feature_params: VotingParams::default(),
            params: FieldParams::default(),
            guides: None,
            use_guides_slot: false,
        }
    }
}

/// Knöppel 4-RoSy cross-field analysis (`drivers::field::field_chain_ref`) producing [`Analysis::CrossField`] and the
/// legacy `field` side artefacts (`field_features`, `field_singularities`, `field_report`, and optional `field_work`).
pub struct FieldCross;

/// Registered instance of [`FieldCross`].
pub static FIELD_CROSS: FieldCross = FieldCross;

static INFO: ModuleInfo = ModuleInfo {
    id: "field.cross",
    version: 1,
    kind: ModuleKind::Analysis,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::Neighbourhood,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Sharp-feature chain + band thinning + parallel NMS + Knoppel 4-RoSy cross-field solve",
    catalogue: &["Q06"],
    bytes_per_tri: 210.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "predecimate", ty: "Option<usize>", default: "null", doc: "optional pinch-split + QEM face cap before solving" },
    ParamDoc { name: "features", ty: "str", default: "\"voting\"", doc: "feature detector: voting | dihedral | none" },
    ParamDoc { name: "feature_angle", ty: "f64", default: "35.0", doc: "dihedral crease angle in degrees (0..=180)" },
    ParamDoc { name: "thin_bands", ty: "usize", default: "8", doc: "band-thinning rounds (0..=1000)" },
    ParamDoc { name: "thin_min_edges", ty: "usize", default: "3", doc: "minimum edges per thinned feature component" },
    ParamDoc { name: "parallel_nms", ty: "f64", default: "0.0", doc: "parallel-chain suppression radius in mean edges (>= 0)" },
    ParamDoc { name: "feature_params", ty: "VotingParams", default: "{...}", doc: "voting feature detector parameters (rings <= 32)" },
    ParamDoc { name: "params", ty: "FieldParams", default: "{...}", doc: "4-RoSy cross-field solver parameters" },
    ParamDoc { name: "guides", ty: "Option<Guides|str>", default: "null", doc: "optional guides path string or inline Guides object" },
    ParamDoc { name: "use_guides_slot", ty: "bool", default: "false", doc: "declare an optional AnalysisKind::Guides input slot (lane L6c)" },
];

/// Validate every scalar / count bound on a [`FieldParams`] struct (shared with `quad.route_a`).
pub(crate) fn validate_inner_field_params(mod_id: &str, prefix: &str, fp: &FieldParams) -> Result<()> {
    let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{mod_id}: params: {prefix}{f} {msg}")));
    if !(fp.conflict_min.is_finite() && (0.0..=1.0).contains(&fp.conflict_min)) {
        return bad("conflict_min", "must be finite and in 0..=1");
    }
    for (name, w) in [
        ("w_cluster", fp.w_cluster),
        ("w_curv", fp.w_curv),
        ("w_stroke", fp.w_stroke),
        ("stroke_hard_weight", fp.stroke_hard_weight),
    ] {
        if !(w.is_finite() && w >= 0.0) {
            return bad(name, "must be finite and >= 0");
        }
    }
    if !(fp.curv_r0_rel.is_finite() && fp.curv_r0_rel > 0.0) {
        return bad("curv_r0_rel", "must be finite and > 0");
    }
    if !(fp.eps.is_finite() && fp.eps > 0.0) {
        return bad("eps", "must be finite and > 0");
    }
    check_params(&format!("{mod_id}: params"), fp)
}

fn validate_field_cross(p: &FieldCrossParams) -> Result<()> {
    let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{}: params: {f} {msg}", INFO.id)));
    if !matches!(p.features.as_str(), "voting" | "dihedral" | "none") {
        return Err(Error::Invalid(format!(
            "{}: params: features '{}': expected voting | dihedral | none",
            INFO.id, p.features
        )));
    }
    if !(p.feature_angle.is_finite() && (0.0..=180.0).contains(&p.feature_angle)) {
        return bad("feature_angle", "must be a finite number in 0..=180");
    }
    if p.thin_bands as u64 > MAX_ITERATIONS {
        return Err(Error::Invalid(format!(
            "{}: params: thin_bands {} is above the maximum {MAX_ITERATIONS} (each round is a pass over the mesh)",
            INFO.id, p.thin_bands
        )));
    }
    if !(p.parallel_nms.is_finite() && p.parallel_nms >= 0.0) {
        return bad("parallel_nms", "must be finite and >= 0");
    }
    for (name, deg) in [
        ("feature_params.angle_hi", p.feature_params.angle_hi),
        ("feature_params.angle_lo", p.feature_params.angle_lo),
        ("feature_params.bridge_deg", p.feature_params.bridge_deg),
    ] {
        if !(deg.is_finite() && (0.0..=180.0).contains(&deg)) {
            return bad(name, "must be finite and in 0..=180");
        }
    }
    for (name, rel) in [
        ("feature_params.min_chain_rel", p.feature_params.min_chain_rel),
        ("feature_params.bridge_rel", p.feature_params.bridge_rel),
        ("feature_params.spur_rel", p.feature_params.spur_rel),
    ] {
        if !(rel.is_finite() && rel >= 0.0) {
            return bad(name, "must be finite and >= 0");
        }
    }
    check_params(&format!("{}: params", INFO.id), &p.feature_params)?;
    validate_inner_field_params(INFO.id, "params.", &p.params)?;
    if p.use_guides_slot && p.guides.is_some() {
        return bad("use_guides_slot", "cannot combine inline/file `guides` with `use_guides_slot: true`");
    }
    Ok(())
}

impl Module for FieldCross {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(FieldCrossParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        if !v.is_null() {
            // Validate top-level and nested `feature_params` / `params` keys (`guides` carries `deny_unknown_fields` on `Guides`).
            let mut filtered = v.clone();
            if let Some(obj) = filtered.as_object_mut().filter(|o| o.contains_key("guides")) {
                obj.insert("guides".to_string(), Value::Null);
            }
            reject_unknown_fields(INFO.id, &filtered, &self.default_params())?;
        }
        let p = parse_typed::<FieldCrossParams>(INFO.id, v)?;
        validate_field_cross(p.get::<FieldCrossParams>()?)?;
        Ok(p)
    }

    fn inputs(&self, p: &Params) -> Vec<InputSlot> {
        if p.get::<FieldCrossParams>().is_ok_and(|fp| fp.use_guides_slot) {
            vec![InputSlot {
                name: "guides",
                kind: AnalysisKind::Guides,
                scope: SlotScope::Main,
                required: false,
            }]
        } else {
            vec![]
        }
    }

    fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
        vec![AnalysisKind::CrossField]
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let t0 = Instant::now();
        let fp = p.get::<FieldCrossParams>()?;
        let resolved_guides: Option<Guides> = if let Some(gi) = &fp.guides {
            Some(gi.guides.clone())
        } else {
            match cx.inputs.get("guides") {
                Some(Analysis::Guides(g)) => Some((**g).clone()),
                _ => None,
            }
        };
        let input_path = cx
            .asset
            .input
            .as_ref()
            .map(|i| i.path.to_string_lossy().into_owned())
            .unwrap_or_default();

        let (faces_in, verts_in, r, sing_json) = {
            let m_in = cx.asset.tri()?;
            crate::io::validate(m_in)?;
            let chain = FieldChain {
                predecimate: fp.predecimate,
                features: &fp.features,
                feature_angle: fp.feature_angle,
                thin_bands: fp.thin_bands,
                thin_min_edges: fp.thin_min_edges,
                parallel_nms: fp.parallel_nms,
            };
            let vp = fp.feature_params.clone();
            let solver_p = fp.params.clone();
            let src = FieldSources {
                save_work: Box::new(|_| Ok(())),
                guides: Box::new(move || Ok(resolved_guides)),
                voting: Box::new(move || Ok(vp)),
                params: Box::new(move || Ok(solver_p)),
            };
            let r = field_chain_ref(m_in, &chain, t0, src)?;
            let solved_m = r.work_mesh.as_ref().unwrap_or(m_in);
            let sing = json!({
                "singularities": r
                    .field
                    .singularities
                    .iter()
                    .map(|&(v, i)| json!({"vertex": v, "index4": i, "position": solved_m.positions[v as usize]}))
                    .collect::<Vec<_>>()
            });
            (m_in.n_faces(), m_in.n_verts(), r, sing)
        };

        let mut edges: Vec<(u32, u32)> = r.features.edges.iter().copied().collect();
        edges.sort_unstable();
        let edge_count = edges.len();
        let solved_faces = r.report.faces;
        let pre = r
            .predecimate
            .as_ref()
            .map(|(pinch, st)| json!({"pinch_vertices_split": pinch, "stats": st}));
        let full_report = json!({
            "input": input_path,
            "faces": solved_faces,
            "predecimate": pre,
            "seconds_predecimate": r.seconds_predecimate,
            "features": fp.features,
            "feature_edges": edge_count,
            "feature_edges_before_thinning": r.feature_edges_before_thinning,
            "thin_bands_removed": r.thin_bands_removed,
            "parallel_dropped": r.parallel_dropped,
            "seconds_features": r.seconds_features,
            "params": r.params,
            "report": r.report,
            "seconds_total": t0.elapsed().as_secs_f64(),
            "peak_rss_mb": crate::router::exec::read_peak_rss_mb(),
        });

        if let Some(wm) = r.work_mesh {
            cx.asset.put_artefact(
                "field_work",
                Artefact {
                    surface: Some(Surface::Tri(Arc::new(wm))),
                    ..Artefact::default()
                },
            );
        }
        cx.asset.put_artefact(
            "field_features",
            Artefact { json: Some(json!({"edges": edges})), ..Artefact::default() },
        );
        cx.asset.put_artefact(
            "field_singularities",
            Artefact { json: Some(sing_json), ..Artefact::default() },
        );
        cx.asset.put_artefact(
            "field_report",
            Artefact { json: Some(full_report), ..Artefact::default() },
        );

        let counts = BTreeMap::from([
            ("faces".to_string(), solved_faces as i64),
            ("feature_edges".to_string(), edge_count as i64),
            ("feature_edges_before_thinning".to_string(), r.feature_edges_before_thinning as i64),
            ("thin_bands_removed".to_string(), r.thin_bands_removed as i64),
            ("parallel_dropped".to_string(), r.parallel_dropped as i64),
            ("singularities".to_string(), r.report.singularities as i64),
            ("euler".to_string(), r.report.euler),
            ("euler_min".to_string(), r.report.euler_min_singularities as i64),
        ]);
        let quality = BTreeMap::from([
            ("align_raw_mean".to_string(), r.report.align_raw.mean_deg),
            ("align_raw_max".to_string(), r.report.align_raw.max_deg),
            ("align_chord_max".to_string(), r.report.align_chord.max_deg),
        ]);
        let detail = json!({
            "faces": solved_faces,
            "predecimate": pre,
            "features": fp.features,
            "feature_edges": edge_count,
            "feature_edges_before_thinning": r.feature_edges_before_thinning,
            "thin_bands_removed": r.thin_bands_removed,
            "parallel_dropped": r.parallel_dropped,
            "params": r.params,
            "report": r.report,
            "singularities": r.report.singularities,
            "euler": r.report.euler,
            "euler_min": r.report.euler_min_singularities,
            "align_raw_mean": r.report.align_raw.mean_deg,
            "align_raw_max": r.report.align_raw.max_deg,
            "align_chord_max": r.report.align_chord.max_deg,
        });

        cx.provide(AnalysisKind::CrossField, Analysis::CrossField(Arc::new(r.field)))?;
        Ok(Report {
            faces_in,
            faces_out: faces_in,
            verts_out: verts_in,
            counts,
            quality,
            detail,
            ..Report::default()
        })
    }
}
