//! Metric modules (`ModuleKind::Metric`, `evaluate`): `metric.info`, `metric.quality`, `metric.dist`,
//! `metric.mirror_asym`, and `metric.guide_check` (ROUTER_v02 1.5).

#![warn(missing_docs)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::asset::{Asset, Surface};
use crate::bounds::{check_params, check_s0, reject_unknown_fields, MAX_SAMPLES};
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report,
};
use crate::quad::guided::{check_lod, mirror_asymmetry, GuideParams, Plane};
use crate::quad::poly::PolyMesh;
use crate::{Error, Guides, Result, TriMesh};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct NoParams {}

// ------------------------------------------------------------------------------------------------ metric.info

/// Topology + triangle quality summary (`topology_report` + `metrics::quality` on `candidate`).
pub struct MetricInfo;

/// Registered instance of [`MetricInfo`].
pub static METRIC_INFO: MetricInfo = MetricInfo;

static INFO_META: ModuleInfo = ModuleInfo {
    id: "metric.info",
    version: 1,
    kind: ModuleKind::Metric,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::Preserving,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Topology report, triangle quality metrics, surface area and bounding-box diagonal",
    catalogue: &[],
    bytes_per_tri: 48.0,
};

impl Module for MetricInfo {
    fn info(&self) -> &'static ModuleInfo {
        &INFO_META
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }

    fn default_params(&self) -> Value {
        json!({})
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<NoParams>(INFO_META.id, v)
    }

    fn evaluate(&self, _reference: &Asset, candidate: &Asset, _design: Option<&Asset>, _p: &Params) -> Result<Report> {
        let m = candidate.tri()?;
        crate::io::validate(m)?;
        let topo = crate::topology_report(m);
        let qual = crate::metrics::quality(m);
        let (diag, area) = (m.bbox_diag(), m.area());
        Ok(Report {
            faces_in: m.n_faces(),
            faces_out: m.n_faces(),
            verts_out: m.n_verts(),
            counts: BTreeMap::from([
                ("vertices".to_string(), topo.vertices as i64),
                ("faces".to_string(), topo.faces as i64),
                ("edges".to_string(), topo.edges as i64),
                ("boundary_edges".to_string(), topo.boundary_edges as i64),
                ("nonmanifold_edges".to_string(), topo.nonmanifold_edges as i64),
                ("inconsistent_edges".to_string(), topo.inconsistent_edges as i64),
                ("degenerate_faces".to_string(), topo.degenerate_faces as i64),
                ("components".to_string(), topo.components as i64),
                ("euler".to_string(), topo.euler),
            ]),
            quality: BTreeMap::from([
                ("bbox_diag".to_string(), diag),
                ("area".to_string(), area),
                ("edge_mean".to_string(), qual.edge_mean),
                ("edge_cv".to_string(), qual.edge_cv),
                ("min_angle_deg".to_string(), qual.min_angle_deg),
                ("frac_angle_below_30".to_string(), qual.frac_angle_below_30),
                ("frac_irregular".to_string(), qual.frac_irregular),
            ]),
            detail: json!({
                "topology": topo,
                "quality": qual,
                "bbox_diag": diag,
                "area": area,
            }),
            ..Report::default()
        })
    }
}

// ------------------------------------------------------------------------------------------------ metric.quality

/// Two-mesh vertex/centroid Hausdorff + mean distance and candidate triangle quality (`fymesher score`).
pub struct MetricQuality;

/// Registered instance of [`MetricQuality`].
pub static METRIC_QUALITY: MetricQuality = MetricQuality;

static QUALITY_META: ModuleInfo = ModuleInfo {
    id: "metric.quality",
    version: 1,
    kind: ModuleKind::Metric,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::Preserving,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Two-mesh Hausdorff / mean distance plus candidate triangle quality (fymesher score)",
    catalogue: &[],
    bytes_per_tri: 96.0,
};

impl Module for MetricQuality {
    fn info(&self) -> &'static ModuleInfo {
        &QUALITY_META
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }

    fn default_params(&self) -> Value {
        json!({})
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<NoParams>(QUALITY_META.id, v)
    }

    fn evaluate(&self, reference: &Asset, candidate: &Asset, _design: Option<&Asset>, _p: &Params) -> Result<Report> {
        let (a, b) = (reference.tri()?, candidate.tri()?);
        crate::io::validate(a)?;
        crate::io::validate(b)?;
        let dist = crate::metrics::distance(a, b);
        let qual = crate::metrics::quality(b);
        let diag = a.bbox_diag();
        Ok(Report {
            faces_in: a.n_faces(),
            faces_out: b.n_faces(),
            verts_out: b.n_verts(),
            quality: BTreeMap::from([
                ("hausdorff".to_string(), dist.hausdorff),
                ("mean_a_to_b".to_string(), dist.mean_a_to_b),
                ("mean_b_to_a".to_string(), dist.mean_b_to_a),
                ("bbox_diag".to_string(), diag),
                ("edge_mean".to_string(), qual.edge_mean),
                ("edge_cv".to_string(), qual.edge_cv),
                ("min_angle_deg".to_string(), qual.min_angle_deg),
                ("frac_angle_below_30".to_string(), qual.frac_angle_below_30),
                ("frac_irregular".to_string(), qual.frac_irregular),
            ]),
            detail: json!({
                "distance": dist,
                "quality": qual,
                "bbox_diag": diag,
            }),
            ..Report::default()
        })
    }
}

// ------------------------------------------------------------------------------------------------ metric.dist

/// Optional bench-frame mapping (`p / scale + offset`) applied to the candidate before `dense_distance`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BenchFrame {
    /// Non-zero finite scale factor.
    pub scale: f64,
    /// Translation offset `[x, y, z]`.
    pub offset: [f64; 3],
}

/// Parameters for [`MetricDist`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DistParams {
    /// Area samples per surface (`1..=50_000_000`).
    pub samples: usize,
    /// Optional bench-frame inverse transform applied to the candidate mesh.
    pub cand_frame: Option<BenchFrame>,
}

impl Default for DistParams {
    fn default() -> Self {
        DistParams { samples: 200_000, cand_frame: None }
    }
}

/// Dense symmetric surface distance (`metrics::dense_distance`, `fymesher dist`).
pub struct MetricDist;

/// Registered instance of [`MetricDist`].
pub static METRIC_DIST: MetricDist = MetricDist;

static DIST_META: ModuleInfo = ModuleInfo {
    id: "metric.dist",
    version: 1,
    kind: ModuleKind::Metric,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::SurfaceOnly,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Dense two-way surface distance (Hausdorff, mean, p99, RMS)",
    catalogue: &[],
    bytes_per_tri: 96.0,
};

static DIST_DOC: &[ParamDoc] = &[
    ParamDoc { name: "samples", ty: "usize", default: "200000", doc: "area samples per surface (1..=50000000)" },
    ParamDoc { name: "cand_frame", ty: "Option<BenchFrame>", default: "null", doc: "optional {scale, offset} frame transform for candidate" },
];

fn check_samples(id: &str, samples: usize) -> Result<()> {
    if samples < 1 {
        return Err(Error::Invalid(format!("{id}: params: samples must be a positive integer (>= 1), got 0")));
    }
    if samples as u64 > MAX_SAMPLES {
        return Err(Error::Invalid(format!(
            "{id}: params: samples {samples} is above the maximum {MAX_SAMPLES} (~59 bytes per sample: 5e7 is ~3 GB)"
        )));
    }
    Ok(())
}

impl Module for MetricDist {
    fn info(&self) -> &'static ModuleInfo {
        &DIST_META
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        DIST_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(DistParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<DistParams>(DIST_META.id, v)?;
        let dp = p.get::<DistParams>()?;
        check_samples(DIST_META.id, dp.samples)?;
        if let Some(fr) = &dp.cand_frame {
            if !(fr.scale.is_finite() && fr.scale != 0.0) || fr.offset.iter().any(|x| !x.is_finite()) {
                return Err(Error::Invalid(format!(
                    "{}: params: cand_frame requires a finite non-zero scale and finite offset",
                    DIST_META.id
                )));
            }
        }
        Ok(p)
    }

    fn evaluate(&self, reference: &Asset, candidate: &Asset, _design: Option<&Asset>, p: &Params) -> Result<Report> {
        let dp = p.get::<DistParams>()?;
        let a = reference.tri()?;
        let b_in = candidate.tri()?;
        crate::io::validate(a)?;
        crate::io::validate(b_in)?;
        let transformed: Option<TriMesh> = dp.cand_frame.as_ref().map(|fr| {
            let mut b = b_in.clone();
            for pt in &mut b.positions {
                for k in 0..3 {
                    pt[k] = pt[k] / fr.scale + fr.offset[k];
                }
            }
            b
        });
        let b = transformed.as_ref().unwrap_or(b_in);
        if transformed.is_some() {
            crate::io::validate(b)?;
        }
        let d = crate::metrics::dense_distance(a, b, dp.samples);
        let diag = a.bbox_diag();
        Ok(Report {
            faces_in: a.n_faces(),
            faces_out: b.n_faces(),
            verts_out: b.n_verts(),
            counts: BTreeMap::from([("samples".to_string(), dp.samples as i64)]),
            quality: BTreeMap::from([
                ("hausdorff".to_string(), d.hausdorff),
                ("ref_to_cand_mean".to_string(), d.ref_to_cand.mean),
                ("cand_to_ref_mean".to_string(), d.cand_to_ref.mean),
                ("ref_to_cand_p99".to_string(), d.ref_to_cand.p99),
                ("cand_to_ref_p99".to_string(), d.cand_to_ref.p99),
                ("bbox_diag".to_string(), diag),
            ]),
            detail: json!({
                "samples": dp.samples,
                "candidate_faces": b.n_faces(),
                "distance": d,
                "bbox_diag": diag,
                "candidate_bbox": b.bbox(),
            }),
            ..Report::default()
        })
    }
}

// ------------------------------------------------------------------------------------------------ metric.mirror_asym

/// Parameters for [`MetricMirrorAsym`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MirrorAsymParams {
    /// Symmetry plane normal axis: `"x"`, `"y"` or `"z"`.
    pub axis: String,
    /// Symmetry plane coordinate along `axis` (finite).
    pub offset: f64,
    /// Area samples per surface (`1..=50_000_000`).
    pub samples: usize,
}

impl Default for MirrorAsymParams {
    fn default() -> Self {
        MirrorAsymParams { axis: "x".to_string(), offset: 0.0, samples: 200_000 }
    }
}

/// Mirror asymmetry of a surface across a coordinate plane (`quad::guided::mirror_asymmetry`).
pub struct MetricMirrorAsym;

/// Registered instance of [`MetricMirrorAsym`].
pub static METRIC_MIRROR_ASYM: MetricMirrorAsym = MetricMirrorAsym;

static MIRROR_META: ModuleInfo = ModuleInfo {
    id: "metric.mirror_asym",
    version: 1,
    kind: ModuleKind::Metric,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::SurfaceOnly,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Dense two-way mirror asymmetry distance of a surface across a plane",
    catalogue: &[],
    bytes_per_tri: 96.0,
};

static MIRROR_DOC: &[ParamDoc] = &[
    ParamDoc { name: "axis", ty: "str", default: "\"x\"", doc: "plane axis: x | y | z" },
    ParamDoc { name: "offset", ty: "f64", default: "0.0", doc: "plane offset along axis (finite)" },
    ParamDoc { name: "samples", ty: "usize", default: "200000", doc: "area samples per surface (1..=50000000)" },
];

fn axis_index(id: &str, axis: &str) -> Result<usize> {
    match axis {
        "x" => Ok(0),
        "y" => Ok(1),
        "z" => Ok(2),
        _ => Err(Error::Invalid(format!("{id}: params: axis '{axis}': expected x|y|z"))),
    }
}

impl Module for MetricMirrorAsym {
    fn info(&self) -> &'static ModuleInfo {
        &MIRROR_META
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        MIRROR_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(MirrorAsymParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<MirrorAsymParams>(MIRROR_META.id, v)?;
        let mp = p.get::<MirrorAsymParams>()?;
        axis_index(MIRROR_META.id, &mp.axis)?;
        if !mp.offset.is_finite() {
            return Err(Error::Invalid(format!("{}: params: offset must be finite, got {}", MIRROR_META.id, mp.offset)));
        }
        check_samples(MIRROR_META.id, mp.samples)?;
        Ok(p)
    }

    fn evaluate(&self, _reference: &Asset, candidate: &Asset, _design: Option<&Asset>, p: &Params) -> Result<Report> {
        let mp = p.get::<MirrorAsymParams>()?;
        let m = candidate.tri()?;
        crate::io::validate(m)?;
        let pl = Plane { axis: axis_index(MIRROR_META.id, &mp.axis)?, offset: mp.offset };
        let d = mirror_asymmetry(m, &pl, mp.samples);
        let diag = m.bbox_diag();
        let rel = d.hausdorff / diag;
        Ok(Report {
            faces_in: m.n_faces(),
            faces_out: m.n_faces(),
            verts_out: m.n_verts(),
            counts: BTreeMap::from([("samples".to_string(), mp.samples as i64)]),
            quality: BTreeMap::from([
                ("hausdorff".to_string(), d.hausdorff),
                ("hausdorff_rel".to_string(), rel),
                ("bbox_diag".to_string(), diag),
            ]),
            detail: json!({
                "axis": mp.axis,
                "offset": mp.offset,
                "samples": mp.samples,
                "faces": m.n_faces(),
                "bbox_diag": diag,
                "hausdorff_rel": rel,
                "distance": d,
            }),
            ..Report::default()
        })
    }
}

// ------------------------------------------------------------------------------------------------ metric.guide_check

/// Parameters for [`MetricGuideCheck`] (`reference` = projection surface, `candidate` = checked LOD mesh).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GuideCheckParams {
    /// Guide specification (`version = 1`).
    pub guides: Guides,
    /// LOD0 quad edge length in mesh units (`1e-4 * diag ..= 1e6 * diag`); `None` uses `0.05 * diag`.
    pub s0: Option<f64>,
    /// Guide-check tolerances and resampling parameters.
    pub guide_params: GuideParams,
    /// Loop ids released at this LOD (not required by the check).
    pub released: Vec<String>,
    /// When `Some(false)`, the run's symmetry gate skipped symmetry so `guides.symmetry` is cleared before checking.
    pub symmetry_applied: Option<bool>,
}

impl Default for GuideCheckParams {
    fn default() -> Self {
        GuideCheckParams {
            guides: Guides { version: 1, ..Default::default() },
            s0: None,
            guide_params: GuideParams::default(),
            released: Vec::new(),
            symmetry_applied: None,
        }
    }
}

/// Gate check of an output mesh (`candidate`, Tri or Poly) against a guide specification projected onto `reference`
/// (`quad::guided::check_lod`).
pub struct MetricGuideCheck;

/// Registered instance of [`MetricGuideCheck`].
pub static METRIC_GUIDE_CHECK: MetricGuideCheck = MetricGuideCheck;

static GUIDE_CHECK_META: ModuleInfo = ModuleInfo {
    id: "metric.guide_check",
    version: 1,
    kind: ModuleKind::Metric,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::Preserving,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Check an output mesh against guide loops, strokes, poles and mirror symmetry",
    catalogue: &[],
    bytes_per_tri: 96.0,
};

static GUIDE_CHECK_DOC: &[ParamDoc] = &[
    ParamDoc { name: "guides", ty: "Guides", default: "{\"version\":1,...}", doc: "guide specification (version 1)" },
    ParamDoc { name: "s0", ty: "Option<f64>", default: "null", doc: "LOD0 quad edge (1e-4..=1e6 x surface bbox diagonal; null = 0.05 x diag)" },
    ParamDoc { name: "guide_params", ty: "GuideParams", default: "{...}", doc: "guide-check tolerance and resampling options" },
    ParamDoc { name: "released", ty: "Vec<String>", default: "[]", doc: "released loop ids excluded from exact-loop requirement" },
    ParamDoc { name: "symmetry_applied", ty: "Option<bool>", default: "null", doc: "false skips symmetry check when gate did not apply" },
];

fn validate_guide_check_params(gp: &GuideCheckParams) -> Result<()> {
    gp.guides.validate().map_err(|e| Error::Invalid(format!("{}: params: guides: {e}", GUIDE_CHECK_META.id)))?;
    if let Some(s0) = gp.s0 {
        if !(s0.is_finite() && s0 > 0.0) {
            return Err(Error::Invalid(format!("{}: params: s0 must be finite and > 0, got {s0}", GUIDE_CHECK_META.id)));
        }
    }
    let gpar = &gp.guide_params;
    for (name, x) in [
        ("guide_params.extra_loop_spacing_rel", gpar.extra_loop_spacing_rel),
        ("guide_params.resample_rel", gpar.resample_rel),
        ("guide_params.path_weight", gpar.path_weight),
        ("guide_params.check_tol_rel", gpar.check_tol_rel),
        ("guide_params.clip_snap_rel", gpar.clip_snap_rel),
        ("guide_params.rim_guard_deg", gpar.rim_guard_deg),
        ("guide_params.ladder_gcost_cap", gpar.ladder_gcost_cap),
        ("guide_params.align_window_rel", gpar.align_window_rel),
        ("guide_params.ladder_gap_weight", gpar.ladder_gap_weight),
        ("guide_params.symmetry_max_asym_rel", gpar.symmetry_max_asym_rel),
        ("guide_params.lock_share_max", gpar.lock_share_max),
        ("guide_params.crossing_max_rel", gpar.crossing_max_rel),
    ] {
        if !x.is_finite() {
            return Err(Error::Invalid(format!("{}: params: {name} must be finite", GUIDE_CHECK_META.id)));
        }
    }
    check_params(&format!("{}: params", GUIDE_CHECK_META.id), gpar)
}

fn validate_poly_candidate(id: &str, pm: &PolyMesh) -> Result<()> {
    if pm.positions.iter().any(|p| p.iter().any(|x| !x.is_finite())) {
        return Err(Error::Invalid(format!("{id}: candidate mesh has NaN/inf vertex coordinates")));
    }
    let nv = pm.positions.len();
    if pm.faces.iter().any(|f| f.len() < 3 || f.iter().any(|&v| v as usize >= nv)) {
        return Err(Error::Invalid(format!("{id}: candidate mesh has invalid face vertex indices")));
    }
    Ok(())
}

impl Module for MetricGuideCheck {
    fn info(&self) -> &'static ModuleInfo {
        &GUIDE_CHECK_META
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        GUIDE_CHECK_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(GuideCheckParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        if !v.is_null() {
            if let Some(gm) = v.as_object() {
                let def = self.default_params();
                let dm = def.as_object();
                for (k, sub) in gm {
                    if !dm.is_some_and(|m| m.contains_key(k)) {
                        return Err(Error::Invalid(format!("{}: params: unknown field `{k}`", GUIDE_CHECK_META.id)));
                    }
                    if k == "guide_params" {
                        if let Some(gp_def) = dm.and_then(|m| m.get("guide_params")) {
                            reject_unknown_fields(GUIDE_CHECK_META.id, sub, gp_def)?;
                        }
                    }
                }
            }
        }
        let p = parse_typed::<GuideCheckParams>(GUIDE_CHECK_META.id, v)?;
        validate_guide_check_params(p.get::<GuideCheckParams>()?)?;
        Ok(p)
    }

    fn evaluate(&self, reference: &Asset, candidate: &Asset, _design: Option<&Asset>, p: &Params) -> Result<Report> {
        let gp = p.get::<GuideCheckParams>()?;
        let surface = reference.tri()?;
        crate::io::validate(surface)?;
        let diag = surface.bbox_diag();
        let s0 = gp.s0.unwrap_or(0.05 * diag);
        check_s0(&format!("{}: params: s0", GUIDE_CHECK_META.id), s0, diag)?;
        let mut warnings = Vec::new();
        let owned_pm;
        let pm: &PolyMesh = match candidate.surface() {
            Surface::Poly(pm) => {
                validate_poly_candidate(GUIDE_CHECK_META.id, pm)?;
                if pm.faces.is_empty() {
                    warnings.push("candidate polygon mesh has no faces; the check is empty".to_string());
                }
                pm
            }
            Surface::Tri(tm) => {
                crate::io::validate(tm)?;
                owned_pm = PolyMesh::from_tri(tm);
                &owned_pm
            }
        };
        let mut g = gp.guides.clone();
        if gp.symmetry_applied == Some(false) {
            g.symmetry = None;
        }
        let c = check_lod(pm, &g, surface, diag, s0, &gp.guide_params, &gp.released);
        let mut quality = BTreeMap::new();
        if let Some(v) = c.flow_mean_deg {
            quality.insert("flow_mean_deg".to_string(), v);
        }
        if let Some(v) = c.flow_p95_deg {
            quality.insert("flow_p95_deg".to_string(), v);
        }
        Ok(Report {
            faces_in: surface.n_faces(),
            faces_out: pm.faces.len(),
            verts_out: pm.positions.len(),
            counts: BTreeMap::from([
                ("exact_loops_all_exist".to_string(), i64::from(c.exact_loops_all_exist)),
                ("exact_loops".to_string(), c.exact_loops.len() as i64),
            ]),
            quality,
            warnings,
            detail: json!({
                "released": gp.released,
                "check": c,
            }),
            ..Report::default()
        })
    }
}
