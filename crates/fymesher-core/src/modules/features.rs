//! `features.dihedral` and `features.voting`: sharp-feature detection analyses producing [`Analysis::Features`].

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::asset::{Analysis, AnalysisKind};
use crate::bounds::{check_params, reject_unknown_fields};
use crate::features::{feature_length, FeatureSet, VotingParams};
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx,
};
use crate::{Error, Guides, Result, TriMesh};

// ------------------------------------------------------------------------------------------------ features.dihedral

/// Parameters for [`FeaturesDihedral`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DihedralParams {
    /// Dihedral crease threshold in degrees (`0..=180`).
    pub angle_deg: f64,
}

impl Default for DihedralParams {
    fn default() -> Self {
        DihedralParams { angle_deg: 35.0 }
    }
}

/// M0 dihedral-angle sharp-feature detector (`features::detect_features`).
pub struct FeaturesDihedral;

/// Registered instance of [`FeaturesDihedral`].
pub static FEATURES_DIHEDRAL: FeaturesDihedral = FeaturesDihedral;

static DIHEDRAL_INFO: ModuleInfo = ModuleInfo {
    id: "features.dihedral",
    version: 1,
    kind: ModuleKind::Analysis,
    classes: &[ProblemClass::CadSharpFeatures, ProblemClass::PlanarHardSurface, ProblemClass::Any],
    connectivity: Connectivity::Preserving,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Single-edge dihedral angle crease + boundary + non-manifold feature detector",
    catalogue: &["F01"],
    bytes_per_tri: 56.0,
};

static DIHEDRAL_DOC: &[ParamDoc] = &[ParamDoc {
    name: "angle_deg",
    ty: "f64",
    default: "35.0",
    doc: "dihedral crease angle threshold in degrees (0..=180)",
}];

fn build_features_report(m: &TriMesh, fs: &FeatureSet, mode: &str, extra: Value) -> Report {
    let len = feature_length(m, fs);
    let area = m.area();
    let density = if area > 0.0 { len / area.sqrt() } else { 0.0 };
    let (edges, corners) = (fs.edges.len(), fs.n_corners());
    let mut detail = json!({
        "mode": mode,
        "faces": m.n_faces(),
        "feature_edges": edges,
        "corners": corners,
        "feature_length": len,
    });
    if let (Some(d), Some(e)) = (detail.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            d.insert(k.clone(), v.clone());
        }
    }
    Report {
        faces_in: m.n_faces(),
        faces_out: m.n_faces(),
        verts_out: m.n_verts(),
        counts: BTreeMap::from([("feature_edges".to_string(), edges as i64), ("corners".to_string(), corners as i64)]),
        quality: BTreeMap::from([("feature_length".to_string(), len), ("feature_density".to_string(), density)]),
        detail,
        ..Report::default()
    }
}

impl Module for FeaturesDihedral {
    fn info(&self) -> &'static ModuleInfo {
        &DIHEDRAL_INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        DIHEDRAL_DOC
    }

    fn default_params(&self) -> Value {
        json!({ "angle_deg": 35.0 })
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<DihedralParams>(DIHEDRAL_INFO.id, v)?;
        let a = p.get::<DihedralParams>()?.angle_deg;
        if !(a.is_finite() && (0.0..=180.0).contains(&a)) {
            return Err(Error::Invalid(format!(
                "{}: params: angle_deg must be a finite number in 0..=180, got {a}",
                DIHEDRAL_INFO.id
            )));
        }
        Ok(p)
    }

    fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
        vec![AnalysisKind::Features]
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let dp = p.get::<DihedralParams>()?;
        let m = cx.asset.tri()?;
        crate::io::validate(m)?;
        let fs = crate::detect_features(m, dp.angle_deg);
        let rep = build_features_report(m, &fs, "dihedral", json!({ "angle_deg": dp.angle_deg }));
        cx.provide(AnalysisKind::Features, Analysis::Features(Arc::new(fs)))?;
        Ok(rep)
    }
}

// ------------------------------------------------------------------------------------------------ features.voting

/// Parameters for [`FeaturesVoting`]: [`VotingParams`] fields plus an optional inline [`Guides`] object (used until
/// lane L6c registers an `AnalysisKind::Guides` producer).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VotingModuleParams {
    /// Multi-ring voting detector parameters.
    #[serde(flatten)]
    pub voting: VotingParams,
    /// Optional guide strokes (`kind = "feature"` and `features.force` feed the feature graph).
    pub guides: Option<Guides>,
}

/// M1/M2 multi-ring normal-voting sharp-feature detector (`features::detect_features_voting`).
pub struct FeaturesVoting;

/// Registered instance of [`FeaturesVoting`].
pub static FEATURES_VOTING: FeaturesVoting = FeaturesVoting;

static VOTING_INFO: ModuleInfo = ModuleInfo {
    id: "features.voting",
    version: 1,
    kind: ModuleKind::Analysis,
    classes: &[ProblemClass::CadSharpFeatures, ProblemClass::PlanarHardSurface, ProblemClass::Any],
    connectivity: Connectivity::Neighbourhood,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Multi-ring normal voting + NMS + hysteresis + gap bridging feature detector",
    catalogue: &["F02"],
    bytes_per_tri: 96.0,
};

static VOTING_DOC: &[ParamDoc] = &[
    ParamDoc { name: "angle_hi", ty: "f64", default: "35.0", doc: "seed threshold in degrees (0..=180)" },
    ParamDoc { name: "angle_lo", ty: "f64", default: "20.0", doc: "hysteresis continuation threshold in degrees (0..=180)" },
    ParamDoc { name: "rings", ty: "usize", default: "2", doc: "vertex neighbourhood rings per edge (0..=32)" },
    ParamDoc { name: "min_chain_rel", ty: "f64", default: "0.02", doc: "minimum chain length / bbox diagonal (>= 0)" },
    ParamDoc { name: "nms", ty: "bool", default: "true", doc: "non-maximum suppression across crease bands" },
    ParamDoc { name: "bridge_rel", ty: "f64", default: "0.01", doc: "gap-bridging distance / bbox diagonal (>= 0)" },
    ParamDoc { name: "bridge_deg", ty: "f64", default: "20.0", doc: "minimum strength along bridged gaps in degrees (0..=180)" },
    ParamDoc { name: "spur_rel", ty: "f64", default: "0.01", doc: "spur-pruning length / bbox diagonal (>= 0)" },
    ParamDoc { name: "multiscale", ty: "bool", default: "true", doc: "maximum crease strength over scales 0..=rings" },
    ParamDoc { name: "min_chain_edges", ty: "usize", default: "3", doc: "minimum edge count per feature chain" },
    ParamDoc { name: "guides", ty: "Option<Guides>", default: "null", doc: "optional guide strokes / forced feature lines" },
];

fn validate_voting_params(mp: &VotingModuleParams) -> Result<()> {
    let vp = &mp.voting;
    let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{}: params: {f} {msg}", VOTING_INFO.id)));
    for (name, deg) in [("angle_hi", vp.angle_hi), ("angle_lo", vp.angle_lo), ("bridge_deg", vp.bridge_deg)] {
        if !(deg.is_finite() && (0.0..=180.0).contains(&deg)) {
            return bad(name, "must be finite and in 0..=180");
        }
    }
    for (name, rel) in [("min_chain_rel", vp.min_chain_rel), ("bridge_rel", vp.bridge_rel), ("spur_rel", vp.spur_rel)] {
        if !(rel.is_finite() && rel >= 0.0) {
            return bad(name, "must be finite and >= 0");
        }
    }
    if let Some(g) = &mp.guides {
        g.validate().map_err(|e| Error::Invalid(format!("{}: params: guides: {e}", VOTING_INFO.id)))?;
    }
    check_params(&format!("{}: params", VOTING_INFO.id), vp)
}

impl Module for FeaturesVoting {
    fn info(&self) -> &'static ModuleInfo {
        &VOTING_INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        VOTING_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(VotingModuleParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        if !v.is_null() {
            // `Guides` itself carries `#[serde(deny_unknown_fields)]`; verify top-level keys against defaults
            if let (Some(gm), Some(dm)) = (v.as_object(), self.default_params().as_object()) {
                for k in gm.keys() {
                    if !dm.contains_key(k) {
                        return Err(Error::Invalid(format!("{}: params: unknown field `{k}`", VOTING_INFO.id)));
                    }
                }
            }
            let _ = reject_unknown_fields;
        }
        let p = parse_typed::<VotingModuleParams>(VOTING_INFO.id, v)?;
        validate_voting_params(p.get::<VotingModuleParams>()?)?;
        Ok(p)
    }

    fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
        vec![AnalysisKind::Features]
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let mp = p.get::<VotingModuleParams>()?;
        let m = cx.asset.tri()?;
        crate::io::validate(m)?;
        let fs = crate::features::detect_features_voting(m, &mp.voting, mp.guides.as_ref());
        let rep = build_features_report(m, &fs, "voting", json!({}));
        cx.provide(AnalysisKind::Features, Analysis::Features(Arc::new(fs)))?;
        Ok(rep)
    }
}
