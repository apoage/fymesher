//! `uv.unwrap`: automatic UV unwrap of the main surface (FYM-UV1, [`crate::uv`]): charts + LSCM / ARAP + packing
//! with 0 flipped and 0 overlapping triangles. The surface is untouched; the new UVs go into the asset's wedge
//! attributes as UV set `set` (V up). The `fymesher run --attributes` path writes them (V flipped for glTF).

#![warn(missing_docs)]

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::module::{parse_typed, Connectivity, Cost, Determinism, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params, ProblemClass, Report, RunCtx};
use crate::uv::{unwrap, write_set, UvParams, VConvention};
use crate::{Error, Result};

/// Module parameters: the unwrapper's and the target set.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UvModuleParams {
    /// target UV set (0 = TEXCOORD_0; 1..=3 need every lower set present)
    pub set: usize,
    /// unwrapper parameters (nested: `{"set": 1, "uv": {"texture_size": 2048}}`)
    pub uv: UvParams,
}

/// `uv.unwrap`.
pub struct UvUnwrap;

/// Registered instance of [`UvUnwrap`].
pub static UV_UNWRAP: UvUnwrap = UvUnwrap;

static INFO: ModuleInfo = ModuleInfo {
    id: "uv.unwrap",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::Any],
    connectivity: Connectivity::Preserving,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "Automatic UV unwrap: charts, LSCM + ARAP, bitmap packing; 0 flipped / 0 overlapping UV triangles (surface unchanged)",
    catalogue: &[],
    bytes_per_tri: 600.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "set", ty: "usize", default: "0", doc: "target UV set: 0 = TEXCOORD_0 (replaced), 1..=3 (needs every lower set)" },
    ParamDoc {
        name: "uv",
        ty: "UvParams",
        default: "{}",
        doc: "unwrapper: texture_size 1024 (16..=16384), margin_px 4 (0..=64), max_stretch 1.1 (split above this Sander L2), max_stretch_linf 1.1 (split above this worst-triangle stretch, 0 = off), merge_stretch 1.02, max_charts 0 (soft cap, 0 = off), arap_iters 12, merge_passes 12, seg {max_cost, *_weight, seam_deg, max_normal_deg, max_chart_area}, border {reroute true, on_segments, on_final, band_rings 3, feature_weight 1, passes 2, merge_straightness_weight 0}, pack {rotations 4, order_by_height false}",
    },
];

impl Module for UvUnwrap {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        serde_json::to_value(UvModuleParams::default()).unwrap_or_else(|_| json!({}))
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<UvModuleParams>(INFO.id, v)?;
        let q = p.get::<UvModuleParams>()?;
        q.uv.validate().map_err(|e| Error::Recipe(format!("{}: {e}", INFO.id)))?;
        if q.set > crate::attrs::MAX_EXTRA_UV_SETS {
            return Err(Error::Recipe(format!("{}: set {} outside 0..={}", INFO.id, q.set, crate::attrs::MAX_EXTRA_UV_SETS)));
        }
        Ok(p)
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        let q = p.get::<UvModuleParams>()?;
        let m = cx.asset.tri()?;
        let faces_in = m.n_faces();
        let verts_out = m.n_verts();
        let o = unwrap(m, &q.uv)?;
        let mut w = cx.asset.attrs().cloned().unwrap_or_default();
        write_set(&mut w, &o.uv, q.set, VConvention::Up)?;
        cx.asset.set_attrs(Some(w))?;
        let r = &o.report;
        let counts = BTreeMap::from([
            ("charts".to_string(), r.charts as i64),
            ("single_tri_charts".to_string(), r.single_tri_charts as i64),
            ("flipped".to_string(), r.flipped as i64),
            ("overlapping".to_string(), r.overlapping as i64),
        ]);
        let quality = BTreeMap::from([
            ("stretch_l2".to_string(), r.stretch_l2),
            ("stretch_linf".to_string(), r.stretch_linf),
            ("utilisation".to_string(), r.utilisation),
        ]);
        Ok(Report { faces_in, faces_out: faces_in, verts_out, counts, quality, detail: json!({ "params": q, "report": r }), ..Report::default() })
    }
}
