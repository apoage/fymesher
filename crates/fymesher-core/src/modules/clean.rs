//! `clean.t210`: S1 shell clean of raw / double-shell triangle meshes (`clean::clean`, T210 method).

#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::asset::Surface;
use crate::bounds::{check_params, reject_unknown_fields};
use crate::clean::{CleanParams, CleanReport};
use crate::module::{
    parse_typed, Connectivity, Cost, Determinism, Licence, Module, ModuleInfo, ModuleKind, ParamDoc, Params,
    ProblemClass, Report, RunCtx,
};
use crate::{Error, Result};

/// Wrapper module for `clean::clean` (T210 method).
pub struct CleanT210;

/// Registered instance of [`CleanT210`].
pub static CLEAN_T210: CleanT210 = CleanT210;

static INFO: ModuleInfo = ModuleInfo {
    id: "clean.t210",
    version: 1,
    kind: ModuleKind::Transform,
    classes: &[ProblemClass::DoubleShellGenerated, ProblemClass::RawSoup, ProblemClass::Any],
    connectivity: Connectivity::Preserving,
    licence: Licence::Permissive,
    determinism: Determinism::Exact,
    cost: Cost::Light,
    timeout_s: None,
    weights: None,
    summary: "T210 shell clean: weld, ray-escape visibility drop, strip, repairs, manifold fix and hole seal",
    catalogue: &["H01"],
    bytes_per_tri: 220.0,
};

static PARAMS_DOC: &[ParamDoc] = &[
    ParamDoc { name: "weld", ty: "f64", default: "1e-6", doc: "weld grid cell size in mesh units (finite)" },
    ParamDoc { name: "k1", ty: "usize", default: "8", doc: "stage-1 rays per face (1..=4096)" },
    ParamDoc { name: "k2", ty: "usize", default: "56", doc: "stage-2 rays per face (0..=4096)" },
    ParamDoc { name: "eps", ty: "f64", default: "2e-4", doc: "ray origin offset along face normal (> 0, finite)" },
    ParamDoc { name: "min_escapes", ty: "usize", default: "1", doc: "minimum escaping rays to count as seen (0..=1; 0 = keep all non-degenerate faces)" },
    ParamDoc { name: "seed", ty: "u64", default: "20261201", doc: "deterministic ray seed" },
    ParamDoc { name: "strip", ty: "bool", default: "true", doc: "drop small / non-positive-volume components" },
    ParamDoc { name: "strip_max_tris", ty: "usize", default: "64", doc: "confetti face-count threshold" },
    ParamDoc { name: "k3", ty: "usize", default: "192", doc: "repair stage-3 rays per face (0..=4096)" },
    ParamDoc { name: "k3_rounds", ty: "usize", default: "6", doc: "k3 repair passes (0..=1000)" },
    ParamDoc { name: "partner_rounds", ty: "usize", default: "32", doc: "partner repair passes (0..=1000)" },
    ParamDoc { name: "seal", ty: "bool", default: "true", doc: "seal open boundary loops" },
    ParamDoc { name: "seal_dp_max", ty: "usize", default: "160", doc: "maximum loop edges for direct Liepa DP (0..=512)" },
    ParamDoc { name: "seal_big_dirs", ty: "usize", default: "24", doc: "candidate projection directions for big loops (0..=4096)" },
    ParamDoc { name: "passes", ty: "usize", default: "4", doc: "clean passes over the mesh (0..=1000)" },
    // FYM-H1 `fill` (minimal | refine | fair) is NOT listed: it is left out of the canonical params while `minimal` (so
    // default params, their hash and every default report stay byte-identical), and a documented param must be in the
    // canonical JSON (tests/framework_modules.rs). Documented in docs/API.md (FYM-H1).
];

fn validate_clean_params(cp: &CleanParams) -> Result<()> {
    let bad = |f: &str, msg: &str| Err(Error::Invalid(format!("{}: params: {f} {msg}", INFO.id)));
    if !cp.weld.is_finite() {
        return bad("weld", "must be finite");
    }
    if !(1_000..=100_000_000).contains(&cp.vis_proxy_faces) {
        return bad("vis_proxy_faces", "must be in 1000..=100000000");
    }
    if !(cp.eps.is_finite() && cp.eps > 0.0) {
        return bad("eps", "must be finite and > 0");
    }
    if !cp.slab_max.is_finite() {
        return bad("slab_max", "must be finite");
    }
    if !cp.seal_big_min_cos.is_finite() {
        return bad("seal_big_min_cos", "must be finite");
    }
    if !cp.seal_big_mean_cos.is_finite() {
        return bad("seal_big_mean_cos", "must be finite");
    }
    if !(cp.seal_big_cone_deg.is_finite() && (0.0..=180.0).contains(&cp.seal_big_cone_deg)) {
        return bad("seal_big_cone_deg", "must be finite and in 0..=180");
    }
    if !(cp.seal_pierce_max_share.is_finite() && (0.0..=1.0).contains(&cp.seal_pierce_max_share)) {
        return bad("seal_pierce_max_share", "must be finite and in 0..=1");
    }
    if !cp.passes_stop.is_finite() {
        return bad("passes_stop", "must be finite");
    }
    if crate::fill::FillMode::parse(&cp.fill).is_none() {
        return bad("fill", &format!("must be one of minimal, refine, fair, got '{}'", cp.fill));
    }
    if !(cp.close_max_hidden_gain.is_finite() && (0.0..=1.0).contains(&cp.close_max_hidden_gain)) {
        return bad("close_max_hidden_gain", &format!("must be in [0, 1], got {}", cp.close_max_hidden_gain));
    }
    if !crate::clean::CLOSE_MODES.contains(&cp.close.as_str()) {
        return bad("close", &format!("must be one of outer, force, none, got '{}'", cp.close));
    }
    if let Err(e) = cp.keeps_inner_parts() {
        return Err(Error::Invalid(format!("{}: params: {e}", INFO.id)));
    }
    check_params(&format!("{}: params", INFO.id), cp)
}

impl Module for CleanT210 {
    fn info(&self) -> &'static ModuleInfo {
        &INFO
    }

    fn params_doc(&self) -> &'static [ParamDoc] {
        PARAMS_DOC
    }

    fn default_params(&self) -> Value {
        // `keep_closed` (FYM-GM1b) and `fill` (FYM-H1) are skipped when off / minimal in the report's params dump; the
        // schema (and `reject_unknown_fields`) must list them or a recipe step could never set them
        let mut v = serde_json::to_value(CleanParams::default()).unwrap_or_else(|_| json!({}));
        if let Some(o) = v.as_object_mut() {
            o.insert("keep_closed".into(), json!(false));
            // FYM-FIX294: same rule for `seal_zip` (opt-in)
            o.insert("seal_zip".into(), json!(false));
            o.insert("fill".into(), json!("minimal"));
            // FYM-A11: same rule for `cut_nonmanifold` (on by default under `run --attributes`, see docs/API.md)
            o.insert("cut_nonmanifold".into(), json!(false));
            // FYM-A13: same rule for `cut_sheets` (opt-in everywhere)
            o.insert("cut_sheets".into(), json!(false));
            // FYM-C1: same rule for `close` (opt-in: "outer" | "force")
            o.insert("close".into(), json!(""));
            // FYM-K1: `inner_parts` (default keep, skipped when keep) and its FYM-DG3 alias `keep_inner_parts` (absent)
            o.insert("inner_parts".into(), json!("keep"));
            o.insert("keep_inner_parts".into(), Value::Null);
            // FYM-C3b: same rule for the two opt-in steps of `close: outer`
            o.insert("close_resolve_fill_crossings".into(), json!(false));
            o.insert("close_reject_crossings".into(), json!(false));
            o.insert("close_skin_arrangement".into(), json!(false));
            o.insert("close_max_hidden_gain".into(), json!(0.0));
            // FYM-GM4c: same rule for `order_free` (opt-in)
            o.insert("order_free".into(), json!(false));
            // FYM-GM3: same rule for the proxy visibility (opt-in, big inputs)
            o.insert("vis_proxy_above".into(), json!(0));
            o.insert("vis_proxy_faces".into(), json!(crate::clean::VIS_PROXY_FACES));
        }
        v
    }

    fn parse_params(&self, v: &Value) -> Result<Params> {
        if !v.is_null() {
            reject_unknown_fields(INFO.id, v, &self.default_params())?;
            if let Err(e) = CleanParams::check_json(v) {
                return Err(Error::Invalid(format!("{}: params: {e}", INFO.id)));
            }
        }
        let p = parse_typed::<CleanParams>(INFO.id, v)?;
        validate_clean_params(p.get::<CleanParams>()?)?;
        Ok(p)
    }

    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        cx.check_deadline()?;
        crate::io::validate(cx.asset.tri()?)?;
        let cp = p.get::<CleanParams>()?;
        // N2 ownership: take the mesh without cloning when unpinned, drop `raw` before storing `out`
        let raw = std::mem::take(cx.asset.tri_mut()?);
        // FYM-FIX328b: the clean's warnings (the retry snapshot) go to stderr and into the report
        let warned = std::cell::RefCell::new(Vec::new());
        let log = |s: &str| {
            if s.starts_with("warning: ") {
                eprintln!("{s}");
                warned.borrow_mut().push(s.to_string());
            }
        };
        let (out, rep): (crate::TriMesh, CleanReport) = crate::clean::clean(&raw, cp, &log);
        drop(raw);
        let (faces_in, faces_out, verts_out) = (rep.tris_in, out.n_faces(), out.n_verts());
        let mut counts = BTreeMap::from([
            ("passes".to_string(), rep.passes.len() as i64),
            ("boundary_edges_after_drop".to_string(), rep.boundary_edges_after_drop as i64),
            ("boundary_edges_final".to_string(), rep.boundary_edges_final as i64),
        ]);
        if let Some(k) = &rep.keep_closed {
            // FYM-GM1b keep_closed (only when on): watertight in / out, loops left, what was put back
            counts.insert("input_watertight".into(), i64::from(k.input_watertight));
            counts.insert("output_watertight".into(), i64::from(k.output_watertight));
            counts.insert("open_loops_final".into(), k.loops_after as i64);
            counts.insert("keep_closed_restored_regions".into(), k.restored_regions as i64);
            counts.insert("keep_closed_restored_faces".into(), k.restored_faces as i64);
            counts.insert("keep_closed_refused_regions".into(), k.refused_regions as i64);
        }
        if let Some(k) = &rep.inner_parts_kept {
            // FYM-DG3 / FYM-K1 inner_parts keep (only when an inner part was found)
            counts.insert("inner_parts_found".into(), k.found as i64);
            counts.insert("inner_parts_kept".into(), k.components as i64);
            counts.insert("inner_parts_kept_faces".into(), k.faces as i64);
        }
        if let Some(c) = &rep.nonmanifold_cut {
            // FYM-A11 cut_nonmanifold (only when on)
            counts.insert("nonmanifold_edges_in".into(), c.nonmanifold_edges_in as i64);
            counts.insert("nonmanifold_edges_cut".into(), c.edges_paired as i64);
            counts.insert("nonmanifold_edges_unpaired".into(), c.edges_unpaired as i64);
            counts.insert("nonmanifold_vertices_split".into(), c.vertices_split as i64);
        }
        if let Some(c) = &rep.sheet_cut {
            // FYM-A13 cut_sheets (only when on)
            counts.insert("sheet_edges_separated".into(), c.edges_separated as i64);
            counts.insert("sheet_vertex_copies".into(), c.vertex_copies as i64);
            counts.insert("sheet_components_after".into(), c.components_after as i64);
        }
        if let Some(c) = &rep.close {
            // FYM-C1 close (only when on)
            counts.insert("close_boundary_edges_before".into(), c.boundary_edges_before as i64);
            counts.insert("close_boundary_edges_after".into(), c.boundary_edges_after as i64);
            counts.insert("close_eroded_faces".into(), c.eroded_faces as i64);
            counts.insert("close_watertight".into(), i64::from(c.watertight_after));
        }
        let quality = BTreeMap::from([
            ("kept_share".to_string(), rep.kept_share),
            ("open_share_of_drop".to_string(), rep.open_share_of_drop),
        ]);
        let detail = serde_json::to_value(&rep)?;
        cx.asset.replace_surface(Surface::Tri(Arc::new(out)));
        Ok(Report {
            faces_in,
            faces_out,
            verts_out,
            counts,
            quality,
            warnings: warned.into_inner(),
            detail,
            ..Report::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FYM-H1m: the module's param schema must accept both opt-in switches together (a merge once listed only
    /// `keep_closed`, so a recipe step `{"keep_closed": true, "fill": "fair"}` failed with "unknown field `fill`").
    #[test]
    fn keep_closed_and_fill_are_both_accepted_by_the_module() {
        let m = CleanT210;
        let p = m.parse_params(&json!({"keep_closed": true, "fill": "fair"})).unwrap();
        let cp = p.get::<CleanParams>().unwrap();
        assert!(cp.keep_closed);
        assert_eq!(cp.fill, "fair");
        assert!(m.parse_params(&json!({"fill": "refine"})).is_ok());
        let e = m.parse_params(&json!({"fill": "bogus"})).err().expect("bogus fill rejected").to_string();
        assert!(e.contains("fill must be one of minimal, refine, fair"), "{e}");
    }

    /// FYM-C3b: a recipe step can switch on the two opt-in steps of `close: outer` (the schema lists them).
    #[test]
    fn c3b_close_opt_in_keys_are_accepted_by_the_module() {
        let m = CleanT210;
        let p = m
            .parse_params(&json!({"close": "outer", "close_resolve_fill_crossings": true, "close_skin_arrangement": true}))
            .unwrap();
        let cp = p.get::<CleanParams>().unwrap();
        assert!(cp.close_resolve_fill_crossings && cp.close_skin_arrangement);
    }
}
