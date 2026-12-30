//! Interface pin (FYM-L1b1r): three later-lane modules written against the PUBLIC API only, as an outside crate sees
//! it (copied from the REV-FYM-L1b1 review's sketches, unchanged): (i) L5 visibility-weighted decimate (Transform),
//! (ii) L8 box template (Solver -> Poly patch), (iii) L4b voxel fallback (fixed polylines, SolidUnion). If a change to
//! asset.rs / module.rs / regions.rs / registry.rs breaks this file, it breaks those lanes: that needs a reviewed
//! ROUTER_v03, not an edit here.
use std::collections::BTreeMap;
use std::sync::Arc;

use fymesher_core::asset::{Analysis, AnalysisKind, Asset, Provenance, RefName, Scope, Surface};
use fymesher_core::decimate::{decimate, DecimateParams};
use fymesher_core::module::{
    parse_typed, run_step, Claim, InputSlot, Inputs, Module, ModuleInfo, ModuleKind, ParamDoc, Params, RegionCtx, Report,
    RunCtx, SlotScope, Connectivity, Cost, Determinism, Licence, ProblemClass,
};
use fymesher_core::quad::poly::PolyMesh;
use fymesher_core::regions::{
    ClaimPayload, CurveDemand, ErrCurve, Estimate, Patch, SeamMode, SeamVertexId,
};
use fymesher_core::registry::Registry;
use fymesher_core::{Error, Result, TriMesh};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

const fn info(id: &'static str, kind: ModuleKind) -> ModuleInfo {
    ModuleInfo {
        id, version: 1, kind, classes: &[ProblemClass::Any], connectivity: Connectivity::Preserving,
        licence: Licence::Permissive, determinism: Determinism::Exact, cost: Cost::Light, timeout_s: Some(600),
        weights: None, summary: "review sketch", catalogue: &[], bytes_per_tri: 0.0,
    }
}

// ---------------------------------------------------------------- (i) L5 visibility-weighted decimate (Transform)
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct VisDecParams { #[serde(default = "tf")] target_faces: usize }
fn tf() -> usize { 4 }
struct VisDecimate;
static VIS_DEC: ModuleInfo = info("decimate.qem_vis", ModuleKind::Transform);
impl Module for VisDecimate {
    fn info(&self) -> &'static ModuleInfo { &VIS_DEC }
    fn params_doc(&self) -> &'static [ParamDoc] { &[] }
    fn default_params(&self) -> Value { json!({}) }
    fn parse_params(&self, v: &Value) -> Result<Params> { parse_typed::<VisDecParams>(VIS_DEC.id, v) }
    fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
        vec![
            InputSlot { name: "vis", kind: AnalysisKind::Visibility, scope: SlotScope::Main, required: true },
            InputSlot { name: "creases", kind: AnalysisKind::Features, scope: SlotScope::Main, required: false },
        ]
    }
    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        let pp = p.get::<VisDecParams>()?;
        let Analysis::Visibility(vis) = cx.inputs.require("vis")?.clone() else { return Err(Error::Recipe("vis kind".into())) };
        let crease_edges = match cx.inputs.get("creases") { Some(Analysis::Features(f)) => Some(f.edges.clone()), _ => None };
        let m = cx.asset.tri()?;
        if vis.score.len() != m.n_faces() { return Err(Error::Invalid("stale visibility".into())); }
        cx.check_deadline()?;
        let faces_in = m.n_faces();
        // L5 adds `face_weights: Some(vis.score)` to DecimateParams; read-only here
        let (out, _stats) = decimate(m, &DecimateParams { target_faces: pp.target_faces, crease_edges, ..Default::default() });
        let (fo, vo) = (out.n_faces(), out.n_verts());
        cx.asset.replace_surface(Surface::Tri(Arc::new(out)));
        Ok(Report { faces_in, faces_out: fo, verts_out: vo, ..Report::default() })
    }
}

// a Visibility producer
struct Vis;
static VIS: ModuleInfo = info("analysis.visibility", ModuleKind::Analysis);
#[derive(Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct NoP {}
impl Module for Vis {
    fn info(&self) -> &'static ModuleInfo { &VIS }
    fn params_doc(&self) -> &'static [ParamDoc] { &[] }
    fn default_params(&self) -> Value { json!({}) }
    fn parse_params(&self, v: &Value) -> Result<Params> { parse_typed::<NoP>(VIS.id, v) }
    fn provides(&self, _p: &Params) -> Vec<AnalysisKind> { vec![AnalysisKind::Visibility] }
    fn run(&self, cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
        let v = fymesher_core::face_visibility(cx.asset.tri()?, &fymesher_core::VisParams { dirs: 8, ..Default::default() })?;
        cx.provide(AnalysisKind::Visibility, Analysis::Visibility(Arc::new(v)))?;
        Ok(Report::default())
    }
}

fn grid(n: usize) -> TriMesh {
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for j in 0..=n { for i in 0..=n { pos.push([i as f64, j as f64, ((i * 7 + j * 3) % 5) as f64 * 0.1]); } }
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    for j in 0..n { for i in 0..n { tri.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]); tri.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]); } }
    TriMesh::new(pos, tri)
}

#[test]
fn sketch_i_vis_weighted_decimate() {
    let reg = Registry::builtin();
    let mut a = Asset::from_mesh(grid(6), Provenance::Unknown);
    let vp = Vis.parse_params(&json!({})).unwrap();
    let k = run_step(&Vis, &mut a, &reg, &Inputs::default(), "vis_outer", &vp, None).unwrap().provided.remove(0);
    let mut inp = Inputs::default();
    inp.bind("vis", k.clone(), a.analysis(&Scope::Main, &k).unwrap());
    let p = VisDecimate.parse_params(&json!({"target_faces": 20})).unwrap();
    let out = run_step(&VisDecimate, &mut a, &reg, &inp, "dec", &p, None).unwrap();
    assert!(out.report.faces_out <= 20 + 2);
    // after the transform the visibility of the OLD surface is no longer served
    assert!(a.analysis(&Scope::Main, &k).is_err());
}

// ---------------------------------------------------------------- (ii) L8 box template (Solver -> Poly patch)
struct BoxTemplate;
static BOX: ModuleInfo = ModuleInfo { classes: &[ProblemClass::PlanarHardSurface], connectivity: Connectivity::SurfaceOnly, ..info("template.box", ModuleKind::Solver) };
impl Module for BoxTemplate {
    fn info(&self) -> &'static ModuleInfo { &BOX }
    fn params_doc(&self) -> &'static [ParamDoc] { &[] }
    fn default_params(&self) -> Value { json!({}) }
    fn parse_params(&self, v: &Value) -> Result<Params> { parse_typed::<NoP>(BOX.id, v) }
    fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
        vec![InputSlot { name: "structure", kind: AnalysisKind::Structure, scope: SlotScope::Main, required: false }]
    }
    fn claim(&self, cx: &RegionCtx<'_>, _p: &Params) -> Result<Option<Claim>> {
        let Some(ClaimPayload(hint)) = &cx.scope.claim else { return Ok(None) };
        if hint.get("term").and_then(Value::as_str) != Some("box") { return Ok(None); }
        let _structure = cx.inputs.get("structure");
        Ok(Some(Claim { region: cx.scope.region, confidence: 0.9, evidence: BTreeMap::from([("planar_residual_d".into(), 1e-4)]), payload: ClaimPayload(hint.clone()) }))
    }
    fn estimate(&self, cx: &RegionCtx<'_>, _p: &Params) -> Result<Estimate> {
        let r = &cx.regions.regions[cx.scope.region as usize];
        let curves: Vec<u32> = r.loops.iter().flatten().map(|(c, _)| *c).collect();
        Ok(Estimate {
            curve: ErrCurve { points: vec![(0.0, 12)], min_tris: 12 },
            demands: curves.iter().map(|&c| CurveDemand { curve: c, count_at_err: vec![(0.0, 1)], multiple_of: 1, tie: vec![], min: 1 }).collect(),
        })
    }
    fn run_region(&self, cx: &RegionCtx<'_>, _p: &Params, _tris: usize) -> Result<(Patch, Report)> {
        cx.check_deadline()?;
        let rs = cx.regions;
        let r = &rs.regions[cx.scope.region as usize];
        // boundary: every curve's polyline in loop order; positions copied bit-equal from Regions.seam
        let mut pos = Vec::new();
        let mut seam_map = Vec::new();
        let mut idx: BTreeMap<SeamVertexId, u32> = BTreeMap::new();
        for lp in &r.loops {
            for &(c, rev) in lp {
                let mut pl = rs.curves[c as usize].polyline.clone();
                if rev { pl.reverse(); }
                for s in pl {
                    idx.entry(s).or_insert_with(|| { pos.push(rs.seam[s.0 as usize]); seam_map.push((pos.len() as u32 - 1, s)); pos.len() as u32 - 1 });
                }
            }
        }
        let n = pos.len() as u32;
        let faces = if n >= 4 { vec![(0..n).collect::<Vec<u32>>()] } else { vec![] };
        let patch = Patch { surface: Surface::Poly(Arc::new(PolyMesh { positions: pos, faces })), seam_map };
        Ok((patch, Report::default()))
    }
}

// ---------------------------------------------------------------- (iii) L4b voxel fallback, fixed polylines + SolidUnion
struct VoxelRegion;
static VOX: ModuleInfo = ModuleInfo { connectivity: Connectivity::SurfaceOnly, ..info("voxel.remesh", ModuleKind::Fallback) };
impl Module for VoxelRegion {
    fn info(&self) -> &'static ModuleInfo { &VOX }
    fn params_doc(&self) -> &'static [ParamDoc] { &[] }
    fn default_params(&self) -> Value { json!({}) }
    fn parse_params(&self, v: &Value) -> Result<Params> { parse_typed::<NoP>(VOX.id, v) }
    fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
        vec![InputSlot { name: "bvh", kind: AnalysisKind::Bvh, scope: SlotScope::Ref("cleaned"), required: true }]
    }
    fn estimate(&self, cx: &RegionCtx<'_>, _p: &Params) -> Result<Estimate> {
        let n = cx.scope.faces.len() + cx.scope.margin_faces.len();
        Ok(Estimate { curve: ErrCurve { points: vec![(1e-3, n * 4), (1e-2, n), (1e-1, n / 4 + 1)], min_tris: 2 }, demands: vec![] })
    }
    fn run_region(&self, cx: &RegionCtx<'_>, _p: &Params, tris: usize) -> Result<(Patch, Report)> {
        let cleaned = cx.asset.reference(&RefName("cleaned".into()))?;
        let Analysis::Bvh(bvh) = cx.asset.base(&Scope::Ref(RefName("cleaned".into())), AnalysisKind::Bvh)? else { unreachable!() };
        let _ = (cleaned.n_faces(), bvh.len(), tris);
        // (stand-in for the SDF + nets + pull-back): one triangle fan per region loop, boundary = the fixed polylines
        let rs = cx.regions;
        let r = &rs.regions[cx.scope.region as usize];
        let mut pos = Vec::new();
        let mut tri = Vec::new();
        let mut seam_map = Vec::new();
        for lp in &r.loops {
            let first = pos.len() as u32;
            for &(c, rev) in lp {
                let mut pl = rs.curves[c as usize].polyline.clone();
                if rev { pl.reverse(); }
                pl.pop(); // the next curve starts at this corner
                for s in pl { seam_map.push((pos.len() as u32, s)); pos.push(rs.seam[s.0 as usize]); }
            }
            let last = pos.len() as u32;
            let mut ctr = [0.0; 3];
            for p in &pos[first as usize..] { for k in 0..3 { ctr[k] += p[k] / (last - first) as f64; } }
            pos.push(ctr);
            for i in first..last { tri.push([i, if i + 1 == last { first } else { i + 1 }, last]); }
        }
        if cx.scope.seam_mode == SeamMode::SolidUnion { seam_map.clear(); } // closed solid; stitcher unions
        Ok((Patch { surface: Surface::Tri(Arc::new(TriMesh::new(pos, tri))), seam_map }, Report::default()))
    }
}

#[test]
fn sketches_ii_iii_compile_and_are_registrable() {
    static B: BoxTemplate = BoxTemplate;
    static V: VoxelRegion = VoxelRegion;
    static D: VisDecimate = VisDecimate;
    let reg = Registry::builtin().with(&[&B, &V, &D]);
    assert_eq!(reg.iter().count(), Registry::builtin().iter().count() + 3);
}

