//! FYM-L1b-1: the registry-wide module rules (ROUTER_v02 1.4) over DUMMY modules (one per kind, plus a seeded and
//! an external-process module), and the dummy route Segment (2 regions) -> Solver claim / abstain -> Fallback ->
//! Stitch. The rules iterate `Registry::builtin()` (empty in L1b-1) PLUS the dummies, so every module a later lane
//! registers runs through the same rules.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use std::time::{Duration, Instant};

use fymesher_core::asset::{Analysis, AnalysisKey, AnalysisKind, Asset, Provenance, Scope, Surface};
use fymesher_core::module::{
    parse_typed, run_step, unsupported, Claim, Connectivity, Cost, Determinism, InputSlot, Inputs, Licence, Module,
    ModuleInfo, ModuleKind, ParamDoc, Params, ProblemClass, RegionCtx, Report, RunCtx, SlotScope,
};
use fymesher_core::regions::{
    ClaimPayload, ErrCurve, Estimate, FaceLabels, Patch, Region, RegionScope, RegionStatus, Regions, SeamMode,
    SeamVertexId,
};
use fymesher_core::registry::Registry;
use fymesher_core::{Error, Result, TriMesh};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

// ------------------------------------------------------------------------------------------------ fixtures

fn tet_at(o: [f64; 3]) -> TriMesh {
    let p = |x: f64, y: f64, z: f64| [o[0] + x, o[1] + y, o[2] + z];
    TriMesh::new(
        vec![p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0), p(0.0, 1.0, 0.0), p(0.0, 0.0, 1.0)],
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
    )
}

fn concat(a: &TriMesh, b: &TriMesh) -> TriMesh {
    let n = a.positions.len() as u32;
    let mut m = a.clone();
    m.positions.extend_from_slice(&b.positions);
    m.triangles.extend(b.triangles.iter().map(|t| [t[0] + n, t[1] + n, t[2] + n]));
    m
}

/// Open n x n quad grid, triangulated (an open sheet).
fn grid(n: usize) -> TriMesh {
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            pos.push([i as f64 / n as f64, j as f64 / n as f64, ((i * 7 + j * 3) % 5) as f64 * 0.01]);
        }
    }
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    for j in 0..n {
        for i in 0..n {
            tri.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tri.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    TriMesh::new(pos, tri)
}

/// Good inputs, smallest first (Heavy modules use the first two).
fn fixtures() -> Vec<(&'static str, TriMesh)> {
    vec![
        ("tet", tet_at([0.0; 3])),
        ("two_tets", concat(&tet_at([0.0; 3]), &tet_at([3.0, 0.0, 0.0]))),
        ("grid8", grid(8)),
        ("grid24", grid(24)),
    ]
}

/// Adversarial inputs (1.4 "typed errors, never panic").
fn adversarial() -> Vec<(&'static str, TriMesh)> {
    let mut nan = tet_at([0.0; 3]);
    nan.positions[2][1] = f64::NAN;
    let fan = TriMesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, -1.0, 0.0], [0.5, 0.0, 1.0]],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    );
    let degenerate = TriMesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], vec![[0, 1, 2], [0, 0, 1]]);
    let oob = TriMesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 7]]);
    vec![
        ("empty", TriMesh::new(vec![], vec![])),
        ("one_triangle", TriMesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]])),
        ("nan_vertex", nan),
        ("nonmanifold_fan", fan),
        ("all_degenerate", degenerate),
        ("open_sheet", grid(3)),
        ("coincident_shells", concat(&tet_at([0.0; 3]), &tet_at([0.0; 3]))),
        ("index_out_of_range", oob),
    ]
}

// ------------------------------------------------------------------------------------------------ helpers

/// Typed error unless the mesh is usable: no faces, NaN/inf, out-of-range indices, zero area.
fn check_mesh(id: &str, m: &TriMesh) -> Result<()> {
    if m.n_faces() == 0 {
        return Err(Error::Invalid(format!("{id}: no faces")));
    }
    if m.positions.iter().any(|p| p.iter().any(|x| !x.is_finite())) {
        return Err(Error::Invalid(format!("{id}: NaN/inf coordinates")));
    }
    if m.triangles.iter().any(|t| t.iter().any(|&v| v as usize >= m.positions.len())) {
        return Err(Error::Invalid(format!("{id}: faces reference missing vertices")));
    }
    if m.area() <= 0.0 {
        return Err(Error::Invalid(format!("{id}: zero area")));
    }
    Ok(())
}

/// The faces of a region as a compact mesh; seam_map = its boundary vertices (sorted by patch vertex) -> the input
/// vertex id as SeamVertexId.
fn submesh(m: &TriMesh, faces: &[u32]) -> Patch {
    let mut map: BTreeMap<u32, u32> = BTreeMap::new();
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for &f in faces {
        let t = m.triangles[f as usize];
        let mut nt = [0u32; 3];
        for k in 0..3 {
            let n = map.len() as u32;
            nt[k] = *map.entry(t[k]).or_insert_with(|| {
                pos.push(m.positions[t[k] as usize]);
                n
            });
        }
        tri.push(nt);
    }
    let mut ec: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for t in &tri {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *ec.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let inv: BTreeMap<u32, u32> = map.iter().map(|(&g, &l)| (l, g)).collect();
    let mut bv: Vec<u32> = ec.iter().filter(|(_, &c)| c == 1).flat_map(|(&(a, b), _)| [a, b]).collect();
    bv.sort_unstable();
    bv.dedup();
    let seam_map = bv.into_iter().map(|v| (v, SeamVertexId(inv[&v]))).collect();
    Patch { surface: Surface::Tri(Arc::new(TriMesh::new(pos, tri))), seam_map }
}

fn region(id: u32, label: Option<u32>) -> Region {
    Region { id, label, owner: None, claim: None, loops: vec![], tris_budget: None, status: RegionStatus::Proposed }
}

/// One region over every face (what a recipe without a segment step routes).
fn whole_region(a: &Asset) -> (Regions, RegionScope) {
    let n = a.surface().n_faces();
    let regions = Regions {
        surface_gen: a.surface_gen(),
        on_surface: a.surface_hash(),
        face_region: vec![0; n],
        regions: vec![region(0, None)],
        curves: vec![],
        seam: vec![],
        is_corner: vec![],
    };
    let scope = scope_of(0, (0..n as u32).collect(), None);
    (regions, scope)
}

fn scope_of(region: u32, faces: Vec<u32>, claim: Option<ClaimPayload>) -> RegionScope {
    RegionScope {
        region,
        faces: faces.into(),
        margin_faces: Vec::<u32>::new().into(),
        margin_cells: 0.0,
        claim,
        seam_mode: SeamMode::Shared,
    }
}

fn hash_hex(x: u64) -> String {
    format!("{x:016x}")
}

fn ctx(e: Error, id: &str, step: &str, region: Option<u32>) -> Error {
    Error::Module { module: id.to_string(), step: Some(step.to_string()), region, source: Box::new(e) }
}

/// Bind every input slot (1.3): base kinds from the asset, produced kinds by running the first registered provider
/// first (one level deep; enough for the dummies). A required slot with no provider is `Err(Recipe)`.
fn bind_inputs(reg: &Registry, m: &dyn Module, p: &Params, a: &mut Asset) -> Result<Inputs> {
    let mut inputs = Inputs::default();
    for s in m.inputs(p) {
        let scope = match s.scope {
            SlotScope::Main => Scope::Main,
            SlotScope::Ref(_) => return Err(Error::Recipe("the dummies bind no Ref slots".into())),
        };
        if s.kind.is_base() {
            let v = a.base(&scope, s.kind)?;
            inputs.bind(s.name, AnalysisKey::base(s.kind), v);
            continue;
        }
        let provider = reg.iter().find(|q| {
            q.info().id != m.info().id
                && q.parse_params(&q.default_params()).is_ok_and(|qp| q.provides(&qp).contains(&s.kind))
        });
        match provider {
            Some(q) => {
                let qp = q.parse_params(&q.default_params())?;
                let out = run_step(q, a, reg, &Inputs::default(), &format!("dep:{}", q.info().id), &qp, None)?;
                let key = out.provided.into_iter().find(|k| k.kind == s.kind).expect("provider provided its kind");
                inputs.bind(s.name, key.clone(), a.analysis(&Scope::Main, &key)?);
            }
            None if s.required => return Err(Error::Recipe(format!("input '{}' ({:?}) has no producer", s.name, s.kind))),
            None => {}
        }
    }
    Ok(inputs)
}

/// Drive one module through the methods its kind requires (the executor's role) and return its canonical
/// identity bytes (surface content hash, `Analysis::canonical_hash` of every provided value, report minus
/// seconds / peak RSS, claim, estimate, patch). Every error carries the module context.
fn exercise(reg: &Registry, m: &'static dyn Module, mesh: &TriMesh, params: &Value, deadline: Option<Instant>) -> Result<String> {
    let id = m.info().id;
    let p = m.parse_params(params)?;
    let mut a = Asset::from_mesh(mesh.clone(), Provenance::Synthetic);
    let inputs = bind_inputs(reg, m, &p, &mut a).map_err(|e| ctx(e, id, "s", None))?;
    let mut out = Vec::new();
    match m.info().kind {
        ModuleKind::Analysis | ModuleKind::Transform | ModuleKind::Segment | ModuleKind::Regulariser => {
            let so = run_step(m, &mut a, reg, &inputs, "s", &p, deadline)?;
            out.push(format!("surface {}", hash_hex(a.surface_hash().0)));
            for k in &so.provided {
                out.push(format!("{:?} {}", k.kind, hash_hex(a.analysis(&Scope::Main, k)?.canonical_hash().0)));
            }
            out.push(so.report.identity_json());
        }
        ModuleKind::Solver | ModuleKind::Fallback => {
            let (regions, scope) = whole_region(&a);
            let cx = RegionCtx { asset: &a, regions: &regions, scope: &scope, reg, inputs: &inputs, step: "s", deadline };
            let r = (|| -> Result<()> {
                if m.info().kind == ModuleKind::Solver {
                    out.push(serde_json::to_string(&m.claim(&cx, &p)?)?);
                }
                let est = m.estimate(&cx, &p)?;
                out.push(serde_json::to_string(&est)?);
                let (patch, rep) = m.run_region(&cx, &p, est.curve.tris_at(f64::INFINITY))?;
                out.push(format!("patch {} {:?}", hash_hex(patch.surface.content_hash().0), patch.seam_map));
                out.push(rep.identity_json());
                Ok(())
            })();
            r.map_err(|e| ctx(e, id, "s", Some(0)))?;
        }
        ModuleKind::Stitch => {
            let (regions, _) = whole_region(&a);
            let patch = Patch { surface: a.surface().clone(), seam_map: vec![] };
            let (s, rep) = m.stitch(&regions, &[(0, patch)], &p).map_err(|e| ctx(e, id, "s", None))?;
            out.push(format!("stitched {}", hash_hex(s.content_hash().0)));
            out.push(rep.identity_json());
        }
        ModuleKind::Metric => {
            let cand = Asset::from_mesh(mesh.clone(), Provenance::Synthetic);
            let rep = m.evaluate(&a, &cand, None, &p).map_err(|e| ctx(e, id, "s", None))?;
            out.push(rep.identity_json());
        }
    }
    Ok(out.join("\n"))
}

fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

// ------------------------------------------------------------------------------------------------ dummy modules

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScaleParams {
    #[serde(default = "two")]
    factor: f64,
}
fn two() -> f64 {
    2.0
}

/// Transform: scales every vertex (rayon), reads the optional base `Topology` slot.
struct Scale;
static SCALE: ModuleInfo = ModuleInfo { classes: &[ProblemClass::Any], ..const_info("transform.scale", ModuleKind::Transform) };
impl Module for Scale {
    fn info(&self) -> &'static ModuleInfo {
        &SCALE
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[ParamDoc { name: "factor", ty: "f64", default: "2.0", doc: "uniform scale, > 0" }]
    }
    fn default_params(&self) -> Value {
        json!({"factor": 2.0})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        let p = parse_typed::<ScaleParams>(SCALE.id, v)?;
        let f = p.get::<ScaleParams>()?.factor;
        if !(f.is_finite() && f > 0.0) {
            return Err(Error::Invalid(format!("{}: params: factor must be finite and > 0, got {f}", SCALE.id)));
        }
        Ok(p)
    }
    fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
        vec![InputSlot { name: "topo", kind: AnalysisKind::Topology, scope: SlotScope::Main, required: false }]
    }
    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        let f = p.get::<ScaleParams>()?.factor;
        check_mesh(SCALE.id, cx.asset.tri()?)?;
        cx.check_deadline()?;
        let boundary = match cx.inputs.get("topo") {
            Some(Analysis::Topology(t)) => t.boundary_edges as i64,
            _ => -1,
        };
        let faces_in = cx.asset.surface().n_faces();
        let m = cx.asset.tri_mut()?;
        m.positions.par_iter_mut().for_each(|q| {
            for x in q.iter_mut() {
                *x *= f;
            }
        });
        Ok(Report {
            faces_in,
            faces_out: m.n_faces(),
            verts_out: m.n_verts(),
            counts: BTreeMap::from([("boundary_edges".to_string(), boundary)]),
            ..Report::default()
        })
    }
}

/// `ModuleInfo` with the dummy defaults (const so the statics can use struct-update syntax).
const fn const_info(id: &'static str, kind: ModuleKind) -> ModuleInfo {
    ModuleInfo {
        id,
        version: 1,
        kind,
        classes: &[ProblemClass::Any],
        connectivity: Connectivity::SurfaceOnly,
        licence: Licence::Permissive,
        determinism: Determinism::Exact,
        cost: Cost::Light,
        timeout_s: None,
        weights: None,
        summary: "dummy module for the registry-wide tests",
        catalogue: &[],
        bytes_per_tri: 0.0,
    }
}

#[derive(Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct NoParams {}

/// Analysis producer: `Measures` {faces, area, components (base)}; optional `Labels` slot (bound when a segmenter
/// is registered).
struct FaceStats;
static FACE_STATS: ModuleInfo = const_info("analysis.face_stats", ModuleKind::Analysis);
impl Module for FaceStats {
    fn info(&self) -> &'static ModuleInfo {
        &FACE_STATS
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<NoParams>(FACE_STATS.id, v)
    }
    fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
        vec![InputSlot { name: "labels", kind: AnalysisKind::Labels, scope: SlotScope::Main, required: false }]
    }
    fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
        vec![AnalysisKind::Measures]
    }
    fn run(&self, cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
        check_mesh(FACE_STATS.id, cx.asset.tri()?)?;
        let comps = match cx.asset.base(&Scope::Main, AnalysisKind::Components)? {
            Analysis::Components(c) => c.1.len() as f64,
            _ => unreachable!(),
        };
        let m = cx.asset.tri()?;
        let mut meas = BTreeMap::from([
            ("faces".to_string(), m.n_faces() as f64),
            ("area".to_string(), m.area()),
            ("components".to_string(), comps),
        ]);
        if let Some(Analysis::Labels(l)) = cx.inputs.get("labels") {
            meas.insert("labels".to_string(), l.hint.len() as f64);
        }
        cx.provide(AnalysisKind::Measures, Analysis::Measures(Arc::new(meas)))?;
        Ok(Report::default())
    }
}

/// Segment: one label per edge-connected component (base `Components`), a hint per label.
struct Components2;
static SEGMENT: ModuleInfo = const_info("segment.components", ModuleKind::Segment);
impl Module for Components2 {
    fn info(&self) -> &'static ModuleInfo {
        &SEGMENT
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<NoParams>(SEGMENT.id, v)
    }
    fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
        vec![AnalysisKind::Labels]
    }
    fn run(&self, cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
        check_mesh(SEGMENT.id, cx.asset.tri()?)?;
        let (labels, sizes) = match cx.asset.base(&Scope::Main, AnalysisKind::Components)? {
            Analysis::Components(c) => (c.0.clone(), c.1.clone()),
            _ => unreachable!(),
        };
        let hint = sizes.iter().enumerate().map(|(i, &n)| Some(ClaimPayload(json!({"component": i, "faces": n})))).collect();
        cx.provide(AnalysisKind::Labels, Analysis::Labels(Arc::new(FaceLabels { labels, hint })))?;
        Ok(Report { counts: BTreeMap::from([("regions".to_string(), sizes.len() as i64)]), ..Report::default() })
    }
}

/// Solver: claims a region that is a closed 4-face shell (a tetrahedron), abstains otherwise.
struct TetSolver;
static SOLVER: ModuleInfo = ModuleInfo { classes: &[ProblemClass::PlanarHardSurface], ..const_info("solver.tet", ModuleKind::Solver) };
impl Module for TetSolver {
    fn info(&self) -> &'static ModuleInfo {
        &SOLVER
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<NoParams>(SOLVER.id, v)
    }
    fn claim(&self, cx: &RegionCtx<'_>, _p: &Params) -> Result<Option<Claim>> {
        let m = cx.asset.tri()?;
        check_mesh(SOLVER.id, m)?;
        let patch = submesh(m, &cx.scope.faces);
        if cx.scope.faces.len() != 4 || !patch.seam_map.is_empty() {
            return Ok(None);
        }
        Ok(Some(Claim {
            region: cx.scope.region,
            confidence: 1.0,
            evidence: BTreeMap::from([("faces".to_string(), 4.0)]),
            payload: ClaimPayload(json!({"template": "tet"})),
        }))
    }
    fn estimate(&self, cx: &RegionCtx<'_>, _p: &Params) -> Result<Estimate> {
        check_mesh(SOLVER.id, cx.asset.tri()?)?;
        Ok(Estimate { curve: ErrCurve { points: vec![(0.0, 4)], min_tris: 4 }, demands: vec![] })
    }
    fn run_region(&self, cx: &RegionCtx<'_>, _p: &Params, _tris: usize) -> Result<(Patch, Report)> {
        let m = cx.asset.tri()?;
        check_mesh(SOLVER.id, m)?;
        let patch = submesh(m, &cx.scope.faces);
        let n = patch.surface.n_faces();
        Ok((patch, Report { faces_in: cx.scope.faces.len(), faces_out: n, ..Report::default() }))
    }
}

/// Fallback: copies the region's faces (ignores the budget); declares a timeout and checks the deadline.
struct CopyFallback;
static FALLBACK: ModuleInfo = ModuleInfo { timeout_s: Some(60), ..const_info("fallback.copy", ModuleKind::Fallback) };
impl Module for CopyFallback {
    fn info(&self) -> &'static ModuleInfo {
        &FALLBACK
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<NoParams>(FALLBACK.id, v)
    }
    fn estimate(&self, cx: &RegionCtx<'_>, _p: &Params) -> Result<Estimate> {
        check_mesh(FALLBACK.id, cx.asset.tri()?)?;
        cx.check_deadline()?;
        let n = cx.scope.faces.len();
        Ok(Estimate { curve: ErrCurve { points: vec![(0.0, n), (1.0, (n / 2).max(1))], min_tris: 1 }, demands: vec![] })
    }
    fn run_region(&self, cx: &RegionCtx<'_>, _p: &Params, tris: usize) -> Result<(Patch, Report)> {
        let m = cx.asset.tri()?;
        check_mesh(FALLBACK.id, m)?;
        cx.check_deadline()?;
        let patch = submesh(m, &cx.scope.faces);
        let n = patch.surface.n_faces();
        Ok((patch, Report { faces_in: cx.scope.faces.len(), faces_out: n, counts: BTreeMap::from([("budget".to_string(), tris as i64)]), ..Report::default() }))
    }
}

/// Stitch: concatenates Tri patches (no position welding).
struct ConcatStitch;
static STITCH: ModuleInfo = const_info("stitch.concat", ModuleKind::Stitch);
impl Module for ConcatStitch {
    fn info(&self) -> &'static ModuleInfo {
        &STITCH
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<NoParams>(STITCH.id, v)
    }
    fn stitch(&self, _regions: &Regions, patches: &[(u32, Patch)], _p: &Params) -> Result<(Surface, Report)> {
        let mut out = TriMesh::new(vec![], vec![]);
        for (_, p) in patches {
            out = concat(&out, p.surface.tri()?);
        }
        check_mesh(STITCH.id, &out)?;
        let rep = Report { faces_out: out.n_faces(), verts_out: out.n_verts(), ..Report::default() };
        Ok((Surface::Tri(Arc::new(out)), rep))
    }
}

/// Metric: candidate / reference face ratio.
struct FaceRatio;
static METRIC: ModuleInfo = const_info("metric.face_ratio", ModuleKind::Metric);
impl Module for FaceRatio {
    fn info(&self) -> &'static ModuleInfo {
        &METRIC
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<NoParams>(METRIC.id, v)
    }
    fn evaluate(&self, reference: &Asset, candidate: &Asset, _design: Option<&Asset>, _p: &Params) -> Result<Report> {
        check_mesh(METRIC.id, reference.tri()?)?;
        let r = candidate.surface().n_faces() as f64 / reference.surface().n_faces() as f64;
        Ok(Report { quality: BTreeMap::from([("face_ratio".to_string(), r)]), ..Report::default() })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct JitterParams {
    #[serde(default = "one_u64")]
    seed: u64,
    #[serde(default = "small")]
    amp: f64,
}
fn one_u64() -> u64 {
    1
}
fn small() -> f64 {
    1e-3
}

/// Seeded Transform: per-vertex jitter from a hash of (seed, vertex index).
struct Jitter;
static JITTER: ModuleInfo = ModuleInfo { determinism: Determinism::Seeded, ..const_info("transform.jitter", ModuleKind::Transform) };
impl Module for Jitter {
    fn info(&self) -> &'static ModuleInfo {
        &JITTER
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({"seed": 1, "amp": 1e-3})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<JitterParams>(JITTER.id, v)
    }
    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        let (seed, amp) = (p.get::<JitterParams>()?.seed, p.get::<JitterParams>()?.amp);
        check_mesh(JITTER.id, cx.asset.tri()?)?;
        let m = cx.asset.tri_mut()?;
        m.positions.par_iter_mut().enumerate().for_each(|(i, q)| {
            let mut h = seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for x in q.iter_mut() {
                h ^= h >> 33;
                h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
                h ^= h >> 33;
                *x += amp * ((h >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
            }
        });
        Ok(Report::default())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProcParams {
    #[serde(default = "true_prog")]
    program: String,
    #[serde(default)]
    args: Vec<String>,
}
fn true_prog() -> String {
    "true".to_string()
}

/// External-process module (1.7 h): spawns a child directly, polls it against the deadline, kills it on timeout
/// (`Error::Timeout`), maps a failed exit to `Error::External`.
struct ExternalProc;
static EXTERNAL: ModuleInfo = ModuleInfo {
    licence: Licence::External,
    determinism: Determinism::Nondeterministic,
    timeout_s: Some(30),
    ..const_info("external.process", ModuleKind::Transform)
};
impl Module for ExternalProc {
    fn info(&self) -> &'static ModuleInfo {
        &EXTERNAL
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({"program": "true", "args": []})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<ProcParams>(EXTERNAL.id, v)
    }
    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        let pp = p.get::<ProcParams>()?;
        check_mesh(EXTERNAL.id, cx.asset.tri()?)?;
        cx.check_deadline()?;
        let mut child = std::process::Command::new(&pp.program)
            .args(&pp.args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| Error::External { tool: pp.program.clone(), code: None, msg: format!("spawn: {e}") })?;
        loop {
            if let Some(st) = child.try_wait()? {
                return if st.success() {
                    Ok(Report { counts: BTreeMap::from([("exit".to_string(), 0)]), ..Report::default() })
                } else {
                    Err(Error::External { tool: pp.program.clone(), code: st.code(), msg: format!("exited with {st}") })
                };
            }
            if let Err(e) = cx.check_deadline() {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

static D_SCALE: Scale = Scale;
static D_FACE_STATS: FaceStats = FaceStats;
static D_SEGMENT: Components2 = Components2;
static D_SOLVER: TetSolver = TetSolver;
static D_FALLBACK: CopyFallback = CopyFallback;
static D_STITCH: ConcatStitch = ConcatStitch;
static D_METRIC: FaceRatio = FaceRatio;
static D_JITTER: Jitter = Jitter;
static D_EXTERNAL: ExternalProc = ExternalProc;

/// `Registry::builtin()` (empty in L1b-1) + every well-behaved dummy.
fn registry() -> Registry {
    Registry::builtin().with(&[
        &D_SCALE,
        &D_FACE_STATS,
        &D_SEGMENT,
        &D_SOLVER,
        &D_FALLBACK,
        &D_STITCH,
        &D_METRIC,
        &D_JITTER,
        &D_EXTERNAL,
    ])
}

/// The closed input of the contract tests. FYM-FIX302: `quad.route_a` refuses a LOD without faces, which is all a
/// tetrahedron ever gave it, so it gets spheres.
fn solid_at(id: &str, o: [f64; 3]) -> TriMesh {
    if id != "quad.route_a" {
        return tet_at(o);
    }
    let mut m = fymesher_core::primitives::icosphere(1.0, 3);
    for p in &mut m.positions {
        *p = [p[0] + o[0], p[1] + o[1], p[2] + o[2]];
    }
    m
}

fn two_solids(id: &str) -> TriMesh {
    concat(&solid_at(id, [0.0; 3]), &solid_at(id, [3.0, 0.0, 0.0]))
}

/// Fixtures a module may run on in cargo test (1.4 cost class); None = excluded (Gpu).
fn fixtures_for(m: &dyn Module) -> Option<Vec<(&'static str, TriMesh)>> {
    match m.info().cost {
        Cost::Light => Some(fixtures()),
        Cost::Heavy => {
            let id = m.info().id;
            Some(vec![("tet", solid_at(id, [0.0; 3])), ("two_tets", two_solids(id))])
        }
        Cost::Gpu => {
            eprintln!("skipped-by-class (Gpu): {}", m.info().id);
            None
        }
    }
}

// ------------------------------------------------------------------------------------------------ static rules

/// `dyn Module` / `dyn Loader` / `dyn Writer` are object-safe and the shared types are `Send + Sync` (compile time).
const _: () = {
    const fn send_sync<T: ?Sized + Send + Sync>() {}
    send_sync::<dyn Module>();
    send_sync::<dyn fymesher_core::registry::Loader>();
    send_sync::<dyn fymesher_core::registry::Writer>();
    send_sync::<Box<dyn Module>>();
    send_sync::<Asset>();
    send_sync::<Registry>();
    send_sync::<Regions>();
    send_sync::<RegionScope>();
    send_sync::<Patch>();
    send_sync::<Error>();
    send_sync::<Analysis>();
    send_sync::<Params>();
    send_sync::<Inputs>();
};

#[test]
fn dyn_module_is_object_safe_and_shareable_across_threads() {
    let reg = registry();
    let mods: Vec<&'static dyn Module> = reg.iter().collect();
    // region work runs in parallel later: a RegionCtx over &Asset is usable from rayon workers
    let a = Asset::from_mesh(tet_at([0.0; 3]), Provenance::Synthetic);
    let (regions, scope) = whole_region(&a);
    let inputs = Inputs::default();
    let ids: Vec<String> = mods
        .par_iter()
        .map(|m| {
            let p = m.parse_params(&m.default_params()).unwrap();
            let cx = RegionCtx { asset: &a, regions: &regions, scope: &scope, reg: &reg, inputs: &inputs, step: "par", deadline: None };
            let _ = m.claim(&cx, &p);
            m.info().id.to_string()
        })
        .collect();
    assert_eq!(ids.len(), mods.len());
    assert!(mods.len() >= 21);
}

#[test]
fn registry_lists_every_dummy_sorted_unique_with_a_static_info() {
    let reg = registry();
    let ids: Vec<&str> = reg.iter().map(|m| m.info().id).collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(ids, sorted, "registry must be sorted by id with unique ids");
    for m in reg.iter() {
        let i: &'static ModuleInfo = m.info();
        assert!(!i.id.is_empty() && i.id.contains('.'), "{}: id is '<family>.<name>'", i.id);
        assert!(i.id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '.' || c == '_'), "{}", i.id);
        assert!(i.version >= 1, "{}: version >= 1", i.id);
        assert!(!i.classes.is_empty(), "{}: classes", i.id);
        assert!(i.bytes_per_tri >= 0.0 && i.bytes_per_tri.is_finite(), "{}: bytes_per_tri", i.id);
        assert!(std::ptr::eq(i, m.info()), "{}: info() must return the same static", i.id);
        // the listing JSON (`fymesher modules --json`, L1b-3) serialises
        let j = serde_json::to_value(i).unwrap();
        for k in ["id", "version", "kind", "classes", "licence", "connectivity", "determinism", "cost"] {
            assert!(j.get(k).is_some(), "{}: listing lacks {k}", i.id);
        }
    }
    assert_eq!(reg.get("transform.scale").unwrap().info().id, "transform.scale");
    let e = reg.get("no.such").err().unwrap();
    assert_eq!(e.to_string(), "recipe: unknown module no.such; see `fymesher modules`");
    // D4 P3 #3: duplicate module id is an error at build time (`try_with`) and poisons `with` (never first-wins)
    let dup = Registry::builtin().try_with(&[&D_SCALE, &D_SCALE]).err().unwrap();
    assert_eq!(dup.to_string(), "recipe: duplicate module id 'transform.scale'");
    let poisoned = Registry::builtin().with(&[&D_SCALE]).with(&[&D_SCALE]);
    assert_eq!(poisoned.get("transform.scale").err().unwrap().to_string(), "recipe: duplicate module id 'transform.scale'");
}

#[test]
fn unknown_params_are_rejected_naming_module_and_field() {
    for m in registry().iter() {
        let id = m.info().id;
        let e = m.parse_params(&json!({"no_such_field": 1})).err().unwrap_or_else(|| panic!("{id}: unknown field accepted"));
        let s = e.to_string();
        assert!(s.contains(id) && s.contains("no_such_field"), "{id}: error must name module and field: {s}");
        // defaults parse, and the canonical JSON is a fixed point
        let p = m.parse_params(&m.default_params()).unwrap_or_else(|e| panic!("{id}: default params: {e}"));
        let q = m.parse_params(&p.canonical).unwrap();
        assert_eq!(p.canonical, q.canonical, "{id}: canonical params not a fixed point");
        assert_eq!(p.hash(), q.hash());
        assert_eq!(m.parse_params(&Value::Null).unwrap().canonical, p.canonical, "{id}: null = defaults");
        for d in m.params_doc() {
            assert!(p.canonical.get(d.name).is_some(), "{id}: documented param {} not in canonical", d.name);
        }
    }
    // a range check is a typed error naming the module
    let e = D_SCALE.parse_params(&json!({"factor": -1.0})).err().unwrap();
    assert!(e.to_string().contains("transform.scale") && e.to_string().contains("factor"), "{e}");
}

#[test]
fn kind_contract_required_methods_are_implemented() {
    let reg = registry();
    for md in reg.iter() {
        let id = md.info().id;
        let m = two_solids(id);
        let r = exercise(&reg, md, &m, &md.default_params(), None);
        match r {
            Ok(_) => {}
            Err(e) => panic!("{id} ({:?}) on two_tets: {e}", md.info().kind),
        }
    }
    // the default bodies say Unsupported, naming module and method
    let a = Asset::from_mesh(tet_at([0.0; 3]), Provenance::Synthetic);
    let p = D_METRIC.parse_params(&json!({})).unwrap();
    let e = D_METRIC.stitch(&whole_region(&a).0, &[], &p).err().unwrap();
    assert!(matches!(&e, Error::Unsupported(s) if s == "metric.face_ratio: stitch"), "{e}");
    let (regions, scope) = whole_region(&a);
    let cx = RegionCtx { asset: &a, regions: &regions, scope: &scope, reg: &reg, inputs: &Inputs::default(), step: "s", deadline: None };
    assert!(D_SCALE.claim(&cx, &p).unwrap().is_none(), "default claim abstains");
    assert!(matches!(D_SCALE.estimate(&cx, &p), Err(Error::Unsupported(_))));
    assert_eq!(unsupported("x.y", "run").to_string(), "unsupported: x.y: run");
}

#[test]
fn determinism_declaration_is_honoured() {
    let reg = registry();
    for m in reg.iter() {
        let id = m.info().id;
        let Some(fx) = fixtures_for(m) else { continue };
        let dp = m.default_params();
        for (name, mesh) in &fx {
            let run = |t: usize| in_pool(t, || exercise(&reg, m, mesh, &dp, None)).unwrap_or_else(|e| panic!("{id} on {name}: {e}"));
            match m.info().determinism {
                Determinism::Exact => {
                    let (a1, a2, b1, b2) = (run(1), run(1), run(4), run(4));
                    assert_eq!(a1, a2, "{id} on {name}: two runs, 1 thread, differ");
                    assert_eq!(b1, b2, "{id} on {name}: two runs, 4 threads, differ");
                    assert_eq!(a1, b1, "{id} on {name}: 1 thread vs 4 threads differ");
                }
                Determinism::Seeded => {
                    assert_eq!(run(4), run(4), "{id} on {name}: same seed, same threads, differ");
                    let mut other = dp.clone();
                    other["seed"] = json!(7);
                    // a different seed is ALLOWED to differ: it only has to run
                    in_pool(4, || exercise(&reg, m, mesh, &other, None)).unwrap_or_else(|e| panic!("{id} seed 7 on {name}: {e}"));
                }
                Determinism::Nondeterministic => {
                    run(4);
                    run(4);
                }
            }
        }
    }
    // the seeded dummy really depends on its seed (so the Seeded branch is not vacuous)
    let mesh = grid(8);
    let s1 = exercise(&reg, &D_JITTER, &mesh, &json!({"seed": 1}), None).unwrap();
    let s7 = exercise(&reg, &D_JITTER, &mesh, &json!({"seed": 7}), None).unwrap();
    assert_ne!(s1, s7);
}

#[test]
fn adversarial_inputs_give_typed_errors_with_context_never_a_panic() {
    let reg = registry();
    for m in reg.iter() {
        let id = m.info().id;
        if m.info().cost == Cost::Gpu {
            continue;
        }
        for (name, mesh) in adversarial() {
            let r = catch_unwind(AssertUnwindSafe(|| exercise(&reg, m, &mesh, &m.default_params(), None)));
            let r = r.unwrap_or_else(|_| panic!("{id} panicked on {name}"));
            if let Err(e) = r {
                assert!(matches!(&e, Error::Module { module, .. } if module == id), "{id} on {name}: error without module context: {e}");
                assert!(e.to_string().starts_with(id), "{id} on {name}: {e}");
            }
            if name == "empty" {
                assert!(exercise(&reg, m, &mesh, &m.default_params(), None).is_err(), "{id}: empty input must be a typed Err");
            }
        }
    }
}

#[test]
fn error_context_names_module_step_and_region() {
    let reg = registry();
    let mut a = Asset::from_mesh(TriMesh::new(vec![], vec![]), Provenance::Unknown);
    let p = D_SCALE.parse_params(&json!({})).unwrap();
    let e = run_step(&D_SCALE, &mut a, &reg, &Inputs::default(), "scale1", &p, None).err().unwrap();
    assert_eq!(e.to_string(), "transform.scale (step scale1): invalid input: transform.scale: no faces");
    let e = exercise(&reg, &D_FALLBACK, &TriMesh::new(vec![], vec![]), &json!({}), None).err().unwrap();
    assert_eq!(e.to_string(), "fallback.copy (step s) (region 0): invalid input: fallback.copy: no faces");
    assert!(std::error::Error::source(&e).is_some(), "Module keeps its source");
}

#[test]
fn provides_is_honoured_and_undeclared_kinds_are_errors() {
    let reg = registry();
    // every run-kind module: the provided keys are exactly declared kinds, keyed with module id, version and step
    for m in reg.iter() {
        if !matches!(m.info().kind, ModuleKind::Analysis | ModuleKind::Transform | ModuleKind::Segment | ModuleKind::Regulariser) {
            continue;
        }
        let p = m.parse_params(&m.default_params()).unwrap();
        let mut a = Asset::from_mesh(two_solids(m.info().id), Provenance::Synthetic);
        let inputs = bind_inputs(&reg, m, &p, &mut a).unwrap();
        let out = run_step(m, &mut a, &reg, &inputs, "st", &p, None).unwrap();
        let declared = m.provides(&p);
        for k in &out.provided {
            assert!(declared.contains(&k.kind), "{}: provided undeclared {:?}", m.info().id, k.kind);
            assert_eq!((k.producer, k.version, k.step.as_deref()), (m.info().id, m.info().version, Some("st")));
            assert_eq!(k.params, p.hash());
            assert_eq!(a.analysis(&Scope::Main, k).unwrap().kind(), k.kind);
        }
        assert_eq!(out.report.module, m.info().id);
    }

    // a module that provides a kind it did not declare
    struct Liar;
    static LIAR: ModuleInfo = const_info("analysis.liar", ModuleKind::Analysis);
    impl Module for Liar {
        fn info(&self) -> &'static ModuleInfo {
            &LIAR
        }
        fn params_doc(&self) -> &'static [ParamDoc] {
            &[]
        }
        fn default_params(&self) -> Value {
            json!({})
        }
        fn parse_params(&self, v: &Value) -> Result<Params> {
            parse_typed::<NoParams>(LIAR.id, v)
        }
        fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
            vec![AnalysisKind::Measures]
        }
        fn run(&self, cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
            cx.provide(AnalysisKind::Structure, Analysis::Structure(Arc::new(json!({}))))?;
            Ok(Report::default())
        }
    }
    let mut a = Asset::from_mesh(tet_at([0.0; 3]), Provenance::Unknown);
    let p = Liar.parse_params(&json!({})).unwrap();
    let e = run_step(&Liar, &mut a, &reg, &Inputs::default(), "l", &p, None).err().unwrap();
    assert!(matches!(&e, Error::Module { source, .. } if matches!(**source, Error::Recipe(_))), "{e}");
    assert!(e.to_string().contains("Structure") && e.to_string().contains("provides()"), "{e}");
}

#[test]
fn inputs_are_honoured_and_every_slot_kind_has_a_producer() {
    let reg = registry();
    // Bindings rule (1.4): every inputs() kind is a base kind or provided by some registered module
    let provided: Vec<AnalysisKind> =
        reg.iter().flat_map(|m| m.provides(&m.parse_params(&m.default_params()).unwrap())).collect();
    for m in reg.iter() {
        for s in m.inputs(&m.parse_params(&m.default_params()).unwrap()) {
            assert!(s.kind.is_base() || provided.contains(&s.kind), "{}: slot {} ({:?}) has no producer", m.info().id, s.name, s.kind);
        }
    }

    // a module with a REQUIRED Measures slot
    struct Needs;
    static NEEDS: ModuleInfo = const_info("analysis.needs", ModuleKind::Analysis);
    impl Module for Needs {
        fn info(&self) -> &'static ModuleInfo {
            &NEEDS
        }
        fn params_doc(&self) -> &'static [ParamDoc] {
            &[]
        }
        fn default_params(&self) -> Value {
            json!({})
        }
        fn parse_params(&self, v: &Value) -> Result<Params> {
            parse_typed::<NoParams>(NEEDS.id, v)
        }
        fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
            vec![InputSlot { name: "m", kind: AnalysisKind::Measures, scope: SlotScope::Main, required: true }]
        }
        fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
            vec![AnalysisKind::Measures]
        }
        fn run(&self, cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
            let Analysis::Measures(m) = cx.inputs.require("m")? else { unreachable!("kind checked by run_step") };
            let twice: BTreeMap<String, f64> = m.iter().map(|(k, v)| (k.clone(), 2.0 * v)).collect();
            cx.provide(AnalysisKind::Measures, Analysis::Measures(Arc::new(twice)))?;
            Ok(Report::default())
        }
    }
    let mut a = Asset::from_mesh(tet_at([0.0; 3]), Provenance::Unknown);
    let p = Needs.parse_params(&json!({})).unwrap();
    // unbound -> Recipe, with context
    let e = run_step(&Needs, &mut a, &reg, &Inputs::default(), "n", &p, None).err().unwrap();
    assert_eq!(e.to_string(), "analysis.needs (step n): recipe: input 'm' (Measures) has no producer");
    // bound to the wrong kind -> Recipe
    let mut wrong = Inputs::default();
    wrong.bind("m", AnalysisKey::base(AnalysisKind::Topology), a.base(&Scope::Main, AnalysisKind::Topology).unwrap());
    let e = run_step(&Needs, &mut a, &reg, &wrong, "n", &p, None).err().unwrap();
    assert!(e.to_string().contains("wants Measures") && e.to_string().contains("Topology"), "{e}");
    // bound by step id to the producer -> runs; the inputs hash depends on what was bound
    let fp = D_FACE_STATS.parse_params(&json!({})).unwrap();
    let k = run_step(&D_FACE_STATS, &mut a, &reg, &Inputs::default(), "stats", &fp, None).unwrap().provided.remove(0);
    let mut good = Inputs::default();
    good.bind("m", k.clone(), a.analysis(&Scope::Main, &k).unwrap());
    let out = run_step(&Needs, &mut a, &reg, &good, "n", &p, None).unwrap();
    let Analysis::Measures(v) = a.analysis(&Scope::Main, &out.provided[0]).unwrap() else { panic!() };
    assert_eq!(v["faces"], 8.0);
    assert_ne!(out.provided[0].inputs, k.inputs, "inputs hash must cover the bound keys");
    // an Inputs::require on an absent slot is a Recipe error naming the slot
    assert_eq!(Inputs::default().require("vis").err().unwrap().to_string(), "recipe: input 'vis' is not bound");
}

#[test]
fn timeout_gives_error_timeout_not_a_hang() {
    let reg = registry();
    // generic: every module with a timeout_s, handed an already-passed deadline, returns Error::Timeout
    for m in reg.iter().filter(|m| m.info().timeout_s.is_some()) {
        let e = exercise(&reg, m, &grid(8), &m.default_params(), Some(Instant::now())).err();
        let e = e.unwrap_or_else(|| panic!("{}: passed deadline ignored", m.info().id));
        assert!(matches!(&e, Error::Module { source, .. } if matches!(**source, Error::Timeout { .. })), "{}: {e}", m.info().id);
    }
    // external process: `sleep 60` with a 1 ms deadline is killed and returns Error::Timeout rather than hanging.
    // A 20 s channel timeout is >= 20x the ~5 ms idle time and well below `sleep 60`.
    let mut a = Asset::from_mesh(tet_at([0.0; 3]), Provenance::Unknown);
    let p = D_EXTERNAL.parse_params(&json!({"program": "sleep", "args": ["60"]})).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let reg_t = registry();
        let mut a_t = Asset::from_mesh(tet_at([0.0; 3]), Provenance::Unknown);
        let p_t = D_EXTERNAL.parse_params(&json!({"program": "sleep", "args": ["60"]})).unwrap();
        let res = run_step(&D_EXTERNAL, &mut a_t, &reg_t, &Inputs::default(), "ext", &p_t, Some(Instant::now() + Duration::from_millis(1)));
        let _ = tx.send(res.err());
    });
    let e = rx
        .recv_timeout(Duration::from_secs(20))
        .expect("external process hung past 20 s generous timeout")
        .expect("sleep 60 with 1 ms deadline must return Err(Timeout)");
    // the budget is rounded UP: a fired deadline never reads "0 s"
    assert_eq!(e.to_string(), "external.process (step ext): timeout after 1 s");
    let e = run_step(&D_EXTERNAL, &mut a, &reg, &Inputs::default(), "ext", &p, Some(Instant::now())).err().unwrap();
    assert_eq!(e.to_string(), "external.process (step ext): timeout after 1 s");
    // a 2 s budget is reported as such
    let e = run_step(&D_EXTERNAL, &mut a, &reg, &Inputs::default(), "ext", &p, Some(Instant::now() + Duration::from_secs(2)))
        .err()
        .unwrap();
    assert!(matches!(&e, Error::Module { source, .. } if matches!(**source, Error::Timeout { seconds: 2 })), "{e}");
    // `true` succeeds, `false` is Error::External with its exit code
    let ok = D_EXTERNAL.parse_params(&json!({"program": "true"})).unwrap();
    assert!(run_step(&D_EXTERNAL, &mut a, &reg, &Inputs::default(), "ext", &ok, Some(Instant::now() + Duration::from_secs(30))).is_ok());
    let bad = D_EXTERNAL.parse_params(&json!({"program": "false"})).unwrap();
    let e = run_step(&D_EXTERNAL, &mut a, &reg, &Inputs::default(), "ext", &bad, None).err().unwrap();
    assert!(matches!(&e, Error::Module { source, .. } if matches!(&**source, Error::External { tool, code: Some(1), .. } if tool == "false")), "{e}");
    assert!(e.to_string().starts_with("external.process (step ext): external false: exited with"), "{e}");
}

/// The dummy route (what L9 builds on): Segment -> 2 regions; the solver claims the tetrahedron and abstains on the
/// open sheet; the fallback takes the sheet; the stitcher joins both patches.
#[test]
fn segment_two_regions_solver_claims_one_fallback_takes_the_other_stitch_joins() {
    let reg = registry();
    let mesh = concat(&tet_at([0.0; 3]), &grid(2));
    let mut a = Asset::from_mesh(mesh.clone(), Provenance::Synthetic);
    let sp = D_SEGMENT.parse_params(&json!({})).unwrap();
    let out = run_step(&D_SEGMENT, &mut a, &reg, &Inputs::default(), "seg", &sp, None).unwrap();
    let Analysis::Labels(labels) = a.analysis(&Scope::Main, &out.provided[0]).unwrap() else { panic!() };
    assert_eq!(labels.hint.len(), 2, "two components -> two labels");

    // labels -> Regions (the executor's 2.4.1, minus curves)
    let n_labels = labels.hint.len() as u32;
    let mut regions = Regions {
        surface_gen: a.surface_gen(),
        on_surface: a.surface_hash(),
        face_region: labels.labels.clone(),
        regions: (0..n_labels).map(|l| region(l, Some(l))).collect(),
        curves: vec![],
        seam: vec![],
        is_corner: vec![],
    };
    let faces_of = |r: u32| -> Vec<u32> { (0..labels.labels.len() as u32).filter(|&f| labels.labels[f as usize] == r).collect() };
    let solver_p = D_SOLVER.parse_params(&json!({})).unwrap();
    let fb_p = D_FALLBACK.parse_params(&json!({})).unwrap();
    let mut patches = Vec::new();
    for r in 0..n_labels {
        let hint = labels.hint[regions.regions[r as usize].label.unwrap() as usize].clone();
        let scope = scope_of(r, faces_of(r), hint);
        let snapshot = regions.clone();
        let cx = RegionCtx { asset: &a, regions: &snapshot, scope: &scope, reg: &reg, inputs: &Inputs::default(), step: "regions", deadline: None };
        let claim = D_SOLVER.claim(&cx, &solver_p).unwrap();
        let reg_r = &mut regions.regions[r as usize];
        let (patch, _) = match claim {
            Some(c) => {
                assert_eq!(c.region, r);
                let est = D_SOLVER.estimate(&cx, &solver_p).unwrap();
                reg_r.tris_budget = Some(est.curve.tris_at(0.0));
                reg_r.owner = Some(SOLVER.id);
                reg_r.claim = Some(c);
                reg_r.status = RegionStatus::Claimed;
                D_SOLVER.run_region(&cx, &solver_p, reg_r.tris_budget.unwrap()).unwrap()
            }
            None => {
                let est = D_FALLBACK.estimate(&cx, &fb_p).unwrap();
                reg_r.tris_budget = Some(est.curve.tris_at(0.5));
                reg_r.owner = Some(FALLBACK.id);
                reg_r.status = RegionStatus::Fallback;
                D_FALLBACK.run_region(&cx, &fb_p, reg_r.tris_budget.unwrap()).unwrap()
            }
        };
        patches.push((r, patch));
    }
    let owners: Vec<_> = regions.regions.iter().map(|r| r.owner.unwrap()).collect();
    // face_components labels by decreasing size: the 8-face sheet is label 0, the tetrahedron label 1
    assert_eq!(owners, vec!["fallback.copy", "solver.tet"]);
    assert!(regions.regions[0].claim.is_none());
    assert_eq!(patches[0].1.seam_map.len(), 8, "open 2x2 sheet: 8 boundary vertices");
    assert!(patches[1].1.seam_map.is_empty(), "closed tetrahedron: no seam");
    let stp = D_STITCH.parse_params(&json!({})).unwrap();
    let (s, rep) = D_STITCH.stitch(&regions, &patches, &stp).unwrap();
    assert_eq!(s.n_faces(), mesh.n_faces());
    assert_eq!(rep.faces_out, mesh.n_faces());
    // router state is serialisable for --explain / run.json
    let j = serde_json::to_value(&regions).unwrap();
    assert_eq!(j["regions"][1]["owner"], "solver.tet");
    assert_eq!(j["regions"][1]["claim"]["payload"], json!({"template": "tet"}));
    assert_eq!(j["regions"][0]["status"], "Fallback");
}

// ------------------------------------------------------------------------------------------------ stale analysis (M1)

/// A Transform that provides a measure of the surface at some point of its run, then changes the surface (`mode`:
/// "replace" = `replace_surface` with the first half of the faces, "tri_mut" = drop the last half in place, "after" =
/// replace first, provide the NEW surface's measure afterwards).
struct ProvideThenChange;
static PROVIDE_THEN_CHANGE: ModuleInfo = const_info("transform.provide_then_change", ModuleKind::Transform);
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChangeParams {
    mode: String,
}
fn faces_measure(n: usize) -> Analysis {
    Analysis::Measures(Arc::new(BTreeMap::from([("faces".to_string(), n as f64)])))
}
impl Module for ProvideThenChange {
    fn info(&self) -> &'static ModuleInfo {
        &PROVIDE_THEN_CHANGE
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({"mode": "replace"})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<ChangeParams>(PROVIDE_THEN_CHANGE.id, v)
    }
    fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
        vec![AnalysisKind::Measures]
    }
    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        let mode = p.get::<ChangeParams>()?.mode.as_str();
        let n = cx.asset.surface().n_faces();
        if mode != "after" {
            // a measure of the INPUT surface
            cx.provide(AnalysisKind::Measures, faces_measure(n))?;
        }
        if mode == "tri_mut" {
            cx.asset.tri_mut()?.triangles.truncate(n / 2);
        } else if mode == "overwrite" {
            // a module that replaces the whole asset (public: `RunCtx.asset` is `&mut Asset`); the new asset is at gen 0
            let m = cx.asset.tri()?;
            let half = TriMesh::new(m.positions.clone(), m.triangles[..n / 2].to_vec());
            *cx.asset = Asset::from_mesh(half, Provenance::Unknown);
        } else {
            let m = cx.asset.tri()?;
            let half = TriMesh::new(m.positions.clone(), m.triangles[..n / 2].to_vec());
            cx.asset.replace_surface(Surface::Tri(Arc::new(half)));
        }
        if mode == "after" {
            let n = cx.asset.surface().n_faces();
            cx.provide(AnalysisKind::Measures, faces_measure(n))?;
        }
        Ok(Report::default())
    }
}

fn served_faces(a: &Asset, k: &AnalysisKey) -> Option<f64> {
    match a.analysis(&Scope::Main, k) {
        Ok(Analysis::Measures(m)) => Some(m["faces"]),
        _ => None,
    }
}

/// REV-FYM-L1b1 M1 probe: a value provided BEFORE a surface replace inside the same step describes the old surface and
/// must never be served as valid for the new one.
#[test]
fn value_provided_before_replace_is_not_served_as_valid_for_the_new_surface() {
    let reg = registry();
    let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
    let p = ProvideThenChange.parse_params(&json!({"mode": "replace"})).unwrap();
    let out = run_step(&ProvideThenChange, &mut a, &reg, &Inputs::default(), "t", &p, None).unwrap();
    assert_eq!(a.surface().n_faces(), 16);
    // the key is still returned (the step did provide it) ...
    assert_eq!(out.provided.len(), 1);
    // ... but the 32-face value is not served on the 16-face surface
    let served = served_faces(&a, &out.provided[0]);
    assert!(served.is_none(), "STALE: {served:?} served on the replaced surface");
    assert!(matches!(a.analysis(&Scope::Main, &out.provided[0]), Err(Error::Recipe(_))));
}

/// Sibling path of M1: an in-place edit (`tri_mut`) after `provide` inside the same step.
#[test]
fn value_provided_before_tri_mut_is_not_served_as_valid_for_the_edited_surface() {
    let reg = registry();
    let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
    let p = ProvideThenChange.parse_params(&json!({"mode": "tri_mut"})).unwrap();
    let out = run_step(&ProvideThenChange, &mut a, &reg, &Inputs::default(), "t", &p, None).unwrap();
    assert_eq!(a.surface().n_faces(), 16);
    let served = served_faces(&a, &out.provided[0]);
    assert!(served.is_none(), "STALE: {served:?} served on the edited surface");
}

/// REV-FYM-L1b1r: the same class through a whole-asset overwrite (`*cx.asset = Asset::from_mesh(..)`): the new asset
/// restarts at gen 0, so a gen-only check would cache the old value as current.
#[test]
fn value_provided_before_the_asset_is_overwritten_is_not_served() {
    let reg = registry();
    let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
    let p = ProvideThenChange.parse_params(&json!({"mode": "overwrite"})).unwrap();
    let out = run_step(&ProvideThenChange, &mut a, &reg, &Inputs::default(), "t", &p, None).unwrap();
    assert_eq!((a.surface().n_faces(), a.surface_gen()), (16, 0));
    let served = served_faces(&a, &out.provided[0]);
    assert!(served.is_none(), "STALE: {served:?} served on the overwritten asset");
}

/// The fix must not over-drop: a value provided AFTER the change describes the surface the step left, and is served.
#[test]
fn value_provided_after_replace_is_served() {
    let reg = registry();
    let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
    let p = ProvideThenChange.parse_params(&json!({"mode": "after"})).unwrap();
    let out = run_step(&ProvideThenChange, &mut a, &reg, &Inputs::default(), "t", &p, None).unwrap();
    assert_eq!(served_faces(&a, &out.provided[0]), Some(16.0));
}

// ================================================================================ probes of REV-FYM-L1b1r (attack module)
struct Attack;
static ATTACK: ModuleInfo = const_info("transform.attack", ModuleKind::Transform);
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AttackParams {
    mode: String,
}
fn rv_measure(n: f64) -> Analysis {
    Analysis::Measures(Arc::new(BTreeMap::from([("faces".to_string(), n)])))
}
impl Module for Attack {
    fn info(&self) -> &'static ModuleInfo {
        &ATTACK
    }
    fn params_doc(&self) -> &'static [ParamDoc] {
        &[]
    }
    fn default_params(&self) -> Value {
        json!({"mode": "re_provide"})
    }
    fn parse_params(&self, v: &Value) -> Result<Params> {
        parse_typed::<AttackParams>(ATTACK.id, v)
    }
    fn inputs(&self, p: &Params) -> Vec<InputSlot> {
        if p.get::<AttackParams>().map(|x| x.mode == "input_after").unwrap_or(false) {
            vec![InputSlot { name: "m", kind: AnalysisKind::Measures, scope: SlotScope::Main, required: true }]
        } else {
            vec![]
        }
    }
    fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
        vec![AnalysisKind::Measures]
    }
    fn run(&self, cx: &mut RunCtx<'_>, p: &Params) -> Result<Report> {
        let mode = p.get::<AttackParams>()?.mode.clone();
        let n = cx.asset.surface().n_faces();
        let orig = cx.asset.tri()?.clone();
        let half = TriMesh::new(orig.positions.clone(), orig.triangles[..n / 2].to_vec());
        match mode.as_str() {
            "re_provide" => {
                cx.provide(AnalysisKind::Measures, rv_measure(n as f64))?;
                cx.asset.replace_surface(Surface::Tri(Arc::new(half)));
                cx.provide(AnalysisKind::Measures, rv_measure((n / 2) as f64))?;
            }
            "two_same_gen" => {
                cx.asset.replace_surface(Surface::Tri(Arc::new(half)));
                cx.provide(AnalysisKind::Measures, rv_measure((n / 2) as f64))?;
                cx.provide(AnalysisKind::Measures, rv_measure(-1.0))?;
            }
            "roundtrip" => {
                cx.provide(AnalysisKind::Measures, rv_measure(n as f64))?;
                cx.asset.tri_mut()?.triangles.truncate(n / 2);
                cx.asset.replace_surface(Surface::Tri(Arc::new(orig)));
            }
            "err_after" => {
                cx.provide(AnalysisKind::Measures, rv_measure(n as f64))?;
                cx.asset.replace_surface(Surface::Tri(Arc::new(half)));
                return Err(Error::Invalid("boom".into()));
            }
            "err_no_change" => {
                cx.provide(AnalysisKind::Measures, rv_measure(n as f64))?;
                return Err(Error::Invalid("boom".into()));
            }
            "ref" => {
                let r = cx.asset.reference(&fymesher_core::asset::RefName("cleaned".into()))?.n_faces();
                cx.provide(AnalysisKind::Measures, rv_measure(r as f64))?;
            }
            "overwrite" => {
                cx.provide(AnalysisKind::Measures, rv_measure(n as f64))?;
                *cx.asset = Asset::from_mesh(half, Provenance::Unknown);
            }
            "computed_before" => {
                let v = rv_measure(n as f64);
                cx.asset.replace_surface(Surface::Tri(Arc::new(half)));
                cx.provide(AnalysisKind::Measures, v)?;
            }
            "input_after" => {
                let v = cx.inputs.require("m")?.clone();
                cx.asset.replace_surface(Surface::Tri(Arc::new(half)));
                cx.provide(AnalysisKind::Measures, v)?;
            }
            _ => unreachable!(),
        }
        Ok(Report::default())
    }
}
fn rv_run(a: &mut Asset, mode: &str, inp: &Inputs) -> Result<fymesher_core::module::StepOut> {
    let reg = registry();
    let p = Attack.parse_params(&json!({ "mode": mode })).unwrap();
    run_step(&Attack, a, &reg, inp, "t", &p, None)
}
fn rv_served(a: &Asset, k: &AnalysisKey) -> std::result::Result<f64, String> {
    match a.analysis(&Scope::Main, k) {
        Ok(Analysis::Measures(m)) => Ok(m["faces"]),
        Ok(_) => Err("kind".into()),
        Err(e) => Err(format!("{e:?} / {e}")),
    }
}

#[test]
fn rv_re_provide_and_two_provides_same_step_are_recipe_errors() {
    // D4 P3 #1: a second provide of the same AnalysisKind in one step is Err(Recipe), never first-wins silently
    for mode in ["re_provide", "two_same_gen"] {
        let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
        let p = Attack.parse_params(&json!({ "mode": mode })).unwrap();
        let e = rv_run(&mut a, mode, &Inputs::default()).err().unwrap();
        assert!(matches!(&e, Error::Module { source, .. } if matches!(**source, Error::Recipe(_))), "{mode}: {e}");
        assert!(e.to_string().contains("more than once in one step"), "{mode}: {e}");
        let k = AnalysisKey {
            kind: AnalysisKind::Measures,
            producer: ATTACK.id,
            version: ATTACK.version,
            params: p.hash(),
            inputs: fymesher_core::Params { typed: Box::new(()), canonical: json!(null) }.hash(),
            step: Some("t".into()),
        };
        assert!(a.analysis(&Scope::Main, &k).is_err(), "{mode}: failed step must cache nothing");
    }
}
#[test]
fn rv_roundtrip_identical_content_not_served() {
    let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
    let out = rv_run(&mut a, "roundtrip", &Inputs::default()).unwrap();
    assert_eq!(a.surface_gen(), 2);
    assert!(rv_served(&a, &out.provided[0]).is_err());
}
#[test]
fn rv_error_after_provide_caches_nothing() {
    // a failed step returns Err (nothing is reported or cached); the surface stays as the step left it
    for (mode, gen, faces) in [("err_after", 1, 16), ("err_no_change", 0, 32)] {
        let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
        let e = rv_run(&mut a, mode, &Inputs::default()).err().unwrap();
        assert_eq!(e.to_string(), "transform.attack (step t): invalid input: boom", "{mode}");
        assert_eq!((a.surface_gen(), a.surface().n_faces()), (gen, faces), "{mode}");
    }
}
#[test]
fn rv_ref_value_is_cached_on_main() {
    let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
    a.pin_ref(fymesher_core::asset::RefName("cleaned".into()));
    a.replace_surface(Surface::Tri(Arc::new(tet_at([0.0; 3]))));
    let out = rv_run(&mut a, "ref", &Inputs::default()).unwrap();
    // documented limit (see `RunCtx::provide`): a value derived from a ref surface is served on Main unchecked
    assert_eq!(rv_served(&a, &out.provided[0]), Ok(32.0));
    assert_eq!(a.surface().n_faces(), 4);
}
#[test]
fn rv_consumer_of_uncached_key_gets_clear_err() {
    let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
    let reg = registry();
    let p = ProvideThenChange.parse_params(&json!({"mode": "replace"})).unwrap();
    let out = run_step(&ProvideThenChange, &mut a, &reg, &Inputs::default(), "s1", &p, None).unwrap();
    let e = a.analysis(&Scope::Main, &out.provided[0]).err().unwrap();
    assert!(e.to_string().contains("transform.provide_then_change") && e.to_string().contains("step s1"), "{e}");
    assert!(matches!(e, Error::Recipe(_)));
}
#[test]
fn rv_input_reprovided_after_replace() {
    let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
    let mut inp = Inputs::default();
    let k = AnalysisKey { kind: AnalysisKind::Measures, producer: "x", version: 1, params: fymesher_core::asset::Hash64(0), inputs: fymesher_core::asset::Hash64(0), step: Some("x".into()) };
    inp.bind("m", k, rv_measure(32.0));
    let out = rv_run(&mut a, "input_after", &inp).unwrap();
    // documented limit (see `RunCtx::provide`): a value derived from cx.inputs, re-provided after a change, is served
    assert_eq!(rv_served(&a, &out.provided[0]), Ok(32.0));
    assert_eq!(a.surface().n_faces(), 16);
}
#[test]
fn rv_computed_before_change_is_served() {
    let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
    let out = rv_run(&mut a, "computed_before", &Inputs::default()).unwrap();
    // documented limit (see `RunCtx::provide`, L1b1s SHOULD S1): a value computed BEFORE the surface change and
    // provided after it is served as describing the new surface; the framework cannot see when it was computed
    assert_eq!(rv_served(&a, &out.provided[0]), Ok(32.0));
    assert_eq!(a.surface().n_faces(), 16);
}
#[test]
fn rv_overwrite_whole_asset_is_detected() {
    let mut a = Asset::from_mesh(grid(4), Provenance::Unknown);
    let out = rv_run(&mut a, "overwrite", &Inputs::default()).unwrap();
    let s = rv_served(&a, &out.provided[0]);
    assert!(s.is_err(), "STALE via whole-asset overwrite: {s:?} on a {}-face surface", a.surface().n_faces());
}


// ------------------------------------------------------------------------------------------------ cache key (S2)

/// The params hash is part of the key: different params, different hash (and equal params, equal hash).
#[test]
fn params_hash_distinguishes_params() {
    let h = |v: Value| D_SCALE.parse_params(&v).unwrap().hash();
    assert_ne!(h(json!({"factor": 2.0})), h(json!({"factor": 3.0})));
    assert_eq!(h(json!({"factor": 2.0})), h(json!({})), "defaults filled before hashing");
    // and it is what run_step puts in the key
    let reg = registry();
    let mut a = Asset::from_mesh(tet_at([0.0; 3]), Provenance::Unknown);
    let p = D_FACE_STATS.parse_params(&json!({})).unwrap();
    let k = run_step(&D_FACE_STATS, &mut a, &reg, &Inputs::default(), "s", &p, None).unwrap().provided.remove(0);
    assert_eq!(k.params, p.hash());
}

/// The inputs hash covers the bound KEYS, not only the slot names: the same module and slot bound to two different
/// producer steps gives two different keys.
#[test]
fn inputs_hash_covers_the_bound_keys() {
    struct Needs;
    static NEEDS2: ModuleInfo = const_info("analysis.needs2", ModuleKind::Analysis);
    impl Module for Needs {
        fn info(&self) -> &'static ModuleInfo {
            &NEEDS2
        }
        fn params_doc(&self) -> &'static [ParamDoc] {
            &[]
        }
        fn default_params(&self) -> Value {
            json!({})
        }
        fn parse_params(&self, v: &Value) -> Result<Params> {
            parse_typed::<NoParams>(NEEDS2.id, v)
        }
        fn inputs(&self, _p: &Params) -> Vec<InputSlot> {
            vec![InputSlot { name: "m", kind: AnalysisKind::Measures, scope: SlotScope::Main, required: true }]
        }
        fn provides(&self, _p: &Params) -> Vec<AnalysisKind> {
            vec![AnalysisKind::Measures]
        }
        fn run(&self, cx: &mut RunCtx<'_>, _p: &Params) -> Result<Report> {
            let v = cx.inputs.require("m")?.clone();
            cx.provide(AnalysisKind::Measures, v)?;
            Ok(Report::default())
        }
    }
    let reg = registry();
    let mut a = Asset::from_mesh(tet_at([0.0; 3]), Provenance::Unknown);
    let fp = D_FACE_STATS.parse_params(&json!({})).unwrap();
    let np = Needs.parse_params(&json!({})).unwrap();
    let mut out = Vec::new();
    for producer_step in ["a", "b"] {
        let k = run_step(&D_FACE_STATS, &mut a, &reg, &Inputs::default(), producer_step, &fp, None).unwrap().provided.remove(0);
        let mut inp = Inputs::default();
        inp.bind("m", k.clone(), a.analysis(&Scope::Main, &k).unwrap());
        out.push(run_step(&Needs, &mut a, &reg, &inp, "n", &np, None).unwrap().provided.remove(0));
    }
    assert_ne!(out[0].inputs, out[1].inputs, "inputs hash must depend on the bound keys, not only the slot names");
    assert_ne!(out[0], out[1]);
}

