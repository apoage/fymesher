//! M3: quads. S5 position field + integer offsets, S6 extraction, S7 cleanup + refit, S8 LODs (docs/DESIGN.md §1).
//!
//! Route A (this module's default backend, `RouteA`): an Instant-Meshes-style position field (`posfield`), integer edge
//! offsets repaired by a QuadriFlow-style min-cost flow (`offsets`), lattice extraction by link-checked collapse
//! (`extract`). The extraction sits behind `QuadBackend` so a route-B backend (a QuadWild-style patch layout + Bi-MDF
//! quantisation, if the owner picks GPL in FYM-Q1) can plug in without touching the rest of the chain.

pub mod caps;
pub mod cleanup;
pub mod extract;
pub mod flip;
pub mod flow;
pub mod flow_extract;
pub mod guided;
pub mod lod;
pub mod maxflow;
pub mod offsets;
pub mod poles;
pub mod poly;
pub mod pos_solve;
pub mod posfield;
pub mod refit;
pub mod sizing;

use crate::bvh::Bvh;
use crate::features::FeatureSet;
use crate::math::*;
use crate::mesh::TriMesh;
use poly::{PolyCheck, PolyMesh};
use posfield::Snap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum QuadMode {
    /// All quads; when triangles remain after the strip pairing the LOD is flagged (`tri_fallback`).
    Quad,
    /// Quads plus the triangles the extraction cannot pair.
    QuadDominant,
}

impl std::str::FromStr for QuadMode {
    type Err = crate::Error;
    fn from_str(s: &str) -> crate::Result<Self> {
        match s {
            "quad" => Ok(QuadMode::Quad),
            "quad-dominant" => Ok(QuadMode::QuadDominant),
            o => Err(crate::Error::Invalid(format!("quad mode {o}: quad | quad-dominant"))),
        }
    }
}

/// Downstream integer-offset solver and extraction route for `RouteA`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum IntegerSolver {
    /// Default M3 greedy Dijkstra offset repair + link-checked collapse extraction (byte-identical legacy path).
    #[default]
    Greedy,
    /// QuadriFlow-style balanced multi-res max-flow, edge-diff subdivision, discrete flip elimination, Eq. 9 sparse
    /// Cholesky position solve, and pure-quad extraction/cleanup (Huang et al., SGP 2018).
    Flow,
}

/// Reject the removed JSON key `flow.fix_valence` with an error naming its replacement `flow.valence_cleanup`.
pub fn check_renamed_flow_keys(prefix: &str, given: &serde_json::Value) -> crate::Result<()> {
    if given
        .as_object()
        .and_then(|o| o.get("flow"))
        .and_then(|f| f.as_object())
        .is_some_and(|m| m.contains_key("fix_valence"))
    {
        return Err(crate::Error::Invalid(format!(
            "{prefix}: unknown field `flow.fix_valence` (renamed to `flow.valence_cleanup`)"
        )));
    }
    Ok(())
}

/// Reject a key of a legacy `quad --params` document that no [`QuadParams`] field has (the router path rejects them
/// the same way): a typo such as `flow.max_hole_edgs` must not be swallowed. Error text: `<who>: unknown field `<path>``.
/// FYM-I13 / FYM-Q8v: `close.noise_quad_edges` / `close.noise_min_cell_ratio` (FYM-Q4) and `close.skin_max_area_ratio`
/// (FYM-Q8) are skipped from the serialisation at their defaults, so a schema built from the serialised default lacks
/// them: add them, or the opt-in / override key is refused.
pub fn add_close_schema_keys(o: &mut serde_json::Map<String, serde_json::Value>) {
    if let Some(c) = o.get_mut("close").and_then(|c| c.as_object_mut()) {
        c.entry("noise_quad_edges").or_insert(serde_json::json!(0.0));
        c.entry("noise_min_cell_ratio").or_insert(serde_json::json!(2.0));
        c.entry("skin_max_area_ratio").or_insert(serde_json::json!(crate::close::SKIN_MAX_AREA_RATIO));
    }
}

pub fn reject_unknown_params(who: &str, given: &serde_json::Value) -> crate::Result<()> {
    check_renamed_flow_keys(who, given)?;
    let mut schema = serde_json::to_value(QuadParams::default()).unwrap_or_else(|_| serde_json::json!({}));
    if let Some(o) = schema.as_object_mut() {
        // skipped from the serialisation while at their defaults, but valid keys
        o.entry("integer_solver").or_insert_with(|| serde_json::to_value(IntegerSolver::default()).unwrap_or_default());
        o.entry("flow").or_insert_with(|| serde_json::to_value(flow::FlowParams::default()).unwrap_or_default());
        add_close_schema_keys(o);
        if let Some(e) = o.get_mut("extract").and_then(|e| e.as_object_mut()) {
            e.entry("oriented_if_inverted").or_insert(serde_json::Value::Bool(true));
            e.entry("oriented_closed").or_insert(serde_json::Value::Bool(false));
        }
        o.entry("timing").or_insert(serde_json::Value::Bool(false));
        o.entry("pole_ops").or_insert(serde_json::Value::Bool(false));
        o.entry("ladder_closest").or_insert(serde_json::Value::Bool(false));
        if let Some(g) = o.get_mut("guide").and_then(|g| g.as_object_mut()) {
            g.entry("align_integer").or_insert(serde_json::Value::Bool(false));
        }
    }
    let mut filtered = given.clone();
    if let Some(obj) = filtered.as_object_mut() {
        if let Some(serde_json::Value::Array(wgs)) = obj.get("walk_guards") {
            let wg_schema = serde_json::to_value(cleanup::WalkGuard::default()).unwrap_or_else(|_| serde_json::json!({}));
            for item in wgs {
                crate::bounds::reject_unknown_fields("quad", item, &wg_schema).map_err(|e| relabel_unknown(who, e))?;
            }
        }
    }
    crate::bounds::reject_unknown_fields("quad", &filtered, &schema).map_err(|e| relabel_unknown(who, e))
}

fn relabel_unknown(who: &str, e: crate::Error) -> crate::Error {
    match e {
        crate::Error::Invalid(m) => crate::Error::Invalid(m.replacen("quad: params:", &format!("{who}:"), 1)),
        other => other,
    }
}

fn is_zero_usize(n: &usize) -> bool {
    *n == 0
}

/// Validate every bound on [`flow::FlowParams`] (rejects out-of-range or non-finite values without clamping).
pub fn validate_flow_params(prefix: &str, fp: &flow::FlowParams) -> crate::Result<()> {
    let bad = |f: &str, msg: &str| Err(crate::Error::Invalid(format!("{prefix}: flow.{f} {msg}")));
    // FYM-T38 (audit D6 P3-5): the count knobs use the bound table's builder (`bounds::check_params_value`), so the
    // legacy `--params` path and the recipe / `--set` path say the same words: `... flow.max_cap_steps 65 is above the
    // maximum 64 (<why>)` / `... is below the minimum 1 (<why>)`.
    crate::bounds::check_params_value(
        prefix,
        &serde_json::json!({"flow": {
            "max_cap_steps": fp.max_cap_steps,
            "max_subdiv_steps": fp.max_subdiv_steps,
            "flip_fix_iters": fp.flip_fix_iters,
            "max_hole_edges": fp.max_hole_edges,
            "valence_iters": fp.valence_iters,
        }}),
    )?;
    if !(fp.pos_anchor_weight.is_finite() && fp.pos_anchor_weight > 0.0 && fp.pos_anchor_weight <= 1e6) {
        return bad("pos_anchor_weight", "must be finite and in (0, 1e6]");
    }
    if !(fp.target_subdiv_rel.is_finite() && (0.0..=10.0).contains(&fp.target_subdiv_rel)) {
        return bad("target_subdiv_rel", "must be finite and in 0..=10");
    }
    Ok(())
}

/// External cross-field and optional feature set passed from an upstream `field.cross` / `features.*` router step.
#[derive(Clone, Debug)]
pub struct ExternalField {
    pub dirs: Vec<V3>,
    pub features: Option<FeatureSet>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct QuadParams {
    pub mode: QuadMode,
    /// Plain QEM copy of the HIGH before the working copy (faces).
    pub predecimate: usize,
    /// Working copy (S1b) size: max(work_faces_min, work_faces_per_budget x LOD0 budget).
    pub work_faces_min: usize,
    pub work_faces_per_budget: f64,
    pub work: crate::decimate::WorkParams,
    /// "s1b": the M2 working copy (`decimate::working_copy`, crevice fairing; M2's gate copy); "qem": plain
    /// crease-aware QEM (creases at weight 100, no fairing).
    pub work_mode: String,
    /// Features on the working copy: dihedral angle (the M2 gate's `--features dihedral`), then `thin_bands`.
    pub feature_angle: f64,
    pub thin_rounds: usize,
    pub thin_min_edges: usize,
    pub field: crate::field::FieldParams,
    pub pos: posfield::PosParams,
    /// Clamp edge offsets to +-1 before the flow (dislocation bands become stretched rows).
    pub clamp_offsets: bool,
    pub flow_max_pops: usize,
    pub flow_rounds: usize,
    pub extract: extract::ExtractParams,
    /// Feature chains (connected feature-edge sets) whose bounding-box diagonal is under this x the expected quad edge
    /// are dropped before the field and the snaps: a crease smaller than one quad cannot carry an edge loop (the
    /// barrel's bungs at the 508-triangle budget). 0 = keep all.
    pub feature_min_extent_rel: f64,
    /// Two snapped crease chains running parallel closer than this x the quad edge cannot both carry a lattice line:
    /// the shorter chain loses its snaps (`suppress_parallel_snaps`). 0 = off.
    pub parallel_snap_rel: f64,
    /// The extraction aims at LOD0 budget x (1 + overshoot); ring collapse then lands on the budget. (Also sets the
    /// expected quad edge for the feature filters.)
    pub overshoot: f64,
    /// Lattice spacings tried, as factors of the spacing whose cell count equals the LOD0 budget (`quad_remesh`).
    pub scale_ladder: Vec<f64>,
    /// Upper end of the rung window (x LOD0 budget).
    pub ladder_window: f64,
    /// Strip pairing of leftover triangles in quad-dominant mode: longest quad path (0 = off; quad mode: 64).
    pub walk_len_dominant: usize,
    pub relax_iters: usize,
    /// Distance (mesh units) under which two output vertices would merge in a gate weld: such pairs are collapsed
    /// (sharing a face) or pushed apart (`cleanup::separate_coincident`). None (not given): [`WELD_GUARD_REL`] x the
    /// input's bounding-box diagonal (`null` in a report).
    pub weld_guard: Option<f64>,
    /// Final untangle of faces facing against the HIGH (iterations; 0 = off).
    pub untangle_high_iters: usize,
    pub refit: refit::RefitParams,
    pub refit_enabled: bool,
    /// S1c handle closing before the working copy (`close::close_handles`; mode off | auto | always).
    pub close: crate::close::CloseParams,
    /// Strip-walk guards, tried in order (each pass pairs what the previous one left; quality / fold of the quads a
    /// walk makes). Empty = one unguarded walk (the M3 behaviour).
    pub walk_guards: Vec<cleanup::WalkGuard>,
    /// A LOD that needed the triangle fallback is not the next LOD's input (the chain continues from the last quad
    /// LOD; M3 carried the QEM triangles on).
    pub chain_skips_fallback: bool,
    /// Dissolve doublets after each reduction and after the strip walk.
    pub lod_doublets: bool,
    /// Ridge loops (V-FYMESHER-M3 M3): closed feature loops found at this lower dihedral angle (after `thin_bands`)
    /// with a bounding-box diagonal >= `ridge_min_extent_rel` x the quad edge join the features (the barrel's rolling
    /// hoops sit at <= 35 degrees). 0 = off.
    pub ridge_angle: f64,
    pub ridge_min_extent_rel: f64,
    /// Planar cap layout after the cleanup (`caps::layout_caps`).
    pub caps: caps::CapParams,
    /// Adaptive sizing s(x) (`sizing::density`; enabled = false: the uniform lattice of M3).
    pub sizing: sizing::SizingParams,
    /// Relative lattice spacing per working-copy vertex, set by `quad_remesh_work` from `sizing` before the backend
    /// runs (a backend that has its own sizing may ignore it). Not a user parameter.
    #[serde(skip)]
    pub sizing_rel: Option<Vec<f64>>,
    /// M4: guides consumed by the run (`guided`); set by the caller (CLI `--guides`), not a JSON parameter.
    #[serde(skip)]
    pub guides: Option<crate::Guides>,
    /// M4: the mirror plane when the working copy is a half (set by `guided::quad_remesh_guided`).
    #[serde(skip)]
    pub mirror_plane: Option<guided::Plane>,
    /// M4 guide switches.
    pub guide: guided::GuideParams,
    /// FYM-G1q: the exact guide lines' edge paths on the working copy, set by `quad_remesh_work` when
    /// `guide.align_integer` is on (pinned by the greedy extraction). Not a user parameter.
    #[serde(skip)]
    pub guide_work_edges: Vec<(u32, u32)>,
    /// Downstream integer solver: `"greedy"` (default, byte-identical legacy path) or `"flow"` (QuadriFlow-style
    /// balanced max-flow + flip elimination + Eq. 9 Cholesky position solve + pure-quad extraction).
    #[serde(skip_serializing_if = "is_default_integer_solver")]
    pub integer_solver: IntegerSolver,
    /// Parameters for `integer_solver: "flow"`.
    #[serde(skip_serializing_if = "is_default_flow_params")]
    pub flow: flow::FlowParams,
    /// Optional cross-field (and feature set) supplied by an upstream `field.cross` module step. Not a JSON parameter.
    #[serde(skip)]
    pub external_field: Option<ExternalField>,
    /// FYM-Q3: fill `QuadReport.timing` (per-stage wall seconds: rungs, cleanup, per LOD). Off by default so the report
    /// bytes stay as they were; never changes the output meshes.
    #[serde(skip_serializing_if = "is_false")]
    pub timing: bool,
    /// FYM-Q3: valence optimisation by local operations (`poles::reduce_poles`: edge rotations + diagonal collapses that
    /// lower sum (valence - 4)^2) after the extraction and after each LOD's reduction (not with guides). Off by default.
    #[serde(skip_serializing_if = "is_false")]
    pub pole_ops: bool,
    /// FYM-Q3: pick the ladder rung closest to the LOD0 budget (cost |t - b| / b, an overshoot counted 3x: the LOD
    /// reduction of a rung above the budget falls back to diagonal collapses, which make poles) instead of the highest
    /// quad share in the window. Off by default.
    #[serde(skip_serializing_if = "is_false")]
    pub ladder_closest: bool,
}

/// How far past the input's bounding box a LOD vertex may lie, as a share of its diagonal.
pub const BOX_SLACK_REL: f64 = 0.01;

/// The default `weld_guard` as a share of the input's bounding-box diagonal.
pub const WELD_GUARD_REL: f64 = 3e-5;

/// FYM-FIX332: the guard of this run, mesh units. A value the caller set is taken as given; the default follows the
/// input's size.
fn weld_guard_at(set: Option<f64>, diag: f64) -> f64 {
    set.unwrap_or(WELD_GUARD_REL * diag)
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_default_integer_solver(s: &IntegerSolver) -> bool {
    *s == IntegerSolver::Greedy
}

fn is_default_flow_params(f: &flow::FlowParams) -> bool {
    *f == flow::FlowParams::default()
}

impl Default for QuadParams {
    fn default() -> Self {
        QuadParams {
            mode: QuadMode::QuadDominant,
            predecimate: 200_000,
            work_faces_min: 16_000,
            work_faces_per_budget: 8.0,
            work: Default::default(),
            work_mode: "s1b".into(),
            feature_angle: 35.0,
            thin_rounds: 8,
            thin_min_edges: 3,
            field: Default::default(),
            pos: Default::default(),
            clamp_offsets: true,
            flow_max_pops: 20_000,
            flow_rounds: 4,
            extract: Default::default(),
            feature_min_extent_rel: 1.0,
            parallel_snap_rel: 0.75,
            overshoot: 0.15,
            scale_ladder: vec![1.04, 1.0, 0.96, 0.92, 0.88, 0.84, 0.8],
            ladder_window: 1.35,
            walk_len_dominant: 8,
            relax_iters: 3,
            untangle_high_iters: 10,
            weld_guard: None,
            refit: Default::default(),
            refit_enabled: true,
            close: Default::default(),
            walk_guards: vec![Default::default(), cleanup::WalkGuard { min_quality: 0.1, max_fold_deg: 50.0 }],
            chain_skips_fallback: true,
            lod_doublets: true,
            sizing: Default::default(),
            sizing_rel: None,
            guides: None,
            mirror_plane: None,
            guide: Default::default(),
            guide_work_edges: Vec::new(),
            caps: Default::default(),
            ridge_angle: 15.0,
            ridge_min_extent_rel: 3.0,
            integer_solver: IntegerSolver::Greedy,
            flow: flow::FlowParams::default(),
            external_field: None,
            timing: false,
            pole_ops: false,
            ladder_closest: false,
        }
    }
}

/// What a backend reports about one extraction.
#[derive(Clone, Debug, Default, Serialize)]
pub struct BackendReport {
    pub backend: String,
    pub scale: f64,
    pub levels: usize,
    pub seconds_position: f64,
    pub offsets: offsets::OffsetStats,
    pub extract: extract::ExtractStats,
    /// Stage A–D flow solver diagnostics (present only when `integer_solver == Flow`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flow: Option<flow::FlowStats>,
    /// FYM-Q3 `pole_ops` on this extraction (None when off).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pole_ops: Option<poles::PoleOpsStats>,
}

/// A quad extraction backend: working copy + per-face cross-field + per-vertex feature snaps + lattice spacing ->
/// a quad-dominant mesh (with per-vertex snap flags: 0 free, 1 crease, 2 corner).
pub trait QuadBackend: Sync {
    fn name(&self) -> &'static str;
    fn extract(&self, work: &TriMesh, work_bvh: &Bvh, face_dirs: &[V3], snap: &[Snap], scale: f64, p: &QuadParams) -> (PolyMesh, Vec<u8>, BackendReport);
    /// FYM-P2: may the scale-ladder rungs of this backend run in parallel? Only when `extract` is a pure function of its
    /// arguments (no shared log whose order would change); default false.
    fn parallel_rungs(&self) -> bool {
        false
    }
}

/// Route A (permissive): IM position field + QuadriFlow-style flow + lattice extraction.
pub struct RouteA;

impl QuadBackend for RouteA {
    fn name(&self) -> &'static str {
        "route-a-im-flow"
    }
    fn parallel_rungs(&self) -> bool {
        true
    }
    fn extract(&self, work: &TriMesh, work_bvh: &Bvh, face_dirs: &[V3], snap: &[Snap], scale: f64, p: &QuadParams) -> (PolyMesh, Vec<u8>, BackendReport) {
        let (mut pm, mut flags, mut br) = if p.integer_solver == IntegerSolver::Flow {
            extract_flow_checked(self.name(), work, work_bvh, face_dirs, snap, scale, p)
        } else {
            extract_greedy_route_a(self.name(), work, work_bvh, face_dirs, snap, scale, p, true)
        };
        if p.pole_ops && p.guides.is_none() && !pm.faces.is_empty() {
            let fixed: Vec<bool> = (0..pm.positions.len()).map(|v| flags.get(v).copied().unwrap_or(0) != 0).collect();
            br.pole_ops = Some(poles::reduce_poles(&mut pm, &fixed, Some(work_bvh), POLE_OPS_PASSES));
            poles::compact_with(&mut pm, &mut flags);
        }
        (pm, flags, br)
    }
}

/// Passes of `poles::reduce_poles` (each pass: all improving edge rotations, then all improving diagonal collapses).
pub const POLE_OPS_PASSES: usize = 8;

/// FYM-G1q: with `FYM_DEBUG_STAGES=<dir>` the quad pipeline writes a poly OBJ per stage (extract, cleanup, imprint,
/// LOD reduce, refit, final) for the guide-loop measurement (scripts/guides_quads/). Debug only: no effect otherwise.
fn debug_stage(name: &str, pm: &PolyMesh) {
    if let Ok(d) = std::env::var("FYM_DEBUG_STAGES") {
        let d = std::path::Path::new(&d);
        let _ = std::fs::create_dir_all(d);
        let _ = std::fs::write(d.join(format!("{name}.obj")), guided::poly_obj(pm));
    }
}

/// FYM-FIX302: the greedy extraction pre-subdivides a working mesh whose longest edge exceeds this many quad spacings;
/// any other mesh is solved as it is (bytes unchanged). The value is bounded by measurements, not by theory: the legacy
/// goldens' cylinders reach 5.01 spacings, the collapsing spool starts at 5.28. Coarse meshes below it (48-triangle cube
/// at 384, 48 x 4 cylinder at 600: 3.2 - 5.0) are NOT covered; lowering it to 2 covers them and moves those goldens.
const GREEDY_SPLIT_TRIGGER: f64 = 5.1;
/// ... and then every edge longer than this many spacings is split.
const GREEDY_SPLIT_EDGE: f64 = 2.0;

/// `edges` with every subdivided edge replaced by its chain of halves.
fn split_edge_chain(edges: &[(u32, u32)], midpoints: &std::collections::HashMap<(u32, u32), u32>) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(edges.len());
    let mut stack: Vec<(u32, u32)> = edges.iter().rev().copied().collect();
    while let Some((a, b)) = stack.pop() {
        match midpoints.get(&(a.min(b), a.max(b))) {
            Some(&m) => stack.extend([(m, b), (a, m)]),
            None => out.push((a, b)),
        }
    }
    out
}

/// The greedy (default) integer extraction of Route A: offsets repair + lattice extraction.
///
/// The position field needs working-mesh edges no longer than about the quad spacing: on a coarse closed CAD mesh
/// (long edges, few vertices) the extraction otherwise loses most of the solid, so such a mesh is pre-subdivided
/// (`presplit`; off for the flow solver's component fallback, whose behaviour stays as it was).
#[allow(clippy::too_many_arguments)]
fn extract_greedy_route_a(backend_name: &str, work: &TriMesh, work_bvh: &Bvh, face_dirs: &[V3], snap: &[Snap], scale: f64, p: &QuadParams, presplit: bool) -> (PolyMesh, Vec<u8>, BackendReport) {
    let n = posfield::vertex_normals(work);
    let mut q = posfield::vertex_orientation(work, &n, face_dirs, snap);
    posfield::orientation_smooth(work, &n, &mut q, snap, p.pos.orient_smooth);

    let max_edge = GREEDY_SPLIT_EDGE * scale;
    let trigger = GREEDY_SPLIT_TRIGGER * scale;
    let coarse = presplit
        && trigger.is_finite()
        && trigger > 0.0
        && work.triangles.iter().any(|t| (0..3).any(|k| dist(work.positions[t[k] as usize], work.positions[t[(k + 1) % 3] as usize]) > trigger));
    let mut midpoints = std::collections::HashMap::new();
    let split = coarse.then(|| {
        let (m, _, mut q, snap, rel) = flow::pre_subdivide_tracked(work, &n, &q, snap, p.sizing_rel.as_deref(), max_edge, &mut midpoints);
        // the interpolated rim normals would tilt whole flat faces: take the subdivided mesh's own, and re-smooth
        let n = posfield::vertex_normals(&m);
        for (q, n) in q.iter_mut().zip(&n) {
            let t = sub(*q, crate::math::scale(*n, dot(*q, *n)));
            if norm(t) > 1e-14 {
                *q = normalize(t);
            }
        }
        posfield::orientation_smooth(&m, &n, &mut q, &snap, p.pos.orient_smooth);
        let bvh = Bvh::from_mesh(&m);
        (m, bvh, n, q, snap, rel)
    });
    let (work, work_bvh, n, q, snap, rel) = match &split {
        Some((m, bvh, n, q, snap, rel)) => (m, bvh, &n[..], &q[..], &snap[..], rel.as_deref()),
        None => (work, work_bvh, &n[..], &q[..], snap, p.sizing_rel.as_deref()),
    };
    let guide_edges = split_edge_chain(&p.guide_work_edges, &midpoints);

    let pf = posfield::position_field_adaptive(work, n, q, snap, scale, rel, &p.pos);
    let mut off = offsets::build(work, &pf, p.clamp_offsets);
    let aligned = if p.guide.align_integer && !guide_edges.is_empty() { offsets::lock_across(&mut off, &work.positions, &pf.q, &pf.n, &guide_edges) } else { 0 };
    let mut ost = offsets::repair(&mut off, p.flow_max_pops, p.flow_rounds);
    ost.aligned_edges = aligned;
    if let Ok(d) = std::env::var("FYM_DEBUG_DIR") {
        let d = std::path::Path::new(&d);
        let _ = std::fs::create_dir_all(d);
        let _ = crate::io::save(&d.join("work.glb"), work);
        let o: Vec<u8> = pf.o.iter().chain(pf.q.iter()).chain(pf.n.iter()).flat_map(|v| v.iter().flat_map(|x| x.to_le_bytes())).collect();
        let _ = std::fs::write(d.join("pf_o_q_n.f64"), o);
        let e: Vec<u8> = off.edges.iter().zip(&off.d).flat_map(|(e, dd)| [e.0 as i64, e.1 as i64, dd[0], dd[1]]).flat_map(|x| x.to_le_bytes()).collect();
        let _ = std::fs::write(d.join("edges_a_b_dx_dy.i64"), e);
        let sg: Vec<u8> = off.singular.iter().map(|&b| b as u8).collect();
        let _ = std::fs::write(d.join("singular.u8"), sg);
        let sn: Vec<u8> = snap.iter().map(|s| match s { Snap::None => 0u8, Snap::Line(_) => 1, Snap::Point => 2 }).collect();
        let _ = std::fs::write(d.join("snap.u8"), sn);
        let _ = std::fs::write(d.join("scale.txt"), format!("{scale}"));
    }
    let (pm, flags, est) = extract::extract(work, work_bvh, &pf, &off, snap, &p.extract);
    (pm, flags, BackendReport { backend: backend_name.into(), scale, levels: pf.levels, seconds_position: pf.seconds, offsets: ost, extract: est, flow: None, pole_ops: None })
}

/// The flow extraction with the component guard (FYM-QF4 / FYM-QF4v): extraction must never emit more
/// vertex-connected components than the working mesh has. Stage D first repairs pinch-split necks with a manifold
/// 4-quad connected-sum collar (`flow_extract::bridge_pinch_split_components`); if a rung still splits (e.g. a
/// coplanar open sheet), the greedy extraction of the same rung replaces it as the safety net while keeping the flow
/// counts and `component_fallback`.
fn extract_flow_checked(backend_name: &str, work: &TriMesh, work_bvh: &Bvh, face_dirs: &[V3], snap: &[Snap], scale: f64, p: &QuadParams) -> (PolyMesh, Vec<u8>, BackendReport) {
    let (pm, flags, mut br) = extract_flow_route_a(backend_name, work, work_bvh, face_dirs, snap, scale, p);
    let cin = poly::face_components(work.n_verts(), work.triangles.iter().map(|t| t.as_slice()));
    let cout = pm.n_components();
    if let Some(fs) = br.flow.as_mut() {
        fs.components_in = cin;
        fs.components_out = cout;
    }
    if cout <= cin || p.flow.allow_component_split {
        return (pm, flags, br);
    }
    let (gpm, gflags, mut gbr) = extract_greedy_route_a(backend_name, work, work_bvh, face_dirs, snap, scale, p, false);
    let mut fs = br.flow.take().unwrap_or_default();
    fs.component_fallback = true;
    gbr.flow = Some(fs);
    (gpm, gflags, gbr)
}

/// Execute Stages A–D of the QuadriFlow-style downstream solver on `RouteA` (keeping our orientation field + Hoppe refit).
fn extract_flow_route_a(
    backend_name: &str,
    work: &TriMesh,
    work_bvh: &Bvh,
    face_dirs: &[V3],
    snap: &[Snap],
    scale: f64,
    p: &QuadParams,
) -> (PolyMesh, Vec<u8>, BackendReport) {
    let n0 = posfield::vertex_normals(work);
    let mut q0 = posfield::vertex_orientation(work, &n0, face_dirs, snap);
    posfield::orientation_smooth(work, &n0, &mut q0, snap, p.pos.orient_smooth);

    // Optional conforming bisection of long working-mesh edges (> target_subdiv_rel * scale).
    let (work_sub_owned, n_sub, q_sub, snap_sub, rel_sub);
    let (w_ref, n_ref, q_ref, snap_ref, rel_ref) =
        if p.flow.target_subdiv_rel > 0.0 && scale.is_finite() && scale > 0.0 {
            let max_edge = p.flow.target_subdiv_rel * scale;
            let (wm, nm, qm, sm, rm) =
                flow::pre_subdivide_long_edges(work, &n0, &q0, snap, p.sizing_rel.as_deref(), max_edge);
            work_sub_owned = wm;
            n_sub = nm;
            q_sub = qm;
            snap_sub = sm;
            rel_sub = rm;
            (&work_sub_owned, &n_sub[..], &q_sub[..], &snap_sub[..], rel_sub.as_deref())
        } else {
            (work, &n0[..], &q0[..], snap, p.sizing_rel.as_deref())
        };

    let pf = posfield::position_field_adaptive(w_ref, n_ref, q_ref, snap_ref, scale, rel_ref, &p.pos);
    let mut fm = flow::FlowMesh::from_posfield(w_ref, &pf, snap_ref);

    // Stage A: balanced multi-resolution max-flow + edge-difference subdivision.
    let mut fst = flow::solve_integer_flow(&mut fm, &p.flow);
    fst.pre_subdiv_verts = w_ref.n_verts();
    fst.pre_subdiv_faces = w_ref.n_faces();
    let (splits, long_left) = flow::split_long_lattice_edges(&mut fm, p.flow.max_subdiv_steps);
    fst.subdiv_splits = splits;
    fst.long_edges_after_subdiv = long_left;

    // Stage B: discrete flip elimination preserving Eq. (3) and |d|_inf <= 1.
    let fl_st = flip::eliminate_flips(&mut fm, p.flow.flip_fix_iters, p.flow.max_subdiv_steps);
    fst.flipped_before_fix = fl_st.flipped_before;
    fst.flipped_after_fix = fl_st.flipped_after;
    fst.flip_moves = fl_st.vertex_moves + fl_st.cluster_moves + fl_st.pair_moves + fl_st.subdiv_moves;
    fst.seconds_flip = fl_st.seconds;

    // Stage C (fixed): Eq. (9) tangent-plane sparse Cholesky position solve with fixed integer offsets.
    if p.flow.pos_solve_fixed {
        let pst = pos_solve::solve_positions_static_offsets(&mut fm, work_bvh, p.flow.pos_anchor_weight);
        fst.pos_fixed_seconds = pst.seconds;
    }

    // Stage D (+ Stage C dynamic): pinch-fan manifold extraction, diagonal pairing, DP hole fill, valence cleanup.
    let (pm, flags, est, dst) = flow_extract::extract_pure_quads(&fm, work, work_bvh, &p.flow);
    fst.pinch_splits = dst.pinch_splits;
    fst.holes_filled = dst.holes_filled;
    fst.doublets_removed = dst.doublets_removed;
    fst.high_valence_splits = dst.high_valence_splits;
    fst.duplicate_faces_dropped = dst.duplicate_faces_dropped;
    fst.degenerate_faces_dropped = dst.degenerate_faces_dropped;
    fst.holes_fallback_dp = dst.hole_fallback.dp;
    fst.holes_fallback_fan = dst.hole_fallback.fan;
    fst.holes_fallback_zip = dst.hole_fallback.zip;
    fst.holes_left = dst.hole_fallback.left;
    fst.hole_fallback_max_edges = dst.hole_fallback.max_edges;
    fst.stages = dst.stages.clone();
    fst.pos_dynamic_seconds = dst.pos_dynamic_seconds;
    fst.seconds_extract = dst.seconds;

    // Populate summary OffsetStats for report continuity.
    let mut ost = offsets::OffsetStats {
        edges: fm.edges.len(),
        singular_faces: fm.singular.iter().filter(|&&s| s).count(),
        charged_faces_before: fst.charged_faces_before,
        charged_faces_after: fst.charged_faces_after,
        seconds: fst.seconds_flow,
        ..Default::default()
    };
    for d in &fm.d {
        match (d[0].abs(), d[1].abs()) {
            (0, 0) => ost.zero_edges += 1,
            (1, 0) | (0, 1) => ost.unit_edges += 1,
            (1, 1) => ost.diagonal_edges += 1,
            _ => ost.long_edges += 1,
        }
    }

    (
        pm,
        flags,
        BackendReport {
            backend: format!("{backend_name}-qf"),
            scale,
            levels: pf.levels,
            seconds_position: pf.seconds,
            offsets: ost,
            extract: est,
            flow: Some(fst),
            pole_ops: None,
        },
    )
}

/// Per-vertex snaps from a feature set: a vertex on two feature edges that run on (turn < 45 deg) or on one edge is a
/// crease point (Line), a junction / corner / sharp turn is a lattice point (Point).
pub fn feature_snaps(m: &TriMesh, fs: &FeatureSet) -> Vec<Snap> {
    let tan = crate::field::feature_tangents(m, fs, 2);
    let mut inc: Vec<Vec<V3>> = vec![Vec::new(); m.n_verts()];
    let mut keys: Vec<&(u32, u32)> = fs.edges.iter().collect();
    keys.sort_unstable();
    for &&(a, b) in &keys {
        let t = tan[&(a, b)];
        inc[a as usize].push(t);
        inc[b as usize].push(t);
    }
    inc.iter()
        .map(|ts| match ts.len() {
            0 => Snap::None,
            1 => Snap::Line(ts[0]),
            2 => {
                let c = dot(ts[0], ts[1]);
                if c.abs() < 45f64.to_radians().cos() {
                    Snap::Point
                } else {
                    Snap::Line(normalize(add(ts[0], scale(ts[1], c.signum()))))
                }
            }
            _ => Snap::Point,
        })
        .collect()
}

/// Closed ridge loops at a lower dihedral angle: features at `angle` (thinned like the main set), components whose every
/// vertex has degree 2 (a simple closed loop), that span >= `min_extent`, and that touch no existing feature vertex.
/// Returns (loops, their edges).
pub fn ridge_loops(m: &TriMesh, fs: &FeatureSet, angle: f64, hops: usize, min_edges: usize, rounds: usize, min_extent: f64) -> (usize, Vec<(u32, u32)>) {
    let lo = crate::detect_features(m, angle);
    let lo = if rounds > 0 && hops > 0 { crate::features::thin_bands(m, &lo, hops, min_edges, rounds).0 } else { lo };
    let mut busy = vec![false; m.n_verts()];
    for &(a, b) in &fs.edges {
        busy[a as usize] = true;
        busy[b as usize] = true;
    }
    let mut dsu = crate::edges::Dsu::new(m.n_verts());
    let mut deg = vec![0u32; m.n_verts()];
    let mut keys: Vec<(u32, u32)> = lo.edges.iter().copied().filter(|e| !fs.edges.contains(e)).collect();
    keys.sort_unstable();
    for &(a, b) in &keys {
        dsu.union(a, b);
        deg[a as usize] += 1;
        deg[b as usize] += 1;
    }
    // per component: (edges, simple loop so far, bbox lo, bbox hi)
    type Comp = (Vec<(u32, u32)>, bool, V3, V3);
    let mut comp: std::collections::BTreeMap<u32, Comp> = std::collections::BTreeMap::new();
    for &(a, b) in &keys {
        let r = dsu.find(a);
        let e = comp.entry(r).or_insert((Vec::new(), true, m.positions[a as usize], m.positions[a as usize]));
        e.0.push((a, b));
        for v in [a, b] {
            if deg[v as usize] != 2 || busy[v as usize] {
                e.1 = false;
            }
            let p = m.positions[v as usize];
            for k in 0..3 {
                e.2[k] = e.2[k].min(p[k]);
                e.3[k] = e.3[k].max(p[k]);
            }
        }
    }
    let mut out = Vec::new();
    let mut n = 0;
    for (_, (es, simple, lo, hi)) in comp {
        if simple && es.len() >= 3 && dist(lo, hi) >= min_extent {
            n += 1;
            out.extend(es);
        }
    }
    (n, out)
}

/// Keep only feature components (edge-connected) whose vertices span a bounding-box diagonal >= `min_extent`.
pub fn filter_features_by_extent(m: &TriMesh, fs: &FeatureSet, min_extent: f64) -> FeatureSet {
    if min_extent <= 0.0 {
        return fs.clone();
    }
    let mut dsu = crate::edges::Dsu::new(m.n_verts());
    for &(a, b) in &fs.edges {
        dsu.union(a, b);
    }
    let mut bb: std::collections::HashMap<u32, (V3, V3)> = std::collections::HashMap::new();
    for &(a, b) in &fs.edges {
        let r = dsu.find(a);
        for v in [a, b] {
            let p = m.positions[v as usize];
            let e = bb.entry(r).or_insert((p, p));
            for k in 0..3 {
                e.0[k] = e.0[k].min(p[k]);
                e.1[k] = e.1[k].max(p[k]);
            }
        }
    }
    let mut out = FeatureSet { edges: Default::default(), kinds: Vec::new() };
    for &(a, b) in &fs.edges {
        let (lo, hi) = bb[&dsu.find(a)];
        if dist(lo, hi) >= min_extent {
            out.edges.insert((a, b));
        }
    }
    out.classify(m.n_verts());
    out
}

/// Drop the snaps of a feature component when at least half of its snapped vertices have a snapped vertex of ANOTHER
/// component within `radius` whose crease runs parallel (|cos| > 0.8): the shorter component (feature length) loses.
/// Returns the number of vertices whose snap was dropped.
pub fn suppress_parallel_snaps(m: &TriMesh, fs: &FeatureSet, snap: &mut [Snap], radius: f64) -> usize {
    if radius <= 0.0 {
        return 0;
    }
    let mut sorted_edges: Vec<(u32, u32)> = fs.edges.iter().copied().collect();
    sorted_edges.sort_unstable();
    let mut dsu = crate::edges::Dsu::new(m.n_verts());
    for &(a, b) in &sorted_edges {
        dsu.union(a, b);
    }
    let cell = |p: V3| -> (i64, i64, i64) { ((p[0] / radius).floor() as i64, (p[1] / radius).floor() as i64, (p[2] / radius).floor() as i64) };
    let mut grid: std::collections::HashMap<(i64, i64, i64), Vec<u32>> = std::collections::HashMap::new();
    let snapped: Vec<u32> = (0..m.n_verts() as u32).filter(|&v| !matches!(snap[v as usize], Snap::None)).collect();
    for &v in &snapped {
        grid.entry(cell(m.positions[v as usize])).or_default().push(v);
    }
    let comp: Vec<u32> = (0..m.n_verts() as u32).map(|v| dsu.find(v)).collect();
    let mut size: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for &v in &snapped {
        *size.entry(comp[v as usize]).or_default() += 1;
    }
    // the component that keeps its snaps is the LONGER one (total feature length): the outer rim of a chime beats the
    // lid's inner edge next to it
    // FYM-T42: summed in sorted edge order. `fs.edges` is a HashSet: its iteration order changes from run to run, a float
    // sum over it differs in the last bits, and two congruent parts (a symmetric model) then swapped places in the
    // `la < lb` test below, so which of them lost its snaps, and the quad extraction after it, differed between runs.
    let mut length: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
    for &(a, b) in &sorted_edges {
        *length.entry(comp[a as usize]).or_default() += dist(m.positions[a as usize], m.positions[b as usize]);
    }
    // per (component, other component): number of this component's vertices with a parallel close neighbour there
    let mut hits: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::new();
    for &v in &snapped {
        let Snap::Line(tv) = snap[v as usize] else { continue };
        let p = m.positions[v as usize];
        let c = cell(p);
        let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(l) = grid.get(&(c.0 + dx, c.1 + dy, c.2 + dz)) {
                        for &u in l {
                            let cu = comp[u as usize];
                            if cu == comp[v as usize] || seen.contains(&cu) {
                                continue;
                            }
                            if let Snap::Line(tu) = snap[u as usize] {
                                if dist(p, m.positions[u as usize]) < radius && dot(tu, tv).abs() > 0.8 {
                                    seen.insert(cu);
                                }
                            }
                        }
                    }
                }
            }
        }
        for cu in seen {
            *hits.entry((comp[v as usize], cu)).or_default() += 1;
        }
    }
    let mut drop: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut keys: Vec<(&(u32, u32), &usize)> = hits.iter().collect();
    keys.sort();
    for (&(a, b), &n) in keys {
        let sa = size[&a];
        let (la, lb) = (length.get(&a).copied().unwrap_or(0.0), length.get(&b).copied().unwrap_or(0.0));
        if 2 * n >= sa && (la < lb || (la == lb && a > b)) {
            drop.insert(a);
        }
    }
    let mut dropped = 0;
    for v in 0..m.n_verts() {
        if !matches!(snap[v], Snap::None) && drop.contains(&comp[v]) {
            snap[v] = Snap::None;
            dropped += 1;
        }
    }
    dropped
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LodReport {
    pub lod: usize,
    pub budget: usize,
    pub tris: usize,
    pub quads: usize,
    pub tri_faces: usize,
    pub quad_share: f64,
    pub budget_ratio: f64,
    pub check: PolyCheck,
    /// Triangles (of the triangulated LOD) whose normal points against the HIGH's at the closest HIGH point.
    pub flipped_vs_high: usize,
    /// Interior-vertex valence histogram.
    pub valence: BTreeMap<u32, usize>,
    pub irregular_share: f64,
    pub tri_fallback: bool,
    pub reduce: lod::LodStats,
    /// Topological defects (`poly::defects`) of the chain input, after the reduction and after the refit.
    pub defects_in_reduce_refit: [usize; 3],
    pub inverted_before_untangle: usize,
    pub inverted_after_untangle: usize,
    pub nonmanifold_faces_removed: usize,
    /// integer_solver "flow": degenerate faces and duplicate face pairs dropped from this LOD; left out while 0.
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub flow_faces_repaired: usize,
    /// FYM-Q3: on a closed working copy, holes the LOD steps (reduce, repairs) opened in a flow LOD and the tear
    /// fallback closed (`flow_extract::close_holes_fallback`), and holes still open; left out of the JSON while 0.
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub flow_holes_closed: usize,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub flow_holes_left: usize,
    /// FYM-Q3 `pole_ops` after this LOD's reduction (None when off).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pole_ops: Option<poles::PoleOpsStats>,
    pub short_edges_merged: usize,
    pub coincident_separated: usize,
    pub walk_pairs: usize,
    pub walk_failed: usize,
    pub walk_pairs_by_guard: Vec<usize>,
    pub doublets: usize,
    /// vertices pulled far off their part, held at the input's bounds plus [`BOX_SLACK_REL`] of its diagonal (absent
    /// when none)
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub box_clamped: usize,
    pub double_diagonal_split: usize,
    /// Whether this LOD is the next LOD's input (the next one in the chain: budgets from the largest down, see
    /// `QuadReport::chain_order`). Not a miss flag: a missed budget is `budget_miss`.
    pub carried: bool,
    pub refit: Option<refit::RefitStats>,
    /// M4: what the guides did on this LOD.
    pub guides: Option<guided::LodGuides>,
    /// FYM-Q5: why this LOD's triangle count is outside `[(1 - BUDGET_TOL) * budget, budget]` (None = inside).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_miss: Option<BudgetMiss>,
}

/// FYM-Q3: wall seconds of one ladder rung (one backend extraction at one lattice spacing).
#[derive(Clone, Debug, Default, Serialize)]
pub struct RungTiming {
    pub scale: f64,
    /// the whole `backend.extract` call
    pub total: f64,
    /// position field (IM, multi-resolution)
    pub position: f64,
    /// integer solve: greedy offsets repair, or flow Stages A (max-flow) + B (flip fix) + C (fixed position solve)
    pub integer: f64,
    /// lattice / Stage D extraction (incl. its hole fill, valence cleanup, dynamic position solve)
    pub extraction: f64,
    /// the rest: orientation field, pre-subdivision, lattice-edge split, flow mesh build, component fallback
    pub other: f64,
}

/// FYM-Q3: wall seconds of one LOD of the chain.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LodTiming {
    pub lod: usize,
    /// ring collapse to the budget (`lod::reduce_guarded`) + doublets
    pub reduce: f64,
    /// Hoppe refit to the HIGH (projection)
    pub refit: f64,
    /// untangle against the HIGH, non-manifold repair, short-edge merge, coincident separation, flow SJ untangle
    pub untangle_repair: f64,
    /// strip walk pairing + doublets + double-diagonal split + final flow repair
    pub walk: f64,
    /// valence / check / flipped-vs-HIGH report numbers
    pub report: f64,
    pub total: f64,
}

/// FYM-Q3: quad share and interior valence regularity of the mesh after one stage (timing block only).
#[derive(Clone, Debug, Default, Serialize)]
pub struct StageQuality {
    pub stage: String,
    pub faces: usize,
    pub quads: usize,
    pub quad_share: f64,
    /// interior vertices with valence != 4, and their share of the interior vertices
    pub irregular: usize,
    pub irregular_share: f64,
}

impl StageQuality {
    pub fn of(stage: &str, pm: &PolyMesh) -> Self {
        let (h, share) = valence_stats(pm);
        let n: usize = h.values().sum();
        let quads = pm.n_quads();
        StageQuality {
            stage: stage.into(),
            faces: pm.faces.len(),
            quads,
            quad_share: quads as f64 / pm.faces.len().max(1) as f64,
            irregular: n - h.get(&4).copied().unwrap_or(0),
            irregular_share: share,
        }
    }
}

/// FYM-Q3: per-stage wall seconds of a quad run (filled only with `QuadParams.timing`; never part of identity
/// comparisons: `timing` is a volatile key).
#[derive(Clone, Debug, Default, Serialize)]
pub struct QuadTiming {
    /// working copy (prepare)
    pub work: f64,
    /// features + cross field + snaps
    pub field: f64,
    /// work BVH + adaptive sizing
    pub sizing: f64,
    pub rungs: Vec<RungTiming>,
    /// sum of the rungs' totals
    pub ladder: f64,
    /// quad cleanup (relax, doublets) after the extraction
    pub cleanup: f64,
    pub caps: f64,
    /// HIGH BVH + refit samples + crease samples
    pub lod_setup: f64,
    pub lods: Vec<LodTiming>,
    pub total: f64,
    /// quad share / irregular vertices after each stage: Stage D steps of the chosen flow rung (`D_*`), the chosen
    /// rung (`extract`, after `pole_ops` when on), `cleanup` (+ caps), per LOD `lod<k>_reduce` (+ `pole_ops`) and
    /// `lod<k>_final`
    pub stages: Vec<StageQuality>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct QuadReport {
    pub mode: Option<QuadMode>,
    pub backend: String,
    pub high_faces: usize,
    pub predecimate_faces: usize,
    pub work_faces: usize,
    pub work: Option<crate::decimate::WorkStats>,
    /// S1c handle closing (None when a working copy was given).
    pub close: Option<crate::close::CloseStats>,
    /// Refit samples of the HIGH kept (near the closed surface) and added (closed surface over filled gaps).
    pub refit_samples_high_kept: usize,
    pub refit_samples_closed_added: usize,
    pub crease_samples: usize,
    pub feature_edges: usize,
    pub feature_edges_small_dropped: usize,
    pub ridge_loops: usize,
    pub ridge_edges: usize,
    pub extract_check: PolyCheck,
    pub snaps_parallel_dropped: usize,
    pub snaps_line: usize,
    pub snaps_point: usize,
    pub sizing: Option<sizing::SizingStats>,
    pub field: Option<crate::field::FieldReport>,
    pub scale_search: Vec<(f64, usize)>,
    pub extraction: BackendReport,
    pub cleanup: cleanup::CleanupStats,
    pub caps: Option<caps::CapStats>,
    pub lods: Vec<LodReport>,
    pub seconds_work: f64,
    pub seconds_field: f64,
    pub seconds_extract: f64,
    pub seconds_total: f64,
    /// M4: what the guides did in this run.
    pub guides: Option<guided::GuideRunReport>,
    /// FYM-Q3: per-stage wall seconds (only with `QuadParams.timing`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timing: Option<QuadTiming>,
    /// FYM-Q5: the LOD chain runs from the largest budget down (a LOD is only ever reduced from the one before it).
    /// When the budgets were not given in non-increasing order, this lists the LOD indices (positions in the given
    /// budgets) in the order the chain ran them; empty (omitted) when the given order already was the chain order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub chain_order: Vec<usize>,
    /// FYM-Q8: the oriented projection ran although `extract.oriented_projection` is off: either the first extraction
    /// of the closed, outward working copy came out inside-out and the chain ran again with it
    /// (`extract.oriented_if_inverted`, default), or the working copy is closed and consistently wound and
    /// `extract.oriented_closed` (opt-in) is on. Omitted when false.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub oriented_auto: bool,
    /// FYM-Q8: the extraction (lattice mesh) of a closed, outward working copy has a negative signed volume (inside-out).
    /// With `extract.oriented_if_inverted` (default) the chain then runs again with the oriented projection and this
    /// stays false in the written report; omitted when false.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub extract_inverted: bool,
    /// FYM-Q5: the LOD indices whose triangle count is outside `[(1 - BUDGET_TOL) * budget, budget]`; each such LOD
    /// says why in `lods[k].budget_miss`. Omitted when every LOD is inside.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub budgets_missed: Vec<usize>,
}

/// FYM-Q5: a LOD meets its budget when `(1 - BUDGET_TOL) * budget <= tris <= budget`. 0.10 is the band the ring
/// collapse itself aims at (`lod::reduce_guarded` prefers rings that end at most `budget / 10` below the budget).
pub const BUDGET_TOL: f64 = 0.10;

/// FYM-Q5: why a LOD missed its budget.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BudgetMiss {
    /// `over_budget` (more triangles than the budget: the reduction stopped early, e.g. locked lines, or a later
    /// repair added faces) | `input_below_budget` (the mesh this LOD is reduced from, the extraction or the previous
    /// LOD of the chain, already had fewer triangles than the band: a LOD is never refined up) |
    /// `reduced_below_budget` (the input was inside or above the band; the reduction and the repairs after it ended
    /// below it).
    pub reason: String,
    /// Triangles of the mesh this LOD was reduced from (`reduce.tris_in`).
    pub tris_in: usize,
    /// `tris / budget`.
    pub ratio: f64,
}

impl LodReport {
    /// FYM-Q5: the miss of this LOD against its own `budget` (None = inside the band).
    pub fn budget_miss_of(&self) -> Option<BudgetMiss> {
        let b = self.budget as f64;
        let t = self.tris as f64;
        let ratio = if b > 0.0 { t / b } else { 0.0 };
        let reason = if self.tris > self.budget {
            "over_budget"
        } else if t >= (1.0 - BUDGET_TOL) * b {
            return None;
        } else if (self.reduce.tris_in as f64) < (1.0 - BUDGET_TOL) * self.reduce.budget as f64 {
            // `reduce.budget` / `tris_in` are the chain's own pair (the half's in the guided half / seam modes)
            "input_below_budget"
        } else {
            "reduced_below_budget"
        };
        Some(BudgetMiss { reason: reason.into(), tris_in: self.reduce.tris_in, ratio })
    }
}

impl QuadReport {
    /// FYM-Q5: (re)compute every LOD's `budget_miss` and `budgets_missed` from the LODs' final counts.
    pub fn mark_budget_misses(&mut self) {
        self.budgets_missed.clear();
        for (k, l) in self.lods.iter_mut().enumerate() {
            l.budget_miss = l.budget_miss_of();
            if l.budget_miss.is_some() {
                self.budgets_missed.push(k);
            }
        }
    }
}

/// FYM-Q5: the chain order of `budgets` (positions, largest budget first, ties in the given order), or None when the
/// given order already is non-increasing (then the chain runs exactly as given).
pub fn chain_order(budgets: &[usize]) -> Option<Vec<usize>> {
    if budgets.windows(2).all(|w| w[0] >= w[1]) {
        return None;
    }
    let mut ord: Vec<usize> = (0..budgets.len()).collect();
    ord.sort_by(|&a, &b| budgets[b].cmp(&budgets[a]));
    Some(ord)
}

/// FYM-Q5: put a chain-order result back into the given order: `lods[ord[i]] = chain[i]`; LOD indices renumbered to
/// the given positions; `chain_order` recorded.
fn unpermute_chain(ord: &[usize], lods: Vec<PolyMesh>, rep: &mut QuadReport) -> Vec<PolyMesh> {
    let n = ord.len();
    let mut out: Vec<Option<PolyMesh>> = (0..n).map(|_| None).collect();
    for (i, l) in lods.into_iter().enumerate() {
        out[ord[i]] = Some(l);
    }
    let mut lr: Vec<Option<LodReport>> = (0..n).map(|_| None).collect();
    for (i, mut r) in std::mem::take(&mut rep.lods).into_iter().enumerate() {
        r.lod = ord[i];
        lr[ord[i]] = Some(r);
    }
    rep.lods = lr.into_iter().flatten().collect();
    if let Some(t) = rep.timing.as_mut() {
        let mut lt: Vec<Option<LodTiming>> = (0..n).map(|_| None).collect();
        for (i, mut x) in std::mem::take(&mut t.lods).into_iter().enumerate() {
            if i < n {
                x.lod = ord[i];
                lt[ord[i]] = Some(x);
            }
        }
        t.lods = lt.into_iter().flatten().collect();
    }
    rep.chain_order = ord.to_vec();
    out.into_iter().flatten().collect()
}

/// Edges of a triangle mesh with exactly one face.
fn tri_boundary_edges(m: &TriMesh) -> usize {
    let mut c: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for t in &m.triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *c.entry(if a < b { (a, b) } else { (b, a) }).or_default() += 1;
        }
    }
    c.values().filter(|&&n| n == 1).count()
}

fn tri_is_closed_edge_manifold(m: &TriMesh) -> bool {
    if m.triangles.is_empty() {
        return false;
    }
    let et = crate::edges::EdgeTable::build(&m.triangles);
    !et.is_empty() && (0..et.len()).all(|e| et.degree(e) == 2)
}

/// FYM-Q3: split one rung's wall seconds by stage from the backend's own counters.
fn rung_timing(scale: f64, total: f64, br: &BackendReport) -> RungTiming {
    let position = br.seconds_position;
    let (integer, extraction) = match br.flow.as_ref() {
        Some(f) => (f.seconds_flow + f.seconds_flip + f.pos_fixed_seconds, f.seconds_extract),
        None => (br.offsets.seconds, br.extract.seconds),
    };
    RungTiming { scale, total, position, integer, extraction, other: (total - position - integer - extraction).max(0.0) }
}

/// FYM-P2: one rung of the scale ladder: (scale, wall seconds, the backend's extraction).
pub type LadderRung = (f64, f64, (PolyMesh, Vec<u8>, BackendReport));

/// FYM-P2: run every rung of the scale ladder (`s_exact * f` for f in `p.scale_ladder`) and return
/// `(scale, wall seconds, extraction)` in LADDER ORDER. `parallel`: one rung per worker of a local rayon pool whose
/// threads get the main thread's 8 MiB stack (the extraction recurses; rayon's default worker stack is 2 MiB); the
/// result is the same Vec as the serial run (each rung is a pure function of its inputs).
#[allow(clippy::too_many_arguments)]
pub fn ladder_extract(
    backend: &dyn QuadBackend,
    work: &TriMesh,
    work_bvh: &Bvh,
    dirs: &[V3],
    snap: &[Snap],
    s_exact: f64,
    p: &QuadParams,
    parallel: bool,
) -> Vec<LadderRung> {
    // FYM-P1 / I14: one tick (= cancel checkpoint) before the ladder and after each finished rung; the rungs may finish
    // out of order on the pool, so `done` is a shared counter (the tick reports how many rungs are done, not which)
    let total = p.scale_ladder.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    crate::progress::tick(0, total);
    let one = |f: f64| {
        crate::progress::checkpoint();
        let s = s_exact * f;
        let tr = std::time::Instant::now();
        let r = backend.extract(work, work_bvh, dirs, snap, s, p);
        let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        crate::progress::tick(k, total);
        (s, tr.elapsed().as_secs_f64(), r)
    };
    let n = rayon::current_num_threads().min(p.scale_ladder.len());
    if parallel && n > 1 && backend.parallel_rungs() {
        if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(n).stack_size(8 << 20).build() {
            use rayon::prelude::*;
            return pool.install(|| p.scale_ladder.par_iter().map(|&f| one(f)).collect());
        }
    }
    p.scale_ladder.iter().map(|&f| one(f)).collect()
}

/// FYM-P2: the ladder runs in parallel unless a debug dump is on (FYM_DEBUG_DIR / FYM_DEBUG_STAGES write per-rung files
/// whose last writer must stay the last rung) or FYMESHER_QUAD_SERIAL_LADDER is set (for timing comparisons).
fn ladder_parallel() -> bool {
    ["FYM_DEBUG_DIR", "FYM_DEBUG_STAGES", "FYMESHER_QUAD_SERIAL_LADDER"].iter().all(|k| std::env::var_os(k).is_none())
}

/// Valence histogram of interior vertices and the share != 4.
pub fn valence_stats(pm: &PolyMesh) -> (BTreeMap<u32, usize>, f64) {
    let ef = pm.edge_faces();
    let mut val = vec![0u32; pm.positions.len()];
    let mut bnd = vec![false; pm.positions.len()];
    for (&(a, b), fs) in &ef {
        val[a as usize] += 1;
        val[b as usize] += 1;
        if fs.len() == 1 {
            bnd[a as usize] = true;
            bnd[b as usize] = true;
        }
    }
    let mut h = BTreeMap::new();
    let (mut n, mut irr) = (0usize, 0usize);
    for v in 0..val.len() {
        if bnd[v] || val[v] == 0 {
            continue;
        }
        *h.entry(val[v]).or_default() += 1;
        n += 1;
        if val[v] != 4 {
            irr += 1;
        }
    }
    (h, irr as f64 / n.max(1) as f64)
}

/// Triangles of the triangulated LOD facing against the reference at their centroid's nearest point.
pub fn flipped_against(pm: &PolyMesh, reference: &Bvh, ref_mesh: &TriMesh) -> usize {
    let tm = pm.triangulate();
    (0..tm.n_faces())
        .filter(|&f| {
            let (a, b, c) = tm.tri(f);
            let cen = scale(add(add(a, b), c), 1.0 / 3.0);
            match reference.closest(cen) {
                Some(h) => dot(tm.face_normal(f), ref_mesh.face_normal(h.prim as usize)) < 0.0,
                None => false,
            }
        })
        .count()
}

/// Everything after the HIGH is loaded: working copy, field, extraction at the LOD0 budget, cleanup, LOD chain, refit.
/// `high` is the cleaned HIGH (the refit target and the flip reference).
pub fn quad_remesh(high: &TriMesh, budgets: &[usize], p: &QuadParams, backend: &dyn QuadBackend) -> crate::Result<(Vec<PolyMesh>, QuadReport)> {
    let (l, r, _) = quad_remesh_work(high, None, budgets, p, backend)?;
    Ok((l, r))
}

/// The working copy (S1b) of a HIGH for the LOD0 budget: pinch split, plain QEM to `predecimate`, S1c handle closing
/// (when it fires: the closed surface is returned too), `working_copy`.
pub fn make_work(high: &TriMesh, budget0: usize, p: &QuadParams) -> (TriMesh, usize, crate::decimate::WorkStats, crate::close::CloseStats, Option<TriMesh>) {
    make_work_for(high, budget0, None, p)
}

/// `make_work` with the smallest LOD budget (the S1c budget-aware trigger).
pub fn make_work_for(high: &TriMesh, budget0: usize, min_budget: Option<usize>, p: &QuadParams) -> (TriMesh, usize, crate::decimate::WorkStats, crate::close::CloseStats, Option<TriMesh>) {
    crate::progress::stage("decimate");
    let mut pre = high.clone();
    pre.split_pinch_vertices();
    let mut did_pre = false;
    if p.work_mode != "as_is" && pre.n_faces() > p.predecimate {
        let (d, _) = crate::decimate::decimate(&pre, &crate::decimate::DecimateParams { target_faces: p.predecimate, crease_deg: p.feature_angle, ..Default::default() });
        pre = d;
        did_pre = true;
    }
    let (closed, cst) = crate::close::close_handles_for(&pre, &p.close, min_budget);
    let closed = if cst.triggered {
        pre = closed.clone();
        Some(closed)
    } else {
        None
    };
    let pre_n = pre.n_faces();
    if p.work_mode == "as_is" {
        return (pre, pre_n, crate::decimate::WorkStats::default(), cst, closed);
    }
    if did_pre {
        crate::progress::working();
        crate::progress::stage("decimate.work");
    }
    let work_n = (p.work_faces_per_budget * budget0 as f64).max(p.work_faces_min as f64) as usize;
    if p.work_mode == "qem" {
        // plain crease-aware QEM (M1's pre-decimation): keeps every crease at weight 100, no fairing
        let (d, dst) = crate::decimate::decimate(&pre, &crate::decimate::DecimateParams { target_faces: work_n, crease_deg: p.feature_angle, ..Default::default() });
        let wst = crate::decimate::WorkStats { decimate: dst, ..Default::default() };
        return (d, pre_n, wst, cst, closed);
    }
    let mut wp = p.work.clone();
    wp.target_faces = work_n;
    let (work, wst) = crate::decimate::working_copy(&pre, &wp);
    (work, pre_n, wst, cst, closed)
}

/// Refit samples when the handles were closed: HIGH samples within `near` of the closed surface (the HIGH where the
/// closed surface follows it) plus samples of the closed surface's faces farther than `near` from the HIGH (the
/// filled gaps). Returns (samples, kept, added).
pub fn closed_refit_samples(high: &TriMesh, closed: &TriMesh, near: f64, p: &refit::RefitParams) -> (Vec<(V3, V3)>, usize, usize) {
    let hs = refit::sample_surface(high, p.samples, p.seed);
    let cb = Bvh::from_mesh(closed);
    let mut out: Vec<(V3, V3)> = hs.into_iter().filter(|(x, _)| cb.closest(*x).map(|h| h.dist2.sqrt() <= near).unwrap_or(false)).collect();
    let kept = out.len();
    let hb = Bvh::from_mesh(high);
    let cs = refit::sample_surface(closed, p.samples, p.seed ^ 0x5eed);
    let before = out.len();
    out.extend(cs.into_iter().filter(|(x, _)| hb.closest(*x).map(|h| h.dist2.sqrt() > near).unwrap_or(true)));
    let added = out.len() - before;
    (out, kept, added)
}

/// A working copy made by `make_work_for`, with what came with it: the S1c closed surface (when the handles were closed)
/// and the stats. `quad_remesh_prepared` takes it whole, so a caller that makes the working copy itself (the guided
/// symmetric driver) keeps the closed surface for the refit and the untangle.
pub struct PreparedWork {
    pub work: TriMesh,
    pub closed: Option<TriMesh>,
    pub predecimate_faces: usize,
    pub work_stats: Option<crate::decimate::WorkStats>,
    pub close_stats: Option<crate::close::CloseStats>,
    /// Seconds spent making it.
    pub seconds: f64,
}

impl PreparedWork {
    /// `make_work_for` with the run's budgets.
    pub fn make(high: &TriMesh, budgets: &[usize], p: &QuadParams) -> Self {
        let t = std::time::Instant::now();
        let (w, pre_n, wst, cst, cl) = make_work_for(high, budgets.iter().copied().max().unwrap_or(0), budgets.iter().copied().min(), p);
        PreparedWork { work: w, closed: cl, predecimate_faces: pre_n, work_stats: Some(wst), close_stats: Some(cst), seconds: t.elapsed().as_secs_f64() }
    }
    /// A working copy made earlier (no closed surface, no stats).
    pub fn given(w: TriMesh) -> Self {
        PreparedWork { work: w, closed: None, predecimate_faces: 0, work_stats: None, close_stats: None, seconds: 0.0 }
    }
}

/// As `quad_remesh`, with an optional precomputed working copy (else `make_work`); also returns the working copy.
pub fn quad_remesh_work(high: &TriMesh, work_in: Option<TriMesh>, budgets: &[usize], p: &QuadParams, backend: &dyn QuadBackend) -> crate::Result<(Vec<PolyMesh>, QuadReport, TriMesh)> {
    if budgets.is_empty() {
        return Err(crate::Error::Invalid("no budgets".into()));
    }
    let prep = match work_in {
        Some(w) => PreparedWork::given(w),
        None => PreparedWork::make(high, budgets, p),
    };
    quad_remesh_prepared(high, prep, budgets, p, backend)
}

/// `quad_remesh_work` on a prepared working copy (its closed surface, when there is one, is the refit / untangle
/// reference over the filled gaps).
///
/// FYM-Q5: the budgets may come in any order. The chain extracts at the largest budget and reduces each LOD from the
/// previous one, so it runs from the largest budget down (`chain_order`); the LODs and their reports come back in the
/// given order (`lods[k]` is for `budgets[k]`). Every LOD outside `[(1 - BUDGET_TOL) * budget, budget]` is listed in
/// `budgets_missed` with its reason in `lods[k].budget_miss`.
pub fn quad_remesh_prepared(high: &TriMesh, prep: PreparedWork, budgets: &[usize], p: &QuadParams, backend: &dyn QuadBackend) -> crate::Result<(Vec<PolyMesh>, QuadReport, TriMesh)> {
    let (lods, mut rep, w) = match chain_order(budgets) {
        None => quad_remesh_chain_checked(high, prep, budgets, p, backend)?,
        Some(ord) => {
            let sorted: Vec<usize> = ord.iter().map(|&i| budgets[i]).collect();
            let (l, mut r, w) = quad_remesh_chain_checked(high, prep, &sorted, p, backend)?;
            let l = unpermute_chain(&ord, l, &mut r);
            (l, r, w)
        }
    };
    rep.mark_budget_misses();
    Ok((lods, rep, w))
}

/// FYM-FIX302: the refusal of a LOD without faces.
fn empty_lod_error(budget: usize) -> crate::Error {
    crate::Error::Invalid(format!(
        "quad: budget {budget} is too small: no valid quad mesh survives (a closed quad mesh needs at least 6 quads = 12 triangles); raise the budget"
    ))
}

/// FYM-Q7bv (GLM-LE2-2 / B1): oriented projection relies on adjacent faces agreeing in orientation. When more than
/// 5 % of a mesh's shared edges are traversed in the same direction by two faces (e.g. an unoriented triangle soup or
/// checkerboard winding), vertex normals cancel into noise and the oriented path falls back to nearest-point projection.
pub(crate) fn has_consistent_winding(m: &TriMesh) -> bool {
    if m.triangles.is_empty() {
        return true;
    }
    let mut undirected: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::with_capacity(m.triangles.len() * 2);
    let mut directed: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::with_capacity(m.triangles.len() * 3);
    for t in &m.triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *undirected.entry(crate::mesh::ekey(a, b)).or_default() += 1;
            *directed.entry((a, b)).or_default() += 1;
        }
    }
    let mut shared = 0usize;
    let mut inconsistent = 0usize;
    for (&(a, b), &c) in &undirected {
        if c >= 2 {
            shared += 1;
            if directed.get(&(a, b)).copied().unwrap_or(0) > 1 || directed.get(&(b, a)).copied().unwrap_or(0) > 1 {
                inconsistent += 1;
            }
        }
    }
    shared == 0 || inconsistent * 20 <= shared
}

/// Signed volume of a triangle mesh (divergence theorem; positive for a closed outward surface).
fn tri_signed_volume(m: &TriMesh) -> f64 {
    m.triangles.iter().map(|t| dot(m.positions[t[0] as usize], cross(m.positions[t[1] as usize], m.positions[t[2] as usize])) / 6.0).sum()
}

/// FYM-Q8 (defect A): `quad_remesh_chain`, and once more with the oriented projection when the first extraction of a
/// closed, outward working copy came out inside-out (`QuadReport::extract_inverted`; `extract.oriented_if_inverted`).
/// Every other input runs the chain once, unchanged.
fn quad_remesh_chain_checked(high: &TriMesh, prep: PreparedWork, budgets: &[usize], p: &QuadParams, backend: &dyn QuadBackend) -> crate::Result<(Vec<PolyMesh>, QuadReport, TriMesh)> {
    let retry = p.extract.oriented_if_inverted && !p.extract.oriented_projection && p.integer_solver == IntegerSolver::Greedy;
    let again = if retry {
        Some(PreparedWork { work: prep.work.clone(), closed: prep.closed.clone(), predecimate_faces: prep.predecimate_faces, work_stats: prep.work_stats.clone(), close_stats: prep.close_stats.clone(), seconds: prep.seconds })
    } else {
        None
    };
    let (l, r, w) = quad_remesh_chain(high, prep, budgets, p, backend)?;
    match again {
        Some(prep2) if r.extract_inverted => {
            let mut p2 = p.clone();
            p2.extract.oriented_projection = true;
            let (l2, mut r2, w2) = quad_remesh_chain(high, prep2, budgets, &p2, backend)?;
            r2.oriented_auto = true;
            Ok((l2, r2, w2))
        }
        _ => Ok((l, r, w)),
    }
}

/// The LOD chain proper: `budgets` non-increasing (`quad_remesh_prepared` sorts them).
fn quad_remesh_chain(high: &TriMesh, prep: PreparedWork, budgets: &[usize], p: &QuadParams, backend: &dyn QuadBackend) -> crate::Result<(Vec<PolyMesh>, QuadReport, TriMesh)> {
    debug_assert!(budgets.windows(2).all(|w| w[0] >= w[1]));
    let t0 = std::time::Instant::now();
    let p_orig = p;
    if budgets.is_empty() {
        return Err(crate::Error::Invalid("no budgets".into()));
    }
    let mut rep = QuadReport { mode: Some(p.mode), backend: backend.name().into(), high_faces: high.n_faces(), ..Default::default() };
    let PreparedWork { work, closed, predecimate_faces, work_stats, close_stats, seconds: prep_s } = prep;
    rep.predecimate_faces = predecimate_faces;
    rep.work = work_stats;
    rep.close = close_stats;
    rep.work_faces = work.n_faces();
    rep.seconds_work = prep_s + t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let feature_angle = p.guides.as_ref().and_then(|g| g.features.as_ref()).and_then(|f| f.sharp_angle_deg).unwrap_or(p.feature_angle);
    let use_ext_field = p.guides.is_none()
        && p.external_field.as_ref().is_some_and(|ef| ef.dirs.len() == work.n_faces());
    crate::progress::stage("features");
    let fs = if use_ext_field {
        if let Some(ext_fs) = p.external_field.as_ref().and_then(|ef| ef.features.as_ref()) {
            ext_fs.clone()
        } else {
            let fs0 = crate::detect_features(&work, feature_angle);
            if p.thin_rounds > 0 && p.field.cluster_hops > 0 { crate::features::thin_bands(&work, &fs0, p.field.cluster_hops, p.thin_min_edges, p.thin_rounds).0 } else { fs0 }
        }
    } else {
        let fs0 = crate::detect_features(&work, feature_angle);
        if p.thin_rounds > 0 && p.field.cluster_hops > 0 { crate::features::thin_bands(&work, &fs0, p.field.cluster_hops, p.thin_min_edges, p.thin_rounds).0 } else { fs0 }
    };
    let s0 = (work.area() / (budgets[0] as f64 * (1.0 + p.overshoot) / 2.0)).sqrt();
    let n_before = fs.edges.len();
    let mut fs = filter_features_by_extent(&work, &fs, p.feature_min_extent_rel * s0);
    rep.feature_edges_small_dropped = n_before - fs.edges.len();
    if p.ridge_angle > 0.0 && p.ridge_angle < p.feature_angle {
        let (loops, edges) = ridge_loops(&work, &fs, p.ridge_angle, p.field.cluster_hops, p.thin_min_edges, p.thin_rounds, p.ridge_min_extent_rel * s0);
        rep.ridge_loops = loops;
        rep.ridge_edges = edges.len();
        fs.edges.extend(edges);
        fs.classify(work.n_verts());
    }
    // M4 guides: exact lines -> edge paths on the working copy (feature edges: hard field constraint + crease snaps);
    // the mirror plane's boundary -> feature edges; flow strokes / soft loops / poles -> the field
    let plane = p.mirror_plane;
    let mut gpaths: Vec<guided::GPath> = Vec::new();
    let mut grep: Option<guided::GuideRunReport> = None;
    let mut field_g: Option<crate::Guides> = None;
    let mut protect = vec![false; work.n_verts()];
    let mut guide_edges: Vec<(u32, u32)> = Vec::new();
    if let Some(g) = p.guides.as_ref() {
        let wb = Bvh::from_mesh(&work);
        gpaths = guided::prepare(&work, &wb, g, plane, s0, &p.guide);
        let (fe, failed) = guided::work_feature_edges(&work, &gpaths, &p.guide);
        let mut gr = guided::GuideRunReport {
            paths: gpaths.iter().map(|x| (x.id.clone(), x.kind, x.closed, x.pts.len())).collect(),
            work_feature_edges: fe.len(),
            work_paths_failed: failed,
            plane,
            s0,
            ..Default::default()
        };
        // the mirror plane's boundary: features for the field and the snaps
        if plane.is_some() {
            let be = guided::boundary_edges_tri(&work);
            gr.plane_boundary_edges = be.len();
            for &(a, b) in &be {
                protect[a as usize] = true;
                protect[b as usize] = true;
            }
            fs.edges.extend(be);
            fs.classify(work.n_verts());
        }
        // the guides' edge paths on the working copy zigzag: they feed the lattice snaps (with the guide's own tangent),
        // the field takes the guide lines' smooth directions (field_guides, hard)
        guide_edges = fe;
        field_g = Some(guided::field_guides(g, &gpaths, plane, p.field.stroke_hard_weight));
        grep = Some(gr);
    }
    let mut pg = p.clone();
    pg.guide.extra_loop_spacing_abs = p.guide.extra_loop_spacing_rel * s0;
    pg.guide.lod0_edge_abs = s0;
    // FYM-Q8 opt-in (`extract.oriented_closed`): on a closed, consistently wound working copy the lattice points are
    // projected onto their own sheet (FYM-Q7's oriented projection) from the start
    if pg.extract.oriented_closed && !pg.extract.oriented_projection && pg.integer_solver == IntegerSolver::Greedy && tri_boundary_edges(&work) == 0 && has_consistent_winding(&work) {
        pg.extract.oriented_projection = true;
        rep.oriented_auto = true;
    }
    let p = &pg;
    rep.feature_edges = fs.edges.len();
    crate::progress::stage("field");
    let dirs = if use_ext_field {
        p.external_field.as_ref().unwrap().dirs.clone()
    } else {
        let (cf, frep) = crate::field::cross_field(&work, &fs, field_g.as_ref(), &p.field)?;
        rep.field = Some(frep);
        cf.directions()
    };
    let fs_snap = if guide_edges.is_empty() {
        fs.clone()
    } else {
        let mut f = fs.clone();
        f.edges.extend(guide_edges.iter().copied());
        f.classify(work.n_verts());
        f
    };
    let mut snap0 = feature_snaps(&work, &fs_snap);
    if !guide_edges.is_empty() {
        let idx: Vec<guided::PathIndex> = gpaths.iter().filter(|g| g.kind.exact()).map(guided::PathIndex::new).collect();
        let mut on_guide = vec![false; work.n_verts()];
        for &(a, b) in &guide_edges {
            on_guide[a as usize] = true;
            on_guide[b as usize] = true;
        }
        for v in 0..work.n_verts() {
            if !on_guide[v] {
                continue;
            }
            protect[v] = true;
            if let Snap::Line(_) = snap0[v] {
                let best = idx.iter().map(|pi| pi.tangent(work.positions[v])).min_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((t, _)) = best {
                    snap0[v] = Snap::Line(t);
                }
            }
        }
    }
    let mut snap = snap0.clone();
    rep.snaps_parallel_dropped = suppress_parallel_snaps(&work, &fs_snap, &mut snap, p.parallel_snap_rel * s0);
    // guide lines keep their snaps (a parallel crease next to a guide loop does not take it away)
    for v in 0..work.n_verts() {
        if protect[v] {
            snap[v] = snap0[v];
        }
    }
    if let Some(gr) = grep.as_mut() {
        gr.snaps_dropped_near_guides = guided::suppress_snaps_near_guides(&work, &mut snap, &protect, &gpaths, p.parallel_snap_rel * s0);
    }
    rep.snaps_line = snap.iter().filter(|s| matches!(s, Snap::Line(_))).count();
    rep.snaps_point = snap.iter().filter(|s| matches!(s, Snap::Point)).count();
    rep.seconds_field = t1.elapsed().as_secs_f64();
    let mut tim = QuadTiming { work: rep.seconds_work, field: rep.seconds_field, ..Default::default() };
    let t2 = std::time::Instant::now();
    let work_bvh = Bvh::from_mesh(&work);
    // M4 gate: how closely the cross field follows the flow strokes
    if let Some(gr) = grep.as_mut() {
        gr.field_flow = gpaths.iter().filter(|g| g.kind == guided::PathKind::Flow).map(|g| guided::field_alignment(&work, &work_bvh, &dirs, g)).collect();
        let ns: usize = gr.field_flow.iter().filter(|a| a.samples > 0).map(|a| a.samples).sum();
        if ns > 0 {
            gr.field_flow_mean_deg = Some(gr.field_flow.iter().filter(|a| a.samples > 0).map(|a| a.mean_deg * a.samples as f64).sum::<f64>() / ns as f64);
        }
    }
    let area = work.area();
    // adaptive sizing: per-vertex density d (spacing s / d); the cell count grows by sum(a d^2) / sum(a)
    let (dens, sst) = sizing::density(&work, &work_bvh, &snap, (area / (budgets[0] as f64 / 2.0)).sqrt(), &p.sizing);
    let cell_factor = sst.cell_factor.max(1e-6);
    rep.sizing = Some(sst);
    let work_consistent = has_consistent_winding(&work);
    let mut pa = p.clone();
    if pa.extract.oriented_projection && pa.integer_solver == IntegerSolver::Greedy && !work_consistent {
        pa.extract.oriented_projection = false;
    }
    pa.extract.seam = p.mirror_plane;
    pa.sizing_rel = if p.sizing.enabled { Some(dens.iter().map(|d| 1.0 / d).collect()) } else { None };
    if p.guide.align_integer {
        pa.guide_work_edges = guide_edges.clone();
    }
    let mut cell_mult = if p.sizing.enabled { cell_factor } else { 1.0 };
    // M4: the guides' density regions scale route A's lattice spacing
    if let (Some(g), true) = (p.guides.as_ref(), p.guide.density) {
        if !g.density.is_empty() {
            let (rel, gcf) = guided::density_rel(&work, g);
            pa.sizing_rel = Some(match pa.sizing_rel.take() {
                Some(r) => r.iter().zip(&rel).map(|(a, b)| a * b).collect(),
                None => rel,
            });
            cell_mult *= gcf;
            if let Some(gr) = grep.as_mut() {
                gr.density_cell_factor = Some(gcf);
            }
        }
    }
    let p = &pa;
    tim.sizing = t2.elapsed().as_secs_f64();
    // a ladder of lattice spacings (relative to the spacing whose cell count equals the budget): the rigid lattice
    // gets domain walls wherever creases sit at no whole multiple of the spacing, so the cleanest rung (highest quad
    // share of the raw extraction) at or above the budget wins; ring collapse then lands on the budget
    let s_exact = (area * cell_mult / (budgets[0] as f64 / 2.0)).sqrt();
    let mut best: Option<(f64, PolyMesh, Vec<u8>, BackendReport)> = None;
    let mut best_key = (false, f64::NEG_INFINITY);
    // FYM-P2: the rungs are independent (each reads only the work mesh, its BVH, the field and the snaps), so they run
    // in parallel; the selection below folds them in ladder order exactly as the serial loop did (byte-identical).
    // FYM-P1: one rung = position field + integer lattice + raw extraction at one spacing (ticks: ladder_extract)
    crate::progress::stage("integer");
    let rungs = ladder_extract(backend, &work, &work_bvh, &dirs, &snap, s_exact, p, ladder_parallel());
    for (s, secs, (pm, flags, br)) in rungs {
        tim.rungs.push(rung_timing(s, secs, &br));
        let t = pm.tri_count();
        rep.scale_search.push((s, t));
        let qs = pm.n_quads() as f64 / (pm.faces.len().max(1)) as f64;
        // in the window [0.98, ladder_window] x budget: the highest quad share; else the run closest above the window
        // start (or the largest below it)
        let b0 = budgets[0] as f64;
        let tf = t as f64;
        let inw = tf >= 0.98 * b0 && tf <= p.ladder_window * b0;
        // M4: with exact guide lines, the rung whose lattice already follows them wins inside the window
        let exact = p.guides.is_some() && gpaths.iter().any(|g| g.kind.exact()) && inw;
        let (gcost, gap) = if exact {
            let (c, trial) = guided::imprint_trial(&pm, &gpaths, plane, &p.guide);
            let gap = if p.guide.ladder_gap_weight > 0.0 { guided::work_gap(&work, &trial, s0) } else { 0.0 };
            (c, gap)
        } else {
            (0.0, 0.0)
        };
        if let Some(gr) = grep.as_mut() {
            gr.rung_imprint_cost.push((s, gcost));
            if exact && p.guide.ladder_gap_weight > 0.0 {
                gr.rung_gap.push((s, gap));
            }
        }
        let gc = if p.guide.ladder_gcost_cap >= 0.0 { gcost.min(p.guide.ladder_gcost_cap) } else { gcost };
        let key = if p.ladder_closest && !exact {
            (true, -(if tf >= b0 { 3.0 * (tf - b0) / b0 } else { (b0 - tf) / b0 }))
        } else {
            (inw, if inw { qs - gc - p.guide.ladder_gap_weight * gap } else if tf >= 0.98 * b0 { -tf } else { tf - 1e9 })
        };
        if best.is_none() || key.0 && !best_key.0 || (key.0 == best_key.0 && key.1 > best_key.1) {
            best_key = key;
            best = Some((s, pm, flags, br));
        }
    }
    let (_, mut pm, mut flags, br) = best.unwrap();
    if p.timing {
        if let Some(f) = br.flow.as_ref() {
            tim.stages.extend(f.stages.iter().cloned());
        }
        tim.stages.push(StageQuality::of("extract", &pm));
    }
    if pm.faces.is_empty() {
        // every scale of the ladder left no valid face (a pillow or a zero-area face is dropped, never emitted)
        return Err(empty_lod_error(budgets[0]));
    }
    rep.extraction = br;
    rep.extract_check = pm.check();
    // FYM-Q8 (defect A): a closed, outward working copy whose extraction is inside-out. Cause: with the nearest-point
    // projection a wall thinner than the quad spacing is crossed; the untangle moves the outer wall's vertices onto the
    // inner wall and the flip fix collapses the outer wall (t10k-53858-vase at 400 triangles: +14,083 in, -27,529 after
    // the extraction). `quad_remesh_chain_checked` then runs the chain again with the oriented projection
    if !p.extract.oriented_projection && p.integer_solver == IntegerSolver::Greedy && tri_boundary_edges(&work) == 0 {
        rep.extract_inverted = tri_signed_volume(&work) > 0.0 && tri_signed_volume(&pm.triangulate()) < 0.0;
    }
    if let Ok(d) = std::env::var("FYM_DEBUG_DIR") {
        let _ = crate::io::save(&std::path::Path::new(&d).join("extract_tri.glb"), &pm.triangulate());
    }
    tim.ladder = tim.rungs.iter().map(|r| r.total).sum();
    debug_stage("s1_extract", &pm);
    let tc = std::time::Instant::now();
    // FYM-Q7: the greedy extraction's sheet rule also in the cleanup and the LOD untangle; the flow solver keeps its
    // own projections (its outputs stay as before)
    let oriented = p.extract.oriented_projection && p.integer_solver == IntegerSolver::Greedy;
    // FYM-Q7b diagnostic (measurement only; unset = the default path): `FYM_DEBUG_Q7B_OFF` = comma list of `relax`
    // (cleanup relaxation on the nearest point) and `lodfold` (LOD fold guard on the nearest face)
    let q7b_off = std::env::var("FYM_DEBUG_Q7B_OFF").unwrap_or_default();
    let oriented_lod = oriented && !q7b_off.split(',').any(|x| x == "lodfold");
    rep.cleanup = cleanup::cleanup_with(&mut pm, &mut flags, &work_bvh, p.relax_iters, oriented && !q7b_off.split(',').any(|x| x == "relax"));
    tim.cleanup = tc.elapsed().as_secs_f64();
    let tc = std::time::Instant::now();
    rep.caps = Some(caps::layout_caps(&mut pm, &mut flags, &work_bvh, &p.caps));
    tim.caps = tc.elapsed().as_secs_f64();
    if p.timing {
        tim.stages.push(StageQuality::of("cleanup", &pm));
    }
    debug_stage("s2_cleanup", &pm);
    crate::progress::stage("extract");
    // M4: imprint the exact lines into the extraction; locks for the LOD chain
    let locks = if p.guides.is_some() { Some(guided::Locks::with_crossings(&gpaths, plane, 1e-7 * high.bbox_diag().max(work.bbox_diag()), &p.guide.crossing_points, s0)) } else { None };
    if let Some(gr) = grep.as_mut() {
        if p.guide.imprint {
            gr.imprint_extract = guided::imprint(&mut pm, &gpaths, plane, Some((&work_bvh, &work)), &p.guide);
        } else if let Some(pl) = plane {
            guided::project_plane_boundary(&mut pm, &pl);
        }
    }
    debug_stage("s3_imprint", &pm);
    rep.seconds_extract = t2.elapsed().as_secs_f64();
    // LOD chain: ring collapse to each budget, then refit to the HIGH
    // with closed handles the closed surface is the shape the LODs follow (flip reference, untangle); the refit pulls
    // to the HIGH where the closed surface follows it and to the closed surface over the filled gaps
    let tc = std::time::Instant::now();
    let refm: &TriMesh = closed.as_ref().unwrap_or(high);
    let orient_outward = !crate::watertight::has_exposed_negative_component(refm);
    let oriented_ref = oriented && (closed.is_some() || has_consistent_winding(refm));
    let high_bvh = Bvh::from_mesh(refm);
    let high_diag = high.bbox_diag();
    let mut samples = if !p.refit_enabled {
        Vec::new()
    } else if let (Some(c), Some(cst)) = (closed.as_ref(), rep.close.as_ref()) {
        let (s, kept, added) = closed_refit_samples(high, c, p.close.project_cells * cst.cell, &p.refit);
        rep.refit_samples_high_kept = kept;
        rep.refit_samples_closed_added = added;
        s
    } else {
        refit::sample_surface(high, p.refit.samples, p.refit.seed)
    };
    // reference crease lines for the crease lock: the working copy's (filtered) feature edges
    let fe: Vec<(u32, u32)> = { let mut v: Vec<(u32, u32)> = fs.edges.iter().copied().collect(); v.sort_unstable(); v };
    let mut creases = if p.refit.crease_weight > 0.0 { refit::crease_samples(&work, &fe, s0 / 8.0) } else { Vec::new() };
    // FYM-FIX256: with a mirror plane the mesh being fitted is the positive half; the far half of the HIGH would pull
    // it into the volume
    if let Some(pl) = p.mirror_plane {
        samples.retain(|&(q, _)| pl.d(q) >= 0.0);
        creases.retain(|&(q, _)| pl.d(q) >= 0.0);
    }
    rep.crease_samples = creases.len();
    tim.lod_setup = tc.elapsed().as_secs_f64();
    let mut out = Vec::new();
    let mut cur = pm;
    let lock_tol = 1e-7 * high.bbox_diag().max(work.bbox_diag());
    let work_area = work.area();
    let work_closed = p.integer_solver == IntegerSolver::Flow && tri_boundary_edges(&work) == 0;
    let mut released: Vec<String> = Vec::new();
    crate::progress::stage("lod_reduce");
    for (k, &b) in budgets.iter().enumerate() {
        crate::progress::tick(k, budgets.len());
        // M4 rework-2 item 1: exact loops released on this LOD (keep_at_lod, lock share) are no longer locked, imprinted
        // or required from here on
        let (rel_k, sh0, sh1) = match p.guides.as_ref() {
            Some(g) if locks.is_some() => guided::released_at(&gpaths, g, k, b, work_area, &released, &p.guide),
            _ => (Vec::new(), 0.0, 0.0),
        };
        released = rel_k;
        let gpaths_k: Vec<guided::GPath> = gpaths
            .iter()
            .map(|g| if released.contains(&g.id) { guided::GPath { kind: if g.kind == guided::PathKind::ExtraExact { guided::PathKind::ExtraSoft } else { guided::PathKind::SoftLoop }, ..g.clone() } } else { g.clone() })
            .collect();
        let locks_k = if released.is_empty() { None } else { locks.as_ref().map(|_| guided::Locks::with_crossings(&gpaths_k, plane, lock_tol, &p.guide.crossing_points, s0)) };
        let locks_ref: Option<&guided::Locks> = locks_k.as_ref().or(locks.as_ref());
        let lock_of_k = |q: V3| locks_ref.and_then(|l| l.id(q));
        let lock_fn: Option<lod::LockFn> = if locks_ref.is_some() && p.guide.lock { Some(&lock_of_k) } else { None };
        let gpaths: &[guided::GPath] = &gpaths_k;
        let locks = locks_ref;
        let tl = std::time::Instant::now();
        let mut lt = LodTiming { lod: k, ..Default::default() };
        let def_in = poly::defects(&cur);
        let rim_deg = if p.guides.is_some() { p.guide.rim_guard_deg } else { 0.0 };
        // FYM-Q7b: the ring / diagonal collapses' fold guard on the face's own sheet (the extraction's rule)
        let (mut l, lst) = lod::reduce_sheet(&cur, b, &work_bvh, &work, lock_fn, rim_deg, oriented_lod);
        let mut lg = locks.as_ref().map(|_| guided::LodGuides { rings_refused_lock: lst.refused_lock, released: released.clone(), lock_share: (sh0, sh1), ..Default::default() });
        let mut doublets = 0;
        let mut walk_by_guard: Vec<usize> = Vec::new();
        if p.lod_doublets {
            let rim = lod::sharp_ids(&l, rim_deg);
            let mut fl: Vec<u8> = l.positions.iter().zip(&rim).map(|(&q, r)| if r.is_some() || lock_fn.map(|f| f(q).is_some()).unwrap_or(false) { 2 } else { 0 }).collect();
            doublets += cleanup::remove_doublets(&mut l, &mut fl);
        }
        let mut lod_poles = None;
        if p.pole_ops && p.guides.is_none() {
            let fixed: Vec<bool> = lod::sharp_ids(&l, p.feature_angle).iter().map(|x| x.is_some()).collect();
            lod_poles = Some(poles::reduce_poles(&mut l, &fixed, Some(&work_bvh), POLE_OPS_PASSES));
            l.compact();
        }
        lt.reduce = tl.elapsed().as_secs_f64();
        if p.timing {
            tim.stages.push(StageQuality::of(&format!("lod{k}_reduce"), &l));
        }
        debug_stage(&format!("s4_lod{k}_reduce"), &l);
        let def_reduce = poly::defects(&l);
        let ptol = 1e-6 * high.bbox_diag();
        let mut probes: Vec<Vec<bool>> = Vec::new();
        if locks.is_some() {
            probes.push(guided::probe(&l, gpaths, ptol));
        }
        let lock_ids = locks.as_ref().map(|lk| lk.ids(&l));
        let pos_before_refit = l.positions.clone();
        let tx = std::time::Instant::now();
        let rf = if p.refit_enabled { Some(refit::refit_creases(&mut l, &samples, &creases, &p.refit)) } else { None };
        lt.refit = tx.elapsed().as_secs_f64();
        if let (Some(lk), Some(ids)) = (locks.as_ref(), lock_ids.as_ref()) {
            lk.reproject(&mut l, ids, &pos_before_refit);
            probes.push(guided::probe(&l, gpaths, ptol));
            if let Some(g) = lg.as_mut() {
                g.locked_vertices = ids.iter().filter(|x| x.is_some()).count();
            }
        }
        // the chain stays on the strip-ended mesh (rings end at triangles); each output LOD then pairs its leftover
        // triangles through quad strips (vertices do not move). A LOD that fell back to triangles is not carried on.
        let carry = !(p.chain_skips_fallback && lst.tri_fallback);
        let walk_len = if p.mode == QuadMode::Quad { 64 } else { p.walk_len_dominant };
        let tx = std::time::Instant::now();
        let (inv_before, inv_after) = cleanup::untangle_against_with(&mut l, &high_bvh, refm, p.untangle_high_iters, oriented_ref);
        let mut nm_removed = 0;
        if lst.tri_fallback || poly::defects(&l) > poly::defects(&cur) {
            nm_removed = cleanup::repair_nonmanifold(&mut l);
        }
        let weld_guard = weld_guard_at(p.weld_guard, high_diag);
        let short_merged = cleanup::collapse_short_edges(&mut l, weld_guard.max(1e-5 * high_diag));
        let separated = cleanup::separate_coincident(&mut l, weld_guard);
        let mut flow_repaired = 0;
        if p.integer_solver == IntegerSolver::Flow {
            let _ = pos_solve::untangle_negative_sj(&mut l, &high_bvh, refm, 16);
            // the untangle can leave coincident vertices: merge them, drop what is still degenerate or duplicated
            let (d, u) = flow_extract::repair_degenerate_faces(&mut l, weld_guard.max(1e-5 * high_diag));
            flow_repaired += d + u;
        }
        lt.untangle_repair = tx.elapsed().as_secs_f64();
        // the untangle / short-edge / separation steps move vertices: locked ones go back on their line (same vertex
        // set: the ids still apply; otherwise the mid imprint below puts the lines back)
        if let (Some(lk), Some(ids)) = (locks.as_ref(), lock_ids.as_ref()) {
            if l.positions.len() == ids.len() {
                lk.reproject(&mut l, ids, &pos_before_refit);
            }
        }
        if locks.is_some() {
            probes.push(guided::probe(&l, gpaths, ptol));
            let ids: Vec<String> = gpaths.iter().filter(|g| g.kind.exact()).map(|g| g.id.clone()).collect();
            if let Some(g) = lg.as_mut() {
                g.exists_probe = ids.into_iter().enumerate().map(|(i, id)| (id, probes.iter().map(|pr| pr[i]).collect())).collect();
            }
        }
        if let Some(g) = lg.as_mut() {
            if p.guide.imprint {
                g.imprint_mid = guided::imprint(&mut l, gpaths, plane, Some((&work_bvh, &work)), &p.guide);
            }
        }
        // FYM-FIX261: the refit's least squares pushes vertices of large irregular faces off the surface, and a seam
        // vertex that a step above slid off the plane was projected back into the volume: both go back onto the surface
        if let Some(pl) = p.mirror_plane {
            guided::keep_half_on_surface(&mut l, &pl, &high_bvh, high);
        }
        // FYM-FIX332: on a part with very few faces the refit's least squares pushes vertices far off the surface, past
        // the input's bounds: those are held at the box plus `BOX_SLACK_REL` of its diagonal (`clamp_to_box`)
        let box_clamped = cleanup::clamp_to_box(&mut l, high, BOX_SLACK_REL * high_diag);
        debug_stage(&format!("s5_lod{k}_refit"), &l);
        if carry {
            cur = l.clone();
        }
        let def_refit = poly::defects(&l);
        let tx = std::time::Instant::now();
        let (mut wp, mut wf) = (0, 0);
        // M4: the walk keeps the guide lines' edges (both ends locked to the same line)
        let lid: Vec<Option<u32>> = if lock_fn.is_some() { l.positions.iter().map(|&q| lock_fn.and_then(|f| f(q))).collect() } else { Vec::new() };
        let keep_edge = if lock_fn.is_some() { Some(|a: u32, b: u32| matches!((lid[a as usize], lid[b as usize]), (Some(x), Some(y)) if guided::same_line(x, y))) } else { None };
        if walk_len > 0 {
            let guards: Vec<Option<cleanup::WalkGuard>> = if p.walk_guards.is_empty() { vec![None] } else { p.walk_guards.iter().map(|g| Some(*g)).collect() };
            for g in guards {
                let (a, b) = cleanup::pair_by_walk_keep(&mut l, walk_len, g, keep_edge.as_ref().map(|f| f as &dyn Fn(u32, u32) -> bool));
                wp += a;
                wf = b;
                walk_by_guard.push(a);
            }
        }
        if p.lod_doublets && wp > 0 {
            let mut fl: Vec<u8> = l.positions.iter().map(|&q| if lock_fn.map(|f| f(q).is_some()).unwrap_or(false) { 2 } else { 0 }).collect();
            doublets += cleanup::remove_doublets(&mut l, &mut fl);
        }
        // a quad whose two diagonals are both mesh edges cannot be triangulated without a duplicate edge
        let split_dd = cleanup::split_double_diagonal_quads(&mut l);
        if let Some(g) = lg.as_mut() {
            if p.guide.imprint {
                g.imprint_final = guided::imprint(&mut l, gpaths, plane, Some((&work_bvh, &work)), &p.guide);
                l.compact();
            }
            if let Some(pl) = plane {
                let (a, b) = guided::project_plane_boundary(&mut l, &pl);
                g.plane_projected = a;
                g.plane_left_off = b;
            }
        }
        let mut lod_holes = flow_extract::HoleFallback::default();
        if p.integer_solver == IntegerSolver::Flow {
            let (d, u) = flow_extract::repair_degenerate_faces(&mut l, 0.0);
            flow_repaired += d + u;
            let has_unused = {
                let mut used = vec![false; l.positions.len()];
                for f in &l.faces {
                    for &v in f {
                        used[v as usize] = true;
                    }
                }
                used.contains(&false)
            };
            if flow_repaired > 0 || has_unused {
                l.compact();
            }
            // FYM-Q3: a closed working copy never gives a torn flow LOD (the reduce / repairs above can drop faces)
            if work_closed && p.flow.fill_holes {
                let (mut sq, mut sf) = (Vec::new(), Vec::new());
                lod_holes = flow_extract::close_holes_fallback(&mut l, &mut sq, &mut sf, &std::collections::HashSet::new(), &work_bvh);
                let mut empty_bnd = std::collections::HashSet::new();
                let pinches = flow_extract::split_pinch_vertices_preserving_components(&mut l, &mut sq, &mut sf, &mut empty_bnd, false);
                if lod_holes.closed() > 0 || pinches > 0 {
                    l.compact();
                }
            }
        }
        if orient_outward {
            let _ = poly::orient_exposed_inverted_components(&mut l);
        }
        lt.walk = tx.elapsed().as_secs_f64();
        debug_stage(&format!("s6_lod{k}_final"), &l);
        // FYM-FIX302: the reduction / repairs can remove the last face; an empty LOD is never written
        if l.faces.is_empty() {
            return Err(empty_lod_error(b));
        }
        let tx = std::time::Instant::now();
        let (val, irr) = valence_stats(&l);
        let chk = l.check();
        let lr = LodReport {
            lod: k,
            budget: b,
            tris: l.tri_count(),
            quads: chk.quads,
            tri_faces: chk.tris,
            quad_share: chk.quad_share,
            budget_ratio: l.tri_count() as f64 / b as f64,
            flipped_vs_high: flipped_against(&l, &high_bvh, refm),
            valence: val,
            irregular_share: irr,
            tri_fallback: lst.tri_fallback || (p.mode == QuadMode::Quad && chk.tris > 0),
            check: chk,
            reduce: lst,
            defects_in_reduce_refit: [def_in, def_reduce, def_refit],
            inverted_before_untangle: inv_before,
            inverted_after_untangle: inv_after,
            nonmanifold_faces_removed: nm_removed,
            flow_faces_repaired: flow_repaired,
            flow_holes_closed: lod_holes.closed(),
            flow_holes_left: lod_holes.left,
            pole_ops: lod_poles,
            short_edges_merged: short_merged,
            coincident_separated: separated,
            walk_pairs: wp,
            walk_failed: wf,
            walk_pairs_by_guard: walk_by_guard,
            doublets,
            box_clamped,
            double_diagonal_split: split_dd,
            carried: carry,
            refit: rf,
            guides: lg,
            budget_miss: None,
        };
        lt.report = tx.elapsed().as_secs_f64();
        if p.timing {
            tim.stages.push(StageQuality::of(&format!("lod{k}_final"), &l));
        }
        lt.total = tl.elapsed().as_secs_f64();
        tim.lods.push(lt);
        rep.lods.push(lr);
        out.push(l);
    }
    // FYM-Q3v closed-manifold invariant: if a flow LOD on a closed edge-manifold working mesh still has open
    // boundary edges or topological defects (e.g. fill_holes disabled or an unclosable hole), fall back to the
    // greedy solver for this run rather than emitting a torn mesh with exit 0.
    if p_orig.integer_solver == IntegerSolver::Flow
        && tri_is_closed_edge_manifold(&work)
        && out.iter().any(|l| l.check().boundary_edges > 0 || !poly::is_valid(l))
    {
        let mut pg = p_orig.clone();
        pg.integer_solver = IntegerSolver::Greedy;
        let (g_out, mut g_rep, g_work) = quad_remesh_prepared(
            high,
            PreparedWork {
                work,
                closed,
                predecimate_faces,
                work_stats: rep.work.clone(),
                close_stats: rep.close.clone(),
                seconds: prep_s,
            },
            budgets,
            &pg,
            backend,
        )?;
        if g_out.iter().any(|gl| gl.check().boundary_edges > 0 || !poly::is_valid(gl)) {
            return Err(crate::Error::Invalid(
                "quad: closed manifold input left boundary edges or non-manifold defects under both flow and greedy solvers".into(),
            ));
        }
        let mut fstats = rep.extraction.flow.take().unwrap_or_default();
        fstats.tear_fallback = true;
        g_rep.extraction.flow = Some(fstats);
        for (glr, flr) in g_rep.lods.iter_mut().zip(&rep.lods) {
            glr.flow_holes_closed = flr.flow_holes_closed;
            glr.flow_holes_left = flr.flow_holes_left;
        }
        g_rep.seconds_total = prep_s + t0.elapsed().as_secs_f64();
        if let Some(gt) = g_rep.timing.as_mut() {
            gt.total = g_rep.seconds_total;
        }
        return Ok((g_out, g_rep, g_work));
    }
    rep.guides = grep;
    rep.seconds_total = prep_s + t0.elapsed().as_secs_f64();
    if p.timing {
        tim.total = rep.seconds_total;
        rep.timing = Some(tim);
    }
    Ok((out, rep, work))
}
