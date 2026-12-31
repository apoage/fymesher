//! Crease-aware QEM pre-decimation (Garland & Heckbert 1997, "Surface Simplification Using Quadric Error
//! Metrics"; implemented from the paper). Brings a cleaned multi-million-triangle HIGH down to a working copy
//! the isotropic remesher can handle quickly, keeping its silhouette and its sharp creases:
//! - per-vertex quadrics from the face planes (area-weighted);
//! - boundary edges and crease edges (dihedral above `crease_deg`) add constraint planes through the edge,
//!   perpendicular to the face, weighted by `crease_weight` (the paper's boundary-preservation trick, applied
//!   to creases too);
//! - edge collapses in a priority queue (lazy deletion by per-vertex version stamps; ties by edge key, except that
//!   candidates of cost exactly 0 (exactly flat regions) pop shortest edge first, then by edge key, when
//!   `zero_ties_by_length` is set and the input has at least `ZERO_TIE_MIN_FACES` faces (FYM-D3): deterministic),
//!   optimal position from the 3x3 solve with the endpoints / midpoint as fallbacks;
//! - a collapse is refused when it breaks the link condition, flips or nearly degenerates a face, or would make
//!   a boundary vertex leave its boundary.
//!
//! Input: an edge-manifold, consistently oriented mesh (the clean stage's guarantee); boundaries are fine.

use crate::decimate_controls::{ControlReport, Ctl, DecimateControls};
use crate::edges::EdgeTable;
use crate::math::*;
use crate::mesh::TriMesh;
use serde::Serialize;
use std::cmp::Ordering;

mod folds;
pub use folds::visible_backface_share;

#[derive(Clone, Debug)]
pub struct DecimateParams {
    /// FYM-FIX303: fill [`DecimateDetail::volume`] (a report; the output is the same either way).
    pub report_volume: bool,
    /// Opt in to a sampled visible back-face guard during late QEM and recovery.
    pub guard_folds: bool,
    /// FYM-FIX319 / FIX333 / FIX345 (default `None` = off): no collapse takes the signed volume of a closed, not flat
    /// vertex-connected component (with its own input sign) below this fraction of its start. The first collapse that
    /// would freezes that component (no more collapses in it); the others go on. Open and flat components are not bound;
    /// [`DecimateStats::volume_parts`] counts them, [`DecimateStats::volume_floor`] says when frozen components kept the
    /// run above its budget.
    pub volume_floor: Option<f64>,
    /// FYM-FIX333: for a mesh that already lost volume before this run (the pre-pass): per face, this mesh's volume /
    /// the original volume of the face's component. The bound and the reported ratios are then against the original.
    pub volume_scale: Option<Vec<f64>>,
    pub target_faces: usize,
    /// Dihedral angle above which an edge is a crease (gets constraint planes).
    pub crease_deg: f64,
    /// Weight of boundary / crease constraint planes relative to face planes.
    pub crease_weight: f64,
    /// Refuse a collapse that turns any face's normal by more than this (degrees).
    pub max_normal_turn_deg: f64,
    /// rework-1 (V-FYMESHER-M2 MUST (M1)): when set, only these edges (sorted vertex pairs, e.g. the clean feature
    /// chains of `field::split_clusters`) get crease planes, not every edge above `crease_deg`: a voxel-sealed
    /// crevice or pimple has edges above 35 deg too, and weight-100 planes on them locked the folds and cones into
    /// the working copy. Boundary edges keep their planes either way.
    pub crease_edges: Option<std::collections::HashSet<(u32, u32)>>,
    /// rework-1: edges shorter than this collapse first (priority below every QEM cost, shortest first; same guards),
    /// so sub-scale crumple (1-5 mm faces of a sealed chime at a 15k working copy) cannot survive. 0 = off.
    pub min_edge: f64,
    /// rework-1: refuse a collapse that leaves a face with an angle below this (degrees). 0 = off (M1 behaviour).
    pub min_angle_deg: f64,
    /// rework-2 (V-FYMESHER-M2.2 MUST (M2)): when set, the short-edge priority (`min_edge`) applies only to edges with
    /// an end in this per-vertex zone (the crevice / fold zones of the input); a collapse merges the two ends' flags.
    /// Elsewhere QEM keeps its own order (rework-1 forced 98 % of the collapses: the rims' creases moved).
    pub min_edge_zone: Option<Vec<bool>>,
    /// FYM-L5a: optional per-face quadric weight (`len == m.n_faces()`, each finite and `>= 0.0`), scaling face `f`'s
    /// plane quadric (and its per-face boundary / crease constraint plane). `None` = unweighted (byte-identical to main).
    pub face_weights: Option<Vec<f32>>,
    /// FYM-L5a: optional per-vertex lock mask (`len == m.n_verts()`). A locked vertex is never moved and never removed.
    /// `None` = no locked vertices (byte-identical to main).
    pub locked: Option<Vec<bool>>,
    /// FYM-D1: enable staged stall recovery when strict pass-1 QEM stops above `target_faces`.
    /// `false` (default) keeps the exact legacy / L5a path byte-identical to main.
    pub stall_recovery: bool,
    /// FYM-D1: maximum allowed face-normal turn (degrees, `0..=180`, default `89.0`) during stall-recovery passes 2-3
    /// (prevents normal inversion while letting coarse bevels / cylinders simplify past 60 deg).
    pub stall_max_normal_turn_deg: f64,
    /// FYM-D1: allow Garland-Heckbert (1997) / Popovic-Hoppe (1997) topology-simplifying contractions (closing small
    /// 3-edge holes, pinching narrow handles / vents, collapsing non-manifold edges) in stall-recovery pass 3+ if
    /// manifold-preserving pass 2 still stalls above `target_faces`. Only active when `stall_recovery == true`.
    pub stall_allow_topology_change: bool,
    /// FYM-X2: native collapse controls (locked vertices, per-edge cost multipliers, protected curves; see
    /// [`crate::decimate_controls`]). Vertex ids index `m` as passed in. `None` = byte-identical to main.
    pub controls: Option<DecimateControls>,
    /// FYM-E1: stop the strict QEM loop when it starts destroying the shape (see [`StallGuard`]). `None` (default)
    /// = byte-identical to main; `decimate.qem` with `--attributes` turns it on by default.
    pub stall_guard: Option<StallGuard>,
    /// FYM-WT1 (the WATERTIGHT RULE): in the topology-changing stall-recovery passes (2-3), a mesh that is closed when
    /// the pass starts stays closed: a collapse that would leave an edge with one or 3+ live faces, or two faces wound
    /// the same way, is refused (`recovery_refusals.opens_closed`) and the mesh stops above its budget instead
    /// (default `true`; an open mesh is not guarded).
    pub stall_keep_closed: bool,
    /// FYM-D3: `true` = on inputs of at least [`ZERO_TIE_MIN_FACES`] faces, candidates of cost exactly 0 (exactly flat
    /// regions, where every collapse costs 0) pop shortest edge first, then by edge key, instead of by edge key alone
    /// (which grows one vertex fan over a whole flat region: 22.6 s instead of 0.65 s on a noise-free 200k fandisk).
    /// `fymesher decimate`, the `decimate.qem` step and (FYM-D4) `decimate.qem_vis` and the (unguarded) remesh
    /// pre-decimation set it; `false` (the struct default) = the legacy order, kept after measurement by the quad
    /// pre-decimation and `qem` work copy, the S1b [`working_copy`], the guarded remesh pre-decimation (each failed
    /// the owner's 1 dB rule, docs/status/FYM-D4.md), and by attributes / multipart decimation. The diagnostic
    /// environment variable `FYMESHER_DECIMATE_TIES=key|length` overrides both (legacy / always by length) and is
    /// announced and recorded ([`tie_order_override`]).
    pub zero_ties_by_length: bool,
    /// FYM-DC3 (opt-in, default `false` = byte-identical to main): refuse a collapse whose dropped faces (the edge's own
    /// faces plus the folded / duplicate faces it removes) are every live face of one CLOSED vertex-connected part of
    /// the input (`DecimateDetail::parts`, `refused_empties_part`). FYM-DC3f: from strict pass 1 on (not only in the
    /// recovery), also refuse a placement that loses a closed, not flat part's input volume sign (volumes about a
    /// part-local origin, compensated sums; `refused_inverts_part`), and in the recovery keep every guarded closed part
    /// closed even when an open part disarms the global closure check. The mesh then stops above its budget instead.
    /// Labels come from [`crate::edges::face_components_by_vertex`] once at the start (O(F), one u32 per face); the
    /// checks are O(1) / O(valence) per collapse. Open parts are not guarded; genus change, slivers, self-intersection
    /// and normal inversion of single faces inside a part are not guarded either. The caller's independent output check
    /// is [`check_kept_parts`].
    pub stall_keep_components: bool,
    /// FYM-DC3 (diagnostic, default `false`): compute and report `DecimateDetail::parts` (which stage emptied which closed
    /// part) without guarding anything. Output bytes are unchanged; it only costs the labelling.
    pub stall_track_parts: bool,
    /// FYM-FIX295 (default [`RECOVERY_MIN_VOLUME_RATIO`]; `0.0` = off, the recovery before FIX295): the stall recovery
    /// refuses a placement that takes a closed, not flat component below this fraction of the signed volume it had when
    /// the recovery started. Read only when the recovery runs.
    pub stall_min_volume_ratio: f64,
}

/// FYM-E1: error bound of the QEM loop. The loop stops (`DecimateStats::stopped = "error_bound"`) before an otherwise
/// legal collapse when EITHER
/// (a) for `consecutive` legal collapses in a row, the queue cost exceeds `k` x the median cost of the previous
///     `window` non-trivial accepted collapses, its relative error sqrt(cost / trace(Q)) / bbox diagonal
///     is at least `min_error`, AND more than `refused_share` of the candidates popped over the `window + consecutive`
///     collapses were refused, or
/// (b) `max_error > 0` and its error sqrt(cost / trace(Q)) exceeds `max_error` x bbox diagonal.
/// `cost` is the queue key: the geometric QEM error, plus (attribute paths with `slide`, `uv_weight` or `normal_weight`)
/// the texture / normal quadric terms and the seam penalty, so there the error is an upper bound of the geometric one
/// (FYM-A10, GLM-R11 F2; a geometric-only guard was measured and not kept, see docs/API.md).
/// In staged attribute passes (`seam_mode: "locked"`), only the final pass is guarded so clean staged runs stay
/// byte-identical. The output then has MORE faces than `target_faces`; the stop is reported, never silent.
#[derive(Clone, Debug, PartialEq, Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StallGuard {
    /// Cost jump factor over the running median (`> 1`, finite).
    pub k: f64,
    /// Accepted collapses in the running median / refused-share window (`>= 1`).
    pub window: usize,
    /// Share of refused candidates over the window above which a cost jump stops the loop (`0..1`).
    pub refused_share: f64,
    /// Absolute bound in bbox-diagonal units on one collapse's geometric error; `0` = off.
    pub max_error: f64,
    /// Minimum relative geometric error in bbox-diagonal units for the relative cost-jump guard (`>= 0`; `0` = off).
    pub min_error: f64,
    /// Consecutive legal collapses that must trip the relative cost-jump guard before stopping (`1..=1000`).
    pub consecutive: usize,
    /// FYM-A13 (opt-in, default `false`): a budget is a request: when the bound trips above the budget, REPORT the
    /// point (`DecimateStats::error_bound_passed`: faces, cost, error) and keep collapsing to the budget (or until no
    /// legal collapse is left) instead of stopping there. Not written when off (default bytes).
    #[serde(skip_serializing_if = "is_false")]
    pub until_budget: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// FYM-A13 (`StallGuard::until_budget`): where the error bound tripped before the run went on to the budget.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct ErrorBoundPassed {
    /// Live faces when the bound tripped.
    pub faces: usize,
    /// The queue cost of the collapse that tripped it.
    pub cost: f64,
    /// Its error in bbox-diagonal units (as `stop_error`).
    pub error: f64,
}

impl Default for StallGuard {
    fn default() -> Self {
        StallGuard { k: 4.0, window: 32, refused_share: 0.5, max_error: 0.0, min_error: 1e-3, consecutive: 3, until_budget: false }
    }
}

impl StallGuard {
    /// Range checks (`k > 1` finite or `inf`, `window >= 1`, `refused_share` in `0..1`, `max_error >= 0` finite,
    /// `min_error >= 0` finite, `consecutive` in `1..=1000`).
    pub fn validate(&self, ctx: &str) -> crate::Result<()> {
        let bad = |m: String| Err(crate::Error::Invalid(format!("{ctx}: stall_guard.{m}")));
        if self.k.is_nan() || self.k <= 1.0 {
            return bad(format!("k {} must be > 1", self.k));
        }
        if self.window < 1 || self.window > 1_000_000 {
            return bad(format!("window {} must be in 1..=1000000", self.window));
        }
        if !(self.refused_share.is_finite() && (0.0..1.0).contains(&self.refused_share)) {
            return bad(format!("refused_share {} must be in 0..1", self.refused_share));
        }
        if !(self.max_error.is_finite() && self.max_error >= 0.0) {
            return bad(format!("max_error {} must be finite and >= 0", self.max_error));
        }
        if !(self.min_error.is_finite() && self.min_error >= 0.0) {
            return bad(format!("min_error {} must be finite and >= 0", self.min_error));
        }
        if self.consecutive < 1 || self.consecutive > 1000 {
            return bad(format!("consecutive {} must be in 1..=1000", self.consecutive));
        }
        Ok(())
    }
}

/// FYM-E1: the recipe form of [`StallGuard`]: `true` (the defaults), `false` (off) or an object with any of `k`,
/// `window`, `refused_share`, `max_error`.
#[derive(Clone, Debug, PartialEq, Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum StallGuardSpec {
    /// `true` = [`StallGuard::default`], `false` = off.
    On(bool),
    /// Explicit parameters (missing keys take the defaults).
    Params(StallGuard),
}

impl StallGuardSpec {
    /// The guard this spec asks for (`None` = off).
    pub fn resolve(&self) -> Option<StallGuard> {
        match self {
            StallGuardSpec::On(true) => Some(StallGuard::default()),
            StallGuardSpec::On(false) => None,
            StallGuardSpec::Params(g) => Some(g.clone()),
        }
    }
}

impl Default for DecimateParams {
    fn default() -> Self {
        DecimateParams {
            target_faces: 50_000,
            crease_deg: 35.0,
            crease_weight: 100.0,
            max_normal_turn_deg: 60.0,
            crease_edges: None,
            min_edge: 0.0,
            min_angle_deg: 0.0,
            min_edge_zone: None,
            face_weights: None,
            locked: None,
            stall_recovery: false,
            report_volume: false,
            guard_folds: false,
            volume_floor: None,
            volume_scale: None,
            stall_max_normal_turn_deg: 89.0,
            stall_allow_topology_change: true,
            controls: None,
            stall_guard: None,
            stall_keep_closed: true,
            zero_ties_by_length: false,
            stall_keep_components: false,
            stall_track_parts: false,
            stall_min_volume_ratio: RECOVERY_MIN_VOLUME_RATIO,
        }
    }
}

impl DecimateParams {
    /// Validate `face_weights`, `locked`, `stall_max_normal_turn_deg`, and triangle indices against `m` before any decimation work.
    pub fn validate(&self, m: &TriMesh) -> crate::Result<()> {
        let (nv, nf) = (m.n_verts(), m.n_faces());
        if !(self.stall_max_normal_turn_deg.is_finite() && (0.0..=180.0).contains(&self.stall_max_normal_turn_deg)) {
            return Err(crate::Error::Invalid(format!(
                "decimate: stall_max_normal_turn_deg {} must be finite and in 0..=180",
                self.stall_max_normal_turn_deg
            )));
        }
        if m.triangles.iter().any(|t| t.iter().any(|&v| v as usize >= nv)) {
            return Err(crate::Error::Invalid("decimate: a face references a missing vertex".into()));
        }
        if let Some(fw) = &self.face_weights {
            if fw.len() != nf {
                return Err(crate::Error::Invalid(format!(
                    "decimate: face_weights length {} does not match mesh face count {nf}",
                    fw.len()
                )));
            }
            if let Some((i, &w)) = fw.iter().enumerate().find(|(_, &w)| !(w.is_finite() && w >= 0.0)) {
                return Err(crate::Error::Invalid(format!(
                    "decimate: face_weights[{i}] = {w} must be finite and >= 0"
                )));
            }
        }
        if let Some(lk) = &self.locked {
            if lk.len() != nv {
                return Err(crate::Error::Invalid(format!(
                    "decimate: locked length {} does not match mesh vertex count {nv}",
                    lk.len()
                )));
            }
        }
        if let Some(vs) = &self.volume_scale {
            if vs.len() != nf {
                return Err(crate::Error::Invalid(format!(
                    "decimate: volume_scale length {} does not match mesh face count {nf}",
                    vs.len()
                )));
            }
            if let Some((i, &s)) = vs.iter().enumerate().find(|(_, &s)| !(s.is_finite() && s > 0.0)) {
                return Err(crate::Error::Invalid(format!("decimate: volume_scale[{i}] = {s} must be finite and > 0")));
            }
        }
        if let Some(c) = &self.controls {
            c.validate("decimate: controls", m)?;
        }
        if let Some(g) = &self.stall_guard {
            g.validate("decimate")?;
        }
        Ok(())
    }
}

/// Per-reason counts of refused edge collapses (either during the QEM loop or across surviving live edges at a stall).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RefusalCounts {
    /// Edge incident to more than two live faces (non-manifold edge; skipped without incrementing legacy `DecimateStats::refused`).
    pub nonmanifold_edge: usize,
    /// Blocked by locked-vertex constraints (both endpoints locked, boundary pull, or locking an endpoint/opposite that would be orphaned).
    pub locked: usize,
    /// Violates the topological link condition (`common_neighbors != shared_faces`).
    pub link_condition: usize,
    /// Interior edge joining two boundary vertices (`!bnd_edge && is_bnd_v[a] && is_bnd_v[b]`).
    pub boundary_pinch: usize,
    /// Collapse would create a degenerate / zero-area face.
    pub degenerate_face: usize,
    /// Collapse would turn an incident face normal beyond `max_normal_turn_deg`.
    pub normal_flip: usize,
    /// More visible back samples, including exposure of unchanged faces.
    #[serde(skip_serializing_if = "is_zero")]
    pub visible_fold: usize,
    /// Collapse would create a face with minimum interior angle below `min_angle_deg`.
    pub min_angle: usize,
    /// FYM-WT1: a topology-changing stall-recovery collapse (passes 2-3) on a CLOSED component would leave an edge with
    /// one or 3+ faces or two faces wound the same way (it would open the closed input; [`DecimateParams::stall_keep_closed`]).
    pub opens_closed: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl RefusalCounts {
    /// Sum of all refusal reasons (including `nonmanifold_edge`).
    pub fn total(&self) -> usize {
        self.nonmanifold_edge
            + self.locked
            + self.link_condition
            + self.boundary_pinch
            + self.degenerate_face
            + self.normal_flip
            + self.visible_fold
            + self.min_angle
    }
    /// Add another `RefusalCounts` into `self`.
    pub fn add_assign(&mut self, other: &RefusalCounts) {
        self.nonmanifold_edge += other.nonmanifold_edge;
        self.locked += other.locked;
        self.link_condition += other.link_condition;
        self.boundary_pinch += other.boundary_pinch;
        self.degenerate_face += other.degenerate_face;
        self.normal_flip += other.normal_flip;
        self.visible_fold += other.visible_fold;
        self.min_angle += other.min_angle;
        self.opens_closed += other.opens_closed;
    }
}

/// Extra collapse-trace quantities returned by [`try_decimate_detailed`] without altering [`DecimateStats`] JSON.
#[derive(Clone, Debug, Default)]
pub struct DecimateDetail {
    /// Per input face (`0..faces_in`): `true` if the face survived into the decimated output, `false` if collapsed.
    pub face_alive: Vec<bool>,
    /// Maximum over non-short collapses of `cost / trace(Q)` (`L^2`, world-units squared plane deviation).
    pub max_norm_error_sq: f64,
    /// Maximum over collapses of `max(|pa - np|, |pb - np|)` (world units).
    pub max_collapse_disp: f64,
    /// Sum over collapses of `max(|pa - np|, |pb - np|)^2` (world units squared, for RMS collapse displacement).
    pub sum_collapse_disp_sq: f64,
    /// Per-reason count of refused collapses during strict pass 1.
    pub refusals: RefusalCounts,
    /// When strict pass 1 stalls above `target_faces`, per-reason blocker count across all remaining live edges
    /// (each edge counted once, recorded before any stall-recovery pass runs).
    pub stalled_edges: RefusalCounts,
    /// Per-reason count of refused collapses during stall-recovery passes 2-4 (all zero when `stall_recovery == false` or pass 1 did not stall).
    pub recovery_refusals: RefusalCounts,
    /// Number of collapses executed per stage: `[pass1_strict, pass2_relaxed_geom_bnd_quadric, pass3_topo_simplify, pass4_last_resort]`.
    pub stage_collapses: [usize; 4],
    /// FYM-X2: what the controls did (`Some` only when `DecimateParams::controls` is set).
    pub controls: Option<ControlReport>,
    /// FYM-D3: work counters of the strict pass-1 queue loop (diagnostic; printed to stderr as one JSON line when
    /// `FYMESHER_DECIMATE_COUNTS` is set; output bytes unchanged).
    pub loop_counts: LoopCounts,
    /// FYM-DC3: part accounting (`Some` only with `stall_keep_components` or `stall_track_parts`).
    pub parts: Option<PartsReport>,
    /// FYM-FIX303: output / input volume (`Some` only with `report_volume` and a closed, not flat input component).
    pub volume: Option<VolumeReport>,
    /// FYM-DC3g: `Some(face_map)` when the f32 seam weld ran (the QEM ran on the welded mesh; its face `k` is input face
    /// `face_map[k]`, and `parts` counts the parts of THAT mesh); `None` when the QEM ran on the input itself.
    pub seam_weld_face_map: Option<Vec<usize>>,
}

/// FYM-DC3: what happened to the vertex-connected parts of the input (after any pinch split the caller ran). A part is
/// CLOSED when each of its edges has exactly two faces wound oppositely (index edges, the WT1 criterion).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct PartsReport {
    /// `true` = `stall_keep_components` was on (the guard ran); `false` = tracking only.
    pub guarded: bool,
    /// Vertex-connected parts of the input.
    pub parts_in: usize,
    /// Of those, closed parts (the guarded ones).
    pub closed_parts_in: usize,
    /// Closed input parts with at least one face in the output.
    pub closed_parts_out: usize,
    /// Closed input parts whose surviving faces are still closed (every edge two opposite faces).
    pub closed_parts_out_closed: usize,
    /// FYM-DC3f: closed input parts wound inward (negative signed volume about the part's own centre: a cavity inside a
    /// solid, WT1-valid); their sign is protected like an outward part's.
    pub closed_parts_in_inward: usize,
    /// FYM-DC3f: closed input parts with (near) zero signed volume (`|V| <= 1e-9 x bbox_diag^3` of the part, e.g. two
    /// back-to-back triangles): no orientation to protect, only guarded against deletion (the CLI refuses them).
    pub closed_parts_in_flat: usize,
    /// Closed, not flat input parts whose surviving faces lost the input's volume sign (inverted, or `|V| <= 1e-9 x`
    /// the input volume); volumes about the part's own centre, compensated sums. `0` is the goal.
    pub closed_parts_out_sign_lost: usize,
    /// Closed input parts emptied per stage `[pass1_strict, pass2, pass3, pass4]` (pass 1 includes everything before
    /// the recovery started).
    pub closed_parts_lost_per_stage: [usize; 4],
    /// Recovery collapses refused because they would have emptied a closed part (only when guarded).
    pub refused_empties_part: usize,
    /// Collapses refused because every otherwise legal placement would have lost a guarded part's volume sign
    /// (`sign(V_in) x V <= 1e-9 x |V_in|`, `V_in` = the part's input volume; strict pass 1 and recovery; only when
    /// guarded). Counted whenever a placement failed only by this check and no placement won.
    pub refused_inverts_part: usize,
}

/// FYM-D3: what the strict pass-1 queue loop did (heap traffic and the largest vertex fan seen).
#[derive(Clone, Debug, Default, Serialize)]
pub struct LoopCounts {
    /// Entries pushed onto the queue (initial edges included).
    pub pushes: usize,
    /// Entries popped.
    pub pops: usize,
    /// Popped entries whose vertex version stamps no longer match (lazy deletion).
    pub stale: usize,
    /// Popped entries whose endpoints no longer share a live face.
    pub not_edge: usize,
    /// Collapses accepted.
    pub accepted: usize,
    /// Largest live vertex->faces list of a surviving vertex right after a collapse.
    pub max_valence: usize,
    /// Largest queue length.
    pub max_heap: usize,
    /// Pops whose cost was exactly `+0.0` (ties).
    pub zero_cost_pops: usize,
}

/// FYM-FIX295: a stall-recovery collapse may not take a closed component below this fraction of the signed volume it
/// had when the recovery started (refused; when nothing else is legal the run stops above its budget).
pub const RECOVERY_MIN_VOLUME_RATIO: f64 = 0.80;

/// FYM-FIX295: what the stall recovery did (present only when it ran).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct RecoveryReport {
    /// Collapses the recovery passes executed.
    pub collapses: usize,
    /// Collapse attempts refused by the volume limit (no placement left that keeps the component at or above
    /// `min_volume_ratio`; one edge can be counted again in a later pass).
    pub refused_volume_drift: usize,
    /// [`DecimateParams::stall_min_volume_ratio`].
    pub min_volume_ratio: f64,
}

/// FYM-FIX319: the run ended above its budget because of the volume bound ([`DecimateParams::volume_floor`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct VolumeStop {
    /// output / input signed volume of all bound components together at the stop (never below `min_volume_ratio`)
    pub ratio: f64,
    /// FYM-FIX333: the lowest output / input ratio of one bound component at the stop
    pub part_ratio: f64,
    /// the bound
    pub min_volume_ratio: f64,
    /// FYM-FIX345: components frozen at the bound (only on a model of more than one component)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parts_frozen: Option<usize>,
    /// FYM-FIX345: the faces those components hold in the output (present with `parts_frozen`)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub faces_frozen: Option<usize>,
}

/// FYM-FIX333: the components [`DecimateParams::volume_floor`] found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct VolumeParts {
    /// closed, not flat: protected
    pub bound: usize,
    /// not closed (a boundary, non-manifold or inconsistently wound edge): not protected
    pub open: usize,
    /// closed and flat: no volume to protect
    pub flat: usize,
}

/// FYM-FIX319 / FIX333: the running signed volume of each bound component against [`DecimateParams::volume_floor`].
struct VolumeFloor {
    census: PartCensus,
    /// per component: the input volume magnitude (`0.0` = not bound)
    input: Vec<f64>,
    /// per component: the same now, counted with its input sign
    now: Vec<KSum>,
    /// FYM-FIX345: per component: a collapse would have crossed the bound, so it takes no more
    frozen: Vec<bool>,
    n_frozen: usize,
    min_ratio: f64,
}

impl VolumeFloor {
    /// refuses a `scale` so small that an input volume (or their sum) is no longer finite
    fn new(census: PartCensus, min_ratio: f64, scale: Option<&[f64]>) -> crate::Result<Self> {
        let n = census.n_parts();
        let now: Vec<f64> = (0..n).map(|k| if census.guarded(k) { census.volume[k].abs() } else { 0.0 }).collect();
        let mut input = now.clone();
        if let Some(scale) = scale {
            // one value per component: the smallest of its faces (the strictest)
            let mut s = vec![f64::INFINITY; n];
            for (f, &c) in census.label.iter().enumerate() {
                s[c as usize] = s[c as usize].min(scale[f]);
            }
            for k in 0..n {
                if s[k] > 0.0 && s[k].is_finite() {
                    input[k] /= s[k];
                }
            }
            if now.iter().sum::<f64>().is_finite() && !input.iter().sum::<f64>().is_finite() {
                return Err(crate::Error::Invalid("decimate: volume_scale is so small that the volume it stands for is infinite".into()));
            }
        }
        let now = now
            .into_iter()
            .map(|v| {
                let mut s = KSum::default();
                s.add(v);
                s
            })
            .collect();
        Ok(VolumeFloor { census, input, now, frozen: vec![false; n], n_frozen: 0, min_ratio })
    }
    /// is the component of face `f` frozen?
    fn is_frozen(&self, f: u32) -> bool {
        self.n_frozen > 0 && self.frozen[self.census.label[f as usize] as usize]
    }
    /// nothing is left that may collapse
    fn all_frozen(&self) -> bool {
        self.n_frozen == self.frozen.len()
    }
    fn parts(&self) -> VolumeParts {
        let mut p = VolumeParts::default();
        for k in 0..self.census.n_parts() {
            match (self.census.closed[k], self.census.flat[k]) {
                (false, _) => p.open += 1,
                (true, true) => p.flat += 1,
                (true, false) => p.bound += 1,
            }
        }
        p
    }
    /// Count the collapse `b -> a` at `np` and say `true`; `false` = it would take a bound component below the bound
    /// (nothing is counted, and that component is frozen). The faces at `a` and `b` can belong to two components (a vertex-pair contraction of the
    /// stall recovery): each is counted on its own.
    #[allow(clippy::too_many_arguments)]
    fn take(&mut self, a: u32, b: u32, np: V3, pos: &[V3], tris: &[[u32; 3]], vt: &[Vec<u32>], falive: &[bool], is_dropped: &dyn Fn(u32) -> bool) -> bool {
        let mut seen = [usize::MAX; 2];
        let mut delta = [0.0; 2];
        for (i, v) in [a, b].into_iter().enumerate() {
            let Some(&f) = vt[v as usize].iter().find(|&&f| falive[f as usize]) else { continue };
            let c = self.census.label[f as usize] as usize;
            if self.input[c] <= 0.0 || seen[0] == c {
                continue;
            }
            let part = |g: u32| self.census.label[g as usize] as usize == c;
            let d = self.census.volume[c].signum() * volume_delta(self.census.origin[c], a, b, np, pos, tris, vt, falive, is_dropped, &part);
            if d < 0.0 && self.now[c].get() + d < self.min_ratio * self.input[c] {
                if !self.frozen[c] {
                    self.frozen[c] = true;
                    self.n_frozen += 1;
                }
                return false;
            }
            (seen[i], delta[i]) = (c, d);
        }
        for (c, d) in seen.into_iter().zip(delta) {
            if c != usize::MAX {
                self.now[c].add(d);
            }
        }
        true
    }
    fn stop(&self, falive: &[bool]) -> VolumeStop {
        let bound = || (0..self.input.len()).filter(|&k| self.input[k] > 0.0);
        let (mut now, mut input) = (KSum::default(), KSum::default());
        for k in bound() {
            now.add(self.now[k].get());
            input.add(self.input[k]);
        }
        let part_ratio = bound().map(|k| self.now[k].get() / self.input[k]).fold(f64::INFINITY, f64::min);
        let many = self.census.n_parts() > 1;
        let faces = || (0..falive.len()).filter(|&f| falive[f] && self.is_frozen(f as u32)).count();
        VolumeStop {
            ratio: now.get() / input.get(),
            part_ratio,
            min_volume_ratio: self.min_ratio,
            parts_frozen: many.then_some(self.n_frozen),
            faces_frozen: many.then(faces),
        }
    }
}

/// change of the signed volume about `o` when `b -> a` moves to `np` and the `is_dropped` faces go
#[allow(clippy::too_many_arguments)]
fn volume_delta(o: V3, a: u32, b: u32, np: V3, pos: &[V3], tris: &[[u32; 3]], vt: &[Vec<u32>], falive: &[bool], is_dropped: &dyn Fn(u32) -> bool, counts: &dyn Fn(u32) -> bool) -> f64 {
    let mut d = KSum::default();
    let faces_a = vt[a as usize].iter().copied();
    let faces_b = vt[b as usize].iter().copied().filter(|&f| !tris[f as usize].contains(&a));
    for f in faces_a.chain(faces_b) {
        if !falive[f as usize] || !counts(f) {
            continue;
        }
        let t = tris[f as usize];
        let old = tet_vol_at(o, t.map(|v| pos[v as usize]));
        d.add(-old);
        if !is_dropped(f) {
            d.add(tet_vol_at(o, t.map(|v| if v == a || v == b { np } else { pos[v as usize] })));
        }
    }
    d.get()
}

/// FYM-FIX303: the volume the decimation kept, over the closed, not flat vertex-connected components of the mesh it
/// ran on. Open and flat components have no volume to compare with and are left out.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct VolumeReport {
    /// output volume / input volume; each component counts with its own input sign, so outward and inward shells add
    pub ratio: f64,
    /// per component, when there is more than one
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<ComponentVolume>,
}

impl VolumeReport {
    /// is the total, or any one component, below `bound`?
    pub fn below(&self, bound: f64) -> bool {
        self.ratio < bound || self.components.iter().any(|c| c.ratio < bound)
    }
}

/// FYM-FIX303: one component of a [`VolumeReport`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ComponentVolume {
    /// index among the vertex-connected components (open and flat ones keep their index but are not listed)
    pub component: usize,
    pub faces_in: usize,
    /// output / input signed volume: `0` = the component is gone, negative = inside out
    pub ratio: f64,
}

/// FYM-FIX303: the input side of a [`VolumeReport`], taken before the collapses move anything.
struct VolumeCensus(PartCensus);

impl VolumeCensus {
    fn report(&self, pos: &[V3], tris: &[[u32; 3]], falive: &[bool]) -> Option<VolumeReport> {
        let c = &self.0;
        let n = c.n_parts();
        let mut acc = vec![KSum::default(); n];
        for (f, t) in tris.iter().enumerate() {
            if falive[f] {
                let k = c.label[f] as usize;
                acc[k].add(tet_vol_at(c.origin[k], t.map(|v| pos[v as usize])));
            }
        }
        let (mut out, mut inp) = (KSum::default(), KSum::default());
        let mut components = Vec::new();
        for k in (0..n).filter(|&k| c.guarded(k)) {
            out.add(acc[k].get() * c.volume[k].signum());
            inp.add(c.volume[k].abs());
            components.push(ComponentVolume { component: k, faces_in: c.faces[k], ratio: acc[k].get() / c.volume[k] });
        }
        if components.is_empty() {
            return None;
        }
        if components.len() == 1 {
            components.clear();
        }
        Some(VolumeReport { ratio: out.get() / inp.get(), components })
    }
}

/// FYM-FIX303: the summed volume magnitude of the closed, not flat components of `m` (`0.0` when there is none), for
/// callers that compare meshes whose components do not correspond (the pre-pass, the working copy).
pub fn closed_volume(m: &TriMesh) -> f64 {
    let c = PartCensus::with_edges(&m.positions, &m.triangles, &EdgeTable::build(&m.triangles));
    let mut v = KSum::default();
    for k in (0..c.n_parts()).filter(|&k| c.guarded(k)) {
        v.add(c.volume[k].abs());
    }
    v.get()
}

/// FYM-FIX333: [`DecimateParams::volume_scale`] for `reduced`, the pre-pass result of `input`, and the number of
/// closed, not flat input components of which `reduced` already keeps less than `min_ratio` (opened or gone ones count).
/// A component of `reduced` belongs to the input component that holds the nearest input vertex of most of its sampled
/// vertices; `max_shift` is the pre-pass's largest vertex-to-representative distance.
pub fn prepass_volume_scale(input: &TriMesh, reduced: &TriMesh, max_shift: f64, min_ratio: f64) -> (Vec<f64>, usize) {
    const SAMPLES: usize = 64;
    let census = |m: &TriMesh| PartCensus::with_edges(&m.positions, &m.triangles, &EdgeTable::build(&m.triangles));
    let (a, b) = (census(input), census(reduced));
    // input component of each reduced component
    let mut from = vec![0usize; b.n_parts()];
    // (reduced component, input component) -> samples
    let mut votes: std::collections::BTreeMap<(usize, usize), usize> = std::collections::BTreeMap::new();
    if a.n_parts() > 1 {
        let mut corners: Vec<Vec<u32>> = vec![Vec::new(); b.n_parts()];
        for (f, t) in reduced.triangles.iter().enumerate() {
            corners[b.label[f] as usize].extend_from_slice(t);
        }
        let h = if max_shift > 0.0 { max_shift * 1.000001 } else { 1.0 };
        let cell = |p: V3| p.map(|x| (x / h).floor() as i64);
        // (reduced component, position, best squared distance, input component)
        let mut queries: Vec<(usize, V3, f64, usize)> = Vec::new();
        for (k, c) in corners.iter_mut().enumerate() {
            c.sort_unstable();
            c.dedup();
            let step = c.len().div_ceil(SAMPLES).max(1);
            queries.extend(c.iter().step_by(step).map(|&v| (k, reduced.positions[v as usize], f64::INFINITY, usize::MAX)));
        }
        let mut grid: std::collections::HashMap<[i64; 3], Vec<u32>> = std::collections::HashMap::new();
        for (q, query) in queries.iter().enumerate() {
            let c = cell(query.1);
            for d in 0..27i64 {
                let n = [c[0] + d % 3 - 1, c[1] + d / 3 % 3 - 1, c[2] + d / 9 - 1];
                grid.entry(n).or_default().push(q as u32);
            }
        }
        for (f, t) in input.triangles.iter().enumerate() {
            for &v in t {
                let p = input.positions[v as usize];
                for &q in grid.get(&cell(p)).map_or(&[][..], Vec::as_slice) {
                    let query = &mut queries[q as usize];
                    let d = sub(p, query.1);
                    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if d2 < query.2 {
                        (query.2, query.3) = (d2, a.label[f] as usize);
                    }
                }
            }
        }
        for &(k, _, _, part) in queries.iter().filter(|q| q.3 != usize::MAX) {
            *votes.entry((k, part)).or_default() += 1;
        }
        let mut best = vec![0usize; b.n_parts()];
        for (&(k, part), &n) in &votes {
            if n > best[k] {
                (best[k], from[k]) = (n, part);
            }
        }
    }
    let mut kept = vec![0.0; a.n_parts()];
    for k in (0..b.n_parts()).filter(|&k| b.guarded(k)) {
        kept[from[k]] += b.volume[k].abs();
    }
    // FYM-FIX345: an input component that no reduced one belongs to but that has samples in one was merged into it: the
    // merged component is bound against the volume of all of them
    let mut whole: Vec<f64> = a.volume.iter().map(|v| v.abs()).collect();
    for part in (0..a.n_parts()).filter(|&k| a.guarded(k) && kept[k] == 0.0) {
        let into = votes.iter().filter(|(&(k, p), _)| p == part && b.guarded(k)).max_by_key(|(_, &n)| n);
        if let Some((&(k, _), _)) = into {
            let host = from[k];
            if host != part && a.guarded(host) {
                whole[host] += a.volume[part].abs();
            }
        }
    }
    let scale: Vec<f64> = (0..a.n_parts()).map(|k| if a.guarded(k) && kept[k] > 0.0 { kept[k] / whole[k] } else { 1.0 }).collect();
    let lost = (0..a.n_parts()).filter(|&k| a.guarded(k) && kept[k] < min_ratio * a.volume[k].abs()).count();
    (b.label.iter().map(|&k| scale[from[k as usize]]).collect(), lost)
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct DecimateStats {
    pub faces_in: usize,
    pub faces_out: usize,
    pub collapses: usize,
    pub refused: usize,
    pub crease_edges: usize,
    pub boundary_edges: usize,
    pub max_error: f64,
    pub short_collapses: usize,
    pub seconds: f64,
    /// FYM-E1 (only with a stall guard): why the loop ended: `"target"` (budget reached), `"error_bound"` (the guard
    /// stopped it) or `"no_legal_collapse"` (nothing legal was left).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped: Option<String>,
    /// FYM-E1 (only with a stall guard): the requested budget.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_faces: Option<usize>,
    /// FYM-E1 (only with a stall guard): `faces_out <= target_faces`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_reached: Option<bool>,
    /// FYM-E1 (only when the guard stopped the loop): the queue cost of the refused collapse, the running median it was
    /// compared with, and its geometric error in bbox-diagonal units.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_cost: Option<f64>,
    /// See `stop_cost`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_median_cost: Option<f64>,
    /// See `stop_cost`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_error: Option<f64>,
    /// FYM-A13 (`stall_guard.until_budget` only): where the bound tripped; the run went on past it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_bound_passed: Option<ErrorBoundPassed>,
    /// FYM-D4 (only when `FYMESHER_DECIMATE_TIES` forces it): the tie order used, `"key"` or `"length"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tie_order: Option<String>,
    /// FYM-D4: where `tie_order` came from (`"env FYMESHER_DECIMATE_TIES"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tie_order_source: Option<String>,
    /// FYM-FIX319: `Some` only when [`DecimateParams::volume_floor`] stopped the run above its budget.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub volume_floor: Option<VolumeStop>,
    /// FYM-FIX333: `Some` only with [`DecimateParams::volume_floor`] on a model with both bound and open components.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub volume_parts: Option<VolumeParts>,
    /// FYM-FIX295: `Some` only when the stall recovery ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery: Option<RecoveryReport>,
}

#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn plane(n: V3, d: f64, w: f64) -> Self {
        let (a, b, c) = (n[0], n[1], n[2]);
        Quadric([a * a * w, a * b * w, a * c * w, a * d * w, b * b * w, b * c * w, b * d * w, c * c * w, c * d * w, d * d * w])
    }
    fn add(&mut self, o: &Quadric) {
        for i in 0..10 {
            self.0[i] += o.0[i];
        }
    }
    fn sum(a: &Quadric, b: &Quadric) -> Quadric {
        let mut q = *a;
        q.add(b);
        q
    }
    fn eval(&self, p: V3) -> f64 {
        let q = &self.0;
        let (x, y, z) = (p[0], p[1], p[2]);
        q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x + q[4] * y * y + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9]
    }
    /// Minimiser of the quadric, if the 3x3 system is well conditioned.
    fn optimum(&self) -> Option<V3> {
        let q = &self.0;
        let m = [[q[0], q[1], q[2]], [q[1], q[4], q[5]], [q[2], q[5], q[7]]];
        let r = [-q[3], -q[6], -q[8]];
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let scale_ = (q[0] + q[4] + q[7]).abs().max(1e-300);
        if det.abs() < 1e-9 * scale_ * scale_ * scale_ {
            return None;
        }
        let inv = 1.0 / det;
        let x = (r[0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (r[1] * m[2][2] - m[1][2] * r[2])
            + m[0][2] * (r[1] * m[2][1] - m[1][1] * r[2]))
            * inv;
        let y = (m[0][0] * (r[1] * m[2][2] - m[1][2] * r[2]) - r[0] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * r[2] - r[1] * m[2][0]))
            * inv;
        let z = (m[0][0] * (m[1][1] * r[2] - r[1] * m[2][1]) - m[0][1] * (m[1][0] * r[2] - r[1] * m[2][0])
            + r[0] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
            * inv;
        if !(x.is_finite() && y.is_finite() && z.is_finite()) {
            return None;
        }
        Some([x, y, z])
    }
}

#[derive(Clone, Copy)]
struct Cand {
    cost: f64,
    a: u32,
    b: u32,
    va: u32,
    vb: u32,
    /// Test oracle only: the placement computed at push time. Release builds
    /// recompute it at pop time (same `place()`; see D8), saving 24 B/entry.
    #[cfg(test)]
    p: V3,
}
// The heap entry is 24 B in release builds (the test-only `p` oracle field is what makes it bigger under cfg(test)).
#[cfg(not(test))]
const _: () = assert!(std::mem::size_of::<Cand>() == 24);

impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> Ordering {
        // min-heap on cost, then edge key
        o.cost.total_cmp(&self.cost).then((o.a, o.b).cmp(&(self.a, self.b)))
    }
}

/// FYM-D3: inputs with at least this many faces pop zero-cost candidates shortest edge first ([`CandQueue`]).
pub const ZERO_TIE_MIN_FACES: usize = 20_000;

/// FYM-D4: the tie order forced by the diagnostic environment variable `FYMESHER_DECIMATE_TIES`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TieOrder {
    /// `key`: the legacy order (every tie by edge key) on every input.
    Key,
    /// `length`: zero-cost candidates shortest edge first on every input (no face threshold).
    Length,
}
impl TieOrder {
    pub fn as_str(self) -> &'static str {
        match self {
            TieOrder::Key => "key",
            TieOrder::Length => "length",
        }
    }
}

/// FYM-D4: the environment variable that forces the decimate tie order (diagnostic; it changes output bytes).
pub const TIE_ORDER_ENV: &str = "FYMESHER_DECIMATE_TIES";

/// FYM-D4: `FYMESHER_DECIMATE_TIES` read for one decimation (`key` / `length`; anything else: no override). The
/// variable changes output bytes, so it is never silent: the first time per process that it is set, one line goes
/// to stderr, and every decimation it forces records `tie_order` + `tie_order_source` in its `DecimateStats` (the
/// JSON reports). Unset: `None`, the report keys are absent and the bytes are the default ones.
pub fn tie_order_override() -> Option<TieOrder> {
    use std::sync::atomic::{AtomicBool, Ordering as AO};
    static ANNOUNCED: AtomicBool = AtomicBool::new(false);
    let v = std::env::var_os(TIE_ORDER_ENV)?;
    let t = match v.to_str() {
        Some("key") => Some(TieOrder::Key),
        Some("length") => Some(TieOrder::Length),
        _ => None,
    };
    if !ANNOUNCED.swap(true, AO::Relaxed) {
        match t {
            Some(t) => eprintln!(
                "fymesher: {TIE_ORDER_ENV}={} forces the decimate tie order (diagnostic): output bytes may differ from the default; recorded as tie_order in the decimate report",
                t.as_str()
            ),
            None => eprintln!("fymesher: {TIE_ORDER_ENV}={:?} is not key or length: ignored", v),
        }
    }
    t
}

/// FYM-D3: a 4-ary max-heap (the greatest element by `Ord` pops first, as `std::collections::BinaryHeap`): half the
/// levels of a binary heap, so fewer cache misses on a queue of tens of millions of entries. Elements that compare
/// equal may pop in a different order than from `BinaryHeap`; in the collapse queue such elements are the same edge
/// with the same cost, of which at most one is live (equal version stamps make them identical), so the accepted
/// collapses do not depend on it.
struct QuadHeap<T: Ord> {
    v: Vec<T>,
}
impl<T: Ord + Copy> QuadHeap<T> {
    fn with_capacity(n: usize) -> Self {
        QuadHeap { v: Vec::with_capacity(n) }
    }
    fn len(&self) -> usize {
        self.v.len()
    }
    fn capacity(&self) -> usize {
        self.v.capacity()
    }
    fn clear(&mut self) {
        self.v.clear();
    }
    fn grow_to(&mut self, min_cap: usize) {
        if self.v.capacity() < min_cap {
            self.v.reserve_exact(min_cap - self.v.len());
        }
    }
    fn peek(&self) -> Option<&T> {
        self.v.first()
    }
    fn push(&mut self, x: T) {
        let mut i = self.v.len();
        self.v.push(x);
        while i > 0 {
            let up = (i - 1) / 4;
            if self.v[up] >= x {
                break;
            }
            self.v[i] = self.v[up];
            i = up;
        }
        self.v[i] = x;
    }
    fn pop(&mut self) -> Option<T> {
        let last = self.v.pop()?;
        if self.v.is_empty() {
            return Some(last);
        }
        let top = self.v[0];
        self.sift_down(0, last);
        Some(top)
    }
    /// Place `x` at the hole `i` and move it down to its place.
    fn sift_down(&mut self, mut i: usize, x: T) {
        let n = self.v.len();
        loop {
            let c0 = 4 * i + 1;
            if c0 >= n {
                break;
            }
            let mut best = c0;
            for c in (c0 + 1)..(c0 + 4).min(n) {
                if self.v[c] > self.v[best] {
                    best = c;
                }
            }
            if self.v[best] <= x {
                break;
            }
            self.v[i] = self.v[best];
            i = best;
        }
        self.v[i] = x;
    }
    /// Keep the elements `f` accepts (in place: the buffer keeps its capacity), then restore the heap order.
    fn retain(&mut self, f: impl FnMut(&T) -> bool) {
        let before = self.v.len();
        self.v.retain(f);
        let n = self.v.len();
        if n < before && n > 1 {
            for i in (0..=(n - 2) / 4).rev() {
                let x = self.v[i];
                self.sift_down(i, x);
            }
        }
    }
}

/// FYM-D3: a candidate whose cost is exactly `+0.0` (a collapse inside an exactly flat region; the clamp of a
/// rounding-negative cost), kept in its own heap ordered by edge length (shorter first), then edge key.
#[derive(Clone, Copy)]
struct ZCand {
    len2: f32,
    a: u32,
    b: u32,
    va: u32,
    vb: u32,
    #[cfg(test)]
    p: V3,
}
impl PartialEq for ZCand {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for ZCand {}
impl PartialOrd for ZCand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for ZCand {
    fn cmp(&self, o: &Self) -> Ordering {
        o.len2.total_cmp(&self.len2).then((o.a, o.b).cmp(&(self.a, self.b)))
    }
}

/// FYM-D3: the collapse queue (lazy deletion by per-vertex version stamps). Pops in the order of [`Cand`]'s key
/// (cost, then edge key) EXCEPT among candidates of cost exactly `+0.0`, which pop shortest edge first (then edge key).
/// The zero-cost class is used when `DecimateParams::zero_ties_by_length` is set and the input has at least
/// [`ZERO_TIE_MIN_FACES`] faces; otherwise the legacy order (every tie by edge key) is kept (on small inputs its cost
/// is bounded by their size, and the golden outputs pin it).
/// `FYMESHER_DECIMATE_TIES` (diagnostic, read once per run) overrides it: `key` = the legacy order for every input
/// (the main-equivalent output, used to prove that the other queue changes keep the bytes), `length` = the
/// zero-cost class for every input.
struct CandQueue {
    main: QuadHeap<Cand>,
    zero: QuadHeap<ZCand>,
    legacy_ties: bool,
    #[cfg(test)]
    purges: usize,
}
impl CandQueue {
    fn with_capacity(n: usize, faces_in: usize, by_length: bool) -> Self {
        let legacy_ties = match tie_order_override() {
            Some(TieOrder::Key) => true,
            Some(TieOrder::Length) => false,
            None => !by_length || faces_in < ZERO_TIE_MIN_FACES,
        };
        CandQueue { main: QuadHeap::with_capacity(n), zero: QuadHeap::with_capacity(0), legacy_ties, #[cfg(test)] purges: 0 }
    }
    /// Push `c` (`pos`: the current positions, for the zero-cost class's edge length). Before a push would grow a
    /// full heap's buffer (a doubling: 2x its memory plus the copy), the entries made stale by `ver` are dropped
    /// first (`retain`): a stale entry is skipped at pop anyway, and the pop order of the live entries is a total
    /// order on their keys, so the accepted collapses are the same. If > 87.5 % of the buffer is still live after the
    /// purge (early collapses when few entries are stale), grow exact +25 % headroom so consecutive pushes do not
    /// re-purge the entire heap every few collapses.
    fn push(&mut self, c: Cand, pos: &[V3], ver: &[u32]) {
        let live = |a: u32, b: u32, va: u32, vb: u32| ver[a as usize] == va && ver[b as usize] == vb;
        if c.cost.to_bits() == 0 && !self.legacy_ties {
            let cap = self.zero.capacity();
            if self.zero.len() == cap && cap >= 1024 {
                #[cfg(test)]
                {
                    self.purges += 1;
                }
                self.zero.retain(|z| live(z.a, z.b, z.va, z.vb));
                if self.zero.len() < cap && self.zero.len() > cap - (cap >> 3) {
                    self.zero.grow_to(cap + (cap >> 2).max(16));
                }
            }
            let len2 = norm2(sub(pos[c.b as usize], pos[c.a as usize])) as f32;
            self.zero.push(ZCand { len2, a: c.a, b: c.b, va: c.va, vb: c.vb, #[cfg(test)] p: c.p });
        } else {
            let cap = self.main.capacity();
            if self.main.len() == cap && cap >= 1024 {
                #[cfg(test)]
                {
                    self.purges += 1;
                }
                self.main.retain(|m| live(m.a, m.b, m.va, m.vb));
                if self.main.len() < cap && self.main.len() > cap - (cap >> 3) {
                    self.main.grow_to(cap + (cap >> 2).max(16));
                }
            }
            self.main.push(c);
        }
    }
    fn pop(&mut self) -> Option<Cand> {
        let zero_first = match (self.main.peek(), self.zero.peek()) {
            (Some(m), Some(_)) => m.cost.total_cmp(&0.0) == Ordering::Greater,
            (None, Some(_)) => true,
            _ => false,
        };
        if zero_first {
            self.zero.pop().map(|z| Cand { cost: 0.0, a: z.a, b: z.b, va: z.va, vb: z.vb, #[cfg(test)] p: z.p })
        } else {
            self.main.pop()
        }
    }
    fn len(&self) -> usize {
        self.main.len() + self.zero.len()
    }
    fn clear(&mut self) {
        self.main.clear();
        self.zero.clear();
        #[cfg(test)]
        {
            self.purges = 0;
        }
    }
}

/// Fallible QEM decimation returning [`DecimateDetail`] alongside [`DecimateStats`].
///
/// Validates `p.face_weights` (`len == m.n_faces()`, each finite and `>= 0.0`) and `p.locked` (`len == m.n_verts()`)
/// before allocating any working arrays. When both are `None`, executes the exact same floating-point and priority-queue
/// operations as `main`.
pub fn try_decimate_detailed(m: &TriMesh, p: &DecimateParams) -> crate::Result<(TriMesh, DecimateStats, DecimateDetail)> {
    try_decimate_core(std::borrow::Cow::Borrowed(m), p, None)
}

/// FYM-D3: [`try_decimate_detailed`] on an owned mesh: its position and triangle buffers become the working arrays
/// (no second copy of the input alive during the run; same output bytes). With `controls` set the mesh is still read
/// whole, so it is copied as before.
pub fn try_decimate_owned(m: TriMesh, p: &DecimateParams) -> crate::Result<(TriMesh, DecimateStats, DecimateDetail)> {
    try_decimate_core(std::borrow::Cow::Owned(m), p, None)
}

/// [`try_decimate_detailed`] with optional live attribute tables (FYM-A3, `attrs::decimate`): the wedge update and the UV
/// flip / stretch refusals run inside the strict pass only; with `None` the executed operations are exactly the legacy ones.
pub(crate) fn try_decimate_core(
    src: std::borrow::Cow<'_, TriMesh>,
    p: &DecimateParams,
    attr: Option<&mut crate::attrs::decimate::AttrState>,
) -> crate::Result<(TriMesh, DecimateStats, DecimateDetail)> {
    try_decimate_inner(src, p, attr, false)
}

fn try_decimate_inner(
    mut src: std::borrow::Cow<'_, TriMesh>,
    p: &DecimateParams,
    mut attr: Option<&mut crate::attrs::decimate::AttrState>,
    prewelded: bool,
) -> crate::Result<(TriMesh, DecimateStats, DecimateDetail)> {
    p.validate(&src)?;
    let t0 = std::time::Instant::now();
    let mut st = DecimateStats { faces_in: src.n_faces(), ..Default::default() };
    if let Some(t) = tie_order_override() {
        st.tie_order = Some(t.as_str().to_string());
        st.tie_order_source = Some(format!("env {TIE_ORDER_ENV}"));
    }
    let mut detail = DecimateDetail::default();
    let trace_path = std::env::var_os("FYMESHER_DECIMATE_TRACE");
    // the bbox diagonal and C2 position-watertightness are read from the whole input before an owned input's
    // buffers are moved out (FYM-D3 + FYM-C2v)
    let bbox0 = if attr.is_some() || trace_path.is_some() || p.stall_guard.is_some() { src.bbox_diag() } else { 0.0 };
    let pos_link = has_coincident_vertices(&src.positions) && crate::watertight::topo_summary(&src).watertight;
    let (mut pos, mut tris) = match (&mut src, &p.controls) {
        (std::borrow::Cow::Owned(mm), None) => (std::mem::take(&mut mm.positions), std::mem::take(&mut mm.triangles)),
        _ => (src.positions.clone(), src.triangles.clone()),
    };
    // (an owned input without controls is empty from here on; only the controls read `m`)
    let m: &TriMesh = &src;
    let nv = pos.len();
    let nf = tris.len();
    let mut falive = vec![true; nf];
    // FYM-D3: every list allocated at its exact final length (no push-doubling slack)
    let mut vt: Vec<Vec<u32>> = {
        let mut deg = vec![0u32; nv];
        for t in &tris {
            for &v in t {
                deg[v as usize] += 1;
            }
        }
        deg.iter().map(|&d| Vec::with_capacity(d as usize)).collect()
    };
    for (f, t) in tris.iter().enumerate() {
        for &v in t {
            vt[v as usize].push(f as u32);
        }
    }
    let fnorm = |pos: &[V3], t: [u32; 3]| tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
    // quadrics
    let mut q = vec![Quadric::default(); nv];
    for (f, t) in tris.iter().enumerate() {
        let raw = fnorm(&pos, *t);
        let a2 = norm(raw);
        if a2 <= 0.0 {
            continue;
        }
        let n = scale(raw, 1.0 / a2);
        let d = -dot(n, pos[t[0] as usize]);
        let w = match &p.face_weights {
            Some(fw) => (0.5 * a2) * (fw[f] as f64),
            None => 0.5 * a2,
        };
        let qq = Quadric::plane(n, d, w);
        for &v in t {
            q[v as usize].add(&qq);
        }
    }
    let et = EdgeTable::build(&tris);
    // FYM-DC3: part labels of the input faces (stable: a collapse joins two vertices of one part, and every face it drops
    // is incident to them) and which parts are closed
    let keep_parts = attr.as_deref().is_some_and(|at| at.keep_parts());
    let mut parts = (keep_parts || p.stall_keep_components || p.stall_track_parts).then(|| PartState::new(&pos, &tris, &et, p.stall_keep_components));
    let volume = p.report_volume.then(|| VolumeCensus(PartCensus::with_edges(&pos, &tris, &et)));
    let mut floor = p.volume_floor.map(|r| VolumeFloor::new(PartCensus::with_edges(&pos, &tris, &et), r, p.volume_scale.as_deref())).transpose()?;
    // only a mixed model says so: reports of wholly closed and wholly open inputs stay as they were
    st.volume_parts = floor.as_ref().map(VolumeFloor::parts).filter(|p| p.bound > 0 && p.open > 0);
    let cos_crease = p.crease_deg.to_radians().cos();
    let mut is_bnd_v = vec![false; nv];
    let face_w = |f: usize| -> Option<f64> { p.face_weights.as_ref().map(|fw| fw[f] as f64) };
    for e in 0..et.len() {
        let s = et.incidences(e);
        let (a, b) = crate::edges::unkey(et.keys[e]);
        let (pa, pb) = (pos[a as usize], pos[b as usize]);
        let ed = sub(pb, pa);
        let len2 = norm2(ed);
        let constrain = |q: &mut [Quadric], fnrm: V3, fw: Option<f64>| {
            // plane through the edge, perpendicular to the face
            let n = normalize(cross(ed, fnrm));
            if norm(n) == 0.0 {
                return;
            }
            let d = -dot(n, pa);
            let w = match fw {
                Some(wf) => (p.crease_weight * len2) * wf,
                None => p.crease_weight * len2,
            };
            let qq = Quadric::plane(n, d, w);
            q[a as usize].add(&qq);
            q[b as usize].add(&qq);
        };
        if s.len() == 1 {
            st.boundary_edges += 1;
            is_bnd_v[a as usize] = true;
            is_bnd_v[b as usize] = true;
            let f = (s[0] >> 2) as usize;
            constrain(&mut q, normalize(fnorm(&pos, tris[f])), face_w(f));
        } else if s.len() == 2 {
            let (f0, f1) = ((s[0] >> 2) as usize, (s[1] >> 2) as usize);
            let (n0, n1) = (normalize(fnorm(&pos, tris[f0])), normalize(fnorm(&pos, tris[f1])));
            let is_crease = match &p.crease_edges {
                Some(set) => set.contains(&(a, b)),
                None => dot(n0, n1) < cos_crease,
            };
            if is_crease {
                st.crease_edges += 1;
                constrain(&mut q, n0, face_w(f0));
                constrain(&mut q, n1, face_w(f1));
            } else if let Some(sw) = attr.as_deref().map(|at| at.seam_constraint(a, b)).filter(|&x| x > 0.0) {
                // FYM-A5 (`seam_mode = slide`): an attribute seam is a discontinuity curve (Garland & Heckbert 1997
                // section 6.2 boundary planes; 1998 section 5): the same perpendicular planes, scaled by `seam_weight`
                let fw0 = Some(face_w(f0).unwrap_or(1.0) * sw);
                let fw1 = Some(face_w(f1).unwrap_or(1.0) * sw);
                constrain(&mut q, n0, fw0);
                constrain(&mut q, n1, fw1);
            }
        }
    }
    let mut ver = vec![0u32; nv];
    // FYM-C2 / FYM-C2v: WATERTIGHT inputs with distinct vertices at one position (split pinch / touching parts /
    // f32-coincident seams: the closed `clean close: outer` result has 190 such groups) get the link condition in
    // position space too ([`coincident_conflict`] + [`PosLink`]); open inputs (CAD cracks) keep the plain link
    // condition and their bytes. When a position-only watertight input still has index-space seam boundaries (e.g.
    // 1 f64-ULP UV seam duplicates with identical f32 bits, or an unwelded per-wedge `TriMesh`), weld f32-coincident
    // vertices and split pinch vertices once so seams simplify cleanly instead of opening cracks.
    if !prewelded
        && pos_link
        && st.boundary_edges > 0
        && attr.is_none()
        && p.locked.is_none()
        && p.controls.is_none()
        && p.min_edge_zone.is_none()
        && p.crease_edges.is_none()
    {
        let (w, face_map) = f32_weld_pinch_split(&pos, &tris);
        drop(et);
        drop(q);
        drop(vt);
        drop(falive);
        drop(pos);
        drop(tris);
        let mut wp = p.clone();
        if let Some(fw) = &p.face_weights {
            wp.face_weights = Some(face_map.iter().map(|&f| fw[f]).collect());
        }
        if let Some(vs) = &p.volume_scale {
            wp.volume_scale = Some(face_map.iter().map(|&f| vs[f]).collect());
        }
        let (out, mut wst, mut wdet) = try_decimate_inner(std::borrow::Cow::Owned(w), &wp, None, true)?;
        wst.faces_in = nf;
        wst.seconds = t0.elapsed().as_secs_f64();
        let mut full_alive = vec![false; nf];
        for (k, &orig) in face_map.iter().enumerate() {
            if k < wdet.face_alive.len() {
                full_alive[orig] = wdet.face_alive[k];
            }
        }
        wdet.face_alive = full_alive;
        wdet.seam_weld_face_map = Some(face_map);
        return Ok((out, wst, wdet));
    }
    let mut pos_link_state = pos_link.then(|| PosLink::new(&pos, &vt, st.boundary_edges > 0));
    let mut zone: Vec<bool> = match &p.min_edge_zone {
        Some(z) if z.len() == nv => z.clone(),
        _ => vec![true; nv],
    };
    let mut is_locked: Vec<bool> = match (&p.locked, &p.controls) {
        (Some(lk), None) => lk.clone(),
        (None, None) => Vec::new(),
        (lk, Some(c)) => {
            let mut mk = c.locked_mask(nv);
            if let Some(lk) = lk {
                for (x, &y) in mk.iter_mut().zip(lk) {
                    *x |= y;
                }
            }
            mk
        }
    };
    // FYM-X2: live control state + the input topology the locked-vertex lower bound needs (only with controls).
    let mut ctl: Option<Ctl> = p.controls.as_ref().map(|c| Ctl::new(c, m, is_locked.iter().filter(|&&x| x).count()));
    if let (Some(cc), Some(at), Some(c)) = (ctl.as_mut(), attr.as_deref(), p.controls.as_ref()) {
        if at.slide() {
            let (cap3, capu) = at.slide_caps();
            cc.enable_slide(c, m, &at.w.uv0, at.uv_eps(), at.seam_uv_tol(), cap3, capu, &is_bnd_v);
        }
    }
    // FYM-X3b (`seam_mode: "free"`): live wedge kind per vertex (0 = no seam, 1 = seam, 2 = junction); empty otherwise
    let mut vkind: Vec<u8> = match attr.as_deref() {
        Some(at) if at.free() => (0..nv as u32).map(|v| at.vertex_kind(v, &tris, &vt, &falive)).collect(),
        _ => Vec::new(),
    };
    // the placement rule reads the kinds only with `seam_place` (study switch off: QEM placement)
    let place_kinds = attr.as_deref().is_some_and(|at| at.seam_place());
    let lb_info: Option<(i64, usize, bool, usize)> = ctl.as_ref().map(|_| {
        let mut bnd_deg = vec![0u8; nv];
        let mut n_bnd = 0usize;
        let mut manifold = true;
        for e in 0..et.len() {
            match et.degree(e) {
                1 => {
                    n_bnd += 1;
                    let (a, b) = crate::edges::unkey(et.keys[e]);
                    bnd_deg[a as usize] = bnd_deg[a as usize].saturating_add(1);
                    bnd_deg[b as usize] = bnd_deg[b as usize].saturating_add(1);
                }
                2 => {}
                _ => manifold = false,
            }
        }
        manifold &= bnd_deg.iter().all(|&d| d == 0 || d == 2);
        let vref = vt.iter().filter(|x| !x.is_empty()).count();
        let chi = vref as i64 - et.len() as i64 + nf as i64;
        let l = (0..nv).filter(|&v| !is_locked.is_empty() && is_locked[v] && !vt[v].is_empty()).count();
        (chi, n_bnd, manifold, l)
    });
    let edge_blocked_by_lock = |a: u32, b: u32, bnd: &[bool], lck: &[bool]| -> bool {
        if lck.is_empty() {
            return false;
        }
        let (la, lb) = (lck[a as usize], lck[b as usize]);
        (la && lb) || (la && !bnd[a as usize] && bnd[b as usize]) || (lb && !bnd[b as usize] && bnd[a as usize])
    };
    let keep_a_for = |a: u32, b: u32, np: V3, pos: &[V3], lck: &[bool]| -> bool {
        if !lck.is_empty() {
            if lck[a as usize] {
                return true;
            }
            if lck[b as usize] {
                return false;
            }
        }
        np.map(f64::to_bits) == pos[a as usize].map(f64::to_bits)
    };
    let keep_a_slide = |a: u32, b: u32, np: V3, pos: &[V3], lck: &[bool], ctl: Option<&Ctl>| -> bool {
        if let Some((fa, fb)) = ctl
            .and_then(|c| c.slide_pair(a, b))
            .filter(|_| lck.is_empty() || (!lck[a as usize] && !lck[b as usize]))
        {
            if fa && !fb {
                return true;
            }
            if fb && !fa {
                return false;
            }
        }
        keep_a_for(a, b, np, pos, lck)
    };
    // (cost, placement) of collapsing edge a<b; pure in q/pos/bnd/zone/is_locked of a and b
    let place = |q: &[Quadric], pos: &[V3], a: u32, b: u32, bnd: &[bool], zone: &[bool], lck: &[bool], ctl: Option<&Ctl>, vk: &[u8]| -> (f64, V3) {
        let qq = Quadric::sum(&q[a as usize], &q[b as usize]);
        let (pa, pb) = (pos[a as usize], pos[b as usize]);
        let mut opts: Vec<V3> = Vec::with_capacity(4);
        let (la, lb) = if lck.is_empty() { (false, false) } else { (lck[a as usize], lck[b as usize]) };
        // FYM-X2: a curve vertex never moves (only `pa` / `pb` when both ends are on curves)
        let (forced, ends_only) = match ctl { Some(c) => c.forced(a, b), None => (None, false) };
        // FYM-A5: a seam edge slides: a fixed end keeps its place, else the best point of the segment
        let slide = match ctl { Some(c) => c.slide_pair(a, b), None => None };
        if la { opts.push(pa); } else if lb { opts.push(pb); } else if let Some((fa, fb)) = slide.filter(|&(fa, fb)| !(fa && fb)) {
            if fa {
                opts.push(pa);
            } else if fb {
                opts.push(pb);
            } else {
                // minimiser of the quadric on the segment: f(t) = A t^2 + B t + C from f(0), f(1/2), f(1)
                let (f0, fh, f1) = (qq.eval(pa), qq.eval(mid(pa, pb)), qq.eval(pb));
                let qa = 2.0 * (f1 - 2.0 * fh + f0);
                let qb = f1 - f0 - qa;
                if qa > 0.0 {
                    let t = (-qb / (2.0 * qa)).clamp(0.0, 1.0);
                    if t > 0.0 && t < 1.0 {
                        opts.push(lerp(pa, pb, t));
                    }
                }
                opts.extend([pa, pb, mid(pa, pb)]);
            }
        } else if forced == Some(true) { opts.push(pa); } else if forced == Some(false) { opts.push(pb); } else {
            // FYM-X3b (`free`): a seam vertex keeps its place when the other end is off the seams (Hoppe 1996:
            // discontinuity curves keep their geometry); two seam vertices: one of the end points (half-edge). When
            // the boundary rule wants the other end, the collapse has no legal place (infinite cost, refused at pop)
            let (sa, sb) = if vk.is_empty() { (false, false) } else { (vk[a as usize] > 0, vk[b as usize] > 0) };
            // a boundary vertex keeps its place when the other end is interior
            match (bnd[a as usize], bnd[b as usize]) {
                (true, false) if sb && !sa => return (f64::INFINITY, pa),
                (false, true) if sa && !sb => return (f64::INFINITY, pb),
                (true, false) => opts.push(pa),
                (false, true) => opts.push(pb),
                _ if ends_only => opts.extend([pa, pb]),
                _ if sa || sb => match (sa, sb) {
                    (true, false) => opts.push(pa),
                    (false, true) => opts.push(pb),
                    _ => opts.extend([pa, pb]),
                },
                _ => {
                    if let Some(o) = qq.optimum() {
                        // keep the optimum near the edge (a far optimum is ill-conditioned)
                        let l = dist(pa, pb);
                        if dist(o, mid(pa, pb)) <= 2.0 * l + 1e-12 {
                            opts.push(o);
                        }
                    }
                    opts.extend([pa, pb, mid(pa, pb)]);
                }
            }
        }
        let mut best = (f64::INFINITY, pa);
        for o in opts {
            let c = qq.eval(o);
            if c < best.0 {
                best = (c, o);
            }
        }
        let len = dist(pa, pb);
        let cost = if len < p.min_edge && (zone[a as usize] || zone[b as usize]) { len - p.min_edge } else { best.0.max(0.0) };
        let cost = match ctl { Some(c) => c.scale_cost(a, b, cost), None => cost };
        (cost, best.1)
    };
    #[allow(clippy::too_many_arguments)]
    let cand = |q: &[Quadric], pos: &[V3], ver: &[u32], a: u32, b: u32, bnd: &[bool], zone: &[bool], lck: &[bool], ctl: Option<&Ctl>, vk: &[u8]| -> (Cand, V3) {
        let (a, b) = if a < b { (a, b) } else { (b, a) };
        let (cost, np) = place(q, pos, a, b, bnd, zone, lck, ctl, vk);
        (
            Cand {
                cost,
                a,
                b,
                va: ver[a as usize],
                vb: ver[b as usize],
                #[cfg(test)]
                p: np,
            },
            np,
        )
    };
    // FYM-A5: the texture quadric term of a candidate (0 unless `uv_weight > 0`; short-edge keys stay as they are)
    let slide_t = |ctl: Option<&Ctl>, pos: &[V3], a: u32, b: u32, np: V3| -> Option<f64> {
        ctl.and_then(|c| c.slide_pair(a, b)).map(|_| crate::decimate_controls::seg_param(np, pos[a as usize], pos[b as usize]))
    };
    // FYM-A5 (`slide`): a seam slide beyond the soft tolerances pays `seam_penalty * trace(Qa + Qb) * tol_abs^2 *
    // excess`, i.e. as much as a geometric error of `tol` per unit of excess (one pass, ordered by cost, no stages)
    #[allow(clippy::too_many_arguments)]
    let with_extra = |at: Option<&crate::attrs::decimate::AttrState>, cost: f64, a: u32, b: u32, np: V3, pos: &[V3], tris: &[[u32; 3]], vt: &[Vec<u32>], falive: &[bool], ctl: Option<&Ctl>, q: &[Quadric], lck: &[bool], vk: &[u8]| -> f64 {
        match at {
            Some(at) if (at.cost_on() || at.slide() || at.free()) && cost >= 0.0 && cost.is_finite() => {
                let tr = (q[a as usize].0[0] + q[a as usize].0[4] + q[a as usize].0[7]) + (q[b as usize].0[0] + q[b as usize].0[4] + q[b as usize].0[7]);
                let mut c = cost + at.extra_cost(a, b, np, pos, tris, vt, falive, slide_t(ctl, pos, a, b, np), tr);
                // FYM-X3b (`free`, `junction_rule: "price"`): merging two junctions along a seam pays one seam unit
                if !vk.is_empty() && vk[a as usize] == 2 && vk[b as usize] == 2 && !at.junction_refuse() {
                    let sh: Vec<u32> = vt[a as usize].iter().copied().filter(|&f| falive[f as usize] && tris[f as usize].contains(&b)).collect();
                    if at.is_seam_edge(a, b, &sh, tris) {
                        c += at.seam_unit_price(tr);
                    }
                }
                if let Some(cc) = ctl.filter(|_| at.slide()) {
                    let keep_a = keep_a_slide(a, b, np, pos, lck, ctl);
                    if let Some(x) = cc.slide_excess(a, b, np, keep_a, pos).filter(|&x| x > 0.0) {
                        let tr = (q[a as usize].0[0] + q[a as usize].0[4] + q[a as usize].0[7]) + (q[b as usize].0[0] + q[b as usize].0[4] + q[b as usize].0[7]);
                        c += at.seam_penalty() * tr * cc.tol_abs().powi(2) * x;
                    }
                }
                c
            }
            _ => cost,
        }
    };
    // FYM-D3: only the edge keys are read from here on: the incidence arrays (4 B per edge + 4 B per corner) are
    // freed before the queue (24 B per edge) is allocated
    let et_keys = {
        let mut et = et;
        std::mem::take(&mut et.keys)
    };
    // FYM-D3 / FYM-D3v: pre-size with +12.5 % headroom above the initial edge count so shallow decimations avoid
    // full-heap purges and deep decimations accumulate >= 30 % stale entries before their first in-place purge.
    let mut heap = CandQueue::with_capacity(et_keys.len() + (et_keys.len() >> 3), nf, p.zero_ties_by_length);
    for &k in &et_keys {
        let (a, b) = crate::edges::unkey(k);
        if edge_blocked_by_lock(a, b, &is_bnd_v, &is_locked) {
            continue;
        }
        if ctl.as_ref().is_some_and(|c| c.mult(a, b) == f64::INFINITY) {
            continue;
        }
        let (mut cd, np) = cand(&q, &pos, &ver, a, b, &is_bnd_v, &zone, &is_locked, ctl.as_ref(), if place_kinds { &vkind } else { &[] });
        cd.cost = with_extra(attr.as_deref(), cd.cost, cd.a, cd.b, np, &pos, &tris, &vt, &falive, ctl.as_ref(), &q, &is_locked, &vkind);
        heap.push(cd, &pos, &ver);
    }
    detail.loop_counts.pushes = heap.len();
    drop(et_keys);
    let mut faces = nf;
    let mut screen = None;
    // FYM-P1: fraction = faces removed / faces to remove (detail.done / detail.total); a tick is also a cancel checkpoint
    if !crate::progress::current_stage_starts_with("decimate.") {
        crate::progress::stage("decimate");
    } else {
        crate::progress::checkpoint();
    }
    crate::progress::detail("faces_in", serde_json::json!(nf));
    crate::progress::detail("target", serde_json::json!(p.target_faces));
    let p1_need = nf.saturating_sub(p.target_faces);
    let cos_turn = p.max_normal_turn_deg.to_radians().cos();
    let mut nbr_a: Vec<u32> = Vec::new();
    let mut nbr_b: Vec<u32> = Vec::new();
    let attr_diag = if attr.is_some() { bbox0 } else { 0.0 };
    let mut attr_stage = 0usize;
    let (mut cur_stretch, mut cur_curve_tol) = attr.as_deref().map_or((0.0, 0.0), |at| at.base_params());
    // FYM-E1: diagnostic trajectory (`FYMESHER_DECIMATE_TRACE=<csv path>`; output bytes unchanged) and the counters
    // the stall guard reads: live candidates popped / lazily re-keyed since the last accepted collapse
    let mut trace: Vec<(usize, usize, f64, f64, usize)> = Vec::new();
    let trace_diag = if trace_path.is_some() || p.stall_guard.is_some() { bbox0 } else { 0.0 };
    // (set at the start of every pass)
    let (mut g_pops, mut g_rekeys): (usize, usize);
    // FYM-E1 guard window: the previous `window` positive accepted costs (FIFO + sorted copy) and their refusals
    let mut g_fifo: std::collections::VecDeque<f64> = std::collections::VecDeque::new();
    let mut g_sorted: Vec<f64> = Vec::new();
    let mut g_rq: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let mut g_rsum: usize;
    let mut g_consec: usize;
    let mut guard_stop = false;
    'attr_passes: loop {
    let faces_at_pass_start = faces;
    let (flip_at_pass_start, stretch_at_pass_start, normal_at_pass_start) =
        attr.as_deref().map_or((0, 0, 0), |at| at.refusal_counts());
    let has_next_stage = attr.as_deref().is_some_and(|at| at.relax_stage(attr_stage).is_some());
    let pass_err_cap_sq = if has_next_stage {
        let cap = cur_curve_tol.max(0.002) * attr_diag;
        cap * cap
    } else {
        f64::INFINITY
    };
    let mut skipped_relaxable = false;
    // FYM-E1v: carry the running cost window across staged attribute passes so a short final pass still has its
    // baseline; reset only the per-pass refusal window and consecutive counter.
    g_rq.clear();
    g_rsum = 0;
    g_consec = 0;
    (g_pops, g_rekeys) = (0, 0);
    while faces > p.target_faces {
        crate::progress::tick(nf - faces, p1_need);
        detail.loop_counts.max_heap = detail.loop_counts.max_heap.max(heap.len());
        let Some(c) = heap.pop() else { break };
        detail.loop_counts.pops += 1;
        let (a, b) = (c.a, c.b);
        if ver[a as usize] != c.va || ver[b as usize] != c.vb {
            detail.loop_counts.stale += 1;
            continue; // stale
        }
        if c.cost.to_bits() == 0 {
            detail.loop_counts.zero_cost_pops += 1;
        }
        // still an edge?
        let shared: Vec<u32> = vt[a as usize].iter().copied().filter(|&f| falive[f as usize] && tris[f as usize].contains(&b)).collect();
        if shared.is_empty() {
            detail.loop_counts.not_edge += 1;
            continue;
        }
        // FYM-FIX345: a component frozen at the volume bound takes no more collapses
        if floor.as_ref().is_some_and(|f| f.is_frozen(shared[0])) {
            continue;
        }
        g_pops += 1;
        if shared.len() > 2 {
            detail.refusals.nonmanifold_edge += 1;
            continue;
        }
        if edge_blocked_by_lock(a, b, &is_bnd_v, &is_locked) {
            st.refused += 1;
            detail.refusals.locked += 1;
            continue;
        }
        // link condition: common neighbours == opposite vertices of the shared faces
        nbr_a.clear();
        nbr_b.clear();
        for &f in &vt[a as usize] {
            if falive[f as usize] {
                nbr_a.extend(tris[f as usize].iter().filter(|&&x| x != a));
            }
        }
        for &f in &vt[b as usize] {
            if falive[f as usize] {
                nbr_b.extend(tris[f as usize].iter().filter(|&&x| x != b));
            }
        }
        nbr_a.sort_unstable();
        nbr_a.dedup();
        nbr_b.sort_unstable();
        nbr_b.dedup();
        let common = nbr_a.iter().filter(|x| nbr_b.binary_search(x).is_ok()).count();
        let bnd_edge = shared.len() == 1;
        if common != shared.len() || (pos_link && coincident_conflict(a, b, &nbr_a, &nbr_b, &pos)) {
            st.refused += 1;
            detail.refusals.link_condition += 1;
            continue;
        }
        // an interior edge between two boundary vertices would pinch the boundary
        if !bnd_edge && is_bnd_v[a as usize] && is_bnd_v[b as usize] {
            st.refused += 1;
            detail.refusals.boundary_pinch += 1;
            continue;
        }
        // FYM-X3b (`free`, Hoppe 1996 junction rule): two junctions joined by a seam edge: refused or priced
        let mut jj_merge = false;
        if !vkind.is_empty() && vkind[a as usize] == 2 && vkind[b as usize] == 2 {
            if let Some(at) = attr.as_deref_mut().filter(|at| at.is_seam_edge(a, b, &shared, &tris)) {
                if at.junction_refuse() {
                    at.report.refused_junction += 1;
                    st.refused += 1;
                    continue;
                }
                jj_merge = true;
            }
        }
        if !is_locked.is_empty() {
            let endpoint_locked = is_locked[a as usize] || is_locked[b as usize];
            let endpoint_orphaned = endpoint_locked
                && !vt[a as usize]
                    .iter()
                    .chain(vt[b as usize].iter())
                    .any(|&g| falive[g as usize] && !shared.contains(&g));
            let opposite_orphaned = shared.iter().any(|&f| {
                tris[f as usize].iter().any(|&w| {
                    w != a
                        && w != b
                        && is_locked[w as usize]
                        && !vt[w as usize].iter().any(|&g| falive[g as usize] && !shared.contains(&g))
                })
            });
            if endpoint_orphaned || opposite_orphaned {
                st.refused += 1;
                detail.refusals.locked += 1;
                continue;
            }
        }
        if let Some(cc) = ctl.as_mut() {
            if let Err(r) = cc.check_drop(a, b, &shared, &[], &vt, &tris, &falive) {
                st.refused += 1;
                cc.count(r, false);
                continue;
            }
            if let Err(r) = cc.pre_check(a, b, &is_bnd_v, &is_locked).and_then(|()| cc.check_inf_merge(a, b, &vt, &tris, &falive)) {
                st.refused += 1;
                cc.count(r, false);
                continue;
            }
        }
        // geometry: no flipped / degenerate face
        // ver[a]/ver[b] unchanged => q, pos, bnd, zone, is_locked (and the controls' state) of a and b unchanged =>
        // same result as at push
        let (pc, np) = place(&q, &pos, a, b, &is_bnd_v, &zone, &is_locked, ctl.as_ref(), if place_kinds { &vkind } else { &[] });
        #[cfg(test)]
        assert!(np.map(f64::to_bits) == c.p.map(f64::to_bits), "D8 recompute differs");
        if !vkind.is_empty() && pc == f64::INFINITY {
            // FYM-X3b (`free`): a seam vertex against an off-seam boundary vertex: no legal place
            st.refused += 1;
            if let Some(at) = attr.as_deref_mut() {
                at.report.refused_seam_place += 1;
            }
            continue;
        }
        if attr.as_deref().is_some_and(|at| at.cost_on() || at.slide() || at.free()) {
            // FYM-A5: the texture term and the seam penalty depend on the 1-ring / the curve neighbours, which a
            // neighbouring collapse can change without touching `ver[a]` / `ver[b]`: re-key a stale entry (lazy
            // update) instead of collapsing it
            let full = with_extra(attr.as_deref(), pc, a, b, np, &pos, &tris, &vt, &falive, ctl.as_ref(), &q, &is_locked, &vkind);
            if full.to_bits() != c.cost.to_bits() {
                heap.push(Cand { cost: full, ..c }, &pos, &ver);
                detail.loop_counts.pushes += 1;
                g_rekeys += 1;
                continue;
            }
        } else {
            #[cfg(test)]
            assert!(pc.to_bits() == c.cost.to_bits(), "D8 recompute differs");
            let _ = pc;
        }
        let keep_a = keep_a_slide(a, b, np, &pos, &is_locked, ctl.as_ref());
        let cur_slide_t = slide_t(ctl.as_ref(), &pos, a, b, np);
        if let Some(cc) = ctl.as_mut() {
            if let Err(r) = cc.post_check_slide(a, b, np, keep_a, &pos) {
                st.refused += 1;
                cc.count(r, false);
                if matches!(r, crate::decimate_controls::CtlRefusal::CurveTol) {
                    skipped_relaxable = true;
                }
                continue;
            }
        }
        // In non-final staged attribute passes, defer collapses whose normalized geometric error exceeds this
        // stage's tolerance once stretch/curve_tol refusals have occurred, so cheaper relaxed collapses run first.
        if has_next_stage && skipped_relaxable && c.cost > 0.0 {
            let err = match &ctl {
                Some(cc) if cc.has_mult() => Quadric::sum(&q[a as usize], &q[b as usize]).eval(np).max(0.0),
                _ => c.cost,
            };
            let tr = (q[a as usize].0[0] + q[a as usize].0[4] + q[a as usize].0[7])
                + (q[b as usize].0[0] + q[b as usize].0[4] + q[b as usize].0[7]);
            if tr > 0.0 && err > pass_err_cap_sq * tr {
                g_rekeys += 1; // FYM-E1: a deferral to the next stage is not a refusal
                continue;
            }
        }
        if let Some(pl) = pos_link_state.as_ref() {
            if pl.placement_conflict(a, b, np, shared.len(), &is_bnd_v, &pos, &tris, &vt, &falive, |g| shared.contains(&g)) {
                st.refused += 1;
                detail.refusals.link_condition += 1;
                continue;
            }
        }
        let mut fail_reason: u8 = 0; // 0 = ok, 1 = degenerate, 2 = normal_flip, 3 = min_angle
        for &v in &[a, b] {
            for &f in &vt[v as usize] {
                let f = f as usize;
                if !falive[f] || shared.contains(&(f as u32)) {
                    continue;
                }
                let t = tris[f];
                let old = fnorm(&pos, t);
                let pts = t.map(|x| if x == a || x == b { np } else { pos[x as usize] });
                let new = tri_normal_raw(pts[0], pts[1], pts[2]);
                let (lo, ln) = (norm(old), norm(new));
                if ln <= 1e-12 * lo.max(1e-300) || ln == 0.0 {
                    fail_reason = 1;
                    break;
                }
                if dot(old, new) < cos_turn * lo * ln {
                    fail_reason = 2;
                    break;
                }
                if p.min_angle_deg > 0.0 && crate::fair::min_angle_deg(pts) < p.min_angle_deg {
                    fail_reason = 3;
                    break;
                }
            }
            if fail_reason != 0 {
                break;
            }
        }
        if fail_reason != 0 {
            st.refused += 1;
            match fail_reason {
                1 => detail.refusals.degenerate_face += 1,
                2 => detail.refusals.normal_flip += 1,
                _ => detail.refusals.min_angle += 1,
            }
            continue;
        }
        // All shared faces belong to the same input part. The attribute path has no recovery passes.
        if let Some(ps) = parts.as_mut().filter(|ps| keep_parts && ps.live[ps.part(shared[0])] <= shared.len()) {
            ps.rep.refused_empties_part += 1;
            st.refused += 1;
            continue;
        }
        // FYM-DC3f: the part guard from the input on: strict pass 1 may neither empty a guarded closed part nor lose its
        // volume sign (two tetrahedra at a budget of 4 were flattened here to back-to-back triangle pairs)
        if let Some(ps) = parts.as_mut().filter(|ps| ps.guard) {
            if ps.refuses(shared[0], shared.len()) {
                st.refused += 1;
                continue;
            }
            if !ps.volume_ok(shared[0], a, b, np, &pos, &tris, &vt, &falive, &|g| shared.contains(&g)) {
                ps.rep.refused_inverts_part += 1;
                st.refused += 1;
                continue;
            }
        }
        // FYM-A3: wedge update + UV flip / stretch check (refused collapse = next candidate)
        let attr_plan = match attr.as_deref_mut() {
            Some(at) => match at.plan(a, b, np, &pos, &tris, &vt, &falive, &shared, cur_slide_t) {
                Ok(pl) => Some(pl),
                Err(is_flip) => {
                    if !is_flip {
                        skipped_relaxable = true;
                    }
                    st.refused += 1;
                    continue;
                }
            },
            None => None,
        };
        if p.guard_folds && faces <= folds::MAX_FACES {
            let view = screen.get_or_insert_with(|| folds::Screen::new(&pos, &tris, &falive));
            if !view.accept(a, b, np, &pos, &tris, &vt, &falive, |g| shared.contains(&g)) {
                st.refused += 1;
                detail.refusals.visible_fold += 1;
                g_pops -= 1; // exclude from the next stall refusal window too
                continue;
            }
        }
        // FYM-E1 / FYM-E1v: the stall guard judges the collapse that is now known to be legal
        if let Some(g) = &p.stall_guard {
            let r = g_pops - g_rekeys - 1;
            let r_win = g.window.saturating_add(g.consecutive);
            g_rq.push_back(r);
            g_rsum += r;
            if g_rq.len() > r_win {
                g_rsum -= g_rq.pop_front().unwrap_or(0);
            }
            let e_rel = if trace_diag > 0.0 {
                let err = match &ctl {
                    Some(cc) if cc.has_mult() && c.cost >= 0.0 => Quadric::sum(&q[a as usize], &q[b as usize]).eval(np).max(0.0),
                    _ => c.cost.max(0.0),
                };
                let tr = (q[a as usize].0[0] + q[a as usize].0[4] + q[a as usize].0[7])
                    + (q[b as usize].0[0] + q[b as usize].0[4] + q[b as usize].0[7]);
                if tr > 0.0 { (err / tr).sqrt() / trace_diag } else { 0.0 }
            } else {
                0.0
            };
            let mut fire = !has_next_stage && g.max_error > 0.0 && e_rel > g.max_error;
            let mut med = f64::NAN;
            if !fire && !has_next_stage && g_fifo.len() >= g.window && c.cost > 0.0 && e_rel >= g.min_error {
                med = g_sorted[g_sorted.len() / 2];
                let share = g_rsum as f64 / (g_rsum + g_rq.len()) as f64;
                if med > 0.0 && c.cost > g.k * med && share > g.refused_share {
                    g_consec += 1;
                    fire = g_consec >= g.consecutive;
                } else {
                    g_consec = 0;
                }
            } else if !fire {
                g_consec = 0;
            }
            if fire && g.until_budget {
                // FYM-A13: report the trip once, then judge no more (the budget is the request)
                if st.error_bound_passed.is_none() {
                    st.error_bound_passed = Some(ErrorBoundPassed { faces, cost: c.cost, error: e_rel });
                }
                fire = false;
            }
            if fire {
                guard_stop = true;
                st.stop_cost = Some(c.cost);
                st.stop_median_cost = med.is_finite().then_some(med);
                st.stop_error = Some(e_rel);
                break;
            }
            // Ignore flat-plane f64 rounding dust (< 1e-6 of bbox diag) so coplanar faces cannot poison the median.
            if c.cost > 0.0 && (trace_diag <= 0.0 || e_rel >= 1e-6) {
                g_fifo.push_back(c.cost);
                let at = g_sorted.partition_point(|&x| x < c.cost);
                g_sorted.insert(at, c.cost);
                if g_fifo.len() > g.window {
                    let old = g_fifo.pop_front().unwrap_or(0.0);
                    let at = g_sorted.partition_point(|&x| x < old);
                    g_sorted.remove(at);
                }
            }
        }
        // FYM-FIX319 / FIX345: the first legal collapse of a component that would cross the volume bound freezes it
        if floor.as_mut().is_some_and(|f| !f.take(a, b, np, &pos, &tris, &vt, &falive, &|g| shared.contains(&g))) {
            screen = None;
            if floor.as_ref().is_some_and(VolumeFloor::all_frozen) {
                break;
            }
            continue;
        }
        // apply: keep a, remove b
        let disp = dist(pos[a as usize], np).max(dist(pos[b as usize], np));
        detail.max_collapse_disp = detail.max_collapse_disp.max(disp);
        detail.sum_collapse_disp_sq += disp * disp;
        // the QEM error of the collapse (the queue key is scaled by an edge-cost multiplier)
        let err = match &ctl {
            Some(cc) if cc.has_mult() && c.cost >= 0.0 => Quadric::sum(&q[a as usize], &q[b as usize]).eval(np).max(0.0),
            _ => c.cost,
        };
        if err > 0.0 {
            let tr = (q[a as usize].0[0] + q[a as usize].0[4] + q[a as usize].0[7])
                + (q[b as usize].0[0] + q[b as usize].0[4] + q[b as usize].0[7]);
            if tr > 0.0 {
                detail.max_norm_error_sq = detail.max_norm_error_sq.max(err / tr);
            }
        }
        st.max_error = st.max_error.max(err);
        if trace_path.is_some() {
            let tr = (q[a as usize].0[0] + q[a as usize].0[4] + q[a as usize].0[7])
                + (q[b as usize].0[0] + q[b as usize].0[4] + q[b as usize].0[7]);
            let e_rel = if tr > 0.0 && trace_diag > 0.0 { (err.max(0.0) / tr).sqrt() / trace_diag } else { 0.0 };
            trace.push((attr_stage, faces - shared.len(), c.cost, e_rel, g_pops - g_rekeys - 1));
        }
        g_pops = 0;
        g_rekeys = 0;
        if let Some(cc) = ctl.as_mut() {
            cc.slide_apply(a, b, keep_a, np, pos[a as usize], pos[b as usize]);
            cc.apply(a, b, keep_a, &nbr_a, &nbr_b);
        }
        if c.cost < 0.0 {
            st.short_collapses += 1;
        }
        if let (Some(at), Some(pl)) = (attr.as_deref_mut(), attr_plan) {
            if jj_merge {
                at.report.junction_merges += 1;
            }
            at.apply(pl);
        }
        let vdelta = parts.as_ref().map_or(0.0, |ps| ps.vol_delta(ps.part(shared[0]), a, b, np, &pos, &tris, &vt, &falive, &|g| shared.contains(&g)));
        for &f in &shared {
            falive[f as usize] = false;
            faces -= 1;
        }
        if let Some(ps) = parts.as_mut() {
            ps.dropped(shared[0], shared.len(), 0, vdelta);
        }
        let moved: Vec<u32> = vt[b as usize].iter().copied().filter(|&f| falive[f as usize]).collect();
        for &f in &moved {
            for x in tris[f as usize].iter_mut() {
                if *x == b {
                    *x = a;
                }
            }
        }
        let mut na: Vec<u32> = vt[a as usize].iter().copied().filter(|&f| falive[f as usize]).collect();
        na.extend(moved);
        na.sort_unstable();
        na.dedup();
        vt[a as usize] = na;
        vt[b as usize].clear();
        detail.loop_counts.accepted += 1;
        detail.loop_counts.max_valence = detail.loop_counts.max_valence.max(vt[a as usize].len());
        if let Some(pl) = pos_link_state.as_mut() {
            pl.apply_collapse(a, b, pos[a as usize], pos[b as usize], np, !vt[a as usize].is_empty());
        }
        pos[a as usize] = np;
        let qb = q[b as usize];
        q[a as usize].add(&qb);
        is_bnd_v[a as usize] |= is_bnd_v[b as usize];
        zone[a as usize] |= zone[b as usize];
        if !is_locked.is_empty() {
            is_locked[a as usize] |= is_locked[b as usize];
        }
        ver[a as usize] += 1;
        ver[b as usize] += 1;
        st.collapses += 1;
        detail.stage_collapses[0] += 1;
        // FYM-X3b (`free`): the wedge kinds of `a` and of the opposite vertices of the removed faces (they lost a
        // face, so a chart may have left them); a changed opposite vertex re-keys all its edges (its placement changed)
        let mut rekind: Vec<u32> = Vec::new();
        if let Some(at) = attr.as_deref().filter(|_| !vkind.is_empty()) {
            vkind[a as usize] = at.vertex_kind(a, &tris, &vt, &falive);
            for &f in &shared {
                for w in tris[f as usize] {
                    if w != a && w != b && !vt[w as usize].is_empty() {
                        let k = at.vertex_kind(w, &tris, &vt, &falive);
                        if k != vkind[w as usize] {
                            vkind[w as usize] = k;
                            ver[w as usize] += 1;
                            rekind.push(w);
                        }
                    }
                }
            }
        }
        // new candidates around a (and around a re-kinded vertex)
        for (c0, single) in std::iter::once((a, false)).chain(rekind.into_iter().map(|w| (w, true))) {
            let mut ns: Vec<u32> = vt[c0 as usize].iter().filter(|&&f| !single || falive[f as usize]).flat_map(|&f| tris[f as usize]).filter(|&x| x != c0).collect();
            ns.sort_unstable();
            ns.dedup();
            for x in ns {
                if edge_blocked_by_lock(c0, x, &is_bnd_v, &is_locked) {
                    continue;
                }
                if ctl.as_ref().is_some_and(|c| c.mult(c0, x) == f64::INFINITY) {
                    continue;
                }
                let (mut cd, np) = cand(&q, &pos, &ver, c0, x, &is_bnd_v, &zone, &is_locked, ctl.as_ref(), if place_kinds { &vkind } else { &[] });
                cd.cost = with_extra(attr.as_deref(), cd.cost, cd.a, cd.b, np, &pos, &tris, &vt, &falive, ctl.as_ref(), &q, &is_locked, &vkind);
                heap.push(cd, &pos, &ver);
                detail.loop_counts.pushes += 1;
            }
        }
    }
    let Some(at) = attr.as_deref_mut() else {
        break 'attr_passes;
    };
    at.record_pass(
        attr_stage + 1,
        cur_stretch,
        cur_curve_tol,
        faces_at_pass_start,
        faces,
        flip_at_pass_start,
        stretch_at_pass_start,
        normal_at_pass_start,
    );
    if faces <= p.target_faces || guard_stop || floor.as_ref().is_some_and(VolumeFloor::all_frozen) {
        break 'attr_passes;
    }
    let Some((next_stretch, next_curve_tol)) = at.relax_stage(attr_stage) else {
        break 'attr_passes;
    };
    attr_stage += 1;
    cur_stretch = next_stretch;
    cur_curve_tol = next_curve_tol;
    at.set_max_stretch(next_stretch);
    if let Some(cc) = ctl.as_mut() {
        cc.set_curve_tol(next_curve_tol, attr_diag);
    }
    heap.clear();
    let live_et = EdgeTable::build_masked(&tris, |f| falive[f]);
    for &k in &live_et.keys {
        let (a, b) = crate::edges::unkey(k);
        if edge_blocked_by_lock(a, b, &is_bnd_v, &is_locked) {
            continue;
        }
        if ctl.as_ref().is_some_and(|c| c.mult(a, b) == f64::INFINITY) {
            continue;
        }
        let (mut cd, np) = cand(&q, &pos, &ver, a, b, &is_bnd_v, &zone, &is_locked, ctl.as_ref(), if place_kinds { &vkind } else { &[] });
        cd.cost = with_extra(attr.as_deref(), cd.cost, cd.a, cd.b, np, &pos, &tris, &vt, &falive, ctl.as_ref(), &q, &is_locked, &vkind);
        heap.push(cd, &pos, &ver);
    }
    }
    if let Some(path) = &trace_path {
        write_trace(path, nf, p.target_faces, &trace);
    }
    if std::env::var_os("FYMESHER_DECIMATE_COUNTS").is_some() {
        eprintln!("decimate_counts {}", serde_json::to_string(&detail.loop_counts).unwrap_or_default());
    }
    if faces > p.target_faces && !floor.as_ref().is_some_and(VolumeFloor::all_frozen) {
        let live_et = EdgeTable::build_masked(&tris, |f| falive[f]);
        for e in 0..live_et.len() {
            let (a, b) = crate::edges::unkey(live_et.keys[e]);
            let s = live_et.incidences(e);
            if s.len() > 2 {
                detail.stalled_edges.nonmanifold_edge += 1;
                continue;
            }
            if edge_blocked_by_lock(a, b, &is_bnd_v, &is_locked) {
                detail.stalled_edges.locked += 1;
                continue;
            }
            let shared: Vec<u32> = s.iter().map(|&inc| inc >> 2).collect();
            if floor.as_ref().is_some_and(|f| f.is_frozen(shared[0])) {
                continue;
            }
            nbr_a.clear();
            nbr_b.clear();
            for &f in &vt[a as usize] {
                if falive[f as usize] {
                    nbr_a.extend(tris[f as usize].iter().filter(|&&x| x != a));
                }
            }
            for &f in &vt[b as usize] {
                if falive[f as usize] {
                    nbr_b.extend(tris[f as usize].iter().filter(|&&x| x != b));
                }
            }
            nbr_a.sort_unstable();
            nbr_a.dedup();
            nbr_b.sort_unstable();
            nbr_b.dedup();
            let common = nbr_a.iter().filter(|x| nbr_b.binary_search(x).is_ok()).count();
            let bnd_edge = shared.len() == 1;
            if common != shared.len() || (pos_link && coincident_conflict(a, b, &nbr_a, &nbr_b, &pos)) {
                detail.stalled_edges.link_condition += 1;
                continue;
            }
            if !bnd_edge && is_bnd_v[a as usize] && is_bnd_v[b as usize] {
                detail.stalled_edges.boundary_pinch += 1;
                continue;
            }
            if !is_locked.is_empty() {
                let endpoint_locked = is_locked[a as usize] || is_locked[b as usize];
                let endpoint_orphaned = endpoint_locked
                    && !vt[a as usize]
                        .iter()
                        .chain(vt[b as usize].iter())
                        .any(|&g| falive[g as usize] && !shared.contains(&g));
                let opposite_orphaned = shared.iter().any(|&f| {
                    tris[f as usize].iter().any(|&w| {
                        w != a
                            && w != b
                            && is_locked[w as usize]
                            && !vt[w as usize].iter().any(|&g| falive[g as usize] && !shared.contains(&g))
                    })
                });
                if endpoint_orphaned || opposite_orphaned {
                    detail.stalled_edges.locked += 1;
                    continue;
                }
            }
            if let Some(cc) = ctl.as_mut() {
                if let Err(r) = cc.pre_check(a, b, &is_bnd_v, &is_locked).and_then(|()| cc.check_inf_merge(a, b, &vt, &tris, &falive)) {
                    cc.count(r, true);
                    continue;
                }
            }
            let (_, np) = place(&q, &pos, a, b, &is_bnd_v, &zone, &is_locked, ctl.as_ref(), if place_kinds { &vkind } else { &[] });
            if let Some(pl) = pos_link_state.as_ref() {
                if pl.placement_conflict(a, b, np, shared.len(), &is_bnd_v, &pos, &tris, &vt, &falive, |g| shared.contains(&g)) {
                    detail.stalled_edges.link_condition += 1;
                    continue;
                }
            }
            let stall_keep_a = keep_a_slide(a, b, np, &pos, &is_locked, ctl.as_ref());
            if let Some(cc) = ctl.as_mut() {
                if let Err(r) = cc.post_check_slide(a, b, np, stall_keep_a, &pos) {
                    cc.count(r, true);
                    continue;
                }
            }
            let mut fail_reason: u8 = 0;
            for &v in &[a, b] {
                for &f in &vt[v as usize] {
                    let f = f as usize;
                    if !falive[f] || shared.contains(&(f as u32)) {
                        continue;
                    }
                    let t = tris[f];
                    let old = fnorm(&pos, t);
                    let pts = t.map(|x| if x == a || x == b { np } else { pos[x as usize] });
                    let new = tri_normal_raw(pts[0], pts[1], pts[2]);
                    let (lo, ln) = (norm(old), norm(new));
                    if ln <= 1e-12 * lo.max(1e-300) || ln == 0.0 {
                        fail_reason = 1;
                        break;
                    }
                    if dot(old, new) < cos_turn * lo * ln {
                        fail_reason = 2;
                        break;
                    }
                    if p.min_angle_deg > 0.0 && crate::fair::min_angle_deg(pts) < p.min_angle_deg {
                        fail_reason = 3;
                        break;
                    }
                }
                if fail_reason != 0 {
                    break;
                }
            }
            match fail_reason {
                1 => detail.stalled_edges.degenerate_face += 1,
                2 => detail.stalled_edges.normal_flip += 1,
                3 => detail.stalled_edges.min_angle += 1,
                _ => {}
            }
        }
    }
    if faces > p.target_faces && p.stall_recovery && attr.is_none() && !guard_stop && !floor.as_ref().is_some_and(VolumeFloor::all_frozen) {
        // Staged stall recovery (Garland & Heckbert 1997 §4 boundary quadrics + vertex-pair contraction;
        // Popovic & Hoppe 1997 duplicate / opposite-winding fold cleanup). Runs ONLY on inputs where strict pass 1
        // stalled above `target_faces`.
        //
        // Stage 1 (index 1, "pass 2"): still manifold-preserving (link condition + no boundary pinch), tries all
        //   QEM candidate placements [opt (bounded to 1x edge len), pa, pb, mid] in ascending quadric cost order,
        //   uses Garland-Heckbert boundary quadric planes instead of hard-locking boundary-interior edges to the
        //   boundary endpoint, and relaxes normal turn to `stall_max_normal_turn_deg` (default 89 deg: no inversion).
        // Stage 2 (index 2, "pass 3", when `stall_allow_topology_change`): Garland-Heckbert topology-simplifying
        //   contraction in QEM cost order (closes small 3-edge holes, pinches narrow handles/vents, collapses
        //   non-manifold edges, removes folded/duplicate faces), still forbidding normal inversion (`<= stall_max_normal_turn_deg`).
        // Stage 3 (index 3, "pass 4", when `stall_allow_topology_change`): last-resort non-degenerate contraction
        //   (prefers placements with dot(old, new) > 0, else lowest QEM cost non-degenerate placement) so pathological
        //   meshes never stall far above budget.
        let cos_stall = p.stall_max_normal_turn_deg.to_radians().cos();
        let place_cands = |q: &[Quadric], pos: &[V3], a: u32, b: u32, zone: &[bool], lck: &[bool], ctl: Option<&Ctl>| -> (f64, Vec<V3>) {
            let qq = Quadric::sum(&q[a as usize], &q[b as usize]);
            let (pa, pb) = (pos[a as usize], pos[b as usize]);
            let (la, lb) = if lck.is_empty() { (false, false) } else { (lck[a as usize], lck[b as usize]) };
            let (forced, ends_only) = match ctl { Some(c) => c.forced(a, b), None => (None, false) };
            let mut raw: Vec<V3> = Vec::with_capacity(4);
            if la || forced == Some(true) {
                raw.push(pa);
            } else if lb || forced == Some(false) {
                raw.push(pb);
            } else if ends_only {
                raw.push(pa);
                raw.push(pb);
            } else {
                let m = mid(pa, pb);
                let l = dist(pa, pb);
                if let Some(o) = qq.optimum() {
                    if dist(o, m) <= l + 1e-12 {
                        raw.push(o);
                    }
                }
                raw.push(pa);
                raw.push(pb);
                raw.push(m);
            }
            let mut scored: Vec<(f64, usize, V3)> =
                raw.into_iter().enumerate().map(|(i, pt)| (qq.eval(pt), i, pt)).collect();
            scored.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
            let len = dist(pa, pb);
            let best_eval = scored.first().map_or(0.0, |x| x.0).max(0.0);
            let cost = if len < p.min_edge && (zone[a as usize] || zone[b as usize]) {
                len - p.min_edge
            } else {
                best_eval
            };
            let cost = match ctl { Some(c) => c.scale_cost(a, b, cost), None => cost };
            (cost, scored.into_iter().map(|x| x.2).collect())
        };
        let make_rec_cand = |q: &[Quadric], pos: &[V3], ver: &[u32], a: u32, b: u32, zone: &[bool], lck: &[bool], ctl: Option<&Ctl>| -> Cand {
            let (a, b) = if a < b { (a, b) } else { (b, a) };
            let (cost, cands) = place_cands(q, pos, a, b, zone, lck, ctl);
            let _best = cands[0];
            Cand {
                cost,
                a,
                b,
                va: ver[a as usize],
                vb: ver[b as usize],
                #[cfg(test)]
                p: _best,
            }
        };
        let stage_limit = if p.stall_allow_topology_change { 4 } else { 2 };
        if let Some(ps) = parts.as_mut() {
            ps.start_recovery(&pos, &tris, &falive);
        }
        // FYM-FIX295: the components of the mesh the recovery starts from and their volumes
        let mut drift = DriftLimit::new(&pos, &tris, &falive, p.stall_min_volume_ratio);
        let mut report = RecoveryReport { min_volume_ratio: p.stall_min_volume_ratio, ..Default::default() };
        'stages: for stage in 1..stage_limit {
            if faces <= p.target_faces {
                break;
            }
            let allow_topo = stage >= 2;
            let allow_flip_fallback = stage >= 3;
            // Refresh live boundary vertex flags from surviving faces so closed holes do not remain falsely locked.
            let live_et = EdgeTable::build_masked(&tris, |f| falive[f]);
            // FYM-WT1: a closed mesh (every live edge has exactly two oppositely wound faces) stays closed in passes 2-3
            let keep_closed = allow_topo
                && p.stall_keep_closed
                && (0..live_et.len()).all(|e| {
                    let s = live_et.incidences(e);
                    s.len() == 2 && EdgeTable::forward(&tris, s[0]) != EdgeTable::forward(&tris, s[1])
                });
            is_bnd_v.fill(false);
            for e in 0..live_et.len() {
                if live_et.degree(e) == 1 {
                    let (a, b) = crate::edges::unkey(live_et.keys[e]);
                    is_bnd_v[a as usize] = true;
                    is_bnd_v[b as usize] = true;
                }
            }
            heap.clear();
            for &k in &live_et.keys {
                let (a, b) = crate::edges::unkey(k);
                if edge_blocked_by_lock(a, b, &is_bnd_v, &is_locked) {
                    continue;
                }
                if ctl.as_ref().is_some_and(|c| c.mult(a, b) == f64::INFINITY) {
                    continue;
                }
                heap.push(make_rec_cand(&q, &pos, &ver, a, b, &zone, &is_locked, ctl.as_ref()), &pos, &ver);
            }
            drop(live_et);

            while faces > p.target_faces {
                crate::progress::tick(nf - faces, p1_need);
                let Some(c) = heap.pop() else { break };
                let (a, b) = (c.a, c.b);
                if ver[a as usize] != c.va || ver[b as usize] != c.vb {
                    continue;
                }
                let shared: Vec<u32> = vt[a as usize]
                    .iter()
                    .copied()
                    .filter(|&f| falive[f as usize] && tris[f as usize].contains(&b))
                    .collect();
                if shared.is_empty() || floor.as_ref().is_some_and(|f| f.is_frozen(shared[0])) {
                    continue;
                }
                if !allow_topo && shared.len() > 2 {
                    detail.recovery_refusals.nonmanifold_edge += 1;
                    continue;
                }
                if edge_blocked_by_lock(a, b, &is_bnd_v, &is_locked) {
                    st.refused += 1;
                    detail.recovery_refusals.locked += 1;
                    continue;
                }
                if !allow_topo {
                    nbr_a.clear();
                    nbr_b.clear();
                    for &f in &vt[a as usize] {
                        if falive[f as usize] {
                            nbr_a.extend(tris[f as usize].iter().filter(|&&x| x != a));
                        }
                    }
                    for &f in &vt[b as usize] {
                        if falive[f as usize] {
                            nbr_b.extend(tris[f as usize].iter().filter(|&&x| x != b));
                        }
                    }
                    nbr_a.sort_unstable();
                    nbr_a.dedup();
                    nbr_b.sort_unstable();
                    nbr_b.dedup();
                    let common = nbr_a.iter().filter(|x| nbr_b.binary_search(x).is_ok()).count();
                    let bnd_edge = shared.len() == 1;
                    if common != shared.len() || (pos_link && coincident_conflict(a, b, &nbr_a, &nbr_b, &pos)) {
                        st.refused += 1;
                        detail.recovery_refusals.link_condition += 1;
                        continue;
                    }
                    if !bnd_edge && is_bnd_v[a as usize] && is_bnd_v[b as usize] {
                        st.refused += 1;
                        detail.recovery_refusals.boundary_pinch += 1;
                        continue;
                    }
                }
                // Identify duplicate / opposite-winding faces that would collide after `b -> a` (stages 2-3).
                let mut folded_drop: Vec<u32> = Vec::new();
                if allow_topo {
                    // Collect all distinct live non-shared faces incident to `a` or `b`.
                    let mut inc: Vec<u32> = Vec::with_capacity(vt[a as usize].len() + vt[b as usize].len());
                    for &f in vt[a as usize].iter().chain(vt[b as usize].iter()) {
                        if falive[f as usize] && !shared.contains(&f) {
                            inc.push(f);
                        }
                    }
                    inc.sort_unstable();
                    inc.dedup();
                    // Group by post-collapse sorted other-two vertices `(lo, hi)` (all contain `a`).
                    let mut keyed: Vec<((u32, u32), bool, u32)> = Vec::with_capacity(inc.len());
                    for f in inc {
                        let t = tris[f as usize];
                        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                            continue;
                        }
                        let nt = t.map(|x| if x == b { a } else { x });
                        let (x, y) = if nt[0] == a {
                            (nt[1], nt[2])
                        } else if nt[1] == a {
                            (nt[2], nt[0])
                        } else {
                            (nt[0], nt[1])
                        };
                        let (lo, hi, ori) = if x < y { (x, y, true) } else { (y, x, false) };
                        keyed.push(((lo, hi), ori, f));
                    }
                    keyed.sort_unstable_by_key(|&(k, _, f)| (k, f));
                    let mut i = 0;
                    while i < keyed.len() {
                        let mut j = i + 1;
                        while j < keyed.len() && keyed[j].0 == keyed[i].0 {
                            j += 1;
                        }
                        if j - i >= 2 {
                            let mut pos_f: Vec<u32> = Vec::new();
                            let mut neg_f: Vec<u32> = Vec::new();
                            for &(_, ori, f) in &keyed[i..j] {
                                if ori { pos_f.push(f); } else { neg_f.push(f); }
                            }
                            let pairs = pos_f.len().min(neg_f.len());
                            for (&pf, &nf) in pos_f.iter().zip(&neg_f) {
                                folded_drop.push(pf);
                                folded_drop.push(nf);
                            }
                            for &f in pos_f.iter().skip(pairs + 1) {
                                folded_drop.push(f);
                            }
                            for &f in neg_f.iter().skip(pairs + 1) {
                                folded_drop.push(f);
                            }
                        }
                        i = j;
                    }
                    folded_drop.sort_unstable();
                }
                let total_drop = shared.len() + folded_drop.len();
                // FYM-DC3f: the part guard first, so emptying the last part is counted as a part refusal
                if let Some(ps) = parts.as_mut() {
                    if ps.refuses(shared[0], total_drop) {
                        st.refused += 1;
                        continue;
                    }
                }
                if p.target_faces >= 1 && faces <= total_drop {
                    st.refused += 1;
                    detail.recovery_refusals.degenerate_face += 1;
                    continue;
                }
                let is_dropped = |g: u32| shared.contains(&g) || folded_drop.binary_search(&g).is_ok();
                // FYM-DC3f: a guarded closed part stays closed even when an open part elsewhere disarms `keep_closed`
                let part_closed = parts.as_ref().is_some_and(|ps| ps.closure_guarded(shared[0]));
                if (keep_closed || part_closed) && !collapse_keeps_closed(a, b, &tris, &falive, &vt, &is_dropped) {
                    st.refused += 1;
                    detail.recovery_refusals.opens_closed += 1;
                    continue;
                }
                if !is_locked.is_empty() {
                    let endpoint_locked = is_locked[a as usize] || is_locked[b as usize];
                    let endpoint_orphaned = endpoint_locked
                        && !vt[a as usize]
                            .iter()
                            .chain(vt[b as usize].iter())
                            .any(|&g| falive[g as usize] && !is_dropped(g));
                    let opposite_orphaned = shared.iter().chain(folded_drop.iter()).any(|&f| {
                        tris[f as usize].iter().any(|&w| {
                            w != a
                                && w != b
                                && is_locked[w as usize]
                                && !vt[w as usize].iter().any(|&g| falive[g as usize] && !is_dropped(g))
                        })
                    });
                    if endpoint_orphaned || opposite_orphaned {
                        st.refused += 1;
                        detail.recovery_refusals.locked += 1;
                        continue;
                    }
                }
                if let Some(cc) = ctl.as_mut() {
                    if let Err(r) = cc.check_drop(a, b, &shared, &folded_drop, &vt, &tris, &falive) {
                        st.refused += 1;
                        cc.count(r, false);
                        continue;
                    }
                    if let Err(r) = cc.pre_check(a, b, &is_bnd_v, &is_locked).and_then(|()| cc.check_inf_merge(a, b, &vt, &tris, &falive)) {
                        st.refused += 1;
                        cc.count(r, false);
                        continue;
                    }
                }
                // Try QEM candidate placements in ascending quadric cost order.
                let (_, mut cands) = place_cands(&q, &pos, a, b, &zone, &is_locked, ctl.as_ref());
                if let Some(cc) = ctl.as_mut() {
                    // FYM-X2: drop the placements an along-curve collapse may not take (tolerance / closed minimum)
                    let mut last = None;
                    cands.retain(|&np| match cc.post_check(a, b, keep_a_for(a, b, np, &pos, &is_locked)) {
                        Ok(()) => true,
                        Err(r) => {
                            last = Some(r);
                            false
                        }
                    });
                    if cands.is_empty() {
                        st.refused += 1;
                        cc.count(last.expect("a refused placement"), false);
                        continue;
                    }
                }
                let check_placement = |np: V3, min_cos: f64| -> u8 {
                    if let Some(pl) = pos_link_state.as_ref() {
                        if pl.placement_conflict(a, b, np, shared.len(), &is_bnd_v, &pos, &tris, &vt, &falive, is_dropped) {
                            return 3;
                        }
                    }
                    for &v in &[a, b] {
                        for &f in &vt[v as usize] {
                            let f_idx = f as usize;
                            if !falive[f_idx] || is_dropped(f) {
                                continue;
                            }
                            let t = tris[f_idx];
                            let old = fnorm(&pos, t);
                            let pts = t.map(|x| if x == a || x == b { np } else { pos[x as usize] });
                            let new = tri_normal_raw(pts[0], pts[1], pts[2]);
                            let (lo, ln) = (norm(old), norm(new));
                            if ln <= 1e-12 * lo.max(1e-300) || ln == 0.0 {
                                return 1;
                            }
                            if dot(old, new) < min_cos * lo * ln {
                                return 2;
                            }
                        }
                    }
                    0
                };
                // FYM-DC3 / DC3f: a guarded closed part keeps its input volume sign (not flat, not inside out)
                let part_c = shared[0];
                let mut check_placement = |np: V3, min_cos: f64| -> u8 {
                    let r = check_placement(np, min_cos);
                    if r == 0 {
                        if let Some(ps) = parts.as_ref() {
                            if !ps.volume_ok(part_c, a, b, np, &pos, &tris, &vt, &falive, &is_dropped) {
                                return 4;
                            }
                        }
                        if !drift.allows(part_c, a, b, np, &pos, &tris, &vt, &falive, &is_dropped) {
                            return 5;
                        }
                        if p.guard_folds && faces <= folds::MAX_FACES {
                            let view = screen.get_or_insert_with(|| folds::Screen::new(&pos, &tris, &falive));
                            if !view.accept(a, b, np, &pos, &tris, &vt, &falive, is_dropped) {
                                return 6;
                            }
                        }
                    }
                    r
                };
                let mut chosen: Option<V3> = None;
                let mut last_fail: u8 = 0;
                // FYM-DC3f: did any otherwise legal placement fail only by the part volume check?
                let mut vol_veto = false;
                let mut drift_veto = false;
                for &cand_p in &cands {
                    let r = check_placement(cand_p, cos_stall);
                    if r == 0 {
                        chosen = Some(cand_p);
                        break;
                    }
                    vol_veto |= r == 4;
                    drift_veto |= r == 5;
                    last_fail = r;
                }
                if chosen.is_none() && allow_flip_fallback {
                    for &cand_p in &cands {
                        let r = check_placement(cand_p, -1.0);
                        if r == 0 {
                            chosen = Some(cand_p);
                            break;
                        }
                        vol_veto |= r == 4;
                        drift_veto |= r == 5;
                        last_fail = r;
                    }
                }
                let Some(np) = chosen else {
                    st.refused += 1;
                    // Attribute guarded retries to the last actual placement,
                    // not a volume veto on an earlier candidate. Keep legacy
                    // volume priority when the fold guard is off.
                    if p.guard_folds {
                        drift_veto = last_fail == 5;
                        vol_veto = last_fail == 4;
                    }
                    if drift_veto {
                        report.refused_volume_drift += 1;
                        continue;
                    }
                    match (vol_veto, parts.as_mut()) {
                        (true, Some(ps)) => ps.rep.refused_inverts_part += 1,
                        _ => match last_fail {
                            1 => detail.recovery_refusals.degenerate_face += 1,
                            3 => detail.recovery_refusals.link_condition += 1,
                            6 => detail.recovery_refusals.visible_fold += 1,
                            _ => detail.recovery_refusals.normal_flip += 1,
                        },
                    }
                    continue;
                };
                // FYM-FIX319: the bound holds in the recovery too
                if floor.as_mut().is_some_and(|f| !f.take(a, b, np, &pos, &tris, &vt, &falive, &is_dropped)) {
                    screen = None;
                    if floor.as_ref().is_some_and(VolumeFloor::all_frozen) {
                        break 'stages;
                    }
                    continue;
                }
                if let Some(cc) = ctl.as_mut() {
                    let keep_a = keep_a_for(a, b, np, &pos, &is_locked);
                    if cc.has_mult() {
                        live_nbrs(&vt, &tris, &falive, a, &mut nbr_a);
                        live_nbrs(&vt, &tris, &falive, b, &mut nbr_b);
                    }
                    cc.apply(a, b, keep_a, &nbr_a, &nbr_b);
                }
                // Apply contraction `b -> a` at `np`
                let disp = dist(pos[a as usize], np).max(dist(pos[b as usize], np));
                detail.max_collapse_disp = detail.max_collapse_disp.max(disp);
                detail.sum_collapse_disp_sq += disp * disp;
                let actual_cost = Quadric::sum(&q[a as usize], &q[b as usize]).eval(np).max(0.0);
                if actual_cost > 0.0 {
                    let tr = (q[a as usize].0[0] + q[a as usize].0[4] + q[a as usize].0[7])
                        + (q[b as usize].0[0] + q[b as usize].0[4] + q[b as usize].0[7]);
                    if tr > 0.0 {
                        detail.max_norm_error_sq = detail.max_norm_error_sq.max(actual_cost / tr);
                    }
                }
                st.max_error = st.max_error.max(actual_cost);
                if c.cost < 0.0 {
                    st.short_collapses += 1;
                }
                let vdelta = parts.as_ref().map_or(0.0, |ps| ps.vol_delta(ps.part(shared[0]), a, b, np, &pos, &tris, &vt, &falive, &is_dropped));
                drift.apply(shared[0], a, b, np, &pos, &tris, &vt, &falive, &is_dropped);
                for &f in &shared {
                    falive[f as usize] = false;
                    faces -= 1;
                }
                for &f in &folded_drop {
                    if falive[f as usize] {
                        falive[f as usize] = false;
                        faces -= 1;
                    }
                }
                if let Some(ps) = parts.as_mut() {
                    ps.dropped(shared[0], total_drop, stage, vdelta);
                }
                let moved: Vec<u32> = vt[b as usize].iter().copied().filter(|&f| falive[f as usize]).collect();
                for &f in &moved {
                    for x in tris[f as usize].iter_mut() {
                        if *x == b {
                            *x = a;
                        }
                    }
                }
                let mut na: Vec<u32> = vt[a as usize].iter().copied().filter(|&f| falive[f as usize]).collect();
                na.extend(moved);
                na.sort_unstable();
                na.dedup();
                vt[a as usize] = na;
                vt[b as usize].clear();
                if let Some(pl) = pos_link_state.as_mut() {
                    pl.apply_collapse(a, b, pos[a as usize], pos[b as usize], np, !vt[a as usize].is_empty());
                }
                pos[a as usize] = np;
                let qb = q[b as usize];
                q[a as usize].add(&qb);
                is_bnd_v[a as usize] |= is_bnd_v[b as usize];
                zone[a as usize] |= zone[b as usize];
                if !is_locked.is_empty() {
                    is_locked[a as usize] |= is_locked[b as usize];
                }
                ver[a as usize] += 1;
                ver[b as usize] += 1;
                st.collapses += 1;
                detail.stage_collapses[stage] += 1;
                report.collapses += 1;
                let mut ns: Vec<u32> = vt[a as usize]
                    .iter()
                    .filter(|&&f| falive[f as usize])
                    .flat_map(|&f| tris[f as usize])
                    .filter(|&x| x != a)
                    .collect();
                ns.sort_unstable();
                ns.dedup();
                for x in ns {
                    if edge_blocked_by_lock(a, x, &is_bnd_v, &is_locked) {
                        continue;
                    }
                    if ctl.as_ref().is_some_and(|c| c.mult(a, x) == f64::INFINITY) {
                        continue;
                    }
                    heap.push(make_rec_cand(&q, &pos, &ver, a, x, &zone, &is_locked, ctl.as_ref()), &pos, &ver);
                }
            }
        }
        st.recovery = Some(report);
    }
    // FYM-FIX345: an error bound stop leaves allowed collapses queued: it is not a volume stop, also with parts frozen
    if faces > p.target_faces && !guard_stop {
        st.volume_floor = floor.as_ref().filter(|f| f.n_frozen > 0).map(|f| f.stop(&falive));
    }
    detail.volume = volume.and_then(|v| v.report(&pos, &tris, &falive));
    if let Some(ps) = parts.take() {
        detail.parts = Some(ps.finish(&pos, &tris, &falive));
    }
    let tris_out: Vec<[u32; 3]> = tris.iter().enumerate().filter(|(f, _)| falive[*f]).map(|(_, t)| *t).collect();
    let mut out = TriMesh::new(pos, tris_out);
    out.remove_unreferenced();
    st.faces_out = out.n_faces();
    st.seconds = t0.elapsed().as_secs_f64();
    if p.stall_guard.is_some() {
        st.target_faces = Some(p.target_faces);
        st.budget_reached = Some(st.faces_out <= p.target_faces);
        st.stopped = Some(
            if guard_stop {
                "error_bound"
            } else if st.faces_out <= p.target_faces {
                "target"
            } else {
                "no_legal_collapse"
            }
            .into(),
        );
    }
    if let (Some(cc), Some((chi, n_bnd, manifold, l))) = (ctl, lb_info) {
        let mut rep = cc.finish(&tris, &falive);
        rep.stalled_locked = if rep.locked_vertices > 0 { detail.stalled_edges.locked } else { 0 };
        rep.budget_reached = st.faces_out <= p.target_faces;
        let topo_kept = !(p.stall_recovery && p.stall_allow_topology_change);
        rep.lower_bound_faces = (manifold && topo_kept).then(|| {
            let l = l as i64;
            let lb = if n_bnd == 0 { 2 * l - 2 * chi } else { l - 2 * chi };
            lb.max(0) as usize
        });
        if let Some(v) = st.volume_floor {
            let frozen = match (v.parts_frozen, v.faces_frozen) {
                (Some(n), Some(f)) => format!(", {n} part(s) frozen at it hold {f} faces"),
                _ => String::new(),
            };
            rep.message = format!("target_faces {} not reached: {} faces remain (stopped at the volume bound, lowest part volume ratio {:.3}{frozen})", p.target_faces, st.faces_out, v.part_ratio);
        } else if !rep.budget_reached {
            rep.message = format!(
                "target_faces {} not reached: {} faces remain; {}live edges blocked by the controls when strict QEM stalled: {} by locked vertices, {} by an \"inf\" edge cost, {} by protected curves; by the other guards: {} (stalled_edges)",
                p.target_faces,
                st.faces_out,
                match rep.lower_bound_faces {
                    Some(lb) => format!("the {l} locked vertices allow no fewer than {lb} faces; "),
                    None => String::new(),
                },
                rep.stalled_locked,
                rep.stalled_edge_inf,
                rep.stalled_curve,
                detail.stalled_edges.total() - detail.stalled_edges.locked
            );
        }
        detail.controls = Some(rep);
    }
    detail.face_alive = falive;
    Ok((out, st, detail))
}

/// The position key of the watertight check (`watertight::position_welded`: bit-identical f32, +0 == -0).
fn f32_key(p: V3) -> [u32; 3] {
    p.map(|x| {
        let f = x as f32;
        if f == 0.0 { 0 } else { f.to_bits() }
    })
}

/// FYM-C2: does the input hold two distinct vertices at one (f32) position?
fn has_coincident_vertices(pos: &[V3]) -> bool {
    let mut k: Vec<[u32; 3]> = pos.iter().map(|p| f32_key(*p)).collect();
    k.sort_unstable();
    k.windows(2).any(|w| w[0] == w[1])
}

/// FYM-C2: the link condition in position space. Collapsing `a`-`b` joins the neighbours of both; when a neighbour of
/// one end and a DIFFERENT neighbour of the other end sit at one position, the merged vertex gets two edges that the
/// position weld of the watertight check makes one edge with four faces (index topology stays manifold, so the index
/// link condition cannot see it: `fymesher decimate` of the closed 4.9 M `clean close: outer` result to 200k ended
/// with 1 non-manifold edge, exit 3). `nbr_a` / `nbr_b` are sorted and deduplicated.
fn coincident_conflict(a: u32, b: u32, nbr_a: &[u32], nbr_b: &[u32], pos: &[V3]) -> bool {
    let ka: Vec<([u32; 3], u32)> =
        nbr_a.iter().filter(|&&x| x != b).map(|&x| (f32_key(pos[x as usize]), x)).collect();
    nbr_b.iter().filter(|&&y| y != a && nbr_a.binary_search(&y).is_err()).any(|&y| {
        let ky = f32_key(pos[y as usize]);
        ka.iter().any(|&(k, x)| k == ky && x != y)
    })
}

/// FYM-DC3g: the f32 seam weld [`try_decimate_detailed`] runs on `m` with plain QEM settings (no attributes, locks,
/// controls, min-edge zone or crease set: the `--keep-components` settings): `Some((welded, face_map))` exactly when
/// the input has f32-coincident vertices, is watertight by position (WT1) and has index boundary edges (the same three
/// tests, in the same order, as the recursion), else `None`. The caller compares it with
/// [`DecimateDetail::seam_weld_face_map`] after the run (a mismatch means the prediction is stale: fail closed).
pub(crate) fn seam_weld_lineage(m: &TriMesh) -> Option<(TriMesh, Vec<usize>)> {
    if !(has_coincident_vertices(&m.positions) && crate::watertight::topo_summary(m).watertight) {
        return None;
    }
    let et = EdgeTable::build(&m.triangles);
    if !(0..et.len()).any(|e| et.degree(e) == 1) {
        return None;
    }
    Some(f32_weld_pinch_split(&m.positions, &m.triangles))
}

/// FYM-C2v: weld `f32`-coincident vertices (`watertight::position_welded`'s key) and split any resulting pinch
/// vertices, returning `(welded_mesh, face_map)` where `welded_mesh.triangles[k]` came from `src_tris[face_map[k]]`.
fn f32_weld_pinch_split(src_pos: &[V3], src_tris: &[[u32; 3]]) -> (TriMesh, Vec<usize>) {
    let mut ids: std::collections::HashMap<[u32; 3], u32> = std::collections::HashMap::with_capacity(src_pos.len());
    let mut pos = Vec::with_capacity(src_pos.len());
    let remap: Vec<u32> = src_pos
        .iter()
        .map(|p| {
            *ids.entry(f32_key(*p)).or_insert_with(|| {
                pos.push(*p);
                (pos.len() - 1) as u32
            })
        })
        .collect();
    let mut tris = Vec::with_capacity(src_tris.len());
    let mut face_map = Vec::with_capacity(src_tris.len());
    for (f, t) in src_tris.iter().enumerate() {
        let nt = [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]];
        if nt[0] != nt[1] && nt[1] != nt[2] && nt[0] != nt[2] {
            tris.push(nt);
            face_map.push(f);
        }
    }
    let mut w = TriMesh::new(pos, tris);
    w.split_pinch_vertices();
    (w, face_map)
}

/// FYM-C2v: live `f32_key -> vertex ids` index for the complete position-space link condition on watertight inputs:
/// catches endpoint-onto-coincident-vertex edge merges (two solids touching along an edge where one side is
/// subdivided), f32-degenerate surviving triangles, stage 2-3 neighbour collisions, and un-preweldable index seams.
struct PosLink {
    at: std::collections::HashMap<[u32; 3], Vec<u32>>,
    has_index_boundaries: bool,
}

impl PosLink {
    fn new(pos: &[V3], vt: &[Vec<u32>], has_index_boundaries: bool) -> Self {
        let mut at: std::collections::HashMap<[u32; 3], Vec<u32>> = std::collections::HashMap::with_capacity(pos.len());
        for (v, p) in pos.iter().enumerate() {
            if !vt[v].is_empty() {
                at.entry(f32_key(*p)).or_default().push(v as u32);
            }
        }
        Self { at, has_index_boundaries }
    }

    #[allow(clippy::too_many_arguments)]
    fn placement_conflict(
        &self,
        a: u32,
        b: u32,
        np: V3,
        shared_len: usize,
        is_bnd_v: &[bool],
        pos: &[V3],
        tris: &[[u32; 3]],
        vt: &[Vec<u32>],
        falive: &[bool],
        is_dropped: impl Fn(u32) -> bool,
    ) -> bool {
        let k_new = f32_key(np);
        if self.has_index_boundaries {
            if shared_len == 1 {
                return true;
            }
            if (is_bnd_v[a as usize] && k_new != f32_key(pos[a as usize]))
                || (is_bnd_v[b as usize] && k_new != f32_key(pos[b as usize]))
            {
                return true;
            }
        }
        let mut surv_nbrs: Vec<([u32; 3], u32)> = Vec::new();
        for &v in &[a, b] {
            for &f in &vt[v as usize] {
                if !falive[f as usize] || is_dropped(f) {
                    continue;
                }
                let t = tris[f as usize];
                let keys = t.map(|x| if x == a || x == b { k_new } else { f32_key(pos[x as usize]) });
                if keys[0] == keys[1] || keys[1] == keys[2] || keys[0] == keys[2] {
                    return true;
                }
                for &x in &t {
                    if x != a && x != b {
                        surv_nbrs.push((f32_key(pos[x as usize]), x));
                    }
                }
            }
        }
        surv_nbrs.sort_unstable();
        surv_nbrs.dedup();
        if surv_nbrs.windows(2).any(|w| w[0].0 == w[1].0) {
            return true;
        }
        if let Some(zs) = self.at.get(&k_new) {
            for &z in zs {
                if z == a || z == b {
                    continue;
                }
                for &f in &vt[z as usize] {
                    if !falive[f as usize] || is_dropped(f) {
                        continue;
                    }
                    for &w in &tris[f as usize] {
                        if w != z && w != a && w != b {
                            let kw = f32_key(pos[w as usize]);
                            if surv_nbrs.binary_search_by_key(&kw, |&(k, _)| k).is_ok() {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    fn apply_collapse(&mut self, a: u32, b: u32, old_pa: V3, old_pb: V3, np: V3, a_alive: bool) {
        for (v, old_p) in [(a, old_pa), (b, old_pb)] {
            let k = f32_key(old_p);
            if let Some(vec) = self.at.get_mut(&k) {
                if let Some(idx) = vec.iter().position(|&x| x == v) {
                    vec.swap_remove(idx);
                }
                if vec.is_empty() {
                    self.at.remove(&k);
                }
            }
        }
        if a_alive {
            self.at.entry(f32_key(np)).or_default().push(a);
        }
    }
}

/// FYM-E1 diagnostic: append one decimation call's accepted-collapse trajectory to the CSV at `path`
/// (`call,pass,faces,cost,err_rel,refused_since_prev`; `err_rel` = sqrt(QEM error / trace) / bbox diagonal).
/// Errors are ignored: this is a measurement hook, never part of the output.
fn write_trace(path: &std::ffi::OsStr, faces_in: usize, target: usize, tr: &[(usize, usize, f64, f64, usize)]) {
    use std::io::Write;
    static CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let call = CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let Ok(f) = std::fs::OpenOptions::new().create(true).append(true).open(path) else { return };
    let mut w = std::io::BufWriter::new(f);
    let _ = writeln!(w, "#call={call},faces_in={faces_in},target={target}");
    for &(pass, faces, cost, e, r) in tr {
        let _ = writeln!(w, "{call},{pass},{faces},{cost:e},{e:e},{r}");
    }
}

/// The sorted, deduplicated live neighbours of `v` into `out`.
fn live_nbrs(vt: &[Vec<u32>], tris: &[[u32; 3]], falive: &[bool], v: u32, out: &mut Vec<u32>) {
    out.clear();
    for &f in &vt[v as usize] {
        if falive[f as usize] {
            out.extend(tris[f as usize].iter().filter(|&&x| x != v));
        }
    }
    out.sort_unstable();
    out.dedup();
}

/// Fallible QEM decimation: validates `face_weights` and `locked` before any work.
pub fn try_decimate(m: &TriMesh, p: &DecimateParams) -> crate::Result<(TriMesh, DecimateStats)> {
    let (out, st, _) = try_decimate_detailed(m, p)?;
    Ok((out, st))
}

/// Decimate `m` to about `p.target_faces` triangles.
///
/// Callers supplying `face_weights` or `locked` that need typed validation errors should call [`try_decimate`].
pub fn decimate(m: &TriMesh, p: &DecimateParams) -> (TriMesh, DecimateStats) {
    try_decimate(m, p).expect("invalid DecimateParams (face_weights / locked); use decimate::try_decimate for typed validation")
}

/// The clean feature chains of a mesh: the voting detector's edges minus the cluster bands (`field::split_clusters`
/// with `cluster_hops`), the edges a working copy may lock as creases.
pub fn clean_chains(m: &TriMesh, vp: &crate::features::VotingParams, cluster_hops: usize) -> crate::FeatureSet {
    clean_chains_thin(m, vp, cluster_hops, 0)
}

/// rework-2 (V-FYMESHER-M2.2 MUST (M2)): `thin_rounds` > 0 thins the voting bands first (`features::thin_bands`, the
/// field stage's rule) and only then splits the clusters: the rims' and bungs' single-line creases survive as chains
/// the QEM can lock (`split_clusters` alone stripped 71.5 % of them).
pub fn clean_chains_thin(m: &TriMesh, vp: &crate::features::VotingParams, cluster_hops: usize, thin_rounds: usize) -> crate::FeatureSet {
    let fs = crate::features::detect_features_voting(m, vp, None);
    let fs = if thin_rounds > 0 && cluster_hops > 0 { crate::features::thin_bands(m, &fs, cluster_hops, 3, thin_rounds).0 } else { fs };
    crate::field::split_clusters(m, &fs, cluster_hops).0
}

/// rework-2: the crevice / fold zone of a mesh: vertices within `rings` rings of a fold edge (dihedral > `fold_deg`) or
/// of a cone vertex (|angle defect| > `cone_deg`).
pub fn crevice_zone(m: &TriMesh, fold_deg: f64, cone_deg: f64, rings: usize) -> Vec<bool> {
    let et = EdgeTable::build(&m.triangles);
    let none = vec![false; m.n_verts()];
    let (folds, cones) = crate::fair::defects(m, &et, fold_deg, cone_deg, &none);
    let mut z = none;
    let mut front: Vec<u32> = Vec::new();
    for &(a, b) in &folds {
        for v in [a, b] {
            if !z[v as usize] {
                z[v as usize] = true;
                front.push(v);
            }
        }
    }
    for &v in &cones {
        if !z[v as usize] {
            z[v as usize] = true;
            front.push(v);
        }
    }
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
    for &k in &et.keys {
        let (a, b) = crate::edges::unkey(k);
        nb[a as usize].push(b);
        nb[b as usize].push(a);
    }
    for _ in 0..rings {
        let mut nx = Vec::new();
        for &v in &front {
            for &w in &nb[v as usize] {
                if !z[w as usize] {
                    z[w as usize] = true;
                    nx.push(w);
                }
            }
        }
        front = nx;
    }
    z
}

/// How a working copy picks its QEM crease edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CreaseMode {
    /// Every edge above `crease_deg` (M1 / M2 behaviour).
    Dihedral,
    /// Only the clean feature chains of the input (`clean_chains`).
    Chains,
    /// No crease planes (boundaries only).
    None,
}

/// S1b working copy (rework-1): QEM to `target_faces` with the chosen crease edges, then defect fairing (folds and
/// cones, `fair::fair_defects`) against the output's own clean chains.
#[derive(Clone, Debug, Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WorkParams {
    pub target_faces: usize,
    pub creases: CreaseMode,
    pub crease_deg: f64,
    pub crease_weight: f64,
    /// Short-edge priority (DecimateParams::min_edge) as a fraction of the target's equilateral edge length
    /// sqrt(4 A / (sqrt(3) target_faces)). 0 = off.
    pub min_edge_rel: f64,
    /// DecimateParams::min_angle_deg for the working copy.
    pub min_angle_deg: f64,
    pub cluster_hops: usize,
    /// Fair the input before the QEM as well (off: every cap re-evaluates the whole mesh, > 4 min on the 200 k copy).
    pub fair_input: bool,
    pub fair: bool,
    pub fair_params: crate::fair::FairParams,
    /// rework-2 (MUST (M2)): thin the voting bands before the cluster split when picking the QEM crease chains (rounds of
    /// `features::thin_bands`; 0 = rework-1's `clean_chains`).
    pub thin_chains: usize,
    /// rework-2: flip fold edges open before the fairing (`fair::flip_folds`, moves no vertex).
    pub fold_flips: bool,
    /// rework-2 (MUST (M2)): restrict the short-edge priority to the input's crevice / fold zone (`crevice_zone`: folds
    /// > `zone_fold_deg`, cones > `zone_cone_deg`, dilated by `zone_rings`). `zone_rings` < 0 = everywhere (rework-1).
    pub zone_rings: i64,
    pub zone_fold_deg: f64,
    pub zone_cone_deg: f64,
    /// rework-2 (MUST (M2)): bound on any fairing step's vertex shift as a fraction of the target edge (sets
    /// `FairParams::max_shift`); 0 = no bound.
    pub max_shift_rel: f64,
    /// rework-2 (MUST (M1)): components with at most this many faces are dropped from the input and the output
    /// (`fair::drop_confetti`). 0 = off.
    pub confetti_faces: usize,
}

impl Default for WorkParams {
    fn default() -> Self {
        // rework-2 measured defaults (docs/STATUS.md §M2.7, sweep out/m2r2_v01/sw8): the gate copy is 16 k faces (CLI
        // --target-faces); creases = the THINNED clean chains at weight 0.5; short edges < 0.5 x the target edge first
        // only within 1 ring of the input's folds / cones > 25 deg; fold flips + valence-3 pit removal; fairing toward
        // |K| <= 40 deg with every vertex kept within 0.2 x the target edge (~3.6 mm) of where it was, caps of radius
        // <= 2. (rework-1: 20 k, chains without thinning at weight 100, short edges everywhere, unbounded fairing.)
        WorkParams { target_faces: 16_000, creases: CreaseMode::Chains, crease_deg: 35.0, crease_weight: 0.5, min_edge_rel: 0.5, min_angle_deg: 1.0, cluster_hops: 2,
            fair_input: false, fair: true,
            fair_params: crate::fair::FairParams { cone_deg: 40.0, cap_ring_max: 2, ..Default::default() }, confetti_faces: 4,
            thin_chains: 8, fold_flips: true, zone_rings: 1, zone_fold_deg: 150.0, zone_cone_deg: 25.0, max_shift_rel: 0.2 }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct WorkStats {
    pub input_chain_edges: usize,
    pub fair_input: Option<crate::fair::FairStats>,
    pub decimate: DecimateStats,
    pub output_chain_edges: usize,
    pub sliver_flips: usize,
    pub fold_flips: usize,
    pub valence3_removed: usize,
    pub fair: Option<crate::fair::FairStats>,
    pub zone_vertices: usize,
    pub confetti_faces_dropped: usize,
    pub f32_zero_area_faces: usize,
    pub seconds: f64,
}

pub fn working_copy(m: &TriMesh, wp: &WorkParams) -> (TriMesh, WorkStats) {
    let t0 = std::time::Instant::now();
    let mut st = WorkStats::default();
    let vp = crate::features::VotingParams::default();
    let mut src = std::borrow::Cow::Borrowed(m);
    if wp.confetti_faces > 0 {
        let mut mm = m.clone();
        let n = crate::fair::drop_confetti(&mut mm, wp.confetti_faces);
        if n > 0 {
            st.confetti_faces_dropped += n;
            src = std::borrow::Cow::Owned(mm);
        }
    }
    if wp.fair_input {
        let mut mm = src.into_owned();
        let ch = {
            let _p1_nest = crate::progress::nest();
            clean_chains_thin(&mm, &vp, wp.cluster_hops, wp.thin_chains)
        };
        st.fair_input = Some(crate::fair::fair_defects(&mut mm, &ch, &wp.fair_params));
        src = std::borrow::Cow::Owned(mm);
    }
    let crease_edges = match wp.creases {
        CreaseMode::Dihedral => None,
        CreaseMode::Chains => {
            let ch = {
                let _p1_nest = crate::progress::nest();
                clean_chains_thin(&src, &vp, wp.cluster_hops, wp.thin_chains)
            };
            st.input_chain_edges = ch.edges.len();
            Some(ch.edges)
        }
        CreaseMode::None => Some(Default::default()),
    };
    let l_target = (4.0 * src.area() / (3f64.sqrt() * wp.target_faces.max(1) as f64)).sqrt();
    let mut fpar = wp.fair_params.clone();
    if wp.max_shift_rel > 0.0 {
        fpar.max_shift = wp.max_shift_rel * l_target;
    }
    let (mut out, ds) = if src.n_faces() > wp.target_faces {
        let zone = if wp.zone_rings >= 0 && wp.min_edge_rel > 0.0 {
            let z = crevice_zone(&src, wp.zone_fold_deg, wp.zone_cone_deg, wp.zone_rings as usize);
            st.zone_vertices = z.iter().filter(|&&x| x).count();
            Some(z)
        } else {
            None
        };
        decimate(&src, &DecimateParams { target_faces: wp.target_faces, crease_deg: wp.crease_deg, crease_weight: wp.crease_weight,
            crease_edges, min_edge: wp.min_edge_rel * l_target, min_angle_deg: wp.min_angle_deg, min_edge_zone: zone, ..Default::default() })
    } else {
        (src.into_owned(), DecimateStats::default())
    };
    st.decimate = ds;
    if wp.min_angle_deg > 0.0 {
        st.sliver_flips = crate::fair::flip_slivers(&mut out, wp.min_angle_deg, wp.fair_params.fold_deg, 8);
    }
    let v3_dev = if fpar.max_shift > 0.0 { fpar.max_shift } else { 0.5 * l_target };
    if wp.fold_flips {
        st.fold_flips = crate::fair::flip_folds(&mut out, wp.fair_params.fold_deg, wp.fair_params.sliver_deg, 8);
        st.valence3_removed = crate::fair::remove_valence3_defects(&mut out, wp.fair_params.fold_deg, 60.0, wp.fair_params.sliver_deg, v3_dev);
    }
    if wp.fair {
        let ch = {
            let _p1_nest = crate::progress::nest();
            clean_chains_thin(&out, &vp, wp.cluster_hops, wp.thin_chains)
        };
        st.output_chain_edges = ch.edges.len();
        st.fair = Some(crate::fair::fair_defects(&mut out, &ch, &fpar));
        if wp.fold_flips {
            st.fold_flips += crate::fair::flip_folds(&mut out, wp.fair_params.fold_deg, wp.fair_params.sliver_deg, 8);
            st.valence3_removed += crate::fair::remove_valence3_defects(&mut out, wp.fair_params.fold_deg, 60.0, wp.fair_params.sliver_deg, v3_dev);
        }
    }
    st.confetti_faces_dropped += crate::fair::drop_confetti(&mut out, wp.confetti_faces);
    st.f32_zero_area_faces = (0..out.n_faces()).filter(|&f| { let (a, b, c) = out.tri(f); crate::fair::f32_area([a, b, c]) == 0.0 }).count();
    st.seconds = t0.elapsed().as_secs_f64();
    (out, st)
}

/// FYM-DC3f: relative bound below which a closed part counts as flat (`|V| <= PART_FLAT_REL x bbox_diag^3`).
pub const PART_FLAT_REL: f64 = 1e-9;
/// FYM-DC3f: a guarded part keeps its sign when `sign(V_in) x V > PART_KEEP_REL x |V_in|`.
pub const PART_KEEP_REL: f64 = 1e-9;

/// FYM-DC3f: does volume `v` keep the sign of the input volume `v0` (`sign(v0) x v > PART_KEEP_REL x |v0|`)? NaN: no.
fn keeps_sign(v: f64, v0: f64) -> bool {
    v * v0.signum() > PART_KEEP_REL * v0.abs()
}

/// FYM-DC3f: Neumaier-compensated sum (the per-part volumes add many small terms of both signs).
#[derive(Clone, Copy, Default)]
struct KSum {
    s: f64,
    c: f64,
}

impl KSum {
    fn add(&mut self, x: f64) {
        let t = self.s + x;
        if self.s.abs() >= x.abs() {
            self.c += (self.s - t) + x;
        } else {
            self.c += (x - t) + self.s;
        }
        self.s = t;
    }
    fn get(&self) -> f64 {
        self.s + self.c
    }
}

/// signed volume of the tetrahedron (o, p0, p1, p2): positions taken relative to the part-local origin `o`, so a part far
/// from the world origin does not cancel to noise (FYM-DC3f; GPT-DC3v finding 1)
fn tet_vol_at(o: V3, p: [V3; 3]) -> f64 {
    let q = p.map(|x| sub(x, o));
    dot(q[0], cross(q[1], q[2])) / 6.0
}

/// FYM-DC3f: the parts of a triangle list: vertex-connected labels, WT1 closure (index edges: exactly two faces wound
/// oppositely, no face with a repeated vertex), a fixed part-local origin (bbox centre) and the signed volume about it
/// (compensated sum). Built once from the input; the guard, the report and [`check_kept_parts`] all use it.
#[derive(Clone, Debug)]
pub struct PartCensus {
    /// part label per face
    pub label: Vec<u32>,
    /// faces per part
    pub faces: Vec<usize>,
    pub closed: Vec<bool>,
    /// part-local origin (bbox centre of the part's vertices)
    pub origin: Vec<V3>,
    /// signed volume about `origin`
    pub volume: Vec<f64>,
    /// `|volume| <= PART_FLAT_REL x bbox_diag^3` (no orientation to protect)
    pub flat: Vec<bool>,
    /// FYM-DC3g: closed by POSITION at the census positions (exact bits): with equal positions welded, every edge of
    /// the part has two faces of this part wound oppositely and no face has a repeated corner (a corner shared with another
    /// part, e.g. split pinch copies, is allowed). [`check_kept_parts`] requires it at the written precision for every
    /// guarded part that has it here (a collision present in the input is not a new one); a part without an entry
    /// (the vector is empty in the decimator's internal census) is required to be (fail closed).
    pub pos_closed: Vec<bool>,
    /// FYM-DC3h (review GPT-DC3gr finding 1): every face of the part spans a nonzero area at the census positions
    /// (exact sign test, [`face_zero_area`]): three distinct corner positions on one line are degenerate too.
    /// [`check_kept_parts`] requires it at the written precision for every guarded part that has it here (a zero-area
    /// face present in the input is not a new one); kept apart from `pos_closed` so such an input part still has its
    /// position closure checked. Empty in the decimator's internal census (then required: fail closed).
    pub pos_nondegenerate: Vec<bool>,
}

impl PartCensus {
    pub fn of(pos: &[V3], tris: &[[u32; 3]]) -> Self {
        let mut c = Self::with_edges(pos, tris, &EdgeTable::build(tris));
        c.pos_closed = position_closed(pos, tris, &c.label, c.n_parts());
        c.pos_nondegenerate = position_nondegenerate(pos, tris, &c.label, c.n_parts());
        c
    }
    pub(crate) fn with_edges(pos: &[V3], tris: &[[u32; 3]], et: &EdgeTable) -> Self {
        let (label, faces) = crate::edges::face_components_by_vertex(tris, pos.len(), |_| true);
        let n = faces.len();
        let mut closed = vec![true; n];
        for e in 0..et.len() {
            let s = et.incidences(e);
            if s.len() != 2 || EdgeTable::forward(tris, s[0]) == EdgeTable::forward(tris, s[1]) {
                for &inc in s {
                    closed[label[(inc >> 2) as usize] as usize] = false;
                }
            }
        }
        let mut lo = vec![[f64::INFINITY; 3]; n];
        let mut hi = vec![[f64::NEG_INFINITY; 3]; n];
        for (f, t) in tris.iter().enumerate() {
            let c = label[f] as usize;
            // a face with a repeated vertex has no edge entry of its own: its part is not a clean closed surface
            if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                closed[c] = false;
            }
            for &v in t {
                let p = pos[v as usize];
                for k in 0..3 {
                    lo[c][k] = lo[c][k].min(p[k]);
                    hi[c][k] = hi[c][k].max(p[k]);
                }
            }
        }
        let origin: Vec<V3> = (0..n).map(|c| [0, 1, 2].map(|k| 0.5 * (lo[c][k] + hi[c][k]))).collect();
        let mut acc = vec![KSum::default(); n];
        for (f, t) in tris.iter().enumerate() {
            let c = label[f] as usize;
            acc[c].add(tet_vol_at(origin[c], t.map(|v| pos[v as usize])));
        }
        let volume: Vec<f64> = acc.iter().map(KSum::get).collect();
        let flat = (0..n)
            .map(|c| {
                let d = norm(sub(hi[c], lo[c]));
                // NaN counts as flat
                volume[c].abs().partial_cmp(&(PART_FLAT_REL * d * d * d)) != Some(Ordering::Greater)
            })
            .collect();
        // the decimator's own census (`PartState`) never reads `pos_closed`: filled by `of` only (one hash pass less)
        PartCensus { label, faces, closed, origin, volume, flat, pos_closed: Vec::new(), pos_nondegenerate: Vec::new() }
    }
    pub fn n_parts(&self) -> usize {
        self.faces.len()
    }
    /// closed and not flat: the parts whose presence, closure and volume sign are protected
    pub fn guarded(&self, c: usize) -> bool {
        self.closed[c] && !self.flat[c]
    }
}

/// FYM-DC3g: per part (`owner[f]` = part of face `f`, `n` parts): closed by position at the positions `pos` (equal
/// bits welded, +0 == -0): every position-space edge has exactly two faces of one part, wound oppositely, and no face
/// has two equal corner positions. What a reader that welds equal positions (WT1, a GLB importer) sees.
fn position_closed(pos: &[V3], tris: &[[u32; 3]], owner: &[u32], n: usize) -> Vec<bool> {
    let mut ids: std::collections::HashMap<[u64; 3], u32> = std::collections::HashMap::with_capacity(pos.len());
    let key: Vec<u32> = pos
        .iter()
        .map(|p| {
            let k = p.map(|x| if x == 0.0 { 0 } else { x.to_bits() });
            let next = ids.len() as u32;
            *ids.entry(k).or_insert(next)
        })
        .collect();
    let kt: Vec<[u32; 3]> = tris.iter().map(|t| t.map(|v| key[v as usize])).collect();
    let mut ok = vec![true; n];
    for (f, t) in kt.iter().enumerate() {
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            ok[owner[f] as usize] = false;
        }
    }
    let et = EdgeTable::build(&kt);
    for e in 0..et.len() {
        let s = et.incidences(e);
        let good = s.len() == 2
            && EdgeTable::forward(&kt, s[0]) != EdgeTable::forward(&kt, s[1])
            && owner[(s[0] >> 2) as usize] == owner[(s[1] >> 2) as usize];
        if !good {
            for &inc in s {
                ok[owner[(inc >> 2) as usize] as usize] = false;
            }
        }
    }
    ok
}

/// FYM-DC3h: does the triangle `p` span zero area? Exact: its three axis projections all have orientation exactly 0
/// (Shewchuk's adaptive predicate, `robust::orient2d`), i.e. the cross product of its edge vectors is the zero vector
/// in exact arithmetic on the given coordinates. Repeated corners count as zero area. NaN corners: not zero (NaN is
/// not 0).
pub fn face_zero_area(p: [V3; 3]) -> bool {
    let o = |i: usize, j: usize| {
        let c = |q: V3| robust::Coord { x: q[i], y: q[j] };
        robust::orient2d(c(p[0]), c(p[1]), c(p[2]))
    };
    o(0, 1) == 0.0 && o(1, 2) == 0.0 && o(2, 0) == 0.0
}

/// FYM-DC3h: per part (`owner[f]` = part of face `f`, `n` parts): no face of the part has zero area at `pos`
/// ([`face_zero_area`]).
fn position_nondegenerate(pos: &[V3], tris: &[[u32; 3]], owner: &[u32], n: usize) -> Vec<bool> {
    let mut ok = vec![true; n];
    for (f, t) in tris.iter().enumerate() {
        if face_zero_area(t.map(|v| pos[v as usize])) {
            ok[owner[f] as usize] = false;
        }
    }
    ok
}

/// FYM-DC3f: the independent post-check of `--keep-components`, run on the mesh about to be written. `input` is the
/// census of the mesh handed to the QEM, `face_alive` its per-face survival ([`DecimateDetail::face_alive`]; the output
/// keeps the order of the surviving faces), `out` the result. With `f32_positions` the positions are rounded to `f32`
/// first (what a GLB stores). Every guarded input part must have faces in `out`, those faces must form a closed surface
/// of their own (every edge two faces of the same part, wound oppositely) and keep the input volume sign
/// (`sign(V_in) x V > PART_KEEP_REL x |V_in|`, about the part's input origin), and (FYM-DC3g) stay closed by POSITION at
/// that precision when they were in the input ([`PartCensus::pos_closed`]), and (FYM-DC3h) keep every face at nonzero
/// area at that precision when they did in the input ([`PartCensus::pos_nondegenerate`]). Returns the number of parts checked, or
/// the first failure (the caller writes nothing).
pub fn check_kept_parts(input: &PartCensus, face_alive: &[bool], out: &TriMesh, f32_positions: bool) -> Result<usize, String> {
    let nf = input.label.len();
    if face_alive.len() != nf || face_alive.iter().filter(|&&a| a).count() != out.n_faces() {
        return Err(format!(
            "the output faces cannot be traced to the input parts ({} survival flags for {nf} input faces, {} output faces)",
            face_alive.len(),
            out.n_faces()
        ));
    }
    let owner: Vec<u32> = (0..nf).filter(|&f| face_alive[f]).map(|f| input.label[f]).collect();
    let prec = if f32_positions { "f32" } else { "f64" };
    let p = |v: u32| -> V3 {
        let q = out.positions[v as usize];
        if f32_positions {
            q.map(|x| x as f32 as f64)
        } else {
            q
        }
    };
    let n = input.n_parts();
    let mut faces = vec![0usize; n];
    let mut acc = vec![KSum::default(); n];
    let mut closed = vec![true; n];
    for (k, t) in out.triangles.iter().enumerate() {
        let c = owner[k] as usize;
        faces[c] += 1;
        acc[c].add(tet_vol_at(input.origin[c], t.map(p)));
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            closed[c] = false;
        }
    }
    // FYM-DC3g: closure by position at the checked precision (GPT-DC3fr finding 2: disjoint parts whose edges round
    // onto one f32 edge are index-closed but non-manifold for any reader that welds positions)
    let wpos: Vec<V3> = (0..out.positions.len() as u32).map(p).collect();
    let pos_ok = position_closed(&wpos, &out.triangles, &owner, n);
    // FYM-DC3h (GPT-DC3gr finding 1): three distinct keys can still be collinear once rounded (zero area, a sliver a
    // reader may drop, leaving a hole); the key test above does not see it
    let area_ok = position_nondegenerate(&wpos, &out.triangles, &owner, n);
    drop(wpos);
    let et = EdgeTable::build(&out.triangles);
    for e in 0..et.len() {
        let s = et.incidences(e);
        let ok = s.len() == 2
            && EdgeTable::forward(&out.triangles, s[0]) != EdgeTable::forward(&out.triangles, s[1])
            && owner[(s[0] >> 2) as usize] == owner[(s[1] >> 2) as usize];
        if !ok {
            for &inc in s {
                closed[owner[(inc >> 2) as usize] as usize] = false;
            }
        }
    }
    let mut checked = 0;
    for c in 0..n {
        if !input.guarded(c) {
            continue;
        }
        checked += 1;
        let what = format!("closed part {c} of the input ({} faces, signed volume {:.6e})", input.faces[c], input.volume[c]);
        if faces[c] == 0 {
            return Err(format!("{what} has no face left in the output"));
        }
        if !closed[c] {
            return Err(format!("{what} is no longer a closed surface of its own in the output ({} faces)", faces[c]));
        }
        let v = acc[c].get();
        if !keeps_sign(v, input.volume[c]) {
            return Err(format!("{what} would be written flat or inside out at the output's {prec} precision (signed volume {v:.6e})"));
        }
        if input.pos_closed.get(c).copied().unwrap_or(true) && !pos_ok[c] {
            return Err(format!(
                "{what} would not be closed by position at the output's {prec} precision (an edge shared with other faces \
                 or a degenerate face once equal positions are welded, as a reader of the file does)"
            ));
        }
        if input.pos_nondegenerate.get(c).copied().unwrap_or(true) && !area_ok[c] {
            return Err(format!(
                "{what} would have a face of zero area at the output's {prec} precision (its corners on one line once \
                 rounded; a reader may drop it and open the surface)"
            ));
        }
    }
    Ok(checked)
}

/// FYM-DC3: per-part live-face counters for the part guard ([`DecimateParams::stall_keep_components`]); FYM-DC3f: from
/// the input on (strict pass 1 included), with part-local origins and the input sign per part.
struct PartState {
    guard: bool,
    census: PartCensus,
    /// live faces per part
    live: Vec<usize>,
    /// current signed volume per part (about `census.origin`)
    vol: Vec<f64>,
    rep: PartsReport,
}

impl PartState {
    fn new(pos: &[V3], tris: &[[u32; 3]], et: &EdgeTable, guard: bool) -> Self {
        let census = PartCensus::with_edges(pos, tris, et);
        let n = census.n_parts();
        let rep = PartsReport {
            guarded: guard,
            parts_in: n,
            closed_parts_in: census.closed.iter().filter(|&&c| c).count(),
            closed_parts_in_inward: (0..n).filter(|&c| census.guarded(c) && census.volume[c] < 0.0).count(),
            closed_parts_in_flat: (0..n).filter(|&c| census.closed[c] && census.flat[c]).count(),
            ..Default::default()
        };
        let (live, vol) = (census.faces.clone(), census.volume.clone());
        PartState { guard, census, live, vol, rep }
    }
    fn part(&self, f: u32) -> usize {
        self.census.label[f as usize] as usize
    }
    /// recount the live faces and volume per part when the recovery starts (exact resync; the input volume stays the
    /// reference)
    fn start_recovery(&mut self, pos: &[V3], tris: &[[u32; 3]], falive: &[bool]) {
        self.live.fill(0);
        let mut acc = vec![KSum::default(); self.live.len()];
        for (f, &l) in self.census.label.iter().enumerate() {
            if falive[f] {
                let c = l as usize;
                self.live[c] += 1;
                acc[c].add(tet_vol_at(self.census.origin[c], tris[f].map(|v| pos[v as usize])));
            }
        }
        self.vol = acc.iter().map(KSum::get).collect();
    }
    /// change of the signed volume of part `c` (the part of `a` / `b`) when `b -> a` moves to `np` and the `is_dropped`
    /// faces go
    #[allow(clippy::too_many_arguments)]
    fn vol_delta(&self, c: usize, a: u32, b: u32, np: V3, pos: &[V3], tris: &[[u32; 3]], vt: &[Vec<u32>], falive: &[bool], is_dropped: &dyn Fn(u32) -> bool) -> f64 {
        volume_delta(self.census.origin[c], a, b, np, pos, tris, vt, falive, is_dropped, &|_| true)
    }
    /// may the collapse at `np` go ahead without losing the volume sign of a guarded part (the part of face `f`)?
    #[allow(clippy::too_many_arguments)]
    fn volume_ok(&self, f: u32, a: u32, b: u32, np: V3, pos: &[V3], tris: &[[u32; 3]], vt: &[Vec<u32>], falive: &[bool], is_dropped: &dyn Fn(u32) -> bool) -> bool {
        let c = self.part(f);
        if !self.guard || !self.census.guarded(c) {
            return true;
        }
        let v0 = self.census.volume[c];
        keeps_sign(self.vol[c] + self.vol_delta(c, a, b, np, pos, tris, vt, falive, is_dropped), v0)
    }
    /// does the closure of the part of face `f` have to be checked per collapse (guarded and closed at the input)?
    fn closure_guarded(&self, f: u32) -> bool {
        self.guard && self.census.closed[self.part(f)]
    }
    /// would dropping `n` faces of the part of face `f` (all dropped faces share that part) empty a guarded part?
    fn refuses(&mut self, f: u32, n: usize) -> bool {
        let c = self.part(f);
        if self.guard && self.census.closed[c] && self.live[c] <= n {
            self.rep.refused_empties_part += 1;
            return true;
        }
        false
    }
    fn dropped(&mut self, f: u32, n: usize, stage: usize, vdelta: f64) {
        let c = self.part(f);
        self.vol[c] += vdelta;
        let was = self.live[c];
        self.live[c] = was.saturating_sub(n);
        if was > 0 && self.live[c] == 0 && self.census.closed[c] {
            self.rep.closed_parts_lost_per_stage[stage] += 1;
        }
    }
    fn finish(mut self, pos: &[V3], tris: &[[u32; 3]], falive: &[bool]) -> PartsReport {
        let nc = self.census.n_parts();
        let mut live = vec![0usize; nc];
        let mut acc = vec![KSum::default(); nc];
        for (f, t) in tris.iter().enumerate() {
            if !falive[f] {
                continue;
            }
            let c = self.part(f as u32);
            live[c] += 1;
            acc[c].add(tet_vol_at(self.census.origin[c], t.map(|v| pos[v as usize])));
        }
        let mut still_closed = vec![true; nc];
        let et = EdgeTable::build_masked(tris, |f| falive[f]);
        for e in 0..et.len() {
            let s = et.incidences(e);
            if s.len() != 2 || EdgeTable::forward(tris, s[0]) == EdgeTable::forward(tris, s[1]) {
                for &inc in s {
                    still_closed[self.part(inc >> 2)] = false;
                }
            }
        }
        for (f, t) in tris.iter().enumerate() {
            if falive[f] && (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) {
                still_closed[self.part(f as u32)] = false;
            }
        }
        let lost: usize = self.rep.closed_parts_lost_per_stage[1..].iter().sum();
        let mut out = 0;
        for c in 0..nc {
            if !self.census.closed[c] || live[c] == 0 {
                continue;
            }
            out += 1;
            if still_closed[c] {
                self.rep.closed_parts_out_closed += 1;
            }
            let v0 = self.census.volume[c];
            if !self.census.flat[c] && !keeps_sign(acc[c].get(), v0) {
                self.rep.closed_parts_out_sign_lost += 1;
            }
        }
        self.rep.closed_parts_out = out;
        // everything not lost in the recovery stages was lost before it (pass 1, or no recovery ran)
        self.rep.closed_parts_lost_per_stage[0] = self.rep.closed_parts_in - out - lost;
        self.rep
    }
}

/// FYM-FIX295: the volume of every vertex-connected component of the mesh the stall recovery starts from. Only closed,
/// not flat components are limited (an open or flat one has no volume to compare with).
struct DriftLimit {
    state: PartState,
    start: Vec<f64>,
    min_ratio: f64,
}

impl DriftLimit {
    fn new(pos: &[V3], tris: &[[u32; 3]], falive: &[bool], min_ratio: f64) -> Self {
        let live: Vec<[u32; 3]> = tris.iter().zip(falive).filter(|(_, &a)| a).map(|(t, _)| *t).collect();
        let mut state = PartState::new(pos, &live, &EdgeTable::build(&live), false);
        // face labels by the original face index (dead faces are never looked up)
        let mut it = state.census.label.iter().copied();
        let label = falive.iter().map(|&a| if a { it.next().expect("one label per live face") } else { 0 }).collect();
        state.census.label = label;
        let start = state.vol.clone();
        DriftLimit { state, start, min_ratio }
    }
    /// may the collapse at `np` go ahead: does the component of face `f` keep `min_ratio` of its volume (or lose none)?
    #[allow(clippy::too_many_arguments)]
    fn allows(&self, f: u32, a: u32, b: u32, np: V3, pos: &[V3], tris: &[[u32; 3]], vt: &[Vec<u32>], falive: &[bool], is_dropped: &dyn Fn(u32) -> bool) -> bool {
        let c = self.state.part(f);
        if self.min_ratio <= 0.0 || !self.state.census.closed[c] || self.state.census.flat[c] {
            return true;
        }
        let sign = self.start[c].signum();
        let d = sign * self.state.vol_delta(c, a, b, np, pos, tris, vt, falive, is_dropped);
        d >= 0.0 || sign * self.state.vol[c] + d >= self.min_ratio * self.start[c].abs()
    }
    #[allow(clippy::too_many_arguments)]
    fn apply(&mut self, f: u32, a: u32, b: u32, np: V3, pos: &[V3], tris: &[[u32; 3]], vt: &[Vec<u32>], falive: &[bool], is_dropped: &dyn Fn(u32) -> bool) {
        let c = self.state.part(f);
        self.state.vol[c] += self.state.vol_delta(c, a, b, np, pos, tris, vt, falive, is_dropped);
    }
}

/// FYM-WT1: would the collapse `b -> a` (dropping the faces `is_dropped` names) keep a closed mesh closed? Every edge
/// at `a` afterwards must have exactly two live faces wound oppositely, and every edge of a dropped face that does not
/// touch `a` or `b` must keep 0 or 2 live faces. `vt[v]` lists the faces at `v` (dead ones filtered by `falive`).
fn collapse_keeps_closed(a: u32, b: u32, tris: &[[u32; 3]], falive: &[bool], vt: &[Vec<u32>], is_dropped: &dyn Fn(u32) -> bool) -> bool {
    let mut inc: Vec<u32> = vt[a as usize].iter().chain(vt[b as usize].iter()).copied().filter(|&f| falive[f as usize]).collect();
    inc.sort_unstable();
    inc.dedup();
    // directed edges (a -> o) and (o -> a) over the surviving faces after the collapse
    let mut at_a: Vec<(u32, i32, i32)> = Vec::new();
    let mut far: Vec<(u32, u32)> = Vec::new();
    for &f in &inc {
        let t = tris[f as usize];
        if is_dropped(f) {
            for k in 0..3 {
                let (x, y) = (t[k], t[(k + 1) % 3]);
                if x != a && x != b && y != a && y != b {
                    far.push(if x < y { (x, y) } else { (y, x) });
                }
            }
            continue;
        }
        let nt = t.map(|x| if x == b { a } else { x });
        if nt[0] == nt[1] || nt[1] == nt[2] || nt[0] == nt[2] {
            return false;
        }
        for k in 0..3 {
            let (x, y) = (nt[k], nt[(k + 1) % 3]);
            let (o, fwd) = if x == a { (y, true) } else if y == a { (x, false) } else { continue };
            match at_a.iter_mut().find(|e| e.0 == o) {
                Some(e) => {
                    if fwd { e.1 += 1 } else { e.2 += 1 }
                }
                None => at_a.push((o, fwd as i32, (!fwd) as i32)),
            }
        }
    }
    if at_a.iter().any(|&(_, f, r)| f != 1 || r != 1) {
        return false;
    }
    far.sort_unstable();
    far.dedup();
    far.iter().all(|&(x, y)| {
        let live = vt[x as usize].iter().filter(|&&f| falive[f as usize] && !is_dropped(f) && tris[f as usize].contains(&y)).count();
        live == 0 || live == 2
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::halfedge::topology_report;
    use crate::primitives::*;

    fn qc(cost: f64, a: u32, b: u32) -> Cand {
        Cand { cost, a, b, va: 0, vb: 0, p: [0.0; 3] }
    }

    /// FYM-D3: the queue pops by (cost, edge key) except inside the `+0.0` class (shortest edge, then edge key);
    /// `-0.0` and negative (short-edge) keys stay before it, positive costs after it.
    #[test]
    fn d3_queue_order_zero_class_by_length() {
        let pos: Vec<V3> = (0..8).map(|i| [i as f64 * i as f64, 0.0, 0.0]).collect(); // |p_b - p_a| grows with ids
        let ver = vec![0u32; 8];
        let mut q = CandQueue::with_capacity(4, 0, false);
        q.legacy_ties = false;
        for c in [qc(0.5, 0, 1), qc(0.0, 0, 7), qc(0.0, 5, 6), qc(-0.0, 6, 7), qc(-1.0, 2, 3), qc(0.0, 1, 2), qc(1e-300, 0, 2)] {
            q.push(c, &pos, &ver);
        }
        assert_eq!(q.len(), 7);
        let got: Vec<(u32, u32)> = std::iter::from_fn(|| q.pop()).map(|c| (c.a, c.b)).collect();
        // -1, -0.0, then +0.0 by length: (1,2) len 3, (5,6) len 11, (0,7) len 49; then 1e-300, 0.5
        assert_eq!(got, vec![(2, 3), (6, 7), (1, 2), (5, 6), (0, 7), (0, 2), (0, 1)]);
    }

    /// FYM-D3: the 4-ary heap pops the same sequence as `std::collections::BinaryHeap` (duplicates included), also
    /// across interleaved pushes / pops and a `retain`.
    #[test]
    fn d3_quad_heap_matches_binary_heap() {
        let mut h = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = move || {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            h
        };
        let (mut a, mut b) = (QuadHeap::with_capacity(16), std::collections::BinaryHeap::new());
        let (mut got, mut want) = (Vec::new(), Vec::new());
        for round in 0..20_000 {
            let x = rnd() % 5000; // many duplicates
            a.push(x);
            b.push(x);
            if rnd() % 3 == 0 {
                got.push(a.pop());
                want.push(b.pop());
            }
            if round == 10_000 {
                a.retain(|&y| y % 7 != 0);
                b.retain(|&y| y % 7 != 0);
            }
            assert_eq!(a.peek(), b.peek());
        }
        while let Some(x) = b.pop() {
            want.push(Some(x));
            got.push(a.pop());
        }
        assert_eq!(a.pop(), None);
        assert_eq!(got, want);
    }

    /// FYM-D3: a push into a full heap first drops the stale entries (the buffer does not double) and keeps the live ones.
    #[test]
    fn d3_queue_purges_stale_before_growing() {
        let pos: Vec<V3> = vec![[0.0; 3]; 2048];
        let mut ver = vec![0u32; 2048];
        let mut q = CandQueue::with_capacity(1024, 0, false);
        let cap = q.main.capacity();
        for i in 0..cap as u32 {
            q.push(qc(1.0 + i as f64, i, i + 1), &pos, &ver);
        }
        for v in ver.iter_mut().take(cap / 2) {
            *v = 1; // entries (i, i+1) with i + 1 < cap / 2 ... are stale
        }
        q.push(qc(0.25, 2000, 2001), &pos, &ver);
        assert_eq!(q.main.capacity(), cap, "buffer grew instead of purging");
        assert_eq!(q.len(), cap - cap / 2 + 1);
        assert_eq!(q.pop().map(|c| c.a), Some(2000));
    }

    /// FYM-D3v (red-first): when a full heap has > 87.5 % live entries (early collapses right after the initial
    /// edge-table load), `CandQueue::push` must grow headroom after one purge instead of re-scanning and rebuilding
    /// the entire O(E) heap every few collapses (which caused > 100 full-heap purges across 200 collapses here and a
    /// +47 % QEM slowdown on shallow 2 M -> 1.8 M decimation).
    #[test]
    fn d3v_queue_does_not_thrash_retain_when_nearly_all_entries_are_live() {
        let n0 = 8192usize;
        let max_v = 32_768usize;
        let pos: Vec<V3> = (0..max_v).map(|i| [i as f64, 0.0, 0.0]).collect();
        let mut ver = vec![0u32; max_v];
        let mut q = CandQueue::with_capacity(n0, 0, false);
        for i in 0..n0 as u32 {
            q.push(qc(10.0 + i as f64, 2 * i, 2 * i + 1), &pos, &ver);
        }
        assert_eq!(q.purges, 0);
        let mut next_edge = n0 as u32;
        let mut inv_cursor = 100u32; // skip the lowest-cost popped items 0..200
        for r in 0..200u32 {
            let popped = q.pop().expect("non-empty");
            ver[popped.a as usize] += 1;
            // 6 neighbouring entries become stale, 5 new live entries are pushed (valence-6 QEM collapse profile)
            for _ in 0..6 {
                ver[(2 * inv_cursor) as usize] = 1;
                inv_cursor += 1;
            }
            for k in 0..5u32 {
                let id = next_edge;
                next_edge += 1;
                q.push(qc(100_000.0 + (r * 5 + k) as f64, 2 * id, 2 * id + 1), &pos, &ver);
            }
        }
        assert!(
            q.purges <= 2,
            "CandQueue::push thrashed retain {} times across 200 collapses on an 8192-entry heap",
            q.purges
        );
    }

    /// FYM-D3v: the zero-cost heap also purges stale entries in place when >= 12.5 % are stale and preserves all live
    /// zero-cost candidates in shortest-edge order.
    #[test]
    fn d3v_zero_queue_purges_stale_and_keeps_live() {
        let mut q = CandQueue {
            main: QuadHeap::with_capacity(16),
            zero: QuadHeap::with_capacity(1024),
            legacy_ties: false,
            purges: 0,
        };
        let cap = q.zero.capacity();
        let pos: Vec<V3> = (0..(2 * cap + 8)).map(|i| [(i * i) as f64, 0.0, 0.0]).collect();
        let mut ver = vec![0u32; 2 * cap + 8];
        for i in 0..cap as u32 {
            q.push(qc(0.0, 2 * i, 2 * i + 1), &pos, &ver);
        }
        for i in 0..(cap / 2) {
            ver[4 * i] = 1; // invalidate half of the zero-cost entries
        }
        // Push one shortest zero-cost edge (positions equal -> len2 = 0) into the full zero heap
        let last = (2 * cap) as u32;
        q.push(qc(0.0, last, last), &pos, &ver);
        assert_eq!(q.zero.capacity(), cap, "zero buffer grew instead of purging 50% stale entries");
        assert_eq!(q.len(), cap - cap / 2 + 1);
        assert_eq!(q.pop().map(|c| c.a), Some(last));
    }

    #[test]
    fn decimated_sphere_stays_closed_and_round() {
        let s = icosphere(1.0, 5); // 20480 faces
        let (d, st) = decimate(&s, &DecimateParams { target_faces: 1000, ..Default::default() });
        assert!(d.n_faces() <= 1000 && d.n_faces() > 900, "{st:?}");
        let r = topology_report(&d);
        assert!(r.closed_manifold, "{r:?}");
        assert_eq!(r.euler, 2);
        assert!(crate::metrics::distance(&s, &d).hausdorff < 0.03);
    }

    #[test]
    fn decimated_cube_keeps_corners_and_creases() {
        // a finely tessellated cube (remeshed) back down to a few faces: creases survive
        let c = cube();
        let (fine, _) = crate::remesh_isotropic(&c, &crate::IsotropicParams { target_edge: 0.05, ..Default::default() }, None).unwrap();
        let (d, _st) = decimate(&fine, &DecimateParams { target_faces: 60, ..Default::default() });
        assert!(topology_report(&d).closed_manifold);
        // every corner of the cube still has a vertex on it
        for p in &c.positions {
            let best = d.positions.iter().map(|q| dist(*p, *q)).fold(f64::INFINITY, f64::min);
            assert!(best < 1e-6, "corner {p:?} lost ({best})");
        }
        assert!(crate::metrics::distance(&fine, &d).hausdorff < 1e-6);
    }

    #[test]
    fn open_grid_keeps_its_boundary() {
        let g = grid(20);
        let (d, _) = decimate(&g, &DecimateParams { target_faces: 50, ..Default::default() });
        let r = topology_report(&d);
        assert_eq!(r.nonmanifold_edges + r.inconsistent_edges, 0);
        assert!((d.area() - g.area()).abs() < 1e-9);
    }

    /// FYM-M1e (1) (REV-FYM-M1e mutant M4): `min_edge > 0` with a PARTIAL `min_edge_zone`, so the test build's D8
    /// push/pop recompute assertion sees short-edge keys (negative cost) inside the zone and plain QEM keys outside it
    /// (a pop that ignored the zone would re-key an outside edge as short and trip the assertion).
    #[test]
    fn min_edge_with_a_partial_zone_keeps_the_push_pop_recompute_identical() {
        let s = icosphere(1.0, 4); // 5120 faces, edges ~0.06
        let zone: Vec<bool> = s.positions.iter().map(|p| p[0] > 0.0).collect();
        assert!(zone.iter().any(|&z| z) && zone.iter().any(|&z| !z));
        let (d, st) = decimate(&s, &DecimateParams { target_faces: 400, min_edge: 0.2, min_edge_zone: Some(zone), ..Default::default() });
        assert!(d.n_faces() <= 400 && st.short_collapses > 0 && st.short_collapses < st.collapses, "{st:?}");
        assert!(topology_report(&d).closed_manifold);
    }

    /// FYM-X2: the controls path (locks, edge multipliers incl. `inf`, a protected curve) under the test build's D8
    /// push/pop recompute assertion, with and without stall recovery.
    #[test]
    fn controls_keep_the_push_pop_recompute_identical() {
        use crate::decimate_controls::{EdgeCost, EdgeMult, ProtectedCurve};
        let s = icosphere(1.0, 3);
        let ring: Vec<u32> = {
            // a closed loop of edges: the link of vertex 0 in order
            let fan: Vec<[u32; 3]> = s.triangles.iter().copied().filter(|t| t.contains(&0)).collect();
            let next = |x: u32| fan.iter().find_map(|t| { let k = t.iter().position(|&v| v == 0).unwrap(); (t[(k + 1) % 3] == x).then_some(t[(k + 2) % 3]) }).unwrap();
            let first = fan[0].iter().copied().find(|&v| v != 0).unwrap();
            let mut r = vec![first];
            loop { let n = next(*r.last().unwrap()); if n == first { break; } r.push(n); }
            r
        };
        let edges: Vec<EdgeCost> = s.triangles.iter().take(60).enumerate().map(|(i, t)| EdgeCost(t[1], t[2], EdgeMult(if i % 7 == 0 { f64::INFINITY } else { 0.5 + (i % 5) as f64 }))).collect();
        let mut seen = std::collections::HashSet::new();
        let edges: Vec<EdgeCost> = edges.into_iter().filter(|e| seen.insert((e.0.min(e.1), e.0.max(e.1)))).collect();
        let c = DecimateControls { version: 1, locked_vertices: vec![5, 300], edge_cost: edges, protected_curves: vec![ProtectedCurve { vertices: ring.clone(), closed: true, corners: vec![] }], curve_tol: Some(0.01), ids: Default::default() };
        for rec in [false, true] {
            let (d, st, det) = try_decimate_detailed(&s, &DecimateParams { target_faces: 30, max_normal_turn_deg: 30.0, stall_recovery: rec, controls: Some(c.clone()), ..Default::default() }).unwrap();
            assert!(st.collapses > 100, "{st:?}");
            let r = det.controls.unwrap();
            assert!(r.curve_vertices_out >= 3 && r.curve_vertices_out <= ring.len());
            for v in [5usize, 300] {
                assert!(d.positions.iter().any(|q| q.map(f64::to_bits) == s.positions[v].map(f64::to_bits)));
            }
        }
    }

    /// Red first (rework-2, V-FYMESHER-M2.2 MUST (M1)): a tiny closed component (4 faces, edge 1e-12 around a point at
    /// ~0.4: distinct in f64, one point in f32) must not reach the GLB: the working copy drops confetti components
    /// (<= 4 faces) and leaves no face whose f32 area is 0; the field then solves.
    #[test]
    fn working_copy_drops_confetti_and_leaves_no_f32_zero_area_faces() {
        let m = crate::field::tests::sphere_with_confetti(1e-12);
        let (w, _) = working_copy(&m, &WorkParams { target_faces: 1_000_000, ..Default::default() });
        let f32a = |f: usize| {
            let p = |i: u32| { let q = w.positions[i as usize]; [q[0] as f32 as f64, q[1] as f32 as f64, q[2] as f32 as f64] };
            let t = w.triangles[f];
            0.5 * norm(tri_normal_raw(p(t[0]), p(t[1]), p(t[2])))
        };
        let zero = (0..w.n_faces()).filter(|&f| f32a(f) == 0.0).count();
        assert_eq!(zero, 0, "{zero} faces with f32 area 0");
        assert_eq!(w.n_faces(), 1280, "confetti component kept");
        assert!(crate::field::cross_field(&w, &crate::FeatureSet::default(), None, &crate::field::FieldParams::default()).is_ok());
    }
}
