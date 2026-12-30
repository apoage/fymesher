//! Stage A: QuadriFlow-style balanced integer flow on position-field edge differences and edge-difference subdivision.
//!
//! Implemented cleanly from Huang, Zhou, Niessner, Shewchuk, Guibas, "QuadriFlow: A Scalable and Robust Method for
//! Quadrangulation" (SGP 2018), §§3.2–3.3 (Equations 3, 5, 6, 7, 8, Theorem 3.1, and Figure 6):
//! - `pre_subdivide_long_edges`: optional conforming red-green bisection of working-mesh edges exceeding
//!   `target_subdiv_rel * scale` prior to position-field solving.
//! - `FlowMesh::from_posfield`: canonical redirected edges `(u < v)` with unclamped 2D integer offsets `d_uv` and
//!   per-triangle frame-transport rotations `R^w_{uv}` (§3.2).
//! - `balance_equations`: deterministic BFS spanning-forest rotation of face equations so every tree edge (and almost
//!   every interior edge) has opposite signs (`R2(k1 - k2 + 2)`) in its two incident faces (§3.3 "Balancing Variables").
//! - `balance_feasibility`: per-component adjustment of fixed (unbalanced/boundary) scalar variables so every balanced
//!   connected component satisfies `sum_{r in C} b_r = 0` (§3.3 "Feasibility Condition").
//! - `solve_integer_flow`: multi-resolution zero-offset edge contraction hierarchy (§3.3 "Multi-Resolution MCF") solved
//!   with deterministic Dinic max-flow (`maxflow::MaxFlow`) and capacity escalation until full flow (Theorem 3.1).
//! - `split_long_lattice_edges`: longest-edge-first bisection of edges with `|d|_inf > 1` preserving Eq. (3) identically on
//!   both regular and orientation-singular triangles (§3.3 "Subdivision on Integer Offsets", Fig. 6).

use super::maxflow::MaxFlow;
use super::offsets::{r90, I2};
use super::posfield::{any_perp, compat_index2, compat_orientation, match_rot, rot90, PosField, Snap};
use crate::edges::Dsu;
use crate::math::*;
use crate::mesh::{ekey, TriMesh};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};

/// Parameters for the QuadriFlow-style downstream integer solver (`integer_solver: "flow"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FlowParams {
    /// Deterministic PRNG seed for spreading feasibility tweaks across unbalanced/boundary edges.
    pub seed: u64,
    /// Maximum capacity-escalation steps in the Stage A integer flow solver (1..=64).
    pub max_cap_steps: usize,
    /// Maximum edge-subdivision depth budget (`max_subdiv_steps * initial_edges` split cap; 0..=64).
    pub max_subdiv_steps: usize,
    /// Maximum greedy passes of Stage B discrete flip elimination (0..=1000).
    pub flip_fix_iters: usize,
    /// Run Stage C fixed-offset tangent-plane sparse least-squares solve (Eq. 9) before extraction.
    pub pos_solve_fixed: bool,
    /// Run Stage C dynamic tangent-plane sparse least-squares solve (Eq. 9) on the extracted quad mesh.
    pub pos_solve_dynamic: bool,
    /// Soft surface-anchor regularization weight in Stage C Eq. (9) (`> 0`, finite, `<= 1e6`).
    pub pos_anchor_weight: f64,
    /// Fill small newly created interior holes with pure quads (DP quadrangulation) in Stage D.
    pub fill_holes: bool,
    /// Maximum hole loop length for Stage D DP quad filling (0..=64; default [`DEFAULT_MAX_HOLE_EDGES`]).
    pub max_hole_edges: usize,
    /// Dissolve valence-2 doublets and split interior valence > 5 vertices in Stage D.
    pub valence_cleanup: bool,
    /// Maximum valence cleanup passes in Stage D (0..=1000).
    pub valence_iters: usize,
    /// Pre-bisect working-mesh edges longer than `target_subdiv_rel * scale` before solving `posfield` (0 = off).
    pub target_subdiv_rel: f64,
    /// Keep a flow extraction that has more vertex-connected components than the working mesh (default false:
    /// Stage D first bridges pinch-split necks with a manifold 4-quad connected-sum collar, and any rung that still
    /// splits falls back to the greedy extraction; see `FlowStats::component_fallback`).
    pub allow_component_split: bool,
}

impl Default for FlowParams {
    fn default() -> Self {
        Self {
            seed: 1,
            max_cap_steps: 16,
            max_subdiv_steps: 12,
            flip_fix_iters: 20,
            pos_solve_fixed: true,
            pos_solve_dynamic: true,
            pos_anchor_weight: 0.01,
            fill_holes: true,
            max_hole_edges: DEFAULT_MAX_HOLE_EDGES,
            valence_cleanup: true,
            valence_iters: 16,
            target_subdiv_rel: 0.75,
            allow_component_split: false,
        }
    }
}

/// Default of `FlowParams::max_hole_edges`: our own value, set from a measurement (FYM-T37): on `spot`, `fandisk` and
/// the `nerdy_bear` (3 public models x budgets 600 / 1500 / 4000 triangles x `max_hole_edges` 0 / 4 / 8 / 12 / 16 / 24 /
/// 32) the number of filled holes saturates at a cap of 12 (the largest hole filled has 9 to 12 edges; a cap of 8 leaves holes open on the
/// bear at 4000), and caps 16, 24 and 32 give identical filled counts and face counts on all 9 cells; 16 keeps a margin
/// of 4 edges over the largest hole seen and bounds the O(n^4) DP at 16 edges. (Until FYM-T37 the default was 24.)
pub const DEFAULT_MAX_HOLE_EDGES: usize = 16;

fn is_zero_usize(n: &usize) -> bool {
    *n == 0
}

/// Diagnostics reported for the QuadriFlow-style downstream stages when `integer_solver == Flow`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct FlowStats {
    pub pre_subdiv_verts: usize,
    pub pre_subdiv_faces: usize,
    pub balanced_vars: usize,
    pub fixed_vars: usize,
    pub multires_levels: usize,
    pub cap_steps: usize,
    pub charged_faces_before: usize,
    pub charged_faces_after: usize,
    pub subdiv_splits: usize,
    pub long_edges_after_subdiv: usize,
    pub flipped_before_fix: usize,
    pub flipped_after_fix: usize,
    pub flip_moves: usize,
    pub pos_fixed_seconds: f64,
    pub pos_dynamic_seconds: f64,
    pub pinch_splits: usize,
    pub holes_filled: usize,
    pub doublets_removed: usize,
    pub high_valence_splits: usize,
    /// Faces dropped by the extraction as duplicates of another face (a pillow); left out of the JSON while 0.
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub duplicate_faces_dropped: usize,
    /// Faces dropped by the extraction as degenerate (repeated vertex / zero area); left out of the JSON while 0.
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub degenerate_faces_dropped: usize,
    /// Vertex-connected components of the working mesh and of the flow extraction (FYM-QF4); left out of the JSON
    /// while 0 so reports that never reached the check are unchanged.
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub components_in: usize,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub components_out: usize,
    /// The flow extraction had more components than the working mesh, so the greedy extraction replaced it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub component_fallback: bool,
    /// FYM-Q3 tear fallback (`flow_extract::close_holes_fallback`): interior holes the Stage D hole fill left open,
    /// closed by a wider DP fill (`holes_fallback_dp`, up to `FALLBACK_DP_MAX_EDGES` edges), by a fan of quads (+ one
    /// triangle on an odd loop) around a new centre vertex (`holes_fallback_fan`), or by zipping a collinear/slit
    /// loop (`holes_fallback_zip`); `holes_left` = still open; `hole_fallback_max_edges` = the longest such loop;
    /// `tear_fallback` = greedy replaced a closed-input flow run that still ended open or non-manifold. All left out
    /// of the JSON while 0 / false.
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub holes_fallback_dp: usize,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub holes_fallback_fan: usize,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub holes_fallback_zip: usize,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub holes_left: usize,
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub hole_fallback_max_edges: usize,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub tear_fallback: bool,
    pub seconds_flow: f64,
    pub seconds_flip: f64,
    pub seconds_extract: f64,
    /// FYM-Q3: quad share / irregular vertices after each Stage D step (only reported in `QuadReport.timing`).
    #[serde(skip)]
    pub stages: Vec<super::StageQuality>,
}

/// Triangle mesh carrying orientation frames, position-field origins, and integer edge offsets for Stages A–D.
#[derive(Clone, Debug)]
pub struct FlowMesh {
    pub pos: Vec<V3>,
    pub n: Vec<V3>,
    pub q: Vec<V3>,
    pub o: Vec<V3>,
    pub snap: Vec<Snap>,
    pub rel: Vec<f64>,
    pub scale: f64,
    pub tris: Vec<[u32; 3]>,
    pub edges: Vec<(u32, u32)>,
    pub edge_index: HashMap<(u32, u32), u32>,
    /// `rot90(n[v], q[v], edge_rot[e]) ~ q[u]` for edge `e = (u, v)` with `u < v`.
    pub edge_rot: Vec<u8>,
    /// Integer offset from `u` to `v` in `u`'s frame `(q[u], n[u] x q[u])`.
    pub d: Vec<I2>,
    /// Continuous offset from `u` to `v` in `u`'s frame (used for tie-breaking).
    pub dc: Vec<[f64; 2]>,
    /// Per triangle: 3 half-edges `(edge_id, rot_to_v0)` so `r90(d[edge_id], rot_to_v0)` is `t[k] -> t[(k+1)%3]` in `t[0]`'s frame.
    pub tri_edges: Vec<[(u32, u8); 3]>,
    /// Per edge: incident triangles (1 = boundary, 2 = manifold interior, >=3 = non-manifold).
    pub edge_faces: Vec<Vec<u32>>,
    /// Orientation singularity flag per triangle (`(r01 + r12 + r20) & 3 != 0`).
    pub singular: Vec<bool>,
    /// Original open-boundary flag per edge (carried across subdivisions for Stage D hole classification).
    pub orig_boundary: Vec<bool>,
}

/// Deterministic SplitMix64 PRNG (zero external dependencies, identical across OS/threads).
#[derive(Clone, Copy, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline]
    fn gen_range(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }
}

/// 2D signed determinant `a[0] * b[1] - a[1] * b[0]`.
#[inline]
pub fn det2(a: I2, b: I2) -> i64 {
    a[0] * b[1] - a[1] * b[0]
}

/// Map `R2(k) * [d0, d1]^T` for component `comp in {0, 1}` to `(row_offset in {0, 1}, sign in {+1, -1})`.
#[inline]
fn rot_term(k: u8, comp: usize) -> (usize, i8) {
    match (k & 3, comp) {
        (0, 0) => (0, 1),
        (0, 1) => (1, 1),
        (1, 0) => (1, 1),
        (1, 1) => (0, -1),
        (2, 0) => (0, -1),
        (2, 1) => (1, -1),
        (3, 0) => (1, -1),
        _ => (0, 1),
    }
}

#[inline]
fn proj_t(n: V3, v: V3) -> V3 {
    sub(v, scale(n, dot(n, v)))
}

/// Conforming red-green bisection of edges longer than `max_edge` on a working mesh before solving `posfield`.
///
/// Interpolates vertex normals, 4-RoSy orientations, feature snaps, and adaptive sizing ratios. Strictly bounded in
/// passes and total face count so adversarial inputs cannot blow up memory.
#[allow(clippy::type_complexity)]
pub fn pre_subdivide_long_edges(
    work: &TriMesh,
    n_in: &[V3],
    q_in: &[V3],
    snap_in: &[Snap],
    rel_in: Option<&[f64]>,
    max_edge: f64,
) -> (TriMesh, Vec<V3>, Vec<V3>, Vec<Snap>, Option<Vec<f64>>) {
    pre_subdivide_tracked(work, n_in, q_in, snap_in, rel_in, max_edge, &mut HashMap::new())
}

/// [`pre_subdivide_long_edges`] that also records every split edge (sorted vertex pair -> midpoint vertex), so a
/// caller can follow its own edge lists through the subdivision.
#[allow(clippy::type_complexity)]
pub(crate) fn pre_subdivide_tracked(
    work: &TriMesh,
    n_in: &[V3],
    q_in: &[V3],
    snap_in: &[Snap],
    rel_in: Option<&[f64]>,
    max_edge: f64,
    midpoints: &mut HashMap<(u32, u32), u32>,
) -> (TriMesh, Vec<V3>, Vec<V3>, Vec<Snap>, Option<Vec<f64>>) {
    let mut pos = work.positions.clone();
    let mut tris = work.triangles.clone();
    let mut n = n_in.to_vec();
    let mut q = q_in.to_vec();
    let mut snap = snap_in.to_vec();
    let mut rel: Vec<f64> = rel_in.map(|r| r.to_vec()).unwrap_or_else(|| vec![1.0; pos.len()]);
    let has_rel = rel_in.is_some();

    if !(max_edge.is_finite() && max_edge > 0.0) || tris.is_empty() {
        return (TriMesh::new(pos, tris), n, q, snap, if has_rel { Some(rel) } else { None });
    }

    let max_edge2 = max_edge * max_edge;
    let face_cap = (tris.len().saturating_mul(8)).clamp(200_000, 600_000);

    for _pass in 0..8 {
        if tris.len() >= face_cap {
            break;
        }
        // Identify edges exceeding max_edge (deterministic scan over triangles).
        let mut split_mid: HashMap<(u32, u32), u32> = HashMap::new();
        let mut long_edges: Vec<(u32, u32)> = Vec::new();
        for t in &tris {
            for k in 0..3 {
                let (a, b) = ekey(t[k], t[(k + 1) % 3]);
                if a == b || split_mid.contains_key(&(a, b)) {
                    continue;
                }
                let d2 = dist2(pos[a as usize], pos[b as usize]);
                if d2 > max_edge2 {
                    split_mid.insert((a, b), u32::MAX);
                    long_edges.push((a, b));
                }
            }
        }
        if long_edges.is_empty() {
            break;
        }
        if tris.len() + 2 * long_edges.len() > face_cap {
            // Sort longest first and split only what fits under face_cap.
            long_edges.sort_by(|&(a1, b1), &(a2, b2)| {
                let d1 = dist2(pos[a1 as usize], pos[b1 as usize]);
                let d2 = dist2(pos[a2 as usize], pos[b2 as usize]);
                d2.partial_cmp(&d1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a1.cmp(&a2))
                    .then(b1.cmp(&b2))
            });
            let allow = (face_cap.saturating_sub(tris.len())) / 2;
            if allow == 0 {
                break;
            }
            for e in long_edges.drain(allow..) {
                split_mid.remove(&e);
            }
        } else {
            long_edges.sort_unstable();
        }

        // Create midpoint vertices in deterministic sorted edge order.
        for &(a, b) in &long_edges {
            let (au, bu) = (a as usize, b as usize);
            let m = pos.len() as u32;
            split_mid.insert((a, b), m);
            midpoints.insert((a, b), m);
            pos.push(mid(pos[au], pos[bu]));
            let nm_raw = add(n[au], n[bu]);
            let nm = if norm(nm_raw) > 1e-14 { normalize(nm_raw) } else { n[au] };
            n.push(nm);
            let (qa, qb) = compat_orientation(q[au], n[au], q[bu], n[bu]);
            let qm_raw = proj_t(nm, add(qa, qb));
            let qm = if norm(qm_raw) > 1e-14 { normalize(qm_raw) } else { any_perp(nm) };
            q.push(qm);
            let dir = normalize(sub(pos[bu], pos[au]));
            let sn = match (snap[au], snap[bu]) {
                (Snap::Line(ta), Snap::Line(tb)) if dot(ta, tb).abs() > 0.85 && dot(ta, dir).abs() > 0.85 => {
                    let t = proj_t(nm, add(ta, scale(tb, dot(ta, tb).signum())));
                    if norm(t) > 1e-14 { Snap::Line(normalize(t)) } else { Snap::None }
                }
                (Snap::Point, Snap::Line(t)) | (Snap::Line(t), Snap::Point) if dot(t, dir).abs() > 0.85 => {
                    let tp = proj_t(nm, t);
                    if norm(tp) > 1e-14 { Snap::Line(normalize(tp)) } else { Snap::None }
                }
                _ => Snap::None,
            };
            snap.push(sn);
            rel.push(0.5 * (rel[au] + rel[bu]));
        }

        // Conforming 1-to-2 / 1-to-3 / 1-to-4 triangle split.
        let mut next_tris = Vec::with_capacity(tris.len() + 2 * long_edges.len());
        for t in &tris {
            let m0 = split_mid.get(&ekey(t[0], t[1])).copied();
            let m1 = split_mid.get(&ekey(t[1], t[2])).copied();
            let m2 = split_mid.get(&ekey(t[2], t[0])).copied();
            match (m0, m1, m2) {
                (None, None, None) => next_tris.push(*t),
                (Some(a), None, None) => {
                    next_tris.push([t[0], a, t[2]]);
                    next_tris.push([a, t[1], t[2]]);
                }
                (None, Some(b), None) => {
                    next_tris.push([t[1], b, t[0]]);
                    next_tris.push([b, t[2], t[0]]);
                }
                (None, None, Some(c)) => {
                    next_tris.push([t[2], c, t[1]]);
                    next_tris.push([c, t[0], t[1]]);
                }
                (Some(a), Some(b), None) => {
                    next_tris.push([a, t[1], b]);
                    if dist2(pos[t[0] as usize], pos[b as usize]) <= dist2(pos[t[2] as usize], pos[a as usize]) {
                        next_tris.push([t[0], a, b]);
                        next_tris.push([t[0], b, t[2]]);
                    } else {
                        next_tris.push([t[0], a, t[2]]);
                        next_tris.push([a, b, t[2]]);
                    }
                }
                (None, Some(b), Some(c)) => {
                    next_tris.push([b, t[2], c]);
                    if dist2(pos[t[1] as usize], pos[c as usize]) <= dist2(pos[t[0] as usize], pos[b as usize]) {
                        next_tris.push([t[1], b, c]);
                        next_tris.push([t[1], c, t[0]]);
                    } else {
                        next_tris.push([t[1], b, t[0]]);
                        next_tris.push([b, c, t[0]]);
                    }
                }
                (Some(a), None, Some(c)) => {
                    next_tris.push([c, t[0], a]);
                    if dist2(pos[t[2] as usize], pos[a as usize]) <= dist2(pos[t[1] as usize], pos[c as usize]) {
                        next_tris.push([t[2], c, a]);
                        next_tris.push([t[2], a, t[1]]);
                    } else {
                        next_tris.push([t[2], c, t[1]]);
                        next_tris.push([c, a, t[1]]);
                    }
                }
                (Some(a), Some(b), Some(c)) => {
                    next_tris.push([t[0], a, c]);
                    next_tris.push([a, t[1], b]);
                    next_tris.push([c, b, t[2]]);
                    next_tris.push([a, b, c]);
                }
            }
        }
        tris = next_tris;
    }

    (TriMesh::new(pos, tris), n, q, snap, if has_rel { Some(rel) } else { None })
}

impl FlowMesh {
    /// Directed orientation matching `r_{xy}` (`rot90(n[y], q[y], r) ~ q[x]`).
    #[inline]
    pub fn r_dir(&self, x: u32, y: u32) -> u8 {
        let e = self.edge_index[&ekey(x, y)] as usize;
        if x < y {
            self.edge_rot[e]
        } else {
            (4 - self.edge_rot[e]) & 3
        }
    }

    /// Compute the 3 half-edge `(edge_id, rot_to_v0)` entries of triangle `t` using Paper §3.2 `R^w_{uv}`.
    ///
    /// For each directed side `(x, y)` of `t`, `w = t[0]`:
    /// - if `x < y`: `R^w_{xy} = conv(x -> w) = (4 - r_{w, x}) & 3`
    /// - if `x > y`: `R^w_{xy} = -conv(y -> w) = (2 + 4 - r_{w, y}) & 3`
    pub fn make_tri_edges(&self, t: [u32; 3]) -> ([(u32, u8); 3], bool) {
        let w = t[0];
        let mut fe = [(0u32, 0u8); 3];
        for k in 0..3 {
            let (x, y) = (t[k], t[(k + 1) % 3]);
            let e = self.edge_index[&ekey(x, y)];
            let rot = if x < y {
                if x == w { 0 } else { (4 - self.r_dir(w, x)) & 3 }
            } else if y == w {
                2
            } else {
                (2 + 4 - self.r_dir(w, y)) & 3
            };
            fe[k] = (e, rot);
        }
        let rs = (self.r_dir(t[0], t[1]) + self.r_dir(t[1], t[2]) + self.r_dir(t[2], t[0])) & 3;
        (fe, rs != 0)
    }

    /// Build a `FlowMesh` from a working mesh and solved position field (unclamped integer offsets, Paper §3.2).
    pub fn from_posfield(work: &TriMesh, pf: &PosField, snap: &[Snap]) -> Self {
        let mut fm = FlowMesh {
            pos: work.positions.clone(),
            n: pf.n.clone(),
            q: pf.q.clone(),
            o: pf.o.clone(),
            snap: snap.to_vec(),
            rel: if pf.rel.is_empty() { vec![1.0; work.n_verts()] } else { pf.rel.clone() },
            scale: pf.scale,
            tris: work.triangles.clone(),
            edges: Vec::new(),
            edge_index: HashMap::new(),
            edge_rot: Vec::new(),
            d: Vec::new(),
            dc: Vec::new(),
            tri_edges: Vec::with_capacity(work.n_faces()),
            edge_faces: Vec::new(),
            singular: Vec::with_capacity(work.n_faces()),
            orig_boundary: Vec::new(),
        };

        // Drop degenerate triangles with repeated vertices? Keep them safely by checking a != b on edges.
        for t in &work.triangles {
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                continue;
            }
            for k in 0..3 {
                let key = ekey(t[k], t[(k + 1) % 3]);
                if let std::collections::hash_map::Entry::Vacant(v) = fm.edge_index.entry(key) {
                    v.insert(fm.edges.len() as u32);
                    fm.edges.push(key);
                }
            }
        }
        // Filter out any repeated-vertex triangles cleanly.
        fm.tris.retain(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]);

        let ne = fm.edges.len();
        fm.edge_rot.reserve(ne);
        fm.d.reserve(ne);
        fm.dc.reserve(ne);
        for &(a, b) in &fm.edges {
            let (au, bu) = (a as usize, b as usize);
            let (sa, sb) = (fm.scale * fm.rel[au], fm.scale * fm.rel[bu]);
            let r = match_rot(fm.q[au], fm.n[bu], fm.q[bu]);
            let qb = rot90(fm.n[bu], fm.q[bu], r);
            let (ka, kb, _) = compat_index2(fm.pos[au], fm.n[au], fm.q[au], fm.o[au], sa, fm.pos[bu], fm.n[bu], qb, fm.o[bu], sb);
            let d = [ka[0] - kb[0], ka[1] - kb[1]];
            let ta = cross(fm.n[au], fm.q[au]);
            let pa = add(fm.o[au], add(scale(fm.q[au], ka[0] as f64 * sa), scale(ta, ka[1] as f64 * sa)));
            let tb = cross(fm.n[bu], qb);
            let pb = add(fm.o[bu], add(scale(qb, kb[0] as f64 * sb), scale(tb, kb[1] as f64 * sb)));
            let mis = sub(pb, pa);
            let inv_s = if sa.abs() > 1e-30 { 1.0 / sa } else { 0.0 };
            fm.edge_rot.push(r);
            fm.d.push(d);
            fm.dc.push([d[0] as f64 + dot(mis, fm.q[au]) * inv_s, d[1] as f64 + dot(mis, ta) * inv_s]);
        }

        fm.edge_faces = vec![Vec::new(); ne];
        for f in 0..fm.tris.len() {
            let t = fm.tris[f];
            let (fe, sing) = fm.make_tri_edges(t);
            for &(e, _) in &fe {
                fm.edge_faces[e as usize].push(f as u32);
            }
            fm.tri_edges.push(fe);
            fm.singular.push(sing);
        }
        fm.orig_boundary = fm.edge_faces.iter().map(|fs| fs.len() == 1).collect();
        fm
    }

    /// The three integer offset vectors of triangle `f` rotated into `t[0]`'s frame.
    #[inline]
    pub fn tri_vecs(&self, f: usize) -> [I2; 3] {
        let fe = self.tri_edges[f];
        [
            r90(self.d[fe[0].0 as usize], fe[0].1),
            r90(self.d[fe[1].0 as usize], fe[1].1),
            r90(self.d[fe[2].0 as usize], fe[2].1),
        ]
    }

    /// Regularity residual of triangle `f` in `t[0]`'s frame (Eq. 3 requires `[0, 0]`).
    #[inline]
    pub fn residual(&self, f: usize) -> I2 {
        let [v0, v1, v2] = self.tri_vecs(f);
        [v0[0] + v1[0] + v2[0], v0[1] + v1[1] + v2[1]]
    }

    /// Discrete signed area `det(e0, e1)` of triangle `f` (Eq. 4 requires `>= 0`).
    #[inline]
    pub fn signed_area(&self, f: usize) -> i64 {
        let [v0, v1, _] = self.tri_vecs(f);
        det2(v0, v1)
    }

    /// Count of faces whose regularity residual is nonzero.
    pub fn count_charged_faces(&self) -> usize {
        (0..self.tris.len()).filter(|&f| self.residual(f) != [0, 0]).count()
    }

    /// Count of edges with `max(|d[0]|, |d[1]|) > 1`.
    pub fn count_long_edges(&self) -> usize {
        self.d.iter().filter(|d| d[0].abs().max(d[1].abs()) > 1).count()
    }

    /// Count of triangles with strictly negative discrete signed area `det(e0, e1) < 0`.
    pub fn count_flipped_faces(&self) -> usize {
        (0..self.tris.len()).filter(|&f| self.signed_area(f) < 0).count()
    }

    /// Spacing at vertex `v`.
    #[inline]
    pub fn s_at(&self, v: usize) -> f64 {
        self.scale * self.rel.get(v).copied().unwrap_or(1.0)
    }
}

/// Paper §3.3 ("Balancing Variables"): BFS spanning-forest rotation of face equations so every tree interior edge has
/// opposite coefficients `R2(k'_g) == -R2(k'_f)`.
pub fn balance_equations(fm: &FlowMesh) -> Vec<u8> {
    let nf = fm.tris.len();
    let mut face_rot = vec![0u8; nf];
    let mut visited = vec![false; nf];
    let mut q = VecDeque::with_capacity(nf.min(4096));

    // Seed BFS components starting from non-singular faces first for clean cut placement, then any remaining face.
    for pass in 0..2 {
        for f0 in 0..nf {
            if visited[f0] || (pass == 0 && fm.singular[f0]) {
                continue;
            }
            visited[f0] = true;
            face_rot[f0] = 0;
            q.push_back(f0);
            while let Some(f) = q.pop_front() {
                for &(e, k_fe) in &fm.tri_edges[f] {
                    let ef = &fm.edge_faces[e as usize];
                    if ef.len() != 2 {
                        continue;
                    }
                    let g = if ef[0] as usize == f { ef[1] as usize } else { ef[0] as usize };
                    if visited[g] {
                        continue;
                    }
                    let Some(&(_, k_ge)) = fm.tri_edges[g].iter().find(|x| x.0 == e) else {
                        continue;
                    };
                    // (k_ge + face_rot[g]) == (k_fe + face_rot[f] + 2) mod 4
                    face_rot[g] = (face_rot[f] + k_fe + 2 + 4 - k_ge) & 3;
                    visited[g] = true;
                    q.push_back(g);
                }
            }
        }
    }
    face_rot
}

/// Balanced scalar flow variable connecting `neg_row` (coeff -1) to `pos_row` (coeff +1).
#[derive(Clone, Copy, Debug)]
struct BalVar {
    var_id: u32, // 2 * edge_id + comp
    neg_row: u32,
    pos_row: u32,
}

/// Fixed scalar variable (unbalanced interior edge, boundary edge, or non-manifold edge).
#[derive(Clone, Debug)]
struct FixedVar {
    var_id: u32,
    appearances: Vec<(u32, i8)>,
}

/// One coarsening level of the multi-resolution zero-offset edge contraction hierarchy (Paper §3.3).
struct CoarseLevel {
    n_nodes: usize,
    /// `child_node -> parent_node` (at level `l`, mapping into level `l + 1`).
    up: Vec<u32>,
    /// Contracted edges at level `l`: `(bal_idx_at_level_l, neg_node_at_l, pos_node_at_l)`.
    contracted: Vec<(usize, u32, u32)>,
    /// Surviving edges in level `l + 1`: `(bal_idx_at_level_l, neg_parent, pos_parent)`.
    surviving: Vec<(usize, u32, u32)>,
}

/// Paper §3.3 Eq. (8): Exact minimum-cost integer flow via early-terminating Successive Shortest Paths (SSP)
/// with integer-quantized Johnson potentials and strictly convex quadratic edge costs aligned to continuous `dc`.
///
/// For each balanced variable `i` anchored at `d0[i] = cur_val[i]`:
/// `E_i(delta) = 10_000 * delta^2 - 2 * dc_q[i] * delta`, where `dc_q[i] in [-4900, 4900]` encodes `dc[i] - d0[i]`.
/// All initial marginal costs are strictly positive (`[200, 19_800]`), reverse arcs are exact negatives, and
/// early-terminating potential updates preserve non-negative reduced costs on every arc while touching only the
/// `O(k)` settled neighborhood of each deficit node.
///
/// Returns `(flow_pushed, total_pops)`.
fn solve_mcf_ssp(
    n_nodes: usize,
    rem: &mut [i64],
    edges: &[(u32, u32)],
    cur_val: &mut [i64],
    dc_bal: &[f64],
    lim: i64,
    max_pops: usize,
) -> (i64, usize) {
    let mut c_plus = 0i64;
    let mut c_minus = 0i64;
    for &r in rem.iter() {
        if r > 0 {
            c_plus += r;
        } else if r < 0 {
            c_minus += -r;
        }
    }
    if c_plus == 0 || c_minus == 0 || max_pops == 0 {
        return (0, 0);
    }

    let ne = edges.len();
    let d0: Vec<i64> = cur_val.to_vec();
    let mut dc_q = Vec::with_capacity(ne);
    let mut lo = Vec::with_capacity(ne);
    let mut hi = Vec::with_capacity(ne);
    for i in 0..ne {
        let diff = if dc_bal[i].is_finite() { dc_bal[i] - d0[i] as f64 } else { 0.0 };
        dc_q.push((diff * 10_000.0).round().clamp(-4900.0, 4900.0) as i64);
        lo.push((-lim).min(d0[i]));
        hi.push(lim.max(d0[i]));
    }

    // Flat CSR adjacency: each undirected balanced edge `(u, v)` adds `(v, ei, +1)` at `u` and `(u, ei, -1)` at `v`.
    let mut deg = vec![0usize; n_nodes];
    for &(u, v) in edges {
        if u != v {
            deg[u as usize] += 1;
            deg[v as usize] += 1;
        }
    }
    let mut head = vec![0usize; n_nodes + 1];
    for u in 0..n_nodes {
        head[u + 1] = head[u] + deg[u];
    }
    let mut adj: Vec<(u32, u32, i8)> = vec![(0, 0, 0); head[n_nodes]];
    let mut cursor = head[..n_nodes].to_vec();
    for (ei, &(u, v)) in edges.iter().enumerate() {
        if u == v {
            continue;
        }
        let (uu, vu) = (u as usize, v as usize);
        adj[cursor[uu]] = (v, ei as u32, 1i8);
        cursor[uu] += 1;
        adj[cursor[vu]] = (u, ei as u32, -1i8);
        cursor[vu] += 1;
    }

    let mut pi = vec![0i64; n_nodes];
    let mut dist = vec![0i64; n_nodes];
    let mut seen_stamp = vec![0u32; n_nodes];
    let mut settled_stamp = vec![0u32; n_nodes];
    let mut parent_node = vec![0u32; n_nodes];
    let mut parent_edge = vec![0u32; n_nodes];
    let mut parent_dir = vec![0i8; n_nodes];
    let mut cur_stamp = 0u32;
    let mut settled: Vec<usize> = Vec::with_capacity(256);
    let mut heap: BinaryHeap<Reverse<(i64, u32)>> = BinaryHeap::with_capacity(256);

    let sources: Vec<usize> = (0..n_nodes).filter(|&u| rem[u] < 0).collect();
    let mut pushed = 0i64;
    let mut total_pops = 0usize;

    for s in sources {
        while rem[s] < 0 && total_pops < max_pops {
            cur_stamp = cur_stamp.wrapping_add(1);
            if cur_stamp == 0 {
                seen_stamp.fill(0);
                settled_stamp.fill(0);
                cur_stamp = 1;
            }
            settled.clear();
            heap.clear();
            seen_stamp[s] = cur_stamp;
            dist[s] = 0;
            heap.push(Reverse((0i64, s as u32)));

            let mut target: Option<(usize, i64)> = None;
            while let Some(Reverse((d, a_u32))) = heap.pop() {
                let a = a_u32 as usize;
                if settled_stamp[a] == cur_stamp || d != dist[a] {
                    continue;
                }
                settled_stamp[a] = cur_stamp;
                settled.push(a);
                total_pops += 1;
                if rem[a] > 0 {
                    target = Some((a, d));
                    break;
                }
                if total_pops >= max_pops {
                    break;
                }
                let pi_a = pi[a];
                for &(b_u32, ei_u32, dir) in &adj[head[a]..head[a + 1]] {
                    let ei = ei_u32 as usize;
                    let val = cur_val[ei];
                    let (ok, cost) = if dir > 0 {
                        let delta = val - d0[ei];
                        (val < hi[ei], 10_000 * (2 * delta + 1) - 2 * dc_q[ei])
                    } else {
                        let delta = val - d0[ei];
                        (val > lo[ei], 10_000 * (-2 * delta + 1) + 2 * dc_q[ei])
                    };
                    if !ok {
                        continue;
                    }
                    let b = b_u32 as usize;
                    let rc = (cost + pi_a - pi[b]).max(0);
                    let nd = d.saturating_add(rc);
                    if seen_stamp[b] != cur_stamp || nd < dist[b] {
                        seen_stamp[b] = cur_stamp;
                        dist[b] = nd;
                        parent_node[b] = a_u32;
                        parent_edge[b] = ei_u32;
                        parent_dir[b] = dir;
                        heap.push(Reverse((nd, b_u32)));
                    }
                }
            }

            let Some((t, big_d)) = target else {
                break;
            };

            // Early-terminating Johnson potential update: keeps every residual arc reduced cost >= 0.
            for &x in &settled {
                pi[x] += dist[x] - big_d;
            }

            // Augment 1 unit along the exact minimum-cost path `s -> ... -> t`.
            let mut cur = t;
            while cur != s {
                let p = parent_node[cur] as usize;
                let ei = parent_edge[cur] as usize;
                cur_val[ei] += parent_dir[cur] as i64;
                cur = p;
            }
            rem[s] += 1;
            rem[t] -= 1;
            pushed += 1;
        }
    }

    (pushed, total_pops)
}

/// Run Dinic max-flow on a scalar network `(n_nodes, rem, edges)` where each edge `i` has `(u, v, cur_val)`.
/// When `no_sign_flip` is true, existing nonzero values can only shrink by 1 toward zero (never reversing sign or
/// growing beyond `+-1`), preventing unit-edge inversions; otherwise values may move freely within `[-lim, +lim]`.
/// Updates `cur_val` and `rem` in place; returns total flow pushed.
fn solve_level_flow(
    n_nodes: usize,
    rem: &mut [i64],
    edges: &[(u32, u32)],
    cur_val: &mut [i64],
    lim: i64,
    no_sign_flip: bool,
) -> i64 {
    let mut c_plus = 0i64;
    let mut c_minus = 0i64;
    for &r in rem.iter() {
        if r > 0 {
            c_plus += r;
        } else if r < 0 {
            c_minus += -r;
        }
    }
    if c_plus == 0 || c_minus == 0 {
        return 0;
    }

    let s = n_nodes;
    let t = n_nodes + 1;
    let mut mf = MaxFlow::new(n_nodes + 2, edges.len() + n_nodes);
    let mut edge_handles: Vec<(usize, usize, i64)> = Vec::with_capacity(edges.len());

    for (i, &(u, v)) in edges.iter().enumerate() {
        if u == v {
            continue;
        }
        let d = cur_val[i];
        let (cap_fwd, cap_bwd) = if no_sign_flip {
            if d > 0 {
                (0, 1)
            } else if d < 0 {
                (1, 0)
            } else {
                (1, 1)
            }
        } else {
            ((lim - d).max(0), (d + lim).max(0))
        };
        if cap_fwd == 0 && cap_bwd == 0 {
            continue;
        }
        let h = mf.add_edge(u as usize, v as usize, cap_fwd, cap_bwd);
        edge_handles.push((i, h, cap_fwd));
    }

    for (node, &r) in rem.iter().enumerate() {
        if r < 0 {
            mf.add_edge(s, node, -r, 0);
        } else if r > 0 {
            mf.add_edge(node, t, r, 0);
        }
    }

    let pushed = mf.solve(s, t);
    if pushed > 0 {
        for &(i, h, cap_fwd) in &edge_handles {
            let df = mf.net_flow(h, cap_fwd);
            if df != 0 {
                let (u, v) = edges[i];
                cur_val[i] += df;
                // Pushing +df from u (neg_row) to v (pos_row) adds +df to v's LHS and -df to u's LHS,
                // so remaining RHS `rem = b - LHS` decreases by df at v and increases by df at u.
                rem[u as usize] += df;
                rem[v as usize] -= df;
            }
        }
    }
    pushed
}

/// Paper §3.3: Enforce regularity constraints (Eq. 3) on ALL triangles via balanced multi-resolution max-flow.
pub fn solve_integer_flow(fm: &mut FlowMesh, p: &FlowParams) -> FlowStats {
    let t0 = std::time::Instant::now();
    let nf = fm.tris.len();
    let ne = fm.edges.len();
    let mut st = FlowStats {
        charged_faces_before: fm.count_charged_faces(),
        ..Default::default()
    };
    if nf == 0 || ne == 0 {
        st.seconds_flow = t0.elapsed().as_secs_f64();
        return st;
    }

    // 1. Spanning-forest equation balancing (§3.3 "Balancing Variables").
    let face_rot = balance_equations(fm);
    let n_rows = 2 * nf;
    let n_vars = 2 * ne;

    // Collect appearances (row, sign) for every scalar variable v = 2*e + comp.
    let mut apps: Vec<Vec<(u32, i8)>> = vec![Vec::new(); n_vars];
    for f in 0..nf {
        let mr = face_rot[f];
        for &(e, k_fe) in &fm.tri_edges[f] {
            let k_rot = (k_fe + mr) & 3;
            for comp in 0..2 {
                let (row_off, sign) = rot_term(k_rot, comp);
                let row = (2 * f + row_off) as u32;
                apps[2 * e as usize + comp].push((row, sign));
            }
        }
    }

    // Current scalar values (initialized from fm.d) and continuous references.
    let mut x_val: Vec<i64> = Vec::with_capacity(n_vars);
    let mut x_dc: Vec<f64> = Vec::with_capacity(n_vars);
    for e in 0..ne {
        x_val.push(fm.d[e][0]);
        x_val.push(fm.d[e][1]);
        x_dc.push(fm.dc[e][0]);
        x_dc.push(fm.dc[e][1]);
    }

    // Partition scalar variables into BALANCED vs FIXED.
    let mut bal_vars: Vec<BalVar> = Vec::new();
    let mut fixed_vars: Vec<FixedVar> = Vec::new();
    let mut dsu = Dsu::new(n_rows);

    for (v, app) in apps.into_iter().enumerate() {
        if app.len() == 2 && app[0].0 != app[1].0 && app[0].1 + app[1].1 == 0 {
            let (neg_row, pos_row) = if app[0].1 < 0 {
                (app[0].0, app[1].0)
            } else {
                (app[1].0, app[0].0)
            };
            dsu.union(neg_row, pos_row);
            bal_vars.push(BalVar { var_id: v as u32, neg_row, pos_row });
        } else if !app.is_empty() {
            fixed_vars.push(FixedVar { var_id: v as u32, appearances: app });
        }
    }
    st.balanced_vars = bal_vars.len();
    st.fixed_vars = fixed_vars.len();

    // Compute initial residual RHS `rem[r] = -sum_v A_{r,v} x_val[v]`.
    let mut rem = vec![0i64; n_rows];
    for bv in &bal_vars {
        let val = x_val[bv.var_id as usize];
        // A[neg_row] = -1 => -A*val = +val; A[pos_row] = +1 => -A*val = -val
        rem[bv.neg_row as usize] += val;
        rem[bv.pos_row as usize] -= val;
    }
    for fv in &fixed_vars {
        let val = x_val[fv.var_id as usize];
        for &(row, sign) in &fv.appearances {
            rem[row as usize] -= (sign as i64) * val;
        }
    }

    // 2. Feasibility balancing per balanced connected component (§3.3 "Feasibility Condition").
    //    For every component C, drive sum_{r in C} rem[r] == 0 by tweaking fixed variables.
    let roots: Vec<u32> = (0..n_rows as u32).map(|r| dsu.find(r)).collect();
    let mut comp_id_map: HashMap<u32, usize> = HashMap::new();
    let mut row_comp: Vec<usize> = Vec::with_capacity(n_rows);
    let mut n_comps = 0usize;
    for &r in &roots {
        let cid = *comp_id_map.entry(r).or_insert_with(|| {
            let id = n_comps;
            n_comps += 1;
            id
        });
        row_comp.push(cid);
    }

    let mut comp_sum = vec![0i64; n_comps];
    for (r, &val) in rem.iter().enumerate() {
        comp_sum[row_comp[r]] += val;
    }

    // Index fixed variables per component (most belong to 1 component with |w| in {1, 2}).
    let mut comp_fixed_w2: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n_comps];
    let mut comp_fixed_w1: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n_comps];
    let mut comp_fixed_any: Vec<Vec<usize>> = vec![Vec::new(); n_comps];
    for (fi, fv) in fixed_vars.iter().enumerate() {
        // Compute net weight per touched component (typically 1 component on manifold meshes).
        let mut weights: Vec<(usize, i64)> = Vec::new();
        for &(row, sign) in &fv.appearances {
            let c = row_comp[row as usize];
            if let Some(entry) = weights.iter_mut().find(|x| x.0 == c) {
                entry.1 += sign as i64;
            } else {
                weights.push((c, sign as i64));
            }
        }
        if weights.len() == 1 {
            let (c, w) = weights[0];
            if w != 0 {
                comp_fixed_any[c].push(fi);
                match w.abs() {
                    1 => comp_fixed_w1[c].push((fi, w)),
                    2 => comp_fixed_w2[c].push((fi, w)),
                    _ => {}
                }
            }
        } else {
            for (c, w) in weights {
                if w != 0 {
                    comp_fixed_any[c].push(fi);
                }
            }
        }
    }

    let mut rng = SplitMix64::new(p.seed);
    let apply_fixed_delta = |fi: usize,
                             delta: i64,
                             fixed_vars: &[FixedVar],
                             x_val: &mut [i64],
                             rem: &mut [i64],
                             row_comp: &[usize],
                             comp_sum: &mut [i64]| {
        let fv = &fixed_vars[fi];
        x_val[fv.var_id as usize] += delta;
        for &(row, sign) in &fv.appearances {
            let dr = -(sign as i64) * delta;
            rem[row as usize] += dr;
            comp_sum[row_comp[row as usize]] += dr;
        }
    };

    for c in 0..n_comps {
        if comp_sum[c] == 0 {
            continue;
        }
        let max_steps = (comp_sum[c].unsigned_abs() as usize)
            .saturating_mul(4)
            .saturating_add(comp_fixed_any[c].len().saturating_mul(2))
            .clamp(64, 2_000_000);
        for _step in 0..max_steps {
            let sum = comp_sum[c];
            if sum == 0 {
                break;
            }
            // Prefer |w| == 2 when |sum| >= 2, else |w| == 1; fallback to |w| == 1 if no |w| == 2 exists.
            let pool = if sum.abs() >= 2 && !comp_fixed_w2[c].is_empty() {
                &comp_fixed_w2[c]
            } else if !comp_fixed_w1[c].is_empty() {
                &comp_fixed_w1[c]
            } else if !comp_fixed_w2[c].is_empty() {
                &comp_fixed_w2[c]
            } else {
                break;
            };
            // Sample up to 32 deterministic candidates (or scan all if small) and pick the best alignment to continuous dc.
            let sample_k = pool.len().min(32);
            let scan_all = pool.len() <= 32;
            let mut best: Option<(f64, usize, i64)> = None;
            for idx in 0..sample_k {
                let (fi, w) = if scan_all { pool[idx] } else { pool[rng.gen_range(pool.len())] };
                // Changing x by `delta` changes comp_sum by `-w * delta`. Want `-w * delta` to have opposite sign of `sum`.
                let delta = if (sum > 0) == (w > 0) { 1i64 } else { -1i64 };
                let vid = fixed_vars[fi].var_id as usize;
                let d_old = x_val[vid];
                let d_new = d_old + delta;
                let dc = x_dc[vid];
                let exceed = ((d_new.abs() - 1).max(0) - (d_old.abs() - 1).max(0)) as f64;
                let cost = (d_new as f64 - dc).abs()
                    - (d_old as f64 - dc).abs()
                    + 0.25 * (d_new.abs() - d_old.abs()) as f64
                    + 4.0 * exceed;
                if best.is_none() || cost < best.unwrap().0 {
                    best = Some((cost, fi, delta));
                }
            }
            if let Some((_, fi, delta)) = best {
                apply_fixed_delta(fi, delta, &fixed_vars, &mut x_val, &mut rem, &row_comp, &mut comp_sum);
            } else {
                break;
            }
        }
        // Guaranteed fallback for adversarial non-manifold components (|w| >= 3 or cross-component fixed edges):
        // setting all fixed variables touching component `c` to 0 forces `comp_sum[c] == 0`.
        if comp_sum[c] != 0 {
            for &fi in &comp_fixed_any[c] {
                let cur = x_val[fixed_vars[fi].var_id as usize];
                if cur != 0 {
                    apply_fixed_delta(fi, -cur, &fixed_vars, &mut x_val, &mut rem, &row_comp, &mut comp_sum);
                }
            }
        }
    }

    // Second pass if a non-manifold cross-component zeroing perturbed another component.
    if comp_sum.iter().any(|&s| s != 0) {
        for fi in 0..fixed_vars.len() {
            let cur = x_val[fixed_vars[fi].var_id as usize];
            if cur != 0 {
                apply_fixed_delta(fi, -cur, &fixed_vars, &mut x_val, &mut rem, &row_comp, &mut comp_sum);
            }
        }
    }

    // 3. Primary Stage A solver (Paper §3.3 Eq. 8): exact minimum-cost flow via early-terminating SSP with
    //    integer convex edge costs aligned to `dc` and capacity escalation `lim = 1, 2, 4, ...`.
    let base_edges: Vec<(u32, u32)> = bal_vars.iter().map(|b| (b.neg_row, b.pos_row)).collect();
    let dc_bal: Vec<f64> = bal_vars.iter().map(|b| x_dc[b.var_id as usize]).collect();
    let mut fine_vals: Vec<i64> = bal_vars.iter().map(|b| x_val[b.var_id as usize]).collect();
    let mut fine_rem: Vec<i64> = rem;

    let init_lim = 1i64;
    let mut lim = init_lim;
    let mut cap_steps = 1usize;
    let max_steps = p.max_cap_steps.clamp(1, 64);
    let max_ssp_pops = 4_000_000usize;
    let mut ssp_pops = 0usize;

    let (_, pops0) = solve_mcf_ssp(n_rows, &mut fine_rem, &base_edges, &mut fine_vals, &dc_bal, lim, max_ssp_pops);
    ssp_pops += pops0;

    while fine_rem.iter().any(|&r| r != 0) && cap_steps < max_steps && ssp_pops < max_ssp_pops {
        let c_plus: i64 = fine_rem.iter().filter(|&&r| r > 0).sum();
        let max_abs_d: i64 = fine_vals.iter().map(|v| v.abs()).max().unwrap_or(0);
        cap_steps += 1;
        lim = if cap_steps == max_steps {
            max_abs_d.saturating_add(c_plus).saturating_add(4)
        } else {
            (lim.saturating_mul(2)).max(lim + 2)
        };
        let (_, pops) = solve_mcf_ssp(
            n_rows,
            &mut fine_rem,
            &base_edges,
            &mut fine_vals,
            &dc_bal,
            lim,
            max_ssp_pops - ssp_pops,
        );
        ssp_pops += pops;
    }

    // 4. Guaranteed Multi-Resolution Dinic fallback (§3.3 "Multi-Resolution MCF" + Theorem 3.1) if any residual
    //    remains after the SSP pop cap on very large or adversarial meshes.
    if fine_rem.iter().any(|&r| r != 0) {
        let mut cur_edges = base_edges.clone();
        let mut cur_vals = fine_vals.clone();
        let mut cur_rem = fine_rem.clone();
        let mut cur_n = n_rows;

        let mut level_edges: Vec<Vec<(u32, u32)>> = vec![cur_edges.clone()];
        let mut level_vals: Vec<Vec<i64>> = vec![cur_vals.clone()];
        let mut level_rems: Vec<Vec<i64>> = vec![cur_rem.clone()];
        let mut coarse_maps: Vec<CoarseLevel> = Vec::new();

        for _lvl in 0..12 {
            if cur_n < 64 {
                break;
            }
            let mut matched = vec![false; cur_n];
            let mut up = vec![u32::MAX; cur_n];
            let mut contracted = Vec::new();
            let mut next_n = 0u32;

            for (ei, &(u, v)) in cur_edges.iter().enumerate() {
                let (uu, vu) = (u as usize, v as usize);
                if uu == vu || cur_vals[ei] != 0 || cur_rem[uu] != 0 || cur_rem[vu] != 0 {
                    continue;
                }
                if matched[uu] || matched[vu] {
                    continue;
                }
                matched[uu] = true;
                matched[vu] = true;
                up[uu] = next_n;
                up[vu] = next_n;
                next_n += 1;
                contracted.push((ei, u, v));
            }

            if contracted.len() * 20 < cur_n {
                break;
            }

            for slot in &mut up {
                if *slot == u32::MAX {
                    *slot = next_n;
                    next_n += 1;
                }
            }

            let mut is_contracted = vec![false; cur_edges.len()];
            for &(ei, _, _) in &contracted {
                is_contracted[ei] = true;
            }

            let mut next_edges = Vec::with_capacity(cur_edges.len() - contracted.len());
            let mut next_vals = Vec::with_capacity(cur_edges.len() - contracted.len());
            let mut surviving = Vec::with_capacity(cur_edges.len() - contracted.len());
            for (ei, &(u, v)) in cur_edges.iter().enumerate() {
                if is_contracted[ei] {
                    continue;
                }
                let (pu, pv) = (up[u as usize], up[v as usize]);
                if pu == pv {
                    continue;
                }
                surviving.push((ei, pu, pv));
                next_edges.push((pu, pv));
                next_vals.push(cur_vals[ei]);
            }

            let mut next_rem = vec![0i64; next_n as usize];
            for (node, &r) in cur_rem.iter().enumerate() {
                next_rem[up[node] as usize] += r;
            }

            coarse_maps.push(CoarseLevel { n_nodes: next_n as usize, up, contracted, surviving });
            cur_n = next_n as usize;
            cur_edges = next_edges;
            cur_vals = next_vals;
            cur_rem = next_rem;
            level_edges.push(cur_edges.clone());
            level_vals.push(cur_vals.clone());
            level_rems.push(cur_rem.clone());
        }
        st.multires_levels = level_edges.len();

        let top = level_edges.len() - 1;
        let mut top_vals = std::mem::take(&mut level_vals[top]);
        let mut top_rem = std::mem::take(&mut level_rems[top]);
        let top_n = if top == 0 { n_rows } else { coarse_maps[top - 1].n_nodes };
        solve_level_flow(top_n, &mut top_rem, &level_edges[top], &mut top_vals, lim, true);
        if top_rem.iter().any(|&r| r != 0) {
            solve_level_flow(top_n, &mut top_rem, &level_edges[top], &mut top_vals, lim, false);
        }

        fine_vals = top_vals;
        fine_rem = top_rem;

        for lvl in (0..top).rev() {
            let cmap = &coarse_maps[lvl];
            let mut vals = std::mem::take(&mut level_vals[lvl]);
            let mut rems = std::mem::take(&mut level_rems[lvl]);
            let edges = &level_edges[lvl];
            let n_lvl = if lvl == 0 { n_rows } else { coarse_maps[lvl - 1].n_nodes };
            let _ = &cmap.up;

            for (coarse_ei, &(fine_ei, _, _)) in cmap.surviving.iter().enumerate() {
                let df = fine_vals[coarse_ei] - vals[fine_ei];
                if df != 0 {
                    let (u, v) = edges[fine_ei];
                    vals[fine_ei] += df;
                    rems[u as usize] += df;
                    rems[v as usize] -= df;
                }
            }

            for &(fine_ei, u, v) in &cmap.contracted {
                let need = rems[v as usize];
                if need != 0 {
                    let d = vals[fine_ei];
                    let cap_fwd = (lim - d).max(0);
                    let cap_bwd = (d + lim).max(0);
                    let df = need.clamp(-cap_bwd, cap_fwd);
                    if df != 0 {
                        vals[fine_ei] += df;
                        rems[u as usize] += df;
                        rems[v as usize] -= df;
                    }
                }
            }

            if rems.iter().any(|&r| r != 0) {
                solve_level_flow(n_lvl, &mut rems, edges, &mut vals, lim, true);
            }
            if rems.iter().any(|&r| r != 0) {
                solve_level_flow(n_lvl, &mut rems, edges, &mut vals, lim, false);
            }

            fine_vals = vals;
            fine_rem = rems;
        }

        while fine_rem.iter().any(|&r| r != 0) && cap_steps < max_steps {
            let c_plus: i64 = fine_rem.iter().filter(|&&r| r > 0).sum();
            let max_abs_d: i64 = fine_vals.iter().map(|v| v.abs()).max().unwrap_or(0);
            cap_steps += 1;
            lim = if cap_steps == max_steps {
                max_abs_d.saturating_add(c_plus).saturating_add(4)
            } else {
                (lim.saturating_mul(2)).max(lim + 2)
            };
            solve_level_flow(n_rows, &mut fine_rem, &level_edges[0], &mut fine_vals, lim, false);
        }
    } else {
        st.multires_levels = 1;
    }
    st.cap_steps = cap_steps;

    // Write back balanced + fixed scalar variables to fm.d.
    for (i, bv) in bal_vars.iter().enumerate() {
        x_val[bv.var_id as usize] = fine_vals[i];
    }
    for e in 0..ne {
        fm.d[e] = [x_val[2 * e], x_val[2 * e + 1]];
    }

    st.charged_faces_after = fm.count_charged_faces();
    st.seconds_flow = t0.elapsed().as_secs_f64();
    st
}

/// Paper §3.3 ("Subdivision on Integer Offsets", Fig. 6): subdivide every edge with `|d|_inf > 1` into two halves
/// while preserving Eq. (3) (`residual == [0, 0]`) and orientation holonomy identically on every triangle.
///
/// Returns `(splits_performed, remaining_long_edges)`.
pub fn split_long_lattice_edges(fm: &mut FlowMesh, max_iters: usize) -> (usize, usize) {
    if max_iters == 0 || fm.edges.is_empty() || fm.tris.is_empty() {
        return (0, fm.count_long_edges());
    }

    let init_edges = fm.edges.len();
    let max_splits = init_edges.saturating_mul(max_iters).clamp(128, 600_000);
    let mut edge_alive = vec![true; fm.edges.len()];
    let mut tri_alive = vec![true; fm.tris.len()];

    // Longest-edge-first max-heap: (d_norm2, d_linf, Reverse(edge_id))
    let mut heap: BinaryHeap<(i64, i64, Reverse<u32>)> = BinaryHeap::new();
    let edge_key = |d: I2, eid: u32| -> Option<(i64, i64, Reverse<u32>)> {
        let linf = d[0].abs().max(d[1].abs());
        if linf > 1 {
            Some((d[0] * d[0] + d[1] * d[1], linf, Reverse(eid)))
        } else {
            None
        }
    };
    for (eid, &d) in fm.d.iter().enumerate() {
        if let Some(k) = edge_key(d, eid as u32) {
            heap.push(k);
        }
    }

    let mut splits = 0usize;

    while let Some((_, _, Reverse(eid_u32))) = heap.pop() {
        if splits >= max_splits {
            break;
        }
        let eid = eid_u32 as usize;
        if eid >= edge_alive.len() || !edge_alive[eid] {
            continue;
        }
        let d_uv = fm.d[eid];
        if d_uv[0].abs().max(d_uv[1].abs()) <= 1 {
            continue;
        }

        let (u, v) = fm.edges[eid]; // canonical u < v
        let (uu, vu) = (u as usize, v as usize);
        let r_uv = fm.edge_rot[eid];
        let is_bnd = fm.orig_boundary[eid];

        // Collect active incident triangles (snapshot because we mutate fm.tris / fm.edge_faces).
        let inc_tris: Vec<usize> = fm.edge_faces[eid]
            .iter()
            .copied()
            .map(|f| f as usize)
            .filter(|&f| tri_alive[f])
            .collect();

        // Compute candidate split halves (h1, h2) with h1 + h2 == d_uv:
        // Candidate A: truncating div 2; Candidate B: swapped (for odd components).
        let ha1 = [d_uv[0] / 2, d_uv[1] / 2];
        let ha2 = [d_uv[0] - ha1[0], d_uv[1] - ha1[1]];
        let cand_b = ha1 != ha2;

        // Precompute for each incident triangle: opposite vertex w, orientation relative to (u,v), and ewu/euw in u's frame.
        struct IncInfo {
            w: u32,
            forward: bool, // true if triangle has u -> v, false if v -> u
            ref_vec: I2,   // if forward: w -> u in u's frame; if !forward: u -> w in u's frame
            k_side: u8,    // parent rotation on split side
            e_s1: (u32, u8), // parent side (side + 1) % 3
            e_s2: (u32, u8), // parent side (side + 2) % 3
            parent_sing: bool,
        }
        let mut inc_info: Vec<IncInfo> = Vec::with_capacity(inc_tris.len());
        for &f in &inc_tris {
            let t = fm.tris[f];
            let Some(side) = (0..3).find(|&k| fm.tri_edges[f][k].0 == eid_u32) else {
                continue;
            };
            let (a, b, w) = (t[side], t[(side + 1) % 3], t[(side + 2) % 3]);
            let vecs = fm.tri_vecs(f);
            let k_side = fm.tri_edges[f][side].1;
            let e_s1 = fm.tri_edges[f][(side + 1) % 3];
            let e_s2 = fm.tri_edges[f][(side + 2) % 3];
            let parent_sing = fm.singular[f];
            if a == u && b == v {
                // conv(t[0] -> u) = (4 - k_side) & 3
                let rot_to_u = (4 - k_side) & 3;
                let ewu = r90(vecs[(side + 2) % 3], rot_to_u);
                inc_info.push(IncInfo { w, forward: true, ref_vec: ewu, k_side, e_s1, e_s2, parent_sing });
            } else {
                // a == v, b == u: v_{side} = -conv(u -> t[0])(d_uv) => conv(t[0] -> u) = (6 - k_side) & 3
                let rot_to_u = (6 - k_side) & 3;
                let euw = r90(vecs[(side + 1) % 3], rot_to_u);
                inc_info.push(IncInfo { w, forward: false, ref_vec: euw, k_side, e_s1, e_s2, parent_sing });
            }
        }

        let score_split = |h1: I2| -> (i64, i64) {
            let mut max_n2 = 0i64;
            let mut sum_n2 = 0i64;
            for info in &inc_info {
                let wm = if info.forward {
                    [info.ref_vec[0] + h1[0], info.ref_vec[1] + h1[1]]
                } else {
                    [h1[0] - info.ref_vec[0], h1[1] - info.ref_vec[1]]
                };
                let n2 = wm[0] * wm[0] + wm[1] * wm[1];
                max_n2 = max_n2.max(n2);
                sum_n2 += n2;
            }
            (max_n2, sum_n2)
        };

        let (h1, h2) = if cand_b && score_split(ha2) < score_split(ha1) {
            (ha2, ha1)
        } else {
            (ha1, ha2)
        };

        // 1. Add midpoint vertex m (m > all existing vertex indices).
        let m = fm.pos.len() as u32;
        fm.pos.push(mid(fm.pos[uu], fm.pos[vu]));
        let nm_raw = add(fm.n[uu], fm.n[vu]);
        let nm = if norm(nm_raw) > 1e-14 { normalize(nm_raw) } else { fm.n[uu] };
        fm.n.push(nm);
        let qv_aligned = rot90(fm.n[vu], fm.q[vu], r_uv);
        let qm_raw = proj_t(nm, add(fm.q[uu], qv_aligned));
        let qm = if norm(qm_raw) > 1e-14 { normalize(qm_raw) } else { any_perp(nm) };
        fm.q.push(qm);
        let om_raw = mid(fm.o[uu], fm.o[vu]);
        let om = sub(om_raw, scale(nm, dot(nm, sub(om_raw, fm.pos[m as usize]))));
        fm.o.push(om);
        let edge_dir = normalize(sub(fm.pos[vu], fm.pos[uu]));
        let sn = match (fm.snap[uu], fm.snap[vu]) {
            (Snap::Line(ta), Snap::Line(tb)) if dot(ta, tb).abs() > 0.85 && dot(ta, edge_dir).abs() > 0.85 => {
                let t = proj_t(nm, add(ta, scale(tb, dot(ta, tb).signum())));
                if norm(t) > 1e-14 { Snap::Line(normalize(t)) } else { Snap::None }
            }
            (Snap::Point, Snap::Line(t)) | (Snap::Line(t), Snap::Point) if dot(t, edge_dir).abs() > 0.85 => {
                let tp = proj_t(nm, t);
                if norm(tp) > 1e-14 { Snap::Line(normalize(tp)) } else { Snap::None }
            }
            _ => Snap::None,
        };
        fm.snap.push(sn);
        fm.rel.push(0.5 * (fm.rel[uu] + fm.rel[vu]));

        // 2. Retire old edge and its active triangles.
        edge_alive[eid] = false;
        for &f in &inc_tris {
            tri_alive[f] = false;
        }

        // Helper to insert a new canonical edge (a < m) or reuse if already created (pillow mesh guard).
        let add_edge = |fm: &mut FlowMesh,
                        edge_alive: &mut Vec<bool>,
                        heap: &mut BinaryHeap<(i64, i64, Reverse<u32>)>,
                        a: u32,
                        b: u32,
                        rot: u8,
                        d_val: I2,
                        orig_bnd: bool|
         -> u32 {
            let key = ekey(a, b);
            if let Some(&existing) = fm.edge_index.get(&key) {
                if edge_alive[existing as usize] {
                    return existing;
                }
            }
            let new_id = fm.edges.len() as u32;
            fm.edges.push(key);
            fm.edge_index.insert(key, new_id);
            fm.edge_rot.push(rot & 3);
            fm.d.push(d_val);
            fm.dc.push([d_val[0] as f64, d_val[1] as f64]);
            fm.edge_faces.push(Vec::new());
            fm.orig_boundary.push(orig_bnd);
            edge_alive.push(true);
            if let Some(hk) = edge_key(d_val, new_id) {
                heap.push(hk);
            }
            new_id
        };

        // Add (u, m) with rot=0, d=h1, and (v, m) with rot=(4-r_uv)&3, d=r90(-h2, r_uv).
        let e_um = add_edge(fm, &mut edge_alive, &mut heap, u, m, 0, h1, is_bnd);
        let d_vm = r90([-h2[0], -h2[1]], r_uv);
        let e_vm = add_edge(fm, &mut edge_alive, &mut heap, v, m, (4 - r_uv) & 3, d_vm, is_bnd);

        // 3. For each incident triangle, add (w, m) and two CCW child triangles carrying the parent's exact frame
        //    rotations so both regular and orientation-singular parents preserve Eq. (3) identically.
        for info in inc_info {
            let w = info.w;
            let r_wu = fm.r_dir(w, u);
            let w_to_m_in_u = if info.forward {
                [info.ref_vec[0] + h1[0], info.ref_vec[1] + h1[1]]
            } else {
                [h1[0] - info.ref_vec[0], h1[1] - info.ref_vec[1]]
            };
            // Convert w->m from u's frame to w's frame: conv(u -> w) = (4 - r_{w,u}) & 3.
            let d_wm = r90(w_to_m_in_u, (4 - r_wu) & 3);
            let e_wm = add_edge(fm, &mut edge_alive, &mut heap, w, m, r_wu, d_wm, false);

            type ChildSpec = ([u32; 3], [(u32, u8); 3], bool);
            let children: [ChildSpec; 2] = if info.forward {
                // Parent (u, v, w): k_u_to_p = info.k_side
                let k_u_to_p = info.k_side;
                let k_wm_in_p = (k_u_to_p + r_wu) & 3;
                let k_mv_in_p = (k_u_to_p + 2 + 4 - r_uv) & 3;
                // Child 1: [u, m, w] -> (u->m), (m->w), (w->u) [always regular]
                let fe1 = [(e_um, k_u_to_p), (e_wm, (k_wm_in_p + 2) & 3), info.e_s2];
                // Child 2: [m, v, w] -> (m->v), (v->w), (w->m) [inherits parent singularity]
                let fe2 = [(e_vm, k_mv_in_p), info.e_s1, (e_wm, k_wm_in_p)];
                [([u, m, w], fe1, false), ([m, v, w], fe2, info.parent_sing)]
            } else {
                // Parent (v, u, w): k_u_to_p = (info.k_side + 2) & 3
                let k_u_to_p = (info.k_side + 2) & 3;
                let k_wm_in_p = (k_u_to_p + r_wu) & 3;
                let k_vm_in_p = (k_u_to_p + 4 - r_uv) & 3;
                // Child 1: [m, u, w] -> (m->u), (u->w), (w->m) [always regular]
                let fe1 = [(e_um, (k_u_to_p + 2) & 3), info.e_s1, (e_wm, k_wm_in_p)];
                // Child 2: [v, m, w] -> (v->m), (m->w), (w->v) [inherits parent singularity]
                let fe2 = [(e_vm, k_vm_in_p), (e_wm, (k_wm_in_p + 2) & 3), info.e_s2];
                [([m, u, w], fe1, false), ([v, m, w], fe2, info.parent_sing)]
            };

            for (ct, fe, sing) in children {
                let f_new = fm.tris.len() as u32;
                for &(ce, _) in &fe {
                    fm.edge_faces[ce as usize].push(f_new);
                }
                fm.tris.push(ct);
                fm.tri_edges.push(fe);
                fm.singular.push(sing);
                tri_alive.push(true);
            }
        }

        splits += 1;
    }

    // 4. Compact dead edges and triangles so indices remain dense and clean for Stages B–D.
    if splits > 0 {
        compact_flow_mesh(fm, &edge_alive, &tri_alive);
    }

    (splits, fm.count_long_edges())
}

/// Remove dead edges and triangles after subdivision, rebuilding dense indices cleanly.
fn compact_flow_mesh(fm: &mut FlowMesh, edge_alive: &[bool], tri_alive: &[bool]) {
    let mut old_to_new_e = vec![u32::MAX; fm.edges.len()];
    let mut new_edges = Vec::with_capacity(fm.edges.len());
    let mut new_rot = Vec::with_capacity(fm.edges.len());
    let mut new_d = Vec::with_capacity(fm.edges.len());
    let mut new_dc = Vec::with_capacity(fm.edges.len());
    let mut new_bnd = Vec::with_capacity(fm.edges.len());
    let mut new_idx: HashMap<(u32, u32), u32> = HashMap::with_capacity(fm.edges.len());

    for e in 0..fm.edges.len() {
        if !edge_alive[e] {
            continue;
        }
        let nid = new_edges.len() as u32;
        old_to_new_e[e] = nid;
        new_edges.push(fm.edges[e]);
        new_idx.insert(fm.edges[e], nid);
        new_rot.push(fm.edge_rot[e]);
        new_d.push(fm.d[e]);
        new_dc.push(fm.dc[e]);
        new_bnd.push(fm.orig_boundary[e]);
    }

    let mut new_tris = Vec::with_capacity(fm.tris.len());
    let mut new_te = Vec::with_capacity(fm.tris.len());
    let mut new_sing = Vec::with_capacity(fm.tris.len());
    let mut new_ef = vec![Vec::new(); new_edges.len()];

    for f in 0..fm.tris.len() {
        if !tri_alive[f] {
            continue;
        }
        let nf_id = new_tris.len() as u32;
        let mut fe = fm.tri_edges[f];
        for item in &mut fe {
            let ne = old_to_new_e[item.0 as usize];
            debug_assert!(ne != u32::MAX);
            item.0 = ne;
            new_ef[ne as usize].push(nf_id);
        }
        new_tris.push(fm.tris[f]);
        new_te.push(fe);
        new_sing.push(fm.singular[f]);
    }

    fm.edges = new_edges;
    fm.edge_index = new_idx;
    fm.edge_rot = new_rot;
    fm.d = new_d;
    fm.dc = new_dc;
    fm.orig_boundary = new_bnd;
    fm.tris = new_tris;
    fm.tri_edges = new_te;
    fm.singular = new_sing;
    fm.edge_faces = new_ef;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{grid, icosphere};
    use crate::quad::posfield::{position_field, vertex_normals, vertex_orientation, PosParams};

    #[test]
    fn balancing_balances_all_tree_edges_on_sphere_and_grid() {
        for m in [grid(12), icosphere(1.0, 3)] {
            let n = vertex_normals(&m);
            let snap = vec![Snap::None; m.n_verts()];
            let fs = crate::FeatureSet::default();
            let (cf, _) = crate::field::cross_field(&m, &fs, None, &Default::default()).unwrap();
            let q = vertex_orientation(&m, &n, &cf.directions(), &snap);
            let pf = position_field(&m, &n, &q, &snap, 0.25, &PosParams::default());
            let fm = FlowMesh::from_posfield(&m, &pf, &snap);
            let rot = balance_equations(&fm);
            let mut bal = 0usize;
            let mut unbal = 0usize;
            for (e, ef) in fm.edge_faces.iter().enumerate() {
                if ef.len() != 2 {
                    continue;
                }
                let (f, g) = (ef[0] as usize, ef[1] as usize);
                let kf = (fm.tri_edges[f].iter().find(|x| x.0 == e as u32).unwrap().1 + rot[f]) & 3;
                let kg = (fm.tri_edges[g].iter().find(|x| x.0 == e as u32).unwrap().1 + rot[g]) & 3;
                if ((kf + 2) & 3) == kg {
                    bal += 1;
                } else {
                    unbal += 1;
                }
            }
            // Every spanning-tree edge is balanced (bal >= nf - 1), and singularity-free meshes have 0 unbalanced edges.
            assert!(bal + 1 >= m.n_faces(), "bal={bal}, nf={}", m.n_faces());
            if fm.singular.iter().all(|&s| !s) {
                assert_eq!(unbal, 0, "singularity-free mesh must balance all interior edges");
            } else {
                assert!(bal > 4 * unbal, "bal={bal}, unbal={unbal}");
            }
        }
    }

    #[test]
    fn stage_a_zeroes_all_residuals_and_subdivides_long_edges_on_sphere_and_open_grid() {
        for (label, m, scale) in [("open_grid", grid(16), 0.14), ("closed_sphere", icosphere(1.0, 3), 0.3)] {
            let n = vertex_normals(&m);
            let snap = vec![Snap::None; m.n_verts()];
            let fs = crate::FeatureSet::default();
            let (cf, _) = crate::field::cross_field(&m, &fs, None, &Default::default()).unwrap();
            let q = vertex_orientation(&m, &n, &cf.directions(), &snap);
            let pf = position_field(&m, &n, &q, &snap, scale, &PosParams::default());
            let mut fm = FlowMesh::from_posfield(&m, &pf, &snap);
            let p = FlowParams::default();
            let st = solve_integer_flow(&mut fm, &p);
            assert_eq!(st.charged_faces_after, 0, "{label}: {st:?}");
            for f in 0..fm.tris.len() {
                assert_eq!(fm.residual(f), [0, 0], "{label}: face {f} residual nonzero after flow");
            }
            let (_splits, long_left) = split_long_lattice_edges(&mut fm, p.max_subdiv_steps);
            assert_eq!(long_left, 0, "{label}: long edges left after subdivide");
            for f in 0..fm.tris.len() {
                assert_eq!(fm.residual(f), [0, 0], "{label}: face {f} residual broke during subdivide");
            }
            for (e, d) in fm.d.iter().enumerate() {
                assert!(d[0].abs() <= 1 && d[1].abs() <= 1, "{label}: edge {e} still long {d:?}");
            }
        }
    }

    #[test]
    fn split_long_lattice_edges_handles_paper_fig6_long_edges_preserving_zero_residual() {
        // Two triangles sharing diagonal (0, 2) with long offsets d02=(1,2), d03=(0,2), d12=(0,2), d01=(1,0), d23=(-1,0).
        // Paper Fig. 6 configuration (0-indexed: 0=v1, 1=v2, 2=v3, 3=v4).
        let pos = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        let m = TriMesh::new(pos, tris);
        let n = vec![[0.0, 0.0, 1.0]; 4];
        let q = vec![[1.0, 0.0, 0.0]; 4];
        let o = m.positions.clone();
        let pf = PosField { n, q, o, scale: 1.0, rel: Vec::new(), levels: 1, seconds: 0.0 };
        let snap = vec![Snap::None; 4];
        let mut fm = FlowMesh::from_posfield(&m, &pf, &snap);
        // Set exact Paper Fig. 6 offsets.
        let set_d = |fm: &mut FlowMesh, a: u32, b: u32, val: I2| {
            let e = fm.edge_index[&ekey(a, b)] as usize;
            fm.d[e] = val;
        };
        set_d(&mut fm, 0, 1, [1, 0]);
        set_d(&mut fm, 1, 2, [0, 2]);
        set_d(&mut fm, 0, 2, [1, 2]);
        set_d(&mut fm, 0, 3, [0, 2]);
        set_d(&mut fm, 2, 3, [-1, 0]);
        assert_eq!(fm.count_charged_faces(), 0);
        assert_eq!(fm.count_long_edges(), 3);

        let (splits, long_left) = split_long_lattice_edges(&mut fm, 12);
        assert!(splits >= 3, "splits={splits}");
        assert_eq!(long_left, 0);
        assert_eq!(fm.count_charged_faces(), 0);
        // Total discrete signed area must be conserved (2 + 2 = 4 half-quads = 2 quads).
        let total_area: i64 = (0..fm.tris.len()).map(|f| fm.signed_area(f)).sum();
        assert_eq!(total_area, 4, "area must be conserved");
        assert_eq!(fm.count_flipped_faces(), 0);
    }

    #[test]
    fn stage_a_handles_two_disconnected_components_and_zero_area_faces() {
        // Two disconnected spheres + one degenerate zero-area triangle attached cleanly.
        let s1 = icosphere(1.0, 2);
        let s2 = icosphere(1.0, 2);
        let off = s1.n_verts() as u32;
        let mut pos = s1.positions.clone();
        pos.extend(s2.positions.iter().map(|p| [p[0] + 4.0, p[1], p[2]]));
        let mut tris = s1.triangles.clone();
        tris.extend(s2.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
        // Add a zero-area collinear triangle (3 distinct vertices along a line) as a 3rd tiny component.
        let z0 = pos.len() as u32;
        pos.push([10.0, 0.0, 0.0]);
        pos.push([10.5, 0.0, 0.0]);
        pos.push([11.0, 0.0, 0.0]);
        tris.push([z0, z0 + 1, z0 + 2]);
        let m = TriMesh::new(pos, tris);

        let n = vertex_normals(&m);
        let snap = vec![Snap::None; m.n_verts()];
        let dirs = vec![[1.0, 0.0, 0.0]; m.n_faces()];
        let q = vertex_orientation(&m, &n, &dirs, &snap);
        let pf = position_field(&m, &n, &q, &snap, 0.35, &PosParams::default());
        let mut fm = FlowMesh::from_posfield(&m, &pf, &snap);
        let st = solve_integer_flow(&mut fm, &FlowParams::default());
        assert_eq!(st.charged_faces_after, 0, "{st:?}");
        let (_, long_left) = split_long_lattice_edges(&mut fm, 12);
        assert_eq!(long_left, 0);
        assert_eq!(fm.count_charged_faces(), 0);
    }
}
