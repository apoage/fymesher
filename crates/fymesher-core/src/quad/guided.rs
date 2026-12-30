//! M4: guide consumption in the quad pipeline (route A first) and the M4 gate checks. Own code.
//!
//! What each guide does (docs/API.md §guides, docs/DESIGN.md §2):
//! - `strokes[kind = flow]`, `loops[keep = soft]`: cross-field alignment (soft; a flow stroke with weight >=
//!   `FieldParams::stroke_hard_weight` is hard). Measured on the output by `check` (mean / p95 stroke alignment).
//! - `loops[keep = exact]` (+ their `extra_loops`, offset along the surface by `GuideParams::extra_loop_spacing_rel` x the
//!   quad edge) and `strokes[kind = feature]` (+ `features.force`): projected onto the working copy, turned into edge
//!   paths there (feature edges: hard field constraint + crease snaps for the lattice), then **imprinted** into the
//!   extracted mesh (the closest edge path is found and its vertices are moved onto the guide line) and **locked** through
//!   the LOD chain (a ring collapse keeps a locked vertex in place; a ring joining two different locked lines is refused),
//!   re-projected after the refit, imprinted again on every output LOD.
//! - `strokes[kind = seam]`: the closest edge path of every output LOD is reported (`LodGuides::seams`, written by the CLI
//!   as `lod<k>_seams_v01.json`); vertices are not moved.
//! - `poles`: prescribed field singularities (`field::apply_poles`); `check` reports the nearest irregular vertex.
//! - `symmetry`: the working copy is cut at the plane, the half is remeshed at half the budget (plane edges are features,
//!   plane vertices are locked to the plane), and every LOD is mirrored and welded (`quad_remesh_guided`).
//! - `density`: per-vertex lattice spacing (`Guides::sizing`) for route A's adaptive position field.

use super::poly::PolyMesh;
use crate::bvh::Bvh;
use crate::guides::{Guides, StrokeKind};
use crate::math::*;
use crate::mesh::{ekey, TriMesh};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GuideParams {
    /// Spacing of `extra_loops` (x the LOD0 quad edge).
    pub extra_loop_spacing_rel: f64,
    /// Resampling step of the guide lines (x the LOD0 quad edge) before projection onto the surface.
    pub resample_rel: f64,
    /// Imprint exact loops / feature strokes into the extraction and every LOD (off = field + snaps only).
    pub imprint: bool,
    /// Lock imprinted vertices (and the mirror plane) through the LOD ring collapses.
    pub lock: bool,
    /// Distance penalty of the edge-path search (cost = length x (1 + w x mean distance / mean edge)).
    pub path_weight: f64,
    /// Loop-exists tolerance of `check` (x the input's bounding-box diagonal).
    pub check_tol_rel: f64,
    /// Use the guides' density regions as route A's sizing.
    pub density: bool,
    /// Symmetry: "seam" (default: the plane section of the working copy is an exact guide loop; each full LOD is split
    /// at it, its positive half mirrored) or "half" (the working copy is cut at the plane and the open half remeshed at
    /// half the budget; route A handles the open border poorly: measured in FYMESHER-M4, kept as an option).
    pub symmetry_mode: String,
    /// Relaxation around the imprint: rings around the moved vertices and Laplacian steps (0 steps = off).
    pub relax_rings: usize,
    pub relax_steps: usize,
    /// Symmetry "seam": vertices within this many mean edges of the plane are put on it before the clip
    /// (`clip_positive`).
    pub clip_snap_rel: f64,
    /// Symmetry "seam": reduce a half over budget / 2 (under the locks) so the mirrored LOD stays within the budget.
    pub mirror_budget: bool,
    /// Rim guard (V-FYMESHER-M4 MUST-3), guided runs only: vertices on an edge whose dihedral angle exceeds this many
    /// degrees are locked through the LOD reduction (per sharp-edge component: a rim may coarsen along itself, never
    /// move onto a guide line) and are not taken by the imprint's edge paths on meshes coarser than 1.5 x the LOD0 quad
    /// edge (unless within 0.6 mean edges of the line). 0 = off.
    pub rim_guard_deg: f64,
    /// Scale-ladder rung choice (V-FYMESHER-M4 MUST-3): the imprint cost of a rung counts at most this much against
    /// its quad share. Negative = uncapped (the default): measured in FYMESHER-M4 rework-1 (docs/STATUS.md §M4-R1), a
    /// cap of 0.1 picked a rung the hoops fit worse and raised the barrel's Hausdorff (hoops_nosym L0 50 -> 87 mm,
    /// L2 75 -> 169 mm), with no consistent gain in stroke alignment.
    pub ladder_gcost_cap: f64,
    /// Stroke tangents for the alignment check: window half-width along the line as drawn (x the LOD0 quad edge).
    pub align_window_rel: f64,
    /// Scale-ladder rung choice with exact guide lines: weight of the trial gap (`work_gap` of the trial-imprinted
    /// extraction, x the LOD0 quad edge) against the quad share; 0 = off (the default: weight 1 measured worse on the
    /// barrel in FYMESHER-M4 rework-1, hoops_nosym L0 50 -> 87 mm).
    pub ladder_gap_weight: f64,
    /// Symmetry gate (FYMESHER-M4 rework-2, lead decision): a `symmetry` guide is applied only when the working copy's
    /// mirror Hausdorff (the surface against its own mirror image, `mirror_asymmetry`) is at most this many x its
    /// bounding-box diagonal; otherwise the run warns, skips the symmetry and remeshes the guides as given (reported in
    /// `GuideRunReport::symmetry_gate`). A large value (e.g. 1.0) forces the symmetry.
    pub symmetry_max_asym_rel: f64,
    /// Area samples of the symmetry gate's measurement.
    pub symmetry_asym_samples: usize,
    /// Lock-share release (FYMESHER-M4 rework-2 item 1): on a LOD where the exact lines (not the mirror seams) would hold
    /// more than this share of the LOD's vertices (line length / the LOD's quad edge, against budget / 2 vertices), loops
    /// are released lowest `priority` first until they fit; a released loop is no longer locked, imprinted or required on
    /// that LOD and the coarser ones (reported per LOD in `LodGuides::released`). 0 = off.
    pub lock_share_max: f64,
    /// Crossing vertices (FYMESHER-M4 rework-2 item 2): where an exact line crosses a mirror seam, the nearest mesh
    /// vertex (within `crossing_max_rel` mean edges) is moved onto the crossing point before the seam is imprinted, and
    /// both lines' edge paths must pass through it (the shambler's neck could not cross the imprinted seam).
    pub crossing_insert: bool,
    pub crossing_max_rel: f64,
    /// Extra-loop spacing in mesh units (set by the run from `extra_loop_spacing_rel` x the LOD0 quad edge; not a user
    /// parameter).
    #[serde(skip)]
    pub extra_loop_spacing_abs: f64,
    /// The LOD0 quad edge in mesh units (set by the run; the imprint's rim guard applies on meshes coarser than 1.5 x
    /// this).
    #[serde(skip)]
    pub lod0_edge_abs: f64,
    /// Crossing points of the exact lines with the mirror seams, (line id, point), as the symmetric output and the check
    /// see them (set by `quad_remesh_guided` from the lines on the symmetrised working copy; not a user parameter).
    /// Empty = computed from the run's own lines (`line_crossings`).
    #[serde(skip)]
    pub crossing_points: Vec<(String, V3)>,
    /// FYM-G1q (opt-in, default off): exact guide lines as HARD integer alignment constraints of the greedy route A
    /// (`offsets::lock_across`, Bommes et al. 2009): the integer step across each guide edge of the working copy is 0
    /// and the offset repair may not change it. Not used by `integer_solver: "flow"`.
    #[serde(skip_serializing_if = "is_false")]
    pub align_integer: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

impl Default for GuideParams {
    fn default() -> Self {
        GuideParams { extra_loop_spacing_rel: 1.0, resample_rel: 0.125, imprint: true, lock: true, path_weight: 20.0, check_tol_rel: 1e-3, density: true, symmetry_mode: "seam".into(), relax_rings: 2, relax_steps: 4, clip_snap_rel: 0.03, mirror_budget: true, rim_guard_deg: 50.0, ladder_gcost_cap: -1.0, align_window_rel: 0.5, ladder_gap_weight: 0.0, symmetry_max_asym_rel: SYM_MAX_ASYM_REL, symmetry_asym_samples: 50_000, crossing_insert: true, crossing_max_rel: 1.0, lock_share_max: 0.25, extra_loop_spacing_abs: 0.0, lod0_edge_abs: 0.0, crossing_points: Vec::new(), align_integer: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PathKind {
    ExactLoop,
    /// An extra loop of an exact loop (exact itself).
    ExtraExact,
    SoftLoop,
    ExtraSoft,
    Feature,
    Seam,
    Flow,
}

impl PathKind {
    /// Imprinted and locked.
    pub fn exact(self) -> bool {
        matches!(self, PathKind::ExactLoop | PathKind::ExtraExact | PathKind::Feature)
    }
}

/// One guide line, projected onto the surface and resampled.
#[derive(Clone, Debug, Serialize)]
pub struct GPath {
    pub id: String,
    pub kind: PathKind,
    pub closed: bool,
    pub weight: f64,
    pub pts: Vec<V3>,
    /// Unit tangents at `pts` from the line as drawn (before the projection onto the surface), averaged over a window
    /// of +- `GuideParams::align_window_rel` x the quad edge (`prepare`); empty = finite differences of `pts`.
    /// `alignment` measures against these (V-FYMESHER-M4 MUST-4: the projection onto a bumpy surface added ~6 degrees
    /// of tangent noise at 2 mm steps).
    #[serde(skip)]
    pub tangents: Vec<V3>,
}

impl GPath {
    pub fn segments(&self) -> Vec<(V3, V3)> {
        let mut s: Vec<(V3, V3)> = self.pts.windows(2).map(|w| (w[0], w[1])).collect();
        if self.closed && self.pts.len() > 2 {
            s.push((*self.pts.last().unwrap(), self.pts[0]));
        }
        s
    }
    pub fn length(&self) -> f64 {
        self.segments().iter().map(|(a, b)| dist(*a, *b)).sum()
    }
}

/// A guide line with its segment tree and cumulative arc length (closest point + parameter queries).
pub struct PathIndex {
    pub segs: Vec<(V3, V3)>,
    pub cum: Vec<f64>,
    pub len: f64,
    pub bvh: Bvh,
}

impl PathIndex {
    pub fn new(p: &GPath) -> Self {
        let segs = p.segments();
        let mut cum = Vec::with_capacity(segs.len());
        let mut acc = 0.0;
        for (a, b) in &segs {
            cum.push(acc);
            acc += dist(*a, *b);
        }
        let bvh = Bvh::from_segments(&segs);
        PathIndex { segs, cum, len: acc, bvh }
    }
    /// (closest point, distance, arc-length parameter).
    pub fn closest(&self, p: V3) -> (V3, f64, f64) {
        match self.bvh.closest(p) {
            Some(h) => {
                let (a, _) = self.segs[h.prim as usize];
                (h.point, h.dist2.sqrt(), self.cum[h.prim as usize] + dist(a, h.point))
            }
            None => (p, f64::INFINITY, 0.0),
        }
    }
    /// Unit tangent of the segment nearest to `p`, and the distance.
    pub fn tangent(&self, p: V3) -> (V3, f64) {
        match self.bvh.closest(p) {
            Some(h) => {
                let (a, b) = self.segs[h.prim as usize];
                (normalize(sub(b, a)), h.dist2.sqrt())
            }
            None => ([1.0, 0.0, 0.0], f64::INFINITY),
        }
    }
    /// Point at arc length `t` (clamped / wrapped by the caller).
    pub fn at(&self, t: f64) -> V3 {
        if self.segs.is_empty() {
            return [0.0; 3];
        }
        let t = if t.is_nan() { 0.0 } else { t };
        let i = match self.cum.binary_search_by(|c| c.total_cmp(&t)) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let i = i.min(self.segs.len() - 1);
        let (a, b) = self.segs[i];
        let l = dist(a, b);
        if l <= 0.0 {
            a
        } else {
            lerp(a, b, ((t - self.cum[i]) / l).clamp(0.0, 1.0))
        }
    }
}

/// The mirror plane of a `symmetry` guide.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Plane {
    pub axis: usize,
    pub offset: f64,
}

impl Plane {
    pub fn from_guides(g: &Guides) -> Option<Plane> {
        g.symmetry.as_ref().map(|s| Plane { axis: match s.axis.as_str() { "x" => 0, "y" => 1, _ => 2 }, offset: s.offset })
    }
    pub fn d(&self, p: V3) -> f64 {
        p[self.axis] - self.offset
    }
    pub fn project(&self, mut p: V3) -> V3 {
        p[self.axis] = self.offset;
        p
    }
    pub fn mirror(&self, mut p: V3) -> V3 {
        p[self.axis] = 2.0 * self.offset - p[self.axis];
        p
    }
}

fn resample(pts: &[V3], closed: bool, step: f64) -> Vec<V3> {
    if pts.is_empty() {
        return Vec::new();
    }
    let mut src = pts.to_vec();
    if closed && src.len() > 2 {
        src.push(src[0]);
    }
    let mut out = vec![src[0]];
    for w in src.windows(2) {
        let n = (dist(w[0], w[1]) / step.max(f64::MIN_POSITIVE)).ceil().max(1.0) as usize;
        for k in 1..=n {
            out.push(lerp(w[0], w[1], k as f64 / n as f64));
        }
    }
    if closed {
        out.pop();
    }
    let tiny = 1e-12 * out.iter().map(|&p| dist(p, out[0])).fold(0.0, f64::max);
    out.dedup_by(|a, b| dist(*a, *b) <= tiny);
    out
}

/// Pieces of a polyline on the plane's positive side (d >= 0); crossings are cut exactly on the plane.
pub fn clip_polyline(pts: &[V3], closed: bool, pl: &Plane) -> Vec<(Vec<V3>, bool)> {
    if pts.iter().all(|&p| pl.d(p) >= 0.0) {
        return vec![(pts.to_vec(), closed)];
    }
    if pts.iter().all(|&p| pl.d(p) < 0.0) {
        return vec![];
    }
    // closed: start at a negative point so every positive run is a contiguous piece
    let n = pts.len();
    let start = if closed { (0..n).find(|&i| pl.d(pts[i]) < 0.0).unwrap() } else { 0 };
    let order: Vec<V3> = if closed { (0..=n).map(|k| pts[(start + k) % n]).collect() } else { pts.to_vec() };
    let mut out = Vec::new();
    let mut cur: Vec<V3> = Vec::new();
    if pl.d(order[0]) >= 0.0 {
        cur.push(order[0]);
    }
    for w in order.windows(2) {
        let (a, b) = (w[0], w[1]);
        let (da, db) = (pl.d(a), pl.d(b));
        if (da >= 0.0) != (db >= 0.0) {
            let t = da / (da - db);
            let x = pl.project(lerp(a, b, t));
            cur.push(x);
            if da >= 0.0 {
                if cur.len() >= 2 {
                    out.push((std::mem::take(&mut cur), false));
                }
                cur.clear();
            }
        }
        if db >= 0.0 {
            cur.push(b);
        }
    }
    if cur.len() >= 2 {
        out.push((cur, false));
    }
    out
}

/// Guides made consistent with a mirror plane (the output's negative half is the mirror of its positive half):
/// - a line within 10 % of its own extent of the plane is put on the plane;
/// - a line crossing the plane is rebuilt from its positive half(s): a closed line = the positive piece + its mirror
///   image (one closed line, same id), an open line = the positive pieces;
/// - a line wholly on the negative side stays (the check reads it) and its mirror image is added on the positive side
///   (id `<id>~m`), unless a positive-side line of the same kind already lies there (mean distance < 10 % of the extent);
/// - poles on the negative side get their mirror image on the positive side.
///
/// Returns (guides, notes: what was rebuilt / added).
pub fn symmetrize(g: &Guides, pl: &Plane) -> (Guides, Vec<String>) {
    let mut out = g.clone();
    let mut notes = Vec::new();
    let extent = |pts: &[V3]| -> f64 {
        let mut lo = pts[0];
        let mut hi = pts[0];
        for p in pts {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        dist(lo, hi).max(f64::MIN_POSITIVE)
    };
    // (kind tag, closed, points) of the positive-side lines, for the dedupe
    let mut pos_lines: Vec<(String, Vec<V3>)> = Vec::new();
    let fix = |pts: &[V3], closed: bool, id: &str, notes: &mut Vec<String>| -> Option<Vec<V3>> {
        let ext = extent(pts);
        let maxd = pts.iter().map(|p| pl.d(*p).abs()).fold(0.0, f64::max);
        if maxd <= 0.1 * ext {
            notes.push(format!("{id}: on the plane (projected)"));
            return Some(pts.iter().map(|p| pl.project(*p)).collect());
        }
        let all_pos = pts.iter().all(|p| pl.d(*p) >= 0.0);
        let all_neg = pts.iter().all(|p| pl.d(*p) <= 0.0);
        if all_pos || all_neg {
            return None;
        }
        let pieces = clip_polyline(pts, closed, pl);
        if closed && pieces.len() == 1 {
            let mut q = pieces[0].0.clone();
            let back: Vec<V3> = q.iter().rev().skip(1).take(q.len().saturating_sub(2)).map(|p| pl.mirror(*p)).collect();
            q.extend(back);
            notes.push(format!("{id}: crosses the plane, rebuilt from its positive half"));
            return Some(q);
        }
        let mut q: Vec<V3> = Vec::new();
        for (pp, _) in pieces {
            q.extend(pp);
        }
        notes.push(format!("{id}: crosses the plane, positive pieces kept"));
        if q.len() >= 2 { Some(q) } else { None }
    };
    for s in out.strokes.iter_mut() {
        if let Some(q) = fix(&s.points, s.closed, &s.id, &mut notes) {
            s.points = q;
        }
        if s.points.iter().all(|p| pl.d(*p) >= 0.0) {
            pos_lines.push((format!("{:?}", s.kind), s.points.clone()));
        }
    }
    for l in out.loops.iter_mut() {
        if let Some(q) = fix(&l.points, true, &l.id, &mut notes) {
            l.points = q;
        }
        if l.points.iter().all(|p| pl.d(*p) >= 0.0) {
            pos_lines.push((format!("loop:{}", l.keep), l.points.clone()));
        }
    }
    let near_existing = |tag: &str, pts: &[V3], pos_lines: &[(String, Vec<V3>)]| -> bool {
        let ext = extent(pts);
        pos_lines.iter().any(|(t, q)| {
            if t != tag {
                return false;
            }
            let segs: Vec<(V3, V3)> = q.windows(2).map(|w| (w[0], w[1])).chain(std::iter::once((*q.last().unwrap(), q[0]))).collect();
            let b = Bvh::from_segments(&segs);
            let m = pts.iter().map(|p| b.closest(*p).map(|h| h.dist2.sqrt()).unwrap_or(f64::INFINITY)).sum::<f64>() / pts.len() as f64;
            m < 0.1 * ext
        })
    };
    let mut add_s = Vec::new();
    for s in &out.strokes {
        if s.points.iter().all(|p| pl.d(*p) < 0.0) {
            let m: Vec<V3> = s.points.iter().map(|p| pl.mirror(*p)).collect();
            if near_existing(&format!("{:?}", s.kind), &m, &pos_lines) {
                notes.push(format!("{}: negative side, its mirror image is already a positive-side line", s.id));
            } else {
                notes.push(format!("{}: negative side, mirror image added as {}~m", s.id, s.id));
                let mut c = s.clone();
                c.id = format!("{}~m", s.id);
                c.points = m;
                add_s.push(c);
            }
        }
    }
    let mut add_l = Vec::new();
    for l in &out.loops {
        if l.points.iter().all(|p| pl.d(*p) < 0.0) {
            let m: Vec<V3> = l.points.iter().map(|p| pl.mirror(*p)).collect();
            if near_existing(&format!("loop:{}", l.keep), &m, &pos_lines) {
                notes.push(format!("{}: negative side, its mirror image is already a positive-side loop", l.id));
            } else {
                notes.push(format!("{}: negative side, mirror image added as {}~m", l.id, l.id));
                let mut c = l.clone();
                c.id = format!("{}~m", l.id);
                c.points = m;
                add_l.push(c);
            }
        }
    }
    out.strokes.extend(add_s);
    out.loops.extend(add_l);
    let mut add_p = Vec::new();
    for q in &out.poles {
        if pl.d(q.position) < 0.0 {
            let mut c = q.clone();
            c.position = pl.mirror(q.position);
            add_p.push(c);
        }
    }
    out.poles.extend(add_p);
    (out, notes)
}

/// The lines a symmetric output can be checked against: crossing / near-plane lines as `symmetrize` rebuilds them;
/// one-sided lines unchanged (no mirror copies added).
pub fn symmetrize_for_check(g: &Guides, pl: &Plane) -> Guides {
    let (s, _) = symmetrize(g, pl);
    let mut out = g.clone();
    for st in out.strokes.iter_mut() {
        if let Some(x) = s.strokes.iter().find(|x| x.id == st.id) {
            st.points = x.points.clone();
        }
    }
    for l in out.loops.iter_mut() {
        if let Some(x) = s.loops.iter().find(|x| x.id == l.id) {
            l.points = x.points.clone();
        }
    }
    out
}

/// Project points onto the surface (closest point).
fn project_all(bvh: &Bvh, pts: &[V3]) -> Vec<V3> {
    pts.iter().map(|&p| bvh.closest(p).map(|h| h.point).unwrap_or(p)).collect()
}

/// Offset a surface polyline sideways along the surface by `d` (sign = side), marching in 4 projected steps.
fn offset_path(work: &TriMesh, bvh: &Bvh, pts: &[V3], closed: bool, d: f64) -> Vec<V3> {
    let n = pts.len();
    let steps = 4;
    (0..n)
        .map(|i| {
            let prev = if i > 0 { pts[i - 1] } else if closed { pts[n - 1] } else { pts[i] };
            let next = if i + 1 < n { pts[i + 1] } else if closed { pts[0] } else { pts[i] };
            let t = normalize(sub(next, prev));
            let mut q = pts[i];
            let mut side: Option<V3> = None;
            for _ in 0..steps {
                let nn = bvh.closest(q).map(|h| work.face_normal(h.prim as usize)).unwrap_or([0.0, 0.0, 1.0]);
                let mut b = normalize(cross(nn, t));
                if let Some(s) = side {
                    if dot(b, s) < 0.0 {
                        b = scale(b, -1.0);
                    }
                }
                side = Some(b);
                q = add(q, scale(b, d / steps as f64));
                q = bvh.closest(q).map(|h| h.point).unwrap_or(q);
            }
            q
        })
        .collect()
}

/// Unit tangent of a line (as drawn) at the point nearest to `x`: the chord from t - w to t + w along it (wrapped on a
/// closed line, clamped at an open line's ends).
fn smooth_tangent(pi: &PathIndex, closed: bool, x: V3, w: f64) -> V3 {
    let (_, _, t) = pi.closest(x);
    let l = pi.len;
    let (a, b) = if closed {
        let w = w.min(0.25 * l);
        ((t - w).rem_euclid(l), (t + w).rem_euclid(l))
    } else {
        ((t - w).max(0.0), (t + w).min(l))
    };
    let d = sub(pi.at(b), pi.at(a));
    if norm(d) <= 1e-15 * pi.len {
        pi.tangent(x).0
    } else {
        normalize(d)
    }
}

/// Guide lines of `g` on `work` (projected, resampled; clipped to the plane's positive side when `plane` is given).
/// `s0` = the LOD0 quad edge.
pub fn prepare(work: &TriMesh, bvh: &Bvh, g: &Guides, plane: Option<Plane>, s0: f64, p: &GuideParams) -> Vec<GPath> {
    // floor 1e-5 x the working copy's diagonal: a tiny resample_rel (or a tiny s0 from a huge budget or overshoot)
    // otherwise asks for ~length / 1e-9 points (resample_rel 1e-6 aborted at 6 GB); at the defaults (0.125 x s0, s0 >=
    // 1e-4 x diag) the floor never binds
    let step = (p.resample_rel * s0).max(1e-5 * work.bbox_diag()).max(f64::MIN_POSITIVE);
    let force: HashSet<&str> = g.features.as_ref().map(|f| f.force.iter().map(|s| s.as_str()).collect()).unwrap_or_default();
    let mut raw: Vec<(String, PathKind, bool, f64, Vec<V3>, u32)> = Vec::new();
    for s in &g.strokes {
        let kind = match s.kind {
            _ if force.contains(s.id.as_str()) => PathKind::Feature,
            StrokeKind::Flow => PathKind::Flow,
            StrokeKind::Feature => PathKind::Feature,
            StrokeKind::Seam => PathKind::Seam,
        };
        raw.push((s.id.clone(), kind, s.closed, s.weight, s.points.clone(), 0));
    }
    for l in &g.loops {
        let kind = if l.keep == "exact" { PathKind::ExactLoop } else { PathKind::SoftLoop };
        raw.push((l.id.clone(), kind, true, 1.0, l.points.clone(), l.extra_loops));
    }
    let mut out = Vec::new();
    let win = (p.align_window_rel * s0).max(step);
    for (id, kind, closed, w, pts, extra) in raw {
        let src = resample(&pts, closed, step);
        let src_pi = PathIndex::new(&GPath { id: String::new(), kind, closed, weight: w, pts: src.clone(), tangents: Vec::new() });
        let tangents_of = |q: &[V3]| -> Vec<V3> { q.iter().map(|&x| smooth_tangent(&src_pi, closed, x, win)).collect() };
        if let Some(pl) = plane {
            // In half mode `work` is already cut to `d >= 0`: clip the polyline BEFORE projecting it onto `work`,
            // otherwise negative-side points project onto the cut edge and turn crossing loops into fake D-shapes.
            let src_pieces = clip_polyline(&src, closed, &pl);
            let np = src_pieces.len();
            let snap_ends = |mut q: Vec<V3>, c: bool| -> Vec<V3> {
                if !c && !q.is_empty() {
                    let last = q.len() - 1;
                    for k in [0, last] {
                        if pl.d(q[k]).abs() < 0.5 * step {
                            q[k] = pl.project(q[k]);
                        }
                    }
                }
                q
            };
            for (i, (sp, c)) in src_pieces.into_iter().enumerate() {
                let sp = if c == closed { sp } else { resample(&sp, false, step) };
                let base = snap_ends(project_all(bvh, &sp), c);
                let mut lines: Vec<(String, PathKind, Vec<V3>)> = vec![(id.clone(), kind, base.clone())];
                for j in 1..=extra {
                    let k = j.div_ceil(2) as f64;
                    let sgn = if j % 2 == 1 { 1.0 } else { -1.0 };
                    let off = offset_path(work, bvh, &base, c, sgn * k * p.extra_loop_spacing_rel * s0);
                    let ek = if kind == PathKind::ExactLoop { PathKind::ExtraExact } else { PathKind::ExtraSoft };
                    lines.push((format!("{id}+{}{}", if sgn > 0.0 { "p" } else { "m" }, k as u32), ek, off));
                }
                for (lid, lk, lp) in lines {
                    let pp = snap_ends(lp, c);
                    if pp.len() < 2 {
                        continue;
                    }
                    let pid = if np > 1 { format!("{lid}#{i}") } else { lid };
                    let tangents = tangents_of(&pp);
                    out.push(GPath { id: pid, kind: lk, closed: c, weight: w, pts: pp, tangents });
                }
            }
            continue;
        }
        let base = project_all(bvh, &src);
        let mut lines: Vec<(String, PathKind, Vec<V3>)> = vec![(id.clone(), kind, base.clone())];
        for j in 1..=extra {
            let k = j.div_ceil(2) as f64;
            let sgn = if j % 2 == 1 { 1.0 } else { -1.0 };
            let off = offset_path(work, bvh, &base, closed, sgn * k * p.extra_loop_spacing_rel * s0);
            let ek = if kind == PathKind::ExactLoop { PathKind::ExtraExact } else { PathKind::ExtraSoft };
            lines.push((format!("{id}+{}{}", if sgn > 0.0 { "p" } else { "m" }, k as u32), ek, off));
        }
        for (lid, lk, lp) in lines {
            let pieces = match plane {
                Some(pl) => clip_polyline(&lp, closed, &pl),
                None => vec![(lp, closed)],
            };
            let np = pieces.len();
            for (i, (pp, c)) in pieces.into_iter().enumerate() {
                let pp = if c == closed { pp } else { project_all(bvh, &resample(&pp, false, step)) };
                // a clipped piece keeps its plane end points exactly on the plane
                let pp: Vec<V3> = match plane {
                    Some(pl) if !c => {
                        let mut q = pp;
                        let last = q.len() - 1;
                        for k in [0, last] {
                            if pl.d(q[k]).abs() < 0.5 * step {
                                q[k] = pl.project(q[k]);
                            }
                        }
                        q
                    }
                    _ => pp,
                };
                if pp.len() < 2 {
                    continue;
                }
                let pid = if np > 1 { format!("{lid}#{i}") } else { lid.clone() };
                let tangents = tangents_of(&pp);
                out.push(GPath { id: pid, kind: lk, closed: c, weight: w, pts: pp, tangents });
            }
        }
    }
    out
}

/// Guides for the cross field from the prepared lines: flow strokes and soft loops soft (their weight), exact lines hard
/// (as flow strokes of weight `hard_weight`), seams none; poles on the kept side; density as given.
pub fn field_guides(g: &Guides, paths: &[GPath], plane: Option<Plane>, hard_weight: f64) -> Guides {
    let mut f = Guides { version: 1, ..Default::default() };
    for p in paths {
        let w = match p.kind {
            PathKind::Seam => continue,
            k if k.exact() => hard_weight,
            _ => p.weight.min(hard_weight * 0.999),
        };
        f.strokes.push(crate::guides::Stroke { id: p.id.clone(), kind: StrokeKind::Flow, points: p.pts.clone(), closed: p.closed, weight: w, source: Default::default() });
    }
    f.poles = g.poles.iter().filter(|q| plane.map(|pl| pl.d(q.position) >= 0.0).unwrap_or(true)).cloned().collect();
    f.density = g.density.clone();
    f
}

/// Shortest edge path along a guide line in a graph (`adj` from mesh edges). Anchors every ~3 mean edges along the line;
/// Dijkstra between consecutive anchors in a corridor around the line (widened when it fails); repeated vertices cut
/// out. Closed lines give a cycle (first vertex not repeated). None when the corridor search fails.
pub fn graph_path(pos: &[V3], adj: &[Vec<u32>], path: &GPath, pi: &PathIndex, h: f64, w: f64) -> Option<Vec<u32>> {
    graph_path_blocked(pos, adj, path, pi, h, w, None)
}

/// `graph_path` avoiding the `blocked` vertices (vertices of other lines, rims), except where they lie within 0.6 mean
/// edges of this line (a real crossing). (FYMESHER-M4 rework-1 tried a per-vertex penalty instead of the hard block, so
/// the neck could cross the mirror seam: the neck was then imprinted, but the shambler lost both elbows and gained
/// non-manifold edges; dropped.)
pub fn graph_path_blocked(pos: &[V3], adj: &[Vec<u32>], path: &GPath, pi: &PathIndex, h: f64, w: f64, blocked: Option<&[bool]>) -> Option<Vec<u32>> {
    graph_path_through(pos, adj, path, pi, h, w, blocked, &[])
}

/// `graph_path_blocked` through the `must` vertices (crossing vertices, FYMESHER-M4 rework-2): each is an anchor of the
/// path (never blocked); the line's other anchors within 1.5 mean edges of it (along the line) give way, the ends of an
/// open line stay.
#[allow(clippy::too_many_arguments)]
pub fn graph_path_through(pos: &[V3], adj: &[Vec<u32>], path: &GPath, pi: &PathIndex, h: f64, w: f64, blocked: Option<&[bool]>, must: &[u32]) -> Option<Vec<u32>> {
    let n = pos.len();
    if n == 0 || pi.len <= 0.0 {
        return None;
    }
    let cl: Vec<(f64, f64)> = pos.iter().map(|&p| { let c = pi.closest(p); (c.1, c.2) }).collect();
    let d: Vec<f64> = cl.iter().map(|c| c.0).collect();
    let tv: Vec<f64> = cl.iter().map(|c| c.1).collect();
    let mut radius = 2.0 * h;
    // a crossing vertex's neighbours are never blocked for this line (a crossing vertex with no edge on one side of the
    // other line is entered along that line's edge; the imprint then merges the step)
    let mut near_must = vec![false; n];
    for &m in must {
        near_must[m as usize] = true;
        for &u in &adj[m as usize] {
            near_must[u as usize] = true;
        }
    }
    for _attempt in 0..4 {
        // orphan vertices (left by doublet removal, possibly sitting on the line) never anchor a path
        let inside: Vec<bool> = d
            .iter()
            .enumerate()
            .map(|(v, &x)| x <= radius && !adj[v].is_empty() && (near_must[v] || !(blocked.map(|b| b[v]).unwrap_or(false) && x > 0.6 * h)))
            .collect();
        let cand: Vec<u32> = (0..n as u32).filter(|&v| inside[v as usize]).collect();
        if cand.is_empty() {
            radius *= 2.0;
            continue;
        }
        // capped by the vertex count: a degenerate mesh (mean edge floored at 1e-12) would ask for ~len / 3e-12 anchors
        let k = ((pi.len / (3.0 * h)).ceil() as usize).max(if path.closed { 4 } else { 2 }).min(n.saturating_mul(4).max(4));
        let anchors_t: Vec<f64> = if path.closed { (0..k).map(|i| pi.len * i as f64 / k as f64).collect() } else { (0..k).map(|i| pi.len * i as f64 / (k - 1) as f64).collect() };
        let mut anchors: Vec<u32> = Vec::new();
        for &t in &anchors_t {
            // the anchor: a vertex on (or nearest to) the line, close to the anchor's parameter
            let score = |v: u32| -> f64 {
                let mut dt = (tv[v as usize] - t).abs();
                if path.closed {
                    dt = dt.min(pi.len - dt);
                }
                d[v as usize] + 0.25 * dt
            };
            let v = *cand.iter().min_by(|&&a, &&b| score(a).partial_cmp(&score(b)).unwrap().then(a.cmp(&b))).unwrap();
            if anchors.last() != Some(&v) {
                anchors.push(v);
            }
        }
        if !must.is_empty() {
            let pdist = |a: f64, b: f64| if path.closed { let x = (a - b).abs(); x.min(pi.len - x) } else { (a - b).abs() };
            let last = anchors.len() - 1;
            let mut at: Vec<(f64, u32)> = anchors
                .iter()
                .enumerate()
                .filter(|&(i, &v)| (!path.closed && (i == 0 || i == last)) || !must.iter().any(|&m| pdist(tv[m as usize], tv[v as usize]) < 1.5 * h))
                .map(|(_, &v)| (tv[v as usize], v))
                .collect();
            for &m in must {
                if !at.iter().any(|x| x.1 == m) {
                    at.push((tv[m as usize], m));
                }
            }
            if path.closed {
                at.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            } else {
                // the line's ends stay the first and the last anchor (a crossing vertex is an end anchor only when it
                // lies within 1.5 mean edges of that end along the line)
                let end_anchor = |v: u32, te: f64| -> u32 {
                    if !must.contains(&v) || (tv[v as usize] - te).abs() <= 1.5 * h {
                        return v;
                    }
                    let score = |u: u32| d[u as usize] + 0.25 * (tv[u as usize] - te).abs();
                    cand.iter().copied().filter(|u| !must.contains(u)).min_by(|&a, &b| score(a).partial_cmp(&score(b)).unwrap().then(a.cmp(&b))).unwrap_or(v)
                };
                let (first, lastv) = (end_anchor(anchors[0], 0.0), end_anchor(anchors[last], pi.len));
                let mut mid: Vec<(f64, u32)> = at.into_iter().filter(|x| x.1 != first && x.1 != lastv).collect();
                mid.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                at = std::iter::once((0.0, first)).chain(mid).chain(std::iter::once((pi.len, lastv))).collect();
            }
            let mut next_anchors: Vec<u32> = at.into_iter().map(|x| x.1).collect();
            next_anchors.dedup();
            if path.closed {
                if next_anchors.len() > 1 && next_anchors[0] == *next_anchors.last().unwrap() {
                    next_anchors.pop();
                }
                if next_anchors.len() < 3 {
                    // Dropping general anchors within 1.5 h of `must` vertices (e.g. a closed thin dart with two sharp
                    // corners) left too few anchors for a cycle: keep the unfiltered general anchors alongside `must`.
                    let mut relaxed: Vec<(f64, u32)> = anchors.iter().map(|&v| (tv[v as usize], v)).collect();
                    for &m in must {
                        if !relaxed.iter().any(|x| x.1 == m) {
                            relaxed.push((tv[m as usize], m));
                        }
                    }
                    relaxed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    relaxed.dedup_by_key(|x| x.1);
                    if relaxed.len() > 1 && relaxed[0].1 == relaxed.last().unwrap().1 {
                        relaxed.pop();
                    }
                    // If even the unfiltered anchors collapse onto < 3 vertices (e.g. corners at d=0 outscoring every
                    // side vertex in `d + 0.25 * dt`), pull the best unused candidate near the longest arc midpoint.
                    while relaxed.len() < 3 {
                        let k = relaxed.len();
                        let t_mid = if k == 0 {
                            0.0
                        } else if k == 1 {
                            (relaxed[0].0 + 0.5 * pi.len).rem_euclid(pi.len)
                        } else {
                            let mut best_gap = (-1.0f64, 0.0f64);
                            for idx in 0..k {
                                let a = relaxed[idx].0;
                                let b = relaxed[(idx + 1) % k].0;
                                let gap = (b - a).rem_euclid(pi.len);
                                if gap > best_gap.0 {
                                    best_gap = (gap, (a + 0.5 * gap).rem_euclid(pi.len));
                                }
                            }
                            if best_gap.0 <= 1e-12 * pi.len { (relaxed[0].0 + 0.5 * pi.len).rem_euclid(pi.len) } else { best_gap.1 }
                        };
                        let score_mid = |v: u32| d[v as usize] + 0.25 * pdist(tv[v as usize], t_mid);
                        let Some(v) = cand
                            .iter()
                            .copied()
                            .filter(|u| !relaxed.iter().any(|x| x.1 == *u))
                            .min_by(|&a, &b| score_mid(a).total_cmp(&score_mid(b)).then(a.cmp(&b)))
                        else {
                            break;
                        };
                        relaxed.push((tv[v as usize], v));
                        relaxed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    }
                    next_anchors = relaxed.into_iter().map(|x| x.1).collect();
                }
            }
            anchors = next_anchors;
            if std::env::var("FYM_DEBUG_GUIDES").is_ok() {
                eprintln!("graph_path {}: through {:?}, anchors {:?}", path.id, must, anchors);
            }
        }
        if path.closed {
            if anchors.len() > 1 && anchors[0] == *anchors.last().unwrap() {
                anchors.pop();
            }
            if anchors.len() < 3 {
                radius *= 2.0;
                continue;
            }
            let a0 = anchors[0];
            anchors.push(a0);
        }
        let cost = |a: u32, b: u32| dist(pos[a as usize], pos[b as usize]) * (1.0 + w * 0.5 * (d[a as usize] + d[b as usize]) / h);
        let mut full: Vec<u32> = vec![anchors[0]];
        let mut ok = true;
        for leg in anchors.windows(2) {
            // a leg stays in the line's parameter window between its anchors (+- 1.5 mean edges): it cannot run the
            // long way round a closed line
            let (ta, tb) = (tv[leg[0] as usize], tv[leg[1] as usize]);
            let m = 1.5 * h;
            let span = if path.closed { (tb - ta).rem_euclid(pi.len) } else { (tb - ta).abs() };
            let win: Vec<bool> = (0..n)
                .map(|v| {
                    if !inside[v] {
                        return false;
                    }
                    if path.closed {
                        let o = (tv[v] - ta).rem_euclid(pi.len);
                        o <= span + m || o >= pi.len - m
                    } else {
                        let (lo, hi) = (ta.min(tb), ta.max(tb));
                        tv[v] >= lo - m && tv[v] <= hi + m
                    }
                })
                .collect();
            match dijkstra(adj, &win, leg[0], leg[1], &cost) {
                Some(p) => full.extend(p.into_iter().skip(1)),
                None => {
                    if std::env::var("FYM_DEBUG_GUIDES").is_ok() {
                        eprintln!("graph_path {}: leg {}->{} failed (radius {radius:.4}, h {h:.4}, cand {}, anchors {})", path.id, leg[0], leg[1], cand.len(), anchors.len());
                        for &e in &[leg[0], leg[1]] {
                            eprintln!("   end {e} t {:.4} (ta {ta:.4} tb {tb:.4} len {:.4}) d/h {:.2} nbrs {:?}", tv[e as usize], pi.len, d[e as usize] / h, adj[e as usize].iter().map(|&u| (u, (d[u as usize] / h * 100.0).round() / 100.0, blocked.map(|b| b[u as usize]).unwrap_or(false), inside[u as usize], win[u as usize], (tv[u as usize] * 1e4).round() / 1e4)).collect::<Vec<_>>());
                        }
                    }
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            radius *= 2.0;
            continue;
        }
        // cut out repeated vertices (backtracking between legs). Open: the inner loop goes. Closed: the walk splits at a
        // repeated vertex into two loops; the one that runs farther along the line (arc-length span of its vertices'
        // parameters) is kept
        let seq: Vec<u32> = if path.closed {
            let mut walk: Vec<u32> = full[..full.len() - 1].to_vec();
            loop {
                let mut first: HashMap<u32, usize> = HashMap::new();
                let mut rep: Option<(usize, usize)> = None;
                for (j, &v) in walk.iter().enumerate() {
                    if let Some(&i) = first.get(&v) {
                        rep = Some((i, j));
                        break;
                    }
                    first.insert(v, j);
                }
                let Some((i, j)) = rep else { break };
                let inner: Vec<u32> = walk[i..j].to_vec();
                let mut outer: Vec<u32> = walk[j..].to_vec();
                outer.extend_from_slice(&walk[..i]);
                let span = |w: &[u32]| -> f64 {
                    // forward travel along the line, wrapped steps
                    let mut acc = 0.0;
                    for k in 0..w.len() {
                        let (a, b) = (w[k], w[(k + 1) % w.len()]);
                        let mut dt = pi.closest(pos[b as usize]).2 - pi.closest(pos[a as usize]).2;
                        if dt < -0.5 * pi.len {
                            dt += pi.len;
                        } else if dt > 0.5 * pi.len {
                            dt -= pi.len;
                        }
                        acc += dt;
                    }
                    acc.abs()
                };
                if std::env::var("FYM_DEBUG_GUIDES").is_ok() {
                    eprintln!("  split at {i},{j}: inner {:?} span {:.3} outer {:?} span {:.3}", inner, span(&inner), outer, span(&outer));
                }
                walk = if span(&inner) >= span(&outer) { inner } else { outer };
            }
            walk
        } else {
            let mut seq: Vec<u32> = Vec::new();
            let mut at: HashMap<u32, usize> = HashMap::new();
            for &v in &full {
                if let Some(&j) = at.get(&v) {
                    for x in seq.drain(j + 1..) {
                        at.remove(&x);
                    }
                } else {
                    at.insert(v, seq.len());
                    seq.push(v);
                }
            }
            seq
        };
        if (path.closed && seq.len() >= 3) || (!path.closed && seq.len() >= 2) {
            return Some(seq);
        }
        if std::env::var("FYM_DEBUG_GUIDES").is_ok() {
            eprintln!("graph_path {}: short sequence {} (full {}, anchors {:?})", path.id, seq.len(), full.len(), anchors);
        }
        radius *= 2.0;
    }
    None
}

#[derive(PartialEq)]
struct Item(f64, u32);
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Item {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.partial_cmp(&self.0).unwrap_or(std::cmp::Ordering::Equal).then(o.1.cmp(&self.1))
    }
}

fn dijkstra(adj: &[Vec<u32>], inside: &[bool], s: u32, t: u32, cost: &dyn Fn(u32, u32) -> f64) -> Option<Vec<u32>> {
    if s == t {
        return Some(vec![s]);
    }
    let mut best: HashMap<u32, (f64, u32)> = HashMap::new();
    let mut heap = BinaryHeap::new();
    best.insert(s, (0.0, s));
    heap.push(Item(0.0, s));
    while let Some(Item(c, v)) = heap.pop() {
        if v == t {
            let mut p = vec![t];
            let mut x = t;
            while x != s {
                x = best[&x].1;
                p.push(x);
            }
            p.reverse();
            return Some(p);
        }
        if c > best[&v].0 {
            continue;
        }
        for &u in &adj[v as usize] {
            if !inside[u as usize] {
                continue;
            }
            let nc = c + cost(v, u);
            if best.get(&u).map(|b| nc < b.0).unwrap_or(true) {
                best.insert(u, (nc, v));
                heap.push(Item(nc, u));
            }
        }
    }
    None
}

pub fn tri_adjacency(m: &TriMesh) -> Vec<Vec<u32>> {
    let mut adj = vec![Vec::new(); m.n_verts()];
    for (a, b) in m.edges() {
        adj[a as usize].push(b);
        adj[b as usize].push(a);
    }
    adj
}

/// Face-boundary edges of a polygon mesh (no quad diagonals).
pub fn poly_adjacency(pm: &PolyMesh) -> Vec<Vec<u32>> {
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); pm.positions.len()];
    for (a, b) in pm.edge_faces().keys() {
        adj[*a as usize].push(*b);
        adj[*b as usize].push(*a);
    }
    adj
}

pub fn poly_mean_edge(pm: &PolyMesh) -> f64 {
    let ef = pm.edge_faces();
    let n = ef.len().max(1);
    ef.keys().map(|&(a, b)| dist(pm.positions[a as usize], pm.positions[b as usize])).sum::<f64>() / n as f64
}

/// Feature edges on the working copy for the exact lines (edge paths), plus the boundary edges on the plane.
pub fn work_feature_edges(work: &TriMesh, paths: &[GPath], p: &GuideParams) -> (Vec<(u32, u32)>, usize) {
    let adj = tri_adjacency(work);
    let h = work.mean_edge_length().max(f64::MIN_POSITIVE);
    let mut out = Vec::new();
    let mut failed = 0;
    for gp in paths.iter().filter(|g| g.kind.exact()) {
        let pi = PathIndex::new(gp);
        match graph_path(&work.positions, &adj, gp, &pi, h, p.path_weight) {
            Some(seq) => {
                for w in seq.windows(2) {
                    out.push(ekey(w[0], w[1]));
                }
                if gp.closed {
                    out.push(ekey(*seq.last().unwrap(), seq[0]));
                }
            }
            None => failed += 1,
        }
    }
    (out, failed)
}

pub fn boundary_edges_tri(m: &TriMesh) -> Vec<(u32, u32)> {
    let mut c: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &m.triangles {
        for i in 0..3 {
            *c.entry(ekey(t[i], t[(i + 1) % 3])).or_default() += 1;
        }
    }
    let mut v: Vec<(u32, u32)> = c.into_iter().filter(|(_, n)| *n == 1).map(|(e, _)| e).collect();
    v.sort_unstable();
    v
}

/// Crease snaps of the lattice that run parallel (|cos| > 0.8) to an exact guide line within `radius` are dropped (the
/// guide wins over a nearby crease: two parallel lattice lines closer than a quad cannot both be kept; a hoop's flank
/// ridges next to the guide loop on its crest made the lattice step between them). Returns the number dropped.
pub fn suppress_snaps_near_guides(work: &TriMesh, snap: &mut [super::posfield::Snap], protect: &[bool], paths: &[GPath], radius: f64) -> usize {
    use super::posfield::Snap;
    let idx: Vec<PathIndex> = paths.iter().filter(|g| g.kind.exact()).map(PathIndex::new).collect();
    if idx.is_empty() || radius <= 0.0 {
        return 0;
    }
    let mut n = 0;
    for v in 0..work.n_verts() {
        if protect[v] {
            continue;
        }
        let t = match snap[v] {
            Snap::Line(t) => t,
            _ => continue,
        };
        let p = work.positions[v];
        if idx.iter().any(|pi| {
            let (tg, d) = pi.tangent(p);
            d < radius && dot(tg, t).abs() > 0.8
        }) {
            snap[v] = Snap::None;
            n += 1;
        }
    }
    n
}

/// Locks: the exact lines and the mirror plane. A vertex sitting on a line (within `tol`) belongs to it.
pub struct Locks {
    pub paths: Vec<(usize, PathIndex)>,
    pub plane: Option<Plane>,
    pub tol: f64,
    /// Crossing points of the exact lines with the mirror seams (`line_crossings`; rework-2 item 2) and their lock ids.
    pub crossings: Vec<(V3, u32)>,
}

pub const PLANE_ID: u32 = u32::MAX - 1;
/// Lock ids from here up are crossings of two lines (`Locks::id`).
pub const CROSS_BASE: u32 = 1 << 28;

pub(crate) fn lines_of(id: u32) -> [u32; 2] {
    if (CROSS_BASE..PLANE_ID).contains(&id) {
        let c = id - CROSS_BASE;
        [c / 4096, c % 4096]
    } else {
        [id, id]
    }
}

/// Two lock ids lie on a common guide line (an edge between them belongs to that line).
pub fn same_line(a: u32, b: u32) -> bool {
    if a == PLANE_ID || b == PLANE_ID {
        return false;
    }
    let (x, y) = (lines_of(a), lines_of(b));
    x.iter().any(|i| y.contains(i))
}

impl Locks {
    pub fn new(paths: &[GPath], plane: Option<Plane>, tol: f64) -> Self {
        Self::with_crossings(paths, plane, tol, &[], 0.0)
    }
    /// `new` with the lines' crossings with the mirror seams locked as crossings (`crossings_for(paths, given, h)`).
    pub fn with_crossings(paths: &[GPath], plane: Option<Plane>, tol: f64, given: &[(String, V3)], h: f64) -> Self {
        let crossings = if h > 0.0 { crossings_for(paths, given, h).into_iter().map(|(i, j, c)| (c, CROSS_BASE + (i.min(j) as u32) * 4096 + i.max(j) as u32)).collect() } else { Vec::new() };
        Locks { paths: paths.iter().enumerate().filter(|(_, g)| g.kind.exact()).map(|(i, g)| (i, PathIndex::new(g))).collect(), plane, tol, crossings }
    }
    pub fn id(&self, p: V3) -> Option<u32> {
        if let Some(&(_, id)) = self.crossings.iter().find(|(c, _)| dist(*c, p) <= self.tol) {
            return Some(id);
        }
        if let Some(pl) = self.plane {
            // `tol` is 1e-7 x the model's diagonal: 1e-12 x the diagonal plus the coordinate's own rounding
            if pl.d(p).abs() <= 1e-5 * self.tol + 1e-12 * p[pl.axis].abs() {
                return Some(PLANE_ID);
            }
        }
        let mut on: Vec<u32> = Vec::new();
        for (i, pi) in &self.paths {
            if pi.closest(p).1 <= self.tol {
                on.push(*i as u32);
            }
        }
        match on.len() {
            0 => None,
            1 => Some(on[0]),
            // a crossing of two (or more) lines: its own id (never merged with a vertex of one line only)
            _ => Some(CROSS_BASE + on[0] * 4096 + on[1]),
        }
    }
    /// Move every locked vertex (ids from before a move) back onto its line / the plane; a crossing goes back to its
    /// position in `before`.
    pub fn reproject(&self, pm: &mut PolyMesh, ids: &[Option<u32>], before: &[V3]) {
        for (v, id) in ids.iter().enumerate() {
            let Some(id) = *id else { continue };
            if v >= pm.positions.len() {
                continue;
            }
            if id == PLANE_ID {
                pm.positions[v] = self.plane.unwrap().project(pm.positions[v]);
            } else if id >= CROSS_BASE {
                if v < before.len() {
                    pm.positions[v] = before[v];
                }
            } else if let Some((_, pi)) = self.paths.iter().find(|(i, _)| *i as u32 == id) {
                pm.positions[v] = pi.closest(pm.positions[v]).0;
            }
        }
    }
    pub fn ids(&self, pm: &PolyMesh) -> Vec<Option<u32>> {
        pm.positions.iter().map(|&p| self.id(p)).collect()
    }
}

/// One imprint of one line into one mesh.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ImprintStat {
    pub id: String,
    pub found: bool,
    pub verts: usize,
    /// Largest / mean vertex move onto the line, x the mesh's mean edge.
    pub max_move_rel: f64,
    pub mean_move_rel: f64,
    /// Consecutive path vertices that land within 0.2 mean edges of each other after the snap (a staircase path).
    pub degenerate_steps: usize,
    /// Of those, collapsed (no topological defect added).
    pub steps_collapsed: usize,
    /// Free vertices relaxed around the imprint (the same number on every line of one call).
    pub relaxed: usize,
    /// An extra loop not imprinted: the mesh is too coarse for its spacing.
    pub skipped_coarse: bool,
}

/// The crossings of the exact lines with the mirror seams: (seam index, line index, point) into `paths`. From
/// `given` ((line id, point), `GuideParams::crossing_points`: each point goes to the nearest seam within `h`), else from
/// `line_crossings` on `paths` itself.
pub fn crossings_for(paths: &[GPath], given: &[(String, V3)], h: f64) -> Vec<(usize, usize, V3)> {
    let seams: Vec<(usize, PathIndex)> = paths.iter().enumerate().filter(|(_, g)| g.kind.exact() && g.id.starts_with("mirror_seam")).map(|(i, g)| (i, PathIndex::new(g))).collect();
    let mut out = Vec::new();
    if seams.is_empty() {
        return out;
    }
    if !given.is_empty() {
        for (lid, c) in given {
            let Some(j) = paths.iter().position(|g| &g.id == lid && g.kind.exact()) else { continue };
            let best = seams.iter().map(|(i, si)| (*i, si.closest(*c).1)).min_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            if let Some((i, d)) = best {
                if d <= h {
                    out.push((i, j, *c));
                }
            }
        }
        return out;
    }
    for (i, si) in &seams {
        for (j, o) in paths.iter().enumerate().filter(|(_, g)| g.kind.exact() && !g.id.starts_with("mirror_seam")) {
            for c in line_crossings(&paths[*i], si, o, h) {
                out.push((*i, j, c));
            }
        }
    }
    out
}

/// The guide-file loop a prepared line comes from ("elbow_r+p1" -> "elbow_r", "neck~m" -> "neck", "arm#1" -> "arm").
pub fn base_id(id: &str) -> &str {
    let cut = id.find(['+', '~', '#']).unwrap_or(id.len());
    &id[..cut]
}

/// The exact loops released on LOD `k` (budget `budget` triangles, working-copy area `area`), FYMESHER-M4 rework-2 item 1:
/// those released on a finer LOD (`prev`), those whose `keep_at_lod` is below `k` (with their extra loops), then, while
/// the active exact lines would hold more than `lock_share_max` of the LOD's vertices, the lowest-priority loop (extra
/// loops first, then the later line) with its extras. Mirror seams and feature strokes are never released. Returns (released
/// ids, lock share before, after).
pub fn released_at(paths: &[GPath], g: &Guides, k: usize, budget: usize, area: f64, prev: &[String], p: &GuideParams) -> (Vec<String>, f64, f64) {
    let meta = |id: &str| -> (Option<u32>, i32) {
        let b = base_id(id);
        g.loops.iter().find(|l| l.id == b).map(|l| (l.keep_at_lod, l.priority)).unwrap_or((None, i32::MAX))
    };
    let releasable = |gp: &GPath| matches!(gp.kind, PathKind::ExactLoop | PathKind::ExtraExact) && !gp.id.starts_with("mirror_seam");
    let mut rel: Vec<String> = prev.to_vec();
    let release = |base: &str, rel: &mut Vec<String>| {
        for gp in paths.iter().filter(|x| releasable(x) && base_id(&x.id) == base) {
            if !rel.contains(&gp.id) {
                rel.push(gp.id.clone());
            }
        }
    };
    for gp in paths.iter().filter(|x| releasable(x)) {
        if let (Some(kk), _) = meta(&gp.id) {
            if (kk as usize) < k {
                release(base_id(&gp.id), &mut rel);
            }
        }
    }
    let nv = (budget as f64 / 2.0).max(1.0);
    let hk = (area / nv).sqrt().max(1e-300);
    let share = |rel: &[String]| -> f64 { paths.iter().filter(|x| x.kind.exact() && !x.id.starts_with("mirror_seam") && !rel.contains(&x.id)).map(|x| x.length() / hk + if x.closed { 0.0 } else { 1.0 }).sum::<f64>() / nv };
    let before = share(&rel);
    if p.lock_share_max > 0.0 {
        while share(&rel) > p.lock_share_max {
            // the next loop to go: lowest priority; at equal priority an extra loop, then the later line
            let cand = paths.iter().enumerate().filter(|(_, x)| releasable(x) && !rel.contains(&x.id)).min_by_key(|(i, x)| (meta(&x.id).1, if x.kind == PathKind::ExtraExact { 0 } else { 1 }, usize::MAX - i));
            let Some((_, x)) = cand else { break };
            if x.kind == PathKind::ExtraExact {
                rel.push(x.id.clone());
            } else {
                release(base_id(&x.id), &mut rel);
            }
        }
    }
    let after = share(&rel);
    (rel, before, after)
}

/// The plane a line lies in, when it lies in an axis-aligned one (a mirror seam is a plane section): (axis, offset).
pub fn planar_axis(g: &GPath) -> Option<(usize, f64)> {
    let p0 = *g.pts.first()?;
    let ext = g.pts.iter().fold([0.0f64; 3], |mut e, p| {
        for k in 0..3 {
            e[k] = e[k].max(p[k] - p0[k]).max(p0[k] - p[k]);
        }
        e
    });
    let size = ext.iter().cloned().fold(0.0, f64::max);
    (0..3).find(|&k| ext[k] <= 1e-9 * size.max(1e-300)).map(|k| (k, p0[k]))
}

/// Where the line `o` crosses the line `s` (indexed by `si`) (FYMESHER-M4 rework-2): the crossing points lie ON `o`.
/// When `s` lies in an axis-aligned plane (a mirror seam): for every segment of `o` crossing that plane within `h` of `s`,
/// its positive-side end put on the plane (where the mirrored output's line, and the check's symmetrised line, cross
/// it; `o` itself is projected onto the asymmetric working copy on the negative side). Otherwise per run of `o`'s points within `h` of
/// `s`: the point of closest approach refined by alternating projections, ending on `o`; a run longer than 3 x `h` along
/// `o` (the lines run together) or a refined point farther than 0.1 x `h` from `s` gives none.
pub fn line_crossings(s: &GPath, si: &PathIndex, o: &GPath, h: f64) -> Vec<V3> {
    let n = o.pts.len();
    if n < 2 || h <= 0.0 {
        return Vec::new();
    }
    if let Some((ax, off)) = planar_axis(s) {
        let mut out: Vec<V3> = Vec::new();
        let scale = o.pts.iter().map(|p| p[ax].abs()).fold(off.abs(), f64::max).max(1e-300);
        let sd = |i: usize| -> i32 {
            let x = o.pts[i][ax] - off;
            if x.abs() <= 1e-12 * scale { 0 } else if x > 0.0 { 1 } else { -1 }
        };
        // the points off the plane; a crossing is a change of side between two consecutive ones (the plane points
        // between them, if any, are a run along the plane: a crossing only when that run is short)
        let off_pts: Vec<usize> = (0..n).filter(|&i| sd(i) != 0).collect();
        let m = off_pts.len();
        let pairs = if o.closed { m } else { m.saturating_sub(1) };
        for k in 0..pairs {
            let (i, j) = (off_pts[k], off_pts[(k + 1) % m]);
            if sd(i) == sd(j) {
                continue;
            }
            let gap: Vec<usize> = if j > i { (i + 1..j).collect() } else { (i + 1..n).chain(0..j).collect() };
            // the output is mirror-symmetric: its line crosses the plane on the chord between the positive-side point
            // and that point's mirror image, i.e. at the positive-side point put on the plane
            let q = if gap.is_empty() {
                let mut q = if sd(i) > 0 { o.pts[i] } else { o.pts[j] };
                q[ax] = off;
                q
            } else {
                let run: f64 = gap.windows(2).map(|w| dist(o.pts[w[0]], o.pts[w[1]])).sum();
                if run > 3.0 * h {
                    continue;
                }
                let mut q = o.pts[gap[gap.len() / 2]];
                q[ax] = off;
                q
            };
            if si.closest(q).1 <= h && !out.iter().any(|x| dist(*x, q) <= 1e-12 * h) {
                out.push(q);
            }
        }
        return out;
    }
    let d: Vec<f64> = o.pts.iter().map(|&q| si.closest(q).1).collect();
    let start = if o.closed {
        match (0..n).find(|&i| d[i] >= h) {
            Some(i) => i,
            None => return Vec::new(),
        }
    } else {
        0
    };
    let oi = PathIndex::new(o);
    let refine = |b: usize, len: f64| -> Option<V3> {
        if len > 3.0 * h {
            return None;
        }
        let mut q = o.pts[b];
        for _ in 0..24 {
            q = si.closest(q).0;
            q = oi.closest(q).0;
        }
        (si.closest(q).1 <= 0.1 * h).then_some(q)
    };
    let mut out = Vec::new();
    let mut best: Option<usize> = None;
    let mut run_len = 0.0;
    let mut prev: Option<usize> = None;
    for k in 0..n {
        let i = (start + k) % n;
        if d[i] < h {
            if let (Some(_), Some(pv)) = (best, prev) {
                run_len += dist(o.pts[pv], o.pts[i]);
            }
            if best.is_none_or(|b| d[i] < d[b]) {
                best = Some(i);
            }
            prev = Some(i);
        } else if let Some(b) = best.take() {
            out.extend(refine(b, run_len));
            run_len = 0.0;
            prev = None;
        }
    }
    if let Some(b) = best {
        out.extend(refine(b, run_len));
    }
    out
}

/// Turning-angle threshold (degrees) above which a polyline vertex of a feature stroke is treated as a sharp corner
/// and given a fixed mesh vertex during `imprint`. 45 degrees separates genuine corners (square 90, pentagon 72,
/// hexagon 60, triangle 120) from polygonal approximations of smooth curves (12-point circle 30, 48-point circle 7.5),
/// and sits below 60 degrees, where a symmetric corner-cutting edge first violates `line_exists`'s 0.25 midpoint rule
/// (`0.5 * sin(theta / 2) = 0.25` at `theta = 60`). A small tolerance (`CORNER_ANGLE_TOL_DEG`) keeps angles at
/// exactly 45 degrees (such as a regular octagon) consistently classified as not sharp despite float rounding.
const CORNER_ANGLE_DEG: f64 = 45.0;
const CORNER_ANGLE_TOL_DEG: f64 = 1e-6;
const CORNER_MAX_REL: f64 = 1.0;

fn sharp_corners(gp: &GPath) -> Vec<V3> {
    let n = gp.pts.len();
    if n < 3 {
        return Vec::new();
    }
    let cos_max = (CORNER_ANGLE_DEG + CORNER_ANGLE_TOL_DEG).to_radians().cos();
    let range = if gp.closed { 0..n } else { 1..n - 1 };
    let mut out = Vec::new();
    for i in range {
        let prev = gp.pts[(i + n - 1) % n];
        let cur = gp.pts[i];
        let next = gp.pts[(i + 1) % n];
        let u = sub(cur, prev);
        let v = sub(next, cur);
        let (nu, nv) = (norm(u), norm(v));
        if nu <= 1e-12 * (nu + nv) || nv <= 1e-12 * (nu + nv) {
            continue;
        }
        if (dot(u, v) / (nu * nv)).clamp(-1.0, 1.0) < cos_max {
            out.push(cur);
        }
    }
    out
}

/// Imprint the exact lines into `pm`: per line, the closest edge path (cycle for a closed line) is found and its vertices
/// are moved onto the line (open lines: the end vertices onto the line's ends; feature strokes: a sharp corner with
/// turning angle > 45 + 1e-6 degrees gets a fixed vertex when a usable vertex lies within one mean edge, so the path
/// turns there instead of cutting it, falling back without corner placement if the constrained search fails). Lines
/// already imprinted keep their vertices (a vertex locked to another line is not moved again). With a plane, boundary
/// vertices near it are put on it. Then (a) a "staircase" step (two consecutive path vertices that land within 0.2 mean
/// edges of each other) is collapsed when that adds no topological defect, and (b) with `surf` (the working copy), the
/// free vertices within two rings of a moved vertex are relaxed tangentially (4 Laplacian steps of 0.5, projected back
/// on the surface; vertices on a line, on a boundary or on a crease edge > 40 degrees stay), kept only when it adds no
/// face facing against the surface.
pub fn imprint(pm: &mut PolyMesh, paths: &[GPath], plane: Option<Plane>, surf: Option<(&Bvh, &TriMesh)>, p: &GuideParams) -> Vec<ImprintStat> {
    let mut out = Vec::new();
    if let Some(pl) = plane {
        project_plane_boundary(pm, &pl);
    }
    let adj = poly_adjacency(pm);
    let h = poly_mean_edge(pm).max(f64::MIN_POSITIVE);
    // FYM-FIX256: a half mesh (a mirror plane) is welded to its mirror image along its boundary only: an interior vertex
    // put on the plane becomes a pinch
    let bnd: HashSet<u32> = if plane.is_some() { pm.edge_faces().iter().filter(|(_, f)| f.len() == 1).flat_map(|(e, _)| [e.0, e.1]).collect() } else { HashSet::new() };
    let on_mirror = |q: V3| plane.map(|pl| pl.d(q).abs() <= 1e-12 * (h + q[pl.axis].abs())).unwrap_or(false);
    // the move of vertex `v` from `old` to `target`, its distance to the plane kept when it would put it inside the mesh on it
    let keep_off = |v: u32, old: V3, mut target: V3| -> V3 {
        if let Some(pl) = plane {
            if !bnd.contains(&v) && pl.d(old) > 0.0 && (pl.d(target) <= 0.0 || on_mirror(target)) {
                target[pl.axis] = old[pl.axis];
            }
        }
        target
    };
    let mut moved: HashSet<u32> = HashSet::new();
    let mut moved_far: HashSet<u32> = HashSet::new();
    let mut steps_to_merge: Vec<(usize, u32, u32)> = Vec::new();
    let mut on_line: HashMap<u32, usize> = HashMap::new();
    let mut done_idx: Vec<PathIndex> = Vec::new();
    // the rim guard: sharp vertices are not taken by a path (a coarse mesh's nearest row to a hoop can be the rim)
    // (coarse meshes only: h > 1.5 x the LOD0 quad edge; the extraction's own imprint is not guarded)
    let rim = if p.lod0_edge_abs > 0.0 && h > 1.5 * p.lod0_edge_abs { super::lod::sharp_ids(pm, p.rim_guard_deg) } else { vec![None; pm.positions.len()] };
    // order: the mirror seams, then exact loops and feature strokes, then extra loops; an extra loop is skipped on a mesh
    // whose mean edge exceeds 1.5 x its spacing (it would share vertices with its parent loop)
    let rank = |g: &GPath| if g.id.starts_with("mirror_seam") { 0 } else if g.kind == PathKind::ExtraExact { 2 } else { 1 };
    let skip_coarse = |g: &GPath| g.kind == PathKind::ExtraExact && p.extra_loop_spacing_abs > 0.0 && h > 1.5 * p.extra_loop_spacing_abs;
    // crossing vertices (rework-2 item 2): an exact line crossing a mirror seam gets a mesh vertex at the crossing point
    // before the seam is imprinted (the nearest one within crossing_max_rel mean edges is moved there); both paths go
    // through it
    let mut must: HashMap<String, Vec<u32>> = HashMap::new();
    // crossing vertices stay where they were put (on the crossing line, at the seam's plane) through both imprints
    let mut fixed: HashSet<u32> = HashSet::new();
    if p.crossing_insert {
        let mut taken: HashSet<u32> = HashSet::new();
        let cross: Vec<(usize, usize, V3)> = crossings_for(paths, &p.crossing_points, h).into_iter().filter(|&(_, j, _)| !skip_coarse(&paths[j])).collect();
        for (i, j, c) in cross {
            let (sg, o) = (&paths[i], &paths[j]);
            if std::env::var("FYM_DEBUG_GUIDES").is_ok() {
                eprintln!("crossing {} x {}: {:?}", sg.id, o.id, c);
            }
            let (to, ts) = (PathIndex::new(o).tangent(c).0, PathIndex::new(sg).tangent(c).0);
            // the crossing vertex: the nearest one whose edges (seen from the crossing point) run both ways along both
            // lines (a vertex with no edge on one side of the seam cannot carry the other line across it); else the
            // nearest
            let fits = |v: u32| -> bool {
                let dirs: Vec<V3> = adj[v as usize].iter().map(|&u| normalize(sub(pm.positions[u as usize], c))).collect();
                [to, ts].iter().all(|t| dirs.iter().any(|e| dot(*e, *t) > 0.5) && dirs.iter().any(|e| dot(*e, *t) < -0.5))
            };
            let free = |v: &u32| !adj[*v as usize].is_empty() && !taken.contains(v);
            let by_dist = |&a: &u32, &b: &u32| dist(pm.positions[a as usize], c).partial_cmp(&dist(pm.positions[b as usize], c)).unwrap();
            let near: Vec<u32> = (0..pm.positions.len() as u32).filter(|v| free(v) && dist(pm.positions[*v as usize], c) <= p.crossing_max_rel * h).collect();
            let best = near.iter().copied().filter(|&v| fits(v)).min_by(by_dist).or_else(|| (0..pm.positions.len() as u32).filter(free).min_by(by_dist));
            let Some(v) = best else { continue };
            let dv = dist(pm.positions[v as usize], c);
            if std::env::var("FYM_DEBUG_GUIDES").is_ok() {
                eprintln!("  crossing vertex {v} at {:.2} mean edges", dv / h);
            }
            if dv > p.crossing_max_rel * h {
                continue;
            }
            pm.positions[v as usize] = c;
            taken.insert(v);
            fixed.insert(v);
            moved.insert(v);
            if dv > 0.05 * h {
                moved_far.insert(v);
            }
            must.entry(sg.id.clone()).or_default().push(v);
            must.entry(o.id.clone()).or_default().push(v);
        }
    }
    let mut order: Vec<&GPath> = paths.iter().filter(|g| g.kind.exact()).collect();
    order.sort_by_key(|g| rank(g));
    for gp in order {
        if skip_coarse(gp) {
            out.push(ImprintStat { id: gp.id.clone(), skipped_coarse: true, ..Default::default() });
            continue;
        }
        let pi = PathIndex::new(gp);
        let mut st = ImprintStat { id: gp.id.clone(), ..Default::default() };
        let blocked: Vec<bool> = (0..pm.positions.len() as u32).map(|v| on_line.contains_key(&v) || rim[v as usize].is_some()).collect();
        let mut mv: Vec<u32> = must.get(&gp.id).cloned().unwrap_or_default();
        let mv_orig_len = mv.len();
        // Place a fixed mesh vertex at every sharp corner of a feature stroke so the imprinted path turns at the corner
        // instead of cutting across it (mirror seams are left to crossing_insert).
        let mut corner_backup: Vec<(u32, V3, bool, bool)> = Vec::new();
        let mut corner_fixed_added: Vec<u32> = Vec::new();
        if p.imprint && gp.kind == PathKind::Feature && !gp.id.starts_with("mirror_seam") {
            for c in sharp_corners(gp) {
                if mv.iter().any(|&v| dist(pm.positions[v as usize], c) <= 1e-6 * h) {
                    continue;
                }
                if let Some(v) = fixed.iter().copied().filter(|&v| dist(pm.positions[v as usize], c) <= 1e-6 * h).min() {
                    mv.push(v);
                    continue;
                }
                if let Some(v) = on_line.keys().copied().filter(|&v| dist(pm.positions[v as usize], c) <= 1e-6 * h).min() {
                    if fixed.insert(v) {
                        corner_fixed_added.push(v);
                    }
                    mv.push(v);
                    continue;
                }
                let on_plane_ok = |p0: V3| plane.map(|pl| pl.d(p0) != 0.0 || pl.d(c).abs() <= 1e-12 * (h + c[pl.axis].abs())).unwrap_or(true);
                let cand = (0..pm.positions.len() as u32)
                    .filter(|&v| {
                        let p0 = pm.positions[v as usize];
                        let dv = dist(p0, c);
                        !adj[v as usize].is_empty()
                            && !fixed.contains(&v)
                            && !on_line.contains_key(&v)
                            && dv <= CORNER_MAX_REL * h
                            && on_plane_ok(p0)
                            && (!on_mirror(c) || bnd.contains(&v))
                            && !(rim[v as usize].is_some() && dv > 0.6 * h)
                    })
                    .min_by(|&a, &b| dist(pm.positions[a as usize], c).total_cmp(&dist(pm.positions[b as usize], c)).then(a.cmp(&b)));
                let Some(v) = cand else { continue };
                let old = pm.positions[v as usize];
                let target = match plane {
                    Some(pl) if pl.d(old) == 0.0 => pl.project(c),
                    _ => c,
                };
                let dv = dist(old, target);
                corner_backup.push((v, old, moved.contains(&v), moved_far.contains(&v)));
                pm.positions[v as usize] = target;
                fixed.insert(v);
                corner_fixed_added.push(v);
                moved.insert(v);
                if dv > 0.05 * h {
                    moved_far.insert(v);
                }
                mv.push(v);
            }
        }
        let seq = graph_path_through(&pm.positions, &adj, gp, &pi, h, p.path_weight, Some(&blocked), &mv).or_else(|| {
            if corner_backup.is_empty() && corner_fixed_added.is_empty() && mv.len() == mv_orig_len {
                return None;
            }
            if std::env::var("FYM_DEBUG_GUIDES").is_ok() {
                eprintln!("imprint {}: corner-constrained path failed; retrying without corner placement", gp.id);
            }
            for (v, old, was_moved, was_far) in corner_backup.drain(..) {
                pm.positions[v as usize] = old;
                if !was_moved {
                    moved.remove(&v);
                }
                if !was_far {
                    moved_far.remove(&v);
                }
            }
            for v in corner_fixed_added.drain(..) {
                fixed.remove(&v);
            }
            mv.truncate(mv_orig_len);
            graph_path_through(&pm.positions, &adj, gp, &pi, h, p.path_weight, Some(&blocked), &mv)
        });
        if let Some(mut seq) = seq {
            if !gp.closed && plane.is_some() {
                let border: Vec<u32> = { let mut b: Vec<u32> = bnd.iter().copied().filter(|&v| on_mirror(pm.positions[v as usize])).collect(); b.sort_unstable(); b };
                // a line end on the plane terminates on a boundary vertex of the plane; both ends, the far one first
                for end in [*gp.pts.last().unwrap(), gp.pts[0]] {
                    if on_mirror(end) {
                        end_on_border(&mut seq, &pm.positions, &adj, &border, end, &pi, h, p.path_weight);
                    }
                    seq.reverse();
                }
            }
            st.found = true;
            st.verts = seq.len();
            let mut sum = 0.0;
            let last = seq.len() - 1;
            for (k, &v) in seq.iter().enumerate() {
                if fixed.contains(&v) {
                    on_line.entry(v).or_insert(done_idx.len());
                    continue;
                }
                if let Some(&pj) = on_line.get(&v) {
                    // already on an earlier line: put it on the crossing (alternating projections)
                    let pi_prev = &done_idx[pj];
                    let mut q = pm.positions[v as usize];
                    for _ in 0..8 {
                        q = pi.closest(q).0;
                        q = pi_prev.closest(q).0;
                    }
                    pm.positions[v as usize] = keep_off(v, pm.positions[v as usize], q);
                    continue;
                }
                let pv = pm.positions[v as usize];
                let target = if !gp.closed && k == 0 {
                    gp.pts[0]
                } else if !gp.closed && k == last {
                    *gp.pts.last().unwrap()
                } else {
                    pi.closest(pv).0
                };
                // a plane vertex stays on the plane
                let target = match plane {
                    Some(pl) if pl.d(pv) == 0.0 => pl.project(target),
                    _ => keep_off(v, pv, target),
                };
                let m = dist(pv, target) / h;
                st.max_move_rel = st.max_move_rel.max(m);
                sum += m;
                if m > 0.05 {
                    moved_far.insert(v);
                }
                pm.positions[v as usize] = target;
                moved.insert(v);
                on_line.insert(v, done_idx.len());
            }
            st.mean_move_rel = sum / seq.len() as f64;
            let nseq = seq.len();
            let steps = if gp.closed { nseq } else { nseq - 1 };
            for k in 0..steps {
                let (a, b) = (seq[k], seq[(k + 1) % nseq]);
                if dist(pm.positions[a as usize], pm.positions[b as usize]) < 0.2 * h {
                    st.degenerate_steps += 1;
                    steps_to_merge.push((out.len(), a, b));
                }
            }
        } else {
            for (v, old, was_moved, was_far) in corner_backup {
                pm.positions[v as usize] = old;
                if !was_moved {
                    moved.remove(&v);
                }
                if !was_far {
                    moved_far.remove(&v);
                }
            }
            for v in corner_fixed_added {
                fixed.remove(&v);
            }
        }
        out.push(st);
        done_idx.push(pi);
    }
    // (a) collapse staircase steps (b into a; a keeps its place on the line)
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let find = |alias: &HashMap<u32, u32>, mut v: u32| {
        while let Some(&w) = alias.get(&v) {
            v = w;
        }
        v
    };
    for (li, a, b) in steps_to_merge {
        let (a, b) = (find(&alias, a), find(&alias, b));
        if a == b || (fixed.contains(&a) && fixed.contains(&b)) {
            continue;
        }
        // a crossing vertex is the one that stays
        let (a, b) = if fixed.contains(&b) && !fixed.contains(&a) { (b, a) } else { (a, b) };
        let d0 = super::poly::defects(pm);
        let next = merge_pair(pm, a, b);
        if super::poly::defects(&next) <= d0 {
            *pm = next;
            alias.insert(b, a);
            out[li].steps_collapsed += 1;
        }
    }
    // (b) relax around the moved vertices
    if let Some((bvh, sm)) = surf {
        if !moved_far.is_empty() {
            let r = relax_zone(pm, &moved, &moved_far, bvh, sm, p.relax_rings, p.relax_steps);
            for st in out.iter_mut() {
                st.relaxed = r;
            }
        }
    }
    out
}

/// FYM-FIX256: make the FIRST vertex of the open path `seq` one of `border` (the half mesh's boundary vertices on the
/// mirror plane), for a line end `end` lying on that plane: cut a short overshoot, else walk on to the border vertex
/// nearest to the end (`seq` is then reversed for the other end by the caller).
#[allow(clippy::too_many_arguments)]
fn end_on_border(seq: &mut Vec<u32>, pos: &[V3], adj: &[Vec<u32>], border: &[u32], end: V3, pi: &PathIndex, h: f64, w: f64) {
    // `seq` runs from the other end towards this one: this end is its last vertex
    let is_border = |v: u32| border.binary_search(&v).is_ok();
    let n = seq.len();
    if n == 0 || is_border(seq[n - 1]) {
        return;
    }
    if let Some(j) = (n.saturating_sub(3)..n - 1).rev().find(|&j| j > 0 && is_border(seq[j])) {
        seq.truncate(j + 1);
        return;
    }
    let from = seq[n - 1];
    let used: HashSet<u32> = seq.iter().copied().collect();
    let Some(to) = border.iter().copied().filter(|v| !used.contains(v)).min_by(|&a, &b| dist(pos[a as usize], end).total_cmp(&dist(pos[b as usize], end)).then(a.cmp(&b))) else { return };
    let inside: Vec<bool> = (0..pos.len() as u32).map(|v| v == from || !used.contains(&v)).collect();
    let cost = |a: u32, b: u32| dist(pos[a as usize], pos[b as usize]) * (1.0 + w * 0.5 * (pi.closest(pos[a as usize]).1 + pi.closest(pos[b as usize]).1) / h);
    let Some(leg) = dijkstra(adj, &inside, from, to, &cost) else { return };
    for v in leg.into_iter().skip(1) {
        seq.push(v);
        if is_border(v) {
            break;
        }
    }
}

/// Merge vertex b into a in every face (repeated corners dropped, faces under 3 corners dropped); b is left unreferenced.
fn merge_pair(pm: &PolyMesh, a: u32, b: u32) -> PolyMesh {
    let mut faces = Vec::with_capacity(pm.faces.len());
    for f in &pm.faces {
        let mut g: Vec<u32> = f.iter().map(|&v| if v == b { a } else { v }).collect();
        g.dedup();
        if g.len() > 1 && g[0] == *g.last().unwrap() {
            g.pop();
        }
        if g.len() >= 3 {
            faces.push(g);
        }
    }
    PolyMesh { positions: pm.positions.clone(), faces }
}

/// Faces of `pm` whose normal points against the surface's at the closest point.
fn folds_against(pm: &PolyMesh, bvh: &Bvh, sm: &TriMesh) -> usize {
    (0..pm.faces.len())
        .filter(|&f| {
            let n = pm.face_normal_raw(f);
            bvh.closest(pm.face_centroid(f)).map(|h| dot(n, sm.face_normal(h.prim as usize)) < 0.0).unwrap_or(false)
        })
        .count()
}

/// Tangential relaxation of the free vertices within two rings of `seeds` (see `imprint`). Returns the vertices moved
/// (0 when the result was refused).
fn relax_zone(pm: &mut PolyMesh, fixed: &HashSet<u32>, seeds: &HashSet<u32>, bvh: &Bvh, sm: &TriMesh, rings: usize, steps: usize) -> usize {
    let adj = poly_adjacency(pm);
    let ef = pm.edge_faces();
    let n = pm.positions.len();
    let mut keep = vec![false; n];
    for v in fixed {
        keep[*v as usize] = true;
    }
    let nrm: Vec<V3> = (0..pm.faces.len()).map(|f| normalize(pm.face_normal_raw(f))).collect();
    let c40 = 40f64.to_radians().cos();
    for (&(a, b), fs) in &ef {
        if fs.len() != 2 || dot(nrm[fs[0].0 as usize], nrm[fs[1].0 as usize]) < c40 {
            keep[a as usize] = true;
            keep[b as usize] = true;
        }
    }
    let mut zone: HashSet<u32> = seeds.clone();
    for _ in 0..rings {
        let cur: Vec<u32> = zone.iter().copied().collect();
        for v in cur {
            for &u in &adj[v as usize] {
                zone.insert(u);
            }
        }
    }
    let mut zv: Vec<u32> = zone.into_iter().filter(|&v| !keep[v as usize] && !adj[v as usize].is_empty()).collect();
    zv.sort_unstable();
    if zv.is_empty() {
        return 0;
    }
    // per vertex: a move is kept only when every incident face keeps its orientation (normal turns < 60 degrees)
    let vf = pm.vertex_faces();
    let mut moved = 0usize;
    for _ in 0..steps {
        let pos = pm.positions.clone();
        for &v in &zv {
            let nb = &adj[v as usize];
            let mut c = [0.0; 3];
            for &u in nb {
                c = add(c, pos[u as usize]);
            }
            let c = scale(c, 1.0 / nb.len() as f64);
            let q = lerp(pm.positions[v as usize], c, 0.5);
            let q = bvh.closest(q).map(|h| h.point).unwrap_or(q);
            let old = pm.positions[v as usize];
            let n0: Vec<V3> = vf[v as usize].iter().map(|&f| normalize(pm.face_normal_raw(f as usize))).collect();
            pm.positions[v as usize] = q;
            let ok = vf[v as usize].iter().zip(&n0).all(|(&f, &n)| dot(normalize(pm.face_normal_raw(f as usize)), n) > 0.5);
            if ok {
                moved += 1;
            } else {
                pm.positions[v as usize] = old;
            }
        }
    }
    let _ = (folds_against(pm, bvh, sm), moved);
    zv.len()
}

/// Boundary vertices of `pm` within half a mean edge of the plane are put exactly on it. Returns (projected, left off).
pub fn project_plane_boundary(pm: &mut PolyMesh, pl: &Plane) -> (usize, usize) {
    let h = poly_mean_edge(pm);
    let ef = pm.edge_faces();
    let mut bnd: Vec<u32> = ef.iter().filter(|(_, f)| f.len() == 1).flat_map(|(e, _)| [e.0, e.1]).collect();
    bnd.sort_unstable();
    bnd.dedup();
    let (mut a, mut b) = (0, 0);
    for v in bnd {
        let p = pm.positions[v as usize];
        if pl.d(p).abs() <= 0.5 * h {
            pm.positions[v as usize] = pl.project(p);
            a += 1;
        } else {
            b += 1;
        }
    }
    (a, b)
}

/// How far off the surface, in mean edges, a vertex of the half may sit before `keep_half_on_surface` moves it.
const HALF_OFF_REL: f64 = 0.1;

/// Put every vertex of the half `pm` farther than `HALF_OFF_REL` mean edges from `high` back onto it: a boundary vertex
/// on the plane within the plane (alternating nearest-point and plane projections), any other one to its nearest
/// point, or part of the way there. A move is kept only when it gets closer and, off the seam, stays on the positive
/// side and turns no more faces against `high`; the passes retry a refused one after its neighbours moved. Returns moves.
pub(crate) fn keep_half_on_surface(pm: &mut PolyMesh, pl: &Plane, high_bvh: &Bvh, high: &TriMesh) -> usize {
    let off = |q: V3| high_bvh.closest(q).map(|h| h.dist2.sqrt()).unwrap_or(0.0);
    let tol = HALF_OFF_REL * poly_mean_edge(pm);
    let mut bnd = vec![false; pm.positions.len()];
    for (e, f) in pm.edge_faces() {
        if f.len() == 1 {
            bnd[e.0 as usize] = true;
            bnd[e.1 as usize] = true;
        }
    }
    let mut ring: Vec<Vec<u32>> = vec![Vec::new(); pm.positions.len()];
    for (f, vs) in pm.faces.iter().enumerate() {
        for &v in vs {
            ring[v as usize].push(f as u32);
        }
    }
    let mut moved = 0;
    for _ in 0..4 {
        let moved_before = moved;
        for v in 0..pm.positions.len() {
            let p = pm.positions[v];
            let d = off(p);
            if ring[v].is_empty() || d <= tol {
                continue;
            }
            if bnd[v] && pl.d(p) == 0.0 {
                let mut q = p;
                for _ in 0..8 {
                    q = high_bvh.closest(q).map(|h| pl.project(h.point)).unwrap_or(q);
                }
                if off(q) < d {
                    pm.positions[v] = q;
                    moved += 1;
                }
                continue;
            }
            let Some(h) = high_bvh.closest(p) else { continue };
            let mut faces = PolyMesh { positions: pm.positions.clone(), faces: ring[v].iter().map(|&f| pm.faces[f as usize].clone()).collect() };
            let before = super::flipped_against(&faces, high_bvh, high);
            for t in [1.0, 0.75, 0.5, 0.25] {
                let q = lerp(p, h.point, t);
                faces.positions[v] = q;
                if off(q) < d && pl.d(q) > 0.0 && super::flipped_against(&faces, high_bvh, high) <= before {
                    pm.positions[v] = q;
                    moved += 1;
                    break;
                }
            }
        }
        if moved == moved_before {
            break;
        }
    }
    moved
}

/// Put the boundary vertices of `pm` within one mean edge of the plane onto it (for closed inputs whose half-mesh
/// boundary is the plane cut). One farther off is no vertex of the cut: snapping it would fold the surface to the plane.
fn project_all_plane_boundary(pm: &mut PolyMesh, pl: &Plane) -> usize {
    let h = poly_mean_edge(pm);
    let ef = pm.edge_faces();
    let mut bnd: Vec<u32> = ef.iter().filter(|(_, f)| f.len() == 1).flat_map(|(e, _)| [e.0, e.1]).collect();
    bnd.sort_unstable();
    bnd.dedup();
    let mut moved = 0;
    for v in bnd {
        let p = pm.positions[v as usize];
        if pl.d(p) != 0.0 && pl.d(p).abs() <= h {
            pm.positions[v as usize] = pl.project(p);
            moved += 1;
        }
    }
    moved
}

/// Cut a triangle mesh at the plane and keep the positive side (d >= 0). Vertices within `eps` of the plane are put on
/// it; crossing edges get one shared vertex on the plane; the kept polygon of a split triangle is fanned.
pub fn cut_half(m: &TriMesh, pl: &Plane, eps: f64) -> TriMesh {
    let mut pos = m.positions.clone();
    for p in pos.iter_mut() {
        if pl.d(*p).abs() <= eps {
            *p = pl.project(*p);
        }
    }
    let d: Vec<f64> = pos.iter().map(|&p| pl.d(p)).collect();
    let mut cut: HashMap<(u32, u32), u32> = HashMap::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for t in &m.triangles {
        let ds = [d[t[0] as usize], d[t[1] as usize], d[t[2] as usize]];
        if ds.iter().all(|&x| x >= 0.0) {
            if ds.iter().any(|&x| x > 0.0) {
                tris.push(*t);
            }
            continue;
        }
        if ds.iter().all(|&x| x <= 0.0) {
            continue;
        }
        let mut poly: Vec<u32> = Vec::new();
        for i in 0..3 {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            let (da, db) = (d[a as usize], d[b as usize]);
            if da >= 0.0 {
                poly.push(a);
            }
            if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
                let k = ekey(a, b);
                let v = *cut.entry(k).or_insert_with(|| {
                    let (pa, pb) = (pos[k.0 as usize], pos[k.1 as usize]);
                    let (dka, dkb) = (pl.d(pa), pl.d(pb));
                    let x = pl.project(lerp(pa, pb, dka / (dka - dkb)));
                    pos.push(x);
                    (pos.len() - 1) as u32
                });
                poly.push(v);
            }
        }
        for i in 1..poly.len().saturating_sub(1) {
            let tri = [poly[0], poly[i], poly[i + 1]];
            if tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2] {
                tris.push(tri);
            }
        }
    }
    let mut out = TriMesh::new(pos, tris);
    out.remove_unreferenced();
    out
}

/// Mirror a half mesh at the plane: vertices exactly on the plane are shared, the others duplicated; mirrored faces are
/// reversed. Faces lying wholly on the plane are skipped (mirroring them would emit exact reversed duplicates, creating
/// zero-thickness flaps and non-manifold edges); if any are skipped, unused vertices are compacted away.
pub fn mirror_weld(pm: &PolyMesh, pl: &Plane) -> PolyMesh {
    let n = pm.positions.len();
    let mut pos = pm.positions.clone();
    let mut map = vec![0u32; n];
    let mut on_plane = vec![false; n];
    for v in 0..n {
        let p = pm.positions[v];
        if pl.d(p) == 0.0 {
            map[v] = v as u32;
            on_plane[v] = true;
        } else {
            map[v] = pos.len() as u32;
            pos.push(pl.mirror(p));
        }
    }
    let mut faces = Vec::with_capacity(pm.faces.len() * 2);
    let mut skipped = 0usize;
    for f in &pm.faces {
        if f.iter().all(|&v| on_plane[v as usize]) {
            skipped += 1;
            continue;
        }
        faces.push(f.clone());
    }
    let kept = faces.len();
    for i in 0..kept {
        let mut g: Vec<u32> = faces[i].iter().map(|&v| map[v as usize]).collect();
        g.reverse();
        faces.push(g);
    }
    let mut out = PolyMesh { positions: pos, faces };
    if skipped > 0 {
        out.compact();
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// Checks (the M4 gate): independent of the imprint (they search the output for what the guides asked for).

#[derive(Clone, Debug, Default, Serialize)]
pub struct LineCheck {
    pub id: String,
    pub kind: String,
    pub exists: bool,
    /// Vertices of the found cycle / path.
    pub verts: usize,
    /// Near vertices (within tol of the line).
    pub near: usize,
    /// Released on this LOD (`keep_at_lod` / lock share, rework-2 item 1): measured, not required.
    pub released: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct AlignCheck {
    pub id: String,
    pub samples: usize,
    pub mean_deg: f64,
    pub p95_deg: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct PoleCheck {
    pub position: V3,
    pub valence: u32,
    /// Nearest interior vertex with valence != 4 (within 3 mean edges): its valence and distance (x mean edge).
    pub nearest_irregular_valence: Option<u32>,
    pub nearest_irregular_dist_rel: Option<f64>,
    pub matched: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct MirrorCheck {
    pub axis: usize,
    pub offset: f64,
    /// Largest distance from a vertex's mirror image to its nearest vertex (mesh units).
    pub max_vertex_dist: f64,
    /// Faces whose mirrored (reversed) face exists, through the nearest-vertex map.
    pub faces_matched: usize,
    pub faces: usize,
    pub identical: bool,
    pub tol: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SeamPath {
    pub id: String,
    pub found: bool,
    pub edges: Vec<(u32, u32)>,
    /// Mean vertex distance to the seam stroke, x the mean edge.
    pub mean_dist_rel: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct GuideCheck {
    pub tol: f64,
    pub mean_edge: f64,
    /// `loops[keep = exact]` as written in the file (one entry per loop id; a loop split by the mirror plane is checked
    /// whole on the mirrored output).
    pub exact_loops: Vec<LineCheck>,
    pub exact_loops_all_exist: bool,
    pub extra_loops: Vec<LineCheck>,
    pub feature_strokes: Vec<LineCheck>,
    pub flow: Vec<AlignCheck>,
    /// Mean over all flow-stroke samples (the gate's "mean stroke-alignment error").
    pub flow_mean_deg: Option<f64>,
    pub flow_p95_deg: Option<f64>,
    pub soft_loops: Vec<AlignCheck>,
    pub poles: Vec<PoleCheck>,
    pub seams: Vec<SeamPath>,
    pub mirror: Option<MirrorCheck>,
}

/// Does `pm` contain an edge cycle (closed line) / path (open line) running along the line within `tol`? Near vertices
/// (distance <= tol) carry their arc-length parameter t; an edge between two near vertices runs along the line when its
/// parameter step is under half the line's length and its midpoint stays within max(tol, 0.25 x edge length) of it (a
/// chord of a round line: 0.25 allows ~105 degrees of arc per edge). Steps may go backwards (V-FYMESHER-M4 MUST-2: a
/// line projected over a concave fold reverses its parameter by a few mm; the old strict forward rule missed complete
/// loops). A closed line exists when the graph of such edges holds a cycle of winding number 1 (a walk from a vertex back
/// to itself whose parameter steps, wrapped at the line's end, sum to one turn: a path from (v, 0) to (v, 1) in the
/// graph lifted over the turns); an open line when a vertex near its start reaches one near its end. Returns (exists,
/// vertices of the found walk, near vertices).
pub fn line_exists(pm: &PolyMesh, adj: &[Vec<u32>], line: &GPath, tol: f64) -> (bool, usize, usize) {
    let pi = PathIndex::new(line);
    let n = pm.positions.len();
    let mut t = vec![0.0; n];
    let mut near = vec![false; n];
    for v in 0..n {
        let (_, d, tv) = pi.closest(pm.positions[v]);
        if d <= tol {
            near[v] = true;
            t[v] = tv;
        }
    }
    let nn = near.iter().filter(|&&x| x).count();
    let l = pi.len;
    // (parameter step, turn change) of an edge along the line
    let step = |a: usize, b: usize| -> Option<(f64, i32)> {
        let mut dt = t[b] - t[a];
        let mut k = 0;
        if line.closed {
            if dt < -0.5 * l {
                dt += l;
                k = 1;
            } else if dt > 0.5 * l {
                dt -= l;
                k = -1;
            }
        }
        if dt.abs() >= 0.5 * l {
            return None;
        }
        let (pa, pb) = (pm.positions[a], pm.positions[b]);
        if pi.closest(mid(pa, pb)).1 > tol.max(0.25 * dist(pa, pb)) {
            return None;
        }
        Some((dt, k))
    };
    let end_ok = |v: usize| dist(pm.positions[v], *line.pts.last().unwrap()) <= tol;
    let start_ok = |v: usize| dist(pm.positions[v], line.pts[0]) <= tol;
    // BFS over (vertex, turn) states; turns kept within [-2, 2]
    let mut done = vec![false; n];
    let mut order: Vec<usize> = (0..n).filter(|&v| near[v] && (line.closed || start_ok(v))).collect();
    order.sort_by(|&a, &b| t[a].partial_cmp(&t[b]).unwrap());
    for s in order {
        if done[s] {
            continue;
        }
        let mut par: HashMap<(usize, i32), (usize, i32)> = HashMap::new();
        let mut q = std::collections::VecDeque::new();
        q.push_back((s, 0i32));
        par.insert((s, 0), (s, 0));
        let walk_len = |par: &HashMap<(usize, i32), (usize, i32)>, mut x: (usize, i32)| -> usize {
            let mut len = 1;
            while x != (s, 0) {
                x = par[&x];
                len += 1;
            }
            len
        };
        while let Some((v, k)) = q.pop_front() {
            done[v] = true;
            if !line.closed && end_ok(v) && v != s {
                return (true, walk_len(&par, (v, k)), nn);
            }
            for &u in &adj[v] {
                let u = u as usize;
                if !near[u] {
                    continue;
                }
                let Some((_, dk)) = step(v, u) else { continue };
                let st = (u, k + dk);
                if st.1.abs() > 2 || par.contains_key(&st) {
                    continue;
                }
                par.insert(st, (v, k));
                if line.closed && st == (s, 1) {
                    return (true, walk_len(&par, st) - 1, nn);
                }
                q.push_back(st);
            }
        }
    }
    if std::env::var("FYM_DEBUG_CHECK").is_ok() {
        let mut vs: Vec<usize> = (0..n).filter(|&v| near[v]).collect();
        vs.sort_by(|&a, &b| t[a].partial_cmp(&t[b]).unwrap());
        eprintln!("line_exists {} FAILED: L {:.4} tol {:.2e}", line.id, l, tol);
        for &v in &vs {
            let nb: Vec<String> = adj[v].iter().map(|&u| u as usize).filter(|&u| near[u]).map(|u| format!("{}{}", u, if step(v, u).is_some() { "+" } else { "" })).collect();
            eprintln!("  v{v} t {:.4} d {:.2e} nbrs {:?}", t[v], pi.closest(pm.positions[v]).1, nb);
        }
    }
    (false, 0, nn)
}

/// The angle between `tg`, projected into face `f`'s plane, and that face's nearest edge direction or its perpendicular,
/// in [0, 45] degrees.
fn face_alignment_error(pm: &PolyMesh, f: usize, tg: V3) -> f64 {
    let p: Vec<V3> = pm.faces[f].iter().map(|&v| pm.positions[v as usize]).collect();
    let nrm = normalize(pm.face_normal_raw(f));
    let tp = normalize(sub(tg, scale(nrm, dot(tg, nrm))));
    let dirs: Vec<V3> = if p.len() == 4 {
        vec![normalize(add(sub(p[1], p[0]), sub(p[2], p[3]))), normalize(add(sub(p[3], p[0]), sub(p[2], p[1])))]
    } else {
        (0..p.len()).map(|k| normalize(sub(p[(k + 1) % p.len()], p[k]))).collect()
    };
    let e = dirs
        .iter()
        .map(|&dd| {
            let dp = normalize(sub(dd, scale(nrm, dot(dd, nrm))));
            dot(tp, dp).abs().clamp(0.0, 1.0).acos().to_degrees()
        })
        .fold(f64::INFINITY, f64::min);
    // the nearest of the edge directions and their perpendiculars (a cross: mod 90 degrees)
    e.min((90.0 - e).abs())
}

/// Stroke alignment: at samples along the line, the angle between the line's tangent (`GPath::tangents`: the line as
/// drawn, window-averaged; else finite differences), projected into the nearest face's plane, and the nearest of that
/// face's edge directions (quads: the two mean opposite-edge directions), in [0, 45]. A sample equally near several
/// faces (within 1e-9 of an edge length) takes the mean of their errors.
pub fn alignment(pm: &PolyMesh, tm_bvh: &Bvh, tri_face: &[u32], line: &GPath) -> AlignCheck {
    let mut errs: Vec<f64> = Vec::new();
    let mut near: Vec<u32> = Vec::new();
    let pts = &line.pts;
    let n = pts.len();
    for i in 0..n {
        let tg = if line.tangents.len() == n {
            line.tangents[i]
        } else {
            let prev = if i > 0 { pts[i - 1] } else if line.closed { pts[n - 1] } else { continue };
            let next = if i + 1 < n { pts[i + 1] } else if line.closed { pts[0] } else { continue };
            sub(next, prev)
        };
        if norm(tg) == 0.0 {
            continue;
        }
        let Some(h) = tm_bvh.closest(pts[i]) else { continue };
        // A sample on an edge or corner is equally near several faces and rounding noise would pick one: average them all.
        let hit = &pm.faces[tri_face[h.prim as usize] as usize];
        let edge = dist(pm.positions[hit[0] as usize], pm.positions[hit[1] as usize]);
        let r = h.dist2.sqrt() + 1e-9 * edge;
        tm_bvh.query_box(sub(pts[i], [r; 3]), add(pts[i], [r; 3]), &mut near);
        near.retain(|&t| t == h.prim || dist(pts[i], tm_bvh.prim(t).closest(pts[i])) <= r);
        let mut faces: Vec<u32> = near.iter().map(|&t| tri_face[t as usize]).collect();
        faces.sort_unstable();
        faces.dedup();
        let err = faces.iter().map(|&f| face_alignment_error(pm, f as usize, tg)).sum::<f64>() / faces.len() as f64;
        errs.push(err);
        if std::env::var("FYM_DEBUG_ALIGN").is_ok() {
            eprintln!("align {} {:.4} {:.4} {:.4} {:.2} n{} tied{}", line.id, pts[i][0], pts[i][1], pts[i][2], err, hit.len(), faces.len());
        }
    }
    let mut s = errs.clone();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = if s.is_empty() { f64::NAN } else { s.iter().sum::<f64>() / s.len() as f64 };
    let p95 = if s.is_empty() { f64::NAN } else { s[((s.len() as f64 * 0.95).ceil() as usize).clamp(1, s.len()) - 1] };
    AlignCheck { id: line.id.clone(), samples: s.len(), mean_deg: mean, p95_deg: p95 }
}

/// Cross-field alignment along a line: at its samples, the angle between its tangent (`GPath::tangents`) and the cross
/// field of the nearest face of `work` (`dirs`: one representative direction per face; mod 90 degrees), in the face's
/// plane, in [0, 45]. The field is what the guides steer directly; the quad edges follow it as closely as the extraction
/// can (route A's lattice).
pub fn field_alignment(work: &TriMesh, wb: &Bvh, dirs: &[V3], line: &GPath) -> AlignCheck {
    let n = line.pts.len();
    let mut errs: Vec<f64> = Vec::new();
    for i in 0..n {
        let tg = if line.tangents.len() == n {
            line.tangents[i]
        } else {
            let prev = if i > 0 { line.pts[i - 1] } else if line.closed { line.pts[n - 1] } else { continue };
            let next = if i + 1 < n { line.pts[i + 1] } else if line.closed { line.pts[0] } else { continue };
            sub(next, prev)
        };
        let Some(h) = wb.closest(line.pts[i]) else { continue };
        let f = h.prim as usize;
        let nrm = work.face_normal(f);
        let tp = sub(tg, scale(nrm, dot(tg, nrm)));
        let dp = sub(dirs[f], scale(nrm, dot(dirs[f], nrm)));
        // also reject NaN (a non-finite tangent or field direction), which would panic a partial_cmp sort
        let (ntp, ndp) = (norm(tp), norm(dp));
        if ntp.is_nan() || ntp <= 1e-12 * norm(tg) || ndp.is_nan() || ndp < 1e-12 {
            continue;
        }
        let e = dot(normalize(tp), normalize(dp)).abs().clamp(0.0, 1.0).acos().to_degrees();
        errs.push(e.min((90.0 - e).abs()));
    }
    let mut s = errs;
    s.sort_by(|a, b| a.total_cmp(b));
    let mean = if s.is_empty() { f64::NAN } else { s.iter().sum::<f64>() / s.len() as f64 };
    let p95 = if s.is_empty() { f64::NAN } else { s[((s.len() as f64 * 0.95).ceil() as usize).clamp(1, s.len()) - 1] };
    AlignCheck { id: line.id.clone(), samples: s.len(), mean_deg: mean, p95_deg: p95 }
}

/// Mirror identity: every vertex's mirror image has a vertex within `tol`, and every face's mirrored face exists.
pub fn mirror_check(pm: &PolyMesh, pl: &Plane, tol: f64) -> MirrorCheck {
    let n = pm.positions.len();
    let segs: Vec<(V3, V3)> = pm.positions.iter().map(|&p| (p, p)).collect();
    let bvh = Bvh::from_segments(&segs);
    let mut map = vec![u32::MAX; n];
    let mut maxd: f64 = 0.0;
    for (v, slot) in map.iter_mut().enumerate() {
        if let Some(h) = bvh.closest(pl.mirror(pm.positions[v])) {
            *slot = h.prim;
            maxd = maxd.max(h.dist2.sqrt());
        } else {
            maxd = f64::INFINITY;
        }
    }
    let canon = |f: &[u32]| -> Vec<u32> {
        if f.is_empty() {
            return Vec::new();
        }
        let k = (0..f.len()).min_by_key(|&i| f[i]).unwrap();
        (0..f.len()).map(|i| f[(k + i) % f.len()]).collect()
    };
    let set: HashSet<Vec<u32>> = pm.faces.iter().filter(|f| !f.is_empty()).map(|f| canon(f)).collect();
    let matched = pm
        .faces
        .iter()
        .filter(|f| {
            !f.is_empty() && f.iter().all(|&v| (v as usize) < n && map[v as usize] != u32::MAX) && {
                let mut g: Vec<u32> = f.iter().map(|&v| map[v as usize]).collect();
                g.reverse();
                set.contains(&canon(&g))
            }
        })
        .count();
    MirrorCheck { axis: pl.axis, offset: pl.offset, max_vertex_dist: maxd, faces_matched: matched, faces: pm.faces.len(), identical: maxd <= tol && matched == pm.faces.len(), tol }
}

/// The full check of one output mesh against the guides (whole lines; no plane clipping). `diag` = the input's
/// bounding-box diagonal (tolerances), `s0` the LOD0 quad edge (resampling, extra-loop spacing as in the run).
pub fn check(pm: &PolyMesh, g: &Guides, surface: &TriMesh, diag: f64, s0: f64, p: &GuideParams) -> GuideCheck {
    check_lod(pm, g, surface, diag, s0, p, &[])
}

/// `check` of one LOD on which the `released` loops (`LodGuides::released`) are not required.
pub fn check_lod(pm: &PolyMesh, g: &Guides, surface: &TriMesh, diag: f64, s0: f64, p: &GuideParams, released: &[String]) -> GuideCheck {
    let tol = p.check_tol_rel * diag;
    // a symmetric output follows the positive half of the surface and its mirror image: the lines are projected onto
    // that symmetrised surface, as `symmetrize` made them (crossing lines from their positive half)
    let (gs, sym_surface) = match Plane::from_guides(g) {
        Some(pl) => {
            let half = cut_half(surface, &pl, 1e-9 * surface.bbox_diag());
            (symmetrize_for_check(g, &pl), Some(mirror_weld(&PolyMesh::from_tri(&half), &pl).triangulate()))
        }
        None => (g.clone(), None),
    };
    let surface = sym_surface.as_ref().unwrap_or(surface);
    let sbvh = Bvh::from_mesh(surface);
    let paths = prepare(surface, &sbvh, &gs, None, s0, p);
    let adj = poly_adjacency(pm);
    let h = poly_mean_edge(pm).max(f64::MIN_POSITIVE);
    let (tm, tri_face) = pm.triangulate_with_map();
    let tb = Bvh::from_mesh(&tm);
    let mut c = GuideCheck { tol, mean_edge: h, ..Default::default() };
    let mut all_flow: Vec<(f64, usize)> = Vec::new();
    let mut flow_errs_p95: Vec<f64> = Vec::new();
    for gp in &paths {
        match gp.kind {
            PathKind::ExactLoop | PathKind::ExtraExact | PathKind::Feature => {
                let (ex, verts, near) = line_exists(pm, &adj, gp, tol);
                let lc = LineCheck { id: gp.id.clone(), kind: format!("{:?}", gp.kind), exists: ex, verts, near, released: released.iter().any(|r| r == &gp.id) };
                match gp.kind {
                    PathKind::ExactLoop => c.exact_loops.push(lc),
                    PathKind::ExtraExact => c.extra_loops.push(lc),
                    _ => c.feature_strokes.push(lc),
                }
            }
            PathKind::Flow => {
                let a = alignment(pm, &tb, &tri_face, gp);
                if a.samples > 0 {
                    all_flow.push((a.mean_deg, a.samples));
                    flow_errs_p95.push(a.p95_deg);
                }
                c.flow.push(a);
            }
            PathKind::SoftLoop | PathKind::ExtraSoft => c.soft_loops.push(alignment(pm, &tb, &tri_face, gp)),
            PathKind::Seam => {
                let pi = PathIndex::new(gp);
                let mut sp = SeamPath { id: gp.id.clone(), ..Default::default() };
                if let Some(seq) = graph_path(&pm.positions, &adj, gp, &pi, h, p.path_weight) {
                    sp.found = true;
                    sp.edges = seq.windows(2).map(|w| ekey(w[0], w[1])).collect();
                    sp.mean_dist_rel = seq.iter().map(|&v| pi.closest(pm.positions[v as usize]).1).sum::<f64>() / seq.len() as f64 / h;
                }
                c.seams.push(sp);
            }
        }
    }
    c.exact_loops_all_exist = c.exact_loops.iter().all(|l| l.exists || l.released);
    let ns: usize = all_flow.iter().map(|x| x.1).sum();
    if ns > 0 {
        c.flow_mean_deg = Some(all_flow.iter().map(|x| x.0 * x.1 as f64).sum::<f64>() / ns as f64);
        c.flow_p95_deg = flow_errs_p95.iter().cloned().fold(None, |a: Option<f64>, b| Some(a.map_or(b, |x| x.max(b))));
    }
    // poles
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
    for pole in &g.poles {
        let mut best: Option<(f64, u32)> = None;
        for v in 0..pm.positions.len() {
            if bnd[v] || val[v] == 0 || val[v] == 4 {
                continue;
            }
            let d = dist(pm.positions[v], pole.position);
            if d <= 3.0 * h && best.map(|b| d < b.0).unwrap_or(true) {
                best = Some((d, val[v]));
            }
        }
        c.poles.push(PoleCheck {
            position: pole.position,
            valence: pole.valence,
            nearest_irregular_valence: best.map(|b| b.1),
            nearest_irregular_dist_rel: best.map(|b| b.0 / h),
            matched: best.map(|b| b.1 == pole.valence).unwrap_or(false),
        });
    }
    if let Some(pl) = Plane::from_guides(g) {
        let mtol = g.symmetry.as_ref().map(|s| s.tolerance).unwrap_or(1e-3);
        c.mirror = Some(mirror_check(pm, &pl, mtol));
    }
    c
}

/// Per-LOD guide numbers of a run.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LodGuides {
    /// Debug probes: do the exact lines exist (`line_exists`, tol 1e-6 x diag) after the reduction, after the refit +
    /// re-projection, after the cleanup (before the mid imprint)?
    pub exists_probe: Vec<(String, Vec<bool>)>,
    /// Imprint after the reduction + refit (before the final cleanup) and the final imprint.
    pub imprint_mid: Vec<ImprintStat>,
    pub imprint_final: Vec<ImprintStat>,
    pub locked_vertices: usize,
    pub rings_refused_lock: usize,
    pub plane_projected: usize,
    pub plane_left_off: usize,
    /// Exact loops released on this LOD (`keep_at_lod`, lock-share rule), and the estimated lock share before / after.
    pub released: Vec<String>,
    pub lock_share: (f64, f64),
}

/// What the guides did in one run.
#[derive(Clone, Debug, Default, Serialize)]
pub struct GuideRunReport {
    pub paths: Vec<(String, PathKind, bool, usize)>,
    pub work_feature_edges: usize,
    pub work_paths_failed: usize,
    pub plane: Option<Plane>,
    /// The LOD0 quad edge of the run (the check resamples and offsets with it).
    pub s0: f64,
    pub plane_boundary_edges: usize,
    pub density_cell_factor: Option<f64>,
    /// Crease snaps dropped because they ran parallel next to an exact guide line.
    pub snaps_dropped_near_guides: usize,
    /// Per scale-ladder rung in the budget window: (spacing, imprint cost) (`imprint_cost`; the rung key is quad share
    /// minus this cost).
    pub rung_imprint_cost: Vec<(f64, f64)>,
    /// Per rung in the window (with `ladder_gap_weight` > 0): (spacing, trial gap x s0).
    pub rung_gap: Vec<(f64, f64)>,
    /// The imprint into the cleaned extraction (before the LOD chain).
    pub imprint_extract: Vec<ImprintStat>,
    pub half_budgets: Option<Vec<usize>>,
    /// Symmetry "seam": the plane-section loop ids.
    pub mirror_seams: Vec<String>,
    /// Per LOD: faces cut by the plane (`clip_positive`; their positive part kept).
    pub mirror_straddle: Vec<usize>,
    /// Per LOD: the full `clip_positive` stats.
    pub mirror_clip: Vec<ClipStats>,
    /// Per LOD: the half's reduction to budget / 2, or None (it was within).
    pub mirror_half_reduced: Vec<Option<HalfReduce>>,
    /// Per LOD: the full LOD's check before the clip, and the clipped half's.
    pub mirror_check_in: Vec<super::poly::PolyCheck>,
    pub mirror_check_half: Vec<super::poly::PolyCheck>,
    /// What `symmetrize` did to the guide lines.
    pub symmetrize_notes: Vec<String>,
    /// Cross-field alignment of every flow stroke on the working copy (`field_alignment`), and the sample-weighted mean
    /// over them (the M4 gate's cross-field line).
    pub field_flow: Vec<AlignCheck>,
    pub field_flow_mean_deg: Option<f64>,
    /// The symmetry gate (a `symmetry` guide only): measured mirror asymmetry and whether the symmetry was applied.
    pub symmetry_gate: Option<SymmetryGate>,
}

/// Per-vertex relative spacing from the guides' density (area-weighted cell factor = mean of 1 / rel^2).
pub fn density_rel(work: &TriMesh, g: &Guides) -> (Vec<f64>, f64) {
    let rel: Vec<f64> = work.positions.iter().map(|&p| g.sizing(p)).collect();
    let mut va = vec![0.0; work.n_verts()];
    for f in 0..work.n_faces() {
        let a = work.face_area(f) / 3.0;
        for &v in &work.triangles[f] {
            va[v as usize] += a;
        }
    }
    let tot: f64 = va.iter().sum();
    let cf = va.iter().zip(&rel).map(|(a, r)| a / (r * r)).sum::<f64>() / tot.max(1e-300);
    (rel, cf)
}

/// Default of `GuideParams::symmetry_max_asym_rel` (x the bounding-box diagonal); see docs/STATUS.md §M4-R2 for the
/// measured props it separates.
pub const SYM_MAX_ASYM_REL: f64 = 0.01;

/// The symmetry gate's measurement and decision (`GuideRunReport::symmetry_gate`).
#[derive(Clone, Debug, Default, Serialize)]
pub struct SymmetryGate {
    pub plane: Option<Plane>,
    /// Two-way distance between the working copy and its mirror image (mesh units): max (the gate's value), p99, mean.
    pub hausdorff: f64,
    pub p99: f64,
    pub mean: f64,
    /// `hausdorff` / the working copy's bounding-box diagonal.
    pub hausdorff_rel: f64,
    pub tol_rel: f64,
    pub applied: bool,
    pub note: String,
}

/// The mirror asymmetry of a surface: dense two-way distance (`metrics::dense_distance`, `samples` area samples per side)
/// between `m` and its mirror image at `pl`. 0 for a mirror-symmetric shape.
pub fn mirror_asymmetry(m: &TriMesh, pl: &Plane, samples: usize) -> crate::metrics::DenseDistance {
    let mut mm = m.clone();
    for p in mm.positions.iter_mut() {
        *p = pl.mirror(*p);
    }
    for t in mm.triangles.iter_mut() {
        t.swap(1, 2);
    }
    crate::metrics::dense_distance(m, &mm, samples)
}

/// The symmetry gate (FYMESHER-M4 rework-2): measure `work`'s mirror asymmetry at `pl` and decide.
pub fn symmetry_gate(work: &TriMesh, pl: &Plane, p: &GuideParams) -> SymmetryGate {
    let d = mirror_asymmetry(work, pl, p.symmetry_asym_samples);
    let diag = work.bbox_diag().max(1e-300);
    let p99 = d.ref_to_cand.p99.max(d.cand_to_ref.p99);
    let mean = 0.5 * (d.ref_to_cand.mean + d.cand_to_ref.mean);
    let rel = d.hausdorff / diag;
    let applied = rel <= p.symmetry_max_asym_rel;
    let note = if applied {
        format!("symmetry applied: mirror Hausdorff {:.4} = {:.4} x diag <= {:.4}", d.hausdorff, rel, p.symmetry_max_asym_rel)
    } else {
        format!("WARNING symmetry skipped: the prop is not mirror-symmetric at this plane (mirror Hausdorff {:.4} = {:.4} x diag > {:.4}); the guides are used as given", d.hausdorff, rel, p.symmetry_max_asym_rel)
    };
    SymmetryGate { plane: Some(*pl), hausdorff: d.hausdorff, p99, mean, hausdorff_rel: rel, tol_rel: p.symmetry_max_asym_rel, applied, note }
}

/// The guided quad remesh: as `quad_remesh_work` with `p.guides`. With a symmetry guide (`GuideParams::symmetry_mode`):
/// - "seam": the plane section of the working copy is added as exact loops (`mirror_seam_<k>`): field-aligned, snapped,
///   imprinted and locked like any exact loop. Every LOD is then clipped at the plane (`clip_positive`: the faces on the
///   positive side are kept, faces cut by the plane keep their positive part, every on-plane edge ends with one face),
///   the half is reduced to budget / 2 when it is over (the mirrored LOD stays within the budget), and mirrored
///   (`mirror_weld`), so the output is mirror-identical and closed at the plane by construction. The working copy's S1c
///   closed surface (when the handles were closed) is passed on (`PreparedWork`).
/// - "half": see `quad_remesh_half`.
pub fn quad_remesh_guided(high: &TriMesh, work_in: Option<TriMesh>, budgets: &[usize], p: &super::QuadParams, backend: &dyn super::QuadBackend) -> crate::Result<(Vec<PolyMesh>, super::QuadReport, TriMesh)> {
    let plane = p.guides.as_ref().and_then(Plane::from_guides);
    let Some(pl) = plane else {
        return super::quad_remesh_work(high, work_in, budgets, p, backend);
    };
    if p.guide.symmetry_mode == "half" {
        return quad_remesh_half(high, work_in, budgets, p, backend);
    }
    let t0 = std::time::Instant::now();
    // the working copy with its S1c closed surface (the refit / untangle reference over filled gaps)
    let prep = match work_in {
        Some(w) => super::PreparedWork::given(w),
        None => super::PreparedWork::make(high, budgets, p),
    };
    // the symmetry gate: an asymmetric prop is not mirrored (its own other half would be replaced by the mirror image)
    let sg = symmetry_gate(&prep.work, &pl, &p.guide);
    eprintln!("guides: {}", sg.note);
    if !sg.applied {
        let mut pp = p.clone();
        if let Some(g) = pp.guides.as_mut() {
            g.symmetry = None;
        }
        let (lods, mut rep, w) = super::quad_remesh_prepared(high, prep, budgets, &pp, backend)?;
        if let Some(gr) = rep.guides.as_mut() {
            gr.symmetry_gate = Some(sg);
        }
        rep.seconds_total = t0.elapsed().as_secs_f64();
        return Ok((lods, rep, w));
    }
    let seams = plane_section(&prep.work, &pl);
    let (mut g, sym_notes) = symmetrize(p.guides.as_ref().unwrap(), &pl);
    g.symmetry = None;
    let mut seam_ids = Vec::new();
    for (k, (pts, closed)) in seams.iter().enumerate() {
        let id = format!("mirror_seam_{k}");
        if *closed && pts.len() >= 3 {
            g.loops.push(crate::guides::EdgeLoop { id: id.clone(), points: pts.clone(), keep: "exact".into(), extra_loops: 0, source: crate::guides::Source::Auto, keep_at_lod: None, priority: i32::MAX });
        } else if pts.len() >= 2 {
            g.strokes.push(crate::guides::Stroke { id: id.clone(), kind: StrokeKind::Feature, points: pts.clone(), closed: false, weight: 1.0, source: crate::guides::Source::Auto });
        }
        seam_ids.push(id);
    }
    let mut pp = p.clone();
    // the crossings of the exact lines with the seams as the symmetric output (and the check) see them: on the lines
    // prepared on the symmetrised working copy (positive half + its mirror image), as `check` prepares them
    if p.guide.crossing_insert {
        let s0 = (prep.work.area() / (budgets.iter().copied().max().unwrap_or(1) as f64 * (1.0 + p.overshoot) / 2.0)).sqrt();
        let half = cut_half(&prep.work, &pl, 1e-9 * prep.work.bbox_diag());
        let sym = mirror_weld(&PolyMesh::from_tri(&half), &pl).triangulate();
        let sb = Bvh::from_mesh(&sym);
        let sp = prepare(&sym, &sb, &g, None, s0, &p.guide);
        pp.guide.crossing_points = crossings_for(&sp, &[], s0).into_iter().map(|(_, j, c)| (sp[j].id.clone(), c)).collect();
        if std::env::var("FYM_DEBUG_GUIDES").is_ok() {
            eprintln!("crossing points (symmetrised surface, s0 {s0:.4}): {:?}; lines {:?}", pp.guide.crossing_points, sp.iter().map(|x| (x.id.clone(), x.kind, x.pts.len(), planar_axis(x))).collect::<Vec<_>>());
        }
    }
    pp.guides = Some(g);
    let (lods, mut rep, w) = super::quad_remesh_prepared(high, prep, budgets, &pp, backend)?;
    let high_bvh = Bvh::from_mesh(high);
    // locks for the half's own reduction (budget): the exact lines as the run prepared them + the plane
    let s0 = rep.guides.as_ref().map(|gr| gr.s0).unwrap_or(0.0);
    let wb = Bvh::from_mesh(&w);
    let paths = prepare(&w, &wb, pp.guides.as_ref().unwrap(), None, s0, &p.guide);
    let lock_tol = 1e-7 * high.bbox_diag().max(w.bbox_diag());
    let mut out = Vec::new();
    let mut clips = Vec::new();
    let mut half_reduced = Vec::new();
    let (mut checks_in, mut checks_half) = (Vec::new(), Vec::new());
    for (k, l) in lods.into_iter().enumerate() {
        checks_in.push(l.check());
        if let Ok(d) = std::env::var("FYM_DEBUG_DIR") {
            let _ = std::fs::write(std::path::Path::new(&d).join(format!("preclip_lod{k}.obj")), poly_obj(&l));
        }
        let (mut half, cs) = clip_positive(&l, &pl, p.guide.clip_snap_rel);
        checks_half.push(half.check());
        clips.push(cs);
        // the mirrored LOD has 2 x the half's triangles: a half over budget / 2 is reduced under the locks (the plane
        // border stays on the plane, exact lines stay on their lines)
        let hb = budgets[k] / 2;
        let mut red = None;
        // the LOD's own exact lines (loops released on it are not locked, rework-2 item 1)
        let rel: Vec<String> = rep.lods[k].guides.as_ref().map(|g| g.released.clone()).unwrap_or_default();
        let paths_k: Vec<GPath> = paths.iter().filter(|g| !rel.contains(&g.id)).cloned().collect();
        let locks = Locks::with_crossings(&paths_k, Some(pl), lock_tol, &pp.guide.crossing_points, s0);
        let lock_of = |q: V3| locks.id(q);
        if p.guide.mirror_budget && half.tri_count() > hb {
            let tin = half.tri_count();
            let (r, lst) = super::lod::reduce_guarded(&half, hb, &wb, &w, Some(&lock_of), p.guide.rim_guard_deg);
            red = Some(HalfReduce { tris_in: tin, tris_out: lst.tris_out, rings: lst.rings_collapsed, diagonal_collapses: lst.diagonal_collapses, tri_fallback: lst.tri_fallback });
            half = r;
        }
        half_reduced.push(red);
        let mut full = mirror_weld(&half, &pl);
        full.compact();
        let chk = full.check();
        let (val, irr) = super::valence_stats(&full);
        let lr = &mut rep.lods[k];
        lr.tris = full.tri_count();
        lr.quads = chk.quads;
        lr.tri_faces = chk.tris;
        lr.quad_share = chk.quad_share;
        lr.budget_ratio = full.tri_count() as f64 / budgets[k] as f64;
        lr.flipped_vs_high = super::flipped_against(&full, &high_bvh, high);
        lr.valence = val;
        lr.irregular_share = irr;
        lr.check = chk;
        out.push(full);
    }
    refuse_empty_lods(&out, budgets)?;
    if let Some(gr) = rep.guides.as_mut() {
        gr.plane = Some(pl);
        gr.mirror_seams = seam_ids;
        gr.mirror_straddle = clips.iter().map(|c| c.faces_split).collect();
        gr.mirror_clip = clips;
        gr.mirror_half_reduced = half_reduced;
        gr.mirror_check_in = checks_in;
        gr.mirror_check_half = checks_half;
        gr.symmetrize_notes = sym_notes;
        gr.symmetry_gate = Some(sg);
    }
    // FYM-Q5: the misses of the mirrored (final) LODs
    rep.mark_budget_misses();
    rep.seconds_total = t0.elapsed().as_secs_f64();
    Ok((out, rep, w))
}

/// FYM-FIX344: the clip, the half's reduction and the mirror weld run after the chain's own empty-LOD check (FYM-FIX302)
/// and can remove the last face, so the final LODs are checked again. Of several empty ones the largest budget is named,
/// as in the chain.
fn refuse_empty_lods(lods: &[PolyMesh], budgets: &[usize]) -> crate::Result<()> {
    match budgets.iter().zip(lods).filter(|(_, l)| l.faces.is_empty()).map(|(&b, _)| b).max() {
        Some(b) => Err(super::empty_lod_error(b)),
        None => Ok(()),
    }
}

/// The plane section of a closed mesh: the cut's boundary edges chained into polylines ((points, closed)).
pub fn plane_section(m: &TriMesh, pl: &Plane) -> Vec<(Vec<V3>, bool)> {
    let h = cut_half(m, pl, 1e-9 * m.bbox_diag());
    let be = boundary_edges_tri(&h);
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(a, b) in &be {
        adj.entry(a).or_default().push(b);
        adj.entry(b).or_default().push(a);
    }
    let mut used: HashSet<(u32, u32)> = HashSet::new();
    let mut out = Vec::new();
    // open chains first (from vertices of odd degree), then closed loops
    let mut starts: Vec<u32> = adj.iter().filter(|(_, n)| n.len() != 2).map(|(v, _)| *v).collect();
    starts.sort_unstable();
    let mut rest: Vec<u32> = adj.keys().copied().collect();
    rest.sort_unstable();
    for (s, open) in starts.into_iter().map(|v| (v, true)).chain(rest.into_iter().map(|v| (v, false))) {
        for &n0 in adj[&s].clone().iter() {
            if used.contains(&ekey(s, n0)) {
                continue;
            }
            let mut chain = vec![s];
            let (mut prev, mut cur) = (s, n0);
            used.insert(ekey(s, n0));
            let mut closed = false;
            loop {
                chain.push(cur);
                if cur == s {
                    closed = true;
                    chain.pop();
                    break;
                }
                let next = adj[&cur].iter().copied().find(|&x| x != prev && !used.contains(&ekey(cur, x)));
                match next {
                    Some(x) => {
                        used.insert(ekey(cur, x));
                        prev = cur;
                        cur = x;
                    }
                    None => break,
                }
            }
            let _ = open;
            out.push((chain.iter().map(|&v| pl.project(h.positions[v as usize])).collect(), closed));
        }
    }
    out
}

/// Superseded by `clip_positive` (V-FYMESHER-M4 MUST-1; kept for its regression test): the faces on the plane's positive
/// side (every corner d >= 0, one d > 0) after a snap of near-plane vertices; faces with corners on both sides are
/// dropped and counted. The snap can leave an on-plane edge with two kept faces (non-manifold after the mirror) and the
/// dropped faces leave holes. The vertices on the plane are exact (the seam loops are locked onto the plane section).
pub fn keep_positive(pm: &PolyMesh, pl: &Plane) -> (PolyMesh, usize) {
    // vertices within 0.03 mean edges of the plane are put on it (the seam's own vertices sit at ~1e-18 after the
    // surface projection; a few lattice vertices land within millimetres of it)
    let eps = 0.03 * poly_mean_edge(pm);
    let mut pm = pm.clone();
    for p in pm.positions.iter_mut() {
        if pl.d(*p).abs() <= eps {
            *p = pl.project(*p);
        }
    }
    // a face that still straddles: its vertices on the smaller side within 0.5 mean edges go onto the plane (a
    // staircase next to the seam), 3 passes
    let h = poly_mean_edge(&pm);
    for _ in 0..3 {
        let mut moved = 0;
        for fi in 0..pm.faces.len() {
            let ds: Vec<f64> = pm.faces[fi].iter().map(|&v| pl.d(pm.positions[v as usize])).collect();
            let np = ds.iter().filter(|&&d| d > 0.0).count();
            let nn = ds.iter().filter(|&&d| d < 0.0).count();
            if np == 0 || nn == 0 {
                continue;
            }
            let minority_pos = np < nn || (np == nn && ds.iter().filter(|&&d| d > 0.0).map(|d| d.abs()).sum::<f64>() < ds.iter().filter(|&&d| d < 0.0).map(|d| d.abs()).sum::<f64>());
            for (k, &v) in pm.faces[fi].clone().iter().enumerate() {
                let d = ds[k];
                if ((d > 0.0) == minority_pos) && d != 0.0 && d.abs() <= 0.5 * h {
                    pm.positions[v as usize] = pl.project(pm.positions[v as usize]);
                    moved += 1;
                }
            }
        }
        if moved == 0 {
            break;
        }
    }
    let pm = &pm;
    let mut faces = Vec::new();
    let mut straddle = 0;
    for f in &pm.faces {
        let ds: Vec<f64> = f.iter().map(|&v| pl.d(pm.positions[v as usize])).collect();
        let pos = ds.iter().any(|&d| d > 0.0);
        let neg = ds.iter().any(|&d| d < 0.0);
        if pos && neg {
            straddle += 1;
            if std::env::var("FYM_DEBUG_GUIDES").is_ok() {
                eprintln!("straddle {:?} d {:?}", f, ds.iter().map(|d| format!("{d:.2e}")).collect::<Vec<_>>());
            }
        } else if pos {
            faces.push(f.clone());
        }
    }
    (PolyMesh { positions: pm.positions.clone(), faces }, straddle)
}

/// The reduction of a mirrored LOD's half to budget / 2 (`quad_remesh_guided`).
#[derive(Clone, Debug, Default, Serialize)]
pub struct HalfReduce {
    pub tris_in: usize,
    pub tris_out: usize,
    pub rings: usize,
    pub diagonal_collapses: usize,
    pub tri_fallback: bool,
}

/// A polygon mesh as OBJ text (debug dumps).
pub fn poly_obj(pm: &PolyMesh) -> String {
    let mut o = String::new();
    for p in &pm.positions {
        o.push_str(&format!("v {:.17e} {:.17e} {:.17e}\n", p[0], p[1], p[2]));
    }
    for f in &pm.faces {
        o.push('f');
        for &v in f {
            o.push_str(&format!(" {}", v + 1));
        }
        o.push('\n');
    }
    o
}

/// What `clip_positive` did.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ClipStats {
    /// Faces cut by the plane (their positive part kept).
    pub faces_split: usize,
    /// Vertices put on the plane (within `snap_rel` mean edges of it) and kept there.
    pub snapped: usize,
    /// Snapped vertices taken back off the plane because they made an on-plane edge with two kept faces.
    pub unsnapped: usize,
    /// On-plane edges with two or more kept faces left after the unsnap passes (each would be non-manifold after the
    /// mirror).
    pub plane_edges_shared: usize,
    /// Of those, tented (a midpoint vertex 0.01 mean edges off the plane put into their faces).
    pub plane_edges_tented: usize,
    /// Distinct vertices at one position welded; left (a weld would add a defect).
    pub welded: usize,
    pub coincident_left: usize,
    /// Face pairs that were each other's reverse after the tent (a zero-thickness flap), removed.
    pub flaps_removed: usize,
}

/// Split a polygon of more than 4 corners into quads (+ one triangle for an odd count): greedily the quad ear with the
/// largest smallest corner sine whose closing diagonal is not `bad` (when every ear's is, the best one).
fn split_poly(f: &[u32], pos: &[V3], bad: &dyn Fn(u32, u32) -> bool) -> Vec<Vec<u32>> {
    let mut rest = f.to_vec();
    let mut out = Vec::new();
    let corner_sin = |a: V3, b: V3, c: V3| -> f64 {
        let (u, v) = (sub(a, b), sub(c, b));
        norm(cross(u, v)) / (norm(u) * norm(v)).max(1e-300)
    };
    while rest.len() > 4 {
        let n = rest.len();
        let mut best = (f64::NEG_INFINITY, 0);
        for i in 0..n {
            let q: Vec<V3> = (0..4).map(|k| pos[rest[(i + k) % n] as usize]).collect();
            let mut m = (0..4).map(|k| corner_sin(q[(k + 3) % 4], q[k], q[(k + 1) % 4])).fold(f64::INFINITY, f64::min);
            if bad(rest[i], rest[(i + 3) % n]) {
                m -= 10.0;
            }
            if m > best.0 {
                best = (m, i);
            }
        }
        let i = best.1;
        out.push((0..4).map(|k| rest[(i + k) % n]).collect());
        // the ear's two middle corners leave the rest
        let (a, b) = ((i + 1) % n, (i + 2) % n);
        rest = (0..n).filter(|&k| k != a && k != b).map(|k| rest[k]).collect();
    }
    out.push(rest);
    out
}

/// The positive side of `pm` (d >= 0), clipped exactly at the plane: a face with corners on both sides keeps its
/// positive part (crossing edges get one shared vertex on the plane; a part of more than 4 corners is split into quads +
/// a triangle). Vertices within `snap_rel` mean edges of the plane are put on it first, unless that leaves an on-plane
/// edge with two kept faces (it would be non-manifold after `mirror_weld`): such a snap is undone and the faces are cut
/// instead; an on-plane edge between two exact plane vertices with two kept faces is tented (its midpoint goes 0.01 mean
/// edges off the plane). Every on-plane edge of the result then has one face (the mirror closes it), so the mirrored mesh
/// has no hole and no non-manifold edge at the plane.
pub fn clip_positive(pm: &PolyMesh, pl: &Plane, snap_rel: f64) -> (PolyMesh, ClipStats) {
    let h = poly_mean_edge(pm);
    let eps = snap_rel * h;
    let mut st = ClipStats::default();
    let orig = pm.positions.clone();
    let nv = orig.len();
    // vertices within 1e-9 mean edges (the seam's own, ~1e-18 after the surface projection) are on the plane for good:
    // a cut next to one would give a zero-length edge
    let hard: Vec<bool> = orig.iter().map(|&p| pl.d(p).abs() <= 1e-9 * h).collect();
    let mut snap: Vec<bool> = orig.iter().map(|&p| pl.d(p) != 0.0 && pl.d(p).abs() <= eps).collect();
    let mut result: Option<PolyMesh> = None;
    for _pass in 0..12 {
        let mut pos: Vec<V3> = orig.clone();
        for v in 0..nv {
            if snap[v] {
                pos[v] = pl.project(pos[v]);
            }
        }
        let d: Vec<f64> = pos.iter().map(|&p| pl.d(p)).collect();
        let mut cut: HashMap<(u32, u32), u32> = HashMap::new();
        let mut faces: Vec<Vec<u32>> = Vec::new();
        let mut split = 0;
        for f in &pm.faces {
            let any_pos = f.iter().any(|&v| d[v as usize] > 0.0);
            let any_neg = f.iter().any(|&v| d[v as usize] < 0.0);
            if !any_pos {
                continue;
            }
            if !any_neg {
                faces.push(f.clone());
                continue;
            }
            split += 1;
            let n = f.len();
            let mut poly: Vec<u32> = Vec::new();
            for i in 0..n {
                let (a, b) = (f[i], f[(i + 1) % n]);
                let (da, db) = (d[a as usize], d[b as usize]);
                if da >= 0.0 {
                    poly.push(a);
                }
                if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
                    let k = ekey(a, b);
                    let v = *cut.entry(k).or_insert_with(|| {
                        let (pa, pb) = (pos[k.0 as usize], pos[k.1 as usize]);
                        let (dka, dkb) = (pl.d(pa), pl.d(pb));
                        pos.push(pl.project(lerp(pa, pb, dka / (dka - dkb))));
                        (pos.len() - 1) as u32
                    });
                    poly.push(v);
                }
            }
            poly.dedup();
            if poly.len() > 1 && poly[0] == *poly.last().unwrap() {
                poly.pop();
            }
            if poly.len() < 3 {
                continue;
            }
            faces.extend(split_poly(&poly, &pos, &|_, _| false));
        }
        // on-plane edges and their kept faces
        let on = |v: u32| pl.d(pos[v as usize]) == 0.0;
        let mut cnt: HashMap<(u32, u32), usize> = HashMap::new();
        for f in &faces {
            for i in 0..f.len() {
                let (a, b) = (f[i], f[(i + 1) % f.len()]);
                if on(a) && on(b) {
                    *cnt.entry(ekey(a, b)).or_default() += 1;
                }
            }
        }
        let shared: Vec<(u32, u32)> = cnt.iter().filter(|(_, &c)| c >= 2).map(|(e, _)| *e).collect();
        st.faces_split = split;
        st.plane_edges_shared = shared.len();
        result = Some(PolyMesh { positions: pos, faces });
        if shared.is_empty() {
            break;
        }
        // undo the snaps of their (original) vertices
        let mut changed = false;
        for &(a, b) in &shared {
            for v in [a, b] {
                let v = v as usize;
                if v < nv && snap[v] && !hard[v] {
                    snap[v] = false;
                    st.unsnapped += 1;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    // an on-plane edge with two kept faces whose ends sit exactly on the plane (the surface touches the plane from the
    // positive side along it): a "tent" vertex at its midpoint, 0.01 mean edges off the plane, goes into both faces;
    // the edge leaves the plane, so the mirror image gets its own copy (manifold) and the plane border stays closed
    if st.plane_edges_shared > 0 {
        let mut r = result.take().unwrap();
        let on = |p: V3| pl.d(p) == 0.0;
        let mut cnt: HashMap<(u32, u32), usize> = HashMap::new();
        for f in &r.faces {
            for i in 0..f.len() {
                let (a, b) = (f[i], f[(i + 1) % f.len()]);
                if on(r.positions[a as usize]) && on(r.positions[b as usize]) {
                    *cnt.entry(ekey(a, b)).or_default() += 1;
                }
            }
        }
        let mut tent: HashMap<(u32, u32), u32> = HashMap::new();
        // FYM-T43 (A1-2): the tent ids follow the sorted edge keys, not the hash order of `cnt` (std's hasher is seeded
        // per process: two runs gave permuted vertex ids)
        let mut shared: Vec<((u32, u32), usize)> = cnt.into_iter().collect();
        shared.sort_unstable();
        for (e, c) in shared {
            if c >= 2 {
                let mut m = mid(r.positions[e.0 as usize], r.positions[e.1 as usize]);
                m[pl.axis] = pl.offset + 0.01 * h;
                r.positions.push(m);
                tent.insert(e, (r.positions.len() - 1) as u32);
            }
        }
        st.plane_edges_tented = tent.len();
        // a tented face is fanned from its tent vertex: any other split (or a triangulation of a tented quad) could
        // put the old on-plane edge back
        let mut faces = Vec::with_capacity(r.faces.len());
        for f in &r.faces {
            let mut g: Vec<u32> = Vec::with_capacity(f.len() + 1);
            let mut tip: Option<usize> = None;
            for i in 0..f.len() {
                let (a, b) = (f[i], f[(i + 1) % f.len()]);
                g.push(a);
                if let Some(&m) = tent.get(&ekey(a, b)) {
                    if tip.is_none() {
                        tip = Some(g.len());
                    }
                    g.push(m);
                }
            }
            match tip {
                None => faces.push(g),
                Some(t) => {
                    let n = g.len();
                    for k in 1..n - 1 {
                        faces.push(vec![g[t], g[(t + k) % n], g[(t + k + 1) % n]]);
                    }
                }
            }
        }
        // a pair of faces that are each other's reverse (a zero-thickness flap the tent opened) goes
        let canon = |f: &[u32]| -> Vec<u32> {
            let k = (0..f.len()).min_by_key(|&i| f[i]).unwrap();
            (0..f.len()).map(|i| f[(k + i) % f.len()]).collect()
        };
        let mut seen: HashMap<Vec<u32>, usize> = HashMap::new();
        let mut dead = vec![false; faces.len()];
        for (i, f) in faces.iter().enumerate() {
            let mut rv = f.clone();
            rv.reverse();
            if let Some(&j) = seen.get(&canon(&rv)) {
                if !dead[j] {
                    dead[i] = true;
                    dead[j] = true;
                    st.flaps_removed += 1;
                    continue;
                }
            }
            seen.insert(canon(f), i);
        }
        r.faces = faces.into_iter().zip(dead).filter(|(_, d)| !d).map(|(f, _)| f).collect();
        result = Some(r);
    }
    st.snapped = snap.iter().filter(|&&x| x).count();
    let mut out = result.unwrap();
    out.compact();
    // distinct vertices at the same position (the LOD chain can leave two on one plane point): welded when that adds
    // no topological defect (the mirror's identity check maps a vertex to its nearest one, and a crack at the plane
    // would stay open)
    let mut at: HashMap<[u64; 3], u32> = HashMap::new();
    for v in 0..out.positions.len() {
        let p = out.positions[v];
        let k = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        match at.get(&k) {
            Some(&a) => {
                let d0 = super::poly::defects(&out);
                let next = merge_pair(&out, a, v as u32);
                if super::poly::defects(&next) <= d0 {
                    out = next;
                    st.welded += 1;
                } else {
                    st.coincident_left += 1;
                }
            }
            None => {
                at.insert(k, v as u32);
            }
        }
    }
    out.compact();
    (out, st)
}

/// FYM-FIX261: a micro pocket of faces on the seam can weld to a pinch. The mirror of `half` with its edges under a
/// quarter of its mean edge merged, or None unless `full` (the mirror of `half` as it is) has a pinch and the result has
/// fewer, no other topological defect more, no more faces turned against `high` and no vertex farther from it.
fn repair_seam_pinch(full: &PolyMesh, half: &PolyMesh, pl: &Plane, high_bvh: &Bvh, high: &TriMesh) -> Option<PolyMesh> {
    let c0 = full.check();
    if c0.pinch_vertices == 0 {
        return None;
    }
    let mut half_l = half.clone();
    let tol = 0.25 * poly_mean_edge(&half_l);
    super::cleanup::merge_short_edges(&mut half_l, tol);
    project_plane_boundary(&mut half_l, pl);
    let mut next = mirror_weld(&half_l, pl);
    next.compact();
    let c1 = next.check();
    let topology = c1.pinch_vertices < c0.pinch_vertices
        && super::cleanup::keeps_topology_check(&c1, &c0)
        && c1.degenerate_faces <= c0.degenerate_faces
        && c1.degenerate_tris <= c0.degenerate_tris
        && c1.duplicate_faces <= c0.duplicate_faces;
    let farthest = |m: &PolyMesh| m.faces.iter().flatten().map(|&v| high_bvh.closest(m.positions[v as usize]).map(|h| h.dist2).unwrap_or(0.0)).fold(0.0, f64::max);
    (topology && super::flipped_against(&next, high_bvh, high) <= super::flipped_against(full, high_bvh, high) && farthest(&next) <= farthest(full)).then_some(next)
}

/// The guided quad remesh: as `quad_remesh_work` with `p.guides`; with a symmetry guide the working copy is cut at the
/// plane, the half is remeshed at floor(budget / 2) per LOD, and every LOD is mirrored and welded at the plane.
fn quad_remesh_half(high: &TriMesh, work_in: Option<TriMesh>, budgets: &[usize], p: &super::QuadParams, backend: &dyn super::QuadBackend) -> crate::Result<(Vec<PolyMesh>, super::QuadReport, TriMesh)> {
    let pl = p.guides.as_ref().and_then(Plane::from_guides).unwrap();
    let t0 = std::time::Instant::now();
    let prep = match work_in {
        Some(w) => super::PreparedWork::given(w),
        None => super::PreparedWork::make(high, budgets, p),
    };
    let work = prep.work.clone();
    let work_closed = super::tri_boundary_edges(&work) == 0;
    let half = cut_half(&work, &pl, 1e-9 * work.bbox_diag());
    // budget / 2 per half (floor: the mirrored LOD has 2 x the half's triangles)
    let hb: Vec<usize> = budgets.iter().map(|b| b / 2).collect();
    let mut pp = p.clone();
    pp.mirror_plane = Some(pl);
    // FYM-FIX344: the half's chain only knows budget / 2; its empty-LOD refusal names the budget that was asked for
    let (lods, mut rep, _) = super::quad_remesh_prepared(high, super::PreparedWork { work: half, ..prep }, &hb, &pp, backend).map_err(|e| {
        let msg = e.to_string();
        match hb.iter().zip(budgets).filter(|(&h, _)| msg == super::empty_lod_error(h).to_string()).map(|(_, &b)| b).max() {
            Some(b) => super::empty_lod_error(b),
            None => e,
        }
    })?;
    rep.work_faces = work.n_faces();
    if let Some(gr) = rep.guides.as_mut() {
        gr.half_budgets = Some(hb);
    }
    let high_bvh = Bvh::from_mesh(high);
    let mut out = Vec::new();
    for (k, l) in lods.into_iter().enumerate() {
        // the half `full` is mirrored from (the clipped one below, when it is taken)
        let mut half_lod = l.clone();
        let mut full = mirror_weld(&l, &pl);
        if work_closed {
            let c0 = full.check();
            if c0.boundary_edges > 0 || c0.nonmanifold_edges > 0 || c0.inconsistent_edges > 0 {
                // On a closed input the half mesh's only boundary is the cut plane: snap any leftover off-plane
                // boundary vertices (e.g. a cap cluster placed past `project_plane_boundary`'s 0.5h window) onto the
                // plane, clip/tent straddling or shared on-plane edges, and re-mirror cleanly.
                let mut half_l = l;
                project_all_plane_boundary(&mut half_l, &pl);
                let (clipped, _) = clip_positive(&half_l, &pl, p.guide.clip_snap_rel);
                full = mirror_weld(&clipped, &pl);
                full.compact();
                half_lod = clipped;
            }
        }
        if let Some(next) = repair_seam_pinch(&full, &half_lod, &pl, &high_bvh, high) {
            full = next;
        }
        // FYM-FIX259: a folded doublet left by the weld would reach the OBJ and the GLB
        let folded = super::cleanup::remove_folded_doublets(&mut full);
        if folded > 0 {
            full.compact();
        }
        let chk = full.check();
        let (val, irr) = super::valence_stats(&full);
        let lr = &mut rep.lods[k];
        lr.budget = budgets[k];
        lr.tris = full.tri_count();
        lr.quads = chk.quads;
        lr.tri_faces = chk.tris;
        lr.quad_share = chk.quad_share;
        lr.budget_ratio = full.tri_count() as f64 / budgets[k] as f64;
        lr.flipped_vs_high = super::flipped_against(&full, &high_bvh, high);
        lr.valence = val;
        lr.irregular_share = irr;
        lr.check = chk;
        out.push(full);
    }
    refuse_empty_lods(&out, budgets)?;
    // FYM-Q5: the misses of the mirrored (final) LODs
    rep.mark_budget_misses();
    rep.seconds_total = t0.elapsed().as_secs_f64();
    Ok((out, rep, work))
}

/// How well a raw extraction already follows the exact lines (rung selection): sum over lines of (mean move + 0.25 x
/// largest move) of a trial imprint, x the mesh's mean edge; an unfound line costs 10.
pub fn imprint_cost(pm: &PolyMesh, paths: &[GPath], plane: Option<Plane>, p: &GuideParams) -> f64 {
    imprint_trial(pm, paths, plane, p).0
}

/// `imprint_cost` and the trial-imprinted mesh.
pub fn imprint_trial(pm: &PolyMesh, paths: &[GPath], plane: Option<Plane>, p: &GuideParams) -> (f64, PolyMesh) {
    let mut c = pm.clone();
    let cost = imprint(&mut c, paths, plane, None, p).iter().map(|s| if s.found { s.mean_move_rel + 0.25 * s.max_move_rel } else { 10.0 }).sum();
    (cost, c)
}

/// The largest distance from a vertex of the working copy to a mesh (its triangulation), x `s0`: a rung whose lattice
/// cuts a rim (or whose imprint pulled one) shows here before the LOD chain runs.
pub fn work_gap(work: &TriMesh, pm: &PolyMesh, s0: f64) -> f64 {
    let tm = pm.triangulate();
    if tm.n_faces() == 0 {
        return f64::INFINITY;
    }
    let b = Bvh::from_mesh(&tm);
    work.positions.iter().map(|&q| b.closest(q).map(|h| h.dist2.sqrt()).unwrap_or(f64::INFINITY)).fold(0.0, f64::max) / s0.max(f64::MIN_POSITIVE)
}

/// `line_exists` for every exact line at a tight tolerance (a debug probe of the LOD chain).
pub fn probe(pm: &PolyMesh, paths: &[GPath], tol: f64) -> Vec<bool> {
    let adj = poly_adjacency(pm);
    paths.iter().filter(|g| g.kind.exact()).map(|g| line_exists(pm, &adj, g, tol).0).collect()
}

/// Seam edge paths per LOD (from `check`), for the CLI's `lod<k>_seams_v01.json`.
pub fn seams_json(c: &GuideCheck) -> serde_json::Value {
    let m: BTreeMap<String, &Vec<(u32, u32)>> = c.seams.iter().map(|s| (s.id.clone(), &s.edges)).collect();
    serde_json::json!({ "seams": m })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_alignment_skips_non_finite_tangent_instead_of_panicking() {
        let work = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]);
        let wb = Bvh::from_mesh(&work);
        let line = GPath { id: "nan".into(), kind: PathKind::Flow, closed: false, weight: 1.0, pts: vec![[0.2, 0.2, 0.0], [0.4, 0.2, 0.0]], tangents: vec![[f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]] };
        let a = field_alignment(&work, &wb, &[[1.0, 0.0, 0.0]], &line);
        assert_eq!(a.samples, 1);
        assert!(a.mean_deg.abs() < 1e-9);
    }

    fn cyl(n: usize, rows: usize, r: f64, h: f64) -> TriMesh {
        // closed cylinder along z with fan caps
        let mut pos = Vec::new();
        for j in 0..=rows {
            for i in 0..n {
                let a = std::f64::consts::TAU * i as f64 / n as f64;
                pos.push([r * a.cos(), r * a.sin(), -h / 2.0 + h * j as f64 / rows as f64]);
            }
        }
        let bot = pos.len() as u32;
        pos.push([0.0, 0.0, -h / 2.0]);
        let top = pos.len() as u32;
        pos.push([0.0, 0.0, h / 2.0]);
        let mut t = Vec::new();
        let id = |i: usize, j: usize| (j * n + i % n) as u32;
        for j in 0..rows {
            for i in 0..n {
                t.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                t.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        for i in 0..n {
            t.push([bot, id(i + 1, 0), id(i, 0)]);
            t.push([top, id(i, rows), id(i + 1, rows)]);
        }
        TriMesh::new(pos, t)
    }

    fn hoop(z: f64, r: f64, k: usize) -> Vec<V3> {
        (0..k).map(|i| {
            let a = std::f64::consts::TAU * (i as f64 + 0.37) / k as f64;
            [r * a.cos(), r * a.sin(), z]
        }).collect()
    }

    #[test]
    fn degenerate_paths_do_not_panic() {
        assert!(resample(&[], false, 0.1).is_empty());
        assert!(resample(&[], true, 0.1).is_empty());
        let one = GPath { id: String::new(), kind: PathKind::Flow, closed: false, weight: 1.0, pts: vec![[1.0, 2.0, 3.0]], tangents: Vec::new() };
        let pi = PathIndex::new(&one);
        assert_eq!(pi.at(0.0), [0.0; 3]);
        assert_eq!(smooth_tangent(&pi, false, [0.0; 3], 0.1), [1.0, 0.0, 0.0]);
        let two = GPath { pts: vec![[0.0; 3], [1.0, 0.0, 0.0]], ..one };
        let pi2 = PathIndex::new(&two);
        assert_eq!(pi2.at(f64::NAN), [0.0; 3]);
    }

    #[test]
    fn clip_closed_loop_gives_one_open_piece_on_the_plane() {
        let pl = Plane { axis: 0, offset: 0.0 };
        let pcs = clip_polyline(&hoop(0.0, 1.0, 16), true, &pl);
        assert_eq!(pcs.len(), 1);
        let (p, c) = &pcs[0];
        assert!(!c);
        assert_eq!(pl.d(p[0]), 0.0);
        assert_eq!(pl.d(*p.last().unwrap()), 0.0);
        assert!(p.iter().all(|&q| pl.d(q) >= 0.0));
    }

    #[test]
    fn cut_and_mirror_cylinder_is_mirror_identical() {
        let m = cyl(24, 6, 0.3, 1.0);
        let pl = Plane { axis: 0, offset: 0.0 };
        let h = cut_half(&m, &pl, 1e-12);
        assert!(h.positions.iter().all(|&p| pl.d(p) >= 0.0));
        assert!(!boundary_edges_tri(&h).is_empty());
        let full = mirror_weld(&PolyMesh::from_tri(&h), &pl);
        let c = full.check();
        assert_eq!(c.boundary_edges, 0, "{c:?}");
        assert_eq!(c.nonmanifold_edges, 0);
        let mc = mirror_check(&full, &pl, 1e-9);
        assert!(mc.identical, "{mc:?}");
    }

    #[test]
    fn exact_hoop_is_found_imprinted_and_checked() {
        let m = cyl(32, 10, 0.3, 1.0);
        let bvh = Bvh::from_mesh(&m);
        // a hoop between two rows (z = 0.03): no edge cycle sits on it before the imprint
        let g = Guides::from_json(&format!(r#"{{"version":1,"loops":[{{"id":"h","keep":"exact","points":{}}}]}}"#, serde_json::to_string(&hoop(0.03, 0.31, 12)).unwrap())).unwrap();
        let gp = GuideParams::default();
        let paths = prepare(&m, &bvh, &g, None, 0.1, &gp);
        assert_eq!(paths.len(), 1);
        // the quad grid of the same cylinder (sides quads, caps fans)
        let n = 32;
        let id = |i: usize, j: usize| (j * n + i % n) as u32;
        let mut faces: Vec<Vec<u32>> = Vec::new();
        for j in 0..10 {
            for i in 0..n {
                faces.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        for t in &m.triangles[2 * n * 10..] {
            faces.push(t.to_vec());
        }
        let mut pm = PolyMesh { positions: m.positions.clone(), faces };
        assert_eq!(pm.check().boundary_edges, 0);
        let tol = gp.check_tol_rel * m.bbox_diag();
        let adj = poly_adjacency(&pm);
        assert!(!line_exists(&pm, &adj, &paths[0], tol).0, "exists before imprint");
        let st = imprint(&mut pm, &paths, None, None, &gp);
        assert!(st[0].found && st[0].verts >= 16, "{st:?}");
        let adj = poly_adjacency(&pm);
        let (ex, verts, _) = line_exists(&pm, &adj, &paths[0], tol);
        assert!(ex && verts >= 16, "after imprint: {ex} {verts}");
        // a lock keeps it: every vertex of the cycle is locked to line 0
        let lk = Locks::new(&paths, None, 1e-9);
        assert!(lk.ids(&pm).iter().filter(|x| **x == Some(0)).count() >= 16);
    }

    #[test]
    fn extra_loops_are_offset_on_both_sides() {
        let m = cyl(32, 20, 0.3, 1.0);
        let bvh = Bvh::from_mesh(&m);
        let g = Guides::from_json(&format!(r#"{{"version":1,"loops":[{{"id":"h","keep":"exact","extra_loops":2,"points":{}}}]}}"#, serde_json::to_string(&hoop(0.0, 0.3, 12)).unwrap())).unwrap();
        let paths = prepare(&m, &bvh, &g, None, 0.1, &GuideParams::default());
        assert_eq!(paths.len(), 3);
        let zs: Vec<f64> = paths.iter().map(|p| p.pts.iter().map(|q| q[2]).sum::<f64>() / p.pts.len() as f64).collect();
        assert!(zs[0].abs() < 1e-6);
        assert!((zs[1].abs() - 0.1).abs() < 0.01 && (zs[2].abs() - 0.1).abs() < 0.01 && zs[1] * zs[2] < 0.0, "{zs:?}");
    }

    #[test]
    fn alignment_of_axial_stroke_on_grid_cylinder_is_zero() {
        let m = cyl(16, 8, 0.3, 1.0);
        // quads: pair the cylinder's triangles back into its grid
        let n = 16;
        let mut faces = Vec::new();
        let id = |i: usize, j: usize| (j * n + i % n) as u32;
        for j in 0..8 {
            for i in 0..n {
                faces.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        let pm = PolyMesh { positions: m.positions.clone(), faces };
        let (tm, map) = pm.triangulate_with_map();
        let line = GPath { id: "s".into(), kind: PathKind::Flow, closed: false, weight: 1.0, pts: (0..20).map(|k| [0.3 * (0.1f64).cos(), 0.3 * (0.1f64).sin(), -0.45 + 0.9 * k as f64 / 19.0]).collect(), tangents: vec![] };
        let a = alignment(&pm, &Bvh::from_mesh(&tm), &map, &line);
        assert!(a.mean_deg < 0.5, "{a:?}");
        let diag = GPath { pts: (0..20).map(|k| { let t = k as f64 / 19.0; let ang = 0.2 + 0.6 * t; [0.3 * ang.cos(), 0.3 * ang.sin(), -0.1 + 0.18 * t] }).collect(), ..line };
        let b = alignment(&pm, &Bvh::from_mesh(&tm), &map, &diag);
        assert!(b.mean_deg > 20.0, "{b:?}");
    }
    #[test]
    fn alignment_averages_faces_tied_on_a_shared_edge() {
        // a unit square (edges along the axes: error 0) and a quad with three collinear corners (0, 4, 5 on y = x;
        // error atan(5/6), about 39.8 deg) share the edge 0-1; the sample lies on that edge
        let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, -1.0, 0.0], [0.0, -1.0, 0.0], [6.0, 6.0, 0.0], [1.0, 1.0, 0.0]];
        let regular: Vec<u32> = vec![3, 2, 1, 0];
        let degenerate: Vec<u32> = vec![0, 1, 4, 5];
        let want = 0.5 * (5.0f64 / 6.0).atan().to_degrees();
        for faces in [vec![regular.clone(), degenerate.clone()], vec![degenerate, regular]] {
            let pm = PolyMesh { positions: positions.clone(), faces };
            let (tm, map) = pm.triangulate_with_map();
            let bvh = Bvh::from_mesh(&tm);
            for y in [0.0, 1e-17, -1e-17] {
                let line = GPath { id: "s".into(), kind: PathKind::Flow, closed: false, weight: 1.0, pts: vec![[0.5, y, 0.0]], tangents: vec![[1.0, 0.0, 0.0]] };
                let a = alignment(&pm, &bvh, &map, &line);
                assert_eq!(a.samples, 1);
                assert!((a.mean_deg - want).abs() < 1e-9, "y {y:e}: {} vs {want}; faces {:?}", a.mean_deg, pm.faces);
            }
        }
    }
    /// A closed quad sphere (cube sphere, n x n quads per side) with a deterministic jitter of `jit` x the quad edge.
    fn quad_sphere(n: usize, jit: f64) -> PolyMesh {
        let mut pos: Vec<V3> = Vec::new();
        let mut at: HashMap<[i64; 3], u32> = HashMap::new();
        let mut faces = Vec::new();
        let key = |p: V3| [(p[0] * 1e6).round() as i64, (p[1] * 1e6).round() as i64, (p[2] * 1e6).round() as i64];
        let axes: [(V3, V3, V3); 6] = [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
        ];
        for (c, u, v) in axes {
            let mut id = vec![vec![0u32; n + 1]; n + 1];
            for (i, row) in id.iter_mut().enumerate() {
                for (j, slot) in row.iter_mut().enumerate() {
                    let (a, b) = (-1.0 + 2.0 * i as f64 / n as f64, -1.0 + 2.0 * j as f64 / n as f64);
                    let p = add(c, add(scale(u, a), scale(v, b)));
                    let k = key(p);
                    *slot = *at.entry(k).or_insert_with(|| {
                        pos.push(p);
                        (pos.len() - 1) as u32
                    });
                }
            }
            for i in 0..n {
                for j in 0..n {
                    faces.push(vec![id[i][j], id[i + 1][j], id[i + 1][j + 1], id[i][j + 1]]);
                }
            }
        }
        let e = 2.0 / n as f64;
        let mut s: u64 = 0x9e3779b97f4a7c15;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for p in pos.iter_mut() {
            let q = normalize(*p);
            *p = [q[0] + jit * e * rnd(), q[1] + jit * e * rnd(), q[2] + jit * e * rnd()];
        }
        let mut pm = PolyMesh { positions: pos, faces };
        // outward winding
        if dot(pm.face_normal_raw(0), pm.face_centroid(0)) < 0.0 {
            for f in pm.faces.iter_mut() {
                f.reverse();
            }
        }
        pm
    }

    #[test]
    fn clip_positive_mirror_is_closed_and_manifold_where_keep_positive_was_not() {
        // V-FYMESHER-M4 MUST-1 (red first): the old snap + drop left holes (dropped straddling faces) and non-manifold
        // on-plane edges (two kept faces sharing an edge snapped onto the plane); the exact clip leaves neither
        let pm = quad_sphere(12, 0.35);
        assert_eq!(pm.check().boundary_edges, 0);
        assert_eq!(pm.check().nonmanifold_edges, 0);
        let (mut old_bad, mut new_bad) = (0, 0);
        for k in 0..40 {
            let pl = Plane { axis: 0, offset: -0.3 + 0.6 * k as f64 / 39.0 };
            let (h0, _) = keep_positive(&pm, &pl);
            let c0 = mirror_weld(&h0, &pl).check();
            if c0.boundary_edges + c0.nonmanifold_edges > 0 {
                old_bad += 1;
            }
            let (h1, st) = clip_positive(&pm, &pl, 0.03);
            assert!(h1.positions.iter().all(|&p| pl.d(p) >= 0.0));
            let mut full = mirror_weld(&h1, &pl);
            full.compact();
            let c1 = full.check();
            if c1.boundary_edges + c1.nonmanifold_edges + c1.inconsistent_edges > 0 {
                new_bad += 1;
                eprintln!("offset {} {c1:?} {st:?}", pl.offset);
            }
            assert!(mirror_check(&full, &pl, 1e-9).identical);
            assert!(h1.faces.iter().all(|f| f.len() == 3 || f.len() == 4));
        }
        assert!(old_bad > 0, "the regression case: keep_positive should fail somewhere on this sweep");
        assert_eq!(new_bad, 0);
    }

    #[test]
    fn clip_positive_unsnaps_an_on_plane_edge_with_two_faces() {
        // two quads of a strip whose shared edge sits within the snap distance of the plane, both with a corner on the
        // positive side and the rest near it: after a snap their shared edge would be an on-plane edge with two faces
        let e = 1e-3;
        let pos = vec![[1.0, 0.0, 0.0], [e, 1.0, 0.0], [1.0, 2.0, 0.0], [e, 0.0, 1.0], [-e, 1.0, 1.0], [e, 2.0, 1.0]];
        let pm = PolyMesh { positions: pos, faces: vec![vec![0, 1, 4, 3], vec![1, 2, 5, 4]] };
        let pl = Plane { axis: 0, offset: 0.0 };
        let (h0, _) = keep_positive(&pm, &pl);
        let mut cnt: HashMap<(u32, u32), usize> = HashMap::new();
        for f in &h0.faces {
            for i in 0..f.len() {
                let (a, b) = (f[i], f[(i + 1) % f.len()]);
                if pl.d(h0.positions[a as usize]) == 0.0 && pl.d(h0.positions[b as usize]) == 0.0 {
                    *cnt.entry(ekey(a, b)).or_default() += 1;
                }
            }
        }
        assert!(cnt.values().any(|&c| c >= 2), "old: shared on-plane edge {cnt:?}");
        let (h1, st) = clip_positive(&pm, &pl, 0.03);
        assert_eq!(st.plane_edges_shared, 0, "{st:?}");
        assert!(st.unsnapped > 0);
        assert_eq!(mirror_weld(&h1, &pl).check().nonmanifold_edges, 0);
    }

    #[test]
    fn repair_seam_pinch_moves_no_vertex_on_a_refused_merge() {
        // FYM-FIX261: a tiny triangle hung on a sheet's corner makes a pinch that one merge removes; a tetrahedron beside it
        // has a short edge whose merge is refused. The nudging collapse moved that vertex by 2.5 mean edges, unprojected
        let pos = vec![[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.99, -0.01, 0.0], [1.0, -0.01, 0.0], [4.0, 0.0, 0.0], [4.05, 0.0, 0.0], [4.0, 1.0, 0.0], [4.0, 0.0, 1.0]];
        let faces = vec![vec![0, 1, 2, 3], vec![0, 4, 5], vec![6, 8, 7], vec![6, 7, 9], vec![7, 8, 9], vec![8, 6, 9]];
        let half = PolyMesh { positions: pos, faces };
        let pl = Plane { axis: 0, offset: 0.0 };
        let full = mirror_weld(&half, &pl);
        assert_eq!(full.check().pinch_vertices, 2);
        let high = full.triangulate();
        let next = repair_seam_pinch(&full, &half, &pl, &Bvh::from_mesh(&high), &high).expect("the pinch is repaired");
        assert_eq!(next.check().pinch_vertices, 0);
        assert!(next.positions.iter().all(|p| full.positions.contains(p)), "a vertex moved: {:?}", next.positions);
    }
    #[test]
    fn split_poly_gives_quads_and_one_triangle() {
        let pos: Vec<V3> = (0..7).map(|k| { let a = std::f64::consts::TAU * k as f64 / 7.0; [a.cos(), a.sin(), 0.0] }).collect();
        let f: Vec<u32> = (0..7).collect();
        let parts = split_poly(&f, &pos, &|_, _| false);
        assert_eq!(parts.iter().map(|p| p.len()).collect::<Vec<_>>().iter().sum::<usize>(), 4 + 4 + 3);
        assert!(parts.iter().all(|p| p.len() == 3 || p.len() == 4));
    }
    #[test]
    fn line_exists_accepts_a_parameter_reversal_on_a_fold() {
        // V-FYMESHER-M4 MUST-2 (red first): a line that runs forward, back a little (offset e) and forward again (offset
        // 2e), as a projected line over a concave fold does; the strip's bottom row follows it within tol, but one step
        // of it reverses the parameter (its vertices sit on different branches). The strict forward rule rejected it.
        let e = 0.002;
        let line = GPath { id: "z".into(), kind: PathKind::Feature, closed: false, weight: 1.0, pts: vec![[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.9, e, 0.0], [2.0, 2.0 * e, 0.0]], tangents: vec![] };
        let xs = [(0.0, 0.0), (0.25, 0.0), (0.5, 0.0), (0.75, 0.0), (0.95, 2.0 * e), (1.05, 0.0), (1.25, 2.0 * e), (1.5, 2.0 * e), (1.75, 2.0 * e), (2.0, 2.0 * e)];
        let mut pos: Vec<V3> = xs.iter().map(|&(x, y)| [x, y, 0.0]).collect();
        pos.extend(xs.iter().map(|&(x, _)| [x, 1.0, 0.0]));
        let k = xs.len() as u32;
        let faces: Vec<Vec<u32>> = (0..k - 1).map(|i| vec![i, i + 1, k + i + 1, k + i]).collect();
        let pm = PolyMesh { positions: pos, faces };
        let adj = poly_adjacency(&pm);
        let (ex, verts, near) = line_exists(&pm, &adj, &line, 0.01);
        assert!(ex, "verts {verts} near {near}");
        assert_eq!(verts, 10);
        // a gap in the row (the middle vertex pulled off the line) still fails
        let mut pm2 = pm.clone();
        pm2.positions[5][1] = 0.1;
        assert!(!line_exists(&pm2, &poly_adjacency(&pm2), &line, 0.01).0);
    }

    #[test]
    fn line_exists_closed_needs_one_full_turn() {
        let m = cyl(16, 4, 0.3, 1.0);
        let n = 16;
        let id = |i: usize, j: usize| (j * n + i % n) as u32;
        let mut faces = Vec::new();
        for j in 0..4 {
            for i in 0..n {
                faces.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        let pm = PolyMesh { positions: m.positions.clone(), faces };
        let adj = poly_adjacency(&pm);
        let ring: Vec<V3> = (0..n).map(|i| m.positions[id(i, 2) as usize]).collect();
        let line = GPath { id: "r".into(), kind: PathKind::ExactLoop, closed: true, weight: 1.0, pts: ring.clone(), tangents: vec![] };
        let (ex, verts, _) = line_exists(&pm, &adj, &line, 1e-6);
        assert!(ex && verts == 16, "{ex} {verts}");
        // half the ring only (an open arc of the cylinder's row): no full turn
        let arc = GPath { pts: ring.iter().map(|p| [p[0], p[1], if p[1] >= 0.0 { p[2] } else { p[2] + 0.1 }]).collect(), ..line.clone() };
        assert!(!line_exists(&pm, &adj, &arc, 1e-6).0);
    }
    #[test]
    fn clip_positive_tents_an_exact_on_plane_edge_with_two_faces() {
        // the surface touches the plane from the positive side along an edge whose ends are exactly on it
        let pos = vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [1.0, 1.0, -1.0]];
        let pm = PolyMesh { positions: pos, faces: vec![vec![0, 1, 2, 3], vec![1, 0, 4, 5]] };
        let pl = Plane { axis: 0, offset: 0.0 };
        assert!(mirror_weld(&pm, &pl).check().nonmanifold_edges > 0, "red: the plain mirror is non-manifold");
        let (h, st) = clip_positive(&pm, &pl, 0.03);
        assert_eq!(st.plane_edges_tented, 1, "{st:?}");
        let c = mirror_weld(&h, &pl).check();
        assert_eq!(c.nonmanifold_edges, 0, "{c:?}");
        assert!(h.faces.iter().all(|f| f.len() == 3 || f.len() == 4));
    }
    #[test]
    fn clip_positive_tent_ids_do_not_depend_on_hash_order() {
        // FYM-T43 A1-2: with several tented edges the tent vertex ids were assigned in HashMap iteration order (a fresh
        // RandomState per map, so two calls in one process already differ). The result is canonical anyway (`compact()`
        // renumbers by first use in face order), and this pins it: three disjoint copies of the exact on-plane touch give
        // the same faces and positions on every call. Not red on the old code (checked): hardening, not a bug fix.
        let mut pos = Vec::new();
        let mut faces = Vec::new();
        for k in 0..3u32 {
            let y = 3.0 * k as f64;
            let b = pos.len() as u32;
            pos.extend([[0.0, y, 0.0], [0.0, y + 1.0, 0.0], [1.0, y + 1.0, 1.0], [1.0, y, 1.0], [1.0, y, -1.0], [1.0, y + 1.0, -1.0]]);
            faces.push(vec![b, b + 1, b + 2, b + 3]);
            faces.push(vec![b + 1, b, b + 4, b + 5]);
        }
        let pm = PolyMesh { positions: pos, faces };
        let pl = Plane { axis: 0, offset: 0.0 };
        let (first, st) = clip_positive(&pm, &pl, 0.03);
        assert_eq!(st.plane_edges_tented, 3, "{st:?}");
        for _ in 0..40 {
            let (again, _) = clip_positive(&pm, &pl, 0.03);
            assert_eq!(again.faces, first.faces);
            assert_eq!(again.positions, first.positions);
        }
    }
    #[test]
    fn alignment_uses_the_drawn_tangent_not_the_projection_noise() {
        // V-FYMESHER-M4 MUST-4 (red first): a straight stroke along x over a bumpy grid (bumps ~ the resample step);
        // its projected points wobble sideways, and finite differences of them read degrees of error on a grid whose
        // quads follow x exactly. The drawn line's tangent reads ~0.
        let n = 120;
        let (a, per) = (0.002, 0.025);
        let mut pos = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                let (x, y) = (i as f64 / n as f64, j as f64 / n as f64);
                pos.push([x, y, a * (std::f64::consts::TAU * (x + 0.7 * y) / per).sin() * (std::f64::consts::TAU * y / per).cos()]);
            }
        }
        let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        let mut faces = Vec::new();
        let mut tris = Vec::new();
        for j in 0..n {
            for i in 0..n {
                faces.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
                tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        let tm = TriMesh::new(pos.clone(), tris);
        let pm = PolyMesh { positions: pos, faces };
        let bvh = Bvh::from_mesh(&tm);
        let stroke: Vec<V3> = vec![[0.1, 0.503, 0.02], [0.9, 0.503, 0.02]];
        let g = Guides::from_json(&format!(r#"{{"version":1,"strokes":[{{"id":"s","kind":"flow","points":{}}}]}}"#, serde_json::to_string(&stroke).unwrap())).unwrap();
        let paths = prepare(&tm, &bvh, &g, None, 0.04, &GuideParams::default());
        let (ptm, map) = pm.triangulate_with_map();
        let pb = Bvh::from_mesh(&ptm);
        let with = alignment(&pm, &pb, &map, &paths[0]);
        let without = alignment(&pm, &pb, &map, &GPath { tangents: vec![], ..paths[0].clone() });
        assert!(without.mean_deg > 3.0, "red: finite differences of the projected points {without:?}");
        assert!(with.mean_deg < 1.5, "{with:?}");
    }
    /// Generated centered cube clipped at `x = 0` and mirrored: every undirected edge must appear twice with opposite
    /// directions and Euler characteristic `V - E + F == 2`.
    #[test]
    fn clip_debug_from_env() {
        let pos = vec![
            [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
        ];
        let faces = vec![
            vec![0, 3, 2, 1], vec![4, 5, 6, 7], vec![0, 1, 5, 4],
            vec![2, 3, 7, 6], vec![0, 4, 7, 3], vec![1, 2, 6, 5],
        ];
        let pm = PolyMesh { positions: pos, faces };
        let pl = Plane { axis: 0, offset: 0.0 };
        let (h, _st) = clip_positive(&pm, &pl, 0.03);
        let mut full = mirror_weld(&h, &pl);
        full.compact();
        let mut dir_cnt: HashMap<(u32, u32), Vec<(u32, u32)>> = HashMap::new();
        for f in &full.faces {
            for i in 0..f.len() {
                let (a, b) = (f[i], f[(i + 1) % f.len()]);
                dir_cnt.entry(ekey(a, b)).or_default().push((a, b));
            }
        }
        assert!(!full.faces.is_empty(), "mirrored cube must be non-empty");
        for (e, ds) in &dir_cnt {
            assert_eq!(ds.len(), 2, "edge {e:?} has {} incidences: {ds:?}", ds.len());
            assert_ne!(ds[0], ds[1], "edge {e:?} has same-direction incidences: {ds:?}");
            assert_eq!((ds[0].0, ds[0].1), (ds[1].1, ds[1].0), "edge {e:?} not opposite: {ds:?}");
        }
        let v = full.positions.len() as isize;
        let e = dir_cnt.len() as isize;
        let f = full.faces.len() as isize;
        assert_eq!(v - e + f, 2, "Euler V={v} E={e} F={f}");
    }

    #[test]
    fn crossing_vertex_lets_a_line_cross_an_imprinted_seam() {
        // FYMESHER-M4 rework-2 item 2 (red first): the shambler's neck crosses the mirror seam where the extraction
        // has no seam vertex near the neck line; the seam is imprinted first and its vertices block the neck's path
        // (only seam vertices within 0.6 mean edges of the neck may be shared), so the neck failed. Grid with columns
        // every 1 (x -4..4) and rows every 2 (y 0..10): the seam is the column x = 0, the neck runs at y = 5, half way
        // between two rows (1 from the nearest seam vertex > 0.6 x the mean edge 1.5).
        let (nx, ny) = (9u32, 6u32);
        let pos: Vec<V3> = (0..ny).flat_map(|j| (0..nx).map(move |i| [i as f64 - 4.0, 2.0 * j as f64, 0.0])).collect();
        let id = |i: u32, j: u32| j * nx + i;
        let faces: Vec<Vec<u32>> = (0..ny - 1).flat_map(|j| (0..nx - 1).map(move |i| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])).collect();
        let mut pm = PolyMesh { positions: pos, faces };
        let line = |id: &str, a: V3, b: V3| GPath { id: id.into(), kind: PathKind::Feature, closed: false, weight: 1.0, pts: (0..=32).map(|k| lerp(a, b, k as f64 / 32.0)).collect(), tangents: vec![] };
        let paths = vec![line("mirror_seam_0", [0.0, 0.0, 0.0], [0.0, 10.0, 0.0]), line("neck", [-4.0, 5.0, 0.0], [4.0, 5.0, 0.0])];
        let st = imprint(&mut pm, &paths, None, None, &GuideParams::default());
        if std::env::var("FYM_DEBUG_TEST").is_ok() {
            eprintln!("{st:?}\n{:?}\n{:?}", pm.positions, pm.faces);
        }
        assert!(st.iter().all(|s| s.found), "{st:?}");
        let adj = poly_adjacency(&pm);
        for g in &paths {
            let (ex, verts, near) = line_exists(&pm, &adj, g, 1e-9);
            assert!(ex, "{}: verts {verts} near {near}", g.id);
        }
        // the crossing is one vertex of both lines, at the crossing point
        assert!(pm.positions.iter().any(|p| dist(*p, [0.0, 5.0, 0.0]) < 1e-9));
    }


    #[test]
    fn lock_share_releases_the_lowest_priority_loop_first() {
        // FYMESHER-M4 rework-2 item 1: two hoops of length 2 pi 0.35 on a 2.75 m^2 barrel; at 124 triangles (62 vertices,
        // quad edge 0.21) they hold ~34 % of the vertices > 25 %: the lower-priority hoop goes; at 380 they fit
        let ring = |y: f64| -> Vec<V3> { (0..32).map(|i| { let a = std::f64::consts::TAU * i as f64 / 32.0; [0.35 * a.cos(), y, 0.35 * a.sin()] }).collect() };
        let gp = |id: &str, y: f64| GPath { id: id.into(), kind: PathKind::ExactLoop, closed: true, weight: 1.0, pts: ring(y), tangents: vec![] };
        let paths = vec![gp("hoop_low", -0.15), gp("hoop_high", 0.15)];
        let g = Guides::from_json(r#"{"version":1,"loops":[{"id":"hoop_low","points":[[0,0,0],[1,0,0],[1,1,0]],"keep":"exact","priority":1},{"id":"hoop_high","points":[[0,0,0],[1,0,0],[1,1,0]],"keep":"exact","priority":0}]}"#).unwrap();
        let p = GuideParams::default();
        let (rel, before, after) = released_at(&paths, &g, 2, 124, 2.75, &[], &p);
        assert_eq!(rel, vec!["hoop_high".to_string()]);
        assert!(before > 0.25 && after <= 0.25, "{before} {after}");
        let (rel, _, _) = released_at(&paths, &g, 1, 380, 2.75, &[], &p);
        assert!(rel.is_empty());
        // a release on a finer LOD stays
        let (rel, _, _) = released_at(&paths, &g, 2, 380, 2.75, &["hoop_low".to_string()], &p);
        assert_eq!(rel, vec!["hoop_low".to_string()]);
    }


    #[test]
    fn a_line_along_the_mirror_plane_does_not_cross_its_seam() {
        // rework-2 item 2 regression (Blender smoke preview): a feature stroke lying in the mirror plane counted every
        // point as a crossing and took the vertices the exact loop needed; only a change of side is a crossing
        let mk = |id: &str, pts: Vec<V3>, closed: bool| GPath { id: id.into(), kind: PathKind::Feature, closed, weight: 1.0, pts, tangents: vec![] };
        let seam = mk("mirror_seam_0", (0..=20).map(|k| [0.0, 0.3, -0.5 + k as f64 / 20.0]).collect(), false);
        let si = PathIndex::new(&seam);
        let along = mk("s", (0..=10).map(|k| [0.0, 0.3, -0.2 + 0.02 * k as f64]).collect(), false);
        assert!(line_crossings(&seam, &si, &along, 0.05).is_empty());
        let across = mk("l", (0..=10).map(|k| [-0.1 + 0.02 * k as f64 + 0.005, 0.3, 0.1]).collect(), false);
        let c = line_crossings(&seam, &si, &across, 0.05);
        assert_eq!(c.len(), 1, "{c:?}");
        assert!(c[0][0] == 0.0 && (c[0][2] - 0.1).abs() < 1e-12);
    }

    #[test]
    fn graph_path_on_a_zero_edge_mesh_gives_none_without_an_anchor_blowup() {
        // POLISH20: every vertex coincident -> mean edge floored at 1e-12 -> the anchor count pi.len / (3 h) was ~3e11
        // (a multi-TB allocation abort); the anchors are now capped by the vertex count
        let pos: Vec<V3> = vec![[0.0, 0.0, 0.0]; 3];
        let adj: Vec<Vec<u32>> = vec![vec![1, 2], vec![0, 2], vec![0, 1]];
        let path = GPath { id: "l".into(), kind: PathKind::ExactLoop, closed: false, weight: 1.0, pts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], tangents: vec![] };
        let pi = PathIndex::new(&path);
        assert!(graph_path(&pos, &adj, &path, &pi, 1e-12, 1.0).is_none());
        let closed = GPath { closed: true, pts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], ..path };
        let pic = PathIndex::new(&closed);
        assert!(graph_path(&pos, &adj, &closed, &pic, 1e-12, 1.0).is_none());
    }

    #[test]
    fn square_feature_stroke_on_flat_cap_gets_corner_vertices() {
        // A flat quad cap (grid spacing 0.1) with a closed square feature stroke whose 4 corners fall inside quads
        // (off-center so the nearest vertex to each corner is unique). Without corner placement, imprint cuts the
        // corners with diagonal edges and guide-check (`check`) reports the forced stroke as missing (`exists: false`).
        let n = 10usize;
        let step = 0.1;
        let pos: Vec<V3> = (0..=n).flat_map(|j| (0..=n).map(move |i| [-0.5 + i as f64 * step, -0.5 + j as f64 * step, 0.5])).collect();
        let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        let faces: Vec<Vec<u32>> = (0..n).flat_map(|j| (0..n).map(move |i| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])).collect();
        let mut pm = PolyMesh { positions: pos, faces };
        let surf = pm.triangulate();
        let bvh = Bvh::from_mesh(&surf);
        let corners: [V3; 4] = [[0.24, 0.01, 0.5], [0.01, 0.24, 0.5], [-0.24, -0.01, 0.5], [-0.01, -0.24, 0.5]];
        let g = Guides::from_json(&format!(
            r#"{{"version":1,"strokes":[{{"id":"sq","kind":"feature","closed":true,"points":{}}}],"features":{{"force":["sq"]}}}}"#,
            serde_json::to_string(&corners).unwrap()
        ))
        .unwrap();
        let gp = GuideParams::default();
        let paths = prepare(&surf, &bvh, &g, None, step, &gp);
        let st = imprint(&mut pm, &paths, None, None, &gp);
        assert!(st[0].found, "{st:?}");
        let gc = check(&pm, &g, &surf, surf.bbox_diag(), step, &gp);
        let fc = &gc.feature_strokes[0];
        assert!(fc.exists, "expected forced square stroke to exist: {fc:?}");
        for c in &corners {
            let d = pm.positions.iter().map(|p| dist(*p, *c)).fold(f64::INFINITY, f64::min);
            assert!(d < 1e-6, "corner {c:?} has nearest vertex at distance {d}");
        }
        assert_eq!(pm.check().nonmanifold_edges, 0);
        assert_eq!(pm.check().degenerate_faces, 0);
    }

    #[test]
    fn circle_feature_stroke_has_no_sharp_corners() {
        let circle = |k: usize| -> GPath {
            let pts: Vec<V3> = (0..k).map(|i| {
                let a = std::f64::consts::TAU * i as f64 / k as f64;
                [0.3 * a.cos(), 0.3 * a.sin(), 0.5]
            }).collect();
            GPath { id: "c".into(), kind: PathKind::Feature, closed: true, weight: 1.0, pts, tangents: vec![] }
        };
        assert!(sharp_corners(&circle(48)).is_empty());
        assert!(sharp_corners(&circle(12)).is_empty());
        assert!(sharp_corners(&circle(8)).is_empty());
        assert_eq!(sharp_corners(&circle(7)).len(), 7);
        assert_eq!(sharp_corners(&circle(4)).len(), 4);
    }

    #[test]
    fn mirror_weld_drops_on_plane_triangle_next_to_quad_strip() {
        let pl = Plane { axis: 0, offset: 0.0 };
        // Case 1: quad strip along x=0 with an attached triangle lying wholly on x=0 sharing one edge.
        let pm1 = PolyMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 2.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [1.0, 2.0, 0.0],
                [0.0, 0.5, 1.0],
            ],
            faces: vec![vec![0, 3, 4, 1], vec![1, 4, 5, 2], vec![0, 1, 6]],
        };
        let full1 = mirror_weld(&pm1, &pl);
        let c1 = full1.check();
        assert_eq!(c1.nonmanifold_edges, 0, "case 1: {c1:?}");
        assert_eq!(c1.inconsistent_edges, 0, "case 1: {c1:?}");
        assert_eq!(full1.positions.len(), 9, "plane vertices shared once, unused tip compacted");
        assert_eq!(full1.positions.iter().filter(|p| p[0] == 0.0).count(), 3);
        assert!(mirror_check(&full1, &pl, 1e-9).identical);

        // Case 2: on-plane triangle whose three vertices are all shared with the quad strip (as f[198] on cyl.obj).
        let pm2 = PolyMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.2],
                [0.0, 2.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.2],
                [1.0, 2.0, 0.0],
            ],
            faces: vec![vec![0, 3, 4, 1], vec![1, 4, 5, 2], vec![0, 1, 2]],
        };
        let full2 = mirror_weld(&pm2, &pl);
        let c2 = full2.check();
        assert_eq!(c2.nonmanifold_edges, 0, "case 2: {c2:?}");
        assert_eq!(c2.inconsistent_edges, 0, "case 2: {c2:?}");
        assert_eq!(full2.positions.len(), 9);
        assert_eq!(full2.positions.iter().filter(|p| p[0] == 0.0).count(), 3);
        assert!(mirror_check(&full2, &pl, 1e-9).identical);
    }

    #[test]
    fn prepare_half_clips_closed_circle_before_projecting() {
        let m = cyl(48, 24, 0.3, 1.0);
        let pl = Plane { axis: 0, offset: 0.0 };
        let half = cut_half(&m, &pl, 1e-9 * m.bbox_diag());
        let hbvh = Bvh::from_mesh(&half);
        let g = Guides::from_json(&format!(
            r#"{{"version":1,"strokes":[{{"id":"s_rim_top","kind":"feature","closed":true,"points":{}}}],"features":{{"force":["s_rim_top"]}}}}"#,
            serde_json::to_string(&hoop(0.5, 0.3, 48)).unwrap()
        ))
        .unwrap();
        let paths = prepare(&half, &hbvh, &g, Some(pl), 0.07, &GuideParams::default());
        assert_eq!(paths.len(), 1, "{paths:?}");
        let p = &paths[0];
        assert!(!p.closed, "expected open arc in half mode, got closed path ({} pts)", p.pts.len());
        assert!(p.pts.len() >= 3);
        assert_eq!(pl.d(p.pts[0]), 0.0, "start point not on plane: {:?}", p.pts[0]);
        assert_eq!(pl.d(*p.pts.last().unwrap()), 0.0, "end point not on plane: {:?}", p.pts.last());
        assert!(p.pts[1..p.pts.len() - 1].iter().all(|&q| pl.d(q) > 0.0), "interior point landed on fake plane chord: {:?}", p.pts);
        assert!(p.pts.iter().all(|&q| ((q[0] * q[0] + q[1] * q[1]).sqrt() - 0.3).abs() < 5e-3), "point off rim radius: {:?}", p.pts);
    }

}
