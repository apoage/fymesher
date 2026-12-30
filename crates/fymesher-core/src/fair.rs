//! S1b defect fairing (M2 rework-1, V-FYMESHER-M2 MUST (M1)): removes folded slits (an interior edge whose two faces
//! fold back on each other, dihedral > `fold_deg`) and cone points (|angle defect| > `cone_deg` at a vertex that is not
//! a feature corner) that the voxel seal leaves in a cleaned HIGH and that a crease-locked QEM carries into the working
//! copy. Every cone puts a field singularity of index ~K / 2 pi on any cross field (docs/STATUS.md §M2.4), and a fold
//! is a cone pair, so the field stage needs a surface without them.
//!
//! Method (local membrane fairing; uniform-weight umbrella operator as in Taubin 1995 PAPERS, used here only as the
//! smoothing step, applied to a region): find the defect vertices, dilate them by `ring` vertex rings, and move every
//! free region vertex toward the mean of its 1-ring (`iters` Jacobi steps of weight `lambda`); vertices on clean
//! feature chains move only along their chain (the mean of their two chain neighbours), chain corners / ends and
//! boundary vertices stay fixed. Repeat with a ring one wider until no defect is left or `rounds` run out. Vertices
//! outside every region are never moved (bit-identical).

use crate::edges::EdgeTable;
use crate::features::{FeatureSet, VertexKind};
use crate::math::*;
use crate::mesh::TriMesh;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FairParams {
    /// An interior edge is a fold when the angle between its two face normals exceeds this (degrees).
    pub fold_deg: f64,
    /// A vertex is a cone when |2 pi - angle sum| exceeds this (degrees); feature corners are exempt.
    pub cone_deg: f64,
    /// Fairing rounds (each one re-detects the defects and widens the region by one ring).
    pub rounds: usize,
    /// Region = defect vertices dilated by `ring0 + round` rings, capped at `ring_max`.
    pub ring0: usize,
    pub ring_max: usize,
    /// Jacobi umbrella steps per round, and the step weight.
    pub iters: usize,
    pub lambda: f64,
    /// Chain corners: vertices of chain degree != 2, plus (when > 0) degree-2 chain vertices whose chain turns by more
    /// than this. 0 = degree only (a voxel zig-zag turns by > 35 deg at many vertices; those are not corners).
    pub corner_turn_deg: f64,
    /// Keep a round only when it lowers folds + cones (else undo it and widen the region).
    pub monotone: bool,
    /// After the smoothing rounds: replace each defect left (a thin fin or groove the membrane cannot open) by a
    /// cap: the faces within r rings (r = 1..ring_max) of the defect, when they form a disk without a corner inside,
    /// are deleted and the hole is fanned to a new vertex at the loop's centroid (then the cap, its loop and one ring
    /// are smoothed); kept only when the score (`fold_weight`) falls. At most this many caps (0 = off).
    pub refill_max: usize,
    /// Acceptance score = fold_weight x folds + cones (a fold is never traded for a cone: the field gate needs 0 folds
    /// everywhere, cones only off the features).
    pub fold_weight: f64,
    /// A face whose smallest angle is below this (degrees) is a sliver; a step that adds a sliver is never kept (a
    /// fairing step never trades a fold or a cone for a near-degenerate face (the field's dual-edge weight 3 l^2 / 2 (A_f + A_g) blows up).
    pub sliver_deg: f64,
    /// ... or whose area is below this fraction of the mean face area (a membrane can shrink a small patch to a point
    /// whose vertices then coincide in the f32 GLB).
    pub sliver_area_rel: f64,
    /// rework-2 (V-FYMESHER-M2.2 MUST (M2)): no vertex may end more than this from where the fairing found it (mesh
    /// units; every smoothing step is clamped to the ball, a cap whose new surface lies farther than this from any
    /// replaced vertex is refused). 0 = no bound (rework-1: a cap carved a 39.4 mm bite into the barrel's bottom rim).
    pub max_shift: f64,
    /// rework-2: cap radius bound (rings; 0 = `ring_max`).
    pub cap_ring_max: usize,
    /// rework-2: a cap never swallows a clean-chain vertex (only its loop may lie on a chain): no cap scars across a
    /// crease.
    pub cap_protect_chains: bool,
}

impl Default for FairParams {
    fn default() -> Self {
        FairParams { fold_deg: 150.0, cone_deg: 60.0, rounds: 60, ring0: 1, ring_max: 8, iters: 20, lambda: 0.5, corner_turn_deg: 0.0, monotone: true, refill_max: 200, fold_weight: 1000.0, sliver_deg: 1.0, sliver_area_rel: 1e-3,
            max_shift: 0.0, cap_ring_max: 0, cap_protect_chains: false }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct FairStats {
    pub folds_before: usize,
    pub cones_before: usize,
    pub folds_after: usize,
    pub cones_after: usize,
    pub slivers_before: usize,
    pub slivers_after: usize,
    pub rounds: usize,
    pub moved_vertices: usize,
    pub protected_corners: usize,
    pub refills: usize,
    pub refill_faces_removed: usize,
    /// Cap attempts refused: region not a disk / loop on a mesh boundary / a corner inside / non-manifold / no gain.
    pub refill_refused: [usize; 5],
    /// rework-2: caps refused by `max_shift` / by `cap_protect_chains`; steps clamped by `max_shift`.
    pub refill_refused_shift: usize,
    pub refill_refused_chain: usize,
    pub clamped_steps: usize,
    pub max_vertex_shift: f64,
    /// Seconds spent in the smoothing rounds (the rest of `seconds` is the caps).
    pub seconds_smooth: f64,
    pub seconds: f64,
}

/// Angle defect (radians, 2 pi - angle sum; 0 on boundary and unreferenced vertices) per vertex.
pub fn angle_defects(m: &TriMesh, et: &EdgeTable) -> Vec<f64> {
    let mut sum = vec![0.0f64; m.n_verts()];
    for t in &m.triangles {
        for k in 0..3 {
            let (a, b, c) = (m.positions[t[k] as usize], m.positions[t[(k + 1) % 3] as usize], m.positions[t[(k + 2) % 3] as usize]);
            let (u, w) = (sub(b, a), sub(c, a));
            let d = norm(u) * norm(w);
            if d > 0.0 {
                sum[t[k] as usize] += (dot(u, w) / d).clamp(-1.0, 1.0).acos();
            }
        }
    }
    let mut used = vec![false; m.n_verts()];
    for t in &m.triangles {
        for &v in t {
            used[v as usize] = true;
        }
    }
    // unreferenced vertices (a cap's replaced interior before compaction) have no defect
    let mut k: Vec<f64> = sum.iter().zip(&used).map(|(s, &u)| if u { std::f64::consts::TAU - s } else { 0.0 }).collect();
    for e in 0..et.len() {
        if et.incidences(e).len() != 2 {
            let (a, b) = crate::edges::unkey(et.keys[e]);
            k[a as usize] = 0.0;
            k[b as usize] = 0.0;
        }
    }
    k
}

/// Fold edges (vertex pairs) and cone vertices; `corner[v]` exempts a vertex from the cone test.
pub fn defects(m: &TriMesh, et: &EdgeTable, fold_deg: f64, cone_deg: f64, corner: &[bool]) -> (Vec<(u32, u32)>, Vec<u32>) {
    let cos_fold = fold_deg.to_radians().cos();
    let mut folds = Vec::new();
    for e in 0..et.len() {
        let inc = et.incidences(e);
        if inc.len() != 2 {
            continue;
        }
        let (n0, n1) = (m.face_normal((inc[0] >> 2) as usize), m.face_normal((inc[1] >> 2) as usize));
        if dot(n0, n1) < cos_fold {
            folds.push(crate::edges::unkey(et.keys[e]));
        }
    }
    let kd = angle_defects(m, et);
    let cone = cone_deg.to_radians();
    let cones = (0..m.n_verts() as u32).filter(|&v| !corner[v as usize] && kd[v as usize].abs() > cone).collect();
    (folds, cones)
}

/// Sliver faces (smallest angle below `sliver_deg`, or area below `area_rel` x the mean face area), each as its
/// longest edge.
pub fn slivers(m: &TriMesh, sliver_deg: f64, area_rel: f64) -> Vec<(u32, u32)> {
    if sliver_deg <= 0.0 && area_rel <= 0.0 {
        return Vec::new();
    }
    let c = sliver_deg.to_radians().cos();
    let amin = area_rel * m.area() / m.n_faces().max(1) as f64;
    let mut out = Vec::new();
    for t in &m.triangles {
        let (p0, p1, p2) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
        // rework-2: a face that is degenerate once saved as f32 is a sliver too (MUST (M1): no step or cap may make one)
        let mut thin = 0.5 * norm(tri_normal_raw(p0, p1, p2)) < amin || f32_area([p0, p1, p2]) == 0.0;
        let mut best = (0.0, (t[0], t[1]));
        for k in 0..3 {
            let (a, b, cc) = (m.positions[t[k] as usize], m.positions[t[(k + 1) % 3] as usize], m.positions[t[(k + 2) % 3] as usize]);
            let (u, w) = (sub(b, a), sub(cc, a));
            let d = norm(u) * norm(w);
            if d == 0.0 || (sliver_deg > 0.0 && dot(u, w) / d > c) {
                thin = true;
            }
            let l = norm2(sub(b, a));
            if l >= best.0 {
                best = (l, (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3])));
            }
        }
        if thin {
            out.push(best.1);
        }
    }
    out
}

/// Area of a triangle after rounding its corners to f32 (the GLB's precision).
pub fn f32_area(p: [V3; 3]) -> f64 {
    let r = |q: V3| [q[0] as f32 as f64, q[1] as f32 as f64, q[2] as f32 as f64];
    0.5 * norm(tri_normal_raw(r(p[0]), r(p[1]), r(p[2])))
}

/// rework-2 (V-FYMESHER-M2.2 MUST (M1)): drop connected components (faces sharing vertices) with at most `max_faces`
/// faces (voxel-seal confetti: the crate's 4-face tetrahedron that the fairing shrank to one f32 point). Unreferenced
/// vertices are removed (indices change when anything is dropped). Returns the faces dropped.
pub fn drop_confetti(m: &mut TriMesh, max_faces: usize) -> usize {
    if max_faces == 0 || m.n_faces() == 0 {
        return 0;
    }
    let mut d = crate::edges::Dsu::new(m.n_verts());
    for t in &m.triangles {
        d.union(t[0], t[1]);
        d.union(t[1], t[2]);
    }
    let mut cnt: std::collections::HashMap<u32, usize> = Default::default();
    for t in &m.triangles {
        *cnt.entry(d.find(t[0])).or_default() += 1;
    }
    let n0 = m.n_faces();
    let keep: Vec<[u32; 3]> = m.triangles.iter().copied().filter(|t| cnt[&d.find(t[0])] > max_faces).collect();
    if keep.len() == n0 {
        return 0;
    }
    m.triangles = keep;
    m.remove_unreferenced();
    n0 - m.n_faces()
}

fn dbg_zero(m: &TriMesh, tag: &str) {
    if std::env::var("FYM_DEBUG").is_ok() {
        let z = (0..m.n_faces()).filter(|&f| m.face_area(f) == 0.0).count();
        eprintln!("[fair] {tag}: zero-area faces {z}");
    }
}

/// Smallest interior angle of a triangle (degrees; 0 for a degenerate one).
pub fn min_angle_deg(p: [V3; 3]) -> f64 {
    let mut best = 180.0f64;
    for k in 0..3 {
        let (u, w) = (sub(p[(k + 1) % 3], p[k]), sub(p[(k + 2) % 3], p[k]));
        let d = norm(u) * norm(w);
        if d == 0.0 {
            return 0.0;
        }
        best = best.min((dot(u, w) / d).clamp(-1.0, 1.0).acos().to_degrees());
    }
    best
}

/// Edge flips that raise the smaller of the two faces' minimum angles where one of them is a sliver (an obtuse
/// "cap" triangle has no short edge to collapse). A flip is skipped when the new diagonal exists, a new face is
/// folded against the other (dihedral > fold_deg) or flips its normal against the old pair's. Returns the flips.
pub fn flip_slivers(m: &mut TriMesh, sliver_deg: f64, fold_deg: f64, passes: usize) -> usize {
    let mut flips = 0;
    let cos_fold = fold_deg.to_radians().cos();
    for _ in 0..passes {
        let et = EdgeTable::build(&m.triangles);
        let mut done = vec![false; m.n_faces()];
        let mut any = false;
        let mut exists: std::collections::HashSet<(u32, u32)> = et.keys.iter().map(|&k| crate::edges::unkey(k)).collect();
        for e in 0..et.len() {
            let inc = et.incidences(e);
            if inc.len() != 2 {
                continue;
            }
            let (f, g) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
            if done[f] || done[g] {
                continue;
            }
            let tri = |t: [u32; 3]| [m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]];
            let (tf, tg) = (m.triangles[f], m.triangles[g]);
            let old = min_angle_deg(tri(tf)).min(min_angle_deg(tri(tg)));
            if old >= sliver_deg {
                continue;
            }
            // f = (a, b, c) with edge a -> b; g holds b -> a with opposite vertex d
            let (a, b) = crate::edges::unkey(et.keys[e]);
            let kf = (0..3).find(|&k| (tf[k], tf[(k + 1) % 3]) == (a, b) || (tf[k], tf[(k + 1) % 3]) == (b, a)).unwrap();
            let (fa, fb, c) = (tf[kf], tf[(kf + 1) % 3], tf[(kf + 2) % 3]);
            let Some(d) = tg.iter().copied().find(|&x| x != fa && x != fb) else { continue };
            if c == d || exists.contains(&(c.min(d), c.max(d))) {
                continue;
            }
            let (n1, n2) = ([fa, d, c], [d, fb, c]);
            let new = min_angle_deg(tri(n1)).min(min_angle_deg(tri(n2)));
            if new <= old {
                continue;
            }
            let nn1 = normalize(tri_normal_raw(tri(n1)[0], tri(n1)[1], tri(n1)[2]));
            let nn2 = normalize(tri_normal_raw(tri(n2)[0], tri(n2)[1], tri(n2)[2]));
            let no = normalize(add(tri_normal_raw(tri(tf)[0], tri(tf)[1], tri(tf)[2]), tri_normal_raw(tri(tg)[0], tri(tg)[1], tri(tg)[2])));
            if dot(nn1, nn2) < cos_fold || dot(nn1, no) <= 0.0 || dot(nn2, no) <= 0.0 {
                continue;
            }
            m.triangles[f] = n1;
            m.triangles[g] = n2;
            exists.remove(&(a, b));
            exists.insert((c.min(d), c.max(d)));
            done[f] = true;
            done[g] = true;
            flips += 1;
            any = true;
        }
        if !any {
            break;
        }
    }
    flips
}

/// rework-2 (V-FYMESHER-M2.2 MUST (M2): fold removal that moves no vertex): flip a fold edge (dihedral > `fold_deg`)
/// when the flipped pair is unfolded (its own dihedral <= `fold_deg`), neither new face is a sliver (min angle >=
/// `sliver_deg`, f32 area > 0) and none of the four outer edges becomes a fold. A thin folded chime strip at the quad
/// scale is often two triangles laid over each other the wrong way round: the flip opens it with zero deviation.
/// Returns the flips.
pub fn flip_folds(m: &mut TriMesh, fold_deg: f64, sliver_deg: f64, passes: usize) -> usize {
    let cos_fold = fold_deg.to_radians().cos();
    let mut flips = 0;
    for _ in 0..passes {
        let et = EdgeTable::build(&m.triangles);
        let mut done = vec![false; m.n_faces()];
        let mut any = false;
        let mut exists: std::collections::HashSet<(u32, u32)> = et.keys.iter().map(|&k| crate::edges::unkey(k)).collect();
        let tri = |m: &TriMesh, t: [u32; 3]| [m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]];
        let nrm = |p: [V3; 3]| normalize(tri_normal_raw(p[0], p[1], p[2]));
        for e in 0..et.len() {
            let inc = et.incidences(e);
            if inc.len() != 2 {
                continue;
            }
            let (f, g) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
            if done[f] || done[g] {
                continue;
            }
            let (tf, tg) = (m.triangles[f], m.triangles[g]);
            if dot(nrm(tri(m, tf)), nrm(tri(m, tg))) >= cos_fold {
                continue;
            }
            let (a, b) = crate::edges::unkey(et.keys[e]);
            let kf = (0..3).find(|&k| (tf[k], tf[(k + 1) % 3]) == (a, b) || (tf[k], tf[(k + 1) % 3]) == (b, a)).unwrap();
            let (fa, fb, c) = (tf[kf], tf[(kf + 1) % 3], tf[(kf + 2) % 3]);
            let Some(d) = tg.iter().copied().find(|&x| x != fa && x != fb) else { continue };
            if c == d || exists.contains(&(c.min(d), c.max(d))) {
                continue;
            }
            let (n1, n2) = ([fa, d, c], [d, fb, c]);
            let (p1, p2) = (tri(m, n1), tri(m, n2));
            if min_angle_deg(p1) < sliver_deg || min_angle_deg(p2) < sliver_deg || f32_area(p1) == 0.0 || f32_area(p2) == 0.0 {
                continue;
            }
            let (u1, u2) = (nrm(p1), nrm(p2));
            if dot(u1, u2) < cos_fold {
                continue;
            }
            // the four outer edges against their outer faces
            let outer_ok = [(fa, c, u1), (d, fa, u1), (fb, d, u2), (c, fb, u2)].iter().all(|&(x, y, un)| {
                let Some(oe) = et.find(x, y) else { return true };
                et.incidences(oe).iter().map(|&i| (i >> 2) as usize).filter(|&h| h != f && h != g).all(|h| dot(un, nrm(tri(m, m.triangles[h]))) >= cos_fold)
            });
            if !outer_ok {
                continue;
            }
            m.triangles[f] = n1;
            m.triangles[g] = n2;
            exists.remove(&(a, b));
            exists.insert((c.min(d), c.max(d)));
            done[f] = true;
            done[g] = true;
            flips += 1;
            any = true;
        }
        if !any {
            break;
        }
    }
    flips
}

/// rework-2 (V-FYMESHER-M2.2 MUST (M2)): remove pits and spikes made by a valence-3 vertex (its three faces folded
/// against each other: dihedral > `fold_deg` on any of its edges, or |angle defect| > `cone_deg`): the three faces become
/// the one triangle of its outer ring. No other vertex moves; refused when the vertex lies farther than `max_dev` from
/// the new triangle, the triangle exists already, is a sliver (min angle < `sliver_deg` or f32 area 0) or folds against
/// an outer neighbour. Unreferenced vertices are dropped (indices change when any is removed). Returns the removals.
pub fn remove_valence3_defects(m: &mut TriMesh, fold_deg: f64, cone_deg: f64, sliver_deg: f64, max_dev: f64) -> usize {
    let cos_fold = fold_deg.to_radians().cos();
    let mut removed = 0;
    for _ in 0..4 {
        let et = EdgeTable::build(&m.triangles);
        let kd = angle_defects(m, &et);
        let nv = m.n_verts();
        let mut vt: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for (f, t) in m.triangles.iter().enumerate() {
            for &v in t {
                vt[v as usize].push(f as u32);
            }
        }
        let faces: std::collections::HashSet<[u32; 3]> = m.triangles.iter().map(|t| { let mut s = *t; s.sort_unstable(); s }).collect();
        let nrm = |m: &TriMesh, t: [u32; 3]| normalize(tri_normal_raw(m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]));
        let mut dead = vec![false; m.n_faces()];
        let mut touched = vec![false; nv];
        let mut add: Vec<[u32; 3]> = Vec::new();
        let mut any = false;
        for v in 0..nv {
            if vt[v].len() != 3 || touched[v] || vt[v].iter().any(|&f| dead[f as usize]) {
                continue;
            }
            // the fan (v, x, y) per face; it must close: x1 -> y1 = x2 -> y2 = x3 -> y3 = x1
            let mut fan: Vec<(u32, u32)> = vt[v].iter().map(|&f| {
                let t = m.triangles[f as usize];
                let k = t.iter().position(|&x| x == v as u32).unwrap();
                (t[(k + 1) % 3], t[(k + 2) % 3])
            }).collect();
            let (x1, y1) = fan[0];
            let Some(i2) = fan.iter().position(|&(x, _)| x == y1) else { continue };
            let (_, y2) = fan[i2];
            let Some(i3) = fan.iter().position(|&(x, _)| x == y2) else { continue };
            if fan[i3].1 != x1 || i2 == 0 || i3 == 0 || i2 == i3 {
                continue;
            }
            fan.clear();
            let tri = [x1, y1, y2];
            if touched[x1 as usize] || touched[y1 as usize] || touched[y2 as usize] {
                continue;
            }
            let fold = vt[v].iter().any(|&f| vt[v].iter().any(|&g| f < g && dot(nrm(m, m.triangles[f as usize]), nrm(m, m.triangles[g as usize])) < cos_fold));
            if !fold && kd[v].abs() <= cone_deg.to_radians() {
                continue;
            }
            let mut key = tri;
            key.sort_unstable();
            if faces.contains(&key) {
                continue;
            }
            let pts = [m.positions[x1 as usize], m.positions[y1 as usize], m.positions[y2 as usize]];
            if min_angle_deg(pts) < sliver_deg || f32_area(pts) == 0.0 || point_tri_dist(m.positions[v], pts) > max_dev {
                continue;
            }
            let un = nrm(m, tri);
            // outer neighbours across the three outer edges
            let outer_ok = [(x1, y1), (y1, y2), (y2, x1)].iter().all(|&(a, b)| {
                let Some(e) = et.find(a, b) else { return false };
                et.incidences(e).iter().map(|&i| (i >> 2) as usize).filter(|h| !vt[v].contains(&(*h as u32))).all(|h| dot(un, nrm(m, m.triangles[h])) >= cos_fold)
            });
            if !outer_ok {
                continue;
            }
            for &f in &vt[v] {
                dead[f as usize] = true;
            }
            for x in [v as u32, x1, y1, y2] {
                touched[x as usize] = true;
            }
            add.push(tri);
            removed += 1;
            any = true;
        }
        if !any {
            break;
        }
        let mut tris: Vec<[u32; 3]> = m.triangles.iter().enumerate().filter(|(f, _)| !dead[*f]).map(|(_, t)| *t).collect();
        tris.extend(add);
        m.triangles = tris;
        m.remove_unreferenced();
    }
    removed
}

/// Folds + slivers and cones. A sliver is listed among the folds with its pair reversed (a > b; fold pairs are sorted,
/// a < b), so the score can tell them apart: `score`.
fn defects_s(m: &TriMesh, et: &EdgeTable, p: &FairParams, corner: &[bool]) -> (Vec<(u32, u32)>, Vec<u32>) {
    let (mut f, c) = defects(m, et, p.fold_deg, p.cone_deg, corner);
    f.extend(slivers(m, p.sliver_deg, p.sliver_area_rel).into_iter().map(|(a, b)| (b.max(a), a.min(b))));
    (f, c)
}

/// Acceptance score: a new sliver outweighs any number of folds, a fold `fold_weight` cones.
fn score(p: &FairParams, folds: usize, slivers: usize, cones: usize) -> f64 {
    1e9 * slivers as f64 + p.fold_weight * folds as f64 + cones as f64
}

/// Fair the folds and cones of `m` in place. `chains`: clean feature chain edges (their vertices slide along the chain,
/// their corners stay); pass an empty set when there are none.
pub fn fair_defects(m: &mut TriMesh, chains: &FeatureSet, p: &FairParams) -> FairStats {
    let t0 = std::time::Instant::now();
    let nv = m.n_verts();
    let et = EdgeTable::build(&m.triangles);
    let corner = corner_mask(m, chains, p.corner_turn_deg);
    let mut st = FairStats { protected_corners: corner.iter().filter(|&&c| c).count(), ..Default::default() };
    // 1-ring neighbours, chain neighbours, fixed vertices (boundary, chain corners / ends)
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut fixed = corner.clone();
    for e in 0..et.len() {
        let (a, b) = crate::edges::unkey(et.keys[e]);
        nb[a as usize].push(b);
        nb[b as usize].push(a);
        if et.incidences(e).len() != 2 {
            fixed[a as usize] = true;
            fixed[b as usize] = true;
        }
    }
    let mut cnb: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for &(a, b) in &chains.edges {
        if (a as usize) < nv && (b as usize) < nv {
            cnb[a as usize].push(b);
            cnb[b as usize].push(a);
        }
    }
    let _ = &mut fixed; // corners (junctions) and boundary vertices are the fixed set
    let mut moved = vec![false; nv];
    let orig: Vec<V3> = m.positions.clone();
    {
        let (f, c) = defects(m, &et, p.fold_deg, p.cone_deg, &corner);
        st.folds_before = f.len();
        st.cones_before = c.len();
        st.slivers_before = slivers(m, p.sliver_deg, p.sliver_area_rel).len();
    }
    let (mut folds, mut cones) = defects_s(m, &et, p, &corner);
    let mut widen = 0usize;
    for round in 0..p.rounds {
        // seeds come from the true folds and cones only (slivers are scored, never targeted)
        let (tfolds, tcones) = defects(m, &et, p.fold_deg, p.cone_deg, &corner);
        if tfolds.is_empty() && tcones.is_empty() {
            break;
        }
        st.rounds = round + 1;
        // seeds: cone vertices + both ends and both opposite vertices of every fold edge
        let mut inr = vec![false; nv];
        let mut front: Vec<u32> = Vec::new();
        let seed = |v: u32, inr: &mut Vec<bool>, front: &mut Vec<u32>| {
            if !inr[v as usize] {
                inr[v as usize] = true;
                front.push(v);
            }
        };
        for &v in &tcones {
            seed(v, &mut inr, &mut front);
        }
        for &(a, b) in &tfolds {
            let e = et.find(a, b).expect("fold edge in table");
            for &i in et.incidences(e) {
                for &x in &m.triangles[(i >> 2) as usize] {
                    seed(x, &mut inr, &mut front);
                }
            }
        }
        let is_seed = inr.clone();
        for _ in 0..p.ring0.saturating_add(widen).min(p.ring_max) {
            let mut nx = Vec::new();
            for &v in &front {
                for &w in &nb[v as usize] {
                    if !inr[w as usize] {
                        inr[w as usize] = true;
                        nx.push(w);
                    }
                }
            }
            front = nx;
        }
        // free: region vertices that are not fixed; a defect seed on a chain is fully free (its chain is the noise)
        let region: Vec<u32> = (0..nv as u32).filter(|&v| inr[v as usize] && (!fixed[v as usize] || (is_seed[v as usize] && !corner[v as usize]))).collect();
        let saved: Vec<V3> = region.iter().map(|&v| m.positions[v as usize]).collect();
        let mut newp: Vec<V3> = vec![[0.0; 3]; region.len()];
        for _ in 0..p.iters {
            for (k, &v) in region.iter().enumerate() {
                let v = v as usize;
                let ring = if cnb[v].len() == 2 && !is_seed[v] { &cnb[v] } else { &nb[v] };
                let mut c = [0.0; 3];
                for &w in ring {
                    c = add(c, m.positions[w as usize]);
                }
                let c = scale(c, 1.0 / ring.len().max(1) as f64);
                newp[k] = lerp(m.positions[v], c, p.lambda);
                if p.max_shift > 0.0 {
                    let d = sub(newp[k], orig[v]);
                    let l = norm(d);
                    if l > p.max_shift {
                        newp[k] = add(orig[v], scale(d, p.max_shift / l));
                        st.clamped_steps += 1;
                    }
                }
            }
            for (k, &v) in region.iter().enumerate() {
                m.positions[v as usize] = newp[k];
            }
        }
        dbg_zero(m, &format!("round {round} smoothed"));
        let (mut f2, mut c2) = defects_s(m, &et, p, &corner);
        if p.monotone {
            // per region component (components never touch: each one only sees fixed vertices around it): keep it when
            // its folds do not grow and its folds + cones fall, else undo it
            let mut comp = vec![u32::MAX; nv];
            let mut ncomp = 0u32;
            for &s0 in &region {
                if comp[s0 as usize] != u32::MAX {
                    continue;
                }
                comp[s0 as usize] = ncomp;
                let mut stack = vec![s0];
                while let Some(v) = stack.pop() {
                    for &w in &nb[v as usize] {
                        if inr[w as usize] && comp[w as usize] == u32::MAX && region.binary_search(&w).is_ok() {
                            comp[w as usize] = ncomp;
                            stack.push(w);
                        }
                    }
                }
                ncomp += 1;
            }
            // a defect belongs to the component of any free vertex on it or next to it
            let owner = |vs: &[u32]| -> Option<u32> {
                for &v in vs {
                    if comp[v as usize] != u32::MAX {
                        return Some(comp[v as usize]);
                    }
                    for &w in &nb[v as usize] {
                        if comp[w as usize] != u32::MAX {
                            return Some(comp[w as usize]);
                        }
                    }
                }
                None
            };
            let tally = |fl: &[(u32, u32)], co: &[u32]| -> Vec<(usize, usize, usize)> {
                let mut t = vec![(0usize, 0usize, 0usize); ncomp as usize];
                for &(a, b) in fl {
                    if let Some(c) = owner(&[a, b]) {
                        if a > b {
                            t[c as usize].1 += 1;
                        } else {
                            t[c as usize].0 += 1;
                        }
                    }
                }
                for &v in co {
                    if let Some(c) = owner(&[v]) {
                        t[c as usize].2 += 1;
                    }
                }
                t
            };
            let (t0_, t1_) = (tally(&folds, &cones), tally(&f2, &c2));
            let sc = |t: (usize, usize, usize)| score(p, t.0, t.1, t.2);
            let bad: Vec<bool> = (0..ncomp as usize).map(|c| sc(t1_[c]) >= sc(t0_[c])).collect();
            let mut any_bad = false;
            for (k, &v) in region.iter().enumerate() {
                if bad[comp[v as usize] as usize] {
                    m.positions[v as usize] = saved[k];
                    any_bad = true;
                } else {
                    moved[v as usize] = true;
                }
            }
            if any_bad {
                let d = defects_s(m, &et, p, &corner);
                f2 = d.0;
                c2 = d.1;
            }
            let any_good = (0..ncomp as usize).any(|c| !bad[c]);
            if !any_good {
                widen += 1;
                if p.ring0.saturating_add(widen) > p.ring_max {
                    folds = f2;
                    cones = c2;
                    break;
                }
            }
        } else {
            for &v in &region {
                moved[v as usize] = true;
            }
        }
        folds = f2;
        cones = c2;
        dbg_zero(m, &format!("round {round} kept"));
    }
    st.moved_vertices = moved.iter().filter(|&&x| x).count();
    st.max_vertex_shift = m.positions.iter().zip(&orig).map(|(a, b)| dist(*a, *b)).fold(0.0, f64::max);
    let mut corner = corner;
    st.seconds_smooth = t0.elapsed().as_secs_f64();
    if p.refill_max > 0 {
        let on_chain: Vec<bool> = cnb.iter().map(|l| !l.is_empty()).collect();
        let (f, c, cr) = refill(m, &corner, p, &mut st, &orig, &on_chain);
        folds = f;
        cones = c;
        corner = cr;
    }
    let _ = (folds, cones);
    {
        let et = EdgeTable::build(&m.triangles);
        let (f, c) = defects(m, &et, p.fold_deg, p.cone_deg, &corner);
        st.folds_after = f.len();
        st.cones_after = c.len();
        st.slivers_after = slivers(m, p.sliver_deg, p.sliver_area_rel).len();
    }
    st.seconds = t0.elapsed().as_secs_f64();
    st
}

/// Cut-and-refill of the defects the smoothing left (FairParams::refill_max). Appends vertices; the replaced interior
/// vertices are dropped at the end (`remove_unreferenced`), so vertex indices change when any cap is made.
fn refill(m: &mut TriMesh, corner0: &[bool], p: &FairParams, st: &mut FairStats, orig0: &[V3], on_chain0: &[bool]) -> (Vec<(u32, u32)>, Vec<u32>, Vec<bool>) {
    let mut corner = corner0.to_vec();
    // where each vertex was before the fairing (a cap's new vertex: where it was made) and the chain flags, grown with
    // the appended cap vertices
    let mut orig: Vec<V3> = orig0.to_vec();
    let mut on_chain: Vec<bool> = on_chain0.to_vec();
    let cap_r = if p.cap_ring_max > 0 { p.cap_ring_max } else { p.ring_max };
    let mut et = EdgeTable::build(&m.triangles);
    let (mut folds, mut cones) = defects_s(m, &et, p, &corner);
    let mut tried: std::collections::HashSet<Vec<u32>> = Default::default();
    // mesh-boundary vertices (fixed) and the sliver area floor, both kept current as caps are made
    let mut bnd = vec![false; m.n_verts()];
    for e in 0..et.len() {
        if et.incidences(e).len() != 2 {
            let (a, b) = crate::edges::unkey(et.keys[e]);
            bnd[a as usize] = true;
            bnd[b as usize] = true;
        }
    }
    let mut amin = p.sliver_area_rel * m.area() / m.n_faces().max(1) as f64;
    'outer: while st.refills < p.refill_max && !(folds.is_empty() && cones.is_empty()) {
        let nv = m.n_verts();
        let mut vt: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for (f, t) in m.triangles.iter().enumerate() {
            for &v in t {
                vt[v as usize].push(f as u32);
            }
        }
        let (tfolds, tcones) = defects(m, &et, p.fold_deg, p.cone_deg, &corner);
        if tfolds.is_empty() && tcones.is_empty() {
            break;
        }
        let mut seeds: Vec<Vec<u32>> = tfolds.iter().map(|&(a, b)| vec![a, b]).collect();
        seeds.extend(tcones.iter().map(|&v| vec![v]));
        for seed in seeds {
            if tried.contains(&seed) {
                continue;
            }
            tried.insert(seed.clone());
            for r in 1..=cap_r {
                // region faces: every face with a vertex within r - 1 rings of the seed (r = 1: the seed's faces)
                // (rework-2 SHOULD: everything per attempt is local to the cap's patch; rework-1 cloned the mesh, rebuilt
                // its edge table and re-scored every face per attempt: O(N) x attempts, > 4 min at 200 k)
                let mut inv: std::collections::HashSet<u32> = seed.iter().copied().collect();
                let mut front = seed.clone();
                for _ in 1..r {
                    let mut nx = Vec::new();
                    for &v in &front {
                        for &f in &vt[v as usize] {
                            for &w in &m.triangles[f as usize] {
                                if inv.insert(w) {
                                    nx.push(w);
                                }
                            }
                        }
                    }
                    front = nx;
                }
                let mut rf: Vec<u32> = inv.iter().flat_map(|&v| vt[v as usize].iter().copied()).collect();
                rf.sort_unstable();
                rf.dedup();
                let Some(lp) = disk_boundary(m, &rf) else {
                    st.refill_refused[0] += 1;
                    continue;
                };
                // the loop must run on interior edges (a cap never closes a mesh boundary)
                if (0..lp.len()).any(|i| et.find(lp[i], lp[(i + 1) % lp.len()]).is_none_or(|e| et.incidences(e).len() != 2)) {
                    st.refill_refused[1] += 1;
                    continue;
                }
                // interior vertices of the region (not on the loop) must not be corners
                let on_loop: std::collections::HashSet<u32> = lp.iter().copied().collect();
                if rf.iter().flat_map(|&f| m.triangles[f as usize]).any(|v| !on_loop.contains(&v) && corner[v as usize]) {
                    st.refill_refused[2] += 1;
                    continue;
                }
                if p.cap_protect_chains && rf.iter().flat_map(|&f| m.triangles[f as usize]).any(|v| !on_loop.contains(&v) && on_chain.get(v as usize) == Some(&true)) {
                    st.refill_refused_chain += 1;
                    continue;
                }
                let mut c = [0.0; 3];
                for &v in &lp {
                    c = add(c, m.positions[v as usize]);
                }
                let c = scale(c, 1.0 / lp.len() as f64);
                // the patch: faces touching a vertex within 3 rings of the region (the cap changes vertices up to the
                // loop + 1 ring, angle defects and dihedrals up to + 2 rings: every changed element has its full star here)
                let mut pv: std::collections::HashSet<u32> = rf.iter().flat_map(|&f| m.triangles[f as usize]).collect();
                let mut front: Vec<u32> = pv.iter().copied().collect();
                for _ in 0..3 {
                    let mut nx = Vec::new();
                    for &v in &front {
                        for &f in &vt[v as usize] {
                            for &w in &m.triangles[f as usize] {
                                if pv.insert(w) {
                                    nx.push(w);
                                }
                            }
                        }
                    }
                    front = nx;
                }
                let mut pf: Vec<u32> = pv.iter().flat_map(|&v| vt[v as usize].iter().copied()).collect();
                pf.sort_unstable();
                pf.dedup();
                let pfset: std::collections::HashSet<u32> = pf.iter().copied().collect();
                let rset: std::collections::HashSet<u32> = rf.iter().copied().collect();
                // local indexing (sorted global ids: deterministic)
                let mut gids: Vec<u32> = pf.iter().flat_map(|&f| m.triangles[f as usize]).collect();
                gids.sort_unstable();
                gids.dedup();
                let lid: std::collections::HashMap<u32, u32> = gids.iter().enumerate().map(|(i, &g)| (g, i as u32)).collect();
                let cvl = gids.len() as u32;
                let mut lpos: Vec<V3> = gids.iter().map(|&g| m.positions[g as usize]).collect();
                lpos.push(c);
                let before: Vec<[u32; 3]> = pf.iter().map(|&f| m.triangles[f as usize].map(|v| lid[&v])).collect();
                let mut after: Vec<[u32; 3]> = pf.iter().filter(|f| !rset.contains(f)).map(|&f| m.triangles[f as usize].map(|v| lid[&v])).collect();
                for i in 0..lp.len() {
                    after.push([lid[&lp[i]], lid[&lp[(i + 1) % lp.len()]], cvl]);
                }
                // inner vertices: their whole global star is in the patch, not on a mesh boundary (+ the cap vertex)
                let mut inner = vec![false; gids.len() + 1];
                for (i, &g) in gids.iter().enumerate() {
                    inner[i] = !bnd[g as usize] && vt[g as usize].iter().all(|f| pfset.contains(f));
                }
                inner[cvl as usize] = true;
                let mut lcorner: Vec<bool> = gids.iter().map(|&g| corner[g as usize]).collect();
                lcorner.push(false);
                let lbnd: Vec<bool> = gids.iter().map(|&g| bnd[g as usize]).chain(std::iter::once(false)).collect();
                // non-manifold check on the candidate patch
                let mut ecount: std::collections::HashMap<(u32, u32), u32> = Default::default();
                for t in &after {
                    for k in 0..3 {
                        let (x, y) = (t[k], t[(k + 1) % 3]);
                        *ecount.entry((x.min(y), x.max(y))).or_default() += 1;
                    }
                }
                if ecount.values().any(|&n| n > 2) {
                    st.refill_refused[3] += 1;
                    continue;
                }
                // fair the cap: its vertex, the loop and one more ring move (corners and boundary stay)
                {
                    let n2 = lpos.len();
                    let mut nb2: Vec<Vec<u32>> = vec![Vec::new(); n2];
                    let mut keys: Vec<(u32, u32)> = ecount.keys().copied().collect();
                    keys.sort_unstable();
                    for (a, b) in keys {
                        nb2[a as usize].push(b);
                        nb2[b as usize].push(a);
                    }
                    let mut inr = vec![false; n2];
                    inr[cvl as usize] = true;
                    let mut front: Vec<u32> = lp.iter().map(|v| lid[v]).collect();
                    for &v in &front {
                        inr[v as usize] = true;
                    }
                    let mut nx = Vec::new();
                    for &v in &front {
                        for &w in &nb2[v as usize] {
                            if !inr[w as usize] {
                                inr[w as usize] = true;
                                nx.push(w);
                            }
                        }
                    }
                    front.clear();
                    let reg: Vec<u32> = (0..n2 as u32).filter(|&v| inr[v as usize] && !lcorner[v as usize] && !lbnd[v as usize]).collect();
                    let mut np = vec![[0.0; 3]; reg.len()];
                    for _ in 0..p.iters {
                        for (k, &v) in reg.iter().enumerate() {
                            let mut cc = [0.0; 3];
                            for &w in &nb2[v as usize] {
                                cc = add(cc, lpos[w as usize]);
                            }
                            np[k] = lerp(lpos[v as usize], scale(cc, 1.0 / nb2[v as usize].len().max(1) as f64), p.lambda);
                        }
                        for (k, &v) in reg.iter().enumerate() {
                            if p.max_shift > 0.0 && v != cvl {
                                let o = orig[gids[v as usize] as usize];
                                let d = sub(np[k], o);
                                let l = norm(d);
                                if l > p.max_shift {
                                    np[k] = add(o, scale(d, p.max_shift / l));
                                }
                            }
                            lpos[v as usize] = np[k];
                        }
                    }
                }
                if p.max_shift > 0.0 {
                    // the cap's surface must stay within max_shift of every vertex it replaced: no bite
                    let fan: Vec<[V3; 3]> = (0..lp.len()).map(|i| [lpos[lid[&lp[i]] as usize], lpos[lid[&lp[(i + 1) % lp.len()]] as usize], lpos[cvl as usize]]).collect();
                    let mut gone: Vec<u32> = rf.iter().flat_map(|&f| m.triangles[f as usize]).filter(|v| !on_loop.contains(v)).collect();
                    gone.sort_unstable();
                    gone.dedup();
                    let worst = gone.iter().map(|&v| fan.iter().map(|t| point_tri_dist(orig[v as usize], *t)).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
                    if worst > p.max_shift {
                        st.refill_refused_shift += 1;
                        continue;
                    }
                }
                let old_pos: Vec<V3> = gids.iter().map(|&g| m.positions[g as usize]).chain(std::iter::once(c)).collect();
                let sb = local_score(&old_pos, &before, &inner, &lcorner, p, amin);
                let sa = local_score(&lpos, &after, &inner, &lcorner, p, amin);
                if sa < sb {
                    // apply: the new vertex, the moved ones, the fan
                    st.refills += 1;
                    st.refill_faces_removed += rf.len();
                    let cv = m.positions.len() as u32;
                    m.positions.push(lpos[cvl as usize]);
                    for (i, &g) in gids.iter().enumerate() {
                        m.positions[g as usize] = lpos[i];
                    }
                    let mut tris: Vec<[u32; 3]> = m.triangles.iter().enumerate().filter(|(f, _)| !rset.contains(&(*f as u32))).map(|(_, t)| *t).collect();
                    for i in 0..lp.len() {
                        tris.push([lp[i], lp[(i + 1) % lp.len()], cv]);
                    }
                    m.triangles = tris;
                    dbg_zero(m, "cap accepted");
                    orig.push(c);
                    on_chain.push(false);
                    corner.push(false);
                    bnd.push(false);
                    et = EdgeTable::build(&m.triangles);
                    amin = p.sliver_area_rel * m.area() / m.n_faces().max(1) as f64;
                    let d = defects_s(m, &et, p, &corner);
                    folds = d.0;
                    cones = d.1;
                    // only seeds on the cap's loop may change their fate (an O(n) retry, not a rescan of all)
                    tried.retain(|sd| !sd.iter().any(|v| on_loop.contains(v)));
                    continue 'outer;
                }
                st.refill_refused[4] += 1;
            }
        }
        break;
    }
    if st.refills > 0 {
        let map = m.remove_unreferenced();
        let remap = |v: u32| map[v as usize];
        folds = folds.into_iter().map(|(a, b)| (remap(a), remap(b))).filter(|&(a, b)| a != u32::MAX && b != u32::MAX).collect();
        cones = cones.into_iter().map(remap).collect();
        let mut c2 = vec![false; m.n_verts()];
        for (old, &new) in map.iter().enumerate() {
            if new != u32::MAX {
                c2[new as usize] = corner[old];
            }
        }
        corner = c2;
    }
    (folds, cones, corner)
}

/// Distance from a point to a triangle (Ericson, "Real-Time Collision Detection" §5.1.5, closest point by regions).
pub fn point_tri_dist(p: V3, t: [V3; 3]) -> f64 {
    let (a, b, c) = (t[0], t[1], t[2]);
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return dist(p, a);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return dist(p, b);
    }
    let vc = d1 * d4 - d3 * d2;
    // (a zero denominator = coincident corners: fall through to the other regions instead of 0 / 0 = NaN)
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 && d1 - d3 > 0.0 {
        let v = d1 / (d1 - d3);
        return dist(p, add(a, scale(ab, v)));
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return dist(p, c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 && d2 - d6 > 0.0 {
        let w = d2 / (d2 - d6);
        return dist(p, add(a, scale(ac, w)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 && (d4 - d3) + (d5 - d6) > 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return dist(p, add(b, scale(sub(c, b), w)));
    }
    let den = va + vb + vc;
    if den == 0.0 {
        return dist(p, a).min(dist(p, b)).min(dist(p, c));
    }
    let (v, w) = (vb / den, vc / den);
    dist(p, add(a, add(scale(ab, v), scale(ac, w))))
}

/// rework-2: the fairing score (`score`) of a patch: folds on edges with both faces in the patch, slivers among its faces
/// (area floor `amin` of the whole mesh), cones on its `inner` vertices (whole star in the patch) that are not corners.
/// Elements outside the cap's reach are the same before and after, so comparing two patch scores = comparing the mesh's.
fn local_score(pos: &[V3], tris: &[[u32; 3]], inner: &[bool], corner: &[bool], p: &FairParams, amin: f64) -> f64 {
    let cos_fold = p.fold_deg.to_radians().cos();
    let c = p.sliver_deg.to_radians().cos();
    let mut ef: std::collections::HashMap<(u32, u32), Vec<usize>> = Default::default();
    let mut asum = vec![0.0f64; pos.len()];
    let mut slv = 0usize;
    let nrm: Vec<V3> = tris.iter().map(|t| normalize(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]))).collect();
    for (i, t) in tris.iter().enumerate() {
        let pts = [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
        let mut thin = (p.sliver_area_rel > 0.0 && 0.5 * norm(tri_normal_raw(pts[0], pts[1], pts[2])) < amin) || f32_area(pts) == 0.0;
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            ef.entry((a.min(b), a.max(b))).or_default().push(i);
            let (u, w) = (sub(pts[(k + 1) % 3], pts[k]), sub(pts[(k + 2) % 3], pts[k]));
            let d = norm(u) * norm(w);
            if d == 0.0 || (p.sliver_deg > 0.0 && dot(u, w) / d > c) {
                thin = true;
            }
            if d > 0.0 {
                asum[t[k] as usize] += (dot(u, w) / d).clamp(-1.0, 1.0).acos();
            }
        }
        if thin && (p.sliver_deg > 0.0 || p.sliver_area_rel > 0.0) {
            slv += 1;
        }
    }
    let folds = ef.values().filter(|fs| fs.len() == 2 && dot(nrm[fs[0]], nrm[fs[1]]) < cos_fold).count();
    let cone = p.cone_deg.to_radians();
    let cones = (0..pos.len()).filter(|&v| inner[v] && !corner[v] && (std::f64::consts::TAU - asum[v]).abs() > cone).count();
    score(p, folds, slv, cones)
}

/// The boundary loop of a face set when it is a disk (one simple loop, V - E + F = 1, no mesh boundary inside), in the
/// faces' winding order.
fn disk_boundary(m: &TriMesh, faces: &[u32]) -> Option<Vec<u32>> {
    use std::collections::HashMap;
    let mut he: HashMap<(u32, u32), u32> = HashMap::new();
    for &f in faces {
        let t = m.triangles[f as usize];
        for k in 0..3 {
            *he.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1;
        }
    }
    let mut next: HashMap<u32, u32> = HashMap::new();
    for (&(a, b), &n) in &he {
        if n != 1 {
            return None;
        }
        if !he.contains_key(&(b, a)) && next.insert(a, b).is_some() {
            return None;
        }
    }
    if next.len() < 3 {
        return None;
    }
    let start = *next.keys().min().unwrap();
    let mut lp = vec![start];
    let mut cur = next[&start];
    while cur != start {
        if lp.len() > next.len() {
            return None;
        }
        lp.push(cur);
        cur = *next.get(&cur)?;
    }
    if lp.len() != next.len() {
        return None; // several loops (an annulus, a handle)
    }
    let mut vs: Vec<u32> = faces.iter().flat_map(|&f| m.triangles[f as usize]).collect();
    vs.sort_unstable();
    vs.dedup();
    let ne = (3 * faces.len() + lp.len()) / 2;
    if vs.len() as i64 - ne as i64 + faces.len() as i64 != 1 {
        return None;
    }
    Some(lp)
}

/// Count folds and cones with the same rules as `fair_defects` (corners = the chain set's corner vertices).
pub fn count_defects(m: &TriMesh, chains: &FeatureSet, p: &FairParams) -> (usize, usize) {
    let et = EdgeTable::build(&m.triangles);
    let corner = corner_mask(m, chains, p.corner_turn_deg);
    let (f, c) = defects(m, &et, p.fold_deg, p.cone_deg, &corner);
    (f.len(), c.len())
}

fn corner_mask(m: &TriMesh, chains: &FeatureSet, turn_deg: f64) -> Vec<bool> {
    // a junction (chain degree >= 3) can be a corner; a chain end (degree 1) is not (a crease fading out on a smooth
    // surface; on a voxel zig-zag most ends are noise)
    let mut deg = vec![0u32; m.n_verts()];
    for &(a, b) in &chains.edges {
        if (a as usize) < deg.len() && (b as usize) < deg.len() {
            deg[a as usize] += 1;
            deg[b as usize] += 1;
        }
    }
    // a junction is a corner only with >= 3 branches of >= CORNER_BRANCH edges (crumple junctions have short spurs)
    const CORNER_BRANCH: usize = 3;
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
    for &(a, b) in &chains.edges {
        if (a as usize) < nb.len() && (b as usize) < nb.len() {
            nb[a as usize].push(b);
            nb[b as usize].push(a);
        }
    }
    let branch = |v: u32, w: u32| -> usize {
        let (mut prev, mut cur, mut n) = (v, w, 1usize);
        while nb[cur as usize].len() == 2 && n < CORNER_BRANCH {
            let nx = if nb[cur as usize][0] == prev { nb[cur as usize][1] } else { nb[cur as usize][0] };
            prev = cur;
            cur = nx;
            n += 1;
        }
        n
    };
    let mut c: Vec<bool> = (0..m.n_verts())
        .map(|v| deg[v] >= 3 && nb[v].iter().filter(|&&w| branch(v as u32, w) >= CORNER_BRANCH).count() >= 3)
        .collect();
    if turn_deg > 0.0 {
        let mut fs = chains.clone();
        fs.classify_with_turn(&m.positions, turn_deg);
        for v in 0..m.n_verts() {
            c[v] |= deg[v] == 2 && fs.kinds.get(v) == Some(&VertexKind::Corner);
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::*;

    fn rings_from(m: &TriMesh, seeds: &[u32], r: usize) -> Vec<bool> {
        let mut nb: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
        for t in &m.triangles {
            for k in 0..3 {
                nb[t[k] as usize].push(t[(k + 1) % 3]);
                nb[t[(k + 1) % 3] as usize].push(t[k]);
            }
        }
        let mut inr = vec![false; m.n_verts()];
        let mut fr: Vec<u32> = seeds.to_vec();
        for &s in seeds {
            inr[s as usize] = true;
        }
        for _ in 0..r {
            let mut nx = Vec::new();
            for &v in &fr {
                for &w in &nb[v as usize] {
                    if !inr[w as usize] {
                        inr[w as usize] = true;
                        nx.push(w);
                    }
                }
            }
            fr = nx;
        }
        inr
    }

    /// Red first (rework-1): a sphere with a sealed pimple (a spike) and a folded slit (a vertex pushed over its
    /// neighbour) must come out with 0 folds > 150 deg and 0 cones > 60 deg, and vertices far from both unmoved.
    #[test]
    fn fairing_removes_a_spike_and_a_folded_slit_locally() {
        let mut m = icosphere(1.0, 4);
        let p = FairParams::default();
        let none = FeatureSet::default();
        let (f0, c0) = count_defects(&m, &none, &p);
        assert_eq!((f0, c0), (0, 0));
        // spike at vertex 0
        let s = m.positions[0];
        m.positions[0] = scale(s, 1.4);
        // fold: push a vertex on the other side over one of its neighbours (+ a hair along the normal)
        let v = (0..m.n_verts()).max_by(|&a, &b| dist(m.positions[a], s).total_cmp(&dist(m.positions[b], s))).unwrap();
        let w = m.triangles.iter().find(|t| t.contains(&(v as u32))).map(|t| *t.iter().find(|&&x| x != v as u32).unwrap()).unwrap();
        let (pv, pw) = (m.positions[v], m.positions[w as usize]);
        m.positions[v] = add(add(pv, scale(sub(pw, pv), 1.8)), scale(pv, -0.01));
        let (f1, c1) = count_defects(&m, &none, &p);
        assert!(f1 > 0 && c1 > 0, "planted defects not seen: {f1} folds, {c1} cones");
        let before = m.positions.clone();
        let st = fair_defects(&mut m, &none, &p);
        let (f2, c2) = count_defects(&m, &none, &p);
        assert_eq!((f2, c2), (0, 0), "{st:?}");
        let near = rings_from(&m, &[0, v as u32], p.ring0 + p.rounds.min(p.ring_max) + 1);
        for (i, (a, b)) in before.iter().zip(&m.positions).enumerate() {
            if !near[i] {
                assert_eq!(a, b, "vertex {i} far from the defects moved");
            }
        }
    }

    /// The cube's 8 corners (cones of 90 deg on chain corners) stay; a spike on a face goes.
    #[test]
    fn fairing_keeps_cube_corners_and_creases() {
        let (mut m, _) = crate::remesh_isotropic(&cube(), &crate::IsotropicParams { target_edge: 0.1, ..Default::default() }, None).unwrap();
        let fs = crate::detect_features(&m, 30.0);
        let p = FairParams::default();
        let c = (0..m.n_verts()).min_by(|&a, &b| {
            let d = |x: V3| dist(x, [0.5, 0.1, 0.05]);
            d(m.positions[a]).total_cmp(&d(m.positions[b]))
        }).unwrap();
        m.positions[c][0] += 0.3;
        let (_, c1) = count_defects(&m, &fs, &p);
        assert!(c1 > 0);
        let st = fair_defects(&mut m, &fs, &p);
        assert_eq!(count_defects(&m, &fs, &p), (0, 0), "{st:?}");
        for q in &cube().positions {
            let best = m.positions.iter().map(|x| dist(*x, *q)).fold(f64::INFINITY, f64::min);
            assert!(best < 1e-12, "corner {q:?} moved ({best})");
        }
        let fs2 = crate::detect_features(&m, 30.0);
        assert_eq!(fs2.edges.len(), fs.edges.len());
    }

    /// rework-2 (V-FYMESHER-M2.2 MUST (M2)): with `max_shift` set, no vertex ends farther than it from where the fairing
    /// found it (smoothing clamped; caps off so indices stay), and the bound is honoured even when it leaves the spike.
    #[test]
    fn fairing_respects_max_shift() {
        let mut m = icosphere(1.0, 4);
        m.positions[0] = scale(m.positions[0], 1.4);
        let before = m.positions.clone();
        let p = FairParams { max_shift: 0.05, refill_max: 0, ..Default::default() };
        let st = fair_defects(&mut m, &FeatureSet::default(), &p);
        let worst = m.positions.iter().zip(&before).map(|(a, b)| dist(*a, *b)).fold(0.0, f64::max);
        assert!(worst <= 0.05 + 1e-12, "moved {worst} > 0.05: {st:?}");
        assert!(st.clamped_steps > 0 && st.max_vertex_shift <= 0.05 + 1e-12);
    }

    /// rework-2: a pit made by a valence-3 vertex (three faces folded against each other) is removed without moving any
    /// other vertex; a fold between two overlapping triangles is flipped open.
    #[test]
    fn valence3_pit_removed_and_fold_flipped() {
        let s = icosphere(1.0, 3);
        let (f0, v0) = (s.n_faces(), s.n_verts());
        let mut m = s.clone();
        let t = m.triangles[0];
        let c = scale(add(add(m.positions[t[0] as usize], m.positions[t[1] as usize]), m.positions[t[2] as usize]), 1.0 / 3.0);
        let pv = m.positions.len() as u32;
        // the vertex dragged across the edge t0-t1 (a voxel-seal crumple): face (t0, t1, v) flips over its neighbour
        let mid = scale(add(m.positions[t[0] as usize], m.positions[t[1] as usize]), 0.5);
        m.positions.push(scale(normalize(add(c, scale(sub(mid, c), 2.0))), 0.995));
        m.triangles[0] = [t[0], t[1], pv];
        m.triangles.push([t[1], t[2], pv]);
        m.triangles.push([t[2], t[0], pv]);
        let none = FeatureSet::default();
        let p = FairParams::default();
        assert!(count_defects(&m, &none, &p).0 > 0, "no fold planted");
        assert_eq!(remove_valence3_defects(&mut m.clone(), p.fold_deg, p.cone_deg, p.sliver_deg, 1e-4), 0, "max_dev must refuse");
        let n = remove_valence3_defects(&mut m, p.fold_deg, p.cone_deg, p.sliver_deg, 1.0);
        assert_eq!(n, 1);
        assert_eq!((m.n_faces(), m.n_verts()), (f0, v0));
        assert_eq!(count_defects(&m, &none, &p), (0, 0));
        assert!(m.positions.iter().zip(&s.positions).all(|(a, b)| a == b));
        // two triangles over each other: (a, b, c) and (b, a, d) with d inside abc
        let mut q = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.3, 0.001]], vec![[0, 1, 2], [1, 0, 3]]);
        assert_eq!(count_defects(&q, &none, &p).0, 1);
        assert_eq!(flip_folds(&mut q, p.fold_deg, p.sliver_deg, 4), 1);
        assert_eq!(count_defects(&q, &none, &p).0, 0);
    }

    /// A huge `ring0` (valid serde input) must not overflow `ring0 + widen` when a round keeps nothing: the fairing
    /// stops like any other exhausted ring budget (debug builds used to panic with 'attempt to add with overflow').
    #[test]
    fn huge_ring0_does_not_overflow_when_a_round_keeps_nothing() {
        let mut m = icosphere(1.0, 3);
        m.positions[0] = scale(m.positions[0], 1.4);
        let before = m.positions.clone();
        // iters 0: the smoothing moves nothing, so every component is 'bad' and the region is widened
        let p = FairParams { ring0: usize::MAX, iters: 0, refill_max: 0, ..Default::default() };
        let st = fair_defects(&mut m, &FeatureSet::default(), &p);
        assert_eq!(st.rounds, 1, "{st:?}");
        assert_eq!(m.positions, before);
    }

    /// A triangle with two coincident corners must give the distance to its remaining segment, not NaN (0 / 0 in the edge
    /// parameter): a = b, b = c and a = c cases.
    #[test]
    fn point_tri_dist_is_finite_on_triangles_with_coincident_corners() {
        let (o, x) = ([0.0, 0.0, 0.0], [2.0, 0.0, 0.0]);
        let q = [1.0, 1.0, 0.0];
        for t in [[o, o, x], [o, x, o], [x, o, o], [o, x, x], [x, o, x], [x, x, o]] {
            let d = point_tri_dist(q, t);
            assert!((d - 1.0).abs() < 1e-12, "{t:?}: {d}");
        }
        assert!((point_tri_dist(q, [o, o, o]) - 2f64.sqrt()).abs() < 1e-12);
    }
}
