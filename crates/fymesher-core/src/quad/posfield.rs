//! S5 (route A): per-vertex orientation + Instant-Meshes-style position field.
//!
//! Method: Jakob, Tarini, Panozzo, Sorkine-Hornung, "Instant Field-Aligned Meshes", SIGGRAPH Asia 2015 (PAPERS #3):
//! extrinsic 4-RoSy orientation compatibility, the extrinsic position-field smoothing ("middle point" of two tangent
//! planes, the 4 x 4 lattice candidates, rounding to the lattice point nearest the vertex) on a vertex hierarchy built by
//! greedy edge matching. Written for fymesher from the paper (the reference code is BSD-3, see THIRD_PARTY.md). Extras:
//! the orientation comes from the M2 cross-field (per face -> per vertex), and feature vertices are snapped: a crease
//! vertex's lattice line runs through it along the crease (QuadriFlow's sharp-edge constraint, PAPERS #4), a corner is
//! a lattice point.

use crate::math::*;
use crate::mesh::TriMesh;

/// A position-field constraint per vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Snap {
    None,
    /// The vertex lies on a lattice line along this (unit, tangent) direction.
    Line(V3),
    /// The vertex is a lattice point.
    Point,
}

#[inline]
pub fn rot90(n: V3, q: V3, k: u8) -> V3 {
    match k & 3 {
        0 => q,
        1 => cross(n, q),
        2 => scale(q, -1.0),
        _ => scale(cross(n, q), -1.0),
    }
}

/// k such that rot90(nj, qj, k) is closest to qi.
#[inline]
pub fn match_rot(qi: V3, nj: V3, qj: V3) -> u8 {
    let tj = cross(nj, qj);
    let (a, b) = (dot(qi, qj), dot(qi, tj));
    if a.abs() >= b.abs() {
        if a >= 0.0 {
            0
        } else {
            2
        }
    } else if b >= 0.0 {
        1
    } else {
        3
    }
}

pub fn any_perp(n: V3) -> V3 {
    let a = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    normalize(sub(a, scale(n, dot(a, n))))
}

#[inline]
fn proj_t(n: V3, v: V3) -> V3 {
    sub(v, scale(n, dot(n, v)))
}

/// Per-vertex unit normals (area weighted; isolated vertices get +z).
pub fn vertex_normals(m: &TriMesh) -> Vec<V3> {
    let mut n = vec![[0.0; 3]; m.n_verts()];
    for t in &m.triangles {
        let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
        let fnr = tri_normal_raw(a, b, c);
        for &v in t {
            n[v as usize] = add(n[v as usize], fnr);
        }
    }
    n.iter().map(|x| if norm(*x) > 0.0 { normalize(*x) } else { [0.0, 0.0, 1.0] }).collect()
}

/// FYM-FIX332: a weighted 4-RoSy sum this small against its own summed weights has cancelled (a ratio, so the same at
/// every scale). This is the former absolute 1e-14, now relative: only a cancellation down to rounding takes the
/// fallback. A higher bound (1e-10) also catches the noise of symmetric cancellations (measured up to 5e-13 on
/// icospheres), but its fallback gave worse results on the thin cup of `q7_thin_wall_quads` (6 self-intersecting faces of
/// 588 against 4).
const CANCELLED_REL: f64 = 1e-14;

/// Per-vertex orientation from a per-face direction field: area-weighted 4-RoSy average of the incident faces'
/// directions projected into the vertex's tangent plane. `snap` Line directions override (crease tangents).
pub fn vertex_orientation(m: &TriMesh, n: &[V3], face_dirs: &[V3], snap: &[Snap]) -> Vec<V3> {
    let mut acc = vec![(0.0f64, 0.0f64); m.n_verts()];
    let frames: Vec<(V3, V3)> = n.iter().map(|&nv| {
        let a = any_perp(nv);
        (a, cross(nv, a))
    }).collect();
    let mut first = vec![None; m.n_verts()];
    let mut weight = vec![0.0f64; m.n_verts()];
    for (f, t) in m.triangles.iter().enumerate() {
        let w = 0.5 * norm(tri_normal_raw(m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]));
        let d = face_dirs[f];
        if norm(d) == 0.0 {
            continue;
        }
        for &v in t {
            let v = v as usize;
            let dp = proj_t(n[v], d);
            if norm(dp) < 1e-12 {
                continue;
            }
            let (a, b) = frames[v];
            let phi = dot(dp, b).atan2(dot(dp, a));
            acc[v].0 += w * (4.0 * phi).cos();
            acc[v].1 += w * (4.0 * phi).sin();
            weight[v] += w;
            if first[v].is_none() {
                first[v] = Some(normalize(dp));
            }
        }
    }
    (0..m.n_verts())
        .map(|v| {
            if let Snap::Line(t) = snap[v] {
                let tp = normalize(proj_t(n[v], t));
                if norm(tp) > 0.0 {
                    return tp;
                }
            }
            let (s, c) = (acc[v].1, acc[v].0);
            if s.hypot(c) <= CANCELLED_REL * weight[v] {
                return first[v].unwrap_or(frames[v].0);
            }
            let phi = s.atan2(c) / 4.0;
            let (a, b) = frames[v];
            normalize(add(scale(a, phi.cos()), scale(b, phi.sin())))
        })
        .collect()
}

/// Extrinsic 4-RoSy compatibility (IM paper §4): the pair of representatives (one of +-q0, +-n0 x q0 and one of
/// +-q1, +-n1 x q1) with the largest |dot|, signed to agree.
pub fn compat_orientation(q0: V3, n0: V3, q1: V3, n1: V3) -> (V3, V3) {
    let a = [q0, cross(n0, q0)];
    let b = [q1, cross(n1, q1)];
    let mut best = (0, 0, -1.0);
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            let s = dot(*x, *y).abs();
            if s > best.2 {
                best = (i, j, s);
            }
        }
    }
    let (x, y) = (a[best.0], b[best.1]);
    (x, if dot(x, y) < 0.0 { scale(y, -1.0) } else { y })
}

/// Gauss-Seidel smoothing of a per-vertex orientation field (extrinsic, umbrella weights); Line-snapped vertices
/// keep their crease direction. Removes the per-vertex noise of the face -> vertex transfer at creases.
pub fn orientation_smooth(m: &TriMesh, n: &[V3], q: &mut [V3], snap: &[Snap], iters: usize) {
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
    for &(a, b) in &m.edges() {
        nb[a as usize].push(b);
        nb[b as usize].push(a);
    }
    for it in 0..iters {
        let fwd = it % 2 == 0;
        for k in 0..m.n_verts() {
            let i = if fwd { k } else { m.n_verts() - 1 - k };
            if matches!(snap[i], Snap::Line(_)) || nb[i].is_empty() {
                continue;
            }
            let mut sum = q[i];
            let mut w = 0.0;
            for &j in &nb[i] {
                let (a, b) = compat_orientation(sum, n[i], q[j as usize], n[j as usize]);
                sum = add(scale(a, w), b);
                w += 1.0;
                sum = normalize(sub(sum, scale(n[i], dot(n[i], sum))));
                if norm(sum) == 0.0 {
                    sum = q[i];
                }
            }
            q[i] = sum;
        }
    }
}

/// Point on the intersection of the two tangent planes closest to both points (least squares; own derivation:
/// minimise |x-p0|^2 + |x-p1|^2 subject to n0.x = n0.p0, n1.x = n1.p1).
pub fn middle_point(p0: V3, n0: V3, p1: V3, n1: V3) -> V3 {
    let c = dot(n0, n1);
    let det = 1.0 - c * c + 1e-4;
    let r0 = 2.0 * (dot(n0, p0) - dot(n0, p1));
    let r1 = 2.0 * (dot(n1, p1) - dot(n1, p0));
    let l0 = (r0 - c * r1) / det;
    let l1 = (r1 - c * r0) / det;
    add(mid(p0, p1), scale(add(scale(n0, l0), scale(n1, l1)), 0.25))
}

#[inline]
pub fn position_round(o: V3, q: V3, n: V3, p: V3, s: f64) -> V3 {
    let t = cross(n, q);
    let d = sub(p, o);
    add(o, add(scale(q, (dot(q, d) / s).round() * s), scale(t, (dot(t, d) / s).round() * s)))
}

/// Integer lattice coordinates (in o's frame q, n x q) of the floor cell of p.
#[inline]
fn floor_index(o: V3, q: V3, n: V3, p: V3, s: f64) -> [i64; 2] {
    let t = cross(n, q);
    let d = sub(p, o);
    [(dot(q, d) / s).floor() as i64, (dot(t, d) / s).floor() as i64]
}

#[inline]
fn lattice_point(o: V3, q: V3, n: V3, k: [i64; 2], s: f64) -> V3 {
    add(o, add(scale(q, k[0] as f64 * s), scale(cross(n, q), k[1] as f64 * s)))
}

/// The pair of lattice points (one per vertex lattice) closest to each other near the two vertices' middle point:
/// their integer coordinates (in each vertex's own frame) and their distance.
#[allow(clippy::too_many_arguments)]
pub fn compat_index(vi: V3, ni: V3, qi: V3, oi: V3, vj: V3, nj: V3, qj: V3, oj: V3, s: f64) -> ([i64; 2], [i64; 2], f64) {
    compat_index2(vi, ni, qi, oi, s, vj, nj, qj, oj, s)
}

/// `compat_index` with a lattice spacing per vertex (adaptive sizing: each vertex's lattice has its own spacing).
#[allow(clippy::too_many_arguments)]
pub fn compat_index2(vi: V3, ni: V3, qi: V3, oi: V3, si: f64, vj: V3, nj: V3, qj: V3, oj: V3, sj: f64) -> ([i64; 2], [i64; 2], f64) {
    let m = middle_point(vi, ni, vj, nj);
    let bi = floor_index(oi, qi, ni, m, si);
    let bj = floor_index(oj, qj, nj, m, sj);
    let mut best = (bi, bj, f64::INFINITY);
    for a in 0..4i64 {
        let ki = [bi[0].saturating_add(a & 1), bi[1].saturating_add(a >> 1)];
        let pi = lattice_point(oi, qi, ni, ki, si);
        for b in 0..4i64 {
            let kj = [bj[0].saturating_add(b & 1), bj[1].saturating_add(b >> 1)];
            let pj = lattice_point(oj, qj, nj, kj, sj);
            let d = dist2(pi, pj);
            if d < best.2 {
                best = (ki, kj, d);
            }
        }
    }
    (best.0, best.1, best.2.sqrt())
}

/// One level of the vertex hierarchy.
#[derive(Clone, Debug, Default)]
struct Level {
    v: Vec<V3>,
    n: Vec<V3>,
    a: Vec<f64>,
    q: Vec<V3>,
    /// Relative lattice spacing per vertex (adaptive sizing; 1 = uniform).
    r: Vec<f64>,
    adj: Vec<Vec<(u32, f64)>>,
    /// Feature snap per vertex (a coarse vertex carries the snap of its children: `coarsen` merges only compatible ones).
    snap: Vec<Snap>,
    /// vertex -> its parent in the next coarser level
    up: Vec<u32>,
}

/// Can two vertices with these snaps share a coarse vertex? Free + free, or two crease points on one crease (parallel
/// directions); a corner (Point) never merges (its coarse vertex would sit between two lattice points).
fn snaps_merge(a: Snap, b: Snap) -> bool {
    match (a, b) {
        (Snap::None, Snap::None) => true,
        (Snap::Line(x), Snap::Line(y)) => dot(x, y).abs() > 0.9,
        _ => false,
    }
}

fn coarsen(l: &Level) -> Level {
    let nv = l.v.len();
    let mean_a = l.a.iter().sum::<f64>() / nv.max(1) as f64;
    let mut cand: Vec<(f64, u32, u32)> = Vec::new();
    for i in 0..nv {
        for &(j, _) in &l.adj[i] {
            if (i as u32) < j {
                let j = j as usize;
                let s = dot(l.n[i], l.n[j]) * mean_a / (l.a[i] + l.a[j]).max(1e-30);
                cand.push((s, i as u32, j as u32));
            }
        }
    }
    cand.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap().then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    let mut up = vec![u32::MAX; nv];
    let mut c = Level::default();
    for &(s, i, j) in &cand {
        let (i, j) = (i as usize, j as usize);
        if s <= 0.0 || up[i] != u32::MAX || up[j] != u32::MAX || !snaps_merge(l.snap[i], l.snap[j]) {
            continue;
        }
        let k = c.v.len() as u32;
        up[i] = k;
        up[j] = k;
        // FYM-D4: two vertices that touch only zero-area faces (a remesh of a fan-ridden input left 318 of them)
        // merge with equal weights: area weights 0 / 0 put the coarse vertex at the origin with lattice spacing
        // 0, and `position_round` then divides by 0 (a NaN position field: rc 101 in quad extraction)
        let (ai, aj) = if l.a[i] + l.a[j] > 0.0 { (l.a[i], l.a[j]) } else { (1.0, 1.0) };
        let at = (ai + aj).max(1e-30);
        c.v.push(scale(add(scale(l.v[i], ai), scale(l.v[j], aj)), 1.0 / at));
        let mut nn = normalize(add(scale(l.n[i], ai), scale(l.n[j], aj)));
        if norm(nn) == 0.0 {
            nn = l.n[i];
        }
        c.n.push(nn);
        c.a.push(l.a[i] + l.a[j]);
        c.r.push((l.r[i] * ai + l.r[j] * aj) / at);
        let qj = rot90(l.n[j], l.q[j], match_rot(l.q[i], l.n[j], l.q[j]));
        let mut q = normalize(proj_t(nn, add(scale(l.q[i], ai), scale(qj, aj))));
        let sn = match (l.snap[i], l.snap[j]) {
            (Snap::Line(x), Snap::Line(y)) => {
                // the coarse crease vertex keeps the crease direction as its orientation (as `vertex_orientation` does)
                let t = normalize(proj_t(nn, add(scale(x, ai), scale(y, aj * dot(x, y).signum()))));
                if norm(t) > 0.0 {
                    q = t;
                    Snap::Line(t)
                } else {
                    l.snap[i]
                }
            }
            (a, _) => a,
        };
        if norm(q) == 0.0 {
            q = any_perp(nn);
        }
        c.q.push(q);
        c.snap.push(sn);
    }
    for i in 0..nv {
        if up[i] == u32::MAX {
            up[i] = c.v.len() as u32;
            c.v.push(l.v[i]);
            c.n.push(l.n[i]);
            c.a.push(l.a[i]);
            c.r.push(l.r[i]);
            c.q.push(l.q[i]);
            c.snap.push(l.snap[i]);
        }
    }
    let mut adj: Vec<std::collections::BTreeMap<u32, f64>> = vec![Default::default(); c.v.len()];
    for i in 0..nv {
        for &(j, w) in &l.adj[i] {
            let (pi, pj) = (up[i], up[j as usize]);
            if pi != pj {
                *adj[pi as usize].entry(pj).or_default() += w;
            }
        }
    }
    c.adj = adj.into_iter().map(|m| m.into_iter().collect()).collect();
    let mut l2 = c;
    l2.up = Vec::new();
    // stash the child->parent map on the child level: returned separately
    l2.up = up; // temporarily carry; split by the caller
    l2
}

/// Parameters of the position field.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PosParams {
    /// Gauss-Seidel sweeps per hierarchy level (coarse levels) and on the finest level.
    pub iters_coarse: usize,
    pub iters_fine: usize,
    /// Coarsest level size (the hierarchy is built until a level has at most this many vertices or stops shrinking).
    /// 1 = down to the last vertices (Instant Meshes): a large coarsest level freezes a wrapped phase into its
    /// initial positions (V-FYMESHER-M3: 64 left a 0.48-cell drift on a plane).
    pub coarsest: usize,
    /// Apply the feature snaps on every hierarchy level (true) or only on the finest (false, the M3 behaviour: the
    /// coarse levels then converge to an unconstrained phase the fine snaps must fight).
    pub snap_all_levels: bool,
    /// Apply the feature snaps (crease lines / corner points).
    pub snap_features: bool,
    /// Orientation smoothing sweeps after the face -> vertex transfer (0 = the M2 field as transferred).
    pub orient_smooth: usize,
}

impl Default for PosParams {
    fn default() -> Self {
        PosParams { iters_coarse: 40, iters_fine: 40, coarsest: 1, snap_all_levels: true, snap_features: true, orient_smooth: 10 }
    }
}

/// The finished position field on the mesh's vertices.
#[derive(Clone, Debug, Default)]
pub struct PosField {
    pub n: Vec<V3>,
    pub q: Vec<V3>,
    /// Lattice point nearest each vertex.
    pub o: Vec<V3>,
    pub scale: f64,
    /// Relative spacing per vertex (empty = uniform): vertex i's lattice spacing is scale x rel[i].
    pub rel: Vec<f64>,
    pub levels: usize,
    pub seconds: f64,
}

impl PosField {
    /// Lattice spacing at vertex i.
    #[inline]
    pub fn s_at(&self, i: usize) -> f64 {
        self.scale * self.rel.get(i).copied().unwrap_or(1.0)
    }
}

fn apply_snap(o: V3, v: V3, n: V3, q: V3, s: f64, snap: Snap) -> V3 {
    match snap {
        Snap::None => position_round(o, q, n, v, s),
        Snap::Point => v,
        Snap::Line(_) => {
            // q is the crease direction (vertex_orientation): put v on the lattice line through o along q
            let t = cross(n, q);
            let o2 = add(o, scale(t, dot(t, sub(v, o))));
            position_round(o2, q, n, v, s)
        }
    }
}

fn smooth(l: &Level, o: &mut [V3], s: f64, iters: usize, snap: Option<&[Snap]>) {
    let nv = l.v.len();
    for it in 0..iters {
        let fwd = it % 2 == 0;
        for k in 0..nv {
            let i = if fwd { k } else { nv - 1 - k };
            let (vi, ni, qi) = (l.v[i], l.n[i], l.q[i]);
            let si = s * l.r[i];
            let mut sum = o[i];
            let mut wsum = 0.0;
            for &(j, w) in &l.adj[i] {
                let j = j as usize;
                let sj = s * l.r[j];
                let (ki, kj, _) = compat_index2(vi, ni, qi, sum, si, l.v[j], l.n[j], l.q[j], o[j], sj);
                let pi = lattice_point(sum, qi, ni, ki, si);
                let pj = lattice_point(o[j], l.q[j], l.n[j], kj, sj);
                sum = scale(add(scale(pi, wsum), scale(pj, w)), 1.0 / (wsum + w));
                wsum += w;
                sum = sub(sum, scale(ni, dot(ni, sub(sum, vi))));
            }
            let sn = snap.map(|x| x[i]).unwrap_or(Snap::None);
            o[i] = apply_snap(sum, vi, ni, qi, si, sn);
        }
    }
}

/// Solve the position field at lattice spacing `s` on `m` with orientation `q` (per vertex) and per-vertex snaps.
pub fn position_field(m: &TriMesh, n: &[V3], q: &[V3], snap: &[Snap], s: f64, p: &PosParams) -> PosField {
    position_field_adaptive(m, n, q, snap, s, None, p)
}

/// As `position_field`, with a relative spacing per vertex (`rel`: vertex i's lattice spacing is s x rel[i]).
pub fn position_field_adaptive(m: &TriMesh, n: &[V3], q: &[V3], snap: &[Snap], s: f64, rel: Option<&[f64]>, p: &PosParams) -> PosField {
    let t0 = std::time::Instant::now();
    let nv = m.n_verts();
    let mut a = vec![0.0; nv];
    let mut adjm: Vec<std::collections::BTreeMap<u32, f64>> = vec![Default::default(); nv];
    for t in &m.triangles {
        let ar = 0.5 * norm(tri_normal_raw(m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]));
        for k in 0..3 {
            a[t[k] as usize] += ar / 3.0;
            let (x, y) = (t[k], t[(k + 1) % 3]);
            adjm[x as usize].insert(y, 1.0);
            adjm[y as usize].insert(x, 1.0);
        }
    }
    // the hierarchy carries the snaps only when they are applied on every level (else coarsening ignores them)
    let lsnap: Vec<Snap> = if p.snap_features && p.snap_all_levels { snap.to_vec() } else { vec![Snap::None; nv] };
    let r0: Vec<f64> = rel.map(|r| r.to_vec()).unwrap_or_else(|| vec![1.0; nv]);
    let l0 = Level { v: m.positions.clone(), n: n.to_vec(), a, q: q.to_vec(), r: r0.clone(), adj: adjm.into_iter().map(|x| x.into_iter().collect()).collect(), snap: lsnap, up: Vec::new() };
    let mut levels = vec![l0];
    let mut ups: Vec<Vec<u32>> = Vec::new();
    while levels.last().unwrap().v.len() > p.coarsest.max(1) {
        let mut c = coarsen(levels.last().unwrap());
        let up = std::mem::take(&mut c.up);
        if c.v.len() as f64 > 0.9 * levels.last().unwrap().v.len() as f64 {
            break;
        }
        ups.push(up);
        levels.push(c);
    }
    let nl = levels.len();
    let top = &levels[nl - 1];
    let coarse_snap = p.snap_features && p.snap_all_levels;
    let mut o: Vec<V3> = top.v.clone();
    if nl > 1 {
        smooth(top, &mut o, s, p.iters_coarse, if coarse_snap { Some(&top.snap) } else { None });
    }
    for li in (0..nl - 1).rev() {
        let l = &levels[li];
        let up = &ups[li];
        let mut oc: Vec<V3> = (0..l.v.len())
            .map(|i| {
                let op = o[up[i] as usize];
                let oc = sub(op, scale(l.n[i], dot(l.n[i], sub(op, l.v[i]))));
                let sn = if li == 0 { if p.snap_features { snap[i] } else { Snap::None } } else if coarse_snap { l.snap[i] } else { Snap::None };
                apply_snap(oc, l.v[i], l.n[i], l.q[i], s * l.r[i], sn)
            })
            .collect();
        let (iters, sn) = if li == 0 {
            (p.iters_fine, if p.snap_features { Some(snap) } else { None })
        } else {
            (p.iters_coarse, if coarse_snap { Some(&l.snap[..]) } else { None })
        };
        smooth(l, &mut oc, s, iters, sn);
        o = oc;
    }
    if nl == 1 {
        let sn = if p.snap_features { Some(snap) } else { None };
        smooth(&levels[0], &mut o, s, p.iters_fine, sn);
    }
    PosField { n: n.to_vec(), q: q.to_vec(), o, scale: s, rel: if rel.is_some() { r0 } else { Vec::new() }, levels: nl, seconds: t0.elapsed().as_secs_f64() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compat_index2_tiny_spacing_does_not_overflow() {
        // floor index saturates at i64::MAX; the +1 cell offset must not overflow (debug panic).
        let (n, q, o) = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let (ki, kj, d) = compat_index2([1.0, 1.0, 0.0], n, q, o, 1e-300, [1.0, 1.0, 0.0], n, q, o, 1e-300);
        assert_eq!(ki, [i64::MAX; 2]);
        assert_eq!(kj, [i64::MAX; 2]);
        assert_eq!(d, 0.0);
    }

    #[test]
    fn middle_point_lies_on_both_planes() {
        let (p0, n0) = ([0.0, 0.0, 0.0], normalize([0.0, 0.2, 1.0]));
        let (p1, n1) = ([1.0, 0.1, 0.05], normalize([0.3, 0.0, 1.0]));
        let x = middle_point(p0, n0, p1, n1);
        assert!(dot(n0, sub(x, p0)).abs() < 1e-3);
        assert!(dot(n1, sub(x, p1)).abs() < 1e-3);
    }

    fn grid(k: usize) -> TriMesh {
        let mut pos = Vec::new();
        for j in 0..k {
            for i in 0..k {
                pos.push([i as f64 / (k - 1) as f64, j as f64 / (k - 1) as f64, 0.0]);
            }
        }
        let mut tris = Vec::new();
        for j in 0..k - 1 {
            for i in 0..k - 1 {
                let a = (j * k + i) as u32;
                tris.push([a, a + 1, a + k as u32 + 1]);
                tris.push([a, a + k as u32 + 1, a + k as u32]);
            }
        }
        TriMesh::new(pos, tris)
    }

    /// Worst distance (cells) of a lattice coordinate from the lattice through `x0` along x (and through o[0] along y).
    fn drift(pf: &PosField, x0: f64, s: f64) -> (f64, f64) {
        let (mut wx, mut wy) = (0.0f64, 0.0f64);
        for o in &pf.o {
            let cx = (o[0] - x0) / s;
            let cy = (o[1] - pf.o[0][1]) / s;
            wx = wx.max((cx - cx.round()).abs());
            wy = wy.max((cy - cy.round()).abs());
        }
        (wx, wy)
    }

    /// V-FYMESHER-M3 hierarchy bug (2a): with the coarsest level at 64 vertices and the snaps only on the finest level,
    /// 40 fine sweeps left a creased plane's lattice off its crease (the reviewer: x_err 0.234 at 10 sweeps). With the
    /// hierarchy down to 1 vertex and the snaps carried up every level, 40 sweeps put the lattice on the crease.
    #[test]
    fn creased_plane_lattice_sits_on_the_crease_in_40_sweeps() {
        let m = grid(41);
        let n = vertex_normals(&m);
        let dirs = vec![[1.0, 0.0, 0.0]; m.n_faces()];
        // a crease along y at x = 0.35 (column 14): Line snaps there; spacing 0.13 (0.35 is no multiple of it)
        let x0 = 14.0 / 40.0;
        let snap: Vec<Snap> = m.positions.iter().map(|p| if (p[0] - x0).abs() < 1e-9 { Snap::Line([0.0, 1.0, 0.0]) } else { Snap::None }).collect();
        let q = vertex_orientation(&m, &n, &dirs, &snap);
        let s = 0.13;
        let fixed = position_field(&m, &n, &q, &snap, s, &PosParams::default());
        let (fx, fy) = drift(&fixed, x0, s);
        let old = PosParams { coarsest: 64, snap_all_levels: false, ..PosParams::default() };
        let before = position_field(&m, &n, &q, &snap, s, &old);
        let (bx, _) = drift(&before, x0, s);
        // red first (measured 2026-12-02): the old settings leave 0.222 cells, the fixed hierarchy 1e-14
        assert!(bx > 0.1, "the old settings no longer show the bug ({bx}): update this test");
        assert!(fx < 0.02 && fy < 0.02, "fixed hierarchy: crease drift {fx} / {fy} cells (old settings {bx})");
        assert!(fixed.levels > before.levels, "levels {} vs {}", fixed.levels, before.levels);
    }

    #[test]
    fn plane_grid_position_field_is_a_lattice() {
        // a 21 x 21 vertex grid of the unit square, field along x, spacing 0.1 x 1.7
        let k = 21;
        let mut pos = Vec::new();
        for j in 0..k {
            for i in 0..k {
                pos.push([i as f64 / (k - 1) as f64, j as f64 / (k - 1) as f64, 0.0]);
            }
        }
        let mut tris = Vec::new();
        for j in 0..k - 1 {
            for i in 0..k - 1 {
                let a = (j * k + i) as u32;
                tris.push([a, a + 1, a + k as u32 + 1]);
                tris.push([a, a + k as u32 + 1, a + k as u32]);
            }
        }
        let m = TriMesh::new(pos, tris);
        let n = vertex_normals(&m);
        let dirs = vec![[1.0, 0.0, 0.0]; m.n_faces()];
        let snap = vec![Snap::None; m.n_verts()];
        let q = vertex_orientation(&m, &n, &dirs, &snap);
        let s = 0.17;
        let pf = position_field(&m, &n, &q, &snap, s, &PosParams::default());
        // every lattice point is o0 + s * integer vector along x / y (M3 rework-1: the full hierarchy carries the
        // translation; before, 400 fine sweeps left up to ~6 % of a cell and the bound was 15 %)
        let o0 = pf.o[0];
        let mut worst = 0.0f64;
        for o in &pf.o {
            let d = sub(*o, o0);
            for c in [d[0], d[1]] {
                worst = worst.max((c / s - (c / s).round()).abs());
            }
        }
        assert!(worst < 0.02, "lattice drift {worst} cells");
    }
}
