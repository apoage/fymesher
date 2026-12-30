//! Low-triangle stand-ins for small visible parts (FYM-MP1): a convex hull or an oriented box.
//!
//! Used by `decimate.qem_multipart` with `part_fallback = hull|box`: a part whose budget share is too small for QEM to
//! keep (every part has a floor, so many parts stall far above the budget) is replaced by its convex hull (when the hull
//! has at most `max_tris` faces) or by a PCA-oriented bounding box (12 triangles). Both are deterministic, pure functions
//! of the vertex set (no thread dependence, no randomness).

#![warn(missing_docs)]

use crate::math::{cross, dot, norm, sub, V3};
use crate::mesh::TriMesh;
use std::collections::HashMap;

fn is_simple_horizon(horizon: &[(usize, usize)], next_v: &mut [usize]) -> bool {
    let mut ok = horizon.len() >= 3;
    for &(a, b) in horizon { ok &= std::mem::replace(&mut next_v[a], b) == usize::MAX; }
    let start = horizon.first().map_or(0, |e| e.0);
    let mut cur = start;
    for step in 0..horizon.len() {
        if !ok { break; }
        cur = next_v[cur];
        ok = cur != usize::MAX && (cur != start || step + 1 == horizon.len());
    }
    for &(a, _) in horizon { next_v[a] = usize::MAX; }
    ok && cur == start
}

/// Convex hull of `pts` as an outward-wound triangle mesh, or `None` when the points are (nearly) coplanar / too few,
/// or any coordinate is not finite. Incremental construction in point-index order with outside sets, a visible-region
/// walk and an edge -> face map (FYM-RT4; was O(n * F^2)): a 20,000-point sphere cloud takes 0.15 s (was 10.3 s).
pub fn convex_hull(pts: &[V3]) -> Option<TriMesh> {
    if pts.len() < 4 || pts.iter().any(|p| p.iter().any(|c| !c.is_finite())) {
        return None;
    }
    let mut lo = pts[0];
    let mut hi = pts[0];
    for p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let diag = norm(sub(hi, lo));
    if diag <= 0.0 {
        return None;
    }
    let eps = 1e-9 * diag;
    // initial tetrahedron: farthest pair on the longest axis, then the point farthest from that line, then from the plane
    let axis = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])).then(b.cmp(&a)))?;
    let i0 = (0..pts.len()).min_by(|&a, &b| pts[a][axis].total_cmp(&pts[b][axis]).then(a.cmp(&b)))?;
    let i1 = (0..pts.len()).max_by(|&a, &b| pts[a][axis].total_cmp(&pts[b][axis]).then(b.cmp(&a)))?;
    let d01 = sub(pts[i1], pts[i0]);
    let i2 = (0..pts.len()).max_by(|&a, &b| {
        norm(cross(d01, sub(pts[a], pts[i0]))).total_cmp(&norm(cross(d01, sub(pts[b], pts[i0])))).then(b.cmp(&a))
    })?;
    let n012 = cross(d01, sub(pts[i2], pts[i0]));
    if norm(n012) <= eps * diag {
        return None;
    }
    let i3 = (0..pts.len()).max_by(|&a, &b| {
        dot(n012, sub(pts[a], pts[i0])).abs().total_cmp(&dot(n012, sub(pts[b], pts[i0])).abs()).then(b.cmp(&a))
    })?;
    let h = dot(n012, sub(pts[i3], pts[i0])) / norm(n012);
    if h.abs() <= eps {
        return None;
    }
    let mut faces: Vec<[usize; 3]> = if h > 0.0 {
        // i3 is on the +normal side of (i0,i1,i2): that face must point away from it
        vec![[i0, i2, i1], [i0, i1, i3], [i1, i2, i3], [i2, i0, i3]]
    } else {
        vec![[i0, i1, i2], [i0, i3, i1], [i1, i3, i2], [i2, i3, i0]]
    };
    // FYM-RT4: points are inserted in index order exactly as before (same visibility predicate `signed > eps`), but
    // (1) every not-yet-inserted point sits in the outside set of ONE face it sees (none = inside: skipped, as the old
    // full scan skipped it), (2) the visible region is found by a walk over face neighbours from that face, and (3) a
    // directed edge -> face map gives each edge's twin in O(1) (the old code scanned all faces per edge: O(n * F^2)).
    let signed = |f: &[usize; 3], p: V3| -> f64 {
        let n = cross(sub(pts[f[1]], pts[f[0]]), sub(pts[f[2]], pts[f[0]]));
        dot(n, sub(p, pts[f[0]])) / norm(n).max(f64::MIN_POSITIVE)
    };
    let (mut alive, mut alive_n) = (vec![true; faces.len()], faces.len());
    let mut edge_face: HashMap<(usize, usize), usize> = HashMap::with_capacity(4 * pts.len().min(1 << 20));
    for (fi, f) in faces.iter().enumerate() {
        for k in 0..3 {
            edge_face.insert((f[k], f[(k + 1) % 3]), fi);
        }
    }
    // outside[f] = points (ascending index) assigned to face f; owner[p] = the face p is assigned to (usize::MAX: none)
    let mut outside: Vec<Vec<usize>> = vec![Vec::new(); faces.len()];
    let mut owner: Vec<usize> = vec![usize::MAX; pts.len()];
    for (pi, &p) in pts.iter().enumerate() {
        if [i0, i1, i2, i3].contains(&pi) {
            continue;
        }
        if let Some(fi) = (0..faces.len()).find(|&fi| signed(&faces[fi], p) > eps) {
            outside[fi].push(pi);
            owner[pi] = fi;
        }
    }
    let (mut mark, mut vmark, mut next_v) = (vec![0u32; faces.len()], vec![0u32; pts.len()], vec![usize::MAX; pts.len()]);
    let mut stamp: u32 = 0;
    for pi in 0..pts.len() {
        let start = owner[pi];
        if start == usize::MAX || !alive[start] {
            continue;
        }
        let p = pts[pi];
        stamp += 1;
        // walk the visible region from the owning face (visible = signed > eps, the old predicate)
        let mut visible: Vec<usize> = vec![start];
        mark[start] = stamp;
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        let mut qi = 0;
        while qi < visible.len() {
            let fi = visible[qi];
            qi += 1;
            let f = faces[fi];
            for k in 0..3 {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                let gi = *edge_face.get(&(b, a)).expect("closed hull: every edge has a twin");
                if mark[gi] == stamp {
                    continue;
                }
                if signed(&faces[gi], p) > eps {
                    mark[gi] = stamp;
                    visible.push(gi);
                }
            }
        }
        // the horizon: edges of visible faces whose twin face stays (checked after the walk: the visible set is final)
        for &fi in &visible {
            let f = faces[fi];
            for k in 0..3 {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                if mark[edge_face[&(b, a)]] != stamp {
                    horizon.push((a, b));
                }
            }
        }
        // FYM-RT4v: f32-coplanar CAD plates can pinch `visible`; grow the surviving back-side disk so its complement is a disk.
        if !is_simple_horizon(&horizon, &mut next_v) {
            let Some(f0) = (0..faces.len()).filter(|&fi| alive[fi])
                .min_by(|&a, &b| signed(&faces[a], p).total_cmp(&signed(&faces[b], p)).then(a.cmp(&b))) else { continue };
            if signed(&faces[f0], p) > eps { owner[pi] = usize::MAX; continue; }
            stamp += 1;
            let (us, mut un) = (stamp, 1usize);
            mark[f0] = us;
            for v in faces[f0] { vmark[v] = us; }
            let mut cands: Vec<usize> = (0..3).map(|k| edge_face[&(faces[f0][(k + 1) % 3], faces[f0][k])]).collect();
            while !cands.is_empty() {
                let (mut moved, mut next) = (false, Vec::new());
                for gi in cands {
                    if mark[gi] == us || signed(&faces[gi], p) > eps { continue; }
                    let gf = faces[gi];
                    let m: u8 = (0..3).fold(0, |a, k| a | (((mark[edge_face[&(gf[(k + 1) % 3], gf[k])]] == us) as u8) << k));
                    let ok = un + 1 < alive_n && (m.count_ones() == 2 || (m.count_ones() == 1 && vmark[gf[(m.trailing_zeros() as usize + 2) % 3]] != us));
                    if ok {
                        mark[gi] = us; un += 1; moved = true;
                        for v in gf { vmark[v] = us; }
                        next.extend((0..3).map(|k| edge_face[&(gf[(k + 1) % 3], gf[k])]));
                    } else { next.push(gi); }
                }
                if !moved { break; }
                cands = next;
            }
            stamp += 1;
            visible = (0..faces.len()).filter(|&fi| alive[fi] && mark[fi] != us).collect();
            for &fi in &visible { mark[fi] = stamp; }
            horizon = visible.iter().flat_map(|&fi| { let f = faces[fi]; (0..3).map(move |k| (f[k], f[(k + 1) % 3])) })
                .filter(|&(a, b)| mark[edge_face[&(b, a)]] != stamp).collect();
        }
        let mut orphans: Vec<usize> = Vec::new();
        for &fi in &visible {
            alive[fi] = false; alive_n -= 1;
            let f = faces[fi];
            for k in 0..3 {
                edge_face.remove(&(f[k], f[(k + 1) % 3]));
            }
            orphans.append(&mut outside[fi]);
        }
        let first_new = faces.len();
        for (a, b) in horizon {
            let fi = faces.len();
            faces.push([a, b, pi]);
            alive.push(true); alive_n += 1;
            outside.push(Vec::new());
            mark.push(0);
            edge_face.insert((a, b), fi);
            edge_face.insert((b, pi), fi);
            edge_face.insert((pi, a), fi);
        }
        // re-assign the not-yet-inserted points of the removed faces to the first new face they see (none = inside)
        orphans.sort_unstable();
        for q in orphans {
            owner[q] = usize::MAX;
            if q <= pi {
                continue;
            }
            if let Some(fi) = (first_new..faces.len()).find(|&fi| signed(&faces[fi], pts[q]) > eps) {
                outside[fi].push(q);
                owner[q] = fi;
            }
        }
    }
    let faces: Vec<[usize; 3]> = faces.iter().zip(&alive).filter(|(_, &a)| a).map(|(f, _)| *f).collect();
    let mut used: Vec<usize> = faces.iter().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();
    let positions: Vec<V3> = used.iter().map(|&i| pts[i]).collect();
    let tris: Vec<[u32; 3]> = faces
        .iter()
        .map(|f| {
            let m = |i: usize| used.binary_search(&i).expect("hull vertex") as u32;
            [m(f[0]), m(f[1]), m(f[2])]
        })
        .collect();
    Some(TriMesh::new(positions, tris))
}

/// Jacobi eigenvectors of a symmetric 3x3 matrix (columns of the returned matrix, unsorted).
fn jacobi3(mut a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        let (mut p, mut q, mut big) = (0, 1, 0.0f64);
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            if a[i][j].abs() > big {
                big = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if big < 1e-18 {
            break;
        }
        let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
        let t = if theta == 0.0 { 1.0 } else { t };
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;
        for row in a.iter_mut() {
            let (akp, akq) = (row[p], row[q]);
            row[p] = c * akp - s * akq;
            row[q] = s * akp + c * akq;
        }
        for k in 0..3 {
            let (apk, aqk) = (a[p][k], a[q][k]);
            a[p][k] = c * apk - s * aqk;
            a[q][k] = s * apk + c * aqk;
        }
        for row in v.iter_mut() {
            let (vp, vq) = (row[p], row[q]);
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }
    v
}

/// PCA-oriented bounding box of `pts` as 8 vertices / 12 outward-wound triangles; `None` for no points or non-finite
/// coordinates, and also `None` when finite inputs overflow (any computed box coordinate or extent is non-finite).
/// Degenerate (flat / linear) point sets give a flat box of the same 12 triangles.
pub fn oriented_box(pts: &[V3]) -> Option<TriMesh> {
    if pts.is_empty() || pts.iter().any(|p| p.iter().any(|c| !c.is_finite())) {
        return None;
    }
    let n = pts.len() as f64;
    let mut mean = [0.0; 3];
    for p in pts {
        for k in 0..3 {
            mean[k] += p[k] / n;
        }
    }
    let mut cov = [[0.0; 3]; 3];
    for p in pts {
        let d = sub(*p, mean);
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j] / n;
            }
        }
    }
    let ev = jacobi3(cov);
    let axes: [V3; 3] = [0, 1, 2].map(|c| {
        let a = [ev[0][c], ev[1][c], ev[2][c]];
        let l = norm(a);
        if l > 0.0 { [a[0] / l, a[1] / l, a[2] / l] } else { [1.0, 0.0, 0.0] }
    });
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pts {
        for k in 0..3 {
            let t = dot(sub(*p, mean), axes[k]);
            lo[k] = lo[k].min(t);
            hi[k] = hi[k].max(t);
        }
    }
    let mut verts: Vec<V3> = Vec::with_capacity(8);
    for i in 0..8usize {
        let (x, y, z) = (if i & 1 == 0 { lo[0] } else { hi[0] }, if i & 2 == 0 { lo[1] } else { hi[1] }, if i & 4 == 0 { lo[2] } else { hi[2] });
        verts.push([
            mean[0] + axes[0][0] * x + axes[1][0] * y + axes[2][0] * z,
            mean[1] + axes[0][1] * x + axes[1][1] * y + axes[2][1] * z,
            mean[2] + axes[0][2] * x + axes[1][2] * y + axes[2][2] * z,
        ]);
    }
    // finite inputs can still overflow (extents near f64::MAX): refuse rather than leak non-finite coordinates
    if lo.iter().chain(hi.iter()).any(|c| !c.is_finite()) || verts.iter().any(|v| v.iter().any(|c| !c.is_finite())) {
        return None;
    }
    // 12 triangles, wound outward with respect to the box centre (checked per face so axis handedness never matters)
    let quads: [[u32; 4]; 6] = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
    let centre = [
        verts.iter().map(|v| v[0]).sum::<f64>() / 8.0,
        verts.iter().map(|v| v[1]).sum::<f64>() / 8.0,
        verts.iter().map(|v| v[2]).sum::<f64>() / 8.0,
    ];
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(12);
    for q in quads {
        let (a, b, c) = (verts[q[0] as usize], verts[q[1] as usize], verts[q[2] as usize]);
        let nrm = cross(sub(b, a), sub(c, a));
        let outward = dot(nrm, sub(a, centre)) >= 0.0;
        if outward {
            tris.push([q[0], q[1], q[2]]);
            tris.push([q[0], q[2], q[3]]);
        } else {
            tris.push([q[0], q[2], q[1]]);
            tris.push([q[0], q[3], q[2]]);
        }
    }
    Some(TriMesh::new(verts, tris))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polish10_oriented_box_overflowing_coordinates_give_none_not_nan() {
        let big = 1e200;
        let pts: Vec<V3> = vec![[-big, -big, -big], [big, -big, 0.0], [-big, big, 0.0], [big, big, big]];
        match oriented_box(&pts) {
            None => {}
            Some(m) => assert!(m.positions.iter().all(|p| p.iter().all(|c| c.is_finite()))),
        }
    }

    fn volume(m: &TriMesh) -> f64 {
        m.triangles
            .iter()
            .map(|t| dot(m.positions[t[0] as usize], cross(m.positions[t[1] as usize], m.positions[t[2] as usize])) / 6.0)
            .sum()
    }

    fn cube() -> Vec<V3> {
        (0..8).map(|i| [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64]).collect()
    }

    // FYM-RT4: the pre-RT4 hull (linear twin scan, O(n * F^2)), kept verbatim as the equality reference.
    fn convex_hull_reference(pts: &[V3]) -> Option<TriMesh> {
        if pts.len() < 4 || pts.iter().any(|p| p.iter().any(|c| !c.is_finite())) {
            return None;
        }
        let mut lo = pts[0];
        let mut hi = pts[0];
        for p in pts {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let diag = norm(sub(hi, lo));
        if diag <= 0.0 {
            return None;
        }
        let eps = 1e-9 * diag;
        // initial tetrahedron: farthest pair on the longest axis, then the point farthest from that line, then from the plane
        let axis = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])).then(b.cmp(&a)))?;
        let i0 = (0..pts.len()).min_by(|&a, &b| pts[a][axis].total_cmp(&pts[b][axis]).then(a.cmp(&b)))?;
        let i1 = (0..pts.len()).max_by(|&a, &b| pts[a][axis].total_cmp(&pts[b][axis]).then(b.cmp(&a)))?;
        let d01 = sub(pts[i1], pts[i0]);
        let i2 = (0..pts.len()).max_by(|&a, &b| {
            norm(cross(d01, sub(pts[a], pts[i0]))).total_cmp(&norm(cross(d01, sub(pts[b], pts[i0])))).then(b.cmp(&a))
        })?;
        let n012 = cross(d01, sub(pts[i2], pts[i0]));
        if norm(n012) <= eps * diag {
            return None;
        }
        let i3 = (0..pts.len()).max_by(|&a, &b| {
            dot(n012, sub(pts[a], pts[i0])).abs().total_cmp(&dot(n012, sub(pts[b], pts[i0])).abs()).then(b.cmp(&a))
        })?;
        let h = dot(n012, sub(pts[i3], pts[i0])) / norm(n012);
        if h.abs() <= eps {
            return None;
        }
        let mut faces: Vec<[usize; 3]> = if h > 0.0 {
            // i3 is on the +normal side of (i0,i1,i2): that face must point away from it
            vec![[i0, i2, i1], [i0, i1, i3], [i1, i2, i3], [i2, i0, i3]]
        } else {
            vec![[i0, i1, i2], [i0, i3, i1], [i1, i3, i2], [i2, i3, i0]]
        };
        let signed = |f: &[usize; 3], p: V3| -> f64 {
            let n = cross(sub(pts[f[1]], pts[f[0]]), sub(pts[f[2]], pts[f[0]]));
            dot(n, sub(p, pts[f[0]])) / norm(n).max(f64::MIN_POSITIVE)
        };
        for (pi, &p) in pts.iter().enumerate() {
            if [i0, i1, i2, i3].contains(&pi) {
                continue;
            }
            let vis: Vec<bool> = faces.iter().map(|f| signed(f, p) > eps).collect();
            if !vis.iter().any(|&v| v) {
                continue;
            }
            let mut horizon: Vec<(usize, usize)> = Vec::new();
            for (fi, f) in faces.iter().enumerate() {
                if !vis[fi] {
                    continue;
                }
                for k in 0..3 {
                    let (a, b) = (f[k], f[(k + 1) % 3]);
                    // the edge is on the horizon when its twin (b, a) belongs to a face that stays
                    let twin_stays = faces.iter().enumerate().any(|(gi, g)| {
                        !vis[gi] && (0..3).any(|j| g[j] == b && g[(j + 1) % 3] == a)
                    });
                    if twin_stays {
                        horizon.push((a, b));
                    }
                }
            }
            let mut next: Vec<[usize; 3]> = faces.iter().enumerate().filter(|(i, _)| !vis[*i]).map(|(_, f)| *f).collect();
            for (a, b) in horizon {
                next.push([a, b, pi]);
            }
            faces = next;
        }
        let mut used: Vec<usize> = faces.iter().flatten().copied().collect();
        used.sort_unstable();
        used.dedup();
        let positions: Vec<V3> = used.iter().map(|&i| pts[i]).collect();
        let tris: Vec<[u32; 3]> = faces
            .iter()
            .map(|f| {
                let m = |i: usize| used.binary_search(&i).expect("hull vertex") as u32;
                [m(f[0]), m(f[1]), m(f[2])]
            })
            .collect();
        Some(TriMesh::new(positions, tris))
    }

    /// Deterministic LCG in [0, 1) (no rand dependency).
    fn lcg(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    /// `n` points: `on_sphere` -> every point on the unit sphere (all are hull vertices: the hard case), else in a box.
    fn cloud(n: usize, seed: u64, on_sphere: bool) -> Vec<V3> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                let p = [lcg(&mut s) - 0.5, lcg(&mut s) - 0.5, lcg(&mut s) - 0.5];
                if on_sphere {
                    let l = norm(p).max(1e-12);
                    [p[0] / l, p[1] / l, p[2] / l]
                } else {
                    [2.0 * p[0], 0.7 * p[1], 1.3 * p[2]]
                }
            })
            .collect()
    }

    fn vertex_set(m: &TriMesh) -> Vec<[u64; 3]> {
        let mut v: Vec<[u64; 3]> = m.positions.iter().map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]).collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn rt4_hull_equals_reference_on_small_clouds() {
        // 5 small clouds (3 in a box with interior points, 2 on a sphere): same vertex set and volume as the old code
        for (i, (n, sphere)) in [(12usize, false), (60, false), (300, false), (40, true), (200, true)].iter().enumerate() {
            let pts = cloud(*n, 17 + i as u64, *sphere);
            let new = convex_hull(&pts).expect("hull");
            let old = convex_hull_reference(&pts).expect("reference hull");
            assert_eq!(vertex_set(&new), vertex_set(&old), "cloud {i}: vertex set differs");
            assert_eq!(new.n_faces(), old.n_faces(), "cloud {i}: face count differs");
            let (vn, vo) = (volume(&new), volume(&old));
            assert!((vn - vo).abs() <= 1e-12 * vo.abs().max(1.0), "cloud {i}: volume {vn} vs {vo}");
            assert!(vn > 0.0, "cloud {i}: outward winding");
            assert_eq!(new.n_verts() as i64 - (3 * new.n_faces() / 2) as i64 + new.n_faces() as i64, 2);
        }
    }

    #[test]
    fn rt4_hull_of_20000_points_is_fast() {
        // FYM-RT4: the old twin scan was O(n * F^2) (multipart_hull_fallback hit the 900 s timeout on 6/30 set-v2 cells)
        let pts = cloud(20_000, 7, true);
        let t0 = std::time::Instant::now();
        let h = convex_hull(&pts).expect("hull");
        let secs = t0.elapsed().as_secs_f64();
        eprintln!("rt4: 20,000-point sphere hull: {secs:.3} s, {} vertices, {} faces", h.n_verts(), h.n_faces());
        assert!(secs < 5.0, "20,000-point hull took {secs:.2} s (limit 5 s)");
        assert!(h.n_verts() > 19_000, "hull vertices {}", h.n_verts());
        assert_eq!(h.n_verts() as i64 - (3 * h.n_faces() / 2) as i64 + h.n_faces() as i64, 2);
        assert!((volume(&h) - 4.0 / 3.0 * std::f64::consts::PI).abs() < 0.01, "volume {}", volume(&h));
    }

    #[test]
    fn hull_of_cube_with_interior_points_is_the_cube() {
        let mut p = cube();
        p.push([0.5, 0.5, 0.5]);
        p.push([0.2, 0.7, 0.4]);
        let h = convex_hull(&p).expect("hull");
        assert!((volume(&h) - 1.0).abs() < 1e-12, "volume {}", volume(&h));
        assert_eq!(h.n_verts(), 8);
        // closed 2-manifold: V - E + F = 2 with E = 3F/2
        assert_eq!(h.n_verts() as i64 - (3 * h.n_faces() / 2) as i64 + h.n_faces() as i64, 2);
    }

    #[test]
    fn hull_refuses_flat_and_tiny_sets() {
        assert!(convex_hull(&[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]).is_none());
        let flat: Vec<V3> = (0..6).map(|i| [i as f64, (i * i) as f64, 0.0]).collect();
        assert!(convex_hull(&flat).is_none());
        assert!(convex_hull(&[[f64::NAN, 0.0, 0.0], [1.0; 3], [2.0; 3], [3.0, 0.0, 1.0]]).is_none());
    }

    #[test]
    fn oriented_box_of_rotated_slab_is_tight_and_outward() {
        // a 4 x 2 x 1 slab rotated 30 deg about z: the oriented box recovers volume 8, the AABB would not
        let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let pts: Vec<V3> = (0..8)
            .map(|i| {
                let (x, y, z) = (4.0 * (i & 1) as f64, 2.0 * ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64);
                [c * x - s * y, s * x + c * y, z]
            })
            .collect();
        let b = oriented_box(&pts).expect("box");
        assert_eq!(b.n_faces(), 12);
        assert!((volume(&b) - 8.0).abs() < 1e-9, "volume {}", volume(&b));
    }

    #[test]
    fn oriented_box_refuses_finite_inputs_that_overflow() {
        let m = f64::MAX;
        assert!(oriented_box(&[[-m, 0.0, 0.0], [m, 1.0, 1.0], [m, 2.0, 0.0]]).is_none());
    }

    #[test]
    fn oriented_box_ordinary_slab_is_finite_and_scaled_tetra_is_stable() {
        let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let slab: Vec<V3> = (0..8)
            .map(|i| {
                let (x, y, z) = (4.0 * (i & 1) as f64, 2.0 * ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64);
                [c * x - s * y, s * x + c * y, z]
            })
            .collect();
        let b = oriented_box(&slab).expect("box");
        assert!(b.positions.iter().all(|p| p.iter().all(|v| v.is_finite())));
        let tet: Vec<V3> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
        let a = oriented_box(&tet).expect("box");
        let b2 = oriented_box(&tet).expect("box");
        assert_eq!(a.positions, b2.positions);
        assert_eq!(a.triangles, b2.triangles);
        assert_eq!(a.triangles.len(), 12);
        assert!(a.positions.iter().all(|p| p.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn box_of_degenerate_points_is_still_twelve_triangles() {
        let b = oriented_box(&[[0.0; 3], [1.0, 0.0, 0.0]]).expect("box");
        assert_eq!(b.n_faces(), 12);
        assert!(oriented_box(&[]).is_none());
    }
}
