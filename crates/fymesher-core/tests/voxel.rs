//! L4a voxel remesh + `vc_ours` ladder: watertight, manifold, one component, the outer shell only, accurate,
//! position/scale invariant, deterministic across thread counts, typed errors; L4ar: the vertex moves (projection,
//! `sharp`) create no self-intersection and no fold (checked with exact predicates written here, independent of
//! the guard in `voxel/guard.rs`), `sharp` stays within its cell + 1/2, a memory estimate refuses too fine cells.
use fymesher_core::metrics::dense_distance;
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::voxel::{vc_ladder, voxel_remesh, LadderParams, Resolution, VoxelParams, VoxelReport};
use fymesher_core::{face_visibility, hidden_share, topology_report, TriMesh, VisParams};
use std::f64::consts::PI;

// ------------------------------------------------------------------------------------------------- fixtures

fn merge(parts: &[TriMesh]) -> TriMesh {
    let mut out = TriMesh::default();
    for p in parts {
        let o = out.positions.len() as u32;
        out.positions.extend(p.positions.iter().copied());
        out.triangles.extend(p.triangles.iter().map(|t| t.map(|v| v + o)));
    }
    out
}

fn transformed(m: &TriMesh, s: f64, off: [f64; 3]) -> TriMesh {
    TriMesh::new(m.positions.iter().map(|p| [p[0] * s + off[0], p[1] * s + off[1], p[2] * s + off[2]]).collect(), m.triangles.clone())
}

fn flipped(m: &TriMesh) -> TriMesh {
    TriMesh::new(m.positions.clone(), m.triangles.iter().map(|t| [t[0], t[2], t[1]]).collect())
}

/// Every triangle gets its own three vertices (a triangle soup with every edge seam-split).
fn soup(m: &TriMesh) -> TriMesh {
    let mut out = TriMesh::default();
    for t in &m.triangles {
        let o = out.positions.len() as u32;
        out.positions.extend(t.iter().map(|&v| m.positions[v as usize]));
        out.triangles.push([o, o + 1, o + 2]);
    }
    out
}

fn boxm(lo: [f64; 3], hi: [f64; 3]) -> TriMesh {
    let c = cube(); // unit cube [0,1]^3, outward
    TriMesh::new(c.positions.iter().map(|p| [0, 1, 2].map(|k| lo[k] + p[k] * (hi[k] - lo[k]))).collect(), c.triangles)
}

/// Closed z-axis cylinder (radius r, height h, n segments), outward.
fn cylinder(r: f64, h: f64, n: usize) -> TriMesh {
    let mut pos = vec![[0.0, 0.0, 0.0], [0.0, 0.0, h]];
    for i in 0..n {
        let a = 2.0 * PI * i as f64 / n as f64;
        pos.push([r * a.cos(), r * a.sin(), 0.0]);
        pos.push([r * a.cos(), r * a.sin(), h]);
    }
    let mut t = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        let (b0, t0, b1, t1) = (2 + 2 * i as u32, 3 + 2 * i as u32, 2 + 2 * j as u32, 3 + 2 * j as u32);
        t.push([b0, b1, t1]);
        t.push([b0, t1, t0]);
        t.push([0, b1, b0]);
        t.push([1, t0, t1]);
    }
    TriMesh::new(pos, t)
}

fn torus(rr: f64, r: f64, nu: usize, nv: usize) -> TriMesh {
    let mut pos = Vec::new();
    for i in 0..nu {
        let u = 2.0 * PI * i as f64 / nu as f64;
        for j in 0..nv {
            let v = 2.0 * PI * j as f64 / nv as f64;
            pos.push([(rr + r * v.cos()) * u.cos(), (rr + r * v.cos()) * u.sin(), r * v.sin()]);
        }
    }
    let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
    let mut t = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            t.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            t.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    TriMesh::new(pos, t)
}

/// Open upper hemisphere (radius 1, rim on z = 0), outward, no cap.
fn hemisphere(nu: usize, nv: usize) -> TriMesh {
    let mut pos = vec![[0.0, 0.0, 1.0]];
    for j in 1..=nv {
        let th = 0.5 * PI * j as f64 / nv as f64;
        for i in 0..nu {
            let ph = 2.0 * PI * i as f64 / nu as f64;
            pos.push([th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()]);
        }
    }
    let ring = |j: usize, i: usize| (1 + (j - 1) * nu + (i % nu)) as u32;
    let mut t = Vec::new();
    for i in 0..nu {
        t.push([0, ring(1, i), ring(1, i + 1)]);
    }
    for j in 1..nv {
        for i in 0..nu {
            t.push([ring(j, i), ring(j + 1, i), ring(j + 1, i + 1)]);
            t.push([ring(j, i), ring(j + 1, i + 1), ring(j, i + 1)]);
        }
    }
    TriMesh::new(pos, t)
}

fn rotate_y(m: &TriMesh, deg: f64) -> TriMesh {
    let (s, c) = deg.to_radians().sin_cos();
    TriMesh::new(m.positions.iter().map(|p| [c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2]]).collect(), m.triangles.clone())
}

fn cell(c: f64) -> VoxelParams {
    VoxelParams { resolution: Resolution::Cell(c), ..Default::default() }
}

// ------------------------------------------------------------------------------------------------- checks

/// Closed, edge-manifold, consistently oriented, no pinch vertices, `comps` components, outward (positive volume).
fn check_closed(m: &TriMesh, rep: &VoxelReport, comps: usize, what: &str) {
    let t = topology_report(m);
    assert!(t.closed_manifold, "{what}: not a closed manifold: {t:?}");
    assert_eq!(t.boundary_edges + t.nonmanifold_edges + t.inconsistent_edges, 0, "{what}: {t:?}");
    assert_eq!(t.components, comps, "{what}: components {t:?}");
    let mut c = m.clone();
    assert_eq!(c.split_pinch_vertices(), 0, "{what}: pinch vertices");
    assert_eq!(rep.pinch_split, 0, "{what}");
    assert!(volume(m) > 0.0, "{what}: inward oriented (volume {})", volume(m));
}

fn volume(m: &TriMesh) -> f64 {
    m.triangles
        .iter()
        .map(|t| {
            let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        })
        .sum()
}

fn euler(m: &TriMesh) -> i64 {
    topology_report(m).euler
}

/// Two-sided Hausdorff and mean distance (input <-> output) in cells.
fn dist_cells(input: &TriMesh, out: &TriMesh, cell: f64) -> (f64, f64) {
    let d = dense_distance(input, out, 20_000);
    (d.hausdorff / cell, 0.5 * (d.ref_to_cand.mean + d.cand_to_ref.mean) / cell)
}

fn hidden_area_share(m: &TriMesh) -> f64 {
    let v = face_visibility(m, &VisParams::default()).unwrap();
    hidden_share(m, &v, 0).hidden[0].area_share
}

/// The accuracy bounds (k x cell) the tests pin, two-sided, input <-> output. Measured (release, this commit):
/// smooth surfaces (icosphere, torus) Hausdorff 0.03-0.05 cells, mean <= 0.009; with sharp edges (cylinder rims,
/// cube edges; surface nets round them, projection cannot restore them) Hausdorff 0.52-0.59 cells, mean <= 0.014.
const K_HAUSDORFF_SMOOTH: f64 = 0.25;
const K_HAUSDORFF_SHARP: f64 = 1.0;
const K_MEAN: f64 = 0.05;


// ------------------------------------------------------------------- exact self-intersection check (test helper)
// Independent of the implementation's guard: exact orientation predicates (f64 filter with Shewchuk's static error
// bounds, exact expansion arithmetic below them), closed-set tests (a touch counts).

type P3 = [f64; 3];

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}
/// e + b, exact (Grow-Expansion; zero components dropped).
fn grow(e: &[f64], b: f64) -> Vec<f64> {
    let mut q = b;
    let mut h = Vec::with_capacity(e.len() + 1);
    for &x in e {
        let (s, err) = two_sum(q, x);
        if err != 0.0 {
            h.push(err);
        }
        q = s;
    }
    if q != 0.0 || h.is_empty() {
        h.push(q);
    }
    h
}
fn esum(e: &[f64], f: &[f64]) -> Vec<f64> {
    let mut r = e.to_vec();
    for &x in f {
        r = grow(&r, x);
    }
    r
}
fn escale(e: &[f64], b: f64) -> Vec<f64> {
    let mut r = vec![0.0];
    for &x in e {
        let (p, err) = two_prod(x, b);
        r = grow(&r, err);
        r = grow(&r, p);
    }
    r
}
fn emul(e: &[f64], f: &[f64]) -> Vec<f64> {
    let mut r = vec![0.0];
    for &x in f {
        r = esum(&r, &escale(e, x));
    }
    r
}
fn eneg(e: &[f64]) -> Vec<f64> {
    e.iter().map(|x| -x).collect()
}
fn esign(e: &[f64]) -> i32 {
    // nonoverlapping expansion: the largest component decides
    let m = e.iter().fold(0.0f64, |m, &x| if x.abs() > m.abs() { x } else { m });
    if m > 0.0 {
        1
    } else if m < 0.0 {
        -1
    } else {
        0
    }
}
fn ediff(a: f64, b: f64) -> Vec<f64> {
    let (s, e) = two_sum(a, -b);
    grow(&[e], s)
}

/// Sign of det[a - d; b - d; c - d].
fn orient3d(a: P3, b: P3, c: P3, d: P3) -> i32 {
    let ad = [a[0] - d[0], a[1] - d[1], a[2] - d[2]];
    let bd = [b[0] - d[0], b[1] - d[1], b[2] - d[2]];
    let cd = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];
    let det = ad[0] * (bd[1] * cd[2] - bd[2] * cd[1]) + ad[1] * (bd[2] * cd[0] - bd[0] * cd[2]) + ad[2] * (bd[0] * cd[1] - bd[1] * cd[0]);
    let perm = ad[0].abs() * ((bd[1] * cd[2]).abs() + (bd[2] * cd[1]).abs())
        + ad[1].abs() * ((bd[2] * cd[0]).abs() + (bd[0] * cd[2]).abs())
        + ad[2].abs() * ((bd[0] * cd[1]).abs() + (bd[1] * cd[0]).abs());
    let bound = 7.771561172376103e-16 * perm;
    if det > bound {
        return 1;
    }
    if -det > bound {
        return -1;
    }
    let ad: Vec<Vec<f64>> = (0..3).map(|k| ediff(a[k], d[k])).collect();
    let bd: Vec<Vec<f64>> = (0..3).map(|k| ediff(b[k], d[k])).collect();
    let cd: Vec<Vec<f64>> = (0..3).map(|k| ediff(c[k], d[k])).collect();
    let m = |i: usize, j: usize| esum(&emul(&bd[i], &cd[j]), &eneg(&emul(&bd[j], &cd[i])));
    let t = esum(&esum(&emul(&ad[0], &m(1, 2)), &emul(&ad[1], &m(2, 0))), &emul(&ad[2], &m(0, 1)));
    esign(&t)
}

type P2 = [f64; 2];
/// Sign of (a - c) x (b - c).
fn orient2d(a: P2, b: P2, c: P2) -> i32 {
    let l = (a[0] - c[0]) * (b[1] - c[1]);
    let r = (a[1] - c[1]) * (b[0] - c[0]);
    let det = l - r;
    let bound = 3.3306690738754716e-16 * (l.abs() + r.abs());
    if det > bound {
        return 1;
    }
    if -det > bound {
        return -1;
    }
    let t = esum(&emul(&ediff(a[0], c[0]), &ediff(b[1], c[1])), &eneg(&emul(&ediff(a[1], c[1]), &ediff(b[0], c[0]))));
    esign(&t)
}

fn proj(p: P3, k: usize) -> P2 {
    match k {
        0 => [p[1], p[2]],
        1 => [p[2], p[0]],
        _ => [p[0], p[1]],
    }
}
fn on_seg2(p: P2, q: P2, x: P2) -> bool {
    // x collinear with pq: inside the closed box
    (0..2).all(|k| x[k] >= p[k].min(q[k]) && x[k] <= p[k].max(q[k]))
}
fn seg_seg2(p: P2, q: P2, a: P2, b: P2) -> bool {
    let (d1, d2, d3, d4) = (orient2d(p, q, a), orient2d(p, q, b), orient2d(a, b, p), orient2d(a, b, q));
    if d1 * d2 < 0 && d3 * d4 < 0 {
        return true;
    }
    (d1 == 0 && on_seg2(p, q, a)) || (d2 == 0 && on_seg2(p, q, b)) || (d3 == 0 && on_seg2(a, b, p)) || (d4 == 0 && on_seg2(a, b, q))
}
fn in_tri2(x: P2, a: P2, b: P2, c: P2) -> bool {
    let (s1, s2, s3) = (orient2d(a, b, x), orient2d(b, c, x), orient2d(c, a, x));
    !((s1 < 0 || s2 < 0 || s3 < 0) && (s1 > 0 || s2 > 0 || s3 > 0))
}
/// Closed segment pq vs closed triangle abc, all coplanar.
fn seg_tri_coplanar(p: P3, q: P3, a: P3, b: P3, c: P3) -> bool {
    let Some(k) = (0..3).find(|&k| orient2d(proj(a, k), proj(b, k), proj(c, k)) != 0) else { return false };
    let (p, q, a, b, c) = (proj(p, k), proj(q, k), proj(a, k), proj(b, k), proj(c, k));
    in_tri2(p, a, b, c) || in_tri2(q, a, b, c) || seg_seg2(p, q, a, b) || seg_seg2(p, q, b, c) || seg_seg2(p, q, c, a)
}
/// Closed segment pq vs closed triangle abc (exact).
fn seg_tri(p: P3, q: P3, a: P3, b: P3, c: P3) -> bool {
    let (o1, o2) = (orient3d(a, b, c, p), orient3d(a, b, c, q));
    if o1 * o2 > 0 {
        return false;
    }
    if o1 == 0 && o2 == 0 {
        return seg_tri_coplanar(p, q, a, b, c);
    }
    let (s1, s2, s3) = (orient3d(p, q, a, b), orient3d(p, q, b, c), orient3d(p, q, c, a));
    !((s1 < 0 || s2 < 0 || s3 < 0) && (s1 > 0 || s2 > 0 || s3 > 0))
}
/// Do two triangles that share no vertex touch or intersect (closed sets)?
fn tri_tri(a: [P3; 3], b: [P3; 3]) -> bool {
    (0..3).any(|k| seg_tri(a[k], a[(k + 1) % 3], b[0], b[1], b[2]) || seg_tri(b[k], b[(k + 1) % 3], a[0], a[1], a[2]))
}
/// Triangles (s, a, b) and (s, c, d) share exactly the vertex s: do they meet anywhere else?
fn tri_tri_shared_vertex(s: P3, a: P3, b: P3, c: P3, d: P3) -> bool {
    seg_tri(a, b, s, c, d) || seg_tri(c, d, s, a, b)
}
/// Triangles (s, t, a) and (t, s, b) share the edge st: is it a fold (coplanar, a and b on the same side)?
fn shared_edge_fold(s: P3, t: P3, a: P3, b: P3) -> bool {
    if orient3d(s, t, a, b) != 0 {
        return false;
    }
    let Some(k) = (0..3).find(|&k| orient2d(proj(s, k), proj(t, k), proj(a, k)) != 0) else { return true };
    orient2d(proj(s, k), proj(t, k), proj(a, k)) == orient2d(proj(s, k), proj(t, k), proj(b, k))
}

/// (self-intersecting pairs, shared-edge coplanar folds, edges with dihedral normal cos < -0.99) of a triangle mesh.
/// Pairs: no shared vertex -> any contact; one shared vertex -> contact away from it.
fn self_intersections(pos: &[P3], tris: &[[u32; 3]]) -> (usize, usize, usize) {
    use std::collections::HashMap;
    let n = tris.len();
    if n == 0 {
        return (0, 0, 0);
    }
    let p = |t: [u32; 3]| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
    let bb: Vec<(P3, P3)> = tris
        .iter()
        .map(|&t| {
            let q = p(t);
            let lo = [0, 1, 2].map(|k| q[0][k].min(q[1][k]).min(q[2][k]));
            let hi = [0, 1, 2].map(|k| q[0][k].max(q[1][k]).max(q[2][k]));
            (lo, hi)
        })
        .collect();
    let mut el = 0.0;
    for &t in tris {
        let q = p(t);
        for k in 0..3 {
            let d = [0, 1, 2].map(|i| q[k][i] - q[(k + 1) % 3][i]);
            el += (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        }
    }
    let h = (2.0 * el / (3 * n) as f64).max(1e-300);
    let key = |x: P3| [0, 1, 2].map(|k| (x[k] / h).floor() as i64);
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    for (i, (lo, hi)) in bb.iter().enumerate() {
        let (a, b) = (key(*lo), key(*hi));
        for x in a[0]..=b[0] {
            for y in a[1]..=b[1] {
                for z in a[2]..=b[2] {
                    grid.entry([x, y, z]).or_default().push(i as u32);
                }
            }
        }
    }
    let mut stamp = vec![u32::MAX; n];
    let (mut pairs, mut folds) = (0usize, 0usize);
    for i in 0..n {
        let (lo, hi) = bb[i];
        let (a, b) = (key(lo), key(hi));
        for x in a[0]..=b[0] {
            for y in a[1]..=b[1] {
                for z in a[2]..=b[2] {
                    let Some(list) = grid.get(&[x, y, z]) else { continue };
                    for &j in list {
                        let j = j as usize;
                        if j <= i || stamp[j] == i as u32 {
                            continue;
                        }
                        stamp[j] = i as u32;
                        let (lj, hj) = bb[j];
                        if (0..3).any(|k| lj[k] > hi[k] || hj[k] < lo[k]) {
                            continue;
                        }
                        let (ti, tj) = (tris[i], tris[j]);
                        let shared: Vec<u32> = ti.iter().copied().filter(|v| tj.contains(v)).collect();
                        match shared.len() {
                            0 => {
                                if tri_tri(p(ti), p(tj)) {
                                    pairs += 1;
                                }
                            }
                            1 => {
                                let s = shared[0];
                                let oi: Vec<u32> = ti.iter().copied().filter(|&v| v != s).collect();
                                let oj: Vec<u32> = tj.iter().copied().filter(|&v| v != s).collect();
                                let g = |v: u32| pos[v as usize];
                                if tri_tri_shared_vertex(g(s), g(oi[0]), g(oi[1]), g(oj[0]), g(oj[1])) {
                                    pairs += 1;
                                }
                            }
                            2 => {
                                let a = ti.iter().copied().find(|v| !tj.contains(v)).unwrap();
                                let b = tj.iter().copied().find(|v| !ti.contains(v)).unwrap();
                                let g = |v: u32| pos[v as usize];
                                if shared_edge_fold(g(shared[0]), g(shared[1]), g(a), g(b)) {
                                    folds += 1;
                                }
                            }
                            _ => folds += 1, // duplicate face
                        }
                    }
                }
            }
        }
    }
    // dihedral folds: edge-adjacent faces with normal cos < -0.99
    let nrm = |t: [u32; 3]| {
        let q = p(t);
        let (u, v) = ([0, 1, 2].map(|k| q[1][k] - q[0][k]), [0, 1, 2].map(|k| q[2][k] - q[0][k]));
        let c = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        if l > 0.0 {
            [c[0] / l, c[1] / l, c[2] / l]
        } else {
            [0.0; 3]
        }
    };
    let mut he: HashMap<(u32, u32), u32> = HashMap::new();
    for (f, t) in tris.iter().enumerate() {
        for k in 0..3 {
            he.insert((t[k], t[(k + 1) % 3]), f as u32);
        }
    }
    let mut back = 0;
    for (f, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if a < b {
                if let Some(&g) = he.get(&(b, a)) {
                    let (x, y) = (nrm(*t), nrm(tris[g as usize]));
                    if x[0] * y[0] + x[1] * y[1] + x[2] * y[2] < -0.99 {
                        back += 1;
                    }
                }
            }
            let _ = f;
        }
    }
    (pairs, folds, back)
}

/// (self-intersecting pairs, coplanar shared-edge folds, edges with normal cos < -0.99) of `m`.
fn intersections(m: &TriMesh) -> (usize, usize, usize) {
    self_intersections(&m.positions, &m.triangles)
}

fn assert_no_self_intersection(m: &TriMesh, what: &str) {
    let (pairs, folds, back) = intersections(m);
    eprintln!("{what}: {} faces, {pairs} self-intersecting pairs, {folds} coplanar folds, {back} back-to-back edges", m.n_faces());
    assert_eq!((pairs, folds, back), (0, 0, 0), "{what}: self-intersecting pairs, coplanar folds, back-to-back edges");
}

#[test]
fn exact_checker_finds_known_positives() {
    let t = |pos: Vec<[f64; 3]>, tris: Vec<[u32; 3]>| intersections(&TriMesh::new(pos, tris));
    let o = [0.0, 0.0, 0.0];
    // crossing, touching at a vertex, 1e-12 apart, shared vertex crossing / not, coplanar overlap, fold
    assert_eq!(t(vec![o, [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.5, 0.5, -1.0], [0.5, 0.5, 1.0], [3.0, 3.0, 0.1]], vec![[0, 1, 2], [3, 4, 5]]).0, 1);
    assert_eq!(t(vec![o, [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.1, 0.2, 0.0], [0.5, 0.5, 1.0], [3.0, 3.0, 1.0]], vec![[0, 1, 2], [3, 4, 5]]).0, 1);
    assert_eq!(t(vec![o, [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.1, 0.2, 1e-12], [0.5, 0.5, 1.0], [3.0, 3.0, 1.0]], vec![[0, 1, 2], [3, 4, 5]]).0, 0);
    assert_eq!(t(vec![o, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, 0.3, -1.0], [0.3, 0.3, 1.0]], vec![[0, 1, 2], [0, 3, 4]]).0, 1);
    assert_eq!(t(vec![o, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.3], [0.0, -1.0, 0.2]], vec![[0, 1, 2], [0, 3, 4]]).0, 0);
    assert_eq!(t(vec![o, [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.2, 0.2, 0.0], [0.4, 0.2, 0.0], [0.2, 0.4, 0.0]], vec![[0, 1, 2], [3, 4, 5]]).0, 1);
    assert_eq!(t(vec![o, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.5, 0.0]], vec![[0, 1, 2], [1, 0, 3]]), (0, 1, 1));
    // the voxel surfaces without vertex moves are clean (the fixtures below test the moves)
    let (o, _) = voxel_remesh(&icosphere(1.0, 3), &VoxelParams { project: false, ..cell(0.1) }).unwrap();
    assert_eq!(intersections(&o), (0, 0, 0));
}

// ------------------------------------------------------------------------------------------------- tests

#[test]
fn cube_is_closed_and_accurate_except_at_its_rounded_edges() {
    let m = boxm([0.013, 0.021, 0.007], [1.013, 1.021, 1.007]);
    let (o, r) = voxel_remesh(&m, &cell(0.05)).unwrap();
    check_closed(&o, &r, 1, "cube");
    assert_eq!(euler(&o), 2);
    let (h, mean) = dist_cells(&m, &o, 0.05);
    // surface nets round edges and corners: the faces are exact after projection, the edges sit ~1 cell inside
    assert!(mean < K_MEAN, "cube mean {mean} cells");
    assert!(h < K_HAUSDORFF_SHARP, "cube hausdorff {h} cells");
    let vol = volume(&o);
    assert!((vol - 1.0).abs() < 0.03, "cube volume {vol}");
}

#[test]
fn smooth_shapes_are_closed_genus_kept_and_within_k_cells() {
    let cases: Vec<(&str, TriMesh, f64, i64)> = vec![
        ("icosphere", icosphere(1.0, 4), 0.05, 2),
        ("cylinder", cylinder(0.5, 1.5, 96), 0.04, 2),
        ("torus", torus(1.0, 0.3, 96, 48), 0.04, 0),
    ];
    for (name, m, c, chi) in cases {
        let (o, r) = voxel_remesh(&m, &cell(c)).unwrap();
        check_closed(&o, &r, 1, name);
        assert_eq!(euler(&o), chi, "{name}: genus changed");
        let (h, mean) = dist_cells(&m, &o, c);
        eprintln!("{name}: faces {} hausdorff {h:.3} cells, mean {mean:.4} cells, projected {} rejected {}", o.n_faces(), r.projected, r.projection_rejected);
        let hk = if name == "cylinder" { K_HAUSDORFF_SHARP } else { K_HAUSDORFF_SMOOTH }; // the cylinder's rims are sharp
        assert!(h <= hk, "{name}: hausdorff {h} cells > {hk}");
        assert!(mean <= K_MEAN, "{name}: mean {mean} cells");
    }
}

#[test]
fn torus_keeps_its_genus_down_to_a_tube_of_four_cells() {
    // tube diameter 0.6: 4 to 12 cells across
    let m = torus(1.0, 0.3, 64, 32);
    for c in [0.15, 0.1, 0.05] {
        let (o, r) = voxel_remesh(&m, &cell(c)).unwrap();
        check_closed(&o, &r, 1, &format!("torus cell {c}"));
        assert_eq!(euler(&o), 0, "cell {c}");
    }
}

#[test]
fn double_shell_inner_shell_vanishes() {
    // same winding (the perf generator's double shell) and the inner shell inverted (a hollow thick shell)
    for inverted in [false, true] {
        let outer = icosphere(1.0, 4);
        let inner = transformed(&outer, 0.97, [0.0; 3]);
        let inner = if inverted { flipped(&inner) } else { inner };
        let m = merge(&[outer.clone(), inner]);
        assert!(hidden_area_share(&m) > 0.45, "fixture: the inner shell is hidden");
        let (o, r) = voxel_remesh(&m, &cell(0.05)).unwrap();
        check_closed(&o, &r, 1, "double shell");
        assert_eq!(hidden_area_share(&o), 0.0, "inverted={inverted}: an inner shell survived");
        let (ao, ai) = (o.area(), outer.area());
        assert!((ao / ai - 1.0).abs() < 0.02, "inverted={inverted}: area {ao} vs outer {ai}");
        if inverted {
            assert!(r.cavity_nodes_filled > 0, "the hollow must be filled by the exterior flood");
        }
    }
}

#[test]
fn overlapping_boxes_union_without_interior_faces() {
    let m = merge(&[boxm([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), boxm([0.5, 0.31, 0.27], [1.5, 1.31, 1.27])]);
    let (o, r) = voxel_remesh(&m, &cell(0.05)).unwrap();
    check_closed(&o, &r, 1, "two boxes");
    assert_eq!(euler(&o), 2);
    assert_eq!(hidden_area_share(&o), 0.0, "interior faces");
    // union volume: 1 + 1 - 0.5 * 0.69 * 0.73
    let want = 2.0 - 0.5 * 0.69 * 0.73;
    assert!((volume(&o) - want).abs() < 0.05 * want, "union volume {} vs {want}", volume(&o));
}

#[test]
fn open_hemisphere_closes_into_a_half_ball() {
    let m = hemisphere(64, 16);
    let (o, r) = voxel_remesh(&m, &cell(0.05)).unwrap();
    check_closed(&o, &r, 1, "hemisphere");
    assert_eq!(euler(&o), 2);
    let want = 2.0 / 3.0 * PI; // half ball
    assert!((volume(&o) - want).abs() < 0.05 * want, "half-ball volume {} vs {want}", volume(&o));
    assert!(r.leaky_lines[2] > 0, "the z lines through the opening are leaky");
    let (lo, hi) = o.bbox();
    assert!(lo[2] > -0.06 && hi[2] < 1.06, "cap stays at the rim: z {}..{}", lo[2], hi[2]);
}

#[test]
fn self_intersecting_soup_is_one_closed_union() {
    let a = icosphere(1.0, 3);
    let b = transformed(&icosphere(1.0, 3), 0.8, [0.9, 0.1, 0.05]);
    let c = rotate_y(&boxm([-1.4, -0.2, -0.25], [1.6, 0.2, 0.25]), 30.0);
    let m = soup(&merge(&[a, b, flipped(&c)])); // unwelded, one part inverted
    let (o, r) = voxel_remesh(&m, &cell(0.05)).unwrap();
    check_closed(&o, &r, 1, "soup");
    assert_eq!(hidden_area_share(&o), 0.0);
}

#[test]
fn seam_split_soup_equals_the_welded_mesh() {
    let m = icosphere(1.0, 4);
    let (a, _) = voxel_remesh(&m, &cell(0.05)).unwrap();
    let (b, rb) = voxel_remesh(&soup(&m), &cell(0.05)).unwrap();
    check_closed(&b, &rb, 1, "seam soup");
    assert_eq!(a.triangles, b.triangles, "the sign must not depend on vertex sharing");
    assert_eq!(rb.leaky_lines, [0, 0, 0], "a closed soup has no leaky line");
}

#[test]
fn thin_plate_at_the_minimum_thickness_neither_vanishes_nor_tears() {
    // thickness 1.5 cells (>= sqrt 2 = the rule), axis aligned and tilted 45 degrees about y (the worst axis)
    let c = 0.02;
    for deg in [0.0, 45.0, 30.0] {
        let plate = rotate_y(&boxm([-0.5, -0.5, -0.75 * c], [0.5, 0.5, 0.75 * c]), deg);
        let (o, r) = voxel_remesh(&plate, &cell(c)).unwrap();
        check_closed(&o, &r, 1, &format!("plate {deg}"));
        assert_eq!(euler(&o), 2, "plate {deg}: torn (holes)");
        let ratio = o.area() / plate.area();
        assert!(ratio > 0.9 && ratio < 1.2, "plate {deg}: area ratio {ratio}");
    }
}

#[test]
fn offset_and_scale_do_not_change_the_result() {
    let m = icosphere(1.0, 4);
    let p = VoxelParams { resolution: Resolution::Faces(20_000), ..Default::default() };
    let (a, ra) = voxel_remesh(&m, &p).unwrap();
    for (s, off) in [(1.0, [1e6, -2e6, 3e6]), (0.001, [0.0; 3]), (0.001, [1e3, 1e3, -1e3])] {
        let (b, rb) = voxel_remesh(&transformed(&m, s, off), &p).unwrap();
        assert_eq!(a.n_faces(), b.n_faces(), "scale {s} offset {off:?}");
        assert!((rb.cell / s - ra.cell).abs() < 1e-9 * ra.cell);
        let back = transformed(&b, 1.0 / s, [-off[0] / s, -off[1] / s, -off[2] / s]);
        let d = dense_distance(&a, &back, 5_000);
        assert!(d.hausdorff < 1e-6 * ra.cell.max(1e-12) + 1e-6, "scale {s} offset {off:?}: hausdorff {} (cell {})", d.hausdorff, ra.cell);
    }
}

#[test]
fn deterministic_for_1_and_16_threads() {
    let m = soup(&merge(&[icosphere(1.0, 4), transformed(&icosphere(1.0, 3), 0.6, [0.7, 0.2, 0.1])]));
    let p = VoxelParams { resolution: Resolution::Cell(0.03), sharp: true, ..Default::default() };
    let run = |n: usize| {
        rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| voxel_remesh(&m, &p).unwrap().0)
    };
    let (a, b, c) = (run(1), run(16), run(16));
    let bits = |x: &TriMesh| x.positions.iter().flat_map(|p| p.map(f64::to_bits)).collect::<Vec<_>>();
    assert_eq!(a.triangles, b.triangles);
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(bits(&b), bits(&c));
    let lp = LadderParams { budgets: vec![2000, 500], ..Default::default() };
    let l = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| vc_ladder(&m, &lp).unwrap().1);
    let (x, y) = (l(1), l(16));
    for ((mx, _), (my, _)) in x.iter().zip(&y) {
        assert_eq!(mx.triangles, my.triangles);
        assert_eq!(bits(mx), bits(my));
    }
}

#[test]
fn sharp_switch_puts_cube_corners_back() {
    let m = boxm([0.013, 0.021, 0.007], [1.013, 1.021, 1.007]);
    let (soft, _) = voxel_remesh(&m, &cell(0.05)).unwrap();
    let (sharp, r) = voxel_remesh(&m, &VoxelParams { sharp: true, ..cell(0.05) }).unwrap();
    check_closed(&sharp, &r, 1, "sharp cube");
    assert!(r.sharp_moved > 0);
    let (hs, _) = dist_cells(&m, &soft, 0.05);
    let (hq, _) = dist_cells(&m, &sharp, 0.05);
    eprintln!("cube hausdorff: soft {hs:.3} cells, sharp {hq:.3} cells");
    assert!(hq < 0.5 * hs, "the QEF must recover the edges: {hq} vs {hs}");
}

#[test]
fn ladder_hits_the_budgets_and_stays_closed() {
    let m = torus(1.0, 0.3, 128, 64);
    let p = LadderParams { budgets: vec![500, 2000, 8000, 1999], ..Default::default() };
    let (vr, lods) = vc_ladder(&m, &p).unwrap();
    assert!(vr.faces_out >= 8 * 8000 / 2, "the voxel surface oversamples the largest budget: {}", vr.faces_out);
    for (lod, r) in &lods {
        assert!(r.closed_manifold, "budget {}: {r:?}", r.budget);
        assert_eq!(r.components, 1);
        let want = if r.budget % 2 == 1 { r.budget - 1 } else { r.budget };
        assert_eq!(lod.n_faces(), want, "budget {}", r.budget);
        assert_eq!(euler(lod), 0, "budget {}: genus", r.budget);
    }
}

#[test]
fn typed_errors_on_empty_degenerate_and_bad_params() {
    use fymesher_core::Error;
    let inv = |r: fymesher_core::Result<(TriMesh, VoxelReport)>, needle: &str| match r {
        Err(Error::Invalid(s)) => assert!(s.contains(needle), "{s:?} lacks {needle:?}"),
        Err(e) => panic!("wrong error type: {e}"),
        Ok(_) => panic!("expected an error containing {needle:?}"),
    };
    let p = VoxelParams::default();
    inv(voxel_remesh(&TriMesh::default(), &p), "no faces");
    inv(voxel_remesh(&TriMesh::new(vec![[0.0; 3]; 3], vec![[0, 1, 2]]), &p), "degenerate");
    inv(voxel_remesh(&TriMesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [f64::NAN, 0.0, 0.0]], vec![[0, 1, 2]]), &p), "not finite");
    inv(voxel_remesh(&TriMesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 5]]), &p), "missing vertex");
    // a lone open sheet encloses nothing
    let sheet = TriMesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2], [0, 2, 3]]);
    inv(voxel_remesh(&sheet, &cell(0.05)), "encloses no volume");
    inv(voxel_remesh(&icosphere(1.0, 2), &cell(1e-5)), "cap");
    inv(voxel_remesh(&icosphere(1.0, 2), &cell(-1.0)), "cell");
    inv(voxel_remesh(&icosphere(1.0, 2), &VoxelParams { resolution: Resolution::Faces(0), ..Default::default() }), "faces");
    match vc_ladder(&icosphere(1.0, 2), &LadderParams { budgets: vec![], ..Default::default() }) {
        Err(Error::Invalid(s)) => assert!(s.contains("budgets")),
        _ => panic!("empty budgets"),
    }
}

#[test]
fn box_missing_two_adjacent_faces_closes_by_the_third_axis() {
    // -x and -z faces removed: the x and z lines through the solid are leaky (one crossing each) and abstain;
    // the y lines still cross two faces and decide (a forced vote of the leaky lines would say "outside")
    let c = boxm([0.013, 0.021, 0.007], [1.013, 1.021, 1.007]);
    let keep: Vec<[u32; 3]> = c
        .triangles
        .iter()
        .copied()
        .filter(|t| {
            let n = fymesher_core::math::tri_normal_raw(c.positions[t[0] as usize], c.positions[t[1] as usize], c.positions[t[2] as usize]);
            !(n[0] < -0.5 * fymesher_core::math::norm(n) || n[2] < -0.5 * fymesher_core::math::norm(n))
        })
        .collect();
    assert_eq!(keep.len(), 8);
    let m = TriMesh::new(c.positions.clone(), keep);
    let (o, r) = voxel_remesh(&m, &cell(0.05)).unwrap();
    check_closed(&o, &r, 1, "open box");
    assert!(r.leaky_lines[0] > 0 && r.leaky_lines[2] > 0 && r.leaky_lines[1] == 0, "{:?}", r.leaky_lines);
    assert!((volume(&o) - 1.0).abs() < 0.05, "volume {}", volume(&o));
}

#[test]
fn cubes_touching_at_a_corner_split_the_corner_vertex() {
    // two cubes sharing only the corner (1,1,1): the voxel cell there holds two sheets (two vertices, not a pinch)
    let a = boxm([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = boxm([1.0, 1.0, 1.0], [2.0, 2.0, 2.0]);
    // at this cell the corner cell holds nodes of both cubes on its diagonal (asserted: split_cells > 0)
    let c = 1.0 / 20.381966011250105;
    let (o, r) = voxel_remesh(&merge(&[a, b]), &VoxelParams { project: false, ..cell(c) }).unwrap();
    assert!(r.split_cells > 0, "no multi-sheet cell: the fixture does not exercise the split");
    check_closed(&o, &r, 2, "corner contact");
}

#[test]
fn cubes_touching_along_an_edge_stay_manifold() {
    let a = boxm([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let b = boxm([1.0, 1.0, 0.0], [2.0, 2.0, 1.0]);
    let c = 1.0 / 20.381966011250105;
    let (o, r) = voxel_remesh(&merge(&[a, b]), &VoxelParams { project: false, ..cell(c) }).unwrap();
    let t = topology_report(&o);
    assert!(t.closed_manifold, "{t:?}");
    assert_eq!(r.pinch_split, 0);
}

// ------------------------------------------------------------------- L4ar: vertex moves never self-intersect

/// Rotation of `m` by `deg` about the unit `axis` through the origin (Rodrigues).
fn rotate(m: &TriMesh, axis: [f64; 3], deg: f64) -> TriMesh {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let k = axis.map(|x| x / l);
    let (s, c) = deg.to_radians().sin_cos();
    let pos = m
        .positions
        .iter()
        .map(|p| {
            let kxp = [k[1] * p[2] - k[2] * p[1], k[2] * p[0] - k[0] * p[2], k[0] * p[1] - k[1] * p[0]];
            let kp = k[0] * p[0] + k[1] * p[1] + k[2] * p[2];
            [0, 1, 2].map(|i| p[i] * c + kxp[i] * s + k[i] * kp * (1.0 - c))
        })
        .collect();
    TriMesh::new(pos, m.triangles.clone())
}

/// Box with centre `o`, half sizes `h` and axes `u`, `v`, `w` (orthonormal, right-handed).
fn oriented_box(o: [f64; 3], h: [f64; 3], u: [f64; 3], v: [f64; 3], w: [f64; 3]) -> TriMesh {
    let c = cube();
    let pos = c
        .positions
        .iter()
        .map(|p| {
            let (a, b, d) = ((2.0 * p[0] - 1.0) * h[0], (2.0 * p[1] - 1.0) * h[1], (2.0 * p[2] - 1.0) * h[2]);
            [0, 1, 2].map(|k| o[k] + a * u[k] + b * v[k] + d * w[k])
        })
        .collect();
    TriMesh::new(pos, c.triangles)
}

/// Unit icosphere (subdivision 4) with the faces whose centre lies above z = 0 within `r` of the z axis removed.
fn holed_sphere(r: f64) -> TriMesh {
    let s = icosphere(1.0, 4);
    let keep: Vec<[u32; 3]> = s
        .triangles
        .iter()
        .copied()
        .filter(|t| {
            let c = [0, 1, 2].map(|k| t.iter().map(|&v| s.positions[v as usize][k]).sum::<f64>() / 3.0);
            !(c[2] > 0.0 && (c[0] * c[0] + c[1] * c[1]).sqrt() < r)
        })
        .collect();
    TriMesh::new(s.positions.clone(), keep)
}

#[test]
fn holed_sphere_projection_makes_no_fold() {
    // the review's fold: two vertices projected onto the same point of the rim, two coincident back-to-back faces
    let m = holed_sphere(0.35);
    let (o, r) = voxel_remesh(&m, &cell(0.05)).unwrap();
    check_closed(&o, &r, 1, "holed sphere");
    eprintln!("holed sphere: projected {} rejected {} backed off {}", r.projected, r.projection_rejected, r.projection_backed_off);
    assert_no_self_intersection(&o, "holed sphere");
}

#[test]
fn sub_cell_planks_make_no_self_intersection() {
    // planks 0.9 and 0.8 cells thick (private scan A's planks are ~0.86 cells), tilted off the grid axes; before the
    // guard `sharp` folded the 0.9 one back to back (17 / 8 degrees) and crossed 8 face pairs on the 0.8 one
    let c = 0.02;
    for (th, a1, a2) in [(0.9, 17.0, 8.0), (0.9, 10.0, 5.0), (0.8, 15.0, 60.0)] {
        let plank = boxm([-0.5, -0.2, -0.5 * th * c], [0.5, 0.2, 0.5 * th * c]);
        let plank = rotate(&rotate(&plank, [0.0, 1.0, 0.0], a1), [1.0, 0.0, 0.0], a2);
        let (nets, _) = voxel_remesh(&plank, &VoxelParams { project: false, ..cell(c) }).unwrap();
        let nets_back = intersections(&nets).2;
        for sharp in [false, true] {
            let (o, r) = voxel_remesh(&plank, &VoxelParams { sharp, ..cell(c) }).unwrap();
            assert!(topology_report(&o).closed_manifold);
            let what = format!("plank {th} cells at {a1}/{a2} deg, sharp={sharp}, {} components", r.components);
            if th >= 0.9 {
                assert_no_self_intersection(&o, &what);
            } else {
                // below a cell, plain surface nets (no vertex move) already has one back-to-back ridge edge here
                // (outside the documented range: >= 1.42 cells); the moves must add no pair and no fold to it
                let (pairs, folds, back) = intersections(&o);
                eprintln!("{what}: {pairs} pairs, {folds} coplanar folds, {back} back-to-back edges (surface nets: {nets_back})");
                assert_eq!((pairs, folds), (0, 0), "{what}");
                assert!(back <= nets_back, "{what}: the moves added back-to-back edges ({back} > {nets_back})");
            }
        }
    }
}

#[test]
fn stacked_boxes_sharp_make_no_self_intersection() {
    // the synthetic set's stacked_boxes_00 design (two boxes, the top one off-centre, both tilted a few degrees)
    let (u, v, w) = ([0.979868, 0.199639, 0.001814], [-0.199206, 0.978266, -0.057553], [-0.013264, 0.056033, 0.998341]);
    let ortho = |u: [f64; 3], v: [f64; 3]| {
        let n = |a: [f64; 3]| {
            let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            a.map(|x| x / l)
        };
        let u = n(u);
        let d = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        let v = n([v[0] - d * u[0], v[1] - d * u[1], v[2] - d * u[2]]);
        let w = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        (u, v, w)
    };
    let _ = w;
    let (u, v, w) = ortho(u, v);
    let (u2, v2, w2) = ortho([0.979472, 0.200597, 0.019902], [-0.199266, 0.978410, -0.054833]);
    let a = oriented_box([0.001635, -0.11198, 0.325739], [0.8, 0.587879, 0.3], u, v, w);
    let b = oriented_box([0.133524, 0.057648, 0.92277], [0.4, 0.3, 0.3], u2, v2, w2);
    let m = merge(&[a, b]);
    for c in [0.02, 0.0273] {
        let (o, r) = voxel_remesh(&m, &VoxelParams { sharp: true, ..cell(c) }).unwrap();
        check_closed(&o, &r, 1, "stacked boxes");
        eprintln!("stacked boxes cell {c}: sharp moved {} rejected {}", r.sharp_moved, r.sharp_rejected);
        assert_no_self_intersection(&o, &format!("stacked boxes sharp, cell {c}"));
    }
}

#[test]
fn cubes_touching_at_a_corner_sharp_make_no_self_intersection() {
    let m = merge(&[boxm([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), boxm([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])]);
    for c in [0.05, 1.0 / 20.381966011250105] {
        let (o, r) = voxel_remesh(&m, &VoxelParams { sharp: true, ..cell(c) }).unwrap();
        check_closed(&o, &r, 2, "corner contact sharp");
        assert_no_self_intersection(&o, &format!("corner contact sharp, cell {c}"));
    }
}

#[test]
fn plate_tilted_along_the_space_diagonal_sharp_makes_no_self_intersection() {
    // 1.5 cells thick, normal along (1, 1, 1), spun 10 degrees in its plane
    let c = 0.02;
    let plate = rotate(&boxm([-0.5, -0.5, -0.75 * c], [0.5, 0.5, 0.75 * c]), [0.0, 0.0, 1.0], 10.0);
    let plate = rotate(&rotate(&plate, [0.0, 1.0, 0.0], 54.735_610_317_245_35), [0.0, 0.0, 1.0], 45.0);
    let (o, r) = voxel_remesh(&plate, &VoxelParams { sharp: true, ..cell(c) }).unwrap();
    check_closed(&o, &r, 1, "diagonal plate sharp");
    assert_no_self_intersection(&o, "diagonal plate sharp");
}

// ------------------------------------------------------------------- L4ar: sign rule, QEF clamp, memory, budgets

#[test]
fn duplicated_holed_sphere_needs_winding_not_parity() {
    // a sphere with a hole plus a coincident copy of itself (same orientation): the winding number is 2 inside,
    // so parity would call the inside outside on every non-leaky line and nothing would be enclosed
    let h = holed_sphere(0.15);
    let m = merge(&[h.clone(), h]);
    let (o, r) = voxel_remesh(&m, &cell(0.05)).unwrap();
    check_closed(&o, &r, 1, "duplicated holed sphere");
    let want = 4.0 / 3.0 * PI;
    assert!((volume(&o) - want).abs() < 0.05 * want, "volume {} vs the ball's {want}", volume(&o));
}

/// Convex mesh from its vertices and faces, every face turned to point away from the centroid.
fn convex(pos: Vec<[f64; 3]>, tris: Vec<[u32; 3]>) -> TriMesh {
    let c = [0, 1, 2].map(|k| pos.iter().map(|p| p[k]).sum::<f64>() / pos.len() as f64);
    let tris = tris
        .into_iter()
        .map(|t| {
            let (a, b, d) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            let n = fymesher_core::math::tri_normal_raw(a, b, d);
            let out = (0..3).map(|k| n[k] * (a[k] - c[k])).sum::<f64>();
            if out >= 0.0 {
                t
            } else {
                [t[0], t[2], t[1]]
            }
        })
        .collect();
    TriMesh::new(pos, tris)
}

#[test]
fn sharp_vertices_stay_within_their_cell_plus_half() {
    // a 40-degree wedge (near its edge the QEF minimiser, the edge line, lies cells away), the cube, the stacked
    // boxes; the vertex order is that of plain surface nets, so each sharp vertex is compared with its own cell
    let (s, c) = 20f64.to_radians().sin_cos();
    let wedge = convex(
        vec![[0.0, -0.5, 0.0], [c, -0.5, s], [c, -0.5, -s], [0.0, 0.5, 0.0], [c, 0.5, s], [c, 0.5, -s]],
        vec![[0, 1, 2], [3, 4, 5], [0, 1, 4], [0, 4, 3], [0, 2, 5], [0, 5, 3], [1, 2, 5], [1, 5, 4]],
    );
    let wedge = rotate(&wedge, [0.3, 1.0, 0.2], 17.0);
    let cube = rotate(&boxm([0.013, 0.021, 0.007], [1.013, 1.021, 1.007]), [1.0, 2.0, 3.0], 11.0);
    for (name, m, cs) in [("wedge", wedge, 0.03), ("cube", cube, 0.05)] {
        let p = VoxelParams { project: false, ..cell(cs) };
        let (nets, rn) = voxel_remesh(&m, &p).unwrap();
        let (sharp, rs) = voxel_remesh(&m, &VoxelParams { sharp: true, ..p }).unwrap();
        check_closed(&sharp, &rs, 1, name);
        assert_eq!(nets.triangles, sharp.triangles, "{name}: same surface nets connectivity");
        assert!(rs.sharp_moved > 0, "{name}: nothing moved");
        let g = |q: [f64; 3]| [0, 1, 2].map(|k| (q[k] - rn.grid_origin[k]) / rn.cell);
        let mut worst: f64 = 0.0;
        for (n, x) in nets.positions.iter().zip(&sharp.positions) {
            let (n, x) = (g(*n), g(*x));
            for k in 0..3 {
                // the surface nets vertex is inside its cell [c, c + 1] (on a face: either cell)
                let (lo, hi) = ((n[k] - 1e-9).floor(), (n[k] + 1e-9).floor() + 1.0);
                worst = worst.max(lo - 0.5 - x[k]).max(x[k] - hi - 0.5);
            }
        }
        eprintln!("{name}: sharp moved {}, worst excursion beyond cell + 1/2: {worst:.3} cells", rs.sharp_moved);
        assert!(worst <= 1e-9, "{name}: a sharp vertex left its cell + 1/2 by {worst} cells");
        assert_no_self_intersection(&sharp, &format!("{name} sharp"));
    }
}

#[test]
fn memory_estimate_refuses_a_too_fine_cell() {
    let m = boxm([0.0; 3], [1.0; 3]);
    let small = |c: f64| VoxelParams { max_faces: 10_000, ..cell(c) };
    // 3 x 6 / 0.05^2 = 7,200 estimated faces: under the bound
    let (_, r) = voxel_remesh(&m, &small(0.05)).unwrap();
    assert!((r.estimated_faces - 7200.0).abs() < 1.0, "{}", r.estimated_faces);
    match voxel_remesh(&m, &small(0.01)) {
        Err(fymesher_core::Error::Invalid(s)) => assert!(s.contains("memory bound"), "{s}"),
        Err(e) => panic!("wrong error type: {e}"),
        Ok((o, _)) => panic!("expected the memory bound to refuse cell 0.01 (180,000 estimated faces), got {} faces", o.n_faces()),
    }
}

/// icosphere (level 4) plus `k` nested hidden copies (same winding): the visible area of the single shell
fn nested(k: usize) -> TriMesh {
    let base = icosphere(1.0, 4);
    let mut parts = vec![base.clone()];
    for i in 0..k {
        let r = 0.4 + 0.585 * i as f64 / k.max(1) as f64;
        let mut c = base.clone();
        for q in c.positions.iter_mut() {
            *q = [q[0] * r, q[1] * r, q[2] * r];
        }
        parts.push(c);
    }
    merge(&parts)
}

#[test]
fn memory_bound_counts_hidden_faces() {
    // same visible area and the same face estimate; the nested input has 21x the crossings and is refused
    let small = |c: f64| VoxelParams { max_crossings: 40_000, ..cell(c) };
    let (_, r1) = voxel_remesh(&nested(0), &small(0.05)).unwrap();
    assert!(r1.estimated_crossings > 5_000.0 && r1.estimated_crossings < 40_000.0, "{}", r1.estimated_crossings);
    let act: usize = r1.crossings.iter().sum();
    assert!((r1.estimated_crossings / act as f64 - 1.0).abs() < 0.05, "estimate {} vs actual {act}", r1.estimated_crossings);
    let m = nested(20);
    let r = voxel_remesh(&m, &small(0.05));
    match r {
        Err(fymesher_core::Error::Invalid(s)) => assert!(s.contains("memory bound") && s.contains("crossings"), "{s}"),
        Err(e) => panic!("wrong error type: {e}"),
        Ok((_, rep)) => panic!("the nested input must be refused (estimated {})", rep.estimated_crossings),
    }
    // the same nested input runs under the default bound
    assert!(voxel_remesh(&m, &cell(0.05)).is_ok());
}

#[test]
fn ladder_refuses_budgets_below_four() {
    for b in [vec![1], vec![500, 3]] {
        match vc_ladder(&icosphere(1.0, 2), &LadderParams { budgets: b.clone(), ..Default::default() }) {
            Err(fymesher_core::Error::Invalid(s)) => assert!(s.contains("below 4"), "{s}"),
            _ => panic!("budgets {b:?} must be refused"),
        }
    }
    let (_, lods) = vc_ladder(&icosphere(1.0, 2), &LadderParams { budgets: vec![4], ..Default::default() }).unwrap();
    assert_eq!(lods[0].0.n_faces(), 4);
}

#[test]
fn guard_lets_projection_reach_flat_facets_at_a_fine_cell() {
    // a coarse icosphere (1,280 flat facets) at a cell 1/40 of its radius: many vertices project onto the same facet,
    // so neighbouring faces become coplanar; the guard must not read coplanar neighbours as touching (an earlier
    // tolerance on orientation volumes refused 30 % of these moves; exact contacts: none)
    let m = icosphere(1.0, 3);
    let (o, r) = voxel_remesh(&m, &cell(0.025)).unwrap();
    check_closed(&o, &r, 1, "fine icosphere");
    eprintln!("fine icosphere: {} vertices, projected {} backed off {} short {} guard {:?}", r.vertices, r.projected, r.projection_backed_off, r.projection_rejected, r.guard);
    assert!(r.projection_backed_off + r.projection_rejected <= r.vertices / 1000, "the guard refused coplanar moves: {r:?}");
    let (h, _) = dist_cells(&m, &o, 0.025);
    assert!(h <= K_HAUSDORFF_SMOOTH, "hausdorff {h} cells");
    assert_no_self_intersection(&o, "fine icosphere");
}

/// REV-FYM-L4as M1: an open cloud of closed bubbles. Each bubble is closed (extracted) but no ray sees most of them, so the
/// visible-area estimate stays under `max_faces` while the real surface cells (2 faces each) are over it.
#[test]
fn memory_bound_counts_surface_cells_of_hidden_bubbles() {
    let base = icosphere(0.04, 1);
    let mut parts = Vec::new();
    for i in 0..6 {
        for j in 0..6 {
            for k in 0..6 {
                let mut c = base.clone();
                for q in c.positions.iter_mut() {
                    *q = [q[0] + 0.2 * i as f64, q[1] + 0.2 * j as f64, q[2] + 0.2 * k as f64];
                }
                parts.push(c);
            }
        }
    }
    let m = merge(&parts);
    let ok = voxel_remesh(&m, &cell(0.02)).unwrap().1;
    assert!(ok.estimated_faces < 20_000_000.0);
    let mf = (ok.surface_cells as f64 * 1.5) as usize; // between the visible-area estimate's view and 2 x cells
    let mf = mf.max((ok.estimated_faces as usize) + 1);
    assert!(2.0 * ok.surface_cells as f64 > mf as f64, "test setup: {} cells, estimate {}", ok.surface_cells, ok.estimated_faces);
    match voxel_remesh(&m, &VoxelParams { max_faces: mf, ..cell(0.02) }) {
        Err(fymesher_core::Error::Invalid(s)) => assert!(s.contains("surface cells"), "{s}"),
        Err(e) => panic!("wrong error type: {e}"),
        Ok(_) => panic!("the bubble cloud must be refused by the surface-cell bound (max_faces {mf})"),
    }
}

/// REV-FYM-L4at probe: the default crossings bound is 3e8 (lead decision S2). 201 nested level-2 shells at cell 0.0024
/// estimate about 3.4e8 crossings: refused before any grid allocation, and the message names the bound.
#[test]
fn rev_probe_default_crossings_bound_is_3e8() {
    let base = icosphere(1.0, 2);
    let mut parts = Vec::new();
    for i in 0..201 {
        let r = 1.0 - 0.6 * i as f64 / 200.0;
        let mut c = base.clone();
        for q in c.positions.iter_mut() {
            *q = [q[0] * r, q[1] * r, q[2] * r];
        }
        parts.push(c);
    }
    match voxel_remesh(&merge(&parts), &cell(0.0024)) {
        Err(fymesher_core::Error::Invalid(s)) => assert!(s.contains("crossings") && s.contains("bound is 3.000e8"), "{s}"),
        Err(e) => panic!("wrong error type: {e}"),
        Ok((_, rep)) => panic!("must be refused (estimated {} crossings)", rep.estimated_crossings),
    }
}

/// FYM-L4au S1: `estimated_crossings` is a fixed-order sum, so it is bit-identical run to run and across rayon pool sizes.
/// (With the old parallel `.sum()` this could differ, but only by chance; a mutant is not reliably RED.)
#[test]
fn estimated_crossings_is_bit_identical_across_runs_and_pools() {
    let mut parts = Vec::new();
    for i in 0..40 {
        let r = 1.0 - 0.6 * i as f64 / 40.0;
        let mut c = icosphere(1.0, 3);
        for q in c.positions.iter_mut() {
            *q = [q[0] * r + 0.001 * i as f64, q[1] * r, q[2] * r * 1.0003];
        }
        parts.push(c);
    }
    let m = merge(&parts);
    let l1_area: f64 = m
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| m.positions[v as usize]);
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            0.5 * (cr[0].abs() + cr[1].abs() + cr[2].abs())
        })
        .sum();
    let expected = l1_area / (0.05 * 0.05);
    let run = || voxel_remesh(&m, &cell(0.05)).unwrap().1.estimated_crossings.to_bits();
    let pool = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(run);
    let first = run();
    let got = f64::from_bits(first);
    let rel_err = (got - expected).abs() / expected;
    assert!(got.is_finite() && rel_err <= 1e-10, "estimated_crossings {got} vs analytic {expected} (rel_err={rel_err})");
    for _ in 0..3 {
        assert_eq!(run(), first);
    }
    assert_eq!(pool(1), first);
    assert_eq!(pool(4), first);
    assert_eq!(pool(7), first);
}

// ------------------------------------------------------------------------------ FYM-FIX348: thin double shells

/// A closed, rock-like double wall on a lat-long grid: outer surface, inner surface `wall` inside it, and a rim
/// joining the two around every removed patch (`keep(theta, phi)` false), as image-to-3D generators make them.
/// theta = 0 is +z.
fn shell(wall: f64, keep: impl Fn(f64, f64) -> bool) -> TriMesh {
    let (nu, nv) = (96usize, 64usize);
    let id = |i: usize, j: usize, inner: bool| ((j * nu + i % nu) * 2 + usize::from(inner)) as u32;
    let mut pos = Vec::new();
    for j in 0..=nv {
        let t = PI * j as f64 / nv as f64;
        for i in 0..nu {
            let p = 2.0 * PI * i as f64 / nu as f64;
            let r = 1.0 + 0.04 * (3.0 * p).sin() * (4.0 * t).sin();
            let d = [t.sin() * p.cos(), t.sin() * p.sin(), t.cos()];
            pos.push(d.map(|x| x * r));
            pos.push(d.map(|x| x * (r - wall)));
        }
    }
    let kept = |i: usize, j: usize| keep(PI * (j as f64 + 0.5) / nv as f64, 2.0 * PI * ((i % nu) as f64 + 0.5) / nu as f64);
    let mut t = Vec::new();
    for j in 0..nv {
        for i in 0..nu {
            if !kept(i, j) {
                continue;
            }
            let q = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)];
            let o = q.map(|(i, j)| id(i, j, false));
            let n = q.map(|(i, j)| id(i, j, true));
            t.extend([[o[0], o[1], o[2]], [o[0], o[2], o[3]], [n[0], n[2], n[1]], [n[0], n[3], n[2]]]);
            // rim: an edge whose other side is removed (or a pole)
            // (the poles are points, not edges: no rim there)
            let nb = [kept(i + nu - 1, j), j + 1 >= nv || kept(i, j + 1), kept(i + 1, j), j == 0 || kept(i, j - 1)];
            for (e, &joined) in nb.iter().enumerate() {
                if !joined {
                    let (a, b) = (e, (e + 1) % 4);
                    t.extend([[o[b], o[a], n[a]], [o[b], n[a], n[b]]]);
                }
            }
        }
    }
    TriMesh::new(pos, t)
}

fn solid(c: f64) -> VoxelParams {
    VoxelParams { solid: true, ..cell(c) }
}

/// One solid body, no inner wall: one closed component of genus 0 whose volume is the outer ball's.
fn check_solid_ball(m: &TriMesh, what: &str) -> f64 {
    let c = 0.05; // wall 0.01 = 0.2 cells
    let (o, r) = voxel_remesh(m, &solid(c)).unwrap();
    check_closed(&o, &r, 1, what);
    assert_eq!(r.nonpositive_components, 0, "{what}");
    assert_eq!(euler(&o), 2, "{what}: euler");
    let ball = 4.0 / 3.0 * PI;
    assert!((volume(&o) / ball - 1.0).abs() < 0.08, "{what}: volume {} vs {ball}", volume(&o));
    let lp = LadderParams { budgets: vec![1200, 500], voxel: solid(c), ..Default::default() };
    for (lod, rep) in vc_ladder(m, &lp).unwrap().1 {
        assert!(lod.n_faces() <= rep.budget, "{what}: {} faces for {}", lod.n_faces(), rep.budget);
        assert!(rep.closed_manifold && rep.components == 1, "{what}: {rep:?}");
        assert!(volume(&lod) > 0.9 * ball * 0.95, "{what}: LOD volume {}", volume(&lod));
    }
    volume(&o)
}

/// The body as built, then turned by 17 and 45 degrees about two axes.
fn turned(m: &TriMesh) -> Vec<(String, TriMesh)> {
    let mut out = vec![("0 deg".to_string(), m.clone())];
    for (axis, deg) in [([1.0, 0.0, 0.0], 17.0), ([1.0, 0.0, 0.0], 45.0), ([1.0, 1.0, 0.0], 17.0), ([1.0, 1.0, 0.0], 45.0)] {
        out.push((format!("{deg} deg about {axis:?}"), rotate(m, axis, deg)));
    }
    out
}

/// [`check_solid_ball`] at every angle, with the same volume within 2 percent.
fn check_solid_ball_turned(m: &TriMesh, what: &str) {
    let mut v0 = 0.0;
    for (at, m) in turned(m) {
        let v = check_solid_ball(&m, &format!("{what}, {at}"));
        if v0 == 0.0 {
            v0 = v;
        }
        assert!((v / v0 - 1.0).abs() < 0.02, "{what}, {at}: volume {v} vs {v0}");
    }
}

fn holed_shell() -> TriMesh {
    // three holes about 4 cells wide
    shell(0.01, |t, p| {
        ![(1.2f64, 0.5f64), (1.9, 2.6), (0.7, 4.4)].iter().any(|h| (t - h.0).abs() < 0.1 && (p - h.1).abs() < 0.1)
    })
}

/// The bottom cap below theta = 150 degrees is missing (about 20 cells wide).
fn bottomless_shell() -> TriMesh {
    shell(0.01, |t, _| t < PI * 150.0 / 180.0)
}

#[test]
fn fix348_closed_thin_shell_is_a_solid_body() {
    check_solid_ball(&shell(0.01, |_, _| true), "closed shell");
}

#[test]
fn fix348_thin_shell_with_holes_is_a_solid_body_at_every_angle() {
    check_solid_ball_turned(&holed_shell(), "holed shell");
}

#[test]
fn fix348_thin_shell_open_at_the_bottom_is_a_solid_body_at_every_angle() {
    check_solid_ball_turned(&bottomless_shell(), "open bottom");
}

#[test]
fn fix348_thin_tube_stays_a_tube_at_every_angle() {
    // a thin-walled tube open at both ends
    for (at, m) in turned(&shell(0.01, |t, _| t > 0.5 && t < PI - 0.5)) {
        let (o, r) = voxel_remesh(&m, &solid(0.05)).unwrap();
        check_closed(&o, &r, 1, &at);
        assert_eq!(euler(&o), 0, "{at}: the channel stays");
    }
}

/// Without `solid` nothing is filled; the report says into how many pieces the thin shell breaks.
#[test]
fn fix348_without_solid_nothing_is_filled_and_the_pieces_are_reported() {
    for (what, m) in [("holed", holed_shell()), ("bottomless", bottomless_shell())] {
        let (_, r) = voxel_remesh(&m, &cell(0.05)).unwrap();
        assert_eq!(r.shell_nodes_filled, 0, "{what}");
        assert!(r.thin_shell_pieces > 1, "{what}: {}", r.thin_shell_pieces);
        let (_, r) = voxel_remesh(&m, &solid(0.05)).unwrap();
        assert!(r.shell_nodes_filled > 0 && r.thin_shell_pieces == 0, "{what}");
    }
    let (_, r) = voxel_remesh(&shell(0.2, |t, _| t > PI * 0.5), &cell(0.05)).unwrap();
    assert_eq!(r.thin_shell_pieces, 0, "thick bowl");
}

#[test]
fn fix348_true_openings_stay_open() {
    let c = 0.05;
    let ball = 4.0 / 3.0 * PI;
    // a bowl with a wall 4 cells thick
    let (o, r) = voxel_remesh(&shell(0.2, |t, _| t > PI * 0.5), &solid(c)).unwrap();
    check_closed(&o, &r, 1, "bowl");
    assert_eq!(r.shell_nodes_filled, 0, "bowl");
    assert!(volume(&o) < 0.3 * ball, "bowl filled: {}", volume(&o));
    // a room with a doorway, walls 4 cells thick
    let (o, r) = voxel_remesh(&shell(0.2, |t, p| !((t - PI * 0.5).abs() < 0.5 && p < 1.0)), &solid(c)).unwrap();
    check_closed(&o, &r, 1, "doorway");
    assert!(volume(&o) < 0.6 * ball, "doorway filled: {}", volume(&o));
    // a solid ring, and a hollow thin-walled ring: the hole stays
    for (name, m) in [("ring", torus(1.0, 0.3, 64, 32)), ("thin ring", merge(&[torus(1.0, 0.3, 64, 32), flipped(&torus(1.0, 0.29, 64, 32))]))] {
        let (o, r) = voxel_remesh(&m, &solid(c)).unwrap();
        check_closed(&o, &r, 1, name);
        assert_eq!(euler(&o), 0, "{name}");
    }
}
