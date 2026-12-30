//! FYM-L5a: tests for per-face visibility weights and locked vertices in `decimate` (`DecimateParams::{face_weights, locked}`,
//! `try_decimate`, `try_decimate_detailed`), the `decimate.qem_vis` module, and `builtin:decimate-vis`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use fymesher_core::asset::{Analysis, AnalysisKey, AnalysisKind, Asset, Provenance};
use fymesher_core::decimate::{decimate, try_decimate, DecimateParams};
use fymesher_core::drivers::decimate::{decimate as driver_decimate, DecimateMode};
use fymesher_core::math::{dist, norm};
use fymesher_core::metrics::{bench_score, BenchParams};
use fymesher_core::module::{run_step, Inputs};
use fymesher_core::modules::decimate_vis::{
    visibility_weight, DEFAULT_VIS_HIGH, DEFAULT_VIS_LOW, DEFAULT_W_FLOOR,
};
use fymesher_core::primitives::{grid, icosphere};
use fymesher_core::registry::Registry;
use fymesher_core::router::{apply_set, builtin_recipe, execute, parse_recipe_str, plan_recipe, ExecOpts};
use fymesher_core::{face_visibility, io, topology_report, Error, TriMesh, VisParams, Visibility};
use serde_json::json;

fn temp_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_qem_vis_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

fn join(a: &TriMesh, b: &TriMesh, map_b: impl Fn([f64; 3]) -> [f64; 3]) -> TriMesh {
    let off = a.positions.len() as u32;
    let mut pos = a.positions.clone();
    pos.extend(b.positions.iter().map(|&p| map_b(p)));
    let mut tri = a.triangles.clone();
    tri.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    TriMesh::new(pos, tri)
}

/// Double-shell icosphere matching `scripts/perf/double_shell_ico.py`: outer radius 1.0, inner radius 0.97 (same winding).
fn double_shell(sub: u32) -> TriMesh {
    let o = icosphere(1.0, sub);
    join(&o, &o, |p| [p[0] * 0.97, p[1] * 0.97, p[2] * 0.97])
}

/// Subdivided cube `[-0.5, 0.5]^3` with `n x n` quads per face (12 * n^2 triangles, sharp 90-deg creases).
fn grid_cube(n: usize) -> TriMesh {
    let mut idx: BTreeMap<(usize, usize, usize), u32> = BTreeMap::new();
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tri = Vec::new();
    let mut vid = |c: (usize, usize, usize), pos: &mut Vec<[f64; 3]>| -> u32 {
        *idx.entry(c).or_insert_with(|| {
            pos.push([c.0 as f64 / n as f64 - 0.5, c.1 as f64 / n as f64 - 0.5, c.2 as f64 / n as f64 - 0.5]);
            (pos.len() - 1) as u32
        })
    };
    for axis in 0..3 {
        for side in [0usize, n] {
            for i in 0..n {
                for j in 0..n {
                    let at = |a: usize, b: usize| {
                        let mut c = [0usize; 3];
                        c[axis] = side;
                        c[(axis + 1) % 3] = a;
                        c[(axis + 2) % 3] = b;
                        (c[0], c[1], c[2])
                    };
                    let q = [
                        vid(at(i, j), &mut pos),
                        vid(at(i + 1, j), &mut pos),
                        vid(at(i + 1, j + 1), &mut pos),
                        vid(at(i, j + 1), &mut pos),
                    ];
                    if side == 0 {
                        tri.push([q[0], q[2], q[1]]);
                        tri.push([q[0], q[3], q[2]]);
                    } else {
                        tri.push([q[0], q[1], q[2]]);
                        tri.push([q[0], q[2], q[3]]);
                    }
                }
            }
        }
    }
    TriMesh::new(pos, tri)
}

/// Non-convex genus-1 torus (`R = 1.0, r = 0.35`) with seeded 2% radial perturbation; 0 hidden faces (`min(score) > 0.25`).
fn noisy_torus() -> TriMesh {
    let (nu, nv) = (48usize, 24usize);
    let (big, small) = (1.0, 0.35);
    let mut st = 42u64;
    let mut rnd = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    };
    let mut pos = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (u, v) = (i as f64 / nu as f64 * std::f64::consts::TAU, j as f64 / nv as f64 * std::f64::consts::TAU);
            let r = small * (1.0 + 0.04 * rnd());
            pos.push([(big + r * v.cos()) * u.cos(), (big + r * v.cos()) * u.sin(), r * v.sin()]);
        }
    }
    let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
    let mut tri = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
            tri.push([a, b, c]);
            tri.push([a, c, d]);
        }
    }
    TriMesh::new(pos, tri)
}

fn assert_meshes_bit_identical(a: &TriMesh, b: &TriMesh, what: &str) {
    assert_eq!(a.positions.len(), b.positions.len(), "{what}: vertex count differs");
    assert_eq!(a.triangles, b.triangles, "{what}: triangles differ");
    for (i, (pa, pb)) in a.positions.iter().zip(&b.positions).enumerate() {
        assert_eq!(pa.map(f64::to_bits), pb.map(f64::to_bits), "{what}: vertex {i} bits differ: {pa:?} vs {pb:?}");
    }
}

fn run_builtin_on_mesh(name: &str, mesh: &TriMesh, budget: usize) -> (TriMesh, Vec<fymesher_core::Report>, Vec<u8>) {
    let reg = Registry::builtin();
    let mut rec = builtin_recipe(name).unwrap();
    apply_set(&mut rec, &format!("budget.tris={budget}")).unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    let dir = temp_dir(name);
    let mut asset = Asset::from_mesh(mesh.clone(), Provenance::Synthetic);
    let sum = execute(&plan, &mut asset, &reg, ExecOpts { out_dir: Some(&dir), ..ExecOpts::default() }).unwrap();
    let glb_bytes = std::fs::read(dir.join("out.glb")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let out = asset.tri().unwrap().clone();
    let reports = sum.steps.into_iter().filter_map(|s| s.report).collect();
    (out, reports, glb_bytes)
}

/// Keep faces matching `keep`, compacting vertices in first-use order.
fn submesh_faces(m: &TriMesh, keep: impl Fn(usize) -> bool) -> TriMesh {
    let mut map = vec![u32::MAX; m.positions.len()];
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for (f, &t) in m.triangles.iter().enumerate() {
        if !keep(f) {
            continue;
        }
        let nt = t.map(|vi| {
            let v = vi as usize;
            if map[v] == u32::MAX {
                map[v] = pos.len() as u32;
                pos.push(m.positions[v]);
            }
            map[v]
        });
        tri.push(nt);
    }
    TriMesh::new(pos, tri)
}

// ------------------------------------------------------------------- exact self-intersection check (from tests/voxel.rs)
// Exact Shewchuk-expansion orientation predicates (`orient3d` / `orient2d`) checking closed-set triangle-triangle
// crossings/contacts, coplanar shared-edge folds, and back-to-back dihedral edges (`cos < -0.99`).

type P3 = [f64; 3];
type P2 = [f64; 2];

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}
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
fn orient3d(a: P3, b: P3, c: P3, d: P3) -> i32 {
    let ad = [a[0] - d[0], a[1] - d[1], a[2] - d[2]];
    let bd = [b[0] - d[0], b[1] - d[1], b[2] - d[2]];
    let cd = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];
    let det = ad[0] * (bd[1] * cd[2] - bd[2] * cd[1])
        + ad[1] * (bd[2] * cd[0] - bd[0] * cd[2])
        + ad[2] * (bd[0] * cd[1] - bd[1] * cd[0]);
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
fn proj2(p: P3, k: usize) -> P2 {
    match k {
        0 => [p[1], p[2]],
        1 => [p[2], p[0]],
        _ => [p[0], p[1]],
    }
}
fn on_seg2(p: P2, q: P2, x: P2) -> bool {
    (0..2).all(|k| x[k] >= p[k].min(q[k]) && x[k] <= p[k].max(q[k]))
}
fn seg_seg2(p: P2, q: P2, a: P2, b: P2) -> bool {
    let (d1, d2, d3, d4) = (orient2d(p, q, a), orient2d(p, q, b), orient2d(a, b, p), orient2d(a, b, q));
    if d1 * d2 < 0 && d3 * d4 < 0 {
        return true;
    }
    (d1 == 0 && on_seg2(p, q, a))
        || (d2 == 0 && on_seg2(p, q, b))
        || (d3 == 0 && on_seg2(a, b, p))
        || (d4 == 0 && on_seg2(a, b, q))
}
fn in_tri2(x: P2, a: P2, b: P2, c: P2) -> bool {
    let (s1, s2, s3) = (orient2d(a, b, x), orient2d(b, c, x), orient2d(c, a, x));
    !((s1 < 0 || s2 < 0 || s3 < 0) && (s1 > 0 || s2 > 0 || s3 > 0))
}
fn seg_tri_coplanar(p: P3, q: P3, a: P3, b: P3, c: P3) -> bool {
    let Some(k) = (0..3).find(|&k| orient2d(proj2(a, k), proj2(b, k), proj2(c, k)) != 0) else { return false };
    let (p, q, a, b, c) = (proj2(p, k), proj2(q, k), proj2(a, k), proj2(b, k), proj2(c, k));
    in_tri2(p, a, b, c) || in_tri2(q, a, b, c) || seg_seg2(p, q, a, b) || seg_seg2(p, q, b, c) || seg_seg2(p, q, c, a)
}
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
fn tri_tri(a: [P3; 3], b: [P3; 3]) -> bool {
    (0..3).any(|k| seg_tri(a[k], a[(k + 1) % 3], b[0], b[1], b[2]) || seg_tri(b[k], b[(k + 1) % 3], a[0], a[1], a[2]))
}
fn tri_tri_shared_vertex(s: P3, a: P3, b: P3, c: P3, d: P3) -> bool {
    seg_tri(a, b, s, c, d) || seg_tri(c, d, s, a, b)
}
fn shared_edge_fold(s: P3, t: P3, a: P3, b: P3) -> bool {
    if orient3d(s, t, a, b) != 0 {
        return false;
    }
    let Some(k) = (0..3).find(|&k| orient2d(proj2(s, k), proj2(t, k), proj2(a, k)) != 0) else { return true };
    orient2d(proj2(s, k), proj2(t, k), proj2(a, k)) == orient2d(proj2(s, k), proj2(t, k), proj2(b, k))
}
fn self_intersections(m: &TriMesh) -> (usize, usize, usize) {
    use std::collections::HashMap;
    let (pos, tris) = (&m.positions, &m.triangles);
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
    let mut grid_map: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    for (i, (lo, hi)) in bb.iter().enumerate() {
        let (a, b) = (key(*lo), key(*hi));
        for x in a[0]..=b[0] {
            for y in a[1]..=b[1] {
                for z in a[2]..=b[2] {
                    grid_map.entry([x, y, z]).or_default().push(i as u32);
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
                    let Some(list) = grid_map.get(&[x, y, z]) else { continue };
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
                            _ => folds += 1,
                        }
                    }
                }
            }
        }
    }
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
    for t in tris {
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
        }
    }
    (pairs, folds, back)
}

// ---------------------------------------------------------------------------------------------------------------------
// Named FYM-L5a Tests
// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn qem_weights_none_matches_main_and_all_ones_byte_for_byte_3x3() {
    let meshes = [
        ("grid_cube_10", grid_cube(10)),
        ("noisy_torus", noisy_torus()),
        ("double_shell_3", double_shell(3)),
    ];
    let budgets = [800usize, 350, 120];
    // Exact GLB FNV-1a 64 hashes recorded from `main`'s unmodified `decimate()` loop on these 9 (mesh, budget) pairs.
    let main_hashes: [[u64; 3]; 3] = [
        [0xb98f_0e69_2d44_2dd3, 0x4780_c2c2_75fb_11b8, 0x78ca_3772_0864_e484],
        [0x3d77_0aae_a827_914b, 0x532c_54ef_fb55_4c13, 0x5575_62fe_f3ae_7482],
        [0x7a22_60d0_f12c_6024, 0x9970_664d_e1d1_5511, 0x991f_2886_8a20_11b9],
    ];
    let dir = temp_dir("none_vs_ones");

    for (mi, (name, m)) in meshes.iter().enumerate() {
        for (bi, &b) in budgets.iter().enumerate() {
            let tag = format!("{name}@{b}");
            let (out_none, st_none) = decimate(m, &DecimateParams { target_faces: b, ..Default::default() });
            let (out_ones, st_ones) = try_decimate(
                m,
                &DecimateParams {
                    target_faces: b,
                    face_weights: Some(vec![1.0_f32; m.n_faces()]),
                    locked: Some(vec![false; m.n_verts()]),
                    ..Default::default()
                },
            )
            .unwrap();
            assert_meshes_bit_identical(&out_none, &out_ones, &tag);
            assert_eq!(st_none.faces_out, st_ones.faces_out, "{tag}");
            assert_eq!(st_none.collapses, st_ones.collapses, "{tag}");
            assert_eq!(st_none.refused, st_ones.refused, "{tag}");
            assert_eq!(st_none.max_error.to_bits(), st_ones.max_error.to_bits(), "{tag}");

            let p_none_glb = dir.join(format!("{name}_{b}_none.glb"));
            let p_ones_glb = dir.join(format!("{name}_{b}_ones.glb"));
            let p_none_obj = dir.join(format!("{name}_{b}_none.obj"));
            let p_ones_obj = dir.join(format!("{name}_{b}_ones.obj"));
            io::save_glb(&p_none_glb, &out_none).unwrap();
            io::save_glb(&p_ones_glb, &out_ones).unwrap();
            io::save_obj(&p_none_obj, &out_none).unwrap();
            io::save_obj(&p_ones_obj, &out_ones).unwrap();
            let b_none_glb = std::fs::read(&p_none_glb).unwrap();
            assert_eq!(b_none_glb, std::fs::read(&p_ones_glb).unwrap(), "{tag}: GLB bytes");
            assert_eq!(std::fs::read(&p_none_obj).unwrap(), std::fs::read(&p_ones_obj).unwrap(), "{tag}: OBJ bytes");

            // Also verify driver + builtin:decimate match `main` byte-for-byte.
            let drv = driver_decimate(m.clone(), b, DecimateMode::plain_legacy(35.0, 100.0));
            let (rout, _, rglb) = run_builtin_on_mesh("decimate", m, b);
            assert_meshes_bit_identical(&drv.mesh, &rout, &format!("{tag} driver vs builtin:decimate"));
            assert_eq!(fnv64(&rglb), main_hashes[mi][bi], "{tag}: GLB hash drifted from main");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn double_shell_weighted_keeps_more_outer_tris_and_lower_mean_vis_3_budgets() {
    let ds = double_shell(4); // 10,240 triangles (5,120 outer visible r=1.0, 5,120 inner hidden r=0.97)
    let count_outer = |m: &TriMesh| -> usize {
        let vis = face_visibility(m, &VisParams::default()).unwrap();
        vis.score.iter().filter(|&&s| s > 0.0).count()
    };

    for budget in [2000usize, 1000, 500] {
        let (plain, _, _) = run_builtin_on_mesh("decimate", &ds, budget);
        let (weighted, _, _) = run_builtin_on_mesh("decimate-vis", &ds, budget);
        assert!(plain.n_faces() <= budget && weighted.n_faces() <= budget);

        let outer_plain = count_outer(&plain);
        let outer_weighted = count_outer(&weighted);
        assert!(
            outer_weighted > outer_plain,
            "budget {budget}: weighted kept {outer_weighted} outer tris vs plain {outer_plain}"
        );
        // Weighted QEM with w_floor = 0.125 = (1/2)^3 allocates ~2/3 (~66.7%) of the budget to the outer visible shell
        // (vs ~50% in plain QEM), improving mean_vis, haus_vis, and sil_iou_min simultaneously.
        assert!(
            outer_weighted * 100 >= budget * 65,
            "budget {budget}: expected >= 65% outer tris, got {outer_weighted}/{budget}"
        );

        let bp = BenchParams { samples: 40_000, seed: 1, ..Default::default() };
        let sc_plain = bench_score(&ds, &plain, None, &bp).unwrap();
        let sc_weighted = bench_score(&ds, &weighted, None, &bp).unwrap();
        assert!(
            sc_weighted.metrics.mean_vis < sc_plain.metrics.mean_vis,
            "budget {budget}: expected weighted mean_vis {} < plain mean_vis {}",
            sc_weighted.metrics.mean_vis,
            sc_plain.metrics.mean_vis
        );
        assert!(
            sc_weighted.metrics.haus_vis < sc_plain.metrics.haus_vis,
            "budget {budget}: expected weighted haus_vis {} < plain haus_vis {}",
            sc_weighted.metrics.haus_vis,
            sc_plain.metrics.haus_vis
        );
        assert!(
            sc_weighted.metrics.sil_iou_min > sc_plain.metrics.sil_iou_min,
            "budget {budget}: expected weighted sil_iou_min {} > plain sil_iou_min {}",
            sc_weighted.metrics.sil_iou_min,
            sc_plain.metrics.sil_iou_min
        );
    }
}

/// Closed z-axis cylinder (`n` circumference segments, `m` height stacks) with sharp 90-deg circular rim creases.
fn sharp_cylinder(r: f64, h: f64, n: usize, m: usize) -> TriMesh {
    let mut v = Vec::new();
    let mut f = Vec::new();
    for j in 0..=m {
        let z = -0.5 * h + h * j as f64 / m as f64;
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            v.push([r * a.cos(), r * a.sin(), z]);
        }
    }
    let (bot, top) = (v.len() as u32, v.len() as u32 + 1);
    v.push([0.0, 0.0, -0.5 * h]);
    v.push([0.0, 0.0, 0.5 * h]);
    let (n32, m32) = (n as u32, m as u32);
    for j in 0..m32 {
        for i in 0..n32 {
            let (a, b) = (j * n32 + i, j * n32 + (i + 1) % n32);
            f.push([a, b, b + n32]);
            f.push([a, b + n32, a + n32]);
        }
    }
    for i in 0..n32 {
        let i2 = (i + 1) % n32;
        f.push([bot, i2, i]);
        f.push([top, m32 * n32 + i, m32 * n32 + i2]);
    }
    TriMesh::new(v, f)
}

#[test]
fn weighted_qem_scales_hidden_crease_planes() {
    // Outer visible smooth sphere (r = 2.0, 1280 faces, no dihedral creases > 35 deg) enclosing three stacked inner
    // hidden sharp-rimmed cylinders (r = 0.8, h = 0.2, 96 segments x 1 stack = 384 faces each, 1152 hidden faces and
    // 576 curved 90-deg rim crease edges at crease_weight = 100 whose collapse cost is dominated by crease planes).
    let mut mesh = icosphere(2.0, 3);
    let cyl = sharp_cylinder(0.8, 0.2, 96, 1);
    for z_off in [-0.45, 0.0, 0.45] {
        mesh = join(&mesh, &cyl, |p| [p[0], p[1], p[2] + z_off]);
    }
    let budget = 800usize;

    let (plain, _, _) = run_builtin_on_mesh("decimate", &mesh, budget);
    let (weighted, reps, _) = run_builtin_on_mesh("decimate-vis", &mesh, budget);

    let outer_faces = |m: &TriMesh| -> usize {
        m.triangles
            .iter()
            .filter(|&&t| norm(m.positions[t[0] as usize]) > 1.3)
            .count()
    };
    let plain_outer = outer_faces(&plain);
    let plain_hidden = plain.n_faces() - plain_outer;
    let weighted_outer = outer_faces(&weighted);
    let kept_hidden = reps[1].counts["kept_hidden_faces"] as usize;
    assert!(
        weighted_outer > plain_outer + 50 && kept_hidden * 3 < plain_hidden * 2,
        "hidden crease planes were not scaled down: weighted_outer={weighted_outer}, plain_outer={plain_outer}, kept_hidden={kept_hidden}, plain_hidden={plain_hidden}"
    );
}

#[test]
fn single_closed_shell_do_no_harm_byte_identical_to_plain_qem() {
    for (name, m) in [
        ("icosphere_3", icosphere(1.0, 3)),
        ("grid_cube_8", grid_cube(8)),
        ("noisy_torus", noisy_torus()),
    ] {
        let (plain, _, glb_plain) = run_builtin_on_mesh("decimate", &m, 300);
        let (weighted, reps, glb_weighted) = run_builtin_on_mesh("decimate-vis", &m, 300);
        assert_eq!(reps[1].counts["hidden_faces_in"], 0, "{name}: unexpected hidden faces");
        assert_eq!(reps[1].counts["ramp_faces_in"], 0, "{name}: unexpected ramp faces");
        assert_eq!(reps[1].counts["visible_faces_in"], m.n_faces() as i64, "{name}");
        assert_eq!(reps[1].detail["weights"]["min_weight"].as_f64(), Some(1.0), "{name}: expected full weight 1.0");
        assert_eq!(reps[1].detail["weights"]["max_weight"].as_f64(), Some(1.0), "{name}: expected full weight 1.0");
        assert_meshes_bit_identical(&plain, &weighted, name);
        assert_eq!(glb_plain, glb_weighted, "{name}: GLB bytes differ");
    }
}

#[test]
fn locked_vertices_survive_at_exact_bit_positions() {
    // 1. Closed icosphere: lock low-index vertices, high-index vertices (exercising `a < b` where `b` is locked and
    //    `a` inherits lock across later collapses), and both endpoints of a triangle edge `(e0, e1)`.
    let sphere = icosphere(1.0, 3); // 642 verts, 1280 faces
    let [e0, e1, _] = sphere.triangles[50];
    let locked_ids: BTreeSet<usize> = [0usize, 1, 17, e0 as usize, e1 as usize, 500, 635, 636, 637, 638, 639, 640, 641]
        .into_iter()
        .collect();
    let mut mask = vec![false; sphere.n_verts()];
    for &v in &locked_ids {
        mask[v] = true;
    }
    let expected_bits: Vec<[u64; 3]> = locked_ids.iter().map(|&v| sphere.positions[v].map(f64::to_bits)).collect();
    let edge_bits = (sphere.positions[e0 as usize].map(f64::to_bits), sphere.positions[e1 as usize].map(f64::to_bits));

    let (out, _) = try_decimate(
        &sphere,
        &DecimateParams { target_faces: 40, locked: Some(mask), ..Default::default() },
    )
    .unwrap();
    assert!(out.n_faces() <= 50, "faces_out={}", out.n_faces());
    assert!(topology_report(&out).closed_manifold);

    let out_bits: BTreeSet<[u64; 3]> = out.positions.iter().map(|p| p.map(f64::to_bits)).collect();
    for bits in &expected_bits {
        assert!(out_bits.contains(bits), "locked vertex {bits:?} missing or moved in closed sphere output");
    }
    // Verify the locked edge `(e0, e1)` survived as an actual triangle edge (never collapsed).
    let has_locked_edge = out.triangles.iter().any(|t| {
        let tb = t.map(|v| out.positions[v as usize].map(f64::to_bits));
        tb.contains(&edge_bits.0) && tb.contains(&edge_bits.1)
    });
    assert!(has_locked_edge, "edge between two locked vertices must not collapse");

    // 2. Open grid: lock interior and boundary vertices; verify exact bit survival and boundary area invariance.
    let g = grid(10); // 121 verts, 200 faces
    let mut gmask = vec![false; g.n_verts()];
    let g_locked = [0usize, 5, 60, 72, 120]; // corners, boundary midpoint, interior vertices
    for &v in &g_locked {
        gmask[v] = true;
    }
    let (gout, _) = try_decimate(
        &g,
        &DecimateParams { target_faces: 28, locked: Some(gmask), ..Default::default() },
    )
    .unwrap();
    let gout_bits: BTreeSet<[u64; 3]> = gout.positions.iter().map(|p| p.map(f64::to_bits)).collect();
    for &v in &g_locked {
        assert!(
            gout_bits.contains(&g.positions[v].map(f64::to_bits)),
            "open grid locked vertex {v} ({:?}) lost or moved",
            g.positions[v]
        );
    }
    assert!((gout.area() - g.area()).abs() < 1e-9, "open grid boundary area changed: {} vs {}", gout.area(), g.area());
}

#[test]
fn locked_vertex_on_isolated_triangle_is_never_orphaned() {
    let mut m = icosphere(1.0, 1); // 42 verts, 80 faces (collapses down to a 4-face tetrahedron)
    let base = m.positions.len() as u32;
    let p0 = [5.0, -3.25, 1.125];
    let p1 = [6.0, -3.25, 1.125];
    let p2 = [5.5, -2.25, 1.125];
    m.positions.extend([p0, p1, p2]);
    m.triangles.push([base, base + 1, base + 2]);

    // Target 1 face (< 4 tetrahedron faces + 1 isolated face = 5) with crease_weight = 0.0 so the heap pops every edge
    // of the isolated triangle `[base, base + 1, base + 2]`.
    // Case A: only `base + 2` is locked -> edge `(base, base + 1)` has two unlocked endpoints and requires the
    //         opposite-locked-vertex orphan guard (`opposite_orphaned`) to refuse collapsing the sole incident face.
    // Case B: only `base` is locked -> edge `(base, base + 1)` requires `endpoint_orphaned` when `(base + 1, base + 2)` is blocked.
    for (locked_idx, locked_pos) in [((base + 2) as usize, p2), (base as usize, p0)] {
        let mut mask = vec![false; m.n_verts()];
        mask[locked_idx] = true;
        let (out, _) = try_decimate(
            &m,
            &DecimateParams { target_faces: 1, crease_weight: 0.0, locked: Some(mask), ..Default::default() },
        )
        .unwrap();
        let want = locked_pos.map(f64::to_bits);
        assert!(
            out.positions.iter().any(|p| p.map(f64::to_bits) == want),
            "locked vertex {locked_idx} on isolated triangle was orphaned and removed"
        );
    }
}

#[test]
fn invalid_weights_and_locked_return_typed_error_before_work() {
    let m = icosphere(1.0, 1);
    let (nv, nf) = (m.n_verts(), m.n_faces());

    // 1. Direct `try_decimate` validation errors before work.
    for bad_weights in [
        vec![],
        vec![1.0_f32; nf - 1],
        vec![1.0_f32; nf + 1],
        {
            let mut w = vec![1.0_f32; nf];
            w[nf / 2] = f32::NAN;
            w
        },
        {
            let mut w = vec![1.0_f32; nf];
            w[0] = -1e-6;
            w
        },
        {
            let mut w = vec![1.0_f32; nf];
            w[nf - 1] = f32::INFINITY;
            w
        },
        {
            let mut w = vec![1.0_f32; nf];
            w[3] = f32::NEG_INFINITY;
            w
        },
    ] {
        let err = try_decimate(
            &m,
            &DecimateParams { target_faces: 20, face_weights: Some(bad_weights), ..Default::default() },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "expected Error::Invalid, got {err:?}");
    }

    for bad_locked in [vec![], vec![false; nv - 1], vec![false; nv + 1]] {
        let err = try_decimate(
            &m,
            &DecimateParams { target_faces: 20, locked: Some(bad_locked), ..Default::default() },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "expected Error::Invalid, got {err:?}");
    }

    // 2. `decimate.qem_vis` rejects bad / stale `Visibility` payloads BEFORE touching `Asset` (`surface_gen` unchanged).
    let reg = Registry::builtin();
    let mod_vis = reg.get("decimate.qem_vis").unwrap();
    let p = mod_vis.parse_params(&json!({"target_faces": 20})).unwrap();
    for bad_scores in [
        vec![1.0_f32; nf - 1],
        {
            let mut s = vec![1.0_f32; nf];
            s[7] = f32::NAN;
            s
        },
        {
            let mut s = vec![1.0_f32; nf];
            s[2] = -0.05;
            s
        },
        {
            let mut s = vec![1.0_f32; nf];
            s[5] = f32::INFINITY;
            s
        },
    ] {
        let mut asset = Asset::from_mesh(m.clone(), Provenance::Synthetic);
        let gen0 = asset.surface_gen();
        let hash0 = asset.surface_hash();
        let vis = Visibility { score: bad_scores, ..Default::default() };
        let mut inputs = Inputs::default();
        inputs.bind("vis", AnalysisKey::base(AnalysisKind::Visibility), Analysis::Visibility(Arc::new(vis)));
        let err = run_step(mod_vis, &mut asset, &reg, &inputs, "dec", &p, None).unwrap_err();
        match err {
            Error::Module { source, .. } => assert!(matches!(*source, Error::Invalid(_)), "got {source:?}"),
            other => panic!("expected Error::Module(Invalid), got {other:?}"),
        }
        assert_eq!(asset.surface_gen(), gen0, "asset surface_gen mutated on invalid visibility");
        assert_eq!(asset.surface_hash(), hash0, "asset surface_hash mutated on invalid visibility");
    }

    // 3. `decimate.qem_vis::parse_params` rejects out-of-range parameters before any mesh load.
    for bad_param in [
        json!({"target_faces": 0}),
        json!({"crease_deg": -1.0}),
        json!({"crease_deg": 181.0}),
        json!({"crease_weight": -0.1}),
        json!({"crease_weight": f64::NAN}),
        json!({"min_edge": -0.01}),
        json!({"w_floor": 0.0}),
        json!({"w_floor": 1e-7}),
        json!({"w_floor": -0.1}),
        json!({"w_floor": 1.01}),
        json!({"vis_low": -0.01}),
        json!({"vis_low": 1.0}),
        json!({"vis_high": 0.0}),
        json!({"vis_high": 1.01}),
        json!({"vis_low": 0.25, "vis_high": 0.25}),
        json!({"vis_low": 0.30, "vis_high": 0.20}),
        json!({"unknown_extra": 1}),
    ] {
        let err = mod_vis.parse_params(&bad_param).err().unwrap_or_else(|| panic!("accepted {bad_param}"));
        assert!(matches!(err, Error::Invalid(_)), "{bad_param}: {err:?}");
        assert!(err.to_string().contains("decimate.qem_vis"), "{bad_param}: {err}");
    }
}

#[test]
fn qem_vis_rejects_missing_and_stale_visibility_binding() {
    let reg = Registry::builtin();

    // Missing visibility producer -> Error::Recipe naming slot 'vis', never silent unweighted run.
    let rec_missing = parse_recipe_str(
        r#"{
            "recipe": 1,
            "id": "missing-vis",
            "steps": [
                { "do": "run", "id": "dec", "module": "decimate.qem_vis", "params": { "target_faces": 100 } }
            ]
        }"#,
    )
    .unwrap();
    let e_missing = plan_recipe(&rec_missing, &reg).err().expect("missing visibility must fail planning");
    assert!(matches!(e_missing, Error::Recipe(_)), "{e_missing:?}");
    assert!(e_missing.to_string().contains("input 'vis' (Visibility) has no producer"), "{e_missing}");

    // Stale visibility across a surface-replacing transform (both implicit and explicit binding) -> Error::Recipe.
    for rec_text in [
        r#"{
            "recipe": 1,
            "id": "stale-implicit",
            "steps": [
                { "do": "run", "id": "vis", "module": "analysis.visibility" },
                { "do": "run", "id": "split", "module": "topo.split_pinch" },
                { "do": "run", "id": "dec", "module": "decimate.qem_vis", "params": { "target_faces": 100 } }
            ]
        }"#,
        r#"{
            "recipe": 1,
            "id": "stale-explicit",
            "steps": [
                { "do": "run", "id": "vis", "module": "analysis.visibility" },
                { "do": "run", "id": "clean", "module": "clean.t210" },
                { "do": "run", "id": "dec", "module": "decimate.qem_vis", "params": { "target_faces": 100 }, "inputs": { "vis": "vis" } }
            ]
        }"#,
    ] {
        let rec = parse_recipe_str(rec_text).unwrap();
        let e = plan_recipe(&rec, &reg).err().expect("stale visibility must fail planning");
        assert!(matches!(e, Error::Recipe(_)), "{e:?}");
        assert!(e.to_string().contains("is stale") && e.to_string().contains("replaced the surface"), "{e}");
    }
}

#[test]
fn weight_ramp_is_smooth_monotone_c1_between_vis_low_and_vis_high() {
    let (wf, lo, hi) = (DEFAULT_W_FLOOR, DEFAULT_VIS_LOW, DEFAULT_VIS_HIGH);
    assert_eq!(visibility_weight(0.0, wf, lo, hi), wf as f32);
    assert_eq!(visibility_weight(lo as f32, wf, lo, hi), wf as f32);
    assert_eq!(visibility_weight(hi as f32, wf, lo, hi), 1.0_f32);
    assert_eq!(visibility_weight(1.0, wf, lo, hi), 1.0_f32);

    // Strictly monotone across interior samples (never a flat step!).
    let n = 32usize;
    let mut prev = wf as f32;
    for k in 1..n {
        let s = (lo + (hi - lo) * (k as f64 / n as f64)) as f32;
        let w = visibility_weight(s, wf, lo, hi);
        assert!(w > prev, "ramp not strictly increasing at k={k}, s={s}: {w} <= {prev}");
        prev = w;
    }
    assert!(1.0_f32 > prev);

    // Midpoint symmetry: u(0.5) = 0.5 -> w = 0.5 * (w_floor + 1.0).
    let mid_s = (0.5 * (lo + hi)) as f32;
    let mid_w = visibility_weight(mid_s, wf, lo, hi) as f64;
    assert!((mid_w - 0.5 * (wf + 1.0)).abs() < 1e-5, "mid_w={mid_w}");

    // C^1 smooth endpoints: slope near endpoints is much smaller than midpoint slope (unlike a step or kinked linear ramp).
    let eps = 1e-3 * (hi - lo);
    let slope_lo = (visibility_weight((lo + eps) as f32, wf, lo, hi) as f64 - wf) / eps;
    let slope_hi = (1.0 - visibility_weight((hi - eps) as f32, wf, lo, hi) as f64) / eps;
    let slope_mid = (visibility_weight((0.5 * (lo + hi) + eps) as f32, wf, lo, hi) as f64 - mid_w) / eps;
    assert!(slope_lo < 0.05 * slope_mid && slope_hi < 0.05 * slope_mid, "slopes: lo={slope_lo}, mid={slope_mid}, hi={slope_hi}");
}

#[test]
fn qem_vis_report_carries_predicted_error_and_region_collapse_counts() {
    let ds = double_shell(3); // 2,560 faces (1,280 visible + 1,280 hidden)
    let (out, reps, _) = run_builtin_on_mesh("decimate-vis", &ds, 600);
    assert_eq!(out.n_faces(), 600);
    let rep = &reps[1];
    assert_eq!(rep.module, "decimate.qem_vis");
    assert_eq!(rep.faces_in, 2560);
    assert_eq!(rep.faces_out, 600);

    let c = &rep.counts;
    assert_eq!(c["hidden_faces_in"], 1280);
    assert_eq!(c["ramp_faces_in"], 0);
    assert_eq!(c["visible_faces_in"], 1280);
    assert_eq!(
        c["collapsed_hidden_faces"] + c["collapsed_ramp_faces"] + c["collapsed_visible_faces"],
        (rep.faces_in - rep.faces_out) as i64
    );
    assert_eq!(c["kept_hidden_faces"] + c["kept_ramp_faces"] + c["kept_visible_faces"], rep.faces_out as i64);
    assert!(
        c["collapsed_hidden_faces"] > c["collapsed_visible_faces"],
        "expected more hidden collapses than visible: {c:?}"
    );

    let max_error = rep.detail["stats"]["max_error"].as_f64().unwrap();
    let pred_sqrt = rep.quality["pred_err_sqrt_qem"];
    assert!(max_error > 0.0 && max_error < 0.25, "max_error={max_error}");
    assert!(
        (pred_sqrt - max_error.sqrt()).abs() <= 1e-12 * max_error.sqrt(),
        "pred_err_sqrt_qem {pred_sqrt} != sqrt({max_error})"
    );

    let pred_world = rep.quality["pred_err_world"];
    let pred_rel_d = rep.quality["pred_err_rel_d"];
    let meas_max = rep.quality["measured_collapse_disp_max"];
    assert!(pred_world > 0.0 && pred_world.is_finite());
    assert!(pred_rel_d > 0.0 && pred_rel_d < 0.1);
    assert!(meas_max > 0.0 && meas_max.is_finite());
    assert_eq!(dist([pred_world, 0.0, 0.0], [rep.detail["error"]["pred_err_world"].as_f64().unwrap(), 0.0, 0.0]), 0.0);
}

#[test]
fn qem_vis_1_vs_16_threads_byte_identical() {
    let ds = double_shell(4);
    let run_in_pool = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run_builtin_on_mesh("decimate-vis", &ds, 800))
    };
    let (m1, r1, glb1) = run_in_pool(1);
    let (m16, r16, glb16) = run_in_pool(16);
    assert_meshes_bit_identical(&m1, &m16, "1 vs 16 threads surface");
    assert_eq!(glb1, glb16, "1 vs 16 threads GLB bytes");
    assert_eq!(r1.len(), r16.len());
    for (a, b) in r1.iter().zip(&r16) {
        assert_eq!(a.identity_json(), b.identity_json(), "1 vs 16 threads report identity");
    }
}

#[test]
fn double_shell_visible_part_has_no_new_self_intersections() {
    use fymesher_core::math::{dot, tri_normal_raw};

    // 1. Canonical 0.97-offset double shell (10,240 tris): verify the visible outer shell has 0 self-intersections,
    //    0 coplanar folds, 0 back-to-back edges, 0 flipped faces, and stays 1 closed genus-0 component (no inner hidden
    //    faces poked through to become visible) across all 3 budgets [2000, 1000, 500].
    let ds = double_shell(4);
    assert_eq!(self_intersections(&ds), (0, 0, 0), "clean double shell input has 0 intersections");

    for budget in [2000usize, 1000, 500] {
        let (out, _, _) = run_builtin_on_mesh("decimate-vis", &ds, budget);
        let topo = topology_report(&out);
        assert!(topo.closed_manifold, "budget {budget}: {topo:?}");
        assert_eq!(
            topo.nonmanifold_edges + topo.inconsistent_edges + topo.boundary_edges + topo.degenerate_faces,
            0,
            "budget {budget}: {topo:?}"
        );
        assert_eq!(topo.components, 2, "budget {budget}: expected 2 closed shells, got {topo:?}");
        assert_eq!(out.clone().split_pinch_vertices(), 0, "budget {budget}: pinch vertices");

        let vis_out = face_visibility(&out, &VisParams::default()).unwrap();
        let vis_shell = submesh_faces(&out, |f| vis_out.score[f] > 0.0);
        let vis_topo = topology_report(&vis_shell);
        assert!(vis_topo.closed_manifold && vis_topo.components == 1 && vis_topo.euler == 2, "budget {budget}: {vis_topo:?}");
        for &t in &vis_shell.triangles {
            let (a, b, c) = (vis_shell.positions[t[0] as usize], vis_shell.positions[t[1] as usize], vis_shell.positions[t[2] as usize]);
            let ctr = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
            assert!(dot(ctr, tri_normal_raw(a, b, c)) > 0.0, "budget {budget}: flipped visible face");
        }
        assert_eq!(
            self_intersections(&vis_shell),
            (0, 0, 0),
            "budget {budget}: visible outer shell has self-intersections / folds"
        );
        if budget >= 1000 {
            assert_eq!(
                self_intersections(&out),
                (0, 0, 0),
                "budget {budget}: inner hidden shell intersected outer visible shell"
            );
        }
    }

    // 2. Double shell with 0.88 inner radius (12% shell thickness > coarse-budget chord sagitta): verify the entire
    //    2-shell output (both visible outer shell, hidden inner shell, and cross-shell pairs) has 0 intersections across
    //    all 3 budgets [2000, 1000, 500].
    let outer = icosphere(1.0, 4);
    let ds_wide = join(&outer, &outer, |p| [p[0] * 0.88, p[1] * 0.88, p[2] * 0.88]);
    for budget in [2000usize, 1000, 500] {
        let (out, _, _) = run_builtin_on_mesh("decimate-vis", &ds_wide, budget);
        assert_eq!(
            self_intersections(&out),
            (0, 0, 0),
            "wide double shell budget {budget}: hidden shell poked into outer shell or self-intersected"
        );
    }

    // 3. Concave-dimpled double shell (smooth deep dimple at +z with uniform 0.03 inward-normal offset): pure weighted
    //    QEM must not pull the concave hidden inner dimple outward into the visible outer shell.
    let base = icosphere(1.0, 4);
    let outer_pos: Vec<[f64; 3]> = base
        .positions
        .iter()
        .map(|&p| {
            let dz = (1.0 - p[2]) / 0.35;
            let r = 1.0 - 0.55 * (-dz * dz).exp();
            [p[0] * r, p[1] * r, p[2] * r]
        })
        .collect();
    let mut vn = vec![[0.0f64; 3]; outer_pos.len()];
    for &t in &base.triangles {
        let fnrm = tri_normal_raw(outer_pos[t[0] as usize], outer_pos[t[1] as usize], outer_pos[t[2] as usize]);
        for &v in &t {
            vn[v as usize][0] += fnrm[0];
            vn[v as usize][1] += fnrm[1];
            vn[v as usize][2] += fnrm[2];
        }
    }
    let inner_pos: Vec<[f64; 3]> = outer_pos
        .iter()
        .zip(&vn)
        .map(|(&p, &n)| {
            let l = norm(n).max(1e-30);
            [p[0] - 0.03 * n[0] / l, p[1] - 0.03 * n[1] / l, p[2] - 0.03 * n[2] / l]
        })
        .collect();
    let outer_dent = TriMesh::new(outer_pos, base.triangles.clone());
    let inner_dent = TriMesh::new(inner_pos, base.triangles.clone());
    let ds_dent = join(&outer_dent, &inner_dent, |p| p);
    assert_eq!(self_intersections(&ds_dent), (0, 0, 0), "clean concave double shell input has 0 intersections");
    let (out_dent, _, _) = run_builtin_on_mesh("decimate-vis", &ds_dent, 1000);
    assert_eq!(
        self_intersections(&out_dent),
        (0, 0, 0),
        "concave double shell budget 1000: hidden concave dimple intersected outer visible shell"
    );
}

#[test]
fn face_weights_power_of_two_scale_invariance_is_bit_identical() {
    // Garland-Heckbert weighted QEM is homogeneous of degree 1 in face_weights: scaling every face weight by an exact
    // binary power of two (0.5, 0.25) only shifts IEEE-754 exponents with zero mantissa rounding, so placements and
    // collapse order must remain bit-identical to unweighted QEM (`None`).
    for (name, m, budget) in [
        ("icosphere_3", icosphere(1.0, 3), 300usize),
        ("grid_cube_8", grid_cube(8), 200usize),
    ] {
        let (base, st_base) = decimate(&m, &DecimateParams { target_faces: budget, ..Default::default() });
        for scale in [0.5_f32, 0.25_f32] {
            let (scaled, st_scaled) = try_decimate(
                &m,
                &DecimateParams {
                    target_faces: budget,
                    face_weights: Some(vec![scale; m.n_faces()]),
                    ..Default::default()
                },
            )
            .unwrap();
            assert_meshes_bit_identical(&base, &scaled, &format!("{name} scale={scale}"));
            assert_eq!(st_base.collapses, st_scaled.collapses, "{name} scale={scale}");
            assert_eq!(st_base.refused, st_scaled.refused, "{name} scale={scale}");
        }
    }
}
