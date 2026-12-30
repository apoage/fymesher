//! FYM-STR3: the fixtures shared by a6_decimate_normals.rs (and a8_normal_repair.rs through it) and
//! a6_decimate_normals_mutant.rs. They live here, with no `#[test]`, so including them re-runs no test.
use fymesher_core::attrs::{MatRef, WedgeAttrs};
use fymesher_core::mesh::TriMesh;

/// Torus, `nu` segments around the tube (radius `r`), `nv` around the ring (radius `big_r`); shared vertices, per-corner
/// UVs `(i / nu, j / nv)` (the wrap is a UV seam), per-corner analytic normals (outward, agreeing with the winding).
pub fn torus(nu: usize, nv: usize, big_r: f64, r: f64) -> (TriMesh, WedgeAttrs) {
    let id = |i: usize, j: usize| ((j % nv) * nu + (i % nu)) as u32;
    let ang = |i: usize, j: usize| (std::f64::consts::TAU * i as f64 / nu as f64, std::f64::consts::TAU * j as f64 / nv as f64);
    let mut pos = Vec::new();
    for j in 0..nv {
        for i in 0..nu {
            let (a, b) = ang(i, j);
            let c = big_r + r * a.cos();
            pos.push([c * b.cos(), c * b.sin(), r * a.sin()]);
        }
    }
    let nrm = |i: usize, j: usize| {
        let (a, b) = ang(i, j);
        [(a.cos() * b.cos()) as f32, (a.cos() * b.sin()) as f32, a.sin() as f32]
    };
    let uv = |i: usize, j: usize| [i as f32 / nu as f32, j as f32 / nv as f32];
    let mut tris = Vec::new();
    let mut w = WedgeAttrs { materials: vec![MatRef { name: Some("m".into()), base_color: None }], ..Default::default() };
    for j in 0..nv {
        for i in 0..nu {
            for c in [[(i, j), (i, j + 1), (i + 1, j + 1)], [(i, j), (i + 1, j + 1), (i + 1, j)]] {
                tris.push(c.map(|(x, y)| id(x, y)));
                for (x, y) in c {
                    w.uv0.push(uv(x, y));
                    w.normal.push(nrm(x, y));
                }
                w.material.push(0);
            }
        }
    }
    (TriMesh::new(pos, tris), w)
}

/// Corners whose carried normal points more than 90 degrees away from the face's geometric normal (the audit's counter).
pub fn opposed_corners(m: &TriMesh, w: &WedgeAttrs) -> usize {
    let mut n = 0;
    for (f, t) in m.triangles.iter().enumerate() {
        let [a, b, c] = t.map(|v| m.positions[v as usize]);
        let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
        let g = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        for k in 0..3 {
            let x = w.normal[3 * f + k];
            if g[0] * f64::from(x[0]) + g[1] * f64::from(x[1]) + g[2] * f64::from(x[2]) < 0.0 {
                n += 1;
            }
        }
    }
    n
}
