//! FYM-GM3: synthetic GENERATED-LIKE big input (no python). Takes a closed, outward body (e.g. the output of the
//! `bigmesh_gen` example) and adds what generated meshes carry:
//! 1. a second OFFSET SHELL: a copy of the body moved inward along the vertex normal by `gap` (share of the bbox
//!    diagonal), same winding (a buried double wall, separate component);
//! 2. SPLIT COLOUR PATCHES: the body's faces are grouped by a 3D grid cell (cell = diag / `cells`) of their centroid and
//!    every patch gets its own copy of its border vertices (bit-identical positions, different vertex ids: open patches
//!    that `weld.components` has to zip);
//! 3. BURIED DEBRIS: `debris` small closed icospheres (80 faces each) inside the body, behind the offset shell.
//!
//! Usage: `cargo run --release -p fymesher-core --example gm3_gen -- <body mesh> <gap frac of diag> <cells> <debris>
//! <out.glb>`. The output is the same bytes for the same arguments. Load it with `load.weld: raw` (the recipe does).

use fymesher_core::TriMesh;
use std::collections::HashMap;
use std::path::Path;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(a: V3) -> V3 {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if l == 0.0 {
        a
    } else {
        [a[0] / l, a[1] / l, a[2] / l]
    }
}

fn vertex_normals(m: &TriMesh) -> Vec<V3> {
    let mut n = vec![[0.0f64; 3]; m.n_verts()];
    for t in &m.triangles {
        let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
        let f = cross(sub(b, a), sub(c, a));
        for &i in t {
            for k in 0..3 {
                n[i as usize][k] += f[k];
            }
        }
    }
    n.into_iter().map(unit).collect()
}

/// Icosahedron subdivided once (80 faces), unit radius, outward winding.
fn icosphere() -> TriMesh {
    let t = (1.0 + 5f64.sqrt()) / 2.0;
    let mut pos: Vec<V3> = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ]
    .iter()
    .map(|p| unit(*p))
    .collect();
    let base: [[u32; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut tris = Vec::with_capacity(80);
    for f in base {
        let mut m3 = [0u32; 3];
        for i in 0..3 {
            let (a, b) = (f[i], f[(i + 1) % 3]);
            let key = (a.min(b), a.max(b));
            m3[i] = *mid.entry(key).or_insert_with(|| {
                let (pa, pb) = (pos[a as usize], pos[b as usize]);
                pos.push(unit([(pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0, (pa[2] + pb[2]) / 2.0]));
                (pos.len() - 1) as u32
            });
        }
        tris.push([f[0], m3[0], m3[2]]);
        tris.push([f[1], m3[1], m3[0]]);
        tris.push([f[2], m3[2], m3[1]]);
        tris.push([m3[0], m3[1], m3[2]]);
    }
    TriMesh::new(pos, tris)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 6 {
        eprintln!("usage: gm3_gen <body mesh> <gap frac of diag> <cells> <debris> <out.glb>");
        std::process::exit(2);
    }
    let body = fymesher_core::io::load(Path::new(&a[1])).expect("load body");
    let gap_frac: f64 = a[2].parse().expect("gap");
    let cells: f64 = a[3].parse().expect("cells");
    let debris: usize = a[4].parse().expect("debris");
    let diag = body.bbox_diag();
    let gap = gap_frac * diag;
    let (lo, _) = body.bbox();
    let nrm = vertex_normals(&body);
    let mut out_pos: Vec<V3> = Vec::new();
    let mut out_tri: Vec<[u32; 3]> = Vec::new();
    // 1. split colour patches of the outer body
    let cell = diag / cells.max(1.0);
    let mut ids: HashMap<(u32, u32), u32> = HashMap::new();
    let mut patch_of: HashMap<[i64; 3], u32> = HashMap::new();
    for t in &body.triangles {
        let c: V3 = (0..3)
            .map(|k| (body.positions[t[0] as usize][k] + body.positions[t[1] as usize][k] + body.positions[t[2] as usize][k]) / 3.0)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or([0.0; 3]);
        let key = [((c[0] - lo[0]) / cell).floor() as i64, ((c[1] - lo[1]) / cell).floor() as i64, ((c[2] - lo[2]) / cell).floor() as i64];
        let n_p = patch_of.len() as u32;
        let p = *patch_of.entry(key).or_insert(n_p);
        let mut nt = [0u32; 3];
        for i in 0..3 {
            nt[i] = *ids.entry((t[i], p)).or_insert_with(|| {
                out_pos.push(body.positions[t[i] as usize]);
                (out_pos.len() - 1) as u32
            });
        }
        out_tri.push(nt);
    }
    let patches = patch_of.len();
    drop(ids);
    // 2. inward offset shell, same winding (buried double wall)
    let off = out_pos.len() as u32;
    for (p, n) in body.positions.iter().zip(&nrm) {
        out_pos.push([p[0] - n[0] * gap, p[1] - n[1] * gap, p[2] - n[2] * gap]);
    }
    out_tri.extend(body.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    // 3. buried debris behind the offset shell
    let ico = icosphere();
    let nv = body.n_verts().max(1);
    let stride = (nv / debris.max(1)).max(1);
    let mut placed = 0usize;
    let mut v = stride / 2;
    while placed < debris && v < nv {
        let (p, n) = (body.positions[v], nrm[v]);
        let c = [p[0] - n[0] * gap * 2.5, p[1] - n[1] * gap * 2.5, p[2] - n[2] * gap * 2.5];
        let r = gap * 0.4;
        let off = out_pos.len() as u32;
        out_pos.extend(ico.positions.iter().map(|q| [c[0] + q[0] * r, c[1] + q[1] * r, c[2] + q[2] * r]));
        out_tri.extend(ico.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
        placed += 1;
        v += stride;
    }
    let m = TriMesh::new(out_pos, out_tri);
    eprintln!(
        "body faces {} patches {} offset shell faces {} debris {} -> faces {} verts {}",
        body.n_faces(),
        patches,
        body.n_faces(),
        placed,
        m.n_faces(),
        m.n_verts()
    );
    fymesher_core::io::save_glb(Path::new(&a[5]), &m).expect("glb");
}
