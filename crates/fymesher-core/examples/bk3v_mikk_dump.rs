//! FYM-BK3v: dump the baker's per-corner MikkTSpace tangents for a low mesh (the same inputs `bake` feeds
//! `fymesher_mikk::compute_tri_tangents`: the file's normals, or flat face normals when it has none; V-up UVs), so a
//! script can compare them with Blender's `mesh.calc_tangents()`.
//!
//! `cargo run --release -p fymesher-core --example bk3v_mikk_dump -- <low.glb|.obj> <out.json>`
//! Output: {"corners": [[px,py,pz, u,v, nx,ny,nz, tx,ty,tz,sign], ...]} in the file's own frame, one row per corner.
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 3 {
        eprintln!("usage: bk3v_mikk_dump <low.glb|.obj> <out.json>");
        std::process::exit(2);
    }
    let p = Path::new(&a[1]);
    let (mesh, attrs) = fymesher_core::attrs::load_attrs(p).expect("load");
    let v_up = p.extension().is_some_and(|e| e.eq_ignore_ascii_case("obj"));
    assert!(!attrs.uv0.is_empty(), "mesh has no UVs");
    let uvs: Vec<[f32; 2]> = if v_up { attrs.uv0.clone() } else { attrs.uv0.iter().map(|u| [u[0], 1.0 - u[1]]).collect() };
    let nrm: Vec<[f32; 3]> = (0..3 * mesh.n_faces())
        .map(|ci| {
            let f = ci / 3;
            let n = attrs.normal.get(ci).copied().map(|n| [n[0] as f64, n[1] as f64, n[2] as f64]);
            let v = n.filter(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() > 1e-20).unwrap_or_else(|| {
                let (a, b, c) = mesh.tri(f);
                let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]]
            });
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-300);
            [(v[0] / l) as f32, (v[1] / l) as f32, (v[2] / l) as f32]
        })
        .collect();
    let pos: Vec<[f32; 3]> = mesh.positions.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]).collect();
    let tan = fymesher_mikk::compute_tri_tangents(&pos, &mesh.triangles, &nrm, &uvs);
    let mut rows = Vec::with_capacity(tan.len());
    for f in 0..mesh.n_faces() {
        for k in 0..3 {
            let ci = 3 * f + k;
            let q = pos[mesh.triangles[f][k] as usize];
            let (u, n, t) = (uvs[ci], nrm[ci], tan[ci]);
            rows.push(vec![q[0], q[1], q[2], u[0], u[1], n[0], n[1], n[2], t[0], t[1], t[2], t[3]]);
        }
    }
    std::fs::write(&a[2], serde_json::to_vec(&serde_json::json!({"corners": rows})).unwrap()).unwrap();
}
