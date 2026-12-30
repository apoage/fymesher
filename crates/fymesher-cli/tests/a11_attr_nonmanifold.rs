//! FYM-A11: the documented keep-UV recipe (`clean.t210` weld only + `decimate.qem`) under `run --attributes` opened
//! closed game bake meshes: their sheets touch at a face / an edge (non-manifold edges), and clean's duplicate drop +
//! manifold sanitize dropped faces there. Under `--attributes`, `clean.t210` now cuts such edges
//! (`cut_nonmanifold`, on unless the recipe sets it), so the position-welded output keeps 0 boundary edges.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::primitives::icosphere;
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;
use serde_json::Value;

fn bin() -> PathBuf {
    std::env::var_os("FYMESHER_BIN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_fymesher")))
}

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_a11_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn json_of(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| {
        panic!("stdout is not JSON ({e}): {}\nstderr: {}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
    })
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn unit(a: [f64; 3]) -> [f64; 3] {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

/// Two closed icospheres touching at one shared triangle (opposite winding; 3 edges with 4 faces each): sphere B is
/// sphere A mirrored across that face's plane, winding reversed, the shared vertices copied bit-exactly.
fn glued_spheres() -> TriMesh {
    let a = icosphere(1.0, 2);
    let t = a.triangles[0];
    let (pa, pb, pc) = (a.positions[t[0] as usize], a.positions[t[1] as usize], a.positions[t[2] as usize]);
    let (u, v) = (sub(pb, pa), sub(pc, pa));
    let n = unit([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]);
    let mut pos = a.positions.clone();
    for (i, p) in a.positions.iter().enumerate() {
        if t.contains(&(i as u32)) {
            pos.push(*p);
        } else {
            let d = (p[0] - pa[0]) * n[0] + (p[1] - pa[1]) * n[1] + (p[2] - pa[2]) * n[2];
            pos.push([p[0] - 2.0 * d * n[0], p[1] - 2.0 * d * n[1], p[2] - 2.0 * d * n[2]]);
        }
    }
    let nv = a.n_verts() as u32;
    let mut tris = a.triangles.clone();
    tris.extend(a.triangles.iter().map(|f| [f[0] + nv, f[2] + nv, f[1] + nv]));
    TriMesh::new(pos, tris)
}

/// One UV chart per face (every edge a seam: the densest atlas there is, so every vertex is split on load).
fn chart_per_face(m: &TriMesh) -> WedgeAttrs {
    let n = m.n_faces();
    let g = (n as f64).sqrt().ceil() as usize;
    let cell = 1.0 / g as f32;
    let mut uv0 = Vec::with_capacity(3 * n);
    for f in 0..n {
        let (x, y) = ((f % g) as f32 * cell, (f / g) as f32 * cell);
        uv0.extend([[x, y], [x + 0.8 * cell, y], [x, y + 0.8 * cell]]);
    }
    WedgeAttrs { uv0, ..Default::default() }
}

fn recipe(cut: Option<bool>, target: usize) -> String {
    let c = cut.map(|b| format!(r#","cut_nonmanifold":{b}"#)).unwrap_or_default();
    format!(
        r#"{{"recipe":1,"id":"a11","load":{{"weld":{{"mode":"raw"}}}},"steps":[
 {{"do":"run","id":"clean","module":"clean.t210","params":{{"weld":1e-7,"min_escapes":0,"strip":false,"strip_after_seal":false,"repair_k3":false,"repair_partner":false,"repair_patches":false,"fix_nonmanifold":false,"fix_orientation":false,"seal":false,"passes":1{c}}}}},
 {{"do":"save","id":"c","path":"clean.glb"}},
 {{"do":"run","id":"dec","module":"decimate.qem","params":{{"target_faces":{target},"attributes":{{"seam_mode":"free"}}}}}},
 {{"do":"save","id":"o","path":"out.glb"}}]}}"#
    )
}

fn run(d: &Path, inp: &Path, cut: Option<bool>, tag: &str) -> (Value, TriMesh, TriMesh) {
    let rec = d.join(format!("{tag}.json"));
    std::fs::write(&rec, recipe(cut, 120)).unwrap();
    let out = d.join(tag);
    let o = Command::new(bin()).args(["run", s(&rec), s(inp), "-o", s(&out), "--attributes"]).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{tag}: {}", String::from_utf8_lossy(&o.stderr));
    let (c, _) = fymesher_core::attrs::load_gltf_attrs(&out.join("clean.glb")).unwrap();
    let (m, w) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!(w.uv0.len(), 3 * m.n_faces());
    (json_of(&o), c, m)
}

#[test]
fn a11_attributes_clean_keeps_a_glued_closed_input_closed() {
    let d = test_dir("glued");
    let m = glued_spheres();
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&chart_per_face(&m))).unwrap();
    let (raw, _) = fymesher_core::attrs::load_gltf_attrs(&inp).unwrap();
    let t_in = topo_summary(&raw);
    assert_eq!((t_in.boundary_edges, t_in.nonmanifold_edges), (0, 3), "closed, 3 non-manifold edges: {t_in:?}");

    // default under --attributes: cut, closed after clean and after decimate, every input face through clean
    let (j, c, out) = run(&d, &inp, None, "auto");
    assert_eq!(topo_summary(&c).boundary_edges, 0, "clean output: {j}");
    assert_eq!(c.n_faces(), m.n_faces(), "no face dropped by clean");
    let t_out = topo_summary(&out);
    assert_eq!(t_out.boundary_edges, 0, "decimated output: {t_out:?} {j}");
    assert_eq!(j["decimate"][0]["faces_out"].as_u64(), Some(120), "{j}");
    assert_eq!(j["decimate"][0]["attributes"]["uv_flips_out"], 0, "{j}");
    assert_eq!(j["decimate"][0]["attributes"]["boundary_loops_in"], 0, "{j}");
    let cut = &j["clean"][0]["nonmanifold_cut"];
    assert_eq!((cut["nonmanifold_edges_in"].as_u64(), cut["opposite_duplicate_pairs"].as_u64(), cut["edges_unpaired"].as_u64()), (Some(3), Some(1), Some(0)), "{j}");

    // the recipe may turn it off: the old behaviour (clean opens the welded mesh)
    let (j0, c0, _) = run(&d, &inp, Some(false), "off");
    assert!(topo_summary(&c0).boundary_edges > 0, "{j0}");
    assert!(j0["clean"][0].get("nonmanifold_cut").is_none(), "{j0}");
}

#[test]
fn a11_attributes_clean_bytes_unchanged_on_a_manifold_input() {
    // a manifold input: the automatic cut changes nothing (same output bytes as `cut_nonmanifold: false`)
    let d = test_dir("manifold");
    let m = icosphere(1.0, 3);
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&chart_per_face(&m))).unwrap();
    let (ja, _, _) = run(&d, &inp, None, "auto");
    let (jb, _, _) = run(&d, &inp, Some(false), "off");
    for f in ["clean.glb", "out.glb"] {
        assert_eq!(std::fs::read(d.join("auto").join(f)).unwrap(), std::fs::read(d.join("off").join(f)).unwrap(), "{f}");
    }
    assert!(ja["clean"][0].get("nonmanifold_cut").is_none(), "{ja}");
    assert_eq!(ja["decimate"], jb["decimate"]);
}
