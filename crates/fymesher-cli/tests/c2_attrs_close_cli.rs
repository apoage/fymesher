//! FYM-C2 (C1 leftover c): `run --attributes` with `clean.close=outer` ended with non-manifold edges (the owner's
//! hi-res reference: 1,015, not watertight) because `--attributes` turns FYM-A11's `cut_nonmanifold` on and the cut
//! keeps the edges it cannot pair non-manifold by design. With `close` (outer / force) the cut now stays off unless the
//! recipe sets it. Fixture: FYM-A13's glued sheets (a body with closed studs glued at one body edge each: the A11 angle
//! cut pairs faces of different sheets there and the edge stays non-manifold).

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
    let d = std::env::temp_dir().join(format!("fym_c2_{tag}_{}_{t}", std::process::id()));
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

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let n = dot(a, a).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

/// The body (icosphere `subdiv`, planar UV charts) and `studs` crossing tetrahedra on body edges that share no vertex
/// (same construction as scripts/attrs/a13_glued_sheets.py, edge studs only).
fn glued(subdiv: u32, studs: usize) -> (TriMesh, WedgeAttrs) {
    let sp = icosphere(1.0, subdiv);
    let mut p = sp.positions.clone();
    let mut t = sp.triangles.clone();
    let mut uv0: Vec<[f32; 2]> = Vec::new();
    for f in &sp.triangles {
        let c: [f64; 3] = [0, 1, 2].map(|k| f.iter().map(|&v| sp.positions[v as usize][k]).sum::<f64>());
        let ax = (0..3).max_by(|&i, &j| c[i].abs().total_cmp(&c[j].abs())).unwrap();
        let oth: Vec<usize> = (0..3).filter(|&i| i != ax).collect();
        let cell = ax * 2 + usize::from(c[ax] < 0.0);
        let (cu, cv) = ((cell % 3) as f64, (cell / 3) as f64);
        for &v in f {
            let q = sp.positions[v as usize];
            uv0.push([(0.3 * cu + 0.135 * (q[oth[0]] + 1.0)) as f32, (0.5 * cv + 0.225 * (q[oth[1]] + 1.0)) as f32]);
        }
    }
    let mut edges: Vec<(u32, u32)> =
        sp.triangles.iter().flat_map(|f| (0..3).map(move |k| (f[k].min(f[(k + 1) % 3]), f[k].max(f[(k + 1) % 3])))).collect();
    edges.sort_unstable();
    edges.dedup();
    let mut used = vec![false; p.len()];
    let mut made = 0;
    for (a, b) in edges {
        if made >= studs {
            break;
        }
        if used[a as usize] || used[b as usize] {
            continue;
        }
        let (pa, pb) = (p[a as usize], p[b as usize]);
        let m = [(pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0, (pa[2] + pb[2]) / 2.0];
        let n = unit(m);
        let l = dot(sub(pb, pa), sub(pb, pa)).sqrt();
        let tg = unit(cross(n, sub(pb, pa)));
        let at = |s: f64| [m[0] + s * l * n[0] + 0.3 * l * tg[0], m[1] + s * l * n[1] + 0.3 * l * tg[1], m[2] + s * l * n[2] + 0.3 * l * tg[2]];
        p.push(at(0.6));
        p.push(at(-0.6));
        let ids = [a, b, (p.len() - 2) as u32, (p.len() - 1) as u32];
        let c: [f64; 3] = [0, 1, 2].map(|k| ids.iter().map(|&i| p[i as usize][k]).sum::<f64>() / 4.0);
        for f in [[ids[0], ids[1], ids[2]], [ids[0], ids[3], ids[1]], [ids[1], ids[3], ids[2]], [ids[0], ids[2], ids[3]]] {
            let nn = cross(sub(p[f[1] as usize], p[f[0] as usize]), sub(p[f[2] as usize], p[f[0] as usize]));
            let f = if dot(nn, sub(p[f[0] as usize], c)) >= 0.0 { f } else { [f[0], f[2], f[1]] };
            t.push(f);
            let (u0, v0) = (0.905 + 0.09 * ((made as f64 * 0.618) % 1.0), (made as f64 * 0.0137) % 0.98);
            for &v in &f {
                let j = ids.iter().position(|&x| x == v).unwrap();
                uv0.push([(u0 + 0.004 * (j % 2) as f64) as f32, (v0 + 0.004 * (j / 2) as f64) as f32]);
            }
        }
        used[a as usize] = true;
        used[b as usize] = true;
        made += 1;
    }
    (TriMesh::new(p, t), WedgeAttrs { uv0, ..Default::default() })
}

fn run_clean(inp: &Path, out: &Path, extra: &[&str]) -> (Output, Value, fymesher_core::watertight::TopoSummary) {
    let mut c = Command::new(bin());
    c.args(["run", "builtin:clean", s(inp), "-o", s(out), "--attributes", "--allow-open", "--set", "clean.close=outer"]);
    for e in extra {
        c.args(["--set", e]);
    }
    let o = c.output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let j = json_of(&o);
    let f = std::fs::read_dir(out).unwrap().map(|e| e.unwrap().path()).find(|p| p.extension().is_some_and(|x| x == "glb")).unwrap();
    let (m, _) = fymesher_core::attrs::load_gltf_attrs(&f).unwrap();
    (o, j, topo_summary(&m))
}

#[test]
fn c2_attributes_close_outer_ends_without_nonmanifold_edges() {
    let d = test_dir("close");
    let (m, w) = glued(3, 40);
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();
    // the old default (cut on): what main wrote
    let (_, j0, t0) = run_clean(&inp, &d.join("cut"), &["clean.cut_nonmanifold=true"]);
    assert!(j0["clean"][0].get("nonmanifold_cut").is_some(), "{j0}");
    // the new default under close: no cut, the result is closed and manifold
    let (_, j1, t1) = run_clean(&inp, &d.join("nocut"), &[]);
    assert!(j1["clean"][0].get("nonmanifold_cut").is_none(), "close: the cut stays off unless set: {j1}");
    assert_eq!(t1.nonmanifold_edges, 0, "{t1:?}");
    assert_eq!(t1.boundary_edges, 0, "{t1:?}");
    assert!(t1.watertight, "{t1:?}");
    eprintln!("cut on: {t0:?}\ncut off: {t1:?}");
}

/// Two outward `3x3x3`-subdivided unit cubes (`108` faces each > `strip_max_tris = 64`) `[0,1]^3` and
/// `[1,2] x [-1,0] x [0,1]` sharing the 3 exterior degree-4 edges along `(1,0,0)-(1,0,1)` with planar non-flipped UVs.
/// Under `cut_nonmanifold=true` + `close=outer`, A11 splits the degree-4 edges into coincident index-disjoint edges
/// and `skin.outer` leaves the non-penetrating cubes untouched, so `f32` position welding sees 3 non-manifold edges
/// (`!watertight`). Under C2's default (`cut_nonmanifold=false` with `close=outer`), `fix_nonmanifold` + `close=outer`
/// ends with 0 non-manifold edges (`watertight`).
fn two_cubes_sharing_one_edge_uv() -> (TriMesh, WedgeAttrs) {
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut add_pt = |q: [f64; 3]| -> u32 {
        if let Some(i) = pos.iter().position(|p| p == &q) {
            return i as u32;
        }
        pos.push(q);
        (pos.len() - 1) as u32
    };
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut uv0: Vec<[f32; 2]> = Vec::new();
    let n = 3usize;
    for (ci, (lo, hi)) in [([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), ([1.0, -1.0, 0.0], [2.0, 0.0, 1.0])].into_iter().enumerate() {
        let mut g = |ix: usize, iy: usize, iz: usize| -> u32 {
            add_pt([
                lo[0] + (hi[0] - lo[0]) * ix as f64 / n as f64,
                lo[1] + (hi[1] - lo[1]) * iy as f64 / n as f64,
                lo[2] + (hi[2] - lo[2]) * iz as f64 / n as f64,
            ])
        };
        let mut cube_tris = Vec::with_capacity(108);
        for i in 0..n {
            for j in 0..n {
                let (a, b, c, d) = (g(i, j, 0), g(i + 1, j, 0), g(i + 1, j + 1, 0), g(i, j + 1, 0));
                cube_tris.extend([[a, c, b], [a, d, c]]);
                let (a, b, c, d) = (g(i, j, n), g(i + 1, j, n), g(i + 1, j + 1, n), g(i, j + 1, n));
                cube_tris.extend([[a, b, c], [a, c, d]]);
                let (a, b, c, d) = (g(i, 0, j), g(i + 1, 0, j), g(i + 1, 0, j + 1), g(i, 0, j + 1));
                cube_tris.extend([[a, b, c], [a, c, d]]);
                let (a, b, c, d) = (g(i, n, j), g(i + 1, n, j), g(i + 1, n, j + 1), g(i, n, j + 1));
                cube_tris.extend([[a, c, b], [a, d, c]]);
                let (a, b, c, d) = (g(0, i, j), g(0, i + 1, j), g(0, i + 1, j + 1), g(0, i, j + 1));
                cube_tris.extend([[a, c, b], [a, d, c]]);
                let (a, b, c, d) = (g(n, i, j), g(n, i + 1, j), g(n, i + 1, j + 1), g(n, i, j + 1));
                cube_tris.extend([[a, b, c], [a, c, d]]);
            }
        }
        for (fi, f) in cube_tris.into_iter().enumerate() {
            tris.push(f);
            let u_base = 0.02 + 0.48 * ci as f32 + 0.004 * (fi % 12) as f32;
            let v_base = 0.05 + 0.04 * (fi / 12) as f32;
            uv0.extend([[u_base, v_base], [u_base + 0.003, v_base], [u_base, v_base + 0.003]]);
        }
    }
    (TriMesh::new(pos, tris), WedgeAttrs { uv0, ..Default::default() })
}

#[test]
fn c2v_attributes_close_outer_touching_edge_fails_with_cut_and_passes_by_default() {
    let d = test_dir("touching_edge");
    let (m, w) = two_cubes_sharing_one_edge_uv();
    assert_eq!(topo_summary(&m).nonmanifold_edges, 3);
    let inp = d.join("in.glb");
    fymesher_core::attrs::save_attrs(&inp, &m, Some(&w)).unwrap();

    let (_, j0, t0) = run_clean(&inp, &d.join("cut"), &["clean.cut_nonmanifold=true"]);
    assert!(j0["clean"][0].get("nonmanifold_cut").is_some(), "{j0}");
    assert!(t0.nonmanifold_edges >= 1 && !t0.watertight, "cut_nonmanifold=true keeps welded degree-4 edges: {t0:?}");

    let (_, j1, t1) = run_clean(&inp, &d.join("nocut"), &[]);
    assert!(j1["clean"][0].get("nonmanifold_cut").is_none(), "{j1}");
    assert_eq!(t1.nonmanifold_edges, 0, "{t1:?}");
    assert_eq!(t1.boundary_edges, 0, "{t1:?}");
    assert!(t1.watertight, "{t1:?}");
}

#[cfg(all(unix, debug_assertions))]
#[test]
fn c2v_closed_retry_ticks_progress_and_checkpoints_cancel() {
    let d = test_dir("retry_cancel");
    let s0 = icosphere(1.0, 4);
    let pos: Vec<[f64; 3]> = s0
        .positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let mut x = ((i as u64).wrapping_mul(2_654_435_761).wrapping_add(12_345)) & 0xffff_ffff;
            x ^= x >> 13;
            x = (x.wrapping_mul(0x5bd1_e995)) & 0xffff_ffff;
            x ^= x >> 15;
            let k = 1.0 + 0.6 * (x as f64 / 4_294_967_296.0 - 0.5);
            [p[0] * k, p[1] * k, p[2] * k]
        })
        .collect();
    let spiky = TriMesh::new(pos, s0.triangles);
    let inp = d.join("spiky.obj");
    let out = d.join("out.glb");
    let ev = d.join("events.jsonl");
    fymesher_core::io::save(&inp, &spiky).unwrap();

    let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args(["clean", s(&inp), "-o", s(&out), "--params", r#"{"eps":0.08}"#, "--progress", s(&ev)])
        .env("FYMESHER_DEBUG_TEST_CANCEL_AT_STAGE", "clean.closed_retry")
        .status()
        .unwrap();
    assert_eq!(o.code(), Some(130));
    assert!(!out.exists(), "cancelled retry must not leave partial output");
    let evs: Vec<Value> = std::fs::read_to_string(&ev)
        .unwrap()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    let last = evs.last().expect("progress events written");
    assert_eq!(last["event"], "error", "{last}");
    assert_eq!(last["reason"], "cancelled", "{last}");
    assert_eq!(last["via"], "checkpoint", "{last}");
    assert_eq!(last["stage"], "clean.closed_retry", "{last}");
    let _ = std::fs::remove_dir_all(&d);
}
