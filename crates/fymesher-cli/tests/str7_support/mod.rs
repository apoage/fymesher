//! FYM-STR7: helpers of the `str7_*` invariant tests. Every check reads the mesh FILE the command wrote.
//! `FYM_STR7_BIN` swaps in another binary: a wrapper that damages the written files shows each test red.
#![allow(dead_code)]

use fymesher_core::TriMesh;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("str7").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub struct Run {
    pub code: i32,
    pub json: Value,
    pub stderr: String,
}

pub fn fym_env(cwd: &Path, env: &[(&str, &str)], args: &[&str]) -> Run {
    let bin = std::env::var("FYM_STR7_BIN").unwrap_or_else(|_| env!("CARGO_BIN_EXE_fymesher").to_string());
    let o = Command::new(bin).args(args).envs(env.iter().copied()).current_dir(cwd).output().unwrap();
    let stderr = String::from_utf8_lossy(&o.stderr).into_owned();
    Run { code: o.status.code().unwrap_or(-1), json: serde_json::from_slice(&o.stdout).unwrap_or(Value::Null), stderr }
}

pub fn fym(cwd: &Path, args: &[&str]) -> Run {
    fym_env(cwd, &[], args)
}

pub fn load(p: &Path) -> TriMesh {
    fymesher_core::io::load(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

pub fn save(p: &Path, m: &TriMesh) {
    fymesher_core::io::save(p, m).unwrap();
}

pub fn ball(r: f64, subdiv: u32, center: [f64; 3]) -> TriMesh {
    let mut m = fymesher_core::primitives::icosphere(r, subdiv);
    for p in &mut m.positions {
        for k in 0..3 {
            p[k] += center[k];
        }
    }
    m
}

pub fn join(parts: &[TriMesh]) -> TriMesh {
    let (mut pos, mut tri) = (Vec::new(), Vec::new());
    for p in parts {
        let off = pos.len() as u32;
        pos.extend_from_slice(&p.positions);
        tri.extend(p.triangles.iter().map(|t| t.map(|v| v + off)));
    }
    TriMesh::new(pos, tri)
}

pub fn scaled(m: &TriMesh, s: f64) -> TriMesh {
    TriMesh::new(m.positions.iter().map(|p| p.map(|x| x * s)).collect(), m.triangles.clone())
}

pub fn flipped(m: &TriMesh, which: impl Fn(usize) -> bool) -> TriMesh {
    let mut o = m.clone();
    for (f, t) in o.triangles.iter_mut().enumerate() {
        if which(f) {
            t.swap(1, 2);
        }
    }
    o
}

/// one part of a mesh: faces joined by shared positions (bit-equal positions are one vertex)
#[derive(Clone, Debug)]
pub struct Part {
    pub faces: usize,
    pub area: f64,
    pub volume: f64,
    pub center: [f64; 3],
}

pub fn parts(m: &TriMesh) -> Vec<Part> {
    let mut id = std::collections::HashMap::new();
    let weld: Vec<usize> = m
        .positions
        .iter()
        .map(|p| {
            let n = id.len();
            *id.entry(p.map(f64::to_bits)).or_insert(n)
        })
        .collect();
    let mut parent: Vec<usize> = (0..id.len()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for t in &m.triangles {
        for k in 1..3 {
            let (a, b) = (find(&mut parent, weld[t[0] as usize]), find(&mut parent, weld[t[k] as usize]));
            parent[a] = b;
        }
    }
    let mut acc: std::collections::BTreeMap<usize, Part> = Default::default();
    for t in &m.triangles {
        let [a, b, c] = t.map(|v| m.positions[v as usize]);
        let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let area = 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let e = acc.entry(find(&mut parent, weld[t[0] as usize])).or_insert(Part { faces: 0, area: 0.0, volume: 0.0, center: [0.0; 3] });
        e.faces += 1;
        e.area += area;
        e.volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0;
        for k in 0..3 {
            e.center[k] += area * (a[k] + b[k] + c[k]) / 3.0;
        }
    }
    acc.into_values()
        .map(|mut p| {
            p.center = p.center.map(|x| x / p.area);
            p
        })
        .collect()
}

/// the output part nearest to each input part
pub fn nearest<'a>(want: &Part, got: &'a [Part]) -> &'a Part {
    let d = |p: &Part| (0..3).map(|k| (p.center[k] - want.center[k]).powi(2)).sum::<f64>();
    got.iter().min_by(|a, b| d(a).total_cmp(&d(b))).unwrap()
}

/// every vertex a face of `out` uses lies inside the bounds of `input` widened by `rel` x its bbox diagonal
pub fn assert_inside(name: &str, input: &TriMesh, out: &TriMesh, rel: f64) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &input.positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let eps = rel * (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f64>().sqrt();
    assert!(!out.triangles.is_empty(), "{name}: empty output");
    for &v in out.triangles.iter().flatten() {
        let p = out.positions[v as usize];
        assert!((0..3).all(|k| p[k].is_finite() && p[k] >= lo[k] - eps && p[k] <= hi[k] + eps), "{name}: vertex {p:?} outside [{lo:?}, {hi:?}] by more than {eps}");
    }
}
