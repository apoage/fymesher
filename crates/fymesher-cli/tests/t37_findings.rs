//! FYM-T37: CLI-level fixes from review R6 (F1 / F6 / F7: no duplicate or zero-area faces from the flow solver).
//! Every run is under `timeout`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CUBE: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";

fn sub(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("t37_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_in(cwd: &Path, args: &[&str]) -> Output {
    Command::new("timeout").args(["60", env!("CARGO_BIN_EXE_fymesher")]).args(args).current_dir(cwd).output().expect("timeout must be installed")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

/// `(positions, faces)` of an OBJ (0-based faces).
fn read_obj(p: &Path) -> (Vec<[f64; 3]>, Vec<Vec<usize>>) {
    let t = std::fs::read_to_string(p).unwrap();
    let (mut v, mut f) = (Vec::new(), Vec::new());
    for l in t.lines() {
        let w: Vec<&str> = l.split_whitespace().collect();
        match w.first() {
            Some(&"v") => v.push([w[1].parse().unwrap(), w[2].parse().unwrap(), w[3].parse().unwrap()]),
            Some(&"f") => f.push(w[1..].iter().map(|x| x.split('/').next().unwrap().parse::<usize>().unwrap() - 1).collect()),
            _ => {}
        }
    }
    (v, f)
}

/// Faces repeating another face's vertex set, and faces with a repeated vertex or (near-)zero area.
fn dup_and_zero_area(p: &Path) -> (usize, usize) {
    let (v, f) = read_obj(p);
    let mut seen = std::collections::HashSet::new();
    let mut dup = 0;
    let mut zero = 0;
    for face in &f {
        let mut k = face.clone();
        k.sort_unstable();
        if !seen.insert(k.clone()) {
            dup += 1;
        }
        k.dedup();
        let mut n = [0.0f64; 3];
        for i in 0..face.len() {
            let (a, b) = (v[face[i]], v[face[(i + 1) % face.len()]]);
            n[0] += a[1] * b[2] - a[2] * b[1];
            n[1] += a[2] * b[0] - a[0] * b[2];
            n[2] += a[0] * b[1] - a[1] * b[0];
        }
        if k.len() != face.len() || (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() < 1e-9 {
            zero += 1;
        }
    }
    (dup, zero)
}

/// 24 x 16 UV sphere (720 triangles), minus triangle `drop` when given.
fn uv_sphere_obj(drop: Option<usize>) -> String {
    let (su, sv) = (24usize, 16usize);
    let mut v: Vec<[f64; 3]> = Vec::new();
    for i in 1..sv {
        let phi = std::f64::consts::PI * i as f64 / sv as f64;
        for j in 0..su {
            let th = 2.0 * std::f64::consts::PI * j as f64 / su as f64;
            v.push([phi.sin() * th.cos(), phi.cos(), phi.sin() * th.sin()]);
        }
    }
    let (top, bot) = (v.len(), v.len() + 1);
    v.push([0.0, 1.0, 0.0]);
    v.push([0.0, -1.0, 0.0]);
    let mut f: Vec<[usize; 3]> = Vec::new();
    for i in 0..sv - 2 {
        for j in 0..su {
            let j2 = (j + 1) % su;
            let (a, b, c, d) = (i * su + j, i * su + j2, (i + 1) * su + j, (i + 1) * su + j2);
            f.push([a, c, d]);
            f.push([a, d, b]);
        }
    }
    for j in 0..su {
        let j2 = (j + 1) % su;
        f.push([top, (sv - 2) * su + j2, (sv - 2) * su + j]);
        f.push([bot, j, j2]);
    }
    let mut s = String::new();
    for p in &v {
        s += &format!("v {} {} {}\n", p[0], p[1], p[2]);
    }
    for (i, t) in f.iter().enumerate() {
        if Some(i) != drop {
            s += &format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1);
        }
    }
    s
}

/// F1 / F6: the 12-triangle cube at budget 4 used to give a "pillow" (two quads on the same 4 vertices, opposite
/// orientation) at exit 0 with 0 defects reported; now no output has a duplicate face: a clean "too small" error
/// (exit 2, nothing written) or a valid mesh.
#[test]
fn t37_f6_budget_4_cube_is_no_pillow() {
    let d = sub("f6");
    std::fs::write(d.join("cube.obj"), CUBE).unwrap();
    let o = run_in(&d, &["quad", "cube.obj", "-o", "q", "--budgets", "4", "--mode", "quad", "--params", r#"{"integer_solver":"flow"}"#]);
    let err = stderr(&o);
    match o.status.code() {
        Some(2) => assert!(err.contains("too small"), "{err}"),
        Some(0) => {
            let (dup, zero) = dup_and_zero_area(&d.join("q/lod0_quads_v01.obj"));
            assert_eq!((dup, zero), (0, 0), "{err}");
        }
        c => panic!("exit {c:?}: {err}"),
    }
}

/// F7: a UV sphere minus one triangle (a 3-edge hole) used to leave 6 zero-area quads at exit 0.
#[test]
fn t37_f7_open_sphere_has_no_zero_area_quads() {
    let d = sub("f7");
    std::fs::write(d.join("s.obj"), uv_sphere_obj(Some(672))).unwrap();
    let o = run_in(&d, &["quad", "s.obj", "-o", "q", "--budgets", "500", "--mode", "quad", "--params", r#"{"integer_solver":"flow"}"#]);
    let err = stderr(&o);
    assert!(o.status.success(), "known-good open UV sphere must exit 0, got {:?}: {err}", o.status.code());
    let obj_path = d.join("q/lod0_quads_v01.obj");
    let (dup, zero) = dup_and_zero_area(&obj_path);
    assert_eq!((dup, zero), (0, 0), "{err}");
    let (v, f) = read_obj(&obj_path);
    assert!(!f.is_empty(), "expected non-empty quad output");
    let used: std::collections::HashSet<usize> = f.iter().flat_map(|face| face.iter().copied()).collect();
    assert_eq!(used.len(), v.len(), "repaired flow output must not leave unreferenced vertices ({} vs {})", used.len(), v.len());
}
