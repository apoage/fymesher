//! FYM-FIX302: a quad run that would write a LOD without faces is refused (exit 2), it never exits 0.

use std::path::Path;
use std::process::Command;

const TET: &str = "v 1 1 1\nv 1 -1 -1\nv -1 1 -1\nv -1 -1 1\nf 1 2 3\nf 1 4 2\nf 1 3 4\nf 2 4 3\n";
const TRI: &str = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";

fn refused(name: &str, obj: &[u8], budgets: &str) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("quad_empty_lod").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("in.obj"), obj).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_fymesher")).args(["quad", "in.obj", "-o", "d", "--budgets", budgets]).current_dir(&dir).output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{name}: stderr: {err}");
    let lines: Vec<&str> = err.lines().filter(|l| l.starts_with("fymesher:")).collect();
    assert!(lines.len() == 1 && lines[0].contains("too small") && lines[0].contains("raise the budget"), "{name}: {err}");
    assert!(!dir.join("d/lod0_quads_v01.obj").exists(), "{name}: an output was written");
}

#[test]
fn empty_lod_is_refused_tetrahedron() {
    refused("tet", TET.as_bytes(), "100");
    refused("tet_b4", TET.as_bytes(), "4");
}

#[test]
fn empty_lod_is_refused_single_triangle() {
    refused("tri", TRI.as_bytes(), "10");
}

#[test]
fn empty_lod_is_refused_sphere_budget_1() {
    // the 48 x 20 UV sphere of the check: the extraction gives 4 triangles, the LOD reduction removes them all
    let (seg, rings) = (48, 20);
    let mut s = String::from("v 0 0 -1\n");
    for k in 1..rings {
        let th = std::f64::consts::PI * k as f64 / rings as f64;
        for i in 0..seg {
            let a = std::f64::consts::TAU * i as f64 / seg as f64;
            s += &format!("v {} {} {}\n", th.sin() * a.cos(), th.sin() * a.sin(), -th.cos());
        }
    }
    s += "v 0 0 1\n";
    let top = 2 + (rings - 1) * seg;
    let id = |k: usize, i: usize| 2 + k * seg + i % seg; // OBJ indices are 1-based
    for i in 0..seg {
        s += &format!("f 1 {} {}\n", id(0, i + 1), id(0, i));
        for k in 0..rings - 2 {
            s += &format!("f {} {} {}\nf {} {} {}\n", id(k, i), id(k, i + 1), id(k + 1, i + 1), id(k, i), id(k + 1, i + 1), id(k + 1, i));
        }
        s += &format!("f {top} {} {}\n", id(rings - 2, i), id(rings - 2, i + 1));
    }
    refused("sphere", s.as_bytes(), "1");
}
