//! FYM-FIX344: a guided quad run that would write a LOD without faces is refused like the unguided one (exit 2).
//! The symmetry steps (clip, reduction, mirror weld) run after the LOD chain's own check and can remove every face.

use std::path::Path;
use std::process::Command;

/// The closed 24 x 8 cylinder (radius 0.3, z in [-0.5, 0.5]) under examples/guides/barrel_v01.json.
fn cylinder() -> String {
    let (n, m, r) = (24usize, 8usize, 0.3f64);
    let mut s = String::new();
    for j in 0..=m {
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            s += &format!("v {} {} {}\n", r * a.cos(), r * a.sin(), -0.5 + j as f64 / m as f64);
        }
    }
    s += "v 0 0 -0.5\nv 0 0 0.5\n";
    let (bot, top) = ((m + 1) * n + 1, (m + 1) * n + 2); // 1-based
    for j in 0..m {
        for i in 0..n {
            let (a, b) = (j * n + i + 1, j * n + (i + 1) % n + 1);
            s += &format!("f {a} {b} {}\nf {a} {} {}\n", b + n, b + n, a + n);
        }
    }
    for i in 0..n {
        let i2 = (i + 1) % n;
        s += &format!("f {bot} {} {}\nf {top} {} {}\n", i2 + 1, i + 1, m * n + i + 1, m * n + i2 + 1);
    }
    s
}

/// `named` is the budget the one error line must name.
fn refused(name: &str, budgets: &str, named: usize, extra: &[&str]) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("quad_empty_lod_guided").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("in.obj"), cylinder()).unwrap();
    let guides = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/guides/barrel_v01.json");
    let out = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args(["quad", "in.obj", "-o", "d", "--budgets", budgets, "--guides"])
        .arg(&guides)
        .args(extra)
        .current_dir(&dir)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{name}: stderr: {err}");
    let lines: Vec<&str> = err.lines().filter(|l| l.starts_with("fymesher:")).collect();
    let want = format!("quad: budget {named} is too small: no valid quad mesh survives");
    assert!(lines.len() == 1 && lines[0].contains(&want) && lines[0].contains("raise the budget"), "{name}: {err}");
    for k in 0..budgets.split(',').count() {
        assert!(!dir.join(format!("d/lod{k}_quads_v01.obj")).exists(), "{name}: LOD{k} was written");
    }
}

#[test]
fn guided_empty_lod_is_refused() {
    refused("b4", "4", 4, &[]);
}

#[test]
fn guided_empty_small_lod_of_a_chain_is_refused() {
    // budget 48 alone gives faces: only the small LOD is empty
    refused("b48_4", "48,4", 4, &[]);
    refused("b4_48", "4,48", 4, &[]);
    // of two empty LODs the larger is named, as in the unguided chain (largest budget first)
    refused("b48_1_4", "48,1,4", 4, &[]);
}

#[test]
fn guided_half_mode_empty_lod_is_refused() {
    let half = ["--params", r#"{"guide":{"symmetry_mode":"half"}}"#];
    refused("half_b8", "8", 8, &half);
    refused("half_b48_5", "48,5", 5, &half);
    // the half's own chain refuses first: the error names the budget asked for, not the half's
    refused("half_b1", "1", 1, &half);
}
