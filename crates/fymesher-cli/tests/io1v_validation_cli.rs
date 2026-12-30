//! FYM-IO1v CLI validation tests:
//! - `builtin:game-multipart` runs under `--attributes` with `$budget.tris` substituted and `load.weld exact` carried
//!   (merge interaction between FYM-IO1 `load.weld exact` and FYM-A12 multi-part `--attributes`);
//! - `builtin:remesh-budget` runs under `--attributes` with `$budget.tris` substituted and keeps the UVs (AGY-FIX289);
//! - all other `$budget.tris` builtin recipes whose steps do not carry attributes exit 2 with a one-line error naming
//!   the unsupported step (never an unresolved `"$budget.tris"` type error).

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("io1v_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str]) -> Output {
    Command::new("timeout").args(["120", env!("CARGO_BIN_EXE_fymesher")]).args(args).output().unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn two_part_uv_obj(n: usize) -> String {
    let mut out = String::new();
    for part in 0..2 {
        let z0 = part as f64 * 0.5;
        for j in 0..=n {
            for i in 0..=n {
                out += &format!("v {} {} {}\n", i as f64 / n as f64, j as f64 / n as f64, z0);
            }
        }
        for j in 0..=n {
            for i in 0..=n {
                out += &format!("vt {} {}\n", i as f64 / n as f64, j as f64 / n as f64);
            }
        }
    }
    let stride = (n + 1) * (n + 1);
    for part in 0..2 {
        let base = part * stride;
        for j in 0..n {
            for i in 0..n {
                let a = base + j * (n + 1) + i + 1;
                let (b, c, d) = (a + 1, a + n + 2, a + n + 1);
                out += &format!("f {a}/{a} {b}/{b} {c}/{c}\nf {a}/{a} {c}/{c} {d}/{d}\n");
            }
        }
    }
    out
}

#[test]
fn io1v_builtin_game_multipart_runs_under_attributes_and_resolves_budget_tris() {
    let d = test_dir("mp_attrs");
    let inp = d.join("two.obj");
    std::fs::write(&inp, two_part_uv_obj(6)).unwrap();

    // 1. Default budget (`$budget.tris` = 50000) resolves cleanly under `--attributes`
    let o_def = d.join("o_def");
    let r = run(&["run", "builtin:game-multipart", s(&inp), "-o", s(&o_def), "--attributes"]);
    assert!(r.status.success(), "exit {:?}: {}", r.status.code(), String::from_utf8_lossy(&r.stderr));
    let j: Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(j["attributes"], json!(true));
    assert_eq!(j["uv0"], json!(true));
    assert!(o_def.join("out.glb").is_file());

    // 2. Overridden `--set budget.tris=40` reduces the multi-part mesh while keeping UVs
    let o_40 = d.join("o_40");
    let r40 = run(&["run", "builtin:game-multipart", s(&inp), "-o", s(&o_40), "--attributes", "--set", "budget.tris=40"]);
    assert!(r40.status.success(), "exit {:?}: {}", r40.status.code(), String::from_utf8_lossy(&r40.stderr));
    let j40: Value = serde_json::from_slice(&r40.stdout).unwrap();
    assert!(j40["faces"].as_u64().unwrap() <= 42, "{j40}");
    assert_eq!(j40["uv0"], json!(true));

    // 3. AGY-FIX289: `remesh.tri` carries attributes, so `builtin:remesh-budget` runs with `$budget.tris` substituted
    // (default 50000, then overridden) and the written mesh keeps one UV per corner
    for (tag, extra, budget) in [("rb_def", &[][..], 50000usize), ("rb_2000", &["--set", "budget.tris=2000"][..], 2000)] {
        let out = d.join(tag);
        let mut args = vec!["run", "builtin:remesh-budget", s(&inp), "-o", s(&out), "--attributes"];
        args.extend_from_slice(extra);
        let o = run(&args);
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(o.status.success(), "{tag} exit {:?}: {e}", o.status.code());
        assert!(!e.contains("$budget.tris"), "{tag} leaked unresolved $budget.tris: {e}");
        let j: Value = serde_json::from_slice(&o.stdout).unwrap();
        assert_eq!(j["attributes"], json!(true));
        assert_eq!(j["uv0"], json!(true));
        let (m, w) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
        assert!(m.n_faces().abs_diff(budget) <= budget / 20, "{tag}: {} faces for budget {budget}", m.n_faces());
        assert_eq!(w.uv0.len(), 3 * m.n_faces(), "{tag}: TEXCOORD_0 count");
    }

    // 4. The remaining `$budget.tris` builtins whose modules do not carry attributes exit 2 with a one-line refusal
    // naming the unsupported step (never an unresolved `$budget.tris` error).
    for (rec, step_mod) in [
        ("builtin:field-predec", "field.cross"),
        ("builtin:remesh-quad", "quad.route_a"),
        ("builtin:remesh-quad-dominant", "quad.route_a"),
        ("builtin:work", "decimate.work"),
    ] {
        let o = run(&["run", rec, s(&inp), "-o", s(&d.join("refused")), "--attributes"]);
        let e = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(2), "{rec}: {e}");
        assert_eq!(e.trim_end().lines().count(), 1, "{rec} one line: {e}");
        assert!(!e.contains("$budget.tris"), "{rec} leaked unresolved $budget.tris: {e}");
        assert!(e.contains(step_mod), "{rec} must name {step_mod}: {e}");
    }
}
