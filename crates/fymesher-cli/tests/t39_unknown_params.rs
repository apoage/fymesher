//! FYM-T39 item 6 (D4 P3 a): `--params` JSON with an unknown key (a typo, or a key at the wrong nesting level) is
//! refused with exit 2 and names the key, on `clean`, `features`, `field` (`--params` and `--feature-params`).
//! `guide-check --params` joined them in FYM-T42 (GuideParams in quad/guided.rs).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CUBE: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";

fn sub(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("t39p_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("cube.obj"), CUBE).unwrap();
    d
}

fn run_in(cwd: &Path, args: &[&str]) -> Output {
    Command::new("timeout").args(["60", env!("CARGO_BIN_EXE_fymesher")]).args(args).current_dir(cwd).output().expect("timeout must be installed")
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

fn assert_rejected(tag: &str, o: &Output, flag: &str, key: &str) {
    let e = err(o);
    assert_eq!(o.status.code(), Some(2), "[{tag}] {e}");
    assert!(e.contains(flag) && e.contains("unknown field") && e.contains(key), "[{tag}] {e}");
}

#[test]
fn t39_clean_params_reject_unknown_keys() {
    let d = sub("clean");
    for (tag, p, key) in [("typo", r#"{"k22":4}"#, "k22"), ("nested", r#"{"clean":{"k2":4}}"#, "clean")] {
        let out = format!("c_{tag}.obj");
        let o = run_in(&d, &["clean", "cube.obj", "-o", &out, "--params", p]);
        assert_rejected(tag, &o, "--params", key);
        assert!(!d.join(&out).exists(), "[{tag}] nothing may be written");
    }
    let o = run_in(&d, &["clean", "cube.obj", "-o", "c_ok.obj", "--params", r#"{"k2":4,"seal":true}"#]);
    assert!(o.status.success(), "{}", err(&o));
}

#[test]
fn t39_features_params_reject_unknown_keys() {
    let d = sub("features");
    for (tag, p, key) in [("typo", r#"{"angle_h":40}"#, "angle_h"), ("nested", r#"{"voting":{"rings":2}}"#, "voting")] {
        let o = run_in(&d, &["features", "cube.obj", "--mode", "voting", "--params", p]);
        assert_rejected(tag, &o, "--params", key);
    }
    let o = run_in(&d, &["features", "cube.obj", "--mode", "voting", "--params", r#"{"angle_hi":40,"rings":2}"#]);
    assert!(o.status.success(), "{}", err(&o));
}

#[test]
fn t39_field_params_reject_unknown_keys() {
    let d = sub("field");
    for (tag, p, key) in [("typo", r#"{"hard_featuers":true}"#, "hard_featuers"), ("nested", r#"{"field":{"poles":true}}"#, "field")] {
        let o = run_in(&d, &["field", "cube.obj", "-o", "f.json", "--params", p]);
        assert_rejected(tag, &o, "--params", key);
    }
    let o = run_in(&d, &["field", "cube.obj", "-o", "f.json", "--feature-params", r#"{"angle_hii":40}"#]);
    assert_rejected("feature-params", &o, "--feature-params", "angle_hii");
    let o = run_in(&d, &["field", "cube.obj", "-o", "f_ok.json", "--params", r#"{"hard_features":true,"poles":true}"#]);
    assert!(o.status.success(), "{}", err(&o));
}

/// FYM-T42: `guide-check --params` refuses unknown keys (GuideParams has `deny_unknown_fields`; it was the one
/// `BUG:` ignored test of T39). The required arguments are given so the refusal can only come from the params.
#[test]
fn t39_guide_check_params_reject_unknown_keys() {
    let d = sub("gc");
    std::fs::write(d.join("g.json"), r#"{"version":1}"#).unwrap();
    let base = ["guide-check", "cube.obj", "--guides", "g.json", "--surface", "cube.obj", "--s0", "0.5"];
    let mut typo = base.to_vec();
    typo.extend(["--params", r#"{"imprnt":true}"#]);
    assert_rejected("typo", &run_in(&d, &typo), "--params", "imprnt");
    let mut nested = base.to_vec();
    nested.extend(["--params", r#"{"guide":{"extra_loop_spacing_rel":2.0}}"#]);
    assert_rejected("nested", &run_in(&d, &nested), "--params", "guide");
    let mut ok = base.to_vec();
    ok.extend(["--params", r#"{"extra_loop_spacing_rel":2.0}"#]);
    let o = run_in(&d, &ok);
    assert!(o.status.success(), "{}", err(&o));
}
