//! FYM-T41 backlog sweep: items that still reproduced on main 872e578.
//!  1. `decimate --work` and `quad --rb-params` JSON refuse unknown keys (D7 P3-4; nested `fair_params` too).
//!  2. `bench` IO errors name the path (T20 review S4).
//!  3. `run --attributes` does not refuse a recipe that happens to be called `run.json` in `--out` (it writes no run.json).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CUBE: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";

fn sub(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("t41_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("cube.obj"), CUBE).unwrap();
    d
}

fn run_in(cwd: &Path, args: &[&str]) -> Output {
    Command::new("timeout").args(["600", env!("CARGO_BIN_EXE_fymesher")]).args(args).current_dir(cwd).output().expect("timeout must be installed")
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

#[test]
fn t41_decimate_work_rejects_unknown_keys() {
    let d = sub("work");
    for (tag, p, key) in [
        ("typo", r#"{"d7_bogus":1}"#, "d7_bogus"),
        ("nested", r#"{"fair_params":{"d7_bogus":1}}"#, "d7_bogus"),
    ] {
        let out = format!("d_{tag}.obj");
        let o = run_in(&d, &["decimate", "cube.obj", "-o", &out, "--target-faces", "8", "--work", p]);
        let e = err(&o);
        assert_eq!(o.status.code(), Some(2), "[{tag}] {e}");
        assert!(e.contains("--work") && e.contains("unknown field") && e.contains(key), "[{tag}] {e}");
        assert!(!d.join(&out).exists(), "[{tag}] nothing may be written");
    }
    let o = run_in(&d, &["decimate", "cube.obj", "-o", "d_ok.obj", "--target-faces", "8", "--work", r#"{"crease_deg":30,"fair_params":{}}"#]);
    assert!(o.status.success(), "{}", err(&o));
}

#[test]
fn t41_quad_rb_params_reject_unknown_keys() {
    let d = sub("rb");
    let o = run_in(&d, &["quad", "cube.obj", "-o", "q", "--budgets", "8", "--backend", "route-b", "--rb-params", r#"{"d7_bogus":1}"#]);
    let e = err(&o);
    assert_eq!(o.status.code(), Some(2), "{e}");
    assert!(e.contains("--rb-params") && e.contains("unknown field") && e.contains("d7_bogus"), "{e}");
}

#[test]
fn t41_bench_io_errors_name_the_path() {
    use std::os::unix::fs::PermissionsExt;
    let d = sub("bench");
    let ro = d.join("ro");
    std::fs::create_dir_all(&ro).unwrap();
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).unwrap();
    // a read-only directory is not read-only for root: skip the assertion only if the create succeeds anyway
    let spec = |out: &Path| {
        format!(
            r#"{{"version":1,"out_dir":{:?},"dist_samples":100,"arms":["tri_iso"],"props":[{{"id":"c","short":"c","class":"moulded","clean_high":{:?},"budgets":[8]}}]}}"#,
            out.to_str().unwrap(),
            d.join("cube.obj").to_str().unwrap()
        )
    };
    // 1: --out below a read-only parent: the directory cannot be created
    let missing = ro.join("newout");
    std::fs::write(d.join("b1.json"), spec(&missing)).unwrap();
    let o = run_in(&d, &["bench", "b1.json"]);
    let e = err(&o);
    assert_eq!(o.status.code(), Some(2), "{e}");
    assert!(e.contains(missing.to_str().unwrap()), "the error must name the path: {e}");
    // 2: the output directory exists but is read-only: the per-prop directory cannot be created
    std::fs::write(d.join("b2.json"), spec(&ro)).unwrap();
    let o = run_in(&d, &["bench", "b2.json"]);
    let e = err(&o);
    assert_eq!(o.status.code(), Some(2), "{e}");
    assert!(e.contains(ro.to_str().unwrap()), "the error must name the path: {e}");
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[test]
fn t41_run_attributes_recipe_named_run_json_in_out_is_not_refused() {
    let d = sub("runjson");
    let o = d.join("o");
    std::fs::create_dir_all(&o).unwrap();
    let recipe = r#"{"recipe":1,"id":"pass","steps":[{"do":"save","path":"out.obj"}]}"#;
    std::fs::write(o.join("run.json"), recipe).unwrap();
    let r = run_in(&d, &["run", "o/run.json", "cube.obj", "-o", "o", "--attributes"]);
    assert!(r.status.success(), "--attributes writes no run.json, so the recipe must survive: {}", err(&r));
    assert!(o.join("out.obj").exists());
    // ... and it does survive: the recipe file is left byte-identical
    assert_eq!(std::fs::read_to_string(o.join("run.json")).unwrap(), recipe);
}
