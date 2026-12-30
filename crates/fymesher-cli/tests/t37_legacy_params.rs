//! FYM-T37 (review R6 F8): the legacy `quad --params` rejects unknown keys like the router path. Under `timeout`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CUBE: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";

fn sub(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("t37p_{name}_{}", std::process::id()));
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

/// F8: the legacy `quad --params` rejects unknown keys (top level and `flow.*`), names the key, exit 2, writes nothing;
/// a valid document still runs.
#[test]
fn t37_f8_legacy_quad_params_reject_unknown_keys() {
    let d = sub("f8");
    std::fs::write(d.join("cube.obj"), CUBE).unwrap();
    for (tag, params, key) in [
        ("top", r#"{"unknown_top":1}"#, "unknown_top"),
        ("flow", r#"{"integer_solver":"flow","flow":{"bogus":1}}"#, "flow.bogus"),
        ("typo", r#"{"integer_solver":"flow","flow":{"max_hole_edgs":24}}"#, "flow.max_hole_edgs"),
        ("nested", r#"{"refit":{"rondes":2}}"#, "refit.rondes"),
    ] {
        let out = format!("q_{tag}");
        let o = run_in(&d, &["quad", "cube.obj", "-o", &out, "--budgets", "20", "--params", params]);
        let err = stderr(&o);
        assert_eq!(o.status.code(), Some(2), "[{tag}] {err}");
        assert!(err.contains("--params") && err.contains("unknown field") && err.contains(key), "[{tag}] {err}");
        assert!(!d.join(&out).exists(), "[{tag}] nothing may be written");
    }
    // documented invocations keep working (keys of QuadParams, a flow knob, a walk guard)
    for (tag, params) in [
        ("ok1", r#"{"feature_angle":25,"relax_iters":2}"#),
        ("ok2", r#"{"integer_solver":"flow","flow":{"seed":3}}"#),
        ("ok3", r#"{"work_mode":"as_is","walk_guards":[{"min_quality":0.1}]}"#),
        ("ok4", r#"{"work_faces_min": 6000, "refit": {"samples": 5000, "rounds": 2}}"#),
    ] {
        let o = run_in(&d, &["quad", "cube.obj", "-o", &format!("q_{tag}"), "--budgets", "20", "--params", params]);
        assert!(o.status.success(), "[{tag}] {}", stderr(&o));
    }
}

/// FYM-T37v: renamed `flow.fix_valence` gives a clear error naming `flow.valence_cleanup` (legacy CLI);
/// `clean --params '{"k2":0}'` and `quad --params '{"weld_guard":0.0}'` do not panic.
#[test]
fn t37v_fix_valence_error_and_zero_param_cli_guards() {
    let d = sub("t37v");
    std::fs::write(d.join("cube.obj"), CUBE).unwrap();
    let o = run_in(&d, &["quad", "cube.obj", "-o", "q_old", "--budgets", "20", "--params", r#"{"integer_solver":"flow","flow":{"fix_valence":false}}"#]);
    let err = stderr(&o);
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(err.contains("flow.fix_valence") && err.contains("valence_cleanup"), "error must name old and new key: {err}");
    assert!(!d.join("q_old").exists(), "nothing may be written on error");

    let o = run_in(&d, &["clean", "cube.obj", "-o", "clean_k2_0.obj", "--params", r#"{"k2":0}"#]);
    assert!(o.status.success(), "clean k2=0 panicked/failed (rc {:?}): {}", o.status.code(), stderr(&o));

    let o = run_in(&d, &["quad", "cube.obj", "-o", "q_wg0", "--budgets", "20", "--params", r#"{"weld_guard":0.0}"#]);
    assert!(o.status.success(), "quad weld_guard=0.0 failed (rc {:?}): {}", o.status.code(), stderr(&o));
}

