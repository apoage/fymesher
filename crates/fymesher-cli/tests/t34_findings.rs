//! FYM-T34: fixes of the confirmed GLM-R1 findings (f-4 bench input overwrite, f-1/f-2/f-3 output-side FIFO hangs,
//! e-F1 legacy quad work_mode). Plain `std::process::Command`; every run is under `timeout` so a hang is a red test.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CUBE: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";

fn sub(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("t34_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

/// `timeout 20 fymesher <args>` in `cwd`: exit 124 = hang.
fn run_in(cwd: &Path, args: &[&str]) -> Output {
    Command::new("timeout")
        .args(["20", env!("CARGO_BIN_EXE_fymesher")])
        .args(args)
        .current_dir(cwd)
        .output()
        .expect("timeout must be installed")
}

fn mkfifo(p: &Path) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    assert!(Command::new("mkfifo").arg(p).status().unwrap().success());
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

#[cfg(unix)]
#[test]
fn t34_f4_bench_refuses_output_that_is_an_input() {
    let d = sub("f4");
    std::fs::write(d.join("cube.obj"), CUBE).unwrap();
    assert!(run_in(&d, &["decimate", "cube.obj", "-o", "input.glb", "--target-faces", "12"]).status.success());
    std::fs::create_dir_all(d.join("out/p1/tri_qem")).unwrap();
    std::fs::copy(d.join("input.glb"), d.join("out/p1/tri_qem/lod0_v01.glb")).unwrap();
    // hard link and symlink aliases of an arm output
    std::fs::create_dir_all(d.join("out/p2/tri_qem")).unwrap();
    std::fs::hard_link(d.join("input.glb"), d.join("out/p2/tri_qem/lod0_v01.glb")).unwrap();
    std::os::unix::fs::symlink(d.join("out/p1/tri_qem/lod0_v01.glb"), d.join("alias.glb")).unwrap();
    for (tag, high, short) in [
        ("direct", "out/p1/tri_qem/lod0_v01.glb", "p1"),
        ("symlink", "alias.glb", "p1"),
        ("hard link", "input.glb", "p2"),
        ("dotted", "./out/../out/p1/tri_qem/lod0_v01.glb", "p1"),
    ] {
        let before = std::fs::read(d.join(high)).unwrap();
        let spec = format!(
            r#"{{"version":1,"out_dir":"out","dist_samples":10,"arms":["tri_qem"],"props":[{{"id":"{short}","short":"{short}","class":"mixed","clean_high":"{high}","budgets":[1]}}]}}"#
        );
        std::fs::write(d.join("bspec.json"), spec).unwrap();
        let o = run_in(&d, &["bench", "bspec.json"]);
        let err = stderr(&o);
        assert_eq!(o.status.code(), Some(2), "[{tag}] want exit 2, stderr={err}");
        assert!(err.contains("is also an output of this run"), "[{tag}] {err}");
        assert_eq!(std::fs::read(d.join(high)).unwrap(), before, "[{tag}] input bytes changed");
        assert!(!d.join("out/bench_geo_report.json").exists(), "[{tag}] nothing may be written");
        assert!(!d.join("out/p1/tri_qem/lod0_remesh.json").exists(), "[{tag}] nothing may be written");
        assert!(!d.join("out/p1/tri_qem/_done.json").exists(), "[{tag}] nothing may be written");
    }
}

#[cfg(unix)]
#[test]
fn t34_f1_f2_f3_output_side_fifo_refused_not_hung() {
    let d = sub("fifo");
    std::fs::write(d.join("cube.obj"), CUBE).unwrap();
    std::fs::write(d.join("rec.json"), r#"{"recipe": 1, "id": "probe", "steps": [{"do": "save", "path": "out.obj"}]}"#).unwrap();
    std::fs::write(
        d.join("bspec.json"),
        r#"{"version":1,"out_dir":"bout","dist_samples":10,"arms":["tri_qem"],"props":[{"id":"p1","short":"p1","class":"mixed","clean_high":"cube.obj","budgets":[4]}]}"#,
    )
    .unwrap();
    mkfifo(&d.join("rf1"));
    mkfifo(&d.join("rf2"));
    mkfifo(&d.join("rf3"));
    mkfifo(&d.join("rf4.obj"));
    mkfifo(&d.join("rf5.json"));
    mkfifo(&d.join("bout/p1/tri_qem/_done.json"));
    mkfifo(&d.join("r1/out.obj"));
    mkfifo(&d.join("r2/run.json"));
    mkfifo(&d.join("bout2/p1/tri_qem/lod0_v01.glb"));
    let cases: Vec<(&str, Vec<&str>)> = vec![
        ("f-2 clean --report", vec!["clean", "cube.obj", "-o", "c1.obj", "--report", "rf1"]),
        ("f-2 features --dump", vec!["features", "cube.obj", "--dump", "rf2"]),
        ("f-2 visibility --scores", vec!["visibility", "cube.obj", "--scores", "rf3"]),
        ("f-2 decimate -o", vec!["decimate", "cube.obj", "-o", "rf4.obj", "--target-faces", "10"]),
        ("f-2 clean -o", vec!["clean", "cube.obj", "-o", "rf4.obj"]),
        ("f-3 run save path", vec!["run", "rec.json", "cube.obj", "-o", "r1"]),
        ("f-3 run.json", vec!["run", "rec.json", "cube.obj", "-o", "r2"]),
        ("f-1 bench marker", vec!["bench", "bspec.json"]),
        ("f-1 bench arm output", vec!["bench", "bspec.json", "--out", "bout2"]),
    ];
    for (tag, args) in &cases {
        let o = run_in(&d, args);
        let err = stderr(&o);
        assert_eq!(o.status.code(), Some(2), "[{tag}] want exit 2 (124 = hang), stderr={err}");
        assert!(err.contains("is not a regular file"), "[{tag}] {err}");
        assert!(!err.contains("panicked"), "[{tag}] {err}");
    }
}

#[test]
fn t34_ef1_legacy_quad_rejects_unknown_work_mode() {
    let d = sub("ef1");
    std::fs::write(d.join("cube.obj"), CUBE).unwrap();
    let o = run_in(&d, &["quad", "cube.obj", "-o", "q", "--budgets", "20", "--params", r#"{"work_mode":"bogus"}"#]);
    let err = stderr(&o);
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(err.contains("work_mode") && err.contains("bogus"), "{err}");
    assert!(err.contains("s1b") && err.contains("qem") && err.contains("as_is"), "choices must be named: {err}");
    let o = run_in(&d, &["quad", "cube.obj", "-o", "q2", "--budgets", "20", "--params", r#"{"work_mode":"as_is"}"#]);
    assert!(o.status.success(), "as_is must still run: {}", stderr(&o));
}

#[cfg(unix)]
#[test]
fn t34v_dev_null_and_legitimate_outputs_accepted() {
    let d = sub("devnull");
    std::fs::write(d.join("cube.obj"), CUBE).unwrap();

    // Overwrite existing regular file. (A symlink to an existing regular file used to be overwritten through the link
    // too; FYM-T38 / audit D6 P3-3 changed that on purpose: it is refused, target untouched.)
    std::fs::write(d.join("existing.obj"), b"old").unwrap();
    let o = run_in(&d, &["clean", "cube.obj", "-o", "existing.obj"]);
    assert!(o.status.success(), "overwrite regular file failed: {}", stderr(&o));

    std::fs::write(d.join("target.obj"), b"old").unwrap();
    std::os::unix::fs::symlink(d.join("target.obj"), d.join("link.obj")).unwrap();
    let o = run_in(&d, &["clean", "cube.obj", "-o", "link.obj"]);
    assert_eq!(o.status.code(), Some(2), "symlink->regular must be refused: {}", stderr(&o));
    assert!(stderr(&o).contains("refusing to follow symlink"), "{}", stderr(&o));
    assert_eq!(std::fs::read(d.join("target.obj")).unwrap(), b"old", "the link target was overwritten");

    // /dev/null for report/dump/scores flags (accepted on main, never blocks)
    for (tag, args) in [
        ("clean --report /dev/null", vec!["clean", "cube.obj", "-o", "c_null.obj", "--report", "/dev/null"]),
        ("features --dump /dev/null", vec!["features", "cube.obj", "--dump", "/dev/null"]),
        ("visibility --scores /dev/null", vec!["visibility", "cube.obj", "--scores", "/dev/null"]),
    ] {
        let o = run_in(&d, &args);
        assert!(o.status.success(), "[{tag}] expected exit 0, got {:?}, stderr={}", o.status.code(), stderr(&o));
    }

    // -o /dev/null stays refused (unsupported extension) and input /dev/null stays refused (not a regular file)
    let o = run_in(&d, &["clean", "cube.obj", "-o", "/dev/null"]);
    assert_eq!(o.status.code(), Some(2), "-o /dev/null must refuse unsupported ext");
    let o = run_in(&d, &["info", "/dev/null"]);
    assert_eq!(o.status.code(), Some(2), "info /dev/null must refuse non-regular input");
    assert!(stderr(&o).contains("is not a regular file"), "{}", stderr(&o));
}
