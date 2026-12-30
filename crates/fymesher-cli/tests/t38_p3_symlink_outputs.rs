//! FYM-T38 / audit D6 P3-3: every legacy writer refuses an output path that is an existing (or dangling) symlink,
//! as `run` and the attribute writers already do. The subcommand list comes from the help snapshot directory
//! (`tests/snapshots/fymesher__<sub>.txt`), never a hard-coded subset: a subcommand that is neither in the case
//! table nor in the reviewed non-writing list fails the test, so a new writer cannot be forgotten.

#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CUBE_OBJ: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";

/// Subcommands that write nothing the user names (reviewed by hand against their snapshot).
const NON_WRITING: &[&str] = &["info", "dist", "score", "guide-check", "validate-guides", "mirror-asym", "modules", "recipes", "bench-score"];
/// Subcommands whose writers already refuse symlinks and are covered by their own tests (run: router_cli.rs).
const COVERED_ELSEWHERE: &[&str] = &["run"];

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("t38_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

fn run(args: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fymesher")).args(args).output().unwrap()
}

fn v(a: &[&str]) -> Vec<String> {
    a.iter().map(|s| s.to_string()).collect()
}

/// (subcommand, label, builder(input, link, work dir) -> args). `link` is the symlink the user names as the output.
type Case = (&'static str, &'static str, fn(&str, &str, &str) -> Vec<String>);

fn cases() -> Vec<Case> {
    vec![
        ("decimate", "-o", |i, l, _| v(&["decimate", i, "-o", l, "--target-faces", "6"])),
        ("remesh", "-o", |i, l, _| v(&["remesh", i, "-o", l, "--target-faces", "12"])),
        ("clean", "-o", |i, l, _| v(&["clean", i, "-o", l])),
        ("clean", "--report", |i, l, w| v(&["clean", i, "-o", &format!("{w}/c.obj"), "--report", l])),
        ("visibility", "-o", |i, l, _| v(&["visibility", i, "-o", l])),
        ("visibility", "--scores", |i, l, _| v(&["visibility", i, "--scores", l])),
        ("visibility", "--glb", |i, l, _| v(&["visibility", i, "--glb", l])),
        ("voxel", "-o", |i, l, _| v(&["voxel", i, "-o", l, "--faces", "12"])),
        ("uv", "-o", |i, l, _| v(&["uv", i, "-o", l])),
        ("voxel", "--budgets dir/lod0.glb", |i, l, w| {
            let d = format!("{w}/vox");
            std::fs::create_dir_all(&d).unwrap();
            std::os::unix::fs::symlink(std::fs::read_link(l).unwrap(), format!("{d}/lod0.glb")).unwrap();
            v(&["voxel", i, "-o", &d, "--budgets", "12"])
        }),
        ("features", "--dump", |i, l, _| v(&["features", i, "--dump", l])),
        ("diagnose", "--json", |i, l, _| v(&["diagnose", i, "--json", l])),
        ("diagnose", "--mark", |i, l, _| v(&["diagnose", i, "--mark", l])),
        // directory writers: the symlink sits inside the output directory under a name the run writes
        ("field", "-o dir/features.json", |i, l, w| {
            let d = format!("{w}/fld");
            std::fs::create_dir_all(&d).unwrap();
            std::os::unix::fs::symlink(std::fs::read_link(l).unwrap(), format!("{d}/features.json")).unwrap();
            v(&["field", i, "-o", &d])
        }),
        ("quad", "-o dir/quad_report.json", |i, l, w| {
            let d = format!("{w}/qd");
            std::fs::create_dir_all(&d).unwrap();
            std::os::unix::fs::symlink(std::fs::read_link(l).unwrap(), format!("{d}/quad_report.json")).unwrap();
            v(&["quad", i, "-o", &d, "--budgets", "8"])
        }),
        ("quad", "-o dir/lod0_quads_v01.obj", |i, l, w| {
            let d = format!("{w}/qpoly");
            std::fs::create_dir_all(&d).unwrap();
            std::os::unix::fs::symlink(std::fs::read_link(l).unwrap(), format!("{d}/lod0_quads_v01.obj")).unwrap();
            v(&["quad", i, "-o", &d, "--budgets", "8"])
        }),
        ("bench", "json (lod0_decimate.json)", |i, l, w| {
            let out = format!("{w}/bjson");
            let adir = format!("{out}/p1/tri_qem");
            std::fs::create_dir_all(&adir).unwrap();
            std::os::unix::fs::symlink(std::fs::read_link(l).unwrap(), format!("{adir}/lod0_decimate.json")).unwrap();
            let spec = format!("{w}/bspec_json.json");
            let doc = format!(
                r#"{{"version":1,"out_dir":{out:?},"dist_samples":10,"arms":["tri_qem"],"props":[{{"id":"p1","short":"p1","class":"mixed","clean_high":{i:?},"budgets":[6]}}]}}"#
            );
            std::fs::write(&spec, doc).unwrap();
            v(&["bench", &spec])
        }),
        ("bench", "glb (lod0_v01.glb)", |i, l, w| {
            let out = format!("{w}/bglb");
            let adir = format!("{out}/p1/tri_qem");
            std::fs::create_dir_all(&adir).unwrap();
            std::os::unix::fs::symlink(std::fs::read_link(l).unwrap(), format!("{adir}/lod0_v01.glb")).unwrap();
            let spec = format!("{w}/bspec_glb.json");
            let doc = format!(
                r#"{{"version":1,"out_dir":{out:?},"dist_samples":10,"arms":["tri_qem"],"props":[{{"id":"p1","short":"p1","class":"mixed","clean_high":{i:?},"budgets":[6]}}]}}"#
            );
            std::fs::write(&spec, doc).unwrap();
            v(&["bench", &spec])
        }),
        ("bake", "-o", |i, l, w| {
            let lo = bake_low_copy(i, w);
            v(&["bake", "--high", i, "--low", &lo, "--auto-unwrap", "--maps", "normal", "--size", "16", "--supersample", "1", "-o", l])
        }),
        ("bake", "-o dir/bake_report.json", |i, l, w| {
            let d = format!("{w}/bk");
            std::fs::create_dir_all(&d).unwrap();
            std::os::unix::fs::symlink(std::fs::read_link(l).unwrap(), format!("{d}/bake_report.json")).unwrap();
            let lo = bake_low_copy(i, w);
            v(&["bake", "--high", i, "--low", &lo, "--auto-unwrap", "--maps", "normal", "--size", "16", "--supersample", "1", "-o", &d])
        }),
    ]
}

/// FYM-BK6: bake refuses --high and --low naming one file, so --low is a copy of the input.
fn bake_low_copy(i: &str, w: &str) -> String {
    let ext = std::path::Path::new(i).extension().and_then(|e| e.to_str()).unwrap_or("obj");
    let lo = format!("{w}/bake_low.{ext}");
    std::fs::copy(i, &lo).unwrap();
    lo
}

#[test]
fn every_legacy_writer_refuses_a_symlink_output_and_leaves_the_target_alone() {
    let snaps = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("snapshots");
    let mut subs: Vec<String> = std::fs::read_dir(&snaps)
        .unwrap()
        .filter_map(|e| {
            let n = e.unwrap().file_name().into_string().unwrap();
            n.strip_prefix("fymesher__").and_then(|s| s.strip_suffix(".txt")).map(str::to_string)
        })
        .collect();
    subs.sort();
    assert!(subs.len() >= 19, "snapshot list too short: {subs:?}");
    let table = cases();
    for s in &subs {
        let known = NON_WRITING.contains(&s.as_str()) || COVERED_ELSEWHERE.contains(&s.as_str()) || table.iter().any(|c| c.0 == s);
        assert!(known, "subcommand `{s}` is in no list of t38_p3_symlink_outputs.rs: add a case (writes) or list it as non-writing");
    }
    for n in NON_WRITING.iter().chain(COVERED_ELSEWHERE) {
        assert!(subs.iter().any(|s| s == n), "stale list entry `{n}`");
    }

    let base = test_dir("symlink");
    let input = base.join("cube.obj");
    std::fs::write(&input, CUBE_OBJ).unwrap();
    let mut failures = Vec::new();
    for (k, (sub, label, build)) in table.iter().enumerate() {
        let w = base.join(format!("case{k}"));
        std::fs::create_dir_all(&w).unwrap();
        let precious = w.join("precious.txt");
        std::fs::write(&precious, "PRECIOUS").unwrap();
        let link = w.join(match *label {
            "--scores" | "--report" | "--dump" | "--json" => "link.json",
            "--glb" | "--mark" => "link.glb",
            _ => "link.obj",
        });
        std::os::unix::fs::symlink(&precious, &link).unwrap();
        let o = run(&build(input.to_str().unwrap(), link.to_str().unwrap(), w.to_str().unwrap()));
        let err = String::from_utf8_lossy(&o.stderr).to_string();
        let ok = o.status.code() == Some(2)
            && err.contains("refusing to follow symlink")
            && !err.contains("panicked")
            && std::fs::read_to_string(&precious).unwrap() == "PRECIOUS"
            && std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink();
        if !ok {
            failures.push(format!("{sub} {label}: exit {:?}, stderr {err:?}", o.status.code()));
        }
    }
    assert!(failures.is_empty(), "symlink outputs not refused:\n{}", failures.join("\n"));
}

#[test]
fn a_dangling_symlink_output_is_refused_and_never_creates_its_target() {
    // FYM-T38v lead decision (a): an output path must not be a symlink at all, dangling or existing.
    let w = test_dir("dangling");
    let input = w.join("cube.obj");
    std::fs::write(&input, CUBE_OBJ).unwrap();

    let target = w.join("created_by_follow.obj");
    let link = w.join("dangling.obj");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let o = run(&v(&["decimate", input.to_str().unwrap(), "-o", link.to_str().unwrap(), "--target-faces", "6"]));
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(err.contains("refusing to follow symlink"), "{err}");
    assert!(!target.exists(), "dangling symlink target must not be created");

    let rep_target = w.join("created_report.json");
    let rep_link = w.join("dangling_report.json");
    let clean_out = w.join("clean_out.obj");
    std::os::unix::fs::symlink(&rep_target, &rep_link).unwrap();
    let o = run(&v(&["clean", input.to_str().unwrap(), "-o", clean_out.to_str().unwrap(), "--report", rep_link.to_str().unwrap()]));
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(err.contains("refusing to follow symlink"), "{err}");
    assert!(!rep_target.exists(), "dangling --report target must not be created");
    assert!(!clean_out.exists(), "clean must write nothing when --report is a symlink");

    let qd = w.join("qd_dangling");
    std::fs::create_dir_all(&qd).unwrap();
    let q_target = w.join("created_poly.obj");
    std::os::unix::fs::symlink(&q_target, qd.join("lod0_quads_v01.obj")).unwrap();
    let o = run(&v(&["quad", input.to_str().unwrap(), "-o", qd.to_str().unwrap(), "--budgets", "8"]));
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(err.contains("refusing to follow symlink"), "{err}");
    assert!(!q_target.exists(), "dangling quad poly target must not be created");
}

#[test]
fn run_out_symlink_to_directory_is_accepted_while_planted_symlinks_inside_are_refused() {
    // FYM-T38v lead decision (b): `run --out <symlink to a directory>` stays accepted; symlinks planted inside are refused.
    let w = test_dir("run_symdir");
    let input = w.join("cube.obj");
    let mat_obj = w.join("mat.obj");
    std::fs::write(&input, CUBE_OBJ).unwrap();
    std::fs::write(&mat_obj, format!("mtllib mat.mtl\nusemtl Plane Material\n{CUBE_OBJ}")).unwrap();
    std::fs::write(w.join("mat.mtl"), "newmtl Plane Material\nKd 0.5 0.5 0.5\n").unwrap();

    let real_a = w.join("real_a");
    std::fs::create_dir_all(&real_a).unwrap();
    let sym_a = w.join("sym_a");
    std::os::unix::fs::symlink(&real_a, &sym_a).unwrap();
    let o = run(&v(&["run", "builtin:clean", input.to_str().unwrap(), "-o", sym_a.to_str().unwrap(), "--save", "surface=s.obj"]));
    assert!(o.status.success(), "normal run --out <symlink-to-dir>: {}", String::from_utf8_lossy(&o.stderr));
    assert!(real_a.join("s.obj").exists() && real_a.join("run.json").exists());

    let real_b = w.join("real_b");
    std::fs::create_dir_all(&real_b).unwrap();
    let sym_b = w.join("sym_b");
    std::os::unix::fs::symlink(&real_b, &sym_b).unwrap();
    let o = run(&v(&[
        "run", "builtin:clean", mat_obj.to_str().unwrap(), "-o", sym_b.to_str().unwrap(),
        "--attributes", "--save", "surface=s.obj",
    ]));
    assert!(o.status.success(), "attributes run --out <symlink-to-dir>: {}", String::from_utf8_lossy(&o.stderr));
    assert!(real_b.join("s.obj").exists() && real_b.join("s.mtl").exists());

    // A symlink planted INSIDE the symlinked --out dir is still refused
    let precious = w.join("precious.txt");
    std::fs::write(&precious, "PRECIOUS").unwrap();
    std::os::unix::fs::symlink(&precious, real_a.join("planted.obj")).unwrap();
    let o = run(&v(&["run", "builtin:clean", input.to_str().unwrap(), "-o", sym_a.to_str().unwrap(), "--save", "surface=planted.obj"]));
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(err.contains("refusing to follow symlink"), "{err}");
    assert_eq!(std::fs::read_to_string(&precious).unwrap(), "PRECIOUS");
}

#[test]
fn a_regular_file_output_is_still_overwritten() {
    let w = test_dir("regular");
    let input = w.join("cube.obj");
    std::fs::write(&input, CUBE_OBJ).unwrap();
    let out = w.join("out.obj");
    std::fs::write(&out, "old").unwrap();
    let o = run(&v(&["decimate", input.to_str().unwrap(), "-o", out.to_str().unwrap(), "--target-faces", "6", "--allow-volume-loss"]));
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(std::fs::read_to_string(&out).unwrap().contains("v "));
}
