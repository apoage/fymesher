//! FYM-FIX342: `guide-check` refuses a mesh it cannot check (empty, no faces, NaN / inf coordinates, ...); it never
//! reports `exact_loops_all_exist: true` on one. Exit 2, one line that names what is wrong.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TET_F: &str = "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fix342_guide_check").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn tet(first: &str) -> String {
    format!("v {first}\nv 1 0 0\nv 0 1 0\nv 0 0 1\n{TET_F}")
}

fn run(d: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fymesher")).args(args).current_dir(d).output().unwrap()
}

/// The bad mesh against a guide file without loops and against one that names loops, through both entry points.
fn refused(name: &str, mesh: &str, says: &str) {
    let d = dir(name);
    std::fs::write(d.join("bad.obj"), mesh).unwrap();
    std::fs::write(d.join("good.obj"), tet("0 0 0")).unwrap();
    std::fs::write(d.join("none.json"), r#"{"version": 1}"#).unwrap();
    let barrel = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/guides/barrel_v01.json");
    std::fs::copy(barrel, d.join("loops.json")).unwrap();
    for g in ["none.json", "loops.json"] {
        let direct = ["guide-check", "bad.obj", "--guides", g, "--surface", "good.obj", "--s0", "0.2"].map(String::from).to_vec();
        let recipe = ["run", "builtin:guide-check", "good.obj", "--candidate", "bad.obj", "--out", "o", "--set", &format!("check.guides={}", std::fs::read_to_string(d.join(g)).unwrap())]
            .map(String::from).to_vec();
        for args in [direct, recipe] {
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            let o = run(&d, &args);
            let (out, err) = (String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
            assert_eq!(o.status.code(), Some(2), "{name} {g} {}: stdout: {out} stderr: {err}", args[0]);
            let lines: Vec<&str> = err.lines().filter(|l| l.starts_with("fymesher:")).collect();
            assert_eq!(lines.len(), 1, "{name} {g}: {err}");
            assert!(lines[0].contains("bad.obj") && lines[0].contains(says), "{name} {g}: wants '{says}': {err}");
            assert!(!out.contains("exact_loops_all_exist"), "{name} {g}: {out}");
        }
    }
}

#[test]
fn empty_obj_is_refused() {
    refused("empty", "", "no vertices and no faces");
    refused("comment", "# nothing here\n", "no vertices and no faces");
}

#[test]
fn obj_without_faces_is_refused() {
    refused("one_vertex", "v 0 0 0\n", "no faces (1 vertices");
    refused("three_vertices", "v 0 0 0\nv 1 0 0\nv 0 1 0\n", "no faces (3 vertices");
}

#[test]
fn obj_with_non_finite_coordinates_is_refused() {
    refused("nan", &tet("nan 0 0"), "NaN/inf coordinates");
    refused("inf", &tet("inf 0 0"), "NaN/inf coordinates");
    refused("neg_inf", &tet("0 -inf 0"), "NaN/inf coordinates");
    // not referenced by any face: refused like every other loader does
    refused("nan_unused", &format!("{}v nan nan nan\n", tet("0 0 0")), "NaN/inf coordinates");
}

#[test]
fn obj_beyond_f32_or_without_area_is_refused() {
    refused("huge", &tet("1e39 0 0"), "f32 range");
    refused("flat", "v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n", "zero area");
}

#[test]
fn sound_obj_with_a_guide_file_without_loops_still_passes() {
    let d = dir("sound");
    std::fs::write(d.join("good.obj"), tet("0 0 0")).unwrap();
    // a quad face and a triangle: polygons are kept
    std::fs::write(d.join("poly.obj"), "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nf 1 2 3 4\nf 1 2 5\n").unwrap();
    std::fs::write(d.join("none.json"), r#"{"version": 1}"#).unwrap();
    for m in ["good.obj", "poly.obj"] {
        let o = run(&d, &["guide-check", m, "--guides", "none.json", "--surface", "good.obj", "--s0", "0.2"]);
        assert_eq!(o.status.code(), Some(0), "{m}: {}", String::from_utf8_lossy(&o.stderr));
    }
}
