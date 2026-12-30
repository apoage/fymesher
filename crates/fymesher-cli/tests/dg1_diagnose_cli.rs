//! FYM-DG1: `fymesher diagnose` CLI contract: exit 0 with findings, exit 2 on an unreadable input, the input is never
//! written, `--json` = stdout, `--mark` writes a GLB with one material per defect class, deterministic report.

use std::path::{Path, PathBuf};
use std::process::Command;

fn dir() -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("dg1_cli");
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Unit cube with one fin on edge 0-1 (non-manifold) and one missing top triangle (a hole), as OBJ.
fn defect_obj(name: &str) -> PathBuf {
    let p = dir().join(name);
    let v = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.], [0.5, -1., -1.]];
    let f = [[0, 2, 1], [0, 3, 2], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [0, 1, 8]];
    let mut s = String::new();
    for q in v {
        s += &format!("v {} {} {}\n", q[0], q[1], q[2]);
    }
    for t in f {
        s += &format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1);
    }
    std::fs::write(&p, s).unwrap();
    p
}

fn fym(args: &[&std::ffi::OsStr]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_fymesher")).args(args).output().unwrap()
}

fn json_of(o: &std::process::Output) -> serde_json::Value {
    serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("stdout is not JSON ({e}): {}", String::from_utf8_lossy(&o.stdout)))
}

fn strip_timing(mut v: serde_json::Value) -> serde_json::Value {
    let o = v.as_object_mut().unwrap();
    for k in ["seconds", "seconds_total", "peak_rss_mb"] {
        o.remove(k);
    }
    o["loaded"].as_object_mut().unwrap().remove("seconds");
    v
}

fn os(s: &str) -> &std::ffi::OsStr {
    s.as_ref()
}

#[test]
fn findings_exit_0_and_input_untouched() {
    let inp = defect_obj("dg1_a.obj");
    let before = std::fs::read(&inp).unwrap();
    let mtime = std::fs::metadata(&inp).unwrap().modified().unwrap();
    let jp = dir().join("dg1_a.json");
    let o = fym(&[os("diagnose"), inp.as_os_str(), os("--json"), jp.as_os_str()]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let r = json_of(&o);
    assert_eq!(r["format"], "fymesher-diagnose/1");
    assert_eq!(r["nonmanifold"]["edges"], 1);
    assert_eq!(r["nonmanifold"]["faces_per_edge"]["3"], 1);
    assert_eq!(r["boundary"]["loops"], 1);
    assert_eq!(r["verdict"]["watertight"], false);
    assert!(!r["verdict"]["findings"].as_array().unwrap().is_empty());
    let file: serde_json::Value = serde_json::from_slice(&std::fs::read(&jp).unwrap()).unwrap();
    assert_eq!(file, r, "--json file != stdout");
    assert_eq!(std::fs::read(&inp).unwrap(), before, "input bytes changed");
    assert_eq!(std::fs::metadata(&inp).unwrap().modified().unwrap(), mtime, "input mtime changed");
}

#[test]
fn unreadable_input_exits_2() {
    let missing = dir().join("dg1_missing.obj");
    let o = fym(&[os("diagnose"), missing.as_os_str()]);
    assert_eq!(o.status.code(), Some(2));
    assert!(json_of(&o)["error"].as_str().unwrap().contains("not found"));
    let junk = dir().join("dg1_junk.glb");
    std::fs::write(&junk, b"this is not a glb").unwrap();
    let o = fym(&[os("diagnose"), junk.as_os_str()]);
    assert_eq!(o.status.code(), Some(2), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn outputs_refused_before_loading() {
    let inp = defect_obj("dg1_b.obj");
    let o = fym(&[os("diagnose"), inp.as_os_str(), os("--json"), inp.as_os_str()]);
    assert_eq!(o.status.code(), Some(2));
    let o = fym(&[os("diagnose"), inp.as_os_str(), os("--mark"), dir().join("m.obj").as_os_str()]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains(".glb"));
    let same = dir().join("dg1_same.glb");
    let o = fym(&[os("diagnose"), inp.as_os_str(), os("--json"), same.as_os_str(), os("--mark"), same.as_os_str()]);
    assert_eq!(o.status.code(), Some(2));
}

#[test]
fn mark_glb_has_one_material_per_class() {
    let inp = defect_obj("dg1_c.obj");
    let mp = dir().join("dg1_c_mark.glb");
    let _ = std::fs::remove_file(&mp);
    let o = fym(&[os("diagnose"), inp.as_os_str(), os("--mark"), mp.as_os_str()]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let r = json_of(&o);
    assert_eq!(r["mark"]["written"], true);
    let b = std::fs::read(&mp).unwrap();
    assert_eq!(&b[0..4], b"glTF");
    let jl = u32::from_le_bytes([b[12], b[13], b[14], b[15]]) as usize;
    let g: serde_json::Value = serde_json::from_slice(&b[20..20 + jl]).unwrap();
    let names: Vec<&str> = g["materials"].as_array().unwrap().iter().filter_map(|m| m["name"].as_str()).collect();
    assert!(names.contains(&"defect_nonmanifold"), "{names:?}");
    assert!(names.contains(&"defect_boundary") || r["mark"]["faces_per_class"]["boundary"].is_null(), "{names:?}");
    // the mark mesh is the neighbourhood, never more than the input
    assert!(r["mark"]["faces"].as_u64().unwrap() <= r["mesh"]["faces"].as_u64().unwrap());
}

#[test]
fn deterministic_report() {
    let inp = defect_obj("dg1_d.obj");
    let a = strip_timing(json_of(&fym(&[os("diagnose"), inp.as_os_str(), os("--self-intersections")])));
    let b = strip_timing(json_of(&fym(&[os("diagnose"), inp.as_os_str(), os("--self-intersections")])));
    assert_eq!(a, b);
}

#[test]
fn clean_cube_is_clean() {
    let p: &Path = &dir().join("dg1_cube.obj");
    let v = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n";
    let f = "f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";
    std::fs::write(p, format!("{v}{f}")).unwrap();
    let r = json_of(&fym(&[os("diagnose"), p.as_os_str()]));
    assert_eq!(r["verdict"]["clean"], true, "{}", r["verdict"]);
    assert_eq!(r["verdict"]["watertight"], true);
}
