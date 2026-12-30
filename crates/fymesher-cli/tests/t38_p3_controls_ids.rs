//! FYM-T38 / audit D6 P3-1: `run ... decimate.controls` uses the same vertex ids as `decimate --controls` (the input
//! FILE order) when the step's mesh is the unmodified exact load of the input; after a step that changed the mesh the
//! file ids are gone and the controls are refused unless the controls carry `"ids": "step"`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::primitives::icosphere;

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("t38_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fymesher")).args(args).output().unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// An icosphere whose `v` lines are in REVERSE order of first use (the loader numbers vertices by first use, so loader
/// ids and file ids differ for almost every vertex). Returns the OBJ path and the positions in FILE order.
fn reordered_sphere(d: &Path) -> (PathBuf, Vec<[f64; 3]>) {
    let m = icosphere(1.0, 2);
    let n = m.positions.len();
    let mut body = String::new();
    for i in (0..n).rev() {
        let p = m.positions[i];
        body += &format!("v {} {} {}\n", p[0], p[1], p[2]);
    }
    for t in &m.triangles {
        body += &format!("f {} {} {}\n", n - t[0] as usize, n - t[1] as usize, n - t[2] as usize);
    }
    let path = d.join("rev.obj");
    std::fs::write(&path, body).unwrap();
    (path, (0..n).rev().map(|i| m.positions[i]).collect())
}

fn read_positions(p: &Path) -> Vec<[f64; 3]> {
    std::fs::read_to_string(p)
        .unwrap()
        .lines()
        .filter_map(|l| l.strip_prefix("v "))
        .map(|l| {
            let c: Vec<f64> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
            [c[0], c[1], c[2]]
        })
        .collect()
}

fn has(out: &[[f64; 3]], p: [f64; 3]) -> bool {
    out.iter().any(|q| (0..3).all(|k| (q[k] - p[k]).abs() < 1e-5))
}

const LOCKED: std::ops::Range<u32> = 0..24;

fn controls_json(extra: &str) -> String {
    format!(r#"{{"version":1{extra},"locked_vertices":{:?}}}"#, LOCKED.collect::<Vec<u32>>())
}

#[test]
fn run_controls_use_file_ids_like_the_legacy_path_on_a_reordered_obj() {
    let d = test_dir("ids_file");
    let (obj, file_pos) = reordered_sphere(&d);
    let cj = controls_json("");
    std::fs::write(d.join("c.json"), &cj).unwrap();

    let lo = d.join("legacy.obj");
    let o = run(&["decimate", s(&obj), "-o", s(&lo), "--target-faces", "100", "--controls", s(&d.join("c.json"))]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let legacy = read_positions(&lo);

    let rd = d.join("run_out");
    let set = format!("decimate.controls={cj}");
    let o = run(&["run", "builtin:decimate", s(&obj), "-o", s(&rd), "--set", "decimate.target_faces=100", "--set", &set, "--save", "surface=sv.obj"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let viarun = read_positions(&rd.join("sv.obj"));

    for i in LOCKED {
        let p = file_pos[i as usize];
        assert!(has(&legacy, p), "legacy lost file vertex {i}");
        assert!(has(&viarun, p), "run lost file vertex {i}: its controls indexed the loader order, not the file order");
    }
    assert_eq!(legacy.len(), viarun.len(), "same locks, same budget: same vertex count");
}

fn recipe_with_clean(controls: &str) -> String {
    // a step that rebuilds the surface in front of the decimator: clean.t210
    format!(
        r#"{{"recipe":1,"id":"t38","load":{{"weld":{{"mode":"exact"}}}},"steps":[
        {{"do":"run","id":"clean","module":"clean.t210"}},
        {{"do":"run","id":"decimate","module":"decimate.qem","params":{{"target_faces":100,"controls":{controls}}}}},
        {{"do":"save","id":"o","path":"o.obj","what":"surface"}}]}}"#
    )
}

/// A sphere plus a detached sliver that `clean` removes, so the mesh handed to the next step differs from the load.
fn sphere_with_crumb(d: &Path) -> PathBuf {
    let (obj, _) = reordered_sphere(d);
    let mut t = std::fs::read_to_string(&obj).unwrap();
    // 3 new vertices appended at the END of the v list would break the f indices: put them first by rebuilding
    let nv = t.lines().filter(|l| l.starts_with("v ")).count();
    t += &format!("v 5 5 5\nv 5.001 5 5\nv 5 5.001 5\nf {} {} {}\n", nv + 1, nv + 2, nv + 3);
    let p = d.join("crumb.obj");
    std::fs::write(&p, t).unwrap();
    p
}

#[test]
fn file_ids_after_a_step_that_changed_the_mesh_are_refused_unless_ids_step() {
    let d = test_dir("ids_step");
    let obj = sphere_with_crumb(&d);
    let r = d.join("r.json");

    std::fs::write(&r, recipe_with_clean(&controls_json(""))).unwrap();
    let o = run(&["run", s(&r), s(&obj), "-o", s(&d.join("out_a"))]);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(err.contains("\"ids\": \"step\""), "the refusal names the marker: {err}");
    assert!(err.contains("decimate.qem: params: controls"), "{err}");
    assert!(!d.join("out_a").join("o.obj").exists());

    std::fs::write(&r, recipe_with_clean(&controls_json(r#","ids":"step""#))).unwrap();
    let o = run(&["run", s(&r), s(&obj), "-o", s(&d.join("out_b"))]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(d.join("out_b").join("o.obj").exists());

    // `"ids": "file"` is the same as no key: refused after a changing step too
    std::fs::write(&r, recipe_with_clean(&controls_json(r#","ids":"file""#))).unwrap();
    let o = run(&["run", s(&r), s(&obj), "-o", s(&d.join("out_c"))]);
    assert_eq!(o.status.code(), Some(2));
}

#[test]
fn ids_key_is_checked_and_step_is_not_a_legacy_value() {
    let d = test_dir("ids_key");
    let (obj, _) = reordered_sphere(&d);
    std::fs::write(d.join("bad.json"), controls_json(r#","ids":"loader""#)).unwrap();
    let o = run(&["decimate", s(&obj), "-o", s(&d.join("o.obj")), "--target-faces", "100", "--controls", s(&d.join("bad.json"))]);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(2));
    assert!(err.contains("ids") && err.contains("\"file\" or \"step\""), "{err}");
    // the CLI numbering is the file order by definition: "step" has no meaning there
    std::fs::write(d.join("step.json"), controls_json(r#","ids":"step""#)).unwrap();
    let o = run(&["decimate", s(&obj), "-o", s(&d.join("o2.obj")), "--target-faces", "100", "--controls", s(&d.join("step.json"))]);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(2));
    assert!(err.contains("\"ids\": \"step\"") && err.contains("recipe"), "{err}");
}
