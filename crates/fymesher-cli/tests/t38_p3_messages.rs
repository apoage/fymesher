//! FYM-T38 / audit D6: P3-2 (`run --attributes` names the real cause), P3-5 (one wording for the flow bounds on the
//! legacy and the run path), P3-4 end to end (OBJ material renames in the stdout notes).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CUBE_OBJ: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n";

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("t38msg_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str]) -> Output {
    Command::new("timeout").args(["120", env!("CARGO_BIN_EXE_fymesher")]).args(args).output().unwrap()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

#[test]
fn attributes_refusal_names_the_recipes_weld_and_the_unsupported_step() {
    let d = test_dir("attr");
    let obj = d.join("c.obj");
    std::fs::write(&obj, CUBE_OBJ).unwrap();
    // FYM-IO1: `builtin:decimate` (load.weld exact + decimate.qem) now runs with --attributes (the attribute-preserving
    // exact weld); it moved to io1_formats_cli.rs. AGY-FIX287: `builtin:decimate-vis` now runs with --attributes too
    // (attributes_cli_step3.rs). AGY-FIX289: `builtin:remesh` carries attributes too (checked below). The others still
    // refuse, naming the weld and the step.
    for recipe in ["builtin:info", "builtin:remesh-quad"] {
        let o = run(&["run", recipe, obj.to_str().unwrap(), "-o", d.join("o").to_str().unwrap(), "--attributes"]);
        let e = err(&o);
        assert_eq!(o.status.code(), Some(2), "{recipe}: {e}");
        assert!(e.contains("not yet supported"), "{recipe}: {e}");
        assert!(e.contains("load.weld exact"), "{recipe} names its weld: {e}");
        assert!(!e.contains("takes no --candidate"), "{recipe} must not blame --candidate: {e}");
        if recipe != "builtin:info" {
            assert!(e.contains("carries no attributes yet"), "{recipe} names the step: {e}");
        }
        assert_eq!(e.lines().filter(|l| l.starts_with("fymesher:")).count(), 1, "{e}");
    }
    // AGY-FIX289: `builtin:remesh` runs, and UVs and the material reach the written mesh
    let uv_obj = d.join("uv.obj");
    let mut src = String::from("mtllib uv.mtl\nusemtl skin\nvt 0 0\nvt 1 0\nvt 1 1\n");
    for l in CUBE_OBJ.lines() {
        match l.strip_prefix("f ") {
            Some(f) => {
                let c: Vec<&str> = f.split(' ').collect();
                src += &format!("f {}/1 {}/2 {}/3\n", c[0], c[1], c[2]);
            }
            None => src += &format!("{l}\n"),
        }
    }
    std::fs::write(&uv_obj, src).unwrap();
    std::fs::write(d.join("uv.mtl"), "newmtl skin\nKd 0.5 0.5 0.5\n").unwrap();
    let out = d.join("remeshed");
    let o = run(&["run", "builtin:remesh", uv_obj.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(o.status.success(), "{}", err(&o));
    let (m, w) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!(w.uv0.len(), 3 * m.n_faces(), "TEXCOORD_0 count");
    assert_eq!(w.material.len(), m.n_faces(), "per-face material count");
    assert_eq!(w.materials.len(), 1);
    assert_eq!(w.materials[0].name.as_deref(), Some("skin"));
    // the flags still get their own words
    let o = run(&["run", "builtin:clean", obj.to_str().unwrap(), "-o", d.join("o").to_str().unwrap(), "--attributes", "--weld", "0.1"]);
    assert!(err(&o).contains("--weld is not supported with --attributes"), "{}", err(&o));
    let o = run(&["run", "builtin:clean", obj.to_str().unwrap(), "-o", d.join("o").to_str().unwrap(), "--attributes", "--candidate", obj.to_str().unwrap()]);
    assert!(err(&o).contains("--candidate is not supported with --attributes"), "{}", err(&o));
    assert!(!d.join("o").exists(), "nothing written");
}

/// The text after the `<prefix>: ` of a flow-bound refusal: `flow.max_cap_steps 65 is above the maximum 64 (...)`.
fn bound_text(e: &str) -> String {
    let line = e.lines().find(|l| l.starts_with("fymesher:")).unwrap_or_else(|| panic!("no fymesher: line in {e:?}"));
    let i = line.find("flow.").unwrap_or_else(|| panic!("no flow. in {line:?}"));
    line[i..].to_string()
}

#[test]
fn flow_bounds_use_one_wording_on_the_legacy_and_the_run_path() {
    let d = test_dir("flow");
    let obj = d.join("c.obj");
    std::fs::write(&obj, CUBE_OBJ).unwrap();
    for (knob, value) in [("max_cap_steps", 65), ("max_cap_steps", 0), ("max_subdiv_steps", 65), ("max_hole_edges", 65), ("flip_fix_iters", 99999), ("valence_iters", 99999)] {
        let params = format!(r#"{{"integer_solver":"flow","flow":{{"{knob}":{value}}}}}"#);
        let legacy = run(&["quad", obj.to_str().unwrap(), "-o", d.join("qd").to_str().unwrap(), "--budgets", "8", "--params", &params]);
        let set = format!(r#"quad.flow={{"{knob}":{value}}}"#);
        let viarun = run(&["run", "builtin:quad", obj.to_str().unwrap(), "-o", d.join("rq").to_str().unwrap(), "--set", "quad.integer_solver=\"flow\"", "--set", &set]);
        assert_eq!(legacy.status.code(), Some(2), "{knob}={value}: {}", err(&legacy));
        assert_eq!(viarun.status.code(), Some(2), "{knob}={value}: {}", err(&viarun));
        let (a, b) = (bound_text(&err(&legacy)), bound_text(&err(&viarun)));
        assert_eq!(a, b, "{knob}={value}: legacy and run differ");
        assert!(a.contains("above the maximum") || a.contains("below the minimum"), "{a}");
    }
}

#[test]
fn obj_material_renames_are_in_the_run_notes() {
    let d = test_dir("mat");
    let mut obj = String::from("mtllib m.mtl\nusemtl Plane Material\n");
    obj.push_str(CUBE_OBJ);
    std::fs::write(d.join("m.obj"), obj).unwrap();
    std::fs::write(d.join("m.mtl"), "newmtl Plane Material\nKd 0.5 0.5 0.5\n").unwrap();
    let out = d.join("o");
    let o = run(&["run", "builtin:clean", d.join("m.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes", "--save", "surface=out.obj"]);
    assert!(o.status.success(), "{}", err(&o));
    let j: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    let notes: Vec<String> = j["notes"].as_array().unwrap().iter().map(|n| n.as_str().unwrap().to_string()).collect();
    assert!(notes.contains(&"obj: material 0 renamed 'Plane Material' -> 'Plane_Material'".to_string()), "{notes:?}");
    assert!(std::fs::read_to_string(out.join("out.mtl")).unwrap().contains("newmtl Plane_Material"));
}
