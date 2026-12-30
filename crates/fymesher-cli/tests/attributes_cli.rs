//! FYM-A1 step 1: `fymesher run --attributes` is a load -> write passthrough; anything that changes geometry is
//! refused with "not yet supported: step 3".

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("attributes_cli_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

fn run_cli(args: &[&str]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["120", env!("CARGO_BIN_EXE_fymesher")]).args(args);
    c.output().unwrap()
}

const OBJ: &str = "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n\
usemtl red\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n";

#[test]
fn passthrough_keeps_corner_values_and_default_run_unchanged() {
    let d = test_dir("pass");
    std::fs::write(d.join("in.obj"), OBJ).unwrap();
    std::fs::write(d.join("m.mtl"), "newmtl red\nKd 1 0 0\n").unwrap();
    std::fs::write(d.join("pass.json"), r#"{"recipe":1,"id":"pass","steps":[{"do":"save","path":"out.glb"},{"do":"save","path":"out.obj"}]}"#).unwrap();
    let out = d.join("o");
    let r = run_cli(&["run", d.join("pass.json").to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(j["uv0"], true);
    assert_eq!(j["normal"], true);
    assert_eq!(j["materials"], 1);
    let obj = std::fs::read_to_string(out.join("out.obj")).unwrap();
    assert!(obj.contains("vt 1 1") && obj.contains("usemtl red") && obj.contains("mtllib out.mtl"), "{obj}");
    assert!(out.join("out.mtl").exists());
    let (m, w) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!((m.n_faces(), w.uv0.len(), w.normal.len(), w.materials.len()), (2, 6, 6, 1));
    assert_eq!(w.materials[0].name.as_deref(), Some("red"));
}

#[test]
fn attributes_with_a_geometry_step_is_refused() {
    let d = test_dir("refuse");
    std::fs::write(d.join("in.obj"), OBJ).unwrap();
    let out = d.join("o");
    std::fs::write(d.join("dec.json"), r#"{"recipe":1,"id":"dec","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"d","module":"quad.route_a","params":{}},{"do":"save","id":"o","path":"out.glb"}]}"#).unwrap();
    let r = run_cli(&["run", d.join("dec.json").to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert_eq!(r.status.code(), Some(2));
    let e = String::from_utf8_lossy(&r.stderr);
    assert!(e.contains("not yet supported: step 3"), "{e}");
    assert!(!out.exists() || std::fs::read_dir(&out).unwrap().next().is_none(), "nothing written");
}

#[test]
fn attributes_with_weld_is_refused() {
    let d = test_dir("weld");
    std::fs::write(d.join("in.obj"), OBJ).unwrap();
    std::fs::write(d.join("pass.json"), r#"{"recipe":1,"id":"pass","steps":[{"do":"save","path":"out.obj"}]}"#).unwrap();
    let r = run_cli(&["run", d.join("pass.json").to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", d.join("o").to_str().unwrap(), "--attributes", "--weld", "0"]);
    assert_eq!(r.status.code(), Some(2));
}

#[cfg(unix)]
#[test]
fn d6_cli_preflight_fifo_symlink_recipe_weld_and_color_note() {
    use std::os::unix::fs::symlink;
    let d = test_dir("d6");
    std::fs::write(d.join("in.obj"), OBJ).unwrap();
    std::fs::write(d.join("m.mtl"), "newmtl red\nKd 1 0 0\n").unwrap();
    let pass = d.join("pass.json");
    std::fs::write(&pass, r#"{"recipe":1,"id":"pass","steps":[{"do":"save","path":"out.obj"}]}"#).unwrap();

    // 1. FIFO input must fail fast with exit 2, never hang (use 5s timeout).
    let fifo_in = d.join("in_fifo.obj");
    assert!(Command::new("mkfifo").arg(&fifo_in).status().unwrap().success());
    let r = Command::new("timeout")
        .args(["5", env!("CARGO_BIN_EXE_fymesher"), "run", pass.to_str().unwrap(), fifo_in.to_str().unwrap(), "-o", d.join("o_fifo_in").to_str().unwrap(), "--attributes"])
        .output()
        .unwrap();
    assert_eq!(r.status.code(), Some(2), "FIFO input must exit 2 fast, got {:?}: {}", r.status.code(), String::from_utf8_lossy(&r.stderr));

    // 2. Multi-save where second output is a FIFO must exit 2 AND leave ZERO partial output (first.glb not written).
    let out_fifo = d.join("o_fifo_out");
    std::fs::create_dir_all(&out_fifo).unwrap();
    let fifo_out = out_fifo.join("pipe.obj");
    assert!(Command::new("mkfifo").arg(&fifo_out).status().unwrap().success());
    let two = d.join("two.json");
    std::fs::write(&two, r#"{"recipe":1,"id":"two","steps":[{"do":"save","path":"first.glb"},{"do":"save","path":"pipe.obj"}]}"#).unwrap();
    let r = Command::new("timeout")
        .args(["5", env!("CARGO_BIN_EXE_fymesher"), "run", two.to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", out_fifo.to_str().unwrap(), "--attributes"])
        .output()
        .unwrap();
    assert_eq!(r.status.code(), Some(2), "FIFO output must exit 2: {}", String::from_utf8_lossy(&r.stderr));
    assert!(!out_fifo.join("first.glb").exists(), "partial output first.glb was written before FIFO save failed");

    // 3. Saving onto the recipe file itself must exit 2 and leave recipe untouched.
    let rec_dir = d.join("rec_out");
    std::fs::create_dir_all(&rec_dir).unwrap();
    let rec_self = rec_dir.join("self.obj");
    let rec_body = r#"{"recipe":1,"id":"self","steps":[{"do":"save","path":"self.obj"}]}"#;
    std::fs::write(&rec_self, rec_body).unwrap();
    let r = run_cli(&["run", rec_self.to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", rec_dir.to_str().unwrap(), "--attributes"]);
    assert_eq!(r.status.code(), Some(2), "overwrite of recipe file must exit 2");
    assert_eq!(std::fs::read_to_string(&rec_self).unwrap(), rec_body, "recipe file was overwritten");

    // 4. Planted symlink on .mtl sidecar must exit 2 and leave victim untouched.
    let sym_dir = d.join("sym_out");
    std::fs::create_dir_all(&sym_dir).unwrap();
    let victim = d.join("victim.txt");
    std::fs::write(&victim, "KEEP_ME").unwrap();
    symlink(&victim, sym_dir.join("out.mtl")).unwrap();
    let r = run_cli(&["run", pass.to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", sym_dir.to_str().unwrap(), "--attributes"]);
    assert_eq!(r.status.code(), Some(2), "planted .mtl symlink must exit 2: {}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(std::fs::read_to_string(&victim).unwrap(), "KEEP_ME", "symlink victim was overwritten");
    assert!(!sym_dir.join("out.obj").exists(), "partial out.obj written before .mtl symlink rejected");

    // 5. Recipe JSON with a load.weld other than raw / exact must exit 2 under --attributes (FYM-IO1: `exact` is
    // carried by the attribute-preserving exact weld when every step carries attributes; was refused before).
    let wrec = d.join("weld_rec.json");
    std::fs::write(&wrec, r#"{"recipe":1,"id":"w","load":{"weld":{"mode":"tol","tol":0.001}},"steps":[{"do":"save","path":"out.obj"}]}"#).unwrap();
    let r = run_cli(&["run", wrec.to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", d.join("o_wrec").to_str().unwrap(), "--attributes"]);
    assert_eq!(r.status.code(), Some(2), "recipe load.weld tol must exit 2 under --attributes");

    // 6. Saving a GLB with COLOR_0 to .obj must record a drop note in stdout JSON.
    let cglb = d.join("col.glb");
    let m = fymesher_core::TriMesh { positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], triangles: vec![[0, 1, 2]] };
    let w = fymesher_core::attrs::WedgeAttrs { color0: vec![[1.0, 0.0, 0.0, 1.0]; 3], ..Default::default() };
    fymesher_core::attrs::save_glb_attrs(&cglb, &m, Some(&w)).unwrap();
    let r = run_cli(&["run", pass.to_str().unwrap(), cglb.to_str().unwrap(), "-o", d.join("o_col").to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    let notes = j["notes"].as_array().unwrap();
    assert!(notes.iter().any(|n| n.as_str().is_some_and(|s| s.contains("color0") || s.contains("colour"))), "expected color0-to-obj note: {j}");
}
