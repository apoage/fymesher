//! FYM-A4 (GLM-R9 F3): with `--attributes`, an output that would overwrite one of the INPUT's own files is refused
//! before anything is written: the OBJ's `.mtl` library(ies) named by `mtllib`, and the external buffers / images of
//! a `.gltf`, not only the mesh and the recipe.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("a4_sidecar_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

fn run_cli(args: &[&str]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["300", env!("CARGO_BIN_EXE_fymesher")]).args(args);
    c.output().unwrap()
}

fn recipe(d: &Path, saves: &[&str]) -> PathBuf {
    let steps: Vec<String> = saves.iter().map(|s| format!(r#"{{"do":"save","path":"{s}"}}"#)).collect();
    let p = d.join("pass.json");
    std::fs::write(&p, format!(r#"{{"recipe":1,"id":"pass","steps":[{}]}}"#, steps.join(","))).unwrap();
    p
}

const LIB: &str = "newmtl red\nKd 1 0 0\nmap_Kd tex/red.png\nnewmtl blue\nKd 0 0 1\n";
const OBJ: &str = "mtllib {LIB}\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nusemtl red\nf 1 2 3\nusemtl blue\nf 1 3 4\n";

/// Run in `d` writing into `out`, expect exit 2, a message naming the input file, and every guarded file untouched.
fn refused(d: &Path, out: &Path, input: &str, save: &str, guarded: &[(&str, Vec<u8>)]) -> String {
    let r = recipe(d, &[save]);
    let o = run_cli(&["run", r.to_str().unwrap(), d.join(input).to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    let err = String::from_utf8_lossy(&o.stderr).to_string();
    assert_eq!(o.status.code(), Some(2), "must be refused: {err}{}", String::from_utf8_lossy(&o.stdout));
    for (f, bytes) in guarded {
        assert_eq!(&std::fs::read(out.join(f)).unwrap(), bytes, "{f} was modified");
    }
    err
}

#[test]
fn an_obj_sidecar_may_not_overwrite_the_inputs_own_mtl_library() {
    let d = test_dir("mtl");
    std::fs::write(d.join("in.obj"), OBJ.replace("{LIB}", "lib.mtl")).unwrap();
    std::fs::write(d.join("lib.mtl"), LIB).unwrap();
    // the reviewer's case: -o = the input's directory, --save lib.obj -> sidecar lib.mtl is the input's library
    let err = refused(&d, &d, "in.obj", "lib.obj", &[("lib.mtl", LIB.as_bytes().to_vec())]);
    assert!(err.contains("lib.mtl") && err.contains("input"), "{err}");
    assert!(!d.join("lib.obj").exists(), "nothing may be written before the refusal");
    // a library in a subdirectory (`mtllib m/lib.mtl`), output in that directory
    std::fs::create_dir_all(d.join("m")).unwrap();
    std::fs::write(d.join("m/lib.mtl"), LIB).unwrap();
    std::fs::write(d.join("in2.obj"), OBJ.replace("{LIB}", "m/lib.mtl")).unwrap();
    refused(&d, &d, "in2.obj", "m/lib.obj", &[("m/lib.mtl", LIB.as_bytes().to_vec())]);
    // an output in ANOTHER directory is fine and writes its own stub library
    let out = d.join("elsewhere");
    let r = recipe(&d, &["lib.obj"]);
    let o = run_cli(&["run", r.to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(out.join("lib.mtl").exists());
    assert_eq!(std::fs::read(d.join("lib.mtl")).unwrap(), LIB.as_bytes());
}

#[test]
fn the_sidecar_check_also_covers_a_second_mtllib_and_clean_runs() {
    let d = test_dir("mtl2");
    std::fs::write(d.join("in.obj"), format!("mtllib first.mtl\n{}", OBJ.replace("{LIB}", "second.mtl"))).unwrap();
    std::fs::write(d.join("first.mtl"), "newmtl red\nKd 1 0 0\n").unwrap();
    std::fs::write(d.join("second.mtl"), LIB).unwrap();
    refused(&d, &d, "in.obj", "second.obj", &[("second.mtl", LIB.as_bytes().to_vec())]);
    refused(&d, &d, "in.obj", "first.obj", &[("first.mtl", b"newmtl red\nKd 1 0 0\n".to_vec())]);
}

#[test]
fn a_glb_output_may_not_overwrite_an_external_buffer_or_image_of_the_gltf_input() {
    let d = test_dir("gltf");
    let bin: Vec<u8> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.].iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(d.join("buf.glb"), &bin).unwrap(); // an external buffer that happens to be named like a writer target
    std::fs::write(d.join("tex.glb"), b"image bytes").unwrap();
    let j = serde_json::json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 4}]}],
        "buffers": [{"uri": "buf.glb", "byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]}],
        "images": [{"uri": "tex.glb"}]
    });
    std::fs::write(d.join("in.gltf"), serde_json::to_vec(&j).unwrap()).unwrap();
    let err = refused(&d, &d, "in.gltf", "buf.glb", &[("buf.glb", bin.clone())]);
    assert!(err.contains("buf.glb"), "{err}");
    refused(&d, &d, "in.gltf", "tex.glb", &[("tex.glb", b"image bytes".to_vec())]);
}

fn glb_with_external_uris(buf_uri: &str, buf_len: usize, img_uri: Option<&str>) -> Vec<u8> {
    let mut j = serde_json::json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 4}]}],
        "buffers": [{"uri": buf_uri, "byteLength": buf_len}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": buf_len}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]}]
    });
    if let Some(u) = img_uri {
        j["images"] = serde_json::json!([{"uri": u}]);
    }
    let mut js = serde_json::to_vec(&j).unwrap();
    while !js.len().is_multiple_of(4) {
        js.push(b' ');
    }
    let total = 12 + 8 + js.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(js.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&js);
    out
}

#[test]
fn a4v_f3_obj_mtllib_backslash_continuation_is_protected() {
    let d = test_dir("mtl_bs");
    std::fs::write(d.join("in.obj"), format!("mtllib \\\nlib.mtl\n{}", OBJ.replace("mtllib {LIB}\n", ""))).unwrap();
    std::fs::write(d.join("lib.mtl"), LIB).unwrap();
    let err = refused(&d, &d, "in.obj", "lib.obj", &[("lib.mtl", LIB.as_bytes().to_vec())]);
    assert!(err.contains("lib.mtl"), "{err}");
    assert!(!d.join("lib.obj").exists(), "nothing written before refusal");
}

#[test]
fn a4v_f3_obj_mtl_referenced_textures_are_protected() {
    let d = test_dir("mtl_tex");
    let mtl = "newmtl red\nKd 1 0 0\nmap_Kd tex.glb\nmap_Bump -bm 0.5 sub/nrm.obj\nmap_Ks \\\nopt/spec.mtl\n";
    std::fs::write(d.join("in.obj"), OBJ.replace("{LIB}", "lib.mtl")).unwrap();
    std::fs::write(d.join("lib.mtl"), mtl).unwrap();
    std::fs::write(d.join("tex.glb"), b"ALBEDO").unwrap();
    std::fs::create_dir_all(d.join("sub")).unwrap();
    std::fs::write(d.join("sub/nrm.obj"), b"NORMAL").unwrap();
    std::fs::create_dir_all(d.join("opt")).unwrap();
    std::fs::write(d.join("opt/spec.mtl"), b"SPECULAR").unwrap();
    refused(&d, &d, "in.obj", "tex.glb", &[("tex.glb", b"ALBEDO".to_vec())]);
    refused(&d, &d, "in.obj", "sub/nrm.obj", &[("sub/nrm.obj", b"NORMAL".to_vec())]);
    refused(&d, &d, "in.obj", "opt/spec.obj", &[("opt/spec.mtl", b"SPECULAR".to_vec())]);
}

#[test]
fn a4v_f3_glb_external_buffer_and_image_uris_are_protected() {
    let d = test_dir("glb_ext");
    let bin: Vec<u8> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.].iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(d.join("ext.glb"), &bin).unwrap();
    std::fs::write(d.join("tex.glb"), b"GLB IMAGE").unwrap();
    std::fs::write(d.join("in.glb"), glb_with_external_uris("ext.glb", bin.len(), Some("tex.glb"))).unwrap();
    refused(&d, &d, "in.glb", "ext.glb", &[("ext.glb", bin.clone())]);
    refused(&d, &d, "in.glb", "tex.glb", &[("tex.glb", b"GLB IMAGE".to_vec())]);
}

#[test]
fn a4v_f3_overwrite_class_spellings_symlinks_hardlinks_and_multistep_saves() {
    let d = test_dir("class");
    let ind = d.join("in_dir");
    let out_other = d.join("out_other");
    std::fs::create_dir_all(&ind).unwrap();
    std::fs::create_dir_all(&out_other).unwrap();
    let obj_text = OBJ.replace("{LIB}", "./lib.mtl");
    std::fs::write(ind.join("IN.OBJ"), &obj_text).unwrap();
    std::fs::write(ind.join("lib.mtl"), LIB).unwrap();

    // case-insensitive extension (.OBJ) + ./-normalised spellings
    refused(&ind, &ind, "./IN.OBJ", "./lib.OBJ", &[("lib.mtl", LIB.as_bytes().to_vec())]);

    // multi-step recipe: save ok.obj -> clean -> --save lib.obj must refuse BEFORE creating ok.obj
    let multi = d.join("multi.json");
    std::fs::write(
        &multi,
        r#"{"recipe":1,"id":"m","steps":[{"do":"save","path":"ok.obj"},{"do":"run","id":"c","module":"clean.t210"}]}"#,
    )
    .unwrap();
    let o = run_cli(&[
        "run",
        multi.to_str().unwrap(),
        ind.join("IN.OBJ").to_str().unwrap(),
        "-o",
        ind.to_str().unwrap(),
        "--attributes",
        "--save",
        "lib.obj",
    ]);
    assert_eq!(o.status.code(), Some(2), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(!ind.join("ok.obj").exists(), "earlier save step must not run before refusal");
    assert_eq!(std::fs::read(ind.join("lib.mtl")).unwrap(), LIB.as_bytes());

    // --out dir itself is an input file
    let r = recipe(&d, &["o.obj"]);
    let o = run_cli(&[
        "run",
        r.to_str().unwrap(),
        ind.join("IN.OBJ").to_str().unwrap(),
        "-o",
        ind.join("lib.mtl").to_str().unwrap(),
        "--attributes",
    ]);
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(std::fs::read(ind.join("lib.mtl")).unwrap(), LIB.as_bytes());

    // recipe file itself protected from sidecar overwrite
    let rec_mtl = ind.join("rec.mtl");
    let rec_body = r#"{"recipe":1,"id":"p","steps":[{"do":"save","path":"rec.obj"}]}"#;
    std::fs::write(&rec_mtl, rec_body).unwrap();
    let o = run_cli(&[
        "run",
        rec_mtl.to_str().unwrap(),
        ind.join("IN.OBJ").to_str().unwrap(),
        "-o",
        ind.to_str().unwrap(),
        "--attributes",
    ]);
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(std::fs::read_to_string(&rec_mtl).unwrap(), rec_body);

    #[cfg(unix)]
    {
        // symlinked output dir pointing at input dir
        let out_link = d.join("out_link");
        std::os::unix::fs::symlink(&ind, &out_link).unwrap();
        refused(&ind, &out_link, "IN.OBJ", "lib.obj", &[("lib.mtl", LIB.as_bytes().to_vec())]);
        refused(&ind, &out_link, "IN.OBJ", "IN.OBJ", &[("IN.OBJ", obj_text.as_bytes().to_vec())]);

        // hard link to input mesh and hard link to input .mtl in a separate output dir
        std::fs::hard_link(ind.join("IN.OBJ"), out_other.join("hl_mesh.obj")).unwrap();
        std::fs::hard_link(ind.join("lib.mtl"), out_other.join("hl_mat.mtl")).unwrap();
        let o1 = run_cli(&[
            "run",
            recipe(&d, &["hl_mesh.obj"]).to_str().unwrap(),
            ind.join("IN.OBJ").to_str().unwrap(),
            "-o",
            out_other.to_str().unwrap(),
            "--attributes",
        ]);
        assert_eq!(o1.status.code(), Some(2));
        assert_eq!(std::fs::read(ind.join("IN.OBJ")).unwrap(), obj_text.as_bytes());

        let o2 = run_cli(&[
            "run",
            recipe(&d, &["hl_mat.obj"]).to_str().unwrap(),
            ind.join("IN.OBJ").to_str().unwrap(),
            "-o",
            out_other.to_str().unwrap(),
            "--attributes",
        ]);
        assert_eq!(o2.status.code(), Some(2));
        assert_eq!(std::fs::read(ind.join("lib.mtl")).unwrap(), LIB.as_bytes());

        // hard link to a .glb's external .bin in another output dir
        let bin: Vec<u8> = [0f32, 0., 0., 1., 0., 0., 0., 1., 0.].iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(ind.join("mesh.bin"), &bin).unwrap();
        std::fs::write(ind.join("ext.glb"), glb_with_external_uris("mesh.bin", bin.len(), None)).unwrap();
        std::fs::hard_link(ind.join("mesh.bin"), out_other.join("hl_bin.glb")).unwrap();
        let o3 = run_cli(&[
            "run",
            recipe(&d, &["hl_bin.glb"]).to_str().unwrap(),
            ind.join("ext.glb").to_str().unwrap(),
            "-o",
            out_other.to_str().unwrap(),
            "--attributes",
        ]);
        assert_eq!(o3.status.code(), Some(2), "hard-linked external .bin of .glb must be protected");
        assert_eq!(std::fs::read(ind.join("mesh.bin")).unwrap(), bin);
    }
}
