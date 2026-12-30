//! FYM-FIX281 (E1): geometry-only commands (`quad`, `remesh --mode quad`, `voxel`, `clean`, and `run` when it saves a
//! geometry-only mesh) must emit the same dropped-attribute warning on stderr as `decimate` and `remesh`, and stay
//! silent when the input carries only positions and faces, when no mesh is saved, or under `run --attributes`.

use fymesher_core::bake::output::encode_png_vup;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_fymesher");
const EXPECTED_WARN: &str =
    "warning: the output keeps positions and faces only; dropped from the input: UVs, normals, materials, textures";

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("fix281_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn run(args: &[&str]) -> Output {
    Command::new("timeout").args(["120", BIN]).args(args).output().unwrap()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn load_ico() -> (Vec<[f32; 3]>, Vec<u32>) {
    let txt = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/quickstart/icosphere.obj")).unwrap();
    let mut pos = Vec::new();
    let mut idx = Vec::new();
    for line in txt.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => pos.push([
                it.next().unwrap().parse().unwrap(),
                it.next().unwrap().parse().unwrap(),
                it.next().unwrap().parse().unwrap(),
            ]),
            Some("f") => {
                for tok in it {
                    idx.push(tok.split('/').next().unwrap().parse::<u32>().unwrap() - 1);
                }
            }
            _ => {}
        }
    }
    (pos, idx)
}

fn pack_glb(js: &Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(js).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut b = bin.to_vec();
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let mut body = Vec::new();
    body.extend_from_slice(&(j.len() as u32).to_le_bytes());
    body.extend_from_slice(b"JSON");
    body.extend_from_slice(&j);
    body.extend_from_slice(&(b.len() as u32).to_le_bytes());
    body.extend_from_slice(b"BIN\0");
    body.extend_from_slice(&b);
    let mut out = b"glTF".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&((12 + body.len()) as u32).to_le_bytes());
    out.extend(body);
    out
}

fn ico_glb(textured: bool) -> Vec<u8> {
    let (pos, idx) = load_ico();
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut bin = Vec::new();
    for p in &pos {
        for k in 0..3 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
            bin.extend_from_slice(&p[k].to_le_bytes());
        }
    }
    let pos_len = bin.len();
    let idx_off = bin.len();
    for i in &idx {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;
    if !textured {
        let js = json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": bin.len().next_multiple_of(4)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": pos_len},
                {"buffer": 0, "byteOffset": idx_off, "byteLength": idx_len}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": pos.len(), "type": "VEC3", "min": min, "max": max},
                {"bufferView": 1, "componentType": 5125, "count": idx.len(), "type": "SCALAR"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "nodes": [{"mesh": 0}],
            "scenes": [{"nodes": [0]}],
            "scene": 0
        });
        return pack_glb(&js, &bin);
    }
    let nrm_off = bin.len();
    for p in &pos {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-6);
        for c in p {
            bin.extend_from_slice(&(c / len).to_le_bytes());
        }
    }
    let nrm_len = bin.len() - nrm_off;
    let uv_off = bin.len();
    for p in &pos {
        let u = (0.5 + 0.25 * p[0]).clamp(0.0, 1.0);
        let v = (0.5 + 0.25 * p[1]).clamp(0.0, 1.0);
        bin.extend_from_slice(&u.to_le_bytes());
        bin.extend_from_slice(&v.to_le_bytes());
    }
    let uv_len = bin.len() - uv_off;
    let img_off = bin.len();
    let png = encode_png_vup(&[1.0, 0.2, 0.1], 1, 1, 3, 8).unwrap();
    bin.extend_from_slice(&png);
    let js = json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": bin.len().next_multiple_of(4)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos_len},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": idx_len},
            {"buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len},
            {"buffer": 0, "byteOffset": uv_off, "byteLength": uv_len},
            {"buffer": 0, "byteOffset": img_off, "byteLength": png.len()}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": pos.len(), "type": "VEC3", "min": min, "max": max},
            {"bufferView": 1, "componentType": 5125, "count": idx.len(), "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5126, "count": pos.len(), "type": "VEC3"},
            {"bufferView": 3, "componentType": 5126, "count": pos.len(), "type": "VEC2"}
        ],
        "images": [{"bufferView": 4, "mimeType": "image/png"}],
        "samplers": [{}],
        "textures": [{"sampler": 0, "source": 0}],
        "materials": [{"name": "mat", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 2, "TEXCOORD_0": 3}, "indices": 1, "material": 0}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0
    });
    pack_glb(&js, &bin)
}

fn read_glb_json(p: &Path) -> Value {
    let b = std::fs::read(p).unwrap();
    let n = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&b[20..20 + n]).unwrap()
}

fn mat_img_counts(p: &Path) -> (usize, usize) {
    let j = read_glb_json(p);
    let mats = j.get("materials").and_then(Value::as_array).map_or(0, Vec::len);
    let imgs = j.get("images").and_then(Value::as_array).map_or(0, Vec::len);
    (mats, imgs)
}

#[test]
fn fix281_geometry_only_commands_warn_once_on_textured_glb_and_not_on_bare_glb() {
    let d = test_dir("warn");
    let textured = d.join("textured.glb");
    let bare = d.join("bare.glb");
    std::fs::write(&textured, ico_glb(true)).unwrap();
    std::fs::write(&bare, ico_glb(false)).unwrap();
    assert_eq!(mat_img_counts(&textured), (1, 1));
    assert_eq!(mat_img_counts(&bare), (0, 0));

    let cases: Vec<(&str, Vec<String>, PathBuf)> = vec![
        ("quad", vec!["quad".into(), "{IN}".into(), "-o".into(), "{OUT}".into(), "--budgets".into(), "300".into()], PathBuf::from("lod0_v01.glb")),
        ("remesh_quad", vec!["remesh".into(), "{IN}".into(), "-o".into(), "{OUT}".into(), "--mode".into(), "quad".into(), "--target-faces".into(), "300".into()], PathBuf::from("lod0_v01.glb")),
        ("voxel_faces", vec!["voxel".into(), "{IN}".into(), "-o".into(), "{OUT}.glb".into(), "--faces".into(), "300".into()], PathBuf::from("")),
        ("voxel_cell", vec!["voxel".into(), "{IN}".into(), "-o".into(), "{OUT}.glb".into(), "--cell".into(), "0.25".into()], PathBuf::from("")),
        ("voxel_budgets", vec!["voxel".into(), "{IN}".into(), "-o".into(), "{OUT}".into(), "--budgets".into(), "300,150".into()], PathBuf::from("lod0.glb")),
        ("clean", vec!["clean".into(), "{IN}".into(), "-o".into(), "{OUT}.glb".into()], PathBuf::from("")),
        ("run_remesh", vec!["run".into(), "builtin:remesh".into(), "{IN}".into(), "-o".into(), "{OUT}".into(), "--set".into(), "remesh.target_faces=320".into()], PathBuf::from("out.glb")),
        ("run_quad", vec!["run".into(), "builtin:quad".into(), "{IN}".into(), "-o".into(), "{OUT}".into(), "--set".into(), "quad.budgets=[300]".into()], PathBuf::from("quad/lod0_v01.glb")),
        ("run_decimate", vec!["run".into(), "builtin:decimate".into(), "{IN}".into(), "-o".into(), "{OUT}".into(), "--set".into(), "decimate.target_faces=600".into()], PathBuf::from("out.glb")),
        ("run_field_predec", vec!["run".into(), "builtin:field-predec".into(), "{IN}".into(), "-o".into(), "{OUT}".into(), "--set".into(), "budget.tris=300".into()], PathBuf::from("work.glb")),
        ("field_predec", vec!["field".into(), "{IN}".into(), "-o".into(), "{OUT}".into(), "--predecimate".into(), "600".into()], PathBuf::from("work.glb")),
        ("visibility_o", vec!["visibility".into(), "{IN}".into(), "-o".into(), "{OUT}.glb".into()], PathBuf::from("")),
        ("visibility_glb", vec!["visibility".into(), "{IN}".into(), "--glb".into(), "{OUT}.glb".into()], PathBuf::from("")),
        ("visibility_o_glb", vec!["visibility".into(), "{IN}".into(), "-o".into(), "{OUT}.glb".into(), "--glb".into(), "{OUT}_vis.glb".into()], PathBuf::from("")),
    ];

    let mut fails = Vec::new();
    for (name, tmpl, rel_glb) in cases {
        for (tag, inp, want_warn) in [("tex", &textured, true), ("bare", &bare, false)] {
            let out_base = d.join(format!("{name}_{tag}"));
            let args: Vec<String> = tmpl
                .iter()
                .map(|a| a.replace("{IN}", s(inp)).replace("{OUT}", s(&out_base)))
                .collect();
            let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let o = run(&arg_refs);
            let err = stderr(&o);
            if o.status.code() != Some(0) {
                fails.push(format!("{name}/{tag}: exit {:?}: {err}", o.status.code()));
                continue;
            }
            let out_glb = if rel_glb.as_os_str().is_empty() {
                PathBuf::from(format!("{}.glb", out_base.display()))
            } else {
                out_base.join(&rel_glb)
            };
            assert_eq!(mat_img_counts(&out_glb), (0, 0), "{name}/{tag}: expected geometry-only output at {out_glb:?}");
            let lines: Vec<&str> = err.lines().filter(|l| l.contains("dropped from the input")).collect();
            if want_warn {
                if lines != vec![EXPECTED_WARN] {
                    fails.push(format!("{name}/{tag}: expected 1 line {EXPECTED_WARN:?}, got {lines:?} (full stderr: {err:?})"));
                }
            } else if !lines.is_empty() {
                fails.push(format!("{name}/{tag}: unexpected warning on bare input: {lines:?}"));
            }
        }
    }
    assert!(fails.is_empty(), "failures:\n{}", fails.join("\n"));
}

#[test]
fn fix281_no_mesh_runs_and_attributes_mode_do_not_warn() {
    let d = test_dir("nowarn");
    let textured = d.join("textured.glb");
    std::fs::write(&textured, ico_glb(true)).unwrap();

    for (name, args) in [
        ("run_info", vec!["run", "builtin:info", s(&textured), "-o"]),
        ("run_field", vec!["run", "builtin:field", s(&textured), "-o"]),
    ] {
        let out = d.join(name);
        let mut full = args;
        full.push(s(&out));
        let o = run(&full);
        let err = stderr(&o);
        assert_eq!(o.status.code(), Some(0), "{name}: {err}");
        assert!(!err.contains("dropped from the input"), "{name}: unexpected warning: {err}");
    }

    // the same commands without a written mesh stay silent
    let field_out = d.join("field_nomesh");
    let scores = d.join("scores.json");
    for (name, args) in [
        ("field", vec!["field", s(&textured), "-o", s(&field_out)]),
        ("visibility_scores", vec!["visibility", s(&textured), "--scores", s(&scores)]),
    ] {
        let o = run(&args);
        let err = stderr(&o);
        assert_eq!(o.status.code(), Some(0), "{name}: {err}");
        assert!(!err.contains("dropped from the input"), "{name}: unexpected warning: {err}");
    }

    let attr_out = d.join("run_attr");
    let o = run(&[
        "run",
        "builtin:decimate",
        s(&textured),
        "-o",
        s(&attr_out),
        "--attributes",
        "--set",
        "decimate.target_faces=600",
    ]);
    let err = stderr(&o);
    assert_eq!(o.status.code(), Some(0), "run_attr: {err}");
    assert_eq!(mat_img_counts(&attr_out.join("out.glb")), (1, 1), "run_attr must keep materials and images");
    assert!(!err.contains("dropped from the input"), "run_attr: unexpected warning: {err}");
}

#[test]
fn fix281b_quad_work_artefact_warns_once_and_not_on_bare() {
    let d = test_dir("quad_work");
    let textured = d.join("textured.glb");
    let bare = d.join("bare.glb");
    std::fs::write(&textured, ico_glb(true)).unwrap();
    std::fs::write(&bare, ico_glb(false)).unwrap();
    assert_eq!(mat_img_counts(&textured), (1, 1));
    assert_eq!(mat_img_counts(&bare), (0, 0));

    let recipe_work_glb = d.join("work_glb.json");
    std::fs::write(
        &recipe_work_glb,
        serde_json::to_vec(&json!({
            "recipe": 1,
            "id": "quad_work_glb",
            "load": {"weld": {"mode": "exact"}},
            "steps": [
                {"do": "run", "id": "quad", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "out.glb", "what": "artefact:work"}
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    let recipe_work_obj = d.join("work_obj.json");
    std::fs::write(
        &recipe_work_obj,
        serde_json::to_vec(&json!({
            "recipe": 1,
            "id": "quad_work_obj",
            "load": {"weld": {"mode": "exact"}},
            "steps": [
                {"do": "run", "id": "quad", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "out.obj", "what": "artefact:work"}
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    let recipe_work_and_dir = d.join("work_and_dir.json");
    std::fs::write(
        &recipe_work_and_dir,
        serde_json::to_vec(&json!({
            "recipe": 1,
            "id": "quad_work_and_dir",
            "load": {"weld": {"mode": "exact"}},
            "steps": [
                {"do": "run", "id": "quad", "module": "quad.route_a", "params": {"budgets": [300]}},
                {"do": "save", "path": "work.glb", "what": "artefact:work"},
                {"do": "save", "path": "quad", "what": "artefact:quad_lod_dir", "writer": "quad.lod_dir"}
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    let recipe_work_cli_save = d.join("work_no_save.json");
    std::fs::write(
        &recipe_work_cli_save,
        serde_json::to_vec(&json!({
            "recipe": 1,
            "id": "quad_work_no_save",
            "load": {"weld": {"mode": "exact"}},
            "steps": [
                {"do": "run", "id": "quad", "module": "quad.route_a", "params": {"budgets": [300]}}
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    let cases: Vec<(&str, &Path, &[&str], &[&str])> = vec![
        ("work_glb", &recipe_work_glb, &[], &["out.glb"]),
        ("work_obj", &recipe_work_obj, &[], &["out.obj"]),
        ("work_and_lod_dir", &recipe_work_and_dir, &[], &["work.glb", "quad/lod0_v01.glb"]),
        ("work_cli_save", &recipe_work_cli_save, &["--save", "artefact:work=out.glb"], &["out.glb"]),
    ];

    let mut fails = Vec::new();
    for (name, recipe, extra, outputs) in cases {
        for (tag, inp, want_warn) in [("tex", &textured, true), ("bare", &bare, false)] {
            let out_dir = d.join(format!("{name}_{tag}"));
            let mut args = vec!["run", s(recipe), s(inp), "-o", s(&out_dir)];
            args.extend_from_slice(extra);
            let o = run(&args);
            let err = stderr(&o);
            if o.status.code() != Some(0) {
                fails.push(format!("{name}/{tag}: exit {:?}: {err}", o.status.code()));
                continue;
            }
            for rel in outputs {
                let p = out_dir.join(rel);
                if p.extension().and_then(|e| e.to_str()) == Some("obj") {
                    let txt = std::fs::read_to_string(&p).unwrap();
                    let has_attrs = txt
                        .lines()
                        .any(|l| l.starts_with("vt ") || l.starts_with("vn ") || l.starts_with("mtllib ") || l.starts_with("usemtl "));
                    assert!(!has_attrs, "{name}/{tag}: expected geometry-only OBJ at {p:?}");
                } else {
                    assert_eq!(mat_img_counts(&p), (0, 0), "{name}/{tag}: expected geometry-only GLB at {p:?}");
                }
            }
            let lines: Vec<&str> = err.lines().filter(|l| l.contains("dropped from the input")).collect();
            if want_warn {
                if lines != vec![EXPECTED_WARN] {
                    fails.push(format!("{name}/{tag}: expected 1 line {EXPECTED_WARN:?}, got {lines:?} (full stderr: {err:?})"));
                }
            } else if !lines.is_empty() {
                fails.push(format!("{name}/{tag}: unexpected warning on bare input: {lines:?}"));
            }
        }
    }
    assert!(fails.is_empty(), "failures:\n{}", fails.join("\n"));
}
