//! FYM-IO1 end to end: `fymesher info` on a TRELLIS.2-shaped `EXT_texture_webp` GLB and on PLY files, and
//! `run builtin:decimate --attributes` (load.weld exact -> the attribute-preserving exact weld). Under `timeout`.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("io1_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str]) -> Output {
    Command::new("timeout").args(["120", env!("CARGO_BIN_EXE_fymesher")]).args(args).output().unwrap()
}

fn ok(o: &Output) -> Value {
    assert!(o.status.success(), "exit {:?}: {}", o.status.code(), String::from_utf8_lossy(&o.stderr));
    serde_json::from_slice(&o.stdout).unwrap_or(Value::Null)
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// GLB container from JSON + BIN.
fn glb(js: &Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(js).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut bin = bin.to_vec();
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let mut body = Vec::new();
    body.extend_from_slice(&(j.len() as u32).to_le_bytes());
    body.extend_from_slice(b"JSON");
    body.extend_from_slice(&j);
    body.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    body.extend_from_slice(b"BIN\0");
    body.extend_from_slice(&bin);
    let mut out = b"glTF".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&((12 + body.len()) as u32).to_le_bytes());
    out.extend(body);
    out
}

fn read_glb_json(p: &Path) -> Value {
    let b = std::fs::read(p).unwrap();
    let n = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&b[20..20 + n]).unwrap()
}

const WEBP: &[u8] = b"RIFF\x1a\0\0\0WEBPVP8L\x0d\0\0\0\x2f\0\0\0\x10\x07\x10\x11\x11\x88\x88\xfe\x07\0";

/// An (n x n)-cell wavy grid with UVs, its texture naming its image only through `EXT_texture_webp` (required).
fn webp_grid_glb(n: usize) -> Vec<u8> {
    let mut pos = Vec::new();
    let mut uv = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let (x, y) = (i as f32 / n as f32, j as f32 / n as f32);
            pos.extend([x, y, 0.1 * (3.0 * x).sin() * (2.0 * y).cos()]);
            uv.extend([x, 1.0 - y]);
        }
    }
    let mut idx: Vec<u32> = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let a = (j * (n + 1) + i) as u32;
            let (b, c, d) = (a + 1, a + n as u32 + 2, a + n as u32 + 1);
            idx.extend([a, b, c, a, c, d]);
        }
    }
    let mut bin: Vec<u8> = Vec::new();
    pos.iter().for_each(|x| bin.extend_from_slice(&x.to_le_bytes()));
    let uv_off = bin.len();
    uv.iter().for_each(|x| bin.extend_from_slice(&x.to_le_bytes()));
    let idx_off = bin.len();
    idx.iter().for_each(|x| bin.extend_from_slice(&x.to_le_bytes()));
    let img_off = bin.len();
    bin.extend_from_slice(WEBP);
    let nv = (n + 1) * (n + 1);
    let js = json!({
        "asset": {"version": "2.0", "generator": "TRELLIS.2-shaped test fixture"},
        "extensionsUsed": ["EXT_texture_webp"],
        "extensionsRequired": ["EXT_texture_webp"],
        "buffers": [{"byteLength": bin.len().next_multiple_of(4)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": uv_off},
            {"buffer": 0, "byteOffset": uv_off, "byteLength": idx_off - uv_off},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": img_off - idx_off},
            {"buffer": 0, "byteOffset": img_off, "byteLength": WEBP.len()}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": nv, "type": "VEC3", "min": [0.0, 0.0, -0.1], "max": [1.0, 1.0, 0.1]},
            {"bufferView": 1, "componentType": 5126, "count": nv, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5125, "count": idx.len(), "type": "SCALAR"}
        ],
        "images": [{"bufferView": 3, "mimeType": "image/webp"}],
        "samplers": [{}],
        "textures": [{"sampler": 0, "extensions": {"EXT_texture_webp": {"source": 0}}}],
        "materials": [{"name": "bowl", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0
    });
    glb(&js, &bin)
}

const PLY: &str = "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n\
element face 4\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n3 0 2 1\n3 0 1 3\n3 0 3 2\n3 1 2 3\n";

#[test]
fn io1_info_reads_a_webp_glb_and_a_ply() {
    let d = test_dir("info");
    let g = d.join("bowl.glb");
    std::fs::write(&g, webp_grid_glb(4)).unwrap();
    let j = ok(&run(&["info", s(&g)]));
    assert_eq!(j["topology"]["faces"], 32, "{j}");
    let p = d.join("tet.ply");
    std::fs::write(&p, PLY).unwrap();
    let j = ok(&run(&["info", s(&p)]));
    assert_eq!(j["topology"]["faces"], 4, "{j}");
    // a PLY point cloud: exit 2, one line naming it
    let pc = d.join("pc.ply");
    std::fs::write(&pc, "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n").unwrap();
    let o = run(&["info", s(&pc)]);
    let e = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(2), "{e}");
    assert!(e.contains("point cloud"), "{e}");
}

#[test]
fn io1_builtin_decimate_runs_with_attributes_and_keeps_the_webp_texture() {
    let d = test_dir("dec");
    let g = d.join("bowl.glb");
    std::fs::write(&g, webp_grid_glb(8)).unwrap();
    let out = d.join("o");
    let j = ok(&run(&["run", "builtin:decimate", s(&g), "-o", s(&out), "--attributes", "--set", "decimate.target_faces=40"]));
    assert_eq!(j["attributes"], true);
    assert_eq!(j["faces_in"], 128);
    assert!(j["faces"].as_u64().unwrap() <= 40, "{j}");
    assert_eq!(j["uv0"], true);
    let oj = read_glb_json(&out.join("out.glb"));
    assert_eq!(oj["extensionsUsed"], json!(["EXT_texture_webp"]), "{oj}");
    assert_eq!(oj["extensionsRequired"], json!(["EXT_texture_webp"]), "{oj}");
    let t = &oj["textures"][0];
    assert!(t.get("source").is_none(), "no fallback source invented: {t}");
    let src = t["extensions"]["EXT_texture_webp"]["source"].as_u64().unwrap() as usize;
    assert_eq!(oj["images"][src]["mimeType"], "image/webp");
    assert!(oj["meshes"][0]["primitives"][0]["attributes"].get("TEXCOORD_0").is_some());
    // the image bytes are carried unchanged (we never decode textures to remesh)
    let b = std::fs::read(out.join("out.glb")).unwrap();
    assert!(b.windows(WEBP.len()).any(|w| w == WEBP), "webp bytes carried verbatim");
    // the recipe's own budget (`target_faces: "$budget.tris"`, 50000) is resolved on the --attributes path too
    let j = ok(&run(&["run", "builtin:decimate", s(&g), "-o", s(&d.join("own_budget")), "--attributes"]));
    assert_eq!(j["decimate"][0]["target_faces"], 50000, "{j}");
    // the same run without --attributes: the plain (geometry-only) path, which now reads this file too
    let o = run(&["run", "builtin:decimate", s(&g), "-o", s(&d.join("plain")), "--set", "decimate.target_faces=40"]);
    ok(&o);
}

#[test]
fn io1_builtin_decimate_attributes_welds_exactly_but_keeps_uv_seams() {
    // two quads sharing an edge, written as two OBJ groups whose shared edge has DIFFERENT UVs on each side: the exact
    // weld joins the positions (one surface), the UV seam stays (two UVs at a welded vertex)
    let d = test_dir("seam");
    let n = 6usize;
    let mut obj = String::new();
    for j in 0..=n {
        for i in 0..=n {
            obj += &format!("v {} {} 0\n", i as f64 / n as f64, j as f64 / n as f64);
        }
    }
    for j in 0..=n {
        for i in 0..=n {
            // the left half of the grid maps into u 0..0.4, the right half into 0.6..1: column n/2 has 2 UVs
            obj += &format!("vt {} {}\n", i as f64 / n as f64 * 0.4, j as f64 / n as f64);
        }
    }
    for j in 0..=n {
        for i in 0..=n {
            obj += &format!("vt {} {}\n", 0.6 + i as f64 / n as f64 * 0.4, j as f64 / n as f64);
        }
    }
    let nv = (n + 1) * (n + 1);
    for j in 0..n {
        for i in 0..n {
            let a = j * (n + 1) + i + 1;
            let (b, c, e) = (a + 1, a + n + 2, a + n + 1);
            let t = if i < n / 2 { 0 } else { nv };
            obj += &format!("f {a}/{} {b}/{} {c}/{}\nf {a}/{} {c}/{} {e}/{}\n", a + t, b + t, c + t, a + t, c + t, e + t);
        }
    }
    let p = d.join("seam.obj");
    std::fs::write(&p, obj).unwrap();
    let out = d.join("o");
    let j = ok(&run(&["run", "builtin:decimate", s(&p), "-o", s(&out), "--attributes", "--set", "decimate.target_faces=24", "--save", "m.obj"]));
    assert!(j["faces"].as_u64().unwrap() <= 24, "{j}");
    let txt = std::fs::read_to_string(out.join("m.obj")).unwrap();
    // every seam vertex keeps its two UVs: u <= 0.4 on the left faces, u >= 0.6 on the right ones
    let vts: Vec<f64> = txt.lines().filter_map(|l| l.strip_prefix("vt ")).map(|r| r.split_whitespace().next().unwrap().parse().unwrap()).collect();
    assert!(vts.iter().all(|&u| u <= 0.4 + 1e-6 || u >= 0.6 - 1e-6), "no UV blended across the seam: {vts:?}");
    assert!(vts.iter().any(|&u| u <= 0.4) && vts.iter().any(|&u| u >= 0.6));
}

#[test]
fn io1_exact_weld_recipe_with_controls_is_refused_under_attributes() {
    let d = test_dir("ctl");
    let p = d.join("t.ply");
    std::fs::write(&p, PLY).unwrap();
    let o = run(&[
        "run",
        "builtin:decimate",
        s(&p),
        "-o",
        s(&d.join("o")),
        "--attributes",
        "--set",
        r#"decimate.controls={"version":1,"locked_vertices":[0]}"#,
    ]);
    let e = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(2), "{e}");
    assert!(e.contains("load.weld exact") && e.contains("controls"), "{e}");
    assert!(!d.join("o").exists());
}
