//! FYM-W1: `run --attributes` writes a COMPLETE asset: the glTF input's materials / textures / images / samplers and
//! material extensions verbatim (re-indexed), image bytes copied, relative image URIs rewritten relative to the output
//! (or embedded with `--embed-images`), TEXCOORD_1 carried through clean + decimate, OBJ `.mtl` statements carried.
//! Hostile inputs are refused with exit 2 and nothing written; outputs never replace an input-side file.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("w1_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

fn run_cli(args: &[&str]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["120", env!("CARGO_BIN_EXE_fymesher")]).args(args);
    c.output().unwrap()
}

fn glb_bytes(js: &Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(js).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut b = bin.to_vec();
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + b.len();
    let mut o = Vec::new();
    o.extend_from_slice(b"glTF");
    o.extend_from_slice(&2u32.to_le_bytes());
    o.extend_from_slice(&(total as u32).to_le_bytes());
    o.extend_from_slice(&(j.len() as u32).to_le_bytes());
    o.extend_from_slice(b"JSON");
    o.extend_from_slice(&j);
    o.extend_from_slice(&(b.len() as u32).to_le_bytes());
    o.extend_from_slice(b"BIN\0");
    o.extend_from_slice(&b);
    o
}

/// (json, bin) of a GLB.
fn read_glb(p: &Path) -> (Value, Vec<u8>) {
    let b = std::fs::read(p).unwrap();
    assert_eq!(&b[0..4], b"glTF");
    let jl = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let js: Value = serde_json::from_slice(&b[20..20 + jl]).unwrap();
    let rest = &b[20 + jl..];
    let bin = if rest.len() >= 8 { rest[8..].to_vec() } else { Vec::new() };
    (js, bin)
}

const PNG: &[u8] = b"\x89PNG\r\n\x1a\nfake-png-bytes-for-the-test-0123456789";
const PNG2: &[u8] = b"\x89PNG\r\n\x1a\nsecond-image-on-disk";

/// A 6x6-vertex wavy grid (50 faces), TEXCOORD_0 + TEXCOORD_1, two primitives (materials 2 and 0; material 1 unused),
/// 2 images (one bufferView, one file URI `tex dir/t 1.png`), 4 textures (one unused), 2 samplers (one unused),
/// KHR_texture_transform / KHR_materials_sheen / EXT_texture_webp blocks and an unused KHR_lights_punctual.
fn fixture(mutate: &dyn Fn(&mut Value)) -> (Value, Vec<u8>) {
    let n = 6usize;
    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut push = |bin: &mut Vec<u8>, bytes: &[u8], target: Option<u32>| {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let from = bin.len();
        bin.extend_from_slice(bytes);
        let mut v = json!({"buffer": 0, "byteOffset": from, "byteLength": bytes.len()});
        if let Some(t) = target {
            v["target"] = t.into();
        }
        views.push(v);
        views.len() - 1
    };
    let (mut pos, mut uv0, mut uv1) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        for i in 0..n {
            let (x, y) = (i as f32 / (n - 1) as f32, j as f32 / (n - 1) as f32);
            pos.extend([x, y, 0.05 * (6.0 * x).sin() * (5.0 * y).cos()]);
            uv0.extend([x, y]);
            uv1.extend([0.5 * x + 0.25, 0.5 * y]);
        }
    }
    let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let (mut ia, mut ib) = (Vec::new(), Vec::new());
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let a = (j * n + i) as u32;
            let t = [[a, a + 1, a + 1 + n as u32], [a, a + 1 + n as u32, a + n as u32]];
            let dst = if j < 2 { &mut ia } else { &mut ib };
            dst.extend(t.iter().flatten());
        }
    }
    let u32b = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let vp = push(&mut bin, &f32b(&pos), Some(34962));
    let vu0 = push(&mut bin, &f32b(&uv0), Some(34962));
    let vu1 = push(&mut bin, &f32b(&uv1), Some(34962));
    let via = push(&mut bin, &u32b(&ia), Some(34963));
    let vib = push(&mut bin, &u32b(&ib), Some(34963));
    let vimg = push(&mut bin, PNG, None);
    let nv = n * n;
    let mut js = json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_texture_transform", "KHR_materials_sheen", "EXT_texture_webp", "KHR_lights_punctual"],
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 2}, "indices": 3, "material": 2},
            {"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 2}, "indices": 4, "material": 0}
        ]}],
        "accessors": [
            {"bufferView": vp, "componentType": 5126, "count": nv, "type": "VEC3", "min": [0, 0, -1], "max": [1, 1, 1]},
            {"bufferView": vu0, "componentType": 5126, "count": nv, "type": "VEC2"},
            {"bufferView": vu1, "componentType": 5126, "count": nv, "type": "VEC2"},
            {"bufferView": via, "componentType": 5125, "count": ia.len(), "type": "SCALAR"},
            {"bufferView": vib, "componentType": 5125, "count": ib.len(), "type": "SCALAR"}
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": bin.len()}],
        "images": [{"bufferView": vimg, "mimeType": "image/png", "name": "embedded"}, {"uri": "tex%20dir/t%201.png", "name": "on disk"}],
        "samplers": [{"magFilter": 9729, "wrapS": 33648}, {"magFilter": 9728}],
        "textures": [
            {"source": 0, "sampler": 0},
            {"source": 1},
            {"source": 0, "extensions": {"EXT_texture_webp": {"source": 1}}},
            {"source": 1, "sampler": 1}
        ],
        "materials": [
            {"name": "body", "pbrMetallicRoughness": {"baseColorFactor": [1, 0.5, 0.25, 1], "metallicFactor": 0.2,
                "baseColorTexture": {"index": 2, "extensions": {"KHR_texture_transform": {"offset": [0.1, 0], "texCoord": 1}}}},
             "normalTexture": {"index": 0, "scale": 0.5}, "extras": {"k": [1, 2, {"deep": true}]}},
            {"name": "unused", "emissiveTexture": {"index": 3}},
            {"name": "cloth", "doubleSided": true, "alphaMode": "MASK", "alphaCutoff": 0.3,
             "extensions": {"KHR_materials_sheen": {"sheenColorFactor": [1, 0, 0], "sheenColorTexture": {"index": 1, "texCoord": 1}}}}
        ]
    });
    mutate(&mut js);
    (js, bin)
}

fn write_fixture(d: &Path, mutate: &dyn Fn(&mut Value)) -> PathBuf {
    let (js, bin) = fixture(mutate);
    std::fs::create_dir_all(d.join("tex dir")).unwrap();
    std::fs::write(d.join("tex dir/t 1.png"), PNG2).unwrap();
    let p = d.join("in.glb");
    std::fs::write(&p, glb_bytes(&js, &bin)).unwrap();
    p
}

/// Replace every textureInfo `index` by what it resolves to (texture JSON with its images resolved to their bytes or
/// their file, sampler resolved): material JSON compared after index normalisation.
fn canon(v: &Value, doc: &Value, bin: &[u8], dir: &Path) -> Value {
    let image = |i: usize| -> Value {
        let im = &doc["images"][i];
        if let Some(bv) = im["bufferView"].as_u64() {
            let view = &doc["bufferViews"][bv as usize];
            let off = view["byteOffset"].as_u64().unwrap_or(0) as usize;
            let len = view["byteLength"].as_u64().unwrap() as usize;
            json!({"bytes": format!("{:?}", &bin[off..off + len]), "name": im["name"]})
        } else {
            let uri = im["uri"].as_str().unwrap().replace("%20", " ");
            let f = std::fs::canonicalize(dir.join(uri)).unwrap();
            json!({"bytes": format!("{:?}", std::fs::read(f).unwrap()), "name": im["name"]})
        }
    };
    match v {
        Value::Object(m) => {
            let mut o = serde_json::Map::new();
            for (k, x) in m {
                let mut y = canon(x, doc, bin, dir);
                if k.ends_with("Texture") {
                    if let Some(i) = x["index"].as_u64() {
                        let mut t = doc["textures"][i as usize].clone();
                        if let Some(s) = t["source"].as_u64() {
                            t["source"] = image(s as usize);
                        }
                        if let Some(s) = t["sampler"].as_u64() {
                            t["sampler"] = doc["samplers"][s as usize].clone();
                        }
                        if let Some(s) = t.pointer("/extensions/EXT_texture_webp/source").and_then(Value::as_u64) {
                            t["extensions"]["EXT_texture_webp"]["source"] = image(s as usize);
                        }
                        y["index"] = t;
                    }
                }
                o.insert(k.clone(), y);
            }
            Value::Object(o)
        }
        Value::Array(a) => Value::Array(a.iter().map(|x| canon(x, doc, bin, dir)).collect()),
        x => x.clone(),
    }
}

fn pass_recipe(d: &Path, save: &str) -> PathBuf {
    let p = d.join("pass.json");
    std::fs::write(&p, format!(r#"{{"recipe":1,"id":"pass","steps":[{{"do":"save","path":"{save}"}}]}}"#)).unwrap();
    p
}

fn sha_all(d: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut v = Vec::new();
    for e in walk(d) {
        if std::fs::symlink_metadata(&e).unwrap().is_file() {
            v.push((e.clone(), std::fs::read(&e).unwrap()));
        }
    }
    v.sort();
    v
}

fn walk(d: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(d).unwrap() {
        let p = e.unwrap().path();
        if std::fs::symlink_metadata(&p).unwrap().is_dir() {
            out.extend(walk(&p));
        } else {
            out.push(p);
        }
    }
    out
}

#[test]
fn w1_gltf_materials_textures_images_are_carried_verbatim_and_reindexed() {
    let d = test_dir("verbatim");
    let inp = write_fixture(&d.join("in"), &|_| {});
    let rec = pass_recipe(&d, "out.glb");
    let out = d.join("o");
    let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (ij, ib) = read_glb(&inp);
    let (oj, ob) = read_glb(&out.join("out.glb"));
    // first-use order: primitive 0 has input material 2, primitive 1 input material 0; material 1 is dropped
    let names: Vec<&str> = oj["materials"].as_array().unwrap().iter().map(|m| m["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["cloth", "body"]);
    for (o, i) in [(0usize, 2usize), (1, 0)] {
        assert_eq!(
            canon(&oj["materials"][o], &oj, &ob, &out),
            canon(&ij["materials"][i], &ij, &ib, inp.parent().unwrap()),
            "material {o}"
        );
    }
    // unused texture 3 / sampler 1 dropped; both images kept
    assert_eq!(oj["textures"].as_array().unwrap().len(), 3);
    assert_eq!(oj["samplers"].as_array().unwrap().len(), 1);
    assert_eq!(oj["images"].as_array().unwrap().len(), 2);
    // FYM-W1v (OQ1): `.glb` embeds external file images by default so the output is self-contained and re-loadable
    let uris: Vec<&str> = oj["images"].as_array().unwrap().iter().filter_map(|i| i["uri"].as_str()).collect();
    assert!(uris.is_empty(), "{uris:?}");
    assert_eq!(oj["extensionsUsed"], json!(["KHR_texture_transform", "KHR_materials_sheen", "EXT_texture_webp"]));
    assert!(oj.get("extensionsRequired").is_none());
    // TEXCOORD_1 on every primitive; no TANGENT
    for p in oj["meshes"][0]["primitives"].as_array().unwrap() {
        assert!(p["attributes"]["TEXCOORD_1"].is_u64(), "{p}");
    }
    let j: Value = serde_json::from_slice(&r.stdout).unwrap();
    // FYM-T42: stdout `materials` is the count WRITTEN, `materials_loaded` the count read (the loader already leaves out
    // the unused material 1; a material that only a decimation kills is covered by `written_material_count`'s test)
    assert_eq!((j["materials"].clone(), j["materials_loaded"].clone()), (2.into(), 2.into()), "{j}");
    let notes = j["notes"].to_string();
    assert!(notes.contains("KHR_lights_punctual"), "{notes}");
    let (m, w) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!((m.n_faces(), w.uv_extra.len(), w.uv_extra[0].len(), w.materials.len()), (50, 1, 150, 2));
    // With `--link-images` inside the input directory, relative URIs have no '..' and also reload cleanly
    let out2 = inp.parent().unwrap().to_path_buf();
    let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out2.to_str().unwrap(), "--attributes", "--link-images"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (oj2, _) = read_glb(&out2.join("out.glb"));
    let uris2: Vec<&str> = oj2["images"].as_array().unwrap().iter().filter_map(|i| i["uri"].as_str()).collect();
    assert_eq!(uris2, ["tex%20dir/t%201.png"]);
    let (m2, w2) = fymesher_core::attrs::load_gltf_attrs(&out2.join("out.glb")).unwrap();
    assert_eq!((m2.n_faces(), w2.uv_extra.len(), w2.uv_extra[0].len(), w2.materials.len()), (50, 1, 150, 2));
}

#[test]
fn w1_embed_images_copies_the_file_bytes() {
    let d = test_dir("embed");
    let inp = write_fixture(&d.join("in"), &|_| {});
    let rec = pass_recipe(&d, "out.glb");
    let out = d.join("o");
    let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes", "--embed-images"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (oj, ob) = read_glb(&out.join("out.glb"));
    let mut got = Vec::new();
    for im in oj["images"].as_array().unwrap() {
        assert!(im.get("uri").is_none(), "{im}");
        assert_eq!(im["mimeType"], "image/png");
        let v = &oj["bufferViews"][im["bufferView"].as_u64().unwrap() as usize];
        let off = v["byteOffset"].as_u64().unwrap() as usize;
        assert_eq!(off % 4, 0);
        got.push(ob[off..off + v["byteLength"].as_u64().unwrap() as usize].to_vec());
    }
    got.sort();
    let mut want = vec![PNG.to_vec(), PNG2.to_vec()];
    want.sort();
    assert_eq!(got, want);
}

#[test]
fn w1_without_attributes_outputs_are_unchanged_by_the_material_side() {
    // the default path never reads images: a hostile image URI does not matter there
    let d = test_dir("default");
    let inp = write_fixture(&d.join("in"), &|j| j["images"][1]["uri"] = "../escape.png".into());
    let rec = pass_recipe(&d, "out.glb");
    let out = d.join("o");
    let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap()]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (oj, _) = read_glb(&out.join("out.glb"));
    assert!(oj.get("materials").is_none() && oj.get("images").is_none(), "{oj}");
}

#[test]
fn w1_hostile_inputs_exit_2_and_write_nothing() {
    let deep = {
        let mut s = String::new();
        for _ in 0..10_000 {
            s.push('[');
        }
        for _ in 0..10_000 {
            s.push(']');
        }
        s
    };
    type Mutate = Box<dyn Fn(&mut Value)>;
    let cases: Vec<(&str, Mutate, &str)> = vec![
        ("view_out_of_range", Box::new(|j| j["images"][0]["bufferView"] = 99.into()), "images[0].bufferView: Index out of bounds"),
        (
            "image_2gib",
            Box::new(|j| {
                let n = j["bufferViews"].as_array().unwrap().len();
                j["bufferViews"].as_array_mut().unwrap().push(json!({"buffer": 0, "byteOffset": 0, "byteLength": 1u64 << 31}));
                j["images"][0]["bufferView"] = n.into();
            }),
            "reads outside buffer|bufferViews[",
        ),
        ("texture_source_dangling", Box::new(|j| j["textures"][1]["source"] = 7.into()), "names image 7|textures[1].source"),
        ("texture_ext_source_dangling", Box::new(|j| j["textures"][2]["extensions"]["EXT_texture_webp"]["source"] = 2.into()), "names image 2|EXT_texture_webp"),
        ("material_texture_dangling", Box::new(|j| j["materials"][2]["extensions"]["KHR_materials_sheen"]["sheenColorTexture"]["index"] = 4.into()), "names texture 4|sheenColorTexture"),
        ("uri_dotdot", Box::new(|j| j["images"][1]["uri"] = "../x.png".into()), "'..' component"),
        ("uri_dotdot_encoded", Box::new(|j| j["images"][1]["uri"] = "%2e%2e/x.png".into()), "'..' component"),
        ("uri_absolute", Box::new(|j| j["images"][1]["uri"] = "/etc/hostname".into()), "absolute path"),
        ("uri_scheme", Box::new(|j| j["images"][1]["uri"] = "https://example.com/x.png".into()), "scheme not supported"),
        ("uri_file_scheme", Box::new(|j| j["images"][1]["uri"] = "file:///etc/hostname".into()), "scheme not supported"),
        ("deep_extension", Box::new(move |j| j["materials"][0]["extensions"] = json!({"X": 0})), "recursion limit"),
    ];
    for (tag, mutate, want) in cases {
        let d = test_dir(&format!("hostile_{tag}"));
        let inp = if tag == "deep_extension" {
            // a 10,000-deep extension value: written as raw JSON text (serde_json itself cannot build it)
            let (mut js, bin) = fixture(&*mutate);
            js["materials"][0]["extensions"] = json!({"X": "@@DEEP@@"});
            let text = serde_json::to_string(&js).unwrap().replace("\"@@DEEP@@\"", &deep);
            let jsb = text.into_bytes();
            let mut b = Vec::new();
            let mut j = jsb.clone();
            while !j.len().is_multiple_of(4) {
                j.push(b' ');
            }
            let mut bb = bin.clone();
            while !bb.len().is_multiple_of(4) {
                bb.push(0);
            }
            b.extend_from_slice(b"glTF");
            b.extend_from_slice(&2u32.to_le_bytes());
            b.extend_from_slice(&((28 + j.len() + bb.len()) as u32).to_le_bytes());
            b.extend_from_slice(&(j.len() as u32).to_le_bytes());
            b.extend_from_slice(b"JSON");
            b.extend_from_slice(&j);
            b.extend_from_slice(&(bb.len() as u32).to_le_bytes());
            b.extend_from_slice(b"BIN\0");
            b.extend_from_slice(&bb);
            std::fs::create_dir_all(d.join("in/tex dir")).unwrap();
            std::fs::write(d.join("in/tex dir/t 1.png"), PNG2).unwrap();
            std::fs::write(d.join("in/in.glb"), b).unwrap();
            d.join("in/in.glb")
        } else {
            write_fixture(&d.join("in"), &*mutate)
        };
        let rec = pass_recipe(&d, "out.glb");
        let out = d.join("o");
        let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
        let e = String::from_utf8_lossy(&r.stderr);
        assert_eq!(r.status.code(), Some(2), "{tag}: {e}");
        assert!(want.split('|').any(|w| e.contains(w)), "{tag}: {e}");
        assert_eq!(e.trim_end().lines().count(), 1, "{tag}: one-line error: {e}");
        assert!(!out.exists(), "{tag}: nothing written");
    }
}

#[test]
fn w1_image_symlink_out_of_the_directory_is_refused() {
    let d = test_dir("symlink_escape");
    std::fs::write(d.join("secret.png"), PNG2).unwrap();
    let inp = write_fixture(&d.join("in"), &|j| j["images"][1]["uri"] = "link.png".into());
    std::os::unix::fs::symlink(d.join("secret.png"), d.join("in/link.png")).unwrap();
    let rec = pass_recipe(&d, "out.glb");
    let out = d.join("o");
    let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    let e = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(2), "{e}");
    assert!(e.contains("through a symlink"), "{e}");
    assert!(!out.exists());
}

/// Output safety (lanes A4 / A6 rules): 8 cases; every input-side file keeps its bytes.
#[test]
fn w1_outputs_never_replace_input_side_files() {
    // (tag, save path, out dir is the input dir, plant a symlink, expect success)
    let cases: [(&str, &str, bool, bool, bool); 8] = [
        ("same_dir_ok", "out.glb", true, false, true),
        ("same_dir_onto_input", "in.glb", true, false, false),
        ("same_dir_onto_image_named_glb", "img.glb", true, false, false),
        ("planted_symlink_to_input", "link.glb", false, true, false),
        ("sub_dir_ok", "sub/out.glb", false, false, true),
        ("same_dir_embed_ok", "e.glb", true, false, true),
        ("same_dir_obj_onto_input_mtl", "m.obj", true, false, false),
        ("other_dir_obj_ok", "x.obj", false, false, true),
    ];
    for (tag, save, same, plant, ok) in cases {
        let d = test_dir(&format!("safety_{tag}"));
        let ind = d.join("in");
        let inp = write_fixture(&ind, &|j| {
            j["images"].as_array_mut().unwrap().push(json!({"uri": "img.glb", "mimeType": "image/png"}));
            j["textures"][3]["source"] = 2.into();
            j["materials"][2]["occlusionTexture"] = json!({"index": 3});
        });
        std::fs::write(ind.join("img.glb"), PNG).unwrap();
        // an OBJ output named m.obj next to the input would write m.mtl: make that an input-side file (an image)
        if tag == "same_dir_obj_onto_input_mtl" {
            std::fs::write(ind.join("m.mtl"), PNG).unwrap();
            let (mut js, bin) = read_glb(&inp);
            js["images"][2]["uri"] = "m.mtl".into();
            std::fs::write(&inp, glb_bytes(&js, &bin)).unwrap();
        }
        let out = if same { ind.clone() } else { d.join("o") };
        if plant {
            std::fs::create_dir_all(&out).unwrap();
            std::os::unix::fs::symlink(&inp, out.join("link.glb")).unwrap();
        }
        let before = sha_all(&ind);
        let rec = pass_recipe(&d, save);
        let mut args = vec!["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"];
        if tag.contains("embed") {
            args.push("--embed-images");
        }
        let r = run_cli(&args);
        let e = String::from_utf8_lossy(&r.stderr);
        if ok {
            assert!(r.status.success(), "{tag}: {e}");
        } else {
            assert_eq!(r.status.code(), Some(2), "{tag}: {e}");
            assert_eq!(e.trim_end().lines().count(), 1, "{tag}: {e}");
        }
        // every input-side file still has its bytes (new output files in the same dir are allowed)
        let after = sha_all(&ind);
        for (p, b) in &before {
            let a = after.iter().find(|(q, _)| q == p).unwrap_or_else(|| panic!("{tag}: {} vanished", p.display()));
            assert_eq!(&a.1, b, "{tag}: {} changed", p.display());
        }
        if ok && save.ends_with(".glb") {
            let (oj, _) = read_glb(&out.join(save));
            for im in oj["images"].as_array().unwrap() {
                if let Some(u) = im["uri"].as_str() {
                    let f = out.join(Path::new(save).parent().unwrap()).join(u.replace("%20", " "));
                    assert!(f.exists(), "{tag}: {u} does not resolve from the output");
                }
            }
        }
    }
}

#[test]
fn w1_texcoord1_survives_clean_and_decimate_and_is_a_seam() {
    let d = test_dir("decimate");
    // TEXCOORD_1 discontinuous along the middle row (corners of the two primitives get different uv1 there)
    let inp = write_fixture(&d.join("in"), &|_| {});
    let (m, mut w) = fymesher_core::attrs::load_gltf_attrs(&inp).unwrap();
    let p = fymesher_core::attrs::decimate::AttrDecimateParams::default();
    let seams_before = fymesher_core::attrs::decimate::seam_edges(&m, &w, &p).len();
    // a UV1-only discontinuity inside primitive 1 (uv0 continuous there): its faces in grid columns 3..4 shift uv1
    // (primitive 1 = faces 20.., 5 columns x 2 faces per row)
    for f in 20..50 {
        if ((f - 20) / 2) % 5 >= 3 {
            for c in 0..3 {
                w.uv_extra[0][3 * f + c][1] += 0.5;
            }
        }
    }
    let seams_after = fymesher_core::attrs::decimate::seam_edges(&m, &w, &p).len();
    assert!(seams_after > seams_before, "a UV1 discontinuity is a seam: {seams_before} -> {seams_after}");
    let rec = d.join("dec.json");
    std::fs::write(
        &rec,
        r#"{"recipe":1,"id":"dec","load":{"weld":{"mode":"raw"}},"steps":[
            {"do":"run","id":"c","module":"clean.t210","params":{"weld":1e-7,"min_escapes":0,"strip":false,"strip_after_seal":false,"seal":false,"passes":1}},
            {"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":20}},
            {"do":"save","path":"out.glb"}]}"#,
    )
    .unwrap();
    // output inside the input directory: our own reader refuses '..' image URIs (W1 image URI rule)
    let out = d.join("in");
    let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (m2, w2) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert!(m2.n_faces() < 50);
    assert_eq!(w2.uv_extra.len(), 1);
    assert_eq!(w2.uv_extra[0].len(), 3 * m2.n_faces());
    // uv1 = 0.5 uv0 + (0.25, 0) on this fixture: the relation survives the wedge updates
    for (a, b) in w2.uv0.iter().zip(&w2.uv_extra[0]) {
        assert!((0.5 * a[0] + 0.25 - b[0]).abs() < 1e-4 && (0.5 * a[1] - b[1]).abs() < 1e-4, "{a:?} {b:?}");
    }
}

#[test]
fn w1_obj_mtl_statements_are_carried_and_mapped_to_glb() {
    let d = test_dir("obj");
    let ind = d.join("in");
    std::fs::create_dir_all(ind.join("tex")).unwrap();
    std::fs::write(ind.join("tex/my tex.png"), PNG).unwrap();
    std::fs::write(ind.join("tex/e.png"), PNG2).unwrap();
    std::fs::write(
        ind.join("m.mtl"),
        "# lib\nnewmtl red\nKd 1 0 0\nKs 0.5 0.5 0.5\nNs 20\nd 0.5\nPr 0.7\nPm 0.1\nmap_Kd -s 1 1 1 tex/my tex.png\nmap_Ke tex/e.png\nmap_Bump -bm 0.3 tex/e.png\n",
    )
    .unwrap();
    std::fs::write(
        ind.join("in.obj"),
        "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl red\nf 1/1 2/2 3/3\nf 1/1 3/3 4/4\n",
    )
    .unwrap();
    std::fs::write(d.join("pass.json"), r#"{"recipe":1,"id":"pass","steps":[{"do":"save","path":"out.obj"},{"do":"save","path":"out.glb"}]}"#).unwrap();
    let out = d.join("o");
    let r = run_cli(&["run", d.join("pass.json").to_str().unwrap(), ind.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let mtl = std::fs::read_to_string(out.join("out.mtl")).unwrap();
    for want in ["newmtl red", "Kd 1 0 0", "Ks 0.5 0.5 0.5", "Ns 20", "d 0.5", "Pr 0.7", "Pm 0.1", "map_Kd -s 1 1 1 ../in/tex/my tex.png", "map_Ke ../in/tex/e.png", "map_Bump -bm 0.3 ../in/tex/e.png"] {
        assert!(mtl.lines().any(|l| l == want), "{want:?} missing from\n{mtl}");
    }
    let (oj, ob) = read_glb(&out.join("out.glb"));
    let m0 = &oj["materials"][0];
    assert_eq!(m0["name"], "red");
    assert_eq!(m0["pbrMetallicRoughness"]["baseColorFactor"], json!([1.0, 0.0, 0.0, 0.5]));
    assert_eq!(m0["alphaMode"], "BLEND");
    assert!((m0["pbrMetallicRoughness"]["roughnessFactor"].as_f64().unwrap() - 0.7).abs() < 1e-9);
    let bt = m0["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64().unwrap() as usize;
    let img = oj["textures"][bt]["source"].as_u64().unwrap() as usize;
    assert_eq!(oj["images"][img]["mimeType"], "image/png");
    let bv = oj["images"][img]["bufferView"].as_u64().unwrap() as usize;
    let off = oj["bufferViews"][bv]["byteOffset"].as_u64().unwrap() as usize;
    let len = oj["bufferViews"][bv]["byteLength"].as_u64().unwrap() as usize;
    assert_eq!(&ob[off..off + len], PNG);
    // FYM-A10 (GLM-R11 weak test 5): emissiveTexture resolves to the map_Ke image (PNG2), not the base-colour one
    let et = m0["emissiveTexture"]["index"].as_u64().unwrap() as usize;
    let eimg = oj["textures"][et]["source"].as_u64().unwrap() as usize;
    let ebv = oj["images"][eimg]["bufferView"].as_u64().unwrap() as usize;
    let eoff = oj["bufferViews"][ebv]["byteOffset"].as_u64().unwrap() as usize;
    let elen = oj["bufferViews"][ebv]["byteLength"].as_u64().unwrap() as usize;
    assert_eq!(&ob[eoff..eoff + elen], PNG2);
    assert_ne!(PNG, PNG2);
    fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    let j: Value = serde_json::from_slice(&r.stdout).unwrap();
    assert!(j["notes"].to_string().contains("map_Bump"), "{}", j["notes"]);
}

/// FYM-A10 (GLM-R11 F1 / F5): an OBJ `.mtl` texture operand that leaves the OBJ's directory is refused (exit 2, one
/// line, nothing written, inputs unchanged) for `--embed-images` (default) and `--link-images`, for every texture keyword.
#[test]
fn a10_obj_mtl_texture_operands_that_leave_the_directory_are_refused() {
    let long = format!("{}.png", "a".repeat(4096));
    // (tag, mtl texture statement, expected error fragment, plant a symlink link.png -> ../secret.png)
    let cases: Vec<(&str, String, &str, bool)> = vec![
        ("dotdot", "map_Kd ../secret.png".into(), "'..' component", false),
        ("dotdot_deep", "map_Kd ../../outside/secret.png".into(), "'..' component", false),
        ("dotdot_inside", "map_Kd tex/../../secret.png".into(), "'..' component", false),
        ("dotdot_backslash", "map_Kd ..\\secret.png".into(), "'..' component", false),
        ("absolute", "map_Kd /etc/hostname".into(), "absolute path", false),
        ("unc", "map_Kd //host/share/x.png".into(), "UNC", false),
        ("unc_backslash", "map_Kd \\\\host\\share\\x.png".into(), "UNC", false),
        ("drive", "map_Kd C:/x.png".into(), "Windows drive", false),
        ("symlink", "map_Kd link.png".into(), "through a symlink", true),
        ("options_before_name", "map_Kd -s 1 1 1 ../secret.png".into(), "'..' component", false),
        ("map_ke", "map_Ke ../secret.png".into(), "'..' component", false),
        ("map_bump_unmapped", "map_Bump -bm 0.3 ../secret.png".into(), "'..' component", false),
        ("bump_keyword", "bump ../secret.png".into(), "'..' component", false),
        ("norm_keyword", "norm /etc/hostname".into(), "absolute path", false),
        ("long_name", format!("map_Kd ../{long}"), "'..' component", false),
    ];
    for save_args in [&[][..], &["--link-images"][..]] {
        for (tag, stmt, want, link) in &cases {
            let d = test_dir(&format!("a10_obj_{tag}_{}", save_args.len()));
            std::fs::write(d.join("secret.png"), PNG2).unwrap();
            let ind = d.join("in");
            std::fs::create_dir_all(&ind).unwrap();
            if *link {
                std::os::unix::fs::symlink(d.join("secret.png"), ind.join("link.png")).unwrap();
            }
            std::fs::write(ind.join("m.mtl"), format!("newmtl red\nKd 1 0 0\n{stmt}\n")).unwrap();
            std::fs::write(
                ind.join("in.obj"),
                "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nusemtl red\nf 1/1 2/2 3/3\n",
            )
            .unwrap();
            let rec = pass_recipe(&d, "out.glb");
            let out = d.join("o");
            let before = sha_all(&d);
            let inp = ind.join("in.obj");
            let mut args = vec!["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"];
            args.extend_from_slice(save_args);
            let r = run_cli(&args);
            let e = String::from_utf8_lossy(&r.stderr);
            assert_eq!(r.status.code(), Some(2), "{tag} {save_args:?}: {e}");
            assert!(e.contains(want), "{tag} {save_args:?}: want {want:?} in {e}");
            assert_eq!(e.trim_end().lines().count(), 1, "{tag}: one-line error: {e}");
            assert!(!out.exists(), "{tag}: nothing written");
            assert_eq!(before, sha_all(&d), "{tag}: no file changed or appeared");
        }
    }
}

/// A texture operand that stays inside the directory (also via a symlink that stays inside, and a missing file with
/// `--link-images`) is still accepted: the check is not a blanket refusal.
#[test]
fn a10_obj_mtl_texture_operands_inside_the_directory_still_work() {
    let d = test_dir("a10_obj_ok");
    let ind = d.join("in");
    std::fs::create_dir_all(ind.join("tex")).unwrap();
    std::fs::write(ind.join("tex/a.png"), PNG).unwrap();
    std::os::unix::fs::symlink(ind.join("tex/a.png"), ind.join("inner.png")).unwrap();
    std::fs::write(ind.join("m.mtl"), "newmtl red\nKd 1 0 0\nmap_Kd -s 1 1 1 inner.png\nmap_Ke tex\\a.png\n").unwrap();
    std::fs::write(ind.join("in.obj"), "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nusemtl red\nf 1/1 2/2 3/3\n").unwrap();
    let rec = pass_recipe(&d, "out.glb");
    let out = d.join("o");
    let r = run_cli(&["run", rec.to_str().unwrap(), ind.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
}

/// FYM-E1 (AUD2 finding E1): the a10 scenario with the input directory reached through a symlinked ANCESTOR (as when
/// `CARGO_TARGET_DIR` or TMPDIR is a symlink): an absolute symlink target spelled through that alias stays inside and
/// is accepted; one spelled through the same alias that leaves the directory is still refused, nothing written.
#[test]
fn e1_obj_mtl_absolute_symlink_target_through_a_symlinked_ancestor_is_accepted_inside_and_refused_outside() {
    let top = test_dir("e1_alias");
    let real = top.join("real");
    std::fs::create_dir_all(real.join("in/tex")).unwrap();
    std::fs::create_dir_all(real.join("outside")).unwrap();
    std::os::unix::fs::symlink(&real, top.join("alias")).unwrap();
    let d = top.join("alias"); // every path below is spelled through the symlinked ancestor
    let ind = d.join("in");
    std::fs::write(ind.join("tex/a.png"), PNG).unwrap();
    std::fs::write(d.join("outside/secret.png"), PNG2).unwrap();
    std::os::unix::fs::symlink(ind.join("tex/a.png"), ind.join("inner.png")).unwrap();
    std::os::unix::fs::symlink(d.join("outside/secret.png"), ind.join("out.png")).unwrap();
    std::fs::write(ind.join("in.obj"), "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nusemtl red\nf 1/1 2/2 3/3\n").unwrap();
    let rec = pass_recipe(&d, "out.glb");
    for (tex, ok) in [("inner.png", true), ("out.png", false)] {
        std::fs::write(ind.join("m.mtl"), format!("newmtl red\nKd 1 0 0\nmap_Kd -s 1 1 1 {tex}\n")).unwrap();
        let out = d.join(format!("o_{ok}"));
        let r = run_cli(&["run", rec.to_str().unwrap(), ind.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
        let err = String::from_utf8_lossy(&r.stderr);
        if ok {
            assert!(r.status.success(), "{tex}: {err}");
            assert!(out.join("out.glb").is_file(), "{tex}");
        } else {
            assert!(!r.status.success(), "{tex} must be refused");
            assert!(err.contains("outside the directory"), "{tex}: {err}");
            assert!(!out.join("out.glb").exists(), "{tex}: nothing written");
        }
    }
}

/// FYM-E1v: two escapes uncovered while validating FYM-E1:
/// 1. An absolute symlink target spelled through a symlinked ancestor that bounces outside `in/` and back inside
///    (`alias/in/outdir/back/tex/a.png`, where `outdir -> outside` and `outside/back -> in`) must be refused.
/// 2. A symlink target (relative or via the alias) with `no_such_dir/..` before an existing outside-pointing symlink
///    (`no_such_dir/../out.png`) must not mask `out.png` behind `NotFound` or embed `outside/secret.png` into `out.glb`.
#[test]
fn e1v_obj_mtl_alias_bounce_and_missing_parent_mask_escapes_are_refused() {
    let top = test_dir("e1v_escapes");
    let real = top.join("real");
    std::fs::create_dir_all(real.join("in/tex")).unwrap();
    std::fs::create_dir_all(real.join("outside")).unwrap();
    std::os::unix::fs::symlink(&real, top.join("alias")).unwrap();
    let d = top.join("alias");
    let ind_real = real.join("in");
    let ind_alias = d.join("in");
    std::fs::write(ind_real.join("tex/a.png"), PNG).unwrap();
    std::fs::write(real.join("outside/secret.png"), PNG2).unwrap();
    std::os::unix::fs::symlink(d.join("outside/secret.png"), ind_real.join("out.png")).unwrap();
    std::os::unix::fs::symlink(d.join("outside"), ind_real.join("outdir")).unwrap();
    std::os::unix::fs::symlink(d.join("in"), real.join("outside/back")).unwrap();
    std::os::unix::fs::symlink(d.join("in/outdir/back/tex/a.png"), ind_real.join("bounce_alias.png")).unwrap();
    std::os::unix::fs::symlink(Path::new("no_such_dir/../out.png"), ind_real.join("mask_rel.png")).unwrap();
    std::os::unix::fs::symlink(d.join("in/no_such_dir/../out.png"), ind_real.join("mask_alias.png")).unwrap();
    std::fs::write(
        ind_real.join("in.obj"),
        "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nusemtl red\nf 1/1 2/2 3/3\n",
    )
    .unwrap();
    let rec = pass_recipe(&top, "out.glb");
    for (mode, ind) in [("plain", &ind_real), ("alias", &ind_alias)] {
        for tex in ["bounce_alias.png", "mask_rel.png", "mask_alias.png"] {
            std::fs::write(ind.join("m.mtl"), format!("newmtl red\nKd 1 0 0\nmap_Kd {tex}\n")).unwrap();
            let out = top.join(format!("o_{mode}_{tex}"));
            let r = run_cli(&[
                "run",
                rec.to_str().unwrap(),
                ind.join("in.obj").to_str().unwrap(),
                "-o",
                out.to_str().unwrap(),
                "--attributes",
            ]);
            let err = String::from_utf8_lossy(&r.stderr);
            assert_eq!(r.status.code(), Some(2), "{mode}/{tex}: {err}");
            assert_eq!(err.trim_end().lines().count(), 1, "{mode}/{tex} one-line stderr: {err}");
            assert!(err.contains("outside the directory"), "{mode}/{tex}: {err}");
            assert!(!out.exists(), "{mode}/{tex}: nothing written");
        }
    }
}

#[test]
fn w1_uv_set_on_some_primitives_is_kept_only_when_the_others_never_sample_it() {
    let d = test_dir("partial");
    // primitive 1 (material "body") lacks TEXCOORD_1; body samples TEXCOORD_1 through KHR_texture_transform: dropped
    let inp = write_fixture(&d.join("a"), &|j| {
        j["meshes"][0]["primitives"][1]["attributes"].as_object_mut().unwrap().remove("TEXCOORD_1");
    });
    let (m, w) = fymesher_core::attrs::load_gltf_attrs(&inp).unwrap();
    assert!(w.uv_extra.is_empty(), "{:?}", w.notes);
    assert!(w.notes.iter().any(|n| n.contains("TEXCOORD_1 dropped")), "{:?}", w.notes);
    assert_eq!(w.uv0.len(), 3 * m.n_faces());
    // same, but body samples TEXCOORD_0 only: kept, (0, 0) on body's faces, noted
    let inp = write_fixture(&d.join("b"), &|j| {
        j["meshes"][0]["primitives"][1]["attributes"].as_object_mut().unwrap().remove("TEXCOORD_1");
        j["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"]["KHR_texture_transform"]["texCoord"] = 0.into();
    });
    let (m, w) = fymesher_core::attrs::load_gltf_attrs(&inp).unwrap();
    assert_eq!(w.uv_extra.len(), 1, "{:?}", w.notes);
    assert_eq!(w.uv_extra[0].len(), 3 * m.n_faces());
    assert!(w.uv_extra[0][60..].iter().all(|u| *u == [0.0, 0.0]), "faces 20.. are body's");
    assert!(w.notes.iter().any(|n| n.contains("TEXCOORD_1 carried with (0, 0) on the 30 of 50 faces")), "{:?}", w.notes);
}

#[test]
fn w1v_oq1_glb_embeds_by_default_and_link_images_refuses_dotdot() {
    let d = test_dir("oq1");
    let ind = d.join("in");
    let inp = write_fixture(&ind, &|_| {});
    let before = sha_all(&ind);
    let rec = pass_recipe(&d, "out.glb");

    // 1. Default `.glb` output outside `in/` embeds external images so fymesher can reload its own output.
    let out_ext = d.join("sibling_out");
    let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out_ext.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (oj, ob) = read_glb(&out_ext.join("out.glb"));
    for im in oj["images"].as_array().unwrap() {
        assert!(im.get("uri").is_none(), "default GLB must embed external images: {im}");
        let bv = im["bufferView"].as_u64().unwrap() as usize;
        let off = oj["bufferViews"][bv]["byteOffset"].as_u64().unwrap() as usize;
        let len = oj["bufferViews"][bv]["byteLength"].as_u64().unwrap() as usize;
        assert!(off + len <= ob.len());
    }
    let (m_re, w_re) = fymesher_core::attrs::load_gltf_attrs(&out_ext.join("out.glb"))
        .expect("fymesher must be able to reload its own default GLB output written outside input dir");
    assert_eq!((m_re.n_faces(), w_re.materials.len(), w_re.uv_extra.len()), (50, 2, 1));

    // 2. `--link-images` outside `in/` would require `..` in the rewritten URI: refused exit 2, one line, nothing written.
    let out_link_bad = d.join("bad_link_out");
    let r_bad = run_cli(&[
        "run",
        rec.to_str().unwrap(),
        inp.to_str().unwrap(),
        "-o",
        out_link_bad.to_str().unwrap(),
        "--attributes",
        "--link-images",
    ]);
    let err_bad = String::from_utf8_lossy(&r_bad.stderr);
    assert_eq!(r_bad.status.code(), Some(2), "{err_bad}");
    assert_eq!(err_bad.trim_end().lines().count(), 1, "{err_bad}");
    assert!(err_bad.contains("--link-images") && err_bad.contains(".."), "{err_bad}");
    assert!(!out_link_bad.exists(), "refused --link-images must not create output dir");

    // 3. `--link-images` in an ancestor or same directory needs no `..`: succeeds and reloads cleanly.
    let r_anc = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", d.to_str().unwrap(), "--attributes", "--link-images"]);
    assert!(r_anc.status.success(), "{}", String::from_utf8_lossy(&r_anc.stderr));
    let (oj_anc, _) = read_glb(&d.join("out.glb"));
    let uris: Vec<&str> = oj_anc["images"].as_array().unwrap().iter().filter_map(|i| i["uri"].as_str()).collect();
    assert_eq!(uris, ["in/tex%20dir/t%201.png"]);
    fymesher_core::attrs::load_gltf_attrs(&d.join("out.glb")).expect("linked GLB without '..' must reload");

    // 4. `--embed-images` and `--link-images` together conflict (exit 2, one line).
    let out_conf = d.join("conf_out");
    let r_conf = run_cli(&[
        "run",
        rec.to_str().unwrap(),
        inp.to_str().unwrap(),
        "-o",
        out_conf.to_str().unwrap(),
        "--attributes",
        "--embed-images",
        "--link-images",
    ]);
    assert_eq!(r_conf.status.code(), Some(2));
    assert!(!out_conf.exists());
    assert_eq!(sha_all(&ind), before);
}

#[test]
fn w1v_oq2_passthrough_extensions_required_loads_filters_and_webp_without_fallback_source() {
    let d = test_dir("oq2");
    let ind = d.join("in");
    let inp = write_fixture(&ind, &|j| {
        j["extensionsUsed"] = json!(["KHR_texture_transform", "KHR_materials_sheen", "KHR_materials_clearcoat", "EXT_texture_webp"]);
        j["extensionsRequired"] = json!(["KHR_texture_transform", "KHR_materials_sheen", "KHR_materials_clearcoat", "EXT_texture_webp"]);
        // Unused material 1 uses KHR_materials_clearcoat (should be filtered out of extensionsRequired).
        j["materials"][1]["extensions"] = json!({"KHR_materials_clearcoat": {"clearcoatFactor": 1.0}});
        // Texture 2 omits fallback top-level `source` (just like TRELLIS.2 EXT_texture_webp outputs).
        j["textures"][2].as_object_mut().unwrap().remove("source");
    });
    let rec = pass_recipe(&d, "out.glb");
    let out = d.join("o");
    let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (oj, _) = read_glb(&out.join("out.glb"));
    assert_eq!(oj["extensionsUsed"], json!(["KHR_texture_transform", "KHR_materials_sheen", "EXT_texture_webp"]));
    assert_eq!(oj["extensionsRequired"], json!(["KHR_texture_transform", "KHR_materials_sheen", "EXT_texture_webp"]));
    // The WebP-only texture keeps no fake fallback `source`.
    let webp_tex = oj["textures"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t.get("extensions").is_some())
        .unwrap();
    assert!(webp_tex.get("source").is_none(), "must not fabricate fallback source: {webp_tex}");
    assert!(webp_tex["extensions"]["EXT_texture_webp"]["source"].is_u64());
    // Output GLB with passthrough extensionsRequired reloads in fymesher too.
    let (m, w) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!((m.n_faces(), w.materials.len()), (50, 2));
}

#[test]
fn w1v_hostile_ten_extra_cases_and_not_done_refusals() {
    let d = test_dir("hostile10");
    // Plant an outside file so `..` checks cannot pass by accident via NotFound.
    std::fs::write(d.join("outside.png"), PNG).unwrap();

    // Cases 1..8: loader / material / container refusals (exit 2, one-line error, nothing written, inputs untouched).
    let long_4k = format!("{}.png", "x".repeat(4096));
    type Mutate = Box<dyn Fn(&mut Value)>;
    let cases: Vec<(&str, Mutate, &str)> = vec![
        ("1a_uri_pct_slash_dotdot", Box::new(|j| j["images"][1]["uri"] = "..%2Foutside.png".into()), "'..' component"),
        ("1b_uri_pct_slash_root", Box::new(|j| j["images"][1]["uri"] = "%2Fetc%2Fhostname".into()), "absolute path"),
        ("2_uri_nul", Box::new(|j| j["images"][1]["uri"] = "tex%00.png".into()), "contains a NUL"),
        ("3a_uri_win_drive_raw", Box::new(|j| j["images"][1]["uri"] = "C:/dir/x.png".into()), "scheme not supported|Windows drive"),
        ("3b_uri_win_drive_pct", Box::new(|j| j["images"][1]["uri"] = "C%3A/dir/x.png".into()), "Windows drive"),
        ("4a_uri_unc_backslash", Box::new(|j| j["images"][1]["uri"] = "\\\\server\\share\\x.png".into()), "UNC|backslash"),
        ("4b_uri_unc_pct_backslash", Box::new(|j| j["images"][1]["uri"] = "%5C%5Cserver%5Cshare%5Cx.png".into()), "UNC|backslash"),
        ("4c_uri_unc_doubleslash", Box::new(|j| j["images"][1]["uri"] = "//server/share/x.png".into()), "UNC|absolute"),
        ("5_uri_4kb_name", Box::new(move |j| j["images"][1]["uri"] = long_4k.clone().into()), "image 1"),
        (
            "6a_img_bv_self_json_overlap",
            Box::new(|j| {
                j["buffers"][0]["uri"] = "in.glb".into();
                j["bufferViews"][5] = json!({"buffer": 0, "byteOffset": 20, "byteLength": 64});
            }),
            "container file itself|outside buffer",
        ),
        (
            "6b_img_bv_neg_offset",
            Box::new(|j| j["bufferViews"][5]["byteOffset"] = json!(-64)),
            "invalid JSON|not an index",
        ),
        (
            "7a_ext_req_unknown",
            Box::new(|j| {
                j["extensionsUsed"] = json!(["VENDOR_unknown_ext"]);
                j["extensionsRequired"] = json!(["VENDOR_unknown_ext"]);
            }),
            "Unsupported extension",
        ),
        (
            "7b_ext_req_not_in_used",
            Box::new(|j| {
                j["extensionsUsed"] = json!([]);
                j["extensionsRequired"] = json!(["KHR_texture_transform"]);
            }),
            "not in extensionsUsed",
        ),
        (
            "8a_mat_ext_tex_neg1",
            Box::new(|j| j["materials"][2]["extensions"]["KHR_materials_sheen"]["sheenColorTexture"]["index"] = json!(-1)),
            "names texture -1",
        ),
        (
            "8b_mat_ext_tex_2p32",
            Box::new(|j| j["materials"][2]["extensions"]["KHR_materials_sheen"]["sheenColorTexture"]["index"] = json!(1u64 << 32)),
            "names texture 4294967296",
        ),
        (
            "8c_mat_core_tex_neg1",
            Box::new(|j| j["materials"][0]["normalTexture"]["index"] = json!(-1)),
            "invalid JSON|names texture -1",
        ),
        (
            "8d_mat_core_tex_2p32",
            Box::new(|j| j["materials"][0]["normalTexture"]["index"] = json!(1u64 << 32)),
            "invalid JSON|names texture 4294967296",
        ),
    ];
    for (tag, mutate, want) in cases {
        let sub = d.join(tag);
        let ind = sub.join("in");
        let inp = write_fixture(&ind, &*mutate);
        let before = sha_all(&ind);
        let rec = pass_recipe(&sub, "out.glb");
        let out = sub.join("o");
        let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
        let e = String::from_utf8_lossy(&r.stderr);
        assert_eq!(r.status.code(), Some(2), "{tag}: {e}");
        assert_eq!(e.trim_end().lines().count(), 1, "{tag}: must be one-line error: {e}");
        assert!(want.split('|').any(|w| e.contains(w)), "{tag}: want {want:?} in {e:?}");
        assert!(!out.exists(), "{tag}: nothing written");
        assert_eq!(sha_all(&ind), before, "{tag}: input changed");
    }

    // Case 6c: raw GLB container where JSON chunk length overlaps the BIN chunk (where image bufferView lives).
    {
        let sub = d.join("6c_glb_chunk_overlap");
        let ind = sub.join("in");
        let inp = write_fixture(&ind, &|_| {});
        let mut raw = std::fs::read(&inp).unwrap();
        let jlen = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        raw[12..16].copy_from_slice(&(jlen + 16).to_le_bytes());
        std::fs::write(&inp, &raw).unwrap();
        let before = sha_all(&ind);
        let rec = pass_recipe(&sub, "out.glb");
        let out = sub.join("o");
        let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
        let e = String::from_utf8_lossy(&r.stderr);
        assert_eq!(r.status.code(), Some(2), "{e}");
        assert_eq!(e.trim_end().lines().count(), 1, "{e}");
        assert!(!out.exists());
        assert_eq!(sha_all(&ind), before);
    }

    // Case 9: two images with the SAME file name in DIFFERENT directories (`a/same.png` vs `b/same.png`) with
    // `--link-images` (`--embed-images` off) and with default embedding: zero collision, distinct bytes preserved.
    {
        let sub = d.join("9_same_name_diff_dirs");
        let ind = sub.join("in");
        let inp = write_fixture(&ind, &|j| {
            j["images"] = json!([
                {"uri": "dir_a/same.png", "name": "img_a"},
                {"uri": "dir_b/same.png", "name": "img_b"}
            ]);
        });
        std::fs::create_dir_all(ind.join("dir_a")).unwrap();
        std::fs::create_dir_all(ind.join("dir_b")).unwrap();
        std::fs::write(ind.join("dir_a/same.png"), PNG).unwrap();
        std::fs::write(ind.join("dir_b/same.png"), PNG2).unwrap();
        let before = sha_all(&ind);
        let rec = pass_recipe(&sub, "out.glb");

        // With `--link-images` inside `in/`: keeps distinct relative subpaths, no collision.
        let r_link = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", ind.to_str().unwrap(), "--attributes", "--link-images"]);
        assert!(r_link.status.success(), "{}", String::from_utf8_lossy(&r_link.stderr));
        let (oj_l, _) = read_glb(&ind.join("out.glb"));
        let mut uris: Vec<&str> = oj_l["images"].as_array().unwrap().iter().map(|i| i["uri"].as_str().unwrap()).collect();
        uris.sort();
        assert_eq!(uris, ["dir_a/same.png", "dir_b/same.png"]);
        for (p, b) in &before {
            assert_eq!(&std::fs::read(p).unwrap(), b);
        }

        // With default embedding outside `in/`: embeds both distinct byte payloads, no collision.
        let out_emb = sub.join("o_emb");
        let r_emb = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out_emb.to_str().unwrap(), "--attributes"]);
        assert!(r_emb.status.success(), "{}", String::from_utf8_lossy(&r_emb.stderr));
        let (oj_e, ob_e) = read_glb(&out_emb.join("out.glb"));
        let mut payloads: Vec<Vec<u8>> = oj_e["images"]
            .as_array()
            .unwrap()
            .iter()
            .map(|im| {
                let bv = im["bufferView"].as_u64().unwrap() as usize;
                let off = oj_e["bufferViews"][bv]["byteOffset"].as_u64().unwrap() as usize;
                let len = oj_e["bufferViews"][bv]["byteLength"].as_u64().unwrap() as usize;
                ob_e[off..off + len].to_vec()
            })
            .collect();
        payloads.sort();
        let mut want = vec![PNG.to_vec(), PNG2.to_vec()];
        want.sort();
        assert_eq!(payloads, want);
    }

    // Case 10: output directory on a read-only path -> exit 2, one-line error, inputs untouched.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let sub = d.join("10_readonly_out");
        let ind = sub.join("in");
        let inp = write_fixture(&ind, &|_| {});
        let before = sha_all(&ind);
        let rec = pass_recipe(&sub, "out.glb");
        let ro = sub.join("ro");
        std::fs::create_dir_all(&ro).unwrap();
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).unwrap();
        // Probe whether effective user honors 0o555 (non-root always does).
        let honors_ro = std::fs::File::create(ro.join("probe")).is_err();
        if honors_ro {
            let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", ro.join("sub").to_str().unwrap(), "--attributes"]);
            let e = String::from_utf8_lossy(&r.stderr);
            assert_eq!(r.status.code(), Some(2), "{e}");
            assert_eq!(e.trim_end().lines().count(), 1, "{e}");
            assert!(!ro.join("sub").exists());
            assert_eq!(sha_all(&ind), before);
        }
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    // Item 7 NOT DONE checks: `--save out.gltf` exits 2 one-line and `--tangents keep` exits 2 (clap unknown flag); neither writes anything.
    {
        let sub = d.join("not_done");
        let ind = sub.join("in");
        let inp = write_fixture(&ind, &|_| {});
        let rec_gltf = pass_recipe(&sub, "out.gltf");
        let out_g = sub.join("og");
        let rg = run_cli(&["run", rec_gltf.to_str().unwrap(), inp.to_str().unwrap(), "-o", out_g.to_str().unwrap(), "--attributes"]);
        let eg = String::from_utf8_lossy(&rg.stderr);
        assert_eq!(rg.status.code(), Some(2), "{eg}");
        assert_eq!(eg.trim_end().lines().count(), 1, "{eg}");
        assert!(eg.contains("gltf") && eg.contains(".obj, .glb"), "{eg}");
        assert!(!out_g.exists());

        let rec_glb = pass_recipe(&sub, "out.glb");
        let out_t = sub.join("ot");
        let rt = run_cli(&[
            "run",
            rec_glb.to_str().unwrap(),
            inp.to_str().unwrap(),
            "-o",
            out_t.to_str().unwrap(),
            "--attributes",
            "--tangents",
            "keep",
        ]);
        let et = String::from_utf8_lossy(&rt.stderr);
        assert_eq!(rt.status.code(), Some(2), "{et}");
        assert!(et.contains("unexpected argument '--tangents'"), "{et}");
        assert!(!out_t.exists());
    }
}

#[test]
fn w1v_partial_uv_three_synthetic_cases_including_prefix_contiguity() {
    let d = test_dir("partial3");
    // Case 1: Prim 0 carries UV0+UV1 (cloth samples UV1), Prim 1 lacks UV1 (body samples UV0 only) -> UV1 kept with (0,0).
    let p1 = write_fixture(&d.join("c1"), &|j| {
        j["meshes"][0]["primitives"][1]["attributes"].as_object_mut().unwrap().remove("TEXCOORD_1");
        j["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"]["KHR_texture_transform"]["texCoord"] = 0.into();
    });
    let (_, w1) = fymesher_core::attrs::load_gltf_attrs(&p1).unwrap();
    assert_eq!(w1.uv_extra.len(), 1);
    assert!(w1.uv_extra[0][60..].iter().all(|u| *u == [0.0, 0.0]));

    // Case 2: Prim 1 lacks UV1, AND Prim 1's material (body) samples UV1 -> MUST NOT fabricate (0,0); UV1 dropped.
    let p2 = write_fixture(&d.join("c2"), &|j| {
        j["meshes"][0]["primitives"][1]["attributes"].as_object_mut().unwrap().remove("TEXCOORD_1");
    });
    let (_, w2) = fymesher_core::attrs::load_gltf_attrs(&p2).unwrap();
    assert!(w2.uv_extra.is_empty(), "must not fabricate (0,0) when lacking face's material samples set: {:?}", w2.notes);
    assert!(w2.notes.iter().any(|n| n.contains("TEXCOORD_1 dropped")), "{:?}", w2.notes);

    // Case 3 (contiguity defect): Prim 1 is completely untextured (no UV0, no UV1, material has NO textures), while
    // Prim 0 carries UV0+UV1 and its material samples ONLY UV1 (`texCoord: 1`, no texture on `texCoord: 0`). Keeping
    // UV1 requires keeping UV0 as the contiguous prefix!
    let p3 = write_fixture(&d.join("c3"), &|j| {
        let a1 = j["meshes"][0]["primitives"][1]["attributes"].as_object_mut().unwrap();
        a1.remove("TEXCOORD_0");
        a1.remove("TEXCOORD_1");
        // Material 0 (Prim 1) is untextured; Material 2 (Prim 0) samples ONLY TEXCOORD_1.
        j["materials"][0] = json!({"name": "plain_glass", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.9, 1.0, 0.3]}});
    });
    let (m3, w3) = fymesher_core::attrs::load_gltf_attrs(&p3).unwrap();
    assert_eq!(w3.uv0.len(), 3 * m3.n_faces(), "UV0 prefix must be kept to support sampled UV1: {:?}", w3.notes);
    assert_eq!(w3.uv_extra.len(), 1, "sampled UV1 must be kept: {:?}", w3.notes);
    assert_eq!(w3.uv_extra[0].len(), 3 * m3.n_faces());
    assert!(w3.uv0[60..].iter().all(|u| *u == [0.0, 0.0]));
    assert!(w3.uv_extra[0][60..].iter().all(|u| *u == [0.0, 0.0]));
}

#[test]
fn w1v_dead_material_dropped_by_clean_leaves_no_unreferenced_material_or_bufferview() {
    let d = test_dir("dead_mat");
    let ind = d.join("in");
    // Collapse all vertices of primitive 0 (material 2, "cloth" + KHR_materials_sheen + image 1) to one point so
    // `clean.t210` weld drops all faces of material 2 while keeping primitive 1 (material 0, "body" + image 0/1).
    // Give material 0 ONLY texture 0 (image 0, embedded) and no extensions so dropping material 2 must drop
    // KHR_materials_sheen, KHR_texture_transform, EXT_texture_webp, and image 1!
    let inp = write_fixture(&ind, &|j| {
        // Make primitive 0 indices degenerate ([0, 0, 0]) so clean weld drops all faces of primitive 0 (material 2).
        j["accessors"][3]["count"] = 3.into();
        j["materials"][0] = json!({
            "name": "body",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}
        });
    });
    let (mut js, mut bin) = read_glb(&inp);
    let via_bv = js["accessors"][3]["bufferView"].as_u64().unwrap() as usize;
    let via_off = js["bufferViews"][via_bv]["byteOffset"].as_u64().unwrap() as usize;
    for b in &mut bin[via_off..via_off + 12] {
        *b = 0;
    }
    js["bufferViews"][via_bv]["byteLength"] = 12.into();
    std::fs::write(&inp, glb_bytes(&js, &bin)).unwrap();

    let rec = d.join("clean.json");
    std::fs::write(
        &rec,
        r#"{"recipe":1,"id":"c","load":{"weld":{"mode":"raw"}},"steps":[
            {"do":"run","id":"c","module":"clean.t210","params":{"weld":1e-7,"min_escapes":0,"strip":false,"strip_after_seal":false,"seal":false,"passes":1}},
            {"do":"save","path":"out.glb"}]}"#,
    )
    .unwrap();
    let out = d.join("o");
    let r = run_cli(&["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (oj, _) = read_glb(&out.join("out.glb"));
    assert_eq!(oj["materials"].as_array().unwrap().len(), 1, "dead material must be omitted: {}", oj["materials"]);
    assert_eq!(oj["materials"][0]["name"], "body");
    assert_eq!(oj["textures"].as_array().unwrap().len(), 1);
    assert_eq!(oj["images"].as_array().unwrap().len(), 1);
    assert!(oj.get("extensionsUsed").is_none(), "dead material's extensions must not remain: {oj}");

    // Every bufferView in out.glb must be referenced by at least one accessor or image.
    let mut ref_bvs = std::collections::BTreeSet::new();
    for acc in oj["accessors"].as_array().unwrap() {
        if let Some(bv) = acc["bufferView"].as_u64() {
            ref_bvs.insert(bv as usize);
        }
    }
    for im in oj["images"].as_array().unwrap() {
        if let Some(bv) = im["bufferView"].as_u64() {
            ref_bvs.insert(bv as usize);
        }
    }
    assert_eq!(ref_bvs.len(), oj["bufferViews"].as_array().unwrap().len(), "unreferenced bufferView left behind");
}

/// Valid 2x2 RGBA PNG (75 bytes) embedded in the FYM-I7 synthetic textured ring-cone fixture.
const PNG_2X2: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x06, 0x00, 0x00, 0x00, 0x72, 0xb6, 0x0d, 0x24, 0x00, 0x00, 0x00, 0x12, 0x49,
    0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0xf8, 0xcf, 0xc0, 0xf0, 0x1f, 0x0c, 0x81, 0x34, 0x18, 0x00, 0x00, 0x49, 0xc8,
    0x09, 0xf7, 0x03, 0xd9, 0x64, 0xf1, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

/// FYM-I7 combination test: E1 ring-cone fixture (`nr=30, ns=48, lock_ring=3`) with a PBR material and an embedded
/// 2x2 PNG. Asserts (a) stall_guard stops early at `error_bound` above the unguarded face count with stderr notice,
/// (b) the output GLB carries the material, texture, sampler and exact 2x2 PNG bytes with 0 unreferenced bufferViews,
/// and (c) the CLI JSON report holds both lanes' keys.
#[test]
fn i7_stall_guard_and_material_passthrough_combined() {
    let d = test_dir("i7_combo");
    let (nr, ns, lock_ring) = (30usize, 48usize, 3usize);
    let mut base_pos = vec![[0.0f32, 0.0, 2.0]];
    let mut base_uv = vec![[0.5f32, 0.5]];
    for r in 1..=nr {
        let t = r as f64 / nr as f64;
        for s in 0..ns {
            let a = 2.0 * std::f64::consts::PI * s as f64 / ns as f64;
            base_pos.push([(t * a.cos()) as f32, (t * a.sin()) as f32, (2.0 * (1.0 - t)) as f32]);
            base_uv.push([(0.5 + 0.45 * t * a.cos()) as f32, (0.5 + 0.45 * t * a.sin()) as f32]);
        }
    }
    base_pos.push([0.0, 0.0, 0.0]);
    base_uv.push([0.5, 0.5]);
    let vid = |r: usize, s: usize| (1 + (r - 1) * ns + (s % ns)) as u32;
    let cb = (base_pos.len() - 1) as u32;

    // Emit unshared corner vertices so ring `lock_ring` carries a clean UV seam (upper chart shifted by +2.0 in u),
    // which `clean.t210` welds geometrically while keeping the UV discontinuity as a locked ring.
    let mut pos = Vec::<f32>::new();
    let mut uv0 = Vec::<f32>::new();
    let mut idx = Vec::<u32>::new();
    let mut push_tri = |tri: [u32; 3], u_off: f32| {
        let base = (pos.len() / 3) as u32;
        for &v in &tri {
            let p = base_pos[v as usize];
            let u = base_uv[v as usize];
            pos.extend_from_slice(&p);
            uv0.extend_from_slice(&[u[0] + u_off, u[1]]);
        }
        idx.extend_from_slice(&[base, base + 1, base + 2]);
    };
    for s in 0..ns {
        push_tri([0, vid(1, s), vid(1, s + 1)], 2.0);
    }
    for r in 1..nr {
        for s in 0..ns {
            // Alternating UV offsets on ring `lock_ring - 1` give every vertex on ring `lock_ring` a degree-3+
            // seam junction so the ring stays locked even under `seam_mode: "slide"`, reproducing E1's locked ring.
            let u_off = if r == lock_ring - 1 {
                4.0 + 2.0 * (s % 2) as f32
            } else if r < lock_ring {
                2.0
            } else {
                0.0
            };
            let (a, b, c, d) = (vid(r, s), vid(r + 1, s), vid(r + 1, s + 1), vid(r, s + 1));
            push_tri([a, b, c], u_off);
            push_tri([a, c, d], u_off);
        }
    }
    for s in 0..ns {
        push_tri([cb, vid(nr, s + 1), vid(nr, s)], 0.0);
    }

    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut push_bv = |bin: &mut Vec<u8>, bytes: &[u8], target: Option<u32>| {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(bytes);
        let mut v = json!({"buffer": 0, "byteOffset": off, "byteLength": bytes.len()});
        if let Some(t) = target {
            v["target"] = t.into();
        }
        views.push(v);
        views.len() - 1
    };
    let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let u32b = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let nv = pos.len() / 3;
    let vp = push_bv(&mut bin, &f32b(&pos), Some(34962));
    let vu = push_bv(&mut bin, &f32b(&uv0), Some(34962));
    let vi = push_bv(&mut bin, &u32b(&idx), Some(34963));
    let vimg = push_bv(&mut bin, PNG_2X2, None);

    let js = json!({
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "accessors": [
            {"bufferView": vp, "componentType": 5126, "count": nv, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 2]},
            {"bufferView": vu, "componentType": 5126, "count": nv, "type": "VEC2"},
            {"bufferView": vi, "componentType": 5125, "count": idx.len(), "type": "SCALAR"}
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": bin.len()}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "images": [{"bufferView": vimg, "mimeType": "image/png", "name": "cone_2x2"}],
        "textures": [{"source": 0, "sampler": 0}],
        "materials": [{
            "name": "cone_mat",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.1,
                "roughnessFactor": 0.7
            }
        }]
    });
    let inp = d.join("ring_cone.glb");
    std::fs::write(&inp, glb_bytes(&js, &bin)).unwrap();

    let rec_on = d.join("rec_on.json");
    let rec_off = d.join("rec_off.json");
    std::fs::write(
        &rec_on,
        r#"{"recipe":1,"id":"i7_on","load":{"weld":{"mode":"raw"}},"steps":[
            {"do":"run","id":"c","module":"clean.t210","params":{"weld":1e-6,"min_escapes":0,"strip":false,"strip_after_seal":false,"seal":false,"passes":1}},
            {"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":40,"attributes":{"seam_mode":"slide"}}},
            {"do":"save","path":"out.glb"}]}"#,
    )
    .unwrap();
    std::fs::write(
        &rec_off,
        r#"{"recipe":1,"id":"i7_off","load":{"weld":{"mode":"raw"}},"steps":[
            {"do":"run","id":"c","module":"clean.t210","params":{"weld":1e-6,"min_escapes":0,"strip":false,"strip_after_seal":false,"seal":false,"passes":1}},
            {"do":"run","id":"d","module":"decimate.qem","params":{"target_faces":40,"stall_guard":false,"attributes":{"seam_mode":"slide"}}},
            {"do":"save","path":"out.glb"}]}"#,
    )
    .unwrap();

    let out_on = d.join("out_on");
    let out_off = d.join("out_off");
    let r_on = run_cli(&["run", rec_on.to_str().unwrap(), inp.to_str().unwrap(), "-o", out_on.to_str().unwrap(), "--attributes"]);
    // FYM-BH1: written; exit 4 exactly when above the budget x 1.1
    let written = |o: &std::process::Output| {
        let over = serde_json::from_slice::<serde_json::Value>(&o.stdout).map(|j| j["budget_missed"] == true).unwrap_or(false);
        o.status.code() == Some(if over { 4 } else { 0 })
    };
    assert!(written(&r_on), "guarded failed: {}", String::from_utf8_lossy(&r_on.stderr));
    let r_off = run_cli(&["run", rec_off.to_str().unwrap(), inp.to_str().unwrap(), "-o", out_off.to_str().unwrap(), "--attributes"]);
    assert!(written(&r_off), "unguarded failed: {}", String::from_utf8_lossy(&r_off.stderr));

    let rep_on: Value = serde_json::from_slice(&r_on.stdout).unwrap();
    let rep_off: Value = serde_json::from_slice(&r_off.stdout).unwrap();
    let dec_on = &rep_on["decimate"][0];
    let dec_off = &rep_off["decimate"][0];
    let faces_on = dec_on["faces_out"].as_u64().unwrap();
    let faces_off = dec_off["faces_out"].as_u64().unwrap();

    // (a) stall_guard stops at error_bound above the unguarded face count and prints a one-line stderr note
    assert_eq!(dec_on["stopped"], "error_bound", "expected error_bound stop: {dec_on}");
    assert_eq!(dec_on["budget_reached"], false);
    assert!(faces_on > 40 && faces_on > faces_off, "guard should stop earlier: on={faces_on} off={faces_off}");
    let stderr_on = String::from_utf8_lossy(&r_on.stderr);
    assert!(
        stderr_on.contains(&format!("decimate: stopped at {faces_on} faces (target 40): error bound")),
        "missing stderr notice: {stderr_on}"
    );

    // (b) output GLB carries material, texture, sampler, exact 2x2 PNG bytes, 0 unreferenced bufferViews, and reloads
    let (oj, ob) = read_glb(&out_on.join("out.glb"));
    assert_eq!(oj["materials"].as_array().unwrap().len(), 1);
    assert_eq!(oj["materials"][0]["name"], "cone_mat");
    assert_eq!(oj["textures"].as_array().unwrap().len(), 1);
    assert_eq!(oj["images"].as_array().unwrap().len(), 1);
    assert_eq!(oj["samplers"].as_array().unwrap().len(), 1);
    let ibv = oj["images"][0]["bufferView"].as_u64().unwrap() as usize;
    let ioff = oj["bufferViews"][ibv]["byteOffset"].as_u64().unwrap() as usize;
    let ilen = oj["bufferViews"][ibv]["byteLength"].as_u64().unwrap() as usize;
    assert_eq!(&ob[ioff..ioff + ilen], PNG_2X2, "embedded 2x2 PNG bytes must match verbatim");
    let mut ref_bvs = std::collections::BTreeSet::new();
    for acc in oj["accessors"].as_array().unwrap() {
        if let Some(bv) = acc["bufferView"].as_u64() {
            ref_bvs.insert(bv as usize);
        }
    }
    for im in oj["images"].as_array().unwrap() {
        if let Some(bv) = im["bufferView"].as_u64() {
            ref_bvs.insert(bv as usize);
        }
    }
    assert_eq!(ref_bvs.len(), oj["bufferViews"].as_array().unwrap().len(), "unreferenced bufferViews left behind");
    let (rm, rw) = fymesher_core::attrs::load_gltf_attrs(&out_on.join("out.glb")).unwrap();
    assert_eq!(rm.n_faces() as u64, faces_on);
    assert_eq!(rw.materials.len(), 1);

    // (c) JSON report holds both lanes' keys
    assert_eq!(rep_on["attributes"], true);
    assert_eq!(rep_on["uv0"], true);
    assert_eq!(rep_on["materials"], 1);
    assert_eq!(rep_on["faces"], faces_on);
    assert_eq!(dec_on["target_faces"], 40);
    assert!(dec_on["stop_cost"].as_f64().unwrap() > 0.0);
    let attrs_rep = &dec_on["attributes"];
    assert_eq!(attrs_rep["stall_guard"], true);
    assert_eq!(attrs_rep["stopped"], "error_bound");
    assert_eq!(attrs_rep["budget_reached"], false);
    assert!(attrs_rep["budget_message"].as_str().unwrap().contains("error"));
    assert!(attrs_rep["seam_edges_in"].as_u64().unwrap() >= ns as u64);
}

/// FYM-A10v (GLM-R11 F1 / F5 validation attacks + mutant killers + sidecar no-leak proof):
/// covers OBJ and glTF across weld-only and decimate recipes, including:
/// - lenient-lookup bypasses (`link.png/.` ENOTDIR, `./`-padded 4 KB symlink ENAMETOOLONG);
/// - sibling-prefix symlinks (`/in` vs `/input2`, killing string-prefix mutants without separator);
/// - symlinked directory pointing out with missing target (`tex_out -> outside`, `tex_out/missing.png`) and dangling outside symlinks;
/// - symlink bounce-out-and-back (`tex_out/back/a.png` canonicalising inside `in/` via `outside/`);
/// - mid-path `..` staying lexically inside (`tex/../a.png`), percent-encoded `file%3A///...`, newlines in glTF URIs;
/// - MTL `\` line continuations (`map_Kd\\\n../...`, `map_Kd tex/\\\n../../...`), case-variant keywords (`MAP_KD`, `BUMP`), and `disp`/`decal`/`refl`;
/// - sidecar scan (`attrs/sidecars.rs`) never opening `mtllib` outside `in/` (even in `#` comments) or leaking outside tokens into `refuse_overwrite` reports.
#[test]
fn a10v_path_safety_attacks_and_sidecar_containment() {
    let dec_glb_rec = |d: &Path, name: &str, save: &str| -> PathBuf {
        let p = d.join(name);
        std::fs::write(
            &p,
            format!(
                r#"{{"recipe":1,"id":"dec","load":{{"weld":{{"mode":"raw"}}}},"steps":[
                {{"do":"run","id":"c","module":"clean.t210","params":{{"weld":1e-7,"min_escapes":0,"strip":false,"strip_after_seal":false,"seal":false,"passes":1}}}},
                {{"do":"run","id":"d","module":"decimate.qem","params":{{"target_faces":2}}}},
                {{"do":"save","path":"{save}"}}]}}"#
            ),
        )
        .unwrap();
        p
    };
    let weld_glb_rec = |d: &Path| -> PathBuf {
        let p = d.join("weld.json");
        std::fs::write(
            &p,
            r#"{"recipe":1,"id":"w","load":{"weld":{"mode":"raw"}},"steps":[
                {"do":"run","id":"c","module":"clean.t210","params":{"weld":1e-7,"min_escapes":0,"strip":false,"strip_after_seal":false,"seal":false,"passes":1}},
                {"do":"save","path":"out.glb"}]}"#,
        )
        .unwrap();
        p
    };
    let obj_mesh = "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0.5 0.5 0\n\
                    vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvt 0.5 0.5\nusemtl red\n\
                    f 1/1 2/2 5/5\nf 2/2 3/3 5/5\nf 3/3 4/4 5/5\nf 4/4 1/1 5/5\n";

    let long_dotslash = format!("{}link.png", "./".repeat(2050));

    // 1. OBJ attacks across weld-only GLB, decimate GLB, decimate OBJ, and decimate --link-images
    let obj_cases: &[(&str, String, &str)] = &[
        ("enotdir_link_dot", "map_Kd link.png/.".into(), "through a symlink"),
        ("enametoolong_dotslash_link", format!("map_Kd {long_dotslash}"), "through a symlink"),
        ("prefix_sibling_abs", "map_Kd link_input2_abs.png".into(), "through a symlink"),
        ("prefix_sibling_rel", "map_Kd link_input2_rel.png".into(), "through a symlink"),
        ("symlink_dir_missing", "map_Kd tex_out/missing.png".into(), "through a symlink"),
        ("symlink_dangling_out", "map_Kd dangling_out.png".into(), "through a symlink"),
        ("bounce_symlink_in", "map_Kd tex_out/back/a.png".into(), "through a symlink"),
        ("bounce_dotdot_in", "map_Kd ../in/a.png".into(), "'..' component"),
        ("dotdot_mid_stay", "map_Kd tex/../a.png".into(), "'..' component"),
        ("file_uri_scheme", "map_Kd file:///etc/hostname".into(), "scheme not supported"),
        ("file_uri_scheme_upper", "map_Kd FILE:///etc/hostname".into(), "scheme not supported"),
        ("win_drive_lower_rel", "map_Kd c:secret.png".into(), "Windows drive"),
        ("nul_in_mtl", "map_Kd a\0b.png".into(), "contains a NUL"),
        ("mtl_cont_escape", "map_Kd\\\n../outside/secret.png".into(), "'..' component"),
        ("mtl_cont_tight_escape", "map_Kd tex/\\\n../../outside/secret.png".into(), "'..' component"),
        ("case_map_kd_upper", "MAP_KD ../outside/secret.png".into(), "'..' component"),
        ("case_bump_upper", "BUMP ../outside/secret.png".into(), "'..' component"),
        ("disp_keyword", "disp ../outside/secret.png".into(), "'..' component"),
        ("decal_keyword", "decal ../outside/secret.png".into(), "'..' component"),
        ("refl_keyword", "refl ../outside/secret.png".into(), "'..' component"),
    ];
    for (tag, stmt, want) in obj_cases {
        let d = test_dir(&format!("a10v_obj_{tag}"));
        let ind = d.join("in");
        let out_sib = d.join("outside");
        let in2 = d.join("input2");
        std::fs::create_dir_all(ind.join("tex")).unwrap();
        std::fs::create_dir_all(&out_sib).unwrap();
        std::fs::create_dir_all(&in2).unwrap();
        std::fs::write(ind.join("a.png"), PNG).unwrap();
        std::fs::write(ind.join("tex/a.png"), PNG).unwrap();
        std::fs::write(out_sib.join("secret.png"), PNG2).unwrap();
        std::fs::write(in2.join("secret.png"), PNG2).unwrap();
        std::os::unix::fs::symlink(out_sib.join("secret.png"), ind.join("link.png")).unwrap();
        std::os::unix::fs::symlink(in2.join("secret.png"), ind.join("link_input2_abs.png")).unwrap();
        std::os::unix::fs::symlink(Path::new("../input2/secret.png"), ind.join("link_input2_rel.png")).unwrap();
        std::os::unix::fs::symlink(&out_sib, ind.join("tex_out")).unwrap();
        std::os::unix::fs::symlink(&ind, out_sib.join("back")).unwrap();
        std::os::unix::fs::symlink(out_sib.join("no_such.png"), ind.join("dangling_out.png")).unwrap();
        std::fs::write(ind.join("m.mtl"), format!("newmtl red\nKd 1 0 0\n{stmt}\n")).unwrap();
        std::fs::write(ind.join("in.obj"), obj_mesh).unwrap();

        let rec_w = weld_glb_rec(&d);
        let rec_dg = dec_glb_rec(&d, "dec.json", "out.glb");
        let rec_do = dec_glb_rec(&d, "dec_obj.json", "out.obj");
        let before = sha_all(&d);

        for (mode, rec, out_p, extra) in [
            ("weld_glb", &rec_w, d.join("ow"), &[][..]),
            ("dec_glb", &rec_dg, d.join("od"), &[][..]),
            ("dec_obj", &rec_do, d.join("oo"), &[][..]),
            ("dec_link", &rec_dg, ind.clone(), &["--link-images"][..]),
        ] {
            let inp = ind.join("in.obj");
            let mut args = vec!["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out_p.to_str().unwrap(), "--attributes"];
            args.extend_from_slice(extra);
            let r = run_cli(&args);
            let e = String::from_utf8_lossy(&r.stderr);
            assert_eq!(r.status.code(), Some(2), "{tag}/{mode}: {e}");
            assert_eq!(e.trim_end().lines().count(), 1, "{tag}/{mode}: must be one-line error: {e}");
            assert!(e.contains(want), "{tag}/{mode}: want {want:?} in {e}");
            if out_p != ind {
                assert!(!out_p.exists(), "{tag}/{mode}: output dir created on refusal");
            }
            assert_eq!(sha_all(&d), before, "{tag}/{mode}: tree modified on refusal");
        }
    }

    // 2. glTF attacks across weld-only, decimate, and decimate --link-images (incl. /in vs /input2 prefix sibling)
    let gltf_cases: &[(&str, String, &str)] = &[
        ("prefix_sibling_abs", "link_input2_abs.png".into(), "through a symlink"),
        ("prefix_sibling_rel", "link_input2_rel.png".into(), "through a symlink"),
        ("symlink_dir_missing", "tex_out/missing.png".into(), "through a symlink"),
        ("symlink_dangling_out", "dangling_out.png".into(), "through a symlink"),
        ("bounce_symlink_in", "tex_out/back/a.png".into(), "through a symlink"),
        ("dotdot_mid_stay", "tex/../a.png".into(), "'..' component"),
        ("pct_dotdot_upper", "%2E%2E%2Foutside/secret.png".into(), "'..' component"),
        ("file_uri_pct", "file%3A///etc/hostname".into(), "scheme not supported"),
        ("newline_uri", "a.png\n../secret.png".into(), "contains a newline"),
        ("enotdir_link_dot", "link.png/.".into(), "through a symlink"),
    ];
    for (tag, uri, want) in gltf_cases {
        let d = test_dir(&format!("a10v_gltf_{tag}"));
        let ind = d.join("in");
        let out_sib = d.join("outside");
        let in2 = d.join("input2");
        let u = uri.clone();
        let inp = write_fixture(&ind, &move |j| j["images"][1]["uri"] = u.clone().into());
        std::fs::create_dir_all(ind.join("tex")).unwrap();
        std::fs::create_dir_all(&out_sib).unwrap();
        std::fs::create_dir_all(&in2).unwrap();
        std::fs::write(ind.join("a.png"), PNG).unwrap();
        std::fs::write(ind.join("tex/a.png"), PNG).unwrap();
        std::fs::write(out_sib.join("secret.png"), PNG2).unwrap();
        std::fs::write(in2.join("secret.png"), PNG2).unwrap();
        std::os::unix::fs::symlink(out_sib.join("secret.png"), ind.join("link.png")).unwrap();
        std::os::unix::fs::symlink(in2.join("secret.png"), ind.join("link_input2_abs.png")).unwrap();
        std::os::unix::fs::symlink(Path::new("../input2/secret.png"), ind.join("link_input2_rel.png")).unwrap();
        std::os::unix::fs::symlink(&out_sib, ind.join("tex_out")).unwrap();
        std::os::unix::fs::symlink(&ind, out_sib.join("back")).unwrap();
        std::os::unix::fs::symlink(out_sib.join("no_such.png"), ind.join("dangling_out.png")).unwrap();

        let rec_w = weld_glb_rec(&d);
        let rec_dg = dec_glb_rec(&d, "dec.json", "out.glb");
        let before = sha_all(&d);
        for (mode, rec, out_p, extra) in [
            ("weld_glb", &rec_w, d.join("ow"), &[][..]),
            ("dec_glb", &rec_dg, d.join("od"), &[][..]),
            ("dec_link", &rec_dg, ind.clone(), &["--link-images"][..]),
        ] {
            let mut args = vec!["run", rec.to_str().unwrap(), inp.to_str().unwrap(), "-o", out_p.to_str().unwrap(), "--attributes"];
            args.extend_from_slice(extra);
            let r = run_cli(&args);
            let e = String::from_utf8_lossy(&r.stderr);
            assert_eq!(r.status.code(), Some(2), "gltf {tag}/{mode}: {e}");
            assert_eq!(e.trim_end().lines().count(), 1, "gltf {tag}/{mode}: must be one-line error: {e}");
            assert!(e.contains(want), "gltf {tag}/{mode}: want {want:?} in {e}");
            if out_p != ind {
                assert!(!out_p.exists(), "gltf {tag}/{mode}: output dir created on refusal");
            }
            assert_eq!(sha_all(&d), before, "gltf {tag}/{mode}: tree modified on refusal");
        }
    }

    // 3. Sidecar no-leak proof: neither `mtllib ../outside/secret.mtl` nor `mtllib m.mtl # ../outside/secret.mtl`
    // may open `outside/secret.mtl` or echo tokens from it into stdout JSON `{"error": ...}` or stderr.
    {
        let d = test_dir("a10v_sidecar_noleak");
        let ind = d.join("in");
        let outd = d.join("outside");
        let odir = d.join("o");
        std::fs::create_dir_all(&ind).unwrap();
        std::fs::create_dir_all(&outd).unwrap();
        std::fs::create_dir_all(odir.join("LEAKED_SIDECAR_SECRET")).unwrap();
        std::fs::write(odir.join("out.glb"), b"existing").unwrap();
        std::fs::write(outd.join("secret.mtl"), "newmtl s\nmap_Kd ../o/LEAKED_SIDECAR_SECRET/../out.glb\n").unwrap();
        std::fs::write(ind.join("m.mtl"), "newmtl red\nKd 1 0 0\n").unwrap();
        let rec_w = weld_glb_rec(&d);

        // (a) Direct `mtllib ../outside/secret.mtl`: refused by `load_mtl_safe` (exit 2), zero secret token in stdout/stderr
        std::fs::write(ind.join("bad.obj"), obj_mesh.replace("mtllib m.mtl", "mtllib ../outside/secret.mtl")).unwrap();
        let r_bad = run_cli(&["run", rec_w.to_str().unwrap(), ind.join("bad.obj").to_str().unwrap(), "-o", odir.to_str().unwrap(), "--attributes"]);
        let out_bad = format!("{}{}", String::from_utf8_lossy(&r_bad.stdout), String::from_utf8_lossy(&r_bad.stderr));
        assert_eq!(r_bad.status.code(), Some(2), "{out_bad}");
        assert!(!out_bad.contains("LEAKED_SIDECAR_SECRET"), "outside mtl token leaked into report/stderr: {out_bad}");

        // (b) Comment `mtllib m.mtl # ../outside/secret.mtl`: succeeds (exit 0), outside file never opened or echoed
        std::fs::write(ind.join("ok.obj"), obj_mesh.replace("mtllib m.mtl", "mtllib m.mtl # ../outside/secret.mtl")).unwrap();
        let r_ok = run_cli(&["run", rec_w.to_str().unwrap(), ind.join("ok.obj").to_str().unwrap(), "-o", odir.to_str().unwrap(), "--attributes"]);
        let out_ok = format!("{}{}", String::from_utf8_lossy(&r_ok.stdout), String::from_utf8_lossy(&r_ok.stderr));
        assert!(r_ok.status.success(), "{out_ok}");
        assert!(!out_ok.contains("LEAKED_SIDECAR_SECRET"), "{out_ok}");
    }
}
