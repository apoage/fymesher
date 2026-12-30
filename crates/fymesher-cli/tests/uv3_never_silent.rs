//! FYM-FIX307: `fymesher uv` says what it is about to break (textures over replaced UVs, dropped animations / cameras /
//! nodes, a mostly empty atlas), and its OBJ `vt` text carries the checked f32 values exactly.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("uv3_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn uv(inp: &Path, out: &Path, extra: &[&str]) -> Output {
    let r = Command::new("timeout")
        .args(["300", env!("CARGO_BIN_EXE_fymesher"), "uv"])
        .arg(inp)
        .arg("-o")
        .arg(out)
        .args(extra)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    r
}

fn stderr(r: &Output) -> String {
    String::from_utf8_lossy(&r.stderr).into_owned()
}

fn notes(r: &Output) -> Vec<String> {
    let j: Value = serde_json::from_slice(&r.stdout).unwrap();
    j["notes"].as_array().unwrap().iter().map(|n| n.as_str().unwrap().to_string()).collect()
}

/// A tetrahedron GLB with TEXCOORD_0 and one material; `edit` adds what a case needs.
fn glb(d: &Path, name: &str, edit: &dyn Fn(&mut Value)) -> PathBuf {
    let pos: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let uvs: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let idx: [u32; 12] = [0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2];
    let mut bin: Vec<u8> = Vec::new();
    pos.iter().flatten().for_each(|x| bin.extend(x.to_le_bytes()));
    uvs.iter().flatten().for_each(|x| bin.extend(x.to_le_bytes()));
    idx.iter().for_each(|x| bin.extend(x.to_le_bytes()));
    bin.extend(*b"\x89PNG\r\n\x1a\n"); // image bytes are carried, never decoded
    // animation: one key time and one translation
    bin.extend(0f32.to_le_bytes());
    [0f32; 3].iter().for_each(|x| bin.extend(x.to_le_bytes()));
    let mut j = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "materials": [{"name": "m"}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": 48, "byteLength": 32},
            {"buffer": 0, "byteOffset": 80, "byteLength": 48},
            {"buffer": 0, "byteOffset": 128, "byteLength": 8},
            {"buffer": 0, "byteOffset": 136, "byteLength": 4},
            {"buffer": 0, "byteOffset": 140, "byteLength": 12}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 1]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5125, "count": 12, "type": "SCALAR"},
            {"bufferView": 4, "componentType": 5126, "count": 1, "type": "SCALAR", "min": [0], "max": [0]},
            {"bufferView": 5, "componentType": 5126, "count": 1, "type": "VEC3"}
        ]
    });
    edit(&mut j);
    let mut js = serde_json::to_vec(&j).unwrap();
    js.resize(js.len().div_ceil(4) * 4, b' ');
    bin.resize(bin.len().div_ceil(4) * 4, 0);
    let mut o = b"glTF".to_vec();
    for x in [2u32, (28 + js.len() + bin.len()) as u32, js.len() as u32, 0x4E4F534A] {
        o.extend(x.to_le_bytes());
    }
    o.extend(&js);
    o.extend((bin.len() as u32).to_le_bytes());
    o.extend(0x004E4942u32.to_le_bytes());
    o.extend(&bin);
    let p = d.join(name);
    std::fs::write(&p, o).unwrap();
    p
}

fn textured(tex_coord: u32) -> impl Fn(&mut Value) {
    move |j| {
        j["images"] = json!([{"bufferView": 3, "mimeType": "image/png"}]);
        j["textures"] = json!([{"source": 0}]);
        j["materials"][0]["pbrMetallicRoughness"] = json!({"baseColorTexture": {"index": 0, "texCoord": tex_coord}});
    }
}

const OLD_TEXTURES: &str = "UV set 0 replaced, but the written materials still sample";

#[test]
fn uv3_replacing_a_sampled_set_0_is_said() {
    let d = test_dir("tex");
    let inp = glb(&d, "t.glb", &textured(0));
    let r = uv(&inp, &d.join("o.glb"), &["--set", "0"]);
    let e = stderr(&r);
    assert!(e.starts_with("note: ") && e.contains(OLD_TEXTURES) && e.contains("omit --set to keep set 0") && !e.contains("--set 1") && e.contains("re-bake"), "{e}");
    assert_eq!(e.lines().count(), 1, "{e}");
    assert!(notes(&r).iter().any(|n| n.contains(OLD_TEXTURES)), "{:?}", notes(&r));

    // the same through an OBJ with a map_Kd
    std::fs::write(d.join("m.mtl"), "newmtl p\nKd 1 1 1\nmap_Kd t.png\n").unwrap();
    std::fs::write(d.join("t.png"), b"\x89PNG\r\n\x1a\n").unwrap();
    let obj = d.join("t.obj");
    std::fs::write(&obj, "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nusemtl p\nf 1/1 2/1 3/1\n").unwrap();
    for out in ["o2.obj", "o2.glb"] {
        let r = uv(&obj, &d.join(out), &["--set", "0"]);
        assert!(stderr(&r).contains(OLD_TEXTURES), "{out}: {}", stderr(&r));
    }
}

#[test]
fn uv3_no_note_when_no_texture_is_broken() {
    let d = test_dir("quiet");
    // set 0 kept (--set 1); an untextured material; a texture that samples set 1; a glTF -> OBJ stub .mtl (no textures)
    let t = glb(&d, "t.glb", &textured(0));
    let plain = glb(&d, "p.glb", &|_| {});
    let other = glb(&d, "u.glb", &textured(1));
    for (inp, out, extra) in [
        (&t, "a.glb", &["--set", "1"][..]),
        (&plain, "b.glb", &[]),
        (&other, "c.glb", &[]),
        (&t, "d.obj", &[]),
    ] {
        let r = uv(inp, &d.join(out), extra);
        assert!(!stderr(&r).contains(OLD_TEXTURES), "{out}: {}", stderr(&r));
        assert!(!notes(&r).iter().any(|n| n.contains(OLD_TEXTURES)), "{out}");
    }
}

#[test]
fn uv3_dropped_animations_cameras_and_nodes_are_counted() {
    let d = test_dir("scene");
    let inp = glb(&d, "s.glb", &|j| {
        j["nodes"] = json!([{"children": [1, 2]}, {"mesh": 0}, {"camera": 0}]);
        j["cameras"] = json!([{"type": "perspective", "perspective": {"yfov": 1.0, "znear": 0.1}}]);
        j["animations"] = json!([{
            "samplers": [{"input": 3, "output": 4}],
            "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}]
        }]);
    });
    for out in ["o.glb", "o.obj"] {
        let r = uv(&inp, &d.join(out), &[]);
        let e = stderr(&r);
        let want = "1 animation, 1 camera, 2 other nodes";
        assert!(e.starts_with("note: ") && e.contains(want), "{out}: {e}");
        assert_eq!(e.lines().count(), 1, "{e}");
        assert!(notes(&r).iter().any(|n| n.contains(want)), "{:?}", notes(&r));
    }
    // one plain node: nothing to say
    let r = uv(&glb(&d, "p.glb", &|_| {}), &d.join("p_out.glb"), &[]);
    assert_eq!(stderr(&r), "");
}

#[test]
fn uv3_a_mostly_empty_atlas_is_said() {
    let d = test_dir("atlas");
    // 400 separate tetrahedra, 16 px margin in a 256 px atlas: the margins eat the atlas
    let mut s = String::new();
    for k in 0..400u32 {
        let (x, y) = ((k % 20) as f64, (k / 20) as f64);
        for p in [[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, 0.4]] {
            s += &format!("v {} {} {}\n", x + p[0], y + p[1], p[2]);
        }
        let b = 4 * k;
        for f in [[1, 3, 2], [1, 2, 4], [2, 3, 4], [1, 4, 3]] {
            s += &format!("f {} {} {}\n", b + f[0], b + f[1], b + f[2]);
        }
    }
    let inp = d.join("parts.obj");
    std::fs::write(&inp, s).unwrap();
    let r = uv(&inp, &d.join("o.glb"), &["--texture-size", "256", "--margin-px", "4"]);
    let j: Value = serde_json::from_slice(&r.stdout).unwrap();
    let used = j["report"]["utilisation"].as_f64().unwrap();
    assert!(used < 0.2, "fixture no longer gives a poor atlas: {used}");
    assert_eq!(j["low_utilisation"], true, "{used}");
    let e = stderr(&r);
    assert!(e.starts_with("warning: ") && e.contains("--texture-size") && e.contains("--margin-px"), "{e}");
    assert_eq!(e.lines().count(), 1, "{e}");

    let r = uv(&glb(&d, "p.glb", &|_| {}), &d.join("p_out.glb"), &[]);
    let j: Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(j["low_utilisation"], false, "{j}");
}

#[test]
fn uv3_obj_vt_reads_back_as_the_written_f32_values() {
    let d = test_dir("vt");
    let m = fymesher_core::TriMesh {
        positions: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        triangles: vec![[0, 1, 2]],
    };
    // f32 values whose shortest f32 decimal is another f64
    let uv0: Vec<[f32; 2]> = vec![[0.1, 0.2], [1.0 / 3.0, 0.7], [f32::from_bits(0x3f7f_ffff), 1.0e-7]];
    let w = fymesher_core::attrs::WedgeAttrs { uv0: uv0.clone(), ..Default::default() };
    let p = d.join("o.obj");
    fymesher_core::attrs::save_obj_attrs(&p, &m, Some(&w)).unwrap();
    let text = std::fs::read_to_string(&p).unwrap();
    let got: Vec<[f64; 2]> = text
        .lines()
        .filter_map(|l| l.strip_prefix("vt "))
        .map(|l| {
            let v: Vec<f64> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
            [v[0], v[1]]
        })
        .collect();
    let want: Vec<[f64; 2]> = uv0.iter().map(|q| [q[0] as f64, q[1] as f64]).collect();
    assert_eq!(got, want);
}
