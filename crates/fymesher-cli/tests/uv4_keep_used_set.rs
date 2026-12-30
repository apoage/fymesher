//! FYM-FIX326: `fymesher uv` keeps a UV set 0 that a material samples (new UVs go into a free set) unless `--set 0` says
//! otherwise; where the output holds one UV set it replaces it and says why.

use fymesher_core::attrs::{load_attrs, WedgeAttrs};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("uv4_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn cli(args: &[&str]) -> Output {
    Command::new("timeout").arg("300").arg(env!("CARGO_BIN_EXE_fymesher")).args(args).output().unwrap()
}

fn uv(inp: &Path, out: &Path, extra: &[&str]) -> Output {
    let mut a = vec!["uv", inp.to_str().unwrap(), "-o", out.to_str().unwrap()];
    a.extend(extra);
    let r = cli(&a);
    assert!(r.status.success(), "{}", stderr(&r));
    r
}

fn stderr(r: &Output) -> String {
    String::from_utf8_lossy(&r.stderr).into_owned()
}

fn report(r: &Output) -> Value {
    serde_json::from_slice(&r.stdout).unwrap()
}

fn attrs(p: &Path) -> WedgeAttrs {
    load_attrs(p).unwrap().1
}

fn bits(t: &[[f32; 2]]) -> Vec<[u32; 2]> {
    t.iter().map(|q| [q[0].to_bits(), q[1].to_bits()]).collect()
}

fn glb_json(p: &Path) -> Value {
    let b = std::fs::read(p).unwrap();
    let n = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&b[20..20 + n]).unwrap()
}

/// An 8 x 8 RGB checker.
fn png_bytes() -> Vec<u8> {
    let px: Vec<u8> = (0..64).flat_map(|i| if (i / 8 + i % 8) % 2 == 0 { [200, 40, 40] } else { [40, 40, 200] }).collect();
    let mut out = Vec::new();
    let mut e = png::Encoder::new(&mut out, 8, 8);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(&px).unwrap();
    out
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
    let png = png_bytes();
    bin.extend(&png);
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
            {"buffer": 0, "byteOffset": 128, "byteLength": png.len()}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 1]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5125, "count": 12, "type": "SCALAR"}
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

fn textured(j: &mut Value) {
    j["images"] = json!([{"bufferView": 3, "mimeType": "image/png"}]);
    j["textures"] = json!([{"source": 0}]);
    j["materials"][0]["pbrMetallicRoughness"] = json!({"baseColorTexture": {"index": 0}});
}

/// `TEXCOORD_1` .. `TEXCOORD_n` as further names of the set-0 accessor.
fn extra_sets(n: usize) -> impl Fn(&mut Value) {
    move |j| {
        textured(j);
        for s in 1..=n {
            j["meshes"][0]["primitives"][0]["attributes"][format!("TEXCOORD_{s}")] = json!(1);
        }
    }
}

const KEPT: &str = "set 0 kept because materials use it";

/// A textured triangle pair as OBJ + .mtl.
fn textured_obj(d: &Path) -> PathBuf {
    std::fs::write(d.join("m.mtl"), "newmtl p\nKd 1 1 1\nmap_Kd t.png\n").unwrap();
    std::fs::write(d.join("t.png"), png_bytes()).unwrap();
    let obj = d.join("t.obj");
    std::fs::write(&obj, "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nvt 0.125 0.25\nvt 0.5 0.25\nvt 0.125 0.75\nvt 0.5 0.75\nusemtl p\nf 1/1 2/2 3/3\nf 2/2 4/4 3/3\n").unwrap();
    obj
}

#[test]
fn uv4_a_sampled_set_0_is_kept_and_the_new_uvs_go_to_a_free_set() {
    let d = test_dir("keep");
    let inp = glb(&d, "t.glb", &textured);
    let out = d.join("o.glb");
    let r = uv(&inp, &out, &[]);
    let (a, b) = (attrs(&inp), attrs(&out));
    assert_eq!(bits(&a.uv0), bits(&b.uv0), "set 0 changed");
    assert_eq!(b.uv_extra.len(), 1);
    assert_eq!(b.uv_extra[0].len(), b.uv0.len());
    assert_ne!(bits(&b.uv_extra[0]), bits(&b.uv0));
    let j = glb_json(&out);
    let tex = &j["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"];
    assert_eq!(tex["index"], 0, "{j}");
    assert_eq!(tex["texCoord"].as_u64().unwrap_or(0), 0, "{j}");
    assert_eq!(j["images"].as_array().unwrap().len(), 1);
    let s = report(&r);
    assert_eq!(s["set"], 1, "{s}");
    assert_eq!(s["replaced_uv0"], false, "{s}");
    let e = stderr(&r);
    assert_eq!(e.lines().count(), 1, "{e}");
    assert!(e.starts_with("note: ") && e.contains("written to set 1") && e.contains(KEPT), "{e}");
    assert!(e.contains("--set 0") && e.contains("fymesher bake --high"), "{e}");
    assert!(s["notes"].as_array().unwrap().iter().any(|n| n.as_str().unwrap().contains(KEPT)), "{s}");
}

#[test]
fn uv4_set_0_replaces_and_warns() {
    let d = test_dir("replace");
    let inp = glb(&d, "t.glb", &textured);
    let out = d.join("o.glb");
    let r = uv(&inp, &out, &["--set", "0"]);
    let (a, b) = (attrs(&inp), attrs(&out));
    assert_ne!(bits(&a.uv0), bits(&b.uv0));
    assert!(b.uv_extra.iter().all(Vec::is_empty));
    assert_eq!(report(&r)["replaced_uv0"], true);
    let e = stderr(&r);
    assert!(e.contains("UV set 0 replaced, but the written materials still sample") && !e.contains(KEPT), "{e}");
}

/// The two commands the note names move the texture: they run, as printed.
#[test]
fn uv4_the_named_rebake_commands_run() {
    let d = test_dir("rebake");
    let inp = glb(&d, "t.glb", &textured);
    let e = stderr(&uv(&inp, &d.join("o.glb"), &["--texture-size", "64"]));
    let cmd = e.split("same unwrap flags): ").nth(1).unwrap().split(" (the source").next().unwrap();
    assert!(cmd.contains(" --cage "), "{cmd}");
    let bin = Path::new(env!("CARGO_BIN_EXE_fymesher")).parent().unwrap();
    let path = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap());
    let r = Command::new("timeout").args(["300", "sh", "-c", cmd]).current_dir(&d).env("PATH", path).output().unwrap();
    assert!(r.status.success(), "{cmd}: {}", stderr(&r));
    assert!(glb_json(&d.join("baked/low_baked.glb"))["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"].is_object());
}

#[test]
fn uv4_the_free_set_is_the_first_missing_one() {
    let d = test_dir("third");
    let inp = glb(&d, "two.glb", &extra_sets(1));
    let out = d.join("o.glb");
    let r = uv(&inp, &out, &[]);
    assert_eq!(report(&r)["set"], 2);
    let (a, b) = (attrs(&inp), attrs(&out));
    assert_eq!(bits(&a.uv0), bits(&b.uv0));
    assert_eq!(bits(&a.uv_extra[0]), bits(&b.uv_extra[0]));
    assert_eq!(b.uv_extra.len(), 2);

    // all four sets taken: refused, nothing written
    let full = glb(&d, "four.glb", &extra_sets(3));
    let none = d.join("none.glb");
    let r = cli(&["uv", full.to_str().unwrap(), "-o", none.to_str().unwrap()]);
    assert_eq!(r.status.code(), Some(2), "{}", stderr(&r));
    assert!(stderr(&r).contains("no free UV set") && stderr(&r).contains("--set 0"), "{}", stderr(&r));
    assert!(!none.exists());
}

#[test]
fn uv4_no_sampled_set_0_no_free_set() {
    let d = test_dir("plain");
    let inp = glb(&d, "p.glb", &|_| {});
    let (a, b) = (d.join("a.glb"), d.join("b.glb"));
    let r = uv(&inp, &a, &[]);
    uv(&inp, &b, &["--set", "0"]);
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    assert_eq!(report(&r)["set"], 0);
    assert_eq!(stderr(&r), "");
}

#[test]
fn uv4_an_obj_output_replaces_and_names_the_single_uv_layer() {
    let d = test_dir("obj");
    for (inp, out) in [(textured_obj(&d), "o.obj"), (glb(&d, "t.glb", &textured), "g.obj")] {
        let r = uv(&inp, &d.join(out), &[]);
        let e = stderr(&r);
        assert!(e.contains("UV set 0 replaced") && e.contains("one UV layer"), "{out}: {e}");
        assert_eq!(e.lines().count(), 1, "{e}");
        assert_eq!(report(&r)["set"], 0);
        assert!(attrs(&d.join(out)).uv_extra.iter().all(Vec::is_empty));
    }
}

/// A GLB is V down and an OBJ V up: the kept set must still show the texture the right way up.
#[test]
fn uv4_a_textured_obj_keeps_set_0_upright_in_a_glb() {
    let d = test_dir("vflip");
    let inp = textured_obj(&d);
    let want: Vec<[f32; 2]> = attrs(&inp).uv0.iter().map(|q| [q[0], 1.0 - q[1]]).collect();
    for (out, extra) in [("auto.glb", &[][..]), ("one.glb", &["--set", "1"])] {
        uv(&inp, &d.join(out), extra);
        let b = attrs(&d.join(out));
        assert_eq!(b.uv0, want, "{out}");
        assert_eq!(b.uv_extra.len(), 1, "{out}");
    }
}
