//! FYM-G9: leftovers of goal row G9. (1) every loader entry point (load, load_obj, load_gltf, and the
//! attribute loaders load_attrs / load_obj_attrs / load_gltf_attrs) is Err on an out-of-range face index, for
//! OBJ positive / negative / zero and glTF indices of every component type; (3) malformed glTF cases that
//! io_malformed.rs does not have. Fixtures are generated here; `FYM_G9_DIR` keeps them for the CLI sweep.
use fymesher_core::attrs::{load_attrs, load_gltf_attrs, load_obj_attrs};
use fymesher_core::io::{load, load_gltf, load_obj};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn dir(tag: &str) -> PathBuf {
    let d = match std::env::var_os("FYM_G9_DIR") {
        Some(p) => PathBuf::from(p).join(tag),
        None => std::env::temp_dir().join(format!("fym_g9_{}_{}", std::process::id(), tag)),
    };
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

fn write(d: &Path, name: &str, b: &[u8]) -> PathBuf {
    let p = d.join(name);
    std::fs::write(&p, b).unwrap();
    p
}

fn positions() -> Vec<u8> {
    let mut b = Vec::new();
    for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for x in p {
            b.extend_from_slice(&x.to_le_bytes());
        }
    }
    b
}

/// 3 verts + 3 indices of component type `ct` (5121 u8 / 5123 u16 / 5125 u32); returns (json, bin).
fn tri(ct: u32, idx: [u32; 3]) -> (Value, Vec<u8>) {
    let mut b = positions();
    for i in idx {
        match ct {
            5121 => b.push(i as u8),
            5123 => b.extend_from_slice(&(i as u16).to_le_bytes()),
            _ => b.extend_from_slice(&i.to_le_bytes()),
        }
    }
    let ilen = b.len() - 36;
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let js = json!({
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "buffers": [{"byteLength": b.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": ilen}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
            {"bufferView": 1, "componentType": ct, "count": 3, "type": "SCALAR"}
        ]
    });
    (js, b)
}

fn glb_bytes(js: &Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(js).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut body = Vec::new();
    body.extend_from_slice(&(j.len() as u32).to_le_bytes());
    body.extend_from_slice(b"JSON");
    body.extend_from_slice(&j);
    body.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    body.extend_from_slice(b"BIN\0");
    body.extend_from_slice(bin);
    let mut out = b"glTF".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&((12 + body.len()) as u32).to_le_bytes());
    out.extend(body);
    out
}

type Res = Result<(usize, usize), String>;

/// Run every entry point that accepts this extension; none may panic. Returns (name, result-as-Err-text).
fn all_loaders(p: &Path) -> Vec<(&'static str, Res)> {
    type Loader = Box<dyn Fn(&Path) -> Res + std::panic::RefUnwindSafe>;
    let sz = |m: &fymesher_core::TriMesh| (m.n_verts(), m.n_faces());
    let ext = p.extension().unwrap().to_str().unwrap().to_string();
    let mut v: Vec<(&'static str, Loader)> = vec![
        ("load", Box::new(move |p| load(p).map(|m| sz(&m)).map_err(|e| e.to_string()))),
        ("load_attrs", Box::new(move |p| load_attrs(p).map(|(m, _)| sz(&m)).map_err(|e| e.to_string()))),
    ];
    if ext == "obj" {
        v.push(("load_obj", Box::new(move |p| load_obj(p).map(|m| sz(&m)).map_err(|e| e.to_string()))));
        v.push(("load_obj_attrs", Box::new(move |p| load_obj_attrs(p).map(|(m, _)| sz(&m)).map_err(|e| e.to_string()))));
    } else {
        v.push(("load_gltf", Box::new(move |p| load_gltf(p).map(|m| sz(&m)).map_err(|e| e.to_string()))));
        v.push(("load_gltf_attrs", Box::new(move |p| load_gltf_attrs(p).map(|(m, _)| sz(&m)).map_err(|e| e.to_string()))));
    }
    v.into_iter()
        .map(|(n, f)| {
            let r = std::panic::catch_unwind(|| f(p)).unwrap_or_else(|_| panic!("{n} panicked on {}", p.display()));
            (n, r)
        })
        .collect()
}

fn expect_err_everywhere(p: &Path, want: &str) {
    for (n, r) in all_loaders(p) {
        let e = r.err().unwrap_or_else(|| panic!("{n} loaded {} Ok, want Err containing {want:?}", p.display()));
        assert!(e.contains(want), "{n} on {}: want {want:?}, got {e:?}", p.display());
        assert!(!e.contains('\n'), "{n}: multi-line error {e:?}");
    }
}

fn expect_ok_everywhere(p: &Path, faces: usize) {
    for (n, r) in all_loaders(p) {
        let (_, f) = r.unwrap_or_else(|e| panic!("{n} on {}: {e}", p.display()));
        assert_eq!(f, faces, "{n}");
    }
}

#[test]
fn obj_out_of_range_indices_are_err_in_every_loader() {
    let d = dir("obj");
    let head = "v 0 0 0\nv 1 0 0\nv 0 1 0\n";
    // positive: vertex count is the off-by-one edge
    expect_err_everywhere(&write(&d, "pos_4.obj", format!("{head}f 1 2 4\n").as_bytes()), "");
    expect_err_everywhere(&write(&d, "pos_99.obj", format!("{head}f 1 2 99\n").as_bytes()), "");
    // negative (relative): -1 is the last vertex, -4 reaches before the first
    expect_err_everywhere(&write(&d, "neg_4.obj", format!("{head}f -1 -2 -4\n").as_bytes()), "");
    expect_err_everywhere(&write(&d, "neg_big.obj", format!("{head}f -1 -2 -99999\n").as_bytes()), "");
    // zero is not a valid OBJ index
    expect_err_everywhere(&write(&d, "zero.obj", format!("{head}f 0 1 2\n").as_bytes()), "");
    // v/vt/vn forms: oor on the position slot, with and without texture/normal slots
    expect_err_everywhere(&write(&d, "pos_vt.obj", format!("{head}vt 0 0\nf 1/1 2/1 4/1\n").as_bytes()), "");
    expect_err_everywhere(&write(&d, "pos_vn.obj", format!("{head}vn 0 0 1\nf 1//1 2//1 4//1\n").as_bytes()), "");
    // v/vt/vn forms: oor on the vt and vn slots (positive, negative, zero) for the --attributes OBJ loader
    for (name, body) in [
        ("oor_vt_pos.obj", format!("{head}vt 0 0\nf 1/1 2/1 3/9\n")),
        ("oor_vt_neg.obj", format!("{head}vt 0 0\nf 1/1 2/1 3/-9\n")),
        ("oor_vt_zero.obj", format!("{head}vt 0 0\nf 1/0 2/1 3/1\n")),
        ("oor_vn_pos.obj", format!("{head}vn 0 0 1\nf 1//1 2//1 3//9\n")),
        ("oor_vn_neg.obj", format!("{head}vn 0 0 1\nf 1//1 2//1 3//-9\n")),
        ("oor_vn_zero.obj", format!("{head}vn 0 0 1\nf 1//0 2//1 3//1\n")),
    ] {
        let p = write(&d, name, body.as_bytes());
        for (n, r) in [
            ("load_attrs", load_attrs(&p).map(|(m, _)| (m.n_verts(), m.n_faces())).map_err(|e| e.to_string())),
            ("load_obj_attrs", load_obj_attrs(&p).map(|(m, _)| (m.n_verts(), m.n_faces())).map_err(|e| e.to_string())),
        ] {
            let e = r.err().unwrap_or_else(|| panic!("{n} loaded {} Ok, want Err", p.display()));
            assert!(!e.is_empty() && !e.contains('\n'), "{n}: bad error {e:?}");
        }
    }
    // polygon: one bad corner in a quad
    expect_err_everywhere(&write(&d, "quad.obj", format!("{head}v 1 1 0\nf 1 2 4 9\n").as_bytes()), "");
    // valid relative indexing still loads (guards the test itself)
    expect_ok_everywhere(&write(&d, "neg_ok.obj", format!("{head}f -3 -2 -1\n").as_bytes()), 1);
    // FYM-T40: the bound is exact. The last vertex (idx == n_verts - 1, i.e. OBJ index n) is accepted in every
    // spelling, on every entry point; idx == n_verts (OBJ index n + 1) is refused (pos_4 / pos_vt / pos_vn above).
    expect_ok_everywhere(&write(&d, "last_pos.obj", format!("{head}f 1 2 3\n").as_bytes()), 1);
    expect_ok_everywhere(&write(&d, "last_rel.obj", format!("{head}f -1 -2 -3\n").as_bytes()), 1);
    expect_ok_everywhere(&write(&d, "last_vt.obj", format!("{head}vt 0 0\nf 1/1 2/1 3/1\n").as_bytes()), 1);
    expect_ok_everywhere(&write(&d, "last_vn.obj", format!("{head}vn 0 0 1\nf 1//1 2//1 3//1\n").as_bytes()), 1);
    expect_ok_everywhere(&write(&d, "last_quad.obj", format!("{head}v 1 1 0\nf 1 2 3 4\n").as_bytes()), 2);
    // a second object may address the file's last vertex too (indices are global in OBJ)
    expect_ok_everywhere(&write(&d, "last_two_objects.obj", format!("o a\n{head}f 1 2 3\no b\nv 5 5 5\nf 1 3 4\n").as_bytes()), 2);
    // ... and one past it is refused, in the second object as well as in a polygon
    expect_err_everywhere(&write(&d, "past_two_objects.obj", format!("o a\n{head}f 1 2 3\no b\nv 5 5 5\nf 1 3 5\n").as_bytes()), "");
    expect_err_everywhere(&write(&d, "past_quad.obj", format!("{head}v 1 1 0\nf 1 2 3 5\n").as_bytes()), "");
}

#[test]
fn gltf_out_of_range_indices_are_err_for_every_component_type_and_loader() {
    let d = dir("idx");
    for (ct, name, bad) in [(5121u32, "u8", [0u32, 1, 3]), (5121, "u8_255", [0, 1, 255]), (5123, "u16", [0, 1, 3]),
        (5123, "u16_max", [0, 1, 65535]), (5125, "u32", [0, 1, 3]), (5125, "u32_max", [0, 1, u32::MAX])]
    {
        let (js, b) = tri(ct, bad);
        expect_err_everywhere(&write(&d, &format!("oor_{name}.glb"), &glb_bytes(&js, &b)), "");
        let mut jg = js.clone();
        jg["buffers"][0]["uri"] = json!(format!("data:application/octet-stream;base64,{}", b64(&b)));
        expect_err_everywhere(&write(&d, &format!("oor_{name}.gltf"), &serde_json::to_vec(&jg).unwrap()), "");
        // the same file with in-range indices loads (guards the fixture)
        let (js, b) = tri(ct, [0, 1, 2]);
        expect_ok_everywhere(&write(&d, &format!("ok_{name}.glb"), &glb_bytes(&js, &b)), 1);
    }
}

fn b64(b: &[u8]) -> String {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                s.push(T[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

// ---- (3) malformed glTF cases beyond io_malformed.rs ----------------------------------------------------------

fn good_glb() -> Vec<u8> {
    let (js, b) = tri(5125, [0, 1, 2]);
    glb_bytes(&js, &b)
}

/// (name, bytes-or-gltf-json, extension, expected substring ("" = any one-line Err))
fn g9_cases(d: &Path) -> Vec<(String, PathBuf, &'static str)> {
    let mut out = Vec::new();
    let (js0, b0) = tri(5125, [0, 1, 2]);
    let mut add = |name: &str, js: &Value, bin: &[u8], want: &'static str| {
        let g = write(d, &format!("{name}.glb"), &glb_bytes(js, bin));
        out.push((format!("{name}.glb"), g, want));
        let mut jg = js.clone();
        jg["buffers"][0]["uri"] = json!(format!("data:application/octet-stream;base64,{}", b64(bin)));
        let p = write(d, &format!("{name}.gltf"), &serde_json::to_vec(&jg).unwrap());
        out.push((format!("{name}.gltf"), p, want));
    };
    let tw = |f: &dyn Fn(&mut Value)| {
        let mut j = js0.clone();
        f(&mut j);
        j
    };
    // negative byteOffset (view and accessor)
    add("neg_view_offset", &tw(&|j| j["bufferViews"][1]["byteOffset"] = json!(-4)), &b0, "");
    add("neg_acc_offset", &tw(&|j| j["accessors"][0]["byteOffset"] = json!(-12)), &b0, "");
    // accessor count x stride overflows u64 (and usize): spec-valid byteStride=16 (4..=252, mult of 4) so
    // gltf-json passes and check_span's checked_mul is actually hit (16 * 2^60 wraps to 0 mod 2^64)
    add("count_x_stride_u64", &tw(&|j| {
        j["bufferViews"][0]["byteStride"] = json!(16);
        j["accessors"][0]["count"] = json!((1u64 << 60) + 1);
    }), &b0, "POSITION accessor reads outside its buffer");
    // node references a missing mesh / child; scene references a missing node
    add("node_missing_mesh", &tw(&|j| j["nodes"] = json!([{"mesh": 7}])), &b0, "");
    add("node_missing_child", &tw(&|j| j["nodes"] = json!([{"mesh": 0, "children": [9]}])), &b0, "");
    add("scene_missing_node", &tw(&|j| j["scenes"] = json!([{"nodes": [5]}])), &b0, "");
    add("scene_index_oor", &tw(&|j| j["scene"] = json!(3)), &b0, "");
    // primitive indices accessor index out of range; mesh with no primitives is fine elsewhere
    add("indices_acc_oor", &tw(&|j| j["meshes"][0]["primitives"][0]["indices"] = json!(40)), &b0, "");
    // declared buffer 4 GiB, file ~1 KiB (data holds 48 bytes): no 4 GiB allocation
    add("buffer_4gib_declared", &tw(&|j| j["buffers"][0]["byteLength"] = json!(4u64 << 30)), &b0, "byteLength says");
    // bufferView 64 GiB past the actual 48-byte buffer with count > GLTF_MAX_VERTICES (buffer byteLength stays 48 so
    // open_gltf passes and end <= view.length, ensuring check_span's view_end > buf.len() is the sole check that fires)
    add("view_4gib_declared", &tw(&|j| {
        j["bufferViews"][0]["byteLength"] = json!(1u64 << 36);
        j["accessors"][0]["count"] = json!((1u64 << 31) + 10);
    }), &b0, "POSITION accessor reads outside its buffer");
    // POSITION count above the view (and > GLTF_MAX_VERTICES, so removing check_span's end > view.length hits the vertex cap instead)
    add("position_count_past_data", &tw(&|j| j["accessors"][0]["count"] = json!((1u64 << 31) + 10)), &b0, "POSITION accessor reads outside its buffer");
    // indices count not fitting the view
    add("index_count_past_view", &tw(&|j| j["accessors"][1]["count"] = json!(100)), &b0, "index accessor reads outside its buffer");
    // GLB container: BIN chunk length past EOF, chunk header cut in the middle, header total length mismatch, 4 GiB BIN claim
    let good = good_glb();
    let jl = u32::from_le_bytes(good[12..16].try_into().unwrap()) as usize;
    let bin_hdr = 20 + jl;
    let mut v = good.clone();
    v[bin_hdr..bin_hdr + 4].copy_from_slice(&0xffff_fff0u32.to_le_bytes());
    out.push(("bin_chunk_len_past_eof.glb".into(), write(d, "bin_chunk_len_past_eof.glb", &v), "BIN chunk length"));
    let mut v = good.clone();
    v.truncate(bin_hdr + 6);
    let n = v.len() as u32;
    v[8..12].copy_from_slice(&n.to_le_bytes());
    out.push(("bin_chunk_hdr_cut.glb".into(), write(d, "bin_chunk_hdr_cut.glb", &v), "BIN chunk header truncated"));
    let mut v = good.clone();
    v.truncate(bin_hdr + 8 + 10);
    out.push(("glb_cut_in_bin.glb".into(), write(d, "glb_cut_in_bin.glb", &v), "GLB header length"));
    // valid chunks with 4 extra trailing bytes so ONLY the GLB header total length check fails
    let mut v = good.clone();
    v.extend_from_slice(&[0u8; 4]);
    out.push(("glb_trailing_bytes.glb".into(), write(d, "glb_trailing_bytes.glb", &v), "GLB header length"));
    out.push(("glb_just_magic.glb".into(), write(d, "glb_just_magic.glb", b"glTF"), "GLB header truncated"));
    out.push(("glb_json_len_zero.glb".into(), {
        let mut v = good.clone();
        v[12..16].copy_from_slice(&0u32.to_le_bytes());
        write(d, "glb_json_len_zero.glb", &v)
    }, ""));
    // JSON chunk with invalid UTF-8 inside a string value
    let mut v = good.clone();
    let pos = v.windows(5).position(|w| w == b"asset").unwrap();
    v[pos] = 0xC3; // lone lead byte
    v[pos + 1] = 0x28;
    out.push(("json_bad_utf8_in_key.glb".into(), write(d, "json_bad_utf8_in_key.glb", &v), ""));
    // external buffers: path escape, absolute, symlink escape, 4 GiB sparse file (declared > actual file size)
    let sub = d.join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    write(d, "outside.bin", &b0);
    let ext = |name: &str, uri: &str, want: &'static str, out: &mut Vec<(String, PathBuf, &'static str)>| {
        let mut js = js0.clone();
        js["buffers"][0]["uri"] = json!(uri);
        let p = write(&sub, &format!("{name}.gltf"), &serde_json::to_vec(&js).unwrap());
        out.push((format!("sub/{name}.gltf"), p, want));
    };
    ext("escape_dotdot", "../outside.bin", "'..' component", &mut out);
    ext("escape_dotdot_encoded", "%2e%2e/outside.bin", "'..' component", &mut out);
    ext("escape_absolute", &d.join("outside.bin").to_string_lossy(), "absolute path", &mut out);
    #[cfg(unix)]
    {
        let link = sub.join("link_out.bin");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(d.join("outside.bin"), &link).unwrap();
        ext("escape_symlink", "link_out.bin", "resolves outside the directory through a symlink", &mut out);
    }
    let big = std::fs::File::create(sub.join("big.bin")).unwrap();
    big.set_len(1 << 20).unwrap();
    let mut js = js0.clone();
    js["buffers"][0]["uri"] = json!("big.bin");
    js["buffers"][0]["byteLength"] = json!(4u64 << 30);
    out.push(("sub/ext_4gib_declared_1mib_file.gltf".into(),
        write(&sub, "ext_4gib_declared_1mib_file.gltf", &serde_json::to_vec(&js).unwrap()), "byteLength says"));
    // bad base64 variants
    for (tag, uri) in [("b64_bad_char", "data:application/octet-stream;base64,AAAA$AAA"), ("b64_bad_pad", "data:application/octet-stream;base64,A==="),
        ("b64_len_1", "data:application/octet-stream;base64,A"), ("data_no_comma", "data:application/octet-stream;base64")]
    {
        let mut js = js0.clone();
        js["buffers"][0]["uri"] = json!(uri);
        out.push((format!("{tag}.gltf"), write(d, &format!("{tag}.gltf"), &serde_json::to_vec(&js).unwrap()), "base64"));
    }
    out
}

#[test]
fn g9_malformed_gltf_cases_are_one_line_errs_without_panic() {
    let d = dir("mal");
    let cases = g9_cases(&d);
    assert!(cases.len() >= 38, "{}", cases.len());
    let mut fails = Vec::new();
    for (name, p, want) in &cases {
        for (n, r) in all_loaders(p) {
            match r {
                Ok(v) => fails.push(format!("{name} [{n}]: loaded Ok {v:?}")),
                Err(e) if !e.contains(want) || e.contains('\n') || e.is_empty() => fails.push(format!("{name} [{n}]: {e:?}")),
                Err(_) => {}
            }
        }
    }
    assert!(fails.is_empty(), "{} wrong:\n{}", fails.len(), fails.join("\n"));
}

// ---- FYM-T40 (mutant G3 of GLM-R10b): a GLB that is valid in every respect except its header version ---------------

#[test]
fn glb_header_version_other_than_2_is_a_one_line_err_in_every_loader() {
    let d = dir("ver");
    let (js, b) = tri(5125, [0, 1, 2]);
    let good = glb_bytes(&js, &b);
    // the untouched file loads (the fixture is valid), so the version field is the only defect below
    expect_ok_everywhere(&write(&d, "v2.glb", &good), 1);
    for v in [0u32, 1, 3, 0x0200_0000, u32::MAX] {
        let mut bad = good.clone();
        bad[4..8].copy_from_slice(&v.to_le_bytes());
        expect_err_everywhere(&write(&d, &format!("v{v}.glb"), &bad), "version");
    }
}
