//! FYM-T18: strict IO. Out-of-range indices are Err for obj/glb/gltf; malformed glTF containers/accessors never panic.
//! All fixtures are generated from bytes here (no binary files committed).
use fymesher_core::io::{load, load_gltf, load_obj};
use fymesher_core::TriMesh;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_iomal_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::canonicalize(&d).unwrap() // FYM-E1: canonical once, so paths built from it compare with the canonical ones the CLI uses
}

/// 3 vertices (f32 VEC3) + 3 u32 indices [0,1,2] in one buffer.
fn tri_bin(idx: [u32; 3]) -> Vec<u8> {
    let mut b = Vec::new();
    for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for x in p {
            b.extend_from_slice(&x.to_le_bytes());
        }
    }
    for i in idx {
        b.extend_from_slice(&i.to_le_bytes());
    }
    b
}

fn tri_json(buf_len: usize) -> Value {
    json!({
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "buffers": [{"byteLength": buf_len}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
            {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}
        ]
    })
}

/// Raw GLB writer; `pad_json` pads JSON with spaces to 4 bytes, `bin_claim` overrides the BIN chunk length field.
fn glb(js: &Value, bin: Option<&[u8]>, pad_json: bool, bin_claim: Option<u32>) -> Vec<u8> {
    let mut j = serde_json::to_vec(js).unwrap();
    while pad_json && !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut body = Vec::new();
    body.extend_from_slice(&(j.len() as u32).to_le_bytes());
    body.extend_from_slice(b"JSON");
    body.extend_from_slice(&j);
    if let Some(b) = bin {
        body.extend_from_slice(&bin_claim.unwrap_or(b.len() as u32).to_le_bytes());
        body.extend_from_slice(b"BIN\0");
        body.extend_from_slice(b);
    }
    let mut out = b"glTF".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&((12 + body.len()) as u32).to_le_bytes());
    out.extend(body);
    out
}

fn write(d: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = d.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

/// load() must not panic; returns its result.
fn load_no_panic(p: &Path) -> fymesher_core::Result<TriMesh> {
    std::panic::catch_unwind(|| load(p)).unwrap_or_else(|_| panic!("loader panicked on {}", p.display()))
}

// FYM-STR3: glb_out_of_range_index_is_err (index 99 and the index == n_verts edge on a GLB) was a subset of
// io_g9::gltf_out_of_range_indices_are_err_for_every_component_type_and_loader and is gone.

#[test]
fn gltf_out_of_range_index_is_err() {
    let d = tmpdir("oor_gltf");
    let mut js = tri_json(48);
    js["buffers"][0]["uri"] = Value::String(format!(
        "data:application/octet-stream;base64,{}",
        base64_std(&tri_bin([0, 1, 99]))
    ));
    let p = write(&d, "oor.gltf", &serde_json::to_vec(&js).unwrap());
    let e = load_no_panic(&p).expect_err("must be Err").to_string();
    assert!(e.contains("gltf") && e.contains("99"), "{e}");
    assert!(load_gltf(&p).is_err());
}

#[test]
fn obj_out_of_range_index_is_err() {
    // Not new behaviour: tobj 4.0.5 already returns FaceVertexOutOfBounds (main behaves the same); io.rs's own OBJ
    // index check is an unreachable backstop. This test only guards against a tobj upgrade regressing it.
    let d = tmpdir("oor_obj");
    let p = write(&d, "oor.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99\n");
    let e = load_no_panic(&p).expect_err("must be Err").to_string();
    assert!(!e.contains('\n'), "one-line message: {e}");
    assert!(load_obj(&p).is_err());
    // second model referencing past its own vertices must not silently land in another model's range
    let q = write(&d, "two.obj", b"o a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\no b\nv 5 5 5\nv 6 5 5\nv 5 6 5\nf 1 2 3\n");
    assert_eq!(load_no_panic(&q).unwrap().n_faces(), 2);
}

#[test]
fn glb_json_chunk_not_multiple_of_4_stays_lenient() {
    // glTF 2.0 spec (GLB container, "Chunks"): chunk length must be a multiple of 4 (JSON padded with 0x20).
    // Decision (T18): stay lenient. Real-world exporters emit unpadded JSON chunks and the gltf crate reads them;
    // rejecting would refuse files other viewers open. Pinned: unpadded JSON loads and yields the triangle.
    let d = tmpdir("align");
    let js = tri_json(48);
    let unpadded = glb(&js, Some(&tri_bin([0, 1, 2])), false, None);
    let jlen = u32::from_le_bytes(unpadded[12..16].try_into().unwrap());
    // make sure the fixture really is misaligned (adjust by adding a key if not)
    let (js, unpadded) = if jlen % 4 == 0 {
        let mut j2 = js.clone();
        j2["asset"]["generator"] = json!("x");
        let u = glb(&j2, Some(&tri_bin([0, 1, 2])), false, None);
        (j2, u)
    } else {
        (js, unpadded)
    };
    let _ = js;
    let jlen = u32::from_le_bytes(unpadded[12..16].try_into().unwrap());
    assert_ne!(jlen % 4, 0, "fixture must have a misaligned JSON chunk");
    let p = write(&d, "unpadded.glb", &unpadded);
    let m = load_no_panic(&p).expect("misaligned JSON chunk is accepted (lenient)");
    assert_eq!(m.n_faces(), 1);
}

#[test]
fn glb_truncated_bin_chunk_is_err() {
    let d = tmpdir("trunc_bin");
    let bin = tri_bin([0, 1, 2]);
    // BIN header claims 48 bytes, only 20 present (and total length field matches the short file)
    let p = write(&d, "a.glb", &glb(&tri_json(48), Some(&bin[..20]), true, Some(48)));
    assert!(load_no_panic(&p).is_err());
    // honest short BIN chunk: buffer.byteLength 48 but chunk holds 20
    let q = write(&d, "b.glb", &glb(&tri_json(48), Some(&bin[..20]), true, None));
    assert!(load_no_panic(&q).is_err());
}

#[test]
fn glb_accessor_offset_beyond_buffer_is_err() {
    let d = tmpdir("acc_off");
    let mut js = tri_json(48);
    js["accessors"][0]["byteOffset"] = json!(1_000_000);
    let p = write(&d, "a.glb", &glb(&js, Some(&tri_bin([0, 1, 2])), true, None));
    assert!(load_no_panic(&p).is_err());
    let mut js = tri_json(48);
    js["bufferViews"][1]["byteOffset"] = json!(1_000_000);
    let q = write(&d, "b.glb", &glb(&js, Some(&tri_bin([0, 1, 2])), true, None));
    assert!(load_no_panic(&q).is_err());
}

#[test]
fn glb_zero_length_buffer_with_nonzero_count_is_err() {
    let d = tmpdir("zero_buf");
    let p = write(&d, "a.glb", &glb(&tri_json(0), Some(&[]), true, None));
    assert!(load_no_panic(&p).is_err());
    // no BIN chunk at all while the buffer is declared
    let q = write(&d, "b.glb", &glb(&tri_json(48), None, true, None));
    assert!(load_no_panic(&q).is_err());
}

#[test]
fn glb_non_triangle_modes_are_skipped_not_err() {
    // Documented: only mode 4 (TRIANGLES) primitives are read; points/lines are skipped (not surfaces), giving an
    // empty mesh here (the CLI then reports 'has no faces'). Strips/fans (5, 6) are an Err since T18s (hostile_cases).
    let d = tmpdir("modes");
    for mode in [0, 1, 2, 3] {
        let mut js = tri_json(48);
        js["meshes"][0]["primitives"][0]["mode"] = json!(mode);
        let p = write(&d, &format!("m{mode}.glb"), &glb(&js, Some(&tri_bin([0, 1, 2])), true, None));
        let m = load_no_panic(&p).unwrap_or_else(|e| panic!("mode {mode} should be skipped, got Err: {e}"));
        assert_eq!(m.n_faces(), 0, "mode {mode}");
    }
}

#[test]
fn glb_missing_position_is_err() {
    // Pinned: the gltf crate's validation rejects a primitive without POSITION (Err, no panic).
    let d = tmpdir("nopos");
    let mut js = tri_json(48);
    js["meshes"][0]["primitives"][0]["attributes"] = json!({});
    let p = write(&d, "a.glb", &glb(&js, Some(&tri_bin([0, 1, 2])), true, None));
    assert!(load_no_panic(&p).is_err());
}

fn base64_std(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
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

/// Write the same (json, bin) as .glb and as .gltf (base64 data URI); returns both paths.
fn both(d: &Path, name: &str, js: &Value, bin: &[u8]) -> [PathBuf; 2] {
    let g = write(d, &format!("{name}.glb"), &glb(js, Some(bin), true, None));
    let mut j = js.clone();
    j["buffers"][0]["uri"] = Value::String(format!("data:application/octet-stream;base64,{}", base64_std(bin)));
    let t = write(d, &format!("{name}.gltf"), &serde_json::to_vec(&j).unwrap());
    [g, t]
}

/// Second primitive (indices accessor 2 at byte 48) with the given indices, on the same 3 vertices.
fn two_prim(idx2: [u32; 3]) -> (Value, Vec<u8>) {
    let mut js = tri_json(60);
    js["meshes"][0]["primitives"].as_array_mut().unwrap().push(json!({"attributes": {"POSITION": 0}, "indices": 2}));
    js["bufferViews"].as_array_mut().unwrap().push(json!({"buffer": 0, "byteOffset": 48, "byteLength": 12}));
    js["accessors"].as_array_mut().unwrap().push(json!({"bufferView": 2, "componentType": 5125, "count": 3, "type": "SCALAR"}));
    let mut b = tri_bin([0, 1, 2]);
    for i in idx2 {
        b.extend_from_slice(&i.to_le_bytes());
    }
    (js, b)
}

#[test]
fn glb_second_primitive_index_is_checked_against_its_own_vertices() {
    // Primitive 1 has index 7 on its own 3 vertices; the global vertex count would be 6 (main: Ok v=6 f=2, cross-wired).
    let d = tmpdir("prim2");
    let (js, b) = two_prim([0, 1, 7]);
    for p in both(&d, "oor", &js, &b) {
        let e = load_no_panic(&p).expect_err("second primitive index 7 must be Err").to_string();
        assert!(e.contains('7') && !e.contains('\n'), "{e}");
    }
    let (js, b) = two_prim([0, 1, 2]);
    for p in both(&d, "ok", &js, &b) {
        let m = load_no_panic(&p).unwrap();
        assert_eq!((m.n_verts(), m.n_faces()), (6, 2));
    }
}

#[test]
fn glb_child_node_oor_index_is_err() {
    let d = tmpdir("child");
    let mut js = tri_json(48);
    js["nodes"] = json!([{"children": [1]}, {"mesh": 0}]);
    for p in both(&d, "c", &js, &tri_bin([0, 1, 5])) {
        let e = load_no_panic(&p).expect_err("child-node OOR index must be Err").to_string();
        assert!(e.contains('5'), "{e}");
    }
    for p in both(&d, "cok", &js, &tri_bin([0, 1, 2])) {
        assert_eq!(load_no_panic(&p).unwrap().n_faces(), 1);
    }
}

#[test]
fn glb_trailing_partial_triangle_is_lenient_but_range_checked() {
    // Decision (T18r SHOULD-3): count % 3 != 0 loads (trailing indices dropped) but every index, including the
    // dropped ones, must be < vertex count.
    let d = tmpdir("tail");
    for (tail, ok) in [(0u32, true), (99, false)] {
        let mut b = tri_bin([0, 1, 2]);
        b.extend_from_slice(&tail.to_le_bytes());
        let mut js = tri_json(b.len());
        js["bufferViews"][1]["byteLength"] = json!(16);
        js["accessors"][1]["count"] = json!(4);
        for p in both(&d, &format!("t{tail}"), &js, &b) {
            let r = load_no_panic(&p);
            if ok {
                assert_eq!(r.unwrap().n_faces(), 1);
            } else {
                assert!(r.expect_err("trailing index 99 must be Err").to_string().contains("99"));
            }
        }
    }
}

const U64MAX: u64 = u64::MAX;

#[test]
fn glb_u64_overflow_offsets_and_counts_are_err_not_panic() {
    // gltf 1.4.1 panics (debug/test profile: overflow checks on) on these; io.rs validates first with checked math.
    let d = tmpdir("ovf");
    let cases: [(&str, [&str; 3], Value); 12] = [
        ("bv_off_u64max", ["bufferViews", "0", "byteOffset"], json!(U64MAX)),
        ("bv_off_2p63", ["bufferViews", "0", "byteOffset"], json!(1u64 << 63)),
        ("bv_len_u64max", ["bufferViews", "0", "byteLength"], json!(U64MAX)),
        ("acc_off_u64max", ["accessors", "0", "byteOffset"], json!(U64MAX)),
        ("acc_off_2p63", ["accessors", "0", "byteOffset"], json!(1u64 << 63)),
        ("acc_count_u64max", ["accessors", "0", "count"], json!(U64MAX)),
        ("acc_count_wrap", ["accessors", "0", "count"], json!((1u64 << 62) + 3)),
        ("idx_count_u64max", ["accessors", "1", "count"], json!(U64MAX)),
        ("idx_count_wrap", ["accessors", "1", "count"], json!((1u64 << 62) + 3)),
        ("idx_off_u64max", ["accessors", "1", "byteOffset"], json!(U64MAX)),
        ("ibv_off_u64max", ["bufferViews", "1", "byteOffset"], json!(U64MAX)),
        ("ibv_len_u64max", ["bufferViews", "1", "byteLength"], json!(U64MAX)),
    ];
    for (name, path, val) in cases {
        let mut js = tri_json(48);
        js[path[0]][path[1].parse::<usize>().unwrap()][path[2]] = val;
        for p in both(&d, name, &js, &tri_bin([0, 1, 2])) {
            let e = load_no_panic(&p).expect_err(&format!("{name} must be Err")).to_string();
            assert!(!e.contains('\n'), "{name}: {e}");
        }
    }
}

/// Sparse POSITION accessor: base view 0 (3 verts), sparse indices view 2 (u8 at byte 48), values view 3 (at 52).
fn sparse_fixture() -> (Value, Vec<u8>) {
    let mut b = tri_bin([0, 1, 2]);
    b.extend_from_slice(&[1u8, 0, 0, 0]); // sparse index [1] padded
    for x in [5.0f32, 5.0, 5.0] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    let mut js = tri_json(b.len());
    js["bufferViews"].as_array_mut().unwrap().push(json!({"buffer": 0, "byteOffset": 48, "byteLength": 4}));
    js["bufferViews"].as_array_mut().unwrap().push(json!({"buffer": 0, "byteOffset": 52, "byteLength": 12}));
    js["accessors"][0]["sparse"] = json!({
        "count": 1,
        "indices": {"bufferView": 2, "componentType": 5121},
        "values": {"bufferView": 3}
    });
    (js, b)
}

#[test]
fn glb_sparse_accessor_valid_loads_and_overflow_views_are_err() {
    let d = tmpdir("sparse");
    let (js, b) = sparse_fixture();
    for p in both(&d, "ok", &js, &b) {
        let m = load_no_panic(&p).expect("valid sparse accessor loads");
        assert_eq!((m.n_verts(), m.n_faces()), (3, 1));
        assert_eq!(m.positions[1], [5.0, 5.0, 5.0], "sparse value applied");
    }
    type Mutate = Box<dyn Fn(&mut Value)>;
    let cases: [(&str, Mutate); 5] = [
        ("sp_count_u64max", Box::new(|j| j["accessors"][0]["sparse"]["count"] = json!(U64MAX))),
        ("sp_count_wrap", Box::new(|j| j["accessors"][0]["sparse"]["count"] = json!((1u64 << 62) + 3))),
        ("sp_idx_off", Box::new(|j| j["accessors"][0]["sparse"]["indices"]["byteOffset"] = json!(U64MAX))),
        ("sp_val_off", Box::new(|j| j["accessors"][0]["sparse"]["values"]["byteOffset"] = json!(U64MAX))),
        ("sp_val_view_off", Box::new(|j| j["bufferViews"][3]["byteOffset"] = json!(U64MAX))),
    ];
    for (name, f) in cases {
        let mut j = js.clone();
        f(&mut j);
        for p in both(&d, name, &j, &b) {
            assert!(load_no_panic(&p).is_err(), "{name} must be Err");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// FYM-T18s: every hostile glTF/GLB is a one-line Err, validated before the gltf crate's reader runs.
// `hostile_cases` is the single fixture table; `FYM_HOSTILE_DIR=<dir> cargo test --test io_malformed hostile` also
// leaves the files there (used for the release-CLI run under timeout + prlimit, see the T18s hand-back).
// ---------------------------------------------------------------------------------------------------------------

/// tri_json + one view-less sparse POSITION accessor 2 (count `count`, one sparse value at index 1) on mesh 0.
fn viewless_sparse(count: Value, as_indices: bool) -> (Value, Vec<u8>) {
    let mut b = tri_bin([0, 1, 2]);
    b.extend_from_slice(&[1u8, 0, 0, 0]);
    let vals: &[u8] = if as_indices { &[0, 0, 0, 0] } else { &[0; 12] };
    b.extend_from_slice(vals);
    let mut js = tri_json(b.len());
    js["bufferViews"].as_array_mut().unwrap().push(json!({"buffer": 0, "byteOffset": 48, "byteLength": 4}));
    js["bufferViews"].as_array_mut().unwrap().push(json!({"buffer": 0, "byteOffset": 52, "byteLength": vals.len()}));
    let (ct, ty) = if as_indices { (5125, "SCALAR") } else { (5126, "VEC3") };
    let mut acc = json!({"componentType": ct, "count": count, "type": ty,
        "sparse": {"count": 1, "indices": {"bufferView": 2, "componentType": 5121}, "values": {"bufferView": 3}}});
    if !as_indices {
        acc["min"] = json!([0, 0, 0]);
        acc["max"] = json!([1, 1, 0]);
    }
    js["accessors"].as_array_mut().unwrap().push(acc);
    if as_indices {
        js["meshes"][0]["primitives"][0]["indices"] = json!(2);
    } else {
        js["meshes"][0]["primitives"][0]["attributes"]["POSITION"] = json!(2);
        js["meshes"][0]["primitives"][0].as_object_mut().unwrap().remove("indices");
    }
    (js, b)
}

/// A GLB with a raw (already serialised) JSON chunk.
fn glb_raw_json(j: &[u8], bin: Option<&[u8]>) -> Vec<u8> {
    let mut v = j.to_vec();
    while !v.len().is_multiple_of(4) {
        v.push(b' ');
    }
    let mut body = Vec::new();
    body.extend_from_slice(&(v.len() as u32).to_le_bytes());
    body.extend_from_slice(b"JSON");
    body.extend_from_slice(&v);
    if let Some(b) = bin {
        body.extend_from_slice(&(b.len() as u32).to_le_bytes());
        body.extend_from_slice(b"BIN\0");
        body.extend_from_slice(b);
    }
    let mut out = b"glTF".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&((12 + body.len()) as u32).to_le_bytes());
    out.extend(body);
    out
}

/// Every hostile fixture: (name, file, substring the Err message must contain). Written into `d`.
fn hostile_cases(d: &Path) -> Vec<(String, PathBuf, &'static str)> {
    let mut out: Vec<(String, PathBuf, &'static str)> = Vec::new();
    let tb = tri_bin([0, 1, 2]);
    let mut add_both = |name: &str, js: &Value, b: &[u8], want: &'static str| {
        for p in both(d, name, js, b) {
            out.push((p.file_name().unwrap().to_string_lossy().into(), p, want));
        }
    };
    let tweak = |f: &dyn Fn(&mut Value)| {
        let mut js = tri_json(48);
        f(&mut js);
        js
    };
    // MUST-1: view-less sparse accessor with an unbounded count (POSITION and index), plus sparse count > count
    for (tag, c) in [("2p28p1", json!((1u64 << 28) + 1)), ("2p33", json!(1u64 << 33)), ("2p40", json!(1u64 << 40)),
        ("2p62", json!(1u64 << 62)), ("u64max", json!(U64MAX))]
    {
        let (js, b) = viewless_sparse(c.clone(), false);
        add_both(&format!("sparse_nobase_pos_{tag}"), &js, &b, "has no bufferView and count");
        let (js, b) = viewless_sparse(c, true);
        add_both(&format!("sparse_nobase_idx_{tag}"), &js, &b, "has no bufferView and count");
    }
    let (mut js, b) = viewless_sparse(json!(3), false);
    js["accessors"][2]["sparse"]["count"] = json!(4);
    add_both("sparse_count_gt_count", &js, &b, "sparse count 4 > accessor count 3");
    // MUST-2: accessor componentType / type / normalized
    for (tag, acc, key, val, want) in [
        ("idx_float", 1, "componentType", json!(5126), "index accessor 1 is FLOAT SCALAR, expected UNSIGNED_BYTE"),
        ("idx_short", 1, "componentType", json!(5122), "index accessor 1 is SHORT SCALAR"),
        ("idx_byte", 1, "componentType", json!(5120), "index accessor 1 is BYTE SCALAR"),
        ("idx_vec3", 1, "type", json!("VEC3"), "index accessor 1 is UNSIGNED_INT VEC3"),
        ("pos_u16", 0, "componentType", json!(5123), "POSITION accessor 0 is UNSIGNED_SHORT VEC3, expected FLOAT VEC3"),
        ("pos_vec2", 0, "type", json!("VEC2"), "POSITION accessor 0 is FLOAT VEC2"),
        ("pos_scalar", 0, "type", json!("SCALAR"), "POSITION accessor 0 is FLOAT SCALAR"),
        ("pos_vec4", 0, "type", json!("VEC4"), "POSITION accessor 0 is FLOAT VEC4"),
    ] {
        let js = tweak(&|j| j["accessors"][acc][key] = val.clone());
        add_both(tag, &js, &tb, want);
    }
    let js = tweak(&|j| {
        j["accessors"][0]["componentType"] = json!(5121);
        j["accessors"][0]["normalized"] = json!(true);
    });
    add_both("pos_u8_normalized", &js, &tb, "POSITION accessor 0 is normalized UNSIGNED_BYTE VEC3");
    for (mode, want) in [(5, "mode TRIANGLE_STRIP; only TRIANGLES"), (6, "mode TRIANGLE_FAN; only TRIANGLES")] {
        let js = tweak(&|j| j["meshes"][0]["primitives"][0]["mode"] = json!(mode));
        add_both(&format!("mode_{mode}"), &js, &tb, want);
    }
    // MUST-3 (REV-T18r): attribute accessor index out of range (panicked in gltf-json validation), node graph
    let js = tweak(&|j| j["meshes"][0]["primitives"][0]["attributes"]["POSITION"] = json!(99));
    add_both("pos_acc_oor", &js, &tb, "attribute POSITION names accessor 99 of 2");
    let js = tweak(&|j| j["accessors"] = json!([]));
    add_both("zero_accessors", &js, &tb, "attribute POSITION names accessor 0 of 0");
    let js = tweak(&|j| j["nodes"] = json!([{"mesh": 0, "children": [0]}]));
    add_both("node_selfcycle", &js, &tb, "lists node 0 as a root, but it is a child of node 0");
    let js = tweak(&|j| j["nodes"] = json!([{"mesh": 0, "children": [1]}, {"children": [0]}]));
    add_both("node_cycle2", &js, &tb, "lists node 0 as a root, but it is a child of node 1");
    let js = tweak(&|j| j["nodes"] = json!([{"children": [1, 2]}, {"children": [2]}, {"mesh": 0}]));
    add_both("node_two_parents", &js, &tb, "node 2 is a child of both node 0 and node 1");
    // sweep: strides, spans, alignment, buffers
    let js = tweak(&|j| j["bufferViews"][0]["byteStride"] = json!(8));
    add_both("stride_lt_elem", &js, &tb, "POSITION accessor byteStride 8 < element size 12");
    let mut b = tb.clone();
    b.resize(36 + 16 + 12, 0);
    let js = tweak(&|j| {
        j["buffers"][0]["byteLength"] = json!(64);
        j["bufferViews"][0]["byteLength"] = json!(52);
        j["bufferViews"][0]["byteStride"] = json!(14);
        j["bufferViews"][1]["byteOffset"] = json!(52);
    });
    add_both("stride_not_multiple", &js, &b, "byteStride 14 is not a multiple of its component size 4");
    let js = tweak(&|j| j["bufferViews"][0]["byteLength"] = json!(1000));
    add_both("view_past_buffer", &js, &tb, "POSITION accessor reads outside its buffer");
    // positions at byte 2 (unaligned for f32), indices moved to the aligned byte 40: only the POSITION start is wrong
    let mut b = vec![0u8; 2];
    b.extend_from_slice(&tb[..36]);
    b.extend_from_slice(&[0, 0]);
    b.extend_from_slice(&tb[36..48]);
    assert_eq!(b.len(), 52);
    let js = tweak(&|j| {
        j["buffers"][0]["byteLength"] = json!(52);
        j["bufferViews"][0]["byteLength"] = json!(38);
        j["accessors"][0]["byteOffset"] = json!(2);
        j["bufferViews"][1]["byteOffset"] = json!(40);
    });
    add_both("acc_offset_unaligned", &js, &b, "POSITION accessor data is not aligned to its component size 4");
    let js = tweak(&|j| j["bufferViews"][0]["buffer"] = json!(5));
    add_both("buffer_index_oor", &js, &tb, "invalid glTF: bufferViews[0].buffer: Index out of bounds");
    // sparse: unsorted / beyond
    let (mut js, mut b) = sparse_fixture();
    b[48] = 7;
    js["accessors"][0]["sparse"]["count"] = json!(1);
    add_both("sparse_idx_beyond", &js, &b, "sparse index 7 out of order or >= count 3");
    // FYM-STR3 I4: the off-by-one edge, index == accessor count (3) is already out of range
    let (mut js, mut b) = sparse_fixture();
    b[48] = 3;
    js["accessors"][0]["sparse"]["count"] = json!(1);
    add_both("sparse_idx_equal_count", &js, &b, "sparse index 3 out of order or >= count 3");
    let (mut js, mut b) = sparse_fixture();
    b[48] = 2;
    b[49] = 1;
    b.extend_from_slice(&[0u8; 12]);
    js["buffers"][0]["byteLength"] = json!(b.len());
    js["bufferViews"][3]["byteLength"] = json!(24);
    js["accessors"][0]["sparse"]["count"] = json!(2);
    add_both("sparse_idx_unsorted", &js, &b, "sparse index 1 out of order");
    // total vertex cap (2^31): a view-less sparse POSITION of 2^16 vertices (inside the zero-fill budget, FYM-T25)
    // instanced by 32769 nodes (2^31 + 2^16); counted during the walk, so the Err comes before anything is allocated
    let (mut js, b) = viewless_sparse(json!(1u64 << 16), false);
    let mut nodes = vec![json!({"children": (1..=32769).collect::<Vec<u32>>()})];
    nodes.extend((0..32769).map(|_| json!({"mesh": 0})));
    js["nodes"] = Value::Array(nodes);
    add_both("instanced_over_cap", &js, &b, "scene has more than 2147483648 vertices");
    // FYM-T18t MUST-1: a scene listing the same root many times (spec: scene.nodes items are unique). The reviewer's
    // amplification files: 65536 x a root with 255 POINTS-mesh children (aborted at 2.5 GB on T18s), the 1 M-root
    // variant with 15 children, and the same with a TRIANGLES mesh
    let amp = |reps: usize, kids: u32, mode: Option<u32>| {
        let mut js = tri_json(48);
        if let Some(m) = mode {
            js["meshes"][0]["primitives"][0]["mode"] = json!(m);
        }
        let mut nodes = vec![json!({"children": (1..=kids).collect::<Vec<u32>>()})];
        nodes.extend((0..kids).map(|_| json!({"mesh": 0})));
        js["nodes"] = Value::Array(nodes);
        js["scenes"] = json!([{"nodes": vec![0; reps]}]);
        js
    };
    add_both("amp_points_root_x65k_255", &amp(1 << 16, 255, Some(0)), &tb, "scene 0 lists node 0 more than once");
    add_both("amp_points_root_x1M", &amp(1 << 20, 15, Some(0)), &tb, "scene 0 lists node 0 more than once");
    add_both("amp_tris_root_x1M", &amp(1 << 20, 15, None), &tb, "scene 0 lists node 0 more than once");
    let js = tweak(&|j| j["scenes"] = json!([{"nodes": [0, 0]}]));
    add_both("scene_dup_root", &js, &tb, "scene 0 lists node 0 more than once (scene roots must be unique)");
    // SHOULD-1: quantized POSITION with KHR_mesh_quantization only in extensionsUsed: the Err names the extension
    let js = tweak(&|j| {
        j["accessors"][0]["componentType"] = json!(5122);
        j["accessors"][0]["normalized"] = json!(true);
        j["extensionsUsed"] = json!(["KHR_mesh_quantization"]);
    });
    add_both("pos_quantized_used", &js, &tb, "normalized SHORT VEC3, expected FLOAT VEC3 (KHR_mesh_quantization is not supported: re-export with float positions");
    // node visit cap: 5000 scenes (no default) all listing the root of a 4000-node chain
    let mut nodes: Vec<Value> = (1..4000).map(|i| json!({"children": [i]})).collect();
    nodes.push(json!({}));
    let js = tweak(&|j| {
        j.as_object_mut().unwrap().remove("scene");
        j["nodes"] = Value::Array(nodes.clone());
        j["scenes"] = Value::Array((0..5000).map(|_| json!({"nodes": [0]})).collect());
    });
    add_both("node_visit_cap", &js, &tb, "scene graph walk exceeds 16777216 node visits");
    // deeply nested JSON in a parsed value (accessor min): serde_json's recursion limit, not a stack overflow
    let mut j = serde_json::to_string(&tri_json(48)).unwrap();
    j = j.replacen("\"min\":[0,0,0]", &format!("\"min\":{}{}", "[".repeat(100_000), "]".repeat(100_000)), 1);
    assert!(j.len() > 200_000);
    out.push(("deep_json.glb".into(), write(d, "deep_json.glb", &glb_raw_json(j.as_bytes(), Some(&tb))), "invalid JSON: recursion limit"));
    // GLB container lies
    let good = glb(&tri_json(48), Some(&tb), true, None);
    let mut long = good.clone();
    long.extend_from_slice(&[0; 8]);
    let mut lie = |name: &str, bytes: Vec<u8>, want: &'static str| {
        let p = write(d, &format!("{name}.glb"), &bytes);
        out.push((format!("{name}.glb"), p, want));
    };
    lie("glb_len_longer_than_file", { let mut v = good.clone(); v[8..12].copy_from_slice(&(good.len() as u32 + 100).to_le_bytes()); v }, "GLB header length");
    lie("glb_len_u32max", { let mut v = good.clone(); v[8..12].copy_from_slice(&u32::MAX.to_le_bytes()); v }, "GLB header length 4294967295 != file size");
    lie("glb_len_shorter_than_file", long, "GLB header length");
    lie("glb_len_lt_12", { let mut v = good.clone(); v[8..12].copy_from_slice(&3u32.to_le_bytes()); v }, "GLB header length 3");
    lie("glb_header_truncated", good[..10].to_vec(), "GLB header truncated (10 of 12 bytes)");
    lie("glb_version_1", { let mut v = good.clone(); v[4] = 1; v }, "GLB version 1 unsupported");
    let fix_len = |mut v: Vec<u8>| { let n = v.len() as u32; v[8..12].copy_from_slice(&n.to_le_bytes()); v };
    lie("glb_json_chunk_len_past_end", { let mut v = good.clone(); v[12..16].copy_from_slice(&0x7fff_ffffu32.to_le_bytes()); v }, "GLB JSON chunk length 2147483647 runs past the end");
    lie("glb_json_chunk_wrong_type", { let mut v = good.clone(); v[16..20].copy_from_slice(b"BIN\0"); v }, "first GLB chunk is 'BIN\\0', expected 'JSON'");
    lie("glb_bin_chunk_wrong_type", { let mut v = good.clone(); let jl = u32::from_le_bytes(v[12..16].try_into().unwrap()) as usize; v[20 + jl + 4..20 + jl + 8].copy_from_slice(b"XYZW"); v }, "second GLB chunk is 'XYZW', expected 'BIN'");
    lie("glb_bin_chunk_header_cut", fix_len(good[..good.len() - 48 - 4].to_vec()), "GLB BIN chunk header truncated");
    lie("glb_no_bin_chunk", glb(&tri_json(48), None, true, None), "refers to the GLB BIN chunk, which is missing");
    lie("glb_json_not_utf8", glb_raw_json(&[0xff, 0xfe, b'{', b'}'], Some(&tb)), "invalid JSON");
    // buffers: data URI not base64, external file missing / short / a directory / a device, bad percent-encoding,
    // unsupported scheme
    let gltf_with_uri = |name: &str, uri: &str| -> PathBuf {
        let mut js = tri_json(48);
        js["buffers"][0]["uri"] = json!(uri);
        write(d, &format!("{name}.gltf"), &serde_json::to_vec(&js).unwrap())
    };
    let mut ext = |name: &str, uri: &str, want: &'static str| {
        let p = gltf_with_uri(name, uri);
        out.push((format!("{name}.gltf"), p, want));
    };
    ext("uri_not_base64", "data:application/octet-stream;base64,@@@not base64@@@", "buffer 0 data: URI is not valid base64");
    ext("uri_missing_file", "does_not_exist.bin", "buffer 0 file");
    std::fs::write(d.join("short.bin"), &tb[..20]).unwrap();
    ext("uri_short_file", "short.bin", "buffer 0 holds 20 bytes, byteLength says 48");
    std::fs::create_dir_all(d.join("adir.bin")).unwrap();
    ext("uri_directory", "adir.bin", "is not a regular file");
    ext("uri_dev_zero", "file:///dev/zero", "buffer 0 uri 'file:///dev/zero' refused: scheme");
    ext("uri_bad_percent", "%FF%FE.bin", "not valid percent-encoded UTF-8");
    ext("uri_http", "http://example.invalid/x.bin", "buffer 0 uri 'http://example.invalid/x.bin' refused: scheme");
    out
}

#[test]
fn hostile_gltf_files_are_one_line_errs() {
    let d = match std::env::var_os("FYM_HOSTILE_DIR") {
        Some(p) => {
            let p = PathBuf::from(p);
            std::fs::create_dir_all(&p).unwrap();
            p
        }
        None => tmpdir("hostile"),
    };
    let cases = hostile_cases(&d);
    assert!(cases.len() > 60, "{}", cases.len());
    let mut fails = Vec::new();
    for (name, p, want) in &cases {
        match load_no_panic(p) {
            Ok(m) => fails.push(format!("{name}: loaded Ok (v={} f={})", m.n_verts(), m.n_faces())),
            Err(e) => {
                let e = e.to_string();
                let fmt = if name.ends_with(".glb") { "glb" } else { "gltf" };
                if !e.contains(want) || e.contains('\n') || !(e.contains(fmt) || e.starts_with("io:")) {
                    fails.push(format!("{name}: want {want:?}, got {e:?}"));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{} of {} hostile cases wrong:\n{}", fails.len(), cases.len(), fails.join("\n"));
    // Early-stop checks independent of wall-clock time: duplicate scene roots are rejected before hitting the visit cap,
    // and the visit cap stops the walk at the configured limit.
    {
        use fymesher_core::io::{load_gltf_with, GltfLimits};
        let lim_dup = GltfLimits { max_vertices: 1 << 31, max_node_visits: 300 };
        let e_dup = load_gltf_with(&d.join("amp_points_root_x65k_255.glb"), lim_dup).unwrap_err().to_string();
        assert!(e_dup.contains("lists node 0 more than once"), "{e_dup}");
        let lim_vis = GltfLimits { max_vertices: 1 << 31, max_node_visits: 100 };
        let e_vis = load_gltf_with(&d.join("node_visit_cap.glb"), lim_vis).unwrap_err().to_string();
        assert!(e_vis.contains("exceeds 100 node visits"), "{e_vis}");
    }
}

#[test]
fn hostile_like_but_valid_files_load() {
    let d = tmpdir("valid_edge");
    let tb = tri_bin([0, 1, 2]);
    // view-less sparse POSITION (zero-filled base) within the cap: [0,0,0], [5,5,5], [0,0,0]
    let (mut js, mut b) = viewless_sparse(json!(3), false);
    b[52..64].copy_from_slice(&[5.0f32, 5.0, 5.0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    js["accessors"][2]["max"] = json!([5, 5, 5]);
    for p in both(&d, "viewless", &js, &b) {
        let m = load_no_panic(&p).unwrap();
        assert_eq!(m.positions, vec![[0.0; 3], [5.0; 3], [0.0; 3]], "{}", p.display());
        assert_eq!(m.n_faces(), 1);
    }
    // an image whose bufferView lies outside the buffer: images are never read, the mesh loads (REV-T18r MUST-3a)
    let mut js = tri_json(48);
    js["bufferViews"].as_array_mut().unwrap().push(json!({"buffer": 0, "byteOffset": 40, "byteLength": 1000}));
    js["images"] = json!([{"bufferView": 2, "mimeType": "image/png"}]);
    for p in both(&d, "image_oor", &js, &tb) {
        assert_eq!(load_no_panic(&p).unwrap().n_faces(), 1, "{}", p.display());
    }
    // a 200k-deep node chain ending in the mesh: explicit stack, no recursion
    let mut nodes: Vec<Value> = (1..200_000).map(|i| json!({"children": [i]})).collect();
    nodes.push(json!({"mesh": 0, "translation": [1, 2, 3]}));
    let mut js = tri_json(48);
    js["nodes"] = Value::Array(nodes);
    for p in both(&d, "chain200k", &js, &tb) {
        let m = load_no_panic(&p).unwrap();
        assert_eq!(m.positions[1], [2.0, 2.0, 3.0]);
    }
    // 1e6 empty nodes in one scene: Ok, empty mesh, linear in node count
    let empty_scene_glb = |tag: &str, n: usize| {
        let mut js = tri_json(48);
        js["nodes"] = Value::Array((0..n).map(|_| json!({})).collect());
        js["scenes"] = json!([{"nodes": (0..n as u32).collect::<Vec<u32>>()}]);
        write(&d, &format!("empty_{tag}.glb"), &glb(&js, Some(&tb), true, None))
    };
    let min3 = |p: &Path| -> std::time::Duration {
        (0..3)
            .map(|_| {
                let t0 = std::time::Instant::now();
                assert_eq!(load_no_panic(p).unwrap().n_faces(), 0);
                t0.elapsed()
            })
            .min()
            .unwrap()
    };
    let p_n = empty_scene_glb("20k", 20_000);
    let p_4n = empty_scene_glb("80k", 80_000);
    let t_n = min3(&p_n).as_secs_f64().max(1e-6);
    let t_4n = min3(&p_4n).as_secs_f64();
    assert!(t_4n < 12.0 * t_n, "empty-node scene walk scaled super-linearly: {t_n:.4}s -> {t_4n:.4}s ({:.2}x)", t_4n / t_n);
    let mut js = tri_json(48);
    js["nodes"] = Value::Array((0..1_000_000).map(|_| json!({})).collect());
    js["scenes"] = json!([{"nodes": (0..1_000_000).collect::<Vec<u32>>()}]);
    let p = write(&d, "empty1e6.glb", &glb(&js, Some(&tb), true, None));
    assert_eq!(load_no_panic(&p).unwrap().n_faces(), 0);
    // points / lines primitives next to a triangle primitive are skipped (documented), the triangle loads
    let mut js = tri_json(48);
    for mode in [0, 1, 2, 3] {
        js["meshes"][0]["primitives"].as_array_mut().unwrap().push(json!({"attributes": {"POSITION": 0}, "mode": mode}));
    }
    for p in both(&d, "mixed_modes", &js, &tb) {
        assert_eq!(load_no_panic(&p).unwrap().n_faces(), 1);
    }
    // relative external buffer with a percent-encoded name (an absolute file: URI is refused since FYM-T25, see
    // buffer_uris_stay_in_the_gltf_directory)
    std::fs::write(d.join("my mesh.bin"), &tb).unwrap();
    let mut js = tri_json(48);
    js["buffers"][0]["uri"] = json!("my%20mesh.bin");
    let p = write(&d, "ext_rel.gltf", &serde_json::to_vec(&js).unwrap());
    assert_eq!(load_no_panic(&p).unwrap().n_faces(), 1);
    js["buffers"][0]["uri"] = json!(format!("file://{}", d.join("my mesh.bin").display()));
    let p = write(&d, "ext_abs.gltf", &serde_json::to_vec(&js).unwrap());
    assert!(load_no_panic(&p).unwrap_err().to_string().contains("refused: scheme"));
    // GLB BIN chunk longer than buffer.byteLength (trailing bytes ignored)
    let mut b = tb.clone();
    b.extend_from_slice(&[0xAB; 16]);
    let p = write(&d, "bin_longer.glb", &glb(&tri_json(48), Some(&b), true, None));
    assert_eq!(load_no_panic(&p).unwrap().n_faces(), 1);
    // non-finite positions load as is; the CLI rejects them ("NaN/inf coordinates"), as on main
    let mut b = tb.clone();
    b[12..16].copy_from_slice(&f32::NAN.to_le_bytes());
    b[24..28].copy_from_slice(&f32::INFINITY.to_le_bytes());
    for p in both(&d, "nonfinite", &tri_json(48), &b) {
        let m = load_no_panic(&p).unwrap();
        assert!(m.positions[1][0].is_nan() && m.positions[2][0].is_infinite());
    }
    // a node translation that overflows f32 (1e39 -> inf, NaN after the transform) loads too; same CLI rejection
    let mut js = tri_json(48);
    js["nodes"][0]["translation"] = json!([1e39, 0, 0]);
    for p in both(&d, "node_inf", &js, &tb) {
        assert!(!load_no_panic(&p).unwrap().positions[0][0].is_finite());
    }
    // FYM-T18t SHOULD-3: a scene without `nodes` is an empty scene (glTF 2.0: optional; gltf-json 1.4 requires it).
    // Blender writes one for a second scene with nothing selected: default scene 0 has the mesh, scene 1 is bare.
    for (tag, scenes, scene, faces) in [
        ("bare_second", json!([{"name": "Scene", "nodes": [0]}, {"name": "Second"}]), Some(0), 1),
        ("bare_default", json!([{"name": "Scene"}]), Some(0), 0),
        ("bare_nodefault", json!([{}, {"nodes": [0]}]), None, 1),
    ] {
        let mut js = tri_json(48);
        js["scenes"] = scenes;
        match scene {
            Some(i) => js["scene"] = json!(i),
            None => {
                js.as_object_mut().unwrap().remove("scene");
            }
        }
        for p in both(&d, tag, &js, &tb) {
            assert_eq!(load_no_panic(&p).unwrap().n_faces(), faces, "{}", p.display());
        }
    }
    // the same root in two scenes (no default scene: all scenes load) is valid and loads twice, as on main
    let mut js = tri_json(48);
    js.as_object_mut().unwrap().remove("scene");
    js["scenes"] = json!([{"nodes": [0]}, {"nodes": [0]}]);
    for p in both(&d, "root_in_two_scenes", &js, &tb) {
        assert_eq!(load_no_panic(&p).unwrap().n_faces(), 2, "{}", p.display());
    }
    // deeply nested JSON in `extras` (kept raw, skipped without recursion by serde_json): loads
    let mut j = serde_json::to_string(&tri_json(48)).unwrap();
    j.insert_str(1, &format!("\"extras\": {}{},", "[".repeat(100_000), "]".repeat(100_000)));
    let p = write(&d, "deep_extras.glb", &glb_raw_json(j.as_bytes(), Some(&tb)));
    assert_eq!(load_no_panic(&p).unwrap().n_faces(), 1);
}

#[test]
fn interleaved_stride_positions_load_exactly() {
    // [P, N] interleaved, byteStride 24, u16 indices; and [N, P] with accessor byteOffset 12 into the same layout
    let quad = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    for (tag, pos_first) in [("pn", true), ("np", false)] {
        let d = tmpdir(&format!("inter_{tag}"));
        let mut b = Vec::new();
        for p in quad {
            let n = [0.0f32, 0.0, 1.0];
            let (a, c) = if pos_first { (p, n) } else { (n, p) };
            for x in a.iter().chain(c.iter()) {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        for i in [0u16, 1, 2, 0, 2, 3] {
            b.extend_from_slice(&i.to_le_bytes());
        }
        let js = json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 2}, "indices": 1}]}],
            "buffers": [{"byteLength": b.len()}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 96, "byteStride": 24},
                            {"buffer": 0, "byteOffset": 96, "byteLength": 12}],
            "accessors": [
                {"bufferView": 0, "byteOffset": if pos_first { 0 } else { 12 }, "componentType": 5126, "count": 4,
                 "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
                {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"},
                {"bufferView": 0, "byteOffset": if pos_first { 12 } else { 0 }, "componentType": 5126, "count": 4, "type": "VEC3"}
            ]
        });
        for p in both(&d, tag, &js, &b) {
            let m = load_no_panic(&p).unwrap();
            let want: Vec<[f64; 3]> = quad.iter().map(|p| p.map(|x| x as f64)).collect();
            assert_eq!(m.positions, want, "{}", p.display());
            assert_eq!(m.triangles, vec![[0, 1, 2], [0, 2, 3]]);
        }
    }
}

/// FYM-T18t MUST-1(a): 65536 scenes (no default scene, so all are walked) share a root with 255 POINTS-mesh children:
/// 16.7 M node visits (just inside the visit cap) and no triangles. Nothing is kept per visit: Ok, empty mesh. The
/// memory side (T18s kept 16.7 M instances, 2.5 GB) is pinned by the CLI test under prlimit.
/// The POINTS-primitive fixtures pin that the file loads and yields an empty mesh and the timing ratios; they do NOT
/// detect a bypass of the `mesh_contribution` cache (T34 mutant run: still green, the skipped POINTS primitives cost
/// next to nothing). The cache is pinned deterministically by the view-less zero-fill budget below (TRIANGLES fixture).
#[test]
fn shared_root_points_amplification_loads_empty() {
    let d = tmpdir("amp_scenes");
    let mut js = tri_json(48);
    js["meshes"][0]["primitives"][0]["mode"] = json!(0);
    js.as_object_mut().unwrap().remove("scene");
    let mut nodes = vec![json!({"children": (1..=255).collect::<Vec<u32>>()})];
    nodes.extend((0..255).map(|_| json!({"mesh": 0})));
    js["nodes"] = Value::Array(nodes);
    js["scenes"] = Value::Array((0..65536).map(|_| json!({"nodes": [0]})).collect());
    // Linear scaling in scene count (N vs 4N) and per-mesh contribution caching (many primitives across many scenes)
    let make_amp = |tag: &str, n_scenes: usize, kids: u32, n_prims: usize| {
        let mut js = tri_json(48);
        js["meshes"][0]["primitives"] = Value::Array(
            (0..n_prims).map(|_| json!({"attributes": {"POSITION": 0}, "indices": 1, "mode": 0})).collect(),
        );
        js.as_object_mut().unwrap().remove("scene");
        let nodes = if kids == 0 {
            vec![json!({"mesh": 0})]
        } else {
            let mut v = vec![json!({"children": (1..=kids).collect::<Vec<u32>>()})];
            v.extend((0..kids).map(|_| json!({"mesh": 0})));
            v
        };
        js["nodes"] = Value::Array(nodes);
        js["scenes"] = Value::Array((0..n_scenes).map(|_| json!({"nodes": [0]})).collect());
        write(&d, &format!("amp_{tag}.glb"), &glb(&js, Some(&tri_bin([0, 1, 2])), true, None))
    };
    let min3 = |p: &Path| -> std::time::Duration {
        (0..3)
            .map(|_| {
                let t0 = std::time::Instant::now();
                let m = load_no_panic(p).unwrap();
                assert_eq!((m.n_verts(), m.n_faces()), (0, 0));
                t0.elapsed()
            })
            .min()
            .unwrap()
    };
    let p_c1 = make_amp("cache1", 1, 0, 4096);
    let p_c64 = make_amp("cache1024", 1024, 0, 4096);
    let tc1 = min3(&p_c1).as_secs_f64().max(1e-6);
    let tc64 = min3(&p_c64).as_secs_f64();
    // cached: 1024 visits cost ~the file size; uncached: 1024 x 4096 primitive validations (>> 40x)
    assert!(tc64 < 40.0 * tc1, "mesh_contribution not cached across visits: {tc1:.4}s -> {tc64:.4}s ({:.2}x)", tc64 / tc1);
    let p_s = make_amp("1k", 1024, 255, 1);
    let p_4s = make_amp("4k", 4096, 255, 1);
    let ts = min3(&p_s).as_secs_f64().max(1e-6);
    let t4s = min3(&p_4s).as_secs_f64();
    assert!(t4s < 12.0 * ts, "shared-root scenes scaled super-linearly: {ts:.4}s -> {t4s:.4}s ({:.2}x)", t4s / ts);
    let p = write(&d, "amp.glb", &glb(&js, Some(&tri_bin([0, 1, 2])), true, None));
    let m = load_no_panic(&p).unwrap();
    assert_eq!((m.n_verts(), m.n_faces()), (0, 0));
    // Cache pin that FAILS on a bypass (T34): 1024 instances of one mesh whose POSITION is a view-less accessor of 100
    // elements. Cached: the zero-fill budget is charged once (100 <= 65536). Uncached: 1024 x 100 = 102400 > 65536 -> Err.
    let (mut vjs, vb) = viewless_sparse(json!(100), false);
    let mut nodes = vec![json!({"children": (1..=1024).collect::<Vec<u32>>()})];
    nodes.extend((0..1024).map(|_| json!({"mesh": 0})));
    vjs["nodes"] = Value::Array(nodes);
    for p in both(&d, "cache_pin", &vjs, &vb) {
        let m = load_no_panic(&p).unwrap();
        assert_eq!(m.n_verts(), 1024 * 100, "{}", p.display());
    }
}

/// FYM-T18t MUST-1(b) / MUST-2: the vertex total is counted during the walk and the cap Err comes as soon as it is
/// passed: 2000 root nodes instancing a 3-vertex triangle, vertex cap 16, visit cap 1000. Counting after the walk
/// would hit the visit cap first. At the cap exactly it loads.
#[test]
fn vertex_cap_is_checked_during_the_walk() {
    use fymesher_core::io::{load_gltf_with, GltfLimits, GLTF_MAX_VERTICES};
    assert_eq!(GltfLimits::default(), GltfLimits { max_vertices: 1 << 31, max_node_visits: 1 << 24 });
    assert_eq!(GLTF_MAX_VERTICES, 2_147_483_648);
    let d = tmpdir("vcap");
    let roots = |n: usize| {
        let mut js = tri_json(48);
        js["nodes"] = Value::Array((0..n).map(|_| json!({"mesh": 0})).collect());
        js["scenes"] = json!([{"nodes": (0..n).collect::<Vec<usize>>()}]);
        js
    };
    let lim = GltfLimits { max_vertices: 16, max_node_visits: 1000 };
    for p in both(&d, "r2000", &roots(2000), &tri_bin([0, 1, 2])) {
        let e = load_gltf_with(&p, lim).expect_err("over the vertex cap").to_string();
        assert!(e.contains("scene has more than 16 vertices"), "{e}");
    }
    let lim = GltfLimits { max_vertices: 6, max_node_visits: 1000 };
    for p in both(&d, "r2", &roots(2), &tri_bin([0, 1, 2])) {
        assert_eq!(load_gltf_with(&p, lim).unwrap().n_verts(), 6, "at the cap loads");
    }
    for p in both(&d, "r3", &roots(3), &tri_bin([0, 1, 2])) {
        assert!(load_gltf_with(&p, lim).unwrap_err().to_string().contains("more than 6 vertices"));
    }
}

/// FYM-T25 (D3 P3): an external buffer URI must name a file inside the glTF file's own directory (or below it). Refused
/// with a one-line Err naming the URI: absolute paths, `..` components (also percent-encoded), any scheme but data:,
/// a NUL, and a path that leaves the directory through a symlink. Plain relative names in subdirectories, symlinks
/// that stay inside, a glTF opened through a symlinked directory and data: URIs load.
#[test]
fn buffer_uris_stay_in_the_gltf_directory() {
    let d = tmpdir("uri_scope");
    let tb = tri_bin([0, 1, 2]);
    let model = d.join("model");
    let outside = d.join("outside");
    std::fs::create_dir_all(model.join("sub")).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("secret.bin"), &tb).unwrap();
    std::fs::write(model.join("sub").join("tri.bin"), &tb).unwrap();
    std::fs::write(model.join("tri.bin"), &tb).unwrap();
    let secret = outside.join("secret.bin");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&secret, model.join("link_out.bin")).unwrap();
        std::os::unix::fs::symlink(&outside, model.join("dir_out")).unwrap();
        std::os::unix::fs::symlink(model.join("sub").join("tri.bin"), model.join("link_in.bin")).unwrap();
        std::os::unix::fs::symlink("sub/tri.bin", model.join("link_in_rel.bin")).unwrap();
        std::os::unix::fs::symlink(&model, d.join("alias")).unwrap();
    }
    let with_uri = |dir: &Path, name: &str, uri: &str| -> PathBuf {
        let mut js = tri_json(48);
        js["buffers"][0]["uri"] = json!(uri);
        let gl = if name.ends_with(".glb") { glb(&js, None, true, None) } else { serde_json::to_vec(&js).unwrap() };
        write(dir, name, &gl)
    };
    let abs = secret.to_str().unwrap().to_string();
    let mut refused: Vec<(&str, String, &str)> = vec![
        ("abs.gltf", abs.clone(), "absolute path"),
        ("abs.glb", abs.clone(), "absolute path"),
        ("abs_pct.gltf", abs.replace('/', "%2F"), "absolute path"),
        ("dotdot.gltf", "../outside/secret.bin".into(), "'..' component"),
        ("dotdot_mid.gltf", "sub/../../outside/secret.bin".into(), "'..' component"),
        ("dotdot_inside.gltf", "sub/../tri.bin".into(), "'..' component"),
        ("pct_dotdot.gltf", "%2e%2e/outside/secret.bin".into(), "'..' component"),
        ("pct_dotdot_upper.gltf", "%2E%2E%2Foutside%2Fsecret.bin".into(), "'..' component"),
        ("file_abs.gltf", format!("file://{abs}"), "scheme"),
        ("file_rel.gltf", "file:tri.bin".into(), "scheme"),
        ("ftp.gltf", "ftp://h/x.bin".into(), "scheme"),
        ("nul_pct.gltf", "tri.bin%00.png".into(), "NUL"),
        ("nul_raw.gltf", "tri.bin\u{0}x".into(), "NUL"),
    ];
    if cfg!(unix) {
        refused.push(("link_out.gltf", "link_out.bin".into(), "outside the directory"));
        refused.push(("dir_out.gltf", "dir_out/secret.bin".into(), "outside the directory"));
        refused.push(("dir_out.glb", "dir_out/secret.bin".into(), "outside the directory"));
    }
    let mut fails = Vec::new();
    for (name, uri, want) in &refused {
        let p = with_uri(&model, name, uri);
        match load_no_panic(&p) {
            Ok(m) => fails.push(format!("{name}: loaded Ok (f={})", m.n_faces())),
            Err(e) => {
                let e = e.to_string();
                let shown = uri.escape_debug().to_string();
                let fmt = if name.ends_with(".glb") { "glb:" } else { "gltf:" };
                if !e.contains(want) || !e.contains(&format!("buffer 0 uri '{shown}' refused")) || e.contains('\n') || !e.contains(fmt) {
                    fails.push(format!("{name}: want {want:?} naming {shown:?}, got {e:?}"));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{} of {} wrong:\n{}", fails.len(), refused.len(), fails.join("\n"));
    // these load (1 triangle each)
    let mut ok: Vec<(&str, String)> = vec![
        ("plain.gltf", "tri.bin".into()),
        ("plain.glb", "tri.bin".into()),
        ("sub.gltf", "sub/tri.bin".into()),
        ("sub_dot.gltf", "./sub/tri.bin".into()),
        ("sub_pct.gltf", "sub%2Ftri.bin".into()),
        ("data.gltf", format!("data:application/octet-stream;base64,{}", base64_std(&tb))),
    ];
    if cfg!(unix) {
        ok.push(("link_in.gltf", "link_in.bin".into()));
        ok.push(("link_in_rel.gltf", "link_in_rel.bin".into()));
    }
    for (name, uri) in &ok {
        let p = with_uri(&model, name, uri);
        let m = load_no_panic(&p).unwrap_or_else(|e| panic!("{name} ({uri}) must load: {e}"));
        assert_eq!(m.n_faces(), 1, "{name}");
    }
    // the glTF opened through a symlinked directory: its buffers resolve against that directory and load
    if cfg!(unix) {
        let p = d.join("alias").join("sub.gltf");
        assert_eq!(load_no_panic(&p).unwrap().n_faces(), 1);
    }
    // a relative path to the glTF itself (with `..` in it) is fine: only buffer URIs are restricted
    let cwd = std::env::current_dir().unwrap();
    let rel = pathdiff_rel(&model.join("sub.gltf"), &cwd);
    assert_eq!(load_no_panic(&rel).unwrap().n_faces(), 1, "{}", rel.display());
    // a long hostile URI is shown escaped and shortened, still on one line
    let long = format!("../{}\n", "a".repeat(5000));
    let e = load_no_panic(&with_uri(&model, "long.gltf", &long)).unwrap_err().to_string();
    assert!(e.contains("'..' component") && !e.contains('\n') && e.len() < 600, "{} {e}", e.len());
}

/// Relative path from `base` to `p` (both absolute), for the bare-relative-path case above.
fn pathdiff_rel(p: &Path, base: &Path) -> PathBuf {
    let (pc, bc): (Vec<_>, Vec<_>) = (p.components().collect(), base.components().collect());
    let common = pc.iter().zip(&bc).take_while(|(a, b)| a == b).count();
    let mut out = PathBuf::new();
    for _ in common..bc.len() {
        out.push("..");
    }
    for c in &pc[common..] {
        out.push(c);
    }
    out
}

/// FYM-T25 (D3 P3, `mh32`): an accessor without a bufferView is zero-filled (plus its sparse entries), so nothing in
/// the file backs its elements. Their sum over every primitive that reads them (each mesh once) is bounded by
/// max(GLTF_VIEWLESS_FLOOR = 65,536, the bytes of the glTF file plus its external buffers). The audit's 600-byte file
/// (sparse POSITION, count 2^28) cost 6.3 GB; it is now refused before anything is allocated.
#[test]
fn viewless_accessors_are_bounded_by_file_size() {
    use fymesher_core::io::GLTF_VIEWLESS_FLOOR;
    assert_eq!(GLTF_VIEWLESS_FLOOR, 65_536);
    let d = tmpdir("viewless_budget");
    // the audit's file, verbatim shape: count 2^28 (= the per-accessor cap, so only the budget refuses it)
    let mh32 = r#"{"asset": {"version": "2.0"}, "buffers": [{"byteLength": 48, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAEAAAACAAAA"}], "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 12}], "accessors": [{"componentType": 5126, "count": 268435456, "type": "VEC3", "sparse": {"count": 1, "indices": {"bufferView": 1, "componentType": 5125}, "values": {"bufferView": 0}}, "min": [0, 0, 0], "max": [1, 1, 0]}, {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}], "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0}"#;
    let p = write(&d, "mh32.gltf", mh32.as_bytes());
    let e = load_no_panic(&p).expect_err("mh32 must be refused").to_string();
    assert!(e.contains("POSITION accessor 0 has no bufferView and count 268435456") && e.contains("zero-filled"), "{e}");
    assert!(e.contains("> limit 65536") && !e.contains('\n'), "{e}");
    // at the floor: loads (POSITION, no indices: 65536 vertices, 21845 triangles); one over: refused
    let (js, b) = viewless_sparse(json!(65_536), false);
    for p in both(&d, "at_floor", &js, &b) {
        let m = load_no_panic(&p).unwrap();
        assert_eq!((m.n_verts(), m.n_faces()), (65_536, 21_845), "{}", p.display());
    }
    let (js, b) = viewless_sparse(json!(65_537), false);
    for p in both(&d, "floor_plus_1", &js, &b) {
        let e = load_no_panic(&p).unwrap_err().to_string();
        assert!(e.contains("has no bufferView and count 65537") && e.contains("zero-filled"), "{e}");
    }
    // index accessor without a bufferView counts too
    let (js, b) = viewless_sparse(json!(65_538), true);
    for p in both(&d, "idx_over", &js, &b) {
        let e = load_no_panic(&p).unwrap_err().to_string();
        assert!(e.contains("index accessor 2 has no bufferView and count 65538"), "{e}");
    }
    // summed over primitives: two primitives reading the same 40000-element view-less accessor = 80000 > 65536
    let (mut js, b) = viewless_sparse(json!(40_000), false);
    let prim = js["meshes"][0]["primitives"][0].clone();
    js["meshes"][0]["primitives"].as_array_mut().unwrap().push(prim);
    for p in both(&d, "two_prims", &js, &b) {
        let e = load_no_panic(&p).unwrap_err().to_string();
        assert!(e.contains("zero-filled elements 80000 > limit 65536"), "{e}");
    }
    // ... but each mesh is counted once, not once per instance (instancing is bounded by the vertex cap)
    let (mut js, b) = viewless_sparse(json!(40_000), false);
    js["nodes"] = json!([{"children": [1, 2]}, {"mesh": 0}, {"mesh": 0}]);
    for p in both(&d, "two_instances", &js, &b) {
        assert_eq!(load_no_panic(&p).unwrap().n_verts(), 80_000, "{}", p.display());
    }
    // the bound grows with the file: 100,000 elements in a GLB of > 100,000 bytes (padding in an unused buffer) load
    let (mut js, mut b) = viewless_sparse(json!(100_000), false);
    b.resize(b.len() + 120_000, 0);
    js["buffers"][0]["byteLength"] = json!(b.len());
    let p = write(&d, "big_file.glb", &glb(&js, Some(&b), true, None));
    assert!(std::fs::metadata(&p).unwrap().len() > 100_000);
    assert_eq!(load_no_panic(&p).unwrap().n_verts(), 100_000);
    // external buffer bytes count as file bytes too (.gltf next to a 120 KB .bin)
    js["buffers"][0]["uri"] = json!("big.bin");
    std::fs::write(d.join("big.bin"), &b).unwrap();
    let p = write(&d, "big_ext.gltf", &serde_json::to_vec(&js).unwrap());
    assert_eq!(load_no_panic(&p).unwrap().n_verts(), 100_000);
}
