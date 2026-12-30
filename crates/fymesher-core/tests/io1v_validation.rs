//! FYM-IO1v second-model validation tests for PLY (`io_ply`) and default-path glTF texture extensions (`io::open_gltf`):
//! - red-first defect killers (duplicate elements / properties / format lines, empty-property 2^31 element counts,
//!   odd-length `texcoord` face lists, 1- and 2-vertex degenerate PLY face lists, dual `source` + out-of-range
//!   `EXT_texture_webp.source`, empty `{}` glTF image objects);
//! - mutant killers (exact binary list-length byte bound off-by-one in both directions, signed `char`/`int` face
//!   indices vs unsigned on >= 256 vertices, `EXT_texture_webp.source` bounds check, exact weld preserving UV & skin
//!   corner tables across coincident 3D seam vertices).

use fymesher_core::attrs::clean::weld_attrs;
use fymesher_core::attrs::skin::{GltfSkinSource, SkinW};
use fymesher_core::attrs::{load_attrs, WedgeAttrs};
use fymesher_core::io::load;
use fymesher_core::TriMesh;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_io1v_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(d: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = d.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

fn err_of<T: std::fmt::Debug>(r: fymesher_core::Result<T>) -> String {
    let e = r.expect_err("expected an error").to_string();
    assert!(!e.contains('\n'), "error must be one line: {e}");
    e
}

fn make_glb(js: &Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(js).unwrap();
    while !j.len().is_multiple_of(4) {
        j.push(b' ');
    }
    let mut bb = bin.to_vec();
    while !bb.len().is_multiple_of(4) {
        bb.push(0);
    }
    let mut body = Vec::new();
    body.extend_from_slice(&(j.len() as u32).to_le_bytes());
    body.extend_from_slice(b"JSON");
    body.extend_from_slice(&j);
    body.extend_from_slice(&(bb.len() as u32).to_le_bytes());
    body.extend_from_slice(b"BIN\0");
    body.extend_from_slice(&bb);
    let mut out = b"glTF".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&((12 + body.len()) as u32).to_le_bytes());
    out.extend(body);
    out
}

fn tri_bin() -> Vec<u8> {
    let mut b = Vec::new();
    for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        p.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
    }
    for t in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
        t.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
    }
    for i in [0u32, 1, 2] {
        b.extend_from_slice(&i.to_le_bytes());
    }
    b.extend_from_slice(b"RIFF");
    b
}

fn base_webp_json() -> Value {
    json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["EXT_texture_webp"],
        "extensionsRequired": ["EXT_texture_webp"],
        "buffers": [{"byteLength": 76}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 24},
            {"buffer": 0, "byteOffset": 60, "byteLength": 12},
            {"buffer": 0, "byteOffset": 72, "byteLength": 4}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5125, "count": 3, "type": "SCALAR"}
        ],
        "images": [{"bufferView": 3, "mimeType": "image/webp"}],
        "textures": [{"extensions": {"EXT_texture_webp": {"source": 0}}}],
        "materials": [{"name": "m", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0
    })
}

#[test]
fn io1v_ply_rejects_duplicate_headers_empty_elements_and_sub3_faces() {
    let d = tmpdir("ply_hdr");
    let base = "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n\
                element face 2\nproperty list uchar int vertex_indices\nend_header\n\
                0 0 0\n1 0 0\n1 1 0\n0 1 0\n3 0 1 2\n3 0 2 3\n";

    // Duplicate `element face`
    let dup_face = "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
                    element face 1\nproperty list uchar int vertex_indices\n\
                    element face 1\nproperty list uchar int vertex_indices\nend_header\n\
                    0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n3 0 2 1\n";
    let e = err_of(load(&write(&d, "dup_face.ply", dup_face.as_bytes())));
    assert!(e.contains("duplicate element 'face'"), "{e}");

    // Duplicate `element vertex`
    let dup_vert = "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
                    element vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
                    element face 1\nproperty list uchar int vertex_indices\nend_header\n\
                    0 0 0\n1 0 0\n0 1 0\n0 0 1\n1 0 1\n0 1 1\n3 0 1 2\n";
    let e = err_of(load(&write(&d, "dup_vert.ply", dup_vert.as_bytes())));
    assert!(e.contains("duplicate element 'vertex'"), "{e}");

    // Duplicate `property` within element
    let dup_prop = base.replace("property float y\n", "property float x\nproperty float y\n");
    let e = err_of(load(&write(&d, "dup_prop.ply", dup_prop.as_bytes())));
    assert!(e.contains("duplicate property 'x'"), "{e}");

    // Duplicate `format` line (mixed endianness claim)
    let dup_fmt = base.replace("format ascii 1.0\n", "format binary_little_endian 1.0\nformat binary_big_endian 1.0\n");
    let e = err_of(load(&write(&d, "dup_fmt.ply", dup_fmt.as_bytes())));
    assert!(e.contains("duplicate 'format'"), "{e}");

    // Trailing garbage on `format` line
    let extra_fmt = base.replace("format ascii 1.0\n", "format ascii 1.0 binary_big_endian\n");
    let e = err_of(load(&write(&d, "extra_fmt.ply", extra_fmt.as_bytes())));
    assert!(e.contains("unsupported format"), "{e}");

    // Empty-property element with 2^31 entries (must fail immediately, zero O(2^31) loop)
    let empty_el = base.replace("end_header\n", "element junk 2147483648\nend_header\n");
    let e = err_of(load(&write(&d, "empty_el.ply", empty_el.as_bytes())));
    assert!(e.contains("no properties"), "{e}");

    // 1-vertex and 2-vertex face lists alongside a valid triangle must be rejected
    let face1 = base.replace("3 0 2 3\n", "1 0\n");
    let e1 = err_of(load(&write(&d, "face1.ply", face1.as_bytes())));
    assert!(e1.contains("face 1 has 1 vertices"), "{e1}");

    let face2 = base.replace("3 0 2 3\n", "2 0 2\n");
    let e2 = err_of(load(&write(&d, "face2.ply", face2.as_bytes())));
    assert!(e2.contains("face 1 has 2 vertices"), "{e2}");

    // Regular 255-gon face list (`uchar` max = 255) loads 253 triangles cleanly
    let mut ply255 = String::from(
        "ply\nformat ascii 1.0\nelement vertex 255\nproperty float x\nproperty float y\nproperty float z\n\
         element face 1\nproperty list uchar int vertex_indices\nend_header\n",
    );
    for k in 0..255 {
        let a = (k as f64) * std::f64::consts::TAU / 255.0;
        ply255 += &format!("{:.6} {:.6} 0\n", a.cos(), a.sin());
    }
    ply255.push_str("255");
    for k in 0..255 {
        ply255 += &format!(" {k}");
    }
    ply255.push('\n');
    let m255 = load(&write(&d, "p255.ply", ply255.as_bytes())).unwrap();
    assert_eq!((m255.n_verts(), m255.n_faces()), (255, 253));
}

#[test]
fn io1v_ply_texcoord_odd_count_rejected_and_odd_property_order_accepted() {
    let d = tmpdir("ply_tc");
    // Odd texcoord count 7 on a 3-vertex face (previously 7/2 == 3 == idx.len() passed silently!)
    let odd7 = "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
                element face 1\nproperty list uchar int vertex_indices\nproperty list uchar float texcoord\nend_header\n\
                0 0 0\n1 0 0\n0 1 0\n3 0 1 2 7 0 0 1 0 0 1 0.5\n";
    let e = err_of(load_attrs(&write(&d, "odd7.ply", odd7.as_bytes())));
    assert!(e.contains("texcoord list"), "{e}");

    // Properties in odd order: `z, t, y, s, x` on vertex and `texcoord` BEFORE `vertex_indices` on face
    let odd_order = "ply\nformat ascii 1.0\nelement vertex 3\n\
                     property float z\nproperty float t\nproperty float y\nproperty float s\nproperty float x\n\
                     element face 1\nproperty list uchar float texcoord\nproperty uchar tag\nproperty list uchar int vertex_indices\n\
                     end_header\n\
                     0 0 0 0 0\n0 0 0 1 1\n0 1 1 0 0\n\
                     6 0.25 0.5 0.75 0.5 0.25 1.0 9 3 0 1 2\n";
    let (m, w) = load_attrs(&write(&d, "odd_order.ply", odd_order.as_bytes())).unwrap();
    assert_eq!(m.positions, vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    assert_eq!(w.uv0, vec![[0.25, 0.5], [0.75, 0.5], [0.25, 1.0]]);
}

#[test]
fn io1v_ply_binary_list_bound_exact_and_signed_index_not_unsigned() {
    let d = tmpdir("ply_bounds");
    // 1. Exact binary list-length byte bound killer (kills BOTH `need >= remaining` AND `need > remaining + 1`!):
    // Header: 3 vertices (3 * 12 = 36 bytes) + 1 face (`uchar` count + `int32` items = 1 + 12 = 13 bytes).
    let hdr = b"ply\nformat binary_little_endian 1.0\nelement vertex 3\n\
                property float x\nproperty float y\nproperty float z\n\
                element face 1\nproperty list uchar int vertex_indices\nend_header\n";
    let mut exact = hdr.to_vec();
    for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        p.iter().for_each(|x| exact.extend_from_slice(&x.to_le_bytes()));
    }
    exact.push(3u8);
    for i in [0i32, 1, 2] {
        exact.extend_from_slice(&i.to_le_bytes());
    }
    // Exact EOF fit (`need == 12 == body.remaining()`): must succeed (kills `>` -> `>=` mutant!)
    let m = load(&write(&d, "exact.ply", &exact)).unwrap();
    assert_eq!(m.n_faces(), 1);

    // 1 byte short (`need == 12`, `body.remaining() == 11`), with `-99i32` in the first 4 bytes so if `list_len`
    // fails to reject upfront (`need > body.remaining() + 1` mutant!), item 0 fails with "names vertex -99" instead
    // of `list_len`'s "truncated"!
    let mut short1 = hdr.to_vec();
    for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        p.iter().for_each(|x| short1.extend_from_slice(&x.to_le_bytes()));
    }
    short1.push(3u8);
    short1.extend_from_slice(&(-99i32).to_le_bytes());
    short1.extend_from_slice(&(-99i32).to_le_bytes());
    short1.extend_from_slice(&[0u8, 0, 0]); // 4 + 4 + 3 = 11 bytes (1 short of 12)
    let e = err_of(load(&write(&d, "short1.ply", &short1)));
    assert!(e.contains("truncated"), "list_len must catch 1-byte truncation before reading items: {e}");

    // 2. Signed `char` (`i8`) negative index `0xFF` (-1) on a 256-vertex mesh:
    // If treated as unsigned `u8` (`255`), `255 < 256` would be IN RANGE and load! Must be rejected as `-1`.
    let hdr256 = b"ply\nformat binary_little_endian 1.0\nelement vertex 256\n\
                   property float x\nproperty float y\nproperty float z\n\
                   element face 1\nproperty list uchar char vertex_indices\nend_header\n";
    let mut b256 = hdr256.to_vec();
    for k in 0..256u32 {
        for x in [(k % 16) as f32, (k / 16) as f32, 0.0f32] {
            b256.extend_from_slice(&x.to_le_bytes());
        }
    }
    b256.extend_from_slice(&[3u8, 0u8, 1u8, 0xFFu8]); // 0xFF = -1i8
    let e256 = err_of(load(&write(&d, "i8_neg.ply", &b256)));
    assert!(e256.contains("names vertex -1 of 256"), "{e256}");

    // Same in ASCII: `char` property cannot accept `200` (overflows signed i8 `-128..=127`)
    let mut a256 = String::from(
        "ply\nformat ascii 1.0\nelement vertex 256\nproperty float x\nproperty float y\nproperty float z\n\
         element face 1\nproperty list uchar char vertex_indices\nend_header\n",
    );
    for k in 0..256 {
        a256 += &format!("{} {} 0\n", k % 16, k / 16);
    }
    a256.push_str("3 0 1 200\n");
    let ea = err_of(load(&write(&d, "i8_ascii_overflow.ply", a256.as_bytes())));
    assert!(ea.contains("outside -128..=127"), "{ea}");
}

#[test]
fn io1v_gltf_extension_source_validated_even_with_fallback_source_and_empty_image_refused() {
    let d = tmpdir("gltf_ext");
    // 1. Both `source` (0, valid) and `EXT_texture_webp.source` (99, out of range) present: must fail on BOTH paths!
    let mut j = base_webp_json();
    j["extensionsRequired"] = json!([]);
    j["textures"][0] = json!({"source": 0, "extensions": {"EXT_texture_webp": {"source": 99}}});
    let p_oob = write(&d, "dual_oob.glb", &make_glb(&j, &tri_bin()));
    let ed = err_of(load(&p_oob));
    assert!(ed.contains("EXT_texture_webp") && ed.contains("99"), "default path must validate extension source: {ed}");
    let ea = err_of(load_attrs(&p_oob));
    assert!(ea.contains("99"), "{ea}");

    // Negative extension source with valid fallback `source`
    let mut j_neg = base_webp_json();
    j_neg["extensionsRequired"] = json!([]);
    j_neg["textures"][0] = json!({"source": 0, "extensions": {"EXT_texture_webp": {"source": -1}}});
    let p_neg = write(&d, "dual_neg.glb", &make_glb(&j_neg, &tri_bin()));
    assert!(load(&p_neg).is_err());
    assert!(load_attrs(&p_neg).is_err());

    // 2. Empty `{}` image object (neither `uri` nor `bufferView`): refused on BOTH paths
    let mut j_empty_im = base_webp_json();
    j_empty_im["images"] = json!([{}]);
    let p_empty = write(&d, "empty_img.glb", &make_glb(&j_empty_im, &tri_bin()));
    let e_im = err_of(load(&p_empty));
    assert!(e_im.contains("images[0]"), "{e_im}");
    assert!(load_attrs(&p_empty).is_err());
}

#[test]
fn io1v_exact_weld_keeps_distinct_uv_normal_colour_and_skin_across_coincident_seam() {
    // Two triangles meeting along x=0 with duplicated coincident vertices (0,0,0) and (0,1,0),
    // carrying distinct UVs, normals, colours AND skin weights on each side of the seam.
    let mut m = TriMesh {
        positions: vec![
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.5, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.5, 0.0],
        ],
        triangles: vec![[0, 2, 1], [3, 4, 5]],
    };
    let s0 = SkinW { joints: [0, 0, 0, 0, 0, 0, 0, 0], weights: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] };
    let s1 = SkinW { joints: [1, 0, 0, 0, 0, 0, 0, 0], weights: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] };
    let mut w = WedgeAttrs {
        uv0: vec![[0.2, 0.0], [0.0, 0.5], [0.2, 1.0], [0.8, 0.0], [0.8, 1.0], [1.0, 0.5]],
        normal: vec![[0.0, 0.0, 1.0]; 3].into_iter().chain(vec![[0.0, 0.0, -1.0]; 3]).collect(),
        color0: vec![[1.0, 0.0, 0.0, 1.0]; 3].into_iter().chain(vec![[0.0, 0.0, 1.0, 1.0]; 3]).collect(),
        skin: vec![s0, s0, s0, s1, s1, s1],
        skin_src: Some(Arc::new(GltfSkinSource {
            sets: 1,
            skin: json!({"joints": [1, 2]}),
            n_joints: 2,
            ibm: vec![[0.0; 16]; 2],
            nodes: vec![json!({"name": "m"}), json!({"name": "j0"}), json!({"name": "j1"})],
            roots: vec![0, 1, 2],
            animations: Vec::new(),
            accessors: Vec::new(),
        })),
        ..Default::default()
    };
    let w_before = w.clone();
    weld_attrs(&mut m, &mut w, 0.0).unwrap();
    // 3D positions welded from 6 -> 4 vertices, sharing the seam edge
    assert_eq!(m.n_verts(), 4);
    assert_eq!(m.n_faces(), 2);
    // Every single per-corner UV, normal, colour, and skin weight is untouched across the welded seam!
    assert_eq!(w.uv0, w_before.uv0);
    assert_eq!(w.normal, w_before.normal);
    assert_eq!(w.color0, w_before.color0);
    assert_eq!(w.skin, w_before.skin);
}
