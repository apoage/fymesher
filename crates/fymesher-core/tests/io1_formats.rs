//! FYM-IO1: input formats that blocked real files. (1) a GLB whose textures name their image only inside
//! `EXT_texture_webp` / `KHR_texture_basisu` (TRELLIS.2 output) loads on the default path; compressed geometry is
//! refused naming the extension. (2) Stanford PLY in (ascii, binary little / big endian), hostile cases bounded.
//! Every fixture is generated here from bytes.

use fymesher_core::attrs::{load_attrs, WedgeAttrs};
use fymesher_core::io::{load, load_checked, load_obj};
use fymesher_core::registry::Registry;
use fymesher_core::TriMesh;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_io1_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn err_of<T: std::fmt::Debug>(r: fymesher_core::Result<T>) -> String {
    r.expect_err("expected an error").to_string()
}

// ------------------------------------------------------------------ (1) glTF texture-extension sources

fn glb(js: &Value, bin: &[u8]) -> Vec<u8> {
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

/// One triangle (positions, UVs, u32 indices) + 4 bytes standing in for an image (never decoded on these paths).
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

/// A TRELLIS.2-shaped GLB: the texture's image index lives only in `extensions.<ext>.source`, the extension is
/// required, the image is a bufferView with a mime type we do not decode.
fn texture_ext_json(ext: &str, mime: &str) -> Value {
    json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": [ext],
        "extensionsRequired": [ext],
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
        "images": [{"bufferView": 3, "mimeType": mime}],
        "textures": [{"extensions": {ext: {"source": 0}}}],
        "materials": [{"name": "m", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0
    })
}

fn write(d: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = d.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

#[test]
fn io1_webp_and_basisu_texture_sources_load_on_the_default_path() {
    let d = tmpdir("webp");
    for (ext, mime) in [("EXT_texture_webp", "image/webp"), ("KHR_texture_basisu", "image/ktx2")] {
        let p = write(&d, &format!("{ext}.glb"), &glb(&texture_ext_json(ext, mime), &tri_bin()));
        // main refused this with `textures[0].source: Missing data; extensionsRequired[0] = "<ext>": Unsupported extension`
        let m = load(&p).unwrap_or_else(|e| panic!("{ext}: {e}"));
        assert_eq!((m.n_verts(), m.n_faces()), (3, 1), "{ext}");
        // the registry path the CLI uses
        let m2 = load_checked(&p, &Registry::builtin()).unwrap();
        assert_eq!(m2.triangles, m.triangles);
        // the attribute path keeps UVs and the material, and carries the texture JSON with its extension source
        let (ma, w) = load_attrs(&p).unwrap();
        assert_eq!(ma.triangles, m.triangles);
        assert_eq!(w.uv0.len(), 3);
        assert_eq!(w.materials.len(), 1);
        assert!(w.gltf_src.is_some(), "{ext}: material source carried");
    }
}

#[test]
fn io1_texture_without_any_source_is_still_refused() {
    let d = tmpdir("nosrc");
    let mut j = texture_ext_json("EXT_texture_webp", "image/webp");
    j["textures"][0] = json!({});
    let e = err_of(load(&write(&d, "a.glb", &glb(&j, &tri_bin()))));
    assert!(e.contains("textures[0].source"), "{e}");
    // an extension source naming an image that does not exist is not resolved either
    let mut j = texture_ext_json("EXT_texture_webp", "image/webp");
    j["textures"][0]["extensions"]["EXT_texture_webp"]["source"] = json!(5);
    let e = err_of(load(&write(&d, "b.glb", &glb(&j, &tri_bin()))));
    assert!(e.contains("textures[0].source"), "{e}");
}

#[test]
fn io1_unknown_or_compressed_required_extensions_are_refused_by_name() {
    let d = tmpdir("compr");
    for ext in ["KHR_draco_mesh_compression", "EXT_meshopt_compression"] {
        let mut j = texture_ext_json("EXT_texture_webp", "image/webp");
        j["extensionsUsed"] = json!(["EXT_texture_webp", ext]);
        j["extensionsRequired"] = json!(["EXT_texture_webp", ext]);
        let e = err_of(load(&write(&d, &format!("{ext}.glb"), &glb(&j, &tri_bin()))));
        assert!(e.contains("compressed: not supported") && e.contains(ext), "{e}");
    }
    let mut j = texture_ext_json("EXT_texture_webp", "image/webp");
    j["extensionsUsed"] = json!(["EXT_texture_webp", "VENDOR_x"]);
    j["extensionsRequired"] = json!(["EXT_texture_webp", "VENDOR_x"]);
    let e = err_of(load(&write(&d, "v.glb", &glb(&j, &tri_bin()))));
    assert!(e.contains("VENDOR_x") && e.contains("Unsupported extension"), "{e}");
    // §5.14: required must be a subset of used
    let mut j = texture_ext_json("EXT_texture_webp", "image/webp");
    j["extensionsUsed"] = json!([]);
    let e = err_of(load(&write(&d, "u.glb", &glb(&j, &tri_bin()))));
    assert!(e.contains("not in extensionsUsed"), "{e}");
    // a compression extension that is only USED (fallback buffers present) is no reason to refuse
    let mut j = texture_ext_json("EXT_texture_webp", "image/webp");
    j["extensionsUsed"] = json!(["EXT_texture_webp", "EXT_meshopt_compression"]);
    assert_eq!(load(&write(&d, "w.glb", &glb(&j, &tri_bin()))).unwrap().n_faces(), 1);
}

// ------------------------------------------------------------------ (2) PLY

/// A unit square (quad) + a triangle on top, with normals, uchar colours, s/t UVs, an unused `confidence` property
/// and an extra `edge` element (both skipped).
const PLY_ASCII: &str = "ply
format ascii 1.0
comment made by FYM-IO1
element vertex 5
property float x
property float y
property float z
property float nx
property float ny
property float nz
property uchar red
property uchar green
property uchar blue
property float confidence
property float s
property float t
element face 2
property list uchar int vertex_indices
element edge 1
property int vertex1
property int vertex2
end_header
0 0 0 0 0 1 255 0 0 0.5 0 0
1 0 0 0 0 1 0 255 0 0.5 1 0
1 1 0 0 0 1 0 0 255 0.5 1 1
0 1 0 0 0 1 255 255 255 0.5 0 1
0.5 2 0 0 0 1 0 0 0 0.5 0.5 2
4 0 1 2 3
3 3 2 4
0 1
";

#[derive(Clone, Copy)]
enum Endian {
    Le,
    Be,
}

/// The same content as [`PLY_ASCII`], binary.
fn ply_binary(e: Endian) -> Vec<u8> {
    let fmt = match e {
        Endian::Le => "binary_little_endian",
        Endian::Be => "binary_big_endian",
    };
    let head = PLY_ASCII.split("end_header\n").next().unwrap().replace("format ascii 1.0", &format!("format {fmt} 1.0"));
    let mut b = format!("{head}end_header\n").into_bytes();
    let f32b = |b: &mut Vec<u8>, x: f32| match e {
        Endian::Le => b.extend_from_slice(&x.to_le_bytes()),
        Endian::Be => b.extend_from_slice(&x.to_be_bytes()),
    };
    let i32b = |b: &mut Vec<u8>, x: i32| match e {
        Endian::Le => b.extend_from_slice(&x.to_le_bytes()),
        Endian::Be => b.extend_from_slice(&x.to_be_bytes()),
    };
    let body = PLY_ASCII.split("end_header\n").nth(1).unwrap();
    let lines: Vec<Vec<f64>> = body.lines().map(|l| l.split_whitespace().map(|t| t.parse().unwrap()).collect()).collect();
    for v in &lines[..5] {
        for &x in &v[..6] {
            f32b(&mut b, x as f32);
        }
        for &x in &v[6..9] {
            b.push(x as u8);
        }
        for &x in &v[9..12] {
            f32b(&mut b, x as f32);
        }
    }
    for f in &lines[5..7] {
        b.push(f[0] as u8);
        for &x in &f[1..] {
            i32b(&mut b, x as i32);
        }
    }
    for &x in &lines[7] {
        i32b(&mut b, x as i32);
    }
    b
}

/// Replace text inside the (ASCII) header of a binary PLY, body bytes untouched.
fn header_replace(b: &[u8], from: &str, to: &str) -> Vec<u8> {
    let end = b.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
    let mut out = std::str::from_utf8(&b[..end]).unwrap().replace(from, to).into_bytes();
    out.extend_from_slice(&b[end..]);
    out
}

fn check_square_plus_tri(m: &TriMesh, w: Option<&WedgeAttrs>) {
    assert_eq!(m.n_verts(), 5);
    assert_eq!(m.positions[4], [0.5, 2.0, 0.0]);
    // the quad is triangulated as OBJ's would be (convex: tobj's fan), then the triangle
    assert_eq!(m.triangles, vec![[0, 1, 2], [0, 2, 3], [3, 2, 4]]);
    if let Some(w) = w {
        assert_eq!(w.uv0, vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0], [0.5, 2.0]]);
        assert_eq!(w.normal.len(), 9);
        assert!(w.normal.iter().all(|n| *n == [0.0, 0.0, 1.0]));
        assert_eq!(w.color0[0], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(w.color0[2], [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(w.color0[8], [0.0, 0.0, 0.0, 1.0]);
        assert!(w.material.is_empty());
    }
}

#[test]
fn io1_ply_ascii_and_both_binary_endians_load_the_same_mesh_and_attributes() {
    let d = tmpdir("ply");
    let files = [
        write(&d, "a.ply", PLY_ASCII.as_bytes()),
        write(&d, "le.ply", &ply_binary(Endian::Le)),
        write(&d, "be.ply", &ply_binary(Endian::Be)),
    ];
    for p in &files {
        let m = load(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        check_square_plus_tri(&m, None);
        let (ma, w) = load_attrs(p).unwrap();
        assert_eq!(ma, m);
        check_square_plus_tri(&ma, Some(&w));
        let mr = load_checked(p, &Registry::builtin()).unwrap();
        assert_eq!(mr, m);
    }
    // the same polygons as OBJ give the same triangles
    let obj = write(&d, "same.obj", b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0.5 2 0\nf 1 2 3 4\nf 4 3 5\n");
    assert_eq!(load_obj(&obj).unwrap(), load(&files[0]).unwrap());
}

#[test]
fn io1_ply_concave_polygon_is_ear_clipped_like_obj_and_face_texcoords_are_per_corner() {
    let d = tmpdir("plyconc");
    // an L-shaped hexagon (concave) with a per-corner `texcoord` list
    let ply = "ply\nformat ascii 1.0\nelement vertex 6\nproperty double x\nproperty double y\nproperty double z\n\
element face 1\nproperty list uchar uint vertex_indices\nproperty list uchar float texcoord\nend_header\n\
0 0 0\n2 0 0\n2 1 0\n1 1 0\n1 2 0\n0 2 0\n\
6 0 1 2 3 4 5 12 0 0 .2 0 .2 .1 .1 .1 .1 .2 0 .2\n";
    let p = write(&d, "l.ply", ply.as_bytes());
    let obj = write(&d, "l.obj", b"v 0 0 0\nv 2 0 0\nv 2 1 0\nv 1 1 0\nv 1 2 0\nv 0 2 0\nf 1 2 3 4 5 6\n");
    let m = load(&p).unwrap();
    assert_eq!(m, load_obj(&obj).unwrap());
    let (_, w) = load_attrs(&p).unwrap();
    assert_eq!(w.uv0.len(), 12);
    for (k, t) in m.triangles.iter().flatten().enumerate() {
        let want = [[0.0f32, 0.0], [0.2, 0.0], [0.2, 0.1], [0.1, 0.1], [0.1, 0.2], [0.0, 0.2]][*t as usize];
        assert_eq!(w.uv0[k], want, "corner {k} (vertex {t})");
    }
}

#[test]
fn io1_ply_hostile_inputs_are_one_line_errors() {
    let d = tmpdir("plybad");
    let le = ply_binary(Endian::Le);
    let cases: Vec<(&str, Vec<u8>, &str)> = vec![
        ("truncated_binary", le[..le.len() - 7].to_vec(), "truncated"),
        ("truncated_ascii", PLY_ASCII.replace("3 3 2 4\n0 1\n", "3 3 2").into_bytes(), "truncated"),
        ("no_end_header", b"ply\nformat ascii 1.0\nelement vertex 1\n".to_vec(), "end_header"),
        ("index_out_of_range", PLY_ASCII.replace("3 3 2 4", "3 3 2 7").into_bytes(), "face 1 names vertex 7 of 5"),
        ("negative_index", PLY_ASCII.replace("3 3 2 4", "3 3 -2 4").into_bytes(), "face 1 names vertex -2 of 5"),
        (
            "zero_vertices",
            b"ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n".to_vec(),
            "0 vertices",
        ),
        (
            "point_cloud",
            b"ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n1 1 1\n".to_vec(),
            "point cloud (2 vertices, no faces)",
        ),
        (
            "huge_vertex_count",
            PLY_ASCII.replace("element vertex 5", "element vertex 2000000000").into_bytes(),
            "declares 2000000000 'vertex' entries but the body holds only",
        ),
        (
            "huge_face_count_binary",
            header_replace(&le, "element face 2", "element face 1500000000"),
            "declares 1500000000 'face' entries but the body holds only",
        ),
        (
            "count_above_limit",
            PLY_ASCII.replace("element vertex 5", "element vertex 99999999999").into_bytes(),
            "(limit 2147483648)",
        ),
        ("huge_list_length", PLY_ASCII.replace("3 3 2 4", "200 3 2 4").into_bytes(), "truncated"),
        ("nan_coordinate", PLY_ASCII.replace("0.5 2 0 0 0 1", "nan 2 0 0 0 1").into_bytes(), "NaN/inf"),
        ("no_xyz", PLY_ASCII.replace("property float z\n", "property float w\n").into_bytes(), "no 'x', 'y' and 'z'"),
        ("bad_format", PLY_ASCII.replace("format ascii 1.0", "format ascii 2.0").into_bytes(), "unsupported format"),
        ("not_ply", b"solid x\n".to_vec(), "not a PLY file"),
        ("float_index_list", PLY_ASCII.replace("list uchar int vertex_indices", "list uchar float vertex_indices").into_bytes(), "integer list"),
    ];
    for (name, bytes, want) in cases {
        let p = write(&d, &format!("{name}.ply"), &bytes);
        let r = std::panic::catch_unwind(|| load(&p)).unwrap_or_else(|_| panic!("{name}: loader panicked"));
        let e = err_of(r);
        assert!(e.contains(want), "{name}: {e}");
        assert!(e.starts_with("invalid input: ply: "), "{name}: {e}");
        assert!(!e.contains('\n'), "{name}: one line: {e}");
        let ea = err_of(load_attrs(&p));
        assert!(ea.contains(want), "{name} (attrs): {ea}");
    }
}

#[test]
fn io1_unknown_extension_message_lists_ply() {
    let e = err_of(load_checked(Path::new("Cargo.toml"), &Registry::builtin()));
    assert!(e.contains("use .obj, .glb, .gltf or .ply"), "{e}");
}
