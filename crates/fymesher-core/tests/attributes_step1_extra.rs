//! FYM-A1 step 1: round-trips (bit-exact where the formats allow), seams, f32 truncation, transforms and hostile
//! input for the `attrs` loaders / writers. Synthetic files only.

use fymesher_core::attrs::*;
use fymesher_core::io::{load, load_gltf, save_glb, save_obj};
use std::path::PathBuf;

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_attrs1x_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn bits2(v: &[[f32; 2]]) -> Vec<[u32; 2]> {
    v.iter().map(|x| [x[0].to_bits(), x[1].to_bits()]).collect()
}
fn bits3(v: &[[f32; 3]]) -> Vec<[u32; 3]> {
    v.iter().map(|x| [x[0].to_bits(), x[1].to_bits(), x[2].to_bits()]).collect()
}
fn bits4(v: &[[f32; 4]]) -> Vec<[u32; 4]> {
    v.iter().map(|x| x.map(f32::to_bits)).collect()
}

fn assert_same(a: &WedgeAttrs, b: &WedgeAttrs, what: &str) {
    assert_eq!(bits2(&a.uv0), bits2(&b.uv0), "{what}: uv0");
    assert_eq!(bits3(&a.normal), bits3(&b.normal), "{what}: normal");
    assert_eq!(bits4(&a.color0), bits4(&b.color0), "{what}: color0");
    assert_eq!(a.material, b.material, "{what}: material");
    assert_eq!(a.materials, b.materials, "{what}: materials");
}

/// Two quads' worth of triangles around a UV seam (position 1 / 2 shared with different UVs), 2 materials, odd float
/// values that need all 24 mantissa bits.
fn sample() -> (fymesher_core::mesh::TriMesh, WedgeAttrs) {
    let m = fymesher_core::mesh::TriMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.5]],
        triangles: vec![[0, 1, 2], [0, 2, 3], [1, 4, 2]],
    };
    let uv = |a: f32, b: f32| [a, b];
    let w = WedgeAttrs {
        uv0: vec![
            uv(0.1, 0.2), uv(0.3, 0.123_456_79), uv(0.9, 0.7),
            uv(0.1, 0.2), uv(0.55, 0.65), uv(0.0, 1.0), // position 2 has two different UVs (seam)
            uv(0.31, 0.12), uv(0.99, 0.01), uv(0.9, 0.7),
        ],
        normal: vec![
            [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.6, 0.8],
            [0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0], [0.0, 0.8, 0.6], [0.0, 0.6, 0.8],
        ],
        color0: Vec::new(),
        material: vec![0, 0, 1],
        materials: vec![
            MatRef { name: Some("alpha".into()), base_color: Some([1.0, 0.25, 0.0, 1.0]) },
            MatRef { name: Some("beta".into()), base_color: Some([0.0, 0.5, 1.0, 1.0]) },
        ],
        notes: Vec::new(),
        ..Default::default()
    };
    w.validate(m.n_faces()).unwrap();
    (m, w)
}

fn corner_uvs(m: &fymesher_core::mesh::TriMesh, w: &WedgeAttrs) -> Vec<([u64; 3], [u32; 2])> {
    // (position bits, uv bits) per corner: order-independent comparison across re-indexed files
    let mut v = Vec::new();
    for (f, t) in m.triangles.iter().enumerate() {
        for c in 0..3 {
            let p = m.positions[t[c] as usize];
            v.push(([p[0].to_bits(), p[1].to_bits(), p[2].to_bits()], [w.uv0[3 * f + c][0].to_bits(), w.uv0[3 * f + c][1].to_bits()]));
        }
    }
    v
}

#[test]
fn obj_to_obj_wedges_bit_exact_and_seam_survives() {
    let d = tmpdir("o2o");
    let (m, w) = sample();
    let a = d.join("a.obj");
    save_obj_attrs(&a, &m, Some(&w)).unwrap();
    let (m2, w2) = load_obj_attrs(&a).unwrap();
    assert_eq!(m2.n_faces(), 3);
    // the loader re-indexes positions per object; compare per corner through the positions
    assert_eq!(corner_uvs(&m2, &w2), corner_uvs(&m, &w), "corner (position, uv) pairs");
    assert_eq!(bits3(&w2.normal), bits3(&w.normal));
    assert_eq!(w2.material, w.material);
    assert_eq!(w2.materials.iter().map(|x| x.name.clone()).collect::<Vec<_>>(), vec![Some("alpha".into()), Some("beta".into())]);
    // seam: position (1,1,0) appears with two different UVs
    let at: Vec<_> = corner_uvs(&m2, &w2).into_iter().filter(|(p, _)| *p == [1f64.to_bits(), 1f64.to_bits(), 0f64.to_bits()]).collect();
    assert!(at.len() >= 2 && at.windows(2).any(|p| p[0].1 != p[1].1), "seam lost: {at:?}");
    // the reloaded file is a fixed point: writing it again (same file name, so the mtllib line matches) gives the same bytes
    // (the first reload splits positions per usemtl run - tobj - so it differs from the in-memory sample; the second does not)
    let (d1, d2) = (d.join("g1"), d.join("g2"));
    std::fs::create_dir_all(&d1).unwrap();
    std::fs::create_dir_all(&d2).unwrap();
    save_obj_attrs(&d1.join("x.obj"), &m2, Some(&w2)).unwrap();
    let (m3, w3) = load_obj_attrs(&d1.join("x.obj")).unwrap();
    save_obj_attrs(&d2.join("x.obj"), &m3, Some(&w3)).unwrap();
    assert_eq!(std::fs::read(d1.join("x.obj")).unwrap(), std::fs::read(d2.join("x.obj")).unwrap());
    assert_eq!(std::fs::read(d1.join("x.mtl")).unwrap(), std::fs::read(d2.join("x.mtl")).unwrap());
    // Kd survives in the stub mtl
    let mtl = std::fs::read_to_string(d.join("a.mtl")).unwrap();
    assert!(mtl.contains("newmtl alpha") && mtl.contains("Kd 1 0.25 0"), "{mtl}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn glb_to_glb_wedges_bit_exact_with_colors() {
    let d = tmpdir("g2g");
    let (m, mut w) = sample();
    w.color0 = (0..9).map(|i| [i as f32 * 0.1, 0.5, 1.0 - i as f32 * 0.05, 1.0]).collect();
    let a = d.join("a.glb");
    save_glb_attrs(&a, &m, Some(&w)).unwrap();
    let (m2, w2) = load_gltf_attrs(&a).unwrap();
    // same faces, same per-corner values (primitive order = material order = face order here)
    assert_eq!(m2.n_faces(), 3);
    assert_same(&w2, &w, "glb 1st generation");
    assert_eq!(m2.triangles.len(), m.triangles.len());
    let b = d.join("b.glb");
    save_glb_attrs(&b, &m2, Some(&w2)).unwrap();
    let (m3, w3) = load_gltf_attrs(&b).unwrap();
    assert_same(&w3, &w2, "glb 2nd generation");
    assert_eq!(m3.positions, m2.positions);
    assert_eq!(m3.triangles, m2.triangles);
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap(), "written twice from the same input: identical bytes");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn obj_to_glb_to_obj_keeps_corner_values() {
    let d = tmpdir("o2g2o");
    let (m, w) = sample();
    let a = d.join("a.obj");
    save_obj_attrs(&a, &m, Some(&w)).unwrap();
    let (m1, w1) = load_obj_attrs(&a).unwrap();
    let g = d.join("g.glb");
    save_glb_attrs(&g, &m1, Some(&w1)).unwrap();
    let (m2, w2) = load_gltf_attrs(&g).unwrap();
    let b = d.join("b.obj");
    save_obj_attrs(&b, &m2, Some(&w2)).unwrap();
    let (m3, w3) = load_obj_attrs(&b).unwrap();
    assert_eq!(corner_uvs(&m3, &w3), corner_uvs(&m, &w));
    assert_eq!(bits3(&w3.normal), bits3(&w.normal));
    assert_eq!(w3.material, w.material);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn obj_uv_truncated_to_f32_and_polygons_carry_corners() {
    let d = tmpdir("poly");
    let p = d.join("p.obj");
    std::fs::write(
        &p,
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0.123456789012345 0.5\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1 4/4/1\n",
    )
    .unwrap();
    let (m, w) = load_obj_attrs(&p).unwrap();
    assert_eq!(m.n_faces(), 2, "quad = 2 triangles");
    assert_eq!(w.uv0.len(), 6);
    assert_eq!(w.uv0[0][0], 0.123_456_789_012_345f64 as f32);
    // both triangles take the UV of their own polygon corner
    for (f, t) in m.triangles.iter().enumerate() {
        for c in 0..3 {
            let v = t[c] as usize;
            let want = [[0.123_456_79f32, 0.5], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]][v];
            assert_eq!(w.uv0[3 * f + c], want, "face {f} corner {c} vertex {v}");
        }
    }
    assert!(w.materials.is_empty() && w.material.is_empty());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn nan_uv_is_rejected_and_partial_tables_are_dropped() {
    let d = tmpdir("nan");
    let p = d.join("n.obj");
    std::fs::write(&p, "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt nan 0\nf 1/1 2/1 3/1\n").unwrap();
    let e = load_obj_attrs(&p).unwrap_err().to_string();
    assert!(e.contains("NaN/inf"), "{e}");
    // glTF: the second primitive has no TEXCOORD_0: the table would be partial -> dropped with a note, geometry loads
    let g = d.join("partial.glb");
    tri_glb2(&g);
    let (m, w) = load_gltf_attrs(&g).unwrap();
    assert_eq!(m.n_faces(), 2);
    assert!(w.uv0.is_empty(), "never partial");
    assert!(w.notes.iter().any(|n| n.contains("TEXCOORD_0 dropped")), "{:?}", w.notes);
    assert_eq!(w.normal.len(), 6, "the normals are on both primitives");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn default_writers_unchanged_without_attributes() {
    let d = tmpdir("dflt");
    let (m, _) = sample();
    for (a, b, g) in [("a.obj", "b.obj", false), ("a.glb", "b.glb", true)] {
        let (pa, pb) = (d.join(a), d.join(b));
        if g {
            save_glb(&pa, &m).unwrap();
            save_glb_attrs(&pb, &m, None).unwrap();
            save_attrs(&d.join("c.glb"), &m, Some(&WedgeAttrs::default())).unwrap();
            assert_eq!(std::fs::read(&pb).unwrap(), std::fs::read(d.join("c.glb")).unwrap());
        } else {
            save_obj(&pa, &m).unwrap();
            save_obj_attrs(&pb, &m, None).unwrap();
        }
        assert_eq!(std::fs::read(&pa).unwrap(), std::fs::read(&pb).unwrap(), "{a}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn writer_rejects_inconsistent_tables() {
    let d = tmpdir("bad");
    let (m, mut w) = sample();
    w.uv0.pop();
    assert!(save_obj_attrs(&d.join("x.obj"), &m, Some(&w)).is_err());
    let (m, mut w) = sample();
    w.material[0] = 7;
    assert!(save_glb_attrs(&d.join("x.glb"), &m, Some(&w)).is_err());
    let (m, mut w) = sample();
    w.uv0[0][0] = f32::NAN;
    assert!(save_glb_attrs(&d.join("y.glb"), &m, Some(&w)).is_err());
    assert!(!d.join("x.glb").exists(), "no file on a rejected table");
    let _ = std::fs::remove_dir_all(&d);
}

// ---------------------------------------------------------------------------------------------- glTF input

fn glb_file(path: &std::path::Path, json: serde_json::Value, bin: &[u8]) {
    let mut js = serde_json::to_vec(&json).unwrap();
    while !js.len().is_multiple_of(4) {
        js.push(b' ');
    }
    let mut b = bin.to_vec();
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let total = 12 + 8 + js.len() + 8 + b.len();
    let mut o = Vec::new();
    o.extend_from_slice(b"glTF");
    o.extend_from_slice(&2u32.to_le_bytes());
    o.extend_from_slice(&(total as u32).to_le_bytes());
    o.extend_from_slice(&(js.len() as u32).to_le_bytes());
    o.extend_from_slice(b"JSON");
    o.extend_from_slice(&js);
    o.extend_from_slice(&(b.len() as u32).to_le_bytes());
    o.extend_from_slice(b"BIN\0");
    o.extend_from_slice(&b);
    std::fs::write(path, o).unwrap();
}

fn f32le(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// One triangle; `node` = extra node JSON fields; `normal_acc` customises the NORMAL accessor JSON.
fn tri_glb(path: &std::path::Path, node: serde_json::Value, normals: &[f32], normal_acc: serde_json::Value, uv_count: usize) {
    let mut bin = f32le(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]); // 0..36
    bin.extend(f32le(normals)); // 36..
    let nlen = normals.len() * 4;
    bin.extend(f32le(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0])); // uv
    let uv_off = 36 + nlen;
    let mut n = serde_json::json!({"mesh": 0});
    for (k, v) in node.as_object().unwrap() {
        n[k] = v.clone();
    }
    let mut nacc = serde_json::json!({"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"});
    for (k, v) in normal_acc.as_object().unwrap() {
        nacc[k] = v.clone();
    }
    let json = serde_json::json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [n],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "mode": 4}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": nlen},
            {"buffer": 0, "byteOffset": uv_off, "byteLength": 24}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
            nacc,
            {"bufferView": 2, "componentType": 5126, "count": uv_count, "type": "VEC2"}
        ]
    });
    glb_file(path, json, &bin);
}

#[test]
fn gltf_normals_use_inverse_transpose_and_renormalise() {
    let d = tmpdir("xf");
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let p = d.join("scale.glb");
    // non-uniform scale (2,1,1): normal (s,s,0) -> inverse transpose (0.5,1,0) normalised
    tri_glb(&p, serde_json::json!({"scale": [2.0, 1.0, 1.0]}), &[s, s, 0.0, s, s, 0.0, s, s, 0.0], serde_json::json!({}), 3);
    let (_, w) = load_gltf_attrs(&p).unwrap();
    let want = [0.5f64 / (0.25f64 + 1.0).sqrt(), 1.0 / (0.25f64 + 1.0).sqrt(), 0.0];
    for n in &w.normal {
        for k in 0..3 {
            assert!((n[k] as f64 - want[k]).abs() < 1e-6, "{n:?} vs {want:?}");
        }
        assert!(((n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) - 1.0).abs() < 1e-6);
    }
    // identity transform: bits untouched, even for a non-unit normal
    let q = d.join("ident.glb");
    tri_glb(&q, serde_json::json!({}), &[0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0], serde_json::json!({}), 3);
    let (_, w) = load_gltf_attrs(&q).unwrap();
    assert_eq!(w.normal[0], [0.0, 0.0, 2.0]);
    // mirror (negative determinant): normal x flips with the geometry, still unit
    let r = d.join("mirror.glb");
    tri_glb(&r, serde_json::json!({"scale": [-1.0, 1.0, 1.0]}), &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], serde_json::json!({}), 3);
    let (_, w) = load_gltf_attrs(&r).unwrap();
    assert_eq!(w.normal[0], [-1.0, 0.0, 0.0]);
    // singular transform: error, not NaN
    let z = d.join("sing.glb");
    tri_glb(&z, serde_json::json!({"scale": [0.0, 1.0, 1.0]}), &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], serde_json::json!({}), 3);
    assert!(load_gltf_attrs(&z).unwrap_err().to_string().contains("singular"));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn gltf_hostile_attribute_accessors_error_never_panic() {
    let d = tmpdir("hostile");
    let ok = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    // UV count != POSITION count
    let p = d.join("count.glb");
    tri_glb(&p, serde_json::json!({}), &ok, serde_json::json!({}), 2);
    let e = load_gltf_attrs(&p).unwrap_err().to_string();
    assert!(e.contains("count 2"), "{e}");
    // NORMAL with the wrong type
    let p = d.join("type.glb");
    tri_glb(&p, serde_json::json!({}), &ok, serde_json::json!({"type": "VEC4"}), 3);
    assert!(load_gltf_attrs(&p).unwrap_err().to_string().contains("NORMAL"));
    // NORMAL span beyond its bufferView
    let p = d.join("span.glb");
    tri_glb(&p, serde_json::json!({}), &ok, serde_json::json!({"byteOffset": 4000}), 3);
    assert!(load_gltf_attrs(&p).is_err());
    // NaN normal
    let p = d.join("nan.glb");
    tri_glb(&p, serde_json::json!({}), &[f32::NAN, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], serde_json::json!({}), 3);
    assert!(load_gltf_attrs(&p).unwrap_err().to_string().contains("NaN/inf"));
    // the plain loader still ignores attribute accessors entirely (legacy behaviour kept)
    for f in ["count.glb", "type.glb", "nan.glb"] {
        let m = load_gltf(&d.join(f)).unwrap();
        assert_eq!(m.n_faces(), 1, "{f}");
        assert_eq!(load(&d.join(f)).unwrap().n_faces(), 1);
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// Two primitives sharing one position accessor; only the first has TEXCOORD_0, both have NORMAL.
fn tri_glb2(path: &std::path::Path) {
    let mut bin = f32le(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    bin.extend(f32le(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
    bin.extend(f32le(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
    let json = serde_json::json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "mode": 4},
            {"attributes": {"POSITION": 0, "NORMAL": 1}, "mode": 4}
        ]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 36},
            {"buffer": 0, "byteOffset": 72, "byteLength": 24}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"}
        ]
    });
    glb_file(path, json, &bin);
}

// ---------------------------------------------------------------------------------------------- FYM-A1v defect pins (red-first)

#[test]
fn d1_obj_vt_oob_zero_and_negative_indices_strict() {
    let d = tmpdir("d1");
    let cases: &[(&str, &str)] = &[
        ("vt_oob_empty", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/5 2/1 3/1\n"),
        ("vt_zero", "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nf 1/0 2/1 3/2\n"),
        ("vt_neg_minus2", "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.25 0.75\nf 1/-2 2/-1 3/-1\n"),
        ("vt_neg_minus5", "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.25 0.75\nf 1/-5 2/-1 3/-1\n"),
        ("vt_neg_huge", "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.25 0.75\nf 1/-9223372036854775807 2/-1 3/-1\n"),
        ("vn_pos_huge", "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//9223372036854775807 2//1 3//1\n"),
    ];
    for (name, body) in cases {
        let p = d.join(format!("{name}.obj"));
        std::fs::write(&p, body).unwrap();
        let res = std::panic::catch_unwind(|| load_obj_attrs(&p));
        match res {
            Ok(Err(_)) => {}
            Ok(Ok((m, w))) => panic!("{name}: expected Err, got Ok (faces={} uv={:?})", m.n_faces(), w.uv0),
            Err(_) => panic!("{name}: panicked instead of returning Err"),
        }
    }
    // Valid negative (relative) indices must resolve cleanly and carry exact UVs + normals.
    let rel = d.join("rel_ok.obj");
    std::fs::write(
        &rel,
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.1 0.2\nvt 0.3 0.4\nvt 0.5 0.6\nvn 0 0 1\nf -3/-3/-1 -2/-2/-1 -1/-1/-1\n",
    )
    .unwrap();
    let (m, w) = load_obj_attrs(&rel).unwrap();
    assert_eq!(m.n_faces(), 1);
    assert_eq!(w.uv0, vec![[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]);
    assert_eq!(w.normal, vec![[0.0, 0.0, 1.0]; 3]);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn d2_obj_mismatched_and_partial_indices_strict() {
    let d = tmpdir("d2");
    for (name, body) in [
        ("mix_vt", "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nf 1/1 2/2 3\n"),
        ("mix_vn", "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nf 1/1/1 2/1 3/1/1\n"),
    ] {
        let p = d.join(format!("{name}.obj"));
        std::fs::write(&p, body).unwrap();
        assert!(load_obj_attrs(&p).is_err(), "{name}: mismatched corner formats within one face must Err");
    }
    // Partial vt across faces: must drop vt table with a note (I2), never fabricate.
    let part = d.join("partial_vt.obj");
    std::fs::write(
        &part,
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\nf 2 4 3\n",
    )
    .unwrap();
    let (m, w) = load_obj_attrs(&part).unwrap();
    assert_eq!(m.n_faces(), 2);
    assert!(w.uv0.is_empty(), "partial vt across faces must be dropped, got {:?}", w.uv0);
    assert!(w.notes.iter().any(|n| n.contains("vt dropped")), "missing drop note: {:?}", w.notes);

    // Unused vt lines in file: no face uses vt -> uv0 must stay empty (not fabricated).
    let unused = d.join("unused_vt.obj");
    std::fs::write(&unused, "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.5 0.5\nf 1 2 3\n").unwrap();
    let (m2, w2) = load_obj_attrs(&unused).unwrap();
    assert_eq!(m2.n_faces(), 1);
    assert!(w2.uv0.is_empty(), "unused vt must not be fabricated onto faces: {:?}", w2.uv0);

    // Repeated position index in a degenerate triangle with distinct vt: corner UVs must stay distinct.
    let rep = d.join("rep_corner.obj");
    std::fs::write(&rep, "v 0 0 0\nv 1 0 0\nvt 0.1 0.2\nvt 0.8 0.9\nvt 0.5 0.5\nf 1/1 1/2 2/3\n").unwrap();
    let (_, w3) = load_obj_attrs(&rep).unwrap();
    assert_eq!(w3.uv0, vec![[0.1, 0.2], [0.8, 0.9], [0.5, 0.5]]);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn d3_obj_usemtl_without_mtl_malformed_mtl_and_notes() {
    let d = tmpdir("d3");
    // 1. usemtl without mtllib: material names & per-face assignment must still survive.
    let nomtl = d.join("nomtl.obj");
    std::fs::write(
        &nomtl,
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 2 0 0\nusemtl red\nf 1 2 3\nusemtl blue\nf 2 4 3\n",
    )
    .unwrap();
    let (_, w) = load_obj_attrs(&nomtl).unwrap();
    assert_eq!(w.material, vec![0, 1]);
    let names: Vec<_> = w.materials.iter().map(|m| m.name.as_deref()).collect();
    assert_eq!(names, vec![Some("red"), Some("blue")]);

    // 2. Empty .mtl (0 materials) + usemtl: still keeps usemtl name.
    std::fs::write(d.join("empty.mtl"), "# 0 materials\n").unwrap();
    let empty_m = d.join("empty_mtl.obj");
    std::fs::write(&empty_m, "mtllib empty.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl red\nf 1 2 3\n").unwrap();
    let (_, w_e) = load_obj_attrs(&empty_m).unwrap();
    assert_eq!(w_e.materials.len(), 1);
    assert_eq!(w_e.materials[0].name.as_deref(), Some("red"));

    // 3. Malformed .mtl (2-float Kd): must Err cleanly, NEVER panic.
    std::fs::write(d.join("bad.mtl"), "newmtl red\nKd 1.0 0.5\n").unwrap();
    let bad_m = d.join("bad_mtl.obj");
    std::fs::write(&bad_m, "mtllib bad.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl red\nf 1 2 3\n").unwrap();
    let r = std::panic::catch_unwind(|| load_obj_attrs(&bad_m));
    assert!(matches!(r, Ok(Err(_))), "malformed Kd must return Err without panic, got {r:?}");

    // 4. NaN Kd in .mtl: must Err cleanly.
    std::fs::write(d.join("nan.mtl"), "newmtl red\nKd nan 0 0\n").unwrap();
    let nan_m = d.join("nan_mtl.obj");
    std::fs::write(&nan_m, "mtllib nan.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl red\nf 1 2 3\n").unwrap();
    assert!(load_obj_attrs(&nan_m).is_err(), "NaN Kd must Err");

    // 5. 3-component vt records a note; 4-component v colour errors; 3-component v colour records a note; f32-overflow vt errors.
    let vt3 = d.join("vt3.obj");
    std::fs::write(&vt3, "v 0 0 0 1 0 0\nv 1 0 0 0 1 0\nv 0 1 0 0 0 1\nvt 0.25 0.5 0.75\nf 1/1 2/1 3/1\n").unwrap();
    let (_, w3) = load_obj_attrs(&vt3).unwrap();
    assert_eq!(w3.uv0[0], [0.25, 0.5]);
    assert!(w3.notes.iter().any(|n| n.contains("vt")), "expected vt3 drop note: {:?}", w3.notes);
    assert!(w3.notes.iter().any(|n| n.contains("colour") || n.contains("color")), "expected v-color drop note: {:?}", w3.notes);

    let vcol4 = d.join("vcol4.obj");
    std::fs::write(&vcol4, "v 0 0 0 1 0 0 1\nv 1 0 0 0 1 0 1\nv 0 1 0 0 0 1 1\nf 1 2 3\n").unwrap();
    assert!(load_obj_attrs(&vcol4).is_err(), "4-component OBJ vertex colour must Err");

    let ovf = d.join("vt_ovf.obj");
    std::fs::write(&ovf, "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 1e40 0\nf 1/1 2/1 3/1\n").unwrap();
    assert!(load_obj_attrs(&ovf).is_err(), "f32-overflow vt must Err");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn d4_validate_nan_base_color_and_unique_obj_names() {
    let d = tmpdir("d4");
    let (m, mut w) = sample();
    w.materials[0].base_color = Some([f32::NAN, 0.0, 0.0, 1.0]);
    assert!(w.validate(m.n_faces()).is_err(), "NaN base_color must fail validate");
    assert!(save_glb_attrs(&d.join("bad.glb"), &m, Some(&w)).is_err());

    // Duplicate material names colliding with suffixed name ["a_2", "a", "a"] must all emit unique newmtl names.
    let (m, mut w) = sample();
    w.materials = vec![
        MatRef { name: Some("a_2".into()), base_color: None },
        MatRef { name: Some("a".into()), base_color: None },
        MatRef { name: Some("a".into()), base_color: None },
    ];
    w.material = vec![0, 1, 2];
    let p = d.join("dup.obj");
    save_obj_attrs(&p, &m, Some(&w)).unwrap();
    let mtl = std::fs::read_to_string(d.join("dup.mtl")).unwrap();
    let emitted: Vec<&str> = mtl.lines().filter_map(|l| l.strip_prefix("newmtl ")).collect();
    let uniq: std::collections::HashSet<&str> = emitted.iter().copied().collect();
    assert_eq!(emitted.len(), 3, "{mtl}");
    assert_eq!(uniq.len(), 3, "duplicate newmtl emitted: {emitted:?}");

    // Empty `material` with non-empty `materials` must not write orphan mtllib / materials.
    let (m, mut w) = sample();
    w.material.clear();
    let po = d.join("nomat.obj");
    save_obj_attrs(&po, &m, Some(&w)).unwrap();
    assert!(!d.join("nomat.mtl").exists(), "orphan .mtl must not be written when material is empty");
    assert!(!std::fs::read_to_string(&po).unwrap().contains("mtllib "));
    let pg = d.join("nomat.glb");
    save_glb_attrs(&pg, &m, Some(&w)).unwrap();
    let b = std::fs::read(&pg).unwrap();
    let jlen = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let j: serde_json::Value = serde_json::from_slice(&b[20..20 + jlen]).unwrap();
    assert!(j.get("materials").is_none(), "orphan materials must not be written in GLB: {j}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn d5_gltf_extra_sets_zero_tri_prim_extreme_scale_and_hostile() {
    let d = tmpdir("d5");
    // 1. TEXCOORD_2 (without TEXCOORD_1) must record extra_sets drop note.
    let mut bin = f32le(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    bin.extend(f32le(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
    let p_tc2 = d.join("tc2.glb");
    glb_file(
        &p_tc2,
        serde_json::json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_2": 1}, "mode": 4}]}],
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 24}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}
            ]
        }),
        &bin,
    );
    let (_, w) = load_gltf_attrs(&p_tc2).unwrap();
    // FYM-W1: TEXCOORD_1..3 are carried now; TEXCOORD_2 without TEXCOORD_1 is still dropped with a note
    assert!(w.notes.iter().any(|n| n.contains("TEXCOORD_2 dropped")), "expected extra-set note for TEXCOORD_2: {:?}", w.notes);

    // 2. 0-triangle primitive (2 vertices, no indices) with a material must not pollute w.materials.
    let p_z = d.join("zerotri.glb");
    glb_file(
        &p_z,
        serde_json::json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [
                {"attributes": {"POSITION": 1}, "material": 0, "mode": 4},
                {"attributes": {"POSITION": 0}, "mode": 4}
            ]}],
            "materials": [{"name": "unused"}],
            "buffers": [{"byteLength": 36}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
                {"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3", "min": [0,0,0], "max": [1,0,0]}
            ]
        }),
        &bin[..36],
    );
    let (mz, wz) = load_gltf_attrs(&p_z).unwrap();
    assert_eq!(mz.n_faces(), 1);
    assert!(wz.materials.is_empty() && wz.material.is_empty(), "0-tri prim leaked material: {:?}", wz.materials);

    // 3. Chained f32 scales (1e-30)^4 = 1e-120 in f64 world matrix must not underflow det to singular.
    let p_tiny = d.join("tiny_scale.glb");
    let mut tbin = f32le(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    tbin.extend(f32le(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
    glb_file(
        &p_tiny,
        serde_json::json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [
                {"scale": [1e-30, 1e-30, 1e-30], "children": [1]},
                {"scale": [1e-30, 1e-30, 1e-30], "children": [2]},
                {"scale": [1e-30, 1e-30, 1e-30], "children": [3]},
                {"scale": [1e-30, 1e-30, 1e-30], "mesh": 0}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "mode": 4}]}],
            "buffers": [{"byteLength": tbin.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"}
            ]
        }),
        &tbin,
    );
    let (_, wt) = load_gltf_attrs(&p_tiny).unwrap();
    assert_eq!(wt.normal[0], [0.0, 0.0, 1.0]);

    // 4. Hostile: 0 materials with material:0, material id OOB, sparse TEXCOORD_0, viewless TEXCOORD_0, wrong component type, unnormalized U8 COLOR_0.
    let p_m0 = d.join("mat0_empty.glb");
    glb_file(
        &p_m0,
        serde_json::json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0, "mode": 4}]}],
            "materials": [],
            "buffers": [{"byteLength": 36}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]}]
        }),
        &bin[..36],
    );
    assert!(load_gltf_attrs(&p_m0).is_err(), "material 0 with 0 materials must Err");

    let p_moob = d.join("mat_oob.glb");
    glb_file(
        &p_moob,
        serde_json::json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 5, "mode": 4}]}],
            "materials": [{"name": "only"}],
            "buffers": [{"byteLength": 36}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]}]
        }),
        &bin[..36],
    );
    assert!(load_gltf_attrs(&p_moob).is_err(), "material 5 with 1 material must Err");

    // Sparse TEXCOORD_0
    let mut sp_bin = bin.clone();
    sp_bin.extend([0u8, 0, 0, 0]); // sparse index 0
    sp_bin.extend(f32le(&[0.5, 0.5])); // sparse value
    let p_sp = d.join("sparse_uv.glb");
    glb_file(
        &p_sp,
        serde_json::json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "mode": 4}]}],
            "buffers": [{"byteLength": sp_bin.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 24},
                {"buffer": 0, "byteOffset": 60, "byteLength": 4},
                {"buffer": 0, "byteOffset": 64, "byteLength": 8}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2",
                 "sparse": {"count": 1, "indices": {"bufferView": 2, "componentType": 5125}, "values": {"bufferView": 3}}}
            ]
        }),
        &sp_bin,
    );
    assert!(load_gltf_attrs(&p_sp).is_err(), "sparse TEXCOORD_0 must Err");

    // Viewless TEXCOORD_0
    let p_vl = d.join("viewless_uv.glb");
    glb_file(
        &p_vl,
        serde_json::json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "mode": 4}]}],
            "buffers": [{"byteLength": 36}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
                {"componentType": 5126, "count": 3, "type": "VEC2"}
            ]
        }),
        &bin[..36],
    );
    assert!(load_gltf_attrs(&p_vl).is_err(), "viewless TEXCOORD_0 must Err");

    // Wrong component type (UNSIGNED_INT TEXCOORD_0)
    let p_ct = d.join("wrong_ct.glb");
    glb_file(
        &p_ct,
        serde_json::json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "mode": 4}]}],
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 24}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
                {"bufferView": 1, "componentType": 5125, "count": 3, "type": "VEC2"}
            ]
        }),
        &bin,
    );
    assert!(load_gltf_attrs(&p_ct).is_err(), "UNSIGNED_INT TEXCOORD_0 must Err");

    // Valid COLOR_0 VEC4 normalized U8 vs invalid unnormalized U8
    let mut cbin = bin[..36].to_vec();
    cbin.extend([255u8, 0, 128, 255, 0, 255, 0, 255, 0, 0, 255, 128]);
    let p_cu8_ok = d.join("color_u8_ok.glb");
    let p_cu8_bad = d.join("color_u8_bad.glb");
    for (p, norm) in [(&p_cu8_ok, true), (&p_cu8_bad, false)] {
        glb_file(
            p,
            serde_json::json!({
                "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "mode": 4}]}],
                "buffers": [{"byteLength": cbin.len()}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                    {"buffer": 0, "byteOffset": 36, "byteLength": 12}
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0,0,0], "max": [1,1,0]},
                    {"bufferView": 1, "componentType": 5121, "normalized": norm, "count": 3, "type": "VEC4"}
                ]
            }),
            &cbin,
        );
    }
    let (_, w_ok) = load_gltf_attrs(&p_cu8_ok).unwrap();
    assert_eq!(w_ok.color0.len(), 3);
    assert!((w_ok.color0[0][0] - 1.0).abs() < 1e-6 && (w_ok.color0[2][3] - 128.0 / 255.0).abs() < 1e-6);
    assert!(load_gltf_attrs(&p_cu8_bad).is_err(), "unnormalized U8 COLOR_0 must Err");
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(unix)]
#[test]
fn d3_d5_attrs_loaders_reject_fifo_without_blocking() {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    if let Ok(kind) = std::env::var("FYM_A1V_FIFO_CHILD") {
        let p = PathBuf::from(std::env::var("FYM_A1V_FIFO_PATH").unwrap());
        let res = match kind.as_str() {
            "obj" => load_obj_attrs(&p),
            "glb" => load_gltf_attrs(&p),
            "mtl" => load_obj_attrs(&p),
            other => panic!("unknown kind {other}"),
        };
        assert!(res.is_err(), "{kind}: expected Err on FIFO, got Ok");
        return;
    }

    let d = tmpdir("fifo_loaders");
    let exe = std::env::current_exe().unwrap();
    for (kind, fname) in [("obj", "in.obj"), ("glb", "in.glb"), ("mtl", "ref_fifo.obj")] {
        let target = if kind == "mtl" {
            let fifo = d.join("bad.mtl");
            assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
            let obj = d.join(fname);
            std::fs::write(&obj, "mtllib bad.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl a\nf 1 2 3\n").unwrap();
            obj
        } else {
            let fifo = d.join(fname);
            assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
            fifo
        };
        let mut child = Command::new(&exe)
            .args(["--exact", "d3_d5_attrs_loaders_reject_fifo_without_blocking", "--nocapture"])
            .env("FYM_A1V_FIFO_CHILD", kind)
            .env("FYM_A1V_FIFO_PATH", &target)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(60); // hang guard only: a loader blocked on the FIFO never exits; the child normally ends in milliseconds
        let status = loop {
            if let Some(st) = child.try_wait().unwrap() {
                break Some(st);
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(Duration::from_millis(25));
        };
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let st = status.unwrap_or_else(|| panic!("{kind}: blocked on FIFO for >60s"));
        assert!(st.success(), "{kind}: child failed ({st:?})");
    }
    let _ = std::fs::remove_dir_all(&d);
}

// ---------------------------------------------------------------------------------------------- FYM-A1v mutant killers

#[test]
fn m11_gltf_shear_distinguishes_inverse_transpose_from_inverse() {
    let d = tmpdir("m11_shear");
    let p = d.join("shear.glb");
    // Column-major A = [[1, 1, 0], [0, 1, 0], [0, 0, 1]] (x' = x + y).
    // (A^-1)^T = [[1, 0, 0], [-1, 1, 0], [0, 0, 1]] maps n = [1, 0, 0] -> [1, -1, 0] / sqrt(2),
    // whereas plain A^-1 would leave [1, 0, 0] unchanged.
    let shear = [
        1.0, 0.0, 0.0, 0.0,
        1.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    tri_glb(
        &p,
        serde_json::json!({"matrix": shear}),
        &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        serde_json::json!({}),
        3,
    );
    let (_, w) = load_gltf_attrs(&p).unwrap();
    let s = std::f64::consts::FRAC_1_SQRT_2;
    for n in &w.normal {
        assert!((n[0] as f64 - s).abs() < 1e-6, "got {n:?}");
        assert!((n[1] as f64 + s).abs() < 1e-6, "got {n:?}");
        assert!((n[2] as f64).abs() < 1e-6, "got {n:?}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn m16_write_obj_sanitizes_whitespace_and_control_in_material_names() {
    let d = tmpdir("m16_ws");
    let (m, mut w) = sample();
    w.materials[0].name = Some("Plane Material\t1".into());
    w.materials[1].name = Some("Trim\nTwo".into());
    let p = d.join("ws.obj");
    save_obj_attrs(&p, &m, Some(&w)).unwrap();
    let obj = std::fs::read_to_string(&p).unwrap();
    let mtl = std::fs::read_to_string(d.join("ws.mtl")).unwrap();
    assert!(obj.contains("usemtl Plane_Material_1\n"), "{obj}");
    assert!(obj.contains("usemtl Trim_Two\n"), "{obj}");
    assert!(mtl.contains("newmtl Plane_Material_1\n"), "{mtl}");
    assert!(mtl.contains("newmtl Trim_Two\n"), "{mtl}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn m18_write_glb_preserves_pure_uv_seam_with_identical_normals() {
    let d = tmpdir("m18_uv_seam");
    let m = fymesher_core::mesh::TriMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
    };
    // Pure UV seam on shared vertices 0 and 2: identical normals, no color0, same material.
    let w = WedgeAttrs {
        uv0: vec![
            [0.0, 0.0], [1.0, 0.0], [1.0, 1.0],
            [0.5, 0.0], [0.5, 1.0], [0.0, 1.0],
        ],
        normal: vec![[0.0, 0.0, 1.0]; 6],
        color0: Vec::new(),
        material: vec![0, 0],
        materials: vec![MatRef { name: Some("single".into()), base_color: None }],
        notes: Vec::new(),
        ..Default::default()
    };
    let p = d.join("seam.glb");
    save_glb_attrs(&p, &m, Some(&w)).unwrap();
    let (m2, w2) = load_gltf_attrs(&p).unwrap();
    assert_eq!(m2.n_verts(), 6, "pure UV seam vertices must stay split in GLB");
    assert_eq!(bits2(&w2.uv0), bits2(&w.uv0), "pure UV seam UVs must survive bit-exact");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn m19_save_glb_legacy_fallback_keeps_unreferenced_and_vertex_order() {
    let d = tmpdir("m19_fb");
    let m = fymesher_core::mesh::TriMesh {
        positions: vec![[9.0, 9.0, 9.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        triangles: vec![[3, 2, 1]],
    };
    let (p0, p1, p2) = (d.join("a.glb"), d.join("b.glb"), d.join("c.glb"));
    save_glb(&p0, &m).unwrap();
    save_glb_attrs(&p1, &m, None).unwrap();
    save_glb_attrs(&p2, &m, Some(&WedgeAttrs::default())).unwrap();
    let b0 = std::fs::read(&p0).unwrap();
    assert_eq!(b0, std::fs::read(&p1).unwrap(), "save_glb_attrs(None) must match save_glb bytes");
    assert_eq!(b0, std::fs::read(&p2).unwrap(), "save_glb_attrs(empty) must match save_glb bytes");
    let _ = std::fs::remove_dir_all(&d);
}

/// Unit geometric normal of face `f` (winding order) of `m`.
fn face_normal(m: &fymesher_core::TriMesh, f: usize) -> [f64; 3] {
    let t = m.triangles[f];
    let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
    let (e1, e2) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
    let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    let s = n[0].abs().max(n[1].abs()).max(n[2].abs());
    let u = [n[0] / s, n[1] / s, n[2] / s];
    let l = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
    [u[0] / l, u[1] / l, u[2] / l]
}

/// FYM-A4 (GLM-R9, mirrored node): a node with a negative determinant bakes a mirrored position set, which reverses
/// the winding; the attribute loader must reverse it back so the (correctly transformed) normals agree with the faces.
#[test]
fn a4_mirrored_node_keeps_normals_and_winding_in_agreement() {
    let d = tmpdir("a4mirror");
    let nrm = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    for (tag, scale) in [
        ("x", [-1.0, 1.0, 1.0]),
        ("xy_z", [-1.0, -1.0, -1.0]),
        ("small_mirror", [-1e-20, 1e-20, 1e-20]),
        ("none", [2.0, 1.0, 1.0]),
    ] {
        let p = d.join(format!("{tag}.glb"));
        tri_glb(&p, serde_json::json!({ "scale": scale }), &nrm, serde_json::json!({}), 3);
        let (m, w) = load_gltf_attrs(&p).unwrap();
        let fnrm = face_normal(&m, 0);
        for (k, c) in w.normal.iter().enumerate() {
            let dot = fnrm[0] * c[0] as f64 + fnrm[1] * c[1] as f64 + fnrm[2] * c[2] as f64;
            assert!(dot > 0.0, "{tag}: corner {k} normal {c:?} against the face normal {fnrm:?}");
        }
        // UVs follow their corners: the corner at the origin (uv 0,0 in the file) stays the origin vertex
        let o = (0..3).find(|&k| m.positions[m.triangles[0][k] as usize] == [0.0, 0.0, 0.0]).unwrap();
        assert_eq!(w.uv0[o], [0.0, 0.0], "{tag}: UV of the origin corner");
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// The LEGACY loader (`load_gltf`, default path, no attributes) had the same defect: a mirrored node came out with
/// reversed winding (inside-out).
#[test]
fn a4_bug_legacy_loader_mirrored_node_winding() {
    let d = tmpdir("a4legacy");
    let nrm = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let p = d.join("m.glb");
    tri_glb(&p, serde_json::json!({ "scale": [-1.0, 1.0, 1.0] }), &nrm, serde_json::json!({}), 3);
    let m = load_gltf(&p).unwrap();
    // the mirrored triangle is still a +z triangle (an x mirror leaves a z normal alone)
    assert!(face_normal(&m, 0)[2] > 0.0, "{:?}", face_normal(&m, 0));
    let _ = std::fs::remove_dir_all(&d);
}

/// FYM-A4 (GLM-R9 F2): an `mtllib` that is a symlink to a file OUTSIDE the OBJ's directory is refused (the string
/// rule alone let it through).
#[cfg(unix)]
#[test]
fn a4_obj_mtllib_symlink_outside_the_directory_is_refused() {
    let d = tmpdir("a4symlink");
    let sub = d.join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(d.join("secret.mtl"), "newmtl m\nKd 0.123 0.456 0.789\n").unwrap();
    std::os::unix::fs::symlink("../secret.mtl", sub.join("link.mtl")).unwrap();
    std::fs::write(sub.join("a.obj"), "mtllib link.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl m\nf 1 2 3\n").unwrap();
    let e = load_obj_attrs(&sub.join("a.obj")).unwrap_err().to_string();
    assert!(e.contains("link.mtl") && e.contains("outside"), "{e}");
    // a symlink that stays inside the directory is fine
    std::fs::write(sub.join("real.mtl"), "newmtl m\nKd 0.1 0.2 0.3\n").unwrap();
    std::os::unix::fs::symlink("real.mtl", sub.join("ok.mtl")).unwrap();
    std::fs::write(sub.join("b.obj"), "mtllib ok.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl m\nf 1 2 3\n").unwrap();
    let (_, w) = load_obj_attrs(&sub.join("b.obj")).unwrap();
    assert_eq!(w.materials[0].base_color, Some([0.1, 0.2, 0.3, 1.0]));
    let _ = std::fs::remove_dir_all(&d);
}

/// FYM-A4 (GLM-R9 F4): characters the OBJ / MTL parser treats specially in a material name (`#` starts a comment, a
/// trailing `\` continues the line) are renamed (and noted) so the name survives a round trip.
#[test]
fn a4_obj_material_names_with_hash_and_backslash_are_renamed_and_survive() {
    let d = tmpdir("a4names");
    let m = fymesher_core::TriMesh::new(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]);
    let mk = |n: &str| MatRef { name: Some(n.into()), base_color: Some([0.25, 0.5, 0.75, 1.0]) };
    for (name, want) in [("a#b", "a_b"), ("a\\", "a_"), ("#x", "_x"), ("p\\q", "p_q")] {
        let w = WedgeAttrs { material: vec![0], materials: vec![mk(name)], ..Default::default() };
        let notes = obj_material_renames(&w);
        assert_eq!(notes, vec![format!("obj: material 0 renamed '{name}' -> '{want}'")], "{name}");
        let p = d.join("o.obj");
        save_obj_attrs(&p, &m, Some(&w)).unwrap();
        let (_, back) = load_obj_attrs(&p).unwrap();
        assert_eq!(back.materials[0].name.as_deref(), Some(want), "{name}");
        assert_eq!(back.materials[0].base_color, Some([0.25, 0.5, 0.75, 1.0]), "{name}");
    }
    let _ = std::fs::remove_dir_all(&d);
}
