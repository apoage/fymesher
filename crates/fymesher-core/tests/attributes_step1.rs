//! GLM-I1, step 1 of the attribute carry-through design (`docs/design/ATTRIBUTES_v01.md`):
//! load -> write keeps positions, corner UVs, corner normals and the material assignment.
//!
//! FAILING BY DESIGN. Today the tool drops every attribute at load (`io.rs`: `load_obj` reads
//! positions + position indices only - the `vt` / `vn` tables and their per-corner indices are
//! parsed by tobj and then discarded, and a `usemtl` material run only lives on as a tobj model
//! whose `material_id` is never read; `load_gltf` reads POSITION + indices only) and the writers
//! emit positions only (`save_obj` writes `v` + `f`; `save_glb` writes POSITION + u32 indices).
//! These tests pin the step-1 contract against that behaviour, so they fail - at the first
//! missing-attribute assertion, never on geometry - until step 1 is implemented. They are
//! `#[ignore = "attributes step 1"]` so the default suite stays green; un-ignore them when step 1
//! lands. `cargo test -- --ignored attributes_step1` therefore FAILS today, and that failure IS
//! the deliverable: it names exactly what step 1 must add.
//!
//! Fixture note: tobj (4.0.5) starts a new model at every `usemtl` change and re-indexes each
//! model's positions by first use, so positions shared ACROSS a material boundary load duplicated
//! today. The seam wedges below therefore live INSIDE one material run (two faces of the same
//! material sharing positions with different corner UVs - the per-corner case), and the second
//! material's face uses disjoint positions, so the loaded geometry is identical today and after
//! step 1 no matter how the loader merges material runs.
//!
//! Fixtures are small synthetic files generated here (no bench-cache files).

use fymesher_core::attrs::{load_gltf_attrs, load_obj_attrs, save_glb_attrs, save_obj_attrs};
use fymesher_core::io::load;
use std::path::{Path, PathBuf};

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_attrs1_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

// ------------------------------------------------------------------------ OBJ: vt / vn / usemtl

/// Three triangles, two materials (`usemtl` switches between face 2 and face 3, so the material
/// assignment is per face), and two UV-seam wedges INSIDE the red run: position v1 carries vt1 in
/// face 1 but vt5 in face 2, position v3 carries vt3 in face 1 but vt4 in face 2 (same position,
/// different corner UVs - the case a weld that respects seams must not merge, and the reason
/// per-corner storage is per corner, not per vertex). Face 2's last corner has a second normal
/// (n2): a normal-seam corner. Face 3 (blue) has disjoint positions v5..v7.
const OBJ_SRC: &str = "\
mtllib colors.mtl
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 2 0 0
v 2 1 0
v 3 0.5 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vt 0 0.5
vn 0 0 1
vn 0 1 0
usemtl red
f 1/1/1 2/2/1 3/3/1
f 1/5/1 3/4/1 4/4/2
usemtl blue
f 5/1/1 6/4/1 7/3/1
";

const MTL_SRC: &str = "\
newmtl red
Kd 1.000 0.000 0.000
newmtl blue
Kd 0.000 0.000 1.000
";

/// What today's loader produces for the geometry (material runs concatenate with offsets; the red
/// run's 4 positions are re-indexed by first use, the blue run appends v5..v7 as 4..6).
const WANT_POS: [[f64; 3]; 7] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [2.0, 0.0, 0.0],
    [2.0, 1.0, 0.0],
    [3.0, 0.5, 0.0],
];
const WANT_TRI: [[u32; 3]; 3] = [[0, 1, 2], [0, 2, 3], [4, 5, 6]];

/// The step-1 contract, as the source file states it: per-face corner UV values (with the seam
/// wedges of faces 1 and 2), per-face corner normal values, and the face materials (red, red, blue).
const WANT_FACE_UV: [[[f64; 2]; 3]; 3] = [
    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], // f 1/1/1 2/2/1 3/3/1
    [[0.0, 0.5], [0.0, 1.0], [0.0, 1.0]], // f 1/5/1 3/4/1 4/4/2 - wedges at v1 (vt5) and v3 (vt4)
    [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]], // f 5/1/1 6/4/1 7/3/1
];
const WANT_FACE_N: [[[f64; 3]; 3]; 3] = [
    [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
    [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], // corner 3 = n2
    [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
];
/// One `usemtl` per material RUN (faces 1 and 2 share the red run), as the design says; the per-face assignment is
/// checked through the corner values of each run below.
const WANT_USEMTL: [&str; 2] = ["red", "blue"];
/// The written vt table is the distinct corner UVs in FIRST-USE order over the faces (the source file order is not
/// kept: per-corner storage has no table, so the writer builds one). Same set as the source, 5 entries.
const WANT_VT: [[f64; 2]; 5] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.5], [0.0, 1.0]];
const WANT_VN: [[f64; 3]; 2] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];

struct ParsedObj {
    n_v: usize,
    vt: Vec<[f64; 2]>,
    vn: Vec<[f64; 3]>,
    usemtl: Vec<String>,
    /// Per face: 3 corners as (v, vt, vn), 1-based as written.
    faces: Vec<[(usize, usize, usize); 3]>,
}

/// Minimal OBJ text reader for the *written* file (what `save_obj` must have emitted). A corner
/// token without a vt or vn slot parses as 0 and the round-trip assert below fails.
fn parse_obj_text(s: &str) -> ParsedObj {
    let mut o = ParsedObj { n_v: 0, vt: Vec::new(), vn: Vec::new(), usemtl: Vec::new(), faces: Vec::new() };
    for line in s.lines() {
        let line = line.trim();
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => o.n_v += 1,
            Some("vt") => {
                let x: Vec<f64> = it.map(|t| t.parse().unwrap()).collect();
                assert!(x.len() >= 2, "vt line needs 2 floats: {line}");
                o.vt.push([x[0], x[1]]);
            }
            Some("vn") => {
                let x: Vec<f64> = it.map(|t| t.parse().unwrap()).collect();
                assert!(x.len() >= 3, "vn line needs 3 floats: {line}");
                o.vn.push([x[0], x[1], x[2]]);
            }
            Some("usemtl") => o.usemtl.push(it.collect::<Vec<_>>().join(" ")),
            Some("f") => {
                let corners: Vec<(usize, usize, usize)> = it
                    .map(|tok| {
                        let c: Vec<Option<usize>> = tok.split('/').map(|p| p.parse().ok()).collect();
                        (
                            c.first().copied().flatten().unwrap_or(0),
                            c.get(1).copied().flatten().unwrap_or(0),
                            c.get(2).copied().flatten().unwrap_or(0),
                        )
                    })
                    .collect();
                assert_eq!(corners.len(), 3, "written f line must be a triangle: {line}");
                o.faces.push([corners[0], corners[1], corners[2]]);
            }
            _ => {}
        }
    }
    o
}

#[test]
fn attributes_step1_obj_vt_vn_usemtl_roundtrip() {
    let d = tmpdir("obj");
    let src = d.join("attrs.obj");
    std::fs::write(&src, OBJ_SRC).unwrap();
    std::fs::write(d.join("colors.mtl"), MTL_SRC).unwrap();

    // Load: positions and connectivity must survive unchanged (this part passes today and proves
    // the fixture loads the way the contract expects).
    let (m, wa) = load_obj_attrs(&src).unwrap();
    assert_eq!(m.n_verts(), 7, "the 7 v of the source (red run re-indexed, blue run offset)");
    assert_eq!(m.n_faces(), 3, "the 3 f of the source");
    assert_eq!(m.positions, WANT_POS.to_vec(), "positions must be carried exactly");
    assert_eq!(m.triangles, WANT_TRI.to_vec(), "connectivity must be carried exactly");

    // Write back and check the step-1 contract on the OUTPUT TEXT: corner UVs, corner normals and
    // the per-face material assignment must all be present and must match the source values.
    let out = d.join("out.obj");
    save_obj_attrs(&out, &m, Some(&wa)).unwrap();
    let text = std::fs::read_to_string(&out).unwrap();
    let po = parse_obj_text(&text);

    assert_eq!(po.n_v, 7, "written OBJ: the 7 positions (this is the legacy part)");
    assert_eq!(po.faces.len(), 3, "written OBJ: the 3 faces (this is the legacy part)");
    assert_eq!(
        po.vt.len(),
        5,
        "step 1 not implemented: written OBJ has {} vt lines, contract needs 5 (corner UVs) - load drops vt / vn / usemtl (io.rs), save_obj writes positions only",
        po.vt.len()
    );
    assert_eq!(po.vn.len(), 2, "step 1: written OBJ must carry the 2 corner normals (vn)");
    assert_eq!(po.vt, WANT_VT.to_vec(), "corner UV values must round-trip exactly");
    assert_eq!(po.vn, WANT_VN.to_vec(), "corner normal values must round-trip exactly");
    for (f, face) in po.faces.iter().enumerate() {
        for (c, &(vi, ti, ni)) in face.iter().enumerate() {
            assert!((1..=7).contains(&vi), "face {f} corner {c}: vertex index {vi} out of range");
            assert!(
                (1..=po.vt.len()).contains(&ti),
                "step 1: face {f} corner {c} has no vt slot (index 0) - corners must be triple-indexed v/vt/vn"
            );
            assert!(
                (1..=po.vn.len()).contains(&ni),
                "step 1: face {f} corner {c} has no vn slot - corners must be triple-indexed v/vt/vn"
            );
            let uv = po.vt[ti - 1];
            assert_eq!(
                uv, WANT_FACE_UV[f][c],
                "face {f} corner {c}: corner UV must round-trip exactly (the seam wedges: position v1 = vt1 in face 1 but vt5 in face 2, position v3 = vt3 vs vt4)"
            );
            let n = po.vn[ni - 1];
            assert_eq!(n, WANT_FACE_N[f][c], "face {f} corner {c}: corner normal must round-trip exactly");
        }
    }
    assert_eq!(
        po.usemtl, WANT_USEMTL.to_vec(),
        "written OBJ must carry the material assignment as usemtl runs (red for faces 1-2, blue for face 3)"
    );
    let _ = std::fs::remove_dir_all(&d);
}

// ------------------------------------------------------- glTF: TEXCOORD_0 + NORMAL + 2 materials

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const GLB_JSON_HDR: usize = 20; // 12-byte GLB header + 8-byte JSON chunk header

/// Minimal base64 (no extra dev-dependency), same approach as tests/io_roundtrip.rs.
fn base64(bin: &[u8]) -> String {
    let mut s = String::new();
    for ch in bin.chunks(3) {
        let n = (ch[0] as u32) << 16 | (*ch.get(1).unwrap_or(&0) as u32) << 8 | *ch.get(2).unwrap_or(&0) as u32;
        s.push(B64[(n >> 18) as usize & 63] as char);
        s.push(B64[(n >> 12) as usize & 63] as char);
        s.push(if ch.len() > 1 { B64[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if ch.len() > 2 { B64[n as usize & 63] as char } else { '=' });
    }
    s
}

fn push_f32(bin: &mut Vec<u8>, xs: &[f32]) {
    for x in xs {
        bin.extend_from_slice(&x.to_le_bytes());
    }
}

fn push_u32(bin: &mut Vec<u8>, xs: &[u32]) {
    for x in xs {
        bin.extend_from_slice(&x.to_le_bytes());
    }
}

/// Append one bufferView for whatever `push` appends, returning its index.
fn add_view(bin: &mut Vec<u8>, views: &mut Vec<serde_json::Value>, target: u32, push: &mut dyn FnMut(&mut Vec<u8>)) -> usize {
    let off = bin.len();
    push(bin);
    views.push(serde_json::json!({"buffer": 0, "byteOffset": off, "byteLength": bin.len() - off, "target": target}));
    views.len() - 1
}

/// The fixture glTF (JSON + embedded data: URI buffer): one mesh, TWO primitives (so two
/// materials), each with POSITION + TEXCOORD_0 + NORMAL. Primitives A and B share two positions
/// ((0,0,0) and (1,1,0)) with differing corner UVs = UV-seam wedges across primitives; today those
/// positions load as duplicated vertices (6 positions, no weld at load).
fn gltf_fixture() -> serde_json::Value {
    let positions_a = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
    let positions_b = [[0.0f32, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    let uv_a = [[0.0f32, 0.0], [1.0, 0.0], [1.0, 1.0]];
    let uv_b = [[0.0f32, 0.5], [1.0, 1.0], [0.0, 1.0]];
    let nrm_a = [[0.0f32, 0.0, 1.0]; 3];
    let nrm_b = [[0.0f32, 1.0, 0.0]; 3];
    let (idx_a, idx_b) = ([0u32, 1, 2], [0u32, 1, 2]);

    let mut bin = Vec::new();
    let mut views = Vec::new();
    let pos_a_view = add_view(&mut bin, &mut views, 34962, &mut |b| {
        for p in &positions_a {
            push_f32(b, p);
        }
    });
    let pos_b_view = add_view(&mut bin, &mut views, 34962, &mut |b| {
        for p in &positions_b {
            push_f32(b, p);
        }
    });
    let uv_a_view = add_view(&mut bin, &mut views, 34962, &mut |b| {
        for uv in &uv_a {
            push_f32(b, uv);
        }
    });
    let uv_b_view = add_view(&mut bin, &mut views, 34962, &mut |b| {
        for uv in &uv_b {
            push_f32(b, uv);
        }
    });
    let nrm_a_view = add_view(&mut bin, &mut views, 34962, &mut |b| {
        for n in &nrm_a {
            push_f32(b, n);
        }
    });
    let nrm_b_view = add_view(&mut bin, &mut views, 34962, &mut |b| {
        for n in &nrm_b {
            push_f32(b, n);
        }
    });
    let idx_a_view = add_view(&mut bin, &mut views, 34963, &mut |b| push_u32(b, &idx_a));
    let idx_b_view = add_view(&mut bin, &mut views, 34963, &mut |b| push_u32(b, &idx_b));

    let acc = |view: usize, count: usize, ty: &str, cty: u32, minmax: Option<([f32; 3], [f32; 3])>| -> serde_json::Value {
        let mut a = serde_json::json!({"bufferView": view, "componentType": cty, "count": count, "type": ty});
        if let Some((lo, hi)) = minmax {
            a["min"] = serde_json::json!(lo);
            a["max"] = serde_json::json!(hi);
        }
        a
    };
    let accessors = vec![
        acc(pos_a_view, 3, "VEC3", 5126, Some(([0.0, 0.0, 0.0], [1.0, 1.0, 0.0]))),
        acc(pos_b_view, 3, "VEC3", 5126, Some(([0.0, 0.0, 0.0], [1.0, 1.0, 0.0]))),
        acc(uv_a_view, 3, "VEC2", 5126, None),
        acc(uv_b_view, 3, "VEC2", 5126, None),
        acc(nrm_a_view, 3, "VEC3", 5126, None),
        acc(nrm_b_view, 3, "VEC3", 5126, None),
        acc(idx_a_view, 3, "SCALAR", 5125, None),
        acc(idx_b_view, 3, "SCALAR", 5125, None),
    ];

    serde_json::json!({
        "asset": {"version": "2.0", "generator": "attributes_step1 test fixture"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{
            "name": "two_materials",
            "primitives": [
                {"attributes": {"POSITION": 0, "TEXCOORD_0": 2, "NORMAL": 4}, "indices": 6, "material": 0, "mode": 4},
                {"attributes": {"POSITION": 1, "TEXCOORD_0": 3, "NORMAL": 5}, "indices": 7, "material": 1, "mode": 4}
            ]
        }],
        "materials": [
            {"name": "red", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.0, 0.0, 1.0]}},
            {"name": "blue", "pbrMetallicRoughness": {"baseColorFactor": [0.0, 0.0, 1.0, 1.0]}}
        ],
        "buffers": [{"byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", base64(&bin))}],
        "bufferViews": views,
        "accessors": accessors
    })
}

/// Read the JSON chunk back out of a written GLB.
fn glb_json(p: &Path) -> serde_json::Value {
    let b = std::fs::read(p).unwrap();
    assert_eq!(&b[..4], &b"glTF"[..], "not a GLB");
    assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), 2, "GLB version");
    let jlen = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&b[GLB_JSON_HDR..GLB_JSON_HDR + jlen]).unwrap()
}

#[test]
fn attributes_step1_gltf_texcoord_normal_materials_roundtrip() {
    let d = tmpdir("gltf");
    let src = d.join("attrs.gltf");
    std::fs::write(&src, serde_json::to_vec(&gltf_fixture()).unwrap()).unwrap();

    // Load: geometry must survive unchanged (this part passes today and proves the fixture loads).
    let (m, wa) = load_gltf_attrs(&src).unwrap();
    assert_eq!(m.n_verts(), 6, "positions of both primitives, concatenated in order");
    assert_eq!(m.n_faces(), 2, "one triangle per primitive");
    assert_eq!(
        m.positions,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        "positions must be carried exactly (f32 -> f64)"
    );
    assert_eq!(m.triangles, vec![[0u32, 1, 2], [3, 4, 5]], "connectivity must be carried exactly");

    // Write back (round-trip: load -> write) and check the step-1 contract on the OUTPUT GLB:
    // corner UVs, corner normals and the material assignment must all survive the write.
    let out = d.join("out.glb");
    save_glb_attrs(&out, &m, Some(&wa)).unwrap();
    let j = glb_json(&out);

    assert_eq!(
        j["meshes"][0]["primitives"].as_array().unwrap().len(),
        2,
        "step 1 not implemented: written GLB has {} primitive, contract needs 2 - material is per primitive in glTF, and save_glb writes one merged primitive with no materials (io.rs), so the assignment is lost here as well as the attributes below",
        j["meshes"][0]["primitives"].as_array().unwrap().len()
    );
    let attrs = &j["meshes"][0]["primitives"][0]["attributes"];
    let keys: Vec<String> = attrs.as_object().unwrap().keys().cloned().collect();
    assert!(
        keys.iter().any(|k| k == "TEXCOORD_0"),
        "step 1 not implemented: written GLB primitive has attributes {keys:?}, contract needs TEXCOORD_0 too - load_gltf reads POSITION + indices only and save_glb writes POSITION only (io.rs)"
    );
    assert!(
        keys.iter().any(|k| k == "NORMAL"),
        "step 1 not implemented: written GLB primitive has attributes {keys:?}, contract needs NORMAL too"
    );
    assert!(
        j["materials"].as_array().is_some_and(|m| m.len() == 2),
        "step 1 not implemented: written GLB must carry the 2 materials of the source primitives"
    );
    assert_eq!(j["meshes"][0]["primitives"][0]["material"], 0, "primitive A must keep material 0 (red)");
    assert_eq!(j["meshes"][0]["primitives"][1]["material"], 1, "primitive B must keep material 1 (blue)");

    // The written GLB must still load, with unchanged geometry (the legacy clause: adding
    // attributes must not perturb the position path).
    let back = load(&out).unwrap();
    assert_eq!(back.positions, m.positions, "written GLB positions must reload exactly");
    assert_eq!(back.triangles, m.triangles, "written GLB connectivity must reload exactly");
    let _ = std::fs::remove_dir_all(&d);
}
