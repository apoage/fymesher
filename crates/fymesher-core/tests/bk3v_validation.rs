//! FYM-BK3v (validation lane) fixtures the implementing lane did not have:
//! 1. alpha-tested high (a foliage card): correspondence rays pass through the cut-out part (GLM-LC1 (c) item 2)
//! 2. a leaf: one sheet baked from both sides (the back side has no surface to hit: neutral normal, card colour)
//! 3. a mirrored instance with negative scale in a glTF file: the loader flips the winding (GLM-LC1 (c) item 4)
//! 4. `--normal-y directx` negates G only (R and B byte-identical)

#![allow(clippy::field_reassign_with_default, clippy::needless_range_loop)]

use std::sync::Arc;

use fymesher_core::attrs::{GltfMaterialSource, MatRef, WedgeAttrs};
use fymesher_core::bake::{bake_in_memory, BakeMap, BakeParams, CageMode, NormalY};
use fymesher_core::TriMesh;
use serde_json::json;

fn decode_png_u8(bytes: &[u8]) -> (u32, u32, usize, Vec<u8>) {
    let dec = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut r = dec.read_info().unwrap();
    let mut buf = vec![0u8; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    let ch = info.color_type.samples();
    buf.truncate(info.buffer_size());
    (info.width, info.height, ch, buf)
}

/// Texel `(x, y_vup)` of a top-row-first PNG buffer.
fn px(img: &[u8], w: u32, h: u32, ch: usize, x: u32, y_vup: u32) -> Vec<u8> {
    let row = (h - 1 - y_vup) as usize;
    let i = (row * w as usize + x as usize) * ch;
    img[i..i + ch].to_vec()
}

fn quad(z: f64, x0: f64, x1: f64, up: bool) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let p = vec![[x0, 0.0, z], [x1, 0.0, z], [x1, 1.0, z], [x0, 1.0, z]];
    let t = if up { vec![[0, 1, 2], [0, 2, 3]] } else { vec![[0, 2, 1], [0, 3, 2]] };
    (p, t)
}

fn unit_low() -> (TriMesh, WedgeAttrs) {
    let (p, t) = quad(0.0, 0.0, 1.0, true);
    let mut w = WedgeAttrs::default();
    w.uv0 = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    w.normal = vec![[0.0, 0.0, 1.0]; 6];
    (TriMesh::new(p, t), w)
}

fn png_of<'a>(out: &'a fymesher_core::bake::BakeOutput, name: &str) -> &'a [u8] {
    &out.png_files.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no {name}")).1
}

#[test]
fn alpha_masked_card_lets_correspondence_rays_through() {
    // High: a fully cut-out card (MASK, alpha 0, red) at z = 0 over an opaque blue ground at z = -0.03.
    let (mut p, mut t) = quad(0.0, 0.0, 1.0, true);
    let (p2, t2) = quad(-0.03, 0.0, 1.0, true);
    let off = p.len() as u32;
    p.extend(p2);
    t.extend(t2.iter().map(|tr| [tr[0] + off, tr[1] + off, tr[2] + off]));
    let high = TriMesh::new(p, t);
    let mut hw = WedgeAttrs::default();
    hw.material = vec![0, 0, 1, 1];
    hw.materials = vec![
        MatRef { name: Some("card".into()), base_color: Some([1.0, 0.0, 0.0, 0.0]) },
        MatRef { name: Some("ground".into()), base_color: Some([0.0, 0.0, 1.0, 1.0]) },
    ];
    hw.gltf_src = Some(Arc::new(GltfMaterialSource {
        materials: vec![
            json!({"name": "card", "alphaMode": "MASK", "alphaCutoff": 0.5,
                   "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.0, 0.0, 0.0]}}),
            json!({"name": "ground", "pbrMetallicRoughness": {"baseColorFactor": [0.0, 0.0, 1.0, 1.0]}}),
        ],
        src_of: vec![Some(0), Some(1)],
        ..Default::default()
    }));
    let (low, lw) = unit_low();
    let params = BakeParams {
        maps: vec![BakeMap::Color],
        size: 32,
        tile_size: 32,
        margin_px: Some(0),
        supersample: 1,
        cage: CageMode::Fixed(0.01),
        max_distance: Some(0.1),
        write_glb: false,
        ..BakeParams::default()
    };
    let out = bake_in_memory(high, Some(hw), true, low, Some(&lw), true, &params).expect("bake card");
    let (w, h, ch, img) = decode_png_u8(png_of(&out, "color.png"));
    let c = px(&img, w, h, ch, 16, 16);
    assert!(
        c[2] > 200 && c[0] < 40,
        "a ray must pass through the cut-out card to the blue ground, got {c:?} (red = it hit the transparent card)"
    );
}

#[test]
fn leaf_single_sheet_baked_from_both_sides() {
    // High: one green sheet at z = 0 facing +Z. Low: the same sheet twice (top +Z, bottom -Z) on two UV islands.
    let (hp, ht) = quad(0.0, 0.0, 1.0, true);
    let high = TriMesh::new(hp, ht);
    let mut hw = WedgeAttrs::default();
    hw.color0 = vec![[0.1, 0.8, 0.1, 1.0]; 6];
    let (mut lp, mut lt) = quad(0.0, 0.0, 1.0, true);
    let (bp, bt) = quad(0.0, 0.0, 1.0, false);
    lp.extend(bp);
    lt.extend(bt.iter().map(|tr| [tr[0] + 4, tr[1] + 4, tr[2] + 4]));
    let low = TriMesh::new(lp, lt);
    let mut lw = WedgeAttrs::default();
    // top island u in [0, 0.45], bottom island u in [0.55, 1]
    let top = |q: [f64; 3]| [(0.45 * q[0]) as f32, q[1] as f32];
    let bot = |q: [f64; 3]| [(0.55 + 0.45 * q[0]) as f32, q[1] as f32];
    for (k, tr) in low.triangles.iter().enumerate() {
        for &v in tr {
            let q = low.positions[v as usize];
            lw.uv0.push(if k < 2 { top(q) } else { bot(q) });
            lw.normal.push(if k < 2 { [0.0, 0.0, 1.0] } else { [0.0, 0.0, -1.0] });
        }
    }
    let params = BakeParams {
        maps: vec![BakeMap::Color, BakeMap::Normal],
        size: 64,
        tile_size: 64,
        margin_px: Some(2),
        supersample: 1,
        write_glb: false,
        ..BakeParams::default()
    };
    let out = bake_in_memory(high, Some(hw), true, low, Some(&lw), true, &params).expect("bake leaf");
    let (w, h, ch, col) = decode_png_u8(png_of(&out, "color.png"));
    let (_, _, nch, nrm) = decode_png_u8(png_of(&out, "normal.png"));
    for (name, x) in [("top", 14u32), ("bottom", 50u32)] {
        let c = px(&col, w, h, ch, x, 32);
        let n = px(&nrm, w, h, nch, x, 32);
        // linear (0.1, 0.8, 0.1) is sRGB (89, 231, 89)
        assert!(c[1] > 200 && c[0] < 110 && c[2] < 110, "{name} side colour must be the leaf's green, got {c:?}");
        assert!(n[2] > 240 && (n[0] as i32 - 128).abs() <= 3 && (n[1] as i32 - 128).abs() <= 3,
            "{name} side normal must be flat (128,128,255), got {n:?}");
    }
}

/// Minimal glTF binary: one triangle-list mesh with POSITION only, instanced by `nodes`.
fn write_glb(path: &std::path::Path, pos: &[[f32; 3]], idx: &[u32], nodes: serde_json::Value) {
    let mut bin: Vec<u8> = pos.iter().flat_map(|p| p.iter().flat_map(|c| c.to_le_bytes())).collect();
    let ib = bin.len();
    bin.extend(idx.iter().flat_map(|i| i.to_le_bytes()));
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in pos {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    let n_nodes = nodes.as_array().unwrap().len();
    let g = json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": (0..n_nodes).collect::<Vec<_>>()}],
        "nodes": nodes,
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": pos.len(), "type": "VEC3", "min": mn, "max": mx},
            {"bufferView": 1, "componentType": 5125, "count": idx.len(), "type": "SCALAR"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": ib},
                        {"buffer": 0, "byteOffset": ib, "byteLength": idx.len() * 4}],
        "buffers": [{"byteLength": bin.len()}]
    });
    let mut js = serde_json::to_vec(&g).unwrap();
    while !js.len().is_multiple_of(4) {
        js.push(b' ');
    }
    let mut out = Vec::new();
    out.extend(0x4654_6C67u32.to_le_bytes());
    out.extend(2u32.to_le_bytes());
    out.extend(((12 + 8 + js.len() + 8 + bin.len()) as u32).to_le_bytes());
    out.extend((js.len() as u32).to_le_bytes());
    out.extend(0x4E4F_534Au32.to_le_bytes());
    out.extend(&js);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(0x004E_4942u32.to_le_bytes());
    out.extend(&bin);
    std::fs::write(path, out).unwrap();
}

#[test]
fn negative_scale_instance_keeps_outward_winding_after_load() {
    // A +Y-facing (glTF Y-up) quad, instanced twice: as is, and mirrored with scale (-1, 1, 1). A renderer flips the
    // winding of a negative-determinant instance; the loaded mesh must too, or back-face rejection and the tangent
    // handedness see the mirrored half inside out.
    let dir = std::path::PathBuf::from(std::env::var("TMPDIR").unwrap_or_else(|_| env!("CARGO_TARGET_TMPDIR").into()))
        .join(format!("bk3v_negscale_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("mirror.glb");
    let pos = [[0.1f32, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, -1.0], [0.1, 0.0, -1.0]];
    write_glb(&path, &pos, &[0, 1, 2, 0, 2, 3], json!([{"mesh": 0}, {"mesh": 0, "scale": [-1.0, 1.0, 1.0]}]));
    let (m, _) = fymesher_core::attrs::load_attrs(&path).expect("load mirrored glb");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(m.n_faces(), 4);
    for f in 0..4 {
        let (a, b, c) = m.tri(f);
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        assert!(ny > 0.0, "face {f} (centroid x = {:.2}) faces -Y after load: the negative-scale instance kept its winding",
            (a[0] + b[0] + c[0]) / 3.0);
    }
}

#[test]
fn directx_switch_negates_green_only() {
    let n = 24usize;
    let mut p = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let (x, y) = (i as f64 / n as f64, j as f64 / n as f64);
            p.push([x, y, 0.04 * (6.0 * x).sin() * (5.0 * y).cos()]);
        }
    }
    let mut t = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let a = (j * (n + 1) + i) as u32;
            let s = (n + 1) as u32;
            t.push([a, a + 1, a + s + 1]);
            t.push([a, a + s + 1, a + s]);
        }
    }
    let high = TriMesh::new(p, t);
    let (low, lw) = unit_low();
    let mk = |y: NormalY| BakeParams {
        maps: vec![BakeMap::Normal],
        size: 64,
        tile_size: 64,
        margin_px: Some(2),
        normal_y: y,
        write_glb: false,
        ..BakeParams::default()
    };
    let gl = bake_in_memory(high.clone(), None, true, low.clone(), Some(&lw), true, &mk(NormalY::OpenGl)).unwrap();
    let dx = bake_in_memory(high, None, true, low, Some(&lw), true, &mk(NormalY::DirectX)).unwrap();
    let (_, _, ch, a) = decode_png_u8(png_of(&gl, "normal.png"));
    let (_, _, _, b) = decode_png_u8(png_of(&dx, "normal.png"));
    let mut g_changed = 0;
    for i in 0..a.len() / ch {
        let (pa, pb) = (&a[i * ch..i * ch + ch], &b[i * ch..i * ch + ch]);
        assert_eq!(pa[0], pb[0], "R changed at texel {i}");
        assert_eq!(pa[2], pb[2], "B changed at texel {i}");
        assert!((pa[1] as i32 + pb[1] as i32 - 255).abs() <= 1, "G not negated at texel {i}: {} vs {}", pa[1], pb[1]);
        g_changed += (pa[1] != pb[1]) as usize;
    }
    assert!(g_changed > a.len() / ch / 4, "the fixture must have G slopes to flip ({g_changed})");
}

#[test]
fn cage_ray_starts_exactly_one_cage_offset_out() {
    // High: the red surface at z = 0 and a blue up-facing sheet floating at z = 0.015. Fixed cage 0.01: the ray starts
    // at z = 0.01, below the sheet, and must see red. A cage offset applied twice (start at 0.02, mutant M8) sees blue.
    let (mut p, mut t) = quad(0.0, 0.0, 1.0, true);
    let (p2, t2) = quad(0.015, 0.0, 1.0, true);
    let off = p.len() as u32;
    p.extend(p2);
    t.extend(t2.iter().map(|tr| [tr[0] + off, tr[1] + off, tr[2] + off]));
    let high = TriMesh::new(p, t);
    let mut hw = WedgeAttrs::default();
    hw.color0 = [[[1.0, 0.0, 0.0, 1.0]; 6], [[0.0, 0.0, 1.0, 1.0]; 6]].concat();
    let (low, lw) = unit_low();
    let params = BakeParams {
        maps: vec![BakeMap::Color],
        size: 32,
        tile_size: 32,
        margin_px: Some(0),
        supersample: 1,
        cage: CageMode::Fixed(0.01),
        max_distance: Some(0.1),
        write_glb: false,
        ..BakeParams::default()
    };
    let out = bake_in_memory(high, Some(hw), true, low, Some(&lw), true, &params).expect("bake floater");
    let (w, h, ch, img) = decode_png_u8(png_of(&out, "color.png"));
    let c = px(&img, w, h, ch, 16, 16);
    assert!(c[0] > 200 && c[2] < 40, "the cage ray must start below the floating sheet, got {c:?}");
}
