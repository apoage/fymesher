//! FYM-BK5: the known gaps of the internal baker (FYM-BK3v "Not fixed (named)", GLM-LF1 / GLM-LF2), each red-first:
//! 1. a high normal map bound to TEXCOORD_1 gets its tangent basis from UV set 1, not set 0 (GLM-LF1-1);
//! 2. `--udim --maps height`: one scale for the asset by default + per-tile scales in the report (GLM-LF1-3);
//! 3. alpha-MASK cut-outs do not occlude ao / bent_normal / thickness rays;
//! 4. the default gutter follows the map size (mip-4 safe at 1024 and above);
//! 5. a high texture is decoded only when a requested map samples it.

#![allow(clippy::field_reassign_with_default, clippy::needless_range_loop)]

use std::f64::consts::TAU;
use std::sync::Arc;

use fymesher_core::attrs::{GltfMaterialSource, MatRef, WedgeAttrs};
use fymesher_core::bake::{bake_in_memory, BakeOutput, BakeParams};
use fymesher_core::TriMesh;
use serde_json::{json, Value};

// ---------------------------------------------------------------------------------------------------------------
// helpers

fn decode_png(bytes: &[u8]) -> (u32, u32, usize, u8, Vec<u16>) {
    let dec = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut r = dec.read_info().unwrap();
    let mut buf = vec![0u8; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    let ch = info.color_type.samples();
    buf.truncate(info.buffer_size());
    let (bits, vals) = match info.bit_depth {
        png::BitDepth::Eight => (8u8, buf.iter().map(|&b| b as u16).collect()),
        png::BitDepth::Sixteen => (16u8, buf.chunks(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect()),
        other => panic!("unexpected bit depth {other:?}"),
    };
    (info.width, info.height, ch, bits, vals)
}

/// Value of channel `c` at texel `(x, y_vup)` of a top-row-first PNG buffer.
fn at(img: &[u16], w: u32, h: u32, ch: usize, x: u32, y_vup: u32, c: usize) -> u16 {
    let row = (h - 1 - y_vup) as usize;
    img[(row * w as usize + x as usize) * ch + c]
}

fn png_of<'a>(out: &'a BakeOutput, name: &str) -> &'a [u8] {
    &out.png_files.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no {name}")).1
}

fn encode_rgba_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut wr = enc.write_header().unwrap();
        wr.write_image_data(rgba).unwrap();
    }
    out
}

fn params_json(v: Value) -> BakeParams {
    serde_json::from_value(v).expect("BakeParams from JSON")
}

/// Axis-aligned quad in the plane `z`, corners `(x0, y0)..(x1, y1)`, two triangles facing `+Z` (or `-Z`).
fn quad(z: f64, x0: f64, y0: f64, x1: f64, y1: f64, up: bool) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let p = vec![[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]];
    let t = if up { vec![[0, 1, 2], [0, 2, 3]] } else { vec![[0, 2, 1], [0, 3, 2]] };
    (p, t)
}

fn append(dst: &mut (Vec<[f64; 3]>, Vec<[u32; 3]>), src: (Vec<[f64; 3]>, Vec<[u32; 3]>)) {
    let off = dst.0.len() as u32;
    dst.0.extend(src.0);
    dst.1.extend(src.1.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
}

/// The unit low quad at z = 0, V-up UVs = (x, y), normal +Z.
fn unit_low() -> (TriMesh, WedgeAttrs) {
    let (p, t) = quad(0.0, 0.0, 0.0, 1.0, 1.0, true);
    let mut w = WedgeAttrs::default();
    w.uv0 = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    w.normal = vec![[0.0, 0.0, 1.0]; 6];
    (TriMesh::new(p, t), w)
}

// ---------------------------------------------------------------------------------------------------------------
// 1. normal map on TEXCOORD_1 (GLM-LF1-1)

/// Tangent-space normal of the analytic normal map as a function of the texture's own `u`.
fn nmap_fn(u: f64) -> [f64; 3] {
    let nx = 0.6 * (TAU * u).sin();
    let ny = 0.4 * (TAU * u).cos();
    [nx, ny, (1.0 - nx * nx - ny * ny).sqrt()]
}

/// A 64 x 64 normal map that varies along `u` only.
fn nmap_png() -> Vec<u8> {
    let (w, h) = (64u32, 64u32);
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            let n = nmap_fn((x as f64 + 0.5) / w as f64);
            for k in 0..3 {
                rgba.push(((0.5 * n[k] + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8);
            }
            rgba.push(255);
        }
    }
    encode_rgba_png(w, h, &rgba)
}

/// High = the unit quad (glTF, V-down UVs). `uv0 = (x, 1 - y)` (identity in V-up); `uv1 = (y, x)` = set 0 rotated
/// 90 degrees: in V-up `u1 = y`, `v1 = 1 - x`, so the set-1 tangent is `+Y` and its bitangent `-X`.
fn rotated_uv1_high(with_uv0: bool) -> (TriMesh, WedgeAttrs) {
    let (p, t) = quad(0.0, 0.0, 0.0, 1.0, 1.0, true);
    let mesh = TriMesh::new(p, t);
    let mut w = WedgeAttrs::default();
    let mut uv0 = Vec::new();
    let mut uv1 = Vec::new();
    for tr in &mesh.triangles {
        for &v in tr {
            let q = mesh.positions[v as usize];
            uv0.push([q[0] as f32, (1.0 - q[1]) as f32]);
            uv1.push([q[1] as f32, q[0] as f32]);
        }
    }
    if with_uv0 {
        w.uv0 = uv0;
    }
    w.uv_extra = vec![uv1];
    w.normal = vec![[0.0, 0.0, 1.0]; 6];
    w.material = vec![0, 0];
    w.materials = vec![MatRef { name: Some("nm".into()), base_color: Some([0.8, 0.8, 0.8, 1.0]) }];
    w.gltf_src = Some(Arc::new(GltfMaterialSource {
        materials: vec![json!({"name": "nm", "normalTexture": {"index": 0, "texCoord": 1}})],
        textures: vec![json!({"source": 0})],
        images: vec![json!({"mimeType": "image/png"})],
        image_bytes: vec![Some(nmap_png())],
        image_files: vec![None],
        src_of: vec![Some(0)],
        ..Default::default()
    }));
    (mesh, w)
}

/// PSNR (dB, 8-bit) of the baked `normal.png` against the analytic reference over the texels strictly inside the quad.
fn normal_psnr_vs_analytic(out: &BakeOutput) -> f64 {
    let (w, h, ch, bits, img) = decode_png(png_of(out, "normal.png"));
    assert_eq!(bits, 8);
    let mut se = 0.0f64;
    let mut n = 0usize;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            // low texel centre = world point (x, y) on the quad; set-1 u = world y
            let py = (y as f64 + 0.5) / h as f64;
            let t = nmap_fn(py);
            // world = t.x * T1 + t.y * B1 + t.z * N with T1 = +Y, B1 = -X, N = +Z; low frame = (X, Y, Z)
            let world = [-t[1], t[0], t[2]];
            for k in 0..3 {
                let want = (0.5 * world[k] + 0.5) * 255.0;
                let got = at(&img, w, h, ch, x, y, k) as f64;
                se += (got - want) * (got - want);
                n += 1;
            }
        }
    }
    let mse = (se / n as f64).max(1e-12);
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

fn bake_nm(high: (TriMesh, WedgeAttrs)) -> BakeOutput {
    let (low, lw) = unit_low();
    let params = params_json(json!({
        "maps": ["normal"], "size": 64, "tile_size": 64, "margin_px": 0, "supersample": 1,
        "cage": 0.01, "max_distance": 0.1, "write_glb": false, "backend": "cpu"
    }));
    bake_in_memory(high.0, Some(high.1), false, low, Some(&lw), true, &params).expect("bake normal map")
}

#[test]
fn bk5_normal_map_on_texcoord1_uses_its_own_tangent_basis() {
    let out = bake_nm(rotated_uv1_high(true));
    let psnr = normal_psnr_vs_analytic(&out);
    assert!(psnr >= 40.0, "baked normal vs analytic reference: {psnr:.2} dB < 40 dB (tangent basis from the wrong UV set?)");
}

#[test]
fn bk5_normal_map_on_texcoord1_without_uv0_is_not_dropped() {
    let out = bake_nm(rotated_uv1_high(false));
    let psnr = normal_psnr_vs_analytic(&out);
    assert!(psnr >= 40.0, "high without TEXCOORD_0: {psnr:.2} dB < 40 dB (normal-map detail dropped?)");
}

// ---------------------------------------------------------------------------------------------------------------
// 2. UDIM height scale (GLM-LF1-3)

/// Low: two quads at z = 0, left (x in [-2, -0.2]) on UDIM 1001, right (x in [0.2, 2]) on 1002.
/// High: the left quad lifted to z = +0.01, the right one sunk to z = -0.03 (different ranges per tile).
fn udim_height_case() -> (TriMesh, TriMesh, WedgeAttrs) {
    let mut hi = quad(0.01, -2.0, -1.0, -0.2, 1.0, true);
    append(&mut hi, quad(-0.03, 0.2, -1.0, 2.0, 1.0, true));
    let mut lo = quad(0.0, -2.0, -1.0, -0.2, 1.0, true);
    append(&mut lo, quad(0.0, 0.2, -1.0, 2.0, 1.0, true));
    let low = TriMesh::new(lo.0, lo.1);
    let mut lw = WedgeAttrs::default();
    for (f, tr) in low.triangles.iter().enumerate() {
        for &v in tr {
            let q = low.positions[v as usize];
            let (x0, u0) = if f < 2 { (-2.0, 0.15) } else { (0.2, 1.15) };
            let u = u0 + 0.7 * (q[0] - x0) / 1.8;
            let vv = 0.15 + 0.7 * (q[1] + 1.0) / 2.0;
            lw.uv0.push([u as f32, vv as f32]);
            lw.normal.push([0.0, 0.0, 1.0]);
        }
    }
    (TriMesh::new(hi.0, hi.1), low, lw)
}

fn bake_udim_height(extra: Value) -> BakeOutput {
    let (high, low, lw) = udim_height_case();
    let mut pj = json!({
        "maps": ["height"], "size": 64, "tile_size": 64, "margin_px": 2, "supersample": 1,
        "udim": true, "cage": 0.06, "max_distance": 0.2, "write_glb": false, "backend": "cpu"
    });
    for (k, v) in extra.as_object().unwrap() {
        pj[k] = v.clone();
    }
    bake_in_memory(high, None, true, low, Some(&lw), true, &params_json(pj)).expect("bake udim height")
}

/// Signed displacement decoded from the centre texel of `height.<tile>.png` with `(midlevel, scale)`.
fn decoded_h(out: &BakeOutput, tile: u32, midlevel: f64, scale: f64) -> f64 {
    let (w, h, ch, bits, img) = decode_png(png_of(out, &format!("height.{tile}.png")));
    assert_eq!(bits, 16);
    let v = at(&img, w, h, ch, w / 2, h / 2, 0) as f64 / 65535.0;
    (v - midlevel) * scale
}

#[test]
fn bk5_udim_height_default_is_one_global_scale_that_reverses_every_tile() {
    let out = bake_udim_height(json!({}));
    let rep = serde_json::to_value(&out.report).unwrap();
    let hm = &rep["maps"]["height"];
    let scale = hm["scale"].as_f64().expect("global height scale");
    let mid = hm["midlevel"].as_f64().unwrap();
    for (tile, want) in [(1001u32, 0.01f64), (1002, -0.03)] {
        let got = decoded_h(&out, tile, mid, scale);
        assert!((got - want).abs() < 2e-4, "tile {tile}: reported global scale {scale} gives {got}, source {want}");
    }
    // per-tile entries are reported as well (keyed by tile number)
    for tile in ["1001", "1002"] {
        let t = &hm["tiles"][tile];
        assert!(t.is_object(), "maps.height.tiles.{tile} missing: {hm}");
        assert!((t["scale"].as_f64().unwrap() - scale).abs() < 1e-12, "global mode: every tile carries the global scale");
        assert!(t["observed_range"].is_array());
    }
    assert_eq!(hm["range_mode"], "global");
}

// FYM-BK7f (GPT-BK7r): the six sub-stage timers of a `--udim` report cover every atlas, and `write.encode` includes
// the deferred height encode (`--maps height` encodes no PNG inside an atlas, so a first-atlas-only report says 0 s
// although two PNGs were encoded). No wall-clock threshold: only presence, finiteness and "> 0" of real work.
#[test]
fn bk7f_udim_substage_seconds_include_the_deferred_height_encode() {
    let out = bake_udim_height(json!({}));
    let st = &out.report.stage_seconds;
    for k in ["tiles.raster", "tiles.trace", "tiles.shade", "tiles.blit", "write.dilate", "write.encode"] {
        let v = *st.get(k).unwrap_or_else(|| panic!("stage_seconds.{k} missing: {st:?}"));
        assert!(v.is_finite() && v >= 0.0, "{k} = {v}");
    }
    assert_eq!(out.png_files.iter().filter(|(n, b)| n.starts_with("height.") && !b.is_empty()).count(), 2);
    assert!(st["write.encode"] > 0.0, "two height PNGs were encoded, write.encode = {}", st["write.encode"]);
    assert!(st["write.dilate"] > 0.0, "margin 2 dilation ran on both atlases, write.dilate = {}", st["write.dilate"]);
}

#[test]
fn bk5_udim_height_tile_mode_reports_per_tile_scales_that_reverse_each_tile() {
    let out = bake_udim_height(json!({"height_range": "tile"}));
    let rep = serde_json::to_value(&out.report).unwrap();
    let hm = &rep["maps"]["height"];
    assert_eq!(hm["range_mode"], "tile");
    for (tile, want) in [("1001", 0.01f64), ("1002", -0.03)] {
        let t = &hm["tiles"][tile];
        let scale = t["scale"].as_f64().unwrap_or_else(|| panic!("maps.height.tiles.{tile}.scale missing: {hm}"));
        let mid = t["midlevel"].as_f64().unwrap();
        let got = decoded_h(&out, tile.parse().unwrap(), mid, scale);
        assert!((got - want).abs() < 2e-4, "tile {tile}: per-tile scale {scale} gives {got}, source {want}");
        // tile mode uses the full 16-bit range of each tile: |h| maps to the edge of [0, 1]
        assert!((scale - 2.0 * want.abs()).abs() < 1e-6, "tile {tile}: scale {scale} != 2 * |{want}|");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 3. alpha cut-outs in hemisphere rays

/// High: the unit ground quad (opaque grey), optionally with a big card 0.05 above it and another 0.05 below it,
/// both alpha-MASK with alpha `card_alpha` (0 = fully cut out).
fn leaf_cards_high(card_alpha: Option<f32>) -> (TriMesh, WedgeAttrs) {
    let mut m = quad(0.0, 0.0, 0.0, 1.0, 1.0, true);
    if card_alpha.is_some() {
        append(&mut m, quad(0.05, -1.0, -1.0, 2.0, 2.0, true));
        append(&mut m, quad(-0.05, -1.0, -1.0, 2.0, 2.0, true));
    }
    let a = card_alpha.unwrap_or(1.0);
    let mesh = TriMesh::new(m.0, m.1);
    let mut w = WedgeAttrs::default();
    w.material = if card_alpha.is_some() { vec![0, 0, 1, 1, 1, 1] } else { vec![0, 0] };
    w.materials = vec![
        MatRef { name: Some("ground".into()), base_color: Some([0.5, 0.5, 0.5, 1.0]) },
        MatRef { name: Some("leaf".into()), base_color: Some([0.1, 0.8, 0.1, a]) },
    ];
    w.gltf_src = Some(Arc::new(GltfMaterialSource {
        materials: vec![
            json!({"name": "ground", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1.0]}}),
            json!({"name": "leaf", "alphaMode": "MASK", "alphaCutoff": 0.5,
                   "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.8, 0.1, a]}}),
        ],
        src_of: vec![Some(0), Some(1)],
        ..Default::default()
    }));
    (mesh, w)
}

fn bake_hemi(card_alpha: Option<f32>) -> BakeOutput {
    let (high, hw) = leaf_cards_high(card_alpha);
    let (low, lw) = unit_low();
    let params = params_json(json!({
        "maps": ["ao", "bent_normal", "thickness"], "size": 16, "tile_size": 32, "margin_px": 0, "supersample": 1,
        "rays": 32, "cage": 0.01, "max_distance": 0.03, "ao_distance": 0.5, "thickness_distance": 0.5,
        "write_glb": false, "backend": "cpu"
    }));
    bake_in_memory(high, Some(hw), true, low, Some(&lw), true, &params).expect("bake hemisphere maps")
}

#[test]
fn bk5_cutout_cards_do_not_occlude_ao_bent_normal_or_thickness() {
    // control: the same cards opaque (alpha 1 >= cutoff) DO occlude, so the fixture discriminates
    let opaque = bake_hemi(Some(1.0));
    let (w, h, ch, _, ao) = decode_png(png_of(&opaque, "ao.png"));
    let (tw, th, tch, _, thick) = decode_png(png_of(&opaque, "thickness.png"));
    assert!(at(&ao, w, h, ch, 8, 8, 0) < 128, "control: an opaque card 0.05 above must occlude AO");
    assert!(at(&thick, tw, th, tch, 8, 8, 0) < 128, "control: an opaque card 0.05 below must stop thickness rays");

    // fully cut-out cards bake exactly like no cards at all
    let cut = bake_hemi(Some(0.0));
    let bare = bake_hemi(None);
    for name in ["ao.png", "bent_normal.png", "thickness.png"] {
        let (w, h, ch, _, a) = decode_png(png_of(&cut, name));
        let (_, _, _, _, b) = decode_png(png_of(&bare, name));
        let n_diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        assert_eq!(n_diff, 0, "{name}: cut-out cards changed {n_diff} values (first texel {:?} vs {:?})",
            (0..ch).map(|c| at(&a, w, h, ch, 8, 8, c)).collect::<Vec<_>>(),
            (0..ch).map(|c| at(&b, w, h, ch, 8, 8, c)).collect::<Vec<_>>());
    }
    let (w, h, ch, _, ao) = decode_png(png_of(&cut, "ao.png"));
    assert_eq!(at(&ao, w, h, ch, 8, 8, 0), 255, "AO under a fully cut-out card must be unoccluded");
}

/// GPU stage (`--features gpu`, run under `orch-res run gpu`): hemisphere rays on a high with alpha-MASK cut-outs give
/// the same bytes as the CPU on the bare ground (the GPU kernel has no textures; such bakes trace their hemisphere
/// rays on the CPU).
#[cfg(feature = "gpu")]
#[test]
fn bk5_gpu_cutout_cards_match_cpu_bare_ground() {
    let (high, hw) = leaf_cards_high(Some(0.0));
    let (low, lw) = unit_low();
    let params = params_json(json!({
        "maps": ["ao", "bent_normal", "thickness"], "size": 16, "tile_size": 32, "margin_px": 0, "supersample": 1,
        "rays": 32, "cage": 0.01, "max_distance": 0.03, "ao_distance": 0.5, "thickness_distance": 0.5,
        "write_glb": false, "backend": "gpu"
    }));
    let gpu = bake_in_memory(high, Some(hw), true, low, Some(&lw), true, &params).expect("gpu bake");
    assert_eq!(gpu.report.backend_used, "gpu", "a WebGPU adapter must be available under the gpu test gate");
    let bare = bake_hemi(None);
    for name in ["ao.png", "bent_normal.png", "thickness.png"] {
        assert_eq!(png_of(&gpu, name), png_of(&bare, name), "{name}: GPU bake with cut-out cards != CPU bare ground");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 4. default gutter vs mips

/// Low: two UV islands on one plane; island A's right edge ends exactly on the first texel of a 16-texel mip-4 block
/// so a block holding island texels also holds texels 9..15 px outside the island (beyond an 8 px gutter).
fn gutter_case(size: u32) -> (TriMesh, WedgeAttrs, TriMesh, WedgeAttrs, [u32; 4]) {
    let s = size as f64;
    // island A: u in [0.1, (16 * k + 0.6) / size]; island B: u in [0.6, 0.9]; both v in [0.1, 0.9]
    let k = ((0.4 * s) / 16.0).floor();
    let ua1 = (16.0 * k + 0.6) / s;
    let mut hi = quad(0.0, 0.0, 0.0, 1.0, 1.0, true);
    append(&mut hi, quad(0.0, 2.0, 0.0, 3.0, 1.0, true));
    let high = TriMesh::new(hi.0, hi.1);
    let mut hw = WedgeAttrs::default();
    for f in 0..4 {
        let c = if f < 2 { [0.9, 0.1, 0.1, 1.0] } else { [0.1, 0.1, 0.9, 1.0] };
        hw.color0.extend([c, c, c]);
    }
    let low = high.clone();
    let mut lw = WedgeAttrs::default();
    for (f, tr) in low.triangles.iter().enumerate() {
        for &v in tr {
            let q = low.positions[v as usize];
            let (u0, u1, x0) = if f < 2 { (0.1, ua1, 0.0) } else { (0.6, 0.9, 2.0) };
            lw.uv0.push([(u0 + (u1 - u0) * (q[0] - x0)) as f32, (0.1 + 0.8 * q[1]) as f32]);
            lw.normal.push([0.0, 0.0, 1.0]);
        }
    }
    // texel rect strictly inside island A (x0, y0, x1, y1), V-up
    let inner = [(0.1 * s) as u32 + 2, (0.1 * s) as u32 + 2, (16.0 * k) as u32 - 2, (0.9 * s) as u32 - 2];
    (high, hw, low, lw, inner)
}

fn bake_gutter(size: u32, margin: Option<u32>) -> BakeOutput {
    let (high, hw, low, lw, _) = gutter_case(size);
    let mut pj = json!({
        "maps": ["color"], "size": size, "supersample": 1, "cage": 0.01, "max_distance": 0.05,
        "write_glb": false, "backend": "cpu"
    });
    if let Some(m) = margin {
        pj["margin_px"] = json!(m);
    }
    bake_in_memory(high, Some(hw), true, low, Some(&lw), true, &params_json(pj)).expect("bake gutter case")
}

/// Box-filtered mip `level` (block edge `2^level`) of channel `c`, as f64 means.
fn box_mip(img: &[u16], w: u32, h: u32, ch: usize, level: u32, c: usize) -> Vec<f64> {
    let b = 1u32 << level;
    let (mw, mh) = (w / b, h / b);
    let mut out = vec![0.0; (mw * mh) as usize];
    for my in 0..mh {
        for mx in 0..mw {
            let mut s = 0.0;
            for y in 0..b {
                for x in 0..b {
                    s += at(img, w, h, ch, mx * b + x, my * b + y, c) as f64;
                }
            }
            out[(my * mw + mx) as usize] = s / (b * b) as f64;
        }
    }
    out
}

#[test]
fn bk5_default_gutter_is_mip4_safe_at_1024() {
    let size = 1024u32;
    let def = bake_gutter(size, None);
    let wide = bake_gutter(size, Some(64));
    let (w, h, ch, _, a) = decode_png(png_of(&def, "color.png"));
    let (_, _, _, _, b) = decode_png(png_of(&wide, "color.png"));
    // a mip-4 block that holds an island texel must not see the background fill: compare it with a 64 px gutter
    let mut worst = 0.0f64;
    let blk = 16u32;
    for c in 0..3 {
        let ma = box_mip(&a, w, h, ch, 4, c);
        let mb = box_mip(&b, w, h, ch, 4, c);
        for my in 0..h / blk {
            for mx in 0..w / blk {
                // blocks that hold island texels: island A u in [0.1, ~0.39], island B u in [0.6, 0.9], v in [0.1, 0.9]
                let (x0, x1, y0, y1) = (mx * blk, mx * blk + blk, my * blk, my * blk + blk);
                let u_in = |lo: f64, hi: f64| (x1 as f64) > lo * size as f64 && (x0 as f64) < hi * size as f64;
                let v_in = (y1 as f64) > 0.1 * size as f64 && (y0 as f64) < 0.9 * size as f64;
                if v_in && (u_in(0.1, 0.4) || u_in(0.6, 0.9)) {
                    let i = (my * (w / blk) + mx) as usize;
                    worst = worst.max((ma[i] - mb[i]).abs());
                }
            }
        }
    }
    assert!(worst <= 2.0, "default gutter at 1024: a mip-4 block holding island texels differs by {worst:.2} LSB from a 64 px gutter");
    assert_eq!(def.report.margin_px, 16, "default margin at 1024 must be 16 px (mip-4 safe)");
}

#[test]
fn bk5_default_gutter_changes_gutter_texels_only() {
    // the new default at 1024 vs the old 8 px: every texel inside an island is byte-identical
    let size = 1024u32;
    let def = bake_gutter(size, None);
    let old = bake_gutter(size, Some(8));
    let (w, h, ch, _, a) = decode_png(png_of(&def, "color.png"));
    let (_, _, _, _, b) = decode_png(png_of(&old, "color.png"));
    let (_, _, _, _, inner) = gutter_case(size);
    let mut differ_inside = 0usize;
    let mut differ_total = 0usize;
    for y in 0..h {
        for x in 0..w {
            let same = (0..ch).all(|c| at(&a, w, h, ch, x, y, c) == at(&b, w, h, ch, x, y, c));
            if !same {
                differ_total += 1;
                if x >= inner[0] && x <= inner[2] && y >= inner[1] && y <= inner[3] {
                    differ_inside += 1;
                }
            }
        }
    }
    assert_eq!(differ_inside, 0, "interior texels must not change with the margin");
    assert!(differ_total > 0, "the wider default gutter must change some gutter texels");
    assert_eq!(def.report.maps["color"].hit_texels, old.report.maps["color"].hit_texels);
}

#[test]
fn bk5_default_gutter_below_1024_stays_8() {
    let out = bake_gutter(512, None);
    assert_eq!(out.report.margin_px, 8, "maps below 1024 keep the 8 px gutter");
}

// ---------------------------------------------------------------------------------------------------------------
// 5. decode a high texture only when a requested map samples it

fn solid_png(rgba: [u8; 4]) -> Vec<u8> {
    let px: Vec<u8> = (0..64 * 64).flat_map(|_| rgba).collect();
    encode_rgba_png(64, 64, &px)
}

/// High with four 64 x 64 textures (base colour, metal-rough, normal, emissive), `alpha_mode` on its material.
fn textured_high(alpha_mode: &str) -> (TriMesh, WedgeAttrs) {
    let (p, t) = quad(0.0, 0.0, 0.0, 1.0, 1.0, true);
    let mesh = TriMesh::new(p, t);
    let mut w = WedgeAttrs::default();
    w.uv0 = vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    w.normal = vec![[0.0, 0.0, 1.0]; 6];
    w.material = vec![0, 0];
    w.materials = vec![MatRef { name: Some("m".into()), base_color: None }];
    w.gltf_src = Some(Arc::new(GltfMaterialSource {
        materials: vec![json!({
            "name": "m", "alphaMode": alpha_mode,
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}},
            "normalTexture": {"index": 2}, "emissiveTexture": {"index": 3}, "emissiveFactor": [1.0, 1.0, 1.0]
        })],
        textures: (0..4).map(|i| json!({"source": i})).collect(),
        images: (0..4).map(|_| json!({"mimeType": "image/png"})).collect(),
        image_bytes: vec![
            Some(solid_png([200, 100, 50, 255])),
            Some(solid_png([0, 128, 255, 255])),
            Some(solid_png([150, 128, 240, 255])),
            Some(solid_png([10, 20, 30, 255])),
        ],
        image_files: vec![None; 4],
        src_of: vec![Some(0)],
        ..Default::default()
    }));
    (mesh, w)
}

fn bake_tex(alpha_mode: &str, maps: &[&str]) -> BakeOutput {
    let (high, hw) = textured_high(alpha_mode);
    let (low, lw) = unit_low();
    let params = params_json(json!({
        "maps": maps, "size": 32, "tile_size": 32, "margin_px": 0, "supersample": 1, "cage": 0.01,
        "max_distance": 0.05, "write_glb": false, "backend": "cpu"
    }));
    bake_in_memory(high, Some(hw), false, low, Some(&lw), true, &params).expect("bake textured high")
}

#[test]
fn bk5_only_textures_a_requested_map_samples_are_decoded() {
    let one_tex = 64 * 64 * 4;
    let all = bake_tex("OPAQUE", &["normal", "color", "metalrough", "emission"]);
    let nrm = bake_tex("OPAQUE", &["normal"]);
    assert_eq!(
        all.report.high_heap_bytes - nrm.report.high_heap_bytes,
        3 * one_tex,
        "--maps normal must not decode the base-colour, metal-rough and emissive textures"
    );
    assert_eq!(png_of(&all, "normal.png"), png_of(&nrm, "normal.png"), "normal.png must not change");
    // height samples no texture at all: neither the normal map nor its tangents are needed
    let hgt = bake_tex("OPAQUE", &["height"]);
    assert!(hgt.report.high_heap_bytes + 4 * one_tex <= all.report.high_heap_bytes);
    assert_eq!(png_of(&all, "color.png"), png_of(&bake_tex("OPAQUE", &["color"]), "color.png"));
    // an alpha-MASK material keeps its base-colour texture for every map (it decides what a ray passes through)
    let mask_all = bake_tex("MASK", &["normal", "color", "metalrough", "emission"]);
    let mask_nrm = bake_tex("MASK", &["normal"]);
    assert_eq!(mask_all.report.high_heap_bytes - mask_nrm.report.high_heap_bytes, 2 * one_tex);
}

#[test]
fn bk5_normal_texture_decoded_for_ao_bent_normal_and_curvature_not_thickness() {
    let one_tex = 64 * 64 * 4;
    let all = bake_tex("OPAQUE", &["normal", "color", "metalrough", "emission"]);
    // ao, bent_normal, and curvature sample HighShadingSample::world_normal, so each decodes normalTexture alone
    for map in ["ao", "bent_normal", "curvature"] {
        let single = bake_tex("OPAQUE", &[map]);
        let with_nrm = bake_tex("OPAQUE", &["normal", map]);
        let png_name = format!("{map}.png");
        assert_eq!(
            all.report.high_heap_bytes - single.report.high_heap_bytes,
            3 * one_tex,
            "--maps {map} must decode normalTexture (and skip baseColor, metalRough, emissive)"
        );
        assert_eq!(
            png_of(&single, &png_name),
            png_of(&with_nrm, &png_name),
            "{png_name} baked alone must match --maps normal,{map}"
        );
    }
    // bent_normal on a flat plane with a +X tilted normalTexture ([150, 128, 240]) visibly tilts +X (> 135)
    let bn = bake_tex("OPAQUE", &["bent_normal"]);
    let (bw, bh, bch, _, bimg) = decode_png(png_of(&bn, "bent_normal.png"));
    assert!(at(&bimg, bw, bh, bch, 16, 16, 0) > 135, "bent_normal must reflect tilted high normalTexture");
    // curvature on a spatially varying normalTexture matches --maps normal,curvature
    let (low, lw) = unit_low();
    let c_params = |maps: &[&str]| params_json(json!({
        "maps": maps, "size": 64, "tile_size": 64, "margin_px": 0, "supersample": 1,
        "cage": 0.01, "max_distance": 0.1, "write_glb": false, "backend": "cpu"
    }));
    let c_only = bake_in_memory(
        rotated_uv1_high(true).0, Some(rotated_uv1_high(true).1), false,
        low.clone(), Some(&lw), true, &c_params(&["curvature"]),
    ).unwrap();
    let c_both = bake_in_memory(
        rotated_uv1_high(true).0, Some(rotated_uv1_high(true).1), false,
        low, Some(&lw), true, &c_params(&["normal", "curvature"]),
    ).unwrap();
    assert_eq!(png_of(&c_only, "curvature.png"), png_of(&c_both, "curvature.png"));
    // thickness uses the geometric normal: no texture is decoded
    let thick = bake_tex("OPAQUE", &["thickness"]);
    assert!(
        thick.report.high_heap_bytes + 4 * one_tex <= all.report.high_heap_bytes,
        "--maps thickness uses geometric normal and must decode zero textures"
    );
}

