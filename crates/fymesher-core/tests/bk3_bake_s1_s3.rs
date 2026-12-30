//! FYM-BK3 red-first geometric, shading, S3 hemisphere, 1/4/16-thread byte-determinism, and router recipe tests:
//! 1. Sinusoidal displaced plane with analytical height (`16`-bit PNG + `midlevel`/`scale`) and `+Y` vs `-Y` normal slope
//! 2. Sphere strictly inside a coarse cage + mip-safe gutter dilation (`margin_px > 0` vs `0`)
//! 3. Thin double wall with cutout window (backface rejection prevents opposing inner-wall bleed)
//! 4. Mirrored UV island (`sign = -1` vs `+1` MikkTSpace roundtrip seamless lighting)
//! 5. Hard-edge cube with 24 split vertices & split face normals over a smooth rounded cube (welded surveyed cage)
//! 6. S3 `ao`, `bent_normal`, `thickness`, `curvature` ground-truth checks + byte-identical CPU outputs at 1/4/16 threads
//! 7. Router recipe `pin: "source" -> decimate.qem -> uv.unwrap -> bake.maps (high_ref: "source") -> save bake.dir`

#![allow(clippy::field_reassign_with_default, clippy::needless_range_loop)]

use std::f64::consts::TAU;
use std::path::PathBuf;

use fymesher_core::attrs::{load_gltf_attrs, MatRef, WedgeAttrs};
use fymesher_core::bake::{
    bake_in_memory, BakeBackend, BakeMap, BakeParams, BitDepth, CageMode, NormalY,
};
use fymesher_core::math::*;
use fymesher_core::primitives::icosphere;
use fymesher_core::router::{plan_recipe, run_recipe_on_files, Recipe};
use fymesher_core::{Registry, TriMesh};

#[path = "common/fix359.rs"]
mod fix359;

#[test]
fn fix359_sheet_before_fallback() {
    fix359::direct(BakeBackend::Cpu, false);
}

#[test]
fn fix359_unrestricted_before_fallback() {
    fix359::direct(BakeBackend::Cpu, true);
}

#[test]
fn fix359_translated_sheet() {
    fix359::translated(BakeBackend::Cpu);
}

#[test]
fn fix359_rim_over_opposing_wall() {
    fix359::rim(BakeBackend::Cpu);
}

#[test]
fn fix359_steep_double_rim_must_not_stretch_over_empty_cap() {
    let (low, lw) = flat_unit_quad();
    // Narrow, steep lip over x >= 1/8; no cage ray on the left can hit
    // either face. A lateral transfer would stretch the lip over the cap.
    let mut pos = Vec::new();
    for z in [0.0, -0.005] {
        pos.extend([[0.125, 0., z], [0.25, 0., z + 0.5], [0.25, 1., z + 0.5], [0.125, 1., z]]);
    }
    let high = TriMesh::new(pos, vec![[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]);
    let params = BakeParams {
        backend: BakeBackend::Cpu,
        maps: vec![BakeMap::Normal],
        size: 128, // 16 columns of empty cap: inspect beyond the 8-pixel gutter
        supersample: 1,
        max_distance: Some(0.25),
        write_glb: false,
        ..Default::default()
    };
    let out = bake_in_memory(high, None, true, low, Some(&lw), true, &params).unwrap();
    let (_, _, ch, pixels) = decode_png_u8(&out.png_files[0].1);
    assert!(out.report.unmatched_texels >= 15 * 128);
    assert_eq!(px_u8_vup(&pixels, 128, 128, ch, 1, 64)[2], 255, "cap must stay flat");
}

#[test]
fn fix359_thin_solid_edge() {
    fix359::thin(BakeBackend::Cpu);
}

#[test]
fn fix359_cutout_not_a_wall() {
    fix359::cutout(BakeBackend::Cpu);
}

#[test]
fn fix359_missing_material_defaults_to_two_sided() {
    use fymesher_core::bake::kernels_cpu::{trace_one_correspondence_cpu, CorrespondenceQuery};
    use fymesher_core::bake::material::HighScene;
    let mut high = HighScene::build(flat_unit_quad().0, None, true).unwrap();
    high.face_material = vec![99; 2];
    let q = CorrespondenceQuery {
        p_low: [0.2, 0.3, 0.0],
        v_n: [0., 0., -1.],
        n_shade: [0., 0., -1.],
        v_t: [1., 0., 0.],
        sign: 1.0,
        ray_origin: [0.2, 0.3, -0.05],
        ray_dir: [0., 0., 1.],
        t_max: 0.1,
        part_id: u32::MAX,
    };
    assert!(trace_one_correspondence_cpu(&high, &q, -0.25, false, 0.1).is_some());
}

fn decode_png_u8(bytes: &[u8]) -> (u32, u32, usize, Vec<u8>) {
    let dec = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = dec.read_info().expect("valid PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).expect("valid PNG frame");
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    let ch = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        other => panic!("unexpected color_type {other:?}"),
    };
    buf.truncate(info.buffer_size());
    (info.width, info.height, ch, buf)
}

fn decode_png_u16(bytes: &[u8]) -> (u32, u32, usize, Vec<u16>) {
    let dec = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = dec.read_info().expect("valid PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).expect("valid 16-bit PNG frame");
    assert_eq!(info.bit_depth, png::BitDepth::Sixteen);
    let ch = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        other => panic!("unexpected color_type {other:?}"),
    };
    buf.truncate(info.buffer_size());
    let samples: Vec<u16> = buf.as_chunks::<2>().0.iter().map(|&b| u16::from_be_bytes(b)).collect();
    (info.width, info.height, ch, samples)
}

/// Fetch pixel at `(u, v_up)` (`y_vup = 0` at bottom -> `png_y = H - 1 - y_vup`).
fn px_u8_vup(img: &[u8], w: u32, h: u32, ch: usize, x: u32, y_vup: u32) -> &[u8] {
    let png_y = (h - 1 - y_vup) as usize;
    let idx = (png_y * (w as usize) + (x as usize)) * ch;
    &img[idx..idx + ch]
}

fn px_u16_vup(img: &[u16], w: u32, h: u32, ch: usize, x: u32, y_vup: u32) -> &[u16] {
    let png_y = (h - 1 - y_vup) as usize;
    let idx = (png_y * (w as usize) + (x as usize)) * ch;
    &img[idx..idx + ch]
}

fn build_displaced_plane(n: usize, amp: f64) -> (TriMesh, WedgeAttrs) {
    let mut pos = Vec::with_capacity((n + 1) * (n + 1));
    let mut nrm_v = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        let y = (j as f64) / (n as f64);
        for i in 0..=n {
            let x = (i as f64) / (n as f64);
            let z = amp * (TAU * x).sin() * (TAU * y).sin();
            let dz_dx = amp * TAU * (TAU * x).cos() * (TAU * y).sin();
            let dz_dy = amp * TAU * (TAU * x).sin() * (TAU * y).cos();
            let an = normalize([-dz_dx, -dz_dy, 1.0]);
            pos.push([x, y, z]);
            nrm_v.push([an[0] as f32, an[1] as f32, an[2] as f32]);
        }
    }
    let vid = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let mut tris = Vec::with_capacity(2 * n * n);
    let mut corner_nrm = Vec::with_capacity(6 * n * n);
    for j in 0..n {
        for i in 0..n {
            let (a, b, c, d) = (vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1));
            tris.push([a, b, c]);
            corner_nrm.extend_from_slice(&[nrm_v[a as usize], nrm_v[b as usize], nrm_v[c as usize]]);
            tris.push([a, c, d]);
            corner_nrm.extend_from_slice(&[nrm_v[a as usize], nrm_v[c as usize], nrm_v[d as usize]]);
        }
    }
    let mut w = WedgeAttrs::default();
    w.normal = corner_nrm;
    (TriMesh::new(pos, tris), w)
}

fn flat_unit_quad() -> (TriMesh, WedgeAttrs) {
    let pos = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let tris = vec![[0, 1, 2], [0, 2, 3]];
    let mut w = WedgeAttrs::default();
    w.uv0 = vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ];
    w.normal = vec![[0.0, 0.0, 1.0]; 6];
    (TriMesh::new(pos, tris), w)
}

#[test]
fn fixture_displaced_plane_known_height_and_normal_y_convention() {
    let amp = 0.08;
    let (high, high_w) = build_displaced_plane(80, amp);
    let (low, low_w) = flat_unit_quad();
    let size = 128u32;

    let mut p_ogl = BakeParams {
        maps: vec![BakeMap::Normal, BakeMap::Height, BakeMap::Position],
        size,
        tile_size: 64,
        margin_px: Some(4),
        supersample: 1,
        normal_y: NormalY::OpenGl,
        bit_depth: BitDepth::Auto,
        cage: CageMode::Survey,
        write_glb: false,
        ..BakeParams::default()
    };
    let out_ogl = bake_in_memory(
        high.clone(),
        Some(high_w.clone()),
        true,
        low.clone(),
        Some(&low_w),
        true,
        &p_ogl,
    )
    .expect("bake OpenGL displaced plane");

    p_ogl.normal_y = NormalY::DirectX;
    let out_dx = bake_in_memory(high, Some(high_w), true, low, Some(&low_w), true, &p_ogl)
        .expect("bake DirectX displaced plane");

    // 1. Check 16-bit scalar height accuracy + report metadata (`midlevel = 0.5`, `scale`)
    let h_rep = &out_ogl.report.maps["height"];
    assert_eq!(h_rep.bit_depth, 16);
    assert_eq!(h_rep.midlevel, Some(0.5));
    let scale = h_rep.scale.expect("height scale present");
    assert!((scale - 2.0 * amp).abs() < 4e-3, "expected scale ~ {}, got {scale}", 2.0 * amp);

    let h_png = &out_ogl.png_files.iter().find(|(n, _)| n == "height.png").unwrap().1;
    let (w, h, ch, h16) = decode_png_u16(h_png);
    assert_eq!((w, h, ch), (size, size, 1));
    let mut max_err = 0.0f64;
    for y in 4..(size - 4) {
        let v = (y as f64 + 0.5) / (size as f64);
        for x in 4..(size - 4) {
            let u = (x as f64 + 0.5) / (size as f64);
            let q = px_u16_vup(&h16, w, h, 1, x, y)[0] as f64 / 65535.0;
            let decoded_z = (q - 0.5) * scale;
            let exact_z = amp * (TAU * u).sin() * (TAU * v).sin();
            max_err = max_err.max((decoded_z - exact_z).abs());
        }
    }
    assert!(max_err < 1.5e-3, "analytical height max error {max_err} exceeded 1.5e-3");

    // 2. Check OpenGL +Y vs DirectX -Y green channel on known positive/negative Y slopes
    let n_ogl_bytes = &out_ogl.png_files.iter().find(|(n, _)| n == "normal.png").unwrap().1;
    let n_dx_bytes = &out_dx.png_files.iter().find(|(n, _)| n == "normal.png").unwrap().1;
    let (_, _, _, n_ogl) = decode_png_u8(n_ogl_bytes);
    let (_, _, _, n_dx) = decode_png_u8(n_dx_bytes);

    // At x = 0.25 (`sin(2*pi*x) = +1`), y = 0.45 (`cos(2*pi*y) = -0.951 < 0`):
    // `dz/dy < 0` => surface tilts toward `+Y` (`n_y > 0`) => OpenGL `G > 145`, DirectX `G < 110`!
    let (tx, ty) = ((0.25 * size as f64) as u32, (0.45 * size as f64) as u32);
    let p_ogl_px = px_u8_vup(&n_ogl, size, size, 3, tx, ty);
    let p_dx_px = px_u8_vup(&n_dx, size, size, 3, tx, ty);
    assert!(
        p_ogl_px[1] > 145,
        "OpenGL +Y normal map must have G > 145 on +Y-facing slope, got {:?}",
        p_ogl_px
    );
    assert!(
        p_dx_px[1] < 110,
        "DirectX -Y normal map must invert green channel (G < 110), got {:?}",
        p_dx_px
    );
    assert_eq!(p_ogl_px[0], p_dx_px[0], "R channel must match between OpenGL and DirectX");
    assert_eq!(p_ogl_px[2], p_dx_px[2], "B channel must match between OpenGL and DirectX");
    assert!(
        (p_ogl_px[1] as i32 + p_dx_px[1] as i32 - 255).abs() <= 1,
        "OpenGL G + DirectX G must sum to 255 +/- 1: {} + {}",
        p_ogl_px[1],
        p_dx_px[1]
    );
}

#[test]
fn fixture_sphere_inside_cage_and_gutter_dilation() {
    // High sphere (radius 0.88) sits strictly INSIDE low sphere (radius 1.00, subdiv-1 inradius ~ 0.934)
    let high = icosphere(0.88, 3);
    let mut high_w = WedgeAttrs::default();
    high_w.color0 = Vec::with_capacity(3 * high.n_faces());
    for f in 0..high.n_faces() {
        let t = high.triangles[f];
        for k in 0..3 {
            let p = normalize(high.positions[t[k] as usize]);
            high_w.color0.push([
                (0.5 * p[0] + 0.5) as f32,
                (0.5 * p[1] + 0.5) as f32,
                0.85,
                1.0,
            ]);
        }
    }

    let low = icosphere(1.00, 1);
    let uv_out = fymesher_core::uv::unwrap(
        &low,
        &fymesher_core::uv::UvParams {
            texture_size: 128,
            margin_px: 6,
            ..Default::default()
        },
    )
    .expect("unwrap low sphere once for dilated vs undilated comparison");
    let low_w = WedgeAttrs {
        uv0: uv_out.uv,
        ..Default::default()
    };
    let p_dilated = BakeParams {
        maps: vec![BakeMap::Normal, BakeMap::Height, BakeMap::Color, BakeMap::Id],
        size: 128,
        tile_size: 64,
        margin_px: Some(6),
        auto_unwrap: false,
        cage: CageMode::Survey,
        ..BakeParams::default()
    };
    let out_dil = bake_in_memory(
        high.clone(),
        Some(high_w.clone()),
        true,
        low.clone(),
        Some(&low_w),
        true,
        &p_dilated,
    )
    .expect("bake sphere inside cage with dilation");

    let mut p_nodil = p_dilated.clone();
    p_nodil.margin_px = Some(0);
    let out_nodil = bake_in_memory(high, Some(high_w), true, low, Some(&low_w), true, &p_nodil)
        .expect("bake sphere inside cage without dilation");

    let n_rep = &out_dil.report.maps["normal"];
    assert!(n_rep.hit_share > 0.99, "expected >99% hit share on sphere inside cage, got {}", n_rep.hit_share);
    assert!(n_rep.gutter_texels_added > 100, "expected >100 dilated gutter texels, got {}", n_rep.gutter_texels_added);
    assert_eq!(out_nodil.report.maps["normal"].gutter_texels_added, 0);

    // Observed height displacement must be strictly negative (~ [-0.12, -0.05]) because high sphere (r=0.88) is inside low sphere (inradius ~ 0.934)
    let obs = out_dil.report.maps["height"].observed_range.unwrap();
    assert!(obs[1] < -0.04 && obs[0] > -0.15, "expected negative inward displacement ~ [-0.12, -0.05], got {obs:?}");

    // Compare actual color.png bytes: dilated map must differ on gutter ring texels from undilated mean-fill background
    let (_, _, _, col_dil) = decode_png_u8(&out_dil.png_files[2].1);
    let (_, _, _, col_nodil) = decode_png_u8(&out_nodil.png_files[2].1);
    let changed_texels = col_dil
        .as_chunks::<3>()
        .0
        .iter()
        .zip(col_nodil.as_chunks::<3>().0)
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed_texels >= 50 && changed_texels <= n_rep.gutter_texels_added,
        "expected >= 50 gutter texels to change pixel values (added={}), got {changed_texels}",
        n_rep.gutter_texels_added
    );
}

#[test]
fn fix359_open_double_shell_over_solid_cube() {
    let low = fymesher_core::primitives::cube();
    let mut lw = WedgeAttrs::default();
    for (f, tri) in low.triangles.iter().enumerate() {
        let (a, b, c) = low.tri(f);
        let n = normalize(tri_normal_raw(a, b, c));
        let u = (0..3).find(|&i| n[i] == 0.0).unwrap();
        let v = (0..3).rfind(|&i| n[i] == 0.0).unwrap();
        for &idx in tri {
            let p = low.positions[idx as usize];
            let x = (f / 2 % 3) as f64 + 0.5 + 0.8 * p[u];
            let y = (f / 6) as f64 + 0.5 + 0.8 * p[v];
            lw.uv0.push([(x / 3.0) as f32, (y / 2.0) as f32]);
            lw.normal.push(n.map(|x| x as f32));
        }
    }
    // Both shells open at -Z. The flared inner lip is just inside the old -0.25
    // tolerance on the filled bottom; both rays and closest points can sample it.
    let mut high = low.clone();
    high.triangles.drain(..2);
    high.positions.extend(low.positions.iter().map(|&[x, y, z]| {
        let s = 0.84 + 0.2 * z;
        [s * x, s * y, 0.98 * z - 0.01]
    }));
    high.triangles.extend(low.triangles[2..].iter().map(|&[a, b, c]| [a + 8, c + 8, b + 8]));
    let mut hw = WedgeAttrs::default();
    hw.color0 = vec![[0.0, 1.0, 0.0, 1.0]; 30];
    hw.color0.extend([[1.0, 0.0, 0.0, 1.0]; 30]);
    let p = BakeParams {
        maps: vec![BakeMap::Color, BakeMap::Normal],
        size: 96,
        supersample: 1,
        max_distance: Some(0.15),
        write_glb: false,
        ..BakeParams::default()
    };
    let out = bake_in_memory(high, Some(hw), true, low, Some(&lw), true, &p).unwrap();
    let (_, _, ch, pixels) = decode_png_u8(&out.png_files[0].1);
    assert!(pixels.chunks_exact(ch).all(|p| p[0] == 0 && p[1] == 255), "inner red leaked");
    let (_, _, ch, pixels) = decode_png_u8(&out.png_files[1].1);
    assert!(pixels.chunks_exact(ch).all(|p| p[2] == 255), "bottom must stay flat");
    let m = &out.report.maps["color"];
    assert_eq!(out.report.unmatched_texels, m.uv_texels / 6);
    assert_eq!(m.missed_texels, out.report.unmatched_texels);
}

#[test]
fn fix359_two_sided_sheet_retains_back_face() {
    let (low, lw) = flat_unit_quad();
    let mut high = low.clone();
    for t in &mut high.triangles {
        t.swap(1, 2);
    }
    let p = BakeParams {
        maps: vec![BakeMap::Color],
        size: 32,
        double_sided: fymesher_core::bake::DoubleSided::On,
        backface_cos: -1.0,
        write_glb: false,
        ..BakeParams::default()
    };
    for backface_cos in [p.backface_cos, BakeParams::default().backface_cos] {
        let params = BakeParams { backface_cos, ..p.clone() };
        let out = bake_in_memory(high.clone(), None, true, low.clone(), Some(&lw), true, &params).unwrap();
        assert_eq!(out.report.maps["color"].missed_texels, 0);
    }
}

#[test]
fn fixture_thin_double_wall_backface_rejection() {
    // Front wall at z = +0.002 facing +Z (GREEN) with a central window [0.3, 0.7]^2 cut out.
    // Opposing inner back-wall at z = -0.003 facing -Z (BRIGHT RED) spanning the whole [0, 1]^2!
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut col = Vec::new();

    // Add 4 green border strips around the [0.3, 0.7]^2 window at z = +0.002 (+Z winding)
    let strips = [
        ([0.0, 0.0], [1.0, 0.3]),
        ([0.0, 0.7], [1.0, 1.0]),
        ([0.0, 0.3], [0.3, 0.7]),
        ([0.7, 0.3], [1.0, 0.7]),
    ];
    for (lo, hi) in strips {
        let base = pos.len() as u32;
        pos.extend_from_slice(&[
            [lo[0], lo[1], 0.002],
            [hi[0], lo[1], 0.002],
            [hi[0], hi[1], 0.002],
            [lo[0], hi[1], 0.002],
        ]);
        tris.push([base, base + 1, base + 2]);
        tris.push([base, base + 2, base + 3]);
        col.extend_from_slice(&[[0.0, 1.0, 0.0, 1.0]; 6]);
    }
    // Opposing inner back-wall at z = -0.003 with -Z normal (reversed winding!) painted BRIGHT RED
    let base_back = pos.len() as u32;
    pos.extend_from_slice(&[
        [0.0, 0.0, -0.003],
        [1.0, 0.0, -0.003],
        [1.0, 1.0, -0.003],
        [0.0, 1.0, -0.003],
    ]);
    tris.push([base_back, base_back + 2, base_back + 1]); // -Z normal!
    tris.push([base_back, base_back + 3, base_back + 2]); // -Z normal!
    col.extend_from_slice(&[[1.0, 0.0, 0.0, 1.0]; 6]);

    let high = TriMesh::new(pos, tris);
    let mut high_w = WedgeAttrs::default();
    high_w.color0 = col;

    let (low, low_w) = flat_unit_quad();
    let params = BakeParams {
        maps: vec![BakeMap::Color, BakeMap::Normal],
        size: 64,
        tile_size: 64,
        margin_px: Some(0), // no dilation into the central cutout so we inspect raw hit/miss inside the window!
        supersample: 1,
        backface_cos: -0.25,
        write_glb: false,
        ..BakeParams::default()
    };
    let out = bake_in_memory(high, Some(high_w), true, low, Some(&low_w), true, &params)
        .expect("bake thin double wall");

    let (_, _, _, c_img) = decode_png_u8(&out.png_files[0].1);
    // Border texel (10, 10) hits the +Z green front wall: high G, zero R
    let border_px = px_u8_vup(&c_img, 64, 64, 3, 10, 10);
    assert!(border_px[1] > 240 && border_px[0] < 10, "border must hit green front wall, got {border_px:?}");

    // Central window texel (32, 32) looks straight at the -Z red back-wall 0.003 units behind:
    // MUST reject the back-wall (miss -> filled with mean of green hits, so R == 0, NEVER red!)
    let center_px = px_u8_vup(&c_img, 64, 64, 3, 32, 32);
    assert!(
        center_px[0] < 10,
        "thin-wall backface rejection failed: opposing red inner wall bled into front map ({center_px:?})"
    );
    assert!(
        out.report.maps["color"].missed_texels >= 100,
        "central cutout window over opposing back-wall must register as missed texels, got {}",
        out.report.maps["color"].missed_texels
    );
}

#[test]
fn fixture_mirrored_uv_island_seamless_mikktspace_lighting() {
    // High mesh: smooth dome with non-zero Y gradient `z(x, y) = 0.06 * cos(pi * x) + 0.08 * y` over `x in [-0.5, 0.5], y in [0, 1]`
    let nx = 48usize;
    let ny = 48usize;
    let mut h_pos = Vec::new();
    let mut h_nrm_v = Vec::new();
    for j in 0..=ny {
        let y = (j as f64) / (ny as f64);
        for i in 0..=nx {
            let x = -0.5 + (i as f64) / (nx as f64);
            let z = 0.06 * (std::f64::consts::PI * x).cos() + 0.08 * y;
            let dz_dx = -0.06 * std::f64::consts::PI * (std::f64::consts::PI * x).sin();
            let dz_dy = 0.08;
            let n = normalize([-dz_dx, -dz_dy, 1.0]);
            h_pos.push([x, y, z]);
            h_nrm_v.push([n[0] as f32, n[1] as f32, n[2] as f32]);
        }
    }
    let vid = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut h_tris = Vec::new();
    let mut h_cn = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            let (a, b, c, d) = (vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1));
            h_tris.push([a, b, c]);
            h_cn.extend_from_slice(&[h_nrm_v[a as usize], h_nrm_v[b as usize], h_nrm_v[c as usize]]);
            h_tris.push([a, c, d]);
            h_cn.extend_from_slice(&[h_nrm_v[a as usize], h_nrm_v[c as usize], h_nrm_v[d as usize]]);
        }
    }
    let high = TriMesh::new(h_pos, h_tris);
    let mut high_w = WedgeAttrs::default();
    high_w.normal = h_cn;

    // Low mesh: left quad `[-0.5, 0] x [0, 1]` mapped right-handed to `u in [0.05, 0.45]`,
    // right quad `[0, +0.5] x [0, 1]` mapped MIRRORED (left-handed: `u` runs `0.95 -> 0.55` as `x` runs `0 -> +0.5`!)
    let l_pos = vec![
        [-0.5, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-0.5, 1.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.5, 1.0, 0.0],
    ];
    let l_tris = vec![
        [0, 1, 2],
        [0, 2, 3], // left: right-handed UVs (`sign = +1`)
        [1, 4, 5],
        [1, 5, 2], // right: mirrored UVs (`sign = -1`)
    ];
    let mut low_w = WedgeAttrs::default();
    low_w.normal = vec![[0.0, 0.0, 1.0]; 12];
    low_w.uv0 = vec![
        [0.05, 0.05], [0.45, 0.05], [0.45, 0.95],
        [0.05, 0.05], [0.45, 0.95], [0.05, 0.95],
        // Mirrored right island: x=0 -> u=0.95, x=0.5 -> u=0.55!
        [0.95, 0.05], [0.55, 0.05], [0.55, 0.95],
        [0.95, 0.05], [0.55, 0.95], [0.95, 0.95],
    ];
    let low = TriMesh::new(l_pos.clone(), l_tris.clone());
    let pos32: Vec<[f32; 3]> = l_pos.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
    let tangs = fymesher_mikk::compute_tri_tangents(&pos32, &l_tris, &low_w.normal, &low_w.uv0);
    assert_eq!(tangs[0][3], 1.0, "left island must have MikkTSpace sign +1");
    assert_eq!(tangs[6][3], -1.0, "mirrored right island must have MikkTSpace sign -1");

    let params = BakeParams {
        maps: vec![BakeMap::Normal],
        size: 128,
        tile_size: 128,
        margin_px: Some(2),
        supersample: 2,
        max_distance: Some(0.30),
        write_glb: false,
        ..BakeParams::default()
    };
    let out = bake_in_memory(high, Some(high_w), true, low, Some(&low_w), true, &params)
        .expect("bake mirrored UV island");
    let (_, _, _, n_img) = decode_png_u8(&out.png_files[0].1);

    // Sample symmetric world pair `x = -0.25, y = 0.5` (`u = 0.25, v = 0.5`) and `x = +0.25, y = 0.5` (`u = 0.75, v = 0.5`)
    let decode_nt = |u: f64, v: f64| -> [f64; 3] {
        let px = px_u8_vup(&n_img, 128, 128, 3, (u * 128.0) as u32, (v * 128.0) as u32);
        normalize([
            2.0 * (px[0] as f64 / 255.0) - 1.0,
            2.0 * (px[1] as f64 / 255.0) - 1.0,
            2.0 * (px[2] as f64 / 255.0) - 1.0,
        ])
    };
    let nt_left = decode_nt(0.25, 0.5);
    let nt_right = decode_nt(0.75, 0.5);
    let t_left = [tangs[0][0] as f64, tangs[0][1] as f64, tangs[0][2] as f64];
    let t_right = [tangs[6][0] as f64, tangs[6][1] as f64, tangs[6][2] as f64];
    let nw_left = fymesher_mikk::tangent_to_world_exact(nt_left, [0.0, 0.0, 1.0], t_left, 1.0);
    let nw_right = fymesher_mikk::tangent_to_world_exact(nt_right, [0.0, 0.0, 1.0], t_right, -1.0);

    // True analytical world normals at `x = -0.25` and `x = +0.25`: identical `y` & `z`, opposite `x`!
    let dz_dx_pos = -0.06 * std::f64::consts::PI * (std::f64::consts::PI * 0.25).sin();
    let exact_left = normalize([dz_dx_pos, -0.08, 1.0]);
    let exact_right = normalize([-dz_dx_pos, -0.08, 1.0]);
    let deg_l = dot(nw_left, exact_left).clamp(-1.0, 1.0).acos().to_degrees();
    let deg_r = dot(nw_right, exact_right).clamp(-1.0, 1.0).acos().to_degrees();
    assert!(deg_l < 2.0, "left RH island world normal error {deg_l:.2} deg > 2 deg");
    assert!(deg_r < 2.0, "right mirrored LH island world normal error {deg_r:.2} deg > 2 deg (bitangent sign bug!)");
}

#[test]
fn fixture_hard_edge_cube_with_split_normals() {
    // High mesh: smooth L^8 rounded cube `(|x|^8 + |y|^8 + |z|^8)^(1/8) = 0.5`
    let mut high = icosphere(1.0, 4);
    let mut h_nrm = Vec::with_capacity(3 * high.n_faces());
    let mut v_nrm = Vec::with_capacity(high.positions.len());
    for p in &mut high.positions {
        let r8 = (p[0].powi(8) + p[1].powi(8) + p[2].powi(8)).powf(0.125);
        *p = [0.5 * p[0] / r8, 0.5 * p[1] / r8, 0.5 * p[2] / r8];
        // Gradient of `x^8 + y^8 + z^8` is proportional to `(x^7, y^7, z^7)`
        let g = normalize([p[0].powi(7), p[1].powi(7), p[2].powi(7)]);
        v_nrm.push([g[0] as f32, g[1] as f32, g[2] as f32]);
    }
    for f in 0..high.n_faces() {
        let t = high.triangles[f];
        h_nrm.extend_from_slice(&[v_nrm[t[0] as usize], v_nrm[t[1] as usize], v_nrm[t[2] as usize]]);
    }
    let mut high_w = WedgeAttrs::default();
    high_w.normal = h_nrm;

    // Low mesh: sharp cube `[-0.5, 0.5]^3` with 24 SPLIT vertices (4 per face), exact split face normals, and 6 UV islands!
    let faces_spec: [([f64; 3], [f64; 3], [f64; 3]); 6] = [
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),   // +Z
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), // -Z
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),   // +X
        ([-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]), // -X
        ([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),  // +Y
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),  // -Y
    ];
    let mut l_pos = Vec::with_capacity(24);
    let mut l_tris = Vec::with_capacity(12);
    let mut l_nrm = Vec::with_capacity(36);
    let mut l_uv = Vec::with_capacity(36);
    for (fi, &(n, u_ax, v_ax)) in faces_spec.iter().enumerate() {
        let base = l_pos.len() as u32;
        for &(su, sv) in &[(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            l_pos.push(add(scale(n, 0.5), add(scale(u_ax, su), scale(v_ax, sv))));
        }
        l_tris.push([base, base + 1, base + 2]);
        l_tris.push([base, base + 2, base + 3]);
        let nf = [n[0] as f32, n[1] as f32, n[2] as f32];
        l_nrm.extend_from_slice(&[nf; 6]);
        // Pack 6 islands into a 3x2 grid with generous gutter
        let col_i = (fi % 3) as f32;
        let row_i = (fi / 3) as f32;
        let u0 = col_i * 0.32 + 0.04;
        let u1 = u0 + 0.24;
        let v0 = row_i * 0.48 + 0.04;
        let v1 = v0 + 0.40;
        l_uv.extend_from_slice(&[
            [u0, v0], [u1, v0], [u1, v1],
            [u0, v0], [u1, v1], [u0, v1],
        ]);
    }
    let low = TriMesh::new(l_pos, l_tris);
    assert_eq!(low.n_verts(), 24, "low cube must keep 24 unmerged split vertices");
    let mut low_w = WedgeAttrs::default();
    low_w.normal = l_nrm;
    low_w.uv0 = l_uv;

    let params = BakeParams {
        maps: vec![BakeMap::Normal, BakeMap::Curvature],
        size: 128,
        tile_size: 64,
        margin_px: Some(4),
        supersample: 2,
        cage: CageMode::Survey,
        write_glb: true,
        ..BakeParams::default()
    };
    let out = bake_in_memory(high, Some(high_w), true, low, Some(&low_w), true, &params)
        .expect("bake hard-edge cube with split normals");

    let n_rep = &out.report.maps["normal"];
    assert_eq!(n_rep.missed_texels, 0, "welded surveyed cage must hit 100% of split-normal cube texels");

    // On island 0 (+Z face: u in [0.04, 0.28], v in [0.04, 0.44]):
    // Center `(u=0.16, v=0.24)` must be flat `(128, 128, 255)`, while right edge `(u=0.27, v=0.24)` tilts toward `+X` (`R > 155`)!
    let (_, _, _, n_img) = decode_png_u8(&out.png_files[0].1);
    let c_px = px_u8_vup(&n_img, 128, 128, 3, (0.16 * 128.0) as u32, (0.24 * 128.0) as u32);
    let e_px = px_u8_vup(&n_img, 128, 128, 3, (0.275 * 128.0) as u32, (0.24 * 128.0) as u32);
    assert!((c_px[0] as i32 - 128).abs() <= 4 && (c_px[1] as i32 - 128).abs() <= 4 && c_px[2] >= 250, "center {c_px:?}");
    assert!(e_px[0] > 155, "chamfered cube edge must bake smooth bevel tilt on split-normal face, got {e_px:?}");
}

#[test]
fn s3_hemisphere_maps_and_1_4_16_thread_byte_determinism() {
    // High mesh: closed box slab `[-0.5, 0.5] x [-0.5, 0.5] x [-0.25, 0.0]` whose top surface `z(x, y)` has a deep
    // central concave pit at `(0, 0)` and a raised convex ridge ring at `r = 0.28`!
    // Let's deform an icosphere into a thick sculpted medallion with a deep central dimple (`r < 0.25`) so it is 100%
    // closed (meaningful thickness AND strong AO cavity occlusion AND convex/concave curvature)!
    let mut high = icosphere(0.5, 4);
    for p in &mut high.positions {
        // Flatten Z to thickness ~0.24, indent top center (`z > 0`) into a deep cavity!
        let r_xy = (p[0] * p[0] + p[1] * p[1]).sqrt();
        p[2] *= 0.45;
        if p[2] > 0.0 {
            let cavity = -0.18 * (-32.0 * r_xy * r_xy).exp();
            let ridge = 0.08 * (-40.0 * (r_xy - 0.26).powi(2)).exp();
            p[2] += cavity + ridge;
        }
    }
    let mut high_w = WedgeAttrs::default();
    high_w.material = vec![0; high.n_faces()];
    high_w.materials = vec![MatRef {
        name: Some("clay".into()),
        base_color: Some([0.75, 0.62, 0.48, 1.0]),
    }];

    // Low mesh: coarser decimated/smoothed medallion unwrapped cleanly
    let mut low = icosphere(0.5, 2);
    for p in &mut low.positions {
        p[2] *= 0.45;
    }
    let uv_out = fymesher_core::uv::unwrap(
        &low,
        &fymesher_core::uv::UvParams {
            texture_size: 64,
            margin_px: 2,
            ..Default::default()
        },
    )
    .expect("unwrap low medallion");
    let mut low_w = WedgeAttrs::default();
    low_w.uv0 = uv_out.uv;

    let params = BakeParams {
        maps: vec![
            BakeMap::Normal,
            BakeMap::Height,
            BakeMap::Color,
            BakeMap::Position,
            BakeMap::Id,
            BakeMap::Ao,
            BakeMap::BentNormal,
            BakeMap::Thickness,
            BakeMap::Curvature,
        ],
        size: 64,
        tile_size: 32,
        margin_px: Some(3),
        supersample: 2,
        rays: 32,
        seed: 20261215,
        ao_distance: Some(0.35),
        thickness_distance: Some(0.55),
        backend: BakeBackend::Cpu,
        ..BakeParams::default()
    };

    let run_with_threads = |n_threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .unwrap();
        pool.install(|| {
            bake_in_memory(
                high.clone(),
                Some(high_w.clone()),
                true,
                low.clone(),
                Some(&low_w),
                true,
                &params,
            )
            .expect("deterministic CPU bake")
        })
    };

    let out_1 = run_with_threads(1);
    let out_4 = run_with_threads(4);
    let out_16 = run_with_threads(16);

    assert_eq!(out_1.png_files.len(), 9);
    for ((n1, b1), ((n4, b4), (n16, b16))) in out_1
        .png_files
        .iter()
        .zip(out_4.png_files.iter().zip(out_16.png_files.iter()))
    {
        assert_eq!(n1, n4);
        assert_eq!(n1, n16);
        assert_eq!(b1, b4, "map {n1} PNG bytes differ between 1 thread and 4 threads!");
        assert_eq!(b1, b16, "map {n1} PNG bytes differ between 1 thread and 16 threads!");
    }
    assert_eq!(
        out_1.low_baked_glb, out_4.low_baked_glb,
        "low_baked.glb bytes differ between 1 and 4 threads!"
    );
    assert_eq!(
        out_1.low_baked_glb, out_16.low_baked_glb,
        "low_baked.glb bytes differ between 1 and 16 threads!"
    );

    // Ground-truth S3 value checks:
    // 1. AO must have both occluded cavity texels (< 185) and exposed exterior texels (> 240),
    //    bright overall mean (> 200), and convex ridge texels brighter than concave pit texels!
    let ao_bytes = &out_1.png_files.iter().find(|(n, _)| n == "ao.png").unwrap().1;
    let (w_ao, h_ao, ao_ch, ao_u8) = decode_png_u8(ao_bytes);
    let ao_min = ao_u8.iter().copied().min().unwrap();
    let ao_max = ao_u8.iter().copied().max().unwrap();
    let ao_mean: f64 = ao_u8.iter().map(|&v| v as f64).sum::<f64>() / (ao_u8.len() as f64);
    assert!(ao_min < 185, "concave cavity must produce dark AO (< 185), got min {ao_min}");
    assert!(ao_max > 240, "exposed exterior must produce bright AO (> 240), got max {ao_max}");
    assert!(ao_mean > 200.0, "mostly convex medallion must have bright mean AO (> 200), got {ao_mean:.2}");

    // 2. Curvature must distinguish concave pit (< 115) from convex ridge (> 140), and concave pit texels must have
    //    strictly lower AO than convex crest texels (index by pixel `px * ch`: `ao.png` is RGB=3, `curvature.png` is Gray=1)!
    let curv_bytes = &out_1.png_files.iter().find(|(n, _)| n == "curvature.png").unwrap().1;
    let (w_c, h_c, curv_ch, curv_u8) = decode_png_u8(curv_bytes);
    assert_eq!((w_ao, h_ao), (w_c, h_c));
    let c_min = curv_u8.iter().copied().min().unwrap();
    let c_max = curv_u8.iter().copied().max().unwrap();
    assert!(c_min < 115 && c_max > 140, "curvature must span concave..convex, got [{c_min}, {c_max}]");
    let n_px = (w_ao * h_ao) as usize;
    let (mut pit_sum, mut pit_n) = (0.0f64, 0usize);
    let (mut crest_sum, mut crest_n) = (0.0f64, 0usize);
    for px in 0..n_px {
        let a = ao_u8[px * ao_ch] as f64;
        let c = curv_u8[px * curv_ch];
        if c < 115 {
            pit_sum += a;
            pit_n += 1;
        } else if c > 140 {
            crest_sum += a;
            crest_n += 1;
        }
    }
    assert!(pit_n > 0 && crest_n > 0, "expected non-empty pit ({pit_n}) and crest ({crest_n}) sets");
    let pit_ao = pit_sum / (pit_n as f64);
    let crest_ao = crest_sum / (crest_n as f64);
    assert!(
        crest_ao > pit_ao + 15.0,
        "convex crest AO ({crest_ao:.1}) must exceed concave pit AO ({pit_ao:.1}) by > 15 LSB"
    );

    // 3. Thickness must show thin dimmed center vs thicker rim
    let thick_bytes = &out_1.png_files.iter().find(|(n, _)| n == "thickness.png").unwrap().1;
    let (_, _, _, thick_u8) = decode_png_u8(thick_bytes);
    let non_zero_min = thick_u8.iter().copied().filter(|&v| v > 5).min().unwrap_or(255);
    let t_max = thick_u8.iter().copied().max().unwrap();
    assert!(non_zero_min < 150 && t_max > non_zero_min + 30, "thickness range [{non_zero_min}, {t_max}]");
}

#[test]
fn bake_maps_router_recipe_end_to_end() {
    let base_tmp = std::env::var_os("TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let tmp = base_tmp.join(format!("bk3_recipe_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let high_path = tmp.join("high_source.glb");
    let high = icosphere(1.0, 3);
    fymesher_core::io::save_glb(&high_path, &high).unwrap();

    let recipe_json = r#"{
        "recipe": 1,
        "id": "decimate_uv_bake",
        "doc": "Decimate, unwrap, and bake maps from pinned source onto low UVs",
        "steps": [
            {"do": "run", "id": "dec", "module": "decimate.qem", "params": {"target_faces": 120}},
            {"do": "run", "id": "uv", "module": "uv.unwrap", "params": {"set": 0, "uv": {"texture_size": 128, "margin_px": 4}}},
            {"do": "run", "id": "bk", "module": "bake.maps", "params": {
                "high_ref": "source",
                "bake": {"maps": ["normal", "height", "color", "ao"], "size": 128, "tile_size": 64, "margin_px": 4, "rays": 16}
            }},
            {"do": "save", "id": "out_mesh", "path": "low.glb"},
            {"do": "save", "id": "out_maps", "path": "maps", "what": "artefact:bake_dir", "writer": "bake.dir"}
        ]
    }"#;
    let rec: Recipe = serde_json::from_str(recipe_json).unwrap();
    let reg = Registry::builtin();
    let _plan = plan_recipe(&rec, &reg).expect("plan bake.maps recipe");
    let out_dir = tmp.join("run_out");
    let _res = run_recipe_on_files(&rec, &high_path, None, &out_dir, &reg, false)
        .expect("execute bake.maps recipe");

    for fname in ["normal.png", "height.png", "color.png", "ao.png", "low_baked.glb", "bake_report.json"] {
        assert!(out_dir.join("maps").join(fname).is_file(), "missing {fname} in bake.dir output");
    }
    let (reloaded_m, reloaded_w) = load_gltf_attrs(&out_dir.join("maps").join("low_baked.glb"))
        .expect("reload low_baked.glb");
    assert_eq!(reloaded_m.n_faces(), 120);
    assert_eq!(reloaded_w.uv0.len(), 360);
    assert_eq!(reloaded_w.normal.len(), 360);

    let _ = std::fs::remove_dir_all(&tmp);
}

/// FYM-STR3 B4: a glTF-style low mesh (`low_uv_v_up = false`, `v = 0` at the image TOP) must be flipped to the baker's V-up
/// frame. The position map of a flat quad encodes world y, so world y = 1 (the quad's top edge, `v_gltf = 0`) must land on the
/// TOP PNG rows. (Every earlier bake passed `low_uv_v_up = true` or baked a vertically symmetric sphere.)
#[test]
fn str3_gltf_v_down_low_uvs_put_world_top_on_the_top_png_rows() {
    let (high, high_w) = flat_unit_quad();
    let (low, mut low_w) = flat_unit_quad();
    // wedge order of flat_unit_quad: verts [0,1,2] then [0,2,3] at (0,0) (1,0) (1,1) (0,1); v_gltf = 1 - y
    low_w.uv0 = vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let size = 128u32;
    let p = BakeParams {
        maps: vec![BakeMap::Position],
        size,
        tile_size: 64,
        margin_px: Some(4),
        supersample: 1,
        cage: CageMode::Survey,
        write_glb: false,
        ..BakeParams::default()
    };
    let out = bake_in_memory(high, Some(high_w), true, low, Some(&low_w), false, &p).expect("bake V-down low quad");
    let bytes = &out.png_files.iter().find(|(n, _)| n == "position.png").unwrap().1;
    let (w, h, ch, img) = decode_png_u16(bytes);
    assert_eq!((w, h, ch), (size, size, 3));
    let g_at = |png_y: u32| img[((png_y * w + w / 2) * 3 + 1) as usize] as f64 / 65535.0;
    let (top, bottom) = (g_at(8), g_at(size - 9));
    assert!(top > 0.85, "PNG top row must hold world y ~ 0.94, got {top}");
    assert!(bottom < 0.15, "PNG bottom row must hold world y ~ 0.06, got {bottom}");
}

/// FYM-STR3 B5: when the inward cage ray misses because the high surface lies OUTSIDE the cage, the fallback first shoots
/// the OUTWARD ray along the shading normal from `p_low`; only then the closest-point search. A tilted high plane tells the
/// two apart (a parallel plane gives the same point either way): ray hit (0, 0, 0.2) vs closest point (-0.1, 0, 0.1).
#[test]
fn str3_outward_fallback_ray_hits_along_the_normal_before_the_closest_point() {
    use fymesher_core::bake::kernels_cpu::{trace_one_correspondence_cpu, CorrespondenceQuery};
    use fymesher_core::bake::material::HighScene;
    // quad on the plane z = 0.2 + x, x and y in [-1, 1]
    let pos = vec![[-1.0, -1.0, -0.8], [1.0, -1.0, 1.2], [1.0, 1.0, 1.2], [-1.0, 1.0, -0.8]];
    let high = HighScene::build(TriMesh::new(pos, vec![[0, 1, 2], [0, 2, 3]]), None, true).unwrap();
    let q = CorrespondenceQuery {
        p_low: [0.0, 0.0, 0.0],
        v_n: [0.0, 0.0, 1.0],
        n_shade: [0.0, 0.0, 1.0],
        v_t: [1.0, 0.0, 0.0],
        sign: 1.0,
        ray_origin: [0.0, 0.0, 0.05],
        ray_dir: [0.0, 0.0, -1.0],
        t_max: 0.1,
        part_id: u32::MAX,
    };
    // the inward ray (down from z = 0.05) leaves the plane behind: the primary cast misses
    let hit = trace_one_correspondence_cpu(&high, &q, -1.0, true, 1.0).expect("the fallback finds the plane");
    assert!(
        dist(hit.point, [0.0, 0.0, 0.2]) < 1e-9,
        "outward normal ray must win over the closest point (-0.1, 0, 0.1): got {:?}",
        hit.point
    );
    assert!(trace_one_correspondence_cpu(&high, &q, -1.0, false, 1.0).is_none(), "no fallback: a miss");
}
