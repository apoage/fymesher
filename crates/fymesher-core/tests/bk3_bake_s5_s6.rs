//! FYM-BK3 Stage S5 (`--match-by-name`, `--udim`) and Stage S6 (`probe_residuals`, per-face residual energy) tests.

#![allow(clippy::field_reassign_with_default, clippy::needless_range_loop)]

use std::f64::consts::TAU;
use std::fs;

use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::bake::material::HighScene;
use fymesher_core::bake::probe::{probe_residuals_on_scene, ProbeParams};
use fymesher_core::bake::{
    bake_files, bake_in_memory, BakeBackend, BakeMap, BakeParams, CageMode,
};
use fymesher_core::math::*;
use fymesher_core::primitives::icosphere;
use fymesher_core::TriMesh;

fn decode_png_rgb8(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let dec = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = dec.read_info().expect("valid PNG header");
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).expect("valid PNG frame");
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    assert_eq!(info.color_type, png::ColorType::Rgb);
    buf.truncate(info.buffer_size());
    (info.width, info.height, buf)
}

struct ScopedTmp(std::path::PathBuf);
impl ScopedTmp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("bk3_s56_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &std::path::Path {
        &self.0
    }
}
impl Drop for ScopedTmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn s5_match_by_name_isolates_overlapping_parts_and_warns_unmatched() {
    let dir = ScopedTmp::new("parts");
    let mtl_path = dir.path().join("parts.mtl");
    fs::write(
        &mtl_path,
        "newmtl red_mat\nKd 0.90 0.10 0.10\nnewmtl green_mat\nKd 0.10 0.90 0.10\n",
    )
    .unwrap();

    // Shield_high sits at z = +0.03 directly inside Body_low's fixed 0.06 cage, while Body_high sits at z = +0.005.
    // Without `--match-by-name`, Body_low's cage ray hits Shield_high first (green bleed).
    // With `--match-by-name`, Body_low only hits Body_high (red) and Shield_low only hits Shield_high (green).
    let high_obj = dir.path().join("high.obj");
    fs::write(
        &high_obj,
        "mtllib parts.mtl\n\
         o Body_high\n\
         usemtl red_mat\n\
         v -1 -1 0.005\n\
         v  1 -1 0.005\n\
         v  1  1 0.005\n\
         v -1  1 0.005\n\
         f 1 2 3\n\
         f 1 3 4\n\
         o Shield_high.001\n\
         usemtl green_mat\n\
         v -1 -1 0.030\n\
         v  1 -1 0.030\n\
         v  1  1 0.030\n\
         v -1  1 0.030\n\
         f 5 6 7\n\
         f 5 7 8\n",
    )
    .unwrap();

    let low_obj = dir.path().join("low.obj");
    fs::write(
        &low_obj,
        "o Body_low\n\
         v -1 -1 0.000\n\
         v  1 -1 0.000\n\
         v  1  1 0.000\n\
         v -1  1 0.000\n\
         vt 0.05 0.10\n\
         vt 0.45 0.10\n\
         vt 0.45 0.90\n\
         vt 0.05 0.90\n\
         f 1/1 2/2 3/3\n\
         f 1/1 3/3 4/4\n\
         o Shield_low\n\
         v -1 -1 0.025\n\
         v  1 -1 0.025\n\
         v  1  1 0.025\n\
         v -1  1 0.025\n\
         vt 0.55 0.10\n\
         vt 0.95 0.10\n\
         vt 0.95 0.90\n\
         vt 0.55 0.90\n\
         f 5/5 6/6 7/7\n\
         f 5/5 7/7 8/8\n",
    )
    .unwrap();

    let base_params = BakeParams {
        maps: vec![BakeMap::BaseColor, BakeMap::Normal],
        size: 64,
        margin_px: Some(2),
        supersample: 1,
        cage: CageMode::Fixed(0.06),
        write_glb: false,
        backend: BakeBackend::Cpu,
        ..BakeParams::default()
    };

    // 1. Control (`match_by_name = false`): Body_low (u = 0.25, x = 16, y = 32) bleeds green from Shield_high!
    let out_bleed = dir.path().join("out_bleed");
    bake_files(&high_obj, &low_obj, &out_bleed, &base_params).unwrap();
    let (_, _, px_bleed) = decode_png_rgb8(&fs::read(out_bleed.join("basecolor.png")).unwrap());
    let body_idx = (32 * 64 + 16) * 3;
    assert!(
        px_bleed[body_idx + 1] > px_bleed[body_idx] + 80,
        "without --match-by-name, expected green bleed on Body_low, got {:?}",
        &px_bleed[body_idx..body_idx + 3]
    );

    // 2. `--match-by-name`: zero bleed; Body_low is pure red, Shield_low is pure green!
    let out_matched = dir.path().join("out_matched");
    let mut matched_params = base_params.clone();
    matched_params.match_by_name = true;
    let rep = bake_files(&high_obj, &low_obj, &out_matched, &matched_params).unwrap();
    let pm = rep.part_match.expect("part_match summary present");
    assert_eq!(pm.matched_parts, vec!["body".to_string(), "shield".to_string()]);
    assert!(pm.unmatched_low_parts.is_empty());

    let (_, _, px_ok) = decode_png_rgb8(&fs::read(out_matched.join("basecolor.png")).unwrap());
    let shield_idx = (32 * 64 + 48) * 3;
    assert!(
        px_ok[body_idx] > 200 && px_ok[body_idx + 1] < 120,
        "with --match-by-name, Body_low must be red, got {:?}",
        &px_ok[body_idx..body_idx + 3]
    );
    assert!(
        px_ok[shield_idx + 1] > 200 && px_ok[shield_idx] < 120,
        "with --match-by-name, Shield_low must be green, got {:?}",
        &px_ok[shield_idx..shield_idx + 3]
    );

    // 3. Unmatched `_low` part emits warning and records `unmatched_low_parts`
    let low_extra = dir.path().join("low_extra.obj");
    let mut txt = fs::read_to_string(&low_obj).unwrap();
    txt.push_str(
        "o Orphan_low\n\
         v 2 2 0\n\
         v 3 2 0\n\
         v 3 3 0\n\
         vt 0.48 0.48\n\
         vt 0.52 0.48\n\
         vt 0.50 0.52\n\
         f 9/9 10/10 11/11\n",
    );
    fs::write(&low_extra, txt).unwrap();
    let out_extra = dir.path().join("out_extra");
    let rep_extra = bake_files(&high_obj, &low_extra, &out_extra, &matched_params).unwrap();
    assert_eq!(
        rep_extra.part_match.as_ref().unwrap().unmatched_low_parts,
        vec!["orphan".to_string()]
    );
    assert!(
        rep_extra.warnings.iter().any(|w| w.contains("orphan")),
        "expected unmatched part warning, got {:?}",
        rep_extra.warnings
    );
}

#[test]
fn s5_udim_bakes_multiple_tiles_1001_and_1002() {
    // High mesh: two quads side-by-side in 3D: left quad (`x in [-2, -0.2]`) blue, right quad (`x in [0.2, 2]`) orange
    let high_mesh = TriMesh {
        positions: vec![
            [-2.0, -1.0, 0.0],
            [-0.2, -1.0, 0.0],
            [-0.2, 1.0, 0.0],
            [-2.0, 1.0, 0.0],
            [0.2, -1.0, 0.0],
            [2.0, -1.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.2, 1.0, 0.0],
        ],
        triangles: vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
    };
    let mut high_attrs = WedgeAttrs::default();
    for f in 0..4 {
        let col = if f < 2 {
            [0.05, 0.20, 0.90, 1.0]
        } else {
            [0.95, 0.35, 0.05, 1.0]
        };
        high_attrs.color0.extend([col, col, col]);
    }

    // Low mesh: left quad mapped to UDIM 1001 (`u in [0.15, 0.85]`), right quad mapped to UDIM 1002 (`u in [1.15, 1.85]`)
    let low_mesh = high_mesh.clone();
    let mut low_attrs = WedgeAttrs::default();
    // V-up (`low_uv_v_up = true`)
    low_attrs.uv0 = vec![
        [0.15, 0.15],
        [0.85, 0.15],
        [0.85, 0.85],
        [0.15, 0.15],
        [0.85, 0.85],
        [0.15, 0.85],
        [1.15, 0.15],
        [1.85, 0.15],
        [1.85, 0.85],
        [1.15, 0.15],
        [1.85, 0.85],
        [1.15, 0.85],
    ];

    let params = BakeParams {
        maps: vec![BakeMap::BaseColor, BakeMap::Normal],
        size: 64,
        margin_px: Some(4),
        supersample: 1,
        udim: true,
        write_glb: false,
        backend: BakeBackend::Cpu,
        ..BakeParams::default()
    };

    let out = bake_in_memory(high_mesh, Some(high_attrs), true, low_mesh, Some(&low_attrs), true, &params).unwrap();
    assert_eq!(out.report.udim_tiles, vec![1001, 1002]);
    let names: Vec<&str> = out.png_files.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.contains(&"basecolor.1001.png"), "got {names:?}");
    assert!(names.contains(&"basecolor.1002.png"), "got {names:?}");
    assert!(names.contains(&"normal.1001.png"), "got {names:?}");
    assert!(names.contains(&"normal.1002.png"), "got {names:?}");

    let bc_1001 = &out.png_files.iter().find(|(n, _)| n == "basecolor.1001.png").unwrap().1;
    let bc_1002 = &out.png_files.iter().find(|(n, _)| n == "basecolor.1002.png").unwrap().1;
    let (_, _, px1) = decode_png_rgb8(bc_1001);
    let (_, _, px2) = decode_png_rgb8(bc_1002);
    let c = (32 * 64 + 32) * 3;
    assert!(px1[c + 2] > 200 && px1[c] < 100, "UDIM 1001 center must be blue, got {:?}", &px1[c..c + 3]);
    assert!(px2[c] > 220 && px2[c + 2] < 100, "UDIM 1002 center must be orange, got {:?}", &px2[c..c + 3]);
}

#[test]
fn s6_residual_probe_monotonic_across_budgets_without_uvs_or_images() {
    // Displaced high sphere with high-frequency spherical lobes + striped vertex colours
    let mut high = icosphere(1.0, 4); // 5,120 tris
    for p in &mut high.positions {
        let u = normalize(*p);
        let disp = 0.06 * (5.0 * u[0] * TAU * 0.5).sin() * (5.0 * u[1] * TAU * 0.5).cos();
        *p = scale(u, 1.0 + disp);
    }
    let mut high_attrs = WedgeAttrs::default();
    for f in 0..high.n_faces() {
        let tri = high.triangles[f];
        for &vi in &tri {
            let p = high.positions[vi as usize];
            let stripe = if ((p[0] * 8.0).floor() as i32 + (p[1] * 8.0).floor() as i32) & 1 == 0 {
                [0.90, 0.15, 0.10, 1.0]
            } else {
                [0.10, 0.30, 0.90, 1.0]
            };
            high_attrs.color0.push(stripe);
        }
    }

    let scene = HighScene::build(high, Some(high_attrs), true).unwrap();
    let p_cfg = ProbeParams {
        samples_per_face: 7,
        ..ProbeParams::default()
    };

    // Candidate low meshes at 3 budgets WITHOUT UVs (subdiv 3 = 1280f, subdiv 2 = 320f, subdiv 1 = 80f)
    let low_fine = icosphere(1.0, 3);
    let low_mid = icosphere(1.0, 2);
    let low_coarse = icosphere(1.0, 1);

    let r_fine = probe_residuals_on_scene(&scene, &low_fine, &p_cfg).unwrap();
    let r_mid = probe_residuals_on_scene(&scene, &low_mid, &p_cfg).unwrap();
    let r_coarse = probe_residuals_on_scene(&scene, &low_coarse, &p_cfg).unwrap();

    assert_eq!(r_fine.per_face.len(), low_fine.n_faces());
    assert_eq!(r_mid.per_face.len(), low_mid.n_faces());
    assert_eq!(r_coarse.per_face.len(), low_coarse.n_faces());
    assert!(r_fine.probe_seconds < 1.0);

    // Coarser base meshes leave strictly more geometric height, normal, and colour residual for the maps
    assert!(
        r_fine.height_rms_rel < r_mid.height_rms_rel && r_mid.height_rms_rel < r_coarse.height_rms_rel,
        "height_rms_rel not monotonic: fine={} mid={} coarse={}",
        r_fine.height_rms_rel,
        r_mid.height_rms_rel,
        r_coarse.height_rms_rel
    );
    assert!(
        r_fine.color_energy_mean < r_mid.color_energy_mean && r_mid.color_energy_mean < r_coarse.color_energy_mean,
        "color_energy_mean not monotonic: fine={} mid={} coarse={}",
        r_fine.color_energy_mean,
        r_mid.color_energy_mean,
        r_coarse.color_energy_mean
    );
    assert!(
        r_fine.composite_residual < r_mid.composite_residual && r_mid.composite_residual < r_coarse.composite_residual,
        "composite_residual not monotonic: fine={} mid={} coarse={}",
        r_fine.composite_residual,
        r_mid.composite_residual,
        r_coarse.composite_residual
    );
}
