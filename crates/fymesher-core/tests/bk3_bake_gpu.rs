//! FYM-BK3 Stage S4 GPU tests (`--features gpu`, run under `orch-res run gpu` on BOTH hardware NVIDIA and software
//! Mesa Lavapipe Vulkan ICD):
//! 1. H1: `requested_core_features_and_limits` requests `wgpu::Features::empty()` (fails if ANY non-core feature is set)
//!    and leaves every non-buffer-capacity limit at exact WebGPU-core `wgpu::Limits::default()`.
//! 2. Multi-bank chunked BVH upload (`bank_tris_override = Some(350)` splitting 1,280 triangles across all 4 storage
//!    banks `tris0..tris3` and 2 node banks `nodes0..nodes1`) matches CPU correspondence.
//! 3. H2 (`CPU == GPU`): a dedicated `#[test]` per map type (`normal`, `height`, `color`, `position`, `id`, `ao`,
//!    `bent_normal`, `thickness`, `curvature`, `metal_rough`, `emission`) verifying the pre-registered CPU vs GPU bounds
//!    (`normals <= 0.1 deg` on `>= 99.9%` of texels, hit/miss mask identical, scalar/color/hemisphere maps within stated
//!    LSB / dB bounds).
//! 4. H2 fallback: when no Vulkan/WebGPU adapter is available (`FYMESHER_GPU_ADAPTER=__nonexistent_adapter__`),
//!    `--backend gpu` automatically falls back to CPU with **one stderr line** (`exit 0`) and produces byte-identical
//!    CPU maps.

#![cfg(feature = "gpu")]
#![allow(clippy::field_reassign_with_default, clippy::needless_range_loop)]

use std::sync::{Mutex, OnceLock};

use fymesher_core::attrs::{MatRef, WedgeAttrs};
use fymesher_core::bake::gpu::{requested_core_features_and_limits, GpuBakeContext};
use fymesher_core::bake::kernels_cpu::{build_query, trace_correspondence_tile_cpu};
use fymesher_core::bake::material::HighScene;
use fymesher_core::bake::raster::{rasterize_tile, TileIndex};
use fymesher_core::bake::{
    bake_in_memory, cage::LowScene, BakeBackend, BakeMap, BakeOutput, BakeParams, BitDepth,
    CageMode,
};
use fymesher_core::math::*;
use fymesher_core::primitives::icosphere;

static GPU_SERIAL_LOCK: Mutex<()> = Mutex::new(());

#[path = "common/fix359.rs"]
mod fix359;

#[test]
fn fix359_gpu_rejects_flared_inner_lip() {
    use fymesher_core::bake::kernels_cpu::CorrespondenceQuery;
    use fymesher_core::TriMesh;
    let _guard = GPU_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // The lip crosses the cage ray with dot(n_high, n_low) about -0.1.
    let high = HighScene::build(
        TriMesh::new(vec![[-0.1, -1., -1.], [0., 1., 0.], [0.1, -1., 1.]], vec![[0, 1, 2]]),
        None,
        true,
    ).unwrap();
    let q = CorrespondenceQuery {
        p_low: [0., 0., 0.01],
        v_n: [0., 0., 1.],
        n_shade: [0., 0., 1.],
        v_t: [1., 0., 0.],
        sign: 1.0,
        ray_origin: [0., 0., 0.05],
        ray_dir: [0., 0., -1.],
        t_max: 0.1,
        part_id: u32::MAX,
    };
    let ctx = GpuBakeContext::try_init(&high, None).unwrap().unwrap();
    for (cos, expected) in [(-0.25, false), (-1.0, true)] {
        assert_eq!(trace_correspondence_tile_cpu(&high, &[q], cos, true, 0.2)[0].is_some(), expected);
        let hits = ctx.trace_correspondence_tile(&high, &[q], cos, true, 0.2).unwrap();
        assert_eq!(hits[0].is_some(), expected);
    }
}

#[test]
fn fix359_sheet_before_fallback() {
    let _guard = GPU_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fix359::direct(BakeBackend::Gpu, false);
}

#[test]
fn fix359_unrestricted_before_fallback() {
    let _guard = GPU_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fix359::direct(BakeBackend::Gpu, true);
}

#[test]
fn fix359_rim_and_translated_sheet() {
    let _guard = GPU_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fix359::rim(BakeBackend::Gpu);
    fix359::thin(BakeBackend::Gpu);
    fix359::cutout(BakeBackend::Gpu);
    fix359::translated(BakeBackend::Gpu);
}

fn decode_png_u8(bytes: &[u8]) -> (u32, u32, usize, Vec<u8>) {
    let dec = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = dec.read_info().unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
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
    let mut reader = dec.read_info().unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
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

#[test]
fn h1_requests_strictly_webgpu_core_features_and_limits() {
    let mut adapter_like = wgpu::Limits::default();
    adapter_like.max_storage_buffer_binding_size = 2_147_483_647;
    adapter_like.max_buffer_size = 4_294_967_296;
    // Simulate vendor non-core limits on an adapter (e.g. push constants / extra storage buffers)
    adapter_like.max_storage_buffers_per_shader_stage = 64;

    let (features, req, raised) = requested_core_features_and_limits(&adapter_like);
    assert!(
        features.is_empty(),
        "H1 violation: non-core wgpu feature requested: {features:?}"
    );
    let core = wgpu::Limits::default();
    // Only the two core buffer-capacity limits may exceed `Limits::default()`, capped at 1 GiB
    assert_eq!(req.max_storage_buffer_binding_size, 1 << 30);
    assert_eq!(req.max_buffer_size, 1 << 30);
    assert_eq!(raised.len(), 2);

    // Verify all other limits stay strictly at WebGPU-core `Limits::default()`
    let mut check = req.clone();
    check.max_storage_buffer_binding_size = core.max_storage_buffer_binding_size;
    check.max_buffer_size = core.max_buffer_size;
    assert_eq!(
        check, core,
        "H1 violation: a limit outside max_storage_buffer_binding_size / max_buffer_size differed from WebGPU core"
    );
}

#[test]
fn multi_bank_bvh_chunked_upload_matches_cpu_correspondence() {
    let _guard = GPU_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut high_m = icosphere(1.0, 3); // 1,280 triangles -> 4 banks when `bank_tris_override = Some(350)`
    for p in &mut high_m.positions {
        p[2] += 0.04 * (5.0 * p[0]).sin() * (5.0 * p[1]).cos();
    }
    let high = HighScene::build(high_m, None, true).unwrap();
    // Force splitting 1,280 triangles across all 4 storage banks (`350 * 3 < 1280 <= 350 * 4`)!
    let ctx = GpuBakeContext::try_init(&high, Some(350))
        .expect("try_init multi-bank")
        .expect("WebGPU adapter must be available under gpu test gate");
    eprintln!(
        "GPU_ADAPTER_TESTED name='{}' type={} backend={} driver='{}' max_bind={}",
        ctx.info.name,
        ctx.info.device_type,
        ctx.info.backend,
        ctx.info.driver,
        ctx.info.max_storage_binding_bytes
    );

    let low_m = icosphere(1.0, 1);
    let (low, _) = LowScene::build(
        low_m,
        None,
        true,
        true,
        false,
        64,
        2,
        CageMode::Survey,
        None,
        -0.25,
        &high,
    )
    .unwrap();
    let tindex = TileIndex::build(&low, 64, 64, 0.0, 0.0);
    let tr = rasterize_tile(&low, &tindex, 0, 2, true);
    let queries: Vec<_> = tr.samples.iter().map(|s| build_query(&low, s, CageMode::Survey)).collect();

    let cpu_hits = trace_correspondence_tile_cpu(&high, &queries, -0.25, true, low.max_fallback_dist);
    let gpu_hits = ctx
        .trace_correspondence_tile(&high, &queries, -0.25, true, low.max_fallback_dist)
        .unwrap();

    assert_eq!(cpu_hits.len(), gpu_hits.len());
    let mut exact_same_prim = 0usize;
    for (ch, gh) in cpu_hits.iter().zip(&gpu_hits) {
        assert_eq!(ch.is_some(), gh.is_some(), "hit/miss mask mismatch between CPU and multi-bank GPU");
        if let (Some(c), Some(g)) = (ch, gh) {
            if c.prim == g.prim {
                exact_same_prim += 1;
            }
            assert!(dist(c.point, g.point) < 1e-5, "hit point mismatch: {:?} vs {:?}", c.point, g.point);
        }
    }
    let share = (exact_same_prim as f64) / (cpu_hits.len().max(1) as f64);
    assert!(share >= 0.999, "multi-bank GPU primitive match share {share:.5} < 0.999");
}

fn build_sculpted_fixture() -> (fymesher_core::TriMesh, WedgeAttrs, fymesher_core::TriMesh, WedgeAttrs) {
    let mut high = icosphere(0.5, 4); // 5,120 tris
    let mut v_nrm = Vec::with_capacity(high.positions.len());
    for p in &mut high.positions {
        let r_xy = (p[0] * p[0] + p[1] * p[1]).sqrt();
        p[2] *= 0.55;
        if p[2] > 0.0 {
            p[2] += -0.14 * (-28.0 * r_xy * r_xy).exp() + 0.06 * (8.0 * p[0]).sin() * (8.0 * p[1]).cos();
        }
        v_nrm.push(normalize(*p));
    }
    let mut high_w = WedgeAttrs::default();
    high_w.normal = Vec::with_capacity(3 * high.n_faces());
    high_w.color0 = Vec::with_capacity(3 * high.n_faces());
    high_w.material = (0..high.n_faces()).map(|f| (f % 3) as u32).collect();
    high_w.materials = vec![
        MatRef { name: Some("m0".into()), base_color: Some([0.85, 0.35, 0.25, 1.0]) },
        MatRef { name: Some("m1".into()), base_color: Some([0.25, 0.75, 0.45, 1.0]) },
        MatRef { name: Some("m2".into()), base_color: Some([0.30, 0.45, 0.90, 1.0]) },
    ];
    for f in 0..high.n_faces() {
        let t = high.triangles[f];
        let (a, b, c) = high.tri(f);
        let fn_u = normalize(tri_normal_raw(a, b, c));
        let nf = [fn_u[0] as f32, fn_u[1] as f32, fn_u[2] as f32];
        high_w.normal.extend_from_slice(&[nf, nf, nf]);
        for k in 0..3 {
            let vn = v_nrm[t[k] as usize];
            high_w.color0.push([
                (0.5 * vn[0] + 0.5) as f32,
                (0.5 * vn[1] + 0.5) as f32,
                (0.5 * vn[2] + 0.5) as f32,
                1.0,
            ]);
        }
    }

    let mut low = icosphere(0.5, 2); // 320 tris
    for p in &mut low.positions {
        p[2] *= 0.55;
    }
    let uv_out = fymesher_core::uv::unwrap(
        &low,
        &fymesher_core::uv::UvParams {
            texture_size: 128,
            margin_px: 3,
            ..Default::default()
        },
    )
    .unwrap();
    let mut low_w = WedgeAttrs::default();
    low_w.uv0 = uv_out.uv;
    (high, high_w, low, low_w)
}

struct SharedBakePair {
    cpu_auto: BakeOutput,
    gpu_auto: BakeOutput,
    cpu_16: BakeOutput,
    gpu_16: BakeOutput,
}

static SHARED_PAIR: OnceLock<SharedBakePair> = OnceLock::new();

fn shared_pair() -> &'static SharedBakePair {
    SHARED_PAIR.get_or_init(|| {
        let _guard = GPU_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (high, high_w, low, low_w) = build_sculpted_fixture();
        let all_maps = vec![
            BakeMap::Normal,
            BakeMap::Height,
            BakeMap::Color,
            BakeMap::Position,
            BakeMap::Id,
            BakeMap::Ao,
            BakeMap::BentNormal,
            BakeMap::Thickness,
            BakeMap::Curvature,
            BakeMap::MetalRough,
            BakeMap::Emission,
        ];
        let mut p_auto = BakeParams {
            maps: all_maps,
            size: 128,
            tile_size: 64,
            margin_px: Some(4),
            supersample: 2,
            rays: 64,
            seed: 42,
            bit_depth: BitDepth::Auto,
            cage: CageMode::Survey,
            backend: BakeBackend::Cpu,
            write_glb: false,
            force_textures: true,
            ..BakeParams::default()
        };
        let cpu_auto = bake_in_memory(
            high.clone(),
            Some(high_w.clone()),
            true,
            low.clone(),
            Some(&low_w),
            true,
            &p_auto,
        )
        .expect("CPU bake all maps");
        p_auto.backend = BakeBackend::Gpu;
        let gpu_auto = bake_in_memory(
            high.clone(),
            Some(high_w.clone()),
            true,
            low.clone(),
            Some(&low_w),
            true,
            &p_auto,
        )
        .expect("GPU bake all maps");
        assert_eq!(
            gpu_auto.report.backend_used, "gpu",
            "expected GPU backend to run, got {}",
            gpu_auto.report.backend_used
        );
        assert!(gpu_auto.report.adapter_name.is_some());

        let mut p16 = p_auto.clone();
        p16.maps = vec![BakeMap::Normal, BakeMap::BentNormal];
        p16.bit_depth = BitDepth::Bits16;
        p16.backend = BakeBackend::Cpu;
        let cpu_16 = bake_in_memory(
            high.clone(),
            Some(high_w.clone()),
            true,
            low.clone(),
            Some(&low_w),
            true,
            &p16,
        )
        .expect("CPU 16-bit normal/bent");
        p16.backend = BakeBackend::Gpu;
        let gpu_16 = bake_in_memory(high, Some(high_w), true, low, Some(&low_w), true, &p16)
            .expect("GPU 16-bit normal/bent");
        SharedBakePair {
            cpu_auto,
            gpu_auto,
            cpu_16,
            gpu_16,
        }
    })
}

fn get_png(out: &BakeOutput, name: &str) -> Vec<u8> {
    out.png_files
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("missing PNG {name}"))
        .1
        .clone()
}

fn assert_identical_hit_mask(pair: &SharedBakePair, m_name: &str) {
    assert_eq!(
        pair.cpu_auto.report.maps[m_name].hit_texels,
        pair.gpu_auto.report.maps[m_name].hit_texels,
        "{m_name}: hit_texels mismatch CPU vs GPU"
    );
    assert_eq!(
        pair.cpu_auto.report.maps[m_name].missed_texels,
        pair.gpu_auto.report.maps[m_name].missed_texels,
        "{m_name}: missed_texels mismatch CPU vs GPU"
    );
    assert_eq!(
        pair.cpu_auto.report.maps[m_name].fallback_texels,
        pair.gpu_auto.report.maps[m_name].fallback_texels,
        "{m_name}: fallback_texels mismatch CPU vs GPU"
    );
}

#[test]
fn h2_map_normal_cpu_vs_gpu() {
    let pair = shared_pair();
    assert_identical_hit_mask(pair, "normal");
    let (_, _, _, cn) = decode_png_u16(&get_png(&pair.cpu_16, "normal.png"));
    let (_, _, _, gn) = decode_png_u16(&get_png(&pair.gpu_16, "normal.png"));
    let total = cn.len() / 3;
    let within_01_deg = (0..total)
        .filter(|&i| {
            let cv = normalize([
                2.0 * (cn[3 * i] as f64 / 65535.0) - 1.0,
                2.0 * (cn[3 * i + 1] as f64 / 65535.0) - 1.0,
                2.0 * (cn[3 * i + 2] as f64 / 65535.0) - 1.0,
            ]);
            let gv = normalize([
                2.0 * (gn[3 * i] as f64 / 65535.0) - 1.0,
                2.0 * (gn[3 * i + 1] as f64 / 65535.0) - 1.0,
                2.0 * (gn[3 * i + 2] as f64 / 65535.0) - 1.0,
            ]);
            dot(cv, gv).clamp(-1.0, 1.0).acos().to_degrees() <= 0.1
        })
        .count();
    let share = (within_01_deg as f64) / (total as f64);
    assert!(share >= 0.999, "H2 normal <= 0.1 deg share {share:.5} < 0.999");

    let (_, _, _, cu8) = decode_png_u8(&get_png(&pair.cpu_auto, "normal.png"));
    let (_, _, _, gu8) = decode_png_u8(&get_png(&pair.gpu_auto, "normal.png"));
    let ok8 = cu8
        .iter()
        .zip(&gu8)
        .filter(|&(&a, &b)| (a as i32 - b as i32).abs() <= 1)
        .count();
    assert!((ok8 as f64) / (cu8.len() as f64) >= 0.999, "H2 normal 8-bit <= 1 LSB failed");
}

#[test]
fn h2_map_height_cpu_vs_gpu() {
    let pair = shared_pair();
    assert_identical_hit_mask(pair, "height");
    let (_, _, _, ch16) = decode_png_u16(&get_png(&pair.cpu_auto, "height.png"));
    let (_, _, _, gh16) = decode_png_u16(&get_png(&pair.gpu_auto, "height.png"));
    let ok = ch16
        .iter()
        .zip(&gh16)
        .filter(|&(&a, &b)| (a as i32 - b as i32).abs() <= 2)
        .count();
    assert!((ok as f64) / (ch16.len() as f64) >= 0.999, "H2 height 16-bit bound failed");
}

#[test]
fn h2_map_position_cpu_vs_gpu() {
    let pair = shared_pair();
    assert_identical_hit_mask(pair, "position");
    let (_, _, _, cp16) = decode_png_u16(&get_png(&pair.cpu_auto, "position.png"));
    let (_, _, _, gp16) = decode_png_u16(&get_png(&pair.gpu_auto, "position.png"));
    let ok = cp16
        .iter()
        .zip(&gp16)
        .filter(|&(&a, &b)| (a as i32 - b as i32).abs() <= 2)
        .count();
    assert!((ok as f64) / (cp16.len() as f64) >= 0.999, "H2 position 16-bit bound failed");
}

#[test]
fn h2_map_color_cpu_vs_gpu() {
    let pair = shared_pair();
    assert_identical_hit_mask(pair, "color");
    let (_, _, _, cu8) = decode_png_u8(&get_png(&pair.cpu_auto, "color.png"));
    let (_, _, _, gu8) = decode_png_u8(&get_png(&pair.gpu_auto, "color.png"));
    let ok = cu8
        .iter()
        .zip(&gu8)
        .filter(|&(&a, &b)| (a as i32 - b as i32).abs() <= 1)
        .count();
    let share = (ok as f64) / (cu8.len() as f64);
    assert!(share >= 0.999, "H2 color.png <= 1 LSB share {share:.5} < 0.999");
}

#[test]
fn h2_map_id_cpu_vs_gpu() {
    let pair = shared_pair();
    assert_identical_hit_mask(pair, "id");
    let (_, _, _, cu8) = decode_png_u8(&get_png(&pair.cpu_auto, "id.png"));
    let (_, _, _, gu8) = decode_png_u8(&get_png(&pair.gpu_auto, "id.png"));
    let ok = cu8
        .iter()
        .zip(&gu8)
        .filter(|&(&a, &b)| (a as i32 - b as i32).abs() <= 1)
        .count();
    let share = (ok as f64) / (cu8.len() as f64);
    assert!(share >= 0.999, "H2 id.png <= 1 LSB share {share:.5} < 0.999");
}

#[test]
fn h2_map_curvature_cpu_vs_gpu() {
    let pair = shared_pair();
    assert_identical_hit_mask(pair, "curvature");
    let (_, _, _, cu8) = decode_png_u8(&get_png(&pair.cpu_auto, "curvature.png"));
    let (_, _, _, gu8) = decode_png_u8(&get_png(&pair.gpu_auto, "curvature.png"));
    let ok = cu8
        .iter()
        .zip(&gu8)
        .filter(|&(&a, &b)| (a as i32 - b as i32).abs() <= 1)
        .count();
    let share = (ok as f64) / (cu8.len() as f64);
    assert!(share >= 0.999, "H2 curvature.png <= 1 LSB share {share:.5} < 0.999");
}

#[test]
fn h2_map_metal_rough_cpu_vs_gpu() {
    let pair = shared_pair();
    assert_identical_hit_mask(pair, "metalrough");
    let (_, _, _, cu8) = decode_png_u8(&get_png(&pair.cpu_auto, "metallicRoughness.png"));
    let (_, _, _, gu8) = decode_png_u8(&get_png(&pair.gpu_auto, "metallicRoughness.png"));
    let ok = cu8
        .iter()
        .zip(&gu8)
        .filter(|&(&a, &b)| (a as i32 - b as i32).abs() <= 1)
        .count();
    let share = (ok as f64) / (cu8.len() as f64);
    assert!(share >= 0.999, "H2 metallicRoughness.png <= 1 LSB share {share:.5} < 0.999");
}

#[test]
fn h2_map_emission_cpu_vs_gpu() {
    let pair = shared_pair();
    assert_identical_hit_mask(pair, "emission");
    let (_, _, _, cu8) = decode_png_u8(&get_png(&pair.cpu_auto, "emission.png"));
    let (_, _, _, gu8) = decode_png_u8(&get_png(&pair.gpu_auto, "emission.png"));
    let ok = cu8
        .iter()
        .zip(&gu8)
        .filter(|&(&a, &b)| (a as i32 - b as i32).abs() <= 1)
        .count();
    let share = (ok as f64) / (cu8.len() as f64);
    assert!(share >= 0.999, "H2 emission.png <= 1 LSB share {share:.5} < 0.999");
}

#[test]
fn h2_map_ao_cpu_vs_gpu() {
    let pair = shared_pair();
    assert_identical_hit_mask(pair, "ao");
    let (_, _, _, cu8) = decode_png_u8(&get_png(&pair.cpu_auto, "ao.png"));
    let (_, _, _, gu8) = decode_png_u8(&get_png(&pair.gpu_auto, "ao.png"));
    let ok = cu8
        .iter()
        .zip(&gu8)
        .filter(|&(&a, &b)| (a as i32 - b as i32).abs() <= 3)
        .count();
    let share = (ok as f64) / (cu8.len() as f64);
    let mse: f64 = cu8
        .iter()
        .zip(&gu8)
        .map(|(&a, &b)| {
            let d = a as f64 - b as f64;
            d * d
        })
        .sum::<f64>()
        / (cu8.len() as f64);
    let psnr = if mse <= 1e-12 { 60.0 } else { 10.0 * (255.0 * 255.0 / mse).log10() };
    assert!(share >= 0.995 && psnr >= 45.0, "H2 ao.png failed: share={share:.5}, psnr={psnr:.2} dB");
}

#[test]
fn h2_map_thickness_cpu_vs_gpu() {
    let pair = shared_pair();
    assert_identical_hit_mask(pair, "thickness");
    let (_, _, _, cu8) = decode_png_u8(&get_png(&pair.cpu_auto, "thickness.png"));
    let (_, _, _, gu8) = decode_png_u8(&get_png(&pair.gpu_auto, "thickness.png"));
    let ok = cu8
        .iter()
        .zip(&gu8)
        .filter(|&(&a, &b)| (a as i32 - b as i32).abs() <= 3)
        .count();
    let share = (ok as f64) / (cu8.len() as f64);
    let mse: f64 = cu8
        .iter()
        .zip(&gu8)
        .map(|(&a, &b)| {
            let d = a as f64 - b as f64;
            d * d
        })
        .sum::<f64>()
        / (cu8.len() as f64);
    let psnr = if mse <= 1e-12 { 60.0 } else { 10.0 * (255.0 * 255.0 / mse).log10() };
    assert!(
        share >= 0.995 && psnr >= 45.0,
        "H2 thickness.png failed: share={share:.5}, psnr={psnr:.2} dB"
    );
}

#[test]
fn h2_map_bent_normal_cpu_vs_gpu() {
    let pair = shared_pair();
    assert_identical_hit_mask(pair, "bent_normal");
    let (_, _, _, cb) = decode_png_u16(&get_png(&pair.cpu_16, "bent_normal.png"));
    let (_, _, _, gb) = decode_png_u16(&get_png(&pair.gpu_16, "bent_normal.png"));
    let total = cb.len() / 3;
    let bent_ok = (0..total)
        .filter(|&i| {
            let cv = normalize([
                2.0 * (cb[3 * i] as f64 / 65535.0) - 1.0,
                2.0 * (cb[3 * i + 1] as f64 / 65535.0) - 1.0,
                2.0 * (cb[3 * i + 2] as f64 / 65535.0) - 1.0,
            ]);
            let gv = normalize([
                2.0 * (gb[3 * i] as f64 / 65535.0) - 1.0,
                2.0 * (gb[3 * i + 1] as f64 / 65535.0) - 1.0,
                2.0 * (gb[3 * i + 2] as f64 / 65535.0) - 1.0,
            ]);
            dot(cv, gv).clamp(-1.0, 1.0).acos().to_degrees() <= 1.5
        })
        .count();
    let bent_share = (bent_ok as f64) / (total as f64);
    assert!(bent_share >= 0.995, "H2 bent_normal <= 1.5 deg share {bent_share:.5} < 0.995");
}

#[test]
fn h2_no_gpu_adapter_falls_back_to_cpu_with_one_stderr_line() {
    // Spawn `$TMPDIR/fym_cli_gpu` with `FYMESHER_GPU_ADAPTER=__nonexistent_adapter__` and `--backend gpu`
    // to verify automatic CPU fallback emits strictly 1 stderr line and exits 0 with identical CPU bytes.
    let tmpdir = std::env::var("TMPDIR").expect("TMPDIR must be set");
    let cli_p = std::path::PathBuf::from(&tmpdir).join("fym_cli_gpu");
    assert!(cli_p.is_file(), "expected built GPU CLI at {}", cli_p.display());
    let work = std::path::PathBuf::from(&tmpdir).join(format!("bk3_gpu_fb_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    let hp = work.join("h.glb");
    let lp = work.join("l.glb");
    fymesher_core::io::save_glb(&hp, &icosphere(1.0, 2)).unwrap();
    fymesher_core::io::save_glb(&lp, &icosphere(1.0, 1)).unwrap();

    let cpu_d = work.join("cpu_out");
    let fb_d = work.join("fb_out");
    let c_out = std::process::Command::new(&cli_p)
        .args([
            "bake", "--high", hp.to_str().unwrap(), "--low", lp.to_str().unwrap(),
            "-o", cpu_d.to_str().unwrap(), "--maps", "normal,ao", "--size", "32",
            "--rays", "16", "--auto-unwrap", "--no-glb", "--backend", "cpu",
        ])
        .output()
        .unwrap();
    assert!(c_out.status.success());

    let g_out = std::process::Command::new(&cli_p)
        .env("FYMESHER_GPU_ADAPTER", "__nonexistent_adapter__")
        .args([
            "bake", "--high", hp.to_str().unwrap(), "--low", lp.to_str().unwrap(),
            "-o", fb_d.to_str().unwrap(), "--maps", "normal,ao", "--size", "32",
            "--rays", "16", "--auto-unwrap", "--no-glb", "--backend", "gpu",
        ])
        .output()
        .unwrap();
    assert!(g_out.status.success(), "fallback must exit 0");
    let stderr_str = String::from_utf8_lossy(&g_out.stderr);
    let non_empty_lines: Vec<&str> = stderr_str.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        non_empty_lines.len(),
        1,
        "H2: no-GPU fallback must emit exactly ONE stderr line, got {:?}: {stderr_str}",
        non_empty_lines
    );
    assert_eq!(
        std::fs::read(cpu_d.join("normal.png")).unwrap(),
        std::fs::read(fb_d.join("normal.png")).unwrap(),
        "fallback maps must be byte-identical to CPU"
    );
    assert_eq!(
        std::fs::read(cpu_d.join("ao.png")).unwrap(),
        std::fs::read(fb_d.join("ao.png")).unwrap(),
        "fallback AO maps must be byte-identical to CPU"
    );
    let _ = std::fs::remove_dir_all(&work);
}

// ---- FYM-BK3v (validation lane): small adapter limits, oversize BVH, device lost mid-run ----

fn bk3v_cli() -> std::path::PathBuf {
    let tmpdir = std::env::var("TMPDIR").expect("TMPDIR must be set");
    let p = std::path::PathBuf::from(&tmpdir).join("fym_cli_gpu");
    assert!(p.is_file(), "expected built GPU CLI at {}", p.display());
    p
}

/// `(work, high.glb, low.glb)`: a 5,120-triangle high sphere (bumped) over an 80-triangle low sphere.
fn bk3v_pair(tag: &str) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let tmpdir = std::env::var("TMPDIR").expect("TMPDIR must be set");
    let work = std::path::PathBuf::from(&tmpdir).join(format!("bk3v_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).unwrap();
    let mut hm = icosphere(1.0, 4);
    for p in &mut hm.positions {
        let k = 1.0 + 0.03 * (7.0 * p[0]).sin() * (5.0 * p[1]).cos();
        *p = [p[0] * k, p[1] * k, p[2] * k];
    }
    let hp = work.join("h.glb");
    let lp = work.join("l.glb");
    fymesher_core::io::save_glb(&hp, &hm).unwrap();
    fymesher_core::io::save_glb(&lp, &icosphere(1.0, 1)).unwrap();
    (work, hp, lp)
}

fn bk3v_bake(hp: &std::path::Path, lp: &std::path::Path, out: &std::path::Path, backend: &str, env: &[(&str, &str)]) -> std::process::Output {
    bk3v_bake_maps(hp, lp, out, backend, env, "normal,ao")
}

fn bk3v_bake_maps(
    hp: &std::path::Path,
    lp: &std::path::Path,
    out: &std::path::Path,
    backend: &str,
    env: &[(&str, &str)],
    maps: &str,
) -> std::process::Output {
    let mut c = std::process::Command::new(bk3v_cli());
    for (k, v) in env {
        c.env(k, v);
    }
    c.args([
        "bake", "--high", hp.to_str().unwrap(), "--low", lp.to_str().unwrap(),
        "-o", out.to_str().unwrap(), "--maps", maps, "--size", "64",
        "--rays", "16", "--auto-unwrap", "--no-glb", "--backend", backend,
    ])
    .output()
    .unwrap()
}

#[test]
fn bk3v_small_binding_limit_still_bakes_on_the_gpu_across_banks() {
    // 72,000 B per storage bank = 2,000 triangles / 2,250 nodes per bank: the 5,120-triangle BVH spans 3 triangle
    // banks, the way an adapter at small limits splits a big high. It must bake on the GPU, within the H2 bound.
    let _guard = GPU_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (work, hp, lp) = bk3v_pair("small");
    let cpu_d = work.join("cpu");
    let gpu_d = work.join("gpu");
    assert!(bk3v_bake(&hp, &lp, &cpu_d, "cpu", &[]).status.success());
    let g = bk3v_bake(&hp, &lp, &gpu_d, "gpu", &[("FYMESHER_GPU_MAX_BINDING_BYTES", "72000")]);
    assert!(g.status.success(), "small-limit GPU bake failed: {}", String::from_utf8_lossy(&g.stderr));
    let rep: serde_json::Value =
        serde_json::from_slice(&std::fs::read(gpu_d.join("bake_report.json")).unwrap()).unwrap();
    assert_eq!(rep["backend_used"], "gpu", "small limits must still run on the GPU: {rep}");
    let (_, _, ch, a) = decode_png_u8(&std::fs::read(cpu_d.join("normal.png")).unwrap());
    let (_, _, _, b) = decode_png_u8(&std::fs::read(gpu_d.join("normal.png")).unwrap());
    assert_eq!(a.len(), b.len());
    let px = a.len() / ch;
    let within = (0..px)
        .filter(|&i| (0..ch).all(|c| (a[i * ch + c] as i32 - b[i * ch + c] as i32).abs() <= 1))
        .count();
    assert!(within as f64 >= 0.999 * px as f64, "normal within 1 LSB on {within}/{px}");
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn bk3v_bank_split_does_not_change_a_single_byte() {
    // The same GPU bake with the BVH in one bank and split over 3 banks (72,000 B cap) must be byte-identical for
    // correspondence AND hemisphere maps: hemisphere / thickness rays read the banked triangles directly (no CPU
    // refinement), so a bank boundary off by one triangle (mutant M10) changes ao / thickness texels.
    let _guard = GPU_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (work, hp, lp) = bk3v_pair("bank");
    let one = work.join("one");
    let split = work.join("split");
    let maps = "normal,ao,thickness";
    let a = bk3v_bake_maps(&hp, &lp, &one, "gpu", &[], maps);
    assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
    let b = bk3v_bake_maps(&hp, &lp, &split, "gpu", &[("FYMESHER_GPU_MAX_BINDING_BYTES", "72000")], maps);
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    for m in ["normal.png", "ao.png", "thickness.png"] {
        assert!(
            std::fs::read(one.join(m)).unwrap() == std::fs::read(split.join(m)).unwrap(),
            "{m}: one bank vs 3 banks differ"
        );
    }
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn bk3v_bvh_too_big_for_the_adapter_falls_back_to_cpu() {
    // 36,000 B per bank = 1,000 triangles: 4 banks hold 4,000 < 5,120. Before FYM-BK3v this failed the bake (exit 2);
    // now it bakes on the CPU with one stderr line, bytes identical to `--backend cpu`.
    let _guard = GPU_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (work, hp, lp) = bk3v_pair("big");
    let cpu_d = work.join("cpu");
    let fb_d = work.join("fb");
    assert!(bk3v_bake(&hp, &lp, &cpu_d, "cpu", &[]).status.success());
    for backend in ["gpu", "auto"] {
        let _ = std::fs::remove_dir_all(&fb_d);
        let g = bk3v_bake(&hp, &lp, &fb_d, backend, &[("FYMESHER_GPU_MAX_BINDING_BYTES", "36000")]);
        let err = String::from_utf8_lossy(&g.stderr).to_string();
        assert!(g.status.success(), "--backend {backend}: oversize BVH must fall back, got {:?}: {err}", g.status);
        let lines: Vec<&str> = err.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines.len(), 1, "--backend {backend}: one stderr line, got {lines:?}");
        assert!(lines[0].contains("falling back to CPU"), "{lines:?}");
        for m in ["normal.png", "ao.png"] {
            assert_eq!(std::fs::read(cpu_d.join(m)).unwrap(), std::fs::read(fb_d.join(m)).unwrap(), "{m}");
        }
    }
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn bk3v_device_lost_mid_run_exits_2_and_leaves_no_map() {
    let _guard = GPU_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (work, hp, lp) = bk3v_pair("lost");
    let out = work.join("out");
    let g = bk3v_bake(&hp, &lp, &out, "gpu", &[("FYMESHER_GPU_FAIL_AFTER_BATCHES", "1")]);
    let err = String::from_utf8_lossy(&g.stderr).to_string();
    assert_eq!(g.status.code(), Some(2), "device lost must exit 2: {err}");
    assert!(err.contains("device lost"), "{err}");
    let left: Vec<_> = std::fs::read_dir(&out)
        .map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.file_name()).collect())
        .unwrap_or_default();
    assert!(left.is_empty(), "no partial output may remain, found {left:?}");
    let _ = std::fs::remove_dir_all(&work);
}
