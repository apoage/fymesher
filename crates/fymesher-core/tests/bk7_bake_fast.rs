//! FYM-BK7 (bake speed lane): every fast path is checked against its reference / oracle.
//! 1. The row-band parallel rasteriser gives exactly the samples of the whole-tile reference pass.
//! 2. A full CPU bake (normal, height, ao, bent_normal, thickness) gives the same PNG bytes at 1 and 4 rayon threads.

use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::bake::cage::LowScene;
use fymesher_core::bake::material::HighScene;
use fymesher_core::bake::raster::{rasterize_tile, rasterize_tile_reference, TileIndex};
use fymesher_core::bake::{bake_in_memory, BakeBackend, BakeMap, BakeParams, CageMode};
use fymesher_core::primitives::icosphere;
use fymesher_core::TriMesh;

/// A sphere with a smaller sphere pressed into it (concave contact, so AO rays are both blocked and free).
fn high_mesh() -> TriMesh {
    let mut m = icosphere(1.0, 4);
    let b = icosphere(0.45, 3);
    let off = m.n_verts() as u32;
    m.positions.extend(b.positions.iter().map(|p| [p[0] + 0.95, p[1] + 0.2, p[2]]));
    m.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    m
}

#[test]
fn bk7_band_rasteriser_matches_whole_tile_reference() {
    let high = HighScene::build(high_mesh(), None, true).unwrap();
    // FYM-BK7f: conservative edges off and on (GPT-BK7r: only `true` was covered)
    for (size, tile, ss, conservative) in
        [(256u32, 64u32, 2u32, true), (200, 96, 4, true), (128, 128, 1, true), (256, 64, 2, false), (200, 96, 4, false)]
    {
        let (low, _) =
            LowScene::build(icosphere(1.0, 2), None, true, true, false, size, 2, CageMode::Auto, None, -0.25, &high)
                .unwrap();
        let tindex = TileIndex::build(&low, size, tile, 0.0, 0.0);
        let mut n_samples = 0usize;
        for tid in 0..tindex.tiles.len() {
            for threads in [1usize, 4] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let a = rasterize_tile_reference(&low, &tindex, tid, ss, conservative);
                let b = pool.install(|| rasterize_tile(&low, &tindex, tid, ss, conservative));
                assert_eq!(a.rect, b.rect);
                assert_eq!(a.uv_covered, b.uv_covered, "size {size} tile {tid} conservative {conservative}");
                assert_eq!(a.overlap_texels, b.overlap_texels);
                assert_eq!(a.samples.len(), b.samples.len(), "size {size} tile {tid}");
                for (x, y) in a.samples.iter().zip(&b.samples) {
                    assert_eq!(
                        (x.local_texel, x.gx, x.gy, x.sub_idx, x.low_face),
                        (y.local_texel, y.gx, y.gy, y.sub_idx, y.low_face)
                    );
                    assert_eq!(x.bary.map(f64::to_bits), y.bary.map(f64::to_bits));
                }
                n_samples += a.samples.len();
            }
        }
        assert!(n_samples > 1000, "size {size}: only {n_samples} samples");
    }
}

#[test]
fn bk7_cpu_bake_bytes_identical_at_1_and_4_threads() {
    let params = BakeParams {
        maps: vec![BakeMap::Normal, BakeMap::Height, BakeMap::Ao, BakeMap::BentNormal, BakeMap::Thickness],
        size: 192,
        tile_size: 64,
        rays: 32,
        auto_unwrap: true,
        write_glb: false,
        backend: BakeBackend::Cpu,
        ..Default::default()
    };
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| bake_in_memory(high_mesh(), None, true, icosphere(1.0, 2), None, true, &params).unwrap())
    };
    let (a, b) = (run(1), run(4));
    assert_eq!(a.png_files.len(), 5);
    assert_eq!(a.png_files.len(), b.png_files.len(), "PNG count differs between 1 and 4 threads");
    for ((na, ba), (nb, bb)) in a.png_files.iter().zip(&b.png_files) {
        assert_eq!(na, nb);
        assert!(ba == bb, "{na}: bytes differ between 1 and 4 threads");
    }
    let ao = &a.report.maps["ao"];
    assert!(ao.hit_texels > 1000, "ao hit texels {}", ao.hit_texels);
}

/// FYM-BK7f (GPT-BK7r): exact UV ties at the 16-row band boundary. Two coincident UV quads (so every covered texel
/// is an overlap tie the lower face must win), with corners on texel centres / texel edges at rows 15-17, and a
/// diagonal that runs through texel centres, rasterised as bands and as the whole-tile reference, conservative
/// edges off and on.
#[test]
fn bk7f_band_rasteriser_exact_ties_at_band_boundary() {
    let high = HighScene::build(high_mesh(), None, true).unwrap();
    let size = 128u32;
    let px = |t: f64| t / size as f64;
    for (v0, v1) in [(px(16.0), px(48.0)), (px(16.5), px(48.5)), (px(15.5), px(31.5)), (px(17.0), px(17.0 + 64.0))] {
        let (u0, u1) = (px(8.5), px(8.5) + (v1 - v0));
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        let mut w = WedgeAttrs::default();
        for copy in 0..2u32 {
            let z = 0.001 * copy as f64;
            pos.extend([[-0.5, -0.5, z], [0.5, -0.5, z], [0.5, 0.5, z], [-0.5, 0.5, z]]);
            let o = 4 * copy;
            tris.extend([[o, o + 1, o + 2], [o, o + 2, o + 3]]);
            let uv = [[u0, v0], [u1, v0], [u1, v1], [u0, v0], [u1, v1], [u0, v1]];
            w.uv0.extend(uv.iter().map(|&[a, b]| [a as f32, b as f32]));
            w.normal.extend([[0.0f32, 0.0, 1.0]; 6]);
        }
        for conservative in [false, true] {
            let (low, _) = LowScene::build(
                TriMesh::new(pos.clone(), tris.clone()),
                Some(&w),
                true,
                false,
                false,
                size,
                0,
                CageMode::Auto,
                None,
                -0.25,
                &high,
            )
            .unwrap();
            for tile in [128u32, 32, 16] {
                let tindex = TileIndex::build(&low, size, tile, 0.0, 0.0);
                let mut n = 0usize;
                for tid in 0..tindex.tiles.len() {
                    for ss in [1u32, 2] {
                        let a = rasterize_tile_reference(&low, &tindex, tid, ss, conservative);
                        let b = rasterize_tile(&low, &tindex, tid, ss, conservative);
                        let ctx = format!("v {v0}..{v1} tile {tile}/{tid} ss {ss} conservative {conservative}");
                        assert_eq!(a.uv_covered, b.uv_covered, "{ctx}");
                        assert_eq!(a.overlap_texels, b.overlap_texels, "{ctx}");
                        assert_eq!(a.samples.len(), b.samples.len(), "{ctx}");
                        for (x, y) in a.samples.iter().zip(&b.samples) {
                            assert_eq!(
                                (x.local_texel, x.gx, x.gy, x.sub_idx, x.low_face),
                                (y.local_texel, y.gx, y.gy, y.sub_idx, y.low_face),
                                "{ctx}"
                            );
                            assert_eq!(x.bary.map(f64::to_bits), y.bary.map(f64::to_bits), "{ctx}");
                            assert!(x.low_face < 2, "{ctx}: the coincident copy (faces 2, 3) must never win a tie");
                        }
                        n += a.samples.len();
                    }
                }
                assert!(n > 100, "v {v0}..{v1} tile {tile}: only {n} samples");
            }
        }
    }
}
