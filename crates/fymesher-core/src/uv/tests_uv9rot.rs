//! GLM-UV9rot tests: the parallel rotation search of `pack_at` (FYM-UV8's, alone) against the serial reference loop
//! (`pack::pack_at_serial`, the pre-UV8 code kept verbatim). The comparison is made on the same inputs with a 1-thread
//! pool (which takes the plain sequential iterator inside `pack_at`) and a 4-thread pool (which takes `into_par_iter`):
//! placements (x, y, rot), the used height, the scale bits and the number of tries must be identical everywhere.
//! Ties between rotations must resolve to the FIRST rotation (strict `<` on (bottom, y, x) in rotation order); a
//! completion-order or last-wins reduce would pick another `rot`, and `rot` changes the written UVs (`turn`).
use super::tests::{cylinder, torus};
use super::*;

fn pool<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("pool").install(f)
}

/// Square chart: every rotation gives the same dilated mask -> (bottom, y, x) tie between all four rotations.
fn square(w: f64) -> pack::PackChart {
    pack::PackChart { tris: vec![[[0.0, 0.0], [w, 0.0], [0.0, w]], [[w, 0.0], [w, w], [0.0, w]]], ext: [w, w] }
}

/// L-shaped asymmetric chart: rotations 0/90/180/270 have distinct footprints and compete on (bottom, y, x).
fn l_shape(w: f64, h: f64) -> pack::PackChart {
    let tris = vec![
        [[0.0, 0.0], [w, 0.0], [0.35 * w, 0.35 * h]],
        [[0.0, 0.0], [0.35 * w, 0.35 * h], [0.0, h]],
        [[w, 0.0], [w, 0.6 * h], [0.35 * w, 0.35 * h]],
    ];
    pack::PackChart { tris, ext: [w, h] }
}

fn key(p: &pack::Packed) -> (Vec<(usize, usize, u8)>, u64, usize) {
    (p.places.iter().map(|q| (q.x, q.y, q.rot)).collect(), p.scale.to_bits(), p.tries)
}

#[test]
fn uv9rot_pack_at_matches_serial_oracle_on_1_and_4_threads() {
    // Mixed sizes: 18 asymmetric charts that make the four rotations compete, 60 squares of distinct sizes (ties),
    // 120 small triangles (gap filling). Every (rotations, margin) combination is compared on both thread counts.
    let mut charts: Vec<pack::PackChart> = (0..18)
        .map(|i| l_shape(2.4 - 0.05 * (i % 4) as f64, 1.7 - 0.04 * (i % 3) as f64))
        .collect();
    for i in 0..60 {
        charts.push(square(0.9 - 0.01 * (i % 9) as f64));
    }
    for i in 0..120 {
        let (w, h) = (0.14 + 0.01 * (i % 3) as f64, 0.12 + 0.01 * (i % 5) as f64);
        charts.push(pack::PackChart { tris: vec![[[0.0, 0.0], [w, 0.0], [0.0, h]]], ext: [w, h] });
    }
    let order: Vec<usize> = (0..charts.len()).collect();
    for rotations in [2u8, 4] {
        for margin in [0usize, 4] {
            for s in [12.0f64, 37.5, 90.0] {
                let serial = pack::pack_at_serial(&charts, &order, s, 256, margin, rotations, None);
                for n in [1usize, 4] {
                    let got = pool(n, || pack::pack_at(&charts, &order, s, 256, margin, rotations, None));
                    let shape = |r: &Option<(Vec<pack::Place>, usize)>| r.as_ref().map(|(p, u)| (p.iter().map(|q| (q.x, q.y, q.rot)).collect::<Vec<_>>(), *u));
                    assert_eq!(shape(&got), shape(&serial), "rotations {rotations} margin {margin} s {s} threads {n}");
                }
            }
        }
    }
    // through the scale search as well: placements, scale bits and tries
    for pp in [PackParams { rotations: 2, order_by_height: false }, PackParams { rotations: 4, order_by_height: true }] {
        let serial = pack::pack_serial(&charts, 256, 4, &pp);
        let ks = key(&serial.unwrap());
        for n in [1usize, 4] {
            let got = pool(n, || pack::pack(&charts, 256, 4, &pp)).unwrap();
            assert_eq!(key(&got), ks, "pack rotations {} order_by_height {} threads {n}", pp.rotations, pp.order_by_height);
        }
    }
}

#[test]
fn uv9rot_ties_pick_the_first_rotation() {
    // 40 squares: all four rotations give the same (bottom, y, x), so every chart must come out at rot 0. A reduce
    // in completion order or with `<=` (last wins) would pick another rotation.
    let charts: Vec<pack::PackChart> = (0..40).map(|i| square(1.0 + 0.05 * (i % 7) as f64)).collect();
    for n in [1usize, 4] {
        let p = pool(n, || pack::pack(&charts, 512, 4, &PackParams::default())).expect("fits");
        assert!(p.places.iter().all(|q| q.rot == 0), "threads {n}: a tie was not given to rotation 0: {:?}", p.places.iter().map(|q| q.rot).collect::<Vec<_>>());
    }
}

#[test]
fn uv9rot_rotation_wider_than_the_atlas_is_skipped_on_both_paths() {
    // Two charts: rotation 0 and 2 are wider than the atlas (w = 8 at s = 31 -> 248 + 2 * margin + 1 = 257 > 256 px), the
    // turned ones fit. The chart must be placed turned (rot 1 or 3), identically to the serial loop, at 1 and 4 threads.
    let charts = vec![
        pack::PackChart { tris: vec![[[0.0, 0.0], [8.0, 0.0], [0.0, 2.0]]], ext: [8.0, 2.0] },
        pack::PackChart { tris: vec![[[0.0, 0.0], [8.0, 0.0], [0.0, 1.5]]], ext: [8.0, 1.5] },
    ];
    let order: Vec<usize> = (0..charts.len()).collect();
    for rotations in [2u8, 4] {
        let serial = pack::pack_at_serial(&charts, &order, 31.0, 256, 4, rotations, None).expect("the turned charts fit");
        for n in [1usize, 4] {
            let got = pool(n, || pack::pack_at(&charts, &order, 31.0, 256, 4, rotations, None)).expect("fits");
            assert_eq!(got, serial, "rotations {rotations} threads {n}");
        }
        assert!(serial.0.iter().all(|p| p.rot % 2 == 1), "every chart must be turned: {:?}", serial.0);
    }
}

#[test]
fn uv9rot_full_failure_is_none_on_both_paths() {
    // A chart wider than the atlas in both orientations makes pack_at fail for the whole set, on either path.
    let charts = vec![
        pack::PackChart { tris: vec![[[0.0, 0.0], [20.0, 0.0], [0.0, 9.0]]], ext: [20.0, 9.0] },
        square(1.0),
    ];
    let order: Vec<usize> = (0..charts.len()).collect();
    for rotations in [1u8, 2, 4] {
        let serial = pack::pack_at_serial(&charts, &order, 30.0, 256, 4, rotations, None);
        assert!(serial.is_none(), "rotations {rotations}: the serial loop must fail");
        for n in [1usize, 4] {
            let got = pool(n, || pack::pack_at(&charts, &order, 30.0, 256, 4, rotations, None));
            assert!(got.is_none(), "rotations {rotations} threads {n}");
        }
    }
    // through the scale search the big chart is shrunk to cap = (256 - 8 - 2) / 20 and fits on the first try: both paths must
    // agree on that result (placements, scale bits, tries); at the larger scales above it is what pack_at refuses on either path
    let pp = PackParams::default();
    let ks = key(&pack::pack_serial(&charts, 256, 4, &pp).expect("the scale search shrinks the big chart until it fits"));
    for n in [1usize, 4] {
        assert_eq!(key(&pool(n, || pack::pack(&charts, 256, 4, &pp)).unwrap()), ks, "threads {n}");
    }
}

#[test]
fn uv9rot_mixed_masks_match_the_serial_loop() {
    // Squares (ties), asymmetric L-shapes, thin slivers and charts that only fit turned, in one set, both thread counts,
    // through the scale search: same placements, scale bits and tries as the serial reference.
    let mut charts: Vec<pack::PackChart> = (0..24).map(|i| square(0.8 + 0.07 * (i % 6) as f64)).collect();
    charts.extend((0..30).map(|i| l_shape(2.0 - 0.04 * (i % 5) as f64, 1.3 - 0.03 * (i % 4) as f64)));
    for i in 0..40 {
        let (w, h) = (6.0 - 0.1 * (i % 4) as f64, 0.4 + 0.05 * (i % 3) as f64);
        charts.push(pack::PackChart { tris: vec![[[0.0, 0.0], [w, 0.0], [0.0, h]]], ext: [w, h] });
    }
    for pp in [PackParams { rotations: 4, order_by_height: false }, PackParams { rotations: 2, order_by_height: true }] {
        let ks = key(&pack::pack_serial(&charts, 256, 4, &pp).expect("fits"));
        for n in [1usize, 4] {
            let got = pool(n, || pack::pack(&charts, 256, 4, &pp)).expect("fits");
            assert_eq!(key(&got), ks, "rotations {} order_by_height {} threads {n}", pp.rotations, pp.order_by_height);
            assert!(got.places.iter().any(|p| p.rot == 0) && got.places.iter().any(|p| p.rot != 0), "fixture must exercise ties and non-ties");
        }
    }
}

#[test]
fn uv9rot_real_mesh_uv_is_byte_identical_across_threads() {
    // The default unwrap on real meshes (cylinder splits into many charts, torus is smooth): uv bits and report equal
    // between a 1-thread and a 4-thread pool, and equal to the serial reference packer at 4 threads.
    for m in [cylinder(24, 6), torus(48, 20)] {
        let p = UvParams::default();
        let a = pool(1, || unwrap(&m, &p).unwrap());
        let b = pool(4, || unwrap(&m, &p).unwrap());
        assert_eq!(a.uv, b.uv);
        assert_eq!(a.report, b.report);
        let c = pool(4, || {
            pack::PACK_SERIAL.with(|s| s.set(true));
            let o = unwrap(&m, &p).unwrap();
            pack::PACK_SERIAL.with(|s| s.set(false));
            o
        });
        assert_eq!(a.uv, c.uv);
        assert_eq!(a.report, c.report);
    }
}

#[test]
fn uv9rot_effective_two_dispatch() {
    let m = cylinder(24, 6);
    let run = |threads, rotations, upright, expected| {
        // A fresh pool isolates the trace. Enable and take it on the worker that calls unwrap, not the libtest thread.
        pool(threads, || {
            assert_eq!(rayon::current_num_threads(), threads);
            assert!(!pack::PACK_SERIAL.with(|s| s.get()));
            let mut p = UvParams::default();
            p.pack.rotations = rotations;
            p.orient.upright = upright;
            assert!(pack::ROT_TRACE.with(|t| t.replace(Some(Vec::new()))).is_none());
            let result = unwrap(&m, &p);
            let trace = pack::ROT_TRACE.with(|t| t.take()).unwrap();
            let out = result.unwrap();
            assert!(!trace.is_empty(), "no rotation dispatch: threads={threads} rotations={rotations} upright={upright}");
            for event in trace {
                assert_eq!(event, expected, "threads={threads} rotations={rotations} upright={upright}");
            }
            out
        })
    };
    let parallel = run(2, 2, false, (true, 2, 2));
    let serial = run(1, 2, false, (false, 2, 2));
    assert_eq!(parallel.uv, serial.uv);
    assert_eq!(parallel.report, serial.report);
    run(2, 2, true, (false, 1, 1));
    run(2, 4, false, (true, 4, 4));
}
