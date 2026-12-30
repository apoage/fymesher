//! FYM-INT313 (speed): the packer remembers where a dilated mask first fitted and ends a failed scale try once its
//! height no longer matters (oracle: `pack::pack_serial`, which has neither), and the overlap checks take each pair
//! in one grid cell only (oracle: all pairs).
use super::check;
use super::pack::{self, PackChart, PackParams};

fn pool<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("pool").install(f)
}

fn tri(w: f64, h: f64) -> PackChart {
    PackChart { tris: vec![[[0.0, 0.0], [w, 0.0], [0.0, h]]], ext: [w, h] }
}

/// Placements, scale bits, tries.
type Key = (Vec<(usize, usize, u8)>, u64, usize);

fn key(p: &Option<pack::Packed>) -> Option<Key> {
    p.as_ref().map(|p| (p.places.iter().map(|q| (q.x, q.y, q.rot)).collect(), p.scale.to_bits(), p.tries))
}

/// Many charts of few shapes (the masks repeat) behind some large ones, at atlas sizes from roomy to hopeless: the
/// scale search ends on the first try, after failed tries, in the shrink loop, or with no fit at all.
#[test]
fn int313_pack_equals_the_serial_reference() {
    for (large, small) in [(0usize, 300usize), (12, 500), (3, 1500)] {
        let mut charts: Vec<PackChart> = (0..large).map(|i| tri(3.0 + 0.3 * (i % 5) as f64, 2.0 + 0.2 * (i % 3) as f64)).collect();
        charts.extend((0..small).map(|i| tri(0.3 + 0.1 * (i % 2) as f64, 0.3 + 0.05 * (i % 3) as f64)));
        for size in [64usize, 128, 192, 256] {
            for margin in [1usize, 4] {
                let pp = PackParams::default();
                let want = key(&pack::pack_serial(&charts, size, margin, &pp));
                for n in [1usize, 4] {
                    let got = key(&pool(n, || pack::pack(&charts, size, margin, &pp)));
                    assert_eq!(got, want, "large {large} small {small} size {size} margin {margin} threads {n}");
                }
            }
        }
    }
}

/// Bit-run scan steps of the search, for `n` equal charts on a 1-thread pool (the counter is per thread).
fn scans_for(n: usize, size: usize) -> usize {
    let charts: Vec<PackChart> = (0..n).map(|_| tri(1.0, 1.0)).collect();
    pool(1, || {
        pack::PACK_TEST_SCANS.with(|c| c.set(0));
        pack::pack(&charts, size, 4, &PackParams::default());
        pack::PACK_TEST_SCANS.with(|c| c.get())
    })
}

/// The bench: 4000 equal charts in a 1024 px atlas (margin 4). Without the remembered first fit every chart scans from row 0:
/// 151.2 M scan steps before FYM-INT313, 2.27 M with it; the bound is more than five times the latter.
#[test]
fn int313_pack_many_equal_charts_does_not_rescan_the_atlas() {
    let scans = scans_for(4000, 1024);
    eprintln!("int313 scan steps: {scans}");
    assert!(scans >= 4000, "the counter missed the search: {scans}");
    assert!(scans < INT313_SCAN_BOUND, "{scans} scan steps for 4000 equal charts");
}

const INT313_SCAN_BOUND: usize = 15_000_000;

/// `n` thin parallel diagonal triangles: every bounding box spans the unit square, so every pair shares every cell.
/// Triangle `i` and `i + 1` overlap when `i % 7 == 0`. Coordinates are on the 2^-24 grid.
fn slivers(n: usize) -> Vec<[[f64; 2]; 3]> {
    let g = |v: f64| (v * 16777216.0).floor() / 16777216.0;
    (0..n)
        .map(|i| {
            let o = 0.4 * i as f64 / n as f64;
            let w = 0.4 / n as f64 * if i % 7 == 0 { 1.5 } else { 0.5 };
            [[g(o), 0.0], [g(o + w), 0.0], [g(o + 0.5), 1.0]]
        })
        .collect()
}

#[test]
fn int313_overlap_checks_equal_all_pairs() {
    let mut tris = slivers(150);
    // small triangles scattered over the slivers, one flipped, one degenerate
    for i in 0..200 {
        let (x, y) = ((i * 37 % 200) as f64 / 256.0, (i * 91 % 200) as f64 / 256.0);
        let d = 1.0 / (64u32 << (i % 3)) as f64;
        tris.push(if i == 7 { [[x, y], [x, y + d], [x + d, y]] } else { [[x, y], [x + d, y], [x, y + d]] });
    }
    tris.push([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]]);
    type Check<'a> = &'a dyn Fn(&[[[f64; 2]; 3]]) -> Vec<usize>;
    let alone = |f: Check| -> Vec<usize> {
        // oracle: every pair on its own (two triangles have one pair)
        let mut hit = vec![false; tris.len()];
        for i in 0..tris.len() {
            for j in i + 1..tris.len() {
                if !f(&[tris[i], tris[j]]).is_empty() {
                    hit[i] = true;
                    hit[j] = true;
                }
            }
        }
        (0..tris.len()).filter(|&i| hit[i]).collect()
    };
    let want = alone(&|t| check::overlaps(t, 1e-9));
    assert!(want.len() > 10 && want.len() < tris.len(), "{}", want.len());
    assert_eq!(check::overlaps(&tris, 1e-9), want);
    let want = alone(&|t| check::overlaps_exact_grid(t));
    assert_eq!(check::overlaps_exact_grid(&tris), want);
}

/// The bench: 200 slivers that share up to 225 cells. Before FYM-INT313 a check listed 2.11 M pairs (one per shared
/// cell) and sorted them; the 19900 distinct pairs are the work there is.
#[test]
fn int313_overlap_checks_take_a_pair_once() {
    let tris = slivers(200);
    for exact in [false, true] {
        check::PAIR_TESTS.with(|c| c.set(0));
        let hit = if exact { check::overlaps_exact_grid(&tris) } else { check::overlaps(&tris, 1e-9) };
        let tests = check::PAIR_TESTS.with(|c| c.get());
        assert!(!hit.is_empty());
        assert!(tests > 0 && tests <= 199 * 100, "exact {exact}: {tests} pair tests for 19900 pairs");
    }
}
