//! FYM-UV8 tests: the parallel border re-route (speculative windows, applied in the serial pair order), the parallel
//! rotation search of the packer and the parallel wrap split tree give the same result for every thread count (the
//! 1-thread pool runs the serial path, which is the pre-UV8 loop).
use super::borders::{self, BorderParams};
use super::charts::{self, SegParams};
use super::tests_uv7::{noisy_sphere_with_handles, uv6};
use super::topo::Topo;
use super::*;

fn pool<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("pool").install(f)
}

/// The segmentation of the noisy sphere into many small disk charts (many shared borders, many pairs per chart).
fn many_charts(t: &Topo) -> Vec<Vec<u32>> {
    let sp = SegParams { max_normal_deg: 12.0, ..Default::default() };
    charts::make_disks(t, charts::segment(t, &sp))
}

#[test]
fn uv8_reroute_same_for_every_thread_count_with_conflicting_pairs() {
    let m = noisy_sphere_with_handles(0);
    let t = Topo::build(&m);
    let base = many_charts(&t);
    assert!(base.len() >= 40, "fixture: {} charts", base.len());
    let p = BorderParams { reroute: true, ..Default::default() };
    // acceptance reads only the two charts (their ids and new sizes) and the per-chart state it keeps (how often each
    // chart was re-routed): pairs of one window conflict through that state as through the face sets
    let accept = |st: &Vec<u32>, a: u32, na: &[u32], b: u32, nb: &[u32]| -> Option<(u32, u32)> {
        let h = (a.wrapping_mul(2654435761) ^ b.wrapping_mul(40503) ^ (na.len() as u32).wrapping_mul(97) ^ (nb.len() as u32) ^ st[a as usize] ^ (st[b as usize] << 3)) % 5;
        (h != 0).then_some((st[a as usize] + 1, st[b as usize] + 1))
    };
    let run = |n: usize| {
        pool(n, || {
            let mut ch = base.clone();
            let mut st = vec![0u32; ch.len()];
            let k = borders::straighten(&t, &mut ch, &p, 40.0, &mut st, &accept, &mut |st, a, b, (x, y)| {
                st[a as usize] = x;
                st[b as usize] = y;
            });
            (k, ch, st)
        })
    };
    let one = run(1);
    assert!(one.0 >= 20, "only {} re-routes: the fixture does not exercise conflicting windows", one.0);
    for n in [2, 3, 4, 8] {
        assert_eq!(one, run(n), "{n} threads");
    }
}

#[test]
fn uv8_default_unwrap_byte_identical_across_threads() {
    let m = noisy_sphere_with_handles(0);
    let run = |n: usize| pool(n, || unwrap(&m, &UvParams::default()).expect("unwrap"));
    let one = run(1);
    assert!(one.report.reroutes > 0 && one.report.charts > 1, "{:?}", one.report);
    for n in [3, 4, 8] {
        let o = run(n);
        assert_eq!(one.uv, o.uv, "{n} threads: uv");
        assert_eq!(one.chart_of_face, o.chart_of_face, "{n} threads: charts");
        assert_eq!(one.report, o.report, "{n} threads: report");
    }
}

#[test]
fn uv8_wrap_split_tree_byte_identical_across_threads() {
    // a stretch bound the whole sphere cannot meet: the region is split (depth-first, up to split_depth)
    let m = noisy_sphere_with_handles(2);
    let mut p = uv6(UvParams::default());
    p.wrap.on = true;
    p.wrap.max_cuts = 2;
    p.wrap.max_stretch = 1.02;
    let run = |n: usize| pool(n, || unwrap(&m, &p).expect("unwrap"));
    let one = run(1);
    let w = one.report.wrap.clone().expect("wrap report");
    assert!(w.splits > 0, "fixture does not split: {w:?}");
    for n in [2, 4, 8] {
        let o = run(n);
        assert_eq!(one.uv, o.uv, "{n} threads: uv");
        assert_eq!(one.report, o.report, "{n} threads: report");
    }
}
