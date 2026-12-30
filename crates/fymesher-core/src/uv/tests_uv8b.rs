//! FYM-UV8b tests: the wrap arm and the default arm of `wrap.cap_default` run side by side (`rayon::join`); a 1-thread
//! pool runs them one after the other (the serial oracle), every other thread count must give the same bytes, on a
//! model where the wrap is kept and on one where the default is kept.
use super::tests::cylinder;
use super::tests_uv7::{noisy_sphere_with_handles, truncated_cube, uv6};
use super::*;

fn pool<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("pool").install(f)
}

fn wrap_capped() -> UvParams {
    let mut p = UvParams::default();
    p.wrap.on = true;
    assert!(p.wrap.cap_default, "the default of wrap.cap_default is on");
    p
}

fn same_for_every_thread_count(m: &TriMesh, p: &UvParams) -> UvOut {
    let run = |n: usize| pool(n, || unwrap(m, p).expect("unwrap"));
    let one = run(1);
    for n in [2, 3, 4, 8] {
        let o = run(n);
        assert_eq!(one.uv, o.uv, "{n} threads: uv");
        assert_eq!(one.chart_of_face, o.chart_of_face, "{n} threads: charts");
        assert_eq!(one.report, o.report, "{n} threads: report");
    }
    one
}

#[test]
fn uv8b_cap_default_joined_arms_same_for_every_thread_count() {
    // the wrap is kept (fewer charts than the default)
    let o = same_for_every_thread_count(&cylinder(32, 8), &wrap_capped());
    let w = o.report.wrap.clone().expect("wrap report");
    assert!(!w.kept_default && w.default_charts > 0, "{w:?}");
    // the default is kept (the raw wrap has more charts)
    let mut p = uv6(wrap_capped());
    p.wrap.cap_default = true;
    p.wrap.feature_deg = 45.0;
    p.wrap.feature_lo_deg = 45.0;
    let o = same_for_every_thread_count(&truncated_cube(0.4), &p);
    assert!(o.report.wrap.clone().expect("wrap report").kept_default, "{:?}", o.report.wrap);
    // a scan-like model with both arms busy (segmentation, re-route, split tree)
    same_for_every_thread_count(&noisy_sphere_with_handles(4), &wrap_capped());
}

#[test]
fn uv8b_lscm_pinned_reproduces_a_planar_map_from_its_pins() {
    // a flat grid: its own (x, y) is a conformal map; pin every vertex with x <= 0.5 at it, solve the rest
    let m = crate::primitives::grid(8);
    let t = super::topo::Topo::build(&m);
    let faces: Vec<u32> = (0..m.n_faces() as u32).collect();
    let cm = param::ChartMesh::new(&t, &faces);
    let truth: Vec<param::P2> = cm.verts.iter().map(|&v| [t.pos[v as usize][0], t.pos[v as usize][1]]).collect();
    let pins: Vec<Option<param::P2>> = truth.iter().map(|q| (q[0] <= 0.5).then_some(*q)).collect();
    let free = pins.iter().filter(|q| q.is_none()).count();
    assert!(free > 20, "fixture: {free} free vertices");
    let uv = param::lscm_pinned(&cm, &pins).expect("solvable");
    for (i, (a, b)) in uv.iter().zip(&truth).enumerate() {
        assert!((a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6, "vertex {i}: {a:?} vs {b:?}");
    }
    // nothing pinned / nothing free: no answer
    assert!(param::lscm_pinned(&cm, &vec![None; cm.nv()]).is_none());
    assert!(param::lscm_pinned(&cm, &truth.iter().map(|q| Some(*q)).collect::<Vec<_>>()).is_none());
}

#[test]
fn uv8b_final_band_valid_bounded_and_same_for_every_thread_count() {
    let m = noisy_sphere_with_handles(0);
    let mut p = UvParams::default();
    p.border.final_band = true;
    let o = same_for_every_thread_count(&m, &p);
    super::tests_uv6::assert_exact(&m, &o, "final_band");
    assert!(o.report.stretch_l2 <= p.max_stretch, "{:?}", o.report);
    let d = unwrap(&m, &UvParams::default()).expect("unwrap");
    // the band pass re-routes too (it is not a no-op) and never adds charts
    assert!(o.report.reroutes > 0 && o.report.charts <= d.report.charts, "band {:?} vs default {:?}", o.report, d.report);
}

#[test]
fn uv8b_final_band_resolve_is_a_filter_before_the_full_test() {
    let m = noisy_sphere_with_handles(0);
    let mut p = UvParams::default();
    p.border.final_band = true;
    p.border.final_band_resolve = true;
    let o = same_for_every_thread_count(&m, &p);
    super::tests_uv6::assert_exact(&m, &o, "final_band_resolve");
    let d = unwrap(&m, &UvParams::default()).expect("unwrap");
    // the filter only removes re-routes the full test would judge; the kept ones pass the full test as before
    assert!(o.report.reroutes > 0 && o.report.reroutes <= d.report.reroutes + d.report.reroutes / 4, "{:?} vs {:?}", o.report, d.report);
    assert!(o.report.stretch_l2 <= p.max_stretch, "{:?}", o.report);
}
