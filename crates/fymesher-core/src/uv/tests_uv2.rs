//! FYM-UV2 tests: border straightening, Linf bound, packing.
use super::tests::{assert_guarantees, cylinder, torus};
use super::*;
use crate::primitives;

/// Length of the border between charts (edges whose two faces lie in different charts).
fn border_len(t: &Topo, chart_of: &[u32]) -> f64 {
    let mut l = 0.0;
    for f in 0..t.n_faces() {
        for k in 0..3 {
            let g = t.adj[f][k];
            if g != NONE && (f as u32) < g && chart_of[f] != chart_of[g as usize] {
                l += t.elen[f][k];
            }
        }
    }
    l
}

fn wavy_two_charts(n: u32) -> (TriMesh, Vec<Vec<u32>>) {
    let m = primitives::grid(n);
    let t = Topo::build(&m);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for f in 0..m.n_faces() as u32 {
        let c = t.centroid[f as usize];
        if c[1] < 0.5 + 0.15 * (std::f64::consts::TAU * 1.5 * c[0]).sin() {
            a.push(f);
        } else {
            b.push(f);
        }
    }
    (m, vec![a, b])
}

#[test]
fn uv2_reroute_straightens_a_wavy_border_and_keeps_a_partition() {
    let (m, mut ch) = wavy_two_charts(16);
    let t = Topo::build(&m);
    let mut inset = vec![false; m.n_faces()];
    assert!(ch.iter().all(|c| charts::is_disk(&t, c, &mut inset)), "fixture: two disks");
    let chart_of = |ch: &Vec<Vec<u32>>| {
        let mut co = vec![NONE; m.n_faces()];
        for (c, fs) in ch.iter().enumerate() {
            for &f in fs {
                assert_eq!(co[f as usize], NONE, "face {f} in two charts");
                co[f as usize] = c as u32;
            }
        }
        assert!(co.iter().all(|&c| c != NONE), "a face lost its chart");
        co
    };
    let before = border_len(&t, &chart_of(&ch));
    let p = BorderParams { reroute: true, band_rings: 6, ..Default::default() };
    let n = borders::straighten(&t, &mut ch, &p, 40.0, &mut (), &|_, _, _, _, _| Some(()), &mut |_, _, _, _| {});
    let co = chart_of(&ch);
    let after = border_len(&t, &co);
    assert!(n >= 1, "nothing re-routed");
    assert!(ch.iter().all(|c| !c.is_empty() && charts::is_disk(&t, c, &mut inset)), "a part is not a disk");
    assert!(after < 0.8 * before, "border {before} -> {after}");
    // corner to corner across a unit square: at most one grid step longer than the straight line
    assert!(after <= 1.0 + 1.0 / 16.0 + 1e-9, "border {after} is not near-straight");
    // sizes: every face is in exactly one of the two charts
    assert_eq!(ch[0].len() + ch[1].len(), m.n_faces());
}

#[test]
fn uv2_reroute_refused_when_the_caller_refuses() {
    let (m, mut ch) = wavy_two_charts(16);
    let t = Topo::build(&m);
    let orig = ch.clone();
    let p = BorderParams { reroute: true, band_rings: 6, ..Default::default() };
    let n = borders::straighten(&t, &mut ch, &p, 40.0, &mut (), &|_, _, _, _, _| None::<()>, &mut |_, _, _, _| {});
    assert_eq!(n, 0);
    assert_eq!(ch, orig);
}

fn uv2_params() -> UvParams {
    UvParams { border: BorderParams { reroute: true, merge_straightness_weight: 1.0, ..Default::default() }, ..Default::default() }
}

#[test]
fn uv2_reroute_guarantees_on_primitives() {
    for m in [primitives::cube(), primitives::icosphere(1.0, 3), cylinder(32, 6), torus(40, 16)] {
        let o = unwrap(&m, &uv2_params()).unwrap();
        assert_guarantees(&m, &o);
    }
}

#[test]
fn uv2_deterministic_across_thread_counts() {
    let m = torus(48, 20);
    let p = uv2_params();
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| unwrap(&m, &p).unwrap())
    };
    let (a, b, c) = (run(1), run(4), run(16));
    let bits = |o: &UvOut| o.uv.iter().map(|q| [q[0].to_bits(), q[1].to_bits()]).collect::<Vec<_>>();
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(bits(&a), bits(&c));
}

#[test]
fn uv2_params_validate() {
    let bad = |b: BorderParams| UvParams { border: b, ..Default::default() }.validate().is_err();
    assert!(bad(BorderParams { band_rings: 65, ..Default::default() }));
    assert!(bad(BorderParams { feature_weight: f64::NAN, ..Default::default() }));
    assert!(bad(BorderParams { merge_straightness_weight: -1.0, ..Default::default() }));
    let j: UvParams = serde_json::from_str(r#"{"border":{"reroute":true}}"#).unwrap();
    assert!(j.border.reroute && j.border.band_rings == 3);
}

/// Worst Sander Linf over the charts of an output, recomputed from the written UVs (per chart, area-normalised).
fn output_linf(m: &TriMesh, o: &UvOut) -> f64 {
    let t = Topo::build(m);
    let mut worst = 1.0f64;
    for c in 0..o.report.charts as u32 {
        let faces: Vec<u32> = (0..m.n_faces() as u32).filter(|&f| o.chart_of_face[f as usize] == c).collect();
        let cm = param::ChartMesh::new(&t, &faces);
        let mut uv = vec![[0.0f64; 2]; cm.nv()];
        for (k, &f) in faces.iter().enumerate() {
            for j in 0..3 {
                let q = o.uv[3 * f as usize + j];
                uv[cm.tris[k][j] as usize] = [q[0] as f64, q[1] as f64];
            }
        }
        worst = worst.max(param::stretch(&cm, &uv).1);
    }
    worst
}

#[test]
fn uv2_linf_bound_is_enforced() {
    for m in [primitives::icosphere(1.0, 3), torus(40, 16), cylinder(32, 6)] {
        let free = unwrap(&m, &UvParams { max_stretch: 2.0, merge_stretch: 2.0, max_stretch_linf: 0.0, ..Default::default() }).unwrap();
        let lim = 1.25;
        let p = UvParams { max_stretch: 2.0, merge_stretch: 2.0, max_stretch_linf: lim, ..Default::default() };
        let o = unwrap(&m, &p).unwrap();
        assert_guarantees(&m, &o);
        assert!(o.report.stretch_linf <= lim, "report {:?}", o.report);
        // recomputed from the f32 output (snapping moves it by far less than 1e-3)
        let w = output_linf(&m, &o);
        assert!(w <= lim + 1e-3, "output Linf {w} > {lim}");
        if free.report.stretch_linf > lim {
            assert!(o.report.charts >= free.report.charts, "the bound cost no split?");
        }
    }
    assert!(UvParams { max_stretch_linf: 0.5, ..Default::default() }.validate().is_err());
    assert!(UvParams { max_stretch_linf: 0.0, ..Default::default() }.validate().is_ok());
}

#[test]
fn uv2_linf_fixture_needs_the_bound() {
    // the fixture must break the bound without it, or the test above proves nothing
    let m = primitives::icosphere(1.0, 3);
    let free = unwrap(&m, &UvParams { max_stretch: 2.0, merge_stretch: 2.0, max_stretch_linf: 0.0, ..Default::default() }).unwrap();
    assert!(free.report.stretch_linf > 1.25, "{:?}", free.report);
}

#[test]
fn uv2_pack_four_rotations_and_height_order_keep_guarantees() {
    // many charts (Linf bound 1.02 splits curved surfaces into small pieces) packed with every new option
    for m in [primitives::icosphere(1.0, 3), torus(40, 16)] {
        for (rot, by_h) in [(4u8, false), (2, true), (4, true)] {
            let p = UvParams { max_stretch_linf: 1.02, pack: PackParams { rotations: rot, order_by_height: by_h }, ..Default::default() };
            let o = unwrap(&m, &p).unwrap();
            assert_guarantees(&m, &o);
            assert!(o.report.charts > 4, "{:?}", o.report);
        }
    }
    assert!(UvParams { pack: PackParams { rotations: 3, ..Default::default() }, ..Default::default() }.validate().is_err());
}

#[test]
fn uv2_pack_turn_is_a_rotation() {
    // every quarter turn keeps the orientation (no mirrored chart) and the min corner at the origin
    let c = pack::PackChart { tris: vec![[[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]]], ext: [2.0, 1.0] };
    for rot in 0..4u8 {
        let q: Vec<(f64, f64)> = c.tris[0].iter().map(|&p| pack::turn(&c, p, rot)).collect();
        let a = (q[1].0 - q[0].0) * (q[2].1 - q[0].1) - (q[2].0 - q[0].0) * (q[1].1 - q[0].1);
        assert!(a > 0.0, "rot {rot} mirrors");
        assert!(q.iter().all(|p| p.0 >= 0.0 && p.1 >= 0.0), "rot {rot} leaves the quadrant");
    }
}

#[test]
fn uv2v_pinched_closed_sphere_is_not_a_disk() {
    // A closed icosphere (chi = 2) with its north and south poles welded to one non-manifold vertex has
    // V' = V - 1, so chi' = 1 and open-fan count s = 0 at every vertex, yet 0 boundary edges (not a disk).
    let mut m = primitives::icosphere(1.0, 1);
    let north = (0..m.positions.len())
        .max_by(|&a, &b| m.positions[a][2].total_cmp(&m.positions[b][2]))
        .unwrap();
    let south = (0..m.positions.len())
        .min_by(|&a, &b| m.positions[a][2].total_cmp(&m.positions[b][2]))
        .unwrap();
    m.positions[north] = [0.0, 0.0, 0.0];
    m.positions[south] = [0.0, 0.0, 0.0];
    let t = Topo::build(&m);
    let all: Vec<u32> = (0..m.n_faces() as u32).collect();
    let mut inset = vec![false; m.n_faces()];
    assert!(!charts::is_disk(&t, &all, &mut inset), "pinched closed sphere has no boundary and cannot be a disk");
    let disks = charts::make_disks(&t, vec![all]);
    assert!(disks.len() >= 2 && disks.iter().all(|d| d.len() == 1 || charts::is_disk(&t, d, &mut inset)));
}

#[test]
fn uv2v_pack_many_small_charts_behind_large_charts_prunes_rows() {
    // 24 larger triangles followed by 400 small triangles: earlier rows retain single-row gaps at triangle tips,
    // which caused O(N^2) column scans in pack_at (and a 900 s timeout on 20,000 disconnected triangles).
    let mut charts = Vec::with_capacity(424);
    for i in 0..24 {
        let w = 1.0 + 0.02 * (i % 5) as f64;
        let h = 0.9 + 0.03 * (i % 4) as f64;
        charts.push(pack::PackChart { tris: vec![[[0.0, 0.0], [w, 0.0], [0.0, h]]], ext: [w, h] });
    }
    for i in 0..400 {
        let w = 0.14 + 0.01 * (i % 3) as f64;
        let h = 0.12 + 0.01 * (i % 5) as f64;
        charts.push(pack::PackChart { tris: vec![[[0.0, 0.0], [w, 0.0], [0.0, h]]], ext: [w, h] });
    }
    // FYM-UV8: the rotations are searched in parallel; the per-thread counter sees every call on a 1-thread pool
    // (the serial path), counted on that pool's own thread
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("pool");
    let (packed, calls) = pool.install(|| {
        pack::PACK_TEST_CALLS.with(|c| c.set(0));
        let packed = pack::pack(&charts, 1024, 4, &PackParams { rotations: 4, order_by_height: false }).expect("fits");
        (packed, pack::PACK_TEST_CALLS.with(|c| c.get()))
    });
    assert_eq!(packed.places.len(), charts.len());
    // Every chart needs a narrow-phase test; fewer means the counter missed the searching threads and the bound below is vacuous.
    assert!(calls >= charts.len(), "counter saw only {calls} collision tests on {} charts", charts.len());
    assert!(
        calls < 1_000_000,
        "packer made {calls} narrow-phase collision tests on 424 charts (unpatched: 57.5M; expected multi-row band pruning < 1M)"
    );
}

#[test]
fn uv2v_pack_collision_checked_at_every_rotation() {
    // Asymmetric charts where rotations 0, 1, 2, 3 have distinct shapes and compete on (bottom, y, x):
    // skipping collision testing at any single rotation (e.g. rot == 3) causes overlapping atlas triangles.
    let mut charts = Vec::new();
    for i in 0..18 {
        let w = 2.4 - 0.05 * (i % 4) as f64;
        let h = 1.7 - 0.04 * (i % 3) as f64;
        // L-shaped 2-triangle chart so 0 / 90 / 180 / 270 have distinct occupied footprints
        let tris = vec![
            [[0.0, 0.0], [w, 0.0], [0.35 * w, 0.35 * h]],
            [[0.0, 0.0], [0.35 * w, 0.35 * h], [0.0, h]],
        ];
        charts.push(pack::PackChart { tris, ext: [w, h] });
    }
    let size = 256usize;
    let margin = 4usize;
    let packed = pack::pack(&charts, size, margin, &PackParams { rotations: 4, order_by_height: false }).expect("fits");
    let mut all_tris: Vec<[P2; 3]> = Vec::new();
    for (ci, c) in charts.iter().enumerate() {
        for t in &c.tris {
            all_tris.push(t.map(|p| pack::to_atlas(c, p, &packed.places[ci], packed.scale, margin, size)));
        }
    }
    assert!(check::overlaps(&all_tris, 1e-9).is_empty(), "packed charts overlap at one of the 4 rotations");
}

#[test]
fn uv2_pack_of_point_charts_that_overflow_the_atlas_is_none() {
    // zero-extent charts: no scale can shrink their margin-padded boxes, so a stack taller than `size` is "no fit"
    let chart = || pack::PackChart { tris: vec![[[0.0, 0.0]; 3]], ext: [0.0, 0.0] };
    let pp = PackParams::default();
    let one = pack::pack(&[chart()], 16, 2, &pp).expect("one point chart fits");
    assert_eq!((one.places.len(), one.tries), (1, 1));
    let many: Vec<_> = (0..100).map(|_| chart()).collect();
    assert!(pack::pack(&many, 16, 2, &pp).is_none());
}
