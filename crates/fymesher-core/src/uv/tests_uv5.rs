//! FYM-UV5 tests: the unwrapper's guarantee (0 flipped, 0 overlapping, every UV in [0, 1]) on the fire-truck class
//! (zero-area triangles from collinear T-junction fans: crates/fymesher-core/tests/data/uv5_tj_s*.obj, made by
//! scripts/uv/gen_tjunction.py), at any scale and position, default and with the opt-in switches.
use super::*;

fn fixture(seed: u32) -> TriMesh {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/data/uv5_tj_s{seed}.obj"));
    crate::attrs::load_attrs(&p).expect("fixture").0
}

fn transformed(m: &TriMesh, s: f64, d: f64) -> TriMesh {
    TriMesh::new(m.positions.iter().map(|p| p.map(|x| x * s + d)).collect(), m.triangles.clone())
}

/// The guarantee on the written values, exactly: the UVs are on the 2^-24 grid in [0, 1], so `check::signed` has no
/// rounding error and a flip is any negative area (no tolerance); interiors of two triangles never meet.
fn assert_exact(m: &TriMesh, o: &UvOut, what: &str) {
    assert_eq!(o.uv.len(), 3 * m.n_faces(), "{what}");
    const G: f64 = (1u64 << 24) as f64;
    for q in &o.uv {
        for x in q {
            assert!((0.0..=1.0).contains(x), "{what}: uv {x} outside [0, 1]");
            assert_eq!((*x as f64 * G).fract(), 0.0, "{what}: uv {x} off the 2^-24 grid");
        }
    }
    let tris: Vec<[P2; 3]> = (0..m.n_faces()).map(|f| std::array::from_fn(|c| [o.uv[3 * f + c][0] as f64, o.uv[3 * f + c][1] as f64])).collect();
    let neg: Vec<(usize, f64)> = tris.iter().enumerate().filter(|(_, t)| check::signed(t) < 0.0).map(|(i, t)| (i, check::signed(t))).collect();
    assert!(neg.is_empty(), "{what}: flipped (exact) {neg:?}");
    assert_eq!(check::overlaps(&tris, 1e-9), Vec::<usize>::new(), "{what}: overlapping");
    assert_eq!(check::overlaps_exact_grid(&tris), Vec::<usize>::new(), "{what}: overlapping (exact)");
    assert_eq!(
        (o.report.flipped, o.report.overlapping, o.report.out_of_bounds),
        (0, 0, 0),
        "{what}: written-atlas report counts must be 0/0/0: {:?}",
        o.report
    );
}

#[test]
fn uv5_tjunction_fixtures_keep_the_exact_guarantee() {
    // s10, s15: exit 2 before FYM-UV5 ("guarantee failed after repair rounds"); s13, s20: written areas of -k 2^-48
    for seed in [10, 15, 13, 20] {
        let m = fixture(seed);
        let o = unwrap(&m, &UvParams::default()).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert_exact(&m, &o, &format!("seed {seed}"));
        // FYM-STR3: the 2^k scale invariance reuses this base result (it used to be its own test that unwrapped seeds 13 and
        // 15 again). No absolute tolerance anywhere in the unwrapper: a 2^k scale changes no rounding, so the bits are the same.
        if seed == 13 {
            for k in [-7i32, 10] {
                let b = unwrap(&transformed(&m, 2f64.powi(k), 0.0), &UvParams::default()).unwrap_or_else(|e| panic!("seed 13 2^{k}: {e}"));
                assert_eq!(o.uv, b.uv, "seed 13 2^{k}");
                assert_eq!(o.chart_of_face, b.chart_of_face, "seed 13 2^{k}");
                assert_eq!(o.report.texels_per_unit, b.report.texels_per_unit * 2f64.powi(k), "seed 13 2^{k}");
            }
        }
    }
}

#[test]
fn uv5_tjunction_fixtures_keep_the_guarantee_with_every_switch() {
    let mut quad = UvParams::default();
    quad.quad.on = true;
    let mut dev = UvParams::default();
    dev.dev.on = true;
    let mut up = UvParams::default();
    up.orient.upright = true;
    let mut st = UvParams::default();
    st.stack.symmetric = true;
    for (name, p) in [("quad", &quad), ("dev", &dev), ("upright", &up), ("stack", &st)] {
        // FYM-STR3: one seed per failure class (s10/s15 fallback split, s13/s20 -k 2^-48 snap rounding); the default
        // path above runs all four
        for seed in [10, 13] {
            let m = fixture(seed);
            let o = unwrap(&m, p).unwrap_or_else(|e| panic!("{name} seed {seed}: {e}"));
            assert_exact(&m, &o, &format!("{name} seed {seed}"));
        }
    }
}

#[test]
fn uv5_scaled_and_translated_copies_keep_the_guarantee() {
    for seed in [15, 13] {
        let m = fixture(seed);
        // FYM-STR3: two combined extremes (sub-scale + large negative shift, non-dyadic scale + shift) instead of five
        // single transforms; the 2^k scale cases live in the exact-guarantee test
        for (s, d) in [(1e-3, -1e4), (0.3, 7.0)] {
            let mm = transformed(&m, s, d);
            let o = unwrap(&mm, &UvParams::default()).unwrap_or_else(|e| panic!("seed {seed} x{s} +{d}: {e}"));
            assert_exact(&mm, &o, &format!("seed {seed} x{s} +{d}"));
        }
    }
}

#[test]
fn uv5_fallback_is_reported_and_absent_when_unused() {
    let m = fixture(10);
    let o = unwrap(&m, &UvParams::default()).expect("seed 10");
    assert!(o.report.guarantee_fallback_faces > 0 && o.report.guarantee_fallback_rounds > 0, "{:?}", o.report);
    let j = serde_json::to_value(&o.report).unwrap();
    assert_eq!(j["guarantee_fallback_faces"].as_u64(), Some(o.report.guarantee_fallback_faces as u64));
    // a clean input never enters the fallback: no new keys in its report
    let c = unwrap(&crate::primitives::grid(8), &UvParams::default()).expect("grid");
    let j = serde_json::to_value(&c.report).unwrap();
    assert!(j.get("guarantee_fallback_faces").is_none() && j.get("guarantee_fallback_rounds").is_none(), "{j}");
}

#[test]
fn uv5_axis_single_triangles_never_flip_when_snapped() {
    // the fallback's invariant: a single triangle laid out by `param::single` (one edge on the U axis, apex above)
    // and placed by the atlas map without rotation keeps a written area >= 0 for any scale, offset and quarter turn,
    // also when it is a sliver (rotated by its minimum-area rectangle, the same triangles do flip: see the s10 case)
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for i in 0..4000 {
        let a = [rnd(), rnd(), rnd()];
        let b = [rnd(), rnd(), rnd()];
        // apex near the line a-b (sliver) or exactly on it
        let t = rnd();
        let h = if i % 3 == 0 { 0.0 } else { 1e-9 * rnd() };
        let c = [a[0] + t * (b[0] - a[0]) + h, a[1] + t * (b[1] - a[1]) - h, a[2] + t * (b[2] - a[2])];
        let m = TriMesh::new(vec![a, b, c], vec![[0, 1, 2]]);
        let tp = Topo::build(&m);
        let cm = ChartMesh::new(&tp, &[0]);
        let uv = param::single(&cm);
        let x0 = uv.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min);
        let y0 = uv.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min);
        let r: Vec<P2> = uv.iter().map(|q| [q[0] - x0, q[1] - y0]).collect();
        let ext = [r.iter().map(|q| q[0]).fold(0.0, f64::max), r.iter().map(|q| q[1]).fold(0.0, f64::max)];
        let pc = pack::PackChart { tris: vec![cm.tris[0].map(|v| r[v as usize])], ext };
        for rot in 0..4u8 {
            let pl = pack::Place { x: (rnd() * 900.0) as usize, y: (rnd() * 900.0) as usize, rot };
            let s = 0.01 + 80.0 * rnd();
            let w: [P2; 3] = std::array::from_fn(|k| {
                let q = pack::to_atlas(&pc, pc.tris[0][k], &pl, s, 4, 1024);
                [snap(q[0]) as f64, snap(q[1]) as f64]
            });
            assert!(check::signed(&w) >= 0.0, "case {i} rot {rot}: {}", check::signed(&w));
        }
    }
}

#[test]
fn uv5_exact_grid_overlap_counts_a_sub_grid_penetration() {
    // the two written triangles of Poly Haven drill-press 01 (main's default output) that the exact checker of lane
    // FYM-UV4 flags: a corner of the second lies 0.0145 grid steps (8.7e-10) inside the first, under `overlaps`' eps
    let g = |x: i64, y: i64| [x as f64 / (1u64 << 24) as f64, y as f64 / (1u64 << 24) as f64];
    let f = [g(9625356, 3177262), g(9558855, 3196142), g(9606315, 3155193)];
    let h = [g(9558855, 3196142), g(9524765, 3142764), g(9565714, 3190224)];
    assert!(check::signed(&f) > 0.0 && check::signed(&h) > 0.0);
    assert_eq!(check::overlaps(&[f, h], 1e-9), Vec::<usize>::new(), "the eps check lets it pass");
    assert_eq!(check::overlaps_exact_grid(&[f, h]), vec![0, 1]);
    // edge neighbours, corner neighbours and far triangles do not overlap; a copy and a contained triangle do
    let a = [g(0, 0), g(64, 0), g(0, 64)];
    let b = [g(64, 0), g(64, 64), g(0, 64)];
    let c = [g(64, 64), g(128, 64), g(64, 128)];
    let inner = [g(4, 4), g(20, 4), g(4, 20)];
    assert_eq!(check::overlaps_exact_grid(&[a, b, c]), Vec::<usize>::new());
    assert_eq!(check::overlaps_exact_grid(&[a, a]), vec![0, 1]);
    assert_eq!(check::overlaps_exact_grid(&[a, inner, c]), vec![0, 1]);
    // the same shape one grid step into the neighbour: overlaps
    let b1 = [g(63, 0), g(64, 64), g(0, 64)];
    assert_eq!(check::overlaps_exact_grid(&[a, b1]), vec![0, 1]);
}

#[test]
fn uv5v_exact_grid_overlap_catches_vertex_on_edge_and_flipped_fold() {
    // Defect D3: two positive-area triangles sharing a vertex whose edges enter/exit through boundary vertices
    // while both centroids stay outside the other triangle (37.5% area overlap; missed by UV4/UV5 edge+corner+centroid):
    let g = |x: i64, y: i64| [x as f64 / (1u64 << 24) as f64, y as f64 / (1u64 << 24) as f64];
    let s = [g(100, 100), g(110, 100), g(100, 110)];
    let t = [g(100, 110), g(100, 80), g(104, 100)];
    assert!(check::signed(&s) > 0.0 && check::signed(&t) > 0.0);
    assert_eq!(check::overlaps_exact_grid(&[s, t]), vec![0, 1]);

    // A flipped (negative-UV-area) triangle folding back over a positive-UV-area neighbour must be detected by BOTH
    // `flipped` and `overlaps_exact_grid`:
    let pos_tri = [g(0, 0), g(64, 0), g(0, 64)];
    let folded_neg = [g(0, 0), g(0, 64), g(32, 16)];
    assert_eq!(check::flipped(&[pos_tri, folded_neg], 0.0), vec![1]);
    assert_eq!(check::flipped_oriented(&[pos_tri, folded_neg, folded_neg], 1e-12, &[false, true, false]), vec![2]);
    assert_eq!(check::overlaps_exact_grid(&[pos_tri, folded_neg]), vec![0, 1]);
}

#[test]
fn uv5v_obtuse_fallback_single_keeps_edge01_axis_aligned() {
    // Kills lane mutant M1 (`let axis_singles = false;`): in fallback mode, single-triangle charts laid out by
    // `param::single` (edge 0-1 along U) skip `min_area_rotation` and are only quarter-turned (0/90/180/270) by the
    // packer, so corners 0 and 1 share an identical written U or V coordinate even when the triangle is obtuse at
    // corner 1 (`x2 > x1`, where `min_area_rotation` would rotate onto the slanted longest edge 0-2).
    let mut m = fixture(10);
    let base_v = m.positions.len() as u32;
    m.positions.extend([[0.0, 0.0, 2.0], [0.025, 0.0, 2.0], [0.075, 0.005, 2.0]]);
    let obtuse_face = m.triangles.len();
    m.triangles.push([base_v, base_v + 1, base_v + 2]);

    let o = unwrap(&m, &UvParams::default()).expect("fallback succeeds with obtuse single");
    assert_exact(&m, &o, "obtuse fallback single");
    assert!(o.report.guarantee_fallback_faces > 0 && o.report.guarantee_fallback_rounds >= 1, "{:?}", o.report);
    let c0 = o.uv[3 * obtuse_face];
    let c1 = o.uv[3 * obtuse_face + 1];
    assert_ne!(c0, c1, "obtuse single edge 0-1 must have positive UV span");
    assert!(
        c0[0] == c1[0] || c0[1] == c1[1],
        "fallback single edge 0-1 must stay axis-aligned (c0={c0:?}, c1={c1:?})"
    );
}

#[test]
fn uv5v_fallback_round_bound_and_written_atlas_report_counts() {
    // Defects D1 & D2 + Mutant U2 (fallback bound off by one):
    // 1. `fixture(10)` requires 2 fallback extractions (`fallback_rounds = 1` -> Err; `fallback_rounds = 2` -> Ok,
    //    `repair_rounds == 8`, `guarantee_fallback_rounds == 2`).
    let m10 = fixture(10);
    assert!(
        unwrap_with_repair_limits(&m10, &UvParams::default(), 6, 1).is_err(),
        "seed 10 must require 2 guarantee fallback rounds"
    );
    let o10 = unwrap_with_repair_limits(&m10, &UvParams::default(), 6, 2)
        .expect("2nd allowed fallback round must be packed and checked, not dropped off-by-one");
    assert_exact(&m10, &o10, "seed 10 exact 2 fallback rounds");
    assert_eq!(o10.report.repair_rounds, 8, "{:?}", o10.report);
    assert_eq!(o10.report.guarantee_fallback_rounds, 2, "{:?}", o10.report);
    assert!(o10.report.guarantee_fallback_faces > 0, "{:?}", o10.report);
    assert!(o10.report.flipped_repaired + o10.report.overlapping_repaired > 0, "{:?}", o10.report);
    assert!(o10.report.degenerate_faces > 0, "{:?}", o10.report);

    // 2. When normal split rounds succeed without entering fallback (`fallback_rounds = 0`), both fallback keys stay 0
    //    (no phantom `guarantee_fallback_rounds: 1` when `repair_rounds == repair_limit`).
    let m13 = fixture(13);
    let o13_full = unwrap(&m13, &UvParams::default()).expect("seed 13");
    assert_exact(&m13, &o13_full, "seed 13");
    let needed_splits = o13_full.report.repair_rounds;
    if needed_splits > 0 && o13_full.report.guarantee_fallback_faces == 0 {
        let o13_exact = unwrap_with_repair_limits(&m13, &UvParams::default(), needed_splits, 0)
            .expect("exact split limit without fallback");
        assert_eq!(o13_exact.report.guarantee_fallback_faces, 0);
        assert_eq!(o13_exact.report.guarantee_fallback_rounds, 0);
        let j = serde_json::to_value(&o13_exact.report).unwrap();
        assert!(j.get("guarantee_fallback_rounds").is_none(), "phantom fallback key: {j}");
    }
}

#[test]
fn uv5v_repack_checks_charts_untouched_by_prior_split() {
    // Kills Mutant U1 (skipping exact check on charts untouched by a repair round): combining two T-junction assemblies
    // forces early repair splits in one assembly to re-scale and re-pack untouched charts of the other assembly, whose
    // newly induced snap flips must still be caught and repaired.
    let a = fixture(10);
    let b = transformed(&fixture(15), 1.0, 5.0);
    let mut pos = a.positions.clone();
    let off = pos.len() as u32;
    pos.extend(b.positions);
    let mut tris = a.triangles.clone();
    tris.extend(b.triangles.into_iter().map(|t| t.map(|v| v + off)));
    let m = TriMesh::new(pos, tris);
    let o = unwrap(&m, &UvParams::default()).expect("combined T-junction assemblies");
    assert_exact(&m, &o, "combined s10+s15");
}
