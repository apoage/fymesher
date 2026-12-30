//! FYM-UV6 tests: proper-wrap charts (`wrap.on`): a cylinder is one strip + two caps, a cone is one island with a
//! relief cut, a closed blob ends as a handful of islands inside the bound, seams avoid visible faces, the exact
//! guarantee of FYM-UV5 holds on the T-junction fixtures, and the result does not depend on the thread count.
use super::tests::{cylinder, torus};
use super::*;
use crate::primitives;

fn wrap_on() -> UvParams {
    let mut p = UvParams::default();
    p.wrap.on = true;
    p
}

fn fixture(seed: u32) -> TriMesh {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/data/uv5_tj_s{seed}.obj"));
    crate::attrs::load_attrs(&p).expect("fixture").0
}

/// The guarantee on the written values, exactly (as tests_uv5): on the 2^-24 grid, no negative area, no interior
/// overlap (exact SAT), report counts 0.
pub(super) fn assert_exact(m: &TriMesh, o: &UvOut, what: &str) {
    assert_eq!(o.uv.len(), 3 * m.n_faces(), "{what}");
    const G: f64 = (1u64 << 24) as f64;
    for q in &o.uv {
        for x in q {
            assert!((0.0..=1.0).contains(x), "{what}: uv {x} outside [0, 1]");
            assert_eq!((*x as f64 * G).fract(), 0.0, "{what}: uv {x} off the 2^-24 grid");
        }
    }
    let tris: Vec<[P2; 3]> = (0..m.n_faces()).map(|f| std::array::from_fn(|c| [o.uv[3 * f + c][0] as f64, o.uv[3 * f + c][1] as f64])).collect();
    assert!(tris.iter().all(|t| check::signed(t) >= 0.0), "{what}: flipped");
    assert_eq!(check::overlaps_exact_grid(&tris), Vec::<usize>::new(), "{what}: overlapping (exact)");
    assert_eq!((o.report.flipped, o.report.overlapping, o.report.out_of_bounds), (0, 0, 0), "{what}");
}

/// UV islands of the written atlas: faces joined across an edge whose two corners have the same UVs on both sides.
pub(super) fn islands(m: &TriMesh, o: &UvOut) -> usize {
    let t = Topo::build(m);
    let n = m.n_faces();
    let mut uf: Vec<usize> = (0..n).collect();
    fn find(uf: &mut [usize], mut x: usize) -> usize {
        while uf[x] != x {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        x
    }
    for f in 0..n {
        for k in 0..3 {
            let g = t.adj[f][k];
            if g == NONE {
                continue;
            }
            let g = g as usize;
            let (a, b) = (t.vid[f][k], t.vid[f][(k + 1) % 3]);
            let uv_at = |h: usize, v: u32| (0..3).find(|&c| t.vid[h][c] == v).map(|c| o.uv[3 * h + c]);
            if uv_at(f, a) == uv_at(g, a) && uv_at(f, b) == uv_at(g, b) {
                let (x, y) = (find(&mut uf, f), find(&mut uf, g));
                uf[x.max(y)] = x.min(y);
            }
        }
    }
    (0..n).filter(|&f| find(&mut uf, f) == f).count()
}

/// Lateral surface of a cone (open at the base), apex on +Z, half-angle 30 degrees: developable except at the apex.
fn cone(n: u32, rings: u32) -> TriMesh {
    let h = 1.0 / (30f64.to_radians().tan());
    let mut pos = vec![[0.0, 0.0, h]];
    for r in 1..=rings {
        let rad = r as f64 / rings as f64;
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            pos.push([rad * a.cos(), rad * a.sin(), h * (1.0 - rad)]);
        }
    }
    let id = |r: u32, i: u32| 1 + (r - 1) * n + (i % n);
    let mut tris = Vec::new();
    for i in 0..n {
        tris.push([0, id(1, i), id(1, i + 1)]);
    }
    for r in 1..rings {
        for i in 0..n {
            tris.push([id(r, i), id(r + 1, i), id(r + 1, i + 1)]);
            tris.push([id(r, i), id(r + 1, i + 1), id(r, i + 1)]);
        }
    }
    TriMesh::new(pos, tris)
}

/// A closed organic blob: an icosphere pushed out by smooth bumps and stretched along X.
fn blob() -> TriMesh {
    let s = primitives::icosphere(1.0, 3);
    let pos = s
        .positions
        .iter()
        .map(|p| {
            let k = 1.0 + 0.15 * (3.0 * p[0]).sin() * (2.0 * p[1]).cos() + 0.1 * (4.0 * p[2]).sin();
            [1.6 * p[0] * k, p[1] * k, p[2] * k]
        })
        .collect();
    TriMesh::new(pos, s.triangles.clone())
}

#[test]
fn uv6_cylinder_is_one_strip_and_two_caps() {
    let (n, rings) = (32, 8);
    let m = cylinder(n, rings);
    let o = unwrap(&m, &wrap_on()).unwrap();
    assert_exact(&m, &o, "cylinder");
    let w = o.report.wrap.clone().expect("wrap report");
    assert_eq!((w.regions, w.charts, w.fallback_faces), (3, 3, 0), "{w:?}");
    assert_eq!(o.report.charts, 3, "{:?}", o.report);
    assert_eq!(islands(&m, &o), 3);
    // the tube is opened along one ruling: `rings` edges, nothing else is cut
    assert_eq!(w.cut_edges, rings as usize, "{w:?}");
    assert_eq!(w.exact, 3, "every chart unrolls exactly: {w:?}");
    assert!(o.report.stretch_linf <= 1.0 + 1e-6, "{:?}", o.report);
}

#[test]
fn uv6_cone_is_one_island_with_a_relief_cut() {
    let m = cone(24, 6);
    // a worst-triangle bound of 2 (stricter than the default 3) that the uncut cone breaks at the apex
    let mut p = wrap_on();
    p.wrap.max_stretch_linf = 2.0;
    let o = unwrap(&m, &p).unwrap();
    assert_exact(&m, &o, "cone");
    let w = o.report.wrap.clone().expect("wrap report");
    // the apex holds the whole angle defect: one island only after a cut from (near) the apex to the base
    assert_eq!((w.charts, w.fallback_faces, w.splits), (1, 0, 0), "{w:?}");
    assert!(w.augment_cuts >= 1, "{w:?}");
    assert_eq!(islands(&m, &o), 1);
    assert!(o.report.stretch_l2 <= 1.15 && o.report.stretch_linf <= 2.0, "{:?}", o.report);
}

#[test]
fn uv6_closed_blob_is_a_handful_of_islands_within_the_bound() {
    let m = blob();
    let o = unwrap(&m, &wrap_on()).unwrap();
    assert_exact(&m, &o, "blob");
    let w = o.report.wrap.clone().expect("wrap report");
    assert_eq!(w.fallback_faces, 0, "{w:?}");
    assert!(o.report.charts <= 8, "{} charts: {w:?}", o.report.charts);
    assert!(o.report.stretch_l2 <= 1.15 && o.report.stretch_linf <= 3.0, "{:?}", o.report);
    let d = unwrap(&m, &UvParams::default()).unwrap();
    assert!(o.report.charts < d.report.charts, "wrap {} vs default {} charts", o.report.charts, d.report.charts);
}

#[test]
fn uv6_torus_handles_are_cut() {
    let m = torus(32, 12);
    let o = unwrap(&m, &wrap_on()).unwrap();
    assert_exact(&m, &o, "torus");
    let w = o.report.wrap.clone().expect("wrap report");
    assert_eq!(w.fallback_faces, 0, "{w:?}");
    assert!(o.report.charts <= 8, "{} charts: {w:?}", o.report.charts);
}

/// Length of the cuts inside the wrap charts (edges whose two faces are in one chart but apart in UV), all and on
/// faces marked visible.
fn cut_length(t: &Topo, sol: &[Solved], vis: &[f32]) -> (f64, f64) {
    let (mut on_vis, mut all) = (0.0, 0.0);
    for s in sol {
        for (ti, &f) in s.cm.faces.iter().enumerate() {
            for k in 0..3 {
                let g = t.adj[f as usize][k];
                if g == NONE || g < f {
                    continue;
                }
                let Ok(tj) = s.cm.faces.binary_search(&g) else { continue };
                let (a, b) = (s.cm.tris[ti][k], s.cm.tris[ti][(k + 1) % 3]);
                let (wa, wb) = (s.cm.verts[a as usize], s.cm.verts[b as usize]);
                let lt = s.cm.tris[tj];
                let la = lt.iter().copied().find(|&x| s.cm.verts[x as usize] == wa);
                let lb = lt.iter().copied().find(|&x| s.cm.verts[x as usize] == wb);
                if la != Some(a) || lb != Some(b) {
                    let l = t.elen[f as usize][k];
                    all += l;
                    if vis[f as usize].max(vis[g as usize]) > 0.5 {
                        on_vis += l;
                    }
                }
            }
        }
    }
    (on_vis, all)
}

/// An open elliptic tube (no caps): x radius 1.3, y radius 1, length 2 along Z.
fn elliptic_tube(n: u32, rings: u32) -> TriMesh {
    let mut pos = Vec::new();
    for r in 0..=rings {
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            pos.push([1.3 * a.cos(), a.sin(), 2.0 * r as f64 / rings as f64]);
        }
    }
    let id = |r: u32, i: u32| r * n + (i % n);
    let mut tris = Vec::new();
    for r in 0..rings {
        for i in 0..n {
            tris.push([id(r, i), id(r, i + 1), id(r + 1, i + 1)]);
            tris.push([id(r, i), id(r + 1, i + 1), id(r + 1, i)]);
        }
    }
    TriMesh::new(pos, tris)
}

#[test]
fn uv6_seams_avoid_visible_faces() {
    // the tube is opened by one rim-to-rim cut. Without visibility the cheapest is a ruling at the sharpest bend
    // (x = +-1.3, curvature discount); with visibility given directly (the top, y > 0.7, hidden; the rest seen) the
    // cut must move to the hidden top.
    let m = elliptic_tube(32, 6);
    let t = Topo::build(&m);
    let vis: Vec<f32> = t.centroid.iter().map(|c| if c[1] > 0.7 { 0.0 } else { 1.0 }).collect();
    let run = |w: f64| {
        let mut p = wrap_on();
        p.wrap.visibility_weight = w;
        let mut free = vec![true; m.n_faces()];
        let mut rep = wrap::WrapReport::default();
        let sol = wrap::wrap_charts(&t, &p, &mut free, Some(&vis), &mut rep);
        assert_eq!((rep.charts, rep.fallback_faces), (1, 0), "{rep:?}");
        cut_length(&t, &sol, &vis)
    };
    let (v0, a0) = run(0.0);
    let (v8, a8) = run(8.0);
    assert!((a0 - 2.0).abs() < 1e-9 && (a8 - 2.0).abs() < 1e-9, "one ruling each: {a0} {a8}");
    assert!(v0 > 1.0, "without visibility the cut is at the sharp bend, seen: {v0}");
    assert!(v8 < 1e-9, "with visibility the cut is hidden: {v8}");
}

#[test]
fn uv6_tjunction_fixtures_keep_the_exact_guarantee() {
    for seed in [10, 15, 13, 20] {
        let m = fixture(seed);
        let o = unwrap(&m, &wrap_on()).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert_exact(&m, &o, &format!("seed {seed}"));
        assert!(o.report.wrap.is_some());
    }
}

#[test]
fn uv6_deterministic_across_thread_counts() {
    let m = blob();
    let c = cylinder(16, 3);
    let run = |n: usize, m: &TriMesh| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| unwrap(m, &wrap_on()).unwrap());
    for mm in [&m, &c] {
        let (a, b) = (run(1, mm), run(4, mm));
        assert_eq!(a.uv, b.uv);
        assert_eq!(a.chart_of_face, b.chart_of_face);
        assert_eq!(a.report, b.report);
    }
}

#[test]
fn uv6_off_does_not_serialize_and_params_are_validated() {
    let j = serde_json::to_value(UvParams::default()).unwrap();
    assert!(j.get("wrap").is_none(), "{j}");
    assert!(UvParams::default().validate().is_ok());
    let bad = |f: &dyn Fn(&mut WrapParams)| {
        let mut p = wrap_on();
        f(&mut p.wrap);
        p.validate().is_err()
    };
    assert!(bad(&|w| w.max_stretch = 0.9));
    assert!(bad(&|w| w.max_stretch_linf = f64::NAN));
    assert!(bad(&|w| w.feature_deg = 200.0));
    assert!(bad(&|w| w.min_region_share = 2.0));
    assert!(bad(&|w| w.max_cuts = 10_000));
    let p: UvParams = serde_json::from_str(r#"{"wrap":{"on":true,"max_stretch":1.3}}"#).unwrap();
    assert!(p.wrap.on && p.wrap.max_stretch == 1.3 && p.wrap.max_stretch_linf == 3.0);
}
