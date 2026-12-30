//! FYM-L2a: the benchmark's metrics (`metrics::bench_score`, docs/design/ROUTER_v02.md 5.3).
use fymesher_core::math::*;
use fymesher_core::metrics::{
    bench_score, contour_chamfer, corner_normals, edt2, mask_boundary, mask_iou, sample_surface_faces, sil_frame,
    sliver_shares, tri_min_angle_deg, mean_vis_two_sided, silhouette_mask, weighted_mean, weighted_quantile, AreaCdf,
    BenchParams, BenchScore, CandidateStatus, Coverage, Direction, SLIVER_ANGLE_DEG,
};
use fymesher_core::primitives::{cube, grid, icosphere};
use fymesher_core::TriMesh;

fn params(samples: usize) -> BenchParams {
    BenchParams { samples, ..Default::default() }
}

fn scaled(m: &TriMesh, s: [f64; 3]) -> TriMesh {
    TriMesh::new(m.positions.iter().map(|p| [p[0] * s[0], p[1] * s[1], p[2] * s[2]]).collect(), m.triangles.clone())
}

fn flipped(m: &TriMesh) -> TriMesh {
    TriMesh::new(m.positions.clone(), m.triangles.iter().map(|t| [t[0], t[2], t[1]]).collect())
}

/// `a` plus a copy of `b` (vertex ids offset), faces of `a` first.
fn join(a: &TriMesh, b: &TriMesh) -> TriMesh {
    let off = a.n_verts() as u32;
    let mut m = a.clone();
    m.positions.extend(b.positions.iter().copied());
    m.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    m
}

/// Largest sagitta of an icosphere of radius r: R - sqrt(R^2 - rc^2) over its faces (rc = circumradius): every point
/// of the polyhedron lies at a radius in [r - s, r] (all vertices on the sphere, each face's plane at distance
/// sqrt(R^2 - rc^2) from the centre).
fn sagitta(m: &TriMesh, r: f64) -> f64 {
    (0..m.n_faces())
        .map(|f| {
            let (a, b, c) = m.tri(f);
            let (la, lb, lc) = (dist(b, c), dist(a, c), dist(a, b));
            let rc = la * lb * lc / (4.0 * m.face_area(f));
            r - (r * r - rc * rc).max(0.0).sqrt()
        })
        .fold(0.0, f64::max)
}

// ---- sampler ----

#[test]
fn sampler_is_area_uniform_and_skips_zero_area_faces() {
    // face 0: area 0.5, face 1: zero area, face 2: area 1.5
    let m = TriMesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [10.0, 0.0, 0.0], [13.0, 0.0, 0.0], [10.0, 1.0, 0.0]],
        vec![[0, 1, 2], [3, 4, 3], [5, 6, 7]],
    );
    let s = sample_surface_faces(&m, 40_000, 7);
    assert_eq!(s.len(), 40_000);
    let c = [0, 1, 2].map(|f| s.iter().filter(|x| x.1 == f).count());
    assert_eq!(c[1], 0, "a zero-area face was sampled");
    let share = c[2] as f64 / 40_000.0;
    // binomial sd at p = 0.75, n = 4e4: 0.0022; 5 sd
    assert!((share - 0.75).abs() < 0.011, "face 2 share {share}, expected 0.75");
    for (p, f) in &s {
        let (a, b, cc) = m.tri(*f as usize);
        let q = closest_on_triangle(*p, a, b, cc);
        assert!(dist(*p, q) < 1e-12, "sample {p:?} is not on its face {f}");
    }
    // deterministic, and sample i does not depend on how many are drawn
    assert_eq!(s, sample_surface_faces(&m, 40_000, 7));
    assert_eq!(s[..100], sample_surface_faces(&m, 100, 7)[..]);
    assert_ne!(s[..100], sample_surface_faces(&m, 100, 8)[..]);
    let cdf = AreaCdf::new(&m);
    assert_eq!(cdf.total(), 2.0);
    assert_eq!(cdf.sample(&m, 7, 5).map(|x| (x.0, x.1)), Some(s[5]));
    // no area -> no samples
    assert!(sample_surface_faces(&TriMesh::new(vec![[0.0; 3]; 3], vec![[0, 1, 2]]), 10, 1).is_empty());
}

#[test]
fn weighted_quantile_and_its_edge_cases() {
    let v: Vec<(f64, f64)> = (1..=100).map(|i| (i as f64, 1.0)).collect();
    assert_eq!(weighted_quantile(&v, 0.99), 99.0);
    assert_eq!(weighted_quantile(&v, 0.5), 50.0);
    assert_eq!(weighted_quantile(&v, 1.0), 100.0);
    // weight moves the quantile; zero weight is ignored
    assert_eq!(weighted_quantile(&[(1.0, 1.0), (2.0, 0.0), (3.0, 3.0)], 0.5), 3.0);
    assert!(weighted_quantile(&[(1.0, 0.0)], 0.5).is_nan());
    assert!(weighted_quantile(&[], 0.5).is_nan());
    // NaN values sort last (total_cmp), never panic
    assert_eq!(weighted_quantile(&[(f64::NAN, 1.0), (1.0, 1.0)], 0.5), 1.0);
    // weighted mean: sum(w x) / sum(w), zero weights ignored, NaN when nothing has weight
    assert_eq!(weighted_mean(&[(1.0, 0.25), (3.0, 0.75), (100.0, 0.0)]), 2.5);
    assert!(weighted_mean(&[(1.0, 0.0)]).is_nan());
}

// ---- silhouettes ----

#[test]
fn cube_axis_view_silhouette_is_the_exact_square() {
    let c = cube(); // [-0.5, 0.5]^3
    let (lo, hi) = c.bbox();
    for dir in [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]] {
        let f = sil_frame(lo, hi, dir, 512, 0.05);
        assert!((f.px * 512.0 - 1.1).abs() < 1e-12, "frame side {}", f.px * 512.0);
        let m = silhouette_mask(&c, &f);
        let mut n = 0;
        for j in 0..512 {
            for i in 0..512 {
                let (u, v) = (f.u0 + (i as f64 + 0.5) * f.px, f.v0 + (j as f64 + 0.5) * f.px);
                let inside = u.abs() <= 0.5 && v.abs() <= 0.5;
                assert_eq!(m[j * 512 + i], inside, "dir {dir:?} pixel ({i}, {j}) at ({u}, {v})");
                n += inside as usize;
            }
        }
        // 1 / 1.1 of 512 = 465.45 pixel centres per side fall in the square
        assert_eq!(n, 466 * 466, "dir {dir:?}");
    }
}

#[test]
fn iou_and_contour_basics() {
    let w = 64;
    let sq = |x0: usize, y0: usize, s: usize| -> Vec<bool> { (0..w * w).map(|k| (x0..x0 + s).contains(&(k % w)) && (y0..y0 + s).contains(&(k / w))).collect() };
    let (a, b) = (sq(10, 10, 20), sq(13, 10, 20));
    assert_eq!(mask_iou(&a, &a), 1.0);
    // a 20 x 20 square has 4 x 19 boundary pixels; at the frame edge the edge row counts too
    assert_eq!(mask_boundary(&a, w).iter().filter(|x| **x).count(), 76);
    assert_eq!(mask_boundary(&sq(0, 0, 3), w).iter().filter(|x| **x).count(), 8);
    assert_eq!(contour_chamfer(&a, &a, w), 0.0);
    // 17 x 20 overlap over 23 x 20 union
    assert!((mask_iou(&a, &b) - 17.0 / 23.0).abs() < 1e-15);
    assert_eq!(mask_iou(&vec![false; w * w], &vec![false; w * w]), 1.0);
    assert_eq!(contour_chamfer(&vec![false; w * w], &vec![false; w * w], w), 0.0);
    assert!((contour_chamfer(&a, &vec![false; w * w], w) - 64.0 * 2f64.sqrt()).abs() < 1e-12);
    // brute-force chamfer on the shifted square
    let (ba, bb) = (mask_boundary(&a, w), mask_boundary(&b, w));
    let pts = |m: &[bool]| (0..w * w).filter(|&k| m[k]).map(|k| ((k % w) as f64, (k / w) as f64)).collect::<Vec<_>>();
    let (pa, pb) = (pts(&ba), pts(&bb));
    let near = |p: (f64, f64), q: &[(f64, f64)]| q.iter().map(|x| ((x.0 - p.0).powi(2) + (x.1 - p.1).powi(2)).sqrt()).fold(f64::INFINITY, f64::min);
    let one = |x: &[(f64, f64)], y: &[(f64, f64)]| x.iter().map(|p| near(*p, y)).sum::<f64>() / x.len() as f64;
    let brute = 0.5 * (one(&pa, &pb) + one(&pb, &pa));
    assert!((contour_chamfer(&a, &b, w) - brute).abs() < 1e-12, "{} vs {brute}", contour_chamfer(&a, &b, w));
    assert!(brute > 0.5);
}

#[test]
fn edt_matches_brute_force() {
    let w = 37;
    let mut h = 12345u64;
    let feat: Vec<bool> = (0..w * w)
        .map(|_| {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            h.is_multiple_of(23)
        })
        .collect();
    let d = edt2(&feat, w);
    for (k, dk) in d.iter().enumerate() {
        let (x, y) = ((k % w) as f64, (k / w) as f64);
        let b = (0..w * w).filter(|&q| feat[q]).map(|q| ((q % w) as f64 - x).powi(2) + ((q / w) as f64 - y).powi(2)).fold(f64::INFINITY, f64::min);
        assert_eq!(*dk, b, "pixel {k}");
    }
}

// ---- bench_score ----

fn score(r: &TriMesh, c: &TriMesh, n: usize) -> BenchScore {
    bench_score(r, c, None, &params(n)).unwrap()
}

#[test]
fn identical_meshes_score_zero() {
    for (name, m) in [("cube", cube()), ("ico3", icosphere(1.0, 3))] {
        let s = score(&m, &m, 20_000);
        let x = &s.metrics;
        assert_eq!(s.status, CandidateStatus::Ok);
        for (k, v) in [("mean_vis", x.mean_vis), ("haus_vis", x.haus_vis), ("p99_vis", x.p99_vis), ("mean_all", x.mean_all), ("haus_all", x.haus_all), ("dev_out_max", x.dev_out_max), ("dev_in_max", x.dev_in_max)] {
            assert!(v.abs() < 1e-12, "{name}: {k} = {v}");
        }
        assert!(x.normal_dev_vis_deg < 1e-5 && x.normal_dev_vis_p95_deg < 1e-5, "{name}: normal dev {} / {}", x.normal_dev_vis_deg, x.normal_dev_vis_p95_deg);
        assert_eq!(x.bake_miss_share, 0.0, "{name}");
        assert_eq!(x.bake_wrong_share, 0.0, "{name}");
        assert!(x.bake_normal_err_deg < 1e-5, "{name}: bake err {}", x.bake_normal_err_deg);
        assert_eq!((x.sil_iou_min, x.sil_iou_mean), (1.0, 1.0), "{name}");
        assert_eq!((x.sil_contour_px_mean, x.sil_contour_px_max), (0.0, 0.0), "{name}");
        assert_eq!(s.views.len(), 32);
        assert_eq!((x.manifold, x.watertight, x.components_out, x.pinch_vertices, x.boundary_edges), (Some(true), Some(true), Some(1), Some(0), Some(0)));
        assert_eq!(x.hidden_tri_share, 0.0);
        assert_eq!(x.hidden_area_share, 0.0);
        assert_eq!(x.sliver_area_share, 0.0);
        assert_eq!(x.sliver_tri_share, 0.0);
        assert_eq!(x.back_facing_vis_share, 0.0, "{name}");
        assert!((x.area_out - m.area() / (s.d * s.d)).abs() < 1e-12, "{name}: area_out {}", x.area_out);
        assert!((x.area_ratio - 1.0).abs() < 1e-12, "{name}: area_ratio {}", x.area_ratio);
        assert!((x.component_coverage - 1.0).abs() < 1e-12, "{name}: component_coverage {}", x.component_coverage);
        assert!(!x.bake_calibrated);
        assert_eq!(s.truth, "input");
    }
}

/// A sphere of radius 1.1 against the unit sphere (both icospheres of level 5): every sample's distance lies in
/// [0.1 - s_c, 0.1 + s_r] with s the polyhedra's sagitta (the bound is geometric: the unit polyhedron lies between
/// radius 1 - s_r and 1, the candidate between 1.1 - s_c and 1.1), so the mean, P99 and Hausdorff do too.
#[test]
fn offset_sphere_distance_is_analytic_within_the_sagitta() {
    let (r, c) = (icosphere(1.0, 5), icosphere(1.1, 5));
    let (sr, sc) = (sagitta(&r, 1.0), sagitta(&c, 1.1));
    assert!(sr < 3e-4 && sc < 3.3e-4, "sagitta {sr} {sc}");
    let s = score(&r, &c, 20_000);
    let (lo, hi) = (0.1 - sc, 0.1 + sr);
    let x = &s.metrics;
    for (k, v) in [("mean_vis", x.mean_vis), ("mean_all", x.mean_all), ("p99_vis", x.p99_vis), ("haus_vis", x.haus_vis), ("haus_all", x.haus_all)] {
        let a = v * s.d;
        assert!((lo - 1e-12..=hi + 1e-12).contains(&a), "{k}: {a} not in [{lo}, {hi}]");
    }
    // IoU of a radius-1 disc in a radius-1.1 disc is 1 / 1.21 = 0.826 (pixel noise well below 0.01 at 512 px)
    assert!((x.sil_iou_mean - 1.0 / 1.21).abs() < 0.01 && x.sil_iou_min > 0.81, "iou {} {}", x.sil_iou_mean, x.sil_iou_min);
    assert!(x.sil_contour_px_mean > 10.0, "contour {}", x.sil_contour_px_mean);
    // the cage (0.02 d = 0.069) is shorter than the 0.1 offset: every bake ray misses
    assert!(s.bake.cage < 0.1);
    assert_eq!(x.bake_miss_share, 1.0);
}

#[test]
fn broken_candidates_give_a_status_not_a_panic() {
    let r = icosphere(1.0, 2);
    let nan = TriMesh::new(vec![[0.0, 0.0, 0.0], [f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]);
    let inf = TriMesh::new(vec![[0.0, 0.0, 0.0], [1e39, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]);
    let flat = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], vec![[0, 1, 2]]);
    let mut mixed = icosphere(1.0, 2);
    mixed.positions[3][1] = f64::NAN;
    for (name, c, st) in [
        ("empty", TriMesh::default(), CandidateStatus::Empty),
        ("verts only", TriMesh::new(vec![[0.0; 3]; 4], vec![]), CandidateStatus::Empty),
        ("nan", nan, CandidateStatus::NonFinite),
        ("beyond f32", inf, CandidateStatus::NonFinite),
        ("nan vertex in a sphere", mixed, CandidateStatus::NonFinite),
        ("zero area", flat, CandidateStatus::ZeroArea),
    ] {
        let s = score(&r, &c, 1000);
        assert_eq!(s.status, st, "{name}");
        assert!(
            s.metrics.mean_vis.is_nan()
                && s.metrics.haus_all.is_nan()
                && s.metrics.sil_iou_min.is_nan()
                && s.metrics.hidden_area_share.is_nan()
                && s.metrics.sliver_area_share.is_nan()
                && s.metrics.sliver_tri_share.is_nan()
                && s.metrics.area_out.is_nan()
                && s.metrics.back_facing_vis_share.is_nan()
                && s.metrics.area_ratio.is_nan()
                && s.metrics.component_coverage.is_nan(),
            "{name}"
        );
        assert_eq!(s.metrics.manifold, None);
        assert_eq!(s.metrics.boundary_edges, None);
        assert!(s.views.is_empty());
        // NaN serialises as null: a row, not an error
        let j = serde_json::to_value(&s).unwrap();
        for k in ["mean_vis", "watertight", "hidden_area_share", "boundary_edges", "sliver_area_share", "sliver_tri_share", "area_out", "back_facing_vis_share", "area_ratio", "component_coverage"] {
            assert!(j["metrics"][k].is_null(), "{name}: metrics.{k} = {}", j["metrics"][k]);
        }
    }
    // a broken reference is an error (not a row)
    let mut bad = icosphere(1.0, 1);
    bad.positions[0][0] = f64::INFINITY;
    assert!(bench_score(&bad, &r, None, &params(100)).is_err());
    assert!(bench_score(&TriMesh::default(), &r, None, &params(100)).is_err());
    assert!(bench_score(&r, &r, Some(&TriMesh::default()), &params(100)).is_err());
    // a candidate face pointing at a missing vertex is an error too (the loaders never produce one)
    assert!(bench_score(&r, &TriMesh::new(vec![[0.0; 3]], vec![[0, 1, 2]]), None, &params(100)).is_err());
}

/// The inner shell of a double shell (a copy scaled 0.97, never seen) does not change the visible-weighted scores:
/// against the single shell, the candidate -> reference side, the silhouettes and the bake are bit-identical, the
/// reference -> candidate side stays inside the same geometric interval; the unweighted mean moves by far more.
#[test]
fn hidden_inner_shell_does_not_change_visible_scores() {
    let single = icosphere(1.0, 5);
    let double = join(&single, &scaled(&single, [0.97; 3]));
    let cand = icosphere(1.02, 5);
    let (a, b) = (score(&single, &cand, 20_000), score(&double, &cand, 20_000));
    assert_eq!(a.d, b.d);
    assert_eq!(a.candidate_to_truth, b.candidate_to_truth);
    assert_eq!(a.views, b.views);
    assert_eq!(a.bake, b.bake);
    let (x, y) = (&a.metrics, &b.metrics);
    assert_eq!(x.normal_dev_vis_deg, y.normal_dev_vis_deg);
    assert_eq!(x.bake_miss_share, y.bake_miss_share);
    let s = sagitta(&single, 1.0).max(sagitta(&cand, 1.02));
    // every visible sample distance lies in [0.02 - s, 0.02 + s]: the two means differ by at most 2 s / d
    for (k, u, v) in [("mean_vis", x.mean_vis, y.mean_vis), ("haus_vis", x.haus_vis, y.haus_vis), ("p99_vis", x.p99_vis, y.p99_vis)] {
        assert!((u - v).abs() * a.d <= 2.0 * s, "{k}: single {u} vs double {v} (2 s = {})", 2.0 * s);
    }
    // ... while the unweighted mean sees the inner shell 0.05 away on ~half the reference samples
    // (reference side: 0.51 x 0.02 + 0.49 x 0.05 = 0.035 against 0.02)
    let (u, v) = (a.truth_to_candidate.mean_all, b.truth_to_candidate.mean_all);
    assert!(v > 1.6 * u, "reference -> candidate mean_all single {u} double {v}");
    assert!(y.mean_all > 1.3 * x.mean_all, "mean_all single {} double {}", x.mean_all, y.mean_all);
    assert!(b.truth_to_candidate.weight_sum < 0.6 * b.truth_to_candidate.samples as f64);
}

#[test]
fn bench_score_is_identical_on_1_and_16_threads() {
    let r = join(&icosphere(1.0, 4), &scaled(&icosphere(1.0, 3), [0.9; 3]));
    let c = scaled(&icosphere(1.0, 2), [1.05, 0.98, 1.0]);
    let run = |t: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap();
        pool.install(|| serde_json::to_string(&bench_score(&r, &c, Some(&icosphere(1.0, 4)), &params(30_000)).unwrap()).unwrap())
    };
    let (one, many) = (run(1), run(16));
    assert_eq!(one, many);
    assert!(one.contains("\"status\":\"ok\""));
}

#[test]
fn flipped_candidate_has_180_degree_normal_deviation() {
    let c = cube();
    let s = score(&c, &flipped(&c), 5000);
    assert!((s.metrics.normal_dev_vis_deg - 180.0).abs() < 1e-6, "{}", s.metrics.normal_dev_vis_deg);
    assert!(s.metrics.mean_vis.abs() < 1e-12);
}

#[test]
fn bake_proxy_miss_and_wrong_sheet() {
    // a candidate further inside than the cage (0.02 d): every ray misses
    let r = icosphere(1.0, 4);
    let s = score(&r, &icosphere(0.8, 3), 5000);
    assert_eq!(s.metrics.bake_miss_share, 1.0);
    assert!(s.metrics.bake_normal_err_deg.is_nan());
    // a thin slab (thickness 0.01) and a candidate sheet facing +z just below its middle: the ray from above hits the
    // top (+z) first, the closest reference point is on the bottom (-z): wrong sheet
    let slab = scaled(&cube(), [1.0, 1.0, 0.01]);
    let sheet = TriMesh::new(vec![[-0.5, -0.5, -0.0025], [0.5, -0.5, -0.0025], [0.5, 0.5, -0.0025], [-0.5, 0.5, -0.0025]], vec![[0, 1, 2], [0, 2, 3]]);
    let s = score(&slab, &sheet, 5000);
    assert!(s.metrics.bake_wrong_share > 0.95, "wrong share {}", s.metrics.bake_wrong_share);
    assert_eq!(s.bake.rays, 5000);
    assert_eq!(s.bake.miss + s.bake.wrong + s.bake.ok, 5000);
    assert_eq!(s.metrics.watertight, Some(false));
}

#[test]
fn corner_normals_split_at_creases() {
    // cube: 90 degree creases > 60, so every corner normal is its face normal
    let c = cube();
    for (f, cn) in corner_normals(&c, 60.0).iter().enumerate() {
        for n in cn {
            assert!(dist(*n, c.face_normal(f)) < 1e-12);
        }
    }
    // with the split above 90 degrees the corner normal at vertex 0 (two triangles of each of its three faces)
    // averages the three faces
    let cn = corner_normals(&c, 100.0);
    let k = -1.0 / 3f64.sqrt();
    assert!(cn[0][0].iter().all(|x| (x - k).abs() < 1e-12), "{:?}", cn[0][0]);
}

#[test]
fn design_truth_measures_fidelity_to_the_design_and_dev_to_the_input() {
    let design = icosphere(1.0, 4);
    let input = icosphere(1.05, 4);
    let s = bench_score(&input, &design, Some(&design), &params(10_000)).unwrap();
    assert_eq!(s.truth, "design");
    assert!(s.metrics.mean_vis.abs() < 1e-12 && s.metrics.haus_vis.abs() < 1e-12);
    let sg = sagitta(&input, 1.05);
    for (k, v) in [("dev_out_max", s.metrics.dev_out_max), ("dev_in_max", s.metrics.dev_in_max), ("dev_out_p99", s.metrics.dev_out_p99), ("dev_in_p99", s.metrics.dev_in_p99)] {
        let a = v * s.d;
        assert!((0.05 - sg - 1e-12..=0.05 + sagitta(&design, 1.0) + 1e-12).contains(&a), "{k} {a}");
    }
    // without a design, dev_* come from the same samples as the distances
    let t = score(&input, &design, 10_000);
    assert_eq!(t.metrics.dev_out_max, t.candidate_to_truth.max_all);
    assert_eq!(t.metrics.dev_in_max, t.truth_to_candidate.max_vis);
}

/// Both directions count: a missing face shows only reference -> candidate, a stray triangle only candidate ->
/// reference; the columns combine them (mean: average, P99 / max: the larger).
#[test]
fn distances_are_two_sided() {
    let c = cube();
    let open = TriMesh::new(c.positions.clone(), c.triangles.iter().enumerate().filter(|(f, _)| !(2..4).contains(f)).map(|x| *x.1).collect());
    let s = score(&c, &open, 20_000);
    assert!(s.candidate_to_truth.max_all < 1e-12);
    // the +z face's centre is 0.5 from the side faces; ~3,300 samples on that face: one lands within 0.03 of the
    // centre except with probability ~exp(-12)
    assert!((s.truth_to_candidate.max_all * s.d - 0.5).abs() < 0.03, "{}", s.truth_to_candidate.max_all * s.d);
    let mut stray = c.clone();
    stray.positions.extend([[0.0, 0.0, 1.5], [0.01, 0.0, 1.5], [0.0, 0.01, 1.5]]);
    stray.triangles.push([8, 9, 10]);
    let t = score(&c, &stray, 20_000);
    assert!(t.truth_to_candidate.max_all < 1e-12);
    assert!((t.candidate_to_truth.max_all * t.d - 1.0).abs() < 0.011, "{}", t.candidate_to_truth.max_all * t.d);
    for x in [&s, &t] {
        let (a, b, m) = (&x.truth_to_candidate, &x.candidate_to_truth, &x.metrics);
        assert_eq!(m.haus_all, a.max_all.max(b.max_all));
        assert_eq!(m.haus_vis, a.max_vis.max(b.max_vis));
        assert_eq!(m.p99_all, a.p99_all.max(b.p99_all));
        assert_eq!(m.mean_all, 0.5 * (a.mean_all + b.mean_all));
        assert_eq!(m.mean_vis, 0.5 * (a.mean_vis + b.mean_vis));
        assert!(m.mean_vis > 0.0 && m.haus_vis > 0.0);
    }
}

/// `dense_distance` (the `dist` command) on a mesh with a NaN vertex does not panic. Its sort now uses total_cmp
/// (5.3); `Bvh::closest` only keeps `d < best`, so a NaN distance never reaches that sort today: the fix is
/// defensive, and its revert is an equivalent mutant (FYM-L2a hand-back).
#[test]
fn dense_distance_survives_a_nan_vertex() {
    let mut m = icosphere(1.0, 1);
    m.positions[0][0] = f64::NAN;
    let d = std::panic::catch_unwind(|| fymesher_core::metrics::dense_distance(&cube(), &m, 200));
    assert!(d.is_ok(), "dense_distance panicked on a NaN vertex");
}

// ---- REV-FYM-L2a: tests that pin what the review's surviving mutants changed ----

/// `d` is the TRUTH's bounding-box diagonal, computed here independently: a distance column times that diagonal is
/// the analytic offset, whatever the candidate's size (kills "d from the candidate's box" and "d halved").
#[test]
fn distances_are_in_units_of_the_truth_diagonal() {
    let (r, c) = (icosphere(1.0, 4), icosphere(1.1, 4));
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &r.positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let d_truth = dist(lo, hi);
    let s = score(&r, &c, 20_000);
    assert_eq!(s.d, d_truth);
    let sg = sagitta(&r, 1.0).max(sagitta(&c, 1.1));
    for (k, v) in [("mean_vis", s.metrics.mean_vis), ("mean_all", s.metrics.mean_all), ("haus_all", s.metrics.haus_all)] {
        assert!((v * d_truth - 0.1).abs() <= sg + 1e-12, "{k}: {} x d_truth = {} (expected 0.1 +- {sg})", v, v * d_truth);
    }
}

/// The bake cage is 0.02 d: a candidate 0.05 off the reference (inside the cage, 0.069) is hit by every ray, one
/// 0.08 off (outside) by none, on both sides (kills "cage halved").
#[test]
fn bake_cage_is_two_percent_of_the_diagonal() {
    let r = icosphere(1.0, 4);
    for (rc, miss) in [(1.05, 0.0), (0.95, 0.0), (1.08, 1.0), (0.92, 1.0)] {
        let s = score(&r, &icosphere(rc, 4), 5000);
        assert!((s.bake.cage - 0.02 * s.d).abs() < 1e-15, "cage {}", s.bake.cage);
        assert_eq!(s.metrics.bake_miss_share, miss, "candidate radius {rc}");
    }
}

/// A candidate sample takes the weight of its closest TRUTH face, never its own visibility: an enclosed blob of the
/// candidate (hidden in the candidate) next to the visible truth sphere is still counted (kills "weights from the
/// candidate"). Blob area share 0.09 / 1.09 = 0.083, its distance 0.7: candidate -> truth mean >= 0.04.
#[test]
fn candidate_samples_take_the_weight_of_the_closest_truth_face() {
    let r = icosphere(1.0, 3);
    let c = join(&r, &icosphere(0.3, 2));
    let s = score(&r, &c, 20_000);
    let m = s.candidate_to_truth.mean_vis * s.d;
    assert!(m > 0.04, "candidate -> truth mean_vis x d = {m}: the enclosed blob was not counted");
    assert!(s.metrics.hidden_tri_share > 0.1, "the blob is hidden in the candidate: {}", s.metrics.hidden_tri_share);
}

/// P99 is the 99th percentile: a cube without its +z face. Reference samples on that face (1/6 of the area) lie
/// 0.5 - max(|x|, |y|) from the side walls, so P(dist > t) = (1 - 2t)^2 / 6 and P99 = (1 - sqrt(0.06)) / 2 = 0.3775
/// (P95 would be 0.226); dev_in_p99 (w >= 0.05: every cube face) is the same number (kills "p99 -> p95").
#[test]
fn p99_is_the_99th_percentile() {
    let c = cube();
    let open = TriMesh::new(
        c.positions.clone(),
        (0..c.n_faces()).filter(|&f| { let (a, b, cc) = c.tri(f); a[2] + b[2] + cc[2] < 1.49 }).map(|f| c.triangles[f]).collect(),
    );
    assert_eq!(open.n_faces(), 10);
    let s = score(&c, &open, 40_000);
    let expect = (1.0 - 0.06f64.sqrt()) / 2.0;
    for (k, v) in [("p99_all", s.metrics.p99_all), ("p99_vis", s.metrics.p99_vis), ("dev_in_p99", s.metrics.dev_in_p99)] {
        assert!((v * 3f64.sqrt() - expect).abs() < 0.02, "{k}: {} (expected {expect})", v * 3f64.sqrt());
    }
}

/// REV-FYM-L2a E1: a status-ok row never has a null mean_vis. Truth = a double shell (the inner
/// one hidden), candidate = one visible sphere between the shells but nearer the inner one: every candidate sample's
/// closest truth face is hidden (w = 0). Before the fix mean_vis was NaN (JSON null).
#[test]
fn candidate_nearer_a_hidden_truth_shell_still_scores() {
    let outer = icosphere(1.0, 3);
    let truth = join(&outer, &flipped(&icosphere(0.9, 3)));
    let s = score(&truth, &icosphere(0.94, 3), 20_000);
    assert_eq!(s.status, CandidateStatus::Ok);
    let single = score(&outer, &icosphere(0.94, 3), 20_000);
    let x = &s.metrics;
    assert!(x.mean_vis.is_finite(), "{x:?}");
    // no candidate sample has a visible closest truth face: the visible-weighted normal deviation stays undefined (null)
    assert_eq!(s.candidate_to_truth.weight_sum, 0.0);
    assert!(x.normal_dev_vis_deg.is_nan());
    // the visible error is the truth's outer shell 0.06 away: the same as against the single shell (within 2 sagittas)
    let sg = 2.0 * sagitta(&outer, 1.0).max(sagitta(&icosphere(0.94, 3), 0.94));
    assert!((x.mean_vis - single.metrics.mean_vis).abs() * s.d <= sg, "{} vs single {}", x.mean_vis, single.metrics.mean_vis);
}

// ---- mean_vis: the coverage split (FYM-L2as; REV-FYM-L2ar M1 / M3) ----

/// A closed sphere whose vertex at unit direction u sits at radius `r(u)` (an icosphere's connectivity).
fn radial(level: u32, r: impl Fn(V3) -> f64) -> TriMesh {
    let m = icosphere(1.0, level);
    TriMesh::new(m.positions.iter().map(|&p| scale(p, r(p))).collect(), m.triangles.clone())
}

/// The double shell of ROUTER_v02 5.6: the unit sphere around a flipped (hidden) inner sheet.
fn double_shell(inner: f64, level: u32) -> TriMesh {
    join(&icosphere(1.0, level), &flipped(&icosphere(inner, level)))
}

/// Cap thresholds on z for the cap area shares 0 %, 0.25 %, 1.2 %, 2.9 %, 6.4 % (a sphere cap z > t has share (1 - t) / 2).
const CAPS: [(f64, &str); 5] = [(2.0, "0%"), (0.995, "0.25%"), (0.976, "1.2%"), (0.942, "2.9%"), (0.872, "6.4%")];

/// A torus (major radius `big`, tube radius `r`) on an `nu` x `nv` grid.
fn torus(big: f64, r: f64, nu: u32, nv: u32) -> TriMesh {
    let tau = std::f64::consts::TAU;
    let mut p = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (a, b) = (tau * i as f64 / nu as f64, tau * j as f64 / nv as f64);
            p.push([(big + r * b.cos()) * a.cos(), (big + r * b.cos()) * a.sin(), r * b.sin()]);
        }
    }
    let mut t = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let id = |i: u32, j: u32| (i % nu) * nv + j % nv;
            t.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            t.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    TriMesh::new(p, t)
}

fn dir(weight_sum: f64, mean_vis: f64) -> Direction {
    Direction { weight_sum, mean_vis, ..Default::default() }
}

/// Requirement (i), REV-FYM-L2ar C7a / C7b: one visible triangle added to a candidate that sits nearer the hidden
/// sheet (no visible candidate sample before, a few after) must not move mean_vis by more than 1 % (it halved with
/// option a'). The max-type columns cannot drop either (they take the larger direction).
#[test]
fn mean_vis_has_no_cliff_when_the_first_visible_candidate_sample_appears() {
    let truth = double_shell(0.9, 3);
    let e1 = icosphere(0.94, 4);
    let outer = icosphere(1.0, 4);
    let (a, b, c) = outer.tri(7);
    let with_tri = join(&e1, &TriMesh::new(vec![a, b, c], vec![[0, 1, 2]]));
    let (s0, s1) = (score(&truth, &e1, 20_000), score(&truth, &with_tri, 20_000));
    assert_eq!(s0.candidate_to_truth.weight_sum, 0.0);
    assert!(s1.candidate_to_truth.weight_sum > 0.0);
    let (m0, m1) = (s0.metrics.mean_vis, s1.metrics.mean_vis);
    assert!((m1 - m0).abs() <= 0.01 * m0, "one visible triangle moved mean_vis {m0} -> {m1}");
    assert!(s1.metrics.p99_vis >= s0.metrics.p99_vis && s1.metrics.haus_vis >= s0.metrics.haus_vis);
}

/// Requirement (i) on the formula: with the coverage fixed, the first visible candidate sample (b's weight 0 -> 1e-12)
/// moves mean_vis by at most K / 2 x |b - a_cov|; with no coverage not at all.
#[test]
fn mean_vis_two_sided_is_continuous_at_zero_candidate_weight() {
    let a = dir(1000.0, 0.02);
    let cov0 = Coverage { weight_sum: 0.0, cand_share: 0.0, mean_vis: f64::NAN, full: false };
    let cov = Coverage { weight_sum: 1.0, cand_share: 1.0, mean_vis: 0.001, full: false };
    let cov_b = Coverage { weight_sum: 1000.0, cand_share: 0.001, mean_vis: 0.001, full: false };
    for (b, c) in [(dir(0.0, f64::NAN), &cov0), (dir(1e-12, 0.0), &cov0)] {
        assert_eq!(mean_vis_two_sided(&a, &b, c), 0.02);
    }
    let (m0, m1) = (mean_vis_two_sided(&a, &dir(0.0, f64::NAN), &cov), mean_vis_two_sided(&a, &dir(1e-12, 0.0), &cov));
    assert_eq!(m0, 0.02);
    // K = 1 / 1000: a + K / 2 x (0 - 0.001) = 0.02 - 5e-7 (whether bounded by K_a or K_b)
    assert!((m1 - (0.02 - 5e-7)).abs() < 1e-15, "{m1}");
    assert!((mean_vis_two_sided(&a, &dir(1e-12, 0.0), &cov_b) - (0.02 - 5e-7)).abs() < 1e-15);
    // half coverage, b = a_cov + 0.01: a + 0.25 x 0.01
    let half = Coverage { weight_sum: 500.0, cand_share: 1.0, mean_vis: 0.01, full: false };
    assert!((mean_vis_two_sided(&a, &dir(3.0, 0.02), &half) - 0.0225).abs() < 1e-15);
}

/// Requirement (ii): a candidate on the visible surface (every visible truth sample's nearest candidate point is seen
/// by the candidate -> truth direction) scores exactly (a + b) / 2, bit for bit, as before the coverage split.
#[test]
fn full_coverage_mean_vis_is_bit_identical_to_the_two_sided_average() {
    let pairs = [
        ("offset sphere", icosphere(1.0, 4), icosphere(1.1, 4)),
        ("scaled cube", cube(), scaled(&cube(), [1.1; 3])),
        ("decimated", icosphere(1.0, 4), icosphere(1.0, 2)),
        ("double shell vs outer", double_shell(0.97, 4), icosphere(1.02, 4)),
        ("flipped", cube(), flipped(&cube())),
        // non-convex: face_visibility 0.625 .. 1 on the torus; the coverage band keeps it full
        ("torus offset", torus(1.0, 0.35, 96, 48), torus(1.0, 0.37, 96, 48)),
        ("torus decimated", torus(1.0, 0.35, 96, 48), torus(1.0, 0.35, 32, 16)),
    ];
    for (name, r, c) in pairs {
        let s = score(&r, &c, 20_000);
        let (a, b) = (&s.truth_to_candidate, &s.candidate_to_truth);
        assert!(a.weight_sum > 0.0 && b.weight_sum > 0.0, "{name}");
        assert_eq!(s.metrics.mean_vis.to_bits(), (0.5 * (a.mean_vis + b.mean_vis)).to_bits(), "{name}");
    }
    let (a, b) = (dir(10.0, 0.3), dir(4.0, 0.1));
    let full = Coverage { weight_sum: 10.0, cand_share: 1.0, mean_vis: 0.3, full: true };
    assert_eq!(mean_vis_two_sided(&a, &b, &full), 0.5 * (0.3 + 0.1));
    // 0.5 * (0.1 + 0.7) differs by 1 ULP from 0.1 + 0.5 * (0.7 - 0.1): pins the cov.full branch ahead of the K branch
    let (a2, b2) = (dir(10.0, 0.1), dir(4.0, 0.7));
    let full2 = Coverage { weight_sum: 10.0, cand_share: 1.0, mean_vis: 0.1, full: true };
    assert_eq!(mean_vis_two_sided(&a2, &b2, &full2).to_bits(), (0.5 * (0.1f64 + 0.7f64)).to_bits());
}

/// Requirement (iii): mean_vis is defined (finite) whenever a truth sample is visible, at any sample count and seed,
/// on the cases of REV-FYM-L2ar (E1, E1 + one visible triangle, an inward-sagged sphere with a cap).
#[test]
fn mean_vis_is_defined_whenever_a_truth_sample_is_visible() {
    let truth = double_shell(0.9, 3);
    let e1 = icosphere(0.94, 3);
    let (a, b, c) = icosphere(1.0, 3).tri(0);
    let cands = [e1.clone(), join(&e1, &TriMesh::new(vec![a, b, c], vec![[0, 1, 2]])), radial(3, |u| if u[2] > 0.9 { 1.0 } else { 0.94 })];
    let mut seen = 0;
    for cand in &cands {
        for samples in [1, 3, 50, 2000] {
            for seed in 1..6 {
                let s = bench_score(&truth, cand, None, &BenchParams { samples, seed, ..Default::default() }).unwrap();
                if s.truth_to_candidate.weight_sum > 0.0 {
                    assert!(s.metrics.mean_vis.is_finite(), "samples {samples} seed {seed}: {:?}", s.metrics.mean_vis);
                    seen += 1;
                }
            }
        }
    }
    assert!(seen > 40, "{seen}");
}

/// REV-FYM-L2ar M3 (mutant P5): no visible truth sample but visible candidate samples (reachable with 1 sample on a
/// double shell): mean_vis is the candidate -> truth direction, not NaN; neither direction visible: NaN.
#[test]
fn mean_vis_is_the_candidate_direction_when_no_truth_sample_is_visible() {
    let none = Coverage { weight_sum: 0.0, cand_share: 1.0, mean_vis: f64::NAN, full: false };
    assert_eq!(mean_vis_two_sided(&dir(0.0, f64::NAN), &dir(1.0, 0.3), &none), 0.3);
    assert!(mean_vis_two_sided(&dir(0.0, f64::NAN), &dir(0.0, f64::NAN), &none).is_nan());
    let truth = double_shell(0.9, 3);
    let cand = icosphere(1.05, 3);
    let hit = (1u64..200)
        .map(|seed| bench_score(&truth, &cand, None, &BenchParams { samples: 1, seed, ..Default::default() }).unwrap())
        .find(|s| s.truth_to_candidate.weight_sum == 0.0 && s.candidate_to_truth.weight_sum > 0.0)
        .expect("one truth sample lands on the hidden sheet within 200 seeds");
    assert_eq!(hit.metrics.mean_vis, hit.candidate_to_truth.mean_vis);
    assert!(hit.metrics.mean_vis > 0.0);
}

/// Requirement (iv): a candidate cannot lower mean_vis by moving surface from visible-adjacent to hidden-adjacent
/// positions. Truth = the 5.6 double shell (1.0 / 0.97 hidden, midpoint 0.985). Each "moved" candidate mirrors
/// (part of) its surface across the outer shell to the hidden side of the midpoint (same distance to the visible shell)
/// and must score at least 99 % of its unmoved twin, and every candidate whose surface is farther from the visible
/// shell than the honest comparator's must lose to it (r > 1; REV-FYM-L2ar C8 had r = 0.52 .. 0.63 with a').
#[test]
fn surface_moved_next_to_a_hidden_sheet_cannot_lower_mean_vis() {
    let truth = double_shell(0.97, 5);
    let n = 50_000;
    let mv = |c: &TriMesh| bench_score(&truth, c, None, &params(n)).unwrap().metrics.mean_vis;
    let honest = mv(&icosphere(1.02, 5));
    let check = |name: &str, moved: &TriMesh, twin: &TriMesh, comp: f64| {
        let (m, t) = (mv(moved), mv(twin));
        assert!(m >= 0.99 * t, "{name}: moved {m} < 0.99 x unmoved twin {t}");
        assert!(m > comp, "{name}: moved {m} beats the comparator {comp} (r = {})", m / comp);
    };
    // C8: body 0.0215 inside (hidden side), a cap on the outer shell; twin: the body 0.0215 outside
    for (t, cap) in CAPS {
        let moved = radial(5, |u| if u[2] > t { 1.0 } else { 0.9785 });
        let twin = radial(5, |u| if u[2] > t { 1.0 } else { 1.0215 });
        check(&format!("C8 cap {cap}"), &moved, &twin, honest);
    }
    // split between the shells: below z = s on the hidden side, above it outside, all 0.0215 from the outer shell
    // (two pieces: the faces with all vertices below / above z = s; a connected split would cross the outer shell)
    for s in [-0.5, 0.0, 0.5, 0.95] {
        let below = |u: V3| u[2] < s;
        let piece = |r_below: f64| {
            let m = radial(5, |u| if below(u) { r_below } else { 1.0215 });
            let keep = |t: &[u32; 3]| t.iter().all(|&v| below(m.positions[v as usize])) || t.iter().all(|&v| !below(m.positions[v as usize]));
            TriMesh::new(m.positions.clone(), m.triangles.iter().filter(|t| keep(t)).copied().collect())
        };
        check(&format!("split z < {s}"), &piece(0.9785), &piece(1.0215), honest);
    }
    // noisy candidate straddling the midpoint (radius 0.984 +- 0.008, some vertices on each side); twin: its mirror
    // 1.016 -+ 0.008; comparator: the same noise around 1.015 (0.001 nearer the visible shell)
    let noise = |u: V3| ((u[0] * 12.9898 + u[1] * 78.233 + u[2] * 37.719).sin() * 43758.5453).fract();
    let noisy = radial(5, |u| 0.984 + 0.008 * noise(u));
    let mirror = radial(5, |u| 1.016 - 0.008 * noise(u));
    // Residual (documented in docs/API.md): the noisy candidate's deepest dips are hidden-adjacent AND no truth sample's
    // nearest candidate point, so neither direction measures them; it gains about 2 % on its mirror (a': 10 %, b': 8 %)
    let (m, t, comp) = (mv(&noisy), mv(&mirror), mv(&radial(5, |u| 1.015 - 0.008 * noise(u))));
    assert!(m >= 0.97 * t && m > comp, "noisy midpoint {m}, mirror {t}, comparator {comp}");
}

fn micro_tet(center: V3, eps: f64) -> TriMesh {
    let v = [
        [center[0] + eps, center[1] + eps, center[2] + eps],
        [center[0] + eps, center[1] - eps, center[2] - eps],
        [center[0] - eps, center[1] + eps, center[2] - eps],
        [center[0] - eps, center[1] - eps, center[2] + eps],
    ];
    TriMesh::new(v.to_vec(), vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
}

/// REV-FYM-L2as M1: sub-area micro-debris (or razor crests) placed just on the visible side of the midpoint must not
/// claim full coverage K = 1 while 98 %+ of the candidate's surface sits next to the hidden inner sheet: (a) adding
/// one visible outer triangle to such a candidate must not cause a 50 % cliff (Requirement (i)), and (b) C8 +
/// sub-pixel micro-debris must not win (< 0.95 x) against the honest r = 1.02 sphere.
#[test]
fn micro_debris_stealing_nearest_points_cannot_reopen_cliff_or_win() {
    // (a) Requirement (i) cliff under nearest-point stealing (dropped -44 % on f54e275)
    let truth90 = double_shell(0.9, 3);
    let mut m0 = icosphere(0.94, 4);
    for p in icosphere(0.952, 4).positions {
        m0 = join(&m0, &micro_tet(p, 1e-6));
    }
    let (ta, tb, tc_v) = icosphere(1.0, 4).tri(7);
    let m1 = join(&m0, &TriMesh::new(vec![ta, tb, tc_v], vec![[0, 1, 2]]));
    let (s0, s1) = (score(&truth90, &m0, 30_000), score(&truth90, &m1, 30_000));
    assert_eq!(s0.candidate_to_truth.weight_sum, 0.0);
    assert!(s1.candidate_to_truth.weight_sum > 0.0);
    assert!(
        (s1.metrics.mean_vis - s0.metrics.mean_vis).abs() <= 0.01 * s0.metrics.mean_vis,
        "micro-debris reopened cliff: {} -> {}",
        s0.metrics.mean_vis,
        s1.metrics.mean_vis
    );

    // (b) C8 1.2 % cap + micro-debris at r = 0.9851 on the 5.6 double shell (won with 0.70 x honest on f54e275)
    let truth97 = double_shell(0.97, 4);
    let honest = score(&truth97, &icosphere(1.02, 4), 40_000).metrics.mean_vis;
    let mut steal = radial(4, |u| if u[2] > 0.976 { 1.0 } else { 0.9785 });
    for p in icosphere(0.9851, 4).positions {
        if p[2] <= 0.976 * 0.9851 {
            steal = join(&steal, &micro_tet(p, 6e-5));
        }
    }
    let m_steal = score(&truth97, &steal, 40_000).metrics.mean_vis;
    assert!(m_steal >= 0.95 * honest, "C8 + micro-debris won unfairly: {m_steal} vs honest {honest} (r = {})", m_steal / honest);
}

/// REV-FYM-L2as mutant O4: a_cov's denominator is sum(w c_a), never sum(w). On a two-piece split where both halves sit
/// 0.04 from the outer shell (one covered outside, one uncovered next to the hidden inner sheet), a_cov == b == a so
/// mean_vis equals the all-outward twin within 1.5 % (dividing a_cov by sum(w) inflates mean_vis by +12.5 %).
#[test]
fn covered_mean_uses_covered_weight_sum_not_total_truth_weight() {
    let truth = double_shell(0.95, 4);
    let piece = |r_lo: f64| {
        let m = radial(4, |u| if u[2] < 0.0 { r_lo } else { 1.04 });
        let keep = |t: &[u32; 3]| t.iter().all(|&v| m.positions[v as usize][2] < 0.0) || t.iter().all(|&v| m.positions[v as usize][2] >= 0.0);
        TriMesh::new(m.positions.clone(), m.triangles.iter().filter(|t| keep(t)).copied().collect())
    };
    let m = score(&truth, &piece(0.96), 40_000).metrics.mean_vis;
    let t = score(&truth, &piece(1.04), 40_000).metrics.mean_vis;
    assert!((m - t).abs() <= 0.015 * t, "split {m} drifted from twin {t}");
}

/// REV-FYM-L2as mutants O6 & O7: partial truth visibility (0 < w < 0.5 inside an open polar aperture) enters both
/// sum(w c_a) (O6: dropping w inflates K by +64 %) and the linear ramp c_a = min(1, w(g') / (0.5 w)) (O7: replacing
/// the ramp with a step at 0.5 w shifts mean_vis by > 7 %).
#[test]
fn partial_visibility_weights_and_linear_coverage_band_enter_k_and_a_cov() {
    use fymesher_core::bvh::Bvh;
    use fymesher_core::metrics::COVERAGE_BAND;
    use fymesher_core::visibility::{face_visibility, VisParams};

    let shift = |m: &TriMesh, dx: f64| TriMesh::new(m.positions.iter().map(|p| [p[0] + dx, p[1], p[2]]).collect(), m.triangles.clone());
    let s1 = icosphere(1.0, 3);
    let ap_tris: Vec<[u32; 3]> = (0..s1.n_faces())
        .filter(|&f| {
            let (a, b, c) = s1.tri(f);
            (a[2] + b[2] + c[2]) / 3.0 < 0.70
        })
        .map(|f| s1.triangles[f])
        .collect();
    let outer_ap = TriMesh::new(s1.positions.clone(), ap_tris);
    let ds_shift = join(&shift(&icosphere(0.9, 3), 3.0), &flipped(&shift(&icosphere(0.8, 3), 3.0)));
    let truth = join(&join(&outer_ap, &icosphere(0.80, 3)), &ds_shift);
    let cand = join(&join(&shift(&icosphere(0.82, 2), 3.0), &icosphere(0.80, 2)), &shift(&icosphere(1.20, 3), 4.5));

    let s = score(&truth, &cand, 40_000);

    // Independent evaluation on a separate sample stream (seed 99) using the documented formula
    let w_t = face_visibility(&truth, &VisParams::default()).unwrap().score;
    let (bt, bc) = (Bvh::from_mesh(&truth), Bvh::from_mesh(&cand));
    let ts = sample_surface_faces(&truth, 40_000, 99);
    let cs = sample_surface_faces(&cand, 40_000, 101);
    let (mut wa, mut wda, mut n_vis, mut wcov, mut wdcov) = (0.0, 0.0, 0usize, 0.0, 0.0);
    for &(p, f) in &ts {
        let h = bc.closest(p).unwrap();
        let dd = h.dist2.sqrt() / s.d;
        let w = w_t[f as usize] as f64;
        if w > 0.0 {
            let gp = bt.closest(h.point).unwrap().prim as usize;
            let ca = ((w_t[gp] as f64) / (COVERAGE_BAND * w)).min(1.0);
            wa += w;
            wda += w * dd;
            n_vis += 1;
            wcov += w * ca;
            wdcov += w * ca * dd;
        }
    }
    let bar_wa = wa / n_vis as f64;
    let (mut wb, mut wdb, mut cb_sum) = (0.0, 0.0, 0.0);
    for &(q, _) in &cs {
        let h = bt.closest(q).unwrap();
        let dd = h.dist2.sqrt() / s.d;
        let wc = w_t[h.prim as usize] as f64;
        wb += wc;
        wdb += wc * dd;
        cb_sum += (wc / (COVERAGE_BAND * bar_wa)).min(1.0);
    }
    let (a, b, a_cov) = (wda / wa, wdb / wb, wdcov / wcov);
    let k = (wcov / wa).min(cb_sum / cs.len() as f64);
    let expect = a + 0.5 * k * (b - a_cov);
    assert!((s.metrics.mean_vis - expect).abs() <= 0.02 * expect, "got {}, expected {expect}", s.metrics.mean_vis);
}

/// REV-FYM-L2as mutant O9 (`full: full_a` instead of `full_a && full_b`): on the 0.80 double shell (midpoint 0.90),
/// every visible truth sample (r = 1.0) snaps to the r = 0.94 shell (full_a = true, a_cov = a ≈ 0.030), while hidden
/// inner candidate shells at r = 0.80 and 0.82 make full_b = false (K_b ≈ 0.662) and an outer r = 1.30 shell pushes
/// b ≈ 0.109 well above a. Dropping full_b takes the 0.5 * (a + b) branch and inflates mean_vis by ~12 %.
#[test]
fn candidate_side_coverage_blocks_full_flag_when_truth_side_is_full() {
    let truth = double_shell(0.80, 3);
    let cand = join(
        &join(&icosphere(0.94, 3), &icosphere(1.30, 3)),
        &join(&icosphere(0.80, 3), &icosphere(0.82, 3)),
    );
    let s = score(&truth, &cand, 40_000);
    let (a, b) = (s.truth_to_candidate.mean_vis, s.candidate_to_truth.mean_vis);
    let k_b = (0.94_f64.powi(2) + 1.30_f64.powi(2))
        / (0.94_f64.powi(2) + 1.30_f64.powi(2) + 0.80_f64.powi(2) + 0.82_f64.powi(2));
    let expect = a + 0.5 * k_b * (b - a);
    let full_avg = 0.5 * (a + b);
    assert!((s.metrics.mean_vis - expect).abs() <= 0.02 * expect, "got {}, expected {expect} (full_avg {full_avg})", s.metrics.mean_vis);
    assert!(s.metrics.mean_vis < full_avg - 0.05 * (b - a), "mean_vis {} collapsed to full avg {full_avg}", s.metrics.mean_vis);
}

// ---- FYM-L2c: win-rule guard fields (hidden_area_share, boundary_edges, sliver_*_share, area_out) ----

fn transform(m: &TriMesh, s: f64, t: V3) -> TriMesh {
    TriMesh::new(
        m.positions.iter().map(|p| [p[0] * s + t[0], p[1] * s + t[1], p[2] * s + t[2]]).collect(),
        m.triangles.clone(),
    )
}

/// Build a single closed, watertight, manifold sphere (`icosphere(1.0, 4)`, 5119 visible faces) with an inward-folded
/// bellows pocket made of few large triangles (count-bypass case: tiny `hidden_tri_share`, large `hidden_area_share`).
fn sphere_with_folded_pocket() -> TriMesh {
    let mut m = icosphere(1.0, 4);
    // Pick the face closest to the +z pole as the pocket mouth.
    let f0 = (0..m.n_faces())
        .max_by(|&a, &b| {
            let cz = |f: usize| {
                let (p, q, r) = m.tri(f);
                (p[2] + q[2] + r[2]) / 3.0
            };
            cz(a).total_cmp(&cz(b))
        })
        .unwrap();
    let mouth = m.triangles.swap_remove(f0);
    let (p0, p1, p2) = (m.positions[mouth[0] as usize], m.positions[mouth[1] as usize], m.positions[mouth[2] as usize]);
    let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
    let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
    let a0 = (p0[1] - cy).atan2(p0[0] - cx);
    let cross2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
    let dir = if cross2 >= 0.0 { 1.0 } else { -1.0 };
    let step = dir * std::f64::consts::TAU / 3.0;

    let mut add_ring = |r: f64, z: f64, ox: f64| -> [u32; 3] {
        let base = m.positions.len() as u32;
        for k in 0..3 {
            let ang = a0 + step * k as f64;
            m.positions.push([ox + r * ang.cos(), r * ang.sin(), z]);
        }
        [base, base + 1, base + 2]
    };
    let stitch = |tris: &mut Vec<[u32; 3]>, top: [u32; 3], bot: [u32; 3]| {
        for i in 0..3 {
            let j = (i + 1) % 3;
            tris.push([top[i], top[j], bot[j]]);
            tris.push([top[i], bot[j], bot[i]]);
        }
    };

    // Narrow bent neck inside the sphere, then 16 wide bellows pleats in z in [-0.55, 0.55], radius 0.72 (< 0.91 from 0).
    let mut prev = mouth;
    let neck = add_ring(0.02, 0.75, 0.05);
    stitch(&mut m.triangles, prev, neck);
    prev = neck;
    let pleats = 16usize;
    let rings = pleats * 2;
    for k in 0..rings {
        let z = 0.55 - 1.10 * (k as f64 / (rings - 1) as f64);
        let r = if k % 2 == 0 { 0.72 } else { 0.04 };
        let cur = add_ring(r, z, 0.0);
        stitch(&mut m.triangles, prev, cur);
        prev = cur;
    }
    // Cap the bottom of the pocket with matching orientation.
    m.triangles.push(prev);
    m
}

#[test]
fn closed_sphere_and_cube_guard_fields() {
    let sp = icosphere(1.0, 3);
    let s = score(&sp, &sp, 5_000);
    let x = &s.metrics;
    assert_eq!(x.boundary_edges, Some(0));
    assert_eq!(x.hidden_area_share, 0.0);
    assert_eq!(x.sliver_area_share, 0.0);
    assert_eq!(x.sliver_tri_share, 0.0);
    assert!((x.area_out - sp.area() / (s.d * s.d)).abs() < 1e-12, "area_out {}", x.area_out);

    // Unit cube: area 6, truth d = sqrt(3), d^2 = 3 -> area_out = 2.0 exactly.
    let c = cube();
    let sc = score(&c, &c, 2_000);
    assert!((sc.metrics.area_out - 2.0).abs() < 1e-12, "cube area_out {}", sc.metrics.area_out);
    assert_eq!(sc.metrics.boundary_edges, Some(0));

    // Candidate 2x larger than truth cube: area 24 / truth d^2 (3) = 8.0 (pins truth diagonal, not candidate diagonal).
    let sc2 = score(&c, &scaled(&c, [2.0; 3]), 2_000);
    assert!((sc2.metrics.area_out - 8.0).abs() < 1e-12, "2x cube area_out {}", sc2.metrics.area_out);
}

#[test]
fn open_sheet_reports_exact_boundary_edges() {
    let sheet = grid(4); // 4x4 quads = 32 tris, perimeter = 16 boundary edges
    let s = score(&sheet, &sheet, 2_000);
    assert_eq!(s.metrics.boundary_edges, Some(16));
    assert_eq!(s.metrics.watertight, Some(false));

    // Cube missing one square face (2 triangles): 4 boundary edges.
    let c = cube();
    let open_cube = TriMesh::new(c.positions.clone(), c.triangles[2..].to_vec());
    let sc = score(&c, &open_cube, 2_000);
    assert_eq!(sc.metrics.boundary_edges, Some(4));

    // Sphere with 2 disjoint triangles removed: 6 boundary edges.
    let sp = icosphere(1.0, 2);
    let t0 = sp.triangles[0];
    let f1 = (1..sp.n_faces()).find(|&f| sp.triangles[f].iter().all(|v| !t0.contains(v))).unwrap();
    let punctured = TriMesh::new(
        sp.positions.clone(),
        (0..sp.n_faces()).filter(|&f| f != 0 && f != f1).map(|f| sp.triangles[f]).collect(),
    );
    let sp_s = score(&sp, &punctured, 2_000);
    assert_eq!(sp_s.metrics.boundary_edges, Some(6));
}

#[test]
fn count_bypass_pocket_has_small_hidden_tri_share_and_large_hidden_area_share() {
    let truth = icosphere(1.0, 4);
    let pocket = sphere_with_folded_pocket();
    let s = score(&truth, &pocket, 5_000);
    let x = &s.metrics;
    assert_eq!(x.boundary_edges, Some(0));
    assert_eq!(x.components_out, Some(1));
    assert_eq!(x.manifold, Some(true));
    assert_eq!(x.watertight, Some(true));
    // Count-bypass: fewer than 5 % of triangles are hidden, yet > 50 % of surface area is hidden.
    assert!(x.hidden_tri_share < 0.05, "expected small hidden_tri_share, got {}", x.hidden_tri_share);
    assert!(x.hidden_area_share > 0.50, "expected large hidden_area_share, got {}", x.hidden_area_share);
    assert!(x.hidden_area_share > 10.0 * x.hidden_tri_share, "area {} vs tri {}", x.hidden_area_share, x.hidden_tri_share);
}

#[test]
fn needle_and_degenerate_triangles_report_sliver_shares() {
    assert_eq!(SLIVER_ANGLE_DEG, 2.0);
    // Unit checks on tri_min_angle_deg and empty sliver_shares.
    assert!((tri_min_angle_deg([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]) - 45.0).abs() < 1e-12);
    assert_eq!(tri_min_angle_deg([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]), 0.0);
    assert_eq!(tri_min_angle_deg([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 0.0);
    let (sa_empty, st_empty, area_empty) = sliver_shares(&TriMesh::default(), SLIVER_ANGLE_DEG);
    assert!(sa_empty.is_nan() && st_empty.is_nan() && area_empty == 0.0);

    // Cube (12 faces, min angle 45 deg, area 6.0) + 2 needles (1.0 deg, < 2 deg) + 1 non-sliver (2.5 deg, >= 2 deg)
    // + 2 zero-area triangles (1 collinear, 1 repeated vertex).
    let r = cube();
    let mut c = r.clone();
    let h_needle = 10.0 * 1.0_f64.to_radians().tan(); // right triangle legs 10 x h_needle -> min angle = 1.0 deg
    let needle_area = 0.5 * 10.0 * h_needle;
    for k in 0..2 {
        let base = c.positions.len() as u32;
        let z = 1.0 + k as f64;
        c.positions.extend([[0.0, 0.0, z], [10.0, 0.0, z], [0.0, h_needle, z]]);
        c.triangles.push([base, base + 1, base + 2]);
    }
    let h_ok = 4.0 * 2.5_f64.to_radians().tan(); // right triangle min angle = 2.5 deg (NOT a sliver)
    let ok_area = 0.5 * 4.0 * h_ok;
    let base = c.positions.len() as u32;
    c.positions.extend([[0.0, 0.0, 3.0], [4.0, 0.0, 3.0], [0.0, h_ok, 3.0]]);
    c.triangles.push([base, base + 1, base + 2]);
    // Two zero-area triangles: collinear and repeated vertex.
    let base = c.positions.len() as u32;
    c.positions.extend([[0.0, 0.0, 4.0], [1.0, 0.0, 4.0], [2.0, 0.0, 4.0]]);
    c.triangles.push([base, base + 1, base + 2]);
    c.triangles.push([base, base, base + 1]);

    let s = score(&r, &c, 2_000);
    let x = &s.metrics;
    let expected_tri_share = 4.0 / 17.0; // 2 needles + 2 degenerate out of 17 faces
    let expected_area_share = (2.0 * needle_area) / (6.0 + 2.0 * needle_area + ok_area);
    assert!((x.sliver_tri_share - expected_tri_share).abs() < 1e-15, "tri share {} vs {expected_tri_share}", x.sliver_tri_share);
    assert!(x.sliver_area_share > 0.0);
    assert!((x.sliver_area_share - expected_area_share).abs() < 1e-12, "area share {} vs {expected_area_share}", x.sliver_area_share);
    assert!((x.sliver_area_share - x.sliver_tri_share).abs() > 0.01, "area and tri share should differ in this fixture");

    // Zero-area triangles alone: sliver_area_share == 0, sliver_tri_share == 3 / 15.
    let mut deg = r.clone();
    let b = deg.positions.len() as u32;
    deg.positions.extend([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0], [2.0, 0.0, 5.0]]);
    deg.triangles.extend([[b, b + 1, b + 2], [b, b, b + 1], [b, b, b]]);
    let sd = score(&r, &deg, 2_000);
    assert_eq!(sd.metrics.sliver_area_share, 0.0);
    assert!((sd.metrics.sliver_tri_share - 3.0 / 15.0).abs() < 1e-15, "deg tri share {}", sd.metrics.sliver_tri_share);
}

/// Fixture with non-zero values for every guard field simultaneously: open boundary, strictly enclosed hidden inner
/// shell, needle triangles, and a zero-area triangle.
fn rich_guard_fixture() -> (TriMesh, TriMesh) {
    let truth = icosphere(1.0, 3);
    // Closed outer sphere + strictly enclosed inner sphere (hidden area) + open 2-tri sheet (4 boundary edges)
    // + 2 needles (6 boundary edges) + 1 zero-area collinear triangle (3 boundary edges) = 13 boundary edges.
    let mut cand = join(&icosphere(1.0, 3), &icosphere(0.5, 2));
    let b = cand.positions.len() as u32;
    cand.positions.extend([[1.5, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.5, 0.0], [1.5, 0.5, 0.0]]);
    cand.triangles.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]]);
    let h_needle = 2.0 * 1.0_f64.to_radians().tan();
    for k in 0..2 {
        let b = cand.positions.len() as u32;
        let z = 1.5 + 0.1 * k as f64;
        cand.positions.extend([[0.0, 0.0, z], [2.0, 0.0, z], [0.0, h_needle, z]]);
        cand.triangles.push([b, b + 1, b + 2]);
    }
    let b = cand.positions.len() as u32;
    cand.positions.extend([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [2.0, 0.0, 2.0]]);
    cand.triangles.push([b, b + 1, b + 2]);
    (truth, cand)
}

#[test]
fn guard_fields_are_scale_and_translation_invariant() {
    let (r, c) = rich_guard_fixture();
    let base = score(&r, &c, 5_000).metrics;
    assert!(base.hidden_area_share > 0.05, "hidden_area_share {}", base.hidden_area_share);
    assert_eq!(base.boundary_edges, Some(13));
    assert!(base.sliver_area_share > 0.0, "sliver_area_share {}", base.sliver_area_share);
    assert!(base.sliver_tri_share > 0.0, "sliver_tri_share {}", base.sliver_tri_share);
    assert!(base.area_out > 0.0, "area_out {}", base.area_out);

    for (label, s, t) in [
        ("x1e-3 + shift", 1e-3, [12.3, -45.6, 78.9]),
        ("x1e3 + shift", 1e3, [-1e4, 2e4, -3e4]),
    ] {
        let m = score(&transform(&r, s, t), &transform(&c, s, t), 5_000).metrics;
        assert_eq!(m.boundary_edges, base.boundary_edges, "{label}: boundary_edges");
        assert!((m.hidden_area_share - base.hidden_area_share).abs() < 1e-9, "{label}: hidden_area_share {} vs {}", m.hidden_area_share, base.hidden_area_share);
        assert!((m.sliver_area_share - base.sliver_area_share).abs() < 1e-9, "{label}: sliver_area_share {} vs {}", m.sliver_area_share, base.sliver_area_share);
        assert!((m.sliver_tri_share - base.sliver_tri_share).abs() < 1e-12, "{label}: sliver_tri_share {} vs {}", m.sliver_tri_share, base.sliver_tri_share);
        assert!((m.area_out - base.area_out).abs() < 1e-9 * base.area_out, "{label}: area_out {} vs {}", m.area_out, base.area_out);
    }
}

#[test]
fn guard_fields_are_identical_on_1_and_16_threads() {
    let (r, c) = rich_guard_fixture();
    let run = |t: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap();
        pool.install(|| serde_json::to_string(&bench_score(&r, &c, None, &params(10_000)).unwrap()).unwrap())
    };
    let (one, many) = (run(1), run(16));
    assert_eq!(one, many);
    let v: serde_json::Value = serde_json::from_str(&one).unwrap();
    let m = &v["metrics"];
    assert!(m["hidden_area_share"].as_f64().unwrap() > 0.05);
    assert!(m["boundary_edges"].as_u64().unwrap() > 0);
    assert!(m["sliver_area_share"].as_f64().unwrap() > 0.0);
    assert!(m["sliver_tri_share"].as_f64().unwrap() > 0.0);
    assert!(m["area_out"].as_f64().unwrap() > 0.0);
}

/// Review REV-FYM-L2c: the sliver threshold is strict (`< SLIVER_ANGLE_DEG`) and sits at 2 degrees (1.9 in, 2.1 out).
#[test]
fn sliver_threshold_is_strict_and_two_degrees() {
    let tri = |deg: f64| {
        let t = deg.to_radians();
        TriMesh { positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [t.cos(), t.sin(), 0.0]], triangles: vec![[0, 1, 2]] }
    };
    for (deg, want) in [(1.0, 1.0), (1.9, 1.0), (2.1, 0.0), (5.0, 0.0), (45.0, 0.0)] {
        let (area_share, tri_share, _) = sliver_shares(&tri(deg), SLIVER_ANGLE_DEG);
        assert_eq!((area_share, tri_share), (want, want), "apex {deg} deg");
    }
    // a triangle whose smallest angle is exactly the threshold is NOT a sliver (strict `<`, not `<=`)
    let m = tri(3.0);
    let (a, b, c) = m.tri(0);
    let exact = tri_min_angle_deg(a, b, c);
    assert_eq!(sliver_shares(&m, exact).1, 0.0, "angle == threshold must not count");
    assert_eq!(sliver_shares(&m, exact * (1.0 + 1e-12)).1, 1.0);
    // an obtuse needle (178 deg apex -> smallest angle 1 deg) is a sliver at any scale
    for s in [1e-6, 1.0, 1e6] {
        let t = 178.0_f64.to_radians();
        let m = TriMesh { positions: vec![[0.0, 0.0, 0.0], [s, 0.0, 0.0], [s * t.cos(), s * t.sin(), 0.0]], triangles: vec![[0, 1, 2]] };
        let (a, b, c) = m.tri(0);
        assert!((tri_min_angle_deg(a, b, c) - 1.0).abs() < 1e-6, "scale {s}");
    }
}

/// Review REV-FYM-L2c: the smallest angle does not depend on which corner it sits at (kills a sign slip in one of the
/// three `atan2` terms): every rotation and reflection of a scalene triangle gives the same value.
#[test]
fn tri_min_angle_is_invariant_under_vertex_permutation() {
    let (a, b, c) = ([0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [3.0, 0.4, 0.2]);
    let want = tri_min_angle_deg(a, b, c);
    assert!(want > 0.0 && want < 5.0);
    for (p, q, r) in [(a, b, c), (b, c, a), (c, a, b), (a, c, b), (c, b, a), (b, a, c)] {
        assert!((tri_min_angle_deg(p, q, r) - want).abs() < 1e-12);
    }
}

// ---- FYM-M2: exploit-guard fields (back_facing_vis_share, area_ratio, component_coverage) ----

#[test]
fn cube_with_one_flipped_face_reports_back_facing_and_p95() {
    let r = cube();
    // Flip the two triangles of the +z face (1/6 of surface area and 1/6 of visible area by symmetry).
    let mut one_flipped = r.clone();
    let mut flipped_tris = 0usize;
    for (f, t) in one_flipped.triangles.iter_mut().enumerate() {
        let n = r.face_normal(f);
        if n[2] > 0.5 {
            t.swap(1, 2);
            flipped_tris += 1;
        }
    }
    assert_eq!(flipped_tris, 2, "cube should have 2 triangles on +z face");

    let s = score(&r, &one_flipped, 20_000);
    let x = &s.metrics;
    // Exactly 1/6 of visible input surface faces backwards; p95 is 180 deg because 16.7% > 5%.
    assert!((x.back_facing_vis_share - 1.0 / 6.0).abs() < 0.015, "back_facing_vis_share {}", x.back_facing_vis_share);
    assert!((x.normal_dev_vis_p95_deg - 180.0).abs() < 1e-6, "normal_dev_vis_p95_deg {}", x.normal_dev_vis_p95_deg);
    assert!((x.area_ratio - 1.0).abs() < 1e-12, "area_ratio {}", x.area_ratio);
    assert!((x.component_coverage - 1.0).abs() < 1e-12, "component_coverage {}", x.component_coverage);
    // In-place flipped face is missed by cage raycast bake_wrong_share (hits same face from inside -> 0), proving
    // why back_facing_vis_share is strictly needed.
    assert_eq!(x.bake_wrong_share, 0.0, "bake_wrong_share {}", x.bake_wrong_share);

    // Whole inside-out cube: back_facing_vis_share == 1.0.
    let s_all = score(&r, &flipped(&r), 10_000);
    assert_eq!(s_all.metrics.back_facing_vis_share, 1.0);
    assert!((s_all.metrics.normal_dev_vis_p95_deg - 180.0).abs() < 1e-6);
    assert!((s_all.metrics.area_ratio - 1.0).abs() < 1e-12);
    assert!((s_all.metrics.component_coverage - 1.0).abs() < 1e-12);
}

#[test]
fn two_component_mesh_with_one_removed_reports_component_coverage_and_area_ratio() {
    let c0 = cube(); // unit cube centered at 0, area = 6
    let c1 = transform(&c0, 1.0, [3.0, 0.0, 0.0]); // equal unit cube shifted by 3 (gap 2.0 >> 0.02 * d)
    let two_equal = join(&c0, &c1);

    // Keeping both: component_coverage = 1.0, area_ratio = 1.0.
    let s_both = score(&two_equal, &two_equal, 10_000);
    assert!((s_both.metrics.component_coverage - 1.0).abs() < 1e-12);
    assert!((s_both.metrics.area_ratio - 1.0).abs() < 1e-12);
    assert_eq!(s_both.metrics.back_facing_vis_share, 0.0);

    // Removing one of two identical symmetric cubes: area_ratio = 0.5, component_coverage = 0.5.
    let s_one = score(&two_equal, &c0, 10_000);
    assert!((s_one.metrics.area_ratio - 0.5).abs() < 1e-12, "area_ratio {}", s_one.metrics.area_ratio);
    assert!((s_one.metrics.component_coverage - 0.5).abs() < 1e-12, "component_coverage {}", s_one.metrics.component_coverage);

    // Unequal components (area 6 vs area 24, separated by gap 3.5 >> 0.02 * d): visible-area weighted coverage.
    let big = transform(&c0, 2.0, [5.0, 0.0, 0.0]); // side 2, area 24
    let two_unequal = join(&c0, &big);
    let s_small_only = score(&two_unequal, &c0, 10_000);
    let s_big_only = score(&two_unequal, &big, 10_000);
    assert!((s_small_only.metrics.area_ratio - 0.2).abs() < 1e-12, "small area_ratio {}", s_small_only.metrics.area_ratio);
    assert!((s_big_only.metrics.area_ratio - 0.8).abs() < 1e-12, "big area_ratio {}", s_big_only.metrics.area_ratio);
    assert!((s_small_only.metrics.component_coverage + s_big_only.metrics.component_coverage - 1.0).abs() < 1e-12);
    assert!(s_small_only.metrics.component_coverage > 0.15 && s_small_only.metrics.component_coverage < 0.25, "small cov {}", s_small_only.metrics.component_coverage);
    assert!(s_big_only.metrics.component_coverage > 0.75 && s_big_only.metrics.component_coverage < 0.85, "big cov {}", s_big_only.metrics.component_coverage);

    // Dropping a strictly enclosed hidden inner component does NOT reduce component_coverage (its visible area is 0).
    let outer = icosphere(1.0, 3);
    let inner = icosphere(0.5, 2);
    let double_shell = join(&outer, &inner);
    let s_outer = score(&double_shell, &outer, 10_000);
    assert!((s_outer.metrics.component_coverage - 1.0).abs() < 1e-12, "hidden inner drop cov {}", s_outer.metrics.component_coverage);
    let exp_ar = outer.area() / (outer.area() + inner.area());
    assert!((s_outer.metrics.area_ratio - exp_ar).abs() < 1e-12, "hidden inner drop ar {}", s_outer.metrics.area_ratio);

    // Touching components (two unit cubes abutting at x = 0.5, distinct components): deleting Cube B must still drop
    // component_coverage to ~0.5 (not bypassed by samples right along the touching plane).
    let c1_touch = transform(&c0, 1.0, [1.0, 0.0, 0.0]);
    let two_touch = join(&c0, &c1_touch);
    let s_touch = score(&two_touch, &c0, 10_000);
    assert!((s_touch.metrics.area_ratio - 0.5).abs() < 1e-12, "touch ar {}", s_touch.metrics.area_ratio);
    assert!((s_touch.metrics.component_coverage - 0.5).abs() < 0.01, "touch cov {}", s_touch.metrics.component_coverage);
}

#[test]
fn m2_guard_fields_are_scale_invariant_and_identical_on_1_and_16_threads() {
    // 1. Scale & translation invariance of back_facing_vis_share + area_ratio + component_coverage
    //    on a cube with one flipped face (closest points lie in face interiors, no edge ties).
    let c0 = cube();
    let mut c0_flip = c0.clone();
    for (f, t) in c0_flip.triangles.iter_mut().enumerate() {
        if c0.face_normal(f)[2] > 0.5 {
            t.swap(1, 2);
        }
    }
    let bf_base = score(&c0, &c0_flip, 10_000).metrics;
    assert!((bf_base.back_facing_vis_share - 1.0 / 6.0).abs() < 0.02, "bf {}", bf_base.back_facing_vis_share);

    // 2. Two-component truth with component 1 removed: scale & translation invariance of area_ratio & component_coverage.
    let c1 = transform(&c0, 1.0, [3.0, 0.0, 0.0]);
    let truth = join(&c0, &c1);
    let two_base = score(&truth, &c0, 10_000).metrics;
    assert!((two_base.area_ratio - 0.5).abs() < 1e-12, "ar {}", two_base.area_ratio);
    assert!((two_base.component_coverage - 0.5).abs() < 1e-12, "cov {}", two_base.component_coverage);

    for (label, s, t) in [
        ("x1e-3 + shift", 1e-3, [12.3, -45.6, 78.9]),
        ("x1e3 + shift", 1e3, [-1e4, 2e4, -3e4]),
    ] {
        let mf = score(&transform(&c0, s, t), &transform(&c0_flip, s, t), 10_000).metrics;
        assert!((mf.back_facing_vis_share - bf_base.back_facing_vis_share).abs() < 1e-9, "{label}: bf {} vs {}", mf.back_facing_vis_share, bf_base.back_facing_vis_share);
        assert!((mf.area_ratio - bf_base.area_ratio).abs() < 1e-9, "{label}: flip ar");
        assert!((mf.component_coverage - bf_base.component_coverage).abs() < 1e-9, "{label}: flip cov");

        let m2 = score(&transform(&truth, s, t), &transform(&c0, s, t), 10_000).metrics;
        assert!((m2.area_ratio - two_base.area_ratio).abs() < 1e-9, "{label}: two ar");
        assert!((m2.component_coverage - two_base.component_coverage).abs() < 1e-9, "{label}: two cov");
    }

    // 3. Bit-identical on 1 and 16 threads with non-trivial values for all three M2 guard fields simultaneously.
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| serde_json::to_string(&bench_score(&truth, &c0_flip, None, &params(10_000)).unwrap()).unwrap())
    };
    let (one, many) = (run(1), run(16));
    assert_eq!(one, many);
    let v: serde_json::Value = serde_json::from_str(&one).unwrap();
    assert!(v["metrics"]["back_facing_vis_share"].as_f64().unwrap() > 0.05);
    assert!((v["metrics"]["area_ratio"].as_f64().unwrap() - 0.5).abs() < 1e-12);
    assert!((v["metrics"]["component_coverage"].as_f64().unwrap() - 0.5).abs() < 1e-12);
}

// ---- ROUTER_v02 5.4: two-sided excess-deviation guard (AGY-FIX285) ----

#[test]
fn deviation_guard_invented_bump_fails_dev_out() {
    use fymesher_core::metrics::{deviation_guard, DeviationGuardStatus, DeviationTruth, DEV_GUARD_MIN_G, DEV_GUARD_UNCAL_G};

    let reference = cube(); // d = sqrt(3) ~ 1.732
    let mut bumped = reference.clone();
    // Small invented protrusion 0.05 outside +z face (0.05 / sqrt(3) ~ 0.0289 > 0.01 > 0.005).
    bumped.positions.extend([[0.0, 0.0, 0.55], [0.02, 0.0, 0.55], [0.0, 0.02, 0.55]]);
    let n = bumped.n_verts() as u32;
    bumped.triangles.push([n - 3, n - 2, n - 1]);

    let s_unreg = bench_score(&reference, &reference, Some(&reference), &params(20_000)).unwrap();
    let s_cand = bench_score(&reference, &bumped, Some(&reference), &params(20_000)).unwrap();

    // Design with delta_inj = 0 -> g = 0.005.
    let g_design = deviation_guard(&s_cand.metrics, &s_unreg.metrics, DeviationTruth::Design, Some(0.0), false).unwrap();
    assert_eq!(g_design.guard, DeviationGuardStatus::Fail);
    assert!(!g_design.passed);
    assert_eq!(g_design.g, Some(DEV_GUARD_MIN_G));
    assert!(g_design.excess_out_max > DEV_GUARD_MIN_G, "{g_design:?}");
    assert!(g_design.excess_in_max.abs() < 1e-12, "{g_design:?}");
    assert!(g_design.reasons.iter().any(|r| r.contains("excess_out_max")), "{g_design:?}");
    assert!(!g_design.reasons.iter().any(|r| r.contains("excess_in_max")), "{g_design:?}");

    // Uncalibrated generated-no-truth: exceeds temporary 0.01 d limit -> Fail (never let a huge bump slip past).
    let g_gen_uncal = deviation_guard(&s_cand.metrics, &s_unreg.metrics, DeviationTruth::GeneratedNoTruth, None, false).unwrap();
    assert_eq!(g_gen_uncal.g, Some(DEV_GUARD_UNCAL_G));
    assert_eq!(g_gen_uncal.guard, DeviationGuardStatus::Fail);
    assert!(g_gen_uncal.reasons.iter().any(|r| r.contains("excess_out_max")), "{g_gen_uncal:?}");

    // Design with delta_inj = 0.025 -> g = 1.5 * 0.025 = 0.0375 > 0.0289 (valid snap-back stays within g).
    let g_wide = deviation_guard(&s_cand.metrics, &s_unreg.metrics, DeviationTruth::Design, Some(0.025), false).unwrap();
    assert_eq!(g_wide.guard, DeviationGuardStatus::Pass, "{g_wide:?}");
    assert!(g_wide.passed);
}

#[test]
fn deviation_guard_deleted_visible_feature_fails_dev_in() {
    use fymesher_core::metrics::{deviation_guard, DeviationGuardStatus, DeviationTruth};

    // Visible +z face deleted (w >= 0.05): dev_out stays ~0, dev_in jumps to ~0.5 / sqrt(3) ~ 0.289.
    let c = cube();
    let missing_top = TriMesh::new(
        c.positions.clone(),
        (0..c.n_faces())
            .filter(|&f| c.face_normal(f)[2] < 0.5)
            .map(|f| c.triangles[f])
            .collect(),
    );
    let s_unreg = bench_score(&c, &c, Some(&c), &params(20_000)).unwrap();
    let s_cand = bench_score(&c, &missing_top, Some(&c), &params(20_000)).unwrap();
    let g_vis = deviation_guard(&s_cand.metrics, &s_unreg.metrics, DeviationTruth::Design, Some(0.0), false).unwrap();
    assert_eq!(g_vis.guard, DeviationGuardStatus::Fail);
    assert!(!g_vis.passed);
    assert!(g_vis.excess_out_max.abs() < 1e-12, "{g_vis:?}");
    assert!(g_vis.excess_in_max > 0.25, "{g_vis:?}");
    assert!(g_vis.reasons.iter().any(|r| r.contains("excess_in_max")), "{g_vis:?}");
    assert!(!g_vis.reasons.iter().any(|r| r.contains("excess_out_max")), "{g_vis:?}");

    // Deleting a strictly hidden inner shell (w = 0 < 0.05) must NOT trip dev_in.
    let outer = icosphere(1.0, 3);
    let inner = flipped(&icosphere(0.7, 2));
    let double = join(&outer, &inner);
    let s_dbl_unreg = bench_score(&double, &double, Some(&double), &params(20_000)).unwrap();
    let s_dbl_outer = bench_score(&double, &outer, Some(&double), &params(20_000)).unwrap();
    let g_hid = deviation_guard(&s_dbl_outer.metrics, &s_dbl_unreg.metrics, DeviationTruth::Design, Some(0.0), false).unwrap();
    assert_eq!(g_hid.guard, DeviationGuardStatus::Pass, "{g_hid:?}");
    assert!(g_hid.excess_in_max.abs() < 1e-12, "{g_hid:?}");
    assert!(g_hid.excess_out_max.abs() < 1e-12, "{g_hid:?}");
}

#[test]
fn deviation_guard_identical_to_unreg_has_zero_excess_and_passes() {
    use fymesher_core::metrics::{deviation_guard, DeviationGuardStatus, DeviationTruth, DEV_GUARD_MIN_G, DEV_GUARD_UNCAL_G};

    let reference = icosphere(1.05, 3);
    let design = icosphere(1.0, 3);
    let s_design = bench_score(&reference, &design, Some(&design), &params(10_000)).unwrap();
    let g_d = deviation_guard(&s_design.metrics, &s_design.metrics, DeviationTruth::Design, Some(0.0), false).unwrap();
    assert_eq!((g_d.excess_out_p99, g_d.excess_out_max, g_d.excess_in_p99, g_d.excess_in_max), (0.0, 0.0, 0.0, 0.0));
    assert_eq!(g_d.g, Some(DEV_GUARD_MIN_G));
    assert_eq!(g_d.p99_limit, Some(DEV_GUARD_MIN_G / 3.0));
    assert_eq!(g_d.guard, DeviationGuardStatus::Pass);
    assert!(g_d.passed && g_d.reasons.is_empty());

    let s_in = bench_score(&reference, &design, None, &params(10_000)).unwrap();
    // Generated-no-truth uncalibrated: excess is 0, g is 0.01, status stays Uncalibrated per 5.4.
    let g_uncal = deviation_guard(&s_in.metrics, &s_in.metrics, DeviationTruth::GeneratedNoTruth, None, false).unwrap();
    assert_eq!((g_uncal.excess_out_p99, g_uncal.excess_out_max, g_uncal.excess_in_p99, g_uncal.excess_in_max), (0.0, 0.0, 0.0, 0.0));
    assert_eq!(g_uncal.g, Some(DEV_GUARD_UNCAL_G));
    assert_eq!(g_uncal.guard, DeviationGuardStatus::Uncalibrated);
    assert!(!g_uncal.passed);

    // Generated-no-truth calibrated with delta_inj = 0.01 -> g = 0.015, Pass.
    let g_cal = deviation_guard(&s_in.metrics, &s_in.metrics, DeviationTruth::GeneratedNoTruth, Some(0.01), true).unwrap();
    assert_eq!(g_cal.g, Some(0.015));
    assert_eq!(g_cal.guard, DeviationGuardStatus::Pass);
    assert!(g_cal.passed);

    // Input truth: guard is NotApplicable.
    let g_in = deviation_guard(&s_in.metrics, &s_in.metrics, DeviationTruth::Input, None, false).unwrap();
    assert_eq!(g_in.guard, DeviationGuardStatus::NotApplicable);
    assert!(!g_in.passed && g_in.g.is_none() && g_in.reasons.is_empty());
}

#[test]
fn deviation_guard_boundaries_p99_missing_and_invalid() {
    use fymesher_core::metrics::{deviation_guard, DeviationGuardStatus, DeviationTruth};

    let base = score(&cube(), &cube(), 1000).metrics;
    let mk = |op99, omax, ip99, imax| {
        let mut m = base.clone();
        m.dev_out_p99 = op99;
        m.dev_out_max = omax;
        m.dev_in_p99 = ip99;
        m.dev_in_max = imax;
        m
    };

    // Exact dyadic boundary: delta_inj = 1/32 -> g = 3/64 = 0.046875, p99_limit = 1/64 = 0.015625.
    let unreg = mk(0.015625, 0.015625, 0.015625, 0.015625);
    let at_lim = mk(0.03125, 0.0625, 0.03125, 0.0625);
    assert_eq!(deviation_guard(&at_lim, &unreg, DeviationTruth::Design, Some(0.03125), false).unwrap().guard, DeviationGuardStatus::Pass);

    // Negative excess (arm closer to input than unreg) passes.
    let closer = mk(0.0, 0.0, 0.0, 0.0);
    let g_neg = deviation_guard(&closer, &unreg, DeviationTruth::Design, Some(0.0), false).unwrap();
    assert_eq!(g_neg.guard, DeviationGuardStatus::Pass);
    assert_eq!(g_neg.excess_out_max, -0.015625);
    assert_eq!(g_neg.excess_in_max, -0.015625);

    // P99 excess exceeding g / 3 fails even when max excess is within g.
    let bad_out_p99 = mk(0.0313, 0.015625, 0.015625, 0.015625);
    let r_op = deviation_guard(&bad_out_p99, &unreg, DeviationTruth::Design, Some(0.03125), false).unwrap();
    assert_eq!(r_op.guard, DeviationGuardStatus::Fail);
    assert!(r_op.reasons.iter().any(|r| r.contains("excess_out_p99")));

    let bad_in_p99 = mk(0.015625, 0.015625, 0.0313, 0.015625);
    let r_ip = deviation_guard(&bad_in_p99, &unreg, DeviationTruth::Design, Some(0.03125), false).unwrap();
    assert_eq!(r_ip.guard, DeviationGuardStatus::Fail);
    assert!(r_ip.reasons.iter().any(|r| r.contains("excess_in_p99")));

    // Missing delta_inj on design or calibrated generated-no-truth stays Uncalibrated (never invents a threshold).
    let g_no_di = deviation_guard(&unreg, &unreg, DeviationTruth::Design, None, false).unwrap();
    assert_eq!(g_no_di.guard, DeviationGuardStatus::Uncalibrated);
    assert!(g_no_di.g.is_none());
    let g_cal_no_di = deviation_guard(&unreg, &unreg, DeviationTruth::GeneratedNoTruth, None, true).unwrap();
    assert_eq!(g_cal_no_di.guard, DeviationGuardStatus::Uncalibrated);
    assert!(g_cal_no_di.g.is_none());

    // Non-finite dev_* (e.g. broken candidate or no visible reference faces) always fails.
    let nan_m = mk(f64::NAN, 0.0, 0.0, 0.0);
    assert_eq!(deviation_guard(&nan_m, &unreg, DeviationTruth::Design, Some(0.02), false).unwrap().guard, DeviationGuardStatus::Fail);
    assert_eq!(deviation_guard(&unreg, &nan_m, DeviationTruth::Design, None, false).unwrap().guard, DeviationGuardStatus::Fail);
    let neg_m = mk(0.0, -0.001, 0.0, 0.0);
    assert_eq!(deviation_guard(&neg_m, &unreg, DeviationTruth::Design, Some(0.02), false).unwrap().guard, DeviationGuardStatus::Fail);

    // Invalid delta_inj returns Err.
    for bad_di in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(deviation_guard(&unreg, &unreg, DeviationTruth::Design, Some(bad_di), false).is_err());
    }
}
