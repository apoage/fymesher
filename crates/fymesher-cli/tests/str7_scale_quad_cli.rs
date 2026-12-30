//! FYM-STR7: coordinates times 1e4 / 1e-4 change nothing but the size, and a quad LOD lies on the surface it was made
//! from: every used vertex near it, each part's signed volume kept, oriented outward.

mod str7_support;

use fymesher_core::TriMesh;
use str7_support::*;

fn lod(d: &std::path::Path, input: &TriMesh, budgets: &str, k: usize) -> TriMesh {
    save(&d.join("in.obj"), input);
    let r = fym(d, &["quad", "in.obj", "--out", "q", "--budgets", budgets]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    load(&d.join(format!("q/lod{k}_quads_v01.obj")))
}

/// faces, vertices a face uses, parts, open edges
fn shape(m: &TriMesh) -> (usize, usize, usize, usize) {
    let used: std::collections::HashSet<u32> = m.triangles.iter().flatten().copied().collect();
    (m.n_faces(), used.len(), parts(m).len(), fymesher_core::watertight::topo_summary(m).boundary_edges)
}

#[test]
fn str7_clean_and_decimate_are_the_same_at_every_coordinate_scale() {
    let mesh = join(&[ball(1.0, 3, [0.0; 3]), ball(0.3, 2, [3.0, 0.0, 0.0])]);
    let cases: [(&str, &[&str]); 2] = [("clean", &["clean", "in.obj", "-o", "o.obj"]), ("decimate", &["decimate", "in.obj", "-o", "o.obj", "--target-faces", "400"])];
    for (name, args) in cases {
        let run = |s: f64| {
            let d = dir(&format!("scale_{name}_{s:e}"));
            save(&d.join("in.obj"), &scaled(&mesh, s));
            let r = fym(&d, args);
            assert_eq!(r.code, 0, "{name} x{s:e}: {}", r.stderr);
            shape(&load(&d.join("o.obj")))
        };
        let one = run(1.0);
        assert_eq!((one.2, one.3), (2, 0), "{name}: {one:?}");
        for s in [1e4, 1e-4] {
            assert_eq!(run(s), one, "{name} x{s:e}");
        }
    }
}

/// FYM-FIX332. On main 203f27e4, `quad --budgets 400` of the icosphere(1, 3), LOD0 (triangles / used vertices): x1
/// 366 / 185, x1e4 398 / 201, x1e-4 102 / 53. The sphere is exactly symmetric: at its twelve five-fold vertices the
/// direction is rounding noise, so the counts differ by that noise (a factor 1.0000001 moves them too) and are compared
/// within [`SCALE_BAND`]; parts and open edges exactly. The next test has no such symmetry and compares to the bit.
#[test]
fn str7_quad_is_the_same_at_every_coordinate_scale() {
    let mesh = ball(1.0, 3, [0.0; 3]);
    let run = |s: f64| shape(&lod(&dir(&format!("scale_quad_{s:e}")), &scaled(&mesh, s), "400", 0));
    let one = run(1.0);
    for s in [1e4, 1e-4] {
        let got = run(s);
        assert_eq!((got.2, got.3), (one.2, one.3), "x{s:e}: parts / open edges, {got:?} against {one:?}");
        for (g, w) in [(got.0, one.0), (got.1, one.1)] {
            assert!(g.abs_diff(w) as f64 <= SCALE_BAND * w as f64, "x{s:e}: {got:?} against {one:?} at x1");
        }
    }
}

const SCALE_BAND: f64 = 0.10;

/// A factor that is a power of two rounds nothing: any difference in the result is an absolute tolerance. A ball with
/// no symmetry (its radius varies over it) gives the same LOD to the last bit at x2^-12, x2 and x2^14.
#[test]
fn str7_quad_is_identical_at_power_of_two_scales() {
    let mut mesh = ball(1.0, 3, [0.0; 3]);
    for p in &mut mesh.positions {
        let [x, y, z] = *p;
        let r = 1.0 + 0.05 * x + 0.04 * y * z + 0.02 * (7.0 * x + 5.0 * y + 3.0 * z).sin();
        *p = [x * r, y * r, z * r];
    }
    let run = |k: i32| lod(&dir(&format!("pow2_quad_{k}")), &scaled(&mesh, 2f64.powi(k)), "400", 0);
    let one = run(0);
    for k in [-12, 1, 14] {
        let back = scaled(&run(k), 2f64.powi(-k));
        assert_eq!(back.n_faces(), one.n_faces(), "x2^{k}: faces");
        assert_eq!(back.triangles, one.triangles, "x2^{k}: face corners");
        assert_eq!(back.positions, one.positions, "x2^{k}: positions");
    }
}

/// every used vertex within `tol` radii of its sphere, each part's signed volume within [0.9, 1.05] of the sphere it
/// came from (positive: outward), and one consistent winding
fn assert_on_spheres(name: &str, out: &TriMesh, spheres: &[([f64; 3], f64)], source: &TriMesh, tol: f64) {
    let w = fymesher_core::watertight::topo_summary(out);
    assert_eq!((w.boundary_edges, w.nonmanifold_edges, w.inconsistent_edges), (0, 0, 0), "{name}: {w:?}");
    for &v in out.triangles.iter().flatten() {
        let p = out.positions[v as usize];
        let off = spheres
            .iter()
            .map(|&(c, r)| ((0..3).map(|k| (p[k] - c[k]).powi(2)).sum::<f64>().sqrt() - r).abs() / r)
            .fold(f64::INFINITY, f64::min);
        assert!(off <= tol, "{name}: vertex {p:?} is {off} radii off the source surface");
    }
    let (want, got) = (parts(source), parts(out));
    assert_eq!(got.len(), want.len(), "{name}: parts");
    for p in &want {
        let g = nearest(p, &got);
        let ratio = g.volume / p.volume.abs();
        assert!((0.9..=1.05).contains(&ratio), "{name}: signed volume {} of {}", g.volume, p.volume.abs());
    }
}

const SPHERES: [([f64; 3], f64); 2] = [([0.0; 3], 1.0), ([3.0, 0.0, 0.0], 0.5)];

#[test]
fn str7_quad_lods_lie_on_the_source_and_keep_each_parts_volume() {
    let mesh = join(&[ball(1.0, 3, SPHERES[0].0), ball(0.5, 2, SPHERES[1].0)]);
    // tolerances in radii of the nearer sphere (measured: LOD0 0.021, LOD1 0.16 on the small one, which is coarse)
    for (k, tol) in [(0, 0.04), (1, 0.2)] {
        let out = lod(&dir(&format!("lod{k}")), &mesh, "600,200", k);
        assert_on_spheres(&format!("lod{k}"), &out, &SPHERES, &mesh, tol);
    }
}

/// DEFECT (FYM-STR7, main 203f27e4): the inward-wound icosphere(1, 3), `quad --budgets 600`: the LOD stays inward
/// (signed volume -4.148, input -4.153), exit 0.
#[test]
fn str7_quad_of_an_inward_mesh_is_oriented_outward() {
    let mesh = flipped(&ball(1.0, 3, [0.0; 3]), |_| true);
    let out = lod(&dir("quad_inward"), &mesh, "600", 0);
    assert_on_spheres("inward", &out, &SPHERES[..1], &ball(1.0, 3, [0.0; 3]), 0.04);
}

/// DEFECT (FYM-STR7, main 203f27e4): icosphere(1, 3) with every third face wound backwards, `quad --budgets 600`: the
/// written LOD has 310 inconsistent edges (598 triangles, signed volume 1.88 of 4.15), exit 0.
#[test]
fn str7_quad_of_a_mixed_winding_mesh_is_oriented_outward() {
    let mesh = flipped(&ball(1.0, 3, [0.0; 3]), |f| f % 3 == 0);
    let out = lod(&dir("quad_mixed"), &mesh, "600", 0);
    assert_on_spheres("mixed", &out, &SPHERES[..1], &ball(1.0, 3, [0.0; 3]), 0.04);
}

/// FYM-FIX332: a `weld_guard` the caller gives is in mesh units, also when it equals the number the default is derived
/// from (3e-5): on a ball of radius 1e-5 it welds, the default (3e-5 x the diagonal) does not.
#[test]
fn fix332_an_explicit_weld_guard_is_taken_as_given() {
    let merged = |name: &str, extra: &[&str]| {
        let d = dir(name);
        save(&d.join("in.obj"), &ball(1e-5, 2, [0.0; 3]));
        let mut args = vec!["quad", "in.obj", "--out", "q", "--budgets", "100"];
        args.extend_from_slice(extra);
        let r = fym(&d, &args);
        assert_eq!(r.code, 0, "{}", r.stderr);
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("q/quad_report.json")).unwrap()).unwrap();
        j["report"]["lods"][0]["short_edges_merged"].as_u64().unwrap()
    };
    assert_eq!(merged("wg_default", &[]), 0, "default");
    assert!(merged("wg_given", &["--params", r#"{"weld_guard":3e-5}"#]) > 0, "an explicit 3e-5 is mesh units");
}
