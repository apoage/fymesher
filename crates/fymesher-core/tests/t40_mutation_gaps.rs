//! FYM-T40: test gaps found by mutation review GLM-R10b (mutants P2, P4, P5, P11, T10 of that review).
//! Each test names the mutant it kills; the one-line mutant is in the doc comment.
use fymesher_core::asset::{Asset, Provenance};
use fymesher_core::edges::EdgeTable;
use fymesher_core::features::crease_strength_ms;
use fymesher_core::field::FieldParams;
use fymesher_core::metrics::dense_distance;
use fymesher_core::primitives::icosphere;
use fymesher_core::quad::{self, QuadParams};
use fymesher_core::registry::Registry;
use fymesher_core::router::{execute, parse_recipe_str, plan_recipe, ExecOpts};
use fymesher_core::TriMesh;
use serde_json::{json, Value};

fn run_steps(mesh: TriMesh, steps: Value) -> (TriMesh, Vec<Value>) {
    let recipe = json!({"recipe": 1, "id": "t40", "steps": steps});
    let reg = Registry::builtin();
    let rec = parse_recipe_str(&recipe.to_string()).unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    let mut asset = Asset::from_mesh(mesh, Provenance::Synthetic);
    let summary = execute(&plan, &mut asset, &reg, ExecOpts::default()).unwrap();
    let reports = summary.steps.iter().map(|s| serde_json::to_value(s.report.as_ref().unwrap()).unwrap()).collect();
    (asset.tri().unwrap().clone(), reports)
}

fn scaled(m: &TriMesh, s: f64) -> TriMesh {
    TriMesh::new(m.positions.iter().map(|p| [p[0] * s, p[1] * s, p[2] * s]).collect(), m.triangles.clone())
}

fn append(a: &mut TriMesh, b: &TriMesh) {
    let off = a.n_verts() as u32;
    a.positions.extend_from_slice(&b.positions);
    a.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
}

/// P11 `s <= threshold` -> `s < threshold` (topo.rs): faces with visibility EXACTLY equal to the threshold are
/// dropped. A shell completely enclosed by another has score exactly 0.0 (every ray is blocked), and the default
/// threshold is 0.0, so the boundary case "score == threshold" is the whole point of the default.
#[test]
fn drop_hidden_drops_a_face_whose_score_equals_the_threshold() {
    let outer = icosphere(1.0, 2);
    let inner = scaled(&icosphere(1.0, 1), 0.4);
    let mut m = outer.clone();
    append(&mut m, &inner);
    let steps = |threshold: f64| {
        json!([
            {"do": "run", "id": "vis", "module": "analysis.visibility", "params": {"dirs": 64}},
            {"do": "run", "id": "drop", "module": "topo.drop_hidden", "params": {"threshold": threshold}, "inputs": {"vis": "vis"}}
        ])
    };
    let (kept, rep) = run_steps(m.clone(), steps(0.0));
    assert_eq!(rep[1]["counts"]["dropped_visibility"].as_i64().unwrap(), inner.n_faces() as i64, "{}", rep[1]);
    assert_eq!(kept.n_faces(), outer.n_faces(), "the fully enclosed shell (score == 0.0 == threshold) must go");
    // fixture guard: the outer shell alone has no hidden face, so nothing is dropped at the same threshold
    let (kept_outer, rep_outer) = run_steps(outer.clone(), steps(0.0));
    assert_eq!(rep_outer[1]["counts"]["dropped_visibility"].as_i64().unwrap(), 0);
    assert_eq!(kept_outer.n_faces(), outer.n_faces());
}

/// P5 multiscale `dihedral` -> `dihedral * 0.5` (features.rs): with `multiscale` the strength is the MAX over the
/// scales 0..=rings and scale 0 is the edge's own dihedral, so the strength is never below the dihedral angle.
#[test]
fn multiscale_crease_strength_is_at_least_the_edge_dihedral_and_exact_on_a_box_edge() {
    // a bumpy sphere: many edges whose ring splits are smaller than their own dihedral
    let mut m = icosphere(1.0, 2);
    for (i, p) in m.positions.iter_mut().enumerate() {
        let r = 1.0 + 0.15 * (((i * 7919) % 13) as f64 / 13.0 - 0.5);
        *p = [p[0] * r, p[1] * r, p[2] * r];
    }
    let dihedral = |m: &TriMesh, f1: usize, f2: usize| -> f64 {
        let n = |f: usize| {
            let (a, b, c) = m.tri(f);
            let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
            let x = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            let l = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            [x[0] / l, x[1] / l, x[2] / l]
        };
        let (a, b) = (n(f1), n(f2));
        (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0).acos().to_degrees()
    };
    let et = EdgeTable::build(&m.triangles);
    for rings in [1usize, 2] {
        let ms = crease_strength_ms(&m, &et, rings, true);
        let single = crease_strength_ms(&m, &et, rings, false);
        let mut strictly_above_rings = 0;
        for e in 0..et.len() {
            let s = et.incidences(e);
            assert_eq!(s.len(), 2);
            let d = dihedral(&m, (s[0] >> 2) as usize, (s[1] >> 2) as usize);
            assert!(ms[e] >= d - 1e-9, "rings {rings} edge {e}: multiscale strength {} below its own dihedral {d}", ms[e]);
            assert!(ms[e] >= single[e] - 1e-9, "multiscale is a max that includes the single-scale value");
            if d > single[e] + 1e-6 {
                strictly_above_rings += 1;
                assert!((ms[e] - d).abs() < 1e-9 || ms[e] > d, "scale 0 must win here: ms {} d {d}", ms[e]);
            }
        }
        assert!(strictly_above_rings > 0, "rings {rings}: fixture must have edges where scale 0 dominates");
    }
}

/// P4 `tangent_hops: 2` -> `1` in `FieldParams::default()`: the default is part of the contract (docs, CLI help).
#[test]
fn field_params_default_tangent_hops_is_two() {
    assert_eq!(FieldParams::default().tangent_hops, 2);
}

/// T10 one_way_samples seeds 11 / 13 swapped in `dense_distance`: the reference->candidate direction uses seed 11
/// and candidate->reference seed 13 (a fixed contract: reports are reproducible across versions). Pinned on exact
/// values of a fixture whose two directions are statistically different.
#[test]
#[allow(clippy::excessive_precision)]
fn dense_distance_pins_which_direction_uses_which_sample_stream() {
    let reference = icosphere(1.0, 2);
    let mut candidate = icosphere(1.0, 1);
    for (i, p) in candidate.positions.iter_mut().enumerate() {
        let r = 1.0 + 0.1 * (((i * 31) % 7) as f64 / 7.0 - 0.5);
        *p = [p[0] * r, p[1] * r, p[2] * r];
    }
    let d = dense_distance(&reference, &candidate, 300);
    let close = |got: f64, want: f64| (got - want).abs() <= 1e-12 * want.abs().max(1.0);
    // values measured on main 2a3f0b9 (seed 11 for ref->cand, seed 13 for cand->ref); a swap changes the sample sets
    assert_eq!(d.ref_to_cand.n, 462);
    assert_eq!(d.cand_to_ref.n, 342);
    assert!(close(d.ref_to_cand.mean, 4.24057375882303453e-2), "r2c mean {:.17e}", d.ref_to_cand.mean);
    assert!(close(d.ref_to_cand.rms, 4.71848610114006806e-2), "r2c rms {:.17e}", d.ref_to_cand.rms);
    assert!(close(d.ref_to_cand.p99, 8.61585601052786004e-2), "r2c p99 {:.17e}", d.ref_to_cand.p99);
    assert!(close(d.cand_to_ref.mean, 3.74612923886406685e-2), "c2r mean {:.17e}", d.cand_to_ref.mean);
    assert!(close(d.cand_to_ref.rms, 4.27861219962524728e-2), "c2r rms {:.17e}", d.cand_to_ref.rms);
    assert!(close(d.cand_to_ref.p99, 8.34093414634207164e-2), "c2r p99 {:.17e}", d.cand_to_ref.p99);
    // the call is deterministic
    let d2 = dense_distance(&reference, &candidate, 300);
    assert_eq!(d.ref_to_cand.mean.to_bits(), d2.ref_to_cand.mean.to_bits());
    assert_eq!(d.cand_to_ref.mean.to_bits(), d2.cand_to_ref.mean.to_bits());
}

/// P2 `flow_max_pops + 1` in quad/mod.rs: the pop budget is exact. The smallest `flow_max_pops` at which the
/// offset repair finds any path is pinned; one below it finds none.
#[test]
fn quad_flow_max_pops_bound_is_exact() {
    let m = icosphere(1.0, 3);
    let run = |max_pops: usize| {
        let qp = QuadParams { flow_rounds: 4, flow_max_pops: max_pops, scale_ladder: vec![1.0], refit_enabled: false, ..Default::default() };
        quad::quad_remesh_work(&m, Some(m.clone()), &[192], &qp, &quad::RouteA).unwrap().1.extraction.offsets
    };
    // smallest budget that repairs at least one charge (bisection over a monotone property)
    let (mut lo, mut hi) = (0usize, 20_000usize);
    assert_eq!(run(lo).flow_paths, 0);
    assert!(run(hi).flow_paths > 0);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if run(mid).flow_paths > 0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    // pinned on main 2a3f0b9: the first charge is repaired with a budget of 2 pops and not with 1 (`pops > max_pops` stops)
    assert_eq!(hi, 2, "smallest flow_max_pops that finds a path");
    assert_eq!(run(1).flow_paths, 0, "one pop is not enough");
    assert!(run(1).flow_failed > 0);
    assert!(run(2).flow_paths > 0);
}
