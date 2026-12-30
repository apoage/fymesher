//! FYM-D4: `decimate.qem_vis` (and the unguarded remesh pre-decimation, measured at the CLI) use the length tie
//! order of FYM-D3 on inputs of at least `ZERO_TIE_MIN_FACES` faces, so an exactly flat region no longer collapses
//! into one giant fan; the other internal callers keep the legacy order (measured: they failed the owner's 1 dB rule).
//! The `quad_hardsurface` rc 101 on a noise-free fandisk: the position field went NaN on zero-area faces and the BVH
//! "no hit" sentinel reached a caller as a face id; both fixed here.
//! No test here sets `FYMESHER_DECIMATE_TIES` (that lives in `d4_tie_env.rs`, its own process).

use std::sync::Arc;

use fymesher_core::asset::{Analysis, AnalysisKey, AnalysisKind, Asset, Provenance};
use fymesher_core::bvh::Bvh;
use fymesher_core::module::{run_step, Inputs};
use fymesher_core::primitives::grid;
use fymesher_core::registry::Registry;
use fymesher_core::{TriMesh, Visibility};
use serde_json::json;

fn max_valence(m: &TriMesh) -> usize {
    let mut d = vec![0usize; m.n_verts()];
    for t in &m.triangles {
        for &v in t {
            d[v as usize] += 1;
        }
    }
    d.into_iter().max().unwrap_or(0)
}

/// 28 800 faces, z = 0: every interior collapse costs exactly 0 (the legacy order builds a fan of valence ~300).
fn flat() -> TriMesh {
    let g = grid(120);
    assert!(g.n_faces() >= fymesher_core::decimate::ZERO_TIE_MIN_FACES);
    g
}

#[test]
fn d4_bvh_closest_on_a_nonfinite_point_is_none_not_the_sentinel() {
    let g = grid(4);
    let bvh = Bvh::from_mesh(&g);
    for p in [[f64::NAN, 0.0, 0.0], [f64::INFINITY, 0.0, 0.0], [0.0, f64::NEG_INFINITY, f64::NAN]] {
        let h = bvh.closest(p);
        assert!(h.is_none(), "closest({p:?}) = prim {:?}", h.map(|h| h.prim));
    }
    let h = bvh.closest([0.1, 0.1, 1.0]).expect("finite point hits");
    assert!((h.prim as usize) < g.n_faces());
}

#[test]
fn d4_quad_surface_normal_of_a_nonfinite_point_does_not_panic() {
    let g = grid(4);
    let bvh = Bvh::from_mesh(&g);
    let (_, n) = fymesher_core::quad::extract::surface_normal(&g, &bvh, [f64::NAN; 3]);
    assert_eq!(n, [0.0; 3]);
}

#[test]
fn d4_qem_vis_module_uses_the_length_order() {
    let m = flat();
    let nf = m.n_faces();
    let reg = Registry::builtin();
    let module = reg.get("decimate.qem_vis").unwrap();
    let p = module.parse_params(&json!({"target_faces": 500})).unwrap();
    let mut asset = Asset::from_mesh(m, Provenance::Synthetic);
    let vis = Visibility { score: vec![1.0_f32; nf], ..Default::default() };
    let mut inputs = Inputs::default();
    inputs.bind("vis", AnalysisKey::base(AnalysisKind::Visibility), Analysis::Visibility(Arc::new(vis)));
    run_step(module, &mut asset, &reg, &inputs, "dec", &p, None).unwrap();
    let out = asset.tri().unwrap();
    assert!(out.n_faces() <= 500, "{}", out.n_faces());
    assert!(max_valence(out) <= 24, "decimate.qem_vis: max valence {}", max_valence(out));
}

#[test]
fn d4_position_field_is_finite_on_zero_area_faces() {
    // a 4 x 4 vertex block collapsed onto one point: its 4 inner vertices touch only zero-area faces (as the remesh of the
    // fan-ridden `quad_hardsurface` pre-decimation left them); the hierarchy used to merge two such vertices into
    // a coarse vertex at the origin with lattice spacing 0 (0 / 0 in `position_round`: a NaN field)
    use fymesher_core::quad::posfield::{position_field, vertex_normals, PosParams, Snap};
    let mut g = grid(20);
    let n = 21usize;
    let c = g.positions[10 * n + 10];
    for dj in 0..4 {
        for di in 0..4 {
            g.positions[(9 + dj) * n + 9 + di] = c;
        }
    }
    let nrm = vertex_normals(&g);
    let q = vec![[1.0, 0.0, 0.0]; g.n_verts()];
    let snap = vec![Snap::None; g.n_verts()];
    let pf = position_field(&g, &nrm, &q, &snap, 0.1, &PosParams::default());
    assert_eq!(pf.o.len(), g.n_verts(), "lattice origin count must match vertex count");
    let bad = pf.o.iter().filter(|p| !p.iter().all(|x| x.is_finite())).count();
    assert_eq!(bad, 0, "{bad} of {} lattice points are not finite", pf.o.len());
}

#[test]
fn d4_qem_vis_below_the_face_threshold_keeps_the_legacy_order() {
    // ZERO_TIE_MIN_FACES (20 000) is kept (FYM-D4 threshold study): a small flat grid still pops ties by edge key
    let m = grid(60); // 7 200 faces
    let nf = m.n_faces();
    let reg = Registry::builtin();
    let module = reg.get("decimate.qem_vis").unwrap();
    let p = module.parse_params(&json!({"target_faces": 300})).unwrap();
    let mut asset = Asset::from_mesh(m, Provenance::Synthetic);
    let vis = Visibility { score: vec![1.0_f32; nf], ..Default::default() };
    let mut inputs = Inputs::default();
    inputs.bind("vis", AnalysisKey::base(AnalysisKind::Visibility), Analysis::Visibility(Arc::new(vis)));
    run_step(module, &mut asset, &reg, &inputs, "dec", &p, None).unwrap();
    let out = asset.tri().unwrap();
    assert!(max_valence(out) > 24, "below the threshold the legacy order builds its fan ({})", max_valence(out));
}

#[test]
fn d4v_remesh_budgeted_unguarded_uses_length_order_and_guarded_keeps_legacy() {
    // Kills D4v mutant 1: flipping `zero_ties_by_length` in `drivers/remesh.rs` from unguarded to guarded.
    // With `iterations: 0, budget_iterations: 0`, `remesh_budgeted` runs pre-decimation directly with zero B&K passes.
    use fymesher_core::drivers::remesh::{remesh_budgeted, RemeshBudget};
    let unguarded = remesh_budgeted(
        flat(),
        &RemeshBudget {
            target_faces: Some(500),
            predecimate: Some(500),
            iterations: 0,
            budget_iterations: 0,
            guarded: false,
            ..Default::default()
        },
        || Ok(None),
        &|_| {},
    )
    .unwrap();
    assert!(
        max_valence(&unguarded.mesh) <= 24,
        "unguarded remesh pre-decimation must use length tie order (max valence {})",
        max_valence(&unguarded.mesh)
    );

    let guarded = remesh_budgeted(
        flat(),
        &RemeshBudget {
            target_faces: Some(500),
            predecimate: Some(500),
            iterations: 0,
            budget_iterations: 0,
            guarded: true,
            ..Default::default()
        },
        || Ok(None),
        &|_| {},
    )
    .unwrap();
    assert!(
        max_valence(&guarded.mesh) > 24,
        "guarded remesh pre-decimation must keep legacy tie order (max valence {})",
        max_valence(&guarded.mesh)
    );
}

#[test]
fn d4v_bvh_closest_never_returns_stale_best_after_nan() {
    // Kills D4v mutant 2 (`d < best.dist2` -> `!(d >= best.dist2)`): both after a finite query on a clean BVH and
    // within a single leaf where slot 0 is a valid finite hit and slot 1 has a NaN vertex (NaN distance must never
    // overwrite `best`).
    let g = grid(4);
    let bvh = Bvh::from_mesh(&g);
    let hit0 = bvh.closest([0.1, 0.1, 0.5]).expect("finite query hits");
    assert!((hit0.prim as usize) < g.n_faces() && hit0.dist2.is_finite());
    assert!(bvh.closest([f64::NAN, 0.1, 0.5]).is_none(), "NaN query after finite query must return None");

    let mixed = Bvh::from_parts(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [f64::NAN, 0.0, 0.0]],
        vec![[0, 1, 2], [0, 1, 3]],
    );
    let h = mixed.closest([0.2, 0.2, 0.5]).expect("finite primitive in leaf must still match");
    assert_eq!(h.prim, 0, "NaN primitive in the same leaf must not overwrite the finite hit");
    assert!(h.dist2.is_finite() && (h.dist2 - 0.25).abs() < 1e-12, "unexpected dist2 {}", h.dist2);
}

#[test]
fn d4v_face_threshold_20000_exact_boundary_19999_vs_20000() {
    // Kills D4v mutant 3 (`faces_in < ZERO_TIE_MIN_FACES` -> `faces_in <= ZERO_TIE_MIN_FACES` at the exact 20,000-face
    // boundary). `grid(100)` has 2 * 100 * 100 = 20,000 faces (`ZERO_TIE_MIN_FACES`).
    use fymesher_core::decimate::{try_decimate_detailed, DecimateParams, ZERO_TIE_MIN_FACES};
    let m20000 = grid(100);
    assert_eq!(m20000.n_faces(), ZERO_TIE_MIN_FACES);
    let (out_20000, _, _) = try_decimate_detailed(
        &m20000,
        &DecimateParams { target_faces: 500, zero_ties_by_length: true, ..Default::default() },
    )
    .unwrap();
    assert!(
        max_valence(&out_20000) <= 24,
        "at exactly ZERO_TIE_MIN_FACES (20,000) faces, length tie order must activate (max valence {})",
        max_valence(&out_20000)
    );

    let mut m19999 = m20000;
    m19999.triangles.pop();
    assert_eq!(m19999.n_faces(), ZERO_TIE_MIN_FACES - 1);
    let (out_19999, _, _) = try_decimate_detailed(
        &m19999,
        &DecimateParams { target_faces: 500, zero_ties_by_length: true, ..Default::default() },
    )
    .unwrap();
    assert!(
        max_valence(&out_19999) > 24,
        "at 19,999 faces (< ZERO_TIE_MIN_FACES), legacy tie order must stay active (max valence {})",
        max_valence(&out_19999)
    );
}
