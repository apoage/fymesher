//! FYM-T37v red-first tests for:
//! 1. `clean.rs:279` `DirSet::new(0)` divide-by-zero panic when `k2=0` (or `k3=0`),
//! 2. `quad/cleanup.rs:560,576` `separate_coincident` overflow/panic when `weld_guard=0.0` (or tiny `tol`),
//! 3. `clean.rs` `min_escapes=0` keeping occluded faces instead of silently acting like `min_escapes=1`,
//! 4. `quad.route_a` rejecting renamed `flow.fix_valence` with an error naming `flow.valence_cleanup` and documenting
//!    `valence_cleanup` in `PARAMS_DOC`.

use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::primitives::cube;
use fymesher_core::quad::cleanup::separate_coincident;
use fymesher_core::quad::poly::PolyMesh;
use fymesher_core::registry::Registry;
use fymesher_core::TriMesh;
use serde_json::json;

fn scaled_cube(s: f64) -> TriMesh {
    let mut m = cube();
    for p in &mut m.positions {
        p[0] *= s;
        p[1] *= s;
        p[2] *= s;
    }
    m
}

fn nested_cubes() -> TriMesh {
    let outer = scaled_cube(2.0);
    let inner = scaled_cube(0.5);
    let mut positions = outer.positions.clone();
    let off = positions.len() as u32;
    positions.extend_from_slice(&inner.positions);
    let mut triangles = outer.triangles.clone();
    triangles.extend(inner.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    TriMesh::new(positions, triangles)
}

#[test]
fn t37v_clean_k2_zero_does_not_panic() {
    let m = cube();
    let p = CleanParams { k2: 0, k3: 0, passes: 1, ..Default::default() };
    let (out, rep) = clean(&m, &p, &|_| {});
    assert_eq!(out.n_faces(), 12, "k2=0 clean on cube should keep all 12 faces: {rep:?}");
}

#[test]
fn t37v_separate_coincident_zero_and_tiny_tol_do_not_panic() {
    let m = cube();
    let mut pm = PolyMesh::from_tri(&m);
    assert_eq!(separate_coincident(&mut pm, 0.0), 0);
    assert_eq!(separate_coincident(&mut pm, -1.0), 0);
    assert_eq!(separate_coincident(&mut pm, 1e-300), 0);
}

#[test]
fn t37v_clean_min_escapes_zero_keeps_occluded_inner_shell() {
    let m = nested_cubes();
    assert_eq!(m.n_faces(), 24);
    // FYM-K1 (changed on purpose): the inner cube is a deliberate inner part, kept by default since FYM-K1; this test
    // is about the visibility drop, so it pins the aggressive `inner_parts: drop`.
    let p1 = CleanParams { inner_parts: "drop".into(), min_escapes: 1, strip: false, seal: false, strip_after_seal: false, repair_k3: false, repair_partner: false, repair_patches: false, passes: 1, ..Default::default() };
    let (out1, rep1) = clean(&m, &p1, &|_| {});
    assert_eq!(rep1.passes[0].kept_after_visibility, 12, "min_escapes=1 must drop inner shell");
    assert_eq!(out1.n_faces(), 12);

    let p0 = CleanParams { min_escapes: 0, ..p1 };
    let (out0, rep0) = clean(&m, &p0, &|_| {});
    assert_eq!(rep0.passes[0].kept_after_visibility, 24, "min_escapes=0 must keep all non-degenerate faces");
    assert_eq!(rep0.passes[0].back_only_flipped, 0);
    assert_eq!(out0.n_faces(), 24);
}

#[test]
fn t37v_router_fix_valence_error_names_valence_cleanup_and_doc_matches() {
    let reg = Registry::builtin();
    let md = reg.get("quad.route_a").unwrap();
    let flow_doc = md.params_doc().iter().find(|d| d.name == "flow").unwrap().doc;
    assert!(flow_doc.contains("valence_cleanup"), "PARAMS_DOC must name valence_cleanup, got: {flow_doc}");
    assert!(!flow_doc.contains("clean_valence") && !flow_doc.contains("fix_valence"), "stale valence key in PARAMS_DOC: {flow_doc}");

    let err = md
        .parse_params(&json!({"integer_solver": "flow", "flow": {"fix_valence": false}}))
        .err()
        .expect("flow.fix_valence must be rejected")
        .to_string();
    assert!(err.contains("flow.fix_valence") && err.contains("valence_cleanup"), "error must name old and new key: {err}");
}
