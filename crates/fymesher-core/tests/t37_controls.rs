//! FYM-T37 (fixes from review R5): the `"inf"` edge guarantee, `controls` is an object only, module errors name
//! `controls`, the stalled-budget message attributes lock refusals to the controls.

use std::collections::BTreeSet;

use fymesher_core::decimate::{try_decimate_detailed, DecimateParams};
use fymesher_core::decimate_controls::{DecimateControls, EdgeCost, EdgeMult};
use fymesher_core::primitives::{grid, icosphere};
use fymesher_core::registry::Registry;
use serde_json::json;

fn ctl() -> DecimateControls {
    DecimateControls { version: 1, locked_vertices: vec![], edge_cost: vec![], protected_curves: vec![], curve_tol: None, ids: Default::default() }
}

/// b-2: the set of `inf` edges is kept (no collapse merges two of them), whatever the budget.
#[test]
fn t37_b2_inf_edges_are_never_merged_or_lost() {
    let s = icosphere(1.0, 3);
    // every edge once, then a deterministic pseudo-random subset (~1 in 7) as `inf` edges
    let mut edges = BTreeSet::new();
    for t in &s.triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            edges.insert((a.min(b), a.max(b)));
        }
    }
    let mut x = 12345u64;
    let inf: Vec<EdgeCost> = edges
        .iter()
        .filter(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33).is_multiple_of(7)
        })
        .map(|&(a, b)| EdgeCost(a, b, EdgeMult(f64::INFINITY)))
        .collect();
    assert!(inf.len() > 40);
    for target in [400usize, 200, 100, 40] {
        let (_, _, det) = try_decimate_detailed(&s, &DecimateParams { target_faces: target, controls: Some(DecimateControls { edge_cost: inf.clone(), ..ctl() }), ..Default::default() }).unwrap();
        let r = serde_json::to_value(det.controls.unwrap()).unwrap();
        assert_eq!(r["inf_edges_out"], json!(inf.len()), "target {target}: inf edges lost or merged");
        assert_eq!(r["inf_edges_in"], json!(inf.len()), "target {target}");
    }
}

/// b-2 (small): two `inf` edges `(v, x)` and `(v, y)` whose far ends `x`, `y` are adjacent: collapsing `(x, y)` would
/// put both on one edge; they stay two edges down to the smallest budget.
#[test]
fn t37_b2_two_inf_edges_sharing_a_vertex_stay_two() {
    let s = icosphere(1.0, 3);
    let t = s.triangles[10];
    let (v, x, y) = (t[0], t[1], t[2]);
    let c = DecimateControls { edge_cost: vec![EdgeCost(v, x, EdgeMult(f64::INFINITY)), EdgeCost(v, y, EdgeMult(f64::INFINITY))], ..ctl() };
    for target in [100usize, 20, 8, 4] {
        let (_, _, det) = try_decimate_detailed(&s, &DecimateParams { target_faces: target, controls: Some(c.clone()), ..Default::default() }).unwrap();
        let r = serde_json::to_value(det.controls.unwrap()).unwrap();
        assert_eq!((r["inf_edges_in"].clone(), r["inf_edges_out"].clone()), (json!(2), json!(2)), "target {target}");
    }
}

/// c-1: a positional list is not a controls document; objects only; errors name `controls`.
#[test]
fn t37_c1_controls_is_an_object_only() {
    for bad in [json!([1]), json!([1, [0]]), json!([1, [], [], [], 0.5]), json!([]), json!("x"), json!(5), json!(true), json!(null)] {
        let e = serde_json::from_value::<DecimateControls>(bad.clone()).expect_err(&format!("{bad} must be refused"));
        assert!(e.to_string().contains("controls"), "{bad}: {e}");
    }
    let e = DecimateControls::from_json_slice("--controls 'x.json'", b"[1]").unwrap_err().to_string();
    assert!(e.contains("object") || e.contains("list"), "{e}");
    let ok: DecimateControls = serde_json::from_value(json!({"version": 1, "locked_vertices": [3]})).unwrap();
    assert_eq!(ok.locked_vertices, vec![3]);
}

/// c-1 / c-2 through the module route: the rejections name `controls`.
#[test]
fn t37_c1_c2_module_rejections_name_controls() {
    let reg = Registry::builtin();
    for id in ["decimate.qem", "decimate.qem_vis", "decimate.qem_multipart"] {
        let md = reg.get(id).unwrap();
        for bad in [json!({"version": 1, "bogus": 1}), json!(5), json!({"version": "1"}), json!({"version": 1, "locked_vertices": [-1]}), json!([1]), json!([1, [0]])] {
            let e = md.parse_params(&json!({"target_faces": 10, "controls": bad})).err().unwrap_or_else(|| panic!("{id}: {bad} accepted")).to_string();
            assert!(e.contains(&format!("{id}: params: ")) && e.contains("controls"), "{id} {bad}: {e}");
        }
    }
}

/// b-1: lock refusals are attributed to the controls in the stalled-budget message and report.
#[test]
fn t37_b1_stall_message_attributes_lock_refusals() {
    let g = grid(20);
    let n = 21u32;
    let locked: Vec<u32> = (1..20).flat_map(|i| (1..20).filter(move |j| (i + j) % 10 == 0).map(move |j| i * n + j)).collect();
    assert!(locked.len() >= 20, "{}", locked.len());
    let (_, st, det) = try_decimate_detailed(&g, &DecimateParams { target_faces: 4, controls: Some(DecimateControls { locked_vertices: locked, ..ctl() }), ..Default::default() }).unwrap();
    let r = det.controls.unwrap();
    assert!(!r.budget_reached && st.faces_out > 4);
    let n = serde_json::to_value(&r).unwrap()["stalled_locked"].as_u64().unwrap_or(0);
    assert!(n > 0, "{r:?}");
    assert!(r.message.contains(&format!("{n} by locked vertices")), "{}", r.message);
}

/// b-2 (FYM-T37v): dropping a `shared` triangle (even with `folded_drop` empty) must never delete an `inf` edge that
/// has no other surviving face (e.g. an isolated triangle / boundary ear).
#[test]
fn t37_b2_shared_face_drop_never_deletes_inf_edge() {
    let m = fymesher_core::TriMesh::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [5.0, 1.0, 0.0],
            [5.0, 0.0, 1.0],
        ],
        vec![[0, 1, 2], [3, 5, 4], [3, 4, 6], [3, 6, 5], [4, 5, 6]],
    );
    let c = DecimateControls { edge_cost: vec![EdgeCost(0, 2, EdgeMult(f64::INFINITY))], ..ctl() };
    let (_, st, det) = try_decimate_detailed(&m, &DecimateParams { target_faces: 4, controls: Some(c), ..Default::default() }).unwrap();
    let r = det.controls.unwrap();
    assert_eq!(r.inf_edges_in, 1);
    assert_eq!(r.inf_edges_out, 1, "shared drop deleted the inf edge (faces_out={}): {r:?}", st.faces_out);
}
