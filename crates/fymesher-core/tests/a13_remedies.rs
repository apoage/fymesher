//! FYM-A13 remedies: `clean.t210` `cut_sheets` (Gueziec et al. 2001 cut finished at the singular edges / vertices,
//! stitched back by sheet) and `stall_guard.until_budget` (the error bound reports its trip and the run goes on).
use fymesher_core::clean::{clean, cut_nonmanifold, cut_sheets, CleanParams};
use fymesher_core::decimate::{try_decimate_detailed, DecimateParams, StallGuard, StallGuardSpec};
use fymesher_core::edges::EdgeTable;
use fymesher_core::TriMesh;

/// Closed tetrahedron on the 4 given vertex ids, faces oriented outward (positions needed for the orientation).
fn tetra_faces(p: &[[f64; 3]], v: [u32; 4]) -> Vec<[u32; 3]> {
    let c: [f64; 3] = (0..3).map(|k| v.iter().map(|&i| p[i as usize][k]).sum::<f64>() / 4.0).collect::<Vec<_>>().try_into().unwrap();
    let f = [[v[0], v[1], v[2]], [v[0], v[3], v[1]], [v[1], v[3], v[2]], [v[0], v[2], v[3]]];
    f.iter()
        .map(|&t| {
            let (a, b, d) = (p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]);
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let w = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
            let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
            let o = [a[0] - c[0], a[1] - c[1], a[2] - c[2]];
            if n[0] * o[0] + n[1] * o[1] + n[2] * o[2] >= 0.0 {
                t
            } else {
                [t[0], t[2], t[1]]
            }
        })
        .collect()
}

fn degrees(tris: &[[u32; 3]]) -> (usize, usize) {
    let et = EdgeTable::build(tris);
    let nm = (0..et.len()).filter(|&e| et.degree(e) > 2).count();
    let bnd = (0..et.len()).filter(|&e| et.degree(e) == 1).count();
    (nm, bnd)
}

/// Two closed tetrahedra on the edge a = 0, b = 1 (the z axis) whose solid wedges CROSS: A spans 0..90 degrees around
/// the edge, B spans 45..135 degrees (interpenetrating parts glued at one edge, as in a bake mesh).
fn crossing_pair() -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let p = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [s, s, 0.5], [-s, s, 0.5]];
    let mut t = tetra_faces(&p, [0, 1, 2, 3]);
    t.extend(tetra_faces(&p, [0, 1, 4, 5]));
    (p, t)
}

#[test]
fn a13_cut_sheets_separates_crossing_sheets_glued_at_an_edge() {
    let (mut p, mut t) = crossing_pair();
    assert_eq!(degrees(&t), (1, 0));
    let n0 = t.clone();
    let st = cut_sheets(&mut p, &mut t);
    assert_eq!((st.nonmanifold_edges_in, st.edges_separated, st.edge_copies), (1, 1, 2));
    assert_eq!((st.components_in, st.components_after, st.nonmanifold_edges_after), (1, 2, 0));
    assert_eq!((st.vertices_split, st.vertex_copies), (2, 2));
    assert_eq!(degrees(&t), (0, 0), "both sheets closed, no boundary made");
    // a vertex-only remap: same face count and order, same positions per corner
    assert_eq!(t.len(), n0.len());
    for (a, b) in t.iter().zip(&n0) {
        for k in 0..3 {
            assert_eq!(p[a[k] as usize], p[b[k] as usize]);
        }
    }
}

#[test]
fn a13_cut_sheets_finishes_what_the_angle_cut_leaves() {
    // the A11 angle cut alone, then the sheet cut: the sheets end separate and closed either way
    let (mut p, mut t) = crossing_pair();
    let _ = cut_nonmanifold(&mut p, &mut t);
    let after_a11 = degrees(&t);
    let st = cut_sheets(&mut p, &mut t);
    assert_eq!(degrees(&t), (0, 0));
    assert_eq!(st.components_after, 2, "after A11 {after_a11:?}: {st:?}");
}

#[test]
fn a13_cut_sheets_never_makes_a_boundary_at_a_fin() {
    // a closed tetrahedron with one extra triangle (a fin) on edge 0-1: the sheet owns 2 faces, the fin 1; separating
    // would leave the fin's edge with one face: the edge stays joined
    let mut p = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, -1.0, -1.0]];
    let mut t = tetra_faces(&p, [0, 1, 2, 3]);
    t.push([0, 1, 4]);
    let (nm0, b0) = degrees(&t);
    let st = cut_sheets(&mut p, &mut t);
    assert_eq!((st.edges_separated, st.edge_copies, st.vertex_copies), (0, 0, 0));
    assert_eq!(degrees(&t), (nm0, b0));
}

#[test]
fn a13_cut_sheets_splits_a_pinch_vertex_and_is_a_no_op_on_a_manifold() {
    let mut p = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    let mut t = tetra_faces(&p, [0, 1, 2, 3]);
    t.extend(tetra_faces(&p, [0, 4, 5, 6]));
    let st = cut_sheets(&mut p, &mut t);
    assert_eq!((st.vertices_split, st.vertex_copies, st.components_after), (1, 1, 2));
    assert_eq!(p.len(), 8);
    // manifold input: nothing changes
    let mut p1 = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut t1 = tetra_faces(&p1, [0, 1, 2, 3]);
    let t1c = t1.clone();
    let st1 = cut_sheets(&mut p1, &mut t1);
    assert_eq!((st1.vertex_copies, st1.edge_copies), (0, 0));
    assert_eq!(t1, t1c);
}

#[test]
fn a13_clean_param_cut_sheets_is_opt_in_and_reported() {
    let (p, t) = crossing_pair();
    let m = TriMesh::new(p, t);
    let base = CleanParams {
        weld: 1e-7,
        min_escapes: 0,
        strip: false,
        strip_after_seal: false,
        repair_k3: false,
        repair_partner: false,
        repair_patches: false,
        fix_nonmanifold: false,
        fix_orientation: false,
        seal: false,
        passes: 1,
        cut_nonmanifold: true,
        ..CleanParams::default()
    };
    let (_, r0) = clean(&m, &base, &|_| {});
    assert!(r0.sheet_cut.is_none());
    let j0 = serde_json::to_value(&r0).unwrap();
    assert!(j0["params"].get("cut_sheets").is_none(), "off: not in the report's params (default bytes)");
    let (o1, r1) = clean(&m, &CleanParams { cut_sheets: true, ..base }, &|_| {});
    let st = r1.sheet_cut.expect("reported when on");
    assert_eq!(st.components_after, 2);
    assert_eq!(o1.n_faces(), 8);
    assert_eq!(degrees(&o1.triangles), (0, 0));
}

/// Closed cone with ring `lock_ring` locked (same fixture as e1_stall_guard.rs): stalls above a 40-face budget.
fn cone(nr: usize, ns: usize, lock_ring: usize) -> (TriMesh, Vec<bool>) {
    let mut v = vec![[0.0, 0.0, 2.0]];
    for r in 1..=nr {
        let t = r as f64 / nr as f64;
        for s in 0..ns {
            let a = 2.0 * std::f64::consts::PI * s as f64 / ns as f64;
            v.push([t * a.cos(), t * a.sin(), 2.0 * (1.0 - t)]);
        }
    }
    v.push([0.0, 0.0, 0.0]);
    let vid = |r: usize, s: usize| (1 + (r - 1) * ns + (s % ns)) as u32;
    let mut f = Vec::new();
    for s in 0..ns {
        f.push([0, vid(1, s), vid(1, s + 1)]);
    }
    for r in 1..nr {
        for s in 0..ns {
            let (a, b, c, d) = (vid(r, s), vid(r + 1, s), vid(r + 1, s + 1), vid(r, s + 1));
            f.push([a, b, c]);
            f.push([a, c, d]);
        }
    }
    let cb = (v.len() - 1) as u32;
    for s in 0..ns {
        f.push([cb, vid(nr, s + 1), vid(nr, s)]);
    }
    let mut lock = vec![false; v.len()];
    for s in 0..ns {
        lock[vid(lock_ring, s) as usize] = true;
    }
    (TriMesh::new(v, f), lock)
}

#[test]
fn a13_until_budget_reports_the_trip_and_goes_on() {
    let (m, lock) = cone(30, 48, 3);
    let base = DecimateParams { target_faces: 40, locked: Some(lock), ..Default::default() };
    let (d0, s0, _) = try_decimate_detailed(&m, &base).unwrap();
    let (d1, s1, _) = try_decimate_detailed(&m, &DecimateParams { stall_guard: Some(StallGuard::default()), ..base.clone() }).unwrap();
    assert_eq!(s1.stopped.as_deref(), Some("error_bound"));
    assert!(s1.error_bound_passed.is_none());
    let ub = StallGuard { until_budget: true, ..StallGuard::default() };
    let (d2, s2, _) = try_decimate_detailed(&m, &DecimateParams { stall_guard: Some(ub), ..base }).unwrap();
    // the run went on: same mesh as without a guard, and the trip point is the guarded stop
    assert_eq!(d2.triangles, d0.triangles);
    assert_eq!(d2.positions, d0.positions);
    assert_ne!(s2.stopped.as_deref(), Some("error_bound"));
    let x = s2.error_bound_passed.clone().expect("trip reported");
    assert_eq!(x.faces, d1.n_faces());
    assert_eq!(x.cost, s1.stop_cost.unwrap());
    assert!(x.error > 0.0);
    assert!(s0.faces_out < s1.faces_out);
    let j = serde_json::to_value(&s2).unwrap();
    assert_eq!(j["error_bound_passed"]["faces"], serde_json::json!(d1.n_faces()));
    // recipe form; off = not written (default bytes)
    let spec: StallGuardSpec = serde_json::from_value(serde_json::json!({"until_budget": true})).unwrap();
    assert!(spec.resolve().unwrap().until_budget);
    let off = serde_json::to_value(StallGuard::default()).unwrap();
    assert!(off.get("until_budget").is_none());
}
