//! FYM-X2: native collapse controls in the QEM decimator (`DecimateParams::controls`, `decimate_controls`): locked
//! vertices, per-edge cost multipliers, protected curves, budget reporting, validation, and the default path.

use std::collections::BTreeSet;

use fymesher_core::decimate::{try_decimate_detailed, DecimateParams};
use fymesher_core::decimate_controls::{DecimateControls, EdgeCost, EdgeMult, ProtectedCurve};
use fymesher_core::math::dist;
use fymesher_core::primitives::{grid, icosphere};
use fymesher_core::{Error, TriMesh};

fn ctl() -> DecimateControls {
    DecimateControls { version: 1, locked_vertices: vec![], edge_cost: vec![], protected_curves: vec![], curve_tol: None, ids: Default::default() }
}

fn run(m: &TriMesh, target: usize, c: Option<DecimateControls>) -> (TriMesh, fymesher_core::decimate::DecimateStats, fymesher_core::decimate::DecimateDetail) {
    try_decimate_detailed(m, &DecimateParams { target_faces: target, controls: c, ..Default::default() }).unwrap()
}

fn bits(p: [f64; 3]) -> [u64; 3] {
    p.map(f64::to_bits)
}

fn has_edge(m: &TriMesh, a: u32, b: u32) -> bool {
    m.triangles.iter().any(|t| (0..3).any(|k| (t[k] == a && t[(k + 1) % 3] == b) || (t[k] == b && t[(k + 1) % 3] == a)))
}

/// Output vertex id at exactly `p` (bit-identical), if any.
fn vid(m: &TriMesh, p: [f64; 3]) -> Option<u32> {
    m.positions.iter().position(|q| bits(*q) == bits(p)).map(|i| i as u32)
}

/// Open tube: `seg` vertices per ring, `rings` rings from z = 0 to z = 2, radius 1. Vertex id = ring * seg + k.
fn tube(seg: u32, rings: u32) -> TriMesh {
    let mut pos = Vec::new();
    for r in 0..rings {
        let z = 2.0 * r as f64 / (rings - 1) as f64;
        for k in 0..seg {
            let a = std::f64::consts::TAU * k as f64 / seg as f64;
            pos.push([a.cos(), a.sin(), z]);
        }
    }
    let id = |r: u32, k: u32| r * seg + (k % seg);
    let mut t = Vec::new();
    for r in 0..rings - 1 {
        for k in 0..seg {
            t.push([id(r, k), id(r, k + 1), id(r + 1, k + 1)]);
            t.push([id(r, k), id(r + 1, k + 1), id(r + 1, k)]);
        }
    }
    TriMesh::new(pos, t)
}

// ------------------------------------------------------------------------------------------------ default path

/// Empty controls (`{"version": 1}`) give exactly the uncontrolled result (same mesh bits, same stats), with and
/// without stall recovery, on a closed and an open mesh; `detail.controls` is only set with controls.
#[test]
fn empty_controls_are_byte_identical_to_no_controls() {
    for (m, target) in [(icosphere(1.0, 3), 100usize), (grid(12), 40), (tube(16, 9), 60)] {
        for rec in [false, true] {
            let p0 = DecimateParams { target_faces: target, stall_recovery: rec, ..Default::default() };
            let p1 = DecimateParams { controls: Some(ctl()), ..p0.clone() };
            let (a, sa, da) = try_decimate_detailed(&m, &p0).unwrap();
            let (b, sb, db) = try_decimate_detailed(&m, &p1).unwrap();
            assert_eq!(a.triangles, b.triangles);
            assert_eq!(a.positions.iter().map(|p| bits(*p)).collect::<Vec<_>>(), b.positions.iter().map(|p| bits(*p)).collect::<Vec<_>>());
            assert_eq!((sa.collapses, sa.refused, sa.max_error.to_bits()), (sb.collapses, sb.refused, sb.max_error.to_bits()));
            assert!(da.controls.is_none() && db.controls.is_some());
        }
    }
}

// ------------------------------------------------------------------------------------------------ locks

/// A locked vertex survives at its exact coordinates down to a tiny budget (closed sphere and open grid).
#[test]
fn locked_vertices_survive_at_exact_coordinates_down_to_tiny_budget() {
    let s = icosphere(1.0, 3);
    let ids = [0u32, 7, 100, 641];
    let (o, st, det) = run(&s, 8, Some(DecimateControls { locked_vertices: ids.to_vec(), ..ctl() }));
    for &v in &ids {
        assert!(vid(&o, s.positions[v as usize]).is_some(), "locked vertex {v} moved or removed");
    }
    assert!(st.faces_out < 40, "budget barely moved: {}", st.faces_out);
    assert_eq!(det.controls.unwrap().locked_vertices, ids.len());
    let g = grid(10);
    let ids = [0u32, 5, 60, 61];
    let (o, _, _) = run(&g, 4, Some(DecimateControls { locked_vertices: ids.to_vec(), ..ctl() }));
    for &v in &ids {
        assert!(vid(&o, g.positions[v as usize]).is_some(), "grid locked vertex {v} moved or removed");
    }
}

/// Locking every vertex makes the budget unreachable: nothing collapses, the report says so with the exact lower
/// bound (closed genus-0 mesh: 2 L - 4 faces), and the result is the input.
#[test]
fn unreachable_budget_reports_lower_bound_and_reason() {
    let s = icosphere(1.0, 2);
    let all: Vec<u32> = (0..s.n_verts() as u32).collect();
    let (o, st, det) = run(&s, 10, Some(DecimateControls { locked_vertices: all, ..ctl() }));
    assert_eq!(o.n_faces(), s.n_faces());
    assert_eq!(st.collapses, 0);
    let r = det.controls.unwrap();
    assert!(!r.budget_reached);
    assert_eq!(r.lower_bound_faces, Some(2 * s.n_verts() - 4));
    assert!(r.message.contains("target_faces 10 not reached") && r.message.contains("no fewer than 320 faces"), "{}", r.message);
    // reachable budget: flag set, no message
    let (_, _, det) = run(&s, 100, Some(DecimateControls { locked_vertices: vec![3], ..ctl() }));
    let r = det.controls.unwrap();
    assert!(r.budget_reached && r.message.is_empty(), "{r:?}");
}

// ------------------------------------------------------------------------------------------------ edge costs

fn collapsed_edge(m: &TriMesh, face_alive: &[bool]) -> (u32, u32) {
    let dead: Vec<[u32; 3]> = face_alive.iter().enumerate().filter(|(_, &a)| !a).map(|(f, _)| m.triangles[f]).collect();
    assert_eq!(dead.len(), 2, "exactly one interior collapse expected");
    let common: Vec<u32> = dead[0].iter().copied().filter(|v| dead[1].contains(v)).collect();
    assert_eq!(common.len(), 2);
    (common[0].min(common[1]), common[0].max(common[1]))
}

/// A 2-choice prediction: on a sphere with a one-collapse budget the cheapest edge `e1` collapses; with `e1` at
/// `"inf"` the next edge `e2` collapses. Then a large finite multiplier on `e1` (prediction: `e2` goes first) and a
/// 0 multiplier on `e2` (prediction: `e2`'s key drops to 0, it goes first) both give exactly the `e1 = inf` result,
/// and a multiplier of 1 on `e1` changes nothing.
#[test]
fn finite_multiplier_changes_collapse_order_as_predicted() {
    // a slightly irregular sphere so the cheapest edges are unique
    let mut s = icosphere(1.0, 2);
    for (i, p) in s.positions.iter_mut().enumerate() {
        let f = 1.0 + 0.02 * ((i * 7919 % 101) as f64 / 101.0);
        *p = p.map(|x| x * f);
    }
    let target = s.n_faces() - 2;
    let e = |a: u32, b: u32, m: f64| EdgeCost(a, b, EdgeMult(m));
    let (o_plain, _, d_plain) = run(&s, target, None);
    let e1 = collapsed_edge(&s, &d_plain.face_alive);
    let (o_inf, _, d_inf) = run(&s, target, Some(DecimateControls { edge_cost: vec![e(e1.0, e1.1, f64::INFINITY)], ..ctl() }));
    let e2 = collapsed_edge(&s, &d_inf.face_alive);
    assert_ne!(e1, e2);
    assert_ne!(o_plain.positions, o_inf.positions);
    let (o_big, _, d_big) = run(&s, target, Some(DecimateControls { edge_cost: vec![e(e1.0, e1.1, 1e200)], ..ctl() }));
    assert_eq!(collapsed_edge(&s, &d_big.face_alive), e2);
    assert_eq!(o_big.positions, o_inf.positions);
    let (o_zero, _, d_zero) = run(&s, target, Some(DecimateControls { edge_cost: vec![e(e2.0, e2.1, 0.0)], ..ctl() }));
    assert_eq!(collapsed_edge(&s, &d_zero.face_alive), e2);
    assert_eq!(o_zero.positions, o_inf.positions);
    let (o_one, _, _) = run(&s, target, Some(DecimateControls { edge_cost: vec![e(e1.0, e1.1, 1.0)], ..ctl() }));
    assert_eq!(o_one.positions, o_plain.positions);
}

/// An infinite-cost edge is still present: one `inf` edge on a sphere decimated to a tiny budget is still an edge of
/// the output (followed through the collapses that move its end points); an `inf` star (every edge of one vertex) keeps
/// that vertex in place like a lock while the rest of the sphere decimates.
#[test]
fn infinite_cost_edge_is_still_present() {
    let s = icosphere(1.0, 3);
    let (a, b) = (s.triangles[0][0], s.triangles[0][1]);
    let (_, st, det) = run(&s, 8, Some(DecimateControls { edge_cost: vec![EdgeCost(a, b, EdgeMult(f64::INFINITY))], ..ctl() }));
    assert!(st.faces_out <= 40, "{}", st.faces_out);
    assert_eq!(det.controls.unwrap().inf_edges_out, 1);
    // with the end points locked (so they can be found by position) the edge itself is in the output
    let pa = s.positions[a as usize];
    let c = DecimateControls { edge_cost: vec![EdgeCost(a, b, EdgeMult(f64::INFINITY))], locked_vertices: vec![a], ..ctl() };
    let (o, _, det) = run(&s, 8, Some(c));
    assert_eq!(det.controls.unwrap().inf_edges_out, 1);
    assert!(vid(&o, pa).is_some());
    // the inf star of vertex v: v can never be an end point of a collapse, so it never moves
    let v = 200u32;
    let star: BTreeSet<u32> = s.triangles.iter().filter(|t| t.contains(&v)).flat_map(|t| t.iter().copied()).filter(|&x| x != v).collect();
    let edges: Vec<EdgeCost> = star.iter().map(|&x| EdgeCost(v, x, EdgeMult(f64::INFINITY))).collect();
    let (o, st, det) = run(&s, 60, Some(DecimateControls { edge_cost: edges, ..ctl() }));
    let ov = vid(&o, s.positions[v as usize]).expect("the inf star's centre moved");
    assert!(st.faces_out <= 60, "{}", st.faces_out);
    let r = det.controls.unwrap();
    let deg = o.triangles.iter().filter(|t| t.contains(&ov)).count();
    assert_eq!(r.inf_edges_out, deg, "every edge of the centre is an inf edge");
    assert_eq!(r.refused_edge_inf, 0, "inf edges are never queued");
}

// ------------------------------------------------------------------------------------------------ curves

/// Ring `r` of a `tube(seg, ..)` as a closed curve.
fn ring(seg: u32, r: u32) -> Vec<u32> {
    (0..seg).map(|k| r * seg + k).collect()
}

/// The output polyline of a protected closed curve: the output ids at the original positions of the curve vertices
/// that survived (in curve order).
fn surviving(m: &TriMesh, o: &TriMesh, curve: &[u32]) -> Vec<(usize, u32)> {
    curve.iter().enumerate().filter_map(|(k, &v)| vid(o, m.positions[v as usize]).map(|x| (k, x))).collect()
}

fn dist_seg(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let l2 = ab.iter().map(|x| x * x).sum::<f64>();
    let t = if l2 > 0.0 { (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1] + (p[2] - a[2]) * ab[2]) / l2).clamp(0.0, 1.0) } else { 0.0 };
    dist(p, [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]])
}

/// A protected closed circle on a cylinder (tol 0): all its vertices stay at their exact positions, consecutive ones
/// stay connected (closed loop), and the budget is still reached elsewhere. Without the curve the ring is decimated.
#[test]
fn protected_closed_circle_survives_exactly_with_zero_tolerance() {
    let (seg, rings) = (32u32, 17u32);
    let m = tube(seg, rings);
    let c = ring(seg, 8);
    let curve = ProtectedCurve { vertices: c.clone(), closed: true, corners: vec![] };
    let (o, st, det) = run(&m, 300, Some(DecimateControls { protected_curves: vec![curve], curve_tol: Some(0.0), ..ctl() }));
    assert!(st.faces_out <= 300, "budget not reached: {} ({:?})", st.faces_out, det.controls);
    let sv = surviving(&m, &o, &c);
    assert_eq!(sv.len(), seg as usize, "a ring vertex moved or was removed");
    for w in 0..sv.len() {
        let (x, y) = (sv[w].1, sv[(w + 1) % sv.len()].1);
        assert!(has_edge(&o, x, y), "ring segment {w} lost: the curve is not closed");
    }
    let r = det.controls.unwrap();
    assert_eq!((r.curve_vertices, r.curve_vertices_out, r.curve_collapses), (32, 32, 0));
    let (o0, _, _) = run(&m, 300, None);
    assert!(surviving(&m, &o0, &c).len() < seg as usize, "uncontrolled run keeps the ring anyway: test is vacuous");
}

/// With a tolerance the curve may coarsen ALONG itself: survivors are original curve vertices (exact positions), the
/// loop stays closed, every original curve vertex is within tol of the coarse polyline, and some were removed.
#[test]
fn protected_curve_coarsens_along_itself_within_tolerance() {
    let (seg, rings) = (32u32, 17u32);
    let m = tube(seg, rings);
    let c = ring(seg, 8);
    let rel = 0.01;
    let tol = rel * m.bbox_diag();
    let curve = ProtectedCurve { vertices: c.clone(), closed: true, corners: vec![c[3]] };
    // a budget below what the full 32-vertex ring allows: the ring has to coarsen along itself
    let (o, st, det) = run(&m, 24, Some(DecimateControls { protected_curves: vec![curve], curve_tol: Some(rel), ..ctl() }));
    let r = det.controls.unwrap();
    let sv = surviving(&m, &o, &c);
    assert!(sv.len() >= 3 && sv.len() < seg as usize, "survivors {} (report {r:?}, faces {})", sv.len(), st.faces_out);
    assert!(r.curve_collapses > 0 && r.refused_curve_tol > 0, "{r:?}");
    assert_eq!(sv.len(), r.curve_vertices_out);
    assert!(sv.iter().any(|&(k, _)| k == 3), "the corner was removed");
    for w in 0..sv.len() {
        let ((k0, x), (k1, y)) = (sv[w], sv[(w + 1) % sv.len()]);
        assert!(has_edge(&o, x, y), "coarse segment {k0}-{k1} is not an edge");
        let (pa, pb) = (m.positions[c[k0] as usize], m.positions[c[k1] as usize]);
        let mut k = (k0 + 1) % c.len();
        while k != k1 {
            let d = dist_seg(m.positions[c[k] as usize], pa, pb);
            assert!(d <= tol * (1.0 + 1e-9), "curve vertex {k} is {d} from its chord, tol {tol}");
            k = (k + 1) % c.len();
        }
    }
    // no output vertex lies on the ring plane except the survivors (nothing moved onto / off the curve)
    let on_plane = o.positions.iter().filter(|p| (p[2] - 1.0).abs() < 1e-12).count();
    assert_eq!(on_plane, sv.len());
}

/// An open curve's end points and corners are locked; its interior may coarsen; a vertex shared by two curves (a
/// crossing) is locked.
#[test]
fn open_curve_end_points_corners_and_crossings_are_locked() {
    let g = grid(12);
    let n = 13u32;
    let row: Vec<u32> = (2..=10).map(|i| 6 * n + i).collect(); // y = 0.5, x = 2/12 ..= 10/12
    let col: Vec<u32> = (2..=10).map(|j| j * n + 6).collect(); // x = 0.5, crossing at (6, 6)
    let cross = 6 * n + 6;
    let corner = 6 * n + 4;
    let c = DecimateControls {
        protected_curves: vec![
            ProtectedCurve { vertices: row.clone(), closed: false, corners: vec![corner] },
            ProtectedCurve { vertices: col.clone(), closed: false, corners: vec![] },
        ],
        curve_tol: Some(0.0),
        ..ctl()
    };
    let (o, _, det) = run(&g, 30, Some(c));
    for v in [row[0], *row.last().unwrap(), col[0], *col.last().unwrap(), cross, corner] {
        assert!(vid(&o, g.positions[v as usize]).is_some(), "locked curve vertex {v} lost");
    }
    let r = det.controls.unwrap();
    // straight curves with tol 0 may drop their collinear interior vertices
    assert!(r.curve_collapses > 0, "{r:?}");
    assert_eq!(r.locked_vertices, 6); // 4 end points, 1 corner, 1 crossing
}

// ------------------------------------------------------------------------------------------------ validation

fn err_of(m: &TriMesh, c: DecimateControls) -> String {
    match try_decimate_detailed(m, &DecimateParams { target_faces: 10, controls: Some(c), ..Default::default() }) {
        Err(Error::Invalid(s)) => s,
        Err(e) => panic!("expected Invalid, got {e:?}"),
        Ok(_) => panic!("accepted"),
    }
}

/// Every rejection path of a controls document (JSON parse + shape + mesh checks), with a message naming the field.
#[test]
fn malformed_controls_are_rejected_with_clear_errors() {
    let s = icosphere(1.0, 1);
    let nv = s.n_verts() as u32;
    let (a, b) = (s.triangles[0][0], s.triangles[0][1]);
    let non_edge = (0..nv).find(|&x| x != a && !s.triangles.iter().any(|t| t.contains(&a) && t.contains(&x))).unwrap();
    let cases: Vec<(DecimateControls, &str)> = vec![
        (DecimateControls { version: 2, ..ctl() }, "version 2 is not supported"),
        (DecimateControls { locked_vertices: vec![nv], ..ctl() }, "locked_vertices[0] = 42 is out of range for 42 vertices"),
        (DecimateControls { edge_cost: vec![EdgeCost(a, b, EdgeMult(-1.0))], ..ctl() }, "must be finite and >= 0"),
        (DecimateControls { edge_cost: vec![EdgeCost(a, b, EdgeMult(f64::NAN))], ..ctl() }, "must be finite and >= 0"),
        (DecimateControls { edge_cost: vec![EdgeCost(a, b, EdgeMult(f64::NEG_INFINITY))], ..ctl() }, "must be finite and >= 0"),
        (DecimateControls { edge_cost: vec![EdgeCost(a, a, EdgeMult(1.0))], ..ctl() }, "two different vertices"),
        (DecimateControls { edge_cost: vec![EdgeCost(a, nv + 5, EdgeMult(1.0))], ..ctl() }, "out of range"),
        (DecimateControls { edge_cost: vec![EdgeCost(a, non_edge, EdgeMult(1.0))], ..ctl() }, "is not an edge of the mesh"),
        (DecimateControls { edge_cost: vec![EdgeCost(a, b, EdgeMult(1.0)), EdgeCost(b, a, EdgeMult(2.0))], ..ctl() }, "edge_cost[1] repeats the edge"),
        (
            DecimateControls { protected_curves: vec![ProtectedCurve { vertices: vec![a], closed: false, corners: vec![] }], curve_tol: Some(0.0), ..ctl() },
            "needs at least 2",
        ),
        (
            DecimateControls { protected_curves: vec![ProtectedCurve { vertices: vec![a, b], closed: true, corners: vec![] }], curve_tol: Some(0.0), ..ctl() },
            "needs at least 3",
        ),
        (
            DecimateControls { protected_curves: vec![ProtectedCurve { vertices: vec![a, b, a], closed: false, corners: vec![] }], curve_tol: Some(0.0), ..ctl() },
            "repeats vertex",
        ),
        (
            DecimateControls { protected_curves: vec![ProtectedCurve { vertices: vec![a, b], closed: false, corners: vec![non_edge] }], curve_tol: Some(0.0), ..ctl() },
            "which is not on the curve",
        ),
        (
            DecimateControls { protected_curves: vec![ProtectedCurve { vertices: vec![a, non_edge], closed: false, corners: vec![] }], curve_tol: Some(0.0), ..ctl() },
            "is not an edge of the mesh",
        ),
        (
            DecimateControls { protected_curves: vec![ProtectedCurve { vertices: vec![a, nv], closed: false, corners: vec![] }], curve_tol: Some(0.0), ..ctl() },
            "protected_curves[0].vertices[1] = 42 is out of range",
        ),
        (
            DecimateControls { protected_curves: vec![ProtectedCurve { vertices: vec![a, b], closed: false, corners: vec![] }], ..ctl() },
            "curve_tol is required",
        ),
        (DecimateControls { curve_tol: Some(-0.1), ..ctl() }, "curve_tol -0.1 must be finite and >= 0"),
        (DecimateControls { curve_tol: Some(f64::INFINITY), ..ctl() }, "must be finite and >= 0"),
    ];
    for (c, needle) in cases {
        let e = err_of(&s, c.clone());
        assert!(e.contains(needle) && e.contains("controls"), "{c:?}: '{e}' lacks '{needle}'");
    }
    // JSON-level rejections
    for (doc, needle) in [
        (r#"{"locked_vertices":[1]}"#, "missing field `version`"),
        (r#"{"version":1,"nope":1}"#, "unknown field `nope`"),
        (r#"{"version":1,"edge_cost":[[0,1,"nan"]]}"#, "is not a number or \"inf\""),
        (r#"{"version":1,"edge_cost":[[0,1,1e999]]}"#, "invalid JSON"),
        (r#"{"version":1,"edge_cost":[[0,1]]}"#, "invalid JSON"),
        (r#"{"version":1,"locked_vertices":[-1]}"#, "invalid JSON"),
        (r#"{"version":1,"protected_curves":[{"vertices":[0,1],"open":true}]}"#, "unknown field `open`"),
        (r#"{"version":1,"locked_vertices":[[[[[[[[[1]]]]]]]]]}"#, "nest"),
    ] {
        let e = DecimateControls::from_json_slice("--controls", doc.as_bytes()).unwrap_err().to_string();
        assert!(e.contains(needle) && e.contains("--controls"), "{doc}: '{e}' lacks '{needle}'");
    }
    // "inf" parses, round-trips, and serialises back as "inf"
    let c = DecimateControls::from_json_slice("x", br#"{"version":1,"edge_cost":[[0,1,"inf"],[1,2,2.5]],"curve_tol":0.5}"#).unwrap();
    assert_eq!(c.edge_cost[0].2 .0, f64::INFINITY);
    let j = serde_json::to_string(&c).unwrap();
    assert!(j.contains(r#"[0,1,"inf"]"#), "{j}");
    assert_eq!(DecimateControls::from_json_slice("x", j.as_bytes()).unwrap(), c);
}

// ------------------------------------------------------------------------------------------------ GLM-R1 d-2 (red-first)

/// GLM-R1 d-2: stall-recovery passes 3 / 4 (`allow_topo = true`) must still enforce `edge_blocked_by_lock`, so a
/// locked interior vertex never takes an unlocked boundary vertex's place (never ends up on an open boundary).
#[test]
fn locked_interior_vertex_never_becomes_boundary_in_stall_recovery() {
    // 3-face open pyramid cap: vertex 0 is interior (all 3 incident edges have degree 2); vertices 1, 2, 3 form a
    // 3-edge boundary loop. Pass 1 and pass 2 stall (link condition on boundary edges; edge_blocked_by_lock on spoke
    // edges). Pass 3/4 runs with allow_topo = true and must NOT collapse (0, i) to turn locked interior vertex 0 into
    // a boundary vertex.
    let m = TriMesh::new(
        vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [-0.5, 0.8660254, 0.0], [-0.5, -0.8660254, 0.0]],
        vec![[0, 1, 2], [0, 2, 3], [0, 3, 1]],
    );
    let check = |dp: DecimateParams, tag: &str| {
        let (o, st, _det) = try_decimate_detailed(&m, &dp).unwrap();
        let v0 = vid(&o, m.positions[0]).unwrap_or_else(|| panic!("[{tag}] locked interior vertex 0 lost"));
        let et = fymesher_core::edges::EdgeTable::build(&o.triangles);
        let bnd_edges_at_v0 = (0..et.len())
            .filter(|&e| {
                let (a, b) = fymesher_core::edges::unkey(et.keys[e]);
                (a == v0 || b == v0) && et.degree(e) == 1
            })
            .count();
        assert_eq!(
            bnd_edges_at_v0, 0,
            "[{tag}] locked interior vertex 0 ended up on an open boundary ({bnd_edges_at_v0} bnd edges, faces_out={})",
            st.faces_out
        );
    };
    // Both DecimateParams::locked and DecimateControls::locked_vertices
    check(
        DecimateParams {
            target_faces: 1,
            locked: Some(vec![true, false, false, false]),
            stall_recovery: true,
            stall_allow_topology_change: true,
            ..Default::default()
        },
        "params.locked",
    );
    check(
        DecimateParams {
            target_faces: 1,
            controls: Some(DecimateControls { locked_vertices: vec![0], ..ctl() }),
            stall_recovery: true,
            stall_allow_topology_change: true,
            ..Default::default()
        },
        "controls.locked_vertices",
    );
}

// ------------------------------------------------------------------------------------------------ mutant killers (X2v)

/// Kills mutant M3a (`pre_check` EdgeInf branch): when all edges are marked `"inf"` and pass 1 stalls above target,
/// `stalled_edge_inf` must count them and `inf_edges_out` must equal the input edge count.
#[test]
fn stalled_inf_edges_are_counted_in_report() {
    let s = icosphere(1.0, 1);
    let edges: Vec<EdgeCost> = s.edges().into_iter().map(|(a, b)| EdgeCost(a, b, EdgeMult(f64::INFINITY))).collect();
    let n_edges = edges.len();
    let (o, st, det) = run(&s, 10, Some(DecimateControls { edge_cost: edges, ..ctl() }));
    assert_eq!(o.n_faces(), s.n_faces());
    assert_eq!(st.collapses, 0);
    let r = det.controls.unwrap();
    assert!(!r.budget_reached);
    assert_eq!(r.stalled_edge_inf, n_edges, "expected all {n_edges} inf edges counted as stalled: {r:?}");
    assert_eq!(r.inf_edges_out, n_edges);
}

/// Kills mutant M5 (`pre_check` curve rules): an off-curve boundary vertex adjacent to an interior curve vertex must
/// never collapse onto the curve (`bnd[o] && !bnd[c]`), and `refused_curve` / `stalled_curve` must count it.
#[test]
fn off_curve_boundary_cannot_collapse_onto_interior_curve() {
    // 2x2 grid (vertices 0..9, 8 faces): center vertex 4 is interior, lifted slightly in z so curve_tol=0 keeps 4
    // on the curve [3, 4, 5]. Off-curve boundary vertices 1 and 7 connect directly to interior curve vertex 4:
    // collapsing (1, 4) or (7, 4) onto 4 would drag the boundary onto interior curve vertex 4, which pre_check
    // forbids (`bnd[o] && !bnd[c]`).
    let mut g = grid(2);
    g.positions[4][2] = 0.2;
    let curve = ProtectedCurve { vertices: vec![3, 4, 5], closed: false, corners: vec![] };
    let (o, _st, det) = run(&g, 1, Some(DecimateControls { protected_curves: vec![curve], curve_tol: Some(0.0), ..ctl() }));
    let r = det.controls.unwrap();
    assert!(r.refused_curve > 0 || r.stalled_curve > 0, "expected pre_check curve refusals/stalls: {r:?}");
    let v4 = vid(&o, g.positions[4]).expect("interior curve vertex 4 lost despite curve_tol=0");
    let et = fymesher_core::edges::EdgeTable::build(&o.triangles);
    let bnd_at_4 = (0..et.len())
        .filter(|&e| {
            let (a, b) = fymesher_core::edges::unkey(et.keys[e]);
            (a == v4 || b == v4) && et.degree(e) == 1
        })
        .count();
    assert_eq!(bnd_at_4, 0, "interior curve vertex 4 was pulled onto boundary: {o:?}");
}

/// Kills mutant M7 (unscaled QEM error stats): large finite edge multipliers must not inflate `st.max_error` or
/// `detail.max_norm_error_sq`; also verifies finite multipliers merge via `max` across collapses.
#[test]
fn scaled_edge_cost_keeps_reported_max_error_unscaled_and_merges_max() {
    let s = icosphere(1.0, 2);
    // Scale every edge by 1e9 so whichever edge collapses, its queue key is ~1e9x the QEM error.
    let edges: Vec<EdgeCost> = s.edges().into_iter().map(|(a, b)| EdgeCost(a, b, EdgeMult(1e9))).collect();
    let (_, st0, d0) = run(&s, 200, None);
    let (_, st1, d1) = run(&s, 200, Some(DecimateControls { edge_cost: edges, ..ctl() }));
    assert!(st0.max_error > 0.0 && st0.max_error < 1.0, "sanity: plain max_error={}", st0.max_error);
    assert!(
        st1.max_error < 10.0 * st0.max_error,
        "max_error was inflated by 1e9 multiplier: scaled={} vs plain={}",
        st1.max_error,
        st0.max_error
    );
    assert!(
        d1.max_norm_error_sq < 10.0 * d0.max_norm_error_sq,
        "max_norm_error_sq was inflated by 1e9 multiplier: scaled={} vs plain={}",
        d1.max_norm_error_sq,
        d0.max_norm_error_sq
    );
    // Negative zero multiplier must be normalized to +0.0 (no -0.0 cost / bit drift vs +0.0)
    let (a, b) = (s.triangles[0][0], s.triangles[0][1]);
    let (o_p, sp, _) = run(&s, 200, Some(DecimateControls { edge_cost: vec![EdgeCost(a, b, EdgeMult(0.0))], ..ctl() }));
    let (o_n, sn, _) = run(&s, 200, Some(DecimateControls { edge_cost: vec![EdgeCost(a, b, EdgeMult(-0.0))], ..ctl() }));
    assert_eq!(o_p.triangles, o_n.triangles);
    assert_eq!(sp.max_error.to_bits(), sn.max_error.to_bits());
}

/// Verifies critical-read fix C1: if a curve has a locked corner coincident with an adjacent unlocked curve vertex
/// (e.g. direct API call on an unwelded mesh), collapsing that edge must drop the unlocked vertex, not the locked corner.
#[test]
fn coincident_locked_corner_on_curve_is_not_dropped() {
    let mut g = grid(4);
    let n = 5u32;
    let row: Vec<u32> = (0..=4).map(|i| 2 * n + i).collect();
    // Make row[1] coincident with locked corner row[2]
    let corner = row[2];
    g.positions[row[1] as usize] = g.positions[corner as usize];
    let c = DecimateControls {
        protected_curves: vec![ProtectedCurve { vertices: row.clone(), closed: false, corners: vec![corner] }],
        curve_tol: Some(0.0),
        ..ctl()
    };
    let (o, _, det) = run(&g, 16, Some(c));
    let r = det.controls.unwrap();
    assert!(vid(&o, g.positions[corner as usize]).is_some(), "locked corner lost");
    assert!(r.curve_vertices_out >= 3, "open curve lost endpoints or corner: {r:?}");
}
