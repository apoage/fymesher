//! FYM-A11: `clean.t210` opened closed game bake meshes at their NON-MANIFOLD edges (two closed sheets touching at a
//! shared triangle = an opposite-winding duplicate face pair, or at a shared edge: 4 faces on one edge). The weld-only
//! recipe dropped one face of each duplicate pair and the sanitize step then dropped all but one face on every edge
//! with more than two faces, cascading into thousands of open edges. `cut_nonmanifold` (opt-in here; on by default
//! under `run --attributes`) cuts such edges instead (Gueziec, Taubin, Lazarus, Horn 2001, "Cutting and stitching":
//! the vertices of a non-manifold edge are split per manifold face fan, every face is kept), so the position-welded
//! output keeps 0 boundary edges.

use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::primitives::icosphere;
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;
use serde_json::json;

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn unit(a: [f64; 3]) -> [f64; 3] {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

/// Two closed icospheres touching at one face (`face = true`: a shared triangle, opposite winding) or at one edge
/// (`face = false`): sphere B is sphere A mirrored across the supporting plane of that face / edge, winding reversed,
/// the shared vertices copied bit-exactly. Vertices are NOT shared by index (as a seam-split load gives them).
pub fn glued_spheres(face: bool) -> TriMesh {
    let a = icosphere(1.0, 2);
    let t = a.triangles[0];
    let (pa, pb, pc) = (a.positions[t[0] as usize], a.positions[t[1] as usize], a.positions[t[2] as usize]);
    let n = if face {
        unit(cross(sub(pb, pa), sub(pc, pa)))
    } else {
        let adj: Vec<[u32; 3]> = a.triangles.iter().copied().filter(|f| f.contains(&t[0]) && f.contains(&t[1])).collect();
        assert_eq!(adj.len(), 2);
        let nn: Vec<[f64; 3]> = adj
            .iter()
            .map(|f| unit(cross(sub(a.positions[f[1] as usize], a.positions[f[0] as usize]), sub(a.positions[f[2] as usize], a.positions[f[0] as usize]))))
            .collect();
        unit([nn[0][0] + nn[1][0], nn[0][1] + nn[1][1], nn[0][2] + nn[1][2]])
    };
    let keep: Vec<u32> = if face { t.to_vec() } else { vec![t[0], t[1]] };
    let mut pos = a.positions.clone();
    for (i, p) in a.positions.iter().enumerate() {
        if keep.contains(&(i as u32)) {
            pos.push(*p);
        } else {
            let d = (p[0] - pa[0]) * n[0] + (p[1] - pa[1]) * n[1] + (p[2] - pa[2]) * n[2];
            pos.push([p[0] - 2.0 * d * n[0], p[1] - 2.0 * d * n[1], p[2] - 2.0 * d * n[2]]);
        }
    }
    let nv = a.n_verts() as u32;
    let mut tris = a.triangles.clone();
    tris.extend(a.triangles.iter().map(|f| [f[0] + nv, f[2] + nv, f[1] + nv]));
    TriMesh::new(pos, tris)
}

/// Per-corner UVs: one tiny chart per face (every edge is a UV seam, the densest atlas there is).
pub fn chart_per_face(m: &TriMesh) -> WedgeAttrs {
    let n = m.n_faces();
    let g = (n as f64).sqrt().ceil() as usize;
    let cell = 1.0 / g as f32;
    let mut uv0 = Vec::with_capacity(3 * n);
    for f in 0..n {
        let (x, y) = ((f % g) as f32 * cell, (f / g) as f32 * cell);
        uv0.extend([[x, y], [x + 0.8 * cell, y], [x, y + 0.8 * cell]]);
    }
    WedgeAttrs { uv0, ..Default::default() }
}

/// The documented keep-UV recipe's clean step (weld only), plus `extra`.
fn recipe_params(extra: serde_json::Value) -> CleanParams {
    let mut v = json!({"weld": 1e-7, "min_escapes": 0, "strip": false, "strip_after_seal": false, "repair_k3": false,
        "repair_partner": false, "repair_patches": false, "fix_nonmanifold": false, "fix_orientation": false,
        "seal": false, "passes": 1});
    for (k, x) in extra.as_object().unwrap() {
        v[k] = x.clone();
    }
    fymesher_core::attrs::clean::clean_params_from_json(&v).expect("clean.t210 params")
}

#[test]
fn a11_glued_inputs_are_closed_but_non_manifold() {
    for face in [true, false] {
        let s = topo_summary(&glued_spheres(face));
        assert_eq!(s.boundary_edges, 0, "face={face}");
        assert_eq!(s.nonmanifold_edges, if face { 3 } else { 1 }, "face={face}");
    }
}

#[test]
fn a11_default_clean_opens_a_glued_input_the_mechanism() {
    // the documented recipe as it was: the welded input is closed, the output is open (this is the bug A11 fixes
    // under --attributes; the plain default stays byte-identical, so it is pinned here, not changed)
    for face in [true, false] {
        let m = glued_spheres(face);
        let (out, _) = clean(&m, &recipe_params(json!({})), &|_| {});
        assert!(topo_summary(&out).boundary_edges > 0, "face={face}");
    }
}

#[test]
fn a11_cut_nonmanifold_keeps_a_glued_input_closed_and_every_face() {
    for face in [true, false] {
        let m = glued_spheres(face);
        let p = recipe_params(json!({"cut_nonmanifold": true}));
        let (out, rep) = clean(&m, &p, &|_| {});
        let s = topo_summary(&out);
        assert_eq!(s.boundary_edges, 0, "face={face}: {s:?}");
        assert_eq!(out.n_faces(), m.n_faces(), "face={face}: no face dropped");
        let cut = rep.nonmanifold_cut.as_ref().expect("cut stats in the report");
        assert_eq!(cut.nonmanifold_edges_in, if face { 3 } else { 1 }, "{cut:?}");
        assert_eq!(cut.nonmanifold_edges_after, 0, "{cut:?}");
        assert_eq!(cut.opposite_duplicate_pairs, usize::from(face), "{cut:?}");
        assert!(cut.vertices_split >= 2, "{cut:?}");
        // the vertex-indexed output is two closed manifold spheres: 0 open, 0 non-manifold edges by index
        let r = fymesher_core::topology_report(&out);
        assert_eq!((r.boundary_edges, r.nonmanifold_edges, r.inconsistent_edges), (0, 0, 0), "face={face}: {r:?}");
        // the cut keeps the two solids apart: two sheets of one sphere each (not one merged solid plus a 2-face pillow)
        let et = fymesher_core::edges::EdgeTable::build(&out.triangles);
        let (_, mut sizes) = fymesher_core::edges::face_components(&out.triangles, &et, |_| true);
        sizes.sort_unstable();
        assert_eq!(sizes, vec![m.n_faces() / 2, m.n_faces() / 2], "face={face}");
    }
}

#[test]
fn a11_cut_with_tables_keeps_every_wedge() {
    for face in [true, false] {
        let m = glued_spheres(face);
        let w = chart_per_face(&m);
        let p = recipe_params(json!({"cut_nonmanifold": true}));
        let (out, _, w2) = fymesher_core::attrs::clean::clean_attrs(&m, &w, &p, &|_| {}).unwrap();
        assert_eq!(out.n_faces(), m.n_faces());
        // faces keep their order and their corners: the tables pass through bit for bit
        assert_eq!(w2.uv0, w.uv0, "face={face}");
        assert_eq!(topo_summary(&out).boundary_edges, 0, "face={face}");
    }
}

#[test]
fn a11_same_winding_duplicates_are_still_dropped_once() {
    // a doubled face (same winding) on a closed sphere: the cut drops the copy (it is not a second sheet), the
    // sphere stays closed and manifold
    let mut s = icosphere(1.0, 2);
    let t0 = s.triangles[5];
    s.triangles.push(t0);
    let p = recipe_params(json!({"cut_nonmanifold": true}));
    let (out, rep) = clean(&s, &p, &|_| {});
    assert_eq!(out.n_faces(), s.n_faces() - 1);
    let r = fymesher_core::topology_report(&out);
    assert_eq!((r.boundary_edges, r.nonmanifold_edges), (0, 0), "{r:?}");
    assert_eq!(rep.nonmanifold_cut.as_ref().unwrap().same_winding_duplicates_dropped, 1);
}

#[test]
fn a11_cut_is_a_no_op_on_a_manifold_input() {
    let s = icosphere(1.0, 3);
    let (a, ra) = clean(&s, &recipe_params(json!({})), &|_| {});
    let (b, rb) = clean(&s, &recipe_params(json!({"cut_nonmanifold": true})), &|_| {});
    assert_eq!(a.triangles, b.triangles);
    assert_eq!(a.positions, b.positions);
    let c = rb.nonmanifold_cut.as_ref().unwrap();
    assert_eq!((c.nonmanifold_edges_in, c.vertices_split, c.same_winding_duplicates_dropped), (0, 0, 0));
    assert!(ra.nonmanifold_cut.is_none(), "off = absent from the report (default bytes)");
}

#[test]
fn a11_fin_edge_is_left_unpaired_with_its_reason() {
    // a closed sphere plus a fin (an extra triangle on one edge: 3 faces, windings 2:1): not cut, reason `odd`
    let mut s = icosphere(1.0, 2);
    let t = s.triangles[0];
    let (pa, pb) = (s.positions[t[0] as usize], s.positions[t[1] as usize]);
    s.positions.push([(pa[0] + pb[0]) * 0.6, (pa[1] + pb[1]) * 0.6, (pa[2] + pb[2]) * 0.6]);
    let apex = (s.positions.len() - 1) as u32;
    s.triangles.push([t[1], t[0], apex]);
    let (_, rep) = clean(&s, &recipe_params(json!({"cut_nonmanifold": true})), &|_| {});
    let c = rep.nonmanifold_cut.unwrap();
    assert_eq!((c.nonmanifold_edges_in, c.edges_paired, c.edges_unpaired, c.reasons.odd), (1, 0, 1, 1), "{c:?}");
}

#[test]
fn a11_nested_solids_on_one_edge_are_paired() {
    // two spheres glued at an edge + a third glued to the second at the same edge is not constructible by mirrors;
    // instead: the edge-glued pair, whose ring alternates (b a b a): no nesting, every face paired
    let m = glued_spheres(false);
    let (_, rep) = clean(&m, &recipe_params(json!({"cut_nonmanifold": true})), &|_| {});
    let c = rep.nonmanifold_cut.unwrap();
    assert_eq!((c.edges_paired, c.edges_unpaired, c.reasons.nested), (1, 0, 0), "{c:?}");
}

#[test]
fn a11_cut_never_opens_at_an_edge_it_cannot_resolve() {
    // the fin of the test above (welded: 1 edge with 3 faces, plus the fin's own 2 open edges): with the cut the
    // sanitize keeps the input faces, so no new open edge appears (the default drops a sphere face there)
    let mut s = icosphere(1.0, 2);
    let t = s.triangles[0];
    let (pa, pb) = (s.positions[t[0] as usize], s.positions[t[1] as usize]);
    s.positions.push([(pa[0] + pb[0]) * 0.6, (pa[1] + pb[1]) * 0.6, (pa[2] + pb[2]) * 0.6]);
    let apex = (s.positions.len() - 1) as u32;
    s.triangles.push([t[1], t[0], apex]);
    let bnd_in = topo_summary(&s).boundary_edges;
    assert_eq!(bnd_in, 2);
    let (cut, _) = clean(&s, &recipe_params(json!({"cut_nonmanifold": true})), &|_| {});
    assert_eq!(cut.n_faces(), s.n_faces(), "every input face kept");
    assert_eq!(topo_summary(&cut).boundary_edges, bnd_in);
    let (old, _) = clean(&s, &recipe_params(json!({})), &|_| {});
    assert!(topo_summary(&old).boundary_edges > bnd_in, "the default opens the sphere at the fin edge");
}
