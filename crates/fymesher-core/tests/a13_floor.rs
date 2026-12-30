//! FYM-A13: the floor diagnostics (`attrs::floor`): genus per component, the topological face floor, the welded
//! view of cut sheets, UV charts.
use fymesher_core::attrs::floor::{closed_floor_faces, floor_stats};
use fymesher_core::TriMesh;

/// A closed torus: `n x m` grid of quads wrapped in both directions (genus 1).
fn torus(n: usize, m: usize) -> TriMesh {
    let (r0, r1) = (2.0f64, 0.6f64);
    let mut p = Vec::new();
    for i in 0..n {
        for j in 0..m {
            let (u, v) = (i as f64 / n as f64 * std::f64::consts::TAU, j as f64 / m as f64 * std::f64::consts::TAU);
            p.push([(r0 + r1 * v.cos()) * u.cos(), (r0 + r1 * v.cos()) * u.sin(), r1 * v.sin()]);
        }
    }
    let id = |i: usize, j: usize| ((i % n) * m + (j % m)) as u32;
    let mut t = Vec::new();
    for i in 0..n {
        for j in 0..m {
            t.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            t.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    TriMesh::new(p, t)
}

fn tetra(off: [f64; 3]) -> TriMesh {
    let p = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .map(|q: [f64; 3]| [q[0] + off[0], q[1] + off[1], q[2] + off[2]])
        .collect();
    TriMesh::new(p, vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
}

#[test]
fn a13_floor_bound_matches_minimal_triangulations() {
    assert_eq!(closed_floor_faces(0), 4); // tetrahedron
    assert_eq!(closed_floor_faces(1), 14); // Csaszar torus: 7 vertices, 14 faces
    assert_eq!(closed_floor_faces(2), 2 * 10 - 4 + 8); // V >= 10 for genus 2
}

#[test]
fn a13_torus_has_genus_one_and_floor_fourteen() {
    let s = floor_stats(&torus(12, 8), &[], 1e-5);
    assert_eq!((s.components, s.closed_components, s.euler, s.genus_sum, s.genus_max), (1, 1, 0, 1, 1));
    assert_eq!(s.components_with_handles, 1);
    assert_eq!(s.topo_floor_faces, 14);
    assert_eq!((s.boundary_loops, s.nonmanifold_edges, s.welded_components), (0, 0, 1));
    assert_eq!((s.charts, s.chart_border_edges), (0, 0));
}

#[test]
fn a13_cut_sheets_touching_show_in_the_welded_view() {
    // two tetrahedra with their own vertices that share the positions of one edge (as A11's cut leaves them)
    let a = tetra([0.0; 3]);
    let mut b = tetra([0.0; 3]);
    // mirror b through the plane x + y = 1 keeps vertices 1 and 2 in place
    for q in &mut b.positions {
        let (x, y) = (q[0], q[1]);
        (q[0], q[1]) = (1.0 - y, 1.0 - x);
    }
    for t in &mut b.triangles {
        t.swap(1, 2);
    }
    let mut p = a.positions.clone();
    p.extend(b.positions.iter().copied());
    let mut t = a.triangles.clone();
    t.extend(b.triangles.iter().map(|f| f.map(|v| v + 4)));
    let m = TriMesh::new(p, t);
    let s = floor_stats(&m, &[], 1e-5);
    assert_eq!((s.components, s.closed_components, s.genus_sum, s.topo_floor_faces), (2, 2, 0, 8));
    assert_eq!(s.nonmanifold_edges, 0);
    assert_eq!(s.welded_components, 1);
    assert_eq!(s.welded_nonmanifold_edges, 1);
}

#[test]
fn a13_charts_split_at_uv_seams() {
    let m = torus(4, 4); // 32 faces, 48 edges
    // every face its own UV triangle: faces of a quad share vertex id(i,j) at UV (q,0) but not their second diagonal end
    let mut uv = Vec::new();
    for f in 0..m.n_faces() {
        let q = (f / 2) as f32;
        uv.extend([[q, 0.0], [q, 1.0], [q + 0.5, 0.5]]);
    }
    let s = floor_stats(&m, &uv, 1e-5);
    // the diagonal (corners 0 and 2 of face 2q, corners 0 and 1 of face 2q+1) carries (q,0)/(q+.5,.5) vs (q,0)/(q,1):
    // only vertex id(i,j) agrees, so nothing joins: 32 charts, every edge a border
    assert_eq!(s.charts, 32);
    assert_eq!(s.chart_border_edges, 48);
    // one UV per vertex (a continuous map) = one chart, no border
    let uv1: Vec<[f32; 2]> = m.triangles.iter().flat_map(|t| t.map(|v| [v as f32, 0.0])).collect();
    let s1 = floor_stats(&m, &uv1, 1e-5);
    assert_eq!((s1.charts, s1.chart_border_edges), (1, 0));
}

#[test]
fn a13_sheets_pinch_and_link_condition() {
    // two tetrahedra sharing ONE vertex index (a pinch): two sheets, one pinch vertex
    let a = tetra([0.0; 3]);
    let b = tetra([-1.0, -1.0, -1.0]); // its vertex 3 is replaced by a's vertex 0 below
    let mut p = a.positions.clone();
    p.extend(b.positions[..3].iter().copied());
    let map = |v: u32| if v == 3 { 0 } else { v + 4 };
    let mut t = a.triangles.clone();
    t.extend(b.triangles.iter().map(|f| f.map(map)));
    let m = TriMesh::new(p, t);
    let s = floor_stats(&m, &[], 1e-5);
    // components are edge-connected: a vertex-only touch leaves 2 components but 1 pinch vertex
    assert_eq!((s.components, s.pinch_vertices, s.sheets, s.sheets_closed, s.sheet_floor_faces), (2, 1, 2, 2, 8));
    // a tetrahedron's edges pass the link condition; every edge at the pinch is counted at the pinch
    assert_eq!(s.link_fail_edges, s.link_fail_at_pinch);
    let t1 = floor_stats(&tetra([0.0; 3]), &[], 1e-5);
    assert_eq!((t1.link_fail_edges, t1.pinch_vertices, t1.sheets), (0, 0, 1));
    // triangular bipyramid: the 3 equator edges fail the link condition (their endpoints share the third equator
    // vertex), none at a pinch
    let p = vec![[1.0, 0.0, 0.0], [-0.5, 0.8, 0.0], [-0.5, -0.8, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    let t = vec![[0, 1, 3], [1, 2, 3], [2, 0, 3], [1, 0, 4], [2, 1, 4], [0, 2, 4]];
    let bp = floor_stats(&TriMesh::new(p, t), &[], 1e-5);
    assert_eq!((bp.link_fail_edges, bp.link_fail_at_pinch, bp.genus_sum, bp.closed_components), (3, 0, 0, 1));
}
