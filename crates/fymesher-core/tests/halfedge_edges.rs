//! FYM-T5: half-edge / edge-table invariants on closed manifold meshes (sphere, torus, cube) and on
//! meshes with a boundary; failure modes of `HalfEdgeMesh::from_mesh`.
use fymesher_core::edges::{edge_counts, key, unkey, EdgeTable};
use fymesher_core::halfedge::{HalfEdgeMesh, INVALID};
use fymesher_core::primitives::{cube, grid, icosphere};
use fymesher_core::{topology_report, TriMesh};

/// Closed torus, nu x nv quads split into triangles (genus 1, V-E+F = 0).
fn torus(nu: usize, nv: usize) -> TriMesh {
    let mut pos = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (u, v) = (i as f64 / nu as f64 * std::f64::consts::TAU, j as f64 / nv as f64 * std::f64::consts::TAU);
            pos.push([(2.0 + v.cos()) * u.cos(), (2.0 + v.cos()) * u.sin(), v.sin()]);
        }
    }
    let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
    let mut tri = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
            tri.push([a, b, c]);
            tri.push([a, c, d]);
        }
    }
    TriMesh::new(pos, tri)
}

fn closed_meshes() -> Vec<(&'static str, TriMesh, i64)> {
    vec![
        ("cube", cube(), 2),
        ("icosphere0", icosphere(1.0, 0), 2),
        ("icosphere3", icosphere(1.0, 3), 2),
        ("torus", torus(12, 8), 0),
        ("torus_big", torus(40, 25), 0),
    ]
}

#[test]
fn twin_is_an_involution_and_reverses_the_edge() {
    for (n, m, _) in closed_meshes() {
        let he = HalfEdgeMesh::from_mesh(&m).unwrap();
        assert_eq!(he.he_twin.len(), 3 * m.n_faces());
        for h in 0..he.he_twin.len() as u32 {
            let t = he.he_twin[h as usize];
            assert_ne!(t, INVALID, "{n}: boundary half-edge {h} on a closed mesh");
            assert_ne!(t, h, "{n}: half-edge {h} is its own twin");
            assert_eq!(he.he_twin[t as usize], h, "{n}: twin(twin({h})) != {h}");
            assert_eq!(he.source(h), he.target(t), "{n}: source/target mismatch at {h}");
            assert_eq!(he.target(h), he.source(t), "{n}: target/source mismatch at {h}");
            assert_ne!(he.face(h), he.face(t), "{n}: twins in the same face");
        }
    }
}

#[test]
fn next_prev_cycle_per_face() {
    let m = icosphere(1.0, 2);
    let he = HalfEdgeMesh::from_mesh(&m).unwrap();
    for h in 0..he.he_vert.len() as u32 {
        assert_eq!(he.next(he.next(he.next(h))), h);
        assert_eq!(he.prev(he.next(h)), h);
        assert_eq!(he.face(he.next(h)), he.face(h));
        assert_eq!(he.target(h), m.triangles[he.face(h) as usize][((h % 3) as usize + 1) % 3]);
        assert_eq!(he.source(he.next(h)), he.target(h));
    }
}

#[test]
fn euler_characteristic_sphere_and_torus() {
    for (n, m, chi) in closed_meshes() {
        let he = HalfEdgeMesh::from_mesh(&m).unwrap();
        let (v, f) = (m.n_verts() as i64, m.n_faces() as i64);
        let e = he.he_twin.len() as i64 / 2; // closed: every edge = 2 half-edges
        assert_eq!(2 * e, 3 * f, "{n}: 3F = 2E");
        assert_eq!(v - e + f, chi, "{n}: Euler characteristic");
        let r = topology_report(&m);
        assert!(r.closed_manifold, "{n}: {r:?}");
        assert_eq!((r.euler, r.edges as i64, r.components), (chi, e, 1), "{n}: {r:?}");
        assert_eq!((r.boundary_edges, r.nonmanifold_edges, r.inconsistent_edges), (0, 0, 0));
    }
}

#[test]
fn valence_sums_and_fans_close() {
    for (n, m, _) in closed_meshes() {
        let he = HalfEdgeMesh::from_mesh(&m).unwrap();
        let mut sum = 0usize;
        for v in 0..m.n_verts() as u32 {
            let out = he.outgoing(v);
            assert_eq!(out.len(), he.valence(v), "{n}: closed fan size = valence");
            assert!(out.iter().all(|&h| he.source(h) == v), "{n}: outgoing source");
            assert!(!he.is_boundary_vertex(v));
            sum += out.len();
        }
        assert_eq!(sum, he.he_twin.len(), "{n}: sum of valences = 2E");
    }
}

#[test]
fn edge_table_matches_halfedge_on_closed_meshes() {
    for (n, m, _) in closed_meshes() {
        let et = EdgeTable::build(&m.triangles);
        assert_eq!(et.len(), 3 * m.n_faces() / 2, "{n}");
        assert!((0..et.len()).all(|e| et.degree(e) == 2), "{n}: every edge has two faces");
        let c = edge_counts(&m.triangles, &et);
        assert_eq!((c.boundary, c.nonmanifold, c.inconsistent), (0, 0, 0), "{n}");
        let nb = et.face_neighbours(m.n_faces());
        for (f, ns) in nb.iter().enumerate() {
            for &g in ns {
                assert_ne!(g, u32::MAX, "{n}: face {f} has a missing neighbour");
                assert!(nb[g as usize].contains(&(f as u32)), "{n}: neighbour relation not symmetric");
            }
        }
        for t in &m.triangles {
            for i in 0..3 {
                assert!(et.find(t[i], t[(i + 1) % 3]).is_some());
                assert!(et.find(t[(i + 1) % 3], t[i]).is_some(), "find is orientation-free");
            }
        }
    }
}

#[test]
fn edge_key_roundtrip() {
    for (a, b) in [(0u32, 1u32), (7, 3), (u32::MAX - 1, 5), (123456, 654321)] {
        assert_eq!(key(a, b), key(b, a));
        assert_eq!(unkey(key(a, b)), (a.min(b), a.max(b)));
    }
}

#[test]
fn open_grid_boundary_halfedges() {
    let m = grid(5);
    let he = HalfEdgeMesh::from_mesh(&m).unwrap();
    let nb = he.he_twin.iter().filter(|&&t| t == INVALID).count();
    assert_eq!(nb, 4 * 5);
    assert_eq!(topology_report(&m).boundary_edges, nb);
    let bv = (0..m.n_verts() as u32).filter(|&v| he.is_boundary_vertex(v)).count();
    assert_eq!(bv, 4 * 5); // ring of boundary vertices
    for h in 0..he.he_twin.len() as u32 {
        let t = he.he_twin[h as usize];
        if t != INVALID {
            assert_eq!(he.he_twin[t as usize], h);
        }
    }
}

#[test]
fn from_mesh_rejects_flipped_face_and_nonmanifold_edge() {
    let mut m = cube();
    m.triangles[3].swap(0, 1); // flip one face: its directed edge is now shared with a neighbour's
    assert!(HalfEdgeMesh::from_mesh(&m).is_err());
    let r = topology_report(&m);
    assert!(r.inconsistent_edges > 0 && !r.closed_manifold, "{r:?}");

    // fin glued to a cube edge: 3 faces on edge (0,1)
    let mut m = cube();
    m.positions.push([0.0, -2.0, -2.0]);
    m.triangles.push([1, 0, 8]);
    assert!(HalfEdgeMesh::from_mesh(&m).is_err());
    let r = topology_report(&m);
    assert_eq!(r.nonmanifold_edges, 1, "{r:?}");
}

#[test]
fn degenerate_and_isolated_do_not_break_report() {
    let mut m = cube();
    m.triangles.push([2, 2, 5]);
    m.positions.push([9.0, 9.0, 9.0]); // unreferenced
    let r = topology_report(&m);
    assert_eq!((r.degenerate_faces, r.isolated_vertices), (1, 1), "{r:?}");
    assert!(!r.closed_manifold);
    assert_eq!(r.euler, 2, "degenerate face and isolated vertex are excluded from V-E+F: {r:?}");
}
