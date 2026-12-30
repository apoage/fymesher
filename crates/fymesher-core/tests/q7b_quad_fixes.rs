//! FYM-Q7b: fixes that finish FYM-Q7 (route A quads on thin walls).
//!
//! 1. `quad::cleanup::collapse_short_edges` took a merge whenever the TOTAL defect count did not grow. On the scan
//!    squirrel at 2,500 quads (with FYM-Q7's projection) the LOD's refit stage held a vertex coincident with a neighbour
//!    (two zero-area faces); merging the two traded those degenerate faces for a non-manifold edge and two inconsistent
//!    edges (the pair's common neighbours violate the link condition), and the closed input ended with an output that
//!    breaks the watertight rule (exit 3). Synthetic of the class below.
//! 2. FYM-Q7's cleanup relaxation projects each vertex onto the sheet its vertex normal faces (`cleanup_with(..,
//!    oriented)`); FYM-Q7's tests did not pin it (its mutant 'relax unoriented' survived). On the measured cells it
//!    lowers the self-intersecting share (bust 10,000: 0.055 -> 0.042; sweatshirt 2,500: 0.298 -> 0.271). Pinned here:
//!    a quad vertex that sits on the far sheet of a thin slab while its faces look up goes back to the near sheet.
//! 3. `collapse_short_edges` could leave two vertices closer than its tolerance that share a face (merge refused, nudge
//!    without direction); the f32 weld of the output then makes non-manifold edges (exit 3). Synthetic below.

use fymesher_core::bvh::Bvh;
use fymesher_core::quad::cleanup::{cleanup_with, collapse_short_edges, separate_face_sharing};
use fymesher_core::quad::poly::PolyMesh;

/// A closed mesh: a hub `w` (index 6) with a fan of six triangles over the ring r0..r5, closed below by two quads
/// that share the diagonal r0-r3. With `w` exactly on r0 the fan has two zero-area triangles; merging `w` into r0
/// makes the edge r0-r3 carry four faces (r0 and w have the common neighbour r3 outside a shared face).
fn hub_on_ring() -> PolyMesh {
    let mut positions: Vec<[f64; 3]> = (0..6)
        .map(|i| {
            let a = i as f64 * std::f64::consts::TAU / 6.0;
            [a.cos(), a.sin(), if i % 2 == 0 { 0.1 } else { -0.1 }]
        })
        .collect();
    positions.push(positions[0]);
    let w = 6u32;
    let mut faces: Vec<Vec<u32>> = (0..6u32).map(|i| vec![w, i, (i + 1) % 6]).collect();
    faces.push(vec![3, 2, 1, 0]);
    faces.push(vec![0, 5, 4, 3]);
    PolyMesh { positions, faces }
}

#[test]
fn q7b_short_edge_merge_never_makes_a_nonmanifold_edge() {
    let mut pm = hub_on_ring();
    let c0 = pm.check();
    assert_eq!((c0.boundary_edges, c0.nonmanifold_edges, c0.inconsistent_edges), (0, 0, 0), "closed, manifold input: {c0:?}");
    assert!(c0.degenerate_faces > 0, "the hub on r0 gives zero-area faces: {c0:?}");
    let n = collapse_short_edges(&mut pm, 1e-6);
    let c1 = pm.check();
    eprintln!("q7b short edges: {n} steps, before {c0:?}\n after {c1:?}");
    assert_eq!(c1.nonmanifold_edges, 0, "{c1:?}");
    assert_eq!(c1.inconsistent_edges, 0, "{c1:?}");
    assert_eq!(c1.tri_nonmanifold_edges, 0, "{c1:?}");
    assert_eq!(c1.boundary_edges, 0, "{c1:?}");
}

/// A closed slab 3 x 3 x 0.02: top sheet z = 0 (normal +z), bottom sheet z = -0.02 (normal -z).
fn thin_slab() -> fymesher_core::TriMesh {
    let mut m = fymesher_core::primitives::cube();
    for p in &mut m.positions {
        *p = [3.0 * p[0], 3.0 * p[1], 0.02 * p[2] - 0.01];
    }
    m
}

/// A 4 x 4 quad grid (spacing 0.5) on the top sheet whose centre vertex sits on the bottom sheet (a fold through the
/// wall: its four faces still look up). Returns (mesh, centre vertex).
fn grid_with_sunk_centre() -> (PolyMesh, usize) {
    let mut positions = Vec::new();
    for j in 0..5 {
        for i in 0..5 {
            positions.push([-1.0 + 0.5 * i as f64, -1.0 + 0.5 * j as f64, 0.0]);
        }
    }
    let c = 2 * 5 + 2;
    positions[c][2] = -0.02;
    let id = |i: u32, j: u32| j * 5 + i;
    let faces: Vec<Vec<u32>> = (0..4).flat_map(|j| (0..4).map(move |i| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])).collect();
    (PolyMesh { positions, faces }, c)
}

#[test]
fn q7b_cleanup_relax_puts_a_sunk_vertex_back_on_its_sheet() {
    let slab = thin_slab();
    let bvh = Bvh::from_mesh(&slab);
    for oriented in [true, false] {
        let (mut pm, c) = grid_with_sunk_centre();
        let mut flags = vec![0u8; pm.positions.len()];
        let st = cleanup_with(&mut pm, &mut flags, &bvh, 1, oriented);
        let z = pm.positions[c][2];
        eprintln!("q7b relax oriented={oriented}: centre z {z:.6} ({st:?})");
        if oriented {
            assert!(z.abs() < 1e-9, "the oriented relaxation projects the centre onto the sheet its faces look at: z {z}");
        } else {
            assert!((z + 0.02).abs() < 1e-9, "the nearest-point relaxation leaves it on the far sheet: z {z}");
        }
    }
}

/// 5 x 5 vertex grid of unit quads; the corner (3,3) of the quad right-up of the centre (2,2) is moved onto the
/// centre. The two now coincide and share a face (as a diagonal), their merge is refused (it makes non-manifold edges)
/// and the nudge direction of the centre (larger index) is zero: its edge neighbours average to itself.
fn grid_with_coincident_diagonal() -> (PolyMesh, u32, u32) {
    let id = |i: u32, j: u32| j * 5 + i;
    let mut positions = Vec::new();
    for j in 0..5 {
        for i in 0..5 {
            positions.push([i as f64, j as f64, 0.0]);
        }
    }
    let mut faces = Vec::new();
    for j in 0..4 {
        for i in 0..4 {
            faces.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    // smaller index = the corner, larger = the centre: give the corner index 0 by swapping it with vertex 0
    let (corner, centre) = (id(3, 3), id(2, 2));
    positions.swap(0, corner as usize);
    for f in &mut faces {
        for v in f.iter_mut() {
            if *v == corner {
                *v = 0;
            } else if *v == 0 {
                *v = corner;
            }
        }
    }
    positions[0] = positions[centre as usize];
    (PolyMesh { positions, faces }, 0, centre)
}

/// FYM-Q7b item 2, second exit-3 class (scan squirrel 10,000 quads, cleaned buddha 50,000 triangles; main and FYM-Q7
/// alike): `collapse_short_edges` left two vertices closer than `tol` that share a face when their merge was refused
/// and the nudge had no direction (a pair nudged once is skipped from step 10 on, before the zero-direction fallback);
/// the output's f32 weld turns such a pair into non-manifold edges.
#[test]
fn q7b_short_edge_pass_leaves_no_coincident_pair_in_a_face() {
    let (mut pm, a, b) = grid_with_coincident_diagonal();
    let tol = 1e-6;
    collapse_short_edges(&mut pm, tol);
    let mut close = Vec::new();
    for f in &pm.faces {
        for i in 0..f.len() {
            for j in i + 1..f.len() {
                let (p, q) = (pm.positions[f[i] as usize], pm.positions[f[j] as usize]);
                let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
                if f[i] != f[j] && d < tol {
                    close.push((f[i], f[j]));
                }
            }
        }
    }
    assert!(close.is_empty(), "pairs closer than tol sharing a face: {close:?} (the planted pair was {a},{b})");
    let c = pm.check();
    assert_eq!(c.nonmanifold_edges, 0, "{c:?}");
}

/// The knot of the scan squirrel at 20,000 triangles (stage dump s5): O, A and B share faces; A and B coincide, O is
/// 10 x tol away along the line on which B's ring centroid lies. Moving B 10 x tol toward that centroid lands it on O,
/// the next round moves it back onto A, and so on.
#[test]
fn q7b_face_sharing_separation_does_not_land_on_the_third_vertex_of_a_knot() {
    let tol = 1e-5;
    let positions = vec![
        [0.0, 0.0, 0.0],        // O
        [10.0 * tol, 0.0, 0.0], // A
        [10.0 * tol, 0.0, 0.0], // B (= A)
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let faces = vec![vec![0, 1, 2], vec![3, 4, 2], vec![4, 5, 2], vec![5, 6, 2], vec![6, 3, 2]];
    let mut pm = PolyMesh { positions, faces };
    separate_face_sharing(&mut pm, tol);
    for f in &pm.faces {
        for i in 0..f.len() {
            for j in i + 1..f.len() {
                let (p, q) = (pm.positions[f[i] as usize], pm.positions[f[j] as usize]);
                let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
                assert!(d >= tol, "{} and {} share a face {d:e} apart: {:?}", f[i], f[j], pm.positions);
            }
        }
    }
}
