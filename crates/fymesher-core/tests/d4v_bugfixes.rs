//! FYM-D4v red-first regression tests for defects uncovered while validating FYM-D4:
//! 1. `features::stroke_edges` panicked on `bvh.closest(p).unwrap()` when `p` was non-finite / out-of-range or the mesh
//!    had zero faces.
//! 2. `quad::guided::mirror_check` panicked on `bvh.closest(...).unwrap()` when the symmetry plane offset overflowed
//!    BVH root-box squared distance (`1e200`) or was non-finite (regression from D4's `None` return).
//! 3. `Guides::validate` accepted non-finite / out-of-`f32`-range coordinates and negative weights/radii/tolerances.
//! 4. `remesh::isotropic::remesh_isotropic_with_ref` allowed extreme-aspect-ratio sliver triangles whose tiny 2D area
//!    passed `bounds::check_remesh_size` (`edge_for_faces(5e-16, 8) = 1.2e-8`) to explode 1D edge splits past
//!    `bounds::MAX_FACES` (`> 1e8` faces).
//! 5. `quad::cleanup` (`gso-squirrel` `quad_organic` @5000 rc 3, 8 non-manifold edges): `collapse_short_edges` stopped
//!    after a hardcoded 10 merges/nudges leaving `< 1e-11` edges to weld into non-manifold edges on `f32` export, and
//!    `split_double_diagonal_quads` checked only existing polygon edges (`ef`) rather than diagonals already claimed by
//!    earlier quads during `PolyMesh::triangulate_with_map`.

use fymesher_core::drivers::remesh::{remesh_budgeted, RemeshBudget};
use fymesher_core::features::{detect_features_voting, VotingParams};
use fymesher_core::guides::{Guides, Stroke, StrokeKind};
use fymesher_core::math::dist;
use fymesher_core::primitives::{cube, grid};
use fymesher_core::quad::cleanup::{collapse_short_edges, split_double_diagonal_quads};
use fymesher_core::quad::guided::{mirror_check, Plane};
use fymesher_core::quad::poly::PolyMesh;
use fymesher_core::{Error, TriMesh};

#[test]
fn d4v_features_stroke_edges_handles_nonfinite_huge_and_empty_faces() {
    let g = grid(4);
    let guides = Guides {
        version: 1,
        strokes: vec![Stroke {
            id: "s1".into(),
            kind: StrokeKind::Feature,
            points: vec![[f64::NAN, 0.0, 0.0], [1e200, 0.0, 0.0], [-0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
            closed: false,
            weight: 1.0,
            source: Default::default(),
        }],
        ..Default::default()
    };
    let baseline = detect_features_voting(&g, &VotingParams::default(), None);
    let with_stroke = detect_features_voting(&g, &VotingParams::default(), Some(&guides));
    assert!(
        with_stroke.edges.len() > baseline.edges.len(),
        "valid endpoints after skipping non-finite/huge points must still snap a feature path ({} vs {})",
        with_stroke.edges.len(),
        baseline.edges.len()
    );

    let empty_faces = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], Vec::new());
    let finite_guides = Guides {
        version: 1,
        strokes: vec![Stroke {
            id: "s2".into(),
            kind: StrokeKind::Feature,
            points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            closed: false,
            weight: 1.0,
            source: Default::default(),
        }],
        ..Default::default()
    };
    let fs_empty = detect_features_voting(&empty_faces, &VotingParams::default(), Some(&finite_guides));
    assert!(fs_empty.edges.is_empty());
}

#[test]
fn d4v_guided_mirror_check_handles_nonfinite_and_huge_plane_without_panic() {
    let pm = PolyMesh::from_tri(&cube());
    for pl in [Plane { axis: 0, offset: 1e200 }, Plane { axis: 1, offset: f64::NAN }, Plane { axis: 2, offset: f64::INFINITY }] {
        let mc = mirror_check(&pm, &pl, 1e-3);
        assert!(!mc.identical, "unmatched mirror check must not claim identical: {mc:?}");
        assert_eq!(mc.faces_matched, 0, "unmatched vertices must match 0 faces: {mc:?}");
        assert!(mc.max_vertex_dist.is_infinite(), "unmatched vertices must report infinite distance: {mc:?}");
    }
}

#[test]
fn d4v_guides_validate_rejects_nonfinite_and_out_of_f32_range_coordinates() {
    let bad_cases = [
        r#"{"version":1,"strokes":[{"id":"s","kind":"feature","points":[[1e200,0,0],[1,0,0]]}]}"#,
        r#"{"version":1,"strokes":[{"id":"s","kind":"flow","points":[[0,0,0],[1,0,0]],"weight":-0.5}]}"#,
        r#"{"version":1,"loops":[{"id":"l","points":[[0,0,0],[1,0,0],[0,-1e200,0]]}]}"#,
        r#"{"version":1,"symmetry":{"axis":"x","offset":1e200}}"#,
        r#"{"version":1,"symmetry":{"axis":"x","offset":0.0,"tolerance":-1e-3}}"#,
        r#"{"version":1,"poles":[{"position":[0,0,1e200],"valence":3}]}"#,
        r#"{"version":1,"density":[{"id":"d","shape":"sphere","center":[1e200,0,0],"radius":1.0,"scale":0.5}]}"#,
        r#"{"version":1,"density":[{"id":"d","shape":"sphere","center":[0,0,0],"radius":-1.0,"scale":0.5}]}"#,
        r#"{"version":1,"density":[{"id":"d","shape":"sphere","center":[0,0,0],"radius":1.0,"scale":0.5,"falloff":-0.1}]}"#,
        r#"{"version":1,"density":[{"id":"d","shape":"box","min":[0,0,0],"max":[1,1,1e200],"scale":0.5}]}"#,
        r#"{"version":1,"features":{"sharp_angle_deg":200.0}}"#,
    ];
    for js in bad_cases {
        let res = Guides::from_json(js);
        assert!(matches!(res, Err(Error::Invalid(_))), "expected Err(Invalid) for {js}, got {res:?}");
    }
}

#[test]
fn d4v_remesh_rejects_extreme_sliver_1d_split_explosion() {
    // Area = 5e-16 -> edge_for_faces(5e-16, 8) = 1.201e-8 passes 2D area check, but splitting the two 1.0-length edges
    // at 4/3 * target_edge = 1.601e-8 would create > 1.2e8 faces (> bounds::MAX_FACES = 1e7).
    let sliver = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1e-15, 0.0]], vec![[0, 1, 2]]);
    // First check with iterations = 0 so an unpatched build returns Ok immediately rather than OOMing the test runner.
    let res0 = remesh_budgeted(
        sliver.clone(),
        &RemeshBudget { target_faces: Some(8), iterations: 0, budget_iterations: 0, ..Default::default() },
        || Ok(None),
        &|_| {},
    );
    assert!(
        matches!(res0, Err(Error::Invalid(_))),
        "sliver 1D split explosion must return Err(Invalid) before running iterations, got {:?}",
        res0.map(|o| o.mesh.n_faces())
    );
    // Once guarded, default iterations = 10 also returns Err(Invalid) immediately in O(edges) time.
    let res_default = remesh_budgeted(
        sliver,
        &RemeshBudget { target_faces: Some(8), ..Default::default() },
        || Ok(None),
        &|_| {},
    );
    assert!(matches!(res_default, Err(Error::Invalid(_))));
}

#[test]
fn d4v_squirrel_defect_collapse_short_edges_past_ten_and_colliding_quad_diagonals() {
    // Part A: Quad 0 ([0,1,2,3], coplanar, dist(0,2)=0.6 << dist(1,3)=2.0) claims diagonal (0,2) in
    // `PolyMesh::triangulate_with_map`, while edge (4,5) is already a polygon boundary edge of triangles [4,5,6] and
    // [5,4,7]. Quad 1 ([0,4,2,5]) then has BOTH diagonals (0,2) and (4,5) occupied during triangulation even though
    // (0,2) was not in `pm.edge_faces()`.
    let mut pm_diag = PolyMesh {
        positions: vec![
            [0.2, 0.0, 0.0],  // 0
            [0.5, -1.0, 0.0], // 1
            [0.8, 0.0, 0.0],  // 2
            [0.5, 1.0, 0.0],  // 3
            [0.5, -0.5, 1.0], // 4
            [0.5, 0.5, 1.0],  // 5
            [1.5, 0.0, 1.0],  // 6
            [-0.5, 0.0, 1.0], // 7
        ],
        faces: vec![vec![0, 1, 2, 3], vec![0, 4, 2, 5], vec![4, 5, 6], vec![5, 4, 7]],
    };
    assert_eq!(pm_diag.check().nonmanifold_edges, 0, "polygon edges themselves are manifold");
    let split = split_double_diagonal_quads(&mut pm_diag);
    assert_eq!(split, 1, "colliding-diagonal quad must be split around its centre");
    let tri_topo = fymesher_core::watertight::topo_summary(&pm_diag.triangulate());
    assert_eq!(tri_topo.nonmanifold_edges, 0, "triangulated mesh must have 0 non-manifold edges: {tri_topo:?}");

    // Part B: 30 x 2 quad strip with 13 well-separated < 1e-12 interior vertical edges (tol = 1e-4); the old hardcoded
    // `for _ in 0..10` ceiling stopped at 10 and left 3 coincident-in-f32 edges behind.
    let (nx, ny) = (30usize, 2usize);
    let vid = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut positions = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            positions.push([i as f64, j as f64, 0.0]);
        }
    }
    let mut faces = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            faces.push(vec![vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)]);
        }
    }
    for k in 0..13 {
        let i = 1 + 2 * k;
        let p0 = positions[vid(i, 0) as usize];
        positions[vid(i, 1) as usize] = [p0[0], p0[1] + 1e-12, 0.0];
    }
    let mut pm_short = PolyMesh { positions, faces };
    let merged = collapse_short_edges(&mut pm_short, 1e-4);
    assert_eq!(merged, 13, "all 13 short edges past the old 10-step cap must be processed");
    let mut remaining_short = 0usize;
    for f in &pm_short.faces {
        for i in 0..f.len() {
            for j in (i + 1)..f.len() {
                if dist(pm_short.positions[f[i] as usize], pm_short.positions[f[j] as usize]) < 1e-4 {
                    remaining_short += 1;
                }
            }
        }
    }
    assert_eq!(remaining_short, 0, "no intra-face pair shorter than tol may remain");
}
