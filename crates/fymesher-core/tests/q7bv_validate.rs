//! FYM-Q7bv: second-model validation tests for FYM-Q7 + FYM-Q7b.
//!
//! Covers:
//! 1. Item C (`buddha 10000` renumbering 42 exit 3): `lod::diagonal_collapse` and `lod::reduce` (via `StepTables`)
//!    compared only the TOTAL defect count, trading zero-area faces for a non-manifold + inconsistent edge.
//! 2. GLM-LE2-3 & Attack B(2): near-zero cancelled sheet normal hints (`1e-12` rounding noise from opposing unit
//!    normals) triggered `dot < 0` and normalized noise in `closest_on_sheet` / `sheet_closest` instead of falling
//!    back to the nearest point.
//! 3. GLM-LE2-2 & Attack B(1): inconsistently wound inputs (checkerboard / unoriented triangle soup) caused oriented
//!    flip tests and projections to discard >50% of faces; consistent-winding detection falls back cleanly.
//! 4. Sheet-angle boundary (`OTHER_SHEET_COS = 0`), search radius, `thin_shell` classification, and `compact_map`
//!    hint remapping across multi-step LOD ring collapses (pinning Q7bv mutants M1..M8).

use fymesher_core::bvh::Bvh;
use fymesher_core::diagnose::layers::thin_shell;
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::quad::extract::{closest_on_sheet, sheet_closest};
use fymesher_core::quad::lod::{diagonal_collapse, reduce, reduce_sheet};
use fymesher_core::quad::poly::PolyMesh;
use fymesher_core::quad::{self, QuadParams, RouteA};
use fymesher_core::TriMesh;

fn flat_ref_sphere() -> (TriMesh, Bvh) {
    let mut m = icosphere(1.0, 3);
    for p in &mut m.positions {
        *p = [p[0], p[1], 0.25 * p[2]];
    }
    let bvh = Bvh::from_mesh(&m);
    (m, bvh)
}

/// Closed manifold mesh with one zero-area quad `[0, 1, 6, 5]` (`pos[6] == pos[0]`) whose diagonal `(6, 0)` violates
/// the link condition (common neighbour `3` outside the quad). Collapsing `(6, 0)` trades 3 degeneracy defects
/// (`1 deg_face + 2 deg_tris`) for 3 topological defects (`1 nm + 1 inc + 1 tri_nm`), keeping total defects 3 == 3.
fn diag_zero_area_trade_mesh() -> PolyMesh {
    let mut positions: Vec<[f64; 3]> = (0..6)
        .map(|i| {
            let a = i as f64 * std::f64::consts::TAU / 6.0;
            [a.cos(), a.sin(), if i % 2 == 0 { 0.1 } else { -0.1 }]
        })
        .collect();
    positions.push(positions[0]); // v6 == v0
    let faces = vec![
        vec![0, 1, 6, 5],
        vec![6, 1, 2],
        vec![6, 2, 3],
        vec![6, 3, 4],
        vec![6, 4, 5],
        vec![3, 2, 1, 0],
        vec![0, 5, 4, 3],
    ];
    PolyMesh { positions, faces }
}

/// Closed manifold mesh with an isolated 1-quad ring `[0, 1, 7, 6]` (`pos[6] == pos[0]`, `pos[7] == pos[1]`) whose
/// collapse (`1 -> 7`, `6 -> 0`) drops total defects from 7 (`3 deg_faces + 4 deg_tris`) to 4 (`1 nm + 1 inc + 2 tri_nm`)
/// while creating a non-manifold edge `(0, 3)`.
fn ring_zero_area_trade_mesh() -> PolyMesh {
    let mut positions: Vec<[f64; 3]> = (0..6)
        .map(|i| {
            let a = i as f64 * std::f64::consts::TAU / 6.0;
            [a.cos(), a.sin(), if i % 2 == 0 { 0.1 } else { -0.1 }]
        })
        .collect();
    positions.push(positions[0]); // v6 == v0
    positions.push(positions[1]); // v7 == v1
    let faces = vec![
        vec![0, 1, 7, 6],
        vec![1, 2, 7],
        vec![7, 2, 6],
        vec![6, 2, 3],
        vec![6, 3, 4],
        vec![6, 4, 5],
        vec![6, 5, 0],
        vec![3, 2, 1],
        vec![1, 0, 3],
        vec![0, 5, 4, 3],
    ];
    PolyMesh { positions, faces }
}

#[test]
fn q7bv_diagonal_collapse_never_trades_zero_area_for_nonmanifold_edge() {
    let pm = diag_zero_area_trade_mesh();
    let c0 = pm.check();
    assert_eq!((c0.boundary_edges, c0.nonmanifold_edges, c0.inconsistent_edges), (0, 0, 0), "{c0:?}");
    assert!(c0.degenerate_faces > 0);
    let (rm, bvh) = flat_ref_sphere();
    let (out, _n) = diagonal_collapse(&pm, pm.tri_count() - 2, &bvh, &rm);
    let c1 = out.check();
    assert_eq!(c1.nonmanifold_edges, 0, "{c1:?}");
    assert_eq!(c1.inconsistent_edges, 0, "{c1:?}");
    assert_eq!(c1.tri_nonmanifold_edges, 0, "{c1:?}");
    assert_eq!(c1.boundary_edges, 0, "{c1:?}");
}

#[test]
fn q7bv_ring_collapse_never_trades_zero_area_for_nonmanifold_edge() {
    let pm = ring_zero_area_trade_mesh();
    let c0 = pm.check();
    assert_eq!((c0.boundary_edges, c0.nonmanifold_edges, c0.inconsistent_edges, c0.tri_nonmanifold_edges), (0, 0, 0, 0), "{c0:?}");
    assert!(c0.degenerate_faces > 0);
    let (rm, bvh) = flat_ref_sphere();
    let (out, st) = reduce(&pm, pm.tri_count() - 2, &bvh, &rm);
    let c1 = out.check();
    assert!(st.refused_topology > 0, "link-violating ring collapse must be refused: {st:?}");
    assert_eq!(c1.nonmanifold_edges, 0, "{c1:?}");
    assert_eq!(c1.inconsistent_edges, 0, "{c1:?}");
    assert_eq!(c1.tri_nonmanifold_edges, 0, "{c1:?}");
    assert_eq!(c1.boundary_edges, 0, "{c1:?}");
}

fn thin_slab_mesh(thickness: f64) -> TriMesh {
    let mut m = cube();
    for p in &mut m.positions {
        *p = [3.0 * p[0], 3.0 * p[1], thickness * p[2] - 0.5 * thickness];
    }
    // Top sheet at z = 0 (normal +z), bottom sheet at z = -thickness (normal -z)
    m
}

#[test]
fn q7bv_near_zero_cancelled_sheet_hint_falls_back_to_nearest_point() {
    let slab = thin_slab_mesh(0.02);
    let bvh = Bvh::from_mesh(&slab);
    // Query slightly above z = 0: nearest face is top sheet z = 0 (normal +z).
    // Two unit normals on opposing faces nearly cancel, leaving 1e-12 float noise pointing -z.
    let q = [0.1, 0.2, 0.001];
    let cancelled_hint = [0.0, 0.0, -1e-12];
    let (pt, nrm) = closest_on_sheet(&slab, &bvh, q, cancelled_hint, 0.5).unwrap();
    assert!(pt[2].abs() < 1e-12, "near-zero hint must keep nearest point on z=0, got {pt:?}");
    assert!(nrm[2] > 0.9, "near-zero hint must keep nearest face normal +z, got {nrm:?}");
    let pt2 = sheet_closest(&bvh, q, cancelled_hint, 0.5).unwrap();
    assert!(pt2[2].abs() < 1e-12, "sheet_closest near-zero hint must keep z=0, got {pt2:?}");
}

#[test]
fn q7bv_inconsistent_winding_falls_back_to_unoriented_extraction() {
    let mut m = icosphere(1.0, 3);
    for (i, t) in m.triangles.iter_mut().enumerate() {
        if i % 2 == 1 {
            t.swap(1, 2);
        }
    }
    let mut p_on = QuadParams { work_mode: "as_is".into(), ..Default::default() };
    p_on.close.mode = "off".into();
    p_on.refit.samples = 10_000;
    // FYM-Q7f: the switch is off by default; turn it on so the fallback (not the default) is what this test pins
    p_on.extract.oriented_projection = true;
    let mut p_off = p_on.clone();
    p_off.extract.oriented_projection = false;

    let (lods_on, _, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[200], &p_on, &RouteA).unwrap();
    let (lods_off, _, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[200], &p_off, &RouteA).unwrap();
    assert_eq!(lods_on[0].faces, lods_off[0].faces, "inconsistent winding must fall back to unoriented path");
    assert_eq!(lods_on[0].positions, lods_off[0].positions);
}

#[test]
fn q7bv_sheet_angle_boundary_and_search_radius() {
    // Two triangles: near sheet at z = 0 tilted 120 deg away from +z (normal = [sqrt(3)/2, 0, -0.5], cos with +z = -0.5 < 0),
    // agreeing sheet at z = -0.05 facing +z (normal = [0, 0, 1]).
    let s3_2 = 0.75f64.sqrt();
    // Near triangle in plane s3_2 * x - 0.5 * z = 0 passing through origin, normal [s3_2, 0, -0.5]:
    let positions = vec![
        [-0.5, -1.0, -s3_2],
        [0.5, -1.0, s3_2],
        [0.0, 1.0, 0.0],
        // Agreeing triangle at z = -0.05, normal [0, 0, +1]:
        [-1.0, -1.0, -0.05],
        [1.0, -1.0, -0.05],
        [0.0, 1.0, -0.05],
    ];
    let triangles = vec![[0, 2, 1], [3, 4, 5]];
    let m = TriMesh::new(positions, triangles);
    assert!(m.face_normal(0)[2] < -0.49 && m.face_normal(0)[2] > -0.51, "face 0 normal: {:?}", m.face_normal(0));
    assert!(m.face_normal(1)[2] > 0.99, "face 1 normal: {:?}", m.face_normal(1));
    let bvh = Bvh::from_mesh(&m);

    // With radius 0.2 (> 0.05): cos = -0.5 < OTHER_SHEET_COS (0.0), so closest_on_sheet picks agreeing face 1 at z = -0.05.
    let (pt_hit, n_hit) = closest_on_sheet(&m, &bvh, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.2).unwrap();
    assert!((pt_hit[2] + 0.05).abs() < 1e-9, "within radius must jump to agreeing sheet z=-0.05, got {pt_hit:?}");
    assert!(n_hit[2] > 0.99);

    // With radius 0.02 (< 0.05): no agreeing face within radius -> falls back to plain nearest point [0, 0, 0].
    let (pt_fb, _) = closest_on_sheet(&m, &bvh, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.02).unwrap();
    assert!(pt_fb[2].abs() < 1e-9, "outside radius must fall back to nearest point z=0, got {pt_fb:?}");
}

#[test]
fn q7bv_thin_shell_detects_double_shell_and_ignores_single_wall_or_inner_part() {
    // 1. Single-walled closed sphere -> None
    let outer = icosphere(1.0, 4);
    assert!(thin_shell(&outer).is_none(), "single-walled sphere must not be flagged as thin_shell");

    // 2. Solid sphere with a small positive-volume inner part (radius 0.25) -> inner_part, NOT offset_shell -> None
    let inner_part = icosphere(0.25, 3);
    let off = outer.positions.len() as u32;
    let mut pos_ip = outer.positions.clone();
    pos_ip.extend(inner_part.positions);
    let mut tris_ip = outer.triangles.clone();
    tris_ip.extend(inner_part.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    let with_inner = TriMesh::new(pos_ip, tris_ip);
    assert!(thin_shell(&with_inner).is_none(), "solid with small inner_part must not fire thin_shell");

    // 3. Thin hollow double shell (outer r=1.0 outward, inner r=0.985 inward) -> Some((share >= 0.9, gap ~ 0.015))
    let mut inner_shell = icosphere(0.985, 4);
    for t in &mut inner_shell.triangles {
        t.swap(1, 2);
    }
    let mut pos_ds = outer.positions.clone();
    pos_ds.extend(inner_shell.positions);
    let mut tris_ds = outer.triangles.clone();
    tris_ds.extend(inner_shell.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    let double_shell = TriMesh::new(pos_ds, tris_ds);
    let (share, gap) = thin_shell(&double_shell).expect("hollow double shell must be detected by thin_shell");
    assert!(share > 0.85, "expected high double-shell share, got {share}");
    assert!(gap > 0.01 && gap < 0.025, "expected median gap ~0.015, got {gap}");
}

#[test]
fn q7bv_lod_reduce_sheet_remaps_hints_across_compaction() {
    // Two-sheet mesh: outer quad sphere at r=1.0 (outward) + inner quad sphere at r=0.988 (inward), where the first
    // ring collapses compact away outer vertices so inner vertex indices shift downward into former outer slots.
    // If hints were indexed without compact_map remapping, inner vertices would inherit outer (+outward) hints and
    // either allow opposite-wall merges or misclassify unfolded inner faces as folded.
    let build_quad_ball = |n: usize, r: f64, inward: bool| -> PolyMesh {
        let mut positions: Vec<[f64; 3]> = Vec::new();
        let mut faces: Vec<Vec<u32>> = Vec::new();
        let mut at: std::collections::HashMap<[i64; 3], u32> = std::collections::HashMap::new();
        for axis in 0..3 {
            for sign in [-1i64, 1] {
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut id = |i: usize, j: usize| -> u32 {
                    let mut k = [0i64; 3];
                    k[axis] = sign * n as i64;
                    k[u] = 2 * i as i64 - n as i64;
                    k[v] = 2 * j as i64 - n as i64;
                    *at.entry(k).or_insert_with(|| {
                        let p = [k[0] as f64, k[1] as f64, k[2] as f64];
                        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                        positions.push([r * p[0] / l, r * p[1] / l, r * p[2] / l]);
                        (positions.len() - 1) as u32
                    })
                };
                for i in 0..n {
                    for j in 0..n {
                        let q = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
                        let outward = sign > 0;
                        faces.push(if outward ^ inward { q.to_vec() } else { vec![q[0], q[3], q[2], q[1]] });
                    }
                }
            }
        }
        PolyMesh { positions, faces }
    };

    let mut pm = build_quad_ball(8, 1.0, false);
    let inner = build_quad_ball(8, 0.988, true);
    let off = pm.positions.len() as u32;
    pm.positions.extend(inner.positions);
    pm.faces.extend(inner.faces.into_iter().map(|f| f.into_iter().map(|v| v + off).collect()));

    let mut ref_tri = icosphere(1.0, 4);
    let mut ref_in = icosphere(0.988, 4);
    for t in &mut ref_in.triangles {
        t.swap(1, 2);
    }
    let roff = ref_tri.positions.len() as u32;
    ref_tri.positions.extend(ref_in.positions);
    ref_tri.triangles.extend(ref_in.triangles.into_iter().map(|t| t.map(|v| v + roff)));
    let bvh = Bvh::from_mesh(&ref_tri);

    let budget = pm.tri_count() / 3;
    let (out, st) = reduce_sheet(&pm, budget, &bvh, &ref_tri, None, 0.0, true);
    assert!(!st.tri_fallback && out.tri_count() <= budget, "both shells must reduce cleanly by rings: {st:?}");
    let chk = out.check();
    assert_eq!((chk.nonmanifold_edges, chk.inconsistent_edges, chk.boundary_edges), (0, 0, 0), "{chk:?}");
}

#[test]
fn q7bv_extract_cluster_projection_alone_stays_on_own_sheet() {
    // Pins extract.rs:396 (`dt.pos[r] = project(p0, cn[r])`) in isolation: untangle, flip-fix, relax, LOD reduction
    // (`overshoot = -0.5` keeps extracted tri_count <= budget), and refit are all off so `extract.rs:396` is the sole
    // step that depends on `extract.oriented_projection`.
    // Outer sphere r=1.0 (outward), inner sphere r=0.99 (inward): tangent-plane lattice points `pf.o` on the inner
    // sphere have norm `sqrt(0.99^2 + d^2) > 1.0`, closer to the outer sphere than to `r=0.99`, so unoriented
    // projection snaps almost the entire inner shell onto `r=1.0` (> 0.995), whereas oriented projection keeps ~half
    // the vertices on the inner shell (`r <= 0.99 < 0.995`).
    let outer = icosphere(1.0, 4);
    let mut inner = icosphere(0.99, 4);
    for t in &mut inner.triangles {
        t.swap(1, 2);
    }
    let off = outer.positions.len() as u32;
    let mut pos = outer.positions.clone();
    pos.extend(inner.positions);
    let mut tris = outer.triangles.clone();
    tris.extend(inner.triangles.iter().map(|t| t.map(|v| v + off)));
    let m = TriMesh::new(pos, tris);

    let make_params = |oriented: bool| {
        let mut p = QuadParams {
            work_mode: "as_is".into(),
            scale_ladder: vec![1.0],
            overshoot: -0.5,
            relax_iters: 0,
            untangle_high_iters: 0,
            refit_enabled: false,
            ..Default::default()
        };
        p.close.mode = "off".into();
        p.extract.oriented_projection = oriented;
        p.extract.untangle_iters = 0;
        p.extract.flip_fix_rounds = 0;
        p
    };
    let (lods_on, _, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &make_params(true), &RouteA).unwrap();
    let (lods_off, _, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &make_params(false), &RouteA).unwrap();
    assert_ne!(lods_on[0].positions, lods_off[0].positions, "cluster projection must differ on nested shells without relax/untangle");

    let count_inner = |pm: &PolyMesh| -> usize {
        pm.positions
            .iter()
            .filter(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() <= 0.995)
            .count()
    };
    let inner_on = count_inner(&lods_on[0]);
    let inner_off = count_inner(&lods_off[0]);
    assert!(
        inner_on > 100 && inner_on > inner_off * 3,
        "oriented cluster projection must keep inner-shell vertices on r~0.99 instead of snapping to outer shell ({inner_on} vs {inner_off})"
    );
}
