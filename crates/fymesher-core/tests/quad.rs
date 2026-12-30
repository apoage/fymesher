//! M3 quad stage tests: position field + offsets + extraction on simple shapes, the full chain on a cube and a
//! sphere, ring-collapse LODs, refit, triangulation hygiene.

use fymesher_core::math::*;
use fymesher_core::primitives::{cube, grid, icosphere};
use fymesher_core::quad::{self, poly::PolyMesh, posfield::Snap, QuadBackend, QuadMode, QuadParams};
use fymesher_core::{bvh::Bvh, remesh_isotropic, IsotropicParams, TriMesh};

fn fine_cube(edge: f64) -> TriMesh {
    let (m, _) = remesh_isotropic(&cube(), &IsotropicParams { target_edge: edge, iterations: 8, ..Default::default() }, None).unwrap();
    m
}

fn params() -> QuadParams {
    QuadParams { refit: quad::refit::RefitParams { samples: 40_000, ..Default::default() }, ..Default::default() }
}

#[test]
fn flat_grid_extracts_all_quads() {
    let m = grid(60); // 7,200 triangles on the unit square
    let bvh = Bvh::from_mesh(&m);
    let dirs = vec![[1.0, 0.0, 0.0]; m.n_faces()];
    let snap = vec![Snap::None; m.n_verts()];
    let (pm, _, rep) = quad::RouteA.extract(&m, &bvh, &dirs, &snap, 0.1, &QuadParams::default());
    let c = pm.check();
    assert_eq!(rep.offsets.charge_after, 0);
    assert_eq!(c.nonmanifold_edges + c.inconsistent_edges + c.degenerate_faces + c.pinch_vertices, 0, "{c:?}");
    assert!(c.quad_share >= 0.9, "quad share {}", c.quad_share);
    assert!((80..=130).contains(&c.quads), "about 10 x 10 quads, got {}", c.quads);
}

#[test]
fn offsets_repair_leaves_no_charge_on_a_sphere() {
    let m = icosphere(1.0, 4);
    let n = quad::posfield::vertex_normals(&m);
    let snap = vec![Snap::None; m.n_verts()];
    let fs = fymesher_core::FeatureSet::default();
    let (cf, _) = fymesher_core::field::cross_field(&m, &fs, None, &Default::default()).unwrap();
    let q = quad::posfield::vertex_orientation(&m, &n, &cf.directions(), &snap);
    let pf = quad::posfield::position_field(&m, &n, &q, &snap, 0.25, &Default::default());
    let mut off = quad::offsets::build(&m, &pf, true);
    let st = quad::offsets::repair(&mut off, 20_000, 4);
    assert_eq!(st.charge_after, 0, "{st:?}");
    for f in 0..m.n_faces() {
        if !off.singular[f] {
            assert_eq!(off.residual(f), [0, 0]);
        }
    }
}

#[test]
fn cube_chain_is_valid_quads_within_budget() {
    // the fine cube is its own working copy: the S1b copy (M2's barrel-tuned crevice fairing, crease weight 0.5)
    // chamfers the cube's edges (field singularities 8 -> 10), measured in docs/STATUS.md §M3
    let m = fine_cube(0.02);
    let budgets = [192, 96];
    let (lods, rep, _) = quad::quad_remesh_work(&m, Some(m.clone()), &budgets, &params(), &quad::RouteA).unwrap();
    for (l, r) in lods.iter().zip(&rep.lods) {
        let c = l.check();
        assert_eq!(quad::poly::defects(l), 0, "{c:?}");
        assert_eq!(c.boundary_edges, 0);
        assert_eq!(c.euler, 2);
        assert!(r.tris as f64 <= 1.02 * r.budget as f64, "budget {} got {}", r.budget, r.tris);
        assert!(c.quad_share >= 0.9, "quad share {}", c.quad_share);
        assert_eq!(r.flipped_vs_high, 0);
    }
    // the 8 corners survive (refit pulls the corner vertices onto them)
    let l0 = &lods[0];
    for s in [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, -0.5]] {
        let d = l0.positions.iter().map(|p| dist(*p, s)).fold(f64::INFINITY, f64::min);
        assert!(d < 0.03, "corner {s:?} missing ({d})");
    }
    let dd = fymesher_core::metrics::dense_distance(&m, &l0.triangulate(), 20_000);
    assert!(dd.hausdorff < 0.05, "{dd:?}");
}

#[test]
fn sphere_chain_quad_mode() {
    let m = icosphere(1.0, 5);
    let mut p = params();
    p.mode = QuadMode::Quad;
    let (lods, rep) = quad::quad_remesh(&m, &[600], &p, &quad::RouteA).unwrap();
    let c = lods[0].check();
    assert_eq!(quad::poly::defects(&lods[0]), 0, "{c:?}");
    assert_eq!(c.euler, 2);
    // quad mode: all quads or the LOD is flagged
    assert!(c.tris == 0 || rep.lods[0].tri_fallback);
    assert!(rep.lods[0].tris <= 612);
    let rf = rep.lods[0].refit.as_ref().unwrap();
    assert!(rf.rms_after <= rf.rms_before + 1e-9, "{rf:?}");
}

#[test]
fn ring_collapse_keeps_quads_and_reaches_the_budget() {
    // a closed quad cylinder (16 around, 10 high) with fan-free caps made of quads only is awkward to build; use an
    // open quad grid instead: rings end at the boundary
    let n = 12u32;
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            pos.push([i as f64, j as f64, 0.0]);
        }
    }
    let id = |i: u32, j: u32| j * (n + 1) + i;
    let mut faces = Vec::new();
    for j in 0..n {
        for i in 0..n {
            faces.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let pm = PolyMesh { positions: pos, faces };
    let tm = pm.triangulate();
    let bvh = Bvh::from_mesh(&tm);
    let (out, st) = quad::lod::reduce(&pm, 120, &bvh, &tm);
    assert!(!st.tri_fallback, "{st:?}");
    assert!(out.tri_count() <= 120 && out.tri_count() >= 96, "{}", out.tri_count());
    assert_eq!(out.n_tris(), 0);
    assert_eq!(quad::poly::defects(&out), 0);
}

#[test]
fn refit_pulls_a_scaled_sphere_back() {
    let target = icosphere(1.0, 4);
    let coarse = icosphere(1.0, 2);
    let mut pm = PolyMesh::from_tri(&TriMesh::new(coarse.positions.iter().map(|p| scale(*p, 1.08)).collect(), coarse.triangles.clone()));
    let samples = quad::refit::sample_surface(&target, 50_000, 3);
    let st = quad::refit::refit(&mut pm, &samples, &Default::default());
    assert!(st.rms_after < 0.5 * st.rms_before, "{st:?}");
}

#[test]
fn triangulation_never_duplicates_an_edge() {
    // two quads sharing the diagonal pair (0, 2) as an edge elsewhere: quad (0,1,2,3) and a triangle fan using (0,2)
    let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 1.0]];
    let pm = PolyMesh { positions: pos, faces: vec![vec![0, 1, 2, 3], vec![0, 2, 4]] };
    let c = pm.check();
    assert_eq!(c.tri_nonmanifold_edges, 0, "{c:?}");
}

fn poly_euler(pm: &PolyMesh) -> isize {
    let mut used = std::collections::HashSet::new();
    let mut edges = std::collections::HashSet::new();
    for f in &pm.faces {
        for i in 0..f.len() {
            let (a, b) = (f[i], f[(i + 1) % f.len()]);
            used.insert(a);
            edges.insert((a.min(b), a.max(b)));
        }
    }
    used.len() as isize - edges.len() as isize + pm.faces.len() as isize
}

fn poly_signed_volume(pm: &PolyMesh) -> f64 {
    let tm = pm.triangulate();
    tm.triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| tm.positions[v as usize]);
            (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        })
        .sum()
}

#[test]
fn quad_chain_is_deterministic() {
    let m = icosphere(1.0, 4);
    let p = params();
    let budgets = [300usize, 150];
    let (a, _) = quad::quad_remesh(&m, &budgets, &p, &quad::RouteA).unwrap();
    let (b, _) = quad::quad_remesh(&m, &budgets, &p, &quad::RouteA).unwrap();
    assert_eq!(a.len(), 2, "expected 2 LODs");
    for (k, (&budget, l)) in budgets.iter().zip(&a).enumerate() {
        let c = l.check();
        assert!(!l.faces.is_empty(), "lod{k}: empty");
        assert!(l.positions.iter().all(|q| q.iter().all(|x| x.is_finite())), "lod{k}: non-finite position");
        assert_eq!((c.boundary_edges, c.nonmanifold_edges), (0, 0), "lod{k}: {c:?}");
        assert_eq!(poly_euler(l), 2, "lod{k}: expected Euler 2");
        assert!(c.tri_count <= budget, "lod{k}: tri_count {} > budget {budget}", c.tri_count);
    }
    assert_eq!(a, b, "two runs differ");
}

fn quad_grid(n: u32) -> PolyMesh {
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            pos.push([i as f64, j as f64, 0.0]);
        }
    }
    let id = |i: u32, j: u32| j * (n + 1) + i;
    let mut faces = Vec::new();
    for j in 0..n {
        for i in 0..n {
            faces.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    PolyMesh { positions: pos, faces }
}

/// V-FYMESHER-M3 M5: when no ring fits, diagonal collapses reach the budget with quads only (M3 wiped the LOD to QEM
/// triangles). Rings are made impossible here by asking for the diagonal stage directly.
#[test]
fn diagonal_collapse_keeps_quads() {
    let pm = quad_grid(10);
    let tm = pm.triangulate();
    let bvh = Bvh::from_mesh(&tm);
    let (out, n) = quad::lod::diagonal_collapse(&pm, 150, &bvh, &tm);
    assert!(n > 0);
    assert!(out.tri_count() <= 150, "{}", out.tri_count());
    assert_eq!(out.n_tris(), 0, "quads only");
    assert_eq!(quad::poly::defects(&out), 0, "{:?}", out.check());
}

/// V-FYMESHER-M3 M5 (cooler LOD1 c0): a quad whose two diagonals are both edges is split around a centre vertex, so
/// the triangulation has no edge with more than two triangles.
#[test]
fn double_diagonal_quad_is_split() {
    // a square pyramid-like configuration: quad (0,1,2,3) plus triangles that use both diagonals 0-2 and 1-3
    let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 1.0], [0.5, 0.5, -1.0]];
    let mut pm = PolyMesh { positions: pos, faces: vec![vec![0, 1, 2, 3], vec![0, 2, 4], vec![1, 3, 5]] };
    assert!(pm.check().tri_nonmanifold_edges > 0 || pm.triangulate().triangles.len() == 4);
    let n = quad::cleanup::split_double_diagonal_quads(&mut pm);
    assert_eq!(n, 1);
    assert_eq!(pm.check().tri_nonmanifold_edges, 0);
    assert_eq!(pm.n_quads(), 0);
}

/// V-FYMESHER-M3 M3: the guarded strip walk refuses a path whose quads would fold; the unguarded one (M3) takes it.
#[test]
fn guarded_walk_refuses_folded_quads() {
    // two triangles sharing an edge, folded by 90 degrees: merging them makes a folded quad
    let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let base = PolyMesh { positions: pos, faces: vec![vec![0, 1, 2], vec![1, 0, 3]] };
    let mut a = base.clone();
    let (pa, _) = quad::cleanup::pair_by_walk_guarded(&mut a, 8, Some(Default::default()));
    assert_eq!(pa, 0, "guarded walk must refuse the folded pair");
    let mut b = base.clone();
    let (pb, _) = quad::cleanup::pair_by_walk(&mut b, 8);
    assert_eq!(pb, 1, "the unguarded walk pairs it");
}

/// V-FYMESHER-M3 M5: a QEM fallback on part of the mesh keeps the untouched quads as quads.
#[test]
fn fallback_restores_untouched_quads() {
    let pm = quad_grid(12);
    let tm = pm.triangulate();
    let (d, _) = fymesher_core::decimate::decimate(&tm, &fymesher_core::decimate::DecimateParams { target_faces: tm.n_faces() - 20, ..Default::default() });
    let (out, n) = quad::lod::restore_untouched_quads(&pm, &d);
    assert!(n > 100, "restored {n}");
    assert_eq!(out.tri_count(), d.n_faces());
    assert_eq!(quad::poly::defects(&out), 0, "{:?}", out.check());
}

/// V-FYMESHER-M4 MUST-1: a symmetric guided run whose plane leaves more than half of the shape on the positive side.
/// The mirrored LOD doubled the positive half (over budget: barrel 526 / 508); the half is now reduced to budget / 2.
/// The plane clip leaves no hole and no non-manifold edge at the plane.
fn sym_cube_run(mirror_budget: bool) -> (Vec<PolyMesh>, quad::QuadReport) {
    let m = fine_cube(0.03);
    let g = fymesher_core::Guides::from_json(r#"{"version":1,"symmetry":{"axis":"x","offset":-0.2,"tolerance":0.001}}"#).unwrap();
    let mut p = params();
    p.guides = Some(g);
    p.guide.mirror_budget = mirror_budget;
    // the cube is not mirror-symmetric at x = -0.2: the symmetry gate (rework-2) would skip it; forced here
    p.guide.symmetry_max_asym_rel = 1.0;
    let (lods, rep, _) = quad::guided::quad_remesh_guided(&m, Some(m.clone()), &[192, 96], &p, &quad::RouteA).unwrap();
    (lods, rep)
}

fn x_extent(pm: &PolyMesh) -> (f64, f64) {
    let used: std::collections::HashSet<u32> = pm.faces.iter().flatten().copied().collect();
    used.iter().map(|&v| pm.positions[v as usize][0]).fold((f64::MAX, f64::MIN), |(a, b), x| (a.min(x), b.max(x)))
}

/// FYMESHER-M4 rework-2 (lead decision 3): a symmetry guide on a prop that is not mirror-symmetric at the plane is
/// skipped (warned + reported), so the prop's own other half is kept. Red on the old code: the mirror replaced the
/// cube's x < -0.2 part with the image of the x > -0.2 part (x extent -0.9 .. 0.5 instead of -0.5 .. 0.5).
#[test]
fn symmetry_gate_skips_an_asymmetric_prop_and_keeps_a_symmetric_one() {
    let m = fine_cube(0.03);
    let run = |off: f64| {
        let g = fymesher_core::Guides::from_json(&format!(r#"{{"version":1,"symmetry":{{"axis":"x","offset":{off},"tolerance":0.001}}}}"#)).unwrap();
        let mut p = params();
        p.guides = Some(g);
        quad::guided::quad_remesh_guided(&m, Some(m.clone()), &[192, 96], &p, &quad::RouteA).unwrap()
    };
    let (lods, rep, _) = run(-0.2);
    for l in &lods {
        let (lo, hi) = x_extent(l);
        assert!((lo + 0.5).abs() < 0.05 && (hi - 0.5).abs() < 0.05, "asymmetric plane: the prop's own extent kept, got {lo:.3} .. {hi:.3}");
    }
    let sg = rep.guides.as_ref().and_then(|g| g.symmetry_gate.clone()).expect("symmetry gate reported");
    assert!(!sg.applied && sg.hausdorff_rel > 0.1, "{sg:?}");
    let (lods, rep, _) = run(0.0);
    let sg = rep.guides.as_ref().and_then(|g| g.symmetry_gate.clone()).expect("symmetry gate reported");
    assert!(sg.applied && sg.hausdorff_rel < 1e-3, "{sg:?}");
    for l in &lods {
        let mc = quad::guided::mirror_check(l, &quad::guided::Plane { axis: 0, offset: 0.0 }, 1e-6);
        assert!(mc.identical, "{mc:?}");
    }
}

#[test]
fn symmetric_seam_run_stays_within_budget_and_closed() {
    let (lods, rep) = sym_cube_run(false);
    assert!(lods.iter().zip(&rep.lods).any(|(l, r)| l.tri_count() > r.budget), "red: the doubled half is over budget without the reduction");
    let (lods, rep) = sym_cube_run(true);
    for (l, r) in lods.iter().zip(&rep.lods) {
        let c = l.check();
        assert!(l.tri_count() <= r.budget, "budget {} got {}", r.budget, l.tri_count());
        assert_eq!(c.boundary_edges, 0, "{c:?}");
        assert_eq!(c.nonmanifold_edges, 0, "{c:?}");
    }
}

/// V-FYMESHER-M4 MUST-2: the doublet pass inside `diagonal_collapse_locked` ignored the locks and dissolved locked
/// vertices of a guide line. A quad diagonal never joins two vertices of one grid row, so every vertex of the locked row
/// must survive.
#[test]
fn diagonal_collapse_keeps_locked_vertices_through_doublets() {
    let pm = quad_grid(10);
    let tm = pm.triangulate();
    let bvh = Bvh::from_mesh(&tm);
    let lock = |p: V3| if p[1] == 5.0 { Some(0u32) } else { None };
    let (out, n) = quad::lod::diagonal_collapse_locked(&pm, 80, &bvh, &tm, Some(&lock));
    assert!(n > 0);
    let row = out.positions.iter().filter(|p| p[1] == 5.0).count();
    let used: std::collections::HashSet<u32> = out.faces.iter().flatten().copied().collect();
    let row_used = (0..out.positions.len()).filter(|&v| out.positions[v][1] == 5.0 && used.contains(&(v as u32))).count();
    assert_eq!((row, row_used), (11, 11), "locked row vertices left");
}

/// FYMESHER-M4 rework-2 item 1 (red first: the old guide schema rejected `keep_at_lod`): an exact loop declared
/// `keep_at_lod: 0` is locked and imprinted on LOD0 and released on LOD1 (not locked there, not required by its check).
#[test]
fn keep_at_lod_releases_a_loop_on_coarser_lods() {
    let m = fine_cube(0.03);
    let hoop = "[[0.5,0.01,0.5],[0.5,0.01,-0.5],[-0.5,0.01,-0.5],[-0.5,0.01,0.5]]";
    let g = fymesher_core::Guides::from_json(&format!(r#"{{"version":1,"loops":[{{"id":"hoop","points":{hoop},"keep":"exact","keep_at_lod":0}}]}}"#)).unwrap();
    let mut p = params();
    p.guides = Some(g.clone());
    let (lods, rep, w) = quad::guided::quad_remesh_guided(&m, Some(m.clone()), &[192, 96], &p, &quad::RouteA).unwrap();
    let lg: Vec<_> = rep.lods.iter().map(|l| l.guides.clone().unwrap()).collect();
    assert!(lg[0].released.is_empty() && lg[0].locked_vertices > 0, "{:?}", lg[0]);
    assert_eq!(lg[1].released, vec!["hoop".to_string()]);
    assert_eq!(lg[1].locked_vertices, 0);
    let s0 = rep.guides.as_ref().unwrap().s0;
    let c0 = quad::guided::check_lod(&lods[0], &g, &w, w.bbox_diag(), s0, &p.guide, &lg[0].released);
    assert!(c0.exact_loops_all_exist, "{:?}", c0.exact_loops);
    let c1 = quad::guided::check_lod(&lods[1], &g, &w, w.bbox_diag(), s0, &p.guide, &lg[1].released);
    assert!(c1.exact_loops[0].released && c1.exact_loops_all_exist, "{:?}", c1.exact_loops);
}

#[test]
fn qf3_stage_a_to_d_sphere_and_cube_pure_quads_and_low_poles() {
    let m = icosphere(1.0, 4);
    let mut p = params();
    p.integer_solver = quad::IntegerSolver::Flow;
    p.scale_ladder = vec![1.0];
    p.mode = QuadMode::Quad;
    let (lods, rep, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &p, &quad::RouteA).unwrap();
    let l0 = &lods[0];
    let c = l0.check();
    assert_eq!(quad::poly::defects(l0), 0, "{c:?}");
    assert_eq!(c.tris, 0, "expected 100% pure quads, got {c:?}");
    assert_eq!(c.boundary_edges, 0);
    assert_eq!(c.euler, 2);
    assert!(rep.extraction.flow.is_some(), "flow stats must be reported in flow mode");
    let fst = rep.extraction.flow.as_ref().unwrap();
    assert_eq!(fst.charged_faces_after, 0, "{fst:?}");
    assert_eq!(fst.long_edges_after_subdiv, 0, "{fst:?}");
    let (val, irr) = quad::valence_stats(l0);
    assert!(val.keys().copied().max().unwrap_or(0) <= 5, "valence histogram {val:?}");
    assert!(irr < 0.15, "irregular share too high: {irr} ({val:?})");
    let rf = rep.lods[0].refit.as_ref().unwrap();
    assert!(rf.rms_after <= rf.rms_before + 1e-9, "{rf:?}");
}

#[test]
fn qf3_default_greedy_path_unchanged_and_omits_flow_stats() {
    let m = icosphere(1.0, 3);
    let p_def = params();
    assert_eq!(p_def.integer_solver, quad::IntegerSolver::Greedy);
    let mut p_exp = params();
    p_exp.integer_solver = quad::IntegerSolver::Greedy;
    let (a, ra, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[300], &p_def, &quad::RouteA).unwrap();
    let (b, rb, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[300], &p_exp, &quad::RouteA).unwrap();
    assert_eq!(a, b);
    assert!(ra.extraction.flow.is_none());
    assert!(rb.extraction.flow.is_none());
    let js = serde_json::to_string(&ra.extraction).unwrap();
    assert!(!js.contains("\"flow\""), "greedy BackendReport must omit 'flow' key: {js}");
}

#[test]
fn qf3_flow_parameter_bounds_reject_invalid_values() {
    let reg = fymesher_core::registry::Registry::builtin();
    let m = reg.get("quad.route_a").unwrap();
    // Valid boundary values accepted.
    for ok in [
        serde_json::json!({"integer_solver": "greedy"}),
        serde_json::json!({"integer_solver": "flow"}),
        serde_json::json!({
            "integer_solver": "flow",
            "flow": {
                "seed": 42,
                "max_cap_steps": 1,
                "max_subdiv_steps": 0,
                "flip_fix_iters": 0,
                "pos_anchor_weight": 1e-6,
                "max_hole_edges": 0,
                "valence_iters": 0,
                "target_subdiv_rel": 0.0
            }
        }),
        serde_json::json!({
            "integer_solver": "flow",
            "flow": {
                "max_cap_steps": 64,
                "max_subdiv_steps": 64,
                "flip_fix_iters": 1000,
                "pos_anchor_weight": 1e6,
                "max_hole_edges": 64,
                "valence_iters": 1000,
                "target_subdiv_rel": 10.0
            }
        }),
    ] {
        m.parse_params(&ok).unwrap_or_else(|e| panic!("expected valid {ok}, got {e}"));
    }

    // Out-of-range / invalid values rejected (never clamped silently).
    for bad in [
        serde_json::json!({"integer_solver": "bogus"}),
        serde_json::json!({"flow": {"max_cap_steps": 0}}),
        serde_json::json!({"flow": {"max_cap_steps": 65}}),
        serde_json::json!({"flow": {"max_subdiv_steps": 65}}),
        serde_json::json!({"flow": {"flip_fix_iters": 1001}}),
        serde_json::json!({"flow": {"pos_anchor_weight": 0.0}}),
        serde_json::json!({"flow": {"pos_anchor_weight": -0.1}}),
        serde_json::json!({"flow": {"pos_anchor_weight": 1e7}}),
        serde_json::json!({"flow": {"max_hole_edges": 65}}),
        serde_json::json!({"flow": {"valence_iters": 1001}}),
        serde_json::json!({"flow": {"target_subdiv_rel": -0.01}}),
        serde_json::json!({"flow": {"target_subdiv_rel": 10.1}}),
        serde_json::json!({"flow": {"unknown_knob": 1}}),
    ] {
        assert!(m.parse_params(&bad).is_err(), "quad.route_a must reject {bad}");
    }
}

#[test]
fn qf3_flow_deterministic_1_vs_16_threads() {
    let m = icosphere(1.0, 3);
    let mut p = params();
    p.integer_solver = quad::IntegerSolver::Flow;
    p.scale_ladder = vec![1.0];

    let run_in = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| quad::quad_remesh_work(&m, Some(m.clone()), &[320], &p, &quad::RouteA).unwrap().0)
    };
    let a = run_in(1);
    let b = run_in(16);
    assert_eq!(a.len(), 1, "expected 1 LOD");
    assert_eq!(b.len(), a.len(), "LOD count differs at 1 vs 16 threads");
    let c = a[0].check();
    assert!(!a[0].faces.is_empty(), "empty flow LOD");
    assert_eq!((c.boundary_edges, c.nonmanifold_edges), (0, 0), "{c:?}");
    assert_eq!(poly_euler(&a[0]), 2, "expected Euler 2");
    assert_eq!(a[0].faces, b[0].faces, "flow faces differ at 1 vs 16 threads");
    let bits_a: Vec<[u64; 3]> = a[0].positions.iter().map(|q| q.map(f64::to_bits)).collect();
    let bits_b: Vec<[u64; 3]> = b[0].positions.iter().map(|q| q.map(f64::to_bits)).collect();
    assert_eq!(bits_a, bits_b, "flow output position bits differ at 1 and 16 threads");
}

#[test]
fn qf3_flow_adversarial_inputs_never_panic_or_hang() {
    let mut p = params();
    p.integer_solver = quad::IntegerSolver::Flow;
    p.scale_ladder = vec![1.0];

    // 1. Open boundary grid: succeeds, keeps open boundary, pure quads, 0 defects.
    let g = grid(20);
    let (lods_g, _, _) = quad::quad_remesh_work(&g, Some(g.clone()), &[200], &p, &quad::RouteA).unwrap();
    let cg = lods_g[0].check();
    assert_eq!(quad::poly::defects(&lods_g[0]), 0, "open grid: {cg:?}");
    assert!(cg.boundary_edges > 0, "open grid boundary must stay open");
    assert_eq!(cg.tris, 0, "open grid must extract pure quads: {cg:?}");

    // 2. Two disconnected sphere components: succeeds cleanly with two closed outward components.
    let s1 = icosphere(1.0, 3);
    let s2 = icosphere(0.6, 3);
    let off = s1.n_verts() as u32;
    let mut pos = s1.positions.clone();
    pos.extend(s2.positions.iter().map(|q| [q[0] + 3.5, q[1], q[2]]));
    let mut tris = s1.triangles.clone();
    tris.extend(s2.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    let two = TriMesh::new(pos, tris);
    let (lods_2, _, _) = quad::quad_remesh_work(&two, Some(two.clone()), &[400], &p, &quad::RouteA).unwrap();
    let c2 = lods_2[0].check();
    assert_eq!(quad::poly::defects(&lods_2[0]), 0, "two components: {c2:?}");
    assert_eq!(lods_2[0].n_components(), 2, "two components must stay two: {c2:?}");
    assert_eq!((c2.boundary_edges, c2.nonmanifold_edges), (0, 0), "both components must stay closed: {c2:?}");
    assert!(poly_signed_volume(&lods_2[0]) > 0.0, "two components total volume must be positive");

    // 3. Zero-area faces mixed into a mesh: typed error or valid non-empty finite output with no degenerate faces.
    let mut zpos = s1.positions.clone();
    let mut ztris = s1.triangles.clone();
    let zb = zpos.len() as u32;
    zpos.push([5.0, 0.0, 0.0]);
    zpos.push([5.5, 0.0, 0.0]);
    zpos.push([6.0, 0.0, 0.0]);
    ztris.push([zb, zb + 1, zb + 2]);
    let zero_m = TriMesh::new(zpos, ztris);
    match quad::quad_remesh_work(&zero_m, Some(zero_m.clone()), &[200], &p, &quad::RouteA) {
        Ok((lods_z, _, _)) => {
            assert!(!lods_z.is_empty() && !lods_z[0].faces.is_empty(), "zero-area case returned empty LOD");
            assert!(lods_z[0].positions.iter().all(|q| q.iter().all(|x| x.is_finite())), "zero-area case emitted non-finite vertex");
            let cz = lods_z[0].check();
            assert_eq!(cz.degenerate_faces, 0, "zero-area case emitted degenerate face: {cz:?}");
        }
        Err(fymesher_core::Error::Invalid(_)) | Err(fymesher_core::Error::Topology(_)) => {}
        Err(e) => panic!("zero-area case returned unexpected error variant: {e}"),
    }
}

/// FYM-QF4: the flow extraction must never emit more vertex-connected components than the working mesh has.
/// Reproduction on a public model (crane-blub, one component; the manifold repair used to cut it at a pinch vertex):
/// needs `$FYM_BENCH_DIR` (default `~/.cache/fymesher-bench`); ignored in the default suite and panics if missing when
/// invoked with `--ignored` (the generated pinch fixtures below cover the same split without any file).
fn qf4_blub() -> TriMesh {
    let dir = std::env::var("FYM_BENCH_DIR")
        .ok()
        .or_else(|| std::env::var("HOME").ok().map(|h| format!("{h}/.cache/fymesher-bench")))
        .expect("qf4: FYM_BENCH_DIR or HOME must be set");
    let f = std::path::Path::new(&dir).join("raw/crane-blub/blub_triangulated.obj");
    assert!(f.is_file(), "qf4: external bench asset {} is missing", f.display());
    fymesher_core::io::load(&f).unwrap_or_else(|e| panic!("qf4: {} exists but does not load: {e}", f.display()))
}

fn qf4_run(m: &TriMesh, budget: usize, allow: bool) -> (Vec<PolyMesh>, quad::QuadReport) {
    let mut p = params();
    p.integer_solver = quad::IntegerSolver::Flow;
    p.mode = QuadMode::Quad;
    p.flow.allow_component_split = allow;
    let (lods, rep) = quad::quad_remesh(m, &[budget], &p, &quad::RouteA).unwrap();
    (lods, rep)
}

#[test]
#[ignore = "needs external bench cache (crane-blub); generated qf4 fixtures run in the gate"]
fn qf4_flow_never_splits_a_connected_input() {
    let m = qf4_blub();
    for budget in [1000usize, 2000, 4000] {
        let (lods, rep) = qf4_run(&m, budget, false);
        let fs = rep.extraction.flow.as_ref().expect("flow stats");
        assert_eq!(fs.components_in, 1, "budget {budget}: {fs:?}");
        assert!(fs.components_out <= fs.components_in || fs.component_fallback, "budget {budget}: {fs:?}");
        assert!(!fs.component_fallback, "budget {budget}: pinch bridge should avoid greedy fallback: {fs:?}");
        assert_eq!(lods[0].n_components(), 1, "budget {budget}: output must stay one component");
        assert_eq!(quad::poly::defects(&lods[0]), 0, "budget {budget}: {:?}", lods[0].check());
        assert!(lods[0].check().quad_share >= 0.99, "budget {budget}: expected pure-quad flow output, got {:?}", lods[0].check());
    }
}

/// The reproduction itself (red state of the fix): with the guard off the split is still there at budget 2000.
#[test]
#[ignore = "needs external bench cache (crane-blub); generated qf4 fixtures run in the gate"]
fn qf4_unguarded_flow_reproduces_the_split() {
    let m = qf4_blub();
    let (lods, rep) = qf4_run(&m, 2000, true);
    let fs = rep.extraction.flow.as_ref().expect("flow stats");
    assert!(fs.components_out > fs.components_in, "expected the known split, got {fs:?}");
    assert_eq!(lods[0].n_components(), fs.components_out, "actual components must match flow report");
}

/// Small generated closed manifold mesh (644 tris, 1 component, Euler=2): two icospheres joined by a thin
/// 6-triangle neck collar. Reproduces the Stage-D pinch-fan component split without any external benchmark file.
fn qf4_two_lobe_pinch() -> TriMesh {
    let t = (1.0 + 5.0_f64.sqrt()) * 0.5;
    let unit = |p: V3| -> V3 {
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        [p[0] / l, p[1] / l, p[2] / l]
    };
    let mut v0: Vec<V3> = [
        [-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0],
        [0.0, -1.0, t], [0.0, 1.0, t], [0.0, -1.0, -t], [0.0, 1.0, -t],
        [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0],
    ]
    .into_iter()
    .map(unit)
    .collect();
    let mut f0: Vec<[u32; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    for _ in 0..2 {
        let mut mid_map = std::collections::HashMap::<(u32, u32), u32>::new();
        let mut get_mid = |a: u32, b: u32, vs: &mut Vec<V3>| -> u32 {
            let k = (a.min(b), a.max(b));
            if let Some(&id) = mid_map.get(&k) {
                return id;
            }
            let (pa, pb) = (vs[a as usize], vs[b as usize]);
            let id = vs.len() as u32;
            vs.push(unit([(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5, (pa[2] + pb[2]) * 0.5]));
            mid_map.insert(k, id);
            id
        };
        let mut nfs = Vec::with_capacity(f0.len() * 4);
        for [a, b, c] in f0 {
            let ab = get_mid(a, b, &mut v0);
            let bc = get_mid(b, c, &mut v0);
            let ca = get_mid(c, a, &mut v0);
            nfs.extend_from_slice(&[[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        f0 = nfs;
    }
    let sep = 2.05;
    let shrink = 0.15;
    let mut va: Vec<V3> = v0.iter().map(|&[x, y, z]| [x, y, z - sep * 0.5]).collect();
    let mut vb: Vec<V3> = v0.iter().map(|&[x, y, z]| [x, y, z + sep * 0.5]).collect();
    let fcz = |vs: &[V3], f: [u32; 3]| (vs[f[0] as usize][2] + vs[f[1] as usize][2] + vs[f[2] as usize][2]) / 3.0;
    let fa_idx = (0..f0.len())
        .max_by(|&i, &j| fcz(&va, f0[i]).total_cmp(&fcz(&va, f0[j])).then_with(|| j.cmp(&i)))
        .unwrap();
    let fb_idx = (0..f0.len())
        .min_by(|&i, &j| fcz(&vb, f0[i]).total_cmp(&fcz(&vb, f0[j])).then_with(|| i.cmp(&j)))
        .unwrap();
    let a_tri = f0[fa_idx];
    let b_tri = f0[fb_idx];
    for &vi in &a_tri {
        va[vi as usize][0] *= shrink;
        va[vi as usize][1] *= shrink;
    }
    for &vi in &b_tri {
        vb[vi as usize][0] *= shrink;
        vb[vi as usize][1] *= shrink;
    }
    let n = va.len() as u32;
    let mut vs = va;
    vs.extend(vb);
    let mut fs: Vec<[u32; 3]> = f0.iter().enumerate().filter(|&(i, _)| i != fa_idx).map(|(_, &f)| f).collect();
    fs.extend(f0.iter().enumerate().filter(|&(i, _)| i != fb_idx).map(|(_, &[a, b, c])| [a + n, b + n, c + n]));
    let b_off = [b_tri[0] + n, b_tri[1] + n, b_tri[2] + n];
    let s = (0..3usize)
        .min_by(|&s1, &s2| {
            let cost = |s: usize| (0..3).map(|i| dist(vs[a_tri[i] as usize], vs[b_off[(s + 3 - i) % 3] as usize])).sum::<f64>();
            cost(s1).total_cmp(&cost(s2)).then_with(|| s1.cmp(&s2))
        })
        .unwrap();
    for i in 0..3usize {
        let (a0, a1) = (a_tri[i], a_tri[(i + 1) % 3]);
        let (b1, b0) = (b_off[(s + 2 - i) % 3], b_off[(s + 3 - i) % 3]);
        fs.push([a0, a1, b1]);
        fs.push([a0, b1, b0]);
    }
    TriMesh::new(vs, fs)
}

/// Small generated open planar bowtie (1,920 tris, 1 component): two wide lobes joined by a narrow flat strip.
/// Reproduces a pinch-fan split that a 3D opposite-facing closed-quad collar cannot bridge, exercising the
/// whole-rung greedy fallback safety net in `extract_flow_checked` without any external file.
fn qf4_open_bowtie() -> TriMesh {
    let (nx, ny) = (48usize, 20usize);
    let w_neck = 0.03;
    let mut pos = Vec::with_capacity((nx + 1) * (ny + 1));
    for ix in 0..=nx {
        let x = -2.0 + 4.0 * ix as f64 / nx as f64;
        let dip = (-(x / 0.35).powi(2)).exp();
        let h = 1.0 - (1.0 - w_neck) * dip;
        for iy in 0..=ny {
            let t = -1.0 + 2.0 * iy as f64 / ny as f64;
            pos.push([x, h * t, 0.0]);
        }
    }
    let stride = (ny + 1) as u32;
    let mut tris = Vec::with_capacity(2 * nx * ny);
    for ix in 0..nx as u32 {
        for iy in 0..ny as u32 {
            let a = ix * stride + iy;
            let b = (ix + 1) * stride + iy;
            let c = (ix + 1) * stride + iy + 1;
            let d = ix * stride + iy + 1;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    TriMesh::new(pos, tris)
}

fn qf4_run_as_is(m: &TriMesh, budget: usize, allow: bool) -> (Vec<PolyMesh>, quad::QuadReport) {
    let mut p = params();
    p.integer_solver = quad::IntegerSolver::Flow;
    p.mode = QuadMode::Quad;
    p.work_mode = "as_is".into();
    p.close.mode = "off".into();
    p.scale_ladder = vec![1.0];
    p.flow.allow_component_split = allow;
    let (lods, rep, _) = quad::quad_remesh_work(m, Some(m.clone()), &[budget], &p, &quad::RouteA).unwrap();
    (lods, rep)
}

#[test]
fn qf4_generated_two_lobe_splits_unguarded_and_bridges_cleanly() {
    let m = qf4_two_lobe_pinch();
    assert_eq!(quad::poly::face_components(m.n_verts(), m.triangles.iter().map(|t| t.as_slice())), 1);

    // Unguarded flow reproduces the component split in CI with zero external files.
    let (lods_u, rep_u) = qf4_run_as_is(&m, 300, true);
    let fs_u = rep_u.extraction.flow.as_ref().expect("flow stats (unguarded)");
    assert_eq!(fs_u.components_in, 1, "{fs_u:?}");
    assert!(fs_u.components_out > 1, "expected generated two-lobe mesh to split unguarded, got {fs_u:?}");
    assert!(!fs_u.component_fallback, "{fs_u:?}");
    assert!(lods_u[0].n_components() > 1, "unguarded output should have >1 component");

    // Guarded flow bridges the pinch neck cleanly as a manifold pure-quad collar without greedy fallback.
    let (lods_g, rep_g) = qf4_run_as_is(&m, 300, false);
    let fs_g = rep_g.extraction.flow.as_ref().expect("flow stats (guarded)");
    assert_eq!(fs_g.components_in, 1, "{fs_g:?}");
    assert_eq!(fs_g.components_out, 1, "bridged flow should emit 1 component: {fs_g:?}");
    assert!(!fs_g.component_fallback, "bridged flow should not need greedy fallback: {fs_g:?}");
    assert_eq!(lods_g[0].n_components(), 1, "output must stay 1 component");
    let chk = lods_g[0].check();
    assert_eq!(quad::poly::defects(&lods_g[0]), 0, "{chk:?}");
    assert_eq!(chk.boundary_edges, 0, "closed input must stay closed: {chk:?}");
    assert!(chk.quad_share >= 0.95, "bridged flow should stay high-quad: {chk:?}");
}

#[test]
fn qf4_generated_open_bowtie_triggers_fallback_safety_net() {
    let m = qf4_open_bowtie();
    assert_eq!(quad::poly::face_components(m.n_verts(), m.triangles.iter().map(|t| t.as_slice())), 1);

    // Unguarded flow splits the narrow open strip into 2 components.
    let (lods_u, rep_u) = qf4_run_as_is(&m, 200, true);
    let fs_u = rep_u.extraction.flow.as_ref().expect("flow stats (unguarded)");
    assert_eq!(fs_u.components_in, 1, "{fs_u:?}");
    assert!(fs_u.components_out > 1, "expected open bowtie to split unguarded, got {fs_u:?}");
    assert!(!fs_u.component_fallback, "{fs_u:?}");
    assert!(lods_u[0].n_components() > 1, "unguarded output should have >1 component");

    // Guarded flow cannot bridge a coplanar open sheet with a closed tube, so the whole-rung greedy fallback fires.
    let (lods_g, rep_g) = qf4_run_as_is(&m, 200, false);
    let fs_g = rep_g.extraction.flow.as_ref().expect("flow stats (guarded)");
    assert_eq!(fs_g.components_in, 1, "{fs_g:?}");
    assert!(fs_g.components_out > fs_g.components_in, "fallback must record the flow split count: {fs_g:?}");
    assert!(fs_g.component_fallback, "open bowtie split must trigger greedy fallback safety net: {fs_g:?}");
    assert_eq!(lods_g[0].n_components(), 1, "fallback output must stay 1 component");
    assert_eq!(quad::poly::defects(&lods_g[0]), 0, "{:?}", lods_g[0].check());
}

/// FYM-STR2 (AUD2b survivor Q4, `reduce_guarded` ring loop): the ring loop runs while the LOD is above the budget.
/// 12 x 12 quad grid (288 tris), budget 262: the first ring (12 quads) gives 264 > 262, so a second ring must run
/// (-> 240) and the diagonal stage never starts. A loop that stops 2 above the budget leaves 264 to the diagonal stage.
#[test]
fn str2_ring_loop_stops_at_the_budget_not_two_above_it() {
    let pm = quad_grid(12);
    let tm = pm.triangulate();
    let bvh = Bvh::from_mesh(&tm);
    let (out, st) = quad::lod::reduce(&pm, 262, &bvh, &tm);
    assert_eq!(st.tris_in, 288);
    assert_eq!((st.rings_collapsed, st.diagonal_collapses, st.tri_fallback), (2, 0, false), "{st:?}");
    assert!(out.tri_count() <= 262, "{}", out.tri_count());
    assert_eq!(out.n_tris(), 0, "quads only");
    assert_eq!(quad::poly::defects(&out), 0, "{:?}", out.check());
}

/// FYM-STR2 (AUD2c screen survivor Q5, `diagonal_collapse_guarded` pass loop): the diagonal stage runs while the LOD
/// is above the budget: a 10 x 10 quad grid (200 tris) at budget 198 needs exactly one diagonal collapse.
#[test]
fn str2_diagonal_stage_runs_two_above_the_budget() {
    let pm = quad_grid(10);
    let tm = pm.triangulate();
    let bvh = Bvh::from_mesh(&tm);
    let (out, n) = quad::lod::diagonal_collapse(&pm, 198, &bvh, &tm);
    assert_eq!(n, 1, "one collapse from 200 to 198");
    assert_eq!(out.tri_count(), 198);
    assert_eq!(out.n_tris(), 0, "quads only");
    assert_eq!(quad::poly::defects(&out), 0, "{:?}", out.check());
}

/// FYM-FIX256: the 48 x 24 capped cylinder (r 0.3, z -0.5..0.5) of FYM-CHK260.
fn fix256_cyl() -> TriMesh {
    capped_cyl(48, 24)
}

fn capped_cyl(n: u32, m: u32) -> TriMesh {
    let mut v = Vec::new();
    for j in 0..=m {
        for i in 0..n {
            let a = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
            v.push([0.3 * a.cos(), 0.3 * a.sin(), -0.5 + j as f64 / m as f64]);
        }
    }
    let (bot, top) = (v.len() as u32, v.len() as u32 + 1);
    v.push([0.0, 0.0, -0.5]);
    v.push([0.0, 0.0, 0.5]);
    let mut f = Vec::new();
    for j in 0..m {
        for i in 0..n {
            let (a, b) = (j * n + i, j * n + (i + 1) % n);
            f.extend_from_slice(&[[a, b, b + n], [a, b + n, a + n]]);
        }
    }
    for i in 0..n {
        f.extend_from_slice(&[[bot, (i + 1) % n, i], [top, m * n + i, m * n + (i + 1) % n]]);
    }
    TriMesh::new(v, f)
}

/// Distance of a point from the surface of that cylinder.
fn cyl_off(p: V3) -> f64 {
    let (r, z) = ((p[0] * p[0] + p[1] * p[1]).sqrt(), p[2].abs());
    if r <= 0.3 && z <= 0.5 { (0.3 - r).min(0.5 - z) } else { (r - 0.3).max(0.0).hypot((z - 0.5).max(0.0)) }
}

/// Distances above `tol` (or non-finite) of the used vertices of `l` from the cylinder.
fn cyl_bad(l: &PolyMesh, tol: f64) -> Vec<f64> {
    let used: std::collections::BTreeSet<u32> = l.faces.iter().flatten().copied().collect();
    used.iter().map(|&v| cyl_off(l.positions[v as usize])).filter(|&d| !d.is_finite() || d > tol).collect()
}

/// Returns true if the edges of `l` whose endpoints lie within `tol` of `z = 0, r = 0.3` contain a closed cycle.
fn has_hoop_cycle(l: &PolyMesh, tol: f64) -> bool {
    let on_hoop = |v: u32| {
        let p = l.positions[v as usize];
        let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
        p[2].abs() <= tol && (r - 0.3).abs() <= tol
    };
    let mut adj: std::collections::HashMap<u32, Vec<u32>> = Default::default();
    let mut edges = std::collections::HashSet::new();
    for f in &l.faces {
        for i in 0..f.len() {
            let (a, b) = (f[i], f[(i + 1) % f.len()]);
            if a != b && on_hoop(a) && on_hoop(b) && edges.insert((a.min(b), a.max(b))) {
                adj.entry(a).or_default().push(b);
                adj.entry(b).or_default().push(a);
            }
        }
    }
    let mut state: std::collections::HashMap<u32, u8> = Default::default();
    fn dfs(u: u32, parent: u32, adj: &std::collections::HashMap<u32, Vec<u32>>, state: &mut std::collections::HashMap<u32, u8>) -> bool {
        state.insert(u, 1);
        for &v in adj.get(&u).into_iter().flatten() {
            if v == parent {
                continue;
            }
            match state.get(&v).copied().unwrap_or(0) {
                1 => return true,
                0 if dfs(v, u, adj, state) => return true,
                _ => {}
            }
        }
        state.insert(u, 2);
        false
    }
    let keys: Vec<u32> = adj.keys().copied().collect();
    keys.into_iter().any(|k| state.get(&k).copied().unwrap_or(0) == 0 && dfs(k, u32::MAX, &adj, &mut state))
}

/// Half-mode run on the cylinder with a mirror plane x = 0 plus the guide lines in `lines` (JSON fields).
fn fix256_half(lines: serde_json::Value, budgets: &[usize]) -> Vec<PolyMesh> {
    let mut j = serde_json::json!({"version": 1, "symmetry": {"axis": "x", "offset": 0.0, "tolerance": 0.002}});
    j.as_object_mut().unwrap().extend(lines.as_object().unwrap().clone());
    let mut p = QuadParams { guides: Some(serde_json::from_value(j).unwrap()), ..Default::default() };
    p.guide.symmetry_mode = "half".into();
    quad::guided::quad_remesh_guided(&fix256_cyl(), None, budgets, &p, &quad::RouteA).unwrap().0
}

#[test]
fn fix256_half_mode_stays_on_the_surface() {
    let lods = fix256_half(serde_json::json!({}), &[500]);
    let l = &lods[0];
    let c = l.check();
    assert!(!l.faces.is_empty(), "empty LOD");
    assert_eq!((c.boundary_edges, c.nonmanifold_edges), (0, 0), "{c:?}");
    let used: std::collections::BTreeSet<u32> = l.faces.iter().flatten().copied().collect();
    assert!(!used.is_empty(), "no used vertices");
    for &v in &used {
        let p = l.positions[v as usize];
        assert!(p.iter().all(|x| x.is_finite()), "non-finite position {p:?} at vertex {v}");
    }
    let bad = cyl_bad(l, 0.02);
    assert!(bad.is_empty(), "{} vertices off the surface, max {}", bad.len(), bad.iter().fold(0.0f64, |a, &b| a.max(b)));
}

#[test]
fn fix256_half_mode_arc_stroke_leaves_no_pinch() {
    use std::f64::consts::PI;
    let arc: Vec<V3> = (0..33).map(|i| { let a = -PI / 2.0 + PI * i as f64 / 32.0; [0.3 * a.cos(), 0.3 * a.sin(), 0.0] }).collect();
    let lods = fix256_half(serde_json::json!({"strokes": [{"id": "a", "kind": "feature", "closed": false, "points": arc}]}), &[800, 300]);
    assert_eq!(lods.len(), 2, "expected 2 LODs");
    for (k, l) in lods.iter().enumerate() {
        let c = l.check();
        assert!(!l.faces.is_empty(), "lod{k}: empty");
        assert_eq!((c.boundary_edges, c.nonmanifold_edges, c.pinch_vertices), (0, 0, 0), "lod{k}: {c:?}");
        assert_eq!(l.n_components(), 1, "lod{k}: expected 1 component");
        let bvh = Bvh::from_mesh(&l.triangulate());
        for &pt in &arc {
            let d = bvh.closest(pt).map_or(f64::INFINITY, |h| h.dist2.sqrt());
            assert!(d.is_finite() && d <= 0.03, "lod{k}: arc sample {pt:?} is {d} off output surface");
        }
    }
}

#[test]
fn fix256_half_mode_exact_hoop_leaves_no_pinch() {
    let hoop: Vec<V3> = (0..48).map(|i| { let a = 2.0 * std::f64::consts::PI * i as f64 / 48.0; [0.3 * a.cos(), 0.3 * a.sin(), 0.0] }).collect();
    let lods = fix256_half(serde_json::json!({"loops": [{"id": "h", "points": hoop, "keep": "exact"}]}), &[800, 300]);
    assert_eq!(lods.len(), 2, "expected 2 LODs");
    for (k, l) in lods.iter().enumerate() {
        let c = l.check();
        assert!(!l.faces.is_empty(), "lod{k}: empty");
        assert_eq!((c.boundary_edges, c.nonmanifold_edges, c.pinch_vertices), (0, 0, 0), "lod{k}: {c:?}");
        assert_eq!(l.n_components(), 1, "lod{k}: expected 1 component");
        assert!(has_hoop_cycle(l, 0.02), "lod{k}: missing closed hoop cycle at z≈0, r≈0.3");
    }
}

/// FYM-FIX259: the square-rim guide set on the FIX256 cylinder left a folded quad + triangle doublet on each side of
/// the mirrored LOD1 (the GLB held a triangle turned back on its neighbour).
#[test]
fn fix259_half_mode_leaves_no_folded_doublet() {
    let lines = serde_json::json!({
        "strokes": [
            {"id": "s_stave_seam", "kind": "flow", "points": [[0.3, 0.0, -0.45], [0.3, 0.0, 0.0], [0.3, 0.0, 0.45]], "source": "vlm", "weight": 1.0},
            {"id": "s_rim_top", "kind": "feature", "closed": true, "points": [[0.3, 0.0, 0.5], [0.0, 0.3, 0.5], [-0.3, 0.0, 0.5], [0.0, -0.3, 0.5]]}
        ],
        "loops": [
            {"id": "l_hoop_mid", "keep": "exact", "points": [[0.31, 0.0, 0.0], [0.0, 0.31, 0.0], [-0.31, 0.0, 0.0], [0.0, -0.31, 0.0]]},
            {"id": "l_lid_hinge", "keep": "soft", "extra_loops": 2, "points": [[0.3, 0.0, 0.48], [0.0, 0.3, 0.48], [-0.3, 0.0, 0.48]]}
        ],
        "density": [
            {"id": "d_tap", "shape": "sphere", "center": [0.3, 0.0, -0.2], "radius": 0.08, "scale": 0.5, "falloff": 0.05, "source": "vlm"},
            {"id": "d_bottom", "shape": "box", "min": [-0.4, -0.4, -0.55], "max": [0.4, 0.4, -0.45], "scale": 2.0}
        ],
        "features": {"sharp_angle_deg": 35, "force": ["s_rim_top"]}
    });
    for (k, l) in fix256_half(lines, &[800, 300]).iter().enumerate() {
        let c = l.check();
        assert_eq!([c.boundary_edges, c.nonmanifold_edges, c.pinch_vertices], [0, 0, 0], "lod{k}");
        // the GLB's triangles, per polygon
        let (tm, map) = l.triangulate_with_map();
        let normal = |t: [u32; 3]| {
            let [a, b, d] = t.map(|v| tm.positions[v as usize]);
            let n = cross(sub(b, a), sub(d, a));
            scale(n, 1.0 / dot(n, n).sqrt().max(1e-300))
        };
        for (v, fs) in l.vertex_faces().iter().enumerate().filter(|(_, fs)| fs.len() == 2) {
            let ns: Vec<V3> = tm.triangles.iter().zip(&map).filter(|(_, f)| fs.contains(f)).map(|(&t, _)| normal(t)).collect();
            let folded = ns.iter().enumerate().any(|(i, &a)| ns[i + 1..].iter().any(|&b| dot(a, b) < -0.5));
            assert!(!folded, "lod{k}: folded doublet at vertex {v} {:?}", l.positions[v]);
        }
    }
}

/// FYM-FIX261: a dense input in half mode does not cave (the extraction of the cut half keeps its seam on the plane).
#[test]
fn fix261_half_mode_dense_input_does_not_cave() {
    let j = serde_json::json!({"version": 1, "symmetry": {"axis": "x", "offset": 0.0, "tolerance": 0.002}});
    let mut p = QuadParams { guides: Some(serde_json::from_value(j).unwrap()), ..Default::default() };
    p.guide.symmetry_mode = "half".into();
    for budget in [4000usize, 500] {
        let l = quad::guided::quad_remesh_guided(&capped_cyl(256, 192), None, &[budget], &p, &quad::RouteA).unwrap().0.remove(0);
        let c = l.check();
        assert!(!l.faces.is_empty(), "budget {budget}: empty LOD");
        assert_eq!((c.boundary_edges, c.nonmanifold_edges), (0, 0), "budget {budget}: {c:?}");
        let used: std::collections::BTreeSet<u32> = l.faces.iter().flatten().copied().collect();
        assert!(!used.is_empty(), "budget {budget}: no used vertices");
        let (mut min_x, mut max_x, mut top_cap, mut bot_cap) = (f64::INFINITY, f64::NEG_INFINITY, false, false);
        for &v in &used {
            let pt = l.positions[v as usize];
            assert!(pt.iter().all(|x| x.is_finite()), "budget {budget}: non-finite vertex {pt:?}");
            min_x = min_x.min(pt[0]);
            max_x = max_x.max(pt[0]);
            let r = (pt[0] * pt[0] + pt[1] * pt[1]).sqrt();
            if r < 0.25 && (pt[2] - 0.5).abs() <= 0.02 {
                top_cap = true;
            }
            if r < 0.25 && (pt[2] + 0.5).abs() <= 0.02 {
                bot_cap = true;
            }
        }
        assert!((min_x + 0.3).abs() <= 0.02 && (max_x - 0.3).abs() <= 0.02, "budget {budget}: x extrema [{min_x}, {max_x}] outside ±0.3 ± 0.02");
        assert!(top_cap && bot_cap, "budget {budget}: missing cap (top={top_cap}, bot={bot_cap})");
        let bad = cyl_bad(&l, 0.02);
        assert!(bad.is_empty(), "budget {budget}: {} vertices off the surface, max {}", bad.len(), bad.iter().fold(0.0f64, |a, &b| a.max(b)));
    }
}

// ---- FYM-FIX302: coarse closed inputs (edges much longer than the quad spacing) ----

/// Surface of revolution about z of a closed (r, z) profile that starts and ends on the axis.
fn revolve(profile: &[(f64, f64)], seg: u32) -> TriMesh {
    let inner = profile.len() - 2;
    let mut pos = vec![[0.0, 0.0, profile[0].1]];
    for &(r, z) in &profile[1..=inner] {
        for i in 0..seg {
            let a = std::f64::consts::TAU * i as f64 / seg as f64;
            pos.push([r * a.cos(), r * a.sin(), z]);
        }
    }
    let top = pos.len() as u32;
    pos.push([0.0, 0.0, profile[inner + 1].1]);
    let id = |ring: usize, i: u32| 1 + ring as u32 * seg + i % seg;
    let mut tris = Vec::new();
    for i in 0..seg {
        tris.push([0, id(0, i + 1), id(0, i)]);
        for k in 0..inner - 1 {
            tris.push([id(k, i), id(k, i + 1), id(k + 1, i + 1)]);
            tris.push([id(k, i), id(k + 1, i + 1), id(k + 1, i)]);
        }
        tris.push([top, id(inner - 1, i), id(inner - 1, i + 1)]);
    }
    TriMesh::new(pos, tris)
}

fn volume(m: &TriMesh) -> f64 {
    m.triangles.iter().map(|t| {
        let [a, b, c] = [m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]];
        dot(a, cross(b, c)) / 6.0
    }).sum()
}

#[test]
fn coarse_closed_spool_keeps_its_volume() {
    let m = revolve(&[(0.0, -0.5), (0.4, -0.5), (0.4, -0.3), (0.15, -0.3), (0.15, 0.3), (0.4, 0.3), (0.4, 0.5), (0.0, 0.5)], 96);
    assert_eq!(m.n_faces(), 1152);
    assert!((volume(&m) - 0.2435).abs() < 1e-3, "{}", volume(&m));
    let (lods, _) = quad::quad_remesh(&m, &[576], &QuadParams::default(), &quad::RouteA).unwrap();
    let out = lods[0].triangulate();
    let dev = fymesher_core::metrics::dense_distance(&m, &out, 40_000).hausdorff / m.bbox_diag();
    let v = volume(&out);
    assert!(v >= 0.23 && dev <= 0.03, "volume {v} (input 0.2435), max deviation {dev}");
}

// ------------------------------------------------------------------------------------------------ FYM-STR7
// Each LOD is written and read back; the mesh in the file is what is judged.

fn str7_written(pm: &PolyMesh, name: &str) -> TriMesh {
    let p = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("str7_quad_{name}.obj"));
    fymesher_core::io::save(&p, &pm.triangulate()).unwrap();
    fymesher_core::io::load(&p).unwrap()
}

/// distance from `p` to the triangle (a, b, c) (Ericson, Real-Time Collision Detection 5.1.5)
fn str7_tri_dist(p: V3, a: V3, b: V3, c: V3) -> f64 {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return dist(p, a);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return dist(p, b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return dist(p, add(a, scale(ab, d1 / (d1 - d3))));
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return dist(p, c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return dist(p, add(a, scale(ac, d2 / (d2 - d6))));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return dist(p, add(b, scale(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6)))));
    }
    let den = 1.0 / (va + vb + vc);
    dist(p, add(a, add(scale(ab, vb * den), scale(ac, vc * den))))
}

/// triangles of `pm` whose normal opposes the normal of the nearest face of `high` (brute force over all faces)
fn str7_flipped(tm: &TriMesh, high: &TriMesh) -> usize {
    (0..tm.n_faces())
        .filter(|&f| {
            let (a, b, c) = tm.tri(f);
            let cen = scale(add(add(a, b), c), 1.0 / 3.0);
            let near = (0..high.n_faces())
                .map(|g| {
                    let (x, y, z) = high.tri(g);
                    (str7_tri_dist(cen, x, y, z), g)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap()
                .1;
            dot(tm.face_normal(f), high.face_normal(near)) < 0.0
        })
        .count()
}

#[test]
fn str6_m7_quad_flipped_vs_high_counts_a_known_flipped_face() {
    // one face of a flat 2 x 2 quad sheet wound backwards: its two triangles, and only they, oppose the reference
    let mut pm = PolyMesh::default();
    for j in 0..3 {
        for i in 0..3 {
            pm.positions.push([i as f64 / 2.0, j as f64 / 2.0, 0.0]);
        }
    }
    pm.faces = [0u32, 1, 3, 4].iter().map(|&a| vec![a, a + 1, a + 4, a + 3]).collect();
    pm.faces[2].reverse();
    let high = grid(8);
    let bvh = Bvh::from_mesh(&high);
    assert_eq!(quad::flipped_against(&PolyMesh::from_tri(&str7_written(&pm, "one_flipped")), &bvh, &high), 2);
    // and the report of a whole chain: the working copy is a clean sphere, the reference has a backwards cap
    let work = icosphere(1.0, 4);
    let mut high = work.clone();
    for t in &mut high.triangles {
        if t.iter().map(|&v| work.positions[v as usize][2]).sum::<f64>() / 3.0 > 0.8 {
            t.swap(1, 2);
        }
    }
    let (lods, rep, _) = quad::quad_remesh_work(&high, Some(work), &[600], &params(), &quad::RouteA).unwrap();
    let file = str7_written(&lods[0], "cap_lod");
    let want = str7_flipped(&file, &high);
    assert!(want > 0, "fixture: some LOD faces must lie on the backwards cap");
    assert_eq!(rep.lods[0].flipped_vs_high, want, "report against an independent count on the written file");
}

#[test]
fn str6_m2_quad_inward_input_is_not_reported_inverted() {
    let mut m = icosphere(1.0, 4);
    for t in &mut m.triangles {
        t.swap(1, 2);
    }
    let (lods, rep, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &params(), &quad::RouteA).unwrap();
    assert!(!rep.extract_inverted && !rep.oriented_auto, "an inward input that stays inward is not an inversion");
    // the library keeps the input's orientation, and the surface is the sphere
    let file = str7_written(&lods[0], "inward");
    let v = str7_volume(&file) / str7_volume(&m);
    assert!((0.9..=1.05).contains(&v), "signed volume ratio {v}");
    let mut off = params();
    off.extract.oriented_if_inverted = false;
    let (plain, _, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &off, &quad::RouteA).unwrap();
    assert_eq!(lods[0], plain[0], "no second extraction");
}

#[test]
fn str6_m2_quad_mixed_winding_input_keeps_the_nearest_point_projection() {
    let mut m = icosphere(1.0, 4);
    for t in m.triangles.iter_mut().step_by(3) {
        t.swap(1, 2);
    }
    let mut on = params();
    on.extract.oriented_closed = true;
    let (a, ra, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &on, &quad::RouteA).unwrap();
    let (b, _, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &params(), &quad::RouteA).unwrap();
    assert!(!ra.oriented_auto, "mixed winding: vertex normals cancel, no oriented projection");
    assert_eq!(str7_written(&a[0], "mixed_on"), str7_written(&b[0], "mixed_off"), "the switch changes nothing here");
}

fn str7_volume(m: &TriMesh) -> f64 {
    (0..m.n_faces())
        .map(|f| {
            let (a, b, c) = m.tri(f);
            dot(a, cross(b, c)) / 6.0
        })
        .sum()
}

/// A rhombus whose sharp corners have sin 0.25 (below the default threshold 0.35, above half of it) stays two
/// triangles; at 30 degrees (sin 0.5) the same pair becomes one quad.
#[test]
fn str6_pair_triangles_refuses_a_pair_below_the_quality_threshold() {
    let min_quality = QuadParams::default().extract.pair_min_quality;
    let fold = QuadParams::default().extract.pair_fold_deg;
    for (sin, faces) in [(0.25f64, 2usize), (0.5, 1)] {
        let (c, s) = ((1.0 - sin * sin).sqrt(), sin);
        let pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0 + c, s, 0.0], [c, s, 0.0]];
        let tris = [[0u32, 1, 2], [0, 2, 3]];
        let (out, _, geometric) = quad::extract::pair_triangles(&pos, &tris, &|_, _| false, min_quality, fold);
        assert_eq!(out.len(), faces, "sin {sin}: {out:?}");
        assert_eq!(geometric, 2 - faces);
        let written = str7_written(&PolyMesh { positions: pos.to_vec(), faces: out }, "rhombus");
        assert_eq!(written.n_faces(), 2);
    }
}
