use fymesher_core::bvh::Bvh;
use fymesher_core::features::{detect_features, feature_length};
use fymesher_core::metrics::{distance, quality};
use fymesher_core::primitives::{cube, grid, icosphere};
use fymesher_core::remesh::edge_for_faces;
use fymesher_core::*;

fn params(l: f64) -> IsotropicParams {
    IsotropicParams { target_edge: l, ..Default::default() }
}

#[test]
fn sphere_isotropic_quality() {
    let m = icosphere(1.0, 3);
    let (out, st) = remesh_isotropic(&m, &params(0.05), None).unwrap();
    let q = quality(&out);
    eprintln!("sphere {st:?}\n{q:?}");
    assert!(q.closed_manifold);
    assert_eq!(topology_report(&out).euler, 2);
    let r = q.edge_mean / 0.05;
    assert!((0.85..1.15).contains(&r), "mean edge / target = {r}");
    assert!(q.edge_cv < 0.25, "edge cv {}", q.edge_cv);
    assert!(q.frac_irregular < 0.35, "irregular {}", q.frac_irregular);
    assert!(q.min_angle_deg > 15.0, "min angle {}", q.min_angle_deg);
    // every vertex lies on the input surface
    let bvh = Bvh::from_mesh(&m);
    let worst = out.positions.iter().map(|p| bvh.closest(*p).unwrap().dist2.sqrt()).fold(0.0, f64::max);
    assert!(worst < 1e-9, "off-surface {worst}");
    assert!(distance(&m, &out).hausdorff < 0.01);
}

#[test]
fn cube_keeps_creases_and_corners() {
    let m = cube();
    let (out, st) = remesh_isotropic(&m, &params(0.1), None).unwrap();
    eprintln!("cube {st:?}\n{:?}", quality(&out));
    assert!(topology_report(&out).closed_manifold);
    for c in &m.positions {
        assert!(out.positions.iter().any(|p| fymesher_core::math::dist(*p, *c) < 1e-12), "corner {c:?} lost");
    }
    for p in &out.positions {
        let mx = p.iter().map(|x| x.abs()).fold(0.0, f64::max);
        assert!((mx - 0.5).abs() < 1e-9, "vertex off the cube: {p:?}");
    }
    let fs = detect_features(&out, 30.0);
    assert_eq!(fs.n_corners(), 8);
    assert!((feature_length(&out, &fs) - 12.0).abs() < 1e-9, "crease length {}", feature_length(&out, &fs));
    let r = out.mean_edge_length() / 0.1;
    assert!((0.8..1.2).contains(&r), "mean edge / target = {r}");
}

#[test]
fn open_grid_keeps_boundary_and_area() {
    let m = grid(2);
    let (out, _) = remesh_isotropic(&m, &params(0.08), None).unwrap();
    let rep = topology_report(&out);
    assert_eq!(rep.nonmanifold_edges, 0);
    assert!((out.area() - 1.0).abs() < 1e-9, "area {}", out.area());
    let fs = detect_features(&out, 30.0);
    assert!((feature_length(&out, &fs) - 4.0).abs() < 1e-9);
    assert_eq!(fs.n_corners(), 4);
    assert!(out.positions.iter().all(|p| p[2].abs() < 1e-12));
}

#[test]
fn density_guides_refine_locally() {
    let m = icosphere(1.0, 3);
    let g = Guides::from_json(
        r#"{"version":1,"density":[{"id":"d","shape":"sphere","center":[0,0,1],"radius":0.5,"scale":0.5}]}"#,
    )
    .unwrap();
    let (out, _) = remesh_isotropic(&m, &params(0.08), Some(&g)).unwrap();
    let (mut inside, mut ni, mut outside, mut no) = (0.0, 0, 0.0, 0);
    for (a, b) in out.edges() {
        let (pa, pb) = (out.positions[a as usize], out.positions[b as usize]);
        let l = fymesher_core::math::dist(pa, pb);
        let c = fymesher_core::math::mid(pa, pb);
        if fymesher_core::math::dist(c, [0.0, 0.0, 1.0]) < 0.4 {
            inside += l;
            ni += 1;
        } else if fymesher_core::math::dist(c, [0.0, 0.0, 1.0]) > 0.8 {
            outside += l;
            no += 1;
        }
    }
    let ratio = (inside / ni as f64) / (outside / no as f64);
    eprintln!("density ratio {ratio}");
    assert!(ratio < 0.65, "inside/outside edge ratio {ratio}");
}

/// Review V-FYMESHER-v01 MUST-4: a refine region (0.5) and a coarsen region (2.0) covering the same cube must give the
/// same mesh whatever their order in the guide file (measured before the fix: 84 vs 1,366 faces on swap).
#[test]
fn overlapping_density_is_order_independent() {
    let m = cube();
    let refine = r#"{"id":"r","shape":"sphere","center":[0,0,0],"radius":2,"scale":0.5}"#;
    let coarsen = r#"{"id":"c","shape":"sphere","center":[0,0,0],"radius":2,"scale":2.0}"#;
    let ga = Guides::from_json(&format!(r#"{{"version":1,"density":[{refine},{coarsen}]}}"#)).unwrap();
    let gb = Guides::from_json(&format!(r#"{{"version":1,"density":[{coarsen},{refine}]}}"#)).unwrap();
    let (a, _) = remesh_isotropic(&m, &params(0.2), Some(&ga)).unwrap();
    let (b, _) = remesh_isotropic(&m, &params(0.2), Some(&gb)).unwrap();
    eprintln!("refine-first {} faces, coarsen-first {} faces", a.n_faces(), b.n_faces());
    assert_eq!(a.n_faces(), b.n_faces(), "order changed the face count");
    // the documented rule: refinement wins where regions overlap -> target edge 0.1, about the 0.1 cube's count
    let (r, _) = remesh_isotropic(&m, &params(0.1), None).unwrap();
    let ratio = a.n_faces() as f64 / r.n_faces() as f64;
    assert!((0.9..1.1).contains(&ratio), "faces {} vs plain 0.1 remesh {}", a.n_faces(), r.n_faces());
}

/// Review V-FYMESHER-v01 SHOULD: no HashMap-order jitter (measured before the fix: cube 1,350 vs 1,324 faces run to run).
/// Every `HashMap` gets a fresh random seed, so repeated runs in one process expose any order dependence.
#[test]
fn remesh_is_deterministic() {
    for (m, l) in [(cube(), 0.1), (icosphere(1.0, 3), 0.08)] {
        let (first, _) = remesh_isotropic(&m, &params(l), None).unwrap();
        assert!(topology_report(&first).closed_manifold, "expected closed manifold");
        let r = first.mean_edge_length() / l;
        assert!((0.8..=1.2).contains(&r), "mean edge / target = {r}");
        let first_bits: Vec<[u64; 3]> = first.positions.iter().map(|p| p.map(f64::to_bits)).collect();
        for run in 1..6 {
            let (again, _) = remesh_isotropic(&m, &params(l), None).unwrap();
            assert_eq!(again.n_faces(), first.n_faces(), "run {run}: face count changed");
            assert_eq!(again.triangles, first.triangles, "run {run}: triangles changed");
            let again_bits: Vec<[u64; 3]> = again.positions.iter().map(|p| p.map(f64::to_bits)).collect();
            assert_eq!(again_bits, first_bits, "run {run}: position bits changed");
        }
    }
}

#[test]
fn face_budget_is_met() {
    let m = icosphere(1.0, 3);
    let l = edge_for_faces(m.area(), 2000);
    let (out, _) = remesh_isotropic(&m, &params(l), None).unwrap();
    let r = out.n_faces() as f64 / 2000.0;
    assert!((0.75..1.3).contains(&r), "faces {} for budget 2000", out.n_faces());
}

#[test]
fn coarsening_works() {
    let m = icosphere(1.0, 4); // 5120 faces
    let (out, st) = remesh_isotropic(&m, &params(0.25), None).unwrap();
    eprintln!("coarsen {st:?}");
    assert!(out.n_faces() < 800 && topology_report(&out).closed_manifold);
}

#[test]
fn rejects_nonmanifold_input() {
    let m = TriMesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]],
    );
    assert!(matches!(remesh_isotropic(&m, &params(0.1), None), Err(Error::Topology(_))));
}

#[test]
fn obj_roundtrip() {
    let m = icosphere(1.0, 1);
    let dir = std::env::temp_dir().join(format!("fym_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("s.obj");
    io::save(&p, &m).unwrap();
    let back = io::load(&p).unwrap();
    // tobj renumbers vertices in first-use order: compare counts, topology and geometry, not indices
    assert_eq!((back.n_verts(), back.n_faces()), (m.n_verts(), m.n_faces()));
    assert_eq!(topology_report(&back).euler, 2);
    assert!(distance(&m, &back).hausdorff < 1e-9);
    assert!((back.area() - m.area()).abs() < 1e-9);
}

#[test]
fn glb_roundtrip() {
    let m = icosphere(1.0, 2);
    let dir = std::env::temp_dir().join(format!("fym_test_glb_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("s.glb");
    io::save(&p, &m).unwrap();
    let back = io::load(&p).unwrap();
    // indices are written as stored: same counts and triangles, positions to f32 precision
    assert_eq!((back.n_verts(), back.n_faces()), (m.n_verts(), m.n_faces()));
    assert_eq!(back.triangles, m.triangles);
    for (a, b) in back.positions.iter().zip(&m.positions) {
        assert!(fymesher_core::math::dist(*a, *b) < 1e-6);
    }
    assert!(topology_report(&back).closed_manifold);
}

fn noisy_sphere(subdiv: u32, amp: f64) -> TriMesh {
    let mut m = icosphere(1.0, subdiv);
    for (i, p) in m.positions.iter_mut().enumerate() {
        let mut h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let r = ((h >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
        let s = 1.0 + amp * r;
        *p = [p[0] * s, p[1] * s, p[2] * s];
    }
    m
}

fn f32_welded_topology(m: &TriMesh) -> fymesher_core::halfedge::TopologyReport {
    let mut w = TriMesh::new(
        m.positions.iter().map(|p| [p[0] as f32 as f64, p[1] as f32 as f64, p[2] as f32 as f64]).collect(),
        m.triangles.clone(),
    );
    w.weld(0.0);
    topology_report(&w)
}

#[test]
fn guarded_hits_budget_on_noisy_and_multipart_mesh() {
    // Noisy sphere (5,120 faces) + 20 tiny sub-resolution crumbs (20 faces each, r = 0.005).
    let mut m = noisy_sphere(4, 0.03);
    for k in 0..20 {
        let crumb = icosphere(0.005, 0);
        let off = m.positions.len() as u32;
        let shift = [2.0 + 0.05 * k as f64, 0.0, 0.0];
        m.positions.extend(crumb.positions.iter().map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]]));
        m.triangles.extend(crumb.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    }
    let b = fymesher_core::drivers::remesh::RemeshBudget {
        target_faces: Some(300),
        iterations: 8,
        feature_angle: 40.0,
        features: "dihedral".into(),
        budget_iterations: 5,
        guarded: true,
        smoothing: Some(0.5),
        max_normal_turn_deg: Some(60.0),
        min_angle_deg: 5.0,
        repair_input: true,
        qem_trim: true,
        ..Default::default()
    };
    let r = fymesher_core::drivers::remesh_budgeted(m, &b, || Ok(None), &|_| {}).unwrap();
    let ratio = r.mesh.n_faces() as f64 / 300.0;
    assert!((0.85..=1.10).contains(&ratio), "faces {} vs budget 300 (ratio {ratio:.3})", r.mesh.n_faces());
    assert_eq!(r.components_retired, 20, "all 20 sub-resolution crumbs must retire");
    let rep = f32_welded_topology(&r.mesh);
    assert_eq!(rep.nonmanifold_edges, 0, "NM after f32 exact weld: {rep:?}");
    assert_eq!(rep.inconsistent_edges, 0, "inconsistent after f32 exact weld: {rep:?}");
    assert_eq!(rep.degenerate_faces, 0, "degenerate after f32 exact weld: {rep:?}");
    let q = quality(&r.mesh);
    assert!(q.min_angle_deg > 10.0, "min_angle_deg too low: {:.2}", q.min_angle_deg);
}

#[test]
fn guarded_preserves_thin_wall_without_pinch_or_flip() {
    // Thin slab 2 x 2 x 0.02 (thickness << target_edge 0.25): opposing faces must not cross-project or flip.
    let mut m = cube();
    for p in &mut m.positions {
        p[0] *= 2.0;
        p[1] *= 2.0;
        p[2] *= 0.02;
    }
    let p = IsotropicParams {
        target_edge: 0.25,
        iterations: 8,
        feature_angle_deg: 40.0,
        smoothing: 0.5,
        project: true,
        features: fymesher_core::remesh::isotropic::FeatureMode::Dihedral,
        guarded: true,
        max_normal_turn_deg: 60.0,
        min_angle_deg: 5.0,
        part_sizing: false,
    };
    let (out, _) = remesh_isotropic(&m, &p, None).unwrap();
    let rep = f32_welded_topology(&out);
    assert!(rep.closed_manifold, "thin slab lost closed manifold: {rep:?}");
    assert_eq!(rep.nonmanifold_edges, 0);
    // Top face normals must point +Z, bottom face normals -Z (no inversion across the 0.02 wall).
    let (mut top_ok, mut bot_ok) = (0usize, 0usize);
    for f in 0..out.n_faces() {
        let (a, b, c) = out.tri(f);
        let cz = (a[2] + b[2] + c[2]) / 3.0;
        let nz = out.face_normal(f)[2];
        if cz > 0.008 {
            assert!(nz > 0.5, "top face flipped on thin wall: cz={cz} nz={nz}");
            top_ok += 1;
        } else if cz < -0.008 {
            assert!(nz < -0.5, "bottom face flipped on thin wall: cz={cz} nz={nz}");
            bot_ok += 1;
        }
    }
    assert!(top_ok > 0 && bot_ok > 0);
}

#[test]
fn guarded_preserves_cad_cube_creases_and_corners() {
    let m = cube();
    let p = IsotropicParams {
        target_edge: 0.1,
        iterations: 8,
        feature_angle_deg: 40.0,
        smoothing: 0.5,
        project: true,
        features: fymesher_core::remesh::isotropic::FeatureMode::Dihedral,
        guarded: true,
        max_normal_turn_deg: 60.0,
        min_angle_deg: 5.0,
        part_sizing: false,
    };
    let (out, _) = remesh_isotropic(&m, &p, None).unwrap();
    let rep = f32_welded_topology(&out);
    assert!(rep.closed_manifold, "{rep:?}");
    for c in &m.positions {
        assert!(out.positions.iter().any(|q| fymesher_core::math::dist(*q, *c) < 1e-12), "corner {c:?} lost");
    }
    let fs = detect_features(&out, 30.0);
    assert_eq!(fs.n_corners(), 8);
    assert!((feature_length(&out, &fs) - 12.0).abs() < 1e-9);
}

#[test]
fn guarded_repairs_nonmanifold_input_when_enabled() {
    // Closed sphere + 3rd fin triangle on edge (0, 1) + one flipped triangle.
    let mut m = icosphere(1.0, 2);
    let t0 = m.triangles[0];
    let nv = m.positions.len() as u32;
    m.positions.push([1.5, 0.2, 0.3]);
    m.triangles.push([t0[0], t0[1], nv]);
    m.triangles[5].swap(1, 2);
    assert!(topology_report(&m).nonmanifold_edges > 0);

    let b_refuse = fymesher_core::drivers::remesh::RemeshBudget {
        target_faces: Some(120),
        guarded: true,
        repair_input: false,
        ..Default::default()
    };
    assert!(matches!(
        fymesher_core::drivers::remesh_budgeted(m.clone(), &b_refuse, || Ok(None), &|_| {}),
        Err(Error::Topology(_))
    ));

    let b_repair = fymesher_core::drivers::remesh::RemeshBudget {
        target_faces: Some(120),
        iterations: 6,
        feature_angle: 40.0,
        features: "dihedral".into(),
        budget_iterations: 4,
        guarded: true,
        smoothing: Some(0.5),
        max_normal_turn_deg: Some(60.0),
        min_angle_deg: 5.0,
        repair_input: true,
        qem_trim: true,
        ..Default::default()
    };
    let r = fymesher_core::drivers::remesh_budgeted(m, &b_repair, || Ok(None), &|_| {}).unwrap();
    assert!(r.repair.is_some());
    let rep = f32_welded_topology(&r.mesh);
    assert_eq!(rep.nonmanifold_edges, 0, "{rep:?}");
    assert_eq!(rep.inconsistent_edges, 0, "{rep:?}");
    assert_eq!(rep.degenerate_faces, 0, "{rep:?}");
    let ratio = r.mesh.n_faces() as f64 / 120.0;
    assert!((0.85..=1.10).contains(&ratio), "faces {} vs 120", r.mesh.n_faces());
}

#[test]
fn guarded_bounds_typed_errors() {
    let reg = fymesher_core::registry::Registry::builtin();
    let md = reg.get("remesh.tri").unwrap();
    for bad in [
        serde_json::json!({"smoothing": -0.1}),
        serde_json::json!({"smoothing": 1.1}),
        serde_json::json!({"max_normal_turn_deg": -1.0}),
        serde_json::json!({"max_normal_turn_deg": 181.0}),
        serde_json::json!({"min_angle_deg": -0.5}),
        serde_json::json!({"min_angle_deg": 61.0}),
    ] {
        let e = md.parse_params(&bad).err().unwrap_or_else(|| panic!("accepted {bad}"));
        assert!(matches!(e, Error::Invalid(_)), "expected Error::Invalid for {bad}, got {e:?}");
        assert!(e.to_string().contains("remesh.tri: params"), "{bad}: {e}");
    }
    // Direct bounds helper rejects NaN / Inf too.
    assert!(matches!(
        fymesher_core::bounds::check_remesh_guarded_params("", Some(f64::NAN), None, 0.0),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        fymesher_core::bounds::check_remesh_guarded_params("", None, Some(f64::INFINITY), 0.0),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        fymesher_core::bounds::check_remesh_guarded_params("", None, None, f64::NAN),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn guarded_1_vs_16_threads_byte_identical() {
    let m = noisy_sphere(3, 0.02);
    let b = fymesher_core::drivers::remesh::RemeshBudget {
        target_faces: Some(300),
        iterations: 6,
        feature_angle: 40.0,
        features: "dihedral".into(),
        budget_iterations: 4,
        guarded: true,
        smoothing: Some(0.5),
        max_normal_turn_deg: Some(60.0),
        min_angle_deg: 5.0,
        repair_input: true,
        qem_trim: true,
        ..Default::default()
    };
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| fymesher_core::drivers::remesh_budgeted(m.clone(), &b, || Ok(None), &|_| {}).unwrap().mesh)
    };
    let a = run(1);
    let c = run(16);
    let ratio = a.n_faces() as f64 / 300.0;
    assert!((0.85..=1.10).contains(&ratio), "faces {} outside [0.85, 1.10] of 300", a.n_faces());
    let rep = topology_report(&a);
    assert!(rep.closed_manifold && rep.components == 1, "expected one closed shell: {rep:?}");
    let vol: f64 = a.triangles.iter().map(|t| {
        let [p0, p1, p2] = t.map(|v| a.positions[v as usize]);
        (p0[0] * (p1[1] * p2[2] - p1[2] * p2[1]) + p0[1] * (p1[2] * p2[0] - p1[0] * p2[2]) + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0])) / 6.0
    }).sum();
    assert!(vol.is_finite() && vol > 0.0, "expected positive signed volume, got {vol}");
    assert_eq!(a.triangles, c.triangles, "triangles differ between 1 and 16 threads");
    assert_eq!(
        a.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>(),
        c.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>(),
        "positions differ between 1 and 16 threads"
    );
}

#[test]
fn builtin_remesh_budget_recipe_runs_end_to_end() {
    let reg = fymesher_core::registry::Registry::builtin();
    let mut rec = fymesher_core::router::load_recipe("builtin:remesh-budget").unwrap();
    fymesher_core::router::apply_set(&mut rec, "budget.tris=250").unwrap();
    let plan = fymesher_core::router::plan_recipe(&rec, &reg).unwrap();
    let mut m = noisy_sphere(3, 0.025);
    let t0 = m.triangles[0];
    let nv = m.positions.len() as u32;
    m.positions.push([1.4, 0.1, 0.2]);
    m.triangles.push([t0[0], t0[1], nv]);
    let mut asset = fymesher_core::asset::Asset::from_mesh(m, fymesher_core::asset::Provenance::Unknown);
    let out_dir = std::env::temp_dir().join(format!("fym_remesh_budget_test_{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).unwrap();
    let _sum = fymesher_core::router::execute(
        &plan,
        &mut asset,
        &reg,
        fymesher_core::router::ExecOpts { out_dir: Some(&out_dir), ..Default::default() },
    )
    .unwrap();
    let out = asset.tri().unwrap();
    let ratio = out.n_faces() as f64 / 250.0;
    assert!((0.85..=1.10).contains(&ratio), "faces {} vs 250", out.n_faces());
    let rep = f32_welded_topology(out);
    assert_eq!(rep.nonmanifold_edges, 0, "{rep:?}");
    assert_eq!(rep.inconsistent_edges, 0, "{rep:?}");
    assert_eq!(rep.degenerate_faces, 0, "{rep:?}");
    let _ = std::fs::remove_dir_all(&out_dir);
}

/// FYM-FIX346b: a caller that sets both `target_edge` and `target_faces` has no per-part sizing, so the small ball is
/// retired as without it (the CLI refuses the pair), and the report agrees: the retired ball is not named a second time.
#[test]
fn fix346b_an_explicit_edge_with_a_budget_retires_without_a_plan() {
    let mut m = icosphere(1.0, 4);
    let off = m.positions.len() as u32;
    let small = icosphere(0.02, 2);
    m.positions.extend(small.positions.iter().map(|p| [p[0] + 1.6, p[1], p[2]]));
    m.triangles.extend(small.triangles.iter().map(|t| t.map(|v| v + off)));
    for (target_edge, retired) in [(Some(0.1), 1), (None, 0)] {
        let b = fymesher_core::drivers::remesh::RemeshBudget {
            target_edge,
            target_faces: Some(3200),
            iterations: 5,
            guarded: true,
            qem_trim: true,
            ..Default::default()
        };
        let r = fymesher_core::drivers::remesh_budgeted(m.clone(), &b, || Ok(None), &|_| {}).unwrap();
        assert_eq!(r.components_retired, retired, "{target_edge:?}");
        assert!(r.shrunk.is_empty(), "{target_edge:?}: {:?}", r.shrunk);
    }
}
