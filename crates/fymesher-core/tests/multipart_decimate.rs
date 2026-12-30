//! FYM-D1 tests: hidden-component cull, budget-tied crumb drop, per-component visible-area budget allocation,
//! staged stall recovery with per-reason refusal reporting, bounds validation, determinism (1 vs 16 threads),
//! and single-part do-no-harm byte-identity against `builtin:decimate-vis`.

use std::path::PathBuf;

use fymesher_core::asset::{Asset, Provenance};
use fymesher_core::decimate::{try_decimate_detailed, DecimateParams};
use fymesher_core::multipart::{
    allocate_budgets, analyze_components, cull_hidden_components, drop_crumbs, CullHiddenParams, DropCrumbsParams,
};
use fymesher_core::primitives::{grid, icosphere};
use fymesher_core::router::{apply_set, builtin_recipe, execute, plan_recipe, ExecOpts};
use fymesher_core::visibility::{face_visibility, VisParams};
use fymesher_core::{Error, Registry, TriMesh};
use serde_json::json;

fn test_dir(tag: &str) -> PathBuf {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("fym_d1_test_{tag}_{}_{t}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn translate(m: &TriMesh, dx: f64, dy: f64, dz: f64) -> TriMesh {
    TriMesh::new(m.positions.iter().map(|p| [p[0] + dx, p[1] + dy, p[2] + dz]).collect(), m.triangles.clone())
}

fn concat(parts: &[TriMesh]) -> TriMesh {
    let mut pos = Vec::new();
    let mut tri = Vec::new();
    for m in parts {
        let off = pos.len() as u32;
        pos.extend_from_slice(&m.positions);
        tri.extend(m.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    }
    TriMesh::new(pos, tri)
}

/// Build an open grid with many small punched square holes so strict pass-1 QEM stalls above `target_faces`
/// due to link-condition + boundary-pinch + normal-turn locks.
fn perforated_sheet(n: u32) -> TriMesh {
    let g = grid(n);
    let nu = n as usize;
    let mut keep = Vec::new();
    for j in 0..nu {
        for i in 0..nu {
            // Punch a hole in every 3x3 cell interior (leaves 3..4-edge holes all over the sheet).
            let hole = i % 3 == 1 && j % 3 == 1;
            let idx = 2 * (j * nu + i);
            if !hole {
                keep.push(g.triangles[idx]);
                keep.push(g.triangles[idx + 1]);
            }
        }
    }
    let mut m = TriMesh::new(g.positions, keep);
    m.remove_unreferenced();
    m
}

#[test]
fn hidden_component_cull_drops_enclosed_shell_and_keeps_partly_visible_whole() {
    let outer = icosphere(1.0, 2); // 320 tris, 100% visible
    let inner = icosphere(0.5, 2); // 320 tris, 0% visible (fully enclosed inside outer)
    let side = translate(&icosphere(0.4, 2), 1.05, 0.0, 0.0); // partly inside outer, partly visible
    let m = concat(&[outer.clone(), inner.clone(), side.clone()]);
    let vis = face_visibility(&m, &VisParams::default()).unwrap();

    let (out, out_vis, rep) = cull_hidden_components(&m, &vis, &CullHiddenParams::default()).unwrap();
    assert_eq!(rep.components_in, 3);
    assert_eq!(rep.dropped_components, 1, "{rep:?}");
    assert_eq!(rep.components_out, 2);
    assert_eq!(rep.dropped_tris, inner.n_faces());
    assert!((rep.dropped_area - inner.area()).abs() < 1e-6);
    assert_eq!(out.n_faces(), outer.n_faces() + side.n_faces());
    assert_eq!(out_vis.score.len(), out.n_faces());
    assert!(rep.kept_vis_area_share > 0.999);

    // keep_largest protection: even at min_vis_area_share = 1.0, at least keep_largest survive.
    let (_, _, rep_prot) = cull_hidden_components(
        &m,
        &vis,
        &CullHiddenParams { min_vis_area_share: 1.0, keep_largest: 2, ..Default::default() },
    )
    .unwrap();
    assert_eq!(rep_prot.components_out, 2);
}

#[test]
fn crumb_drop_removes_tiny_islands_tied_to_budget_and_protects_largest_k() {
    let big = icosphere(1.0, 3); // 1,280 tris, diag = 2.0
    let mut parts = vec![big.clone()];
    for i in 0..15 {
        let angle = (i as f64) * 0.4;
        parts.push(translate(&icosphere(0.015, 1), 1.5 * angle.cos(), 1.5 * angle.sin(), 0.0));
    }
    let m = concat(&parts);
    let vis = face_visibility(&m, &VisParams::default()).unwrap();

    let (out, out_vis, rep) = drop_crumbs(
        &m,
        Some(&vis),
        &DropCrumbsParams { target_faces: 200, min_component_tris: 6, min_diag_edges: 0.75, keep_largest: 1, ..Default::default() },
    )
    .unwrap();
    assert_eq!(rep.components_in, 16);
    assert_eq!(rep.dropped_components, 15, "{rep:?}");
    assert_eq!(rep.components_out, 1);
    assert_eq!(out.n_faces(), big.n_faces());
    assert_eq!(out_vis.unwrap().score.len(), out.n_faces());
    assert_eq!(rep.dropped_by_diag + rep.dropped_by_budget_floor, 15);
    assert!(rep.kept_vis_area_share > 0.99);

    // keep_largest = 3 protects 3 components even when 15 are crumbs.
    let (_, _, rep3) = drop_crumbs(
        &m,
        Some(&vis),
        &DropCrumbsParams { target_faces: 200, keep_largest: 3, ..Default::default() },
    )
    .unwrap();
    assert_eq!(rep3.components_out, 3);
}

#[test]
fn budget_allocation_splits_by_visible_area_with_tetra_floor_and_no_starvation() {
    let dome = icosphere(1.0, 3); // area ~ 12.5
    let strap = translate(&icosphere(0.3, 3), 2.5, 0.0, 0.0); // area ~ 1.13 (~9% of dome)
    let buckle = translate(&icosphere(0.15, 2), -2.5, 0.0, 0.0); // area ~ 0.28 (~2% of dome)
    let m = concat(&[dome, strap, buckle]);
    let vis = face_visibility(&m, &VisParams::default()).unwrap();
    let (_, comps) = analyze_components(&m, Some(&vis), 0.05);
    assert_eq!(comps.len(), 3);

    let alloc = allocate_budgets(&comps, 500, 6, 1);
    assert_eq!(alloc.iter().sum::<usize>(), 500);
    // All 3 stay above floor 6, and dome > strap > buckle strictly proportional to visible area.
    assert!(alloc[0] > alloc[1] && alloc[1] > alloc[2] && alloc[2] >= 6, "{alloc:?}");
    let ratio_01 = alloc[0] as f64 / alloc[1] as f64;
    assert!((ratio_01 - 11.1).abs() < 2.5, "expected dome:strap ~11:1, got {alloc:?} (ratio {ratio_01:.2})");
}

#[test]
fn stall_recovery_breaks_perforated_sheet_stall_and_reports_refusal_reasons() {
    let m = perforated_sheet(21); // 49 holes across a 21x21 open sheet -> strict QEM stalls far above 120 tris
    let target = 120usize;

    // Red-first: strict QEM (`stall_recovery: false`) stalls above target and records refusal reasons.
    let (out_strict, st_strict, det_strict) = try_decimate_detailed(
        &m,
        &DecimateParams { target_faces: target, stall_recovery: false, ..Default::default() },
    )
    .unwrap();
    assert!(
        out_strict.n_faces() > target * 2,
        "expected strict pass 1 to stall far above {target}, got {} (refusals {:?})",
        out_strict.n_faces(),
        det_strict.refusals
    );
    assert!(
        det_strict.stalled_edges.link_condition + det_strict.stalled_edges.boundary_pinch + det_strict.stalled_edges.normal_flip > 0,
        "expected non-zero stalled_edges breakdown, got {:?}",
        det_strict.stalled_edges
    );
    assert_eq!(det_strict.stage_collapses[1..4], [0, 0, 0]);
    // Verify legacy `DecimateStats::refused` equals sum of legacy-counted refusal reasons.
    assert_eq!(
        st_strict.refused,
        det_strict.refusals.locked
            + det_strict.refusals.link_condition
            + det_strict.refusals.boundary_pinch
            + det_strict.refusals.degenerate_face
            + det_strict.refusals.normal_flip
            + det_strict.refusals.min_angle
    );

    // Green: staged stall recovery breaks the stall and reaches target within 5 %.
    let (out_rec, _st_rec, det_rec) = try_decimate_detailed(
        &m,
        &DecimateParams { target_faces: target, stall_recovery: true, ..Default::default() },
    )
    .unwrap();
    let n_rec = out_rec.n_faces();
    let max_ok = (target as f64 * 1.05).ceil() as usize;
    assert!(
        (1..=max_ok).contains(&n_rec),
        "expected stall recovery to reach within 5% of {target}, got {n_rec} (stages {:?}, stalled {:?})",
        det_rec.stage_collapses,
        det_rec.stalled_edges
    );
    assert!(
        det_rec.stage_collapses[1] + det_rec.stage_collapses[2] + det_rec.stage_collapses[3] > 0,
        "expected recovery stages to perform collapses, got {:?}",
        det_rec.stage_collapses
    );
}

#[test]
fn game_multipart_recipe_1_vs_16_threads_byte_identical_and_single_part_matches_decimate_vis() {
    let reg = Registry::builtin();
    let d = test_dir("det_and_single");

    // 1. Multi-part mesh (outer + enclosed inner + side + 4 tiny crumbs): 1 vs 16 threads byte-identical.
    let mut parts = vec![
        icosphere(1.0, 3),
        icosphere(0.5, 2),
        translate(&icosphere(0.35, 2), 1.8, 0.0, 0.0),
    ];
    for i in 0..4 {
        parts.push(translate(&icosphere(0.02, 1), -1.8, (i as f64) * 0.2, 0.0));
    }
    let mp = concat(&parts);

    let run_mp = |threads: usize, sub: &str| -> (Vec<u8>, String) {
        let mut r = builtin_recipe("game-multipart").unwrap();
        apply_set(&mut r, "budget.tris=300").unwrap();
        let plan = plan_recipe(&r, &reg).unwrap();
        let out_dir = d.join(sub);
        std::fs::create_dir_all(&out_dir).unwrap();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let sum = pool.install(|| {
            let mut asset = Asset::from_mesh(mp.clone(), Provenance::Synthetic);
            execute(&plan, &mut asset, &reg, ExecOpts { out_dir: Some(&out_dir), write_run_json: false, ..Default::default() })
                .unwrap()
        });
        let glb = std::fs::read(out_dir.join("out.glb")).unwrap();
        (glb, sum.surface_fnv1a64)
    };
    let (glb1, h1) = run_mp(1, "t1");
    let (glb16, h16) = run_mp(16, "t16");
    assert_eq!(h1, h16, "surface hash differs between 1 and 16 threads");
    assert_eq!(glb1, glb16, "out.glb bytes differ between 1 and 16 threads");

    // 2. Single closed shell: `builtin:game-multipart` is byte-identical to `builtin:decimate-vis`.
    let single = icosphere(1.0, 3);
    let mut r_vis = builtin_recipe("decimate-vis").unwrap();
    apply_set(&mut r_vis, "budget.tris=300").unwrap();
    let plan_vis = plan_recipe(&r_vis, &reg).unwrap();
    let out_vis_dir = d.join("single_vis");
    std::fs::create_dir_all(&out_vis_dir).unwrap();
    let mut a_vis = Asset::from_mesh(single.clone(), Provenance::Synthetic);
    execute(&plan_vis, &mut a_vis, &reg, ExecOpts { out_dir: Some(&out_vis_dir), ..Default::default() }).unwrap();

    let mut r_mp = builtin_recipe("game-multipart").unwrap();
    apply_set(&mut r_mp, "budget.tris=300").unwrap();
    let plan_mp = plan_recipe(&r_mp, &reg).unwrap();
    let out_mp_dir = d.join("single_mp");
    std::fs::create_dir_all(&out_mp_dir).unwrap();
    let mut a_mp = Asset::from_mesh(single, Provenance::Synthetic);
    execute(&plan_mp, &mut a_mp, &reg, ExecOpts { out_dir: Some(&out_mp_dir), ..Default::default() }).unwrap();

    assert_eq!(
        std::fs::read(out_vis_dir.join("out.glb")).unwrap(),
        std::fs::read(out_mp_dir.join("out.glb")).unwrap(),
        "single-part builtin:game-multipart must match builtin:decimate-vis byte-for-byte"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn hostile_params_rejected_with_typed_bounds_errors() {
    let reg = Registry::builtin();
    let cases: &[(&str, serde_json::Value, &str)] = &[
        ("cull.hidden_components", json!({"keep_largest": 0}), "keep_largest"),
        ("cull.hidden_components", json!({"keep_largest": 1025}), "keep_largest"),
        ("cull.hidden_components", json!({"min_vis_area_share": -0.1}), "min_vis_area_share"),
        ("cull.hidden_components", json!({"min_vis_area_share": 1.1}), "min_vis_area_share"),
        ("cull.hidden_components", json!({"face_vis_threshold": 1.5}), "face_vis_threshold"),
        ("cull.hidden_components", json!({"bogus": 1}), "bogus"),
        ("cull.crumbs", json!({"target_faces": 0}), "target_faces"),
        ("cull.crumbs", json!({"target_faces": 10_000_001}), "target_faces"),
        ("cull.crumbs", json!({"min_component_tris": 0}), "min_component_tris"),
        ("cull.crumbs", json!({"min_component_tris": 10_001}), "min_component_tris"),
        ("cull.crumbs", json!({"keep_largest": 0}), "keep_largest"),
        ("cull.crumbs", json!({"min_diag_edges": -0.5}), "min_diag_edges"),
        ("cull.crumbs", json!({"screen_px": 0.0}), "screen_px"),
        ("cull.crumbs", json!({"min_px": -1.0}), "min_px"),
        ("decimate.qem_multipart", json!({"target_faces": 0}), "target_faces"),
        ("decimate.qem_multipart", json!({"min_component_tris": 0}), "min_component_tris"),
        ("decimate.qem_multipart", json!({"min_component_tris": 10_001}), "min_component_tris"),
        ("decimate.qem_multipart", json!({"keep_largest": 1025}), "keep_largest"),
        ("decimate.qem_multipart", json!({"stall_max_normal_turn_deg": 200.0}), "stall_max_normal_turn_deg"),
        ("decimate.qem_multipart", json!({"w_floor": 0.0}), "w_floor"),
        ("decimate.qem_multipart", json!({"vis_low": 0.5, "vis_high": 0.2}), "vis_low"),
    ];
    for (mod_id, val, needle) in cases {
        let m = reg.get(mod_id).unwrap();
        let e = m.parse_params(val).err().unwrap_or_else(|| panic!("{mod_id}: expected Err for {val}"));
        assert!(matches!(e, Error::Invalid(_)), "{mod_id} {val}: expected Error::Invalid, got {e:?}");
        let msg = e.to_string();
        assert!(msg.contains(mod_id) && msg.contains(needle), "{mod_id} {val}: {msg}");
    }
}

// ---------------------------------------------------------------------------------------------- FYM-MP1

fn mp1_scene() -> TriMesh {
    // one big sphere + 8 small spheres (each 80 tris) scattered around it: at a 200-triangle budget every small part's
    // visible-area share is far below 24 triangles, so the per-part floors (6 each) cannot all be honoured by QEM.
    let mut parts = vec![icosphere(1.0, 3)];
    for i in 0..8 {
        let a = i as f64 * std::f64::consts::TAU / 8.0;
        parts.push(translate(&icosphere(0.08, 1), 2.0 * a.cos(), 2.0 * a.sin(), 0.0));
    }
    concat(&parts)
}

fn mp1_run(m: &TriMesh, params: serde_json::Value) -> (TriMesh, fymesher_core::multipart::MultipartDecimateReport) {
    let vis = face_visibility(m, &VisParams::default()).unwrap();
    let qp: fymesher_core::multipart::QemMultipartParams = serde_json::from_value(params).unwrap();
    fymesher_core::multipart::decimate_multipart(m.clone(), &vis, None, &qp).unwrap()
}

#[test]
fn mp1_defaults_are_byte_identical_and_report_nothing_new() {
    let m = mp1_scene();
    let (a, ra) = mp1_run(&m, json!({"target_faces": 200}));
    let (b, rb) = mp1_run(&m, json!({"target_faces": 200, "part_fallback": "none", "merge_tol_rel": 0.0}));
    assert_eq!(a.positions, b.positions);
    assert_eq!(a.triangles, b.triangles);
    assert!(ra.parts.is_empty() && rb.parts.is_empty() && ra.welded_vertices == 0);
}

#[test]
fn mp1_box_fallback_replaces_small_parts_within_budget_and_reports_each_part() {
    let m = mp1_scene();
    let (out, rep) = mp1_run(&m, json!({"target_faces": 200, "part_fallback": "box", "proxy_budget_share": 0.5}));
    assert!(out.n_faces() <= 200, "faces {}", out.n_faces());
    assert_eq!(rep.parts.len(), rep.components_in);
    let boxes = rep.parts.iter().filter(|p| p.action == "box").count();
    assert!(boxes >= 1 && boxes * 12 <= 100, "boxes {boxes}");
    assert!(rep.parts.iter().filter(|p| p.action == "box").all(|p| p.faces_out == 12));
    // the big sphere still takes the rest of the budget
    assert!(rep.parts.iter().any(|p| p.action == "decimated" && p.faces_out > 60));
}

#[test]
fn mp1_hull_fallback_uses_hull_when_small_else_box_and_min_px_drops() {
    let m = mp1_scene();
    let (_, rep) = mp1_run(&m, json!({"target_faces": 200, "part_fallback": "hull", "proxy_max_tris": 12}));
    // an 80-triangle icosphere's hull has 80 faces > 12: box
    assert!(rep.parts.iter().any(|p| p.action == "box") && !rep.parts.iter().any(|p| p.action == "hull"));
    // a part already at or below `proxy_max_tris` faces is kept as it is (a stand-in would not be cheaper)
    let (_, rep2) = mp1_run(&m, json!({"target_faces": 200, "part_fallback": "hull", "proxy_max_tris": 100}));
    assert!(!rep2.parts.iter().any(|p| p.action == "hull" || p.action == "box"));
    // (the hull itself is covered by the part_proxy unit tests)
    let (_, rep3) = mp1_run(&m, json!({"target_faces": 200, "part_min_px": 1000.0}));
    assert!(rep3.parts.iter().filter(|p| p.action == "dropped_px").count() == 8);
}

#[test]
fn mp1_merge_welds_touching_parts_and_is_deterministic() {
    let a = icosphere(1.0, 2);
    let mut b = translate(&icosphere(1.0, 2), 0.0, 0.0, 0.0);
    // an exact duplicate of `a` shares every vertex position: after welding it is one component with duplicate faces
    b.positions = a.positions.iter().map(|p| [p[0] + 3e-7, p[1], p[2]]).collect();
    let m = concat(&[a, b]);
    let (o1, r1) = mp1_run(&m, json!({"target_faces": 100, "merge_tol_rel": 1e-5}));
    let (o2, _) = mp1_run(&m, json!({"target_faces": 100, "merge_tol_rel": 1e-5}));
    assert_eq!(o1.positions, o2.positions);
    assert!(r1.welded_vertices > 0, "nothing welded");
    assert_eq!(r1.components_in, 1);
}

#[test]
fn mp1_small_part_tris_and_hull_action_honoured() {
    // 1. Varying `small_part_tris` changes which parts enter the small-part plan:
    //    in `mp1_scene()` at budget=200 each small sphere has nominal share ~1.25 tris.
    //    With small_part_tris=1 they are NOT small (0 boxes); with small_part_tris=24 they ARE small (>=1 box).
    let m = mp1_scene();
    let (_, rep_lo) = mp1_run(&m, json!({"target_faces": 200, "part_fallback": "box", "small_part_tris": 1}));
    let (_, rep_hi) = mp1_run(&m, json!({"target_faces": 200, "part_fallback": "box", "small_part_tris": 24}));
    let boxes_lo = rep_lo.parts.iter().filter(|p| p.action == "box").count();
    let boxes_hi = rep_hi.parts.iter().filter(|p| p.action == "box").count();
    assert_eq!(boxes_lo, 0, "small_part_tris=1 should treat ~1.25-tri parts as big, got {boxes_lo} boxes");
    assert!(boxes_hi >= 1, "small_part_tris=24 should box small parts, got 0");

    // 2. A small part whose convex hull has <= proxy_max_tris (12) faces takes action="hull" under part_fallback="hull"
    //    and action="box" under part_fallback="box": subdivide a cube's faces (each face -> 4 tris => 48 tris, hull=12).
    let corners: Vec<[f64; 3]> = (0..8)
        .map(|i| [
            if i & 1 == 0 { -0.08 } else { 0.08 },
            if i & 2 == 0 { -0.08 } else { 0.08 },
            if i & 4 == 0 { -0.08 } else { 0.08 },
        ])
        .collect();
    let base_cube = fymesher_core::part_proxy::oriented_box(&corners).unwrap();
    let mut sub_pos = base_cube.positions.clone();
    let mut sub_tris = Vec::new();
    for t in &base_cube.triangles {
        let (a, b, c) = (base_cube.positions[t[0] as usize], base_cube.positions[t[1] as usize], base_cube.positions[t[2] as usize]);
        let mid = |u: [f64; 3], v: [f64; 3]| [0.5 * (u[0] + v[0]), 0.5 * (u[1] + v[1]), 0.5 * (u[2] + v[2])];
        let mab = sub_pos.len() as u32;
        sub_pos.push(mid(a, b));
        let mbc = sub_pos.len() as u32;
        sub_pos.push(mid(b, c));
        let mca = sub_pos.len() as u32;
        sub_pos.push(mid(c, a));
        sub_tris.extend([[t[0], mab, mca], [mab, t[1], mbc], [mca, mbc, t[2]], [mab, mbc, mca]]);
    }
    let mut sub_cube = TriMesh::new(sub_pos, sub_tris);
    sub_cube.weld(0.0);
    assert_eq!(sub_cube.n_faces(), 48);
    let scene = concat(&[icosphere(1.0, 3), translate(&sub_cube, 2.5, 0.0, 0.0)]);
    let (_, rep_hull) = mp1_run(&scene, json!({"target_faces": 200, "part_fallback": "hull", "proxy_max_tris": 12}));
    let (_, rep_box) = mp1_run(&scene, json!({"target_faces": 200, "part_fallback": "box", "proxy_max_tris": 12}));
    assert!(rep_hull.parts.iter().any(|p| p.action == "hull" && p.faces_out == 12), "expected hull action: {:?}", rep_hull.parts);
    assert!(rep_box.parts.iter().any(|p| p.action == "box" && p.faces_out == 12), "expected box action: {:?}", rep_box.parts);
}

#[test]
fn mp1_hostile_params_rejected() {
    for bad in [
        json!({"merge_tol_rel": 0.5}),
        json!({"proxy_budget_share": 1.5}),
        json!({"proxy_max_tris": 4}),
        json!({"small_part_tris": 0}),
        json!({"part_min_px": -1.0}),
        json!({"part_fallback": "sphere"}),
    ] {
        let r = serde_json::from_value::<fymesher_core::multipart::QemMultipartParams>(bad.clone())
            .map_err(|e| e.to_string())
            .and_then(|p| p.validate("t").map_err(|e| e.to_string()));
        assert!(r.is_err(), "{bad} accepted");
    }
}
