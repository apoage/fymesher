//! FYM-E1: the QEM error bound (`DecimateParams::stall_guard`). A budget made unreachable by locked vertices stops at
//! the bound with the report fields; a clean decimation is byte-identical with and without the guard; the recipe
//! forms (`true` / `false` / object) parse, bad values are refused, and `--attributes` decimation has it on by default.

use fymesher_core::decimate::{try_decimate_detailed, DecimateParams, DecimateStats, StallGuard, StallGuardSpec};
use fymesher_core::TriMesh;
use serde_json::json;

/// Closed cone: apex, `nr` rings of `ns` sectors, flat base with a centre vertex; returns the mesh and the ids of
/// ring `lock_ring` (counted from the apex).
fn cone(nr: usize, ns: usize, lock_ring: usize) -> (TriMesh, Vec<u32>) {
    let mut v = vec![[0.0, 0.0, 2.0]];
    for r in 1..=nr {
        let t = r as f64 / nr as f64;
        for s in 0..ns {
            let a = 2.0 * std::f64::consts::PI * s as f64 / ns as f64;
            v.push([t * a.cos(), t * a.sin(), 2.0 * (1.0 - t)]);
        }
    }
    v.push([0.0, 0.0, 0.0]);
    let vid = |r: usize, s: usize| (1 + (r - 1) * ns + (s % ns)) as u32;
    let mut f = Vec::new();
    for s in 0..ns {
        f.push([0, vid(1, s), vid(1, s + 1)]);
    }
    for r in 1..nr {
        for s in 0..ns {
            let (a, b, c, d) = (vid(r, s), vid(r + 1, s), vid(r + 1, s + 1), vid(r, s + 1));
            f.push([a, b, c]);
            f.push([a, c, d]);
        }
    }
    let cb = (v.len() - 1) as u32;
    for s in 0..ns {
        f.push([cb, vid(nr, s + 1), vid(nr, s)]);
    }
    let ring = (0..ns).map(|s| vid(lock_ring, s)).collect();
    (TriMesh::new(v, f), ring)
}

/// A nearly flat sheet (deterministic noise of amplitude `noise`) next to a UV sphere: the sheet's collapses cost
/// almost nothing, then the sphere's cost orders of magnitude more, with almost no refusals: a cost jump that is NOT
/// a stall (the refused-share half of the rule must keep the guard quiet).
fn sheet_and_sphere(n: usize, noise: f64, sr: usize, ss: usize) -> TriMesh {
    let mut v = Vec::new();
    let mut f = Vec::new();
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut rnd = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };
    for j in 0..=n {
        for i in 0..=n {
            v.push([-1.0 + 2.0 * i as f64 / n as f64, -1.0 + 2.0 * j as f64 / n as f64, noise * (rnd() - 0.5)]);
        }
    }
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    for j in 0..n {
        for i in 0..n {
            let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
            f.push([a, b, c]);
            f.push([a, c, d]);
        }
    }
    let o = v.len();
    v.push([3.0, 0.0, 1.0]);
    for r in 1..sr {
        let th = std::f64::consts::PI * r as f64 / sr as f64;
        for s in 0..ss {
            let ph = 2.0 * std::f64::consts::PI * s as f64 / ss as f64;
            v.push([3.0 + th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()]);
        }
    }
    v.push([3.0, 0.0, -1.0]);
    let bot = (v.len() - 1) as u32;
    let rid = |r: usize, s: usize| (o + 1 + (r - 1) * ss + (s % ss)) as u32;
    for s in 0..ss {
        f.push([o as u32, rid(1, s), rid(1, s + 1)]);
    }
    for r in 1..sr - 1 {
        for s in 0..ss {
            let (a, b, c, d) = (rid(r, s), rid(r + 1, s), rid(r + 1, s + 1), rid(r, s + 1));
            f.push([a, b, c]);
            f.push([a, c, d]);
        }
    }
    for s in 0..ss {
        f.push([bot, rid(sr - 1, s + 1), rid(sr - 1, s)]);
    }
    TriMesh::new(v, f)
}

fn mask(nv: usize, ids: &[u32]) -> Vec<bool> {
    let mut m = vec![false; nv];
    for &i in ids {
        m[i as usize] = true;
    }
    m
}

fn bits(m: &TriMesh) -> (Vec<[u64; 3]>, Vec<[u32; 3]>) {
    (m.positions.iter().map(|p| p.map(f64::to_bits)).collect(), m.triangles.clone())
}

fn stats_json(st: &DecimateStats) -> serde_json::Value {
    serde_json::to_value(st).unwrap()
}

#[test]
fn locked_ring_cone_stops_at_the_error_bound_with_the_report_fields() {
    let (m, ring) = cone(30, 48, 3);
    let base = DecimateParams { target_faces: 40, locked: Some(mask(m.n_verts(), &ring)), ..Default::default() };
    let (d0, s0, _) = try_decimate_detailed(&m, &base).unwrap();
    assert!(s0.faces_out > 40, "fixture must stall above the budget, got {}", s0.faces_out);
    assert!(s0.stopped.is_none() && s0.target_faces.is_none() && s0.budget_reached.is_none());
    let j0 = stats_json(&s0);
    for k in ["stopped", "target_faces", "budget_reached", "stop_cost", "stop_median_cost", "stop_error"] {
        assert!(j0.get(k).is_none(), "guard off must not add '{k}' to the stats JSON");
    }

    let g = DecimateParams { stall_guard: Some(StallGuard::default()), ..base.clone() };
    let (d1, s1, _) = try_decimate_detailed(&m, &g).unwrap();
    assert_eq!(s1.stopped.as_deref(), Some("error_bound"));
    assert_eq!(s1.target_faces, Some(40));
    assert_eq!(s1.budget_reached, Some(false));
    assert_eq!(s1.faces_out, d1.n_faces());
    assert!(s1.faces_out > s0.faces_out, "the bound stops earlier: {} vs {} faces", s1.faces_out, s0.faces_out);
    let (c, med) = (s1.stop_cost.unwrap(), s1.stop_median_cost.unwrap());
    assert!(c > StallGuard::default().k * med, "stop cost {c} vs median {med}");
    // the stop is the prefix of the unguarded run: fewer collapses, every one of them cheaper than the refused one
    assert!(s1.collapses < s0.collapses);
    assert!(s1.max_error < s0.max_error);
    let j1 = stats_json(&s1);
    assert_eq!(j1["stopped"], json!("error_bound"));
    assert_eq!(j1["budget_reached"], json!(false));
    assert_eq!(j1["target_faces"], json!(40));
    assert!(j1["stop_cost"].as_f64().unwrap() > 0.0);
    // the output is a valid surface with the locked ring intact
    assert!(d0.n_faces() < d1.n_faces());
    for &v in &ring {
        assert!(d1.positions.iter().any(|p| p.map(f64::to_bits) == m.positions[v as usize].map(f64::to_bits)));
    }

    // K = infinity: the cost rule never fires: same bytes as no guard (only the report fields differ)
    let inf = DecimateParams { stall_guard: Some(StallGuard { k: f64::INFINITY, ..StallGuard::default() }), ..base };
    let (d2, s2, _) = try_decimate_detailed(&m, &inf).unwrap();
    assert_eq!(bits(&d2), bits(&d0));
    assert_eq!(s2.stopped.as_deref(), Some("no_legal_collapse"));
}

#[test]
fn clean_decimations_are_byte_identical_with_the_guard() {
    // a cost jump without refusals (sheet -> sphere, both micro- and macro-scale noise) must NOT stop the loop
    let ss = sheet_and_sphere(30, 1e-6, 16, 32);
    let ss_jump = sheet_and_sphere(30, 2e-4, 10, 20);
    let sphere = fymesher_core::primitives::icosphere(1.0, 5);
    for (m, target) in [(&ss, 300usize), (&ss, 500), (&ss_jump, 100), (&sphere, 400), (&sphere, 2000)] {
        let base = DecimateParams { target_faces: target, ..Default::default() };
        let (d0, s0, _) = try_decimate_detailed(m, &base).unwrap();
        let g = DecimateParams { stall_guard: Some(StallGuard::default()), ..base };
        let (d1, s1, _) = try_decimate_detailed(m, &g).unwrap();
        assert_eq!(bits(&d0), bits(&d1), "target {target}: the guard changed a clean decimation");
        assert_eq!(s1.faces_out, target);
        assert_eq!(s1.stopped.as_deref(), Some("target"));
        assert_eq!(s1.budget_reached, Some(true));
        assert!(s1.stop_cost.is_none());
        assert_eq!(s0.collapses, s1.collapses);
    }
}

#[test]
fn max_error_bound_stops_on_its_own() {
    // the absolute bound (off by default) stops a run whose single collapses exceed it, also without refusals
    let sphere = fymesher_core::primitives::icosphere(1.0, 4);
    let base = DecimateParams { target_faces: 20, ..Default::default() };
    let (_, s0, _) = try_decimate_detailed(&sphere, &base).unwrap();
    let g = DecimateParams {
        stall_guard: Some(StallGuard { k: f64::INFINITY, max_error: 1e-3, ..StallGuard::default() }),
        ..base
    };
    let (d1, s1, _) = try_decimate_detailed(&sphere, &g).unwrap();
    assert_eq!(s0.faces_out, 20);
    assert_eq!(s1.stopped.as_deref(), Some("error_bound"));
    assert!(d1.n_faces() > 20);
    assert!(s1.stop_error.unwrap() > 1e-3);
}

#[test]
fn recipe_forms_parse_and_bad_values_are_refused() {
    use fymesher_core::module::Module;
    use fymesher_core::modules::decimate::{QemParams, DECIMATE_QEM};
    let parse = |v: serde_json::Value| DECIMATE_QEM.parse_params(&v).map(|p| p.get::<QemParams>().unwrap().clone());
    assert_eq!(parse(json!({"target_faces": 10})).unwrap().stall_guard, None);
    assert_eq!(parse(json!({"stall_guard": true})).unwrap().stall_guard.unwrap().resolve(), Some(StallGuard::default()));
    assert_eq!(parse(json!({"stall_guard": false})).unwrap().stall_guard.unwrap().resolve(), None);
    let g = parse(json!({"stall_guard": {"k": 8, "window": 16}})).unwrap().stall_guard.unwrap().resolve().unwrap();
    assert_eq!((g.k, g.window, g.refused_share, g.max_error), (8.0, 16, StallGuard::default().refused_share, 0.0));
    for bad in [
        json!({"stall_guard": {"k": 1.0}}),
        json!({"stall_guard": {"window": 0}}),
        json!({"stall_guard": {"refused_share": 1.0}}),
        json!({"stall_guard": {"max_error": -1}}),
        json!({"stall_guard": {"kk": 3}}),
        json!({"stall_guard": "yes"}),
    ] {
        assert!(parse(bad.clone()).is_err(), "{bad} must be refused");
    }
    // the default params JSON (docs, recipes listing) does not grow a key
    assert!(DECIMATE_QEM.default_params().get("stall_guard").is_none());
    // `--attributes`: on unless the step says false
    use fymesher_core::attrs::decimate::decimate_params_from_json;
    let (dp, _) = decimate_params_from_json(&json!({"target_faces": 10})).unwrap();
    assert_eq!(dp.stall_guard, Some(StallGuard::default()));
    let (dp, _) = decimate_params_from_json(&json!({"target_faces": 10, "stall_guard": false})).unwrap();
    assert_eq!(dp.stall_guard, None);
    let spec: StallGuardSpec = serde_json::from_value(json!({"refused_share": 0.25})).unwrap();
    assert_eq!(spec.resolve().unwrap().refused_share, 0.25);
}

/// Plinth (gn x gn flat grid with locked perimeter and tiny `noise`) + bumpy blob of radius `blob_r` (`sr` x `ss`).
fn plinth_and_blob(gn: usize, noise: f64, blob_r: f64, sr: usize, ss: usize) -> (TriMesh, Vec<bool>) {
    let mut v = Vec::new();
    let mut f = Vec::new();
    let mut locked_ids = Vec::new();
    let mut seed: u64 = 123_456_789;
    let mut rnd = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };
    for j in 0..=gn {
        for i in 0..=gn {
            let bnd = i == 0 || j == 0 || i == gn || j == gn;
            let z = if bnd { 0.0 } else { noise * (rnd() - 0.5) };
            let idx = v.len() as u32;
            v.push([-2.0 + 4.0 * i as f64 / gn as f64, -2.0 + 4.0 * j as f64 / gn as f64, z]);
            if bnd {
                locked_ids.push(idx);
            }
        }
    }
    let gid = |i: usize, j: usize| (j * (gn + 1) + i) as u32;
    for j in 0..gn {
        for i in 0..gn {
            let (a, b, c, d) = (gid(i, j), gid(i + 1, j), gid(i + 1, j + 1), gid(i, j + 1));
            f.push([a, b, c]);
            f.push([a, c, d]);
        }
    }
    let o = v.len();
    let z0 = blob_r + 0.3;
    v.push([0.0, 0.0, z0 + blob_r]);
    for r in 1..sr {
        let th = std::f64::consts::PI * r as f64 / sr as f64;
        for s in 0..ss {
            let ph = 2.0 * std::f64::consts::PI * s as f64 / ss as f64;
            let rad = blob_r * (1.0 + 0.15 * (3.0 * ph).sin() * (3.0 * th).sin());
            v.push([rad * th.sin() * ph.cos(), rad * th.sin() * ph.sin(), z0 + rad * th.cos()]);
        }
    }
    let bot = v.len() as u32;
    v.push([0.0, 0.0, z0 - blob_r]);
    let rid = |r: usize, s: usize| (o + 1 + (r - 1) * ss + (s % ss)) as u32;
    for s in 0..ss {
        f.push([o as u32, rid(1, s), rid(1, s + 1)]);
    }
    for r in 1..sr - 1 {
        for s in 0..ss {
            let (a, b, c, d) = (rid(r, s), rid(r + 1, s), rid(r + 1, s + 1), rid(r, s + 1));
            f.push([a, b, c]);
            f.push([a, c, d]);
        }
    }
    for s in 0..ss {
        f.push([bot, rid(sr - 1, s + 1), rid(sr - 1, s)]);
    }
    let m = TriMesh::new(v, f);
    let lck = mask(m.n_verts(), &locked_ids);
    (m, lck)
}

#[test]
fn flat_plinth_with_locked_boundary_and_blob_does_not_false_stop() {
    // FYM-E1v red-first: flat plinth with locked boundary (high refused share when plinth finishes) + detailed/coarse
    // blob (100x+ cost jump) must reach reachable budgets without false-stopping.
    for (m, lck, target) in [
        {
            let (m, l) = plinth_and_blob(36, 1e-6, 0.4, 20, 40);
            (m, l, 800usize)
        },
        {
            let (m, l) = plinth_and_blob(36, 1e-7, 1.2, 6, 12);
            (m, l, 200usize)
        },
    ] {
        let base = DecimateParams { target_faces: target, locked: Some(lck), ..Default::default() };
        let (d0, s0, _) = try_decimate_detailed(&m, &base).unwrap();
        assert_eq!(s0.faces_out, target, "baseline must reach target {target}");
        let g = DecimateParams { stall_guard: Some(StallGuard::default()), ..base };
        let (d1, s1, _) = try_decimate_detailed(&m, &g).unwrap();
        assert_eq!(s1.stopped.as_deref(), Some("target"), "false stop at {} faces (target {target})", s1.faces_out);
        assert_eq!(s1.faces_out, target);
        assert_eq!(bits(&d0), bits(&d1));
    }
}

#[test]
fn vis_weighted_nested_shells_with_inner_lock_does_not_false_stop() {
    // FYM-E1v red-first: inner hidden shell (face_weight = 1e-6) with a locked ring transitioning to outer visible
    // shell (face_weight = 1.0) causes a 1e6 cost jump while refused share > 0.5; must not false-stop.
    let mut v = Vec::new();
    let mut f = Vec::new();
    let mut fw = Vec::new();
    let add_sphere = |v: &mut Vec<[f64; 3]>, f: &mut Vec<[u32; 3]>, fw: &mut Vec<f32>, rad0: f64, nz: f64, w: f32| -> usize {
        let (sr, ss) = (24usize, 48usize);
        let o = v.len();
        v.push([0.0, 0.0, rad0]);
        for r in 1..sr {
            let th = std::f64::consts::PI * r as f64 / sr as f64;
            for s in 0..ss {
                let ph = 2.0 * std::f64::consts::PI * s as f64 / ss as f64;
                let rad = rad0 * (1.0 + nz * (7.0 * ph).sin() * (5.0 * th).cos());
                v.push([rad * th.sin() * ph.cos(), rad * th.sin() * ph.sin(), rad * th.cos()]);
            }
        }
        let bot = v.len() as u32;
        v.push([0.0, 0.0, -rad0]);
        let rid = |r: usize, s: usize| (o + 1 + (r - 1) * ss + (s % ss)) as u32;
        for s in 0..ss {
            f.push([o as u32, rid(1, s), rid(1, s + 1)]);
            fw.push(w);
        }
        for r in 1..sr - 1 {
            for s in 0..ss {
                let (a, b, c, d) = (rid(r, s), rid(r + 1, s), rid(r + 1, s + 1), rid(r, s + 1));
                f.push([a, b, c]);
                f.push([a, c, d]);
                fw.push(w);
                fw.push(w);
            }
        }
        for s in 0..ss {
            f.push([bot, rid(sr - 1, s + 1), rid(sr - 1, s)]);
            fw.push(w);
        }
        o
    };
    let _o_out = add_sphere(&mut v, &mut f, &mut fw, 1.0, 0.05, 1.0);
    let o_in = add_sphere(&mut v, &mut f, &mut fw, 0.4, 0.0, 1e-6);
    let inner_ring: Vec<u32> = (0..48).map(|s| (o_in + 1 + 5 * 48 + s) as u32).collect();
    let m = TriMesh::new(v, f);
    let lck = mask(m.n_verts(), &inner_ring);
    let base = DecimateParams { target_faces: 1500, face_weights: Some(fw), locked: Some(lck), ..Default::default() };
    let (d0, s0, _) = try_decimate_detailed(&m, &base).unwrap();
    assert_eq!(s0.faces_out, 1500);
    let g = DecimateParams { stall_guard: Some(StallGuard::default()), ..base };
    let (d1, s1, _) = try_decimate_detailed(&m, &g).unwrap();
    assert_eq!(s1.stopped.as_deref(), Some("target"), "vis-weighted false stop at {} faces", s1.faces_out);
    assert_eq!(s1.faces_out, 1500);
    assert_eq!(bits(&d0), bits(&d1));
}

#[test]
fn stop_error_is_positive_on_cost_jump_stop() {
    // FYM-E1v Defect B red-first: when the cost-jump rule stops with default max_error=0, stop_error must still report
    // the actual relative geometric error (> 0), not 0.0.
    let (m, ring) = cone(30, 48, 3);
    let g = DecimateParams {
        target_faces: 40,
        locked: Some(mask(m.n_verts(), &ring)),
        stall_guard: Some(StallGuard::default()),
        ..Default::default()
    };
    let (_, s1, _) = try_decimate_detailed(&m, &g).unwrap();
    assert_eq!(s1.stopped.as_deref(), Some("error_bound"));
    assert!(s1.stop_error.unwrap_or(0.0) > 1e-3, "stop_error must be > 0, got {:?}", s1.stop_error);
}

#[test]
fn qem_vis_refuses_bad_stall_guard_params() {
    // FYM-E1v Defect A red-first: decimate.qem_vis must validate stall_guard at parse_params time, matching decimate.qem.
    use fymesher_core::module::Module;
    use fymesher_core::modules::decimate_vis::DECIMATE_QEM_VIS;
    for bad in [
        json!({"stall_guard": {"k": 1.0}}),
        json!({"stall_guard": {"window": 0}}),
        json!({"stall_guard": {"refused_share": 1.0}}),
        json!({"stall_guard": {"max_error": -1.0}}),
        json!({"stall_guard": {"kk": 3}}),
    ] {
        assert!(DECIMATE_QEM_VIS.parse_params(&bad).is_err(), "decimate.qem_vis must refuse {bad}");
    }
    assert!(DECIMATE_QEM_VIS.default_params().get("stall_guard").is_none());
}

#[test]
fn attr_repair_and_stall_guard_work_together() {
    // FYM-E1v A8 + E1 combination: decimate_attrs with default normal_fix="repair" and stall_guard on.
    use fymesher_core::attrs::decimate::{decimate_attrs, AttrDecimateParams, NormalFix, SeamMode};
    use fymesher_core::attrs::WedgeAttrs;
    let (m, ring) = cone(20, 32, 3);
    let mut uv0 = Vec::with_capacity(m.n_faces() * 3);
    let mut normal = Vec::with_capacity(m.n_faces() * 3);
    for t in &m.triangles {
        let p = [m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]];
        let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
        let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
        let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        let nf = [(n[0] / l) as f32, (n[1] / l) as f32, (n[2] / l) as f32];
        for &vid in t {
            let q = m.positions[vid as usize];
            let u = (q[1].atan2(q[0]) / (2.0 * std::f64::consts::PI) + 0.5) as f32;
            let v = (q[2] * 0.5) as f32;
            uv0.push([u, v]);
            normal.push(nf);
        }
    }
    let w = WedgeAttrs { uv0, normal, ..Default::default() };
    let ap = AttrDecimateParams { seam_mode: SeamMode::Slide, normal_fix: NormalFix::Repair, ..Default::default() };
    let dp_clean = DecimateParams { target_faces: 400, stall_guard: Some(StallGuard::default()), ..Default::default() };
    let dp_clean_off = DecimateParams { target_faces: 400, stall_guard: None, ..Default::default() };
    let o_on = decimate_attrs(&m, &w, &dp_clean, &ap).unwrap();
    let o_off = decimate_attrs(&m, &w, &dp_clean_off, &ap).unwrap();
    assert_eq!(bits(&o_on.mesh), bits(&o_off.mesh));
    assert_eq!(o_on.report.stopped, "target");
    assert_eq!(o_on.report.normal_fix, "repair");

    // Stalled case with locked ring + repair + stall_guard
    let dp_stall = DecimateParams {
        target_faces: 30,
        locked: Some(mask(m.n_verts(), &ring)),
        stall_guard: Some(StallGuard::default()),
        ..Default::default()
    };
    // FYM-A10 (GLM-R11 weak test 3): on this fixture (non-constant per-face normals) the stall ends in
    // `no_legal_collapse`, the guard never fires; the guarded stall below uses constant `+z` normals (same UVs) where
    // the guard stops at `error_bound` above the budget and changes the face count (A10 exploration: 126 vs 78 faces).
    let w_st = WedgeAttrs { uv0: w.uv0.clone(), normal: vec![[0.0, 0.0, 1.0]; w.normal.len()], ..Default::default() };
    let o_w = decimate_attrs(&m, &w, &dp_stall, &ap).unwrap(); // the original per-face-normal stall (target 30)
    assert!(o_w.report.stall_guard && o_w.report.normal_fix == "repair" && o_w.report.uv_flips_out == 0 && o_w.report.opened_seams == 0);
    assert!(o_w.report.normals_opposed_out <= o_w.report.normals_opposed_in);
    let dp_stall = DecimateParams { target_faces: 40, ..dp_stall };
    let o_st = decimate_attrs(&m, &w_st, &dp_stall, &ap).unwrap();
    let o_st_off = decimate_attrs(&m, &w_st, &DecimateParams { stall_guard: None, ..dp_stall.clone() }, &ap).unwrap();
    assert_eq!(o_st.report.stopped, "error_bound");
    assert_eq!(o_st.stats.stopped.as_deref(), Some("error_bound"));
    assert!(!o_st.report.budget_reached);
    assert!(o_st.mesh.n_faces() > 40, "stopped above the unreachable budget");
    assert!(o_st.mesh.n_faces() > o_st_off.mesh.n_faces(), "the guard changed the face count: on {} vs off {}", o_st.mesh.n_faces(), o_st_off.mesh.n_faces());
    assert!(o_st.stats.stop_error.is_some_and(|e| e > 0.0));
    assert!(o_st.report.stall_guard);
    assert_eq!(o_st.report.normal_fix, "repair");
    assert_eq!(o_st.report.uv_flips_out, 0);
    assert_eq!(o_st.report.opened_seams, 0);
    assert!(o_st.report.normals_opposed_out <= o_st.report.normals_opposed_in);
}

#[test]
fn normal_weight_and_stall_guard_on_ring_cone_with_normals() {
    // FYM-I8 (A9v x E1v combination): smooth analytical cone normals + base seam on the E1 ring-cone fixture under
    // `seam_mode: "slide"` and `normal_weight: 0.03`:
    //   1) clean reachable decimation reaches `target` and is bit-identical to `stall_guard: None`;
    //   2) locked-ring stall stops at `error_bound` earlier than unguarded (`faces_out > unguarded`), with the active
    //      Hoppe normal-quadric term raising `stop_cost`, within 10 % of the `normal_weight: 0` stop face count.
    use fymesher_core::attrs::decimate::{decimate_attrs, AttrDecimateParams, SeamMode};
    use fymesher_core::attrs::WedgeAttrs;
    let (nr, ns) = (30usize, 48usize);
    let (m, ring) = cone(nr, ns, 3);
    let base_start = nr * ns + (nr - 1) * 2 * ns;
    let inv_s5 = 1.0 / 5.0_f64.sqrt();
    let mut uv0 = Vec::with_capacity(m.n_faces() * 3);
    let mut normal = Vec::with_capacity(m.n_faces() * 3);
    for (fi, t) in m.triangles.iter().enumerate() {
        let is_base = fi >= base_start;
        for &vid in t {
            let [x, y, _z] = m.positions[vid as usize];
            if is_base {
                uv0.push([(0.5 + 0.2 * x) as f32, (0.25 + 0.2 * y) as f32]);
                normal.push([0.0, 0.0, -1.0]);
            } else {
                uv0.push([(0.5 + 0.2 * x) as f32, (0.75 + 0.2 * y) as f32]);
                let r = x.hypot(y);
                let n = if r > 1e-12 {
                    [(2.0 * (x / r) * inv_s5) as f32, (2.0 * (y / r) * inv_s5) as f32, inv_s5 as f32]
                } else {
                    [0.0, 0.0, 1.0]
                };
                normal.push(n);
            }
        }
    }
    let w = WedgeAttrs { uv0, normal, ..Default::default() };
    let ap_nw = AttrDecimateParams { seam_mode: SeamMode::Slide, normal_weight: 0.03, ..Default::default() };
    let ap_w0 = AttrDecimateParams { seam_mode: SeamMode::Slide, normal_weight: 0.0, ..Default::default() };

    // 1) Clean reachable budget: no false stop, bit-identical mesh and carried normals vs guard off
    let dp_clean_on = DecimateParams { target_faces: 600, stall_guard: Some(StallGuard::default()), ..Default::default() };
    let dp_clean_off = DecimateParams { target_faces: 600, stall_guard: None, ..Default::default() };
    let c_on = decimate_attrs(&m, &w, &dp_clean_on, &ap_nw).unwrap();
    let c_off = decimate_attrs(&m, &w, &dp_clean_off, &ap_nw).unwrap();
    assert_eq!(c_on.mesh.n_faces(), 600);
    assert_eq!(c_on.stats.stopped.as_deref(), Some("target"));
    assert_eq!(c_on.report.stopped, "target");
    assert_eq!(c_on.report.normal_weight, 0.03);
    assert_eq!(bits(&c_on.mesh), bits(&c_off.mesh));
    assert_eq!(c_on.attrs.normal, c_off.attrs.normal);

    // 2) Locked-ring unreachable budget: guard stops at `error_bound` within 10 % of weight-0 stop count
    let lck = mask(m.n_verts(), &ring);
    let dp_st_on = DecimateParams {
        target_faces: 40,
        locked: Some(lck.clone()),
        stall_guard: Some(StallGuard::default()),
        ..Default::default()
    };
    let dp_st_off = DecimateParams { target_faces: 40, locked: Some(lck), stall_guard: None, ..Default::default() };
    let st_w0_on = decimate_attrs(&m, &w, &dp_st_on, &ap_w0).unwrap();
    let st_nw_off = decimate_attrs(&m, &w, &dp_st_off, &ap_nw).unwrap();
    let st_nw_on = decimate_attrs(&m, &w, &dp_st_on, &ap_nw).unwrap();

    assert_eq!(st_w0_on.stats.stopped.as_deref(), Some("error_bound"));
    assert_eq!(st_nw_on.stats.stopped.as_deref(), Some("error_bound"));
    assert_eq!(st_nw_on.report.stopped, "error_bound");
    assert!(st_nw_on.report.stall_guard);
    assert!(!st_nw_on.report.budget_reached);
    assert_eq!(st_nw_on.report.normal_weight, 0.03);
    assert!(st_nw_on.mesh.n_faces() > st_nw_off.mesh.n_faces(), "guard must stop earlier than unguarded");
    assert!(st_nw_on.stats.collapses < st_nw_off.stats.collapses);
    // FYM-A10 (GLM-R11 F2, weak test 2), documented behaviour (docs/API.md `stall_guard`): on the attribute paths the
    // guard's cost, `stop_cost` and `stop_error` come from the FULL queue key (geometric + `uv_weight` x texture quadric +
    // `normal_weight` x normal quadric + seam penalty), so an active normal term raises both; the decision to NOT make
    // the guard geometric-only rests on the A10 study (water-bottle@4 % false-stops at 427 vs 180 faces).
    let (c_nw, c_w0) = (st_nw_on.stats.stop_cost.unwrap(), st_w0_on.stats.stop_cost.unwrap());
    let (e_nw, e_w0) = (st_nw_on.stats.stop_error.unwrap(), st_w0_on.stats.stop_error.unwrap());
    assert!(c_nw > 1.5 * c_w0, "normal term must raise the guard's cost: nw {c_nw} vs w0 {c_w0}");
    assert!(e_nw > 1.2 * e_w0, "and the reported stop_error: nw {e_nw} vs w0 {e_w0}");
    let rel_diff = (st_nw_on.mesh.n_faces() as f64 - st_w0_on.mesh.n_faces() as f64).abs() / st_w0_on.mesh.n_faces() as f64;
    assert!(rel_diff <= 0.10, "nw=0.03 stop {} vs w=0 stop {} exceeds 10%", st_nw_on.mesh.n_faces(), st_w0_on.mesh.n_faces());
    assert_eq!(st_nw_on.report.uv_flips_out, 0);
    assert_eq!(st_nw_on.report.opened_seams, 0);
    assert!(st_nw_on.report.normals_opposed_out <= st_nw_on.report.normals_opposed_in);
    let rep_w0 = serde_json::to_value(&st_w0_on.report).unwrap();
    let rep_nw = serde_json::to_value(&st_nw_on.report).unwrap();
    assert!(rep_w0.get("normal_weight").is_none());
    assert_eq!(rep_nw["normal_weight"], json!(0.03));
    assert_eq!(rep_nw["stall_guard"], json!(true));
    assert_eq!(rep_nw["stopped"], json!("error_bound"));
}

/// FYM-A10 / FYM-A10v (GLM-R11 F4): the report counts UV flips of every carried extra set (`uv_flips_out_sets[i]` =
/// `TEXCOORD_{i+1}`); on a chevron `TEXCOORD_1` fixture where `TEXCOORD_0` and `TEXCOORD_2` stay positive-area while one
/// `TEXCOORD_1` triangle folds across a concave boundary edge, `uv_flips_out == 0` and `uv_flips_out_sets == [1, 0]`.
/// Without extra sets the key is absent so default reports keep their bytes.
#[test]
fn uv_flips_are_counted_per_extra_uv_set() {
    use fymesher_core::attrs::decimate::{decimate_attrs, AttrDecimateParams};
    use fymesher_core::attrs::WedgeAttrs;
    use fymesher_core::TriMesh;

    // 1) Absence check on cone without extra UV sets (JSON omits `uv_flips_out_sets`).
    let (m_cone, _ring) = cone(12, 24, 3);
    let mut uv0_cone = Vec::new();
    for t in &m_cone.triangles {
        for &vid in t {
            let q = m_cone.positions[vid as usize];
            let u = (q[1].atan2(q[0]) / (2.0 * std::f64::consts::PI) + 0.5) as f32;
            let v = (q[2] * 0.5) as f32;
            uv0_cone.push([u, v]);
        }
    }
    let dp_cone = DecimateParams { target_faces: 100, stall_guard: Some(StallGuard::default()), ..Default::default() };
    let ap = AttrDecimateParams::default();
    let plain = decimate_attrs(&m_cone, &WedgeAttrs { uv0: uv0_cone, ..Default::default() }, &dp_cone, &ap).unwrap();
    assert!(plain.report.uv_flips_out_sets.is_empty());
    assert!(serde_json::to_value(&plain.report).unwrap().get("uv_flips_out_sets").is_none());

    // 2) Exact flip-count fixture: 6-triangle symmetric ridge wheel (`v0..v3` locked outer square at z=0, short interior
    // ridge `v4=(-0.01,0,0.2)` -- `v5=(0.01,0,0.2)`). Collapsing `(v4, v5)` to `(0, 0, ~0.2)` (`target_faces: 4`) keeps
    // all 4 surviving `TEXCOORD_0` and `TEXCOORD_2` triangles positive-area (`uv_flips_out == 0`) while folding exactly 1
    // `TEXCOORD_1` triangle (`F2 = (v1, v2, m)`) across the concave `v1-v2` chevron edge (`uv_flips_out_sets == [1, 0]`).
    let m = TriMesh {
        positions: vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-0.01, 0.0, 0.2],
            [0.01, 0.0, 0.2],
        ],
        triangles: vec![[0, 1, 4], [1, 5, 4], [1, 2, 5], [2, 3, 5], [3, 4, 5], [3, 0, 4]],
    };
    let uv1_v: [[f32; 2]; 6] = [[0.5, -6.0], [0.3, -1.0], [1.1, -0.2], [-4.0, 3.0], [-0.5, -3.0], [0.5, 0.0]];
    let signed_area2 = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> f64 {
        (b[0] as f64 - a[0] as f64) * (c[1] as f64 - a[1] as f64) - (b[1] as f64 - a[1] as f64) * (c[0] as f64 - a[0] as f64)
    };
    let (mut uv0, mut uv1, mut uv2) = (Vec::new(), Vec::new(), Vec::new());
    for t in &m.triangles {
        let mut tri0 = [[0.0f32; 2]; 3];
        let mut tri1 = [[0.0f32; 2]; 3];
        for (c, &vid) in t.iter().enumerate() {
            let [x, y, _] = m.positions[vid as usize];
            let u0 = [(0.5 * (x + 1.0)) as f32, (0.5 * (y + 1.0)) as f32];
            tri0[c] = u0;
            tri1[c] = uv1_v[vid as usize];
            uv0.push(u0);
            uv1.push(uv1_v[vid as usize]);
            uv2.push(u0);
        }
        assert!(signed_area2(tri0[0], tri0[1], tri0[2]) > 1e-4, "input uv0 must be CCW");
        assert!(signed_area2(tri1[0], tri1[1], tri1[2]) > 1e-4, "input uv1 must be CCW");
    }
    let dp = DecimateParams {
        target_faces: 4,
        locked: Some(vec![true, true, true, true, false, false]),
        stall_guard: Some(StallGuard::default()),
        ..Default::default()
    };
    let w = WedgeAttrs { uv0, uv_extra: vec![uv1, uv2], ..Default::default() };
    let o = decimate_attrs(&m, &w, &dp, &ap).unwrap();
    assert_eq!(o.mesh.n_faces(), 4);
    assert_eq!(o.report.uv_flips_out, 0, "TEXCOORD_0 must have 0 flips");
    let count_neg = |arr: &[[f32; 2]]| -> usize {
        (0..o.mesh.n_faces()).filter(|&f| signed_area2(arr[3 * f], arr[3 * f + 1], arr[3 * f + 2]) <= 0.0).count()
    };
    assert_eq!(count_neg(&o.attrs.uv0), 0);
    assert_eq!(count_neg(&o.attrs.uv_extra[0]), 1, "TEXCOORD_1 must flip exactly 1 surviving triangle");
    assert_eq!(count_neg(&o.attrs.uv_extra[1]), 0, "TEXCOORD_2 must have 0 flips");
    assert_eq!(o.report.uv_flips_out_sets, vec![1, 0]);
    assert_eq!(serde_json::to_value(&o.report).unwrap()["uv_flips_out_sets"], json!([1, 0]));
}

// ------------------------------------------------------------------------------------------------ FYM-STR7
/// Budget honesty when recovery is asked for and the guard has already stopped the run: recovery must not go on past
/// the error bound. The mesh is the one of the run without recovery, it is over the budget and says so, and it has
/// fewer faces than the input.
#[test]
fn str6_m1_stall_recovery_does_not_run_past_the_guard_stop() {
    let (m, ring) = cone(30, 48, 3);
    for target in [10, 40, 60] {
        let base = DecimateParams {
            target_faces: target,
            locked: Some(mask(m.n_verts(), &ring)),
            stall_guard: Some(StallGuard::default()),
            ..Default::default()
        };
        let (plain, sp, _) = try_decimate_detailed(&m, &base).unwrap();
        assert!(sp.stopped.is_some() && plain.n_faces() > target && plain.n_faces() < m.n_faces(), "fixture {target}: {sp:?}");
        let (out, st, _) = try_decimate_detailed(&m, &DecimateParams { stall_recovery: true, ..base }).unwrap();
        assert_eq!(bits(&out), bits(&plain), "target {target}: recovery ran past the guard: {} faces, guard stopped at {}", out.n_faces(), plain.n_faces());
        assert_eq!(st.budget_reached, Some(false), "target {target}: {st:?}");
        assert_eq!(st.faces_out, out.n_faces());
    }
}
