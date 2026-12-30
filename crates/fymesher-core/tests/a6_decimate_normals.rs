//! FYM-A6 (audit D7 P3-1): with attributes, `decimate.qem` may not leave a carried corner normal more than 90 degrees
//! from its output face's winding where the input had none. Fixture: a thin torus (the class of the Lantern's thin
//! bars) with smooth analytic normals and a wrapped UV grid; before the fix it ended with opposed corners at 10 % and
//! 4 % (pre-fix CLI: 8 and 44 corners on the OBJ version of `torus(16, 64, 1.0, 0.05)`).

use fymesher_core::attrs::decimate::*;
use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::mesh::TriMesh;

#[path = "support/a6_normals.rs"]
mod a6_normals;
pub use a6_normals::{opposed_corners, torus};

fn run(m: &TriMesh, w: &WedgeAttrs, target: usize) -> AttrDecimateOut {
    let (dp, ap) = decimate_params_from_json(&serde_json::json!({ "target_faces": target })).unwrap();
    decimate_attrs(m, w, &dp, &ap).unwrap()
}

#[test]
fn thin_torus_decimation_leaves_no_corner_normal_opposed_to_its_face() {
    let t0 = std::time::Instant::now();
    let mut seen = Vec::new();
    for (nu, nv, r) in [(16, 64, 0.05), (12, 64, 0.04), (16, 48, 0.08)] {
        let (m, w) = torus(nu, nv, 1.0, r);
        assert_eq!(opposed_corners(&m, &w), 0, "fixture: the input agrees with its winding");
        for frac in [0.25, 0.10, 0.04] {
            let target = ((m.n_faces() as f64) * frac) as usize;
            let o = run(&m, &w, target);
            if (nu, nv) == (16, 48) && (frac - 0.25).abs() < 1e-9 {
                assert!(o.report.budget_reached && o.mesh.n_faces() <= target, "smooth 25% torus must reach budget: {}", o.mesh.n_faces());
            }
            seen.push((nu, nv, r, target, o.mesh.n_faces(), opposed_corners(&o.mesh, &o.attrs)));
        }
    }
    assert!(seen.iter().all(|s| s.5 == 0), "(nu, nv, r, target, faces out, opposed corners): {seen:?}");
    eprintln!("a6 torus sweep {:?}: {seen:?}", t0.elapsed());
}

#[test]
fn thin_torus_slide_mode_leaves_no_corner_normal_opposed_and_reaches_25pct_budget() {
    for (nu, nv, r) in [(16, 64, 0.05), (12, 64, 0.04), (16, 48, 0.08)] {
        let (m, w) = torus(nu, nv, 1.0, r);
        for frac in [0.25, 0.10, 0.04] {
            let target = ((m.n_faces() as f64) * frac) as usize;
            let (dp, ap) = decimate_params_from_json(&serde_json::json!({
                "target_faces": target,
                "attributes": { "seam_mode": "slide" }
            }))
            .unwrap();
            let o = decimate_attrs(&m, &w, &dp, &ap).unwrap();
            assert_eq!(opposed_corners(&o.mesh, &o.attrs), 0, "slide ({nu},{nv},{r}) @{frac}");
            assert_eq!(o.report.normals_opposed_out, 0);
            assert_eq!(o.report.opened_seams, 0);
            if (nu, nv) == (16, 48) && (frac - 0.25).abs() < 1e-9 {
                assert!(o.report.budget_reached && o.mesh.n_faces() <= target, "slide 25% must reach budget: {}", o.mesh.n_faces());
            }
        }
    }
}

pub fn tilted_fan(z_snap: f64, swap_ab: bool) -> (TriMesh, WedgeAttrs, fymesher_core::decimate::DecimateParams) {
    let mut pos = vec![
        [0.0, 1.0, 100.5],
        [0.0, 1.0, z_snap],
        [0.0, 0.0, 100.0],
        [2.0, 0.0, 100.0],
        [-2.0, 0.0, 100.0],
    ];
    use fymesher_core::decimate_controls::{DecimateControls, EdgeCost, EdgeMult};
    let mut tris = vec![[0u32, 2, 3], [0, 3, 1], [0, 1, 4], [0, 4, 2]];
    let mut locked = vec![false, true, true, true, true];
    let mut inf_edges = vec![
        EdgeCost(0, 2, EdgeMult(f64::INFINITY)),
        EdgeCost(0, 3, EdgeMult(f64::INFINITY)),
        EdgeCost(0, 4, EdgeMult(f64::INFINITY)),
    ];
    if swap_ab {
        pos.swap(0, 1);
        locked.swap(0, 1);
        let map_v = |v: u32| if v == 0 { 1 } else if v == 1 { 0 } else { v };
        for t in &mut tris {
            *t = t.map(map_v);
        }
        for ec in &mut inf_edges {
            ec.0 = map_v(ec.0);
            ec.1 = map_v(ec.1);
        }
    }
    let mut normal = vec![[0.0_f32, 0.0, 1.0]; 12];
    // Corner at vertex `2` (slot 1 of face 0) is NOT at a or b, and tilts past 90 deg when interior snaps to z_snap.
    normal[1] = [0.0_f32, 1.0, 1.0_f32 - 1.0e-6_f32];
    // Faces 1 and 2 have g = [-/+0.5, -1, 0], so give their corners -Y normals agreeing with g_old.
    normal[3..9].fill([0.0_f32, -1.0, 0.0]);
    let m = TriMesh::new(pos, tris);
    let w = WedgeAttrs { normal, ..Default::default() };
    let ctl = DecimateControls {
        version: 1,
        locked_vertices: Vec::new(),
        edge_cost: inf_edges,
        protected_curves: Vec::new(),
        curve_tol: None,
        ids: Default::default(),
    };
    let dp = fymesher_core::decimate::DecimateParams {
        target_faces: 2,
        locked: Some(locked),
        controls: Some(ctl),
        ..Default::default()
    };
    (m, w, dp)
}

#[test]
fn non_endpoint_corner_tilt_at_a_and_at_b_is_refused() {
    for swap_ab in [false, true] {
        let (m, w, dp) = tilted_fan(101.5, swap_ab);
        assert_eq!(opposed_corners(&m, &w), 0);
        // FYM-A8: the refusal path (`normal_fix: refuse`; the default `repair` is tested in a8_normal_repair.rs)
        let ap = AttrDecimateParams { protect_seams: false, normal_fix: NormalFix::Refuse, ..Default::default() };
        let o = decimate_attrs(&m, &w, &dp, &ap).unwrap();
        assert_eq!(opposed_corners(&o.mesh, &o.attrs), 0, "swap_ab={swap_ab}");
        assert_eq!(o.mesh.n_faces(), 4, "collapse must be refused when non-endpoint corner tilts > 90 deg (swap_ab={swap_ab})");
        assert!(o.report.refused_normal_flip >= 1, "swap_ab={swap_ab}");
    }
}

#[test]
fn a6v_f32_glb_rounding_near_90_deg_never_creates_opposed_corner() {
    // FYM-A8: also with `normal_fix: repair` (the re-derived normal is checked against f32 positions too)
    for fix in [NormalFix::Refuse, NormalFix::Repair] {
        let (m, w, dp) = tilted_fan(101.0 - 3.0e-6, false);
        assert_eq!(opposed_corners(&m, &w), 0);
        let ap = AttrDecimateParams { protect_seams: false, normal_fix: fix, ..Default::default() };
        let o = decimate_attrs(&m, &w, &dp, &ap).unwrap();
        let d = std::env::temp_dir().join(format!("fym_a6v_f32_{}_{fix:?}.glb", std::process::id()));
        fymesher_core::attrs::save_glb_attrs(&d, &o.mesh, Some(&o.attrs)).unwrap();
        let (mg, wg) = fymesher_core::attrs::load_gltf_attrs(&d).unwrap();
        let _ = std::fs::remove_file(&d);
        assert_eq!(opposed_corners(&mg, &wg), 0, "saved f32 GLB must have 0 opposed corners ({fix:?})");
    }
}

#[test]
fn clean_hole_fill_then_decimate_locked_and_slide_leaves_no_opposed_corners() {
    let (mut m, mut w) = torus(12, 32, 1.0, 0.06);
    // Punch an open 2-triangle hole so clean_attrs(seal=true) runs fill_faces before decimation.
    m.triangles.truncate(m.n_faces() - 2);
    let keep_c = m.n_faces() * 3;
    w.uv0.truncate(keep_c);
    w.normal.truncate(keep_c);
    w.material.truncate(m.n_faces());
    let cp = fymesher_core::clean::CleanParams::default();
    let (mc, _, wc) = fymesher_core::attrs::clean::clean_attrs(&m, &w, &cp, &|_| {}).unwrap();
    assert_eq!(opposed_corners(&mc, &wc), 0, "clean hole-fill output must have 0 opposed corners");
    for mode in ["locked", "slide"] {
        for fix in ["refuse", "repair"] {
            let (dp, ap) = decimate_params_from_json(&serde_json::json!({
                "target_faces": mc.n_faces() / 8,
                "attributes": { "seam_mode": mode, "normal_fix": fix }
            }))
            .unwrap();
            let o = decimate_attrs(&mc, &wc, &dp, &ap).unwrap();
            assert_eq!(opposed_corners(&o.mesh, &o.attrs), 0, "fill + decimate ({mode}, {fix}) must have 0 opposed corners");
        }
    }
}
