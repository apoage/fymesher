//! FYM-A3 step 3: decimation that carries UVs / normals / colours / materials. Synthetic meshes only.
//! Oracles are geometric (positions, UV rectangles, axis normals), not a re-run of the code under test.

use fymesher_core::attrs::decimate::*;
use fymesher_core::attrs::{MatRef, WedgeAttrs};
use fymesher_core::decimate::{try_decimate_detailed, DecimateParams};
use fymesher_core::mesh::TriMesh;

fn mats(n: usize) -> Vec<MatRef> {
    (0..n).map(|i| MatRef { name: Some(format!("m{i}")), base_color: None }).collect()
}

/// `n x n` grid on `[0,1]^2`, shared vertices; UV = (x, y) on the left half (`x <= 0.5`), (x + 0.3, y) on the right
/// half, so the seam `x = 0.5` has two UV values per vertex; material 0 left, 1 right.
fn plane_with_seam(n: usize) -> (TriMesh, WedgeAttrs) {
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            pos.push([i as f64 / n as f64, j as f64 / n as f64, 0.0]);
        }
    }
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let mut tris = Vec::new();
    for j in 0..n {
        for i in 0..n {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let m = TriMesh::new(pos, tris);
    let mut w = WedgeAttrs { materials: mats(2), ..Default::default() };
    for t in &m.triangles {
        let cx: f64 = t.iter().map(|&v| m.positions[v as usize][0]).sum::<f64>() / 3.0;
        let right = cx > 0.5;
        for &v in t {
            let p = m.positions[v as usize];
            w.uv0.push([(p[0] + if right { 0.3 } else { 0.0 }) as f32, p[1] as f32]);
        }
        w.material.push(u32::from(right));
    }
    (m, w)
}

fn dp(target: usize) -> DecimateParams {
    DecimateParams { target_faces: target, ..Default::default() }
}

#[test]
fn plane_seam_stays_one_polyline_no_flips_uvs_in_side_hull_materials_right() {
    let (m, w) = plane_with_seam(24);
    let target = m.n_faces() / 10;
    let o = decimate_attrs(&m, &w, &dp(target), &AttrDecimateParams::default()).unwrap();
    assert!(o.mesh.n_faces() < m.n_faces() / 3, "decimated: {} -> {}", m.n_faces(), o.mesh.n_faces());
    assert_eq!(o.report.uv_flips_out, 0, "UV flips");
    assert_eq!(o.attrs.uv0.len(), 3 * o.mesh.n_faces());
    // seam: still a single open polyline along x = 0.5 (one curve, no junction), length kept
    let seams = seam_edges(&o.mesh, &o.attrs, &AttrDecimateParams::default());
    let curves = trace_curves(&seams);
    assert_eq!(curves.len(), 1, "seam must stay ONE connected polyline: {curves:?}");
    assert!(!curves[0].closed);
    for &(a, b) in &seams {
        assert!((o.mesh.positions[a as usize][0] - 0.5).abs() < 1e-9 && (o.mesh.positions[b as usize][0] - 0.5).abs() < 1e-9);
    }
    assert!((o.report.seam_length_out - 1.0).abs() < 1e-6, "seam length {}", o.report.seam_length_out);
    // UV hull of each side (the input UV rectangles) and materials
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        let cx: f64 = t.iter().map(|&v| o.mesh.positions[v as usize][0]).sum::<f64>() / 3.0;
        let right = cx > 0.5;
        assert_eq!(o.attrs.material[f], u32::from(right), "material follows the side (face {f})");
        let (lo, hi) = if right { (0.8f32, 1.3f32) } else { (0.0, 0.5) };
        for c in 0..3 {
            let uv = o.attrs.uv0[3 * f + c];
            let p = o.mesh.positions[t[c] as usize];
            assert!(uv[0] >= lo - 1e-4 && uv[0] <= hi + 1e-4 && uv[1] >= -1e-4 && uv[1] <= 1.0 + 1e-4, "uv {uv:?} outside its side hull");
            // the plane map is affine: the UV must equal the position (the update extrapolates exactly)
            assert!((uv[0] as f64 - (p[0] + if right { 0.3 } else { 0.0 })).abs() < 1e-4 && (uv[1] as f64 - p[1]).abs() < 1e-4);
        }
    }
}

/// Cylinder (radius 1, height 2) of `nu` x `nv` quads; vertices shared around the wrap, UV u = j/nu with the last
/// column using u = 1 (the closing seam at angle 0 carries 0 on one side, 1 on the other).
fn cylinder(nu: usize, nv: usize) -> (TriMesh, WedgeAttrs) {
    let mut pos = Vec::new();
    for k in 0..=nv {
        for j in 0..nu {
            let a = std::f64::consts::TAU * j as f64 / nu as f64;
            pos.push([a.cos(), a.sin(), 2.0 * k as f64 / nv as f64]);
        }
    }
    let id = |j: usize, k: usize| (k * nu + j % nu) as u32;
    let mut tris = Vec::new();
    let mut uvs = Vec::new();
    for k in 0..nv {
        for j in 0..nu {
            let (u0, u1) = (j as f32 / nu as f32, (j + 1) as f32 / nu as f32);
            let (v0, v1) = (k as f32 / nv as f32, (k + 1) as f32 / nv as f32);
            tris.push([id(j, k), id(j + 1, k), id(j + 1, k + 1)]);
            uvs.extend([[u0, v0], [u1, v0], [u1, v1]]);
            tris.push([id(j, k), id(j + 1, k + 1), id(j, k + 1)]);
            uvs.extend([[u0, v0], [u1, v1], [u0, v1]]);
        }
    }
    let nf = tris.len();
    (TriMesh::new(pos, tris), WedgeAttrs { uv0: uvs, material: vec![0; nf], materials: mats(1), ..Default::default() })
}

#[test]
fn cylinder_wrap_seam_closing_kept_no_flips() {
    let (m, w) = cylinder(32, 16);
    let o = decimate_attrs(&m, &w, &dp(m.n_faces() / 4), &AttrDecimateParams::default()).unwrap();
    assert_eq!(o.report.uv_flips_out, 0);
    assert!(o.mesh.n_faces() < m.n_faces() / 2);
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        let us: Vec<f32> = (0..3).map(|c| o.attrs.uv0[3 * f + c][0]).collect();
        let span = us.iter().cloned().fold(f32::MIN, f32::max) - us.iter().cloned().fold(f32::MAX, f32::min);
        assert!(span < 0.5, "face {f} straddles the wrap: u = {us:?}");
        // a vertex at angle 0 carries u in {0, 1} only
        for c in 0..3 {
            let p = o.mesh.positions[t[c] as usize];
            if (p[1]).abs() < 1e-9 && p[0] > 0.0 {
                let u = us[c];
                assert!(u < 1e-4 || u > 1.0 - 1e-4, "seam vertex corner u = {u}");
            }
        }
    }
    // the closing seam is still one polyline from bottom to top
    let seams = seam_edges(&o.mesh, &o.attrs, &AttrDecimateParams::default());
    assert_eq!(trace_curves(&seams).len(), 1);
}

/// Cube [0,1]^3, each face an `n x n` grid, shared vertices, hard (face) normals per corner.
fn hard_cube(n: usize) -> (TriMesh, WedgeAttrs) {
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut idx = std::collections::HashMap::new();
    let mut tris = Vec::new();
    let mut normals = Vec::new();
    let mut get = |p: [i64; 3], pos: &mut Vec<[f64; 3]>| -> u32 {
        *idx.entry(p).or_insert_with(|| {
            pos.push(p.map(|x| x as f64 / n as f64));
            (pos.len() - 1) as u32
        })
    };
    let nn = n as i64;
    for axis in 0..3usize {
        for side in [0i64, nn] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let flip = false;
            let mut nrm = [0f32; 3];
            nrm[axis] = if side == 0 { -1.0 } else { 1.0 };
            for i in 0..nn {
                for j in 0..nn {
                    let pt = |a: i64, b: i64, g: &mut dyn FnMut([i64; 3]) -> u32| {
                        let mut p = [0i64; 3];
                        p[axis] = side;
                        p[u] = a;
                        p[v] = b;
                        g(p)
                    };
                    let mut g = |p: [i64; 3]| get(p, &mut pos);
                    let (p00, p10, p11, p01) = (pt(i, j, &mut g), pt(i + 1, j, &mut g), pt(i + 1, j + 1, &mut g), pt(i, j + 1, &mut g));
                    let quad = [[p00, p10, p11], [p00, p11, p01]];
                    for t in quad {
                        // outward winding: (u x v) points along +axis
                        let t = if flip { [t[0], t[2], t[1]] } else { t };
                        tris.push(t);
                        normals.extend([nrm; 3]);
                    }
                }
            }
        }
    }
    let m = TriMesh::new(pos, tris);
    // fix winding per face so the geometric normal agrees with the stored one
    let mut m2 = m.clone();
    for (f, t) in m.triangles.iter().enumerate() {
        let gn = m.face_normal(f);
        let sn = normals[3 * f];
        if gn[0] * (sn[0] as f64) + gn[1] * (sn[1] as f64) + gn[2] * (sn[2] as f64) < 0.0 {
            m2.triangles[f] = [t[0], t[2], t[1]];
        }
    }
    let nf = m2.n_faces();
    (m2, WedgeAttrs { normal: normals, material: vec![0; nf], materials: mats(1), ..Default::default() })
}

#[test]
fn cube_hard_normals_stay_discontinuous_at_edges_smooth_on_faces() {
    let (m, w) = hard_cube(6);
    assert_eq!(m.n_faces(), 6 * 72);
    let o = decimate_attrs(&m, &w, &dp(40), &AttrDecimateParams::default()).unwrap();
    assert!(o.mesh.n_faces() <= 120, "faces {}", o.mesh.n_faces());
    for f in 0..o.mesh.n_faces() {
        let gn = o.mesh.face_normal(f);
        for c in 0..3 {
            let n = o.attrs.normal[3 * f + c];
            let d = gn[0] * n[0] as f64 + gn[1] * n[1] as f64 + gn[2] * n[2] as f64;
            assert!(d > 0.999, "face {f} corner {c}: stored normal {n:?} vs geometric {gn:?}");
        }
    }
    // the 12 cube edges are still seams
    assert!(o.report.seam_edges_out >= 12, "{}", o.report.seam_edges_out);
}

#[test]
fn tables_are_3_x_n_faces_and_valid_after_decimation() {
    let (m, w) = plane_with_seam(10);
    let o = decimate_attrs(&m, &w, &dp(40), &AttrDecimateParams::default()).unwrap();
    assert_eq!(o.attrs.uv0.len(), 3 * o.mesh.n_faces());
    assert_eq!(o.attrs.material.len(), o.mesh.n_faces());
    o.attrs.validate(o.mesh.n_faces()).unwrap();
}

#[test]
fn empty_tables_equal_plain_decimation_bit_for_bit() {
    let m = fymesher_core::primitives::icosphere(1.0, 3);
    let p = dp(200);
    let (a, sa, _) = try_decimate_detailed(&m, &p).unwrap();
    let o = decimate_attrs(&m, &WedgeAttrs::default(), &p, &AttrDecimateParams::default()).unwrap();
    assert_eq!(a.triangles, o.mesh.triangles);
    assert_eq!(a.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>(), o.mesh.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>());
    assert_eq!(sa.collapses, o.stats.collapses);
}

#[test]
fn deterministic_across_thread_counts() {
    let (m, w) = cylinder(24, 12);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let o = decimate_attrs(&m, &w, &dp(80), &AttrDecimateParams::default()).unwrap();
            (
                o.mesh.triangles.clone(),
                o.mesh.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>(),
                o.attrs.uv0.iter().map(|u| u.map(f32::to_bits)).collect::<Vec<_>>(),
                o.attrs.material.clone(),
            )
        })
    };
    assert_eq!(run(1), run(16));
}

#[test]
fn stall_recovery_is_refused_with_attributes() {
    let (m, w) = plane_with_seam(6);
    let p = DecimateParams { stall_recovery: true, ..dp(10) };
    let e = decimate_attrs(&m, &w, &p, &AttrDecimateParams::default()).err().expect("refused").to_string();
    assert!(e.contains("stall_recovery"), "{e}");
}

#[test]
fn bad_attr_params_are_rejected() {
    let (m, w) = plane_with_seam(4);
    for ap in [
        AttrDecimateParams { normal_seam_deg: 120.0, ..Default::default() },
        AttrDecimateParams { max_stretch: 0.5, ..Default::default() },
        AttrDecimateParams { curve_tol: f64::NAN, ..Default::default() },
        AttrDecimateParams { uv_eps: -1.0, ..Default::default() },
    ] {
        assert!(decimate_attrs(&m, &w, &dp(8), &ap).is_err());
    }
}

// ---- mutants the validation lane will build: each must be caught by a test above or below ----

/// The plane fixture lifted onto a paraboloid `z = 0.4 (x^2 + y^2)`: QEM now moves vertices off the kept endpoint.
fn bowl_with_seam(n: usize) -> (TriMesh, WedgeAttrs) {
    let (mut m, w) = plane_with_seam(n);
    for p in m.positions.iter_mut() {
        p[2] = 0.4 * (p[0] * p[0] + p[1] * p[1]);
    }
    (m, w)
}

fn uv_err(o: &AttrDecimateOut) -> f64 {
    let mut worst = 0f64;
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        for c in 0..3 {
            let p = o.mesh.positions[t[c] as usize];
            let right = o.attrs.material[f] == 1;
            let uv = o.attrs.uv0[3 * f + c];
            worst = worst.max((uv[0] as f64 - (p[0] + if right { 0.3 } else { 0.0 })).abs()).max((uv[1] as f64 - p[1]).abs());
        }
    }
    worst
}

fn seam_ok(o: &AttrDecimateOut) -> bool {
    let seams = seam_edges(&o.mesh, &o.attrs, &AttrDecimateParams::default());
    trace_curves(&seams).len() == 1
        && (o.report.seam_length_out - o.report.seam_length_in).abs() < 1e-3 * o.report.seam_length_in
        && seams.iter().all(|&(a, b)| (o.mesh.positions[a as usize][0] - 0.5).abs() < 1e-9 && (o.mesh.positions[b as usize][0] - 0.5).abs() < 1e-9)
}

#[test]
fn bowl_with_protection_and_updates_keeps_seam_and_uvs() {
    let (m, w) = bowl_with_seam(24);
    let o = decimate_attrs(&m, &w, &dp(m.n_faces() / 10), &AttrDecimateParams::default()).unwrap();
    assert!(seam_ok(&o) && o.report.uv_flips_out == 0, "{:?}", o.report);
    assert!(uv_err(&o) < 0.05, "uv error {}", uv_err(&o));
}

/// Mutant: seam protection off. The seam must degrade on the bowl (the guard is what keeps it).
#[test]
fn mutant_seam_protection_off_is_detected() {
    let (m, w) = bowl_with_seam(24);
    let ap = AttrDecimateParams { protect_seams: false, ..Default::default() };
    let o = decimate_attrs(&m, &w, &dp(m.n_faces() / 10), &ap).unwrap();
    assert!(!(seam_ok(&o) && o.report.uv_flips_out == 0), "unprotected seam survived: {:?}", o.report);
}

/// Mutant: wedge update skipped (the kept endpoint's value at the new position). The UV error must grow clearly.
#[test]
fn mutant_wedge_update_skipped_is_detected() {
    let (m, w) = bowl_with_seam(24);
    let good = decimate_attrs(&m, &w, &dp(m.n_faces() / 10), &AttrDecimateParams::default()).unwrap();
    let bad = decimate_attrs(&m, &w, &dp(m.n_faces() / 10), &AttrDecimateParams { update_wedges: false, ..Default::default() }).unwrap();
    assert!(uv_err(&bad) > 3.0 * uv_err(&good) && uv_err(&bad) > 1e-3, "mutant {} vs real {}", uv_err(&bad), uv_err(&good));
}

/// Mutant: flip check off. A crafted tilt (every right-side UV mirrored in u after the first collapse is impossible to
/// plant globally, so plant a UV fold): mirror the UV of one interior face region and the checked run must refuse
/// collapses (counter > 0) where the unchecked run does not.
#[test]
fn mutant_flip_check_off_is_detected() {
    let (m, mut w) = bowl_with_seam(16);
    // fold: mirror u of every 7th face's corners around its own first corner (flipped UV triangles in the input)
    for f in (0..m.n_faces()).step_by(7) {
        let u0 = w.uv0[3 * f][0];
        for c in 1..3 {
            w.uv0[3 * f + c][0] = 2.0 * u0 - w.uv0[3 * f + c][0];
        }
    }
    let on = decimate_attrs(&m, &w, &dp(m.n_faces() / 6), &AttrDecimateParams::default()).unwrap();
    let off = decimate_attrs(&m, &w, &dp(m.n_faces() / 6), &AttrDecimateParams { check_flips: false, ..Default::default() }).unwrap();
    assert!(on.report.refused_uv_flip > 0, "no flip refused with the check on");
    assert_eq!(off.report.refused_uv_flip, 0);
    assert!(on.report.uv_flips_out <= off.report.uv_flips_out, "{} vs {}", on.report.uv_flips_out, off.report.uv_flips_out);
}

/// Item 4: `Asset::content_hash` covers the wedge tables when non-empty, stays bit-identical to
/// `Surface::content_hash` when empty/absent, and clears stale wedges on `replace_surface`.
#[test]
fn asset_content_hash_covers_wedge_tables_when_non_empty() {
    use fymesher_core::asset::{Asset, Provenance, Surface};
    use std::sync::Arc;

    let (m, w) = plane_with_seam(4);
    let plain = Asset::from_mesh(m.clone(), Provenance::Synthetic);
    let empty_w = Asset::from_mesh_with_attrs(m.clone(), WedgeAttrs::default(), Provenance::Synthetic).unwrap();
    assert_eq!(plain.content_hash(), plain.surface().content_hash());
    assert_eq!(empty_w.content_hash(), plain.content_hash(), "empty wedge tables must not change hash");
    assert!(empty_w.attrs().is_none());

    let a1 = Asset::from_mesh_with_attrs(m.clone(), w.clone(), Provenance::Synthetic).unwrap();
    assert_ne!(a1.content_hash(), plain.content_hash(), "non-empty wedges must affect Asset::content_hash");
    assert_eq!(a1.surface_hash(), a1.content_hash());

    // Two assets differing ONLY in a single UV value must hash differently.
    let mut w_uv = w.clone();
    w_uv.uv0[0][0] += 1e-5;
    let a_uv = Asset::from_mesh_with_attrs(m.clone(), w_uv, Provenance::Synthetic).unwrap();
    assert_ne!(a1.content_hash(), a_uv.content_hash(), "single UV edit must change Asset::content_hash");

    // Material id and material table edits also change the hash.
    let mut w_mat = w.clone();
    w_mat.material[0] = 1 - w_mat.material[0];
    let a_mat = Asset::from_mesh_with_attrs(m.clone(), w_mat, Provenance::Synthetic).unwrap();
    assert_ne!(a1.content_hash(), a_mat.content_hash());

    let mut w_mref = w.clone();
    w_mref.materials[0].name = Some("renamed".into());
    let a_mref = Asset::from_mesh_with_attrs(m.clone(), w_mref, Provenance::Synthetic).unwrap();
    assert_ne!(a1.content_hash(), a_mref.content_hash());

    // Normals and colours change the hash too.
    let mut w_nrm = w.clone();
    w_nrm.normal = vec![[0.0, 0.0, 1.0]; 3 * m.n_faces()];
    let a_nrm1 = Asset::from_mesh_with_attrs(m.clone(), w_nrm.clone(), Provenance::Synthetic).unwrap();
    w_nrm.normal[1][0] = 0.01;
    let a_nrm2 = Asset::from_mesh_with_attrs(m.clone(), w_nrm, Provenance::Synthetic).unwrap();
    assert_ne!(a_nrm1.content_hash(), a_nrm2.content_hash());

    let mut w_col = w.clone();
    w_col.color0 = vec![[1.0, 0.5, 0.25, 1.0]; 3 * m.n_faces()];
    let a_col1 = Asset::from_mesh_with_attrs(m.clone(), w_col.clone(), Provenance::Synthetic).unwrap();
    w_col.color0[2][3] = 0.9;
    let a_col2 = Asset::from_mesh_with_attrs(m.clone(), w_col, Provenance::Synthetic).unwrap();
    assert_ne!(a_col1.content_hash(), a_col2.content_hash());

    // replace_surface drops stale wedge tables and restores the geometry-only hash.
    let mut a_rep = a1;
    a_rep.replace_surface(Surface::Tri(Arc::new(m.clone())));
    assert!(a_rep.attrs().is_none());
    assert_eq!(a_rep.content_hash(), plain.content_hash());

    // set_attrs re-attaches and updates the hash.
    a_rep.set_attrs(Some(w)).unwrap();
    assert!(a_rep.attrs().is_some());
    assert_ne!(a_rep.content_hash(), plain.content_hash());
}

/// Mutant 4 killer: disabling the stretch check must fail this test.
/// On a steep curved ridge (parabolic bump with linear planar UVs), collapsing across the slope changes
/// 3D-to-UV anisotropy. With `max_stretch = 1.05`, the stretch guard must refuse collapses and keep output
/// anisotropy bounded.
#[test]
fn mutant_stretch_check_off_is_detected() {
    let (mut m, w) = plane_with_seam(16);
    for p in m.positions.iter_mut() {
        // Steep non-isometric bump so collapsing faces across the curvature stretches the 3D->UV map.
        p[2] = 0.5 * (std::f64::consts::PI * p[0]).sin() * (std::f64::consts::PI * p[1]).sin();
    }
    let ap = AttrDecimateParams { max_stretch: 1.05, relax_to_budget: false, ..Default::default() };
    let o = decimate_attrs(&m, &w, &dp(m.n_faces() / 8), &ap).unwrap();
    assert!(o.report.refused_uv_stretch > 0, "stretch guard must refuse high-anisotropy collapses");
    assert!(o.report.stretch_p95 <= 1.06, "stretch_p95 {} exceeded max_stretch 1.05", o.report.stretch_p95);
    assert_eq!(o.report.uv_flips_out, 0);
}

/// Mutant 5 killer: disabling the material boundary check (in seam detection OR in plan()'s union-find) must fail.
/// Here UVs are CONTINUOUS at the material boundary x = 0.5 (`uv = (0.5, y)` on BOTH sides) with different slopes
/// (`u = x` in `[0, 0.5]` on material 0; `u = 0.5 + 3*(x - 0.5)` in `[0.5, 2.0]` on material 1) and no normals/colours,
/// so ONLY `material` separates the two sides at the seam vertices.
#[test]
fn mutant_material_boundary_splits_seams_and_wedges() {
    let (mut m, mut w) = bowl_with_seam(16);
    w.uv0.clear();
    for (f, t) in m.triangles.iter().enumerate() {
        let right = w.material[f] == 1;
        for &v in t {
            let p = m.positions[v as usize];
            let u = if right { 0.5 + 3.0 * (p[0] - 0.5) } else { p[0] };
            w.uv0.push([u as f32, p[1] as f32]);
        }
    }
    // Part A: with seam protection ON, the pure-material boundary at x = 0.5 must be detected and preserved.
    let seams_in = seam_edges(&m, &w, &AttrDecimateParams::default());
    assert!(!seams_in.is_empty(), "pure material boundary must be detected as a seam");
    let o_prot = decimate_attrs(&m, &w, &dp(m.n_faces() / 6), &AttrDecimateParams::default()).unwrap();
    assert!(seam_ok(&o_prot), "pure material seam degraded: {:?}", o_prot.report);

    // Part B: even with seam protection OFF, union-find in plan() must NOT join wedges across a material boundary,
    // so material-0 corners stay in u <= 0.5 and material-1 corners stay in u >= 0.5 (never pulled across the boundary).
    let o_uf = decimate_attrs(
        &m,
        &w,
        &dp(m.n_faces() / 6),
        &AttrDecimateParams { protect_seams: false, max_stretch: 10.0, ..Default::default() },
    )
    .unwrap();
    let mut crossed = 0usize;
    for (f, _t) in o_uf.mesh.triangles.iter().enumerate() {
        let right = o_uf.attrs.material[f] == 1;
        for c in 0..3 {
            let u = o_uf.attrs.uv0[3 * f + c][0];
            if (!right && u > 0.5 + 1e-4) || (right && u < 0.5 - 1e-4) {
                crossed += 1;
            }
        }
    }
    assert_eq!(crossed, 0, "union-find merged wedges across material boundary ({crossed} corners crossed u=0.5)");
    let _ = &mut m;
}

/// Regression test for BUG-1: when `update_wedges == false` and a collapse places `np` off `pos[a]` (e.g. midpoint)
/// while a seam wedge exists only on `a` (k == 0), plan() must fall back to a corner of that wedge instead of panicking.
#[test]
fn fallback_corner_does_not_panic_when_wedge_only_on_other_endpoint() {
    let (m, w) = plane_with_seam(10);
    let ap = AttrDecimateParams { protect_seams: false, update_wedges: false, ..Default::default() };
    let o = decimate_attrs(&m, &w, &dp(m.n_faces() / 4), &ap).unwrap();
    let f = o.mesh.n_faces();
    assert!(f > 0 && f < m.n_faces(), "expected 0 < Fout < {}, got {f}", m.n_faces());
    assert_eq!(o.attrs.uv0.len(), 3 * f);
    assert!(o.mesh.positions.iter().all(|p| p.iter().all(|x| x.is_finite())), "non-finite position");
    assert!(o.attrs.uv0.iter().all(|u| u.iter().all(|x| x.is_finite())), "non-finite uv");
    assert_eq!(o.attrs.material.len(), f);
    assert!(o.attrs.material.contains(&0) && o.attrs.material.contains(&1), "both charts/materials must remain: {:?}", o.attrs.material);
    let uv_area: f64 = (0..f)
        .map(|i| {
            let [a, b, c] = [0, 1, 2].map(|k| o.attrs.uv0[3 * i + k].map(|x| x as f64));
            0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
        })
        .sum();
    assert!(uv_area.is_finite() && uv_area > 0.0, "UV area must be positive, got {uv_area}");
}

/// Torus (`R = 1.0, r = 0.4`, `nu x nv` quads) with isometric-scale UVs and two curved closing seams (one major
/// circle of length 2*pi*(R+r), one minor circle of length 2*pi*r): strict pass 1 (`max_stretch=1.25`,
/// `curve_tol=0.002`) stalls well above 10 % because curved seam sagitta > 0.002 * diag and curvature raises anisotropy.
fn torus_with_seams(nu: usize, nv: usize) -> (TriMesh, WedgeAttrs) {
    let (r_maj, r_min) = (1.0f64, 0.4f64);
    let mut pos = Vec::new();
    for j in 0..nv {
        let v = std::f64::consts::TAU * j as f64 / nv as f64;
        for i in 0..nu {
            let u = std::f64::consts::TAU * i as f64 / nu as f64;
            let ring = r_maj + r_min * v.cos();
            pos.push([ring * u.cos(), ring * u.sin(), r_min * v.sin()]);
        }
    }
    let id = |i: usize, j: usize| ((j % nv) * nu + (i % nu)) as u32;
    let mut tris = Vec::new();
    let mut uvs = Vec::new();
    for j in 0..nv {
        for i in 0..nu {
            // Scale UV so u-scale ~= v-scale (aniso0 ~= 1.0 everywhere)
            let (u0, u1) = (i as f32 / nu as f32, (i + 1) as f32 / nu as f32);
            let (v0, v1) = (0.4 * j as f32 / nv as f32, 0.4 * (j + 1) as f32 / nv as f32);
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            uvs.extend([[u0, v0], [u1, v0], [u1, v1]]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            uvs.extend([[u0, v0], [u1, v1], [u0, v1]]);
        }
    }
    let nf = tris.len();
    (TriMesh::new(pos, tris), WedgeAttrs { uv0: uvs, material: vec![0; nf], materials: mats(1), ..Default::default() })
}

#[test]
fn default_staged_relaxation_reaches_10pct_budget_on_torus_with_seams() {
    let (m, w) = torus_with_seams(32, 16);
    let target = m.n_faces() / 10; // 102

    // Pass 1 only (relax_to_budget = false) stalls well above the budget and says so.
    let p1 = decimate_attrs(&m, &w, &dp(target), &AttrDecimateParams { relax_to_budget: false, ..Default::default() }).unwrap();
    assert!(p1.mesh.n_faces() > target + 50, "expected pass 1 stall well above {target}, got {}", p1.mesh.n_faces());
    assert!(!p1.report.budget_reached);
    assert!(!p1.report.relaxed);
    assert_eq!(p1.report.passes.len(), 1);
    assert!(!p1.report.budget_message.is_empty());
    assert!(p1.attrs.notes.iter().any(|n| n.contains("not reached")), "{:?}", p1.attrs.notes);

    // Default (relax_to_budget = true) reaches the budget stepwise without UV flips or seam crossings.
    let o = decimate_attrs(&m, &w, &dp(target), &AttrDecimateParams::default()).unwrap();
    assert!(o.mesh.n_faces() <= target, "expected <= {target} faces, got {}", o.mesh.n_faces());
    assert!(o.report.budget_reached);
    assert!(o.report.relaxed);
    assert!(o.report.passes.len() >= 2, "expected >= 2 passes, got {:?}", o.report.passes);
    assert!(o.report.budget_message.is_empty());
    assert_eq!(o.report.uv_flips_out, 0);
    let removed: usize = o.report.passes.iter().map(|p| p.faces_removed).sum();
    assert_eq!(removed, m.n_faces() - o.mesh.n_faces(), "pass removals must sum to total removed");
    assert!(o.report.stretch_p95.is_finite() && o.report.stretch_p95 >= 1.0);
    assert!(o.attrs.notes.iter().any(|n| n.contains("staged relaxation")), "{:?}", o.attrs.notes);
    // Seam integrity: wrap seam vertices keep exact {0, 1} (u) and {0, 0.4} (v) boundary values, never mixed across seams,
    // and both closing seam loops remain present.
    assert!(o.report.seam_edges_out >= 6, "both closing seam loops must remain (>= 6 edges), got {}", o.report.seam_edges_out);
    assert!(o.report.seam_length_out > 0.85 * o.report.seam_length_in, "seam length collapsed: {} -> {}", o.report.seam_length_in, o.report.seam_length_out);
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        for c in 0..3 {
            let p = o.mesh.positions[t[c] as usize];
            let uv = o.attrs.uv0[3 * f + c];
            assert!(uv[0] >= -1e-4 && uv[0] <= 1.0 + 1e-4 && uv[1] >= -1e-4 && uv[1] <= 0.4 + 1e-4, "uv out of chart: {uv:?}");
            if p[1].abs() < 1e-9 && p[0] > 0.0 {
                assert!(uv[0] < 1e-4 || uv[0] > 1.0 - 1e-4, "u-seam corner mixed across wrap: u={}", uv[0]);
            }
            if p[2].abs() < 1e-9 && (p[0] * p[0] + p[1] * p[1]).sqrt() > 1.0 {
                assert!(uv[1] < 1e-4 || uv[1] > 0.4 - 1e-4, "v-seam corner mixed across wrap: v={}", uv[1]);
            }
        }
    }
}

/// When locked seam junctions make a target face count impossible without crossing seams or flipping UVs,
/// default decimation stops cleanly, reports `budget_reached = false` with a plain message/note, and produces 0 flips.
#[test]
fn unreachable_budget_reports_plainly_without_flips() {
    // 8x8 plane split into a 4x4 checkerboard of 16 materials -> 25 locked seam junctions/endpoints (>= 40 faces).
    let (m, mut w) = plane_with_seam(8);
    w.materials = mats(16);
    w.material.clear();
    w.uv0.clear();
    for t in &m.triangles {
        let cx: f64 = t.iter().map(|&v| m.positions[v as usize][0]).sum::<f64>() / 3.0;
        let cy: f64 = t.iter().map(|&v| m.positions[v as usize][1]).sum::<f64>() / 3.0;
        let ix = ((cx * 4.0).floor() as usize).min(3);
        let iy = ((cy * 4.0).floor() as usize).min(3);
        let mid = (iy * 4 + ix) as u32;
        w.material.push(mid);
        for &v in t {
            let p = m.positions[v as usize];
            w.uv0.push([(p[0] + ix as f64 * 0.1) as f32, (p[1] + iy as f64 * 0.1) as f32]);
        }
    }
    let o = decimate_attrs(&m, &w, &dp(4), &AttrDecimateParams::default()).unwrap();
    assert!(o.mesh.n_faces() > 4);
    assert!(!o.report.budget_reached);
    assert!(!o.report.budget_message.is_empty());
    assert!(o.report.budget_message.contains("not reached"), "{}", o.report.budget_message);
    assert!(o.attrs.notes.iter().any(|n| n.contains("not reached")), "{:?}", o.attrs.notes);
    assert_eq!(o.report.uv_flips_out, 0);
}

#[test]
fn relaxation_params_are_bounded_and_parsed_from_json() {
    let (m, w) = plane_with_seam(4);
    for ap in [
        AttrDecimateParams { max_stretch: 101.0, ..Default::default() },
        AttrDecimateParams { curve_tol: 1.5, ..Default::default() },
        AttrDecimateParams { relax_max_stretch: 0.5, ..Default::default() },
        AttrDecimateParams { relax_max_stretch: 101.0, ..Default::default() },
        AttrDecimateParams { relax_max_stretch: f64::NAN, ..Default::default() },
        AttrDecimateParams { relax_curve_tol: -0.01, ..Default::default() },
        AttrDecimateParams { relax_curve_tol: 1.5, ..Default::default() },
    ] {
        assert!(decimate_attrs(&m, &w, &dp(8), &ap).is_err(), "expected bound error for {ap:?}");
    }
    let v = serde_json::json!({
        "target_faces": 100,
        "attributes": {
            "max_stretch": 1.5,
            "curve_tol": 0.003,
            "relax_to_budget": true,
            "relax_max_stretch": 4.0,
            "relax_curve_tol": 0.02
        }
    });
    let (dp_out, ap_out) = decimate_params_from_json(&v).unwrap();
    assert_eq!(dp_out.target_faces, 100);
    assert!(ap_out.relax_to_budget);
    assert_eq!(ap_out.relax_max_stretch, 4.0);
    assert_eq!(ap_out.relax_curve_tol, 0.02);
    let stages = ap_out.relax_stages(ap_out.curve_tol);
    assert_eq!(stages, vec![(2.0, 0.005), (4.0, 0.015), (4.0, 0.02)]);
    let no_relax = AttrDecimateParams { relax_to_budget: false, ..ap_out };
    assert!(no_relax.relax_stages(0.003).is_empty());
}

/// FYM-STR2 (AUD2 survivor D5, decimate.rs staged attribute cap): in a non-final stage, once a stretch / curve_tol
/// refusal happened, a collapse whose geometric error exceeds the STAGE tolerance (`max(curve_tol, 0.002) x diag`) is
/// deferred to the next stage. On the seamed torus (32 x 16, target 102) the strict pass therefore stops at 694 faces
/// (main ce2d1b0c: passes 1024 -> 694 -> 318 -> 112 -> 102); with the cap at 10x the stage tolerance it runs on to 324
/// (measured with the AUD2 mutant applied, FYM-STR2 lease 1). The final budget is reached either way.
#[test]
fn str2_stage_error_cap_defers_collapses_above_the_stage_tolerance() {
    let (m, w) = torus_with_seams(32, 16);
    let target = m.n_faces() / 10;
    let o = decimate_attrs(&m, &w, &dp(target), &AttrDecimateParams::default()).unwrap();
    assert!(o.mesh.n_faces() <= target && o.report.budget_reached, "{:?}", o.report.passes);
    let p1 = &o.report.passes[0];
    assert_eq!((p1.pass, p1.faces_in), (1, 1024), "{p1:?}");
    assert!(p1.refused_uv_stretch > 0, "the strict pass refuses stretch (the cap applies only after a refusal): {p1:?}");
    assert!(p1.faces_out >= 600, "the strict stage deferred collapses above its tolerance: pass 1 ended at {} faces", p1.faces_out);
    assert!(o.report.passes.len() >= 3, "the deferred collapses run in the relaxed stages: {:?}", o.report.passes);
}
