//! FYM-A5: attribute-preserving decimation with `seam_mode = slide` (seam vertices slide along their seam, junctions
//! stay, texture quadric in the cost, one pass). Synthetic meshes only; oracles are geometric / analytic textures.

use fymesher_core::attrs::decimate::*;
use fymesher_core::attrs::{MatRef, WedgeAttrs};
use fymesher_core::decimate::DecimateParams;
use fymesher_core::mesh::TriMesh;

fn mats(n: usize) -> Vec<MatRef> {
    (0..n).map(|i| MatRef { name: Some(format!("m{i}")), base_color: None }).collect()
}

fn dp(target: usize) -> DecimateParams {
    DecimateParams { target_faces: target, ..Default::default() }
}

fn slide() -> AttrDecimateParams {
    AttrDecimateParams { seam_mode: SeamMode::Slide, ..Default::default() }
}

/// Radius profile of the bulged cylinder (the seam is a curve in 3D, so sliding is not trivially exact).
fn radius(z: f64) -> f64 {
    1.0 + 0.3 * (std::f64::consts::PI * z / 2.0).sin()
}

/// Bulged cylinder (height 2) of `nu` x `nv` quads; vertices shared around the wrap; UV u = j / nu, the last column
/// uses u = 1, so the closing seam at angle 0 carries u = 0 on one side and u = 1 on the other; v = z / 2.
fn cylinder(nu: usize, nv: usize) -> (TriMesh, WedgeAttrs) {
    let mut pos = Vec::new();
    for k in 0..=nv {
        let z = 2.0 * k as f64 / nv as f64;
        for j in 0..nu {
            let a = std::f64::consts::TAU * j as f64 / nu as f64;
            pos.push([radius(z) * a.cos(), radius(z) * a.sin(), z]);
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

/// Stripe texture across the seam direction (depends on v only).
fn stripes(uv: [f64; 2]) -> f64 {
    (std::f64::consts::TAU * 3.0 * uv[1]).sin()
}

/// For every output seam edge: the two faces' UVs at both ends (side 0, side 1).
/// One seam edge: its two 3D ends and the two sides' UVs at those ends.
type SeamSide = ([f64; 3], [f64; 3], [[f64; 2]; 2], [[f64; 2]; 2]);

fn seam_sides(o: &AttrDecimateOut) -> Vec<SeamSide> {
    let seams = seam_edges(&o.mesh, &o.attrs, &AttrDecimateParams::default());
    let mut out = Vec::new();
    for &(a, b) in &seams {
        let fs: Vec<usize> = (0..o.mesh.n_faces()).filter(|&f| o.mesh.triangles[f].contains(&a) && o.mesh.triangles[f].contains(&b)).collect();
        assert_eq!(fs.len(), 2, "seam edge ({a},{b}) must be shared by two faces");
        let uv = |f: usize, v: u32| {
            let s = o.mesh.triangles[f].iter().position(|&x| x == v).unwrap();
            let u = o.attrs.uv0[3 * f + s];
            [u[0] as f64, u[1] as f64]
        };
        out.push((
            o.mesh.positions[a as usize],
            o.mesh.positions[b as usize],
            [uv(fs[0], a), uv(fs[0], b)],
            [uv(fs[1], a), uv(fs[1], b)],
        ));
    }
    out
}

#[test]
fn slide_keeps_both_uv_images_of_the_seam_consistent() {
    let (m, w) = cylinder(32, 24);
    let o = decimate_attrs(&m, &w, &dp(m.n_faces() / 4), &slide()).unwrap();
    assert!(o.mesh.n_faces() <= m.n_faces() / 4, "budget: {} faces", o.mesh.n_faces());
    assert_eq!(o.report.uv_flips_out, 0);
    assert_eq!(o.report.opened_seams, 0, "{:?}", o.report);
    let sides = seam_sides(&o);
    assert!(!sides.is_empty());
    // the seam really slid: some output seam vertex is not at an input vertex position
    let input: std::collections::HashSet<[u64; 3]> = m.positions.iter().map(|p| p.map(f64::to_bits)).collect();
    let moved = sides.iter().flat_map(|s| [s.0, s.1]).filter(|p| !input.contains(&p.map(f64::to_bits))).count();
    assert!(moved > 0, "no seam vertex slid to a new point");
    for (pa, pb, s0, s1) in sides {
        for i in 1..10 {
            let t = i as f64 / 10.0;
            let l = |x: [f64; 2], y: [f64; 2]| [x[0] + (y[0] - x[0]) * t, x[1] + (y[1] - x[1]) * t];
            let (u0, u1) = (l(s0[0], s0[1]), l(s1[0], s1[1]));
            // the two UV images sample the same texel row: no cross-seam bleed
            assert!((stripes(u0) - stripes(u1)).abs() < 1e-4, "sides disagree at t={t}: {u0:?} vs {u1:?}");
            assert!(((u0[0] - u1[0]).abs() - 1.0).abs() < 1e-5, "sides are u = 0 and u = 1: {u0:?} {u1:?}");
            // and the texture stays where it was on the surface (v = z / 2), within the seam tolerances
            let z = pa[2] + (pb[2] - pa[2]) * t;
            assert!((u0[1] - z / 2.0).abs() < 0.02, "texture moved along the seam: v {} vs z/2 {}", u0[1], z / 2.0);
        }
    }
}

/// `n x n` grid on `[0,1]^2` lifted onto a bowl; UV islands: right half (x + 0.3, y); left half split at y = 0.5:
/// bottom (x, y), top (x, y + 0.2). Seams: x = 0.5 (full height) and y = 0.5 (left half): a junction at (0.5, 0.5).
fn bowl_with_junction(n: usize) -> (TriMesh, WedgeAttrs) {
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let (x, y) = (i as f64 / n as f64, j as f64 / n as f64);
            pos.push([x, y, 0.4 * (x * x + y * y)]);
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
    let mut w = WedgeAttrs { materials: mats(1), ..Default::default() };
    for t in &m.triangles {
        let cx: f64 = t.iter().map(|&v| m.positions[v as usize][0]).sum::<f64>() / 3.0;
        let cy: f64 = t.iter().map(|&v| m.positions[v as usize][1]).sum::<f64>() / 3.0;
        for &v in t {
            let p = m.positions[v as usize];
            let uv = if cx > 0.5 {
                [p[0] + 0.3, p[1]]
            } else if cy > 0.5 {
                [p[0], p[1] + 0.2]
            } else {
                [p[0], p[1]]
            };
            w.uv0.push([uv[0] as f32, uv[1] as f32]);
        }
        w.material.push(0);
    }
    (m, w)
}

#[test]
fn texture_weights_select_from_seam_density_and_preserve_open_parts_on_request() {
    let (_, auto) = decimate_params_from_json(&serde_json::json!({
        "target_faces": 80, "attributes": {"seam_mode": "slide", "texture_weights": true}
    }))
    .unwrap();
    let (m, mut w) = cylinder(8, 8);
    w.normal = m.triangles.iter().flatten().map(|&v| {
        let [x, y, z] = m.positions[v as usize];
        [(x / radius(z)) as f32, (y / radius(z)) as f32, 0.0]
    }).collect();
    let sparse = decimate_attrs(&m, &w, &dp(80), &auto).unwrap();
    assert!(sparse.stats.crease_edges > 0);
    assert_eq!(sparse.report.normal_weight, 0.03);
    assert_eq!(decimate_attrs(&m, &w, &dp(80), &slide()).unwrap().report.normal_weight, 0.0);
    for (f, uv) in w.uv0.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        for p in uv {
            p[0] += (f / 6) as f32;
        }
    }
    let dense = decimate_attrs(&m, &w, &dp(80), &auto).unwrap();
    assert_eq!(dense.report.normal_weight, 0.0);
    assert_eq!(dense.stats.crease_edges, 0);

    let (_, keep) = decimate_params_from_json(&serde_json::json!({
        "target_faces": 1, "attributes": {"seam_mode": "free", "keep_parts": true}
    }))
    .unwrap();
    let m = TriMesh::new(
        vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [2., 0., 0.], [3., 0., 0.], [2., 1., 0.]],
        vec![[0, 1, 2], [3, 4, 5]],
    );
    let w = WedgeAttrs { uv0: [[0., 0.], [1., 0.], [0., 1.]].repeat(2), ..Default::default() };
    assert_eq!(decimate_attrs(&m, &w, &dp(1), &keep).unwrap().mesh.n_faces(), 2);
    let free = AttrDecimateParams { seam_mode: SeamMode::Free, ..Default::default() };
    assert_eq!(decimate_attrs(&m, &w, &dp(1), &free).unwrap().mesh.n_faces(), 1);
}

#[test]
fn textured_reconsiders_a_slide_at_the_chart_floor_even_when_it_hits_target() {
    let (m, mut w) = bowl_with_junction(16);
    for (f, uv) in w.uv0.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let tile = (f / 2 % 16) / 4 + 4 * (f / 32 / 4);
        for p in uv {
            p[0] += 2.0 * tile as f32;
        }
    }
    let floor = decimate_attrs(&m, &w, &dp(4), &slide()).unwrap().mesh.n_faces();
    let (_, preset) = decimate_params_from_json(&serde_json::json!({
        "target_faces": floor, "attributes": {"textured": true}
    })).unwrap();
    let first = decimate_attrs(&m, &w, &dp(floor), &slide()).unwrap();
    assert!(first.report.budget_reached);
    let picked = decimate_attrs(&m, &w, &dp(floor), &preset).unwrap();
    assert_eq!(picked.report.slide_retry_faces, Some(floor));
    assert!(picked.report.budget_reached);
    assert_eq!(picked.report.uv_flips_out + picked.report.opened_seams, 0);
    w.uv0.clear();
    assert!(decimate_attrs(&m, &w, &dp(floor), &preset).err().unwrap().to_string().contains("texture coordinates"));
}

#[test]
fn slide_retry_reallocates_the_stalled_face_count_without_claiming_the_budget() {
    let (m, mut w) = bowl_with_junction(16);
    // Split the grid into 4x4 charts: a single T junction alone need not stall.
    for (f, uv) in w.uv0.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let tile = (f / 2 % 16) / 4 + 4 * (f / 32 / 4);
        for p in uv {
            p[0] += 2.0 * tile as f32;
        }
    }
    let (params, retry) = decimate_params_from_json(&serde_json::json!({
        "target_faces": 4, "attributes": {"seam_mode": "slide", "slide_retry": true}
    }))
    .unwrap();
    let stalled = decimate_attrs(&m, &w, &params, &slide()).unwrap();
    let count = stalled.mesh.n_faces();
    assert!(count > params.target_faces + 1 && count < m.n_faces());
    let out = decimate_attrs(&m, &w, &params, &retry).unwrap();
    let free = AttrDecimateParams { seam_mode: SeamMode::Free, ..Default::default() };
    let expected = decimate_attrs(&m, &w, &DecimateParams { target_faces: count, ..params.clone() }, &free).unwrap();
    assert_ne!(out.mesh.positions, stalled.mesh.positions);
    assert_eq!(out.mesh.positions, expected.mesh.positions);
    assert_eq!(out.attrs.uv0, expected.attrs.uv0);
    assert_eq!(out.stats.target_faces, Some(4));
    assert_eq!(out.stats.budget_reached, Some(false));
    assert_eq!(out.report.slide_retry_faces, Some(count));
    assert_eq!(out.report.stopped, "slide_retry");
    assert!(!out.report.budget_reached);
    assert_eq!(out.report.uv_flips_out, 0);
    assert_eq!(out.report.opened_seams, 0);
    let easy = dp(m.n_faces() / 2);
    let plain = decimate_attrs(&m, &w, &easy, &slide()).unwrap();
    assert!(plain.report.budget_reached);
    assert_eq!(plain.mesh.positions, decimate_attrs(&m, &w, &easy, &retry).unwrap().mesh.positions);
}

#[test]
fn slide_keeps_the_junction_in_place_and_in_uv() {
    let (m, w) = bowl_with_junction(16);
    let o = decimate_attrs(&m, &w, &dp(m.n_faces() / 6), &slide()).unwrap();
    assert_eq!(o.report.uv_flips_out, 0);
    assert_eq!(o.report.opened_seams, 0);
    let j = [0.5, 0.5, 0.4 * 0.5];
    let jv = o.mesh.positions.iter().position(|p| p.map(f64::to_bits) == j.map(f64::to_bits)).expect("junction vertex kept at its exact position");
    let allowed = [[0.5f32, 0.5], [0.5, 0.7], [0.8, 0.5]];
    let mut seen = std::collections::BTreeSet::new();
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        if let Some(s) = t.iter().position(|&x| x as usize == jv) {
            let uv = o.attrs.uv0[3 * f + s];
            let k = allowed.iter().position(|a| (a[0] - uv[0]).abs() < 1e-6 && (a[1] - uv[1]).abs() < 1e-6);
            seen.insert(k.unwrap_or_else(|| panic!("junction UV moved: {uv:?}")));
        }
    }
    assert_eq!(seen.len(), 3, "all three UV islands still meet at the junction");
    // every output UV matches its island's analytic map (the texture did not move on the surface)
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        for c in 0..3 {
            let p = o.mesh.positions[t[c] as usize];
            let uv = o.attrs.uv0[3 * f + c];
            let ok = [[p[0] + 0.3, p[1]], [p[0], p[1] + 0.2], [p[0], p[1]]]
                .iter()
                .any(|e| (e[0] - uv[0] as f64).abs() < 1e-2 && (e[1] - uv[1] as f64).abs() < 1e-2);
            assert!(ok, "face {f} corner {c}: uv {uv:?} not on any island map at {p:?}");
        }
    }
}

#[test]
fn slide_no_flips_and_no_opened_seams_on_the_fixtures() {
    for (m, w) in [cylinder(24, 16), bowl_with_junction(20)] {
        for div in [4, 10] {
            let o = decimate_attrs(&m, &w, &dp(m.n_faces() / div), &slide()).unwrap();
            assert_eq!(o.report.uv_flips_out, 0, "1/{div}: {:?}", o.report);
            assert_eq!(o.report.opened_seams, 0, "1/{div}: {:?}", o.report);
            assert_eq!(o.report.seam_edges_shared_out, o.report.seam_edges_out);
            assert_eq!(o.report.boundary_loops_out, o.report.boundary_loops_in);
            assert_eq!(o.report.seam_mode, "slide");
            assert_eq!(o.report.passes.len(), 1, "slide runs ONE pass");
        }
    }
}

#[test]
fn slide_is_deterministic_across_thread_counts() {
    let (m, w) = cylinder(24, 12);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let o = decimate_attrs(&m, &w, &dp(80), &slide()).unwrap();
            (
                o.mesh.triangles.clone(),
                o.mesh.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>(),
                o.attrs.uv0.iter().map(|u| u.map(f32::to_bits)).collect::<Vec<_>>(),
            )
        })
    };
    assert_eq!(run(1), run(16));
}

#[test]
fn default_mode_is_locked_without_texture_term() {
    let d = AttrDecimateParams::default();
    assert_eq!(d.seam_mode, SeamMode::Locked);
    assert_eq!(d.effective_uv_weight(), 0.0);
    assert_eq!(slide().effective_uv_weight(), 10.0);
    // an explicit "locked" is the default, bit for bit
    let (m, w) = cylinder(16, 8);
    let (dpa, apa) = decimate_params_from_json(&serde_json::json!({"target_faces": 60})).unwrap();
    let (dpb, apb) = decimate_params_from_json(&serde_json::json!({"target_faces": 60, "attributes": {"seam_mode": "locked"}})).unwrap();
    let (a, b) = (decimate_attrs(&m, &w, &dpa, &apa).unwrap(), decimate_attrs(&m, &w, &dpb, &apb).unwrap());
    assert_eq!(a.mesh.triangles, b.mesh.triangles);
    assert_eq!(a.attrs.uv0, b.attrs.uv0);
    assert_eq!(a.report.seam_mode, "locked");
}

#[test]
fn slide_params_parse_and_bad_values_are_refused() {
    let (_, ap) = decimate_params_from_json(&serde_json::json!({"target_faces": 10, "attributes": {"seam_mode": "slide", "uv_weight": 2.0, "seam_uv_tol": 0.002, "slide_curve_tol": 0.02, "seam_weight": 0.5}})).unwrap();
    assert_eq!(ap.seam_mode, SeamMode::Slide);
    assert_eq!(ap.uv_weight, Some(2.0));
    for bad in [
        serde_json::json!({"seam_mode": "melt"}),
        serde_json::json!({"seam_mode": 1}),
        serde_json::json!({"uv_weight": -1.0}),
        serde_json::json!({"seam_uv_tol": 2.0}),
        serde_json::json!({"slide_curve_tol": -0.1}),
        serde_json::json!({"seam_weight": f64::MAX}),
    ] {
        let e = decimate_params_from_json(&serde_json::json!({"target_faces": 10, "attributes": bad})).err();
        assert!(e.is_some(), "accepted {bad}");
    }
}

#[test]
fn locked_reports_the_crack_counters_too() {
    let (m, w) = cylinder(16, 8);
    let o = decimate_attrs(&m, &w, &dp(60), &AttrDecimateParams::default()).unwrap();
    assert_eq!(o.report.opened_seams, 0);
    assert_eq!(o.report.seam_edges_shared_in, o.report.seam_edges_in);
    assert_eq!(o.report.boundary_loops_in, 2, "the cylinder's two rims");
}

#[test]
fn slide_allows_1ulp_within_uv_eps_along_same_chart_side() {
    let (m, mut w) = cylinder(24, 16);
    for f in 0..m.n_faces() {
        w.uv0[3 * f][0] += 1e-7 * ((f % 3) as f32);
    }
    let o = decimate_attrs(&m, &w, &dp(m.n_faces() / 4), &slide()).unwrap();
    assert_eq!(o.report.uv_flips_out, 0);
    assert_eq!(o.report.opened_seams, 0);
    let sides = seam_sides(&o);
    let input: std::collections::HashSet<[u64; 3]> = m.positions.iter().map(|p| p.map(f64::to_bits)).collect();
    let moved = sides.iter().flat_map(|s| [s.0, s.1]).filter(|p| !input.contains(&p.map(f64::to_bits))).count();
    assert!(moved > 0, "1-ULP jitter within uv_eps must not freeze slidable seam vertices");
}

#[test]
fn slide_keeps_boundary_and_unreadable_seam_vertices_fixed() {
    let n = 6usize;
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            pos.push([i as f64 / n as f64, j as f64 / n as f64, 0.0]);
        }
    }
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let mut tris = Vec::new();
    let mut uv0 = Vec::new();
    for j in 0..n {
        for i in 0..n {
            // Each grid cell (i, j) has T_lower = [BL, BR, TR] and T_upper = [BL, TR, TL].
            // Along the right side (i == 3) at seam vertices id(3, 2) and id(3, 3), step the UV in two 8e-5 hops
            // across the 3 incident right-side triangles (each internal edge <= uv_eps = 1e-4, total 1.6e-4 > uv_eps),
            // so enable_slide marks both adjacent interior seam vertices fixed while neither is a curve endpoint/junction.
            let cell_tris = [[id(i, j), id(i + 1, j), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i, j + 1)]];
            for (tk, t) in cell_tris.into_iter().enumerate() {
                tris.push(t);
                for &v in &t {
                    let p = pos[v as usize];
                    let mut u = if i >= 3 { p[0] + 0.3 } else { p[0] };
                    if i == 3 && (v == id(3, 2) || v == id(3, 3)) {
                        let hop = if (v == id(3, 2) && j == 1) || (v == id(3, 3) && j == 2) {
                            0.0
                        } else if tk == 0 {
                            8e-5
                        } else {
                            1.6e-4
                        };
                        u += hop;
                    }
                    uv0.push([u as f32, p[1] as f32]);
                }
            }
        }
    }
    let nf = tris.len();
    let m = TriMesh::new(pos, tris);
    let w = WedgeAttrs { uv0, material: vec![0; nf], materials: mats(1), ..Default::default() };
    let fixed_a = m.positions[id(3, 2) as usize].map(f64::to_bits);
    let fixed_b = m.positions[id(3, 3) as usize].map(f64::to_bits);
    let ap = AttrDecimateParams { seam_mode: SeamMode::Slide, uv_eps: 1e-4, uv_weight: Some(0.0), ..Default::default() };
    let o = decimate_attrs(&m, &w, &dp(6), &ap).unwrap();
    let out_pos: std::collections::HashSet<[u64; 3]> = o.mesh.positions.iter().map(|p| p.map(f64::to_bits)).collect();
    assert!(out_pos.contains(&fixed_a), "fixed seam vertex id(3,2) was moved or collapsed away");
    assert!(out_pos.contains(&fixed_b), "fixed seam vertex id(3,3) was moved or collapsed away");
}

#[test]
fn slide_texture_quadric_protects_planar_uv_feature() {
    let n = 10usize;
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            pos.push([i as f64 / n as f64, j as f64 / n as f64, 0.0]);
        }
    }
    let u_exact = |x: f64| if x <= 0.5 { 0.1 * x } else { 0.05 + 1.9 * (x - 0.5) };
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let mut tris = Vec::new();
    let mut uv0 = Vec::new();
    for j in 0..n {
        for i in 0..n {
            for t in [[id(i, j), id(i + 1, j), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i, j + 1)]] {
                tris.push(t);
                for &v in &t {
                    let p = pos[v as usize];
                    uv0.push([u_exact(p[0]) as f32, p[1] as f32]);
                }
            }
        }
    }
    let nf = tris.len();
    let m = TriMesh::new(pos, tris);
    let w = WedgeAttrs { uv0, material: vec![0; nf], materials: mats(1), ..Default::default() };
    let o = decimate_attrs(&m, &w, &dp(60), &slide()).unwrap();
    assert!(o.mesh.n_faces() <= 60);
    let mut max_centroid_uv_err = 0.0f64;
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        let cx = t.iter().map(|&v| o.mesh.positions[v as usize][0]).sum::<f64>() / 3.0;
        let cu = (0..3).map(|c| o.attrs.uv0[3 * f + c][0] as f64).sum::<f64>() / 3.0;
        max_centroid_uv_err = max_centroid_uv_err.max((cu - u_exact(cx)).abs());
    }
    assert!(
        max_centroid_uv_err < 1e-3,
        "5-D texture quadric failed to preserve planar UV density crease: max_centroid_uv_err={max_centroid_uv_err}"
    );
}

#[test]
fn slide_hard_caps_and_closed_loop_floor_refuse_excessive_seam_drift() {
    let n = 16usize;
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            pos.push([i as f64 / n as f64, j as f64 / n as f64, 0.0]);
        }
    }
    let u_curve = |x: f64, y: f64| x + 0.12 * (std::f64::consts::PI * y).sin();
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let mut tris = Vec::new();
    let mut uv0 = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let right = i >= n / 2;
            for t in [[id(i, j), id(i + 1, j), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i, j + 1)]] {
                tris.push(t);
                for &v in &t {
                    let p = pos[v as usize];
                    let off = if right { 0.4 } else { 0.0 };
                    uv0.push([(u_curve(p[0], p[1]) + off) as f32, p[1] as f32]);
                }
            }
        }
    }
    let nf = tris.len();
    let m = TriMesh::new(pos, tris);
    let w = WedgeAttrs { uv0, material: vec![0; nf], materials: mats(1), ..Default::default() };
    let cap_u = 0.012;
    let ap = AttrDecimateParams {
        seam_mode: SeamMode::Slide,
        uv_weight: Some(0.0),
        seam_penalty: 0.0,
        seam_uv_tol: 0.004,
        seam_uv_cap: cap_u,
        ..Default::default()
    };
    let o = decimate_attrs(&m, &w, &dp(16), &ap).unwrap();
    let segs: Vec<([f64; 2], [f64; 2])> = seam_sides(&o)
        .into_iter()
        .map(|(_, _, s0, s1)| if s0[0][0] < 0.8 { (s0[0], s0[1]) } else { (s1[0], s1[1]) })
        .collect();
    assert!(segs.len() >= 3, "UV hard cap allowed curved UV seam to collapse to {} segments", segs.len());
    let dist_seg2 = |p: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        let ab = [b[0] - a[0], b[1] - a[1]];
        let l2 = ab[0] * ab[0] + ab[1] * ab[1];
        let t = if l2 <= 0.0 { 0.0 } else { (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / l2).clamp(0.0, 1.0) };
        ((a[0] + t * ab[0] - p[0]).powi(2) + (a[1] + t * ab[1] - p[1]).powi(2)).sqrt()
    };
    let mut max_du = 0.0f64;
    for j in 0..=n {
        let y = j as f64 / n as f64;
        let orig = [u_curve(0.5, y), y];
        let d = segs.iter().map(|&(a, b)| dist_seg2(orig, a, b)).fold(f64::INFINITY, f64::min);
        max_du = max_du.max(d);
    }
    assert!(max_du <= cap_u + 1e-4, "UV seam drifted {max_du} beyond hard cap {cap_u}");
}

#[test]
fn opened_seams_counter_detects_new_boundary_split() {
    // Two tilted quads (1 boundary loop each) bridged at pinch vertices 2 and 4 by a tiny flat triangle [2, 4, 8].
    // Input has 1 connected boundary component; collapsing the tiny bridge deletes [2, 4, 8], splitting into 2 loops.
    let pos = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.25],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.25],
        [1.02, 1.0, 0.0],
        [2.02, 0.0, 0.25],
        [2.02, 1.0, 0.0],
        [1.02, 0.0, 0.25],
        [1.01, 1.005, 0.0],
    ];
    let tris = vec![[0, 1, 2], [0, 2, 3], [4, 7, 6], [7, 5, 6], [2, 4, 8]];
    let uv0: Vec<[f32; 2]> = tris
        .iter()
        .flat_map(|t| t.map(|v| [pos[v as usize][0] as f32, pos[v as usize][1] as f32]))
        .collect();
    let m = TriMesh::new(pos, tris);
    let w = WedgeAttrs { uv0, material: vec![0; 5], materials: mats(1), ..Default::default() };
    let o = decimate_attrs(&m, &w, &dp(4), &slide()).unwrap();
    assert_eq!(o.mesh.n_faces(), 4);
    assert_eq!(o.report.boundary_loops_in, 1);
    assert_eq!(o.report.boundary_loops_out, 2);
    assert_eq!(o.report.opened_seams, 1);
}

#[test]
fn slide_refuses_moving_junction_even_when_qem_prefers_it() {
    // 4x4 grid with a 3-chart UV T-junction at id(2, 2) = (0.5, 0.5, 0.05) and a nearby interior seam neighbour
    // id(2, 1) = (0.5, 0.49, 0.048) (id 7 < id 12). Without junction locking, collapsing (7, 12) minimizes 3D QEM at
    // an interior segment point 0 < t < 1, sliding the junction off (0.5, 0.5, 0.05) and corrupting the third chart.
    let xs: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
    let ys: [f64; 5] = [0.0, 0.49, 0.5, 0.75, 1.0];
    let mut pos: Vec<[f64; 3]> = Vec::new();
    for (j, &y) in ys.iter().enumerate() {
        for (i, &x) in xs.iter().enumerate() {
            let z = if i == 2 && j == 2 {
                0.05
            } else if i == 2 && j == 1 {
                0.048
            } else {
                let (dx, dy) = (x - 0.5, y - 0.5);
                0.03 * (1.0 - (dx * dx + dy * dy))
            };
            pos.push([x, y, z]);
        }
    }
    let id = |i: usize, j: usize| (j * 5 + i) as u32;
    let mut tris = Vec::new();
    let mut uv0 = Vec::new();
    for j in 0..4 {
        for i in 0..4 {
            let off = if i >= 2 {
                [0.3, 0.0]
            } else if j >= 2 {
                [0.0, 0.2]
            } else {
                [0.0, 0.0]
            };
            for t in [[id(i, j), id(i + 1, j), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i, j + 1)]] {
                tris.push(t);
                for &v in &t {
                    let p = pos[v as usize];
                    uv0.push([(p[0] + off[0]) as f32, (p[1] + off[1]) as f32]);
                }
            }
        }
    }
    let nf = tris.len();
    let m = TriMesh::new(pos, tris);
    let w = WedgeAttrs { uv0, material: vec![0; nf], materials: mats(1), ..Default::default() };
    let junc = [0.5f64, 0.5, 0.05];
    let ap = AttrDecimateParams { seam_mode: SeamMode::Slide, uv_weight: Some(0.0), ..Default::default() };
    let o = decimate_attrs(&m, &w, &dp(16), &ap).unwrap();
    let jv = o
        .mesh
        .positions
        .iter()
        .position(|p| p.map(f64::to_bits) == junc.map(f64::to_bits))
        .expect("3-chart seam junction moved off its exact 3D position");
    let allowed = [[0.5f32, 0.5], [0.5, 0.7], [0.8, 0.5]];
    let mut seen = std::collections::BTreeSet::new();
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        if let Some(s) = t.iter().position(|&x| x as usize == jv) {
            let uv = o.attrs.uv0[3 * f + s];
            let k = allowed
                .iter()
                .position(|a| (a[0] - uv[0]).abs() < 1e-6 && (a[1] - uv[1]).abs() < 1e-6)
                .unwrap_or_else(|| panic!("junction UV moved to {uv:?}"));
            seen.insert(k);
        }
    }
    assert_eq!(seen.len(), 3, "all three UV charts must still meet at the fixed junction");
}
