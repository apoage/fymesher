//! FYM-X3b: attribute-preserving decimation with `seam_mode = free`: seams stay welded in 3D, no protected curves,
//! seam vertices keep their place against off-seam neighbours (Hoppe 1996 discontinuity curves), two junctions joined
//! by a seam edge never merge, a wedge value that would flip a UV triangle falls back to an end point's value, UV
//! stretch above `max_stretch` is priced. Synthetic meshes only.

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

fn free() -> AttrDecimateParams {
    AttrDecimateParams { seam_mode: SeamMode::Free, ..Default::default() }
}

fn slide() -> AttrDecimateParams {
    AttrDecimateParams { seam_mode: SeamMode::Slide, ..Default::default() }
}

/// Bumpy height field of `n` x `n` quads over [0, 1]^2 cut into square charts of `b` x `b` quads. Every chart is its
/// own UV island in an atlas; with `twist` the islands are rotated by (chart index x 90 deg) and every third one is
/// mirrored, so neighbouring islands disagree in orientation.
fn charts(n: usize, b: usize, twist: bool, amp: f64) -> (TriMesh, WedgeAttrs) {
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let (x, y) = (i as f64 / n as f64, j as f64 / n as f64);
            let z = amp * (std::f64::consts::TAU * 1.5 * x).sin() * (std::f64::consts::TAU * 1.2 * y).cos();
            pos.push([x, y, z]);
        }
    }
    let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let nc = n.div_ceil(b);
    let cell = 1.0 / nc as f64;
    let uv = |i: usize, j: usize, ci: usize, cj: usize| -> [f32; 2] {
        // local chart coordinates in [0, 1]
        let (mut s, mut t) = ((i - ci * b) as f64 / b as f64, (j - cj * b) as f64 / b as f64);
        let k = ci + nc * cj;
        if twist {
            for _ in 0..(k % 4) {
                (s, t) = (1.0 - t, s);
            }
            if k.is_multiple_of(3) {
                s = 1.0 - s;
            }
        }
        let (ox, oy) = (ci as f64 * cell, cj as f64 * cell);
        [(ox + (0.1 + 0.8 * s) * cell) as f32, (oy + (0.1 + 0.8 * t) * cell) as f32]
    };
    let mut tris = Vec::new();
    let mut uvs = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let (ci, cj) = (i / b, j / b);
            let q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
            for t in [[0, 1, 2], [0, 2, 3]] {
                tris.push(t.map(|k| id(q[k].0, q[k].1)));
                uvs.extend(t.map(|k| uv(q[k].0, q[k].1, ci, cj)));
            }
        }
    }
    let nf = tris.len();
    (TriMesh::new(pos, tris), WedgeAttrs { uv0: uvs, material: vec![0; nf], materials: mats(1), ..Default::default() })
}

/// Number of wedges (corner groups joined across a shared edge with equal UV) per vertex of an output.
fn wedges_per_vertex(m: &TriMesh, w: &WedgeAttrs) -> Vec<usize> {
    let mut vf: Vec<Vec<usize>> = vec![Vec::new(); m.n_verts()];
    for (f, t) in m.triangles.iter().enumerate() {
        for &v in t {
            vf[v as usize].push(f);
        }
    }
    let mut out = vec![0; m.n_verts()];
    for (v, fs) in vf.iter().enumerate() {
        let n = fs.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                i = p[i];
            }
            i
        }
        let corner = |f: usize| 3 * f + m.triangles[f].iter().position(|&x| x == v as u32).unwrap();
        for i in 0..n {
            for j in (i + 1)..n {
                let (ti, tj) = (m.triangles[fs[i]], m.triangles[fs[j]]);
                let adj = ti.iter().any(|&x| x != v as u32 && tj.contains(&x));
                let (a, b) = (w.uv0[corner(fs[i])], w.uv0[corner(fs[j])]);
                if adj && (a[0] - b[0]).abs() <= 1e-5 && (a[1] - b[1]).abs() <= 1e-5 {
                    let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                    if ri != rj {
                        parent[ri.max(rj)] = ri.min(rj);
                    }
                }
            }
        }
        out[v] = (0..n).filter(|&i| find(&mut parent, i) == i).count();
    }
    out
}

fn assert_welded_and_unflipped(o: &AttrDecimateOut, what: &str) {
    assert_eq!(o.report.uv_flips_out, 0, "{what}: UV flips");
    assert_eq!(o.report.opened_seams, 0, "{what}: opened seams");
    assert_eq!(o.report.boundary_loops_out, o.report.boundary_loops_in, "{what}: boundary loops");
    assert_eq!(o.report.seam_edges_shared_out, o.report.seam_edges_out, "{what}: every seam edge keeps two faces");
}

#[test]
fn free_parses_and_reports_its_mode() {
    let (_, ap) = decimate_params_from_json(&serde_json::json!({"target_faces": 10, "attributes": {"seam_mode": "free"}})).unwrap();
    assert_eq!(ap.seam_mode, SeamMode::Free);
    assert_eq!(ap.effective_uv_weight(), 10.0, "free keeps the texture quadric of slide");
    assert!(ap.relax_stages(0.01).is_empty(), "free is one pass");
    let e = decimate_params_from_json(&serde_json::json!({"target_faces": 10, "attributes": {"seam_mode": "loose"}})).unwrap_err();
    assert!(e.to_string().contains("\"free\""), "{e}");
    let (m, w) = charts(8, 2, false, 0.05);
    let o = decimate_attrs(&m, &w, &dp(60), &free()).unwrap();
    assert_eq!(o.report.seam_mode, "free");
    assert_eq!(o.report.seam_curves, 0, "free traces no protected curves");
    assert_eq!(o.report.locked_junctions, 0);
}

#[test]
fn free_reaches_a_budget_that_the_junction_locks_of_slide_cannot() {
    // 16 x 16 quads in 64 charts of 2 x 2: 81 chart corners are junctions; slide keeps them all, free does not
    let (m, w) = charts(16, 2, false, 0.05);
    let f = decimate_attrs(&m, &w, &dp(120), &free()).unwrap();
    assert!(f.mesh.n_faces() <= 120, "free stops at {} > 120: {}", f.mesh.n_faces(), f.report.budget_message);
    assert!(f.report.budget_reached);
    assert_welded_and_unflipped(&f, "free 16x16/2");
    // pushed to the floor: free goes far below the junction floor of slide
    let s = decimate_attrs(&m, &w, &dp(4), &slide()).unwrap();
    let f = decimate_attrs(&m, &w, &dp(4), &free()).unwrap();
    assert_welded_and_unflipped(&f, "free 16x16/2 floor");
    assert!(2 * f.mesh.n_faces() < s.mesh.n_faces(), "free floor {} vs slide floor {}", f.mesh.n_faces(), s.mesh.n_faces());
}

#[test]
fn free_keeps_every_output_seam_vertex_on_an_input_seam_vertex_position() {
    let (m, w) = charts(16, 4, false, 0.15);
    let kin = wedges_per_vertex(&m, &w);
    let seam_pos: Vec<[f64; 3]> = (0..m.n_verts()).filter(|&v| kin[v] >= 2).map(|v| m.positions[v]).collect();
    let o = decimate_attrs(&m, &w, &dp(150), &free()).unwrap();
    assert!(o.report.budget_reached, "{}", o.report.budget_message);
    assert_welded_and_unflipped(&o, "free 16x16/4");
    let kout = wedges_per_vertex(&o.mesh, &o.attrs);
    let mut moved = 0;
    let mut seams_out = 0;
    for v in 0..o.mesh.n_verts() {
        if kout[v] >= 2 {
            seams_out += 1;
            let p = o.mesh.positions[v];
            if !seam_pos.iter().any(|q| q.iter().zip(p.iter()).all(|(x, y)| x.to_bits() == y.to_bits())) {
                moved += 1;
            }
        }
    }
    assert!(seams_out > 10, "the output keeps seams ({seams_out})");
    assert_eq!(moved, 0, "{moved} of {seams_out} output seam vertices left the input seam positions");
}

#[test]
fn free_refuse_rule_never_merges_two_junctions_joined_by_a_seam_edge() {
    // 64 charts of 2 x 2 quads pushed to the floor: junction-junction seam collapses are popped
    let (m, w) = charts(16, 2, false, 0.05);
    let refuse = AttrDecimateParams { junction_rule: JunctionRule::Refuse, ..free() };
    let o = decimate_attrs(&m, &w, &dp(4), &refuse).unwrap();
    assert_welded_and_unflipped(&o, "refuse floor");
    assert!(o.report.refused_junction > 0, "the junction-junction collapses were tried and refused");
    assert_eq!(o.report.junction_merges, 0, "refuse never merges two junctions");
    let kout = wedges_per_vertex(&o.mesh, &o.attrs);
    assert!(kout.iter().filter(|&&k| k >= 3).count() > 0, "junctions survive at the floor");
}

#[test]
fn free_never_flips_a_uv_triangle_and_falls_back_to_end_point_values() {
    // twisted / mirrored islands on a bumpy field, decimated hard
    let mut fallbacks = 0;
    for (n, b, target) in [(16, 2, 90), (20, 4, 80), (24, 3, 120)] {
        let (m, w) = charts(n, b, true, 0.2);
        let o = decimate_attrs(&m, &w, &dp(target), &free()).unwrap();
        assert_welded_and_unflipped(&o, &format!("twisted {n}/{b}"));
        // independent flip count against the input UV orientation of each surviving face
        let keep: Vec<usize> = (0..m.n_faces()).filter(|&f| o.detail.face_alive[f]).collect();
        for (k, &f) in keep.iter().enumerate() {
            let area = |u: [[f32; 2]; 3]| (u[1][0] - u[0][0]) as f64 * (u[2][1] - u[0][1]) as f64 - (u[1][1] - u[0][1]) as f64 * (u[2][0] - u[0][0]) as f64;
            let ai = area([w.uv0[3 * f], w.uv0[3 * f + 1], w.uv0[3 * f + 2]]);
            let ao = area([o.attrs.uv0[3 * k], o.attrs.uv0[3 * k + 1], o.attrs.uv0[3 * k + 2]]);
            assert!(ai * ao > 0.0, "twisted {n}/{b}: face {f} flipped or collapsed in UV ({ai} -> {ao})");
        }
        fallbacks += o.report.flip_fallbacks;
    }
    assert!(fallbacks > 0, "the flip fallback was used on the twisted fixtures");
}

#[test]
fn free_prices_stretch_instead_of_refusing_it() {
    let (m, w) = charts(16, 2, true, 0.2);
    let tight = AttrDecimateParams { max_stretch: 1.0, relax_max_stretch: 1.0, ..free() };
    let o = decimate_attrs(&m, &w, &dp(100), &tight).unwrap();
    assert_welded_and_unflipped(&o, "tight stretch");
    assert!(o.report.stretch_priced > 0, "collapses over the soft cap were priced and done");
    let s = AttrDecimateParams { max_stretch: 1.0, relax_max_stretch: 1.0, ..slide() };
    let os = decimate_attrs(&m, &w, &dp(100), &s).unwrap();
    assert_eq!(os.report.stretch_priced, 0, "slide never prices");
}

#[test]
fn other_modes_do_not_report_the_free_counters() {
    let (m, w) = charts(8, 2, true, 0.1);
    for ap in [AttrDecimateParams::default(), slide(), AttrDecimateParams { protect_seams: false, ..slide() }] {
        let o = decimate_attrs(&m, &w, &dp(40), &ap).unwrap();
        let js = serde_json::to_string(&o.report).unwrap();
        for k in ["refused_junction", "junction_merges", "refused_seam_place", "flip_fallbacks", "stretch_priced"] {
            assert!(!js.contains(k), "{k} in a {} report", o.report.seam_mode);
        }
    }
}

#[test]
fn free_prices_junction_merges_by_default_and_goes_lower_than_refuse() {
    let (m, w) = charts(16, 2, false, 0.05);
    let p = decimate_attrs(&m, &w, &dp(4), &free()).unwrap();
    let r = decimate_attrs(&m, &w, &dp(4), &AttrDecimateParams { junction_rule: JunctionRule::Refuse, ..free() }).unwrap();
    assert_welded_and_unflipped(&p, "price floor");
    assert_welded_and_unflipped(&r, "refuse floor");
    assert!(p.report.junction_merges > 0 && p.report.refused_junction == 0, "{:?}", p.report);
    assert!(p.mesh.n_faces() < r.mesh.n_faces(), "price floor {} vs refuse floor {}", p.mesh.n_faces(), r.mesh.n_faces());
    // a 120-face budget is reached with the price, and the merges happen late (only when cheaper ones are gone)
    let q = decimate_attrs(&m, &w, &dp(120), &free()).unwrap();
    assert!(q.report.budget_reached);
    assert!(q.report.junction_merges <= p.report.junction_merges);
}

#[test]
fn free_study_keys_parse_and_bad_values_are_refused() {
    let (_, ap) = decimate_params_from_json(&serde_json::json!({"target_faces": 10, "attributes": {"seam_mode": "free", "junction_rule": "refuse", "seam_place": false}})).unwrap();
    assert_eq!(ap.junction_rule, JunctionRule::Refuse);
    assert!(!ap.seam_place);
    let e = decimate_params_from_json(&serde_json::json!({"target_faces": 10, "attributes": {"junction_rule": "lock"}})).unwrap_err();
    assert!(e.to_string().contains("junction_rule"), "{e}");
    let e = decimate_params_from_json(&serde_json::json!({"target_faces": 10, "attributes": {"seam_place": 1}})).unwrap_err();
    assert!(e.to_string().contains("seam_place"), "{e}");
}
