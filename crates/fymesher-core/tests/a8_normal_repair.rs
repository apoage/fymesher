//! FYM-A8: `attributes.normal_fix: "repair"` does the collapse that FYM-A6 refuses when only a carried normal objects,
//! and re-derives the offending corners' normal wedges from the output geometry (angle-weighted). Invariants: no
//! corner ends opposed to its face that was not opposed in the input (`out <= in`), no UV flip, no opened seam; a
//! corner of another wedge (a hard edge) keeps its carried normal.

use fymesher_core::attrs::decimate::*;

#[path = "a6_decimate_normals.rs"]
#[allow(dead_code)]
mod fixture;

fn ap_for(fix: &str, mode: &str, target: usize) -> (fymesher_core::decimate::DecimateParams, AttrDecimateParams) {
    decimate_params_from_json(&serde_json::json!({
        "target_faces": target,
        "attributes": { "seam_mode": mode, "normal_fix": fix }
    }))
    .unwrap()
}

#[test]
fn knob_parses_and_report_names_the_mode() {
    let (_, ap) = ap_for("repair", "locked", 10);
    assert_eq!((ap.check_normals, ap.normal_fix, ap.normal_fix_str()), (true, NormalFix::Repair, "repair"));
    let (_, ap) = ap_for("refuse", "locked", 10);
    assert_eq!((ap.check_normals, ap.normal_fix, ap.normal_fix_str()), (true, NormalFix::Refuse, "refuse"));
    let (_, ap) = ap_for("off", "locked", 10);
    assert_eq!((ap.check_normals, ap.normal_fix_str()), (false, "off"));
    let e = decimate_params_from_json(&serde_json::json!({ "target_faces": 10, "attributes": { "normal_fix": "fix" } }))
        .expect_err("bad value");
    assert!(e.to_string().contains("normal_fix must be"), "{e}");
    let (m, w) = fixture::torus(8, 16, 1.0, 0.2);
    let (dp, ap) = ap_for("repair", "slide", 100);
    let o = decimate_attrs(&m, &w, &dp, &ap).unwrap();
    assert_eq!(o.report.normal_fix, "repair");
}

/// Thin tori (the class of the Lantern's thin bars): repair reaches at least as far as refuse, on some cell strictly
/// further, with 0 opposed corners, 0 UV flips, 0 opened seams; the report counts the repairs.
#[test]
fn thin_torus_repair_collapses_what_refuse_refuses_without_opposed_corners() {
    let mut more = 0;
    let mut repaired_total = 0;
    for mode in ["locked", "slide"] {
        for (nu, nv, r) in [(16, 64, 0.05), (12, 64, 0.04), (16, 48, 0.08)] {
            let (m, w) = fixture::torus(nu, nv, 1.0, r);
            for frac in [0.25, 0.10, 0.04] {
                let target = ((m.n_faces() as f64) * frac) as usize;
                let (dp, ap) = ap_for("refuse", mode, target);
                let rf = decimate_attrs(&m, &w, &dp, &ap).unwrap();
                let (dp, ap) = ap_for("repair", mode, target);
                let rp = decimate_attrs(&m, &w, &dp, &ap).unwrap();
                let tag = format!("{mode} torus({nu},{nv},{r}) {frac}: refuse {} faces ({} refused) / repair {} faces ({} refused, {} repaired)",
                    rf.mesh.n_faces(), rf.report.refused_normal_flip, rp.mesh.n_faces(), rp.report.refused_normal_flip, rp.report.normals_repaired);
                eprintln!("{tag}");
                assert_eq!(fixture::opposed_corners(&rp.mesh, &rp.attrs), 0, "{tag}");
                assert_eq!(rp.report.normals_opposed_out, 0, "{tag}");
                assert_eq!(rp.report.uv_flips_out, 0, "{tag}");
                assert_eq!(rp.report.opened_seams, 0, "{tag}");
                assert_eq!(rf.report.normals_repaired, 0, "refuse never repairs: {tag}");
                assert!(rp.mesh.n_faces() <= rf.mesh.n_faces() || rp.report.budget_reached, "{tag}");
                assert!(rp.report.refused_normal_flip <= rf.report.refused_normal_flip, "{tag}");
                assert_eq!(rp.report.normals_repaired > 0, rp.report.normal_repair_collapses > 0, "{tag}");
                if rp.mesh.n_faces() < rf.mesh.n_faces() {
                    more += 1;
                }
                repaired_total += rp.report.normals_repaired;
                for n in &rp.attrs.normal {
                    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    assert!((l - 1.0).abs() < 1e-4, "unit normals: {tag}");
                }
            }
        }
    }
    assert!(repaired_total > 0, "the fixture must exercise the repair");
    assert!(more > 0, "repair must reach further than refuse on some stalled cell");
}

/// The A6 tilted fan: the collapse refused in `refuse` goes through in `repair`; the offending corner (vertex 2 of
/// face 0, its own wedge: 45 deg from its neighbour) takes the new face normal, the neighbour corner of the other
/// wedge (face 3 at vertex 2) keeps its carried normal (a hard edge stays split).
#[test]
fn tilted_fan_repair_rederives_the_offending_wedge_only() {
    for swap_ab in [false, true] {
        let (m, w, dp) = fixture_fan(swap_ab);
        let ap = AttrDecimateParams { protect_seams: false, normal_fix: NormalFix::Repair, rederive_normals: false, ..Default::default() };
        let o = decimate_attrs(&m, &w, &dp, &ap).unwrap();
        assert_eq!(o.mesh.n_faces(), 2, "repair collapses (swap_ab={swap_ab})");
        assert_eq!(fixture::opposed_corners(&o.mesh, &o.attrs), 0, "swap_ab={swap_ab}");
        assert_eq!(o.report.refused_normal_flip, 0, "swap_ab={swap_ab}");
        assert!(o.report.normals_repaired >= 1 && o.report.normal_repair_collapses == 1, "swap_ab={swap_ab}");
        let mut seen = 0;
        for (f, t) in o.mesh.triangles.iter().enumerate() {
            let [p0, p1, p2] = t.map(|v| o.mesh.positions[v as usize]);
            let (u, v) = ([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]]);
            let g = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            let lg = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            for k in 0..3 {
                if o.mesh.positions[t[k] as usize] != [0.0, 0.0, 100.0] {
                    continue;
                }
                let n = o.attrs.normal[3 * f + k].map(f64::from);
                if n == [0.0, 0.0, 1.0] {
                    seen |= 1; // the other wedge (face 3) kept its carried normal
                } else {
                    let d = (n[0] * g[0] + n[1] * g[1] + n[2] * g[2]) / lg;
                    assert!(d > 1.0 - 1e-6, "re-derived corner = its face's normal (single-face wedge): {n:?} vs {g:?}");
                    seen |= 2;
                }
            }
        }
        assert_eq!(seen, 3, "swap_ab={swap_ab}");
    }
}

fn fixture_fan(swap_ab: bool) -> (fymesher_core::mesh::TriMesh, fymesher_core::attrs::WedgeAttrs, fymesher_core::decimate::DecimateParams) {
    fixture::tilted_fan(101.5, swap_ab)
}

/// Subdivided unit cube, vertices shared across sides (so a corner vertex has faces of 3 sides), flat-shaded: every
/// corner normal = its side's normal (hard edges between sides).
fn flat_cube(n: usize) -> (fymesher_core::mesh::TriMesh, fymesher_core::attrs::WedgeAttrs) {
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut ids = std::collections::HashMap::new();
    let mut id = |p: [f64; 3], pos: &mut Vec<[f64; 3]>| {
        let k = p.map(|x| (x * 1e6).round() as i64);
        *ids.entry(k).or_insert_with(|| {
            pos.push(p);
            (pos.len() - 1) as u32
        })
    };
    let mut tris = Vec::new();
    let mut w = fymesher_core::attrs::WedgeAttrs::default();
    for axis in 0..3 {
        for side in [0.0f64, 1.0] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut nrm = [0.0f32; 3];
            nrm[axis] = if side > 0.5 { 1.0 } else { -1.0 };
            let pt = |i: usize, j: usize| {
                let mut p = [0.0; 3];
                p[axis] = side;
                p[u] = i as f64 / n as f64;
                p[v] = j as f64 / n as f64;
                p
            };
            for i in 0..n {
                for j in 0..n {
                    let q = [pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)].map(|p| id(p, &mut pos));
                    // winding: outward for side 1 ((u, v) right-handed with axis), flipped for side 0
                    let ts = if side > 0.5 { [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] } else { [[q[0], q[2], q[1]], [q[0], q[3], q[2]]] };
                    for t in ts {
                        tris.push(t);
                        w.normal.extend([nrm; 3]);
                    }
                }
            }
        }
    }
    (fymesher_core::mesh::TriMesh::new(pos, tris), w)
}

fn corner_dev_deg(m: &fymesher_core::mesh::TriMesh, w: &fymesher_core::attrs::WedgeAttrs) -> Vec<f64> {
    let mut out = Vec::new();
    for (f, t) in m.triangles.iter().enumerate() {
        let [p0, p1, p2] = t.map(|v| m.positions[v as usize]);
        let (u, v) = ([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]]);
        let g = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let lg = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        for k in 0..3 {
            let n = w.normal[3 * f + k].map(f64::from);
            let ln = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let c = ((n[0] * g[0] + n[1] * g[1] + n[2] * g[2]) / (ln * lg)).clamp(-1.0, 1.0);
            out.push(c.acos().to_degrees());
        }
    }
    out
}

#[test]
fn normals_knob_parses() {
    let (_, ap) = decimate_params_from_json(&serde_json::json!({ "target_faces": 10, "attributes": { "normals": "rederive" } })).unwrap();
    assert!(ap.rederive_normals);
    let (_, ap) = decimate_params_from_json(&serde_json::json!({ "target_faces": 10, "attributes": { "normals": "carry" } })).unwrap();
    assert!(!ap.rederive_normals);
    let (_, ap) = decimate_params_from_json(&serde_json::json!({ "target_faces": 10 })).unwrap();
    assert!(!ap.rederive_normals, "default is carry (FYM-A8v / FYM-OQ-19)");
    assert_eq!(ap.normals_crease_deg, 30.0);
    let (_, ap) = decimate_params_from_json(&serde_json::json!({ "target_faces": 10, "attributes": { "normals_crease_deg": 60.0 } })).unwrap();
    assert_eq!(ap.normals_crease_deg, 60.0);
    assert!(decimate_params_from_json(&serde_json::json!({ "target_faces": 10, "attributes": { "normals_crease_deg": 181.0 } })).is_err());
    let e = decimate_params_from_json(&serde_json::json!({ "target_faces": 10, "attributes": { "normals": "x" } })).expect_err("bad");
    assert!(e.to_string().contains("attributes.normals must be"), "{e}");
}

/// Hard edges stay split: on a flat-shaded cube every re-derived corner normal is its side's normal (a single wedge
/// across the 90-degree edges would tilt the edge corners by up to 55 degrees). Also with SMOOTH carried normals on
/// the cube (one wedge per vertex by the carried normals alone): the geometric split (`normals_crease_deg`) keeps the
/// sides flat.
#[test]
fn rederive_keeps_hard_edges_on_a_flat_cube() {
    let (m, w) = flat_cube(6);
    for mode in ["locked", "slide"] {
        let (dp, ap) = decimate_params_from_json(&serde_json::json!({
            "target_faces": m.n_faces() / 3, "attributes": { "seam_mode": mode, "normals": "rederive" }
        }))
        .unwrap();
        let o = decimate_attrs(&m, &w, &dp, &ap).unwrap();
        assert!(o.mesh.n_faces() < m.n_faces());
        assert_eq!(o.report.normals, "rederive");
        let dev = corner_dev_deg(&o.mesh, &o.attrs);
        let worst = dev.iter().cloned().fold(0.0, f64::max);
        assert!(worst < 0.01, "{mode}: worst corner-vs-face deviation {worst} deg");
        // smooth carried normals (each vertex: the normalised sum of its sides' normals): only the geometry splits
        let mut ws = w.clone();
        for (f, t) in m.triangles.iter().enumerate() {
            for k in 0..3 {
                let p = m.positions[t[k] as usize];
                let s: [f64; 3] = p.map(|x| if x < 1e-9 { -1.0 } else if x > 1.0 - 1e-9 { 1.0 } else { 0.0 });
                let l = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                ws.normal[3 * f + k] = s.map(|x| (x / l) as f32);
            }
        }
        let (n3, _) = rederive_normals(&m, &ws.normal, 90.0, 30.0);
        let w3 = fymesher_core::attrs::WedgeAttrs { normal: n3, ..Default::default() };
        let worst3 = corner_dev_deg(&m, &w3).iter().cloned().fold(0.0, f64::max);
        assert!(worst3 < 0.01, "geometric split: worst {worst3} deg");
        // direct call on the input: a no-op up to rounding
        let (n2, changed) = rederive_normals(&m, &w.normal, 10.0, 30.0);
        assert_eq!(changed, 0);
        assert_eq!(n2.len(), w.normal.len());
    }
}

/// Thin torus at 4 %: carried smooth normals drift from the coarse faces; re-derived ones follow the output geometry
/// (mean corner-vs-face deviation drops), with 0 opposed corners and the same faces / UVs (normals only change).
#[test]
fn rederive_follows_the_output_geometry_on_a_thin_torus() {
    let (m, w) = fixture::torus(16, 64, 1.0, 0.05);
    for mode in ["locked", "slide"] {
        let target = m.n_faces() / 25;
        let run = |normals: &str| {
            let (dp, ap) = decimate_params_from_json(&serde_json::json!({
                "target_faces": target, "attributes": { "seam_mode": mode, "normal_fix": "repair", "normals": normals }
            }))
            .unwrap();
            decimate_attrs(&m, &w, &dp, &ap).unwrap()
        };
        let (c, r) = (run("carry"), run("rederive"));
        assert_eq!(c.mesh.triangles, r.mesh.triangles, "{mode}: same geometry");
        assert_eq!(c.attrs.uv0, r.attrs.uv0, "{mode}: same UVs");
        let mean = |d: Vec<f64>| d.iter().sum::<f64>() / d.len() as f64;
        let (dc, dr) = (mean(corner_dev_deg(&c.mesh, &c.attrs)), mean(corner_dev_deg(&r.mesh, &r.attrs)));
        eprintln!("{mode}: faces {} mean corner-vs-face deviation carry {dc:.2} rederive {dr:.2} deg, changed {}", r.mesh.n_faces(), r.report.normals_rederived);
        assert!(dr < dc, "{mode}: {dr} vs {dc}");
        assert!(r.report.normals_rederived > 0 && c.report.normals_rederived == 0);
        assert_eq!(fixture::opposed_corners(&r.mesh, &r.attrs), 0);
        assert_eq!(r.report.normals_opposed_out, 0);
        for n in &r.attrs.normal {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((l - 1.0).abs() < 1e-4, "{mode}: rederive must emit unit-length normals, got len={l}");
        }
    }
}

fn v_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn v_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn v_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn v_unit(a: [f64; 3]) -> [f64; 3] {
    let l = v_dot(a, a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}
fn deg_between(a: [f64; 3], b: [f64; 3]) -> f64 {
    let (la, lb) = (v_dot(a, a).sqrt(), v_dot(b, b).sqrt());
    (v_dot(a, b) / (la * lb)).clamp(-1.0, 1.0).acos().to_degrees()
}

/// FYM-A8v Defect 1 regression test: `report.normal_crease_edges_out` and `report.seam_edges_out` must be computed
/// AFTER `rederive_normals` updates `out.normal`, matching `seam_edges_split(&o.mesh, &o.attrs, &ap)`.
#[test]
fn rederive_updates_report_normal_crease_and_seam_counts() {
    let (m, mut ws) = flat_cube(4);
    for (f, t) in m.triangles.iter().enumerate() {
        for k in 0..3 {
            let p = m.positions[t[k] as usize];
            let s: [f64; 3] = p.map(|x| if x < 1e-9 { -1.0 } else if x > 1.0 - 1e-9 { 1.0 } else { 0.0 });
            ws.normal[3 * f + k] = v_unit(s).map(|x| x as f32);
        }
    }
    let (dp, ap) = decimate_params_from_json(&serde_json::json!({
        "target_faces": m.n_faces() / 2,
        "attributes": { "normals": "rederive" }
    }))
    .unwrap();
    let o = decimate_attrs(&m, &ws, &dp, &ap).unwrap();
    assert_eq!(o.report.normal_crease_edges_in, 0);
    let (hard, creases) = seam_edges_split(&o.mesh, &o.attrs, &ap);
    assert!(creases.len() >= 12, "rederive splits the 12 cube ridges: got {}", creases.len());
    assert_eq!(o.report.normal_crease_edges_out, creases.len());
    assert_eq!(o.report.seam_edges_out, hard.len() + creases.len());
}

/// Low-poly cylinder with `nsides` sides and `nrings` vertical segments: authored SMOOTH radial normals around the
/// side wall (`[cos theta, sin theta, 0]`) and hard caps (`[0, 0, +-1]`).
fn smooth_cylinder(nsides: usize, nrings: usize) -> (fymesher_core::mesh::TriMesh, fymesher_core::attrs::WedgeAttrs) {
    let mut pos = vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
    let tau = std::f64::consts::TAU;
    for r in 0..=nrings {
        let z = -1.0 + 2.0 * (r as f64 / nrings as f64);
        for i in 0..nsides {
            let a = tau * (i as f64 / nsides as f64);
            pos.push([a.cos(), a.sin(), z]);
        }
    }
    let vid = |r: usize, i: usize| (2 + r * nsides + (i % nsides)) as u32;
    let mut tris = Vec::new();
    let mut w = fymesher_core::attrs::WedgeAttrs::default();
    for r in 0..nrings {
        for i in 0..nsides {
            let q = [(r, i), (r, i + 1), (r + 1, i + 1), (r + 1, i)];
            for idx in [[0, 1, 2], [0, 2, 3]] {
                tris.push(idx.map(|k| vid(q[k].0, q[k].1)));
                for k in idx {
                    let a = tau * ((q[k].1 % nsides) as f64 / nsides as f64);
                    w.normal.push([a.cos() as f32, a.sin() as f32, 0.0]);
                }
            }
        }
    }
    for i in 0..nsides {
        tris.push([0, vid(0, i + 1), vid(0, i)]);
        w.normal.extend([[0.0, 0.0, -1.0f32]; 3]);
        tris.push([1, vid(nrings, i), vid(nrings, i + 1)]);
        w.normal.extend([[0.0, 0.0, 1.0f32]; 3]);
    }
    (fymesher_core::mesh::TriMesh::new(pos, tris), w)
}

/// Bevelled box `[-1, 1]^3` with bevel width `d` and `n x n` subdivided flat faces + `1 x n` bevel strips + 8 corner
/// triangles, carrying face-weighted normals: every corner on or bordering a flat face carries that flat face's normal,
/// so flat faces have zero shading gradient and the bevel strips smoothly transition across the 90-degree edges.
fn face_weighted_bevelled_box(n: usize, d: f64) -> (fymesher_core::mesh::TriMesh, fymesher_core::attrs::WedgeAttrs) {
    let e = 1.0 - d;
    let fw_normal = |p: [f64; 3]| -> [f32; 3] {
        let v = p.map(|x| if x > e + 1e-6 { 1.0 } else if x < -e - 1e-6 { -1.0 } else { 0.0 });
        v_unit(v).map(|x| x as f32)
    };
    let lerp = |a: [f64; 3], b: [f64; 3], t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    let quad_grid = |p00: [f64; 3], p10: [f64; 3], p01: [f64; 3], p11: [f64; 3], nx: usize, ny: usize| -> Vec<Vec<[f64; 3]>> {
        (0..=ny)
            .map(|y| {
                let ty = y as f64 / ny as f64;
                let (l, r) = (lerp(p00, p01, ty), lerp(p10, p11, ty));
                (0..=nx).map(|x| lerp(l, r, x as f64 / nx as f64)).collect()
            })
            .collect()
    };
    let ax = |k: usize, s: f64, u: f64, v: f64| {
        let mut p = [0.0; 3];
        p[k] = s;
        p[(k + 1) % 3] = u;
        p[(k + 2) % 3] = v;
        p
    };
    let mut polys = Vec::new();
    let mut tris_pts = Vec::new();
    for k in 0..3 {
        for s in [-1.0, 1.0] {
            polys.push(quad_grid(ax(k, s, -e, -e), ax(k, s, e, -e), ax(k, s, -e, e), ax(k, s, e, e), n, n));
        }
    }
    for k in 0..3 {
        let (k2, k3) = ((k + 1) % 3, (k + 2) % 3);
        for s in [-1.0, 1.0] {
            for s2 in [-1.0, 1.0] {
                let pt = |a: f64, b: f64, c: f64| {
                    let mut p = [0.0; 3];
                    p[k] = a;
                    p[k2] = b;
                    p[k3] = c;
                    p
                };
                polys.push(quad_grid(pt(s, s2 * e, -e), pt(s * e, s2, -e), pt(s, s2 * e, e), pt(s * e, s2, e), 1, n));
            }
        }
    }
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                tris_pts.push([[sx, sy * e, sz * e], [sx * e, sy, sz * e], [sx * e, sy * e, sz]]);
            }
        }
    }
    for g in &polys {
        for y in 0..g.len() - 1 {
            for x in 0..g[0].len() - 1 {
                tris_pts.push([g[y][x], g[y][x + 1], g[y + 1][x + 1]]);
                tris_pts.push([g[y][x], g[y + 1][x + 1], g[y + 1][x]]);
            }
        }
    }
    let mut ids = std::collections::HashMap::new();
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut w = fymesher_core::attrs::WedgeAttrs::default();
    for mut t in tris_pts {
        let g = v_cross(v_sub(t[1], t[0]), v_sub(t[2], t[0]));
        let c = [(t[0][0] + t[1][0] + t[2][0]) / 3.0, (t[0][1] + t[1][1] + t[2][1]) / 3.0, (t[0][2] + t[1][2] + t[2][2]) / 3.0];
        if v_dot(g, c) < 0.0 {
            t.swap(1, 2);
        }
        let tri = t.map(|p| {
            let key = p.map(|x| (x * 1e9).round() as i64);
            *ids.entry(key).or_insert_with(|| {
                pos.push(p);
                (pos.len() - 1) as u32
            })
        });
        tris.push(tri);
        for p in t {
            w.normal.push(fw_normal(p));
        }
    }
    (fymesher_core::mesh::TriMesh::new(pos, tris), w)
}

/// UV sphere (smooth geometry) with an authored hard normal crease along the equator (`z = 0`): upper hemisphere
/// normals are biased `+0.40` in `Z`, lower hemisphere `-0.40` in `Z` (~44 deg crease across smooth geometry).
fn creased_smooth_sphere(nu: usize, nv: usize) -> (fymesher_core::mesh::TriMesh, fymesher_core::attrs::WedgeAttrs) {
    let mut pos = vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
    let (pi, tau) = (std::f64::consts::PI, std::f64::consts::TAU);
    for j in 1..nv {
        let phi = -0.5 * pi + pi * (j as f64 / nv as f64);
        for i in 0..nu {
            let th = tau * (i as f64 / nu as f64);
            pos.push([phi.cos() * th.cos(), phi.cos() * th.sin(), phi.sin()]);
        }
    }
    let vid = |j: usize, i: usize| -> u32 {
        if j == 0 {
            0
        } else if j == nv {
            1
        } else {
            (2 + (j - 1) * nu + (i % nu)) as u32
        }
    };
    let auth_n = |p: [f64; 3], upper: bool| -> [f32; 3] {
        let bz = if upper { 0.40 } else { -0.40 };
        v_unit([p[0], p[1], p[2] + bz]).map(|x| x as f32)
    };
    let mut tris = Vec::new();
    let mut w = fymesher_core::attrs::WedgeAttrs::default();
    for j in 0..nv {
        let upper = j >= nv / 2;
        for i in 0..nu {
            if j == 0 {
                let t = [0, vid(1, i + 1), vid(1, i)];
                tris.push(t);
                w.normal.extend(t.map(|v| auth_n(pos[v as usize], upper)));
            } else if j == nv - 1 {
                let t = [1, vid(nv - 1, i), vid(nv - 1, i + 1)];
                tris.push(t);
                w.normal.extend(t.map(|v| auth_n(pos[v as usize], upper)));
            } else {
                let q = [vid(j, i), vid(j, i + 1), vid(j + 1, i + 1), vid(j + 1, i)];
                for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                    tris.push(t);
                    w.normal.extend(t.map(|v| auth_n(pos[v as usize], upper)));
                }
            }
        }
    }
    (fymesher_core::mesh::TriMesh::new(pos, tris), w)
}

/// FYM-A8v Step 1(c) + Step 2: test all 3 authored-shading fixtures under decimation in `carry` (default) vs
/// `rederive`:
/// 1. 24-sided smooth cylinder + hard caps (face angle 15 deg) and 6-sided smooth cylinder + hard caps (60 deg > 30);
/// 2. Face-weighted bevelled box (flat faces carry face normals across the 45-deg bevel edges);
/// 3. Smooth sphere with an authored hard normal crease along the equator (must stay split AND keep authored tilt).
#[test]
fn authored_shading_fixtures_survive_carry_and_break_under_rederive() {
    let run_mode = |m: &fymesher_core::mesh::TriMesh, w: &fymesher_core::attrs::WedgeAttrs, target: usize, normals: &str| {
        let (dp, ap) = decimate_params_from_json(&serde_json::json!({
            "target_faces": target,
            "attributes": { "normal_fix": "repair", "normals": normals }
        }))
        .unwrap();
        let o = decimate_attrs(m, w, &dp, &ap).unwrap();
        for n in &o.attrs.normal {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((l - 1.0).abs() < 1e-4, "{normals}: unit normal len={l}");
        }
        assert_eq!(fixture::opposed_corners(&o.mesh, &o.attrs), 0, "{normals}");
        o
    };

    // 1a & 1b: 24-sided (15 deg) and 6-sided (60 deg) smooth cylinders decimated along vertical rings (4 -> 1 ring)
    for (nsides, expect_rederive_facets) in [(24usize, false), (6usize, true)] {
        let (m, w) = smooth_cylinder(nsides, 4);
        let target = 4 * nsides; // 2*nsides caps + 2*nsides side strip
        let ca = run_mode(&m, &w, target, "carry");
        let re = run_mode(&m, &w, target, "rederive");
        assert!(ca.mesh.n_faces() <= target && re.mesh.n_faces() <= target);
        let max_err = |o: &AttrDecimateOut| -> f64 {
            let mut worst = 0.0f64;
            for (f, t) in o.mesh.triangles.iter().enumerate() {
                let pts = t.map(|v| o.mesh.positions[v as usize]);
                let g = v_unit(v_cross(v_sub(pts[1], pts[0]), v_sub(pts[2], pts[0])));
                let is_cap = g[2].abs() > 0.9;
                for k in 0..3 {
                    let p = pts[k];
                    let auth = if is_cap { [0.0, 0.0, g[2].signum()] } else { v_unit([p[0], p[1], 0.0]) };
                    worst = worst.max(deg_between(o.attrs.normal[3 * f + k].map(f64::from), auth));
                }
            }
            worst
        };
        let (ec, er) = (max_err(&ca), max_err(&re));
        eprintln!("cyl({nsides}): faces={} carry max_err={ec:.2} deg | rederive max_err={er:.2} deg", ca.mesh.n_faces());
        assert!(ec < 0.05, "cyl({nsides}) carry must preserve authored smooth+cap normals: {ec} deg");
        if expect_rederive_facets {
            assert!(er > 29.0, "cyl(6) rederive facets 60-deg edges (> 30): expected ~30 deg, got {er}");
        } else {
            assert!(er < 0.5, "cyl(24) 15-deg sides stay smooth under rederive: got {er}");
        }
    }

    // 2: Face-weighted bevelled box (296 -> 44 faces)
    let (m_box, w_box) = face_weighted_bevelled_box(4, 0.15);
    let e = 1.0 - 0.15;
    let ca_box = run_mode(&m_box, &w_box, 44, "carry");
    let re_box = run_mode(&m_box, &w_box, 44, "rederive");
    assert_eq!(ca_box.mesh.n_faces(), 44);
    let box_max_err = |o: &AttrDecimateOut| -> f64 {
        let mut worst = 0.0f64;
        for (f, t) in o.mesh.triangles.iter().enumerate() {
            for k in 0..3 {
                let p = o.mesh.positions[t[k] as usize];
                let auth = v_unit(p.map(|x| if x > e + 1e-6 { 1.0 } else if x < -e - 1e-6 { -1.0 } else { 0.0 }));
                worst = worst.max(deg_between(o.attrs.normal[3 * f + k].map(f64::from), auth));
            }
        }
        worst
    };
    let (ecb, erb) = (box_max_err(&ca_box), box_max_err(&re_box));
    eprintln!("fw_bevel_box: faces={} carry max_err={ecb:.2} deg | rederive max_err={erb:.2} deg", ca_box.mesh.n_faces());
    assert!(ecb < 0.05, "carry preserves face-weighted bevel normals: {ecb} deg");
    assert!(erb > 44.0, "rederive destroys face-weighted bevel normals (facets 45-deg bevels): {erb} deg");

    // 3: Smooth sphere with hard authored crease along equator (960 -> 480 faces)
    let (m_sph, w_sph) = creased_smooth_sphere(32, 16);
    let ca_sph = run_mode(&m_sph, &w_sph, 480, "carry");
    let re_sph = run_mode(&m_sph, &w_sph, 480, "rederive");
    // Must stay split along the smooth equator in BOTH modes (kills M2 `wedge join ignores normal_seam_deg` in rederive too!)
    assert!(ca_sph.report.normal_crease_edges_out >= 16, "carry keeps equator crease split: {}", ca_sph.report.normal_crease_edges_out);
    assert!(re_sph.report.normal_crease_edges_out >= 16, "rederive keeps equator crease split: {}", re_sph.report.normal_crease_edges_out);
    let sph_max_err = |o: &AttrDecimateOut| -> f64 {
        let mut worst = 0.0f64;
        for (f, t) in o.mesh.triangles.iter().enumerate() {
            let pts = t.map(|v| o.mesh.positions[v as usize]);
            let cz = (pts[0][2] + pts[1][2] + pts[2][2]) / 3.0;
            let bz = if cz >= 0.0 { 0.40 } else { -0.40 };
            for k in 0..3 {
                let p = pts[k];
                let auth = v_unit([p[0], p[1], p[2] + bz]);
                worst = worst.max(deg_between(o.attrs.normal[3 * f + k].map(f64::from), auth));
            }
        }
        worst
    };
    let (ecs, ers) = (sph_max_err(&ca_sph), sph_max_err(&re_sph));
    eprintln!("creased_sphere: faces={} carry max_err={ecs:.2} deg | rederive max_err={ers:.2} deg", ca_sph.mesh.n_faces());
    assert!(ecs < 3.5, "carry preserves authored crease normals on smooth sphere: {ecs} deg");
    assert!(ers > 18.0, "rederive overwrites authored custom normals with sphere geometry normals: {ers} deg");
}

/// FYM-A8v: `normal_creases` (`lock` / `cost`) and `normal_fix` (`refuse` / `repair`) must work together in all 4
/// combinations on one fixture (a thin flat-faceted chain-link torus with UV chart seams + normal-only creases).
#[test]
fn normal_creases_and_normal_fix_four_combinations_work_together() {
    let (nu, nv, r, islands) = (8usize, 48usize, 0.04f64, 6usize);
    let len = nv / islands;
    let id = |i: usize, j: usize| ((j % nv) * nu + (i % nu)) as u32;
    let tau = std::f64::consts::TAU;
    let mut pos = Vec::new();
    for j in 0..nv {
        for i in 0..nu {
            let (a, b) = (tau * i as f64 / nu as f64, tau * j as f64 / nv as f64);
            let c = 1.0 + r * a.cos();
            pos.push([c * b.cos(), c * b.sin(), r * a.sin()]);
        }
    }
    let mut tris = Vec::new();
    let mut w = fymesher_core::attrs::WedgeAttrs {
        materials: vec![fymesher_core::attrs::MatRef { name: Some("m".into()), base_color: None }],
        ..Default::default()
    };
    for j in 0..nv {
        for i in 0..nu {
            let a = tau * (i as f64 + 0.5) / nu as f64;
            let isl = j / len;
            for c in [[(i, j), (i, j + 1), (i + 1, j + 1)], [(i, j), (i + 1, j + 1), (i + 1, j)]] {
                tris.push(c.map(|(x, y)| id(x, y)));
                for (x, y) in c {
                    let b = tau * y as f64 / nv as f64;
                    w.uv0.push([x as f32 / nu as f32, (y - isl * len) as f32 / len as f32]);
                    w.normal.push([(a.cos() * b.cos()) as f32, (a.cos() * b.sin()) as f32, a.sin() as f32]);
                }
                w.material.push(0);
            }
        }
    }
    let m = fymesher_core::mesh::TriMesh::new(pos, tris);
    let target = m.n_faces() / 16;
    // FYM-A9 / FYM-I8: check the 4 combinations under default (`normal_weight: 0`, `stall_guard: true`), under
    // unguarded `normal_weight: 0.03` (`stall_guard: false`, the cost-model comparison FYM-A9v was written for), and
    // under guarded `normal_weight: 0.03` (`stall_guard: true`, where `lock` hits `error_bound` at 228 faces before any
    // opposed-normal collapse is attempted).
    let run4w = |creases: &str, fix: &str, nw: Option<f64>, sg: Option<bool>| {
        let mut at = serde_json::json!({ "seam_mode": "slide", "normal_creases": creases, "normal_fix": fix });
        if let Some(x) = nw {
            at["normal_weight"] = serde_json::json!(x);
        }
        let mut params = serde_json::json!({ "target_faces": target, "attributes": at });
        if let Some(g) = sg {
            params["stall_guard"] = serde_json::json!(g);
        }
        let (dp, ap) = decimate_params_from_json(&params).unwrap();
        let o = decimate_attrs(&m, &w, &dp, &ap).unwrap();
        assert_eq!(o.report.normal_creases, creases);
        assert_eq!(o.report.normal_fix, fix);
        assert_eq!(o.report.uv_flips_out, 0, "{creases}/{fix}");
        assert_eq!(o.report.opened_seams, 0, "{creases}/{fix}");
        assert!(o.report.normals_opposed_out <= o.report.normals_opposed_in, "{creases}/{fix}");
        assert_eq!(o.report.normals_opposed_out, 0, "{creases}/{fix}");
        assert_eq!(fixture::opposed_corners(&o.mesh, &o.attrs), 0, "{creases}/{fix}");
        for n in &o.attrs.normal {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((l - 1.0).abs() < 1e-4, "{creases}/{fix}: unit normal len={l}");
        }
        o
    };
    let run4 = |creases: &str, fix: &str| run4w(creases, fix, None, None);
    let lr = run4("lock", "refuse");
    let lp = run4("lock", "repair");
    let cr = run4("cost", "refuse");
    let cp = run4("cost", "repair");
    eprintln!(
        "4-comb target={target}: lock/refuse={} (refN={}) lock/repair={} (rep={}) cost/refuse={} (refN={}, along={}) cost/repair={} (rep={}, along={})",
        lr.mesh.n_faces(), lr.report.refused_normal_flip,
        lp.mesh.n_faces(), lp.report.normals_repaired,
        cr.mesh.n_faces(), cr.report.refused_normal_flip, cr.report.crease_collapses_along,
        cp.mesh.n_faces(), cp.report.normals_repaired, cp.report.crease_collapses_along,
    );
    assert_eq!(lr.report.crease_collapses_along + lr.report.crease_collapses_across, 0);
    assert_eq!(lp.report.crease_collapses_along + lp.report.crease_collapses_across, 0);
    assert!(cr.report.crease_collapses_along > 0 && cp.report.crease_collapses_along > 0);
    assert!(cr.report.locked_junctions < lr.report.locked_junctions);
    assert!(cr.report.refused_normal_flip > 0, "cost+refuse must hit opposed-normal refusals on thin chain link");
    assert_eq!(cp.report.refused_normal_flip, 0, "cost+repair repairs every opposed-normal collapse");
    assert!(cp.report.normals_repaired > 0);
    assert!(cp.mesh.n_faces() < cr.mesh.n_faces(), "cost+repair reaches fewer faces than cost+refuse");
    assert!(cp.mesh.n_faces() < lp.mesh.n_faces(), "cost+repair reaches fewer faces than lock+repair");

    // FYM-A9v unguarded (`stall_guard: false`): assert the 4-combination behavioural & cross-mode face-count guarantees
    // under opt-in `normal_weight: 0.03` without the stall guard interrupting late locked collapses.
    let lr_03 = run4w("lock", "refuse", Some(0.03), Some(false));
    let lp_03 = run4w("lock", "repair", Some(0.03), Some(false));
    let cr_03 = run4w("cost", "refuse", Some(0.03), Some(false));
    let cp_03 = run4w("cost", "repair", Some(0.03), Some(false));
    eprintln!(
        "4-comb nw=0.03 stall_guard=false: lock/refuse={} (refN={}) lock/repair={} (rep={}) cost/refuse={} (refN={}, along={}) cost/repair={} (rep={}, along={})",
        lr_03.mesh.n_faces(), lr_03.report.refused_normal_flip,
        lp_03.mesh.n_faces(), lp_03.report.normals_repaired,
        cr_03.mesh.n_faces(), cr_03.report.refused_normal_flip, cr_03.report.crease_collapses_along,
        cp_03.mesh.n_faces(), cp_03.report.normals_repaired, cp_03.report.crease_collapses_along,
    );
    for o in [&lr_03, &lp_03, &cr_03, &cp_03] {
        assert!(!o.report.stall_guard);
        assert!(o.report.stopped.is_empty());
    }
    assert_eq!(lr_03.report.crease_collapses_along + lr_03.report.crease_collapses_across, 0);
    assert_eq!(lp_03.report.crease_collapses_along + lp_03.report.crease_collapses_across, 0);
    assert!(cr_03.report.crease_collapses_along > 0 && cp_03.report.crease_collapses_along > 0);
    assert!(cr_03.report.locked_junctions < lr_03.report.locked_junctions);
    assert!(cr_03.report.refused_normal_flip > 0);
    assert_eq!(cp_03.report.refused_normal_flip, 0);
    assert!(cp_03.report.normals_repaired > 0);
    assert!(lp_03.mesh.n_faces() < lr_03.mesh.n_faces());
    assert!(cr_03.mesh.n_faces() < lr_03.mesh.n_faces());
    assert!(cp_03.mesh.n_faces() < lp_03.mesh.n_faces());

    // FYM-I8 guarded (`stall_guard: true`, the `--attributes` default): all 4 stop cleanly at `error_bound` with 0 UV
    // flips, 0 opened seams, and `normals_opposed_out <= normals_opposed_in`; `lock` stops at 228 faces before any
    // opposed-normal collapse is attempted (`lp_03_sg == lr_03_sg > lr_03`), while `cost` still collapses along creases
    // past `lock` and `cost+repair` reaches fewer faces than `cost+refuse`.
    let lr_03_sg = run4w("lock", "refuse", Some(0.03), None);
    let lp_03_sg = run4w("lock", "repair", Some(0.03), None);
    let cr_03_sg = run4w("cost", "refuse", Some(0.03), None);
    let cp_03_sg = run4w("cost", "repair", Some(0.03), None);
    eprintln!(
        "4-comb nw=0.03 stall_guard=true: lock/refuse={} ({}, refN={}) lock/repair={} ({}, rep={}) cost/refuse={} ({}, refN={}, along={}) cost/repair={} ({}, rep={}, along={})",
        lr_03_sg.mesh.n_faces(), lr_03_sg.report.stopped, lr_03_sg.report.refused_normal_flip,
        lp_03_sg.mesh.n_faces(), lp_03_sg.report.stopped, lp_03_sg.report.normals_repaired,
        cr_03_sg.mesh.n_faces(), cr_03_sg.report.stopped, cr_03_sg.report.refused_normal_flip, cr_03_sg.report.crease_collapses_along,
        cp_03_sg.mesh.n_faces(), cp_03_sg.report.stopped, cp_03_sg.report.normals_repaired, cp_03_sg.report.crease_collapses_along,
    );
    for o in [&lr_03_sg, &lp_03_sg, &cr_03_sg, &cp_03_sg] {
        assert!(o.report.stall_guard);
        assert_eq!(o.report.stopped, "error_bound");
    }
    assert_eq!(lr_03_sg.report.crease_collapses_along + lr_03_sg.report.crease_collapses_across, 0);
    assert_eq!(lp_03_sg.report.crease_collapses_along + lp_03_sg.report.crease_collapses_across, 0);
    assert_eq!(lr_03_sg.report.refused_normal_flip, 0);
    assert_eq!(lp_03_sg.report.normals_repaired, 0);
    assert_eq!(lp_03_sg.mesh.n_faces(), lr_03_sg.mesh.n_faces());
    assert!(lr_03_sg.mesh.n_faces() > lr_03.mesh.n_faces());
    assert!(cr_03_sg.report.crease_collapses_along > 0 && cp_03_sg.report.crease_collapses_along > 0);
    assert!(cr_03_sg.report.locked_junctions < lr_03_sg.report.locked_junctions);
    assert!(cr_03_sg.report.refused_normal_flip > 0);
    assert_eq!(cp_03_sg.report.refused_normal_flip, 0);
    assert!(cp_03_sg.report.normals_repaired > 0);
    assert!(cp_03_sg.mesh.n_faces() < cr_03_sg.mesh.n_faces());
    assert!(cr_03_sg.mesh.n_faces() < lr_03_sg.mesh.n_faces());
    assert!(cp_03_sg.mesh.n_faces() < lp_03_sg.mesh.n_faces());
}

/// FYM-A8v Defect 2 regression test: when a smooth wedge around `v=2` folds across a sharp (> 30 deg) rim so the whole
/// wedge spans > 180 deg, `repair_normals` sub-splits along the sharp rim and keeps the smooth (< 30 deg) outer faces
/// sharing ONE smooth normal (0-deg seam across edge `(2, 3)`), instead of updating only the offending corner.
#[test]
fn repair_subwedge_split_avoids_new_normal_seam_on_smooth_side_of_folded_rim() {
    let p0 = [0.0, 1.0, 100.5];
    let p1 = [0.0, 1.0, 101.1];
    let p2 = [0.0, 0.0, 100.0];
    let p3 = [-1.0, 0.5, 100.5];
    let p4 = [1.0, 0.5, 100.5];
    let g_old = v_unit(v_cross(v_sub(p3, p0), v_sub(p2, p0)));
    let g_new = v_unit(v_cross(v_sub(p3, p1), v_sub(p2, p1)));
    let mut e_away = v_sub(g_old, g_new);
    let d0 = v_dot(e_away, g_old);
    e_away = v_unit([e_away[0] - d0 * g_old[0], e_away[1] - d0 * g_old[1], e_away[2] - d0 * g_old[2]]);
    let n_carry = [
        (75.0f64.to_radians().cos() * g_old[0] + 75.0f64.to_radians().sin() * e_away[0]) as f32,
        (75.0f64.to_radians().cos() * g_old[1] + 75.0f64.to_radians().sin() * e_away[1]) as f32,
        (75.0f64.to_radians().cos() * g_old[2] + 75.0f64.to_radians().sin() * e_away[2]) as f32,
    ];
    // Outer neighbour f_outer2 = [2, 3, 5] shares edge (2, 3) with f0 = [0, 3, 2], with face normal = g_old (~25.5 deg
    // from g_new < 30 deg, and dot(g_old, n_carry) > 0 so f_outer2 is NOT in `bad`!).
    let p5 = [p2[0] - (p0[0] - p2[0]), p2[1] - (p0[1] - p2[1]), p2[2] - (p0[2] - p2[2])];
    // Inner folded face f_inner = [2, 5, 6] shares edge (2, 5) with f_outer2, facing ~154 deg away from g_old (> 30 deg
    // sharp rim!) so the whole 3-face smooth wedge spans > 180 deg (`min dot(nn) < 0`), while `n_inner` is 8 deg from
    // `n_carry` (< 10 deg = one wedge) with `dot(g_inner, n_inner) > 0` (0 input opposed corners).
    let u5 = v_unit(v_sub(p5, p2));
    let nc64 = n_carry.map(f64::from);
    let ncd = v_dot(nc64, u5);
    let nc_p = v_unit([nc64[0] - ncd * u5[0], nc64[1] - ncd * u5[1], nc64[2] - ncd * u5[2]]);
    let opp_raw = [-(g_new[0] + g_old[0]), -(g_new[1] + g_old[1]), -(g_new[2] + g_old[2])];
    let oppd = v_dot(opp_raw, u5);
    let opp_p = v_unit([opp_raw[0] - oppd * u5[0], opp_raw[1] - oppd * u5[1], opp_raw[2] - oppd * u5[2]]);
    let dir5 = v_unit([0.94 * opp_p[0] + 0.30 * nc_p[0], 0.94 * opp_p[1] + 0.30 * nc_p[1], 0.94 * opp_p[2] + 0.30 * nc_p[2]]);
    let cr5 = v_cross(dir5, u5);
    let r6 = [-0.90 * u5[0] + 0.436 * cr5[0], -0.90 * u5[1] + 0.436 * cr5[1], -0.90 * u5[2] + 0.436 * cr5[2]];
    let p6 = [p2[0] + r6[0], p2[1] + r6[1], p2[2] + r6[2]];
    let g5 = v_unit(v_cross(v_sub(p5, p2), v_sub(p6, p2)));
    let t8 = 8.0 / deg_between(nc64, g5);
    let n_inner = v_unit([(1.0 - t8) * nc64[0] + t8 * g5[0], (1.0 - t8) * nc64[1] + t8 * g5[1], (1.0 - t8) * nc64[2] + t8 * g5[2]]).map(|x| x as f32);

    let pos = vec![p0, p1, p2, p3, p4, p5, p6];
    let tris = vec![[0, 3, 2], [0, 1, 3], [0, 4, 1], [0, 2, 4], [2, 3, 5], [2, 5, 6]];
    let m = fymesher_core::mesh::TriMesh::new(pos, tris);
    let mut w = fymesher_core::attrs::WedgeAttrs::default();
    for (f, t) in m.triangles.iter().enumerate() {
        let pts = t.map(|v| m.positions[v as usize]);
        let gf = v_unit(v_cross(v_sub(pts[1], pts[0]), v_sub(pts[2], pts[0]))).map(|x| x as f32);
        for &vid in t {
            if vid == 2 && matches!(f, 0 | 4) {
                w.normal.push(n_carry);
            } else if vid == 2 && f == 5 {
                w.normal.push(n_inner);
            } else {
                w.normal.push(gf);
            }
        }
    }
    assert_eq!(fixture::opposed_corners(&m, &w), 0, "input has 0 opposed corners");
    use fymesher_core::decimate_controls::{DecimateControls, EdgeCost, EdgeMult};
    let mut locked = vec![true; m.n_verts()];
    locked[0] = false;
    let ctl = DecimateControls {
        version: 1,
        locked_vertices: Vec::new(),
        edge_cost: vec![
            EdgeCost(0, 2, EdgeMult(f64::INFINITY)),
            EdgeCost(0, 3, EdgeMult(f64::INFINITY)),
            EdgeCost(0, 4, EdgeMult(f64::INFINITY)),
        ],
        protected_curves: Vec::new(),
        curve_tol: None,
        ids: Default::default(),
    };
    let dp = fymesher_core::decimate::DecimateParams {
        target_faces: 4,
        max_normal_turn_deg: 85.0,
        locked: Some(locked),
        controls: Some(ctl),
        ..Default::default()
    };
    let ap = AttrDecimateParams { protect_seams: false, normal_fix: NormalFix::Repair, rederive_normals: false, ..Default::default() };
    let o = decimate_attrs(&m, &w, &dp, &ap).unwrap();
    assert_eq!(o.mesh.n_faces(), 4, "collapse (0,1) succeeds");
    assert_eq!(fixture::opposed_corners(&o.mesh, &o.attrs), 0);
    // Find the two smooth outer faces sharing edge (2, 3) (now vertices with positions p2 and p3) and assert 0-deg split at p2!
    let mut outer_n_at_p2 = Vec::new();
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        let has_p2 = t.iter().position(|&v| o.mesh.positions[v as usize] == p2);
        let has_p3 = t.iter().any(|&v| o.mesh.positions[v as usize] == p3);
        if let (Some(s2), true) = (has_p2, has_p3) {
            outer_n_at_p2.push(o.attrs.normal[3 * f + s2].map(f64::from));
        }
    }
    assert_eq!(outer_n_at_p2.len(), 2);
    let seam_deg = deg_between(outer_n_at_p2[0], outer_n_at_p2[1]);
    assert!(seam_deg < 1e-4, "smooth outer sub-wedge must share one normal across (p2, p3), got {seam_deg} deg split");
}

/// Kills Mutant M3 (`fallback per-corner path removed`): around `v=2`, 21 surviving faces step by <= 25.6 deg
/// geometrically (< `normals_crease_deg = 30`) and <= 8.0 deg in carried normals (< `normal_seam_deg = 10`), so both
/// the full wedge and the geometric sub-wedge stay ONE component whose angle-weighted average opposes the tilted face
/// (`dot < 0`); only the per-corner fallback allows the collapse without opposed corners.
#[test]
fn repair_per_corner_fallback_handles_smooth_over_hemisphere_fan() {
    let p0 = [0.0, 1.0, 100.5];
    let p1 = [0.0, 1.0, 101.1];
    let p2 = [0.0, 0.0, 100.0];
    let p3 = [-1.0, 0.5, 100.5];
    let p4 = [1.0, 0.5, 100.5];
    let g0_old = v_unit(v_cross(v_sub(p3, p0), v_sub(p2, p0)));
    let g0_new = v_unit(v_cross(v_sub(p3, p1), v_sub(p2, p1)));
    let mut e_away = v_sub(g0_old, g0_new);
    let d0 = v_dot(e_away, g0_old);
    e_away = v_unit([e_away[0] - d0 * g0_old[0], e_away[1] - d0 * g0_old[1], e_away[2] - d0 * g0_old[2]]);
    let n0_c = v_unit([
        75.0f64.to_radians().cos() * g0_old[0] + 75.0f64.to_radians().sin() * e_away[0],
        75.0f64.to_radians().cos() * g0_old[1] + 75.0f64.to_radians().sin() * e_away[1],
        75.0f64.to_radians().cos() * g0_old[2] + 75.0f64.to_radians().sin() * e_away[2],
    ]);
    let ax = v_unit(v_cross(g0_old, e_away));
    let rot = |v: [f64; 3], deg: f64| -> [f64; 3] {
        let th = deg.to_radians();
        let (c, s) = (th.cos(), th.sin());
        let cr = v_cross(ax, v);
        let dt = v_dot(ax, v) * (1.0 - c);
        [v[0] * c + cr[0] * s + ax[0] * dt, v[1] * c + cr[1] * s + ax[1] * dt, v[2] * c + cr[2] * s + ax[2] * dt]
    };
    let mut pos = vec![p0, p1, p2, p3, p4];
    let mut r_ids = vec![3u32];
    let mut rs = vec![v_sub(p3, p2)];
    let mut fan_g = Vec::new();
    for k in 0..20 {
        let nk = rot(g0_old, k as f64 * 8.0);
        let uk = *rs.last().unwrap();
        let ud = v_dot(uk, nk);
        let perp = v_unit([uk[0] - ud * nk[0], uk[1] - ud * nk[1], uk[2] - ud * nk[2]]);
        let rk1 = v_cross(nk, perp);
        pos.push([p2[0] + rk1[0], p2[1] + rk1[1], p2[2] + rk1[2]]);
        r_ids.push((pos.len() - 1) as u32);
        fan_g.push(v_unit(v_cross(uk, rk1)));
        rs.push(rk1);
    }
    let mut ncs = vec![n0_c];
    for &tgt in &fan_g {
        let cur = *ncs.last().unwrap();
        let ang = deg_between(cur, tgt);
        let nxt = if ang <= 8.0 {
            tgt
        } else {
            let t = 8.0 / ang;
            v_unit([(1.0 - t) * cur[0] + t * tgt[0], (1.0 - t) * cur[1] + t * tgt[1], (1.0 - t) * cur[2] + t * tgt[2]])
        };
        ncs.push(nxt);
    }
    let mut tris = vec![[0, 3, 2], [0, 1, 3], [0, 4, 1], [0, 2, 4]];
    for k in 0..20 {
        tris.push([2, r_ids[k], r_ids[k + 1]]);
    }
    let m = fymesher_core::mesh::TriMesh::new(pos, tris);
    let mut w = fymesher_core::attrs::WedgeAttrs::default();
    for (f, t) in m.triangles.iter().enumerate() {
        let pts = t.map(|v| m.positions[v as usize]);
        let gf = v_unit(v_cross(v_sub(pts[1], pts[0]), v_sub(pts[2], pts[0]))).map(|x| x as f32);
        for &vid in t {
            if vid == 2 && f == 0 {
                w.normal.push(n0_c.map(|x| x as f32));
            } else if vid == 2 && f >= 4 {
                w.normal.push(ncs[f - 3].map(|x| x as f32));
            } else {
                w.normal.push(gf);
            }
        }
    }
    assert_eq!(fixture::opposed_corners(&m, &w), 0, "input has 0 opposed corners");
    use fymesher_core::decimate_controls::{DecimateControls, EdgeCost, EdgeMult};
    let mut locked = vec![true; m.n_verts()];
    locked[0] = false;
    let ctl = DecimateControls {
        version: 1,
        locked_vertices: Vec::new(),
        edge_cost: vec![
            EdgeCost(0, 2, EdgeMult(f64::INFINITY)),
            EdgeCost(0, 3, EdgeMult(f64::INFINITY)),
            EdgeCost(0, 4, EdgeMult(f64::INFINITY)),
        ],
        protected_curves: Vec::new(),
        curve_tol: None,
        ids: Default::default(),
    };
    let dp = fymesher_core::decimate::DecimateParams {
        target_faces: 22,
        max_normal_turn_deg: 85.0,
        locked: Some(locked),
        controls: Some(ctl),
        ..Default::default()
    };
    let ap_ref = AttrDecimateParams { protect_seams: false, normal_fix: NormalFix::Refuse, rederive_normals: false, ..Default::default() };
    assert_eq!(decimate_attrs(&m, &w, &dp, &ap_ref).unwrap().mesh.n_faces(), 24, "refuse blocks the collapse");
    let ap_rep = AttrDecimateParams { protect_seams: false, normal_fix: NormalFix::Repair, rederive_normals: false, ..Default::default() };
    let o = decimate_attrs(&m, &w, &dp, &ap_rep).unwrap();
    assert_eq!(o.mesh.n_faces(), 22, "per-corner fallback allows the collapse");
    assert_eq!(o.report.refused_normal_flip, 0);
    assert_eq!(fixture::opposed_corners(&o.mesh, &o.attrs), 0);
}

/// Kills Mutant M5 (`angle weights replaced by 1`) in BOTH `repair_normals` and `rederive_normals`: two planar wings
/// meeting at 20 degrees along the X axis (`y >= 0` tilted -10 deg, `y <= 0` tilted +10 deg -> exact bisector is `+Z`),
/// where the `y > 0` wing has ONE 90-deg corner triangle at the origin while the `y < 0` wing is subdivided into 5
/// sliver triangles (5 x 18 deg = 90 deg total). Angle weights recover `+Z` (0.00 deg); uniform weights `1` skew 5:1
/// toward the subdivided wing (~6.7 deg error).
#[test]
fn angle_weighting_is_triangulation_invariant_in_repair_and_rederive() {
    let tilt = 10.0f64.to_radians();
    // Wing A (y >= 0): plane normal = [0, sin(10), cos(10)], so z(x, y) = -y * tan(10). 1 triangle at v=2 (origin):
    // from (-1, 0, 0) [x-axis] to (0, 1, -tan 10) [y-axis] = 90-deg corner at origin!
    // Put collapsing edge (0 -> 1) on the +Y ray so face [0, 2, 3] collapses to [1, 2, 3] with angle 90 deg at v=2!
    let z_y = -tilt.tan();
    let p2 = [0.0, 0.0, 0.0];
    let p3 = [-1.0, 0.0, 0.0]; // -X axis
    let p4 = [1.0, 0.0, 0.0]; // +X axis
    // Before collapse, p0 is lifted in +Z so face [0, 3, 2] starts tilted and snaps onto Wing A's plane at p1 = [0, 1, z_y]:
    let p0 = [0.0, 1.0, 0.5];
    let p1 = [0.0, 1.0, z_y];
    let mut pos = vec![p0, p1, p2, p3, p4];
    // Wing B (y <= 0): plane normal = [0, -sin(10), cos(10)], so z(x, y) = +y * tan(10) (for y <= 0, z <= 0).
    // Subdivide the 90-deg quadrant from (-1, 0, 0) [theta = pi] to (0, -1, -tan 10) [theta = 3*pi/2] into 5 slivers!
    // Vectors u_k = cos(a)*[-1,0,0] + sin(a)*[0,-cos 10,-sin 10] are orthonormal in 3D, so 5 x 18 deg = 90 deg!
    let e_neg_y = [0.0, -tilt.cos(), -tilt.sin()];
    let mut b_ids = vec![3u32];
    for k in 1..=5 {
        let a = (k as f64 * 18.0).to_radians();
        let q = [-a.cos(), a.sin() * e_neg_y[1], a.sin() * e_neg_y[2]];
        pos.push(q);
        b_ids.push((pos.len() - 1) as u32);
    }
    // Faces: f0=[0, 3, 2] (survives -> [1, 3, 2], 90-deg corner at v=2!), shared=[0, 1, 3] and [0, 4, 1], right=[0, 2, 4] (put in separate hard wedge)
    let mut tris = vec![[0, 3, 2], [0, 1, 3], [0, 4, 1], [0, 2, 4]];
    for k in 0..5 {
        tris.push([2, b_ids[k], b_ids[k + 1]]);
    }
    let m = fymesher_core::mesh::TriMesh::new(pos, tris);
    let n_wedge = v_unit([0.0, -0.97, 0.14]).map(|x| x as f32);
    let mut w = fymesher_core::attrs::WedgeAttrs::default();
    for (f, t) in m.triangles.iter().enumerate() {
        let pts = t.map(|v| m.positions[v as usize]);
        let gf = v_unit(v_cross(v_sub(pts[1], pts[0]), v_sub(pts[2], pts[0]))).map(|x| x as f32);
        for &vid in t {
            if vid == 2 && (f == 0 || f >= 4) {
                w.normal.push(n_wedge);
            } else {
                w.normal.push(gf);
            }
        }
    }
    assert_eq!(fixture::opposed_corners(&m, &w), 0, "input has 0 opposed corners");
    use fymesher_core::decimate_controls::{DecimateControls, EdgeCost, EdgeMult};
    let mut locked = vec![true; m.n_verts()];
    locked[0] = false;
    let ctl = DecimateControls {
        version: 1,
        locked_vertices: Vec::new(),
        edge_cost: vec![
            EdgeCost(0, 2, EdgeMult(f64::INFINITY)),
            EdgeCost(0, 3, EdgeMult(f64::INFINITY)),
            EdgeCost(0, 4, EdgeMult(f64::INFINITY)),
        ],
        protected_curves: Vec::new(),
        curve_tol: None,
        ids: Default::default(),
    };
    let dp = fymesher_core::decimate::DecimateParams {
        target_faces: 7,
        max_normal_turn_deg: 85.0,
        locked: Some(locked),
        controls: Some(ctl),
        ..Default::default()
    };
    // 1) Test `repair_normals` (`rederive_normals: false`)
    let ap_rep = AttrDecimateParams { protect_seams: false, normal_fix: NormalFix::Repair, rederive_normals: false, ..Default::default() };
    let o_rep = decimate_attrs(&m, &w, &dp, &ap_rep).unwrap();
    assert_eq!(o_rep.mesh.n_faces(), 7);
    assert!(o_rep.report.normals_repaired >= 6);
    for (f, t) in o_rep.mesh.triangles.iter().enumerate() {
        if t.iter().any(|&v| o_rep.mesh.positions[v as usize] == [1.0, 0.0, 0.0]) {
            continue; // the separate hard-edge triangle [1, 2, 4]
        }
        if let Some(s2) = t.iter().position(|&v| o_rep.mesh.positions[v as usize] == p2) {
            let err = deg_between(o_rep.attrs.normal[3 * f + s2].map(f64::from), [0.0, 0.0, 1.0]);
            assert!(err < 0.05, "repair angle-weighted bisector must be +Z within 0.05 deg, got {err} deg");
        }
    }
    // 2) Test `rederive_normals` directly on the post-collapse mesh with smooth dummy normals on the 6-face 2-wing fan
    let mut w_post = o_rep.attrs.clone();
    for (f, t) in o_rep.mesh.triangles.iter().enumerate() {
        let is_right = t.iter().any(|&v| o_rep.mesh.positions[v as usize] == [1.0, 0.0, 0.0]);
        for k in 0..3 {
            if !is_right && o_rep.mesh.positions[t[k] as usize] == p2 {
                w_post.normal[3 * f + k] = [0.0, 0.1, 0.995];
            }
        }
    }
    let (n_red, _) = rederive_normals(&o_rep.mesh, &w_post.normal, 10.0, 30.0);
    for (f, t) in o_rep.mesh.triangles.iter().enumerate() {
        if t.iter().any(|&v| o_rep.mesh.positions[v as usize] == [1.0, 0.0, 0.0]) {
            continue;
        }
        if let Some(s2) = t.iter().position(|&v| o_rep.mesh.positions[v as usize] == p2) {
            let err = deg_between(n_red[3 * f + s2].map(f64::from), [0.0, 0.0, 1.0]);
            assert!(err < 0.05, "rederive angle-weighted bisector must be +Z within 0.05 deg, got {err} deg");
        }
    }
}

/// FYM-A9: the three authored-shading fixtures under `normal_weight > 0` (the normal quadric picks the carried normal
/// of a collapsed wedge instead of the closest-triangle sample): the max angle to the authored normal stays within
/// 1 degree of carry's on the cylinders and the bevelled box, and the authored equator crease stays split with its tilt.
#[test]
fn authored_shading_fixtures_survive_the_normal_quadric() {
    let nw = {
        let d = AttrDecimateParams::default().normal_weight;
        if d > 0.0 {
            d
        } else {
            0.05
        }
    };
    let run_w = |m: &fymesher_core::mesh::TriMesh, w: &fymesher_core::attrs::WedgeAttrs, target: usize, weight: f64| {
        let (dp, ap) = decimate_params_from_json(&serde_json::json!({
            "target_faces": target,
            "attributes": { "normal_fix": "repair", "normals": "carry", "normal_weight": weight }
        }))
        .unwrap();
        let o = decimate_attrs(m, w, &dp, &ap).unwrap();
        for n in &o.attrs.normal {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((l - 1.0).abs() < 1e-4, "unit normal len={l}");
        }
        assert_eq!(fixture::opposed_corners(&o.mesh, &o.attrs), 0);
        o
    };
    let max_dev = |o: &AttrDecimateOut, auth: &dyn Fn([f64; 3], [f64; 3]) -> [f64; 3]| -> f64 {
        let mut worst = 0.0f64;
        for (f, t) in o.mesh.triangles.iter().enumerate() {
            let pts = t.map(|v| o.mesh.positions[v as usize]);
            let g = v_unit(v_cross(v_sub(pts[1], pts[0]), v_sub(pts[2], pts[0])));
            let cz = [(pts[0][0] + pts[1][0] + pts[2][0]) / 3.0, (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0, (pts[0][2] + pts[1][2] + pts[2][2]) / 3.0];
            for k in 0..3 {
                let a = auth(pts[k], if g[2].abs() > 0.9 { [0.0, 0.0, g[2].signum()] } else { cz });
                worst = worst.max(deg_between(o.attrs.normal[3 * f + k].map(f64::from), a));
            }
        }
        worst
    };
    for nsides in [24usize, 6] {
        let (m, w) = smooth_cylinder(nsides, 4);
        let cyl = |p: [f64; 3], hint: [f64; 3]| if hint[0] == 0.0 && hint[1] == 0.0 && hint[2].abs() == 1.0 { hint } else { v_unit([p[0], p[1], 0.0]) };
        let (c, q) = (run_w(&m, &w, 4 * nsides, 0.0), run_w(&m, &w, 4 * nsides, nw));
        let (ec, eq) = (max_dev(&c, &cyl), max_dev(&q, &cyl));
        eprintln!("A9 cyl({nsides}): faces {} / {}; max dev carry {ec:.3} deg | +normal quadric {eq:.3} deg", c.mesh.n_faces(), q.mesh.n_faces());
        assert!(q.mesh.n_faces() <= 4 * nsides);
        assert!(eq <= ec + 1.0, "cyl({nsides}): normal quadric {eq} deg vs carry {ec} deg");
    }
    let (m_box, w_box) = face_weighted_bevelled_box(4, 0.15);
    let e = 1.0 - 0.15;
    let bx = |p: [f64; 3], _: [f64; 3]| v_unit(p.map(|x| if x > e + 1e-6 { 1.0 } else if x < -e - 1e-6 { -1.0 } else { 0.0 }));
    let (c, q) = (run_w(&m_box, &w_box, 44, 0.0), run_w(&m_box, &w_box, 44, nw));
    let (ec, eq) = (max_dev(&c, &bx), max_dev(&q, &bx));
    eprintln!("A9 fw_bevel_box: faces {} / {}; max dev carry {ec:.3} deg | +normal quadric {eq:.3} deg", c.mesh.n_faces(), q.mesh.n_faces());
    assert!(q.mesh.n_faces() <= 44);
    assert!(eq <= ec + 1.0, "bevel box: normal quadric {eq} deg vs carry {ec} deg");
    let (m_sph, w_sph) = creased_smooth_sphere(32, 16);
    let sph = |p: [f64; 3], cz: [f64; 3]| v_unit([p[0], p[1], p[2] + if cz[2] >= 0.0 { 0.40 } else { -0.40 }]);
    let (c, q) = (run_w(&m_sph, &w_sph, 480, 0.0), run_w(&m_sph, &w_sph, 480, nw));
    let (ec, eq) = (max_dev(&c, &sph), max_dev(&q, &sph));
    eprintln!(
        "A9 creased_sphere: faces {} / {}; max dev carry {ec:.3} deg | +normal quadric {eq:.3} deg; crease edges out {} / {}",
        c.mesh.n_faces(),
        q.mesh.n_faces(),
        c.report.normal_crease_edges_out,
        q.report.normal_crease_edges_out
    );
    assert!(q.report.normal_crease_edges_out >= 16, "the authored equator crease stays split");
    assert!(eq <= ec + 1.0, "creased sphere: normal quadric {eq} deg vs carry {ec} deg");
}
