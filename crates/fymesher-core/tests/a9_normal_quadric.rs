//! FYM-A9: `attributes.normal_weight` puts the carried NORMAL field into the collapse cost (Hoppe 1999 attribute
//! quadric per wedge). Fixture: a square column whose four 90-degree corners carry a smooth "fake bevel" normal held by
//! thin COPLANAR support strips (the lantern-post pattern): collapsing a support loop has zero geometric error, so
//! without the normal term QEM removes it and the wide flat face then interpolates the bevel normal over its whole
//! width; with the term the strip survives and the area-weighted normal error stays small.

use fymesher_core::attrs::decimate::*;
use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::mesh::TriMesh;

const SIDE_N: [[f64; 3]; 4] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]];
const CORNER: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];

fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    a.map(|x| x / l)
}

fn corner_normal(s: usize) -> [f64; 3] {
    let (a, b) = (SIDE_N[(s + 3) % 4], SIDE_N[s]);
    unit([a[0] + b[0], a[1] + b[1], a[2] + b[2]])
}

fn lerp_n(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    unit([0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t))
}

/// The authored normal at a point of the column side (`eps` = support strip width, side length 2).
fn authored(p: [f64; 3], eps: f64) -> [f64; 3] {
    let s = (0..4).max_by(|&i, &j| {
        let di = p[0] * SIDE_N[i][0] + p[1] * SIDE_N[i][1];
        let dj = p[0] * SIDE_N[j][0] + p[1] * SIDE_N[j][1];
        di.total_cmp(&dj).then(j.cmp(&i))
    });
    let s = s.unwrap();
    let c = CORNER[s];
    let u = ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt().clamp(0.0, 2.0);
    if u < eps {
        lerp_n(corner_normal(s), SIDE_N[s], u / eps)
    } else if u > 2.0 - eps {
        lerp_n(SIDE_N[s], corner_normal((s + 1) % 4), (u - (2.0 - eps)) / eps)
    } else {
        SIDE_N[s]
    }
}

/// Open square column `[-1, 1]^2 x [0, h]`, `rows` rings of quads; per side: a support strip of width `eps` at each
/// corner and `kc` flat centre columns. Corner vertices carry the bevel normal (one smooth wedge across the corner),
/// every other vertex the side normal.
pub fn support_loop_column(eps: f64, kc: usize, rows: usize, h: f64) -> (TriMesh, WedgeAttrs) {
    let mut us = vec![0.0, eps];
    for j in 1..kc {
        us.push(eps + (2.0 - 2.0 * eps) * j as f64 / kc as f64);
    }
    us.push(2.0 - eps);
    let per_side = us.len();
    let ring = 4 * per_side;
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    for r in 0..=rows {
        let z = h * r as f64 / rows as f64;
        for s in 0..4 {
            let (c, d) = (CORNER[s], CORNER[(s + 1) % 4]);
            for (k, &u) in us.iter().enumerate() {
                let t = u / 2.0;
                pos.push([c[0] + (d[0] - c[0]) * t, c[1] + (d[1] - c[1]) * t, z]);
                nrm.push(if k == 0 { corner_normal(s) } else { SIDE_N[s] });
            }
        }
    }
    let vid = |r: usize, i: usize| (r * ring + i % ring) as u32;
    let mut tris = Vec::new();
    let mut w = WedgeAttrs::default();
    for r in 0..rows {
        for i in 0..ring {
            let q = [vid(r, i), vid(r, i + 1), vid(r + 1, i + 1), vid(r + 1, i)];
            for idx in [[0, 1, 2], [0, 2, 3]] {
                let t = idx.map(|k| q[k]);
                tris.push(t);
                for v in t {
                    w.normal.push(nrm[v as usize].map(|x| x as f32));
                }
            }
        }
    }
    (TriMesh::new(pos, tris), w)
}

/// Area-weighted mean angle (degrees) between the output's interpolated normal and the authored field, sampled at 10
/// barycentric points per output triangle; and the fraction of the area more than 10 degrees off.
fn surface_err(o: &AttrDecimateOut, eps: f64) -> (f64, f64) {
    let bs: Vec<[f64; 3]> = {
        let mut v = Vec::new();
        for i in 0..4 {
            for j in 0..(4 - i) {
                let (a, b) = ((i as f64 + 1.0 / 3.0) / 4.0, (j as f64 + 1.0 / 3.0) / 4.0);
                v.push([a, b, 1.0 - a - b]);
            }
        }
        v
    };
    let (mut sum, mut tot, mut bad) = (0.0, 0.0, 0.0);
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        let p = t.map(|v| o.mesh.positions[v as usize]);
        let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
        let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
        let cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        let area = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        let n = [0, 1, 2].map(|k| o.attrs.normal[3 * f + k].map(f64::from));
        for b in &bs {
            let x = [0, 1, 2].map(|c| b[0] * p[0][c] + b[1] * p[1][c] + b[2] * p[2][c]);
            let ni = unit([0, 1, 2].map(|c| b[0] * n[0][c] + b[1] * n[1][c] + b[2] * n[2][c]));
            let a = authored(x, eps);
            let d = (ni[0] * a[0] + ni[1] * a[1] + ni[2] * a[2]).clamp(-1.0, 1.0).acos().to_degrees();
            let wgt = area / bs.len() as f64;
            sum += wgt * d;
            tot += wgt;
            if d > 10.0 {
                bad += wgt;
            }
        }
    }
    (sum / tot, bad / tot)
}

fn run(m: &TriMesh, w: &WedgeAttrs, target: usize, mode: &str, nw: f64) -> AttrDecimateOut {
    let (dp, ap) = decimate_params_from_json(&serde_json::json!({
        "target_faces": target,
        "attributes": { "seam_mode": mode, "normal_weight": nw }
    }))
    .unwrap();
    decimate_attrs(m, w, &dp, &ap).unwrap()
}

/// The weight the support-loop fixture is checked with (`0.03`, or the default if > 0).
fn w_on() -> f64 {
    let d = AttrDecimateParams::default().normal_weight;
    if d > 0.0 {
        d
    } else {
        0.03
    }
}

#[test]
fn knob_parses_validates_and_reports() {
    assert_eq!(AttrDecimateParams::default().normal_weight, DEFAULT_NORMAL_WEIGHT);
    assert_eq!(DEFAULT_NORMAL_WEIGHT, 0.0, "FYM-A9v: opt-in default 0.0 after 11/18 < 12/18 held-out check (FYM-OQ-20)");
    for bound in [0.0, 1e3, 0.25] {
        let (_, ap) = decimate_params_from_json(&serde_json::json!({
            "target_faces": 10,
            "attributes": { "normal_weight": bound }
        }))
        .unwrap();
        assert_eq!(ap.normal_weight, bound);
    }
    for bad in [
        serde_json::json!(-1e-9),
        serde_json::json!(-1.0),
        serde_json::json!(1000.01),
        serde_json::json!(1e4),
        serde_json::json!("x"),
        serde_json::json!("NaN"),
        serde_json::json!(true),
        serde_json::json!(null),
    ] {
        let err = decimate_params_from_json(&serde_json::json!({
            "target_faces": 10,
            "attributes": { "normal_weight": bad }
        }))
        .expect_err("bad normal_weight must be refused")
        .to_string();
        assert!(err.contains("normal_weight"), "{bad} -> {err}");
    }
    for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01, 1000.01] {
        let ap = AttrDecimateParams { normal_weight: non_finite, ..Default::default() };
        let err = ap.validate().expect_err("non-finite / out-of-range normal_weight must fail").to_string();
        assert!(err.contains("normal_weight"), "{non_finite} -> {err}");
    }
    let (m, w) = support_loop_column(0.05, 4, 3, 3.0);
    let o0 = run(&m, &w, 72, "slide", 0.0);
    let j0 = serde_json::to_value(&o0.report).unwrap();
    assert!(j0.get("normal_weight").is_none(), "weight 0 keeps the FYM-A8 report keys");
    let o1 = run(&m, &w, 72, "slide", 0.25);
    assert_eq!(serde_json::to_value(&o1.report).unwrap()["normal_weight"], 0.25);
    let o_max = run(&m, &w, 72, "slide", 1e3);
    assert_eq!(serde_json::to_value(&o_max.report).unwrap()["normal_weight"], 1e3);
    let (dp, ap) = decimate_params_from_json(&serde_json::json!({"target_faces": 72, "attributes": {}})).unwrap();
    let od = decimate_attrs(&m, &w, &dp, &ap).unwrap();
    let jd = serde_json::to_value(&od.report).unwrap();
    if DEFAULT_NORMAL_WEIGHT == 0.0 {
        assert!(jd.get("normal_weight").is_none());
    } else {
        assert_eq!(jd["normal_weight"], DEFAULT_NORMAL_WEIGHT);
    }
}

/// FYM-A9v (Mutant M1 killer): scale invariance (`(normal_weight * bbox_diag)^2`).
/// Here non-zero geometric QEM cost in the bumped centre columns (`h_mid = 0.005`) competes directly against non-zero
/// normal-quadric cost on the tiny-protrusion bevel strips (`h_strip = 0.0005`). With `normal_weight = 0.03`, normal
/// cost dominates at scale 1, 1000, and 0.001 alike, giving the exact same surviving face selection; dropping
/// `bbox_diag` shrinks normal cost by `10^6` relative to geometric QEM at `x1000` and flips the face selection.
#[test]
fn scale_invariance_x1000_gives_same_face_selection() {
    let build_scaled = |scale: f64| -> (TriMesh, WedgeAttrs) {
        // Asymmetric column spacing, row heights, and per-side bump multipliers avoid exact 4-fold symmetry ties in the
        // priority queue, so non-power-of-two x1000 / x0.001 mantissa rounding cannot permute equal-cost candidates.
        let us = [0.0, 0.05, 0.53, 1.19, 1.95];
        let zs = [0.0, 0.89, 1.93, 3.0];
        let side_mult = [1.0, 1.09, 1.19, 1.31];
        let per_side = us.len();
        let rows = zs.len() - 1;
        let ring = 4 * per_side;
        let mut pos = Vec::new();
        let mut nrm = Vec::new();
        for (r, &z) in zs.iter().enumerate() {
            let z_arch = (std::f64::consts::PI * z / 3.0).sin();
            for s in 0..4 {
                let (c, d) = (CORNER[s], CORNER[(s + 1) % 4]);
                let sn = SIDE_N[s];
                let sm = side_mult[s];
                for (k, &u) in us.iter().enumerate() {
                    let t = u / 2.0;
                    let bump = if k == 0 {
                        0.0
                    } else if k == 1 || k == per_side - 1 {
                        sm * 0.0004 * (z_arch + 0.03 * r as f64)
                    } else {
                        sm * 0.005 * z_arch * (0.7 + 0.3 * k as f64)
                    };
                    let px = c[0] + (d[0] - c[0]) * t + bump * sn[0];
                    let py = c[1] + (d[1] - c[1]) * t + bump * sn[1];
                    pos.push([scale * px, scale * py, scale * z]);
                    nrm.push(if k == 0 { corner_normal(s) } else { sn });
                }
            }
        }
        let vid = |r: usize, i: usize| (r * ring + i % ring) as u32;
        let mut tris = Vec::new();
        let mut w = WedgeAttrs::default();
        for r in 0..rows {
            for i in 0..ring {
                let q = [vid(r, i), vid(r, i + 1), vid(r + 1, i + 1), vid(r + 1, i)];
                for idx in [[0, 1, 2], [0, 2, 3]] {
                    let t = idx.map(|k| q[k]);
                    tris.push(t);
                    for v in t {
                        w.normal.push(nrm[v as usize].map(|x| x as f32));
                    }
                }
            }
        }
        (TriMesh::new(pos, tris), w)
    };
    let (m1, w1) = build_scaled(1.0);
    let (m1000, w1000) = build_scaled(1000.0);
    let (m_milli, w_milli) = build_scaled(0.001);
    let target = m1.n_faces() / 2;
    let nw = 0.03;
    let off1 = run(&m1, &w1, target, "slide", 0.0);
    let on1 = run(&m1, &w1, target, "slide", nw);
    let on1000 = run(&m1000, &w1000, target, "slide", nw);
    let on_milli = run(&m_milli, &w_milli, target, "slide", nw);
    assert_ne!(
        on1.mesh.triangles, off1.mesh.triangles,
        "fixture must distinguish normal_weight=0.03 from normal_weight=0"
    );
    assert_eq!(
        on1.mesh.triangles, on1000.mesh.triangles,
        "x1000 scaled mesh must select the exact same triangles"
    );
    assert_eq!(
        on1.mesh.triangles, on_milli.mesh.triangles,
        "x0.001 scaled mesh must select the exact same triangles"
    );
    for (label, other) in [("x1000", &on1000.attrs.normal), ("x0.001", &on_milli.attrs.normal)] {
        for (n1, ns) in on1.attrs.normal.iter().zip(other) {
            let (u1, us) = (unit(n1.map(f64::from)), unit(ns.map(f64::from)));
            let d = ((u1[0] - us[0]).powi(2) + (u1[1] - us[1]).powi(2) + (u1[2] - us[2]).powi(2)).sqrt();
            let deg = 2.0 * (0.5 * d).clamp(0.0, 1.0).asin().to_degrees();
            assert!(deg < 1e-2, "{label} scaled normals must match: {n1:?} vs {ns:?} ({deg:.6} deg)");
        }
    }
}

/// FYM-A9v (Mutant M2 killer): area weighting in `NQ` prevents a finely subdivided tiny-area sliver from dominating
/// `normal_optimum` over a 50x larger flat face sharing the smooth wedge.
#[test]
fn area_weighting_prevents_subdivided_sliver_bias() {
    // Planar patch [-1, 1] x [-0.02, 1] with two interior vertices `0` (locked) and `1` (the ONLY unlocked vertex).
    // Collapsing `1 -> 0` is the unique legal collapse in the mesh (`1` onto any `y = -0.02` boundary vertex would
    // fold adjacent collinear boundary triangles and is refused). Vertex `0`'s merged smooth wedge (`normal_seam_deg=60`)
    // combines 4 large `n_flat = [0, 0, 1]` triangles (total area ~2.02) with 18 tiny `n_tilt = [0, 0.707, 0.707]`
    // sliver triangles (total area ~0.024): area-weighted `normal_optimum` stays `< 2 deg` from `+Z`, whereas dropping
    // area weight (`w = 1`) weights 18 tiny triangles against 4 large triangles and tilts `> 35 deg` away from `+Z`.
    let k_sub = 16usize;
    let mut pos = vec![
        [-0.2, 0.0, 0.0],  // 0: locked interior anchor
        [0.2, 0.0, 0.0],   // 1: ONLY unlocked vertex -> forced to collapse onto 0
        [-1.0, 1.0, 0.0],  // 2: top-left
        [1.0, 1.0, 0.0],   // 3: top-right
        [-1.0, -0.02, 0.0], // 4: bottom-left
    ];
    for i in 0..=k_sub {
        let x = -0.8 + 1.8 * i as f64 / k_sub as f64;
        pos.push([x, -0.02, 0.0]); // 5..=5+k_sub
    }
    let b0 = 5u32;
    let blast = b0 + k_sub as u32;
    let n_flat = [0.0f32, 0.0, 1.0];
    let s45 = std::f32::consts::FRAC_1_SQRT_2;
    let n_tilt = [0.0f32, s45, s45];
    let mut tris = Vec::new();
    let mut w = WedgeAttrs::default();
    for t in [[0u32, 3, 2], [0, 1, 3], [2, 4, 0], [1, blast, 3]] {
        tris.push(t);
        for _ in 0..3 {
            w.normal.push(n_flat);
        }
    }
    for t in [[0u32, 4, b0], [0, b0, 1]] {
        tris.push(t);
        for _ in 0..3 {
            w.normal.push(n_tilt);
        }
    }
    for i in 0..k_sub as u32 {
        tris.push([1, b0 + i, b0 + i + 1]);
        for _ in 0..3 {
            w.normal.push(n_tilt);
        }
    }
    let nv = pos.len();
    let m = TriMesh::new(pos, tris);
    let (mut dp, ap) = decimate_params_from_json(&serde_json::json!({
        "target_faces": 4,
        "attributes": { "normal_seam_deg": 60.0, "normal_weight": 0.05, "protect_seams": false }
    }))
    .unwrap();
    let mut locked = vec![true; nv];
    locked[1] = false;
    dp.locked = Some(locked);
    let out = decimate_attrs(&m, &w, &dp, &ap).unwrap();
    assert_eq!(out.mesh.n_faces(), m.n_faces() - 2, "exactly the `(0, 1)` interior edge must collapse");
    let mut top_max_deg = 0.0f64;
    for (f, t) in out.mesh.triangles.iter().enumerate() {
        let cy: f64 = t.iter().map(|&v| out.mesh.positions[v as usize][1]).sum::<f64>() / 3.0;
        if cy > 0.3 {
            for k in 0..3 {
                let n = out.attrs.normal[3 * f + k].map(f64::from);
                let deg = n[2].clamp(-1.0, 1.0).acos().to_degrees();
                top_max_deg = top_max_deg.max(deg);
            }
        }
    }
    assert!(
        top_max_deg < 2.0,
        "area-weighted normal quadric must not let 18 tiny sliver triangles pull the large flat face normal: {top_max_deg:.2} deg"
    );
}

/// FYM-A9v (Step 5 interaction + Mutant M3 killer): hard normal edges keep one normal quadric per wedge side.
/// A subdivided flat-shaded cube with 90-degree split normals keeps all 6 face normals exact and all 12 hard edges split.
#[test]
fn hard_normal_edges_cube_keeps_split_normals() {
    let g = 3usize;
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut pmap: std::collections::HashMap<[i64; 3], u32> = std::collections::HashMap::new();
    let mut get_v = |p: [f64; 3]| -> u32 {
        let key = p.map(|x| (x * 1e6).round() as i64);
        if let Some(&id) = pmap.get(&key) {
            id
        } else {
            let id = pos.len() as u32;
            pos.push(p);
            pmap.insert(key, id);
            id
        }
    };
    let faces_spec: [([f64; 3], [f64; 3], [f64; 3]); 6] = [
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
    ];
    let mut tris = Vec::new();
    let mut w = WedgeAttrs::default();
    for (n, uax, vax) in faces_spec {
        for j in 0..g {
            for i in 0..g {
                let pt = |ii: usize, jj: usize| -> [f64; 3] {
                    let s = -1.0 + 2.0 * ii as f64 / g as f64;
                    let t = -1.0 + 2.0 * jj as f64 / g as f64;
                    [0, 1, 2].map(|c| n[c] + s * uax[c] + t * vax[c])
                };
                let q_pts = [pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)];
                let q = q_pts.map(&mut get_v);
                for idx in [[0, 1, 2], [0, 2, 3]] {
                    tris.push(idx.map(|k| q[k]));
                    for k in idx {
                        let p = q_pts[k];
                        w.uv0.push([(0.25 * (p[0] + p[1]) + 0.5) as f32, (0.25 * (p[1] + p[2]) + 0.5) as f32]);
                        w.normal.push(n.map(|x| x as f32));
                    }
                }
            }
        }
    }
    let m = TriMesh::new(pos, tris);
    for mode in ["locked", "slide"] {
        for creases in ["lock", "cost"] {
            let tgt = if creases == "cost" { 12 } else { 24 };
            let (dp, ap) = decimate_params_from_json(&serde_json::json!({
                "target_faces": tgt,
                "attributes": { "seam_mode": mode, "normal_creases": creases, "normal_weight": w_on() }
            }))
            .unwrap();
            let out = decimate_attrs(&m, &w, &dp, &ap).unwrap();
            assert!(out.mesh.n_faces() < m.n_faces() / 2, "{mode}/{creases}: must decimate cube faces");
            assert!(out.report.normal_crease_edges_out >= 12, "{mode}/{creases}: 12 cube ridges must remain split");
            for (f, t) in out.mesh.triangles.iter().enumerate() {
                let p = t.map(|v| out.mesh.positions[v as usize]);
                let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
                let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
                let gn = unit([e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]]);
                for k in 0..3 {
                    let cn = out.attrs.normal[3 * f + k].map(f64::from);
                    let deg = (cn[0] * gn[0] + cn[1] * gn[1] + cn[2] * gn[2]).clamp(-1.0, 1.0).acos().to_degrees();
                    assert!(deg < 0.05, "{mode}/{creases}: cube corner normal bled across hard edge ({deg:.2} deg)");
                }
            }
        }
    }
}

/// FYM-A9v (Mutant M4 killer): collapsing across a curved smooth normal field produces an unnormalised quadric average
/// with `||n|| < 1`, so `normal_optimum` must renormalise to unit length.
#[test]
fn collapsed_curved_wedge_renormalises_n_opt() {
    let (nu, nv) = (16usize, 6usize);
    let mut pos = vec![[0.0, 0.0, 1.0]];
    for r in 1..=nv {
        let phi = 0.45 * std::f64::consts::PI * r as f64 / nv as f64;
        for i in 0..nu {
            let th = std::f64::consts::TAU * i as f64 / nu as f64;
            pos.push([phi.sin() * th.cos(), phi.sin() * th.sin(), phi.cos()]);
        }
    }
    let ring_v = |r: usize, i: usize| (1 + (r - 1) * nu + (i % nu)) as u32;
    let mut tris = Vec::new();
    for i in 0..nu {
        tris.push([0, ring_v(1, i), ring_v(1, i + 1)]);
    }
    for r in 1..nv {
        for i in 0..nu {
            let (a, b, c, d) = (ring_v(r, i), ring_v(r, i + 1), ring_v(r + 1, i + 1), ring_v(r + 1, i));
            tris.push([a, d, c]);
            tris.push([a, c, b]);
        }
    }
    let mut w = WedgeAttrs::default();
    for t in &tris {
        for &v in t {
            let p = unit(pos[v as usize]);
            w.normal.push(p.map(|x| x as f32));
        }
    }
    let m = TriMesh::new(pos, tris);
    let (dp, ap) = decimate_params_from_json(&serde_json::json!({
        "target_faces": 40,
        "attributes": { "normal_seam_deg": 60.0, "normal_weight": w_on() }
    }))
    .unwrap();
    let out = decimate_attrs(&m, &w, &dp, &ap).unwrap();
    assert!(out.mesh.n_faces() <= 44);
    for n in &out.attrs.normal {
        let l = ((n[0] as f64).powi(2) + (n[1] as f64).powi(2) + (n[2] as f64).powi(2)).sqrt();
        assert!((l - 1.0).abs() < 1e-4, "collapsed curved normal must be unit-renormalised, got len={l}");
    }
}

/// Closed UV-mapped support-loop column with flat end-caps (UV seams + 90-deg normal-only cap creases + smooth 45-deg
/// support loops; UVs linear in 3D perimeter arc-length so `Q5` has zero UV-kink bias across the coplanar bevel strips).
fn capped_uv_support_column(eps: f64, kc: usize, rows: usize, h: f64) -> (TriMesh, WedgeAttrs) {
    let (mut m, mut w) = support_loop_column(eps, kc, rows, h);
    let per_side = kc + 2;
    let ring = 4 * per_side;
    let arc_of = |v: usize| -> f64 {
        let ir = v % ring;
        let s = ir / per_side;
        let p = m.positions[v];
        let c = CORNER[s];
        2.0 * s as f64 + ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt()
    };
    // Add UVs to every side face: two UV charts (sides 0..2 and sides 2..4) linear in 3D arc-length.
    for t in &m.triangles {
        let s_hint = {
            let p0 = m.positions[t[0] as usize];
            let p1 = m.positions[t[1] as usize];
            let p2 = m.positions[t[2] as usize];
            let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
            let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
            (0..4)
                .max_by(|&i, &j| (cx * SIDE_N[i][0] + cy * SIDE_N[i][1]).total_cmp(&(cx * SIDE_N[j][0] + cy * SIDE_N[j][1])))
                .unwrap()
        };
        let chart = if s_hint < 2 { 0.0 } else { 0.55 };
        for &vt in t {
            let v = vt as usize;
            let p = m.positions[v];
            let a_len = arc_of(v);
            let u_local = if s_hint < 2 {
                a_len / 4.0
            } else {
                let aa = if a_len == 0.0 { 8.0 } else { a_len };
                (aa - 4.0) / 4.0
            };
            w.uv0.push([(chart + 0.4 * u_local) as f32, (p[2] / h) as f32]);
        }
    }
    // Add bottom (z=0, normal -Z) and top (z=h, normal +Z) fan caps -> hard 90-deg normal-only creases around both rims.
    let c_bot = m.positions.len() as u32;
    m.positions.push([0.0, 0.0, 0.0]);
    let c_top = m.positions.len() as u32;
    m.positions.push([0.0, 0.0, h]);
    let top_base = rows * ring;
    for i in 0..ring {
        let a = i as u32;
        let b = ((i + 1) % ring) as u32;
        m.triangles.push([c_bot, b, a]);
        for v in [c_bot, b, a] {
            let p = m.positions[v as usize];
            w.uv0.push([(0.1 * p[0] + 0.2) as f32, (0.1 * p[1] + 0.2) as f32]);
            w.normal.push([0.0, 0.0, -1.0]);
        }
        let ta = (top_base + i) as u32;
        let tb = (top_base + (i + 1) % ring) as u32;
        m.triangles.push([c_top, ta, tb]);
        for v in [c_top, ta, tb] {
            let p = m.positions[v as usize];
            w.uv0.push([(0.1 * p[0] + 0.8) as f32, (0.1 * p[1] + 0.8) as f32]);
            w.normal.push([0.0, 0.0, 1.0]);
        }
    }
    (m, w)
}

fn sidewall_surface_err(o: &AttrDecimateOut, eps: f64) -> f64 {
    let bs = [[0.2, 0.2, 0.6], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [1.0 / 3.0; 3]];
    let (mut sum, mut tot) = (0.0, 0.0);
    for (f, t) in o.mesh.triangles.iter().enumerate() {
        let p = t.map(|v| o.mesh.positions[v as usize]);
        let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
        let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
        let cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        let len = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        if len <= 1e-12 || (cr[2] / len).abs() > 0.7 {
            continue; // skip end caps
        }
        let area = 0.5 * len;
        let n = [0, 1, 2].map(|k| o.attrs.normal[3 * f + k].map(f64::from));
        for b in &bs {
            let x = [0, 1, 2].map(|c| b[0] * p[0][c] + b[1] * p[1][c] + b[2] * p[2][c]);
            let ni = unit([0, 1, 2].map(|c| b[0] * n[0][c] + b[1] * n[1][c] + b[2] * n[2][c]));
            let a = authored(x, eps);
            let d = (ni[0] * a[0] + ni[1] * a[1] + ni[2] * a[2]).clamp(-1.0, 1.0).acos().to_degrees();
            sum += (area / bs.len() as f64) * d;
            tot += area / bs.len() as f64;
        }
    }
    sum / tot
}

/// FYM-A9v (Step 5 interactions + Mutant M5 killer):
/// 1) All 8 combinations of `seam_mode` (`locked`/`slide`) x `normal_creases` (`lock`/`cost`) x `normal_fix` (`refuse`/`repair`)
///    preserve support loops when `normal_weight > 0` (specifically killing Mutant M5: `weight read as 0 when normal_creases = cost`).
/// 2) `normals: "rederive"` ignores `normal_weight` (identical mesh bytes and report JSON across `0`, `0.03`, `0.5`).
/// 3) Input WITHOUT normals is a strict no-op (identical mesh bytes and report JSON across `0`, `0.03`, `1000`).
#[test]
fn interactions_all_modes_rederive_and_no_normals() {
    let eps = 0.05;
    let (m, w) = capped_uv_support_column(eps, 4, 3, 3.0);
    let target = 96;
    for mode in ["locked", "slide"] {
        for creases in ["lock", "cost"] {
            for fix in ["refuse", "repair"] {
                let run_one = |nw: f64| {
                    let (dp, ap) = decimate_params_from_json(&serde_json::json!({
                        "target_faces": target,
                        "attributes": {
                            "seam_mode": mode,
                            "normal_creases": creases,
                            "normal_fix": fix,
                            "normal_weight": nw
                        }
                    }))
                    .unwrap();
                    decimate_attrs(&m, &w, &dp, &ap).unwrap()
                };
                let off = run_one(0.0);
                let on = run_one(w_on());
                let e_off = sidewall_surface_err(&off, eps);
                let e_on = sidewall_surface_err(&on, eps);
                assert!(e_off > 5.0, "{mode}/{creases}/{fix}: weight 0 bleeds bevel normal ({e_off:.2} deg)");
                assert!(e_on < 1.0, "{mode}/{creases}/{fix}: normal_weight preserves support loops ({e_on:.2} deg)");
                assert_eq!(on.report.uv_flips_out, 0, "{mode}/{creases}/{fix}");
                assert_eq!(on.report.opened_seams, 0, "{mode}/{creases}/{fix}");
                assert!(on.report.normals_opposed_out <= on.report.normals_opposed_in, "{mode}/{creases}/{fix}");
                for n in &on.attrs.normal {
                    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    assert!((l - 1.0).abs() < 1e-4, "{mode}/{creases}/{fix}: unit normal len={l}");
                }
            }
        }
    }

    // `normals: "rederive"` must ignore `normal_weight` (bytes + report identical to `normal_weight: 0`).
    let run_rederive = |nw: Option<f64>| {
        let mut at = serde_json::json!({ "seam_mode": "slide", "normals": "rederive" });
        if let Some(x) = nw {
            at["normal_weight"] = serde_json::json!(x);
        }
        let (dp, ap) = decimate_params_from_json(&serde_json::json!({ "target_faces": target, "attributes": at })).unwrap();
        decimate_attrs(&m, &w, &dp, &ap).unwrap()
    };
    let r0 = run_rederive(Some(0.0));
    for nw in [None, Some(0.03), Some(0.5)] {
        let rx = run_rederive(nw);
        assert_eq!(r0.mesh.triangles, rx.mesh.triangles, "rederive must ignore normal_weight={nw:?}");
        assert_eq!(
            r0.mesh.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>(),
            rx.mesh.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>()
        );
        assert_eq!(
            r0.attrs.normal.iter().map(|n| n.map(f32::to_bits)).collect::<Vec<_>>(),
            rx.attrs.normal.iter().map(|n| n.map(f32::to_bits)).collect::<Vec<_>>()
        );
        let jr = serde_json::to_value(&rx.report).unwrap();
        assert!(jr.get("normal_weight").is_none(), "rederive omits inactive normal_weight in report: {jr}");
        assert_eq!(serde_json::to_value(&r0.report).unwrap(), jr);
    }

    // Input WITHOUT normals (`w.normal` empty) is a strict byte-for-byte + report no-op across all weights.
    let mut w_no_n = w.clone();
    w_no_n.normal.clear();
    let run_no_n = |nw: f64| {
        let (dp, ap) = decimate_params_from_json(&serde_json::json!({
            "target_faces": target,
            "attributes": { "seam_mode": "slide", "normal_weight": nw }
        }))
        .unwrap();
        decimate_attrs(&m, &w_no_n, &dp, &ap).unwrap()
    };
    let nn0 = run_no_n(0.0);
    for nw in [0.03, 1.0, 1e3] {
        let nnx = run_no_n(nw);
        assert!(nnx.attrs.normal.is_empty());
        assert_eq!(nn0.mesh.triangles, nnx.mesh.triangles);
        assert_eq!(
            nn0.mesh.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>(),
            nnx.mesh.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>()
        );
        assert_eq!(
            nn0.attrs.uv0.iter().map(|u| u.map(f32::to_bits)).collect::<Vec<_>>(),
            nnx.attrs.uv0.iter().map(|u| u.map(f32::to_bits)).collect::<Vec<_>>()
        );
        let jn = serde_json::to_value(&nnx.report).unwrap();
        assert!(jn.get("normal_weight").is_none(), "no-normal input omits normal_weight: {jn}");
        assert_eq!(serde_json::to_value(&nn0.report).unwrap(), jn);
    }
}

/// FYM-A9v (Step 5 fuzzing): 200 deterministic seeded small meshes with zero-area triangles, collinear vertices,
/// subnormal/tiny slivers, zero-area wedges, and opposing normals that cancel in `NQ::optimum` never panic or emit NaN.
#[test]
fn fuzz_200_seeded_degenerate_meshes_no_nan_or_panic() {
    fn next_u64(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn next_f64(s: &mut u64) -> f64 {
        (next_u64(s) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    // Valid control per seam mode: must succeed, stay non-empty, finite, and carry 3 unit normals per face.
    let (cm, cw) = support_loop_column(0.05, 4, 3, 3.0);
    for mode in ["slide", "locked"] {
        let (dp, ap) = decimate_params_from_json(&serde_json::json!({
            "target_faces": cm.n_faces() / 2,
            "attributes": { "seam_mode": mode, "normal_weight": 1.0 }
        }))
        .unwrap();
        let out = decimate_attrs(&cm, &cw, &dp, &ap).unwrap_or_else(|e| panic!("valid control ({mode}) failed: {e}"));
        assert!(out.mesh.n_faces() > 0, "valid control ({mode}): empty mesh");
        assert_eq!(out.attrs.normal.len(), 3 * out.mesh.n_faces(), "valid control ({mode}): 3 normals per face");
        for n in &out.attrs.normal {
            assert!(n.iter().all(|x| x.is_finite()), "valid control ({mode}): non-finite normal {n:?}");
        }
    }

    let mut ok_count = 0usize;
    for seed in 0..200u64 {
        let mut st = seed ^ 0x00A9_2026_1213;
        let nx = 3 + (next_u64(&mut st) % 3) as usize;
        let ny = 3 + (next_u64(&mut st) % 3) as usize;
        let scale = match seed % 5 {
            0 => 1.0,
            1 => 1e-9,
            2 => 1e-80, // exercises subnormal determinant guard in NQ::from_tri
            3 => 1e4,
            _ => 0.0, // completely collapsed zero-area mesh
        };
        let mut pos = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            for i in 0..=nx {
                let mut p = [
                    scale * (i as f64 + 0.2 * (next_f64(&mut st) - 0.5)),
                    scale * (j as f64 + 0.2 * (next_f64(&mut st) - 0.5)),
                    scale * 0.3 * (next_f64(&mut st) - 0.5),
                ];
                if next_u64(&mut st).is_multiple_of(5) && !pos.is_empty() {
                    // Duplicate a previous vertex coordinate -> exact zero-area triangles / zero-area wedges
                    p = pos[pos.len() - 1];
                } else if next_u64(&mut st).is_multiple_of(6) {
                    // Collinear projection -> zero-area triangle with non-zero edge lengths
                    p[1] = p[0];
                    p[2] = 0.0;
                }
                pos.push(p);
            }
        }
        let id = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
        let mut tris = Vec::new();
        let mut w = WedgeAttrs::default();
        for j in 0..ny {
            for i in 0..nx {
                for tri in [[id(i, j), id(i + 1, j), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i, j + 1)]] {
                    tris.push(tri);
                    let oppose = next_u64(&mut st).is_multiple_of(4);
                    for _ in 0..3 {
                        w.uv0.push([next_f64(&mut st) as f32, next_f64(&mut st) as f32]);
                        let raw = [next_f64(&mut st) - 0.5, next_f64(&mut st) - 0.5, if oppose { -1.0 } else { 1.0 }];
                        let n = unit(raw);
                        w.normal.push(n.map(|x| x as f32));
                    }
                }
            }
        }
        let m = TriMesh::new(pos, tris);
        let mode = if seed % 2 == 0 { "slide" } else { "locked" };
        let creases = if (seed / 2).is_multiple_of(2) { "lock" } else { "cost" };
        let fix = match seed % 3 {
            0 => "repair",
            1 => "refuse",
            _ => "off",
        };
        let seam_deg = if seed.is_multiple_of(7) { 90.0 } else { 10.0 };
        let nw = [0.03, 1.0, 1e3][(seed as usize) % 3];
        let target = (m.n_faces() / 3).max(2);
        let (dp, ap) = decimate_params_from_json(&serde_json::json!({
            "target_faces": target,
            "attributes": {
                "seam_mode": mode,
                "normal_creases": creases,
                "normal_fix": fix,
                "normal_seam_deg": seam_deg,
                "normal_weight": nw
            }
        }))
        .unwrap();
        match decimate_attrs(&m, &w, &dp, &ap) {
            Ok(out) => {
                ok_count += 1;
                for p in &out.mesh.positions {
                    assert!(p.iter().all(|x| x.is_finite()), "seed {seed}: non-finite position {p:?}");
                }
                for u in &out.attrs.uv0 {
                    assert!(u.iter().all(|x| x.is_finite()), "seed {seed}: non-finite uv {u:?}");
                }
                for n in &out.attrs.normal {
                    assert!(n.iter().all(|x| x.is_finite()), "seed {seed}: non-finite normal {n:?}");
                    let l = ((n[0] as f64).powi(2) + (n[1] as f64).powi(2) + (n[2] as f64).powi(2)).sqrt();
                    assert!((l - 1.0).abs() < 1e-3, "seed {seed}: non-unit normal {n:?} (len={l})");
                }
                assert!(out.report.stretch_p95.is_finite(), "seed {seed}: non-finite stretch_p95");
                assert!(out.report.seam_length_out.is_finite(), "seed {seed}: non-finite seam_length_out");
            }
            Err(fymesher_core::Error::Invalid(_)) | Err(fymesher_core::Error::Topology(_)) => {}
            Err(e) => panic!("seed {seed}: unexpected error variant: {e}"),
        }
    }
    assert!(ok_count > 0, "all 200 degenerate seeds returned Err; no output checked");
}

/// The FYM-A9 red-first fixture: 50 % decimation of the support-loop column. Without the term the surviving flat faces
/// interpolate the bevel normal (large error); with it the strips survive (small error). Both seam modes.
#[test]
fn support_loops_survive_with_the_normal_quadric() {
    let eps = 0.05;
    let (m, w) = support_loop_column(eps, 4, 3, 3.0);
    let target = m.n_faces() / 2;
    for mode in ["slide", "locked"] {
        let off = run(&m, &w, target, mode, 0.0);
        let on = run(&m, &w, target, mode, w_on());
        let (e_off, b_off) = surface_err(&off, eps);
        let (e_on, b_on) = surface_err(&on, eps);
        eprintln!(
            "{mode}: faces {} -> off {} / on {}; mean err off {e_off:.2} deg ({:.1} % > 10 deg) | on {e_on:.2} deg ({:.1} % > 10 deg)",
            m.n_faces(),
            off.mesh.n_faces(),
            on.mesh.n_faces(),
            100.0 * b_off,
            100.0 * b_on
        );
        assert!(on.mesh.n_faces() <= target, "{mode}: the budget is still reached with the term");
        assert!(e_off > 5.0, "{mode}: without the term the bevel normal bleeds over the flat faces: {e_off:.2} deg");
        assert!(e_on < 1.0, "{mode}: with the term the support strips survive: {e_on:.2} deg");
        for n in &on.attrs.normal {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((l - 1.0).abs() < 1e-4, "unit normals: {l}");
        }
        assert!(on.report.normals_opposed_out <= on.report.normals_opposed_in);
        assert_eq!(on.report.opened_seams, 0);
    }
}

/// With weight 0 the run is the FYM-A8 run (no normal quadric built): a struct-level 0 and the recipe key 0 give the
/// same bytes (the CLI byte identity vs main is checked in the hand-back, out/attrs_v09/byteid).
#[test]
fn weight_zero_is_the_a8_run() {
    let (m, w) = support_loop_column(0.05, 4, 3, 3.0);
    let (dp, ap) = decimate_params_from_json(&serde_json::json!({"target_faces": 72, "attributes": {"seam_mode": "slide"}})).unwrap();
    let ap0 = AttrDecimateParams { normal_weight: 0.0, ..ap.clone() };
    let a = decimate_attrs(&m, &w, &dp, &ap0).unwrap();
    let b = run(&m, &w, 72, "slide", 0.0);
    assert_eq!(a.mesh.triangles, b.mesh.triangles);
    assert_eq!(
        a.mesh.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>(),
        b.mesh.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>()
    );
    assert_eq!(
        a.attrs.normal.iter().map(|p| p.map(f32::to_bits)).collect::<Vec<_>>(),
        b.attrs.normal.iter().map(|p| p.map(f32::to_bits)).collect::<Vec<_>>()
    );
}

#[test]
fn normal_quadric_is_deterministic_across_thread_counts() {
    let (m, w) = support_loop_column(0.05, 4, 3, 3.0);
    let go = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let o = run(&m, &w, 60, "slide", w_on());
            (
                o.mesh.triangles.clone(),
                o.mesh.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>(),
                o.attrs.normal.iter().map(|n| n.map(f32::to_bits)).collect::<Vec<_>>(),
            )
        })
    };
    assert_eq!(go(1), go(16));
}
