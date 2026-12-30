//! FYM-A7: with `normal_creases: "cost"` a NORMAL-ONLY crease (UV / colour / material continuous across the edge,
//! only the corner normals differ beyond `normal_seam_deg`) is not a protected curve: its vertices may collapse, each
//! side keeps its own wedge normal, and the geometric quadric prices flattening. `"lock"` = the A3..A6 behaviour.
//! Fixtures: a chain-link torus (8-sided tube, flat-shaded across the tube = 8 crease loops, plus the UV wrap seams)
//! and a bevelled box (flat-shaded, continuous planar UV projection: every hard edge is normal-only).

use fymesher_core::attrs::decimate::*;
use fymesher_core::attrs::{MatRef, WedgeAttrs};
use fymesher_core::mesh::TriMesh;
use std::collections::HashMap;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn mat() -> Vec<MatRef> {
    vec![MatRef { name: Some("m".into()), base_color: None }]
}

/// Chain-link torus: `nu` flat facets around the tube (radius `r`), `nv` segments around the ring (radius 1). Corner
/// normals are constant across a tube facet (angle at the facet middle) and follow the ring: the `nu` edges loops
/// between facets are normal-only creases (360 / nu degrees). UVs: `islands` charts along the ring (`u = i / nu`,
/// `v` runs 0..1 per chart): the chart borders are UV seam rings that cross every crease loop (the lantern's
/// pattern: short hard creases meeting UV seams at junctions), plus the wrap seam at `i = 0`.
fn chain_link(nu: usize, nv: usize, r: f64, islands: usize) -> (TriMesh, WedgeAttrs) {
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
    let mut w = WedgeAttrs { materials: mat(), ..Default::default() };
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
    (TriMesh::new(pos, tris), w)
}

/// Bevelled box `[-1, 1]^3`, bevel width `d`, main faces `n x n`, bevel strips `n x 1`, corner triangles; flat
/// normals per facet; UV = a linear projection (no UV seam anywhere), one material.
fn bevelled_box(n: usize, d: f64) -> (TriMesh, WedgeAttrs) {
    let e = 1.0 - d;
    let mut polys: Vec<Vec<Vec<V3>>> = Vec::new(); // each poly: grid rows of points (quad grids) or a triangle
    let lerp = |a: V3, b: V3, t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    let quad_grid = |p00: V3, p10: V3, p01: V3, p11: V3, nx: usize, ny: usize| -> Vec<Vec<V3>> {
        (0..=ny)
            .map(|y| {
                let t = y as f64 / ny as f64;
                let (l, r) = (lerp(p00, p01, t), lerp(p10, p11, t));
                (0..=nx).map(|x| lerp(l, r, x as f64 / nx as f64)).collect()
            })
            .collect()
    };
    // axis-permuted point: k = the axis of the face, s = its sign
    let ax = |k: usize, s: f64, u: f64, v: f64| -> V3 {
        let mut p = [0.0; 3];
        p[k] = s;
        p[(k + 1) % 3] = u;
        p[(k + 2) % 3] = v;
        p
    };
    let mut tris_pts: Vec<[V3; 3]> = Vec::new();
    for k in 0..3 {
        for s in [-1.0, 1.0] {
            polys.push(quad_grid(ax(k, s, -e, -e), ax(k, s, e, -e), ax(k, s, -e, e), ax(k, s, e, e), n, n));
        }
    }
    // strips: edge between axis k (sign s) and axis k2 = (k+1)%3 (sign s2), running along k3 = (k+2)%3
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
    let mut ids: HashMap<[i64; 3], u32> = HashMap::new();
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut w = WedgeAttrs { materials: mat(), ..Default::default() };
    for mut t in tris_pts {
        let g = cross(sub(t[1], t[0]), sub(t[2], t[0]));
        let c = [(t[0][0] + t[1][0] + t[2][0]) / 3.0, (t[0][1] + t[1][1] + t[2][1]) / 3.0, (t[0][2] + t[1][2] + t[2][2]) / 3.0];
        if dot(g, c) < 0.0 {
            t.swap(1, 2);
        }
        let nrm = unit(cross(sub(t[1], t[0]), sub(t[2], t[0])));
        let tri = t.map(|p| {
            let key = p.map(|x| (x * 1e9).round() as i64);
            *ids.entry(key).or_insert_with(|| {
                pos.push(p);
                (pos.len() - 1) as u32
            })
        });
        tris.push(tri);
        for p in t {
            // linear projection with kernel (1, 2, 4): no facet contains it, so no UV triangle is degenerate
            w.uv0.push([(0.25 * (4.0 * p[0] - p[2]) + 0.5) as f32, (0.25 * (2.0 * p[0] - p[1]) + 0.5) as f32]);
            w.normal.push(nrm.map(|x| x as f32));
        }
        w.material.push(0);
    }
    (TriMesh::new(pos, tris), w)
}

/// Area-weighted mean angle (degrees) between a carried corner normal and its face's geometric normal.
fn mean_shading_dev_deg(m: &TriMesh, w: &WedgeAttrs) -> f64 {
    let (mut s, mut aw) = (0.0, 0.0);
    for (f, t) in m.triangles.iter().enumerate() {
        let [a, b, c] = t.map(|v| m.positions[v as usize]);
        let g = cross(sub(b, a), sub(c, a));
        let ar = dot(g, g).sqrt();
        if ar <= 1e-12 {
            continue;
        }
        let g = unit(g);
        for k in 0..3 {
            let n = unit(w.normal[3 * f + k].map(f64::from));
            s += ar * dot(g, n).clamp(-1.0, 1.0).acos().to_degrees();
            aw += ar;
        }
    }
    s / aw
}

/// Largest angle (degrees) between a carried corner normal and its face's geometric normal.
fn max_shading_dev_deg(m: &TriMesh, w: &WedgeAttrs) -> f64 {
    let mut worst: f64 = 0.0;
    for (f, t) in m.triangles.iter().enumerate() {
        let [a, b, c] = t.map(|v| m.positions[v as usize]);
        let g = cross(sub(b, a), sub(c, a));
        if dot(g, g) <= 1e-24 {
            continue;
        }
        let g = unit(g);
        for k in 0..3 {
            let n = unit(w.normal[3 * f + k].map(f64::from));
            worst = worst.max(dot(g, n).clamp(-1.0, 1.0).acos().to_degrees());
        }
    }
    worst
}

fn run(m: &TriMesh, w: &WedgeAttrs, target: usize, creases: &str, mode: &str) -> AttrDecimateOut {
    let (dp, ap) = decimate_params_from_json(&serde_json::json!({
        "target_faces": target,
        "attributes": { "normal_creases": creases, "seam_mode": mode }
    }))
    .unwrap();
    decimate_attrs(m, w, &dp, &ap).unwrap()
}

#[test]
fn fixtures_have_normal_only_creases() {
    let p = AttrDecimateParams::default();
    let (m, w) = chain_link(8, 48, 0.25, 6);
    let (hard, crease) = seam_edges_split(&m, &w, &p);
    assert_eq!(crease.len(), 7 * 48, "8 crease loops of 48 edges; the loop on the UV wrap seam is a hard seam");
    assert!(!hard.is_empty());
    let (m, w) = bevelled_box(6, 0.15);
    let (hard, crease) = seam_edges_split(&m, &w, &p);
    assert!(hard.is_empty(), "the box has no UV seam: {}", hard.len());
    assert!(crease.len() >= 24 * 6, "{}", crease.len());
    assert!(max_shading_dev_deg(&m, &w) < 1e-3);
}

/// The chain link with `lock` cannot go below its crease curves (every tube edge connects two curves); with `cost`
/// it reaches the 25 % budget, and creases survive with split normals while no corner normal opposes its face.
#[test]
fn chain_link_cost_mode_reaches_budget_where_lock_stalls() {
    let (m, w) = chain_link(8, 48, 0.25, 6);
    let target = m.n_faces() / 10;
    for mode in ["locked", "slide"] {
        let lock = run(&m, &w, target, "lock", mode);
        let cost = run(&m, &w, target, "cost", mode);
        eprintln!(
            "chain {mode}: target {target} lock {} (lj {}) cost {} (lj {}) along {} across {} crease_out {} dev {:.2} mean {:.2} (lock mean {:.2})",
            lock.mesh.n_faces(),
            lock.report.locked_junctions,
            cost.mesh.n_faces(),
            cost.report.locked_junctions,
            cost.report.crease_collapses_along,
            cost.report.crease_collapses_across,
            cost.report.normal_crease_edges_out,
            max_shading_dev_deg(&cost.mesh, &cost.attrs),
            mean_shading_dev_deg(&cost.mesh, &cost.attrs),
            mean_shading_dev_deg(&lock.mesh, &lock.attrs)
        );
        assert!(!lock.report.budget_reached, "{mode}: fixture premise: lock stalls ({} faces)", lock.mesh.n_faces());
        assert!(cost.report.budget_reached, "{mode}: cost must reach {target}: {} faces; {:?}", cost.mesh.n_faces(), cost.report);
        let r = &cost.report;
        assert_eq!(r.normal_creases, "cost");
        assert_eq!(lock.report.normal_creases, "lock");
        assert!(r.locked_junctions < r.locked_junctions_lock, "{mode}: {} vs {}", r.locked_junctions, r.locked_junctions_lock);
        assert_eq!(lock.report.locked_junctions, lock.report.locked_junctions_lock);
        assert_eq!(r.normal_crease_edges_in, 7 * 48);
        assert!(r.normal_crease_edges_out > 0, "{mode}: hard edges must survive as split normals");
        assert!(r.crease_collapses_along > 0, "{mode}: {:?}", r);
        assert!(r.normals_opposed_out <= r.normals_opposed_in, "{mode}: {:?}", r);
        assert_eq!(r.uv_flips_out, 0, "{mode}");
        assert_eq!(r.opened_seams, 0, "{mode}");
        let dev = max_shading_dev_deg(&cost.mesh, &cost.attrs);
        assert!(dev < 90.0, "{mode}: no carried normal turns away from its face: {dev}");
        let mean = mean_shading_dev_deg(&cost.mesh, &cost.attrs);
        assert!(mean < 35.0, "{mode}: smooth sane normals where creases were collapsed away: mean {mean}");
    }
}

/// Flat-shaded bevelled box: with `cost` every surviving face keeps a flat (facet) normal, i.e. hard edges that
/// survive still have split normals on both sides, and the count of output faces is not above `lock`'s.
#[test]
fn bevelled_box_cost_mode_keeps_flat_shading() {
    let (m, w) = bevelled_box(6, 0.15);
    for (frac, mode) in [(0.25, "locked"), (0.10, "locked"), (0.25, "slide"), (0.10, "slide")] {
        let target = ((m.n_faces() as f64) * frac) as usize;
        let lock = run(&m, &w, target, "lock", mode);
        let cost = run(&m, &w, target, "cost", mode);
        assert!(cost.mesh.n_faces() <= lock.mesh.n_faces(), "{mode} {frac}: {} vs {}", cost.mesh.n_faces(), lock.mesh.n_faces());
        let dev = max_shading_dev_deg(&cost.mesh, &cost.attrs);
        eprintln!("box {mode} {frac}: target {target} lock {} cost {} dev {dev:.3} crease_out {}", lock.mesh.n_faces(), cost.mesh.n_faces(), cost.report.normal_crease_edges_out);
        assert!(dev < 1.0, "{mode} {frac}: a facet normal drifted {dev} deg from its face");
        let r = &cost.report;
        assert!(r.normal_crease_edges_out >= 24, "{mode} {frac}: the box's 24 hard edges keep split normals: {:?}", r);
        assert!(r.normals_opposed_out <= r.normals_opposed_in);
        assert_eq!(r.uv_flips_out, 0);
    }
}

/// The default is `lock` (FYM-A7v lead decision: byte-identical `--attributes` outputs until `FYM-OQ-18` is decided);
/// `cost` is opt-in; a bad value is refused.
#[test]
fn default_is_lock_cost_is_opt_in_and_bad_value_is_refused() {
    let (m, w) = chain_link(8, 32, 0.25, 4);
    let target = m.n_faces() / 4;
    let (dp, ap) = decimate_params_from_json(&serde_json::json!({ "target_faces": target })).unwrap();
    assert_eq!(ap.normal_creases, NormalCreases::Lock);
    assert_eq!(AttrDecimateParams::default().normal_creases, NormalCreases::Lock);
    let d = decimate_attrs(&m, &w, &dp, &ap).unwrap();
    let explicit = run(&m, &w, target, "lock", "locked");
    assert_eq!(d.mesh.positions, explicit.mesh.positions);
    assert_eq!(d.mesh.triangles, explicit.mesh.triangles);
    assert_eq!(d.attrs.normal, explicit.attrs.normal);
    assert_eq!(d.attrs.uv0, explicit.attrs.uv0);
    assert_eq!(d.report.normal_creases, "lock");
    assert_eq!(
        d.report.crease_collapses_along + d.report.crease_collapses_across,
        0,
        "default lock never collapses across a crease"
    );
    // FYM-A9v: with `DEFAULT_NORMAL_WEIGHT = 0.0`, the original FYM-A7 default face-count comparison holds directly,
    // AND we also verify the opt-in `normal_weight: 0.03` guarantees.
    let cost = run(&m, &w, target, "cost", "locked");
    assert_eq!(cost.report.normal_creases, "cost");
    assert!(cost.mesh.n_faces() < d.mesh.n_faces(), "opt-in cost unlocks normal-only creases on chain_link");
    assert!(cost.report.locked_junctions < d.report.locked_junctions);
    assert!(cost.report.crease_collapses_along > 0);
    let run_nw = |creases: &str, tgt: usize, nw: f64| {
        let (dp, ap) = decimate_params_from_json(&serde_json::json!({
            "target_faces": tgt,
            "attributes": { "normal_creases": creases, "seam_mode": "locked", "normal_weight": nw }
        }))
        .unwrap();
        decimate_attrs(&m, &w, &dp, &ap).unwrap()
    };
    let (lock03, cost03) = (run_nw("lock", target, 0.03), run_nw("cost", target, 0.03));
    assert_eq!(cost03.report.normal_creases, "cost");
    assert!(cost03.report.locked_junctions < lock03.report.locked_junctions);
    assert!(cost03.report.crease_collapses_along > 0);
    assert_eq!(cost03.report.uv_flips_out, 0);
    assert_eq!(cost03.report.opened_seams, 0);
    assert!(cost03.report.normals_opposed_out <= cost03.report.normals_opposed_in);
    let (lock_deep, cost_deep) = (run_nw("lock", 40, 0.03), run_nw("cost", 40, 0.03));
    assert!(
        cost_deep.mesh.n_faces() < lock_deep.mesh.n_faces(),
        "below lock's 32-junction lower bound, cost reaches fewer faces than lock under normal_weight=0.03 too ({} vs {})",
        cost_deep.mesh.n_faces(),
        lock_deep.mesh.n_faces()
    );
    let err = decimate_params_from_json(&serde_json::json!({ "target_faces": 10, "attributes": { "normal_creases": "soft" } }))
        .expect_err("bad value refused")
        .to_string();
    assert!(err.contains("normal_creases"), "{err}");
}

/// Planar `4 x ny` quad sheet (`z = 0`, zero 3D QEM everywhere) whose middle column `ix = 2` follows a strictly
/// curved polyline `x_seam(y) = 0.3 * sin(pi * y / ny)` so interior curve collapses exceed `curve_tol = 0`.
#[allow(clippy::type_complexity)]
fn curved_seam_sheet(
    ny: usize,
    split_uv_at_mid: bool,
    split_color_at_mid: bool,
    split_mat_at_mid: bool,
    normal_crease_row: Option<usize>,
    split_normal_at_mid: bool,
) -> (TriMesh, WedgeAttrs, Vec<V3>) {
    let nx = 4usize;
    let mut pos = Vec::new();
    let mut seam_pts = Vec::new();
    for iy in 0..=ny {
        let yf = iy as f64 / ny as f64;
        let xs = 0.3 * (std::f64::consts::PI * yf).sin();
        let cols = [-1.0, -0.5 + 0.5 * xs, xs, 0.5 + 0.5 * xs, 1.0];
        seam_pts.push([xs, yf, 0.0]);
        for &x in &cols {
            pos.push([x, yf, 0.0]);
        }
    }
    let vid = |ix: usize, iy: usize| (iy * (nx + 1) + ix) as u32;
    let mut tris = Vec::new();
    let mut w = WedgeAttrs {
        materials: if split_mat_at_mid {
            vec![
                MatRef { name: Some("m0".into()), base_color: None },
                MatRef { name: Some("m1".into()), base_color: None },
            ]
        } else {
            mat()
        },
        ..Default::default()
    };
    for iy in 0..ny {
        for ix in 0..nx {
            let right = ix >= 2;
            let mut nrm = [0.0f64, 0.0, 1.0];
            if split_normal_at_mid {
                nrm[0] = if right { 0.35 } else { -0.35 };
            }
            if let Some(crow) = normal_crease_row {
                nrm[1] = if iy >= crow { 0.35 } else { -0.35 };
            }
            let nrm = unit(nrm).map(|v| v as f32);
            let col = if right { [0.1f32, 0.2, 0.9, 1.0] } else { [0.9f32, 0.1, 0.1, 1.0] };
            let mid_mat = if split_mat_at_mid && right { 1u32 } else { 0u32 };
            for tri in [
                [vid(ix, iy), vid(ix + 1, iy), vid(ix + 1, iy + 1)],
                [vid(ix, iy), vid(ix + 1, iy + 1), vid(ix, iy + 1)],
            ] {
                tris.push(tri);
                for v in tri {
                    let p = pos[v as usize];
                    let u_off = if split_uv_at_mid && right { 0.35 } else { 0.0 };
                    w.uv0.push([(0.25 * (p[0] + 1.0) + u_off) as f32, p[1] as f32]);
                    w.normal.push(nrm);
                    if split_color_at_mid {
                        w.color0.push(col);
                    }
                }
                w.material.push(mid_mat);
            }
        }
    }
    (TriMesh::new(pos, tris), w, seam_pts)
}

/// FYM-A7v (kills `crease_kind` always 0, and verifies UV-dart edges are not miscounted as normal-only creases):
/// `cost` reports both `crease_collapses_along > 0` and `crease_collapses_across > 0` on `bevelled_box`, while a
/// UV-dart mesh with `normal_crease_edges_in == 0` (UVs touch at one apex vertex with split normals, UVs split at the
/// other endpoint of every midline edge) reports 0 along and 0 across collapses.
#[test]
fn crease_collapse_counters_track_along_and_across_and_ignore_uv_darts() {
    let (m, w) = bevelled_box(6, 0.15);
    let target = m.n_faces() / 10;
    for mode in ["locked", "slide"] {
        let cost = run(&m, &w, target, "cost", mode);
        assert!(
            cost.report.crease_collapses_along > 0,
            "{mode}: expected along-crease collapses > 0: {:?}",
            cost.report
        );
        assert!(
            cost.report.crease_collapses_across > 0,
            "{mode}: expected across-crease collapses > 0: {:?}",
            cost.report
        );
        let lock = run(&m, &w, target, "lock", mode);
        assert_eq!(lock.report.crease_collapses_along, 0, "{mode}");
        assert_eq!(lock.report.crease_collapses_across, 0, "{mode}");
    }

    // UV-dart sheet: straight midline x = 0 (4 x 4 quads = 32 faces); at (ix=2, iy=2) UVs agree on both sides while
    // normals differ by ~39 deg, and at iy != 2 UVs split across ix=2 -> every ix=2 edge is a hard UV seam, so
    // normal_crease_edges_in == 0. Collapsing along/onto (ix=2, iy=2) must NOT increment crease_collapses_*.
    let (nx, ny) = (4usize, 4usize);
    let mut pos = Vec::new();
    for iy in 0..=ny {
        for ix in 0..=nx {
            let x = -1.0 + 2.0 * (ix as f64 / nx as f64);
            let y = iy as f64 / ny as f64;
            pos.push([x, y, 0.0]);
        }
    }
    let vid = |ix: usize, iy: usize| (iy * (nx + 1) + ix) as u32;
    let apex = vid(2, 2);
    let mut tris = Vec::new();
    let mut wd = WedgeAttrs { materials: mat(), ..Default::default() };
    for iy in 0..ny {
        for ix in 0..nx {
            let right = ix >= 2;
            let nrm = unit([if right { 0.35 } else { -0.35 }, 0.0, 1.0]).map(|v| v as f32);
            for tri in [
                [vid(ix, iy), vid(ix + 1, iy), vid(ix + 1, iy + 1)],
                [vid(ix, iy), vid(ix + 1, iy + 1), vid(ix, iy + 1)],
            ] {
                tris.push(tri);
                for v in tri {
                    let p = pos[v as usize];
                    let u_off = if right && v != apex { 0.35 } else { 0.0 };
                    wd.uv0.push([(0.25 * (p[0] + 1.0) + u_off) as f32, p[1] as f32]);
                    wd.normal.push(nrm);
                }
                wd.material.push(0);
            }
        }
    }
    let md = TriMesh::new(pos, tris);
    let (_hard, crease) = seam_edges_split(&md, &wd, &AttrDecimateParams::default());
    assert!(crease.is_empty(), "UV-dart edges differ in UV at one end, so 0 normal-only creases");
    for mode in ["locked", "slide"] {
        let out = run(&md, &wd, 8, "cost", mode);
        assert!(out.mesh.n_faces() < md.n_faces());
        assert_eq!(out.report.normal_crease_edges_in, 0);
        assert_eq!(out.report.normal_crease_edges_out, 0);
        assert_eq!(
            out.report.crease_collapses_along, 0,
            "{mode}: UV-dart seam collapse miscounted as along normal crease: {:?}",
            out.report
        );
        assert_eq!(
            out.report.crease_collapses_across, 0,
            "{mode}: UV-dart vertex touch miscounted as across normal crease: {:?}",
            out.report
        );
    }
}

/// FYM-A7v (kills `cost mode also drops UV seams from tracing` and `seam_edges_split` dropping UV+normal seams):
/// with `normal_creases: "cost"`, hard UV seams (including UV+normal seams) remain traced into protected curves and
/// cannot collapse away across a curved `curve_tol = 0` seam while a perpendicular normal-only crease collapses freely.
#[test]
fn cost_mode_keeps_uv_seams_traced_and_protected() {
    let (m_ring, w_ring) = chain_link(8, 48, 0.25, 6);
    let (hard_ring, _) = seam_edges_split(&m_ring, &w_ring, &AttrDecimateParams::default());
    let expected_curves = trace_curves(&hard_ring).len();
    assert!(expected_curves >= 12);
    for mode in ["locked", "slide"] {
        let cost = run(&m_ring, &w_ring, m_ring.n_faces() / 10, "cost", mode);
        assert_eq!(cost.report.seam_curves, expected_curves, "{mode}: UV seams must stay traced in cost mode");
        assert!(cost.report.locked_junctions >= 6, "{mode}: UV seam junctions must stay locked in cost mode");
    }

    // Curved UV+normal seam at ix=2 (9 non-collinear vertices in z=0) + perpendicular normal-only crease at iy=4.
    // With curve_tol=0 and relax_to_budget=false, all 9 curved UV-seam vertices MUST survive at exact coordinates,
    // while the normal-only crease collapses so faces drop well below 64.
    let (m, w, seam_pts) = curved_seam_sheet(8, true, false, false, Some(4), true);
    let (dp, ap) = decimate_params_from_json(&serde_json::json!({
        "target_faces": 16,
        "attributes": {
            "normal_creases": "cost",
            "seam_mode": "locked",
            "curve_tol": 0.0,
            "relax_to_budget": false
        }
    }))
    .unwrap();
    let d = decimate_attrs(&m, &w, &dp, &ap).unwrap();
    assert!(d.report.normal_crease_edges_in > 0);
    assert!(d.report.crease_collapses_along + d.report.crease_collapses_across > 0);
    assert_eq!(d.report.seam_curves, 1);
    for sp in &seam_pts {
        assert!(
            d.mesh.positions.iter().any(|q| dot(sub(*q, *sp), sub(*q, *sp)) < 1e-18),
            "curved UV+normal seam vertex {sp:?} was moved or deleted in cost mode"
        );
    }
}

/// FYM-A7v (kills `the normal-only test ignores colour / material`):
/// an edge with continuous UVs and split normals that ALSO differs in `color0` or `material` is a hard seam, NOT a
/// normal-only crease, and stays protected in `normal_creases: "cost"`.
#[test]
fn normal_only_test_respects_colour_and_material_seams() {
    let p = AttrDecimateParams::default();
    for (label, split_col, split_mat) in [("colour+normal", true, false), ("material+normal", false, true)] {
        let (m, w, seam_pts) = curved_seam_sheet(8, false, split_col, split_mat, None, true);
        let (hard, crease) = seam_edges_split(&m, &w, &p);
        assert_eq!(hard.len(), 8, "{label}: all 8 midline edges must be hard seams");
        assert!(crease.is_empty(), "{label}: 0 edges may be classified normal-only, got {}", crease.len());

        let (dp, ap) = decimate_params_from_json(&serde_json::json!({
            "target_faces": 12,
            "attributes": {
                "normal_creases": "cost",
                "seam_mode": "locked",
                "curve_tol": 0.0,
                "relax_to_budget": false
            }
        }))
        .unwrap();
        let d = decimate_attrs(&m, &w, &dp, &ap).unwrap();
        assert_eq!(d.report.normal_crease_edges_in, 0, "{label}");
        assert_eq!(d.report.seam_curves, 1, "{label}");
        assert_eq!(d.report.locked_junctions, 2, "{label}");
        for sp in &seam_pts {
            assert!(
                d.mesh.positions.iter().any(|q| dot(sub(*q, *sp), sub(*q, *sp)) < 1e-18),
                "{label}: curved seam vertex {sp:?} was moved or deleted in cost mode"
            );
        }
    }
}
