//! FYM-Q7: route A's lattice extraction on thin walls and nested shells. Self-intersections appeared on a scanned bust
//! (an open sheet the close step turns into a thin closed shell) and on a generated double-shell sweatshirt: 19 % and
//! 51 % of the output triangles intersected other triangles. Cause: a quad vertex (the mean lattice point of its
//! cluster) was projected onto the NEAREST point of the working copy, which on a wall thinner than the lattice spacing
//! is often the other sheet; the flip test looked up its reference normal the same way. The fix projects onto the
//! sheet whose normal agrees with the cluster's vertex normals (`extract::closest_on_sheet`); `extract.oriented_projection
//! = false` restores the old projection (kept to show the defect here). FYM-Q7f: the switch is off by default
//! (improvements limited to edge cases are opt-in); `--params '{"extract":{"oriented_projection":true}}'` turns it on.

use fymesher_core::bvh::Bvh;
use fymesher_core::diagnose::tritri::tri_tri;
use fymesher_core::math::*;
use fymesher_core::primitives::icosphere;
use fymesher_core::quad::{self, QuadParams};
use fymesher_core::TriMesh;

/// Faces of `tm` that intersect a face they share no vertex with (Moller 1997, as `diagnose --self-intersections`).
fn self_intersecting_faces(tm: &TriMesh) -> usize {
    si_mask(tm).iter().filter(|h| **h).count()
}

/// Per face: does it intersect a face it shares no vertex with.
fn si_mask(tm: &TriMesh) -> Vec<bool> {
    let bvh = Bvh::from_mesh(tm);
    let mut hit = vec![false; tm.n_faces()];
    let mut buf = Vec::new();
    for (f, t) in tm.triangles.iter().enumerate() {
        let tv = t.map(|v| tm.positions[v as usize]);
        let lo = [0, 1, 2].map(|k| tv.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min));
        let hi = [0, 1, 2].map(|k| tv.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max));
        bvh.query_box(lo, hi, &mut buf);
        for &j in &buf {
            let tj = tm.triangles[j as usize];
            if j as usize <= f || tj.iter().any(|v| t.contains(v)) {
                continue;
            }
            if tri_tri(tv, tj.map(|v| tm.positions[v as usize])) {
                hit[f] = true;
                hit[j as usize] = true;
            }
        }
    }
    hit
}

/// Self-intersecting faces whose centroid lies within `h` of the plane z = 0 (the cup's rim band).
fn si_near_rim(tm: &TriMesh, h: f64) -> usize {
    let m = si_mask(tm);
    (0..tm.n_faces()).filter(|&f| m[f] && { let (a, b, c) = tm.tri(f); ((a[2] + b[2] + c[2]) / 3.0).abs() < h }).count()
}

fn signed_volume(m: &TriMesh) -> f64 {
    m.triangles.iter().map(|t| dot(m.positions[t[0] as usize], cross(m.positions[t[1] as usize], m.positions[t[2] as usize])) / 6.0).sum()
}

/// A closed thin-walled cup: the outer hemisphere (radius 1), a rim band of width `t` in z = 0 and the inner hemisphere
/// (radius 1 - t). What `close` makes of an open scanned sheet (the bust) and the shape of a generated double shell.
fn thin_cup(t: f64, nlat: usize, nlon: usize) -> TriMesh {
    let mut pos: Vec<V3> = Vec::new();
    // rings from the outer pole down to the outer equator, then the inner equator up to the inner pole
    let mut rings: Vec<(f64, f64)> = Vec::new(); // (radius, theta)
    for i in 1..=nlat {
        rings.push((1.0, i as f64 / nlat as f64 * std::f64::consts::FRAC_PI_2));
    }
    for i in (1..=nlat).rev() {
        rings.push((1.0 - t, i as f64 / nlat as f64 * std::f64::consts::FRAC_PI_2));
    }
    pos.push([0.0, 0.0, 1.0]);
    for &(r, th) in &rings {
        for j in 0..nlon {
            let ph = j as f64 / nlon as f64 * std::f64::consts::TAU;
            pos.push([r * th.sin() * ph.cos(), r * th.sin() * ph.sin(), r * th.cos()]);
        }
    }
    pos.push([0.0, 0.0, 1.0 - t]);
    let last = (pos.len() - 1) as u32;
    let ring = |k: usize, j: usize| (1 + k * nlon + j % nlon) as u32;
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for j in 0..nlon {
        tris.push([0, ring(0, j), ring(0, j + 1)]);
    }
    for k in 0..rings.len() - 1 {
        for j in 0..nlon {
            let (a, b, c, d) = (ring(k, j), ring(k, j + 1), ring(k + 1, j + 1), ring(k + 1, j));
            tris.push([a, d, c]);
            tris.push([a, c, b]);
        }
    }
    let kl = rings.len() - 1;
    for j in 0..nlon {
        tris.push([last, ring(kl, j + 1), ring(kl, j)]);
    }
    let mut m = TriMesh::new(pos, tris);
    if signed_volume(&m) < 0.0 {
        for t in &mut m.triangles {
            t.swap(1, 2);
        }
    }
    m
}

/// Two nested spheres (radius 1 outward, radius 1 - t inward: a hollow ball, two components).
fn nested_spheres(t: f64) -> TriMesh {
    let a = icosphere(1.0, 5);
    let mut b = icosphere(1.0 - t, 5);
    for tri in &mut b.triangles {
        tri.swap(1, 2);
    }
    let off = a.positions.len() as u32;
    let mut pos = a.positions.clone();
    pos.extend(b.positions);
    let mut tris = a.triangles.clone();
    tris.extend(b.triangles.iter().map(|t| t.map(|v| v + off)));
    TriMesh::new(pos, tris)
}

fn params(oriented: bool) -> QuadParams {
    let mut p = QuadParams { refit: quad::refit::RefitParams { samples: 40_000, ..Default::default() }, ..Default::default() };
    p.extract.oriented_projection = oriented;
    // FYM-Q8: `false` = the plain nearest point everywhere (no retry of an inside-out extraction either)
    p.extract.oriented_if_inverted = oriented;
    p
}

/// (self-intersecting faces, faces) of the triangulated LOD0.
fn run(m: &TriMesh, budget: usize, oriented: bool) -> (usize, usize, quad::QuadReport) {
    let (lods, rep, _) = quad::quad_remesh_work(m, Some(m.clone()), &[budget], &params(oriented), &quad::RouteA).unwrap();
    let tm = lods[0].triangulate();
    eprintln!("  oriented={oriented}: self-intersecting faces near z = 0: {}", si_near_rim(&tm, 0.1));
    (self_intersecting_faces(&tm), tm.n_faces(), rep)
}

#[test]
fn q7_thin_cup_is_closed_and_outward() {
    let m = thin_cup(0.03, 32, 128);
    assert!(signed_volume(&m) > 0.0);
    assert_eq!(self_intersecting_faces(&m), 0, "the synthetic input itself is clean");
    let mut ec: std::collections::HashMap<(u32, u32), usize> = std::collections::HashMap::new();
    for t in &m.triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *ec.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    assert!(ec.values().all(|&c| c == 2), "closed 2-manifold");
}

#[test]
fn q7_thin_cup_quads_do_not_cross_the_wall() {
    // wall 0.03, lattice spacing about 0.2 (budget 600 triangles on an area of about 12.3)
    let m = thin_cup(0.03, 32, 128);
    let (si, nf, _) = run(&m, 600, true);
    let (si_old, nf_old, _) = run(&m, 600, false);
    eprintln!("thin cup: self-intersecting faces {si} / {nf} (oriented), {si_old} / {nf_old} (nearest point)");
    assert!(si_old > 0, "the old nearest-point projection shows the defect on this shape");
    assert!((si as f64) <= 0.01 * nf as f64, "{si} of {nf} faces self-intersect");
    assert!(si < si_old, "oriented {si} vs nearest {si_old}");
    // (`flipped_vs_high` is not asserted: it reads the input's normal at the NEAREST input point, so on a wall thinner
    // than the quads it counts faces over the far sheet as flipped: 29 of 578 here with 0 self-intersections)
}

#[test]
fn q7_nested_spheres_stay_two_shells() {
    let m = nested_spheres(0.03);
    let (si, nf, _) = run(&m, 1200, true);
    let (si_old, nf_old, _) = run(&m, 1200, false);
    eprintln!("nested spheres: self-intersecting faces {si} / {nf} (oriented), {si_old} / {nf_old} (nearest point)");
    assert!((si as f64) <= 0.01 * nf as f64, "{si} of {nf} faces self-intersect");
    assert!(si * 4 <= si_old, "oriented {si} vs nearest {si_old}: the old projection crosses between the shells");
}

#[test]
fn q7_single_sheet_is_unchanged() {
    // on a surface without a second sheet nearby the oriented projection keeps every nearest point: identical output
    let m = icosphere(1.0, 5);
    let a = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &params(true), &quad::RouteA).unwrap().0;
    let b = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &params(false), &quad::RouteA).unwrap().0;
    assert_eq!(a[0].faces, b[0].faces);
    assert_eq!(a[0].positions, b[0].positions);
}

#[test]
fn q7f_default_params_leave_the_oriented_projection_off() {
    // FYM-Q7f (only general improvements become defaults; narrow wins stay opt-in): the oriented
    // projection and the sheet-aware LOD fold path are opt-in, the CLI default keeps the nearest-point projection
    assert!(!QuadParams::default().extract.oriented_projection);
    assert!(!quad::extract::ExtractParams::default().oriented_projection);
    let m = icosphere(1.0, 5);
    let p = QuadParams { refit: quad::refit::RefitParams { samples: 40_000, ..Default::default() }, ..Default::default() };
    let a = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &p, &quad::RouteA).unwrap().0;
    let b = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &params(false), &quad::RouteA).unwrap().0;
    assert_eq!((&a[0].faces, &a[0].positions), (&b[0].faces, &b[0].positions), "default = oriented_projection false");
}

#[test]
fn q7f_the_switch_turns_the_oriented_projection_on() {
    // the CLI's `--params '{"extract":{"oriented_projection":true}}'` (serde default for every other key)
    let p: QuadParams = serde_json::from_str(r#"{"extract":{"oriented_projection":true},"refit":{"samples":40000}}"#).unwrap();
    assert!(p.extract.oriented_projection);
    let m = nested_spheres(0.03);
    let tm = quad::quad_remesh_work(&m, Some(m.clone()), &[1200], &p, &quad::RouteA).unwrap().0[0].triangulate();
    let si = self_intersecting_faces(&tm);
    let (si_off, _, _) = run(&m, 1200, false);
    assert!((si as f64) <= 0.01 * tm.n_faces() as f64, "{si} of {} faces self-intersect with the switch on", tm.n_faces());
    assert!(si * 4 <= si_off, "switch on {si} vs default {si_off}: the switch must turn the sheet projection on");
}

/// FYM-Q8: a closed thin-walled vase made by revolving a thin U profile about the z axis: outer wall (radius 1, height
/// `h`), flat bottom, rim of width `t` at z = h, inner wall (radius 1 - t) down to the inner bottom at z = t. The shape
/// of t10k-53858-vase (wall 1.7 at radius 15, height 88), which the default quad turned inside-out at 400 / 150 / 60.
fn thin_vase(t: f64, h: f64, nseg: usize, nlon: usize) -> TriMesh {
    // profile from the outer bottom centre to the inner bottom centre (both on the axis)
    let mut prof: Vec<(f64, f64)> = Vec::new();
    let line = |prof: &mut Vec<(f64, f64)>, a: (f64, f64), b: (f64, f64), n: usize| {
        for i in 1..=n {
            let u = i as f64 / n as f64;
            prof.push((a.0 + u * (b.0 - a.0), a.1 + u * (b.1 - a.1)));
        }
    };
    let n_bot = (nseg / 4).max(2);
    line(&mut prof, (0.0, 0.0), (1.0, 0.0), n_bot);
    line(&mut prof, (1.0, 0.0), (1.0, h), nseg);
    line(&mut prof, (1.0, h), (1.0 - t, h), 1);
    line(&mut prof, (1.0 - t, h), (1.0 - t, t), nseg);
    line(&mut prof, (1.0 - t, t), (0.0, t), n_bot);
    let last = prof.pop().unwrap(); // the inner bottom centre (on the axis)
    let mut pos: Vec<V3> = vec![[0.0, 0.0, 0.0]];
    for &(r, z) in &prof {
        for j in 0..nlon {
            let ph = j as f64 / nlon as f64 * std::f64::consts::TAU;
            pos.push([r * ph.cos(), r * ph.sin(), z]);
        }
    }
    pos.push([0.0, 0.0, last.1]);
    let top = (pos.len() - 1) as u32;
    let ring = |k: usize, j: usize| (1 + k * nlon + j % nlon) as u32;
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for j in 0..nlon {
        tris.push([0, ring(0, j + 1), ring(0, j)]);
    }
    for k in 0..prof.len() - 1 {
        for j in 0..nlon {
            let (a, b, c, d) = (ring(k, j), ring(k, j + 1), ring(k + 1, j), ring(k + 1, j + 1));
            tris.push([a, b, d]);
            tris.push([a, d, c]);
        }
    }
    let k = prof.len() - 1;
    for j in 0..nlon {
        tris.push([top, ring(k, j), ring(k, j + 1)]);
    }
    let m = TriMesh::new(pos, tris);
    assert!(signed_volume(&m) > 0.0, "the vase fixture is outward");
    m
}

fn lod_volume(m: &TriMesh, budget: usize, p: &QuadParams) -> f64 {
    let (lods, _, _) = quad::quad_remesh_work(m, Some(m.clone()), &[budget], p, &quad::RouteA).unwrap();
    signed_volume(&lods[0].triangulate())
}

#[test]
fn q8_thin_closed_shells_never_come_out_inside_out() {
    // FYM-Q8 (defect A): the default quad on a closed outward thin shell keeps a finite positive volume at every budget
    let dflt = QuadParams { refit: quad::refit::RefitParams { samples: 40_000, ..Default::default() }, ..Default::default() };
    let shapes = [("vase", thin_vase(0.06, 5.0, 40, 64)), ("cup", thin_cup(0.03, 32, 128))];
    let mut bad = Vec::new();
    for (name, m) in &shapes {
        let v_in = signed_volume(m);
        for b in [400usize, 150, 60] {
            let v = lod_volume(m, b, &dflt);
            let ratio = v / v_in;
            if !v.is_finite() || v <= 0.0 {
                bad.push(format!("{name} @ {b}: v={v:.4}, ratio={ratio:.4} (v_in={v_in:.4})"));
            }
        }
    }
    assert!(bad.is_empty(), "inside-out or non-finite outputs: {bad:?}");
}

#[test]
#[ignore = "nightly comparison sweep (old nearest-point vs default on thin shells)"]
fn q8_thin_closed_shells_nearest_point_comparison() {
    let dflt = QuadParams { refit: quad::refit::RefitParams { samples: 40_000, ..Default::default() }, ..Default::default() };
    let shapes = [("vase", thin_vase(0.06, 5.0, 40, 64)), ("cup", thin_cup(0.03, 32, 128))];
    for (name, m) in &shapes {
        let v_in = signed_volume(m);
        for b in [400usize, 150, 60] {
            let v = lod_volume(m, b, &dflt);
            let v_old = lod_volume(m, b, &params(false));
            eprintln!("{name} @ {b}: input volume {v_in:.4}, default {v:.4}, nearest point {v_old:.4}");
            assert!(v.is_finite() && v > 0.0, "{name} @ {b}: v={v}, ratio={}", v / v_in);
        }
    }
}

#[test]
fn q8_retry_runs_only_on_an_inside_out_extraction() {
    let dflt = QuadParams { refit: quad::refit::RefitParams { samples: 40_000, ..Default::default() }, ..Default::default() };
    assert!(dflt.extract.oriented_if_inverted && !dflt.extract.oriented_projection && !dflt.extract.oriented_closed);
    // the vase's first extraction is inside-out: the chain ran again with the oriented projection
    let v = thin_vase(0.06, 5.0, 40, 64);
    let (_, rep, _) = quad::quad_remesh_work(&v, Some(v.clone()), &[400], &dflt, &quad::RouteA).unwrap();
    assert!(rep.oriented_auto && !rep.extract_inverted, "retried: {} / {}", rep.oriented_auto, rep.extract_inverted);
    let (_, rep_old, _) = quad::quad_remesh_work(&v, Some(v.clone()), &[400], &params(false), &quad::RouteA).unwrap();
    assert!(rep_old.extract_inverted && !rep_old.oriented_auto, "key off: the inside-out extraction is reported, not retried");
    // a sphere's extraction is not inside-out: no retry, the output is the nearest-point output
    let m = icosphere(1.0, 5);
    let (a, rep_s, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &dflt, &quad::RouteA).unwrap();
    let b = quad::quad_remesh_work(&m, Some(m.clone()), &[600], &params(false), &quad::RouteA).unwrap().0;
    assert!(!rep_s.oriented_auto && !rep_s.extract_inverted);
    assert_eq!((&a[0].faces, &a[0].positions), (&b[0].faces, &b[0].positions));
}

#[test]
fn q8_oriented_closed_key_turns_the_projection_on_for_closed_working_copies_only() {
    let mut p = params(false);
    p.extract.oriented_closed = true;
    let m = nested_spheres(0.03);
    let (lods, rep, _) = quad::quad_remesh_work(&m, Some(m.clone()), &[1200], &p, &quad::RouteA).unwrap();
    assert!(rep.oriented_auto, "closed, consistently wound working copy");
    let si = self_intersecting_faces(&lods[0].triangulate());
    let (si_off, _, rep_off) = run(&m, 1200, false);
    assert!(!rep_off.oriented_auto);
    assert!(si * 4 <= si_off, "key on {si} vs off {si_off}");
    // an open working copy keeps the nearest point
    let g = fymesher_core::primitives::grid(30);
    let (_, rep_g, _) = quad::quad_remesh_work(&g, Some(g.clone()), &[300], &p, &quad::RouteA).unwrap();
    assert!(!rep_g.oriented_auto);
}

#[test]
fn q8v_multi_component_closed_shells_never_emit_exposed_negative_volume_component() {
    // A larger outward solid sphere (volume ~113) beside a thin closed vase (volume +2.14, whose nearest-point
    // extraction turns inside-out to ~-12.5 while total volume stays positive ~+100 > 0, so the whole-mesh volume
    // trigger does not fire). Every closed component of the output must still be outward (0 nonpositive components).
    let mut big = icosphere(3.0, 4);
    for p in &mut big.positions {
        p[0] -= 8.0;
    }
    let vase = thin_vase(0.06, 5.0, 40, 64);
    let off = big.positions.len() as u32;
    let mut pos = big.positions;
    pos.extend(vase.positions);
    let mut tris = big.triangles;
    tris.extend(vase.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    let multi = TriMesh::new(pos, tris);
    let s_in = fymesher_core::watertight::topo_summary(&multi);
    assert!(s_in.watertight && s_in.nonpositive_volume_components == 0, "{s_in:?}");

    let dflt = QuadParams { refit: quad::refit::RefitParams { samples: 40_000, ..Default::default() }, ..Default::default() };
    let (lods, _, _) = quad::quad_remesh_work(&multi, Some(multi.clone()), &[1200], &dflt, &quad::RouteA).unwrap();
    let tm = lods[0].triangulate();
    let s_out = fymesher_core::watertight::topo_summary(&tm);
    assert!(s_out.watertight && s_out.nonpositive_volume_components == 0, "exposed inverted component left: {s_out:?}");
}
