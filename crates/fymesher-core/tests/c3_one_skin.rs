//! FYM-C3: `skin.outer` on solids that are not embedded. The pairs `clean close: outer` left apart on the owner's
//! reference were small closed flaps (110-200 faces, folded thin double walls) whose OWN faces cross: the pairwise cut
//! then meets two crossing curve segments inside one body face (`retriangulation` on every perturbation). Synthetic
//! reproduction: a closed tube along a figure-eight curve (its two branches cross) crossing a sphere at the junction. The local arrangement fallback (`resolve_crossings`) cuts all crossings near the flap, triple points
//! included, and keeps the outer boundary of "winding number > 0".

use fymesher_core::primitives::icosphere;
use fymesher_core::skin::{outer_skin, resolve_self_crossings, seed_crossing_pairs, SkinParams};
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;

/// A closed tube (radius `r`) along a lemniscate of Gerono (x = a sin t, y = a sin t cos t) whose two branches cross
/// at the origin at a right angle: one closed, consistently oriented surface that crosses itself transversally (the
/// junction has winding number 2). Local (x, y, z) goes to world (x, z, y) + `c` (the curve's plane stands upright).
fn lemniscate_tube(c: [f64; 3], a: f64, r: f64, nu: usize, nv: usize) -> TriMesh {
    let mut pos = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        let t = i as f64 / nu as f64 * std::f64::consts::TAU + 0.0137;
        // a small asymmetric term (+ an odd sample count): no mirror symmetry, so no exactly degenerate contacts
        let g = [a * t.sin() + 0.03 * a * (2.0 * t + 0.4).sin(), a * t.sin() * t.cos() + 0.05 * a * (t + 0.3).cos(), 0.0];
        let d = [a * t.cos() + 0.06 * a * (2.0 * t + 0.4).cos(), a * (2.0 * t).cos() - 0.05 * a * (t + 0.3).sin(), 0.0];
        let ld = (d[0] * d[0] + d[1] * d[1]).sqrt();
        let tn = [d[0] / ld, d[1] / ld];
        // normal in the plane (z x T) and the binormal z
        let nn = [-tn[1], tn[0], 0.0];
        for j in 0..nv {
            let v = j as f64 / nv as f64 * std::f64::consts::TAU + 0.0211;
            // the curve leaves its plane a little (z = 0.03 a sin(t + 1.1)): no exactly coplanar vertex quadruples
            let l = [g[0] + r * v.cos() * nn[0], g[1] + r * v.cos() * nn[1], 0.03 * a * (t + 1.1).sin() + r * v.sin()];
            pos.push([c[0] + l[0], c[1] + l[2], c[2] + l[1]]);
        }
    }
    let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
    let mut tris = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (a, b, c2, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
            tris.push([a, b, c2]);
            tris.push([a, c2, d]);
        }
    }
    let mut m = TriMesh::new(pos, tris);
    if volume(&m) < 0.0 {
        for t in &mut m.triangles {
            t.swap(1, 2);
        }
    }
    m
}

fn flap() -> TriMesh {
    lemniscate_tube([0.0; 3], 0.06, 0.006, 97, 13)
}

fn volume(m: &TriMesh) -> f64 {
    m.triangles
        .iter()
        .map(|t| {
            let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        })
        .sum()
}

fn append(a: &mut TriMesh, b: &TriMesh) {
    let off = a.n_verts() as u32;
    a.positions.extend_from_slice(&b.positions);
    a.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
}

fn flap_on_body() -> TriMesh {
    let mut m = icosphere(1.0, 4);
    append(&mut m, &lemniscate_tube([0.003, 0.002, 1.0], 0.06, 0.006, 97, 13));
    m
}

fn all(m: &TriMesh) -> Vec<bool> {
    vec![true; m.n_faces()]
}

#[test]
fn c3_fixture_flap_is_closed_and_crosses_itself() {
    let t = flap();
    let s = topo_summary(&t);
    assert!(s.watertight, "{s:?}");
    assert!(volume(&t) > 0.0);
    assert!(!seed_crossing_pairs(&t, &all(&t)).is_empty(), "the figure-eight tube must cross itself");
}

#[test]
fn c3_self_crossing_flap_fails_the_pairwise_union_and_merges_by_arrangement() {
    let m = flap_on_body();
    // red: the pairwise cut (C1 / C2 behaviour) leaves the pair apart
    let (_, _, r0) = outer_skin(&m, &SkinParams::default()).unwrap();
    assert_eq!(r0.merged, 0, "{r0:?}");
    assert!(r0.failed_pairs > 0, "{r0:?}");
    assert_eq!(r0.components_out, 2, "{r0:?}");
    // green: the arrangement fallback gives ONE closed skin that does not cross itself
    let (out, _, r1) = outer_skin(&m, &SkinParams { resolve_crossings: true, ..Default::default() }).unwrap();
    eprintln!("{r1:?}");
    assert_eq!(r1.arranged_pairs, 1, "{r1:?}");
    assert_eq!(r1.components_out, 1, "{r1:?}");
    assert!(r1.watertight_out, "{r1:?}");
    assert!(topo_summary(&out).watertight);
    assert!(seed_crossing_pairs(&out, &all(&out)).is_empty(), "the skin crosses itself");
    // the union is bigger than the body and smaller than body + flap
    let (vb, vo) = (volume(&icosphere(1.0, 4)), volume(&out));
    assert!(vo > vb && vo < vb + volume(&flap()), "{vb} {vo}");
}

#[test]
fn c3_resolve_self_crossings_of_one_closed_surface() {
    let t = flap();
    let (res, rep) = resolve_self_crossings(&t, &all(&t));
    eprintln!("{rep:?}");
    assert!(rep.pairs_before > 0, "{rep:?}");
    let (out, zf) = res.unwrap_or_else(|| panic!("not resolved: {rep:?}"));
    assert_eq!(zf.len(), out.n_faces());
    assert_eq!(rep.pairs_after, 0, "{rep:?}");
    assert!(rep.regions_resolved >= 1 && rep.regions_failed.is_empty(), "{rep:?}");
    let s = topo_summary(&out);
    assert!(s.watertight, "{s:?}");
    assert!(seed_crossing_pairs(&out, &all(&out)).is_empty());
    // the outer boundary encloses less than the signed volume (the junction counts twice there)
    assert!(volume(&out) > 0.0 && volume(&out) < volume(&t), "{} {}", volume(&out), volume(&t));
}

#[test]
fn c3_resolve_is_a_no_op_without_crossings_and_skin_default_bytes_stay() {
    let m = icosphere(1.0, 3);
    let (res, rep) = resolve_self_crossings(&m, &all(&m));
    assert!(res.is_none() && rep.pairs_before == 0);
    // the new switch is not written while off (default params keep their bytes)
    let j = serde_json::to_value(SkinParams::default()).unwrap();
    assert!(j.get("resolve_crossings").is_none());
}

/// Pre-existing `skin.outer` panic found on the owner's reference: two inside-out closed shells that both cross a solid
/// (each one is flipped and joins the solids; the second check indexed past the solids' boxes).
#[test]
fn c3_two_crossing_inside_out_shells_do_not_panic() {
    let mut m = icosphere(1.0, 3);
    for c in [[0.013, 0.021, 1.0], [1.0, 0.017, 0.011]] {
        let mut s = icosphere(0.2, 2);
        for p in &mut s.positions {
            *p = [p[0] + c[0], p[1] + c[1], p[2] + c[2]];
        }
        for t in &mut s.triangles {
            t.swap(1, 2);
        }
        append(&mut m, &s);
    }
    let (out, _, r) = outer_skin(&m, &SkinParams::default()).unwrap();
    eprintln!("{r:?}");
    assert_eq!(r.closed_components, 3, "{r:?}");
    assert_eq!(r.components_out, 1, "{r:?}");
    assert!(topo_summary(&out).watertight);
}

/// FYM-C3b: the pre-existing `skin.outer` panic, reproduced. The first inside-out shell crosses the body (it is
/// flipped and joins the solids); the second does NOT cross the original solids, so the crossing check walks on to
/// the solid the first shell became and indexed past the solids' boxes (index out of bounds). C3's test above has
/// both shells cross the body, so its check returns at the body and never reaches the missing box (mutant M5 lived).
#[test]
fn c3b_crossing_then_non_crossing_inside_out_shell_does_not_panic() {
    let mut m = icosphere(1.0, 3);
    for (c, r) in [([0.013, 0.021, 1.0], 0.2), ([5.0, 0.017, 0.011], 0.3)] {
        let mut s = icosphere(r, 2);
        for p in &mut s.positions {
            *p = [p[0] + c[0], p[1] + c[1], p[2] + c[2]];
        }
        for t in &mut s.triangles {
            t.swap(1, 2);
        }
        append(&mut m, &s);
    }
    let (out, _, r) = outer_skin(&m, &SkinParams::default()).unwrap();
    eprintln!("{r:?}");
    assert_eq!(r.closed_components, 2, "{r:?}");
    assert_eq!(r.inverted_components, 1, "{r:?}");
    assert_eq!(r.components_out, 2, "{r:?}");
    // the far shell stays inside-out (a cavity without a body): closed, but not a positive solid
    let s = topo_summary(&out);
    assert_eq!((s.boundary_edges, s.nonmanifold_edges, s.components, s.nonpositive_volume_components), (0, 0, 2, 1), "{s:?}");
}

/// FYM-C3b: the skin's new f32 check is opt-in and not written while off (the module's default params keep their bytes).
#[test]
fn c3b_skin_check_f32_is_off_by_default_and_not_written() {
    let p = SkinParams::default();
    assert!(!p.check_f32 && !p.resolve_crossings);
    let j = serde_json::to_value(&p).unwrap();
    assert!(j.get("check_f32").is_none(), "{j}");
}
