//! FYM-GM4: `skin.self_shell` opt-ins of the aggressive generated-mesh route. `per_region`: a component whose hidden
//! thin regions cannot ALL be closed no longer stays whole: each region is removed and closed on its own (bridge, else
//! a centroid-fan cap per rim loop) or left as it was. `drop_debris_below`: tiny components are removed, never the
//! largest. Defaults (both off) keep the FYM-GM3 behaviour and the default params JSON.

use fymesher_core::self_shell::{self_shell, SelfShellParams};
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;
use std::collections::HashMap;

/// Solid of revolution about +z of a profile in (r, z) whose first and last points lie on the axis; made outward.
fn revolve(profile: &[(f64, f64)], n: usize) -> TriMesh {
    assert!(profile.first().unwrap().0 == 0.0 && profile.last().unwrap().0 == 0.0);
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut ring: Vec<(u32, bool)> = Vec::new();
    for &(r, z) in profile {
        let s = pos.len() as u32;
        if r == 0.0 {
            pos.push([0.0, 0.0, z]);
            ring.push((s, true));
        } else {
            for k in 0..n {
                let a = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
                pos.push([r * a.cos(), r * a.sin(), z]);
            }
            ring.push((s, false));
        }
    }
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for w in ring.windows(2) {
        let ((a, ax), (b, bx)) = (w[0], w[1]);
        for k in 0..n as u32 {
            let k1 = (k + 1) % n as u32;
            match (ax, bx) {
                (true, false) => tris.push([a, b + k1, b + k]),
                (false, true) => tris.push([a + k, a + k1, b]),
                (false, false) => {
                    tris.push([a + k, a + k1, b + k1]);
                    tris.push([a + k, b + k1, b + k]);
                }
                (true, true) => {}
            }
        }
    }
    let mut m = TriMesh::new(pos, tris);
    if signed_volume(&m) < 0.0 {
        for t in &mut m.triangles {
            t.swap(1, 2);
        }
    }
    m
}

fn signed_volume(m: &TriMesh) -> f64 {
    m.triangles
        .iter()
        .map(|t| {
            let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        })
        .sum()
}

fn arc(rad: f64, from: f64, to: f64) -> Vec<(f64, f64)> {
    let steps = ((to - from).abs() / 2.0).round().max(1.0) as usize;
    (0..=steps)
        .map(|i| {
            let deg = from + (to - from) * i as f64 / steps as f64;
            let phi = deg.to_radians();
            let r = if deg.abs() >= 90.0 { 0.0 } else { rad * phi.cos() };
            (r, rad * phi.sin())
        })
        .collect()
}

fn translated(m: &TriMesh, o: [f64; 3]) -> TriMesh {
    TriMesh::new(m.positions.iter().map(|p| [p[0] + o[0], p[1] + o[1], p[2] + o[2]]).collect(), m.triangles.clone())
}

fn append(a: &mut TriMesh, b: &TriMesh) {
    let off = a.positions.len() as u32;
    a.positions.extend_from_slice(&b.positions);
    a.triangles.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
}

/// FYM-GM3's generated-like double-walled bowl as ONE component (gap open only at the rim): its two rim loops pair.
fn double_wall_bowl() -> TriMesh {
    let mut p = arc(1.0, -90.0, 0.0);
    p.extend(arc(0.98, 0.0, -80.0));
    p.extend(arc(0.96, -80.0, 0.0));
    p.extend(arc(0.94, 0.0, -90.0));
    revolve(&p, 48)
}

/// A closed sphere with a narrow blind WELL (radius 0.005, 0.7 deep) at its top: the well's walls are a thin self layer
/// that no view direction sees; removing them opens ONE rim loop (FYM-GM4's `rim_single_loop` case on the owner's
/// reference), which the component path refuses.
fn well_sphere() -> TriMesh {
    let mut p = arc(1.0, -90.0, 88.0);
    let ztop = p.last().unwrap().1;
    p.push((0.005, ztop));
    p.push((0.005, 0.3));
    p.push((0.0, 0.3));
    revolve(&p, 48)
}

fn sphere(r: f64) -> TriMesh {
    revolve(&arc(r, -90.0, 90.0), 24)
}

fn closed_oriented(m: &TriMesh) -> bool {
    let mut d: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &m.triangles {
        for i in 0..3 {
            *d.entry((t[i], t[(i + 1) % 3])).or_insert(0) += 1;
        }
    }
    d.iter().all(|(&(a, b), &c)| c == 1 && d.get(&(b, a)) == Some(&1))
}

fn well_params(per_region: bool) -> SelfShellParams {
    SelfShellParams { min_region_share: 0.0005, per_region, ..Default::default() }
}

#[test]
fn gm4_fixtures_are_what_they_claim() {
    for m in [double_wall_bowl(), well_sphere()] {
        assert!(closed_oriented(&m));
        assert!(topo_summary(&m).watertight);
        assert_eq!(topo_summary(&m).components, 1);
    }
}

/// Red on the component path (FYM-GM3): the well's single rim loop cannot be bridged, the component stays whole.
#[test]
fn gm4_single_rim_loop_is_refused_component_wise_and_capped_region_wise() {
    let m = well_sphere();
    let (out0, _, rep0) = self_shell(&m, &well_params(false)).unwrap();
    assert_eq!(rep0.components_changed, 0, "{rep0:?}");
    assert_eq!(rep0.refused.get("rim_single_loop"), Some(&1), "{rep0:?}");
    assert_eq!(out0.triangles, m.triangles);
    let (out, _, rep) = self_shell(&m, &well_params(true)).unwrap();
    assert_eq!(rep.components_changed, 1, "{rep:?}");
    assert_eq!((rep.regions_capped, rep.regions_bridged), (1, 0), "{rep:?}");
    assert!(rep.regions_refused.is_empty(), "{rep:?}");
    assert!(rep.cap_faces >= 3 && rep.faces_removed > 0, "{rep:?}");
    assert!(closed_oriented(&out) && topo_summary(&out).watertight, "{:?}", topo_summary(&out));
    assert!(rep.watertight_out);
    // the well is gone: no vertex stays deeper than the cap
    let zmin_axis = out.positions.iter().filter(|p| p[0].hypot(p[1]) < 0.01 && p[2] > 0.0).map(|p| p[2]).fold(f64::INFINITY, f64::min);
    assert!(zmin_axis > 0.99, "a well vertex survived at z = {zmin_axis}");
    assert!(out.n_faces() < m.n_faces());
}

/// A pairable gap is still bridged region-wise (same faces removed as the component path).
#[test]
fn gm4_region_path_bridges_the_double_wall_like_the_component_path() {
    let m = double_wall_bowl();
    let (a, _, ra) = self_shell(&m, &SelfShellParams::default()).unwrap();
    let (b, _, rb) = self_shell(&m, &SelfShellParams { per_region: true, ..Default::default() }).unwrap();
    assert_eq!(ra.components_changed, 1, "{ra:?}");
    assert_eq!((rb.components_changed, rb.regions_bridged, rb.regions_capped), (1, 1, 0), "{rb:?}");
    assert_eq!(rb.faces_removed, ra.faces_removed, "{ra:?} {rb:?}");
    assert_eq!(b.n_faces(), a.n_faces());
    assert!(closed_oriented(&b));
}

/// Two components, one per case: the component path changes only the bowl; the region path changes both.
#[test]
fn gm4_region_path_does_not_let_one_refusal_block_the_rest() {
    let mut m = double_wall_bowl();
    append(&mut m, &translated(&well_sphere(), [3.0, 0.0, 0.0]));
    let (_, _, r0) = self_shell(&m, &well_params(false)).unwrap();
    assert_eq!(r0.components_changed, 1, "{r0:?}");
    let (out, _, r1) = self_shell(&m, &well_params(true)).unwrap();
    assert_eq!(r1.components_changed, 2, "{r1:?}");
    assert_eq!((r1.regions_bridged, r1.regions_capped), (1, 1), "{r1:?}");
    assert!(closed_oriented(&out) && topo_summary(&out).components == 2);
}

/// A closure that crosses the component is refused for that region: nothing opens, nothing changes.
#[test]
fn gm4_crossing_cap_is_refused_and_the_region_stays() {
    // the bridge bound is too small to pair the rim loops, and the two coplanar rim caps overlap: refused
    let m = double_wall_bowl();
    let p = SelfShellParams { max_bridge_rel: 1e-4, per_region: true, ..Default::default() };
    let (out, _, rep) = self_shell(&m, &p).unwrap();
    assert_eq!(rep.components_changed, 0, "{rep:?}");
    assert_eq!(rep.regions_refused.values().sum::<usize>(), 1, "{rep:?}");
    assert!(rep.regions_refused.keys().all(|k| k.starts_with("bridge_unpaired+cap_")), "{rep:?}");
    assert_eq!(out.triangles, m.triangles);
    assert_eq!(out.positions, m.positions);
}

#[test]
fn gm4_debris_below_the_share_goes_and_the_largest_never() {
    // a tiny sphere BURIED in the body (debris left inside by closing)
    let mut m = sphere(1.0);
    append(&mut m, &translated(&sphere(0.01), [0.3, 0.0, 0.0]));
    let off = SelfShellParams::default();
    let (o0, _, r0) = self_shell(&m, &off).unwrap();
    assert_eq!((topo_summary(&o0).components, r0.debris_components_dropped), (2, 0));
    let on = SelfShellParams { drop_debris_below: 1e-3, ..Default::default() };
    let (o1, _, r1) = self_shell(&m, &on).unwrap();
    assert_eq!(topo_summary(&o1).components, 1);
    assert_eq!((r1.debris_components_dropped, r1.debris_components_kept_visible), (1, 0));
    assert_eq!(o1.n_faces(), sphere(1.0).n_faces());
    // two tiny spheres buried in each of three equal spheres, threshold 0.5: the six tiny ones go, the big ones stay
    // (none of them is buried in the largest), and the largest never goes
    let mut t = sphere(1.0);
    append(&mut t, &translated(&sphere(1.0), [3.0, 0.0, 0.0]));
    append(&mut t, &translated(&sphere(1.0), [6.0, 0.0, 0.0]));
    append(&mut t, &translated(&sphere(0.01), [0.2, 0.0, 0.0]));
    append(&mut t, &translated(&sphere(0.01), [-0.2, 0.0, 0.0]));
    let (o2, _, r2) = self_shell(&t, &SelfShellParams { drop_debris_below: 0.5, ..Default::default() }).unwrap();
    assert_eq!((topo_summary(&o2).components, r2.debris_components_dropped, r2.debris_components_kept_visible), (3, 2, 2));
    assert!(o2.positions.iter().any(|p| p[0] < -0.9), "the first (largest on a tie) sphere must stay");
}

/// FYM-GM4b, red on FYM-GM4's rule (area share alone): a small part that can be SEEN (a tiny sphere outside the body,
/// an eye or a button on a generated model) is not debris; FYM-GM4's eval lost such parts on two models (> 1 dB).
#[test]
fn gm4b_small_visible_part_is_not_dropped_as_debris() {
    let mut m = sphere(1.0);
    append(&mut m, &translated(&sphere(0.01), [1.2, 0.0, 0.0]));
    let on = SelfShellParams { drop_debris_below: 1e-3, ..Default::default() };
    let (o, _, r) = self_shell(&m, &on).unwrap();
    assert_eq!((topo_summary(&o).components, r.debris_components_dropped, r.debris_components_kept_visible), (2, 0, 1), "{r:?}");
    assert_eq!(o.triangles, m.triangles);
    // half buried (its centre on the body's surface): some sampled vertex is outside, it stays
    let mut h = sphere(1.0);
    append(&mut h, &translated(&sphere(0.01), [1.0, 0.0, 0.0]));
    let (oh, _, rh) = self_shell(&h, &on).unwrap();
    assert_eq!((topo_summary(&oh).components, rh.debris_components_dropped), (2, 0), "{rh:?}");
}

#[test]
fn gm4_defaults_keep_the_params_json_and_new_params_are_checked() {
    let v = serde_json::to_value(SelfShellParams::default()).unwrap();
    let mut keys: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
    keys.sort();
    assert_eq!(keys, ["max_bridge_rel", "max_loops", "min_region_share"]);
    for bad in [-0.1, 0.6, f64::NAN] {
        assert!(self_shell(&sphere(1.0), &SelfShellParams { drop_debris_below: bad, ..Default::default() }).is_err());
    }
    use fymesher_core::module::Module;
    let m = &fymesher_core::modules::self_shell::SKIN_SELF_SHELL;
    assert!(m.parse_params(&serde_json::json!({"per_region": true, "drop_debris_below": 0.001})).is_ok());
    assert!(m.parse_params(&serde_json::json!({"per_regions": true})).is_err());
}

#[test]
fn gm4_region_path_is_deterministic() {
    let mut m = double_wall_bowl();
    append(&mut m, &translated(&well_sphere(), [3.0, 0.0, 0.0]));
    let (a, _, _) = self_shell(&m, &well_params(true)).unwrap();
    let (b, _, _) = self_shell(&m, &well_params(true)).unwrap();
    assert_eq!(a.triangles, b.triangles);
    assert_eq!(a.positions, b.positions);
}

/// FYM-GM4c `drop_hidden_debris`: a crumb inside the narrow well of [`well_sphere`] lies OUTSIDE the solid (not
/// buried, GM4b keeps it as visible) but no view direction sees it: dropped with the key at 0.1, kept without. A crumb
/// outside the body (about half its area seen) stays with the key on.
#[test]
fn gm4c_hidden_crumb_is_dropped_only_with_drop_hidden_debris() {
    let mut m = well_sphere();
    let body_faces = m.n_faces();
    append(&mut m, &translated(&sphere(0.002), [0.0, 0.0, 0.6]));
    let gm4b = SelfShellParams { drop_debris_below: 1e-3, ..Default::default() };
    let (o0, _, r0) = self_shell(&m, &gm4b).unwrap();
    assert_eq!((topo_summary(&o0).components, r0.debris_components_dropped, r0.debris_components_kept_visible), (2, 0, 1), "{r0:?}");
    let on = SelfShellParams { drop_hidden_debris: 0.1, ..gm4b.clone() };
    let (o1, _, r1) = self_shell(&m, &on).unwrap();
    assert_eq!(
        (topo_summary(&o1).components, r1.debris_components_dropped, r1.debris_components_dropped_hidden, r1.debris_components_kept_visible),
        (1, 1, 1, 0),
        "{r1:?}"
    );
    assert_eq!(o1.n_faces(), body_faces);
    let mut v = sphere(1.0);
    append(&mut v, &translated(&sphere(0.01), [1.2, 0.0, 0.0]));
    let (ov, _, rv) = self_shell(&v, &on).unwrap();
    assert_eq!((topo_summary(&ov).components, rv.debris_components_dropped, rv.debris_components_kept_visible), (2, 0, 1), "{rv:?}");
    assert_eq!(ov.triangles, v.triangles);
    use fymesher_core::module::Module;
    let sm = &fymesher_core::modules::self_shell::SKIN_SELF_SHELL;
    assert!(sm.parse_params(&serde_json::json!({"drop_debris_below": 0.001, "drop_hidden_debris": 0.1})).is_ok());
    assert!(sm.parse_params(&serde_json::json!({"drop_hidden_debris": 1.5})).is_err());
    assert_eq!(serde_json::to_value(SelfShellParams::default()).unwrap().get("drop_hidden_debris"), None);
}

/// FYM-GM4d: the closed, outward surface of the solid cells of a rectilinear grid (cell (i, j, k) spans xs[i]..xs[i+1],
/// ys[j].., zs[k]..); every boundary cell face is two triangles. Manifold while no two solid (or empty) cells meet along
/// an edge only.
fn voxels(xs: &[f64], ys: &[f64], zs: &[f64], solid: &dyn Fn(usize, usize, usize) -> bool) -> TriMesh {
    let n = [xs.len() - 1, ys.len() - 1, zs.len() - 1];
    let s = |c: [isize; 3]| (0..3).all(|a| c[a] >= 0 && (c[a] as usize) < n[a]) && solid(c[0] as usize, c[1] as usize, c[2] as usize);
    let mut ids: HashMap<[usize; 3], u32> = HashMap::new();
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                if !solid(i, j, k) {
                    continue;
                }
                for axis in 0..3 {
                    for side in [0usize, 1] {
                        let mut nb = [i as isize, j as isize, k as isize];
                        nb[axis] += if side == 1 { 1 } else { -1 };
                        if s(nb) {
                            continue;
                        }
                        let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
                        let v: Vec<u32> = [(0, 0), (1, 0), (1, 1), (0, 1)]
                            .iter()
                            .map(|&(a, b)| {
                                let mut c = [i, j, k];
                                c[axis] += side;
                                c[u] += a;
                                c[w] += b;
                                *ids.entry(c).or_insert_with(|| {
                                    pos.push([xs[c[0]], ys[c[1]], zs[c[2]]]);
                                    (pos.len() - 1) as u32
                                })
                            })
                            .collect();
                        // (u, w, axis) is cyclic: 0 1 2 3 runs counter-clockwise seen from +axis
                        if side == 1 {
                            tris.extend([[v[0], v[1], v[2]], [v[0], v[2], v[3]]]);
                        } else {
                            tris.extend([[v[0], v[2], v[1]], [v[0], v[3], v[2]]]);
                        }
                    }
                }
            }
        }
    }
    TriMesh::new(pos, tris)
}

/// FYM-GM4d: a 3 x 3 x 1.7 block with a blind slot `w` wide and `depth` deep in its top. The grid has thin rows and
/// columns of width `w` between unit cells; `ring = false`: the slot is a C (left bar and two arms, around the unit cell
/// in the middle, open to +x): its mouth is ONE concave planar loop whose vertex centroid lies in the middle cell,
/// outside the slot. `ring = true`: a closed square ring around the middle cell (two nested mouth loops; the middle
/// cell's top is cut off by the removal).
fn slot_block(w: f64, depth: f64, ring: bool) -> TriMesh {
    let xs = [0.0, 1.0, 1.0 + w, 2.0 + w, 2.0 + 2.0 * w, 3.0 + 2.0 * w];
    let zs = [0.0, 1.7 - depth, 1.7];
    let slot = |i: usize, j: usize| {
        let c = (i == 1 && (1..=3).contains(&j)) || ((j == 1 || j == 3) && (1..=3).contains(&i));
        c || (ring && i == 3 && j == 2)
    };
    voxels(&xs, &xs, &zs, &|i, j, k| !(k == 1 && slot(i, j)))
}

fn faces_by_position(m: &TriMesh) -> Vec<[[u64; 3]; 3]> {
    let mut v: Vec<[[u64; 3]; 3]> = m
        .triangles
        .iter()
        .map(|t| {
            let p = t.map(|i| m.positions[i as usize].map(f64::to_bits));
            let r = (0..3).min_by_key(|&k| p[k]).unwrap();
            [p[r], p[(r + 1) % 3], p[(r + 2) % 3]]
        })
        .collect();
    v.sort_unstable();
    v
}

/// No two faces that share no vertex intersect (exact tri-tri, all pairs: small meshes only).
fn self_intersecting_pairs(m: &TriMesh) -> usize {
    let tri = |t: &[u32; 3]| t.map(|i| m.positions[i as usize]);
    let mut n = 0;
    for (a, ta) in m.triangles.iter().enumerate() {
        for tb in &m.triangles[a + 1..] {
            if ta.iter().any(|x| tb.contains(x)) {
                continue;
            }
            if fymesher_core::diagnose::tritri::tri_tri(tri(ta), tri(tb)) {
                n += 1;
            }
        }
    }
    n
}

fn fill_params(fill: bool) -> SelfShellParams {
    SelfShellParams { per_region: true, min_weight_fill: fill, ..Default::default() }
}

#[test]
fn gm4d_slot_fixtures_are_what_they_claim() {
    for m in [slot_block(0.002, 0.7, false), slot_block(0.002, 0.7, true), slot_block(0.002, 0.002, false)] {
        assert!(closed_oriented(&m));
        assert!(topo_summary(&m).watertight, "{:?}", topo_summary(&m));
        assert_eq!(topo_summary(&m).components, 1);
        assert!(signed_volume(&m) > 0.0);
        assert_eq!(self_intersecting_pairs(&m), 0);
    }
}

/// FYM-GM4d, red on FYM-GM4c (centroid fan only): the hidden C slot's mouth is one concave planar loop; its fan runs
/// across the block's top (refused `cap_self_intersects`), so the slot stays although a fill inside the mouth exists.
/// With `min_weight_fill` the mouth is filled: closed, oriented, one component, positive volume, no crossing faces, no
/// vertex of the slot left below the top, and every fill face carries a kept face it shares a vertex with.
#[test]
fn gm4d_concave_slot_mouth_fan_fails_min_weight_fill_closes_it() {
    let m = slot_block(0.002, 0.7, false);
    let (o0, _, r0) = self_shell(&m, &fill_params(false)).unwrap();
    assert_eq!(r0.components_changed, 0, "{r0:?}");
    assert_eq!(r0.regions_refused.get("bridge_single_loop+cap_self_intersects"), Some(&1), "{r0:?}");
    assert_eq!(o0.triangles, m.triangles);
    let (o, z, r) = self_shell(&m, &fill_params(true)).unwrap();
    assert_eq!((r.components_changed, r.regions_filled, r.regions_capped, r.regions_bridged), (1, 1, 0, 0), "{r:?}");
    assert!(r.regions_refused.is_empty(), "{r:?}");
    assert!(closed_oriented(&o) && topo_summary(&o).watertight && topo_summary(&o).components == 1, "{:?}", topo_summary(&o));
    assert!(r.watertight_out);
    assert!(signed_volume(&o) > 0.0);
    assert_eq!(self_intersecting_pairs(&o), 0);
    // the slot's vertices are the ones strictly inside the block's outline below its top (the outer walls have
    // vertices at the slot's floor height too)
    let hx = m.positions.iter().map(|p| p[0]).fold(0.0f64, f64::max);
    let in_slot = |p: &[f64; 3]| p[0] > 0.0 && p[0] < hx && p[1] > 0.0 && p[1] < hx && p[2] > 0.0 && p[2] < 1.7;
    assert_eq!(m.positions.iter().filter(|p| in_slot(p)).count(), 16, "the fixture's slot floor vertices");
    assert!(!o.positions.iter().any(in_slot), "a slot vertex survived");
    assert!((signed_volume(&o) - signed_volume(&m)).abs() < 0.01, "only the slot's volume (about 0.004) is added");
    // provenance: new faces (not in the input) carry a kept input face that shares a vertex with them, and its corners
    // that are corners of the new face have their own weight
    let inp: std::collections::HashSet<[[u64; 3]; 3]> = faces_by_position(&m).into_iter().collect();
    let mut new_faces = 0;
    let mut no_rim_edge = 0;
    let in_edges: std::collections::HashSet<([u64; 3], [u64; 3])> = m
        .triangles
        .iter()
        .flat_map(|t| (0..3).map(move |i| (t[i], t[(i + 1) % 3])))
        .map(|(a, b)| (m.positions[a as usize].map(f64::to_bits), m.positions[b as usize].map(f64::to_bits)))
        .collect();
    for (t, zf) in o.triangles.iter().zip(&z) {
        let p = t.map(|i| o.positions[i as usize]);
        let one = faces_by_position(&TriMesh::new(p.to_vec(), vec![[0, 1, 2]]))[0];
        if inp.contains(&one) {
            continue;
        }
        new_faces += 1;
        let sp = m.triangles[zf.src as usize].map(|i| m.positions[i as usize]);
        let shared = (0..3).filter(|&c| sp.contains(&p[c])).count();
        assert!(shared >= 1, "fill face {p:?} carries source {} sharing no vertex", zf.src);
        for c in 0..3 {
            if let Some(k) = sp.iter().position(|q| *q == p[c]) {
                assert_eq!(zf.bary[c][k], 1.0);
            }
        }
        if (0..3).all(|e| !in_edges.contains(&(p[(e + 1) % 3].map(f64::to_bits), p[e].map(f64::to_bits)))) {
            no_rim_edge += 1;
        }
    }
    assert_eq!(new_faces, r.fill_faces);
    eprintln!("gm4d slot: fill faces {new_faces}, without a rim edge {no_rim_edge}, faces {} -> {}", m.n_faces(), o.n_faces());
}

/// FYM-GM4d: same output at 1 and 4 threads, and the same faces (by position) when the vertices are renumbered and
/// the faces reordered.
#[test]
fn gm4d_fill_is_deterministic_and_does_not_depend_on_the_numbering() {
    let m = slot_block(0.002, 0.7, false);
    let run = |t: usize, m: &TriMesh| rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap().install(|| self_shell(m, &fill_params(true)).unwrap().0);
    let (a, b) = (run(1, &m), run(4, &m));
    assert_eq!((a.positions.clone(), a.triangles.clone()), (b.positions, b.triangles));
    let nv = m.n_verts() as u32;
    let mut tris: Vec<[u32; 3]> = m.triangles.iter().map(|t| t.map(|v| nv - 1 - v)).collect();
    tris.reverse();
    let mut pos = m.positions.clone();
    pos.reverse();
    let p = run(4, &TriMesh::new(pos, tris));
    assert_eq!(faces_by_position(&p), faces_by_position(&a));
}

/// FYM-GM4d true negatives: (1) a slot as shallow as it is wide is SEEN (a visible hole is no hidden region): nothing
/// changes; (2) the ring slot's two nested mouth loops: bridged (the right closure); when they cannot pair, the fans
/// overlap and the fill refuses (the cut-off middle top is a second kept piece: a hole within a hole); nothing changes.
/// (3) the well (a convex loop) is still capped by the fan, the fill changes nothing there.
#[test]
fn gm4d_visible_holes_and_nested_loops_are_not_filled() {
    let shallow = slot_block(0.002, 0.002, false);
    let (o, _, r) = self_shell(&shallow, &fill_params(true)).unwrap();
    assert_eq!((r.components_changed, r.regions_filled), (0, 0), "{r:?}");
    assert_eq!(o.triangles, shallow.triangles);
    let ring = slot_block(0.002, 0.7, true);
    let (ob, _, rb) = self_shell(&ring, &fill_params(true)).unwrap();
    assert_eq!((rb.components_changed, rb.regions_bridged, rb.regions_filled), (1, 1, 0), "{rb:?}");
    assert!(closed_oriented(&ob));
    let tight = SelfShellParams { max_bridge_rel: 1e-4, ..fill_params(true) };
    let (on, _, rn) = self_shell(&ring, &tight).unwrap();
    assert_eq!((rn.components_changed, rn.regions_filled), (0, 0), "{rn:?}");
    assert_eq!(rn.regions_refused.get("bridge_unpaired+cap_self_intersects+fill_pieces_apart"), Some(&1), "{rn:?}");
    // the refusal is reported with its loops: two flat square-ish loops (a square's flatness is pi / 4)
    assert_eq!(rn.fill_refusals.len(), 1, "{rn:?}");
    assert_eq!(rn.fill_refusals[0].loop_vertices.len(), 2);
    assert!(rn.fill_refusals[0].loop_flatness.iter().all(|&f| f > 0.7 && f <= 1.0), "{rn:?}");
    assert_eq!(on.triangles, ring.triangles);
    let w = well_sphere();
    let (a, za, ra) = self_shell(&w, &well_params(true)).unwrap();
    let (b, zb, rb2) = self_shell(&w, &SelfShellParams { min_weight_fill: true, ..well_params(true) }).unwrap();
    assert_eq!((ra.regions_capped, rb2.regions_capped, rb2.regions_filled), (1, 1, 0));
    assert_eq!((a.positions, a.triangles), (b.positions, b.triangles));
    assert_eq!(za.iter().map(|x| x.src).collect::<Vec<_>>(), zb.iter().map(|x| x.src).collect::<Vec<_>>());
}

#[test]
fn gm4d_min_weight_fill_is_opt_in() {
    assert_eq!(serde_json::to_value(SelfShellParams::default()).unwrap().get("min_weight_fill"), None);
    use fymesher_core::module::Module;
    let sm = &fymesher_core::modules::self_shell::SKIN_SELF_SHELL;
    assert!(sm.parse_params(&serde_json::json!({"per_region": true, "min_weight_fill": true})).is_ok());
    assert!(sm.parse_params(&serde_json::json!({"min_weight_fil": true})).is_err());
}

/// FYM-GM4f: a closed, outward tetrahedron around `c` (half size `h`): corners at height c - h, apex at c + h.
fn tetra_mesh(c: [f64; 3], h: f64) -> TriMesh {
    let p = vec![[c[0] - h, c[1] - h, c[2] - h], [c[0] + h, c[1] - h, c[2] - h], [c[0], c[1] + h, c[2] - h], [c[0], c[1], c[2] + h]];
    let mut m = TriMesh::new(p, vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]);
    if signed_volume(&m) < 0.0 {
        for t in &mut m.triangles {
            t.swap(1, 2);
        }
    }
    m
}

/// FYM-GM4f, GPT-GM4v blocker 1 end to end (red on FYM-GM4d 71058c79, whose checks see only the slot's own
/// component): a separate small tetrahedron straddles the C slot's mouth (z = 1.7) in its left bar (x 1..1.002), 0.0006
/// clear of both walls, so every fill of the mouth runs through it. With the guard the region is refused
/// `fill_crosses_retained` and nothing changes; the same tetrahedron beside the block: the slot is filled.
#[test]
fn gm4f_slot_fill_never_runs_through_another_solid() {
    let slot = slot_block(0.002, 0.7, false);
    let mut m = slot.clone();
    append(&mut m, &tetra_mesh([1.001, 1.5, 1.7], 0.0004));
    assert!(closed_oriented(&m));
    assert_eq!(topo_summary(&m).components, 2);
    assert_eq!(self_intersecting_pairs(&m), 0, "the tetrahedron touches no wall");
    let (o, _, r) = self_shell(&m, &fill_params(true)).unwrap();
    assert_eq!((r.regions_filled, r.components_changed), (0, 0), "{r:?}");
    assert_eq!(r.regions_refused.get("bridge_single_loop+cap_self_intersects+fill_crosses_retained"), Some(&1), "{r:?}");
    assert_eq!(self_intersecting_pairs(&o), 0);
    assert_eq!(o.triangles, m.triangles, "atomic: nothing changes");
    let mut m2 = slot.clone();
    append(&mut m2, &tetra_mesh([4.0, 1.5, 0.85], 0.0004));
    let (o2, _, r2) = self_shell(&m2, &fill_params(true)).unwrap();
    assert_eq!((r2.regions_filled, r2.components_changed), (1, 1), "{r2:?}");
    assert_eq!(self_intersecting_pairs(&o2), 0);
    assert_eq!(topo_summary(&o2).components, 2);
}

/// FYM-GM4f (GPT-GM4v finding 3, retained seams): every face the fill leaves alone is its input face with identity
/// weights; every fill face takes three DISTINCT source corners (FYM-GM4d gave a fill face without a rim edge the
/// same corner twice: a zero-area UV triangle; red there only when the fill has such a face).
#[test]
fn gm4f_fill_carries_distinct_corners_and_untouched_faces_keep_their_identity() {
    const IDENT: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let m = slot_block(0.002, 0.7, false);
    let (o, z, r) = self_shell(&m, &fill_params(true)).unwrap();
    assert_eq!(r.regions_filled, 1, "{r:?}");
    let key = |p: [[f64; 3]; 3]| faces_by_position(&TriMesh::new(p.to_vec(), vec![[0, 1, 2]]))[0];
    let inp: HashMap<[[u64; 3]; 3], usize> =
        m.triangles.iter().enumerate().map(|(f, t)| (key(t.map(|i| m.positions[i as usize])), f)).collect();
    let mut fill = 0;
    for (t, zf) in o.triangles.iter().zip(&z) {
        let p = t.map(|i| o.positions[i as usize]);
        match inp.get(&key(p)) {
            Some(&f) => {
                assert_eq!(zf.src as usize, f);
                assert_eq!(zf.bary, IDENT, "face {f}");
                assert_eq!(m.triangles[f].map(|i| m.positions[i as usize]), p, "same corner order");
            }
            None => {
                fill += 1;
                let b = zf.bary;
                assert!(b[0] != b[1] && b[1] != b[2] && b[0] != b[2], "fill face {p:?}: {zf:?}");
            }
        }
    }
    assert_eq!(fill, r.fill_faces);
}
