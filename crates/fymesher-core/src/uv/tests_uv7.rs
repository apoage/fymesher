//! FYM-UV7 tests (`wrap.on`): a noisy sphere scan with tiny handles wraps with most of its area (Guskov and Wood
//! 2001 handle removal), the feature-line filter drops short / weak lines (hysteresis), adjacent wrap charts merge
//! (box, cylinder + fillet) but never across too much curvature, single-triangle islands join a neighbour, the wrap
//! never returns more islands than the default, and the exact guarantee holds on every new path.
use super::tests::cylinder;
use super::tests_uv6::{assert_exact, islands};
use super::*;
use crate::primitives;

fn wrap_on() -> UvParams {
    let mut p = UvParams::default();
    p.wrap.on = true;
    p
}

/// FYM-UV6 behaviour of the wrap stage (every FYM-UV7 switch off).
pub(super) fn uv6(mut p: UvParams) -> UvParams {
    p.wrap.handle_share = 0.0;
    p.wrap.pair_singular = false;
    p.wrap.min_line_share = 0.0;
    p.wrap.feature_lo_deg = p.wrap.feature_deg;
    p.wrap.merge = false;
    p.wrap.tiny_faces = 0;
    p.wrap.cap_default = false;
    p.wrap.split_depth = 4;
    p
}

fn hash01(i: u32) -> f64 {
    let x = i.wrapping_mul(2654435761).rotate_left(13).wrapping_mul(2246822519);
    (x >> 8) as f64 / (1u32 << 24) as f64
}

/// A "scan": icosphere (5120 faces) with radial noise of +-1.5 % and `k` tiny handles (topological noise): two
/// nearby faces that share no vertex are removed and joined by a 6-triangle tube (genus k, still manifold).
pub(super) fn noisy_sphere_with_handles(k: usize) -> TriMesh {
    let s = primitives::icosphere(1.0, 4);
    let pos: Vec<[f64; 3]> = s.positions.iter().enumerate().map(|(i, p)| {
        let r = 1.0 + 0.03 * (hash01(i as u32) - 0.5);
        [p[0] * r, p[1] * r, p[2] * r]
    }).collect();
    let mut tris = s.triangles.clone();
    let cen = |t: &[u32; 3]| -> [f64; 3] { std::array::from_fn(|d| (pos[t[0] as usize][d] + pos[t[1] as usize][d] + pos[t[2] as usize][d]) / 3.0) };
    let mut used_v = vec![false; pos.len()];
    let mut drop = vec![false; tris.len()];
    let mut tubes = Vec::new();
    let nf = tris.len();
    for j in 0..k {
        let f1 = (j * nf / k + 7) % nf;
        let t1 = tris[f1];
        if t1.iter().any(|&v| used_v[v as usize]) {
            continue;
        }
        let c1 = cen(&t1);
        // the second face lies outside the first one's vertex 1-ring, so every tube edge is a new edge
        let mut ring: Vec<u32> = tris.iter().filter(|t| t.iter().any(|v| t1.contains(v))).flatten().copied().collect();
        ring.sort_unstable();
        ring.dedup();
        let mut best: Option<(f64, usize)> = None;
        for (f2, t2) in tris.iter().enumerate() {
            if f2 == f1 || drop[f2] || t2.iter().any(|v| ring.binary_search(v).is_ok() || used_v[*v as usize]) {
                continue;
            }
            let d = crate::math::dist(c1, cen(t2));
            if best.is_none_or(|(b, _)| d < b) {
                best = Some((d, f2));
            }
        }
        let (_, f2) = best.expect("a second face");
        let t2 = tris[f2];
        for v in t1.iter().chain(&t2) {
            used_v[*v as usize] = true;
        }
        drop[f1] = true;
        drop[f2] = true;
        for i in 0..3 {
            let sg = (3 - i) % 3;
            let (p0, p1) = (t1[i], t1[(i + 1) % 3]);
            let (q0, q1) = (t2[sg], t2[(sg + 1) % 3]);
            tubes.push([p0, p1, q0]);
            tubes.push([p0, q0, q1]);
        }
    }
    let mut out: Vec<[u32; 3]> = tris.drain(..).enumerate().filter(|(i, _)| !drop[*i]).map(|(_, t)| t).collect();
    out.extend(tubes);
    TriMesh::new(pos, out)
}

fn genus_of(m: &TriMesh) -> i64 {
    let mut e: Vec<(u32, u32)> = m.triangles.iter().flat_map(|t| (0..3).map(move |k| (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3])))).collect();
    e.sort_unstable();
    e.dedup();
    let chi = m.positions.len() as i64 - e.len() as i64 + m.triangles.len() as i64;
    (2 - chi) / 2
}

#[test]
fn uv7_noisy_scan_with_tiny_handles_wraps_most_of_its_area() {
    let m = noisy_sphere_with_handles(12);
    assert_eq!(genus_of(&m), 12, "fixture genus");
    let mut p = wrap_on();
    p.wrap.cap_default = false;
    let o = unwrap(&m, &p).unwrap();
    assert_exact(&m, &o, "scan uv7");
    let w = o.report.wrap.clone().expect("wrap report");
    // (a handle wider than half the ball radius can be missed by the seed spacing: 10 of 12 at least)
    assert!(w.handles >= 10, "the tiny handles found: {w:?}");
    assert!(w.wrapped_area_share >= 0.8, "most of the scan wrapped: {w:?}");
    let o6 = unwrap(&m, &uv6(wrap_on())).unwrap();
    assert_exact(&m, &o6, "scan uv6");
    let w6 = o6.report.wrap.clone().expect("wrap report");
    assert!(w.wrapped_area_share > w6.wrapped_area_share + 0.2, "uv7 {} vs uv6 {}", w.wrapped_area_share, w6.wrapped_area_share);
    let d = unwrap(&m, &UvParams::default()).unwrap();
    assert!(islands(&m, &o) < islands(&m, &d), "uv7 {} vs default {} islands", islands(&m, &o), islands(&m, &d));
}

/// A flat 40 x 40 grid (side 1) folded along y = 0.5 into a roof of dihedral `ridge_deg` (between the two sides'
/// normals), the ridge vertex at x index `bump_at` raised by `bump`, and a spike (one vertex raised by 0.08) at
/// (0.25, 0.25).
fn roof(ridge_deg: f64, bump_at: Option<u32>, bump: f64) -> TriMesh {
    let n = 40u32;
    let slope = (ridge_deg.to_radians() / 2.0).tan();
    let mut pos = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let (x, y) = (i as f64 / n as f64, j as f64 / n as f64);
            let mut z = slope * (0.5 - (y - 0.5).abs());
            if j == n / 2 && Some(i) == bump_at {
                z += bump;
            }
            if i == n / 4 && j == n / 4 {
                z += 0.08;
            }
            pos.push([x, y, z]);
        }
    }
    let id = |i: u32, j: u32| j * (n + 1) + i;
    let mut tris = Vec::new();
    for j in 0..n {
        for i in 0..n {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    TriMesh::new(pos, tris)
}

/// Feature edges (each counted from both faces) on the ridge (both ends at y = 0.5) and near the spike.
fn ridge_and_spike(t: &Topo, feat: &[[bool; 3]]) -> (usize, usize) {
    let (mut on, mut spike) = (0, 0);
    for f in 0..t.n_faces() {
        for k in 0..3 {
            if !feat[f][k] {
                continue;
            }
            let (a, b) = (t.pos[t.vid[f][k] as usize], t.pos[t.vid[f][(k + 1) % 3] as usize]);
            if (a[1] - 0.5).abs() < 1e-9 && (b[1] - 0.5).abs() < 1e-9 {
                on += 1;
            }
            if (a[0] - 0.25).abs() < 0.1 && (a[1] - 0.25).abs() < 0.1 {
                spike += 1;
            }
        }
    }
    (on, spike)
}

#[test]
fn uv7_feature_lines_hysteresis_and_minimum_length() {
    // min length 0.6 x diagonal (about 0.87): the ridge line (about 1.0 long) stays, the spike's line (about 0.7:
    // its ring and spokes) goes
    let mut wp = WrapParams { on: true, min_line_share: 0.6, feature_lo_deg: 40.0, ..Default::default() };
    // a 50 degree ridge (weak: between 40 and 60) with one raised vertex (strong edges there): the whole ridge is kept
    let m = roof(50.0, Some(20), 0.05);
    let t = Topo::build(&m);
    let elig = vec![true; t.n_faces()];
    let (feat, dropped) = wrap::feature_edges(&t, &elig, &wp);
    let (on, spike) = ridge_and_spike(&t, &feat);
    assert_eq!(on, 80, "the whole ridge (40 edges, both sides) continues the strong edges");
    assert_eq!(spike, 0, "the spike's line is short: dropped");
    assert!(dropped > 0);
    // without a strong edge the weak ridge is no feature line (hysteresis needs a strong start)
    let m = roof(50.0, None, 0.0);
    let t = Topo::build(&m);
    let (feat, _) = wrap::feature_edges(&t, &elig, &wp);
    assert_eq!(ridge_and_spike(&t, &feat).0, 0);
    // filter off: exactly the FYM-UV6 features (strong edges only: part of the ridge, the spike kept)
    wp.min_line_share = 0.0;
    wp.feature_lo_deg = 60.0;
    let m = roof(50.0, Some(20), 0.05);
    let t = Topo::build(&m);
    let (feat, dropped) = wrap::feature_edges(&t, &elig, &wp);
    let (on, spike) = ridge_and_spike(&t, &feat);
    // (no ridge edge itself is above 60 degrees: the strong edges are the bump's flanks)
    assert!(on < 80 && spike > 0 && dropped == 0, "{on} {spike} {dropped}");
}

/// A box 2 x 2 x 2, each side an n x n grid, with one vertex of the top side pushed up by `spike` (a stray feature).
pub(super) fn gridbox(n: u32, spike: f64) -> TriMesh {
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tris = Vec::new();
    let mut key: std::collections::HashMap<[i64; 3], u32> = std::collections::HashMap::new();
    let mut vid = |p: [f64; 3], pos: &mut Vec<[f64; 3]>| -> u32 {
        let k = p.map(|x| (x * 1e6).round() as i64);
        *key.entry(k).or_insert_with(|| {
            pos.push(p);
            (pos.len() - 1) as u32
        })
    };
    // sides: (normal axis, sign)
    for ax in 0..3 {
        for sg in [-1.0f64, 1.0] {
            let (u, v) = ((ax + 1) % 3, (ax + 2) % 3);
            let mut ids = vec![vec![0u32; (n + 1) as usize]; (n + 1) as usize];
            for (j, row) in ids.iter_mut().enumerate() {
                for (i, slot) in row.iter_mut().enumerate() {
                    let mut p = [0.0; 3];
                    p[ax] = sg;
                    p[u] = -1.0 + 2.0 * i as f64 / n as f64;
                    p[v] = -1.0 + 2.0 * j as f64 / n as f64;
                    *slot = vid(p, &mut pos);
                }
            }
            for j in 0..n as usize {
                for i in 0..n as usize {
                    let (a, b, c, d) = (ids[j][i], ids[j][i + 1], ids[j + 1][i + 1], ids[j + 1][i]);
                    if sg > 0.0 {
                        tris.push([a, b, c]);
                        tris.push([a, c, d]);
                    } else {
                        tris.push([a, c, b]);
                        tris.push([a, d, c]);
                    }
                }
            }
        }
    }
    // top side (z = +1): its centre vertex
    if let Some(i) = pos.iter().position(|p| p[2] == 1.0 && p[0] == 0.0 && p[1] == 0.0) {
        pos[i][2] += spike;
    }
    TriMesh::new(pos, tris)
}

#[test]
fn uv7_box_with_a_stray_feature_merges_to_at_most_six_islands() {
    let m = gridbox(4, 0.6);
    let o = unwrap(&m, &wrap_on()).unwrap();
    assert_exact(&m, &o, "box uv7");
    let w = o.report.wrap.clone().expect("wrap report");
    let d = unwrap(&m, &UvParams::default()).unwrap();
    assert!(islands(&m, &o) <= 6, "{} islands: {w:?}", islands(&m, &o));
    assert!(islands(&m, &o) <= islands(&m, &d), "uv7 {} vs default {}", islands(&m, &o), islands(&m, &d));
    let mut p = uv6(wrap_on());
    p.wrap.merge = true;
    let o_m = unwrap(&m, &p).unwrap();
    let o6 = unwrap(&m, &uv6(wrap_on())).unwrap();
    assert!(o_m.report.wrap.as_ref().unwrap().merges >= 1, "{:?}", o_m.report.wrap);
    assert!(islands(&m, &o_m) < islands(&m, &o6), "merge {} vs uv6 {}", islands(&m, &o_m), islands(&m, &o6));
}

/// Closed cylinder of radius 1 (z 0..2) whose top rim is a fillet of radius 0.25 in `seg` facets, flat caps.
fn filleted_cylinder(n: u32, rings: u32, seg: u32) -> TriMesh {
    let rf = 0.25;
    let mut rows: Vec<(f64, f64)> = (0..=rings).map(|r| (1.0, 1.75 * r as f64 / rings as f64)).collect();
    for s in 1..=seg {
        let a = std::f64::consts::FRAC_PI_2 * s as f64 / seg as f64;
        rows.push((1.0 - rf + rf * a.cos(), 1.75 + rf * a.sin()));
    }
    let mut pos = Vec::new();
    for &(rad, z) in &rows {
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            pos.push([rad * a.cos(), rad * a.sin(), z]);
        }
    }
    let id = |r: usize, i: u32| r as u32 * n + (i % n);
    let mut tris = Vec::new();
    for r in 0..rows.len() - 1 {
        for i in 0..n {
            tris.push([id(r, i), id(r, i + 1), id(r + 1, i + 1)]);
            tris.push([id(r, i), id(r + 1, i + 1), id(r + 1, i)]);
        }
    }
    let c0 = pos.len() as u32;
    pos.push([0.0, 0.0, 0.0]);
    let c1 = pos.len() as u32;
    pos.push([0.0, 0.0, 2.0]);
    let last = rows.len() - 1;
    for i in 0..n {
        tris.push([c0, id(0, i + 1), id(0, i)]);
        tris.push([c1, id(last, i), id(last, i + 1)]);
    }
    TriMesh::new(pos, tris)
}

#[test]
fn uv7_cylinder_side_and_fillet_become_one_island() {
    let (n, rings, seg) = (32, 6, 4);
    let m = filleted_cylinder(n, rings, seg);
    // CAD-like crease angle: every fillet facet row (22.5 degrees) is its own crease region
    let mut p = wrap_on();
    p.wrap.feature_deg = 20.0;
    p.wrap.feature_lo_deg = 20.0;
    let o = unwrap(&m, &p).unwrap();
    assert_exact(&m, &o, "fillet uv7");
    let w = o.report.wrap.clone().expect("wrap report");
    let o6 = unwrap(&m, &uv6(p.clone())).unwrap();
    assert!(islands(&m, &o) < islands(&m, &o6), "uv7 {} vs uv6 {} islands: {w:?}", islands(&m, &o), islands(&m, &o6));
    // a side face and the first fillet row's face above it share one island (one chart)
    let side = (rings as usize - 1) * 2 * n as usize;
    let fillet = rings as usize * 2 * n as usize;
    assert_eq!(o.chart_of_face[side], o.chart_of_face[fillet], "{w:?}");
    assert!(w.merges >= 1 && o.report.stretch_l2 <= p.wrap.max_stretch && o.report.stretch_linf <= p.wrap.max_stretch_linf, "{w:?} {:?}", o.report);
}

#[test]
fn uv7_cylinder_caps_are_not_merged_across_the_rim() {
    // the rim's angle defect (360 degrees in total) is far above wrap.merge_curv_deg: the caps stay apart
    let m = cylinder(32, 8);
    let o = unwrap(&m, &wrap_on()).unwrap();
    assert_exact(&m, &o, "cylinder");
    let w = o.report.wrap.clone().expect("wrap report");
    assert!(w.merge_refused_curv >= 2, "{w:?}");
    assert_eq!((w.charts, w.merges), (3, 0), "{w:?}");
}

/// A 2 x 2 x 2 cube with every corner cut off by `c` (a truncated cube): 6 octagons (fans) and 8 corner triangles.
pub(super) fn truncated_cube(c: f64) -> TriMesh {
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tris = Vec::new();
    let mut key: std::collections::HashMap<[i64; 3], u32> = std::collections::HashMap::new();
    let mut vid = |p: [f64; 3], pos: &mut Vec<[f64; 3]>| -> u32 {
        let k = p.map(|x| (x * 1e6).round() as i64);
        *key.entry(k).or_insert_with(|| {
            pos.push(p);
            (pos.len() - 1) as u32
        })
    };
    let e = 1.0 - c;
    for ax in 0..3 {
        for sg in [-1.0f64, 1.0] {
            let (u, v) = ((ax + 1) % 3, (ax + 2) % 3);
            // octagon in (u, v), counter-clockwise seen from +u x v
            let oct: [(f64, f64); 8] = [(e, -1.0), (1.0, -e), (1.0, e), (e, 1.0), (-e, 1.0), (-1.0, e), (-1.0, -e), (-e, -1.0)];
            let mut ids = Vec::new();
            for &(a, b) in &oct {
                let mut p = [0.0; 3];
                p[ax] = sg;
                p[u] = a;
                p[v] = b;
                ids.push(vid(p, &mut pos));
            }
            for i in 1..7 {
                if sg > 0.0 {
                    tris.push([ids[0], ids[i], ids[i + 1]]);
                } else {
                    tris.push([ids[0], ids[i + 1], ids[i]]);
                }
            }
        }
    }
    for sx in [-1.0f64, 1.0] {
        for sy in [-1.0f64, 1.0] {
            for sz in [-1.0f64, 1.0] {
                let a = vid([sx * e, sy, sz], &mut pos);
                let b = vid([sx, sy * e, sz], &mut pos);
                let d = vid([sx, sy, sz * e], &mut pos);
                // outward normal along (sx, sy, sz)
                if sx * sy * sz > 0.0 {
                    tris.push([a, b, d]);
                } else {
                    tris.push([a, d, b]);
                }
            }
        }
    }
    TriMesh::new(pos, tris)
}

#[test]
fn uv7_single_triangle_islands_join_a_neighbour() {
    let m = truncated_cube(0.4);
    let mut p = wrap_on();
    // corner triangles meet the sides at 54.7 degrees: a crease angle of 45 makes each one its own (1-face) region
    p.wrap.feature_deg = 45.0;
    p.wrap.feature_lo_deg = 45.0;
    p.wrap.cap_default = false;
    p.wrap.merge = false;
    let o = unwrap(&m, &p).unwrap();
    assert_exact(&m, &o, "truncated cube uv7");
    let w = o.report.wrap.clone().expect("wrap report");
    let mut p0 = p.clone();
    p0.wrap.tiny_faces = 0;
    let o0 = unwrap(&m, &p0).unwrap();
    let w0 = o0.report.wrap.clone().expect("wrap report");
    assert!(w0.tiny_islands >= 8, "the corners are single-triangle islands without the merge: {w0:?}");
    assert_eq!(w.tiny_islands, 0, "{w:?}");
    assert!(w.tiny_merged >= 8, "{w:?}");
    assert_eq!(islands(&m, &o) + w.tiny_merged, islands(&m, &o0));
    assert!(o.report.stretch_l2 <= p.wrap.max_stretch && o.report.stretch_linf <= p.wrap.max_stretch_linf, "{:?}", o.report);
}

#[test]
fn uv7_never_more_islands_than_the_default() {
    let m = truncated_cube(0.4);
    let mut p = uv6(wrap_on());
    p.wrap.feature_deg = 45.0;
    p.wrap.feature_lo_deg = 45.0;
    let raw = unwrap(&m, &p).unwrap();
    p.wrap.cap_default = true;
    let o = unwrap(&m, &p).unwrap();
    let d = unwrap(&m, &UvParams::default()).unwrap();
    assert_exact(&m, &o, "capped");
    let w = o.report.wrap.clone().expect("wrap report");
    assert!(raw.report.charts > d.report.charts, "fixture: the raw wrap has more charts ({}) than the default ({})", raw.report.charts, d.report.charts);
    assert!(w.kept_default && w.wrapped_area_share == 0.0 && w.default_charts == d.report.charts, "{w:?}");
    assert_eq!((o.uv.clone(), o.chart_of_face.clone()), (d.uv.clone(), d.chart_of_face.clone()), "the default result itself");
    // and a wrap that has fewer charts is kept
    let b = cylinder(32, 8);
    let ob = unwrap(&b, &wrap_on()).unwrap();
    let wb = ob.report.wrap.clone().unwrap();
    assert!(!wb.kept_default && ob.report.charts <= wb.default_charts, "{wb:?}");
}

#[test]
fn uv7_deterministic_and_params_validated() {
    let m = noisy_sphere_with_handles(4);
    let run = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| unwrap(&m, &wrap_on()).unwrap());
    let (a, b) = (run(1), run(4));
    assert_eq!(a.uv, b.uv);
    assert_eq!(a.report, b.report);
    let bad = |f: &dyn Fn(&mut WrapParams)| {
        let mut p = wrap_on();
        f(&mut p.wrap);
        p.validate().is_err()
    };
    assert!(bad(&|w| w.handle_share = -0.1));
    assert!(bad(&|w| w.min_line_share = 1.5));
    assert!(bad(&|w| w.feature_lo_deg = f64::NAN));
    assert!(bad(&|w| w.merge_curv_deg = -1.0));
    assert!(bad(&|w| w.tiny_faces = 1000));
    let j = serde_json::to_value(UvParams::default()).unwrap();
    assert!(j.get("wrap").is_none(), "{j}");
}

#[test]
fn uv7_coincident_sheets_are_wrapped_as_surfaces() {
    // a 12 x 12 grid stored twice (duplicated triangles, as in game exports): every inner edge has four faces, so
    // without pairing every face is its own island
    let g = primitives::grid(12);
    let mut tris = g.triangles.clone();
    tris.extend(g.triangles.iter().copied());
    let m = TriMesh::new(g.positions.clone(), tris);
    let mut p = wrap_on();
    p.wrap.cap_default = false;
    let o = unwrap(&m, &p).unwrap();
    assert_exact(&m, &o, "sheets uv7");
    let w = o.report.wrap.clone().expect("wrap report");
    let o6 = unwrap(&m, &uv6(wrap_on())).unwrap();
    assert!(w.singular_pairs > 0, "{w:?}");
    // (the islands helper does not pair singular edges: count charts, each one connected in UV)
    assert!(o.report.charts <= 4, "{} charts: {w:?}", o.report.charts);
    assert!(islands(&m, &o6) >= m.n_faces() / 2, "uv6: {} islands", islands(&m, &o6));
    // the default unwrap is not changed by the pairing (wrap only)
    let d = unwrap(&m, &UvParams::default()).unwrap();
    assert!(d.report.wrap.is_none() && islands(&m, &d) >= m.n_faces() / 2);
}

