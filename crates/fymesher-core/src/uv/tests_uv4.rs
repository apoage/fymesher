//! FYM-UV4 tests: developable charts, quad-loop grid charts, upright orientation, mirror stacking.

use super::tests::cylinder;
use super::*;
use crate::primitives;

fn uvt(o: &UvOut, f: usize) -> [P2; 3] {
    std::array::from_fn(|c| [o.uv[3 * f + c][0] as f64, o.uv[3 * f + c][1] as f64])
}

/// 0 flips, 0 overlaps, in [0, 1], on the faces `on` (all when None); charts may contain slits (cut charts).
fn assert_valid(m: &TriMesh, o: &UvOut, skip: &[bool]) {
    assert_eq!(o.uv.len(), 3 * m.n_faces());
    let keep: Vec<usize> = (0..m.n_faces()).filter(|&f| !skip.get(f).copied().unwrap_or(false)).collect();
    let tris: Vec<[P2; 3]> = keep.iter().map(|&f| uvt(o, f)).collect();
    assert!(o.uv.iter().all(|q| (0.0..=1.0).contains(&q[0]) && (0.0..=1.0).contains(&q[1])), "uv outside [0,1]");
    assert_eq!(check::flipped(&tris, 1e-12), Vec::<usize>::new(), "flipped");
    let n = tris.len();
    for i in 0..n {
        for j in i + 1..n {
            assert!(check::overlaps(&[tris[i], tris[j]], 1e-9).is_empty(), "faces {} and {} overlap", keep[i], keep[j]);
        }
    }
}

/// Sander stretch of one output chart, measured on the written UVs (welded by UV position inside the chart).
fn chart_stretch(m: &TriMesh, o: &UvOut, c: u32) -> (f64, f64) {
    let t = Topo::build(m);
    let faces: Vec<u32> = (0..m.n_faces() as u32).filter(|&f| o.chart_of_face[f as usize] == c).collect();
    let cm = ChartMesh::new(&t, &faces);
    // per corner -> uv; build a local mesh with one vertex per corner (stretch only needs the triangles)
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let mut uv = Vec::new();
    for (k, &f) in faces.iter().enumerate() {
        let mut tr = [0u32; 3];
        for (c, slot) in tr.iter_mut().enumerate() {
            *slot = verts.len() as u32;
            verts.push(cm.verts[cm.tris[k][c] as usize]);
            let q = o.uv[3 * f as usize + c];
            uv.push([q[0] as f64, q[1] as f64]);
        }
        tris.push(tr);
    }
    let cm2 = ChartMesh { faces: cm.faces.clone(), verts, tris, frame: cm.frame.clone(), area3: cm.area3.clone() };
    param::stretch(&cm2, &uv)
}

fn fill(m: &TriMesh, o: &UvOut, c: u32) -> f64 {
    let faces: Vec<usize> = (0..m.n_faces()).filter(|&f| o.chart_of_face[f] == c).collect();
    let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    let mut a = 0.0;
    for &f in &faces {
        let t = uvt(o, f);
        a += check::signed(&t).abs();
        for q in t {
            x0 = x0.min(q[0]);
            x1 = x1.max(q[0]);
            y0 = y0.min(q[1]);
            y1 = y1.max(q[1]);
        }
    }
    a / ((x1 - x0) * (y1 - y0))
}

fn dev_on() -> UvParams {
    UvParams { dev: DevParams { on: true, ..Default::default() }, ..Default::default() }
}

#[test]
fn uv4_defaults_do_not_serialize_new_keys() {
    let j = serde_json::to_string(&UvParams::default()).unwrap();
    for k in ["\"dev\"", "\"quad\"", "\"orient\"", "\"stack\""] {
        assert!(!j.contains(k), "{k} in {j}");
    }
    let o = unwrap(&primitives::cube(), &UvParams::default()).unwrap();
    let r = serde_json::to_string(&o.report).unwrap();
    assert!(!r.contains("\"dev\"") && !r.contains("\"quad\"") && !r.contains("\"stack\"") && !r.contains("upright"), "{r}");
}

#[test]
fn uv4_cube_unfolds_to_six_squares_with_stretch_one() {
    let m = primitives::cube();
    let o = unwrap(&m, &dev_on()).unwrap();
    assert_valid(&m, &o, &[]);
    let d = o.report.dev.clone().expect("dev report");
    assert_eq!((d.charts, d.planes, d.faces, d.exact), (6, 6, 12, 6), "{d:?}");
    assert_eq!(o.report.charts, 6);
    for c in 0..6 {
        let (l2, linf) = chart_stretch(&m, &o, c);
        assert!((l2 - 1.0).abs() < 1e-6 && (linf - 1.0).abs() < 1e-6, "chart {c}: {l2} {linf}");
        assert!(fill(&m, &o, c) > 0.9999, "chart {c} is not an axis-aligned square");
    }
}

#[test]
fn uv4_cylinder_unrolls_to_one_rectangle_and_two_discs() {
    let (n, rings) = (24u32, 4u32);
    let m = cylinder(n, rings);
    let o = unwrap(&m, &dev_on()).unwrap();
    assert_valid(&m, &o, &[]);
    let d = o.report.dev.clone().expect("dev report");
    assert_eq!((d.charts, d.planes, d.cylinders), (3, 2, 1), "{d:?}");
    // the tube is cut along one ruling (rings edges), unrolled exactly
    assert_eq!(d.cut_edges, rings as usize);
    assert_eq!(d.exact, 3);
    assert_eq!(o.report.charts, 3);
    let tube = o.chart_of_face[0];
    assert!((0..2 * n * rings).all(|f| o.chart_of_face[f as usize] == tube), "tube is one chart");
    let (l2, linf) = chart_stretch(&m, &o, tube);
    assert!((l2 - 1.0).abs() < 1e-6 && (linf - 1.0).abs() < 1e-6, "{l2} {linf}");
    assert!(fill(&m, &o, tube) > 0.9999, "tube is not an axis-aligned rectangle: fill {}", fill(&m, &o, tube));
}

#[test]
fn uv4_curved_regions_go_to_the_default_pipeline() {
    // a sphere has no flat vertex: every face goes to the default charts
    let m = primitives::icosphere(1.0, 2);
    let o = unwrap(&m, &dev_on()).unwrap();
    assert_valid(&m, &o, &[]);
    let d = o.report.dev.clone().unwrap();
    assert_eq!(d.charts, 0);
    let base = unwrap(&m, &UvParams::default()).unwrap();
    assert_eq!(o.uv, base.uv, "nothing developable: the default output");
}

/// A quad grid of nx x ny quads, fan-triangulated per quad like the OBJ loader does, with uneven column / row
/// spacing, bent around the y axis (developable).
fn quad_sheet(nx: u32, ny: u32) -> (TriMesh, Vec<(u32, u32)>) {
    let xs: Vec<f64> = (0..=nx).map(|i| i as f64 + 0.3 * (i as f64 * 0.7).sin()).collect();
    let ys: Vec<f64> = (0..=ny).map(|j| 0.8 * j as f64 + 0.2 * (j as f64 * 1.3).cos()).collect();
    let mut pos = Vec::new();
    let mut ij = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx {
            let a = xs[i as usize] / 6.0;
            pos.push([6.0 * a.sin(), ys[j as usize], 6.0 * a.cos()]);
            ij.push((i, j));
        }
    }
    let id = |i: u32, j: u32| j * (nx + 1) + i;
    let mut tris = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            let q = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            tris.push([q[0], q[1], q[2]]);
            tris.push([q[0], q[2], q[3]]);
        }
    }
    (TriMesh::new(pos, tris), ij)
}

fn quad_on() -> UvParams {
    UvParams { quad: QuadParams { on: true, ..Default::default() }, ..Default::default() }
}

/// Every quad (consecutive triangle pair) of a grid chart is an axis-aligned rectangle in UV.
fn assert_quads_axis_aligned(m: &TriMesh, o: &UvOut) {
    for q in 0..m.n_faces() / 2 {
        let mut us: Vec<f32> = Vec::new();
        let mut vs: Vec<f32> = Vec::new();
        for f in [2 * q, 2 * q + 1] {
            for c in 0..3 {
                us.push(o.uv[3 * f + c][0]);
                vs.push(o.uv[3 * f + c][1]);
            }
        }
        us.sort_by(f32::total_cmp);
        us.dedup();
        vs.sort_by(f32::total_cmp);
        vs.dedup();
        assert_eq!((us.len(), vs.len()), (2, 2), "quad {q} not an axis-aligned rectangle: {us:?} {vs:?}");
    }
}

#[test]
fn uv4_quad_grid_patch_maps_to_an_axis_aligned_rectangle() {
    let (m, ij) = quad_sheet(10, 10);
    let o = unwrap(&m, &quad_on()).unwrap();
    assert_valid(&m, &o, &[]);
    let q = o.report.quad.clone().expect("quad report");
    assert_eq!((q.quads, q.charts, q.faces, q.extraordinary), (100, 1, 200, 0), "{q:?}");
    assert_eq!(o.report.charts, 1);
    assert_quads_axis_aligned(&m, &o);
    // every grid column is one u (or v, if packed turned) value: the edge loops are straight lines
    let mut col: std::collections::BTreeMap<u32, Vec<(f32, f32)>> = Default::default();
    for (f, tr) in m.triangles.iter().enumerate() {
        for c in 0..3 {
            col.entry(ij[tr[c] as usize].0).or_default().push((o.uv[3 * f + c][0], o.uv[3 * f + c][1]));
        }
    }
    let same_u = col.values().all(|l| l.iter().all(|x| x.0 == l[0].0));
    let same_v = col.values().all(|l| l.iter().all(|x| x.1 == l[0].1));
    assert!(same_u || same_v, "grid columns are not straight UV lines");
    assert!((fill(&m, &o, 0) - 1.0).abs() < 1e-6);
}

#[test]
fn uv4_quad_cube_patches_follow_the_loops() {
    // a cube of 4 x 4 quads per side: 8 extraordinary corners (valence 3)
    let n = 4u32;
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut key: std::collections::HashMap<[i64; 3], u32> = Default::default();
    let mut vid = |p: [i64; 3], pos: &mut Vec<[f64; 3]>| -> u32 {
        *key.entry(p).or_insert_with(|| {
            pos.push(p.map(|x| x as f64 / n as f64));
            (pos.len() - 1) as u32
        })
    };
    let mut tris = Vec::new();
    let n = n as i64;
    // six sides: (normal axis, sign)
    for ax in 0..3 {
        for &sg in &[0i64, 1] {
            let (a1, a2) = ((ax + 1) % 3, (ax + 2) % 3);
            for i in 0..n {
                for j in 0..n {
                    let corner = |di: i64, dj: i64| {
                        let mut p = [0i64; 3];
                        p[ax] = sg * n;
                        p[a1] = i + di;
                        p[a2] = j + dj;
                        p
                    };
                    let mut q = [corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)].map(|p| vid(p, &mut pos));
                    if sg == 0 {
                        q.reverse();
                    }
                    tris.push([q[0], q[1], q[2]]);
                    tris.push([q[0], q[2], q[3]]);
                }
            }
        }
    }
    let m = TriMesh::new(pos, tris);
    let o = unwrap(&m, &quad_on()).unwrap();
    assert_valid(&m, &o, &[]);
    let q = o.report.quad.clone().unwrap();
    assert_eq!((q.quads, q.extraordinary, q.faces), (96, 8, 192), "{q:?}");
    assert_eq!(q.patches, 6, "{q:?}");
    assert!(o.report.charts <= 6 && o.report.charts >= 2, "{}", o.report.charts);
    assert_quads_axis_aligned(&m, &o);
    for c in 0..o.report.charts as u32 {
        let (l2, linf) = chart_stretch(&m, &o, c);
        assert!((l2 - 1.0).abs() < 1e-6 && (linf - 1.0).abs() < 1e-6, "chart {c}: {l2} {linf}");
    }
}

#[test]
fn uv4_quad_mode_on_triangles_changes_nothing() {
    let m = primitives::icosphere(1.0, 2);
    let o = unwrap(&m, &quad_on()).unwrap();
    let base = unwrap(&m, &UvParams::default()).unwrap();
    assert_eq!(o.report.quad.as_ref().unwrap().charts, 0);
    assert_eq!(o.uv, base.uv);
}

/// An asymmetric bumpy sheet on x > 0 and its mirror image on x < 0, joined along x = 0.
fn mirrored_sheet() -> TriMesh {
    let (nx, ny) = (6i32, 5i32);
    let h = |x: f64, y: f64| 0.15 * (1.7 * x + 0.4).sin() * (1.1 * y).cos() + 0.05 * x * y;
    let mut pos = Vec::new();
    let id = |i: i32, j: i32| ((j * (2 * nx + 1)) + (i + nx)) as u32;
    for j in 0..=ny {
        for i in -nx..=nx {
            let (x, y) = (i as f64 * 0.25, j as f64 * 0.3);
            pos.push([x, y, h(x.abs(), y)]);
        }
    }
    let mut tris = Vec::new();
    for j in 0..ny {
        for i in -nx..nx {
            // mirror-consistent diagonals: the diagonal pattern is mirrored across x = 0
            if i >= 0 {
                tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            } else {
                tris.push([id(i, j), id(i + 1, j), id(i, j + 1)]);
                tris.push([id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
    }
    TriMesh::new(pos, tris)
}

#[test]
fn uv4_mirrored_pair_stacks() {
    let m = mirrored_sheet();
    let p = UvParams { stack: StackParams { symmetric: true, ..Default::default() }, ..Default::default() };
    let o = unwrap(&m, &p).unwrap();
    let s = o.report.stack.clone().expect("stack report");
    let pl = s.plane.expect("a plane");
    assert!((pl[0].abs() - 1.0).abs() < 1e-9 && pl[3].abs() < 1e-9, "{pl:?}");
    assert_eq!(s.stacked_faces, m.n_faces() / 2);
    assert!((s.paired_share - 1.0).abs() < 1e-9);
    // the master half (x > 0) is valid on its own; every copy has exactly its partner's UVs, wound the other way
    let cen = |f: usize| m.triangles[f].iter().map(|&v| m.positions[v as usize][0]).sum::<f64>() / 3.0;
    let copy: Vec<bool> = (0..m.n_faces()).map(|f| cen(f) < 0.0).collect();
    assert_valid(&m, &o, &copy);
    for f in 0..m.n_faces() {
        if !copy[f] {
            continue;
        }
        let mirror = |v: u32| {
            let q = m.positions[v as usize];
            [-q[0], q[1], q[2]]
        };
        let g = (0..m.n_faces())
            .find(|&g| {
                let mut a: Vec<[i64; 3]> = m.triangles[f].iter().map(|&v| mirror(v).map(|x| (x * 1e6).round() as i64)).collect();
                let mut b: Vec<[i64; 3]> = m.triangles[g].iter().map(|&v| m.positions[v as usize].map(|x| (x * 1e6).round() as i64)).collect();
                a.sort();
                b.sort();
                a == b
            })
            .expect("partner");
        let mut a: Vec<(u32, u32)> = (0..3).map(|c| (o.uv[3 * f + c][0].to_bits(), o.uv[3 * f + c][1].to_bits())).collect();
        let mut b: Vec<(u32, u32)> = (0..3).map(|c| (o.uv[3 * g + c][0].to_bits(), o.uv[3 * g + c][1].to_bits())).collect();
        a.sort();
        b.sort();
        assert_eq!(a, b, "face {f} not stacked on {g}");
        assert!(check::signed(&uvt(&o, f)) < 0.0, "a mirrored copy is wound the other way");
    }
}

/// The mirrored sheet with a checkerboard of heights (non-planar cells) whose two outer +x columns take the other
/// diagonal: the vertex set stays mirror-symmetric about x = 0, the faces of those columns have no mirror partner and
/// the area centroid moves off the plane by ~0.001 (30x the pairing tolerance).
fn mirrored_sheet_uneven() -> TriMesh {
    let (nx, ny) = (6i32, 5i32);
    let h = |x: f64, y: f64| 0.15 * (1.7 * x + 0.4).sin() * (1.1 * y).cos() + 0.05 * x * y;
    let mut pos = Vec::new();
    let id = |i: i32, j: i32| ((j * (2 * nx + 1)) + (i + nx)) as u32;
    for j in 0..=ny {
        for i in -nx..=nx {
            let (x, y) = (i as f64 * 0.25, j as f64 * 0.3);
            pos.push([x, y, h(x.abs(), y) + 0.3 * ((i.abs() + j) % 2) as f64]);
        }
    }
    let mut tris = Vec::new();
    for j in 0..ny {
        for i in -nx..nx {
            if (0..nx - 2).contains(&i) {
                tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            } else {
                tris.push([id(i, j), id(i + 1, j), id(i, j + 1)]);
                tris.push([id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
    }
    TriMesh::new(pos, tris)
}

#[test]
fn uv4_stack_plane_found_when_the_area_centroid_is_off_it() {
    let m = mirrored_sheet_uneven();
    let p = UvParams { stack: StackParams { symmetric: true, ..Default::default() }, ..Default::default() };
    let o = unwrap(&m, &p).unwrap();
    let s = o.report.stack.clone().expect("stack report");
    let pl = s.plane.expect("a plane");
    assert!((pl[0].abs() - 1.0).abs() < 1e-9 && pl[3].abs() < 1e-9, "{pl:?}");
    // the 4 x 5 inner -x cells (40 faces) have a partner on x > 0; the 2 x 5 outer -x cells do not and stay masters
    assert_eq!(s.stacked_faces, 40);
    assert!(s.paired_share > 0.5 && s.paired_share < 0.9, "{}", s.paired_share);
    let cen = |f: usize| m.triangles[f].iter().map(|&v| m.positions[v as usize][0]).sum::<f64>() / 3.0;
    let copy: Vec<bool> = (0..m.n_faces()).map(|f| cen(f) < 0.0 && cen(f) > -1.0).collect();
    assert_valid(&m, &o, &copy);
}

#[test]
fn uv4_no_symmetry_no_stacking() {
    let m = super::tests::torus(9, 7);
    let p = UvParams { stack: StackParams { symmetric: true, ..Default::default() }, ..Default::default() };
    // a torus is symmetric; a deformed one is not
    let mut m2 = m.clone();
    for (i, q) in m2.positions.iter_mut().enumerate() {
        q[0] += 0.01 * ((i * 7919) % 13) as f64;
    }
    let o = unwrap(&m2, &p).unwrap();
    let s = o.report.stack.clone().unwrap();
    assert!(s.plane.is_none() && s.stacked_faces == 0, "{s:?}");
    let mut p0 = p.clone();
    p0.stack.symmetric = false;
    assert_eq!(o.uv, unwrap(&m2, &p0).unwrap().uv);
}

#[test]
fn uv4_upright_puts_world_up_on_plus_v() {
    // the cylinder axis is Z; with up = +Z the unrolled tube's V grows with z, with up = -Z it shrinks with z (one of
    // the two needs quarter turns whatever frame the unroller picks)
    let m = cylinder(24, 4);
    for sgn in [1.0, -1.0] {
        let mut p = dev_on();
        p.orient.upright = true;
        p.orient.up = [0.0, 0.0, sgn];
        let o = unwrap(&m, &p).unwrap();
        assert_valid(&m, &o, &[]);
        assert!(o.report.upright_turned.is_some());
        let (mut cov, mut n) = (0.0, 0.0);
        for f in 0..2 * 24 * 4 {
            for c in 0..3 {
                let z = m.positions[m.triangles[f][c] as usize][2];
                cov += sgn * (z - 1.0) * (o.uv[3 * f + c][1] as f64);
                n += 1.0;
            }
        }
        assert!(cov / n > 0.0, "up {sgn}: V does not grow with the height");
        // and every chart's height gradient points to +V within 45 degrees (quarter turns only)
        for f in 0..m.n_faces() {
            let t = uvt(&o, f);
            let h = m.triangles[f].map(|v| sgn * m.positions[v as usize][2]);
            let (e1, e2) = ([t[1][0] - t[0][0], t[1][1] - t[0][1]], [t[2][0] - t[0][0], t[2][1] - t[0][1]]);
            let det = e1[0] * e2[1] - e1[1] * e2[0];
            let (d1, d2) = (h[1] - h[0], h[2] - h[0]);
            let g = [(d1 * e2[1] - d2 * e1[1]) / det, (e1[0] * d2 - e2[0] * d1) / det];
            if g[0].hypot(g[1]) > 1e-9 {
                assert!(g[1] >= g[0].abs() - 1e-9, "up {sgn}, face {f}: up is not +V: {g:?}");
            }
        }
    }
}

#[test]
fn uv4_all_on_deterministic_across_thread_counts() {
    let (m, _) = quad_sheet(8, 6);
    let mut p = quad_on();
    p.dev.on = true;
    p.orient.upright = true;
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| unwrap(&m, &p).unwrap().uv)
    };
    let a = run(1);
    assert_eq!(a, run(4));
    assert_eq!(a, run(8));
    let c = cylinder(16, 3);
    let mut p2 = dev_on();
    p2.stack.symmetric = true;
    let run2 = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| unwrap(&c, &p2).unwrap().uv)
    };
    assert_eq!(run2(1), run2(6));
}

#[test]
fn uv4_params_are_validated() {
    assert!(UvParams { quad: QuadParams { max_linf: 0.5, ..Default::default() }, ..Default::default() }.validate().is_err());
    assert!(UvParams { orient: OrientParams { up: [0.0; 3], ..Default::default() }, ..Default::default() }.validate().is_err());
    assert!(UvParams { dev: DevParams { feature_deg: -1.0, ..Default::default() }, ..Default::default() }.validate().is_err());
    assert!(UvParams { stack: StackParams { tol: 0.0, ..Default::default() }, ..Default::default() }.validate().is_err());
}

#[test]
fn uv4_skewed_fan_quads_are_recovered_by_their_fan_order() {
    // a 6 x 6 grid sheared by 33 degrees: corners 57 / 123 degrees, beyond pair_deg 25 but inside consecutive_deg 45;
    // each quad is split as the loaders do: (a, b, c), (a, c, d) (fan) or (a, b, c), (c, d, a) (trimesh)
    for trimesh_order in [false, true] {
        let n = 6u32;
        let sh = 33f64.to_radians().tan();
        let mut pos = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                pos.push([i as f64 + sh * j as f64, j as f64, 0.0]);
            }
        }
        let id = |i: u32, j: u32| j * (n + 1) + i;
        let mut tris = Vec::new();
        for j in 0..n {
            for i in 0..n {
                let q = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
                tris.push([q[0], q[1], q[2]]);
                tris.push(if trimesh_order { [q[2], q[3], q[0]] } else { [q[0], q[2], q[3]] });
            }
        }
        let m = TriMesh::new(pos, tris);
        let p = UvParams { quad: QuadParams { on: true, max_linf: 4.0, ..Default::default() }, max_stretch: 4.0, ..Default::default() };
        let o = unwrap(&m, &p).unwrap();
        assert_valid(&m, &o, &[]);
        let q = o.report.quad.clone().unwrap();
        assert_eq!((q.quads, q.charts, q.faces), (36, 1, 72), "trimesh order {trimesh_order}: {q:?}");
        assert_quads_axis_aligned(&m, &o);
        // without the loader rule (consecutive_deg 0) nothing pairs
        let p0 = UvParams { quad: QuadParams { on: true, consecutive_deg: 0.0, ..Default::default() }, ..Default::default() };
        assert_eq!(unwrap(&m, &p0).unwrap().report.quad.unwrap().quads, 0);
    }
}

#[test]
fn uv4_quad_patches_merge_into_an_l_shape_unless_rect_only() {
    // an L of three 3 x 3 blocks: corner vertex of valence 3 at the inner corner? no: a flat L has a concave border
    // vertex with 3 quads, whose trails cut it into rectangles; the merge rejoins them into one L-shaped grid chart
    let mut pos = Vec::new();
    let mut key = std::collections::HashMap::new();
    let mut tris = Vec::new();
    let mut vid = |x: u32, y: u32, pos: &mut Vec<[f64; 3]>| -> u32 {
        *key.entry((x, y)).or_insert_with(|| {
            pos.push([x as f64, y as f64, 0.0]);
            (pos.len() - 1) as u32
        })
    };
    for y in 0..6u32 {
        for x in 0..6u32 {
            if x >= 3 && y >= 3 {
                continue;
            }
            let q = [vid(x, y, &mut pos), vid(x + 1, y, &mut pos), vid(x + 1, y + 1, &mut pos), vid(x, y + 1, &mut pos)];
            tris.push([q[0], q[1], q[2]]);
            tris.push([q[0], q[2], q[3]]);
        }
    }
    let m = TriMesh::new(pos, tris);
    let o = unwrap(&m, &quad_on()).unwrap();
    assert_valid(&m, &o, &[]);
    let q = o.report.quad.clone().unwrap();
    assert_eq!(q.extraordinary, 1, "{q:?}");
    assert!(q.patches >= 2, "{q:?}");
    assert_eq!(q.charts, 1, "{q:?}");
    assert_quads_axis_aligned(&m, &o);
    let pr = UvParams { quad: QuadParams { on: true, rect_only: true, ..Default::default() }, ..Default::default() };
    let o2 = unwrap(&m, &pr).unwrap();
    assert!(o2.report.quad.unwrap().charts >= 2);
}
