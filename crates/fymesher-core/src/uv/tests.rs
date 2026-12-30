use super::*;
use crate::primitives;

pub(super) fn torus(nu: u32, nv: u32) -> TriMesh {
    let (r0, r1) = (1.0, 0.35);
    let mut pos = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (a, b) = (std::f64::consts::TAU * i as f64 / nu as f64, std::f64::consts::TAU * j as f64 / nv as f64);
            pos.push([(r0 + r1 * b.cos()) * a.cos(), (r0 + r1 * b.cos()) * a.sin(), r1 * b.sin()]);
        }
    }
    let id = |i: u32, j: u32| (i % nu) * nv + (j % nv);
    let mut tris = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    TriMesh::new(pos, tris)
}

pub(super) fn cylinder(n: u32, rings: u32) -> TriMesh {
    let mut pos = Vec::new();
    for r in 0..=rings {
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            pos.push([a.cos(), a.sin(), 2.0 * r as f64 / rings as f64]);
        }
    }
    let mut tris = Vec::new();
    let id = |r: u32, i: u32| r * n + (i % n);
    for r in 0..rings {
        for i in 0..n {
            tris.push([id(r, i), id(r, i + 1), id(r + 1, i + 1)]);
            tris.push([id(r, i), id(r + 1, i + 1), id(r + 1, i)]);
        }
    }
    // caps (fans)
    let c0 = pos.len() as u32;
    pos.push([0.0, 0.0, 0.0]);
    let c1 = pos.len() as u32;
    pos.push([0.0, 0.0, 2.0]);
    for i in 0..n {
        tris.push([c0, id(0, i + 1), id(0, i)]);
        tris.push([c1, id(rings, i), id(rings, i + 1)]);
    }
    TriMesh::new(pos, tris)
}

/// The guarantees, recomputed here independently of the pipeline's own check.
pub(super) fn assert_guarantees(m: &TriMesh, o: &UvOut) {
    assert_eq!(o.uv.len(), 3 * m.n_faces());
    let tris: Vec<[P2; 3]> = (0..m.n_faces()).map(|f| std::array::from_fn(|c| [o.uv[3 * f + c][0] as f64, o.uv[3 * f + c][1] as f64])).collect();
    assert!(o.uv.iter().all(|q| (0.0..=1.0).contains(&q[0]) && (0.0..=1.0).contains(&q[1])), "uv outside [0,1]");
    assert_eq!(check::flipped(&tris, 1e-12), Vec::<usize>::new(), "flipped");
    // brute-force overlap (no grid), same predicate
    let n = tris.len();
    for i in 0..n {
        for j in i + 1..n {
            let pair = [tris[i], tris[j]];
            assert!(check::overlaps(&pair, 1e-9).is_empty(), "faces {i} and {j} overlap");
        }
    }
    assert_eq!(o.report.flipped + o.report.overlapping + o.report.out_of_bounds, 0);
    // every chart is edge-connected and a disk; welded corners inside a chart share one UV
    let t = Topo::build(m);
    let mut inset = vec![false; n];
    let mut local = vec![NONE; n];
    for c in 0..o.report.charts as u32 {
        let faces: Vec<u32> = (0..n as u32).filter(|&f| o.chart_of_face[f as usize] == c).collect();
        assert!(!faces.is_empty());
        assert_eq!(charts::components(&t, &faces, &mut local).len(), 1, "chart {c} not connected");
        assert!(faces.len() == 1 || charts::is_disk(&t, &faces, &mut inset), "chart {c} not a disk");
        for &f in &faces {
            for k in 0..3 {
                let g = t.adj[f as usize][k];
                if g != NONE && o.chart_of_face[g as usize] == c {
                    // the shared edge has the same UVs on both sides
                    let (a, b) = (t.vid[f as usize][k], t.vid[f as usize][(k + 1) % 3]);
                    let uvf = |ff: u32, v: u32| o.uv[3 * ff as usize + t.vid[ff as usize].iter().position(|&x| x == v).unwrap()];
                    assert_eq!(uvf(f, a), uvf(g, a));
                    assert_eq!(uvf(f, b), uvf(g, b));
                }
            }
        }
    }
}

#[test]
fn uv1_cube_guarantees_and_six_or_fewer_charts() {
    let m = primitives::cube();
    let o = unwrap(&m, &UvParams::default()).unwrap();
    assert_guarantees(&m, &o);
    assert!(o.report.charts <= 6, "{:?}", o.report);
    assert!(o.report.stretch_l2 < 1.0001, "{:?}", o.report);
}

#[test]
fn uv1_sphere_cylinder_torus_guarantees() {
    for m in [primitives::icosphere(1.0, 3), cylinder(32, 6), torus(40, 16)] {
        let o = unwrap(&m, &UvParams::default()).unwrap();
        assert_guarantees(&m, &o);
        assert!(o.report.stretch_l2 <= UvParams::default().max_stretch, "{:?}", o.report);
        assert!(o.report.utilisation > 0.2, "{:?}", o.report);
    }
}

#[test]
fn uv1_unwelded_input_is_unwrapped_as_one_surface() {
    // every face with its own three vertices (a glTF split at old seams): positions weld exactly
    let c = primitives::icosphere(1.0, 2);
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    for t in &c.triangles {
        let b = pos.len() as u32;
        for &v in t {
            pos.push(c.positions[v as usize]);
        }
        tris.push([b, b + 1, b + 2]);
    }
    let m = TriMesh::new(pos, tris);
    let o = unwrap(&m, &UvParams::default()).unwrap();
    assert_guarantees(&m, &o);
    assert!(o.report.charts < m.n_faces() / 4, "{:?}", o.report);
}

#[test]
fn uv1_messy_input_degenerate_nonmanifold_flipped() {
    let mut m = primitives::grid(6);
    let n = m.positions.len() as u32;
    m.positions.push([0.5, 0.5, 1.0]);
    // a fin on an inner edge (non-manifold), a degenerate face, a repeated-index face, a flipped face
    let e = m.triangles[10];
    m.triangles.push([e[0], e[1], n]);
    m.triangles.push([e[0], e[0], e[1]]);
    m.positions.push([0.25, 0.25, 0.0]);
    m.positions.push([0.5, 0.5, 0.0]);
    m.positions.push([0.75, 0.75, 0.0]);
    m.triangles.push([n + 1, n + 2, n + 3]);
    let f = m.triangles[20];
    m.triangles[20] = [f[0], f[2], f[1]];
    let o = unwrap(&m, &UvParams::default()).unwrap();
    assert_guarantees(&m, &o);
}

#[test]
fn uv1_deterministic_across_thread_counts() {
    let m = torus(48, 20);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| unwrap(&m, &UvParams::default()).unwrap())
    };
    let (a, b, c) = (run(1), run(8), run(16));
    let bits = |o: &UvOut| o.uv.iter().map(|q| [q[0].to_bits(), q[1].to_bits()]).collect::<Vec<_>>();
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(bits(&a), bits(&c));
    assert_eq!(a.chart_of_face, c.chart_of_face);
}

#[test]
fn uv1_max_charts_and_params() {
    let m = primitives::icosphere(1.0, 3);
    let few = unwrap(&m, &UvParams { max_charts: 4, max_stretch: 2.0, ..Default::default() }).unwrap();
    assert_guarantees(&m, &few);
    let many = unwrap(&m, &UvParams::default()).unwrap();
    assert!(few.report.charts <= many.report.charts);
    assert!(UvParams { texture_size: 8, ..Default::default() }.validate().is_err());
    assert!(UvParams { max_stretch: 0.5, ..Default::default() }.validate().is_err());
    assert!(UvParams { margin_px: 100, ..Default::default() }.validate().is_err());
    // texture size + margin: the bigger the margin, the fewer texels per unit
    let m0 = unwrap(&m, &UvParams { margin_px: 0, ..Default::default() }).unwrap();
    let m8 = unwrap(&m, &UvParams { margin_px: 8, ..Default::default() }).unwrap();
    assert_guarantees(&m, &m0);
    assert_guarantees(&m, &m8);
    assert!(m8.report.texels_per_unit < m0.report.texels_per_unit);
}

#[test]
fn uv1_margin_between_charts_in_texels() {
    let m = cylinder(24, 4);
    let p = UvParams { texture_size: 256, margin_px: 3, ..Default::default() };
    let o = unwrap(&m, &p).unwrap();
    assert_guarantees(&m, &o);
    // closest pair of corners from different charts, in texels: >= margin - 1 (bitmap cells are conservative)
    let n = m.n_faces();
    let mut best = f64::INFINITY;
    for f in 0..n {
        for g in 0..n {
            if o.chart_of_face[f] == o.chart_of_face[g] {
                continue;
            }
            for a in 0..3 {
                for b in 0..3 {
                    let (p, q) = (o.uv[3 * f + a], o.uv[3 * g + b]);
                    let d = ((p[0] - q[0]) as f64).hypot((p[1] - q[1]) as f64) * 256.0;
                    best = best.min(d);
                }
            }
        }
    }
    assert!(best >= 2.0, "closest corners of two charts {best} texels");
}

#[test]
fn uv1_overlap_predicate() {
    let a = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let touching = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let crossing = [[0.2, 0.2], [1.2, 0.2], [0.2, 1.2]];
    assert!(check::overlaps(&[a, touching], 1e-9).is_empty());
    assert_eq!(check::overlaps(&[a, crossing], 1e-9), vec![0, 1]);
    let flipped = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]];
    assert_eq!(check::flipped(&[a, flipped], 1e-12), vec![1]);
}

#[test]
fn uv1_disk_test() {
    let m = primitives::cube();
    let t = Topo::build(&m);
    let mut inset = vec![false; m.n_faces()];
    let all: Vec<u32> = (0..m.n_faces() as u32).collect();
    assert!(!charts::is_disk(&t, &all, &mut inset), "closed cube is not a disk");
    assert!(charts::is_disk(&t, &all[..2], &mut inset) || charts::components(&t, &all[..2], &mut [NONE; 12]).len() > 1);
    let tor = torus(12, 6);
    let tt = Topo::build(&tor);
    let all: Vec<u32> = (0..tor.n_faces() as u32).collect();
    let disks = charts::make_disks(&tt, vec![all]);
    let mut inset = vec![false; tor.n_faces()];
    assert!(disks.len() >= 2 && disks.iter().all(|d| d.len() == 1 || charts::is_disk(&tt, d, &mut inset)));
}

/// FYM-F1 (DG2 section 7, a public lantern model: `flipped: 1` on a face of 1e-12 3D area, exit 0): a face of zero 3D
/// area has no orientation, so its UV sign is not a flip; a real flip still is.
#[test]
fn f1_flips_of_zero_area_3d_faces_are_not_counted() {
    let a = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let flipped = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]];
    assert_eq!(check::flipped_oriented(&[a, flipped, flipped], 1e-12, &[false, true, false]), vec![2]);
    // a planar square whose diagonal A-C carries a vertex M: the face (A, M, C) has zero 3D area
    let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]];
    let (a_, b, c, d, m_) = (0u32, 1, 2, 3, 4);
    let m = TriMesh::new(pos, vec![[a_, b, m_], [m_, b, c], [a_, m_, c], [a_, c, d]]);
    let o = unwrap(&m, &UvParams::default()).unwrap();
    assert_eq!(o.report.degenerate_faces, 1, "{:?}", o.report);
    assert_eq!((o.report.flipped, o.report.overlapping, o.report.out_of_bounds), (0, 0, 0), "{:?}", o.report);
}
