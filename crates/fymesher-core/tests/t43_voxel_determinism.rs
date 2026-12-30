//! FYM-T43 (A2-2): the voxel path collects with unindexed `flat_map_iter(..).collect()` (voxel/extract.rs, voxel/sdf.rs).
//! rayon's documentation does not promise an order for that collect (its implementation keeps the source order). This
//! test pins the property the code relies on: the same bytes with 1 thread and with 8 threads, three runs each.
use fymesher_core::primitives::icosphere;
use fymesher_core::{voxel_remesh, Resolution, TriMesh, VoxelParams};

fn union(a: &TriMesh, b: &TriMesh) -> TriMesh {
    let off = a.positions.len() as u32;
    let mut p = a.positions.clone();
    p.extend_from_slice(&b.positions);
    let mut t = a.triangles.clone();
    t.extend(b.triangles.iter().map(|x| x.map(|v| v + off)));
    TriMesh::new(p, t)
}

fn moved(m: &TriMesh, s: f64, off: [f64; 3]) -> TriMesh {
    TriMesh::new(m.positions.iter().map(|p| [p[0] * s + off[0], p[1] * s + off[1], p[2] * s + off[2]]).collect(), m.triangles.clone())
}

fn bits(m: &TriMesh) -> (Vec<[u64; 3]>, Vec<[u32; 3]>) {
    (m.positions.iter().map(|p| p.map(f64::to_bits)).collect(), m.triangles.clone())
}

fn bbox(m: &TriMesh) -> ([f64; 3], [f64; 3]) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &m.positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

fn closed_components(m: &TriMesh) -> Vec<(f64, [f64; 3], bool)> {
    let mut parent: Vec<usize> = (0..m.n_verts()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for t in &m.triangles {
        for k in 1..3 {
            let (a, b) = (find(&mut parent, t[0] as usize), find(&mut parent, t[k] as usize));
            parent[a] = b;
        }
    }
    let mut comps: std::collections::BTreeMap<usize, Vec<[u32; 3]>> = Default::default();
    for &t in &m.triangles {
        comps.entry(find(&mut parent, t[0] as usize)).or_default().push(t);
    }
    comps
        .into_values()
        .map(|tris| {
            let sub = TriMesh::new(m.positions.clone(), tris);
            let w = fymesher_core::watertight::topo_summary(&sub);
            let mut vol = 0.0;
            let mut area = 0.0;
            let mut c = [0.0; 3];
            for t in &sub.triangles {
                let [a, b, d] = t.map(|v| sub.positions[v as usize]);
                let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let v = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
                let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                let ta = 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                area += ta;
                vol += (a[0] * (b[1] * d[2] - b[2] * d[1]) + a[1] * (b[2] * d[0] - b[0] * d[2]) + a[2] * (b[0] * d[1] - b[1] * d[0])) / 6.0;
                for k in 0..3 {
                    c[k] += ta * (a[k] + b[k] + d[k]) / 3.0;
                }
            }
            (vol, c.map(|x| x / area.max(1e-300)), w.watertight)
        })
        .collect()
}

#[test]
fn voxel_remesh_is_byte_identical_for_1_and_8_threads_on_two_models() {
    let ball = icosphere(1.0, 3);
    let small = moved(&icosphere(1.0, 2), 0.4, [1.6, 0.2, 0.0]);
    let models = [
        ("ball", ball.clone(), vec![bbox(&ball)]),
        ("ball_and_small_ball", union(&ball, &small), vec![bbox(&ball), bbox(&small)]),
    ];
    for (name, m, boxes) in &models {
        for (res, label) in [(Resolution::Faces(6000), "faces"), (Resolution::Cell(0.05), "cell")] {
            let p = VoxelParams { resolution: res, ..Default::default() };
            let run = |n: usize| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
                pool.install(|| voxel_remesh(m, &p).unwrap().0)
            };
            let one_mesh = run(1);
            let one = bits(&one_mesh);
            assert!(one.1.len() > 1000, "{name}/{label}: the case must be big enough to split work ({})", one.1.len());
            let comps = closed_components(&one_mesh);
            assert_eq!(comps.len(), boxes.len(), "{name}/{label}: expected {} components, got {comps:?}", boxes.len());
            for (vol, _cen, wt) in &comps {
                assert!(*wt, "{name}/{label}: component not watertight: {comps:?}");
                assert!(vol.is_finite() && *vol > 0.0, "{name}/{label}: component not outward (vol={vol})");
            }
            for (lo, hi) in boxes {
                assert!(
                    comps.iter().any(|(_, cen, _)| (0..3).all(|k| cen[k] >= lo[k] && cen[k] <= hi[k])),
                    "{name}/{label}: no component centroid in box [{lo:?}, {hi:?}], got {comps:?}"
                );
            }
            for r in 0..3 {
                assert!(bits(&run(8)) == one, "{name}/{label}: 8 threads, run {r}, differs from 1 thread");
            }
        }
    }
}
