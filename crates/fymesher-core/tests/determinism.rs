//! FYM-T3: determinism of the M1 pipeline (clean, features, decimate, isotropic remesh).
//! Every stage runs twice in-process and under local rayon pools of 1 and 4 threads (same thing as
//! RAYON_NUM_THREADS=1 vs 4: all stage code uses the ambient pool); outputs are hashed after writing OBJ + GLB.
use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::decimate::{decimate, DecimateParams};
use fymesher_core::features::{detect_features, feature_length, detect_features_voting, FeatureSet, VertexKind, VotingParams};
use fymesher_core::io::{save_glb, save_obj};
use fymesher_core::primitives::icosphere;
use fymesher_core::remesh::isotropic::FeatureMode;
use fymesher_core::{remesh_isotropic, IsotropicParams, TriMesh};

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// NOTE: the OBJ bytes (full f64 text) MUST stay in this digest. GLB stores f32 and rounds away last-bit f64
/// drift (a thread-order reduction mutation left the GLB hash identical while OBJ went RED). Never drop OBJ.
fn mesh_hash(m: &TriMesh, tag: &str) -> (u64, u64) {
    let dir = std::env::temp_dir().join(format!("fym_det_{}_{}", std::process::id(), tag));
    std::fs::create_dir_all(&dir).unwrap();
    let (o, g) = (dir.join("m.obj"), dir.join("m.glb"));
    save_obj(&o, m).unwrap();
    save_glb(&g, m).unwrap();
    let r = (fnv(&std::fs::read(&o).unwrap()), fnv(&std::fs::read(&g).unwrap()));
    let _ = std::fs::remove_dir_all(&dir);
    r
}

/// Bit pattern of the feature length (the `features` CLI prints it): a float sum is order-sensitive, so this
/// catches summation over hash-container order.
fn feat_len_bits(m: &TriMesh, fs: &FeatureSet) -> u64 {
    feature_length(m, fs).to_bits()
}

fn feat_hash(fs: &FeatureSet) -> u64 {
    let mut e: Vec<(u32, u32)> = fs.edges.iter().copied().collect();
    e.sort_unstable();
    let mut b = Vec::new();
    for (x, y) in e {
        b.extend_from_slice(&x.to_le_bytes());
        b.extend_from_slice(&y.to_le_bytes());
    }
    // kinds are an ordered Vec (per-vertex classification): part of the output
    for k in &fs.kinds {
        b.push(match k {
            VertexKind::Smooth => 0,
            VertexKind::Feature => 1,
            VertexKind::Corner => 2,
        });
    }
    fnv(&b)
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }
}

fn sphere() -> TriMesh {
    icosphere(1.0, 3)
}

/// Icosphere pushed onto the surface of a cube: creases and corners, closed manifold.
fn creased_box() -> TriMesh {
    let mut m = icosphere(1.0, 3);
    for p in m.positions.iter_mut() {
        let mx = p.iter().map(|x| x.abs()).fold(0.0, f64::max);
        for x in p.iter_mut() {
            *x /= mx;
        }
    }
    m
}

/// Torus with seeded radial noise (2% of the tube radius).
fn noisy_torus() -> TriMesh {
    let (nu, nv) = (48usize, 24usize);
    let (big, small) = (1.0, 0.35);
    let mut rng = Lcg(42);
    let mut pos = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (u, v) = (i as f64 / nu as f64 * std::f64::consts::TAU, j as f64 / nv as f64 * std::f64::consts::TAU);
            let r = small * (1.0 + 0.04 * rng.next());
            pos.push([(big + r * v.cos()) * u.cos(), (big + r * v.cos()) * u.sin(), r * v.sin()]);
        }
    }
    let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
    let mut tri = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
            tri.push([a, b, c]);
            tri.push([a, c, d]);
        }
    }
    TriMesh::new(pos, tri)
}

/// Cube surface subdivided n x n per face, shared vertices: 12 sharp edges, 8 corners with exactly 3 feature edges.
fn grid_cube(n: usize) -> TriMesh {
    use std::collections::HashMap;
    let mut idx: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut tri = Vec::new();
    let mut vid = |c: (usize, usize, usize), pos: &mut Vec<[f64; 3]>| -> u32 {
        *idx.entry(c).or_insert_with(|| {
            pos.push([c.0 as f64 / n as f64 - 0.5, c.1 as f64 / n as f64 - 0.5, c.2 as f64 / n as f64 - 0.5]);
            (pos.len() - 1) as u32
        })
    };
    for axis in 0..3 {
        for side in [0usize, n] {
            for i in 0..n {
                for j in 0..n {
                    let at = |a: usize, b: usize| {
                        let mut c = [0usize; 3];
                        c[axis] = side;
                        c[(axis + 1) % 3] = a;
                        c[(axis + 2) % 3] = b;
                        (c[0], c[1], c[2])
                    };
                    let q = [vid(at(i, j), &mut pos), vid(at(i + 1, j), &mut pos), vid(at(i + 1, j + 1), &mut pos), vid(at(i, j + 1), &mut pos)];
                    if side == 0 {
                        tri.push([q[0], q[2], q[1]]);
                        tri.push([q[0], q[3], q[2]]);
                    } else {
                        tri.push([q[0], q[1], q[2]]);
                        tri.push([q[0], q[2], q[3]]);
                    }
                }
            }
        }
    }
    TriMesh::new(pos, tri)
}

fn inputs() -> Vec<(&'static str, TriMesh)> {
    vec![("sphere", sphere()), ("box", creased_box()), ("torus", noisy_torus()), ("gridcube", grid_cube(10))]
}

fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}

/// Run `stage` twice at 1 thread and twice at 4; all four digests must match.
fn check<T: PartialEq + std::fmt::Debug + Send>(name: &str, stage: impl Fn() -> T + Sync) {
    let a1 = in_pool(1, &stage);
    let a2 = in_pool(1, &stage);
    let b1 = in_pool(4, &stage);
    let b2 = in_pool(4, &stage);
    assert_eq!(a1, a2, "{name}: two runs, 1 thread, differ");
    assert_eq!(b1, b2, "{name}: two runs, 4 threads, differ");
    assert_eq!(a1, b1, "{name}: 1 thread vs 4 threads differ");
}

#[test]
fn clean_is_deterministic() {
    for (n, m) in inputs() {
        // real duplicate-vertex seams (every 5th triangle gets private copies of its 3 vertices, so weld_grid's
        // merge path runs) plus a stray triangle so clean has real work
        let mut m = m;
        let n_orig = m.positions.len();
        for t in (0..m.triangles.len()).step_by(5) {
            let tri = m.triangles[t];
            let mut nt = [0u32; 3];
            for k in 0..3 {
                m.positions.push(m.positions[tri[k] as usize]);
                nt[k] = (m.positions.len() - 1) as u32;
            }
            m.triangles[t] = nt;
        }
        assert!(m.positions.len() > n_orig + 100, "seams not added");
        let nv = m.positions.len() as u32;
        m.positions.extend([[5.0, 0.0, 0.0], [5.1, 0.0, 0.0], [5.0, 0.1, 0.0]]);
        m.triangles.push([nv, nv + 1, nv + 2]);
        check(&format!("clean/{n}"), || {
            let (o, rep) = clean(&m, &CleanParams::default(), &|_| {});
            // the duplicates must really have been merged (3 stray verts survive as their own component)
            assert_eq!(rep.welded_verts, n_orig + 3, "clean/{n}: weld did not merge the duplicate seams");
            (mesh_hash(&o, &format!("clean_{n}")), rep.tris_in)
        });
    }
}

#[test]
fn features_are_deterministic() {
    for (n, m) in inputs() {
        check(&format!("features-dihedral/{n}"), || {
            let fs = detect_features(&m, 30.0);
            (feat_hash(&fs), feat_len_bits(&m, &fs))
        });
        check(&format!("features-voting/{n}"), || {
            let fs = detect_features_voting(&m, &VotingParams::default(), None);
            (feat_hash(&fs), feat_len_bits(&m, &fs))
        });
    }
}

/// FYM-T13: `feature_length` summed a HashSet in random hash order. Every edge of a noisy mesh is a feature edge,
/// and each run gets a fresh FeatureSet (fresh RandomState), so differing summation order shows up as differing bits.
#[test]
fn feature_length_bits_do_not_depend_on_hash_order() {
    let m = noisy_torus();
    let edges = m.edges();
    assert!(edges.len() > 2000);
    let bits: Vec<u64> = (0..40)
        .map(|_| {
            let fs = FeatureSet { edges: edges.iter().copied().collect(), ..Default::default() };
            feat_len_bits(&m, &fs)
        })
        .collect();
    assert!(bits.iter().all(|&b| b == bits[0]), "feature_length differs run to run: {} distinct values", {
        let mut b = bits.clone();
        b.sort_unstable();
        b.dedup();
        b.len()
    });
}

fn signed_vol(m: &TriMesh) -> f64 {
    m.triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| m.positions[v as usize]);
            (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        })
        .sum()
}

#[test]
fn decimate_is_deterministic() {
    for (n, m) in inputs() {
        let p = DecimateParams { target_faces: m.n_faces() / 3, ..Default::default() };
        check(&format!("decimate/{n}"), || {
            let out = decimate(&m, &p).0;
            if n == "sphere" {
                assert!(out.n_faces() > 0 && out.n_faces() <= p.target_faces, "sphere faces {} vs {}", out.n_faces(), p.target_faces);
                assert_eq!(fymesher_core::topology_report(&out).euler, 2, "sphere euler");
            }
            mesh_hash(&out, &format!("dec_{n}"))
        });
    }
}

#[test]
fn remesh_is_deterministic() {
    for (n, m) in inputs() {
        let l = m.mean_edge_length() * 1.5;
        let p = IsotropicParams { target_edge: l, iterations: 4, ..Default::default() };
        check(&format!("remesh/{n}"), || {
            let out = remesh_isotropic(&m, &p, None).unwrap().0;
            if n == "sphere" {
                let r = out.mean_edge_length() / l;
                assert!((0.8..=1.2).contains(&r), "remesh sphere edge/target = {r}");
                assert_eq!(fymesher_core::topology_report(&out).boundary_edges, 0, "remesh sphere open edge");
            }
            mesh_hash(&out, &format!("rem_{n}"))
        });
        let pd = IsotropicParams { features: FeatureMode::Dihedral, ..p.clone() };
        check(&format!("remesh-dihedral/{n}"), || {
            let out = remesh_isotropic(&m, &pd, None).unwrap().0;
            if n == "sphere" {
                let r = out.mean_edge_length() / l;
                assert!((0.8..=1.2).contains(&r), "remesh-dihedral sphere edge/target = {r}");
                assert_eq!(fymesher_core::topology_report(&out).boundary_edges, 0, "remesh-dihedral sphere open edge");
            }
            mesh_hash(&out, &format!("remd_{n}"))
        });
    }
}

#[test]
fn full_chain_is_deterministic() {
    for (n, m) in inputs() {
        let v_in = signed_vol(&m);
        check(&format!("chain/{n}"), || {
            let (c, _) = clean(&m, &CleanParams::default(), &|_| {});
            let (d, _) = decimate(&c, &DecimateParams { target_faces: c.n_faces() / 2, ..Default::default() });
            let l = d.mean_edge_length();
            let (r, _) = remesh_isotropic(&d, &IsotropicParams { target_edge: l, iterations: 3, ..Default::default() }, None).unwrap();
            if n == "sphere" {
                assert!(d.n_faces() <= c.n_faces() / 2, "chain decimate {} vs {}", d.n_faces(), c.n_faces() / 2);
                assert_eq!(fymesher_core::topology_report(&r).euler, 2, "chain sphere euler");
                let vr = signed_vol(&r) / v_in;
                assert!((0.8..=1.2).contains(&vr), "chain sphere volume ratio {vr}");
            }
            mesh_hash(&r, &format!("chain_{n}"))
        });
    }
}

/// Guard against vacuous passes: the stages must actually do work on these inputs.
#[test]
fn stages_are_not_vacuous() {
    let b = creased_box();
    assert!(!detect_features(&b, 30.0).edges.is_empty());
    assert!(!detect_features_voting(&b, &VotingParams::default(), None).edges.is_empty());
    let s = sphere();
    let (d, _) = decimate(&s, &DecimateParams { target_faces: s.n_faces() / 3, ..Default::default() });
    assert!(d.n_faces() < s.n_faces() * 2 / 3);
    let p = IsotropicParams { target_edge: s.mean_edge_length() * 1.5, iterations: 4, ..Default::default() };
    let (r, _) = remesh_isotropic(&s, &p, None).unwrap();
    assert!(r.n_faces() != s.n_faces() && r.n_faces() > 100);
}

/// The gridcube must have real junction vertices (3 feature edges), else the features test is weaker.
#[test]
fn gridcube_has_three_edge_corners() {
    let c = grid_cube(10);
    let fs = detect_features(&c, 30.0);
    assert_eq!(fs.n_corners(), 8, "expected the 8 cube corners");
    let mut deg = vec![0usize; c.positions.len()];
    for &(a, b) in &fs.edges {
        deg[a as usize] += 1;
        deg[b as usize] += 1;
    }
    assert_eq!(deg.iter().filter(|&&d| d == 3).count(), 8);
}

/// G5: >= 1 M triangles (icosphere subdiv 8 = 1 310 720 tris), 1 vs 4 threads, one run each.
/// Run: cargo test -p fymesher-core --test determinism -- --ignored
#[test]
#[ignore]
fn large_1m_is_deterministic() {
    let m = icosphere(1.0, 8);
    assert!(m.n_faces() >= 1_000_000);
    let t0 = std::time::Instant::now();
    let run = |th: usize| {
        in_pool(th, || {
            let (c, _) = clean(&m, &CleanParams::default(), &|_| {});
            let hc = mesh_hash(&c, "large_clean");
            let hf = feat_hash(&detect_features(&m, 30.0));
            let (d, _) = decimate(&c, &DecimateParams { target_faces: c.n_faces() / 4, ..Default::default() });
            let hd = mesh_hash(&d, "large_dec");
            let l = d.mean_edge_length();
            let (r, _) = remesh_isotropic(&d, &IsotropicParams { target_edge: l, iterations: 2, ..Default::default() }, None).unwrap();
            (hc, hf, hd, mesh_hash(&r, "large_rem"))
        })
    };
    let a = run(1);
    eprintln!("1 thread done {:?}", t0.elapsed());
    let b = run(4);
    eprintln!("4 threads done {:?}", t0.elapsed());
    assert_eq!(a, b, "large: 1 thread vs 4 threads differ");
}
