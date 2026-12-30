//! FYM-FIX226: FYM-GM4 edited code that DEFAULT calls run (`clean`'s edge visit order, `face_visibility`'s delegation,
//! `skin::outer_skin`'s parallel sums, boxes and edge-face tests). The hashes below were recorded from the code BEFORE
//! FYM-GM4 (main cf8e7968): the default outputs must stay the same bytes, at 1 and at 8 threads. The meshes are large
//! enough to take the parallel branches (more than 4096 faces for the pair tests, more than 65536 for winding / box).
//!
//! Platform note: as for `fymesher-cli/tests/legacy_golden.rs`, the hashes are for x86_64 Linux with the pinned
//! toolchain and Cargo.lock.

use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::primitives::icosphere;
use fymesher_core::skin::{outer_skin, SkinParams};
use fymesher_core::visibility::{face_visibility, VisParams};
use fymesher_core::TriMesh;

fn fnv(h: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

fn mesh_hash(m: &TriMesh) -> u64 {
    let mut h = 0xcbf29ce484222325;
    for x in m.positions.iter().flatten() {
        h = fnv(h, &x.to_bits().to_le_bytes());
    }
    for i in m.triangles.iter().flatten() {
        h = fnv(h, &i.to_le_bytes());
    }
    h
}

fn text_hash(s: &str) -> u64 {
    fnv(0xcbf29ce484222325, s.as_bytes())
}

fn append(a: &mut TriMesh, mut b: TriMesh, at: [f64; 3]) {
    let off = a.positions.len() as u32;
    for p in &mut b.positions {
        for k in 0..3 {
            p[k] += at[k];
        }
    }
    a.positions.extend(b.positions);
    a.triangles.extend(b.triangles.iter().map(|t| t.map(|v| v + off)));
}

/// The closed, self-crossing figure-eight tube of `c3_one_skin.rs`: its pairwise union with the sphere fails on every
/// attempt.
fn lemniscate_tube(c: [f64; 3], a: f64, r: f64, nu: usize, nv: usize) -> TriMesh {
    let mut pos = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        let t = i as f64 / nu as f64 * std::f64::consts::TAU + 0.0137;
        let g = [a * t.sin() + 0.03 * a * (2.0 * t + 0.4).sin(), a * t.sin() * t.cos() + 0.05 * a * (t + 0.3).cos()];
        let d = [a * t.cos() + 0.06 * a * (2.0 * t + 0.4).cos(), a * (2.0 * t).cos() - 0.05 * a * (t + 0.3).sin()];
        let ld = (d[0] * d[0] + d[1] * d[1]).sqrt();
        let nn = [-d[1] / ld, d[0] / ld];
        for j in 0..nv {
            let v = j as f64 / nv as f64 * std::f64::consts::TAU + 0.0211;
            let l = [g[0] + r * v.cos() * nn[0], g[1] + r * v.cos() * nn[1], 0.03 * a * (t + 1.1).sin() + r * v.sin()];
            pos.push([c[0] + l[0], c[1] + l[2], c[2] + l[1]]);
        }
    }
    let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
    let mut tris = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let (p, q, s, u) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
            tris.push([p, q, s]);
            tris.push([p, s, u]);
        }
    }
    let six_volume: f64 = tris
        .iter()
        .map(|t: &[u32; 3]| {
            let [a, b, c] = t.map(|v| pos[v as usize]);
            a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
        })
        .sum();
    if six_volume < 0.0 {
        for t in &mut tris {
            t.swap(1, 2);
        }
    }
    TriMesh::new(pos, tris)
}

/// `paths` = (merged, buried_dropped, failed_pairs) at least: the fixture still reaches the code it is here for.
fn skin_hash(m: &TriMesh, paths: (usize, usize, usize)) -> u64 {
    let (out, faces, rep) = outer_skin(m, &SkinParams::default()).unwrap();
    assert!(rep.merged >= paths.0 && rep.buried_dropped >= paths.1 && rep.failed_pairs >= paths.2, "{rep:?}");
    let mut h = fnv(mesh_hash(&out), serde_json::to_string(&rep).unwrap().as_bytes());
    for f in &faces {
        h = fnv(h, format!("{} {:?};", f.src, f.bary).as_bytes());
    }
    h
}

/// Two overlapping spheres of 81 920 faces: the cut path.
fn crossing() -> TriMesh {
    let mut m = icosphere(1.0, 6);
    append(&mut m, icosphere(0.9, 6), [1.1, 0.013, 0.007]);
    m
}

/// A buried sphere (winding and box of the 81 920-face solid) and a flap whose union fails and is asked for again.
fn buried_and_failing() -> TriMesh {
    let mut m = icosphere(1.0, 6);
    append(&mut m, icosphere(0.3, 3), [0.05, -0.02, 0.01]);
    append(&mut m, lemniscate_tube([0.003, 0.002, 1.0], 0.06, 0.006, 97, 13), [0.0; 3]);
    m
}

/// A sphere with a hole, flipped faces, a fin on one edge (non-manifold) and a hidden inner sphere.
fn dirty() -> TriMesh {
    let mut m = icosphere(1.0, 5);
    for f in (0..m.triangles.len()).step_by(97) {
        m.triangles[f].swap(1, 2);
    }
    m.triangles.drain(5000..5012);
    let [a, b, _] = m.triangles[100];
    let apex = m.positions.len() as u32;
    let p = m.positions[a as usize];
    m.positions.push([1.2 * p[0], 1.2 * p[1], 1.2 * p[2]]);
    m.triangles.push([a, b, apex]);
    append(&mut m, icosphere(0.5, 4), [0.0; 3]);
    m
}

#[test]
fn gm4_default_outputs_are_the_pre_gm4_bytes_at_1_and_8_threads() {
    for threads in [1usize, 8] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let got = pool.install(|| {
            let d = dirty();
            let vis = face_visibility(&d, &VisParams::default()).unwrap();
            let (cleaned, _) = clean(&d, &CleanParams::default(), &|_| {});
            [
                ("skin_crossing", skin_hash(&crossing(), (1, 0, 0))),
                ("skin_buried_and_failing", skin_hash(&buried_and_failing(), (0, 1, 1))),
                ("visibility", text_hash(&format!("{vis:?}"))),
                ("clean", mesh_hash(&cleaned)),
            ]
        });
        let want: [(&str, u64); 4] = [
            ("skin_crossing", 0xe8a6c67903277da7),
            ("skin_buried_and_failing", 0x15ddbc3375268df1),
            ("visibility", 0xea37aa7f1d918bc8),
            ("clean", 0xf11961d40cf7c66b),
        ];
        assert_eq!(got, want, "threads = {threads}: {got:#018x?}");
    }
}
