//! FYM-C2 (C1 leftover d): `fymesher decimate` of the closed 4.9 M `clean close: outer` result to 200k ended with 1
//! non-manifold edge (exit 3). Cause: two DISTINCT vertices at one position (the input has 190 such groups); a collapse
//! whose two ends neighbour them gave the merged vertex two edges that the watertight check's position weld makes one
//! edge with four faces. The index link condition cannot see it; decimate now also refuses it in position space.
//!
//! Fixture: icosphere(1, subdiv); u = vertex 0 and w = the first vertex 3 hops away (BFS, neighbours in index order),
//! path u - a - b - w; u and w moved to their midpoint (coincident, distinct indices: the input stays watertight); b
//! moved next to a so the a-b collapse is the cheapest.

use std::collections::BTreeSet;

use fymesher_core::decimate::{decimate, try_decimate_owned, DecimateParams};
use fymesher_core::primitives::icosphere;
use fymesher_core::watertight::topo_summary;
use fymesher_core::TriMesh;

fn pinched(subdiv: u32) -> TriMesh {
    let s = icosphere(1.0, subdiv);
    let n = s.positions.len();
    let mut nb: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
    for t in &s.triangles {
        for k in 0..3 {
            let (x, y) = (t[k], t[(k + 1) % 3]);
            nb[x as usize].insert(y);
            nb[y as usize].insert(x);
        }
    }
    let (mut dist, mut par) = (vec![usize::MAX; n], vec![u32::MAX; n]);
    dist[0] = 0;
    let mut q = vec![0u32];
    let mut i = 0;
    while i < q.len() {
        let x = q[i];
        i += 1;
        for &y in &nb[x as usize] {
            if dist[y as usize] == usize::MAX {
                dist[y as usize] = dist[x as usize] + 1;
                par[y as usize] = x;
                q.push(y);
            }
        }
    }
    let w = (0..n).find(|&v| dist[v] == 3).unwrap();
    let b = par[w] as usize;
    let a = par[b] as usize;
    let mut p = s.positions.clone();
    let m = [0, 1, 2].map(|k| (p[0][k] + p[w][k]) / 2.0);
    p[0] = m;
    p[w] = m;
    p[b] = [0, 1, 2].map(|k| p[a][k] * 0.999 + p[b][k] * 0.001);
    TriMesh::new(p, s.triangles.clone())
}

#[test]
fn c2_decimate_keeps_coincident_vertices_from_making_a_nonmanifold_edge() {
    for subdiv in [2, 3] {
        let m = pinched(subdiv);
        assert!(topo_summary(&m).watertight, "fixture must be watertight (subdiv {subdiv})");
        let n = m.n_faces();
        for target in [n - 2, n / 2] {
            let (out, _) = decimate(&m, &DecimateParams { target_faces: target, ..Default::default() });
            let w = topo_summary(&out);
            assert!(w.watertight, "subdiv {subdiv} target {target}: {w:?}");
        }
    }
}

#[test]
fn c2_decimate_without_coincident_vertices_is_unchanged_by_the_check() {
    // no two vertices share a position: the position-space check is off (same faces as before: plain icosphere)
    let m = icosphere(1.0, 3);
    let (out, st) = decimate(&m, &DecimateParams { target_faces: 300, ..Default::default() });
    assert!(topo_summary(&out).watertight);
    assert!(out.n_faces() <= 300, "{st:?}");
}

#[test]
fn c2_decimate_open_input_with_coincident_vertices_keeps_the_plain_link_condition() {
    // the same pinched sphere with one face removed (open: the rule does not apply): the position-space check is off,
    // so the result equals the run without the coincidence (u and w apart again only in index space: same faces)
    let mut m = pinched(2);
    m.triangles.remove(0);
    assert!(!topo_summary(&m).watertight);
    let n = m.n_faces();
    let (out, _) = decimate(&m, &DecimateParams { target_faces: n - 2, ..Default::default() });
    // plain link condition: the cheap a-b collapse is taken, so the position weld sees the coincident edge pair (the
    // open input is outside the watertight rule; its bytes stay what they were before FYM-C2)
    assert!(topo_summary(&out).nonmanifold_edges >= 1, "{:?}", topo_summary(&out));
}

/// Closed outward-oriented axis-aligned box `[lo..hi]` subdivided into an `n x n x n` grid per face.
fn subdiv_box(lo: [f64; 3], hi: [f64; 3], n: usize) -> TriMesh {
    use std::collections::HashMap;
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut vid: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let mut get = |ix: usize, iy: usize, iz: usize, pos: &mut Vec<[f64; 3]>| -> u32 {
        *vid.entry((ix, iy, iz)).or_insert_with(|| {
            let fx = ix as f64 / n as f64;
            let fy = iy as f64 / n as f64;
            let fz = iz as f64 / n as f64;
            let id = pos.len() as u32;
            pos.push([
                lo[0] + (hi[0] - lo[0]) * fx,
                lo[1] + (hi[1] - lo[1]) * fy,
                lo[2] + (hi[2] - lo[2]) * fz,
            ]);
            id
        })
    };
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            // z = 0 (-Z) and z = n (+Z)
            let (a, b, c, d) = (get(i, j, 0, &mut pos), get(i + 1, j, 0, &mut pos), get(i + 1, j + 1, 0, &mut pos), get(i, j + 1, 0, &mut pos));
            tris.extend([[a, c, b], [a, d, c]]);
            let (a, b, c, d) = (get(i, j, n, &mut pos), get(i + 1, j, n, &mut pos), get(i + 1, j + 1, n, &mut pos), get(i, j + 1, n, &mut pos));
            tris.extend([[a, b, c], [a, c, d]]);
            // y = 0 (-Y) and y = n (+Y)
            let (a, b, c, d) = (get(i, 0, j, &mut pos), get(i + 1, 0, j, &mut pos), get(i + 1, 0, j + 1, &mut pos), get(i, 0, j + 1, &mut pos));
            tris.extend([[a, b, c], [a, c, d]]);
            let (a, b, c, d) = (get(i, n, j, &mut pos), get(i + 1, n, j, &mut pos), get(i + 1, n, j + 1, &mut pos), get(i, n, j + 1, &mut pos));
            tris.extend([[a, c, b], [a, d, c]]);
            // x = 0 (-X) and x = n (+X)
            let (a, b, c, d) = (get(0, i, j, &mut pos), get(0, i + 1, j, &mut pos), get(0, i + 1, j + 1, &mut pos), get(0, i, j + 1, &mut pos));
            tris.extend([[a, c, b], [a, d, c]]);
            let (a, b, c, d) = (get(n, i, j, &mut pos), get(n, i + 1, j, &mut pos), get(n, i + 1, j + 1, &mut pos), get(n, i, j + 1, &mut pos));
            tris.extend([[a, b, c], [a, c, d]]);
        }
    }
    TriMesh::new(pos, tris)
}

fn concat_disjoint(a: &TriMesh, b: &TriMesh) -> TriMesh {
    let mut pos = a.positions.clone();
    let off = pos.len() as u32;
    pos.extend_from_slice(&b.positions);
    let mut tris = a.triangles.clone();
    tris.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    TriMesh::new(pos, tris)
}

#[test]
fn c2v_decimate_two_cubes_touching_along_edge_stays_watertight() {
    // FYM-C2v Defect D1: cube A (`4x4x4` subdivided, intermediate vertices along `(1,0,0)..(1,0,1)`) and cube B
    // (`1x1x1` unsubdivided, single edge `(1,0,0)..(1,0,1)` on distinct vertex indices) are watertight (`0` shared
    // edges initially, `2` pinch-split endpoint pairs). Collapsing cube A's subdivided edge onto `(1,0,0)` or `(1,0,1)`
    // merges cube A's edge onto cube B's existing edge in f32 space unless `PosLink` checks existing live vertices at
    // `f32_key(np)` (Condition II).
    let a = subdiv_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 4);
    let b = subdiv_box([1.0, -1.0, 0.0], [2.0, 0.0, 1.0], 1);
    let m = concat_disjoint(&a, &b);
    assert!(topo_summary(&m).watertight, "{:?}", topo_summary(&m));
    for target in [120, 48, 24, 16, 12, 8, 4] {
        let (out, st) = decimate(&m, &DecimateParams { target_faces: target, ..Default::default() });
        let w = topo_summary(&out);
        assert!(w.watertight, "two cubes edge target {target}: {w:?} ({st:?})");
        assert!(out.n_faces() <= target, "target {target} stalled at {}: {st:?}", out.n_faces());
    }
}

#[test]
fn c2v_decimate_f32_coincident_seam_stays_watertight_to_floor() {
    // FYM-C2v Defect D2: a closed UV-split sphere whose equator seam vertices differ by 1 f64 ULP while sharing bit-
    // identical f32 coordinates (`watertight::topo_summary` is true, while exact f64 `weld(0.0)` leaves index-space
    // boundary loops). Decimation must not tear one side of the seam open and must simplify freely to the floor.
    let n_lat = 16usize;
    let n_lon = 24usize;
    let half = n_lat / 2;
    let mut pos: Vec<[f64; 3]> = vec![[0.0, 0.0, 1.0]];
    let mut up_rings: Vec<Vec<u32>> = Vec::new();
    for ilat in 1..=half {
        let th = std::f64::consts::PI * ilat as f64 / n_lat as f64;
        let mut ring = Vec::with_capacity(n_lon);
        for ilon in 0..n_lon {
            let ph = std::f64::consts::TAU * ilon as f64 / n_lon as f64;
            let p = [(th.sin() * ph.cos()) as f32 as f64, (th.sin() * ph.sin()) as f32 as f64, th.cos() as f32 as f64];
            ring.push(pos.len() as u32);
            pos.push(p);
        }
        up_rings.push(ring);
    }
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for ilon in 0..n_lon {
        let jn = (ilon + 1) % n_lon;
        tris.push([0, up_rings[0][ilon], up_rings[0][jn]]);
    }
    for pair in up_rings.windows(2) {
        for ilon in 0..n_lon {
            let jn = (ilon + 1) % n_lon;
            let (a, b, c, d) = (pair[0][ilon], pair[0][jn], pair[1][jn], pair[1][ilon]);
            tris.extend([[a, d, c], [a, c, b]]);
        }
    }
    let mut lo_rings: Vec<Vec<u32>> = Vec::new();
    for ilat in half..n_lat {
        let th = std::f64::consts::PI * ilat as f64 / n_lat as f64;
        let mut ring = Vec::with_capacity(n_lon);
        for ilon in 0..n_lon {
            let ph = std::f64::consts::TAU * ilon as f64 / n_lon as f64;
            let mut p = [(th.sin() * ph.cos()) as f32 as f64, (th.sin() * ph.sin()) as f32 as f64, th.cos() as f32 as f64];
            if ilat == half {
                let k = (0..3).max_by(|&i, &j| p[i].abs().total_cmp(&p[j].abs())).unwrap();
                let orig_f32 = (p[k] as f32).to_bits();
                p[k] = f64::from_bits(p[k].to_bits() - 1);
                assert_eq!((p[k] as f32).to_bits(), orig_f32);
            }
            ring.push(pos.len() as u32);
            pos.push(p);
        }
        lo_rings.push(ring);
    }
    let south = pos.len() as u32;
    pos.push([0.0, 0.0, -1.0]);
    for pair in lo_rings.windows(2) {
        for ilon in 0..n_lon {
            let jn = (ilon + 1) % n_lon;
            let (a, b, c, d) = (pair[0][ilon], pair[0][jn], pair[1][jn], pair[1][ilon]);
            tris.extend([[a, d, c], [a, c, b]]);
        }
    }
    for ilon in 0..n_lon {
        let jn = (ilon + 1) % n_lon;
        tris.push([lo_rings.last().unwrap()[ilon], south, lo_rings.last().unwrap()[jn]]);
    }
    let mut m = TriMesh::new(pos, tris);
    m.weld(0.0);
    assert!(topo_summary(&m).watertight, "{:?}", topo_summary(&m));
    for target in [400, 120, 40, 12, 4] {
        let (out, st) = decimate(&m, &DecimateParams { target_faces: target, ..Default::default() });
        let w = topo_summary(&out);
        assert!(w.watertight, "f32 seam sphere target {target}: {w:?} ({st:?})");
        assert!(out.n_faces() <= target, "target {target} stalled at {}: {st:?}", out.n_faces());
    }
}

#[test]
fn c2v_decimate_coincident_deterministic_across_1_4_16_threads() {
    let a = subdiv_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 4);
    let b = subdiv_box([1.0, -1.0, 0.0], [2.0, 0.0, 1.0], 1);
    let cubes = concat_disjoint(&a, &b);
    let sphere = pinched(3);
    for (m, target) in [(&cubes, 24usize), (&sphere, 200usize)] {
        let run_n = |n: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
            pool.install(|| decimate(m, &DecimateParams { target_faces: target, ..Default::default() }).0)
        };
        let r1 = run_n(1);
        let r4 = run_n(4);
        let r16 = run_n(16);
        let bits = |x: &TriMesh| x.positions.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>();
        assert_eq!(r1.triangles, r4.triangles);
        assert_eq!(r1.triangles, r16.triangles);
        assert_eq!(bits(&r1), bits(&r4));
        assert_eq!(bits(&r1), bits(&r16));
    }
}

#[test]
fn d3v_c2_owned_flat_dense_coincident_stays_watertight_and_avoids_fans() {
    // FYM-D3v + FYM-C2v combination test: >= 20,000-face flat-heavy touching boxes (`42x42x42` = 21,168 faces + `4x4x4`
    // = 192 faces = 21,360 faces, sharing coincident vertices along an edge) decimated via `try_decimate_owned` with
    // `zero_ties_by_length: true` (the exact path of `fymesher decimate` / `decimate.qem`). Both D3's shortest-first
    // zero-cost heap (bounded valence, zero-cost pops active) and C2v's `PosLink` watertightness guard must hold.
    let a = subdiv_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 42);
    let b = subdiv_box([1.0, -1.0, 0.0], [2.0, 0.0, 1.0], 4);
    let m = concat_disjoint(&a, &b);
    assert!(m.n_faces() >= 20_000, "faces={}", m.n_faces());
    assert!(topo_summary(&m).watertight, "{:?}", topo_summary(&m));
    for target in [400, 64, 24] {
        let (out, st, det) = try_decimate_owned(
            m.clone(),
            &DecimateParams { target_faces: target, zero_ties_by_length: true, ..Default::default() },
        )
        .expect("decimate owned");
        let w = topo_summary(&out);
        assert!(w.watertight, "owned flat+coincident target {target}: {w:?} ({st:?})");
        assert_eq!(st.faces_in, m.n_faces());
        assert!(out.n_faces() <= target, "target {target} stalled at {}: {st:?}", out.n_faces());
        assert!(det.loop_counts.zero_cost_pops > 0, "expected zero-cost pops on flat 21k box");
        assert!(det.loop_counts.max_valence < 80, "giant fan valence {}", det.loop_counts.max_valence);
    }
}
