//! FYM-G9v: property-style contract test for `HalfEdgeMesh` on 24 random closed + open manifold meshes:
//! (1) `twin(twin(h)) == h` (with consistent source/target reversal and distinct incident faces),
//! (2) `next` cycles have exact length 3 (with `prev` inverse and vertex continuity),
//! (3) vertex one-ring iteration (`outgoing(v)`) terminates and visits each incident face of `v` exactly once,
//!     and `valence(v)` / `is_boundary_vertex(v)` match brute-force topology oracles.
use fymesher_core::halfedge::{topology_report, HalfEdgeMesh, INVALID};
use fymesher_core::math::{add, scale};
use fymesher_core::primitives::{cube, grid, icosphere};
use fymesher_core::TriMesh;
use std::collections::{BTreeSet, HashMap, HashSet};

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn usize(&mut self, n: usize) -> usize {
        ((self.next_u64() >> 33) as usize) % n
    }
    fn f01(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn torus(nu: usize, nv: usize) -> TriMesh {
    let mut pos = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            let u = i as f64 / nu as f64 * std::f64::consts::TAU;
            let v = j as f64 / nv as f64 * std::f64::consts::TAU;
            pos.push([(2.0 + v.cos()) * u.cos(), (2.0 + v.cos()) * u.sin(), v.sin()]);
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

fn uedge(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

/// Apply random 1-to-3 face splits and manifold-preserving interior edge flips to diversify topology and valences.
fn randomize_topology(m: &mut TriMesh, rng: &mut Lcg, splits: usize, flips: usize) {
    for _ in 0..splits {
        let f = rng.usize(m.n_faces());
        let [a, b, c] = m.triangles[f];
        let mut p = scale(add(add(m.positions[a as usize], m.positions[b as usize]), m.positions[c as usize]), 1.0 / 3.0);
        for x in &mut p {
            *x += (rng.f01() - 0.5) * 0.05;
        }
        let d = m.positions.len() as u32;
        m.positions.push(p);
        m.triangles[f] = [a, b, d];
        m.triangles.push([b, c, d]);
        m.triangles.push([c, a, d]);
    }

    for _ in 0..flips {
        let mut dir: HashMap<(u32, u32), (usize, usize)> = HashMap::with_capacity(m.n_faces() * 3);
        let mut edges: HashSet<(u32, u32)> = HashSet::with_capacity(m.n_faces() * 2);
        let mut deg: Vec<usize> = vec![0; m.n_verts()];
        for (fi, t) in m.triangles.iter().enumerate() {
            for i in 0..3 {
                let (a, b) = (t[i], t[(i + 1) % 3]);
                dir.insert((a, b), (fi, i));
                if edges.insert(uedge(a, b)) {
                    deg[a as usize] += 1;
                    deg[b as usize] += 1;
                }
            }
        }
        let fi = rng.usize(m.n_faces());
        let i = rng.usize(3);
        let t1 = m.triangles[fi];
        let (a, b, c) = (t1[i], t1[(i + 1) % 3], t1[(i + 2) % 3]);
        let Some(&(fj, j)) = dir.get(&(b, a)) else { continue };
        if fj == fi {
            continue;
        }
        let d = m.triangles[fj][(j + 2) % 3];
        if c == d || edges.contains(&uedge(c, d)) || deg[a as usize] <= 3 || deg[b as usize] <= 3 {
            continue;
        }
        m.triangles[fi] = [c, a, d];
        m.triangles[fj] = [d, b, c];
    }
}

/// True when removing face `drop_f` keeps every touched vertex's remaining incident faces in a single edge-connected fan
/// (no pinch / non-manifold vertex created).
fn removal_preserves_manifold_vertices(tris: &[[u32; 3]], drop_f: usize) -> bool {
    let dropped = tris[drop_f];
    for &v in &dropped {
        let inc: Vec<usize> = tris
            .iter()
            .enumerate()
            .filter(|&(fi, t)| fi != drop_f && (t[0] == v || t[1] == v || t[2] == v))
            .map(|(fi, _)| fi)
            .collect();
        if inc.len() <= 1 {
            continue;
        }
        // Two incident faces at v share an edge incident to v iff they share another vertex besides v.
        let mut seen = vec![false; inc.len()];
        let mut stack = vec![0usize];
        seen[0] = true;
        let mut count = 1usize;
        while let Some(u) = stack.pop() {
            let tu = tris[inc[u]];
            for w in 0..inc.len() {
                if seen[w] {
                    continue;
                }
                let tw = tris[inc[w]];
                let shared_other = tu.iter().any(|&x| x != v && (tw[0] == x || tw[1] == x || tw[2] == x));
                if shared_other {
                    seen[w] = true;
                    count += 1;
                    stack.push(w);
                }
            }
        }
        if count != inc.len() {
            return false;
        }
    }
    true
}

/// Randomly shuffle vertex ids, face order, and per-face cyclic corner rotation so half-edge layout is non-canonical.
fn permute_mesh(m: &mut TriMesh, rng: &mut Lcg) {
    let nv = m.n_verts();
    let mut perm: Vec<u32> = (0..nv as u32).collect();
    for i in (1..nv).rev() {
        let j = rng.usize(i + 1);
        perm.swap(i, j);
    }
    let mut new_pos = vec![[0.0; 3]; nv];
    for (old, &new_id) in perm.iter().enumerate() {
        new_pos[new_id as usize] = m.positions[old];
    }
    m.positions = new_pos;
    for t in &mut m.triangles {
        let r = rng.usize(3);
        let mapped = [perm[t[0] as usize], perm[t[1] as usize], perm[t[2] as usize]];
        *t = [mapped[r], mapped[(r + 1) % 3], mapped[(r + 2) % 3]];
    }
    let nf = m.n_faces();
    for i in (1..nf).rev() {
        let j = rng.usize(i + 1);
        m.triangles.swap(i, j);
    }
}

fn verify_halfedge_contract(m: &TriMesh, label: &str, expect_closed: bool) {
    let r = topology_report(m);
    assert_eq!(
        (r.nonmanifold_edges, r.inconsistent_edges, r.degenerate_faces),
        (0, 0, 0),
        "{label}: generator produced non-manifold mesh: {r:?}"
    );
    if expect_closed {
        assert_eq!(r.boundary_edges, 0, "{label}: expected closed mesh");
    } else {
        assert!(r.boundary_edges > 0, "{label}: expected open mesh with boundary");
    }

    let he = HalfEdgeMesh::from_mesh(m).unwrap_or_else(|e| panic!("{label}: from_mesh failed: {e}"));
    let nh = 3 * m.n_faces();
    assert_eq!(he.he_vert.len(), nh, "{label}: he_vert length");
    assert_eq!(he.he_twin.len(), nh, "{label}: he_twin length");
    assert_eq!(he.vert_he.len(), m.n_verts(), "{label}: vert_he length");

    // 1. twin(twin(h)) == h and orientation reversal + boundary count agreement
    let mut boundary_hes = 0usize;
    for h in 0..nh as u32 {
        let t = he.he_twin[h as usize];
        if t == INVALID {
            boundary_hes += 1;
            assert!(he.is_boundary(h), "{label}: is_boundary mismatch at {h}");
        } else {
            assert!(!he.is_boundary(h), "{label}: interior he marked boundary at {h}");
            assert_ne!(t, h, "{label}: self-twin at {h}");
            assert_eq!(he.he_twin[t as usize], h, "{label}: twin(twin({h})) != {h}");
            assert_eq!(he.source(h), he.target(t), "{label}: source/target mismatch at {h}");
            assert_eq!(he.target(h), he.source(t), "{label}: target/source mismatch at {h}");
            assert_ne!(he.face(h), he.face(t), "{label}: twin in same face at {h}");
        }
    }
    assert_eq!(boundary_hes, r.boundary_edges, "{label}: boundary half-edge count");

    // 2. next cycles have exact length 3, prev is inverse, corners match face triangles
    for h in 0..nh as u32 {
        let h1 = he.next(h);
        let h2 = he.next(h1);
        let h3 = he.next(h2);
        assert_ne!(h1, h, "{label}: next cycle length 1 at {h}");
        assert_ne!(h2, h, "{label}: next cycle length 2 at {h}");
        assert_ne!(h2, h1, "{label}: degenerate next cycle at {h}");
        assert_eq!(h3, h, "{label}: next cycle length != 3 at {h}");
        assert_eq!(he.prev(h1), h, "{label}: prev(next({h})) != {h}");
        assert_eq!(he.prev(h2), h1, "{label}: prev inverse at {h1}");
        assert_eq!(he.prev(h), h2, "{label}: prev inverse at {h2}");
        let f = he.face(h);
        assert_eq!(he.face(h1), f, "{label}: next left face {f}");
        assert_eq!(he.face(h2), f, "{label}: next(next) left face {f}");
        assert_eq!(he.source(h1), he.target(h), "{label}: target(h) != source(next(h))");
        assert_eq!(he.source(h2), he.target(h1), "{label}: target(h1) != source(h2)");
        assert_eq!(he.source(h), he.target(h2), "{label}: target(h2) != source(h)");
    }

    // 3. Brute-force vertex one-ring oracle: outgoing(v) terminates and visits each incident face once
    let mut want_faces: Vec<Vec<u32>> = vec![Vec::new(); m.n_verts()];
    let mut want_nbrs: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); m.n_verts()];
    let mut edge_deg: HashMap<(u32, u32), usize> = HashMap::new();
    for (fi, t) in m.triangles.iter().enumerate() {
        for i in 0..3 {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            want_faces[a as usize].push(fi as u32);
            want_nbrs[a as usize].insert(b);
            want_nbrs[b as usize].insert(a);
            *edge_deg.entry(uedge(a, b)).or_default() += 1;
        }
    }
    let mut want_bnd = vec![false; m.n_verts()];
    for (&(a, b), &deg) in &edge_deg {
        if deg == 1 {
            want_bnd[a as usize] = true;
            want_bnd[b as usize] = true;
        }
    }

    for v in 0..m.n_verts() as u32 {
        let out = he.outgoing(v);
        let wf = &mut want_faces[v as usize];
        wf.sort_unstable();
        assert_eq!(
            out.len(),
            wf.len(),
            "{label}: vertex {v} outgoing visited {} faces, expected {} (bnd={})",
            out.len(),
            wf.len(),
            want_bnd[v as usize]
        );
        let mut got_faces: Vec<u32> = Vec::with_capacity(out.len());
        for &h in &out {
            assert_eq!(he.source(h), v, "{label}: outgoing half-edge {h} does not start at vertex {v}");
            got_faces.push(he.face(h));
        }
        got_faces.sort_unstable();
        got_faces.dedup();
        assert_eq!(got_faces.len(), out.len(), "{label}: vertex {v} one-ring visited a face more than once");
        assert_eq!(got_faces, *wf, "{label}: vertex {v} one-ring face set mismatch");
        assert_eq!(he.is_boundary_vertex(v), want_bnd[v as usize], "{label}: is_boundary_vertex({v})");
        assert_eq!(he.valence(v), want_nbrs[v as usize].len(), "{label}: valence({v})");
    }
}

#[test]
fn halfedge_invariants_on_20_random_closed_and_open_meshes() {
    let mut rng = Lcg(0x4A1F_ED6E_2026_1212);

    // 12 random closed manifold meshes
    for case in 0..12usize {
        let mut m = match case % 5 {
            0 => cube(),
            1 => icosphere(1.0, 0),
            2 => icosphere(1.0, 1),
            3 => torus(6 + (case % 3), 5 + (case % 4)),
            _ => icosphere(1.0, 2),
        };
        let splits = 4 + rng.usize(16);
        let flips = 10 + rng.usize(30);
        randomize_topology(&mut m, &mut rng, splits, flips);
        permute_mesh(&mut m, &mut rng);
        verify_halfedge_contract(&m, &format!("closed_{case}"), true);
    }

    // 12 random open manifold meshes (grids + punctured closed meshes, multiple holes, zero pinch vertices)
    for case in 0..12usize {
        let mut m = if case.is_multiple_of(2) {
            let n = 3 + rng.usize(5) as u32;
            grid(n)
        } else {
            match (case / 2) % 3 {
                0 => icosphere(1.0, 1),
                1 => torus(7, 5),
                _ => icosphere(1.0, 2),
            }
        };
        let splits = 3 + rng.usize(12);
        let flips = 8 + rng.usize(25);
        randomize_topology(&mut m, &mut rng, splits, flips);

        // Punch out random faces while strictly keeping every vertex manifold (no pinch vertices)
        let target_drops = 2 + rng.usize((m.n_faces() / 4).max(2));
        let mut dropped = 0usize;
        for _ in 0..target_drops * 4 {
            if dropped >= target_drops || m.n_faces() <= 4 {
                break;
            }
            let f = rng.usize(m.n_faces());
            if removal_preserves_manifold_vertices(&m.triangles, f) {
                m.triangles.swap_remove(f);
                dropped += 1;
            }
        }
        // On a couple of cases add an isolated vertex to verify outgoing(isolated) == []
        if case.is_multiple_of(4) {
            m.positions.push([99.0, 99.0, 99.0]);
        }
        permute_mesh(&mut m, &mut rng);
        verify_halfedge_contract(&m, &format!("open_{case}"), false);
    }
}
