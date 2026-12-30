//! Indexed triangle mesh.

use crate::math::*;
use std::collections::HashMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriMesh {
    pub positions: Vec<V3>,
    pub triangles: Vec<[u32; 3]>,
}

impl TriMesh {
    pub fn new(positions: Vec<V3>, triangles: Vec<[u32; 3]>) -> Self {
        Self { positions, triangles }
    }
    pub fn n_verts(&self) -> usize {
        self.positions.len()
    }
    pub fn n_faces(&self) -> usize {
        self.triangles.len()
    }
    pub fn tri(&self, f: usize) -> (V3, V3, V3) {
        let t = self.triangles[f];
        (self.positions[t[0] as usize], self.positions[t[1] as usize], self.positions[t[2] as usize])
    }
    pub fn face_normal(&self, f: usize) -> V3 {
        let (a, b, c) = self.tri(f);
        normalize(tri_normal_raw(a, b, c))
    }
    pub fn face_area(&self, f: usize) -> f64 {
        let (a, b, c) = self.tri(f);
        0.5 * norm(tri_normal_raw(a, b, c))
    }
    pub fn area(&self) -> f64 {
        (0..self.n_faces()).map(|f| self.face_area(f)).sum()
    }
    pub fn bbox(&self) -> (V3, V3) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &self.positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo, hi)
    }
    pub fn bbox_diag(&self) -> f64 {
        let (lo, hi) = self.bbox();
        dist(lo, hi)
    }
    /// Unique undirected edges (sorted pairs), in first-seen order (face order, corner order).
    /// Includes the edges of degenerate triangles. Counting sort by the smaller vertex, one u64 per corner
    /// ((larger vertex << 32) | corner id), each bucket sorted: the first entry of every (lo, hi) group is
    /// the edge's first corner; sorting those corner ids restores first-seen order. No hash set.
    /// Memory: the offset table is sized by the largest vertex index referenced (not `positions.len()`), so a
    /// triangle referencing an index near u32::MAX allocates ~32 GB; the CLI and Python reject such indices.
    pub fn edges(&self) -> Vec<(u32, u32)> {
        let nc = self.triangles.len() * 3;
        assert!(nc <= u32::MAX as usize, "TriMesh::edges: too many corners for a u32 corner id");
        let nv = self.positions.len().max(self.triangles.iter().flatten().map(|&v| v as usize + 1).max().unwrap_or(0));
        let mut off = vec![0u32; nv + 1];
        for t in &self.triangles {
            for i in 0..3 {
                off[ekey(t[i], t[(i + 1) % 3]).0 as usize + 1] += 1;
            }
        }
        for v in 0..nv {
            off[v + 1] += off[v];
        }
        let mut fill = off.clone();
        let mut rec = vec![0u64; nc];
        for (f, t) in self.triangles.iter().enumerate() {
            for i in 0..3 {
                let (lo, hi) = ekey(t[i], t[(i + 1) % 3]);
                rec[fill[lo as usize] as usize] = ((hi as u64) << 32) | (3 * f + i) as u64;
                fill[lo as usize] += 1;
            }
        }
        drop(fill);
        let mut firsts: Vec<u32> = Vec::new();
        for v in 0..nv {
            let s = &mut rec[off[v] as usize..off[v + 1] as usize];
            s.sort_unstable();
            for (k, &r) in s.iter().enumerate() {
                if k == 0 || (s[k - 1] >> 32) != (r >> 32) {
                    firsts.push(r as u32);
                }
            }
        }
        drop(rec);
        drop(off);
        firsts.sort_unstable();
        firsts
            .iter()
            .map(|&c| {
                let (f, i) = (c as usize / 3, c as usize % 3);
                let t = self.triangles[f];
                ekey(t[i], t[(i + 1) % 3])
            })
            .collect()
    }
    pub fn mean_edge_length(&self) -> f64 {
        let e = self.edges();
        if e.is_empty() {
            return 0.0;
        }
        e.iter().map(|&(a, b)| dist(self.positions[a as usize], self.positions[b as usize])).sum::<f64>()
            / e.len() as f64
    }
    /// Area-weighted vertex normals.
    pub fn vertex_normals(&self) -> Vec<V3> {
        let mut n = vec![[0.0; 3]; self.n_verts()];
        for t in &self.triangles {
            let (a, b, c) = (self.positions[t[0] as usize], self.positions[t[1] as usize], self.positions[t[2] as usize]);
            let fn_ = tri_normal_raw(a, b, c);
            for &v in t {
                n[v as usize] = add(n[v as usize], fn_);
            }
        }
        n.into_iter().map(normalize).collect()
    }
    /// Merge vertices closer than `tol` (grid hashing; exact duplicates when tol = 0).
    /// glTF exports split vertices at UV seams; the remesher needs them welded.
    /// Returns the old->new vertex map. Degenerate triangles produced by welding are dropped.
    /// tol < 0 or NaN: nothing welds (identity map; only degenerate triangles are dropped).
    /// Facts about tol = 0 (exact path): vertices differing by less than ~1.5e-162 per coordinate (denormal
    /// scale) are no longer welded (the old `dist <= 0` test underflowed); the rule is now "coordinates compare
    /// equal", which is transitive. Infinite coordinates no longer panic there (duplicate inf vertices weld).
    /// The grid path (tol > 0) is unchanged, incl. its i64 cell-key overflow for |p / tol| >= 9.2e18.
    pub fn weld(&mut self, tol: f64) -> Vec<u32> {
        let remap = if tol > 0.0 {
            self.weld_map_grid(tol)
        } else if tol == 0.0 {
            self.weld_map_exact()
        } else {
            (0..self.positions.len() as u32).collect()
        };
        self.triangles = self
            .triangles
            .iter()
            .map(|t| [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]])
            .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
            .collect();
        remap
    }

    /// tol = 0: vertices are equal when their coordinates compare equal (-0.0 == 0.0; NaN never equals
    /// anything, as `dist <= 0` is false for NaN). Sort indices by (coordinates, index), the smallest index of
    /// a group is its representative, new ids go out in order of first appearance. Replaces `self.positions`.
    fn weld_map_exact(&mut self) -> Vec<u32> {
        let n = self.positions.len();
        let canon = |x: f64| if x == 0.0 { 0u64 } else { x.to_bits() };
        let key = |i: u32| {
            let p = self.positions[i as usize];
            [canon(p[0]), canon(p[1]), canon(p[2])]
        };
        let has_nan = |i: u32| self.positions[i as usize].iter().any(|x| x.is_nan());
        let mut order: Vec<u32> = (0..n as u32).filter(|&i| !has_nan(i)).collect();
        order.sort_unstable_by(|&a, &b| key(a).cmp(&key(b)).then(a.cmp(&b)));
        let mut remap: Vec<u32> = (0..n as u32).collect(); // representative (old index)
        for k in 1..order.len() {
            if key(order[k]) == key(order[k - 1]) {
                remap[order[k] as usize] = remap[order[k - 1] as usize];
            }
        }
        drop(order);
        let mut newpos: Vec<V3> = Vec::new();
        for i in 0..n {
            let r = remap[i] as usize;
            if r == i {
                remap[i] = newpos.len() as u32;
                newpos.push(self.positions[i]);
            } else {
                remap[i] = remap[r]; // r < i, already converted
            }
        }
        self.positions = newpos;
        remap
    }

    /// tol > 0: same search order as the original (27 neighbour cells dx,dy,dz ascending; within a cell the
    /// insertion order; first hit within `tol` wins). Cell lists are linked lists over the new vertex ids.
    fn weld_map_grid(&mut self, tol: f64) -> Vec<u32> {
        const NIL: u32 = u32::MAX;
        let cell = tol;
        let mut grid: HashMap<[i64; 3], (u32, u32)> = HashMap::new(); // cell -> (head, tail)
        let mut next: Vec<u32> = Vec::new(); // per new vertex id
        let mut remap = vec![0u32; self.n_verts()];
        let mut newpos: Vec<V3> = Vec::new();
        for (i, p) in self.positions.iter().enumerate() {
            let key = [(p[0] / cell).floor() as i64, (p[1] / cell).floor() as i64, (p[2] / cell).floor() as i64];
            let mut found = None;
            'outer: for dx in -1..=1 {
                let Some(kx) = key[0].checked_add(dx) else { continue };
                for dy in -1..=1 {
                    let Some(ky) = key[1].checked_add(dy) else { continue };
                    for dz in -1..=1 {
                        let Some(kz) = key[2].checked_add(dz) else { continue };
                        if let Some(&(head, _)) = grid.get(&[kx, ky, kz]) {
                            let mut j = head;
                            while j != NIL {
                                if dist(newpos[j as usize], *p) <= tol {
                                    found = Some(j);
                                    break 'outer;
                                }
                                j = next[j as usize];
                            }
                        }
                    }
                }
            }
            let id = match found {
                Some(j) => j,
                None => {
                    let j = newpos.len() as u32;
                    newpos.push(*p);
                    next.push(NIL);
                    match grid.get_mut(&key) {
                        Some(e) => {
                            next[e.1 as usize] = j;
                            e.1 = j;
                        }
                        None => {
                            grid.insert(key, (j, j));
                        }
                    }
                    j
                }
            };
            remap[i] = id;
        }
        self.positions = newpos;
        remap
    }
    /// Drop vertices no triangle references; returns the old->new map (u32::MAX = removed).
    pub fn remove_unreferenced(&mut self) -> Vec<u32> {
        let mut used = vec![false; self.n_verts()];
        for t in &self.triangles {
            for &v in t {
                used[v as usize] = true;
            }
        }
        let mut remap = vec![u32::MAX; self.n_verts()];
        let mut pos = Vec::new();
        for (i, &u) in used.iter().enumerate() {
            if u {
                remap[i] = pos.len() as u32;
                pos.push(self.positions[i]);
            }
        }
        self.positions = pos;
        for t in &mut self.triangles {
            for v in t.iter_mut() {
                *v = remap[*v as usize];
            }
        }
        remap
    }
}

/// Undirected edge key.
#[inline]
pub fn ekey(a: u32, b: u32) -> (u32, u32) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

impl TriMesh {
    /// Split non-manifold ("pinch") vertices: where several face fans meet at one vertex (connected only
    /// through it), every fan but the first gets its own copy of the vertex (same position). Collapses and
    /// flips then never merge two fans into a non-manifold edge. Returns the number of copies added.
    /// Note: a later exact weld (`weld(0.0)`) merges the copies back.
    pub fn split_pinch_vertices(&mut self) -> usize {
        let nv = self.n_verts();
        // vertex -> faces (CSR)
        let mut cnt = vec![0u32; nv + 1];
        for t in &self.triangles {
            for &v in t {
                cnt[v as usize + 1] += 1;
            }
        }
        for i in 0..nv {
            cnt[i + 1] += cnt[i];
        }
        let mut fill = cnt.clone();
        let mut vf = vec![0u32; cnt[nv] as usize];
        for (f, t) in self.triangles.iter().enumerate() {
            for &v in t {
                vf[fill[v as usize] as usize] = f as u32;
                fill[v as usize] += 1;
            }
        }
        let mut added = 0;
        let mut local: Vec<(u32, u32)> = Vec::new(); // (other vertex, local face index)
        let mut parent: Vec<usize> = Vec::new();
        let mut fsb: Vec<u32> = Vec::new();
        for v in 0..nv {
            // face ids are pushed in ascending order, so a face listing `v` twice (degenerate [v, v, x]) is adjacent
            fsb.clear();
            fsb.extend_from_slice(&vf[cnt[v] as usize..cnt[v + 1] as usize]);
            fsb.dedup();
            let fs = &fsb[..];
            if fs.len() < 2 {
                continue;
            }
            local.clear();
            for (i, &f) in fs.iter().enumerate() {
                for &x in &self.triangles[f as usize] {
                    if x != v as u32 {
                        local.push((x, i as u32));
                    }
                }
            }
            local.sort_unstable();
            parent.clear();
            parent.extend(0..fs.len());
            fn find(p: &mut [usize], mut x: usize) -> usize {
                while p[x] != x {
                    p[x] = p[p[x]];
                    x = p[x];
                }
                x
            }
            let mut i = 0;
            while i < local.len() {
                let mut j = i + 1;
                while j < local.len() && local[j].0 == local[i].0 {
                    j += 1;
                }
                // a manifold edge (v, x): exactly two faces -> same fan
                if j - i == 2 {
                    let (a, b) = (find(&mut parent, local[i].1 as usize), find(&mut parent, local[i + 1].1 as usize));
                    if a != b {
                        parent[a.max(b)] = a.min(b);
                    }
                }
                i = j;
            }
            let roots: Vec<usize> = (0..fs.len()).map(|i| find(&mut parent, i)).collect();
            let mut uniq: Vec<usize> = roots.clone();
            uniq.sort_unstable();
            uniq.dedup();
            if uniq.len() < 2 {
                continue;
            }
            let p = self.positions[v];
            for &r in &uniq[1..] {
                let nvid = self.positions.len() as u32;
                self.positions.push(p);
                added += 1;
                for (i, &f) in fs.iter().enumerate() {
                    if roots[i] == r {
                        for x in self.triangles[f as usize].iter_mut() {
                            if *x == v as u32 {
                                *x = nvid;
                            }
                        }
                    }
                }
            }
        }
        added
    }
}

#[cfg(test)]
mod pinch_tests {
    use super::*;
    #[test]
    fn bowtie_vertex_is_split() {
        let mut m = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
            vec![[0, 1, 2], [0, 3, 4]],
        );
        assert_eq!(m.split_pinch_vertices(), 1);
        assert_eq!(m.n_verts(), 6);
        assert_ne!(m.triangles[0][0], m.triangles[1][0]);
        // a closed sphere has no pinch vertex
        let mut s = crate::primitives::icosphere(1.0, 2);
        assert_eq!(s.split_pinch_vertices(), 0);
    }
    #[test]
    fn degenerate_repeated_corner_triangle_is_not_split() {
        let mut m = TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![[0, 0, 1]]);
        let before = m.clone();
        assert_eq!(m.split_pinch_vertices(), 0);
        assert_eq!(m, before);
    }
}

#[cfg(test)]
mod weld_edges_tests {
    use super::*;
    use std::collections::HashSet;

    // ---- the pre-M1f implementations, kept verbatim as oracles ----
    fn edges_old(m: &TriMesh) -> Vec<(u32, u32)> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for t in &m.triangles {
            for i in 0..3 {
                let e = ekey(t[i], t[(i + 1) % 3]);
                if seen.insert(e) {
                    out.push(e);
                }
            }
        }
        out
    }
    fn weld_old(m: &mut TriMesh, tol: f64) -> Vec<u32> {
        let cell = if tol > 0.0 { tol } else { 1e-12 };
        let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
        let mut remap = vec![0u32; m.n_verts()];
        let mut newpos: Vec<V3> = Vec::new();
        for (i, p) in m.positions.iter().enumerate() {
            let key = [(p[0] / cell).floor() as i64, (p[1] / cell).floor() as i64, (p[2] / cell).floor() as i64];
            let mut found = None;
            'outer: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(list) = grid.get(&[key[0] + dx, key[1] + dy, key[2] + dz]) {
                            for &j in list {
                                if dist(newpos[j as usize], *p) <= tol {
                                    found = Some(j);
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
            let id = match found {
                Some(j) => j,
                None => {
                    let j = newpos.len() as u32;
                    newpos.push(*p);
                    grid.entry(key).or_default().push(j);
                    j
                }
            };
            remap[i] = id;
        }
        m.positions = newpos;
        m.triangles = m
            .triangles
            .iter()
            .map(|t| [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]])
            .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
            .collect();
        remap
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn random_mesh(seed: u64) -> TriMesh {
        let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
        let nv = 2 + r.below(60) as usize;
        let nf = r.below(120) as usize;
        let grid = 1 + r.below(6);
        let mut pos: Vec<V3> = (0..nv)
            .map(|_| {
                let mut c = |_k: usize| {
                    let v = r.below(grid) as f64 * 0.5;
                    match r.below(8) {
                        0 => -0.0 * v, // sign of zero
                        2 => -v - 0.25 * r.below(2) as f64, // negative coordinates (floor vs trunc cells)
                        1 => v + 1e-9 * r.below(3) as f64, // within-tol jitter
                        _ => v,
                    }
                };
                [c(0), c(1), c(2)]
            })
            .collect();
        if seed.is_multiple_of(5) {
            pos[0][1] = f64::NAN;
            let l = pos.len() - 1;
            pos[l] = pos[0];
        }
        let tris = (0..nf)
            .map(|_| {
                let a = r.below(nv as u64) as u32;
                // degenerate (repeated index) triangles included
                let b = if r.below(10) == 0 { a } else { r.below(nv as u64) as u32 };
                let c = if r.below(10) == 0 { b } else { r.below(nv as u64) as u32 };
                [a, b, c]
            })
            .collect();
        TriMesh::new(pos, tris)
    }

    fn bits(m: &TriMesh) -> (Vec<[u64; 3]>, Vec<[u32; 3]>) {
        (m.positions.iter().map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]).collect(), m.triangles.clone())
    }

    #[test]
    fn edges_match_hashset_oracle() {
        for seed in 0..400 {
            let m = random_mesh(seed);
            assert_eq!(m.edges(), edges_old(&m), "seed {seed}");
        }
        assert!(TriMesh::default().edges().is_empty());
        // triangle referencing a vertex beyond positions.len() is still handled
        let m = TriMesh::new(vec![], vec![[0, 5, 2], [2, 5, 0]]);
        assert_eq!(m.edges(), edges_old(&m));
    }

    #[test]
    fn weld_matches_old_implementation() {
        for seed in 0..400 {
            for &tol in &[0.0, 1e-6, 0.3, 0.5, 0.75, -1.0, f64::NAN] {
                let m = random_mesh(seed);
                let (mut a, mut b) = (m.clone(), m);
                let ra = a.weld(tol);
                let rb = weld_old(&mut b, tol);
                assert_eq!(ra, rb, "remap seed {seed} tol {tol}");
                assert_eq!(bits(&a), bits(&b), "mesh seed {seed} tol {tol}");
            }
        }
    }

    fn both(pos: Vec<V3>, tol: f64) -> (Vec<u32>, Vec<u32>) {
        let tris = if pos.len() >= 3 { vec![[0u32, 1, 2]] } else { vec![] };
        let m = TriMesh::new(pos, tris);
        let (mut a, mut b) = (m.clone(), m);
        let ra = a.weld(tol);
        let rb = weld_old(&mut b, tol);
        assert_eq!(bits(&a), bits(&b), "mesh tol {tol}");
        (ra, rb)
    }

    #[test]
    fn weld_exact_tol_boundary() {
        // dist == tol exactly welds (across a cell border and negative cells), just above does not
        for tol in [0.25, 0.5, 1.0] {
            let pos = vec![[0.0, 0.0, 0.0], [tol, 0.0, 0.0], [-tol, 0.0, 0.0], [0.0, -tol, 0.0], [0.0, 0.0, tol * 1.0000000000000002]];
            let (ra, rb) = both(pos, tol);
            assert_eq!(ra, rb);
            assert_eq!(ra, vec![0, 0, 0, 0, 1], "tol {tol}");
        }
    }

    #[test]
    fn weld_tie_visit_order_negative_cells() {
        let tol = 0.5;
        // equidistant ties: dx=-1 (negative floor cell) is visited before dx=+1; B inserted first
        let (ra, rb) = both(vec![[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0], [0.0, 0.0, 0.0]], tol);
        assert_eq!(ra, rb);
        assert_eq!(ra, vec![0, 1, 1]);
        // floor vs trunc: A=-0.4 (floor cell -1, trunc cell 0), B=+0.4 inserted first; floor -> A, trunc -> B
        let (ra, rb) = both(vec![[0.4, 0.0, 0.0], [-0.4, 0.0, 0.0], [0.0, 0.0, 0.0]], tol);
        assert_eq!(ra, rb);
        assert_eq!(ra, vec![0, 1, 1]);
        // dz is visited before dy
        let (ra, rb) = both(vec![[0.0, 0.5, 0.0], [0.0, 0.0, -0.5], [0.0, 0.0, 0.0]], tol);
        assert_eq!(ra, rb);
        assert_eq!(ra, vec![0, 1, 1]);
    }

    #[test]
    fn weld_within_cell_insertion_order() {
        let tol = 1.0;
        let (c, d, p) = ([0.05, 0.05, 0.05], [0.95, 0.95, 0.95], [0.5, 0.5, 0.5]);
        let (ra, rb) = both(vec![c, d, p], tol);
        assert_eq!((&ra, &rb), (&vec![0, 1, 0], &vec![0, 1, 0]));
        let (ra, rb) = both(vec![d, c, p], tol);
        assert_eq!((&ra, &rb), (&vec![0, 1, 0], &vec![0, 1, 0]));
        // three reps in one cell, last vertex matches only the third (list walked to its tail)
        let (ra, rb) = both(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.9, 0.9, 0.0], [0.0, 0.9, 0.9], [0.0, 0.95, 0.95]], tol);
        assert_eq!(ra, rb);
        assert_eq!(ra, vec![0, 0, 1, 2, 2]);
    }

    #[test]
    fn weld_negative_tol_and_nan_weld_nothing() {
        for t in [-1.0, f64::NAN] {
            let (ra, rb) = both(vec![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], t);
            assert_eq!(ra, vec![0, 1], "tol {t}");
            assert_eq!(rb, vec![0, 1]);
        }
    }

    #[test]
    fn weld_negative_coord_random() {
        for seed in 0..400u64 {
            let mut m = random_mesh(seed);
            for (k, p) in m.positions.iter_mut().enumerate() {
                if (k as u64 + seed).is_multiple_of(3) {
                    p[0] = -p[0] - 0.25;
                }
                if (k as u64 + seed) % 4 == 1 {
                    p[2] = -p[2];
                }
            }
            for &tol in &[0.0, 1e-6, 0.3, 0.5, 0.75] {
                let (mut a, mut b) = (m.clone(), m.clone());
                assert_eq!(a.weld(tol), weld_old(&mut b, tol), "seed {seed} tol {tol}");
                assert_eq!(bits(&a), bits(&b));
            }
        }
    }
}
