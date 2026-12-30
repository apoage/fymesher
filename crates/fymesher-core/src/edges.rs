//! CSR edge storage: every undirected edge once (sorted), with the faces on it in a flat array.
//!
//! M1 replaces the `HashMap<edge, Vec<face>>` of M0 (about 100 B per edge plus a heap allocation per edge)
//! with a counting-sort build (8 B per face corner plus 8 B per vertex id while building, no 16-B records), then 8 B per edge key +
//! 4 B per offset + 4 B per incidence. Sorting is parallel (rayon) and total-ordered, so every result is
//! deterministic.

use crate::mesh::TriMesh;

/// Undirected edge key: (min << 32) | max.
#[inline]
pub fn key(a: u32, b: u32) -> u64 {
    let (x, y) = if a < b { (a, b) } else { (b, a) };
    ((x as u64) << 32) | y as u64
}
#[inline]
pub fn unkey(k: u64) -> (u32, u32) {
    ((k >> 32) as u32, k as u32)
}

#[derive(Clone, Debug, Default)]
pub struct EdgeTable {
    /// Sorted unique undirected edge keys.
    pub keys: Vec<u64>,
    /// `faces[off[e]..off[e+1]]` = incidences of edge e.
    pub off: Vec<u32>,
    /// Incidence = (face << 2) | (corner i in 0..3 where the edge runs tri[i] -> tri[(i+1)%3]); sorted by face.
    pub inc: Vec<u32>,
}

impl EdgeTable {
    /// Build over all non-degenerate triangles (a triangle with a repeated index is skipped).
    ///
    /// Vertex ids must be < the vertex count: the build allocates 8 B per id up to the largest id used, so
    /// memory is O(max id + corners), not O(corners).
    pub fn build(tris: &[[u32; 3]]) -> Self {
        Self::build_masked(tris, |_| true)
    }
    /// Build over the triangles where `use_face(f)` is true.
    ///
    /// Vertex ids must be < the vertex count: memory is O(max id + corners) (8 B per id up to the largest id).
    ///
    /// Counting sort by the smaller vertex of each edge (4 B per vertex), then `maxv`/`inc` struct-of-arrays
    /// (8 B per corner) with each vertex bucket sorted by (maxv, inc); `inc` is the final array. Same
    /// keys/off/inc as the record-sort build (`build_masked_ref`).
    pub fn build_masked(tris: &[[u32; 3]], use_face: impl Fn(usize) -> bool + Sync) -> Self {
        assert!(tris.len() < (1 << 30), "EdgeTable: too many faces for the 30-bit face index");
        let ok = |f: usize, t: &[u32; 3]| use_face(f) && t[0] != t[1] && t[1] != t[2] && t[0] != t[2];
        let mut n_verts = 0usize;
        for (f, t) in tris.iter().enumerate() {
            if ok(f, t) {
                n_verts = n_verts.max(t[0].max(t[1]).max(t[2]) as usize + 1);
            }
        }
        // start[v] = first slot of the bucket of min-vertex v
        let mut start = vec![0u32; n_verts + 1];
        for (f, t) in tris.iter().enumerate() {
            if ok(f, t) {
                for i in 0..3 {
                    start[t[i].min(t[(i + 1) % 3]) as usize + 1] += 1;
                }
            }
        }
        for v in 0..n_verts {
            start[v + 1] += start[v];
        }
        let total = start[n_verts] as usize;
        let mut maxv = vec![0u32; total];
        let mut inc = vec![0u32; total];
        {
            let mut fill = start[..n_verts].to_vec();
            for (f, t) in tris.iter().enumerate() {
                if ok(f, t) {
                    for i in 0..3 {
                        let (a, b) = (t[i], t[(i + 1) % 3]);
                        let slot = &mut fill[a.min(b) as usize];
                        maxv[*slot as usize] = a.max(b);
                        inc[*slot as usize] = ((f as u32) << 2) | i as u32;
                        *slot += 1;
                    }
                }
            }
        }
        sort_buckets(&start, 0, n_verts, &mut maxv, &mut inc);
        // unique keys
        let mut n_keys = 0usize;
        for v in 0..n_verts {
            let (s, e) = (start[v] as usize, start[v + 1] as usize);
            for j in s..e {
                if j == s || maxv[j - 1] != maxv[j] {
                    n_keys += 1;
                }
            }
        }
        let mut keys = Vec::with_capacity(n_keys);
        let mut off = Vec::with_capacity(n_keys + 1);
        for v in 0..n_verts {
            let (s, e) = (start[v] as usize, start[v + 1] as usize);
            for j in s..e {
                if j == s || maxv[j - 1] != maxv[j] {
                    keys.push(((v as u64) << 32) | maxv[j] as u64);
                    off.push(j as u32);
                }
            }
        }
        off.push(total as u32);
        EdgeTable { keys, off, inc }
    }
    pub fn len(&self) -> usize {
        self.keys.len()
    }
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
    #[inline]
    pub fn incidences(&self, e: usize) -> &[u32] {
        &self.inc[self.off[e] as usize..self.off[e + 1] as usize]
    }
    #[inline]
    pub fn degree(&self, e: usize) -> usize {
        (self.off[e + 1] - self.off[e]) as usize
    }
    /// Index of edge {a, b}, if present.
    pub fn find(&self, a: u32, b: u32) -> Option<usize> {
        self.keys.binary_search(&key(a, b)).ok()
    }
    /// Does the incidence traverse the edge from its smaller to its larger vertex?
    #[inline]
    pub fn forward(tris: &[[u32; 3]], inc: u32) -> bool {
        let (f, i) = ((inc >> 2) as usize, (inc & 3) as usize);
        let t = tris[f];
        t[i] < t[(i + 1) % 3]
    }
    /// Per face, the neighbour across each corner edge (u32::MAX on a boundary or non-manifold edge).
    pub fn face_neighbours(&self, n_faces: usize) -> Vec<[u32; 3]> {
        let mut nb = vec![[u32::MAX; 3]; n_faces];
        for e in 0..self.len() {
            let s = self.incidences(e);
            if s.len() == 2 {
                let (f0, i0) = ((s[0] >> 2) as usize, (s[0] & 3) as usize);
                let (f1, i1) = ((s[1] >> 2) as usize, (s[1] & 3) as usize);
                nb[f0][i0] = f1 as u32;
                nb[f1][i1] = f0 as u32;
            }
        }
        nb
    }
}

/// Sort every vertex bucket `start[v]..start[v+1]` (v in lo..hi) of the parallel arrays by (maxv, inc).
/// `maxv`/`inc` are the sub-slices starting at slot `start[lo]`.
fn sort_buckets(start: &[u32], lo: usize, hi: usize, maxv: &mut [u32], inc: &mut [u32]) {
    const LEAF: usize = 1 << 14;
    let base = start[lo] as usize;
    if hi - lo > 1 && maxv.len() > LEAF {
        let mid = lo + (hi - lo) / 2;
        let cut = start[mid] as usize - base;
        let (m0, m1) = maxv.split_at_mut(cut);
        let (i0, i1) = inc.split_at_mut(cut);
        rayon::join(|| sort_buckets(start, lo, mid, m0, i0), || sort_buckets(start, mid, hi, m1, i1));
        return;
    }
    let mut tmp: Vec<(u32, u32)> = Vec::new();
    for v in lo..hi {
        let (s, e) = (start[v] as usize - base, start[v + 1] as usize - base);
        if e - s < 2 {
            continue;
        }
        tmp.clear();
        tmp.extend((s..e).map(|j| (maxv[j], inc[j])));
        tmp.sort_unstable();
        for (j, &(m, i)) in (s..e).zip(tmp.iter()) {
            maxv[j] = m;
            inc[j] = i;
        }
    }
}

/// Counts over an edge table (shared by topology_report and the clean stage).
#[derive(Clone, Copy, Debug, Default)]
pub struct EdgeCounts {
    pub edges: usize,
    pub boundary: usize,
    pub nonmanifold: usize,
    pub inconsistent: usize,
}

pub fn edge_counts(tris: &[[u32; 3]], et: &EdgeTable) -> EdgeCounts {
    let mut c = EdgeCounts { edges: et.len(), ..Default::default() };
    for e in 0..et.len() {
        let s = et.incidences(e);
        match s.len() {
            1 => c.boundary += 1,
            2 => {
                if EdgeTable::forward(tris, s[0]) == EdgeTable::forward(tris, s[1]) {
                    c.inconsistent += 1;
                }
            }
            _ => c.nonmanifold += 1,
        }
    }
    c
}

/// Boundary edge count of a face subset.
pub fn boundary_count(tris: &[[u32; 3]], use_face: impl Fn(usize) -> bool + Sync) -> usize {
    let et = EdgeTable::build_masked(tris, use_face);
    (0..et.len()).filter(|&e| et.degree(e) == 1).count()
}

/// Union-find with path halving.
pub struct Dsu {
    p: Vec<u32>,
}
impl Dsu {
    pub fn new(n: usize) -> Self {
        Dsu { p: (0..n as u32).collect() }
    }
    pub fn find(&mut self, mut x: u32) -> u32 {
        while self.p[x as usize] != x {
            let g = self.p[self.p[x as usize] as usize];
            self.p[x as usize] = g;
            x = g;
        }
        x
    }
    /// Union; the smaller root wins (deterministic labels).
    pub fn union(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            self.p[hi as usize] = lo;
        }
    }
}

/// Edge-connected face components of the masked faces: label per face (u32::MAX = not in the mask), labels
/// renumbered 0.. by decreasing size (ties by smallest face), and the sizes.
pub fn face_components(tris: &[[u32; 3]], et: &EdgeTable, mask: impl Fn(usize) -> bool) -> (Vec<u32>, Vec<usize>) {
    let n = tris.len();
    let mut d = Dsu::new(n);
    for e in 0..et.len() {
        let mut first: Option<u32> = None;
        for &inc in et.incidences(e) {
            let f = inc >> 2;
            if mask(f as usize) {
                match first {
                    Some(a) => d.union(a, f),
                    None => first = Some(f),
                }
            }
        }
    }
    relabel(n, &mut d, mask)
}

/// Vertex-connected face components (faces sharing a vertex), like T210's strip.
pub fn face_components_by_vertex(tris: &[[u32; 3]], n_verts: usize, mask: impl Fn(usize) -> bool) -> (Vec<u32>, Vec<usize>) {
    let n = tris.len();
    let mut vd = Dsu::new(n_verts);
    for (f, t) in tris.iter().enumerate() {
        if mask(f) {
            vd.union(t[0], t[1]);
            vd.union(t[1], t[2]);
        }
    }
    let mut d = Dsu::new(n);
    // faces with the same vertex root: union them through the first face seen per root
    let mut first = vec![u32::MAX; n_verts];
    for (f, t) in tris.iter().enumerate() {
        if mask(f) {
            let r = vd.find(t[0]) as usize;
            if first[r] == u32::MAX {
                first[r] = f as u32;
            } else {
                d.union(first[r], f as u32);
            }
        }
    }
    relabel(n, &mut d, mask)
}

fn relabel(n: usize, d: &mut Dsu, mask: impl Fn(usize) -> bool) -> (Vec<u32>, Vec<usize>) {
    let mut root_count: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    let mut roots = vec![u32::MAX; n];
    for (f, r) in roots.iter_mut().enumerate() {
        if mask(f) {
            *r = d.find(f as u32);
            *root_count.entry(*r).or_default() += 1;
        }
    }
    let mut order: Vec<(usize, u32)> = root_count.iter().map(|(&r, &c)| (c, r)).collect();
    order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut lab_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::with_capacity(order.len());
    for (i, &(_, r)) in order.iter().enumerate() {
        lab_of.insert(r, i as u32);
    }
    let labels = roots.iter().map(|&r| if r == u32::MAX { u32::MAX } else { lab_of[&r] }).collect();
    (labels, order.iter().map(|o| o.0).collect())
}

/// Convenience: an edge table over a whole mesh.
pub fn table(m: &TriMesh) -> EdgeTable {
    EdgeTable::build(&m.triangles)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    /// The previous build (16-B records, global parallel sort), kept as the oracle.
    fn build_masked_ref(tris: &[[u32; 3]], use_face: impl Fn(usize) -> bool + Sync) -> EdgeTable {
        let mut rec: Vec<(u64, u32)> = tris
            .par_iter()
            .enumerate()
            .flat_map_iter(|(f, t)| {
                let ok = use_face(f) && t[0] != t[1] && t[1] != t[2] && t[0] != t[2];
                (0..3).filter(move |_| ok).map(move |i| (key(t[i], t[(i + 1) % 3]), ((f as u32) << 2) | i as u32))
            })
            .collect();
        rec.par_sort_unstable();
        let mut keys = Vec::new();
        let mut off = Vec::new();
        let mut inc = Vec::with_capacity(rec.len());
        for (i, &(k, v)) in rec.iter().enumerate() {
            if i == 0 || rec[i - 1].0 != k {
                keys.push(k);
                off.push(inc.len() as u32);
            }
            inc.push(v);
        }
        off.push(inc.len() as u32);
        EdgeTable { keys, off, inc }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u32 {
            (self.next() % n) as u32
        }
    }

    fn same(a: &EdgeTable, b: &EdgeTable, what: &str) {
        assert_eq!(a.keys, b.keys, "{what}: keys");
        assert_eq!(a.off, b.off, "{what}: off");
        assert_eq!(a.inc, b.inc, "{what}: inc");
    }

    #[test]
    fn csr_build_matches_record_sort_oracle() {
        for seed in 1..=60u64 {
            let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let nv = 1 + r.below(if seed % 3 == 0 { 8 } else { 400 } as u64) as u64;
            let nf = r.below(if seed % 7 == 0 { 30_000 } else { 1500 } as u64) as usize;
            // random indices: repeats give degenerate faces, small nv gives non-manifold edges and duplicates
            let tris: Vec<[u32; 3]> = (0..nf).map(|_| [r.below(nv), r.below(nv), r.below(nv)]).collect();
            same(&EdgeTable::build(&tris), &build_masked_ref(&tris, |_| true), "full");
            let m = r.next() | 1;
            let use_f = move |f: usize| (m.rotate_left((f % 61) as u32) >> 3) & 1 == 1;
            same(&EdgeTable::build_masked(&tris, use_f), &build_masked_ref(&tris, use_f), "masked");
            same(&EdgeTable::build_masked(&tris, |_| false), &build_masked_ref(&tris, |_| false), "none");
        }
    }

    #[test]
    fn csr_build_edge_cases() {
        same(&EdgeTable::build(&[]), &build_masked_ref(&[], |_| true), "empty");
        let degenerate = [[0, 0, 1], [2, 3, 3], [4, 5, 4]];
        same(&EdgeTable::build(&degenerate), &build_masked_ref(&degenerate, |_| true), "all degenerate");
        // non-manifold fan: 5 faces on one edge, plus a duplicate face with reversed winding
        let fan = [[0, 1, 2], [1, 0, 3], [0, 1, 4], [1, 0, 5], [0, 1, 6], [2, 1, 0]];
        let t = EdgeTable::build(&fan);
        same(&t, &build_masked_ref(&fan, |_| true), "fan");
        assert_eq!(t.degree(t.find(0, 1).unwrap()), 6);
        // sparse high vertex ids
        let hi = [[0, 1_000_000, 7], [1_000_000, 1, 7]];
        same(&EdgeTable::build(&hi), &build_masked_ref(&hi, |_| true), "sparse");
    }
}
