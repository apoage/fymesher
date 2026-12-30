//! L4ar: the guard of the vertex moves (steps 6-7 of [`super::voxel_remesh`]: `sharp` QEF placement and the
//! projection). Surface nets output is free of self-intersections; a move of one vertex can break that only
//! through the faces around it. A tentative move of vertex `v` is kept only when, at its new position,
//! 1. every incident face keeps cos > 0.1 to its surface-nets normal and a non-zero area (the L4a rule);
//! 2. no edge of an incident face is a fold: the normals of the two faces on it have cos >= `FOLD_COS` (-0.9);
//! 3. `v` is at least `MIN_VERTEX_GAP` (1e-3 cell) from every vertex it shares no face with;
//! 4. no incident face touches or crosses another face: faces sharing no vertex must be disjoint, faces sharing
//!    one vertex must meet only there (faces sharing an edge can only meet as a fold: rule 2).
//!
//! Otherwise the move is backed off along its direction (1/2, 1/4, 1/8 of it) and the first position that passes
//! is kept; when none does, the vertex stays. Rule 4 works in grid units (1 cell): proper crossings by raw signs,
//! and anything closer than `TOUCH` (1e-6 cell) counts as touching, so it errs towards refusing a move; near-coplanar
//! faces are compared in their plane.
//! Candidate faces and vertices come from hashes of `BUCKET`-cell (2-cell) buckets, both
//! updated after every kept move. Vertices are visited in index order (deterministic, single-threaded).

use crate::math::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Hash of the packed bucket keys (splitmix64; deterministic, no random state).
#[derive(Default)]
struct KeyHasher(u64);
impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    fn write_u64(&mut self, x: u64) {
        // splitmix64 finalizer: every input bit reaches the low bits the table indexes with
        let mut z = x ^ (x >> 30);
        z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 27;
        z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
        self.0 = z ^ (z >> 31);
    }
}
type Map = HashMap<u64, Vec<u32>, BuildHasherDefault<KeyHasher>>;

/// Dihedral limit of rule 2: the normals of two faces sharing an edge must have cos >= this.
pub const FOLD_COS: f64 = -0.9;
/// Rule 3: minimum distance (cells) to a vertex that shares no face.
pub const MIN_VERTEX_GAP: f64 = 1e-3;
/// Halvings of a refused move before it is given up.
pub const BACKOFF_STEPS: usize = 3;
/// Rule 4: closer than this (cells) counts as touching.
const TOUCH: f64 = 1e-6;
const BUCKET: f64 = 2.0;
const BOX_PAD: f64 = 1e-6;

/// Why moves were refused (each refused try counts once, under the first rule it broke).
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct GuardStats {
    /// rule 1: an incident face turned against its surface-nets normal or lost its area
    pub inverted: usize,
    /// rule 2: a fold (dihedral cos < -0.9)
    pub fold: usize,
    /// rule 3: within 1e-3 cell of a vertex that shares no face
    pub near_vertex: usize,
    /// rule 4: an incident face touches or crosses another face
    pub intersection: usize,
}

/// Result of [`Guard::apply`]: (vertices moved the whole way, moved part of the way, not moved; per vertex: not at
/// its target).
pub struct Applied {
    pub moved: usize,
    pub backed_off: usize,
    pub rejected: usize,
    pub short: Vec<bool>,
}

type Key = u64;

fn key(c: [i64; 3]) -> Key {
    let f = |x: i64| (x.clamp(0, (1 << 21) - 1)) as u64;
    f(c[0]) | (f(c[1]) << 21) | (f(c[2]) << 42)
}

pub struct Guard<'a> {
    tris: &'a [[u32; 3]],
    n0: &'a [V3],
    vt_off: &'a [u32],
    vt: &'a [u32],
    /// per half-edge 3 f + k (edge t[k] -> t[k + 1]): the face on the other side
    opp: Vec<u32>,
    fhash: Map,
    vhash: Map,
    stamp: Vec<u32>,
    epoch: u32,
    pub stats: GuardStats,
}

fn face_box(pos: &[V3], t: [u32; 3]) -> (V3, V3) {
    let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
    let lo = [0, 1, 2].map(|k| a[k].min(b[k]).min(c[k]) - BOX_PAD);
    let hi = [0, 1, 2].map(|k| a[k].max(b[k]).max(c[k]) + BOX_PAD);
    (lo, hi)
}

fn buckets(lo: V3, hi: V3) -> impl Iterator<Item = Key> {
    // `key` clamps each axis to 0..2^21, so clamping the range first yields the same key set without iterating
    // an astronomically long out-of-range span
    let a = lo.map(|x| ((x / BUCKET).floor() as i64).clamp(0, (1 << 21) - 1));
    let b = hi.map(|x| ((x / BUCKET).floor() as i64).clamp(0, (1 << 21) - 1));
    (a[0]..=b[0]).flat_map(move |x| (a[1]..=b[1]).flat_map(move |y| (a[2]..=b[2]).map(move |z| key([x, y, z]))))
}

fn vkey(p: V3) -> Key {
    key(p.map(|x| (x / BUCKET).floor() as i64))
}

impl<'a> Guard<'a> {
    /// `tris`: closed, consistently oriented surface; `n0`: the surface-nets face normals (raw); `vt`: vertex -> faces CSR.
    pub fn new(pos: &[V3], tris: &'a [[u32; 3]], n0: &'a [V3], vt: &'a (Vec<u32>, Vec<u32>)) -> Self {
        let mut opp = vec![u32::MAX; tris.len() * 3];
        for (f, t) in tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                // the face on the other side holds the edge b -> a
                let around_b = &vt.1[vt.0[b as usize] as usize..vt.0[b as usize + 1] as usize];
                if let Some(&g) = around_b.iter().find(|&&g| {
                    let u = tris[g as usize];
                    (0..3).any(|j| u[j] == b && u[(j + 1) % 3] == a)
                }) {
                    opp[3 * f + k] = g;
                }
            }
        }
        let mut fhash = Map::default();
        for (f, t) in tris.iter().enumerate() {
            let (lo, hi) = face_box(pos, *t);
            for b in buckets(lo, hi) {
                fhash.entry(b).or_default().push(f as u32);
            }
        }
        let mut vhash = Map::default();
        for (v, p) in pos.iter().enumerate() {
            vhash.entry(vkey(*p)).or_default().push(v as u32);
        }
        Guard { tris, n0, vt_off: &vt.0, vt: &vt.1, opp, fhash, vhash, stamp: vec![0; tris.len()], epoch: 0, stats: GuardStats::default() }
    }

    fn faces_of(&self, v: usize) -> &'a [u32] {
        &self.vt[self.vt_off[v] as usize..self.vt_off[v + 1] as usize]
    }

    /// Apply per-vertex targets in vertex order (module docs).
    pub fn apply(&mut self, pos: &mut [V3], targets: &[Option<V3>]) -> Applied {
        let mut out = Applied { moved: 0, backed_off: 0, rejected: 0, short: vec![false; pos.len()] };
        for v in 0..pos.len() {
            let Some(q) = targets[v] else { continue };
            let old = pos[v];
            if q == old {
                continue;
            }
            let mut kept = None;
            for step in 0..=BACKOFF_STEPS {
                let t = 0.5f64.powi(step as i32);
                let x = if step == 0 { q } else { add(old, scale(sub(q, old), t)) };
                pos[v] = x;
                if self.ok(pos, v) {
                    kept = Some(step);
                    break;
                }
            }
            match kept {
                Some(0) => out.moved += 1,
                Some(_) => {
                    out.backed_off += 1;
                    out.short[v] = true;
                }
                None => {
                    pos[v] = old;
                    out.rejected += 1;
                    out.short[v] = true;
                }
            }
            if kept.is_some() {
                self.commit(pos, v, old);
            }
        }
        out
    }

    /// Update the hashes after vertex `v` moved from `old` to `pos[v]`.
    fn commit(&mut self, pos: &mut [V3], v: usize, old: V3) {
        let (ko, kn) = (vkey(old), vkey(pos[v]));
        if ko != kn {
            if let Some(l) = self.vhash.get_mut(&ko) {
                l.retain(|&w| w as usize != v);
            }
            self.vhash.entry(kn).or_default().push(v as u32);
        }
        let new = pos[v];
        for &f in self.faces_of(v) {
            let t = self.tris[f as usize];
            pos[v] = old;
            let (lo0, hi0) = face_box(pos, t);
            pos[v] = new;
            let (lo1, hi1) = face_box(pos, t);
            let range = |lo: V3, hi: V3| (lo.map(|x| (x / BUCKET).floor() as i64), hi.map(|x| (x / BUCKET).floor() as i64));
            if range(lo0, hi0) == range(lo1, hi1) {
                continue; // same buckets
            }
            let before: Vec<Key> = buckets(lo0, hi0).collect();
            let after: Vec<Key> = buckets(lo1, hi1).collect();
            for b in before.iter().filter(|b| !after.contains(b)) {
                if let Some(l) = self.fhash.get_mut(b) {
                    l.retain(|&g| g != f);
                }
            }
            for b in after.iter().filter(|b| !before.contains(b)) {
                self.fhash.entry(*b).or_default().push(f);
            }
        }
    }

    fn unit_normal(pos: &[V3], t: [u32; 3]) -> V3 {
        normalize(tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]))
    }

    /// Rules 1-4 for vertex `v` at `pos[v]`.
    fn ok(&mut self, pos: &[V3], v: usize) -> bool {
        let fv = self.faces_of(v);
        // 1. orientation against the surface-nets normal, non-zero area
        for &f in fv {
            let t = self.tris[f as usize];
            let n = tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            let (a, b) = (norm(n), norm(self.n0[f as usize]));
            if !(a > 1e-12 * b.max(1e-300) && dot(n, self.n0[f as usize]) > 0.1 * a * b) {
                self.stats.inverted += 1;
                return false;
            }
        }
        // 2. folds on every edge of every incident face
        for &f in fv {
            let nf = Self::unit_normal(pos, self.tris[f as usize]);
            for k in 0..3 {
                let g = self.opp[3 * f as usize + k];
                if g == u32::MAX {
                    continue;
                }
                let ng = Self::unit_normal(pos, self.tris[g as usize]);
                if norm2(ng) > 0.0 && dot(nf, ng) < FOLD_COS {
                    self.stats.fold += 1;
                    return false;
                }
            }
        }
        // 3. vertex gap
        let p = pos[v];
        let lo = p.map(|x| ((x - MIN_VERTEX_GAP) / BUCKET).floor() as i64);
        let hi = p.map(|x| ((x + MIN_VERTEX_GAP) / BUCKET).floor() as i64);
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    let Some(l) = self.vhash.get(&key([x, y, z])) else { continue };
                    for &w in l {
                        if w as usize == v || dist2(pos[w as usize], p) >= MIN_VERTEX_GAP * MIN_VERTEX_GAP {
                            continue;
                        }
                        if fv.iter().any(|&f| self.tris[f as usize].contains(&w)) {
                            continue;
                        }
                        self.stats.near_vertex += 1;
                        return false;
                    }
                }
            }
        }
        // 4. intersections: incident faces against each other (they are hashed at their old place) ...
        for (i, &f) in fv.iter().enumerate() {
            for &g in &fv[i + 1..] {
                if self.pair_hits(pos, f, g) {
                    self.stats.intersection += 1;
                    return false;
                }
            }
        }
        // ... and against every other face whose box meets one of theirs (candidates from the 1-ring's box, once)
        let boxes: Vec<(V3, V3)> = fv.iter().map(|&f| face_box(pos, self.tris[f as usize])).collect();
        let lo = [0, 1, 2].map(|k| boxes.iter().map(|b| b.0[k]).fold(f64::INFINITY, f64::min));
        let hi = [0, 1, 2].map(|k| boxes.iter().map(|b| b.1[k]).fold(f64::NEG_INFINITY, f64::max));
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.iter_mut().for_each(|s| *s = 0);
            self.epoch = 1;
        }
        for bk in buckets(lo, hi) {
            let Some(l) = self.fhash.get(&bk) else { continue };
            for &g in l {
                if self.stamp[g as usize] == self.epoch {
                    continue;
                }
                self.stamp[g as usize] = self.epoch;
                let tg = self.tris[g as usize];
                if tg.contains(&(v as u32)) {
                    continue;
                }
                let (gl, gh) = face_box(pos, tg);
                for (&f, (fl, fh)) in fv.iter().zip(&boxes) {
                    if (0..3).any(|k| gl[k] > fh[k] || gh[k] < fl[k]) {
                        continue;
                    }
                    if self.pair_hits(pos, f, g) {
                        self.stats.intersection += 1;
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Do faces f and g touch or cross where they should not (rule 4)?
    fn pair_hits(&self, pos: &[V3], f: u32, g: u32) -> bool {
        let (tf, tg) = (self.tris[f as usize], self.tris[g as usize]);
        let p = |v: u32| pos[v as usize];
        let nshared = tf.iter().filter(|x| tg.contains(x)).count();
        match nshared {
            0 => tri_tri([p(tf[0]), p(tf[1]), p(tf[2])], [p(tg[0]), p(tg[1]), p(tg[2])]),
            1 => {
                // rotate both so the shared vertex comes first: (s, a0, a1), (s, b0, b1)
                let i = (0..3).find(|&i| tg.contains(&tf[i])).unwrap_or(0);
                let j = (0..3).find(|&j| tg[j] == tf[i]).unwrap_or(0);
                let (s, a0, a1) = (p(tf[i]), p(tf[(i + 1) % 3]), p(tf[(i + 2) % 3]));
                let (b0, b1) = (p(tg[(j + 1) % 3]), p(tg[(j + 2) % 3]));
                // the other two vertices of one face strictly on one side of the other's plane: they meet only at s
                if one_side([s, b0, b1], &[a0, a1]) || one_side([s, a0, a1], &[b0, b1]) {
                    return false;
                }
                seg_tri(a0, a1, s, b0, b1) || seg_tri(b0, b1, s, a0, a1)
            }
            _ => false,
        }
    }
}

// ------------------------------------------------------------------------------------- tolerant predicates
// Distances in grid units (cells). A proper crossing is decided by raw signs; on top of that anything within
// `TOUCH` of the other element counts as touching, so every exact contact is reported (f64 errors here are ~1e-12
// cells) and near-coplanar neighbours are judged in their plane, not by vanishing volumes.

fn proj(p: V3, k: usize) -> [f64; 2] {
    match k {
        0 => [p[1], p[2]],
        1 => [p[2], p[0]],
        _ => [p[0], p[1]],
    }
}

fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// Distance from x to the segment ab (2D).
fn point_seg2(x: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (ab, ax) = (sub2(b, a), sub2(x, a));
    let l2 = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if l2 > 0.0 { ((ax[0] * ab[0] + ax[1] * ab[1]) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let d = [ax[0] - t * ab[0], ax[1] - t * ab[1]];
    (d[0] * d[0] + d[1] * d[1]).sqrt()
}

/// Segments pq and ab (2D) cross, or come within TOUCH.
fn seg_seg2(p: [f64; 2], q: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    let (d1, d2) = (cross2(sub2(q, p), sub2(a, p)), cross2(sub2(q, p), sub2(b, p)));
    let (d3, d4) = (cross2(sub2(b, a), sub2(p, a)), cross2(sub2(b, a), sub2(q, a)));
    if d1 * d2 < 0.0 && d3 * d4 < 0.0 {
        return true;
    }
    point_seg2(a, p, q) <= TOUCH || point_seg2(b, p, q) <= TOUCH || point_seg2(p, a, b) <= TOUCH || point_seg2(q, a, b) <= TOUCH
}

/// x inside the 2D triangle abc, or within TOUCH of it.
fn in_tri2(x: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let s = cross2(sub2(b, a), sub2(c, a)).signum();
    let inside = [(a, b), (b, c), (c, a)].iter().all(|&(u, v)| s * cross2(sub2(v, u), sub2(x, u)) >= 0.0);
    inside || point_seg2(x, a, b) <= TOUCH || point_seg2(x, b, c) <= TOUCH || point_seg2(x, c, a) <= TOUCH
}

/// Closed segment pq vs closed triangle abc, touching within TOUCH counts.
fn seg_tri(p: V3, q: V3, a: V3, b: V3, c: V3) -> bool {
    let n = cross(sub(b, a), sub(c, a));
    let ln = norm(n);
    if ln.partial_cmp(&1e-300) != Some(std::cmp::Ordering::Greater) {
        return true; // degenerate (the move rules keep faces from becoming so): refuse
    }
    let u = scale(n, 1.0 / ln);
    let (dp, dq) = (dot(u, sub(p, a)), dot(u, sub(q, a)));
    if (dp > TOUCH && dq > TOUCH) || (dp < -TOUCH && dq < -TOUCH) {
        return false;
    }
    let k = (0..3).fold(0, |m, k| if n[k].abs() > n[m].abs() { k } else { m });
    let (a2, b2, c2) = (proj(a, k), proj(b, k), proj(c, k));
    if dp.abs() <= TOUCH && dq.abs() <= TOUCH {
        // (near-)coplanar: in the plane
        let (p2, q2) = (proj(p, k), proj(q, k));
        return in_tri2(p2, a2, b2, c2) || in_tri2(q2, a2, b2, c2) || seg_seg2(p2, q2, a2, b2) || seg_seg2(p2, q2, b2, c2) || seg_seg2(p2, q2, c2, a2);
    }
    // the point where pq meets the plane (an endpoint within TOUCH of the plane counts as that point)
    let x = if dp.abs() <= TOUCH {
        p
    } else if dq.abs() <= TOUCH {
        q
    } else {
        add(p, scale(sub(q, p), dp / (dp - dq)))
    };
    in_tri2(proj(x, k), a2, b2, c2)
}

/// Are all of `pts` farther than TOUCH from the plane of `t`, on one side (then nothing of them touches `t`)?
fn one_side(t: [V3; 3], pts: &[V3]) -> bool {
    let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    let ln = norm(n);
    if ln.partial_cmp(&1e-300) != Some(std::cmp::Ordering::Greater) {
        return false;
    }
    let d = |p: &V3| dot(n, sub(*p, t[0])) / ln;
    pts.iter().all(|p| d(p) > TOUCH) || pts.iter().all(|p| d(p) < -TOUCH)
}

fn tri_tri(a: [V3; 3], b: [V3; 3]) -> bool {
    if one_side(b, &a) || one_side(a, &b) {
        return false;
    }
    (0..3).any(|k| seg_tri(a[k], a[(k + 1) % 3], b[0], b[1], b[2]) || seg_tri(b[k], b[(k + 1) % 3], a[0], a[1], a[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_range_box_enumerates_a_bounded_bucket_span() {
        // before the fix this span was ~1e15 / BUCKET buckets long (take() keeps the red run finite)
        let n = buckets([-1e15, 0.0, 0.0], [1e15, 0.0, 0.0]).take((1 << 21) + 1).count();
        assert_eq!(n, 1 << 21);
    }

    #[test]
    fn tolerant_predicates_count_touches() {
        let o = [0.0; 3];
        let t = [o, [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        assert!(tri_tri(t, [[0.5, 0.5, -1.0], [0.5, 0.5, 1.0], [3.0, 3.0, 0.1]]));
        assert!(tri_tri(t, [[0.1, 0.2, 0.0], [0.5, 0.5, 1.0], [3.0, 3.0, 1.0]]));
        assert!(tri_tri(t, [[0.1, 0.2, 1e-12], [0.5, 0.5, 1.0], [3.0, 3.0, 1.0]]), "a near touch counts");
        assert!(tri_tri(t, [[2.5, 0.0, 0.0], [0.5, 1.5 + 1e-9, 0.0], [3.0, 3.0, 0.0]]), "coplanar, a vertex 1e-9 off an edge");
        // coplanar neighbours of a flat region (sharing nothing, one triangle apart) do not touch
        assert!(!tri_tri([o, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 1.0, 1e-13], [2.0, 1.0, -1e-13], [1.0, 2.0, 0.0]]));
        // a shallow crossing (segment nearly in the plane) is found
        assert!(seg_tri([-1.0, 0.5, 1e-3], [3.0, 0.5, -1e-3], o, [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]));
        assert!(!tri_tri(t, [[0.1, 0.2, 1e-3], [0.5, 0.5, 1.0], [3.0, 3.0, 1.0]]));
        assert!(tri_tri(t, [[0.2, 0.2, 0.0], [0.4, 0.2, 0.0], [0.2, 0.4, 0.0]]), "coplanar, inside");
        assert!(!tri_tri(t, [[1.1, 1.1, 0.0], [2.0, 1.1, 0.0], [1.1, 2.0, 0.0]]), "coplanar, apart");
    }

    /// A fan around vertex 0 (a square pyramid, 4 faces, closed by 2 base faces); moving the apex through the
    /// base turns the faces over: refused whole, refused at 1/2 (the apex on the base: zero area), kept at 1/4.
    #[test]
    fn a_move_through_the_base_backs_off() {
        let mut pos = vec![[0.5, 0.5, 0.8], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let tris = vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [1, 3, 2], [1, 4, 3]];
        let n0: Vec<V3> = tris.iter().map(|t| tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize])).collect();
        let vt = super::super::vertex_faces(pos.len(), &tris);
        let mut g = Guard::new(&pos, &tris, &n0, &vt);
        let r = g.apply(&mut pos, &[Some([0.5, 0.5, -0.8]), None, None, None, None]);
        assert_eq!((r.moved, r.backed_off, r.rejected), (0, 1, 0));
        assert_eq!(pos[0], [0.5, 0.5, 0.4]);
        assert!(r.short[0]);
        let st = g.stats;
        assert_eq!((st.inverted, st.fold + st.near_vertex + st.intersection), (1, 1), "{st:?}");
        let r = g.apply(&mut pos, &[Some([0.5, 0.5, 0.6]), None, None, None, None]);
        assert_eq!(r.moved, 1, "a move that keeps the pyramid is kept");
        // flattening it to height 0.1 makes the base edges folds (normal cos -0.98): refused, 1/2 of it is kept
        let r = g.apply(&mut pos, &[Some([0.5, 0.5, 0.1]), None, None, None, None]);
        assert_eq!((r.moved, r.backed_off), (0, 1), "{:?}", g.stats);
        assert!((pos[0][2] - 0.35).abs() < 1e-12);
    }

    /// Two flat faces on the edge (0,0,0)-(0,1,0); each apex turns its face up by 84 degrees (cos 0.105 to its own
    /// surface-nets normal: rule 1 passes): together they fold to a 12-degree V (normals cos -0.98). Only rule 2
    /// sees it: the second move must back off.
    #[test]
    fn a_fold_is_backed_off() {
        let mut pos = vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.5, 0.0], [1.0, 0.5, 0.0]];
        let tris = vec![[0, 1, 2], [1, 0, 3]];
        let n0: Vec<V3> = tris.iter().map(|t| tri_normal_raw(pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize])).collect();
        assert!(n0.iter().all(|n| n[2] > 0.0));
        let vt = super::super::vertex_faces(pos.len(), &tris);
        let mut g = Guard::new(&pos, &tris, &n0, &vt);
        let (s, c) = 84f64.to_radians().sin_cos();
        let r = g.apply(&mut pos, &[None, None, Some([-c, 0.5, s]), Some([c, 0.5, s])]);
        assert_eq!((r.moved, r.backed_off, r.rejected), (1, 1, 0), "{:?}", g.stats);
        assert!(g.stats.fold > 0);
        let (n1, n2) = (Guard::unit_normal(&pos, tris[0]), Guard::unit_normal(&pos, tris[1]));
        assert!(dot(n1, n2) >= FOLD_COS);
    }

    // ---- review probes (REV-FYM-L4ar): one test per guard rule that no other test pins ----

    fn run_guard(mut p: Vec<V3>, t: Vec<[u32; 3]>, targets: Vec<Option<V3>>) -> (Vec<V3>, GuardStats) {
        let n0: Vec<V3> = t.iter().map(|x| tri_normal_raw(p[x[0] as usize], p[x[1] as usize], p[x[2] as usize])).collect();
        let vt = super::super::vertex_faces(p.len(), &t);
        let mut g = Guard::new(&p, &t, &n0, &vt);
        g.apply(&mut p, &targets);
        (p, g.stats)
    }

    /// closed square pyramid (4 sides + 2 base faces), apex `apex`, base corners `base`, faces oriented outward
    fn pyramid(p: &mut Vec<V3>, t: &mut Vec<[u32; 3]>, apex: V3, base: [V3; 4]) {
        let o = p.len() as u32;
        p.push(apex);
        p.extend(base);
        let c: V3 = [0, 1, 2].map(|k| (apex[k] + base.iter().map(|b| b[k]).sum::<f64>()) / 5.0);
        let mut tri = |a: u32, b: u32, d: u32| {
            let n = tri_normal_raw(p[a as usize], p[b as usize], p[d as usize]);
            let q = p[a as usize];
            let out: f64 = (0..3).map(|k| n[k] * (q[k] - c[k])).sum();
            t.push(if out >= 0.0 { [a, b, d] } else { [a, d, b] });
        };
        for k in 0..4u32 {
            tri(o, o + 1 + k, o + 1 + (k + 1) % 4);
        }
        tri(o + 1, o + 2, o + 3);
        tri(o + 1, o + 3, o + 4);
    }

    /// Rule 3: two spikes face each other; the second apex is sent to 5e-4 cell from the first apex (they share no
    /// face). No other rule fires early enough to hold it, so the vertices must stay 1e-3 cell apart.
    #[test]
    fn near_vertex_rule_keeps_unrelated_vertices_apart() {
        let (mut p, mut t) = (vec![], vec![]);
        pyramid(&mut p, &mut t, [52.0, 50.5, 50.5], [[50.0, 50.0, 50.0], [50.0, 51.0, 50.0], [50.0, 51.0, 51.0], [50.0, 50.0, 51.0]]);
        pyramid(&mut p, &mut t, [53.0, 50.5, 50.5], [[55.0, 50.0, 50.0], [55.0, 51.0, 50.0], [55.0, 51.0, 51.0], [55.0, 50.0, 51.0]]);
        let mut tg = vec![None; p.len()];
        tg[5] = Some([52.0005, 50.5, 50.5]);
        let (q, st) = run_guard(p, t, tg);
        let d = norm2(sub(q[5], q[0])).sqrt();
        assert!(d >= 1e-3, "apexes {d} cells apart (rule 3: >= 1e-3); {st:?}");
        assert!(st.near_vertex > 0, "{st:?}");
    }

    /// Pairs that SHARE a vertex must be tested too: f = (a, v, b) lies in the plane x = y; g = (a, c, d) is flat at
    /// z = 50. v moves down inside f's plane (rule 1 holds), so f would cut g along (t, t, 50) beyond the shared a.
    #[test]
    fn faces_sharing_one_vertex_may_not_cut_each_other() {
        let p = vec![[50.0, 50.0, 50.0], [51.0, 51.0, 51.0], [50.0, 50.0, 55.0], [52.0, 50.0, 50.0], [50.0, 52.0, 50.0]];
        let t = vec![[0, 1, 2], [0, 3, 4]];
        let (q, st) = run_guard(p, t, vec![None, Some([51.0, 51.0, 49.0]), None, None, None]);
        assert!(q[1][2] > 50.0, "v went to z = {} (f crosses g); {st:?}", q[1][2]);
        assert!(st.intersection > 0, "{st:?}");
    }

    /// The face hash must follow committed moves: spike 1 is stretched up 6 cells (its faces enter new buckets), then
    /// spike 2's apex is sent through spike 1's new part at z = 54.5; a stale hash does not see it.
    #[test]
    fn a_committed_move_updates_the_face_hash() {
        let (mut p, mut t) = (vec![], vec![]);
        pyramid(&mut p, &mut t, [50.5, 50.5, 51.0], [[50.0, 50.0, 50.0], [51.0, 50.0, 50.0], [51.0, 51.0, 50.0], [50.0, 51.0, 50.0]]);
        pyramid(&mut p, &mut t, [52.0, 50.5, 54.5], [[53.0, 50.0, 54.0], [53.0, 51.0, 54.0], [53.0, 51.0, 55.0], [53.0, 50.0, 55.0]]);
        let mut tg = vec![None; p.len()];
        tg[0] = Some([50.5, 50.5, 57.0]);
        tg[5] = Some([50.0, 50.5, 54.5]);
        let (q, st) = run_guard(p, t, tg);
        assert_eq!(q[0], [50.5, 50.5, 57.0], "spike 1 must move whole; {st:?}");
        assert!(q[5][0] > 50.7, "spike 2's apex at x = {} crosses spike 1; {st:?}", q[5][0]);
    }
    /// REV-FYM-L4as: f = (s, a0, v) and g = (s, b0, b1) share s; v swings so that g's FAR edge b0b1 pierces f
    /// while f's far edge a0v stays outside g (only the second seg_tri direction sees it).
    #[test]
    fn rev_probe_other_faces_far_edge_pierces_the_moved_face() {
        let p = vec![[50.0, 50.0, 50.0], [60.0, 50.0, 49.0], [60.0, 80.0, 51.0], [51.0, 49.0, 50.0], [51.0, 51.0, 50.0]];
        let t = vec![[0, 1, 2], [0, 3, 4]];
        let (q, st) = run_guard(p, t, vec![None, None, Some([60.0, 50.5, 51.0]), None, None]);
        assert!(q[2][1] > 60.0, "v went to y = {} (g's edge b0b1 pierces f); {st:?}", q[2][1]);
        assert!(st.intersection > 0, "{st:?}");
    }
}
