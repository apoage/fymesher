//! A flat, indexed AABB tree over triangles or segments: closest-point queries (surface projection,
//! feature-line projection, Hausdorff metrics), ray queries (visibility, partner tests) and box queries
//! (fill safety checks).
//!
//! Memory (M1, for 19-31 M triangle inputs): the tree keeps primitive *indices* in original (id) order into one
//! shared position array (mapped from leaf slots via `ids`), and 32-byte nodes with f32 bounds rounded outward
//! (conservative). About 16 B per triangle for primitives + ids, plus ~32 B per 4 triangles of nodes,
//! instead of the M0 `Prim::Tri` copy (72 B per triangle) plus 64-byte f64 nodes.

use crate::math::*;

/// One primitive, materialised on demand (the tree itself stores indices only).
#[derive(Clone, Copy, Debug)]
pub enum Prim {
    Tri(V3, V3, V3),
    Seg(V3, V3),
}

impl Prim {
    pub fn closest(&self, p: V3) -> V3 {
        match *self {
            Prim::Tri(a, b, c) => closest_on_triangle(p, a, b, c),
            Prim::Seg(a, b) => closest_on_segment(p, a, b),
        }
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Node {
    lo: [f32; 3],
    /// leaf: first primitive slot; inner: left child (right child = `b`)
    a: u32,
    hi: [f32; 3],
    /// leaf: one past the last slot with the top bit set; inner: right child
    b: u32,
}

const LEAF_BIT: u32 = 1 << 31;

impl Node {
    #[inline]
    fn is_leaf(&self) -> bool {
        self.b & LEAF_BIT != 0
    }
    #[inline]
    fn range(&self) -> (usize, usize) {
        (self.a as usize, (self.b & !LEAF_BIT) as usize)
    }
}

/// Barycentric half-width of the strip around a triangle's edges where the f32 test of
/// [`Bvh::occluded_world_slack`] defers to the f64 one (covers the f32 rounding error of u, v: ~1e-7 x the
/// coordinates / (the triangle height x |cos| of the incidence angle), so any triangle taller than ~1e-4 x the
/// coordinates at non-grazing incidence).
pub const PREFILTER_BAND: f32 = 1e-2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Hit,
    Miss,
    Ambiguous,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Tri,
    Seg,
}

#[derive(Clone, Debug)]
pub struct Bvh {
    kind: Kind,
    pos: Vec<V3>,
    /// Primitive vertex indices in original (id) order (segments use the first two); slot `s` is `prims[ids[s]]`.
    prims: Vec<[u32; 3]>,
    /// Original primitive id per slot.
    ids: Vec<u32>,
    nodes: Vec<Node>,
    /// Ray-query copy of the triangles in slot order (a, b - a, c - a as f32): leaf tests read contiguous
    /// memory instead of three random position lookups (the visibility pass is memory bound otherwise).
    tri32: Vec<[f32; 9]>,
    /// FYM-BK7f: [`Bvh::parents`], built on first use by [`Bvh::parents_cached`] (the bake's `hint` AO walk) and
    /// then counted in [`Bvh::heap_bytes`]; empty otherwise.
    parents_cache: std::sync::OnceLock<BvhParents>,
    #[cfg(test)]
    _live: live::Token,
}

/// FYM-FIX318 test instrumentation: primitives held by the BVHs alive on this thread, and their high-water mark. A test
/// runs its driver inside a 1-thread rayon pool, so every tree of the run is counted on one thread and other tests
/// running in parallel are not seen.
#[cfg(test)]
pub(crate) mod live {
    use std::cell::Cell;
    thread_local! {
        static LIVE: Cell<usize> = const { Cell::new(0) };
        static HIGH: Cell<usize> = const { Cell::new(0) };
        static MARK: Cell<Option<usize>> = const { Cell::new(None) };
    }
    #[derive(Debug)]
    pub(crate) struct Token(usize);
    impl Token {
        pub(crate) fn new(n: usize) -> Self {
            let l = LIVE.get() + n;
            LIVE.set(l);
            HIGH.set(HIGH.get().max(l));
            Token(n)
        }
    }
    impl Clone for Token {
        fn clone(&self) -> Self {
            Token::new(self.0)
        }
    }
    impl Drop for Token {
        fn drop(&mut self) {
            LIVE.set(LIVE.get().saturating_sub(self.0));
        }
    }
    pub(crate) fn reset() {
        HIGH.set(LIVE.get());
        MARK.set(None);
    }
    pub(crate) fn high_water() -> usize {
        HIGH.get()
    }
    /// Remember how many primitives are live right now (the largest of the marks since the reset).
    pub(crate) fn mark() {
        MARK.set(Some(MARK.get().map_or(LIVE.get(), |m| m.max(LIVE.get()))));
    }
    pub(crate) fn marked() -> Option<usize> {
        MARK.get()
    }
}

/// Result of a closest-point query.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub point: V3,
    pub prim: u32,
    pub dist2: f64,
}

/// Result of a ray query.
#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub t: f64,
    pub prim: u32,
}

const LEAF: usize = 4;
/// FYM-BK7: the most rays one [`Bvh::occluded_packet`] call takes (one bit each in the returned mask; the bake's
/// default is 16 hemisphere rays per subsample).
pub const PACKET_MAX: usize = 16;

/// FYM-BK7: a packet's rays as structure of arrays (direction and `1 / direction` per axis, f32).
struct Lanes {
    d: [[f32; PACKET_MAX]; 3],
    inv: [[f32; PACKET_MAX]; 3],
}

/// FYM-BK7: squared distance from `o` to the centre of a node box (traversal order of the packet walk only).
#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn centre_dist2(n: &Node, o: [f32; 3]) -> f32 {
    let mut d2 = 0.0f32;
    for k in 0..3 {
        let c = 0.5 * (n.lo[k] + n.hi[k]) - o[k];
        d2 += c * c;
    }
    d2
}

/// FYM-BK7: [`Bvh::ray_box`]'s slab test for every lane at once, branch-free so it vectorises; each lane runs the same
/// f32 operations in the same order as the scalar test (the origin terms `lo - o`, `hi - o` are the same for every
/// lane), so each bit equals `ray_box(..).is_some()` for that ray.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn box_lanes(n: &Node, o: [f32; 3], ln: &Lanes, tmin: f32, tmax: f32) -> u32 {
    let lo = [n.lo[0] - o[0], n.lo[1] - o[1], n.lo[2] - o[2]];
    let hi = [n.hi[0] - o[0], n.hi[1] - o[1], n.hi[2] - o[2]];
    let mut t0 = [tmin; PACKET_MAX];
    let mut t1 = [tmax; PACKET_MAX];
    for k in 0..3 {
        for i in 0..PACKET_MAX {
            let a = lo[k] * ln.inv[k][i];
            let b = hi[k] * ln.inv[k][i];
            let lt = a < b;
            let near = if lt { a } else { b };
            let far = if lt { b } else { a };
            // NaN (0 * inf on a flat box edge) must not shrink the interval
            t0[i] = if near > t0[i] { near } else { t0[i] };
            t1[i] = if far < t1[i] { far } else { t1[i] };
        }
    }
    let mut out = 0u32;
    for i in 0..PACKET_MAX {
        out |= u32::from(t0[i] <= t1[i] * 1.000_001 + 1e-7) << i;
    }
    out
}

/// FYM-BK7: [`Bvh::ray_tri32_opt`] (slack 0) for every lane at once: `(hit, defer)` masks, `hit` = `Some(true)`,
/// `defer` = `None` (f32 overflow: the caller runs the f64 test). The lane-independent terms (`s = o - a`,
/// `q = s x e1`, `e2 . q`) are the scalar test's own sub-expressions, every lane term is computed with the same
/// operations in the same order, and the early returns of the scalar test become the same decision tree on masks.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn tri_lanes(o: [f32; 3], ln: &Lanes, t: &[f32; 9], tmin: f32, tmax: f32) -> (u32, u32) {
    let (e1, e2) = ([t[3], t[4], t[5]], [t[6], t[7], t[8]]);
    let s = [o[0] - t[0], o[1] - t[1], o[2] - t[2]];
    let q = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]];
    let e2q = e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2];
    let mut hit = [false; PACKET_MAX];
    let mut defer = [false; PACKET_MAX];
    for i in 0..PACKET_MAX {
        let d = [ln.d[0][i], ln.d[1][i], ln.d[2][i]];
        let p = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
        let det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
        let inv = 1.0 / det;
        let u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
        let v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
        let tt = e2q * inv;
        // the scalar test's sequence of exits, as masks (slack 0: `-slack` = -0.0, `1 + slack` = 1.0)
        let det_ok = det.is_finite();
        let det_nz = det != 0.0;
        let u_ok = u.is_finite();
        let u_in = (-0.0f32..=1.0).contains(&u);
        let v_ok = v.is_finite();
        let v_in = !(v < -0.0 || u + v > 1.0);
        let t_ok = tt.is_finite();
        let reach_u = det_ok & det_nz;
        let reach_v = reach_u & u_ok & u_in;
        let reach_t = reach_v & v_ok & v_in;
        defer[i] = !det_ok | (reach_u & !u_ok) | (reach_v & !v_ok) | (reach_t & !t_ok);
        hit[i] = reach_t & t_ok & (tt > tmin && tt < tmax);
    }
    let (mut h, mut f) = (0u32, 0u32);
    for i in 0..PACKET_MAX {
        h |= u32::from(hit[i]) << i;
        f |= u32::from(defer[i]) << i;
    }
    (h, f)
}

/// FYM-C3: parent per node of a [`Bvh`] (root: `u32::MAX`) and the tree depth ([`Bvh::parents`]).
#[derive(Clone, Debug)]
pub struct BvhParents {
    parent: Vec<u32>,
    max_depth: u32,
}

impl BvhParents {
    /// The `up`-th ancestor of node `n` (stops at the root, id 0).
    #[inline]
    fn ancestor(&self, mut n: u32, up: u32) -> u32 {
        for _ in 0..up {
            let p = self.parent[n as usize];
            if p == u32::MAX {
                break;
            }
            n = p;
        }
        n
    }
    pub fn heap_bytes(&self) -> usize {
        self.parent.len() * 4
    }
}

/// FYM-PERF350: lanes of one [`WideBvh`] node.
const WIDE: usize = 8;

#[derive(Clone, Debug)]
#[repr(C, align(32))]
struct WideNode {
    lo: [[f32; WIDE]; 3],
    hi: [[f32; WIDE]; 3],
    /// inner lane: index of a wide node; leaf lane: [`LEAF_BIT`] | index of the leaf in [`Bvh::nodes`]
    child: [u32; WIDE],
    /// bit i = lane i is used
    used: u32,
}

/// FYM-PERF350: the upper levels of a triangle [`Bvh`] collapsed 8 wide ([`Bvh::wide`], [`Bvh::occluded_wide`]), after
/// Wald, Benthin and Boulos 2008, "Getting rid of packets" (one ray against several boxes at once). The leaves are the
/// binary tree's own.
#[derive(Clone, Debug)]
pub struct WideBvh {
    nodes: Vec<WideNode>,
}

impl WideBvh {
    pub fn heap_bytes(&self) -> usize {
        self.nodes.len() * std::mem::size_of::<WideNode>()
    }
}

enum Walk {
    Hit(u32),
    Miss,
    Overflow,
}

#[inline]
fn down(x: f64) -> f32 {
    let f = x as f32;
    if (f as f64) > x {
        f.next_down()
    } else {
        f
    }
}
#[inline]
fn up(x: f64) -> f32 {
    let f = x as f32;
    if (f as f64) < x {
        f.next_up()
    } else {
        f
    }
}

/// Exact node count of the median-split build over `n` primitives (sizes at one depth differ by at most 1).
fn count_nodes(n: usize) -> usize {
    let mut level = std::collections::BTreeMap::new();
    level.insert(n, 1usize);
    let mut total = 0;
    while !level.is_empty() {
        let mut next = std::collections::BTreeMap::new();
        for (&sz, &c) in &level {
            total += c;
            if sz > LEAF {
                *next.entry(sz / 2).or_insert(0) += c;
                *next.entry(sz - sz / 2).or_insert(0) += c;
            }
        }
        level = next;
    }
    total
}

impl Bvh {
    /// Build over triangles `tris` of `pos` (both taken by value; nothing else is copied).
    pub fn from_parts(pos: Vec<V3>, tris: Vec<[u32; 3]>) -> Self {
        Self::build_kind(Kind::Tri, pos, tris)
    }
    pub fn from_mesh(m: &crate::TriMesh) -> Self {
        Self::from_parts(m.positions.clone(), m.triangles.clone())
    }
    pub fn from_segments(segs: &[(V3, V3)]) -> Self {
        let mut pos = Vec::with_capacity(2 * segs.len());
        let mut prims = Vec::with_capacity(segs.len());
        for (i, &(a, b)) in segs.iter().enumerate() {
            pos.push(a);
            pos.push(b);
            prims.push([2 * i as u32, 2 * i as u32 + 1, 0]);
        }
        Self::build_kind(Kind::Seg, pos, prims)
    }
    fn build_kind(kind: Kind, pos: Vec<V3>, prims: Vec<[u32; 3]>) -> Self {
        let n = prims.len();
        let mut bvh = Bvh { kind, pos, prims, ids: (0..n as u32).collect(), nodes: Vec::new(), tri32: Vec::new(), parents_cache: std::sync::OnceLock::new(), #[cfg(test)] _live: live::Token::new(n) };
        if n > 0 {
            let np = if kind == Kind::Tri { 3 } else { 2 };
            // per-primitive f32 boxes (outward-rounded); the build sorts slots, not boxes
            let boxes: Vec<([f32; 3], [f32; 3])> = bvh
                .prims
                .iter()
                .map(|t| {
                    let mut lo = [f64::INFINITY; 3];
                    let mut hi = [f64::NEG_INFINITY; 3];
                    for &v in &t[..np] {
                        let p = bvh.pos[v as usize];
                        for k in 0..3 {
                            lo[k] = lo[k].min(p[k]);
                            hi[k] = hi[k].max(p[k]);
                        }
                    }
                    (lo.map(down), hi.map(up))
                })
                .collect();
            bvh.nodes.reserve_exact(count_nodes(n));
            let mut ids = std::mem::take(&mut bvh.ids);
            bvh.build(&boxes, &mut ids, 0, n);
            bvh.ids = ids;
            // FYM-FIX318 (memory): the build is done; 24 bytes per primitive go back before the ray copy is made
            drop(boxes);
            debug_assert_eq!(bvh.nodes.len(), bvh.nodes.capacity());
            if kind == Kind::Tri {
                let pos = &bvh.pos;
                bvh.tri32 = bvh
                    .ids
                    .iter()
                    .map(|&i| {
                        let t = &bvh.prims[i as usize];
                        let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
                        let (e1, e2) = (sub(b, a), sub(c, a));
                        [a[0] as f32, a[1] as f32, a[2] as f32, e1[0] as f32, e1[1] as f32, e1[2] as f32, e2[0] as f32, e2[1] as f32, e2[2] as f32]
                    })
                    .collect();
            }
        }
        bvh
    }
    pub fn is_empty(&self) -> bool {
        self.prims.is_empty()
    }
    pub fn len(&self) -> usize {
        self.prims.len()
    }
    /// Approximate heap size in bytes (by length, not capacity: the same figure whether the vectors were moved in or copied).
    /// FYM-BK7f: includes the parent table once [`Bvh::parents_cached`] has built it.
    pub fn heap_bytes(&self) -> usize {
        self.pos.len() * 24 + self.prims.len() * 12 + self.ids.len() * 4 + self.nodes.len() * 32
            + self.tri32.len() * 36
            + self.parents_cache.get().map_or(0, BvhParents::heap_bytes)
    }
    pub fn positions(&self) -> &[V3] {
        &self.pos
    }
    /// The primitives' vertex indices in original (id) order.
    pub fn tris(&self) -> &[[u32; 3]] {
        &self.prims
    }
    /// Give back the position and primitive arrays (original order), dropping the tree.
    pub fn into_parts(self) -> (Vec<V3>, Vec<[u32; 3]>) {
        (self.pos, self.prims)
    }
    #[inline]
    fn slot_prim(&self, s: usize) -> Prim {
        let t = self.prims[self.ids[s] as usize];
        match self.kind {
            Kind::Tri => Prim::Tri(self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]),
            Kind::Seg => Prim::Seg(self.pos[t[0] as usize], self.pos[t[1] as usize]),
        }
    }
    /// Primitive by its original id (linear search over slots is avoided: ids are a permutation).
    pub fn prim(&self, id: u32) -> Prim {
        let t = self.prims[id as usize];
        match self.kind {
            Kind::Tri => Prim::Tri(self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]),
            Kind::Seg => Prim::Seg(self.pos[t[0] as usize], self.pos[t[1] as usize]),
        }
    }
    fn build(&mut self, boxes: &[([f32; 3], [f32; 3])], ids: &mut [u32], s: usize, e: usize) -> u32 {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &i in &ids[s..e] {
            let (l, h) = boxes[i as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(l[k]);
                hi[k] = hi[k].max(h[k]);
            }
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(Node { lo, a: s as u32, hi, b: e as u32 | LEAF_BIT });
        if e - s <= LEAF {
            return id;
        }
        // split at the median of the centroids along the longest axis of the centroid box
        let mut clo = [f32::INFINITY; 3];
        let mut chi = [f32::NEG_INFINITY; 3];
        for &i in &ids[s..e] {
            let (l, h) = boxes[i as usize];
            for k in 0..3 {
                let c = l[k] + h[k];
                clo[k] = clo[k].min(c);
                chi[k] = chi[k].max(c);
            }
        }
        let ext = [chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] { 0 } else if ext[1] >= ext[2] { 1 } else { 2 };
        let m = (s + e) / 2;
        let c = |i: &u32| {
            let (l, h) = boxes[*i as usize];
            l[axis] + h[axis]
        };
        // ties broken by id: the tree (and every query result) is deterministic
        ids[s..e].select_nth_unstable_by(m - s, |x, y| c(x).total_cmp(&c(y)).then(x.cmp(y)));
        let l = self.build(boxes, ids, s, m);
        let r = self.build(boxes, ids, m, e);
        let n = &mut self.nodes[id as usize];
        n.a = l;
        n.b = r;
        id
    }
    #[inline]
    fn box_dist2(n: &Node, p: V3) -> f64 {
        let mut d = 0.0;
        for k in 0..3 {
            let (l, h) = (n.lo[k] as f64, n.hi[k] as f64);
            let v = if p[k] < l { l - p[k] } else if p[k] > h { p[k] - h } else { 0.0 };
            d += v * v;
        }
        d
    }
    pub fn closest(&self, p: V3) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best = Hit { point: p, prim: u32::MAX, dist2: f64::INFINITY };
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(i) = stack.pop() {
            let n = &self.nodes[i as usize];
            if Self::box_dist2(n, p) >= best.dist2 {
                continue;
            }
            if n.is_leaf() {
                let (s, e) = n.range();
                for slot in s..e {
                    let q = self.slot_prim(slot).closest(p);
                    let d = dist2(p, q);
                    if d < best.dist2 || (d == best.dist2 && self.ids[slot] < best.prim) {
                        best = Hit { point: q, prim: self.ids[slot], dist2: d };
                    }
                }
            } else {
                let (l, r) = (n.a, n.b);
                let (dl, dr) = (Self::box_dist2(&self.nodes[l as usize], p), Self::box_dist2(&self.nodes[r as usize], p));
                if dl < dr {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
        // FYM-D4: a query that matched no primitive (a non-finite point: every distance is NaN or the root box is
        // infinitely far) returns None; the `u32::MAX` start value must never reach a caller as a primitive id
        // (`quad_hardsurface` on a noise-free 207k-face fandisk indexed a face list with it: rc 101)
        (best.prim != u32::MAX).then_some(best)
    }

    /// Closest point on a triangle whose unit face normal satisfies `dot(n_tri, unit(normal)) >= min_cos`,
    /// within squared distance `max_dist2`. Prevents thin-wall back-projection onto the opposite side.
    pub fn closest_oriented(&self, p: V3, normal: V3, min_cos: f64, max_dist2: f64) -> Option<Hit> {
        if self.nodes.is_empty() || self.kind != Kind::Tri {
            return None;
        }
        let nn = norm(normal);
        if nn <= 1e-300 {
            return None;
        }
        let n_unit = scale(normal, 1.0 / nn);
        let mut best = Hit { point: p, prim: u32::MAX, dist2: max_dist2 };
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(i) = stack.pop() {
            let n = &self.nodes[i as usize];
            if Self::box_dist2(n, p) > best.dist2 {
                continue;
            }
            if n.is_leaf() {
                let (s, e) = n.range();
                for slot in s..e {
                    let t = self.prims[self.ids[slot] as usize];
                    let (a, b, c) = (self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]);
                    let raw = tri_normal_raw(a, b, c);
                    let rl = norm(raw);
                    if rl <= 1e-300 || dot(raw, n_unit) < min_cos * rl {
                        continue;
                    }
                    let q = closest_on_triangle(p, a, b, c);
                    let d = dist2(p, q);
                    let better = if best.prim == u32::MAX {
                        d <= best.dist2
                    } else {
                        d < best.dist2 || (d == best.dist2 && self.ids[slot] < best.prim)
                    };
                    if better {
                        best = Hit { point: q, prim: self.ids[slot], dist2: d };
                    }
                }
            } else {
                let (l, r) = (n.a, n.b);
                let (dl, dr) = (Self::box_dist2(&self.nodes[l as usize], p), Self::box_dist2(&self.nodes[r as usize], p));
                if dl < dr {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
        (best.prim != u32::MAX).then_some(best)
    }

    /// Closest point on a segment whose direction satisfies `|dot(seg_dir, unit(tangent))| >= min_abs_cos`,
    /// within squared distance `max_dist2`. Prevents feature vertices jumping onto unrelated feature chains.
    pub fn closest_segment_aligned(&self, p: V3, tangent: V3, min_abs_cos: f64, max_dist2: f64) -> Option<Hit> {
        if self.nodes.is_empty() || self.kind != Kind::Seg {
            return None;
        }
        let tn = norm(tangent);
        if tn <= 1e-300 {
            return None;
        }
        let t_unit = scale(tangent, 1.0 / tn);
        let mut best = Hit { point: p, prim: u32::MAX, dist2: max_dist2 };
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(i) = stack.pop() {
            let n = &self.nodes[i as usize];
            if Self::box_dist2(n, p) > best.dist2 {
                continue;
            }
            if n.is_leaf() {
                let (s, e) = n.range();
                for slot in s..e {
                    let t = self.prims[self.ids[slot] as usize];
                    let (a, b) = (self.pos[t[0] as usize], self.pos[t[1] as usize]);
                    let seg = sub(b, a);
                    let sl = norm(seg);
                    if sl <= 1e-300 || dot(seg, t_unit).abs() < min_abs_cos * sl {
                        continue;
                    }
                    let q = closest_on_segment(p, a, b);
                    let d = dist2(p, q);
                    let better = if best.prim == u32::MAX {
                        d <= best.dist2
                    } else {
                        d < best.dist2 || (d == best.dist2 && self.ids[slot] < best.prim)
                    };
                    if better {
                        best = Hit { point: q, prim: self.ids[slot], dist2: d };
                    }
                }
            } else {
                let (l, r) = (n.a, n.b);
                let (dl, dr) = (Self::box_dist2(&self.nodes[l as usize], p), Self::box_dist2(&self.nodes[r as usize], p));
                if dl < dr {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
        (best.prim != u32::MAX).then_some(best)
    }

    /// Slab test against a node; returns the entry distance or None.
    #[inline]
    fn ray_box(n: &Node, o: [f32; 3], inv: [f32; 3], tmin: f32, tmax: f32) -> Option<f32> {
        let mut t0 = tmin;
        let mut t1 = tmax;
        for k in 0..3 {
            let a = (n.lo[k] - o[k]) * inv[k];
            let b = (n.hi[k] - o[k]) * inv[k];
            let (near, far) = if a < b { (a, b) } else { (b, a) };
            // NaN (0 * inf on a flat box edge) must not shrink the interval
            if near > t0 {
                t0 = near;
            }
            if far < t1 {
                t1 = far;
            }
        }
        // small slack: boxes are f32, the triangle test is f64
        (t0 <= t1 * 1.000_001 + 1e-7).then_some(t0)
    }

    /// Möller-Trumbore in f64. Returns t in (tmin, tmax).
    #[inline]
    fn ray_tri(o: V3, d: V3, a: V3, b: V3, c: V3, tmin: f64, tmax: f64) -> Option<f64> {
        let e1 = sub(b, a);
        let e2 = sub(c, a);
        let p = cross(d, e2);
        let det = dot(e1, p);
        if det.abs() < 1e-300 {
            return None;
        }
        let inv = 1.0 / det;
        let s = sub(o, a);
        let u = dot(s, p) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = cross(s, e1);
        let v = dot(d, q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = dot(e2, q) * inv;
        (t > tmin && t < tmax).then_some(t)
    }

    fn ray_setup(o: V3, d: V3) -> ([f32; 3], [f32; 3]) {
        let of = [o[0] as f32, o[1] as f32, o[2] as f32];
        let inv = [1.0 / d[0] as f32, 1.0 / d[1] as f32, 1.0 / d[2] as f32];
        (of, inv)
    }

    /// FYM-BK7: [`Bvh::occluded`]`(o, dirs[i], 0.0, tmax)` for up to [`PACKET_MAX`] rays sharing the origin `o`, as a
    /// bit mask (bit i = ray i blocked). One walk for the whole packet (Wald, Slusallek, Benthin and Wagner 2001,
    /// "Interactive rendering with coherent ray tracing": packet traversal): a node is visited with the mask of the
    /// rays that passed every ancestor box, each ray's box and triangle tests are exactly the f32 / f64 tests
    /// [`Bvh::occluded`] applies to it, and a ray leaves the packet once blocked. Each ray's answer is the OR of the
    /// same per-triangle tests over the same reachable triangles, so it equals [`Bvh::occluded`] bit for bit (walk
    /// order does not change an OR). On a traversal-stack overflow the still-open rays take [`Bvh::occluded`] itself.
    pub fn occluded_packet(&self, o: V3, dirs: &[V3], tmax: f64) -> u32 {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the CPU supports AVX2 (checked just above at run time).
                return unsafe { self.occluded_packet_avx2(o, dirs, tmax) };
            }
        }
        self.occluded_packet_impl(o, dirs, tmax)
    }

    /// [`Bvh::occluded_packet`] compiled for the build's baseline ISA (the same function body; for tests / timing).
    pub fn occluded_packet_base(&self, o: V3, dirs: &[V3], tmax: f64) -> u32 {
        self.occluded_packet_impl(o, dirs, tmax)
    }

    /// The same body compiled with 8-wide AVX2 lanes. Only `avx2` is enabled (not `fma`), so every lane runs the same
    /// IEEE f32 operations (no fused multiply-add) and gives the same bits as the baseline build.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn occluded_packet_avx2(&self, o: V3, dirs: &[V3], tmax: f64) -> u32 {
        self.occluded_packet_impl(o, dirs, tmax)
    }

    #[inline(always)]
    fn occluded_packet_impl(&self, o: V3, dirs: &[V3], tmax: f64) -> u32 {
        let n = dirs.len();
        assert!(n <= PACKET_MAX, "occluded_packet: {n} rays > {PACKET_MAX}");
        if n == 0 || self.nodes.is_empty() || self.kind != Kind::Tri {
            return 0;
        }
        let all: u32 = (1u32 << n) - 1;
        let of = [o[0] as f32, o[1] as f32, o[2] as f32];
        let (tminf, tmaxf) = (0.0f32, if tmax.is_finite() { tmax as f32 } else { f32::INFINITY });
        // per-ray setup exactly as `ray_setup` / `occluded_slack` (structure of arrays; unused lanes are masked off)
        let mut ln = Lanes { d: [[1.0; PACKET_MAX]; 3], inv: [[1.0; PACKET_MAX]; 3] };
        for (i, d) in dirs.iter().enumerate() {
            for k in 0..3 {
                ln.inv[k][i] = 1.0 / d[k] as f32;
                ln.d[k][i] = d[k] as f32;
            }
        }
        let mut done = 0u32; // rays with a final answer (blocked, or resolved by the overflow fallback)
        let mut blocked = 0u32;
        let root = all & box_lanes(&self.nodes[0], of, &ln, tminf, tmaxf);
        if root == 0 {
            return 0;
        }
        let mut stack = [(0u32, 0u32); 96];
        stack[0] = (0, root);
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let (ni, m0) = stack[sp];
            let mut m = m0 & !done;
            if m == 0 {
                continue;
            }
            let nd = &self.nodes[ni as usize];
            if nd.is_leaf() {
                let (s, e) = nd.range();
                for (k, t) in self.tri32[s..e].iter().enumerate() {
                    let (hit, defer) = tri_lanes(of, &ln, t, tminf, tmaxf);
                    let mut newly = hit & m;
                    // the lanes whose f32 test overflowed take the f64 test, as in `occluded_slack`
                    let mut mm = defer & m & !hit;
                    while mm != 0 {
                        let i = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        let p = self.prims[self.ids[s + k] as usize];
                        let (a, b, c) = (self.pos[p[0] as usize], self.pos[p[1] as usize], self.pos[p[2] as usize]);
                        if Self::ray_tri_bary_slack(o, dirs[i], a, b, c, 0.0, tmax, 0.0) {
                            newly |= 1 << i;
                        }
                    }
                    blocked |= newly;
                    done |= newly;
                    m &= !newly;
                    if m == 0 {
                        break;
                    }
                }
                if done == all {
                    break;
                }
            } else {
                let (l, r) = (nd.a, nd.b);
                let (nl, nr) = (&self.nodes[l as usize], &self.nodes[r as usize]);
                let ml = m & box_lanes(nl, of, &ln, tminf, tmaxf);
                let mr = m & box_lanes(nr, of, &ln, tminf, tmaxf);
                // any-hit: walk first the child whose box centre is nearer the shared origin (near occluders end
                // rays early). Order only: each ray's answer is an OR, the same in any order.
                let (first, fm, second, sm) =
                    if centre_dist2(nl, of) <= centre_dist2(nr, of) { (l, ml, r, mr) } else { (r, mr, l, ml) };
                if sp + 2 > stack.len() {
                    for (i, &d) in dirs.iter().enumerate() {
                        if m & (1 << i) != 0 {
                            if self.occluded(o, d, 0.0, tmax) {
                                blocked |= 1 << i;
                            }
                            done |= 1 << i;
                        }
                    }
                    continue;
                }
                if sm != 0 {
                    stack[sp] = (second, sm);
                    sp += 1;
                }
                if fm != 0 {
                    stack[sp] = (first, fm);
                    sp += 1;
                }
            }
        }
        blocked
    }

    /// Is anything hit along o + t d, t in (tmin, tmax)? (triangles only)
    pub fn occluded(&self, o: V3, d: V3, tmin: f64, tmax: f64) -> bool {
        self.occluded_slack(o, d, tmin, tmax, 0.0)
    }

    /// [`Bvh::occluded`] with every triangle grown by `slack` in barycentric units (u, v >= -slack, u + v <= 1 + slack).
    /// The f32 test is not watertight: a ray through an edge (or vertex) shared by two triangles can miss both by
    /// rounding and slip through a closed surface. A small slack (visibility uses 1e-5) closes those cracks; it can
    /// only add hits within that margin outside a triangle. `slack = 0.0` is exactly `occluded`.
    pub fn occluded_slack(&self, o: V3, d: V3, tmin: f64, tmax: f64, slack: f32) -> bool {
        if self.nodes.is_empty() || self.kind != Kind::Tri {
            return false;
        }
        let (of, inv) = Self::ray_setup(o, d);
        let df = [d[0] as f32, d[1] as f32, d[2] as f32];
        let (tminf, tmaxf) = (tmin as f32, if tmax.is_finite() { tmax as f32 } else { f32::INFINITY });
        let root = &self.nodes[0];
        if Self::ray_box(root, of, inv, tminf, tmaxf).is_none() {
            return false;
        }
        let mut stack = [0u32; 96];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let n = &self.nodes[stack[sp] as usize];
            if n.is_leaf() {
                let (s, e) = n.range();
                for (k, t) in self.tri32[s..e].iter().enumerate() {
                    match Self::ray_tri32_opt(of, df, t, tminf, tmaxf, slack) {
                        Some(true) => return true,
                        Some(false) => {}
                        None => {
                            let p = self.prims[self.ids[s + k] as usize];
                            let (a, b, c) = (self.pos[p[0] as usize], self.pos[p[1] as usize], self.pos[p[2] as usize]);
                            if Self::ray_tri_bary_slack(o, d, a, b, c, tmin, tmax, slack as f64) {
                                return true;
                            }
                        }
                    }
                }
            } else {
                // test both children here, push the hit ones, near last (popped first)
                let (l, r) = (n.a, n.b);
                let hl = Self::ray_box(&self.nodes[l as usize], of, inv, tminf, tmaxf);
                let hr = Self::ray_box(&self.nodes[r as usize], of, inv, tminf, tmaxf);
                if sp + 2 > stack.len() {
                    return self.first_hit(o, d, tmin, tmax).is_some();
                }
                match (hl, hr) {
                    (Some(tl), Some(tr)) => {
                        let (near, far) = if tl <= tr { (l, r) } else { (r, l) };
                        stack[sp] = far;
                        stack[sp + 1] = near;
                        sp += 2;
                    }
                    (Some(_), None) => {
                        stack[sp] = l;
                        sp += 1;
                    }
                    (None, Some(_)) => {
                        stack[sp] = r;
                        sp += 1;
                    }
                    _ => {}
                }
            }
        }
        false
    }

    /// FYM-BK7f: [`Bvh::parents`] kept inside this `Bvh` (built once, on the first call; thread-safe) and counted in
    /// [`Bvh::heap_bytes`] from then on.
    pub fn parents_cached(&self) -> &BvhParents {
        self.parents_cache.get_or_init(|| self.parents())
    }

    /// FYM-C3: the parent of every node and the tree's depth, for [`Bvh::occluded_hinted`].
    pub fn parents(&self) -> BvhParents {
        let mut parent = vec![u32::MAX; self.nodes.len()];
        let mut depth = vec![0u32; self.nodes.len()];
        let mut max_depth = 0u32;
        // nodes are stored in pre-order (a child's index is larger than its parent's): one forward sweep
        for i in 0..self.nodes.len() {
            let n = &self.nodes[i];
            max_depth = max_depth.max(depth[i]);
            if !n.is_leaf() {
                for c in [n.a, n.b] {
                    parent[c as usize] = i as u32;
                    depth[c as usize] = depth[i] + 1;
                }
            }
        }
        BvhParents { parent, max_depth }
    }

    /// Exactly [`Bvh::occluded`]`(o, d, 0.0, f64::INFINITY)` (the same boolean for every ray: it is the OR of the
    /// same per-triangle tests over the triangles whose every ancestor box the ray passes, and that OR does not depend
    /// on the order the tree is walked in), walked faster for bundles of rays from one origin (FYM-C3).
    ///
    /// `hint` is a node id (`u32::MAX` = none) where an earlier ray of the bundle was blocked. The subtree under the
    /// hint is walked first; a hit there counts only when every ancestor box of the hint passes the same slab test the
    /// full walk applies (so the hit triangle is one the full walk reaches). Without a hit the full walk runs, as
    /// [`Bvh::occluded`] does. On a hit, `hint` becomes the `up`-th ancestor of the hit leaf. This is occluder
    /// caching (the "shadow cache" of Haines and Greenberg 1986, "The light buffer", for one origin and many
    /// directions) restricted to a test that cannot change the answer. When the tree is too deep for the fixed
    /// traversal stack (never for median splits below 2^90 triangles) it is [`Bvh::occluded`] itself.
    pub fn occluded_hinted(&self, par: &BvhParents, o: V3, d: V3, hint: &mut u32, up: u32) -> bool {
        self.occluded_hinted_tmax(par, o, d, f64::INFINITY, hint, up)
    }

    /// [`Bvh::occluded_hinted`] for a finite ray: exactly [`Bvh::occluded`]`(o, d, 0.0, tmax)` (same argument: the
    /// answer is an OR over the per-triangle tests of the triangles the full walk reaches, whatever the walk order;
    /// the hint walk applies the same slab tests with the same `tmax`). FYM-BK7: the bake's AO / bent-normal rays.
    pub fn occluded_hinted_tmax(&self, par: &BvhParents, o: V3, d: V3, tmax: f64, hint: &mut u32, up: u32) -> bool {
        if par.max_depth + 2 >= 96 || par.parent.len() != self.nodes.len() {
            return self.occluded(o, d, 0.0, tmax);
        }
        if self.nodes.is_empty() || self.kind != Kind::Tri {
            return false;
        }
        let (of, inv) = Self::ray_setup(o, d);
        let df = [d[0] as f32, d[1] as f32, d[2] as f32];
        // the same conversion as `occluded_slack`
        let (tminf, tmaxf) = (0.0f32, if tmax.is_finite() { tmax as f32 } else { f32::INFINITY });
        if Self::ray_box(&self.nodes[0], of, inv, tminf, tmaxf).is_none() {
            return false;
        }
        let h = *hint;
        if h != u32::MAX && h != 0 && (h as usize) < self.nodes.len() {
            let mut ok = true;
            let mut x = h;
            while x != 0 {
                if Self::ray_box(&self.nodes[x as usize], of, inv, tminf, tmaxf).is_none() {
                    ok = false;
                    break;
                }
                x = par.parent[x as usize];
            }
            if ok {
                if let Walk::Hit(leaf) = self.walk_occluded(h, o, d, of, df, inv, tmax) {
                    *hint = par.ancestor(leaf, up);
                    return true;
                }
            }
        }
        match self.walk_occluded(0, o, d, of, df, inv, tmax) {
            Walk::Hit(leaf) => {
                *hint = par.ancestor(leaf, up);
                true
            }
            Walk::Miss => false,
            Walk::Overflow => self.first_hit(o, d, 0.0, tmax).is_some(),
        }
    }

    /// FYM-PERF350: the 8-wide form of this tree for [`Bvh::occluded_wide`]; `None` when there is nothing to collapse
    /// (not triangles, a single leaf) or a box is not finite.
    pub fn wide(&self) -> Option<WideBvh> {
        let finite = |n: &Node| n.lo.iter().chain(&n.hi).all(|x| x.is_finite());
        if self.kind != Kind::Tri || self.nodes.first().is_none_or(Node::is_leaf) || !self.nodes.iter().all(finite) {
            return None;
        }
        let area = |i: u32| {
            let n = &self.nodes[i as usize];
            let d = [n.hi[0] - n.lo[0], n.hi[1] - n.lo[1], n.hi[2] - n.lo[2]];
            d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
        };
        let empty = WideNode { lo: [[0.0; WIDE]; 3], hi: [[0.0; WIDE]; 3], child: [0; WIDE], used: 0 };
        let mut nodes = vec![empty.clone()];
        // (binary inner node, its wide slot)
        let mut todo = vec![(0u32, 0usize)];
        while let Some((bin, slot)) = todo.pop() {
            let mut lanes = [0u32; WIDE];
            let mut k = 2;
            (lanes[0], lanes[1]) = (self.nodes[bin as usize].a, self.nodes[bin as usize].b);
            // open the inner lane with the largest box until eight lanes are used or only leaves are left
            while k < WIDE {
                let Some(i) = (0..k)
                    .filter(|&i| !self.nodes[lanes[i] as usize].is_leaf())
                    .max_by(|&i, &j| area(lanes[i]).total_cmp(&area(lanes[j])))
                else {
                    break;
                };
                let n = &self.nodes[lanes[i] as usize];
                (lanes[i], lanes[k]) = (n.a, n.b);
                k += 1;
            }
            let mut w = empty.clone();
            w.used = (1u32 << k) - 1;
            for (i, &c) in lanes[..k].iter().enumerate() {
                let n = &self.nodes[c as usize];
                for x in 0..3 {
                    w.lo[x][i] = n.lo[x];
                    w.hi[x][i] = n.hi[x];
                }
                if n.is_leaf() {
                    w.child[i] = LEAF_BIT | c;
                } else {
                    w.child[i] = nodes.len() as u32;
                    todo.push((c, nodes.len()));
                    nodes.push(empty.clone());
                }
            }
            nodes[slot] = w;
        }
        nodes.shrink_to_fit();
        Some(WideBvh { nodes })
    }

    /// Exactly [`Bvh::occluded`]`(o, d, 0.0, f64::INFINITY)`, walked faster over `wide` (= [`Bvh::wide`] of this tree).
    ///
    /// Why the boolean is the same: the slab test of [`Bvh::ray_box`] uses only rounded operations that are monotone in
    /// the box bounds (finite, non-zero `1 / d`, so no `0 * inf`), so a ray that passes a leaf's box passes the box of
    /// every ancestor, which contains it. Both walks therefore answer "does any leaf whose box the ray passes hold a
    /// triangle it hits", with the same box and triangle tests, whatever lies between the root and the leaves. Rays
    /// outside that condition take [`Bvh::occluded`] itself.
    ///
    /// `hint` is the leaf where an earlier ray of the same origin was blocked (`u32::MAX` = none), tried first.
    pub fn occluded_wide(&self, wide: &WideBvh, o: V3, d: V3, hint: &mut u32) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the CPU supports AVX2 (checked just above at run time).
                return unsafe { self.occluded_wide_avx2(wide, o, d, hint) };
            }
        }
        self.occluded_wide_impl(wide, o, d, hint)
    }

    /// The same body compiled with 8-wide AVX2 lanes (no `fma`: the same IEEE f32 operations as the baseline build).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn occluded_wide_avx2(&self, wide: &WideBvh, o: V3, d: V3, hint: &mut u32) -> bool {
        self.occluded_wide_impl(wide, o, d, hint)
    }

    #[inline(always)]
    fn occluded_wide_impl(&self, wide: &WideBvh, o: V3, d: V3, hint: &mut u32) -> bool {
        let (of, inv) = Self::ray_setup(o, d);
        if !inv.iter().all(|x| x.is_finite() && *x != 0.0) || !of.iter().all(|x| x.is_finite()) {
            return self.occluded(o, d, 0.0, f64::INFINITY);
        }
        let df = [d[0] as f32, d[1] as f32, d[2] as f32];
        if Self::ray_box(&self.nodes[0], of, inv, 0.0, f32::INFINITY).is_none() {
            return false;
        }
        let h = *hint as usize;
        if h < self.nodes.len()
            && self.nodes[h].is_leaf()
            && Self::ray_box(&self.nodes[h], of, inv, 0.0, f32::INFINITY).is_some()
            && self.leaf_occluded(h, o, d, of, df)
        {
            return true;
        }
        // depth of a median-split tree < 32, each wide level swallows at least one binary level and leaves <= 7 behind
        let mut stack = [0u32; 256];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let n = &wide.nodes[stack[sp] as usize];
            let mut t0 = [0.0f32; WIDE];
            let mut t1 = [f32::INFINITY; WIDE];
            for k in 0..3 {
                for i in 0..WIDE {
                    let a = (n.lo[k][i] - of[k]) * inv[k];
                    let b = (n.hi[k][i] - of[k]) * inv[k];
                    let lt = a < b;
                    let near = if lt { a } else { b };
                    let far = if lt { b } else { a };
                    t0[i] = if near > t0[i] { near } else { t0[i] };
                    t1[i] = if far < t1[i] { far } else { t1[i] };
                }
            }
            let mut mask = 0u32;
            for i in 0..WIDE {
                mask |= u32::from(t0[i] <= t1[i] * 1.000_001 + 1e-7) << i;
            }
            mask &= n.used;
            if sp + WIDE > stack.len() {
                return self.occluded(o, d, 0.0, f64::INFINITY);
            }
            let (base, mut near, mut near_t) = (sp, usize::MAX, f32::INFINITY);
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let c = n.child[i];
                if c & LEAF_BIT != 0 {
                    let leaf = (c & !LEAF_BIT) as usize;
                    if self.leaf_occluded(leaf, o, d, of, df) {
                        *hint = leaf as u32;
                        return true;
                    }
                } else {
                    if near == usize::MAX || t0[i] < near_t {
                        (near, near_t) = (sp, t0[i]);
                    }
                    stack[sp] = c;
                    sp += 1;
                }
            }
            if near != usize::MAX && sp > base + 1 {
                stack.swap(near, sp - 1); // the nearest child next: order only, the answer is an OR
            }
        }
        false
    }

    /// The triangle tests of [`Bvh::occluded`] on one leaf.
    #[inline(always)]
    fn leaf_occluded(&self, leaf: usize, o: V3, d: V3, of: [f32; 3], df: [f32; 3]) -> bool {
        let (s, e) = self.nodes[leaf].range();
        for (k, t) in self.tri32[s..e].iter().enumerate() {
            match Self::ray_tri32_opt(of, df, t, 0.0, f32::INFINITY, 0.0) {
                Some(true) => return true,
                Some(false) => {}
                None => {
                    let p = self.prims[self.ids[s + k] as usize];
                    let (a, b, c) = (self.pos[p[0] as usize], self.pos[p[1] as usize], self.pos[p[2] as usize]);
                    if Self::ray_tri_bary_slack(o, d, a, b, c, 0.0, f64::INFINITY, 0.0) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// The traversal loop of [`Bvh::occluded_slack`] (slack 0, t in (0, inf)) from node `start` (already box-tested).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn walk_occluded(&self, start: u32, o: V3, d: V3, of: [f32; 3], df: [f32; 3], inv: [f32; 3], tmax: f64) -> Walk {
        let (tminf, tmaxf) = (0.0f32, if tmax.is_finite() { tmax as f32 } else { f32::INFINITY });
        let mut stack = [0u32; 96];
        stack[0] = start;
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let ni = stack[sp];
            let n = &self.nodes[ni as usize];
            if n.is_leaf() {
                let (s, e) = n.range();
                for (k, t) in self.tri32[s..e].iter().enumerate() {
                    match Self::ray_tri32_opt(of, df, t, tminf, tmaxf, 0.0) {
                        Some(true) => return Walk::Hit(ni),
                        Some(false) => {}
                        None => {
                            let p = self.prims[self.ids[s + k] as usize];
                            let (a, b, c) = (self.pos[p[0] as usize], self.pos[p[1] as usize], self.pos[p[2] as usize]);
                            if Self::ray_tri_bary_slack(o, d, a, b, c, 0.0, tmax, 0.0) {
                                return Walk::Hit(ni);
                            }
                        }
                    }
                }
            } else {
                let (l, r) = (n.a, n.b);
                let hl = Self::ray_box(&self.nodes[l as usize], of, inv, tminf, tmaxf);
                let hr = Self::ray_box(&self.nodes[r as usize], of, inv, tminf, tmaxf);
                if sp + 2 > stack.len() {
                    return Walk::Overflow;
                }
                match (hl, hr) {
                    (Some(tl), Some(tr)) => {
                        let (near, far) = if tl <= tr { (l, r) } else { (r, l) };
                        stack[sp] = far;
                        stack[sp + 1] = near;
                        sp += 2;
                    }
                    (Some(_), None) => {
                        stack[sp] = l;
                        sp += 1;
                    }
                    (None, Some(_)) => {
                        stack[sp] = r;
                        sp += 1;
                    }
                    _ => {}
                }
            }
        }
        Walk::Miss
    }

    /// Möller-Trumbore in f32 against the pre-gathered triangle (a, e1, e2); returns `None` when extreme coordinates
    /// (`> ~1e19`, still valid `f32`) overflow `det` / products to `inf` / `NaN`, deferring to `f64`.
    #[inline(always)]
    fn ray_tri32_opt(o: [f32; 3], d: [f32; 3], t: &[f32; 9], tmin: f32, tmax: f32, slack: f32) -> Option<bool> {
        let (e1, e2) = ([t[3], t[4], t[5]], [t[6], t[7], t[8]]);
        let p = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
        let det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
        if !det.is_finite() {
            return None;
        }
        if det == 0.0 {
            return Some(false);
        }
        let inv = 1.0 / det;
        let s = [o[0] - t[0], o[1] - t[1], o[2] - t[2]];
        let u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
        if !u.is_finite() {
            return None;
        }
        if !(-slack..=1.0 + slack).contains(&u) {
            return Some(false);
        }
        let q = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]];
        let v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
        if !v.is_finite() {
            return None;
        }
        if v < -slack || u + v > 1.0 + slack {
            return Some(false);
        }
        let tt = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
        if !tt.is_finite() {
            return None;
        }
        Some(tt > tmin && tt < tmax)
    }

    #[allow(clippy::too_many_arguments)]
    fn ray_tri_bary_slack(o: V3, d: V3, a: V3, b: V3, c: V3, tmin: f64, tmax: f64, slack: f64) -> bool {
        let (e1, e2) = (sub(b, a), sub(c, a));
        let p = cross(d, e2);
        let det = dot(e1, p);
        if det.abs() < 1e-300 || !det.is_finite() {
            return false;
        }
        let inv = 1.0 / det;
        let s = sub(o, a);
        let u = dot(s, p) * inv;
        if !(-slack..=1.0 + slack).contains(&u) {
            return false;
        }
        let q = cross(s, e1);
        let v = dot(d, q) * inv;
        if v < -slack || u + v > 1.0 + slack {
            return false;
        }
        let tt = dot(e2, q) * inv;
        tt > tmin && tt < tmax
    }

    /// [`Bvh::occluded`] with every triangle grown by the WORLD-SPACE length `slack_len` (FYM-V1b; visibility).
    ///
    /// Two tiers. The f32 leaf test classifies each triangle with barycentric margin [`PREFILTER_BAND`]: clearly
    /// inside (u, v, w > band) is a hit (t checked in f32, as [`Bvh::occluded`]), clearly outside (u, v or w < -band)
    /// a miss; only the ambiguous strip goes to [`Bvh::ray_tri_world`], an f64 test on the original positions where
    /// the triangle is grown by `slack_len` perpendicular to each edge, in its plane. The grown triangle is
    /// {u >= -slack_len / h_b, v >= -slack_len / h_c, w >= -slack_len / h_a} (h_x = the height from vertex x), so its
    /// edges move out by exactly `slack_len` whatever the triangle's size, and every point of it lies within
    /// slack_len / sin(alpha / 2) of the triangle (alpha = the angle at the nearest vertex). A ray through an edge or
    /// vertex shared by two triangles is a hit for both as long as the f64 rounding error of the crossing point
    /// (~1e-16 x the coordinates / |cos| of the incidence angle) stays below `slack_len`, and it reaches the f64 test
    /// as long as the f32 barycentric error stays below the band. `slack_len = 0.0` keeps only the f64 decision in
    /// the strip (no growth).
    pub fn occluded_world_slack(&self, o: V3, d: V3, tmin: f64, tmax: f64, slack_len: f64) -> bool {
        if self.nodes.is_empty() || self.kind != Kind::Tri {
            return false;
        }
        let (of, inv) = Self::ray_setup(o, d);
        let df = [d[0] as f32, d[1] as f32, d[2] as f32];
        let (tminf, tmaxf) = (tmin as f32, if tmax.is_finite() { tmax as f32 } else { f32::INFINITY });
        if Self::ray_box(&self.nodes[0], of, inv, tminf, tmaxf).is_none() {
            return false;
        }
        let mut stack = [0u32; 96];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let n = &self.nodes[stack[sp] as usize];
            if n.is_leaf() {
                let (s, e) = n.range();
                for (k, t) in self.tri32[s..e].iter().enumerate() {
                    match Self::ray_tri32_classify(of, df, t, tminf, tmaxf) {
                        Class::Hit => return true,
                        Class::Miss => {}
                        Class::Ambiguous => {
                            let p = self.prims[self.ids[s + k] as usize];
                            let (a, b, c) = (self.pos[p[0] as usize], self.pos[p[1] as usize], self.pos[p[2] as usize]);
                            if Self::ray_tri_world(o, d, a, b, c, tmin, tmax, slack_len) {
                                return true;
                            }
                        }
                    }
                }
            } else {
                let (l, r) = (n.a, n.b);
                let hl = Self::ray_box(&self.nodes[l as usize], of, inv, tminf, tmaxf);
                let hr = Self::ray_box(&self.nodes[r as usize], of, inv, tminf, tmaxf);
                if sp + 2 > stack.len() {
                    return self.first_hit(o, d, tmin, tmax).is_some();
                }
                match (hl, hr) {
                    (Some(tl), Some(tr)) => {
                        let (near, far) = if tl <= tr { (l, r) } else { (r, l) };
                        stack[sp] = far;
                        stack[sp + 1] = near;
                        sp += 2;
                    }
                    (Some(_), None) => {
                        stack[sp] = l;
                        sp += 1;
                    }
                    (None, Some(_)) => {
                        stack[sp] = r;
                        sp += 1;
                    }
                    _ => {}
                }
            }
        }
        false
    }

    /// The f32 tier of [`Bvh::occluded_world_slack`].
    #[inline(always)]
    fn ray_tri32_classify(o: [f32; 3], d: [f32; 3], t: &[f32; 9], tmin: f32, tmax: f32) -> Class {
        let (e1, e2) = ([t[3], t[4], t[5]], [t[6], t[7], t[8]]);
        let p = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
        let det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
        if !det.is_finite() {
            return Class::Ambiguous;
        }
        if det == 0.0 {
            return Class::Miss;
        }
        let inv = 1.0 / det;
        let s = [o[0] - t[0], o[1] - t[1], o[2] - t[2]];
        let u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
        let band = PREFILTER_BAND;
        if !(-band..=1.0 + band).contains(&u) {
            return Class::Miss;
        }
        let q = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]];
        let v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
        if v < -band || u + v > 1.0 + band {
            return Class::Miss;
        }
        if u > band && v > band && u + v < 1.0 - band {
            let tt = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
            return if tt > tmin && tt < tmax { Class::Hit } else { Class::Miss };
        }
        Class::Ambiguous
    }

    /// Möller-Trumbore in f64 with each edge of the triangle moved out by the world length `slack_len` (in the
    /// triangle's plane; see [`Bvh::occluded_world_slack`]). Barycentric u (weight of b) = signed distance from the
    /// line a-c divided by h_b = |e1 x e2| / |e2|, so u >= -slack_len |e2| / |e1 x e2| is "within slack_len of that
    /// edge"; likewise v (weight of c, line a-b, h_c = |e1 x e2| / |e1|) and w = 1 - u - v (weight of a, line b-c,
    /// h_a = |e1 x e2| / |c - b|). Hit with t in (tmin, tmax)?
    #[allow(clippy::too_many_arguments)]
    pub fn ray_tri_world(o: V3, d: V3, a: V3, b: V3, c: V3, tmin: f64, tmax: f64, slack_len: f64) -> bool {
        let (e1, e2) = (sub(b, a), sub(c, a));
        let nn = norm(cross(e1, e2));
        let p = cross(d, e2);
        let det = dot(e1, p);
        if det == 0.0 || nn == 0.0 || !det.is_finite() {
            return false;
        }
        let inv = 1.0 / det;
        let s = sub(o, a);
        let u = dot(s, p) * inv;
        let q = cross(s, e1);
        let v = dot(d, q) * inv;
        let w = 1.0 - u - v;
        let k = slack_len / nn;
        if u < -k * norm(e2) || v < -k * norm(e1) || w < -k * norm(sub(c, b)) {
            return false;
        }
        let t = dot(e2, q) * inv;
        t > tmin && t < tmax
    }

    /// Nearest hit along o + t d, t in (tmin, tmax). Ties go to the smaller primitive id (deterministic).
    pub fn first_hit(&self, o: V3, d: V3, tmin: f64, tmax: f64) -> Option<RayHit> {
        self.first_hit_filter(o, d, tmin, tmax, &|_| true)
    }
    pub fn first_hit_filter(&self, o: V3, d: V3, tmin: f64, tmax: f64, accept: &impl Fn(u32) -> bool) -> Option<RayHit> {
        if self.nodes.is_empty() || self.kind != Kind::Tri {
            return None;
        }
        let (of, inv) = Self::ray_setup(o, d);
        let mut best: Option<RayHit> = None;
        let mut tcut = tmax;
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(i) = stack.pop() {
            let n = &self.nodes[i as usize];
            let tcf = if tcut.is_finite() { up(tcut) } else { f32::INFINITY };
            if Self::ray_box(n, of, inv, tmin as f32, tcf).is_none() {
                continue;
            }
            if n.is_leaf() {
                let (s, e) = n.range();
                for slot in s..e {
                    let t = self.prims[self.ids[slot] as usize];
                    let (a, b, c) = (self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]);
                    if let Some(th) = Self::ray_tri(o, d, a, b, c, tmin, tcut.max(tmin) + f64::EPSILON * tcut.abs().max(1.0)) {
                        let id = self.ids[slot];
                        if !accept(id) {
                            continue;
                        }
                        let better = match best {
                            None => th <= tcut,
                            Some(h) => th < h.t || (th == h.t && id < h.prim),
                        };
                        if better {
                            best = Some(RayHit { t: th, prim: id });
                            tcut = th;
                        }
                    }
                }
            } else {
                let (l, r) = (n.a, n.b);
                let ax = if d[0].abs() >= d[1].abs() && d[0].abs() >= d[2].abs() { 0 } else if d[1].abs() >= d[2].abs() { 1 } else { 2 };
                let lc = self.nodes[l as usize].lo[ax] + self.nodes[l as usize].hi[ax];
                let rc = self.nodes[r as usize].lo[ax] + self.nodes[r as usize].hi[ax];
                if (lc <= rc) == (d[ax] >= 0.0) {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
        best
    }

    /// Möller-Trumbore in f64 returning `(t, [w0, w1, w2])` for `t in (tmin, tmax)`.
    #[inline]
    fn ray_tri_bary(o: V3, d: V3, a: V3, b: V3, c: V3, tmin: f64, tmax: f64) -> Option<(f64, [f64; 3])> {
        let e1 = sub(b, a);
        let e2 = sub(c, a);
        let p = cross(d, e2);
        let det = dot(e1, p);
        if det.abs() < 1e-300 || !det.is_finite() {
            return None;
        }
        let inv = 1.0 / det;
        let s = sub(o, a);
        let u = dot(s, p) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = cross(s, e1);
        let v = dot(d, q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = dot(e2, q) * inv;
        (t > tmin && t < tmax).then_some((t, [1.0 - u - v, u, v]))
    }

    /// Nearest hit along `o + t * d`, `t in (tmin, tmax)`, restricted to triangles whose geometric face normal
    /// satisfies `dot(n_tri, unit(ref_normal)) >= min_cos` (pass `min_cos <= -1.0` to accept any orientation),
    /// returning `(RayHit, [w0, w1, w2])` with zero per-ray heap allocation.
    pub fn first_hit_oriented(
        &self,
        o: V3,
        d: V3,
        tmin: f64,
        tmax: f64,
        ref_normal: V3,
        min_cos: f64,
    ) -> Option<(RayHit, [f64; 3])> {
        if self.nodes.is_empty() || self.kind != Kind::Tri {
            return None;
        }
        let check_orient = min_cos > -1.0;
        let ref_unit = if check_orient {
            let rn = norm(ref_normal);
            if rn <= 1e-300 {
                return None;
            }
            scale(ref_normal, 1.0 / rn)
        } else {
            [0.0, 0.0, 1.0]
        };
        let (of, inv) = Self::ray_setup(o, d);
        let df = [d[0] as f32, d[1] as f32, d[2] as f32];
        let tminf = down(tmin);
        let tcf0 = if tmax.is_finite() { up(tmax) } else { f32::INFINITY };
        Self::ray_box(&self.nodes[0], of, inv, tminf, tcf0)?;
        let mut best: Option<(RayHit, [f64; 3])> = None;
        let mut tcut = tmax;
        let mut stack = [0u32; 96];
        let mut overflow: Vec<u32> = Vec::new();
        stack[0] = 0;
        let mut sp = 1usize;
        while sp > 0 || !overflow.is_empty() {
            let idx = if let Some(top) = overflow.pop() {
                top
            } else {
                sp -= 1;
                stack[sp]
            };
            let n = &self.nodes[idx as usize];
            let tcf = if tcut.is_finite() { up(tcut) } else { f32::INFINITY };
            if Self::ray_box(n, of, inv, tminf, tcf).is_none() {
                continue;
            }
            if n.is_leaf() {
                let (s, e) = n.range();
                for (k, t32) in self.tri32[s..e].iter().enumerate() {
                    if Self::ray_tri32_classify(of, df, t32, tminf, tcf) == Class::Miss {
                        continue;
                    }
                    let id = self.ids[s + k];
                    let tri = self.prims[id as usize];
                    let (a, b, c) = (self.pos[tri[0] as usize], self.pos[tri[1] as usize], self.pos[tri[2] as usize]);
                    if check_orient {
                        let raw = tri_normal_raw(a, b, c);
                        let rl = norm(raw);
                        if rl <= 1e-300 || dot(raw, ref_unit) < min_cos * rl {
                            continue;
                        }
                    }
                    let lim = tcut.max(tmin) + f64::EPSILON * tcut.abs().max(1.0);
                    if let Some((th, bary)) = Self::ray_tri_bary(o, d, a, b, c, tmin, lim) {
                        let better = match best {
                            None => th <= tcut,
                            Some((h, _)) => th < h.t || (th == h.t && id < h.prim),
                        };
                        if better {
                            best = Some((RayHit { t: th, prim: id }, bary));
                            tcut = th;
                        }
                    }
                }
            } else {
                let (l, r) = (n.a, n.b);
                let hl = Self::ray_box(&self.nodes[l as usize], of, inv, tminf, tcf);
                let hr = Self::ray_box(&self.nodes[r as usize], of, inv, tminf, tcf);
                let mut push = |node_id: u32| {
                    if overflow.is_empty() && sp < stack.len() {
                        stack[sp] = node_id;
                        sp += 1;
                    } else {
                        overflow.push(node_id);
                    }
                };
                match (hl, hr) {
                    (Some(tl), Some(tr)) => {
                        let (near, far) = if tl <= tr { (l, r) } else { (r, l) };
                        push(far);
                        push(near);
                    }
                    (Some(_), None) => push(l),
                    (None, Some(_)) => push(r),
                    (None, None) => {}
                }
            }
        }
        best
    }

    /// Clamped barycentric coordinates `[w0, w1, w2]` of `p` projected onto triangle `prim`.
    pub fn tri_barycentrics(&self, prim: u32, p: V3) -> [f64; 3] {
        let t = self.prims[prim as usize];
        let (a, b, c) = (self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]);
        let q = closest_on_triangle(p, a, b, c);
        let e0 = sub(b, a);
        let e1 = sub(c, a);
        let v2 = sub(q, a);
        let d00 = dot(e0, e0);
        let d01 = dot(e0, e1);
        let d11 = dot(e1, e1);
        let d20 = dot(v2, e0);
        let d21 = dot(v2, e1);
        let denom = d00 * d11 - d01 * d01;
        if denom.abs() <= 1e-300 || !denom.is_finite() {
            return [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
        }
        let inv = 1.0 / denom;
        let mut w1 = ((d11 * d20 - d01 * d21) * inv).clamp(0.0, 1.0);
        let mut w2 = ((d00 * d21 - d01 * d20) * inv).clamp(0.0, 1.0);
        let sum = w1 + w2;
        if sum > 1.0 {
            w1 /= sum;
            w2 /= sum;
        }
        [(1.0 - w1 - w2).max(0.0), w1, w2]
    }

    /// Unit geometric face normal of triangle `prim` (or `[0, 0, 1]` if degenerate).
    #[inline]
    pub fn tri_unit_normal(&self, prim: u32) -> V3 {
        let t = self.prims[prim as usize];
        let (a, b, c) = (self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]);
        let raw = tri_normal_raw(a, b, c);
        let len = norm(raw);
        if len <= 1e-300 || !len.is_finite() {
            [0.0, 0.0, 1.0]
        } else {
            scale(raw, 1.0 / len)
        }
    }

    /// Packed 32-byte GPU node words (`[lo.x, lo.y, lo.z, a, hi.x, hi.y, hi.z, b]`), slot-ordered `tri32` (`[a, e1, e2]`),
    /// and slot-to-original-primitive-id table `ids`.
    #[allow(dead_code)]
    pub(crate) fn gpu_raw_tables(&self) -> (Vec<[u32; 8]>, &[[f32; 9]], &[u32]) {
        let nodes = self
            .nodes
            .iter()
            .map(|n| {
                [
                    n.lo[0].to_bits(),
                    n.lo[1].to_bits(),
                    n.lo[2].to_bits(),
                    n.a,
                    n.hi[0].to_bits(),
                    n.hi[1].to_bits(),
                    n.hi[2].to_bits(),
                    n.b,
                ]
            })
            .collect();
        (nodes, &self.tri32, &self.ids)
    }

    /// Original primitive id for leaf slot `slot`.
    #[inline]
    pub fn slot_prim_id(&self, slot: usize) -> u32 {
        self.ids[slot]
    }

    /// Every primitive id whose box overlaps [lo, hi] (conservative; f32 boxes).
    pub fn query_box(&self, lo: V3, hi: V3, out: &mut Vec<u32>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        let (lof, hif) = (lo.map(down), hi.map(up));
        let mut stack: Vec<u32> = vec![0];
        while let Some(i) = stack.pop() {
            let n = &self.nodes[i as usize];
            if (0..3).any(|k| n.lo[k] > hif[k] || n.hi[k] < lof[k]) {
                continue;
            }
            if n.is_leaf() {
                let (s, e) = n.range();
                for slot in s..e {
                    // per-primitive box test
                    let t = self.prims[self.ids[slot] as usize];
                    let np = if self.kind == Kind::Tri { 3 } else { 2 };
                    let mut plo = [f64::INFINITY; 3];
                    let mut phi = [f64::NEG_INFINITY; 3];
                    for &v in &t[..np] {
                        let p = self.pos[v as usize];
                        for k in 0..3 {
                            plo[k] = plo[k].min(p[k]);
                            phi[k] = phi[k].max(p[k]);
                        }
                    }
                    if (0..3).all(|k| plo[k] <= hi[k] && phi[k] >= lo[k]) {
                        out.push(self.ids[slot]);
                    }
                }
            } else {
                stack.push(n.a);
                stack.push(n.b);
            }
        }
        out.sort_unstable();
    }
}

#[cfg(test)]
mod tests {
    /// FYM-PERF350: the 8-wide walk answers as [`Bvh::occluded`] for every ray, including axis-parallel directions,
    /// origins on box planes and a stale or foreign hint.
    #[test]
    fn perf350_wide_occluded_equals_occluded() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut hits, mut misses) = (0, 0);
        for (m, size) in [(3usize, 0.4), (40, 0.3), (700, 0.12), (5000, 0.05)] {
            let mut pos = Vec::new();
            let mut tris = Vec::new();
            for f in 0..m {
                let c = [rnd(), rnd(), rnd()];
                for _ in 0..3 {
                    // every fifth triangle lies in an axis plane: flat boxes
                    let z = if f % 5 == 0 { c[2] } else { c[2] + size * (rnd() - 0.5) };
                    pos.push([c[0] + size * (rnd() - 0.5), c[1] + size * (rnd() - 0.5), z]);
                }
                let v = 3 * f as u32;
                tris.push([v, v + 1, v + 2]);
            }
            let on_plane = pos[0];
            let bvh = Bvh::from_parts(pos, tris);
            let Some(wide) = bvh.wide() else {
                assert!(m <= 4, "no wide tree for {m} triangles");
                continue;
            };
            let mut hint = u32::MAX;
            for r in 0..20_000 {
                let o = if r % 7 == 0 { on_plane } else { [rnd(), rnd(), rnd()] };
                let mut d = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5];
                if r % 11 == 0 {
                    d[r % 3] = 0.0;
                }
                if r % 13 == 0 {
                    hint = (rnd() * 2.0 * m as f64) as u32; // any node id, or out of range
                }
                let want = bvh.occluded(o, d, 0.0, f64::INFINITY);
                assert_eq!(bvh.occluded_wide(&wide, o, d, &mut hint), want, "m {m} ray {r} o {o:?} d {d:?}");
                if want {
                    hits += 1;
                } else {
                    misses += 1;
                }
            }
        }
        assert!(hits > 1000 && misses > 1000, "{hits} hits, {misses} misses");
    }
    use super::*;
    /// FYM-C3: the hinted walk gives the plain walk's boolean for every ray, whatever the hint (good, stale, absurd).
    #[test]
    fn c3_hinted_occlusion_matches_plain() {
        // two nested spheres + a plate: rays from surface points, bundles of directions as clean shoots them
        let mut m = crate::primitives::icosphere(1.0, 4);
        let inner = crate::primitives::icosphere(0.6, 3);
        let off = m.n_verts() as u32;
        m.positions.extend(inner.positions.iter().copied());
        m.triangles.extend(inner.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
        let bvh = Bvh::from_mesh(&m);
        let par = bvh.parents();
        let mut rnd = rng(4242);
        let (mut hit, mut miss) = (0, 0);
        for f in (0..m.n_faces()).step_by(7) {
            let (a, b, c) = m.tri(f);
            let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
            for side in [1.0, -1.0] {
                let n = normalize(crate::math::cross(sub(b, a), sub(c, a)));
                let o = [cen[0] + side * 2e-4 * n[0], cen[1] + side * 2e-4 * n[1], cen[2] + side * 2e-4 * n[2]];
                for up in [0u32, 2, 4, 9, 40] {
                    let mut hint = if up == 9 { (rnd().abs() * 1000.0) as u32 } else { u32::MAX };
                    for _ in 0..12 {
                        let d = normalize([rnd(), rnd(), rnd()]);
                        let want = bvh.occluded(o, d, 0.0, f64::INFINITY);
                        assert_eq!(bvh.occluded_hinted(&par, o, d, &mut hint, up), want);
                        if want {
                            hit += 1;
                        } else {
                            miss += 1;
                        }
                    }
                }
            }
        }
        assert!(hit > 1000 && miss > 1000, "hit {hit} miss {miss}");
    }

    /// FYM-BK7: the finite-tmax hinted walk (the bake's AO rays) gives `occluded(o, d, 0, tmax)` for every ray and
    /// every hint, including rays whose occluder lies just beyond tmax.
    #[test]
    fn bk7_hinted_tmax_occlusion_matches_plain() {
        let mut m = crate::primitives::icosphere(1.0, 4);
        let inner = crate::primitives::icosphere(0.6, 3);
        let off = m.n_verts() as u32;
        m.positions.extend(inner.positions.iter().copied());
        m.triangles.extend(inner.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
        let bvh = Bvh::from_mesh(&m);
        let par = bvh.parents();
        let mut rnd = rng(777);
        let (mut hit, mut miss) = (0, 0);
        for f in (0..m.n_faces()).step_by(5) {
            let (a, b, c) = m.tri(f);
            let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
            for side in [1.0, -1.0] {
                let n = normalize(crate::math::cross(sub(b, a), sub(c, a)));
                let o = [cen[0] + side * 2e-4 * n[0], cen[1] + side * 2e-4 * n[1], cen[2] + side * 2e-4 * n[2]];
                for (up, tmax) in [(0u32, 0.05), (4, 0.3), (4, 0.45), (9, 1.0), (40, 2.5)] {
                    let mut hint = if up == 9 { (rnd().abs() * 1000.0) as u32 } else { u32::MAX };
                    for _ in 0..12 {
                        let d = normalize([rnd(), rnd(), rnd()]);
                        let want = bvh.occluded(o, d, 0.0, tmax);
                        assert_eq!(bvh.occluded_hinted_tmax(&par, o, d, tmax, &mut hint, up), want, "tmax {tmax}");
                        if want {
                            hit += 1;
                        } else {
                            miss += 1;
                        }
                    }
                }
            }
        }
        assert!(hit > 1000 && miss > 1000, "hit {hit} miss {miss}");
    }

    /// FYM-BK7: the packet walk gives `occluded(o, d_i, 0, tmax)` for every ray of every packet (1..=16 rays, finite
    /// and infinite tmax, rays along axes so 1/d is infinite).
    #[test]
    fn bk7_packet_occlusion_matches_plain_per_ray() {
        let mut m = crate::primitives::icosphere(1.0, 4);
        let inner = crate::primitives::icosphere(0.6, 3);
        let off = m.n_verts() as u32;
        m.positions.extend(inner.positions.iter().copied());
        m.triangles.extend(inner.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
        let bvh = Bvh::from_mesh(&m);
        let mut rnd = rng(31337);
        let (mut hit, mut miss) = (0, 0);
        assert_eq!(bvh.occluded_packet([0.0; 3], &[], 1.0), 0);
        for f in (0..m.n_faces()).step_by(9) {
            let (a, b, c) = m.tri(f);
            let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
            for side in [1.0, -1.0] {
                let n = normalize(crate::math::cross(sub(b, a), sub(c, a)));
                let o = [cen[0] + side * 2e-4 * n[0], cen[1] + side * 2e-4 * n[1], cen[2] + side * 2e-4 * n[2]];
                for (np, tmax) in [(1usize, 0.3), (7, 0.05), (16, 0.45), (16, 1.0), (13, f64::INFINITY)] {
                    let mut dirs: Vec<V3> = (0..np).map(|_| normalize([rnd(), rnd(), rnd()])).collect();
                    if np == 13 {
                        dirs[0] = [1.0, 0.0, 0.0];
                        dirs[1] = [0.0, -1.0, 0.0];
                    }
                    let mask = bvh.occluded_packet(o, &dirs, tmax);
                    assert_eq!(mask, bvh.occluded_packet_base(o, &dirs, tmax), "dispatched vs baseline body");
                    assert_eq!(mask >> np, 0, "bits beyond the packet");
                    for (i, &d) in dirs.iter().enumerate() {
                        let want = bvh.occluded(o, d, 0.0, tmax);
                        assert_eq!(mask & (1 << i) != 0, want, "ray {i} of {np}, tmax {tmax}");
                        if want {
                            hit += 1;
                        } else {
                            miss += 1;
                        }
                    }
                }
            }
        }
        assert!(hit > 1000 && miss > 1000, "hit {hit} miss {miss}");
    }

    /// FYM-BK7: at coordinates where the f32 triangle test overflows (`~1e19`: it defers to f64), the packet walk still
    /// gives `occluded` per ray (the deferred lanes take the same f64 test).
    #[test]
    fn bk7_packet_occlusion_matches_plain_at_f32_overflow_scale() {
        let sc = 2e20;
        let mut m = crate::primitives::icosphere(1.0, 3);
        for p in m.positions.iter_mut() {
            *p = [p[0] * sc, p[1] * sc, p[2] * sc];
        }
        let bvh = Bvh::from_mesh(&m);
        let mut rnd = rng(99);
        let mut hit = 0;
        for f in (0..m.n_faces()).step_by(11) {
            let (a, b, c) = m.tri(f);
            let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
            let o = [cen[0] * 0.999, cen[1] * 0.999, cen[2] * 0.999];
            let dirs: Vec<V3> = (0..16).map(|_| normalize([rnd(), rnd(), rnd()])).collect();
            for tmax in [0.5 * sc, f64::INFINITY] {
                let mask = bvh.occluded_packet(o, &dirs, tmax);
                assert_eq!(mask, bvh.occluded_packet_base(o, &dirs, tmax), "dispatched vs baseline body");
                for (i, &d) in dirs.iter().enumerate() {
                    let want = bvh.occluded(o, d, 0.0, tmax);
                    assert_eq!(mask & (1 << i) != 0, want, "face {f} ray {i} tmax {tmax}");
                    hit += usize::from(want);
                }
            }
        }
        assert!(hit > 100, "hit {hit}");
    }

    /// FYM-BK7f (GPT-BK7r): absolute heap bytes. One triangle = one leaf node: 3 positions x 24 + 1 prim x 12 +
    /// 1 id x 4 + 1 node x 32 + 1 tri32 x 36 = 156 bytes; the parent table (1 node x 4) is built only on demand and
    /// counted from then on (160), the same figure on every later call.
    #[test]
    fn bk7f_heap_bytes_count_the_parent_table_only_when_built() {
        let m = crate::TriMesh::new(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], vec![[0, 1, 2]]);
        let bvh = Bvh::from_mesh(&m);
        assert_eq!(bvh.heap_bytes(), 156);
        assert_eq!(bvh.parents().heap_bytes(), 4);
        assert_eq!(bvh.heap_bytes(), 156, "parents() returns a copy: nothing retained");
        let _ = bvh.parents_cached();
        assert_eq!(bvh.heap_bytes(), 160);
        let _ = bvh.parents_cached();
        assert_eq!(bvh.heap_bytes(), 160);
        // a larger tree: exactly 4 bytes per node more
        let big = Bvh::from_mesh(&crate::primitives::icosphere(1.0, 3));
        let before = big.heap_bytes();
        assert_eq!(big.parents_cached().heap_bytes(), big.nodes.len() * 4);
        assert_eq!(big.heap_bytes(), before + big.nodes.len() * 4);
    }

    /// FYM-BK7f (GPT-BK7r): packet vs scalar on exact edge cases. An axis-aligned grid of unit squares (exact
    /// coordinates) hit through vertices, edge midpoints and face centres; directions with +0 / -0 components; tmax at
    /// the exact hit distance and one ulp either side; packets of 15 / 16 / 17 rays split as the AO kernel splits them
    /// (`chunks(PACKET_MAX)`); and one packet mixing f32-overflow lanes (a 2e20-scale triangle) with ordinary ones.
    #[test]
    fn bk7f_packet_matches_scalar_on_exact_edge_cases() {
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        for j in 0..4 {
            for i in 0..4 {
                let o = pos.len() as u32;
                let (x, y) = (i as f64, j as f64);
                pos.extend([[x, y, 1.0], [x + 1.0, y, 1.0], [x + 1.0, y + 1.0, 1.0], [x, y + 1.0, 1.0]]);
                tris.extend([[o, o + 1, o + 2], [o, o + 2, o + 3]]);
            }
        }
        let sc = 2e20;
        let o = pos.len() as u32;
        pos.extend([[-sc, -sc, -sc], [sc, -sc, -sc], [0.0, sc, -sc]]);
        tris.push([o, o + 1, o + 2]);
        let m = crate::TriMesh::new(pos, tris);
        let bvh = Bvh::from_mesh(&m);
        let next_up = |t: f64| f64::from_bits(t.to_bits() + 1);
        let next_dn = |t: f64| f64::from_bits(t.to_bits() - 1);
        let mut dirs: Vec<V3> = Vec::new();
        let org = [2.0, 2.0, 0.0];
        for k in 0..=8 {
            for l in 0..=8 {
                // vertices (k, l even), edge midpoints and face centres of the grid at z = 1
                let tgt = [k as f64 * 0.5, l as f64 * 0.5, 1.0];
                dirs.push(normalize(sub(tgt, org)));
            }
        }
        dirs.extend([[0.0, 0.0, 1.0], [-0.0, 0.0, 1.0], [0.0, -0.0, 1.0], [-0.0, -0.0, 1.0], [0.0, 0.0, -1.0]]);
        dirs.extend([[-0.0, -0.0, -1.0], [1.0, 0.0, 0.0], [-1.0, -0.0, 0.0], [0.0, 1.0, -0.0]]);
        let (mut checked, mut hit) = (0usize, 0usize);
        for tmax in [1.0, next_dn(1.0), next_up(1.0), 0.5, 3.0, 2e21, f64::INFINITY] {
            for n in [15usize, 16, 17, dirs.len()] {
                for start in [0usize, 3, 40] {
                    let set: Vec<V3> = dirs.iter().cycle().skip(start).take(n).copied().collect();
                    for (ci, chunk) in set.chunks(PACKET_MAX).enumerate() {
                        let mask = bvh.occluded_packet(org, chunk, tmax);
                        assert_eq!(mask, bvh.occluded_packet_base(org, chunk, tmax), "dispatched vs baseline");
                        assert_eq!(mask >> chunk.len(), 0, "bits beyond the chunk");
                        for (i, &d) in chunk.iter().enumerate() {
                            let want = bvh.occluded(org, d, 0.0, tmax);
                            assert_eq!(mask & (1 << i) != 0, want, "n {n} chunk {ci} ray {i} d {d:?} tmax {tmax}");
                            checked += 1;
                            hit += usize::from(want);
                        }
                    }
                }
            }
        }
        // tmax matters: a ray into a face interior is blocked with tmax 3 and free with tmax 0.5 (the shared-vertex
        // ray straight up is not asserted either way: the test is exact equivalence to `occluded`, not watertightness)
        let d_in = normalize(sub([2.3, 2.6, 1.0], org));
        assert!(bvh.occluded(org, d_in, 0.0, 3.0) && !bvh.occluded(org, d_in, 0.0, 0.5));
        assert!(hit > 100 && checked - hit > 100, "hit {hit} of {checked}");
    }

    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 4.0 - 2.0
        }
    }
    #[test]
    fn bvh_matches_brute_force() {
        let m = crate::primitives::icosphere(1.0, 2);
        let bvh = Bvh::from_mesh(&m);
        let mut rnd = rng(12345);
        for _ in 0..200 {
            let p = [rnd(), rnd(), rnd()];
            let h = bvh.closest(p).unwrap();
            let brute = (0..m.n_faces())
                .map(|f| {
                    let (a, b, c) = m.tri(f);
                    dist2(p, closest_on_triangle(p, a, b, c))
                })
                .fold(f64::INFINITY, f64::min);
            assert!((h.dist2 - brute).abs() < 1e-12);
        }
    }
    #[test]
    fn parts_roundtrip_and_exact_nodes() {
        let m = crate::primitives::icosphere(1.0, 3);
        let bvh = Bvh::from_parts(m.positions.clone(), m.triangles.clone());
        assert_eq!(bvh.tris(), &m.triangles[..]);
        assert_eq!(bvh.nodes.len(), bvh.nodes.capacity());
        for id in [0u32, 5, 77, (m.n_faces() - 1) as u32] {
            let (a, b, c) = m.tri(id as usize);
            match bvh.prim(id) {
                Prim::Tri(x, y, z) => assert_eq!((x, y, z), (a, b, c)),
                _ => panic!(),
            }
        }
        let (p, t) = bvh.into_parts();
        assert_eq!(p, m.positions);
        assert_eq!(t, m.triangles);
        // segments: capacity exact too, odd sizes
        let segs: Vec<(V3, V3)> = (0..37).map(|i| ([i as f64, 0.0, 0.0], [i as f64, 1.0, 0.0])).collect();
        let sb = Bvh::from_segments(&segs);
        assert_eq!(sb.nodes.len(), sb.nodes.capacity());
    }
    #[test]
    fn rays_match_brute_force() {
        let m = crate::primitives::icosphere(1.0, 3);
        let bvh = Bvh::from_mesh(&m);
        let mut rnd = rng(777);
        let mut hits = 0;
        for _ in 0..500 {
            let o = [rnd(), rnd(), rnd()];
            let d = normalize([rnd(), rnd(), rnd()]);
            let mut best: Option<(f64, u32)> = None;
            for f in 0..m.n_faces() {
                let (a, b, c) = m.tri(f);
                if let Some(t) = Bvh::ray_tri(o, d, a, b, c, 0.0, f64::INFINITY) {
                    if best.is_none_or(|(bt, _)| t < bt) {
                        best = Some((t, f as u32));
                    }
                }
            }
            let h = bvh.first_hit(o, d, 0.0, f64::INFINITY);
            assert_eq!(h.map(|h| h.prim), best.map(|b| b.1));
            if let (Some(h), Some(b)) = (h, best) {
                assert!((h.t - b.0).abs() < 1e-12);
                hits += 1;
            }
            assert_eq!(bvh.occluded(o, d, 0.0, f64::INFINITY), best.is_some());
            // bounded
            let lim = 0.3;
            assert_eq!(bvh.occluded(o, d, 0.0, lim), best.is_some_and(|b| b.0 < lim));
        }
        assert!(hits > 30, "hits {hits}");
        // a ray from inside the sphere always hits; from outside pointing away never
        assert!(bvh.occluded([0.0; 3], normalize([0.1, 0.2, 1.0]), 0.0, f64::INFINITY));
        assert!(!bvh.occluded([0.0, 0.0, 2.0], [0.0, 0.0, 1.0], 0.0, f64::INFINITY));
        let mut out = Vec::new();
        bvh.query_box([0.9, -0.1, -0.1], [1.1, 0.1, 0.1], &mut out);
        assert!(!out.is_empty() && out.len() < 40);
    }
    #[test]
    fn slot_order_is_non_identity_and_tri32_matches_ids() {
        let m = crate::primitives::icosphere(1.0, 2);
        let bvh = Bvh::from_mesh(&m);
        let n = m.n_faces();
        assert!(n > LEAF);
        let mut seen = vec![false; n];
        let mut moved = 0usize;
        for (slot, &id) in bvh.ids.iter().enumerate() {
            assert!((id as usize) < n);
            assert!(!seen[id as usize], "duplicate id {id}");
            seen[id as usize] = true;
            if slot != id as usize {
                moved += 1;
            }
            let t = bvh.prims[id as usize];
            let (a, b, c) = (bvh.pos[t[0] as usize], bvh.pos[t[1] as usize], bvh.pos[t[2] as usize]);
            let (e1, e2) = (sub(b, a), sub(c, a));
            let expected = [
                a[0] as f32, a[1] as f32, a[2] as f32,
                e1[0] as f32, e1[1] as f32, e1[2] as f32,
                e2[0] as f32, e2[1] as f32, e2[2] as f32,
            ];
            assert_eq!(bvh.tri32[slot], expected);
        }
        assert!(moved > n / 2, "expected non-identity slot permutation, only {moved}/{n} moved");
    }

    #[test]
    fn first_hit_oriented_and_barycentrics_match_brute_force() {
        let m = crate::primitives::icosphere(1.0, 3);
        let bvh = Bvh::from_mesh(&m);
        let mut rnd = rng(9919);
        let mut hits = 0usize;
        for _ in 0..400 {
            let o = [rnd(), rnd(), rnd()];
            let d = normalize([rnd(), rnd(), rnd()]);
            let ref_n = normalize([rnd(), rnd(), rnd()]);
            let min_cos = -0.15;
            let mut best: Option<(f64, u32, [f64; 3])> = None;
            for f in 0..m.n_faces() {
                let (a, b, c) = m.tri(f);
                let raw = tri_normal_raw(a, b, c);
                let rl = norm(raw);
                if rl <= 1e-300 || dot(raw, ref_n) < min_cos * rl {
                    continue;
                }
                if let Some((t, bary)) = Bvh::ray_tri_bary(o, d, a, b, c, 0.0, f64::INFINITY) {
                    if best.is_none_or(|(bt, bid, _)| t < bt || (t == bt && (f as u32) < bid)) {
                        best = Some((t, f as u32, bary));
                    }
                }
            }
            let h = bvh.first_hit_oriented(o, d, 0.0, f64::INFINITY, ref_n, min_cos);
            assert_eq!(h.map(|x| x.0.prim), best.map(|b| b.1));
            if let (Some((rh, bary)), Some((bt, bp, bbary))) = (h, best) {
                assert!((rh.t - bt).abs() < 1e-12);
                for k in 0..3 {
                    assert!((bary[k] - bbary[k]).abs() < 1e-12);
                }
                let p_hit = add(o, scale(d, rh.t));
                let proj_bary = bvh.tri_barycentrics(bp, p_hit);
                for k in 0..3 {
                    assert!((proj_bary[k] - bbary[k]).abs() < 1e-10);
                }
                hits += 1;
            }
        }
        assert!(hits > 30, "hits {hits}");
    }
}
