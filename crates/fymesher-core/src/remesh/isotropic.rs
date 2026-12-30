//! Feature-preserving isotropic remeshing after Botsch & Kobbelt, "A Remeshing Approach to Multiresolution
//! Modeling" (SGP 2004): split long edges, collapse short ones, flip toward valence 6, tangential relaxation,
//! back-projection onto the input. Implemented from the paper (no code copied).
//!
//! Connectivity is rebuilt per pass and every operation marks its one-ring dirty, so stale adjacency is never
//! read: simple and robust; fast enough for M0 (O(n log n) per pass). Feature edges (creases, boundaries,
//! guide strokes later) are never flipped, only collapsed along themselves, and their vertices slide on the
//! input's feature polylines; corners are pinned.

use crate::bvh::Bvh;
use crate::features::{detect_features, detect_features_voting, VertexKind, VotingParams};
use crate::guides::Guides;
use crate::halfedge::topology_report;
use crate::math::*;
use crate::mesh::{ekey, TriMesh};
use crate::remesh::part_plan::PartPlan;
use serde::Serialize;
use rayon::prelude::*;
use std::collections::HashSet;

#[derive(Clone, Debug)]
pub struct IsotropicParams {
    /// Target edge length (mesh units). Use `remesh::edge_for_faces` to derive it from a face budget.
    pub target_edge: f64,
    pub iterations: usize,
    /// Dihedral angle above which an edge is a crease (also the turn angle that makes a feature corner).
    pub feature_angle_deg: f64,
    /// Tangential relaxation weight per iteration (0..=1).
    pub smoothing: f64,
    /// Project vertices back onto the input surface / feature lines after relaxation.
    pub project: bool,
    /// Feature detector: M0's single-edge dihedral test, or M1's multi-ring voting (default).
    pub features: FeatureMode,
    /// Enable guarded Botsch-Kobbelt mode (Dey-Edelsbrunner-Guha link condition, boundary-pinch /
    /// coincident-position / normal-flip guards, area-weighted tangential relaxation, oriented BVH projection,
    /// scale-aware feature filtering, O(1) feature updates). `false` keeps the legacy path byte-identical.
    pub guarded: bool,
    /// Maximum per-face normal turn in degrees (`0..=180`, default `60.0`) allowed during guarded collapse /
    /// smooth / flip. Ignored when `guarded == false`.
    pub max_normal_turn_deg: f64,
    /// Minimum triangle angle guard in degrees (`0..=60`, default `0.0`) during guarded collapse / smooth / flip
    /// (never worsens a triangle below this angle). Ignored when `guarded == false`.
    pub min_angle_deg: f64,
    /// FYM-FIX334: give a small vertex-connected part a shorter target edge than `target_edge` (see [`PartTargets`]),
    /// so that it is not dissolved beside a large one. `false`, or a one-part input, is `target_edge` everywhere.
    pub part_sizing: bool,
}

/// FYM-FIX334: a part's target edge is at most its bounding-box diagonal divided by this.
pub const PART_EDGES_ACROSS: f64 = 8.0;
/// FYM-FIX334: the refined parts add at most this share of the face count estimated at `target_edge` alone. Parts are
/// refined largest first; one that no longer fits keeps `target_edge`.
pub const PART_SIZING_MAX_EXTRA: f64 = 0.25;

/// FYM-FIX334: per-part target edge lengths, as factors of the model's target.
struct PartTargets {
    /// part per vertex
    part: Vec<u32>,
    /// factor per part
    scale: Vec<f64>,
}

impl PartTargets {
    /// `None`: no part needs (or can be given) a shorter edge than `target`.
    fn of(m: &TriMesh, target: f64) -> Option<Self> {
        let (label, faces) = crate::edges::face_components_by_vertex(&m.triangles, m.positions.len(), |_| true);
        let n = faces.len();
        if n < 2 {
            return None;
        }
        let mut part = vec![0u32; m.positions.len()];
        let mut area = vec![0.0f64; n];
        let mut lo = vec![[f64::INFINITY; 3]; n];
        let mut hi = vec![[f64::NEG_INFINITY; 3]; n];
        for (f, t) in m.triangles.iter().enumerate() {
            let k = label[f] as usize;
            area[k] += m.face_area(f);
            for &v in t {
                part[v as usize] = label[f];
                for a in 0..3 {
                    lo[k][a] = lo[k][a].min(m.positions[v as usize][a]);
                    hi[k][a] = hi[k][a].max(m.positions[v as usize][a]);
                }
            }
        }
        let allowed = PART_SIZING_MAX_EXTRA * faces_at(area.iter().sum(), target);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| area[b].total_cmp(&area[a]).then(a.cmp(&b)));
        let (mut scale, mut used) = (vec![1.0f64; n], 0.0);
        let mut any = false;
        for k in order {
            let l = dist(lo[k], hi[k]) / PART_EDGES_ACROSS;
            if !(area[k] > 0.0 && l > 0.0 && l < target) {
                continue;
            }
            let extra = faces_at(area[k], l) - faces_at(area[k], target);
            if used + extra <= allowed {
                used += extra;
                scale[k] = l / target;
                any = true;
            }
        }
        any.then_some(PartTargets { part, scale })
    }

    fn scale_of(&self, v: u32) -> f64 {
        self.scale[self.part[v as usize] as usize]
    }

    /// FYM-FIX346: the planned parts of a face budget at their own edge; `owner` per face of `m` ([`PartPlan::owner`]).
    fn planned(plan: &PartPlan, owner: &[u32], m: &TriMesh, target: f64) -> Self {
        let mut part = vec![0u32; m.positions.len()];
        for (t, &c) in m.triangles.iter().zip(owner) {
            for &v in t {
                part[v as usize] = c;
            }
        }
        PartTargets { part, scale: plan.scales(target) }
    }
}

/// equilateral faces of edge `l` on area `a`
pub(super) fn faces_at(a: f64, l: f64) -> f64 {
    4.0 * a / (3f64.sqrt() * l * l)
}

/// Vertex-connected parts of `m`: the label per face, and per part its area and bounding box.
pub(super) fn part_boxes(m: &TriMesh) -> (Vec<u32>, Vec<(f64, V3, V3)>) {
    let (label, faces) = crate::edges::face_components_by_vertex(&m.triangles, m.positions.len(), |_| true);
    let mut b = vec![(0.0f64, [f64::INFINITY; 3], [f64::NEG_INFINITY; 3]); faces.len()];
    for (f, t) in m.triangles.iter().enumerate() {
        let (area, lo, hi) = &mut b[label[f] as usize];
        *area += m.face_area(f);
        for &v in t {
            for a in 0..3 {
                lo[a] = lo[a].min(m.positions[v as usize][a]);
                hi[a] = hi[a].max(m.positions[v as usize][a]);
            }
        }
    }
    (label, b)
}

#[derive(Clone, Debug, PartialEq)]
pub enum FeatureMode {
    /// M0: an edge is a crease when its dihedral exceeds `feature_angle_deg`.
    Dihedral,
    /// M1: multi-ring voting + hysteresis + chain filter (`angle_hi` is taken from `feature_angle_deg`).
    Voting(VotingParams),
}

impl Default for IsotropicParams {
    fn default() -> Self {
        Self {
            target_edge: 0.0,
            iterations: 10,
            feature_angle_deg: 35.0,
            smoothing: 1.0,
            project: true,
            features: FeatureMode::Voting(VotingParams::default()),
            guarded: false,
            max_normal_turn_deg: 60.0,
            min_angle_deg: 0.0,
            part_sizing: false,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct RemeshStats {
    pub input_faces: usize,
    pub output_faces: usize,
    pub output_vertices: usize,
    pub iterations: usize,
    pub splits: usize,
    pub collapses: usize,
    pub flips: usize,
    pub feature_edges_in: usize,
    pub feature_edges_out: usize,
}

struct State<'a> {
    pos: Vec<V3>,
    tris: Vec<[u32; 3]>,
    tri_alive: Vec<bool>,
    vert_alive: Vec<bool>,
    feat: HashSet<(u32, u32)>,
    kinds: Vec<VertexKind>,
    target: f64,
    parts: Option<PartTargets>,
    guides: Option<&'a Guides>,
    angle: f64,
}

#[derive(Clone, Copy)]
struct ETris {
    t: [u32; 2],
    n: u8,
}

/// Edge -> incident triangles, as sorted arrays (built in parallel; lookups by binary search). Iteration
/// order is the sorted key order, so every pass is deterministic.
struct EMap {
    keys: Vec<(u32, u32)>,
    vals: Vec<ETris>,
}

impl EMap {
    fn get(&self, k: &(u32, u32)) -> Option<&ETris> {
        self.keys.binary_search(k).ok().map(|i| &self.vals[i])
    }
    fn contains_key(&self, k: &(u32, u32)) -> bool {
        self.keys.binary_search(k).is_ok()
    }
    fn keys(&self) -> std::slice::Iter<'_, (u32, u32)> {
        self.keys.iter()
    }
    fn iter(&self) -> impl Iterator<Item = (&(u32, u32), &ETris)> {
        self.keys.iter().zip(self.vals.iter())
    }
}

impl std::ops::Index<&(u32, u32)> for EMap {
    type Output = ETris;
    fn index(&self, k: &(u32, u32)) -> &ETris {
        self.get(k).expect("edge in map")
    }
}

impl<'a> State<'a> {
    fn sizing(&self, p: V3) -> f64 {
        self.guides.map(|g| g.sizing(p)).unwrap_or(1.0)
    }
    /// the target edge of the part vertex `v` belongs to (before the guides' density)
    fn part_target(&self, v: u32) -> f64 {
        self.parts.as_ref().map_or(self.target, |p| self.target * p.scale_of(v))
    }
    fn edge_target(&self, a: u32, b: u32) -> f64 {
        self.part_target(a) * self.sizing(mid(self.pos[a as usize], self.pos[b as usize]))
    }
    /// the vertex a split of edge `a`-`b` adds (both ends are in one part)
    fn push_midpoint(&mut self, a: u32, b: u32) -> u32 {
        let m = self.pos.len() as u32;
        self.pos.push(mid(self.pos[a as usize], self.pos[b as usize]));
        self.vert_alive.push(true);
        if let Some(p) = &mut self.parts {
            p.part.push(p.part[a as usize]);
        }
        m
    }
    fn len(&self, a: u32, b: u32) -> f64 {
        dist(self.pos[a as usize], self.pos[b as usize])
    }
    fn edge_map(&self) -> EMap {
        let mut rec: Vec<((u32, u32), u32)> = self
            .tris
            .par_iter()
            .enumerate()
            .filter(|(i, _)| self.tri_alive[*i])
            .flat_map_iter(|(i, t)| (0..3).map(move |k| (ekey(t[k], t[(k + 1) % 3]), i as u32)))
            .collect();
        rec.par_sort_unstable();
        let mut keys = Vec::with_capacity(rec.len() / 2 + 1);
        let mut vals: Vec<ETris> = Vec::with_capacity(rec.len() / 2 + 1);
        for (k, t) in rec {
            if keys.last() != Some(&k) {
                keys.push(k);
                vals.push(ETris { t: [u32::MAX; 2], n: 0 });
            }
            let e = vals.last_mut().unwrap();
            if (e.n as usize) < 2 {
                e.t[e.n as usize] = t;
            }
            e.n = e.n.saturating_add(1);
        }
        EMap { keys, vals }
    }
    fn vert_tris(&self) -> Vec<Vec<u32>> {
        let mut v: Vec<Vec<u32>> = vec![Vec::new(); self.pos.len()];
        for (i, t) in self.tris.iter().enumerate() {
            if self.tri_alive[i] {
                for &x in t {
                    v[x as usize].push(i as u32);
                }
            }
        }
        v
    }
    fn classify(&mut self) {
        let mut fs = crate::features::FeatureSet { edges: std::mem::take(&mut self.feat), kinds: Vec::new() };
        fs.classify_with_turn(&self.pos, self.angle);
        self.feat = fs.edges;
        self.kinds = fs.kinds;
    }
    fn tri_n(&self, t: [u32; 3]) -> V3 {
        tri_normal_raw(self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize])
    }

    /// Rotate `t` so that it starts with the edge {a,b} (in either direction).
    fn rotate_to_edge(t: [u32; 3], a: u32, b: u32) -> [u32; 3] {
        for k in 0..3 {
            let (u, v) = (t[k], t[(k + 1) % 3]);
            if (u == a && v == b) || (u == b && v == a) {
                return [u, v, t[(k + 2) % 3]];
            }
        }
        unreachable!("edge not in triangle")
    }

    fn split_pass(&mut self) -> usize {
        let mut total = 0;
        for _ in 0..10 {
            let emap = self.edge_map();
            let mut long: Vec<((u32, u32), f64)> = emap
                .keys
                .par_iter()
                .filter_map(|&(a, b)| {
                    let l = self.len(a, b);
                    (l > 4.0 / 3.0 * self.edge_target(a, b)).then_some(((a, b), l))
                })
                .collect();
            if long.is_empty() {
                break;
            }
            // total order (length, then edge key): never depends on HashMap iteration order
            long.par_sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap().then(x.0.cmp(&y.0)));
            let mut touched = vec![false; self.tris.len()];
            let mut n = 0;
            for ((a, b), _) in long {
                let et = emap[&(a, b)];
                if et.n > 2 {
                    continue;
                }
                let ts = &et.t[..et.n as usize];
                if ts.iter().any(|&t| touched[t as usize]) {
                    continue;
                }
                let m = self.push_midpoint(a, b);
                for &t in ts {
                    let [u, v, w] = Self::rotate_to_edge(self.tris[t as usize], a, b);
                    self.tris[t as usize] = [u, m, w];
                    self.tris.push([m, v, w]);
                    self.tri_alive.push(true);
                    touched[t as usize] = true;
                    touched.push(true);
                }
                if self.feat.remove(&(a, b)) {
                    self.feat.insert(ekey(a, m));
                    self.feat.insert(ekey(m, b));
                }
                n += 1;
            }
            total += n;
            if n == 0 {
                break;
            }
        }
        total
    }

    fn collapse_pass(&mut self) -> usize {
        let mut total = 0;
        for _ in 0..5 {
            self.classify();
            let emap = self.edge_map();
            let vt = self.vert_tris();
            let mut short: Vec<((u32, u32), f64)> = emap
                .keys
                .par_iter()
                .filter_map(|&(a, b)| {
                    let l = self.len(a, b);
                    (l < 4.0 / 5.0 * self.edge_target(a, b)).then_some(((a, b), l))
                })
                .collect();
            short.par_sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap().then(x.0.cmp(&y.0)));
            let mut dirty = vec![false; self.pos.len()];
            let mut n = 0;
            for ((a, b), _) in short {
                if dirty[a as usize] || dirty[b as usize] || !self.vert_alive[a as usize] || !self.vert_alive[b as usize] {
                    continue;
                }
                let et = emap[&(a, b)];
                if et.n > 2 {
                    continue;
                }
                let (ka, kb) = (self.kinds[a as usize], self.kinds[b as usize]);
                let is_feat = self.feat.contains(&(a, b));
                use VertexKind::*;
                // (keep, remove, new position)
                let (keep, remove, np) = match (ka, kb, is_feat) {
                    (Corner, Corner, _) => continue,
                    (Smooth, Smooth, false) => (a, b, mid(self.pos[a as usize], self.pos[b as usize])),
                    (_, _, false) if ka != Smooth && kb != Smooth => continue,
                    (Smooth, _, false) => (b, a, self.pos[b as usize]),
                    (_, Smooth, false) => (a, b, self.pos[a as usize]),
                    (Corner, _, true) => (a, b, self.pos[a as usize]),
                    (_, Corner, true) => (b, a, self.pos[b as usize]),
                    (Feature, Feature, true) => (a, b, mid(self.pos[a as usize], self.pos[b as usize])),
                    _ => continue, // feature edge with a smooth endpoint cannot happen
                };
                // link condition
                let nbrs = |v: u32| -> HashSet<u32> {
                    vt[v as usize].iter().flat_map(|&t| self.tris[t as usize]).filter(|&x| x != v).collect()
                };
                let (na, nb) = (nbrs(a), nbrs(b));
                let common = na.intersection(&nb).count();
                if common != et.n as usize {
                    continue;
                }
                let hi = 4.0 / 3.0 * self.part_target(a) * self.sizing(np);
                if na.iter().chain(nb.iter()).any(|&x| x != a && x != b && dist(np, self.pos[x as usize]) > hi) {
                    continue;
                }
                // fold-over check on the surviving triangles
                let mut ok = true;
                for &t in vt[a as usize].iter().chain(vt[b as usize].iter()) {
                    let tri = self.tris[t as usize];
                    if tri.contains(&a) && tri.contains(&b) {
                        continue;
                    }
                    let n_old = normalize(self.tri_n(tri));
                    let pts = tri.map(|x| if x == a || x == b { np } else { self.pos[x as usize] });
                    let raw = tri_normal_raw(pts[0], pts[1], pts[2]);
                    if norm(raw) < 1e-14 || dot(normalize(raw), n_old) < 0.2 {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                // apply
                for &x in na.iter().chain(nb.iter()) {
                    dirty[x as usize] = true;
                }
                dirty[a as usize] = true;
                dirty[b as usize] = true;
                for &t in &vt[remove as usize] {
                    let tri = &mut self.tris[t as usize];
                    if tri.contains(&keep) {
                        self.tri_alive[t as usize] = false;
                    } else {
                        for x in tri.iter_mut() {
                            if *x == remove {
                                *x = keep;
                            }
                        }
                    }
                }
                self.pos[keep as usize] = np;
                self.vert_alive[remove as usize] = false;
                self.feat.remove(&ekey(a, b));
                let moved: Vec<(u32, u32)> =
                    self.feat.iter().filter(|e| e.0 == remove || e.1 == remove).copied().collect();
                for e in moved {
                    self.feat.remove(&e);
                    let o = if e.0 == remove { e.1 } else { e.0 };
                    self.feat.insert(ekey(keep, o));
                }
                n += 1;
            }
            total += n;
            if n == 0 {
                break;
            }
        }
        total
    }

    fn flip_pass(&mut self) -> usize {
        let emap = self.edge_map();
        let mut val = vec![0i32; self.pos.len()];
        let mut bnd = vec![false; self.pos.len()];
        for (&(a, b), e) in emap.iter() {
            val[a as usize] += 1;
            val[b as usize] += 1;
            if e.n == 1 {
                bnd[a as usize] = true;
                bnd[b as usize] = true;
            }
        }
        let tgt = |v: u32| if bnd[v as usize] { 4 } else { 6 };
        let mut dirty = vec![false; self.pos.len()];
        let mut n = 0;
        let keys: Vec<(u32, u32)> = emap.keys().copied().collect();
        for (a, b) in keys {
            let e = emap[&(a, b)];
            if e.n != 2 || self.feat.contains(&(a, b)) || dirty[a as usize] || dirty[b as usize] {
                continue;
            }
            let (mut t1, mut t2) = (e.t[0], e.t[1]);
            let mut r1 = Self::rotate_to_edge(self.tris[t1 as usize], a, b);
            if r1[0] != a {
                std::mem::swap(&mut t1, &mut t2);
                r1 = Self::rotate_to_edge(self.tris[t1 as usize], a, b);
            }
            let r2 = Self::rotate_to_edge(self.tris[t2 as usize], a, b);
            if r1[0] != a || r2[0] != b {
                continue; // inconsistent orientation
            }
            let (c, d) = (r1[2], r2[2]);
            if c == d || dirty[c as usize] || dirty[d as usize] || emap.contains_key(&ekey(c, d)) {
                continue;
            }
            let dev = |x: i32, v: u32| (x - tgt(v)).abs();
            let before = dev(val[a as usize], a) + dev(val[b as usize], b) + dev(val[c as usize], c) + dev(val[d as usize], d);
            let after = dev(val[a as usize] - 1, a)
                + dev(val[b as usize] - 1, b)
                + dev(val[c as usize] + 1, c)
                + dev(val[d as usize] + 1, d);
            if after >= before || val[a as usize] <= 3 || val[b as usize] <= 3 {
                continue;
            }
            let (n1, n2) = (normalize(self.tri_n(r1)), normalize(self.tri_n(r2)));
            let n_old = normalize(add(n1, n2));
            let (q1, q2) = ([c, a, d], [d, b, c]);
            let (m1, m2) = (self.tri_n(q1), self.tri_n(q2));
            if norm(m1) < 1e-14 || norm(m2) < 1e-14 {
                continue;
            }
            let (m1, m2) = (normalize(m1), normalize(m2));
            // keep the surface: new faces must agree with the old patch and not fold harder than it
            if dot(m1, n_old) < 0.5 || dot(m2, n_old) < 0.5 || dot(m1, m2) < dot(n1, n2) - 0.2 {
                continue;
            }
            self.tris[t1 as usize] = q1;
            self.tris[t2 as usize] = q2;
            val[a as usize] -= 1;
            val[b as usize] -= 1;
            val[c as usize] += 1;
            val[d as usize] += 1;
            for v in [a, b, c, d] {
                dirty[v as usize] = true;
            }
            n += 1;
        }
        n
    }

    fn smooth_pass(&mut self, lambda: f64, surf: &Bvh, lines: &Bvh, project: bool) {
        self.classify();
        let mut nb: Vec<Vec<u32>> = vec![Vec::new(); self.pos.len()];
        for &(a, b) in self.edge_map().keys() {
            nb[a as usize].push(b);
            nb[b as usize].push(a);
        }
        for l in nb.iter_mut() {
            l.sort_unstable(); // fixed summation order: bit-identical results run to run
        }
        let mut vn = vec![[0.0; 3]; self.pos.len()];
        for (i, t) in self.tris.iter().enumerate() {
            if self.tri_alive[i] {
                let n = self.tri_n(*t);
                for &v in t {
                    vn[v as usize] = add(vn[v as usize], n);
                }
            }
        }
        let np: Vec<V3> = (0..self.pos.len())
            .into_par_iter()
            .map(|v| {
                let p = self.pos[v];
                if !self.vert_alive[v] || nb[v].is_empty() {
                    return p;
                }
                match self.kinds[v] {
                    VertexKind::Corner => p,
                    VertexKind::Smooth => {
                        let c = scale(nb[v].iter().fold([0.0; 3], |s, &x| add(s, self.pos[x as usize])), 1.0 / nb[v].len() as f64);
                        let n = normalize(vn[v]);
                        let d = sub(c, p);
                        let q = add(p, scale(sub(d, scale(n, dot(n, d))), lambda));
                        if project { surf.closest(q).map(|h| h.point).unwrap_or(q) } else { q }
                    }
                    VertexKind::Feature => {
                        let fnb: Vec<u32> = nb[v].iter().copied().filter(|&x| self.feat.contains(&ekey(v as u32, x))).collect();
                        if fnb.len() != 2 {
                            return p;
                        }
                        let c = mid(self.pos[fnb[0] as usize], self.pos[fnb[1] as usize]);
                        let q = lerp(p, c, lambda);
                        if project && !lines.is_empty() { lines.closest(q).map(|h| h.point).unwrap_or(q) } else { q }
                    }
                }
            })
            .collect();
        self.pos = np;
    }

    /// Drop dead triangles / vertices and renumber (feature set included).
    fn compact(&mut self) {
        let mut remap = vec![u32::MAX; self.pos.len()];
        let mut pos = Vec::new();
        let mut used = vec![false; self.pos.len()];
        for (i, t) in self.tris.iter().enumerate() {
            if self.tri_alive[i] {
                for &v in t {
                    used[v as usize] = true;
                }
            }
        }
        for v in 0..self.pos.len() {
            if used[v] {
                remap[v] = pos.len() as u32;
                if let Some(p) = &mut self.parts {
                    // `pos.len() <= v`: in place
                    p.part[pos.len()] = p.part[v];
                }
                pos.push(self.pos[v]);
            }
        }
        if let Some(p) = &mut self.parts {
            p.part.truncate(pos.len());
        }
        let tris: Vec<[u32; 3]> = self
            .tris
            .iter()
            .enumerate()
            .filter(|(i, _)| self.tri_alive[*i])
            .map(|(_, t)| t.map(|v| remap[v as usize]))
            .collect();
        self.feat = self
            .feat
            .iter()
            .filter(|e| remap[e.0 as usize] != u32::MAX && remap[e.1 as usize] != u32::MAX)
            .map(|e| ekey(remap[e.0 as usize], remap[e.1 as usize]))
            .collect();
        self.tri_alive = vec![true; tris.len()];
        self.vert_alive = vec![true; pos.len()];
        self.tris = tris;
        self.pos = pos;
    }

    fn pos_scale(&self) -> f64 {
        let mut m = 0.0f64;
        for (i, p) in self.pos.iter().enumerate() {
            if self.vert_alive[i] {
                for &c in p {
                    m = m.max(c.abs());
                }
            }
        }
        m.max(self.target)
    }

    fn classify_with_corner(&mut self, corner_turn_deg: f64) {
        let mut fs = crate::features::FeatureSet { edges: std::mem::take(&mut self.feat), kinds: Vec::new() };
        fs.classify_with_turn(&self.pos, corner_turn_deg);
        self.feat = fs.edges;
        self.kinds = fs.kinds;
    }

    /// Guarded split pass: at most 2 independent-set split rounds per outer iteration so flips and tangential
    /// relaxation interleave between splits (prevents valence-1000 sliver fans on long flat CAD triangles).
    fn split_pass_guarded(&mut self) -> usize {
        let mut total = 0;
        for _ in 0..2 {
            let emap = self.edge_map();
            let mut long: Vec<((u32, u32), f64)> = emap
                .keys
                .par_iter()
                .filter_map(|&(a, b)| {
                    let l = self.len(a, b);
                    (l > 4.0 / 3.0 * self.edge_target(a, b)).then_some(((a, b), l))
                })
                .collect();
            if long.is_empty() {
                break;
            }
            long.par_sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
            let mut touched = vec![false; self.tris.len()];
            let mut n = 0;
            for ((a, b), _) in long {
                let et = emap[&(a, b)];
                if et.n > 2 {
                    continue;
                }
                let ts = &et.t[..et.n as usize];
                if ts.iter().any(|&t| touched[t as usize]) {
                    continue;
                }
                let m = self.push_midpoint(a, b);
                for &t in ts {
                    let [u, v, w] = Self::rotate_to_edge(self.tris[t as usize], a, b);
                    self.tris[t as usize] = [u, m, w];
                    self.tris.push([m, v, w]);
                    self.tri_alive.push(true);
                    touched[t as usize] = true;
                    touched.push(true);
                }
                if self.feat.remove(&(a, b)) {
                    self.feat.insert(ekey(a, m));
                    self.feat.insert(ekey(m, b));
                }
                n += 1;
            }
            total += n;
            if n == 0 {
                break;
            }
        }
        total
    }

    /// Guarded edge collapse pass (Dey-Edelsbrunner-Guha 1999 link condition, boundary-pinch / tetrahedron /
    /// coincident-position / normal-flip / min-angle guards, on-surface midpoint projection + endpoint fallback
    /// to prevent curved-shell deflation, sub-scale crease relaxation, O(deg) feature updates).
    fn collapse_pass_guarded(
        &mut self,
        surf: &Bvh,
        lines: &Bvh,
        project: bool,
        cos_turn: f64,
        min_angle_deg: f64,
    ) -> usize {
        let mut total = 0;
        let corner_turn = self.angle.max(60.0);
        let pos_scale = self.pos_scale();
        let f32_sep = (pos_scale * 1e-5).max(1e-8);
        let mut na: Vec<u32> = Vec::new();
        let mut nb: Vec<u32> = Vec::new();
        let mut common: Vec<u32> = Vec::new();

        for _ in 0..4 {
            let emap = self.edge_map();
            let mut is_bnd_v = vec![false; self.pos.len()];
            for (&(a, b), e) in emap.iter() {
                if e.n == 1 {
                    is_bnd_v[a as usize] = true;
                    is_bnd_v[b as usize] = true;
                    self.feat.insert((a, b));
                }
            }
            self.classify_with_corner(corner_turn);
            let vt = self.vert_tris();
            // Area-weighted vertex normals (deterministic face order) for oriented on-surface midpoint projection.
            let mut vn = vec![[0.0; 3]; self.pos.len()];
            for (i, t) in self.tris.iter().enumerate() {
                if self.tri_alive[i] {
                    let raw = self.tri_n(*t);
                    for &v in t {
                        vn[v as usize] = add(vn[v as usize], raw);
                    }
                }
            }
            let mut short: Vec<((u32, u32), f64)> = emap
                .keys
                .par_iter()
                .filter_map(|&(a, b)| {
                    let l = self.len(a, b);
                    (l < 4.0 / 5.0 * self.edge_target(a, b)).then_some(((a, b), l))
                })
                .collect();
            if short.is_empty() {
                break;
            }
            short.par_sort_by(|x, y| x.1.total_cmp(&y.1).then(x.0.cmp(&y.0)));
            let mut dirty = vec![false; self.pos.len()];
            let mut n = 0;
            for ((a, b), l) in short {
                if dirty[a as usize] || dirty[b as usize] || !self.vert_alive[a as usize] || !self.vert_alive[b as usize] {
                    continue;
                }
                let et = emap[&(a, b)];
                if et.n == 0 || et.n > 2 {
                    continue;
                }
                let is_bnd_e = et.n == 1;
                let (bnd_a, bnd_b) = (is_bnd_v[a as usize], is_bnd_v[b as usize]);
                // Never pinch an open boundary across an interior edge.
                if !is_bnd_e && bnd_a && bnd_b {
                    continue;
                }
                let target_e = self.edge_target(a, b);
                let subscale = l < 0.35 * target_e;
                let (ka, kb) = (self.kinds[a as usize], self.kinds[b as usize]);
                let is_feat = self.feat.contains(&(a, b));
                let (pa, pb) = (self.pos[a as usize], self.pos[b as usize]);
                use VertexKind::*;
                let (keep, remove, cands): (u32, u32, [Option<V3>; 3]) = if bnd_a && !bnd_b {
                    (a, b, [Some(pa), None, None])
                } else if !bnd_a && bnd_b {
                    (b, a, [Some(pb), None, None])
                } else {
                    match (ka, kb, is_feat) {
                        (Smooth, Smooth, false) => {
                            let m = mid(pa, pb);
                            let mp = if project {
                                let navg = normalize(add(vn[a as usize], vn[b as usize]));
                                let r = 0.5 * target_e;
                                surf.closest_oriented(m, navg, 0.25, r * r).map(|h| h.point).unwrap_or(m)
                            } else {
                                m
                            };
                            (a, b, [Some(mp), Some(pa), Some(pb)])
                        }
                        (Smooth, _, false) => (b, a, [Some(pb), None, None]),
                        (_, Smooth, false) => (a, b, [Some(pa), None, None]),
                        (Feature, Feature, true) => {
                            let m = mid(pa, pb);
                            let mp = if project && !lines.is_empty() {
                                let r = (0.35 * l).max(1e-12);
                                lines
                                    .closest_segment_aligned(m, sub(pb, pa), 0.5, r * r)
                                    .map(|h| h.point)
                                    .unwrap_or(m)
                            } else {
                                m
                            };
                            (a, b, [Some(mp), Some(pa), Some(pb)])
                        }
                        (Corner, Feature, true) => (a, b, [Some(pa), None, None]),
                        (Feature, Corner, true) => (b, a, [Some(pb), None, None]),
                        (Corner, Corner, true) if subscale => (a, b, [Some(pa), Some(pb), Some(mid(pa, pb))]),
                        (Corner, Corner, true) => continue,
                        // Sub-scale non-boundary interior crease-to-crease collapse (normal-flip guard still protects 90-deg edges).
                        (Corner, Feature, false) if !is_bnd_e && subscale => (a, b, [Some(pa), None, None]),
                        (Feature, Corner, false) if !is_bnd_e && subscale => (b, a, [Some(pb), None, None]),
                        (_, _, false) if !is_bnd_e && subscale => (a, b, [Some(pa), Some(pb), Some(mid(pa, pb))]),
                        _ => continue,
                    }
                };

                // Sorted 1-ring neighbours of a and b (no HashSet allocation).
                na.clear();
                for &t in &vt[a as usize] {
                    for &x in &self.tris[t as usize] {
                        if x != a {
                            na.push(x);
                        }
                    }
                }
                na.sort_unstable();
                na.dedup();
                nb.clear();
                for &t in &vt[b as usize] {
                    for &x in &self.tris[t as usize] {
                        if x != b {
                            nb.push(x);
                        }
                    }
                }
                nb.sort_unstable();
                nb.dedup();

                // Dey-Edelsbrunner-Guha vertex link condition: |N(a) ∩ N(b)| == et.n.
                common.clear();
                for &x in &na {
                    if nb.binary_search(&x).is_ok() {
                        common.push(x);
                    }
                }
                if common.len() != et.n as usize {
                    continue;
                }
                if et.n == 2 {
                    // Edge-link condition: forbid collapsing a 4-face closed tetrahedron into a 2-face pancake.
                    let (c, d) = (common[0], common[1]);
                    let has_a_cd = vt[a as usize].iter().any(|&t| {
                        let tri = self.tris[t as usize];
                        tri.contains(&c) && tri.contains(&d)
                    });
                    if has_a_cd {
                        let has_b_cd = vt[b as usize].iter().any(|&t| {
                            let tri = self.tris[t as usize];
                            tri.contains(&c) && tri.contains(&d)
                        });
                        if has_b_cd {
                            continue;
                        }
                    }
                } else {
                    // Boundary edge (et.n == 1): never delete a 1-triangle component or orphan opposite vertex c.
                    let c = common[0];
                    if (vt[a as usize].len() <= 1 && vt[b as usize].len() <= 1) || vt[c as usize].len() <= 1 {
                        continue;
                    }
                    if emap.get(&ekey(a, c)).is_some_and(|e| e.n == 1)
                        && emap.get(&ekey(b, c)).is_some_and(|e| e.n == 1)
                    {
                        continue;
                    }
                }

                // Pick the first candidate placement that passes long-edge, coincidence, normal-flip, and min-angle guards.
                let min_sep = (1e-3 * target_e).max(f32_sep);
                let target_sq = target_e * target_e;
                let mut chosen: Option<V3> = None;
                for np in cands.into_iter().flatten() {
                    let hi = 4.0 / 3.0 * self.part_target(a) * self.sizing(np);
                    let mut edge_ok = true;
                    for &x in &na {
                        if x == b {
                            continue;
                        }
                        let new_d = dist(np, self.pos[x as usize]);
                        let old_d = dist(pa, self.pos[x as usize]);
                        if new_d < min_sep || (new_d > hi && new_d > old_d + 1e-12) {
                            edge_ok = false;
                            break;
                        }
                    }
                    if !edge_ok {
                        continue;
                    }
                    for &x in &nb {
                        if x == a {
                            continue;
                        }
                        let new_d = dist(np, self.pos[x as usize]);
                        let old_d = dist(pb, self.pos[x as usize]);
                        if new_d < min_sep || (new_d > hi && new_d > old_d + 1e-12) {
                            edge_ok = false;
                            break;
                        }
                    }
                    if !edge_ok {
                        continue;
                    }
                    let mut ok = true;
                    for &t in vt[a as usize].iter().chain(vt[b as usize].iter()) {
                        let tri = self.tris[t as usize];
                        if tri.contains(&a) && tri.contains(&b) {
                            continue;
                        }
                        let old_pts = tri.map(|x| self.pos[x as usize]);
                        let new_pts = tri.map(|x| if x == a || x == b { np } else { self.pos[x as usize] });
                        let old_raw = tri_normal_raw(old_pts[0], old_pts[1], old_pts[2]);
                        let new_raw = tri_normal_raw(new_pts[0], new_pts[1], new_pts[2]);
                        let (lo, ln) = (norm(old_raw), norm(new_raw));
                        let area_eps = 1e-12 * lo.max(target_sq * 1e-6);
                        if ln <= area_eps || ln == 0.0 {
                            ok = false;
                            break;
                        }
                        if lo > 1e-15 && dot(new_raw, old_raw) < cos_turn * lo * ln {
                            ok = false;
                            break;
                        }
                        if min_angle_deg > 0.0 {
                            let new_a = crate::fair::min_angle_deg(new_pts);
                            if new_a < min_angle_deg {
                                let old_a = crate::fair::min_angle_deg(old_pts);
                                if new_a < old_a - 0.5 {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if ok {
                        chosen = Some(np);
                        break;
                    }
                }
                let Some(np) = chosen else {
                    continue;
                };

                // Apply collapse.
                for &x in na.iter().chain(nb.iter()) {
                    dirty[x as usize] = true;
                }
                dirty[a as usize] = true;
                dirty[b as usize] = true;
                for &t in &vt[remove as usize] {
                    let tri = &mut self.tris[t as usize];
                    if tri.contains(&keep) {
                        self.tri_alive[t as usize] = false;
                    } else {
                        for x in tri.iter_mut() {
                            if *x == remove {
                                *x = keep;
                            }
                        }
                    }
                }
                self.pos[keep as usize] = np;
                self.vert_alive[remove as usize] = false;
                self.feat.remove(&ekey(a, b));
                // O(deg(remove)) feature transfer (never O(|feat|)).
                let rem_nbrs = if remove == a { &na } else { &nb };
                for &o in rem_nbrs {
                    if o != keep && self.feat.remove(&ekey(remove, o)) {
                        self.feat.insert(ekey(keep, o));
                    }
                }
                n += 1;
            }
            total += n;
            if n == 0 {
                break;
            }
        }
        total
    }

    /// Guarded valence-equalizing + sliver-fixing edge flip pass (Botsch-Kobbelt 2004 + Delaunay sliver guard).
    fn flip_pass_guarded(&mut self, cos_turn: f64, min_angle_deg: f64) -> usize {
        let emap = self.edge_map();
        let pos_scale = self.pos_scale();
        let f32_sep = (pos_scale * 1e-5).max(1e-8);
        let cos_feat = self.angle.to_radians().cos();
        let cos_agree = cos_turn.max(0.5);
        let mut val = vec![0i32; self.pos.len()];
        let mut bnd = vec![false; self.pos.len()];
        for (&(a, b), e) in emap.iter() {
            val[a as usize] += 1;
            val[b as usize] += 1;
            if e.n == 1 {
                bnd[a as usize] = true;
                bnd[b as usize] = true;
            }
        }
        let tgt = |v: u32| if bnd[v as usize] { 4 } else { 6 };
        let mut dirty = vec![false; self.pos.len()];
        let mut n = 0;
        let keys: Vec<(u32, u32)> = emap.keys().copied().collect();
        for (a, b) in keys {
            let e = emap[&(a, b)];
            if e.n != 2 || self.feat.contains(&(a, b)) || dirty[a as usize] || dirty[b as usize] {
                continue;
            }
            let (mut t1, mut t2) = (e.t[0], e.t[1]);
            let mut r1 = Self::rotate_to_edge(self.tris[t1 as usize], a, b);
            if r1[0] != a {
                std::mem::swap(&mut t1, &mut t2);
                r1 = Self::rotate_to_edge(self.tris[t1 as usize], a, b);
            }
            let r2 = Self::rotate_to_edge(self.tris[t2 as usize], a, b);
            if r1[0] != a || r2[0] != b {
                continue;
            }
            let (c, d) = (r1[2], r2[2]);
            if c == d || dirty[c as usize] || dirty[d as usize] || emap.contains_key(&ekey(c, d)) {
                continue;
            }
            if val[a as usize] <= 3 || val[b as usize] <= 3 {
                continue;
            }
            if dist(self.pos[c as usize], self.pos[d as usize]) < f32_sep {
                continue;
            }
            let (r1_raw, r2_raw) = (self.tri_n(r1), self.tri_n(r2));
            let (lr1, lr2) = (norm(r1_raw), norm(r2_raw));
            if lr1 <= 1e-15 || lr2 <= 1e-15 {
                continue;
            }
            let (n1, n2) = (scale(r1_raw, 1.0 / lr1), scale(r2_raw, 1.0 / lr2));
            // Respect sharp creases even if not explicitly locked.
            if dot(n1, n2) < cos_feat {
                continue;
            }
            let dev = |x: i32, v: u32| (x - tgt(v)).abs();
            let before = dev(val[a as usize], a) + dev(val[b as usize], b) + dev(val[c as usize], c) + dev(val[d as usize], d);
            let after = dev(val[a as usize] - 1, a)
                + dev(val[b as usize] - 1, b)
                + dev(val[c as usize] + 1, c)
                + dev(val[d as usize] + 1, d);
            let (q1, q2) = ([c, a, d], [d, b, c]);
            let (m1_raw, m2_raw) = (self.tri_n(q1), self.tri_n(q2));
            let (lm1, lm2) = (norm(m1_raw), norm(m2_raw));
            let area_eps = 1e-12 * lr1.max(lr2);
            if lm1 <= area_eps || lm2 <= area_eps {
                continue;
            }
            let old_min = crate::fair::min_angle_deg(r1.map(|x| self.pos[x as usize]))
                .min(crate::fair::min_angle_deg(r2.map(|x| self.pos[x as usize])));
            let new_min = crate::fair::min_angle_deg(q1.map(|x| self.pos[x as usize]))
                .min(crate::fair::min_angle_deg(q2.map(|x| self.pos[x as usize])));
            let valence_win = after < before;
            let sliver_win = old_min < 15.0 && new_min > old_min + 5.0 && after <= before + 2;
            if !valence_win && !sliver_win {
                continue;
            }
            if min_angle_deg > 0.0 && new_min < min_angle_deg && new_min < old_min - 0.5 {
                continue;
            }
            let n_old = normalize(add(n1, n2));
            let (m1, m2) = (scale(m1_raw, 1.0 / lm1), scale(m2_raw, 1.0 / lm2));
            if dot(m1, n_old) < cos_agree || dot(m2, n_old) < cos_agree || dot(m1, m2) < dot(n1, n2) - 0.2 {
                continue;
            }
            self.tris[t1 as usize] = q1;
            self.tris[t2 as usize] = q2;
            val[a as usize] -= 1;
            val[b as usize] -= 1;
            val[c as usize] += 1;
            val[d as usize] += 1;
            for v in [a, b, c, d] {
                dirty[v as usize] = true;
            }
            n += 1;
        }
        n
    }

    /// Guarded area-weighted tangential relaxation (Botsch et al. 2010 §6.6) with normal-oriented BVH
    /// back-projection and deterministic Gauss-Seidel fold-over / non-degeneracy / coincidence rollback.
    #[allow(clippy::too_many_arguments)]
    fn smooth_pass_guarded(
        &mut self,
        lambda: f64,
        surf: &Bvh,
        lines: &Bvh,
        project: bool,
        cos_turn: f64,
        min_angle_deg: f64,
    ) {
        if lambda <= 0.0 && !project {
            return;
        }
        let corner_turn = self.angle.max(60.0);
        let emap = self.edge_map();
        for (&(a, b), e) in emap.iter() {
            if e.n == 1 {
                self.feat.insert((a, b));
            }
        }
        self.classify_with_corner(corner_turn);
        let nv = self.pos.len();
        let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for &(a, b) in emap.keys() {
            nb[a as usize].push(b);
            nb[b as usize].push(a);
        }
        for l in nb.iter_mut() {
            l.sort_unstable();
        }
        let vt = self.vert_tris();
        // Per-vertex barycentric area (1/3 sum of incident triangle areas) and area-weighted vertex normal.
        let mut varea = vec![0.0f64; nv];
        let mut vn = vec![[0.0; 3]; nv];
        for (i, t) in self.tris.iter().enumerate() {
            if self.tri_alive[i] {
                let raw = self.tri_n(*t);
                let a_third = (0.5 / 3.0) * norm(raw);
                for &v in t {
                    varea[v as usize] += a_third;
                    vn[v as usize] = add(vn[v as usize], raw);
                }
            }
        }
        let local_edge: Vec<f64> = (0..nv)
            .map(|v| {
                if nb[v].is_empty() {
                    self.part_target(v as u32)
                } else {
                    let s: f64 = nb[v].iter().map(|&u| dist(self.pos[v], self.pos[u as usize])).sum();
                    s / nb[v].len() as f64
                }
            })
            .collect();

        // Phase 1 (parallel, read-only on `self.pos`): deterministic candidate positions (1 vs 16 threads identical).
        let cand: Vec<V3> = (0..nv)
            .into_par_iter()
            .map(|v| {
                let p = self.pos[v];
                if !self.vert_alive[v] || nb[v].is_empty() {
                    return p;
                }
                match self.kinds[v] {
                    VertexKind::Corner => p,
                    VertexKind::Smooth => {
                        let mut wsum = 0.0;
                        let mut acc = [0.0; 3];
                        for &x in &nb[v] {
                            let w = varea[x as usize];
                            if w > 0.0 {
                                acc = add(acc, scale(self.pos[x as usize], w));
                                wsum += w;
                            }
                        }
                        let g = if wsum > 0.0 {
                            scale(acc, 1.0 / wsum)
                        } else {
                            scale(nb[v].iter().fold([0.0; 3], |s, &x| add(s, self.pos[x as usize])), 1.0 / nb[v].len() as f64)
                        };
                        let n = normalize(vn[v]);
                        let d = sub(g, p);
                        let q = add(p, scale(sub(d, scale(n, dot(n, d))), lambda));
                        if !project {
                            return q;
                        }
                        let le = local_edge[v].max(1e-12);
                        let max_r = (0.75 * le).max(0.5 * self.part_target(v as u32));
                        if let Some(hit) = surf.closest_oriented(q, n, 0.25, max_r * max_r) {
                            hit.point
                        } else if let Some(hit) = surf.closest(q) {
                            // Fallback only within tight radius so we never jump across a thin wall.
                            if hit.dist2 <= (0.25 * le) * (0.25 * le) { hit.point } else { q }
                        } else {
                            q
                        }
                    }
                    VertexKind::Feature => {
                        let fnb: Vec<u32> = nb[v].iter().copied().filter(|&x| self.feat.contains(&ekey(v as u32, x))).collect();
                        if fnb.len() != 2 {
                            return p;
                        }
                        let (p0, p1) = (self.pos[fnb[0] as usize], self.pos[fnb[1] as usize]);
                        let q = lerp(p, mid(p0, p1), lambda);
                        if !project || lines.is_empty() {
                            return q;
                        }
                        let chord_v = sub(p1, p0);
                        let chord = norm(chord_v);
                        let max_r = (0.35 * chord).max(1e-12);
                        if let Some(hit) = lines.closest_segment_aligned(q, chord_v, 0.5, max_r * max_r) {
                            hit.point
                        } else {
                            // Stay on the local feature polyline (never jump to another part's crease).
                            let q0 = closest_on_segment(q, p, p0);
                            let q1 = closest_on_segment(q, p, p1);
                            if dist2(q, q0) <= dist2(q, q1) { q0 } else { q1 }
                        }
                    }
                }
            })
            .collect();

        // Phase 2 (deterministic Gauss-Seidel acceptance with backtracking): guarantees 0 fold-overs, 0 zero-area
        // triangles, and 0 adjacent-vertex collapses to identical f32 coordinates.
        let pos_scale = self.pos_scale();
        let f32_sep = (pos_scale * 1e-5).max(1e-8);
        for v in 0..nv {
            if !self.vert_alive[v] || vt[v].is_empty() {
                continue;
            }
            let p_old = self.pos[v];
            let p_cand = cand[v];
            if dist2(p_old, p_cand) <= 1e-30 {
                continue;
            }
            let min_sep = (1e-3 * local_edge[v]).max(f32_sep);
            let target_sq = self.part_target(v as u32).powi(2);
            for alpha in [1.0, 0.5, 0.25] {
                let p_new = if alpha == 1.0 { p_cand } else { lerp(p_old, p_cand, alpha) };
                if nb[v].iter().any(|&u| dist(p_new, self.pos[u as usize]) < min_sep) {
                    continue;
                }
                let mut ok = true;
                for &t in &vt[v] {
                    let tri = self.tris[t as usize];
                    let old_pts = tri.map(|x| self.pos[x as usize]);
                    let new_pts = tri.map(|x| if x as usize == v { p_new } else { self.pos[x as usize] });
                    let old_raw = tri_normal_raw(old_pts[0], old_pts[1], old_pts[2]);
                    let new_raw = tri_normal_raw(new_pts[0], new_pts[1], new_pts[2]);
                    let (lo, ln) = (norm(old_raw), norm(new_raw));
                    let area_eps = 1e-12 * lo.max(target_sq * 1e-6);
                    if ln <= area_eps || ln == 0.0 {
                        ok = false;
                        break;
                    }
                    if lo > 1e-15 && dot(new_raw, old_raw) < cos_turn * lo * ln {
                        ok = false;
                        break;
                    }
                    if min_angle_deg > 0.0 {
                        let new_a = crate::fair::min_angle_deg(new_pts);
                        if new_a < min_angle_deg {
                            let old_a = crate::fair::min_angle_deg(old_pts);
                            if new_a < old_a - 0.5 {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if ok {
                    self.pos[v] = p_new;
                    break;
                }
            }
        }
    }
}

/// Nyquist + budget-capacity filter for interior crease features in guarded mode.
/// Boundary edges are always preserved; interior crease chains shorter than `2 * target_edge` are dropped, and if
/// total interior crease length exceeds what `target_edge` can represent without stalling (`0.35 * F_est * L`),
/// oversized noisy webs (< 60° mean dihedral) are raised to 60° and chains are kept strongest-first up to the cap.
fn filter_features_for_scale(
    m: &TriMesh,
    raw: &HashSet<(u32, u32)>,
    target_edge: f64,
    parts: Option<&PartTargets>,
) -> HashSet<(u32, u32)> {
    type CreaseEdge = ((u32, u32), f64, f64);
    let et = crate::edges::EdgeTable::build(&m.triangles);
    let normals: Vec<V3> = (0..m.n_faces()).map(|f| m.face_normal(f)).collect();
    let mut out: HashSet<(u32, u32)> = HashSet::new();
    let mut interior: Vec<CreaseEdge> = Vec::new(); // (edge, len, dih_deg)
    for e in 0..et.len() {
        let k = crate::edges::unkey(et.keys[e]);
        let inc = et.incidences(e);
        if inc.len() != 2 {
            out.insert(k);
        } else if raw.contains(&k) {
            let (f0, f1) = ((inc[0] >> 2) as usize, (inc[1] >> 2) as usize);
            let dih = dot(normals[f0], normals[f1]).clamp(-1.0, 1.0).acos().to_degrees();
            let l = dist(m.positions[k.0 as usize], m.positions[k.1 as usize]);
            interior.push((k, l, dih));
        }
    }
    if interior.is_empty() {
        return out;
    }
    // FYM-FIX334: a chain is measured against the target edge of the part it lies on
    let min_chain_len = |v: u32| 2.0 * target_edge * parts.map_or(1.0, |p| p.scale_of(v));
    let area = m.area();
    let f_est = (4.0 * area / (3f64.sqrt() * target_edge * target_edge)).max(4.0);
    let len_cap = 0.35 * f_est * target_edge;

    struct Chain {
        edges: Vec<(u32, u32)>,
        arc_len: f64,
        mean_dih: f64,
        min_edge: (u32, u32),
    }
    let build_chains = |edges: &[CreaseEdge]| -> Vec<Chain> {
        let mut dsu = crate::edges::Dsu::new(m.n_verts());
        for &(k, _, _) in edges {
            dsu.union(k.0, k.1);
        }
        let mut groups: std::collections::BTreeMap<u32, Vec<CreaseEdge>> = std::collections::BTreeMap::new();
        for &item in edges {
            groups.entry(dsu.find(item.0.0)).or_default().push(item);
        }
        let mut chains = Vec::new();
        for (_r, items) in groups {
            let arc_len: f64 = items.iter().map(|x| x.1).sum();
            if arc_len < min_chain_len(items[0].0 .0) {
                continue;
            }
            let dih_len: f64 = items.iter().map(|x| x.1 * x.2).sum();
            let mean_dih = if arc_len > 0.0 { dih_len / arc_len } else { 0.0 };
            let min_edge = items.iter().map(|x| x.0).min().unwrap();
            chains.push(Chain {
                edges: items.into_iter().map(|x| x.0).collect(),
                arc_len,
                mean_dih,
                min_edge,
            });
        }
        chains
    };

    let mut chains: Vec<Chain> = Vec::new();
    for ch in build_chains(&interior) {
        if ch.arc_len > len_cap && ch.mean_dih < 60.0 {
            // Giant noisy crease web (e.g. photogrammetry rock ridges): promote only true sharp >= 60° creases.
            let ch_set: HashSet<(u32, u32)> = ch.edges.iter().copied().collect();
            let sharp: Vec<CreaseEdge> =
                interior.iter().copied().filter(|(k, _, dih)| ch_set.contains(k) && *dih >= 60.0).collect();
            chains.extend(build_chains(&sharp));
        } else {
            chains.push(ch);
        }
    }
    // Strongest, longest chains first; deterministic tie-break by min_edge.
    chains.sort_by(|a, b| {
        (b.mean_dih * b.arc_len)
            .total_cmp(&(a.mean_dih * a.arc_len))
            .then(a.min_edge.cmp(&b.min_edge))
    });
    let mut acc = 0.0;
    for ch in chains {
        if acc + ch.arc_len <= len_cap || (acc == 0.0 && ch.mean_dih >= 60.0 && ch.arc_len <= 1.5 * len_cap) {
            for e in ch.edges {
                out.insert(e);
            }
            acc += ch.arc_len;
        }
    }
    out
}

/// Remesh `input` toward equilateral triangles of edge length `params.target_edge` (scaled by the guides'
/// density field). The input must be an edge-manifold, consistently oriented mesh (boundaries are fine):
/// run the shell / cleanup stage first for raw voxel or AI meshes.
pub fn remesh_isotropic(
    input: &TriMesh,
    params: &IsotropicParams,
    guides: Option<&Guides>,
) -> crate::Result<(TriMesh, RemeshStats)> {
    remesh_isotropic_with_features(input, params, guides, None)
}

/// As [`remesh_isotropic`], using a precomputed [`crate::features::FeatureSet`] on `input` when supplied (and every
/// edge index is in range for `input`).
pub fn remesh_isotropic_with_features(
    input: &TriMesh,
    params: &IsotropicParams,
    guides: Option<&Guides>,
    precomputed_features: Option<&crate::features::FeatureSet>,
) -> crate::Result<(TriMesh, RemeshStats)> {
    remesh_isotropic_with_ref(input, None, None, params, guides, precomputed_features)
}

/// As [`remesh_isotropic_with_features`], allowing the caller to supply a prebuilt reference surface / feature-line
/// [`Bvh`] (e.g. the original un-decimated input surface shared across outer budget iterations).
pub fn remesh_isotropic_with_ref(
    input: &TriMesh,
    ref_surface: Option<&Bvh>,
    ref_lines: Option<&Bvh>,
    params: &IsotropicParams,
    guides: Option<&Guides>,
    precomputed_features: Option<&crate::features::FeatureSet>,
) -> crate::Result<(TriMesh, RemeshStats)> {
    remesh_isotropic_planned(input, ref_surface, ref_lines, params, None, guides, precomputed_features).map(|(m, st, _)| (m, st))
}

/// As [`remesh_isotropic_with_ref`], with the per-part edges of a face budget: `plan` and the owner of every input face
/// ([`PartPlan::owner`]) replace `params.part_sizing`. Also returns the owner of every output face (empty without a plan):
/// a new vertex takes the owner of the edge it splits, so a part that breaks in two keeps it on both halves.
pub(crate) fn remesh_isotropic_planned(
    input: &TriMesh,
    ref_surface: Option<&Bvh>,
    ref_lines: Option<&Bvh>,
    params: &IsotropicParams,
    plan: Option<(&PartPlan, &[u32])>,
    guides: Option<&Guides>,
    precomputed_features: Option<&crate::features::FeatureSet>,
) -> crate::Result<(TriMesh, RemeshStats, Vec<u32>)> {
    if !(params.target_edge.is_finite() && params.target_edge > 0.0) {
        return Err(crate::Error::Invalid("target_edge must be > 0".into()));
    }
    // The guarded path range-checks `smoothing`; the legacy path must at least refuse NaN / infinity, which would
    // otherwise silently turn every relaxed vertex position into NaN in the returned mesh.
    if !params.smoothing.is_finite() {
        return Err(crate::Error::Invalid(format!("smoothing must be a finite number, got '{}'", params.smoothing)));
    }
    if params.guarded {
        crate::bounds::check_remesh_guarded_params(
            "",
            Some(params.smoothing),
            Some(params.max_normal_turn_deg),
            params.min_angle_deg,
        )?;
    }
    let rep = topology_report(input);
    if rep.nonmanifold_edges > 0 || rep.inconsistent_edges > 0 || rep.degenerate_faces > 0 {
        return Err(crate::Error::Topology(format!(
            "input needs cleanup first: {} non-manifold, {} inconsistent edges, {} degenerate faces",
            rep.nonmanifold_edges, rep.inconsistent_edges, rep.degenerate_faces
        )));
    }
    let parts = match plan {
        Some((p, owner)) => Some(PartTargets::planned(p, owner, input, params.target_edge)),
        None => params.part_sizing.then(|| PartTargets::of(input, params.target_edge)).flatten(),
    };
    let max_out_faces = crate::bounds::max_faces(input.n_faces());
    {
        let max_scale = guides
            .map(|g| g.density.iter().map(|d| d.scale).fold(1.0_f64, f64::max))
            .unwrap_or(1.0);
        let split_hi = (4.0 / 3.0) * params.target_edge * max_scale;
        if split_hi.is_finite() && split_hi > 0.0 {
            let et = crate::edges::EdgeTable::build(&input.triangles);
            let mut est_faces = input.n_faces();
            for (ei, &k) in et.keys.iter().enumerate() {
                let (a, b) = crate::edges::unkey(k);
                let (Some(&pa), Some(&pb)) = (input.positions.get(a as usize), input.positions.get(b as usize)) else {
                    continue;
                };
                let len = dist(pa, pb);
                let split_hi = split_hi * parts.as_ref().map_or(1.0, |p| p.scale_of(a));
                if len > split_hi {
                    let segs_minus_1 = (len / split_hi) as usize;
                    est_faces = est_faces.saturating_add(segs_minus_1.saturating_mul(et.degree(ei)));
                    if est_faces > max_out_faces {
                        return Err(crate::Error::Invalid(format!(
                            "target_edge {} splits input edges into more than the maximum {max_out_faces} faces (extreme sliver aspect ratio; run fymesher clean or raise --target-edge)",
                            crate::bounds::short_f64(params.target_edge)
                        )));
                    }
                }
            }
        }
    }
    let angle = guides
        .and_then(|g| g.features.as_ref())
        .and_then(|f| f.sharp_angle_deg)
        .unwrap_or(params.feature_angle_deg);
    let nv = input.n_verts();
    let has_precomputed =
        precomputed_features.is_some_and(|f| f.edges.iter().all(|&(a, b)| (a as usize) < nv && (b as usize) < nv));
    let mut fs = match precomputed_features.filter(|_| has_precomputed) {
        Some(given) => {
            let mut f = crate::features::FeatureSet { edges: given.edges.clone(), kinds: Vec::new() };
            f.classify_with_turn(&input.positions, if params.guarded { angle.max(60.0) } else { angle });
            f
        }
        None => match &params.features {
            FeatureMode::Dihedral => {
                // M0 path; guide feature strokes are added by the voting path only
                detect_features(input, angle)
            }
            FeatureMode::Voting(vp) => {
                let vp = VotingParams { angle_hi: angle, angle_lo: vp.angle_lo.min(angle), ..vp.clone() };
                detect_features_voting(input, &vp, guides)
            }
        },
    };
    if params.guarded {
        if !has_precomputed {
            fs.edges = filter_features_for_scale(input, &fs.edges, params.target_edge, parts.as_ref());
        }
        fs.classify_with_turn(&input.positions, angle.max(60.0));
    }
    let owned_surf = if ref_surface.is_none() { Some(Bvh::from_mesh(input)) } else { None };
    let surf = ref_surface.unwrap_or_else(|| owned_surf.as_ref().unwrap());
    let owned_lines = if ref_lines.is_none() {
        let mut fedges: Vec<(u32, u32)> = fs.edges.iter().copied().collect();
        fedges.sort_unstable();
        let segs: Vec<(V3, V3)> =
            fedges.iter().map(|&(a, b)| (input.positions[a as usize], input.positions[b as usize])).collect();
        Some(Bvh::from_segments(&segs))
    } else {
        None
    };
    let lines = ref_lines.unwrap_or_else(|| owned_lines.as_ref().unwrap());
    let mut st = State {
        pos: input.positions.clone(),
        tris: input.triangles.clone(),
        tri_alive: vec![true; input.n_faces()],
        vert_alive: vec![true; input.n_verts()],
        feat: fs.edges.clone(),
        kinds: fs.kinds.clone(),
        target: params.target_edge,
        parts,
        guides,
        angle,
    };
    let mut stats = RemeshStats { input_faces: input.n_faces(), feature_edges_in: fs.edges.len(), ..Default::default() };
    if params.guarded {
        let cos_turn = params.max_normal_turn_deg.to_radians().cos();
        crate::progress::stage("remesh");
        for it in 0..params.iterations {
            crate::progress::tick(it, params.iterations);
            stats.splits += st.split_pass_guarded();
            stats.collapses += st.collapse_pass_guarded(surf, lines, params.project, cos_turn, params.min_angle_deg);
            st.compact();
            stats.flips += st.flip_pass_guarded(cos_turn, params.min_angle_deg);
            st.smooth_pass_guarded(params.smoothing, surf, lines, params.project, cos_turn, params.min_angle_deg);
            stats.iterations += 1;
        }
    } else {
        crate::progress::stage("remesh");
        for it in 0..params.iterations {
            crate::progress::tick(it, params.iterations);
            stats.splits += st.split_pass();
            stats.collapses += st.collapse_pass();
            st.compact();
            stats.flips += st.flip_pass();
            st.smooth_pass(params.smoothing, surf, lines, params.project);
            stats.iterations += 1;
        }
    }
    st.compact();
    stats.output_faces = st.tris.len();
    stats.output_vertices = st.pos.len();
    stats.feature_edges_out = st.feat.len();
    let owner = match (&st.parts, plan) {
        (Some(p), Some(_)) => st.tris.iter().map(|t| p.part[t[0] as usize]).collect(),
        _ => Vec::new(),
    };
    Ok((TriMesh::new(st.pos, st.tris), stats, owner))
}

/// Light guarded flip + tangential smoothing polish (no splits or collapses, so face count stays exact).
/// Used after an optional final QEM budget trim to restore equilateral triangle shapes without flipping faces.
pub(crate) fn polish_guarded_with_ref(
    input: &TriMesh,
    ref_surface: &Bvh,
    target_edge: f64,
    feature_angle_deg: f64,
    max_normal_turn_deg: f64,
    min_angle_deg: f64,
    rounds: usize,
) -> TriMesh {
    let rep = topology_report(input);
    if rep.nonmanifold_edges > 0 || rep.inconsistent_edges > 0 || rep.degenerate_faces > 0 || rounds == 0 {
        return input.clone();
    }
    let fs = detect_features(input, feature_angle_deg);
    let mut fedges: Vec<(u32, u32)> = fs.edges.iter().copied().collect();
    fedges.sort_unstable();
    let segs: Vec<(V3, V3)> =
        fedges.iter().map(|&(a, b)| (input.positions[a as usize], input.positions[b as usize])).collect();
    let lines = Bvh::from_segments(&segs);
    let mut st = State {
        pos: input.positions.clone(),
        tris: input.triangles.clone(),
        tri_alive: vec![true; input.n_faces()],
        vert_alive: vec![true; input.n_verts()],
        feat: fs.edges,
        kinds: fs.kinds,
        target: target_edge,
        parts: None,
        guides: None,
        angle: feature_angle_deg,
    };
    let cos_turn = max_normal_turn_deg.to_radians().cos();
    for _ in 0..rounds {
        st.flip_pass_guarded(cos_turn, min_angle_deg);
        st.smooth_pass_guarded(0.25, ref_surface, &lines, true, cos_turn, min_angle_deg);
    }
    st.compact();
    TriMesh::new(st.pos, st.tris)
}

#[cfg(test)]
mod part_sizing_tests {
    use super::*;

    /// FYM-FIX334: one part is left alone; many small parts are refined only up to the stated share of extra faces.
    #[test]
    fn fix334_per_part_sizing_leaves_one_part_alone_and_stays_under_its_ceiling() {
        let big = crate::primitives::icosphere(1.0, 3);
        let target = 0.1;
        assert!(PartTargets::of(&big, target).is_none(), "one part");
        let mut m = big.clone();
        for k in 0..100 {
            let mut small = crate::primitives::icosphere(0.02, 1);
            small.positions.iter_mut().for_each(|p| p[0] += 2.0 + 0.1 * k as f64);
            let at = m.positions.len() as u32;
            m.positions.extend(&small.positions);
            m.triangles.extend(small.triangles.iter().map(|t| t.map(|v| v + at)));
        }
        let p = PartTargets::of(&m, target).expect("small parts");
        let faces = |a: f64, l: f64| 4.0 * a / (3f64.sqrt() * l * l);
        let small_area = crate::primitives::icosphere(0.02, 1).area();
        let refined: Vec<f64> = p.scale.iter().copied().filter(|&f| f < 1.0).collect();
        let extra: f64 = refined.iter().map(|f| faces(small_area, f * target) - faces(small_area, target)).sum();
        assert!(!refined.is_empty() && refined.len() < 100, "{} refined", refined.len());
        assert!(extra <= PART_SIZING_MAX_EXTRA * faces(m.area(), target) * (1.0 + 1e-9), "{extra}");
        assert_eq!(p.scale[0], 1.0, "the big part keeps the model's edge");
    }
}

#[cfg(test)]
mod nonfinite_smoothing_tests {
    use super::*;

    fn octahedron() -> TriMesh {
        let pos: Vec<V3> = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let tris = vec![[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]];
        TriMesh::new(pos, tris)
    }

    #[test]
    fn legacy_and_guarded_reject_non_finite_smoothing() {
        let m = octahedron();
        for guarded in [false, true] {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let params = IsotropicParams {
                    target_edge: 0.5,
                    iterations: 1,
                    smoothing: bad,
                    guarded,
                    ..IsotropicParams::default()
                };
                assert!(
                    remesh_isotropic(&m, &params, None).is_err(),
                    "guarded={guarded} smoothing={bad} must be rejected"
                );
            }
        }
    }
}
