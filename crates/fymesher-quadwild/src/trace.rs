// SPDX-License-Identifier: GPL-3.0-or-later
//! Field-aligned separatrix tracing (QuadWild, Pietroni et al. 2021, §4: tracing from singularities and feature
//! corners; motorcycle-graph style simultaneous growth so every trace ends on an earlier curve -> a T-mesh).
//!
//! A trace starts at a vertex with a field direction, walks face by face along the nearest field direction and is
//! inserted into the mesh as it goes (`DynMesh::split_edge`), so it is always a chain of mesh edges. It stops when it
//! meets any cut (feature or trace): that is the T-junction. Nothing here knows any shape: only the field, the cuts
//! and the sector quarter-turn counts decide where traces start.

use crate::dynmesh::{sectors, DynMesh, Sector, FEATURE};
use fymesher_core::math::*;
use std::f64::consts::FRAC_PI_2;

#[derive(Clone, Debug, Default)]
pub struct TraceParams {
    /// A crossing closer than this (fraction of the edge) to an end vertex goes through the vertex (no sliver).
    pub snap_t: f64,
    /// Longest trace (x bounding-box diagonal); longer = dangling (removed).
    pub max_len_rel: f64,
    /// Max steps per trace (safety).
    pub max_steps: usize,
    /// Free singularities closer than this (mesh units) are clustered (0 = off).
    pub cluster_r: f64,
    /// A trace joins a dangling line end coming toward it within this distance (mesh units; 0 = off).
    pub attract_r: f64,
    /// A step shorter than this (mesh units) counts as tiny; more than 8 in a row = the trace crawls: dangling.
    pub min_step: f64,
}

impl TraceParams {
    pub fn new() -> Self {
        TraceParams { snap_t: 0.2, max_len_rel: 3.0, max_steps: 20_000, cluster_r: 0.0, attract_r: 0.0, min_step: 0.0 }
    }
}

#[derive(Clone, Debug)]
pub struct Trace {
    pub id: usize,
    /// Mesh vertices of the trace (updated when an edge of it is split later).
    pub verts: Vec<u32>,
    pub alive: bool,
    /// Ended on a cut (true) or dangling (false).
    pub closed: bool,
    pub length: f64,
    /// Emitted by a repair round (not by the initial emitters).
    pub repair: bool,
}

/// One trace to start: from vertex `v`, first face `f`, direction `d`.
#[derive(Clone, Copy, Debug)]
pub struct Seed {
    pub v: u32,
    pub f: u32,
    pub d: V3,
}

struct Active {
    id: usize,
    cur: u32,
    d: V3,
    /// First step: the face the direction starts in.
    first_face: Option<u32>,
    steps: usize,
    /// Consecutive steps shorter than `TraceParams::min_step` (a trace crawling along ever thinner split triangles).
    tiny: usize,
}

/// Where a ray from vertex `u` along `d` leaves the face (u, a, b): parameter t on edge (a, b) or None.
fn exit_param(m: &DynMesh, f: u32, u: u32, d: V3) -> Option<(u32, u32, f64)> {
    let [_, a, b] = m.rot(f, u);
    let (pu, pa, pb) = (m.pos[u as usize], m.pos[a as usize], m.pos[b as usize]);
    let n = m.nrm[f as usize];
    // 2D frame in the face plane
    let e1 = normalize(sub(pa, pu));
    let e2 = cross(n, e1);
    let to2 = |p: V3| -> [f64; 2] {
        let q = sub(p, pu);
        [dot(q, e1), dot(q, e2)]
    };
    let (qa, qb) = (to2(pa), to2(pb));
    let dd = [dot(d, e1), dot(d, e2)];
    // solve s * dd = qa + t (qb - qa)
    let ex = [qb[0] - qa[0], qb[1] - qa[1]];
    let den = dd[0] * (-ex[1]) - dd[1] * (-ex[0]);
    if den.abs() < 1e-18 {
        return None;
    }
    let s = (qa[0] * (-ex[1]) - qa[1] * (-ex[0])) / den;
    let t = (dd[0] * qa[1] - dd[1] * qa[0]) / den;
    if s <= 0.0 {
        return None;
    }
    Some((a, b, t))
}

/// Pick the face of `u`'s fan whose wedge holds the field direction nearest to `d` (and that direction).
fn wedge_for(m: &DynMesh, u: u32, d: V3) -> Option<(u32, V3)> {
    let pu = m.pos[u as usize];
    let mut best: Option<(f64, u32, V3)> = None;
    for &f in &m.vf[u as usize] {
        let [_, a, b] = m.rot(f, u);
        let n = m.nrm[f as usize];
        let (ea, eb) = (sub(m.pos[a as usize], pu), sub(m.pos[b as usize], pu));
        // nearest of the four field directions
        let base = m.dir[f as usize];
        let perp = cross(n, base);
        let mut c = base;
        let mut cbest = f64::NEG_INFINITY;
        for cand in [base, perp, scale(base, -1.0), scale(perp, -1.0)] {
            let s = dot(cand, d);
            if s > cbest {
                cbest = s;
                c = cand;
            }
        }
        let inside = dot(cross(ea, c), n) >= -1e-9 * norm(ea) && dot(cross(c, eb), n) >= -1e-9 * norm(eb);
        if inside && cbest > 0.0 && best.as_ref().map(|x| cbest > x.0).unwrap_or(true) {
            best = Some((cbest, f, c));
        }
    }
    if let Some((_, f, c)) = best {
        return Some((f, c));
    }
    // no face holds a matching field direction: follow d itself (projected) in the face whose wedge holds it
    for &f in &m.vf[u as usize] {
        let [_, a, b] = m.rot(f, u);
        let n = m.nrm[f as usize];
        let dp = normalize(sub(d, scale(n, dot(d, n))));
        let (ea, eb) = (sub(m.pos[a as usize], pu), sub(m.pos[b as usize], pu));
        if dot(cross(ea, dp), n) >= 0.0 && dot(cross(dp, eb), n) >= 0.0 {
            return Some((f, dp));
        }
    }
    None
}

pub struct Tracer {
    pub traces: Vec<Trace>,
    pub p: TraceParams,
    pub diag: f64,
}

impl Tracer {
    pub fn new(p: TraceParams, diag: f64) -> Self {
        Tracer { traces: Vec::new(), p, diag }
    }

    /// Split a cut edge (a, b), keeping the owning trace's vertex list in order.
    fn split_cut_edge(&mut self, m: &mut DynMesh, a: u32, b: u32, t: f64) -> u32 {
        let owner = m.cut.get(&fymesher_core::mesh::ekey(a, b)).copied();
        let x = m.split_edge(a, b, t);
        if let Some(o) = owner {
            if o < self.traces.len() {
                let vs = &mut self.traces[o].verts;
                for k in 0..vs.len().saturating_sub(1) {
                    if (vs[k] == a && vs[k + 1] == b) || (vs[k] == b && vs[k + 1] == a) {
                        vs.insert(k + 1, x);
                        break;
                    }
                }
            }
        }
        x
    }

    /// Grow all seeds at once (one step each per round) until every trace has met a cut or ran out of length.
    pub fn grow(&mut self, m: &mut DynMesh, seeds: &[Seed], repair: bool) -> Vec<usize> {
        let mut act: Vec<Active> = Vec::new();
        let mut ids = Vec::new();
        for s in seeds {
            let id = self.traces.len();
            self.traces.push(Trace { id, verts: vec![s.v], alive: true, closed: false, length: 0.0, repair });
            act.push(Active { id, cur: s.v, d: s.d, first_face: Some(s.f), steps: 0, tiny: 0 });
            ids.push(id);
        }
        let max_len = self.p.max_len_rel * self.diag;
        while !act.is_empty() {
            let mut next_act = Vec::with_capacity(act.len());
            for mut a in std::mem::take(&mut act) {
                match self.step(m, &mut a, max_len) {
                    StepResult::Continue => next_act.push(a),
                    StepResult::Hit => {
                        self.traces[a.id].closed = true;
                    }
                    StepResult::Dangling => {
                        self.traces[a.id].closed = false;
                    }
                }
            }
            act = next_act;
        }
        ids
    }

    fn step(&mut self, m: &mut DynMesh, a: &mut Active, max_len: f64) -> StepResult {
        a.steps += 1;
        if a.steps > self.p.max_steps || self.traces[a.id].length > max_len {
            return StepResult::Dangling;
        }
        if self.traces[a.id].closed {
            // another trace connected to this one's tip (head-on): done
            return StepResult::Hit;
        }
        let u = a.cur;
        if self.p.attract_r > 0.0 && self.traces[a.id].verts.len() > 1 {
            if let Some(path) = self.attract(m, a.id, u, a.d) {
                let mut prev = u;
                for &w in &path {
                    let len = dist(m.pos[prev as usize], m.pos[w as usize]);
                    m.set_cut(prev, w, a.id);
                    let tr = &mut self.traces[a.id];
                    tr.verts.push(w);
                    tr.length += len;
                    prev = w;
                }
                let end = *path.last().unwrap();
                // the other line's tip: if it is a growing trace, it stops here too
                for t in self.traces.iter_mut() {
                    if t.id != a.id && !t.closed && t.verts.last() == Some(&end) {
                        t.closed = true;
                    }
                }
                a.cur = end;
                return StepResult::Hit;
            }
        }
        let (f, d) = match a.first_face.take() {
            Some(f) if m.tri.get(f as usize).map(|t| t.contains(&u)).unwrap_or(false) => (f, a.d),
            _ => match wedge_for(m, u, a.d) {
                Some(x) => x,
                None => return StepResult::Dangling,
            },
        };
        let Some((ea, eb, t0)) = exit_param(m, f, u, d) else {
            return StepResult::Dangling;
        };
        let t = t0.clamp(0.0, 1.0);
        let cut_ab = m.is_cut(ea, eb);
        let st = self.p.snap_t;
        // where the trace goes next (an existing vertex or a new split vertex)
        let mut nxt = if t < st && !m.is_cut(u, ea) {
            ea
        } else if t > 1.0 - st && !m.is_cut(u, eb) {
            eb
        } else {
            let tt = t.clamp(st.min(0.5), (1.0 - st).max(0.5));
            if cut_ab {
                self.split_cut_edge(m, ea, eb, tt)
            } else {
                m.split_edge(ea, eb, tt)
            }
        };
        if nxt == u {
            return StepResult::Dangling;
        }
        let hit = cut_ab || m.cut_deg[nxt as usize] > 0;
        if m.is_cut(u, nxt) {
            // would run along an existing cut: end here
            if u != self.traces[a.id].verts[0] || self.traces[a.id].verts.len() > 1 {
                return StepResult::Hit;
            }
            // first step along a cut: try the other end of the edge
            let alt = if nxt == ea { eb } else { ea };
            if m.is_cut(u, alt) {
                return StepResult::Dangling;
            }
            nxt = alt;
        }
        let len = dist(m.pos[u as usize], m.pos[nxt as usize]);
        if len < self.p.min_step {
            a.tiny += 1;
            if a.tiny > 8 {
                return StepResult::Dangling;
            }
        } else {
            a.tiny = 0;
        }
        m.set_cut(u, nxt, a.id);
        let tr = &mut self.traces[a.id];
        tr.verts.push(nxt);
        tr.length += len;
        a.cur = nxt;
        a.d = d;
        if hit {
            StepResult::Hit
        } else {
            StepResult::Continue
        }
    }

    /// A dangling end of another line (cut degree 1) close ahead, whose line comes toward this trace (head-on): the
    /// shortest non-cut edge path to it (within `attract_r`), so the two lines join into one instead of meeting at a
    /// shallow angle (a cusp patch) or passing side by side (a sliver).
    fn attract(&self, m: &DynMesh, id: usize, u: u32, d: V3) -> Option<Vec<u32>> {
        let r = self.p.attract_r;
        let pu = m.pos[u as usize];
        let own: std::collections::HashSet<u32> = self.traces[id].verts.iter().copied().collect();
        // Dijkstra over non-cut edges from u, radius r
        let mut best: Option<(f64, u32)> = None;
        let mut distm: std::collections::HashMap<u32, (f64, u32)> = std::collections::HashMap::new();
        distm.insert(u, (0.0, u));
        let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, u32)>> = std::collections::BinaryHeap::new();
        heap.push(std::cmp::Reverse((0, u)));
        while let Some(std::cmp::Reverse((dk, v))) = heap.pop() {
            let dv = f64::from_bits(dk);
            if dv > distm[&v].0 {
                continue;
            }
            if v != u && m.cut_deg[v as usize] == 1 && !own.contains(&v) {
                // the tip's outward direction
                let q = m.vf[v as usize].iter().flat_map(|&f| m.tri[f as usize]).find(|&w| w != v && m.is_cut(v, w));
                if let Some(q) = q {
                    let out = normalize(sub(m.pos[v as usize], m.pos[q as usize]));
                    let ahead = dot(sub(m.pos[v as usize], pu), d);
                    if dot(out, d) < -0.5 && ahead > 0.0 && best.map(|b| dv < b.0).unwrap_or(true) {
                        best = Some((dv, v));
                    }
                }
                continue;
            }
            if v != u && m.cut_deg[v as usize] > 0 {
                continue; // do not walk along or across other lines
            }
            for &f in &m.vf[v as usize] {
                for w in m.tri[f as usize] {
                    if w == v || m.is_cut(v, w) || own.contains(&w) {
                        continue;
                    }
                    let nd = dv + dist(m.pos[v as usize], m.pos[w as usize]);
                    if nd <= r && distm.get(&w).map(|x| nd < x.0).unwrap_or(true) {
                        distm.insert(w, (nd, v));
                        heap.push(std::cmp::Reverse((nd.to_bits(), w)));
                    }
                }
            }
        }
        let (_, t) = best?;
        let mut path = vec![t];
        let mut cur = t;
        while distm[&cur].1 != u {
            cur = distm[&cur].1;
            path.push(cur);
        }
        path.reverse();
        Some(path)
    }

    /// Remove a trace's cut edges (the mesh splits stay).
    pub fn kill(&mut self, m: &mut DynMesh, id: usize) {
        let vs = self.traces[id].verts.clone();
        for w in vs.windows(2) {
            if m.cut.get(&fymesher_core::mesh::ekey(w[0], w[1])) == Some(&id) {
                m.clear_cut(w[0], w[1]);
            }
        }
        self.traces[id].alive = false;
    }

    /// Restore a killed trace's cut edges.
    pub fn revive(&mut self, m: &mut DynMesh, id: usize) {
        let vs = self.traces[id].verts.clone();
        for w in vs.windows(2) {
            if !m.is_cut(w[0], w[1]) {
                m.set_cut(w[0], w[1], id);
            }
        }
        self.traces[id].alive = true;
    }
}

enum StepResult {
    Continue,
    Hit,
    Dangling,
}

/// Seeds at quarter positions of a sector: positions 2, 4, .. below its quarter count (a sector of 1 is a corner, 2 a
/// straight side: no trace). A fan with no cut at all (a free singularity of valence k) gets positions 0, 2, 4, .. < k.
pub fn sector_seeds(m: &DynMesh, v: u32) -> Vec<Seed> {
    let (secs, free) = sectors(m, v);
    let mut out = Vec::new();
    for faces in secs {
        let s = Sector::new(m, v, &faces);
        let q = s.quarters();
        if free {
            if q == 4 || q <= 0 {
                continue;
            }
            // first field direction at or after the start spoke
            let base = (s.lo[0] / FRAC_PI_2).ceil() * FRAC_PI_2;
            let mut k = 0;
            while k < q {
                if let Some((f, d)) = s.direction_at(m, base + k as f64 * FRAC_PI_2) {
                    out.push(Seed { v, f, d });
                }
                k += 2;
            }
        } else if q >= 3 {
            let base = s.base();
            let mut k = 2;
            while k < q {
                if let Some((f, d)) = s.direction_at(m, base + k as f64 * FRAC_PI_2) {
                    out.push(Seed { v, f, d });
                }
                k += 2;
            }
        }
    }
    out
}

/// Seeds of a free singular vertex treated as valence `k` (positions 0, 2, 4, .. < k from the first field direction).
pub fn free_seeds(m: &DynMesh, v: u32, k: i32) -> Vec<Seed> {
    let (secs, free) = sectors(m, v);
    let mut out = Vec::new();
    if !free || secs.len() != 1 || k == 4 || k <= 0 {
        return out;
    }
    let s = Sector::new(m, v, &secs[0]);
    // the sector total is the vertex's own valence; spread k positions over it
    let q = s.quarters().max(1);
    let base = (s.lo[0] / FRAC_PI_2).ceil() * FRAC_PI_2;
    let step = FRAC_PI_2 * q as f64 / k as f64;
    let mut j = 0;
    while j < k {
        if let Some((f, d)) = s.direction_at(m, base + j as f64 * step) {
            out.push(Seed { v, f, d });
        }
        j += 2;
    }
    out
}

/// Initial emitters: every vertex whose sectors (bounded by feature cuts) need a trace, and every free singularity
/// except close +/- pairs (closer than `cluster_r`), which cancel (field noise; the patch around them keeps 4 corners).
pub fn initial_seeds(m: &DynMesh, cluster_r: f64, flat_reach: f64) -> (Vec<Seed>, usize) {
    let mut out = Vec::new();
    let mut sing: Vec<(u32, i32)> = Vec::new();
    for v in 0..m.n_verts() as u32 {
        if m.vf[v as usize].is_empty() {
            continue;
        }
        if m.cut_deg[v as usize] == 0 {
            let i = m.index4(v);
            if i != 0 {
                sing.push((v, i));
            }
            continue;
        }
        if m.is_flat_pass(v, flat_reach) {
            continue;
        }
        out.extend(sector_seeds(m, v));
    }
    // cancel close +/- pairs (greedy, nearest first; spatial hash): the noise pairs of the field
    let n = sing.len();
    let mut cancelled = vec![false; n];
    if cluster_r > 0.0 {
        let mut grid: std::collections::HashMap<(i64, i64, i64), Vec<usize>> = std::collections::HashMap::new();
        let key = |p: V3| -> (i64, i64, i64) { ((p[0] / cluster_r).floor() as i64, (p[1] / cluster_r).floor() as i64, (p[2] / cluster_r).floor() as i64) };
        for (i, &(v, _)) in sing.iter().enumerate() {
            grid.entry(key(m.pos[v as usize])).or_default().push(i);
        }
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for (i, &(v, iv)) in sing.iter().enumerate() {
            let p = m.pos[v as usize];
            let (kx, ky, kz) = key(p);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(l) = grid.get(&(kx + dx, ky + dy, kz + dz)) {
                            for &j in l {
                                let (w, iw) = sing[j];
                                if j > i && iv == -iw {
                                    let d = dist(p, m.pos[w as usize]);
                                    if d < cluster_r {
                                        pairs.push((d, i, j));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        for (_, i, j) in pairs {
            if !cancelled[i] && !cancelled[j] {
                cancelled[i] = true;
                cancelled[j] = true;
            }
        }
    }
    let mut emitting = 0;
    for i in 0..n {
        if cancelled[i] {
            continue;
        }
        emitting += 1;
        out.extend(free_seeds(m, sing[i].0, 4 - sing[i].1));
    }
    (out, emitting)
}

/// Owner tag helper: is this cut a feature (never removed)?
pub fn is_feature_owner(o: usize) -> bool {
    o == FEATURE || o == crate::dynmesh::BORDER
}
