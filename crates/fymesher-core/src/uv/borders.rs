//! FYM-UV2 stage 1b: chart border straightening by shortest-path re-routing between chart corners.
//!
//! Method: Sander, Wood, Gortler, Snyder, Hoppe 2003 "Multi-chart geometry images", section 4 (chart boundary
//! optimisation): every border shared by two charts runs between two chart corners (vertices where three or more
//! charts, or two charts and the mesh border, meet); it is replaced by the shortest edge path between the same two
//! corners inside a band of the two charts' faces around it, with an edge cost that prefers feature edges
//! (cost = length x (1 + feature_weight x (1 - feature strength)), feature strength = the edge's dihedral angle
//! relative to the segmentation's seam angle, clamped to [0, 1]). The faces between the old and the new path change
//! chart. A re-route is kept only when it is strictly cheaper, both charts stay topological disks (the existing
//! check) and the caller's acceptance test passes (after the merge stage: both charts re-flatten validly within the
//! stretch bound). Every face stays in exactly one chart (a flood fill relabels the band; faces outside the band
//! never change).
//!
//! Deterministic: the result is that of processing the pairs in ascending (chart, chart) order (FYM-UV8 runs them in
//! speculative parallel windows with the same result for every thread count), heaps break ties by vertex index.

use super::charts;
#[cfg(test)]
use super::shadow_uv9m as shadow; // FYM-UV9m (test-only shadow counter)
use super::topo::{Topo, NONE};
use crate::math::{dist, dot};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// Border straightening parameters (FYM-UV2).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BorderParams {
    /// re-route chart borders by shortest paths (after segmentation and again after merging)
    pub reroute: bool,
    /// with `reroute`: straighten the segmentation's charts (before flattening)
    pub on_segments: bool,
    /// with `reroute`: straighten the final charts (after merging; both charts are re-flattened)
    pub on_final: bool,
    /// face rings around a border that the new path may use
    pub band_rings: usize,
    /// extra cost factor on non-feature edges (0 = pure length)
    pub feature_weight: f64,
    /// re-routing passes over all chart pairs
    pub passes: usize,
    /// merge ranking: weight of the crookedness (arc / chord - 1, clamped to 1) of the shared border; crooked
    /// borders are merged away first (0 = UV1 ranking)
    pub merge_straightness_weight: f64,
    /// FYM-UV8b (opt-in): the final pass judges a re-route by re-flattening only the faces that changed chart (the
    /// rest of each chart keeps its map; Sander et al. 2003 section 4) instead of re-solving both charts, and keeps
    /// that map when it passes (false = re-solve both charts, the FYM-UV2 behaviour)
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub final_band: bool,
    /// FYM-UV8b (opt-in, with `final_band`): a pair the band test keeps is re-solved in full (both charts, as without
    /// `final_band`) and kept only when that passes the same test too; the band test is then only a cheap filter
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub final_band_resolve: bool,
}

impl Default for BorderParams {
    fn default() -> Self {
        BorderParams { reroute: true, on_segments: true, on_final: true, band_rings: 3, feature_weight: 1.0, passes: 2, merge_straightness_weight: 0.0, final_band: false, final_band_resolve: false }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Key(f64);
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Key {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

/// Vertex -> incident faces (CSR).
pub(crate) struct VertFaces {
    start: Vec<u32>,
    faces: Vec<u32>,
}

impl VertFaces {
    pub fn new(t: &Topo) -> VertFaces {
        let nv = t.pos.len();
        let mut cnt = vec![0u32; nv + 1];
        for tv in &t.vid {
            for &v in tv {
                cnt[v as usize + 1] += 1;
            }
        }
        for i in 0..nv {
            cnt[i + 1] += cnt[i];
        }
        let mut fill = cnt.clone();
        let mut faces = vec![0u32; cnt[nv] as usize];
        for (f, tv) in t.vid.iter().enumerate() {
            for &v in tv {
                faces[fill[v as usize] as usize] = f as u32;
                fill[v as usize] += 1;
            }
        }
        VertFaces { start: cnt, faces }
    }

    fn of(&self, v: u32) -> &[u32] {
        &self.faces[self.start[v as usize] as usize..self.start[v as usize + 1] as usize]
    }
}

/// Edge feature strength in [0, 1] from the dihedral angle (1 = at or above the seam angle).
fn feature(t: &Topo, f: usize, g: usize, one_minus_cos_seam: f64) -> f64 {
    let d = dot(t.normal[f], t.normal[g]).clamp(-1.0, 1.0);
    if one_minus_cos_seam <= 0.0 {
        return 1.0;
    }
    ((1.0 - d) / one_minus_cos_seam).clamp(0.0, 1.0)
}

/// Number of charts around `v` and whether `v` lies on an edge without a neighbour (mesh border / seam).
fn sides(t: &Topo, vf: &VertFaces, chart_of: &[u32], v: u32, buf: &mut Vec<u32>) -> (usize, bool) {
    buf.clear();
    let mut open = false;
    for &f in vf.of(v) {
        buf.push(chart_of[f as usize]);
        let tv = t.vid[f as usize];
        for k in 0..3 {
            if (tv[k] == v || tv[(k + 1) % 3] == v) && t.adj[f as usize][k] == NONE {
                open = true;
            }
        }
    }
    buf.sort_unstable();
    buf.dedup();
    (buf.len(), open)
}

/// A chart corner: its faces belong to >= 3 charts, or to 2 charts and it lies on the mesh border.
fn is_corner(t: &Topo, vf: &VertFaces, chart_of: &[u32], v: u32, buf: &mut Vec<u32>) -> bool {
    let (n, open) = sides(t, vf, chart_of, v, buf);
    n >= 3 || (n >= 2 && open)
}

/// Directed border edges of chart `a` towards chart `b` (in `a`'s face orientation): (from, to, face of a, k).
fn shared_edges(t: &Topo, faces_a: &[u32], chart_of: &[u32], b: u32) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for &f in faces_a {
        for k in 0..3 {
            let g = t.adj[f as usize][k];
            if g != NONE && chart_of[g as usize] == b {
                let tv = t.vid[f as usize];
                out.push((tv[k], tv[(k + 1) % 3]));
            }
        }
    }
    out.sort_unstable();
    out
}

/// One re-route attempt result.
pub(crate) struct Reroute {
    pub new_a: Vec<u32>,
    pub new_b: Vec<u32>,
}

/// Tries to re-route every corner-to-corner border chain shared by charts `a` and `b`. Returns the new face sets
/// of the first chain whose cheaper path still separates the two charts into two disks (None: nothing better).
#[allow(clippy::too_many_arguments)]
fn try_pair(t: &Topo, vf: &VertFaces, chart_of: &[u32], faces_a: &[u32], faces_b: &[u32], a: u32, b: u32, p: &BorderParams, one_minus_cos_seam: f64, inset: &mut [bool], skip: &mut dyn FnMut(&Reroute) -> bool) -> Option<Reroute> {
    let e_ab = shared_edges(t, faces_a, chart_of, b);
    if e_ab.is_empty() {
        return None;
    }
    let mut buf = Vec::new();
    // next vertex along a's border towards b (a is a disk: one outgoing border edge per vertex)
    let next = |v: u32| -> Option<u32> { e_ab.binary_search_by(|e| e.0.cmp(&v)).ok().map(|i| e_ab[i].1) };
    let mut starts: Vec<u32> = e_ab.iter().map(|e| e.0).filter(|&v| is_corner(t, vf, chart_of, v, &mut buf)).collect();
    starts.dedup();
    for &c0 in &starts {
        crate::progress::checkpoint();
        // walk the chain to the next corner
        let mut chain = vec![c0];
        let mut cur = c0;
        let mut ok = false;
        for _ in 0..=e_ab.len() {
            let Some(n) = next(cur) else { break };
            chain.push(n);
            cur = n;
            if is_corner(t, vf, chart_of, n, &mut buf) {
                ok = true;
                break;
            }
        }
        if !ok || chain.len() < 3 || cur == c0 {
            continue; // a single edge is already straight; loops without a second corner are left alone
        }
        let c1 = cur;
        let ecost = |f: usize, k: usize| -> f64 {
            let g = t.adj[f][k];
            let s = if g == NONE { 1.0 } else { feature(t, f, g as usize, one_minus_cos_seam) };
            t.elen[f][k] * (1.0 + p.feature_weight * (1.0 - s))
        };
        // old cost
        let mut old_cost = 0.0;
        let mut chain_edges: Vec<(u32, u32)> = Vec::with_capacity(chain.len());
        for w in chain.windows(2) {
            chain_edges.push((w[0].min(w[1]), w[0].max(w[1])));
            // the face of a holding the directed edge w0 -> w1
            let f = vf.of(w[0]).iter().copied().find(|&f| {
                let tv = t.vid[f as usize];
                chart_of[f as usize] == a && (0..3).any(|k| tv[k] == w[0] && tv[(k + 1) % 3] == w[1])
            })?;
            let tv = t.vid[f as usize];
            let k = (0..3).find(|&k| tv[k] == w[0] && tv[(k + 1) % 3] == w[1])?;
            old_cost += ecost(f as usize, k);
        }
        chain_edges.sort_unstable();
        // band: faces of a or b within band_rings rings of the chain's vertices
        let mut band: Vec<u32> = Vec::new();
        for &v in &chain {
            for &f in vf.of(v) {
                let c = chart_of[f as usize];
                if (c == a || c == b) && !inset[f as usize] {
                    inset[f as usize] = true;
                    band.push(f);
                }
            }
        }
        let mut lo = 0;
        for _ in 0..p.band_rings {
            let hi = band.len();
            for i in lo..hi {
                let f = band[i] as usize;
                for &g in &t.adj[f] {
                    if g != NONE && !inset[g as usize] {
                        let c = chart_of[g as usize];
                        if c == a || c == b {
                            inset[g as usize] = true;
                            band.push(g);
                        }
                    }
                }
            }
            lo = hi;
        }
        // Dijkstra from c0 to c1 over band-interior vertices
        let usable = |v: u32, buf: &mut Vec<u32>, inset: &[bool]| -> bool {
            if v == c1 {
                return true;
            }
            if vf.of(v).iter().any(|&f| !inset[f as usize]) {
                return false;
            }
            // interior of the band and not on the mesh border (a path through a border vertex pinches a chart)
            !sides(t, vf, chart_of, v, buf).1
        };
        let mut dist_v: std::collections::BTreeMap<u32, (f64, u32)> = std::collections::BTreeMap::new();
        let mut heap: BinaryHeap<(Reverse<Key>, Reverse<u32>)> = BinaryHeap::new();
        dist_v.insert(c0, (0.0, NONE));
        heap.push((Reverse(Key(0.0)), Reverse(c0)));
        let mut found = false;
        let mut pops = 0usize;
        while let Some((Reverse(Key(d)), Reverse(v))) = heap.pop() {
            pops += 1;
            if pops > 64 * band.len() + 64 {
                break;
            }
            if dist_v.get(&v).is_some_and(|x| d > x.0) {
                continue;
            }
            if v == c1 {
                found = true;
                break;
            }
            for &f in vf.of(v) {
                if !inset[f as usize] {
                    continue;
                }
                let tv = t.vid[f as usize];
                for k in 0..3 {
                    // edges of f at v: (v, w) as edge k or (w, v) as edge k
                    let (x, y) = (tv[k], tv[(k + 1) % 3]);
                    let w = if x == v {
                        y
                    } else if y == v {
                        x
                    } else {
                        continue;
                    };
                    let g = t.adj[f as usize][k];
                    if g == NONE || !inset[g as usize] {
                        continue; // the path runs through the band's interior only
                    }
                    if !usable(w, &mut buf, inset) {
                        continue;
                    }
                    let nd = d + ecost(f as usize, k);
                    if dist_v.get(&w).is_none_or(|x| nd < x.0) {
                        dist_v.insert(w, (nd, v));
                        heap.push((Reverse(Key(nd)), Reverse(w)));
                    }
                }
            }
        }
        let new_cost = dist_v.get(&c1).map(|x| x.0);
        let better = found && new_cost.is_some_and(|c| c < old_cost * (1.0 - 1e-9));
        let mut result = None;
        if better {
            let mut path = vec![c1];
            let mut cur = c1;
            for _ in 0..=dist_v.len() {
                let pr = dist_v[&cur].1;
                if pr == NONE {
                    break;
                }
                path.push(pr);
                cur = pr;
            }
            let mut path_edges: Vec<(u32, u32)> = path.windows(2).map(|w| (w[0].min(w[1]), w[0].max(w[1]))).collect();
            path_edges.sort_unstable();
            result = relabel(t, chart_of, faces_a, faces_b, a, b, &chain_edges, &path_edges, inset, &band);
        }
        for &f in &band {
            inset[f as usize] = false;
        }
        if let Some(r) = result {
            if skip(&r) {
                return Some(r);
            }
        }
    }
    None
}

/// Flood fill of a ∪ b with barrier = (a|b border edges) - (old chain) + (new path). Exactly two components, each
/// keeping the label of its faces outside the band, both disks: the new face sets.
#[allow(clippy::too_many_arguments)]
fn relabel(t: &Topo, chart_of: &[u32], faces_a: &[u32], faces_b: &[u32], a: u32, b: u32, chain_edges: &[(u32, u32)], path_edges: &[(u32, u32)], in_band: &[bool], _band: &[u32]) -> Option<Reroute> {
    let all: Vec<u32> = {
        let mut v: Vec<u32> = faces_a.iter().chain(faces_b).copied().collect();
        v.sort_unstable();
        v
    };
    let idx = |f: u32| all.binary_search(&f).ok();
    let mut comp = vec![u32::MAX; all.len()];
    let mut ncomp = 0u32;
    for s in 0..all.len() {
        if comp[s] != u32::MAX {
            continue;
        }
        comp[s] = ncomp;
        let mut stack = vec![s];
        while let Some(i) = stack.pop() {
            let f = all[i] as usize;
            let tv = t.vid[f];
            for k in 0..3 {
                let g = t.adj[f][k];
                if g == NONE {
                    continue;
                }
                let Some(j) = idx(g) else { continue };
                if comp[j] != u32::MAX {
                    continue;
                }
                let e = (tv[k].min(tv[(k + 1) % 3]), tv[k].max(tv[(k + 1) % 3]));
                let on_path = path_edges.binary_search(&e).is_ok();
                let was_border = chart_of[f] != chart_of[g as usize];
                let on_chain = chain_edges.binary_search(&e).is_ok();
                let barrier = on_path || (was_border && !on_chain);
                if barrier {
                    continue;
                }
                comp[j] = ncomp;
                stack.push(j);
            }
        }
        ncomp += 1;
        if ncomp > 2 {
            return None;
        }
    }
    if ncomp != 2 {
        return None;
    }
    // each component's label from its faces outside the band; they must agree and differ between components
    let mut lab = [NONE; 2];
    for (i, &f) in all.iter().enumerate() {
        if in_band[f as usize] {
            continue;
        }
        let c = comp[i] as usize;
        let l = chart_of[f as usize];
        if lab[c] == NONE {
            lab[c] = l;
        } else if lab[c] != l {
            return None;
        }
    }
    // a component that lies entirely inside the band takes the other label
    match (lab[0] == NONE, lab[1] == NONE) {
        (true, true) => return None,
        (true, false) => lab[0] = if lab[1] == a { b } else { a },
        (false, true) => lab[1] = if lab[0] == a { b } else { a },
        _ => {}
    }
    if lab[0] == lab[1] {
        return None;
    }
    let (mut na, mut nb) = (Vec::new(), Vec::new());
    for (i, &f) in all.iter().enumerate() {
        if lab[comp[i] as usize] == a {
            na.push(f);
        } else {
            nb.push(f);
        }
    }
    if na.is_empty() || nb.is_empty() {
        return None;
    }
    Some(Reroute { new_a: na, new_b: nb })
}

/// Acceptance test of [`straighten`]: (state, chart a, its new faces, chart b, its new faces) -> keep it with this.
pub(crate) type AcceptFn<'a, S, T> = dyn Fn(&S, u32, &[u32], u32, &[u32]) -> Option<T> + Sync + 'a;

/// Straightens chart borders in place (`charts[i]` sorted face lists; chart ids are kept); returns the number of
/// re-routes applied. `accept(state, a, new_a, b, new_b)` is asked before a re-route is applied (both parts are
/// already known to be disks): `Some(x)` keeps it and `commit(state, a, b, x)` is then called. `accept` may read only
/// the state of charts `a` and `b`, `commit` may change only that.
///
/// FYM-UV8: pairs run speculatively in parallel windows (optimistic concurrency, as in Jefferson 1985 "Virtual
/// time" / the Galois optimistic-parallelism model, Kulkarni et al. 2007): every pair of a window is tried against the
/// state at the window start, then the results are applied in the serial pair order; a pair one of whose two charts
/// an earlier pair of the window changed (or deferred) is deferred to the next window and tried again on the new
/// state. A pair's attempt reads only the face sets of its own two charts and, at its border vertices, whether a third
/// chart is present, which a re-route between two other charts cannot change; so the result is byte-identical to the
/// serial loop for every thread count.
pub(crate) fn straighten<S: Sync, T: Send>(
    t: &Topo,
    charts_v: &mut [Vec<u32>],
    p: &BorderParams,
    seam_deg: f64,
    state: &mut S,
    accept: &AcceptFn<S, T>,
    commit: &mut dyn FnMut(&mut S, u32, u32, T),
) -> usize {
    use rayon::prelude::*;
    let nf = t.n_faces();
    let vf = VertFaces::new(t);
    let mut chart_of = vec![NONE; nf];
    for (c, fs) in charts_v.iter().enumerate() {
        for &f in fs {
            chart_of[f as usize] = c as u32;
        }
    }
    let omc = 1.0 - seam_deg.clamp(0.0, 180.0).to_radians().cos();
    let nthreads = rayon::current_num_threads().max(1);
    let window = if nthreads == 1 { 1 } else { 2 * nthreads };
    let mut blocked = vec![false; charts_v.len()];
    let mut applied = 0;
    let n_passes = p.passes;
    #[cfg(test)]
    let mut shd = shadow::Call::begin(charts_v.len()); // FYM-UV9m
    for pass in 0..n_passes {
        crate::progress::checkpoint();
        // adjacent pairs at the start of the pass
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for f in 0..nf {
            for &g in &t.adj[f] {
                if g != NONE && chart_of[f] != chart_of[g as usize] {
                    let (x, y) = (chart_of[f], chart_of[g as usize]);
                    pairs.push((x.min(y), x.max(y)));
                }
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        let mut any = false;
        let n_pairs = pairs.len();
        let mut pending: Vec<usize> = Vec::new();
        let mut next = 0usize;
        // every window applies at least its first pair: at most n_pairs windows
        for _ in 0..=n_pairs {
            let mut win: Vec<usize> = std::mem::take(&mut pending);
            while win.len() < window && next < n_pairs {
                win.push(next);
                next += 1;
            }
            if win.is_empty() {
                break;
            }
            #[cfg(test)]
            shd.window_start(pass, win.iter().map(|&pi| pairs[pi])); // FYM-UV9m
            #[cfg(test)]
            let sh = &shd; // FYM-UV9m
            let cv: &[Vec<u32>] = charts_v;
            let st: &S = state;
            let co: &[u32] = &chart_of;
            let attempt = |inset: &mut Vec<bool>, disk_buf: &mut Vec<bool>, a: u32, b: u32| -> Option<(Reroute, T)> {
                #[cfg(test)]
                let _obs = sh.scope(a, b); // FYM-UV9m
                crate::progress::checkpoint();
                if cv[a as usize].len() < 2 || cv[b as usize].len() < 2 {
                    return None;
                }
                let (fa, fb) = (&cv[a as usize], &cv[b as usize]);
                let mut chosen: Option<(Reroute, T)> = None;
                let mut test = |r: &Reroute| -> bool {
                    #[cfg(test)]
                    shadow::note_candidate(&r.new_a, &r.new_b); // FYM-UV9m
                    if !(charts::is_disk(t, &r.new_a, disk_buf) && charts::is_disk(t, &r.new_b, disk_buf)) {
                        return false;
                    }
                    #[cfg(test)]
                    shadow::note_accept_call(); // FYM-UV9m
                    let Some(x) = accept(st, a, &r.new_a, b, &r.new_b) else { return false };
                    chosen = Some((Reroute { new_a: r.new_a.clone(), new_b: r.new_b.clone() }, x));
                    true
                };
                let _ = try_pair(t, &vf, co, fa, fb, a, b, p, omc, inset, &mut test);
                chosen
            };
            let res: Vec<Option<(Reroute, T)>> = if win.len() == 1 {
                let (a, b) = pairs[win[0]];
                vec![attempt(&mut vec![false; nf], &mut vec![false; nf], a, b)]
            } else {
                win.par_iter().map_init(|| (vec![false; nf], vec![false; nf]), |(inset, disk_buf), &pi| attempt(inset, disk_buf, pairs[pi].0, pairs[pi].1)).collect()
            };
            let mut touched: Vec<u32> = Vec::new();
            for (&pi, r) in win.iter().zip(res) {
                let (a, b) = pairs[pi];
                #[cfg(test)]
                shd.record(pi, a, b, r.is_none(), blocked[a as usize] || blocked[b as usize]); // FYM-UV9m
                if blocked[a as usize] || blocked[b as usize] {
                    // tried on a state an earlier pair of this window changed: again in the next window
                    pending.push(pi);
                    for c in [a, b] {
                        if !blocked[c as usize] {
                            blocked[c as usize] = true;
                            touched.push(c);
                        }
                    }
                    continue;
                }
                if n_passes > 0 && n_pairs > 0 {
                    // saturating: a hostile `passes` (e.g. usize::MAX from a config file) must not overflow
                    crate::progress::tick(pass.saturating_mul(10_000).saturating_add(pi * 10_000 / n_pairs), n_passes.saturating_mul(10_000));
                }
                if let Some((r, x)) = r {
                    for &f in &r.new_a {
                        chart_of[f as usize] = a;
                    }
                    for &f in &r.new_b {
                        chart_of[f as usize] = b;
                    }
                    charts_v[a as usize] = r.new_a;
                    charts_v[b as usize] = r.new_b;
                    commit(state, a, b, x);
                    #[cfg(test)]
                    shd.commit(a, b); // FYM-UV9m
                    applied += 1;
                    any = true;
                    for c in [a, b] {
                        if !blocked[c as usize] {
                            blocked[c as usize] = true;
                            touched.push(c);
                        }
                    }
                }
            }
            for c in touched {
                blocked[c as usize] = false;
            }
            #[cfg(test)]
            shd.window_end(); // FYM-UV9m
        }
        debug_assert!(pending.is_empty() && next == n_pairs);
        if !any {
            break;
        }
    }
    #[cfg(test)]
    shd.finish(); // FYM-UV9m
    applied
}

/// Crookedness of a shared border: (its length / its extent) - 1, clamped to [0, 1] (0 = a straight segment); the
/// extent is the diagonal of the bounding box of its vertices.
pub(crate) fn crookedness(len: f64, lo: [f64; 3], hi: [f64; 3]) -> f64 {
    let ch = dist(lo, hi);
    if !(ch > 0.0) {
        return 1.0;
    }
    (len / ch - 1.0).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests_polish17 {
    use super::*;
    use crate::mesh::TriMesh;

    /// A 4x1 quad strip split into two 2-quad charts; `passes = usize::MAX` used to overflow the progress total.
    #[test]
    fn straighten_huge_passes_does_not_overflow() {
        let mut pos = Vec::new();
        for j in 0..2 {
            for i in 0..5 {
                pos.push([i as f64, j as f64, 0.0]);
            }
        }
        let mut tris = Vec::new();
        for i in 0..4u32 {
            let (a, b, c, d) = (i, i + 1, i + 6, i + 5);
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
        let t = Topo::build(&TriMesh::new(pos, tris));
        let mut charts_v = vec![vec![0u32, 1, 2, 3], vec![4u32, 5, 6, 7]];
        let p = BorderParams { passes: usize::MAX, ..BorderParams::default() };
        let n = straighten(&t, &mut charts_v, &p, 30.0, &mut (), &|_, _, _, _, _| None::<()>, &mut |_, _, _, _| {});
        assert_eq!(n, 0);
        assert_eq!(charts_v[0], vec![0, 1, 2, 3]);
    }
}
