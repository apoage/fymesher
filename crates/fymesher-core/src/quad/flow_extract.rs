//! Stage D: Pure-quad extraction and topological cleanup from a regularized, flip-eliminated `FlowMesh`.
//!
//! Implemented cleanly from Huang, Zhou, Niessner, Shewchuk, Guibas, "QuadriFlow: A Scalable and Robust Method for
//! Quadrangulation" (SGP 2018), §3.6 (Quad Mesh Extraction), plus standard quad-mesh cleanup:
//! - Zero-offset clustering (`d_e == (0, 0)`) and surviving positive half-quad extraction (`det(e0, e1) > 0`).
//! - Strict 2-manifold triangle sheet construction and pinch-fan vertex splitting (`build_manifold_tris`,
//!   `split_pinch_fans`) guaranteeing 0 non-manifold edges, 0 inconsistent edges, and 0 pinch vertices.
//! - Diagonal-hypotenuse pairing (`|d_e|_1 == 2`) into pure quads, plus geometric pairing fallback.
//! - Minimum-weight dynamic-programming pure-quad hole filling (`fill_holes_dp`) for small newly created interior
//!   boundary loops (leaving original input open boundaries untouched).
//! - Valence cleanup (`valence_cleanup`, `clean_valence`): dissolving interior valence-2 doublets and splitting interior valence > 5
//!   vertices into lower-valence pairs (strictly reducing excess valence above 5 toward `{3, 4, 5}`).
//! - Optional Stage C dynamic Eq. (9) tangent-plane least-squares position optimization on the extracted quad mesh.

use super::cleanup::{pair_by_walk_guarded, relax, remove_doublets, WalkGuard};
use super::extract::{merge_tris, quad_quality, surface_normal, ExtractStats};
use super::flow::{FlowMesh, FlowParams};
use super::poly::{defects, PolyMesh};
use super::pos_solve::{solve_positions_on_quads, untangle_negative_sj};
use super::posfield::{any_perp, compat_orientation, Snap};
use crate::bvh::Bvh;
use crate::edges::Dsu;
use crate::math::*;
use crate::mesh::{ekey, TriMesh};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Diagnostics for Stage D extraction and cleanup.
#[derive(Clone, Debug, Default)]
pub struct FlowExtractStats {
    pub pinch_splits: usize,
    pub pinch_bridges: usize,
    pub holes_filled: usize,
    pub doublets_removed: usize,
    pub high_valence_splits: usize,
    /// Faces removed because they repeat another face's vertices (a pillow: two quads on the same 4 vertices).
    pub duplicate_faces_dropped: usize,
    /// Faces removed because they have a repeated vertex or (near-)zero area.
    pub degenerate_faces_dropped: usize,
    /// FYM-Q3: what the tear fallback closed (`close_holes_fallback`).
    pub hole_fallback: HoleFallback,
    /// FYM-Q3: quad share / irregular vertices after each step (see `QuadTiming::stages`)
    pub stages: Vec<super::StageQuality>,
    pub pos_dynamic_seconds: f64,
    pub seconds: f64,
}

/// Repair what the flow stages must not hand on: merge zero-length edges (`tol`), then drop the faces that are still
/// degenerate and the duplicate (antiparallel) face pairs. Returns `(degenerate dropped, duplicates dropped)`.
pub fn repair_degenerate_faces(pm: &mut PolyMesh, tol: f64) -> (usize, usize) {
    if super::poly::defects(pm) == 0 {
        return (0, 0);
    }
    let _ = super::cleanup::collapse_short_edges(pm, tol);
    let deg = pm.drop_degenerate_faces();
    let dup = pm.drop_duplicate_faces();
    (deg, dup)
}

#[inline]
fn snap_rank(s: Snap) -> u8 {
    match s {
        Snap::Point => 2,
        Snap::Line(_) => 1,
        Snap::None => 0,
    }
}

#[inline]
fn proj_t(n: V3, v: V3) -> V3 {
    sub(v, scale(n, dot(n, v)))
}

/// Surviving half-quad triangle on cluster vertices.
#[derive(Clone, Copy, Debug)]
pub struct HalfQuadTri {
    pub verts: [u32; 3],
    /// Side `0..3` carrying the lattice diagonal `|d|_1 == 2`, or `255` if none.
    pub diag_side: u8,
    /// Normal alignment against working surface (higher is better).
    pub align: f64,
    /// Raw 3D area (tie-breaker).
    pub area3d: f64,
}

/// Split pinch vertices (vertices whose incident triangles form > 1 edge-connected fan) on a strictly edge-manifold,
/// consistently oriented triangle soup. Updates vertex attributes and original-boundary edge tracking in place.
///
/// Returns the number of new vertex copies created.
pub fn split_pinch_fans(
    tris: &mut [HalfQuadTri],
    pos: &mut Vec<V3>,
    vn: &mut Vec<V3>,
    vq: &mut Vec<V3>,
    flags: &mut Vec<u8>,
    orig_bnd_edges: &mut HashSet<(u32, u32)>,
) -> usize {
    split_pinch_fans_tracked(tris, pos, vn, vq, flags, orig_bnd_edges, None)
}

fn split_pinch_fans_tracked(
    tris: &mut [HalfQuadTri],
    pos: &mut Vec<V3>,
    vn: &mut Vec<V3>,
    vq: &mut Vec<V3>,
    flags: &mut Vec<u8>,
    orig_bnd_edges: &mut HashSet<(u32, u32)>,
    mut pinch_origin: Option<&mut Vec<u32>>,
) -> usize {
    let mut splits = 0usize;
    let nv0 = pos.len();
    let mut vf: Vec<Vec<usize>> = vec![Vec::new(); nv0];
    for (ti, t) in tris.iter().enumerate() {
        for &v in &t.verts {
            vf[v as usize].push(ti);
        }
    }

    for v in 0..nv0 {
        let inc = &vf[v];
        if inc.len() < 2 {
            continue;
        }
        let m = inc.len();
        let mut parent: Vec<usize> = (0..m).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        // Two triangles incident to `v` belong to the same fan iff they share an edge through `v`.
        let mut nb_map: HashMap<u32, usize> = HashMap::new();
        for (local_i, &ti) in inc.iter().enumerate() {
            let tv = tris[ti].verts;
            let k = tv.iter().position(|&x| x == v as u32).unwrap();
            for w in [tv[(k + 1) % 3], tv[(k + 2) % 3]] {
                if let Some(&other_i) = nb_map.get(&w) {
                    let ra = find(&mut parent, local_i);
                    let rb = find(&mut parent, other_i);
                    if ra != rb {
                        parent[ra] = rb;
                    }
                } else {
                    nb_map.insert(w, local_i);
                }
            }
        }

        // Group local triangle indices by fan root in deterministic order.
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (local_i, &ti) in inc.iter().enumerate() {
            let r = find(&mut parent, local_i);
            groups.entry(r).or_default().push(ti);
        }
        if groups.len() <= 1 {
            continue;
        }

        // Order fans deterministically by their smallest triangle index; fan 0 keeps vertex `v`.
        let mut fans: Vec<Vec<usize>> = groups.into_values().collect();
        for f in &mut fans {
            f.sort_unstable();
        }
        fans.sort_unstable_by_key(|f| f[0]);

        for fan in fans.into_iter().skip(1) {
            let v_new = pos.len() as u32;
            pos.push(pos[v]);
            vn.push(vn[v]);
            vq.push(vq[v]);
            flags.push(flags[v]);
            if let Some(orig) = pinch_origin.as_deref_mut() {
                orig.push(orig[v]);
            }
            splits += 1;

            for ti in fan {
                let tv = &mut tris[ti].verts;
                for k in 0..3 {
                    if tv[k] == v as u32 {
                        let w1 = tv[(k + 1) % 3];
                        let w2 = tv[(k + 2) % 3];
                        if orig_bnd_edges.contains(&ekey(v as u32, w1)) {
                            orig_bnd_edges.insert(ekey(v_new, w1));
                        }
                        if orig_bnd_edges.contains(&ekey(v as u32, w2)) {
                            orig_bnd_edges.insert(ekey(v_new, w2));
                        }
                        tv[k] = v_new;
                    }
                }
            }
        }
    }
    splits
}

/// Build a strictly 2-manifold, consistently oriented triangle soup from surviving half-quads.
fn build_manifold_tris(
    raw_tris: Vec<HalfQuadTri>,
    pos: &mut Vec<V3>,
    vn: &mut Vec<V3>,
    vq: &mut Vec<V3>,
    flags: &mut Vec<u8>,
    orig_bnd_edges: &mut HashSet<(u32, u32)>,
) -> (Vec<HalfQuadTri>, usize, Vec<u32>) {
    // 1. Deduplicate triangles sharing the same unordered vertex triple {a, b, c}: keep best surface alignment.
    let mut by_triple: BTreeMap<[u32; 3], HalfQuadTri> = BTreeMap::new();
    for t in raw_tris {
        let mut key = t.verts;
        key.sort_unstable();
        if key[0] == key[1] || key[1] == key[2] {
            continue;
        }
        match by_triple.get(&key) {
            Some(prev) if (prev.align, prev.area3d) >= (t.align, t.area3d) => {}
            _ => {
                by_triple.insert(key, t);
            }
        }
    }
    let mut tris: Vec<HalfQuadTri> = by_triple.into_values().collect();

    // 2. Enforce at most 1 triangle per directed edge (a -> b), which simultaneously enforces <= 2 faces per
    //    undirected edge AND consistent orientation!
    for _pass in 0..8 {
        let mut dir_inc: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        for (ti, t) in tris.iter().enumerate() {
            for k in 0..3 {
                dir_inc.entry((t.verts[k], t.verts[(k + 1) % 3])).or_default().push(ti);
            }
        }
        let mut kill = vec![false; tris.len()];
        let mut any = false;
        for inc in dir_inc.values() {
            if inc.len() <= 1 {
                continue;
            }
            let mut ranked = inc.clone();
            ranked.sort_by(|&a, &b| {
                tris[b]
                    .align
                    .partial_cmp(&tris[a].align)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| tris[b].area3d.partial_cmp(&tris[a].area3d).unwrap_or(std::cmp::Ordering::Equal))
                    .then(a.cmp(&b))
            });
            for &drop_ti in ranked.iter().skip(1) {
                kill[drop_ti] = true;
                any = true;
            }
        }
        if !any {
            break;
        }
        tris = tris.into_iter().enumerate().filter(|(i, _)| !kill[*i]).map(|(_, t)| t).collect();
    }

    // 3. Split any pinch vertices into separate manifold fans (recording pre-split cluster origin per vertex).
    let mut pinch_origin: Vec<u32> = (0..pos.len() as u32).collect();
    let pinch_splits = split_pinch_fans_tracked(&mut tris, pos, vn, vq, flags, orig_bnd_edges, Some(&mut pinch_origin));

    // 4. Drop tiny detached stray flakes (< 4 tris) spawned by pinch splitting around folded clusters
    //    (only when there are larger components, so small real meshes are untouched).
    if tris.len() >= 12 {
        let mut dsu = Dsu::new(tris.len());
        let mut edge_owner: HashMap<(u32, u32), usize> = HashMap::with_capacity(tris.len() * 2);
        for (ti, t) in tris.iter().enumerate() {
            for k in 0..3 {
                let e = ekey(t.verts[k], t.verts[(k + 1) % 3]);
                if let Some(&other) = edge_owner.get(&e) {
                    dsu.union(ti as u32, other as u32);
                } else {
                    edge_owner.insert(e, ti);
                }
            }
        }
        let mut comp_sz: HashMap<u32, usize> = HashMap::new();
        for ti in 0..tris.len() {
            *comp_sz.entry(dsu.find(ti as u32)).or_default() += 1;
        }
        let max_sz = comp_sz.values().copied().max().unwrap_or(0);
        if max_sz >= 12 && comp_sz.len() > 1 {
            tris = tris
                .into_iter()
                .enumerate()
                .filter(|(ti, _)| comp_sz[&dsu.find(*ti as u32)] >= 4)
                .map(|(_, t)| t)
                .collect();
        }
    }

    (tris, pinch_splits, pinch_origin)
}

/// Pair surviving half-quads into quads: Pass 1 pairs across shared double-diagonals; Pass 2 pairs any remaining
/// adjacent triangles greedily (preferring single-diagonals, then highest quad quality).
fn pair_half_quads(pos: &[V3], tris: &[HalfQuadTri]) -> (Vec<Vec<u32>>, usize, usize) {
    let mut ef: BTreeMap<(u32, u32), Vec<(usize, bool)>> = BTreeMap::new();
    for (ti, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let e = ekey(t.verts[k], t.verts[(k + 1) % 3]);
            ef.entry(e).or_default().push((ti, k as u8 == t.diag_side));
        }
    }

    let mut used = vec![false; tris.len()];
    let mut faces: Vec<Vec<u32>> = Vec::with_capacity(tris.len() / 2 + 16);
    let mut paired_lattice = 0usize;
    let mut paired_geom = 0usize;

    // Pass 1: exact double-diagonal pairs (both triangles agree this edge is their hypotenuse).
    for inc in ef.values() {
        if inc.len() != 2 {
            continue;
        }
        let ((t1, d1), (t2, d2)) = (inc[0], inc[1]);
        if !d1 || !d2 || used[t1] || used[t2] {
            continue;
        }
        if let Some(q) = merge_tris(tris[t1].verts, tris[t2].verts) {
            used[t1] = true;
            used[t2] = true;
            faces.push(q.to_vec());
            paired_lattice += 1;
        }
    }

    // Pass 2: greedy pairing of any remaining unused triangles.
    let mut cand: Vec<(f64, usize, usize, bool)> = Vec::new();
    for inc in ef.values() {
        if inc.len() != 2 {
            continue;
        }
        let ((t1, d1), (t2, d2)) = (inc[0], inc[1]);
        if used[t1] || used[t2] {
            continue;
        }
        let Some(q) = merge_tris(tris[t1].verts, tris[t2].verts) else {
            continue;
        };
        let qq = quad_quality(
            [pos[q[0] as usize], pos[q[1] as usize], pos[q[2] as usize], pos[q[3] as usize]],
            80.0,
        );
        let any_diag = d1 || d2;
        if !any_diag && qq < 0.05 {
            continue;
        }
        let score = qq + if any_diag { 1.0 } else { 0.0 };
        cand.push((score, t1.min(t2), t1.max(t2), any_diag));
    }
    cand.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
    });
    for (_, t1, t2, any_diag) in cand {
        if used[t1] || used[t2] {
            continue;
        }
        if let Some(q) = merge_tris(tris[t1].verts, tris[t2].verts) {
            used[t1] = true;
            used[t2] = true;
            faces.push(q.to_vec());
            if any_diag {
                paired_lattice += 1;
            } else {
                paired_geom += 1;
            }
        }
    }

    for (ti, t) in tris.iter().enumerate() {
        if !used[ti] {
            faces.push(t.verts.to_vec());
        }
    }
    (faces, paired_lattice, paired_geom)
}

/// Quad cost for DP hole filling: lower is better; strongly prefers high-quality convex flat quads.
fn dp_quad_cost(pos: &[V3], a: u32, b: u32, c: u32, d: u32) -> f64 {
    let p = [pos[a as usize], pos[b as usize], pos[c as usize], pos[d as usize]];
    let qq = quad_quality(p, 80.0);
    let e0 = dist(p[0], p[1]);
    let e1 = dist(p[1], p[2]);
    let e2 = dist(p[2], p[3]);
    let e3 = dist(p[3], p[0]);
    let emin = e0.min(e1).min(e2).min(e3).max(f64::MIN_POSITIVE);
    let emax = e0.max(e1).max(e2).max(e3);
    let ar = (emax / emin - 1.0).min(10.0);
    if qq > 0.0 {
        (1.0 - qq) + 0.05 * ar
    } else {
        10.0 + 0.1 * ar
    }
}

/// Minimum-weight DP pure-quad decomposition of an even simple boundary loop `lp` (`lp.len() >= 4`, even),
/// avoiding internal chords already present in `existing_edges`.
fn dp_quadrangulate_even(pos: &[V3], lp: &[u32], existing_edges: &HashSet<(u32, u32)>) -> Option<(f64, Vec<Vec<u32>>)> {
    let m = lp.len();
    if m < 4 || !m.is_multiple_of(2) {
        return None;
    }
    if m == 4 {
        let q = vec![lp[0], lp[1], lp[2], lp[3]];
        let c = dp_quad_cost(pos, q[0], q[1], q[2], q[3]);
        return Some((c, vec![q]));
    }

    let inf = 1e30f64;
    let mut dp = vec![vec![inf; m]; m];
    let mut split: Vec<Vec<(usize, usize)>> = vec![vec![(0, 0); m]; m];

    // Base sub-polygons of length 2 (single boundary edge): cost 0.
    for i in 0..m - 1 {
        dp[i][i + 1] = 0.0;
    }

    // Even sub-polygons of length L = 4, 6, ..., m (span s = j - i = L - 1 in {3, 5, ..., m - 1}).
    for span in (3..m).step_by(2) {
        for i in 0..m - span {
            let j = i + span;
            let mut best = inf;
            let mut best_ab = (0usize, 0usize);
            // Base edge (lp[i], lp[j]) forms quad (lp[i], lp[a], lp[b], lp[j]).
            let mut a = i + 1;
            while a < j {
                let c_ia = dp[i][a];
                if c_ia < inf {
                    // Check internal chord (lp[i], lp[a]) when a > i + 1.
                    let ok_ia = a == i + 1 || !existing_edges.contains(&ekey(lp[i], lp[a]));
                    if ok_ia {
                        let mut b = a + 1;
                        while b < j {
                            let c_ab = dp[a][b];
                            let c_bj = dp[b][j];
                            if c_ab < inf && c_bj < inf {
                                let ok_ab = b == a + 1 || !existing_edges.contains(&ekey(lp[a], lp[b]));
                                let ok_bj = j == b + 1 || !existing_edges.contains(&ekey(lp[b], lp[j]));
                                if ok_ab && ok_bj {
                                    let q_cost = dp_quad_cost(pos, lp[i], lp[a], lp[b], lp[j]);
                                    let tot = c_ia + c_ab + c_bj + q_cost;
                                    if tot < best {
                                        best = tot;
                                        best_ab = (a, b);
                                    }
                                }
                            }
                            b += 2;
                        }
                    }
                }
                a += 2;
            }
            dp[i][j] = best;
            split[i][j] = best_ab;
        }
    }

    if dp[0][m - 1] >= inf * 0.5 {
        return None;
    }

    // Reconstruct quads iteratively using explicit stack.
    let mut out = Vec::with_capacity((m - 2) / 2);
    let mut stack = vec![(0usize, m - 1)];
    while let Some((i, j)) = stack.pop() {
        if j <= i + 1 {
            continue;
        }
        let (a, b) = split[i][j];
        out.push(vec![lp[i], lp[a], lp[b], lp[j]]);
        if a > i + 1 {
            stack.push((i, a));
        }
        if b > a + 1 {
            stack.push((a, b));
        }
        if j > b + 1 {
            stack.push((b, j));
        }
    }
    Some((dp[0][m - 1], out))
}

/// Before DP hole filling, dissolve unpaired triangles bordering newly created interior holes (never touching original
/// input boundary edges). By quad-mesh hole parity, stripping unpaired half-quads bordering a hole turns odd
/// mixed-diagonal holes into clean even-length quad-edge loops that DP fills with 100% pure quads.
fn erode_hole_adjacent_tris(pm: &mut PolyMesh, orig_bnd_edges: &HashSet<(u32, u32)>) -> usize {
    let mut dropped = 0usize;
    for _pass in 0..8 {
        let ef = pm.edge_faces();
        let mut drop = vec![false; pm.faces.len()];
        let mut any = false;
        for (fi, f) in pm.faces.iter().enumerate() {
            if f.len() != 3 {
                continue;
            }
            let mut touches_new_bnd = false;
            let mut touches_orig_bnd = false;
            for k in 0..3 {
                let e = ekey(f[k], f[(k + 1) % 3]);
                if orig_bnd_edges.contains(&e) {
                    touches_orig_bnd = true;
                } else if ef.get(&e).is_some_and(|fs| fs.len() == 1) {
                    touches_new_bnd = true;
                }
            }
            if touches_new_bnd && !touches_orig_bnd {
                drop[fi] = true;
                any = true;
                dropped += 1;
            }
        }
        if !any {
            break;
        }
        pm.faces = pm
            .faces
            .iter()
            .enumerate()
            .filter(|(i, _)| !drop[*i])
            .map(|(_, f)| f.clone())
            .collect();
    }
    dropped
}

/// Fill small newly created interior holes (not present on the original mesh boundary) into pure quads (even loops)
/// or quads + 1 triangle (odd loops). Never introduces topological defects.
fn fill_holes_dp(
    pm: &mut PolyMesh,
    vq: &mut Vec<V3>,
    flags: &mut Vec<u8>,
    orig_bnd_edges: &HashSet<(u32, u32)>,
    work_bvh: &Bvh,
    max_hole_edges: usize,
) -> usize {
    if max_hole_edges < 3 {
        return 0;
    }
    let ef = pm.edge_faces();
    let existing_edges: HashSet<(u32, u32)> = ef.keys().copied().collect();

    // Directed half-edges running opposite to each newly created interior boundary edge.
    let mut next_map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (&(a, b), fs) in &ef {
        if fs.len() != 1 || orig_bnd_edges.contains(&(a, b)) {
            continue;
        }
        let (f, idx) = fs[0];
        let fv = &pm.faces[f as usize];
        let u = fv[idx as usize];
        let v = fv[(idx as usize + 1) % fv.len()];
        // Hole loop runs v -> u (opposite to face's u -> v).
        next_map.entry(v).or_default().push(u);
    }

    let mut used_he: HashSet<(u32, u32)> = HashSet::new();
    let mut loops: Vec<Vec<u32>> = Vec::new();
    let start_keys: Vec<u32> = next_map.keys().copied().collect();
    for s in start_keys {
        let outs = next_map[&s].clone();
        for nxt0 in outs {
            if used_he.contains(&(s, nxt0)) {
                continue;
            }
            let mut lp = vec![s];
            let mut seen_v: HashSet<u32> = HashSet::from([s]);
            used_he.insert((s, nxt0));
            let mut cur = nxt0;
            let mut ok = true;
            while cur != s {
                if !seen_v.insert(cur) || lp.len() > max_hole_edges {
                    ok = false;
                    break;
                }
                lp.push(cur);
                let Some(cands) = next_map.get(&cur) else {
                    ok = false;
                    break;
                };
                let Some(&nxt) = cands.iter().find(|&&w| !used_he.contains(&(cur, w))) else {
                    ok = false;
                    break;
                };
                used_he.insert((cur, nxt));
                cur = nxt;
            }
            if ok && lp.len() >= 3 && lp.len() <= max_hole_edges {
                loops.push(lp);
            }
        }
    }

    let mut filled = 0usize;
    let mut base_defects = defects(pm);
    let mut all_edges = existing_edges;

    for lp in loops {
        let m = lp.len();
        if m == 3 {
            let mut cand = pm.clone();
            cand.faces.push(vec![lp[0], lp[1], lp[2]]);
            if defects(&cand) <= base_defects {
                pm.faces = cand.faces;
                base_defects = defects(pm);
                filled += 1;
            }
            continue;
        }
        if m.is_multiple_of(2) {
            // Compare chord-only DP fill vs 1-center-vertex pure-quad fill (for m in {6, 8, 10}).
            let dp_opt = dp_quadrangulate_even(&pm.positions, &lp, &all_edges);
            let mut best_cand: Option<(f64, PolyMesh, Option<V3>)> = None;

            if let Some((cost, quads)) = dp_opt {
                let mut cand = pm.clone();
                cand.faces.extend(quads);
                if defects(&cand) <= base_defects {
                    best_cand = Some((cost, cand, None));
                }
            }

            if matches!(m, 6 | 8 | 10) {
                let mut cen = [0.0; 3];
                for &v in &lp {
                    cen = add(cen, pm.positions[v as usize]);
                }
                let cen = scale(cen, 1.0 / m as f64);
                let cen_proj = work_bvh.closest(cen).map(|h| h.point).unwrap_or(cen);
                for off in 0..2 {
                    let mut cand = pm.clone();
                    let cid = cand.positions.len() as u32;
                    cand.positions.push(cen_proj);
                    let mut cost = 0.0f64;
                    for k in 0..(m / 2) {
                        let a = lp[(off + 2 * k) % m];
                        let b = lp[(off + 2 * k + 1) % m];
                        let c = lp[(off + 2 * k + 2) % m];
                        cost += dp_quad_cost(&cand.positions, cid, a, b, c);
                        cand.faces.push(vec![cid, a, b, c]);
                    }
                    if defects(&cand) <= base_defects
                        && best_cand.as_ref().is_none_or(|(bc, _, _)| cost < *bc - 1e-6)
                    {
                        let q_avg = lp
                            .iter()
                            .filter_map(|&v| vq.get(v as usize).copied())
                            .next()
                            .unwrap_or([1.0, 0.0, 0.0]);
                        best_cand = Some((cost, cand, Some(q_avg)));
                    }
                }
            }

            if let Some((_, cand, added_q)) = best_cand {
                for f in &cand.faces[pm.faces.len()..] {
                    for i in 0..f.len() {
                        all_edges.insert(ekey(f[i], f[(i + 1) % f.len()]));
                    }
                }
                *pm = cand;
                if let Some(qv) = added_q {
                    vq.push(qv);
                    flags.push(0);
                }
                base_defects = defects(pm);
                filled += 1;
            }
        } else {
            // Odd loop m >= 5: peel one ear triangle + DP-quadrangulate remaining even (m-1)-gon.
            let mut best_cand: Option<(f64, PolyMesh)> = None;
            for cut in 0..m {
                let a = lp[cut];
                let b = lp[(cut + 1) % m];
                let c = lp[(cut + 2) % m];
                if all_edges.contains(&ekey(a, c)) {
                    continue;
                }
                let mut rest = Vec::with_capacity(m - 1);
                rest.push(a);
                for step in 2..m {
                    rest.push(lp[(cut + step) % m]);
                }
                let mut edges_tmp = all_edges.clone();
                edges_tmp.insert(ekey(a, c));
                if let Some((cost, quads)) = dp_quadrangulate_even(&pm.positions, &rest, &edges_tmp) {
                    let mut cand = pm.clone();
                    cand.faces.push(vec![a, b, c]);
                    cand.faces.extend(quads);
                    if defects(&cand) <= base_defects
                        && best_cand.as_ref().is_none_or(|(bc, _)| cost < *bc - 1e-6)
                    {
                        best_cand = Some((cost, cand));
                    }
                }
            }
            if let Some((_, cand)) = best_cand {
                for f in &cand.faces[pm.faces.len()..] {
                    for i in 0..f.len() {
                        all_edges.insert(ekey(f[i], f[(i + 1) % f.len()]));
                    }
                }
                *pm = cand;
                base_defects = defects(pm);
                filled += 1;
            }
        }
    }

    filled
}

/// Longest new hole the tear fallback still DP-fills (the DP is O(n^4): 64 edges = ~1 M steps).
pub const FALLBACK_DP_MAX_EDGES: usize = 64;

/// FYM-Q3: what [`close_holes_fallback`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HoleFallback {
    /// holes closed by the DP fill with the wider cap
    pub dp: usize,
    /// holes closed by a fan around a new centre vertex
    pub fan: usize,
    /// degenerate / collinear slit loops closed by merging an edge along the loop
    pub zip: usize,
    /// holes still open (a loop through a vertex twice)
    pub left: usize,
    /// longest new-hole loop seen (edges)
    pub max_edges: usize,
}

impl HoleFallback {
    pub fn add(&mut self, o: HoleFallback) {
        self.dp += o.dp;
        self.fan += o.fan;
        self.zip += o.zip;
        self.left += o.left;
        self.max_edges = self.max_edges.max(o.max_edges);
    }
    pub fn closed(&self) -> usize {
        self.dp + self.fan + self.zip
    }
}

/// Simple loops of new (not `orig_bnd_edges`) boundary edges, each in the hole's orientation (opposite to its faces'
/// half-edges), plus the number of new boundary edges on loops that are not simple.
fn new_hole_loops(pm: &PolyMesh, orig_bnd_edges: &HashSet<(u32, u32)>) -> (Vec<Vec<u32>>, usize) {
    let ef = pm.edge_faces();
    let mut next_map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut n_open = 0usize;
    for (&(a, b), fs) in &ef {
        if fs.len() != 1 || orig_bnd_edges.contains(&(a, b)) {
            continue;
        }
        n_open += 1;
        let (f, idx) = fs[0];
        let fv = &pm.faces[f as usize];
        let u = fv[idx as usize];
        let v = fv[(idx as usize + 1) % fv.len()];
        next_map.entry(v).or_default().push(u);
    }
    let mut loops = Vec::new();
    let mut on_loops = 0usize;
    for (&s, outs) in &next_map {
        // a vertex with two outgoing hole half-edges is a pinch of the hole: not a simple loop
        if outs.len() != 1 {
            continue;
        }
        let mut lp = vec![s];
        let mut cur = outs[0];
        let mut ok = true;
        while cur != s {
            match next_map.get(&cur) {
                Some(o) if o.len() == 1 && lp.len() <= pm.positions.len() => {
                    lp.push(cur);
                    cur = o[0];
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        // each loop once: start at its smallest vertex
        if ok && lp.len() >= 3 && lp.iter().all(|&v| v >= s) {
            on_loops += lp.len();
            loops.push(lp);
        }
    }
    (loops, n_open - on_loops.min(n_open))
}

/// Split pinch vertices into separate per-fan vertices whenever doing so strictly lowers `defects(pm)` without
/// increasing `pm.n_components()`. When `only_new_holes` is true, only pinch vertices incident to a newly opened
/// boundary edge (not in `orig_bnd`) are considered. Updates `orig_bnd` if any original boundary edge moves to a
/// cloned vertex.
pub(crate) fn split_pinch_vertices_preserving_components(
    pm: &mut PolyMesh,
    vq: &mut Vec<V3>,
    flags: &mut Vec<u8>,
    orig_bnd: &mut HashSet<(u32, u32)>,
    only_new_holes: bool,
) -> usize {
    let pinches = pm.pinch_vertices();
    if pinches.is_empty() {
        return 0;
    }
    let mut on_new_hole = vec![!only_new_holes; pm.positions.len()];
    if only_new_holes {
        for (&(a, b), fs) in &pm.edge_faces() {
            if fs.len() == 1 && !orig_bnd.contains(&(a, b)) {
                on_new_hole[a as usize] = true;
                on_new_hole[b as usize] = true;
            }
        }
    }
    let comp0 = pm.n_components();
    let mut base_def = defects(pm);
    let mut splits = 0usize;
    for v in pinches {
        if !on_new_hole.get(v as usize).copied().unwrap_or(false) {
            continue;
        }
        let vf = pm.vertex_faces();
        let fs = &vf[v as usize];
        if fs.len() < 2 {
            continue;
        }
        let mut parent: Vec<usize> = (0..fs.len()).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        let mut nb: HashMap<u32, usize> = HashMap::new();
        for (k, &f) in fs.iter().enumerate() {
            let fv = &pm.faces[f as usize];
            let Some(i) = fv.iter().position(|&x| x == v) else { continue };
            for w in [fv[(i + 1) % fv.len()], fv[(i + fv.len() - 1) % fv.len()]] {
                if let Some(&k2) = nb.get(&w) {
                    let (ra, rb) = (find(&mut parent, k), find(&mut parent, k2));
                    if ra != rb {
                        parent[ra.max(rb)] = ra.min(rb);
                    }
                } else {
                    nb.insert(w, k);
                }
            }
        }
        let mut fans: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (k, &f) in fs.iter().enumerate() {
            fans.entry(find(&mut parent, k)).or_default().push(f as usize);
        }
        if fans.len() <= 1 {
            continue;
        }
        let mut cand = pm.clone();
        let mut new_orig = orig_bnd.clone();
        let mut added = 0usize;
        for (_, fan_faces) in fans.into_iter().skip(1) {
            let nv = cand.positions.len() as u32;
            cand.positions.push(cand.positions[v as usize]);
            for fi in fan_faces {
                let fv = &mut cand.faces[fi];
                for k in 0..fv.len() {
                    if fv[k] == v {
                        let prev = fv[(k + fv.len() - 1) % fv.len()];
                        let next = fv[(k + 1) % fv.len()];
                        for w in [prev, next] {
                            if new_orig.remove(&ekey(v, w)) {
                                new_orig.insert(ekey(nv, w));
                            }
                        }
                        fv[k] = nv;
                    }
                }
            }
            added += 1;
        }
        let d1 = defects(&cand);
        if added > 0 && d1 < base_def && cand.n_components() <= comp0 {
            let qv = vq.get(v as usize).copied().unwrap_or([1.0, 0.0, 0.0]);
            let flv = flags.get(v as usize).copied().unwrap_or(0);
            for _ in 0..added {
                vq.push(qv);
                flags.push(flv);
            }
            *pm = cand;
            *orig_bnd = new_orig;
            base_def = d1;
            splits += added;
        }
    }
    splits
}

/// Close remaining degenerate / collinear slit loops (e.g. a 3-edge collinear T-junction slit where any face or fan
/// fill would have zero area) by merging a loop vertex onto an adjacent loop vertex without adding defects, changing
/// `n_components`, or touching original boundary vertices.
fn zip_slit_loops(pm: &mut PolyMesh, orig_bnd: &HashSet<(u32, u32)>) -> usize {
    let count_open = |m: &PolyMesh| -> usize {
        m.edge_faces().iter().filter(|(e, fs)| fs.len() == 1 && !orig_bnd.contains(e)).count()
    };
    let mut open_cur = count_open(pm);
    if open_cur == 0 {
        return 0;
    }
    let comp0 = pm.n_components();
    let mut orig_verts = HashSet::new();
    for &(a, b) in orig_bnd {
        orig_verts.insert(a);
        orig_verts.insert(b);
    }
    let mut zipped = 0usize;
    let max_steps = open_cur;
    for _ in 0..max_steps {
        let (loops, _) = new_hole_loops(pm, orig_bnd);
        if loops.is_empty() {
            break;
        }
        let loops_before = loops.len();
        let base_def = defects(pm);
        let mut progressed = false;
        for lp in loops {
            let m = lp.len();
            let mut cands: Vec<(f64, f64, u32, u32)> = Vec::new();
            for i in 0..m {
                let prev = lp[(i + m - 1) % m];
                let u = lp[i];
                let next = lp[(i + 1) % m];
                if orig_verts.contains(&u) {
                    continue;
                }
                let pu = pm.positions[u as usize];
                let d_prev = normalize(sub(pm.positions[prev as usize], pu));
                let d_next = normalize(sub(pm.positions[next as usize], pu));
                let col = dot(d_prev, d_next);
                for v in [prev, next] {
                    cands.push((col, dist(pu, pm.positions[v as usize]), u, v));
                }
            }
            cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));
            for (_, _, u_drop, v_keep) in cands {
                let faces: Vec<Vec<u32>> = pm
                    .faces
                    .iter()
                    .filter_map(|f| {
                        let mut g: Vec<u32> = f.iter().map(|&x| if x == u_drop { v_keep } else { x }).collect();
                        g.dedup();
                        if g.len() > 1 && g[0] == *g.last().unwrap() {
                            g.pop();
                        }
                        let mut uniq = g.clone();
                        uniq.sort_unstable();
                        uniq.dedup();
                        if g.len() < 3 || uniq.len() != g.len() {
                            None
                        } else {
                            Some(g)
                        }
                    })
                    .collect();
                let cand = PolyMesh { positions: pm.positions.clone(), faces };
                let open_next = count_open(&cand);
                if open_next < open_cur && defects(&cand) <= base_def && cand.n_components() == comp0 {
                    *pm = cand;
                    open_cur = open_next;
                    progressed = true;
                    break;
                }
            }
            if progressed {
                break;
            }
        }
        if !progressed {
            break;
        }
        let (rem_loops, _) = new_hole_loops(pm, orig_bnd);
        let mut after_tri = rem_loops.len();
        for lp in rem_loops {
            if lp.len() == 3 {
                let mut cand = pm.clone();
                cand.faces.push(vec![lp[0], lp[1], lp[2]]);
                let open_next = count_open(&cand);
                if open_next < open_cur && defects(&cand) <= defects(pm) {
                    *pm = cand;
                    open_cur = open_next;
                    after_tri = after_tri.saturating_sub(1);
                }
            }
        }
        zipped += loops_before.saturating_sub(after_tri);
        if open_cur == 0 {
            break;
        }
    }
    zipped
}

/// FYM-Q3: the tear fallback. Every interior hole the extraction left open (a boundary loop of edges that are not
/// `orig_bnd_edges`) is closed: pinch vertices on new hole boundaries are split into simple loops first, then the DP
/// pure-quad fill runs with a cap of [`FALLBACK_DP_MAX_EDGES`] edges, then a fan around a new centre vertex (the loop's
/// centroid projected onto the working surface), and finally collinear/degenerate slit loops are zipped by merging a
/// loop edge. A mesh without new holes is not touched.
pub fn close_holes_fallback(
    pm: &mut PolyMesh,
    vq: &mut Vec<V3>,
    flags: &mut Vec<u8>,
    orig_bnd_edges: &HashSet<(u32, u32)>,
    work_bvh: &Bvh,
) -> HoleFallback {
    let mut hf = HoleFallback::default();
    let open_before = pm.edge_faces().iter().filter(|(e, fs)| fs.len() == 1 && !orig_bnd_edges.contains(e)).count();
    if open_before == 0 {
        return hf;
    }
    vq.resize(pm.positions.len(), [1.0, 0.0, 0.0]);
    flags.resize(pm.positions.len(), 0);
    let mut orig_bnd = orig_bnd_edges.clone();
    split_pinch_vertices_preserving_components(pm, vq, flags, &mut orig_bnd, true);
    let (loops, _) = new_hole_loops(pm, &orig_bnd);
    hf.max_edges = loops.iter().map(|l| l.len()).max().unwrap_or(0);
    hf.dp = fill_holes_dp(pm, vq, flags, &orig_bnd, work_bvh, FALLBACK_DP_MAX_EDGES);
    let (loops, _) = new_hole_loops(pm, &orig_bnd);
    let mut base = defects(pm);
    for lp in loops {
        let m = lp.len();
        let mut cen = [0.0; 3];
        for &v in &lp {
            cen = add(cen, pm.positions[v as usize]);
        }
        let cen = scale(cen, 1.0 / m as f64);
        let cen = work_bvh.closest(cen).map(|h| h.point).unwrap_or(cen);
        let c = pm.positions.len() as u32;
        let mut faces: Vec<Vec<u32>> = (0..m / 2).map(|k| vec![c, lp[2 * k], lp[2 * k + 1], lp[(2 * k + 2) % m]]).collect();
        if m % 2 == 1 {
            faces.push(vec![c, lp[m - 1], lp[0]]);
        }
        let n_faces = pm.faces.len();
        pm.positions.push(cen);
        pm.faces.extend(faces);
        let d = defects(pm);
        if d <= base {
            base = d;
            vq.push(vq.get(lp[0] as usize).copied().unwrap_or([1.0, 0.0, 0.0]));
            flags.push(0);
            hf.fan += 1;
        } else {
            pm.faces.truncate(n_faces);
            pm.positions.pop();
        }
    }
    hf.zip = zip_slit_loops(pm, &orig_bnd);
    let (left, rest) = new_hole_loops(pm, &orig_bnd);
    hf.left = left.len() + usize::from(rest > 0);
    hf
}

/// Walk the closed CCW ring of quad faces around interior vertex `v`.
/// Returns `Some((ordered_quad_indices, ordered_neighbor_vertices))` where `Q_i = [v, u_i, w_i, u_{i+1}]`.
fn closed_quad_ring(pm: &PolyMesh, vf: &[Vec<u32>], v: u32) -> Option<(Vec<usize>, Vec<u32>)> {
    let inc = &vf[v as usize];
    if inc.len() < 3 {
        return None;
    }
    // Map each outgoing neighbor u_i -> (quad_idx, incoming neighbor u_{i+1}) where Q = [v, u_i, w_i, u_{i+1}].
    let mut step: HashMap<u32, (usize, u32)> = HashMap::with_capacity(inc.len());
    for &fi in inc {
        let f = &pm.faces[fi as usize];
        if f.len() != 4 {
            return None;
        }
        let pos = f.iter().position(|&x| x == v)?;
        let u_out = f[(pos + 1) % 4];
        let u_in = f[(pos + 3) % 4];
        if step.insert(u_out, (fi as usize, u_in)).is_some() {
            return None;
        }
    }
    let start = *step.keys().min()?;
    let mut quads = Vec::with_capacity(inc.len());
    let mut nbrs = Vec::with_capacity(inc.len());
    let mut cur = start;
    // a pinch vertex whose fans are several shorter closed rings would otherwise walk one ring repeatedly
    let mut seen: HashSet<u32> = HashSet::with_capacity(inc.len());
    for _ in 0..inc.len() {
        if !seen.insert(cur) {
            return None;
        }
        let &(fi, nxt) = step.get(&cur)?;
        quads.push(fi);
        nbrs.push(cur);
        cur = nxt;
    }
    if cur != start || quads.len() != inc.len() {
        return None;
    }
    Some((quads, nbrs))
}

/// Dissolve interior valence-2 doublets and split interior valence > 5 vertices into lower-valence pairs
/// (`{3, 4, 5}`), strictly decreasing excess valence above 5 and preserving pure quads and manifoldness.
///
/// Returns `(doublets_removed, high_valence_splits)`.
pub fn clean_valence(
    pm: &mut PolyMesh,
    vq: &mut Vec<V3>,
    flags: &mut Vec<u8>,
    work_bvh: &Bvh,
    max_iters: usize,
) -> (usize, usize) {
    let mut total_doublets = 0usize;
    let mut total_splits = 0usize;

    for _iter in 0..max_iters {
        let d_rem = remove_doublets(pm, flags);
        total_doublets += d_rem;

        let ef = pm.edge_faces();
        let nv = pm.positions.len();
        let mut val = vec![0u32; nv];
        let mut bnd = vec![false; nv];
        for (&(a, b), fs) in &ef {
            val[a as usize] += 1;
            val[b as usize] += 1;
            if fs.len() != 2 {
                bnd[a as usize] = true;
                bnd[b as usize] = true;
            }
        }
        let vf = pm.vertex_faces();

        // Candidate interior vertices with valence > 5, highest valence first.
        let mut high_vs: Vec<(u32, u32)> = (0..nv as u32)
            .filter(|&v| !bnd[v as usize] && val[v as usize] > 5 && flags.get(v as usize).copied().unwrap_or(0) < 2)
            .map(|v| (val[v as usize], v))
            .collect();
        high_vs.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));

        let mut busy = vec![false; nv];
        let mut splits_this_iter = 0usize;

        for (d_u32, v) in high_vs {
            let d = d_u32 as usize;
            if busy[v as usize] {
                continue;
            }
            let Some((quads, nbrs)) = closed_quad_ring(pm, &vf, v) else {
                continue;
            };
            if nbrs.len() != d || nbrs.iter().any(|&u| busy[u as usize]) {
                continue;
            }

            // Pick best split pair (a, b) with k1 = b - a ~ d / 2 strictly decreasing excess valence > 5.
            let old_exc_v = d.saturating_sub(5);
            let mut best: Option<(usize, usize, f64, usize, usize)> = None;
            let k_lo = (d / 2).max(2);
            let k_hi = (d - k_lo).max(k_lo);

            for a in 0..d {
                for k1 in k_lo..=k_hi {
                    let k2 = d - k1;
                    if k1 < 2 || k2 < 2 {
                        continue;
                    }
                    let b = (a + k1) % d;
                    if a >= b && k1 == k2 {
                        continue; // symmetric duplicate
                    }
                    let (ua, ub) = (nbrs[a], nbrs[b]);
                    if ua == ub || bnd[ua as usize] || bnd[ub as usize] {
                        continue;
                    }
                    let va = val[ua as usize] as usize;
                    let vb = val[ub as usize] as usize;
                    let old_exc = old_exc_v + va.saturating_sub(5) + vb.saturating_sub(5);
                    let new_exc = (k1 + 1).saturating_sub(5)
                        + (k2 + 1).saturating_sub(5)
                        + (va + 1).saturating_sub(5)
                        + (vb + 1).saturating_sub(5);
                    if new_exc >= old_exc {
                        continue;
                    }
                    // Oppositeness score: prefer rays u_a - v and u_b - v nearly antiparallel (dot -> -1).
                    let da = normalize(sub(pm.positions[ua as usize], pm.positions[v as usize]));
                    let db = normalize(sub(pm.positions[ub as usize], pm.positions[v as usize]));
                    let opp = dot(da, db); // smaller (closer to -1) is better
                    let nb_sum = va + vb;
                    let better = match best {
                        None => true,
                        Some((be, bs, bo, _, _)) => {
                            (new_exc, nb_sum) < (be, bs) || ((new_exc, nb_sum) == (be, bs) && opp < bo - 1e-12)
                        }
                    };
                    if better {
                        best = Some((new_exc, nb_sum, opp, a, b));
                    }
                }
            }

            let Some((_, _, _, a, b)) = best else {
                continue;
            };
            let k1 = (b + d - a) % d;
            let (ua, ub) = (nbrs[a], nbrs[b]);

            // Compute positions for v1 (side a..b) and v2 (side b..a).
            let mut c1 = [0.0; 3];
            let mut n1 = 0.0f64;
            for step in 1..k1 {
                c1 = add(c1, pm.positions[nbrs[(a + step) % d] as usize]);
                n1 += 1.0;
            }
            let c1 = scale(c1, 1.0 / n1.max(1.0));

            let mut c2 = [0.0; 3];
            let mut n2 = 0.0f64;
            for step in 1..(d - k1) {
                c2 = add(c2, pm.positions[nbrs[(b + step) % d] as usize]);
                n2 += 1.0;
            }
            let c2 = scale(c2, 1.0 / n2.max(1.0));

            // Try displacement fraction 0.25, then 0.12 if needed, checking local quad orientation.
            let old_pv = pm.positions[v as usize];
            let old_normals: Vec<V3> = quads.iter().map(|&qi| normalize(pm.face_normal_raw(qi))).collect();
            let mut chosen: Option<(V3, V3)> = None;
            for frac in [0.25, 0.12] {
                let p1_raw = lerp(old_pv, c1, frac);
                let p2_raw = lerp(old_pv, c2, frac);
                let p1 = work_bvh.closest(p1_raw).map(|h| h.point).unwrap_or(p1_raw);
                let p2 = work_bvh.closest(p2_raw).map(|h| h.point).unwrap_or(p2_raw);
                if dist(p1, p2) <= 1e-10 * dist(old_pv, c1).max(dist(old_pv, c2)) {
                    continue;
                }
                // Check new quad [v1, ub, v2, ua] and modified quads do not invert.
                let mut ok = true;
                for (local_i, &qi) in quads.iter().enumerate() {
                    let is_side1 = {
                        let off = (local_i + d - a) % d;
                        off < k1
                    };
                    let f = &pm.faces[qi];
                    let pts = [0, 1, 2, 3].map(|j| {
                        if f[j] == v {
                            if is_side1 { p1 } else { p2 }
                        } else {
                            pm.positions[f[j] as usize]
                        }
                    });
                    let n_new = add(tri_normal_raw(pts[0], pts[1], pts[2]), tri_normal_raw(pts[0], pts[2], pts[3]));
                    if degenerate_area(norm(n_new), &pts, 1e-14) || dot(normalize(n_new), old_normals[local_i]) < 0.2 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let nq = add(
                        tri_normal_raw(p1, pm.positions[ub as usize], p2),
                        tri_normal_raw(p1, p2, pm.positions[ua as usize]),
                    );
                    let avg_n = normalize(old_normals.iter().fold([0.0; 3], |acc, &x| add(acc, x)));
                    if degenerate_area(norm(nq), &[p1, pm.positions[ub as usize], p2, pm.positions[ua as usize]], 1e-14) || dot(normalize(nq), avg_n) < 0.0 {
                        ok = false;
                    }
                }
                if ok {
                    chosen = Some((p1, p2));
                    break;
                }
            }

            let Some((p1, p2)) = chosen else {
                continue;
            };

            // Commit vertex split: v stays v1 (side a..b), v2 is new vertex (side b..a), new quad = [v1, ub, v2, ua].
            let v2 = pm.positions.len() as u32;
            pm.positions[v as usize] = p1;
            pm.positions.push(p2);
            let qv = vq.get(v as usize).copied().unwrap_or([1.0, 0.0, 0.0]);
            vq.push(qv);
            flags.push(flags.get(v as usize).copied().unwrap_or(0));

            for step in 0..(d - k1) {
                let qi = quads[(b + step) % d];
                for vert in &mut pm.faces[qi] {
                    if *vert == v {
                        *vert = v2;
                    }
                }
            }
            pm.faces.push(vec![v, ub, v2, ua]);

            busy[v as usize] = true;
            for &u in &nbrs {
                busy[u as usize] = true;
            }
            splits_this_iter += 1;
            total_splits += 1;
        }

        if d_rem == 0 && splits_this_iter == 0 {
            break;
        }
    }

    (total_doublets, total_splits)
}

/// Bridge components of the same working-mesh component that were separated by Stage D pinch-fan splitting
/// (typically two closed shells meeting at a thin neck that collapsed to one cluster pinch vertex) via a manifold
/// 4-quad connected-sum collar between two opposite-facing interior quads at the split neck.
///
/// Only bridges component pairs that originated from the same connected component of `work` (`cluster_work_comp`),
/// so genuinely disconnected parts of a multi-part mesh are never joined. Only commits a bridge when it strictly
/// preserves topological validity (`defects(&cand) <= base_defects`) and reduces the component count by 1.
fn bridge_pinch_split_components(
    pm: &mut PolyMesh,
    pinch_origin: &[u32],
    cluster_work_comp: &[u32],
    work: &TriMesh,
    work_bvh: &Bvh,
    target_components: usize,
) -> usize {
    use std::collections::BTreeSet;

    let init_comps = pm.n_components();
    if pm.faces.is_empty() || pinch_origin.is_empty() || init_comps <= target_components {
        return 0;
    }

    let mut bridged = 0usize;
    let max_bridges = init_comps.saturating_sub(target_components);

    for _step in 0..max_bridges {
        let nv = pm.positions.len();
        let mut dsu = Dsu::new(nv);
        let mut used = vec![false; nv];
        for f in &pm.faces {
            for &v in f {
                used[v as usize] = true;
                dsu.union(f[0], v);
            }
        }
        let cur_comps = (0..nv as u32).filter(|&v| used[v as usize] && dsu.find(v) == v).count();
        if cur_comps <= target_components {
            break;
        }

        let base_defects = defects(pm);
        let ef = pm.edge_faces();
        let vf = pm.vertex_faces();

        // Reference edge length for scale-invariant distance / degeneracy checks.
        let ref_len = {
            let mut s = 0.0;
            for &(a, b) in ef.keys() {
                s += dist(pm.positions[a as usize], pm.positions[b as usize]);
            }
            (s / ef.len().max(1) as f64).max(f64::MIN_POSITIVE)
        };

        // Eligible interior quads: 4 distinct vertices and every edge has strictly 2 incident faces.
        let interior_quad: Vec<bool> = (0..pm.faces.len())
            .map(|fi| {
                let f = &pm.faces[fi];
                if f.len() != 4 {
                    return false;
                }
                if f[0] == f[1] || f[0] == f[2] || f[0] == f[3] || f[1] == f[2] || f[1] == f[3] || f[2] == f[3] {
                    return false;
                }
                (0..4).all(|k| ef.get(&ekey(f[k], f[(k + 1) % 4])).is_some_and(|inc| inc.len() == 2))
            })
            .collect();

        // Map each pm component to its original working-mesh component via pre-split cluster origins.
        let mut comp_wcomp: BTreeMap<u32, u32> = BTreeMap::new();
        let mut by_origin: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (v_idx, &orig) in pinch_origin.iter().enumerate() {
            if v_idx >= nv || !used[v_idx] {
                continue;
            }
            let v = v_idx as u32;
            let r = dsu.find(v);
            if (orig as usize) < cluster_work_comp.len() {
                comp_wcomp.entry(r).or_insert(cluster_work_comp[orig as usize]);
                by_origin.entry(orig).or_default().push(v);
            }
        }

        // Group pm components sharing the same working-mesh component.
        let mut by_wcomp: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (&r, &wc) in &comp_wcomp {
            by_wcomp.entry(wc).or_default().push(r);
        }

        // Direct pinch-split pairs across distinct pm components of the same working-mesh component.
        let mut split_pairs: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
        for verts in by_origin.values() {
            if verts.len() < 2 {
                continue;
            }
            for (i, &u) in verts.iter().enumerate() {
                for &w in &verts[(i + 1)..] {
                    let (ru, rw) = (dsu.find(u), dsu.find(w));
                    if ru == rw {
                        continue;
                    }
                    if comp_wcomp.get(&ru) != comp_wcomp.get(&rw) {
                        continue;
                    }
                    if ru < rw {
                        split_pairs.entry((ru, rw)).or_default().push((u, w));
                    } else {
                        split_pairs.entry((rw, ru)).or_default().push((w, u));
                    }
                }
            }
        }

        // Ordered list of component pairs (ra, rb) to attempt: pinch-linked pairs first, then any other same-work-comp pair.
        let mut comp_pairs: Vec<(u32, u32)> = split_pairs.keys().copied().collect();
        for cs in by_wcomp.values() {
            if cs.len() < 2 {
                continue;
            }
            for (i, &c1) in cs.iter().enumerate() {
                for &c2 in &cs[(i + 1)..] {
                    let pair = (c1.min(c2), c1.max(c2));
                    if !split_pairs.contains_key(&pair) {
                        comp_pairs.push(pair);
                    }
                }
            }
        }

        // Pre-collect interior quads per component only if needed.
        let mut comp_quads: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (fi, f) in pm.faces.iter().enumerate() {
            if interior_quad[fi] {
                comp_quads.entry(dsu.find(f[0])).or_default().push(fi);
            }
        }

        let quad_geom = |pos_fn: &dyn Fn(u32) -> V3, f: &[u32]| -> (V3, V3, f64) {
            let p = [pos_fn(f[0]), pos_fn(f[1]), pos_fn(f[2]), pos_fn(f[3])];
            let cen = scale(add(add(p[0], p[1]), add(p[2], p[3])), 0.25);
            let nr = add(tri_normal_raw(p[0], p[1], p[2]), tri_normal_raw(p[0], p[2], p[3]));
            let area2 = norm(nr);
            let n = if !degenerate_area(area2, &p, 1e-15) { scale(nr, 1.0 / area2) } else { [0.0; 3] };
            (cen, n, area2)
        };

        let mut did_bridge = false;
        for (ra, rb) in comp_pairs {
            let (Some(all_qa), Some(all_qb)) = (comp_quads.get(&ra), comp_quads.get(&rb)) else {
                continue;
            };
            if all_qa.is_empty() || all_qb.is_empty() {
                continue;
            }

            // Localize candidate quads around pinch vertices when present; fall back to closest quads between ra & rb.
            let (faces_a, faces_b): (Vec<usize>, Vec<usize>) = if let Some(pairs) = split_pairs.get(&(ra, rb)) {
                let mut va: BTreeSet<u32> = BTreeSet::new();
                let mut vb: BTreeSet<u32> = BTreeSet::new();
                for &(u, w) in pairs {
                    va.insert(u);
                    vb.insert(w);
                    for &fi in &vf[u as usize] {
                        for &x in &pm.faces[fi as usize] {
                            va.insert(x);
                        }
                    }
                    for &fi in &vf[w as usize] {
                        for &x in &pm.faces[fi as usize] {
                            vb.insert(x);
                        }
                    }
                }
                let mut fa_set: BTreeSet<usize> = BTreeSet::new();
                for &v in &va {
                    for &fi in &vf[v as usize] {
                        if interior_quad[fi as usize] {
                            fa_set.insert(fi as usize);
                        }
                    }
                }
                let mut fb_set: BTreeSet<usize> = BTreeSet::new();
                for &v in &vb {
                    for &fi in &vf[v as usize] {
                        if interior_quad[fi as usize] {
                            fb_set.insert(fi as usize);
                        }
                    }
                }
                if fa_set.is_empty() || fb_set.is_empty() {
                    (all_qa.clone(), all_qb.clone())
                } else {
                    (fa_set.into_iter().collect(), fb_set.into_iter().collect())
                }
            } else {
                // Keep search bounded by taking up to 64 quads from each side closest to the other side's centroid.
                let comp_cen = |qs: &[usize]| -> V3 {
                    let mut c = [0.0; 3];
                    for &fi in qs {
                        c = add(c, pm.face_centroid(fi));
                    }
                    scale(c, 1.0 / qs.len().max(1) as f64)
                };
                let (ca0, cb0) = (comp_cen(all_qa), comp_cen(all_qb));
                let pick_near = |qs: &[usize], target: V3| -> Vec<usize> {
                    if qs.len() <= 64 {
                        return qs.to_vec();
                    }
                    let mut v: Vec<(f64, usize)> = qs.iter().map(|&fi| (dist2(pm.face_centroid(fi), target), fi)).collect();
                    v.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal).then(x.1.cmp(&y.1)));
                    v.truncate(64);
                    v.into_iter().map(|(_, fi)| fi).collect()
                };
                (pick_near(all_qa, cb0), pick_near(all_qb, ca0))
            };

            // Compute nudged positions for vertices that sit coincident (or nearly coincident) with the opposite side.
            let mut verts_a: BTreeSet<u32> = BTreeSet::new();
            let mut verts_b: BTreeSet<u32> = BTreeSet::new();
            for &fi in &faces_a {
                for &v in &pm.faces[fi] {
                    verts_a.insert(v);
                }
            }
            for &fi in &faces_b {
                for &v in &pm.faces[fi] {
                    verts_b.insert(v);
                }
            }
            let mut nudged: HashMap<u32, V3> = HashMap::new();
            {
                let nudge_vert = |v: u32, frac: f64| -> V3 {
                    let pv = pm.positions[v as usize];
                    let mut sum = [0.0; 3];
                    let mut cnt = 0.0;
                    let mut seen_nb: BTreeSet<u32> = BTreeSet::new();
                    for &fi in &vf[v as usize] {
                        let f = &pm.faces[fi as usize];
                        if let Some(pos_i) = f.iter().position(|&x| x == v) {
                            for nb in [f[(pos_i + 1) % f.len()], f[(pos_i + f.len() - 1) % f.len()]] {
                                if seen_nb.insert(nb) && dist(pv, pm.positions[nb as usize]) > 1e-9 * ref_len {
                                    sum = add(sum, pm.positions[nb as usize]);
                                    cnt += 1.0;
                                }
                            }
                        }
                    }
                    if cnt == 0.0 {
                        return pv;
                    }
                    let avg = scale(sum, 1.0 / cnt);
                    let p_raw = lerp(pv, avg, frac);
                    let p_proj = work_bvh.closest(p_raw).map(|h| h.point).unwrap_or(p_raw);
                    if dist(p_proj, pv) > 0.05 * ref_len { p_proj } else { p_raw }
                };
                let sep_thresh2 = (0.05 * ref_len).powi(2);
                for &u in &verts_a {
                    let pu = pm.positions[u as usize];
                    if verts_b.iter().any(|&w| dist2(pu, pm.positions[w as usize]) < sep_thresh2) {
                        nudged.insert(u, nudge_vert(u, 0.25));
                    }
                }
                for &w in &verts_b {
                    let pw = pm.positions[w as usize];
                    if verts_a.iter().any(|&u| dist2(pw, pm.positions[u as usize]) < sep_thresh2) {
                        nudged.insert(w, nudge_vert(w, 0.25));
                    }
                }
            }

            // Score every opposite-facing candidate quad pair (fa, fb) and untwisted shift s in 0..4.
            let mut cands: Vec<(f64, usize, usize, usize)> = Vec::new();
            {
                let pos_at = |v: u32| -> V3 { nudged.get(&v).copied().unwrap_or(pm.positions[v as usize]) };
                for &fa in &faces_a {
                    let a = &pm.faces[fa];
                    let (ca_c, na, area_a) = quad_geom(&pos_at, a);
                    if area_a <= 1e-12 * ref_len * ref_len {
                        continue;
                    }
                    for &fb in &faces_b {
                        let b = &pm.faces[fb];
                        let (cb_c, nb, area_b) = quad_geom(&pos_at, b);
                        if area_b <= 1e-12 * ref_len * ref_len {
                            continue;
                        }
                        let diff = sub(cb_c, ca_c);
                        let d_cen = norm(diff);
                        if d_cen <= 1e-12 * ref_len || d_cen > 6.0 * ref_len {
                            continue;
                        }
                        let dir_ab = scale(diff, 1.0 / d_cen);
                        let facing = dot(na, dir_ab) - dot(nb, dir_ab) - dot(na, nb);
                        if dot(na, nb) > 0.35 || facing <= 0.25 {
                            continue;
                        }
                        let mid_ab = scale(add(ca_c, cb_c), 0.5);

                        for s in 0..4usize {
                            let mut len_sum = 0.0;
                            let mut qq_sum = 0.0;
                            let mut align_sum = 0.0;
                            let mut ok = true;
                            for i in 0..4usize {
                                let q = [a[i], a[(i + 1) % 4], b[(s + 7 - i) % 4], b[(s + 4 - i) % 4]];
                                let pts = [pos_at(q[0]), pos_at(q[1]), pos_at(q[2]), pos_at(q[3])];
                                let (q_cen, nq, q_area2) = quad_geom(&pos_at, &q);
                                if q_area2 <= 1e-12 * ref_len * ref_len {
                                    ok = false;
                                    break;
                                }
                                let radial = sub(q_cen, mid_ab);
                                if norm(radial) > 1e-12 * ref_len && dot(nq, normalize(radial)) < -0.25 {
                                    ok = false;
                                    break;
                                }
                                let (_, sn) = surface_normal(work, work_bvh, q_cen);
                                let align = dot(nq, sn);
                                if align < -0.5 {
                                    ok = false;
                                    break;
                                }
                                len_sum += dist(pts[0], pts[3]);
                                qq_sum += quad_quality(pts, 80.0);
                                align_sum += align;
                            }
                            if !ok {
                                continue;
                            }
                            let cost = (len_sum / (4.0 * ref_len)) / facing.max(0.3)
                                - 0.35 * (qq_sum * 0.25)
                                - 0.25 * (align_sum * 0.25);
                            cands.push((cost, fa, fb, s));
                        }
                    }
                }
            }

            cands.sort_by(|x, y| {
                x.0.partial_cmp(&y.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(x.1.cmp(&y.1))
                    .then(x.2.cmp(&y.2))
                    .then(x.3.cmp(&y.3))
            });

            for &(_, fa, fb, s) in cands.iter().take(8) {
                let a = pm.faces[fa].clone();
                let b = pm.faces[fb].clone();
                let mut cand = pm.clone();
                for &v in a.iter().chain(b.iter()) {
                    if let Some(&np) = nudged.get(&v) {
                        cand.positions[v as usize] = np;
                    }
                }
                let mut new_faces: Vec<Vec<u32>> = Vec::with_capacity(cand.faces.len() + 2);
                for (fi, f) in cand.faces.into_iter().enumerate() {
                    if fi != fa && fi != fb {
                        new_faces.push(f);
                    }
                }
                for i in 0..4usize {
                    new_faces.push(vec![a[i], a[(i + 1) % 4], b[(s + 7 - i) % 4], b[(s + 4 - i) % 4]]);
                }
                cand.faces = new_faces;

                if defects(&cand) <= base_defects && cand.n_components() == cur_comps - 1 {
                    *pm = cand;
                    bridged += 1;
                    did_bridge = true;
                    break;
                }
            }
            if did_bridge {
                break;
            }
        }
        if !did_bridge {
            break;
        }
    }

    bridged
}

/// Full Stage D extraction + cleanup (+ Stage C dynamic Eq. 9 solve) from a regularized, flip-eliminated `FlowMesh`.
pub fn extract_pure_quads(
    fm: &FlowMesh,
    work: &TriMesh,
    work_bvh: &Bvh,
    p: &FlowParams,
) -> (PolyMesh, Vec<u8>, ExtractStats, FlowExtractStats) {
    let t0 = std::time::Instant::now();
    let mut est = ExtractStats::default();
    let mut fst = FlowExtractStats::default();
    let nv = fm.pos.len();
    if nv == 0 || fm.tris.is_empty() {
        est.seconds = t0.elapsed().as_secs_f64();
        fst.seconds = est.seconds;
        return (PolyMesh::default(), Vec::new(), est, fst);
    }

    // 1. Cluster vertices connected by d == [0, 0] edges.
    let mut dsu = Dsu::new(nv);
    for (eid, &(u, v)) in fm.edges.iter().enumerate() {
        if fm.d[eid] == [0, 0] {
            est.zero_edges += 1;
            dsu.union(u, v);
        }
    }

    let mut root_to_cid: HashMap<u32, u32> = HashMap::new();
    let mut cid = vec![0u32; nv];
    let mut n_clusters = 0u32;
    for (v, slot) in cid.iter_mut().enumerate() {
        let r = dsu.find(v as u32);
        let c = *root_to_cid.entry(r).or_insert_with(|| {
            let id = n_clusters;
            n_clusters += 1;
            id
        });
        *slot = c;
    }
    let nc = n_clusters as usize;
    est.clusters = nc;
    est.collapsed = nv.saturating_sub(nc);

    // Track which working-mesh connected component each cluster belongs to (for pinch-split bridging).
    let cluster_work_comp: Vec<u32> = {
        let mut wdsu = Dsu::new(nv);
        for t in &fm.tris {
            wdsu.union(t[0], t[1]);
            wdsu.union(t[0], t[2]);
        }
        let mut cw = vec![0u32; nc];
        for v in 0..nv {
            cw[cid[v] as usize] = wdsu.find(v as u32);
        }
        cw
    };

    // Aggregate per-cluster positions (from Stage C fm.o, preferring strongest snap rank), normals, orientations, flags.
    let mut pos_acc = vec![([0.0; 3], 0.0f64, 0u8); nc];
    let mut n_acc = vec![[0.0; 3]; nc];
    let mut q_acc = vec![([0.0; 3], 0.0f64); nc];

    for v in 0..nv {
        let c = cid[v] as usize;
        let rk = snap_rank(fm.snap[v]);
        if rk > pos_acc[c].2 {
            pos_acc[c] = ([0.0; 3], 0.0, rk);
        }
        if rk == pos_acc[c].2 {
            pos_acc[c].0 = add(pos_acc[c].0, fm.o[v]);
            pos_acc[c].1 += 1.0;
        }
        n_acc[c] = add(n_acc[c], fm.n[v]);
        if q_acc[c].1 == 0.0 {
            q_acc[c] = (fm.q[v], 1.0);
        } else {
            let cur_n = if norm(n_acc[c]) > 1e-12 { normalize(n_acc[c]) } else { fm.n[v] };
            let (qa, qb) = compat_orientation(q_acc[c].0, cur_n, fm.q[v], fm.n[v]);
            q_acc[c].0 = add(qa, qb);
            q_acc[c].1 += 1.0;
        }
    }

    let mut pos = Vec::with_capacity(nc);
    let mut vn = Vec::with_capacity(nc);
    let mut vq = Vec::with_capacity(nc);
    let mut flags = Vec::with_capacity(nc);
    for c in 0..nc {
        let p_raw = if pos_acc[c].1 > 0.0 { scale(pos_acc[c].0, 1.0 / pos_acc[c].1) } else { [0.0; 3] };
        pos.push(work_bvh.closest(p_raw).map(|h| h.point).unwrap_or(p_raw));
        let nc_v = if norm(n_acc[c]) > 1e-12 { normalize(n_acc[c]) } else { [0.0, 0.0, 1.0] };
        vn.push(nc_v);
        let qc_raw = proj_t(nc_v, q_acc[c].0);
        vq.push(if norm(qc_raw) > 1e-12 { normalize(qc_raw) } else { any_perp(nc_v) });
        flags.push(pos_acc[c].2);
    }

    // Track original boundary edges at cluster level so hole filling never seals real open boundaries.
    let mut orig_bnd_edges: HashSet<(u32, u32)> = HashSet::new();
    for (eid, &(u, v)) in fm.edges.iter().enumerate() {
        if fm.orig_boundary[eid] {
            let (cu, cv) = (cid[u as usize], cid[v as usize]);
            if cu != cv {
                orig_bnd_edges.insert(ekey(cu, cv));
            }
        }
    }

    // 2. Collect surviving positive half-quad triangles.
    let mut raw_tris: Vec<HalfQuadTri> = Vec::with_capacity(fm.tris.len() / 4 + 16);
    for (f, t) in fm.tris.iter().enumerate() {
        let (c0, c1, c2) = (cid[t[0] as usize], cid[t[1] as usize], cid[t[2] as usize]);
        if c0 == c1 || c1 == c2 || c2 == c0 {
            continue;
        }
        let area_d = fm.signed_area(f);
        if area_d < 0 {
            est.flipped_before_fix += 1;
            continue;
        }
        if area_d == 0 {
            est.degenerate_dropped += 1;
            continue;
        }
        let mut diag_side = 255u8;
        for k in 0..3 {
            let e = fm.tri_edges[f][k].0 as usize;
            let d = fm.d[e];
            if d[0].abs() == 1 && d[1].abs() == 1 {
                diag_side = k as u8;
                break;
            }
        }
        let (p0, p1, p2) = (pos[c0 as usize], pos[c1 as usize], pos[c2 as usize]);
        let nr = tri_normal_raw(p0, p1, p2);
        let area3d = 0.5 * norm(nr);
        let cen = scale(add(add(p0, p1), p2), 1.0 / 3.0);
        let (_, sn) = surface_normal(work, work_bvh, cen);
        let align = if !degenerate_area(area3d, &[p0, p1, p2], 1e-15) { dot(normalize(nr), sn) } else { -1.0 };
        raw_tris.push(HalfQuadTri { verts: [c0, c1, c2], diag_side, align, area3d });
    }

    // 3. Enforce strict 2-manifold sheet + pinch-fan splitting.
    let (manifold_tris, pinch_splits, pinch_origin) =
        build_manifold_tris(raw_tris, &mut pos, &mut vn, &mut vq, &mut flags, &mut orig_bnd_edges);
    fst.pinch_splits = pinch_splits;
    est.lattice_tris = manifold_tris.len();

    // 4. Diagonal-hypotenuse pairing into pure quads.
    let (faces, nl, ng) = pair_half_quads(&pos, &manifold_tris);
    est.paired_lattice = nl;
    est.paired_geometric = ng;

    let mut pm = PolyMesh { positions: pos, faces };
    fst.stages.push(super::StageQuality::of("D_paired", &pm));

    // 5. Fill newly created small interior holes with pure quads (DP quadrangulation).
    //    First erode unpaired half-quads bordering new interior holes so mixed-diagonal odd holes become clean
    //    even-length quad-edge loops; keep the eroded+filled result unless it leaves more open boundary edges.
    if p.fill_holes && p.max_hole_edges >= 3 {
        let mut pm_e = pm.clone();
        let mut vq_e = vq.clone();
        let mut flags_e = flags.clone();
        let eroded = erode_hole_adjacent_tris(&mut pm_e, &orig_bnd_edges);
        if eroded > 0 {
            let filled_e = fill_holes_dp(&mut pm_e, &mut vq_e, &mut flags_e, &orig_bnd_edges, work_bvh, p.max_hole_edges);
            let bnd_e = pm_e.check().boundary_edges;
            let mut pm_plain = pm.clone();
            let mut vq_plain = vq.clone();
            let mut flags_plain = flags.clone();
            let filled_p = fill_holes_dp(&mut pm_plain, &mut vq_plain, &mut flags_plain, &orig_bnd_edges, work_bvh, p.max_hole_edges);
            let bnd_p = pm_plain.check().boundary_edges;
            if bnd_e <= bnd_p && (pm_e.n_tris() <= pm_plain.n_tris() || bnd_e < bnd_p) {
                pm = pm_e;
                vq = vq_e;
                flags = flags_e;
                fst.holes_filled = filled_e;
            } else {
                pm = pm_plain;
                vq = vq_plain;
                flags = flags_plain;
                fst.holes_filled = filled_p;
            }
        } else {
            fst.holes_filled = fill_holes_dp(&mut pm, &mut vq, &mut flags, &orig_bnd_edges, work_bvh, p.max_hole_edges);
        }
    }

    // 6. Pair any residual leftover triangles via guarded quad-strip walk, then a relaxed corner-turn walk
    //    (L-turn strips temporarily have a 180-deg corner that 2 tangential relax passes pop cleanly open).
    if pm.n_tris() >= 2 {
        for (len, g) in [
            (32usize, WalkGuard { min_quality: 0.15, max_fold_deg: 50.0 }),
            (48, WalkGuard { min_quality: 0.02, max_fold_deg: 75.0 }),
        ] {
            if pm.n_tris() < 2 {
                break;
            }
            let _ = pair_by_walk_guarded(&mut pm, len, Some(g));
        }
        if pm.n_tris() >= 2 {
            let before = pm.clone();
            let (paired, _) = pair_by_walk_guarded(&mut pm, 64, None);
            if paired > 0 {
                relax(&mut pm, &flags, work_bvh, 2, 0.5);
                // Keep the relaxed unguarded walks only if they did not introduce defects or inverted faces.
                let bad_def = defects(&pm) > defects(&before);
                let bad_inv = {
                    let count_inv = |m: &PolyMesh| -> usize {
                        let tm = m.triangulate();
                        (0..tm.n_faces())
                            .filter(|&f| {
                                let (a, b, c) = tm.tri(f);
                                let cen = scale(add(add(a, b), c), 1.0 / 3.0);
                                let (_, sn) = surface_normal(work, work_bvh, cen);
                                dot(tm.face_normal(f), sn) < 0.0
                            })
                            .count()
                    };
                    count_inv(&pm) > count_inv(&before)
                };
                if bad_def || bad_inv {
                    pm = before;
                }
            }
        }
    }

    // 6b. If pinch-fan splitting separated a connected region into multiple components, bridge the split neck with
    //     a manifold 4-quad connected-sum collar before valence cleanup and Eq. 9 solve (FYM-QF4v).
    if !p.allow_component_split {
        let cin = super::poly::face_components(work.n_verts(), work.triangles.iter().map(|t| t.as_slice()));
        fst.pinch_bridges =
            bridge_pinch_split_components(&mut pm, &pinch_origin, &cluster_work_comp, work, work_bvh, cin);
    }

    fst.stages.push(super::StageQuality::of("D_filled_walked", &pm));
    // 6c. FYM-Q3 tear fallback: interior holes the fill above left open (too long, odd and unfillable) are closed by
    //     a wider DP fill or a fan around a new vertex, so a closed input never gives a torn output.
    if p.fill_holes {
        fst.hole_fallback = close_holes_fallback(&mut pm, &mut vq, &mut flags, &orig_bnd_edges, work_bvh);
    }

    // 7. Valence cleanup: dissolve valence-2 doublets and split interior valence > 5 vertices.
    if p.valence_cleanup && p.valence_iters > 0 {
        let (dbl, spl) = clean_valence(&mut pm, &mut vq, &mut flags, work_bvh, p.valence_iters);
        fst.doublets_removed = dbl;
        fst.high_valence_splits = spl;
    }
    fst.stages.push(super::StageQuality::of("D_valence", &pm));

    // 8. Stage C dynamic Eq. (9) position solve + Scaled-Jacobian untangling before compaction/refit.
    if p.pos_solve_dynamic && !pm.faces.is_empty() {
        let dst = solve_positions_on_quads(&mut pm, &vq, &flags, work_bvh, fm.scale, p.pos_anchor_weight, 2);
        fst.pos_dynamic_seconds = dst.seconds;
    }
    if !pm.faces.is_empty() {
        let _ = untangle_negative_sj(&mut pm, work_bvh, work, 16);
    }

    // 8b. A pillow (two quads on the same vertices) or a zero-area face is a topological defect the other counters do
    //     not all see: never emit them (a budget too small for any valid quad mesh leaves the mesh empty; the caller
    //     reports that).
    {
        let (deg, dup) = repair_degenerate_faces(&mut pm, 0.0);
        fst.degenerate_faces_dropped = deg;
        fst.duplicate_faces_dropped = dup;
        if p.fill_holes && deg + dup > 0 {
            let more = close_holes_fallback(&mut pm, &mut vq, &mut flags, &orig_bnd_edges, work_bvh);
            fst.hole_fallback.add(more);
        }
    }

    // 9. Compact unreferenced vertices (keeping flags synchronized).
    let mut map = vec![u32::MAX; pm.positions.len()];
    let mut compact_pos = Vec::new();
    let mut compact_flags = Vec::new();
    for f in &mut pm.faces {
        for v in f.iter_mut() {
            if map[*v as usize] == u32::MAX {
                map[*v as usize] = compact_pos.len() as u32;
                compact_pos.push(pm.positions[*v as usize]);
                compact_flags.push(flags.get(*v as usize).copied().unwrap_or(0));
            }
            *v = map[*v as usize];
        }
    }
    pm.positions = compact_pos;

    est.quads = pm.n_quads();
    est.tris = pm.n_tris();
    est.seconds = t0.elapsed().as_secs_f64();
    fst.seconds = est.seconds;
    (pm, compact_flags, est, fst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{grid, icosphere};
    use crate::quad::flip::eliminate_flips;
    use crate::quad::flow::{solve_integer_flow, split_long_lattice_edges};
    use crate::quad::pos_solve::solve_positions_static_offsets;
    use crate::quad::posfield::{position_field, vertex_normals, vertex_orientation, PosParams};

    #[test]
    fn closed_quad_ring_rejects_pinch_of_two_short_rings() {
        // vertex 0 touches two separate closed 3-quad fans (valence 6, every edge has two faces)
        let mut faces = Vec::new();
        for (u, w) in [([1u32, 2, 3], [4u32, 5, 6]), ([7, 8, 9], [10, 11, 12])] {
            for i in 0..3 {
                faces.push(vec![0, u[i], w[i], u[(i + 1) % 3]]);
            }
        }
        let pm = PolyMesh { positions: vec![[0.0; 3]; 13], faces };
        let vf = pm.vertex_faces();
        assert_eq!(vf[0].len(), 6);
        assert!(closed_quad_ring(&pm, &vf, 0).is_none());
    }

    #[test]
    fn pinch_fan_splitting_turns_bowtie_pinch_into_manifold() {
        // Two disjoint fans meeting at shared pinch vertex 0:
        // Fan 1: [0, 1, 2], [0, 2, 3]; Fan 2: [0, 4, 5], [0, 5, 6].
        let mut pos = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-1.0, -1.0, 0.0],
            [0.0, -1.0, 0.0],
        ];
        let mut vn = vec![[0.0, 0.0, 1.0]; 7];
        let mut vq = vec![[1.0, 0.0, 0.0]; 7];
        let mut flags = vec![0u8; 7];
        let mut orig_bnd = HashSet::new();
        let mut tris = vec![
            HalfQuadTri { verts: [0, 1, 2], diag_side: 2, align: 1.0, area3d: 0.5 },
            HalfQuadTri { verts: [0, 2, 3], diag_side: 0, align: 1.0, area3d: 0.5 },
            HalfQuadTri { verts: [0, 4, 5], diag_side: 2, align: 1.0, area3d: 0.5 },
            HalfQuadTri { verts: [0, 5, 6], diag_side: 0, align: 1.0, area3d: 0.5 },
        ];
        let splits = split_pinch_fans(&mut tris, &mut pos, &mut vn, &mut vq, &mut flags, &mut orig_bnd);
        assert_eq!(splits, 1, "bowtie pinch vertex must split into 2 fans");
        let pm = PolyMesh { positions: pos, faces: tris.iter().map(|t| t.verts.to_vec()).collect() };
        assert_eq!(pm.check().pinch_vertices, 0);
        assert_eq!(defects(&pm), 0);
    }

    #[test]
    fn pinch_bridge_rejoins_split_closed_shells_and_respects_work_components() {
        // Two unit cubes at z in [-1, 0] and z in [0.2, 1.2], facing each other across z = 0..0.2.
        let cube_faces = |off: u32| -> Vec<Vec<u32>> {
            vec![
                vec![off, off + 3, off + 2, off + 1],     // bottom (-z)
                vec![off + 4, off + 5, off + 6, off + 7], // top (+z)
                vec![off, off + 1, off + 5, off + 4],     // front (-y)
                vec![off + 1, off + 2, off + 6, off + 5], // right (+x)
                vec![off + 2, off + 3, off + 7, off + 6], // back (+y)
                vec![off + 3, off, off + 4, off + 7],     // left (-x)
            ]
        };
        let cube_verts = |z0: f64, z1: f64| -> Vec<V3> {
            vec![
                [0.0, 0.0, z0],
                [1.0, 0.0, z0],
                [1.0, 1.0, z0],
                [0.0, 1.0, z0],
                [0.0, 0.0, z1],
                [1.0, 0.0, z1],
                [1.0, 1.0, z1],
                [0.0, 1.0, z1],
            ]
        };
        let mut pos = cube_verts(-1.0, 0.0);
        pos.extend(cube_verts(0.2, 1.2));
        let mut faces = cube_faces(0);
        faces.extend(cube_faces(8));
        let pm0 = PolyMesh { positions: pos, faces };
        assert_eq!(pm0.n_components(), 2);
        assert_eq!(defects(&pm0), 0);

        // Reference surface = outer box spanning z in [-1, 1.2].
        let ref_box = PolyMesh { positions: cube_verts(-1.0, 1.2), faces: cube_faces(0) }.triangulate();
        let ref_bvh = Bvh::from_mesh(&ref_box);

        // Case 1: vertices 4 (cube A top) and 8 (cube B bottom) share pinch_origin 4 and same work_comp 0 -> bridge!
        let mut pinch_origin: Vec<u32> = (0..16).collect();
        pinch_origin[8] = 4;
        let same_wc = vec![0u32; 16];
        let mut pm1 = pm0.clone();
        let n1 = bridge_pinch_split_components(&mut pm1, &pinch_origin, &same_wc, &ref_box, &ref_bvh, 1);
        assert_eq!(n1, 1, "must bridge two split shells of the same input component");
        assert_eq!(pm1.n_components(), 1);
        let c1 = pm1.check();
        assert_eq!(defects(&pm1), 0, "{c1:?}");
        assert_eq!(c1.boundary_edges, 0, "{c1:?}");
        assert_eq!(c1.tris, 0, "{c1:?}");
        assert_eq!(c1.quads, 14, "6 + 6 - 2 + 4 = 14 quads: {c1:?}");
        assert_eq!(c1.euler, 2, "{c1:?}");

        // Case 2: cubes come from two DIFFERENT working-mesh components -> must NOT bridge!
        let diff_wc: Vec<u32> = (0..16).map(|i| if i < 8 { 0 } else { 1 }).collect();
        let plain_orig: Vec<u32> = (0..16).collect();
        let mut pm2 = pm0.clone();
        let n2 = bridge_pinch_split_components(&mut pm2, &plain_orig, &diff_wc, &ref_box, &ref_bvh, 1);
        assert_eq!(n2, 0, "must never bridge genuinely separate input components");
        assert_eq!(pm2.n_components(), 2);
    }

    #[test]
    fn dp_hole_fill_closes_hexagonal_interior_hole_with_pure_quads() {
        // 3x3 quad grid with the central 2 quads removed -> 6-edge interior hole!
        let mut pos = Vec::new();
        for j in 0..4 {
            for i in 0..4 {
                pos.push([i as f64, j as f64, 0.0]);
            }
        }
        let id = |i: u32, j: u32| j * 4 + i;
        let mut faces = Vec::new();
        for j in 0..3 {
            for i in 0..3 {
                // Remove (1,1) and (2,1) -> no, keep ring around (1,1)+(1,2): use 4x4 grid removing (1,1) and (2,1).
                if j == 1 && (i == 1 || i == 2) {
                    continue;
                }
                faces.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        // Actually removing (1,1) and (2,1) hits the right boundary on a 3x3 quad grid! Use a 4x3 quad grid instead.
        pos.clear();
        faces.clear();
        for j in 0..4 {
            for i in 0..5 {
                pos.push([i as f64, j as f64, 0.0]);
            }
        }
        let id5 = |i: u32, j: u32| j * 5 + i;
        for j in 0..3 {
            for i in 0..4 {
                if j == 1 && (i == 1 || i == 2) {
                    continue; // interior 6-edge rectangular hole!
                }
                faces.push(vec![id5(i, j), id5(i + 1, j), id5(i + 1, j + 1), id5(i, j + 1)]);
            }
        }
        let mut pm = PolyMesh { positions: pos.clone(), faces };
        // Mark outer boundary edges as original boundaries.
        let mut orig_bnd = HashSet::new();
        for i in 0..4 {
            orig_bnd.insert(ekey(id5(i, 0), id5(i + 1, 0)));
            orig_bnd.insert(ekey(id5(i, 3), id5(i + 1, 3)));
        }
        for j in 0..3 {
            orig_bnd.insert(ekey(id5(0, j), id5(0, j + 1)));
            orig_bnd.insert(ekey(id5(4, j), id5(4, j + 1)));
        }
        let plane = TriMesh::new(
            vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 3.0, 0.0], [0.0, 3.0, 0.0]],
            vec![[0, 1, 2], [0, 2, 3]],
        );
        let bvh = Bvh::from_mesh(&plane);
        let mut vq = vec![[1.0, 0.0, 0.0]; pm.positions.len()];
        let mut flags = vec![0u8; pm.positions.len()];

        let n_filled = fill_holes_dp(&mut pm, &mut vq, &mut flags, &orig_bnd, &bvh, 24);
        assert_eq!(n_filled, 1);
        assert_eq!(pm.n_tris(), 0, "must fill with pure quads");
        assert_eq!(pm.n_quads(), 12, "10 outer + 2 filled = 12 quads");
        assert_eq!(defects(&pm), 0);
        // Only outer perimeter boundary edges remain (4+4+3+3 = 14).
        assert_eq!(pm.check().boundary_edges, 14);
    }

    #[test]
    fn valence_split_reduces_valence_6_vertex_to_max_5() {
        // 6-quad planar wheel around center vertex 0 (valence 6), surrounded by an outer ring so neighbors are interior.
        // Center 0 at (0,0); inner ring r=1 at angles 0,60,120,180,240,300 (6 verts: 1..=6) and mid-ring corners (7..=12),
        // plus one more outer ring (13..=24) so all 6 radial neighbors 1..=6 are interior valence-4 vertices!
        let mut pos = vec![[0.0, 0.0, 0.0]];
        let tau = std::f64::consts::TAU;
        // 1..=6: radial spoke vertices at r=1
        for k in 0..6 {
            let a = k as f64 * tau / 6.0;
            pos.push([a.cos(), a.sin(), 0.0]);
        }
        // 7..=12: diagonal corners at r=1.6, angle (k+0.5)*60 deg
        for k in 0..6 {
            let a = (k as f64 + 0.5) * tau / 6.0;
            pos.push([1.6 * a.cos(), 1.6 * a.sin(), 0.0]);
        }
        // 13..=18: outer spoke vertices at r=2.2, angle k*60 deg
        for k in 0..6 {
            let a = k as f64 * tau / 6.0;
            pos.push([2.2 * a.cos(), 2.2 * a.sin(), 0.0]);
        }
        // 19..=24: outer diagonal corners at r=2.8, angle (k+0.5)*60 deg
        for k in 0..6 {
            let a = (k as f64 + 0.5) * tau / 6.0;
            pos.push([2.8 * a.cos(), 2.8 * a.sin(), 0.0]);
        }
        let mut faces = Vec::new();
        for k in 0..6u32 {
            let kn = (k + 1) % 6;
            // Inner 6 quads meeting at 0: [0, 1+k, 7+k, 1+kn]
            faces.push(vec![0, 1 + k, 7 + k, 1 + kn]);
            // Outer 12 quads making 1..=6 interior (valence 4):
            // Wait: connect 1+k -> 13+k -> 19+k -> 7+k and 7+k -> 19+k -> 13+kn -> 1+kn!
            faces.push(vec![1 + k, 13 + k, 19 + k, 7 + k]);
            faces.push(vec![7 + k, 19 + k, 13 + kn, 1 + kn]);
        }
        let mut pm = PolyMesh { positions: pos, faces };
        let tm = pm.triangulate();
        let bvh = Bvh::from_mesh(&tm);
        let mut vq = vec![[1.0, 0.0, 0.0]; pm.positions.len()];
        let mut flags = vec![0u8; pm.positions.len()];

        let (_, splits) = clean_valence(&mut pm, &mut vq, &mut flags, &bvh, 8);
        assert_eq!(splits, 1, "valence-6 center must be split");
        assert_eq!(pm.n_tris(), 0);
        assert_eq!(defects(&pm), 0);
        let (hist, _) = crate::quad::valence_stats(&pm);
        let max_v = hist.keys().copied().max().unwrap_or(0);
        assert!(max_v <= 5, "all interior valences must be <= 5, got {hist:?}");
    }

    #[test]
    fn full_flow_pipeline_produces_pure_manifold_quads_on_sphere_and_grid() {
        for (label, m, scale) in [("grid", grid(30), 0.14), ("sphere", icosphere(1.0, 4), 0.28)] {
            let bvh = Bvh::from_mesh(&m);
            let n = vertex_normals(&m);
            let snap = vec![Snap::None; m.n_verts()];
            let fs = crate::FeatureSet::default();
            let (cf, _) = crate::field::cross_field(&m, &fs, None, &Default::default()).unwrap();
            let q = vertex_orientation(&m, &n, &cf.directions(), &snap);
            let pf = position_field(&m, &n, &q, &snap, scale, &PosParams::default());
            let mut fm = FlowMesh::from_posfield(&m, &pf, &snap);
            let fp = FlowParams::default();

            let st_a = solve_integer_flow(&mut fm, &fp);
            assert_eq!(st_a.charged_faces_after, 0, "{label}: {st_a:?}");
            let (_, long_left) = split_long_lattice_edges(&mut fm, fp.max_subdiv_steps);
            assert_eq!(long_left, 0, "{label}");
            let _st_b = eliminate_flips(&mut fm, fp.flip_fix_iters, fp.max_subdiv_steps);
            let _st_c = solve_positions_static_offsets(&mut fm, &bvh, fp.pos_anchor_weight);
            let (pm, _flags, est, _dst) = extract_pure_quads(&fm, &m, &bvh, &fp);

            let chk = pm.check();
            assert_eq!(defects(&pm), 0, "{label}: defects {chk:?} st_a={st_a:?} st_b={_st_b:?}");
            assert_eq!(chk.tris, 0, "{label}: expected 100% pure quads, got {chk:?} {est:?} st_a={st_a:?} st_b={_st_b:?} dst={_dst:?}");
            assert!(chk.quads >= 30, "{label}: too few quads {}", chk.quads);
            if label == "sphere" {
                assert_eq!(chk.boundary_edges, 0, "sphere must stay closed");
                assert_eq!(chk.euler, 2, "sphere must keep Euler=2");
                let (hist, _) = crate::quad::valence_stats(&pm);
                assert!(hist.keys().copied().max().unwrap_or(0) <= 5, "sphere valence {hist:?}");
            }
        }
    }

    /// A closed quad torus (`nu` x `nv` quads).
    fn quad_torus(nu: usize, nv: usize) -> PolyMesh {
        use std::f64::consts::PI;
        let mut positions = Vec::new();
        for i in 0..nu {
            let a = 2.0 * PI * i as f64 / nu as f64;
            for j in 0..nv {
                let b = 2.0 * PI * j as f64 / nv as f64;
                positions.push([(1.0 + 0.35 * b.cos()) * a.cos(), (1.0 + 0.35 * b.cos()) * a.sin(), 0.35 * b.sin()]);
            }
        }
        let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
        let faces = (0..nu).flat_map(|i| (0..nv).map(move |j| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])).collect();
        PolyMesh { positions, faces }
    }

    #[test]
    fn q3_close_holes_fallback_closes_long_holes_and_leaves_closed_meshes_alone() {
        let full = quad_torus(40, 16);
        let bvh = Bvh::from_mesh(&full.triangulate());
        let none = HashSet::new();
        // a closed mesh is not touched
        let mut same = full.clone();
        let (mut vq, mut fl) = (Vec::new(), Vec::new());
        assert_eq!(close_holes_fallback(&mut same, &mut vq, &mut fl, &none, &bvh), HoleFallback::default());
        assert_eq!(same.faces, full.faces);
        assert_eq!(same.positions, full.positions);
        // holes past the Stage D cap of 16 edges: a 5 x 5 block (20 edges), a 1 x 11 strip (24 edges), a 9 x 9 block
        // (36 edges)
        for (di, dj) in [(5usize, 5usize), (1, 11), (9, 9)] {
            let mut pm = full.clone();
            let gone: HashSet<usize> = (0..di).flat_map(|i| (0..dj).map(move |j| (10 + i) * 16 + (2 + j) % 16)).collect();
            pm.faces = pm.faces.iter().enumerate().filter(|(k, _)| !gone.contains(k)).map(|(_, f)| f.clone()).collect();
            let edges = 2 * (di + dj);
            assert_eq!(pm.check().boundary_edges, edges);
            // the Stage D fill with its default cap leaves it open (the tear)
            let mut stage_d = pm.clone();
            let (mut vq, mut fl) = (vec![[1.0, 0.0, 0.0]; pm.positions.len()], vec![0u8; pm.positions.len()]);
            fill_holes_dp(&mut stage_d, &mut vq, &mut fl, &none, &bvh, crate::quad::flow::DEFAULT_MAX_HOLE_EDGES);
            assert_eq!(stage_d.check().boundary_edges, edges, "{di}x{dj}: the default cap must not reach this hole");
            let (mut vq, mut fl) = (Vec::new(), Vec::new());
            let hf = close_holes_fallback(&mut pm, &mut vq, &mut fl, &none, &bvh);
            let c = pm.check();
            assert_eq!(c.boundary_edges, 0, "{di}x{dj}: {hf:?}");
            assert_eq!(defects(&pm), 0, "{di}x{dj}: {c:?}");
            assert_eq!(hf.closed(), 1, "{di}x{dj}: {hf:?}");
            assert_eq!(hf.left, 0);
            assert_eq!(hf.max_edges, edges);
            assert_eq!(vq.len(), pm.positions.len());
            assert_eq!(fl.len(), pm.positions.len());
        }
        // an odd hole (a quad split into two triangles, one dropped, plus a block next to it): closed, one triangle
        let mut pm = full.clone();
        let q = pm.faces[0].clone();
        pm.faces[0] = vec![q[0], q[2], q[3]];
        // the dropped half shares the edge q1-q2 with the removed block: one 19-edge hole
        pm.faces.push(vec![q[0], q[1], q[2]]);
        let gone: HashSet<usize> = (0..5).flat_map(|i| (0..4).map(move |j| (1 + i) * 16 + j)).collect();
        let n0 = pm.faces.len();
        pm.faces = pm.faces.iter().enumerate().filter(|(k, _)| !gone.contains(k) && *k != n0 - 1).map(|(_, f)| f.clone()).collect();
        let b = pm.check().boundary_edges;
        assert_eq!(b, 19, "one odd long hole expected");
        let (mut vq, mut fl) = (Vec::new(), Vec::new());
        let hf = close_holes_fallback(&mut pm, &mut vq, &mut fl, &none, &bvh);
        assert_eq!(pm.check().boundary_edges, 0, "{hf:?}");
        assert_eq!(defects(&pm), 0);
        // a hole on an original boundary is never closed
        let mut pm = full.clone();
        let fv = pm.faces.remove(0);
        let orig: HashSet<(u32, u32)> = (0..4).map(|k| ekey(fv[k], fv[(k + 1) % 4])).collect();
        let (mut vq, mut fl) = (Vec::new(), Vec::new());
        assert_eq!(close_holes_fallback(&mut pm, &mut vq, &mut fl, &orig, &bvh), HoleFallback::default());
        assert_eq!(pm.check().boundary_edges, 4);
    }
}
