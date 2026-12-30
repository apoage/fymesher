// SPDX-License-Identifier: GPL-3.0-or-later
//! Patch decomposition from the cut graph (features + traces): regions, their validity, repair traces, trace
//! selection, arcs and patch sides (QuadWild, Pietroni et al. 2021, §5 patch layout; the T-mesh arcs of Bi-MDF,
//! Heistermann et al. 2023, §3).
//!
//! A region is the set of faces reachable without crossing a cut. A valid patch is a topological disk whose boundary
//! sectors are 1 quarter turn (a corner) or 2 (a straight side, e.g. a T-junction) in field units, with 3..=6
//! corners (4 = a grid; 3, 5, 6 = the midpoint pattern around one interior singularity). Everything is measured in
//! the field; no shape is assumed.

#![allow(clippy::needless_range_loop)] // index-parallel geometry arrays
use crate::dynmesh::{DynMesh, Sector};
use crate::trace::{Seed, Tracer};
use fymesher_core::math::*;
use fymesher_core::mesh::ekey;
use std::collections::{HashMap, HashSet};
use std::f64::consts::FRAC_PI_2;

#[derive(Clone, Debug, Default)]
pub struct LayoutParams {
    pub repair_rounds: usize,
    /// Trace removal (QuadWild's trace selection): merge patches while they stay valid.
    pub select: bool,
    /// Max patch normal spread (degrees) a merge may create (a bound on map distortion).
    pub max_normal_spread_deg: f64,
    pub min_corners: usize,
    pub max_corners: usize,
    /// Invalid regions smaller than this (mesh area units; set from the quad edge: sliver_rel x s^2) may be absorbed
    /// into a neighbour by un-cutting one chain of their boundary (a trace piece, or a feature piece if no trace works).
    pub sliver_area: f64,
    /// Chord length (mesh units) for the straight-pass test of degree-2 curve vertices (`DynMesh::is_flat_pass`).
    pub flat_reach: f64,
    /// Per-chart safety for regions still invalid at the end (`force_invalid`).
    pub force: bool,
    /// Selection may also create regions the safety can force (disk, one loop, no pinch): a coarser layout.
    pub select_forceable: bool,
}

impl LayoutParams {
    pub fn new() -> Self {
        LayoutParams { repair_rounds: 6, select: true, max_normal_spread_deg: 100.0, min_corners: 3, max_corners: 6, sliver_area: 0.0, flat_reach: 0.0, force: true, select_forceable: false }
    }
}

/// A boundary loop vertex occurrence: vertex, incoming from, outgoing to, sector quarter turns (region side).
#[derive(Clone, Debug)]
pub struct LoopVert {
    pub v: u32,
    pub prev: u32,
    pub next: u32,
    pub quarters: i32,
}

#[derive(Clone, Debug, Default)]
pub struct RegionInfo {
    pub faces: Vec<u32>,
    pub loops: Vec<Vec<LoopVert>>,
    pub euler: i64,
    pub corners: usize,
    pub bad_vertices: usize,
    pub valid: bool,
    pub area: f64,
    pub normal_spread_deg: f64,
    /// Corner positions (indices into loops[0]) chosen by the per-chart safety for a region that was invalid.
    pub forced: Option<Vec<usize>>,
}

/// Corner wedges of a region: (face, vertex) corners joined across inner (non-cut) edges. Returns the corner ->
/// wedge map and each wedge's mesh vertex.
pub fn corner_wedges(m: &DynMesh, faces: &[u32], fset: &HashSet<u32>) -> (HashMap<(u32, u32), usize>, Vec<u32>) {
    let mut idx: HashMap<(u32, u32), usize> = HashMap::new();
    let mut corners: Vec<(u32, u32)> = Vec::with_capacity(3 * faces.len());
    for &f in faces {
        for v in m.tri[f as usize] {
            idx.insert((f, v), corners.len());
            corners.push((f, v));
        }
    }
    let mut parent: Vec<usize> = (0..corners.len()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for &f in faces {
        let t = m.tri[f as usize];
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if m.is_cut(a, b) {
                continue;
            }
            let Some(&g) = m.he.get(&(b, a)) else { continue };
            if !fset.contains(&g) {
                continue;
            }
            for v in [a, b] {
                let (x, y) = (find(&mut parent, idx[&(f, v)]), find(&mut parent, idx[&(g, v)]));
                if x != y {
                    parent[x.max(y)] = x.min(y);
                }
            }
        }
    }
    let mut wid: HashMap<usize, usize> = HashMap::new();
    let mut wv: Vec<u32> = Vec::new();
    let mut out: HashMap<(u32, u32), usize> = HashMap::with_capacity(corners.len());
    for (i, &c) in corners.iter().enumerate() {
        let r = find(&mut parent, i);
        let w = *wid.entry(r).or_insert_with(|| {
            wv.push(c.1);
            wv.len() - 1
        });
        out.insert(c, w);
    }
    (out, wv)
}

/// Union-find face labels across non-cut edges.
pub fn label_regions(m: &DynMesh) -> (Vec<usize>, usize) {
    let nf = m.tri.len();
    let mut parent: Vec<usize> = (0..nf).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for f in 0..nf {
        let t = m.tri[f];
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if m.is_cut(a, b) {
                continue;
            }
            if let Some(&g) = m.he.get(&(b, a)) {
                let (ra, rb) = (find(&mut parent, f), find(&mut parent, g as usize));
                if ra != rb {
                    parent[ra.max(rb)] = ra.min(rb);
                }
            }
        }
    }
    let mut lab = vec![usize::MAX; nf];
    let mut map: HashMap<usize, usize> = HashMap::new();
    for f in 0..nf {
        let r = find(&mut parent, f);
        let n = map.len();
        lab[f] = *map.entry(r).or_insert(n);
    }
    (lab, map.len())
}

/// Next boundary half-edge after (a -> b) with the region on the left.
fn next_boundary(m: &DynMesh, a: u32, b: u32) -> Option<(u32, u32)> {
    let mut f = *m.he.get(&(a, b))?;
    let [_, _, mut c] = m.rot(f, a);
    // half-edge b -> c in f
    let mut guard = 0;
    while !m.is_cut(b, c) {
        let g = *m.he.get(&(c, b))?;
        let [_, _, d] = m.rot(g, c); // g = (c, b, d)
        f = g;
        c = d;
        guard += 1;
        if guard > 10_000 {
            return None;
        }
    }
    let _ = f;
    Some((b, c))
}

/// Faces of the sector at `v` from the face holding v -> q, CCW, to the face holding p -> v.
fn region_sector(m: &DynMesh, v: u32, p: u32, q: u32) -> Option<Vec<u32>> {
    let start = *m.he.get(&(v, q))?;
    let end = *m.he.get(&(p, v))?;
    let mut out = vec![start];
    let mut cur = start;
    let mut guard = 0;
    while cur != end {
        let [_, _, b] = m.rot(cur, v);
        cur = *m.he.get(&(v, b))?;
        out.push(cur);
        guard += 1;
        if guard > 1000 {
            return None;
        }
    }
    Some(out)
}

/// Analyse one region (its faces).
pub fn analyse(m: &DynMesh, faces: &[u32], lp: &LayoutParams) -> RegionInfo {
    let fset: HashSet<u32> = faces.iter().copied().collect();
    let mut verts: HashSet<u32> = HashSet::new();
    let mut edges: HashSet<(u32, u32)> = HashSet::new();
    let mut bhe: Vec<(u32, u32)> = Vec::new();
    let mut area = 0.0;
    let mut nsum = [0.0; 3];
    for &f in faces {
        let t = m.tri[f as usize];
        let (pa, pb, pc) = (m.pos[t[0] as usize], m.pos[t[1] as usize], m.pos[t[2] as usize]);
        let an = cross(sub(pb, pa), sub(pc, pa));
        area += 0.5 * norm(an);
        nsum = add(nsum, scale(an, 0.5));
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            verts.insert(a);
            edges.insert(ekey(a, b));
            let twin_in = m.he.get(&(b, a)).map(|g| fset.contains(g)).unwrap_or(false);
            if m.is_cut(a, b) || !twin_in {
                bhe.push((a, b));
            }
        }
    }
    // Euler characteristic of the region cut open along its inner cuts: wedges - (inner edges + boundary
    // half-edges) + faces (a cut with the region on both sides is two boundary edges, its vertices one per wedge)
    let (_, wv) = corner_wedges(m, faces, &fset);
    let inner_edges = edges.len() as i64 - bhe.iter().map(|&(a, b)| ekey(a, b)).collect::<HashSet<_>>().len() as i64;
    let euler = wv.len() as i64 - (inner_edges + bhe.len() as i64) + faces.len() as i64;
    let _ = &verts;
    // loops
    let mut used: HashSet<(u32, u32)> = HashSet::new();
    let mut loops: Vec<Vec<LoopVert>> = Vec::new();
    let mut corners = 0;
    let mut bad = 0;
    let mut broken = false;
    bhe.sort_unstable();
    for &h0 in &bhe {
        if used.contains(&h0) {
            continue;
        }
        let mut lp_he = vec![h0];
        used.insert(h0);
        let mut cur = h0;
        loop {
            match next_boundary(m, cur.0, cur.1) {
                Some(nx) if nx == h0 => break,
                Some(nx) => {
                    if !used.insert(nx) || lp_he.len() > bhe.len() {
                        broken = true;
                        break;
                    }
                    lp_he.push(nx);
                    cur = nx;
                }
                None => {
                    broken = true;
                    break;
                }
            }
        }
        let n = lp_he.len();
        let mut lv = Vec::with_capacity(n);
        for i in 0..n {
            let (p, v) = lp_he[i];
            let q = lp_he[(i + 1) % n].1;
            let quarters = if p != q && m.is_flat_pass(v, lp.flat_reach) {
                2
            } else {
                match region_sector(m, v, p, q) {
                    Some(fs) => Sector::new(m, v, &fs).quarters(),
                    None => -1,
                }
            };
            if quarters == 1 {
                corners += 1;
            } else if quarters != 2 {
                bad += 1;
            }
            lv.push(LoopVert { v, prev: p, next: q, quarters });
        }
        loops.push(lv);
    }
    // normal spread: max angle between a face normal and the area-weighted mean normal
    let nm = normalize(nsum);
    let mut spread: f64 = 0.0;
    if norm(nsum) > 1e-12 * area.max(1e-30) {
        for &f in faces {
            let c = dot(m.nrm[f as usize], nm).clamp(-1.0, 1.0).acos().to_degrees();
            spread = spread.max(c);
        }
    } else {
        spread = 180.0;
    }
    let valid = !broken
        && loops.len() == 1
        && euler == 1
        && bad == 0
        && corners >= lp.min_corners
        && corners <= lp.max_corners;
    RegionInfo { faces: faces.to_vec(), loops, euler, corners, bad_vertices: bad, valid, area, normal_spread_deg: spread, forced: None }
}

pub fn regions(m: &DynMesh, lp: &LayoutParams) -> (Vec<usize>, Vec<RegionInfo>) {
    let (lab, n) = label_regions(m);
    let mut faces: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (f, &r) in lab.iter().enumerate() {
        faces[r].push(f as u32);
    }
    let infos = faces.iter().map(|fs| analyse(m, fs, lp)).collect();
    (lab, infos)
}

/// Seeds that repair an invalid region: concave / over-full sectors get their sector seeds; a region that is not a
/// disk or has too many / too few corners gets one trace straight into it from the middle of its longest side.
fn repair_seeds(m: &DynMesh, info: &RegionInfo, lp: &LayoutParams) -> Vec<Seed> {
    let mut out = Vec::new();
    for lv in info.loops.iter().flatten() {
        if lv.quarters >= 3 {
            if let Some(fs) = region_sector(m, lv.v, lv.prev, lv.next) {
                let s = Sector::new(m, lv.v, &fs);
                let base = s.base();
                let mut k = 2;
                while k < lv.quarters {
                    if let Some((f, d)) = s.direction_at(m, base + k as f64 * FRAC_PI_2) {
                        out.push(Seed { v: lv.v, f, d });
                    }
                    k += 2;
                }
            }
        }
    }
    if !out.is_empty() {
        return out;
    }
    let needs_cut = info.loops.len() != 1 || info.euler != 1 || info.corners > lp.max_corners || info.corners < lp.min_corners;
    if !needs_cut {
        return out;
    }
    // the flat loop vertex farthest (along the loop) from any corner, on the longest loop
    let Some(lpv) = info.loops.iter().max_by_key(|l| l.len()) else { return out };
    let n = lpv.len();
    let mut dist_c = vec![usize::MAX; n];
    for (i, lv) in lpv.iter().enumerate() {
        if lv.quarters != 2 {
            dist_c[i] = 0;
        }
    }
    for _ in 0..2 {
        for i in 0..2 * n {
            let a = i % n;
            let b = (i + 1) % n;
            if dist_c[a] != usize::MAX {
                dist_c[b] = dist_c[b].min(dist_c[a] + 1);
            }
        }
        for i in (0..2 * n).rev() {
            let a = (i + 1) % n;
            let b = i % n;
            if dist_c[a] != usize::MAX {
                dist_c[b] = dist_c[b].min(dist_c[a] + 1);
            }
        }
    }
    let pick = (0..n).filter(|&i| lpv[i].quarters == 2).max_by_key(|&i| (dist_c[i], std::cmp::Reverse(lpv[i].v)));
    if let Some(i) = pick {
        let lv = &lpv[i];
        if let Some(fs) = region_sector(m, lv.v, lv.prev, lv.next) {
            let s = Sector::new(m, lv.v, &fs);
            if let Some((f, d)) = s.direction_at(m, s.base() + FRAC_PI_2) {
                out.push(Seed { v: lv.v, f, d });
            }
        }
    }
    out
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct LayoutStats {
    pub seeds_initial: usize,
    pub singularities_emitting: usize,
    pub traces_initial: usize,
    pub dangling_removed: usize,
    pub repair_rounds: usize,
    pub repair_traces: usize,
    pub sliver_retractions: usize,
    pub slivers_absorbed: usize,
    pub traces_removed_by_selection: usize,
    pub patches: usize,
    pub patches_by_corners: [usize; 7],
    pub invalid_patches: usize,
    pub invalid_faces_share: f64,
    /// Per-chart safety: invalid regions cut to disks and given forced corners.
    pub forced_patches: usize,
    pub forced_area_share: f64,
    pub forced_cuts: usize,
    pub slit_edges_removed: usize,
}

/// Build the patch layout: initial traces, dangling removal, repair rounds, selection.
pub fn build(m: &mut DynMesh, tr: &mut Tracer, lp: &LayoutParams) -> (Vec<usize>, Vec<RegionInfo>, LayoutStats) {
    let mut st = LayoutStats::default();
    let t0 = std::time::Instant::now();
    let dbg = std::env::var("FYM_RB_DEBUG").is_ok();
    let (seeds, emitting) = crate::trace::initial_seeds(m, tr.p.cluster_r, lp.flat_reach);
    st.seeds_initial = seeds.len();
    st.singularities_emitting = emitting;
    tr.grow(m, &seeds, false);
    st.traces_initial = tr.traces.len();
    kill_dangling(m, tr, &mut st);
    let (mut lab, mut infos) = regions(m, lp);
    if dbg {
        eprintln!("fymesher-quadwild t {:.1}s traced + regions ({} faces)", t0.elapsed().as_secs_f64(), m.tri.len());
    }
    for round in 0..=lp.repair_rounds {
        let mut fixed = fix_slivers(m, tr, lp, &infos);
        st.sliver_retractions += fixed;
        if fixed > 0 {
            let r = regions(m, lp);
            lab = r.0;
            infos = r.1;
        }
        let ab = absorb_slivers(m, tr, lp, &infos);
        st.slivers_absorbed += ab;
        fixed += ab;
        if fixed > 0 {
            let r = regions(m, lp);
            lab = r.0;
            infos = r.1;
        }
        if std::env::var("FYM_RB_DEBUG").is_ok() {
            eprintln!("fymesher-quadwild round {round}: regions {} invalid {} (retract+absorb {fixed})", infos.len(), infos.iter().filter(|i| !i.valid).count());
        }
        if dbg {
            eprintln!("fymesher-quadwild t {:.1}s round {round} slivers done", t0.elapsed().as_secs_f64());
        }
        if lp.select {
            let (l2, i2, removed) = select(m, tr, lp, lab, infos);
            lab = l2;
            infos = i2;
            st.traces_removed_by_selection += removed;
        }
        if dbg {
            eprintln!("fymesher-quadwild t {:.1}s round {round} selection done", t0.elapsed().as_secs_f64());
        }
        if round == lp.repair_rounds || infos.iter().all(|i| i.valid) {
            break;
        }
        let mut seeds = Vec::new();
        for info in infos.iter().filter(|i| !i.valid) {
            seeds.extend(repair_seeds(m, info, lp));
        }
        if seeds.is_empty() {
            break;
        }
        st.repair_rounds = round + 1;
        let ids = tr.grow(m, &seeds, true);
        st.repair_traces += ids.len();
        kill_dangling(m, tr, &mut st);
        let r = regions(m, lp);
        lab = r.0;
        infos = r.1;
    }
    if lp.force {
        let r = force_invalid(m, tr, lp, &infos, &mut st);
        lab = r.0;
        infos = r.1;
    }
    if let Ok(dir) = std::env::var("FYM_RB_DUMP") {
        dump(m, tr, &infos, std::path::Path::new(&dir));
    }
    if std::env::var("FYM_RB_DEBUG").is_ok() {
        let mut hist: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for i in infos.iter().filter(|i| !i.valid) {
            let q: Vec<i32> = i.loops.iter().flatten().filter(|l| l.quarters != 2).map(|l| l.quarters).collect();
            *hist.entry(format!("loops {} euler {} corners {} bad {} faces<=4 {} q {:?}", i.loops.len(), i.euler, i.corners, i.bad_vertices, i.faces.len() <= 4, q)).or_insert(0) += 1;
        }
        for (k, v) in hist {
            eprintln!("fymesher-quadwild invalid: {v} x {k}");
        }
        for i in infos.iter().filter(|i| !i.valid).take(4) {
            let d: Vec<String> = i.loops[0].iter().map(|l| {
                let o = m.cut.get(&ekey(l.v, l.next)).copied().unwrap_or(usize::MAX - 7);
                let (st, en, ln) = if o < tr.traces.len() { let t = &tr.traces[o]; (t.verts[0], *t.verts.last().unwrap(), t.verts.len()) } else { (0, 0, 0) };
                format!("v{} q{} -> owner {} (start {} end {} len {})", l.v, l.quarters, o, st, en, ln)
            }).collect();
            eprintln!("  region faces {}: {}", i.faces.len(), d.join(" | "));
        }
    }
    st.patches = infos.len();
    let total_area: f64 = infos.iter().map(|i| i.area).sum();
    for i in &infos {
        if i.valid {
            st.patches_by_corners[i.corners.min(6)] += 1;
        } else {
            st.invalid_patches += 1;
            st.invalid_faces_share += i.area / total_area.max(1e-30);
        }
    }
    (lab, infos, st)
}

fn kill_dangling(m: &mut DynMesh, tr: &mut Tracer, st: &mut LayoutStats) {
    // a trace that ran out of length, or ends on a vertex no other cut reaches, is removed (cascading)
    loop {
        let mut changed = false;
        for id in 0..tr.traces.len() {
            if !tr.traces[id].alive {
                continue;
            }
            let vs = &tr.traces[id].verts;
            let dangling = !tr.traces[id].closed || vs.len() < 2 || {
                let e = *vs.last().unwrap();
                let s = vs[0];
                // the end must touch another cut edge (degree >= 2 counting this trace's last edge)
                m.cut_deg[e as usize] < 2 || m.cut_deg[s as usize] < 2 && m.index4(s) == 0
            };
            if dangling {
                tr.kill(m, id);
                st.dangling_removed += 1;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Invalid regions (cusps where a trace met a cut at a shallow angle, slivers between close traces): retract the
/// first or last edge of a trace on their boundary when that makes every region it touches valid. Returns the number
/// of retractions.
fn fix_slivers(m: &mut DynMesh, tr: &mut Tracer, lp: &LayoutParams, infos: &[RegionInfo]) -> usize {
    let mut done = 0;
    let mut order: Vec<usize> = (0..infos.len()).filter(|&r| !infos[r].valid).collect();
    order.sort_by(|&a, &b| infos[a].area.partial_cmp(&infos[b].area).unwrap().then(a.cmp(&b)));
    let mut touched: HashSet<u32> = HashSet::new();
    for r in order {
        let info = &infos[r];
        if info.faces.iter().any(|f| touched.contains(f)) {
            continue;
        }
        let mut cands: Vec<(usize, bool)> = Vec::new();
        for lv in info.loops.iter().flatten() {
            let Some(&o) = m.cut.get(&ekey(lv.v, lv.next)) else { continue };
            if o >= tr.traces.len() || !tr.traces[o].alive {
                continue;
            }
            let vs = &tr.traces[o].verts;
            let n = vs.len();
            if n < 2 {
                continue;
            }
            let e = ekey(lv.v, lv.next);
            if ekey(vs[n - 2], vs[n - 1]) == e {
                cands.push((o, false));
            }
            if ekey(vs[0], vs[1]) == e {
                cands.push((o, true));
            }
        }
        cands.sort_unstable();
        cands.dedup();
        for (o, at_start) in cands {
            let vs = tr.traces[o].verts.clone();
            let n = vs.len();
            let (a, b) = if at_start { (vs[0], vs[1]) } else { (vs[n - 2], vs[n - 1]) };
            // faces on both sides of the edge, and their regions' faces
            let mut faces: Vec<u32> = info.faces.clone();
            for (x, y) in [(a, b), (b, a)] {
                if let Some(&f) = m.he.get(&(x, y)) {
                    if !info.faces.contains(&f) {
                        // the neighbour region: flood from f over non-cut edges (before the change)
                        faces.extend(flood(m, f));
                    }
                }
            }
            faces.sort_unstable();
            faces.dedup();
            m.clear_cut(a, b);
            let comps = components(m, &faces);
            let ok = comps.iter().all(|c| analyse(m, c, lp).valid);
            if ok {
                let t = &mut tr.traces[o];
                if at_start {
                    t.verts.remove(0);
                } else {
                    t.verts.pop();
                }
                if t.verts.len() < 2 {
                    t.alive = false;
                }
                touched.extend(faces.iter().copied());
                done += 1;
                break;
            } else {
                m.set_cut(a, b, o);
            }
        }
    }
    done
}

/// Tiny invalid regions (lenses / slivers between two curves closer than the mesh can separate): un-cut one maximal
/// same-owner chain of their boundary so the region joins its neighbour. Trace chains are tried first (the trace is
/// split in two), feature chains after (the feature is dropped there: two feature lines closer than a fraction of a
/// quad cannot both carry quad edges). A change is kept when the touched regions have fewer invalid ones than before.
fn absorb_slivers(m: &mut DynMesh, tr: &mut Tracer, lp: &LayoutParams, infos: &[RegionInfo]) -> usize {
    if lp.sliver_area <= 0.0 {
        return 0;
    }
    let mut done = 0;
    // tiny invalid regions, and invalid regions of any size with a cusp (two curves meeting tangentially)
    let mut order: Vec<usize> = (0..infos.len())
        .filter(|&r| !infos[r].valid && (infos[r].area < lp.sliver_area || infos[r].loops.iter().flatten().any(|l| l.quarters <= 0)))
        .collect();
    order.sort_by(|&a, &b| infos[a].area.partial_cmp(&infos[b].area).unwrap().then(a.cmp(&b)));
    let mut touched: HashSet<u32> = HashSet::new();
    for r in order {
        let info = &infos[r];
        if info.loops.len() != 1 || info.faces.iter().any(|f| touched.contains(f)) {
            continue;
        }
        let lpv = &info.loops[0];
        let n = lpv.len();
        let owner = |i: usize| -> usize { m.cut.get(&ekey(lpv[i].v, lpv[i].next)).copied().unwrap_or(usize::MAX - 7) };
        // maximal runs of equal owner (rotate so a run starts at 0)
        let start = (0..n).find(|&i| owner(i) != owner((i + n - 1) % n)).unwrap_or(0);
        let mut runs: Vec<(usize, Vec<usize>)> = Vec::new(); // (owner, loop edge indices)
        for j in 0..n {
            let i = (start + j) % n;
            let o = owner(i);
            if runs.last().map(|x| x.0 != o).unwrap_or(true) {
                runs.push((o, Vec::new()));
            }
            runs.last_mut().unwrap().1.push(i);
        }
        if runs.len() < 2 {
            continue;
        }
        let len_of = |ix: &[usize]| -> f64 { ix.iter().map(|&i| dist(m.pos[lpv[i].v as usize], m.pos[lpv[i].next as usize])).sum() };
        let mut cands: Vec<(bool, f64, usize)> = runs.iter().enumerate().map(|(k, (o, ix))| (crate::trace::is_feature_owner(*o) || *o >= tr.traces.len(), len_of(ix), k)).collect();
        cands.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.partial_cmp(&b.1).unwrap()).then(a.2.cmp(&b.2)));
        for (_, _, k) in cands {
            let (o, ix) = (runs[k].0, runs[k].1.clone());
            if o == crate::dynmesh::BORDER {
                continue;
            }
            let edges: Vec<(u32, u32)> = ix.iter().map(|&i| (lpv[i].v, lpv[i].next)).collect();
            let mut faces: Vec<u32> = info.faces.clone();
            for &(a, b) in &edges {
                if let Some(&f) = m.he.get(&(b, a)) {
                    if !info.faces.contains(&f) {
                        faces.extend(flood(m, f));
                    }
                }
            }
            faces.sort_unstable();
            faces.dedup();
            let before = components(m, &faces).iter().filter(|c| !analyse(m, c, lp).valid).count();
            for &(a, b) in &edges {
                m.clear_cut(a, b);
            }
            let after = components(m, &faces).iter().filter(|c| !analyse(m, c, lp).valid).count();
            if after < before {
                if o < tr.traces.len() {
                    split_trace(m, tr, o);
                }
                touched.extend(faces.iter().copied());
                done += 1;
                break;
            }
            for &(a, b) in &edges {
                m.set_cut(a, b, o);
            }
        }
    }
    done
}

/// After some of a trace's edges were un-cut: keep its still-cut pieces as separate traces (the first keeps the id).
fn split_trace(m: &mut DynMesh, tr: &mut Tracer, id: usize) {
    let vs = tr.traces[id].verts.clone();
    let mut pieces: Vec<Vec<u32>> = Vec::new();
    let mut cur: Vec<u32> = vec![vs[0]];
    for w in vs.windows(2) {
        if m.cut.get(&ekey(w[0], w[1])) == Some(&id) {
            cur.push(w[1]);
        } else {
            if cur.len() >= 2 {
                pieces.push(std::mem::take(&mut cur));
            }
            cur = vec![w[1]];
        }
    }
    if cur.len() >= 2 {
        pieces.push(cur);
    }
    if pieces.is_empty() {
        tr.traces[id].alive = false;
        tr.traces[id].verts.truncate(1);
        return;
    }
    let repair = tr.traces[id].repair;
    tr.traces[id].verts = pieces[0].clone();
    for p in pieces.into_iter().skip(1) {
        let nid = tr.traces.len();
        for w in p.windows(2) {
            m.cut.insert(ekey(w[0], w[1]), nid);
        }
        tr.traces.push(crate::trace::Trace { id: nid, verts: p, alive: true, closed: true, length: 0.0, repair });
    }
}

pub const FORCED: usize = usize::MAX - 2;

/// A region the per-chart safety can give forced corners: one loop, a disk, no vertex twice on the loop.
fn forceable(i: &RegionInfo) -> bool {
    if i.loops.len() != 1 || i.euler != 1 || i.loops[0].len() < 3 {
        return false;
    }
    let mut seen = HashSet::new();
    i.loops[0].iter().all(|l| seen.insert(l.v))
}

/// Per-chart safety for regions still invalid after repair and selection: slits (non-feature cuts with the region on
/// both sides) are removed, extra boundary loops are joined to the first by shortest paths inside the region, and a
/// resulting disk gets 4 forced corners (the strongest turns in field units, then the most spread-out points), so it
/// quantises and fills like any 4-sided patch. Regions that still are not disks stay invalid (whole-LOD fallback).
fn force_invalid(m: &mut DynMesh, tr: &mut Tracer, lp: &LayoutParams, infos: &[RegionInfo], st: &mut LayoutStats) -> (Vec<usize>, Vec<RegionInfo>) {
    // 1) slits
    for info in infos.iter().filter(|i| !i.valid) {
        let fset: HashSet<u32> = info.faces.iter().copied().collect();
        for lv in info.loops.iter().flatten() {
            let (a, b) = (lv.v, lv.next);
            let Some(&o) = m.cut.get(&ekey(a, b)) else { continue };
            if crate::trace::is_feature_owner(o) {
                continue;
            }
            let other = m.he.get(&(b, a)).map(|g| fset.contains(g)).unwrap_or(false);
            if other {
                m.clear_cut(a, b);
                st.slit_edges_removed += 1;
                if o < tr.traces.len() {
                    split_trace(m, tr, o);
                }
            }
        }
    }
    let (_, infos1) = regions(m, lp);
    // 1b) feature slits (a feature line ending inside the region): extend the tip to the region's boundary
    for info in infos1.iter().filter(|i| !i.valid) {
        let fset: HashSet<u32> = info.faces.iter().copied().collect();
        let tips: Vec<LoopVert> = info.loops.iter().flatten().filter(|l| l.prev == l.next && m.cut_deg[l.v as usize] == 1).cloned().collect();
        {
            for lv in tips.iter() {
                // the slit chain back to its junction
                let mut chain: HashSet<u32> = HashSet::new();
                chain.insert(lv.v);
                let (mut prev, mut cur) = (lv.v, lv.next);
                chain.insert(cur);
                let mut guard = 0;
                while m.cut_deg[cur as usize] == 2 && guard < 100_000 {
                    let nb = m.cut_neighbours(cur);
                    let Some(&nx) = nb.iter().find(|&&w| w != prev) else { break };
                    prev = cur;
                    cur = nx;
                    chain.insert(cur);
                    guard += 1;
                }
                let targets: HashSet<u32> = info.loops.iter().flatten().map(|l| l.v).filter(|v| !chain.contains(v)).collect();
                if let Some(path) = region_path(m, &fset, &[lv.v], &targets) {
                    for w in path.windows(2) {
                        m.set_cut(w[0], w[1], FORCED);
                    }
                    st.forced_cuts += 1;
                }
            }
        }
    }
    let (_, mut infos2) = regions(m, lp);
    // 2) join extra loops
    for info in infos2.iter().filter(|i| !i.valid && i.loops.len() > 1) {
        let fset: HashSet<u32> = info.faces.iter().copied().collect();
        let first: HashSet<u32> = info.loops[0].iter().map(|l| l.v).collect();
        for lpk in &info.loops[1..] {
            let starts: Vec<u32> = lpk.iter().map(|l| l.v).collect();
            if let Some(path) = region_path(m, &fset, &starts, &first) {
                for w in path.windows(2) {
                    m.set_cut(w[0], w[1], FORCED);
                }
                st.forced_cuts += 1;
            }
        }
    }
    let (lab, mut infos3) = regions(m, lp);
    let total: f64 = infos3.iter().map(|i| i.area).sum();
    for info in infos3.iter_mut().filter(|i| !i.valid) {
        if info.loops.len() != 1 || info.euler != 1 {
            continue;
        }
        let lpv = &info.loops[0];
        let n = lpv.len();
        // a vertex twice on the loop (pinch) cannot be parameterised
        let mut seen = HashSet::new();
        if !lpv.iter().all(|l| seen.insert(l.v)) || n < 3 {
            continue;
        }
        let fc = if n == 3 { Some(vec![0, 1, 2]) } else { pick_corners(m, lpv) };
        if let Some(c) = fc {
            info.forced = Some(c);
            info.valid = true;
            st.forced_patches += 1;
            st.forced_area_share += info.area / total.max(1e-30);
        }
    }
    infos2.clear();
    (lab, infos3)
}

/// Shortest path inside a region (its faces' vertices, not crossing cuts) from any of `starts` to any of `targets`.
fn region_path(m: &DynMesh, fset: &HashSet<u32>, starts: &[u32], targets: &HashSet<u32>) -> Option<Vec<u32>> {
    let mut best: HashMap<u32, (f64, u32)> = HashMap::new();
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, u32)>> = std::collections::BinaryHeap::new();
    for &s in starts {
        best.insert(s, (0.0, s));
        heap.push(std::cmp::Reverse((0, s)));
    }
    let start_set: HashSet<u32> = starts.iter().copied().collect();
    while let Some(std::cmp::Reverse((dk, v))) = heap.pop() {
        let dv = f64::from_bits(dk);
        if dv > best[&v].0 {
            continue;
        }
        if targets.contains(&v) {
            let mut path = vec![v];
            let mut cur = v;
            while best[&cur].1 != cur {
                cur = best[&cur].1;
                path.push(cur);
            }
            path.reverse();
            return Some(path);
        }
        if !start_set.contains(&v) && m.cut_deg[v as usize] > 0 {
            continue;
        }
        for &f in &m.vf[v as usize] {
            if !fset.contains(&f) {
                continue;
            }
            for w in m.tri[f as usize] {
                if w == v || m.is_cut(v, w) || start_set.contains(&w) {
                    continue;
                }
                let nd = dv + dist(m.pos[v as usize], m.pos[w as usize]);
                if best.get(&w).map(|x| nd < x.0).unwrap_or(true) {
                    best.insert(w, (nd, v));
                    heap.push(std::cmp::Reverse((nd.to_bits(), w)));
                }
            }
        }
    }
    None
}

/// Four corners on a loop: strongest turn first (2 - quarters, then the geometric turn), each new corner at least a
/// quarter of the loop length (arc length) away from the chosen ones where possible; filled up with the points
/// farthest (along the loop) from the chosen corners.
fn pick_corners(m: &DynMesh, lpv: &[LoopVert]) -> Option<Vec<usize>> {
    let n = lpv.len();
    let mut cum = vec![0.0; n + 1];
    for i in 0..n {
        cum[i + 1] = cum[i] + dist(m.pos[lpv[i].v as usize], m.pos[lpv[i].next as usize]);
    }
    let total = cum[n].max(1e-30);
    let loop_d = |i: usize, j: usize| -> f64 {
        let d = (cum[i] - cum[j]).abs();
        d.min(total - d)
    };
    let turn = |i: usize| -> f64 {
        let l = &lpv[i];
        let pv = m.pos[l.v as usize];
        let (a, b) = (normalize(sub(pv, m.pos[l.prev as usize])), normalize(sub(m.pos[l.next as usize], pv)));
        dot(a, b).clamp(-1.0, 1.0).acos()
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let sa = 2 - lpv[a].quarters.clamp(0, 4);
        let sb = 2 - lpv[b].quarters.clamp(0, 4);
        sb.cmp(&sa).then(turn(b).total_cmp(&turn(a))).then(a.cmp(&b))
    });
    let mut chosen: Vec<usize> = Vec::new();
    for &i in &order {
        if chosen.len() == 4 || 2 - lpv[i].quarters.clamp(0, 4) <= 0 {
            break;
        }
        if chosen.iter().all(|&c| loop_d(i, c) >= 0.15 * total) {
            chosen.push(i);
        }
    }
    while chosen.len() < 4 {
        let far = (0..n).filter(|i| !chosen.contains(i)).max_by(|&a, &b| {
            let da = chosen.iter().map(|&c| loop_d(a, c)).fold(f64::INFINITY, f64::min);
            let db = chosen.iter().map(|&c| loop_d(b, c)).fold(f64::INFINITY, f64::min);
            da.total_cmp(&db).then(b.cmp(&a))
        })?;
        chosen.push(far);
    }
    chosen.sort_unstable();
    Some(chosen)
}

/// Faces reachable from f without crossing a cut.
fn flood(m: &DynMesh, f0: u32) -> Vec<u32> {
    let mut seen: HashSet<u32> = HashSet::new();
    seen.insert(f0);
    let mut out = vec![f0];
    let mut i = 0;
    while i < out.len() {
        let f = out[i];
        i += 1;
        let t = m.tri[f as usize];
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if m.is_cut(a, b) {
                continue;
            }
            if let Some(&g) = m.he.get(&(b, a)) {
                if seen.insert(g) {
                    out.push(g);
                }
            }
        }
    }
    out
}

/// Faces on both sides of a trace's edges.
fn trace_side_faces(m: &DynMesh, verts: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for w in verts.windows(2) {
        for (a, b) in [(w[0], w[1]), (w[1], w[0])] {
            if let Some(&f) = m.he.get(&(a, b)) {
                out.push(f);
            }
        }
    }
    out
}

/// QuadWild-style trace selection: remove traces (smallest adjacent patch first) while every patch they touch stays
/// valid after the merge. Returns the new labels, infos and the number removed.
fn select(m: &mut DynMesh, tr: &mut Tracer, lp: &LayoutParams, mut lab: Vec<usize>, mut infos: Vec<RegionInfo>) -> (Vec<usize>, Vec<RegionInfo>, usize) {
    let mut removed = 0;
    let mut tried: HashSet<Vec<usize>> = HashSet::new();
    // a group that failed with the same neighbouring patches (key: smallest face, face count) fails again: skip it
    let mut failed: HashMap<Vec<usize>, Vec<(u32, usize)>> = HashMap::new();
    let region_key = |infos: &[RegionInfo], r: usize| -> (u32, usize) { (infos[r].faces.first().copied().unwrap_or(0), infos[r].faces.len()) };
    loop {
        // candidate groups: each alive trace alone, then with the traces from the same start vertex and the traces
        // that start or end on their inner vertices (a separatrix fan and what hangs on it)
        let alive: Vec<usize> = tr.traces.iter().filter(|t| t.alive).map(|t| t.id).collect();
        let mut by_start: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut by_end_vertex: HashMap<u32, Vec<usize>> = HashMap::new();
        for &id in &alive {
            let vs = &tr.traces[id].verts;
            by_start.entry(vs[0]).or_default().push(id);
            by_end_vertex.entry(vs[0]).or_default().push(id);
            by_end_vertex.entry(*vs.last().unwrap()).or_default().push(id);
        }
        let mut cand: Vec<(f64, Vec<usize>)> = Vec::new();
        for &id in &alive {
            let sides: HashSet<usize> = trace_side_faces(m, &tr.traces[id].verts).iter().map(|&f| lab[f as usize]).collect();
            let a = sides.iter().map(|&r| infos[r].area).fold(f64::INFINITY, f64::min);
            cand.push((a, vec![id]));
            let mut g: Vec<usize> = by_start.get(&tr.traces[id].verts[0]).cloned().unwrap_or_default();
            let inner: Vec<u32> = g.iter().flat_map(|&t| {
                let vs = &tr.traces[t].verts;
                vs[1..vs.len() - 1].to_vec()
            }).collect();
            for v in inner {
                if let Some(l) = by_end_vertex.get(&v) {
                    g.extend(l.iter().copied());
                }
            }
            g.sort_unstable();
            g.dedup();
            if g.len() > 1 {
                cand.push((a * 1.0001, g));
            }
        }
        cand.retain(|c| !tried.contains(&c.1));
        if cand.is_empty() {
            break;
        }
        cand.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap().then(x.1.len().cmp(&y.1.len())).then(x.1.cmp(&y.1)));
        let mut did = false;
        for (_, grp) in &cand {
            tried.insert(grp.clone());
            let mut sides: HashSet<usize> = HashSet::new();
            for &id in grp {
                for f in trace_side_faces(m, &tr.traces[id].verts) {
                    sides.insert(lab[f as usize]);
                }
            }
            let mut keys: Vec<(u32, usize)> = sides.iter().map(|&r| region_key(&infos, r)).collect();
            keys.sort_unstable();
            if failed.get(grp) == Some(&keys) {
                continue;
            }
            let mut faces: Vec<u32> = sides.iter().flat_map(|&r| infos[r].faces.iter().copied()).collect();
            faces.sort_unstable();
            for &id in grp {
                tr.kill(m, id);
            }
            let comps = components(m, &faces);
            let new_infos: Vec<RegionInfo> = comps.iter().map(|c| analyse(m, c, lp)).collect();
            let ok = new_infos.iter().all(|i| (i.valid || lp.select_forceable && forceable(i)) && i.normal_spread_deg <= lp.max_normal_spread_deg);
            if ok {
                removed += grp.len();
                did = true;
                let r = regions(m, lp);
                lab = r.0;
                infos = r.1;
                tried.clear();
                break;
            } else {
                for &id in grp.iter().rev() {
                    tr.revive(m, id);
                }
                failed.insert(grp.clone(), keys);
            }
        }
        if !did {
            break;
        }
    }
    (lab, infos, removed)
}

/// Connected components of a face set across non-cut edges.
fn components(m: &DynMesh, faces: &[u32]) -> Vec<Vec<u32>> {
    let fset: HashSet<u32> = faces.iter().copied().collect();
    let mut seen: HashSet<u32> = HashSet::new();
    let mut out = Vec::new();
    for &f0 in faces {
        if seen.contains(&f0) {
            continue;
        }
        let mut comp = vec![f0];
        seen.insert(f0);
        let mut i = 0;
        while i < comp.len() {
            let f = comp[i];
            i += 1;
            let t = m.tri[f as usize];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if m.is_cut(a, b) {
                    continue;
                }
                if let Some(&g) = m.he.get(&(b, a)) {
                    if fset.contains(&g) && seen.insert(g) {
                        comp.push(g);
                    }
                }
            }
        }
        comp.sort_unstable();
        out.push(comp);
    }
    out
}

/// A chain of cut edges between two nodes.
#[derive(Clone, Debug)]
pub struct Arc {
    pub verts: Vec<u32>,
    pub length: f64,
    pub feature: bool,
}

/// One side of a patch: arcs in loop order (arc id, traversed forward).
#[derive(Clone, Debug, Default)]
pub struct Side {
    pub arcs: Vec<(usize, bool)>,
}

#[derive(Clone, Debug)]
pub struct Patch {
    pub region: usize,
    pub faces: Vec<u32>,
    /// Corner vertices in CCW order; side i runs from corner i to corner i + 1.
    pub corners: Vec<u32>,
    pub sides: Vec<Side>,
    /// Boundary loop (vertex sequence, CCW), starting at corner 0.
    pub boundary: Vec<u32>,
}

pub struct Arcs {
    pub arcs: Vec<Arc>,
    /// Directed cut edge -> (arc, forward).
    pub edge_arc: HashMap<(u32, u32), (usize, bool)>,
    pub nodes: HashSet<u32>,
}

/// Split the cut graph into arcs at nodes (cut degree != 2, or a corner of any patch).
pub fn arcs(m: &DynMesh, infos: &[RegionInfo]) -> Arcs {
    let mut nodes: HashSet<u32> = HashSet::new();
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut keys: Vec<(u32, u32)> = m.cut.keys().copied().collect();
    keys.sort_unstable();
    for &(a, b) in &keys {
        adj.entry(a).or_default().push(b);
        adj.entry(b).or_default().push(a);
    }
    for (&v, nb) in &adj {
        if nb.len() != 2 {
            nodes.insert(v);
        }
    }
    for i in infos {
        for lv in i.loops.iter().flatten() {
            if lv.quarters != 2 {
                nodes.insert(lv.v);
            }
        }
        if let Some(fc) = &i.forced {
            for &k in fc {
                nodes.insert(i.loops[0][k].v);
            }
        }
    }
    let mut arcs: Vec<Arc> = Vec::new();
    let mut edge_arc: HashMap<(u32, u32), (usize, bool)> = HashMap::new();
    let mut sorted_nodes: Vec<u32> = nodes.iter().copied().collect();
    sorted_nodes.sort_unstable();
    let walk = |start: u32, first: u32, arcs: &mut Vec<Arc>, edge_arc: &mut HashMap<(u32, u32), (usize, bool)>, nodes: &HashSet<u32>| {
        if edge_arc.contains_key(&(start, first)) {
            return;
        }
        let mut vs = vec![start, first];
        let mut prev = start;
        let mut cur = first;
        while !nodes.contains(&cur) && cur != start {
            let nb = &adj[&cur];
            let nx = if nb[0] == prev { nb[1] } else { nb[0] };
            prev = cur;
            cur = nx;
            vs.push(cur);
            if vs.len() > m.n_verts() + 2 {
                break;
            }
        }
        let id = arcs.len();
        let mut len = 0.0;
        let mut feature = true;
        for w in vs.windows(2) {
            len += dist(m.pos[w[0] as usize], m.pos[w[1] as usize]);
            edge_arc.insert((w[0], w[1]), (id, true));
            edge_arc.insert((w[1], w[0]), (id, false));
            if !crate::trace::is_feature_owner(*m.cut.get(&ekey(w[0], w[1])).unwrap_or(&0)) {
                feature = false;
            }
        }
        arcs.push(Arc { verts: vs, length: len, feature });
    };
    for &v in &sorted_nodes {
        let mut nb = adj.get(&v).cloned().unwrap_or_default();
        nb.sort_unstable();
        for w in nb {
            walk(v, w, &mut arcs, &mut edge_arc, &nodes);
        }
    }
    // node-free loops (only around invalid regions): one arc starting anywhere
    for &(a, b) in &keys {
        if !edge_arc.contains_key(&(a, b)) {
            nodes.insert(a);
            walk(a, b, &mut arcs, &mut edge_arc, &nodes);
        }
    }
    Arcs { arcs, edge_arc, nodes }
}

/// Patches (sides as arc lists) of the valid regions.
pub fn patches(infos: &[RegionInfo], ar: &Arcs) -> Result<Vec<Patch>, String> {
    let mut out = Vec::new();
    for (r, info) in infos.iter().enumerate() {
        if !info.valid {
            return Err(format!("region {r} invalid (corners {}, loops {}, euler {}, bad {})", info.corners, info.loops.len(), info.euler, info.bad_vertices));
        }
        let lpv = &info.loops[0];
        let n = lpv.len();
        let is_corner = |i: usize| -> bool {
            match &info.forced {
                Some(c) => c.contains(&i),
                None => lpv[i].quarters == 1,
            }
        };
        let k0 = (0..n).find(|&i| is_corner(i)).ok_or("patch without corners")?;
        let mut corners = Vec::new();
        let mut sides: Vec<Side> = Vec::new();
        let mut boundary = Vec::with_capacity(n);
        for j in 0..n {
            let lv = &lpv[(k0 + j) % n];
            boundary.push(lv.v);
            if is_corner((k0 + j) % n) {
                corners.push(lv.v);
                sides.push(Side::default());
            }
            let (arc, fwd) = *ar.edge_arc.get(&(lv.v, lv.next)).ok_or("loop edge without arc")?;
            let side = sides.last_mut().unwrap();
            if side.arcs.last().map(|&(a, _)| a != arc).unwrap_or(true) {
                side.arcs.push((arc, fwd));
            }
        }
        out.push(Patch { region: r, faces: info.faces.clone(), corners, sides, boundary });
    }
    Ok(out)
}

/// Debug dump: mesh, cut edges (owner class: 0 feature / border, 1 trace, 2 repair trace) and invalid region faces.
pub fn dump(m: &DynMesh, tr: &Tracer, infos: &[RegionInfo], dir: &std::path::Path) {
    use std::fmt::Write as _;
    let _ = std::fs::create_dir_all(dir);
    let mut o = String::new();
    for p in &m.pos {
        let _ = writeln!(o, "v {} {} {}", p[0], p[1], p[2]);
    }
    for t in &m.tri {
        let _ = writeln!(o, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
    }
    let _ = std::fs::write(dir.join("mesh.obj"), o);
    let mut c = String::new();
    let mut keys: Vec<(&(u32, u32), &usize)> = m.cut.iter().collect();
    keys.sort();
    for (&(a, b), &ow) in keys {
        let cls = if crate::trace::is_feature_owner(ow) || ow >= tr.traces.len() { 0 } else if tr.traces[ow].repair { 2 } else { 1 };
        let _ = writeln!(c, "{a} {b} {cls}");
    }
    let _ = std::fs::write(dir.join("cuts.txt"), c);
    let mut f = String::new();
    for (r, i) in infos.iter().enumerate() {
        if !i.valid {
            for &x in &i.faces {
                let _ = writeln!(f, "{x} {r}");
            }
        }
    }
    let _ = std::fs::write(dir.join("invalid_faces.txt"), f);
}

#[cfg(test)]
mod tests {
    use super::*;
    use fymesher_core::mesh::TriMesh;

    #[test]
    fn pick_corners_nan_position_does_not_panic() {
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [f64::NAN, 1.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 1.0]];
        let m = DynMesh::new(&TriMesh::new(pos, vec![[0, 1, 4]]), &[]);
        let lpv: Vec<LoopVert> = (0..4u32).map(|i| LoopVert { v: i, prev: (i + 3) % 4, next: (i + 1) % 4, quarters: 1 }).collect();
        let c = pick_corners(&m, &lpv).expect("four corners");
        assert_eq!(c, vec![0, 1, 2, 3]);
    }
}
