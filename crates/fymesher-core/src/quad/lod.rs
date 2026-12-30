//! S8: quad LODs by ring collapse. A ring is a strip of quads crossed through opposite edges (closed, or open between
//! two non-quad faces / boundary edges). Collapsing it merges the two ends of every rung edge, so the strip vanishes
//! and the two edge loops on its sides become one: the flow of the remaining quads is kept. Rings are taken cheapest
//! first by a quadric (Garland-Heckbert) cost per removed face; a ring that would leave a non-manifold, inconsistent,
//! degenerate or folded mesh is refused. When no ring fits, QEM edge collapse on the triangulation reaches the budget
//! (flagged as the triangle fallback). Own code.

use super::poly::{defects, PolyMesh};
use crate::math::*;
use crate::mesh::ekey;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Default, Serialize)]
pub struct LodStats {
    pub budget: usize,
    pub tris_in: usize,
    pub tris_out: usize,
    pub rings_collapsed: usize,
    pub rings_refused: usize,
    pub rings_found_first: usize,
    pub refused_topology: usize,
    pub refused_fold: usize,
    /// Quad diagonal collapses after the rings ran out (quads stay quads).
    pub diagonal_collapses: usize,
    /// Rings refused because they would join two different locked lines (M4 guides).
    pub refused_lock: usize,
    pub tri_fallback: bool,
    pub fallback_tris_in: usize,
    /// Quads of the fallback's input the QEM left untouched, restored as quads.
    pub fallback_quads_restored: usize,
    pub quads: usize,
    pub tris: usize,
    pub seconds: f64,
    /// FYM-Q6 work counters of the ring loop (not written to the report).
    #[serde(skip)]
    pub work: LodWork,
}

/// FYM-Q6: operation counts of `reduce_guarded`'s ring loop. `attempt_faces` = faces visited while trying rings
/// (accepted or refused), `step_faces` = faces visited by the per-step passes over the whole mesh (one step per
/// accepted ring: quadrics, tables, ring search, the accepted result).
#[derive(Clone, Debug, Default)]
pub struct LodWork {
    pub steps: u64,
    pub step_faces: u64,
    pub attempts: u64,
    pub attempt_faces: u64,
    /// sum over the attempts of the tried ring's quad count
    pub attempt_ring_quads: u64,
}

/// One ring: its quads and its rung edges (vertex pairs to merge).
#[derive(Clone, Debug)]
pub struct Ring {
    pub quads: Vec<u32>,
    pub rungs: Vec<(u32, u32)>,
}

/// All rings of the mesh (each (quad, axis) once). Self-crossing rings are skipped.
pub fn rings(pm: &PolyMesh) -> Vec<Ring> {
    let ef = pm.edge_faces();
    let mut seen: HashSet<(u32, u8)> = HashSet::new();
    let mut out = Vec::new();
    let other = |f: u32, e: (u32, u32)| -> Option<u32> { ef[&ekey(e.0, e.1)].iter().map(|x| x.0).find(|&g| g != f) };
    for f0 in 0..pm.faces.len() as u32 {
        if pm.faces[f0 as usize].len() != 4 {
            continue;
        }
        for axis in 0..2u8 {
            if seen.contains(&(f0, axis)) {
                continue;
            }
            // walk forward through edge (axis + 2), backward through edge axis
            let edge_of = |f: u32, i: usize| -> (u32, u32) {
                let q = &pm.faces[f as usize];
                (q[i % 4], q[(i + 1) % 4])
            };
            let mut quads = vec![f0];
            let mut rungs_fwd: Vec<(u32, u32)> = Vec::new();
            let mut rungs_bwd: Vec<(u32, u32)> = vec![edge_of(f0, axis as usize)];
            let mut closed = false;
            let mut bad = false;
            let mut qset: HashSet<u32> = HashSet::from([f0]);
            seen.insert((f0, axis));
            // forward
            let (mut f, mut i) = (f0, axis as usize + 2);
            loop {
                let e = edge_of(f, i);
                rungs_fwd.push(e);
                let Some(g) = other(f, e) else { break };
                let gq = &pm.faces[g as usize];
                if gq.len() != 4 {
                    break;
                }
                let j = (0..4).find(|&j| gq[j] == e.1 && gq[(j + 1) % 4] == e.0);
                let Some(j) = j else {
                    bad = true;
                    break;
                };
                if g == f0 {
                    closed = true;
                    if j % 2 != axis as usize % 2 {
                        bad = true;
                    }
                    break;
                }
                if !qset.insert(g) {
                    bad = true;
                    break;
                }
                seen.insert((g, (j % 2) as u8));
                quads.push(g);
                f = g;
                i = j + 2;
            }
            if !closed && !bad {
                let (mut f, mut i) = (f0, axis as usize);
                loop {
                    let e = edge_of(f, i);
                    let Some(g) = other(f, e) else { break };
                    let gq = &pm.faces[g as usize];
                    if gq.len() != 4 {
                        break;
                    }
                    let Some(j) = (0..4).find(|&j| gq[j] == e.1 && gq[(j + 1) % 4] == e.0) else {
                        bad = true;
                        break;
                    };
                    if !qset.insert(g) {
                        bad = true;
                        break;
                    }
                    seen.insert((g, (j % 2) as u8));
                    quads.push(g);
                    rungs_bwd.push(edge_of(g, j + 2));
                    f = g;
                    i = j + 2;
                }
            }
            if bad {
                continue;
            }
            let mut rungs = rungs_bwd;
            if closed {
                rungs.truncate(1);
                rungs.extend(rungs_fwd.into_iter().take(quads.len() - 1));
            } else {
                rungs.extend(rungs_fwd);
            }
            out.push(Ring { quads, rungs });
        }
    }
    out
}

/// Cost order: `partial_cmp` for numbers, NaN after every number (and equal to NaN), so a NaN cost (NaN or overflowing
/// positions) loses instead of panicking in `min_by` / `sort_by`.
fn cost_cmp(a: f64, b: f64) -> std::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

type Quadric = [f64; 10];
fn plane_quadric(n: V3, p: V3, w: f64) -> Quadric {
    let d = -dot(n, p);
    let (a, b, c) = (n[0], n[1], n[2]);
    [w * a * a, w * a * b, w * a * c, w * a * d, w * b * b, w * b * c, w * b * d, w * c * c, w * c * d, w * d * d]
}
fn qeval(q: &Quadric, p: V3) -> f64 {
    let (x, y, z) = (p[0], p[1], p[2]);
    q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x + q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y + q[7] * z * z + 2.0 * q[8] * z + q[9]
}
fn qadd(a: &mut Quadric, b: &Quadric) {
    for i in 0..10 {
        a[i] += b[i];
    }
}

/// Vertex lock (M4 guides): the id of the guide line / mirror plane a position sits on.
pub type LockFn<'a> = &'a dyn Fn(V3) -> Option<u32>;

/// Lock ids of the rim guard (V-FYMESHER-M4 MUST-3): a sharp-edge component of the current mesh, from here up (below
/// the guides' crossing ids, above any guide line index).
pub const SHARP_BASE: u32 = 1 << 27;

/// Per-vertex ids of the rim guard: vertices on an edge whose dihedral angle exceeds `deg` get the id of their sharp-edge
/// component (`SHARP_BASE` + its smallest vertex); `deg <= 0` = none.
pub fn sharp_ids(pm: &PolyMesh, deg: f64) -> Vec<Option<u32>> {
    let n = pm.positions.len();
    let mut out = vec![None; n];
    if deg <= 0.0 {
        return out;
    }
    let cmax = deg.to_radians().cos();
    let nrm: Vec<V3> = (0..pm.faces.len()).map(|f| normalize(pm.face_normal_raw(f))).collect();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn find(p: &mut [u32], mut v: u32) -> u32 {
        while p[v as usize] != v {
            p[v as usize] = p[p[v as usize] as usize];
            v = p[v as usize];
        }
        v
    }
    let mut sharp = vec![false; n];
    for (&(a, b), fs) in &pm.edge_faces() {
        if fs.len() != 2 || dot(nrm[fs[0].0 as usize], nrm[fs[1].0 as usize]) >= cmax {
            continue;
        }
        sharp[a as usize] = true;
        sharp[b as usize] = true;
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            parent[hi as usize] = lo;
        }
    }
    for v in 0..n {
        if sharp[v] {
            out[v] = Some(SHARP_BASE + find(&mut parent, v as u32));
        }
    }
    out
}

/// Per-vertex lock ids of one reduction step: the guide lock of the vertex's position, else its rim-guard id. (Tried in
/// FYMESHER-M4 rework-1 and dropped: freeing a sharp component that holds a guide-locked vertex; at coarse LODs the
/// components merge, rims included, and the barrel's hoops_nosym L2 went 75 -> 197 mm.)
fn step_ids(pm: &PolyMesh, lock: Option<LockFn>, rim_deg: f64) -> Vec<Option<u32>> {
    let sh = sharp_ids(pm, rim_deg);
    pm.positions.iter().zip(sh).map(|(&p, s)| lock.and_then(|l| l(p)).or(s)).collect()
}

/// Merge candidates of a rung under the lock rules (lock ids of its ends): a locked end stays where it is; two ends on
/// the same line may take either end (never the midpoint, which leaves the line); a crossing of two guide lines and a
/// vertex of one of them merge at the crossing; otherwise two ends on different lines cannot merge (None).
fn rung_candidates(pa: V3, pb: V3, la: Option<u32>, lb: Option<u32>) -> Option<Vec<V3>> {
    use super::guided::{lines_of, CROSS_BASE, PLANE_ID};
    let is_cross = |x: u32| (CROSS_BASE..PLANE_ID).contains(&x);
    match (la, lb) {
        (None, None) => Some(vec![pa, pb, mid(pa, pb)]),
        (Some(_), None) => Some(vec![pa]),
        (None, Some(_)) => Some(vec![pb]),
        (Some(x), Some(y)) if x == y => Some(vec![pa, pb]),
        (Some(x), Some(y)) if is_cross(x) && !is_cross(y) && y < SHARP_BASE && lines_of(x).contains(&y) => Some(vec![pa]),
        (Some(x), Some(y)) if is_cross(y) && !is_cross(x) && x < SHARP_BASE && lines_of(y).contains(&x) => Some(vec![pb]),
        _ => None,
    }
}

/// Apply a ring collapse; None when the result is invalid. Also returns the fold count of the result (`folds`),
/// computed from `folds_before` by recounting only the faces the ring touches (FYM-Q3: a face without a rung vertex
/// keeps its corners and positions bit for bit, so its fold test cannot change; same count as a full `folds`).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), allow(dead_code))]
fn apply_ring(
    pm: &PolyMesh,
    ring: &Ring,
    quadrics: &[Quadric],
    defects_before: usize,
    ids: &[Option<u32>],
    folds_before: usize,
    reference: &crate::bvh::Bvh,
    ref_mesh: &crate::mesh::TriMesh,
    sh: Sheet,
) -> Option<(PolyMesh, f64, usize)> {
    let mut map: HashMap<u32, u32> = HashMap::new();
    let mut verts = HashSet::new();
    for &(a, b) in &ring.rungs {
        if a == b || !verts.insert(a) || !verts.insert(b) {
            return None;
        }
        map.insert(a, b);
    }
    let mut pos = pm.positions.clone();
    let mut cost = 0.0;
    for &(a, b) in &ring.rungs {
        let mut q = quadrics[a as usize];
        qadd(&mut q, &quadrics[b as usize]);
        let (pa, pb) = (pm.positions[a as usize], pm.positions[b as usize]);
        let cands = rung_candidates(pa, pb, ids[a as usize], ids[b as usize])?;
        let (best, c) = cands.iter().map(|&p| (p, qeval(&q, p))).min_by(|x, y| cost_cmp(x.1, y.1)).unwrap();
        pos[b as usize] = best;
        cost += c.max(0.0);
    }
    let rq: HashSet<u32> = ring.quads.iter().copied().collect();
    let mut faces = Vec::with_capacity(pm.faces.len());
    // faces with a rung vertex (old indices) and the result faces made from them
    let mut touched_old: Vec<usize> = Vec::new();
    let mut touched_new: Vec<usize> = Vec::new();
    for (fi, f) in pm.faces.iter().enumerate() {
        let touched = f.iter().any(|v| verts.contains(v));
        if touched {
            touched_old.push(fi);
        }
        if rq.contains(&(fi as u32)) {
            continue;
        }
        let mut g: Vec<u32> = f.iter().map(|v| *map.get(v).unwrap_or(v)).collect();
        // drop repeated consecutive vertices (a triangle at an open end collapses to an edge)
        g.dedup();
        if g.len() > 1 && g[0] == *g.last().unwrap() {
            g.pop();
        }
        if g.len() < 3 {
            continue;
        }
        if touched {
            touched_new.push(faces.len());
        }
        faces.push(g);
    }
    let mut out = PolyMesh { positions: pos, faces };
    let before = StepCounts { total: defects_before, ..StepCounts::of_check(&pm.check()) };
    let c1 = StepCounts::of_check(&out.check());
    if !c1.keeps_topology(before) {
        if std::env::var("FYM_DEBUG_RING").is_ok() {
            eprintln!("ring refused: quads {} rungs {} before {:?} after {:?}", ring.quads.len(), ring.rungs.len(), before, c1);
        }
        return None;
    }
    // the merged vertex b carries the sum of both sheet hints (FYM-Q7b)
    let merged: Vec<V3> = if sh.on() {
        let mut h = sh.hints.to_vec();
        for &(a, b) in &ring.rungs {
            h[b as usize] = add(h[b as usize], sh.hints[a as usize]);
        }
        h
    } else {
        Vec::new()
    };
    let sh_new = Sheet { hints: &merged, radius: sh.radius };
    let old_f = touched_old.iter().filter(|&&f| face_folds(pm, f, reference, ref_mesh, sh)).count();
    let new_f = touched_new.iter().filter(|&&f| face_folds(&out, f, reference, ref_mesh, sh_new)).count();
    let folds_after = (folds_before + new_f).saturating_sub(old_f);
    debug_assert_eq!(folds_after, folds(&out, reference, ref_mesh, sh_new), "incremental fold count");
    out.compact();
    Some((out, cost, folds_after))
}

/// FYM-Q7bv: total defect count plus the individual topological defect counts that the watertight rule checks
/// (non-manifold, inconsistent, triangulated non-manifold, and boundary edges must never grow when zero-area faces drop).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepCounts {
    pub total: usize,
    pub nm: usize,
    pub inc: usize,
    pub tri_nm: usize,
    pub bnd: usize,
}

impl StepCounts {
    pub(crate) fn of_check(c: &super::poly::PolyCheck) -> Self {
        StepCounts {
            total: super::cleanup::check_total(c),
            nm: c.nonmanifold_edges,
            inc: c.inconsistent_edges,
            tri_nm: c.tri_nonmanifold_edges,
            bnd: c.boundary_edges,
        }
    }

    pub(crate) fn keeps_topology(self, before: Self) -> bool {
        self.total <= before.total
            && self.nm <= before.nm
            && self.inc <= before.inc
            && self.tri_nm <= before.tri_nm
            && self.bnd <= before.bnd
    }
}

/// FYM-Q6: tables of one reduction step's mesh from which a ring attempt computes `poly::defects` of its result from
/// the faces it touches, without building the result or checking the whole mesh (before FYM-Q6 every attempt, refused
/// or not, rebuilt the mesh and ran `PolyMesh::check` on it: O(faces) per ring tried). Every term of `defects` is a sum
/// over edges, faces, vertices or triangles; the terms of the elements a ring cannot reach are read from these tables.
/// The one global input is the degeneracy threshold (1e-12 x the squared mean edge length): it is bracketed from the
/// tables and, only when a face or triangle area lies inside the bracket, summed exactly in `check`'s order.
pub(crate) struct StepTables {
    /// vertex -> faces, one entry per occurrence (as `PolyMesh::vertex_faces`)
    vf: Vec<Vec<u32>>,
    /// undirected / directed polygon edge -> occurrences
    ecount: HashMap<(u32, u32), u32>,
    dcount: HashMap<(u32, u32), u32>,
    pinch: Vec<bool>,
    /// the unique edges in key order (the order `check` sums their lengths in) and their lengths
    edges: Vec<((u32, u32), f64)>,
    edge_sum: f64,
    /// per face: a repeated vertex; norm of the Newell normal
    rep: Vec<bool>,
    fnorm: Vec<f64>,
    /// norms of the faces without a repeated vertex, sorted (NaN left out: `NaN <= t` is false)
    norms_sorted: Vec<f64>,
    rep_total: usize,
    /// the triangulation (as `PolyMesh::triangulate`): per face its triangle range; per quad its diagonal and the
    /// geometric preference; quads by both diagonal keys
    ftri: Vec<(u32, u32)>,
    tris: Vec<[u32; 3]>,
    tri_area: Vec<f64>,
    areas_sorted: Vec<f64>,
    tcount: HashMap<(u32, u32), u32>,
    diag: Vec<u8>,
    pref: Vec<u8>,
    diag_index: HashMap<(u32, u32), Vec<u32>>,
    /// sorted vertex list -> faces with it
    dup: HashMap<Vec<u32>, u32>,
    /// faces with a repeated consecutive corner or fewer than 3 corners (apply_ring rewrites them whatever the ring)
    dirty: Vec<usize>,
    /// tests: always sum the edge lengths exactly (the path taken when an area lies inside the threshold bracket)
    force_exact: bool,
    nm: usize,
    inc: usize,
    pinch_total: usize,
    tri_nm: usize,
    dup_total: usize,
    deg_faces: usize,
    deg_tris: usize,
    bnd: usize,
}

fn dkey(f: &[u32], d: u8) -> (u32, u32) {
    if d == 0 {
        ekey(f[0], f[2])
    } else {
        ekey(f[1], f[3])
    }
}

fn newell(pos: &dyn Fn(u32) -> V3, fv: &[u32]) -> V3 {
    let mut n = [0.0; 3];
    for i in 0..fv.len() {
        n = add(n, cross(pos(fv[i]), pos(fv[(i + 1) % fv.len()])));
    }
    n
}

fn has_repeat(f: &[u32]) -> bool {
    let mut s = f.to_vec();
    s.sort_unstable();
    s.dedup();
    s.len() != f.len()
}

fn tri_area_at(pos: &dyn Fn(u32) -> V3, t: [u32; 3]) -> f64 {
    0.5 * norm(tri_normal_raw(pos(t[0]), pos(t[1]), pos(t[2])))
}

fn count_le(sorted: &[f64], t: f64) -> usize {
    sorted.partition_point(|&x| x <= t)
}

/// The pinch test of `PolyMesh::pinch_vertices` for vertex `v` over its incident faces (one entry per occurrence).
fn is_pinch(v: u32, fs: &[&[u32]]) -> bool {
    if fs.len() < 2 {
        return false;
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
    for (k, fv) in fs.iter().enumerate() {
        let i = fv.iter().position(|&x| x == v).unwrap();
        for w in [fv[(i + 1) % fv.len()], fv[(i + fv.len() - 1) % fv.len()]] {
            if let Some(&k2) = nb.get(&w) {
                let (a, b) = (find(&mut parent, k), find(&mut parent, k2));
                parent[a] = b;
            } else {
                nb.insert(w, k);
            }
        }
    }
    let r0 = find(&mut parent, 0);
    (1..fs.len()).any(|k| find(&mut parent, k) != r0)
}

fn thr_of(scale_ref: f64) -> f64 {
    1e-12 * scale_ref * scale_ref
}

/// The diagonal `PolyMesh::triangulate_with_map` picks: the preferred one unless its key is used and the other is not.
fn pick_diag(f: &[u32], pref: u8, used: &dyn Fn((u32, u32)) -> bool) -> u8 {
    if used(dkey(f, pref)) && !used(dkey(f, 1 - pref)) {
        1 - pref
    } else {
        pref
    }
}

fn split_face(f: &[u32], d: u8, out: &mut Vec<[u32; 3]>) {
    match f.len() {
        3 => out.push([f[0], f[1], f[2]]),
        4 => out.extend(PolyMesh::quad_split(f, d as usize)),
        n => {
            for k in 1..n.saturating_sub(1) {
                out.push([f[0], f[k], f[k + 1]]);
            }
        }
    }
}

impl StepTables {
    pub(crate) fn new(pm: &PolyMesh) -> Self {
        let nf = pm.faces.len();
        let pos = |v: u32| pm.positions[v as usize];
        let vf = pm.vertex_faces();
        let mut ecount: HashMap<(u32, u32), u32> = HashMap::with_capacity(2 * nf);
        let mut dcount: HashMap<(u32, u32), u32> = HashMap::with_capacity(4 * nf);
        for f in &pm.faces {
            for i in 0..f.len() {
                let (a, b) = (f[i], f[(i + 1) % f.len()]);
                *ecount.entry(ekey(a, b)).or_default() += 1;
                *dcount.entry((a, b)).or_default() += 1;
            }
        }
        let mut edges: Vec<((u32, u32), f64)> = ecount.keys().map(|&(a, b)| ((a, b), dist(pos(a), pos(b)))).collect();
        edges.sort_unstable_by_key(|e| e.0);
        let mut edge_sum = 0.0;
        for e in &edges {
            edge_sum += e.1;
        }
        let scale_ref = (edge_sum / edges.len().max(1) as f64).max(f64::MIN_POSITIVE);
        let thr = thr_of(scale_ref);
        let nm = ecount.values().filter(|&&c| c >= 3).count();
        let bnd = ecount.values().filter(|&&c| c == 1).count();
        let inc = ecount.keys().filter(|&&(a, b)| dcount.get(&(a, b)).copied().unwrap_or(0) > 1 || dcount.get(&(b, a)).copied().unwrap_or(0) > 1).count();
        let pinch: Vec<bool> = (0..pm.positions.len())
            .map(|v| {
                let fs: Vec<&[u32]> = vf[v].iter().map(|&f| pm.faces[f as usize].as_slice()).collect();
                is_pinch(v as u32, &fs)
            })
            .collect();
        let pinch_total = pinch.iter().filter(|&&p| p).count();
        let rep: Vec<bool> = pm.faces.iter().map(|f| has_repeat(f)).collect();
        let fnorm: Vec<f64> = pm.faces.iter().map(|f| norm(newell(&pos, f))).collect();
        let mut norms_sorted: Vec<f64> = (0..nf).filter(|&f| !rep[f] && !fnorm[f].is_nan()).map(|f| fnorm[f]).collect();
        norms_sorted.sort_unstable_by(|a, b| a.total_cmp(b));
        let rep_total = rep.iter().filter(|&&r| r).count();
        let deg_faces = rep_total + count_le(&norms_sorted, thr);
        // triangulation, as triangulate_with_map
        let mut used: HashSet<(u32, u32)> = ecount.keys().copied().collect();
        let mut ftri = Vec::with_capacity(nf);
        let mut tris: Vec<[u32; 3]> = Vec::with_capacity(pm.tri_count());
        let mut diag = vec![u8::MAX; nf];
        let mut pref = vec![u8::MAX; nf];
        let mut diag_index: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (fi, f) in pm.faces.iter().enumerate() {
            let t0 = tris.len() as u32;
            let mut d = 0;
            if f.len() == 4 {
                let p = pm.quad_diagonal(f) as u8;
                d = pick_diag(f, p, &|k| used.contains(&k));
                used.insert(dkey(f, d));
                pref[fi] = p;
                diag[fi] = d;
                diag_index.entry(dkey(f, 0)).or_default().push(fi as u32);
                diag_index.entry(dkey(f, 1)).or_default().push(fi as u32);
            }
            split_face(f, d, &mut tris);
            ftri.push((t0, tris.len() as u32));
        }
        let tri_area: Vec<f64> = tris.iter().map(|&t| tri_area_at(&pos, t)).collect();
        let mut areas_sorted: Vec<f64> = tri_area.iter().copied().filter(|a| !a.is_nan()).collect();
        areas_sorted.sort_unstable_by(|a, b| a.total_cmp(b));
        let deg_tris = count_le(&areas_sorted, thr);
        let mut tcount: HashMap<(u32, u32), u32> = HashMap::with_capacity(3 * tris.len() / 2);
        for t in &tris {
            for i in 0..3 {
                *tcount.entry(ekey(t[i], t[(i + 1) % 3])).or_default() += 1;
            }
        }
        let tri_nm = tcount.values().filter(|&&n| n > 2).count();
        let mut dup: HashMap<Vec<u32>, u32> = HashMap::with_capacity(nf);
        for f in &pm.faces {
            let mut k = f.clone();
            k.sort_unstable();
            *dup.entry(k).or_default() += 1;
        }
        let dup_total = dup.values().map(|&c| c as usize - 1).sum();
        let dirty: Vec<usize> = (0..nf)
            .filter(|&fi| {
                let f = &pm.faces[fi];
                f.len() < 3 || f[0] == f[f.len() - 1] || f.windows(2).any(|w| w[0] == w[1])
            })
            .collect();
        let t = StepTables {
            vf,
            ecount,
            dcount,
            pinch,
            edges,
            edge_sum,
            rep,
            fnorm,
            norms_sorted,
            rep_total,
            ftri,
            tris,
            tri_area,
            areas_sorted,
            tcount,
            diag,
            pref,
            diag_index,
            dup,
            dirty,
            force_exact: false,
            nm,
            inc,
            pinch_total,
            tri_nm,
            dup_total,
            deg_faces,
            deg_tris,
            bnd,
        };
        debug_assert_eq!(t.total(), defects(pm), "step tables");
        t
    }

    pub(crate) fn total(&self) -> usize {
        self.nm + self.inc + self.deg_faces + self.pinch_total + self.deg_tris + self.tri_nm + self.dup_total
    }

    pub(crate) fn counts(&self) -> StepCounts {
        StepCounts { total: self.total(), nm: self.nm, inc: self.inc, tri_nm: self.tri_nm, bnd: self.bnd }
    }

    /// `poly::defects` of the mesh in which the faces `old` (sorted indices) are replaced by `new` (each with the index
    /// of the face it came from; a face that vanished has no entry) and the vertices in `moved` sit at new positions.
    /// `work` counts the faces visited.
    #[cfg(test)]
    pub(crate) fn defects_after(&self, pm: &PolyMesh, old: &[usize], new: &[(usize, Vec<u32>)], moved: &HashMap<u32, V3>, work: &mut u64) -> usize {
        self.counts_after(pm, old, new, moved, work).total
    }

    pub(crate) fn counts_after(&self, pm: &PolyMesh, old: &[usize], new: &[(usize, Vec<u32>)], moved: &HashMap<u32, V3>, work: &mut u64) -> StepCounts {
        let pos_new = |v: u32| moved.get(&v).copied().unwrap_or(pm.positions[v as usize]);
        let is_old = |f: u32| old.binary_search(&(f as usize)).is_ok();
        *work += (old.len() + new.len()) as u64;
        // edges: occurrences removed (old faces) and added (new faces)
        let mut de: HashMap<(u32, u32), i64> = HashMap::new();
        let mut dd: HashMap<(u32, u32), i64> = HashMap::new();
        for &fi in old {
            let f = &pm.faces[fi];
            for i in 0..f.len() {
                let (a, b) = (f[i], f[(i + 1) % f.len()]);
                *de.entry(ekey(a, b)).or_default() -= 1;
                *dd.entry((a, b)).or_default() -= 1;
            }
        }
        for (_, f) in new {
            for i in 0..f.len() {
                let (a, b) = (f[i], f[(i + 1) % f.len()]);
                *de.entry(ekey(a, b)).or_default() += 1;
                *dd.entry((a, b)).or_default() += 1;
            }
        }
        let ec_old = |k: (u32, u32)| self.ecount.get(&k).copied().unwrap_or(0) as i64;
        let ec_new = |k: (u32, u32)| ec_old(k) + de.get(&k).copied().unwrap_or(0);
        let dc_old = |k: (u32, u32)| self.dcount.get(&k).copied().unwrap_or(0) as i64;
        let dc_new = |k: (u32, u32)| dc_old(k) + dd.get(&k).copied().unwrap_or(0);
        let mut nm = self.nm as i64;
        let mut inc = self.inc as i64;
        let mut bnd = self.bnd as i64;
        for &k in de.keys() {
            let (o, n) = (ec_old(k), ec_new(k));
            nm += (n >= 3) as i64 - (o >= 3) as i64;
            bnd += (n == 1) as i64 - (o == 1) as i64;
            let (a, b) = k;
            let io = o > 0 && (dc_old((a, b)) > 1 || dc_old((b, a)) > 1);
            let inw = n > 0 && (dc_new((a, b)) > 1 || dc_new((b, a)) > 1);
            inc += inw as i64 - io as i64;
        }
        // the edge-length sum (scale of the degeneracy threshold): old sum - changed edges + their new state
        let mut changed: Vec<(u32, u32)> = de.keys().copied().collect();
        changed.sort_unstable();
        let (mut s_out, mut s_in, mut n_edges) = (0.0, 0.0, self.edges.len() as i64);
        for &k in &changed {
            if ec_old(k) > 0 {
                s_out += dist(pm.positions[k.0 as usize], pm.positions[k.1 as usize]);
                n_edges -= 1;
            }
            if ec_new(k) > 0 {
                s_in += dist(pos_new(k.0), pos_new(k.1));
                n_edges += 1;
            }
        }
        let n_edges = n_edges.max(1) as f64;
        // bracket of `check`'s sequential sum (all terms >= 0; error <= m eps x the sum, with a wide margin)
        let approx = self.edge_sum - s_out + s_in;
        let exact_only = !(approx.is_finite() && self.edge_sum.is_finite());
        let err = (self.edges.len() as f64 + changed.len() as f64 + 64.0) * 4.0 * f64::EPSILON * (self.edge_sum + s_out + s_in + approx.abs());
        let thr_lo = thr_of(((approx - err).max(0.0) / n_edges).max(f64::MIN_POSITIVE)) * (1.0 - 8.0 * f64::EPSILON);
        let thr_hi = thr_of(((approx + err) / n_edges).max(f64::MIN_POSITIVE)) * (1.0 + 8.0 * f64::EPSILON);
        // faces
        let new_norm: Vec<f64> = new.iter().map(|(_, f)| norm(newell(&pos_new, f))).collect();
        let new_rep: Vec<bool> = new.iter().map(|(_, f)| has_repeat(f)).collect();
        // triangulation of the result: the quads whose diagonal choice can change are the new ones and the old quads
        // with a diagonal on a changed key (closure: a changed choice changes its own keys)
        let mut keys: HashSet<(u32, u32)> = de.keys().copied().collect();
        let mut stack: Vec<(u32, u32)> = Vec::new();
        for &fi in old {
            let f = &pm.faces[fi];
            if f.len() == 4 {
                stack.extend([dkey(f, 0), dkey(f, 1)]);
            }
        }
        for (_, f) in new {
            if f.len() == 4 {
                stack.extend([dkey(f, 0), dkey(f, 1)]);
            }
        }
        stack.extend(keys.iter().copied());
        keys.extend(stack.iter().copied());
        let mut aff: Vec<u32> = Vec::new();
        let mut aff_set: HashSet<u32> = HashSet::new();
        while let Some(k) = stack.pop() {
            if let Some(qs) = self.diag_index.get(&k) {
                for &q in qs {
                    if is_old(q) || !aff_set.insert(q) {
                        continue;
                    }
                    aff.push(q);
                    let f = &pm.faces[q as usize];
                    for k2 in [dkey(f, 0), dkey(f, 1)] {
                        if keys.insert(k2) {
                            stack.push(k2);
                        }
                    }
                }
            }
        }
        *work += aff.len() as u64;
        // in face order: (old index, Some(new face slot) | None = an affected old quad)
        let mut order: Vec<(usize, Option<usize>)> = aff.iter().map(|&q| (q as usize, None)).collect();
        order.extend(new.iter().enumerate().map(|(i, (src, _))| (*src, Some(i))));
        order.sort_unstable();
        let mut chosen: HashSet<(u32, u32)> = HashSet::new();
        let mut removed: Vec<usize> = Vec::new();
        let mut added: Vec<[u32; 3]> = Vec::new();
        for &fi in old {
            let (a, b) = self.ftri[fi];
            removed.extend(a as usize..b as usize);
        }
        for (fi, slot) in order {
            match slot {
                None => {
                    let f = &pm.faces[fi];
                    let d = pick_diag(f, self.pref[fi], &|k| ec_new(k) > 0 || chosen.contains(&k));
                    chosen.insert(dkey(f, d));
                    if d != self.diag[fi] {
                        let (a, b) = self.ftri[fi];
                        removed.extend(a as usize..b as usize);
                        split_face(f, d, &mut added);
                    }
                }
                Some(i) => {
                    let f = &new[i].1;
                    let mut d = 0;
                    if f.len() == 4 {
                        let p = super::poly::quad_diagonal_at(&pos_new, f) as u8;
                        d = pick_diag(f, p, &|k| ec_new(k) > 0 || chosen.contains(&k));
                        chosen.insert(dkey(f, d));
                    }
                    split_face(f, d, &mut added);
                }
            }
        }
        let added_area: Vec<f64> = added.iter().map(|&t| tri_area_at(&pos_new, t)).collect();
        // the degenerate counts at a threshold t (faces, triangles)
        let deg_at = |t: f64| -> (i64, i64) {
            let mut df = (self.rep_total + count_le(&self.norms_sorted, t)) as i64;
            for &fi in old {
                df -= (self.rep[fi] || self.fnorm[fi] <= t) as i64;
            }
            for (&r, &nn) in new_rep.iter().zip(&new_norm) {
                df += (r || nn <= t) as i64;
            }
            let mut dt = count_le(&self.areas_sorted, t) as i64;
            for &ti in &removed {
                dt -= (self.tri_area[ti] <= t) as i64;
            }
            for &a in &added_area {
                dt += (a <= t) as i64;
            }
            (df, dt)
        };
        let (lo, hi) = (deg_at(thr_lo), deg_at(thr_hi));
        let (deg_f, deg_t) = if lo == hi && !exact_only && !self.force_exact {
            lo
        } else {
            // an area inside the bracket: the exact sum, in key order, over the result's edges
            *work += self.edges.len() as u64;
            let mut s = 0.0;
            let mut cnt = 0usize;
            let (mut i, mut j) = (0, 0);
            while i < self.edges.len() || j < changed.len() {
                let take_old = j >= changed.len() || (i < self.edges.len() && self.edges[i].0 < changed[j]);
                if take_old {
                    s += self.edges[i].1;
                    cnt += 1;
                    i += 1;
                } else {
                    let k = changed[j];
                    if i < self.edges.len() && self.edges[i].0 == k {
                        i += 1;
                    }
                    if ec_new(k) > 0 {
                        s += dist(pos_new(k.0), pos_new(k.1));
                        cnt += 1;
                    }
                    j += 1;
                }
            }
            deg_at(thr_of((s / cnt.max(1) as f64).max(f64::MIN_POSITIVE)))
        };
        // triangulation edges used by more than two triangles
        let mut dt: HashMap<(u32, u32), i64> = HashMap::new();
        for &ti in &removed {
            let t = self.tris[ti];
            for i in 0..3 {
                *dt.entry(ekey(t[i], t[(i + 1) % 3])).or_default() -= 1;
            }
        }
        for t in &added {
            for i in 0..3 {
                *dt.entry(ekey(t[i], t[(i + 1) % 3])).or_default() += 1;
            }
        }
        let mut tri_nm = self.tri_nm as i64;
        for (k, &d) in &dt {
            let o = self.tcount.get(k).copied().unwrap_or(0) as i64;
            tri_nm += (o + d > 2) as i64 - (o > 2) as i64;
        }
        // pinch vertices: those of the replaced and of the new faces
        let mut verts: Vec<u32> = old.iter().flat_map(|&fi| pm.faces[fi].iter().copied()).chain(new.iter().flat_map(|(_, f)| f.iter().copied())).collect();
        verts.sort_unstable();
        verts.dedup();
        let mut new_of: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, (_, f)) in new.iter().enumerate() {
            for &v in f {
                new_of.entry(v).or_default().push(i);
            }
        }
        let mut pinch = self.pinch_total as i64;
        for &v in &verts {
            let mut fs: Vec<&[u32]> = self.vf[v as usize].iter().filter(|&&f| !is_old(f)).map(|&f| pm.faces[f as usize].as_slice()).collect();
            if let Some(ns) = new_of.get(&v) {
                fs.extend(ns.iter().map(|&i| new[i].1.as_slice()));
            }
            *work += fs.len() as u64;
            pinch += is_pinch(v, &fs) as i64 - self.pinch[v as usize] as i64;
        }
        // duplicate vertex sets
        let mut dk: HashMap<Vec<u32>, i64> = HashMap::new();
        let sorted = |f: &[u32]| {
            let mut k = f.to_vec();
            k.sort_unstable();
            k
        };
        for &fi in old {
            *dk.entry(sorted(&pm.faces[fi])).or_default() -= 1;
        }
        for (_, f) in new {
            *dk.entry(sorted(f)).or_default() += 1;
        }
        let mut dup = self.dup_total as i64;
        for (k, &d) in &dk {
            let o = self.dup.get(k).copied().unwrap_or(0) as i64;
            dup += (o + d - 1).max(0) - (o - 1).max(0);
        }
        StepCounts {
            total: (nm + inc + deg_f + pinch + deg_t + tri_nm + dup) as usize,
            nm: nm as usize,
            inc: inc as usize,
            tri_nm: tri_nm as usize,
            bnd: bnd as usize,
        }
    }
}

/// Outcome of one ring attempt (`try_ring`), as `apply_ring` + the caller's fold test decide it.
enum RingTry {
    /// `apply_ring` gave None (a rung cannot merge, a vertex in two rungs, or more defects than before)
    Topology,
    /// the result has more folded faces than before
    Fold,
    /// the result, its fold count and (with a sheet rule) its vertices' sheet hints
    Applied(PolyMesh, usize, Vec<V3>),
}

/// `apply_ring` without building the result for a refused ring (FYM-Q6): the defect count of the result comes from
/// `StepTables::defects_after`, the fold count from the touched faces (as FYM-Q3 did); the result mesh is built only
/// when the ring is taken. Same decisions and same mesh as `apply_ring` (debug builds compare the two).
#[allow(clippy::too_many_arguments)]
fn try_ring(
    pm: &PolyMesh,
    tables: &StepTables,
    ring: &Ring,
    quadrics: &[Quadric],
    defects_before: usize,
    ids: &[Option<u32>],
    folds_before: usize,
    reference: &crate::bvh::Bvh,
    ref_mesh: &crate::mesh::TriMesh,
    sh: Sheet,
    work: &mut u64,
) -> RingTry {
    let mut map: HashMap<u32, u32> = HashMap::new();
    let mut verts = HashSet::new();
    for &(a, b) in &ring.rungs {
        if a == b || !verts.insert(a) || !verts.insert(b) {
            return RingTry::Topology;
        }
        map.insert(a, b);
    }
    // FYM-Q7b: a rung whose ends lie on opposite walls never merges (the merged vertex would sit inside the wall)
    if sh.on() && ring.rungs.iter().any(|&(a, b)| across_wall(sh.hints[a as usize], sh.hints[b as usize])) {
        return RingTry::Fold;
    }
    let mut moved: HashMap<u32, V3> = HashMap::new();
    for &(a, b) in &ring.rungs {
        let mut q = quadrics[a as usize];
        qadd(&mut q, &quadrics[b as usize]);
        let (pa, pb) = (pm.positions[a as usize], pm.positions[b as usize]);
        let Some(cands) = rung_candidates(pa, pb, ids[a as usize], ids[b as usize]) else { return RingTry::Topology };
        let (best, _) = cands.iter().map(|&p| (p, qeval(&q, p))).min_by(|x, y| cost_cmp(x.1, y.1)).unwrap();
        moved.insert(b, best);
    }
    // the faces with a rung vertex (and the faces apply_ring rewrites anyway: a repeated consecutive corner), in face
    // order, and what each becomes (as apply_ring builds it)
    let mut old: Vec<usize> = verts.iter().flat_map(|&v| tables.vf[v as usize].iter().map(|&f| f as usize)).collect();
    old.sort_unstable();
    old.dedup();
    let touched = old.clone();
    if !tables.dirty.is_empty() {
        old.extend(tables.dirty.iter().copied());
        old.sort_unstable();
        old.dedup();
    }
    *work += old.len() as u64;
    let rq: HashSet<u32> = ring.quads.iter().copied().collect();
    let mut new: Vec<(usize, Vec<u32>)> = Vec::new();
    for &fi in &old {
        if rq.contains(&(fi as u32)) {
            continue;
        }
        let mut g: Vec<u32> = pm.faces[fi].iter().map(|v| *map.get(v).unwrap_or(v)).collect();
        g.dedup();
        if g.len() > 1 && g[0] == *g.last().unwrap() {
            g.pop();
        }
        if g.len() < 3 {
            continue;
        }
        new.push((fi, g));
    }
    let build = || {
        let mut pos = pm.positions.clone();
        for (&v, &p) in &moved {
            pos[v as usize] = p;
        }
        let mut faces = Vec::with_capacity(pm.faces.len());
        let (mut k, mut j) = (0, 0);
        for (fi, f) in pm.faces.iter().enumerate() {
            if k < old.len() && old[k] == fi {
                k += 1;
                if j < new.len() && new[j].0 == fi {
                    faces.push(new[j].1.clone());
                    j += 1;
                }
                continue;
            }
            faces.push(f.clone());
        }
        PolyMesh { positions: pos, faces }
    };
    let before = StepCounts { total: defects_before, ..tables.counts() };
    let c1 = tables.counts_after(pm, &old, &new, &moved, work);
    #[cfg(debug_assertions)]
    let reference_result = {
        assert_eq!(c1, StepCounts::of_check(&build().check()), "fast defect count");
        apply_ring(pm, ring, quadrics, defects_before, ids, folds_before, reference, ref_mesh, sh)
    };
    if !c1.keeps_topology(before) {
        #[cfg(debug_assertions)]
        assert!(reference_result.is_none(), "fast ring check refused a ring apply_ring takes");
        return RingTry::Topology;
    }
    let pos_new = |v: u32| moved.get(&v).copied().unwrap_or(pm.positions[v as usize]);
    // FYM-Q7b: a merged vertex b carries the sum of both sheet hints
    let merged: HashMap<u32, V3> = if sh.on() { ring.rungs.iter().map(|&(a, b)| (b, add(sh.hints[a as usize], sh.hints[b as usize]))).collect() } else { HashMap::new() };
    let hint_new = |v: u32| merged.get(&v).copied().unwrap_or_else(|| sh.hints[v as usize]);
    let old_f = touched.iter().filter(|&&f| face_folds(pm, f, reference, ref_mesh, sh)).count();
    let new_f = new
        .iter()
        .filter(|(src, f)| {
            if touched.binary_search(src).is_err() {
                return false;
            }
            let n = normalize(newell(&pos_new, f));
            let mut c = [0.0; 3];
            for &v in f {
                c = add(c, pos_new(v));
            }
            let c = scale(c, 1.0 / f.len() as f64);
            fold_face(n, c, f.iter().map(|&v| if sh.on() { hint_new(v) } else { [0.0; 3] }), reference, ref_mesh, sh)
        })
        .count();
    let folds_after = (folds_before + new_f).saturating_sub(old_f);
    #[cfg(debug_assertions)]
    {
        let (_, _, f_ref) = reference_result.as_ref().expect("fast ring check took a ring apply_ring refuses");
        assert_eq!(*f_ref, folds_after, "fast fold count");
    }
    if folds_after > folds_before {
        return RingTry::Fold;
    }
    let mut out = build();
    let map = out.compact_map();
    // FYM-Q7b: the hints follow the compaction
    let mut hints_out: Vec<V3> = Vec::new();
    if sh.on() {
        hints_out = vec![[0.0; 3]; out.positions.len()];
        for (v, &m) in map.iter().enumerate() {
            if m != u32::MAX {
                hints_out[m as usize] = hint_new(v as u32);
            }
        }
    }
    #[cfg(debug_assertions)]
    assert!(out == reference_result.unwrap().0, "fast ring result differs from apply_ring");
    RingTry::Applied(out, folds_after, hints_out)
}

fn vertex_quadrics(pm: &PolyMesh) -> Vec<Quadric> {
    let tm = pm.triangulate();
    let mut q = vec![[0.0; 10]; pm.positions.len()];
    for f in 0..tm.n_faces() {
        let t = tm.triangles[f];
        let a = tm.face_area(f);
        let n = tm.face_normal(f);
        let pq = plane_quadric(n, tm.positions[t[0] as usize], a);
        for &v in &t {
            qadd(&mut q[v as usize], &pq);
        }
    }
    q
}

/// FYM-Q7b: the sheet rule of the fold test (the rule of FYM-Q7's extraction, `extract::closest_on_sheet`). `hints`
/// holds one sheet normal per vertex of the mesh under test: at the start of a reduction the normal of the reference
/// face nearest to the vertex (the extraction and the cleanup put every vertex on its own sheet, so the face it lies
/// on is that sheet; the mesh's own normals are not used: an inverted patch would vouch for itself), summed when two
/// vertices merge. A face is tested against the reference sheet its corners' hints face, within `radius`. `hints`
/// empty = the nearest reference face (the test before FYM-Q7b; `extract.oriented_projection` false, flow solver,
/// guided modes).
#[derive(Clone, Copy)]
pub(crate) struct Sheet<'a> {
    hints: &'a [V3],
    radius: f64,
}

impl Sheet<'_> {
    #[cfg(test)]
    pub(crate) const NONE: Sheet<'static> = Sheet { hints: &[], radius: 0.0 };
    fn on(&self) -> bool {
        !self.hints.is_empty()
    }
}

/// FYM-Q7b: per-vertex sheet hints of `pm` against `reference` (see `Sheet`); radius 2 mean polygon edges.
fn sheet_hints(pm: &PolyMesh, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh) -> (Vec<V3>, f64) {
    let hints: Vec<V3> = pm.positions.iter().map(|&p| reference.closest(p).map(|h| ref_mesh.face_normal(h.prim as usize)).unwrap_or([0.0; 3])).collect();
    let ef = pm.edge_faces();
    let mut keys: Vec<&(u32, u32)> = ef.keys().collect();
    keys.sort_unstable();
    let mel = if keys.is_empty() { 0.0 } else { keys.iter().map(|&&(a, b)| dist(pm.positions[a as usize], pm.positions[b as usize])).sum::<f64>() / keys.len() as f64 };
    (hints, 2.0 * mel)
}

/// The fold test of a face with unit normal `n`, centroid `c` and summed corner hint `hint`.
fn fold_at(n: V3, c: V3, hint: V3, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh, sh: Sheet) -> bool {
    if sh.on() {
        return super::extract::closest_on_sheet(ref_mesh, reference, c, hint, sh.radius).map(|h| dot(n, h.1) < 0.0).unwrap_or(false);
    }
    reference.closest(c).map(|h| dot(n, ref_mesh.face_normal(h.prim as usize)) < 0.0).unwrap_or(false)
}

/// Faces of `pm` turned against the surface normal at their nearest point of `reference` (with `sh`: on their own
/// sheet) (the fold guard compares the count before and after a ring).
fn folds(pm: &PolyMesh, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh, sh: Sheet) -> usize {
    (0..pm.faces.len()).filter(|&f| face_folds(pm, f, reference, ref_mesh, sh)).count()
}

/// The fold test of one face (`folds` counts it over all faces).
fn face_folds(pm: &PolyMesh, f: usize, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh, sh: Sheet) -> bool {
    let corners: &[u32] = &pm.faces[f];
    fold_face(normalize(pm.face_normal_raw(f)), pm.face_centroid(f), corners.iter().map(|&v| if sh.on() { sh.hints[v as usize] } else { [0.0; 3] }), reference, ref_mesh, sh)
}

/// The fold test of a face with unit normal `n`, centroid `c` and per-corner sheet hints `corners` (ignored without
/// `sh`): with `sh`, the own-sheet test (`fold_at` with the summed hint) plus the straddle term (`STRADDLE_COS`).
fn fold_face(n: V3, c: V3, corners: impl Iterator<Item = V3>, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh, sh: Sheet) -> bool {
    if !sh.on() {
        return fold_at(n, c, [0.0; 3], reference, ref_mesh, sh);
    }
    let mode = fold_mode();
    let mut hint = [0.0; 3];
    let mut straddles = false;
    for h in corners {
        hint = add(hint, h);
        straddles |= dot(n, normalize(h)) < STRADDLE_COS;
    }
    if mode != FoldMode::Sheet && straddles {
        return true;
    }
    if mode == FoldMode::Either && fold_at(n, c, hint, reference, ref_mesh, Sheet { hints: &[], radius: 0.0 }) {
        return true;
    }
    fold_at(n, c, hint, reference, ref_mesh, sh)
}

/// FYM-Q7b: a face whose normal is turned against the sheet of one of its corners (cosine below this) spans both
/// walls of a thin part (some corners on the near sheet, some on the far one) and counts as folded: its summed corner
/// hint cancels, so the own-sheet test alone cannot see it (the thin cup of `q7_thin_wall_quads`: 4 such faces after
/// the reduce). -0.5: a crease between two faces of one sheet trips it only above 120 degrees.
const STRADDLE_COS: f64 = -0.5;

/// FYM-Q7b: two vertices whose sheet hints are turned against each other (cosine below `STRADDLE_COS`) lie on opposite
/// walls of a thin part; a ring or diagonal collapse never merges them. The thin cup of `q7_thin_wall_quads`: a rung
/// from the inner to the outer wall merged into a vertex inside the wall (summed hint ~ 0, so no fold test sees it),
/// and the refit then pulled it and its inner neighbours onto the outer wall (7 crossing faces). Off with the
/// diagnostic `FYM_DEBUG_Q7B_FOLD=sheet`.
fn across_wall(ha: V3, hb: V3) -> bool {
    fold_mode() != FoldMode::Sheet && dot(normalize(ha), normalize(hb)) < STRADDLE_COS
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FoldMode {
    /// own sheet + straddling corners (the default)
    Straddle,
    /// own sheet only (`FYM_DEBUG_Q7B_FOLD=sheet`, diagnostic)
    Sheet,
    /// own sheet + straddling corners + the nearest face (`FYM_DEBUG_Q7B_FOLD=either`, diagnostic)
    Either,
}

/// The sheet fold test's variant: the default unless the diagnostic `FYM_DEBUG_Q7B_FOLD` (measurement only) says
/// `sheet` or `either`; read once per process.
fn fold_mode() -> FoldMode {
    static MODE: std::sync::OnceLock<FoldMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("FYM_DEBUG_Q7B_FOLD").as_deref() {
        Ok("sheet") => FoldMode::Sheet,
        Ok("either") => FoldMode::Either,
        _ => FoldMode::Straddle,
    })
}

/// Reduce `pm` to at most `budget` triangles (triangulated count).
pub fn reduce(pm: &PolyMesh, budget: usize, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh) -> (PolyMesh, LodStats) {
    reduce_locked(pm, budget, reference, ref_mesh, None)
}

/// `reduce` with a vertex lock (M4 guides, `rung_candidates`): ring and diagonal collapses keep locked vertices on their
/// line; a collapse joining two different lines is refused (`LodStats::refused_lock`). The QEM fallback ignores locks
/// (it is flagged; the guided driver imprints again after it).
pub fn reduce_locked(pm: &PolyMesh, budget: usize, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh, lock: Option<LockFn>) -> (PolyMesh, LodStats) {
    reduce_guarded(pm, budget, reference, ref_mesh, lock, 0.0)
}

/// `reduce_locked` with the rim guard (`rim_deg` > 0, V-FYMESHER-M4 MUST-3): the vertices of each sharp-edge component
/// of the current mesh (dihedral > `rim_deg`) are locked like a guide line (a rim may coarsen along itself, never move
/// onto a guide line or off its place), in ring collapses, diagonal collapses and their doublet pass.
pub fn reduce_guarded(pm: &PolyMesh, budget: usize, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh, lock: Option<LockFn>, rim_deg: f64) -> (PolyMesh, LodStats) {
    reduce_sheet(pm, budget, reference, ref_mesh, lock, rim_deg, false)
}

/// `reduce_guarded`; with `sheet` (FYM-Q7b, `extract.oriented_projection` on the greedy solver) the fold guard of
/// the ring and diagonal collapses reads the reference on each face's own sheet (`Sheet`), as the extraction does.
pub fn reduce_sheet(pm: &PolyMesh, budget: usize, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh, lock: Option<LockFn>, rim_deg: f64, sheet: bool) -> (PolyMesh, LodStats) {
    // lock lookups are cached per exact position (a vertex keeps its position until it merges)
    let cache: std::cell::RefCell<HashMap<[u64; 3], Option<u32>>> = Default::default();
    let cached = |p: V3| -> Option<u32> {
        let k = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        if let Some(v) = cache.borrow().get(&k) {
            return *v;
        }
        let v = lock.and_then(|l| l(p));
        cache.borrow_mut().insert(k, v);
        v
    };
    let lock: Option<LockFn> = if lock.is_some() { Some(&cached) } else { None };
    let t0 = std::time::Instant::now();
    let mut st = LodStats { budget, tris_in: pm.tri_count(), ..Default::default() };
    let mut cur = pm.clone();
    let mut refused: HashSet<Vec<(u32, u32)>> = HashSet::new();
    // the fold count of `cur`: counted once, then carried (each taken ring returns its result's count; `compact` keeps
    // every face's corners and positions, so the count is that of the compacted mesh)
    let (mut hints, radius) = if sheet && cur.tri_count() > budget { sheet_hints(&cur, reference, ref_mesh) } else { (Vec::new(), 0.0) };
    let mut fold0 = if cur.tri_count() > budget { folds(&cur, reference, ref_mesh, Sheet { hints: &hints, radius }) } else { 0 };
    while cur.tri_count() > budget {
        // FYM-Q6: a cancel checkpoint per step and per tried ring (the loop had none; progress.rs)
        crate::progress::checkpoint();
        st.work.steps += 1;
        st.work.step_faces += cur.faces.len() as u64;
        let q = vertex_quadrics(&cur);
        let tables = StepTables::new(&cur);
        let def0 = tables.total();
        let sh = Sheet { hints: &hints, radius };
        debug_assert_eq!(fold0, folds(&cur, reference, ref_mesh, sh), "carried fold count");
        let ids = step_ids(&cur, lock, rim_deg);
        let mut rs: Vec<(f64, Ring)> = rings(&cur)
            .into_iter()
            .filter(|r| !refused.contains(&r.rungs))
            .map(|r| {
                // cheap pre-cost: sum of rung quadric costs at the cheaper end
                let mut c = 0.0;
                for &(a, b) in &r.rungs {
                    let mut qq = q[a as usize];
                    qadd(&mut qq, &q[b as usize]);
                    let (pa, pb) = (cur.positions[a as usize], cur.positions[b as usize]);
                    c += qeval(&qq, pa).min(qeval(&qq, pb)).min(qeval(&qq, mid(pa, pb))).max(0.0);
                }
                (c / r.quads.len().max(1) as f64, r)
            })
            .collect();
        if st.rings_found_first == 0 {
            st.rings_found_first = rs.len();
        }
        rs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.quads.len().cmp(&b.1.quads.len())));
        let over = cur.tri_count() - budget;
        // prefer rings that do not overshoot far below the budget
        let mut order: Vec<usize> = (0..rs.len()).filter(|&i| 2 * rs[i].1.quads.len() <= over + 2 * budget / 10).collect();
        order.extend((0..rs.len()).filter(|&i| 2 * rs[i].1.quads.len() > over + 2 * budget / 10));
        let mut applied = false;
        for i in order {
            let r = &rs[i].1;
            if let Some(&(a, b)) = r.rungs.iter().find(|&&(a, b)| rung_candidates(cur.positions[a as usize], cur.positions[b as usize], ids[a as usize], ids[b as usize]).is_none()) {
                if std::env::var("FYM_DEBUG_LOCK").is_ok() {
                    let (pa, pb) = (cur.positions[a as usize], cur.positions[b as usize]);
                    eprintln!("lock refused: tris {} ring quads {} rung {:?} {:?} at [{:.3},{:.3},{:.3}] [{:.3},{:.3},{:.3}]", cur.tri_count(), r.quads.len(), ids[a as usize], ids[b as usize], pa[0], pa[1], pa[2], pb[0], pb[1], pb[2]);
                }
                st.refused_lock += 1;
                st.rings_refused += 1;
                refused.insert(r.rungs.clone());
                continue;
            }
            crate::progress::checkpoint();
            st.work.attempts += 1;
            st.work.attempt_ring_quads += r.quads.len() as u64;
            match try_ring(&cur, &tables, r, &q, def0, &ids, fold0, reference, ref_mesh, sh, &mut st.work.attempt_faces) {
                RingTry::Applied(next, f1, h1) => {
                    st.work.step_faces += cur.faces.len() as u64;
                    cur = next;
                    fold0 = f1;
                    hints = h1;
                    st.rings_collapsed += 1;
                    applied = true;
                    refused.clear();
                    break;
                }
                refusal => {
                    if matches!(refusal, RingTry::Topology) {
                        st.refused_topology += 1;
                    } else {
                        st.refused_fold += 1;
                    }
                    st.rings_refused += 1;
                    refused.insert(r.rungs.clone());
                }
            }
        }
        if !applied {
            break;
        }
    }
    // quad-preserving fallback (M3 rework-1, V-FYMESHER-M3 M5): diagonal collapses (a quad's two opposite corners
    // merge; the quad vanishes, its neighbours stay quads) cheapest first, then doublets dissolve
    if cur.tri_count() > budget {
        let (next, n) = diagonal_collapse_sheet(&cur, budget, reference, ref_mesh, lock, rim_deg, hints, radius);
        st.diagonal_collapses = n;
        cur = next;
    }
    if cur.tri_count() > budget {
        st.tri_fallback = true;
        st.fallback_tris_in = cur.tri_count();
        let tm = cur.triangulate();
        let (d, _) = crate::decimate::decimate(&tm, &crate::decimate::DecimateParams { target_faces: budget, ..Default::default() });
        // partial fallback (V-FYMESHER-M3 M5): every quad the QEM left untouched (its 4 corners at their exact
        // positions and its two triangles still there) comes back as that quad; only the collapsed zone is triangles
        let (pm2, restored) = restore_untouched_quads(&cur, &d);
        st.fallback_quads_restored = restored;
        cur = pm2;
    }
    st.tris_out = cur.tri_count();
    st.quads = cur.n_quads();
    st.tris = cur.n_tris();
    st.seconds = t0.elapsed().as_secs_f64();
    (cur, st)
}

/// Merge vertices b into a in every face; faces that degenerate (< 3 distinct corners) are dropped, quads that lose a
/// corner become triangles.
fn merge_vertices(pm: &PolyMesh, map: &HashMap<u32, u32>, skip_face: Option<usize>, pos: Vec<V3>) -> PolyMesh {
    let mut faces = Vec::with_capacity(pm.faces.len());
    for (fi, f) in pm.faces.iter().enumerate() {
        if Some(fi) == skip_face {
            continue;
        }
        let mut g: Vec<u32> = f.iter().map(|v| *map.get(v).unwrap_or(v)).collect();
        g.dedup();
        if g.len() > 1 && g[0] == *g.last().unwrap() {
            g.pop();
        }
        if g.len() < 3 {
            continue;
        }
        faces.push(g);
    }
    PolyMesh { positions: pos, faces }
}

/// Diagonal collapses until `budget` (triangulated count): each quad offers its two diagonals; the cheapest by the
/// summed quadric at the best of (either end, midpoint) is tried first; a collapse that adds a topological defect or a
/// fold (against `reference`), or that would leave a vertex with fewer than 3 faces, is refused. Each pass applies
/// non-touching collapses in cost order, then the costs are recomputed. Returns (mesh, collapses).
pub fn diagonal_collapse(pm: &PolyMesh, budget: usize, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh) -> (PolyMesh, usize) {
    diagonal_collapse_locked(pm, budget, reference, ref_mesh, None)
}

/// `diagonal_collapse` under the lock rules of `rung_candidates`.
pub fn diagonal_collapse_locked(pm: &PolyMesh, budget: usize, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh, lock: Option<LockFn>) -> (PolyMesh, usize) {
    diagonal_collapse_guarded(pm, budget, reference, ref_mesh, lock, 0.0)
}

/// `diagonal_collapse_locked` with the rim guard of `reduce_guarded`.
pub fn diagonal_collapse_guarded(pm: &PolyMesh, budget: usize, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh, lock: Option<LockFn>, rim_deg: f64) -> (PolyMesh, usize) {
    diagonal_collapse_sheet(pm, budget, reference, ref_mesh, lock, rim_deg, Vec::new(), 0.0)
}

/// `diagonal_collapse_guarded` with the sheet rule of the fold guard (`Sheet`; `hints` empty = off).
#[allow(clippy::too_many_arguments)]
fn diagonal_collapse_sheet(pm: &PolyMesh, budget: usize, reference: &crate::bvh::Bvh, ref_mesh: &crate::mesh::TriMesh, lock: Option<LockFn>, rim_deg: f64, mut hints: Vec<V3>, radius: f64) -> (PolyMesh, usize) {
    let mut cur = pm.clone();
    let mut n = 0;
    let mut refused: HashSet<(u32, u32)> = HashSet::new();
    for _pass in 0..10_000 {
        if cur.tri_count() <= budget {
            break;
        }
        let q = vertex_quadrics(&cur);
        // ids from the pass's start: vertex indices stay through the pass (merges keep them; collapses do not touch)
        let ids = step_ids(&cur, lock, rim_deg);
        let mut cand: Vec<(f64, usize, u32, u32, V3)> = Vec::new();
        for (fi, f) in cur.faces.iter().enumerate() {
            if f.len() != 4 {
                continue;
            }
            for (a, b) in [(f[0], f[2]), (f[1], f[3])] {
                if refused.contains(&ekey(a, b)) {
                    continue;
                }
                let mut qq = q[a as usize];
                qadd(&mut qq, &q[b as usize]);
                let (pa, pb) = (cur.positions[a as usize], cur.positions[b as usize]);
                let Some(cs) = rung_candidates(pa, pb, ids[a as usize], ids[b as usize]) else { continue };
                let (best, c) = cs.iter().map(|&p| (p, qeval(&qq, p))).min_by(|x, y| cost_cmp(x.1, y.1)).unwrap();
                // area term: prefer collapsing small quads (keeps the density even when the quadric is flat)
                let area = 0.5 * norm(cur.face_normal_raw(fi));
                cand.push((c.max(0.0) + 1e-3 * area * area, fi, a, b, best));
            }
        }
        if cand.is_empty() {
            break;
        }
        cand.sort_by(|x, y| cost_cmp(x.0, y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        let (mut c0, mut fold0) = (cur.check(), folds(&cur, reference, ref_mesh, Sheet { hints: &hints, radius }));
        let mut touched: HashSet<u32> = HashSet::new();
        let mut applied = 0;
        for &(_, fi, a, b, p) in &cand {
            if cur.tri_count() <= budget {
                break;
            }
            // non-touching within a pass (face indices shift after each applied collapse: re-find the quad)
            let Some(fj) = cur.faces.iter().position(|f| f.len() == 4 && f.contains(&a) && f.contains(&b)) else { continue };
            let f = &cur.faces[fj];
            if f.iter().any(|v| touched.contains(v)) {
                continue;
            }
            // FYM-Q7b: two corners on opposite walls never merge (see `across_wall`)
            if !hints.is_empty() && across_wall(hints[a as usize], hints[b as usize]) {
                refused.insert(ekey(a, b));
                continue;
            }
            let _ = fi;
            let mut pos = cur.positions.clone();
            pos[a as usize] = p;
            let map: HashMap<u32, u32> = HashMap::from([(b, a)]);
            let mut next = merge_vertices(&cur, &map, Some(fj), pos);
            // valence guard: every corner of the vanished quad keeps >= 2 faces (2 = a doublet, dissolved after the pass)
            let vf = next.vertex_faces();
            if cur.faces[fj].iter().filter(|&&v| v != b).any(|&v| vf[v as usize].len() < 2 && !vf[v as usize].is_empty()) {
                refused.insert(ekey(a, b));
                continue;
            }
            let c1 = next.check();
            if !super::cleanup::keeps_topology_check(&c1, &c0) {
                refused.insert(ekey(a, b));
                continue;
            }
            // incremental fold count (FYM-Q3): only the faces with a or b change (the merged ones carry a now)
            // FYM-Q7b: the merged vertex a carries the sum of both sheet hints
            let sh = Sheet { hints: &hints, radius };
            let ha = if sh.on() { add(hints[a as usize], hints[b as usize]) } else { [0.0; 3] };
            let old_f = cur.faces.iter().enumerate().filter(|(_, f)| f.contains(&a) || f.contains(&b)).filter(|(k, _)| face_folds(&cur, *k, reference, ref_mesh, sh)).count();
            let new_f = next
                .faces
                .iter()
                .enumerate()
                .filter(|(_, f)| f.contains(&a))
                .filter(|(k, f)| {
                    let corners = f.iter().map(|&v| if !sh.on() { [0.0; 3] } else if v == a { ha } else { hints[v as usize] });
                    fold_face(normalize(next.face_normal_raw(*k)), next.face_centroid(*k), corners, reference, ref_mesh, sh)
                })
                .count();
            let f1 = (fold0 + new_f).saturating_sub(old_f);
            #[cfg(debug_assertions)]
            {
                let mut hh = hints.clone();
                if sh.on() {
                    hh[a as usize] = ha;
                }
                debug_assert_eq!(f1, folds(&next, reference, ref_mesh, Sheet { hints: &hh, radius }), "incremental fold count (diagonal)");
            }
            if f1 > fold0 {
                refused.insert(ekey(a, b));
                continue;
            }
            for &v in &cur.faces[fj] {
                touched.insert(v);
            }
            next.positions[b as usize] = next.positions[a as usize];
            if !hints.is_empty() {
                hints[a as usize] = ha;
            }
            cur = next;
            c0 = c1;
            fold0 = f1;
            n += 1;
            applied += 1;
        }
        if applied == 0 {
            break;
        }
        // doublets dissolve; a locked (or rim-guarded) vertex stays (flag 2), as in the LOD chain's own doublet pass
        // (V-FYMESHER-M4 MUST-2)
        let ids = step_ids(&cur, lock, rim_deg);
        let mut fl: Vec<u8> = ids.iter().map(|x| if x.is_some() { 2 } else { 0 }).collect();
        super::cleanup::remove_doublets(&mut cur, &mut fl);
    }
    cur.compact();
    (cur, n)
}

/// After a QEM pass on the triangulation of `before`: the triangle mesh `after` as a polygon mesh in which every quad of
/// `before` whose four corners are still vertices at the exact same positions and whose two triangles (either diagonal)
/// are both faces of `after` is a quad again. Returns (mesh, quads restored).
pub fn restore_untouched_quads(before: &PolyMesh, after: &crate::mesh::TriMesh) -> (PolyMesh, usize) {
    let key = |p: V3| -> [u64; 3] { [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()] };
    let mut at: HashMap<[u64; 3], u32> = HashMap::new();
    for (i, p) in after.positions.iter().enumerate() {
        at.entry(key(*p)).or_insert(i as u32);
    }
    // directed triangle (rotation-normalised) -> index
    let norm_tri = |t: [u32; 3]| -> [u32; 3] {
        let k = (0..3).min_by_key(|&i| t[i]).unwrap();
        [t[k], t[(k + 1) % 3], t[(k + 2) % 3]]
    };
    let mut tri_at: HashMap<[u32; 3], usize> = HashMap::new();
    for (i, t) in after.triangles.iter().enumerate() {
        tri_at.insert(norm_tri(*t), i);
    }
    let mut used = vec![false; after.triangles.len()];
    let mut faces: Vec<Vec<u32>> = Vec::new();
    let mut n = 0;
    for f in &before.faces {
        if f.len() != 4 {
            continue;
        }
        let Some(q) = (0..4).map(|i| at.get(&key(before.positions[f[i] as usize])).copied()).collect::<Option<Vec<u32>>>() else { continue };
        for d in 0..2 {
            let [t0, t1] = PolyMesh::quad_split(&q, d);
            if let (Some(&a), Some(&b)) = (tri_at.get(&norm_tri(t0)), tri_at.get(&norm_tri(t1))) {
                if !used[a] && !used[b] {
                    used[a] = true;
                    used[b] = true;
                    faces.push(q.clone());
                    n += 1;
                    break;
                }
            }
        }
    }
    for (i, t) in after.triangles.iter().enumerate() {
        if !used[i] {
            faces.push(t.to_vec());
        }
    }
    let mut out = PolyMesh { positions: after.positions.clone(), faces };
    out.compact();
    (out, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FYM-Q7b: a cube-sphere of radius 1 (`n` x `n` quads per cube face).
    fn quad_ball(n: usize) -> PolyMesh {
        let mut positions: Vec<V3> = Vec::new();
        let mut faces: Vec<Vec<u32>> = Vec::new();
        let mut at: HashMap<[i64; 3], u32> = HashMap::new();
        // cube faces: (axis, sign); grid points on the cube [-1, 1]^3, shared by exact integer key
        for axis in 0..3 {
            for sign in [-1i64, 1] {
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut id = |i: usize, j: usize| -> u32 {
                    let mut k = [0i64; 3];
                    k[axis] = sign * n as i64;
                    k[u] = 2 * i as i64 - n as i64;
                    k[v] = 2 * j as i64 - n as i64;
                    *at.entry(k).or_insert_with(|| {
                        positions.push(normalize([k[0] as f64, k[1] as f64, k[2] as f64]));
                        (positions.len() - 1) as u32
                    })
                };
                for i in 0..n {
                    for j in 0..n {
                        let q = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
                        faces.push(if sign > 0 { q.to_vec() } else { vec![q[0], q[3], q[2], q[1]] });
                    }
                }
            }
        }
        let mut pm = PolyMesh { positions, faces };
        let vol: f64 = pm.triangulate().triangles.iter().map(|t| dot(pm.positions[t[0] as usize], cross(pm.positions[t[1] as usize], pm.positions[t[2] as usize]))).sum();
        if vol < 0.0 {
            for f in &mut pm.faces {
                f.reverse();
            }
        }
        pm
    }

    /// FYM-Q7b: a hollow ball (radius 1 outward, radius 1 - `t` inward).
    fn hollow_ball(t: f64) -> crate::mesh::TriMesh {
        let a = crate::primitives::icosphere(1.0, 4);
        let b = crate::primitives::icosphere(1.0 - t, 4);
        let off = a.positions.len() as u32;
        let mut pos = a.positions.clone();
        pos.extend(b.positions);
        let mut tris = a.triangles.clone();
        tris.extend(b.triangles.iter().map(|t| [t[0] + off, t[2] + off, t[1] + off]));
        crate::mesh::TriMesh::new(pos, tris)
    }

    #[test]
    fn q7b_fold_guard_reads_the_faces_own_sheet() {
        // the quads' centroids sink below the outer sheet by their sagitta (about 0.01 for the larger quads), so the
        // nearest point of the hollow ball (wall 0.012) is on the inner, inward-facing sheet for many of them: the
        // nearest-face test calls those faces folded; the sheet test reads the outer sheet their corners lie on
        let pm = quad_ball(8);
        let rm = hollow_ball(0.012);
        let bvh = crate::bvh::Bvh::from_mesh(&rm);
        let nearest = folds(&pm, &bvh, &rm, Sheet::NONE);
        let (hints, radius) = sheet_hints(&pm, &bvh, &rm);
        let sheet = folds(&pm, &bvh, &rm, Sheet { hints: &hints, radius });
        eprintln!("q7b: {} quads, folded by the nearest face {nearest}, on the own sheet {sheet}", pm.faces.len());
        assert!(nearest * 4 >= pm.faces.len(), "the fixture must show the nearest-sheet misreading: {nearest}");
        assert_eq!(sheet, 0, "no face of the clean ball is folded on its own sheet");
        // a single sheet: hints change nothing (the plain nearest test)
        let one = crate::primitives::icosphere(1.0, 4);
        let ob = crate::bvh::Bvh::from_mesh(&one);
        let (h1, r1) = sheet_hints(&pm, &ob, &one);
        assert_eq!(folds(&pm, &ob, &one, Sheet { hints: &h1, radius: r1 }), folds(&pm, &ob, &one, Sheet::NONE));
    }

    #[test]
    fn q7b_fold_guard_sees_a_face_that_straddles_the_wall() {
        // one corner of a quad pulled through a wall of 0.012 onto the inner sheet: the face still looks out and its
        // summed corner hint (3 out, 1 in) still names the outer sheet, so the own-sheet test alone passes it; the
        // corner's own sheet faces away from the face (the thin cup's reduce made such faces: FYM-Q7b)
        let mut pm = quad_ball(8);
        let rm = hollow_ball(0.012);
        let bvh = crate::bvh::Bvh::from_mesh(&rm);
        let v = pm.faces[0][0] as usize;
        pm.positions[v] = scale(pm.positions[v], 1.0 - 0.012);
        let (hints, radius) = sheet_hints(&pm, &bvh, &rm);
        let sh = Sheet { hints: &hints, radius };
        let n = normalize(pm.face_normal_raw(0));
        assert!(dot(n, normalize(pm.face_centroid(0))) > 0.9, "the face still looks out");
        assert!(dot(n, normalize(hints[v])) < -0.9, "the pulled corner reads the inner sheet");
        assert!(face_folds(&pm, 0, &bvh, &rm, sh), "a face spanning both walls is a fold");
        let others = (0..pm.faces.len()).filter(|&f| !pm.faces[f].contains(&(v as u32))).filter(|&f| face_folds(&pm, f, &bvh, &rm, sh)).count();
        assert_eq!(others, 0, "faces with all corners on the outer sheet stay unfolded");
    }

    #[test]
    fn q7b_ring_collapse_on_a_thin_wall_reduces_like_a_single_sheet() {
        // fine quads (sagitta about 0.0025) are read on the right sheet by both tests; the rings grow them until their
        // centroids sink nearer to the inner sheet (wall 0.012): the nearest test calls those folds and refuses the
        // rings, the sheet test reduces the hollow ball exactly as the single sheet
        let pm = quad_ball(16);
        let rm = hollow_ball(0.012);
        let bvh = crate::bvh::Bvh::from_mesh(&rm);
        let one = crate::primitives::icosphere(1.0, 4);
        let ob = crate::bvh::Bvh::from_mesh(&one);
        let budget = pm.tri_count() / 4;
        let (a, sa) = reduce_sheet(&pm, budget, &bvh, &rm, None, 0.0, true);
        let (_, sn) = reduce_sheet(&pm, budget, &bvh, &rm, None, 0.0, false);
        let (b1, s1) = reduce_sheet(&pm, budget, &ob, &one, None, 0.0, false);
        eprintln!("q7b reduce to {budget}: sheet {sa:?}\n nearest {sn:?}\n single sheet {s1:?}");
        assert!(a.tri_count() <= budget && !sa.tri_fallback, "{sa:?}");
        assert_eq!((sa.rings_collapsed, sa.refused_fold), (s1.rings_collapsed, s1.refused_fold), "the hollow ball reduces like the single sheet");
        assert!(a == b1, "same mesh as the single sheet");
        assert!(sn.refused_fold > sa.refused_fold, "nearest {sn:?} vs sheet {sa:?}");
    }

    /// A closed quad torus with every vertex pushed off the surface by a seeded amount (some faces fold against the
    /// smooth reference torus).
    fn noisy_quad_torus(nu: usize, nv: usize, amp: f64) -> (PolyMesh, PolyMesh) {
        use std::f64::consts::PI;
        let mut smooth = Vec::new();
        let mut noisy = Vec::new();
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        for i in 0..nu {
            let a = 2.0 * PI * i as f64 / nu as f64;
            for j in 0..nv {
                let b = 2.0 * PI * j as f64 / nv as f64;
                let p = [(1.0 + 0.35 * b.cos()) * a.cos(), (1.0 + 0.35 * b.cos()) * a.sin(), 0.35 * b.sin()];
                smooth.push(p);
                let mut q = p;
                if (i * nv + j).is_multiple_of(7) {
                    // through the tube to its far side: the faces around it fold
                    let core = [a.cos(), a.sin(), 0.0];
                    q = add(core, scale(sub(p, core), -0.8));
                }
                for c in &mut q {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    *c += amp * ((x >> 11) as f64 / 9007199254740992.0 - 0.5);
                }
                noisy.push(q);
            }
        }
        let id = |i: usize, j: usize| ((i % nu) * nv + (j % nv)) as u32;
        let faces: Vec<Vec<u32>> = (0..nu).flat_map(|i| (0..nv).map(move |j| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])).collect();
        (PolyMesh { positions: noisy, faces: faces.clone() }, PolyMesh { positions: smooth, faces })
    }

    #[test]
    fn q3_incremental_fold_count_equals_the_full_count() {
        let (pm, smooth) = noisy_quad_torus(36, 14, 0.05);
        let rt = smooth.triangulate();
        let bvh = crate::bvh::Bvh::from_mesh(&rt);
        let f0 = folds(&pm, &bvh, &rt, Sheet::NONE);
        assert!(f0 > 0, "the fixture must have folded faces");
        let q = vertex_quadrics(&pm);
        let ids = vec![None; pm.positions.len()];
        let d0 = defects(&pm);
        let mut checked = 0;
        for r in rings(&pm) {
            if let Some((out, _, fa)) = apply_ring(&pm, &r, &q, d0, &ids, f0, &bvh, &rt, Sheet::NONE) {
                assert_eq!(fa, folds(&out, &bvh, &rt, Sheet::NONE), "incremental fold count differs from the full count");
                checked += 1;
            }
        }
        assert!(checked >= 10, "only {checked} rings applied");
        // the diagonal collapse path: the reduction with the incremental counts gives the same mesh as before is
        // proven on the CLI (byte identity); here: it runs and stays manifold
        let (red, _) = diagonal_collapse(&pm, pm.tri_count() * 3 / 4, &bvh, &rt);
        assert_eq!(defects(&red), 0);
    }

    /// FYM-Q6: `StepTables::defects_after` equals `defects` of the explicitly built result on random local edits
    /// (vertex merges far apart: pinches and non-manifold edges; face deletions: boundaries; flipped faces: inconsistent
    /// edges; appended copies: duplicate faces; moved vertices), so every term of the count is exercised.
    #[test]
    fn q6_defects_after_equals_the_full_count_on_random_edits() {
        let (pm, _) = noisy_quad_torus(12, 8, 0.05);
        let mut tri = pm.clone();
        tri.faces = pm.triangulate().triangles.iter().map(|t| t.to_vec()).collect();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        let (mut changed, mut pinch_cases) = (0, 0);
        for m in [&pm, &tri] {
            let t = StepTables::new(m);
            let nf = m.faces.len();
            for _ in 0..400 {
                let mut old: Vec<usize> = Vec::new();
                let mut new: Vec<(usize, Vec<u32>)> = Vec::new();
                let mut moved: HashMap<u32, V3> = HashMap::new();
                match rnd(4) {
                    0 => {
                        let (u, v) = (rnd(m.positions.len()) as u32, rnd(m.positions.len()) as u32);
                        if u == v {
                            continue;
                        }
                        old = t.vf[u as usize].iter().chain(&t.vf[v as usize]).map(|&f| f as usize).collect();
                        old.sort_unstable();
                        old.dedup();
                        for &fi in &old {
                            let mut g: Vec<u32> = m.faces[fi].iter().map(|&w| if w == u { v } else { w }).collect();
                            g.dedup();
                            if g.len() > 1 && g[0] == *g.last().unwrap() {
                                g.pop();
                            }
                            if g.len() >= 3 {
                                new.push((fi, g));
                            }
                        }
                        if rnd(2) == 0 {
                            moved.insert(v, mid(m.positions[u as usize], m.positions[v as usize]));
                        }
                    }
                    1 => old.push(rnd(nf)),
                    2 => {
                        let f = rnd(nf);
                        old.push(f);
                        new.push((f, m.faces[f].iter().rev().copied().collect()));
                    }
                    _ => new.push((nf, m.faces[rnd(nf)].clone())),
                }
                let mut faces = Vec::new();
                let mut pos = m.positions.clone();
                for (&v, &p) in &moved {
                    pos[v as usize] = p;
                }
                for (fi, f) in m.faces.iter().enumerate() {
                    if old.binary_search(&fi).is_ok() {
                        faces.extend(new.iter().filter(|(s, _)| *s == fi).map(|(_, g)| g.clone()));
                    } else {
                        faces.push(f.clone());
                    }
                }
                faces.extend(new.iter().filter(|(s, _)| *s >= nf).map(|(_, g)| g.clone()));
                let built = PolyMesh { positions: pos, faces };
                let full = defects(&built);
                let mut w = 0;
                assert_eq!(t.defects_after(m, &old, &new, &moved, &mut w), full, "defects_after differs (old {old:?})");
                changed += (full != t.total()) as usize;
                pinch_cases += (built.pinch_vertices().len() != m.pinch_vertices().len()) as usize;
            }
        }
        assert!(changed >= 100 && pinch_cases >= 10, "changed {changed}, pinch cases {pinch_cases}");
    }

    /// FYM-Q6: the ring check without the result mesh takes the same decision, fold count and result as `apply_ring`
    /// on every ring (`try_ring` asserts it in debug builds; here also on meshes with defects, a repeated corner, a
    /// duplicate face, and with the exact threshold sum forced).
    #[test]
    fn q6_fast_ring_check_matches_apply_ring_on_every_ring() {
        let (pm, smooth) = noisy_quad_torus(36, 14, 0.05);
        let rt = smooth.triangulate();
        let bvh = crate::bvh::Bvh::from_mesh(&rt);
        let mut meshes = vec![pm.clone()];
        // a defective variant: a pillow (the same quad, reversed), a face with a repeated corner, a pinched vertex
        // (two faces of a far quad share only one corner with a second copy), a zero-area quad
        let mut bad = pm.clone();
        let f0 = bad.faces[5].clone();
        bad.faces.push(f0.iter().rev().copied().collect());
        let f1 = bad.faces[40].clone();
        bad.faces[40] = vec![f1[0], f1[1], f1[1], f1[2], f1[3]];
        let f2 = bad.faces[200].clone();
        let c = bad.positions[f2[0] as usize];
        bad.positions[f2[1] as usize] = c;
        bad.positions[f2[2] as usize] = c;
        meshes.push(bad);
        // thin tori: collapsing a ring across the 3-quad direction leaves faces on both sides of the same edges
        // (refused: non-manifold / duplicate faces)
        meshes.push(noisy_quad_torus(12, 3, 0.05).0);
        meshes.push(noisy_quad_torus(3, 10, 0.05).0);
        meshes.push(noisy_quad_torus(4, 4, 0.05).0);
        let mut taken = 0;
        let mut refused = 0;
        for m in &meshes {
            let q = vertex_quadrics(m);
            let ids = vec![None; m.positions.len()];
            let d0 = defects(m);
            let f0 = folds(m, &bvh, &rt, Sheet::NONE);
            for exact in [false, true] {
                let mut t = StepTables::new(m);
                t.force_exact = exact;
                assert_eq!(t.total(), d0);
                for r in rings(m) {
                    let mut w = 0;
                    let reference = apply_ring(m, &r, &q, d0, &ids, f0, &bvh, &rt, Sheet::NONE);
                    match try_ring(m, &t, &r, &q, d0, &ids, f0, &bvh, &rt, Sheet::NONE, &mut w) {
                        RingTry::Topology => {
                            assert!(reference.is_none());
                            refused += 1;
                        }
                        RingTry::Fold => {
                            assert!(reference.as_ref().is_some_and(|x| x.2 > f0));
                            refused += 1;
                        }
                        RingTry::Applied(out, fa, _) => {
                            let (m_ref, _, f_ref) = reference.expect("taken by try_ring, refused by apply_ring");
                            assert!(out == m_ref && fa == f_ref && fa <= f0);
                            taken += 1;
                        }
                    }
                }
            }
        }
        assert!(taken >= 20 && refused >= 4, "taken {taken} refused {refused}");
    }

    /// POLISH19: a face with fewer than 3 corners (`tri_count` and `dirty` already allow them) triangulates to nothing;
    /// an empty face used to underflow `n - 1` in `split_face`.
    #[test]
    fn polish19_split_face_survives_degenerate_faces() {
        for f in [&[][..], &[7][..], &[7, 8][..]] {
            let mut out: Vec<[u32; 3]> = Vec::new();
            split_face(f, 0, &mut out);
            assert!(out.is_empty(), "face {f:?} gave {out:?}");
        }
        let mut out = Vec::new();
        split_face(&[0, 1, 2, 3, 4], 0, &mut out);
        assert_eq!(out, vec![[0, 1, 2], [0, 2, 3], [0, 3, 4]]);
    }

    /// POLISH19: the candidate / ring cost orders never panic on NaN (NaN positions give NaN costs) and are exactly
    /// `partial_cmp` otherwise; NaN sorts last.
    #[test]
    fn polish19_cost_order_is_total_and_nan_last() {
        use std::cmp::Ordering::*;
        assert_eq!(cost_cmp(1.0, 2.0), Less);
        assert_eq!(cost_cmp(2.0, 1.0), Greater);
        assert_eq!(cost_cmp(-0.0, 0.0), Equal);
        assert_eq!(cost_cmp(f64::NAN, 1.0), Greater);
        assert_eq!(cost_cmp(1.0, f64::NAN), Less);
        assert_eq!(cost_cmp(f64::NAN, f64::NAN), Equal);
        let (best, _) = [([0.0; 3], f64::NAN), ([1.0; 3], 3.0), ([2.0; 3], 2.0)].into_iter().min_by(|x, y| cost_cmp(x.1, y.1)).unwrap();
        assert_eq!(best, [2.0; 3]);
        let all_nan = [([5.0; 3], f64::NAN), ([6.0; 3], f64::NAN)];
        assert_eq!(all_nan.into_iter().min_by(|x, y| cost_cmp(x.1, y.1)).unwrap().0, [5.0; 3]);
    }
}
