//! S6 (route A): lattice extraction.
//!
//! Every working-copy edge whose integer offset is zero joins two vertices that round to the same lattice point. Those
//! edges are collapsed (link condition checked, so the mesh stays a 2-manifold with its orientation; a refused
//! collapse leaves a small extra face instead of a non-manifold vertex). The survivors are the quad vertices, placed at
//! their lattice point and projected onto the working copy. What is left are lattice triangles: half-quads whose
//! diagonal has the offset (+-1, +-1). Pairs of triangles across such a diagonal become quads (then any other pair
//! that makes a good quad, greedily). This replaces Instant Meshes' graph extraction (PAPERS #3) by the collapse view of
//! QuadriFlow's extraction (PAPERS #4); written for fymesher.

use super::offsets::Offsets;
use super::poly::PolyMesh;
use super::posfield::{PosField, Snap};
use crate::bvh::Bvh;
use crate::math::*;
use crate::mesh::{ekey, TriMesh};
use serde::Serialize;
use std::collections::HashMap;

/// A triangle mesh that supports edge collapses (dead faces stay in place).
#[derive(Clone, Debug, Default)]
pub struct DynTri {
    pub pos: Vec<V3>,
    pub faces: Vec<[u32; 3]>,
    pub alive: Vec<bool>,
    pub vf: Vec<Vec<u32>>,
}

impl DynTri {
    pub fn new(m: &TriMesh) -> Self {
        let mut vf = vec![Vec::new(); m.n_verts()];
        for (f, t) in m.triangles.iter().enumerate() {
            for &v in t {
                vf[v as usize].push(f as u32);
            }
        }
        DynTri { pos: m.positions.clone(), faces: m.triangles.clone(), alive: vec![true; m.n_faces()], vf }
    }
    pub fn faces_of(&self, v: u32) -> impl Iterator<Item = u32> + '_ {
        self.vf[v as usize].iter().copied().filter(move |&f| self.alive[f as usize])
    }
    pub fn neighbors(&self, v: u32) -> Vec<u32> {
        let mut n: Vec<u32> = self.faces_of(v).flat_map(|f| self.faces[f as usize]).filter(|&x| x != v).collect();
        n.sort_unstable();
        n.dedup();
        n
    }
    pub fn faces_with(&self, u: u32, v: u32) -> Vec<u32> {
        let mut out: Vec<u32> = self.faces_of(u).filter(|&f| self.faces[f as usize].contains(&v)).collect();
        out.sort_unstable();
        out.dedup();
        out
    }
    pub fn is_boundary_vertex(&self, v: u32) -> bool {
        self.neighbors(v).iter().any(|&w| self.faces_with(v, w).len() == 1)
    }
    /// Topological check for collapsing u into v (link condition + boundary rules + no tiny closed component).
    pub fn can_collapse(&self, u: u32, v: u32) -> bool {
        let fuv = self.faces_with(u, v);
        if fuv.is_empty() || fuv.len() > 2 {
            return false;
        }
        let mut opp: Vec<u32> = fuv.iter().map(|&f| *self.faces[f as usize].iter().find(|&&x| x != u && x != v).unwrap()).collect();
        opp.sort_unstable();
        opp.dedup();
        if opp.len() != fuv.len() {
            return false;
        }
        let (nu, nv) = (self.neighbors(u), self.neighbors(v));
        let common: Vec<u32> = nu.iter().copied().filter(|x| nv.binary_search(x).is_ok()).collect();
        if common != opp {
            return false;
        }
        if fuv.len() == 2 && self.is_boundary_vertex(u) && self.is_boundary_vertex(v) {
            return false;
        }
        let mut uni: Vec<u32> = nu.iter().chain(nv.iter()).copied().filter(|&x| x != u && x != v).collect();
        uni.sort_unstable();
        uni.dedup();
        uni.len() > 2
    }
    /// Collapse u into v (call `can_collapse` first).
    pub fn collapse(&mut self, u: u32, v: u32) {
        let fs: Vec<u32> = self.faces_of(u).collect();
        for f in fs {
            let t = &mut self.faces[f as usize];
            if t.contains(&v) {
                self.alive[f as usize] = false;
            } else {
                for x in t.iter_mut() {
                    if *x == u {
                        *x = v;
                    }
                }
                self.vf[v as usize].push(f);
            }
        }
        self.vf[u as usize].clear();
    }
    pub fn face_normal(&self, f: usize) -> V3 {
        let t = self.faces[f];
        normalize(tri_normal_raw(self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]))
    }
    pub fn alive_tris(&self) -> Vec<[u32; 3]> {
        (0..self.faces.len()).filter(|&f| self.alive[f]).map(|f| self.faces[f]).collect()
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ExtractStats {
    pub zero_edges: usize,
    pub collapsed: usize,
    pub refused: usize,
    pub clusters: usize,
    pub lattice_tris: usize,
    pub flipped_before_fix: usize,
    pub untangle_moves: usize,
    pub flipped_after_untangle: usize,
    pub flip_fix_collapses: usize,
    pub flipped_after_fix: usize,
    pub degenerate_dropped: usize,
    pub paired_lattice: usize,
    pub paired_geometric: usize,
    pub quads: usize,
    pub tris: usize,
    pub seconds: f64,
    /// FYM-D4: vertices whose lattice point was not finite (left out of their cluster's position; absent when 0).
    #[serde(skip_serializing_if = "is_zero")]
    pub nonfinite_points: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

fn snap_rank(s: Snap) -> u8 {
    match s {
        Snap::Point => 2,
        Snap::Line(_) => 1,
        Snap::None => 0,
    }
}

/// Normal of the working surface nearest p.
pub fn surface_normal(work: &TriMesh, bvh: &Bvh, p: V3) -> (V3, V3) {
    match bvh.closest(p) {
        Some(h) => (h.point, work.face_normal(h.prim as usize)),
        None => (p, [0.0, 0.0, 0.0]),
    }
}

/// FYM-Q7: the nearest face counts as the OTHER sheet when its normal points away from the sheet normal (cos < 0).
/// Measured against -0.5 (120 degrees): -0.5 kept fandisk@750 / rocker-arm@2500 byte-identical but left 21.9 % instead
/// of 10.0 % self-intersecting faces on the scan bust at 2500 (the inner sheet the close stage makes is a smoothed voxel
/// staircase whose normals stray far from the outer sheet's opposite): docs/status/FYM-Q7.md.
pub const OTHER_SHEET_COS: f64 = 0.0;
/// FYM-Q7bv (GLM-LE2-3): minimum sheet-hint norm before attempting an oriented search. Summed unit normals that cancel
/// to floating-point rounding noise (e.g. a cluster straddling a razor crest or opposing walls) fall back to the
/// plain nearest point instead of normalising noise.
pub const MIN_SHEET_HINT_NORM: f64 = 1e-6;

/// `closest_on_sheet` with the face normals read from the BVH's own triangles (callers that hold no `TriMesh`).
pub fn sheet_closest(bvh: &Bvh, p: V3, n: V3, radius: f64) -> Option<V3> {
    let h = bvh.closest(p)?;
    let fnrm = match bvh.prim(h.prim) {
        crate::bvh::Prim::Tri(a, b, c) => normalize(tri_normal_raw(a, b, c)),
        crate::bvh::Prim::Seg(..) => return Some(h.point),
    };
    if norm(n) <= MIN_SHEET_HINT_NORM || dot(fnrm, n) >= OTHER_SHEET_COS * norm(n) {
        return Some(h.point);
    }
    Some(bvh.closest_oriented(p, n, 0.0, radius * radius).map(|o| o.point).unwrap_or(h.point))
}

/// FYM-Q7: closest point of the working surface to `p` on the sheet whose normal agrees with `n` (the normal of the
/// working-copy vertices the point stands for). The plain nearest point is kept unless its face turns away from `n`
/// (`OTHER_SHEET_COS`), so a single-sheet surface without another face turned > 90 degrees within `radius` gives the
/// old point; only when the nearest face looks the other way (the far side of a thin wall, a double shell, or a
/// self-approaching fold-back within `radius`) the nearest face that agrees (cos >= 0) within `radius` is taken instead
/// (`Bvh::closest_oriented`), else the plain nearest point. Returns the point and the normal of its face.
pub fn closest_on_sheet(work: &TriMesh, bvh: &Bvh, p: V3, n: V3, radius: f64) -> Option<(V3, V3)> {
    let h = bvh.closest(p)?;
    let fnrm = work.face_normal(h.prim as usize);
    if norm(n) <= MIN_SHEET_HINT_NORM || dot(fnrm, n) >= OTHER_SHEET_COS * norm(n) {
        return Some((h.point, fnrm));
    }
    match bvh.closest_oriented(p, n, 0.0, radius * radius) {
        Some(o) => Some((o.point, work.face_normal(o.prim as usize))),
        None => Some((h.point, fnrm)),
    }
}

/// Quality of the quad (a, b, c, d): min over corners of sin(angle), 0 when a corner is reflex or the two triangles fold
/// by more than `fold_deg`.
pub fn quad_quality(p: [V3; 4], fold_deg: f64) -> f64 {
    let n0 = normalize(tri_normal_raw(p[0], p[1], p[2]));
    let n1 = normalize(tri_normal_raw(p[0], p[2], p[3]));
    let m0 = normalize(tri_normal_raw(p[0], p[1], p[3]));
    let m1 = normalize(tri_normal_raw(p[1], p[2], p[3]));
    let cf = fold_deg.to_radians().cos();
    if dot(n0, n1) < cf && dot(m0, m1) < cf {
        return 0.0;
    }
    let nq = normalize(add(add(n0, n1), add(m0, m1)));
    let mut q = 1.0f64;
    for i in 0..4 {
        let (a, b, c) = (p[(i + 3) % 4], p[i], p[(i + 1) % 4]);
        let (u, v) = (normalize(sub(c, b)), normalize(sub(a, b)));
        let s = dot(cross(u, v), nq);
        if s <= 0.0 {
            return 0.0;
        }
        q = q.min(s);
    }
    q
}

/// Merge two triangles across their shared edge into a quad (None if they do not share exactly one edge in opposite
/// directions).
pub fn merge_tris(t1: [u32; 3], t2: [u32; 3]) -> Option<[u32; 4]> {
    for i in 0..3 {
        let (a, b, c) = (t1[i], t1[(i + 1) % 3], t1[(i + 2) % 3]);
        for j in 0..3 {
            if t2[j] == b && t2[(j + 1) % 3] == a {
                let d = t2[(j + 2) % 3];
                if d == c {
                    return None;
                }
                return Some([a, d, b, c]);
            }
        }
    }
    None
}

/// Greedy pairing of a triangle soup (manifold) into quads. `lattice_diag(a, b)` says whether edge (a, b) is a lattice
/// diagonal. Returns faces and (lattice pairs, geometric pairs).
pub fn pair_triangles(pos: &[V3], tris: &[[u32; 3]], lattice_diag: &dyn Fn(u32, u32) -> bool, min_quality: f64, fold_deg: f64) -> (Vec<Vec<u32>>, usize, usize) {
    pair_triangles_keep(pos, tris, lattice_diag, &|_, _| false, min_quality, fold_deg)
}

/// `pair_triangles` that never pairs across an edge for which `keep` is true (FYM-G1q: a pinned guide edge stays an
/// edge of the output instead of becoming a quad's diagonal).
pub fn pair_triangles_keep(pos: &[V3], tris: &[[u32; 3]], lattice_diag: &dyn Fn(u32, u32) -> bool, keep: &dyn Fn(u32, u32) -> bool, min_quality: f64, fold_deg: f64) -> (Vec<Vec<u32>>, usize, usize) {
    let mut ef: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (i, t) in tris.iter().enumerate() {
        for k in 0..3 {
            ef.entry(ekey(t[k], t[(k + 1) % 3])).or_default().push(i as u32);
        }
    }
    let mut cand: Vec<(f64, u32, u32, bool)> = Vec::new();
    let mut keys: Vec<&(u32, u32)> = ef.keys().collect();
    keys.sort_unstable();
    for k in keys {
        let fs = &ef[k];
        if fs.len() != 2 || keep(k.0, k.1) {
            continue;
        }
        let (t1, t2) = (tris[fs[0] as usize], tris[fs[1] as usize]);
        let Some(q) = merge_tris(t1, t2) else { continue };
        let qq = quad_quality([pos[q[0] as usize], pos[q[1] as usize], pos[q[2] as usize], pos[q[3] as usize]], fold_deg);
        let diag = lattice_diag(k.0, k.1);
        let thr = if diag { 0.5 * min_quality } else { min_quality };
        if qq < thr {
            continue;
        }
        cand.push((qq + if diag { 1.0 } else { 0.0 }, fs[0], fs[1], diag));
    }
    cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut used = vec![false; tris.len()];
    let mut out: Vec<Vec<u32>> = Vec::new();
    let (mut nl, mut ng) = (0, 0);
    for (_, a, b, diag) in cand {
        if used[a as usize] || used[b as usize] {
            continue;
        }
        used[a as usize] = true;
        used[b as usize] = true;
        out.push(merge_tris(tris[a as usize], tris[b as usize]).unwrap().to_vec());
        if diag {
            nl += 1;
        } else {
            ng += 1;
        }
    }
    for (i, t) in tris.iter().enumerate() {
        if !used[i] {
            out.push(t.to_vec());
        }
    }
    (out, nl, ng)
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ExtractParams {
    pub collapse_passes: usize,
    pub flip_fix_rounds: usize,
    pub untangle_iters: usize,
    pub pair_min_quality: f64,
    pub pair_fold_deg: f64,
    /// FYM-Q7: project lattice points (cluster positions, untangle moves) and look up the reference normal of the flip
    /// test on the sheet whose normal agrees with the cluster's vertex normals (`closest_on_sheet`). Off = the plain
    /// nearest point (before FYM-Q7: on thin walls and double shells a quad vertex landed on the other sheet).
    /// FYM-Q7f: off by default (an edge-case win, e.g. open foliage cards shelled by `close` lost 4.6 dB of visible
    /// error with it); `--params '{"extract":{"oriented_projection":true}}'` turns it on.
    pub oriented_projection: bool,
    /// FYM-Q8 (default on): when the extraction of a closed, outward working copy comes out inside-out (negative signed
    /// volume: a wall thinner than the quad spacing crossed by the nearest-point projection, e.g. t10k-53858-vase at
    /// 400 / 150 / 60 triangles), the chain runs again with the oriented projection. Other inputs are untouched. Left
    /// out of the JSON while true (the default).
    #[serde(skip_serializing_if = "is_true")]
    pub oriented_if_inverted: bool,
    /// FYM-Q8 (opt-in, default off): the oriented projection from the start on every closed, consistently wound
    /// working copy. Measured (docs/API.md FYM-Q8): large wins on thin shells and generated double shells, losses on
    /// a multi-part game prop and a closed scan; left out of the JSON while false.
    #[serde(skip_serializing_if = "is_false")]
    pub oriented_closed: bool,
    /// FYM-FIX261 (set by the pipeline, not a user parameter): the mirror plane of a half-mode run. `work` is then the
    /// positive half, open along the plane: a cluster holding a vertex of that cut edge stays on the plane.
    #[serde(skip)]
    pub seam: Option<super::guided::Plane>,
}

fn is_true(b: &bool) -> bool {
    *b
}

fn is_false(b: &bool) -> bool {
    !*b
}
impl Default for ExtractParams {
    fn default() -> Self {
        ExtractParams { collapse_passes: 12, flip_fix_rounds: 4, untangle_iters: 10, pair_min_quality: 0.35, pair_fold_deg: 40.0, oriented_projection: false, oriented_if_inverted: true, oriented_closed: false, seam: None }
    }
}

/// How far off the surface, in lattice spacings, a seam point may be put.
const SEAM_OFF_SCALE: f64 = 0.1;

/// The edges of the half mesh `work` on its cut: open, with both ends on the plane.
fn cut_edges(work: &TriMesh, pl: &super::guided::Plane) -> Vec<(u32, u32)> {
    let mut n: std::collections::BTreeMap<(u32, u32), u32> = std::collections::BTreeMap::new();
    for t in &work.triangles {
        for k in 0..3 {
            *n.entry(ekey(t[k], t[(k + 1) % 3])).or_default() += 1;
        }
    }
    let on = |v: u32| pl.d(work.positions[v as usize]) == 0.0;
    n.into_iter().filter(|&((a, b), c)| c == 1 && on(a) && on(b)).map(|(e, _)| e).collect()
}

/// Which end (seam, snap rank) of a flip-fix collapse survives with its position: Some(true) = a, Some(false) = b. A
/// seam vertex beats a free one, then the stronger snap wins; None when a free corner meets a weaker seam vertex, as
/// either survivor would lose the corner or the seam.
fn collapse_order(a: (bool, u8), b: (bool, u8)) -> Option<bool> {
    let (seam, free) = if a.0 { (a, b) } else { (b, a) };
    if seam.0 && !free.0 && free.1 >= 2 && free.1 > seam.1 {
        return None;
    }
    Some(a > b)
}

/// Lattice extraction. Returns the quad-dominant mesh and, per output vertex, whether it carries a feature snap.
pub fn extract(work: &TriMesh, work_bvh: &Bvh, pf: &PosField, off: &Offsets, snap: &[Snap], p: &ExtractParams) -> (PolyMesh, Vec<u8>, ExtractStats) {
    let t0 = std::time::Instant::now();
    let mut st = ExtractStats::default();
    let mut dt = DynTri::new(work);
    let nv = work.n_verts();
    let mut rep: Vec<u32> = (0..nv as u32).collect();
    fn find(rep: &mut [u32], mut x: u32) -> u32 {
        while rep[x as usize] != x {
            rep[x as usize] = rep[rep[x as usize] as usize];
            x = rep[x as usize];
        }
        x
    }
    let mut rank: Vec<u8> = snap.iter().map(|&s| snap_rank(s)).collect();
    let zero: Vec<(u32, u32)> = off.edges.iter().zip(&off.d).filter(|(_, d)| **d == [0, 0]).map(|(e, _)| *e).collect();
    st.zero_edges = zero.len();
    let mut done = vec![false; zero.len()];
    for _ in 0..p.collapse_passes {
        let mut progress = false;
        for (i, &(a, b)) in zero.iter().enumerate() {
            if done[i] {
                continue;
            }
            let (ra, rb) = (find(&mut rep, a), find(&mut rep, b));
            if ra == rb {
                done[i] = true;
                continue;
            }
            // the survivor is the stronger snap (a corner beats a crease beats a free vertex)
            let (u, v) = if rank[ra as usize] > rank[rb as usize] { (rb, ra) } else { (ra, rb) };
            if dt.can_collapse(u, v) {
                dt.collapse(u, v);
                rep[u as usize] = v;
                rank[v as usize] = rank[v as usize].max(rank[u as usize]);
                st.collapsed += 1;
                done[i] = true;
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    st.refused = done.iter().filter(|&&d| !d).count();
    // cluster positions: mean lattice point of the members with the strongest snap
    let mut acc: HashMap<u32, (V3, f64, u8)> = HashMap::new();
    for v in 0..nv as u32 {
        let r = find(&mut rep, v);
        // FYM-D4: a non-finite lattice point (the position field on zero-area work faces) never moves a cluster:
        // it is left out of the mean; a cluster without a finite member keeps its work-mesh position
        if !pf.o[v as usize].iter().all(|x| x.is_finite()) {
            st.nonfinite_points += 1;
            continue;
        }
        let rk = snap_rank(snap[v as usize]);
        let e = acc.entry(r).or_insert(([0.0; 3], 0.0, 0));
        if rk > e.2 {
            *e = ([0.0; 3], 0.0, rk);
        }
        if rk == e.2 {
            e.0 = add(e.0, pf.o[v as usize]);
            e.1 += 1.0;
        }
    }
    // FYM-Q7: the cluster's sheet normal (sum of its members' vertex normals): the projections below stay on that sheet
    let mut cn: Vec<V3> = vec![[0.0; 3]; nv];
    if p.oriented_projection {
        for v in 0..nv as u32 {
            let r = find(&mut rep, v) as usize;
            cn[r] = add(cn[r], pf.n[v as usize]);
        }
    }
    let radius = 2.0 * pf.scale;
    // FYM-FIX261: per cluster, whether it holds a vertex of the half mesh's cut edge (a surface vertex that only touches
    // the mirror plane is none)
    let cut = p.seam.map(|pl| cut_edges(work, &pl)).unwrap_or_default();
    let mut seam = vec![false; nv];
    for &(a, b) in &cut {
        for v in [a, b] {
            seam[find(&mut rep, v) as usize] = true;
        }
    }
    let cut_bvh = Bvh::from_segments(&cut.iter().map(|&(a, b)| (work.positions[a as usize], work.positions[b as usize])).collect::<Vec<_>>());
    let project_free = |q: V3, n: V3| -> V3 {
        if p.oriented_projection {
            closest_on_sheet(work, work_bvh, q, n, radius).map(|h| h.0).unwrap_or(q)
        } else {
            work_bvh.closest(q).map(|h| h.point).unwrap_or(q)
        }
    };
    // a seam point: the nearest surface point of its projection, put back on the plane; where that leaves the surface (a
    // sheet oblique to the plane), the nearest point of the cut edge
    let project = |q: V3, n: V3, on_seam: bool| -> V3 {
        match p.seam {
            Some(pl) if on_seam => {
                let s = pl.project(project_free(pl.project(q), n));
                if work_bvh.closest(s).is_some_and(|h| h.dist2.sqrt() <= SEAM_OFF_SCALE * pf.scale) {
                    s
                } else {
                    cut_bvh.closest(pl.project(q)).map(|h| pl.project(h.point)).unwrap_or(s)
                }
            }
            _ => project_free(q, n),
        }
    };
    for (&r, &(s, w, _)) in &acc {
        let p0 = scale(s, 1.0 / w);
        dt.pos[r as usize] = project(p0, cn[r as usize], seam[r as usize]);
    }
    // a seam cluster without a finite member keeps its work-mesh position, which can be off the plane
    for r in 0..nv {
        if seam[r] && !acc.contains_key(&(r as u32)) {
            dt.pos[r] = project(dt.pos[r], cn[r], true);
        }
    }
    st.clusters = acc.len();
    // flip / degenerate fix on the collapsed triangles
    // FYM-FIX332: zero area is judged against the model's size (the former bound at a unit diagonal)
    let zero_area = 1e-14 * work.bbox_diag().powi(2);
    let is_bad = |dt: &DynTri, f: usize| -> bool {
        let t = dt.faces[f];
        let raw = tri_normal_raw(dt.pos[t[0] as usize], dt.pos[t[1] as usize], dt.pos[t[2] as usize]);
        if norm(raw) <= zero_area {
            return true;
        }
        let c = scale(add(add(dt.pos[t[0] as usize], dt.pos[t[1] as usize]), dt.pos[t[2] as usize]), 1.0 / 3.0);
        let n = if p.oriented_projection {
            let nref = add(add(cn[t[0] as usize], cn[t[1] as usize]), cn[t[2] as usize]);
            closest_on_sheet(work, work_bvh, c, nref, radius).map(|h| h.1).unwrap_or([0.0; 3])
        } else {
            surface_normal(work, work_bvh, c).1
        };
        dot(normalize(raw), n) < 0.0
    };
    st.flipped_before_fix = (0..dt.faces.len()).filter(|&f| dt.alive[f] && is_bad(&dt, f)).count();
    // untangle first: umbrella smoothing of the flipped faces' vertices (and their rings), projected onto the surface;
    // corner-snapped vertices stay
    for _ in 0..p.untangle_iters {
        let bad: Vec<usize> = (0..dt.faces.len()).filter(|&f| dt.alive[f] && is_bad(&dt, f)).collect();
        if bad.is_empty() {
            break;
        }
        let mut movers: Vec<u32> = Vec::new();
        for &f in &bad {
            for &v in &dt.faces[f] {
                movers.push(v);
                movers.extend(dt.neighbors(v));
            }
        }
        movers.sort_unstable();
        movers.dedup();
        let old = dt.pos.clone();
        for &v in &movers {
            if rank[v as usize] >= 2 {
                continue;
            }
            let nb = dt.neighbors(v);
            if nb.is_empty() {
                continue;
            }
            let mut c = [0.0; 3];
            for &u in &nb {
                c = add(c, old[u as usize]);
            }
            let c = scale(c, 1.0 / nb.len() as f64);
            dt.pos[v as usize] = project(c, cn[v as usize], seam[v as usize]);
        }
        st.untangle_moves += movers.len();
    }
    st.flipped_after_untangle = (0..dt.faces.len()).filter(|&f| dt.alive[f] && is_bad(&dt, f)).count();
    for _ in 0..p.flip_fix_rounds {
        let bad: Vec<usize> = (0..dt.faces.len()).filter(|&f| dt.alive[f] && is_bad(&dt, f)).collect();
        if bad.is_empty() {
            break;
        }
        let mut any = false;
        for f in bad {
            if !dt.alive[f] || !is_bad(&dt, f) {
                continue;
            }
            let t = dt.faces[f];
            let mut es: Vec<(f64, u32, u32)> = (0..3).map(|k| (dist2(dt.pos[t[k] as usize], dt.pos[t[(k + 1) % 3] as usize]), t[k], t[(k + 1) % 3])).collect();
            es.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            for (_, a, b) in es {
                let Some((u, v)) = collapse_order((seam[a as usize], rank[a as usize]), (seam[b as usize], rank[b as usize])).map(|swap| if swap { (b, a) } else { (a, b) }) else { continue };
                if dt.can_collapse(u, v) {
                    // refuse when the collapse would flip another face
                    let old = dt.pos[u as usize];
                    let fs: Vec<u32> = dt.faces_of(u).filter(|&g| !dt.faces[g as usize].contains(&v)).collect();
                    let before: Vec<bool> = fs.iter().map(|&g| is_bad(&dt, g as usize)).collect();
                    dt.pos[u as usize] = dt.pos[v as usize];
                    let worse = fs.iter().zip(&before).any(|(&g, &b0)| !b0 && is_bad(&dt, g as usize));
                    dt.pos[u as usize] = old;
                    if worse {
                        continue;
                    }
                    dt.collapse(u, v);
                    st.flip_fix_collapses += 1;
                    any = true;
                    break;
                }
            }
        }
        if !any {
            break;
        }
    }
    st.flipped_after_fix = (0..dt.faces.len()).filter(|&f| dt.alive[f] && is_bad(&dt, f)).count();
    let tris = dt.alive_tris();
    st.lattice_tris = tris.len();
    // lattice diagonals: offsets (+-1, +-1) between two clusters
    let mut diag: HashMap<(u32, u32), bool> = HashMap::new();
    for (e, d) in off.edges.iter().zip(&off.d) {
        let (a, b) = (find(&mut rep, e.0), find(&mut rep, e.1));
        if a != b {
            let is_d = d[0].abs() == 1 && d[1].abs() == 1;
            let en = diag.entry(ekey(a, b)).or_insert(is_d);
            *en = *en && is_d;
        }
    }
    // FYM-G1q: edges between clusters joined by a pinned guide edge (`offsets::lock_across`) are kept
    let mut keep_e: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
    for (i, e) in off.edges.iter().enumerate() {
        if off.locked.get(i).copied().unwrap_or(0) != 0 {
            let (a, b) = (find(&mut rep, e.0), find(&mut rep, e.1));
            if a != b {
                keep_e.insert(ekey(a, b));
            }
        }
    }
    let (faces, nl, ng) = pair_triangles_keep(&dt.pos, &tris, &|a, b| diag.get(&ekey(a, b)).copied().unwrap_or(false), &|a, b| keep_e.contains(&ekey(a, b)), p.pair_min_quality, p.pair_fold_deg);
    st.paired_lattice = nl;
    st.paired_geometric = ng;
    let mut pm = PolyMesh { positions: dt.pos.clone(), faces };
    // feature flag per vertex, carried through compaction
    let flags_full: Vec<u8> = (0..nv).map(|v| rank[v]).collect();
    let mut map = vec![u32::MAX; pm.positions.len()];
    let mut pos = Vec::new();
    let mut flags = Vec::new();
    for f in &mut pm.faces {
        for v in f.iter_mut() {
            if map[*v as usize] == u32::MAX {
                map[*v as usize] = pos.len() as u32;
                pos.push(pm.positions[*v as usize]);
                flags.push(flags_full[*v as usize]);
            }
            *v = map[*v as usize];
        }
    }
    pm.positions = pos;
    st.quads = pm.n_quads();
    st.tris = pm.n_tris();
    st.seconds = t0.elapsed().as_secs_f64();
    (pm, flags, st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1q_pairing_keeps_a_kept_edge() {
        let pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let tris = [[0, 1, 2], [0, 2, 3]];
        let (f, _, _) = pair_triangles(&pos, &tris, &|_, _| true, 0.1, 50.0);
        assert_eq!(f.len(), 1, "a square of two triangles pairs into one quad");
        let (f, _, _) = pair_triangles_keep(&pos, &tris, &|_, _| true, &|a, b| ekey(a, b) == (0, 2), 0.1, 50.0);
        assert_eq!(f.len(), 2, "the kept edge (0,2) is not a diagonal");
    }

    // FYM-STR2 (AUD2b survivor Q3, `quad_quality`): a quad with a reflex corner has quality 0, also when the corner
    // is only slightly reflex (sin = -0.1); a convex quad has quality = its smallest corner sine.
    #[test]
    fn str2_quad_quality_is_zero_for_a_reflex_corner() {
        let slightly = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [1.0, 0.9, 0.0]]; // corner 3: sin = -0.1
        let clearly = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.85, 0.85, 0.0], [0.0, 2.0, 0.0]]; // corner 2: sin = -0.29
        let convex = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [1.0, 1.3, 0.0]]; // corner 3: sin = +0.30
        assert_eq!(quad_quality(slightly, 60.0), 0.0);
        assert_eq!(quad_quality(clearly, 60.0), 0.0);
        let q = quad_quality(convex, 60.0);
        assert!((q - 0.2996967105432114).abs() < 1e-9, "convex quad quality {q}");
    }

    /// FYM-FIX261: a sheet z = x cut by the plane x = 0 along z = 0, and a pyramid whose apex (0, 10, 0) only touches the
    /// plane. Lattice points = the vertices, but for `points`; the edges in `zero` collapse. Returns the positions.
    fn seam_extract(points: &[(V3, V3)], zero: &[(V3, V3)]) -> Vec<V3> {
        let mut v: Vec<V3> = Vec::new();
        for x in 0..3 {
            v.extend((0..4).map(|y| [x as f64, y as f64, x as f64]));
        }
        let mut f = Vec::new();
        for x in 0..2u32 {
            for y in 0..3 {
                let a = 4 * x + y;
                f.extend([[a, a + 4, a + 5], [a, a + 5, a + 1]]);
            }
        }
        v.extend([[0.0, 10.0, 0.0], [1.0, 9.0, -1.0], [1.0, 11.0, -1.0], [1.0, 11.0, 1.0], [1.0, 9.0, 1.0]]);
        f.extend([[12, 13, 14], [12, 14, 15], [12, 15, 16], [12, 16, 13]]);
        let work = TriMesh::new(v.clone(), f);
        let at = |p: V3| v.iter().position(|&q| q == p).unwrap();
        let n = super::super::posfield::vertex_normals(&work);
        let q = n.iter().map(|&n| normalize(cross(n, [0.31, 0.53, 0.79]))).collect();
        let mut pf = PosField { n, q, o: v.clone(), scale: 1.0, rel: Vec::new(), levels: 0, seconds: 0.0 };
        let mut off = super::super::offsets::build(&work, &pf, true);
        off.d.iter_mut().for_each(|d| *d = [1, 0]);
        for &(a, b) in zero {
            let i = off.index[&ekey(at(a) as u32, at(b) as u32)];
            off.d[i as usize] = [0, 0];
        }
        for &(p, o) in points {
            pf.o[at(p)] = o;
        }
        let p = ExtractParams { seam: Some(super::super::guided::Plane { axis: 0, offset: 0.0 }), ..Default::default() };
        extract(&work, &Bvh::from_mesh(&work), &pf, &off, &vec![Snap::None; v.len()], &p).0.positions
    }

    #[test]
    fn fix261_a_seam_point_stays_on_an_oblique_sheet() {
        let l = seam_extract(&[([0.0, 1.0, 0.0], [0.0, 1.0, 1.0])], &[]);
        assert!(l.iter().filter(|p| p[1] < 5.0).all(|p| (p[2] - p[0]).abs() < 1e-9), "off the sheet z = x: {l:?}");
        assert_eq!(l.iter().filter(|p| p[0] == 0.0 && p[1] < 5.0).count(), 4);
    }

    #[test]
    fn fix261_a_vertex_touching_the_plane_is_no_seam() {
        let l = seam_extract(&[([0.0, 10.0, 0.0], [0.3, 10.2, 0.0])], &[]);
        let apex: Vec<[f64; 3]> = l.iter().copied().filter(|p| p[1] > 5.0).collect();
        assert!(!apex.is_empty(), "apex component missing: {l:?}");
        assert!(apex.iter().all(|p| p[0].is_finite() && p[0] > 0.05), "the apex is pinned to the plane or non-finite: {apex:?}");
    }

    #[test]
    fn fix261_a_seam_cluster_without_a_lattice_point_is_on_the_plane() {
        let (a, b, nan) = ([0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [f64::NAN; 3]);
        let l = seam_extract(&[(a, nan), (b, nan)], &[(a, b)]);
        assert_eq!(l.iter().filter(|p| p[0] == 0.0 && p[1] < 5.0).count(), 4, "the cluster left the plane: {l:?}");
    }

    #[test]
    fn fix261_a_flip_fix_collapse_loses_neither_corner_nor_seam() {
        assert_eq!(collapse_order((true, 0), (false, 2)), None);
        assert_eq!(collapse_order((false, 2), (true, 1)), None);
        assert_eq!(collapse_order((true, 2), (false, 2)), Some(true));
        assert_eq!(collapse_order((false, 1), (true, 0)), Some(false));
        assert_eq!(collapse_order((false, 2), (false, 1)), Some(true));
        assert_eq!(collapse_order((false, 1), (false, 1)), Some(false));
    }
}
